#include "models/nemochonk/rocm/kernels.hpp"
#include <cmath>
#include <type_traits>

namespace ink {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__)
#define NC_IS_GFX11_RDNA3 1
#else
#define NC_IS_GFX11_RDNA3 0
#endif

namespace {

typedef uint32_t nc_u32x4_t __attribute__((ext_vector_type(4)));
typedef float nc_f32x2_t __attribute__((ext_vector_type(2)));
typedef float nc_f32x8_t __attribute__((ext_vector_type(8)));
typedef short nc_s16x16_t __attribute__((ext_vector_type(16)));

static bool nc_host_is_gfx11_wmma() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            cached = (prop.warpSize == 32 &&
                      (prop.gcnArchName[0] == 'g' && prop.gcnArchName[1] == 'f' &&
                       prop.gcnArchName[2] == 'x' && prop.gcnArchName[3] == '1' &&
                       prop.gcnArchName[4] == '1')) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}

__device__ __forceinline__ short nc_f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return (short)(uint16_t)r;
}

__device__ __forceinline__ float nc_wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float nc_wave_sum(float v) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset);
    }
    return v;
}

__device__ __forceinline__ float nc_block_sum(float v, float* smem) {
    int lane = threadIdx.x & (warpSize - 1);
    int warp = threadIdx.x / warpSize;
    v = nc_wave_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    int n_warps = (blockDim.x + warpSize - 1) / warpSize;
    float total = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) total = nc_wave_sum(total);
    if (threadIdx.x == 0) smem[0] = total;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float2 nc_bf16x2_u32_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ nc_f32x2_t nc_bf16x2_u32_to_vec2(uint32_t u) {
    return nc_f32x2_t{__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u)};
}

__device__ __forceinline__ uint32_t nc_f32x2_to_bf16x2_u32(float a, float b) {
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

__device__ __forceinline__ uint4 nc_nt_load_u4(const uint4* p) {
    nc_u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const nc_u32x4_t*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float nc_clamped_relu2(float x, float clamp_scale) {
    float c = clamp_scale * tanhf(x / clamp_scale);
    float cb = __bfloat162float(__float2bfloat16(c));
    float r = cb > 0.0f ? cb : 0.0f;
    return r * r;
}

__device__ __forceinline__ float nc_e8m0_to_f32(uint8_t exp_bits) {
    return __uint_as_float((uint32_t)exp_bits << 23);
}

__device__ __forceinline__ float nc_fp8_e4m3_to_f32(uint8_t b) {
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

__device__ __forceinline__ float nc_e2m1_to_f32(uint32_t n) {
    uint32_t mag = n & 7u;
    uint32_t sign = (n & 8u) << 28;
    uint32_t bits = (mag == 0u) ? 0u
                  : (mag == 1u) ? 0x3F000000u
                  : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ float nc_dot8_e2m1_f32(uint32_t w, const float* x) {
#if defined(__gfx950__)
    nc_f32x2_t acc = {0.0f, 0.0f};
    acc += nc_f32x2_t{x[0], x[1]} * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 0);
    acc += nc_f32x2_t{x[2], x[3]} * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 1);
    acc += nc_f32x2_t{x[4], x[5]} * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 2);
    acc += nc_f32x2_t{x[6], x[7]} * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 3);
    return acc[0] + acc[1];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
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
    float acc = 0.0f;
    acc = fmaf(x[0], __uint_as_float((e01 & 0xFFFFu) << 16), acc);
    acc = fmaf(x[1], __uint_as_float((o01 & 0xFFFFu) << 16), acc);
    acc = fmaf(x[2], __uint_as_float(e01 & 0xFFFF0000u), acc);
    acc = fmaf(x[3], __uint_as_float(o01 & 0xFFFF0000u), acc);
    acc = fmaf(x[4], __uint_as_float((e23 & 0xFFFFu) << 16), acc);
    acc = fmaf(x[5], __uint_as_float((o23 & 0xFFFFu) << 16), acc);
    acc = fmaf(x[6], __uint_as_float(e23 & 0xFFFF0000u), acc);
    acc = fmaf(x[7], __uint_as_float(o23 & 0xFFFF0000u), acc);
    return acc;
#else
    float acc = 0.0f;
    acc = fmaf(x[0], nc_e2m1_to_f32(w), acc);
    acc = fmaf(x[1], nc_e2m1_to_f32(w >> 4), acc);
    acc = fmaf(x[2], nc_e2m1_to_f32(w >> 8), acc);
    acc = fmaf(x[3], nc_e2m1_to_f32(w >> 12), acc);
    acc = fmaf(x[4], nc_e2m1_to_f32(w >> 16), acc);
    acc = fmaf(x[5], nc_e2m1_to_f32(w >> 20), acc);
    acc = fmaf(x[6], nc_e2m1_to_f32(w >> 24), acc);
    acc = fmaf(x[7], nc_e2m1_to_f32(w >> 28), acc);
    return acc;
#endif
}

__device__ __forceinline__ void nc_unpack8_e2m1_f32(uint32_t w, float* out) {
#if defined(__gfx950__)
    nc_f32x2_t p0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 0);
    nc_f32x2_t p1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 1);
    nc_f32x2_t p2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 2);
    nc_f32x2_t p3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 3);
    out[0] = p0[0]; out[1] = p0[1];
    out[2] = p1[0]; out[3] = p1[1];
    out[4] = p2[0]; out[5] = p2[1];
    out[6] = p3[0]; out[7] = p3[1];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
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
    out[0] = __uint_as_float((e01 & 0xFFFFu) << 16);
    out[1] = __uint_as_float((o01 & 0xFFFFu) << 16);
    out[2] = __uint_as_float(e01 & 0xFFFF0000u);
    out[3] = __uint_as_float(o01 & 0xFFFF0000u);
    out[4] = __uint_as_float((e23 & 0xFFFFu) << 16);
    out[5] = __uint_as_float((o23 & 0xFFFFu) << 16);
    out[6] = __uint_as_float(e23 & 0xFFFF0000u);
    out[7] = __uint_as_float(o23 & 0xFFFF0000u);
#else
    out[0] = nc_e2m1_to_f32(w);
    out[1] = nc_e2m1_to_f32(w >> 4);
    out[2] = nc_e2m1_to_f32(w >> 8);
    out[3] = nc_e2m1_to_f32(w >> 12);
    out[4] = nc_e2m1_to_f32(w >> 16);
    out[5] = nc_e2m1_to_f32(w >> 20);
    out[6] = nc_e2m1_to_f32(w >> 24);
    out[7] = nc_e2m1_to_f32(w >> 28);
#endif
}

__device__ __forceinline__ float nc_dot8_f32_bf16u4(const float* wf, uint4 xv) {
    nc_f32x2_t acc = nc_f32x2_t{wf[0], wf[1]} * nc_bf16x2_u32_to_vec2(xv.x)
                   + nc_f32x2_t{wf[2], wf[3]} * nc_bf16x2_u32_to_vec2(xv.y)
                   + nc_f32x2_t{wf[4], wf[5]} * nc_bf16x2_u32_to_vec2(xv.z)
                   + nc_f32x2_t{wf[6], wf[7]} * nc_bf16x2_u32_to_vec2(xv.w);
    return acc[0] + acc[1];
}

__device__ __forceinline__ float nc_dot8_e2m1_bf16u4(uint32_t w, uint4 xv) {
    float2 f0 = nc_bf16x2_u32_to_f32x2(xv.x);
    float2 f1 = nc_bf16x2_u32_to_f32x2(xv.y);
    float2 f2 = nc_bf16x2_u32_to_f32x2(xv.z);
    float2 f3 = nc_bf16x2_u32_to_f32x2(xv.w);
    float xf[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    return nc_dot8_e2m1_f32(w, xf);
}

__global__ void nemochonk_embed_broadcast_kernel(
    const int32_t* __restrict__ tok_ids,
    const __hip_bfloat16* __restrict__ tok_emb,
    __hip_bfloat16* __restrict__ streams,
    int dim,
    int num_residuals) {
    int t = blockIdx.x;
    int tid = tok_ids[t];
    const __hip_bfloat16* src = tok_emb + (int64_t)tid * dim;
    __hip_bfloat16* dst_base = streams + (int64_t)t * num_residuals * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        __hip_bfloat16 val = src[d];
        for (int s = 0; s < num_residuals; ++s) {
            dst_base[(int64_t)s * dim + d] = val;
        }
    }
}

__global__ void nemochonk_wide_residual_read_kernel(
    const __hip_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit,
    __hip_bfloat16* __restrict__ out,
    int dim,
    int num_residuals) {
    __shared__ float factors[8];
    if (threadIdx.x < num_residuals) {
        float f = nc_sigmoid(read_logit[threadIdx.x]);
        factors[threadIdx.x] = __bfloat162float(__float2bfloat16(f));
    }
    __syncthreads();
    int t = blockIdx.x;
    const __hip_bfloat16* row = streams + (int64_t)t * num_residuals * dim;
    __hip_bfloat16* dst = out + (int64_t)t * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_residuals; ++s) {
            acc = fmaf(factors[s], __bfloat162float(row[(int64_t)s * dim + d]), acc);
        }
        dst[d] = __float2bfloat16(acc);
    }
}

__global__ void nemochonk_wide_residual_read_rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int dim,
    int num_residuals,
    float eps) {
    __shared__ float smem[32];
    __shared__ float factors[8];
    if (threadIdx.x < num_residuals) {
        float f = nc_sigmoid(read_logit[threadIdx.x]);
        factors[threadIdx.x] = __bfloat162float(__float2bfloat16(f));
    }
    __syncthreads();

    int t = blockIdx.x;
    const __hip_bfloat16* row = streams + (int64_t)t * num_residuals * dim;
    __hip_bfloat16* dst = out + (int64_t)t * dim;

    if ((dim & 7) == 0 && dim <= 4096) {
        int d8 = dim >> 3;
        float mix_reg[16];
        int reg_n = 0;
        float sq_sum = 0.0f;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            float m[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < num_residuals; ++s) {
                uint4 sv = reinterpret_cast<const uint4*>(row + (int64_t)s * dim)[i];
                const uint32_t* s2 = reinterpret_cast<const uint32_t*>(&sv);
                float f = factors[s];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 v = nc_bf16x2_u32_to_f32x2(s2[j]);
                    m[2 * j + 0] = fmaf(f, v.x, m[2 * j + 0]);
                    m[2 * j + 1] = fmaf(f, v.y, m[2 * j + 1]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mb = __bfloat162float(__float2bfloat16(m[j]));
                mix_reg[reg_n * 8 + j] = mb;
                sq_sum = fmaf(mb, mb, sq_sum);
            }
            ++reg_n;
        }
        float total_sq = nc_block_sum(sq_sum, smem);
        float inv_rms = rsqrtf(total_sq / (float)dim + eps);
        const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* o4 = reinterpret_cast<uint4*>(dst);
        int idx_r = 0;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 wv = w4[i];
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(&wv);
            uint4 ov;
            uint32_t* o2 = reinterpret_cast<uint32_t*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = nc_bf16x2_u32_to_f32x2(w2[j]);
                o2[j] = nc_f32x2_to_bf16x2_u32(
                    mix_reg[idx_r * 8 + 2 * j + 0] * inv_rms * wf.x,
                    mix_reg[idx_r * 8 + 2 * j + 1] * inv_rms * wf.y);
            }
            o4[i] = ov;
            ++idx_r;
        }
        return;
    }

    float sq_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < num_residuals; ++s) {
            mix = fmaf(factors[s], __bfloat162float(row[(int64_t)s * dim + d]), mix);
        }
        float mb = __bfloat162float(__float2bfloat16(mix));
        sq_sum += mb * mb;
    }
    float total_sq = nc_block_sum(sq_sum, smem);
    float inv_rms = rsqrtf(total_sq / (float)dim + eps);

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < num_residuals; ++s) {
            mix = fmaf(factors[s], __bfloat162float(row[(int64_t)s * dim + d]), mix);
        }
        float mb = __bfloat162float(__float2bfloat16(mix));
        float w = __bfloat162float(norm_w[d]);
        dst[d] = __float2bfloat16(mb * inv_rms * w);
    }
}

__global__ void nemochonk_wide_residual_read_rmsnorm_dual_kernel(
    const __hip_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit0,
    const __hip_bfloat16* __restrict__ norm_w0,
    __hip_bfloat16* __restrict__ out0,
    const float* __restrict__ read_logit1,
    const __hip_bfloat16* __restrict__ norm_w1,
    __hip_bfloat16* __restrict__ out1,
    int dim,
    int num_residuals,
    float eps) {
    __shared__ float smem[32];
    __shared__ float f0[8];
    __shared__ float f1[8];
    if (threadIdx.x < num_residuals) {
        f0[threadIdx.x] = __bfloat162float(__float2bfloat16(nc_sigmoid(read_logit0[threadIdx.x])));
        f1[threadIdx.x] = __bfloat162float(__float2bfloat16(nc_sigmoid(read_logit1[threadIdx.x])));
    }
    __syncthreads();

    int t = blockIdx.x;
    const __hip_bfloat16* row = streams + (int64_t)t * num_residuals * dim;
    __hip_bfloat16* dst0 = out0 + (int64_t)t * dim;
    __hip_bfloat16* dst1 = out1 + (int64_t)t * dim;

    int d8 = dim >> 3;
    float m0_reg[16];
    float m1_reg[16];
    int reg_n = 0;
    float sq0 = 0.0f;
    float sq1 = 0.0f;
    for (int i = threadIdx.x; i < d8; i += blockDim.x) {
        float m0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < num_residuals; ++s) {
            uint4 sv = reinterpret_cast<const uint4*>(row + (int64_t)s * dim)[i];
            const uint32_t* s2 = reinterpret_cast<const uint32_t*>(&sv);
            float fa = f0[s];
            float fb = f1[s];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 v = nc_bf16x2_u32_to_f32x2(s2[j]);
                m0[2 * j + 0] = fmaf(fa, v.x, m0[2 * j + 0]);
                m0[2 * j + 1] = fmaf(fa, v.y, m0[2 * j + 1]);
                m1[2 * j + 0] = fmaf(fb, v.x, m1[2 * j + 0]);
                m1[2 * j + 1] = fmaf(fb, v.y, m1[2 * j + 1]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float mb0 = __bfloat162float(__float2bfloat16(m0[j]));
            float mb1 = __bfloat162float(__float2bfloat16(m1[j]));
            m0_reg[reg_n * 8 + j] = mb0;
            m1_reg[reg_n * 8 + j] = mb1;
            sq0 = fmaf(mb0, mb0, sq0);
            sq1 = fmaf(mb1, mb1, sq1);
        }
        ++reg_n;
    }
    float inv0 = rsqrtf(nc_block_sum(sq0, smem) / (float)dim + eps);
    float inv1 = rsqrtf(nc_block_sum(sq1, smem) / (float)dim + eps);
    const uint4* w4_0 = reinterpret_cast<const uint4*>(norm_w0);
    const uint4* w4_1 = reinterpret_cast<const uint4*>(norm_w1);
    uint4* o4_0 = reinterpret_cast<uint4*>(dst0);
    uint4* o4_1 = reinterpret_cast<uint4*>(dst1);
    int idx_r = 0;
    for (int i = threadIdx.x; i < d8; i += blockDim.x) {
        uint4 wv0 = w4_0[i];
        uint4 wv1 = w4_1[i];
        const uint32_t* w2_0 = reinterpret_cast<const uint32_t*>(&wv0);
        const uint32_t* w2_1 = reinterpret_cast<const uint32_t*>(&wv1);
        uint4 ov0, ov1;
        uint32_t* o2_0 = reinterpret_cast<uint32_t*>(&ov0);
        uint32_t* o2_1 = reinterpret_cast<uint32_t*>(&ov1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf0 = nc_bf16x2_u32_to_f32x2(w2_0[j]);
            float2 wf1 = nc_bf16x2_u32_to_f32x2(w2_1[j]);
            o2_0[j] = nc_f32x2_to_bf16x2_u32(
                m0_reg[idx_r * 8 + 2 * j + 0] * inv0 * wf0.x,
                m0_reg[idx_r * 8 + 2 * j + 1] * inv0 * wf0.y);
            o2_1[j] = nc_f32x2_to_bf16x2_u32(
                m1_reg[idx_r * 8 + 2 * j + 0] * inv1 * wf1.x,
                m1_reg[idx_r * 8 + 2 * j + 1] * inv1 * wf1.y);
        }
        o4_0[i] = ov0;
        o4_1[i] = ov1;
        ++idx_r;
    }
}

__global__ void nemochonk_wide_residual_write_kernel(
    __hip_bfloat16* __restrict__ streams,
    const __hip_bfloat16* __restrict__ update,
    const __hip_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    int dim,
    int num_residuals,
    float max_forget) {
    __shared__ float w_fac[8];
    __shared__ float r_fac[8];
    if (threadIdx.x < num_residuals) {
        w_fac[threadIdx.x] = 2.0f * nc_sigmoid(write_logit[threadIdx.x]);
        r_fac[threadIdx.x] = 1.0f - max_forget * nc_sigmoid(-retention_logit[threadIdx.x]);
    }
    __syncthreads();

    int t = blockIdx.x;
    __hip_bfloat16* row = streams + (int64_t)t * num_residuals * dim;
    const __hip_bfloat16* upd = update + (int64_t)t * dim;
    const __hip_bfloat16* ext = extra_update ? (extra_update + (int64_t)t * dim) : nullptr;

    if ((dim & 7) == 0) {
        int d8 = dim >> 3;
        const uint4* u4 = reinterpret_cast<const uint4*>(upd);
        const uint4* e4 = ext ? reinterpret_cast<const uint4*>(ext) : nullptr;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 uv = u4[i];
            const uint32_t* u2 = reinterpret_cast<const uint32_t*>(&uv);
            float uf[8];
            if (e4) {
                uint4 ev = e4[i];
                const uint32_t* e2 = reinterpret_cast<const uint32_t*>(&ev);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 a = nc_bf16x2_u32_to_f32x2(u2[j]);
                    float2 b = nc_bf16x2_u32_to_f32x2(e2[j]);
                    uf[2 * j] = a.x + b.x;
                    uf[2 * j + 1] = a.y + b.y;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 a = nc_bf16x2_u32_to_f32x2(u2[j]);
                    uf[2 * j] = a.x;
                    uf[2 * j + 1] = a.y;
                }
            }
            for (int s = 0; s < num_residuals; ++s) {
                uint4* s4 = reinterpret_cast<uint4*>(row + (int64_t)s * dim);
                uint4 xv = s4[i];
                const uint32_t* x2 = reinterpret_cast<const uint32_t*>(&xv);
                uint4 ov;
                uint32_t* o2 = reinterpret_cast<uint32_t*>(&ov);
                float wf = w_fac[s];
                float rf = r_fac[s];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = nc_bf16x2_u32_to_f32x2(x2[j]);
                    o2[j] = nc_f32x2_to_bf16x2_u32(
                        fmaf(uf[2 * j], wf, xf.x * rf),
                        fmaf(uf[2 * j + 1], wf, xf.y * rf));
                }
                s4[i] = ov;
            }
        }
        return;
    }

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float u = __bfloat162float(upd[d]);
        if (ext) u += __bfloat162float(ext[d]);
        for (int s = 0; s < num_residuals; ++s) {
            float x = __bfloat162float(row[(int64_t)s * dim + d]);
            row[(int64_t)s * dim + d] = __float2bfloat16(fmaf(u, w_fac[s], x * r_fac[s]));
        }
    }
}

template <typename OutT, bool ApplyRelu2>
__global__ void nemochonk_bf16_gemv_2row_smem_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int N,
    int K,
    float clamp_scale) {
    extern __shared__ __hip_bfloat16 s_x_bf16[];
    int k8 = K >> 3;
    const uint4* x4_in = reinterpret_cast<const uint4*>(x);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x_bf16);
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        sx4[i] = x4_in[i];
    }
    __syncthreads();

    int sub_in_blk = threadIdx.x >> 5;
    int sub_id = (blockIdx.x * (blockDim.x >> 5) + sub_in_blk) * 2;
    int lane = threadIdx.x & 31;
    if (sub_id >= N) return;
    bool has_r1 = (sub_id + 1) < N;

    const uint4* w4_0 = reinterpret_cast<const uint4*>(W + (int64_t)sub_id * K);
    const uint4* w4_1 = has_r1 ? reinterpret_cast<const uint4*>(W + (int64_t)(sub_id + 1) * K) : w4_0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    int n_iters = (k8 + 31) >> 5;
    int stagger = (sub_in_blk & 7) % (n_iters > 0 ? n_iters : 1);
    for (int it = 0; it < n_iters; ++it) {
        int step = it + stagger;
        if (step >= n_iters) step -= n_iters;
        int i = step * 32 + lane;
        if (i < k8) {
            uint4 xv = sx4[i];
            uint4 wv0 = nc_nt_load_u4(w4_0 + i);
            uint4 wv1 = nc_nt_load_u4(w4_1 + i);
            const uint32_t* x2 = reinterpret_cast<const uint32_t*>(&xv);
            const uint32_t* w2_0 = reinterpret_cast<const uint32_t*>(&wv0);
            const uint32_t* w2_1 = reinterpret_cast<const uint32_t*>(&wv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = nc_bf16x2_u32_to_f32x2(x2[j]);
                float2 wf0 = nc_bf16x2_u32_to_f32x2(w2_0[j]);
                float2 wf1 = nc_bf16x2_u32_to_f32x2(w2_1[j]);
                acc0 = fmaf(xf.x, wf0.x, acc0);
                acc0 = fmaf(xf.y, wf0.y, acc0);
                acc1 = fmaf(xf.x, wf1.x, acc1);
                acc1 = fmaf(xf.y, wf1.y, acc1);
            }
        }
    }
    acc0 = nc_wave32_sum(acc0);
    acc1 = nc_wave32_sum(acc1);
    if (lane == 0) {
        if constexpr (ApplyRelu2) {
            acc0 = nc_clamped_relu2(__bfloat162float(__float2bfloat16(acc0)), clamp_scale);
            acc1 = nc_clamped_relu2(__bfloat162float(__float2bfloat16(acc1)), clamp_scale);
        }
        if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
            y[sub_id] = __float2bfloat16(acc0);
            if (has_r1) y[sub_id + 1] = __float2bfloat16(acc1);
        } else {
            y[sub_id] = acc0;
            if (has_r1) y[sub_id + 1] = acc1;
        }
    }
}

template <typename OutT, bool ApplyRelu2>
__global__ void nemochonk_bf16_linear_smem_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int T,
    int N,
    int K,
    float clamp_scale) {
    extern __shared__ __hip_bfloat16 s_x_bf16[];
    int k8 = K >> 3;
    int total_v4 = T * k8;
    const uint4* x4_in = reinterpret_cast<const uint4*>(x);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x_bf16);
    if ((K & 7) == 0) {
        for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
            sx4[i] = x4_in[i];
        }
    } else {
        for (int i = threadIdx.x; i < T * K; i += blockDim.x) {
            s_x_bf16[i] = x[i];
        }
    }
    __syncthreads();

    int sub_in_blk = threadIdx.x >> 5;
    int sub_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (sub_id >= N) return;

    const __hip_bfloat16* w_row = W + (int64_t)sub_id * K;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int n_iters = (k8 + 31) >> 5;
    int stagger = ((sub_in_blk >> 1) & 7) % (n_iters > 0 ? n_iters : 1);
    for (int it = 0; it < n_iters; ++it) {
        int step = it + stagger;
        if (step >= n_iters) step -= n_iters;
        int i = step * 32 + lane;
        if (i < k8) {
            uint4 wv = nc_nt_load_u4(w4 + i);
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(&wv);
            float2 wf0 = nc_bf16x2_u32_to_f32x2(w2[0]);
            float2 wf1 = nc_bf16x2_u32_to_f32x2(w2[1]);
            float2 wf2 = nc_bf16x2_u32_to_f32x2(w2[2]);
            float2 wf3 = nc_bf16x2_u32_to_f32x2(w2[3]);
            for (int t = 0; t < T; ++t) {
                uint4 xv = reinterpret_cast<const uint4*>(s_x_bf16 + (int64_t)t * K)[i];
                const uint32_t* x2 = reinterpret_cast<const uint32_t*>(&xv);
                float2 xf0 = nc_bf16x2_u32_to_f32x2(x2[0]);
                float2 xf1 = nc_bf16x2_u32_to_f32x2(x2[1]);
                float2 xf2 = nc_bf16x2_u32_to_f32x2(x2[2]);
                float2 xf3 = nc_bf16x2_u32_to_f32x2(x2[3]);
                float a = acc[t];
                a = fmaf(xf0.x, wf0.x, a);
                a = fmaf(xf0.y, wf0.y, a);
                a = fmaf(xf1.x, wf1.x, a);
                a = fmaf(xf1.y, wf1.y, a);
                a = fmaf(xf2.x, wf2.x, a);
                a = fmaf(xf2.y, wf2.y, a);
                a = fmaf(xf3.x, wf3.x, a);
                a = fmaf(xf3.y, wf3.y, a);
                acc[t] = a;
            }
        }
    }
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        float wf = __bfloat162float(w_row[k]);
        for (int t = 0; t < T; ++t) {
            acc[t] = fmaf(__bfloat162float(s_x_bf16[(int64_t)t * K + k]), wf, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        float sum = nc_wave32_sum(acc[t]);
        if (lane == 0) {
            if constexpr (ApplyRelu2) {
                sum = nc_clamped_relu2(__bfloat162float(__float2bfloat16(sum)), clamp_scale);
            }
            if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
                y[(int64_t)t * N + sub_id] = __float2bfloat16(sum);
            } else {
                y[(int64_t)t * N + sub_id] = sum;
            }
        }
    }
}

template <typename OutT, bool ApplyRelu2>
__global__ void nemochonk_bf16_linear_direct_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int T,
    int N,
    int K,
    float clamp_scale) {
    int sub_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (sub_id >= N) return;

    const __hip_bfloat16* w_row = W + (int64_t)sub_id * K;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    int k8 = K >> 3;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = lane; i < k8; i += 32) {
        uint4 wv = nc_nt_load_u4(w4 + i);
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(&wv);
        float2 wf0 = nc_bf16x2_u32_to_f32x2(w2[0]);
        float2 wf1 = nc_bf16x2_u32_to_f32x2(w2[1]);
        float2 wf2 = nc_bf16x2_u32_to_f32x2(w2[2]);
        float2 wf3 = nc_bf16x2_u32_to_f32x2(w2[3]);
        for (int t = 0; t < T; ++t) {
            uint4 xv = reinterpret_cast<const uint4*>(x + (int64_t)t * K)[i];
            const uint32_t* x2 = reinterpret_cast<const uint32_t*>(&xv);
            float2 xf0 = nc_bf16x2_u32_to_f32x2(x2[0]);
            float2 xf1 = nc_bf16x2_u32_to_f32x2(x2[1]);
            float2 xf2 = nc_bf16x2_u32_to_f32x2(x2[2]);
            float2 xf3 = nc_bf16x2_u32_to_f32x2(x2[3]);
            float a = acc[t];
            a = fmaf(xf0.x, wf0.x, a);
            a = fmaf(xf0.y, wf0.y, a);
            a = fmaf(xf1.x, wf1.x, a);
            a = fmaf(xf1.y, wf1.y, a);
            a = fmaf(xf2.x, wf2.x, a);
            a = fmaf(xf2.y, wf2.y, a);
            a = fmaf(xf3.x, wf3.x, a);
            a = fmaf(xf3.y, wf3.y, a);
            acc[t] = a;
        }
    }
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        float wf = __bfloat162float(w_row[k]);
        for (int t = 0; t < T; ++t) {
            acc[t] = fmaf(__bfloat162float(x[(int64_t)t * K + k]), wf, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        float sum = nc_wave32_sum(acc[t]);
        if (lane == 0) {
            if constexpr (ApplyRelu2) {
                sum = nc_clamped_relu2(__bfloat162float(__float2bfloat16(sum)), clamp_scale);
            }
            if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
                y[(int64_t)t * N + sub_id] = __float2bfloat16(sum);
            } else {
                y[(int64_t)t * N + sub_id] = sum;
            }
        }
    }
}

template <typename OutT, bool ApplyRelu2>
__global__ void nemochonk_mxfp8_gemv_2row_smem_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    OutT* __restrict__ y,
    int N,
    int K,
    float clamp_scale) {
    extern __shared__ __hip_bfloat16 s_x_mxfp8[];
    __shared__ float s_fp8_lut[256];
    if (threadIdx.x < 256) {
        s_fp8_lut[threadIdx.x] = nc_fp8_e4m3_to_f32((uint8_t)threadIdx.x);
    }
    int total_v4 = K >> 3;
    const uint4* x4_in = reinterpret_cast<const uint4*>(x);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x_mxfp8);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        sx4[i] = x4_in[i];
    }
    __syncthreads();

    int sub_in_blk = threadIdx.x >> 5;
    int n0 = (blockIdx.x * (blockDim.x >> 5) + sub_in_blk) * 2;
    int lane = threadIdx.x & 31;
    if (n0 >= N) return;
    bool has_n1 = (n0 + 1) < N;
    int n1 = has_n1 ? (n0 + 1) : n0;

    const uint8_t* w_row0 = W_fp8 + (int64_t)n0 * K;
    const uint8_t* w_row1 = W_fp8 + (int64_t)n1 * K;
    int n_blocks = K >> 5;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    int n_iters = (K + 511) >> 9;
    int stagger = (sub_in_blk & 7) % (n_iters > 0 ? n_iters : 1);
    for (int it = 0; it < n_iters; ++it) {
        int step = it + stagger;
        if (step >= n_iters) step -= n_iters;
        int k_off = (step << 9) + (lane << 4);
        if (k_off < K) {
            int blk = k_off >> 5;
            float sc0 = W_scale_f32
                ? W_scale_f32[(int64_t)n0 * n_blocks + blk]
                : nc_e8m0_to_f32(W_scale_u8[(int64_t)n0 * n_blocks + blk]);
            float sc1 = W_scale_f32
                ? W_scale_f32[(int64_t)n1 * n_blocks + blk]
                : nc_e8m0_to_f32(W_scale_u8[(int64_t)n1 * n_blocks + blk]);
            uint4 wv0 = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row0 + k_off));
            uint4 wv1 = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row1 + k_off));
            const uint4* xs = reinterpret_cast<const uint4*>(s_x_mxfp8 + k_off);
            uint4 x0 = xs[0];
            uint4 x1 = xs[1];
            const uint32_t* xb0 = reinterpret_cast<const uint32_t*>(&x0);
            const uint32_t* xb1 = reinterpret_cast<const uint32_t*>(&x1);
            const uint8_t* wb0 = reinterpret_cast<const uint8_t*>(&wv0);
            const uint8_t* wb1 = reinterpret_cast<const uint8_t*>(&wv1);
            float a0 = 0.0f;
            float a1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = nc_bf16x2_u32_to_f32x2(xb0[j]);
                float2 f1 = nc_bf16x2_u32_to_f32x2(xb1[j]);
                a0 = fmaf(f0.x, s_fp8_lut[wb0[j * 2 + 0]], a0);
                a0 = fmaf(f0.y, s_fp8_lut[wb0[j * 2 + 1]], a0);
                a0 = fmaf(f1.x, s_fp8_lut[wb0[8 + j * 2 + 0]], a0);
                a0 = fmaf(f1.y, s_fp8_lut[wb0[8 + j * 2 + 1]], a0);
                a1 = fmaf(f0.x, s_fp8_lut[wb1[j * 2 + 0]], a1);
                a1 = fmaf(f0.y, s_fp8_lut[wb1[j * 2 + 1]], a1);
                a1 = fmaf(f1.x, s_fp8_lut[wb1[8 + j * 2 + 0]], a1);
                a1 = fmaf(f1.y, s_fp8_lut[wb1[8 + j * 2 + 1]], a1);
            }
            acc0 = fmaf(a0, sc0, acc0);
            acc1 = fmaf(a1, sc1, acc1);
        }
    }
    acc0 = nc_wave32_sum(acc0);
    acc1 = nc_wave32_sum(acc1);
    if (lane == 0) {
        if constexpr (ApplyRelu2) {
            acc0 = nc_clamped_relu2(__bfloat162float(__float2bfloat16(acc0)), clamp_scale);
            acc1 = nc_clamped_relu2(__bfloat162float(__float2bfloat16(acc1)), clamp_scale);
        }
        if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
            y[n0] = __float2bfloat16(acc0);
            if (has_n1) y[n0 + 1] = __float2bfloat16(acc1);
        } else {
            y[n0] = acc0;
            if (has_n1) y[n0 + 1] = acc1;
        }
    }
}

template <typename OutT, bool ApplyRelu2>
__global__ void nemochonk_mxfp8_linear_smem_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    OutT* __restrict__ y,
    int T,
    int N,
    int K,
    float clamp_scale) {
    extern __shared__ __hip_bfloat16 s_x_mxfp8[];
    __shared__ float s_fp8_lut[256];
    if (threadIdx.x < 256) {
        s_fp8_lut[threadIdx.x] = nc_fp8_e4m3_to_f32((uint8_t)threadIdx.x);
    }
    int total_v4 = (T * K) >> 3;
    const uint4* x4_in = reinterpret_cast<const uint4*>(x);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x_mxfp8);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        sx4[i] = x4_in[i];
    }
    __syncthreads();

    int sub_in_blk = threadIdx.x >> 5;
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N) return;

    const uint8_t* w_row = W_fp8 + (int64_t)n * K;
    int n_blocks = K >> 5;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int n_iters = (K + 511) >> 9;
    int stagger = (sub_in_blk & 7) % (n_iters > 0 ? n_iters : 1);
    for (int it = 0; it < n_iters; ++it) {
        int step = it + stagger;
        if (step >= n_iters) step -= n_iters;
        int k_off = (step << 9) + (lane << 4);
        if (k_off < K) {
            int blk = k_off >> 5;
            float sc = W_scale_f32
                ? W_scale_f32[(int64_t)n * n_blocks + blk]
                : nc_e8m0_to_f32(W_scale_u8[(int64_t)n * n_blocks + blk]);
            uint4 wv = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row + k_off));
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            float wf[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                wf[j] = s_fp8_lut[wb[j]] * sc;
            }
            for (int t = 0; t < T; ++t) {
                const uint4* xs = reinterpret_cast<const uint4*>(s_x_mxfp8 + (int64_t)t * K + k_off);
                uint4 x0 = xs[0];
                uint4 x1 = xs[1];
                const uint32_t* b0 = reinterpret_cast<const uint32_t*>(&x0);
                const uint32_t* b1 = reinterpret_cast<const uint32_t*>(&x1);
                float a = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = nc_bf16x2_u32_to_f32x2(b0[j]);
                    float2 f1 = nc_bf16x2_u32_to_f32x2(b1[j]);
                    a = fmaf(f0.x, wf[j * 2 + 0], a);
                    a = fmaf(f0.y, wf[j * 2 + 1], a);
                    a = fmaf(f1.x, wf[8 + j * 2 + 0], a);
                    a = fmaf(f1.y, wf[8 + j * 2 + 1], a);
                }
                acc[t] += a;
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        float sum = nc_wave32_sum(acc[t]);
        if (lane == 0) {
            if constexpr (ApplyRelu2) {
                sum = nc_clamped_relu2(__bfloat162float(__float2bfloat16(sum)), clamp_scale);
            }
            if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
                y[(int64_t)t * N + n] = __float2bfloat16(sum);
            } else {
                y[(int64_t)t * N + n] = sum;
            }
        }
    }
}

template <typename OutT, bool ApplyRelu2>
__global__ void nemochonk_mxfp8_linear_fast_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    OutT* __restrict__ y,
    int T,
    int N,
    int K,
    float clamp_scale) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N) return;

    const uint8_t* w_row = W_fp8 + (int64_t)n * K;
    int n_blocks = K >> 5;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_base = 0; k_base < K; k_base += 512) {
        int k_off = k_base + (lane << 4);
        if (k_off < K) {
            int blk = k_off >> 5;
            float sc = W_scale_f32
                ? W_scale_f32[(int64_t)n * n_blocks + blk]
                : nc_e8m0_to_f32(W_scale_u8[(int64_t)n * n_blocks + blk]);
            uint4 wv = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row + k_off));
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            float wf[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                wf[j] = nc_fp8_e4m3_to_f32(wb[j]) * sc;
            }
            for (int t = 0; t < T; ++t) {
                const uint4* xs = reinterpret_cast<const uint4*>(x + (int64_t)t * K + k_off);
                uint4 x0 = xs[0];
                uint4 x1 = xs[1];
                const uint32_t* b0 = reinterpret_cast<const uint32_t*>(&x0);
                const uint32_t* b1 = reinterpret_cast<const uint32_t*>(&x1);
                float a = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = nc_bf16x2_u32_to_f32x2(b0[j]);
                    float2 f1 = nc_bf16x2_u32_to_f32x2(b1[j]);
                    a = fmaf(f0.x, wf[j * 2 + 0], a);
                    a = fmaf(f0.y, wf[j * 2 + 1], a);
                    a = fmaf(f1.x, wf[8 + j * 2 + 0], a);
                    a = fmaf(f1.y, wf[8 + j * 2 + 1], a);
                }
                acc[t] += a;
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        float sum = nc_wave32_sum(acc[t]);
        if (lane == 0) {
            if constexpr (ApplyRelu2) {
                sum = nc_clamped_relu2(__bfloat162float(__float2bfloat16(sum)), clamp_scale);
            }
            if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
                y[(int64_t)t * N + n] = __float2bfloat16(sum);
            } else {
                y[(int64_t)t * N + n] = sum;
            }
        }
    }
}

template <typename OutT, bool ApplyRelu2>
__global__ void nemochonk_mxfp8_linear_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    OutT* __restrict__ y,
    int T,
    int N,
    int K,
    float clamp_scale) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (n >= N || t >= T) return;

    const __hip_bfloat16* x_row = x + (int64_t)t * K;
    const uint8_t* w_row = W_fp8 + (int64_t)n * K;
    int n_blocks = K >> 5;
    float acc = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        float sc = W_scale_f32
            ? W_scale_f32[(int64_t)n * n_blocks + blk]
            : nc_e8m0_to_f32(W_scale_u8[(int64_t)n * n_blocks + blk]);
        int k = (blk << 5) + lane;
        float wf = nc_fp8_e4m3_to_f32(w_row[k]) * sc;
        acc = fmaf(__bfloat162float(x_row[k]), wf, acc);
    }
    acc = nc_wave32_sum(acc);
    if (lane == 0) {
        if constexpr (ApplyRelu2) {
            acc = nc_clamped_relu2(__bfloat162float(__float2bfloat16(acc)), clamp_scale);
        }
        if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
            y[(int64_t)t * N + n] = __float2bfloat16(acc);
        } else {
            y[(int64_t)t * N + n] = acc;
        }
    }
}

template <typename OutT, bool ApplyRelu2, int BM, int BLK>
__global__ void nemochonk_bf16_linear_rpb_wave32_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int M,
    int N,
    int K,
    float clamp_scale) {
    int row = blockIdx.x;
    if (row >= N) return;
    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const nc_u32x4_t* w8 = reinterpret_cast<const nc_u32x4_t*>(W + (int64_t)row * K);

    nc_f32x2_t acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = {0.0f, 0.0f};

    for (int i = threadIdx.x; i < K8; i += BLK) {
        nc_u32x4_t wv = __builtin_nontemporal_load(w8 + i);
        nc_f32x2_t w0 = nc_bf16x2_u32_to_vec2(wv[0]);
        nc_f32x2_t w1 = nc_bf16x2_u32_to_vec2(wv[1]);
        nc_f32x2_t w2 = nc_bf16x2_u32_to_vec2(wv[2]);
        nc_f32x2_t w3 = nc_bf16x2_u32_to_vec2(wv[3]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = x4[(size_t)m * K8 + i];
                acc[m] += nc_bf16x2_u32_to_vec2(xv.x) * w0
                        + nc_bf16x2_u32_to_vec2(xv.y) * w1
                        + nc_bf16x2_u32_to_vec2(xv.z) * w2
                        + nc_bf16x2_u32_to_vec2(xv.w) * w3;
            }
        }
    }

    __shared__ float sm[BM][BLK >> 5];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = nc_wave32_sum(acc[m][0] + acc[m][1]);
            if (lane == 0) sm[m][wid] = v;
        }
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float s = (lane < (BLK >> 5)) ? sm[m][lane] : 0.0f;
                s = nc_wave32_sum(s);
                if (lane == 0) {
                    if constexpr (ApplyRelu2) {
                        s = nc_clamped_relu2(__bfloat162float(__float2bfloat16(s)), clamp_scale);
                    }
                    if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
                        y[(int64_t)m * N + row] = __float2bfloat16(s);
                    } else {
                        y[(int64_t)m * N + row] = s;
                    }
                }
            }
        }
    }
}

template <typename OutT, bool ApplyRelu2, int BM, int BLK>
__global__ void nemochonk_mxfp8_linear_rpb_wave32_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    OutT* __restrict__ y,
    int M,
    int N,
    int K,
    float clamp_scale) {
    __shared__ float s_fp8_lut[256];
    for (int i = threadIdx.x; i < 256; i += BLK) {
        s_fp8_lut[i] = nc_fp8_e4m3_to_f32((uint8_t)i);
    }
    __syncthreads();

    int row = blockIdx.x;
    if (row >= N) return;
    int K16 = K >> 4;
    int K8 = K >> 3;
    int n_blocks = K >> 5;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const nc_u32x4_t* w16 = reinterpret_cast<const nc_u32x4_t*>(W_fp8 + (int64_t)row * K);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int p = threadIdx.x; p < K16; p += BLK) {
        nc_u32x4_t wv = __builtin_nontemporal_load(w16 + p);
        int blk = p >> 1;
        float sc = W_scale_f32
            ? W_scale_f32[(int64_t)row * n_blocks + blk]
            : nc_e8m0_to_f32(W_scale_u8[(int64_t)row * n_blocks + blk]);
        uint32_t u0 = wv[0], u1 = wv[1], u2 = wv[2], u3 = wv[3];
        nc_f32x2_t w0 = {s_fp8_lut[u0 & 0xFFu], s_fp8_lut[(u0 >> 8) & 0xFFu]};
        nc_f32x2_t w1 = {s_fp8_lut[(u0 >> 16) & 0xFFu], s_fp8_lut[u0 >> 24]};
        nc_f32x2_t w2 = {s_fp8_lut[u1 & 0xFFu], s_fp8_lut[(u1 >> 8) & 0xFFu]};
        nc_f32x2_t w3 = {s_fp8_lut[(u1 >> 16) & 0xFFu], s_fp8_lut[u1 >> 24]};
        nc_f32x2_t w4 = {s_fp8_lut[u2 & 0xFFu], s_fp8_lut[(u2 >> 8) & 0xFFu]};
        nc_f32x2_t w5 = {s_fp8_lut[(u2 >> 16) & 0xFFu], s_fp8_lut[u2 >> 24]};
        nc_f32x2_t w6 = {s_fp8_lut[u3 & 0xFFu], s_fp8_lut[(u3 >> 8) & 0xFFu]};
        nc_f32x2_t w7 = {s_fp8_lut[(u3 >> 16) & 0xFFu], s_fp8_lut[u3 >> 24]};
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                size_t xoff = (size_t)m * K8 + ((size_t)p << 1);
                uint4 xv0 = x4[xoff];
                uint4 xv1 = x4[xoff + 1];
                nc_f32x2_t a = nc_bf16x2_u32_to_vec2(xv0.x) * w0
                             + nc_bf16x2_u32_to_vec2(xv0.y) * w1
                             + nc_bf16x2_u32_to_vec2(xv0.z) * w2
                             + nc_bf16x2_u32_to_vec2(xv0.w) * w3
                             + nc_bf16x2_u32_to_vec2(xv1.x) * w4
                             + nc_bf16x2_u32_to_vec2(xv1.y) * w5
                             + nc_bf16x2_u32_to_vec2(xv1.z) * w6
                             + nc_bf16x2_u32_to_vec2(xv1.w) * w7;
                acc[m] = fmaf(a[0] + a[1], sc, acc[m]);
            }
        }
    }

    __shared__ float sm[BM][BLK >> 5];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = nc_wave32_sum(acc[m]);
            if (lane == 0) sm[m][wid] = v;
        }
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float s = (lane < (BLK >> 5)) ? sm[m][lane] : 0.0f;
                s = nc_wave32_sum(s);
                if (lane == 0) {
                    if constexpr (ApplyRelu2) {
                        s = nc_clamped_relu2(__bfloat162float(__float2bfloat16(s)), clamp_scale);
                    }
                    if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
                        y[(int64_t)m * N + row] = __float2bfloat16(s);
                    } else {
                        y[(int64_t)m * N + row] = s;
                    }
                }
            }
        }
    }
}

template <typename OutT, bool ApplyRelu2, int BM, int BLK>
__global__ void nemochonk_bf16_linear_2row_rpb_wave32_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int M,
    int N,
    int K,
    float clamp_scale) {
    int r0 = blockIdx.x * 2;
    if (r0 >= N) return;
    bool has1 = (r0 + 1) < N;
    int r1 = has1 ? (r0 + 1) : r0;
    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const nc_u32x4_t* w0p = reinterpret_cast<const nc_u32x4_t*>(W + (int64_t)r0 * K);
    const nc_u32x4_t* w1p = reinterpret_cast<const nc_u32x4_t*>(W + (int64_t)r1 * K);

    nc_f32x2_t a0[BM];
    nc_f32x2_t a1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        a0[m] = {0.0f, 0.0f};
        a1[m] = {0.0f, 0.0f};
    }

    for (int i = threadIdx.x; i < K8; i += BLK) {
        nc_u32x4_t wv0 = __builtin_nontemporal_load(w0p + i);
        nc_u32x4_t wv1 = __builtin_nontemporal_load(w1p + i);
        nc_f32x2_t u00 = nc_bf16x2_u32_to_vec2(wv0[0]);
        nc_f32x2_t u01 = nc_bf16x2_u32_to_vec2(wv0[1]);
        nc_f32x2_t u02 = nc_bf16x2_u32_to_vec2(wv0[2]);
        nc_f32x2_t u03 = nc_bf16x2_u32_to_vec2(wv0[3]);
        nc_f32x2_t u10 = nc_bf16x2_u32_to_vec2(wv1[0]);
        nc_f32x2_t u11 = nc_bf16x2_u32_to_vec2(wv1[1]);
        nc_f32x2_t u12 = nc_bf16x2_u32_to_vec2(wv1[2]);
        nc_f32x2_t u13 = nc_bf16x2_u32_to_vec2(wv1[3]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = x4[(size_t)m * K8 + i];
                nc_f32x2_t x0 = nc_bf16x2_u32_to_vec2(xv.x);
                nc_f32x2_t x1 = nc_bf16x2_u32_to_vec2(xv.y);
                nc_f32x2_t x2 = nc_bf16x2_u32_to_vec2(xv.z);
                nc_f32x2_t x3 = nc_bf16x2_u32_to_vec2(xv.w);
                a0[m] += x0 * u00 + x1 * u01 + x2 * u02 + x3 * u03;
                a1[m] += x0 * u10 + x1 * u11 + x2 * u12 + x3 * u13;
            }
        }
    }

    __shared__ float sm0[BM][BLK >> 5];
    __shared__ float sm1[BM][BLK >> 5];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v0 = nc_wave32_sum(a0[m][0] + a0[m][1]);
            float v1 = nc_wave32_sum(a1[m][0] + a1[m][1]);
            if (lane == 0) {
                sm0[m][wid] = v0;
                sm1[m][wid] = v1;
            }
        }
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float s0 = nc_wave32_sum((lane < (BLK >> 5)) ? sm0[m][lane] : 0.0f);
                float s1 = nc_wave32_sum((lane < (BLK >> 5)) ? sm1[m][lane] : 0.0f);
                if (lane == 0) {
                    if constexpr (ApplyRelu2) {
                        s0 = nc_clamped_relu2(__bfloat162float(__float2bfloat16(s0)), clamp_scale);
                        s1 = nc_clamped_relu2(__bfloat162float(__float2bfloat16(s1)), clamp_scale);
                    }
                    if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
                        y[(int64_t)m * N + r0] = __float2bfloat16(s0);
                        if (has1) y[(int64_t)m * N + r1] = __float2bfloat16(s1);
                    } else {
                        y[(int64_t)m * N + r0] = s0;
                        if (has1) y[(int64_t)m * N + r1] = s1;
                    }
                }
            }
        }
    }
}

template <typename OutT, bool ApplyRelu2, int BM, int BLK>
__global__ void nemochonk_mxfp8_linear_2row_rpb_wave32_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    OutT* __restrict__ y,
    int M,
    int N,
    int K,
    float clamp_scale) {
    __shared__ float s_fp8_lut[256];
    for (int i = threadIdx.x; i < 256; i += BLK) {
        s_fp8_lut[i] = nc_fp8_e4m3_to_f32((uint8_t)i);
    }
    __syncthreads();

    int r0 = blockIdx.x * 2;
    if (r0 >= N) return;
    bool has1 = (r0 + 1) < N;
    int r1 = has1 ? (r0 + 1) : r0;
    int K16 = K >> 4;
    int K8 = K >> 3;
    int n_blocks = K >> 5;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const nc_u32x4_t* w0p = reinterpret_cast<const nc_u32x4_t*>(W_fp8 + (int64_t)r0 * K);
    const nc_u32x4_t* w1p = reinterpret_cast<const nc_u32x4_t*>(W_fp8 + (int64_t)r1 * K);

    float a0[BM];
    float a1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }

    for (int p = threadIdx.x; p < K16; p += BLK) {
        nc_u32x4_t wv0 = __builtin_nontemporal_load(w0p + p);
        nc_u32x4_t wv1 = __builtin_nontemporal_load(w1p + p);
        int blk = p >> 1;
        float sc0 = W_scale_f32
            ? W_scale_f32[(int64_t)r0 * n_blocks + blk]
            : nc_e8m0_to_f32(W_scale_u8[(int64_t)r0 * n_blocks + blk]);
        float sc1 = W_scale_f32
            ? W_scale_f32[(int64_t)r1 * n_blocks + blk]
            : nc_e8m0_to_f32(W_scale_u8[(int64_t)r1 * n_blocks + blk]);
        nc_f32x2_t u0[8];
        nc_f32x2_t u1[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b0 = wv0[j];
            uint32_t b1 = wv1[j];
            u0[j * 2 + 0] = {s_fp8_lut[b0 & 0xFFu], s_fp8_lut[(b0 >> 8) & 0xFFu]};
            u0[j * 2 + 1] = {s_fp8_lut[(b0 >> 16) & 0xFFu], s_fp8_lut[b0 >> 24]};
            u1[j * 2 + 0] = {s_fp8_lut[b1 & 0xFFu], s_fp8_lut[(b1 >> 8) & 0xFFu]};
            u1[j * 2 + 1] = {s_fp8_lut[(b1 >> 16) & 0xFFu], s_fp8_lut[b1 >> 24]};
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                size_t xo = (size_t)m * K8 + ((size_t)p << 1);
                uint4 xv0 = x4[xo];
                uint4 xv1 = x4[xo + 1];
                nc_f32x2_t x0 = nc_bf16x2_u32_to_vec2(xv0.x);
                nc_f32x2_t x1 = nc_bf16x2_u32_to_vec2(xv0.y);
                nc_f32x2_t x2 = nc_bf16x2_u32_to_vec2(xv0.z);
                nc_f32x2_t x3 = nc_bf16x2_u32_to_vec2(xv0.w);
                nc_f32x2_t x4v = nc_bf16x2_u32_to_vec2(xv1.x);
                nc_f32x2_t x5 = nc_bf16x2_u32_to_vec2(xv1.y);
                nc_f32x2_t x6 = nc_bf16x2_u32_to_vec2(xv1.z);
                nc_f32x2_t x7 = nc_bf16x2_u32_to_vec2(xv1.w);
                nc_f32x2_t d0 = x0 * u0[0] + x1 * u0[1] + x2 * u0[2] + x3 * u0[3]
                              + x4v * u0[4] + x5 * u0[5] + x6 * u0[6] + x7 * u0[7];
                nc_f32x2_t d1 = x0 * u1[0] + x1 * u1[1] + x2 * u1[2] + x3 * u1[3]
                              + x4v * u1[4] + x5 * u1[5] + x6 * u1[6] + x7 * u1[7];
                a0[m] = fmaf(d0[0] + d0[1], sc0, a0[m]);
                a1[m] = fmaf(d1[0] + d1[1], sc1, a1[m]);
            }
        }
    }

    __shared__ float sm0[BM][BLK >> 5];
    __shared__ float sm1[BM][BLK >> 5];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v0 = nc_wave32_sum(a0[m]);
            float v1 = nc_wave32_sum(a1[m]);
            if (lane == 0) {
                sm0[m][wid] = v0;
                sm1[m][wid] = v1;
            }
        }
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float s0 = nc_wave32_sum((lane < (BLK >> 5)) ? sm0[m][lane] : 0.0f);
                float s1 = nc_wave32_sum((lane < (BLK >> 5)) ? sm1[m][lane] : 0.0f);
                if (lane == 0) {
                    if constexpr (ApplyRelu2) {
                        s0 = nc_clamped_relu2(__bfloat162float(__float2bfloat16(s0)), clamp_scale);
                        s1 = nc_clamped_relu2(__bfloat162float(__float2bfloat16(s1)), clamp_scale);
                    }
                    if constexpr (std::is_same<OutT, __hip_bfloat16>::value) {
                        y[(int64_t)m * N + r0] = __float2bfloat16(s0);
                        if (has1) y[(int64_t)m * N + r1] = __float2bfloat16(s1);
                    } else {
                        y[(int64_t)m * N + r0] = s0;
                        if (has1) y[(int64_t)m * N + r1] = s1;
                    }
                }
            }
        }
    }
}

__global__ void nemochonk_gdp_conv1d_silu_kernel(
    const __hip_bfloat16* __restrict__ x_in,
    const __hip_bfloat16* __restrict__ w_conv,
    __hip_bfloat16* __restrict__ conv_state,
    __hip_bfloat16* __restrict__ x_out,
    int T,
    int C,
    int kernel_size,
    __hip_bfloat16* __restrict__ conv_ckpts) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int state_len = kernel_size - 1;
    const __hip_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    __hip_bfloat16* st = conv_state + (int64_t)c * state_len;

    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]);

    __hip_bfloat16 s0 = st[0];
    __hip_bfloat16 s1 = st[1];
    __hip_bfloat16 s2 = st[2];

    for (int t = 0; t < T; ++t) {
        __hip_bfloat16 xt = x_in[(int64_t)t * C + c];
        float acc = __bfloat162float(s0) * w0 +
                    __bfloat162float(s1) * w1 +
                    __bfloat162float(s2) * w2 +
                    __bfloat162float(xt) * w3;
        x_out[(int64_t)t * C + c] = __float2bfloat16(nc_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (conv_ckpts) {
            __hip_bfloat16* ck = conv_ckpts + ((int64_t)t * C + c) * state_len;
            ck[0] = s0;
            ck[1] = s1;
            ck[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__global__ void nemochonk_gdp_conv1d_silu_batch_kernel(
    const __hip_bfloat16* __restrict__ x_in,
    const __hip_bfloat16* __restrict__ w_conv,
    __hip_bfloat16* const* __restrict__ conv_state_ptrs,
    const int32_t* __restrict__ d_slots,
    __hip_bfloat16* __restrict__ x_out,
    int C,
    int kernel_size) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C) return;
    int state_len = kernel_size - 1;
    const __hip_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    __hip_bfloat16* st = conv_state_ptrs[d_slots[b]] + (int64_t)c * state_len;

    __hip_bfloat16 s0 = st[0];
    __hip_bfloat16 s1 = st[1];
    __hip_bfloat16 s2 = st[2];
    __hip_bfloat16 xt = x_in[(int64_t)b * C + c];
    float acc = __bfloat162float(s0) * __bfloat162float(wc[0]) +
                __bfloat162float(s1) * __bfloat162float(wc[1]) +
                __bfloat162float(s2) * __bfloat162float(wc[2]) +
                __bfloat162float(xt) * __bfloat162float(wc[3]);
    x_out[(int64_t)b * C + c] = __float2bfloat16(nc_silu(acc));
    st[0] = s1;
    st[1] = s2;
    st[2] = xt;
}

__global__ void nemochonk_gdp_conv1d_silu_qkv_kernel(
    const __hip_bfloat16* __restrict__ q_in,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ w_q,
    const __hip_bfloat16* __restrict__ w_k,
    const __hip_bfloat16* __restrict__ w_v,
    __hip_bfloat16* __restrict__ st_q,
    __hip_bfloat16* __restrict__ st_k,
    __hip_bfloat16* __restrict__ st_v,
    __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ k_out,
    __hip_bfloat16* __restrict__ v_out,
    int T,
    int Cq,
    int Ck,
    int Cv,
    int kernel_size,
    __hip_bfloat16* __restrict__ ck_q,
    __hip_bfloat16* __restrict__ ck_k,
    __hip_bfloat16* __restrict__ ck_v) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __hip_bfloat16* x_in;
    const __hip_bfloat16* w_conv;
    __hip_bfloat16* conv_state;
    __hip_bfloat16* x_out;
    __hip_bfloat16* conv_ckpts;
    int C, c;
    if (g < Cq) {
        c = g; C = Cq; x_in = q_in; w_conv = w_q; conv_state = st_q; x_out = q_out; conv_ckpts = ck_q;
    } else if (g < Cq + Ck) {
        c = g - Cq; C = Ck; x_in = k_in; w_conv = w_k; conv_state = st_k; x_out = k_out; conv_ckpts = ck_k;
    } else if (g < Cq + Ck + Cv) {
        c = g - Cq - Ck; C = Cv; x_in = v_in; w_conv = w_v; conv_state = st_v; x_out = v_out; conv_ckpts = ck_v;
    } else {
        return;
    }
    int state_len = kernel_size - 1;
    const __hip_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    __hip_bfloat16* st = conv_state + (int64_t)c * state_len;
    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]);
    __hip_bfloat16 s0 = st[0];
    __hip_bfloat16 s1 = st[1];
    __hip_bfloat16 s2 = st[2];
    for (int t = 0; t < T; ++t) {
        __hip_bfloat16 xt = x_in[(int64_t)t * C + c];
        float acc = __bfloat162float(s0) * w0 +
                    __bfloat162float(s1) * w1 +
                    __bfloat162float(s2) * w2 +
                    __bfloat162float(xt) * w3;
        x_out[(int64_t)t * C + c] = __float2bfloat16(nc_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (conv_ckpts) {
            __hip_bfloat16* ck = conv_ckpts + ((int64_t)t * C + c) * state_len;
            ck[0] = s0;
            ck[1] = s1;
            ck[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__global__ void nemochonk_gdp_conv1d_silu_qkv_batch_kernel(
    const __hip_bfloat16* __restrict__ q_in,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ w_q,
    const __hip_bfloat16* __restrict__ w_k,
    const __hip_bfloat16* __restrict__ w_v,
    __hip_bfloat16* const* __restrict__ st_q_ptrs,
    __hip_bfloat16* const* __restrict__ st_k_ptrs,
    __hip_bfloat16* const* __restrict__ st_v_ptrs,
    const int32_t* __restrict__ d_slots,
    __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ k_out,
    __hip_bfloat16* __restrict__ v_out,
    int Cq,
    int Ck,
    int Cv,
    int kernel_size) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    const __hip_bfloat16* x_in;
    const __hip_bfloat16* w_conv;
    __hip_bfloat16* st;
    __hip_bfloat16* x_out;
    int C, c;
    int state_len = kernel_size - 1;
    int sid = d_slots[b];
    if (g < Cq) {
        c = g; C = Cq; x_in = q_in; w_conv = w_q; st = st_q_ptrs[sid] + (int64_t)c * state_len; x_out = q_out;
    } else if (g < Cq + Ck) {
        c = g - Cq; C = Ck; x_in = k_in; w_conv = w_k; st = st_k_ptrs[sid] + (int64_t)c * state_len; x_out = k_out;
    } else if (g < Cq + Ck + Cv) {
        c = g - Cq - Ck; C = Cv; x_in = v_in; w_conv = w_v; st = st_v_ptrs[sid] + (int64_t)c * state_len; x_out = v_out;
    } else {
        return;
    }
    const __hip_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    __hip_bfloat16 s0 = st[0];
    __hip_bfloat16 s1 = st[1];
    __hip_bfloat16 s2 = st[2];
    __hip_bfloat16 xt = x_in[(int64_t)b * C + c];
    float acc = __bfloat162float(s0) * __bfloat162float(wc[0]) +
                __bfloat162float(s1) * __bfloat162float(wc[1]) +
                __bfloat162float(s2) * __bfloat162float(wc[2]) +
                __bfloat162float(xt) * __bfloat162float(wc[3]);
    x_out[(int64_t)b * C + c] = __float2bfloat16(nc_silu(acc));
    st[0] = s1;
    st[1] = s2;
    st[2] = xt;
}

__global__ void nemochonk_split_4_bf16_kernel(
    const __hip_bfloat16* __restrict__ src,
    __hip_bfloat16* __restrict__ dst0,
    __hip_bfloat16* __restrict__ dst1,
    __hip_bfloat16* __restrict__ dst2,
    __hip_bfloat16* __restrict__ dst3,
    int c0,
    int c1,
    int c2,
    int c3) {
    int t = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int total = c0 + c1 + c2 + c3;
    if (col >= total) return;
    __hip_bfloat16 v = src[(int64_t)t * total + col];
    if (col < c0) {
        dst0[(int64_t)t * c0 + col] = v;
    } else if (col < c0 + c1) {
        dst1[(int64_t)t * c1 + (col - c0)] = v;
    } else if (col < c0 + c1 + c2) {
        dst2[(int64_t)t * c2 + (col - c0 - c1)] = v;
    } else if (dst3) {
        dst3[(int64_t)t * c3 + (col - c0 - c1 - c2)] = v;
    }
}

__global__ void nemochonk_split_2_bf16_kernel(
    const __hip_bfloat16* __restrict__ src,
    __hip_bfloat16* __restrict__ dst0,
    __hip_bfloat16* __restrict__ dst1,
    int c0,
    int c1) {
    int t = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int total = c0 + c1;
    if (col >= total) return;
    __hip_bfloat16 v = src[(int64_t)t * total + col];
    if (col < c0) {
        dst0[(int64_t)t * c0 + col] = v;
    } else {
        dst1[(int64_t)t * c1 + (col - c0)] = v;
    }
}

__global__ void nemochonk_gdp_recurrence_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v,
    const __hip_bfloat16* __restrict__ decay_in,
    const __hip_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __hip_bfloat16* __restrict__ out,
    int T,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    float* __restrict__ ssm_ckpts) {
    int h = blockIdx.x;
    if (h >= n_heads) return;

    int sub = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[4][128];
    __shared__ float s_v[4][64];
    __shared__ float s_beta[4];
    __shared__ float s_decay_mult;
    __shared__ float s_red[32];

    float* S_h = ssm_state + (int64_t)h * d_v * d_k;
    float s_reg[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = sub + i * 8;
        if (r < d_v) {
            float4 fv = reinterpret_cast<const float4*>(S_h + (int64_t)r * d_k)[lane];
            s_reg[i][0] = fv.x;
            s_reg[i][1] = fv.y;
            s_reg[i][2] = fv.z;
            s_reg[i][3] = fv.w;
        }
    }

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float inv_sqrt_dk = rsqrtf((float)d_k);

    const bool fast_128x64 = (d_k == 128 && d_v == 64 && num_householder <= 4);
    const int c0 = lane * 4;

    for (int t = 0; t < T; ++t) {
        if (fast_128x64) {
            if (sub == 0) {
                const __hip_bfloat16* qp = q + ((int64_t)t * n_heads + h) * 128 + c0;
                float q0 = __bfloat162float(qp[0]);
                float q1 = __bfloat162float(qp[1]);
                float q2 = __bfloat162float(qp[2]);
                float q3 = __bfloat162float(qp[3]);
                float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
                float inv_qn = 1.0f / (sqrtf(nc_wave32_sum(q_sq)) + 1e-6f);
                s_q[c0 + 0] = q0 * inv_qn;
                s_q[c0 + 1] = q1 * inv_qn;
                s_q[c0 + 2] = q2 * inv_qn;
                s_q[c0 + 3] = q3 * inv_qn;
            } else if (sub <= num_householder) {
                int j = sub - 1;
                const __hip_bfloat16* kp = k + (((int64_t)t * n_heads + h) * num_householder + j) * 128 + c0;
                float k0 = __bfloat162float(kp[0]);
                float k1 = __bfloat162float(kp[1]);
                float k2 = __bfloat162float(kp[2]);
                float k3 = __bfloat162float(kp[3]);
                float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
                float inv_kn = 1.0f / (sqrtf(nc_wave32_sum(k_sq)) + 1e-6f);
                s_k[j][c0 + 0] = k0 * inv_kn;
                s_k[j][c0 + 1] = k1 * inv_kn;
                s_k[j][c0 + 2] = k2 * inv_kn;
                s_k[j][c0 + 3] = k3 * inv_kn;
            } else if (sub == 5) {
                for (int j = 0; j < num_householder; ++j) {
                    const __hip_bfloat16* vp = v + (((int64_t)t * n_heads + h) * num_householder + j) * 64;
                    s_v[j][lane] = __bfloat162float(vp[lane]);
                    s_v[j][lane + 32] = __bfloat162float(vp[lane + 32]);
                }
                if (lane == 0) {
                    float dec = __bfloat162float(decay_in[(int64_t)t * n_heads + h]);
                    float g = -a_exp * nc_softplus(dec + dt_b);
                    if (has_lower_bound && g < lower_bound) g = lower_bound;
                    s_decay_mult = expf(g);
                    for (int j = 0; j < num_householder; ++j) {
                        float b = __bfloat162float(beta_in[((int64_t)t * n_heads + h) * num_householder + j]);
                        s_beta[j] = nc_sigmoid(b);
                    }
                }
            }
            __syncthreads();
        } else {
            if (threadIdx.x == 0) {
                float dec = __bfloat162float(decay_in[(int64_t)t * n_heads + h]);
                float g = -a_exp * nc_softplus(dec + dt_b);
                if (has_lower_bound && g < lower_bound) g = lower_bound;
                s_decay_mult = expf(g);
                for (int j = 0; j < num_householder; ++j) {
                    float b = __bfloat162float(beta_in[((int64_t)t * n_heads + h) * num_householder + j]);
                    s_beta[j] = nc_sigmoid(b);
                }
            }
            if (threadIdx.x < d_k) {
                s_q[threadIdx.x] = __bfloat162float(q[((int64_t)t * n_heads + h) * d_k + threadIdx.x]);
            }
            __syncthreads();

            float q_sq = (threadIdx.x < d_k) ? (s_q[threadIdx.x] * s_q[threadIdx.x]) : 0.0f;
            float q_norm = sqrtf(nc_block_sum(q_sq, s_red)) + 1e-6f;
            if (threadIdx.x < d_k) s_q[threadIdx.x] /= q_norm;

            for (int j = 0; j < num_householder; ++j) {
                if (threadIdx.x < d_k) {
                    s_k[j][threadIdx.x] = __bfloat162float(
                        k[(((int64_t)t * n_heads + h) * num_householder + j) * d_k + threadIdx.x]);
                }
                if (threadIdx.x < d_v) {
                    s_v[j][threadIdx.x] = __bfloat162float(
                        v[(((int64_t)t * n_heads + h) * num_householder + j) * d_v + threadIdx.x]);
                }
                __syncthreads();
                float k_sq = (threadIdx.x < d_k) ? (s_k[j][threadIdx.x] * s_k[j][threadIdx.x]) : 0.0f;
                float k_norm = sqrtf(nc_block_sum(k_sq, s_red)) + 1e-6f;
                if (threadIdx.x < d_k) s_k[j][threadIdx.x] /= k_norm;
            }
            __syncthreads();
        }

        float dm = s_decay_mult;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_reg[i][0] *= dm;
            s_reg[i][1] *= dm;
            s_reg[i][2] *= dm;
            s_reg[i][3] *= dm;
        }

        for (int j = 0; j < num_householder; ++j) {
            float k0 = s_k[j][c0 + 0];
            float k1 = s_k[j][c0 + 1];
            float k2 = s_k[j][c0 + 2];
            float k3 = s_k[j][c0 + 3];
            float bj = s_beta[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = sub + i * 8;
                if (r < d_v) {
                    float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                    dot = nc_wave32_sum(dot);
                    float err = bj * (s_v[j][r] - dot);
                    s_reg[i][0] = fmaf(err, k0, s_reg[i][0]);
                    s_reg[i][1] = fmaf(err, k1, s_reg[i][1]);
                    s_reg[i][2] = fmaf(err, k2, s_reg[i][2]);
                    s_reg[i][3] = fmaf(err, k3, s_reg[i][3]);
                }
            }
        }

        float q0 = s_q[c0 + 0];
        float q1 = s_q[c0 + 1];
        float q2 = s_q[c0 + 2];
        float q3 = s_q[c0 + 3];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = sub + i * 8;
            if (r < d_v) {
                float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
                dot = nc_wave32_sum(dot);
                if (lane == 0) {
                    out[((int64_t)t * n_heads + h) * d_v + r] = __float2bfloat16(dot * inv_sqrt_dk);
                }
            }
        }
        if (ssm_ckpts) {
            float* C_h = ssm_ckpts + ((int64_t)t * n_heads + h) * d_v * d_k;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = sub + i * 8;
                if (r < d_v) {
                    float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
                    reinterpret_cast<float4*>(C_h + (int64_t)r * d_k)[lane] = fv;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = sub + i * 8;
        if (r < d_v) {
            float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
            reinterpret_cast<float4*>(S_h + (int64_t)r * d_k)[lane] = fv;
        }
    }
}

__global__ void nemochonk_gdp_recurrence_splitv_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v,
    const __hip_bfloat16* __restrict__ decay_in,
    const __hip_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __hip_bfloat16* __restrict__ out,
    int T,
    int n_heads,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    float* __restrict__ ssm_ckpts) {
    const int h = blockIdx.x;
    const int r_base = blockIdx.y * 8;
    if (h >= n_heads) return;

    const int sub = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][8];
    __shared__ float s_beta[3];
    __shared__ float s_decay_mult;

    float* S_h = ssm_state + (int64_t)h * 64 * 128;
    float s_reg[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = r_base + sub + i * 4;
        float4 fv = reinterpret_cast<const float4*>(S_h + (int64_t)r * 128)[lane];
        s_reg[i][0] = fv.x;
        s_reg[i][1] = fv.y;
        s_reg[i][2] = fv.z;
        s_reg[i][3] = fv.w;
    }

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float inv_sqrt_dk = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        if (sub == 0) {
            const __hip_bfloat16* qp = q + ((int64_t)t * n_heads + h) * 128 + c0;
            float q0 = __bfloat162float(qp[0]);
            float q1 = __bfloat162float(qp[1]);
            float q2 = __bfloat162float(qp[2]);
            float q3 = __bfloat162float(qp[3]);
            float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
            float inv_qn = 1.0f / (sqrtf(nc_wave32_sum(q_sq)) + 1e-6f);
            s_q[c0 + 0] = q0 * inv_qn;
            s_q[c0 + 1] = q1 * inv_qn;
            s_q[c0 + 2] = q2 * inv_qn;
            s_q[c0 + 3] = q3 * inv_qn;
            if (lane < 8) {
                for (int j = 0; j < num_householder; ++j) {
                    s_v[j][lane] = __bfloat162float(
                        v[(((int64_t)t * n_heads + h) * num_householder + j) * 64 + r_base + lane]);
                }
            }
            if (lane == 0) {
                float dec = __bfloat162float(decay_in[(int64_t)t * n_heads + h]);
                float g = -a_exp * nc_softplus(dec + dt_b);
                if (has_lower_bound && g < lower_bound) g = lower_bound;
                s_decay_mult = expf(g);
                for (int j = 0; j < num_householder; ++j) {
                    float b = __bfloat162float(beta_in[((int64_t)t * n_heads + h) * num_householder + j]);
                    s_beta[j] = nc_sigmoid(b);
                }
            }
        } else if (sub <= num_householder) {
            int j = sub - 1;
            const __hip_bfloat16* kp = k + (((int64_t)t * n_heads + h) * num_householder + j) * 128 + c0;
            float k0 = __bfloat162float(kp[0]);
            float k1 = __bfloat162float(kp[1]);
            float k2 = __bfloat162float(kp[2]);
            float k3 = __bfloat162float(kp[3]);
            float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            float inv_kn = 1.0f / (sqrtf(nc_wave32_sum(k_sq)) + 1e-6f);
            s_k[j][c0 + 0] = k0 * inv_kn;
            s_k[j][c0 + 1] = k1 * inv_kn;
            s_k[j][c0 + 2] = k2 * inv_kn;
            s_k[j][c0 + 3] = k3 * inv_kn;
        }
        __syncthreads();

        float dm = s_decay_mult;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            s_reg[i][0] *= dm;
            s_reg[i][1] *= dm;
            s_reg[i][2] *= dm;
            s_reg[i][3] *= dm;
        }

        for (int j = 0; j < num_householder; ++j) {
            float k0 = s_k[j][c0 + 0];
            float k1 = s_k[j][c0 + 1];
            float k2 = s_k[j][c0 + 2];
            float k3 = s_k[j][c0 + 3];
            float bj = s_beta[j];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int lr = sub + i * 4;
                float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                dot = nc_wave32_sum(dot);
                float err = bj * (s_v[j][lr] - dot);
                s_reg[i][0] = fmaf(err, k0, s_reg[i][0]);
                s_reg[i][1] = fmaf(err, k1, s_reg[i][1]);
                s_reg[i][2] = fmaf(err, k2, s_reg[i][2]);
                s_reg[i][3] = fmaf(err, k3, s_reg[i][3]);
            }
        }

        float q0 = s_q[c0 + 0];
        float q1 = s_q[c0 + 1];
        float q2 = s_q[c0 + 2];
        float q3 = s_q[c0 + 3];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = r_base + sub + i * 4;
            float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
            dot = nc_wave32_sum(dot);
            if (lane == 0) {
                out[((int64_t)t * n_heads + h) * 64 + r] = __float2bfloat16(dot * inv_sqrt_dk);
            }
        }
        if (ssm_ckpts) {
            float* C_h = ssm_ckpts + ((int64_t)t * n_heads + h) * 64 * 128;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int r = r_base + sub + i * 4;
                float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
                reinterpret_cast<float4*>(C_h + (int64_t)r * 128)[lane] = fv;
            }
        }
        if (t + 1 < T) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = r_base + sub + i * 4;
        float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
        reinterpret_cast<float4*>(S_h + (int64_t)r * 128)[lane] = fv;
    }
}

__global__ void nemochonk_gdp_recurrence_batch_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v,
    const __hip_bfloat16* __restrict__ decay_in,
    const __hip_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* const* __restrict__ ssm_state_ptrs,
    const int32_t* __restrict__ d_slots,
    __hip_bfloat16* __restrict__ out,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads) return;

    int sub = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[4][128];
    __shared__ float s_v[4][64];
    __shared__ float s_beta[4];
    __shared__ float s_decay_mult;
    __shared__ float s_red[32];

    float* S_h = ssm_state_ptrs[d_slots[b]] + (int64_t)h * d_v * d_k;
    float s_reg[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = sub + i * 8;
        if (r < d_v) {
            float4 fv = reinterpret_cast<const float4*>(S_h + (int64_t)r * d_k)[lane];
            s_reg[i][0] = fv.x;
            s_reg[i][1] = fv.y;
            s_reg[i][2] = fv.z;
            s_reg[i][3] = fv.w;
        }
    }

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float inv_sqrt_dk = rsqrtf((float)d_k);

    const int c0 = lane * 4;
    if (d_k == 128 && d_v == 64 && num_householder <= 4) {
        if (sub == 0) {
            const __hip_bfloat16* qp = q + ((int64_t)b * n_heads + h) * 128 + c0;
            float q0 = __bfloat162float(qp[0]);
            float q1 = __bfloat162float(qp[1]);
            float q2 = __bfloat162float(qp[2]);
            float q3 = __bfloat162float(qp[3]);
            float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
            float inv_qn = 1.0f / (sqrtf(nc_wave32_sum(q_sq)) + 1e-6f);
            s_q[c0 + 0] = q0 * inv_qn;
            s_q[c0 + 1] = q1 * inv_qn;
            s_q[c0 + 2] = q2 * inv_qn;
            s_q[c0 + 3] = q3 * inv_qn;
        } else if (sub <= num_householder) {
            int j = sub - 1;
            const __hip_bfloat16* kp = k + (((int64_t)b * n_heads + h) * num_householder + j) * 128 + c0;
            float k0 = __bfloat162float(kp[0]);
            float k1 = __bfloat162float(kp[1]);
            float k2 = __bfloat162float(kp[2]);
            float k3 = __bfloat162float(kp[3]);
            float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            float inv_kn = 1.0f / (sqrtf(nc_wave32_sum(k_sq)) + 1e-6f);
            s_k[j][c0 + 0] = k0 * inv_kn;
            s_k[j][c0 + 1] = k1 * inv_kn;
            s_k[j][c0 + 2] = k2 * inv_kn;
            s_k[j][c0 + 3] = k3 * inv_kn;
        } else if (sub == 5) {
            for (int j = 0; j < num_householder; ++j) {
                const __hip_bfloat16* vp = v + (((int64_t)b * n_heads + h) * num_householder + j) * 64;
                s_v[j][lane] = __bfloat162float(vp[lane]);
                s_v[j][lane + 32] = __bfloat162float(vp[lane + 32]);
            }
            if (lane == 0) {
                float dec = __bfloat162float(decay_in[(int64_t)b * n_heads + h]);
                float g = -a_exp * nc_softplus(dec + dt_b);
                if (has_lower_bound && g < lower_bound) g = lower_bound;
                s_decay_mult = expf(g);
                for (int j = 0; j < num_householder; ++j) {
                    float bv = __bfloat162float(beta_in[((int64_t)b * n_heads + h) * num_householder + j]);
                    s_beta[j] = nc_sigmoid(bv);
                }
            }
        }
        __syncthreads();
    } else {
        if (threadIdx.x == 0) {
            float dec = __bfloat162float(decay_in[(int64_t)b * n_heads + h]);
            float g = -a_exp * nc_softplus(dec + dt_b);
            if (has_lower_bound && g < lower_bound) g = lower_bound;
            s_decay_mult = expf(g);
            for (int j = 0; j < num_householder; ++j) {
                float bv = __bfloat162float(beta_in[((int64_t)b * n_heads + h) * num_householder + j]);
                s_beta[j] = nc_sigmoid(bv);
            }
        }
        if (threadIdx.x < d_k) {
            s_q[threadIdx.x] = __bfloat162float(q[((int64_t)b * n_heads + h) * d_k + threadIdx.x]);
        }
        __syncthreads();

        float q_sq = (threadIdx.x < d_k) ? (s_q[threadIdx.x] * s_q[threadIdx.x]) : 0.0f;
        float q_norm = sqrtf(nc_block_sum(q_sq, s_red)) + 1e-6f;
        if (threadIdx.x < d_k) s_q[threadIdx.x] /= q_norm;

        for (int j = 0; j < num_householder; ++j) {
            if (threadIdx.x < d_k) {
                s_k[j][threadIdx.x] = __bfloat162float(
                    k[(((int64_t)b * n_heads + h) * num_householder + j) * d_k + threadIdx.x]);
            }
            if (threadIdx.x < d_v) {
                s_v[j][threadIdx.x] = __bfloat162float(
                    v[(((int64_t)b * n_heads + h) * num_householder + j) * d_v + threadIdx.x]);
            }
            __syncthreads();
            float k_sq = (threadIdx.x < d_k) ? (s_k[j][threadIdx.x] * s_k[j][threadIdx.x]) : 0.0f;
            float k_norm = sqrtf(nc_block_sum(k_sq, s_red)) + 1e-6f;
            if (threadIdx.x < d_k) s_k[j][threadIdx.x] /= k_norm;
        }
        __syncthreads();
    }

    float dm = s_decay_mult;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_reg[i][0] *= dm;
        s_reg[i][1] *= dm;
        s_reg[i][2] *= dm;
        s_reg[i][3] *= dm;
    }

    for (int j = 0; j < num_householder; ++j) {
        float k0 = s_k[j][c0 + 0];
        float k1 = s_k[j][c0 + 1];
        float k2 = s_k[j][c0 + 2];
        float k3 = s_k[j][c0 + 3];
        float bj = s_beta[j];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = sub + i * 8;
            if (r < d_v) {
                float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                dot = nc_wave32_sum(dot);
                float err = bj * (s_v[j][r] - dot);
                s_reg[i][0] = fmaf(err, k0, s_reg[i][0]);
                s_reg[i][1] = fmaf(err, k1, s_reg[i][1]);
                s_reg[i][2] = fmaf(err, k2, s_reg[i][2]);
                s_reg[i][3] = fmaf(err, k3, s_reg[i][3]);
            }
        }
    }

    float q0 = s_q[c0 + 0];
    float q1 = s_q[c0 + 1];
    float q2 = s_q[c0 + 2];
    float q3 = s_q[c0 + 3];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = sub + i * 8;
        if (r < d_v) {
            float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
            dot = nc_wave32_sum(dot);
            if (lane == 0) {
                out[((int64_t)b * n_heads + h) * d_v + r] = __float2bfloat16(dot * inv_sqrt_dk);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = sub + i * 8;
        if (r < d_v) {
            float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
            reinterpret_cast<float4*>(S_h + (int64_t)r * d_k)[lane] = fv;
        }
    }
}

__global__ void nemochonk_gdp_gated_rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ y_in,
    const __hip_bfloat16* __restrict__ gate_in,
    const __hip_bfloat16* __restrict__ o_norm_w,
    __hip_bfloat16* __restrict__ out,
    int n_heads,
    int d_v,
    float eps) {
    int t = blockIdx.y;
    int h = blockIdx.x;
    int lane = threadIdx.x;
    if (lane >= 32) return;
    int64_t base = ((int64_t)t * n_heads + h) * d_v;
    int w_base = h * d_v;

    float sq = 0.0f;
    float z_reg[4];
    int n_iter = (d_v + 31) >> 5;
    for (int i = 0; i < n_iter; ++i) {
        int idx = lane + i * 32;
        if (idx < d_v) {
            float yv = __bfloat162float(y_in[base + idx]);
            float gv = __bfloat162float(gate_in[base + idx]);
            float zv = yv * nc_silu(gv);
            z_reg[i] = zv;
            sq += zv * zv;
        }
    }
    sq = nc_wave32_sum(sq);
    float inv_rms = rsqrtf(sq / (float)d_v + eps);
    for (int i = 0; i < n_iter; ++i) {
        int idx = lane + i * 32;
        if (idx < d_v) {
            float w = __bfloat162float(o_norm_w[w_base + idx]);
            out[base + idx] = __float2bfloat16(z_reg[i] * inv_rms * w);
        }
    }
}

__global__ void nemochonk_clamped_relu2_bf16_kernel(
    __hip_bfloat16* __restrict__ x,
    int n_elems,
    float clamp_scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float v = __bfloat162float(x[idx]);
    x[idx] = __float2bfloat16(nc_clamped_relu2(v, clamp_scale));
}

__global__ void nemochonk_rmsnorm_bf16_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ y,
    int dim,
    float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    const __hip_bfloat16* src = x + (int64_t)t * dim;
    __hip_bfloat16* dst = y + (int64_t)t * dim;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    float total = nc_block_sum(sq, smem);
    float inv_rms = rsqrtf(total / (float)dim + eps);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        dst[d] = __float2bfloat16(v * inv_rms * __bfloat162float(w[d]));
    }
}

__global__ void nemochonk_f32_to_bf16_kernel(
    const float* __restrict__ x,
    __hip_bfloat16* __restrict__ y,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    y[idx] = __float2bfloat16(x[idx]);
}

__global__ void nemochonk_mxfp8_dequant_bf16_kernel(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    __hip_bfloat16* __restrict__ out_bf16,
    int N,
    int K) {
    int64_t total_blocks = (int64_t)N * (int64_t)(K >> 5);
    int64_t blk_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk_idx >= total_blocks) return;
    float sc = W_scale_f32 ? W_scale_f32[blk_idx] : nc_e8m0_to_f32(W_scale_u8[blk_idx]);
    const uint4* src = reinterpret_cast<const uint4*>(W_fp8 + (blk_idx << 5));
    uint4* dst = reinterpret_cast<uint4*>(out_bf16 + (blk_idx << 5));
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint4 wv = nc_nt_load_u4(src + half);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        uint4 o0, o1;
        uint32_t* b0 = reinterpret_cast<uint32_t*>(&o0);
        uint32_t* b1 = reinterpret_cast<uint32_t*>(&o1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            b0[j] = nc_f32x2_to_bf16x2_u32(
                nc_fp8_e4m3_to_f32(wb[2 * j]) * sc,
                nc_fp8_e4m3_to_f32(wb[2 * j + 1]) * sc);
            b1[j] = nc_f32x2_to_bf16x2_u32(
                nc_fp8_e4m3_to_f32(wb[8 + 2 * j]) * sc,
                nc_fp8_e4m3_to_f32(wb[8 + 2 * j + 1]) * sc);
        }
        dst[half * 2 + 0] = o0;
        dst[half * 2 + 1] = o1;
    }
}

__global__ void nemochonk_moe_router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_wts,
    int32_t* __restrict__ topk_slot_ids,
    int num_experts,
    int topk,
    float routed_scale,
    bool bias_on_logits,
    int e_start,
    int e_count) {
    int t = blockIdx.x;
    const float* row = logits + (int64_t)t * num_experts;
    int32_t* out_ids = topk_ids + (int64_t)t * topk;
    float* out_wts = topk_wts + (int64_t)t * topk;
    int32_t* out_slots = topk_slot_ids ? (topk_slot_ids + (int64_t)t * topk) : nullptr;

    __shared__ float s_keys[1024];
    __shared__ float s_scores[1024];
    __shared__ float s_wval[32];
    __shared__ int32_t s_widx[32];
    __shared__ int32_t s_sel_ids[32];
    __shared__ float s_sel_scores[32];

    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        float l = row[e];
        float s = nc_sigmoid(l);
        float b = biases ? biases[e] : 0.0f;
        s_scores[e] = s;
        s_keys[e] = bias_on_logits ? (l + b) : (s + b);
    }
    __syncthreads();

    int lane = threadIdx.x & (warpSize - 1);
    int warp = threadIdx.x / warpSize;
    int n_warps = (blockDim.x + warpSize - 1) / warpSize;

    for (int k = 0; k < topk; ++k) {
        float bv = -1e30f;
        int32_t bi = num_experts;
        for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
            float kv = s_keys[e];
            if (kv > bv || (kv == bv && e < bi)) {
                bv = kv;
                bi = e;
            }
        }
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            float ov = __shfl_xor(bv, offset);
            int32_t oi = __shfl_xor(bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wval[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float wbv = (lane < n_warps) ? s_wval[lane] : -1e30f;
            int32_t wbi = (lane < n_warps) ? s_widx[lane] : num_experts;
            for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
                float ov = __shfl_xor(wbv, offset);
                int32_t oi = __shfl_xor(wbi, offset);
                if (ov > wbv || (ov == wbv && oi < wbi)) {
                    wbv = ov;
                    wbi = oi;
                }
            }
            if (lane == 0) {
                s_sel_ids[k] = wbi;
                s_sel_scores[k] = (wbi < num_experts) ? s_scores[wbi] : 0.0f;
                if (wbi < num_experts) s_keys[wbi] = -1e30f;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) sum += s_sel_scores[k];
        float inv_sum = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            int32_t eid = s_sel_ids[k];
            out_ids[k] = eid;
            out_wts[k] = s_sel_scores[k] * inv_sum;
            if (out_slots) {
                out_slots[k] = (eid >= e_start && eid < e_start + e_count) ? (eid - e_start) : -1;
            }
        }
    }
}

__global__ void nemochonk_mxfp4_expert_w1_clamped_relu2_kernel(
    const __hip_bfloat16* __restrict__ h_lat,
    const int32_t* __restrict__ slot_ids,
    const uint8_t* __restrict__ w1_packed,
    const uint8_t* __restrict__ w1_scale,
    __hip_bfloat16* __restrict__ inter_out,
    int topk,
    int I,
    int D_lat,
    float clamp_scale) {
    int k_idx = blockIdx.y;
    int t = blockIdx.z;
    int32_t sid = slot_ids[(int64_t)t * topk + k_idx];
    if (sid < 0) return;

    extern __shared__ __hip_bfloat16 s_x_bf16[];
    const __hip_bfloat16* x = h_lat + (int64_t)t * D_lat;
    int d8 = D_lat >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x_bf16);
    for (int i = threadIdx.x; i < d8; i += blockDim.x) {
        sx4[i] = x4[i];
    }
    __syncthreads();

    int sub_id = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int rows_per_block = blockDim.x >> 3;
    int row = blockIdx.x * rows_per_block + sub_id;
    if (row >= I) return;

    int half_d = D_lat >> 1;
    int n_blocks = D_lat >> 5;
    const uint8_t* w_row = w1_packed + ((int64_t)sid * I + row) * half_d;
    const uint8_t* s_row = w1_scale + ((int64_t)sid * I + row) * n_blocks;

    float acc = 0.0f;
    for (int blk = lane8; blk < n_blocks; blk += 8) {
        float sc = nc_e8m0_to_f32(s_row[blk]);
        const uint4 wv = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row) + blk);
        const uint4* xb = reinterpret_cast<const uint4*>(s_x_bf16 + (blk << 5));
        float blk_acc = nc_dot8_e2m1_bf16u4(wv.x, xb[0]);
        blk_acc += nc_dot8_e2m1_bf16u4(wv.y, xb[1]);
        blk_acc += nc_dot8_e2m1_bf16u4(wv.z, xb[2]);
        blk_acc += nc_dot8_e2m1_bf16u4(wv.w, xb[3]);
        acc = fmaf(blk_acc, sc, acc);
    }
    acc += __shfl_xor(acc, 4, 8);
    acc += __shfl_xor(acc, 2, 8);
    acc += __shfl_xor(acc, 1, 8);
    if (lane8 == 0) {
        inter_out[((int64_t)t * topk + k_idx) * I + row] = __float2bfloat16(nc_clamped_relu2(acc, clamp_scale));
    }
}

__global__ void nemochonk_mxfp4_expert_w2_splitk_kernel(
    const __hip_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ slot_ids,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ y_lat_f32,
    int topk,
    int D_lat,
    int I) {
    int k_idx = blockIdx.y;
    int t = blockIdx.z;
    int32_t sid = slot_ids[(int64_t)t * topk + k_idx];
    if (sid < 0) return;

    int subs_per_block = blockDim.x >> 5;
    int sub_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * subs_per_block + sub_in_block;
    if (row >= D_lat) return;

    float wt = topk_wts[(int64_t)t * topk + k_idx];
    int half_i = I >> 1;
    int n_blocks = I >> 5;
    const __hip_bfloat16* x = inter_in + ((int64_t)t * topk + k_idx) * I;
    const uint8_t* w_row = w2_packed + ((int64_t)sid * D_lat + row) * half_i;
    const uint8_t* s_row = w2_scale + ((int64_t)sid * D_lat + row) * n_blocks;

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        float sc = nc_e8m0_to_f32(s_row[blk]);
        const uint4 wv = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row) + blk);
        const uint4* xv4 = reinterpret_cast<const uint4*>(x + (blk << 5));
        float blk_acc = nc_dot8_e2m1_bf16u4(wv.x, xv4[0]);
        blk_acc += nc_dot8_e2m1_bf16u4(wv.y, xv4[1]);
        blk_acc += nc_dot8_e2m1_bf16u4(wv.z, xv4[2]);
        blk_acc += nc_dot8_e2m1_bf16u4(wv.w, xv4[3]);
        acc = fmaf(blk_acc, sc, acc);
    }
    acc = nc_wave32_sum(acc);
    if (lane == 0) {
        atomicAdd(&y_lat_f32[(int64_t)t * D_lat + row], acc * wt);
    }
}

__global__ void nemochonk_mxfp4_expert_w2_accum_kernel(
    const __hip_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ slot_ids,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    __hip_bfloat16* __restrict__ y_lat,
    int topk,
    int D_lat,
    int I) {
    int subs_per_block = blockDim.x >> 5;
    int sub_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * subs_per_block + sub_in_block;
    int t = blockIdx.y;
    if (row >= D_lat) return;

    int half_i = I >> 1;
    int n_blocks = I >> 5;
    float total = 0.0f;

    for (int k_idx = 0; k_idx < topk; ++k_idx) {
        int32_t sid = slot_ids[(int64_t)t * topk + k_idx];
        if (sid < 0) continue;
        float wt = topk_wts[(int64_t)t * topk + k_idx];
        const __hip_bfloat16* x = inter_in + ((int64_t)t * topk + k_idx) * I;
        const uint8_t* w_row = w2_packed + ((int64_t)sid * D_lat + row) * half_i;
        const uint8_t* s_row = w2_scale + ((int64_t)sid * D_lat + row) * n_blocks;

        float acc = 0.0f;
        for (int blk = lane; blk < n_blocks; blk += 32) {
            float sc = nc_e8m0_to_f32(s_row[blk]);
            const uint4 wv = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row) + blk);
            const uint4* xv4 = reinterpret_cast<const uint4*>(x + (blk << 5));
            float blk_acc = nc_dot8_e2m1_bf16u4(wv.x, xv4[0]);
            blk_acc += nc_dot8_e2m1_bf16u4(wv.y, xv4[1]);
            blk_acc += nc_dot8_e2m1_bf16u4(wv.z, xv4[2]);
            blk_acc += nc_dot8_e2m1_bf16u4(wv.w, xv4[3]);
            acc = fmaf(blk_acc, sc, acc);
        }
        total = fmaf(acc, wt, total);
    }
    total = nc_wave32_sum(total);
    if (lane == 0) {
        y_lat[(int64_t)t * D_lat + row] = __float2bfloat16(total);
    }
}

__global__ void nemochonk_moe_group_tokens_compact_kernel(
    const int32_t* __restrict__ slot_ids,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ sorted_pairs,
    int32_t* __restrict__ num_active,
    int total_pairs,
    int num_experts) {
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];
    if (threadIdx.x < num_experts) {
        s_counts[threadIdx.x] = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
        int32_t sid = slot_ids[i];
        if (sid >= 0 && sid < num_experts) {
            atomicAdd(&s_counts[sid], 1);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t acc = 0;
        int32_t na = 0;
        for (int e = 0; e < num_experts; ++e) {
            int32_t c = s_counts[e];
            if (c > 0) {
                active_experts[na] = e;
                active_offsets[na] = acc;
                s_cursor[e] = acc;
                acc += c;
                ++na;
            }
        }
        active_offsets[na] = acc;
        num_active[0] = na;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
        int32_t sid = slot_ids[i];
        if (sid >= 0 && sid < num_experts) {
            int32_t pos = atomicAdd(&s_cursor[sid], 1);
            sorted_pairs[pos] = i;
        }
    }
}

__global__ void nemochonk_mxfp4_expert_w1_grouped_small_kernel(
    const __hip_bfloat16* __restrict__ h_lat,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ num_active,
    const uint8_t* __restrict__ w1_packed,
    const uint8_t* __restrict__ w1_scale,
    __hip_bfloat16* __restrict__ inter_out,
    int topk,
    int I,
    int D_lat,
    float clamp_scale) {
    int aidx = blockIdx.y;
    if (aidx >= num_active[0]) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= I) return;

    int eid = active_experts[aidx];
    int start = active_offsets[aidx];
    int end = active_offsets[aidx + 1];
    if (start >= end) return;

    int half_d = D_lat >> 1;
    int n_blocks = D_lat >> 5;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w1_packed + ((int64_t)eid * I + row) * half_d);
    const uint8_t* s_row = w1_scale + ((int64_t)eid * I + row) * n_blocks;

    if (end - start == 1) {
        int pair = sorted_pairs[start];
        int tok = pair / topk;
        const __hip_bfloat16* x = h_lat + (int64_t)tok * D_lat;
        float acc = 0.0f;
        for (int blk = lane; blk < n_blocks; blk += 32) {
            float sc = nc_e8m0_to_f32(s_row[blk]);
            uint4 wv = nc_nt_load_u4(w_row4 + blk);
            const uint4* xb = reinterpret_cast<const uint4*>(x + (blk << 5));
            float blk_acc = nc_dot8_e2m1_bf16u4(wv.x, xb[0])
                          + nc_dot8_e2m1_bf16u4(wv.y, xb[1])
                          + nc_dot8_e2m1_bf16u4(wv.z, xb[2])
                          + nc_dot8_e2m1_bf16u4(wv.w, xb[3]);
            acc = fmaf(blk_acc, sc, acc);
        }
        acc = nc_wave32_sum(acc);
        if (lane == 0) {
            inter_out[(int64_t)pair * I + row] = __float2bfloat16(nc_clamped_relu2(acc, clamp_scale));
        }
        return;
    }

    constexpr int kTileM = 8;
    for (int m0 = start; m0 < end; m0 += kTileM) {
        int m_cnt = end - m0;
        if (m_cnt > kTileM) m_cnt = kTileM;
        int32_t pairs[kTileM];
        int32_t toks[kTileM];
        float acc[kTileM];
        for (int tm = 0; tm < m_cnt; ++tm) {
            int p = sorted_pairs[m0 + tm];
            pairs[tm] = p;
            toks[tm] = p / topk;
            acc[tm] = 0.0f;
        }
        for (int blk = lane; blk < n_blocks; blk += 32) {
            float sc = nc_e8m0_to_f32(s_row[blk]);
            uint4 wv = nc_nt_load_u4(w_row4 + blk);
            float wf[32];
            nc_unpack8_e2m1_f32(wv.x, wf + 0);
            nc_unpack8_e2m1_f32(wv.y, wf + 8);
            nc_unpack8_e2m1_f32(wv.z, wf + 16);
            nc_unpack8_e2m1_f32(wv.w, wf + 24);
            int blk_off = blk << 5;
            for (int tm = 0; tm < m_cnt; ++tm) {
                const uint4* xb = reinterpret_cast<const uint4*>(h_lat + (int64_t)toks[tm] * D_lat + blk_off);
                float blk_acc = nc_dot8_f32_bf16u4(wf + 0, xb[0])
                              + nc_dot8_f32_bf16u4(wf + 8, xb[1])
                              + nc_dot8_f32_bf16u4(wf + 16, xb[2])
                              + nc_dot8_f32_bf16u4(wf + 24, xb[3]);
                acc[tm] = fmaf(blk_acc, sc, acc[tm]);
            }
        }
        for (int tm = 0; tm < m_cnt; ++tm) {
            float v = nc_wave32_sum(acc[tm]);
            if (lane == 0) {
                inter_out[(int64_t)pairs[tm] * I + row] = __float2bfloat16(nc_clamped_relu2(v, clamp_scale));
            }
        }
    }
}

__global__ void nemochonk_mxfp4_expert_w2_grouped_small_kernel(
    const __hip_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ num_active,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ y_lat_f32,
    int topk,
    int D_lat,
    int I) {
    int aidx = blockIdx.y;
    if (aidx >= num_active[0]) return;

    int row = blockIdx.x;
    if (row >= D_lat) return;

    int eid = active_experts[aidx];
    int start = active_offsets[aidx];
    int end = active_offsets[aidx + 1];
    if (start >= end) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int half_i = I >> 1;
    int n_blocks = I >> 5;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w2_packed + ((int64_t)eid * D_lat + row) * half_i);
    const uint8_t* s_row = w2_scale + ((int64_t)eid * D_lat + row) * n_blocks;

    __shared__ float sm[8][4];

    if (end - start == 1) {
        int pair = sorted_pairs[start];
        int tok = pair / topk;
        float wt = topk_wts[pair];
        const __hip_bfloat16* x = inter_in + (int64_t)pair * I;
        float acc = 0.0f;
        for (int blk = threadIdx.x; blk < n_blocks; blk += 128) {
            float sc = nc_e8m0_to_f32(s_row[blk]);
            uint4 wv = nc_nt_load_u4(w_row4 + blk);
            const uint4* xv4 = reinterpret_cast<const uint4*>(x + (blk << 5));
            float blk_acc = nc_dot8_e2m1_bf16u4(wv.x, xv4[0])
                          + nc_dot8_e2m1_bf16u4(wv.y, xv4[1])
                          + nc_dot8_e2m1_bf16u4(wv.z, xv4[2])
                          + nc_dot8_e2m1_bf16u4(wv.w, xv4[3]);
            acc = fmaf(blk_acc, sc, acc);
        }
        acc = nc_wave32_sum(acc);
        if (lane == 0) sm[0][wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sm[0][lane] : 0.0f;
            s = nc_wave32_sum(s);
            if (lane == 0) {
                atomicAdd(&y_lat_f32[(int64_t)tok * D_lat + row], s * wt);
            }
        }
        return;
    }

    constexpr int kTileM = 8;
    for (int m0 = start; m0 < end; m0 += kTileM) {
        int m_cnt = end - m0;
        if (m_cnt > kTileM) m_cnt = kTileM;
        int32_t pairs[kTileM];
        float acc[kTileM];
        for (int tm = 0; tm < m_cnt; ++tm) {
            pairs[tm] = sorted_pairs[m0 + tm];
            acc[tm] = 0.0f;
        }
        for (int blk = threadIdx.x; blk < n_blocks; blk += 128) {
            float sc = nc_e8m0_to_f32(s_row[blk]);
            uint4 wv = nc_nt_load_u4(w_row4 + blk);
            float wf[32];
            nc_unpack8_e2m1_f32(wv.x, wf + 0);
            nc_unpack8_e2m1_f32(wv.y, wf + 8);
            nc_unpack8_e2m1_f32(wv.z, wf + 16);
            nc_unpack8_e2m1_f32(wv.w, wf + 24);
            int blk_off = blk << 5;
            for (int tm = 0; tm < m_cnt; ++tm) {
                const uint4* xv4 = reinterpret_cast<const uint4*>(inter_in + (int64_t)pairs[tm] * I + blk_off);
                float blk_acc = nc_dot8_f32_bf16u4(wf + 0, xv4[0])
                              + nc_dot8_f32_bf16u4(wf + 8, xv4[1])
                              + nc_dot8_f32_bf16u4(wf + 16, xv4[2])
                              + nc_dot8_f32_bf16u4(wf + 24, xv4[3]);
                acc[tm] = fmaf(blk_acc, sc, acc[tm]);
            }
        }
        for (int tm = 0; tm < m_cnt; ++tm) {
            float v = nc_wave32_sum(acc[tm]);
            if (lane == 0) sm[tm][wid] = v;
        }
        __syncthreads();
        if (wid == 0) {
            for (int tm = 0; tm < m_cnt; ++tm) {
                float s = (lane < 4) ? sm[tm][lane] : 0.0f;
                s = nc_wave32_sum(s);
                if (lane == 0) {
                    int pair = pairs[tm];
                    int tok = pair / topk;
                    atomicAdd(&y_lat_f32[(int64_t)tok * D_lat + row], s * topk_wts[pair]);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void nemochonk_moe_group_tokens_kernel(
    const int32_t* __restrict__ slot_ids,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_pairs,
    int total_pairs,
    int num_experts) {
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];
    if (threadIdx.x < num_experts) {
        s_counts[threadIdx.x] = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
        int32_t sid = slot_ids[i];
        if (sid >= 0 && sid < num_experts) {
            atomicAdd(&s_counts[sid], 1);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t acc = 0;
        for (int e = 0; e < num_experts; ++e) {
            expert_offsets[e] = acc;
            s_cursor[e] = acc;
            acc += s_counts[e];
        }
        expert_offsets[num_experts] = acc;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
        int32_t sid = slot_ids[i];
        if (sid >= 0 && sid < num_experts) {
            int32_t pos = atomicAdd(&s_cursor[sid], 1);
            sorted_pairs[pos] = i;
        }
    }
}

__global__ void nemochonk_mxfp4_expert_w1_grouped_kernel(
    const __hip_bfloat16* __restrict__ h_lat,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w1_packed,
    const uint8_t* __restrict__ w1_scale,
    __hip_bfloat16* __restrict__ inter_out,
    int topk,
    int I,
    int D_lat,
    float clamp_scale) {
    constexpr int kTileM = 16;
    int eid = blockIdx.y;
    int start = expert_offsets[eid];
    int end = expert_offsets[eid + 1];
    if (start >= end) return;

    int sub_id = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int rows_per_block = blockDim.x >> 3;
    int row = blockIdx.x * rows_per_block + sub_id;

    int half_d = D_lat >> 1;
    int n_blocks = D_lat >> 5;
    int d8 = D_lat >> 3;
    const uint8_t* w_row = (row < I) ? (w1_packed + ((int64_t)eid * I + row) * half_d) : nullptr;
    const uint8_t* s_row = (row < I) ? (w1_scale + ((int64_t)eid * I + row) * n_blocks) : nullptr;

    extern __shared__ __hip_bfloat16 s_x_tile[];
    __shared__ int32_t s_pairs[kTileM];

    for (int m0 = start; m0 < end; m0 += kTileM) {
        int m_cnt = end - m0;
        if (m_cnt > kTileM) m_cnt = kTileM;
        if (threadIdx.x < m_cnt) {
            s_pairs[threadIdx.x] = sorted_pairs[m0 + threadIdx.x];
        }
        __syncthreads();

        int total_v4 = m_cnt * d8;
        uint4* sx4 = reinterpret_cast<uint4*>(s_x_tile);
        for (int idx = threadIdx.x; idx < total_v4; idx += blockDim.x) {
            int tm = idx / d8;
            int off = idx - tm * d8;
            int tok = s_pairs[tm] / topk;
            sx4[idx] = reinterpret_cast<const uint4*>(h_lat + (int64_t)tok * D_lat)[off];
        }
        __syncthreads();

        if (row < I) {
            float acc[kTileM];
            #pragma unroll
            for (int tm = 0; tm < kTileM; ++tm) acc[tm] = 0.0f;

            for (int blk = lane8; blk < n_blocks; blk += 8) {
                float sc = nc_e8m0_to_f32(s_row[blk]);
                const uint4 wv = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row) + blk);
                int blk_off = blk << 5;
                for (int tm = 0; tm < m_cnt; ++tm) {
                    const uint4* xb = reinterpret_cast<const uint4*>(s_x_tile + (int64_t)tm * D_lat + blk_off);
                    float blk_acc = nc_dot8_e2m1_bf16u4(wv.x, xb[0]);
                    blk_acc += nc_dot8_e2m1_bf16u4(wv.y, xb[1]);
                    blk_acc += nc_dot8_e2m1_bf16u4(wv.z, xb[2]);
                    blk_acc += nc_dot8_e2m1_bf16u4(wv.w, xb[3]);
                    acc[tm] = fmaf(blk_acc, sc, acc[tm]);
                }
            }
            for (int tm = 0; tm < m_cnt; ++tm) {
                float v = acc[tm];
                v += __shfl_xor(v, 4, 8);
                v += __shfl_xor(v, 2, 8);
                v += __shfl_xor(v, 1, 8);
                if (lane8 == 0) {
                    int pair = s_pairs[tm];
                    inter_out[(int64_t)pair * I + row] = __float2bfloat16(nc_clamped_relu2(v, clamp_scale));
                }
            }
        }
        __syncthreads();
    }
}

__global__ void nemochonk_mxfp4_expert_w2_grouped_kernel(
    const __hip_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ y_lat_f32,
    int topk,
    int D_lat,
    int I) {
    constexpr int kTileM = 16;
    int eid = blockIdx.y;
    int start = expert_offsets[eid];
    int end = expert_offsets[eid + 1];
    if (start >= end) return;

    int subs_per_block = blockDim.x >> 5;
    int sub_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * subs_per_block + sub_in_block;

    int half_i = I >> 1;
    int n_blocks = I >> 5;
    const uint8_t* w_row = (row < D_lat) ? (w2_packed + ((int64_t)eid * D_lat + row) * half_i) : nullptr;
    const uint8_t* s_row = (row < D_lat) ? (w2_scale + ((int64_t)eid * D_lat + row) * n_blocks) : nullptr;

    __shared__ int32_t s_pairs[kTileM];
    __shared__ float s_wts[kTileM];

    for (int m0 = start; m0 < end; m0 += kTileM) {
        int m_cnt = end - m0;
        if (m_cnt > kTileM) m_cnt = kTileM;
        if (threadIdx.x < m_cnt) {
            int pair = sorted_pairs[m0 + threadIdx.x];
            s_pairs[threadIdx.x] = pair;
            s_wts[threadIdx.x] = topk_wts[pair];
        }
        __syncthreads();

        if (row < D_lat) {
            float acc[kTileM];
            #pragma unroll
            for (int tm = 0; tm < kTileM; ++tm) acc[tm] = 0.0f;

            for (int blk = lane; blk < n_blocks; blk += 32) {
                float sc = nc_e8m0_to_f32(s_row[blk]);
                const uint4 wv = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row) + blk);
                int blk_off = blk << 5;
                for (int tm = 0; tm < m_cnt; ++tm) {
                    const uint4* xv4 = reinterpret_cast<const uint4*>(inter_in + (int64_t)s_pairs[tm] * I + blk_off);
                    float blk_acc = nc_dot8_e2m1_bf16u4(wv.x, xv4[0]);
                    blk_acc += nc_dot8_e2m1_bf16u4(wv.y, xv4[1]);
                    blk_acc += nc_dot8_e2m1_bf16u4(wv.z, xv4[2]);
                    blk_acc += nc_dot8_e2m1_bf16u4(wv.w, xv4[3]);
                    acc[tm] = fmaf(blk_acc, sc, acc[tm]);
                }
            }
            for (int tm = 0; tm < m_cnt; ++tm) {
                float sum = nc_wave32_sum(acc[tm]);
                if (lane == 0) {
                    int tok = s_pairs[tm] / topk;
                    atomicAdd(&y_lat_f32[(int64_t)tok * D_lat + row], sum * s_wts[tm]);
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint2 nc_nt_load_u2(const uint2* p) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    uint2 r;
    r.x = __builtin_nontemporal_load(q + 0);
    r.y = __builtin_nontemporal_load(q + 1);
    return r;
}

__device__ __forceinline__ void nc_unpack8_e2m1_to_bf16(uint32_t w, float sc, short* dst) {
#if NC_IS_GFX11_RDNA3
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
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
    uint32_t* d2 = reinterpret_cast<uint32_t*>(dst);
    d2[0] = ((__float_as_uint(__uint_as_float((e01 & 0xFFFFu) << 16) * sc) >> 16) & 0xFFFFu) |
            (__float_as_uint(__uint_as_float((o01 & 0xFFFFu) << 16) * sc) & 0xFFFF0000u);
    d2[1] = ((__float_as_uint(__uint_as_float(e01 & 0xFFFF0000u) * sc) >> 16) & 0xFFFFu) |
            (__float_as_uint(__uint_as_float(o01 & 0xFFFF0000u) * sc) & 0xFFFF0000u);
    d2[2] = ((__float_as_uint(__uint_as_float((e23 & 0xFFFFu) << 16) * sc) >> 16) & 0xFFFFu) |
            (__float_as_uint(__uint_as_float((o23 & 0xFFFFu) << 16) * sc) & 0xFFFF0000u);
    d2[3] = ((__float_as_uint(__uint_as_float(e23 & 0xFFFF0000u) * sc) >> 16) & 0xFFFFu) |
            (__float_as_uint(__uint_as_float(o23 & 0xFFFF0000u) * sc) & 0xFFFF0000u);
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = nc_f32_to_bf16_bits(nc_e2m1_to_f32(w >> (i * 4)) * sc);
    }
#endif
}

__global__ void nemochonk_mxfp4_expert_w1_grouped_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ h_lat,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w1_packed,
    const uint8_t* __restrict__ w1_scale,
    __hip_bfloat16* __restrict__ inter_out,
    int topk,
    int I,
    int D_lat,
    float clamp_scale) {
#if NC_IS_GFX11_RDNA3
    const int eid = blockIdx.y;
    const int start = expert_offsets[eid];
    const int end = expert_offsets[eid + 1];
    if (start >= end) return;

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int row_base = blockIdx.x * 64;
    const int row = row_base + (wave & 3) * 16 + ml;
    const bool row_ok = (row < I);
    const int m_wave = wave >> 2;

    const int half_d = D_lat >> 1;
    const int n_blocks = D_lat >> 5;
    const uint8_t* w_exp = w1_packed + (int64_t)eid * I * half_d;
    const uint8_t* s_exp = w1_scale + (int64_t)eid * I * n_blocks;

    __shared__ __align__(32) short s_x[64][136];
    __shared__ __align__(32) short s_w[64][136];
    __shared__ int32_t s_pairs[64];
    __shared__ int32_t s_toks[64];

    const int ld_r0 = threadIdx.x >> 3;
    const int ld_c = threadIdx.x & 7;

    for (int m0 = start; m0 < end; m0 += 64) {
        int m_cnt = end - m0;
        if (m_cnt > 64) m_cnt = 64;
        if (threadIdx.x < m_cnt) {
            int p = sorted_pairs[m0 + threadIdx.x];
            s_pairs[threadIdx.x] = p;
            s_toks[threadIdx.x] = p / topk;
        }
        __syncthreads();

        nc_f32x8_t acc_a = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8_t acc_b = {0, 0, 0, 0, 0, 0, 0, 0};
        const int tok_a = m_wave * 16;
        const int tok_b = 32 + m_wave * 16;
        const bool has_a = (tok_a < m_cnt);
        const bool has_b = (tok_b < m_cnt);

        for (int blk0 = 0; blk0 < n_blocks; blk0 += 4) {
            const int k_base = blk0 << 5;
            const int k_sub = ld_c << 4;
            #pragma unroll
            for (int mg = 0; mg < 2; ++mg) {
                int tok = mg * 32 + ld_r0;
                uint4 xv0 = make_uint4(0, 0, 0, 0);
                uint4 xv1 = make_uint4(0, 0, 0, 0);
                if (tok < m_cnt && k_base + k_sub < D_lat) {
                    const uint4* xp = reinterpret_cast<const uint4*>(h_lat + (int64_t)s_toks[tok] * D_lat + k_base + k_sub);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                *reinterpret_cast<uint4*>(&s_x[tok][k_sub + 0]) = xv0;
                *reinterpret_cast<uint4*>(&s_x[tok][k_sub + 8]) = xv1;
            }
            const int blk = blk0 + (ld_c >> 1);
            #pragma unroll
            for (int rg = 0; rg < 2; ++rg) {
                int lr = rg * 32 + ld_r0;
                int gr = row_base + lr;
                if (gr < I && blk < n_blocks) {
                    const uint2 wv = nc_nt_load_u2(reinterpret_cast<const uint2*>(w_exp + (int64_t)gr * half_d + (blk0 << 4) + (ld_c << 3)));
                    const float sc = nc_e8m0_to_f32(s_exp[(int64_t)gr * n_blocks + blk]);
                    short* dst = &s_w[lr][k_sub];
                    nc_unpack8_e2m1_to_bf16(wv.x, sc, dst + 0);
                    nc_unpack8_e2m1_to_bf16(wv.y, sc, dst + 8);
                } else {
                    *reinterpret_cast<uint4*>(&s_w[lr][k_sub + 0]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_w[lr][k_sub + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            if (has_a) {
                const int w_off = (wave & 3) * 16 + ml;
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    nc_s16x16_t bv = *reinterpret_cast<const nc_s16x16_t*>(&s_w[w_off][kk]);
                    nc_s16x16_t av0 = *reinterpret_cast<const nc_s16x16_t*>(&s_x[tok_a + ml][kk]);
                    acc_a = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av0, bv, acc_a);
                    if (has_b) {
                        nc_s16x16_t av1 = *reinterpret_cast<const nc_s16x16_t*>(&s_x[tok_b + ml][kk]);
                        acc_b = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av1, bv, acc_b);
                    }
                }
            }
            __syncthreads();
        }

        if (row_ok && has_a) {
            const float* apa = reinterpret_cast<const float*>(&acc_a);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int tok = tok_a + 2 * j + half;
                if (tok < m_cnt) {
                    inter_out[(int64_t)s_pairs[tok] * I + row] = __float2bfloat16(nc_clamped_relu2(apa[j], clamp_scale));
                }
            }
            if (has_b) {
                const float* apb = reinterpret_cast<const float*>(&acc_b);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int tok = tok_b + 2 * j + half;
                    if (tok < m_cnt) {
                        inter_out[(int64_t)s_pairs[tok] * I + row] = __float2bfloat16(nc_clamped_relu2(apb[j], clamp_scale));
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)h_lat; (void)expert_offsets; (void)sorted_pairs; (void)w1_packed; (void)w1_scale;
    (void)inter_out; (void)topk; (void)I; (void)D_lat; (void)clamp_scale;
#endif
}

__global__ void nemochonk_mxfp4_expert_w2_grouped_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ y_lat_f32,
    int topk,
    int D_lat,
    int I) {
#if NC_IS_GFX11_RDNA3
    const int eid = blockIdx.y;
    const int start = expert_offsets[eid];
    const int end = expert_offsets[eid + 1];
    if (start >= end) return;

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int row_base = blockIdx.x * 64;
    const int row = row_base + (wave & 3) * 16 + ml;
    const bool row_ok = (row < D_lat);
    const int m_wave = wave >> 2;

    const int half_i = I >> 1;
    const int n_blocks = I >> 5;
    const uint8_t* w_exp = w2_packed + (int64_t)eid * D_lat * half_i;
    const uint8_t* s_exp = w2_scale + (int64_t)eid * D_lat * n_blocks;

    __shared__ __align__(32) short s_x[64][136];
    __shared__ __align__(32) short s_w[64][136];
    __shared__ int32_t s_pairs[64];
    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];

    const int ld_r0 = threadIdx.x >> 3;
    const int ld_c = threadIdx.x & 7;

    for (int m0 = start; m0 < end; m0 += 64) {
        int m_cnt = end - m0;
        if (m_cnt > 64) m_cnt = 64;
        if (threadIdx.x < m_cnt) {
            int p = sorted_pairs[m0 + threadIdx.x];
            s_pairs[threadIdx.x] = p;
            s_toks[threadIdx.x] = p / topk;
            s_wts[threadIdx.x] = topk_wts[p];
        }
        __syncthreads();

        nc_f32x8_t acc_a = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8_t acc_b = {0, 0, 0, 0, 0, 0, 0, 0};
        const int tok_a = m_wave * 16;
        const int tok_b = 32 + m_wave * 16;
        const bool has_a = (tok_a < m_cnt);
        const bool has_b = (tok_b < m_cnt);

        for (int blk0 = 0; blk0 < n_blocks; blk0 += 4) {
            const int k_base = blk0 << 5;
            const int k_sub = ld_c << 4;
            #pragma unroll
            for (int mg = 0; mg < 2; ++mg) {
                int tok = mg * 32 + ld_r0;
                uint4 xv0 = make_uint4(0, 0, 0, 0);
                uint4 xv1 = make_uint4(0, 0, 0, 0);
                if (tok < m_cnt && k_base + k_sub < I) {
                    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)s_pairs[tok] * I + k_base + k_sub);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                *reinterpret_cast<uint4*>(&s_x[tok][k_sub + 0]) = xv0;
                *reinterpret_cast<uint4*>(&s_x[tok][k_sub + 8]) = xv1;
            }
            const int blk = blk0 + (ld_c >> 1);
            #pragma unroll
            for (int rg = 0; rg < 2; ++rg) {
                int lr = rg * 32 + ld_r0;
                int gr = row_base + lr;
                if (gr < D_lat && blk < n_blocks) {
                    const uint2 wv = nc_nt_load_u2(reinterpret_cast<const uint2*>(w_exp + (int64_t)gr * half_i + (blk0 << 4) + (ld_c << 3)));
                    const float sc = nc_e8m0_to_f32(s_exp[(int64_t)gr * n_blocks + blk]);
                    short* dst = &s_w[lr][k_sub];
                    nc_unpack8_e2m1_to_bf16(wv.x, sc, dst + 0);
                    nc_unpack8_e2m1_to_bf16(wv.y, sc, dst + 8);
                } else {
                    *reinterpret_cast<uint4*>(&s_w[lr][k_sub + 0]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_w[lr][k_sub + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            if (has_a) {
                const int w_off = (wave & 3) * 16 + ml;
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    nc_s16x16_t bv = *reinterpret_cast<const nc_s16x16_t*>(&s_w[w_off][kk]);
                    nc_s16x16_t av0 = *reinterpret_cast<const nc_s16x16_t*>(&s_x[tok_a + ml][kk]);
                    acc_a = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av0, bv, acc_a);
                    if (has_b) {
                        nc_s16x16_t av1 = *reinterpret_cast<const nc_s16x16_t*>(&s_x[tok_b + ml][kk]);
                        acc_b = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av1, bv, acc_b);
                    }
                }
            }
            __syncthreads();
        }

        if (row_ok && has_a) {
            const float* apa = reinterpret_cast<const float*>(&acc_a);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int tok = tok_a + 2 * j + half;
                if (tok < m_cnt) {
                    atomicAdd(&y_lat_f32[(int64_t)s_toks[tok] * D_lat + row], apa[j] * s_wts[tok]);
                }
            }
            if (has_b) {
                const float* apb = reinterpret_cast<const float*>(&acc_b);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int tok = tok_b + 2 * j + half;
                    if (tok < m_cnt) {
                        atomicAdd(&y_lat_f32[(int64_t)s_toks[tok] * D_lat + row], apb[j] * s_wts[tok]);
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)inter_in; (void)expert_offsets; (void)sorted_pairs; (void)topk_wts;
    (void)w2_packed; (void)w2_scale; (void)y_lat_f32; (void)topk; (void)D_lat; (void)I;
#endif
}

__global__ void nemochonk_argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_id,
    int vocab_size) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    float best_v = -1e30f;
    int32_t best_i = 0;
    int v4 = vocab_size >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(logits);
    for (int i = threadIdx.x; i < v4; i += blockDim.x) {
        float4 fv = l4[i];
        int base = i << 2;
        if (fv.x > best_v) { best_v = fv.x; best_i = base; }
        if (fv.y > best_v) { best_v = fv.y; best_i = base + 1; }
        if (fv.z > best_v) { best_v = fv.z; best_i = base + 2; }
        if (fv.w > best_v) { best_v = fv.w; best_i = base + 3; }
    }
    for (int i = (v4 << 2) + threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    int lane = threadIdx.x & (warpSize - 1);
    int warp = threadIdx.x / warpSize;
    int n_warps = (blockDim.x + warpSize - 1) / warpSize;
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        float ov = __shfl_xor(best_v, offset);
        int32_t oi = __shfl_xor(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < n_warps) ? s_val[lane] : -1e30f;
        best_i = (lane < n_warps) ? s_idx[lane] : 0;
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            float ov = __shfl_xor(best_v, offset);
            int32_t oi = __shfl_xor(best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_id[0] = best_i;
    }
}

__global__ void nemochonk_argmax_f32_batch_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    int t = blockIdx.x;
    const float* row = logits + (int64_t)t * vocab_size;
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    int lane = threadIdx.x & (warpSize - 1);
    int warp = threadIdx.x / warpSize;
    int n_warps = (blockDim.x + warpSize - 1) / warpSize;
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        float ov = __shfl_xor(best_v, offset);
        int32_t oi = __shfl_xor(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < n_warps) ? s_val[lane] : -1e30f;
        best_i = (lane < n_warps) ? s_idx[lane] : 0;
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            float ov = __shfl_xor(best_v, offset);
            int32_t oi = __shfl_xor(best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_ids[t] = best_i;
    }
}

__global__ void nemochonk_embed_rows_kernel(
    const int32_t* __restrict__ tok_ids,
    const __hip_bfloat16* __restrict__ tok_emb,
    __hip_bfloat16* __restrict__ out,
    int dim) {
    int t = blockIdx.x;
    int tid = tok_ids[t];
    const __hip_bfloat16* src = tok_emb + (int64_t)tid * dim;
    __hip_bfloat16* dst = out + (int64_t)t * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        dst[d] = src[d];
    }
}

__global__ void nemochonk_concat_2d_bf16_kernel(
    const __hip_bfloat16* __restrict__ a,
    const __hip_bfloat16* __restrict__ b,
    __hip_bfloat16* __restrict__ out,
    int dim) {
    int t = blockIdx.x;
    const __hip_bfloat16* sa = a + (int64_t)t * dim;
    const __hip_bfloat16* sb = b + (int64_t)t * dim;
    __hip_bfloat16* dst = out + (int64_t)t * (2 * dim);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        dst[d] = sa[d];
        dst[dim + d] = sb[d];
    }
}

__global__ void nemochonk_residual_add_bf16_kernel(
    __hip_bfloat16* __restrict__ res,
    const __hip_bfloat16* __restrict__ a,
    const __hip_bfloat16* __restrict__ b,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float v = __bfloat162float(res[idx]) + __bfloat162float(a[idx]);
    if (b) v += __bfloat162float(b[idx]);
    res[idx] = __float2bfloat16(v);
}

}

void launch_nemochonk_embed_broadcast(
    const int32_t* tok_ids,
    const __hip_bfloat16* tok_emb,
    __hip_bfloat16* streams,
    int T,
    int dim,
    int num_residuals,
    hipStream_t stream) {
    nemochonk_embed_broadcast_kernel<<<T, 256, 0, stream>>>(tok_ids, tok_emb, streams, dim, num_residuals);
}

void launch_nemochonk_wide_residual_read_rmsnorm(
    const __hip_bfloat16* streams,
    const float* read_logit,
    const __hip_bfloat16* norm_w,
    __hip_bfloat16* out,
    int T,
    int dim,
    int num_residuals,
    float eps,
    hipStream_t stream) {
    nemochonk_wide_residual_read_rmsnorm_kernel<<<T, 256, 0, stream>>>(
        streams, read_logit, norm_w, out, dim, num_residuals, eps);
}

void launch_nemochonk_wide_residual_read(
    const __hip_bfloat16* streams,
    const float* read_logit,
    __hip_bfloat16* out,
    int T,
    int dim,
    int num_residuals,
    hipStream_t stream) {
    nemochonk_wide_residual_read_kernel<<<T, 256, 0, stream>>>(
        streams, read_logit, out, dim, num_residuals);
}

void launch_nemochonk_wide_residual_read_rmsnorm_dual(
    const __hip_bfloat16* streams,
    const float* read_logit0,
    const __hip_bfloat16* norm_w0,
    __hip_bfloat16* out0,
    const float* read_logit1,
    const __hip_bfloat16* norm_w1,
    __hip_bfloat16* out1,
    int T,
    int dim,
    int num_residuals,
    float eps,
    hipStream_t stream) {
    if ((dim & 7) == 0 && dim <= 4096) {
        nemochonk_wide_residual_read_rmsnorm_dual_kernel<<<T, 256, 0, stream>>>(
            streams, read_logit0, norm_w0, out0, read_logit1, norm_w1, out1, dim, num_residuals, eps);
        return;
    }
    launch_nemochonk_wide_residual_read_rmsnorm(streams, read_logit0, norm_w0, out0, T, dim, num_residuals, eps, stream);
    launch_nemochonk_wide_residual_read_rmsnorm(streams, read_logit1, norm_w1, out1, T, dim, num_residuals, eps, stream);
}

void launch_nemochonk_wide_residual_write(
    __hip_bfloat16* streams,
    const __hip_bfloat16* update,
    const __hip_bfloat16* extra_update,
    const float* write_logit,
    const float* retention_logit,
    int T,
    int dim,
    int num_residuals,
    float max_forget,
    hipStream_t stream) {
    nemochonk_wide_residual_write_kernel<<<T, 256, 0, stream>>>(
        streams, update, extra_update, write_logit, retention_logit, dim, num_residuals, max_forget);
}

template <typename OutT, bool ApplyRelu2>
static void dispatch_nemochonk_bf16_rpb_wave32(
    const __hip_bfloat16* x,
    const __hip_bfloat16* W,
    OutT* y,
    int T,
    int N,
    int K,
    float clamp_scale,
    hipStream_t stream) {
    if (T == 1) {
        nemochonk_bf16_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 1, 128><<<N, 128, 0, stream>>>(x, W, y, 1, N, K, clamp_scale);
    } else if (T == 2) {
        nemochonk_bf16_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 2, 128><<<N, 128, 0, stream>>>(x, W, y, 2, N, K, clamp_scale);
    } else if (T <= 4) {
        nemochonk_bf16_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 4, 128><<<N, 128, 0, stream>>>(x, W, y, T, N, K, clamp_scale);
    } else if (N >= 128) {
        int blocks = (N + 1) >> 1;
        nemochonk_bf16_linear_2row_rpb_wave32_kernel<OutT, ApplyRelu2, 8, 128><<<blocks, 128, 0, stream>>>(x, W, y, T, N, K, clamp_scale);
    } else {
        nemochonk_bf16_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 8, 128><<<N, 128, 0, stream>>>(x, W, y, T, N, K, clamp_scale);
    }
}

template <typename OutT, bool ApplyRelu2>
static void dispatch_nemochonk_mxfp8_rpb_wave32(
    const __hip_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    OutT* y,
    int T,
    int N,
    int K,
    float clamp_scale,
    hipStream_t stream) {
    if (K > 4096) {
        if (T == 1) {
            nemochonk_mxfp8_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 1, 128><<<N, 128, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, 1, N, K, clamp_scale);
        } else if (T == 2) {
            nemochonk_mxfp8_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 2, 128><<<N, 128, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, 2, N, K, clamp_scale);
        } else if (T <= 4 && N >= 128) {
            int blocks = (N + 1) >> 1;
            nemochonk_mxfp8_linear_2row_rpb_wave32_kernel<OutT, ApplyRelu2, 4, 128><<<blocks, 128, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
        } else if (T <= 4) {
            nemochonk_mxfp8_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 4, 128><<<N, 128, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
        } else if (N >= 128) {
            int blocks = (N + 1) >> 1;
            nemochonk_mxfp8_linear_2row_rpb_wave32_kernel<OutT, ApplyRelu2, 8, 128><<<blocks, 128, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
        } else {
            nemochonk_mxfp8_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 8, 128><<<N, 128, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
        }
        return;
    }
    if (T == 1) {
        nemochonk_mxfp8_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 1, 64><<<N, 64, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, 1, N, K, clamp_scale);
    } else if (T == 2) {
        nemochonk_mxfp8_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 2, 64><<<N, 64, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, 2, N, K, clamp_scale);
    } else if (T <= 4 && N >= 128) {
        int blocks = (N + 1) >> 1;
        nemochonk_mxfp8_linear_2row_rpb_wave32_kernel<OutT, ApplyRelu2, 4, 64><<<blocks, 64, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
    } else if (T <= 4) {
        nemochonk_mxfp8_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 4, 64><<<N, 64, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
    } else if (N >= 128) {
        int blocks = (N + 1) >> 1;
        nemochonk_mxfp8_linear_2row_rpb_wave32_kernel<OutT, ApplyRelu2, 8, 64><<<blocks, 64, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
    } else {
        nemochonk_mxfp8_linear_rpb_wave32_kernel<OutT, ApplyRelu2, 8, 64><<<N, 64, 0, stream>>>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
    }
}

void launch_nemochonk_bf16_linear(
    const __hip_bfloat16* x,
    const __hip_bfloat16* W,
    __hip_bfloat16* y,
    int T,
    int N,
    int K,
    hipStream_t stream,
    bool apply_clamped_relu2,
    float clamp_scale) {
    if (nc_host_is_gfx11_wmma() && T >= 1 && T <= 8 && (K & 7) == 0 && K >= 512 && N >= 64) {
        if (apply_clamped_relu2) {
            dispatch_nemochonk_bf16_rpb_wave32<__hip_bfloat16, true>(x, W, y, T, N, K, clamp_scale, stream);
        } else {
            dispatch_nemochonk_bf16_rpb_wave32<__hip_bfloat16, false>(x, W, y, T, N, K, clamp_scale, stream);
        }
        return;
    }
    int subs_per_block = 8;
    size_t smem = (size_t)T * (size_t)K * sizeof(__hip_bfloat16);
    if (T == 1 && (K & 7) == 0 && smem <= 49152u && N >= 256) {
        int rows_per_block = subs_per_block * 2;
        int blocks = (N + rows_per_block - 1) / rows_per_block;
        if (apply_clamped_relu2) {
            nemochonk_bf16_gemv_2row_smem_kernel<__hip_bfloat16, true><<<blocks, subs_per_block * 32, smem, stream>>>(x, W, y, N, K, clamp_scale);
        } else {
            nemochonk_bf16_gemv_2row_smem_kernel<__hip_bfloat16, false><<<blocks, subs_per_block * 32, smem, stream>>>(x, W, y, N, K, clamp_scale);
        }
        return;
    }
    int blocks = (N + subs_per_block - 1) / subs_per_block;
    if (T >= 1 && T <= 8 && smem <= 49152u) {
        if (apply_clamped_relu2) {
            nemochonk_bf16_linear_smem_kernel<__hip_bfloat16, true><<<blocks, subs_per_block * 32, smem, stream>>>(x, W, y, T, N, K, clamp_scale);
        } else {
            nemochonk_bf16_linear_smem_kernel<__hip_bfloat16, false><<<blocks, subs_per_block * 32, smem, stream>>>(x, W, y, T, N, K, clamp_scale);
        }
    } else {
        if (apply_clamped_relu2) {
            nemochonk_bf16_linear_direct_kernel<__hip_bfloat16, true><<<blocks, subs_per_block * 32, 0, stream>>>(x, W, y, T, N, K, clamp_scale);
        } else {
            nemochonk_bf16_linear_direct_kernel<__hip_bfloat16, false><<<blocks, subs_per_block * 32, 0, stream>>>(x, W, y, T, N, K, clamp_scale);
        }
    }
}

void launch_nemochonk_bf16_linear_f32(
    const __hip_bfloat16* x,
    const __hip_bfloat16* W,
    float* y,
    int T,
    int N,
    int K,
    hipStream_t stream) {
    if (nc_host_is_gfx11_wmma() && T >= 1 && T <= 8 && (K & 7) == 0 && K >= 512 && N >= 64) {
        dispatch_nemochonk_bf16_rpb_wave32<float, false>(x, W, y, T, N, K, 16.0f, stream);
        return;
    }
    int subs_per_block = 8;
    size_t smem = (size_t)T * (size_t)K * sizeof(__hip_bfloat16);
    if (T == 1 && (K & 7) == 0 && smem <= 49152u && N >= 256) {
        int rows_per_block = subs_per_block * 2;
        int blocks = (N + rows_per_block - 1) / rows_per_block;
        nemochonk_bf16_gemv_2row_smem_kernel<float, false><<<blocks, subs_per_block * 32, smem, stream>>>(x, W, y, N, K, 16.0f);
        return;
    }
    int blocks = (N + subs_per_block - 1) / subs_per_block;
    if (T >= 1 && T <= 8 && smem <= 49152u) {
        nemochonk_bf16_linear_smem_kernel<float, false><<<blocks, subs_per_block * 32, smem, stream>>>(x, W, y, T, N, K, 16.0f);
    } else {
        nemochonk_bf16_linear_direct_kernel<float, false><<<blocks, subs_per_block * 32, 0, stream>>>(x, W, y, T, N, K, 16.0f);
    }
}

void launch_nemochonk_bf16_gemv(
    const __hip_bfloat16* x,
    const __hip_bfloat16* W,
    __hip_bfloat16* y,
    int N,
    int K,
    hipStream_t stream) {
    launch_nemochonk_bf16_linear(x, W, y, 1, N, K, stream);
}

void launch_nemochonk_bf16_gemv_f32(
    const __hip_bfloat16* x,
    const __hip_bfloat16* W,
    float* y,
    int N,
    int K,
    hipStream_t stream) {
    launch_nemochonk_bf16_linear_f32(x, W, y, 1, N, K, stream);
}

void launch_nemochonk_mxfp8_linear(
    const __hip_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    __hip_bfloat16* y,
    int T,
    int N,
    int K,
    hipStream_t stream,
    bool apply_clamped_relu2,
    float clamp_scale) {
    if (nc_host_is_gfx11_wmma() && T >= 1 && T <= 8 && (K & 31) == 0 && K >= 512 && N >= 64) {
        if (apply_clamped_relu2) {
            dispatch_nemochonk_mxfp8_rpb_wave32<__hip_bfloat16, true>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale, stream);
        } else {
            dispatch_nemochonk_mxfp8_rpb_wave32<__hip_bfloat16, false>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale, stream);
        }
        return;
    }
    int subs_per_block = 8;
    if (T == 1 && (K & 31) == 0 && (size_t)K * sizeof(__hip_bfloat16) <= 48128u && N >= 256) {
        int rows_per_block = subs_per_block * 2;
        int blocks = (N + rows_per_block - 1) / rows_per_block;
        size_t smem = (size_t)K * sizeof(__hip_bfloat16);
        if (apply_clamped_relu2) {
            nemochonk_mxfp8_gemv_2row_smem_kernel<__hip_bfloat16, true><<<blocks, subs_per_block * 32, smem, stream>>>(
                x, W_fp8, W_scale_f32, W_scale_u8, y, N, K, clamp_scale);
        } else {
            nemochonk_mxfp8_gemv_2row_smem_kernel<__hip_bfloat16, false><<<blocks, subs_per_block * 32, smem, stream>>>(
                x, W_fp8, W_scale_f32, W_scale_u8, y, N, K, clamp_scale);
        }
        return;
    }
    if (T >= 1 && T <= 8 && (K & 31) == 0) {
        int blocks = (N + subs_per_block - 1) / subs_per_block;
        size_t smem = (size_t)T * (size_t)K * sizeof(__hip_bfloat16);
        if (smem <= 48128u) {
            if (apply_clamped_relu2) {
                nemochonk_mxfp8_linear_smem_kernel<__hip_bfloat16, true><<<blocks, subs_per_block * 32, smem, stream>>>(
                    x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
            } else {
                nemochonk_mxfp8_linear_smem_kernel<__hip_bfloat16, false><<<blocks, subs_per_block * 32, smem, stream>>>(
                    x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
            }
        } else {
            if (apply_clamped_relu2) {
                nemochonk_mxfp8_linear_fast_kernel<__hip_bfloat16, true><<<blocks, subs_per_block * 32, 0, stream>>>(
                    x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
            } else {
                nemochonk_mxfp8_linear_fast_kernel<__hip_bfloat16, false><<<blocks, subs_per_block * 32, 0, stream>>>(
                    x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
            }
        }
        return;
    }
    dim3 grid((N + subs_per_block - 1) / subs_per_block, T);
    if (apply_clamped_relu2) {
        nemochonk_mxfp8_linear_kernel<__hip_bfloat16, true><<<grid, subs_per_block * 32, 0, stream>>>(
            x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
    } else {
        nemochonk_mxfp8_linear_kernel<__hip_bfloat16, false><<<grid, subs_per_block * 32, 0, stream>>>(
            x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, clamp_scale);
    }
}

void launch_nemochonk_mxfp8_linear_f32(
    const __hip_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    float* y,
    int T,
    int N,
    int K,
    hipStream_t stream) {
    if (nc_host_is_gfx11_wmma() && T >= 1 && T <= 8 && (K & 31) == 0 && K >= 512 && N >= 64) {
        dispatch_nemochonk_mxfp8_rpb_wave32<float, false>(x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, 16.0f, stream);
        return;
    }
    int subs_per_block = 8;
    if (T == 1 && (K & 31) == 0 && (size_t)K * sizeof(__hip_bfloat16) <= 48128u && N >= 256) {
        int rows_per_block = subs_per_block * 2;
        int blocks = (N + rows_per_block - 1) / rows_per_block;
        size_t smem = (size_t)K * sizeof(__hip_bfloat16);
        nemochonk_mxfp8_gemv_2row_smem_kernel<float, false><<<blocks, subs_per_block * 32, smem, stream>>>(
            x, W_fp8, W_scale_f32, W_scale_u8, y, N, K, 16.0f);
        return;
    }
    if (T >= 1 && T <= 8 && (K & 31) == 0) {
        int blocks = (N + subs_per_block - 1) / subs_per_block;
        size_t smem = (size_t)T * (size_t)K * sizeof(__hip_bfloat16);
        if (smem <= 48128u) {
            nemochonk_mxfp8_linear_smem_kernel<float, false><<<blocks, subs_per_block * 32, smem, stream>>>(
                x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, 16.0f);
        } else {
            nemochonk_mxfp8_linear_fast_kernel<float, false><<<blocks, subs_per_block * 32, 0, stream>>>(
                x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, 16.0f);
        }
        return;
    }
    dim3 grid((N + subs_per_block - 1) / subs_per_block, T);
    nemochonk_mxfp8_linear_kernel<float, false><<<grid, subs_per_block * 32, 0, stream>>>(
        x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K, 16.0f);
}

void launch_nemochonk_gdp_conv1d_silu_batch(
    const __hip_bfloat16* x_in,
    const __hip_bfloat16* w_conv,
    __hip_bfloat16* const* conv_state_ptrs,
    const int32_t* d_slots,
    __hip_bfloat16* x_out,
    int B,
    int C,
    int kernel_size,
    hipStream_t stream) {
    dim3 grid((C + 255) / 256, B);
    nemochonk_gdp_conv1d_silu_batch_kernel<<<grid, 256, 0, stream>>>(
        x_in, w_conv, conv_state_ptrs, d_slots, x_out, C, kernel_size);
}

void launch_nemochonk_gdp_recurrence_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    const __hip_bfloat16* decay_in,
    const __hip_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    float* const* ssm_state_ptrs,
    const int32_t* d_slots,
    __hip_bfloat16* out,
    int B,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream) {
    dim3 grid(n_heads, B);
    nemochonk_gdp_recurrence_batch_kernel<<<grid, 256, 0, stream>>>(
        q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state_ptrs, d_slots, out,
        n_heads, d_k, d_v, num_householder, has_lower_bound, lower_bound);
}

void launch_nemochonk_gdp_conv1d_silu(
    const __hip_bfloat16* x_in,
    const __hip_bfloat16* w_conv,
    __hip_bfloat16* conv_state,
    __hip_bfloat16* x_out,
    int T,
    int C,
    int kernel_size,
    hipStream_t stream,
    __hip_bfloat16* conv_ckpts) {
    int blocks = (C + 255) / 256;
    nemochonk_gdp_conv1d_silu_kernel<<<blocks, 256, 0, stream>>>(
        x_in, w_conv, conv_state, x_out, T, C, kernel_size, conv_ckpts);
}

void launch_nemochonk_gdp_conv1d_silu_qkv(
    const __hip_bfloat16* q_in,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* w_q,
    const __hip_bfloat16* w_k,
    const __hip_bfloat16* w_v,
    __hip_bfloat16* st_q,
    __hip_bfloat16* st_k,
    __hip_bfloat16* st_v,
    __hip_bfloat16* q_out,
    __hip_bfloat16* k_out,
    __hip_bfloat16* v_out,
    int T,
    int Cq,
    int Ck,
    int Cv,
    int kernel_size,
    hipStream_t stream,
    __hip_bfloat16* ck_q,
    __hip_bfloat16* ck_k,
    __hip_bfloat16* ck_v) {
    int total = Cq + Ck + Cv;
    int blocks = (total + 255) / 256;
    nemochonk_gdp_conv1d_silu_qkv_kernel<<<blocks, 256, 0, stream>>>(
        q_in, k_in, v_in, w_q, w_k, w_v, st_q, st_k, st_v, q_out, k_out, v_out,
        T, Cq, Ck, Cv, kernel_size, ck_q, ck_k, ck_v);
}

void launch_nemochonk_gdp_conv1d_silu_qkv_batch(
    const __hip_bfloat16* q_in,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* w_q,
    const __hip_bfloat16* w_k,
    const __hip_bfloat16* w_v,
    __hip_bfloat16* const* st_q_ptrs,
    __hip_bfloat16* const* st_k_ptrs,
    __hip_bfloat16* const* st_v_ptrs,
    const int32_t* d_slots,
    __hip_bfloat16* q_out,
    __hip_bfloat16* k_out,
    __hip_bfloat16* v_out,
    int B,
    int Cq,
    int Ck,
    int Cv,
    int kernel_size,
    hipStream_t stream) {
    int total = Cq + Ck + Cv;
    dim3 grid((total + 255) / 256, B);
    nemochonk_gdp_conv1d_silu_qkv_batch_kernel<<<grid, 256, 0, stream>>>(
        q_in, k_in, v_in, w_q, w_k, w_v, st_q_ptrs, st_k_ptrs, st_v_ptrs, d_slots,
        q_out, k_out, v_out, Cq, Ck, Cv, kernel_size);
}

void launch_nemochonk_split_4_bf16(
    const __hip_bfloat16* src,
    __hip_bfloat16* dst0,
    __hip_bfloat16* dst1,
    __hip_bfloat16* dst2,
    __hip_bfloat16* dst3,
    int T,
    int c0,
    int c1,
    int c2,
    int c3,
    hipStream_t stream) {
    int total = c0 + c1 + c2 + c3;
    dim3 grid((total + 255) / 256, T);
    nemochonk_split_4_bf16_kernel<<<grid, 256, 0, stream>>>(src, dst0, dst1, dst2, dst3, c0, c1, c2, c3);
}

void launch_nemochonk_split_2_bf16(
    const __hip_bfloat16* src,
    __hip_bfloat16* dst0,
    __hip_bfloat16* dst1,
    int T,
    int c0,
    int c1,
    hipStream_t stream) {
    int total = c0 + c1;
    dim3 grid((total + 255) / 256, T);
    nemochonk_split_2_bf16_kernel<<<grid, 256, 0, stream>>>(src, dst0, dst1, c0, c1);
}

void launch_nemochonk_gdp_recurrence(
    const __hip_bfloat16* q,
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    const __hip_bfloat16* decay_in,
    const __hip_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    float* ssm_state,
    __hip_bfloat16* out,
    int T,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream,
    float* ssm_ckpts) {
    if (d_k == 128 && d_v == 64 && num_householder <= 3) {
        dim3 grid(n_heads, 8);
        nemochonk_gdp_recurrence_splitv_kernel<<<grid, 128, 0, stream>>>(
            q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state, out,
            T, n_heads, num_householder, has_lower_bound, lower_bound, ssm_ckpts);
        return;
    }
    nemochonk_gdp_recurrence_kernel<<<n_heads, 256, 0, stream>>>(
        q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state, out,
        T, n_heads, d_k, d_v, num_householder, has_lower_bound, lower_bound, ssm_ckpts);
}

void launch_nemochonk_gdp_gated_rmsnorm(
    const __hip_bfloat16* y_in,
    const __hip_bfloat16* gate_in,
    const __hip_bfloat16* o_norm_w,
    __hip_bfloat16* out,
    int T,
    int n_heads,
    int d_v,
    float eps,
    hipStream_t stream) {
    dim3 grid(n_heads, T);
    nemochonk_gdp_gated_rmsnorm_kernel<<<grid, 32, 0, stream>>>(y_in, gate_in, o_norm_w, out, n_heads, d_v, eps);
}

void launch_nemochonk_clamped_relu2_bf16(
    __hip_bfloat16* x,
    int n_elems,
    float clamp_scale,
    hipStream_t stream) {
    int blocks = (n_elems + 255) / 256;
    nemochonk_clamped_relu2_bf16_kernel<<<blocks, 256, 0, stream>>>(x, n_elems, clamp_scale);
}

void launch_nemochonk_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* y,
    int T,
    int dim,
    float eps,
    hipStream_t stream) {
    nemochonk_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(x, w, y, dim, eps);
}

void launch_nemochonk_f32_to_bf16(
    const float* x,
    __hip_bfloat16* y,
    int n_elems,
    hipStream_t stream) {
    int blocks = (n_elems + 255) / 256;
    nemochonk_f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(x, y, n_elems);
}

void launch_nemochonk_mxfp8_dequant_bf16(
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    __hip_bfloat16* out_bf16,
    int N,
    int K,
    hipStream_t stream) {
    int64_t total_blocks = (int64_t)N * (int64_t)(K >> 5);
    int threads = 256;
    int grid = (int)((total_blocks + threads - 1) / threads);
    nemochonk_mxfp8_dequant_bf16_kernel<<<grid, threads, 0, stream>>>(
        W_fp8, W_scale_f32, W_scale_u8, out_bf16, N, K);
}

void launch_nemochonk_moe_router_topk(
    const float* logits,
    const float* biases,
    int32_t* topk_ids,
    float* topk_wts,
    int T,
    int num_experts,
    int topk,
    float routed_scale,
    bool bias_on_logits,
    hipStream_t stream,
    int32_t* topk_slot_ids,
    int e_start,
    int e_count) {
    int ec = (e_count > 0) ? e_count : num_experts;
    nemochonk_moe_router_topk_kernel<<<T, 256, 0, stream>>>(
        logits, biases, topk_ids, topk_wts, topk_slot_ids,
        num_experts, topk, routed_scale, bias_on_logits, e_start, ec);
}

void launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
    const __hip_bfloat16* h_lat,
    const int32_t* slot_ids,
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    __hip_bfloat16* inter_out,
    int T,
    int topk,
    int I,
    int D_lat,
    float clamp_scale,
    hipStream_t stream) {
    int threads = 256;
    int rows_per_block = threads >> 3;
    dim3 grid((I + rows_per_block - 1) / rows_per_block, topk, T);
    size_t smem = (size_t)D_lat * sizeof(__hip_bfloat16);
    nemochonk_mxfp4_expert_w1_clamped_relu2_kernel<<<grid, threads, smem, stream>>>(
        h_lat, slot_ids, w1_packed, w1_scale, inter_out, topk, I, D_lat, clamp_scale);
}

void launch_nemochonk_mxfp4_expert_w2_accum(
    const __hip_bfloat16* inter_in,
    const int32_t* slot_ids,
    const float* topk_wts,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    __hip_bfloat16* y_lat,
    int T,
    int topk,
    int D_lat,
    int I,
    hipStream_t stream,
    float* y_lat_f32,
    bool accumulate) {
    if (y_lat_f32 && (T > 1 || accumulate)) {
        if (!accumulate) {
            (void)hipMemsetAsync(y_lat_f32, 0, (size_t)T * (size_t)D_lat * sizeof(float), stream);
        }
        int subs_per_block = 8;
        dim3 grid((D_lat + subs_per_block - 1) / subs_per_block, topk, T);
        nemochonk_mxfp4_expert_w2_splitk_kernel<<<grid, subs_per_block * 32, 0, stream>>>(
            inter_in, slot_ids, topk_wts, w2_packed, w2_scale, y_lat_f32, topk, D_lat, I);
        launch_nemochonk_f32_to_bf16(y_lat_f32, y_lat, T * D_lat, stream);
        return;
    }
    int subs_per_block = 8;
    dim3 grid((D_lat + subs_per_block - 1) / subs_per_block, T);
    nemochonk_mxfp4_expert_w2_accum_kernel<<<grid, subs_per_block * 32, 0, stream>>>(
        inter_in, slot_ids, topk_wts, w2_packed, w2_scale, y_lat, topk, D_lat, I);
}

void launch_nemochonk_moe_group_tokens(
    const int32_t* slot_ids,
    int32_t* expert_offsets,
    int32_t* sorted_pairs,
    int T,
    int topk,
    int num_experts,
    hipStream_t stream) {
    nemochonk_moe_group_tokens_kernel<<<1, 512, 0, stream>>>(
        slot_ids, expert_offsets, sorted_pairs, T * topk, num_experts);
}

void launch_nemochonk_moe_group_tokens_compact(
    const int32_t* slot_ids,
    int32_t* active_experts,
    int32_t* active_offsets,
    int32_t* sorted_pairs,
    int32_t* num_active,
    int T,
    int topk,
    int num_experts,
    hipStream_t stream) {
    nemochonk_moe_group_tokens_compact_kernel<<<1, 512, 0, stream>>>(
        slot_ids, active_experts, active_offsets, sorted_pairs, num_active, T * topk, num_experts);
}

void launch_nemochonk_mxfp4_expert_w1_grouped_small(
    const __hip_bfloat16* h_lat,
    const int32_t* active_experts,
    const int32_t* active_offsets,
    const int32_t* sorted_pairs,
    const int32_t* num_active,
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    __hip_bfloat16* inter_out,
    int max_active,
    int topk,
    int I,
    int D_lat,
    float clamp_scale,
    hipStream_t stream) {
    int subs_per_block = 4;
    dim3 grid((I + subs_per_block - 1) / subs_per_block, max_active);
    nemochonk_mxfp4_expert_w1_grouped_small_kernel<<<grid, subs_per_block * 32, 0, stream>>>(
        h_lat, active_experts, active_offsets, sorted_pairs, num_active,
        w1_packed, w1_scale, inter_out, topk, I, D_lat, clamp_scale);
}

void launch_nemochonk_mxfp4_expert_w2_grouped_small(
    const __hip_bfloat16* inter_in,
    const int32_t* active_experts,
    const int32_t* active_offsets,
    const int32_t* sorted_pairs,
    const int32_t* num_active,
    const float* topk_wts,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    float* y_lat_f32,
    __hip_bfloat16* y_lat,
    int T,
    int max_active,
    int topk,
    int D_lat,
    int I,
    hipStream_t stream,
    bool accumulate) {
    if (!accumulate) {
        (void)hipMemsetAsync(y_lat_f32, 0, (size_t)T * (size_t)D_lat * sizeof(float), stream);
    }
    dim3 grid(D_lat, max_active);
    nemochonk_mxfp4_expert_w2_grouped_small_kernel<<<grid, 128, 0, stream>>>(
        inter_in, active_experts, active_offsets, sorted_pairs, num_active,
        topk_wts, w2_packed, w2_scale, y_lat_f32, topk, D_lat, I);
    launch_nemochonk_f32_to_bf16(y_lat_f32, y_lat, T * D_lat, stream);
}

void launch_nemochonk_mxfp4_expert_w1_grouped(
    const __hip_bfloat16* h_lat,
    const int32_t* expert_offsets,
    const int32_t* sorted_pairs,
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    __hip_bfloat16* inter_out,
    int num_experts,
    int topk,
    int I,
    int D_lat,
    float clamp_scale,
    hipStream_t stream) {
    if (nc_host_is_gfx11_wmma() && (D_lat & 31) == 0) {
        dim3 grid((I + 63) / 64, num_experts);
        nemochonk_mxfp4_expert_w1_grouped_wmma_gfx11_kernel<<<grid, 256, 0, stream>>>(
            h_lat, expert_offsets, sorted_pairs, w1_packed, w1_scale, inter_out, topk, I, D_lat, clamp_scale);
        return;
    }
    int threads = 256;
    int rows_per_block = threads >> 3;
    dim3 grid((I + rows_per_block - 1) / rows_per_block, num_experts);
    size_t smem = (size_t)16 * (size_t)D_lat * sizeof(__hip_bfloat16);
    nemochonk_mxfp4_expert_w1_grouped_kernel<<<grid, threads, smem, stream>>>(
        h_lat, expert_offsets, sorted_pairs, w1_packed, w1_scale, inter_out, topk, I, D_lat, clamp_scale);
}

void launch_nemochonk_mxfp4_expert_w2_grouped(
    const __hip_bfloat16* inter_in,
    const int32_t* expert_offsets,
    const int32_t* sorted_pairs,
    const float* topk_wts,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    float* y_lat_f32,
    __hip_bfloat16* y_lat,
    int T,
    int num_experts,
    int topk,
    int D_lat,
    int I,
    hipStream_t stream,
    bool accumulate) {
    if (!accumulate) {
        (void)hipMemsetAsync(y_lat_f32, 0, (size_t)T * (size_t)D_lat * sizeof(float), stream);
    }
    if (nc_host_is_gfx11_wmma() && (I & 31) == 0) {
        dim3 grid((D_lat + 63) / 64, num_experts);
        nemochonk_mxfp4_expert_w2_grouped_wmma_gfx11_kernel<<<grid, 256, 0, stream>>>(
            inter_in, expert_offsets, sorted_pairs, topk_wts, w2_packed, w2_scale, y_lat_f32, topk, D_lat, I);
        launch_nemochonk_f32_to_bf16(y_lat_f32, y_lat, T * D_lat, stream);
        return;
    }
    int subs_per_block = 8;
    dim3 grid((D_lat + subs_per_block - 1) / subs_per_block, num_experts);
    nemochonk_mxfp4_expert_w2_grouped_kernel<<<grid, subs_per_block * 32, 0, stream>>>(
        inter_in, expert_offsets, sorted_pairs, topk_wts, w2_packed, w2_scale, y_lat_f32, topk, D_lat, I);
    launch_nemochonk_f32_to_bf16(y_lat_f32, y_lat, T * D_lat, stream);
}

void launch_nemochonk_argmax_f32(
    const float* logits,
    int32_t* out_id,
    int vocab_size,
    hipStream_t stream) {
    nemochonk_argmax_f32_kernel<<<1, 1024, 0, stream>>>(logits, out_id, vocab_size);
}

void launch_nemochonk_argmax_f32_batch(
    const float* logits,
    int32_t* out_ids,
    int T,
    int vocab_size,
    hipStream_t stream) {
    nemochonk_argmax_f32_batch_kernel<<<T, 1024, 0, stream>>>(logits, out_ids, vocab_size);
}

void launch_nemochonk_embed_rows(
    const int32_t* tok_ids,
    const __hip_bfloat16* tok_emb,
    __hip_bfloat16* out,
    int T,
    int dim,
    hipStream_t stream) {
    nemochonk_embed_rows_kernel<<<T, 256, 0, stream>>>(tok_ids, tok_emb, out, dim);
}

void launch_nemochonk_concat_2d_bf16(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    __hip_bfloat16* out,
    int T,
    int dim,
    hipStream_t stream) {
    nemochonk_concat_2d_bf16_kernel<<<T, 256, 0, stream>>>(a, b, out, dim);
}

void launch_nemochonk_residual_add_bf16(
    __hip_bfloat16* res,
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    int n_elems,
    hipStream_t stream) {
    int blocks = (n_elems + 255) / 256;
    nemochonk_residual_add_bf16_kernel<<<blocks, 256, 0, stream>>>(res, a, b, n_elems);
}

__global__ void nemochonk_mtp_greedy_accept_and_setup_kernel(
    const int32_t* __restrict__ d_tok_ids,
    const int32_t* __restrict__ d_verify_argmax,
    const int32_t* __restrict__ d_verify_pos,
    const __hip_bfloat16* __restrict__ d_verify_h,
    int32_t* __restrict__ d_acc,
    int32_t* __restrict__ d_emitted,
    int32_t* __restrict__ d_next_anchor,
    int32_t* __restrict__ d_next_mtp_pos,
    __hip_bfloat16* __restrict__ d_last_hidden,
    int T,
    int next_B,
    int D) {
    __shared__ int s_acc;
    if (threadIdx.x == 0) {
        int acc = 0;
        const int k = T - 1;
        while (acc < k && d_verify_argmax[acc] == d_tok_ids[acc + 1]) {
            ++acc;
        }
        const int emitted = acc + 1;
        const int32_t next_anchor = d_verify_argmax[acc];
        const int32_t start_pos = d_verify_pos[0];
        const int32_t next_anchor_pos = start_pos + emitted;
        d_acc[0] = acc;
        d_emitted[0] = emitted;
        d_next_anchor[0] = next_anchor;
        for (int i = 0; i < next_B; ++i) {
            int32_t p = next_anchor_pos - 1 + i;
            d_next_mtp_pos[i] = (p > 0) ? p : 0;
        }
        s_acc = acc;
    }
    __syncthreads();
    const int acc = s_acc;
    const __hip_bfloat16* src = d_verify_h + (int64_t)acc * (int64_t)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        d_last_hidden[d] = src[d];
    }
}

void launch_nemochonk_mtp_greedy_accept_and_setup(
    const int32_t* d_tok_ids,
    const int32_t* d_verify_argmax,
    const int32_t* d_verify_pos,
    const __hip_bfloat16* d_verify_h,
    int32_t* d_acc,
    int32_t* d_emitted,
    int32_t* d_next_anchor,
    int32_t* d_next_mtp_pos,
    __hip_bfloat16* d_last_hidden,
    int T,
    int next_B,
    int D,
    hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    nemochonk_mtp_greedy_accept_and_setup_kernel<<<1, 256, 0, stream>>>(
        d_tok_ids, d_verify_argmax, d_verify_pos, d_verify_h,
        d_acc, d_emitted, d_next_anchor, d_next_mtp_pos, d_last_hidden,
        T, next_B, D);
}

__global__ void nemochonk_gdp_rollback_from_device_kernel(
    const int32_t* __restrict__ d_acc,
    int T,
    __hip_bfloat16* const* __restrict__ d_gdp_q,
    const __hip_bfloat16* const* __restrict__ d_ckpt_q,
    int q_elems,
    __hip_bfloat16* const* __restrict__ d_gdp_k,
    const __hip_bfloat16* const* __restrict__ d_ckpt_k,
    int k_elems,
    __hip_bfloat16* const* __restrict__ d_gdp_v,
    const __hip_bfloat16* const* __restrict__ d_ckpt_v,
    int v_elems,
    float* const* __restrict__ d_gdp_ssm,
    const float* const* __restrict__ d_ckpt_ssm,
    int ssm_elems) {
    const int acc = d_acc[0];
    if (acc < 0 || acc >= T - 1) return;
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    __hip_bfloat16* dq = d_gdp_q[g];
    const __hip_bfloat16* sq = d_ckpt_q[g] + (int64_t)acc * (int64_t)q_elems;
    for (int i = tid; i < q_elems; i += bdim) dq[i] = sq[i];

    __hip_bfloat16* dk = d_gdp_k[g];
    const __hip_bfloat16* sk = d_ckpt_k[g] + (int64_t)acc * (int64_t)k_elems;
    for (int i = tid; i < k_elems; i += bdim) dk[i] = sk[i];

    __hip_bfloat16* dv = d_gdp_v[g];
    const __hip_bfloat16* sv = d_ckpt_v[g] + (int64_t)acc * (int64_t)v_elems;
    for (int i = tid; i < v_elems; i += bdim) dv[i] = sv[i];

    float* ds = d_gdp_ssm[g];
    const float* ss = d_ckpt_ssm[g] + (int64_t)acc * (int64_t)ssm_elems;
    for (int i = tid; i < ssm_elems; i += bdim) ds[i] = ss[i];
}

void launch_nemochonk_gdp_rollback_from_device(
    const int32_t* d_acc,
    int T,
    int num_gdp_blocks,
    __hip_bfloat16* const* d_gdp_q,
    const __hip_bfloat16* const* d_ckpt_q,
    int q_elems,
    __hip_bfloat16* const* d_gdp_k,
    const __hip_bfloat16* const* d_ckpt_k,
    int k_elems,
    __hip_bfloat16* const* d_gdp_v,
    const __hip_bfloat16* const* d_ckpt_v,
    int v_elems,
    float* const* d_gdp_ssm,
    const float* const* d_ckpt_ssm,
    int ssm_elems,
    hipStream_t stream) {
    if (num_gdp_blocks <= 0 || T <= 1) return;
    nemochonk_gdp_rollback_from_device_kernel<<<num_gdp_blocks, 256, 0, stream>>>(
        d_acc, T,
        d_gdp_q, d_ckpt_q, q_elems,
        d_gdp_k, d_ckpt_k, k_elems,
        d_gdp_v, d_ckpt_v, v_elems,
        d_gdp_ssm, d_ckpt_ssm, ssm_elems);
}

__global__ void nemochonk_gdp_conv1d_silu_tree_kernel(
    const __hip_bfloat16* __restrict__ x_in,
    const __hip_bfloat16* __restrict__ w_conv,
    const __hip_bfloat16* __restrict__ conv_state,
    __hip_bfloat16* __restrict__ x_out,
    const int32_t* __restrict__ d_parent,
    int T,
    int C,
    int kernel_size,
    __hip_bfloat16* __restrict__ conv_ckpts) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int state_len = kernel_size - 1;
    const __hip_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    const __hip_bfloat16* st = conv_state + (int64_t)c * state_len;

    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]);

    __hip_bfloat16 init0 = st[0];
    __hip_bfloat16 init1 = st[1];
    __hip_bfloat16 init2 = st[2];

    for (int t = 0; t < T; ++t) {
        int p1 = d_parent[t];
        int p2 = (p1 >= 0) ? d_parent[p1] : -1;
        int p3 = (p2 >= 0) ? d_parent[p2] : -1;
        __hip_bfloat16 s0, s1, s2;
        if (p1 < 0) {
            s0 = init0;
            s1 = init1;
            s2 = init2;
        } else if (p2 < 0) {
            s0 = init1;
            s1 = init2;
            s2 = x_in[(int64_t)p1 * C + c];
        } else if (p3 < 0) {
            s0 = init2;
            s1 = x_in[(int64_t)p2 * C + c];
            s2 = x_in[(int64_t)p1 * C + c];
        } else {
            s0 = x_in[(int64_t)p3 * C + c];
            s1 = x_in[(int64_t)p2 * C + c];
            s2 = x_in[(int64_t)p1 * C + c];
        }
        __hip_bfloat16 xt = x_in[(int64_t)t * C + c];
        float acc = __bfloat162float(s0) * w0 +
                    __bfloat162float(s1) * w1 +
                    __bfloat162float(s2) * w2 +
                    __bfloat162float(xt) * w3;
        x_out[(int64_t)t * C + c] = __float2bfloat16(nc_silu(acc));
        if (conv_ckpts) {
            __hip_bfloat16* ck = conv_ckpts + ((int64_t)t * C + c) * state_len;
            ck[0] = s1;
            ck[1] = s2;
            ck[2] = xt;
        }
    }
}

__global__ void nemochonk_gdp_recurrence_tree_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v,
    const __hip_bfloat16* __restrict__ decay_in,
    const __hip_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_state,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_parent,
    int T,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    float* __restrict__ ssm_ckpts) {
    int h = blockIdx.x;
    if (h >= n_heads) return;

    int sub = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[4][128];
    __shared__ float s_v[4][64];
    __shared__ float s_beta[4];
    __shared__ float s_decay_mult;
    __shared__ float s_red[32];

    const float* S_h = ssm_state + (int64_t)h * d_v * d_k;
    float s_reg[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = sub + i * 8;
        if (r < d_v) {
            float4 fv = reinterpret_cast<const float4*>(S_h + (int64_t)r * d_k)[lane];
            s_reg[i][0] = fv.x;
            s_reg[i][1] = fv.y;
            s_reg[i][2] = fv.z;
            s_reg[i][3] = fv.w;
        }
    }

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float inv_sqrt_dk = rsqrtf((float)d_k);
    const bool fast_128x64 = (d_k == 128 && d_v == 64 && num_householder <= 4);
    const int c0 = lane * 4;
    int cur_state_node = -1;

    for (int t = 0; t < T; ++t) {
        const int par = d_parent[t];
        if (par != cur_state_node) {
            const float* src_S = (par < 0) ? S_h : (ssm_ckpts + ((int64_t)par * n_heads + h) * d_v * d_k);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = sub + i * 8;
                if (r < d_v) {
                    float4 fv = reinterpret_cast<const float4*>(src_S + (int64_t)r * d_k)[lane];
                    s_reg[i][0] = fv.x;
                    s_reg[i][1] = fv.y;
                    s_reg[i][2] = fv.z;
                    s_reg[i][3] = fv.w;
                }
            }
        }

        if (fast_128x64) {
            if (sub == 0) {
                const __hip_bfloat16* qp = q + ((int64_t)t * n_heads + h) * 128 + c0;
                float q0 = __bfloat162float(qp[0]);
                float q1 = __bfloat162float(qp[1]);
                float q2 = __bfloat162float(qp[2]);
                float q3 = __bfloat162float(qp[3]);
                float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
                float inv_qn = 1.0f / (sqrtf(nc_wave32_sum(q_sq)) + 1e-6f);
                s_q[c0 + 0] = q0 * inv_qn;
                s_q[c0 + 1] = q1 * inv_qn;
                s_q[c0 + 2] = q2 * inv_qn;
                s_q[c0 + 3] = q3 * inv_qn;
            } else if (sub <= num_householder) {
                int j = sub - 1;
                const __hip_bfloat16* kp = k + (((int64_t)t * n_heads + h) * num_householder + j) * 128 + c0;
                float k0 = __bfloat162float(kp[0]);
                float k1 = __bfloat162float(kp[1]);
                float k2 = __bfloat162float(kp[2]);
                float k3 = __bfloat162float(kp[3]);
                float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
                float inv_kn = 1.0f / (sqrtf(nc_wave32_sum(k_sq)) + 1e-6f);
                s_k[j][c0 + 0] = k0 * inv_kn;
                s_k[j][c0 + 1] = k1 * inv_kn;
                s_k[j][c0 + 2] = k2 * inv_kn;
                s_k[j][c0 + 3] = k3 * inv_kn;
            } else if (sub == 5) {
                for (int j = 0; j < num_householder; ++j) {
                    const __hip_bfloat16* vp = v + (((int64_t)t * n_heads + h) * num_householder + j) * 64;
                    s_v[j][lane] = __bfloat162float(vp[lane]);
                    s_v[j][lane + 32] = __bfloat162float(vp[lane + 32]);
                }
                if (lane == 0) {
                    float dec = __bfloat162float(decay_in[(int64_t)t * n_heads + h]);
                    float g = -a_exp * nc_softplus(dec + dt_b);
                    if (has_lower_bound && g < lower_bound) g = lower_bound;
                    s_decay_mult = expf(g);
                    for (int j = 0; j < num_householder; ++j) {
                        float b = __bfloat162float(beta_in[((int64_t)t * n_heads + h) * num_householder + j]);
                        s_beta[j] = nc_sigmoid(b);
                    }
                }
            }
            __syncthreads();
        } else {
            if (threadIdx.x == 0) {
                float dec = __bfloat162float(decay_in[(int64_t)t * n_heads + h]);
                float g = -a_exp * nc_softplus(dec + dt_b);
                if (has_lower_bound && g < lower_bound) g = lower_bound;
                s_decay_mult = expf(g);
                for (int j = 0; j < num_householder; ++j) {
                    float b = __bfloat162float(beta_in[((int64_t)t * n_heads + h) * num_householder + j]);
                    s_beta[j] = nc_sigmoid(b);
                }
            }
            if (threadIdx.x < d_k) {
                s_q[threadIdx.x] = __bfloat162float(q[((int64_t)t * n_heads + h) * d_k + threadIdx.x]);
            }
            __syncthreads();

            float q_sq = (threadIdx.x < d_k) ? (s_q[threadIdx.x] * s_q[threadIdx.x]) : 0.0f;
            float q_norm = sqrtf(nc_block_sum(q_sq, s_red)) + 1e-6f;
            if (threadIdx.x < d_k) s_q[threadIdx.x] /= q_norm;

            for (int j = 0; j < num_householder; ++j) {
                if (threadIdx.x < d_k) {
                    s_k[j][threadIdx.x] = __bfloat162float(
                        k[(((int64_t)t * n_heads + h) * num_householder + j) * d_k + threadIdx.x]);
                }
                if (threadIdx.x < d_v) {
                    s_v[j][threadIdx.x] = __bfloat162float(
                        v[(((int64_t)t * n_heads + h) * num_householder + j) * d_v + threadIdx.x]);
                }
                __syncthreads();
                float k_sq = (threadIdx.x < d_k) ? (s_k[j][threadIdx.x] * s_k[j][threadIdx.x]) : 0.0f;
                float k_norm = sqrtf(nc_block_sum(k_sq, s_red)) + 1e-6f;
                if (threadIdx.x < d_k) s_k[j][threadIdx.x] /= k_norm;
            }
            __syncthreads();
        }

        float dm = s_decay_mult;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_reg[i][0] *= dm;
            s_reg[i][1] *= dm;
            s_reg[i][2] *= dm;
            s_reg[i][3] *= dm;
        }

        for (int j = 0; j < num_householder; ++j) {
            float k0 = s_k[j][c0 + 0];
            float k1 = s_k[j][c0 + 1];
            float k2 = s_k[j][c0 + 2];
            float k3 = s_k[j][c0 + 3];
            float bj = s_beta[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = sub + i * 8;
                if (r < d_v) {
                    float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                    dot = nc_wave32_sum(dot);
                    float err = bj * (s_v[j][r] - dot);
                    s_reg[i][0] = fmaf(err, k0, s_reg[i][0]);
                    s_reg[i][1] = fmaf(err, k1, s_reg[i][1]);
                    s_reg[i][2] = fmaf(err, k2, s_reg[i][2]);
                    s_reg[i][3] = fmaf(err, k3, s_reg[i][3]);
                }
            }
        }

        float q0 = s_q[c0 + 0];
        float q1 = s_q[c0 + 1];
        float q2 = s_q[c0 + 2];
        float q3 = s_q[c0 + 3];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = sub + i * 8;
            if (r < d_v) {
                float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
                dot = nc_wave32_sum(dot);
                if (lane == 0) {
                    out[((int64_t)t * n_heads + h) * d_v + r] = __float2bfloat16(dot * inv_sqrt_dk);
                }
            }
        }
        if (ssm_ckpts) {
            float* C_h = ssm_ckpts + ((int64_t)t * n_heads + h) * d_v * d_k;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = sub + i * 8;
                if (r < d_v) {
                    float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
                    reinterpret_cast<float4*>(C_h + (int64_t)r * d_k)[lane] = fv;
                }
            }
        }
        cur_state_node = t;
        __syncthreads();
    }
}

void launch_nemochonk_gdp_conv1d_silu_tree(
    const __hip_bfloat16* x_in,
    const __hip_bfloat16* w_conv,
    const __hip_bfloat16* conv_state,
    __hip_bfloat16* x_out,
    const int32_t* d_parent,
    int T,
    int C,
    int kernel_size,
    hipStream_t stream,
    __hip_bfloat16* conv_ckpts) {
    int blocks = (C + 255) / 256;
    nemochonk_gdp_conv1d_silu_tree_kernel<<<blocks, 256, 0, stream>>>(
        x_in, w_conv, conv_state, x_out, d_parent, T, C, kernel_size, conv_ckpts);
}

void launch_nemochonk_gdp_recurrence_tree(
    const __hip_bfloat16* q,
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    const __hip_bfloat16* decay_in,
    const __hip_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    const float* ssm_state,
    __hip_bfloat16* out,
    const int32_t* d_parent,
    int T,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream,
    float* ssm_ckpts) {
    nemochonk_gdp_recurrence_tree_kernel<<<n_heads, 256, 0, stream>>>(
        q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state, out, d_parent,
        T, n_heads, d_k, d_v, num_householder, has_lower_bound, lower_bound, ssm_ckpts);
}

__device__ __forceinline__ uint64_t nemochonk_dev_splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ void nemochonk_dev_select_wor_from_topk(
    const float* top_vals,
    const int32_t* top_ids,
    int top_k_in,
    int want_n,
    const DFlash2SelectParams* sel,
    uint64_t seed,
    int32_t* out_toks,
    DraftTokenDist* out_q) {
    const int k_cap = (top_k_in < 0) ? 0 : ((top_k_in > 16) ? 16 : top_k_in);
    if (k_cap == 0 || want_n <= 0) {
        if (out_q) {
            out_q->count = 0;
            out_q->pre_conf = 0.0f;
        }
        return;
    }
    int order[16];
    for (int i = 0; i < k_cap; ++i) order[i] = i;
    for (int i = 0; i < k_cap; ++i) {
        int best = i;
        for (int j = i + 1; j < k_cap; ++j) {
            const float vj = top_vals[order[j]];
            const float vb = top_vals[order[best]];
            if (vj > vb || (vj == vb && top_ids[order[j]] < top_ids[order[best]])) {
                best = j;
            }
        }
        int tmp = order[i];
        order[i] = order[best];
        order[best] = tmp;
    }

    const float inv_temp = sel ? sel->inv_temp : 0.0f;
    if (!(inv_temp > 0.0f)) {
        for (int r = 0; r < want_n; ++r) {
            const int idx = (r < k_cap) ? r : (k_cap - 1);
            out_toks[r] = top_ids[order[idx]];
        }
        if (out_q) {
            out_q->count = 1;
            out_q->ids[0] = top_ids[order[0]];
            out_q->probs[0] = 1.0f;
            out_q->pre_conf = 1.0f;
        }
        return;
    }

    const float top_p = sel->top_p;
    const int top_k_filter = sel->top_k;
    const float min_p = sel->min_p;
    int eff_k = k_cap;
    if (top_k_filter > 0 && top_k_filter < eff_k) eff_k = top_k_filter;

    float probs[16];
    int32_t ids[16];
    const float max_v = top_vals[order[0]] * inv_temp;
    float sum = 0.0f;
    for (int i = 0; i < eff_k; ++i) {
        const float d = top_vals[order[i]] * inv_temp - max_v;
        const float p = (d > -80.0f) ? expf(d) : 0.0f;
        probs[i] = p;
        ids[i] = top_ids[order[i]];
        sum += p;
    }
    if (sum > 0.0f) {
        const float inv_s = 1.0f / sum;
        for (int i = 0; i < eff_k; ++i) probs[i] *= inv_s;
    } else {
        probs[0] = 1.0f;
        eff_k = 1;
    }

    int kept = eff_k;
    if (min_p > 0.0f) {
        const float thresh = probs[0] * min_p;
        int n_keep = 1;
        for (int i = 1; i < kept; ++i) {
            if (probs[i] >= thresh) n_keep = i + 1;
            else break;
        }
        kept = n_keep;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int n_keep = kept;
        for (int i = 0; i < kept; ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                n_keep = i + 1;
                break;
            }
        }
        kept = (n_keep < 1) ? 1 : n_keep;
    }

    float norm_s = 0.0f;
    for (int i = 0; i < kept; ++i) norm_s += probs[i];
    if (norm_s > 0.0f) {
        const float inv_n = 1.0f / norm_s;
        for (int i = 0; i < kept; ++i) probs[i] *= inv_n;
    } else {
        probs[0] = 1.0f;
        kept = 1;
    }

    if (out_q) {
        out_q->count = kept;
        for (int i = 0; i < kept; ++i) {
            out_q->ids[i] = ids[i];
            out_q->probs[i] = probs[i];
        }
        out_q->pre_conf = probs[0];
    }

    bool used[16];
    for (int i = 0; i < 16; ++i) used[i] = false;
    uint64_t rng_st = seed;
    for (int r = 0; r < want_n; ++r) {
        float rem_sum = 0.0f;
        for (int i = 0; i < kept; ++i) {
            if (!used[i]) rem_sum += probs[i];
        }
        int pick = -1;
        if (rem_sum > 0.0f) {
            const double u = static_cast<double>(nemochonk_dev_splitmix64(rng_st) >> 11) * (1.0 / 9007199254740992.0);
            const float target = static_cast<float>(u) * rem_sum;
            float acc = 0.0f;
            for (int i = 0; i < kept; ++i) {
                if (used[i]) continue;
                acc += probs[i];
                pick = i;
                if (acc >= target) break;
            }
        }
        if (pick >= 0) {
            used[pick] = true;
            out_toks[r] = ids[pick];
        } else {
            int32_t fallback = top_ids[order[0]];
            for (int i = 0; i < k_cap; ++i) {
                const int32_t cand = top_ids[order[i]];
                bool dup = false;
                for (int prev = 0; prev < r; ++prev) {
                    if (out_toks[prev] == cand) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    fallback = cand;
                    break;
                }
            }
            out_toks[r] = fallback;
        }
    }
}

__global__ void nemochonk_mtp_tree_select_step0_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    const float* __restrict__ d_top_vals,
    const int32_t* __restrict__ d_top_ids,
    const __hip_bfloat16* __restrict__ d_h0,
    int32_t* __restrict__ d_step1_toks,
    __hip_bfloat16* __restrict__ d_step1_h,
    DFlash2TreeResult* __restrict__ d_tree,
    const DFlash2SelectParams* __restrict__ d_sel,
    int tree_size,
    int top_k_in,
    int D) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const __hip_bfloat16 v = d_h0[i];
        d_step1_h[i] = v;
        if (tree_size >= 5) {
            d_step1_h[D + i] = v;
        }
    }
    if (threadIdx.x != 0) return;

    const int sz = (tree_size < 2) ? 2 : ((tree_size > 8) ? 8 : tree_size);
    d_tree->num_nodes = sz;
    d_tree->token_id[0] = d_anchor_tok[0];
    d_tree->parent[0] = -1;
    d_tree->depth[0] = 0;
    d_tree->ancestor_mask[0] = 1u;
    d_tree->node_score[0] = 0.0f;

    int32_t cands[2] = {0, 0};
    DraftTokenDist q0{};
    const uint64_t seed0 = d_sel ? d_sel->keyed_seed : 0ULL;
    const int want = (sz >= 3) ? 2 : 1;
    nemochonk_dev_select_wor_from_topk(d_top_vals, d_top_ids, top_k_in, want, d_sel, seed0, cands, &q0);

    d_tree->token_id[1] = cands[0];
    d_tree->parent[1] = 0;
    d_tree->depth[1] = 1;
    d_tree->ancestor_mask[1] = 3u;
    d_tree->q_dist[1] = q0;
    d_step1_toks[0] = cands[0];

    if (sz >= 3) {
        d_tree->token_id[2] = cands[1];
        d_tree->parent[2] = 0;
        d_tree->depth[2] = 1;
        d_tree->ancestor_mask[2] = 5u;
        d_tree->q_dist[2] = q0;
        d_step1_toks[1] = cands[1];
    }
}

__global__ void nemochonk_mtp_tree_select_step1_kernel(
    const float* __restrict__ d_top_vals,
    const int32_t* __restrict__ d_top_ids,
    int32_t* __restrict__ d_step2_tok,
    DFlash2TreeResult* __restrict__ d_tree,
    const DFlash2SelectParams* __restrict__ d_sel,
    int tree_size,
    int top_k_in) {
    if (threadIdx.x != 0) return;
    const int sz = (tree_size < 4) ? 4 : ((tree_size > 8) ? 8 : tree_size);
    const uint64_t base_seed = d_sel ? d_sel->keyed_seed : 0ULL;

    int32_t c1_kids[2] = {0, 0};
    DraftTokenDist q_c1{};
    const int want_c1 = (sz >= 7) ? 2 : 1;
    nemochonk_dev_select_wor_from_topk(
        d_top_vals, d_top_ids, top_k_in, want_c1, d_sel,
        base_seed + 1ULL * 0x9E3779B97F4A7C15ULL, c1_kids, &q_c1);

    d_tree->token_id[3] = c1_kids[0];
    d_tree->parent[3] = 1;
    d_tree->depth[3] = 2;
    d_tree->ancestor_mask[3] = d_tree->ancestor_mask[1] | (1u << 3);
    d_tree->q_dist[3] = q_c1;
    d_step2_tok[0] = c1_kids[0];

    if (sz == 5 || sz == 6) {
        int32_t c2_kid = 0;
        DraftTokenDist q_c2{};
        nemochonk_dev_select_wor_from_topk(
            d_top_vals + top_k_in, d_top_ids + top_k_in, top_k_in, 1, d_sel,
            base_seed + 2ULL * 0x9E3779B97F4A7C15ULL, &c2_kid, &q_c2);
        d_tree->token_id[4] = c2_kid;
        d_tree->parent[4] = 2;
        d_tree->depth[4] = 2;
        d_tree->ancestor_mask[4] = d_tree->ancestor_mask[2] | (1u << 4);
        d_tree->q_dist[4] = q_c2;
    } else if (sz >= 7) {
        d_tree->token_id[4] = c1_kids[1];
        d_tree->parent[4] = 1;
        d_tree->depth[4] = 2;
        d_tree->ancestor_mask[4] = d_tree->ancestor_mask[1] | (1u << 4);
        d_tree->q_dist[4] = q_c1;

        int32_t c2_kid = 0;
        DraftTokenDist q_c2{};
        nemochonk_dev_select_wor_from_topk(
            d_top_vals + top_k_in, d_top_ids + top_k_in, top_k_in, 1, d_sel,
            base_seed + 2ULL * 0x9E3779B97F4A7C15ULL, &c2_kid, &q_c2);
        d_tree->token_id[5] = c2_kid;
        d_tree->parent[5] = 2;
        d_tree->depth[5] = 2;
        d_tree->ancestor_mask[5] = d_tree->ancestor_mask[2] | (1u << 5);
        d_tree->q_dist[5] = q_c2;
    }
}

__global__ void nemochonk_mtp_tree_select_step2_kernel(
    const float* __restrict__ d_top_vals,
    const int32_t* __restrict__ d_top_ids,
    DFlash2TreeResult* __restrict__ d_tree,
    const DFlash2SelectParams* __restrict__ d_sel,
    int tree_size,
    int top_k_in) {
    if (threadIdx.x != 0) return;
    if (tree_size < 6) return;
    const uint64_t base_seed = d_sel ? d_sel->keyed_seed : 0ULL;
    const int want = (tree_size >= 8) ? 2 : 1;
    int32_t kids[2] = {0, 0};
    DraftTokenDist q{};
    nemochonk_dev_select_wor_from_topk(
        d_top_vals, d_top_ids, top_k_in, want, d_sel,
        base_seed + 3ULL * 0x9E3779B97F4A7C15ULL, kids, &q);

    const int idx0 = (tree_size == 6) ? 5 : 6;
    d_tree->token_id[idx0] = kids[0];
    d_tree->parent[idx0] = 3;
    d_tree->depth[idx0] = 3;
    d_tree->ancestor_mask[idx0] = d_tree->ancestor_mask[3] | (1u << idx0);
    d_tree->q_dist[idx0] = q;

    if (tree_size >= 8) {
        d_tree->token_id[7] = kids[1];
        d_tree->parent[7] = 3;
        d_tree->depth[7] = 3;
        d_tree->ancestor_mask[7] = d_tree->ancestor_mask[3] | (1u << 7);
        d_tree->q_dist[7] = q;
    }
}

__global__ void nemochonk_mtp_sample_step_kernel(
    const float* __restrict__ d_top_vals,
    const int32_t* __restrict__ d_top_ids,
    int32_t* __restrict__ d_out_tok,
    DraftTokenDist* __restrict__ d_out_q,
    const DFlash2SelectParams* __restrict__ d_sel,
    int step_idx,
    int top_k_in) {
    if (threadIdx.x != 0) return;
    const uint64_t base_seed = d_sel ? d_sel->keyed_seed : 0ULL;
    const uint64_t seed = base_seed + static_cast<uint64_t>(step_idx) * 0x9E3779B97F4A7C15ULL;
    int32_t tok = 0;
    DraftTokenDist q{};
    nemochonk_dev_select_wor_from_topk(d_top_vals, d_top_ids, top_k_in, 1, d_sel, seed, &tok, &q);
    d_out_tok[0] = tok;
    if (d_out_q) *d_out_q = q;
}

void launch_nemochonk_mtp_tree_select_step0(
    const int32_t* d_anchor_tok,
    const float* d_top_vals,
    const int32_t* d_top_ids,
    const __hip_bfloat16* d_h0,
    int32_t* d_step1_toks,
    __hip_bfloat16* d_step1_h,
    DFlash2TreeResult* d_tree,
    const DFlash2SelectParams* d_sel,
    int tree_size,
    int top_k_in,
    int D,
    hipStream_t stream) {
    nemochonk_mtp_tree_select_step0_kernel<<<1, 256, 0, stream>>>(
        d_anchor_tok, d_top_vals, d_top_ids, d_h0, d_step1_toks, d_step1_h,
        d_tree, d_sel, tree_size, top_k_in, D);
}

void launch_nemochonk_mtp_tree_select_step1(
    const float* d_top_vals,
    const int32_t* d_top_ids,
    int32_t* d_step2_tok,
    DFlash2TreeResult* d_tree,
    const DFlash2SelectParams* d_sel,
    int tree_size,
    int top_k_in,
    hipStream_t stream) {
    nemochonk_mtp_tree_select_step1_kernel<<<1, 1, 0, stream>>>(
        d_top_vals, d_top_ids, d_step2_tok, d_tree, d_sel, tree_size, top_k_in);
}

void launch_nemochonk_mtp_tree_select_step2(
    const float* d_top_vals,
    const int32_t* d_top_ids,
    DFlash2TreeResult* d_tree,
    const DFlash2SelectParams* d_sel,
    int tree_size,
    int top_k_in,
    hipStream_t stream) {
    nemochonk_mtp_tree_select_step2_kernel<<<1, 1, 0, stream>>>(
        d_top_vals, d_top_ids, d_tree, d_sel, tree_size, top_k_in);
}

void launch_nemochonk_mtp_sample_step(
    const float* d_top_vals,
    const int32_t* d_top_ids,
    int32_t* d_out_tok,
    DraftTokenDist* d_out_q,
    const DFlash2SelectParams* d_sel,
    int step_idx,
    int top_k_in,
    hipStream_t stream) {
    nemochonk_mtp_sample_step_kernel<<<1, 1, 0, stream>>>(
        d_top_vals, d_top_ids, d_out_tok, d_out_q, d_sel, step_idx, top_k_in);
}

__device__ __forceinline__ uint32_t nc_quantize_e2m1_nib(float x, float inv_scale) {
    uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float v = fabsf(x) * inv_scale;
    uint32_t mag = 7u;
    if (v < 0.25f) mag = 0u;
    else if (v < 0.75f) mag = 1u;
    else if (v < 1.25f) mag = 2u;
    else if (v < 1.75f) mag = 3u;
    else if (v < 2.50f) mag = 4u;
    else if (v < 3.50f) mag = 5u;
    else if (v < 5.00f) mag = 6u;
    return sign | mag;
}

__device__ __forceinline__ void nc_quantize_block32_lane(
    float val,
    int lane,
    uint8_t* dst_packed16,
    uint8_t* dst_scale) {
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    uint8_t sc_byte = 0u;
    uint32_t nib = 0u;
    if (amax > 0.0f) {
        int exp_u = static_cast<int>(ceilf(log2f(amax * (1.0f / 6.0f))));
        if (exp_u < -126) exp_u = -126;
        if (exp_u > 127) exp_u = 127;
        sc_byte = static_cast<uint8_t>(exp_u + 127);
        float inv_scale = ldexpf(1.0f, -exp_u);
        nib = nc_quantize_e2m1_nib(val, inv_scale);
    }
    uint32_t hi_nib = __shfl_xor(nib, 1, 32);
    if ((lane & 1) == 0) {
        dst_packed16[lane >> 1] = static_cast<uint8_t>((nib & 0x0Fu) | ((hi_nib & 0x0Fu) << 4));
    }
    if (lane == 0) {
        *dst_scale = sc_byte;
    }
}

__global__ void nemochonk_quantize_bf16_to_mxfp4_kernel(
    const __hip_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_mxfp4,
    uint8_t* __restrict__ w_scale_e8m0,
    int64_t total_blocks) {
    int64_t blk = ((int64_t)blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    int lane = threadIdx.x & 31;
    float val = __bfloat162float(w_bf16[(blk << 5) + lane]);
    nc_quantize_block32_lane(val, lane, w_mxfp4 + (blk << 4), w_scale_e8m0 + blk);
}

__global__ void nemochonk_quantize_mxfp8_to_mxfp4_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale_f32,
    const uint8_t* __restrict__ w_scale_u8,
    uint8_t* __restrict__ w_mxfp4,
    uint8_t* __restrict__ w_scale_e8m0,
    int64_t total_blocks) {
    int64_t blk = ((int64_t)blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    int lane = threadIdx.x & 31;
    float sc = w_scale_f32 ? w_scale_f32[blk] : nc_e8m0_to_f32(w_scale_u8[blk]);
    float val = nc_fp8_e4m3_to_f32(w_fp8[(blk << 5) + lane]) * sc;
    nc_quantize_block32_lane(val, lane, w_mxfp4 + (blk << 4), w_scale_e8m0 + blk);
}

__global__ void nemochonk_mxfp4_linear_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_mxfp4,
    const uint8_t* __restrict__ w_scale_e8m0,
    __hip_bfloat16* __restrict__ y,
    int N,
    int K,
    bool apply_clamped_relu2,
    float clamp_scale) {
    int sub = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + sub;
    int t = blockIdx.y;
    if (row >= N) return;

    int half_k = K >> 1;
    int n_blocks = K >> 5;
    const __hip_bfloat16* x_row = x + (int64_t)t * K;
    const uint8_t* w_row = w_mxfp4 + (int64_t)row * half_k;
    const uint8_t* s_row = w_scale_e8m0 + (int64_t)row * n_blocks;

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        float sc = nc_e8m0_to_f32(s_row[blk]);
        const uint4 wv = nc_nt_load_u4(reinterpret_cast<const uint4*>(w_row) + blk);
        const uint4* xb = reinterpret_cast<const uint4*>(x_row + (blk << 5));
        float blk_acc = nc_dot8_e2m1_bf16u4(wv.x, xb[0]);
        blk_acc += nc_dot8_e2m1_bf16u4(wv.y, xb[1]);
        blk_acc += nc_dot8_e2m1_bf16u4(wv.z, xb[2]);
        blk_acc += nc_dot8_e2m1_bf16u4(wv.w, xb[3]);
        acc = fmaf(blk_acc, sc, acc);
    }
    acc = nc_wave32_sum(acc);
    if (lane == 0) {
        if (apply_clamped_relu2) {
            acc = nc_clamped_relu2(__bfloat162float(__float2bfloat16(acc)), clamp_scale);
        }
        y[(int64_t)t * N + row] = __float2bfloat16(acc);
    }
}

void launch_nemochonk_quantize_bf16_to_mxfp4(
    const __hip_bfloat16* w_bf16,
    uint8_t* w_mxfp4,
    uint8_t* w_scale_e8m0,
    int N,
    int K,
    hipStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return;
    int64_t total_blocks = (int64_t)N * (int64_t)(K >> 5);
    int grid = (int)((total_blocks + 7) / 8);
    nemochonk_quantize_bf16_to_mxfp4_kernel<<<grid, 256, 0, stream>>>(
        w_bf16, w_mxfp4, w_scale_e8m0, total_blocks);
}

void launch_nemochonk_quantize_mxfp8_to_mxfp4(
    const uint8_t* w_fp8,
    const float* w_scale_f32,
    const uint8_t* w_scale_u8,
    uint8_t* w_mxfp4,
    uint8_t* w_scale_e8m0,
    int N,
    int K,
    hipStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return;
    int64_t total_blocks = (int64_t)N * (int64_t)(K >> 5);
    int grid = (int)((total_blocks + 7) / 8);
    nemochonk_quantize_mxfp8_to_mxfp4_kernel<<<grid, 256, 0, stream>>>(
        w_fp8, w_scale_f32, w_scale_u8, w_mxfp4, w_scale_e8m0, total_blocks);
}

void launch_nemochonk_mxfp4_linear(
    const __hip_bfloat16* x,
    const uint8_t* w_mxfp4,
    const uint8_t* w_scale_e8m0,
    __hip_bfloat16* y,
    int T,
    int N,
    int K,
    hipStream_t stream,
    bool apply_clamped_relu2,
    float clamp_scale) {
    if (T <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    dim3 grid((N + 7) / 8, T);
    nemochonk_mxfp4_linear_kernel<<<grid, 256, 0, stream>>>(
        x, w_mxfp4, w_scale_e8m0, y, N, K, apply_clamped_relu2, clamp_scale);
}

__device__ __forceinline__ float nc_q4_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 113u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

__global__ void nemochonk_q4_linear_f32_kernel(
    const __hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_sc,
    float* __restrict__ Y_f32,
    int M,
    int N,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int n = blockIdx.x * warps_per_block + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const int n_blocks = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_q4 + (int64_t)n * (K >> 1));
    const uint16_t* s_row = W_sc + (int64_t)n * n_blocks;
    const __hip_bfloat16* x_row = X + (int64_t)m * K;

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const float sc = nc_q4_f16_to_f32(s_row[blk]);
        const uint4 wv = nc_nt_load_u4(w_row + blk);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        const __hip_bfloat16* xb = x_row + (blk << 5);
        float blk_acc = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t w = words[g];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (w >> (j * 8)) & 0xFFu;
                const float x0 = __bfloat162float(xb[g * 8 + j * 2 + 0]);
                const float x1 = __bfloat162float(xb[g * 8 + j * 2 + 1]);
                blk_acc = fmaf(x0, static_cast<float>(static_cast<int>(byte & 0xFu) - 8), blk_acc);
                blk_acc = fmaf(x1, static_cast<float>(static_cast<int>((byte >> 4) & 0xFu) - 8), blk_acc);
            }
        }
        acc = fmaf(blk_acc, sc, acc);
    }
    acc = nc_wave32_sum(acc);
    if (lane == 0) {
        Y_f32[(int64_t)m * N + n] = acc;
    }
}

__global__ void nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16_kernel(
    const __hip_bfloat16* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    int T,
    int D,
    int tap_slot,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __hip_bfloat16* srow = src + static_cast<size_t>(t) * D;
    __hip_bfloat16* drow = dst + (static_cast<size_t>(t) * 3u + static_cast<size_t>(tap_slot)) * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += bdim) {
        const float v = __bfloat162float(srow[d]);
        sq = fmaf(v, v, sq);
    }
    sq = nc_wave32_sum(sq);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (bdim >> 5); ++w) tot += s_warp[w];
        s_warp[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_warp[0];
    for (int d = tid; d < D; d += bdim) {
        drow[d] = __float2bfloat16(__bfloat162float(srow[d]) * inv);
    }
}

__global__ void nemochonk_eagle3_build_hcat_bf16_kernel(
    const __hip_bfloat16* __restrict__ taps,
    const __hip_bfloat16* __restrict__ h_final,
    __hip_bfloat16* __restrict__ h_cat,
    int T,
    int D,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __hip_bfloat16* t0 = taps + (static_cast<size_t>(t) * 3u + 0u) * D;
    const __hip_bfloat16* t1 = taps + (static_cast<size_t>(t) * 3u + 1u) * D;
    const __hip_bfloat16* t2 = h_final + static_cast<size_t>(t) * D;
    __hip_bfloat16* dst = h_cat + static_cast<size_t>(t) * (3u * static_cast<size_t>(D));

    float sq2 = 0.0f;
    for (int d = tid; d < D; d += bdim) {
        dst[d] = t0[d];
        dst[D + d] = t1[d];
        const float v2 = __bfloat162float(t2[d]);
        sq2 = fmaf(v2, v2, sq2);
    }
    sq2 = nc_wave32_sum(sq2);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sq2;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (bdim >> 5); ++w) tot += s_warp[w];
        s_warp[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv2 = s_warp[0];
    for (int d = tid; d < D; d += bdim) {
        dst[2 * D + d] = __float2bfloat16(__bfloat162float(t2[d]) * inv2);
    }
}

__global__ void nemochonk_map_ids_i32_kernel(
    int32_t* __restrict__ ids,
    const int32_t* __restrict__ row_to_vocab,
    int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        ids[i] = row_to_vocab[ids[i]];
    }
}

void launch_nemochonk_q4_linear_f32(
    const __hip_bfloat16* x,
    const uint8_t* w_q4,
    const uint16_t* w_sc_f16,
    float* y_f32,
    int M,
    int N,
    int K,
    hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    dim3 grid((N + 3) / 4, M);
    nemochonk_q4_linear_f32_kernel<<<grid, 128, 0, stream>>>(x, w_q4, w_sc_f16, y_f32, M, N, K);
}

void launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(
    const __hip_bfloat16* src,
    __hip_bfloat16* dst,
    int T,
    int D,
    int tap_slot,
    float eps,
    hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(src, dst, T, D, tap_slot, eps);
}

void launch_nemochonk_eagle3_build_hcat_bf16(
    const __hip_bfloat16* taps,
    const __hip_bfloat16* h_final,
    __hip_bfloat16* h_cat,
    int T,
    int D,
    float eps,
    hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    nemochonk_eagle3_build_hcat_bf16_kernel<<<T, 256, 0, stream>>>(taps, h_final, h_cat, T, D, eps);
}

void launch_nemochonk_map_ids_i32(
    int32_t* ids,
    const int32_t* row_to_vocab,
    int count,
    hipStream_t stream) {
    if (count <= 0) return;
    nemochonk_map_ids_i32_kernel<<<(count + 255) / 256, 256, 0, stream>>>(ids, row_to_vocab, count);
}

namespace {

__global__ void nemochonk_gdp_conv1d_silu_ragged_batch_kernel(
    const __hip_bfloat16* __restrict__ x_in,
    const __hip_bfloat16* __restrict__ w_conv,
    __hip_bfloat16* const* __restrict__ conv_state_ptrs,
    __hip_bfloat16* const* __restrict__ conv_ckpt_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_offsets,
    const int32_t* __restrict__ d_lens,
    __hip_bfloat16* __restrict__ x_out,
    int C,
    int kernel_size) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int b = blockIdx.y;
    const int sid = d_slots[b];
    const int off = d_offsets[b];
    const int L = d_lens[b];
    if (L <= 0) return;

    const int state_len = kernel_size - 1;
    const __hip_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    __hip_bfloat16* st = conv_state_ptrs[sid] + (int64_t)c * state_len;
    __hip_bfloat16* ckpt_base = conv_ckpt_ptrs ? conv_ckpt_ptrs[sid] : nullptr;

    const float w0 = __bfloat162float(wc[0]);
    const float w1 = __bfloat162float(wc[1]);
    const float w2 = __bfloat162float(wc[2]);
    const float w3 = __bfloat162float(wc[3]);

    __hip_bfloat16 s0 = st[0];
    __hip_bfloat16 s1 = st[1];
    __hip_bfloat16 s2 = st[2];

    for (int t = 0; t < L; ++t) {
        const int row = off + t;
        const __hip_bfloat16 xt = x_in[(int64_t)row * C + c];
        const float acc = __bfloat162float(s0) * w0 +
                          __bfloat162float(s1) * w1 +
                          __bfloat162float(s2) * w2 +
                          __bfloat162float(xt) * w3;
        x_out[(int64_t)row * C + c] = __float2bfloat16(nc_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (ckpt_base && L > 1) {
            __hip_bfloat16* ck = ckpt_base + ((int64_t)t * C + c) * state_len;
            ck[0] = s0;
            ck[1] = s1;
            ck[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__global__ void nemochonk_gdp_recurrence_ragged_batch_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v,
    const __hip_bfloat16* __restrict__ decay_in,
    const __hip_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* const* __restrict__ ssm_state_ptrs,
    float* const* __restrict__ ssm_ckpt_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_offsets,
    const int32_t* __restrict__ d_lens,
    __hip_bfloat16* __restrict__ out,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= n_heads) return;
    const int sid = d_slots[b];
    const int off = d_offsets[b];
    const int L = d_lens[b];
    if (L <= 0) return;

    const int sub = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[4][128];
    __shared__ float s_v[4][64];
    __shared__ float s_beta[4];
    __shared__ float s_decay_mult;
    __shared__ float s_red[32];

    float* S_h = ssm_state_ptrs[sid] + (int64_t)h * d_v * d_k;
    float* ckpt_base = ssm_ckpt_ptrs ? ssm_ckpt_ptrs[sid] : nullptr;
    float s_reg[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = sub + i * 8;
        if (r < d_v) {
            float4 fv = reinterpret_cast<const float4*>(S_h + (int64_t)r * d_k)[lane];
            s_reg[i][0] = fv.x;
            s_reg[i][1] = fv.y;
            s_reg[i][2] = fv.z;
            s_reg[i][3] = fv.w;
        }
    }

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float inv_sqrt_dk = rsqrtf((float)d_k);
    const int c0 = lane * 4;

    for (int t = 0; t < L; ++t) {
        const int row = off + t;
        if (d_k == 128 && d_v == 64 && num_householder <= 4) {
            if (sub == 0) {
                const __hip_bfloat16* qp = q + ((int64_t)row * n_heads + h) * 128 + c0;
                float q0 = __bfloat162float(qp[0]);
                float q1 = __bfloat162float(qp[1]);
                float q2 = __bfloat162float(qp[2]);
                float q3 = __bfloat162float(qp[3]);
                float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
                float inv_qn = 1.0f / (sqrtf(nc_wave32_sum(q_sq)) + 1e-6f);
                s_q[c0 + 0] = q0 * inv_qn;
                s_q[c0 + 1] = q1 * inv_qn;
                s_q[c0 + 2] = q2 * inv_qn;
                s_q[c0 + 3] = q3 * inv_qn;
            } else if (sub <= num_householder) {
                int j = sub - 1;
                const __hip_bfloat16* kp = k + (((int64_t)row * n_heads + h) * num_householder + j) * 128 + c0;
                float k0 = __bfloat162float(kp[0]);
                float k1 = __bfloat162float(kp[1]);
                float k2 = __bfloat162float(kp[2]);
                float k3 = __bfloat162float(kp[3]);
                float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
                float inv_kn = 1.0f / (sqrtf(nc_wave32_sum(k_sq)) + 1e-6f);
                s_k[j][c0 + 0] = k0 * inv_kn;
                s_k[j][c0 + 1] = k1 * inv_kn;
                s_k[j][c0 + 2] = k2 * inv_kn;
                s_k[j][c0 + 3] = k3 * inv_kn;
            } else if (sub == 5) {
                for (int j = 0; j < num_householder; ++j) {
                    const __hip_bfloat16* vp = v + (((int64_t)row * n_heads + h) * num_householder + j) * 64;
                    s_v[j][lane] = __bfloat162float(vp[lane]);
                    s_v[j][lane + 32] = __bfloat162float(vp[lane + 32]);
                }
                if (lane == 0) {
                    float dec = __bfloat162float(decay_in[(int64_t)row * n_heads + h]);
                    float g = -a_exp * nc_softplus(dec + dt_b);
                    if (has_lower_bound && g < lower_bound) g = lower_bound;
                    s_decay_mult = expf(g);
                    for (int j = 0; j < num_householder; ++j) {
                        float bv = __bfloat162float(beta_in[((int64_t)row * n_heads + h) * num_householder + j]);
                        s_beta[j] = nc_sigmoid(bv);
                    }
                }
            }
            __syncthreads();
        } else {
            if (threadIdx.x == 0) {
                float dec = __bfloat162float(decay_in[(int64_t)row * n_heads + h]);
                float g = -a_exp * nc_softplus(dec + dt_b);
                if (has_lower_bound && g < lower_bound) g = lower_bound;
                s_decay_mult = expf(g);
                for (int j = 0; j < num_householder; ++j) {
                    float bv = __bfloat162float(beta_in[((int64_t)row * n_heads + h) * num_householder + j]);
                    s_beta[j] = nc_sigmoid(bv);
                }
            }
            if (threadIdx.x < d_k) {
                s_q[threadIdx.x] = __bfloat162float(q[((int64_t)row * n_heads + h) * d_k + threadIdx.x]);
            }
            __syncthreads();

            float q_sq = (threadIdx.x < d_k) ? (s_q[threadIdx.x] * s_q[threadIdx.x]) : 0.0f;
            float q_norm = sqrtf(nc_block_sum(q_sq, s_red)) + 1e-6f;
            if (threadIdx.x < d_k) s_q[threadIdx.x] /= q_norm;

            for (int j = 0; j < num_householder; ++j) {
                if (threadIdx.x < d_k) {
                    s_k[j][threadIdx.x] = __bfloat162float(
                        k[(((int64_t)row * n_heads + h) * num_householder + j) * d_k + threadIdx.x]);
                }
                if (threadIdx.x < d_v) {
                    s_v[j][threadIdx.x] = __bfloat162float(
                        v[(((int64_t)row * n_heads + h) * num_householder + j) * d_v + threadIdx.x]);
                }
                __syncthreads();
                float k_sq = (threadIdx.x < d_k) ? (s_k[j][threadIdx.x] * s_k[j][threadIdx.x]) : 0.0f;
                float k_norm = sqrtf(nc_block_sum(k_sq, s_red)) + 1e-6f;
                if (threadIdx.x < d_k) s_k[j][threadIdx.x] /= k_norm;
            }
            __syncthreads();
        }

        float dm = s_decay_mult;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_reg[i][0] *= dm;
            s_reg[i][1] *= dm;
            s_reg[i][2] *= dm;
            s_reg[i][3] *= dm;
        }

        for (int j = 0; j < num_householder; ++j) {
            float k0 = s_k[j][c0 + 0];
            float k1 = s_k[j][c0 + 1];
            float k2 = s_k[j][c0 + 2];
            float k3 = s_k[j][c0 + 3];
            float bj = s_beta[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = sub + i * 8;
                if (r < d_v) {
                    float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                    dot = nc_wave32_sum(dot);
                    float err = bj * (s_v[j][r] - dot);
                    s_reg[i][0] = fmaf(err, k0, s_reg[i][0]);
                    s_reg[i][1] = fmaf(err, k1, s_reg[i][1]);
                    s_reg[i][2] = fmaf(err, k2, s_reg[i][2]);
                    s_reg[i][3] = fmaf(err, k3, s_reg[i][3]);
                }
            }
        }

        float q0 = s_q[c0 + 0];
        float q1 = s_q[c0 + 1];
        float q2 = s_q[c0 + 2];
        float q3 = s_q[c0 + 3];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = sub + i * 8;
            if (r < d_v) {
                float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
                dot = nc_wave32_sum(dot);
                if (lane == 0) {
                    out[((int64_t)row * n_heads + h) * d_v + r] = __float2bfloat16(dot * inv_sqrt_dk);
                }
            }
        }
        if (ckpt_base && L > 1) {
            float* C_h = ckpt_base + ((int64_t)t * n_heads + h) * d_v * d_k;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = sub + i * 8;
                if (r < d_v) {
                    float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
                    reinterpret_cast<float4*>(C_h + (int64_t)r * d_k)[lane] = fv;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = sub + i * 8;
        if (r < d_v) {
            float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
            reinterpret_cast<float4*>(S_h + (int64_t)r * d_k)[lane] = fv;
        }
    }
}

__global__ void nemochonk_mtp_tap_ring_push_batch_kernel(
    const __hip_bfloat16* __restrict__ d_e3_taps,
    const __hip_bfloat16* __restrict__ d_h_final,
    __hip_bfloat16* const* __restrict__ d_ring_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_write_indices,
    int D,
    bool has_3tap) {
    const int b = blockIdx.x;
    const int widx = d_write_indices[b];
    if (widx < 0) return;
    const int sid = d_slots[b];
    __hip_bfloat16* ring = d_ring_ptrs[sid];
    if (!ring) return;
    if (has_3tap) {
        const __hip_bfloat16* src_t = d_e3_taps + static_cast<size_t>(b) * 3u * static_cast<size_t>(D);
        const __hip_bfloat16* src_h = d_h_final + static_cast<size_t>(b) * static_cast<size_t>(D);
        __hip_bfloat16* dst = ring + static_cast<size_t>(widx) * 3u * static_cast<size_t>(D);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst[d] = src_t[d];
            dst[D + d] = src_t[D + d];
            dst[2 * D + d] = src_h[d];
        }
    } else {
        const __hip_bfloat16* src_h = d_h_final + static_cast<size_t>(b) * static_cast<size_t>(D);
        __hip_bfloat16* dst = ring + static_cast<size_t>(widx) * static_cast<size_t>(D);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst[d] = src_h[d];
        }
    }
}

__global__ void nemochonk_mtp_tap_ring_extract_h_kernel(
    const __hip_bfloat16* __restrict__ d_ring_base,
    __hip_bfloat16* __restrict__ d_out_h,
    int ring_start,
    int D,
    bool has_3tap) {
    const int t = blockIdx.x;
    const size_t stride = has_3tap ? (3u * static_cast<size_t>(D)) : static_cast<size_t>(D);
    const size_t h_off = has_3tap ? (2u * static_cast<size_t>(D)) : 0u;
    const __hip_bfloat16* src = d_ring_base + static_cast<size_t>(ring_start + t) * stride + h_off;
    __hip_bfloat16* dst = d_out_h + static_cast<size_t>(t) * static_cast<size_t>(D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

}

void launch_nemochonk_gdp_conv1d_silu_ragged_batch(
    const __hip_bfloat16* x_in,
    const __hip_bfloat16* w_conv,
    __hip_bfloat16* const* conv_state_ptrs,
    __hip_bfloat16* const* conv_ckpt_ptrs,
    const int32_t* d_slots,
    const int32_t* d_offsets,
    const int32_t* d_lens,
    __hip_bfloat16* x_out,
    int B,
    int C,
    int kernel_size,
    hipStream_t stream) {
    if (B <= 0 || C <= 0) return;
    dim3 grid((C + 255) / 256, B);
    nemochonk_gdp_conv1d_silu_ragged_batch_kernel<<<grid, 256, 0, stream>>>(
        x_in, w_conv, conv_state_ptrs, conv_ckpt_ptrs, d_slots, d_offsets, d_lens, x_out, C, kernel_size);
}

void launch_nemochonk_gdp_recurrence_ragged_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    const __hip_bfloat16* decay_in,
    const __hip_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    float* const* ssm_state_ptrs,
    float* const* ssm_ckpt_ptrs,
    const int32_t* d_slots,
    const int32_t* d_offsets,
    const int32_t* d_lens,
    __hip_bfloat16* out,
    int B,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream) {
    if (B <= 0 || n_heads <= 0) return;
    dim3 grid(n_heads, B);
    nemochonk_gdp_recurrence_ragged_batch_kernel<<<grid, 256, 0, stream>>>(
        q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state_ptrs, ssm_ckpt_ptrs,
        d_slots, d_offsets, d_lens, out,
        n_heads, d_k, d_v, num_householder, has_lower_bound, lower_bound);
}

void launch_nemochonk_mtp_tap_ring_push_batch(
    const __hip_bfloat16* d_e3_taps,
    const __hip_bfloat16* d_h_final,
    __hip_bfloat16* const* d_ring_ptrs,
    const int32_t* d_slots,
    const int32_t* d_write_indices,
    int B,
    int D,
    bool has_3tap,
    hipStream_t stream) {
    if (B <= 0 || D <= 0) return;
    nemochonk_mtp_tap_ring_push_batch_kernel<<<B, 256, 0, stream>>>(
        d_e3_taps, d_h_final, d_ring_ptrs, d_slots, d_write_indices, D, has_3tap);
}

void launch_nemochonk_mtp_tap_ring_extract_h(
    const __hip_bfloat16* d_ring_base,
    __hip_bfloat16* d_out_h,
    int ring_start,
    int N,
    int D,
    bool has_3tap,
    hipStream_t stream) {
    if (N <= 0 || D <= 0) return;
    nemochonk_mtp_tap_ring_extract_h_kernel<<<N, 256, 0, stream>>>(
        d_ring_base, d_out_h, ring_start, D, has_3tap);
}

}
