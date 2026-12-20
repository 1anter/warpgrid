#include "bf16x.hpp"
#include "models/inkling/cuda/kernels.cuh"
#include "tp_comm.hpp"
#include <cmath>
#include <cooperative_groups.h>
#include <cstdio>
#include <cuda_fp4.h>
#include <mma.h>

namespace ink {
using namespace nvcuda;
namespace cg = cooperative_groups;

static bool can_launch_coop(const void* fn, int block_size, int grid_blocks) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int coop = 0;
    if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess || !coop) return false;
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return false;
    int max_bpsm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_bpsm, fn, block_size, 0) != cudaSuccess) return false;
    return sm_count * max_bpsm >= grid_blocks;
}

// ============================================================================
// Helpers: warp / block reductions & FP4 / FP8 conversions
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) v = warp_reduce_sum(v);
    return v;
}

static bool device_has_fp8_tc() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cached = (maj > 8 || (maj == 8 && min >= 9)) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached != 0;
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t n) {
    uint32_t sign = (n & 8u) << 28;
    uint32_t mag3 = n & 7u;
    uint32_t e = mag3 >> 1;
    uint32_t m = mag3 & 1u;
    uint32_t bits = (e == 0u) ? (m ? 0x3F000000u : 0u)
                              : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(sign | bits);
}

// Hardware Blackwell PTX (sm_100+) or portable bit-exact ALU unpack (sm_80..sm_89): 1 byte (2 x E2M1) -> float2
__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint32_t byte_val) {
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
    return make_float2(e2m1_nibble_to_f32(byte_val & 0xFu),
                       e2m1_nibble_to_f32((byte_val >> 4) & 0xFu));
#endif
}

// Fast E4M3FN byte -> float via hardware __nv_cvt_fp8_to_halfraw
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(h));
}

// Fast UE8M0 byte -> float
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f; // 2^-127
    if (e == 255) return NAN;
    uint32_t bits = uint32_t(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ __nv_bfloat162 e2m1x2_to_bf16x2(uint32_t byte_val) {
    float2 f2 = e2m1x2_to_f32x2(byte_val);
    return __floats2bfloat162_rn(f2.x, f2.y);
}

// ============================================================================
// 1. Embed + RMSNorm & standalone RMSNorm & Add
// ============================================================================

__global__ void embed_norm_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_w,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int64_t tid = token_ids[t];
    const __nv_bfloat16* row = embed_w + tid * D;
    __nv_bfloat16* dst = out + (int64_t)t * D;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]) * rstd * __bfloat162float(norm_w[d]);
        dst[d] = __float2bfloat16(v);
    }
}

void launch_embed_norm(
    const int32_t* token_ids, const __nv_bfloat16* embed_w, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out, int T, int D, float eps, cudaStream_t stream)
{
    embed_norm_kernel<<<T, 256, 0, stream>>>(token_ids, embed_w, norm_w, out, T, D, eps);
}

__global__ void split_qrgs_kernel(
    const __nv_bfloat16* __restrict__ qrgs,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ R,
    __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ sinks,
    int T, int q_dim, int r_dim, int n_heads, int row_stride)
{
    int stride = 2 * q_dim + r_dim + n_heads;
    int t = blockIdx.y;
    int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    int c = c8 << 3;
    if (t >= T || c >= stride) return;
    bool vec_ok = ((row_stride & 7) == 0) && ((q_dim & 7) == 0) && ((r_dim & 7) == 0);
    if (vec_ok && c + 8 <= q_dim) {
        reinterpret_cast<uint4*>(Q + (int64_t)t * q_dim)[c8] =
            *reinterpret_cast<const uint4*>(qrgs + (int64_t)t * row_stride + c);
    } else if (vec_ok && c >= q_dim && c + 8 <= q_dim + r_dim) {
        reinterpret_cast<uint4*>(R + (int64_t)t * r_dim)[(c - q_dim) >> 3] =
            *reinterpret_cast<const uint4*>(qrgs + (int64_t)t * row_stride + c);
    } else if (vec_ok && c >= q_dim + r_dim && c + 8 <= 2 * q_dim + r_dim) {
        reinterpret_cast<uint4*>(gate + (int64_t)t * q_dim)[(c - q_dim - r_dim) >> 3] =
            *reinterpret_cast<const uint4*>(qrgs + (int64_t)t * row_stride + c);
    } else {
        for (int j = 0; j < 8 && c + j < stride; ++j) {
            int cc = c + j;
            __nv_bfloat16 v = qrgs[(int64_t)t * row_stride + cc];
            if (cc < q_dim) {
                Q[(int64_t)t * q_dim + cc] = v;
            } else if (cc < q_dim + r_dim) {
                R[(int64_t)t * r_dim + (cc - q_dim)] = v;
            } else if (cc < 2 * q_dim + r_dim) {
                gate[(int64_t)t * q_dim + (cc - q_dim - r_dim)] = v;
            } else {
                sinks[(int64_t)t * n_heads + (cc - 2 * q_dim - r_dim)] = v;
            }
        }
    }
}

void launch_split_qrgs(
    const __nv_bfloat16* qrgs, __nv_bfloat16* Q, __nv_bfloat16* R, __nv_bfloat16* gate, __nv_bfloat16* sinks,
    int T, int q_dim, int r_dim, int n_heads, cudaStream_t stream, int row_stride)
{
    int stride = 2 * q_dim + r_dim + n_heads;
    int rs = (row_stride > 0) ? row_stride : stride;
    int chunks = (stride + 7) >> 3;
    split_qrgs_kernel<<<dim3((chunks + 255) / 256, T), 256, 0, stream>>>(
        qrgs, Q, R, gate, sinks, T, q_dim, r_dim, n_heads, rs);
}

__global__ void split_kv_kernel(
    const __nv_bfloat16* __restrict__ kv,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    int T, int kv_dim)
{
    int t = blockIdx.y;
    int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    int kv8 = kv_dim >> 3;
    if (t >= T || c8 >= 2 * kv8) return;
    uint4 v = reinterpret_cast<const uint4*>(kv + (int64_t)t * (2 * kv_dim))[c8];
    if (c8 < kv8) reinterpret_cast<uint4*>(K + (int64_t)t * kv_dim)[c8] = v;
    else reinterpret_cast<uint4*>(V + (int64_t)t * kv_dim)[c8 - kv8] = v;
}

void launch_split_kv(
    const __nv_bfloat16* kv, __nv_bfloat16* K, __nv_bfloat16* V,
    int T, int kv_dim, cudaStream_t stream)
{
    int chunks = (2 * kv_dim) >> 3;
    split_kv_kernel<<<dim3((chunks + 255) / 256, T), 256, 0, stream>>>(kv, K, V, T, kv_dim);
}

__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = x + (int64_t)t * D;
    __nv_bfloat16* yr = out + (int64_t)t * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * rstd * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16(v);
    }
}

void launch_rmsnorm(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int T, int D, float eps, cudaStream_t stream)
{
    rmsnorm_kernel<<<T, 256, 0, stream>>>(x, w, out, T, D, eps);
}

__global__ void add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

void launch_add_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
    int N, cudaStream_t stream)
{
    int threads = 256;
    add_bf16_kernel<<<(N + threads - 1) / threads, threads, 0, stream>>>(a, b, out, N);
}

// ============================================================================
// 2. Block AttnRes (fused with optional output RMSNorm)
// ============================================================================

__global__ void attn_res_kernel(
    const __nv_bfloat16* __restrict__ stack,
    int num_stack,
    int stack_stride,
    const __nv_bfloat16* __restrict__ last,
    const __nv_bfloat16* __restrict__ addend,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int T, int D, float eps)
{
    int q_idx = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    const float* q_ptr = queries + (int64_t)q_idx * D;
    int64_t row_off = (int64_t)t * D;
    int N = num_stack + 1;

    __shared__ float s_logits[16];
    __shared__ float s_inv_rms[16];
    __shared__ float s_weights[16];
    __shared__ float s_out_rstd;

    int d8 = D >> 3;
    const float4* q4 = reinterpret_cast<const float4*>(q_ptr);

    for (int n = 0; n < N; ++n) {
        float sum_sq = 0.0f;
        float dot = 0.0f;
        const uint4* src4 = (n < num_stack)
            ? reinterpret_cast<const uint4*>(stack + (int64_t)n * stack_stride + row_off)
            : reinterpret_cast<const uint4*>(last + row_off);
        const uint4* add4 = (n == num_stack && addend)
            ? reinterpret_cast<const uint4*>(addend + row_off)
            : nullptr;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 xv = src4[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float4 qv0 = q4[2 * i + 0];
            float4 qv1 = q4[2 * i + 1];
            float2 f0 = __bfloat1622float2(xp[0]);
            float2 f1 = __bfloat1622float2(xp[1]);
            float2 f2 = __bfloat1622float2(xp[2]);
            float2 f3 = __bfloat1622float2(xp[3]);
            if (add4) {
                uint4 av = add4[i];
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                float2 a0 = __bfloat1622float2(ap[0]);
                float2 a1 = __bfloat1622float2(ap[1]);
                float2 a2 = __bfloat1622float2(ap[2]);
                float2 a3 = __bfloat1622float2(ap[3]);
                f0.x += a0.x; f0.y += a0.y;
                f1.x += a1.x; f1.y += a1.y;
                f2.x += a2.x; f2.y += a2.y;
                f3.x += a3.x; f3.y += a3.y;
            }
            sum_sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum_sq))));
            sum_sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sum_sq))));
            dot = fmaf(qv0.x, f0.x, fmaf(qv0.y, f0.y, fmaf(qv0.z, f1.x, fmaf(qv0.w, f1.y, dot))));
            dot = fmaf(qv1.x, f2.x, fmaf(qv1.y, f2.y, fmaf(qv1.z, f3.x, fmaf(qv1.w, f3.y, dot))));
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
        for (int n = 0; n < N; ++n) {
            s_weights[n] = s_weights[n] * inv_sum * s_inv_rms[n];
        }
    }
    __syncthreads();

    float out_sum_sq = 0.0f;
    float4 acc0[2], acc1[2];
    int k = 0;
    for (int i = threadIdx.x; i < d8; i += blockDim.x) {
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int n = 0; n < N; ++n) {
            float w = s_weights[n];
            const uint4* src4 = (n < num_stack)
                ? reinterpret_cast<const uint4*>(stack + (int64_t)n * stack_stride + row_off)
                : reinterpret_cast<const uint4*>(last + row_off);
            uint4 xv = src4[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 f0 = __bfloat1622float2(xp[0]);
            float2 f1 = __bfloat1622float2(xp[1]);
            float2 f2 = __bfloat1622float2(xp[2]);
            float2 f3 = __bfloat1622float2(xp[3]);
            if (n == num_stack && addend) {
                uint4 av = reinterpret_cast<const uint4*>(addend + row_off)[i];
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                float2 b0 = __bfloat1622float2(ap[0]);
                float2 b1 = __bfloat1622float2(ap[1]);
                float2 b2 = __bfloat1622float2(ap[2]);
                float2 b3 = __bfloat1622float2(ap[3]);
                f0.x += b0.x; f0.y += b0.y;
                f1.x += b1.x; f1.y += b1.y;
                f2.x += b2.x; f2.y += b2.y;
                f3.x += b3.x; f3.y += b3.y;
            }
            a0.x = fmaf(w, f0.x, a0.x); a0.y = fmaf(w, f0.y, a0.y);
            a0.z = fmaf(w, f1.x, a0.z); a0.w = fmaf(w, f1.y, a0.w);
            a1.x = fmaf(w, f2.x, a1.x); a1.y = fmaf(w, f2.y, a1.y);
            a1.z = fmaf(w, f3.x, a1.z); a1.w = fmaf(w, f3.y, a1.w);
        }
        acc0[k] = a0;
        acc1[k] = a1;
        k++;
        out_sum_sq = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, out_sum_sq))));
        out_sum_sq = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, out_sum_sq))));
    }

    if (norm_w) {
        out_sum_sq = block_reduce_sum(out_sum_sq);
        if (threadIdx.x == 0) s_out_rstd = rsqrtf(out_sum_sq / (float)D + eps);
        __syncthreads();
        float rstd = s_out_rstd;
        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w + (int64_t)q_idx * D);
        uint4* dst4 = reinterpret_cast<uint4*>(out_bf16 + ((int64_t)q_idx * T + t) * D);
        k = 0;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 nv = nw4[i];
            const __nv_bfloat162* np = reinterpret_cast<const __nv_bfloat162*>(&nv);
            float2 w0 = __bfloat1622float2(np[0]);
            float2 w1 = __bfloat1622float2(np[1]);
            float2 w2 = __bfloat1622float2(np[2]);
            float2 w3 = __bfloat1622float2(np[3]);
            float4 a0 = acc0[k], a1 = acc1[k];
            k++;
            uint4 ov;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
            op[0] = __floats2bfloat162_rn(a0.x * rstd * w0.x, a0.y * rstd * w0.y);
            op[1] = __floats2bfloat162_rn(a0.z * rstd * w1.x, a0.w * rstd * w1.y);
            op[2] = __floats2bfloat162_rn(a1.x * rstd * w2.x, a1.y * rstd * w2.y);
            op[3] = __floats2bfloat162_rn(a1.z * rstd * w3.x, a1.w * rstd * w3.y);
            dst4[i] = ov;
        }
    } else if (out_bf16) {
        uint4* dst4 = reinterpret_cast<uint4*>(out_bf16 + ((int64_t)q_idx * T + t) * D);
        k = 0;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            float4 a0 = acc0[k], a1 = acc1[k];
            k++;
            uint4 ov;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
            op[0] = __floats2bfloat162_rn(a0.x, a0.y);
            op[1] = __floats2bfloat162_rn(a0.z, a0.w);
            op[2] = __floats2bfloat162_rn(a1.x, a1.y);
            op[3] = __floats2bfloat162_rn(a1.z, a1.w);
            dst4[i] = ov;
        }
    } else {
        float4* dst4 = reinterpret_cast<float4*>(out_fp32 + ((int64_t)q_idx * T + t) * D);
        k = 0;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            dst4[2 * i + 0] = acc0[k];
            dst4[2 * i + 1] = acc1[k];
            k++;
        }
    }
}

__global__ void attn_res_multiq_kernel(
    const __nv_bfloat16* __restrict__ stack,
    int num_stack,
    int stack_stride,
    const __nv_bfloat16* __restrict__ last,
    const __nv_bfloat16* __restrict__ addend,
    const float* __restrict__ queries,
    int num_q,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;

    int64_t row_off = (int64_t)t * D;
    int N = num_stack + 1;
    int d8 = D >> 3;

    __shared__ float s_inv_rms[16];
    __shared__ float s_weights[4][16];
    __shared__ float s_out_rstd[4];
    __shared__ float s_warp_buf[32];

    auto reduce_block = [&](float val) -> float {
        int wid = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        val = warp_reduce_sum(val);
        if (lane == 0) s_warp_buf[wid] = val;
        __syncthreads();
        if (wid == 0) {
            val = (lane < (blockDim.x >> 5)) ? s_warp_buf[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) s_warp_buf[0] = val;
        }
        __syncthreads();
        return s_warp_buf[0];
    };

    for (int n = 0; n < N; ++n) {
        float sum_sq = 0.0f;
        float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint4* src4 = (n < num_stack)
            ? reinterpret_cast<const uint4*>(stack + (int64_t)n * stack_stride + row_off)
            : reinterpret_cast<const uint4*>(last + row_off);
        const uint4* add4 = (n == num_stack && addend)
            ? reinterpret_cast<const uint4*>(addend + row_off)
            : nullptr;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 xv = src4[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 f0 = __bfloat1622float2(xp[0]);
            float2 f1 = __bfloat1622float2(xp[1]);
            float2 f2 = __bfloat1622float2(xp[2]);
            float2 f3 = __bfloat1622float2(xp[3]);
            if (add4) {
                uint4 av = add4[i];
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                float2 a0 = __bfloat1622float2(ap[0]);
                float2 a1 = __bfloat1622float2(ap[1]);
                float2 a2 = __bfloat1622float2(ap[2]);
                float2 a3 = __bfloat1622float2(ap[3]);
                f0.x += a0.x; f0.y += a0.y;
                f1.x += a1.x; f1.y += a1.y;
                f2.x += a2.x; f2.y += a2.y;
                f3.x += a3.x; f3.y += a3.y;
            }
            sum_sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum_sq))));
            sum_sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sum_sq))));
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < num_q) {
                    const float4* q4 = reinterpret_cast<const float4*>(queries + (int64_t)q * D);
                    float4 qv0 = q4[2 * i + 0];
                    float4 qv1 = q4[2 * i + 1];
                    dots[q] = fmaf(qv0.x, f0.x, fmaf(qv0.y, f0.y, fmaf(qv0.z, f1.x, fmaf(qv0.w, f1.y, dots[q]))));
                    dots[q] = fmaf(qv1.x, f2.x, fmaf(qv1.y, f2.y, fmaf(qv1.z, f3.x, fmaf(qv1.w, f3.y, dots[q]))));
                }
            }
        }
        float tot_ss = reduce_block(sum_sq);
        float rstd = rsqrtf(tot_ss / (float)D + 1e-6f);
        if (threadIdx.x == 0) s_inv_rms[n] = rstd;
        for (int q = 0; q < num_q; ++q) {
            float tot_dot = reduce_block(dots[q]);
            if (threadIdx.x == 0) s_weights[q][n] = tot_dot * rstd;
        }
        __syncthreads();
    }

    if (threadIdx.x < num_q) {
        int q = threadIdx.x;
        float max_l = s_weights[q][0];
        for (int n = 1; n < N; ++n) max_l = fmaxf(max_l, s_weights[q][n]);
        float sum_e = 0.0f;
        for (int n = 0; n < N; ++n) {
            float e = expf(s_weights[q][n] - max_l);
            s_weights[q][n] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        for (int n = 0; n < N; ++n) {
            s_weights[q][n] = s_weights[q][n] * inv_sum * s_inv_rms[n];
        }
    }
    __syncthreads();

    if (!norm_w) {
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            float4 a0[4], a1[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                a0[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                a1[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int n = 0; n < N; ++n) {
                const uint4* src4 = (n < num_stack)
                    ? reinterpret_cast<const uint4*>(stack + (int64_t)n * stack_stride + row_off)
                    : reinterpret_cast<const uint4*>(last + row_off);
                uint4 xv = src4[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 f0 = __bfloat1622float2(xp[0]);
                float2 f1 = __bfloat1622float2(xp[1]);
                float2 f2 = __bfloat1622float2(xp[2]);
                float2 f3 = __bfloat1622float2(xp[3]);
                if (n == num_stack && addend) {
                    uint4 av = reinterpret_cast<const uint4*>(addend + row_off)[i];
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                    float2 b0 = __bfloat1622float2(ap[0]);
                    float2 b1 = __bfloat1622float2(ap[1]);
                    float2 b2 = __bfloat1622float2(ap[2]);
                    float2 b3 = __bfloat1622float2(ap[3]);
                    f0.x += b0.x; f0.y += b0.y;
                    f1.x += b1.x; f1.y += b1.y;
                    f2.x += b2.x; f2.y += b2.y;
                    f3.x += b3.x; f3.y += b3.y;
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (q < num_q) {
                        float w = s_weights[q][n];
                        a0[q].x = fmaf(w, f0.x, a0[q].x); a0[q].y = fmaf(w, f0.y, a0[q].y);
                        a0[q].z = fmaf(w, f1.x, a0[q].z); a0[q].w = fmaf(w, f1.y, a0[q].w);
                        a1[q].x = fmaf(w, f2.x, a1[q].x); a1[q].y = fmaf(w, f2.y, a1[q].y);
                        a1[q].z = fmaf(w, f3.x, a1[q].z); a1[q].w = fmaf(w, f3.y, a1[q].w);
                    }
                }
            }
            if (out_bf16) {
                for (int q = 0; q < num_q; ++q) {
                    uint4* dst4 = reinterpret_cast<uint4*>(out_bf16 + ((int64_t)q * T + t) * D);
                    uint4 ov;
                    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
                    op[0] = __floats2bfloat162_rn(a0[q].x, a0[q].y);
                    op[1] = __floats2bfloat162_rn(a0[q].z, a0[q].w);
                    op[2] = __floats2bfloat162_rn(a1[q].x, a1[q].y);
                    op[3] = __floats2bfloat162_rn(a1[q].z, a1[q].w);
                    dst4[i] = ov;
                }
            } else {
                for (int q = 0; q < num_q; ++q) {
                    float4* dst4 = reinterpret_cast<float4*>(out_fp32 + ((int64_t)q * T + t) * D);
                    dst4[2 * i + 0] = a0[q];
                    dst4[2 * i + 1] = a1[q];
                }
            }
        }
        return;
    }

    float4 acc0_0[4], acc1_0[4], acc0_1[4], acc1_1[4];
    float out_ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int i0 = threadIdx.x;
    int i1 = threadIdx.x + blockDim.x;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int idx = (pass == 0) ? i0 : i1;
        if (idx < d8) {
            float4 a0[4], a1[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                a0[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                a1[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int n = 0; n < N; ++n) {
                const uint4* src4 = (n < num_stack)
                    ? reinterpret_cast<const uint4*>(stack + (int64_t)n * stack_stride + row_off)
                    : reinterpret_cast<const uint4*>(last + row_off);
                uint4 xv = src4[idx];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 f0 = __bfloat1622float2(xp[0]);
                float2 f1 = __bfloat1622float2(xp[1]);
                float2 f2 = __bfloat1622float2(xp[2]);
                float2 f3 = __bfloat1622float2(xp[3]);
                if (n == num_stack && addend) {
                    uint4 av = reinterpret_cast<const uint4*>(addend + row_off)[idx];
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                    float2 b0 = __bfloat1622float2(ap[0]);
                    float2 b1 = __bfloat1622float2(ap[1]);
                    float2 b2 = __bfloat1622float2(ap[2]);
                    float2 b3 = __bfloat1622float2(ap[3]);
                    f0.x += b0.x; f0.y += b0.y;
                    f1.x += b1.x; f1.y += b1.y;
                    f2.x += b2.x; f2.y += b2.y;
                    f3.x += b3.x; f3.y += b3.y;
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (q < num_q) {
                        float w = s_weights[q][n];
                        a0[q].x = fmaf(w, f0.x, a0[q].x); a0[q].y = fmaf(w, f0.y, a0[q].y);
                        a0[q].z = fmaf(w, f1.x, a0[q].z); a0[q].w = fmaf(w, f1.y, a0[q].w);
                        a1[q].x = fmaf(w, f2.x, a1[q].x); a1[q].y = fmaf(w, f2.y, a1[q].y);
                        a1[q].z = fmaf(w, f3.x, a1[q].z); a1[q].w = fmaf(w, f3.y, a1[q].w);
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < num_q) {
                    if (pass == 0) { acc0_0[q] = a0[q]; acc1_0[q] = a1[q]; }
                    else           { acc0_1[q] = a0[q]; acc1_1[q] = a1[q]; }
                    out_ss[q] = fmaf(a0[q].x, a0[q].x, fmaf(a0[q].y, a0[q].y, fmaf(a0[q].z, a0[q].z, fmaf(a0[q].w, a0[q].w, out_ss[q]))));
                    out_ss[q] = fmaf(a1[q].x, a1[q].x, fmaf(a1[q].y, a1[q].y, fmaf(a1[q].z, a1[q].z, fmaf(a1[q].w, a1[q].w, out_ss[q]))));
                }
            }
        }
    }

    for (int q = 0; q < num_q; ++q) {
        float tot = reduce_block(out_ss[q]);
        if (threadIdx.x == 0) s_out_rstd[q] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < num_q) {
            float rstd = s_out_rstd[q];
            const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w + (int64_t)q * D);
            uint4* dst4 = reinterpret_cast<uint4*>(out_bf16 + ((int64_t)q * T + t) * D);
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int idx = (pass == 0) ? i0 : i1;
                if (idx < d8) {
                    uint4 nv = nw4[idx];
                    const __nv_bfloat162* np = reinterpret_cast<const __nv_bfloat162*>(&nv);
                    float2 w0 = __bfloat1622float2(np[0]);
                    float2 w1 = __bfloat1622float2(np[1]);
                    float2 w2 = __bfloat1622float2(np[2]);
                    float2 w3 = __bfloat1622float2(np[3]);
                    float4 a0 = (pass == 0) ? acc0_0[q] : acc0_1[q];
                    float4 a1 = (pass == 0) ? acc1_0[q] : acc1_1[q];
                    uint4 ov;
                    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
                    op[0] = __floats2bfloat162_rn(a0.x * rstd * w0.x, a0.y * rstd * w0.y);
                    op[1] = __floats2bfloat162_rn(a0.z * rstd * w1.x, a0.w * rstd * w1.y);
                    op[2] = __floats2bfloat162_rn(a1.x * rstd * w2.x, a1.y * rstd * w2.y);
                    op[3] = __floats2bfloat162_rn(a1.z * rstd * w3.x, a1.w * rstd * w3.y);
                    dst4[idx] = ov;
                }
            }
        }
    }
}

void launch_attn_res(
    const __nv_bfloat16* stack, int num_stack, int stack_stride,
    const __nv_bfloat16* last, const __nv_bfloat16* addend,
    const float* queries, int num_q, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_bf16, float* out_fp32,
    int T, int D, float eps, cudaStream_t stream)
{
    int threads = ((D & 7) == 0 && (D >> 3) == 288) ? 288 : 256;
    if (num_q > 1 && num_q <= 4 && (D & 7) == 0 && (D >> 3) <= 512) {
        attn_res_multiq_kernel<<<T, threads, 0, stream>>>(
            stack, num_stack, stack_stride, last, addend, queries, num_q, norm_w,
            out_bf16, out_fp32, T, D, eps);
        return;
    }
    dim3 grid(num_q, T);
    attn_res_kernel<<<grid, threads, 0, stream>>>(
        stack, num_stack, stack_stride, last, addend, queries, norm_w,
        out_bf16, out_fp32, T, D, eps);
}

// ============================================================================
// 3. Loop Message Controller (pair_rms_norm & blend_rmsnorm)
// ============================================================================

__global__ void pair_rms_norm_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ message,
    __nv_bfloat16* __restrict__ pair_out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int d4 = D >> 2;
    const float4* d4p = reinterpret_cast<const float4*>(dest + (int64_t)t * D);
    const float4* m4p = reinterpret_cast<const float4*>(message + (int64_t)t * D);
    __nv_bfloat162* od2 = reinterpret_cast<__nv_bfloat162*>(pair_out + (int64_t)t * (2 * D));
    __nv_bfloat162* om2 = reinterpret_cast<__nv_bfloat162*>(pair_out + (int64_t)t * (2 * D) + D);

    float sd = 0.0f, sm = 0.0f;
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
        float4 vd = d4p[i], vm = m4p[i];
        sd = fmaf(vd.x, vd.x, fmaf(vd.y, vd.y, fmaf(vd.z, vd.z, fmaf(vd.w, vd.w, sd))));
        sm = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, sm))));
    }
    sd = block_reduce_sum(sd);
    sm = block_reduce_sum(sm);
    __shared__ float rd, rm;
    if (threadIdx.x == 0) {
        rd = rsqrtf(sd / (float)D + eps);
        rm = rsqrtf(sm / (float)D + eps);
    }
    __syncthreads();
    float inv_d = rd, inv_m = rm;
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
        float4 vd = d4p[i], vm = m4p[i];
        od2[2 * i + 0] = __floats2bfloat162_rn(vd.x * inv_d, vd.y * inv_d);
        od2[2 * i + 1] = __floats2bfloat162_rn(vd.z * inv_d, vd.w * inv_d);
        om2[2 * i + 0] = __floats2bfloat162_rn(vm.x * inv_m, vm.y * inv_m);
        om2[2 * i + 1] = __floats2bfloat162_rn(vm.z * inv_m, vm.w * inv_m);
    }
}

void launch_pair_rms_norm(
    const float* dest, const float* message, __nv_bfloat16* pair_out,
    int T, int D, float eps, cudaStream_t stream)
{
    pair_rms_norm_kernel<<<T, 256, 0, stream>>>(dest, message, pair_out, T, D, eps);
}

__global__ void pair_rms_ctrl_down_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __nv_bfloat16* __restrict__ W_down,
    __nv_bfloat16* __restrict__ ctrl_h,
    int T, int D, int rank, float eps)
{
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= rank || t >= T) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int d4 = D >> 2;
    const float4* d4p = reinterpret_cast<const float4*>(dest + (int64_t)t * D);
    const float4* m4p = reinterpret_cast<const float4*>(message + (int64_t)t * D);
    const uint2* wd = reinterpret_cast<const uint2*>(W_down + (int64_t)r * (2 * D));
    const uint2* wm = reinterpret_cast<const uint2*>(W_down + (int64_t)r * (2 * D) + D);

    float sd = 0.0f, sm = 0.0f, ad = 0.0f, am = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float4 vd = d4p[i];
        float4 vm = m4p[i];
        sd = fmaf(vd.x, vd.x, fmaf(vd.y, vd.y, fmaf(vd.z, vd.z, fmaf(vd.w, vd.w, sd))));
        sm = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, sm))));
        uint2 w0 = wd[i];
        uint2 w1 = wm[i];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float2 f00 = __bfloat1622float2(p0[0]);
        float2 f01 = __bfloat1622float2(p0[1]);
        float2 f10 = __bfloat1622float2(p1[0]);
        float2 f11 = __bfloat1622float2(p1[1]);
        ad = fmaf(vd.x, f00.x, fmaf(vd.y, f00.y, fmaf(vd.z, f01.x, fmaf(vd.w, f01.y, ad))));
        am = fmaf(vm.x, f10.x, fmaf(vm.y, f10.y, fmaf(vm.z, f11.x, fmaf(vm.w, f11.y, am))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sd += __shfl_down_sync(0xffffffff, sd, off);
        sm += __shfl_down_sync(0xffffffff, sm, off);
        ad += __shfl_down_sync(0xffffffff, ad, off);
        am += __shfl_down_sync(0xffffffff, am, off);
    }
    __shared__ float s_sd[8], s_sm[8], s_ad[8], s_am[8];
    if (lane == 0) {
        s_sd[wid] = sd;
        s_sm[wid] = sm;
        s_ad[wid] = ad;
        s_am[wid] = am;
    }
    __syncthreads();
    if (wid == 0) {
        float vsd = (lane < 8) ? s_sd[lane] : 0.0f;
        float vsm = (lane < 8) ? s_sm[lane] : 0.0f;
        float vad = (lane < 8) ? s_ad[lane] : 0.0f;
        float vam = (lane < 8) ? s_am[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            vsd += __shfl_down_sync(0xffffffff, vsd, off);
            vsm += __shfl_down_sync(0xffffffff, vsm, off);
            vad += __shfl_down_sync(0xffffffff, vad, off);
            vam += __shfl_down_sync(0xffffffff, vam, off);
        }
        if (lane == 0) {
            float inv_d = rsqrtf(vsd / (float)D + eps);
            float inv_m = rsqrtf(vsm / (float)D + eps);
            ctrl_h[(int64_t)t * rank + r] = __float2bfloat16(vad * inv_d + vam * inv_m);
        }
    }
}

void launch_pair_rms_ctrl_down(
    const float* dest, const float* message, const __nv_bfloat16* W_down,
    __nv_bfloat16* ctrl_h, int T, int D, int rank, float eps, cudaStream_t stream)
{
    pair_rms_ctrl_down_kernel<<<dim3(rank, T), 256, 0, stream>>>(dest, message, W_down, ctrl_h, T, D, rank, eps);
}

__global__ void pair_rms_ctrl_down_qkv_kernel(
    const float* __restrict__ dest_q, const float* __restrict__ dest_k, const float* __restrict__ dest_v,
    const float* __restrict__ messages,
    const __nv_bfloat16* __restrict__ wd_q, const __nv_bfloat16* __restrict__ wd_k, const __nv_bfloat16* __restrict__ wd_v,
    __nv_bfloat16* __restrict__ ctrl_h,
    int T, int D, int rank, float eps)
{
    int r = blockIdx.x;
    int s = blockIdx.y;
    int t = blockIdx.z;
    if (r >= rank || s >= 3 || t >= T) return;
    const float* dest = (s == 0) ? dest_q : (s == 1 ? dest_k : dest_v);
    const float* msg = messages + (int64_t)s * T * D;
    const __nv_bfloat16* W_down = (s == 0) ? wd_q : (s == 1 ? wd_k : wd_v);

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int d4 = D >> 2;
    const float4* d4p = reinterpret_cast<const float4*>(dest + (int64_t)t * D);
    const float4* m4p = reinterpret_cast<const float4*>(msg + (int64_t)t * D);
    const uint2* wd = reinterpret_cast<const uint2*>(W_down + (int64_t)r * (2 * D));
    const uint2* wm = reinterpret_cast<const uint2*>(W_down + (int64_t)r * (2 * D) + D);

    float sd = 0.0f, sm = 0.0f, ad = 0.0f, am = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float4 vd = d4p[i];
        float4 vm = m4p[i];
        sd = fmaf(vd.x, vd.x, fmaf(vd.y, vd.y, fmaf(vd.z, vd.z, fmaf(vd.w, vd.w, sd))));
        sm = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, sm))));
        uint2 w0 = wd[i];
        uint2 w1 = wm[i];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float2 f00 = __bfloat1622float2(p0[0]);
        float2 f01 = __bfloat1622float2(p0[1]);
        float2 f10 = __bfloat1622float2(p1[0]);
        float2 f11 = __bfloat1622float2(p1[1]);
        ad = fmaf(vd.x, f00.x, fmaf(vd.y, f00.y, fmaf(vd.z, f01.x, fmaf(vd.w, f01.y, ad))));
        am = fmaf(vm.x, f10.x, fmaf(vm.y, f10.y, fmaf(vm.z, f11.x, fmaf(vm.w, f11.y, am))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sd += __shfl_down_sync(0xffffffff, sd, off);
        sm += __shfl_down_sync(0xffffffff, sm, off);
        ad += __shfl_down_sync(0xffffffff, ad, off);
        am += __shfl_down_sync(0xffffffff, am, off);
    }
    __shared__ float s_sd[8], s_sm[8], s_ad[8], s_am[8];
    if (lane == 0) {
        s_sd[wid] = sd;
        s_sm[wid] = sm;
        s_ad[wid] = ad;
        s_am[wid] = am;
    }
    __syncthreads();
    if (wid == 0) {
        float vsd = (lane < 8) ? s_sd[lane] : 0.0f;
        float vsm = (lane < 8) ? s_sm[lane] : 0.0f;
        float vad = (lane < 8) ? s_ad[lane] : 0.0f;
        float vam = (lane < 8) ? s_am[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            vsd += __shfl_down_sync(0xffffffff, vsd, off);
            vsm += __shfl_down_sync(0xffffffff, vsm, off);
            vad += __shfl_down_sync(0xffffffff, vad, off);
            vam += __shfl_down_sync(0xffffffff, vam, off);
        }
        if (lane == 0) {
            float inv_d = rsqrtf(vsd / (float)D + eps);
            float inv_m = rsqrtf(vsm / (float)D + eps);
            ctrl_h[((int64_t)s * T + t) * rank + r] = __float2bfloat16(vad * inv_d + vam * inv_m);
        }
    }
}

__global__ void ctrl_gf_blend_qkv_kernel(
    const __nv_bfloat16* __restrict__ ctrl_h,
    const __nv_bfloat16* __restrict__ wg_q, const __nv_bfloat16* __restrict__ wg_k, const __nv_bfloat16* __restrict__ wg_v,
    const __nv_bfloat16* __restrict__ wf_q, const __nv_bfloat16* __restrict__ wf_k, const __nv_bfloat16* __restrict__ wf_v,
    const float* __restrict__ dest_q, const float* __restrict__ dest_k, const float* __restrict__ dest_v,
    const float* __restrict__ messages,
    float* __restrict__ out_fp32,
    int T, int D)
{
    int s = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D || s >= 3) return;

    const __nv_bfloat16* ch = ctrl_h + (int64_t)s * T * 64;
    const __nv_bfloat16* gain_w = (s == 0) ? wg_q : (s == 1 ? wg_k : wg_v);
    const __nv_bfloat16* forget_w = (s == 0) ? wf_q : (s == 1 ? wf_k : wf_v);
    const float* dest = (s == 0) ? dest_q : (s == 1 ? dest_k : dest_v);
    const float* msg = messages + (int64_t)s * T * D;
    float* out_s = out_fp32 + (int64_t)s * T * D;

    __shared__ float s_h[8][64];
    for (int idx = threadIdx.x; idx < T * 64; idx += blockDim.x) {
        s_h[idx >> 6][idx & 63] = __bfloat162float(ch[idx]);
    }
    __syncthreads();

    __nv_bfloat162 gw2 = reinterpret_cast<const __nv_bfloat162*>(gain_w + (int64_t)d * 64)[lane];
    __nv_bfloat162 fw2 = reinterpret_cast<const __nv_bfloat162*>(forget_w + (int64_t)d * 64)[lane];
    float2 gf = __bfloat1622float2(gw2);
    float2 ff = __bfloat1622float2(fw2);
    int r0 = lane * 2;

    for (int t = 0; t < T; ++t) {
        float h0 = s_h[t][r0];
        float h1 = s_h[t][r0 + 1];
        float g = warp_reduce_sum(fmaf(gf.x, h0, gf.y * h1));
        float f = warp_reduce_sum(fmaf(ff.x, h0, ff.y * h1));
        if (lane == 0) {
            int64_t off = (int64_t)t * D + d;
            out_s[off] = (1.0f - tanhf(f)) * dest[off] + tanhf(g) * msg[off];
        }
    }
}

__global__ void fp32_rmsnorm_to_bf16_qkv_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ nw_q, const __nv_bfloat16* __restrict__ nw_k, const __nv_bfloat16* __restrict__ nw_v,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    int s = blockIdx.y;
    if (t >= T || s >= 3) return;
    const __nv_bfloat16* w = (s == 0) ? nw_q : (s == 1 ? nw_k : nw_v);
    const float* xr = x + ((int64_t)s * T + t) * D;
    __nv_bfloat16* yr = out + ((int64_t)s * T + t) * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16(xr[d] * rstd * __bfloat162float(w[d]));
    }
}

__global__ void ctrl_qkv_coop_t1_kernel(
    const float* __restrict__ dest_q, const float* __restrict__ dest_k, const float* __restrict__ dest_v,
    const float* __restrict__ messages,
    const __nv_bfloat16* __restrict__ wd_q, const __nv_bfloat16* __restrict__ wd_k, const __nv_bfloat16* __restrict__ wd_v,
    const __nv_bfloat16* __restrict__ wg_q, const __nv_bfloat16* __restrict__ wg_k, const __nv_bfloat16* __restrict__ wg_v,
    const __nv_bfloat16* __restrict__ wf_q, const __nv_bfloat16* __restrict__ wf_k, const __nv_bfloat16* __restrict__ wf_v,
    const __nv_bfloat16* __restrict__ nw_q, const __nv_bfloat16* __restrict__ nw_k, const __nv_bfloat16* __restrict__ nw_v,
    __nv_bfloat16* __restrict__ ctrl_h, float* __restrict__ partial_sq, __nv_bfloat16* __restrict__ out_qkv,
    int D, float eps)
{
    cg::grid_group grid = cg::this_grid();
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* dest = (s == 0) ? dest_q : (s == 1 ? dest_k : dest_v);
    const float* msg = messages + (int64_t)s * D;
    const __nv_bfloat16* W_down = (s == 0) ? wd_q : (s == 1 ? wd_k : wd_v);
    const __nv_bfloat16* gain_w = (s == 0) ? wg_q : (s == 1 ? wg_k : wg_v);
    const __nv_bfloat16* forget_w = (s == 0) ? wf_q : (s == 1 ? wf_k : wf_v);
    const __nv_bfloat16* nw = (s == 0) ? nw_q : (s == 1 ? nw_k : nw_v);

    int d4 = D >> 2;
    const float4* d4p = reinterpret_cast<const float4*>(dest);
    const float4* m4p = reinterpret_cast<const float4*>(msg);
    int r0 = b * 2;
    int r1 = b * 2 + 1;
    const uint2* wd0 = reinterpret_cast<const uint2*>(W_down + (int64_t)r0 * (2 * D));
    const uint2* wm0 = reinterpret_cast<const uint2*>(W_down + (int64_t)r0 * (2 * D) + D);
    const uint2* wd1 = reinterpret_cast<const uint2*>(W_down + (int64_t)r1 * (2 * D));
    const uint2* wm1 = reinterpret_cast<const uint2*>(W_down + (int64_t)r1 * (2 * D) + D);

    float sd = 0.0f, sm = 0.0f;
    float ad0 = 0.0f, am0 = 0.0f, ad1 = 0.0f, am1 = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float4 vd = d4p[i];
        float4 vm = m4p[i];
        sd = fmaf(vd.x, vd.x, fmaf(vd.y, vd.y, fmaf(vd.z, vd.z, fmaf(vd.w, vd.w, sd))));
        sm = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, sm))));
        uint2 w00 = wd0[i], w01 = wm0[i];
        uint2 w10 = wd1[i], w11 = wm1[i];
        const __nv_bfloat162* p00 = reinterpret_cast<const __nv_bfloat162*>(&w00);
        const __nv_bfloat162* p01 = reinterpret_cast<const __nv_bfloat162*>(&w01);
        const __nv_bfloat162* p10 = reinterpret_cast<const __nv_bfloat162*>(&w10);
        const __nv_bfloat162* p11 = reinterpret_cast<const __nv_bfloat162*>(&w11);
        float2 f00 = __bfloat1622float2(p00[0]), f01 = __bfloat1622float2(p00[1]);
        float2 f02 = __bfloat1622float2(p01[0]), f03 = __bfloat1622float2(p01[1]);
        ad0 = fmaf(vd.x, f00.x, fmaf(vd.y, f00.y, fmaf(vd.z, f01.x, fmaf(vd.w, f01.y, ad0))));
        am0 = fmaf(vm.x, f02.x, fmaf(vm.y, f02.y, fmaf(vm.z, f03.x, fmaf(vm.w, f03.y, am0))));
        float2 f10 = __bfloat1622float2(p10[0]), f11 = __bfloat1622float2(p10[1]);
        float2 f12 = __bfloat1622float2(p11[0]), f13 = __bfloat1622float2(p11[1]);
        ad1 = fmaf(vd.x, f10.x, fmaf(vd.y, f10.y, fmaf(vd.z, f11.x, fmaf(vd.w, f11.y, ad1))));
        am1 = fmaf(vm.x, f12.x, fmaf(vm.y, f12.y, fmaf(vm.z, f13.x, fmaf(vm.w, f13.y, am1))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sd  += __shfl_down_sync(0xffffffff, sd,  off);
        sm  += __shfl_down_sync(0xffffffff, sm,  off);
        ad0 += __shfl_down_sync(0xffffffff, ad0, off);
        am0 += __shfl_down_sync(0xffffffff, am0, off);
        ad1 += __shfl_down_sync(0xffffffff, ad1, off);
        am1 += __shfl_down_sync(0xffffffff, am1, off);
    }
    __shared__ float s_sd[8], s_sm[8], s_ad0[8], s_am0[8], s_ad1[8], s_am1[8];
    if (lane == 0) {
        s_sd[wid] = sd; s_sm[wid] = sm;
        s_ad0[wid] = ad0; s_am0[wid] = am0;
        s_ad1[wid] = ad1; s_am1[wid] = am1;
    }
    __syncthreads();
    if (wid == 0) {
        float vsd  = (lane < 8) ? s_sd[lane]  : 0.0f;
        float vsm  = (lane < 8) ? s_sm[lane]  : 0.0f;
        float vad0 = (lane < 8) ? s_ad0[lane] : 0.0f;
        float vam0 = (lane < 8) ? s_am0[lane] : 0.0f;
        float vad1 = (lane < 8) ? s_ad1[lane] : 0.0f;
        float vam1 = (lane < 8) ? s_am1[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            vsd  += __shfl_down_sync(0xffffffff, vsd,  off);
            vsm  += __shfl_down_sync(0xffffffff, vsm,  off);
            vad0 += __shfl_down_sync(0xffffffff, vad0, off);
            vam0 += __shfl_down_sync(0xffffffff, vam0, off);
            vad1 += __shfl_down_sync(0xffffffff, vad1, off);
            vam1 += __shfl_down_sync(0xffffffff, vam1, off);
        }
        if (lane == 0) {
            float inv_d = rsqrtf(vsd / (float)D + 1e-6f);
            float inv_m = rsqrtf(vsm / (float)D + 1e-6f);
            ctrl_h[s * 64 + r0] = __float2bfloat16(vad0 * inv_d + vam0 * inv_m);
            ctrl_h[s * 64 + r1] = __float2bfloat16(vad1 * inv_d + vam1 * inv_m);
        }
    }

    grid.sync();

    __shared__ float s_h[64];
    __shared__ float s_v[128];
    if (tid < 64) s_h[tid] = __bfloat162float(ctrl_h[s * 64 + tid]);
    __syncthreads();

    int ch_per_blk = (D + 31) >> 5;
    int d0 = b * ch_per_blk;
    int d_end = min(D, d0 + ch_per_blk);
    int cnt = (d_end > d0) ? (d_end - d0) : 0;

    int q_id = tid >> 3;     // 0..31 (32 channels in parallel per 256-thread block!)
    int q_lane = tid & 7;    // 0..7 (each lane loads uint4 = 8 BF16 = 16B; 8*16B = 128B cache line!)
    float4 h0 = *reinterpret_cast<const float4*>(&s_h[q_lane * 8 + 0]);
    float4 h1 = *reinterpret_cast<const float4*>(&s_h[q_lane * 8 + 4]);
    float t_sq = 0.0f;
    for (int local = q_id; local < cnt; local += 32) {
        int d = d0 + local;
        uint4 gw4 = reinterpret_cast<const uint4*>(gain_w + (int64_t)d * 64)[q_lane];
        uint4 fw4 = reinterpret_cast<const uint4*>(forget_w + (int64_t)d * 64)[q_lane];
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw4);
        const __nv_bfloat162* fp = reinterpret_cast<const __nv_bfloat162*>(&fw4);
        float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[1]);
        float2 g2 = __bfloat1622float2(gp[2]), g3 = __bfloat1622float2(gp[3]);
        float2 f0 = __bfloat1622float2(fp[0]), f1 = __bfloat1622float2(fp[1]);
        float2 f2 = __bfloat1622float2(fp[2]), f3 = __bfloat1622float2(fp[3]);
        float g = fmaf(g0.x, h0.x, fmaf(g0.y, h0.y, fmaf(g1.x, h0.z, fmaf(g1.y, h0.w,
                  fmaf(g2.x, h1.x, fmaf(g2.y, h1.y, fmaf(g3.x, h1.z, g3.y * h1.w)))))));
        float f = fmaf(f0.x, h0.x, fmaf(f0.y, h0.y, fmaf(f1.x, h0.z, fmaf(f1.y, h0.w,
                  fmaf(f2.x, h1.x, fmaf(f2.y, h1.y, fmaf(f3.x, h1.z, f3.y * h1.w)))))));
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            g += __shfl_down_sync(0xffffffff, g, off, 8);
            f += __shfl_down_sync(0xffffffff, f, off, 8);
        }
        if (q_lane == 0) {
            float v = (1.0f - tanhf(f)) * dest[d] + tanhf(g) * msg[d];
            s_v[local] = v;
            t_sq += v * v;
        }
    }
    float w_sq = warp_reduce_sum(t_sq);
    if (lane == 0) s_sd[wid] = w_sq;
    __syncthreads();
    if (wid == 0) {
        float bsq = (lane < 8) ? s_sd[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bsq += __shfl_down_sync(0xffffffff, bsq, off);
        if (lane == 0) partial_sq[s * 32 + b] = bsq;
    }

    grid.sync();

    __shared__ float s_rstd;
    if (wid == 0) {
        float ps = warp_reduce_sum(partial_sq[s * 32 + lane]);
        if (lane == 0) s_rstd = rsqrtf(ps / (float)D + eps);
    }
    __syncthreads();
    if (tid < cnt) {
        int d = d0 + tid;
        out_qkv[(int64_t)s * D + d] = __float2bfloat16(s_v[tid] * s_rstd * __bfloat162float(nw[d]));
    }
}

__global__ void ctrl_single_coop_t1_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ msg,
    const __nv_bfloat16* __restrict__ W_down,
    const __nv_bfloat16* __restrict__ gain_w,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ nw,
    __nv_bfloat16* __restrict__ ctrl_h,
    float* __restrict__ partial_sq,
    __nv_bfloat16* __restrict__ out,
    int D, float eps)
{
    cg::grid_group grid = cg::this_grid();
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int d4 = D >> 2;
    const float4* d4p = reinterpret_cast<const float4*>(dest);
    const float4* m4p = reinterpret_cast<const float4*>(msg);
    const uint2* wd = reinterpret_cast<const uint2*>(W_down + (int64_t)b * (2 * D));
    const uint2* wm = reinterpret_cast<const uint2*>(W_down + (int64_t)b * (2 * D) + D);

    float sd = 0.0f, sm = 0.0f, ad = 0.0f, am = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float4 vd = d4p[i];
        float4 vm = m4p[i];
        sd = fmaf(vd.x, vd.x, fmaf(vd.y, vd.y, fmaf(vd.z, vd.z, fmaf(vd.w, vd.w, sd))));
        sm = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, sm))));
        uint2 w0 = wd[i];
        uint2 w1 = wm[i];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float2 f00 = __bfloat1622float2(p0[0]);
        float2 f01 = __bfloat1622float2(p0[1]);
        float2 f10 = __bfloat1622float2(p1[0]);
        float2 f11 = __bfloat1622float2(p1[1]);
        ad = fmaf(vd.x, f00.x, fmaf(vd.y, f00.y, fmaf(vd.z, f01.x, fmaf(vd.w, f01.y, ad))));
        am = fmaf(vm.x, f10.x, fmaf(vm.y, f10.y, fmaf(vm.z, f11.x, fmaf(vm.w, f11.y, am))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sd += __shfl_down_sync(0xffffffff, sd, off);
        sm += __shfl_down_sync(0xffffffff, sm, off);
        ad += __shfl_down_sync(0xffffffff, ad, off);
        am += __shfl_down_sync(0xffffffff, am, off);
    }
    __shared__ float s_sd[8], s_sm[8], s_ad[8], s_am[8];
    if (lane == 0) {
        s_sd[wid] = sd; s_sm[wid] = sm; s_ad[wid] = ad; s_am[wid] = am;
    }
    __syncthreads();
    if (wid == 0) {
        float vsd = (lane < 8) ? s_sd[lane] : 0.0f;
        float vsm = (lane < 8) ? s_sm[lane] : 0.0f;
        float vad = (lane < 8) ? s_ad[lane] : 0.0f;
        float vam = (lane < 8) ? s_am[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            vsd += __shfl_down_sync(0xffffffff, vsd, off);
            vsm += __shfl_down_sync(0xffffffff, vsm, off);
            vad += __shfl_down_sync(0xffffffff, vad, off);
            vam += __shfl_down_sync(0xffffffff, vam, off);
        }
        if (lane == 0) {
            float inv_d = rsqrtf(vsd / (float)D + 1e-6f);
            float inv_m = rsqrtf(vsm / (float)D + 1e-6f);
            ctrl_h[b] = __float2bfloat16(vad * inv_d + vam * inv_m);
        }
    }

    grid.sync();

    __shared__ float s_h[64];
    __shared__ float s_v[64];
    if (tid < 64) s_h[tid] = __bfloat162float(ctrl_h[tid]);
    __syncthreads();

    int ch_per_blk = (D + 63) >> 6;
    int d0 = b * ch_per_blk;
    int d_end = min(D, d0 + ch_per_blk);
    int cnt = (d_end > d0) ? (d_end - d0) : 0;

    int q_id = tid >> 3;
    int q_lane = tid & 7;
    float4 h0 = *reinterpret_cast<const float4*>(&s_h[q_lane * 8 + 0]);
    float4 h1 = *reinterpret_cast<const float4*>(&s_h[q_lane * 8 + 4]);
    float t_sq = 0.0f;
    for (int local = q_id; local < cnt; local += 32) {
        int d = d0 + local;
        uint4 gw4 = reinterpret_cast<const uint4*>(gain_w + (int64_t)d * 64)[q_lane];
        uint4 fw4 = reinterpret_cast<const uint4*>(forget_w + (int64_t)d * 64)[q_lane];
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw4);
        const __nv_bfloat162* fp = reinterpret_cast<const __nv_bfloat162*>(&fw4);
        float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[1]);
        float2 g2 = __bfloat1622float2(gp[2]), g3 = __bfloat1622float2(gp[3]);
        float2 f0 = __bfloat1622float2(fp[0]), f1 = __bfloat1622float2(fp[1]);
        float2 f2 = __bfloat1622float2(fp[2]), f3 = __bfloat1622float2(fp[3]);
        float g = fmaf(g0.x, h0.x, fmaf(g0.y, h0.y, fmaf(g1.x, h0.z, fmaf(g1.y, h0.w,
                  fmaf(g2.x, h1.x, fmaf(g2.y, h1.y, fmaf(g3.x, h1.z, g3.y * h1.w)))))));
        float f = fmaf(f0.x, h0.x, fmaf(f0.y, h0.y, fmaf(f1.x, h0.z, fmaf(f1.y, h0.w,
                  fmaf(f2.x, h1.x, fmaf(f2.y, h1.y, fmaf(f3.x, h1.z, f3.y * h1.w)))))));
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            g += __shfl_down_sync(0xffffffff, g, off, 8);
            f += __shfl_down_sync(0xffffffff, f, off, 8);
        }
        if (q_lane == 0) {
            float v = (1.0f - tanhf(f)) * dest[d] + tanhf(g) * msg[d];
            s_v[local] = v;
            t_sq += v * v;
        }
    }
    float w_sq = warp_reduce_sum(t_sq);
    if (lane == 0) s_sd[wid] = w_sq;
    __syncthreads();
    if (wid == 0) {
        float bsq = (lane < 8) ? s_sd[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bsq += __shfl_down_sync(0xffffffff, bsq, off);
        if (lane == 0) partial_sq[b] = bsq;
    }

    grid.sync();

    __shared__ float s_rstd;
    if (wid < 2) {
        float ps = partial_sq[tid];
        ps = warp_reduce_sum(ps);
        if (lane == 0) s_sm[wid] = ps;
    }
    __syncthreads();
    if (tid == 0) {
        s_rstd = rsqrtf((s_sm[0] + s_sm[1]) / (float)D + eps);
    }
    __syncthreads();
    if (tid < cnt) {
        int d = d0 + tid;
        out[d] = __float2bfloat16(s_v[tid] * s_rstd * __bfloat162float(nw[d]));
    }
}

void launch_controller_single_small_t(
    const float* dest, const float* msg,
    const __nv_bfloat16* W_down, const __nv_bfloat16* gain_w, const __nv_bfloat16* forget_w,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* ctrl_h_scratch, float* tmp_fp32, __nv_bfloat16* out,
    int T, int D, int rank, float eps, cudaStream_t stream)
{
    static int coop_ok = -1;
    if (coop_ok < 0) coop_ok = can_launch_coop((const void*)ctrl_single_coop_t1_kernel, 256, 64) ? 1 : 0;
    if (T == 1 && rank == 64 && (D & 3) == 0 && D <= 4096 && tmp_fp32 != nullptr && coop_ok == 1) {
        void* args[] = {
            &dest, &msg, &W_down, &gain_w, &forget_w, &norm_w,
            &ctrl_h_scratch, &tmp_fp32, &out, &D, &eps
        };
        cudaLaunchCooperativeKernel((const void*)ctrl_single_coop_t1_kernel, dim3(64), dim3(256), args, 0, stream);
        return;
    }
    launch_pair_rms_ctrl_down(dest, msg, W_down, ctrl_h_scratch, T, D, rank, 1e-6f, stream);
    launch_fused_ctrl_blend_rmsnorm(ctrl_h_scratch, gain_w, forget_w, dest, msg, norm_w, out, T, D, rank, eps, stream, tmp_fp32);
}

void launch_controller_qkv_small_t(
    const float* dest_q, const float* dest_k, const float* dest_v,
    const float* messages,
    const __nv_bfloat16* wd_q, const __nv_bfloat16* wd_k, const __nv_bfloat16* wd_v,
    const __nv_bfloat16* wg_q, const __nv_bfloat16* wg_k, const __nv_bfloat16* wg_v,
    const __nv_bfloat16* wf_q, const __nv_bfloat16* wf_k, const __nv_bfloat16* wf_v,
    const __nv_bfloat16* nw_q, const __nv_bfloat16* nw_k, const __nv_bfloat16* nw_v,
    __nv_bfloat16* ctrl_h_scratch, float* blend_scratch, __nv_bfloat16* out_qkv,
    int T, int D, int rank, float eps, cudaStream_t stream)
{
    static int coop_qkv_ok = -1;
    if (coop_qkv_ok < 0) coop_qkv_ok = can_launch_coop((const void*)ctrl_qkv_coop_t1_kernel, 256, 96) ? 1 : 0;
    if (T == 1 && rank == 64 && (D & 3) == 0 && D <= 4096 && blend_scratch != nullptr && coop_qkv_ok == 1) {
        void* args[] = {
            &dest_q, &dest_k, &dest_v, &messages,
            &wd_q, &wd_k, &wd_v,
            &wg_q, &wg_k, &wg_v,
            &wf_q, &wf_k, &wf_v,
            &nw_q, &nw_k, &nw_v,
            &ctrl_h_scratch, &blend_scratch, &out_qkv,
            &D, &eps
        };
        cudaLaunchCooperativeKernel((const void*)ctrl_qkv_coop_t1_kernel, dim3(32, 3), dim3(256), args, 0, stream);
        return;
    }
    pair_rms_ctrl_down_qkv_kernel<<<dim3(rank, 3, T), 256, 0, stream>>>(
        dest_q, dest_k, dest_v, messages, wd_q, wd_k, wd_v, ctrl_h_scratch, T, D, rank, 1e-6f);
    ctrl_gf_blend_qkv_kernel<<<dim3((D + 3) / 4, 3), 128, 0, stream>>>(
        ctrl_h_scratch, wg_q, wg_k, wg_v, wf_q, wf_k, wf_v, dest_q, dest_k, dest_v, messages, blend_scratch, T, D);
    fp32_rmsnorm_to_bf16_qkv_kernel<<<dim3(T, 3), 256, 0, stream>>>(
        blend_scratch, nw_q, nw_k, nw_v, out_qkv, T, D, eps);
}

__global__ void rel_proj_small_t_kernel(
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ rel_proj,
    __nv_bfloat16* __restrict__ out,
    int rows, int d_rel, int rel_extent)
{
    int row = blockIdx.y;
    int col = blockIdx.x * 64 + threadIdx.x;
    if (row >= rows) return;
    __shared__ float sr[32];
    if (threadIdx.x < d_rel) {
        sr[threadIdx.x] = __bfloat162float(R[(int64_t)row * d_rel + threadIdx.x]);
    }
    __syncthreads();
    if (col < rel_extent) {
        float acc = 0.0f;
        for (int k = 0; k < d_rel; ++k) {
            acc = fmaf(sr[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + col]), acc);
        }
        out[(int64_t)row * rel_extent + col] = __float2bfloat16(acc);
    }
}

void launch_rel_proj_small_t(
    const __nv_bfloat16* R, const __nv_bfloat16* rel_proj, __nv_bfloat16* out,
    int rows, int d_rel, int rel_extent, cudaStream_t stream)
{
    rel_proj_small_t_kernel<<<dim3((rel_extent + 63) / 64, rows), 64, 0, stream>>>(
        R, rel_proj, out, rows, d_rel, rel_extent);
}

__global__ void fused_ctrl_blend_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ ctrl_h,    // [T, rank=64]
    const __nv_bfloat16* __restrict__ gain_w,    // [D, rank]
    const __nv_bfloat16* __restrict__ forget_w,  // [D, rank]
    const float* __restrict__ dest,              // [T, D]
    const float* __restrict__ message,           // [T, D]
    const __nv_bfloat16* __restrict__ norm_w,    // [D]
    __nv_bfloat16* __restrict__ out,             // [T, D]
    int T, int D, int rank, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_h[64];
    if (threadIdx.x < rank) {
        s_h[threadIdx.x] = __bfloat162float(ctrl_h[(int64_t)t * rank + threadIdx.x]);
    }
    __syncthreads();

    int64_t off = (int64_t)t * D;
    float reg[12];
    float sum_sq = 0.0f;
    int k = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const uint4* gw4 = reinterpret_cast<const uint4*>(gain_w + (int64_t)d * rank);
        const uint4* fw4 = reinterpret_cast<const uint4*>(forget_w + (int64_t)d * rank);
        float g = 0.0f, f = 0.0f;
        // rank = 64 -> 8 uint4 loads (8 bf16 each)
        #pragma unroll
        for (int r8 = 0; r8 < 8; ++r8) {
            uint4 gv = gw4[r8];
            uint4 fv = fw4[r8];
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* fp = reinterpret_cast<const __nv_bfloat162*>(&fv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 gf = __bfloat1622float2(gp[j]);
                float2 ff = __bfloat1622float2(fp[j]);
                float h0 = s_h[r8 * 8 + j * 2 + 0];
                float h1 = s_h[r8 * 8 + j * 2 + 1];
                g = fmaf(gf.x, h0, fmaf(gf.y, h1, g));
                f = fmaf(ff.x, h0, fmaf(ff.y, h1, f));
            }
        }
        float v = (1.0f - tanhf(f)) * dest[off + d] + tanhf(g) * message[off + d];
        reg[k++] = v;
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    k = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out[off + d] = __float2bfloat16(reg[k++] * rstd * __bfloat162float(norm_w[d]));
    }
}

// High-bandwidth 48-SM coalesced controller projection + blend (T = 1..8)
// 1 warp = 1 output channel d; 32 lanes read 64 BF16s (128B cache line) coalesced!
__global__ void ctrl_gf_blend_small_t_kernel(
    const __nv_bfloat16* __restrict__ ctrl_h,    // [T, 64]
    const __nv_bfloat16* __restrict__ gain_w,    // [D, 64]
    const __nv_bfloat16* __restrict__ forget_w,  // [D, 64]
    const float* __restrict__ dest,              // [T, D]
    const float* __restrict__ message,           // [T, D]
    float* __restrict__ out_fp32,                // [T, D]
    int T, int D)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    __shared__ float s_h[8][64];
    for (int idx = threadIdx.x; idx < T * 64; idx += blockDim.x) {
        s_h[idx >> 6][idx & 63] = __bfloat162float(ctrl_h[idx]);
    }
    __syncthreads();

    // Each lane reads 2 contiguous BF16s of gain_w[d] and forget_w[d] (rank = 64 -> 32 lanes * 2)
    __nv_bfloat162 gw2 = reinterpret_cast<const __nv_bfloat162*>(gain_w + (int64_t)d * 64)[lane];
    __nv_bfloat162 fw2 = reinterpret_cast<const __nv_bfloat162*>(forget_w + (int64_t)d * 64)[lane];
    float2 gf = __bfloat1622float2(gw2);
    float2 ff = __bfloat1622float2(fw2);
    int r0 = lane * 2;

    for (int t = 0; t < T; ++t) {
        float h0 = s_h[t][r0];
        float h1 = s_h[t][r0 + 1];
        float g = warp_reduce_sum(fmaf(gf.x, h0, gf.y * h1));
        float f = warp_reduce_sum(fmaf(ff.x, h0, ff.y * h1));
        if (lane == 0) {
            int64_t off = (int64_t)t * D + d;
            out_fp32[off] = (1.0f - tanhf(f)) * dest[off] + tanhf(g) * message[off];
        }
    }
}

__global__ void fp32_rmsnorm_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + (int64_t)t * D;
    __nv_bfloat16* yr = out + (int64_t)t * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16(xr[d] * rstd * __bfloat162float(w[d]));
    }
}

__global__ void ctrl_blend_rmsnorm_kernel(
    const float* __restrict__ gain,
    const float* __restrict__ forget,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int64_t off4 = ((int64_t)t * D) >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(gain) + off4;
    const float4* f4 = reinterpret_cast<const float4*>(forget) + off4;
    const float4* d4p = reinterpret_cast<const float4*>(dest) + off4;
    const float4* m4 = reinterpret_cast<const float4*>(message) + off4;
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out + (int64_t)t * D);
    int d4 = D >> 2;
    float4 reg[4];
    float sum_sq = 0.0f;
    int k = 0;
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
        float4 gv = g4[i], fv = f4[i], dv = d4p[i], mv = m4[i];
        float4 v;
        v.x = (1.0f - tanhf(fv.x)) * dv.x + tanhf(gv.x) * mv.x;
        v.y = (1.0f - tanhf(fv.y)) * dv.y + tanhf(gv.y) * mv.y;
        v.z = (1.0f - tanhf(fv.z)) * dv.z + tanhf(gv.z) * mv.z;
        v.w = (1.0f - tanhf(fv.w)) * dv.w + tanhf(gv.w) * mv.w;
        reg[k++] = v;
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    k = 0;
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
        float4 v = reg[k++];
        float2 w0 = __bfloat1622float2(nw2[2 * i + 0]);
        float2 w1 = __bfloat1622float2(nw2[2 * i + 1]);
        o2[2 * i + 0] = __floats2bfloat162_rn(v.x * rstd * w0.x, v.y * rstd * w0.y);
        o2[2 * i + 1] = __floats2bfloat162_rn(v.z * rstd * w1.x, v.w * rstd * w1.y);
    }
}

void launch_ctrl_blend_rmsnorm(
    const float* gain, const float* forget,
    const float* dest, const float* message,
    const __nv_bfloat16* norm_w, __nv_bfloat16* out,
    int T, int D, float eps, cudaStream_t stream)
{
    ctrl_blend_rmsnorm_kernel<<<T, 256, 0, stream>>>(gain, forget, dest, message, norm_w, out, T, D, eps);
}

void launch_fused_ctrl_blend_rmsnorm(
    const __nv_bfloat16* ctrl_h, const __nv_bfloat16* gain_w, const __nv_bfloat16* forget_w,
    const float* dest, const float* message, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out, int T, int D, int rank, float eps, cudaStream_t stream,
    float* tmp_fp32)
{
    if (T <= 8 && rank == 64 && tmp_fp32 != nullptr) {
        ctrl_gf_blend_small_t_kernel<<<(D + 3) / 4, 128, 0, stream>>>(
            ctrl_h, gain_w, forget_w, dest, message, tmp_fp32, T, D);
        fp32_rmsnorm_to_bf16_kernel<<<T, 256, 0, stream>>>(tmp_fp32, norm_w, out, T, D, eps);
    } else {
        fused_ctrl_blend_rmsnorm_kernel<<<T, 256, 0, stream>>>(
            ctrl_h, gain_w, forget_w, dest, message, norm_w, out, T, D, rank, eps);
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float* d, const uint32_t* a, const uint32_t* b, const float* c)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float* d, const uint32_t* a, const uint32_t* b, const float* c)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)d; (void)a; (void)b; (void)c;
    __trap();
#endif
}

__device__ __forceinline__ float fast_tanhf(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ size_t nvfp4_swizzle_idx(int row, int col, int K_s_pad) {
    int tm = row >> 7;
    int tk = col >> 2;
    int m_in = row & 127;
    int k_in = col & 3;
    return ((size_t)tm * (K_s_pad >> 2) + tk) * 512 + (m_in & 31) * 16 + (m_in >> 5) * 4 + k_in;
}

__device__ __forceinline__ void mxfp8_ue8m0_scale(float bmax, uint8_t& s_u8, float& inv_s) {
    if (bmax <= 0.0f) {
        s_u8 = 127u;
        inv_s = 0.0f;
        return;
    }
    float need = fmaxf(bmax * (1.0f / 448.0f), 1.17549435e-38f);
    uint32_t bits = __float_as_uint(need);
    int exp_i = (int)((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0 ? 1 : 0);
    exp_i = max(-126, min(127, exp_i));
    s_u8 = (uint8_t)(exp_i + 127);
    inv_s = __uint_as_float((uint32_t)(127 - exp_i) << 23);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b)
{
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* glob_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* glob_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* glob_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_commit()
{
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait()
{
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__global__ void ctrl_pair_rms_down_tc_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __nv_bfloat16* __restrict__ W_down,
    __nv_bfloat16* __restrict__ ctrl_h,
    int T, int D, float eps)
{
    int t_base = blockIdx.x * 32;
    int tid_blk = threadIdx.x;
    int wid = tid_blk >> 5;
    int lane = tid_blk & 31;
    int mw = wid >> 2;
    int nw = wid & 3;
    int group_id = lane >> 2;
    int tid = lane & 3;

    __shared__ __nv_bfloat16 sm_d[32][16];
    __shared__ __nv_bfloat16 sm_m[32][16];
    __shared__ __nv_bfloat16 sm_w0[64][16];
    __shared__ __nv_bfloat16 sm_w1[64][16];
    __shared__ float sm_rd[32];
    __shared__ float sm_rm[32];

    float acc_d[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_m[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    int r_load = (tid_blk & 127) >> 2;
    int c4_load = tid_blk & 3;
    int is_msg_loader = tid_blk >> 7;
    float ss_local = 0.0f;

    int w_which = tid_blk >> 7;
    int w_local = tid_blk & 127;
    int w_row = w_local >> 1;
    int w_half = w_local & 1;

    for (int k = 0; k < D; k += 16) {
        int t_l = t_base + r_load;
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t_l < T) {
            const float* src = is_msg_loader ? message : dest;
            v4 = *reinterpret_cast<const float4*>(src + (int64_t)t_l * D + k + c4_load * 4);
        }
        ss_local = fmaf(v4.x, v4.x, fmaf(v4.y, v4.y, fmaf(v4.z, v4.z, fmaf(v4.w, v4.w, ss_local))));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v4.x, v4.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v4.z, v4.w);
        if (is_msg_loader) {
            *reinterpret_cast<__nv_bfloat162*>(&sm_m[r_load][c4_load * 4 + 0]) = b0;
            *reinterpret_cast<__nv_bfloat162*>(&sm_m[r_load][c4_load * 4 + 2]) = b1;
        } else {
            *reinterpret_cast<__nv_bfloat162*>(&sm_d[r_load][c4_load * 4 + 0]) = b0;
            *reinterpret_cast<__nv_bfloat162*>(&sm_d[r_load][c4_load * 4 + 2]) = b1;
        }

        const uint4* wp = reinterpret_cast<const uint4*>(
            W_down + (int64_t)w_row * (2 * D) + (w_which ? D : 0) + k + w_half * 8);
        uint4 wv = *wp;
        if (w_which == 0) {
            reinterpret_cast<uint4*>(sm_w0[w_row])[w_half] = wv;
        } else {
            reinterpret_cast<uint4*>(sm_w1[w_row])[w_half] = wv;
        }
        __syncthreads();

        int mr0 = mw * 16 + group_id;
        int mr1 = mr0 + 8;
        uint32_t ad[4], am[4];
        ad[0] = *reinterpret_cast<const uint32_t*>(&sm_d[mr0][tid * 2]);
        ad[1] = *reinterpret_cast<const uint32_t*>(&sm_d[mr1][tid * 2]);
        ad[2] = *reinterpret_cast<const uint32_t*>(&sm_d[mr0][tid * 2 + 8]);
        ad[3] = *reinterpret_cast<const uint32_t*>(&sm_d[mr1][tid * 2 + 8]);
        am[0] = *reinterpret_cast<const uint32_t*>(&sm_m[mr0][tid * 2]);
        am[1] = *reinterpret_cast<const uint32_t*>(&sm_m[mr1][tid * 2]);
        am[2] = *reinterpret_cast<const uint32_t*>(&sm_m[mr0][tid * 2 + 8]);
        am[3] = *reinterpret_cast<const uint32_t*>(&sm_m[mr1][tid * 2 + 8]);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int wr = nw * 16 + j * 8 + group_id;
            uint32_t bw0[2], bw1[2];
            bw0[0] = *reinterpret_cast<const uint32_t*>(&sm_w0[wr][tid * 2]);
            bw0[1] = *reinterpret_cast<const uint32_t*>(&sm_w0[wr][tid * 2 + 8]);
            bw1[0] = *reinterpret_cast<const uint32_t*>(&sm_w1[wr][tid * 2]);
            bw1[1] = *reinterpret_cast<const uint32_t*>(&sm_w1[wr][tid * 2 + 8]);
            mma_m16n8k16_bf16(acc_d[j], ad, bw0, acc_d[j]);
            mma_m16n8k16_bf16(acc_m[j], am, bw1, acc_m[j]);
        }
        __syncthreads();
    }

    ss_local += __shfl_xor_sync(0xffffffff, ss_local, 1);
    ss_local += __shfl_xor_sync(0xffffffff, ss_local, 2);
    if (c4_load == 0) {
        float inv_r = rsqrtf(ss_local / (float)D + eps);
        if (is_msg_loader) sm_rm[r_load] = inv_r;
        else sm_rd[r_load] = inv_r;
    }
    __syncthreads();

    int mr0 = mw * 16 + group_id;
    int mr1 = mr0 + 8;
    float rd0 = sm_rd[mr0], rm0 = sm_rm[mr0];
    float rd1 = sm_rd[mr1], rm1 = sm_rm[mr1];
    int t0 = t_base + mr0;
    int t1 = t_base + mr1;

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int col = nw * 16 + j * 8 + tid * 2;
        if (t0 < T) {
            float v0 = acc_d[j][0] * rd0 + acc_m[j][0] * rm0;
            float v1 = acc_d[j][1] * rd0 + acc_m[j][1] * rm0;
            *reinterpret_cast<__nv_bfloat162*>(ctrl_h + (int64_t)t0 * 64 + col) = __floats2bfloat162_rn(v0, v1);
        }
        if (t1 < T) {
            float v2 = acc_d[j][2] * rd1 + acc_m[j][2] * rm1;
            float v3 = acc_d[j][3] * rd1 + acc_m[j][3] * rm1;
            *reinterpret_cast<__nv_bfloat162*>(ctrl_h + (int64_t)t1 * 64 + col) = __floats2bfloat162_rn(v2, v3);
        }
    }
}

void launch_ctrl_pair_rms_down_tc(
    const float* dest, const float* message,
    const __nv_bfloat16* W_down, __nv_bfloat16* ctrl_h,
    int T, int D, int rank, float eps, cudaStream_t stream)
{
    if (rank == 64 && (D & 15) == 0) {
        ctrl_pair_rms_down_tc_kernel<<<(T + 31) / 32, 256, 0, stream>>>(
            dest, message, W_down, ctrl_h, T, D, eps);
    } else {
        launch_pair_rms_ctrl_down(dest, message, W_down, ctrl_h, T, D, rank, eps, stream);
    }
}

__global__ void ctrl_up_blend_rmsnorm_tc_kernel(
    const __nv_bfloat16* __restrict__ ctrl_h,
    const __nv_bfloat16* __restrict__ gain_w,
    const __nv_bfloat16* __restrict__ forget_w,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    extern __shared__ __nv_bfloat16 sm_blend[];
    int t_base = blockIdx.x * 16;
    int tid_blk = threadIdx.x;
    int wid = tid_blk >> 5;
    int lane = tid_blk & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    __shared__ __nv_bfloat16 sm_h[16][64];
    __shared__ float sm_row_ss[16];

    if (tid_blk < 128) {
        int r = tid_blk >> 3;
        int c8 = tid_blk & 7;
        int t = t_base + r;
        if (t < T) {
            reinterpret_cast<uint4*>(sm_h[r])[c8] = reinterpret_cast<const uint4*>(ctrl_h + (int64_t)t * 64)[c8];
        } else {
            reinterpret_cast<uint4*>(sm_h[r])[c8] = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid_blk < 16) sm_row_ss[tid_blk] = 0.0f;
    __syncthreads();

    uint32_t ah[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int kc = k * 16 + tid * 2;
        ah[k][0] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id][kc]);
        ah[k][1] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id + 8][kc]);
        ah[k][2] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id][kc + 8]);
        ah[k][3] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id + 8][kc + 8]);
    }

    int total_tiles = D >> 3;
    float ss0 = 0.0f, ss1 = 0.0f;
    int t0 = t_base + group_id;
    int t1 = t0 + 8;

    for (int ct = wid; ct < total_tiles; ct += 16) {
        int col_base = ct * 8;
        int w_row = col_base + group_id;
        float gv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float fv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int kc = k * 16 + tid * 2;
            uint32_t bg[2], bf[2];
            bg[0] = *reinterpret_cast<const uint32_t*>(gain_w + (int64_t)w_row * 64 + kc);
            bg[1] = *reinterpret_cast<const uint32_t*>(gain_w + (int64_t)w_row * 64 + kc + 8);
            bf[0] = *reinterpret_cast<const uint32_t*>(forget_w + (int64_t)w_row * 64 + kc);
            bf[1] = *reinterpret_cast<const uint32_t*>(forget_w + (int64_t)w_row * 64 + kc + 8);
            mma_m16n8k16_bf16(gv, ah[k], bg, gv);
            mma_m16n8k16_bf16(fv, ah[k], bf, fv);
        }
        int c0 = col_base + tid * 2;
        if (t0 < T) {
            float2 d0 = *reinterpret_cast<const float2*>(dest + (int64_t)t0 * D + c0);
            float2 m0 = *reinterpret_cast<const float2*>(message + (int64_t)t0 * D + c0);
            float v0 = (1.0f - tanhf(fv[0])) * d0.x + tanhf(gv[0]) * m0.x;
            float v1 = (1.0f - tanhf(fv[1])) * d0.y + tanhf(gv[1]) * m0.y;
            *reinterpret_cast<__nv_bfloat162*>(sm_blend + (int64_t)group_id * D + c0) = __floats2bfloat162_rn(v0, v1);
            ss0 = fmaf(v0, v0, fmaf(v1, v1, ss0));
        }
        if (t1 < T) {
            float2 d1 = *reinterpret_cast<const float2*>(dest + (int64_t)t1 * D + c0);
            float2 m1 = *reinterpret_cast<const float2*>(message + (int64_t)t1 * D + c0);
            float v2 = (1.0f - tanhf(fv[2])) * d1.x + tanhf(gv[2]) * m1.x;
            float v3 = (1.0f - tanhf(fv[3])) * d1.y + tanhf(gv[3]) * m1.y;
            *reinterpret_cast<__nv_bfloat162*>(sm_blend + (int64_t)(group_id + 8) * D + c0) = __floats2bfloat162_rn(v2, v3);
            ss1 = fmaf(v2, v2, fmaf(v3, v3, ss1));
        }
    }

    ss0 += __shfl_xor_sync(0xffffffff, ss0, 1);
    ss0 += __shfl_xor_sync(0xffffffff, ss0, 2);
    ss1 += __shfl_xor_sync(0xffffffff, ss1, 1);
    ss1 += __shfl_xor_sync(0xffffffff, ss1, 2);
    if (tid == 0) {
        atomicAdd(&sm_row_ss[group_id], ss0);
        atomicAdd(&sm_row_ss[group_id + 8], ss1);
    }
    __syncthreads();

    int d8 = D >> 3;
    for (int r = 0; r < 16; ++r) {
        int t = t_base + r;
        if (t >= T) break;
        float rstd = rsqrtf(sm_row_ss[r] / (float)D + eps);
        const uint4* src4 = reinterpret_cast<const uint4*>(sm_blend + (int64_t)r * D);
        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* dst4 = reinterpret_cast<uint4*>(out + (int64_t)t * D);
        for (int i = tid_blk; i < d8; i += 512) {
            uint4 xv = src4[i];
            uint4 nv = nw4[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* np = reinterpret_cast<const __nv_bfloat162*>(&nv);
            uint4 ov;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xp[p]);
                float2 wf = __bfloat1622float2(np[p]);
                op[p] = __floats2bfloat162_rn(xf.x * rstd * wf.x, xf.y * rstd * wf.y);
            }
            dst4[i] = ov;
        }
    }
}

void launch_ctrl_up_blend_rmsnorm_tc(
    const __nv_bfloat16* ctrl_h, const __nv_bfloat16* gain_w, const __nv_bfloat16* forget_w,
    const float* dest, const float* message, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out, int T, int D, int rank, float eps, cudaStream_t stream)
{
    size_t smem_bytes = (size_t)16 * D * sizeof(__nv_bfloat16);
    if (rank == 64 && (D & 7) == 0 && smem_bytes <= 96 * 1024) {
        static size_t smem_configured = 0;
        if (smem_bytes > smem_configured) {
            cudaFuncSetAttribute(ctrl_up_blend_rmsnorm_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            smem_configured = smem_bytes;
        }
        ctrl_up_blend_rmsnorm_tc_kernel<<<(T + 15) / 16, 512, smem_bytes, stream>>>(
            ctrl_h, gain_w, forget_w, dest, message, norm_w, out, T, D, eps);
    } else {
        launch_fused_ctrl_blend_rmsnorm(ctrl_h, gain_w, forget_w, dest, message, norm_w, out, T, D, rank, eps, stream, nullptr);
    }
}

__global__ void __launch_bounds__(256, 3) ctrl_pair_rms_down_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ dest,
    const __nv_bfloat16* __restrict__ message,
    const __nv_bfloat16* __restrict__ W_down,
    __nv_bfloat16* __restrict__ ctrl_h,
    int T, int D, float eps)
{
    int t_base = blockIdx.x * 32;
    int tid_blk = threadIdx.x;
    int wid = tid_blk >> 5;
    int lane = tid_blk & 31;
    int mw = wid >> 2;
    int nw = wid & 3;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int mat = lane >> 3;
    int sub_r = lane & 7;

    __shared__ __nv_bfloat16 sm_d[32][72];
    __shared__ __nv_bfloat16 sm_m[32][72];
    __shared__ __nv_bfloat16 sm_w0[64][72];
    __shared__ __nv_bfloat16 sm_w1[64][72];
    __shared__ float sm_rd[32];
    __shared__ float sm_rm[32];

    float acc_d[2][4] = {};
    float acc_m[2][4] = {};

    int is_msg = tid_blk >> 7;
    int local128 = tid_blk & 127;
    int r_load = local128 >> 2;
    int c4 = local128 & 3;
    float ss_local = 0.0f;

    int w_which = tid_blk >> 7;
    int w_local = tid_blk & 127;
    int w_row = w_local >> 1;
    int w_half = w_local & 1;

    for (int k = 0; k < D; k += 64) {
        int t_l = t_base + r_load;
        const __nv_bfloat16* src = is_msg ? message : dest;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            int col_off = (c4 * 2 + q) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t_l < T && k + col_off < D) {
                v = *reinterpret_cast<const uint4*>(src + (int64_t)t_l * D + k + col_off);
            }
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(vp[p]);
                ss_local = fmaf(f.x, f.x, fmaf(f.y, f.y, ss_local));
            }
            if (is_msg) *reinterpret_cast<uint4*>(&sm_m[r_load][col_off]) = v;
            else        *reinterpret_cast<uint4*>(&sm_d[r_load][col_off]) = v;
        }

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col_off = (w_half * 4 + q) * 8;
            if (k + col_off < D) {
                const __nv_bfloat16* wsrc = W_down + (int64_t)w_row * (2 * D) + (w_which ? D : 0) + k + col_off;
                if (w_which == 0) cp_async_cg_16(&sm_w0[w_row][col_off], wsrc);
                else              cp_async_cg_16(&sm_w1[w_row][col_off], wsrc);
            } else {
                if (w_which == 0) *reinterpret_cast<uint4*>(&sm_w0[w_row][col_off]) = make_uint4(0, 0, 0, 0);
                else              *reinterpret_cast<uint4*>(&sm_w1[w_row][col_off]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            int ar = mw * 16 + ((mat & 1) << 3) + sub_r;
            int ac = ks + ((mat >= 2) ? 8 : 0);
            uint32_t ad[4], am[4];
            ldmatrix_x4(ad[0], ad[1], ad[2], ad[3], &sm_d[ar][ac]);
            ldmatrix_x4(am[0], am[1], am[2], am[3], &sm_m[ar][ac]);

            int br = nw * 16 + ((mat >> 1) << 3) + sub_r;
            int bc = ks + ((mat & 1) << 3);
            uint32_t bw0[4], bw1[4];
            ldmatrix_x4(bw0[0], bw0[1], bw0[2], bw0[3], &sm_w0[br][bc]);
            ldmatrix_x4(bw1[0], bw1[1], bw1[2], bw1[3], &sm_w1[br][bc]);

            mma_m16n8k16_bf16(acc_d[0], ad, &bw0[0], acc_d[0]);
            mma_m16n8k16_bf16(acc_d[1], ad, &bw0[2], acc_d[1]);
            mma_m16n8k16_bf16(acc_m[0], am, &bw1[0], acc_m[0]);
            mma_m16n8k16_bf16(acc_m[1], am, &bw1[2], acc_m[1]);
        }
        __syncthreads();
    }

    ss_local += __shfl_xor_sync(0xffffffff, ss_local, 1);
    ss_local += __shfl_xor_sync(0xffffffff, ss_local, 2);
    if (c4 == 0) {
        float inv_r = rsqrtf(ss_local / (float)D + eps);
        if (is_msg) sm_rm[r_load] = inv_r;
        else        sm_rd[r_load] = inv_r;
    }
    __syncthreads();

    int mr0 = mw * 16 + group_id;
    int mr1 = mr0 + 8;
    float rd0 = sm_rd[mr0], rm0 = sm_rm[mr0];
    float rd1 = sm_rd[mr1], rm1 = sm_rm[mr1];
    int t0 = t_base + mr0;
    int t1 = t_base + mr1;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int col = nw * 16 + j * 8 + tid * 2;
        if (t0 < T) {
            float v0 = acc_d[j][0] * rd0 + acc_m[j][0] * rm0;
            float v1 = acc_d[j][1] * rd0 + acc_m[j][1] * rm0;
            *reinterpret_cast<__nv_bfloat162*>(ctrl_h + (int64_t)t0 * 64 + col) = __floats2bfloat162_rn(v0, v1);
        }
        if (t1 < T) {
            float v2 = acc_d[j][2] * rd1 + acc_m[j][2] * rm1;
            float v3 = acc_d[j][3] * rd1 + acc_m[j][3] * rm1;
            *reinterpret_cast<__nv_bfloat162*>(ctrl_h + (int64_t)t1 * 64 + col) = __floats2bfloat162_rn(v2, v3);
        }
    }
}

struct CtrlDownQkvPtrs {
    const __nv_bfloat16* dest[3];
    const __nv_bfloat16* msg[3];
    const __nv_bfloat16* w[3];
    __nv_bfloat16* out[3];
};

template <bool MULTI3 = false>
__global__ void __launch_bounds__(128, 4) ctrl_pair_rms_down_tc_bf16_small_t_kernel(
    const __nv_bfloat16* __restrict__ dest,
    const __nv_bfloat16* __restrict__ message,
    const __nv_bfloat16* __restrict__ W_down,
    __nv_bfloat16* __restrict__ ctrl_h,
    int T, int D, float eps,
    CtrlDownQkvPtrs ptrs = {})
{
    if constexpr (MULTI3) {
        int s = blockIdx.z;
        dest = ptrs.dest[s];
        message = ptrs.msg[s];
        W_down = ptrs.w[s];
        ctrl_h = ptrs.out[s];
    }
    int t_base = blockIdx.x * 16;
    int n_base = blockIdx.y * 16;
    int tid_blk = threadIdx.x;
    int wid = tid_blk >> 5;
    int lane = tid_blk & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int mat = lane >> 3;
    int sub_r = lane & 7;

    __shared__ __nv_bfloat16 sm_d[16][72];
    __shared__ __nv_bfloat16 sm_m[16][72];
    __shared__ __nv_bfloat16 sm_w0[2][16][72];
    __shared__ __nv_bfloat16 sm_w1[2][16][72];
    __shared__ float sm_rd[16];
    __shared__ float sm_rm[16];
    __shared__ float sm_red_d[4][16][16];
    __shared__ float sm_red_m[4][16][16];

    float acc_d[2][4] = {};
    float acc_m[2][4] = {};

    int is_msg = tid_blk >> 6;
    int local64 = tid_blk & 63;
    int r_load = local64 >> 2;
    int c4 = local64 & 3;
    float ss_local = 0.0f;

    int w_which = tid_blk >> 6;
    int w_local = tid_blk & 63;
    int w_row = w_local >> 2;
    int w_c4 = w_local & 3;

    auto issue_w = [&](int st, int k_col) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            int col_off = (w_c4 * 2 + q) * 8;
            if (k_col + col_off < D) {
                const __nv_bfloat16* wsrc = W_down + (int64_t)(n_base + w_row) * (2 * D) + (w_which ? D : 0) + k_col + col_off;
                if (w_which == 0) cp_async_cg_16(&sm_w0[st][w_row][col_off], wsrc);
                else              cp_async_cg_16(&sm_w1[st][w_row][col_off], wsrc);
            } else {
                if (w_which == 0) *reinterpret_cast<uint4*>(&sm_w0[st][w_row][col_off]) = make_uint4(0, 0, 0, 0);
                else              *reinterpret_cast<uint4*>(&sm_w1[st][w_row][col_off]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    int num_k = D >> 6;
    if (num_k > 0) issue_w(0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        int k = kt << 6;
        if (kt + 1 < num_k) issue_w(cur_st ^ 1, k + 64);

        int t_l = t_base + r_load;
        const __nv_bfloat16* src = is_msg ? message : dest;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            int col_off = (c4 * 2 + q) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t_l < T && k + col_off < D) {
                v = *reinterpret_cast<const uint4*>(src + (int64_t)t_l * D + k + col_off);
            }
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(vp[p]);
                ss_local = fmaf(f.x, f.x, fmaf(f.y, f.y, ss_local));
            }
            if (is_msg) *reinterpret_cast<uint4*>(&sm_m[r_load][col_off]) = v;
            else        *reinterpret_cast<uint4*>(&sm_d[r_load][col_off]) = v;
        }

        if (kt + 1 < num_k) cp_async_wait<1>();
        else                cp_async_wait<0>();
        __syncthreads();

        int ks = wid * 16;
        int ar = ((mat & 1) << 3) + sub_r;
        int ac = ks + ((mat >= 2) ? 8 : 0);
        uint32_t ad[4], am[4];
        ldmatrix_x4(ad[0], ad[1], ad[2], ad[3], &sm_d[ar][ac]);
        ldmatrix_x4(am[0], am[1], am[2], am[3], &sm_m[ar][ac]);

        int br = ((mat >> 1) << 3) + sub_r;
        int bc = ks + ((mat & 1) << 3);
        uint32_t bw0[4], bw1[4];
        ldmatrix_x4(bw0[0], bw0[1], bw0[2], bw0[3], &sm_w0[cur_st][br][bc]);
        ldmatrix_x4(bw1[0], bw1[1], bw1[2], bw1[3], &sm_w1[cur_st][br][bc]);

        mma_m16n8k16_bf16(acc_d[0], ad, &bw0[0], acc_d[0]);
        mma_m16n8k16_bf16(acc_d[1], ad, &bw0[2], acc_d[1]);
        mma_m16n8k16_bf16(acc_m[0], am, &bw1[0], acc_m[0]);
        mma_m16n8k16_bf16(acc_m[1], am, &bw1[2], acc_m[1]);
        __syncthreads();
    }

    ss_local += __shfl_xor_sync(0xffffffff, ss_local, 1);
    ss_local += __shfl_xor_sync(0xffffffff, ss_local, 2);
    if (c4 == 0) {
        float inv_r = rsqrtf(ss_local / (float)D + eps);
        if (is_msg) sm_rm[r_load] = inv_r;
        else        sm_rd[r_load] = inv_r;
    }

    int mr0 = group_id;
    int mr1 = group_id + 8;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int col = j * 8 + tid * 2;
        sm_red_d[wid][mr0][col + 0] = acc_d[j][0];
        sm_red_d[wid][mr0][col + 1] = acc_d[j][1];
        sm_red_d[wid][mr1][col + 0] = acc_d[j][2];
        sm_red_d[wid][mr1][col + 1] = acc_d[j][3];
        sm_red_m[wid][mr0][col + 0] = acc_m[j][0];
        sm_red_m[wid][mr0][col + 1] = acc_m[j][1];
        sm_red_m[wid][mr1][col + 0] = acc_m[j][2];
        sm_red_m[wid][mr1][col + 1] = acc_m[j][3];
    }
    __syncthreads();

    int out_r = tid_blk >> 3;
    int out_c = (tid_blk & 7) * 2;
    int t_out = t_base + out_r;
    if (out_r < 16 && t_out < T) {
        float rd = sm_rd[out_r];
        float rm = sm_rm[out_r];
        float d0 = sm_red_d[0][out_r][out_c + 0] + sm_red_d[1][out_r][out_c + 0]
                 + sm_red_d[2][out_r][out_c + 0] + sm_red_d[3][out_r][out_c + 0];
        float d1 = sm_red_d[0][out_r][out_c + 1] + sm_red_d[1][out_r][out_c + 1]
                 + sm_red_d[2][out_r][out_c + 1] + sm_red_d[3][out_r][out_c + 1];
        float m0 = sm_red_m[0][out_r][out_c + 0] + sm_red_m[1][out_r][out_c + 0]
                 + sm_red_m[2][out_r][out_c + 0] + sm_red_m[3][out_r][out_c + 0];
        float m1 = sm_red_m[0][out_r][out_c + 1] + sm_red_m[1][out_r][out_c + 1]
                 + sm_red_m[2][out_r][out_c + 1] + sm_red_m[3][out_r][out_c + 1];
        *reinterpret_cast<__nv_bfloat162*>(ctrl_h + (int64_t)t_out * 64 + n_base + out_c) =
            __floats2bfloat162_rn(d0 * rd + m0 * rm, d1 * rd + m1 * rm);
    }
}

void launch_ctrl_pair_rms_down_tc_bf16(
    const __nv_bfloat16* dest, const __nv_bfloat16* message,
    const __nv_bfloat16* W_down, __nv_bfloat16* ctrl_h,
    int T, int D, int rank, float eps, cudaStream_t stream)
{
    if (T <= 256 && rank == 64 && (D & 63) == 0) {
        ctrl_pair_rms_down_tc_bf16_small_t_kernel<false><<<dim3((T + 15) / 16, 4), 128, 0, stream>>>(
            dest, message, W_down, ctrl_h, T, D, eps);
        return;
    }
    ctrl_pair_rms_down_tc_bf16_kernel<<<(T + 31) / 32, 256, 0, stream>>>(
        dest, message, W_down, ctrl_h, T, D, eps);
}

void launch_ctrl_pair_rms_down_qkv_tc_bf16(
    const __nv_bfloat16* dest0, const __nv_bfloat16* dest1, const __nv_bfloat16* dest2,
    const __nv_bfloat16* msg0, const __nv_bfloat16* msg1, const __nv_bfloat16* msg2,
    const __nv_bfloat16* w0, const __nv_bfloat16* w1, const __nv_bfloat16* w2,
    __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2,
    int T, int D, int rank, float eps, cudaStream_t stream)
{
    if (T <= 256 && rank == 64 && (D & 63) == 0) {
        CtrlDownQkvPtrs ptrs{{dest0, dest1, dest2}, {msg0, msg1, msg2}, {w0, w1, w2}, {out0, out1, out2}};
        ctrl_pair_rms_down_tc_bf16_small_t_kernel<true><<<dim3((T + 15) / 16, 4, 3), 128, 0, stream>>>(
            nullptr, nullptr, nullptr, nullptr, T, D, eps, ptrs);
        return;
    }
    launch_ctrl_pair_rms_down_tc_bf16(dest0, msg0, w0, out0, T, D, rank, eps, stream);
    launch_ctrl_pair_rms_down_tc_bf16(dest1, msg1, w1, out1, T, D, rank, eps, stream);
    launch_ctrl_pair_rms_down_tc_bf16(dest2, msg2, w2, out2, T, D, rank, eps, stream);
}

__global__ void ctrl_up_blend_rmsnorm_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ ctrl_h,
    const __nv_bfloat16* __restrict__ gain_w,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ dest,
    const __nv_bfloat16* __restrict__ message,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale_swiz,
    int T, int D, float eps)
{
    extern __shared__ __nv_bfloat16 sm_blend[];
    int t_base = blockIdx.x * 16;
    int tid_blk = threadIdx.x;
    int wid = tid_blk >> 5;
    int lane = tid_blk & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    __shared__ __nv_bfloat16 sm_h[16][64];
    __shared__ float sm_row_ss[16];

    if (tid_blk < 128) {
        int r = tid_blk >> 3;
        int c8 = tid_blk & 7;
        int t = t_base + r;
        if (t < T) {
            reinterpret_cast<uint4*>(sm_h[r])[c8] = reinterpret_cast<const uint4*>(ctrl_h + (int64_t)t * 64)[c8];
        } else {
            reinterpret_cast<uint4*>(sm_h[r])[c8] = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid_blk < 16) sm_row_ss[tid_blk] = 0.0f;
    __syncthreads();

    uint32_t ah[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int kc = k * 16 + tid * 2;
        ah[k][0] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id][kc]);
        ah[k][1] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id + 8][kc]);
        ah[k][2] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id][kc + 8]);
        ah[k][3] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id + 8][kc + 8]);
    }

    int total_tiles = D >> 3;
    int total_groups = (total_tiles + 3) >> 2;
    float ss0 = 0.0f, ss1 = 0.0f;
    int t0 = t_base + group_id;
    int t1 = t0 + 8;

    for (int cg = wid; cg < total_groups; cg += 16) {
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int ct = cg * 4 + sub;
            if (ct >= total_tiles) break;
            int col_base = ct * 8;
            int w_row = col_base + group_id;
            float gv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float fv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int kc = k * 16 + tid * 2;
                uint32_t bg[2], bf[2];
                bg[0] = *reinterpret_cast<const uint32_t*>(gain_w + (int64_t)w_row * 64 + kc);
                bg[1] = *reinterpret_cast<const uint32_t*>(gain_w + (int64_t)w_row * 64 + kc + 8);
                bf[0] = *reinterpret_cast<const uint32_t*>(forget_w + (int64_t)w_row * 64 + kc);
                bf[1] = *reinterpret_cast<const uint32_t*>(forget_w + (int64_t)w_row * 64 + kc + 8);
                mma_m16n8k16_bf16(gv, ah[k], bg, gv);
                mma_m16n8k16_bf16(fv, ah[k], bf, fv);
            }
            int c0 = col_base + tid * 2;
            if (t0 < T) {
                float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dest + (int64_t)t0 * D + c0));
                float2 m0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(message + (int64_t)t0 * D + c0));
                float v0 = (1.0f - fast_tanhf(fv[0])) * d0.x + fast_tanhf(gv[0]) * m0.x;
                float v1 = (1.0f - fast_tanhf(fv[1])) * d0.y + fast_tanhf(gv[1]) * m0.y;
                *reinterpret_cast<__nv_bfloat162*>(sm_blend + (int64_t)group_id * D + c0) = __floats2bfloat162_rn(v0, v1);
                ss0 = fmaf(v0, v0, fmaf(v1, v1, ss0));
            }
            if (t1 < T) {
                float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dest + (int64_t)t1 * D + c0));
                float2 m1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(message + (int64_t)t1 * D + c0));
                float v2 = (1.0f - fast_tanhf(fv[2])) * d1.x + fast_tanhf(gv[2]) * m1.x;
                float v3 = (1.0f - fast_tanhf(fv[3])) * d1.y + fast_tanhf(gv[3]) * m1.y;
                *reinterpret_cast<__nv_bfloat162*>(sm_blend + (int64_t)(group_id + 8) * D + c0) = __floats2bfloat162_rn(v2, v3);
                ss1 = fmaf(v2, v2, fmaf(v3, v3, ss1));
            }
        }
    }

    ss0 += __shfl_xor_sync(0xffffffff, ss0, 1);
    ss0 += __shfl_xor_sync(0xffffffff, ss0, 2);
    ss1 += __shfl_xor_sync(0xffffffff, ss1, 1);
    ss1 += __shfl_xor_sync(0xffffffff, ss1, 2);
    if (tid == 0) {
        atomicAdd(&sm_row_ss[group_id], ss0);
        atomicAdd(&sm_row_ss[group_id + 8], ss1);
    }
    __syncthreads();

    if (tid_blk < 16) sm_row_ss[tid_blk] = rsqrtf(sm_row_ss[tid_blk] / (float)D + eps);
    __syncthreads();

    int d8 = D >> 3;
    int K_s = D >> 5;
    int M_pad = ((T + 15) / 16) * 16;
    int rows_loop = out_fp8 ? min(16, M_pad - t_base) : min(16, T - t_base);
    int total_d8 = rows_loop * d8;
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    for (int idx = tid_blk; idx < total_d8; idx += 512) {
        int r = idx / d8;
        int i = idx - r * d8;
        int row = t_base + r;
        if (row < T) {
            float rstd = sm_row_ss[r];
            uint4 xv = reinterpret_cast<const uint4*>(sm_blend + (int64_t)r * D)[i];
            uint4 nv = nw4[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* np = reinterpret_cast<const __nv_bfloat162*>(&nv);
            float y[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xp[p]);
                float2 wf = __bfloat1622float2(np[p]);
                y[2 * p + 0] = xf.x * rstd * wf.x;
                y[2 * p + 1] = xf.y * rstd * wf.y;
            }
            if (out) {
                uint4 ov;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    op[p] = __floats2bfloat162_rn(y[2 * p + 0], y[2 * p + 1]);
                }
                reinterpret_cast<uint4*>(out + (int64_t)row * D)[i] = ov;
            }
            if (out_fp8) {
                float bmax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                                   fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));
                uint8_t s_u8 = 127u;
                float inv_s = 0.0f;
                mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
                int grp = i >> 2;
                int sub = i & 3;
                if (sub == 0) out_scale_swiz[nvfp4_swizzle_idx(row, grp, K_s)] = s_u8;
                uint32_t w0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[0] * inv_s, y[1] * inv_s), __NV_SATFINITE, __NV_E4M3)
                            | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[2] * inv_s, y[3] * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t w1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[4] * inv_s, y[5] * inv_s), __NV_SATFINITE, __NV_E4M3)
                            | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[6] * inv_s, y[7] * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
                reinterpret_cast<uint2*>(out_fp8 + (int64_t)row * D + grp * 32)[sub] = make_uint2(w0, w1);
            }
        } else if (out_fp8) {
            int grp = i >> 2;
            int sub = i & 3;
            reinterpret_cast<uint2*>(out_fp8 + (int64_t)row * D + grp * 32)[sub] = make_uint2(0, 0);
            if (sub == 0) out_scale_swiz[nvfp4_swizzle_idx(row, grp, K_s)] = 127u;
        }
    }
}

__global__ void __launch_bounds__(128, 4) ctrl_up_blend_tiled_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ ctrl_h,
    const __nv_bfloat16* __restrict__ gain_w,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ dest,
    const __nv_bfloat16* __restrict__ message,
    __nv_bfloat16* __restrict__ out,
    int T, int D)
{
    int col_base = blockIdx.x * 64;
    int t_base = blockIdx.y * 16;
    int tid_blk = threadIdx.x;
    int wid = tid_blk >> 5;
    int lane = tid_blk & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sm_h[16][64];
    __shared__ __align__(16) __nv_bfloat16 sm_g[64][64];
    __shared__ __align__(16) __nv_bfloat16 sm_f[64][64];

    {
        int r = tid_blk >> 3;
        int c8 = tid_blk & 7;
        int t = t_base + r;
        if (t < T) {
            reinterpret_cast<uint4*>(sm_h[r])[c8] = reinterpret_cast<const uint4*>(ctrl_h + (int64_t)t * 64)[c8];
        } else {
            reinterpret_cast<uint4*>(sm_h[r])[c8] = make_uint4(0, 0, 0, 0);
        }
    }
    #pragma unroll
    for (int idx = tid_blk; idx < 512; idx += 128) {
        int r = idx >> 3;
        int c8 = idx & 7;
        int gr = col_base + r;
        reinterpret_cast<uint4*>(sm_g[r])[c8] = reinterpret_cast<const uint4*>(gain_w + (int64_t)gr * 64)[c8];
        reinterpret_cast<uint4*>(sm_f[r])[c8] = reinterpret_cast<const uint4*>(forget_w + (int64_t)gr * 64)[c8];
    }
    __syncthreads();

    uint32_t ah[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int kc = k * 16 + tid * 2;
        ah[k][0] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id][kc]);
        ah[k][1] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id + 8][kc]);
        ah[k][2] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id][kc + 8]);
        ah[k][3] = *reinterpret_cast<const uint32_t*>(&sm_h[group_id + 8][kc + 8]);
    }

    int t0 = t_base + group_id;
    int t1 = t0 + 8;

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int w_row = wid * 16 + sub * 8 + group_id;
        float gv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float fv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int kc = k * 16 + tid * 2;
            uint32_t bg[2], bf[2];
            bg[0] = *reinterpret_cast<const uint32_t*>(&sm_g[w_row][kc]);
            bg[1] = *reinterpret_cast<const uint32_t*>(&sm_g[w_row][kc + 8]);
            bf[0] = *reinterpret_cast<const uint32_t*>(&sm_f[w_row][kc]);
            bf[1] = *reinterpret_cast<const uint32_t*>(&sm_f[w_row][kc + 8]);
            mma_m16n8k16_bf16(gv, ah[k], bg, gv);
            mma_m16n8k16_bf16(fv, ah[k], bf, fv);
        }
        int c0 = col_base + wid * 16 + sub * 8 + tid * 2;
        if (t0 < T) {
            float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dest + (int64_t)t0 * D + c0));
            float2 m0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(message + (int64_t)t0 * D + c0));
            float v0 = (1.0f - fast_tanhf(fv[0])) * d0.x + fast_tanhf(gv[0]) * m0.x;
            float v1 = (1.0f - fast_tanhf(fv[1])) * d0.y + fast_tanhf(gv[1]) * m0.y;
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)t0 * D + c0) = __floats2bfloat162_rn(v0, v1);
        }
        if (t1 < T) {
            float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dest + (int64_t)t1 * D + c0));
            float2 m1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(message + (int64_t)t1 * D + c0));
            float v2 = (1.0f - fast_tanhf(fv[2])) * d1.x + fast_tanhf(gv[2]) * m1.x;
            float v3 = (1.0f - fast_tanhf(fv[3])) * d1.y + fast_tanhf(gv[3]) * m1.y;
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)t1 * D + c0) = __floats2bfloat162_rn(v2, v3);
        }
    }
}

__global__ void rmsnorm_vec_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int T, int D, float eps,
    uint8_t* __restrict__ out_fp8 = nullptr,
    uint8_t* __restrict__ out_scale_swiz = nullptr)
{
    int t = blockIdx.x;
    int d8 = D >> 3;
    int K_s = D >> 5;
    if (t >= T) {
        if (out_fp8) {
            for (int i = threadIdx.x; i < d8; i += blockDim.x) {
                int grp = i >> 2;
                int sub = i & 3;
                reinterpret_cast<uint2*>(out_fp8 + (int64_t)t * D + grp * 32)[sub] = make_uint2(0, 0);
                if (sub == 0) out_scale_swiz[nvfp4_swizzle_idx(t, grp, K_s)] = 127u;
            }
        }
        return;
    }
    uint4* xr = reinterpret_cast<uint4*>(x + (int64_t)t * D);
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < d8; i += blockDim.x) {
        uint4 v = xr[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sum_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sum_sq));
        }
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    for (int i = threadIdx.x; i < d8; i += blockDim.x) {
        uint4 xv = xr[i];
        uint4 wv = wr[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float y[8];
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            y[2 * j + 0] = xf.x * rstd * wf.x;
            y[2 * j + 1] = xf.y * rstd * wf.y;
            op[j] = __floats2bfloat162_rn(y[2 * j + 0], y[2 * j + 1]);
        }
        xr[i] = ov;
        if (out_fp8) {
            float bmax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                               fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));
            uint8_t s_u8 = 127u;
            float inv_s = 0.0f;
            mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
            int grp = i >> 2;
            int sub = i & 3;
            if (sub == 0) out_scale_swiz[nvfp4_swizzle_idx(t, grp, K_s)] = s_u8;
            uint32_t w0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[0] * inv_s, y[1] * inv_s), __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[2] * inv_s, y[3] * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
            uint32_t w1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[4] * inv_s, y[5] * inv_s), __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[6] * inv_s, y[7] * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
            reinterpret_cast<uint2*>(out_fp8 + (int64_t)t * D + grp * 32)[sub] = make_uint2(w0, w1);
        }
    }
}

void launch_ctrl_up_blend_rmsnorm_tc_bf16(
    const __nv_bfloat16* ctrl_h, const __nv_bfloat16* gain_w, const __nv_bfloat16* forget_w,
    const __nv_bfloat16* dest, const __nv_bfloat16* message, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out, int T, int D, int rank, float eps, cudaStream_t stream,
    uint8_t* out_fp8, uint8_t* out_scale_swiz)
{
    if (T <= 256 && rank == 64 && (D & 63) == 0 && out != nullptr) {
        ctrl_up_blend_tiled_tc_bf16_kernel<<<dim3(D / 64, (T + 15) / 16), 128, 0, stream>>>(
            ctrl_h, gain_w, forget_w, dest, message, out, T, D);
        int rows_grid = out_fp8 ? ((T + 15) & ~15) : T;
        rmsnorm_vec_inplace_kernel<<<rows_grid, 256, 0, stream>>>(out, norm_w, T, D, eps, out_fp8, out_scale_swiz);
        return;
    }
    size_t smem_bytes = (size_t)16 * D * sizeof(__nv_bfloat16);
    static size_t smem_configured = 0;
    if (smem_bytes > smem_configured) {
        cudaFuncSetAttribute(ctrl_up_blend_rmsnorm_tc_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        smem_configured = smem_bytes;
    }
    ctrl_up_blend_rmsnorm_tc_bf16_kernel<<<(T + 15) / 16, 512, smem_bytes, stream>>>(
        ctrl_h, gain_w, forget_w, dest, message, norm_w, out, out_fp8, out_scale_swiz, T, D, eps);
}

// ============================================================================
// 4. Short Convolutions (static k=4 and dynamic k=4)
// ============================================================================

__global__ void sconv_static_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ snap,
    const __nv_bfloat16* __restrict__ add_a,
    const __nv_bfloat16* __restrict__ add_b,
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
        __nv_bfloat16 out_v = __float2bfloat16(y);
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
            __nv_bfloat16* sp = snap + (int64_t)t * 3 * C;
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
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ add_a,
    const __nv_bfloat16* __restrict__ add_b,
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
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ state,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __nv_bfloat16 s0 = state[0 * C + c];
    __nv_bfloat16 s1 = state[1 * C + c];
    __nv_bfloat16 s2 = state[2 * C + c];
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
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* state,
    __nv_bfloat16* out, int T, int C, cudaStream_t stream, __nv_bfloat16* snap,
    const __nv_bfloat16* add_a, const __nv_bfloat16* add_b)
{
    if (T >= 16 && !snap) {
        dim3 block(32, 8);
        dim3 grid((C + 31) / 32, (T + 7) / 8);
        sconv_static_prefill_kernel<<<grid, block, 0, stream>>>(x, weight, state, out, add_a, add_b, T, C);
        sconv_update_state_kernel<<<(C + 255) / 256, 256, 0, stream>>>(x, state, T, C);
        return;
    }
    int threads = 256;
    sconv_static_kernel<<<(C + threads - 1) / threads, threads, 0, stream>>>(x, weight, state, out, snap, add_a, add_b, T, C);
}

__global__ void sconv_static_kv_kernel(
    const __nv_bfloat16* __restrict__ xk, const __nv_bfloat16* __restrict__ wk,
    __nv_bfloat16* __restrict__ sk, __nv_bfloat16* __restrict__ ok, __nv_bfloat16* __restrict__ snap_k,
    const __nv_bfloat16* __restrict__ xv, const __nv_bfloat16* __restrict__ wv,
    __nv_bfloat16* __restrict__ sv, __nv_bfloat16* __restrict__ ov, __nv_bfloat16* __restrict__ snap_v,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    bool is_v = (blockIdx.y != 0);
    const __nv_bfloat16* x = is_v ? xv : xk;
    const __nv_bfloat16* weight = is_v ? wv : wk;
    __nv_bfloat16* state = is_v ? sv : sk;
    __nv_bfloat16* out = is_v ? ov : ok;
    __nv_bfloat16* snap = is_v ? snap_v : snap_k;

    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;

    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);

    for (int t = 0; t < T; ++t) {
        float xt = __bfloat162float(x[(int64_t)t * C + c]);
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
        out[(int64_t)t * C + c] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __nv_bfloat16* sp = snap + (int64_t)t * 3 * C;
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
    const __nv_bfloat16* xk, const __nv_bfloat16* wk, __nv_bfloat16* sk, __nv_bfloat16* ok,
    const __nv_bfloat16* xv, const __nv_bfloat16* wv, __nv_bfloat16* sv, __nv_bfloat16* ov,
    int T, int C, cudaStream_t stream,
    __nv_bfloat16* snap_k, __nv_bfloat16* snap_v)
{
    if (T >= 16 && !snap_k && !snap_v) {
        launch_sconv_static(xk, wk, sk, ok, T, C, stream, nullptr);
        launch_sconv_static(xv, wv, sv, ov, T, C, stream, nullptr);
        return;
    }
    int threads = 256;
    sconv_static_kv_kernel<<<dim3((C + threads - 1) / threads, 2), threads, 0, stream>>>(
        xk, wk, sk, ok, snap_k, xv, wv, sv, ov, snap_v, T, C);
}

__global__ void sconv_dynamic_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w, // [4, C]: static_w[lag * C + c], lag 0 = current
    const __nv_bfloat16* __restrict__ dyn_w,    // [T, num_kv_heads * 4]
    __nv_bfloat16* __restrict__ state,          // [3, C]: state[0]=t-3, state[1]=t-2, state[2]=t-1
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ snap,           // optional [T, 3, C]
    int T, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int h = c / head_dim;

    float sw0 = __bfloat162float(static_w[0 * C + c]); // lag 0
    float sw1 = __bfloat162float(static_w[1 * C + c]); // lag 1
    float sw2 = __bfloat162float(static_w[2 * C + c]); // lag 2
    float sw3 = __bfloat162float(static_w[3 * C + c]); // lag 3
    const float inv_3 = 1.0f / 3.0f;

    float s0 = __bfloat162float(state[0 * C + c]); // lag 3
    float s1 = __bfloat162float(state[1 * C + c]); // lag 2
    float s2 = __bfloat162float(state[2 * C + c]); // lag 1

    int dyn_stride = num_kv_heads * 4;
    for (int t = 0; t < T; ++t) {
        float xt = __bfloat162float(x[(int64_t)t * C + c]);
        const __nv_bfloat16* dw = dyn_w + (int64_t)t * dyn_stride + h * 4;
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
            __nv_bfloat16* sp = snap + (int64_t)t * 3 * C;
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
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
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
    const __nv_bfloat16* dw = dyn_w + (int64_t)t * (num_kv_heads * 4) + h * 4;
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
    const __nv_bfloat16* x, const __nv_bfloat16* static_w, const __nv_bfloat16* dyn_w,
    __nv_bfloat16* state, __nv_bfloat16* out,
    int T, int num_kv_heads, int head_dim, cudaStream_t stream, __nv_bfloat16* snap)
{
    int C = num_kv_heads * head_dim;
    if (T >= 16 && !snap) {
        dim3 block(32, 8);
        dim3 grid((C + 31) / 32, (T + 7) / 8);
        sconv_dynamic_prefill_kernel<<<grid, block, 0, stream>>>(x, static_w, dyn_w, state, out, T, num_kv_heads, head_dim);
        sconv_update_state_kernel<<<(C + 255) / 256, 256, 0, stream>>>(x, state, T, C);
        return;
    }
    int threads = 256;
    sconv_dynamic_kernel<<<(C + threads - 1) / threads, threads, 0, stream>>>(
        x, static_w, dyn_w, state, out, snap, T, num_kv_heads, head_dim);
}

// ============================================================================
// 5. Attention Prep (Q/K/V/R clip/norm/tau + KV cache write)
// ============================================================================

__global__ void attn_prep_q_r_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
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

    // Q: 128 dims, 128 threads (or 32 threads x 4)
    __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __nv_bfloat16* qs_ptr = q_scale + h * head_dim;
    float qv[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = threadIdx.x + i * 32;
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        qv[i] = v;
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float norm = sqrtf(__shfl_sync(0xffffffff, sum_sq, 0));
    float scale = fminf(1.0f, qk_clip / (norm + 1e-6f)) * tau;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = threadIdx.x + i * 32;
        q_ptr[d] = __float2bfloat16(qv[i] * scale);
    }

    // R: d_rel = 16, first 16 lanes
    __nv_bfloat16* r_ptr = R + ((int64_t)t * n_heads + h) * d_rel;
    const __nv_bfloat16* rs_ptr = r_scale + h * d_rel;
    float rv = 0.0f;
    if (threadIdx.x < d_rel) {
        rv = __bfloat162float(r_ptr[threadIdx.x]) * __bfloat162float(rs_ptr[threadIdx.x]);
    }
    float r_sq = warp_reduce_sum(rv * rv);
    float r_norm = sqrtf(__shfl_sync(0xffffffff, r_sq, 0));
    float r_sc = fminf(1.0f, rel_clip / (r_norm + 1e-6f)) * tau;
    if (threadIdx.x < d_rel) {
        r_ptr[threadIdx.x] = __float2bfloat16(rv * r_sc);
    }
}

__device__ __forceinline__ int64_t paged_kv_pos(const int32_t* __restrict__ block_table, int pos) {
    return block_table ? ((int64_t)block_table[pos >> 6] * 64 + (pos & 63)) : (int64_t)pos;
}

__global__ void attn_prep_kv_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_kv_heads || t >= T) return;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    int64_t slot = is_local ? (int64_t)(pos % cache_cap) : paged_kv_pos(block_table, pos);

    const __nv_bfloat16* kin = K_in + ((int64_t)t * n_kv_heads + h) * head_dim;
    const __nv_bfloat16* vin = V_in + ((int64_t)t * n_kv_heads + h) * head_dim;

    float kv[4], vv[4];
    float k_sq = 0.0f, v_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = threadIdx.x + i * 32;
        kv[i] = __bfloat162float(kin[d]);
        vv[i] = __bfloat162float(vin[d]);
        k_sq += kv[i] * kv[i];
        v_sq += vv[i] * vv[i];
    }
    k_sq = warp_reduce_sum(k_sq);
    v_sq = warp_reduce_sum(v_sq);
    float k_norm = sqrtf(__shfl_sync(0xffffffff, k_sq, 0));
    float k_sc = fminf(1.0f, qk_clip / (k_norm + 1e-6f));
    float v_rstd = rsqrtf(__shfl_sync(0xffffffff, v_sq, 0) / (float)head_dim + eps);

    if (k_cache_fp8) {
        float km = 0.0f, vm = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[i] *= k_sc;
            vv[i] *= v_rstd;
            km = fmaxf(km, fabsf(kv[i]));
            vm = fmaxf(vm, fabsf(vv[i]));
        }
        float k_amax = __shfl_sync(0xffffffff, warp_reduce_max(km), 0);
        float v_amax = __shfl_sync(0xffffffff, warp_reduce_max(vm), 0);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = (int64_t)slot * n_kv_heads + h;
        if (threadIdx.x == 0) { k_scale_fp8[sc_idx] = ks; v_scale_fp8[sc_idx] = vs; }
        uint8_t* kdst = k_cache_fp8 + sc_idx * head_dim;
        uint8_t* vdst = v_cache_fp8 + sc_idx * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = threadIdx.x + i * 32;
            kdst[d] = (uint8_t)__nv_cvt_float_to_fp8(kv[i] * inv_ks, __NV_SATFINITE, __NV_E4M3);
            vdst[d] = (uint8_t)__nv_cvt_float_to_fp8(vv[i] * inv_vs, __NV_SATFINITE, __NV_E4M3);
        }
    } else {
        __nv_bfloat16* kdst = k_cache + ((int64_t)slot * n_kv_heads + h) * head_dim;
        __nv_bfloat16* vdst = v_cache + ((int64_t)slot * n_kv_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = threadIdx.x + i * 32;
            kdst[d] = __float2bfloat16(kv[i] * k_sc);
            vdst[d] = __float2bfloat16(vv[i] * v_rstd);
        }
    }
}

__global__ void attn_prep_fused_kernel(
    __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    const int32_t* __restrict__ block_table, int qrgs_stride)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bid = blockIdx.x * (blockDim.x >> 5) + wid;
    int t = blockIdx.y;
    if (t >= T) return;
    int pos = (d_pos ? *d_pos : start_pos) + t;
    if (bid < n_heads) {
        int h = bid;
        float tau = 1.0f;
        if (!is_local) {
            float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
            tau = 1.0f + log_alpha * logf(ratio);
        }
        int64_t q_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * head_dim;
        int64_t r_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * d_rel;
        __nv_bfloat16* q_ptr = Q + (int64_t)t * q_row_stride + (int64_t)h * head_dim;
        const __nv_bfloat16* qs_ptr = q_scale + h * head_dim;
        int d4 = lane * 4;
        uint2 q_u2 = *reinterpret_cast<const uint2*>(q_ptr + d4);
        uint2 qs_u2 = *reinterpret_cast<const uint2*>(qs_ptr + d4);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q_u2);
        const __nv_bfloat162* qsp = reinterpret_cast<const __nv_bfloat162*>(&qs_u2);
        float2 q0 = __bfloat1622float2(qp[0]);
        float2 q1 = __bfloat1622float2(qp[1]);
        float2 s0 = __bfloat1622float2(qsp[0]);
        float2 s1 = __bfloat1622float2(qsp[1]);
        q0.x *= s0.x; q0.y *= s0.y;
        q1.x *= s1.x; q1.y *= s1.y;
        float sum_sq = q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y;
        sum_sq = warp_reduce_sum(sum_sq);
        float norm = sqrtf(__shfl_sync(0xffffffff, sum_sq, 0));
        float scale = fminf(1.0f, qk_clip / (norm + 1e-6f)) * tau;
        uint2 qo_u2;
        __nv_bfloat162* qop = reinterpret_cast<__nv_bfloat162*>(&qo_u2);
        qop[0] = __floats2bfloat162_rn(q0.x * scale, q0.y * scale);
        qop[1] = __floats2bfloat162_rn(q1.x * scale, q1.y * scale);
        *reinterpret_cast<uint2*>(q_ptr + d4) = qo_u2;

        __nv_bfloat16* r_ptr = R + (int64_t)t * r_row_stride + (int64_t)h * d_rel;
        const __nv_bfloat16* rs_ptr = r_scale + h * d_rel;
        float rv = 0.0f;
        if (lane < d_rel) {
            rv = __bfloat162float(r_ptr[lane]) * __bfloat162float(rs_ptr[lane]);
        }
        float r_sq = warp_reduce_sum(rv * rv);
        float r_norm = sqrtf(__shfl_sync(0xffffffff, r_sq, 0));
        float r_sc = fminf(1.0f, rel_clip / (r_norm + 1e-6f)) * tau;
        if (lane < d_rel) {
            r_ptr[lane] = __float2bfloat16(rv * r_sc);
        }
    } else {
        int h = bid - n_heads;
        if (h >= n_kv_heads) return;
        int64_t slot = is_local ? (int64_t)(pos < cache_cap ? pos : (pos % cache_cap)) : paged_kv_pos(block_table, pos);
        const __nv_bfloat16* kin = K_in + ((int64_t)t * n_kv_heads + h) * head_dim;
        const __nv_bfloat16* vin = V_in + ((int64_t)t * n_kv_heads + h) * head_dim;
        int d4 = lane * 4;
        uint2 k_u2 = *reinterpret_cast<const uint2*>(kin + d4);
        uint2 v_u2 = *reinterpret_cast<const uint2*>(vin + d4);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k_u2);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v_u2);
        float2 k0 = __bfloat1622float2(kp[0]);
        float2 k1 = __bfloat1622float2(kp[1]);
        float2 v0 = __bfloat1622float2(vp[0]);
        float2 v1 = __bfloat1622float2(vp[1]);
        float k_sq = k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y;
        float v_sq = v0.x * v0.x + v0.y * v0.y + v1.x * v1.x + v1.y * v1.y;
        k_sq = warp_reduce_sum(k_sq);
        v_sq = warp_reduce_sum(v_sq);
        float k_norm = sqrtf(__shfl_sync(0xffffffff, k_sq, 0));
        float k_sc = fminf(1.0f, qk_clip / (k_norm + 1e-6f));
        float v_rstd = rsqrtf(__shfl_sync(0xffffffff, v_sq, 0) / (float)head_dim + eps);
        k0.x *= k_sc; k0.y *= k_sc; k1.x *= k_sc; k1.y *= k_sc;
        v0.x *= v_rstd; v0.y *= v_rstd; v1.x *= v_rstd; v1.y *= v_rstd;
        if (k_cache_fp8) {
            float km = fmaxf(fmaxf(fabsf(k0.x), fabsf(k0.y)), fmaxf(fabsf(k1.x), fabsf(k1.y)));
            float vm = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
            float k_amax = __shfl_sync(0xffffffff, warp_reduce_max(km), 0);
            float v_amax = __shfl_sync(0xffffffff, warp_reduce_max(vm), 0);
            float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
            float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
            float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
            int64_t sc_idx = (int64_t)slot * n_kv_heads + h;
            if (lane == 0) { k_scale_fp8[sc_idx] = ks; v_scale_fp8[sc_idx] = vs; }
            uint32_t kq = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(k0.x * inv_ks, k0.y * inv_ks), __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(k1.x * inv_ks, k1.y * inv_ks), __NV_SATFINITE, __NV_E4M3) << 16);
            uint32_t vq = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(v0.x * inv_vs, v0.y * inv_vs), __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(v1.x * inv_vs, v1.y * inv_vs), __NV_SATFINITE, __NV_E4M3) << 16);
            *reinterpret_cast<uint32_t*>(k_cache_fp8 + sc_idx * head_dim + d4) = kq;
            *reinterpret_cast<uint32_t*>(v_cache_fp8 + sc_idx * head_dim + d4) = vq;
        } else {
            uint2 ko_u2, vo_u2;
            __nv_bfloat162* kop = reinterpret_cast<__nv_bfloat162*>(&ko_u2);
            __nv_bfloat162* vop = reinterpret_cast<__nv_bfloat162*>(&vo_u2);
            kop[0] = __floats2bfloat162_rn(k0.x, k0.y);
            kop[1] = __floats2bfloat162_rn(k1.x, k1.y);
            vop[0] = __floats2bfloat162_rn(v0.x, v0.y);
            vop[1] = __floats2bfloat162_rn(v1.x, v1.y);
            *reinterpret_cast<uint2*>(k_cache + ((int64_t)slot * n_kv_heads + h) * head_dim + d4) = ko_u2;
            *reinterpret_cast<uint2*>(v_cache + ((int64_t)slot * n_kv_heads + h) * head_dim + d4) = vo_u2;
        }
    }
}

__global__ void sconv_static_kv_attn_prep_kernel(
    __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ xk,
    const __nv_bfloat16* __restrict__ wk,
    __nv_bfloat16* __restrict__ sk,
    __nv_bfloat16* __restrict__ snap_k,
    const __nv_bfloat16* __restrict__ xv,
    const __nv_bfloat16* __restrict__ wv,
    __nv_bfloat16* __restrict__ sv,
    __nv_bfloat16* __restrict__ snap_v,
    __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float eps)
{
    int bid = blockIdx.x;
    int q_blocks = n_heads * T;
    if (bid < q_blocks) {
        int t = bid / n_heads;
        int h = bid - t * n_heads;
        __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
        const __nv_bfloat16* qs_ptr = q_scale + h * head_dim;
        float qv[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = threadIdx.x + i * 32;
            float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
            qv[i] = v;
            sum_sq += v * v;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float norm = sqrtf(__shfl_sync(0xffffffff, sum_sq, 0));
        float scale = fminf(1.0f, qk_clip / (norm + 1e-6f));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = threadIdx.x + i * 32;
            q_ptr[d] = __float2bfloat16(qv[i] * scale);
        }
        __nv_bfloat16* r_ptr = R + ((int64_t)t * n_heads + h) * d_rel;
        const __nv_bfloat16* rs_ptr = r_scale + h * d_rel;
        float rv = 0.0f;
        if (threadIdx.x < d_rel) {
            rv = __bfloat162float(r_ptr[threadIdx.x]) * __bfloat162float(rs_ptr[threadIdx.x]);
        }
        float r_sq = warp_reduce_sum(rv * rv);
        float r_norm = sqrtf(__shfl_sync(0xffffffff, r_sq, 0));
        float r_sc = fminf(1.0f, rel_clip / (r_norm + 1e-6f));
        if (threadIdx.x < d_rel) {
            r_ptr[threadIdx.x] = __float2bfloat16(rv * r_sc);
        }
        return;
    }

    int h = bid - q_blocks;
    if (h >= n_kv_heads) return;
    int C = n_kv_heads * head_dim;
    const float inv_sqrt5 = 0.44721359549995793f;
    int base_pos = d_pos ? *d_pos : start_pos;

    float wk0[4], wk1[4], wk2[4], wk3[4];
    float wv0[4], wv1[4], wv2[4], wv3[4];
    float sk0[4], sk1[4], sk2[4];
    float sv0[4], sv1[4], sv2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = h * head_dim + threadIdx.x + i * 32;
        wk0[i] = __bfloat162float(wk[c * 4 + 0]);
        wk1[i] = __bfloat162float(wk[c * 4 + 1]);
        wk2[i] = __bfloat162float(wk[c * 4 + 2]);
        wk3[i] = __bfloat162float(wk[c * 4 + 3]);
        wv0[i] = __bfloat162float(wv[c * 4 + 0]);
        wv1[i] = __bfloat162float(wv[c * 4 + 1]);
        wv2[i] = __bfloat162float(wv[c * 4 + 2]);
        wv3[i] = __bfloat162float(wv[c * 4 + 3]);
        sk0[i] = __bfloat162float(sk[0 * C + c]);
        sk1[i] = __bfloat162float(sk[1 * C + c]);
        sk2[i] = __bfloat162float(sk[2 * C + c]);
        sv0[i] = __bfloat162float(sv[0 * C + c]);
        sv1[i] = __bfloat162float(sv[1 * C + c]);
        sv2[i] = __bfloat162float(sv[2 * C + c]);
    }

    for (int t = 0; t < T; ++t) {
        float kv[4], vv[4];
        float k_sq = 0.0f, v_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = h * head_dim + threadIdx.x + i * 32;
            float xkt = __bfloat162float(xk[(int64_t)t * C + c]);
            float xvt = __bfloat162float(xv[(int64_t)t * C + c]);
            float yk = (wk0[i] * sk0[i] + wk1[i] * sk1[i] + wk2[i] * sk2[i] + wk3[i] * xkt + xkt) * inv_sqrt5;
            float yv = (wv0[i] * sv0[i] + wv1[i] * sv1[i] + wv2[i] * sv2[i] + wv3[i] * xvt + xvt) * inv_sqrt5;
            sk0[i] = sk1[i]; sk1[i] = sk2[i]; sk2[i] = xkt;
            sv0[i] = sv1[i]; sv1[i] = sv2[i]; sv2[i] = xvt;
            if (snap_k) {
                __nv_bfloat16* spk = snap_k + (int64_t)t * 3 * C;
                spk[0 * C + c] = __float2bfloat16(sk0[i]);
                spk[1 * C + c] = __float2bfloat16(sk1[i]);
                spk[2 * C + c] = __float2bfloat16(sk2[i]);
            }
            if (snap_v) {
                __nv_bfloat16* spv = snap_v + (int64_t)t * 3 * C;
                spv[0 * C + c] = __float2bfloat16(sv0[i]);
                spv[1 * C + c] = __float2bfloat16(sv1[i]);
                spv[2 * C + c] = __float2bfloat16(sv2[i]);
            }
            kv[i] = __bfloat162float(__float2bfloat16(yk));
            vv[i] = __bfloat162float(__float2bfloat16(yv));
            k_sq += kv[i] * kv[i];
            v_sq += vv[i] * vv[i];
        }
        k_sq = warp_reduce_sum(k_sq);
        v_sq = warp_reduce_sum(v_sq);
        float k_norm = sqrtf(__shfl_sync(0xffffffff, k_sq, 0));
        float k_sc = fminf(1.0f, qk_clip / (k_norm + 1e-6f));
        float v_rstd = rsqrtf(__shfl_sync(0xffffffff, v_sq, 0) / (float)head_dim + eps);
        int64_t slot = (int64_t)((base_pos + t) % cache_cap);
        if (k_cache_fp8) {
            float km = 0.0f, vm = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] *= k_sc;
                vv[i] *= v_rstd;
                km = fmaxf(km, fabsf(kv[i]));
                vm = fmaxf(vm, fabsf(vv[i]));
            }
            float k_amax = __shfl_sync(0xffffffff, warp_reduce_max(km), 0);
            float v_amax = __shfl_sync(0xffffffff, warp_reduce_max(vm), 0);
            float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
            float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
            float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
            int64_t sc_idx = (int64_t)slot * n_kv_heads + h;
            if (threadIdx.x == 0) { k_scale_fp8[sc_idx] = ks; v_scale_fp8[sc_idx] = vs; }
            uint8_t* kdst = k_cache_fp8 + sc_idx * head_dim;
            uint8_t* vdst = v_cache_fp8 + sc_idx * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = threadIdx.x + i * 32;
                kdst[d] = (uint8_t)__nv_cvt_float_to_fp8(kv[i] * inv_ks, __NV_SATFINITE, __NV_E4M3);
                vdst[d] = (uint8_t)__nv_cvt_float_to_fp8(vv[i] * inv_vs, __NV_SATFINITE, __NV_E4M3);
            }
        } else {
            __nv_bfloat16* kdst = k_cache + ((int64_t)slot * n_kv_heads + h) * head_dim;
            __nv_bfloat16* vdst = v_cache + ((int64_t)slot * n_kv_heads + h) * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = threadIdx.x + i * 32;
                kdst[d] = __float2bfloat16(kv[i] * k_sc);
                vdst[d] = __float2bfloat16(vv[i] * v_rstd);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = h * head_dim + threadIdx.x + i * 32;
        sk[0 * C + c] = __float2bfloat16(sk0[i]);
        sk[1 * C + c] = __float2bfloat16(sk1[i]);
        sk[2 * C + c] = __float2bfloat16(sk2[i]);
        sv[0 * C + c] = __float2bfloat16(sv0[i]);
        sv[1 * C + c] = __float2bfloat16(sv1[i]);
        sv[2 * C + c] = __float2bfloat16(sv2[i]);
    }
}

void launch_sconv_static_kv_attn_prep(
    __nv_bfloat16* Q,
    const __nv_bfloat16* xk, const __nv_bfloat16* wk, __nv_bfloat16* sk,
    const __nv_bfloat16* xv, const __nv_bfloat16* wv, __nv_bfloat16* sv,
    __nv_bfloat16* R, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_k, __nv_bfloat16* snap_v,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8, float* k_scale_fp8, float* v_scale_fp8)
{
    sconv_static_kv_attn_prep_kernel<<<n_heads * T + n_kv_heads, 32, 0, stream>>>(
        Q, xk, wk, sk, snap_k, xv, wv, sv, snap_v, R, q_scale, r_scale,
        k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
        start_pos, d_pos, T, cache_cap, n_heads, n_kv_heads, head_dim, d_rel,
        qk_clip, rel_clip, eps);
}

__global__ void sconv_dynamic_kv_attn_prep_t1_kernel(
    __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ k_sconv_proj,
    const __nv_bfloat16* __restrict__ xk,
    const __nv_bfloat16* __restrict__ wk_static,
    __nv_bfloat16* __restrict__ sk,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ v_sconv_proj,
    const __nv_bfloat16* __restrict__ xv,
    const __nv_bfloat16* __restrict__ wv_static,
    __nv_bfloat16* __restrict__ sv,
    __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    const int32_t* __restrict__ block_table,
    int start_pos, const int32_t* __restrict__ d_pos, int D,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps)
{
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int pos = d_pos ? *d_pos : start_pos;

    if (bid < n_heads) {
        if (tid >= 32) return;
        int h = bid;
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        float tau = 1.0f + log_alpha * logf(ratio);
        __nv_bfloat16* q_ptr = Q + (int64_t)h * head_dim;
        const __nv_bfloat16* qs_ptr = q_scale + (int64_t)h * head_dim;
        int d4 = tid * 4;
        uint2 q_u2 = *reinterpret_cast<const uint2*>(q_ptr + d4);
        uint2 qs_u2 = *reinterpret_cast<const uint2*>(qs_ptr + d4);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q_u2);
        const __nv_bfloat162* qsp = reinterpret_cast<const __nv_bfloat162*>(&qs_u2);
        float2 q0 = __bfloat1622float2(qp[0]);
        float2 q1 = __bfloat1622float2(qp[1]);
        float2 s0 = __bfloat1622float2(qsp[0]);
        float2 s1 = __bfloat1622float2(qsp[1]);
        q0.x *= s0.x; q0.y *= s0.y;
        q1.x *= s1.x; q1.y *= s1.y;
        float sum_sq = q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y;
        sum_sq = warp_reduce_sum(sum_sq);
        float norm = sqrtf(__shfl_sync(0xffffffff, sum_sq, 0));
        float scale = fminf(1.0f, qk_clip / (norm + 1e-6f)) * tau;
        uint2 qo_u2;
        __nv_bfloat162* qop = reinterpret_cast<__nv_bfloat162*>(&qo_u2);
        qop[0] = __floats2bfloat162_rn(q0.x * scale, q0.y * scale);
        qop[1] = __floats2bfloat162_rn(q1.x * scale, q1.y * scale);
        *reinterpret_cast<uint2*>(q_ptr + d4) = qo_u2;

        __nv_bfloat16* r_ptr = R + (int64_t)h * d_rel;
        const __nv_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
        float rv = 0.0f;
        if (tid < d_rel) {
            rv = __bfloat162float(r_ptr[tid]) * __bfloat162float(rs_ptr[tid]);
        }
        float r_sq = warp_reduce_sum(rv * rv);
        float r_norm = sqrtf(__shfl_sync(0xffffffff, r_sq, 0));
        float r_sc = fminf(1.0f, rel_clip / (r_norm + 1e-6f)) * tau;
        if (tid < d_rel) {
            r_ptr[tid] = __float2bfloat16(rv * r_sc);
        }
        return;
    }

    int kv_idx = bid - n_heads;
    bool is_v = (kv_idx >= n_kv_heads);
    int h = is_v ? (kv_idx - n_kv_heads) : kv_idx;
    if (h >= n_kv_heads) return;

    const __nv_bfloat16* xin = is_v ? v_in : k_in;
    const __nv_bfloat16* proj = is_v ? v_sconv_proj : k_sconv_proj;
    const __nv_bfloat16* xvec = is_v ? xv : xk;
    const __nv_bfloat16* wstat = is_v ? wv_static : wk_static;
    __nv_bfloat16* st = is_v ? sv : sk;

    int wid = tid >> 5;
    int lane = tid & 31;
    int d8 = D >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xin);
    const uint4* w4 = reinterpret_cast<const uint4*>(proj + (int64_t)(h * 4 + wid) * D);
    float dot = 0.0f;
    for (int i = lane; i < d8; i += 32) {
        uint4 xv4 = __ldg(&x4[i]);
        uint4 wv4 = __ldg(&w4[i]);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv4);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = __bfloat1622float2(xp[p]);
            float2 wf = __bfloat1622float2(wp[p]);
            dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
        }
    }
    dot = warp_reduce_sum(dot);
    __shared__ float s_dw[4];
    __shared__ float s_red[4];
    __shared__ float s_amax[4];
    if (lane == 0) s_dw[wid] = __bfloat162float(__float2bfloat16(dot));
    __syncthreads();

    int C = n_kv_heads * head_dim;
    int c = h * head_dim + tid;
    float sw0 = __bfloat162float(wstat[0 * C + c]);
    float sw1 = __bfloat162float(wstat[1 * C + c]);
    float sw2 = __bfloat162float(wstat[2 * C + c]);
    float sw3 = __bfloat162float(wstat[3 * C + c]);
    float s0 = __bfloat162float(st[0 * C + c]);
    float s1 = __bfloat162float(st[1 * C + c]);
    float s2 = __bfloat162float(st[2 * C + c]);
    float xt = __bfloat162float(xvec[c]);

    float y = ((sw0 + s_dw[0]) * xt + (sw1 + s_dw[1]) * s2 + (sw2 + s_dw[2]) * s1 + (sw3 + s_dw[3]) * s0 + xt) * (1.0f / 3.0f);
    st[0 * C + c] = __float2bfloat16(s1);
    st[1 * C + c] = __float2bfloat16(s2);
    st[2 * C + c] = __float2bfloat16(xt);

    float val = __bfloat162float(__float2bfloat16(y));
    float sq = warp_reduce_sum(val * val);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    float tot_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float sc = is_v ? rsqrtf(tot_sq / (float)head_dim + eps)
                    : fminf(1.0f, qk_clip / (sqrtf(tot_sq) + 1e-6f));
    val *= sc;

    int64_t slot = paged_kv_pos(block_table, pos);
    uint8_t* dst_fp8 = is_v ? v_cache_fp8 : k_cache_fp8;
    if (dst_fp8) {
        float* dst_sc = is_v ? v_scale_fp8 : k_scale_fp8;
        float wm = warp_reduce_max(fabsf(val));
        if (lane == 0) s_amax[wid] = wm;
        __syncthreads();
        float amax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
        float qsc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        int64_t sc_idx = slot * n_kv_heads + h;
        if (tid == 0) dst_sc[sc_idx] = qsc;
        dst_fp8[sc_idx * head_dim + tid] = (uint8_t)__nv_cvt_float_to_fp8(val / qsc, __NV_SATFINITE, __NV_E4M3);
    } else {
        __nv_bfloat16* dst_bf16 = is_v ? v_cache : k_cache;
        dst_bf16[(slot * n_kv_heads + h) * head_dim + tid] = __float2bfloat16(val);
    }
}

void launch_sconv_dynamic_kv_attn_prep_t1(
    __nv_bfloat16* Q,
    const __nv_bfloat16* k_in, const __nv_bfloat16* k_sconv_proj,
    const __nv_bfloat16* xk, const __nv_bfloat16* wk_static, __nv_bfloat16* sk,
    const __nv_bfloat16* v_in, const __nv_bfloat16* v_sconv_proj,
    const __nv_bfloat16* xv, const __nv_bfloat16* wv_static, __nv_bfloat16* sv,
    __nv_bfloat16* R, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int D,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    cudaStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8, float* k_scale_fp8, float* v_scale_fp8,
    const int32_t* block_table)
{
    sconv_dynamic_kv_attn_prep_t1_kernel<<<n_heads + 2 * n_kv_heads, 128, 0, stream>>>(
        Q, k_in, k_sconv_proj, xk, wk_static, sk,
        v_in, v_sconv_proj, xv, wv_static, sv,
        R, q_scale, r_scale, k_cache, v_cache,
        k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8, block_table,
        start_pos, d_pos, D, n_heads, n_kv_heads, head_dim, d_rel,
        qk_clip, rel_clip, log_n_floor, log_alpha, eps);
}

void launch_attn_prep(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, __nv_bfloat16* R,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    cudaStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8, float* k_scale_fp8, float* v_scale_fp8,
    const int32_t* block_table, int qrgs_stride)
{
    attn_prep_fused_kernel<<<dim3((n_heads + n_kv_heads + 3) / 4, T), 128, 0, stream>>>(
        Q, K_in, V_in, R, q_scale, r_scale, k_cache, v_cache,
        k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
        start_pos, d_pos, T, cache_cap, is_local, n_heads, n_kv_heads, head_dim, d_rel,
        qk_clip, rel_clip, log_n_floor, log_alpha, eps, block_table, qrgs_stride);
}

// ============================================================================
// 6. Attention (Split-K FlashDecoding for T=1, Flash-style online softmax for T>1)
// ============================================================================

// Split-K partial kernel for T=1 decode: grid = (n_heads, num_splits), block = 128 (4 warps)
__global__ void attn_decode_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __nv_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch, // [n_heads, num_splits, head_dim + 2]
    int start_pos, const int32_t* __restrict__ d_pos, int num_splits, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int s = blockIdx.y;
    int kv_h = h / (n_heads / n_kv_heads);

    int q_pos = d_pos ? *d_pos : start_pos;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int total_k = k_end - k_start;
    int chunk = (total_k + num_splits - 1) / num_splits;
    int my_start = k_start + s * chunk;
    int my_end = min(k_end, my_start + chunk);

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    const __nv_bfloat16* q_ptr = Q + h * head_dim;
    const __nv_bfloat16* r_ptr = rel_logits + h * rel_extent;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = __bfloat162float(q_ptr[lane + i * 32]);
    }
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = my_start + wid; kp < my_end; kp += nwarps) {
        int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
        float dot = 0.0f;
        float vv0, vv1, vv2, vv3;
        if (k_cache_fp8) {
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            const uint8_t* k_ptr = k_cache_fp8 + sc_idx * head_dim;
            const uint8_t* v_ptr = v_cache_fp8 + sc_idx * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], e4m3_to_f32(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d * ks;
            vv0 = e4m3_to_f32(v_ptr[lane + 0]) * vs;
            vv1 = e4m3_to_f32(v_ptr[lane + 32]) * vs;
            vv2 = e4m3_to_f32(v_ptr[lane + 64]) * vs;
            vv3 = e4m3_to_f32(v_ptr[lane + 96]) * vs;
        } else {
            const __nv_bfloat16* k_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
            const __nv_bfloat16* v_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d;
            vv0 = __bfloat162float(v_ptr[lane + 0]);
            vv1 = __bfloat162float(v_ptr[lane + 32]);
            vv2 = __bfloat162float(v_ptr[lane + 64]);
            vv3 = __bfloat162float(v_ptr[lane + 96]);
        }
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);

        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc[0] = acc[0] * alpha + p * vv0;
        acc[1] = acc[1] * alpha + p * vv1;
        acc[2] = acc[2] * alpha + p * vv2;
        acc[3] = acc[3] * alpha + p * vv3;
        m_val = m_new;
    }

    // Reduce across warps in block
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][128];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[wid][lane + i * 32] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float gm = -1e30f;
        for (int w = 0; w < nwarps; ++w) gm = fmaxf(gm, sm_m[w]);
        float gl = 0.0f;
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    gacc[i] += sm_acc[w][lane + i * 32] * sc;
                }
            }
        }
        float* dst = split_scratch + ((int64_t)h * num_splits + s) * (head_dim + 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + i * 32] = gacc[i];
        if (lane == 0) {
            dst[head_dim] = gm;
            dst[head_dim + 1] = gl;
        }
    }
}

__global__ void attn_decode_merge_kernel(
    const float* __restrict__ split_scratch,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int num_splits, int n_heads, int head_dim)
{
    int h = blockIdx.x;
    int lane = threadIdx.x; // 32 threads
    float sink_logit = __bfloat162float(sinks[h]);

    float gm = sink_logit;
    for (int s = 0; s < num_splits; ++s) {
        const float* src = split_scratch + ((int64_t)h * num_splits + s) * (head_dim + 2);
        if (src[head_dim + 1] > 0.0f) gm = fmaxf(gm, src[head_dim]);
    }
    float gl = expf(sink_logit - gm);
    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
        const float* src = split_scratch + ((int64_t)h * num_splits + s) * (head_dim + 2);
        float l = src[head_dim + 1];
        if (l > 0.0f) {
            float sc = expf(src[head_dim] - gm);
            gl += l * sc;
            #pragma unroll
            for (int i = 0; i < 4; ++i) gacc[i] += src[lane + i * 32] * sc;
        }
    }
    float inv_l = 1.0f / gl;
    const __nv_bfloat16* g_ptr = gate + h * head_dim;
    __nv_bfloat16* o_ptr = out + h * head_dim;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        float gv = __bfloat162float(g_ptr[d]);
        float sig = 1.0f / (1.0f + expf(-gv));
        o_ptr[d] = __float2bfloat16(gacc[i] * inv_l * sig);
    }
}

// Prefill / general T attention kernel: 1 warp per (t, h)
__global__ void attn_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    int lane = threadIdx.x; // 32 threads
    const __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __nv_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q_ptr[lane + i * 32]);
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    // Initialize online softmax with attention sink (value = 0)
    float m_val = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
    float l_val = 1.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = k_start; kp < k_end; ++kp) {
        int slot = is_local ? (kp % cache_cap) : kp;
        const __nv_bfloat16* k_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __nv_bfloat16* v_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
        }
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffff, dot, 0) * inv_sqrt_d;
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            dot += __bfloat162float(r_ptr[dist]);
        }

        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = acc[i] * alpha + p * __bfloat162float(v_ptr[lane + i * 32]);
        }
        m_val = m_new;
    }

    float inv_l = 1.0f / l_val;
    const __nv_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * head_dim;
    __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * head_dim;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        float gv = __bfloat162float(g_ptr[d]);
        float sig = 1.0f / (1.0f + expf(-gv));
        o_ptr[d] = __float2bfloat16(acc[i] * inv_l * sig);
    }
}

// High-throughput SMEM-tiled FlashAttention prefill kernel for Inkling-2-Mini (GQA=3, head_dim=128)
// 1 block = 8 warps (256 threads) covering BQ=8 tokens x 3 GQA Q-heads = 24 queries per KV load!
__global__ void attn_prefill_tiled_gqa3_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent)
{
    int kv_h = blockIdx.x;
    int t_base = blockIdx.y * 8;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = t_base + wid;
    bool valid_t = (t < T);

    int sp = d_pos ? *d_pos : start_pos;
    int q_pos = sp + t;
    int blk_k_start = is_local ? max(0, sp + t_base - window_size + 1) : 0;
    int blk_k_end = sp + min(T, t_base + 8);
    int kv_stride = n_kv_heads * 128;

    float qv[3][4];
    float m_val[3], l_val[3];
    float acc[3][4];
    const __nv_bfloat16* r_ptr[3];

    if (valid_t) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            int h = kv_h * 3 + g;
            const __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * 128;
            r_ptr[g] = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[g][i] = __bfloat162float(q_ptr[lane + i * 32]);
                acc[g][i] = 0.0f;
            }
            m_val[g] = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
            l_val[g] = 1.0f;
        }
    }

    __shared__ __nv_bfloat16 sm_k[32][128];
    __shared__ __nv_bfloat16 sm_v[32][128];
    const float inv_sqrt_d = rsqrtf(128.0f);

    int my_k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int my_k_end = q_pos + 1;

    for (int kb = blk_k_start; kb < blk_k_end; kb += 32) {
        int k_len = min(32, blk_k_end - kb);
        int total_u4 = k_len * 16; // 16 uint4s = 128 bf16 per row
        for (int idx = threadIdx.x; idx < total_u4; idx += 256) {
            int bk = idx >> 4;
            int d8 = idx & 15;
            int kp = kb + bk;
            int slot = is_local ? (kp % cache_cap) : kp;
            const uint4* ks = reinterpret_cast<const uint4*>(k_cache + (int64_t)slot * kv_stride + kv_h * 128);
            const uint4* vs = reinterpret_cast<const uint4*>(v_cache + (int64_t)slot * kv_stride + kv_h * 128);
            reinterpret_cast<uint4*>(sm_k[bk])[d8] = ks[d8];
            reinterpret_cast<uint4*>(sm_v[bk])[d8] = vs[d8];
        }
        __syncthreads();

        if (valid_t) {
            int b_lo = max(0, my_k_start - kb);
            int b_hi = min(k_len, my_k_end - kb);
            for (int bk = b_lo; bk < b_hi; ++bk) {
                float kv0 = __bfloat162float(sm_k[bk][lane + 0]);
                float kv1 = __bfloat162float(sm_k[bk][lane + 32]);
                float kv2 = __bfloat162float(sm_k[bk][lane + 64]);
                float kv3 = __bfloat162float(sm_k[bk][lane + 96]);
                float vv0 = __bfloat162float(sm_v[bk][lane + 0]);
                float vv1 = __bfloat162float(sm_v[bk][lane + 32]);
                float vv2 = __bfloat162float(sm_v[bk][lane + 64]);
                float vv3 = __bfloat162float(sm_v[bk][lane + 96]);
                int dist = q_pos - (kb + bk);
                bool has_rel = (dist >= 0 && dist < rel_extent);

                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    float dot = fmaf(qv[g][0], kv0, fmaf(qv[g][1], kv1, fmaf(qv[g][2], kv2, qv[g][3] * kv3)));
                    dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d;
                    if (has_rel) dot += __bfloat162float(r_ptr[g][dist]);
                    float m_new = fmaxf(m_val[g], dot);
                    float alpha = expf(m_val[g] - m_new);
                    float p = expf(dot - m_new);
                    l_val[g] = l_val[g] * alpha + p;
                    acc[g][0] = fmaf(p, vv0, acc[g][0] * alpha);
                    acc[g][1] = fmaf(p, vv1, acc[g][1] * alpha);
                    acc[g][2] = fmaf(p, vv2, acc[g][2] * alpha);
                    acc[g][3] = fmaf(p, vv3, acc[g][3] * alpha);
                    m_val[g] = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            int h = kv_h * 3 + g;
            float inv_l = 1.0f / l_val[g];
            const __nv_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * 128;
            __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * 128;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_ptr[d])));
                o_ptr[d] = __float2bfloat16(acc[g][i] * inv_l * sig);
            }
        }
    }
}

// Multi-warp (8 warps = 256 threads) verify / small-T attention kernel (T = 2..15)
// Saturates memory bandwidth even at 130K+ context!
__global__ void attn_small_t_multiwarp_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    const __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __nv_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q_ptr[lane + i * 32]);
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int kv_stride = n_kv_heads * head_dim;

    for (int kp = k_start + wid; kp < k_end; kp += nwarps) {
        int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
        float dot = 0.0f;
        float vv0, vv1, vv2, vv3;
        if (k_cache_fp8) {
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            const uint8_t* k_ptr = k_cache_fp8 + sc_idx * head_dim;
            const uint8_t* v_ptr = v_cache_fp8 + sc_idx * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], e4m3_to_f32(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d * ks;
            vv0 = e4m3_to_f32(v_ptr[lane + 0]) * vs;
            vv1 = e4m3_to_f32(v_ptr[lane + 32]) * vs;
            vv2 = e4m3_to_f32(v_ptr[lane + 64]) * vs;
            vv3 = e4m3_to_f32(v_ptr[lane + 96]) * vs;
        } else {
            const __nv_bfloat16* k_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
            const __nv_bfloat16* v_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d;
            vv0 = __bfloat162float(v_ptr[lane + 0]);
            vv1 = __bfloat162float(v_ptr[lane + 32]);
            vv2 = __bfloat162float(v_ptr[lane + 64]);
            vv3 = __bfloat162float(v_ptr[lane + 96]);
        }
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);

        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc[0] = acc[0] * alpha + p * vv0;
        acc[1] = acc[1] * alpha + p * vv1;
        acc[2] = acc[2] * alpha + p * vv2;
        acc[3] = acc[3] * alpha + p * vv3;
        m_val = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_acc[8][128];
    if (lane == 0) { sm_m[wid] = m_val; sm_l[wid] = l_val; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[wid][lane + i * 32] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float sink_logit = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
        float gm = sink_logit;
        for (int w = 0; w < nwarps; ++w) if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
        float gl = expf(sink_logit - gm);
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                #pragma unroll
                for (int i = 0; i < 4; ++i) gacc[i] += sm_acc[w][lane + i * 32] * sc;
            }
        }
        float inv_l = 1.0f / gl;
        const __nv_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * head_dim;
        __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_ptr[d])));
            o_ptr[d] = __float2bfloat16(gacc[i] * inv_l * sig);
        }
    }
}

// GQA=3 Shared-KV + Shared-T Split-K Verify Attention (T = 2..15, head_dim = 128, n_heads = 3*n_kv_heads)
// Each block (kv_h, s) cooperatively loads BK=32 KV tokens ONCE into SMEM and serves all T warps x 3 GQA heads
// -> Cuts global KV DRAM traffic by 3*T (24x at T=8) while saturating all 48 SMs via Split-K!
__global__ void attn_small_t_gqa3_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __nv_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch, // [T, n_heads, num_splits, 130]
    int start_pos, const int32_t* __restrict__ d_pos, int T, int num_splits,
    int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int kv_h = blockIdx.x;
    int s = blockIdx.y;
    int wid = threadIdx.x >> 5;   // t = 0..T-1
    int lane = threadIdx.x & 31;
    if (kv_h >= n_kv_heads || s >= num_splits) return;

    int sp = d_pos ? *d_pos : start_pos;
    int blk_k_start = is_local ? max(0, sp - window_size + 1) : 0;
    int blk_k_end = sp + T;
    int total_k = blk_k_end - blk_k_start;
    int chunk = (total_k + num_splits - 1) / num_splits;
    int s_start = blk_k_start + s * chunk;
    int s_end = min(blk_k_end, s_start + chunk);

    int t = wid;
    int q_pos = sp + t;
    int my_k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int my_k_end = q_pos + 1;

    float qv[3][4];
    const __nv_bfloat16* r_ptr[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = kv_h * 3 + g;
        const __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * 128;
        r_ptr[g] = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
        #pragma unroll
        for (int i = 0; i < 4; ++i) qv[g][i] = __bfloat162float(q_ptr[lane + i * 32]);
    }
    const float inv_sqrt_d = rsqrtf(128.0f);
    int kv_stride = n_kv_heads * 128;

    float m_val[3] = {-1e30f, -1e30f, -1e30f};
    float l_val[3] = {0.0f, 0.0f, 0.0f};
    float acc[3][4];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
    }

    __shared__ __align__(16) union { uint8_t u8[32][128]; __nv_bfloat16 bf16[32][128]; } sm_k, sm_v;
    __shared__ float sm_ks[32], sm_vs[32];

    for (int k_base = s_start; k_base < s_end; k_base += 32) {
        int tile_len = min(32, s_end - k_base);
        if (k_cache_fp8) {
            int total_u4 = tile_len * 8;
            for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
                int kk = idx >> 3;
                int col = idx & 7;
                int kp = k_base + kk;
                int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
                int64_t sc_idx = slot * n_kv_heads + kv_h;
                reinterpret_cast<uint4*>(sm_k.u8[kk])[col] = reinterpret_cast<const uint4*>(k_cache_fp8 + sc_idx * 128)[col];
                reinterpret_cast<uint4*>(sm_v.u8[kk])[col] = reinterpret_cast<const uint4*>(v_cache_fp8 + sc_idx * 128)[col];
            }
            if (threadIdx.x < tile_len) {
                int kp = k_base + threadIdx.x;
                int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
                int64_t sc_idx = slot * n_kv_heads + kv_h;
                sm_ks[threadIdx.x] = k_scale_fp8[sc_idx];
                sm_vs[threadIdx.x] = v_scale_fp8[sc_idx];
            }
        } else {
            int total_u4 = tile_len * 16;
            for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
                int kk = idx >> 4;
                int col = idx & 15;
                int kp = k_base + kk;
                int slot = is_local ? (kp % cache_cap) : kp;
                int64_t base = (int64_t)slot * kv_stride + kv_h * 128;
                reinterpret_cast<uint4*>(sm_k.bf16[kk])[col] = reinterpret_cast<const uint4*>(k_cache + base)[col];
                reinterpret_cast<uint4*>(sm_v.bf16[kk])[col] = reinterpret_cast<const uint4*>(v_cache + base)[col];
            }
        }
        __syncthreads();

        for (int kk = 0; kk < tile_len; ++kk) {
            int kp = k_base + kk;
            if (kp < my_k_start || kp >= my_k_end) continue;
            float kv0, kv1, kv2, kv3;
            float vv0, vv1, vv2, vv3;
            float k_mult = inv_sqrt_d;
            if (k_cache_fp8) {
                k_mult *= sm_ks[kk];
                float vs = sm_vs[kk];
                kv0 = e4m3_to_f32(sm_k.u8[kk][lane + 0]);
                kv1 = e4m3_to_f32(sm_k.u8[kk][lane + 32]);
                kv2 = e4m3_to_f32(sm_k.u8[kk][lane + 64]);
                kv3 = e4m3_to_f32(sm_k.u8[kk][lane + 96]);
                vv0 = e4m3_to_f32(sm_v.u8[kk][lane + 0]) * vs;
                vv1 = e4m3_to_f32(sm_v.u8[kk][lane + 32]) * vs;
                vv2 = e4m3_to_f32(sm_v.u8[kk][lane + 64]) * vs;
                vv3 = e4m3_to_f32(sm_v.u8[kk][lane + 96]) * vs;
            } else {
                kv0 = __bfloat162float(sm_k.bf16[kk][lane + 0]);
                kv1 = __bfloat162float(sm_k.bf16[kk][lane + 32]);
                kv2 = __bfloat162float(sm_k.bf16[kk][lane + 64]);
                kv3 = __bfloat162float(sm_k.bf16[kk][lane + 96]);
                vv0 = __bfloat162float(sm_v.bf16[kk][lane + 0]);
                vv1 = __bfloat162float(sm_v.bf16[kk][lane + 32]);
                vv2 = __bfloat162float(sm_v.bf16[kk][lane + 64]);
                vv3 = __bfloat162float(sm_v.bf16[kk][lane + 96]);
            }
            int dist = q_pos - kp;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                float dot = fmaf(qv[g][0], kv0, fmaf(qv[g][1], kv1, fmaf(qv[g][2], kv2, qv[g][3] * kv3)));
                dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * k_mult;
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[g][dist]);
                float m_new = fmaxf(m_val[g], dot);
                float alpha = expf(m_val[g] - m_new);
                float p = expf(dot - m_new);
                l_val[g] = l_val[g] * alpha + p;
                acc[g][0] = acc[g][0] * alpha + p * vv0;
                acc[g][1] = acc[g][1] * alpha + p * vv1;
                acc[g][2] = acc[g][2] * alpha + p * vv2;
                acc[g][3] = acc[g][3] * alpha + p * vv3;
                m_val[g] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = kv_h * 3 + g;
        float* dst = split_scratch + (((int64_t)t * n_heads + h) * num_splits + s) * 130;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + i * 32] = acc[g][i];
        if (lane == 0) {
            dst[128] = m_val[g];
            dst[129] = l_val[g];
        }
    }
}

__global__ void attn_small_t_gqa3_merge_kernel(
    const float* __restrict__ split_scratch,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int num_splits, int n_heads)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x; // 32 threads
    float sink_logit = __bfloat162float(sinks[(int64_t)t * n_heads + h]);

    float gm = sink_logit;
    for (int s = 0; s < num_splits; ++s) {
        const float* src = split_scratch + (((int64_t)t * n_heads + h) * num_splits + s) * 130;
        if (src[129] > 0.0f) gm = fmaxf(gm, src[128]);
    }
    float gl = expf(sink_logit - gm);
    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
        const float* src = split_scratch + (((int64_t)t * n_heads + h) * num_splits + s) * 130;
        float l = src[129];
        if (l > 0.0f) {
            float sc = expf(src[128] - gm);
            gl += l * sc;
            #pragma unroll
            for (int i = 0; i < 4; ++i) gacc[i] += src[lane + i * 32] * sc;
        }
    }
    float inv_l = 1.0f / gl;
    const __nv_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * 128;
    __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_ptr[d])));
        o_ptr[d] = __float2bfloat16(gacc[i] * inv_l * sig);
    }
}

// Tensor Core WMMA FlashAttention prefill kernel (BQ = 64 via 4 warps = 128 threads, BK = 32, head_dim = 128)
// Runs Q@K^T and P@V on Blackwell BF16 Tensor Cores (~50+ TFLOPS) with exact Inkling rel_logits + sinks + gate!
__global__ void attn_prefill_wmma_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    extern __shared__ uint8_t smem_raw[];
    // Dynamic SMEM layout (60 KiB total):
    //   sm_k: [32][128] bf16 = 8192 B
    //   sm_v: [32][128] bf16 = 8192 B
    //   sm_o: [4][16][128] fp32 = 32768 B
    //   sm_s: [4][16][32] fp32 = 8192 B
    //   sm_p: [4][16][32] bf16 = 4096 B
    //   Total = 61440 B (60 KiB)
    __nv_bfloat16* sm_k = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sm_v = sm_k + 32 * 128;
    float*         sm_o = reinterpret_cast<float*>(sm_v + 32 * 128);
    float*         sm_s = sm_o + 4 * 16 * 128;
    __nv_bfloat16* sm_p = reinterpret_cast<__nv_bfloat16*>(sm_s + 4 * 16 * 32);

    int h = blockIdx.x;
    int t_blk = blockIdx.y * 64;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t_warp = t_blk + wid * 16;
    int kv_h = h / (n_heads / n_kv_heads);
    int kv_stride = n_kv_heads * 128;

    int sp = d_pos ? *d_pos : start_pos;
    int blk_k_start = is_local ? max(0, sp + t_blk - window_size + 1) : 0;
    int blk_k_end = sp + min(T, t_blk + 64);

    // Load Q[16, 128] for this warp into sm_k (temporarily via sm_o? No, load directly into sm_p?
    // Even cleaner: stage this warp's Q[16, 128] into sm_k/sm_v before K/V loop!
    // 4 warps * 16 rows = 64 rows * 128 bf16 = 16384 B = EXACT size of sm_k + sm_v!)
    {
        __nv_bfloat16* sm_q_all = sm_k; // [64, 128] bf16 = 16384 B
        for (int idx = threadIdx.x; idx < 64 * 16; idx += 128) {
            int r = idx >> 4;
            int d8 = idx & 15;
            int t = t_blk + r;
            if (t < T) {
                const uint4* qs = reinterpret_cast<const uint4*>(Q + ((int64_t)t * n_heads + h) * 128);
                reinterpret_cast<uint4*>(sm_q_all + r * 128)[d8] = qs[d8];
            } else {
                reinterpret_cast<uint4*>(sm_q_all + r * 128)[d8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    // Load Q fragments [8] (16 x 128) into registers for the entire K/V loop!
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[8];
    const __nv_bfloat16* my_sm_q = sm_k + wid * 16 * 128;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        wmma::load_matrix_sync(q_frag[k], my_sm_q + k * 16, 128);
    }
    __syncthreads(); // Done reading Q from sm_k/sm_v

    // Initialize sm_o[wid][16][128] = 0 and per-row online softmax state m_row, l_row
    float* my_o = sm_o + wid * 16 * 128;
    float* my_s = sm_s + wid * 16 * 32;
    __nv_bfloat16* my_p = sm_p + wid * 16 * 32;
    for (int idx = lane; idx < 16 * 128; idx += 32) my_o[idx] = 0.0f;

    __shared__ float sm_m_row[4][16];
    __shared__ float sm_l_row[4][16];
    __shared__ float sm_alpha_row[4][16];
    if (lane < 16) {
        int t = t_warp + lane;
        sm_m_row[wid][lane] = (t < T) ? __bfloat162float(sinks[(int64_t)t * n_heads + h]) : -1e30f;
        sm_l_row[wid][lane] = 1.0f;
    }
    __syncwarp();

    const float inv_sqrt_d = rsqrtf(128.0f);

    for (int kb = blk_k_start; kb < blk_k_end; kb += 32) {
        int k_len = min(32, blk_k_end - kb);
        // Cooperative coalesced uint4 load of K[32, 128] and V[32, 128] into SMEM
        for (int idx = threadIdx.x; idx < 32 * 16; idx += 128) {
            int bk = idx >> 4;
            int d8 = idx & 15;
            if (bk < k_len) {
                int kp = kb + bk;
                int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
                if (k_cache_fp8) {
                    int64_t sc_idx = slot * n_kv_heads + kv_h;
                    float ks = k_scale_fp8[sc_idx];
                    float vs = v_scale_fp8[sc_idx];
                    uint2 ku = reinterpret_cast<const uint2*>(k_cache_fp8 + sc_idx * 128)[d8];
                    uint2 vu = reinterpret_cast<const uint2*>(v_cache_fp8 + sc_idx * 128)[d8];
                    const __nv_fp8x2_storage_t* kp2 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&ku);
                    const __nv_fp8x2_storage_t* vp2 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&vu);
                    __nv_bfloat162* kdst2 = reinterpret_cast<__nv_bfloat162*>(sm_k + bk * 128 + d8 * 8);
                    __nv_bfloat162* vdst2 = reinterpret_cast<__nv_bfloat162*>(sm_v + bk * 128 + d8 * 8);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2(kp2[p], __NV_E4M3);
                        float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
                        kdst2[p] = __floats2bfloat162_rn(kf.x * ks, kf.y * ks);
                        __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(vp2[p], __NV_E4M3);
                        float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
                        vdst2[p] = __floats2bfloat162_rn(vf.x * vs, vf.y * vs);
                    }
                } else {
                    const uint4* ks = reinterpret_cast<const uint4*>(k_cache + (int64_t)slot * kv_stride + kv_h * 128);
                    const uint4* vs = reinterpret_cast<const uint4*>(v_cache + (int64_t)slot * kv_stride + kv_h * 128);
                    reinterpret_cast<uint4*>(sm_k + bk * 128)[d8] = ks[d8];
                    reinterpret_cast<uint4*>(sm_v + bk * 128)[d8] = vs[d8];
                }
            } else {
                reinterpret_cast<uint4*>(sm_k + bk * 128)[d8] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(sm_v + bk * 128)[d8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Skip warp compute if all 16 queries of this warp are masked out for this K tile
        int warp_max_q = sp + min(T - 1, t_warp + 15);
        int warp_min_k = is_local ? max(0, sp + t_warp - window_size + 1) : 0;
        if (t_warp < T && kb <= warp_max_q && (kb + k_len) > warp_min_k) {
            // 1. S = Q[16, 128] @ K[32, 128]^T -> my_s[16, 32] via Tensor Cores!
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
                wmma::fill_fragment(s_frag, 0.0f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag;
                    wmma::load_matrix_sync(k_frag, sm_k + (n * 16) * 128 + k * 16, 128);
                    wmma::mma_sync(s_frag, q_frag[k], k_frag, s_frag);
                }
                wmma::store_matrix_sync(my_s + n * 16, s_frag, 32, wmma::mem_row_major);
            }
            __syncwarp();

            // 2. Online softmax per row r = 0..15 (32 lanes handle 32 columns of row r in parallel!)
            for (int r = 0; r < 16; ++r) {
                int t = t_warp + r;
                if (t >= T) {
                    my_p[r * 32 + lane] = __float2bfloat16(0.0f);
                    if (lane == 0) sm_alpha_row[wid][r] = 1.0f;
                    continue;
                }
                int q_pos = sp + t;
                int kp = kb + lane;
                int my_k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
                bool valid_k = (lane < k_len && kp >= my_k_start && kp <= q_pos);
                float val = -1e30f;
                if (valid_k) {
                    val = my_s[r * 32 + lane] * inv_sqrt_d;
                    int dist = q_pos - kp;
                    if (dist >= 0 && dist < rel_extent) {
                        val += __bfloat162float(rel_logits[((int64_t)t * n_heads + h) * rel_extent + dist]);
                    }
                }
                // Warp max over 32 columns
                float row_max = val;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, off));
                }
                float m_old = sm_m_row[wid][r];
                float m_new = fmaxf(m_old, row_max);
                float alpha = expf(m_old - m_new);
                float p = valid_k ? expf(val - m_new) : 0.0f;
                float p_sum = warp_reduce_sum(p);
                my_p[r * 32 + lane] = __float2bfloat16(p);
                if (lane == 0) {
                    sm_m_row[wid][r] = m_new;
                    sm_l_row[wid][r] = sm_l_row[wid][r] * alpha + p_sum;
                    sm_alpha_row[wid][r] = alpha;
                }
            }
            __syncwarp();

            // 3. Rescale sm_o[wid][16][128] by alpha[r]
            for (int r = 0; r < 16; ++r) {
                float a = sm_alpha_row[wid][r];
                if (a != 1.0f) {
                    float* orow = my_o + r * 128;
                    orow[lane + 0]  *= a;
                    orow[lane + 32] *= a;
                    orow[lane + 64] *= a;
                    orow[lane + 96] *= a;
                }
            }
            __syncwarp();

            // 4. O += P[16, 32] @ V[32, 128] via Tensor Cores!
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag0, p_frag1;
            wmma::load_matrix_sync(p_frag0, my_p + 0, 32);
            wmma::load_matrix_sync(p_frag1, my_p + 16, 32);
            #pragma unroll
            for (int col = 0; col < 128; col += 16) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
                wmma::load_matrix_sync(o_frag, my_o + col, 128, wmma::mem_row_major);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag0, v_frag1;
                wmma::load_matrix_sync(v_frag0, sm_v + 0 * 128 + col, 128);
                wmma::load_matrix_sync(v_frag1, sm_v + 16 * 128 + col, 128);
                wmma::mma_sync(o_frag, p_frag0, v_frag0, o_frag);
                wmma::mma_sync(o_frag, p_frag1, v_frag1, o_frag);
                wmma::store_matrix_sync(my_o + col, o_frag, 128, wmma::mem_row_major);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Finalize: out = (sm_o / l_row) * sigmoid(gate)
    for (int r = 0; r < 16; ++r) {
        int t = t_warp + r;
        if (t >= T) break;
        float inv_l = 1.0f / sm_l_row[wid][r];
        const __nv_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * 128;
        __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * 128;
        const float* orow = my_o + r * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_ptr[d])));
            o_ptr[d] = __float2bfloat16(orow[d] * inv_l * sig);
        }
    }
}

// GQA=3 Shared-KV BK=64 Tensor Core WMMA FlashAttention prefill kernel
// 1 block = 3 warps (96 threads) = 3 GQA Q-heads x BQ=16 tokens, BK=64 K/V tile in SMEM!
// 3x less HBM K/V traffic (shared across GQA=3) + 2x fewer sm_o load/stores & syncthreads (BK=64)!
__global__ void attn_prefill_wmma_gqa3_bk64_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table,
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ rel_proj)
{
    constexpr int KV_STRIDE = 136;
    constexpr int S_STRIDE = 68;
    constexpr int P_STRIDE = 72;
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sm_q_stage = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sm_kv = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    float*         sm_s  = reinterpret_cast<float*>(sm_kv + 64 * KV_STRIDE);

    int kv_h = blockIdx.x;
    int q_blk_base = blockIdx.y * 32;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qt = wid / 3;
    int g = wid - qt * 3;
    int t_blk = q_blk_base + qt * 16;
    int h = kv_h * 3 + g;
    int kv_stride = n_kv_heads * 128;

    int sp = d_pos ? *d_pos : start_pos;
    int blk_k_start = is_local ? max(0, sp + q_blk_base - window_size + 1) : 0;
    int blk_k_end = sp + min(T, q_blk_base + 32);

    for (int idx = threadIdx.x; idx < 6 * 16 * 16; idx += 192) {
        int w = idx >> 8;
        int r = (idx >> 4) & 15;
        int d8 = idx & 15;
        int w_qt = w / 3;
        int w_g = w - w_qt * 3;
        int t = q_blk_base + w_qt * 16 + r;
        __nv_bfloat16* dst = sm_q_stage + (w * 16 + r) * 128;
        if (t < T) {
            const uint4* qs = reinterpret_cast<const uint4*>(Q + ((int64_t)t * n_heads + (kv_h * 3 + w_g)) * 128);
            reinterpret_cast<uint4*>(dst)[d8] = qs[d8];
        } else {
            reinterpret_cast<uint4*>(dst)[d8] = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[8];
    const __nv_bfloat16* my_sm_q = sm_q_stage + wid * 16 * 128;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        wmma::load_matrix_sync(q_frag[k], my_sm_q + k * 16, 128);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) wmma::fill_fragment(o_frag[c], 0.0f);

    float* my_s = sm_s + wid * 16 * S_STRIDE;
    __nv_bfloat16* my_p = reinterpret_cast<__nv_bfloat16*>(my_s);

    __shared__ float sm_m_row[6][16];
    __shared__ float sm_l_row[6][16];
    __shared__ float sm_alpha_row[6][16];
    if (lane < 16) {
        int t = t_blk + lane;
        sm_m_row[wid][lane] = (t < T) ? __bfloat162float(sinks[(int64_t)t * n_heads + h]) : -1e30f;
        sm_l_row[wid][lane] = 1.0f;
    }
    __syncwarp();

    const float inv_sqrt_d = rsqrtf(128.0f);

    for (int kb = blk_k_start; kb < blk_k_end; kb += 64) {
        int k_len = min(64, blk_k_end - kb);
        for (int idx = threadIdx.x; idx < 64 * 16; idx += 192) {
            int bk = idx >> 4;
            int d8 = idx & 15;
            if (bk < k_len) {
                int kp = kb + bk;
                int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
                if (k_cache_fp8) {
                    int64_t sc_idx = slot * n_kv_heads + kv_h;
                    float ks = k_scale_fp8[sc_idx];
                    uint2 ku = reinterpret_cast<const uint2*>(k_cache_fp8 + sc_idx * 128)[d8];
                    const __nv_fp8x2_storage_t* kp2 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&ku);
                    __nv_bfloat162* kdst2 = reinterpret_cast<__nv_bfloat162*>(sm_kv + bk * KV_STRIDE + d8 * 8);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2(kp2[p], __NV_E4M3);
                        float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
                        kdst2[p] = __floats2bfloat162_rn(kf.x * ks, kf.y * ks);
                    }
                } else {
                    const uint4* ks = reinterpret_cast<const uint4*>(k_cache + (int64_t)slot * kv_stride + kv_h * 128);
                    reinterpret_cast<uint4*>(sm_kv + bk * KV_STRIDE)[d8] = ks[d8];
                }
            } else {
                reinterpret_cast<uint4*>(sm_kv + bk * KV_STRIDE)[d8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
            wmma::fill_fragment(s_frag, 0.0f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag;
                wmma::load_matrix_sync(k_frag, sm_kv + (n * 16) * KV_STRIDE + k * 16, KV_STRIDE);
                wmma::mma_sync(s_frag, q_frag[k], k_frag, s_frag);
            }
            wmma::store_matrix_sync(my_s + n * 16, s_frag, S_STRIDE, wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = threadIdx.x; idx < 64 * 16; idx += 192) {
            int bk = idx >> 4;
            int d8 = idx & 15;
            if (bk < k_len) {
                int kp = kb + bk;
                int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
                if (v_cache_fp8) {
                    int64_t sc_idx = slot * n_kv_heads + kv_h;
                    float vs = v_scale_fp8[sc_idx];
                    uint2 vu = reinterpret_cast<const uint2*>(v_cache_fp8 + sc_idx * 128)[d8];
                    const __nv_fp8x2_storage_t* vp2 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&vu);
                    __nv_bfloat162* vdst2 = reinterpret_cast<__nv_bfloat162*>(sm_kv + bk * KV_STRIDE + d8 * 8);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(vp2[p], __NV_E4M3);
                        float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
                        vdst2[p] = __floats2bfloat162_rn(vf.x * vs, vf.y * vs);
                    }
                } else {
                    const uint4* vs = reinterpret_cast<const uint4*>(v_cache + (int64_t)slot * kv_stride + kv_h * 128);
                    reinterpret_cast<uint4*>(sm_kv + bk * KV_STRIDE)[d8] = vs[d8];
                }
            } else {
                reinterpret_cast<uint4*>(sm_kv + bk * KV_STRIDE)[d8] = make_uint4(0, 0, 0, 0);
            }
        }

        bool full_valid = (k_len == 64) && (t_blk + 15 < T) &&
                          (sp + t_blk >= kb + 63) &&
                          (!is_local || kb >= sp + t_blk + 15 - window_size + 1);
        bool no_rel = full_valid && ((sp + t_blk) - (kb + 63) >= rel_extent);

        if (no_rel) {
            for (int r = 0; r < 16; ++r) {
                float val0 = my_s[r * S_STRIDE + lane] * inv_sqrt_d;
                float val1 = my_s[r * S_STRIDE + lane + 32] * inv_sqrt_d;
                float row_max = fmaxf(val0, val1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, off));
                }
                float m_old = sm_m_row[wid][r];
                float m_new = fmaxf(m_old, row_max);
                float alpha = __expf(m_old - m_new);
                float p0 = __expf(val0 - m_new);
                float p1 = __expf(val1 - m_new);
                float p_sum = warp_reduce_sum(p0 + p1);
                my_p[r * P_STRIDE + lane]      = __float2bfloat16(p0);
                my_p[r * P_STRIDE + lane + 32] = __float2bfloat16(p1);
                if (lane == 0) {
                    sm_m_row[wid][r] = m_new;
                    sm_l_row[wid][r] = sm_l_row[wid][r] * alpha + p_sum;
                    sm_alpha_row[wid][r] = alpha;
                }
            }
        } else {
            for (int r = 0; r < 16; ++r) {
                int t = t_blk + r;
                if (t >= T) {
                    my_p[r * P_STRIDE + lane]      = __float2bfloat16(0.0f);
                    my_p[r * P_STRIDE + lane + 32] = __float2bfloat16(0.0f);
                    if (lane == 0) sm_alpha_row[wid][r] = 1.0f;
                    continue;
                }
                int q_pos = sp + t;
                int my_k_start = is_local ? max(0, q_pos - window_size + 1) : 0;

                int kp0 = kb + lane;
                int kp1 = kb + lane + 32;
                bool v0 = full_valid || (lane < k_len && kp0 >= my_k_start && kp0 <= q_pos);
                bool v1 = full_valid || ((lane + 32) < k_len && kp1 >= my_k_start && kp1 <= q_pos);
                float val0 = -1e30f, val1 = -1e30f;
                int d0 = q_pos - kp0;
                int d1 = q_pos - kp1;
                if (R && rel_proj) {
                    const __nv_bfloat16* r_row = R + ((int64_t)t * n_heads + h) * 16;
                    float my_r = (lane < 16) ? __bfloat162float(r_row[lane]) : 0.0f;
                    float rv[16];
                    #pragma unroll
                    for (int rk = 0; rk < 16; ++rk) rv[rk] = __shfl_sync(0xffffffff, my_r, rk);
                    if (v0) {
                        val0 = my_s[r * S_STRIDE + lane] * inv_sqrt_d;
                        if (d0 >= 0 && d0 < rel_extent) {
                            float rb0 = 0.0f;
                            #pragma unroll
                            for (int rk = 0; rk < 16; ++rk) {
                                rb0 = fmaf(rv[rk], __bfloat162float(rel_proj[rk * rel_extent + d0]), rb0);
                            }
                            val0 += rb0;
                        }
                    }
                    if (v1) {
                        val1 = my_s[r * S_STRIDE + lane + 32] * inv_sqrt_d;
                        if (d1 >= 0 && d1 < rel_extent) {
                            float rb1 = 0.0f;
                            #pragma unroll
                            for (int rk = 0; rk < 16; ++rk) {
                                rb1 = fmaf(rv[rk], __bfloat162float(rel_proj[rk * rel_extent + d1]), rb1);
                            }
                            val1 += rb1;
                        }
                    }
                } else {
                    const __nv_bfloat16* rel_row = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
                    if (v0) {
                        val0 = my_s[r * S_STRIDE + lane] * inv_sqrt_d;
                        if (d0 >= 0 && d0 < rel_extent) val0 += __bfloat162float(rel_row[d0]);
                    }
                    if (v1) {
                        val1 = my_s[r * S_STRIDE + lane + 32] * inv_sqrt_d;
                        if (d1 >= 0 && d1 < rel_extent) val1 += __bfloat162float(rel_row[d1]);
                    }
                }
                float row_max = fmaxf(val0, val1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, off));
                }
                float m_old = sm_m_row[wid][r];
                float m_new = fmaxf(m_old, row_max);
                float alpha = __expf(m_old - m_new);
                float p0 = v0 ? __expf(val0 - m_new) : 0.0f;
                float p1 = v1 ? __expf(val1 - m_new) : 0.0f;
                float p_sum = warp_reduce_sum(p0 + p1);
                my_p[r * P_STRIDE + lane]      = __float2bfloat16(p0);
                my_p[r * P_STRIDE + lane + 32] = __float2bfloat16(p1);
                if (lane == 0) {
                    sm_m_row[wid][r] = m_new;
                    sm_l_row[wid][r] = sm_l_row[wid][r] * alpha + p_sum;
                    sm_alpha_row[wid][r] = alpha;
                }
            }
        }
        __syncthreads();

        float a0 = sm_alpha_row[wid][lane >> 2];
        float a1 = sm_alpha_row[wid][(lane >> 2) + 8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            o_frag[c].x[0] *= a0; o_frag[c].x[1] *= a0;
            o_frag[c].x[2] *= a1; o_frag[c].x[3] *= a1;
            o_frag[c].x[4] *= a0; o_frag[c].x[5] *= a0;
            o_frag[c].x[6] *= a1; o_frag[c].x[7] *= a1;
        }

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) wmma::load_matrix_sync(p_frag[k], my_p + k * 16, P_STRIDE);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag;
                wmma::load_matrix_sync(v_frag, sm_kv + (k * 16) * KV_STRIDE + c * 16, KV_STRIDE);
                wmma::mma_sync(o_frag[c], p_frag[k], v_frag, o_frag[c]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            wmma::store_matrix_sync(my_s + c * 16, o_frag[half * 4 + c], S_STRIDE, wmma::mem_row_major);
        }
        __syncwarp();
        for (int r = 0; r < 16; ++r) {
            int t = t_blk + r;
            if (t >= T) break;
            float inv_l = 1.0f / sm_l_row[wid][r];
            const __nv_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * 128 + half * 64;
            __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * 128 + half * 64;
            const float* orow = my_s + r * S_STRIDE;
            int d0 = lane;
            int d1 = lane + 32;
            float sig0 = 1.0f / (1.0f + __expf(-__bfloat162float(g_ptr[d0])));
            float sig1 = 1.0f / (1.0f + __expf(-__bfloat162float(g_ptr[d1])));
            o_ptr[d0] = __float2bfloat16(orow[d0] * inv_l * sig0);
            o_ptr[d1] = __float2bfloat16(orow[d1] * inv_l * sig1);
        }
        __syncwarp();
    }
}

__global__ void attn_decode_coop_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    int start_pos, const int32_t* __restrict__ d_pos, int num_splits, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    cg::grid_group grid = cg::this_grid();
    int h = blockIdx.x;
    int s = blockIdx.y;
    int kv_h = h / (n_heads / n_kv_heads);

    int q_pos = d_pos ? *d_pos : start_pos;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int total_k = k_end - k_start;
    int chunk = (total_k + num_splits - 1) / num_splits;
    int my_start = k_start + s * chunk;
    int my_end = min(k_end, my_start + chunk);

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    const __nv_bfloat16* q_ptr = Q + h * head_dim;
    const __nv_bfloat16* r_ptr = rel_logits + h * rel_extent;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = __bfloat162float(q_ptr[lane + i * 32]);
    }
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = my_start + wid; kp < my_end; kp += nwarps) {
        int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
        float dot = 0.0f;
        float vv0, vv1, vv2, vv3;
        if (k_cache_fp8) {
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            const uint8_t* k_ptr = k_cache_fp8 + sc_idx * head_dim;
            const uint8_t* v_ptr = v_cache_fp8 + sc_idx * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], e4m3_to_f32(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d * ks;
            vv0 = e4m3_to_f32(v_ptr[lane + 0]) * vs;
            vv1 = e4m3_to_f32(v_ptr[lane + 32]) * vs;
            vv2 = e4m3_to_f32(v_ptr[lane + 64]) * vs;
            vv3 = e4m3_to_f32(v_ptr[lane + 96]) * vs;
        } else {
            const __nv_bfloat16* k_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
            const __nv_bfloat16* v_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d;
            vv0 = __bfloat162float(v_ptr[lane + 0]);
            vv1 = __bfloat162float(v_ptr[lane + 32]);
            vv2 = __bfloat162float(v_ptr[lane + 64]);
            vv3 = __bfloat162float(v_ptr[lane + 96]);
        }
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);

        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc[0] = acc[0] * alpha + p * vv0;
        acc[1] = acc[1] * alpha + p * vv1;
        acc[2] = acc[2] * alpha + p * vv2;
        acc[3] = acc[3] * alpha + p * vv3;
        m_val = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][128];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[wid][lane + i * 32] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float gm = -1e30f;
        for (int w = 0; w < nwarps; ++w) gm = fmaxf(gm, sm_m[w]);
        float gl = 0.0f;
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                #pragma unroll
                for (int i = 0; i < 4; ++i) gacc[i] += sm_acc[w][lane + i * 32] * sc;
            }
        }
        float* dst = split_scratch + ((int64_t)h * num_splits + s) * (head_dim + 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + i * 32] = gacc[i];
        if (lane == 0) {
            dst[head_dim] = gm;
            dst[head_dim + 1] = gl;
        }
    }

    grid.sync();

    if (s == 0 && wid == 0) {
        float sink_logit = __bfloat162float(sinks[h]);
        float gm = sink_logit;
        for (int sp = 0; sp < num_splits; ++sp) {
            const float* src = split_scratch + ((int64_t)h * num_splits + sp) * (head_dim + 2);
            if (src[head_dim + 1] > 0.0f) gm = fmaxf(gm, src[head_dim]);
        }
        float gl = expf(sink_logit - gm);
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sp = 0; sp < num_splits; ++sp) {
            const float* src = split_scratch + ((int64_t)h * num_splits + sp) * (head_dim + 2);
            float l = src[head_dim + 1];
            if (l > 0.0f) {
                float sc = expf(src[head_dim] - gm);
                gl += l * sc;
                #pragma unroll
                for (int i = 0; i < 4; ++i) gacc[i] += src[lane + i * 32] * sc;
            }
        }
        float inv_l = 1.0f / gl;
        const __nv_bfloat16* g_ptr = gate + h * head_dim;
        __nv_bfloat16* o_ptr = out + h * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            float gv = __bfloat162float(g_ptr[d]);
            float sig = 1.0f / (1.0f + expf(-gv));
            o_ptr[d] = __float2bfloat16(gacc[i] * inv_l * sig);
        }
    }
}

__device__ __forceinline__ float dot16_bf16_ptr(const __nv_bfloat16* __restrict__ a_ptr, const __nv_bfloat16* __restrict__ b_ptr) {
    uint4 a0 = *reinterpret_cast<const uint4*>(a_ptr);
    uint4 a1 = *reinterpret_cast<const uint4*>(a_ptr + 8);
    uint4 b0 = *reinterpret_cast<const uint4*>(b_ptr);
    uint4 b1 = *reinterpret_cast<const uint4*>(b_ptr + 8);
    const __nv_bfloat162* ap0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const __nv_bfloat162* ap1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
    const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
    const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
    __nv_bfloat162 acc0 = __hmul2(ap0[0], bp0[0]);
    __nv_bfloat162 acc1 = __hmul2(ap0[1], bp0[1]);
    acc0 = __hfma2(ap0[2], bp0[2], acc0);
    acc1 = __hfma2(ap0[3], bp0[3], acc1);
    acc0 = __hfma2(ap1[0], bp1[0], acc0);
    acc1 = __hfma2(ap1[1], bp1[1], acc1);
    acc0 = __hfma2(ap1[2], bp1[2], acc0);
    acc1 = __hfma2(ap1[3], bp1[3], acc1);
    float2 f0 = __bfloat1622float2(acc0);
    float2 f1 = __bfloat1622float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void fa2_store_gated_mxfp8(
    const float o_acc[16][4], int row_off, float inv_l,
    const __nv_bfloat16* g_row, __nv_bfloat16* o_row,
    uint8_t* out_fp8, uint8_t* out_scale_swiz,
    int row, int T, int M_pad, int n_heads, int h, int lane, int tid)
{
    int bl = lane & ~3;
    unsigned gmask = 0xfu << bl;
    int K_s = n_heads * 4;
    if (out_fp8) {
        if (row < T) {
            #pragma unroll
            for (int cg = 0; cg < 4; ++cg) {
                float y[8];
                float bmax = 0.0f;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int c = cg * 4 + sub;
                    int d0 = c * 8 + tid * 2;
                    float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row + d0));
                    float sig0 = 1.0f / (1.0f + __expf(-gv.x));
                    float sig1 = 1.0f / (1.0f + __expf(-gv.y));
                    float v0 = o_acc[c][row_off] * inv_l * sig0;
                    float v1 = o_acc[c][row_off + 1] * inv_l * sig1;
                    y[2 * sub + 0] = v0;
                    y[2 * sub + 1] = v1;
                    bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
                    if (o_row) {
                        *reinterpret_cast<__nv_bfloat162*>(o_row + d0) = __floats2bfloat162_rn(v0, v1);
                    }
                }
                bmax = fmaxf(bmax, __shfl_xor_sync(gmask, bmax, 1));
                bmax = fmaxf(bmax, __shfl_xor_sync(gmask, bmax, 2));
                uint8_t s_u8 = 127u;
                float inv_s = 0.0f;
                mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
                uint32_t q01 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[0] * inv_s, y[1] * inv_s), __NV_SATFINITE, __NV_E4M3)
                             | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[2] * inv_s, y[3] * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q23 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[4] * inv_s, y[5] * inv_s), __NV_SATFINITE, __NV_E4M3)
                             | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[6] * inv_s, y[7] * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t a0 = __shfl_sync(gmask, q01, bl + 0);
                uint32_t a1 = __shfl_sync(gmask, q01, bl + 1);
                uint32_t a2 = __shfl_sync(gmask, q01, bl + 2);
                uint32_t a3 = __shfl_sync(gmask, q01, bl + 3);
                uint32_t b0 = __shfl_sync(gmask, q23, bl + 0);
                uint32_t b1 = __shfl_sync(gmask, q23, bl + 1);
                uint32_t b2 = __shfl_sync(gmask, q23, bl + 2);
                uint32_t b3 = __shfl_sync(gmask, q23, bl + 3);
                uint32_t c0 = (tid < 2) ? a0 : b0;
                uint32_t c1 = (tid < 2) ? a1 : b1;
                uint32_t c2 = (tid < 2) ? a2 : b2;
                uint32_t c3 = (tid < 2) ? a3 : b3;
                int sh = (tid & 1) ? 16 : 0;
                uint32_t w0 = ((c0 >> sh) & 0xffffu) | (((c1 >> sh) & 0xffffu) << 16);
                uint32_t w1 = ((c2 >> sh) & 0xffffu) | (((c3 >> sh) & 0xffffu) << 16);
                reinterpret_cast<uint2*>(out_fp8 + ((int64_t)row * n_heads + h) * 128 + cg * 32)[tid] = make_uint2(w0, w1);
                if (tid == 0) out_scale_swiz[nvfp4_swizzle_idx(row, h * 4 + cg, K_s)] = s_u8;
            }
        } else if (row < M_pad) {
            #pragma unroll
            for (int cg = 0; cg < 4; ++cg) {
                reinterpret_cast<uint2*>(out_fp8 + ((int64_t)row * n_heads + h) * 128 + cg * 32)[tid] = make_uint2(0, 0);
                if (tid == 0) out_scale_swiz[nvfp4_swizzle_idx(row, h * 4 + cg, K_s)] = 127u;
            }
        }
    } else if (o_row) {
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            int d0 = c * 8 + tid * 2;
            float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row + d0));
            float sig0 = 1.0f / (1.0f + __expf(-gv.x));
            float sig1 = 1.0f / (1.0f + __expf(-gv.y));
            *reinterpret_cast<__nv_bfloat162*>(o_row + d0) =
                __floats2bfloat162_rn(o_acc[c][row_off] * inv_l * sig0, o_acc[c][row_off + 1] * inv_l * sig1);
        }
    }
}

template <bool HAS_FP8_KV>
__global__ void __launch_bounds__(384, 1) attn_prefill_fa2_gqa3_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table,
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ rel_proj,
    int qrgs_stride,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale_swiz)
{
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sm_K_buf = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sm_V_buf = sm_K_buf + 2 * 64 * 128;
    __nv_bfloat16* sm_rel_proj = sm_V_buf + 2 * 64 * 128;
    __nv_bfloat16* sm_rel_out = sm_rel_proj + 128 * 16;
    float* sm_k_scale = reinterpret_cast<float*>(sm_rel_out + 12 * 16 * 80);
    float* sm_v_scale = sm_k_scale + 64;

    int kv_h = blockIdx.y;
    int q_blk_base = (gridDim.x - 1 - blockIdx.x) * 64;
    int tid_blk = threadIdx.x;
    int wid = tid_blk >> 5;
    int lane = tid_blk & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int qt = wid / 3;
    int g = wid - qt * 3;
    int t_blk = q_blk_base + qt * 16;
    int h = kv_h * 3 + g;
    int t0 = t_blk + group_id;
    int t1 = t0 + 8;
    int kv_stride = n_kv_heads * 128;
    int64_t q_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * 128;
    int64_t r_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * 16;
    int64_t s_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads;

    int sp = d_pos ? *d_pos : start_pos;
    int blk_k_start = is_local ? max(0, sp + q_blk_base - window_size + 1) : 0;
    int blk_k_end = sp + min(T, q_blk_base + 64);

    uint32_t q_reg[8][4];
    const __nv_bfloat16* q_row0 = (t0 < T) ? (Q + (int64_t)t0 * q_row_stride + (int64_t)h * 128) : nullptr;
    const __nv_bfloat16* q_row1 = (t1 < T) ? (Q + (int64_t)t1 * q_row_stride + (int64_t)h * 128) : nullptr;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int kc = k * 16 + tid * 2;
        q_reg[k][0] = q_row0 ? *reinterpret_cast<const uint32_t*>(q_row0 + kc) : 0u;
        q_reg[k][1] = q_row1 ? *reinterpret_cast<const uint32_t*>(q_row1 + kc) : 0u;
        q_reg[k][2] = q_row0 ? *reinterpret_cast<const uint32_t*>(q_row0 + kc + 8) : 0u;
        q_reg[k][3] = q_row1 ? *reinterpret_cast<const uint32_t*>(q_row1 + kc + 8) : 0u;
    }

    uint32_t r_reg[4] = {0u, 0u, 0u, 0u};
    if (R && rel_proj) {
        const __nv_bfloat16* r_row0 = (t0 < T) ? (R + (int64_t)t0 * r_row_stride + (int64_t)h * 16) : nullptr;
        const __nv_bfloat16* r_row1 = (t1 < T) ? (R + (int64_t)t1 * r_row_stride + (int64_t)h * 16) : nullptr;
        int rc = tid * 2;
        r_reg[0] = r_row0 ? *reinterpret_cast<const uint32_t*>(r_row0 + rc) : 0u;
        r_reg[1] = r_row1 ? *reinterpret_cast<const uint32_t*>(r_row1 + rc) : 0u;
        r_reg[2] = r_row0 ? *reinterpret_cast<const uint32_t*>(r_row0 + rc + 8) : 0u;
        r_reg[3] = r_row1 ? *reinterpret_cast<const uint32_t*>(r_row1 + rc + 8) : 0u;
    }

    float o_acc[16][4];
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        o_acc[c][0] = 0.0f;
        o_acc[c][1] = 0.0f;
        o_acc[c][2] = 0.0f;
        o_acc[c][3] = 0.0f;
    }

    const float log2e = 1.4426950408889634f;
    float m0 = (t0 < T) ? (__bfloat162float(sinks[(int64_t)t0 * s_row_stride + h]) * log2e) : -1e30f;
    float m1 = (t1 < T) ? (__bfloat162float(sinks[(int64_t)t1 * s_row_stride + h]) * log2e) : -1e30f;
    float l0 = 1.0f;
    float l1 = 1.0f;
    const float inv_sqrt_d = rsqrtf(128.0f) * log2e;

    auto issue_bf16_tile = [&](int st, int kb_t, int k_len_t) {
        __nv_bfloat16* sk = sm_K_buf + st * (64 * 128);
        __nv_bfloat16* sv = sm_V_buf + st * (64 * 128);
        for (int idx = tid_blk; idx < 64 * 16; idx += 384) {
            int bk = idx >> 4;
            int d8 = idx & 15;
            int swz_d8 = d8 ^ (bk & 7);
            __nv_bfloat16* kdst = sk + bk * 128 + (swz_d8 << 3);
            __nv_bfloat16* vdst = sv + bk * 128 + (swz_d8 << 3);
            if (bk < k_len_t) {
                int kp = kb_t + bk;
                int64_t slot = is_local ? (int64_t)(kp < cache_cap ? kp : (kp % cache_cap)) : paged_kv_pos(block_table, kp);
                const __nv_bfloat16* ks = k_cache + slot * kv_stride + kv_h * 128 + (d8 << 3);
                const __nv_bfloat16* vs = v_cache + slot * kv_stride + kv_h * 128 + (d8 << 3);
                cp_async_cg_16(kdst, ks);
                cp_async_cg_16(vdst, vs);
            } else {
                *reinterpret_cast<uint4*>(kdst) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(vdst) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    int num_tiles = (blk_k_end > blk_k_start) ? ((blk_k_end - blk_k_start + 63) >> 6) : 0;
    if constexpr (!HAS_FP8_KV) {
        if (num_tiles > 0) {
            issue_bf16_tile(0, blk_k_start, min(64, blk_k_end - blk_k_start));
        }
    }

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        int kb = blk_k_start + (tile_idx << 6);
        int k_len = min(64, blk_k_end - kb);
        __nv_bfloat16* sm_K;
        __nv_bfloat16* sm_V;

        if constexpr (!HAS_FP8_KV) {
            int cur = tile_idx & 1;
            sm_K = sm_K_buf + cur * (64 * 128);
            sm_V = sm_V_buf + cur * (64 * 128);
            if (tile_idx + 1 < num_tiles) {
                int kb_nxt = kb + 64;
                issue_bf16_tile(cur ^ 1, kb_nxt, min(64, blk_k_end - kb_nxt));
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
        } else {
            sm_K = sm_K_buf;
            sm_V = sm_V_buf;
            if (tid_blk < 64) {
                int bk = tid_blk;
                if (bk < k_len) {
                    int kp = kb + bk;
                    int64_t slot = is_local ? (int64_t)(kp < cache_cap ? kp : (kp % cache_cap)) : paged_kv_pos(block_table, kp);
                    int64_t sc_idx = slot * n_kv_heads + kv_h;
                    sm_k_scale[bk] = inv_sqrt_d * k_scale_fp8[sc_idx];
                    sm_v_scale[bk] = v_cache_fp8 ? v_scale_fp8[sc_idx] : 1.0f;
                } else {
                    sm_k_scale[bk] = 0.0f;
                    sm_v_scale[bk] = 0.0f;
                }
            }
            for (int idx = tid_blk; idx < 64 * 16; idx += 384) {
                int bk = idx >> 4;
                int d8 = idx & 15;
                int swz_d8 = d8 ^ (bk & 7);
                if (bk < k_len) {
                    int kp = kb + bk;
                    int64_t slot = is_local ? (int64_t)(kp < cache_cap ? kp : (kp % cache_cap)) : paged_kv_pos(block_table, kp);
                    int64_t sc_idx = slot * n_kv_heads + kv_h;
                    uint2 ku = reinterpret_cast<const uint2*>(k_cache_fp8 + sc_idx * 128)[d8];
                    const __nv_fp8x2_storage_t* kp2 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&ku);
                    __nv_bfloat162* kdst2 = reinterpret_cast<__nv_bfloat162*>(sm_K + bk * 128 + (swz_d8 << 3));
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2(kp2[p], __NV_E4M3);
                        float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
                        kdst2[p] = __floats2bfloat162_rn(kf.x, kf.y);
                    }
                    uint2 vu = reinterpret_cast<const uint2*>(v_cache_fp8 + sc_idx * 128)[d8];
                    const __nv_fp8x2_storage_t* vp2 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&vu);
                    __nv_bfloat162* vdst2 = reinterpret_cast<__nv_bfloat162*>(sm_V + bk * 128 + (swz_d8 << 3));
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(vp2[p], __NV_E4M3);
                        float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
                        vdst2[p] = __floats2bfloat162_rn(vf.x, vf.y);
                    }
                } else {
                    uint4 z = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(sm_K + bk * 128)[swz_d8] = z;
                    reinterpret_cast<uint4*>(sm_V + bk * 128)[swz_d8] = z;
                }
            }
        }

        int d_min = (sp + q_blk_base) - (kb + 63);
        int d_max = (sp + q_blk_base + 63) - kb;
        bool blk_has_rel = (R && rel_proj) && (d_max >= 0) && (d_min < rel_extent);
        if (blk_has_rel) {
            for (int idx = tid_blk; idx < 16 * 128; idx += 384) {
                int rk = idx >> 7;
                int c = idx & 127;
                int dist = d_min + c;
                sm_rel_proj[c * 16 + rk] = (dist >= 0 && dist < rel_extent)
                    ? rel_proj[(int64_t)rk * rel_extent + dist]
                    : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        float s_reg[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            s_reg[n][0] = 0.0f;
            s_reg[n][1] = 0.0f;
            s_reg[n][2] = 0.0f;
            s_reg[n][3] = 0.0f;
        }
        {
            int mat = lane >> 3;
            int sub_r = lane & 7;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int k_col8 = k * 2 + (mat & 1);
                #pragma unroll
                for (int ng = 0; ng < 4; ++ng) {
                    int k_row = (ng * 2 + (mat >> 1)) * 8 + sub_r;
                    uint32_t kb0[2], kb1[2];
                    ldmatrix_x4(kb0[0], kb0[1], kb1[0], kb1[1], sm_K + k_row * 128 + ((k_col8 ^ (k_row & 7)) << 3));
                    mma_m16n8k16_bf16(s_reg[ng * 2], q_reg[k], kb0, s_reg[ng * 2]);
                    mma_m16n8k16_bf16(s_reg[ng * 2 + 1], q_reg[k], kb1, s_reg[ng * 2 + 1]);
                }
            }
        }

        bool full_valid = (k_len == 64) && (t_blk + 15 < T) &&
                          (sp + t_blk >= kb + 63) &&
                          (!is_local || kb >= sp + t_blk + 15 - window_size + 1);
        float rm0 = -1e30f;
        float rm1 = -1e30f;
        uint32_t vmask0 = 0xffffffffu, vmask1 = 0xffffffffu;

        __nv_bfloat16* w_rel_out = sm_rel_out + wid * (16 * 80);
        if (blk_has_rel) {
            int c_base_w = qt * 16;
            int mat = lane >> 3;
            int sub_r = lane & 7;
            int b_col = (mat & 1) << 3;
            #pragma unroll
            for (int j16 = 0; j16 < 5; ++j16) {
                int b_row = c_base_w + (j16 * 2 + (mat >> 1)) * 8 + sub_r;
                uint32_t rb0[2], rb1[2];
                ldmatrix_x4(rb0[0], rb0[1], rb1[0], rb1[1], sm_rel_proj + b_row * 16 + b_col);
                float ro0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ro1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_m16n8k16_bf16(ro0, r_reg, rb0, ro0);
                mma_m16n8k16_bf16(ro1, r_reg, rb1, ro1);
                int oc0 = j16 * 16 + tid * 2;
                int oc1 = oc0 + 8;
                *reinterpret_cast<__nv_bfloat162*>(w_rel_out + group_id * 80 + oc0) =
                    __floats2bfloat162_rn(ro0[0] * log2e, ro0[1] * log2e);
                *reinterpret_cast<__nv_bfloat162*>(w_rel_out + (group_id + 8) * 80 + oc0) =
                    __floats2bfloat162_rn(ro0[2] * log2e, ro0[3] * log2e);
                *reinterpret_cast<__nv_bfloat162*>(w_rel_out + group_id * 80 + oc1) =
                    __floats2bfloat162_rn(ro1[0] * log2e, ro1[1] * log2e);
                *reinterpret_cast<__nv_bfloat162*>(w_rel_out + (group_id + 8) * 80 + oc1) =
                    __floats2bfloat162_rn(ro1[2] * log2e, ro1[3] * log2e);
            }
            __syncwarp();
        }

        if (full_valid && !rel_logits) {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int c0 = n * 8 + tid * 2;
                float ks0 = HAS_FP8_KV ? sm_k_scale[c0] : inv_sqrt_d;
                float ks1 = HAS_FP8_KV ? sm_k_scale[c0 + 1] : inv_sqrt_d;
                s_reg[n][0] *= ks0;
                s_reg[n][1] *= ks1;
                s_reg[n][2] *= ks0;
                s_reg[n][3] *= ks1;
                if (blk_has_rel) {
                    int j0 = group_id + 63 - c0;
                    int j1 = j0 + 8;
                    s_reg[n][0] += __bfloat162float(w_rel_out[group_id * 80 + j0]);
                    s_reg[n][1] += __bfloat162float(w_rel_out[group_id * 80 + j0 - 1]);
                    s_reg[n][2] += __bfloat162float(w_rel_out[(group_id + 8) * 80 + j1]);
                    s_reg[n][3] += __bfloat162float(w_rel_out[(group_id + 8) * 80 + j1 - 1]);
                }
                rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
        } else {
            int q_pos0 = sp + t0;
            int q_pos1 = sp + t1;
            int my_k_start0 = is_local ? max(0, q_pos0 - window_size + 1) : 0;
            int my_k_start1 = is_local ? max(0, q_pos1 - window_size + 1) : 0;
            vmask0 = 0u;
            vmask1 = 0u;

            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int c0 = n * 8 + tid * 2;
                int c1 = c0 + 1;
                float ks0 = HAS_FP8_KV ? sm_k_scale[c0] : inv_sqrt_d;
                float ks1 = HAS_FP8_KV ? sm_k_scale[c1] : inv_sqrt_d;
                s_reg[n][0] *= ks0;
                s_reg[n][1] *= ks1;
                s_reg[n][2] *= ks0;
                s_reg[n][3] *= ks1;

                int kp0 = kb + c0;
                int kp1 = kb + c1;
                bool v00 = full_valid || (t0 < T && c0 < k_len && kp0 >= my_k_start0 && kp0 <= q_pos0);
                bool v01 = full_valid || (t0 < T && c1 < k_len && kp1 >= my_k_start0 && kp1 <= q_pos0);
                bool v10 = full_valid || (t1 < T && c0 < k_len && kp0 >= my_k_start1 && kp0 <= q_pos1);
                bool v11 = full_valid || (t1 < T && c1 < k_len && kp1 >= my_k_start1 && kp1 <= q_pos1);

                if (blk_has_rel) {
                    int j0 = group_id + 63 - c0;
                    int j1 = j0 + 8;
                    s_reg[n][0] += __bfloat162float(w_rel_out[group_id * 80 + j0]);
                    s_reg[n][1] += __bfloat162float(w_rel_out[group_id * 80 + j0 - 1]);
                    s_reg[n][2] += __bfloat162float(w_rel_out[(group_id + 8) * 80 + j1]);
                    s_reg[n][3] += __bfloat162float(w_rel_out[(group_id + 8) * 80 + j1 - 1]);
                } else if (rel_logits) {
                    if (t0 < T) {
                        const __nv_bfloat16* rel_row0 = rel_logits + ((int64_t)t0 * n_heads + h) * rel_extent;
                        int d00 = q_pos0 - kp0, d01 = q_pos0 - kp1;
                        if (v00 && d00 >= 0 && d00 < rel_extent) s_reg[n][0] += __bfloat162float(rel_row0[d00]) * log2e;
                        if (v01 && d01 >= 0 && d01 < rel_extent) s_reg[n][1] += __bfloat162float(rel_row0[d01]) * log2e;
                    }
                    if (t1 < T) {
                        const __nv_bfloat16* rel_row1 = rel_logits + ((int64_t)t1 * n_heads + h) * rel_extent;
                        int d10 = q_pos1 - kp0, d11 = q_pos1 - kp1;
                        if (v10 && d10 >= 0 && d10 < rel_extent) s_reg[n][2] += __bfloat162float(rel_row1[d10]) * log2e;
                        if (v11 && d11 >= 0 && d11 < rel_extent) s_reg[n][3] += __bfloat162float(rel_row1[d11]) * log2e;
                    }
                }

                if (!v00) s_reg[n][0] = -1e30f; else vmask0 |= (1u << (2 * n));
                if (!v01) s_reg[n][1] = -1e30f; else vmask0 |= (1u << (2 * n + 1));
                if (!v10) s_reg[n][2] = -1e30f; else vmask1 |= (1u << (2 * n));
                if (!v11) s_reg[n][3] = -1e30f; else vmask1 |= (1u << (2 * n + 1));

                rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
        }

        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

        bool skip_tile = __all_sync(0xffffffff, (t0 >= T || rm0 < m0 - 14.0f) && (t1 >= T || rm1 < m1 - 14.0f));
        if (!skip_tile) {
            float m0_new = fmaxf(m0, rm0);
            float m1_new = fmaxf(m1, rm1);
            float alpha0 = exp2f(m0 - m0_new);
            float alpha1 = exp2f(m1 - m1_new);

            if (m0_new > m0) {
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    o_acc[c][0] *= alpha0;
                    o_acc[c][1] *= alpha0;
                }
            }
            if (m1_new > m1) {
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    o_acc[c][2] *= alpha1;
                    o_acc[c][3] *= alpha1;
                }
            }

            float ps0 = 0.0f, ps1 = 0.0f;
            uint32_t p_reg[4][4];
            if (full_valid) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int n0 = 2 * j;
                    int n1 = n0 + 1;
                    int c00 = n0 * 8 + tid * 2;
                    int c01 = c00 + 1;
                    int c10 = n1 * 8 + tid * 2;
                    int c11 = c10 + 1;
                    float vs00 = HAS_FP8_KV ? sm_v_scale[c00] : 1.0f;
                    float vs01 = HAS_FP8_KV ? sm_v_scale[c01] : 1.0f;
                    float vs10 = HAS_FP8_KV ? sm_v_scale[c10] : 1.0f;
                    float vs11 = HAS_FP8_KV ? sm_v_scale[c11] : 1.0f;

                    float p00 = exp2f(s_reg[n0][0] - m0_new);
                    float p01 = exp2f(s_reg[n0][1] - m0_new);
                    float p02 = exp2f(s_reg[n0][2] - m1_new);
                    float p03 = exp2f(s_reg[n0][3] - m1_new);

                    float p10 = exp2f(s_reg[n1][0] - m0_new);
                    float p11 = exp2f(s_reg[n1][1] - m0_new);
                    float p12 = exp2f(s_reg[n1][2] - m1_new);
                    float p13 = exp2f(s_reg[n1][3] - m1_new);

                    ps0 += (p00 + p01) + (p10 + p11);
                    ps1 += (p02 + p03) + (p12 + p13);

                    p_reg[j][0] = pack_bf16x2(p00 * vs00, p01 * vs01);
                    p_reg[j][1] = pack_bf16x2(p02 * vs00, p03 * vs01);
                    p_reg[j][2] = pack_bf16x2(p10 * vs10, p11 * vs11);
                    p_reg[j][3] = pack_bf16x2(p12 * vs10, p13 * vs11);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int n0 = 2 * j;
                    int n1 = n0 + 1;
                    int c00 = n0 * 8 + tid * 2;
                    int c01 = c00 + 1;
                    int c10 = n1 * 8 + tid * 2;
                    int c11 = c10 + 1;
                    float vs00 = HAS_FP8_KV ? sm_v_scale[c00] : 1.0f;
                    float vs01 = HAS_FP8_KV ? sm_v_scale[c01] : 1.0f;
                    float vs10 = HAS_FP8_KV ? sm_v_scale[c10] : 1.0f;
                    float vs11 = HAS_FP8_KV ? sm_v_scale[c11] : 1.0f;

                    float p00 = (vmask0 & (1u << (2 * n0)))     ? exp2f(s_reg[n0][0] - m0_new) : 0.0f;
                    float p01 = (vmask0 & (1u << (2 * n0 + 1))) ? exp2f(s_reg[n0][1] - m0_new) : 0.0f;
                    float p02 = (vmask1 & (1u << (2 * n0)))     ? exp2f(s_reg[n0][2] - m1_new) : 0.0f;
                    float p03 = (vmask1 & (1u << (2 * n0 + 1))) ? exp2f(s_reg[n0][3] - m1_new) : 0.0f;

                    float p10 = (vmask0 & (1u << (2 * n1)))     ? exp2f(s_reg[n1][0] - m0_new) : 0.0f;
                    float p11 = (vmask0 & (1u << (2 * n1 + 1))) ? exp2f(s_reg[n1][1] - m0_new) : 0.0f;
                    float p12 = (vmask1 & (1u << (2 * n1)))     ? exp2f(s_reg[n1][2] - m1_new) : 0.0f;
                    float p13 = (vmask1 & (1u << (2 * n1 + 1))) ? exp2f(s_reg[n1][3] - m1_new) : 0.0f;

                    ps0 += (p00 + p01) + (p10 + p11);
                    ps1 += (p02 + p03) + (p12 + p13);

                    p_reg[j][0] = pack_bf16x2(p00 * vs00, p01 * vs01);
                    p_reg[j][1] = pack_bf16x2(p02 * vs00, p03 * vs01);
                    p_reg[j][2] = pack_bf16x2(p10 * vs10, p11 * vs11);
                    p_reg[j][3] = pack_bf16x2(p12 * vs10, p13 * vs11);
                }
            }

            ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);

            l0 = l0 * alpha0 + ps0;
            l1 = l1 * alpha1 + ps1;
            m0 = m0_new;
            m1 = m1_new;

            int mat = lane >> 3;
            int sub_r = lane & 7;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int v_row = j * 16 + ((mat & 1) << 3) + sub_r;
                #pragma unroll
                for (int cg = 0; cg < 8; ++cg) {
                    int v_col8 = cg * 2 + (mat >> 1);
                    uint32_t vb0[2], vb1[2];
                    ldmatrix_x4_trans(vb0[0], vb0[1], vb1[0], vb1[1], sm_V + v_row * 128 + ((v_col8 ^ (v_row & 7)) << 3));
                    mma_m16n8k16_bf16(o_acc[cg * 2], p_reg[j], vb0, o_acc[cg * 2]);
                    mma_m16n8k16_bf16(o_acc[cg * 2 + 1], p_reg[j], vb1, o_acc[cg * 2 + 1]);
                }
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / l0;
    float inv_l1 = 1.0f / l1;
    int M_pad = ((T + 15) / 16) * 16;
    const __nv_bfloat16* g_row0 = (t0 < T) ? (gate + (int64_t)t0 * q_row_stride + (int64_t)h * 128) : nullptr;
    const __nv_bfloat16* g_row1 = (t1 < T) ? (gate + (int64_t)t1 * q_row_stride + (int64_t)h * 128) : nullptr;
    __nv_bfloat16* o_row0 = (out && t0 < T) ? (out + ((int64_t)t0 * n_heads + h) * 128) : nullptr;
    __nv_bfloat16* o_row1 = (out && t1 < T) ? (out + ((int64_t)t1 * n_heads + h) * 128) : nullptr;

    fa2_store_gated_mxfp8(o_acc, 0, inv_l0, g_row0, o_row0, out_fp8, out_scale_swiz, t0, T, M_pad, n_heads, h, lane, tid);
    fa2_store_gated_mxfp8(o_acc, 2, inv_l1, g_row1, o_row1, out_fp8, out_scale_swiz, t1, T, M_pad, n_heads, h, lane, tid);
}

__global__ void __launch_bounds__(384, 1) attn_prefill_fa2_fp8_gqa3_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table,
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ rel_proj,
    int qrgs_stride,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale_swiz)
{
    extern __shared__ uint8_t smem_raw[];
    uint8_t* sm_K_buf = smem_raw;
    uint8_t* sm_V_raw_buf = sm_K_buf + 2 * 64 * 128;
    uint8_t* sm_V_T = sm_V_raw_buf + 2 * 64 * 128;
    __nv_bfloat16* sm_R = reinterpret_cast<__nv_bfloat16*>(sm_V_T + 128 * 64);
    __nv_bfloat16* sm_rel_proj = sm_R + 12 * 16 * 16;
    float* sm_k_scale_buf = reinterpret_cast<float*>(sm_rel_proj + 16 * 128);
    float* sm_v_scale_buf = sm_k_scale_buf + 2 * 64;
    uint8_t* sm_Q = reinterpret_cast<uint8_t*>(sm_v_scale_buf + 2 * 64);

    int kv_h = blockIdx.y;
    int q_blk_base = (gridDim.x - 1 - blockIdx.x) * 64;
    int tid_blk = threadIdx.x;
    int wid = tid_blk >> 5;
    int lane = tid_blk & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int base_lane = lane & ~3;
    int qt = wid / 3;
    int g = wid - qt * 3;
    int t_blk = q_blk_base + qt * 16;
    int h = kv_h * 3 + g;
    int t0 = t_blk + group_id;
    int t1 = t0 + 8;
    int64_t q_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * 128;
    int64_t r_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * 16;
    int64_t s_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads;

    int sp = d_pos ? *d_pos : start_pos;
    int blk_k_end = sp + min(T, q_blk_base + 64);

    const __nv_bfloat16* q_row0 = (t0 < T) ? (Q + (int64_t)t0 * q_row_stride + (int64_t)h * 128) : nullptr;
    const __nv_bfloat16* q_row1 = (t1 < T) ? (Q + (int64_t)t1 * q_row_stride + (int64_t)h * 128) : nullptr;
    float amax0 = 0.0f, amax1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int kc0 = k * 32 + tid * 4;
        int kc1 = kc0 + 16;
        if (q_row0) {
            uint2 v0 = *reinterpret_cast<const uint2*>(q_row0 + kc0);
            uint2 v1 = *reinterpret_cast<const uint2*>(q_row0 + kc1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f0 = __bfloat1622float2(p0[0]), f1 = __bfloat1622float2(p0[1]);
            float2 f2 = __bfloat1622float2(p1[0]), f3 = __bfloat1622float2(p1[1]);
            amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
        if (q_row1) {
            uint2 v0 = *reinterpret_cast<const uint2*>(q_row1 + kc0);
            uint2 v1 = *reinterpret_cast<const uint2*>(q_row1 + kc1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f0 = __bfloat1622float2(p0[0]), f1 = __bfloat1622float2(p0[1]);
            float2 f2 = __bfloat1622float2(p1[0]), f3 = __bfloat1622float2(p1[1]);
            amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    }
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 1));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 2));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 2));
    float q_scale0 = fmaxf(amax0 / 448.0f, 1e-6f);
    float q_scale1 = fmaxf(amax1 / 448.0f, 1e-6f);
    float inv_qs0 = 1.0f / q_scale0;
    float inv_qs1 = 1.0f / q_scale1;

    uint8_t* sm_Q_w = sm_Q + wid * (16 * 128);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int kc0 = k * 32 + tid * 4;
        int kc1 = kc0 + 16;
        uint32_t q0 = 0u, q2 = 0u, q1 = 0u, q3 = 0u;
        if (q_row0) {
            uint2 v0 = *reinterpret_cast<const uint2*>(q_row0 + kc0);
            uint2 v1 = *reinterpret_cast<const uint2*>(q_row0 + kc1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f0 = __bfloat1622float2(p0[0]), f1 = __bfloat1622float2(p0[1]);
            float2 f2 = __bfloat1622float2(p1[0]), f3 = __bfloat1622float2(p1[1]);
            q0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_qs0, f0.y * inv_qs0), __NV_SATFINITE, __NV_E4M3)
               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_qs0, f1.y * inv_qs0), __NV_SATFINITE, __NV_E4M3) << 16);
            q2 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_qs0, f2.y * inv_qs0), __NV_SATFINITE, __NV_E4M3)
               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_qs0, f3.y * inv_qs0), __NV_SATFINITE, __NV_E4M3) << 16);
        }
        if (q_row1) {
            uint2 v0 = *reinterpret_cast<const uint2*>(q_row1 + kc0);
            uint2 v1 = *reinterpret_cast<const uint2*>(q_row1 + kc1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f0 = __bfloat1622float2(p0[0]), f1 = __bfloat1622float2(p0[1]);
            float2 f2 = __bfloat1622float2(p1[0]), f3 = __bfloat1622float2(p1[1]);
            q1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_qs1, f0.y * inv_qs1), __NV_SATFINITE, __NV_E4M3)
               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_qs1, f1.y * inv_qs1), __NV_SATFINITE, __NV_E4M3) << 16);
            q3 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_qs1, f2.y * inv_qs1), __NV_SATFINITE, __NV_E4M3)
               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_qs1, f3.y * inv_qs1), __NV_SATFINITE, __NV_E4M3) << 16);
        }
        int sc0 = ((k * 2) ^ (group_id & 7)) << 4;
        int sc1 = ((k * 2 + 1) ^ (group_id & 7)) << 4;
        *reinterpret_cast<uint32_t*>(sm_Q_w + group_id * 128 + sc0 + tid * 4) = q0;
        *reinterpret_cast<uint32_t*>(sm_Q_w + group_id * 128 + sc1 + tid * 4) = q2;
        *reinterpret_cast<uint32_t*>(sm_Q_w + (group_id + 8) * 128 + sc0 + tid * 4) = q1;
        *reinterpret_cast<uint32_t*>(sm_Q_w + (group_id + 8) * 128 + sc1 + tid * 4) = q3;
    }
    __syncwarp();
    const float inv_sqrt_d_log2e = rsqrtf(128.0f) * 1.4426950408889634f;
    q_scale0 *= inv_sqrt_d_log2e;
    q_scale1 *= inv_sqrt_d_log2e;

    if (R && rel_proj) {
        int r_row = lane >> 1;
        int r_half = lane & 1;
        int rt = t_blk + r_row;
        uint4 rv = (rt < T)
            ? reinterpret_cast<const uint4*>(R + (int64_t)rt * r_row_stride + (int64_t)h * 16)[r_half]
            : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(sm_R + (wid * 16 + r_row) * 16)[r_half] = rv;
    }

    float o_acc[16][4];
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        o_acc[c][0] = 0.0f; o_acc[c][1] = 0.0f; o_acc[c][2] = 0.0f; o_acc[c][3] = 0.0f;
    }

    const float log2e = 1.4426950408889634f;
    float m0 = (t0 < T) ? (__bfloat162float(sinks[(int64_t)t0 * s_row_stride + h]) * log2e) : -1e30f;
    float m1 = (t1 < T) ? (__bfloat162float(sinks[(int64_t)t1 * s_row_stride + h]) * log2e) : -1e30f;
    float l0 = 1.0f;
    float l1 = 1.0f;

    int num_tiles = (blk_k_end + 63) >> 6;
    if (num_tiles > 0) {
        int k_len0 = min(64, blk_k_end);
        int64_t page0 = (int64_t)block_table[0] * 64;
        if (tid_blk < 64) {
            int bk = tid_blk;
            if (bk < k_len0) {
                int64_t sc_idx = (page0 + bk) * n_kv_heads + kv_h;
                cp_async_ca_4(&sm_k_scale_buf[bk], k_scale_fp8 + sc_idx);
                cp_async_ca_4(&sm_v_scale_buf[bk], v_scale_fp8 + sc_idx);
            } else {
                sm_k_scale_buf[bk] = 0.0f;
                sm_v_scale_buf[bk] = 0.0f;
            }
        }
        for (int idx = tid_blk; idx < 64 * 8; idx += 384) {
            int bk = idx >> 3;
            int d16 = idx & 7;
            int swz_d16 = d16 ^ (bk & 7);
            uint8_t* kdst = sm_K_buf + bk * 128 + (swz_d16 << 4);
            uint8_t* vdst = sm_V_raw_buf + bk * 128 + (swz_d16 << 4);
            if (bk < k_len0) {
                int64_t sc_idx = (page0 + bk) * n_kv_heads + kv_h;
                cp_async_cg_16(kdst, k_cache_fp8 + sc_idx * 128 + (d16 << 4));
                cp_async_cg_16(vdst, v_cache_fp8 + sc_idx * 128 + (d16 << 4));
            } else {
                *reinterpret_cast<uint4*>(kdst) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(vdst) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    }

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        int kb = tile_idx << 6;
        int k_len = min(64, blk_k_end - kb);
        int cur = tile_idx & 1;
        int nxt = cur ^ 1;
        uint8_t* sm_K = sm_K_buf + cur * (64 * 128);
        uint8_t* sm_V_raw = sm_V_raw_buf + cur * (64 * 128);
        float* sm_k_scale = sm_k_scale_buf + cur * 64;
        float* sm_v_scale = sm_v_scale_buf + cur * 64;

        if (tile_idx + 1 < num_tiles) {
            int kb_nxt = kb + 64;
            int k_len_nxt = min(64, blk_k_end - kb_nxt);
            int64_t page_nxt = (int64_t)block_table[tile_idx + 1] * 64;
            uint8_t* sm_K_nxt = sm_K_buf + nxt * (64 * 128);
            uint8_t* sm_V_raw_nxt = sm_V_raw_buf + nxt * (64 * 128);
            float* sm_ks_nxt = sm_k_scale_buf + nxt * 64;
            float* sm_vs_nxt = sm_v_scale_buf + nxt * 64;
            if (tid_blk < 64) {
                int bk = tid_blk;
                if (bk < k_len_nxt) {
                    int64_t sc_idx = (page_nxt + bk) * n_kv_heads + kv_h;
                    cp_async_ca_4(&sm_ks_nxt[bk], k_scale_fp8 + sc_idx);
                    cp_async_ca_4(&sm_vs_nxt[bk], v_scale_fp8 + sc_idx);
                } else {
                    sm_ks_nxt[bk] = 0.0f;
                    sm_vs_nxt[bk] = 0.0f;
                }
            }
            for (int idx = tid_blk; idx < 64 * 8; idx += 384) {
                int bk = idx >> 3;
                int d16 = idx & 7;
                int swz_d16 = d16 ^ (bk & 7);
                uint8_t* kdst = sm_K_nxt + bk * 128 + (swz_d16 << 4);
                uint8_t* vdst = sm_V_raw_nxt + bk * 128 + (swz_d16 << 4);
                if (bk < k_len_nxt) {
                    int64_t sc_idx = (page_nxt + bk) * n_kv_heads + kv_h;
                    cp_async_cg_16(kdst, k_cache_fp8 + sc_idx * 128 + (d16 << 4));
                    cp_async_cg_16(vdst, v_cache_fp8 + sc_idx * 128 + (d16 << 4));
                } else {
                    *reinterpret_cast<uint4*>(kdst) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(vdst) = make_uint4(0, 0, 0, 0);
                }
            }
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        int d_min = (sp + q_blk_base) - (kb + 63);
        int d_max = (sp + q_blk_base + 63) - kb;
        bool blk_has_rel = (R && rel_proj) && (d_max >= 0) && (d_min < rel_extent);
        if (blk_has_rel) {
            for (int idx = tid_blk; idx < 16 * 128; idx += 384) {
                int rk = idx >> 7;
                int c = idx & 127;
                int dist = d_min + c;
                sm_rel_proj[c * 16 + rk] = (dist >= 0 && dist < rel_extent)
                    ? rel_proj[(int64_t)rk * rel_extent + dist]
                    : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        for (int idx = tid_blk; idx < 16 * 32; idx += 384) {
            int bk4 = idx >> 5;
            int d4 = idx & 31;
            int bk_base = bk4 << 2;
            int d_base = d4 << 2;
            int d16 = d4 >> 2;
            int d_sub4 = d4 & 3;
            uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 0) * 128 + ((d16 ^ ((bk_base + 0) & 7)) << 4) + (d_sub4 << 2));
            uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 1) * 128 + ((d16 ^ ((bk_base + 1) & 7)) << 4) + (d_sub4 << 2));
            uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 2) * 128 + ((d16 ^ ((bk_base + 2) & 7)) << 4) + (d_sub4 << 2));
            uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 3) * 128 + ((d16 ^ ((bk_base + 3) & 7)) << 4) + (d_sub4 << 2));
            uint32_t t0p = __byte_perm(v0, v1, 0x5140);
            uint32_t t1p = __byte_perm(v2, v3, 0x5140);
            uint32_t t2p = __byte_perm(v0, v1, 0x7362);
            uint32_t t3p = __byte_perm(v2, v3, 0x7362);
            uint32_t r0p = __byte_perm(t0p, t1p, 0x5410);
            uint32_t r1p = __byte_perm(t0p, t1p, 0x7632);
            uint32_t r2p = __byte_perm(t2p, t3p, 0x5410);
            uint32_t r3p = __byte_perm(t2p, t3p, 0x7632);
            int k16 = bk4 >> 2;
            int k_sub4 = bk4 & 3;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 0) * 64 + ((k16 ^ ((d_base + 0) & 3)) << 4) + (k_sub4 << 2)) = r0p;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 1) * 64 + ((k16 ^ ((d_base + 1) & 3)) << 4) + (k_sub4 << 2)) = r1p;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 2) * 64 + ((k16 ^ ((d_base + 2) & 3)) << 4) + (k_sub4 << 2)) = r2p;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 3) * 64 + ((k16 ^ ((d_base + 3) & 3)) << 4) + (k_sub4 << 2)) = r3p;
        }

        float s_reg[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            s_reg[n][0] = 0.0f; s_reg[n][1] = 0.0f; s_reg[n][2] = 0.0f; s_reg[n][3] = 0.0f;
        }
        {
            int mat = lane >> 3;
            int sub_r = lane & 7;
            int q_row = ((mat & 1) << 3) + sub_r;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int q_col16 = k * 2 + ((mat >= 2) ? 1 : 0);
                uint32_t qa[4];
                ldmatrix_x4(qa[0], qa[1], qa[2], qa[3], sm_Q_w + q_row * 128 + ((q_col16 ^ (q_row & 7)) << 4));
                int k_col16 = k * 2 + (mat & 1);
                #pragma unroll
                for (int ng = 0; ng < 4; ++ng) {
                    int k_row = (ng * 2 + (mat >> 1)) * 8 + sub_r;
                    uint32_t kb0[2], kb1[2];
                    ldmatrix_x4(kb0[0], kb0[1], kb1[0], kb1[1], sm_K + k_row * 128 + ((k_col16 ^ (k_row & 7)) << 4));
                    mma_m16n8k32_e4m3(s_reg[ng * 2], qa, kb0, s_reg[ng * 2]);
                    mma_m16n8k32_e4m3(s_reg[ng * 2 + 1], qa, kb1, s_reg[ng * 2 + 1]);
                }
            }
        }

        bool full_valid = (k_len == 64) && (t_blk + 15 < T) && (sp + t_blk >= kb + 63);
        float rm0 = -1e30f;
        float rm1 = -1e30f;
        uint32_t vmask0 = 0xffffffffu, vmask1 = 0xffffffffu;

        if (full_valid && !blk_has_rel && !rel_logits) {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int c0 = n * 8 + tid * 2;
                float ks0 = sm_k_scale[c0];
                float ks1 = sm_k_scale[c0 + 1];
                s_reg[n][0] *= (ks0 * q_scale0);
                s_reg[n][1] *= (ks1 * q_scale0);
                s_reg[n][2] *= (ks0 * q_scale1);
                s_reg[n][3] *= (ks1 * q_scale1);
                rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
        } else {
            int q_pos0 = sp + t0;
            int q_pos1 = sp + t1;
            const __nv_bfloat16* r0_sm = sm_R + (wid * 16 + group_id) * 16;
            const __nv_bfloat16* r1_sm = sm_R + (wid * 16 + group_id + 8) * 16;
            vmask0 = 0u;
            vmask1 = 0u;

            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int c0 = n * 8 + tid * 2;
                int c1 = c0 + 1;
                float ks0 = sm_k_scale[c0];
                float ks1 = sm_k_scale[c1];
                s_reg[n][0] *= (ks0 * q_scale0);
                s_reg[n][1] *= (ks1 * q_scale0);
                s_reg[n][2] *= (ks0 * q_scale1);
                s_reg[n][3] *= (ks1 * q_scale1);

                int kp0 = kb + c0;
                int kp1 = kb + c1;
                bool v00 = full_valid || (t0 < T && c0 < k_len && kp0 <= q_pos0);
                bool v01 = full_valid || (t0 < T && c1 < k_len && kp1 <= q_pos0);
                bool v10 = full_valid || (t1 < T && c0 < k_len && kp0 <= q_pos1);
                bool v11 = full_valid || (t1 < T && c1 < k_len && kp1 <= q_pos1);

                if (blk_has_rel) {
                    int d00 = q_pos0 - kp0, d01 = q_pos0 - kp1;
                    int d10 = q_pos1 - kp0, d11 = q_pos1 - kp1;
                    if (v00 && d00 >= 0 && d00 < rel_extent) {
                        s_reg[n][0] += dot16_bf16_ptr(r0_sm, sm_rel_proj + (d00 - d_min) * 16) * log2e;
                    }
                    if (v01 && d01 >= 0 && d01 < rel_extent) {
                        s_reg[n][1] += dot16_bf16_ptr(r0_sm, sm_rel_proj + (d01 - d_min) * 16) * log2e;
                    }
                    if (v10 && d10 >= 0 && d10 < rel_extent) {
                        s_reg[n][2] += dot16_bf16_ptr(r1_sm, sm_rel_proj + (d10 - d_min) * 16) * log2e;
                    }
                    if (v11 && d11 >= 0 && d11 < rel_extent) {
                        s_reg[n][3] += dot16_bf16_ptr(r1_sm, sm_rel_proj + (d11 - d_min) * 16) * log2e;
                    }
                } else if (rel_logits) {
                    if (t0 < T) {
                        const __nv_bfloat16* rel_row0 = rel_logits + ((int64_t)t0 * n_heads + h) * rel_extent;
                        int d00 = q_pos0 - kp0, d01 = q_pos0 - kp1;
                        if (v00 && d00 >= 0 && d00 < rel_extent) s_reg[n][0] += __bfloat162float(rel_row0[d00]) * log2e;
                        if (v01 && d01 >= 0 && d01 < rel_extent) s_reg[n][1] += __bfloat162float(rel_row0[d01]) * log2e;
                    }
                    if (t1 < T) {
                        const __nv_bfloat16* rel_row1 = rel_logits + ((int64_t)t1 * n_heads + h) * rel_extent;
                        int d10 = q_pos1 - kp0, d11 = q_pos1 - kp1;
                        if (v10 && d10 >= 0 && d10 < rel_extent) s_reg[n][2] += __bfloat162float(rel_row1[d10]) * log2e;
                        if (v11 && d11 >= 0 && d11 < rel_extent) s_reg[n][3] += __bfloat162float(rel_row1[d11]) * log2e;
                    }
                }

                if (!v00) s_reg[n][0] = -1e30f; else vmask0 |= (1u << (2 * n));
                if (!v01) s_reg[n][1] = -1e30f; else vmask0 |= (1u << (2 * n + 1));
                if (!v10) s_reg[n][2] = -1e30f; else vmask1 |= (1u << (2 * n));
                if (!v11) s_reg[n][3] = -1e30f; else vmask1 |= (1u << (2 * n + 1));

                rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
        }

        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

        bool skip_tile = __all_sync(0xffffffff, (t0 >= T || rm0 < m0 - 14.0f) && (t1 >= T || rm1 < m1 - 14.0f));
        float p_sc0 = 0.0f, p_sc1 = 0.0f;
        uint32_t p_reg[2][4];

        if (!skip_tile) {
            float tv = fmaxf(sm_v_scale[lane], sm_v_scale[lane + 32]);
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 1));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 2));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 4));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 8));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 16));
            float inv_tv448 = (tv > 0.0f) ? (448.0f / tv) : 0.0f;

            float m0_new = fmaxf(m0, rm0);
            float m1_new = fmaxf(m1, rm1);
            float alpha0 = exp2f(m0 - m0_new);
            float alpha1 = exp2f(m1 - m1_new);
            float scale_rm0 = (rm0 > -1e29f) ? exp2f(rm0 - m0_new) : 0.0f;
            float scale_rm1 = (rm1 > -1e29f) ? exp2f(rm1 - m1_new) : 0.0f;
            p_sc0 = scale_rm0 * (tv * (1.0f / 448.0f));
            p_sc1 = scale_rm1 * (tv * (1.0f / 448.0f));

            if (m0_new > m0) {
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    o_acc[c][0] *= alpha0;
                    o_acc[c][1] *= alpha0;
                }
            }
            if (m1_new > m1) {
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    o_acc[c][2] *= alpha1;
                    o_acc[c][3] *= alpha1;
                }
            }

            float ps0 = 0.0f, ps1 = 0.0f;
            if (full_valid) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    int c0 = n * 8 + tid * 2;
                    float vs0 = sm_v_scale[c0] * inv_tv448;
                    float vs1 = sm_v_scale[c0 + 1] * inv_tv448;
                    float p0 = exp2f(s_reg[n][0] - rm0);
                    float p1 = exp2f(s_reg[n][1] - rm0);
                    float p2 = exp2f(s_reg[n][2] - rm1);
                    float p3 = exp2f(s_reg[n][3] - rm1);
                    ps0 += p0 + p1;
                    ps1 += p2 + p3;
                    s_reg[n][0] = p0 * vs0;
                    s_reg[n][1] = p1 * vs1;
                    s_reg[n][2] = p2 * vs0;
                    s_reg[n][3] = p3 * vs1;
                }
            } else {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    int c0 = n * 8 + tid * 2;
                    float vs0 = sm_v_scale[c0] * inv_tv448;
                    float vs1 = sm_v_scale[c0 + 1] * inv_tv448;
                    float p0 = (vmask0 & (1u << (2 * n)))     ? exp2f(s_reg[n][0] - rm0) : 0.0f;
                    float p1 = (vmask0 & (1u << (2 * n + 1))) ? exp2f(s_reg[n][1] - rm0) : 0.0f;
                    float p2 = (vmask1 & (1u << (2 * n)))     ? exp2f(s_reg[n][2] - rm1) : 0.0f;
                    float p3 = (vmask1 & (1u << (2 * n + 1))) ? exp2f(s_reg[n][3] - rm1) : 0.0f;
                    ps0 += p0 + p1;
                    ps1 += p2 + p3;
                    s_reg[n][0] = p0 * vs0;
                    s_reg[n][1] = p1 * vs1;
                    s_reg[n][2] = p2 * vs0;
                    s_reg[n][3] = p3 * vs1;
                }
            }

            ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
            l0 = l0 * alpha0 + ps0 * scale_rm0;
            l1 = l1 * alpha1 + ps1 * scale_rm1;
            m0 = m0_new;
            m1 = m1_new;

            int src_l0 = base_lane + ((tid & 1) << 1);
            int src_l1 = src_l0 + 1;
            bool hi_half = (tid & 2) != 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int nb = j * 4;
                uint32_t q0_01 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 0][0], s_reg[nb + 0][1]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 1][0], s_reg[nb + 1][1]), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q1_01 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 0][2], s_reg[nb + 0][3]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 1][2], s_reg[nb + 1][3]), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q0_23 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 2][0], s_reg[nb + 2][1]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 3][0], s_reg[nb + 3][1]), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q1_23 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 2][2], s_reg[nb + 2][3]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 3][2], s_reg[nb + 3][3]), __NV_SATFINITE, __NV_E4M3) << 16);

                uint32_t lo0 = __shfl_sync(0xffffffff, q0_01, src_l0);
                uint32_t hi0 = __shfl_sync(0xffffffff, q0_01, src_l1);
                p_reg[j][0] = __byte_perm(lo0, hi0, hi_half ? 0x7632u : 0x5410u);

                uint32_t lo1 = __shfl_sync(0xffffffff, q1_01, src_l0);
                uint32_t hi1 = __shfl_sync(0xffffffff, q1_01, src_l1);
                p_reg[j][1] = __byte_perm(lo1, hi1, hi_half ? 0x7632u : 0x5410u);

                uint32_t lo2 = __shfl_sync(0xffffffff, q0_23, src_l0);
                uint32_t hi2 = __shfl_sync(0xffffffff, q0_23, src_l1);
                p_reg[j][2] = __byte_perm(lo2, hi2, hi_half ? 0x7632u : 0x5410u);

                uint32_t lo3 = __shfl_sync(0xffffffff, q1_23, src_l0);
                uint32_t hi3 = __shfl_sync(0xffffffff, q1_23, src_l1);
                p_reg[j][3] = __byte_perm(lo3, hi3, hi_half ? 0x7632u : 0x5410u);
            }
        }

        __syncthreads();

        if (!skip_tile) {
            int mat = lane >> 3;
            int sub_r = lane & 7;
            #pragma unroll
            for (int cg = 0; cg < 8; ++cg) {
                float ot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                int v_d = (cg * 2 + (mat >> 1)) * 8 + sub_r;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int v_k16 = j * 2 + (mat & 1);
                    uint32_t vb0[2], vb1[2];
                    ldmatrix_x4(vb0[0], vb0[1], vb1[0], vb1[1], sm_V_T + v_d * 64 + ((v_k16 ^ (v_d & 3)) << 4));
                    mma_m16n8k32_e4m3(ot0, p_reg[j], vb0, ot0);
                    mma_m16n8k32_e4m3(ot1, p_reg[j], vb1, ot1);
                }
                int c0 = cg * 2;
                o_acc[c0][0] = fmaf(ot0[0], p_sc0, o_acc[c0][0]);
                o_acc[c0][1] = fmaf(ot0[1], p_sc0, o_acc[c0][1]);
                o_acc[c0][2] = fmaf(ot0[2], p_sc1, o_acc[c0][2]);
                o_acc[c0][3] = fmaf(ot0[3], p_sc1, o_acc[c0][3]);
                o_acc[c0 + 1][0] = fmaf(ot1[0], p_sc0, o_acc[c0 + 1][0]);
                o_acc[c0 + 1][1] = fmaf(ot1[1], p_sc0, o_acc[c0 + 1][1]);
                o_acc[c0 + 1][2] = fmaf(ot1[2], p_sc1, o_acc[c0 + 1][2]);
                o_acc[c0 + 1][3] = fmaf(ot1[3], p_sc1, o_acc[c0 + 1][3]);
            }
        }
    }

    float inv_l0 = 1.0f / l0;
    float inv_l1 = 1.0f / l1;
    int M_pad = ((T + 15) / 16) * 16;
    const __nv_bfloat16* g_row0 = (t0 < T) ? (gate + (int64_t)t0 * q_row_stride + (int64_t)h * 128) : nullptr;
    const __nv_bfloat16* g_row1 = (t1 < T) ? (gate + (int64_t)t1 * q_row_stride + (int64_t)h * 128) : nullptr;
    __nv_bfloat16* o_row0 = (out && t0 < T) ? (out + ((int64_t)t0 * n_heads + h) * 128) : nullptr;
    __nv_bfloat16* o_row1 = (out && t1 < T) ? (out + ((int64_t)t1 * n_heads + h) * 128) : nullptr;

    fa2_store_gated_mxfp8(o_acc, 0, inv_l0, g_row0, o_row0, out_fp8, out_scale_swiz, t0, T, M_pad, n_heads, h, lane, tid);
    fa2_store_gated_mxfp8(o_acc, 2, inv_l1, g_row1, o_row1, out_fp8, out_scale_swiz, t1, T, M_pad, n_heads, h, lane, tid);
}

__global__ void __launch_bounds__(384, 1) attn_shared_prefix_fp8_tc_gqa3_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    float* __restrict__ split_scratch,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ d_slot_ids,
    int max_blocks_per_seq,
    int total_T,
    int n_heads,
    int n_kv_heads,
    int shared_pages,
    const int32_t* __restrict__ d_shared_pages,
    int shared_splits,
    int total_splits)
{
    extern __shared__ uint8_t smem_raw[];
    uint8_t* sm_K_buf = smem_raw;
    uint8_t* sm_V_raw_buf = sm_K_buf + 2 * 64 * 128;
    uint8_t* sm_V_T = sm_V_raw_buf + 2 * 64 * 128;
    float* sm_k_scale_buf = reinterpret_cast<float*>(sm_V_T + 128 * 64);
    float* sm_v_scale_buf = sm_k_scale_buf + 2 * 64;
    uint8_t* sm_Q = reinterpret_cast<uint8_t*>(sm_v_scale_buf + 2 * 64);

    const int q_blk_base = blockIdx.x * 64;
    const int kv_h = blockIdx.y;
    const int s = blockIdx.z;
    if (kv_h >= n_kv_heads || s >= shared_splits) return;

    const int tid_blk = threadIdx.x;
    const int wid = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int base_lane = lane & ~3;
    const int qt = wid / 3;
    const int g = wid - qt * 3;
    const int t_blk = q_blk_base + qt * 16;
    const int h = kv_h * 3 + g;
    const int t0 = t_blk + group_id;
    const int t1 = t0 + 8;

    const int spages = (d_shared_pages != nullptr) ? *d_shared_pages : shared_pages;
    const int pages_per_split = (spages > 0) ? ((spages + shared_splits - 1) / shared_splits) : 0;
    const int p_start = s * pages_per_split;
    const int p_end = min(spages, p_start + pages_per_split);

    if (p_start >= p_end) {
        if (tid == 0) {
            if (t0 < total_T) {
                float* dst0 = split_scratch + (((int64_t)t0 * n_heads + h) * total_splits + s) * 130;
                dst0[128] = -1e30f;
                dst0[129] = 0.0f;
            }
            if (t1 < total_T) {
                float* dst1 = split_scratch + (((int64_t)t1 * n_heads + h) * total_splits + s) * 130;
                dst1[128] = -1e30f;
                dst1[129] = 0.0f;
            }
        }
        return;
    }

    const int32_t* block_table = block_tables + (int64_t)d_slot_ids[0] * max_blocks_per_seq;
    const int64_t q_row_stride = (int64_t)n_heads * 128;
    const __nv_bfloat16* q_row0 = (t0 < total_T) ? (Q + (int64_t)t0 * q_row_stride + (int64_t)h * 128) : nullptr;
    const __nv_bfloat16* q_row1 = (t1 < total_T) ? (Q + (int64_t)t1 * q_row_stride + (int64_t)h * 128) : nullptr;

    float amax0 = 0.0f, amax1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int kc0 = k * 32 + tid * 4;
        int kc1 = kc0 + 16;
        if (q_row0) {
            uint2 v0 = *reinterpret_cast<const uint2*>(q_row0 + kc0);
            uint2 v1 = *reinterpret_cast<const uint2*>(q_row0 + kc1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f0 = __bfloat1622float2(p0[0]), f1 = __bfloat1622float2(p0[1]);
            float2 f2 = __bfloat1622float2(p1[0]), f3 = __bfloat1622float2(p1[1]);
            amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
        if (q_row1) {
            uint2 v0 = *reinterpret_cast<const uint2*>(q_row1 + kc0);
            uint2 v1 = *reinterpret_cast<const uint2*>(q_row1 + kc1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f0 = __bfloat1622float2(p0[0]), f1 = __bfloat1622float2(p0[1]);
            float2 f2 = __bfloat1622float2(p1[0]), f3 = __bfloat1622float2(p1[1]);
            amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    }
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 1));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 2));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 2));
    float q_scale0 = fmaxf(amax0 / 448.0f, 1e-6f);
    float q_scale1 = fmaxf(amax1 / 448.0f, 1e-6f);
    float inv_qs0 = 1.0f / q_scale0;
    float inv_qs1 = 1.0f / q_scale1;

    uint8_t* sm_Q_w = sm_Q + wid * (16 * 128);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int kc0 = k * 32 + tid * 4;
        int kc1 = kc0 + 16;
        uint32_t q0 = 0u, q2 = 0u, q1 = 0u, q3 = 0u;
        if (q_row0) {
            uint2 v0 = *reinterpret_cast<const uint2*>(q_row0 + kc0);
            uint2 v1 = *reinterpret_cast<const uint2*>(q_row0 + kc1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f0 = __bfloat1622float2(p0[0]), f1 = __bfloat1622float2(p0[1]);
            float2 f2 = __bfloat1622float2(p1[0]), f3 = __bfloat1622float2(p1[1]);
            q0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_qs0, f0.y * inv_qs0), __NV_SATFINITE, __NV_E4M3)
               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_qs0, f1.y * inv_qs0), __NV_SATFINITE, __NV_E4M3) << 16);
            q2 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_qs0, f2.y * inv_qs0), __NV_SATFINITE, __NV_E4M3)
               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_qs0, f3.y * inv_qs0), __NV_SATFINITE, __NV_E4M3) << 16);
        }
        if (q_row1) {
            uint2 v0 = *reinterpret_cast<const uint2*>(q_row1 + kc0);
            uint2 v1 = *reinterpret_cast<const uint2*>(q_row1 + kc1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f0 = __bfloat1622float2(p0[0]), f1 = __bfloat1622float2(p0[1]);
            float2 f2 = __bfloat1622float2(p1[0]), f3 = __bfloat1622float2(p1[1]);
            q1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_qs1, f0.y * inv_qs1), __NV_SATFINITE, __NV_E4M3)
               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_qs1, f1.y * inv_qs1), __NV_SATFINITE, __NV_E4M3) << 16);
            q3 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_qs1, f2.y * inv_qs1), __NV_SATFINITE, __NV_E4M3)
               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_qs1, f3.y * inv_qs1), __NV_SATFINITE, __NV_E4M3) << 16);
        }
        int sc0 = ((k * 2) ^ (group_id & 7)) << 4;
        int sc1 = ((k * 2 + 1) ^ (group_id & 7)) << 4;
        *reinterpret_cast<uint32_t*>(sm_Q_w + group_id * 128 + sc0 + tid * 4) = q0;
        *reinterpret_cast<uint32_t*>(sm_Q_w + group_id * 128 + sc1 + tid * 4) = q2;
        *reinterpret_cast<uint32_t*>(sm_Q_w + (group_id + 8) * 128 + sc0 + tid * 4) = q1;
        *reinterpret_cast<uint32_t*>(sm_Q_w + (group_id + 8) * 128 + sc1 + tid * 4) = q3;
    }
    __syncwarp();

    const float inv_sqrt_d_log2e = rsqrtf(128.0f) * 1.4426950408889634f;
    q_scale0 *= inv_sqrt_d_log2e;
    q_scale1 *= inv_sqrt_d_log2e;

    float o_acc[16][4];
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        o_acc[c][0] = 0.0f; o_acc[c][1] = 0.0f; o_acc[c][2] = 0.0f; o_acc[c][3] = 0.0f;
    }
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int num_tiles = p_end - p_start;
    {
        int64_t page0 = (int64_t)block_table[p_start] * 64;
        if (tid_blk < 64) {
            int64_t sc_idx = (page0 + tid_blk) * n_kv_heads + kv_h;
            cp_async_ca_4(&sm_k_scale_buf[tid_blk], k_scale_fp8 + sc_idx);
            cp_async_ca_4(&sm_v_scale_buf[tid_blk], v_scale_fp8 + sc_idx);
        }
        for (int idx = tid_blk; idx < 64 * 8; idx += 384) {
            int bk = idx >> 3;
            int d16 = idx & 7;
            int swz_d16 = d16 ^ (bk & 7);
            int64_t sc_idx = (page0 + bk) * n_kv_heads + kv_h;
            cp_async_cg_16(sm_K_buf + bk * 128 + (swz_d16 << 4), k_cache_fp8 + sc_idx * 128 + (d16 << 4));
            cp_async_cg_16(sm_V_raw_buf + bk * 128 + (swz_d16 << 4), v_cache_fp8 + sc_idx * 128 + (d16 << 4));
        }
        cp_async_commit();
    }

    for (int tile_i = 0; tile_i < num_tiles; ++tile_i) {
        int page_idx = p_start + tile_i;
        int cur = tile_i & 1;
        int nxt = cur ^ 1;
        uint8_t* sm_K = sm_K_buf + cur * (64 * 128);
        uint8_t* sm_V_raw = sm_V_raw_buf + cur * (64 * 128);
        float* sm_k_scale = sm_k_scale_buf + cur * 64;
        float* sm_v_scale = sm_v_scale_buf + cur * 64;

        if (tile_i + 1 < num_tiles) {
            int64_t page_nxt = (int64_t)block_table[page_idx + 1] * 64;
            uint8_t* sm_K_nxt = sm_K_buf + nxt * (64 * 128);
            uint8_t* sm_V_raw_nxt = sm_V_raw_buf + nxt * (64 * 128);
            float* sm_ks_nxt = sm_k_scale_buf + nxt * 64;
            float* sm_vs_nxt = sm_v_scale_buf + nxt * 64;
            if (tid_blk < 64) {
                int64_t sc_idx = (page_nxt + tid_blk) * n_kv_heads + kv_h;
                cp_async_ca_4(&sm_ks_nxt[tid_blk], k_scale_fp8 + sc_idx);
                cp_async_ca_4(&sm_vs_nxt[tid_blk], v_scale_fp8 + sc_idx);
            }
            for (int idx = tid_blk; idx < 64 * 8; idx += 384) {
                int bk = idx >> 3;
                int d16 = idx & 7;
                int swz_d16 = d16 ^ (bk & 7);
                int64_t sc_idx = (page_nxt + bk) * n_kv_heads + kv_h;
                cp_async_cg_16(sm_K_nxt + bk * 128 + (swz_d16 << 4), k_cache_fp8 + sc_idx * 128 + (d16 << 4));
                cp_async_cg_16(sm_V_raw_nxt + bk * 128 + (swz_d16 << 4), v_cache_fp8 + sc_idx * 128 + (d16 << 4));
            }
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        for (int idx = tid_blk; idx < 16 * 32; idx += 384) {
            int bk4 = idx >> 5;
            int d4 = idx & 31;
            int bk_base = bk4 << 2;
            int d_base = d4 << 2;
            int d16 = d4 >> 2;
            int d_sub4 = d4 & 3;
            uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 0) * 128 + ((d16 ^ ((bk_base + 0) & 7)) << 4) + (d_sub4 << 2));
            uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 1) * 128 + ((d16 ^ ((bk_base + 1) & 7)) << 4) + (d_sub4 << 2));
            uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 2) * 128 + ((d16 ^ ((bk_base + 2) & 7)) << 4) + (d_sub4 << 2));
            uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 3) * 128 + ((d16 ^ ((bk_base + 3) & 7)) << 4) + (d_sub4 << 2));
            uint32_t t0p = __byte_perm(v0, v1, 0x5140);
            uint32_t t1p = __byte_perm(v2, v3, 0x5140);
            uint32_t t2p = __byte_perm(v0, v1, 0x7362);
            uint32_t t3p = __byte_perm(v2, v3, 0x7362);
            uint32_t r0p = __byte_perm(t0p, t1p, 0x5410);
            uint32_t r1p = __byte_perm(t0p, t1p, 0x7632);
            uint32_t r2p = __byte_perm(t2p, t3p, 0x5410);
            uint32_t r3p = __byte_perm(t2p, t3p, 0x7632);
            int k16 = bk4 >> 2;
            int k_sub4 = bk4 & 3;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 0) * 64 + ((k16 ^ ((d_base + 0) & 3)) << 4) + (k_sub4 << 2)) = r0p;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 1) * 64 + ((k16 ^ ((d_base + 1) & 3)) << 4) + (k_sub4 << 2)) = r1p;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 2) * 64 + ((k16 ^ ((d_base + 2) & 3)) << 4) + (k_sub4 << 2)) = r2p;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 3) * 64 + ((k16 ^ ((d_base + 3) & 3)) << 4) + (k_sub4 << 2)) = r3p;
        }

        float s_reg[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            s_reg[n][0] = 0.0f; s_reg[n][1] = 0.0f; s_reg[n][2] = 0.0f; s_reg[n][3] = 0.0f;
        }
        {
            int mat = lane >> 3;
            int sub_r = lane & 7;
            int q_row = ((mat & 1) << 3) + sub_r;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int q_col16 = k * 2 + ((mat >= 2) ? 1 : 0);
                uint32_t qa[4];
                ldmatrix_x4(qa[0], qa[1], qa[2], qa[3], sm_Q_w + q_row * 128 + ((q_col16 ^ (q_row & 7)) << 4));
                int k_col16 = k * 2 + (mat & 1);
                #pragma unroll
                for (int ng = 0; ng < 4; ++ng) {
                    int k_row = (ng * 2 + (mat >> 1)) * 8 + sub_r;
                    uint32_t kb0[2], kb1[2];
                    ldmatrix_x4(kb0[0], kb0[1], kb1[0], kb1[1], sm_K + k_row * 128 + ((k_col16 ^ (k_row & 7)) << 4));
                    mma_m16n8k32_e4m3(s_reg[ng * 2], qa, kb0, s_reg[ng * 2]);
                    mma_m16n8k32_e4m3(s_reg[ng * 2 + 1], qa, kb1, s_reg[ng * 2 + 1]);
                }
            }
        }

        float rm0 = -1e30f;
        float rm1 = -1e30f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int c0 = n * 8 + tid * 2;
            float ks0 = sm_k_scale[c0];
            float ks1 = sm_k_scale[c0 + 1];
            s_reg[n][0] *= (ks0 * q_scale0);
            s_reg[n][1] *= (ks1 * q_scale0);
            s_reg[n][2] *= (ks0 * q_scale1);
            s_reg[n][3] *= (ks1 * q_scale1);
            rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
            rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

        bool skip_tile = __all_sync(0xffffffff,
            (t0 >= total_T || (l0 > 0.0f && rm0 < m0 - 14.0f)) &&
            (t1 >= total_T || (l1 > 0.0f && rm1 < m1 - 14.0f)));
        float p_sc0 = 0.0f, p_sc1 = 0.0f;
        uint32_t p_reg[2][4];

        if (!skip_tile) {
            float tv = fmaxf(sm_v_scale[lane], sm_v_scale[lane + 32]);
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 1));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 2));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 4));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 8));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 16));
            float inv_tv448 = (tv > 0.0f) ? (448.0f / tv) : 0.0f;

            float m0_new = fmaxf(m0, rm0);
            float m1_new = fmaxf(m1, rm1);
            float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
            float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
            float scale_rm0 = (rm0 > -1e29f) ? exp2f(rm0 - m0_new) : 0.0f;
            float scale_rm1 = (rm1 > -1e29f) ? exp2f(rm1 - m1_new) : 0.0f;
            p_sc0 = scale_rm0 * (tv * (1.0f / 448.0f));
            p_sc1 = scale_rm1 * (tv * (1.0f / 448.0f));

            if (l0 > 0.0f && m0_new > m0) {
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    o_acc[c][0] *= alpha0;
                    o_acc[c][1] *= alpha0;
                }
            }
            if (l1 > 0.0f && m1_new > m1) {
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    o_acc[c][2] *= alpha1;
                    o_acc[c][3] *= alpha1;
                }
            }

            float ps0 = 0.0f, ps1 = 0.0f;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int c0 = n * 8 + tid * 2;
                float vs0 = sm_v_scale[c0] * inv_tv448;
                float vs1 = sm_v_scale[c0 + 1] * inv_tv448;
                float p0 = (t0 < total_T) ? exp2f(s_reg[n][0] - rm0) : 0.0f;
                float p1 = (t0 < total_T) ? exp2f(s_reg[n][1] - rm0) : 0.0f;
                float p2 = (t1 < total_T) ? exp2f(s_reg[n][2] - rm1) : 0.0f;
                float p3 = (t1 < total_T) ? exp2f(s_reg[n][3] - rm1) : 0.0f;
                ps0 += p0 + p1;
                ps1 += p2 + p3;
                s_reg[n][0] = p0 * vs0;
                s_reg[n][1] = p1 * vs1;
                s_reg[n][2] = p2 * vs0;
                s_reg[n][3] = p3 * vs1;
            }
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
            l0 = l0 * alpha0 + ps0 * scale_rm0;
            l1 = l1 * alpha1 + ps1 * scale_rm1;
            m0 = m0_new;
            m1 = m1_new;

            int src_l0 = base_lane + ((tid & 1) << 1);
            int src_l1 = src_l0 + 1;
            bool hi_half = (tid & 2) != 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int nb = j * 4;
                uint32_t q0_01 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 0][0], s_reg[nb + 0][1]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 1][0], s_reg[nb + 1][1]), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q1_01 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 0][2], s_reg[nb + 0][3]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 1][2], s_reg[nb + 1][3]), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q0_23 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 2][0], s_reg[nb + 2][1]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 3][0], s_reg[nb + 3][1]), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q1_23 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 2][2], s_reg[nb + 2][3]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[nb + 3][2], s_reg[nb + 3][3]), __NV_SATFINITE, __NV_E4M3) << 16);

                uint32_t lo0 = __shfl_sync(0xffffffff, q0_01, src_l0);
                uint32_t hi0 = __shfl_sync(0xffffffff, q0_01, src_l1);
                p_reg[j][0] = __byte_perm(lo0, hi0, hi_half ? 0x7632u : 0x5410u);

                uint32_t lo1 = __shfl_sync(0xffffffff, q1_01, src_l0);
                uint32_t hi1 = __shfl_sync(0xffffffff, q1_01, src_l1);
                p_reg[j][1] = __byte_perm(lo1, hi1, hi_half ? 0x7632u : 0x5410u);

                uint32_t lo2 = __shfl_sync(0xffffffff, q0_23, src_l0);
                uint32_t hi2 = __shfl_sync(0xffffffff, q0_23, src_l1);
                p_reg[j][2] = __byte_perm(lo2, hi2, hi_half ? 0x7632u : 0x5410u);

                uint32_t lo3 = __shfl_sync(0xffffffff, q1_23, src_l0);
                uint32_t hi3 = __shfl_sync(0xffffffff, q1_23, src_l1);
                p_reg[j][3] = __byte_perm(lo3, hi3, hi_half ? 0x7632u : 0x5410u);
            }
        }

        __syncthreads();

        if (!skip_tile) {
            int mat = lane >> 3;
            int sub_r = lane & 7;
            #pragma unroll
            for (int cg = 0; cg < 8; ++cg) {
                float ot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                int v_d = (cg * 2 + (mat >> 1)) * 8 + sub_r;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int v_k16 = j * 2 + (mat & 1);
                    uint32_t vb0[2], vb1[2];
                    ldmatrix_x4(vb0[0], vb0[1], vb1[0], vb1[1], sm_V_T + v_d * 64 + ((v_k16 ^ (v_d & 3)) << 4));
                    mma_m16n8k32_e4m3(ot0, p_reg[j], vb0, ot0);
                    mma_m16n8k32_e4m3(ot1, p_reg[j], vb1, ot1);
                }
                int c0 = cg * 2;
                o_acc[c0][0] = fmaf(ot0[0], p_sc0, o_acc[c0][0]);
                o_acc[c0][1] = fmaf(ot0[1], p_sc0, o_acc[c0][1]);
                o_acc[c0][2] = fmaf(ot0[2], p_sc1, o_acc[c0][2]);
                o_acc[c0][3] = fmaf(ot0[3], p_sc1, o_acc[c0][3]);
                o_acc[c0 + 1][0] = fmaf(ot1[0], p_sc0, o_acc[c0 + 1][0]);
                o_acc[c0 + 1][1] = fmaf(ot1[1], p_sc0, o_acc[c0 + 1][1]);
                o_acc[c0 + 1][2] = fmaf(ot1[2], p_sc1, o_acc[c0 + 1][2]);
                o_acc[c0 + 1][3] = fmaf(ot1[3], p_sc1, o_acc[c0 + 1][3]);
            }
        }
    }

    const float ln2 = 0.6931471805599453f;
    if (t0 < total_T) {
        float* dst0 = split_scratch + (((int64_t)t0 * n_heads + h) * total_splits + s) * 130;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            int col = c * 8 + tid * 2;
            dst0[col + 0] = o_acc[c][0];
            dst0[col + 1] = o_acc[c][1];
        }
        if (tid == 0) {
            dst0[128] = (l0 > 0.0f) ? (m0 * ln2) : -1e30f;
            dst0[129] = l0;
        }
    }
    if (t1 < total_T) {
        float* dst1 = split_scratch + (((int64_t)t1 * n_heads + h) * total_splits + s) * 130;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            int col = c * 8 + tid * 2;
            dst1[col + 0] = o_acc[c][2];
            dst1[col + 1] = o_acc[c][3];
        }
        if (tid == 0) {
            dst1[128] = (l1 > 0.0f) ? (m1 * ln2) : -1e30f;
            dst1[129] = l1;
        }
    }
}

static size_t ensure_shared_prefix_fp8_smem() {
    static const size_t smem_bytes = 2 * 64 * 128 + 2 * 64 * 128 + 128 * 64 + 4 * 64 * sizeof(float) + 12 * 16 * 128;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(attn_shared_prefix_fp8_tc_gqa3_split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        configured = true;
    }
    return smem_bytes;
}

template <int M_TILES, bool IS_LOCAL = false>
__global__ void __launch_bounds__(M_TILES * 64, 2) attn_decode_verify_fp8_tc_gqa3_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __nv_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int num_splits,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ d_slot_ids = nullptr,
    int max_blocks_per_seq = 0,
    int B = 1,
    int cache_cap = 0,
    int window_size = 0,
    const __nv_bfloat16* __restrict__ gate = nullptr,
    const __nv_bfloat16* __restrict__ sinks = nullptr,
    __nv_bfloat16* __restrict__ out = nullptr,
    const __nv_bfloat16* __restrict__ R = nullptr,
    const __nv_bfloat16* __restrict__ rel_proj = nullptr,
    const int32_t* __restrict__ d_shared_pages = nullptr,
    int split_offset = 0,
    int total_splits_out = 0)
{
    constexpr int NWARPS = M_TILES * 2;
    constexpr int NTHREADS = NWARPS * 32;
    const int s = blockIdx.y;
    const int eff_total_splits = (total_splits_out > 0) ? total_splits_out : num_splits;
    const int eff_s = split_offset + s;
    int b = 0;
    int kv_h = blockIdx.x;
    if (d_slot_ids != nullptr) {
        b = blockIdx.x / n_kv_heads;
        kv_h = blockIdx.x % n_kv_heads;
        if (b >= B || s >= num_splits) return;
        int slot = d_slot_ids[b];
        if constexpr (IS_LOCAL) {
            int64_t slot_pos_off = static_cast<int64_t>(slot) * cache_cap;
            k_cache_fp8 = k_cache_fp8 + slot_pos_off * n_kv_heads * 128;
            v_cache_fp8 = v_cache_fp8 + slot_pos_off * n_kv_heads * 128;
            k_scale_fp8 = k_scale_fp8 + slot_pos_off * n_kv_heads;
            v_scale_fp8 = v_scale_fp8 + slot_pos_off * n_kv_heads;
        } else {
            block_table = block_table + static_cast<int64_t>(slot) * max_blocks_per_seq;
        }
        Q = Q + static_cast<int64_t>(b) * T * n_heads * 128;
        if (rel_logits != nullptr) {
            rel_logits = rel_logits + static_cast<int64_t>(b) * T * n_heads * rel_extent;
        }
        if (R != nullptr) {
            R = R + static_cast<int64_t>(b) * T * n_heads * 16;
        }
        if (eff_total_splits > 1 || out == nullptr) {
            split_scratch = split_scratch + static_cast<int64_t>(b) * T * n_heads * eff_total_splits * 130;
        } else {
            gate = gate + static_cast<int64_t>(b) * T * n_heads * 128;
            sinks = sinks + static_cast<int64_t>(b) * T * n_heads;
            out = out + static_cast<int64_t>(b) * T * n_heads * 128;
        }
    } else {
        if (kv_h >= n_kv_heads || s >= num_splits) return;
    }

    const int tid_blk = threadIdx.x;
    const int wid = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int M_q = T * 3;

    const int sp = d_slot_ids ? d_pos[b] : (d_pos ? *d_pos : start_pos);
    const int blk_k_start = IS_LOCAL ? max(0, sp - window_size + 1) : 0;
    const int blk_k_end = sp + T;
    const int total_pages = ((blk_k_end - blk_k_start) + 63) >> 6;
    const int base_page = (!IS_LOCAL && d_shared_pages != nullptr) ? max(0, min(total_pages, *d_shared_pages)) : 0;
    const int rem_pages = total_pages - base_page;
    const int pages_per_split = (rem_pages + num_splits - 1) / num_splits;
    const int p_start = base_page + s * pages_per_split;
    const int p_end = min(total_pages, p_start + pages_per_split);

    if (p_start >= p_end) {
        if (tid_blk < M_q) {
            int t = tid_blk / 3;
            int g = tid_blk - t * 3;
            int h = kv_h * 3 + g;
            float* dst = split_scratch + (((int64_t)t * n_heads + h) * eff_total_splits + eff_s) * 130;
            dst[128] = -1e30f;
            dst[129] = 0.0f;
        }
        return;
    }

    __shared__ __align__(128) uint8_t sm_kv_raw[32768];
    __shared__ __align__(128) uint8_t sm_Q[M_TILES * 2048];
    __shared__ __align__(128) __nv_bfloat16 sm_R[M_TILES * 16 * 16];
    __shared__ __align__(128) __nv_bfloat16 sm_rel_proj[80 * 16];
    __shared__ float sm_k_scale_buf[128];
    __shared__ float sm_v_scale_buf[128];

    if (R != nullptr && rel_proj != nullptr) {
        for (int r = tid_blk; r < M_TILES * 16; r += NTHREADS) {
            if (r < M_q) {
                int tr = r / 3;
                int gr = r - tr * 3;
                int hr = kv_h * 3 + gr;
                const __nv_bfloat16* r_src = R + ((int64_t)tr * n_heads + hr) * 16;
                *reinterpret_cast<uint4*>(sm_R + r * 16) = *reinterpret_cast<const uint4*>(r_src);
                *reinterpret_cast<uint4*>(sm_R + r * 16 + 8) = *reinterpret_cast<const uint4*>(r_src + 8);
            } else {
                *reinterpret_cast<uint4*>(sm_R + r * 16) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(sm_R + r * 16 + 8) = make_uint4(0, 0, 0, 0);
            }
        }
    }

    uint8_t* sm_K_buf = sm_kv_raw;
    uint8_t* sm_V_raw_buf = sm_kv_raw + 16384;

    const int m_tile = wid >> 1;
    const int k_half = wid & 1;
    const int k_off = k_half << 5;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int base_lane = group_id << 2;

    const int r0 = m_tile * 16 + group_id;
    const int r1 = m_tile * 16 + group_id + 8;
    const int t0 = r0 / 3;
    const int g0 = r0 - t0 * 3;
    const int h0 = kv_h * 3 + g0;
    const int t1 = r1 / 3;
    const int g1 = r1 - t1 * 3;
    const int h1 = kv_h * 3 + g1;

    uint8_t* sm_Q_m = sm_Q + m_tile * 2048;
    const __nv_bfloat16* q_row0 = (r0 < M_q) ? (Q + ((int64_t)t0 * n_heads + h0) * 128) : nullptr;
    const __nv_bfloat16* q_row1 = (r1 < M_q) ? (Q + ((int64_t)t1 * n_heads + h1) * 128) : nullptr;

    float q_amax0 = 0.0f;
    float q_amax1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int col = k * 32 + tid * 8;
        if (q_row0) {
            uint4 v = *reinterpret_cast<const uint4*>(q_row0 + col);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(vp[j]);
                q_amax0 = fmaxf(q_amax0, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        if (q_row1) {
            uint4 v = *reinterpret_cast<const uint4*>(q_row1 + col);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(vp[j]);
                q_amax1 = fmaxf(q_amax1, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }
    q_amax0 = fmaxf(q_amax0, __shfl_xor_sync(0xffffffff, q_amax0, 1));
    q_amax0 = fmaxf(q_amax0, __shfl_xor_sync(0xffffffff, q_amax0, 2));
    q_amax1 = fmaxf(q_amax1, __shfl_xor_sync(0xffffffff, q_amax1, 1));
    q_amax1 = fmaxf(q_amax1, __shfl_xor_sync(0xffffffff, q_amax1, 2));

    float q_scale0 = (q_amax0 > 0.0f) ? (q_amax0 * (1.0f / 448.0f)) : 0.0f;
    float q_scale1 = (q_amax1 > 0.0f) ? (q_amax1 * (1.0f / 448.0f)) : 0.0f;

    if (k_half == 0) {
        float inv_qs0 = (q_scale0 > 0.0f) ? (1.0f / q_scale0) : 0.0f;
        float inv_qs1 = (q_scale1 > 0.0f) ? (1.0f / q_scale1) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int col0 = k * 32 + tid * 4;
            int col1 = col0 + 16;
            uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
            if (q_row0) {
                uint2 a = *reinterpret_cast<const uint2*>(q_row0 + col0);
                uint2 b = *reinterpret_cast<const uint2*>(q_row0 + col1);
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b);
                float2 f0 = __bfloat1622float2(ap[0]);
                float2 f1 = __bfloat1622float2(ap[1]);
                float2 f2 = __bfloat1622float2(bp[0]);
                float2 f3 = __bfloat1622float2(bp[1]);
                q0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_qs0, f0.y * inv_qs0), __NV_SATFINITE, __NV_E4M3)
                   | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_qs0, f1.y * inv_qs0), __NV_SATFINITE, __NV_E4M3) << 16);
                q2 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_qs0, f2.y * inv_qs0), __NV_SATFINITE, __NV_E4M3)
                   | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_qs0, f3.y * inv_qs0), __NV_SATFINITE, __NV_E4M3) << 16);
            }
            if (q_row1) {
                uint2 a = *reinterpret_cast<const uint2*>(q_row1 + col0);
                uint2 b = *reinterpret_cast<const uint2*>(q_row1 + col1);
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b);
                float2 f0 = __bfloat1622float2(ap[0]);
                float2 f1 = __bfloat1622float2(ap[1]);
                float2 f2 = __bfloat1622float2(bp[0]);
                float2 f3 = __bfloat1622float2(bp[1]);
                q1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_qs1, f0.y * inv_qs1), __NV_SATFINITE, __NV_E4M3)
                   | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_qs1, f1.y * inv_qs1), __NV_SATFINITE, __NV_E4M3) << 16);
                q3 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_qs1, f2.y * inv_qs1), __NV_SATFINITE, __NV_E4M3)
                   | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_qs1, f3.y * inv_qs1), __NV_SATFINITE, __NV_E4M3) << 16);
            }
            int sc0 = ((k * 2) ^ (group_id & 7)) << 4;
            int sc1 = ((k * 2 + 1) ^ (group_id & 7)) << 4;
            *reinterpret_cast<uint32_t*>(sm_Q_m + group_id * 128 + sc0 + tid * 4) = q0;
            *reinterpret_cast<uint32_t*>(sm_Q_m + group_id * 128 + sc1 + tid * 4) = q2;
            *reinterpret_cast<uint32_t*>(sm_Q_m + (group_id + 8) * 128 + sc0 + tid * 4) = q1;
            *reinterpret_cast<uint32_t*>(sm_Q_m + (group_id + 8) * 128 + sc1 + tid * 4) = q3;
        }
    }

    const float log2e = 1.4426950408889634f;
    const float inv_sqrt_d_log2e = rsqrtf(128.0f) * log2e;
    q_scale0 *= inv_sqrt_d_log2e;
    q_scale1 *= inv_sqrt_d_log2e;

    float o_acc[16][4];
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        o_acc[c][0] = 0.0f; o_acc[c][1] = 0.0f; o_acc[c][2] = 0.0f; o_acc[c][3] = 0.0f;
    }
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int num_tiles = p_end - p_start;
    {
        int kb0 = blk_k_start + (p_start << 6);
        int k_len0 = min(64, blk_k_end - kb0);
        int base_pos0 = IS_LOCAL ? (kb0 % cache_cap) : 0;
        int64_t page0 = IS_LOCAL ? 0 : ((int64_t)block_table[p_start] * 64);
        if (tid_blk < 64) {
            int bk = tid_blk;
            if (bk < k_len0) {
                int pos_loc = base_pos0 + bk;
                if (pos_loc >= cache_cap) pos_loc -= cache_cap;
                int64_t pos_idx = IS_LOCAL ? static_cast<int64_t>(pos_loc) : (page0 + bk);
                int64_t sc_idx = pos_idx * n_kv_heads + kv_h;
                cp_async_ca_4(&sm_k_scale_buf[bk], k_scale_fp8 + sc_idx);
                cp_async_ca_4(&sm_v_scale_buf[bk], v_scale_fp8 + sc_idx);
            } else {
                sm_k_scale_buf[bk] = 0.0f;
                sm_v_scale_buf[bk] = 0.0f;
            }
        }
        #pragma unroll 2
        for (int idx = tid_blk; idx < 512; idx += NTHREADS) {
            int bk = idx >> 3;
            int d16 = idx & 7;
            int swz_d16 = d16 ^ (bk & 7);
            uint8_t* kdst = sm_K_buf + bk * 128 + (swz_d16 << 4);
            uint8_t* vdst = sm_V_raw_buf + bk * 128 + (swz_d16 << 4);
            if (bk < k_len0) {
                int pos_loc = base_pos0 + bk;
                if (pos_loc >= cache_cap) pos_loc -= cache_cap;
                int64_t pos_idx = IS_LOCAL ? static_cast<int64_t>(pos_loc) : (page0 + bk);
                int64_t sc_idx = pos_idx * n_kv_heads + kv_h;
                cp_async_cg_16(kdst, k_cache_fp8 + sc_idx * 128 + (d16 << 4));
                cp_async_cg_16(vdst, v_cache_fp8 + sc_idx * 128 + (d16 << 4));
            } else {
                *reinterpret_cast<uint4*>(kdst) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(vdst) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    }

    int base_pos_nxt = IS_LOCAL ? ((blk_k_start + ((p_start + 1) << 6)) % cache_cap) : 0;
    for (int tile_i = 0; tile_i < num_tiles; ++tile_i) {
        int page_idx = p_start + tile_i;
        int kb = blk_k_start + (page_idx << 6);
        int k_len = min(64, blk_k_end - kb);
        int cur = tile_i & 1;
        int nxt = cur ^ 1;
        uint8_t* sm_K = sm_K_buf + cur * 8192;
        uint8_t* sm_V_raw = sm_V_raw_buf + cur * 8192;
        float* sm_k_scale = sm_k_scale_buf + cur * 64;
        float* sm_v_scale = sm_v_scale_buf + cur * 64;

        if (tile_i + 1 < num_tiles) {
            int kb_nxt = kb + 64;
            int k_len_nxt = min(64, blk_k_end - kb_nxt);
            int64_t page_nxt = IS_LOCAL ? 0 : ((int64_t)block_table[page_idx + 1] * 64);
            uint8_t* sm_K_nxt = sm_K_buf + nxt * 8192;
            uint8_t* sm_V_raw_nxt = sm_V_raw_buf + nxt * 8192;
            float* sm_ks_nxt = sm_k_scale_buf + nxt * 64;
            float* sm_vs_nxt = sm_v_scale_buf + nxt * 64;
            if (tid_blk < 64) {
                int bk = tid_blk;
                if (bk < k_len_nxt) {
                    int pos_loc = base_pos_nxt + bk;
                    if (pos_loc >= cache_cap) pos_loc -= cache_cap;
                    int64_t pos_idx = IS_LOCAL ? static_cast<int64_t>(pos_loc) : (page_nxt + bk);
                    int64_t sc_idx = pos_idx * n_kv_heads + kv_h;
                    cp_async_ca_4(&sm_ks_nxt[bk], k_scale_fp8 + sc_idx);
                    cp_async_ca_4(&sm_vs_nxt[bk], v_scale_fp8 + sc_idx);
                } else {
                    sm_ks_nxt[bk] = 0.0f;
                    sm_vs_nxt[bk] = 0.0f;
                }
            }
            #pragma unroll 2
            for (int idx = tid_blk; idx < 512; idx += NTHREADS) {
                int bk = idx >> 3;
                int d16 = idx & 7;
                int swz_d16 = d16 ^ (bk & 7);
                uint8_t* kdst = sm_K_nxt + bk * 128 + (swz_d16 << 4);
                uint8_t* vdst = sm_V_raw_nxt + bk * 128 + (swz_d16 << 4);
                if (bk < k_len_nxt) {
                    int pos_loc = base_pos_nxt + bk;
                    if (pos_loc >= cache_cap) pos_loc -= cache_cap;
                    int64_t pos_idx = IS_LOCAL ? static_cast<int64_t>(pos_loc) : (page_nxt + bk);
                    int64_t sc_idx = pos_idx * n_kv_heads + kv_h;
                    cp_async_cg_16(kdst, k_cache_fp8 + sc_idx * 128 + (d16 << 4));
                    cp_async_cg_16(vdst, v_cache_fp8 + sc_idx * 128 + (d16 << 4));
                } else {
                    *reinterpret_cast<uint4*>(kdst) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(vdst) = make_uint4(0, 0, 0, 0);
                }
            }
            if constexpr (IS_LOCAL) {
                base_pos_nxt += 64;
                if (base_pos_nxt >= cache_cap) base_pos_nxt -= cache_cap;
            }
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        const int d_min = sp - (kb + 63);
        const int d_max = sp + T - 1 - kb;
        const bool inline_tile_rel = (R != nullptr && rel_proj != nullptr) && (rel_extent > 0) && (d_max >= 0) && (d_min < rel_extent);
        if (inline_tile_rel) {
            const int d_span = min(80, d_max - d_min + 1);
            const int c_base = tid_blk & 63;
            const int rk_init = tid_blk >> 6;
            constexpr int RK_STEP = NTHREADS >> 6;
            const int dist0 = d_min + c_base;
            #pragma unroll
            for (int rk = rk_init; rk < 16; rk += RK_STEP) {
                sm_rel_proj[c_base * 16 + rk] = (dist0 >= 0 && dist0 < rel_extent)
                    ? __ldg(&rel_proj[(int64_t)rk * rel_extent + dist0])
                    : __float2bfloat16(0.0f);
            }
            if (c_base + 64 < d_span) {
                const int c1 = c_base + 64;
                const int dist1 = d_min + c1;
                #pragma unroll
                for (int rk = rk_init; rk < 16; rk += RK_STEP) {
                    sm_rel_proj[c1 * 16 + rk] = (dist1 >= 0 && dist1 < rel_extent)
                        ? __ldg(&rel_proj[(int64_t)rk * rel_extent + dist1])
                        : __float2bfloat16(0.0f);
                }
            }
        }
        __syncthreads();

        const int max_win_start = IS_LOCAL ? max(0, sp + T - 1 - window_size + 1) : 0;
        const bool full_valid = (k_len == 64) && (sp >= kb + 63) && (!IS_LOCAL || kb >= max_win_start);
        const bool blk_has_rel = inline_tile_rel || ((rel_logits != nullptr) && (rel_extent > 0) && (d_max >= 0) && (d_min < rel_extent));
        const bool full_rel = full_valid && blk_has_rel && (d_max < rel_extent);

        __nv_bfloat16 rel_pf0[4][2];
        __nv_bfloat16 rel_pf1[4][2];
        if (full_rel && !inline_tile_rel) {
            int q_pos0 = sp + t0;
            int q_pos1 = sp + t1;
            const __nv_bfloat16* rel_row0 = (r0 < M_q) ? (rel_logits + ((int64_t)t0 * n_heads + h0) * rel_extent) : nullptr;
            const __nv_bfloat16* rel_row1 = (r1 < M_q) ? (rel_logits + ((int64_t)t1 * n_heads + h1) * rel_extent) : nullptr;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int c0 = k_off + n * 8 + tid * 2;
                if (rel_row0) {
                    int d00 = q_pos0 - (kb + c0);
                    rel_pf0[n][0] = __ldg(&rel_row0[d00]);
                    rel_pf0[n][1] = __ldg(&rel_row0[d00 - 1]);
                }
                if (rel_row1) {
                    int d10 = q_pos1 - (kb + c0);
                    rel_pf1[n][0] = __ldg(&rel_row1[d10]);
                    rel_pf1[n][1] = __ldg(&rel_row1[d10 - 1]);
                }
            }
        }

        float s_reg[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_reg[n][0] = 0.0f; s_reg[n][1] = 0.0f; s_reg[n][2] = 0.0f; s_reg[n][3] = 0.0f;
        }
        {
            int mat = lane >> 3;
            int sub_r = lane & 7;
            int q_row = ((mat & 1) << 3) + sub_r;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int q_col16 = k * 2 + ((mat >= 2) ? 1 : 0);
                uint32_t qa[4];
                ldmatrix_x4(qa[0], qa[1], qa[2], qa[3], sm_Q_m + q_row * 128 + ((q_col16 ^ (q_row & 7)) << 4));
                int k_col16 = k * 2 + (mat & 1);
                #pragma unroll
                for (int ng = 0; ng < 2; ++ng) {
                    int k_row = k_off + (ng * 2 + (mat >> 1)) * 8 + sub_r;
                    uint32_t kb0[2], kb1[2];
                    ldmatrix_x4(kb0[0], kb0[1], kb1[0], kb1[1], sm_K + k_row * 128 + ((k_col16 ^ (k_row & 7)) << 4));
                    mma_m16n8k32_e4m3(s_reg[ng * 2], qa, kb0, s_reg[ng * 2]);
                    mma_m16n8k32_e4m3(s_reg[ng * 2 + 1], qa, kb1, s_reg[ng * 2 + 1]);
                }
            }
        }

        float rm0 = -1e30f;
        float rm1 = -1e30f;
        uint32_t vmask0 = 0xffu;
        uint32_t vmask1 = 0xffu;

        if (full_valid && !blk_has_rel) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int c0 = k_off + n * 8 + tid * 2;
                float ks0 = sm_k_scale[c0];
                float ks1 = sm_k_scale[c0 + 1];
                s_reg[n][0] *= (ks0 * q_scale0);
                s_reg[n][1] *= (ks1 * q_scale0);
                s_reg[n][2] *= (ks0 * q_scale1);
                s_reg[n][3] *= (ks1 * q_scale1);
                rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
            if (r0 >= M_q) { rm0 = -1e30f; vmask0 = 0u; }
            if (r1 >= M_q) { rm1 = -1e30f; vmask1 = 0u; }
        } else if (full_rel) {
            const int q_pos0 = sp + t0;
            const int q_pos1 = sp + t1;
            const __nv_bfloat16* r0_sm = sm_R + r0 * 16;
            const __nv_bfloat16* r1_sm = sm_R + r1 * 16;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int c0 = k_off + n * 8 + tid * 2;
                float ks0 = sm_k_scale[c0];
                float ks1 = sm_k_scale[c0 + 1];
                s_reg[n][0] *= (ks0 * q_scale0);
                s_reg[n][1] *= (ks1 * q_scale0);
                s_reg[n][2] *= (ks0 * q_scale1);
                s_reg[n][3] *= (ks1 * q_scale1);
                if (inline_tile_rel) {
                    if (r0 < M_q) {
                        int o00 = (q_pos0 - (kb + c0)) - d_min;
                        s_reg[n][0] = fmaf(dot16_bf16_ptr(r0_sm, sm_rel_proj + o00 * 16), log2e, s_reg[n][0]);
                        s_reg[n][1] = fmaf(dot16_bf16_ptr(r0_sm, sm_rel_proj + (o00 - 1) * 16), log2e, s_reg[n][1]);
                    }
                    if (r1 < M_q) {
                        int o10 = (q_pos1 - (kb + c0)) - d_min;
                        s_reg[n][2] = fmaf(dot16_bf16_ptr(r1_sm, sm_rel_proj + o10 * 16), log2e, s_reg[n][2]);
                        s_reg[n][3] = fmaf(dot16_bf16_ptr(r1_sm, sm_rel_proj + (o10 - 1) * 16), log2e, s_reg[n][3]);
                    }
                } else {
                    if (r0 < M_q) {
                        s_reg[n][0] = fmaf(__bfloat162float(rel_pf0[n][0]), log2e, s_reg[n][0]);
                        s_reg[n][1] = fmaf(__bfloat162float(rel_pf0[n][1]), log2e, s_reg[n][1]);
                    }
                    if (r1 < M_q) {
                        s_reg[n][2] = fmaf(__bfloat162float(rel_pf1[n][0]), log2e, s_reg[n][2]);
                        s_reg[n][3] = fmaf(__bfloat162float(rel_pf1[n][1]), log2e, s_reg[n][3]);
                    }
                }
                rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
            if (r0 >= M_q) { rm0 = -1e30f; vmask0 = 0u; }
            if (r1 >= M_q) { rm1 = -1e30f; vmask1 = 0u; }
        } else {
            int q_pos0 = sp + t0;
            int q_pos1 = sp + t1;
            int ks0_win = IS_LOCAL ? max(0, q_pos0 - window_size + 1) : 0;
            int ks1_win = IS_LOCAL ? max(0, q_pos1 - window_size + 1) : 0;
            const __nv_bfloat16* r0_sm = sm_R + r0 * 16;
            const __nv_bfloat16* r1_sm = sm_R + r1 * 16;
            const __nv_bfloat16* rel_row0 = (!inline_tile_rel && rel_logits && rel_extent > 0 && r0 < M_q) ? (rel_logits + ((int64_t)t0 * n_heads + h0) * rel_extent) : nullptr;
            const __nv_bfloat16* rel_row1 = (!inline_tile_rel && rel_logits && rel_extent > 0 && r1 < M_q) ? (rel_logits + ((int64_t)t1 * n_heads + h1) * rel_extent) : nullptr;
            vmask0 = 0u;
            vmask1 = 0u;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int c0 = k_off + n * 8 + tid * 2;
                int c1 = c0 + 1;
                float ks0 = sm_k_scale[c0];
                float ks1 = sm_k_scale[c1];
                s_reg[n][0] *= (ks0 * q_scale0);
                s_reg[n][1] *= (ks1 * q_scale0);
                s_reg[n][2] *= (ks0 * q_scale1);
                s_reg[n][3] *= (ks1 * q_scale1);

                int kp0 = kb + c0;
                int kp1 = kb + c1;
                bool v00 = (r0 < M_q) && (c0 < k_len) && (kp0 >= ks0_win) && (kp0 <= q_pos0);
                bool v01 = (r0 < M_q) && (c1 < k_len) && (kp1 >= ks0_win) && (kp1 <= q_pos0);
                bool v10 = (r1 < M_q) && (c0 < k_len) && (kp0 >= ks1_win) && (kp0 <= q_pos1);
                bool v11 = (r1 < M_q) && (c1 < k_len) && (kp1 >= ks1_win) && (kp1 <= q_pos1);

                if (inline_tile_rel) {
                    int d00 = q_pos0 - kp0;
                    int d01 = q_pos0 - kp1;
                    int d10 = q_pos1 - kp0;
                    int d11 = q_pos1 - kp1;
                    if (v00 && d00 >= 0 && d00 < rel_extent) s_reg[n][0] = fmaf(dot16_bf16_ptr(r0_sm, sm_rel_proj + (d00 - d_min) * 16), log2e, s_reg[n][0]);
                    if (v01 && d01 >= 0 && d01 < rel_extent) s_reg[n][1] = fmaf(dot16_bf16_ptr(r0_sm, sm_rel_proj + (d01 - d_min) * 16), log2e, s_reg[n][1]);
                    if (v10 && d10 >= 0 && d10 < rel_extent) s_reg[n][2] = fmaf(dot16_bf16_ptr(r1_sm, sm_rel_proj + (d10 - d_min) * 16), log2e, s_reg[n][2]);
                    if (v11 && d11 >= 0 && d11 < rel_extent) s_reg[n][3] = fmaf(dot16_bf16_ptr(r1_sm, sm_rel_proj + (d11 - d_min) * 16), log2e, s_reg[n][3]);
                } else {
                    if (rel_row0) {
                        int d00 = q_pos0 - kp0;
                        int d01 = q_pos0 - kp1;
                        if (v00 && d00 >= 0 && d00 < rel_extent) s_reg[n][0] += __bfloat162float(__ldg(&rel_row0[d00])) * log2e;
                        if (v01 && d01 >= 0 && d01 < rel_extent) s_reg[n][1] += __bfloat162float(__ldg(&rel_row0[d01])) * log2e;
                    }
                    if (rel_row1) {
                        int d10 = q_pos1 - kp0;
                        int d11 = q_pos1 - kp1;
                        if (v10 && d10 >= 0 && d10 < rel_extent) s_reg[n][2] += __bfloat162float(__ldg(&rel_row1[d10])) * log2e;
                        if (v11 && d11 >= 0 && d11 < rel_extent) s_reg[n][3] += __bfloat162float(__ldg(&rel_row1[d11])) * log2e;
                    }
                }

                if (!v00) s_reg[n][0] = -1e30f; else vmask0 |= (1u << (2 * n));
                if (!v01) s_reg[n][1] = -1e30f; else vmask0 |= (1u << (2 * n + 1));
                if (!v10) s_reg[n][2] = -1e30f; else vmask1 |= (1u << (2 * n));
                if (!v11) s_reg[n][3] = -1e30f; else vmask1 |= (1u << (2 * n + 1));

                rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
            }
        }

        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

        bool skip0 = (r0 >= M_q) || (rm0 <= -1e29f) || (l0 > 0.0f && rm0 < m0 - 20.0f);
        bool skip1 = (r1 >= M_q) || (rm1 <= -1e29f) || (l1 > 0.0f && rm1 < m1 - 20.0f);
        bool skip_tile = __all_sync(0xffffffff, skip0 && skip1);

        if (!__syncthreads_and(skip_tile)) {
        uint8_t* sm_V_T = sm_K;
        #pragma unroll 2
        for (int idx = tid_blk; idx < 512; idx += NTHREADS) {
            int bk4 = idx >> 5;
            int d4 = idx & 31;
            int bk_base = bk4 << 2;
            int d_base = d4 << 2;
            int d16 = d4 >> 2;
            int d_sub4 = d4 & 3;
            uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 0) * 128 + ((d16 ^ ((bk_base + 0) & 7)) << 4) + (d_sub4 << 2));
            uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 1) * 128 + ((d16 ^ ((bk_base + 1) & 7)) << 4) + (d_sub4 << 2));
            uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 2) * 128 + ((d16 ^ ((bk_base + 2) & 7)) << 4) + (d_sub4 << 2));
            uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 3) * 128 + ((d16 ^ ((bk_base + 3) & 7)) << 4) + (d_sub4 << 2));
            uint32_t t0p = __byte_perm(v0, v1, 0x5140);
            uint32_t t1p = __byte_perm(v2, v3, 0x5140);
            uint32_t t2p = __byte_perm(v0, v1, 0x7362);
            uint32_t t3p = __byte_perm(v2, v3, 0x7362);
            uint32_t r0p = __byte_perm(t0p, t1p, 0x5410);
            uint32_t r1p = __byte_perm(t0p, t1p, 0x7632);
            uint32_t r2p = __byte_perm(t2p, t3p, 0x5410);
            uint32_t r3p = __byte_perm(t2p, t3p, 0x7632);
            int k16 = bk4 >> 2;
            int k_sub4 = bk4 & 3;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 0) * 64 + ((k16 ^ ((d_base + 0) & 3)) << 4) + (k_sub4 << 2)) = r0p;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 1) * 64 + ((k16 ^ ((d_base + 1) & 3)) << 4) + (k_sub4 << 2)) = r1p;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 2) * 64 + ((k16 ^ ((d_base + 2) & 3)) << 4) + (k_sub4 << 2)) = r2p;
            *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 3) * 64 + ((k16 ^ ((d_base + 3) & 3)) << 4) + (k_sub4 << 2)) = r3p;
        }

        float p_sc0 = 0.0f;
        float p_sc1 = 0.0f;
        uint32_t p_reg[4];

        if (!skip_tile) {
            float tv = sm_v_scale[k_off + lane];
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 1));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 2));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 4));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 8));
            tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 16));
            float inv_tv448 = (tv > 0.0f) ? (448.0f / tv) : 0.0f;

            float m0_new = (rm0 > -1e29f) ? fmaxf(m0, rm0) : m0;
            float m1_new = (rm1 > -1e29f) ? fmaxf(m1, rm1) : m1;
            float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
            float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
            float scale_rm0 = (rm0 > -1e29f) ? exp2f(rm0 - m0_new) : 0.0f;
            float scale_rm1 = (rm1 > -1e29f) ? exp2f(rm1 - m1_new) : 0.0f;
            p_sc0 = scale_rm0 * (tv * (1.0f / 448.0f));
            p_sc1 = scale_rm1 * (tv * (1.0f / 448.0f));

            if (l0 > 0.0f && m0_new > m0) {
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    o_acc[c][0] *= alpha0;
                    o_acc[c][1] *= alpha0;
                }
            }
            if (l1 > 0.0f && m1_new > m1) {
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    o_acc[c][2] *= alpha1;
                    o_acc[c][3] *= alpha1;
                }
            }

            float ps0 = 0.0f;
            float ps1 = 0.0f;
            if (full_valid) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int c0 = k_off + n * 8 + tid * 2;
                    float vs0 = sm_v_scale[c0] * inv_tv448;
                    float vs1 = sm_v_scale[c0 + 1] * inv_tv448;
                    float p0 = (r0 < M_q) ? exp2f(s_reg[n][0] - rm0) : 0.0f;
                    float p1 = (r0 < M_q) ? exp2f(s_reg[n][1] - rm0) : 0.0f;
                    float p2 = (r1 < M_q) ? exp2f(s_reg[n][2] - rm1) : 0.0f;
                    float p3 = (r1 < M_q) ? exp2f(s_reg[n][3] - rm1) : 0.0f;
                    ps0 += p0 + p1;
                    ps1 += p2 + p3;
                    s_reg[n][0] = p0 * vs0;
                    s_reg[n][1] = p1 * vs1;
                    s_reg[n][2] = p2 * vs0;
                    s_reg[n][3] = p3 * vs1;
                }
            } else {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int c0 = k_off + n * 8 + tid * 2;
                    float vs0 = sm_v_scale[c0] * inv_tv448;
                    float vs1 = sm_v_scale[c0 + 1] * inv_tv448;
                    float p0 = (vmask0 & (1u << (2 * n)))     ? exp2f(s_reg[n][0] - rm0) : 0.0f;
                    float p1 = (vmask0 & (1u << (2 * n + 1))) ? exp2f(s_reg[n][1] - rm0) : 0.0f;
                    float p2 = (vmask1 & (1u << (2 * n)))     ? exp2f(s_reg[n][2] - rm1) : 0.0f;
                    float p3 = (vmask1 & (1u << (2 * n + 1))) ? exp2f(s_reg[n][3] - rm1) : 0.0f;
                    ps0 += p0 + p1;
                    ps1 += p2 + p3;
                    s_reg[n][0] = p0 * vs0;
                    s_reg[n][1] = p1 * vs1;
                    s_reg[n][2] = p2 * vs0;
                    s_reg[n][3] = p3 * vs1;
                }
            }

            ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
            l0 = l0 * alpha0 + ps0 * scale_rm0;
            l1 = l1 * alpha1 + ps1 * scale_rm1;
            m0 = m0_new;
            m1 = m1_new;

            int src_l0 = base_lane + ((tid & 1) << 1);
            int src_l1 = src_l0 + 1;
            bool hi_half = (tid & 2) != 0;
            uint32_t q0_01 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[0][0], s_reg[0][1]), __NV_SATFINITE, __NV_E4M3)
                           | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[1][0], s_reg[1][1]), __NV_SATFINITE, __NV_E4M3) << 16);
            uint32_t q1_01 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[0][2], s_reg[0][3]), __NV_SATFINITE, __NV_E4M3)
                           | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[1][2], s_reg[1][3]), __NV_SATFINITE, __NV_E4M3) << 16);
            uint32_t q0_23 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[2][0], s_reg[2][1]), __NV_SATFINITE, __NV_E4M3)
                           | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[3][0], s_reg[3][1]), __NV_SATFINITE, __NV_E4M3) << 16);
            uint32_t q1_23 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[2][2], s_reg[2][3]), __NV_SATFINITE, __NV_E4M3)
                           | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[3][2], s_reg[3][3]), __NV_SATFINITE, __NV_E4M3) << 16);

            uint32_t lo0 = __shfl_sync(0xffffffff, q0_01, src_l0);
            uint32_t hi0 = __shfl_sync(0xffffffff, q0_01, src_l1);
            p_reg[0] = __byte_perm(lo0, hi0, hi_half ? 0x7632u : 0x5410u);

            uint32_t lo1 = __shfl_sync(0xffffffff, q1_01, src_l0);
            uint32_t hi1 = __shfl_sync(0xffffffff, q1_01, src_l1);
            p_reg[1] = __byte_perm(lo1, hi1, hi_half ? 0x7632u : 0x5410u);

            uint32_t lo2 = __shfl_sync(0xffffffff, q0_23, src_l0);
            uint32_t hi2 = __shfl_sync(0xffffffff, q0_23, src_l1);
            p_reg[2] = __byte_perm(lo2, hi2, hi_half ? 0x7632u : 0x5410u);

            uint32_t lo3 = __shfl_sync(0xffffffff, q1_23, src_l0);
            uint32_t hi3 = __shfl_sync(0xffffffff, q1_23, src_l1);
            p_reg[3] = __byte_perm(lo3, hi3, hi_half ? 0x7632u : 0x5410u);
        }

        __syncthreads();

        if (!skip_tile) {
            int mat = lane >> 3;
            int sub_r = lane & 7;
            int v_k16 = k_half * 2 + (mat & 1);
            #pragma unroll
            for (int cg = 0; cg < 8; ++cg) {
                float ot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                int v_d = (cg * 2 + (mat >> 1)) * 8 + sub_r;
                uint32_t vb0[2], vb1[2];
                ldmatrix_x4(vb0[0], vb0[1], vb1[0], vb1[1], sm_V_T + v_d * 64 + ((v_k16 ^ (v_d & 3)) << 4));
                mma_m16n8k32_e4m3(ot0, p_reg, vb0, ot0);
                mma_m16n8k32_e4m3(ot1, p_reg, vb1, ot1);
                int c0 = cg * 2;
                o_acc[c0][0] = fmaf(ot0[0], p_sc0, o_acc[c0][0]);
                o_acc[c0][1] = fmaf(ot0[1], p_sc0, o_acc[c0][1]);
                o_acc[c0][2] = fmaf(ot0[2], p_sc1, o_acc[c0][2]);
                o_acc[c0][3] = fmaf(ot0[3], p_sc1, o_acc[c0][3]);
                o_acc[c0 + 1][0] = fmaf(ot1[0], p_sc0, o_acc[c0 + 1][0]);
                o_acc[c0 + 1][1] = fmaf(ot1[1], p_sc0, o_acc[c0 + 1][1]);
                o_acc[c0 + 1][2] = fmaf(ot1[2], p_sc1, o_acc[c0 + 1][2]);
                o_acc[c0 + 1][3] = fmaf(ot1[3], p_sc1, o_acc[c0 + 1][3]);
            }
        }
        if (tile_i + 1 < num_tiles) __syncthreads();
        }
    }

    __syncthreads();

    float* sm_merge_o = reinterpret_cast<float*>(sm_kv_raw);
    float* sm_merge_m = sm_k_scale_buf;
    float* sm_merge_l = sm_k_scale_buf + NWARPS * 16;

    float* my_o_base = sm_merge_o + wid * 2048;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        int col = c * 8 + tid * 2;
        my_o_base[group_id * 128 + col + 0] = o_acc[c][0];
        my_o_base[group_id * 128 + col + 1] = o_acc[c][1];
        my_o_base[(group_id + 8) * 128 + col + 0] = o_acc[c][2];
        my_o_base[(group_id + 8) * 128 + col + 1] = o_acc[c][3];
    }
    if (tid == 0) {
        sm_merge_m[wid * 16 + group_id] = m0;
        sm_merge_m[wid * 16 + group_id + 8] = m1;
        sm_merge_l[wid * 16 + group_id] = l0;
        sm_merge_l[wid * 16 + group_id + 8] = l1;
    }
    __syncthreads();

    if (k_half == 0) {
        const float ln2 = 0.6931471805599453f;
        const int w0 = m_tile * 2;
        const int w1 = w0 + 1;
        for (int r_in = 0; r_in < 16; ++r_in) {
            int r = m_tile * 16 + r_in;
            if (r >= M_q) break;
            float ma = sm_merge_m[w0 * 16 + r_in];
            float la = sm_merge_l[w0 * 16 + r_in];
            float mb = sm_merge_m[w1 * 16 + r_in];
            float lb = sm_merge_l[w1 * 16 + r_in];
            float gm = -1e30f;
            if (la > 0.0f) gm = fmaxf(gm, ma);
            if (lb > 0.0f) gm = fmaxf(gm, mb);
            float sa = (la > 0.0f) ? exp2f(ma - gm) : 0.0f;
            float sb = (lb > 0.0f) ? exp2f(mb - gm) : 0.0f;
            float gl = la * sa + lb * sb;
            int t = r / 3;
            int g = r - t * 3;
            int h = kv_h * 3 + g;
            const float* oa = sm_merge_o + (w0 * 16 + r_in) * 128;
            const float* ob = sm_merge_o + (w1 * 16 + r_in) * 128;
            if (eff_total_splits == 1 && out != nullptr) {
                float gm_ln = (gl > 0.0f) ? (gm * ln2) : -1e30f;
                float sink_logit = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
                float fm = (gl > 0.0f) ? fmaxf(sink_logit, gm_ln) : sink_logit;
                float sc_kv = (gl > 0.0f) ? expf(gm_ln - fm) : 0.0f;
                float inv_l = 1.0f / (expf(sink_logit - fm) + gl * sc_kv);
                float kv_scale = sc_kv * inv_l;
                const __nv_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * 128;
                __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * 128;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = lane + i * 32;
                    float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_ptr[d])));
                    o_ptr[d] = __float2bfloat16((oa[d] * sa + ob[d] * sb) * kv_scale * sig);
                }
            } else {
                float* dst = split_scratch + (((int64_t)t * n_heads + h) * eff_total_splits + eff_s) * 130;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = lane + i * 32;
                    dst[d] = oa[d] * sa + ob[d] * sb;
                }
                if (lane == 0) {
                    dst[128] = (gl > 0.0f) ? (gm * ln2) : -1e30f;
                    dst[129] = gl;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 2) dflash2_block_attn_fp8_tc_gqa4_split_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    int anchor_pos, const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_anchor_pos,
    int blk, int B_seq, int num_splits, int cap, int window_size,
    int n_heads, int n_kv_heads)
{
    constexpr int M_TILES = 2;
    constexpr int NWARPS = 4;
    constexpr int NTHREADS = 128;
    const int s = blockIdx.y;
    int b = 0;
    int kv_h = blockIdx.x;
    if (d_slot_ids != nullptr) {
        b = blockIdx.x / n_kv_heads;
        kv_h = blockIdx.x % n_kv_heads;
        if (b >= B_seq || s >= num_splits) return;
        int slot = d_slot_ids[b];
        int64_t slot_pos_off = static_cast<int64_t>(slot) * cap;
        k_cache_fp8 = k_cache_fp8 + slot_pos_off * n_kv_heads * 128;
        v_cache_fp8 = v_cache_fp8 + slot_pos_off * n_kv_heads * 128;
        k_scale_fp8 = k_scale_fp8 + slot_pos_off * n_kv_heads;
        v_scale_fp8 = v_scale_fp8 + slot_pos_off * n_kv_heads;
        q_blk = q_blk + static_cast<int64_t>(b) * blk * n_heads * 128;
        k_blk = k_blk + static_cast<int64_t>(b) * blk * n_kv_heads * 128;
        v_blk = v_blk + static_cast<int64_t>(b) * blk * n_kv_heads * 128;
        out = out + static_cast<int64_t>(b) * blk * n_heads * 128;
        if (num_splits > 1) {
            split_scratch = split_scratch + static_cast<int64_t>(b) * blk * n_heads * num_splits * 130;
        }
    } else {
        if (kv_h >= n_kv_heads || s >= num_splits) return;
    }

    const int tid_blk = threadIdx.x;
    const int wid = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int M_q = blk * 4;

    const int ap = d_slot_ids ? d_anchor_pos[b] : (d_anchor_pos ? *d_anchor_pos : anchor_pos);
    const int blk_c_start = (ap + 1 > window_size) ? (ap + 1 - window_size) : 0;
    const int c_end = ap;
    const int total_pages = (c_end > blk_c_start) ? (((c_end - blk_c_start) + 63) >> 6) : 0;
    const int pages_per_split = (total_pages + num_splits - 1) / num_splits;
    const int p_start = s * pages_per_split;
    const int p_end = min(total_pages, p_start + pages_per_split);

    if (p_start >= p_end && s > 0) {
        if (tid_blk < M_q) {
            int t = tid_blk >> 2;
            int g = tid_blk & 3;
            int h = kv_h * 4 + g;
            float* dst = split_scratch + (((int64_t)t * n_heads + h) * num_splits + s) * 130;
            dst[128] = -1e30f;
            dst[129] = 0.0f;
        }
        return;
    }

    __shared__ __align__(128) uint8_t sm_kv_raw[32768];
    __shared__ __align__(128) uint8_t sm_V_T[8192];
    __shared__ __align__(128) uint8_t sm_Q[M_TILES * 2048];
    __shared__ float sm_k_scale_buf[128];
    __shared__ float sm_v_scale_buf[128];

    uint8_t* sm_K_buf = sm_kv_raw;
    uint8_t* sm_V_raw_buf = sm_kv_raw + 16384;

    const int m_tile = wid >> 1;
    const int k_half = wid & 1;
    const int k_off = k_half << 5;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int base_lane = group_id << 2;

    const int r0 = m_tile * 16 + group_id;
    const int r1 = m_tile * 16 + group_id + 8;
    const int t0 = r0 >> 2;
    const int g0 = r0 & 3;
    const int h0 = kv_h * 4 + g0;
    const int t1 = r1 >> 2;
    const int g1 = r1 & 3;
    const int h1 = kv_h * 4 + g1;

    float o_acc[16][4];
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        o_acc[c][0] = 0.0f; o_acc[c][1] = 0.0f; o_acc[c][2] = 0.0f; o_acc[c][3] = 0.0f;
    }
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    if (p_start < p_end) {
        uint8_t* sm_Q_m = sm_Q + m_tile * 2048;
        const __nv_bfloat16* q_row0 = (r0 < M_q) ? (q_blk + ((int64_t)t0 * n_heads + h0) * 128) : nullptr;
        const __nv_bfloat16* q_row1 = (r1 < M_q) ? (q_blk + ((int64_t)t1 * n_heads + h1) * 128) : nullptr;

        float q_amax0 = 0.0f;
        float q_amax1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int col = k * 32 + tid * 8;
            if (q_row0) {
                uint4 v = *reinterpret_cast<const uint4*>(q_row0 + col);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(vp[j]);
                    q_amax0 = fmaxf(q_amax0, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            if (q_row1) {
                uint4 v = *reinterpret_cast<const uint4*>(q_row1 + col);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(vp[j]);
                    q_amax1 = fmaxf(q_amax1, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
        }
        q_amax0 = fmaxf(q_amax0, __shfl_xor_sync(0xffffffff, q_amax0, 1));
        q_amax0 = fmaxf(q_amax0, __shfl_xor_sync(0xffffffff, q_amax0, 2));
        q_amax1 = fmaxf(q_amax1, __shfl_xor_sync(0xffffffff, q_amax1, 1));
        q_amax1 = fmaxf(q_amax1, __shfl_xor_sync(0xffffffff, q_amax1, 2));

        float q_scale0 = (q_amax0 > 0.0f) ? (q_amax0 * (1.0f / 448.0f)) : 0.0f;
        float q_scale1 = (q_amax1 > 0.0f) ? (q_amax1 * (1.0f / 448.0f)) : 0.0f;

        if (k_half == 0) {
            float inv_qs0 = (q_scale0 > 0.0f) ? (1.0f / q_scale0) : 0.0f;
            float inv_qs1 = (q_scale1 > 0.0f) ? (1.0f / q_scale1) : 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int col0 = k * 32 + tid * 4;
                int col1 = col0 + 16;
                uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                if (q_row0) {
                    uint2 a = *reinterpret_cast<const uint2*>(q_row0 + col0);
                    uint2 b2 = *reinterpret_cast<const uint2*>(q_row0 + col1);
                    const __nv_bfloat162* ap2 = reinterpret_cast<const __nv_bfloat162*>(&a);
                    const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&b2);
                    float2 f0 = __bfloat1622float2(ap2[0]);
                    float2 f1 = __bfloat1622float2(ap2[1]);
                    float2 f2 = __bfloat1622float2(bp2[0]);
                    float2 f3 = __bfloat1622float2(bp2[1]);
                    q0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_qs0, f0.y * inv_qs0), __NV_SATFINITE, __NV_E4M3)
                       | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_qs0, f1.y * inv_qs0), __NV_SATFINITE, __NV_E4M3) << 16);
                    q2 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_qs0, f2.y * inv_qs0), __NV_SATFINITE, __NV_E4M3)
                       | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_qs0, f3.y * inv_qs0), __NV_SATFINITE, __NV_E4M3) << 16);
                }
                if (q_row1) {
                    uint2 a = *reinterpret_cast<const uint2*>(q_row1 + col0);
                    uint2 b2 = *reinterpret_cast<const uint2*>(q_row1 + col1);
                    const __nv_bfloat162* ap2 = reinterpret_cast<const __nv_bfloat162*>(&a);
                    const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&b2);
                    float2 f0 = __bfloat1622float2(ap2[0]);
                    float2 f1 = __bfloat1622float2(ap2[1]);
                    float2 f2 = __bfloat1622float2(bp2[0]);
                    float2 f3 = __bfloat1622float2(bp2[1]);
                    q1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_qs1, f0.y * inv_qs1), __NV_SATFINITE, __NV_E4M3)
                       | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_qs1, f1.y * inv_qs1), __NV_SATFINITE, __NV_E4M3) << 16);
                    q3 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_qs1, f2.y * inv_qs1), __NV_SATFINITE, __NV_E4M3)
                       | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_qs1, f3.y * inv_qs1), __NV_SATFINITE, __NV_E4M3) << 16);
                }
                int sc0 = ((k * 2) ^ (group_id & 7)) << 4;
                int sc1 = ((k * 2 + 1) ^ (group_id & 7)) << 4;
                *reinterpret_cast<uint32_t*>(sm_Q_m + group_id * 128 + sc0 + tid * 4) = q0;
                *reinterpret_cast<uint32_t*>(sm_Q_m + group_id * 128 + sc1 + tid * 4) = q2;
                *reinterpret_cast<uint32_t*>(sm_Q_m + (group_id + 8) * 128 + sc0 + tid * 4) = q1;
                *reinterpret_cast<uint32_t*>(sm_Q_m + (group_id + 8) * 128 + sc1 + tid * 4) = q3;
            }
        }

        const float log2e = 1.4426950408889634f;
        const float inv_sqrt_d_log2e = rsqrtf(128.0f) * log2e;
        q_scale0 *= inv_sqrt_d_log2e;
        q_scale1 *= inv_sqrt_d_log2e;

        const int num_tiles = p_end - p_start;
        {
            int kb0 = blk_c_start + (p_start << 6);
            int k_len0 = min(64, c_end - kb0);
            int base_pos0 = kb0 % cap;
            if (tid_blk < 64) {
                int bk = tid_blk;
                if (bk < k_len0) {
                    int pos_loc = base_pos0 + bk;
                    if (pos_loc >= cap) pos_loc -= cap;
                    int64_t sc_idx = static_cast<int64_t>(pos_loc) * n_kv_heads + kv_h;
                    cp_async_ca_4(&sm_k_scale_buf[bk], k_scale_fp8 + sc_idx);
                    cp_async_ca_4(&sm_v_scale_buf[bk], v_scale_fp8 + sc_idx);
                } else {
                    sm_k_scale_buf[bk] = 0.0f;
                    sm_v_scale_buf[bk] = 0.0f;
                }
            }
            #pragma unroll
            for (int idx = tid_blk; idx < 512; idx += NTHREADS) {
                int bk = idx >> 3;
                int d16 = idx & 7;
                int swz_d16 = d16 ^ (bk & 7);
                uint8_t* kdst = sm_K_buf + bk * 128 + (swz_d16 << 4);
                uint8_t* vdst = sm_V_raw_buf + bk * 128 + (swz_d16 << 4);
                if (bk < k_len0) {
                    int pos_loc = base_pos0 + bk;
                    if (pos_loc >= cap) pos_loc -= cap;
                    int64_t sc_idx = static_cast<int64_t>(pos_loc) * n_kv_heads + kv_h;
                    cp_async_cg_16(kdst, k_cache_fp8 + sc_idx * 128 + (d16 << 4));
                    cp_async_cg_16(vdst, v_cache_fp8 + sc_idx * 128 + (d16 << 4));
                } else {
                    *reinterpret_cast<uint4*>(kdst) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(vdst) = make_uint4(0, 0, 0, 0);
                }
            }
            cp_async_commit();
        }

        const int max_win_start = (ap + blk > window_size) ? (ap + blk - window_size) : 0;
        const int my_c_start0 = (ap + t0 + 1 > window_size) ? (ap + t0 + 1 - window_size) : 0;
        const int my_c_start1 = (ap + t1 + 1 > window_size) ? (ap + t1 + 1 - window_size) : 0;

        int base_pos_nxt = (blk_c_start + ((p_start + 1) << 6)) % cap;
        for (int tile_i = 0; tile_i < num_tiles; ++tile_i) {
            int page_idx = p_start + tile_i;
            int kb = blk_c_start + (page_idx << 6);
            int k_len = min(64, c_end - kb);
            int cur = tile_i & 1;
            int nxt = cur ^ 1;
            uint8_t* sm_K = sm_K_buf + cur * 8192;
            uint8_t* sm_V_raw = sm_V_raw_buf + cur * 8192;
            float* sm_k_scale = sm_k_scale_buf + cur * 64;
            float* sm_v_scale = sm_v_scale_buf + cur * 64;

            if (tile_i + 1 < num_tiles) {
                int kb_nxt = kb + 64;
                int k_len_nxt = min(64, c_end - kb_nxt);
                uint8_t* sm_K_nxt = sm_K_buf + nxt * 8192;
                uint8_t* sm_V_raw_nxt = sm_V_raw_buf + nxt * 8192;
                float* sm_ks_nxt = sm_k_scale_buf + nxt * 64;
                float* sm_vs_nxt = sm_v_scale_buf + nxt * 64;
                if (tid_blk < 64) {
                    int bk = tid_blk;
                    if (bk < k_len_nxt) {
                        int pos_loc = base_pos_nxt + bk;
                        if (pos_loc >= cap) pos_loc -= cap;
                        int64_t sc_idx = static_cast<int64_t>(pos_loc) * n_kv_heads + kv_h;
                        cp_async_ca_4(&sm_ks_nxt[bk], k_scale_fp8 + sc_idx);
                        cp_async_ca_4(&sm_vs_nxt[bk], v_scale_fp8 + sc_idx);
                    } else {
                        sm_ks_nxt[bk] = 0.0f;
                        sm_vs_nxt[bk] = 0.0f;
                    }
                }
                #pragma unroll
                for (int idx = tid_blk; idx < 512; idx += NTHREADS) {
                    int bk = idx >> 3;
                    int d16 = idx & 7;
                    int swz_d16 = d16 ^ (bk & 7);
                    uint8_t* kdst = sm_K_nxt + bk * 128 + (swz_d16 << 4);
                    uint8_t* vdst = sm_V_raw_nxt + bk * 128 + (swz_d16 << 4);
                    if (bk < k_len_nxt) {
                        int pos_loc = base_pos_nxt + bk;
                        if (pos_loc >= cap) pos_loc -= cap;
                        int64_t sc_idx = static_cast<int64_t>(pos_loc) * n_kv_heads + kv_h;
                        cp_async_cg_16(kdst, k_cache_fp8 + sc_idx * 128 + (d16 << 4));
                        cp_async_cg_16(vdst, v_cache_fp8 + sc_idx * 128 + (d16 << 4));
                    } else {
                        *reinterpret_cast<uint4*>(kdst) = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(vdst) = make_uint4(0, 0, 0, 0);
                    }
                }
                base_pos_nxt += 64;
                if (base_pos_nxt >= cap) base_pos_nxt -= cap;
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int idx = tid_blk; idx < 512; idx += NTHREADS) {
                int bk4 = idx >> 5;
                int d4 = idx & 31;
                int bk_base = bk4 << 2;
                int d_base = d4 << 2;
                int d16 = d4 >> 2;
                int d_sub4 = d4 & 3;
                uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 0) * 128 + ((d16 ^ ((bk_base + 0) & 7)) << 4) + (d_sub4 << 2));
                uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 1) * 128 + ((d16 ^ ((bk_base + 1) & 7)) << 4) + (d_sub4 << 2));
                uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 2) * 128 + ((d16 ^ ((bk_base + 2) & 7)) << 4) + (d_sub4 << 2));
                uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm_V_raw + (bk_base + 3) * 128 + ((d16 ^ ((bk_base + 3) & 7)) << 4) + (d_sub4 << 2));
                uint32_t t0p = __byte_perm(v0, v1, 0x5140);
                uint32_t t1p = __byte_perm(v2, v3, 0x5140);
                uint32_t t2p = __byte_perm(v0, v1, 0x7362);
                uint32_t t3p = __byte_perm(v2, v3, 0x7362);
                uint32_t r0p = __byte_perm(t0p, t1p, 0x5410);
                uint32_t r1p = __byte_perm(t0p, t1p, 0x7632);
                uint32_t r2p = __byte_perm(t2p, t3p, 0x5410);
                uint32_t r3p = __byte_perm(t2p, t3p, 0x7632);
                int k16 = bk4 >> 2;
                int k_sub4 = bk4 & 3;
                *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 0) * 64 + ((k16 ^ ((d_base + 0) & 3)) << 4) + (k_sub4 << 2)) = r0p;
                *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 1) * 64 + ((k16 ^ ((d_base + 1) & 3)) << 4) + (k_sub4 << 2)) = r1p;
                *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 2) * 64 + ((k16 ^ ((d_base + 2) & 3)) << 4) + (k_sub4 << 2)) = r2p;
                *reinterpret_cast<uint32_t*>(sm_V_T + (d_base + 3) * 64 + ((k16 ^ ((d_base + 3) & 3)) << 4) + (k_sub4 << 2)) = r3p;
            }

            float s_reg[4][4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                s_reg[n][0] = 0.0f; s_reg[n][1] = 0.0f; s_reg[n][2] = 0.0f; s_reg[n][3] = 0.0f;
            }
            {
                int mat = lane >> 3;
                int sub_r = lane & 7;
                int q_row = ((mat & 1) << 3) + sub_r;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int q_col16 = k * 2 + ((mat >= 2) ? 1 : 0);
                    uint32_t qa[4];
                    ldmatrix_x4(qa[0], qa[1], qa[2], qa[3], sm_Q_m + q_row * 128 + ((q_col16 ^ (q_row & 7)) << 4));
                    int k_col16 = k * 2 + (mat & 1);
                    #pragma unroll
                    for (int ng = 0; ng < 2; ++ng) {
                        int k_row = k_off + (ng * 2 + (mat >> 1)) * 8 + sub_r;
                        uint32_t kb0[2], kb1[2];
                        ldmatrix_x4(kb0[0], kb0[1], kb1[0], kb1[1], sm_K + k_row * 128 + ((k_col16 ^ (k_row & 7)) << 4));
                        mma_m16n8k32_e4m3(s_reg[ng * 2], qa, kb0, s_reg[ng * 2]);
                        mma_m16n8k32_e4m3(s_reg[ng * 2 + 1], qa, kb1, s_reg[ng * 2 + 1]);
                    }
                }
            }

            const bool full_valid = (k_len == 64) && (kb >= max_win_start);
            float rm0 = -1e30f;
            float rm1 = -1e30f;
            uint32_t vmask0 = 0xffu;
            uint32_t vmask1 = 0xffu;

            if (full_valid) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int c0 = k_off + n * 8 + tid * 2;
                    float ks0 = sm_k_scale[c0];
                    float ks1 = sm_k_scale[c0 + 1];
                    s_reg[n][0] *= (ks0 * q_scale0);
                    s_reg[n][1] *= (ks1 * q_scale0);
                    s_reg[n][2] *= (ks0 * q_scale1);
                    s_reg[n][3] *= (ks1 * q_scale1);
                    rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
                }
                if (r0 >= M_q) { rm0 = -1e30f; vmask0 = 0u; }
                if (r1 >= M_q) { rm1 = -1e30f; vmask1 = 0u; }
            } else {
                vmask0 = 0u;
                vmask1 = 0u;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int c0 = k_off + n * 8 + tid * 2;
                    int c1 = c0 + 1;
                    float ks0 = sm_k_scale[c0];
                    float ks1 = sm_k_scale[c1];
                    s_reg[n][0] *= (ks0 * q_scale0);
                    s_reg[n][1] *= (ks1 * q_scale0);
                    s_reg[n][2] *= (ks0 * q_scale1);
                    s_reg[n][3] *= (ks1 * q_scale1);

                    int kp0 = kb + c0;
                    int kp1 = kb + c1;
                    bool v00 = (r0 < M_q) && (c0 < k_len) && (kp0 >= my_c_start0);
                    bool v01 = (r0 < M_q) && (c1 < k_len) && (kp1 >= my_c_start0);
                    bool v10 = (r1 < M_q) && (c0 < k_len) && (kp0 >= my_c_start1);
                    bool v11 = (r1 < M_q) && (c1 < k_len) && (kp1 >= my_c_start1);

                    if (!v00) s_reg[n][0] = -1e30f; else vmask0 |= (1u << (2 * n));
                    if (!v01) s_reg[n][1] = -1e30f; else vmask0 |= (1u << (2 * n + 1));
                    if (!v10) s_reg[n][2] = -1e30f; else vmask1 |= (1u << (2 * n));
                    if (!v11) s_reg[n][3] = -1e30f; else vmask1 |= (1u << (2 * n + 1));

                    rm0 = fmaxf(rm0, fmaxf(s_reg[n][0], s_reg[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_reg[n][2], s_reg[n][3]));
                }
            }

            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

            bool skip0 = (r0 >= M_q) || (rm0 <= -1e29f) || (l0 > 0.0f && rm0 < m0 - 20.0f);
            bool skip1 = (r1 >= M_q) || (rm1 <= -1e29f) || (l1 > 0.0f && rm1 < m1 - 20.0f);
            bool skip_tile = __all_sync(0xffffffff, skip0 && skip1);

            float p_sc0 = 0.0f;
            float p_sc1 = 0.0f;
            uint32_t p_reg[4];

            if (!skip_tile) {
                float tv = sm_v_scale[k_off + lane];
                tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 1));
                tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 2));
                tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 4));
                tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 8));
                tv = fmaxf(tv, __shfl_xor_sync(0xffffffff, tv, 16));
                float inv_tv448 = (tv > 0.0f) ? (448.0f / tv) : 0.0f;

                float m0_new = (rm0 > -1e29f) ? fmaxf(m0, rm0) : m0;
                float m1_new = (rm1 > -1e29f) ? fmaxf(m1, rm1) : m1;
                float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
                float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
                float scale_rm0 = (rm0 > -1e29f) ? exp2f(rm0 - m0_new) : 0.0f;
                float scale_rm1 = (rm1 > -1e29f) ? exp2f(rm1 - m1_new) : 0.0f;
                p_sc0 = scale_rm0 * (tv * (1.0f / 448.0f));
                p_sc1 = scale_rm1 * (tv * (1.0f / 448.0f));

                if (l0 > 0.0f && m0_new > m0) {
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        o_acc[c][0] *= alpha0;
                        o_acc[c][1] *= alpha0;
                    }
                }
                if (l1 > 0.0f && m1_new > m1) {
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        o_acc[c][2] *= alpha1;
                        o_acc[c][3] *= alpha1;
                    }
                }

                float ps0 = 0.0f;
                float ps1 = 0.0f;
                if (full_valid) {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        int c0 = k_off + n * 8 + tid * 2;
                        float vs0 = sm_v_scale[c0] * inv_tv448;
                        float vs1 = sm_v_scale[c0 + 1] * inv_tv448;
                        float p0 = (r0 < M_q) ? exp2f(s_reg[n][0] - rm0) : 0.0f;
                        float p1 = (r0 < M_q) ? exp2f(s_reg[n][1] - rm0) : 0.0f;
                        float p2 = (r1 < M_q) ? exp2f(s_reg[n][2] - rm1) : 0.0f;
                        float p3 = (r1 < M_q) ? exp2f(s_reg[n][3] - rm1) : 0.0f;
                        ps0 += p0 + p1;
                        ps1 += p2 + p3;
                        s_reg[n][0] = p0 * vs0;
                        s_reg[n][1] = p1 * vs1;
                        s_reg[n][2] = p2 * vs0;
                        s_reg[n][3] = p3 * vs1;
                    }
                } else {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        int c0 = k_off + n * 8 + tid * 2;
                        float vs0 = sm_v_scale[c0] * inv_tv448;
                        float vs1 = sm_v_scale[c0 + 1] * inv_tv448;
                        float p0 = (vmask0 & (1u << (2 * n)))     ? exp2f(s_reg[n][0] - rm0) : 0.0f;
                        float p1 = (vmask0 & (1u << (2 * n + 1))) ? exp2f(s_reg[n][1] - rm0) : 0.0f;
                        float p2 = (vmask1 & (1u << (2 * n)))     ? exp2f(s_reg[n][2] - rm1) : 0.0f;
                        float p3 = (vmask1 & (1u << (2 * n + 1))) ? exp2f(s_reg[n][3] - rm1) : 0.0f;
                        ps0 += p0 + p1;
                        ps1 += p2 + p3;
                        s_reg[n][0] = p0 * vs0;
                        s_reg[n][1] = p1 * vs1;
                        s_reg[n][2] = p2 * vs0;
                        s_reg[n][3] = p3 * vs1;
                    }
                }

                ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
                ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
                ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
                ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
                l0 = l0 * alpha0 + ps0 * scale_rm0;
                l1 = l1 * alpha1 + ps1 * scale_rm1;
                m0 = m0_new;
                m1 = m1_new;

                int src_l0 = base_lane + ((tid & 1) << 1);
                int src_l1 = src_l0 + 1;
                bool hi_half = (tid & 2) != 0;
                uint32_t q0_01 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[0][0], s_reg[0][1]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[1][0], s_reg[1][1]), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q1_01 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[0][2], s_reg[0][3]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[1][2], s_reg[1][3]), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q0_23 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[2][0], s_reg[2][1]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[3][0], s_reg[3][1]), __NV_SATFINITE, __NV_E4M3) << 16);
                uint32_t q1_23 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[2][2], s_reg[2][3]), __NV_SATFINITE, __NV_E4M3)
                               | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s_reg[3][2], s_reg[3][3]), __NV_SATFINITE, __NV_E4M3) << 16);

                uint32_t lo0 = __shfl_sync(0xffffffff, q0_01, src_l0);
                uint32_t hi0 = __shfl_sync(0xffffffff, q0_01, src_l1);
                p_reg[0] = __byte_perm(lo0, hi0, hi_half ? 0x7632u : 0x5410u);

                uint32_t lo1 = __shfl_sync(0xffffffff, q1_01, src_l0);
                uint32_t hi1 = __shfl_sync(0xffffffff, q1_01, src_l1);
                p_reg[1] = __byte_perm(lo1, hi1, hi_half ? 0x7632u : 0x5410u);

                uint32_t lo2 = __shfl_sync(0xffffffff, q0_23, src_l0);
                uint32_t hi2 = __shfl_sync(0xffffffff, q0_23, src_l1);
                p_reg[2] = __byte_perm(lo2, hi2, hi_half ? 0x7632u : 0x5410u);

                uint32_t lo3 = __shfl_sync(0xffffffff, q1_23, src_l0);
                uint32_t hi3 = __shfl_sync(0xffffffff, q1_23, src_l1);
                p_reg[3] = __byte_perm(lo3, hi3, hi_half ? 0x7632u : 0x5410u);
            }

            __syncthreads();

            if (!skip_tile) {
                int mat = lane >> 3;
                int sub_r = lane & 7;
                int v_k16 = k_half * 2 + (mat & 1);
                #pragma unroll
                for (int cg = 0; cg < 8; ++cg) {
                    float ot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float ot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    int v_d = (cg * 2 + (mat >> 1)) * 8 + sub_r;
                    uint32_t vb0[2], vb1[2];
                    ldmatrix_x4(vb0[0], vb0[1], vb1[0], vb1[1], sm_V_T + v_d * 64 + ((v_k16 ^ (v_d & 3)) << 4));
                    mma_m16n8k32_e4m3(ot0, p_reg, vb0, ot0);
                    mma_m16n8k32_e4m3(ot1, p_reg, vb1, ot1);
                    int c0 = cg * 2;
                    o_acc[c0][0] = fmaf(ot0[0], p_sc0, o_acc[c0][0]);
                    o_acc[c0][1] = fmaf(ot0[1], p_sc0, o_acc[c0][1]);
                    o_acc[c0][2] = fmaf(ot0[2], p_sc1, o_acc[c0][2]);
                    o_acc[c0][3] = fmaf(ot0[3], p_sc1, o_acc[c0][3]);
                    o_acc[c0 + 1][0] = fmaf(ot1[0], p_sc0, o_acc[c0 + 1][0]);
                    o_acc[c0 + 1][1] = fmaf(ot1[1], p_sc0, o_acc[c0 + 1][1]);
                    o_acc[c0 + 1][2] = fmaf(ot1[2], p_sc1, o_acc[c0 + 1][2]);
                    o_acc[c0 + 1][3] = fmaf(ot1[3], p_sc1, o_acc[c0 + 1][3]);
                }
            }
        }
    }

    __syncthreads();

    float* sm_merge_o = reinterpret_cast<float*>(sm_kv_raw);
    float* sm_merge_m = reinterpret_cast<float*>(sm_V_T);
    float* sm_merge_l = sm_merge_m + NWARPS * 16;
    __nv_bfloat16* sm_k_blk = reinterpret_cast<__nv_bfloat16*>(sm_V_T + 512);
    __nv_bfloat16* sm_v_blk = sm_k_blk + 8 * 128;

    float* my_o_base = sm_merge_o + wid * 2048;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        int col = c * 8 + tid * 2;
        my_o_base[group_id * 128 + col + 0] = o_acc[c][0];
        my_o_base[group_id * 128 + col + 1] = o_acc[c][1];
        my_o_base[(group_id + 8) * 128 + col + 0] = o_acc[c][2];
        my_o_base[(group_id + 8) * 128 + col + 1] = o_acc[c][3];
    }
    if (tid == 0) {
        sm_merge_m[wid * 16 + group_id] = m0;
        sm_merge_m[wid * 16 + group_id + 8] = m1;
        sm_merge_l[wid * 16 + group_id] = l0;
        sm_merge_l[wid * 16 + group_id + 8] = l1;
    }
    if (s == 0) {
        int blk_u4 = blk * 16;
        for (int idx = tid_blk; idx < blk_u4; idx += NTHREADS) {
            int kk = idx >> 4;
            int col = idx & 15;
            int64_t base = ((int64_t)kk * n_kv_heads + kv_h) * 128;
            reinterpret_cast<uint4*>(sm_k_blk + kk * 128)[col] = reinterpret_cast<const uint4*>(k_blk + base)[col];
            reinterpret_cast<uint4*>(sm_v_blk + kk * 128)[col] = reinterpret_cast<const uint4*>(v_blk + base)[col];
        }
    }
    __syncthreads();

    if (k_half == 0) {
        const float ln2 = 0.6931471805599453f;
        const float inv_sqrt_d = rsqrtf(128.0f);
        const int w0 = m_tile * 2;
        const int w1 = w0 + 1;
        for (int r_in = 0; r_in < 16; ++r_in) {
            int r = m_tile * 16 + r_in;
            if (r >= M_q) break;
            float ma = sm_merge_m[w0 * 16 + r_in];
            float la = sm_merge_l[w0 * 16 + r_in];
            float mb = sm_merge_m[w1 * 16 + r_in];
            float lb = sm_merge_l[w1 * 16 + r_in];
            float gm = -1e30f;
            if (la > 0.0f) gm = fmaxf(gm, ma);
            if (lb > 0.0f) gm = fmaxf(gm, mb);
            float sa = (la > 0.0f) ? exp2f(ma - gm) : 0.0f;
            float sb = (lb > 0.0f) ? exp2f(mb - gm) : 0.0f;
            float gl = la * sa + lb * sb;
            float gm_ln = (gl > 0.0f) ? (gm * ln2) : -1e30f;
            const float* oa = sm_merge_o + (w0 * 16 + r_in) * 128;
            const float* ob = sm_merge_o + (w1 * 16 + r_in) * 128;
            float ov[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                ov[i] = oa[d] * sa + ob[d] * sb;
            }
            int t = r >> 2;
            int g = r & 3;
            int h = kv_h * 4 + g;
            if (s == 0) {
                const __nv_bfloat16* qp = q_blk + ((int64_t)t * n_heads + h) * 128;
                float qv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(qp[lane + i * 32]);
                for (int kk = 0; kk < blk; ++kk) {
                    const __nv_bfloat16* kp = sm_k_blk + kk * 128;
                    const __nv_bfloat16* vp = sm_v_blk + kk * 128;
                    float dot = fmaf(qv[0], __bfloat162float(kp[lane + 0]),
                                fmaf(qv[1], __bfloat162float(kp[lane + 32]),
                                fmaf(qv[2], __bfloat162float(kp[lane + 64]),
                                     qv[3] * __bfloat162float(kp[lane + 96]))));
                    dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d;
                    float nm = fmaxf(gm_ln, dot);
                    float alpha = (gl > 0.0f) ? expf(gm_ln - nm) : 0.0f;
                    float beta = expf(dot - nm);
                    gl = gl * alpha + beta;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ov[i] = ov[i] * alpha + beta * __bfloat162float(vp[lane + i * 32]);
                    }
                    gm_ln = nm;
                }
            }
            if (num_splits == 1) {
                __nv_bfloat16* op = out + ((int64_t)t * n_heads + h) * 128;
                float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    op[lane + i * 32] = __float2bfloat16(ov[i] * inv_l);
                }
            } else {
                float* dst = split_scratch + (((int64_t)t * n_heads + h) * num_splits + s) * 130;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst[lane + i * 32] = ov[i];
                }
                if (lane == 0) {
                    dst[128] = gm_ln;
                    dst[129] = gl;
                }
            }
        }
    }
}

__global__ void dflash2_block_attn_fp8_tc_merge_kernel(
    const float* __restrict__ split_scratch,
    __nv_bfloat16* __restrict__ out,
    int num_splits, int n_heads, int blk)
{
    int h = blockIdx.x;
    int tb = blockIdx.y;
    int b = tb / blk;
    int t = tb % blk;
    int lane = threadIdx.x;
    const float* base = split_scratch + (((int64_t)b * blk + t) * n_heads + h) * num_splits * 130;
    float gm = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = base[s * 130 + 129];
        if (ls > 0.0f) gm = fmaxf(gm, base[s * 130 + 128]);
    }
    float gl = 0.0f;
    float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
        float ls = base[s * 130 + 129];
        if (ls <= 0.0f) continue;
        float sc = expf(base[s * 130 + 128] - gm);
        gl += ls * sc;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ov[i] += base[s * 130 + lane + i * 32] * sc;
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    __nv_bfloat16* op = out + (((int64_t)b * blk + t) * n_heads + h) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        op[lane + i * 32] = __float2bfloat16(ov[i] * inv_l);
    }
}

void launch_dflash2_block_attn_fp8_tc(
    const __nv_bfloat16* q_blk, const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale_fp8, const float* v_scale_fp8,
    __nv_bfloat16* out,
    int anchor_pos, const int32_t* d_slot_ids, const int32_t* d_anchor_pos,
    int blk, int B_seq, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim,
    float* split_scratch, cudaStream_t stream)
{
    if (blk <= 0 || B_seq <= 0 || head_dim != 128 || n_heads != n_kv_heads * 4) return;
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(dflash2_block_attn_fp8_tc_gqa4_split_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        carveout_set = true;
    }
    int num_splits = (B_seq == 1) ? 6 : max(1, min(6, 96 / max(1, n_kv_heads * B_seq)));
    if (split_scratch == nullptr) num_splits = 1;
    if (B_seq == 1 && d_anchor_pos == nullptr) {
        int c_start = (anchor_pos + 1 > window_size) ? (anchor_pos + 1 - window_size) : 0;
        int total_pages = (anchor_pos > c_start) ? (((anchor_pos - c_start) + 63) >> 6) : 1;
        num_splits = max(1, min(num_splits, total_pages));
    }
    dflash2_block_attn_fp8_tc_gqa4_split_kernel<<<dim3(n_kv_heads * B_seq, num_splits), 128, 0, stream>>>(
        q_blk, k_blk, v_blk, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
        out, split_scratch, anchor_pos, d_slot_ids, d_anchor_pos,
        blk, B_seq, num_splits, cap, window_size, n_heads, n_kv_heads);
    if (num_splits > 1) {
        dflash2_block_attn_fp8_tc_merge_kernel<<<dim3(n_heads, blk * B_seq), 32, 0, stream>>>(
            split_scratch, out, num_splits, n_heads, blk);
    }
}

__global__ void __launch_bounds__(128, 2) dflash2_block_attn_bf16_tc_gqa4_split_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    int anchor_pos, const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_anchor_pos,
    int blk, int B_seq, int num_splits, int cap, int window_size,
    int n_heads, int n_kv_heads)
{
    constexpr int M_TILES = 2;
    constexpr int NWARPS = 4;
    constexpr int NTHREADS = 128;
    constexpr int Q_STRIDE = 136;
    const int s = blockIdx.y;
    int b = 0;
    int kv_h = blockIdx.x;
    if (d_slot_ids != nullptr) {
        b = blockIdx.x / n_kv_heads;
        kv_h = blockIdx.x % n_kv_heads;
        if (b >= B_seq || s >= num_splits) return;
        int slot = d_slot_ids[b];
        int64_t slot_off = static_cast<int64_t>(slot) * cap * n_kv_heads * 128;
        k_cache = k_cache + slot_off;
        v_cache = v_cache + slot_off;
        q_blk = q_blk + static_cast<int64_t>(b) * blk * n_heads * 128;
        k_blk = k_blk + static_cast<int64_t>(b) * blk * n_kv_heads * 128;
        v_blk = v_blk + static_cast<int64_t>(b) * blk * n_kv_heads * 128;
        out = out + static_cast<int64_t>(b) * blk * n_heads * 128;
        if (num_splits > 1) {
            split_scratch = split_scratch + static_cast<int64_t>(b) * blk * n_heads * num_splits * 130;
        }
    } else {
        if (kv_h >= n_kv_heads || s >= num_splits) return;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_tile = wid >> 1;
    const int k_half = wid & 1;
    const int M_q = blk * 4;

    const int ap = d_slot_ids ? d_anchor_pos[b] : (d_anchor_pos ? *d_anchor_pos : anchor_pos);
    const int blk_c_start = (ap + 1 > window_size) ? (ap + 1 - window_size) : 0;
    const int c_end = ap;
    const int total_k = max(0, c_end - blk_c_start);
    const int chunk = (total_k + num_splits - 1) / num_splits;
    const int s_start = blk_c_start + s * chunk;
    const int s_end = min(c_end, s_start + chunk);

    if (s_start >= s_end && s > 0) {
        if (tid < M_q) {
            int jj = tid >> 2;
            int gg = tid & 3;
            int hh = kv_h * 4 + gg;
            float* dst = split_scratch + (((int64_t)jj * n_heads + hh) * num_splits + s) * 130;
            dst[128] = -1e30f;
            dst[129] = 0.0f;
        }
        return;
    }

    __shared__ __align__(128) union {
        struct {
            uint16_t q[M_TILES * 16][Q_STRIDE];
            uint16_t k[32][Q_STRIDE];
            uint16_t v[32][Q_STRIDE];
        } qkv;
        struct {
            float o[NWARPS][16][128];
            float m[NWARPS][16];
            float l[NWARPS][16];
        } merge;
    } sm;
    __shared__ __align__(16) __nv_bfloat16 sm_k_blk[8][128];
    __shared__ __align__(16) __nv_bfloat16 sm_v_blk[8][128];

    const float inv_sqrt_d = rsqrtf(128.0f);
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    if (s_start < s_end) {
        for (int idx = tid; idx < M_TILES * 16 * 16; idx += NTHREADS) {
            int r = idx >> 4;
            int c8 = (idx & 15) << 3;
            if (r < M_q) {
                int jj = r >> 2;
                int gg = r & 3;
                int hh = kv_h * 4 + gg;
                *reinterpret_cast<uint4*>(&sm.qkv.q[r][c8]) =
                    *reinterpret_cast<const uint4*>(q_blk + ((int64_t)jj * n_heads + hh) * 128 + c8);
            } else {
                *reinterpret_cast<uint4*>(&sm.qkv.q[r][c8]) = make_uint4(0, 0, 0, 0);
            }
        }

        const int kv_stride = n_kv_heads * 128;
        const int r0 = m_tile * 16 + g;
        const int r1 = r0 + 8;
        const int j0 = r0 >> 2;
        const int j1 = r1 >> 2;
        const int my_c_start0 = (ap + j0 + 1 > window_size) ? (ap + j0 + 1 - window_size) : 0;
        const int my_c_start1 = (ap + j1 + 1 > window_size) ? (ap + j1 + 1 - window_size) : 0;
        const float log2e = 1.4426950408889634f;
        const float inv_sqrt_d_log2e = inv_sqrt_d * log2e;

        auto mma_m16n8k16 = [](float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        };

        for (int k_base = s_start; k_base < s_end; k_base += 32) {
            int tile_len = min(32, s_end - k_base);
            for (int idx = tid; idx < 32 * 16; idx += NTHREADS) {
                int kk = idx >> 4;
                int c8 = (idx & 15) << 3;
                if (kk < tile_len) {
                    int kslot = (k_base + kk) % cap;
                    int64_t base = static_cast<int64_t>(kslot) * kv_stride + kv_h * 128 + c8;
                    *reinterpret_cast<uint4*>(&sm.qkv.k[kk][c8]) = *reinterpret_cast<const uint4*>(k_cache + base);
                    *reinterpret_cast<uint4*>(&sm.qkv.v[kk][c8]) = *reinterpret_cast<const uint4*>(v_cache + base);
                } else {
                    *reinterpret_cast<uint4*>(&sm.qkv.k[kk][c8]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sm.qkv.v[kk][c8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (int kd = 0; kd < 128; kd += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.qkv.q[r0][kd + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.qkv.q[r1][kd + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.qkv.q[r0][kd + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.qkv.q[r1][kd + 8 + 2 * t]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int kr = k_half * 16 + nt * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.qkv.k[kr][kd + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.qkv.k[kr][kd + 8 + 2 * t]);
                    mma_m16n8k16(s_acc[nt], a0, a1, a2, a3, b0, b1);
                }
            }

            int kk00 = k_half * 16 + 2 * t;
            int kk01 = kk00 + 1;
            int kk10 = k_half * 16 + 8 + 2 * t;
            int kk11 = kk10 + 1;

            auto score_fix = [&](float v, int kk, int row_idx, int ks) -> float {
                if (row_idx >= M_q || kk >= tile_len) return -1e30f;
                int kp = k_base + kk;
                if (kp < ks) return -1e30f;
                return v * inv_sqrt_d_log2e;
            };

            float sc0_00 = score_fix(s_acc[0][0], kk00, r0, my_c_start0);
            float sc0_01 = score_fix(s_acc[0][1], kk01, r0, my_c_start0);
            float sc0_10 = score_fix(s_acc[1][0], kk10, r0, my_c_start0);
            float sc0_11 = score_fix(s_acc[1][1], kk11, r0, my_c_start0);

            float rm0 = fmaxf(fmaxf(sc0_00, sc0_01), fmaxf(sc0_10, sc0_11));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            float nm0 = fmaxf(m0, rm0);
            float alpha0 = (l0 > 0.0f && nm0 > -1e20f) ? exp2f(m0 - nm0) : 0.0f;
            float p0_00 = (sc0_00 > -1e20f) ? exp2f(sc0_00 - nm0) : 0.0f;
            float p0_01 = (sc0_01 > -1e20f) ? exp2f(sc0_01 - nm0) : 0.0f;
            float p0_10 = (sc0_10 > -1e20f) ? exp2f(sc0_10 - nm0) : 0.0f;
            float p0_11 = (sc0_11 > -1e20f) ? exp2f(sc0_11 - nm0) : 0.0f;
            float ps0 = p0_00 + p0_01 + p0_10 + p0_11;
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
            l0 = l0 * alpha0 + ps0;
            m0 = nm0;

            float sc1_00 = score_fix(s_acc[0][2], kk00, r1, my_c_start1);
            float sc1_01 = score_fix(s_acc[0][3], kk01, r1, my_c_start1);
            float sc1_10 = score_fix(s_acc[1][2], kk10, r1, my_c_start1);
            float sc1_11 = score_fix(s_acc[1][3], kk11, r1, my_c_start1);

            float rm1 = fmaxf(fmaxf(sc1_00, sc1_01), fmaxf(sc1_10, sc1_11));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            float nm1 = fmaxf(m1, rm1);
            float alpha1 = (l1 > 0.0f && nm1 > -1e20f) ? exp2f(m1 - nm1) : 0.0f;
            float p1_00 = (sc1_00 > -1e20f) ? exp2f(sc1_00 - nm1) : 0.0f;
            float p1_01 = (sc1_01 > -1e20f) ? exp2f(sc1_01 - nm1) : 0.0f;
            float p1_10 = (sc1_10 > -1e20f) ? exp2f(sc1_10 - nm1) : 0.0f;
            float p1_11 = (sc1_11 > -1e20f) ? exp2f(sc1_11 - nm1) : 0.0f;
            float ps1 = p1_00 + p1_01 + p1_10 + p1_11;
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
            l1 = l1 * alpha1 + ps1;
            m1 = nm1;

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            __nv_bfloat162 b2_0 = __floats2bfloat162_rn(p0_00, p0_01);
            __nv_bfloat162 b2_1 = __floats2bfloat162_rn(p1_00, p1_01);
            __nv_bfloat162 b2_2 = __floats2bfloat162_rn(p0_10, p0_11);
            __nv_bfloat162 b2_3 = __floats2bfloat162_rn(p1_10, p1_11);
            uint32_t pa0 = *reinterpret_cast<uint32_t*>(&b2_0);
            uint32_t pa1 = *reinterpret_cast<uint32_t*>(&b2_1);
            uint32_t pa2 = *reinterpret_cast<uint32_t*>(&b2_2);
            uint32_t pa3 = *reinterpret_cast<uint32_t*>(&b2_3);

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int col = dt * 8 + g;
                uint32_t vb0 = static_cast<uint32_t>(sm.qkv.v[kk00][col]) |
                               (static_cast<uint32_t>(sm.qkv.v[kk01][col]) << 16);
                uint32_t vb1 = static_cast<uint32_t>(sm.qkv.v[kk10][col]) |
                               (static_cast<uint32_t>(sm.qkv.v[kk11][col]) << 16);
                mma_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, vb0, vb1);
            }
            __syncthreads();
        }
    }

    __syncthreads();

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int c0 = dt * 8 + 2 * t;
        sm.merge.o[wid][g][c0] = o_acc[dt][0];
        sm.merge.o[wid][g][c0 + 1] = o_acc[dt][1];
        sm.merge.o[wid][g + 8][c0] = o_acc[dt][2];
        sm.merge.o[wid][g + 8][c0 + 1] = o_acc[dt][3];
    }
    if (t == 0) {
        sm.merge.m[wid][g] = m0;
        sm.merge.l[wid][g] = l0;
        sm.merge.m[wid][g + 8] = m1;
        sm.merge.l[wid][g + 8] = l1;
    }
    if (s == 0) {
        int blk_u4 = blk * 16;
        for (int idx = tid; idx < blk_u4; idx += NTHREADS) {
            int kk = idx >> 4;
            int col = idx & 15;
            int64_t base = ((int64_t)kk * n_kv_heads + kv_h) * 128;
            reinterpret_cast<uint4*>(sm_k_blk[kk])[col] = reinterpret_cast<const uint4*>(k_blk + base)[col];
            reinterpret_cast<uint4*>(sm_v_blk[kk])[col] = reinterpret_cast<const uint4*>(v_blk + base)[col];
        }
    }
    __syncthreads();

    const float ln2 = 0.6931471805599453f;
    for (int r = wid; r < M_q; r += NWARPS) {
        int mt = r >> 4;
        int ri = r & 15;
        int w0 = mt * 2;
        int w1 = mt * 2 + 1;
        float ma = sm.merge.m[w0][ri];
        float la = sm.merge.l[w0][ri];
        float mb = sm.merge.m[w1][ri];
        float lb = sm.merge.l[w1][ri];
        float gm = -1e30f;
        if (la > 0.0f) gm = fmaxf(gm, ma);
        if (lb > 0.0f) gm = fmaxf(gm, mb);
        float sa = (la > 0.0f) ? exp2f(ma - gm) : 0.0f;
        float sb = (lb > 0.0f) ? exp2f(mb - gm) : 0.0f;
        float gl = la * sa + lb * sb;
        float gm_ln = (gl > 0.0f) ? (gm * ln2) : -1e30f;
        float ov[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            ov[i] = sm.merge.o[w0][ri][d] * sa + sm.merge.o[w1][ri][d] * sb;
        }
        int jj = r >> 2;
        int gg = r & 3;
        int hh = kv_h * 4 + gg;
        if (s == 0) {
            const __nv_bfloat16* qp = q_blk + ((int64_t)jj * n_heads + hh) * 128;
            float qv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(qp[lane + i * 32]);
            for (int kk = 0; kk < blk; ++kk) {
                const __nv_bfloat16* kp = sm_k_blk[kk];
                const __nv_bfloat16* vp = sm_v_blk[kk];
                float dot = fmaf(qv[0], __bfloat162float(kp[lane + 0]),
                            fmaf(qv[1], __bfloat162float(kp[lane + 32]),
                            fmaf(qv[2], __bfloat162float(kp[lane + 64]),
                                 qv[3] * __bfloat162float(kp[lane + 96]))));
                dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d;
                float nm = fmaxf(gm_ln, dot);
                float alpha = (gl > 0.0f) ? expf(gm_ln - nm) : 0.0f;
                float beta = expf(dot - nm);
                gl = gl * alpha + beta;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ov[i] = ov[i] * alpha + beta * __bfloat162float(vp[lane + i * 32]);
                }
                gm_ln = nm;
            }
        }
        if (num_splits == 1) {
            __nv_bfloat16* op = out + ((int64_t)jj * n_heads + hh) * 128;
            float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                op[lane + i * 32] = __float2bfloat16(ov[i] * inv_l);
            }
        } else {
            float* dst = split_scratch + (((int64_t)jj * n_heads + hh) * num_splits + s) * 130;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dst[lane + i * 32] = ov[i];
            }
            if (lane == 0) {
                dst[128] = gm_ln;
                dst[129] = gl;
            }
        }
    }
}

void launch_dflash2_block_attn_bf16_tc(
    const __nv_bfloat16* q_blk, const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    int anchor_pos, const int32_t* d_slot_ids, const int32_t* d_anchor_pos,
    int blk, int B_seq, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim,
    float* split_scratch, cudaStream_t stream)
{
    if (blk <= 0 || B_seq <= 0 || head_dim != 128 || n_heads != n_kv_heads * 4) return;
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(dflash2_block_attn_bf16_tc_gqa4_split_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        carveout_set = true;
    }
    int num_splits = (B_seq == 1) ? 6 : max(1, min(6, 96 / max(1, n_kv_heads * B_seq)));
    if (split_scratch == nullptr) num_splits = 1;
    if (B_seq == 1 && d_anchor_pos == nullptr) {
        int c_start = (anchor_pos + 1 > window_size) ? (anchor_pos + 1 - window_size) : 0;
        int total_tiles = (anchor_pos > c_start) ? (((anchor_pos - c_start) + 31) >> 5) : 1;
        num_splits = max(1, min(num_splits, total_tiles));
    }
    dflash2_block_attn_bf16_tc_gqa4_split_kernel<<<dim3(n_kv_heads * B_seq, num_splits), 128, 0, stream>>>(
        q_blk, k_blk, v_blk, k_cache, v_cache,
        out, split_scratch, anchor_pos, d_slot_ids, d_anchor_pos,
        blk, B_seq, num_splits, cap, window_size, n_heads, n_kv_heads);
    if (num_splits > 1) {
        dflash2_block_attn_fp8_tc_merge_kernel<<<dim3(n_heads, blk * B_seq), 32, 0, stream>>>(
            split_scratch, out, num_splits, n_heads, blk);
    }
}

static inline void set_attn_fp8_tc_carveout() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(attn_decode_verify_fp8_tc_gqa3_split_kernel<1, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(attn_decode_verify_fp8_tc_gqa3_split_kernel<2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(attn_decode_verify_fp8_tc_gqa3_split_kernel<1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(attn_decode_verify_fp8_tc_gqa3_split_kernel<2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        done = true;
    }
}

void launch_attention(
    const __nv_bfloat16* Q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* rel_logits, const __nv_bfloat16* gate, const __nv_bfloat16* sinks,
    __nv_bfloat16* out, float* split_scratch,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent, cudaStream_t stream,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale_fp8, const float* v_scale_fp8,
    const int32_t* block_table,
    const __nv_bfloat16* R, const __nv_bfloat16* rel_proj,
    int qrgs_stride,
    uint8_t* out_fp8, uint8_t* out_scale_swiz)
{
    if (device_has_fp8_tc() && T >= 1 && T <= 10 && head_dim == 128 && n_heads == n_kv_heads * 3 &&
        k_cache_fp8 != nullptr && v_cache_fp8 != nullptr &&
        split_scratch != nullptr && qrgs_stride == 0 &&
        (is_local || block_table != nullptr)) {
        set_attn_fp8_tc_carveout();
        if (is_local) {
            static int cached_sms_la = 0;
            if (cached_sms_la == 0) {
                int sm = 48;
                cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
                cached_sms_la = max(1, sm);
            }
            int num_splits = (n_kv_heads <= 4) ? 12 : ((cached_sms_la >= 96) ? 12 : 6);
            if (!d_pos) {
                int k_start = max(0, start_pos - window_size + 1);
                int total_pages = ((start_pos + T - k_start) + 63) >> 6;
                num_splits = max(1, min(num_splits, total_pages));
            }
            if (T <= 5) {
                attn_decode_verify_fp8_tc_gqa3_split_kernel<1, true><<<dim3(n_kv_heads, num_splits), 64, 0, stream>>>(
                    Q, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                    rel_logits, split_scratch,
                    start_pos, d_pos, T, num_splits,
                    n_heads, n_kv_heads, rel_extent, nullptr,
                    nullptr, 0, 1, cache_cap, window_size,
                    nullptr, nullptr, nullptr, R, rel_proj);
            } else {
                attn_decode_verify_fp8_tc_gqa3_split_kernel<2, true><<<dim3(n_kv_heads, num_splits), 128, 0, stream>>>(
                    Q, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                    rel_logits, split_scratch,
                    start_pos, d_pos, T, num_splits,
                    n_heads, n_kv_heads, rel_extent, nullptr,
                    nullptr, 0, 1, cache_cap, window_size,
                    nullptr, nullptr, nullptr, R, rel_proj);
            }
            attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, T), 32, 0, stream>>>(
                split_scratch, gate, sinks, out, num_splits, n_heads);
            return;
        }
        static const int env_global_splits = (getenv("WARPGRID_GLOBAL_SPLITS") != nullptr) ? atoi(getenv("WARPGRID_GLOBAL_SPLITS")) : 0;
        int num_splits = (env_global_splits > 0) ? env_global_splits : 18;
        if (!d_pos) {
            int total_pages = (start_pos + T + 63) >> 6;
            num_splits = max(1, min(num_splits, total_pages));
        }
        if (T <= 5) {
            attn_decode_verify_fp8_tc_gqa3_split_kernel<1, false><<<dim3(n_kv_heads, num_splits), 64, 0, stream>>>(
                Q, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                rel_logits, split_scratch,
                start_pos, d_pos, T, num_splits,
                n_heads, n_kv_heads, rel_extent, block_table,
                nullptr, 0, 1, 0, 0,
                nullptr, nullptr, nullptr, R, rel_proj);
        } else {
            attn_decode_verify_fp8_tc_gqa3_split_kernel<2, false><<<dim3(n_kv_heads, num_splits), 128, 0, stream>>>(
                Q, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                rel_logits, split_scratch,
                start_pos, d_pos, T, num_splits,
                n_heads, n_kv_heads, rel_extent, block_table,
                nullptr, 0, 1, 0, 0,
                nullptr, nullptr, nullptr, R, rel_proj);
        }
        attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, T), 32, 0, stream>>>(
            split_scratch, gate, sinks, out, num_splits, n_heads);
        return;
    }
    if (T == 1) {
        static int cached_sms_t1 = 0;
        if (cached_sms_t1 == 0) {
            int sm = 48;
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
            cached_sms_t1 = max(1, sm);
        }
        int num_splits = d_pos ? (is_local ? ((cached_sms_t1 >= 96) ? 8 : 4) : ((cached_sms_t1 >= 96) ? 16 : 8)) : 1;
        if (!d_pos) {
            int k_start = is_local ? max(0, start_pos - window_size + 1) : 0;
            int total_k = (start_pos + 1) - k_start;
            if (total_k > 128) num_splits = min(16, (total_k + 63) / 64);
        }
        static int coop_attn_max = -1;
        if (coop_attn_max < 0) {
            int dev = 0, coop = 0, sm = 0, bpsm = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop &&
                cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, (const void*)attn_decode_coop_kernel, 128, 0) == cudaSuccess) {
                coop_attn_max = sm * bpsm;
            } else {
                coop_attn_max = 0;
            }
        }
        if (n_heads * num_splits <= coop_attn_max) {
            void* args[] = {
                &Q, &k_cache, &v_cache, &k_cache_fp8, &v_cache_fp8, &k_scale_fp8, &v_scale_fp8,
                &rel_logits, &gate, &sinks, &out, &split_scratch,
                &start_pos, &d_pos, &num_splits, &cache_cap, &is_local, &window_size,
                &n_heads, &n_kv_heads, &head_dim, &rel_extent, &block_table
            };
            cudaLaunchCooperativeKernel((const void*)attn_decode_coop_kernel, dim3(n_heads, num_splits), dim3(128), args, 0, stream);
            return;
        }
        attn_decode_split_kernel<<<dim3(n_heads, num_splits), 128, 0, stream>>>(
            Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
            rel_logits, split_scratch,
            start_pos, d_pos, num_splits, cache_cap, is_local, window_size,
            n_heads, n_kv_heads, head_dim, rel_extent, block_table);
        attn_decode_merge_kernel<<<n_heads, 32, 0, stream>>>(
            split_scratch, gate, sinks, out, num_splits, n_heads, head_dim);
    } else if (device_has_fp8_tc() && T >= 16 && head_dim == 128 && n_heads == n_kv_heads * 3 &&
               !is_local && k_cache_fp8 != nullptr && v_cache_fp8 != nullptr && block_table != nullptr) {
        static bool smem_set_fa2_fp8 = false;
        const size_t smem_bytes = 76800;
        if (!smem_set_fa2_fp8) {
            cudaFuncSetAttribute(attn_prefill_fa2_fp8_gqa3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            smem_set_fa2_fp8 = true;
        }
        attn_prefill_fa2_fp8_gqa3_kernel<<<dim3((T + 63) / 64, n_kv_heads), 384, smem_bytes, stream>>>(
            Q, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
            rel_logits, gate, sinks, out,
            start_pos, d_pos, T,
            n_heads, n_kv_heads, rel_extent, block_table, R, rel_proj, qrgs_stride,
            out_fp8, out_scale_swiz);
    } else if (T >= 16 && head_dim == 128 && n_heads == n_kv_heads * 3) {
        static bool smem_set_fa2 = false;
        const size_t smem_bytes = 100864;
        if (!smem_set_fa2) {
            cudaFuncSetAttribute(attn_prefill_fa2_gqa3_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            cudaFuncSetAttribute(attn_prefill_fa2_gqa3_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            smem_set_fa2 = true;
        }
        if (k_cache_fp8 != nullptr) {
            attn_prefill_fa2_gqa3_kernel<true><<<dim3((T + 63) / 64, n_kv_heads), 384, smem_bytes, stream>>>(
                Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                rel_logits, gate, sinks, out,
                start_pos, d_pos, T, cache_cap, is_local, window_size,
                n_heads, n_kv_heads, rel_extent, block_table, R, rel_proj, qrgs_stride,
                out_fp8, out_scale_swiz);
        } else {
            attn_prefill_fa2_gqa3_kernel<false><<<dim3((T + 63) / 64, n_kv_heads), 384, smem_bytes, stream>>>(
                Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                rel_logits, gate, sinks, out,
                start_pos, d_pos, T, cache_cap, is_local, window_size,
                n_heads, n_kv_heads, rel_extent, block_table, R, rel_proj, qrgs_stride,
                out_fp8, out_scale_swiz);
        }
    } else if (T >= 16 && head_dim == 128) {
        static bool smem_set = false;
        const size_t smem_bytes = 61440;
        if (!smem_set) {
            cudaFuncSetAttribute(attn_prefill_wmma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            smem_set = true;
        }
        attn_prefill_wmma_kernel<<<dim3(n_heads, (T + 63) / 64), 128, smem_bytes, stream>>>(
            Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
            rel_logits, gate, sinks, out,
            start_pos, d_pos, T, cache_cap, is_local, window_size,
            n_heads, n_kv_heads, rel_extent, block_table);
    } else if (T >= 2 && T <= 15 && head_dim == 128 && n_heads == n_kv_heads * 3 && split_scratch != nullptr) {
        int num_splits = is_local ? 4 : 12;
        attn_small_t_gqa3_split_kernel<<<dim3(n_kv_heads, num_splits), T * 32, 0, stream>>>(
            Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
            rel_logits, split_scratch,
            start_pos, d_pos, T, num_splits, cache_cap, is_local, window_size,
            n_heads, n_kv_heads, rel_extent, block_table);
        attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, T), 32, 0, stream>>>(
            split_scratch, gate, sinks, out, num_splits, n_heads);
    } else {
        attn_small_t_multiwarp_kernel<<<dim3(n_heads, T), 256, 0, stream>>>(
            Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
            rel_logits, gate, sinks, out,
            start_pos, d_pos, T, cache_cap, is_local, window_size,
            n_heads, n_kv_heads, head_dim, rel_extent, block_table);
    }
}

// ============================================================================
// 7. MoE Router (E=128, topK=8, multi-SM uint4 GEMV + topK)
// ============================================================================

// grid = (E/4, T), block = 128 (4 warps, 1 warp per expert, uint4 vectorized)
__global__ void moe_router_logits_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight, // [E, D]
    float* __restrict__ logits,               // [T, E]
    int T, int D, int E)
{
    int t = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + wid;
    if (e >= E || t >= T) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(weight + (int64_t)e * D);
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);
    int k8 = D >> 3;
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 wv = w4[i];
        uint4 xv = x4[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) logits[(int64_t)t * E + e] = acc;
}

__global__ void moe_router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int E, int K, float route_scale)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int e = threadIdx.x;
    int lane = e & 31;
    int wid = e >> 5;
    float score = 0.0f;
    float sel = -1e30f;
    if (e < E) {
        score = 1.0f / (1.0f + expf(-logits[(int64_t)t * E + e]));
        sel = score + bias[e];
    }
    __shared__ float sm_v[4];
    __shared__ int32_t sm_i[4];
    __shared__ int32_t sm_ids[8];
    __shared__ float sm_wts[8];
    __shared__ float sm_scores[128];
    if (e < E) sm_scores[e] = score;

    for (int k = 0; k < K; ++k) {
        float bv = sel;
        int32_t bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
        __syncthreads();
        if (wid == 0 && lane < 4) {
            bv = sm_v[lane];
            bi = sm_i[lane];
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0x0f, bv, off);
                int32_t oi = __shfl_down_sync(0x0f, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                sm_ids[k] = bi;
                sm_wts[k] = sm_scores[bi];
            }
        }
        __syncthreads();
        if (e == sm_ids[k]) sel = -1e30f;
    }
    if (e == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += sm_wts[k];
        float inv_sum = route_scale / (wsum + 1e-20f);
        for (int k = 0; k < K; ++k) {
            topk_ids[(int64_t)t * K + k] = sm_ids[k];
            topk_weights[(int64_t)t * K + k] = sm_wts[k] * inv_sum;
        }
    }
}

__global__ void moe_router_logits_1row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int D, int E)
{
    int e = blockIdx.x;
    if (e >= E) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int d8 = D >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight + (int64_t)e * D);
    float acc = 0.0f;
    for (int i = tid; i < d8; i += 256) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) logits[e] = v;
    }
}

__global__ void moe_router_coop_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ bias,
    float* logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int D, int E, int K, float route_scale)
{
    cg::grid_group grid = cg::this_grid();
    int e = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int d8 = D >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight + (int64_t)e * D);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = tid; i < d8; i += 64) {
        uint4 xv = __ldg(&x4[i]);
        uint4 wv = __ldg(&w4[i]);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 x0 = __bfloat1622float2(xp[0]), w0 = __bfloat1622float2(wp[0]);
        float2 x1 = __bfloat1622float2(xp[1]), w1 = __bfloat1622float2(wp[1]);
        float2 x2 = __bfloat1622float2(xp[2]), w2 = __bfloat1622float2(wp[2]);
        float2 x3 = __bfloat1622float2(xp[3]), w3 = __bfloat1622float2(wp[3]);
        acc0 = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc0))));
        acc1 = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc1))));
    }
    float acc = warp_reduce_sum(acc0 + acc1);
    __shared__ float sm[2];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) logits[e] = sm[0] + sm[1];

    grid.sync();

    if (e != 0 || wid != 0) return;

    // 1-warp (32 lanes x 4 experts = 128) zero-syncthreads register top-K!
    float sc[4], sel[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int idx = lane + j * 32;
        sc[j] = 1.0f / (1.0f + expf(-logits[idx]));
        sel[j] = sc[j] + bias[idx];
    }
    int32_t out_ids[8];
    float out_wts[8];
    for (int k = 0; k < K; ++k) {
        float bv = sel[0];
        int32_t bi = lane;
        float bs = sc[0];
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            int32_t idx = lane + j * 32;
            if (sel[j] > bv || (sel[j] == bv && idx < bi)) {
                bv = sel[j]; bi = idx; bs = sc[j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
            float os = __shfl_down_sync(0xffffffff, bs, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
        }
        int32_t win_id = __shfl_sync(0xffffffff, bi, 0);
        if (lane == 0) {
            out_ids[k] = win_id;
            out_wts[k] = bs;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (lane + j * 32 == win_id) sel[j] = -1e30f;
        }
    }
    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += out_wts[k];
        float inv_sum = route_scale / (wsum + 1e-20f);
        for (int k = 0; k < K; ++k) {
            topk_ids[k] = out_ids[k];
            topk_weights[k] = out_wts[k] * inv_sum;
        }
    }
}

void launch_moe_router(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* bias,
    float* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int T, int D, int E, int K, float route_scale, cudaStream_t stream)
{
    static int coop_router_ok = -1;
    if (coop_router_ok < 0) coop_router_ok = can_launch_coop((const void*)moe_router_coop_t1_kernel, 64, 128) ? 1 : 0;
    if (T == 1 && E == 128 && K <= 8 && (D & 7) == 0 && coop_router_ok == 1) {
        void* args[] = {
            &x, &weight, &bias, &logits_scratch, &topk_ids, &topk_weights,
            &D, &E, &K, &route_scale
        };
        cudaLaunchCooperativeKernel((const void*)moe_router_coop_t1_kernel, dim3(E), dim3(64), args, 0, stream);
        return;
    }
    if (T == 1 && E <= 256 && (D & 7) == 0) {
        moe_router_logits_1row_kernel<<<E, 256, 0, stream>>>(x, weight, logits_scratch, D, E);
    } else {
        moe_router_logits_kernel<<<dim3((E + 3) / 4, T), 128, 0, stream>>>(x, weight, logits_scratch, T, D, E);
    }
    moe_router_topk_kernel<<<T, 128, 0, stream>>>(logits_scratch, bias, topk_ids, topk_weights, T, E, K, route_scale);
}

void launch_moe_router_topk(
    const float* logits, const float* bias,
    int32_t* topk_ids, float* topk_weights,
    int T, int E, int K, float route_scale, cudaStream_t stream)
{
    moe_router_topk_kernel<<<T, 128, 0, stream>>>(logits, bias, topk_ids, topk_weights, T, E, K, route_scale);
}

// ============================================================================
// 8. MoE NVFP4 Kernels (Blackwell cvt.rn.f16x2.e2m1x2 + uint4 loads)
// ============================================================================

__global__ void moe_nvfp4_w13_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const int32_t* __restrict__ topk_ids,       // [T, K]
    const float* __restrict__ topk_weights,     // [T, K]
    const uint8_t* __restrict__ w13_u8,         // [E, 2*inter, D/2]
    const uint8_t* __restrict__ w13_scale,      // [E, 2*inter, D/16]
    const float* __restrict__ w13_amax,         // [E]
    const float* __restrict__ w13_denom,        // [1]
    float* __restrict__ act_out,                // [T * K, inter]
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int tk = blockIdx.y;
    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + wid;
    if (j >= inter) return;

    float gscale = w13_amax[expert] / w13_denom[0];
    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t half_D = D / 2;
    int64_t scale_D = D / 16;

    const uint8_t* wg = w13_u8 + ((int64_t)expert * (2 * inter) + row_g) * half_D;
    const uint8_t* wu = w13_u8 + ((int64_t)expert * (2 * inter) + row_u) * half_D;
    const uint8_t* sg = w13_scale + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale + ((int64_t)expert * (2 * inter) + row_u) * scale_D;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk = lane; blk < scale_D; blk += 32) {
        float bsg = e4m3_to_f32(sg[blk]);
        float bsu = e4m3_to_f32(su[blk]);
        uint2 bg = *reinterpret_cast<const uint2*>(wg + blk * 8);
        uint2 bu = *reinterpret_cast<const uint2*>(wu + blk * 8);
        uint4 x0 = xr4[blk * 2 + 0];
        uint4 x1 = xr4[blk * 2 + 1];
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        float lg = 0.0f, lu = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf = __bfloat1622float2(xp0[b]);
            float2 gf = e2m1x2_to_f32x2((bg.x >> (b * 8)) & 0xFF);
            float2 uf = e2m1x2_to_f32x2((bu.x >> (b * 8)) & 0xFF);
            lg = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, lg));
            lu = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, lu));
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf = __bfloat1622float2(xp1[b]);
            float2 gf = e2m1x2_to_f32x2((bg.y >> (b * 8)) & 0xFF);
            float2 uf = e2m1x2_to_f32x2((bu.y >> (b * 8)) & 0xFF);
            lg = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, lg));
            lu = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, lu));
        }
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
    const float* __restrict__ act_in,       // [T * K, inter]
    const int32_t* __restrict__ topk_ids,   // [T, K]
    const uint8_t* __restrict__ w2_u8,      // [E, D, inter/2]
    const uint8_t* __restrict__ w2_scale,   // [E, D, inter/16]
    const float* __restrict__ w2_amax,      // [E]
    const float* __restrict__ w2_denom,     // [1]
    __nv_bfloat16* __restrict__ out,        // [T, D]
    int T, int D, int inter, int K)
{
    int t = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    float inv_denom = 1.0f / w2_denom[0];
    int64_t half_I = inter / 2;
    int64_t scale_I = inter / 16;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        float gscale = w2_amax[expert] * inv_denom;
        const uint8_t* w2r = w2_u8 + ((int64_t)expert * D + d) * half_I;
        const uint8_t* s2r = w2_scale + ((int64_t)expert * D + d) * scale_I;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);

        float acc = 0.0f;
        for (int blk = lane; blk < scale_I; blk += 32) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 bw = *reinterpret_cast<const uint2*>(w2r + blk * 8);
            float4 a0 = ar4[blk * 4 + 0];
            float4 a1 = ar4[blk * 4 + 1];
            float4 a2 = ar4[blk * 4 + 2];
            float4 a3 = ar4[blk * 4 + 3];
            float loc = 0.0f;
            float2 f0 = e2m1x2_to_f32x2(bw.x & 0xFF);
            float2 f1 = e2m1x2_to_f32x2((bw.x >> 8) & 0xFF);
            float2 f2 = e2m1x2_to_f32x2((bw.x >> 16) & 0xFF);
            float2 f3 = e2m1x2_to_f32x2((bw.x >> 24) & 0xFF);
            float2 f4 = e2m1x2_to_f32x2(bw.y & 0xFF);
            float2 f5 = e2m1x2_to_f32x2((bw.y >> 8) & 0xFF);
            float2 f6 = e2m1x2_to_f32x2((bw.y >> 16) & 0xFF);
            float2 f7 = e2m1x2_to_f32x2((bw.y >> 24) & 0xFF);
            loc = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a0.z, fmaf(f1.y, a0.w, loc))));
            loc = fmaf(f2.x, a1.x, fmaf(f2.y, a1.y, fmaf(f3.x, a1.z, fmaf(f3.y, a1.w, loc))));
            loc = fmaf(f4.x, a2.x, fmaf(f4.y, a2.y, fmaf(f5.x, a2.z, fmaf(f5.y, a2.w, loc))));
            loc = fmaf(f6.x, a3.x, fmaf(f6.y, a3.y, fmaf(f7.x, a3.z, fmaf(f7.y, a3.w, loc))));
            acc = fmaf(loc, bs, acc);
        }
        acc = warp_reduce_sum(acc) * gscale;
        if (lane == 0) total += acc;
    }
    if (lane == 0) {
        out[(int64_t)t * D + d] = __float2bfloat16(total);
    }
}

__global__ void moe_nvfp4_w2_t1_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __nv_bfloat16* __restrict__ out,
    int D, int inter,
    const __nv_bfloat16* __restrict__ sconv_w,
    __nv_bfloat16* __restrict__ sconv_state,
    const __nv_bfloat16* __restrict__ res_a = nullptr,
    const __nv_bfloat16* __restrict__ res_b = nullptr)
{
    int d = blockIdx.x;
    if (d >= D) return;
    int k = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int expert = topk_ids[k];
    float gscale = w2_amax[expert] / w2_denom[0];
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    const uint8_t* w2r = w2_u8 + ((int64_t)expert * D + d) * half_I;
    const uint8_t* s2r = w2_scale + ((int64_t)expert * D + d) * scale_I;
    const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)k * inter);

    float acc = 0.0f;
    for (int blk = lane; blk < scale_I; blk += 32) {
        float bs = e4m3_to_f32(s2r[blk]);
        uint2 bw = *reinterpret_cast<const uint2*>(w2r + blk * 8);
        float4 a0 = ar4[blk * 4 + 0];
        float4 a1 = ar4[blk * 4 + 1];
        float4 a2 = ar4[blk * 4 + 2];
        float4 a3 = ar4[blk * 4 + 3];
        float2 f0 = e2m1x2_to_f32x2(bw.x & 0xFF);
        float2 f1 = e2m1x2_to_f32x2((bw.x >> 8) & 0xFF);
        float2 f2 = e2m1x2_to_f32x2((bw.x >> 16) & 0xFF);
        float2 f3 = e2m1x2_to_f32x2((bw.x >> 24) & 0xFF);
        float2 f4 = e2m1x2_to_f32x2(bw.y & 0xFF);
        float2 f5 = e2m1x2_to_f32x2((bw.y >> 8) & 0xFF);
        float2 f6 = e2m1x2_to_f32x2((bw.y >> 16) & 0xFF);
        float2 f7 = e2m1x2_to_f32x2((bw.y >> 24) & 0xFF);
        float loc = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a0.z, fmaf(f1.y, a0.w, 0.0f))));
        loc = fmaf(f2.x, a1.x, fmaf(f2.y, a1.y, fmaf(f3.x, a1.z, fmaf(f3.y, a1.w, loc))));
        loc = fmaf(f4.x, a2.x, fmaf(f4.y, a2.y, fmaf(f5.x, a2.z, fmaf(f5.y, a2.w, loc))));
        loc = fmaf(f6.x, a3.x, fmaf(f6.y, a3.y, fmaf(f7.x, a3.z, fmaf(f7.y, a3.w, loc))));
        acc = fmaf(loc, bs, acc);
    }
    acc = warp_reduce_sum(acc) * gscale;
    __shared__ float sm[8];
    if (lane == 0) sm[k] = acc;
    __syncthreads();
    if (k == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) {
            if (sconv_w) {
                float xt = __bfloat162float(__float2bfloat16(v));
                float w0 = __bfloat162float(sconv_w[d * 4 + 0]);
                float w1 = __bfloat162float(sconv_w[d * 4 + 1]);
                float w2 = __bfloat162float(sconv_w[d * 4 + 2]);
                float w3 = __bfloat162float(sconv_w[d * 4 + 3]);
                float s0 = __bfloat162float(sconv_state[0 * D + d]);
                float s1 = __bfloat162float(sconv_state[1 * D + d]);
                float s2 = __bfloat162float(sconv_state[2 * D + d]);
                float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
                __nv_bfloat16 yb = __float2bfloat16(y);
                if (res_a) {
                    if (res_b) {
                        __nv_bfloat16 ab = __float2bfloat16(__bfloat162float(res_a[d]) + __bfloat162float(res_b[d]));
                        out[d] = __float2bfloat16(__bfloat162float(ab) + __bfloat162float(yb));
                    } else {
                        out[d] = __float2bfloat16(__bfloat162float(res_a[d]) + __bfloat162float(yb));
                    }
                } else {
                    out[d] = yb;
                }
                sconv_state[0 * D + d] = __float2bfloat16(s1);
                sconv_state[1 * D + d] = __float2bfloat16(s2);
                sconv_state[2 * D + d] = __float2bfloat16(xt);
            } else {
                out[d] = __float2bfloat16(v);
            }
        }
    }
}

__global__ void moe_nvfp4_w13_16t_kernel(
    const __nv_bfloat16* __restrict__ x,       // [T, D]
    const int32_t* __restrict__ topk_ids,      // [T, K]
    const float* __restrict__ topk_weights,    // [T, K]
    const uint8_t* __restrict__ w13_u8,        // [E, 2*inter, D/2]
    const uint8_t* __restrict__ w13_scale,     // [E, 2*inter, D/16]
    const float* __restrict__ w13_amax,        // [E]
    const float* __restrict__ w13_denom,       // [1]
    float* __restrict__ act_out,               // [T * K, inter]
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int tk = blockIdx.y;
    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];

    int sub_id = threadIdx.x >> 4;   // 0..7 (8 rows per 128-thread block)
    int sub_lane = threadIdx.x & 15; // 0..15 (16 threads/row -> 144/16 = 9 exact iters!)
    int j = blockIdx.x * 8 + sub_id;
    if (j >= inter) return;

    float gscale = w13_amax[expert] / w13_denom[0];
    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;

    const uint8_t* wg = w13_u8 + ((int64_t)expert * (2 * inter) + row_g) * half_D;
    const uint8_t* wu = w13_u8 + ((int64_t)expert * (2 * inter) + row_u) * half_D;
    const uint8_t* sg = w13_scale + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale + ((int64_t)expert * (2 * inter) + row_u) * scale_D;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk = sub_lane; blk < scale_D; blk += 16) {
        float bsg = e4m3_to_f32(sg[blk]);
        float bsu = e4m3_to_f32(su[blk]);
        uint2 bg = *reinterpret_cast<const uint2*>(wg + blk * 8);
        uint2 bu = *reinterpret_cast<const uint2*>(wu + blk * 8);
        uint4 x0 = __ldg(&xr4[blk * 2 + 0]);
        uint4 x1 = __ldg(&xr4[blk * 2 + 1]);
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        float lg = 0.0f, lu = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf = __bfloat1622float2(xp0[b]);
            float2 gf = e2m1x2_to_f32x2((bg.x >> (b * 8)) & 0xFF);
            float2 uf = e2m1x2_to_f32x2((bu.x >> (b * 8)) & 0xFF);
            lg = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, lg));
            lu = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, lu));
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf = __bfloat1622float2(xp1[b]);
            float2 gf = e2m1x2_to_f32x2((bg.y >> (b * 8)) & 0xFF);
            float2 uf = e2m1x2_to_f32x2((bu.y >> (b * 8)) & 0xFF);
            lg = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, lg));
            lu = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, lu));
        }
        acc_g = fmaf(lg, bsg, acc_g);
        acc_u = fmaf(lu, bsu, acc_u);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffff, acc_g, off, 16);
        acc_u += __shfl_down_sync(0xffffffff, acc_u, off, 16);
    }
    if (sub_lane == 0) {
        acc_g *= gscale;
        acc_u *= gscale;
        float sig = 1.0f / (1.0f + __expf(-acc_g));
        float g_cap = tanhf(acc_g / gate_cap) * gate_cap;
        float u_cap = tanhf(acc_u / up_cap) * up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[(int64_t)tk * inter + j] = __bfloat162float(__float2bfloat16(y));
    }
}

__global__ void moe_nvfp4_w2_t1_16t_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __nv_bfloat16* __restrict__ out,
    int D, int inter,
    const __nv_bfloat16* __restrict__ sconv_w,
    __nv_bfloat16* __restrict__ sconv_state,
    const __nv_bfloat16* __restrict__ res_a = nullptr,
    const __nv_bfloat16* __restrict__ res_b = nullptr)
{
    int d = blockIdx.x;
    if (d >= D) return;
    int k = threadIdx.x >> 4;        // 0..7 (8 experts, 16 threads each = 128 threads/block)
    int sub_lane = threadIdx.x & 15; // 0..15 (inter/16 = 80 = 5 * 16 exact!)

    int expert = topk_ids[k];
    float gscale = w2_amax[expert] / w2_denom[0];
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    const uint8_t* w2r = w2_u8 + ((int64_t)expert * D + d) * half_I;
    const uint8_t* s2r = w2_scale + ((int64_t)expert * D + d) * scale_I;
    const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)k * inter);

    float acc = 0.0f;
    for (int blk = sub_lane; blk < scale_I; blk += 16) {
        float bs = e4m3_to_f32(s2r[blk]);
        uint2 bw = *reinterpret_cast<const uint2*>(w2r + blk * 8);
        float4 a0 = __ldg(&ar4[blk * 4 + 0]);
        float4 a1 = __ldg(&ar4[blk * 4 + 1]);
        float4 a2 = __ldg(&ar4[blk * 4 + 2]);
        float4 a3 = __ldg(&ar4[blk * 4 + 3]);
        float2 f0 = e2m1x2_to_f32x2(bw.x & 0xFF);
        float2 f1 = e2m1x2_to_f32x2((bw.x >> 8) & 0xFF);
        float2 f2 = e2m1x2_to_f32x2((bw.x >> 16) & 0xFF);
        float2 f3 = e2m1x2_to_f32x2((bw.x >> 24) & 0xFF);
        float2 f4 = e2m1x2_to_f32x2(bw.y & 0xFF);
        float2 f5 = e2m1x2_to_f32x2((bw.y >> 8) & 0xFF);
        float2 f6 = e2m1x2_to_f32x2((bw.y >> 16) & 0xFF);
        float2 f7 = e2m1x2_to_f32x2((bw.y >> 24) & 0xFF);
        float loc = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a0.z, fmaf(f1.y, a0.w, 0.0f))));
        loc = fmaf(f2.x, a1.x, fmaf(f2.y, a1.y, fmaf(f3.x, a1.z, fmaf(f3.y, a1.w, loc))));
        loc = fmaf(f4.x, a2.x, fmaf(f4.y, a2.y, fmaf(f5.x, a2.z, fmaf(f5.y, a2.w, loc))));
        loc = fmaf(f6.x, a3.x, fmaf(f6.y, a3.y, fmaf(f7.x, a3.z, fmaf(f7.y, a3.w, loc))));
        acc = fmaf(loc, bs, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off, 16);
    __shared__ float sm[8];
    if (sub_lane == 0) sm[k] = acc * gscale;
    __syncthreads();
    if (threadIdx.x < 8) {
        float v = sm[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0x000000ff, v, off, 8);
        if (threadIdx.x == 0) {
            if (sconv_w) {
                float xt = __bfloat162float(__float2bfloat16(v));
                float w0 = __bfloat162float(sconv_w[d * 4 + 0]);
                float w1 = __bfloat162float(sconv_w[d * 4 + 1]);
                float w2 = __bfloat162float(sconv_w[d * 4 + 2]);
                float w3 = __bfloat162float(sconv_w[d * 4 + 3]);
                float s0 = __bfloat162float(sconv_state[0 * D + d]);
                float s1 = __bfloat162float(sconv_state[1 * D + d]);
                float s2 = __bfloat162float(sconv_state[2 * D + d]);
                float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
                __nv_bfloat16 yb = __float2bfloat16(y);
                if (res_a) {
                    if (res_b) {
                        __nv_bfloat16 ab = __float2bfloat16(__bfloat162float(res_a[d]) + __bfloat162float(res_b[d]));
                        out[d] = __float2bfloat16(__bfloat162float(ab) + __bfloat162float(yb));
                    } else {
                        out[d] = __float2bfloat16(__bfloat162float(res_a[d]) + __bfloat162float(yb));
                    }
                } else {
                    out[d] = yb;
                }
                sconv_state[0 * D + d] = __float2bfloat16(s1);
                sconv_state[1 * D + d] = __float2bfloat16(s2);
                sconv_state[2 * D + d] = __float2bfloat16(xt);
            } else {
                out[d] = __float2bfloat16(v);
            }
        }
    }
}

__global__ void moe_nvfp4_w13_8t_u4_bf16out_kernel(
    const __nv_bfloat16* __restrict__ x,       // [1, D]
    const int32_t* __restrict__ topk_ids,      // [1, K]
    const float* __restrict__ topk_weights,    // [1, K]
    const uint8_t* __restrict__ w13_u8,        // [E, 2*inter, D/2]
    const uint8_t* __restrict__ w13_scale,     // [E, 2*inter, D/16]
    const float* __restrict__ w13_amax,        // [E]
    const float* __restrict__ w13_denom,       // [1]
    __nv_bfloat16* __restrict__ act_out,       // [K, inter]
    int D, int inter, float gate_cap, float up_cap)
{
    int tk = blockIdx.y;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];

    int sub_id = threadIdx.x >> 3;   // 0..7 (8 rows per 64-thread block)
    int sub_lane = threadIdx.x & 7;  // 0..7 (8 threads/row -> uint4 = 16B = 128B coalesced!)
    int j = blockIdx.x * 8 + sub_id;
    if (j >= inter) return;

    float gscale = w13_amax[expert] / w13_denom[0];
    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    int64_t pairs_D = scale_D >> 1;

    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_g) * half_D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_u) * half_D);
    const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(w13_scale + ((int64_t)expert * (2 * inter) + row_g) * scale_D);
    const uint16_t* su2 = reinterpret_cast<const uint16_t*>(w13_scale + ((int64_t)expert * (2 * inter) + row_u) * scale_D);
    const uint4* xr4 = reinterpret_cast<const uint4*>(x);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int p = sub_lane; p < pairs_D; p += 8) {
        uint16_t sg_pair = sg2[p];
        uint16_t su_pair = su2[p];
        uint4 bg = wg4[p];
        uint4 bu = wu4[p];
        int blk0 = p * 2;
        uint4 x0 = __ldg(&xr4[blk0 * 2 + 0]);
        uint4 x1 = __ldg(&xr4[blk0 * 2 + 1]);
        uint4 x2 = __ldg(&xr4[blk0 * 2 + 2]);
        uint4 x3 = __ldg(&xr4[blk0 * 2 + 3]);

        // Block 0 (bg.x, bg.y)
        float lg0a = 0.0f, lg0b = 0.0f, lu0a = 0.0f, lu0b = 0.0f;
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf0 = __bfloat1622float2(xp0[b]);
            float2 gf0 = e2m1x2_to_f32x2((bg.x >> (b * 8)) & 0xFF);
            float2 uf0 = e2m1x2_to_f32x2((bu.x >> (b * 8)) & 0xFF);
            lg0a = fmaf(gf0.x, xf0.x, fmaf(gf0.y, xf0.y, lg0a));
            lu0a = fmaf(uf0.x, xf0.x, fmaf(uf0.y, xf0.y, lu0a));
            float2 xf1 = __bfloat1622float2(xp1[b]);
            float2 gf1 = e2m1x2_to_f32x2((bg.y >> (b * 8)) & 0xFF);
            float2 uf1 = e2m1x2_to_f32x2((bu.y >> (b * 8)) & 0xFF);
            lg0b = fmaf(gf1.x, xf1.x, fmaf(gf1.y, xf1.y, lg0b));
            lu0b = fmaf(uf1.x, xf1.x, fmaf(uf1.y, xf1.y, lu0b));
        }
        acc_g = fmaf(lg0a + lg0b, e4m3_to_f32(sg_pair & 0xFF), acc_g);
        acc_u = fmaf(lu0a + lu0b, e4m3_to_f32(su_pair & 0xFF), acc_u);

        // Block 1 (bg.z, bg.w)
        float lg1a = 0.0f, lg1b = 0.0f, lu1a = 0.0f, lu1b = 0.0f;
        const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
        const __nv_bfloat162* xp3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf2 = __bfloat1622float2(xp2[b]);
            float2 gf2 = e2m1x2_to_f32x2((bg.z >> (b * 8)) & 0xFF);
            float2 uf2 = e2m1x2_to_f32x2((bu.z >> (b * 8)) & 0xFF);
            lg1a = fmaf(gf2.x, xf2.x, fmaf(gf2.y, xf2.y, lg1a));
            lu1a = fmaf(uf2.x, xf2.x, fmaf(uf2.y, xf2.y, lu1a));
            float2 xf3 = __bfloat1622float2(xp3[b]);
            float2 gf3 = e2m1x2_to_f32x2((bg.w >> (b * 8)) & 0xFF);
            float2 uf3 = e2m1x2_to_f32x2((bu.w >> (b * 8)) & 0xFF);
            lg1b = fmaf(gf3.x, xf3.x, fmaf(gf3.y, xf3.y, lg1b));
            lu1b = fmaf(uf3.x, xf3.x, fmaf(uf3.y, xf3.y, lu1b));
        }
        acc_g = fmaf(lg1a + lg1b, e4m3_to_f32(sg_pair >> 8), acc_g);
        acc_u = fmaf(lu1a + lu1b, e4m3_to_f32(su_pair >> 8), acc_u);
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffff, acc_g, off, 8);
        acc_u += __shfl_down_sync(0xffffffff, acc_u, off, 8);
    }
    if (sub_lane == 0) {
        acc_g *= gscale;
        acc_u *= gscale;
        float sig = 1.0f / (1.0f + __expf(-acc_g));
        float g_cap = tanhf(acc_g / gate_cap) * gate_cap;
        float u_cap = tanhf(acc_u / up_cap) * up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[(int64_t)tk * inter + j] = __float2bfloat16(y);
    }
}

__global__ void moe_nvfp4_w2_t1_8t_u4_bf16in_kernel(
    const __nv_bfloat16* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __nv_bfloat16* __restrict__ out,
    int D, int inter,
    const __nv_bfloat16* __restrict__ sconv_w,
    __nv_bfloat16* __restrict__ sconv_state,
    const __nv_bfloat16* __restrict__ res_a = nullptr,
    const __nv_bfloat16* __restrict__ res_b = nullptr)
{
    int d = blockIdx.x;
    if (d >= D) return;
    int k = threadIdx.x >> 3;        // 0..7 (8 experts, 8 threads each = 64 threads/block!)
    int sub_lane = threadIdx.x & 7;  // 0..7 (uint4 = 16B -> 8*16B = 128B coalesced!)

    int expert = topk_ids[k];
    float gscale = w2_amax[expert] / w2_denom[0];
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    int64_t pairs_I = scale_I >> 1;
    const uint4* w2_4 = reinterpret_cast<const uint4*>(w2_u8 + ((int64_t)expert * D + d) * half_I);
    const uint16_t* s2_2 = reinterpret_cast<const uint16_t*>(w2_scale + ((int64_t)expert * D + d) * scale_I);
    const uint4* ar4 = reinterpret_cast<const uint4*>(act_in + (int64_t)k * inter);

    float acc = 0.0f;
    #pragma unroll
    for (int p = sub_lane; p < pairs_I; p += 8) {
        uint16_t sp = s2_2[p];
        uint4 bw = w2_4[p];
        int blk0 = p * 2;
        uint4 a0 = __ldg(&ar4[blk0 * 2 + 0]);
        uint4 a1 = __ldg(&ar4[blk0 * 2 + 1]);
        uint4 a2 = __ldg(&ar4[blk0 * 2 + 2]);
        uint4 a3 = __ldg(&ar4[blk0 * 2 + 3]);

        const __nv_bfloat162* ap0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
        const __nv_bfloat162* ap1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
        float loc0a = 0.0f, loc0b = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 af0 = __bfloat1622float2(ap0[b]);
            float2 wf0 = e2m1x2_to_f32x2((bw.x >> (b * 8)) & 0xFF);
            loc0a = fmaf(wf0.x, af0.x, fmaf(wf0.y, af0.y, loc0a));
            float2 af1 = __bfloat1622float2(ap1[b]);
            float2 wf1 = e2m1x2_to_f32x2((bw.y >> (b * 8)) & 0xFF);
            loc0b = fmaf(wf1.x, af1.x, fmaf(wf1.y, af1.y, loc0b));
        }
        acc = fmaf(loc0a + loc0b, e4m3_to_f32(sp & 0xFF), acc);

        const __nv_bfloat162* ap2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
        const __nv_bfloat162* ap3 = reinterpret_cast<const __nv_bfloat162*>(&a3);
        float loc1a = 0.0f, loc1b = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 af2 = __bfloat1622float2(ap2[b]);
            float2 wf2 = e2m1x2_to_f32x2((bw.z >> (b * 8)) & 0xFF);
            loc1a = fmaf(wf2.x, af2.x, fmaf(wf2.y, af2.y, loc1a));
            float2 af3 = __bfloat1622float2(ap3[b]);
            float2 wf3 = e2m1x2_to_f32x2((bw.w >> (b * 8)) & 0xFF);
            loc1b = fmaf(wf3.x, af3.x, fmaf(wf3.y, af3.y, loc1b));
        }
        acc = fmaf(loc1a + loc1b, e4m3_to_f32(sp >> 8), acc);
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off, 8);
    __shared__ float sm[8];
    if (sub_lane == 0) sm[k] = acc * gscale;
    __syncthreads();
    if (threadIdx.x < 8) {
        float v = sm[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0x000000ff, v, off, 8);
        if (threadIdx.x == 0) {
            if (sconv_w) {
                float xt = __bfloat162float(__float2bfloat16(v));
                float w0 = __bfloat162float(sconv_w[d * 4 + 0]);
                float w1 = __bfloat162float(sconv_w[d * 4 + 1]);
                float w2 = __bfloat162float(sconv_w[d * 4 + 2]);
                float w3 = __bfloat162float(sconv_w[d * 4 + 3]);
                float s0 = __bfloat162float(sconv_state[0 * D + d]);
                float s1 = __bfloat162float(sconv_state[1 * D + d]);
                float s2 = __bfloat162float(sconv_state[2 * D + d]);
                float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
                __nv_bfloat16 yb = __float2bfloat16(y);
                if (res_a) {
                    if (res_b) {
                        __nv_bfloat16 ab = __float2bfloat16(__bfloat162float(res_a[d]) + __bfloat162float(res_b[d]));
                        out[d] = __float2bfloat16(__bfloat162float(ab) + __bfloat162float(yb));
                    } else {
                        out[d] = __float2bfloat16(__bfloat162float(res_a[d]) + __bfloat162float(yb));
                    }
                } else {
                    out[d] = yb;
                }
                sconv_state[0 * D + d] = __float2bfloat16(s1);
                sconv_state[1 * D + d] = __float2bfloat16(s2);
                sconv_state[2 * D + d] = __float2bfloat16(xt);
            } else {
                out[d] = __float2bfloat16(v);
            }
        }
    }
}

void launch_moe_nvfp4(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    float* act_scratch, __nv_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, cudaStream_t stream,
    const __nv_bfloat16* sconv_w, __nv_bfloat16* sconv_state,
    const __nv_bfloat16* res_a, const __nv_bfloat16* res_b)
{
    if (T == 1 && K == 8 && (D & 255) == 0 && (inter & 255) == 0) {
        __nv_bfloat16* act_bf16 = reinterpret_cast<__nv_bfloat16*>(act_scratch);
        moe_nvfp4_w13_8t_u4_bf16out_kernel<<<dim3((inter + 7) / 8, K), 64, 0, stream>>>(
            x, topk_ids, topk_weights, w13_u8, w13_scale_e4m3, w13_amax, w13_denom,
            act_bf16, D, inter, gate_cap, up_cap);
        moe_nvfp4_w2_t1_8t_u4_bf16in_kernel<<<D, 64, 0, stream>>>(
            act_bf16, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom, out, D, inter,
            sconv_w, sconv_state, res_a, res_b);
        return;
    }
    if ((D & 255) == 0) {
        moe_nvfp4_w13_16t_kernel<<<dim3((inter + 7) / 8, T * K), 128, 0, stream>>>(
            x, topk_ids, topk_weights, w13_u8, w13_scale_e4m3, w13_amax, w13_denom,
            act_scratch, T, D, inter, K, gate_cap, up_cap);
    } else {
        moe_nvfp4_w13_kernel<<<dim3((inter + 3) / 4, T * K), 128, 0, stream>>>(
            x, topk_ids, topk_weights, w13_u8, w13_scale_e4m3, w13_amax, w13_denom,
            act_scratch, T, D, inter, K, gate_cap, up_cap);
    }
    if (T == 1 && K == 8) {
        if ((inter & 255) == 0) {
            moe_nvfp4_w2_t1_16t_kernel<<<D, 128, 0, stream>>>(
                act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom, out, D, inter,
                sconv_w, sconv_state, res_a, res_b);
        } else {
            moe_nvfp4_w2_t1_kernel<<<D, 256, 0, stream>>>(
                act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom, out, D, inter,
                sconv_w, sconv_state, res_a, res_b);
        }
    } else {
        moe_nvfp4_w2_kernel<<<dim3((D + 3) / 4, T), 128, 0, stream>>>(
            act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
            out, T, D, inter, K);
    }
}

// ============================================================================
// 9. MoE MXFP8 Kernels (L20-L23, uint4 coalesced loads)
// ============================================================================

__global__ void moe_mxfp8_w13_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_e4m3,      // [E, 2*inter, D]
    const uint8_t* __restrict__ w13_scale_u8,  // [E, 2*inter, D/32]
    float* __restrict__ act_out,               // [T * K, inter]
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int tk = blockIdx.y;
    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + wid;
    if (j >= inter) return;

    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t scale_D = D / 32;

    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_e4m3 + ((int64_t)expert * (2 * inter) + row_g) * D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_e4m3 + ((int64_t)expert * (2 * inter) + row_u) * D);
    const uint8_t* sg = w13_scale_u8 + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale_u8 + ((int64_t)expert * (2 * inter) + row_u) * scale_D;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int blk = lane; blk < scale_D; blk += 32) {
        float bsg = ue8m0_to_f32(sg[blk]);
        float bsu = ue8m0_to_f32(su[blk]);
        float lg = 0.0f, lu = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 bg = wg4[blk * 2 + h];
            uint4 bu = wu4[blk * 2 + h];
            uint4 xv0 = xr4[blk * 4 + h * 2 + 0];
            uint4 xv1 = xr4[blk * 4 + h * 2 + 1];
            const uint8_t* gbytes = reinterpret_cast<const uint8_t*>(&bg);
            const uint8_t* ubytes = reinterpret_cast<const uint8_t*>(&bu);
            const __nv_bfloat16* x0 = reinterpret_cast<const __nv_bfloat16*>(&xv0);
            const __nv_bfloat16* x1 = reinterpret_cast<const __nv_bfloat16*>(&xv1);
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                float xf = __bfloat162float(x0[n]);
                lg = fmaf(e4m3_to_f32(gbytes[n]), xf, lg);
                lu = fmaf(e4m3_to_f32(ubytes[n]), xf, lu);
            }
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                float xf = __bfloat162float(x1[n]);
                lg = fmaf(e4m3_to_f32(gbytes[8 + n]), xf, lg);
                lu = fmaf(e4m3_to_f32(ubytes[8 + n]), xf, lu);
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
    const uint8_t* __restrict__ w2_e4m3,       // [E, D, inter]
    const uint8_t* __restrict__ w2_scale_u8,   // [E, D, inter/32]
    __nv_bfloat16* __restrict__ out,
    int T, int D, int inter, int K)
{
    int t = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    int64_t scale_I = inter / 32;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        const uint4* w2_4 = reinterpret_cast<const uint4*>(w2_e4m3 + ((int64_t)expert * D + d) * inter);
        const uint8_t* s2r = w2_scale_u8 + ((int64_t)expert * D + d) * scale_I;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);
        float acc = 0.0f;
        for (int blk = lane; blk < scale_I; blk += 32) {
            float bs = ue8m0_to_f32(s2r[blk]);
            float loc = 0.0f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 bw = w2_4[blk * 2 + h];
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&bw);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float4 av = ar4[blk * 8 + h * 4 + q];
                    loc = fmaf(e4m3_to_f32(wb[q * 4 + 0]), av.x, loc);
                    loc = fmaf(e4m3_to_f32(wb[q * 4 + 1]), av.y, loc);
                    loc = fmaf(e4m3_to_f32(wb[q * 4 + 2]), av.z, loc);
                    loc = fmaf(e4m3_to_f32(wb[q * 4 + 3]), av.w, loc);
                }
            }
            acc = fmaf(loc, bs, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) total += acc;
    }
    if (lane == 0) out[(int64_t)t * D + d] = __float2bfloat16(total);
}

void launch_moe_mxfp8(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    float* act_scratch, __nv_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, cudaStream_t stream)
{
    moe_mxfp8_w13_kernel<<<dim3((inter + 3) / 4, T * K), 128, 0, stream>>>(
        x, topk_ids, topk_weights, w13_e4m3, w13_scale_ue8m0,
        act_scratch, T, D, inter, K, gate_cap, up_cap);
    moe_mxfp8_w2_kernel<<<dim3((D + 3) / 4, T), 128, 0, stream>>>(
        act_scratch, topk_ids, w2_e4m3, w2_scale_ue8m0,
        out, T, D, inter, K);
}

// ============================================================================
// 9a. Small-Batch (T = 2..16) GPU-Deduplicated MoE (Zero Host Sync!)
// ============================================================================

__global__ void build_small_batch_expert_map_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ uniq_scratch,
    float* __restrict__ out_fp32,
    int T, int K, int out_len)
{
    int tid = threadIdx.x;
    for (int i = tid; i < out_len; i += blockDim.x) {
        out_fp32[i] = 0.0f;
    }

    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_uid[128];
    __shared__ int32_t s_tks[128][16];
    __shared__ int32_t s_warp_tot[4];
    __shared__ int32_t s_overflow;

    if (tid < 128) s_cnt[tid] = 0;
    if (tid == 0) s_overflow = 0;
    __syncthreads();

    int total = T * K;
    for (int tk = tid; tk < total; tk += blockDim.x) {
        int e = topk_ids[tk];
        if ((unsigned)e < 128u) {
            int pos = atomicAdd(&s_cnt[e], 1);
            if (pos < 16) s_tks[e][pos] = tk;
        } else {
            s_overflow = 1;
        }
    }
    __syncthreads();

    if (s_overflow) {
        if (tid != 0) return;
        int num_u = 0;
        for (int tk = 0; tk < total; ++tk) {
            int e = topk_ids[tk];
            int found = -1;
            for (int u = 0; u < num_u; ++u) {
                if (uniq_scratch[1 + u * 18] == e) { found = u; break; }
            }
            if (found < 0) {
                found = num_u++;
                uniq_scratch[1 + found * 18] = e;
                uniq_scratch[1 + found * 18 + 1] = 0;
            }
            int cnt = uniq_scratch[1 + found * 18 + 1];
            if (cnt < 16) {
                uniq_scratch[1 + found * 18 + 2 + cnt] = tk;
                uniq_scratch[1 + found * 18 + 1] = cnt + 1;
            }
        }
        uniq_scratch[0] = num_u;
        return;
    }

    if (tid < 128) {
        int lane = tid & 31;
        int wid = tid >> 5;
        int active = (s_cnt[tid] > 0) ? 1 : 0;
        unsigned mask = __ballot_sync(0xffffffffu, active);
        int local_rank = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_warp_tot[wid] = __popc(mask);
        s_uid[tid] = local_rank;
    }
    __syncthreads();

    if (tid < 128) {
        int wid = tid >> 5;
        int base = 0;
        for (int w = 0; w < wid; ++w) base += s_warp_tot[w];
        int cnt = s_cnt[tid];
        if (cnt > 0) {
            int u = base + s_uid[tid];
            int clamped = (cnt < 16) ? cnt : 16;
            int32_t* dst = uniq_scratch + 1 + u * 18;
            dst[0] = tid;
            dst[1] = clamped;
            for (int c = 0; c < clamped; ++c) dst[2 + c] = s_tks[tid][c];
        }
        if (tid == 0) {
            uniq_scratch[0] = s_warp_tot[0] + s_warp_tot[1] + s_warp_tot[2] + s_warp_tot[3];
        }
    }
}

template <int SUBWARP>
__device__ __forceinline__ float subwarp_reduce_sum(float v) {
    #pragma unroll
    for (int off = SUBWARP >> 1; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off, SUBWARP);
    }
    return v;
}

template <int M>
__device__ __forceinline__ void moe_nvfp4_w13_fixed_m(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const uint8_t* __restrict__ sg,
    const uint8_t* __restrict__ su,
    const int32_t* __restrict__ entry,
    __nv_bfloat16* __restrict__ act_out,
    int j, int sub_lane, int64_t scale_D, int D, int inter, int K,
    float gscale, float gate_cap, float up_cap)
{
    int tks[M];
    const uint4* xr4[M];
    float acc_g[M];
    float acc_u[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        tks[m] = entry[2 + m];
        xr4[m] = reinterpret_cast<const uint4*>(x + (int64_t)(tks[m] / K) * D);
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    for (int blk = sub_lane; blk < scale_D; blk += 16) {
        float bsg = e4m3_to_f32(sg[blk]);
        float bsu = e4m3_to_f32(su[blk]);
        uint2 bg = __ldcs(reinterpret_cast<const uint2*>(wg + blk * 8));
        uint2 bu = __ldcs(reinterpret_cast<const uint2*>(wu + blk * 8));

        __nv_bfloat162 gb[8], ub[8];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            gb[b]     = e2m1x2_to_bf16x2((bg.x >> (b * 8)) & 0xFF);
            ub[b]     = e2m1x2_to_bf16x2((bu.x >> (b * 8)) & 0xFF);
            gb[4 + b] = e2m1x2_to_bf16x2((bg.y >> (b * 8)) & 0xFF);
            ub[4 + b] = e2m1x2_to_bf16x2((bu.y >> (b * 8)) & 0xFF);
        }

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            uint4 x0 = __ldg(&xr4[m][blk * 2 + 0]);
            uint4 x1 = __ldg(&xr4[m][blk * 2 + 1]);
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            __nv_bfloat162 sg2 = __hmul2(gb[0], xp0[0]);
            __nv_bfloat162 su2 = __hmul2(ub[0], xp0[0]);
            #pragma unroll
            for (int b = 1; b < 4; ++b) {
                sg2 = __hfma2(gb[b], xp0[b], sg2);
                su2 = __hfma2(ub[b], xp0[b], su2);
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                sg2 = __hfma2(gb[4 + b], xp1[b], sg2);
                su2 = __hfma2(ub[4 + b], xp1[b], su2);
            }
            float2 fg = __bfloat1622float2(sg2);
            float2 fu = __bfloat1622float2(su2);
            acc_g[m] = fmaf(fg.x + fg.y, bsg, acc_g[m]);
            acc_u[m] = fmaf(fu.x + fu.y, bsu, acc_u[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float ag = subwarp_reduce_sum<16>(acc_g[m]) * gscale;
        float au = subwarp_reduce_sum<16>(acc_u[m]) * gscale;
        if (sub_lane == 0) {
            float sig = 1.0f / (1.0f + __expf(-ag));
            float gc = tanhf(ag / gate_cap) * gate_cap;
            float uc = tanhf(au / up_cap) * up_cap;
            float y = (gc * sig * uc) * topk_weights[tks[m]];
            act_out[(int64_t)tks[m] * inter + j] = __float2bfloat16(y);
        }
    }
}

__global__ void moe_small_batch_nvfp4_w13_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    const int32_t* __restrict__ uniq_scratch,
    __nv_bfloat16* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int u = blockIdx.y;
    if (u >= uniq_scratch[0]) return;
    int sub_id = threadIdx.x >> 4;
    int sub_lane = threadIdx.x & 15;
    int j = blockIdx.x * 8 + sub_id;
    if (j >= inter) return;

    const int32_t* entry = uniq_scratch + 1 + u * 18;
    int expert = entry[0];
    int cnt = entry[1];

    float gscale = w13_amax[expert] / w13_denom[0];
    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t half_D = D / 2;
    int64_t scale_D = D / 16;

    const uint8_t* wg = w13_u8 + ((int64_t)expert * (2 * inter) + row_g) * half_D;
    const uint8_t* wu = w13_u8 + ((int64_t)expert * (2 * inter) + row_u) * half_D;
    const uint8_t* sg = w13_scale + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale + ((int64_t)expert * (2 * inter) + row_u) * scale_D;

    if (cnt == 1) { moe_nvfp4_w13_fixed_m<1>(x, topk_weights, wg, wu, sg, su, entry, act_out, j, sub_lane, scale_D, D, inter, K, gscale, gate_cap, up_cap); return; }
    if (cnt == 2) { moe_nvfp4_w13_fixed_m<2>(x, topk_weights, wg, wu, sg, su, entry, act_out, j, sub_lane, scale_D, D, inter, K, gscale, gate_cap, up_cap); return; }
    if (cnt == 3) { moe_nvfp4_w13_fixed_m<3>(x, topk_weights, wg, wu, sg, su, entry, act_out, j, sub_lane, scale_D, D, inter, K, gscale, gate_cap, up_cap); return; }
    if (cnt == 4) { moe_nvfp4_w13_fixed_m<4>(x, topk_weights, wg, wu, sg, su, entry, act_out, j, sub_lane, scale_D, D, inter, K, gscale, gate_cap, up_cap); return; }
    if (cnt == 5) { moe_nvfp4_w13_fixed_m<5>(x, topk_weights, wg, wu, sg, su, entry, act_out, j, sub_lane, scale_D, D, inter, K, gscale, gate_cap, up_cap); return; }
    if (cnt == 6) { moe_nvfp4_w13_fixed_m<6>(x, topk_weights, wg, wu, sg, su, entry, act_out, j, sub_lane, scale_D, D, inter, K, gscale, gate_cap, up_cap); return; }
    if (cnt == 7) { moe_nvfp4_w13_fixed_m<7>(x, topk_weights, wg, wu, sg, su, entry, act_out, j, sub_lane, scale_D, D, inter, K, gscale, gate_cap, up_cap); return; }
    if (cnt == 8) { moe_nvfp4_w13_fixed_m<8>(x, topk_weights, wg, wu, sg, su, entry, act_out, j, sub_lane, scale_D, D, inter, K, gscale, gate_cap, up_cap); return; }

    for (int base = 0; base < cnt; base += 8) {
        int m_cnt = min(8, cnt - base);
        int tks[8];
        const uint4* xr4[8];
        for (int m = 0; m < m_cnt; ++m) {
            tks[m] = entry[2 + base + m];
            xr4[m] = reinterpret_cast<const uint4*>(x + (int64_t)(tks[m] / K) * D);
        }

        float acc_g[8] = {0,0,0,0,0,0,0,0};
        float acc_u[8] = {0,0,0,0,0,0,0,0};

        for (int blk = sub_lane; blk < scale_D; blk += 16) {
            float bsg = e4m3_to_f32(sg[blk]);
            float bsu = e4m3_to_f32(su[blk]);
            uint2 bg = *reinterpret_cast<const uint2*>(wg + blk * 8);
            uint2 bu = *reinterpret_cast<const uint2*>(wu + blk * 8);

            float2 gf[8], uf[8];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                gf[b]     = e2m1x2_to_f32x2((bg.x >> (b * 8)) & 0xFF);
                uf[b]     = e2m1x2_to_f32x2((bu.x >> (b * 8)) & 0xFF);
                gf[4 + b] = e2m1x2_to_f32x2((bg.y >> (b * 8)) & 0xFF);
                uf[4 + b] = e2m1x2_to_f32x2((bu.y >> (b * 8)) & 0xFF);
            }

            for (int m = 0; m < m_cnt; ++m) {
                uint4 x0 = xr4[m][blk * 2 + 0];
                uint4 x1 = xr4[m][blk * 2 + 1];
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float lg = 0.0f, lu = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 xf = __bfloat1622float2(xp0[b]);
                    lg = fmaf(gf[b].x, xf.x, fmaf(gf[b].y, xf.y, lg));
                    lu = fmaf(uf[b].x, xf.x, fmaf(uf[b].y, xf.y, lu));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 xf = __bfloat1622float2(xp1[b]);
                    lg = fmaf(gf[4 + b].x, xf.x, fmaf(gf[4 + b].y, xf.y, lg));
                    lu = fmaf(uf[4 + b].x, xf.x, fmaf(uf[4 + b].y, xf.y, lu));
                }
                acc_g[m] = fmaf(lg, bsg, acc_g[m]);
                acc_u[m] = fmaf(lu, bsu, acc_u[m]);
            }
        }

        for (int m = 0; m < m_cnt; ++m) {
            float ag = subwarp_reduce_sum<16>(acc_g[m]) * gscale;
            float au = subwarp_reduce_sum<16>(acc_u[m]) * gscale;
            if (sub_lane == 0) {
                float sig = 1.0f / (1.0f + __expf(-ag));
                float gc = tanhf(ag / gate_cap) * gate_cap;
                float uc = tanhf(au / up_cap) * up_cap;
                float y = (gc * sig * uc) * topk_weights[tks[m]];
                act_out[(int64_t)tks[m] * inter + j] = __float2bfloat16(y);
            }
        }
    }
}

template <int M>
__device__ __forceinline__ void moe_nvfp4_w2_fixed_m(
    const __nv_bfloat16* __restrict__ act_in,
    const uint8_t* __restrict__ w2r,
    const uint8_t* __restrict__ s2r,
    const int32_t* __restrict__ entry,
    float* __restrict__ out_fp32,
    int d, int sub_lane, int64_t scale_I, int D, int inter, int K, float gscale)
{
    int tks[M];
    const uint4* ar4[M];
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        tks[m] = entry[2 + m];
        ar4[m] = reinterpret_cast<const uint4*>(act_in + (int64_t)tks[m] * inter);
        acc[m] = 0.0f;
    }
    for (int blk = sub_lane; blk < scale_I; blk += 8) {
        float bs = e4m3_to_f32(s2r[blk]);
        uint2 bw = __ldcs(reinterpret_cast<const uint2*>(w2r + blk * 8));
        __nv_bfloat162 fb[8];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            fb[b]     = e2m1x2_to_bf16x2((bw.x >> (b * 8)) & 0xFF);
            fb[4 + b] = e2m1x2_to_bf16x2((bw.y >> (b * 8)) & 0xFF);
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            uint4 a0 = __ldg(&ar4[m][blk * 2 + 0]);
            uint4 a1 = __ldg(&ar4[m][blk * 2 + 1]);
            const __nv_bfloat162* ap0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
            const __nv_bfloat162* ap1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
            __nv_bfloat162 s2 = __hmul2(fb[0], ap0[0]);
            #pragma unroll
            for (int b = 1; b < 4; ++b) {
                s2 = __hfma2(fb[b], ap0[b], s2);
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                s2 = __hfma2(fb[4 + b], ap1[b], s2);
            }
            float2 sf = __bfloat1622float2(s2);
            acc[m] = fmaf(sf.x + sf.y, bs, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = subwarp_reduce_sum<8>(acc[m]) * gscale;
        if (sub_lane == 0) atomicAdd(&out_fp32[(int64_t)(tks[m] / K) * D + d], a);
    }
}

__global__ void moe_small_batch_nvfp4_w2_kernel(
    const __nv_bfloat16* __restrict__ act_in,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    const int32_t* __restrict__ uniq_scratch,
    float* __restrict__ out_fp32,
    int T, int D, int inter, int K)
{
    int u = blockIdx.y;
    if (u >= uniq_scratch[0]) return;
    int sub_id = threadIdx.x >> 3;
    int sub_lane = threadIdx.x & 7;
    int d = blockIdx.x * 16 + sub_id;
    if (d >= D) return;

    const int32_t* entry = uniq_scratch + 1 + u * 18;
    int expert = entry[0];
    int cnt = entry[1];

    float gscale = w2_amax[expert] / w2_denom[0];
    int64_t half_I = inter / 2;
    int64_t scale_I = inter / 16;
    const uint8_t* w2r = w2_u8 + ((int64_t)expert * D + d) * half_I;
    const uint8_t* s2r = w2_scale + ((int64_t)expert * D + d) * scale_I;

    if (cnt == 1) { moe_nvfp4_w2_fixed_m<1>(act_in, w2r, s2r, entry, out_fp32, d, sub_lane, scale_I, D, inter, K, gscale); return; }
    if (cnt == 2) { moe_nvfp4_w2_fixed_m<2>(act_in, w2r, s2r, entry, out_fp32, d, sub_lane, scale_I, D, inter, K, gscale); return; }
    if (cnt == 3) { moe_nvfp4_w2_fixed_m<3>(act_in, w2r, s2r, entry, out_fp32, d, sub_lane, scale_I, D, inter, K, gscale); return; }
    if (cnt == 4) { moe_nvfp4_w2_fixed_m<4>(act_in, w2r, s2r, entry, out_fp32, d, sub_lane, scale_I, D, inter, K, gscale); return; }
    if (cnt == 5) { moe_nvfp4_w2_fixed_m<5>(act_in, w2r, s2r, entry, out_fp32, d, sub_lane, scale_I, D, inter, K, gscale); return; }
    if (cnt == 6) { moe_nvfp4_w2_fixed_m<6>(act_in, w2r, s2r, entry, out_fp32, d, sub_lane, scale_I, D, inter, K, gscale); return; }
    if (cnt == 7) { moe_nvfp4_w2_fixed_m<7>(act_in, w2r, s2r, entry, out_fp32, d, sub_lane, scale_I, D, inter, K, gscale); return; }
    if (cnt == 8) { moe_nvfp4_w2_fixed_m<8>(act_in, w2r, s2r, entry, out_fp32, d, sub_lane, scale_I, D, inter, K, gscale); return; }

    for (int base = 0; base < cnt; base += 8) {
        int m_cnt = min(8, cnt - base);
        int tks[8];
        const uint4* ar4[8];
        for (int m = 0; m < m_cnt; ++m) {
            tks[m] = entry[2 + base + m];
            ar4[m] = reinterpret_cast<const uint4*>(act_in + (int64_t)tks[m] * inter);
        }

        float acc[8] = {0,0,0,0,0,0,0,0};
        for (int blk = sub_lane; blk < scale_I; blk += 8) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 bw = *reinterpret_cast<const uint2*>(w2r + blk * 8);
            float2 f[8];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                f[b]     = e2m1x2_to_f32x2((bw.x >> (b * 8)) & 0xFF);
                f[4 + b] = e2m1x2_to_f32x2((bw.y >> (b * 8)) & 0xFF);
            }
            for (int m = 0; m < m_cnt; ++m) {
                uint4 a0 = ar4[m][blk * 2 + 0];
                uint4 a1 = ar4[m][blk * 2 + 1];
                const __nv_bfloat162* ap0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                const __nv_bfloat162* ap1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                float loc = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 af = __bfloat1622float2(ap0[b]);
                    loc = fmaf(f[b].x, af.x, fmaf(f[b].y, af.y, loc));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 af = __bfloat1622float2(ap1[b]);
                    loc = fmaf(f[4 + b].x, af.x, fmaf(f[4 + b].y, af.y, loc));
                }
                acc[m] = fmaf(loc, bs, acc[m]);
            }
        }
        for (int m = 0; m < m_cnt; ++m) {
            float a = subwarp_reduce_sum<8>(acc[m]) * gscale;
            if (sub_lane == 0) {
                int t = tks[m] / K;
                atomicAdd(&out_fp32[(int64_t)t * D + d], a);
            }
        }
    }
}

__global__ void moe_small_batch_mxfp8_w13_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_u8,
    const int32_t* __restrict__ uniq_scratch,
    __nv_bfloat16* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int u = blockIdx.y;
    if (u >= uniq_scratch[0]) return;
    int sub_id = threadIdx.x >> 3;
    int sub_lane = threadIdx.x & 7;
    int j = blockIdx.x * 16 + sub_id;
    if (j >= inter) return;

    const int32_t* entry = uniq_scratch + 1 + u * 18;
    int expert = entry[0];
    int cnt = entry[1];
    int row_g = 2 * j, row_u = 2 * j + 1;
    int64_t scale_D = D / 32;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_e4m3 + ((int64_t)expert * (2 * inter) + row_g) * D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_e4m3 + ((int64_t)expert * (2 * inter) + row_u) * D);
    const uint8_t* sg = w13_scale_u8 + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale_u8 + ((int64_t)expert * (2 * inter) + row_u) * scale_D;

    for (int base = 0; base < cnt; base += 8) {
        int m_cnt = min(8, cnt - base);
        int tks[8];
        const uint4* xr4[8];
        for (int m = 0; m < m_cnt; ++m) {
            tks[m] = entry[2 + base + m];
            xr4[m] = reinterpret_cast<const uint4*>(x + (int64_t)(tks[m] / K) * D);
        }

        float acc_g[8] = {0,0,0,0,0,0,0,0};
        float acc_u[8] = {0,0,0,0,0,0,0,0};

        for (int blk = sub_lane; blk < scale_D; blk += 8) {
            float bsg = ue8m0_to_f32(sg[blk]);
            float bsu = ue8m0_to_f32(su[blk]);
            float2 gv[16], uv[16];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 bg = wg4[blk * 2 + h];
                uint4 bu = wu4[blk * 2 + h];
                const __nv_fp8x2_storage_t* gp = reinterpret_cast<const __nv_fp8x2_storage_t*>(&bg);
                const __nv_fp8x2_storage_t* up = reinterpret_cast<const __nv_fp8x2_storage_t*>(&bu);
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    __half2_raw hg = __nv_cvt_fp8x2_to_halfraw2(gp[p], __NV_E4M3);
                    __half2_raw hu = __nv_cvt_fp8x2_to_halfraw2(up[p], __NV_E4M3);
                    gv[h * 8 + p] = __half22float2(*reinterpret_cast<const __half2*>(&hg));
                    uv[h * 8 + p] = __half22float2(*reinterpret_cast<const __half2*>(&hu));
                }
            }
            for (int m = 0; m < m_cnt; ++m) {
                float lg = 0.0f, lu = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    uint4 xv = xr4[m][blk * 4 + h];
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 xf = __bfloat1622float2(xp[p]);
                        lg = fmaf(gv[h * 4 + p].x, xf.x, fmaf(gv[h * 4 + p].y, xf.y, lg));
                        lu = fmaf(uv[h * 4 + p].x, xf.x, fmaf(uv[h * 4 + p].y, xf.y, lu));
                    }
                }
                acc_g[m] = fmaf(lg, bsg, acc_g[m]);
                acc_u[m] = fmaf(lu, bsu, acc_u[m]);
            }
        }
        for (int m = 0; m < m_cnt; ++m) {
            float ag = subwarp_reduce_sum<8>(acc_g[m]);
            float au = subwarp_reduce_sum<8>(acc_u[m]);
            if (sub_lane == 0) {
                float sig = 1.0f / (1.0f + __expf(-ag));
                float gc = tanhf(ag / gate_cap) * gate_cap;
                float uc = tanhf(au / up_cap) * up_cap;
                float y = (gc * sig * uc) * topk_weights[tks[m]];
                act_out[(int64_t)tks[m] * inter + j] = __float2bfloat16(y);
            }
        }
    }
}

__global__ void moe_small_batch_mxfp8_w2_kernel(
    const __nv_bfloat16* __restrict__ act_in,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_u8,
    const int32_t* __restrict__ uniq_scratch,
    float* __restrict__ out_fp32,
    int T, int D, int inter, int K)
{
    int u = blockIdx.y;
    if (u >= uniq_scratch[0]) return;
    int sub_id = threadIdx.x >> 2;
    int sub_lane = threadIdx.x & 3;
    int d = blockIdx.x * 32 + sub_id;
    if (d >= D) return;

    const int32_t* entry = uniq_scratch + 1 + u * 18;
    int expert = entry[0];
    int cnt = entry[1];
    int64_t scale_I = inter / 32;
    const uint4* w2_4 = reinterpret_cast<const uint4*>(w2_e4m3 + ((int64_t)expert * D + d) * inter);
    const uint8_t* s2r = w2_scale_u8 + ((int64_t)expert * D + d) * scale_I;

    for (int base = 0; base < cnt; base += 8) {
        int m_cnt = min(8, cnt - base);
        int tks[8];
        const uint4* ar4[8];
        for (int m = 0; m < m_cnt; ++m) {
            tks[m] = entry[2 + base + m];
            ar4[m] = reinterpret_cast<const uint4*>(act_in + (int64_t)tks[m] * inter);
        }

        float acc[8] = {0,0,0,0,0,0,0,0};
        for (int blk = sub_lane; blk < scale_I; blk += 4) {
            float bs = ue8m0_to_f32(s2r[blk]);
            float2 wv[16];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 bw = w2_4[blk * 2 + h];
                const __nv_fp8x2_storage_t* wp = reinterpret_cast<const __nv_fp8x2_storage_t*>(&bw);
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    __half2_raw hw = __nv_cvt_fp8x2_to_halfraw2(wp[p], __NV_E4M3);
                    wv[h * 8 + p] = __half22float2(*reinterpret_cast<const __half2*>(&hw));
                }
            }
            for (int m = 0; m < m_cnt; ++m) {
                float loc = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    uint4 av = ar4[m][blk * 4 + h];
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 af = __bfloat1622float2(ap[p]);
                        loc = fmaf(wv[h * 4 + p].x, af.x, fmaf(wv[h * 4 + p].y, af.y, loc));
                    }
                }
                acc[m] = fmaf(loc, bs, acc[m]);
            }
        }
        for (int m = 0; m < m_cnt; ++m) {
            float a = subwarp_reduce_sum<4>(acc[m]);
            if (sub_lane == 0) {
                int t = tks[m] / K;
                atomicAdd(&out_fp32[(int64_t)t * D + d], a);
            }
        }
    }
}

// Fused single-launch NVFP4 MoE (w13 + SwiGLU + w2) per unique active expert!
// 1 block (8 warps = 256 threads) per unique expert -> keeps sm_act[cnt][inter] (BF16) 100% in SMEM,
// eliminates act_scratch DRAM write+read, eliminates w2 launch, and reduces 40,960 blocks -> ~48 blocks!
template <int M>
__device__ __forceinline__ void moe_fused_nvfp4_body_fixed_m(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const int32_t* __restrict__ entry,
    __nv_bfloat16* __restrict__ sm_act,
    float* __restrict__ out_fp32,
    int expert, int wid, int lane, int D, int inter, int K,
    float gscale13, float gscale2, float gate_cap, float up_cap)
{
    int tks[M];
    const uint4* xr4[M];
    float tw[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        tks[m] = entry[2 + m];
        xr4[m] = reinterpret_cast<const uint4*>(x + (int64_t)(tks[m] / K) * D);
        tw[m] = topk_weights[tks[m]];
    }

    int64_t half_D = D / 2;
    int64_t scale_D = D / 16;
    const uint8_t* w13_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s13_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    // Phase 1: w13 + SwiGLU -> sm_act[m][j] (BF16 in SMEM)
    for (int j = wid; j < inter; j += 8) {
        const uint8_t* wg = w13_exp + (int64_t)(2 * j) * half_D;
        const uint8_t* wu = wg + half_D;
        const uint8_t* sg = s13_exp + (int64_t)(2 * j) * scale_D;
        const uint8_t* su = sg + scale_D;

        float acc_g[M], acc_u[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (int blk = lane; blk < scale_D; blk += 32) {
            float bsg = e4m3_to_f32(sg[blk]);
            float bsu = e4m3_to_f32(su[blk]);
            uint2 bg = *reinterpret_cast<const uint2*>(wg + blk * 8);
            uint2 bu = *reinterpret_cast<const uint2*>(wu + blk * 8);
            float2 gf[8], uf[8];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                gf[b]     = e2m1x2_to_f32x2((bg.x >> (b * 8)) & 0xFF);
                uf[b]     = e2m1x2_to_f32x2((bu.x >> (b * 8)) & 0xFF);
                gf[4 + b] = e2m1x2_to_f32x2((bg.y >> (b * 8)) & 0xFF);
                uf[4 + b] = e2m1x2_to_f32x2((bu.y >> (b * 8)) & 0xFF);
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                uint4 x0 = xr4[m][blk * 2 + 0];
                uint4 x1 = xr4[m][blk * 2 + 1];
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float lg = 0.0f, lu = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 xf = __bfloat1622float2(xp0[b]);
                    lg = fmaf(gf[b].x, xf.x, fmaf(gf[b].y, xf.y, lg));
                    lu = fmaf(uf[b].x, xf.x, fmaf(uf[b].y, xf.y, lu));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 xf = __bfloat1622float2(xp1[b]);
                    lg = fmaf(gf[4 + b].x, xf.x, fmaf(gf[4 + b].y, xf.y, lg));
                    lu = fmaf(uf[4 + b].x, xf.x, fmaf(uf[4 + b].y, xf.y, lu));
                }
                acc_g[m] = fmaf(lg, bsg, acc_g[m]);
                acc_u[m] = fmaf(lu, bsu, acc_u[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float ag = warp_reduce_sum(acc_g[m]) * gscale13;
            float au = warp_reduce_sum(acc_u[m]) * gscale13;
            if (lane == 0) {
                float sig = 1.0f / (1.0f + expf(-ag));
                float gc = tanhf(ag / gate_cap) * gate_cap;
                float uc = tanhf(au / up_cap) * up_cap;
                sm_act[m * inter + j] = __float2bfloat16((gc * sig * uc) * tw[m]);
            }
        }
    }
    __syncthreads();

    // Phase 2: w2 reading sm_act[m] directly from SMEM -> atomicAdd to out_fp32
    int64_t half_I = inter / 2;
    int64_t scale_I = inter / 16;
    const uint8_t* w2_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s2_exp = w2_scale + (int64_t)expert * D * scale_I;
    const uint4* sm4[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) sm4[m] = reinterpret_cast<const uint4*>(sm_act + m * inter);

    for (int d = wid; d < D; d += 8) {
        const uint8_t* w2r = w2_exp + (int64_t)d * half_I;
        const uint8_t* s2r = s2_exp + (int64_t)d * scale_I;
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        for (int blk = lane; blk < scale_I; blk += 32) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 bw = *reinterpret_cast<const uint2*>(w2r + blk * 8);
            float2 f[8];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                f[b]     = e2m1x2_to_f32x2((bw.x >> (b * 8)) & 0xFF);
                f[4 + b] = e2m1x2_to_f32x2((bw.y >> (b * 8)) & 0xFF);
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                uint4 a0 = sm4[m][blk * 2 + 0];
                uint4 a1 = sm4[m][blk * 2 + 1];
                const __nv_bfloat162* ap0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                const __nv_bfloat162* ap1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                float loc = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 af = __bfloat1622float2(ap0[b]);
                    loc = fmaf(f[b].x, af.x, fmaf(f[b].y, af.y, loc));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 af = __bfloat1622float2(ap1[b]);
                    loc = fmaf(f[4 + b].x, af.x, fmaf(f[4 + b].y, af.y, loc));
                }
                acc[m] = fmaf(loc, bs, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float a = warp_reduce_sum(acc[m]) * gscale2;
            if (lane == 0) atomicAdd(&out_fp32[(int64_t)(tks[m] / K) * D + d], a);
        }
    }
}

__global__ void moe_fused_w13_w2_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    const int32_t* __restrict__ uniq_scratch,
    float* __restrict__ out_fp32,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    extern __shared__ __nv_bfloat16 sm_act[]; // [cnt, inter] BF16 (up to 8 * inter)
    int u = blockIdx.x;
    if (u >= uniq_scratch[0]) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const int32_t* entry = uniq_scratch + 1 + u * 18;
    int expert = entry[0];
    int cnt = entry[1];
    float gscale13 = w13_amax[expert] / w13_denom[0];
    float gscale2  = w2_amax[expert] / w2_denom[0];

    if (cnt == 1) { moe_fused_nvfp4_body_fixed_m<1>(x, topk_weights, w13_u8, w13_scale, w2_u8, w2_scale, entry, sm_act, out_fp32, expert, wid, lane, D, inter, K, gscale13, gscale2, gate_cap, up_cap); return; }
    if (cnt == 2) { moe_fused_nvfp4_body_fixed_m<2>(x, topk_weights, w13_u8, w13_scale, w2_u8, w2_scale, entry, sm_act, out_fp32, expert, wid, lane, D, inter, K, gscale13, gscale2, gate_cap, up_cap); return; }
    if (cnt == 3) { moe_fused_nvfp4_body_fixed_m<3>(x, topk_weights, w13_u8, w13_scale, w2_u8, w2_scale, entry, sm_act, out_fp32, expert, wid, lane, D, inter, K, gscale13, gscale2, gate_cap, up_cap); return; }
    if (cnt == 4) { moe_fused_nvfp4_body_fixed_m<4>(x, topk_weights, w13_u8, w13_scale, w2_u8, w2_scale, entry, sm_act, out_fp32, expert, wid, lane, D, inter, K, gscale13, gscale2, gate_cap, up_cap); return; }

    // General cnt = 5..8 path
    int tks[8];
    const uint4* xr4[8];
    float tw[8];
    for (int m = 0; m < cnt; ++m) {
        tks[m] = entry[2 + m];
        xr4[m] = reinterpret_cast<const uint4*>(x + (int64_t)(tks[m] / K) * D);
        tw[m] = topk_weights[tks[m]];
    }
    int64_t half_D = D / 2, scale_D = D / 16;
    const uint8_t* w13_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s13_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    for (int j = wid; j < inter; j += 8) {
        const uint8_t* wg = w13_exp + (int64_t)(2 * j) * half_D;
        const uint8_t* wu = wg + half_D;
        const uint8_t* sg = s13_exp + (int64_t)(2 * j) * scale_D;
        const uint8_t* su = sg + scale_D;
        float acc_g[8] = {0,0,0,0,0,0,0,0};
        float acc_u[8] = {0,0,0,0,0,0,0,0};
        for (int blk = lane; blk < scale_D; blk += 32) {
            float bsg = e4m3_to_f32(sg[blk]);
            float bsu = e4m3_to_f32(su[blk]);
            uint2 bg = *reinterpret_cast<const uint2*>(wg + blk * 8);
            uint2 bu = *reinterpret_cast<const uint2*>(wu + blk * 8);
            float2 gf[8], uf[8];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                gf[b]     = e2m1x2_to_f32x2((bg.x >> (b * 8)) & 0xFF);
                uf[b]     = e2m1x2_to_f32x2((bu.x >> (b * 8)) & 0xFF);
                gf[4 + b] = e2m1x2_to_f32x2((bg.y >> (b * 8)) & 0xFF);
                uf[4 + b] = e2m1x2_to_f32x2((bu.y >> (b * 8)) & 0xFF);
            }
            for (int m = 0; m < cnt; ++m) {
                uint4 x0 = xr4[m][blk * 2 + 0];
                uint4 x1 = xr4[m][blk * 2 + 1];
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float lg = 0.0f, lu = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 xf = __bfloat1622float2(xp0[b]);
                    lg = fmaf(gf[b].x, xf.x, fmaf(gf[b].y, xf.y, lg));
                    lu = fmaf(uf[b].x, xf.x, fmaf(uf[b].y, xf.y, lu));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 xf = __bfloat1622float2(xp1[b]);
                    lg = fmaf(gf[4 + b].x, xf.x, fmaf(gf[4 + b].y, xf.y, lg));
                    lu = fmaf(uf[4 + b].x, xf.x, fmaf(uf[4 + b].y, xf.y, lu));
                }
                acc_g[m] = fmaf(lg, bsg, acc_g[m]);
                acc_u[m] = fmaf(lu, bsu, acc_u[m]);
            }
        }
        for (int m = 0; m < cnt; ++m) {
            float ag = warp_reduce_sum(acc_g[m]) * gscale13;
            float au = warp_reduce_sum(acc_u[m]) * gscale13;
            if (lane == 0) {
                float sig = 1.0f / (1.0f + expf(-ag));
                float gc = tanhf(ag / gate_cap) * gate_cap;
                float uc = tanhf(au / up_cap) * up_cap;
                sm_act[m * inter + j] = __float2bfloat16((gc * sig * uc) * tw[m]);
            }
        }
    }
    __syncthreads();

    int64_t half_I = inter / 2, scale_I = inter / 16;
    const uint8_t* w2_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s2_exp = w2_scale + (int64_t)expert * D * scale_I;
    for (int d = wid; d < D; d += 8) {
        const uint8_t* w2r = w2_exp + (int64_t)d * half_I;
        const uint8_t* s2r = s2_exp + (int64_t)d * scale_I;
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (int blk = lane; blk < scale_I; blk += 32) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 bw = *reinterpret_cast<const uint2*>(w2r + blk * 8);
            float2 f[8];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                f[b]     = e2m1x2_to_f32x2((bw.x >> (b * 8)) & 0xFF);
                f[4 + b] = e2m1x2_to_f32x2((bw.y >> (b * 8)) & 0xFF);
            }
            for (int m = 0; m < cnt; ++m) {
                const uint4* sm4m = reinterpret_cast<const uint4*>(sm_act + m * inter);
                uint4 a0 = sm4m[blk * 2 + 0];
                uint4 a1 = sm4m[blk * 2 + 1];
                const __nv_bfloat162* ap0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                const __nv_bfloat162* ap1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                float loc = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 af = __bfloat1622float2(ap0[b]);
                    loc = fmaf(f[b].x, af.x, fmaf(f[b].y, af.y, loc));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 af = __bfloat1622float2(ap1[b]);
                    loc = fmaf(f[4 + b].x, af.x, fmaf(f[4 + b].y, af.y, loc));
                }
                acc[m] = fmaf(loc, bs, acc[m]);
            }
        }
        for (int m = 0; m < cnt; ++m) {
            float a = warp_reduce_sum(acc[m]) * gscale2;
            if (lane == 0) atomicAdd(&out_fp32[(int64_t)(tks[m] / K) * D + d], a);
        }
    }
}

void launch_moe_small_batch_nvfp4(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    int32_t* uniq_scratch, float* act_scratch, __nv_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, cudaStream_t stream)
{
    int max_u = min(128, T * K);
    __nv_bfloat16* act_bf16 = reinterpret_cast<__nv_bfloat16*>(act_scratch);
    float* out_fp32 = act_scratch + (int64_t)T * K * inter;
    build_small_batch_expert_map_kernel<<<1, 256, 0, stream>>>(topk_ids, uniq_scratch, out_fp32, T, K, T * D);
    moe_small_batch_nvfp4_w13_kernel<<<dim3((inter + 7) / 8, max_u), 128, 0, stream>>>(
        x, topk_weights, w13_u8, w13_scale_e4m3, w13_amax, w13_denom,
        uniq_scratch, act_bf16, T, D, inter, K, gate_cap, up_cap);
    moe_small_batch_nvfp4_w2_kernel<<<dim3((D + 15) / 16, max_u), 128, 0, stream>>>(
        act_bf16, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
        uniq_scratch, out_fp32, T, D, inter, K);
    launch_fp32_to_bf16(out_fp32, out, T * D, stream);
}

void launch_moe_small_batch_mxfp8(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    int32_t* uniq_scratch, float* act_scratch, __nv_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, cudaStream_t stream)
{
    int max_u = min(128, T * K);
    __nv_bfloat16* act_bf16 = reinterpret_cast<__nv_bfloat16*>(act_scratch);
    float* out_fp32 = act_scratch + (int64_t)T * K * inter;
    build_small_batch_expert_map_kernel<<<1, 256, 0, stream>>>(topk_ids, uniq_scratch, out_fp32, T, K, T * D);
    moe_small_batch_mxfp8_w13_kernel<<<dim3((inter + 15) / 16, max_u), 128, 0, stream>>>(
        x, topk_weights, w13_e4m3, w13_scale_ue8m0,
        uniq_scratch, act_bf16, T, D, inter, K, gate_cap, up_cap);
    moe_small_batch_mxfp8_w2_kernel<<<dim3((D + 31) / 32, max_u), 128, 0, stream>>>(
        act_bf16, w2_e4m3, w2_scale_ue8m0,
        uniq_scratch, out_fp32, T, D, inter, K);
    launch_fp32_to_bf16(out_fp32, out, T * D, stream);
}

// ============================================================================
// 9b. Grouped-Expert Prefill Helpers (dequant + gather + SwiGLU + scatter-add)
// ============================================================================

__global__ void dequant_nvfp4_matrix_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ scale_e4m3,
    const float* __restrict__ amax_ptr,
    const float* __restrict__ denom_ptr,
    int expert,
    __nv_bfloat16* __restrict__ out_bf16,
    int N, int K)
{
    int64_t total_blocks = (int64_t)N * (K / 16);
    int64_t blk_id = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk_id >= total_blocks) return;

    float gscale = amax_ptr[expert] / denom_ptr[0];
    const uint8_t* w_base = w_u8 + (int64_t)expert * N * (K / 2);
    const uint8_t* s_base = scale_e4m3 + (int64_t)expert * N * (K / 16);

    float sc = e4m3_to_f32(s_base[blk_id]) * gscale;
    uint2 bw = *reinterpret_cast<const uint2*>(w_base + blk_id * 8);
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out_bf16 + blk_id * 16);

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float2 f = e2m1x2_to_f32x2((bw.x >> (b * 8)) & 0xFF);
        dst[b] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float2 f = e2m1x2_to_f32x2((bw.y >> (b * 8)) & 0xFF);
        dst[4 + b] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
}

void launch_dequant_nvfp4_matrix(
    const uint8_t* w_u8, const uint8_t* scale_e4m3,
    const float* amax_ptr, const float* denom_ptr, int expert,
    __nv_bfloat16* out_bf16, int N, int K, cudaStream_t stream)
{
    int64_t total_blocks = (int64_t)N * (K / 16);
    int threads = 256;
    dequant_nvfp4_matrix_kernel<<<(int)((total_blocks + threads - 1) / threads), threads, 0, stream>>>(
        w_u8, scale_e4m3, amax_ptr, denom_ptr, expert, out_bf16, N, K);
}

__global__ void dequant_mxfp8_matrix_kernel(
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ scale_ue8m0,
    int expert,
    __nv_bfloat16* __restrict__ out_bf16,
    int N, int K)
{
    int64_t total_blocks = (int64_t)N * (K / 32);
    int64_t blk_id = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk_id >= total_blocks) return;

    const uint8_t* w_base = w_e4m3 + (int64_t)expert * N * K;
    const uint8_t* s_base = scale_ue8m0 + (int64_t)expert * N * (K / 32);
    float sc = ue8m0_to_f32(s_base[blk_id]);

    const uint4* w4 = reinterpret_cast<const uint4*>(w_base + blk_id * 32);
    __nv_bfloat16* dst = out_bf16 + blk_id * 32;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint4 v = w4[h];
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[h * 16 + i] = __float2bfloat16(e4m3_to_f32(b[i]) * sc);
        }
    }
}

void launch_dequant_mxfp8_matrix(
    const uint8_t* w_e4m3, const uint8_t* scale_ue8m0, int expert,
    __nv_bfloat16* out_bf16, int N, int K, cudaStream_t stream)
{
    int64_t total_blocks = (int64_t)N * (K / 32);
    int threads = 256;
    dequant_mxfp8_matrix_kernel<<<(int)((total_blocks + threads - 1) / threads), threads, 0, stream>>>(
        w_e4m3, scale_ue8m0, expert, out_bf16, N, K);
}

__global__ void gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ idx,
    __nv_bfloat16* __restrict__ dst,
    int M, int D)
{
    int m = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (m < M && d < D) {
        int t = idx[m];
        dst[(int64_t)m * D + d] = src[(int64_t)t * D + d];
    }
}

void launch_gather_bf16(
    const __nv_bfloat16* src, const int32_t* idx, __nv_bfloat16* dst,
    int M, int D, cudaStream_t stream)
{
    int threads = 256;
    gather_bf16_kernel<<<dim3(M, (D + threads - 1) / threads), threads, 0, stream>>>(src, idx, dst, M, D);
}

__global__ void swiglu_softcap_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [M, 2*inter] interleaved
    const float* __restrict__ gammas,          // [M]
    __nv_bfloat16* __restrict__ act_out,       // [M, inter]
    int M, int inter, float gate_cap, float up_cap)
{
    int m = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || j >= inter) return;
    float g = __bfloat162float(gate_up[(int64_t)m * (2 * inter) + 2 * j]);
    float u = __bfloat162float(gate_up[(int64_t)m * (2 * inter) + 2 * j + 1]);
    float sig = 1.0f / (1.0f + expf(-g));
    float gc = tanhf(g / gate_cap) * gate_cap;
    float uc = tanhf(u / up_cap) * up_cap;
    act_out[(int64_t)m * inter + j] = __float2bfloat16((gc * sig * uc) * gammas[m]);
}

void launch_swiglu_softcap_bf16(
    const __nv_bfloat16* gate_up, const float* gammas, __nv_bfloat16* act_out,
    int M, int inter, float gate_cap, float up_cap, cudaStream_t stream)
{
    int threads = 256;
    swiglu_softcap_bf16_kernel<<<dim3((inter + threads - 1) / threads, M), threads, 0, stream>>>(
        gate_up, gammas, act_out, M, inter, gate_cap, up_cap);
}

__global__ void scatter_add_bf16_to_fp32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ idx,
    float* __restrict__ dst_fp32,
    int M, int D)
{
    int m = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && d < D) {
        int t = idx[m];
        atomicAdd(&dst_fp32[(int64_t)t * D + d], __bfloat162float(src[(int64_t)m * D + d]));
    }
}

void launch_scatter_add_bf16_to_fp32(
    const __nv_bfloat16* src, const int32_t* idx, float* dst_fp32,
    int M, int D, cudaStream_t stream)
{
    int threads = 256;
    scatter_add_bf16_to_fp32_kernel<<<dim3((D + threads - 1) / threads, M), threads, 0, stream>>>(
        src, idx, dst_fp32, M, D);
}

__global__ void fp32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}

void launch_fp32_to_bf16(const float* src, __nv_bfloat16* dst, int N, cudaStream_t stream) {
    int threads = 256;
    fp32_to_bf16_kernel<<<(N + threads - 1) / threads, threads, 0, stream>>>(src, dst, N);
}

// ============================================================================
// 9c. Native Blackwell NVFP4 cuBLASLt Helpers (128x4 Swizzled VEC16_UE4M3)
// ============================================================================

__global__ void swizzle_nvfp4_scales_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int E, int N, int K_s)
{
    int e = blockIdx.y;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K_s;
    if (e >= E || idx >= total) return;
    int row = (int)(idx / K_s);
    int col = (int)(idx % K_s);
    size_t out_off = (size_t)e * (size_t)total + nvfp4_swizzle_idx(row, col, K_s);
    dst[out_off] = src[(size_t)e * (size_t)total + idx];
}

void launch_swizzle_nvfp4_scales(
    const uint8_t* src, uint8_t* dst, int E, int N, int K_s, cudaStream_t stream)
{
    int64_t total = (int64_t)N * K_s;
    swizzle_nvfp4_scales_kernel<<<dim3((int)((total + 255) / 256), E), 256, 0, stream>>>(
        src, dst, E, N, K_s);
}

__global__ void gather_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ idx,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale_swiz,
    int M, int M_pad, int K)
{
    int K_s = K >> 4;
    int m = blockIdx.y;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_pad || blk >= K_s) return;

    uint8_t* dst_u8 = out_fp4 + (int64_t)m * (K >> 1) + blk * 8;
    if (m >= M) {
        *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0, 0);
        out_scale_swiz[nvfp4_swizzle_idx(m, blk, K_s)] = 0;
        return;
    }

    int tok = idx[m];
    const uint4* row4 = reinterpret_cast<const uint4*>(x + (int64_t)tok * K + blk * 16);
    uint4 r0 = row4[0];
    uint4 r1 = row4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(p0[i]);
        float2 f1 = __bfloat1622float2(p1[i]);
        vals[2 * i + 0] = f0.x; vals[2 * i + 1] = f0.y;
        vals[8 + 2 * i + 0] = f1.x; vals[8 + 2 * i + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    uint8_t s_u8 = 0;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
        s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
        if (s_u8 == 0 && bmax > 1e-6f) s_u8 = 1;
        float s_real = e4m3_to_f32(s_u8);
        if (s_real > 0.0f) inv_s = 1.0f / s_real;
    }
    out_scale_swiz[nvfp4_swizzle_idx(m, blk, K_s)] = s_u8;
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * p] * inv_s, vals[2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * p] * inv_s, vals[8 + 2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        w0 |= (b0 << (p * 8));
        w1 |= (b1 << (p * 8));
    }
    *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
}

void launch_gather_quant_nvfp4(
    const __nv_bfloat16* x, const int32_t* idx,
    uint8_t* out_fp4, uint8_t* out_scale_swiz,
    int M, int M_pad, int K, cudaStream_t stream)
{
    int K_s = K >> 4;
    gather_quant_nvfp4_kernel<<<dim3((K_s + 127) / 128, M_pad), 128, 0, stream>>>(
        x, idx, out_fp4, out_scale_swiz, M, M_pad, K);
}

__global__ void swiglu_softcap_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ gammas,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale_swiz,
    int M, int M_pad, int inter, float gate_cap, float up_cap)
{
    int K_s = inter >> 4;
    int m = blockIdx.y;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_pad || blk >= K_s) return;

    uint8_t* dst_u8 = out_fp4 + (int64_t)m * (inter >> 1) + blk * 8;
    if (m >= M) {
        *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0, 0);
        out_scale_swiz[nvfp4_swizzle_idx(m, blk, K_s)] = 0;
        return;
    }

    float gamma = gammas[m];
    const uint4* gu4 = reinterpret_cast<const uint4*>(gate_up + (int64_t)m * (2 * inter) + blk * 32);
    float vals[16];
    float bmax = 0.0f;
    float inv_gc = 1.0f / gate_cap;
    float inv_uc = 1.0f / up_cap;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint4 v4 = gu4[q];
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&v4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 guf = __bfloat1622float2(gp[j]);
            float g = guf.x;
            float u = guf.y;
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g * inv_gc) * gate_cap;
            float uc = tanhf(u * inv_uc) * up_cap;
            float y = __bfloat162float(__float2bfloat16((gc * sig * uc) * gamma));
            vals[q * 4 + j] = y;
            bmax = fmaxf(bmax, fabsf(y));
        }
    }
    uint8_t s_u8 = 0;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
        s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
        if (s_u8 == 0 && bmax > 1e-6f) s_u8 = 1;
        float s_real = e4m3_to_f32(s_u8);
        if (s_real > 0.0f) inv_s = 1.0f / s_real;
    }
    out_scale_swiz[nvfp4_swizzle_idx(m, blk, K_s)] = s_u8;
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * p] * inv_s, vals[2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * p] * inv_s, vals[8 + 2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        w0 |= (b0 << (p * 8));
        w1 |= (b1 << (p * 8));
    }
    *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
}

void launch_swiglu_softcap_quant_nvfp4(
    const __nv_bfloat16* gate_up, const float* gammas,
    uint8_t* out_fp4, uint8_t* out_scale_swiz,
    int M, int M_pad, int inter, float gate_cap, float up_cap, cudaStream_t stream)
{
    int K_s = inter >> 4;
    swiglu_softcap_quant_nvfp4_kernel<<<dim3((K_s + 127) / 128, M_pad), 128, 0, stream>>>(
        gate_up, gammas, out_fp4, out_scale_swiz, M, M_pad, inter, gate_cap, up_cap);
}

__global__ void gather_quant_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ idx,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale_swiz,
    int M, int M_pad, int K)
{
    int K_s = K >> 5;
    int m = blockIdx.y;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_pad || blk >= K_s) return;

    uint8_t* dst_u8 = out_fp8 + (int64_t)m * K + blk * 32;
    if (m >= M) {
        uint4 z = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(dst_u8)[0] = z;
        reinterpret_cast<uint4*>(dst_u8)[1] = z;
        out_scale_swiz[nvfp4_swizzle_idx(m, blk, K_s)] = 127u;
        return;
    }

    int tok = idx[m];
    const __nv_bfloat16* row = x + (int64_t)tok * K + blk * 32;
    float vals[32];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        vals[i] = __bfloat162float(row[i]);
        bmax = fmaxf(bmax, fabsf(vals[i]));
    }
    uint8_t s_u8 = 127u;
    float inv_s = 0.0f;
    mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
    out_scale_swiz[nvfp4_swizzle_idx(m, blk, K_s)] = s_u8;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dst_u8[i] = (uint8_t)__nv_cvt_float_to_fp8(vals[i] * inv_s, __NV_SATFINITE, __NV_E4M3);
    }
}

void launch_gather_quant_mxfp8(
    const __nv_bfloat16* x, const int32_t* idx,
    uint8_t* out_fp8, uint8_t* out_scale_swiz,
    int M, int M_pad, int K, cudaStream_t stream)
{
    int K_s = K >> 5;
    gather_quant_mxfp8_kernel<<<dim3((K_s + 127) / 128, M_pad), 128, 0, stream>>>(
        x, idx, out_fp8, out_scale_swiz, M, M_pad, K);
}

__global__ void quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale_swiz,
    int M, int M_pad, int K)
{
    int K_s = K >> 5;
    int m = blockIdx.x;
    int gtid = blockIdx.y * blockDim.x + threadIdx.x;
    int grp = gtid >> 2;
    int sub = gtid & 3;
    if (m >= M_pad || grp >= K_s) return;

    uint8_t* dst_u8 = out_fp8 + (int64_t)m * K + grp * 32;
    if (m >= M) {
        reinterpret_cast<uint2*>(dst_u8)[sub] = make_uint2(0, 0);
        if (sub == 0) out_scale_swiz[nvfp4_swizzle_idx(m, grp, K_s)] = 127u;
        return;
    }

    uint4 xv = reinterpret_cast<const uint4*>(x + (int64_t)m * K + grp * 32)[sub];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(xp[0]);
    float2 f1 = __bfloat1622float2(xp[1]);
    float2 f2 = __bfloat1622float2(xp[2]);
    float2 f3 = __bfloat1622float2(xp[3]);
    float bmax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));

    uint8_t s_u8 = 127u;
    float inv_s = 0.0f;
    mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
    if (sub == 0) out_scale_swiz[nvfp4_swizzle_idx(m, grp, K_s)] = s_u8;

    uint32_t w0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3)
                | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
    uint32_t w1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3)
                | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
    reinterpret_cast<uint2*>(dst_u8)[sub] = make_uint2(w0, w1);
}

void launch_quantize_bf16_to_mxfp8(
    const __nv_bfloat16* x,
    uint8_t* out_fp8, uint8_t* out_scale_swiz,
    int M, int M_pad, int K, cudaStream_t stream)
{
    int total_threads = (K >> 5) * 4;
    if (total_threads <= 512 && (total_threads & 31) == 0) {
        quantize_bf16_to_mxfp8_kernel<<<dim3(M_pad, 1), total_threads, 0, stream>>>(
            x, out_fp8, out_scale_swiz, M, M_pad, K);
    } else {
        int blocks_y = (total_threads + 255) / 256;
        quantize_bf16_to_mxfp8_kernel<<<dim3(M_pad, blocks_y), 256, 0, stream>>>(
            x, out_fp8, out_scale_swiz, M, M_pad, K);
    }
}

__global__ void swiglu_softcap_quant_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ gammas,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale_swiz,
    int M, int M_pad, int inter, float gate_cap, float up_cap)
{
    int K_s = inter >> 5;
    int m = blockIdx.y;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_pad || blk >= K_s) return;

    uint8_t* dst_u8 = out_fp8 + (int64_t)m * inter + blk * 32;
    if (m >= M) {
        uint4 z = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(dst_u8)[0] = z;
        reinterpret_cast<uint4*>(dst_u8)[1] = z;
        out_scale_swiz[nvfp4_swizzle_idx(m, blk, K_s)] = 127u;
        return;
    }

    float gamma = gammas[m];
    const __nv_bfloat16* gu = gate_up + (int64_t)m * (2 * inter) + blk * 64;
    float vals[32];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float g = __bfloat162float(gu[2 * i]);
        float u = __bfloat162float(gu[2 * i + 1]);
        float sig = 1.0f / (1.0f + expf(-g));
        float gc = tanhf(g / gate_cap) * gate_cap;
        float uc = tanhf(u / up_cap) * up_cap;
        float y = __bfloat162float(__float2bfloat16((gc * sig * uc) * gamma));
        vals[i] = y;
        bmax = fmaxf(bmax, fabsf(y));
    }
    uint8_t s_u8 = 127u;
    float inv_s = 0.0f;
    mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
    out_scale_swiz[nvfp4_swizzle_idx(m, blk, K_s)] = s_u8;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dst_u8[i] = (uint8_t)__nv_cvt_float_to_fp8(vals[i] * inv_s, __NV_SATFINITE, __NV_E4M3);
    }
}

void launch_swiglu_softcap_quant_mxfp8(
    const __nv_bfloat16* gate_up, const float* gammas,
    uint8_t* out_fp8, uint8_t* out_scale_swiz,
    int M, int M_pad, int inter, float gate_cap, float up_cap, cudaStream_t stream)
{
    int K_s = inter >> 5;
    swiglu_softcap_quant_mxfp8_kernel<<<dim3((K_s + 127) / 128, M_pad), 128, 0, stream>>>(
        gate_up, gammas, out_fp8, out_scale_swiz, M, M_pad, inter, gate_cap, up_cap);
}

__global__ void moe_group_and_tiles32_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_wt,
    int32_t* __restrict__ tiles,
    int32_t* __restrict__ tile_cnt,
    int T, int E, int K)
{
    __shared__ int32_t counts[128];
    __shared__ int32_t starts[128];
    int tid = threadIdx.x;
    int total = T * K;
    int32_t cnt = 0;
    if (tid < E) {
        for (int i = 0; i < total; ++i) {
            if (topk_ids[i] == tid) cnt++;
        }
        counts[tid] = cnt;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t acc = 0;
        int32_t nt = 0;
        for (int e = 0; e < E; ++e) {
            starts[e] = acc;
            offsets[e] = acc;
            int32_t c = counts[e];
            for (int m = 0; m < c; m += 32) {
                tiles[nt * 2 + 0] = e;
                tiles[nt * 2 + 1] = acc + m;
                nt++;
            }
            acc += c;
        }
        offsets[E] = acc;
        tile_cnt[0] = nt;
    }
    __syncthreads();
    if (tid < E) {
        int32_t pos = starts[tid];
        for (int i = 0; i < total; ++i) {
            if (topk_ids[i] == tid) {
                sorted_tok[pos] = i / K;
                sorted_wt[pos] = topk_weights[i];
                pos++;
            }
        }
    }
}

__global__ void moe_nvfp4_w13_wmma32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __nv_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(32, m_end - m_base);
    int n_base = blockIdx.x * 64;
    if (n_base >= 2 * inter) return;

    __shared__ union {
        struct {
            __nv_bfloat16 a[32 * 72];
            __nv_bfloat16 b[64 * 72];
        } ab;
        float c[32 * 64];
    } sm;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int wm = wid >> 2;
    int wn = wid & 3;
    bool active_w = (wm == 0) || (m_len > 16);

    float gscale = w13_amax[e] / w13_denom[0];
    const uint8_t* w_exp = w13_u8 + (int64_t)e * (2 * inter) * (D >> 1);
    const uint8_t* s_exp = w13_scale + (int64_t)e * (2 * inter) * (D >> 4);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    int a_r = tid >> 3;
    int a_c = (tid & 7) * 8;
    int b_r = tid >> 2;
    int b_blk = tid & 3;
    int row = n_base + b_r;
    int tok_a = (a_r < m_len) ? sorted_tok[m_base + a_r] : 0;

    uint4 cur_a = (a_r < m_len && a_c < D)
        ? *reinterpret_cast<const uint4*>(x + (int64_t)tok_a * D + a_c)
        : make_uint4(0, 0, 0, 0);
    bool b_valid_row = (row < 2 * inter);
    uint8_t cur_sc_u8 = (b_valid_row && (b_blk << 4) < D) ? s_exp[(int64_t)row * (D >> 4) + b_blk] : 0;
    uint2 cur_bw = (b_valid_row && (b_blk << 4) < D)
        ? *reinterpret_cast<const uint2*>(w_exp + (int64_t)row * (D >> 1) + b_blk * 8)
        : make_uint2(0, 0);

    for (int k = 0; k < D; k += 64) {
        *reinterpret_cast<uint4*>(sm.ab.a + a_r * 72 + a_c) = cur_a;
        int blk = (k >> 4) + b_blk;
        uint4* dst4 = reinterpret_cast<uint4*>(sm.ab.b + b_r * 72 + b_blk * 16);
        if (b_valid_row && (blk << 4) < D) {
            float sc = e4m3_to_f32(cur_sc_u8) * gscale;
            uint4 v0, v1;
            __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&v0);
            __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&v1);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f0 = e2m1x2_to_f32x2((cur_bw.x >> (q * 8)) & 0xFF);
                float2 f1 = e2m1x2_to_f32x2((cur_bw.y >> (q * 8)) & 0xFF);
                p0[q] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                p1[q] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
            }
            dst4[0] = v0;
            dst4[1] = v1;
        } else {
            dst4[0] = make_uint4(0, 0, 0, 0);
            dst4[1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int nk = k + 64;
        if (nk < D) {
            cur_a = (a_r < m_len && nk + a_c < D)
                ? *reinterpret_cast<const uint4*>(x + (int64_t)tok_a * D + nk + a_c)
                : make_uint4(0, 0, 0, 0);
            int nblk = (nk >> 4) + b_blk;
            if (b_valid_row && (nblk << 4) < D) {
                cur_sc_u8 = s_exp[(int64_t)row * (D >> 4) + nblk];
                cur_bw = *reinterpret_cast<const uint2*>(w_exp + (int64_t)row * (D >> 1) + nblk * 8);
            }
        }

        if (active_w) {
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, sm.ab.a + (wm * 16) * 72 + ks, 72);
                wmma::load_matrix_sync(fb, sm.ab.b + (wn * 16) * 72 + ks, 72);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (active_w) {
        wmma::store_matrix_sync(sm.c + (wm * 16) * 64 + wn * 16, acc, 64, wmma::mem_row_major);
    }
    __syncthreads();

    int j_base = n_base >> 1;
    for (int idx = tid; idx < m_len * 32; idx += 256) {
        int r = idx >> 5;
        int c = idx & 31;
        int j = j_base + c;
        if (j < inter) {
            float g = sm.c[r * 64 + 2 * c + 0];
            float u = sm.c[r * 64 + 2 * c + 1];
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            float y = (gc * sig * uc) * sorted_wt[m_base + r];
            act_bf16[(int64_t)(m_base + r) * inter + j] = __float2bfloat16(y);
        }
    }
}

__global__ void moe_nvfp4_w2_wmma32_kernel(
    const __nv_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    float* __restrict__ out_fp32,
    int D, int inter)
{
    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(32, m_end - m_base);
    int n_base = blockIdx.x * 64;
    if (n_base >= D) return;

    __shared__ union {
        struct {
            __nv_bfloat16 a[32 * 72];
            __nv_bfloat16 b[64 * 72];
        } ab;
        float c[32 * 64];
    } sm;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int wm = wid >> 2;
    int wn = wid & 3;
    bool active_w = (wm == 0) || (m_len > 16);

    float gscale = w2_amax[e] / w2_denom[0];
    const uint8_t* w_exp = w2_u8 + (int64_t)e * D * (inter >> 1);
    const uint8_t* s_exp = w2_scale + (int64_t)e * D * (inter >> 4);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    int a_r = tid >> 3;
    int a_c = (tid & 7) * 8;
    int b_r = tid >> 2;
    int b_blk = tid & 3;
    int row = n_base + b_r;

    uint4 cur_a = (a_r < m_len && a_c < inter)
        ? *reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_base + a_r) * inter + a_c)
        : make_uint4(0, 0, 0, 0);
    bool b_valid_row = (row < D);
    uint8_t cur_sc_u8 = (b_valid_row && (b_blk << 4) < inter) ? s_exp[(int64_t)row * (inter >> 4) + b_blk] : 0;
    uint2 cur_bw = (b_valid_row && (b_blk << 4) < inter)
        ? *reinterpret_cast<const uint2*>(w_exp + (int64_t)row * (inter >> 1) + b_blk * 8)
        : make_uint2(0, 0);

    for (int k = 0; k < inter; k += 64) {
        *reinterpret_cast<uint4*>(sm.ab.a + a_r * 72 + a_c) = cur_a;
        int blk = (k >> 4) + b_blk;
        uint4* dst4 = reinterpret_cast<uint4*>(sm.ab.b + b_r * 72 + b_blk * 16);
        if (b_valid_row && (blk << 4) < inter) {
            float sc = e4m3_to_f32(cur_sc_u8) * gscale;
            uint4 v0, v1;
            __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&v0);
            __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&v1);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f0 = e2m1x2_to_f32x2((cur_bw.x >> (q * 8)) & 0xFF);
                float2 f1 = e2m1x2_to_f32x2((cur_bw.y >> (q * 8)) & 0xFF);
                p0[q] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                p1[q] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
            }
            dst4[0] = v0;
            dst4[1] = v1;
        } else {
            dst4[0] = make_uint4(0, 0, 0, 0);
            dst4[1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int nk = k + 64;
        if (nk < inter) {
            cur_a = (a_r < m_len && nk + a_c < inter)
                ? *reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_base + a_r) * inter + nk + a_c)
                : make_uint4(0, 0, 0, 0);
            int nblk = (nk >> 4) + b_blk;
            if (b_valid_row && (nblk << 4) < inter) {
                cur_sc_u8 = s_exp[(int64_t)row * (inter >> 4) + nblk];
                cur_bw = *reinterpret_cast<const uint2*>(w_exp + (int64_t)row * (inter >> 1) + nblk * 8);
            }
        }

        if (active_w) {
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, sm.ab.a + (wm * 16) * 72 + ks, 72);
                wmma::load_matrix_sync(fb, sm.ab.b + (wn * 16) * 72 + ks, 72);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (active_w) {
        wmma::store_matrix_sync(sm.c + (wm * 16) * 64 + wn * 16, acc, 64, wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < m_len * 64; idx += 256) {
        int r = idx >> 6;
        int c = idx & 63;
        int col = n_base + c;
        if (col < D) {
            int tok = sorted_tok[m_base + r];
            atomicAdd(&out_fp32[(int64_t)tok * D + col], sm.c[r * 64 + c]);
        }
    }
}

__global__ void moe_mxfp8_w13_wmma32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(32, m_end - m_base);
    int n_base = blockIdx.x * 64;
    if (n_base >= 2 * inter) return;

    __shared__ union {
        struct {
            __nv_bfloat16 a[32 * 72];
            __nv_bfloat16 b[64 * 72];
        } ab;
        float c[32 * 64];
    } sm;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int wm = wid >> 2;
    int wn = wid & 3;
    bool active_w = (wm == 0) || (m_len > 16);

    const uint8_t* w_exp = w13_e4m3 + (int64_t)e * (2 * inter) * D;
    const uint8_t* s_exp = w13_scale + (int64_t)e * (2 * inter) * (D >> 5);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    int a_r = tid >> 3;
    int a_c = (tid & 7) * 8;
    int b_r = tid >> 2;
    int b_blk = tid & 3;
    int row = n_base + b_r;
    int tok_a = (a_r < m_len) ? sorted_tok[m_base + a_r] : 0;
    bool b_valid_row = (row < 2 * inter);

    uint4 cur_a = (a_r < m_len && a_c < D)
        ? *reinterpret_cast<const uint4*>(x + (int64_t)tok_a * D + a_c)
        : make_uint4(0, 0, 0, 0);
    uint8_t cur_sc_u8 = (b_valid_row && (b_blk << 4) < D) ? s_exp[(int64_t)row * (D >> 5) + (b_blk >> 1)] : 0;
    uint4 cur_bw = (b_valid_row && (b_blk << 4) < D)
        ? *reinterpret_cast<const uint4*>(w_exp + (int64_t)row * D + b_blk * 16)
        : make_uint4(0, 0, 0, 0);

    for (int k = 0; k < D; k += 64) {
        *reinterpret_cast<uint4*>(sm.ab.a + a_r * 72 + a_c) = cur_a;
        int col_k = k + b_blk * 16;
        uint4* dst4 = reinterpret_cast<uint4*>(sm.ab.b + b_r * 72 + b_blk * 16);
        if (b_valid_row && col_k < D) {
            float sc = ue8m0_to_f32(cur_sc_u8);
            const __nv_fp8x2_storage_t* fp2 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&cur_bw);
            uint4 v0, v1;
            __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&v0);
            __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&v1);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(fp2[q], __NV_E4M3);
                __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(fp2[4 + q], __NV_E4M3);
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                p0[q] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                p1[q] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
            }
            dst4[0] = v0;
            dst4[1] = v1;
        } else {
            dst4[0] = make_uint4(0, 0, 0, 0);
            dst4[1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int nk = k + 64;
        if (nk < D) {
            cur_a = (a_r < m_len && nk + a_c < D)
                ? *reinterpret_cast<const uint4*>(x + (int64_t)tok_a * D + nk + a_c)
                : make_uint4(0, 0, 0, 0);
            int ncol_k = nk + b_blk * 16;
            if (b_valid_row && ncol_k < D) {
                cur_sc_u8 = s_exp[(int64_t)row * (D >> 5) + (ncol_k >> 5)];
                cur_bw = *reinterpret_cast<const uint4*>(w_exp + (int64_t)row * D + ncol_k);
            }
        }

        if (active_w) {
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, sm.ab.a + (wm * 16) * 72 + ks, 72);
                wmma::load_matrix_sync(fb, sm.ab.b + (wn * 16) * 72 + ks, 72);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (active_w) {
        wmma::store_matrix_sync(sm.c + (wm * 16) * 64 + wn * 16, acc, 64, wmma::mem_row_major);
    }
    __syncthreads();

    int j_base = n_base >> 1;
    for (int idx = tid; idx < m_len * 32; idx += 256) {
        int r = idx >> 5;
        int c = idx & 31;
        int j = j_base + c;
        if (j < inter) {
            float g = sm.c[r * 64 + 2 * c + 0];
            float u = sm.c[r * 64 + 2 * c + 1];
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            float y = (gc * sig * uc) * sorted_wt[m_base + r];
            act_bf16[(int64_t)(m_base + r) * inter + j] = __float2bfloat16(y);
        }
    }
}

__global__ void moe_mxfp8_w2_wmma32_kernel(
    const __nv_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ out_fp32,
    int D, int inter)
{
    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(32, m_end - m_base);
    int n_base = blockIdx.x * 64;
    if (n_base >= D) return;

    __shared__ union {
        struct {
            __nv_bfloat16 a[32 * 72];
            __nv_bfloat16 b[64 * 72];
        } ab;
        float c[32 * 64];
    } sm;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int wm = wid >> 2;
    int wn = wid & 3;
    bool active_w = (wm == 0) || (m_len > 16);

    const uint8_t* w_exp = w2_e4m3 + (int64_t)e * D * inter;
    const uint8_t* s_exp = w2_scale + (int64_t)e * D * (inter >> 5);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    int a_r = tid >> 3;
    int a_c = (tid & 7) * 8;
    int b_r = tid >> 2;
    int b_blk = tid & 3;
    int row = n_base + b_r;
    bool b_valid_row = (row < D);

    uint4 cur_a = (a_r < m_len && a_c < inter)
        ? *reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_base + a_r) * inter + a_c)
        : make_uint4(0, 0, 0, 0);
    uint8_t cur_sc_u8 = (b_valid_row && (b_blk << 4) < inter) ? s_exp[(int64_t)row * (inter >> 5) + (b_blk >> 1)] : 0;
    uint4 cur_bw = (b_valid_row && (b_blk << 4) < inter)
        ? *reinterpret_cast<const uint4*>(w_exp + (int64_t)row * inter + b_blk * 16)
        : make_uint4(0, 0, 0, 0);

    for (int k = 0; k < inter; k += 64) {
        *reinterpret_cast<uint4*>(sm.ab.a + a_r * 72 + a_c) = cur_a;
        int col_k = k + b_blk * 16;
        uint4* dst4 = reinterpret_cast<uint4*>(sm.ab.b + b_r * 72 + b_blk * 16);
        if (b_valid_row && col_k < inter) {
            float sc = ue8m0_to_f32(cur_sc_u8);
            const __nv_fp8x2_storage_t* fp2 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&cur_bw);
            uint4 v0, v1;
            __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&v0);
            __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&v1);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(fp2[q], __NV_E4M3);
                __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(fp2[4 + q], __NV_E4M3);
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                p0[q] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                p1[q] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
            }
            dst4[0] = v0;
            dst4[1] = v1;
        } else {
            dst4[0] = make_uint4(0, 0, 0, 0);
            dst4[1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int nk = k + 64;
        if (nk < inter) {
            cur_a = (a_r < m_len && nk + a_c < inter)
                ? *reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_base + a_r) * inter + nk + a_c)
                : make_uint4(0, 0, 0, 0);
            int ncol_k = nk + b_blk * 16;
            if (b_valid_row && ncol_k < inter) {
                cur_sc_u8 = s_exp[(int64_t)row * (inter >> 5) + (ncol_k >> 5)];
                cur_bw = *reinterpret_cast<const uint4*>(w_exp + (int64_t)row * inter + ncol_k);
            }
        }

        if (active_w) {
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, sm.ab.a + (wm * 16) * 72 + ks, 72);
                wmma::load_matrix_sync(fb, sm.ab.b + (wn * 16) * 72 + ks, 72);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        __syncthreads();
    }

    if (active_w) {
        wmma::store_matrix_sync(sm.c + (wm * 16) * 64 + wn * 16, acc, 64, wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < m_len * 64; idx += 256) {
        int r = idx >> 6;
        int c = idx & 63;
        int col = n_base + c;
        if (col < D) {
            int tok = sorted_tok[m_base + r];
            atomicAdd(&out_fp32[(int64_t)tok * D + col], sm.c[r * 64 + c]);
        }
    }
}

void launch_moe_worklist_nvfp4(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_u8, const uint8_t* w13_scale, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale, const float* w2_amax, const float* w2_denom,
    int32_t* offsets, int32_t* sorted_tok, float* sorted_wt, int32_t* tiles, int32_t* tile_cnt,
    __nv_bfloat16* act_bf16, float* out_fp32, __nv_bfloat16* out_bf16,
    int T, int D, int inter, int E, int K, float gate_cap, float up_cap, cudaStream_t stream)
{
    int max_tiles = (T * K + 31) / 32 + E;
    cudaMemsetAsync(out_fp32, 0, (size_t)T * D * sizeof(float), stream);
    moe_group_and_tiles32_kernel<<<1, 128, 0, stream>>>(
        topk_ids, topk_weights, offsets, sorted_tok, sorted_wt, tiles, tile_cnt, T, E, K);
    moe_nvfp4_w13_wmma32_kernel<<<dim3((2 * inter + 63) / 64, max_tiles), 256, 0, stream>>>(
        x, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
        w13_u8, w13_scale, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
    moe_nvfp4_w2_wmma32_kernel<<<dim3((D + 63) / 64, max_tiles), 256, 0, stream>>>(
        act_bf16, offsets, sorted_tok, tiles, tile_cnt,
        w2_u8, w2_scale, w2_amax, w2_denom, out_fp32, D, inter);
    launch_fp32_to_bf16(out_fp32, out_bf16, T * D, stream);
}

void launch_moe_worklist_mxfp8(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale,
    int32_t* offsets, int32_t* sorted_tok, float* sorted_wt, int32_t* tiles, int32_t* tile_cnt,
    __nv_bfloat16* act_bf16, float* out_fp32, __nv_bfloat16* out_bf16,
    int T, int D, int inter, int E, int K, float gate_cap, float up_cap, cudaStream_t stream)
{
    int max_tiles = (T * K + 31) / 32 + E;
    cudaMemsetAsync(out_fp32, 0, (size_t)T * D * sizeof(float), stream);
    moe_group_and_tiles32_kernel<<<1, 128, 0, stream>>>(
        topk_ids, topk_weights, offsets, sorted_tok, sorted_wt, tiles, tile_cnt, T, E, K);
    moe_mxfp8_w13_wmma32_kernel<<<dim3((2 * inter + 63) / 64, max_tiles), 256, 0, stream>>>(
        x, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
        w13_e4m3, w13_scale, act_bf16, D, inter, gate_cap, up_cap);
    moe_mxfp8_w2_wmma32_kernel<<<dim3((D + 63) / 64, max_tiles), 256, 0, stream>>>(
        act_bf16, offsets, sorted_tok, tiles, tile_cnt,
        w2_e4m3, w2_scale, out_fp32, D, inter);
    launch_fp32_to_bf16(out_fp32, out_bf16, T * D, stream);
}

template <int BM>
__global__ void moe_group_and_tiles_fast_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_wt,
    int32_t* __restrict__ tiles,
    int32_t* __restrict__ tile_cnt,
    int T, int E, int K)
{
    __shared__ int32_t counts[128];
    __shared__ int32_t starts[128];
    __shared__ int32_t cur[128];
    __shared__ int32_t order[128];
    __shared__ int32_t tile_off[128];
    __shared__ int32_t w_sum[4];
    __shared__ int32_t w_tile[4];
    int tid = threadIdx.x;
    int total = T * K;
    if (tid < 128) counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += blockDim.x) {
        int e = topk_ids[i];
        if ((unsigned)e < (unsigned)E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    if (E <= 128) {
        if (tid < 128) {
            int lane = tid & 31;
            int wid = tid >> 5;
            int c = (tid < E) ? counts[tid] : 0;
            int nt = (c > 0) ? ((c + BM - 1) / BM) : 0;
            int sc = c;
            int st = nt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int pc = __shfl_up_sync(0xffffffffu, sc, off);
                int pt = __shfl_up_sync(0xffffffffu, st, off);
                if (lane >= off) {
                    sc += pc;
                    st += pt;
                }
            }
            if (lane == 31) {
                w_sum[wid] = sc;
                w_tile[wid] = st;
            }
            starts[tid] = sc - c;
            tile_off[tid] = st - nt;
        }
        __syncthreads();

        if (tid < 128) {
            int wid = tid >> 5;
            int base_c = 0;
            int base_t = 0;
            for (int w = 0; w < wid; ++w) {
                base_c += w_sum[w];
                base_t += w_tile[w];
            }
            if (tid < E) {
                int st = base_c + starts[tid];
                int c = counts[tid];
                starts[tid] = st;
                cur[tid] = st;
                offsets[tid] = st;
                int t0 = base_t + tile_off[tid];
                for (int off = 0; off < c; off += BM) {
                    tiles[t0 * 2 + 0] = tid;
                    tiles[t0 * 2 + 1] = st + off;
                    ++t0;
                }
            }
            if (tid == 0) {
                offsets[E] = w_sum[0] + w_sum[1] + w_sum[2] + w_sum[3];
                tile_cnt[0] = w_tile[0] + w_tile[1] + w_tile[2] + w_tile[3];
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            int sum = 0;
            for (int e = 0; e < E; ++e) {
                starts[e] = sum;
                cur[e] = sum;
                offsets[e] = sum;
                order[e] = e;
                sum += counts[e];
            }
            offsets[E] = sum;
            for (int i = 1; i < E; ++i) {
                int key = order[i];
                int kc = counts[key];
                int j = i - 1;
                while (j >= 0 && counts[order[j]] < kc) {
                    order[j + 1] = order[j];
                    --j;
                }
                order[j + 1] = key;
            }
            int tc = 0;
            for (int idx = 0; idx < E; ++idx) {
                int e = order[idx];
                int c = counts[e];
                for (int off = 0; off < c; off += BM) {
                    tiles[tc * 2 + 0] = e;
                    tiles[tc * 2 + 1] = starts[e] + off;
                    ++tc;
                }
            }
            tile_cnt[0] = tc;
        }
        __syncthreads();
    }

    for (int i = tid; i < total; i += blockDim.x) {
        int e = topk_ids[i];
        if ((unsigned)e < (unsigned)E) {
            int p = atomicAdd(&cur[e], 1);
            sorted_tok[p] = i / K;
            sorted_wt[p] = topk_weights[i];
        }
    }
}

__global__ void moe_hist_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ offsets,
    int total, int E)
{
    __shared__ int32_t s_cnt[128];
    int tid = threadIdx.x;
    if (tid < 128) s_cnt[tid] = 0;
    __syncthreads();
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < total; i += stride) {
        int e = topk_ids[i];
        if ((unsigned)e < (unsigned)E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid < E && s_cnt[tid] > 0) {
        atomicAdd(&offsets[tid], s_cnt[tid]);
    }
}

template <int BM>
__global__ void moe_prefix_and_tiles_kernel(
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cur,
    int32_t* __restrict__ tiles,
    int32_t* __restrict__ tile_cnt,
    int E)
{
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_start[128];
    __shared__ int32_t s_key[128];
    __shared__ int32_t s_ord[128];
    __shared__ int32_t s_toff[128];
    int tid = threadIdx.x;
    int c = (tid < E) ? offsets[tid] : 0;
    s_cnt[tid] = c;
    s_start[tid] = c;
    s_key[tid] = c;
    s_ord[tid] = tid;
    __syncthreads();

    #pragma unroll
    for (int d = 1; d < 128; d <<= 1) {
        int v = (tid >= d) ? s_start[tid - d] : 0;
        __syncthreads();
        s_start[tid] += v;
        __syncthreads();
    }
    int exc = (tid > 0) ? s_start[tid - 1] : 0;
    __syncthreads();
    s_start[tid] = exc;
    if (tid < E) {
        offsets[tid] = exc;
        cur[tid] = exc;
        if (tid == E - 1) offsets[E] = exc + c;
    }

    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                int ka = s_key[tid], kb = s_key[ixj];
                if ((desc && ka < kb) || (!desc && ka > kb)) {
                    s_key[tid] = kb;
                    s_key[ixj] = ka;
                    int oa = s_ord[tid];
                    s_ord[tid] = s_ord[ixj];
                    s_ord[ixj] = oa;
                }
            }
            __syncthreads();
        }
    }

    int nt = (s_key[tid] + BM - 1) / BM;
    s_toff[tid] = nt;
    __syncthreads();
    #pragma unroll
    for (int d = 1; d < 128; d <<= 1) {
        int v = (tid >= d) ? s_toff[tid - d] : 0;
        __syncthreads();
        s_toff[tid] += v;
        __syncthreads();
    }
    int t_exc = (tid > 0) ? s_toff[tid - 1] : 0;
    if (tid == 127) tile_cnt[0] = t_exc + nt;
    int exp_id = s_ord[tid];
    int cnt = s_key[tid];
    if (exp_id < E && cnt > 0) {
        int st = s_start[exp_id];
        for (int off = 0, k = 0; off < cnt; off += BM, ++k) {
            tiles[(t_exc + k) * 2 + 0] = exp_id;
            tiles[(t_exc + k) * 2 + 1] = st + off;
        }
    }
}

__global__ void moe_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ cur,
    int32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_wt,
    int total, int E, int K)
{
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_base[128];
    int tid = threadIdx.x;
    if (tid < 128) s_cnt[tid] = 0;
    __syncthreads();
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < total; i += stride) {
        int e = topk_ids[i];
        if ((unsigned)e < (unsigned)E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid < E) {
        s_base[tid] = (s_cnt[tid] > 0) ? atomicAdd(&cur[tid], s_cnt[tid]) : 0;
    }
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + tid; i < total; i += stride) {
        int e = topk_ids[i];
        if ((unsigned)e < (unsigned)E) {
            int p = atomicAdd(&s_base[e], 1);
            sorted_tok[p] = i / K;
            sorted_wt[p] = topk_weights[i];
        }
    }
}

template <int BM>
static inline void launch_moe_group_and_tiles(
    const int32_t* topk_ids, const float* topk_weights,
    int32_t* offsets, int32_t* sorted_tok, float* sorted_wt,
    int32_t* tiles, int32_t* tile_cnt, float* scratch_fp32,
    int T, int E, int K, cudaStream_t stream)
{
    int total = T * K;
    if (scratch_fp32 != nullptr && total >= 4096 && E <= 128) {
        int32_t* cur = reinterpret_cast<int32_t*>(scratch_fp32);
        cudaMemsetAsync(offsets, 0, (size_t)(E + 1) * sizeof(int32_t), stream);
        moe_hist_kernel<<<32, 256, 0, stream>>>(topk_ids, offsets, total, E);
        moe_prefix_and_tiles_kernel<BM><<<1, 128, 0, stream>>>(offsets, cur, tiles, tile_cnt, E);
        moe_scatter_kernel<<<32, 256, 0, stream>>>(topk_ids, topk_weights, cur, sorted_tok, sorted_wt, total, E, K);
    } else {
        moe_group_and_tiles_fast_kernel<BM><<<1, 1024, 0, stream>>>(
            topk_ids, topk_weights, offsets, sorted_tok, sorted_wt, tiles, tile_cnt, T, E, K);
    }
}

__global__ void quantize_bf16_to_nvfp4_rowwise_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale,
    int T, int D)
{
    int K_s = D >> 4;
    int t = blockIdx.y;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || blk >= K_s) return;

    const uint4* row4 = reinterpret_cast<const uint4*>(x + (int64_t)t * D + blk * 16);
    uint4 r0 = row4[0];
    uint4 r1 = row4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(p0[i]);
        float2 f1 = __bfloat1622float2(p1[i]);
        vals[2 * i + 0] = f0.x; vals[2 * i + 1] = f0.y;
        vals[8 + 2 * i + 0] = f1.x; vals[8 + 2 * i + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    uint8_t s_u8 = 0;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
        s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
        if (s_u8 == 0 && bmax > 1e-6f) s_u8 = 1;
        float s_real = e4m3_to_f32(s_u8);
        if (s_real > 0.0f) inv_s = 1.0f / s_real;
    }
    out_scale[(int64_t)t * K_s + blk] = s_u8;
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * p] * inv_s, vals[2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * p] * inv_s, vals[8 + 2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        w0 |= (b0 << (p * 8));
        w1 |= (b1 << (p * 8));
    }
    *reinterpret_cast<uint2*>(out_fp4 + (int64_t)t * (D >> 1) + blk * 8) = make_uint2(w0, w1);
}

__global__ void quantize_bf16_to_mxfp8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int T, int D)
{
    int K_s = D >> 5;
    int t = blockIdx.y;
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int grp = gtid >> 2;
    int sub = gtid & 3;
    if (t >= T || grp >= K_s) return;

    uint4 xv = reinterpret_cast<const uint4*>(x + (int64_t)t * D + grp * 32)[sub];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(xp[0]);
    float2 f1 = __bfloat1622float2(xp[1]);
    float2 f2 = __bfloat1622float2(xp[2]);
    float2 f3 = __bfloat1622float2(xp[3]);
    float bmax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));

    uint8_t s_u8 = 127u;
    float inv_s = 0.0f;
    mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
    if (sub == 0) out_scale[(int64_t)t * K_s + grp] = s_u8;

    uint32_t w0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3)
                | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
    uint32_t w1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3)
                | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
    reinterpret_cast<uint2*>(out_fp8 + (int64_t)t * D + grp * 32)[sub] = make_uint2(w0, w1);
}

__device__ __forceinline__ void red_global_add_v4_bf16x2(__nv_bfloat16* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(ptr);
    uint32_t words[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        atomicAdd(p2 + i, *reinterpret_cast<const __nv_bfloat162*>(&words[i]));
    }
#endif
}

template <int TID_A, int TID_B>
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)TID_A),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)TID_B));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

template <int BYTE_ID, int TID_A, int TID_B>
__device__ __forceinline__ void mma_mxfp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)BYTE_ID), "h"((uint16_t)TID_A),
          "r"(sfb), "h"((uint16_t)BYTE_ID), "h"((uint16_t)TID_B));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

template <int BM>
__global__ void __launch_bounds__(256, 2) moe_nvfp4_w13_swiglu_quant_tc_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_scale,
    int D, int inter, float gate_cap, float up_cap)
{
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.y * 128;
    int N_tot = 2 * inter;
    if (n_base >= N_tot) return;

    constexpr int WM = BM / 32;
    constexpr int WN = 8 / WM;
    constexpr int WARP_N = 128 / WN;
    constexpr int NI_TILES = WARP_N / 8;

    __shared__ uint8_t sm_a[2][BM][80];
    __shared__ uint8_t sm_b[2][128][80];
    __shared__ uint32_t sm_sfa[2][BM][2];
    __shared__ uint32_t sm_sfb[2][128][2];
    __shared__ int32_t sm_tok[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        sm_tok[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid / WN;
    int wn = wid % WN;
    int m_off = wm * 32;
    int n_off = wn * WARP_N;

    int K_bytes = D >> 1;
    int K_s = D >> 4;
    const uint8_t* w_exp = w13_u8 + (int64_t)e * N_tot * K_bytes;
    const uint8_t* s_exp = w13_scale + (int64_t)e * N_tot * K_s;
    float gscale = w13_amax[e] / w13_denom[0];
    float inv_gc = 1.0f / gate_cap;
    float inv_uc = 1.0f / up_cap;
    int inter_half = inter >> 1;
    int inter_s = inter >> 4;
    int num_k = (D + 127) >> 7;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int bcol = k_byte + (c4 << 4);
            if (r < m_len && bcol < K_bytes) {
                cp_async_cg_16(&sm_a[st][r][c4 << 4], x_fp4 + (int64_t)sm_tok[r] * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 128 * 4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < N_tot && bcol < K_bytes) {
                cp_async_cg_16(&sm_b[st][r][c4 << 4], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 7) == 0) && (k_s + 8 <= K_s)) {
            if (tid < 128) {
                if (tid < BM) {
                    if (tid < m_len) {
                        cp_async_ca_8(&sm_sfa[st][tid][0], x_scale + (int64_t)sm_tok[tid] * K_s + k_s);
                    } else {
                        sm_sfa[st][tid][0] = 0u;
                        sm_sfa[st][tid][1] = 0u;
                    }
                }
            } else {
                int r = tid - 128;
                int row = n_base + r;
                if (row < N_tot) {
                    cp_async_ca_8(&sm_sfb[st][r][0], s_exp + (int64_t)row * K_s + k_s);
                } else {
                    sm_sfb[st][r][0] = 0u;
                    sm_sfb[st][r][1] = 0u;
                }
            }
        } else {
            if (tid < BM * 2) {
                int r = tid >> 1;
                int ks_sub = tid & 1;
                int scol = k_s + (ks_sub << 2);
                if (r < m_len && scol < K_s) {
                    cp_async_ca_4(&sm_sfa[st][r][ks_sub], x_scale + (int64_t)sm_tok[r] * K_s + scol);
                } else {
                    sm_sfa[st][r][ks_sub] = 0u;
                }
            }
            {
                int r = tid >> 1;
                int ks_sub = tid & 1;
                int row = n_base + r;
                int scol = k_s + (ks_sub << 2);
                if (row < N_tot && scol < K_s) {
                    cp_async_ca_4(&sm_sfb[st][r][ks_sub], s_exp + (int64_t)row * K_s + scol);
                } else {
                    sm_sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        cp_async_commit();
    };

    float acc[2][NI_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NI_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa = sm_sfa[cur_st][m_off + t * 8 + g][k_step];
            int mat = lane >> 3;
            int sub_r = lane & 7;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac = byte_off + ((mat >= 2) ? 16 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm_a[cur_st][ar][ac]);
            }
            #pragma unroll
            for (int ng = 0; ng < NI_TILES / 4; ++ng) {
                uint32_t sfb = sm_sfb[cur_st][n_off + ng * 32 + t * 8 + g][k_step];
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc = byte_off + ((mat & 1) << 4);
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bc]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bc]);

                mma_nvfp4_m16n8k64<0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);

                mma_nvfp4_m16n8k64<1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
            }
        }
        __syncthreads();
    }

    auto quant_store_16 = [&](int r_local, int blk_j, float y0, float y1, float y2, float y3) {
        float bmax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));
        uint8_t s_u8 = 0;
        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0 && bmax > 1e-6f) s_u8 = 1;
            float s_real = e4m3_to_f32(s_u8);
            if (s_real > 0.0f) inv_s = 1.0f / s_real;
        }
        float p0 = __shfl_xor_sync(0xffffffff, y0, 1);
        float p1 = __shfl_xor_sync(0xffffffff, y1, 1);
        float p2 = __shfl_xor_sync(0xffffffff, y2, 1);
        float p3 = __shfl_xor_sync(0xffffffff, y3, 1);
        uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y0 * inv_s, p0 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y1 * inv_s, p1 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y2 * inv_s, p2 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y3 * inv_s, p3 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b0_hi = __shfl_xor_sync(0xffffffff, b0, 2);
        uint32_t b1_hi = __shfl_xor_sync(0xffffffff, b1, 2);
        uint32_t b2_hi = __shfl_xor_sync(0xffffffff, b2, 2);
        uint32_t b3_hi = __shfl_xor_sync(0xffffffff, b3, 2);
        if (t == 0 && r_local < m_len && blk_j < inter_s) {
            uint32_t w0 = b0 | (b0_hi << 8) | (b1 << 16) | (b1_hi << 24);
            uint32_t w1 = b2 | (b2_hi << 8) | (b3 << 16) | (b3_hi << 24);
            int m_row = m_base + r_local;
            __stcs(reinterpret_cast<uint2*>(act_fp4 + (int64_t)m_row * inter_half + blk_j * 8), make_uint2(w0, w1));
            __stcs(&act_scale[(int64_t)m_row * inter_s + blk_j], s_u8);
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_off + mi * 16 + g;
        int r8 = r0 + 8;
        #pragma unroll
        for (int ng = 0; ng < NI_TILES / 4; ++ng) {
            int blk_j = (n_base + n_off + ng * 32) >> 5;
            float y0[4], y8[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int ni = ng * 4 + s;
                float g0 = acc[mi][ni][0] * gscale;
                float u0 = acc[mi][ni][1] * gscale;
                float sig0 = 1.0f / (1.0f + __expf(-g0));
                y0[s] = fast_tanhf(g0 * inv_gc) * gate_cap * sig0 * fast_tanhf(u0 * inv_uc) * up_cap;

                float g8 = acc[mi][ni][2] * gscale;
                float u8 = acc[mi][ni][3] * gscale;
                float sig8 = 1.0f / (1.0f + __expf(-g8));
                y8[s] = fast_tanhf(g8 * inv_gc) * gate_cap * sig8 * fast_tanhf(u8 * inv_uc) * up_cap;
            }
            quant_store_16(r0, blk_j, y0[0], y0[1], y0[2], y0[3]);
            quant_store_16(r8, blk_j, y8[0], y8[1], y8[2], y8[3]);
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(256, 2) moe_nvfp4_w2_tc_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int inter)
{
    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.x * 128;
    if (n_base >= D) return;

    constexpr int WM = BM / 32;
    constexpr int WN = 8 / WM;
    constexpr int WARP_N = 128 / WN;
    constexpr int NI_TILES = WARP_N / 8;

    __shared__ union {
        struct {
            uint8_t a[2][BM][80];
            uint8_t b[2][128][80];
            uint32_t sfa[2][BM][2];
            uint32_t sfb[2][128][2];
        } ab;
        __nv_bfloat16 c[BM][128];
    } sm;
    __shared__ int32_t sm_tok[BM];
    __shared__ float sm_wt[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        if (tid < m_len) {
            sm_tok[tid] = sorted_tok[m_base + tid];
            sm_wt[tid] = sorted_wt[m_base + tid];
        } else {
            sm_tok[tid] = 0;
            sm_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid / WN;
    int wn = wid % WN;
    int m_off = wm * 32;
    int n_off = wn * WARP_N;

    int K_bytes = inter >> 1;
    int K_s = inter >> 4;
    const uint8_t* w_exp = w2_u8 + (int64_t)e * D * K_bytes;
    const uint8_t* s_exp = w2_scale + (int64_t)e * D * K_s;
    float gscale = w2_amax[e] / w2_denom[0];
    int num_k = (inter + 127) >> 7;
    int hw = tid >> 4;
    int hl = tid & 15;
    int out_col = n_base + hl * 8;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int bcol = k_byte + (c4 << 4);
            if (r < m_len && bcol < K_bytes) {
                cp_async_cg_16(&sm.ab.a[st][r][c4 << 4], act_fp4 + (int64_t)(m_base + r) * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.a[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 128 * 4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < D && bcol < K_bytes) {
                cp_async_cg_16(&sm.ab.b[st][r][c4 << 4], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 7) == 0) && (k_s + 8 <= K_s)) {
            if (tid < 128) {
                if (tid < BM) {
                    if (tid < m_len) {
                        cp_async_ca_8(&sm.ab.sfa[st][tid][0], act_scale + (int64_t)(m_base + tid) * K_s + k_s);
                    } else {
                        sm.ab.sfa[st][tid][0] = 0u;
                        sm.ab.sfa[st][tid][1] = 0u;
                    }
                }
            } else {
                int r = tid - 128;
                int row = n_base + r;
                if (row < D) {
                    cp_async_ca_8(&sm.ab.sfb[st][r][0], s_exp + (int64_t)row * K_s + k_s);
                } else {
                    sm.ab.sfb[st][r][0] = 0u;
                    sm.ab.sfb[st][r][1] = 0u;
                }
            }
        } else {
            if (tid < BM * 2) {
                int r = tid >> 1;
                int ks_sub = tid & 1;
                int scol = k_s + (ks_sub << 2);
                if (r < m_len && scol < K_s) {
                    cp_async_ca_4(&sm.ab.sfa[st][r][ks_sub], act_scale + (int64_t)(m_base + r) * K_s + scol);
                } else {
                    sm.ab.sfa[st][r][ks_sub] = 0u;
                }
            }
            {
                int r = tid >> 1;
                int ks_sub = tid & 1;
                int row = n_base + r;
                int scol = k_s + (ks_sub << 2);
                if (row < D && scol < K_s) {
                    cp_async_ca_4(&sm.ab.sfb[st][r][ks_sub], s_exp + (int64_t)row * K_s + scol);
                } else {
                    sm.ab.sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        cp_async_commit();
    };

    float acc[2][NI_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NI_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa = sm.ab.sfa[cur_st][m_off + t * 8 + g][k_step];
            int mat = lane >> 3;
            int sub_r = lane & 7;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac = byte_off + ((mat >= 2) ? 16 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm.ab.a[cur_st][ar][ac]);
            }
            #pragma unroll
            for (int ng = 0; ng < NI_TILES / 4; ++ng) {
                uint32_t sfb = sm.ab.sfb[cur_st][n_off + ng * 32 + t * 8 + g][k_step];
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc = byte_off + ((mat & 1) << 4);
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.ab.b[cur_st][br01][bc]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm.ab.b[cur_st][br01 + 16][bc]);

                mma_nvfp4_m16n8k64<0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);

                mma_nvfp4_m16n8k64<1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_off + mi * 16 + g;
        int r8 = r0 + 8;
        float sc0 = gscale * sm_wt[r0];
        float sc8 = gscale * sm_wt[r8];
        #pragma unroll
        for (int ni = 0; ni < NI_TILES; ++ni) {
            int c = n_off + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r0][c]) = __floats2bfloat162_rn(acc[mi][ni][0] * sc0, acc[mi][ni][1] * sc0);
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r8][c]) = __floats2bfloat162_rn(acc[mi][ni][2] * sc8, acc[mi][ni][3] * sc8);
        }
    }
    __syncthreads();
    if (out_col + 7 < D) {
        for (int r = hw; r < m_len; r += 16) {
            int tok = sm_tok[r];
            uint4 v = *reinterpret_cast<const uint4*>(&sm.c[r][hl * 8]);
            red_global_add_v4_bf16x2(out_bf16 + (int64_t)tok * D + out_col, v);
        }
    }
}

__global__ void __launch_bounds__(256, 2) moe_nvfp4_w13_bn256_tc_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_scale,
    int D, int inter, float gate_cap, float up_cap)
{
    constexpr int BM = 64;
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.y * 256;
    int N_tot = 2 * inter;
    if (n_base >= N_tot) return;

    __shared__ uint8_t sm_a[2][BM][64];
    __shared__ uint8_t sm_b[2][256][64];
    __shared__ uint32_t sm_sfa[2][BM][2];
    __shared__ uint32_t sm_sfb[2][256][2];
    __shared__ int32_t sm_tok[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        sm_tok[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid >> 2;
    int wn = wid & 3;
    int m_off = wm * 32;
    int n_off = wn * 64;

    int K_bytes = D >> 1;
    int K_s = D >> 4;
    const uint8_t* w_exp = w13_u8 + (int64_t)e * N_tot * K_bytes;
    const uint8_t* s_exp = w13_scale + (int64_t)e * N_tot * K_s;
    float gscale = w13_amax[e] / w13_denom[0];
    float inv_gc = 1.0f / gate_cap;
    float inv_uc = 1.0f / up_cap;
    int inter_half = inter >> 1;
    int inter_s = inter >> 4;
    int num_k = (D + 127) >> 7;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        {
            int r = tid >> 2;
            int c4 = tid & 3;
            int swz_c = (c4 ^ ((r >> 1) & 3)) << 4;
            int bcol = k_byte + (c4 << 4);
            if (r < m_len && bcol < K_bytes) {
                cp_async_cg_16(&sm_a[st][r][swz_c], x_fp4 + (int64_t)sm_tok[r] * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][swz_c]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 256 * 4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int swz_c = (c4 ^ ((r >> 1) & 3)) << 4;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < N_tot && bcol < K_bytes) {
                cp_async_cg_16(&sm_b[st][r][swz_c], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][swz_c]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 7) == 0) && (k_s + 8 <= K_s)) {
            if (tid < BM) {
                if (tid < m_len) {
                    cp_async_ca_8(&sm_sfa[st][tid][0], x_scale + (int64_t)sm_tok[tid] * K_s + k_s);
                } else {
                    sm_sfa[st][tid][0] = 0u;
                    sm_sfa[st][tid][1] = 0u;
                }
            }
            int row = n_base + tid;
            if (row < N_tot) {
                cp_async_ca_8(&sm_sfb[st][tid][0], s_exp + (int64_t)row * K_s + k_s);
            } else {
                sm_sfb[st][tid][0] = 0u;
                sm_sfb[st][tid][1] = 0u;
            }
        } else {
            if (tid < BM * 2) {
                int r = tid >> 1;
                int ks_sub = tid & 1;
                int scol = k_s + (ks_sub << 2);
                if (r < m_len && scol < K_s) {
                    cp_async_ca_4(&sm_sfa[st][r][ks_sub], x_scale + (int64_t)sm_tok[r] * K_s + scol);
                } else {
                    sm_sfa[st][r][ks_sub] = 0u;
                }
            }
            #pragma unroll
            for (int idx = tid; idx < 256 * 2; idx += 256) {
                int r = idx >> 1;
                int ks_sub = idx & 1;
                int row = n_base + r;
                int scol = k_s + (ks_sub << 2);
                if (row < N_tot && scol < K_s) {
                    cp_async_ca_4(&sm_sfb[st][r][ks_sub], s_exp + (int64_t)row * K_s + scol);
                } else {
                    sm_sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        cp_async_commit();
    };

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            uint32_t sfa = sm_sfa[cur_st][m_off + t * 8 + g][k_step];
            int mat = lane >> 3;
            int sub_r = lane & 7;
            int a_c4 = k_step * 2 + ((mat >= 2) ? 1 : 0);
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac = (a_c4 ^ ((ar >> 1) & 3)) << 4;
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm_a[cur_st][ar][ac]);
            }
            int b_c4 = k_step * 2 + (mat & 1);
            #pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                uint32_t sfb = sm_sfb[cur_st][n_off + ng * 32 + t * 8 + g][k_step];
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc = (b_c4 ^ ((br01 >> 1) & 3)) << 4;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bc]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bc]);

                mma_nvfp4_m16n8k64<0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);

                mma_nvfp4_m16n8k64<1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
            }
        }
        __syncthreads();
    }

    auto quant_store_16 = [&](int r_local, int blk_j, float y0, float y1, float y2, float y3) {
        float bmax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));
        uint8_t s_u8 = 0;
        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0 && bmax > 1e-6f) s_u8 = 1;
            float s_real = e4m3_to_f32(s_u8);
            if (s_real > 0.0f) inv_s = 1.0f / s_real;
        }
        float p0 = __shfl_xor_sync(0xffffffff, y0, 1);
        float p1 = __shfl_xor_sync(0xffffffff, y1, 1);
        float p2 = __shfl_xor_sync(0xffffffff, y2, 1);
        float p3 = __shfl_xor_sync(0xffffffff, y3, 1);
        uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y0 * inv_s, p0 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y1 * inv_s, p1 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y2 * inv_s, p2 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y3 * inv_s, p3 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b0_hi = __shfl_xor_sync(0xffffffff, b0, 2);
        uint32_t b1_hi = __shfl_xor_sync(0xffffffff, b1, 2);
        uint32_t b2_hi = __shfl_xor_sync(0xffffffff, b2, 2);
        uint32_t b3_hi = __shfl_xor_sync(0xffffffff, b3, 2);
        if (t == 0 && r_local < m_len && blk_j < inter_s) {
            uint32_t w0 = b0 | (b0_hi << 8) | (b1 << 16) | (b1_hi << 24);
            uint32_t w1 = b2 | (b2_hi << 8) | (b3 << 16) | (b3_hi << 24);
            int m_row = m_base + r_local;
            __stcs(reinterpret_cast<uint2*>(act_fp4 + (int64_t)m_row * inter_half + blk_j * 8), make_uint2(w0, w1));
            __stcs(&act_scale[(int64_t)m_row * inter_s + blk_j], s_u8);
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_off + mi * 16 + g;
        int r8 = r0 + 8;
        #pragma unroll
        for (int ng = 0; ng < 2; ++ng) {
            int blk_j = (n_base + n_off + ng * 32) >> 5;
            float y0[4], y8[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int ni = ng * 4 + s;
                float g0 = acc[mi][ni][0] * gscale;
                float u0 = acc[mi][ni][1] * gscale;
                float sig0 = 1.0f / (1.0f + __expf(-g0));
                y0[s] = fast_tanhf(g0 * inv_gc) * gate_cap * sig0 * fast_tanhf(u0 * inv_uc) * up_cap;

                float g8 = acc[mi][ni][2] * gscale;
                float u8 = acc[mi][ni][3] * gscale;
                float sig8 = 1.0f / (1.0f + __expf(-g8));
                y8[s] = fast_tanhf(g8 * inv_gc) * gate_cap * sig8 * fast_tanhf(u8 * inv_uc) * up_cap;
            }
            quant_store_16(r0, blk_j, y0[0], y0[1], y0[2], y0[3]);
            quant_store_16(r8, blk_j, y8[0], y8[1], y8[2], y8[3]);
        }
    }
}

__global__ void __launch_bounds__(256, 2) moe_nvfp4_w2_bn256_tc_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int inter)
{
    constexpr int BM = 64;
    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.x * 256;
    if (n_base >= D) return;

    __shared__ union {
        struct {
            uint8_t a[2][BM][64];
            uint8_t b[2][256][64];
            uint32_t sfa[2][BM][2];
            uint32_t sfb[2][256][2];
        } ab;
        __nv_bfloat16 c[BM][256];
    } sm;
    __shared__ int32_t sm_tok[BM];
    __shared__ float sm_wt[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        if (tid < m_len) {
            sm_tok[tid] = sorted_tok[m_base + tid];
            sm_wt[tid] = sorted_wt[m_base + tid];
        } else {
            sm_tok[tid] = 0;
            sm_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid >> 2;
    int wn = wid & 3;
    int m_off = wm * 32;
    int n_off = wn * 64;

    int K_bytes = inter >> 1;
    int K_s = inter >> 4;
    const uint8_t* w_exp = w2_u8 + (int64_t)e * D * K_bytes;
    const uint8_t* s_exp = w2_scale + (int64_t)e * D * K_s;
    float gscale = w2_amax[e] / w2_denom[0];
    int num_k = (inter + 127) >> 7;
    int out_col = n_base + lane * 8;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        {
            int r = tid >> 2;
            int c4 = tid & 3;
            int swz_c = (c4 ^ ((r >> 1) & 3)) << 4;
            int bcol = k_byte + (c4 << 4);
            if (r < m_len && bcol < K_bytes) {
                cp_async_cg_16(&sm.ab.a[st][r][swz_c], act_fp4 + (int64_t)(m_base + r) * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.a[st][r][swz_c]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 256 * 4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int swz_c = (c4 ^ ((r >> 1) & 3)) << 4;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < D && bcol < K_bytes) {
                cp_async_cg_16(&sm.ab.b[st][r][swz_c], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.b[st][r][swz_c]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 7) == 0) && (k_s + 8 <= K_s)) {
            if (tid < BM) {
                if (tid < m_len) {
                    cp_async_ca_8(&sm.ab.sfa[st][tid][0], act_scale + (int64_t)(m_base + tid) * K_s + k_s);
                } else {
                    sm.ab.sfa[st][tid][0] = 0u;
                    sm.ab.sfa[st][tid][1] = 0u;
                }
            }
            int row = n_base + tid;
            if (row < D) {
                cp_async_ca_8(&sm.ab.sfb[st][tid][0], s_exp + (int64_t)row * K_s + k_s);
            } else {
                sm.ab.sfb[st][tid][0] = 0u;
                sm.ab.sfb[st][tid][1] = 0u;
            }
        } else {
            if (tid < BM * 2) {
                int r = tid >> 1;
                int ks_sub = tid & 1;
                int scol = k_s + (ks_sub << 2);
                if (r < m_len && scol < K_s) {
                    cp_async_ca_4(&sm.ab.sfa[st][r][ks_sub], act_scale + (int64_t)(m_base + r) * K_s + scol);
                } else {
                    sm.ab.sfa[st][r][ks_sub] = 0u;
                }
            }
            #pragma unroll
            for (int idx = tid; idx < 256 * 2; idx += 256) {
                int r = idx >> 1;
                int ks_sub = idx & 1;
                int row = n_base + r;
                int scol = k_s + (ks_sub << 2);
                if (row < D && scol < K_s) {
                    cp_async_ca_4(&sm.ab.sfb[st][r][ks_sub], s_exp + (int64_t)row * K_s + scol);
                } else {
                    sm.ab.sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        cp_async_commit();
    };

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            uint32_t sfa = sm.ab.sfa[cur_st][m_off + t * 8 + g][k_step];
            int mat = lane >> 3;
            int sub_r = lane & 7;
            int a_c4 = k_step * 2 + ((mat >= 2) ? 1 : 0);
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac = (a_c4 ^ ((ar >> 1) & 3)) << 4;
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm.ab.a[cur_st][ar][ac]);
            }
            int b_c4 = k_step * 2 + (mat & 1);
            #pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                uint32_t sfb = sm.ab.sfb[cur_st][n_off + ng * 32 + t * 8 + g][k_step];
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc = (b_c4 ^ ((br01 >> 1) & 3)) << 4;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.ab.b[cur_st][br01][bc]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm.ab.b[cur_st][br01 + 16][bc]);

                mma_nvfp4_m16n8k64<0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);

                mma_nvfp4_m16n8k64<1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_off + mi * 16 + g;
        int r8 = r0 + 8;
        float sc0 = gscale * sm_wt[r0];
        float sc8 = gscale * sm_wt[r8];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c = n_off + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r0][c]) = __floats2bfloat162_rn(acc[mi][ni][0] * sc0, acc[mi][ni][1] * sc0);
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r8][c]) = __floats2bfloat162_rn(acc[mi][ni][2] * sc8, acc[mi][ni][3] * sc8);
        }
    }
    __syncthreads();
    if (out_col + 7 < D) {
        for (int r = wid; r < m_len; r += 8) {
            int tok = sm_tok[r];
            uint4 v = *reinterpret_cast<const uint4*>(&sm.c[r][lane * 8]);
            red_global_add_v4_bf16x2(out_bf16 + (int64_t)tok * D + out_col, v);
        }
    }
}

__global__ void __launch_bounds__(256, 2) moe_mxfp8_w13_swiglu_quant_tc_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale,
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ act_scale,
    int D, int inter, float gate_cap, float up_cap)
{
    constexpr int BM = 64;
    constexpr int BN = 256;
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.y * BN;
    int N_tot = 2 * inter;
    if (n_base >= N_tot) return;

    __shared__ uint8_t sm_a[2][BM][64];
    __shared__ uint8_t sm_b[2][BN][64];
    __shared__ uint16_t sm_sfa[2][BM];
    __shared__ uint16_t sm_sfb[2][BN];
    __shared__ int32_t sm_tok[BM];
    __shared__ float sm_wt[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        if (tid < m_len) {
            sm_tok[tid] = sorted_tok[m_base + tid];
            sm_wt[tid] = sorted_wt[m_base + tid];
        } else {
            sm_tok[tid] = 0;
            sm_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid >> 2;
    int wn = wid & 3;
    int m_off = wm * 32;
    int n_off = wn * 64;

    int K_s = D >> 5;
    const uint8_t* w_exp = w13_e4m3 + (int64_t)e * N_tot * D;
    const uint8_t* s_exp = w13_scale + (int64_t)e * N_tot * K_s;
    float inv_gc = 1.0f / gate_cap;
    float inv_uc = 1.0f / up_cap;
    int inter_s = inter >> 5;
    int blk_j = (n_base + n_off) >> 6;
    int num_k = D >> 6;

    auto issue_stage = [&](int st, int k_col, int k_s) {
        {
            int r = tid >> 2;
            int c4 = tid & 3;
            int swz_c4 = c4 ^ ((r >> 1) & 3);
            int bcol = k_col + (c4 << 4);
            if (r < m_len && bcol < D) {
                cp_async_cg_16(&sm_a[st][r][swz_c4 << 4], x_fp8 + (int64_t)sm_tok[r] * D + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][swz_c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * 4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int swz_c4 = c4 ^ ((r >> 1) & 3);
            int row = n_base + r;
            int bcol = k_col + (c4 << 4);
            if (row < N_tot && bcol < D) {
                cp_async_cg_16(&sm_b[st][r][swz_c4 << 4], w_exp + (int64_t)row * D + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][swz_c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < BM) {
            sm_sfa[st][tid] = (tid < m_len && k_s < K_s)
                ? *reinterpret_cast<const uint16_t*>(x_scale + (int64_t)sm_tok[tid] * K_s + k_s)
                : (uint16_t)0x7f7fu;
        }
        {
            int r = tid;
            int row = n_base + r;
            sm_sfb[st][r] = (row < N_tot && k_s < K_s)
                ? *reinterpret_cast<const uint16_t*>(s_exp + (int64_t)row * K_s + k_s)
                : (uint16_t)0x7f7fu;
        }
        cp_async_commit();
    };

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 2);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t sfa = (uint32_t)sm_sfa[cur_st][m_off + t * 8 + g];
        uint32_t sfb0 = (uint32_t)sm_sfb[cur_st][n_off + t * 8 + g];
        uint32_t sfb1 = (uint32_t)sm_sfb[cur_st][n_off + 32 + t * 8 + g];

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int mat = lane >> 3;
            int sub_r = lane & 7;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac4 = (k_step << 1) + ((mat >= 2) ? 1 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm_a[cur_st][ar][(ac4 ^ ((ar >> 1) & 3)) << 4]);
            }
            auto run_group = [&](int ng, uint32_t sfb) {
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc4 = (k_step << 1) + (mat & 1);
                int swz_b = (bc4 ^ ((br01 >> 1) & 3)) << 4;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][swz_b]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][swz_b]);
                if (k_step == 0) {
                    mma_mxfp8_m16n8k32<0, 0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
                } else {
                    mma_mxfp8_m16n8k32<1, 0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
                }
            };
            run_group(0, sfb0);
            run_group(1, sfb1);
        }
        __syncthreads();
    }

    auto quant_store_32 = [&](int r_local, float y[8]) {
        float bmax = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) bmax = fmaxf(bmax, fabsf(y[s]));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));
        uint8_t s_u8 = 127u;
        float inv_s = 0.0f;
        mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
        uint32_t p0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[0] * inv_s, y[1] * inv_s), __NV_SATFINITE, __NV_E4M3)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[2] * inv_s, y[3] * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
        uint32_t p1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[4] * inv_s, y[5] * inv_s), __NV_SATFINITE, __NV_E4M3)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(y[6] * inv_s, y[7] * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
        int bl = lane & ~3;
        uint32_t a0 = __shfl_sync(0xffffffff, p0, bl + 0);
        uint32_t a1 = __shfl_sync(0xffffffff, p0, bl + 1);
        uint32_t a2 = __shfl_sync(0xffffffff, p0, bl + 2);
        uint32_t a3 = __shfl_sync(0xffffffff, p0, bl + 3);
        uint32_t b0 = __shfl_sync(0xffffffff, p1, bl + 0);
        uint32_t b1 = __shfl_sync(0xffffffff, p1, bl + 1);
        uint32_t b2 = __shfl_sync(0xffffffff, p1, bl + 2);
        uint32_t b3 = __shfl_sync(0xffffffff, p1, bl + 3);
        if (r_local < m_len && blk_j < inter_s) {
            int m_row = m_base + r_local;
            if (t == 0) __stcs(&act_scale[(int64_t)m_row * inter_s + blk_j], s_u8);
            uint32_t c0 = (t < 2) ? a0 : b0;
            uint32_t c1 = (t < 2) ? a1 : b1;
            uint32_t c2 = (t < 2) ? a2 : b2;
            uint32_t c3 = (t < 2) ? a3 : b3;
            int sh = (t & 1) ? 16 : 0;
            uint32_t w0 = ((c0 >> sh) & 0xffu) | (((c1 >> sh) & 0xffu) << 8)
                        | (((c2 >> sh) & 0xffu) << 16) | (((c3 >> sh) & 0xffu) << 24);
            uint32_t w1 = ((c0 >> (sh + 8)) & 0xffu) | (((c1 >> (sh + 8)) & 0xffu) << 8)
                        | (((c2 >> (sh + 8)) & 0xffu) << 16) | (((c3 >> (sh + 8)) & 0xffu) << 24);
            uint8_t* dst = act_fp8 + (int64_t)m_row * inter + blk_j * 32;
            __stcs(reinterpret_cast<uint2*>(dst + t * 8), make_uint2(w0, w1));
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_off + mi * 16 + g;
        int r8 = r0 + 8;
        float wt0 = sm_wt[r0];
        float wt8 = sm_wt[r8];
        float y0[8], y8[8];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float g0 = acc[mi][s][0];
            float u0 = acc[mi][s][1];
            float sig0 = 1.0f / (1.0f + __expf(-g0));
            y0[s] = (fast_tanhf(g0 * inv_gc) * gate_cap * sig0 * fast_tanhf(u0 * inv_uc) * up_cap) * wt0;

            float g8 = acc[mi][s][2];
            float u8 = acc[mi][s][3];
            float sig8 = 1.0f / (1.0f + __expf(-g8));
            y8[s] = (fast_tanhf(g8 * inv_gc) * gate_cap * sig8 * fast_tanhf(u8 * inv_uc) * up_cap) * wt8;
        }
        quant_store_32(r0, y0);
        quant_store_32(r8, y8);
    }
}

__global__ void __launch_bounds__(256, 2) moe_mxfp8_w2_tc_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int inter)
{
    constexpr int BM = 64;
    constexpr int BN = 256;
    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.x * BN;
    if (n_base >= D) return;

    __shared__ union {
        struct {
            uint8_t a[2][BM][64];
            uint8_t b[2][BN][64];
            uint16_t sfa[2][BM];
            uint16_t sfb[2][BN];
        } ab;
        __nv_bfloat16 c[BM][BN];
    } sm;
    __shared__ int32_t sm_tok[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        sm_tok[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid >> 2;
    int wn = wid & 3;
    int m_off = wm * 32;
    int n_off = wn * 64;

    int K_s = inter >> 5;
    const uint8_t* w_exp = w2_e4m3 + (int64_t)e * D * inter;
    const uint8_t* s_exp = w2_scale + (int64_t)e * D * K_s;
    int num_k = inter >> 6;
    int out_col = n_base + lane * 8;

    auto issue_stage = [&](int st, int k_col, int k_s) {
        {
            int r = tid >> 2;
            int c4 = tid & 3;
            int swz_c4 = c4 ^ ((r >> 1) & 3);
            int bcol = k_col + (c4 << 4);
            if (r < m_len && bcol < inter) {
                cp_async_cg_16(&sm.ab.a[st][r][swz_c4 << 4], act_fp8 + (int64_t)(m_base + r) * inter + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.a[st][r][swz_c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * 4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int swz_c4 = c4 ^ ((r >> 1) & 3);
            int row = n_base + r;
            int bcol = k_col + (c4 << 4);
            if (row < D && bcol < inter) {
                cp_async_cg_16(&sm.ab.b[st][r][swz_c4 << 4], w_exp + (int64_t)row * inter + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.b[st][r][swz_c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < BM) {
            sm.ab.sfa[st][tid] = (tid < m_len && k_s < K_s)
                ? *reinterpret_cast<const uint16_t*>(act_scale + (int64_t)(m_base + tid) * K_s + k_s)
                : (uint16_t)0x7f7fu;
        }
        {
            int r = tid;
            int row = n_base + r;
            sm.ab.sfb[st][r] = (row < D && k_s < K_s)
                ? *reinterpret_cast<const uint16_t*>(s_exp + (int64_t)row * K_s + k_s)
                : (uint16_t)0x7f7fu;
        }
        cp_async_commit();
    };

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 2);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t sfa = (uint32_t)sm.ab.sfa[cur_st][m_off + t * 8 + g];
        uint32_t sfb0 = (uint32_t)sm.ab.sfb[cur_st][n_off + t * 8 + g];
        uint32_t sfb1 = (uint32_t)sm.ab.sfb[cur_st][n_off + 32 + t * 8 + g];

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int mat = lane >> 3;
            int sub_r = lane & 7;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac4 = (k_step << 1) + ((mat >= 2) ? 1 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm.ab.a[cur_st][ar][(ac4 ^ ((ar >> 1) & 3)) << 4]);
            }
            auto run_group = [&](int ng, uint32_t sfb) {
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc4 = (k_step << 1) + (mat & 1);
                int swz_b = (bc4 ^ ((br01 >> 1) & 3)) << 4;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.ab.b[cur_st][br01][swz_b]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm.ab.b[cur_st][br01 + 16][swz_b]);
                if (k_step == 0) {
                    mma_mxfp8_m16n8k32<0, 0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                    mma_mxfp8_m16n8k32<0, 1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
                } else {
                    mma_mxfp8_m16n8k32<1, 0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                                a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                    mma_mxfp8_m16n8k32<1, 1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                                a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
                }
            };
            run_group(0, sfb0);
            run_group(1, sfb1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_off + mi * 16 + g;
        int r8 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c = n_off + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r0][c]) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r8][c]) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
    __syncthreads();
    if (out_col + 7 < D) {
        for (int r = wid; r < m_len; r += 8) {
            int tok = sm_tok[r];
            uint4 v = *reinterpret_cast<const uint4*>(&sm.c[r][lane * 8]);
            red_global_add_v4_bf16x2(out_bf16 + (int64_t)tok * D + out_col, v);
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(128, 4) moe_nvfp4_w13_swiglu_quant_tc_small_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_scale,
    int D, int inter, float gate_cap, float up_cap)
{
    constexpr int MI = BM / 16;
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.y * 128;
    int N_tot = 2 * inter;
    if (n_base >= N_tot) return;

    __shared__ uint8_t sm_a[2][BM][80];
    __shared__ uint8_t sm_b[2][128][80];
    __shared__ uint32_t sm_sfa[2][BM][2];
    __shared__ uint32_t sm_sfb[2][128][2];
    __shared__ int32_t sm_tok[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        sm_tok[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int n_off = wid * 32;

    int K_bytes = D >> 1;
    int K_s = D >> 4;
    const uint8_t* w_exp = w13_u8 + (int64_t)e * N_tot * K_bytes;
    const uint8_t* s_exp = w13_scale + (int64_t)e * N_tot * K_s;
    float gscale = w13_amax[e] / w13_denom[0];
    float inv_gc = 1.0f / gate_cap;
    float inv_uc = 1.0f / up_cap;
    int inter_half = inter >> 1;
    int inter_s = inter >> 4;
    int num_k = (D + 127) >> 7;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += 128) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int bcol = k_byte + (c4 << 4);
            if (r < m_len && bcol < K_bytes) {
                cp_async_cg_16(&sm_a[st][r][c4 << 4], x_fp4 + (int64_t)sm_tok[r] * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 128 * 4; idx += 128) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < N_tot && bcol < K_bytes) {
                cp_async_cg_16(&sm_b[st][r][c4 << 4], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 7) == 0) && (k_s + 8 <= K_s)) {
            if (tid < BM) {
                if (tid < m_len) {
                    cp_async_ca_8(&sm_sfa[st][tid][0], x_scale + (int64_t)sm_tok[tid] * K_s + k_s);
                } else {
                    sm_sfa[st][tid][0] = 0u;
                    sm_sfa[st][tid][1] = 0u;
                }
            }
            int row = n_base + tid;
            if (row < N_tot) {
                cp_async_ca_8(&sm_sfb[st][tid][0], s_exp + (int64_t)row * K_s + k_s);
            } else {
                sm_sfb[st][tid][0] = 0u;
                sm_sfb[st][tid][1] = 0u;
            }
        } else {
            if (tid < BM * 2) {
                int r = tid >> 1;
                int ks_sub = tid & 1;
                int scol = k_s + (ks_sub << 2);
                if (r < m_len && scol < K_s) {
                    cp_async_ca_4(&sm_sfa[st][r][ks_sub], x_scale + (int64_t)sm_tok[r] * K_s + scol);
                } else {
                    sm_sfa[st][r][ks_sub] = 0u;
                }
            }
            #pragma unroll
            for (int idx = tid; idx < 256; idx += 128) {
                int r = idx >> 1;
                int ks_sub = idx & 1;
                int row = n_base + r;
                int scol = k_s + (ks_sub << 2);
                if (row < N_tot && scol < K_s) {
                    cp_async_ca_4(&sm_sfb[st][r][ks_sub], s_exp + (int64_t)row * K_s + scol);
                } else {
                    sm_sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        cp_async_commit();
    };

    float acc[MI][4][4];
    #pragma unroll
    for (int mi = 0; mi < MI; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa = (BM == 16) ? ((t < 2) ? sm_sfa[cur_st][t * 8 + g][k_step] : 0u) : sm_sfa[cur_st][t * 8 + g][k_step];
            int mat = lane >> 3;
            int sub_r = lane & 7;
            uint32_t a_reg[MI][4];
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                int ar = mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac = byte_off + ((mat >= 2) ? 16 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm_a[cur_st][ar][ac]);
            }

            uint32_t sfb = sm_sfb[cur_st][n_off + t * 8 + g][k_step];
            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            int br01 = n_off + (mat >> 1) * 8 + sub_r;
            int bc = byte_off + ((mat & 1) << 4);
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bc]);
            ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bc]);

            mma_nvfp4_m16n8k64<0, 0>(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 1>(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 2>(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 3>(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);
            if constexpr (MI == 2) {
                mma_nvfp4_m16n8k64<1, 0>(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
            }
        }
        __syncthreads();
    }

    auto quant_store_16 = [&](int r_local, int blk_j, float y0, float y1, float y2, float y3) {
        float bmax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));
        uint8_t s_u8 = 0;
        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0 && bmax > 1e-6f) s_u8 = 1;
            float s_real = e4m3_to_f32(s_u8);
            if (s_real > 0.0f) inv_s = 1.0f / s_real;
        }
        float p0 = __shfl_xor_sync(0xffffffff, y0, 1);
        float p1 = __shfl_xor_sync(0xffffffff, y1, 1);
        float p2 = __shfl_xor_sync(0xffffffff, y2, 1);
        float p3 = __shfl_xor_sync(0xffffffff, y3, 1);
        uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y0 * inv_s, p0 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y1 * inv_s, p1 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y2 * inv_s, p2 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y3 * inv_s, p3 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b0_hi = __shfl_xor_sync(0xffffffff, b0, 2);
        uint32_t b1_hi = __shfl_xor_sync(0xffffffff, b1, 2);
        uint32_t b2_hi = __shfl_xor_sync(0xffffffff, b2, 2);
        uint32_t b3_hi = __shfl_xor_sync(0xffffffff, b3, 2);
        if (t == 0 && r_local < m_len && blk_j < inter_s) {
            uint32_t w0 = b0 | (b0_hi << 8) | (b1 << 16) | (b1_hi << 24);
            uint32_t w1 = b2 | (b2_hi << 8) | (b3 << 16) | (b3_hi << 24);
            int m_row = m_base + r_local;
            __stcs(reinterpret_cast<uint2*>(act_fp4 + (int64_t)m_row * inter_half + blk_j * 8), make_uint2(w0, w1));
            __stcs(&act_scale[(int64_t)m_row * inter_s + blk_j], s_u8);
        }
    };

    int blk_j = (n_base + n_off) >> 5;
    #pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        int r0 = mi * 16 + g;
        int r8 = r0 + 8;
        float y0[4], y8[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float g0 = acc[mi][s][0] * gscale;
            float u0 = acc[mi][s][1] * gscale;
            float sig0 = 1.0f / (1.0f + __expf(-g0));
            y0[s] = fast_tanhf(g0 * inv_gc) * gate_cap * sig0 * fast_tanhf(u0 * inv_uc) * up_cap;

            float g8 = acc[mi][s][2] * gscale;
            float u8 = acc[mi][s][3] * gscale;
            float sig8 = 1.0f / (1.0f + __expf(-g8));
            y8[s] = fast_tanhf(g8 * inv_gc) * gate_cap * sig8 * fast_tanhf(u8 * inv_uc) * up_cap;
        }
        quant_store_16(r0, blk_j, y0[0], y0[1], y0[2], y0[3]);
        quant_store_16(r8, blk_j, y8[0], y8[1], y8[2], y8[3]);
    }
}

template <int BM>
__global__ void __launch_bounds__(128, 4) moe_nvfp4_w2_tc_small_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int inter)
{
    constexpr int MI = BM / 16;
    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.x * 128;
    if (n_base >= D) return;

    __shared__ union {
        struct {
            uint8_t a[2][BM][80];
            uint8_t b[2][128][80];
            uint32_t sfa[2][BM][2];
            uint32_t sfb[2][128][2];
        } ab;
        __nv_bfloat16 c[BM][128];
    } sm;
    __shared__ int32_t sm_tok[BM];
    __shared__ float sm_wt[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        if (tid < m_len) {
            sm_tok[tid] = sorted_tok[m_base + tid];
            sm_wt[tid] = sorted_wt[m_base + tid];
        } else {
            sm_tok[tid] = 0;
            sm_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int n_off = wid * 32;

    int K_bytes = inter >> 1;
    int K_s = inter >> 4;
    const uint8_t* w_exp = w2_u8 + (int64_t)e * D * K_bytes;
    const uint8_t* s_exp = w2_scale + (int64_t)e * D * K_s;
    float gscale = w2_amax[e] / w2_denom[0];
    int num_k = (inter + 127) >> 7;
    int hw = tid >> 4;
    int hl = tid & 15;
    int out_col = n_base + hl * 8;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += 128) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int bcol = k_byte + (c4 << 4);
            if (r < m_len && bcol < K_bytes) {
                cp_async_cg_16(&sm.ab.a[st][r][c4 << 4], act_fp4 + (int64_t)(m_base + r) * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.a[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 128 * 4; idx += 128) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < D && bcol < K_bytes) {
                cp_async_cg_16(&sm.ab.b[st][r][c4 << 4], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 7) == 0) && (k_s + 8 <= K_s)) {
            if (tid < BM) {
                if (tid < m_len) {
                    cp_async_ca_8(&sm.ab.sfa[st][tid][0], act_scale + (int64_t)(m_base + tid) * K_s + k_s);
                } else {
                    sm.ab.sfa[st][tid][0] = 0u;
                    sm.ab.sfa[st][tid][1] = 0u;
                }
            }
            int row = n_base + tid;
            if (row < D) {
                cp_async_ca_8(&sm.ab.sfb[st][tid][0], s_exp + (int64_t)row * K_s + k_s);
            } else {
                sm.ab.sfb[st][tid][0] = 0u;
                sm.ab.sfb[st][tid][1] = 0u;
            }
        } else {
            if (tid < BM * 2) {
                int r = tid >> 1;
                int ks_sub = tid & 1;
                int scol = k_s + (ks_sub << 2);
                if (r < m_len && scol < K_s) {
                    cp_async_ca_4(&sm.ab.sfa[st][r][ks_sub], act_scale + (int64_t)(m_base + r) * K_s + scol);
                } else {
                    sm.ab.sfa[st][r][ks_sub] = 0u;
                }
            }
            #pragma unroll
            for (int idx = tid; idx < 256; idx += 128) {
                int r = idx >> 1;
                int ks_sub = idx & 1;
                int row = n_base + r;
                int scol = k_s + (ks_sub << 2);
                if (row < D && scol < K_s) {
                    cp_async_ca_4(&sm.ab.sfb[st][r][ks_sub], s_exp + (int64_t)row * K_s + scol);
                } else {
                    sm.ab.sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        cp_async_commit();
    };

    float acc[MI][4][4];
    #pragma unroll
    for (int mi = 0; mi < MI; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa = (BM == 16) ? ((t < 2) ? sm.ab.sfa[cur_st][t * 8 + g][k_step] : 0u) : sm.ab.sfa[cur_st][t * 8 + g][k_step];
            int mat = lane >> 3;
            int sub_r = lane & 7;
            uint32_t a_reg[MI][4];
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                int ar = mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac = byte_off + ((mat >= 2) ? 16 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm.ab.a[cur_st][ar][ac]);
            }

            uint32_t sfb = sm.ab.sfb[cur_st][n_off + t * 8 + g][k_step];
            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            int br01 = n_off + (mat >> 1) * 8 + sub_r;
            int bc = byte_off + ((mat & 1) << 4);
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.ab.b[cur_st][br01][bc]);
            ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm.ab.b[cur_st][br01 + 16][bc]);

            mma_nvfp4_m16n8k64<0, 0>(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 1>(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 2>(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 3>(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);
            if constexpr (MI == 2) {
                mma_nvfp4_m16n8k64<1, 0>(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        int r0 = mi * 16 + g;
        int r8 = r0 + 8;
        float sc0 = gscale * sm_wt[r0];
        float sc8 = gscale * sm_wt[r8];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c = n_off + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r0][c]) = __floats2bfloat162_rn(acc[mi][ni][0] * sc0, acc[mi][ni][1] * sc0);
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r8][c]) = __floats2bfloat162_rn(acc[mi][ni][2] * sc8, acc[mi][ni][3] * sc8);
        }
    }
    __syncthreads();
    if (out_col + 7 < D) {
        for (int r = hw; r < m_len; r += 8) {
            int tok = sm_tok[r];
            uint4 v = *reinterpret_cast<const uint4*>(&sm.c[r][hl * 8]);
            red_global_add_v4_bf16x2(out_bf16 + (int64_t)tok * D + out_col, v);
        }
    }
}

template <int BM, int BN>
__global__ void __launch_bounds__(((BM == 64) ? 2 : 1) * (BN / 32) * 32, (BM == 64 && BN == 128) ? 1 : 2)
moe_nvfp4_w13_swiglu_quant_tc_k256_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_scale,
    int D, int inter, float gate_cap, float up_cap)
{
    constexpr int WM = (BM == 64) ? 2 : 1;
    constexpr int MI = (BM == 16) ? 1 : 2;
    constexpr int WN = BN / 32;
    constexpr int NWARPS = WM * WN;
    constexpr int NTHREADS = NWARPS * 32;

    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.y * BN;
    int N_tot = 2 * inter;
    if (n_base >= N_tot) return;

    __shared__ __align__(128) uint8_t sm_a[2][BM][128];
    __shared__ __align__(128) uint8_t sm_b[2][BN][128];
    __shared__ __align__(16) uint32_t sm_sfa[2][BM][4];
    __shared__ __align__(16) uint32_t sm_sfb[2][BN][4];
    __shared__ int32_t sm_tok[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        sm_tok[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid / WN;
    int wn = wid % WN;
    int m_off = wm * 32;
    int n_off = wn * 32;

    int K_bytes = D >> 1;
    int K_s = D >> 4;
    const uint8_t* w_exp = w13_u8 + (int64_t)e * N_tot * K_bytes;
    const uint8_t* s_exp = w13_scale + (int64_t)e * N_tot * K_s;
    float gscale = w13_amax[e] / w13_denom[0];
    float inv_gc = 1.0f / gate_cap;
    float inv_uc = 1.0f / up_cap;
    int inter_half = inter >> 1;
    int inter_s = inter >> 4;
    int num_k = (D + 255) >> 8;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BM * 8; idx += NTHREADS) {
            int r = idx >> 3;
            int c8 = idx & 7;
            int bcol = k_byte + (c8 << 4);
            int swz = (c8 ^ (r & 7)) << 4;
            if (r < m_len && bcol < K_bytes) {
                cp_async_cg_16(&sm_a[st][r][swz], x_fp4 + (int64_t)sm_tok[r] * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][swz]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * 8; idx += NTHREADS) {
            int r = idx >> 3;
            int c8 = idx & 7;
            int row = n_base + r;
            int bcol = k_byte + (c8 << 4);
            int swz = (c8 ^ (r & 7)) << 4;
            if (row < N_tot && bcol < K_bytes) {
                cp_async_cg_16(&sm_b[st][r][swz], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][swz]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 15) == 0) && (k_s + 16 <= K_s)) {
            for (int r = tid; r < BM; r += NTHREADS) {
                if (r < m_len) {
                    cp_async_ca_16(&sm_sfa[st][r][0], x_scale + (int64_t)sm_tok[r] * K_s + k_s);
                } else {
                    *reinterpret_cast<uint4*>(&sm_sfa[st][r][0]) = make_uint4(0, 0, 0, 0);
                }
            }
            for (int r = tid; r < BN; r += NTHREADS) {
                int row = n_base + r;
                if (row < N_tot) {
                    cp_async_ca_16(&sm_sfb[st][r][0], s_exp + (int64_t)row * K_s + k_s);
                } else {
                    *reinterpret_cast<uint4*>(&sm_sfb[st][r][0]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            for (int idx = tid; idx < BM * 4; idx += NTHREADS) {
                int r = idx >> 2;
                int ks_sub = idx & 3;
                int scol = k_s + (ks_sub << 2);
                if (r < m_len && scol < K_s) {
                    cp_async_ca_4(&sm_sfa[st][r][ks_sub], x_scale + (int64_t)sm_tok[r] * K_s + scol);
                } else {
                    sm_sfa[st][r][ks_sub] = 0u;
                }
            }
            for (int idx = tid; idx < BN * 4; idx += NTHREADS) {
                int r = idx >> 2;
                int ks_sub = idx & 3;
                int row = n_base + r;
                int scol = k_s + (ks_sub << 2);
                if (row < N_tot && scol < K_s) {
                    cp_async_ca_4(&sm_sfb[st][r][ks_sub], s_exp + (int64_t)row * K_s + scol);
                } else {
                    sm_sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        cp_async_commit();
    };

    float acc[MI][4][4];
    #pragma unroll
    for (int mi = 0; mi < MI; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 128, (kt + 1) * 16);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int mat = lane >> 3;
        int sub_r = lane & 7;
        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            uint32_t sfa = (BM == 16) ? ((t < 2) ? sm_sfa[cur_st][t * 8 + g][k_step] : 0u)
                                      : sm_sfa[cur_st][m_off + t * 8 + g][k_step];
            uint32_t a_reg[MI][4];
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int c8 = k_step * 2 + ((mat >= 2) ? 1 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm_a[cur_st][ar][(c8 ^ (ar & 7)) << 4]);
            }

            uint32_t sfb = sm_sfb[cur_st][n_off + t * 8 + g][k_step];
            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            int br01 = n_off + (mat >> 1) * 8 + sub_r;
            int bc8 = k_step * 2 + (mat & 1);
            int bswz = (bc8 ^ (br01 & 7)) << 4;
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bswz]);
            ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bswz]);

            mma_nvfp4_m16n8k64<0, 0>(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 1>(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 2>(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 3>(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);
            if constexpr (MI == 2) {
                mma_nvfp4_m16n8k64<1, 0>(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
            }
        }
        __syncthreads();
    }

    auto quant_store_16 = [&](int r_local, int blk_j, float y0, float y1, float y2, float y3) {
        float bmax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));
        uint8_t s_u8 = 0;
        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0 && bmax > 1e-6f) s_u8 = 1;
            float s_real = e4m3_to_f32(s_u8);
            if (s_real > 0.0f) inv_s = 1.0f / s_real;
        }
        float p0 = __shfl_xor_sync(0xffffffff, y0, 1);
        float p1 = __shfl_xor_sync(0xffffffff, y1, 1);
        float p2 = __shfl_xor_sync(0xffffffff, y2, 1);
        float p3 = __shfl_xor_sync(0xffffffff, y3, 1);
        uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y0 * inv_s, p0 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y1 * inv_s, p1 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y2 * inv_s, p2 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(y3 * inv_s, p3 * inv_s), __NV_E2M1, cudaRoundNearest);
        uint32_t b0_hi = __shfl_xor_sync(0xffffffff, b0, 2);
        uint32_t b1_hi = __shfl_xor_sync(0xffffffff, b1, 2);
        uint32_t b2_hi = __shfl_xor_sync(0xffffffff, b2, 2);
        uint32_t b3_hi = __shfl_xor_sync(0xffffffff, b3, 2);
        if (t == 0 && r_local < m_len && blk_j < inter_s) {
            uint32_t w0 = b0 | (b0_hi << 8) | (b1 << 16) | (b1_hi << 24);
            uint32_t w1 = b2 | (b2_hi << 8) | (b3 << 16) | (b3_hi << 24);
            int m_row = m_base + r_local;
            __stcs(reinterpret_cast<uint2*>(act_fp4 + (int64_t)m_row * inter_half + blk_j * 8), make_uint2(w0, w1));
            __stcs(&act_scale[(int64_t)m_row * inter_s + blk_j], s_u8);
        }
    };

    int blk_j = (n_base + n_off) >> 5;
    #pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        int r0 = m_off + mi * 16 + g;
        int r8 = r0 + 8;
        float y0[4], y8[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float g0 = acc[mi][s][0] * gscale;
            float u0 = acc[mi][s][1] * gscale;
            float sig0 = 1.0f / (1.0f + __expf(-g0));
            y0[s] = fast_tanhf(g0 * inv_gc) * gate_cap * sig0 * fast_tanhf(u0 * inv_uc) * up_cap;

            float g8 = acc[mi][s][2] * gscale;
            float u8 = acc[mi][s][3] * gscale;
            float sig8 = 1.0f / (1.0f + __expf(-g8));
            y8[s] = fast_tanhf(g8 * inv_gc) * gate_cap * sig8 * fast_tanhf(u8 * inv_uc) * up_cap;
        }
        quant_store_16(r0, blk_j, y0[0], y0[1], y0[2], y0[3]);
        quant_store_16(r8, blk_j, y8[0], y8[1], y8[2], y8[3]);
    }
}

template <int BM, int BN>
__global__ void __launch_bounds__(((BM == 64) ? 2 : 1) * (BN / 32) * 32, (BM == 64 && BN == 128) ? 1 : 2)
moe_nvfp4_w2_tc_k256_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int inter)
{
    constexpr int WM = (BM == 64) ? 2 : 1;
    constexpr int MI = (BM == 16) ? 1 : 2;
    constexpr int WN = BN / 32;
    constexpr int NWARPS = WM * WN;
    constexpr int NTHREADS = NWARPS * 32;

    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int n_base = blockIdx.x * BN;
    if (n_base >= D) return;

    __shared__ __align__(128) union {
        struct {
            uint8_t a[2][BM][128];
            uint8_t b[2][BN][128];
            uint32_t sfa[2][BM][4];
            uint32_t sfb[2][BN][4];
        } ab;
        __nv_bfloat16 c[BM][BN];
    } sm;
    __shared__ int32_t sm_tok[BM];
    __shared__ float sm_wt[BM];

    int tid = threadIdx.x;
    if (tid < BM) {
        if (tid < m_len) {
            sm_tok[tid] = sorted_tok[m_base + tid];
            sm_wt[tid] = sorted_wt[m_base + tid];
        } else {
            sm_tok[tid] = 0;
            sm_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid / WN;
    int wn = wid % WN;
    int m_off = wm * 32;
    int n_off = wn * 32;

    int K_bytes = inter >> 1;
    int K_s = inter >> 4;
    const uint8_t* w_exp = w2_u8 + (int64_t)e * D * K_bytes;
    const uint8_t* s_exp = w2_scale + (int64_t)e * D * K_s;
    float gscale = w2_amax[e] / w2_denom[0];
    int num_k = (inter + 255) >> 8;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BM * 8; idx += NTHREADS) {
            int r = idx >> 3;
            int c8 = idx & 7;
            int bcol = k_byte + (c8 << 4);
            int swz = (c8 ^ (r & 7)) << 4;
            if (r < m_len && bcol < K_bytes) {
                cp_async_cg_16(&sm.ab.a[st][r][swz], act_fp4 + (int64_t)(m_base + r) * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.a[st][r][swz]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * 8; idx += NTHREADS) {
            int r = idx >> 3;
            int c8 = idx & 7;
            int row = n_base + r;
            int bcol = k_byte + (c8 << 4);
            int swz = (c8 ^ (r & 7)) << 4;
            if (row < D && bcol < K_bytes) {
                cp_async_cg_16(&sm.ab.b[st][r][swz], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.b[st][r][swz]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 15) == 0) && (k_s + 16 <= K_s)) {
            for (int r = tid; r < BM; r += NTHREADS) {
                if (r < m_len) {
                    cp_async_ca_16(&sm.ab.sfa[st][r][0], act_scale + (int64_t)(m_base + r) * K_s + k_s);
                } else {
                    *reinterpret_cast<uint4*>(&sm.ab.sfa[st][r][0]) = make_uint4(0, 0, 0, 0);
                }
            }
            for (int r = tid; r < BN; r += NTHREADS) {
                int row = n_base + r;
                if (row < D) {
                    cp_async_ca_16(&sm.ab.sfb[st][r][0], s_exp + (int64_t)row * K_s + k_s);
                } else {
                    *reinterpret_cast<uint4*>(&sm.ab.sfb[st][r][0]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            for (int idx = tid; idx < BM * 4; idx += NTHREADS) {
                int r = idx >> 2;
                int ks_sub = idx & 3;
                int scol = k_s + (ks_sub << 2);
                if (r < m_len && scol < K_s) {
                    cp_async_ca_4(&sm.ab.sfa[st][r][ks_sub], act_scale + (int64_t)(m_base + r) * K_s + scol);
                } else {
                    sm.ab.sfa[st][r][ks_sub] = 0u;
                }
            }
            for (int idx = tid; idx < BN * 4; idx += NTHREADS) {
                int r = idx >> 2;
                int ks_sub = idx & 3;
                int row = n_base + r;
                int scol = k_s + (ks_sub << 2);
                if (row < D && scol < K_s) {
                    cp_async_ca_4(&sm.ab.sfb[st][r][ks_sub], s_exp + (int64_t)row * K_s + scol);
                } else {
                    sm.ab.sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        cp_async_commit();
    };

    float acc[MI][4][4];
    #pragma unroll
    for (int mi = 0; mi < MI; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 128, (kt + 1) * 16);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int mat = lane >> 3;
        int sub_r = lane & 7;
        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            uint32_t sfa = (BM == 16) ? ((t < 2) ? sm.ab.sfa[cur_st][t * 8 + g][k_step] : 0u)
                                      : sm.ab.sfa[cur_st][m_off + t * 8 + g][k_step];
            uint32_t a_reg[MI][4];
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int c8 = k_step * 2 + ((mat >= 2) ? 1 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm.ab.a[cur_st][ar][(c8 ^ (ar & 7)) << 4]);
            }

            uint32_t sfb = sm.ab.sfb[cur_st][n_off + t * 8 + g][k_step];
            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            int br01 = n_off + (mat >> 1) * 8 + sub_r;
            int bc8 = k_step * 2 + (mat & 1);
            int bswz = (bc8 ^ (br01 & 7)) << 4;
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.ab.b[cur_st][br01][bswz]);
            ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm.ab.b[cur_st][br01 + 16][bswz]);

            mma_nvfp4_m16n8k64<0, 0>(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 1>(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 2>(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
            mma_nvfp4_m16n8k64<0, 3>(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);
            if constexpr (MI == 2) {
                mma_nvfp4_m16n8k64<1, 0>(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        int r0 = m_off + mi * 16 + g;
        int r8 = r0 + 8;
        float sc0 = gscale * sm_wt[r0];
        float sc8 = gscale * sm_wt[r8];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c = n_off + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r0][c]) = __floats2bfloat162_rn(acc[mi][ni][0] * sc0, acc[mi][ni][1] * sc0);
            *reinterpret_cast<__nv_bfloat162*>(&sm.c[r8][c]) = __floats2bfloat162_rn(acc[mi][ni][2] * sc8, acc[mi][ni][3] * sc8);
        }
    }
    __syncthreads();

    constexpr int CHUNKS_N = BN / 8;
    constexpr int R_STEP = NTHREADS / CHUNKS_N;
    int hw = tid / CHUNKS_N;
    int hl = tid & (CHUNKS_N - 1);
    int out_col = n_base + hl * 8;
    if (out_col + 7 < D) {
        for (int r = hw; r < m_len; r += R_STEP) {
            int tok = sm_tok[r];
            uint4 v = *reinterpret_cast<const uint4*>(&sm.c[r][hl * 8]);
            red_global_add_v4_bf16x2(out_bf16 + (int64_t)tok * D + out_col, v);
        }
    }
}

void launch_moe_fused_tc_nvfp4(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_u8, const uint8_t* w13_scale, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale, const float* w2_amax, const float* w2_denom,
    int32_t* offsets, int32_t* sorted_tok, float* sorted_wt, int32_t* tiles, int32_t* tile_cnt,
    uint8_t* x_fp4, uint8_t* x_scale, uint8_t* act_fp4, uint8_t* act_scale,
    float* out_fp32, __nv_bfloat16* out_bf16,
    int T, int D, int inter, int E, int K, float gate_cap, float up_cap, cudaStream_t stream,
    bool accum_out)
{
    (void)out_fp32;
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(moe_nvfp4_w13_swiglu_quant_tc_kernel<128>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_tc_kernel<128>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w13_swiglu_quant_tc_kernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_tc_kernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w13_bn256_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_bn256_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w13_swiglu_quant_tc_small_kernel<16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_tc_small_kernel<16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w13_swiglu_quant_tc_small_kernel<32>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_tc_small_kernel<32>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<16, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_tc_k256_kernel<16, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<16, 128>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_tc_k256_kernel<16, 128>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<32, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_tc_k256_kernel<32, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<32, 128>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_tc_k256_kernel<32, 128>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<64, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_nvfp4_w2_tc_k256_kernel<64, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        carveout_set = true;
    }
    static const bool use_bm128 = (getenv("WARPGRID_MOE_BM128") != nullptr);
    static const bool use_k256 = (getenv("WARPGRID_MOE_K256") == nullptr) || (atoi(getenv("WARPGRID_MOE_K256")) != 0);
    static const int env_bn = (getenv("WARPGRID_MOE_BN") != nullptr) ? atoi(getenv("WARPGRID_MOE_BN")) : 64;
    int K_s = D >> 4;
    if (!accum_out) {
        cudaMemsetAsync(out_bf16, 0, (size_t)T * D * sizeof(__nv_bfloat16), stream);
    }
    int q_threads = (K_s <= 512) ? ((K_s + 31) & ~31) : 128;
    quantize_bf16_to_nvfp4_rowwise_kernel<<<dim3((K_s + q_threads - 1) / q_threads, T), q_threads, 0, stream>>>(
        x, x_fp4, x_scale, T, D);
    static const int bm16_max_t = (getenv("WARPGRID_MOE_BM16_MAX_T") != nullptr) ? atoi(getenv("WARPGRID_MOE_BM16_MAX_T")) : 128;
    static const int bm32_max_t = (getenv("WARPGRID_MOE_BM32_MAX_T") != nullptr) ? atoi(getenv("WARPGRID_MOE_BM32_MAX_T")) : 256;
    if (T <= 16 || (T <= bm16_max_t && T * K <= E * 16)) {
        int max_tiles = (T * K + 15) / 16 + E;
        launch_moe_group_and_tiles<16>(
            topk_ids, topk_weights, offsets, sorted_tok, sorted_wt, tiles, tile_cnt, out_fp32, T, E, K, stream);
        if (use_k256 && env_bn == 64) {
            moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<16, 64><<<dim3(max_tiles, (2 * inter + 63) / 64), 64, 0, stream>>>(
                x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
            moe_nvfp4_w2_tc_k256_kernel<16, 64><<<dim3((D + 63) / 64, max_tiles), 64, 0, stream>>>(
                act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
        } else if (use_k256) {
            moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<16, 128><<<dim3(max_tiles, (2 * inter + 127) / 128), 128, 0, stream>>>(
                x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
            moe_nvfp4_w2_tc_k256_kernel<16, 128><<<dim3((D + 127) / 128, max_tiles), 128, 0, stream>>>(
                act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
        } else {
            moe_nvfp4_w13_swiglu_quant_tc_small_kernel<16><<<dim3(max_tiles, (2 * inter + 127) / 128), 128, 0, stream>>>(
                x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
            moe_nvfp4_w2_tc_small_kernel<16><<<dim3((D + 127) / 128, max_tiles), 128, 0, stream>>>(
                act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
        }
    } else if (T <= bm32_max_t && T * K <= E * 32) {
        int max_tiles = (T * K + 31) / 32 + E;
        launch_moe_group_and_tiles<32>(
            topk_ids, topk_weights, offsets, sorted_tok, sorted_wt, tiles, tile_cnt, out_fp32, T, E, K, stream);
        if (use_k256 && env_bn == 64) {
            moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<32, 64><<<dim3(max_tiles, (2 * inter + 63) / 64), 64, 0, stream>>>(
                x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
            moe_nvfp4_w2_tc_k256_kernel<32, 64><<<dim3((D + 63) / 64, max_tiles), 64, 0, stream>>>(
                act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
        } else if (use_k256) {
            moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<32, 128><<<dim3(max_tiles, (2 * inter + 127) / 128), 128, 0, stream>>>(
                x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
            moe_nvfp4_w2_tc_k256_kernel<32, 128><<<dim3((D + 127) / 128, max_tiles), 128, 0, stream>>>(
                act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
        } else {
            moe_nvfp4_w13_swiglu_quant_tc_small_kernel<32><<<dim3(max_tiles, (2 * inter + 127) / 128), 128, 0, stream>>>(
                x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
            moe_nvfp4_w2_tc_small_kernel<32><<<dim3((D + 127) / 128, max_tiles), 128, 0, stream>>>(
                act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
        }
    } else if (!use_bm128 && T * K >= E * 64) {
        int max_tiles = (T * K + 63) / 64 + E;
        launch_moe_group_and_tiles<64>(
            topk_ids, topk_weights, offsets, sorted_tok, sorted_wt, tiles, tile_cnt, out_fp32, T, E, K, stream);
        moe_nvfp4_w13_bn256_tc_kernel<<<dim3(max_tiles, (2 * inter + 255) / 256), 256, 0, stream>>>(
            x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
            w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
        moe_nvfp4_w2_bn256_tc_kernel<<<dim3((D + 255) / 256, max_tiles), 256, 0, stream>>>(
            act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
            w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
    } else if (T * K >= E * 96) {
        int max_tiles = (T * K + 127) / 128 + E;
        launch_moe_group_and_tiles<128>(
            topk_ids, topk_weights, offsets, sorted_tok, sorted_wt, tiles, tile_cnt, out_fp32, T, E, K, stream);
        moe_nvfp4_w13_swiglu_quant_tc_kernel<128><<<dim3(max_tiles, (2 * inter + 127) / 128), 256, 0, stream>>>(
            x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
            w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
        moe_nvfp4_w2_tc_kernel<128><<<dim3((D + 127) / 128, max_tiles), 256, 0, stream>>>(
            act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
            w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
    } else {
        int max_tiles = (T * K + 63) / 64 + E;
        launch_moe_group_and_tiles<64>(
            topk_ids, topk_weights, offsets, sorted_tok, sorted_wt, tiles, tile_cnt, out_fp32, T, E, K, stream);
        if (use_k256 && env_bn == 64) {
            moe_nvfp4_w13_swiglu_quant_tc_k256_kernel<64, 64><<<dim3(max_tiles, (2 * inter + 63) / 64), 128, 0, stream>>>(
                x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
            moe_nvfp4_w2_tc_k256_kernel<64, 64><<<dim3((D + 63) / 64, max_tiles), 128, 0, stream>>>(
                act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
        } else {
            moe_nvfp4_w13_swiglu_quant_tc_kernel<64><<<dim3(max_tiles, (2 * inter + 127) / 128), 256, 0, stream>>>(
                x_fp4, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w13_u8, w13_scale, w13_amax, w13_denom, act_fp4, act_scale, D, inter, gate_cap, up_cap);
            moe_nvfp4_w2_tc_kernel<64><<<dim3((D + 127) / 128, max_tiles), 256, 0, stream>>>(
                act_fp4, act_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w2_u8, w2_scale, w2_amax, w2_denom, out_bf16, D, inter);
        }
    }
}

void launch_moe_fused_tc_mxfp8(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale,
    int32_t* offsets, int32_t* sorted_tok, float* sorted_wt, int32_t* tiles, int32_t* tile_cnt,
    uint8_t* x_fp8, uint8_t* x_scale, uint8_t* act_fp8, uint8_t* act_scale,
    float* out_fp32, __nv_bfloat16* out_bf16,
    int T, int D, int inter, int E, int K, float gate_cap, float up_cap, cudaStream_t stream,
    bool accum_out)
{
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(moe_mxfp8_w13_swiglu_quant_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp8_w2_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        carveout_set = true;
    }
    int total_threads = (D >> 5) * 4;
    int q_threads = (total_threads <= 512) ? ((total_threads + 31) & ~31) : 256;
    int max_tiles = (T * K + 63) / 64 + E;
    if (!accum_out) {
        cudaMemsetAsync(out_bf16, 0, (size_t)T * D * sizeof(__nv_bfloat16), stream);
    }
    quantize_bf16_to_mxfp8_rowwise_kernel<<<dim3((total_threads + q_threads - 1) / q_threads, T), q_threads, 0, stream>>>(
        x, x_fp8, x_scale, T, D);
    launch_moe_group_and_tiles<64>(
        topk_ids, topk_weights, offsets, sorted_tok, sorted_wt, tiles, tile_cnt, out_fp32, T, E, K, stream);
    moe_mxfp8_w13_swiglu_quant_tc_kernel<<<dim3(max_tiles, (2 * inter + 255) / 256), 256, 0, stream>>>(
        x_fp8, x_scale, offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
        w13_e4m3, w13_scale, act_fp8, act_scale, D, inter, gate_cap, up_cap);
    moe_mxfp8_w2_tc_kernel<<<dim3((D + 255) / 256, max_tiles), 256, 0, stream>>>(
        act_fp8, act_scale, offsets, sorted_tok, tiles, tile_cnt,
        w2_e4m3, w2_scale, out_bf16, D, inter);
}

// ============================================================================
// 10. High-Bandwidth Vectorized BF16 GEMV (M=1 decode)
// ============================================================================

__global__ void bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_fp32,
    int N, int K)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const __nv_bfloat16* wr = W + (int64_t)row * K;
    float acc = 0.0f;

    int k8 = K >> 3; // 8 bf16 per uint4 (128-bit load)
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    for (int i = lane; i < k8; i += 32) {
        uint4 wv = w4[i];
        uint4 xv = x4[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    // Tail if K % 8 != 0
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(wr[k]), __bfloat162float(x[k]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (y_bf16) y_bf16[row] = __float2bfloat16(acc);
        if (y_fp32) y_fp32[row] = acc;
    }
}

__global__ void bf16_gemv_1row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_fp32,
    int N, int K)
{
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int k8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    float acc = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        uint4 wv = w4[i];
        uint4 xv = x4[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) {
            if (y_bf16) y_bf16[row] = __float2bfloat16(v);
            if (y_fp32) y_fp32[row] = v;
        }
    }
}

void launch_bf16_gemv(
    const __nv_bfloat16* x, const __nv_bfloat16* W,
    __nv_bfloat16* y_bf16, float* y_fp32,
    int N, int K, cudaStream_t stream)
{
    if (N <= 256 && K >= 1024 && (K & 7) == 0) {
        bf16_gemv_1row_kernel<<<N, 256, 0, stream>>>(x, W, y_bf16, y_fp32, N, K);
    } else {
        bf16_gemv_kernel<<<(N + 3) / 4, 128, 0, stream>>>(x, W, y_bf16, y_fp32, N, K);
    }
}

// High-bandwidth vectorized BF16 Small-GEMM for M = 2..8: reads W[row] ONCE, multiplies M rows!
template <int M_CONST>
__global__ void bf16_small_gemm_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    __nv_bfloat16* __restrict__ Y_bf16,  // [M, N] or nullptr
    float* __restrict__ Y_fp32,          // [M, N] or nullptr
    int N, int K)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    int k8 = K >> 3;
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
        uint4 wv = w4[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
            uint4 xv = xm[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(xp[0]);
            float2 xf1 = __bfloat1622float2(xp[1]);
            float2 xf2 = __bfloat1622float2(xp[2]);
            float2 xf3 = __bfloat1622float2(xp[3]);
            acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[m]));
            acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[m]));
            acc[m] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[m]));
            acc[m] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (Y_bf16) Y_bf16[(int64_t)m * N + row] = __float2bfloat16(v);
            if (Y_fp32) Y_fp32[(int64_t)m * N + row] = v;
        }
    }
}

void launch_bf16_small_gemm(
    const __nv_bfloat16* X, const __nv_bfloat16* W,
    __nv_bfloat16* Y_bf16, float* Y_fp32,
    int M, int N, int K, cudaStream_t stream)
{
    int grid = (N + 3) / 4;
    switch (M) {
        case 2: bf16_small_gemm_kernel<2><<<grid, 128, 0, stream>>>(X, W, Y_bf16, Y_fp32, N, K); break;
        case 3: bf16_small_gemm_kernel<3><<<grid, 128, 0, stream>>>(X, W, Y_bf16, Y_fp32, N, K); break;
        case 4: bf16_small_gemm_kernel<4><<<grid, 128, 0, stream>>>(X, W, Y_bf16, Y_fp32, N, K); break;
        case 5: bf16_small_gemm_kernel<5><<<grid, 128, 0, stream>>>(X, W, Y_bf16, Y_fp32, N, K); break;
        case 6: bf16_small_gemm_kernel<6><<<grid, 128, 0, stream>>>(X, W, Y_bf16, Y_fp32, N, K); break;
        case 7: bf16_small_gemm_kernel<7><<<grid, 128, 0, stream>>>(X, W, Y_bf16, Y_fp32, N, K); break;
        case 8: bf16_small_gemm_kernel<8><<<grid, 128, 0, stream>>>(X, W, Y_bf16, Y_fp32, N, K); break;
        default: break;
    }
}

// ============================================================================
// 10b. Per-Row FP8 E4M3 Weight Quantization + W8A16 Small-GEMM (M = 1..8)
// Cuts dense + LM-head HBM reads in HALF (2x memory bandwidth on GB10!)
// ============================================================================

__global__ void quantize_bf16_to_fp8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_fp8,
    float* __restrict__ W_scale,
    int N, int K)
{
    int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* src = W_bf16 + (int64_t)row * K;
    uint8_t* dst = W_fp8 + (int64_t)row * K;

    float amax = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(src[k])));
    }
    // Block reduce max
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, off));
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        amax = (lane < nw) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, off));
        if (lane == 0) sm[0] = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    }
    __syncthreads();
    float sc = sm[0];
    float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) W_scale[row] = sc;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        dst[k] = (uint8_t)__nv_cvt_float_to_fp8(__bfloat162float(src[k]) * inv_sc, __NV_SATFINITE, __NV_E4M3);
    }
}

void launch_quantize_bf16_to_fp8_rowwise(
    const __nv_bfloat16* W_bf16, uint8_t* W_fp8, float* W_scale,
    int N, int K, cudaStream_t stream)
{
    quantize_bf16_to_fp8_rowwise_kernel<<<N, 256, 0, stream>>>(W_bf16, W_fp8, W_scale, N, K);
}

template <int M_CONST>
__global__ void fp8_small_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int N, int K)
{
    int sub_id = threadIdx.x >> 4;
    int sub_lane = threadIdx.x & 15;
    int row = blockIdx.x * 8 + sub_id;
    if (row >= N) return;

    const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    int k16 = K >> 4;
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int i = sub_lane; i < k16; i += 16) {
        uint4 wv = __ldcs(&w16[i]);
        const __nv_fp8x2_storage_t* wp = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wv);
        float2 wf[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(wp[p], __NV_E4M3);
            wf[p] = __half22float2(*reinterpret_cast<const __half2*>(&hr));
        }
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
            uint4 x0 = __ldg(&xm[i * 2 + 0]);
            uint4 x1 = __ldg(&xm[i * 2 + 1]);
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xp0[p]);
                acc[m] = fmaf(wf[p].x, xf.x, fmaf(wf[p].y, xf.y, acc[m]));
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xp1[p]);
                acc[m] = fmaf(wf[4 + p].x, xf.x, fmaf(wf[4 + p].y, xf.y, acc[m]));
            }
        }
    }
    float sc = W_scale[row];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = subwarp_reduce_sum<16>(acc[m]) * sc;
        if (sub_lane == 0) {
            if (Y_bf16) Y_bf16[(int64_t)m * N + row] = __float2bfloat16(v);
            if (Y_fp32) Y_fp32[(int64_t)m * N + row] = v;
        }
    }
}

__global__ void fp8_gemv_1row_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int N, int K,
    const __nv_bfloat16* __restrict__ sconv_w,
    __nv_bfloat16* __restrict__ sconv_state)
{
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int k16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint4* xm = reinterpret_cast<const uint4*>(X);
    float acc = 0.0f;
    for (int i = tid; i < k16; i += 128) {
        uint4 wv = w16[i];
        uint4 x0 = xm[i * 2 + 0];
        uint4 x1 = xm[i * 2 + 1];
        const __nv_fp8x2_storage_t* wp = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wv);
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(wp[p], __NV_E4M3);
            float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            float2 xf = __bfloat1622float2(xp0[p]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(wp[4 + p], __NV_E4M3);
            float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            float2 xf = __bfloat1622float2(xp1[p]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? sm[lane] : 0.0f;
        v += __shfl_down_sync(0xffffffff, v, 2);
        v += __shfl_down_sync(0xffffffff, v, 1);
        if (lane == 0) {
            v *= W_scale[row];
            if (sconv_w) {
                float xt = __bfloat162float(__float2bfloat16(v));
                float w0 = __bfloat162float(sconv_w[row * 4 + 0]);
                float w1 = __bfloat162float(sconv_w[row * 4 + 1]);
                float w2 = __bfloat162float(sconv_w[row * 4 + 2]);
                float w3 = __bfloat162float(sconv_w[row * 4 + 3]);
                float s0 = __bfloat162float(sconv_state[0 * N + row]);
                float s1 = __bfloat162float(sconv_state[1 * N + row]);
                float s2 = __bfloat162float(sconv_state[2 * N + row]);
                float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
                if (Y_bf16) Y_bf16[row] = __float2bfloat16(y);
                if (Y_fp32) Y_fp32[row] = y;
                sconv_state[0 * N + row] = __float2bfloat16(s1);
                sconv_state[1 * N + row] = __float2bfloat16(s2);
                sconv_state[2 * N + row] = __float2bfloat16(xt);
            } else {
                if (Y_bf16) Y_bf16[row] = __float2bfloat16(v);
                if (Y_fp32) Y_fp32[row] = v;
            }
        }
    }
}

__global__ void fp8_gemv_4row_w32_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int N, int K,
    const __nv_bfloat16* __restrict__ sconv_w,
    __nv_bfloat16* __restrict__ sconv_state)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;
    int k16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint4* xm = reinterpret_cast<const uint4*>(X);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
        uint4 wv = __ldg(&w16[i]);
        uint4 x0 = __ldg(&xm[i * 2 + 0]);
        uint4 x1 = __ldg(&xm[i * 2 + 1]);
        const __nv_fp8x2_storage_t* wp = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wv);
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(wp[0], __NV_E4M3);
        __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(wp[1], __NV_E4M3);
        __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(wp[2], __NV_E4M3);
        __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2(wp[3], __NV_E4M3);
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        float2 f0 = __bfloat1622float2(xp0[0]);
        float2 f1 = __bfloat1622float2(xp0[1]);
        float2 f2 = __bfloat1622float2(xp0[2]);
        float2 f3 = __bfloat1622float2(xp0[3]);
        acc0 = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, acc0));
        acc1 = fmaf(w1.x, f1.x, fmaf(w1.y, f1.y, acc1));
        acc2 = fmaf(w2.x, f2.x, fmaf(w2.y, f2.y, acc2));
        acc3 = fmaf(w3.x, f3.x, fmaf(w3.y, f3.y, acc3));

        __half2_raw h4 = __nv_cvt_fp8x2_to_halfraw2(wp[4], __NV_E4M3);
        __half2_raw h5 = __nv_cvt_fp8x2_to_halfraw2(wp[5], __NV_E4M3);
        __half2_raw h6 = __nv_cvt_fp8x2_to_halfraw2(wp[6], __NV_E4M3);
        __half2_raw h7 = __nv_cvt_fp8x2_to_halfraw2(wp[7], __NV_E4M3);
        float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&h4));
        float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&h5));
        float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&h6));
        float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&h7));
        float2 f4 = __bfloat1622float2(xp1[0]);
        float2 f5 = __bfloat1622float2(xp1[1]);
        float2 f6 = __bfloat1622float2(xp1[2]);
        float2 f7 = __bfloat1622float2(xp1[3]);
        acc0 = fmaf(w4.x, f4.x, fmaf(w4.y, f4.y, acc0));
        acc1 = fmaf(w5.x, f5.x, fmaf(w5.y, f5.y, acc1));
        acc2 = fmaf(w6.x, f6.x, fmaf(w6.y, f6.y, acc2));
        acc3 = fmaf(w7.x, f7.x, fmaf(w7.y, f7.y, acc3));
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) {
        float v = acc * W_scale[row];
        if (sconv_w) {
            float xt = __bfloat162float(__float2bfloat16(v));
            float w0 = __bfloat162float(sconv_w[row * 4 + 0]);
            float w1 = __bfloat162float(sconv_w[row * 4 + 1]);
            float w2 = __bfloat162float(sconv_w[row * 4 + 2]);
            float w3 = __bfloat162float(sconv_w[row * 4 + 3]);
            float s0 = __bfloat162float(sconv_state[0 * N + row]);
            float s1 = __bfloat162float(sconv_state[1 * N + row]);
            float s2 = __bfloat162float(sconv_state[2 * N + row]);
            float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
            if (Y_bf16) Y_bf16[row] = __float2bfloat16(y);
            if (Y_fp32) Y_fp32[row] = y;
            sconv_state[0 * N + row] = __float2bfloat16(s1);
            sconv_state[1 * N + row] = __float2bfloat16(s2);
            sconv_state[2 * N + row] = __float2bfloat16(xt);
        } else {
            if (Y_bf16) Y_bf16[row] = __float2bfloat16(v);
            if (Y_fp32) Y_fp32[row] = v;
        }
    }
}

template <int M_CONST>
__global__ void fp8_small_gemm_w32_l2_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int N, int K)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;
    int k16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 wv = __ldg(&w16[i]);
        const __nv_fp8x2_storage_t* wp = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wv);
        float2 wf[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(wp[p], __NV_E4M3);
            wf[p] = __half22float2(*reinterpret_cast<const __half2*>(&hr));
        }
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
            uint4 x0 = __ldg(&xm[i * 2 + 0]);
            uint4 x1 = __ldg(&xm[i * 2 + 1]);
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xp0[p]);
                acc[m] = fmaf(wf[p].x, xf.x, fmaf(wf[p].y, xf.y, acc[m]));
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xp1[p]);
                acc[m] = fmaf(wf[4 + p].x, xf.x, fmaf(wf[4 + p].y, xf.y, acc[m]));
            }
        }
    }
    float sc = W_scale[row];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            if (Y_bf16) Y_bf16[(int64_t)m * N + row] = __float2bfloat16(v);
            if (Y_fp32) Y_fp32[(int64_t)m * N + row] = v;
        }
    }
}

template <int ROWS_PER_BLK>
__global__ void fp8_gemv_nrow_w32_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int N, int K,
    const __nv_bfloat16* __restrict__ sconv_w,
    __nv_bfloat16* __restrict__ sconv_state)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLK + wid;
    if (row >= N) return;
    int k16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint4* xm = reinterpret_cast<const uint4*>(X);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
        uint4 wv = __ldg(&w16[i]);
        uint4 x0 = __ldg(&xm[i * 2 + 0]);
        uint4 x1 = __ldg(&xm[i * 2 + 1]);
        const __nv_fp8x2_storage_t* wp = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wv);
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(wp[0], __NV_E4M3);
        __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(wp[1], __NV_E4M3);
        __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(wp[2], __NV_E4M3);
        __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2(wp[3], __NV_E4M3);
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        float2 f0 = __bfloat1622float2(xp0[0]);
        float2 f1 = __bfloat1622float2(xp0[1]);
        float2 f2 = __bfloat1622float2(xp0[2]);
        float2 f3 = __bfloat1622float2(xp0[3]);
        acc0 = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, acc0));
        acc1 = fmaf(w1.x, f1.x, fmaf(w1.y, f1.y, acc1));
        acc2 = fmaf(w2.x, f2.x, fmaf(w2.y, f2.y, acc2));
        acc3 = fmaf(w3.x, f3.x, fmaf(w3.y, f3.y, acc3));

        __half2_raw h4 = __nv_cvt_fp8x2_to_halfraw2(wp[4], __NV_E4M3);
        __half2_raw h5 = __nv_cvt_fp8x2_to_halfraw2(wp[5], __NV_E4M3);
        __half2_raw h6 = __nv_cvt_fp8x2_to_halfraw2(wp[6], __NV_E4M3);
        __half2_raw h7 = __nv_cvt_fp8x2_to_halfraw2(wp[7], __NV_E4M3);
        float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&h4));
        float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&h5));
        float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&h6));
        float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&h7));
        float2 f4 = __bfloat1622float2(xp1[0]);
        float2 f5 = __bfloat1622float2(xp1[1]);
        float2 f6 = __bfloat1622float2(xp1[2]);
        float2 f7 = __bfloat1622float2(xp1[3]);
        acc0 = fmaf(w4.x, f4.x, fmaf(w4.y, f4.y, acc0));
        acc1 = fmaf(w5.x, f5.x, fmaf(w5.y, f5.y, acc1));
        acc2 = fmaf(w6.x, f6.x, fmaf(w6.y, f6.y, acc2));
        acc3 = fmaf(w7.x, f7.x, fmaf(w7.y, f7.y, acc3));
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) {
        float v = acc * W_scale[row];
        if (sconv_w) {
            float xt = __bfloat162float(__float2bfloat16(v));
            float w0 = __bfloat162float(sconv_w[row * 4 + 0]);
            float w1 = __bfloat162float(sconv_w[row * 4 + 1]);
            float w2 = __bfloat162float(sconv_w[row * 4 + 2]);
            float w3 = __bfloat162float(sconv_w[row * 4 + 3]);
            float s0 = __bfloat162float(sconv_state[0 * N + row]);
            float s1 = __bfloat162float(sconv_state[1 * N + row]);
            float s2 = __bfloat162float(sconv_state[2 * N + row]);
            float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
            if (Y_bf16) Y_bf16[row] = __float2bfloat16(y);
            if (Y_fp32) Y_fp32[row] = y;
            sconv_state[0 * N + row] = __float2bfloat16(s1);
            sconv_state[1 * N + row] = __float2bfloat16(s2);
            sconv_state[2 * N + row] = __float2bfloat16(xt);
        } else {
            if (Y_bf16) Y_bf16[row] = __float2bfloat16(v);
            if (Y_fp32) Y_fp32[row] = v;
        }
    }
}

void launch_fp8_small_gemm(
    const __nv_bfloat16* X, const uint8_t* W_fp8, const float* W_scale,
    __nv_bfloat16* Y_bf16, float* Y_fp32,
    int M, int N, int K, cudaStream_t stream,
    const __nv_bfloat16* sconv_w, __nv_bfloat16* sconv_state)
{
    if (M == 1 && N <= 8192 && (K & 15) == 0) {
        static int cached_sms_fp8 = 0;
        if (cached_sms_fp8 == 0) {
            int sm = 48;
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
            cached_sms_fp8 = max(1, sm);
        }
        if (cached_sms_fp8 >= 128 && N <= 2560) {
            fp8_gemv_nrow_w32_kernel<2><<<(N + 1) / 2, 64, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K, sconv_w, sconv_state);
            return;
        }
        fp8_gemv_4row_w32_kernel<<<(N + 3) / 4, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K, sconv_w, sconv_state);
        return;
    }
    if (M == 8 && N <= 8192 && (K & 15) == 0) {
        fp8_small_gemm_w32_l2_kernel<8><<<(N + 3) / 4, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K);
        return;
    }
    int grid = (N + 7) / 8;
    switch (M) {
        case 1: fp8_small_gemm_kernel<1><<<grid, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K); break;
        case 2: fp8_small_gemm_kernel<2><<<grid, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K); break;
        case 3: fp8_small_gemm_kernel<3><<<grid, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K); break;
        case 4: fp8_small_gemm_kernel<4><<<grid, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K); break;
        case 5: fp8_small_gemm_kernel<5><<<grid, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K); break;
        case 6: fp8_small_gemm_kernel<6><<<grid, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K); break;
        case 7: fp8_small_gemm_kernel<7><<<grid, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K); break;
        case 8: fp8_small_gemm_kernel<8><<<grid, 128, 0, stream>>>(X, W_fp8, W_scale, Y_bf16, Y_fp32, N, K); break;
        default: break;
    }
}

__global__ void fp8_qkv_gemv_t1_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const uint8_t* __restrict__ w_qrgs_fp8,
    const float* __restrict__ w_qrgs_sc,
    const uint8_t* __restrict__ w_kv_fp8,
    const float* __restrict__ w_kv_sc,
    __nv_bfloat16* __restrict__ y_qrgs,
    __nv_bfloat16* __restrict__ y_k,
    __nv_bfloat16* __restrict__ y_v,
    int qrgs_dim, int kv_dim, int K)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 4 + wid;
    int n_tot = qrgs_dim + 2 * kv_dim;
    if (g_row >= n_tot) return;

    const __nv_bfloat16* X;
    const uint8_t* W_row;
    float sc;
    __nv_bfloat16* Y_dst;
    if (g_row < qrgs_dim) {
        X = q_in;
        W_row = w_qrgs_fp8 + (int64_t)g_row * K;
        sc = w_qrgs_sc[g_row];
        Y_dst = y_qrgs + g_row;
    } else if (g_row < qrgs_dim + kv_dim) {
        int r = g_row - qrgs_dim;
        X = k_in;
        W_row = w_kv_fp8 + (int64_t)r * K;
        sc = w_kv_sc[r];
        Y_dst = y_k + r;
    } else {
        int r = g_row - qrgs_dim - kv_dim;
        X = v_in;
        W_row = w_kv_fp8 + (int64_t)(kv_dim + r) * K;
        sc = w_kv_sc[kv_dim + r];
        Y_dst = y_v + r;
    }

    int k16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_row);
    const uint4* xm = reinterpret_cast<const uint4*>(X);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
        uint4 wv = __ldg(&w16[i]);
        uint4 x0 = __ldg(&xm[i * 2 + 0]);
        uint4 x1 = __ldg(&xm[i * 2 + 1]);
        const __nv_fp8x2_storage_t* wp = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wv);
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(wp[0], __NV_E4M3);
        __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(wp[1], __NV_E4M3);
        __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(wp[2], __NV_E4M3);
        __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2(wp[3], __NV_E4M3);
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        float2 f0 = __bfloat1622float2(xp0[0]);
        float2 f1 = __bfloat1622float2(xp0[1]);
        float2 f2 = __bfloat1622float2(xp0[2]);
        float2 f3 = __bfloat1622float2(xp0[3]);
        acc0 = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, acc0));
        acc1 = fmaf(w1.x, f1.x, fmaf(w1.y, f1.y, acc1));
        acc2 = fmaf(w2.x, f2.x, fmaf(w2.y, f2.y, acc2));
        acc3 = fmaf(w3.x, f3.x, fmaf(w3.y, f3.y, acc3));

        __half2_raw h4 = __nv_cvt_fp8x2_to_halfraw2(wp[4], __NV_E4M3);
        __half2_raw h5 = __nv_cvt_fp8x2_to_halfraw2(wp[5], __NV_E4M3);
        __half2_raw h6 = __nv_cvt_fp8x2_to_halfraw2(wp[6], __NV_E4M3);
        __half2_raw h7 = __nv_cvt_fp8x2_to_halfraw2(wp[7], __NV_E4M3);
        float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&h4));
        float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&h5));
        float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&h6));
        float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&h7));
        float2 f4 = __bfloat1622float2(xp1[0]);
        float2 f5 = __bfloat1622float2(xp1[1]);
        float2 f6 = __bfloat1622float2(xp1[2]);
        float2 f7 = __bfloat1622float2(xp1[3]);
        acc0 = fmaf(w4.x, f4.x, fmaf(w4.y, f4.y, acc0));
        acc1 = fmaf(w5.x, f5.x, fmaf(w5.y, f5.y, acc1));
        acc2 = fmaf(w6.x, f6.x, fmaf(w6.y, f6.y, acc2));
        acc3 = fmaf(w7.x, f7.x, fmaf(w7.y, f7.y, acc3));
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) {
        *Y_dst = __float2bfloat16(acc * sc);
    }
}

void launch_fp8_qkv_gemv_t1(
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint8_t* w_qrgs_fp8, const float* w_qrgs_sc,
    const uint8_t* w_kv_fp8, const float* w_kv_sc,
    __nv_bfloat16* y_qrgs, __nv_bfloat16* y_k, __nv_bfloat16* y_v,
    int qrgs_dim, int kv_dim, int K, cudaStream_t stream)
{
    int n_tot = qrgs_dim + 2 * kv_dim;
    fp8_qkv_gemv_t1_kernel<<<(n_tot + 3) / 4, 128, 0, stream>>>(
        q_in, k_in, v_in, w_qrgs_fp8, w_qrgs_sc, w_kv_fp8, w_kv_sc,
        y_qrgs, y_k, y_v, qrgs_dim, kv_dim, K);
}

// ============================================================================
// 12. Multi-Slot Batched Decode Kernels (B concurrent sequences, 1 token each)
// ============================================================================

__global__ void sconv_static_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ out,
    int B, int C)
{
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;
    int slot = slot_ids[b];
    __nv_bfloat16* st = state_pool + (int64_t)slot * 3 * C;

    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    float s0 = __bfloat162float(st[0 * C + c]);
    float s1 = __bfloat162float(st[1 * C + c]);
    float s2 = __bfloat162float(st[2 * C + c]);
    float xt = __bfloat162float(x[(int64_t)b * C + c]);

    float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
    out[(int64_t)b * C + c] = __float2bfloat16(y);
    st[0 * C + c] = __float2bfloat16(s1);
    st[1 * C + c] = __float2bfloat16(s2);
    st[2 * C + c] = __float2bfloat16(xt);
}

void launch_sconv_static_batched(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* state_pool,
    const int32_t* d_slot_ids, __nv_bfloat16* out, int B, int C, cudaStream_t stream)
{
    sconv_static_batched_kernel<<<dim3((C + 255) / 256, B), 256, 0, stream>>>(
        x, weight, state_pool, d_slot_ids, out, B, C);
}

__global__ void sconv_static_kv_batched_kernel(
    const __nv_bfloat16* __restrict__ xk, const __nv_bfloat16* __restrict__ wk,
    __nv_bfloat16* __restrict__ sk_pool, __nv_bfloat16* __restrict__ ok,
    const __nv_bfloat16* __restrict__ xv, const __nv_bfloat16* __restrict__ wv,
    __nv_bfloat16* __restrict__ sv_pool, __nv_bfloat16* __restrict__ ov,
    const int32_t* __restrict__ slot_ids, int B, int C)
{
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;
    bool is_v = (blockIdx.z != 0);
    const __nv_bfloat16* x = is_v ? xv : xk;
    const __nv_bfloat16* weight = is_v ? wv : wk;
    __nv_bfloat16* state_pool = is_v ? sv_pool : sk_pool;
    __nv_bfloat16* out = is_v ? ov : ok;

    int slot = slot_ids[b];
    __nv_bfloat16* st = state_pool + (int64_t)slot * 3 * C;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    float s0 = __bfloat162float(st[0 * C + c]);
    float s1 = __bfloat162float(st[1 * C + c]);
    float s2 = __bfloat162float(st[2 * C + c]);
    float xt = __bfloat162float(x[(int64_t)b * C + c]);

    float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
    out[(int64_t)b * C + c] = __float2bfloat16(y);
    st[0 * C + c] = __float2bfloat16(s1);
    st[1 * C + c] = __float2bfloat16(s2);
    st[2 * C + c] = __float2bfloat16(xt);
}

void launch_sconv_static_kv_batched(
    const __nv_bfloat16* xk, const __nv_bfloat16* wk, __nv_bfloat16* sk_pool, __nv_bfloat16* ok,
    const __nv_bfloat16* xv, const __nv_bfloat16* wv, __nv_bfloat16* sv_pool, __nv_bfloat16* ov,
    const int32_t* d_slot_ids, int B, int C, cudaStream_t stream)
{
    sconv_static_kv_batched_kernel<<<dim3((C + 255) / 256, B, 2), 256, 0, stream>>>(
        xk, wk, sk_pool, ok, xv, wv, sv_pool, ov, d_slot_ids, B, C);
}

__global__ void sconv_static_ragged_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ offsets,
    __nv_bfloat16* __restrict__ out,
    int B, int C)
{
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;
    int slot = slot_ids[b];
    int t_start = offsets[b];
    int t_end = offsets[b + 1];
    __nv_bfloat16* st = state_pool + (int64_t)slot * 3 * C;

    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    float s0 = __bfloat162float(st[0 * C + c]);
    float s1 = __bfloat162float(st[1 * C + c]);
    float s2 = __bfloat162float(st[2 * C + c]);

    for (int t = t_start; t < t_end; ++t) {
        float xt = __bfloat162float(x[(int64_t)t * C + c]);
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
        out[(int64_t)t * C + c] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    st[0 * C + c] = __float2bfloat16(s0);
    st[1 * C + c] = __float2bfloat16(s1);
    st[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_static_ragged(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* state_pool,
    const int32_t* d_slot_ids, const int32_t* d_offsets, __nv_bfloat16* out,
    int B, int C, cudaStream_t stream)
{
    sconv_static_ragged_kernel<<<dim3((C + 255) / 256, B), 256, 0, stream>>>(
        x, weight, state_pool, d_slot_ids, d_offsets, out, B, C);
}

__global__ void sconv_dynamic_ragged_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dyn_w,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ offsets,
    __nv_bfloat16* __restrict__ out,
    int B, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;
    int slot = slot_ids[b];
    int t_start = offsets[b];
    int t_end = offsets[b + 1];
    int h = c / head_dim;
    __nv_bfloat16* st = state_pool + (int64_t)slot * 3 * C;

    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    float s0 = __bfloat162float(st[0 * C + c]);
    float s1 = __bfloat162float(st[1 * C + c]);
    float s2 = __bfloat162float(st[2 * C + c]);

    for (int t = t_start; t < t_end; ++t) {
        const __nv_bfloat16* dw = dyn_w + (int64_t)t * (num_kv_heads * 4) + h * 4;
        float xt = __bfloat162float(x[(int64_t)t * C + c]);
        float y = ((sw0 + __bfloat162float(dw[0])) * xt
                 + (sw1 + __bfloat162float(dw[1])) * s2
                 + (sw2 + __bfloat162float(dw[2])) * s1
                 + (sw3 + __bfloat162float(dw[3])) * s0 + xt) * (1.0f / 3.0f);
        out[(int64_t)t * C + c] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    st[0 * C + c] = __float2bfloat16(s0);
    st[1 * C + c] = __float2bfloat16(s1);
    st[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_dynamic_ragged(
    const __nv_bfloat16* x, const __nv_bfloat16* static_w, const __nv_bfloat16* dyn_w,
    __nv_bfloat16* state_pool, const int32_t* d_slot_ids, const int32_t* d_offsets,
    __nv_bfloat16* out, int B, int num_kv_heads, int head_dim, cudaStream_t stream)
{
    int C = num_kv_heads * head_dim;
    sconv_dynamic_ragged_kernel<<<dim3((C + 255) / 256, B), 256, 0, stream>>>(
        x, static_w, dyn_w, state_pool, d_slot_ids, d_offsets, out, B, num_kv_heads, head_dim);
}

__global__ void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ dst,
    int B, int D)
{
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= D) return;
    int src_row = indices[b];
    dst[(int64_t)b * D + d] = src[(int64_t)src_row * D + d];
}

void launch_gather_rows_bf16(
    const __nv_bfloat16* src, const int32_t* d_indices, __nv_bfloat16* dst,
    int B, int D, cudaStream_t stream)
{
    gather_rows_bf16_kernel<<<dim3((D + 255) / 256, B), 256, 0, stream>>>(src, d_indices, dst, B, D);
}

__global__ void sconv_dynamic_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dyn_w,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ out,
    int B, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;
    int slot = slot_ids[b];
    int h = c / head_dim;
    __nv_bfloat16* st = state_pool + (int64_t)slot * 3 * C;

    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const __nv_bfloat16* dw = dyn_w + (int64_t)b * (num_kv_heads * 4) + h * 4;

    float s0 = __bfloat162float(st[0 * C + c]);
    float s1 = __bfloat162float(st[1 * C + c]);
    float s2 = __bfloat162float(st[2 * C + c]);
    float xt = __bfloat162float(x[(int64_t)b * C + c]);

    float y = ((sw0 + __bfloat162float(dw[0])) * xt
             + (sw1 + __bfloat162float(dw[1])) * s2
             + (sw2 + __bfloat162float(dw[2])) * s1
             + (sw3 + __bfloat162float(dw[3])) * s0 + xt) * (1.0f / 3.0f);
    out[(int64_t)b * C + c] = __float2bfloat16(y);
    st[0 * C + c] = __float2bfloat16(s1);
    st[1 * C + c] = __float2bfloat16(s2);
    st[2 * C + c] = __float2bfloat16(xt);
}

void launch_sconv_dynamic_batched(
    const __nv_bfloat16* x, const __nv_bfloat16* static_w, const __nv_bfloat16* dyn_w,
    __nv_bfloat16* state_pool, const int32_t* d_slot_ids, __nv_bfloat16* out,
    int B, int num_kv_heads, int head_dim, cudaStream_t stream)
{
    int C = num_kv_heads * head_dim;
    sconv_dynamic_batched_kernel<<<dim3((C + 255) / 256, B), 256, 0, stream>>>(
        x, static_w, dyn_w, state_pool, d_slot_ids, out, B, num_kv_heads, head_dim);
}

__global__ void attn_prep_q_r_batched_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
    const int32_t* __restrict__ positions,
    int B, bool is_local, int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads || b >= B) return;
    int pos = positions[b];
    float tau = 1.0f;
    if (!is_local) {
        tau = 1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_n_floor));
    }
    __nv_bfloat16* q_ptr = Q + ((int64_t)b * n_heads + h) * head_dim;
    const __nv_bfloat16* qs_ptr = q_scale + h * head_dim;
    float qv[4], sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = threadIdx.x + i * 32;
        qv[i] = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        sum_sq += qv[i] * qv[i];
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float scale = fminf(1.0f, qk_clip / (sqrtf(__shfl_sync(0xffffffff, sum_sq, 0)) + 1e-6f)) * tau;
    #pragma unroll
    for (int i = 0; i < 4; ++i) q_ptr[threadIdx.x + i * 32] = __float2bfloat16(qv[i] * scale);

    __nv_bfloat16* r_ptr = R + ((int64_t)b * n_heads + h) * d_rel;
    const __nv_bfloat16* rs_ptr = r_scale + h * d_rel;
    float rv = (threadIdx.x < d_rel) ? __bfloat162float(r_ptr[threadIdx.x]) * __bfloat162float(rs_ptr[threadIdx.x]) : 0.0f;
    float r_sq = warp_reduce_sum(rv * rv);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(__shfl_sync(0xffffffff, r_sq, 0)) + 1e-6f)) * tau;
    if (threadIdx.x < d_rel) r_ptr[threadIdx.x] = __float2bfloat16(rv * r_sc);
}

__global__ void attn_prep_kv_batched_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16* __restrict__ k_cache_pool,
    __nv_bfloat16* __restrict__ v_cache_pool,
    uint8_t* __restrict__ k_cache_fp8_pool,
    uint8_t* __restrict__ v_cache_fp8_pool,
    float* __restrict__ k_scale_fp8_pool,
    float* __restrict__ v_scale_fp8_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int cache_cap, bool is_local, int n_kv_heads, int head_dim, float qk_clip, float eps,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_kv_heads || b >= B) return;
    int slot = slot_ids[b];
    int pos = positions[b];
    int kpos = is_local ? (pos % cache_cap) : pos;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot * max_blocks_per_seq) : nullptr;

    const __nv_bfloat16* kin = K_in + ((int64_t)b * n_kv_heads + h) * head_dim;
    const __nv_bfloat16* vin = V_in + ((int64_t)b * n_kv_heads + h) * head_dim;

    float kv[4], vv[4], k_sq = 0.0f, v_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = threadIdx.x + i * 32;
        kv[i] = __bfloat162float(kin[d]);
        vv[i] = __bfloat162float(vin[d]);
        k_sq += kv[i] * kv[i];
        v_sq += vv[i] * vv[i];
    }
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(__shfl_sync(0xffffffff, warp_reduce_sum(k_sq), 0)) + 1e-6f));
    float v_rstd = rsqrtf(__shfl_sync(0xffffffff, warp_reduce_sum(v_sq), 0) / (float)head_dim + eps);
    if (k_cache_fp8_pool) {
        float km = 0.0f, vm = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[i] *= k_sc; vv[i] *= v_rstd;
            km = fmaxf(km, fabsf(kv[i])); vm = fmaxf(vm, fabsf(vv[i]));
        }
        float ks = __shfl_sync(0xffffffff, warp_reduce_max(km), 0); ks = (ks > 0.0f) ? (ks / 448.0f) : 1.0f;
        float vs = __shfl_sync(0xffffffff, warp_reduce_max(vm), 0); vs = (vs > 0.0f) ? (vs / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = (bt ? paged_kv_pos(bt, pos) : ((int64_t)slot * cache_cap + kpos)) * n_kv_heads + h;
        if (threadIdx.x == 0) { k_scale_fp8_pool[sc_idx] = ks; v_scale_fp8_pool[sc_idx] = vs; }
        uint8_t* kdst = k_cache_fp8_pool + sc_idx * head_dim;
        uint8_t* vdst = v_cache_fp8_pool + sc_idx * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = threadIdx.x + i * 32;
            kdst[d] = (uint8_t)__nv_cvt_float_to_fp8(kv[i] * inv_ks, __NV_SATFINITE, __NV_E4M3);
            vdst[d] = (uint8_t)__nv_cvt_float_to_fp8(vv[i] * inv_vs, __NV_SATFINITE, __NV_E4M3);
        }
    } else {
        int64_t slot_stride = (int64_t)cache_cap * n_kv_heads * head_dim;
        __nv_bfloat16* kdst = k_cache_pool + slot * slot_stride + ((int64_t)kpos * n_kv_heads + h) * head_dim;
        __nv_bfloat16* vdst = v_cache_pool + slot * slot_stride + ((int64_t)kpos * n_kv_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = threadIdx.x + i * 32;
            kdst[d] = __float2bfloat16(kv[i] * k_sc);
            vdst[d] = __float2bfloat16(vv[i] * v_rstd);
        }
    }
}

void launch_attn_prep_batched(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, __nv_bfloat16* R,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    __nv_bfloat16* k_cache_pool, __nv_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int cache_cap, bool is_local, int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps, cudaStream_t stream,
    uint8_t* k_cache_fp8_pool, uint8_t* v_cache_fp8_pool, float* k_scale_fp8_pool, float* v_scale_fp8_pool,
    const int32_t* block_tables, int max_blocks_per_seq)
{
    attn_prep_q_r_batched_kernel<<<dim3(n_heads, B), 32, 0, stream>>>(
        Q, R, q_scale, r_scale, d_positions, B, is_local, n_heads, head_dim, d_rel,
        qk_clip, rel_clip, log_n_floor, log_alpha);
    attn_prep_kv_batched_kernel<<<dim3(n_kv_heads, B), 32, 0, stream>>>(
        K_in, V_in, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
        d_slot_ids, d_positions, B, cache_cap, is_local, n_kv_heads, head_dim, qk_clip, eps,
        block_tables, max_blocks_per_seq);
}

// Batched decode attention: 1 block (4 warps) per (h, b), parallelizing over K positions
__global__ void attn_decode_batched_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache_pool,
    const __nv_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads || b >= B) return;

    int slot = slot_ids[b];
    int q_pos = positions[b];
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot * max_blocks_per_seq) : nullptr;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    const __nv_bfloat16* q_ptr = Q + ((int64_t)b * n_heads + h) * head_dim;
    const __nv_bfloat16* r_ptr = rel_logits + ((int64_t)b * n_heads + h) * rel_extent;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q_ptr[lane + i * 32]);
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    int kv_stride = n_kv_heads * head_dim;
    int64_t slot_stride = (int64_t)cache_cap * kv_stride;
    const __nv_bfloat16* kc = k_cache_pool ? (k_cache_pool + slot * slot_stride) : nullptr;
    const __nv_bfloat16* vc = v_cache_pool ? (v_cache_pool + slot * slot_stride) : nullptr;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kp = k_start + wid; kp < k_end; kp += nwarps) {
        int kslot = is_local ? (kp % cache_cap) : kp;
        float dot = 0.0f;
        float vv0, vv1, vv2, vv3;
        if (k_cache_fp8_pool) {
            int64_t sc_idx = (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot * cache_cap + kslot)) * n_kv_heads + kv_h;
            float ks = k_scale_fp8_pool[sc_idx];
            float vs = v_scale_fp8_pool[sc_idx];
            const uint8_t* k_ptr = k_cache_fp8_pool + sc_idx * head_dim;
            const uint8_t* v_ptr = v_cache_fp8_pool + sc_idx * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], e4m3_to_f32(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d * ks;
            vv0 = e4m3_to_f32(v_ptr[lane + 0]) * vs;
            vv1 = e4m3_to_f32(v_ptr[lane + 32]) * vs;
            vv2 = e4m3_to_f32(v_ptr[lane + 64]) * vs;
            vv3 = e4m3_to_f32(v_ptr[lane + 96]) * vs;
        } else {
            const __nv_bfloat16* k_ptr = kc + (int64_t)kslot * kv_stride + kv_h * head_dim;
            const __nv_bfloat16* v_ptr = vc + (int64_t)kslot * kv_stride + kv_h * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d;
            vv0 = __bfloat162float(v_ptr[lane + 0]);
            vv1 = __bfloat162float(v_ptr[lane + 32]);
            vv2 = __bfloat162float(v_ptr[lane + 64]);
            vv3 = __bfloat162float(v_ptr[lane + 96]);
        }
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);

        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc[0] = acc[0] * alpha + p * vv0;
        acc[1] = acc[1] * alpha + p * vv1;
        acc[2] = acc[2] * alpha + p * vv2;
        acc[3] = acc[3] * alpha + p * vv3;
        m_val = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_acc[8][128];
    if (lane == 0) { sm_m[wid] = m_val; sm_l[wid] = l_val; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[wid][lane + i * 32] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float sink_logit = __bfloat162float(sinks[(int64_t)b * n_heads + h]);
        float gm = sink_logit;
        for (int w = 0; w < nwarps; ++w) if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
        float gl = expf(sink_logit - gm);
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                #pragma unroll
                for (int i = 0; i < 4; ++i) gacc[i] += sm_acc[w][lane + i * 32] * sc;
            }
        }
        float inv_l = 1.0f / gl;
        const __nv_bfloat16* g_ptr = gate + ((int64_t)b * n_heads + h) * head_dim;
        __nv_bfloat16* o_ptr = out + ((int64_t)b * n_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_ptr[d])));
            o_ptr[d] = __float2bfloat16(gacc[i] * inv_l * sig);
        }
    }
}


// GQA=3 Shared-KV Batched Decode Attention (8 warps = 256 threads per (kv_h, b), head_dim = 128)
// Cuts KV DRAM traffic by 3x for c=3..8 continuous batching!
__global__ void attn_decode_batched_gqa3_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache_pool,
    const __nv_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq,
    int k_start_override = 0,
    float* __restrict__ split_scratch = nullptr,
    int split_idx = 0,
    int total_splits = 0)
{
    int kv_h = blockIdx.x;
    int b = blockIdx.y;
    if (kv_h >= n_kv_heads || b >= B) return;

    int slot = slot_ids[b];
    int q_pos = positions[b];
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot * max_blocks_per_seq) : nullptr;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : k_start_override;
    int k_end = q_pos + 1;
    int out_split_idx = split_idx;
    int out_total_splits = total_splits;
    if (gridDim.z > 1) {
        int total_len = max(0, k_end - k_start);
        int nsplits = (int)gridDim.z;
        int s = (int)blockIdx.z;
        int chunk = (total_len + nsplits - 1) / nsplits;
        k_start = k_start + s * chunk;
        k_end = min(k_end, k_start + chunk);
        out_split_idx = s;
        out_total_splits = nsplits;
    }

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    int d0 = lane * 4;

    float qv[3][4];
    const __nv_bfloat16* r_ptr[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = kv_h * 3 + g;
        const __nv_bfloat16* q_ptr = Q + ((int64_t)b * n_heads + h) * 128;
        r_ptr[g] = rel_logits + ((int64_t)b * n_heads + h) * rel_extent;
        uint2 q_raw = *reinterpret_cast<const uint2*>(q_ptr + d0);
        __nv_bfloat162 q01 = *reinterpret_cast<const __nv_bfloat162*>(&q_raw.x);
        __nv_bfloat162 q23 = *reinterpret_cast<const __nv_bfloat162*>(&q_raw.y);
        float2 f01 = __bfloat1622float2(q01);
        float2 f23 = __bfloat1622float2(q23);
        qv[g][0] = f01.x; qv[g][1] = f01.y; qv[g][2] = f23.x; qv[g][3] = f23.y;
    }
    const float inv_sqrt_d = rsqrtf(128.0f);

    int kv_stride = n_kv_heads * 128;
    int64_t slot_stride = (int64_t)cache_cap * kv_stride;
    const __nv_bfloat16* kc = k_cache_pool ? (k_cache_pool + slot * slot_stride) : nullptr;
    const __nv_bfloat16* vc = v_cache_pool ? (v_cache_pool + slot * slot_stride) : nullptr;

    float m_val[3] = {-1e30f, -1e30f, -1e30f};
    float l_val[3] = {0.0f, 0.0f, 0.0f};
    float acc[3][4];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
    }

    for (int kp = k_start + wid; kp < k_end; kp += nwarps) {
        int kslot = is_local ? (kp % cache_cap) : kp;
        float kv0, kv1, kv2, kv3;
        float vv0, vv1, vv2, vv3;
        float k_mult = inv_sqrt_d;
        if (k_cache_fp8_pool) {
            int64_t sc_idx = (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot * cache_cap + kslot)) * n_kv_heads + kv_h;
            k_mult *= k_scale_fp8_pool[sc_idx];
            float vs = v_scale_fp8_pool[sc_idx];
            const uint8_t* k_ptr = k_cache_fp8_pool + sc_idx * 128;
            const uint8_t* v_ptr = v_cache_fp8_pool + sc_idx * 128;
            uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_ptr + d0);
            uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_ptr + d0);
            __half2 kh01 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(k4 & 0xFFFFu), __NV_E4M3));
            __half2 kh23 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(k4 >> 16), __NV_E4M3));
            float2 kf01 = __half22float2(kh01);
            float2 kf23 = __half22float2(kh23);
            kv0 = kf01.x; kv1 = kf01.y; kv2 = kf23.x; kv3 = kf23.y;
            __half2 vh01 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v4 & 0xFFFFu), __NV_E4M3));
            __half2 vh23 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v4 >> 16), __NV_E4M3));
            float2 vf01 = __half22float2(vh01);
            float2 vf23 = __half22float2(vh23);
            vv0 = vf01.x * vs; vv1 = vf01.y * vs; vv2 = vf23.x * vs; vv3 = vf23.y * vs;
        } else {
            const __nv_bfloat16* k_ptr = kc + (int64_t)kslot * kv_stride + kv_h * 128;
            const __nv_bfloat16* v_ptr = vc + (int64_t)kslot * kv_stride + kv_h * 128;
            uint2 k_raw = *reinterpret_cast<const uint2*>(k_ptr + d0);
            uint2 v_raw = *reinterpret_cast<const uint2*>(v_ptr + d0);
            float2 kf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.x));
            float2 kf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.y));
            kv0 = kf01.x; kv1 = kf01.y; kv2 = kf23.x; kv3 = kf23.y;
            float2 vf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
            float2 vf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
            vv0 = vf01.x; vv1 = vf01.y; vv2 = vf23.x; vv3 = vf23.y;
        }
        int dist = q_pos - kp;
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = fmaf(qv[g][0], kv0, fmaf(qv[g][1], kv1, fmaf(qv[g][2], kv2, qv[g][3] * kv3)));
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * k_mult;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[g][dist]);
            float m_new = fmaxf(m_val[g], dot);
            float alpha = __expf(m_val[g] - m_new);
            float p = __expf(dot - m_new);
            l_val[g] = l_val[g] * alpha + p;
            acc[g][0] = fmaf(acc[g][0], alpha, p * vv0);
            acc[g][1] = fmaf(acc[g][1], alpha, p * vv1);
            acc[g][2] = fmaf(acc[g][2], alpha, p * vv2);
            acc[g][3] = fmaf(acc[g][3], alpha, p * vv3);
            m_val[g] = m_new;
        }
    }

    __shared__ float sm_m[3][8], sm_l[3][8], sm_acc[3][8][128];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (lane == 0) { sm_m[g][wid] = m_val[g]; sm_l[g][wid] = l_val[g]; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) sm_acc[g][wid][d0 + i] = acc[g][i];
    }
    __syncthreads();

    if (wid < 3) {
        int g = wid;
        int h = kv_h * 3 + g;
        if (split_scratch != nullptr) {
            float gm = -1e30f;
            for (int w = 0; w < nwarps; ++w) if (sm_l[g][w] > 0.0f) gm = fmaxf(gm, sm_m[g][w]);
            float gl = 0.0f;
            float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int w = 0; w < nwarps; ++w) {
                if (sm_l[g][w] > 0.0f) {
                    float sc = expf(sm_m[g][w] - gm);
                    gl += sm_l[g][w] * sc;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) gacc[i] += sm_acc[g][w][d0 + i] * sc;
                }
            }
            float* dst = split_scratch + (((int64_t)b * n_heads + h) * out_total_splits + out_split_idx) * 130;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[d0 + i] = gacc[i];
            if (lane == 0) {
                dst[128] = (gl > 0.0f) ? gm : -1e30f;
                dst[129] = gl;
            }
        } else {
            float sink_logit = __bfloat162float(sinks[(int64_t)b * n_heads + h]);
            float gm = sink_logit;
            for (int w = 0; w < nwarps; ++w) if (sm_l[g][w] > 0.0f) gm = fmaxf(gm, sm_m[g][w]);
            float gl = expf(sink_logit - gm);
            float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int w = 0; w < nwarps; ++w) {
                if (sm_l[g][w] > 0.0f) {
                    float sc = expf(sm_m[g][w] - gm);
                    gl += sm_l[g][w] * sc;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) gacc[i] += sm_acc[g][w][d0 + i] * sc;
                }
            }
            float inv_l = 1.0f / gl;
            const __nv_bfloat16* g_ptr = gate + ((int64_t)b * n_heads + h) * 128;
            __nv_bfloat16* o_ptr = out + ((int64_t)b * n_heads + h) * 128;
            uint2 g_raw = *reinterpret_cast<const uint2*>(g_ptr + d0);
            float2 gf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g_raw.x));
            float2 gf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g_raw.y));
            float gv[4] = {gf01.x, gf01.y, gf23.x, gf23.y};
            float ov[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float sig = 1.0f / (1.0f + __expf(-gv[i]));
                ov[i] = gacc[i] * inv_l * sig;
            }
            uint2 o_raw;
            __nv_bfloat162 o01 = __floats2bfloat162_rn(ov[0], ov[1]);
            __nv_bfloat162 o23 = __floats2bfloat162_rn(ov[2], ov[3]);
            o_raw.x = *reinterpret_cast<uint32_t*>(&o01);
            o_raw.y = *reinterpret_cast<uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(o_ptr + d0) = o_raw;
        }
    }
}

void launch_attention_batched(
    const __nv_bfloat16* Q, const __nv_bfloat16* k_cache_pool, const __nv_bfloat16* v_cache_pool,
    const __nv_bfloat16* rel_logits, const __nv_bfloat16* gate, const __nv_bfloat16* sinks,
    __nv_bfloat16* out, const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent, cudaStream_t stream,
    const uint8_t* k_cache_fp8_pool, const uint8_t* v_cache_fp8_pool,
    const float* k_scale_fp8_pool, const float* v_scale_fp8_pool,
    const int32_t* block_tables, int max_blocks_per_seq,
    float* split_scratch, size_t split_scratch_slots, int shared_pages)
{
    static const bool disable_cascade =
        (getenv("WARPGRID_NO_CASCADE_ATTN") != nullptr && atoi(getenv("WARPGRID_NO_CASCADE_ATTN")) != 0);
    if (!disable_cascade && !is_local && shared_pages >= 4 && B >= 2 &&
        head_dim == 128 && n_heads == n_kv_heads * 3 &&
        device_has_fp8_tc() && k_cache_fp8_pool != nullptr && v_cache_fp8_pool != nullptr &&
        block_tables != nullptr && split_scratch != nullptr && split_scratch_slots >= (size_t)B * 2)
    {
        int q_blocks = (B + 63) / 64;
        int max_splits_by_mem = (int)(split_scratch_slots / (size_t)B) - 1;
        int target_splits = max(1, min(6, (48 + q_blocks * n_kv_heads - 1) / max(1, q_blocks * n_kv_heads)));
        int shared_splits = max(1, min(min(target_splits, max_splits_by_mem), shared_pages));
        int total_splits = shared_splits + 1;
        size_t smem_bytes = ensure_shared_prefix_fp8_smem();
        attn_shared_prefix_fp8_tc_gqa3_split_kernel<<<dim3(q_blocks, n_kv_heads, shared_splits), 384, smem_bytes, stream>>>(
            Q, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
            split_scratch, block_tables, d_slot_ids, max_blocks_per_seq,
            B, n_heads, n_kv_heads, shared_pages, nullptr, shared_splits, total_splits);
        attn_decode_batched_gqa3_kernel<<<dim3(n_kv_heads, B), 256, 0, stream>>>(
            Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
            rel_logits, gate, sinks, out, d_slot_ids, d_positions,
            B, cache_cap, false, window_size, n_heads, n_kv_heads, rel_extent,
            block_tables, max_blocks_per_seq, shared_pages * 64, split_scratch, shared_splits, total_splits);
        attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, B), 32, 0, stream>>>(
            split_scratch, gate, sinks, out, total_splits, n_heads);
        return;
    }
    if (head_dim == 128 && n_heads == n_kv_heads * 3) {
        static int cached_sms = 0;
        if (cached_sms == 0) {
            int sm = 48;
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
            cached_sms = max(1, sm);
        }
        int base_blocks = n_kv_heads * B;
        int num_splits = 1;
        int target_blocks = (B <= 32) ? (cached_sms * 2) : cached_sms;
        if (split_scratch != nullptr && B > 0 && base_blocks < target_blocks) {
            int max_splits_mem = (int)(split_scratch_slots / (size_t)B);
            int desired = (target_blocks + base_blocks - 1) / base_blocks;
            num_splits = max(1, min(min(desired, 16), max_splits_mem));
        }
        if (num_splits > 1) {
            attn_decode_batched_gqa3_kernel<<<dim3(n_kv_heads, B, num_splits), 256, 0, stream>>>(
                Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                rel_logits, gate, sinks, out, d_slot_ids, d_positions,
                B, cache_cap, is_local, window_size, n_heads, n_kv_heads, rel_extent,
                block_tables, max_blocks_per_seq, 0, split_scratch, 0, num_splits);
            attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, B), 32, 0, stream>>>(
                split_scratch, gate, sinks, out, num_splits, n_heads);
        } else {
            attn_decode_batched_gqa3_kernel<<<dim3(n_kv_heads, B), 256, 0, stream>>>(
                Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                rel_logits, gate, sinks, out, d_slot_ids, d_positions,
                B, cache_cap, is_local, window_size, n_heads, n_kv_heads, rel_extent,
                block_tables, max_blocks_per_seq);
        }
    } else {
        attn_decode_batched_kernel<<<dim3(n_heads, B), 128, 0, stream>>>(
            Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
            rel_logits, gate, sinks, out, d_slot_ids, d_positions,
            B, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent,
            block_tables, max_blocks_per_seq);
    }
}

// ============================================================================
// 10b. Multi-Slot Batched Speculative Verify Kernels (B slots x L tokens)
// ============================================================================

__global__ void sconv_static_batch_verify_kernel(
    const __nv_bfloat16* __restrict__ x,      // [B * L, C]
    const __nv_bfloat16* __restrict__ weight, // [C, 4]
    __nv_bfloat16* __restrict__ state_pool,   // [max_slots, 3, C]
    __nv_bfloat16* __restrict__ snap_pool,    // [max_dspark_slots * 8, 3, C]
    const int32_t* __restrict__ slot_ids,     // [B]
    __nv_bfloat16* __restrict__ out,          // [B * L, C]
    int B, int L, int C)
{
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;
    int slot = slot_ids[b];
    __nv_bfloat16* st = state_pool + (int64_t)slot * 3 * C;
    __nv_bfloat16* sn = snap_pool + (int64_t)slot * 8 * 3 * C;

    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);

    float s0 = __bfloat162float(st[0 * C + c]);
    float s1 = __bfloat162float(st[1 * C + c]);
    float s2 = __bfloat162float(st[2 * C + c]);

    for (int j = 0; j < L; ++j) {
        int t = b * L + j;
        float xt = __bfloat162float(x[(int64_t)t * C + c]);
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
        out[(int64_t)t * C + c] = __float2bfloat16(y);
        s0 = s1; s1 = s2; s2 = xt;
        __nv_bfloat16* sn_j = sn + (int64_t)j * 3 * C;
        sn_j[0 * C + c] = __float2bfloat16(s0);
        sn_j[1 * C + c] = __float2bfloat16(s1);
        sn_j[2 * C + c] = __float2bfloat16(s2);
    }
    st[0 * C + c] = __float2bfloat16(s0);
    st[1 * C + c] = __float2bfloat16(s1);
    st[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_static_batch_verify(
    const __nv_bfloat16* x, const __nv_bfloat16* weight,
    __nv_bfloat16* state_pool, __nv_bfloat16* snap_pool, const int32_t* d_slot_ids,
    __nv_bfloat16* out, int B, int L, int C, cudaStream_t stream)
{
    sconv_static_batch_verify_kernel<<<dim3((C + 255) / 256, B), 256, 0, stream>>>(
        x, weight, state_pool, snap_pool, d_slot_ids, out, B, L, C);
}

__global__ void sconv_dynamic_batch_verify_kernel(
    const __nv_bfloat16* __restrict__ x,        // [B * L, C]
    const __nv_bfloat16* __restrict__ static_w, // [4, C]
    const __nv_bfloat16* __restrict__ dyn_w,    // [B * L, num_kv_heads * 4]
    __nv_bfloat16* __restrict__ state_pool,     // [max_slots, 3, C]
    __nv_bfloat16* __restrict__ snap_pool,      // [max_dspark_slots * 8, 3, C]
    const int32_t* __restrict__ slot_ids,       // [B]
    __nv_bfloat16* __restrict__ out,            // [B * L, C]
    int B, int L, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;
    int slot = slot_ids[b];
    int h = c / head_dim;
    __nv_bfloat16* st = state_pool + (int64_t)slot * 3 * C;
    __nv_bfloat16* sn = snap_pool + (int64_t)slot * 8 * 3 * C;

    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);

    float s0 = __bfloat162float(st[0 * C + c]);
    float s1 = __bfloat162float(st[1 * C + c]);
    float s2 = __bfloat162float(st[2 * C + c]);

    for (int j = 0; j < L; ++j) {
        int t = b * L + j;
        const __nv_bfloat16* dw = dyn_w + (int64_t)t * (num_kv_heads * 4) + h * 4;
        float xt = __bfloat162float(x[(int64_t)t * C + c]);
        float y = ((sw0 + __bfloat162float(dw[0])) * xt
                 + (sw1 + __bfloat162float(dw[1])) * s2
                 + (sw2 + __bfloat162float(dw[2])) * s1
                 + (sw3 + __bfloat162float(dw[3])) * s0 + xt) * (1.0f / 3.0f);
        out[(int64_t)t * C + c] = __float2bfloat16(y);
        s0 = s1; s1 = s2; s2 = xt;
        __nv_bfloat16* sn_j = sn + (int64_t)j * 3 * C;
        sn_j[0 * C + c] = __float2bfloat16(s0);
        sn_j[1 * C + c] = __float2bfloat16(s1);
        sn_j[2 * C + c] = __float2bfloat16(s2);
    }
    st[0 * C + c] = __float2bfloat16(s0);
    st[1 * C + c] = __float2bfloat16(s1);
    st[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_dynamic_batch_verify(
    const __nv_bfloat16* x, const __nv_bfloat16* static_w, const __nv_bfloat16* dyn_w,
    __nv_bfloat16* state_pool, __nv_bfloat16* snap_pool, const int32_t* d_slot_ids,
    __nv_bfloat16* out, int B, int L, int num_kv_heads, int head_dim, cudaStream_t stream)
{
    int C = num_kv_heads * head_dim;
    sconv_dynamic_batch_verify_kernel<<<dim3((C + 255) / 256, B), 256, 0, stream>>>(
        x, static_w, dyn_w, state_pool, snap_pool, d_slot_ids, out, B, L, num_kv_heads, head_dim);
}

__global__ void attn_prep_q_r_batch_verify_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
    const int32_t* __restrict__ positions,
    int B, int L, bool is_local, int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= B * L) return;
    int b = t / L;
    int j = t % L;
    int pos = positions[b] + j;
    float tau = 1.0f;
    if (!is_local) {
        tau = 1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_n_floor));
    }
    __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __nv_bfloat16* qs_ptr = q_scale + h * head_dim;
    float qv[4], sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = threadIdx.x + i * 32;
        qv[i] = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        sum_sq += qv[i] * qv[i];
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float scale = fminf(1.0f, qk_clip / (sqrtf(__shfl_sync(0xffffffff, sum_sq, 0)) + 1e-6f)) * tau;
    #pragma unroll
    for (int i = 0; i < 4; ++i) q_ptr[threadIdx.x + i * 32] = __float2bfloat16(qv[i] * scale);

    __nv_bfloat16* r_ptr = R + ((int64_t)t * n_heads + h) * d_rel;
    const __nv_bfloat16* rs_ptr = r_scale + h * d_rel;
    float rv = (threadIdx.x < d_rel) ? __bfloat162float(r_ptr[threadIdx.x]) * __bfloat162float(rs_ptr[threadIdx.x]) : 0.0f;
    float r_sq = warp_reduce_sum(rv * rv);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(__shfl_sync(0xffffffff, r_sq, 0)) + 1e-6f)) * tau;
    if (threadIdx.x < d_rel) r_ptr[threadIdx.x] = __float2bfloat16(rv * r_sc);
}

__global__ void attn_prep_kv_batch_verify_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16* __restrict__ k_cache_pool,
    __nv_bfloat16* __restrict__ v_cache_pool,
    uint8_t* __restrict__ k_cache_fp8_pool,
    uint8_t* __restrict__ v_cache_fp8_pool,
    float* __restrict__ k_scale_fp8_pool,
    float* __restrict__ v_scale_fp8_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int L, int cache_cap, bool is_local, int n_kv_heads, int head_dim, float qk_clip, float eps,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_kv_heads || t >= B * L) return;
    int b = t / L;
    int j = t % L;
    int slot = slot_ids[b];
    int pos = positions[b] + j;
    int kpos = is_local ? (pos % cache_cap) : pos;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot * max_blocks_per_seq) : nullptr;

    const __nv_bfloat16* kin = K_in + ((int64_t)t * n_kv_heads + h) * head_dim;
    const __nv_bfloat16* vin = V_in + ((int64_t)t * n_kv_heads + h) * head_dim;

    float kv[4], vv[4], k_sq = 0.0f, v_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = threadIdx.x + i * 32;
        kv[i] = __bfloat162float(kin[d]);
        vv[i] = __bfloat162float(vin[d]);
        k_sq += kv[i] * kv[i];
        v_sq += vv[i] * vv[i];
    }
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(__shfl_sync(0xffffffff, warp_reduce_sum(k_sq), 0)) + 1e-6f));
    float v_rstd = rsqrtf(__shfl_sync(0xffffffff, warp_reduce_sum(v_sq), 0) / (float)head_dim + eps);
    if (k_cache_fp8_pool) {
        float km = 0.0f, vm = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[i] *= k_sc; vv[i] *= v_rstd;
            km = fmaxf(km, fabsf(kv[i])); vm = fmaxf(vm, fabsf(vv[i]));
        }
        float ks = __shfl_sync(0xffffffff, warp_reduce_max(km), 0); ks = (ks > 0.0f) ? (ks / 448.0f) : 1.0f;
        float vs = __shfl_sync(0xffffffff, warp_reduce_max(vm), 0); vs = (vs > 0.0f) ? (vs / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = (bt ? paged_kv_pos(bt, pos) : ((int64_t)slot * cache_cap + kpos)) * n_kv_heads + h;
        if (threadIdx.x == 0) { k_scale_fp8_pool[sc_idx] = ks; v_scale_fp8_pool[sc_idx] = vs; }
        uint8_t* kdst = k_cache_fp8_pool + sc_idx * head_dim;
        uint8_t* vdst = v_cache_fp8_pool + sc_idx * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = threadIdx.x + i * 32;
            kdst[d] = (uint8_t)__nv_cvt_float_to_fp8(kv[i] * inv_ks, __NV_SATFINITE, __NV_E4M3);
            vdst[d] = (uint8_t)__nv_cvt_float_to_fp8(vv[i] * inv_vs, __NV_SATFINITE, __NV_E4M3);
        }
    } else {
        int64_t slot_stride = (int64_t)cache_cap * n_kv_heads * head_dim;
        __nv_bfloat16* kdst = k_cache_pool + slot * slot_stride + ((int64_t)kpos * n_kv_heads + h) * head_dim;
        __nv_bfloat16* vdst = v_cache_pool + slot * slot_stride + ((int64_t)kpos * n_kv_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = threadIdx.x + i * 32;
            kdst[d] = __float2bfloat16(kv[i] * k_sc);
            vdst[d] = __float2bfloat16(vv[i] * v_rstd);
        }
    }
}

void launch_attn_prep_batch_verify(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, __nv_bfloat16* R,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    __nv_bfloat16* k_cache_pool, __nv_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local, int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps, cudaStream_t stream,
    uint8_t* k_cache_fp8_pool, uint8_t* v_cache_fp8_pool, float* k_scale_fp8_pool, float* v_scale_fp8_pool,
    const int32_t* block_tables, int max_blocks_per_seq)
{
    attn_prep_q_r_batch_verify_kernel<<<dim3(n_heads, B * L), 32, 0, stream>>>(
        Q, R, q_scale, r_scale, d_positions, B, L, is_local, n_heads, head_dim, d_rel,
        qk_clip, rel_clip, log_n_floor, log_alpha);
    attn_prep_kv_batch_verify_kernel<<<dim3(n_kv_heads, B * L), 32, 0, stream>>>(
        K_in, V_in, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
        d_slot_ids, d_positions, B, L, cache_cap, is_local, n_kv_heads, head_dim, qk_clip, eps,
        block_tables, max_blocks_per_seq);
}

__global__ void attn_batch_verify_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache_pool,
    const __nv_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= B * L) return;

    int b = t / L;
    int j = t % L;
    int slot = slot_ids[b];
    int q_pos = positions[b] + j;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot * max_blocks_per_seq) : nullptr;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    const __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __nv_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q_ptr[lane + i * 32]);
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    int kv_stride = n_kv_heads * head_dim;
    int64_t slot_stride = (int64_t)cache_cap * kv_stride;
    const __nv_bfloat16* kc = k_cache_pool ? (k_cache_pool + slot * slot_stride) : nullptr;
    const __nv_bfloat16* vc = v_cache_pool ? (v_cache_pool + slot * slot_stride) : nullptr;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kp = k_start + wid; kp < k_end; kp += nwarps) {
        int kslot = is_local ? (kp % cache_cap) : kp;
        float dot = 0.0f;
        float vv0, vv1, vv2, vv3;
        if (k_cache_fp8_pool) {
            int64_t sc_idx = (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot * cache_cap + kslot)) * n_kv_heads + kv_h;
            float ks = k_scale_fp8_pool[sc_idx];
            float vs = v_scale_fp8_pool[sc_idx];
            const uint8_t* k_ptr = k_cache_fp8_pool + sc_idx * head_dim;
            const uint8_t* v_ptr = v_cache_fp8_pool + sc_idx * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], e4m3_to_f32(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d * ks;
            vv0 = e4m3_to_f32(v_ptr[lane + 0]) * vs;
            vv1 = e4m3_to_f32(v_ptr[lane + 32]) * vs;
            vv2 = e4m3_to_f32(v_ptr[lane + 64]) * vs;
            vv3 = e4m3_to_f32(v_ptr[lane + 96]) * vs;
        } else {
            const __nv_bfloat16* k_ptr = kc + (int64_t)kslot * kv_stride + kv_h * head_dim;
            const __nv_bfloat16* v_ptr = vc + (int64_t)kslot * kv_stride + kv_h * head_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
            dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * inv_sqrt_d;
            vv0 = __bfloat162float(v_ptr[lane + 0]);
            vv1 = __bfloat162float(v_ptr[lane + 32]);
            vv2 = __bfloat162float(v_ptr[lane + 64]);
            vv3 = __bfloat162float(v_ptr[lane + 96]);
        }
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);

        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc[0] = acc[0] * alpha + p * vv0;
        acc[1] = acc[1] * alpha + p * vv1;
        acc[2] = acc[2] * alpha + p * vv2;
        acc[3] = acc[3] * alpha + p * vv3;
        m_val = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_acc[8][128];
    if (lane == 0) { sm_m[wid] = m_val; sm_l[wid] = l_val; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[wid][lane + i * 32] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float sink_logit = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
        float gm = sink_logit;
        for (int w = 0; w < nwarps; ++w) if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
        float gl = expf(sink_logit - gm);
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                #pragma unroll
                for (int i = 0; i < 4; ++i) gacc[i] += sm_acc[w][lane + i * 32] * sc;
            }
        }
        float inv_l = 1.0f / gl;
        const __nv_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * head_dim;
        __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_ptr[d])));
            o_ptr[d] = __float2bfloat16(gacc[i] * inv_l * sig);
        }
    }
}


// GQA=3 Shared-KV + Shared-L Split-K Batch-Verify Attention (B slots x L tokens, head_dim = 128)
// Cuts KV DRAM traffic by 3*L (12x at B=2, L=4) while saturating all 48 SMs via Split-K!
__global__ void attn_batch_verify_gqa3_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache_pool,
    const __nv_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __nv_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch, // [B*L, n_heads, num_splits, 130]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int L, int num_splits, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int kb = blockIdx.x;
    int s = blockIdx.y;
    int b = kb / n_kv_heads;
    int kv_h = kb % n_kv_heads;
    int j = threadIdx.x >> 5;   // 0..L-1
    int lane = threadIdx.x & 31;
    if (b >= B || s >= num_splits) return;

    int slot = slot_ids[b];
    int sp = positions[b];
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot * max_blocks_per_seq) : nullptr;
    int blk_k_start = is_local ? max(0, sp - window_size + 1) : 0;
    int blk_k_end = sp + L;
    int total_k = blk_k_end - blk_k_start;
    int chunk = (total_k + num_splits - 1) / num_splits;
    int s_start = blk_k_start + s * chunk;
    int s_end = min(blk_k_end, s_start + chunk);

    int t = b * L + j;
    int q_pos = sp + j;
    int my_k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int my_k_end = q_pos + 1;

    float qv[3][4];
    const __nv_bfloat16* r_ptr[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = kv_h * 3 + g;
        const __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * 128;
        r_ptr[g] = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
        #pragma unroll
        for (int i = 0; i < 4; ++i) qv[g][i] = __bfloat162float(q_ptr[lane + i * 32]);
    }
    const float inv_sqrt_d = rsqrtf(128.0f);
    int kv_stride = n_kv_heads * 128;
    int64_t slot_stride = (int64_t)cache_cap * kv_stride;
    const __nv_bfloat16* kc = k_cache_pool ? (k_cache_pool + slot * slot_stride) : nullptr;
    const __nv_bfloat16* vc = v_cache_pool ? (v_cache_pool + slot * slot_stride) : nullptr;

    float m_val[3] = {-1e30f, -1e30f, -1e30f};
    float l_val[3] = {0.0f, 0.0f, 0.0f};
    float acc[3][4];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
    }

    __shared__ __align__(16) union { uint8_t u8[32][128]; __nv_bfloat16 bf16[32][128]; } sm_k, sm_v;
    __shared__ float sm_ks[32], sm_vs[32];

    for (int k_base = s_start; k_base < s_end; k_base += 32) {
        int tile_len = min(32, s_end - k_base);
        if (k_cache_fp8_pool) {
            int total_u4 = tile_len * 8;
            for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
                int kk = idx >> 3;
                int col = idx & 7;
                int kp = k_base + kk;
                int kslot = is_local ? (kp % cache_cap) : kp;
                int64_t sc_idx = (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot * cache_cap + kslot)) * n_kv_heads + kv_h;
                reinterpret_cast<uint4*>(sm_k.u8[kk])[col] = reinterpret_cast<const uint4*>(k_cache_fp8_pool + sc_idx * 128)[col];
                reinterpret_cast<uint4*>(sm_v.u8[kk])[col] = reinterpret_cast<const uint4*>(v_cache_fp8_pool + sc_idx * 128)[col];
            }
            if (threadIdx.x < tile_len) {
                int kp = k_base + threadIdx.x;
                int kslot = is_local ? (kp % cache_cap) : kp;
                int64_t sc_idx = (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot * cache_cap + kslot)) * n_kv_heads + kv_h;
                sm_ks[threadIdx.x] = k_scale_fp8_pool[sc_idx];
                sm_vs[threadIdx.x] = v_scale_fp8_pool[sc_idx];
            }
        } else {
            int total_u4 = tile_len * 16;
            for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
                int kk = idx >> 4;
                int col = idx & 15;
                int kp = k_base + kk;
                int kslot = is_local ? (kp % cache_cap) : kp;
                int64_t base = (int64_t)kslot * kv_stride + kv_h * 128;
                reinterpret_cast<uint4*>(sm_k.bf16[kk])[col] = reinterpret_cast<const uint4*>(kc + base)[col];
                reinterpret_cast<uint4*>(sm_v.bf16[kk])[col] = reinterpret_cast<const uint4*>(vc + base)[col];
            }
        }
        __syncthreads();

        for (int kk = 0; kk < tile_len; ++kk) {
            int kp = k_base + kk;
            if (kp < my_k_start || kp >= my_k_end) continue;
            float kv0, kv1, kv2, kv3;
            float vv0, vv1, vv2, vv3;
            float k_mult = inv_sqrt_d;
            if (k_cache_fp8_pool) {
                k_mult *= sm_ks[kk];
                float vs = sm_vs[kk];
                kv0 = e4m3_to_f32(sm_k.u8[kk][lane + 0]);
                kv1 = e4m3_to_f32(sm_k.u8[kk][lane + 32]);
                kv2 = e4m3_to_f32(sm_k.u8[kk][lane + 64]);
                kv3 = e4m3_to_f32(sm_k.u8[kk][lane + 96]);
                vv0 = e4m3_to_f32(sm_v.u8[kk][lane + 0]) * vs;
                vv1 = e4m3_to_f32(sm_v.u8[kk][lane + 32]) * vs;
                vv2 = e4m3_to_f32(sm_v.u8[kk][lane + 64]) * vs;
                vv3 = e4m3_to_f32(sm_v.u8[kk][lane + 96]) * vs;
            } else {
                kv0 = __bfloat162float(sm_k.bf16[kk][lane + 0]);
                kv1 = __bfloat162float(sm_k.bf16[kk][lane + 32]);
                kv2 = __bfloat162float(sm_k.bf16[kk][lane + 64]);
                kv3 = __bfloat162float(sm_k.bf16[kk][lane + 96]);
                vv0 = __bfloat162float(sm_v.bf16[kk][lane + 0]);
                vv1 = __bfloat162float(sm_v.bf16[kk][lane + 32]);
                vv2 = __bfloat162float(sm_v.bf16[kk][lane + 64]);
                vv3 = __bfloat162float(sm_v.bf16[kk][lane + 96]);
            }
            int dist = q_pos - kp;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                float dot = fmaf(qv[g][0], kv0, fmaf(qv[g][1], kv1, fmaf(qv[g][2], kv2, qv[g][3] * kv3)));
                dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * k_mult;
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[g][dist]);
                float m_new = fmaxf(m_val[g], dot);
                float alpha = expf(m_val[g] - m_new);
                float p = expf(dot - m_new);
                l_val[g] = l_val[g] * alpha + p;
                acc[g][0] = acc[g][0] * alpha + p * vv0;
                acc[g][1] = acc[g][1] * alpha + p * vv1;
                acc[g][2] = acc[g][2] * alpha + p * vv2;
                acc[g][3] = acc[g][3] * alpha + p * vv3;
                m_val[g] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = kv_h * 3 + g;
        float* dst = split_scratch + (((int64_t)t * n_heads + h) * num_splits + s) * 130;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + i * 32] = acc[g][i];
        if (lane == 0) {
            dst[128] = m_val[g];
            dst[129] = l_val[g];
        }
    }
}

template <int M_TILES>
__global__ void attn_batch_verify_local_bf16_tc_gqa3_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ k_cache_pool,
    const __nv_bfloat16* __restrict__ v_cache_pool,
    const __nv_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int L, int num_splits, int cache_cap, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const __nv_bfloat16* __restrict__ gate = nullptr,
    const __nv_bfloat16* __restrict__ sinks = nullptr,
    __nv_bfloat16* __restrict__ direct_out = nullptr)
{
    constexpr int NWARPS = M_TILES * 2;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int Q_STRIDE = 136;
    const int kb = blockIdx.x;
    const int s = blockIdx.y;
    const int b = kb / n_kv_heads;
    const int kv_h = kb % n_kv_heads;
    if (b >= B || s >= num_splits) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_tile = wid >> 1;
    const int k_half = wid & 1;
    const int M_q = L * 3;

    const int slot = slot_ids[b];
    const int sp = positions[b];
    const int blk_k_start = max(0, sp - window_size + 1);
    const int blk_k_end = sp + L;
    const int total_k = blk_k_end - blk_k_start;
    const int chunk = (total_k + num_splits - 1) / num_splits;
    const int s_start = blk_k_start + s * chunk;
    const int s_end = min(blk_k_end, s_start + chunk);

    float* out_scratch = split_scratch + static_cast<int64_t>(b) * L * n_heads * num_splits * 130;
    if (s_start >= s_end) {
        if (tid < M_q) {
            int jj = tid / 3;
            int gg = tid - jj * 3;
            int hh = kv_h * 3 + gg;
            float* dst = out_scratch + (((int64_t)jj * n_heads + hh) * num_splits + s) * 130;
            dst[128] = -1e30f;
            dst[129] = 0.0f;
        }
        return;
    }

    __shared__ __align__(128) union {
        struct {
            uint16_t q[M_TILES * 16][Q_STRIDE];
            uint16_t k[32][Q_STRIDE];
            uint16_t v[32][Q_STRIDE];
        } qkv;
        struct {
            float o[NWARPS][16][128];
            float m[NWARPS][16];
            float l[NWARPS][16];
        } merge;
    } sm;

    const __nv_bfloat16* Q_b = Q + static_cast<int64_t>(b) * L * n_heads * 128;
    const __nv_bfloat16* R_b = rel_logits + static_cast<int64_t>(b) * L * n_heads * rel_extent;
    for (int idx = tid; idx < M_TILES * 16 * 16; idx += NTHREADS) {
        int r = idx >> 4;
        int c8 = (idx & 15) << 3;
        if (r < M_q) {
            int jj = r / 3;
            int gg = r - jj * 3;
            int hh = kv_h * 3 + gg;
            *reinterpret_cast<uint4*>(&sm.qkv.q[r][c8]) =
                *reinterpret_cast<const uint4*>(Q_b + ((int64_t)jj * n_heads + hh) * 128 + c8);
        } else {
            *reinterpret_cast<uint4*>(&sm.qkv.q[r][c8]) = make_uint4(0, 0, 0, 0);
        }
    }

    const int kv_stride = n_kv_heads * 128;
    const int64_t slot_stride = static_cast<int64_t>(cache_cap) * kv_stride;
    const __nv_bfloat16* kc = k_cache_pool + slot * slot_stride;
    const __nv_bfloat16* vc = v_cache_pool + slot * slot_stride;

    const int r0 = m_tile * 16 + g;
    const int r1 = r0 + 8;
    const int j0 = r0 / 3;
    const int g0 = r0 - j0 * 3;
    const int h0 = kv_h * 3 + g0;
    const int j1 = r1 / 3;
    const int g1 = r1 - j1 * 3;
    const int h1 = kv_h * 3 + g1;
    const int q_pos0 = sp + j0;
    const int q_pos1 = sp + j1;
    const int my_k_start0 = max(0, q_pos0 - window_size + 1);
    const int my_k_end0 = q_pos0 + 1;
    const int my_k_start1 = max(0, q_pos1 - window_size + 1);
    const int my_k_end1 = q_pos1 + 1;
    const __nv_bfloat16* r_ptr0 = (r0 < M_q) ? (R_b + ((int64_t)j0 * n_heads + h0) * rel_extent) : nullptr;
    const __nv_bfloat16* r_ptr1 = (r1 < M_q) ? (R_b + ((int64_t)j1 * n_heads + h1) * rel_extent) : nullptr;

    const float inv_sqrt_d = rsqrtf(128.0f);
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    auto mma_m16n8k16 = [](float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    };

    for (int k_base = s_start; k_base < s_end; k_base += 32) {
        int tile_len = min(32, s_end - k_base);
        for (int idx = tid; idx < 32 * 16; idx += NTHREADS) {
            int kk = idx >> 4;
            int c8 = (idx & 15) << 3;
            if (kk < tile_len) {
                int kslot = (k_base + kk) % cache_cap;
                int64_t base = static_cast<int64_t>(kslot) * kv_stride + kv_h * 128 + c8;
                *reinterpret_cast<uint4*>(&sm.qkv.k[kk][c8]) = *reinterpret_cast<const uint4*>(kc + base);
                *reinterpret_cast<uint4*>(&sm.qkv.v[kk][c8]) = *reinterpret_cast<const uint4*>(vc + base);
            } else {
                *reinterpret_cast<uint4*>(&sm.qkv.k[kk][c8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm.qkv.v[kk][c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int kd = 0; kd < 128; kd += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.qkv.q[r0][kd + 2 * t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.qkv.q[r1][kd + 2 * t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.qkv.q[r0][kd + 8 + 2 * t]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.qkv.q[r1][kd + 8 + 2 * t]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int kr = k_half * 16 + nt * 8 + g;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.qkv.k[kr][kd + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.qkv.k[kr][kd + 8 + 2 * t]);
                mma_m16n8k16(s_acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }

        int kk00 = k_half * 16 + 2 * t;
        int kk01 = kk00 + 1;
        int kk10 = k_half * 16 + 8 + 2 * t;
        int kk11 = kk10 + 1;

        auto score_fix = [&](float v, int kk, int q_pos, int ks, int ke, const __nv_bfloat16* rp) -> float {
            if (!rp || kk >= tile_len) return -1e30f;
            int kp = k_base + kk;
            if (kp < ks || kp >= ke) return -1e30f;
            float res = v * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) res += __bfloat162float(rp[dist]);
            return res;
        };

        float sc0_00 = score_fix(s_acc[0][0], kk00, q_pos0, my_k_start0, my_k_end0, r_ptr0);
        float sc0_01 = score_fix(s_acc[0][1], kk01, q_pos0, my_k_start0, my_k_end0, r_ptr0);
        float sc0_10 = score_fix(s_acc[1][0], kk10, q_pos0, my_k_start0, my_k_end0, r_ptr0);
        float sc0_11 = score_fix(s_acc[1][1], kk11, q_pos0, my_k_start0, my_k_end0, r_ptr0);

        float rm0 = fmaxf(fmaxf(sc0_00, sc0_01), fmaxf(sc0_10, sc0_11));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        float nm0 = fmaxf(m0, rm0);
        float alpha0 = (l0 > 0.0f && nm0 > -1e20f) ? expf(m0 - nm0) : 0.0f;
        float p0_00 = (sc0_00 > -1e20f) ? expf(sc0_00 - nm0) : 0.0f;
        float p0_01 = (sc0_01 > -1e20f) ? expf(sc0_01 - nm0) : 0.0f;
        float p0_10 = (sc0_10 > -1e20f) ? expf(sc0_10 - nm0) : 0.0f;
        float p0_11 = (sc0_11 > -1e20f) ? expf(sc0_11 - nm0) : 0.0f;
        float ps0 = p0_00 + p0_01 + p0_10 + p0_11;
        ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
        l0 = l0 * alpha0 + ps0;
        m0 = nm0;

        float sc1_00 = score_fix(s_acc[0][2], kk00, q_pos1, my_k_start1, my_k_end1, r_ptr1);
        float sc1_01 = score_fix(s_acc[0][3], kk01, q_pos1, my_k_start1, my_k_end1, r_ptr1);
        float sc1_10 = score_fix(s_acc[1][2], kk10, q_pos1, my_k_start1, my_k_end1, r_ptr1);
        float sc1_11 = score_fix(s_acc[1][3], kk11, q_pos1, my_k_start1, my_k_end1, r_ptr1);

        float rm1 = fmaxf(fmaxf(sc1_00, sc1_01), fmaxf(sc1_10, sc1_11));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
        float nm1 = fmaxf(m1, rm1);
        float alpha1 = (l1 > 0.0f && nm1 > -1e20f) ? expf(m1 - nm1) : 0.0f;
        float p1_00 = (sc1_00 > -1e20f) ? expf(sc1_00 - nm1) : 0.0f;
        float p1_01 = (sc1_01 > -1e20f) ? expf(sc1_01 - nm1) : 0.0f;
        float p1_10 = (sc1_10 > -1e20f) ? expf(sc1_10 - nm1) : 0.0f;
        float p1_11 = (sc1_11 > -1e20f) ? expf(sc1_11 - nm1) : 0.0f;
        float ps1 = p1_00 + p1_01 + p1_10 + p1_11;
        ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
        l1 = l1 * alpha1 + ps1;
        m1 = nm1;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        __nv_bfloat162 b2_0 = __floats2bfloat162_rn(p0_00, p0_01);
        __nv_bfloat162 b2_1 = __floats2bfloat162_rn(p1_00, p1_01);
        __nv_bfloat162 b2_2 = __floats2bfloat162_rn(p0_10, p0_11);
        __nv_bfloat162 b2_3 = __floats2bfloat162_rn(p1_10, p1_11);
        uint32_t pa0 = *reinterpret_cast<uint32_t*>(&b2_0);
        uint32_t pa1 = *reinterpret_cast<uint32_t*>(&b2_1);
        uint32_t pa2 = *reinterpret_cast<uint32_t*>(&b2_2);
        uint32_t pa3 = *reinterpret_cast<uint32_t*>(&b2_3);

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col = dt * 8 + g;
            uint32_t vb0 = static_cast<uint32_t>(sm.qkv.v[kk00][col]) |
                           (static_cast<uint32_t>(sm.qkv.v[kk01][col]) << 16);
            uint32_t vb1 = static_cast<uint32_t>(sm.qkv.v[kk10][col]) |
                           (static_cast<uint32_t>(sm.qkv.v[kk11][col]) << 16);
            mma_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int c0 = dt * 8 + 2 * t;
        sm.merge.o[wid][g][c0] = o_acc[dt][0];
        sm.merge.o[wid][g][c0 + 1] = o_acc[dt][1];
        sm.merge.o[wid][g + 8][c0] = o_acc[dt][2];
        sm.merge.o[wid][g + 8][c0 + 1] = o_acc[dt][3];
    }
    if (t == 0) {
        sm.merge.m[wid][g] = m0;
        sm.merge.l[wid][g] = l0;
        sm.merge.m[wid][g + 8] = m1;
        sm.merge.l[wid][g + 8] = l1;
    }
    __syncthreads();

    for (int r = wid; r < M_q; r += NWARPS) {
        int mt = r >> 4;
        int ri = r & 15;
        int w0 = mt * 2;
        int w1 = mt * 2 + 1;
        float ma = sm.merge.m[w0][ri];
        float la = sm.merge.l[w0][ri];
        float mb = sm.merge.m[w1][ri];
        float lb = sm.merge.l[w1][ri];
        float gm = fmaxf(ma, mb);
        float sa = (la > 0.0f) ? expf(ma - gm) : 0.0f;
        float sb = (lb > 0.0f) ? expf(mb - gm) : 0.0f;
        float gl = la * sa + lb * sb;
        int jj = r / 3;
        int gg = r - jj * 3;
        int hh = kv_h * 3 + gg;
        if (num_splits == 1 && direct_out != nullptr) {
            int gtok = b * L + jj;
            float gm_ln = (gl > 0.0f) ? gm : -1e30f;
            float sink_logit = __bfloat162float(sinks[(int64_t)gtok * n_heads + hh]);
            float fm = (gl > 0.0f) ? fmaxf(sink_logit, gm_ln) : sink_logit;
            float sc_kv = (gl > 0.0f) ? expf(gm_ln - fm) : 0.0f;
            float inv_l = 1.0f / (expf(sink_logit - fm) + gl * sc_kv);
            float kv_scale = sc_kv * inv_l;
            const __nv_bfloat16* g_ptr = gate + ((int64_t)gtok * n_heads + hh) * 128;
            __nv_bfloat16* o_ptr = direct_out + ((int64_t)gtok * n_heads + hh) * 128;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_ptr[d])));
                float v_out = (sm.merge.o[w0][ri][d] * sa + sm.merge.o[w1][ri][d] * sb) * kv_scale * sig;
                o_ptr[d] = __float2bfloat16(v_out);
            }
        } else {
            float* dst = out_scratch + (((int64_t)jj * n_heads + hh) * num_splits + s) * 130;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                dst[d] = sm.merge.o[w0][ri][d] * sa + sm.merge.o[w1][ri][d] * sb;
            }
            if (lane == 0) {
                dst[128] = (gl > 0.0f) ? gm : -1e30f;
                dst[129] = gl;
            }
        }
    }
}

void launch_attention_batch_verify(
    const __nv_bfloat16* Q, const __nv_bfloat16* k_cache_pool, const __nv_bfloat16* v_cache_pool,
    const __nv_bfloat16* rel_logits, const __nv_bfloat16* gate, const __nv_bfloat16* sinks,
    __nv_bfloat16* out, const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent, cudaStream_t stream,
    const uint8_t* k_cache_fp8_pool, const uint8_t* v_cache_fp8_pool,
    const float* k_scale_fp8_pool, const float* v_scale_fp8_pool,
    float* split_scratch,
    const int32_t* block_tables, int max_blocks_per_seq,
    const __nv_bfloat16* R, const __nv_bfloat16* rel_proj,
    const int32_t* d_shared_pages, bool use_cascade, size_t split_scratch_slots)
{
    if (head_dim == 128 && n_heads == n_kv_heads * 3 && B * L <= kSampledVerifyMaxRows && L <= 8 && split_scratch != nullptr) {
        static const bool disable_fp8_tc = (getenv("WARPGRID_BATCH_ATTN_NO_TC") != nullptr && atoi(getenv("WARPGRID_BATCH_ATTN_NO_TC")) != 0);
        static const bool disable_cascade = (getenv("WARPGRID_NO_CASCADE_ATTN") != nullptr && atoi(getenv("WARPGRID_NO_CASCADE_ATTN")) != 0);
        if (device_has_fp8_tc() && !disable_fp8_tc && !is_local && k_cache_fp8_pool != nullptr && v_cache_fp8_pool != nullptr && block_tables != nullptr) {
            set_attn_fp8_tc_carveout();
            int total_T = B * L;
            if (!disable_cascade && use_cascade && d_shared_pages != nullptr && B >= 2 &&
                (split_scratch_slots == 0 || split_scratch_slots >= (size_t)total_T * 2))
            {
                int q_blocks = (total_T + 63) / 64;
                int max_splits_by_mem = (split_scratch_slots > 0) ? ((int)(split_scratch_slots / (size_t)total_T) - 1) : 15;
                int target_splits = max(1, min(6, (48 + q_blocks * n_kv_heads - 1) / max(1, q_blocks * n_kv_heads)));
                int shared_splits = max(1, min(target_splits, max_splits_by_mem));
                int priv_splits = 1;
                int total_splits = shared_splits + priv_splits;
                size_t smem_bytes = ensure_shared_prefix_fp8_smem();
                attn_shared_prefix_fp8_tc_gqa3_split_kernel<<<dim3(q_blocks, n_kv_heads, shared_splits), 384, smem_bytes, stream>>>(
                    Q, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                    split_scratch, block_tables, d_slot_ids, max_blocks_per_seq,
                    total_T, n_heads, n_kv_heads, 0, d_shared_pages, shared_splits, total_splits);
                if (L <= 5) {
                    attn_decode_verify_fp8_tc_gqa3_split_kernel<1><<<dim3(n_kv_heads * B, priv_splits), 64, 0, stream>>>(
                        Q, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                        rel_logits, split_scratch,
                        0, d_positions, L, priv_splits,
                        n_heads, n_kv_heads, rel_extent, block_tables,
                        d_slot_ids, max_blocks_per_seq, B, 0, 0, nullptr, nullptr, nullptr, R, rel_proj,
                        d_shared_pages, shared_splits, total_splits);
                } else {
                    attn_decode_verify_fp8_tc_gqa3_split_kernel<2><<<dim3(n_kv_heads * B, priv_splits), 128, 0, stream>>>(
                        Q, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                        rel_logits, split_scratch,
                        0, d_positions, L, priv_splits,
                        n_heads, n_kv_heads, rel_extent, block_tables,
                        d_slot_ids, max_blocks_per_seq, B, 0, 0, nullptr, nullptr, nullptr, R, rel_proj,
                        d_shared_pages, shared_splits, total_splits);
                }
                attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, total_T), 32, 0, stream>>>(
                    split_scratch, gate, sinks, out, total_splits, n_heads);
                return;
            }
            int nblocks = max(1, n_kv_heads * B);
            int num_splits = max(1, min(12, (144 + nblocks - 1) / nblocks));
            if (nblocks >= 96) num_splits = 1;
            else if (nblocks == 64) num_splits = 3;
            else if (nblocks == 32) num_splits = 6;
            __nv_bfloat16* direct_out = (num_splits == 1) ? out : nullptr;
            if (L <= 5) {
                attn_decode_verify_fp8_tc_gqa3_split_kernel<1><<<dim3(n_kv_heads * B, num_splits), 64, 0, stream>>>(
                    Q, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                    rel_logits, split_scratch,
                    0, d_positions, L, num_splits,
                    n_heads, n_kv_heads, rel_extent, block_tables,
                    d_slot_ids, max_blocks_per_seq, B, 0, 0, gate, sinks, direct_out, R, rel_proj);
            } else {
                attn_decode_verify_fp8_tc_gqa3_split_kernel<2><<<dim3(n_kv_heads * B, num_splits), 128, 0, stream>>>(
                    Q, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                    rel_logits, split_scratch,
                    0, d_positions, L, num_splits,
                    n_heads, n_kv_heads, rel_extent, block_tables,
                    d_slot_ids, max_blocks_per_seq, B, 0, 0, gate, sinks, direct_out, R, rel_proj);
            }
            if (num_splits > 1) {
                attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, B * L), 32, 0, stream>>>(
                    split_scratch, gate, sinks, out, num_splits, n_heads);
            }
            return;
        }
        static const bool disable_local_tc = (getenv("WARPGRID_BATCH_LOCAL_ATTN_NO_TC") != nullptr && atoi(getenv("WARPGRID_BATCH_LOCAL_ATTN_NO_TC")) != 0);
        if (device_has_fp8_tc() && !disable_fp8_tc && is_local && k_cache_fp8_pool != nullptr && v_cache_fp8_pool != nullptr) {
            set_attn_fp8_tc_carveout();
            int num_splits = max(1, min(6, 96 / max(1, n_kv_heads * B)));
            __nv_bfloat16* direct_out = (num_splits == 1) ? out : nullptr;
            if (L <= 5) {
                attn_decode_verify_fp8_tc_gqa3_split_kernel<1, true><<<dim3(n_kv_heads * B, num_splits), 64, 0, stream>>>(
                    Q, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                    rel_logits, split_scratch,
                    0, d_positions, L, num_splits,
                    n_heads, n_kv_heads, rel_extent, nullptr,
                    d_slot_ids, 0, B, cache_cap, window_size, gate, sinks, direct_out, R, rel_proj);
            } else {
                attn_decode_verify_fp8_tc_gqa3_split_kernel<2, true><<<dim3(n_kv_heads * B, num_splits), 128, 0, stream>>>(
                    Q, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                    rel_logits, split_scratch,
                    0, d_positions, L, num_splits,
                    n_heads, n_kv_heads, rel_extent, nullptr,
                    d_slot_ids, 0, B, cache_cap, window_size, gate, sinks, direct_out, R, rel_proj);
            }
            if (num_splits > 1) {
                attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, B * L), 32, 0, stream>>>(
                    split_scratch, gate, sinks, out, num_splits, n_heads);
            }
            return;
        }
        if (!disable_local_tc && is_local && k_cache_pool != nullptr && v_cache_pool != nullptr) {
            int num_splits = max(1, min(4, 96 / max(1, n_kv_heads * B)));
            __nv_bfloat16* direct_out = (num_splits == 1) ? out : nullptr;
            if (L <= 5) {
                attn_batch_verify_local_bf16_tc_gqa3_split_kernel<1><<<dim3(n_kv_heads * B, num_splits), 64, 0, stream>>>(
                    Q, k_cache_pool, v_cache_pool, rel_logits, split_scratch,
                    d_slot_ids, d_positions, B, L, num_splits, cache_cap, window_size,
                    n_heads, n_kv_heads, rel_extent, gate, sinks, direct_out);
            } else {
                attn_batch_verify_local_bf16_tc_gqa3_split_kernel<2><<<dim3(n_kv_heads * B, num_splits), 128, 0, stream>>>(
                    Q, k_cache_pool, v_cache_pool, rel_logits, split_scratch,
                    d_slot_ids, d_positions, B, L, num_splits, cache_cap, window_size,
                    n_heads, n_kv_heads, rel_extent, gate, sinks, direct_out);
            }
            if (num_splits > 1) {
                attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, B * L), 32, 0, stream>>>(
                    split_scratch, gate, sinks, out, num_splits, n_heads);
            }
            return;
        }
        int num_splits = is_local ? 4 : max(2, min(12, 48 / max(1, n_kv_heads * B)));
        attn_batch_verify_gqa3_split_kernel<<<dim3(n_kv_heads * B, num_splits), L * 32, 0, stream>>>(
            Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
            rel_logits, split_scratch, d_slot_ids, d_positions,
            B, L, num_splits, cache_cap, is_local, window_size, n_heads, n_kv_heads, rel_extent,
            block_tables, max_blocks_per_seq);
        attn_small_t_gqa3_merge_kernel<<<dim3(n_heads, B * L), 32, 0, stream>>>(
            split_scratch, gate, sinks, out, num_splits, n_heads);
    } else {
        attn_batch_verify_kernel<<<dim3(n_heads, B * L), 128, 0, stream>>>(
            Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
            rel_logits, gate, sinks, out, d_slot_ids, d_positions,
            B, L, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent,
            block_tables, max_blocks_per_seq);
    }
}

// ============================================================================
// 11. Final Logit Softcap + GPU Greedy Argmax
// ============================================================================

__global__ void softcap_argmax_kernel(
    float* __restrict__ logits,
    int32_t* __restrict__ out_token,
    int vocab_size, float softcap)
{
    float best_v = -1e30f;
    int best_i = 0;
    float inv_cap = 1.0f / softcap;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = tanhf(logits[i] * inv_cap) * softcap;
        logits[i] = v;
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    // Warp reduction for argmax
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[32];
    __shared__ int sm_i[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        best_v = (lane < nwarps) ? sm_v[lane] : -1e30f;
        best_i = (lane < nwarps) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best_v, off);
            int oi = __shfl_down_sync(0xffffffff, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) *out_token = best_i;
    }
}

void launch_softcap_argmax(
    float* logits, int32_t* out_token, int vocab_size, float softcap, cudaStream_t stream)
{
    softcap_argmax_kernel<<<1, 1024, 0, stream>>>(logits, out_token, vocab_size, softcap);
}

__global__ void batched_argmax_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ out_tokens, int M, int vocab_size)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (int64_t)m * vocab_size;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[32];
    __shared__ int sm_i[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? sm_v[lane] : -1e30f;
        best_i = (lane < nw) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best_v, off);
            int oi = __shfl_down_sync(0xffffffff, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_tokens[m] = best_i;
    }
}

void launch_batched_argmax(
    const float* logits, int32_t* out_tokens, int M, int vocab_size, cudaStream_t stream)
{
    batched_argmax_kernel<<<M, 1024, 0, stream>>>(logits, out_tokens, M, vocab_size);
}

__global__ void batched_argmax_val_kernel(
    float* __restrict__ logits,
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_vals,
    int M, int vocab_local, int vocab_offset, float softcap)
{
    int m = blockIdx.x;
    if (m >= M) return;
    float* row = logits + (int64_t)m * vocab_local;
    float best_v = -1e30f;
    int best_i = 0;
    if (softcap > 0.0f) {
        float inv_cap = 1.0f / softcap;
        for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
            float v = tanhf(row[i] * inv_cap) * softcap;
            row[i] = v;
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[32];
    __shared__ int sm_i[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? sm_v[lane] : -1e30f;
        best_i = (lane < nw) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best_v, off);
            int oi = __shfl_down_sync(0xffffffff, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            out_tokens[m] = best_i + vocab_offset;
            if (out_vals) out_vals[m] = best_v;
        }
    }
}

void launch_batched_argmax_val(
    float* logits, int32_t* out_tokens, float* out_vals,
    int M, int vocab_local, int vocab_offset, float softcap, cudaStream_t stream)
{
    batched_argmax_val_kernel<<<M, 1024, 0, stream>>>(
        logits, out_tokens, out_vals, M, vocab_local, vocab_offset, softcap);
}

template <typename LogitT>
__device__ __forceinline__ float sv_load_logit(const LogitT* p, int i);

template <>
__device__ __forceinline__ float sv_load_logit<float>(const float* p, int i) {
    return p[i];
}

template <>
__device__ __forceinline__ float sv_load_logit<__nv_bfloat16>(const __nv_bfloat16* p, int i) {
    return __bfloat162float(p[i]);
}

__device__ __forceinline__ bool sv_cand_better(float wa, int32_t ida, float wb, int32_t idb) {
    return (wa > wb) || (wa == wb && ida < idb);
}

__device__ __forceinline__ void sv_warp_bitonic_sort32_desc(float& w, int32_t& id) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = (lane & size) != 0;
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ow = __shfl_xor_sync(0xffffffffu, w, stride);
            const int32_t oid = __shfl_xor_sync(0xffffffffu, id, stride);
            const bool is_hi = (lane & stride) != 0;
            const bool want_better = (is_hi == dir);
            if (want_better ? sv_cand_better(ow, oid, w, id) : sv_cand_better(w, id, ow, oid)) {
                w = ow;
                id = oid;
            }
        }
    }
}

__device__ __forceinline__ void sv_warp_bitonic_merge32_desc(float& w, int32_t& id) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float ow = __shfl_xor_sync(0xffffffffu, w, stride);
        const int32_t oid = __shfl_xor_sync(0xffffffffu, id, stride);
        const bool is_hi = (lane & stride) != 0;
        if (is_hi ? sv_cand_better(w, id, ow, oid) : sv_cand_better(ow, oid, w, id)) {
            w = ow;
            id = oid;
        }
    }
}

__device__ __forceinline__ void sv_warp_merge32_pair_desc(
    float& aw, int32_t& aid, float& bw, int32_t& bid, bool keep_lo) {
    const int lane = threadIdx.x & 31;
    const float br_w = __shfl_sync(0xffffffffu, bw, 31 - lane);
    const int32_t br_id = __shfl_sync(0xffffffffu, bid, 31 - lane);
    const bool b_better = sv_cand_better(br_w, br_id, aw, aid);
    float hi_w = b_better ? br_w : aw;
    int32_t hi_id = b_better ? br_id : aid;
    float lo_w = b_better ? aw : br_w;
    int32_t lo_id = b_better ? aid : br_id;
    sv_warp_bitonic_merge32_desc(hi_w, hi_id);
    aw = hi_w;
    aid = hi_id;
    if (keep_lo) {
        sv_warp_bitonic_merge32_desc(lo_w, lo_id);
        bw = lo_w;
        bid = lo_id;
    }
}

template <typename LogitT>
__global__ void sampled_verify_extract_kernel(
    const LogitT* __restrict__ logits,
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
    SampledCand* out_row = out_cands + (int64_t)gm * kSampledVerifyMaxCand;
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
    const LogitT* row = logits + (int64_t)m * vocab_local;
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

    float best_v = -1e38f;
    int best_i = 0;
    if (local_bias_idx < 0 && n_dry == 0) {
        for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
            float v = sv_load_logit(row, i);
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
            float raw = sv_load_logit(row, i);
            float v = apply_softcap ? (fast_tanhf(raw * inv_cap) * softcap) : raw;
            if (i == local_bias_idx) v += bias_val;
            if (n_dry > 0 && i >= dry_min && i <= dry_max) {
                for (int dk = 0; dk < n_dry; ++dk) {
                    if (sm_dry_tok[dk] == i) {
                        v -= sm_dry_pen[dk];
                        break;
                    }
                }
            }
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[32];
    __shared__ int sm_i[32];
    __shared__ double sm_sum[32];
    __shared__ int sm_count;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? sm_v[lane] : -1e38f;
        best_i = (lane < nw) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best_v, off);
            int oi = __shfl_down_sync(0xffffffff, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            sm_v[0] = (local_bias_idx < 0 && n_dry == 0 && apply_softcap) ? (fast_tanhf(best_v * inv_cap) * softcap) : best_v;
            sm_i[0] = best_i;
            sm_count = 0;
        }
    }
    __syncthreads();

    const float local_max = sm_v[0];
    if (inv_temp <= 0.0f) {
        if (threadIdx.x == 0) {
            out_row[0] = {1.0f, sm_i[0] + vocab_offset};
            out_summaries[gm] = {local_max, 1.0f, 0.0f, 1};
        }
        return;
    }

    if (top_k > 0 && top_k <= 64) {
        const int k_local = (top_k < vocab_local) ? top_k : vocab_local;
        float w0 = -1.0f;
        int32_t id0 = 0x7fffffff;
        float w1 = -1.0f;
        int32_t id1 = 0x7fffffff;
        double thread_sum = 0.0;
        for (int base = 0; base < vocab_local; base += blockDim.x) {
            const int i = base + threadIdx.x;
            float in_w = -1.0f;
            int32_t in_id = 0x7fffffff;
            if (i < vocab_local) {
                float raw = sv_load_logit(row, i);
                float v = (softcap > 0.0f) ? (fast_tanhf(raw * inv_cap) * softcap) : raw;
                if (i == local_bias_idx) v += bias_val;
                if (n_dry > 0 && i >= dry_min && i <= dry_max) {
                    for (int dk = 0; dk < n_dry; ++dk) {
                        if (sm_dry_tok[dk] == i) {
                            v -= sm_dry_pen[dk];
                            break;
                        }
                    }
                }
                in_w = expf((v - local_max) * inv_temp);
                in_id = i + vocab_offset;
                thread_sum += (double)in_w;
            }
            if (k_local <= 32) {
                const float kth_w = __shfl_sync(0xffffffffu, w0, k_local - 1);
                const int32_t kth_id = __shfl_sync(0xffffffffu, id0, k_local - 1);
                if (__any_sync(0xffffffffu, sv_cand_better(in_w, in_id, kth_w, kth_id))) {
                    sv_warp_bitonic_sort32_desc(in_w, in_id);
                    sv_warp_merge32_pair_desc(w0, id0, in_w, in_id, false);
                }
            } else {
                const float kth_w = __shfl_sync(0xffffffffu, w1, k_local - 33);
                const int32_t kth_id = __shfl_sync(0xffffffffu, id1, k_local - 33);
                if (__any_sync(0xffffffffu, sv_cand_better(in_w, in_id, kth_w, kth_id))) {
                    sv_warp_bitonic_sort32_desc(in_w, in_id);
                    sv_warp_merge32_pair_desc(w1, id1, in_w, in_id, false);
                    sv_warp_merge32_pair_desc(w0, id0, w1, id1, true);
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            thread_sum += __shfl_down_sync(0xffffffffu, thread_sum, off);
        }
        if (lane == 0) sm_sum[wid] = thread_sum;

        __shared__ SampledCand sm_topk[32 * 64];
        if (lane < k_local) {
            sm_topk[wid * 64 + lane] = {w0, id0};
        }
        if (k_local > 32 && lane + 32 < k_local) {
            sm_topk[wid * 64 + 32 + lane] = {w1, id1};
        }
        __syncthreads();

        if (wid == 0) {
            const int nw = blockDim.x >> 5;
            double s = (lane < nw) ? sm_sum[lane] : 0.0;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (lane == 0) sm_sum[0] = s;

            int ptr = 0;
            for (int k = 0; k < k_local; ++k) {
                SampledCand cur = (lane < nw && ptr < k_local)
                    ? sm_topk[lane * 64 + ptr]
                    : SampledCand{-1.0f, 0x7fffffff};
                float bw = cur.weight;
                int32_t bid = cur.id;
                int blane = lane;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ow = __shfl_down_sync(0xffffffffu, bw, off);
                    const int32_t oid = __shfl_down_sync(0xffffffffu, bid, off);
                    const int ol = __shfl_down_sync(0xffffffffu, blane, off);
                    if (sv_cand_better(ow, oid, bw, bid)) {
                        bw = ow;
                        bid = oid;
                        blane = ol;
                    }
                }
                const int win_lane = __shfl_sync(0xffffffffu, blane, 0);
                if (lane == 0) {
                    out_row[k] = {bw, bid};
                }
                if (lane == win_lane) {
                    ++ptr;
                }
            }
            if (lane == 0) {
                out_summaries[gm] = {local_max, (float)sm_sum[0], 0.0f, k_local};
            }
        }
        return;
    }

    const bool has_filter = (top_p < 1.0f) || (top_k > 0);
    float tau = (top_k > 0) ? 1e-8f : ((top_p < 1.0f) ? 1e-5f : ((vocab_full > 1024) ? 1e-9f : 0.0f));
    double thread_sum = 0.0;
    for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
        float raw = sv_load_logit(row, i);
        float v = (softcap > 0.0f) ? (fast_tanhf(raw * inv_cap) * softcap) : raw;
        if (i == local_bias_idx) v += bias_val;
        if (n_dry > 0 && i >= dry_min && i <= dry_max) {
            for (int dk = 0; dk < n_dry; ++dk) {
                if (sm_dry_tok[dk] == i) {
                    v -= sm_dry_pen[dk];
                    break;
                }
            }
        }
        float w = expf((v - local_max) * inv_temp);
        thread_sum += (double)w;
        if (w > tau) {
            int pos = atomicAdd(&sm_count, 1);
            if (pos < kSampledVerifyMaxCand) {
                out_row[pos] = {w, i + vocab_offset};
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        thread_sum += __shfl_down_sync(0xffffffff, thread_sum, off);
    }
    if (lane == 0) sm_sum[wid] = thread_sum;
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        double s = (lane < nw) ? sm_sum[lane] : 0.0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffff, s, off);
        }
        if (lane == 0) sm_sum[0] = s;
    }
    __syncthreads();

    const double local_sum = sm_sum[0];
    int total_cands = sm_count;

    if (total_cands > kSampledVerifyMaxCand && has_filter) {
        const float retry_taus[6] = {1e-5f, 1e-3f, 1e-2f, 5e-2f, 0.2f, 0.5f};
        for (int r = 0; r < 6 && total_cands > kSampledVerifyMaxCand; ++r) {
            if (retry_taus[r] <= tau) continue;
            tau = retry_taus[r];
            __syncthreads();
            if (threadIdx.x == 0) sm_count = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
                float raw = sv_load_logit(row, i);
                float v = (softcap > 0.0f) ? (fast_tanhf(raw * inv_cap) * softcap) : raw;
                if (i == local_bias_idx) v += bias_val;
                if (n_dry > 0 && i >= dry_min && i <= dry_max) {
                    for (int dk = 0; dk < n_dry; ++dk) {
                        if (sm_dry_tok[dk] == i) {
                            v -= sm_dry_pen[dk];
                            break;
                        }
                    }
                }
                float w = expf((v - local_max) * inv_temp);
                if (w > tau) {
                    int pos = atomicAdd(&sm_count, 1);
                    if (pos < kSampledVerifyMaxCand) {
                        out_row[pos] = {w, i + vocab_offset};
                    }
                }
            }
            __syncthreads();
            total_cands = sm_count;
        }
    }

    if (threadIdx.x == 0) {
        if (total_cands <= kSampledVerifyMaxCand) {
            out_summaries[gm] = {local_max, (float)local_sum, tau, total_cands};
        } else {
            out_summaries[gm] = {local_max, (float)local_sum, 1.0f, 0};
        }
    }
}

void launch_sampled_verify_extract(
    const float* logits,
    SampledRowSummary* out_summaries,
    SampledCand* out_cands,
    int M, int row_base, int vocab_local, int vocab_offset, int vocab_full,
    float softcap, SampledVerifyExtractArgs args, cudaStream_t stream,
    const SparseDryEntry* dry_entries,
    const int32_t* dry_offsets)
{
    if (M <= 0) return;
    sampled_verify_extract_kernel<float><<<M, 1024, 0, stream>>>(
        logits, out_summaries, out_cands,
        M, row_base, vocab_local, vocab_offset, vocab_full, softcap, args,
        dry_entries, dry_offsets);
}

void launch_sampled_verify_extract_bf16(
    const __nv_bfloat16* logits,
    SampledRowSummary* out_summaries,
    SampledCand* out_cands,
    int M, int row_base, int vocab_local, int vocab_offset, int vocab_full,
    float softcap, SampledVerifyExtractArgs args, cudaStream_t stream,
    const SparseDryEntry* dry_entries,
    const int32_t* dry_offsets)
{
    if (M <= 0) return;
    sampled_verify_extract_kernel<__nv_bfloat16><<<M, 1024, 0, stream>>>(
        logits, out_summaries, out_cands,
        M, row_base, vocab_local, vocab_offset, vocab_full, softcap, args,
        dry_entries, dry_offsets);
}

__global__ void rollback_conv_states_batch_kernel(
    __nv_bfloat16* const* __restrict__ dst_ptrs,
    const __nv_bfloat16* const* __restrict__ src_ptrs,
    const int32_t* __restrict__ dims,
    int num_entries,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ emitted,
    int B)
{
    int entry = blockIdx.x;
    int b = blockIdx.y;
    if (entry >= num_entries || b >= B) return;
    int C = dims[entry];
    int total = 3 * C;
    int slot = slots[b];
    int idx = emitted[b] - 1;
    __nv_bfloat16* dst = dst_ptrs[entry] + (int64_t)slot * total;
    const __nv_bfloat16* src = src_ptrs[entry] + ((int64_t)slot * 8 + idx) * total;
    int total8 = total >> 3;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    for (int i = threadIdx.x; i < total8; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    for (int i = (total8 << 3) + threadIdx.x; i < total; i += blockDim.x) {
        dst[i] = src[i];
    }
}

void launch_rollback_conv_states_batch(
    __nv_bfloat16* const* d_dst_ptrs,
    const __nv_bfloat16* const* d_src_ptrs,
    const int32_t* d_dims,
    int num_entries,
    const int32_t* d_slots,
    const int32_t* d_emitted,
    int B, int max_dim, cudaStream_t stream)
{
    (void)max_dim;
    if (num_entries <= 0 || B <= 0) return;
    rollback_conv_states_batch_kernel<<<dim3(num_entries, B), 256, 0, stream>>>(
        d_dst_ptrs, d_src_ptrs, d_dims, num_entries, d_slots, d_emitted, B);
}

template <uint32_t M>
__device__ __forceinline__ uint32_t bf16x_mad_imm(uint32_t a, uint32_t c) {
    uint32_t d;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
    return d;
}

__device__ __forceinline__ uint4 bf16x_dec_lane(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
    const uint32_t e2 = e >> 8;
    uint4 o;
    o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | bf16x_mad_imm<128>(e & 0x000F000Fu, hb);
    o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | bf16x_mad_imm<8>(e & 0x00F000F0u, hb);
    o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | bf16x_mad_imm<128>(e2 & 0x000F000Fu, hb);
    o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | bf16x_mad_imm<8>(e2 & 0x00F000F0u, hb);
    return o;
}

__device__ __forceinline__ uint4 bf16x_ldg_lane(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e) {
    uint4 v;
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
        "@p ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%5];\n\t"
        "@!p ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%6];\n\t"
        "@!p ld.global.nc.L1::no_allocate.u32 %2, [%7];\n\t}"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(h), "l"(r), "l"(s), "l"(e));
    return v;
}

__device__ __forceinline__ void bf16x_mma_m16n8k16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int MT, int NT, int TC>
__global__ void __launch_bounds__(256) bf16x_lm_head_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    float* __restrict__ out,
    int M, int N, int K, int N8, int KT, size_t num_tiles, float softcap)
{
    constexpr int WARPS = 8;
    constexpr int ROWS = MT * 16;
    constexpr int ROW_ELEMS = TC * 32;
    constexpr int ROW_CH16 = TC * 4;
    constexpr int STAGE_ELEMS = ROWS * ROW_ELEMS;

    extern __shared__ __align__(128) uint16_t sm_x[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nb0 = (blockIdx.x * WARPS + warp) * NT;
    const int chunks = KT / TC;

    const uint8_t* w_exp = w + num_tiles * 256u;
    const uint32_t* w_hdr = reinterpret_cast<const uint32_t*>(w + num_tiles * 384u);
    const uint8_t* w_raw = w + bf16x_raw_offset(num_tiles);

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    auto load_x_stage = [&](int chunk_idx, int stage) {
        uint16_t* dst_stage = sm_x + stage * STAGE_ELEMS;
        const int k_base = chunk_idx * ROW_ELEMS;
        constexpr int TOTAL_CH = ROWS * ROW_CH16;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CH; idx += 256) {
            int r = idx / ROW_CH16;
            int c16 = idx % ROW_CH16;
            uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_stage + r * ROW_ELEMS + c16 * 8));
            int safe_r = (r < M) ? r : 0;
            const void* src_ptr = x + static_cast<size_t>(safe_r) * static_cast<size_t>(K) + k_base + c16 * 8;
            int src_bytes = (r < M) ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sm_addr), "l"(src_ptr), "r"(src_bytes));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (chunks <= 0) return;
    load_x_stage(0, 0);

    uint32_t cur_h[NT][TC];
    uint4 cur_v[NT][TC];

    auto prefetch_w = [&](int chunk_idx) {
        const int p0 = chunk_idx * TC;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int n8 = nb0 + nt;
            if (n8 < N8) {
                size_t row_t = static_cast<size_t>(n8) * static_cast<size_t>(KT) + static_cast<size_t>(p0);
                #pragma unroll
                for (int tc = 0; tc < TC; ++tc) {
                    size_t ti = row_t + static_cast<size_t>(tc);
                    uint32_t h = w_hdr[ti];
                    cur_h[nt][tc] = h;
                    const uint8_t* rp = w_raw + static_cast<size_t>(h & 0x7FFFFFFFu) * 512u + static_cast<size_t>(lane) * 16u;
                    const uint8_t* sp = w + ti * 256u + static_cast<size_t>(lane) * 8u;
                    const uint8_t* ep = w_exp + ti * 128u + static_cast<size_t>(lane) * 4u;
                    cur_v[nt][tc] = bf16x_ldg_lane(h, rp, sp, ep);
                }
            }
        }
    };

    prefetch_w(0);

    for (int ch = 0; ch < chunks; ++ch) {
        int cur_stage = ch & 1;
        if (ch + 1 < chunks) {
            load_x_stage(ch + 1, cur_stage ^ 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const uint16_t* sx = sm_x + cur_stage * STAGE_ELEMS;

        #pragma unroll
        for (int tc = 0; tc < TC; ++tc) {
            uint4 bv[NT];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nb0 + nt < N8) {
                    uint32_t h = cur_h[nt][tc];
                    uint4 v = cur_v[nt][tc];
                    bv[nt] = (static_cast<int32_t>(h) < 0) ? v : bf16x_dec_lane(v.x, v.y, v.z, h);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint16_t* r0 = sx + (mt * 16 + g) * ROW_ELEMS + tc * 32;
                const uint16_t* r1 = sx + (mt * 16 + g + 8) * ROW_ELEMS + tc * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0 + 2 * t);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(r1 + 2 * t);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0 + 2 * t + 8);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(r1 + 2 * t + 8);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nb0 + nt < N8) {
                        bf16x_mma_m16n8k16(acc[mt][nt], a0, a1, a2, a3, bv[nt].x, bv[nt].y);
                    }
                }
                a0 = *reinterpret_cast<const uint32_t*>(r0 + 16 + 2 * t);
                a1 = *reinterpret_cast<const uint32_t*>(r1 + 16 + 2 * t);
                a2 = *reinterpret_cast<const uint32_t*>(r0 + 16 + 2 * t + 8);
                a3 = *reinterpret_cast<const uint32_t*>(r1 + 16 + 2 * t + 8);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nb0 + nt < N8) {
                        bf16x_mma_m16n8k16(acc[mt][nt], a0, a1, a2, a3, bv[nt].z, bv[nt].w);
                    }
                }
            }
        }
        if (ch + 1 < chunks) {
            prefetch_w(ch + 1);
            __syncthreads();
        }
    }

    const bool do_cap = (softcap > 0.0f);
    const float inv_cap = do_cap ? (1.0f / softcap) : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int row0 = mt * 16 + g;
        int row1 = row0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int col0 = (nb0 + nt) * 8 + 2 * t;
            int col1 = col0 + 1;
            float v0 = do_cap ? (tanhf(acc[mt][nt][0] * inv_cap) * softcap) : acc[mt][nt][0];
            float v1 = do_cap ? (tanhf(acc[mt][nt][1] * inv_cap) * softcap) : acc[mt][nt][1];
            float v2 = do_cap ? (tanhf(acc[mt][nt][2] * inv_cap) * softcap) : acc[mt][nt][2];
            float v3 = do_cap ? (tanhf(acc[mt][nt][3] * inv_cap) * softcap) : acc[mt][nt][3];
            if (row0 < M) {
                if (col0 < N) out[static_cast<size_t>(row0) * static_cast<size_t>(N) + col0] = v0;
                if (col1 < N) out[static_cast<size_t>(row0) * static_cast<size_t>(N) + col1] = v1;
            }
            if (row1 < M) {
                if (col0 < N) out[static_cast<size_t>(row1) * static_cast<size_t>(N) + col0] = v2;
                if (col1 < N) out[static_cast<size_t>(row1) * static_cast<size_t>(N) + col1] = v3;
            }
        }
    }
}

void launch_bf16x_lm_head(
    const __nv_bfloat16* x,
    const uint8_t* w_bf16x,
    float* out_fp32,
    int M, int N, int K,
    float softcap,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M > 64) {
        for (int off = 0; off < M; off += 64) {
            int ch = (M - off < 64) ? (M - off) : 64;
            launch_bf16x_lm_head(
                x + static_cast<size_t>(off) * static_cast<size_t>(K),
                w_bf16x,
                out_fp32 + static_cast<size_t>(off) * static_cast<size_t>(N),
                ch, N, K, softcap, stream);
        }
        return;
    }
    const int N8 = (N + 7) / 8;
    const int KT = K / 32;
    const size_t num_tiles = static_cast<size_t>(N8) * static_cast<size_t>(KT);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x);

    auto run_tc = [&](auto tc_tag) {
        constexpr int TC = decltype(tc_tag)::value;
        constexpr int NT = 2;
        const int grid_x = (N8 + 8 * NT - 1) / (8 * NT);
        if (M <= 16) {
            size_t smem = 2u * 16u * TC * 64u;
            bf16x_lm_head_kernel<1, NT, TC><<<grid_x, 256, smem, stream>>>(
                x_u16, w_bf16x, out_fp32, M, N, K, N8, KT, num_tiles, softcap);
        } else if (M <= 32) {
            size_t smem = 2u * 32u * TC * 64u;
            bf16x_lm_head_kernel<2, NT, TC><<<grid_x, 256, smem, stream>>>(
                x_u16, w_bf16x, out_fp32, M, N, K, N8, KT, num_tiles, softcap);
        } else if (M <= 48) {
            size_t smem = 2u * 48u * TC * 64u;
            bf16x_lm_head_kernel<3, NT, TC><<<grid_x, 256, smem, stream>>>(
                x_u16, w_bf16x, out_fp32, M, N, K, N8, KT, num_tiles, softcap);
        } else {
            size_t smem = 2u * 64u * TC * 64u;
            bf16x_lm_head_kernel<4, NT, TC><<<grid_x, 256, smem, stream>>>(
                x_u16, w_bf16x, out_fp32, M, N, K, N8, KT, num_tiles, softcap);
        }
    };

    if ((KT & 3) == 0) {
        run_tc(std::integral_constant<int, 4>{});
    } else {
        run_tc(std::integral_constant<int, 1>{});
    }
}

__device__ __forceinline__ double gpu_bv_next_u01(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ double gpu_bv_lookup_p(const double* probs, const int32_t* ids, int n, int32_t tok) {
    for (int i = 0; i < n; ++i) {
        if (ids[i] == tok) return probs[i];
    }
    return 0.0;
}

__device__ __forceinline__ double gpu_bv_lookup_q(const DraftTokenDist& q, double q_inv_sum, int32_t tok) {
    int cnt = (q.count > 16) ? 16 : q.count;
    for (int i = 0; i < cnt; ++i) {
        if (q.ids[i] == tok) return static_cast<double>(q.probs[i]) * q_inv_sum;
    }
    return 0.0;
}

__device__ __forceinline__ int32_t gpu_bv_sample_dist(const double* probs, const int32_t* ids, int n, uint64_t& rng) {
    if (n <= 0) return 0;
    double u = gpu_bv_next_u01(rng);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += probs[i];
        if (u < acc) return ids[i];
    }
    return ids[n - 1];
}

__global__ void gpu_block_verify_kernel(
    const SampledRowSummary* __restrict__ summaries,
    const SampledCand* __restrict__ cands,
    const DraftTokenDist* __restrict__ draft_dists,
    const int32_t* __restrict__ verify_tokens,
    SpecVerifyResult* __restrict__ out_results,
    int B, int L,
    GpuBlockVerifyParams params)
{
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    if (b >= B) return;
    const int num_draft = L - 1;
    const float temp = params.temps[b];
    const float top_p = params.top_ps[b];
    const int top_k = params.top_ks[b];
    if (temp <= 0.0f || top_k < 0 || top_k > 64 || num_draft <= 0 || num_draft > 7) {
        if (lane == 0) out_results[b] = {-1, 0};
        return;
    }

    __shared__ double sm_p_w[8][64];
    __shared__ int32_t sm_p_id[8][64];
    __shared__ int32_t sm_p_n[8];
    __shared__ int32_t sm_ok;
    if (lane == 0) sm_ok = 1;
    __syncwarp();

    for (int r = 0; r <= num_draft; ++r) {
        if (!sm_ok) break;
        const int gm = b * L + r;
        const SampledRowSummary s = summaries[gm];
        const int need = (top_k > 0) ? ((top_k < params.vocab_size) ? top_k : params.vocab_size) : s.count;
        if (s.count <= 0 || s.count > kSampledVerifyMaxCand || need <= 0 || need > 64 || s.count < need ||
            !isfinite(s.local_max) || !isfinite(s.local_sum) || s.local_sum <= 0.0f) {
            if (lane == 0) sm_ok = 0;
            __syncwarp();
            break;
        }
        const SampledCand* row_cands = cands + static_cast<size_t>(gm) * static_cast<size_t>(kSampledVerifyMaxCand);
        uint32_t used_mask = 0u;
        for (int k = 0; k < need; ++k) {
            float best_w = -1.0f;
            int32_t best_id = 0x7fffffff;
            int best_slot = -1;
            for (int slot = 0; slot < 16; ++slot) {
                int idx = lane + slot * 32;
                if (idx >= s.count) break;
                if ((used_mask & (1u << slot)) != 0u) continue;
                SampledCand c = row_cands[idx];
                if (c.weight > best_w || (c.weight == best_w && c.id < best_id)) {
                    best_w = c.weight;
                    best_id = c.id;
                    best_slot = slot;
                }
            }
            float w_red = best_w;
            int32_t id_red = best_id;
            int src_lane = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ow = __shfl_down_sync(0xffffffffu, w_red, off);
                int32_t oid = __shfl_down_sync(0xffffffffu, id_red, off);
                int ol = __shfl_down_sync(0xffffffffu, src_lane, off);
                if (ow > w_red || (ow == w_red && oid < id_red)) {
                    w_red = ow;
                    id_red = oid;
                    src_lane = ol;
                }
            }
            int win_lane = __shfl_sync(0xffffffffu, src_lane, 0);
            float win_w = __shfl_sync(0xffffffffu, w_red, 0);
            int32_t win_id = __shfl_sync(0xffffffffu, id_red, 0);
            if (lane == win_lane && best_slot >= 0) {
                used_mask |= (1u << best_slot);
            }
            if (lane == 0) {
                sm_p_w[r][k] = static_cast<double>(win_w);
                sm_p_id[r][k] = win_id;
            }
        }
        __syncwarp();
        if (lane == 0) {
            if (top_k > 0) {
                if (need < params.vocab_size && s.u_bound > 0.0f && sm_p_w[r][need - 1] <= static_cast<double>(s.u_bound)) {
                    sm_ok = 0;
                } else {
                    double topk_sum = 0.0;
                    for (int k = 0; k < need; ++k) topk_sum += sm_p_w[r][k];
                    if (topk_sum <= 0.0) {
                        sm_ok = 0;
                    } else {
                        int cut = need;
                        if (top_p < 1.0f) {
                            cut = 1;
                            if (top_p > 0.0f) {
                                double cum = 0.0;
                                cut = need;
                                for (int k = 0; k < need; ++k) {
                                    cum += sm_p_w[r][k] / topk_sum;
                                    if (fabs(cum - static_cast<double>(top_p)) <= 1e-5) {
                                        sm_ok = 0;
                                        break;
                                    }
                                    if (cum > static_cast<double>(top_p)) {
                                        cut = k + 1;
                                        break;
                                    }
                                }
                            }
                        }
                        if (sm_ok) {
                            double sum = 0.0;
                            for (int k = 0; k < cut; ++k) sum += sm_p_w[r][k];
                            if (sum <= 0.0) {
                                sm_ok = 0;
                            } else {
                                double inv_sum = 1.0 / sum;
                                for (int k = 0; k < cut; ++k) sm_p_w[r][k] *= inv_sum;
                                sm_p_n[r] = cut;
                            }
                        }
                    }
                }
            } else {
                double total_sum = static_cast<double>(s.local_sum);
                if (top_p >= 1.0f) {
                    if (s.u_bound > 0.0f || need < params.vocab_size) {
                        sm_ok = 0;
                    } else {
                        double inv_sum = 1.0 / total_sum;
                        for (int k = 0; k < need; ++k) sm_p_w[r][k] *= inv_sum;
                        sm_p_n[r] = need;
                    }
                } else {
                    int cut = -1;
                    if (top_p <= 0.0f) {
                        cut = 1;
                    } else {
                        double cum = 0.0;
                        for (int k = 0; k < need; ++k) {
                            cum += sm_p_w[r][k] / total_sum;
                            if (fabs(cum - static_cast<double>(top_p)) <= 1e-5) {
                                sm_ok = 0;
                                break;
                            }
                            if (cum > static_cast<double>(top_p)) {
                                cut = k + 1;
                                break;
                            }
                        }
                    }
                    if (sm_ok) {
                        if (cut <= 0 || sm_p_w[r][cut - 1] <= static_cast<double>(s.u_bound)) {
                            sm_ok = 0;
                        } else {
                            double sum = 0.0;
                            for (int k = 0; k < cut; ++k) sum += sm_p_w[r][k];
                            if (sum <= 0.0) {
                                sm_ok = 0;
                            } else {
                                double inv_sum = 1.0 / sum;
                                for (int k = 0; k < cut; ++k) sm_p_w[r][k] *= inv_sum;
                                sm_p_n[r] = cut;
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
    }

    if (lane != 0) return;
    if (!sm_ok) {
        out_results[b] = {-1, 0};
        return;
    }

    const int32_t* drafts = verify_tokens + b * L + 1;
    const DraftTokenDist* q_seq = draft_dists + b * params.draft_stride;
    double q_inv[8];
    for (int i = 0; i < num_draft; ++i) {
        int cnt = (q_seq[i].count > 16) ? 16 : q_seq[i].count;
        double qs = 0.0;
        for (int k = 0; k < cnt; ++k) {
            if (q_seq[i].probs[k] > 0.0f) qs += static_cast<double>(q_seq[i].probs[k]);
        }
        q_inv[i] = (qs > 0.0) ? (1.0 / qs) : 0.0;
    }

    double c[8];
    c[0] = 1.0;
    for (int i = 0; i < num_draft; ++i) {
        if (c[i] <= 0.0) {
            c[i + 1] = 0.0;
            continue;
        }
        double px = gpu_bv_lookup_p(sm_p_w[i], sm_p_id[i], sm_p_n[i], drafts[i]);
        double qx = gpu_bv_lookup_q(q_seq[i], q_inv[i], drafts[i]);
        if (qx > 0.0 && px > 0.0) {
            double v = c[i] * (px / qx);
            c[i + 1] = (v < 1.0) ? v : 1.0;
        } else {
            c[i + 1] = 0.0;
        }
    }

    uint64_t rng = params.seeds[b];
    if (gpu_bv_next_u01(rng) < c[num_draft]) {
        int32_t tok = gpu_bv_sample_dist(sm_p_w[num_draft], sm_p_id[num_draft], sm_p_n[num_draft], rng);
        out_results[b] = {num_draft, tok};
        return;
    }

    double res_w[64];
    int32_t res_id[64];
    for (int j = num_draft - 1; j >= 1; --j) {
        double cj = c[j];
        if (cj <= 0.0) continue;
        double d_j = 0.0;
        int qcnt = (q_seq[j].count > 16) ? 16 : q_seq[j].count;
        for (int k = 0; k < qcnt; ++k) {
            double qp = static_cast<double>(q_seq[j].probs[k]) * q_inv[j];
            if (qp <= 0.0) continue;
            double diff = qp - cj * gpu_bv_lookup_p(sm_p_w[j], sm_p_id[j], sm_p_n[j], q_seq[j].ids[k]);
            if (diff > 0.0) d_j += diff;
        }
        int rn = 0;
        double t_j = 0.0;
        for (int k = 0; k < sm_p_n[j]; ++k) {
            double w = cj * sm_p_w[j][k] - gpu_bv_lookup_q(q_seq[j], q_inv[j], sm_p_id[j][k]);
            if (w > 0.0) {
                res_w[rn] = w;
                res_id[rn] = sm_p_id[j][k];
                t_j += w;
                ++rn;
            }
        }
        if (d_j > 0.0 && t_j > 0.0) {
            double alpha_j = (t_j < d_j) ? (t_j / d_j) : 1.0;
            if (gpu_bv_next_u01(rng) < alpha_j) {
                double inv_t = 1.0 / t_j;
                for (int k = 0; k < rn; ++k) res_w[k] *= inv_t;
                int acc = j;
                int32_t tok = gpu_bv_sample_dist(res_w, res_id, rn, rng);
                while (acc < num_draft && tok == drafts[acc]) {
                    ++acc;
                    tok = gpu_bv_sample_dist(sm_p_w[acc], sm_p_id[acc], sm_p_n[acc], rng);
                }
                out_results[b] = {acc, tok};
                return;
            }
        }
    }

    int rn = 0;
    double res_sum = 0.0;
    for (int k = 0; k < sm_p_n[0]; ++k) {
        double w = sm_p_w[0][k] - gpu_bv_lookup_q(q_seq[0], q_inv[0], sm_p_id[0][k]);
        if (w > 0.0) {
            res_w[rn] = w;
            res_id[rn] = sm_p_id[0][k];
            res_sum += w;
            ++rn;
        }
    }
    int acc = 0;
    int32_t tok = 0;
    if (res_sum > 0.0) {
        double inv_s = 1.0 / res_sum;
        for (int k = 0; k < rn; ++k) res_w[k] *= inv_s;
        tok = gpu_bv_sample_dist(res_w, res_id, rn, rng);
    } else {
        tok = gpu_bv_sample_dist(sm_p_w[0], sm_p_id[0], sm_p_n[0], rng);
    }
    while (acc < num_draft && tok == drafts[acc]) {
        ++acc;
        tok = gpu_bv_sample_dist(sm_p_w[acc], sm_p_id[acc], sm_p_n[acc], rng);
    }
    out_results[b] = {acc, tok};
}

void launch_gpu_block_verify(
    const SampledRowSummary* summaries,
    const SampledCand* cands,
    const DraftTokenDist* draft_dists,
    const int32_t* verify_tokens,
    SpecVerifyResult* out_results,
    int B, int L,
    GpuBlockVerifyParams params,
    cudaStream_t stream)
{
    if (B <= 0 || L <= 1) return;
    gpu_block_verify_kernel<<<B, 32, 0, stream>>>(
        summaries, cands, draft_dists, verify_tokens, out_results, B, L, params);
}

static constexpr float kNvfp4ScaleBoost = 128.0f;
static constexpr float kNvfp4InvScaleBoost = 1.0f / 128.0f;

__device__ __forceinline__ float2 nvfp4_byte_to_f32x2(uint8_t byte_val) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    return __half22float2(__half2(hr));
}

__device__ __forceinline__ uint32_t nvfp4_byte_to_bf16x2_scaled(uint8_t byte_val, float sc) {
    float2 f2 = nvfp4_byte_to_f32x2(byte_val);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__global__ void quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scale,
    int N, int K)
{
    int K_s = K >> 4;
    int n = blockIdx.x;
    int blk = blockIdx.y * blockDim.x + threadIdx.x;
    if (n >= N || blk >= K_s) return;

    const uint4* row4 = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(n) * K + blk * 16);
    uint4 r0 = row4[0];
    uint4 r1 = row4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(p0[i]);
        float2 f1 = __bfloat1622float2(p1[i]);
        vals[2 * i + 0] = f0.x;
        vals[2 * i + 1] = f0.y;
        vals[8 + 2 * i + 0] = f1.x;
        vals[8 + 2 * i + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    uint8_t s_u8 = 0;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        float sc = fminf(448.0f, bmax * (kNvfp4ScaleBoost / 6.0f));
        s_u8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3));
        if (s_u8 == 0 && bmax > 1e-7f) s_u8 = 1;
        float s_real = e4m3_to_f32(s_u8) * kNvfp4InvScaleBoost;
        if (s_real > 0.0f) inv_s = 1.0f / s_real;
    }
    dst_scale[static_cast<int64_t>(n) * K_s + blk] = s_u8;
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * p] * inv_s, vals[2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        uint32_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * p] * inv_s, vals[8 + 2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w0 |= (b0 << (p * 8));
        w1 |= (b1 << (p * 8));
    }
    uint8_t* dst_u8 = dst_fp4 + static_cast<int64_t>(n) * (K >> 1) + blk * 8;
    *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
}

void launch_quantize_bf16_to_nvfp4(
    const __nv_bfloat16* src,
    uint8_t* dst_fp4,
    uint8_t* dst_scale,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    int K_s = K >> 4;
    quantize_bf16_to_nvfp4_kernel<<<dim3(N, (K_s + 127) / 128), 128, 0, stream>>>(
        src, dst_fp4, dst_scale, N, K);
}

template <int M_CONST, int WARPS_PER_BLK>
__global__ void nvfp4_w4a16_small_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int N, int K,
    const __nv_bfloat16* __restrict__ sconv_w = nullptr,
    __nv_bfloat16* __restrict__ sconv_state = nullptr)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * WARPS_PER_BLK + wid;
    if (n >= N) return;

    int K_s = K >> 4;
    const uint8_t* w_row = W_fp4 + static_cast<int64_t>(n) * (K >> 1);
    const uint8_t* sc_row = W_scale + static_cast<int64_t>(n) * K_s;

    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K_s; blk += 32) {
        uint2 w8 = (N <= 8192) ? __ldg(reinterpret_cast<const uint2*>(w_row + blk * 8))
                               : __ldcs(reinterpret_cast<const uint2*>(w_row + blk * 8));
        float sc = e4m3_to_f32(sc_row[blk]);
        __nv_bfloat162 wb[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            wb[p]     = e2m1x2_to_bf16x2((w8.x >> (p * 8)) & 0xFFu);
            wb[4 + p] = e2m1x2_to_bf16x2((w8.y >> (p * 8)) & 0xFFu);
        }
        int k_off = blk * 16;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + k_off);
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            __nv_bfloat162 s2 = __hmul2(wb[0], p0[0]);
            #pragma unroll
            for (int i = 1; i < 4; ++i) {
                s2 = __hfma2(wb[i], p0[i], s2);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s2 = __hfma2(wb[4 + i], p1[i], s2);
            }
            float2 sf = __bfloat1622float2(s2);
            acc[m] = fmaf(sf.x + sf.y, sc, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
        }
    }

    if (lane == 0) {
        if constexpr (M_CONST == 1) {
            float v = acc[0] * kNvfp4InvScaleBoost;
            if (sconv_w) {
                float xt = __bfloat162float(__float2bfloat16(v));
                float w0 = __bfloat162float(sconv_w[n * 4 + 0]);
                float w1 = __bfloat162float(sconv_w[n * 4 + 1]);
                float w2 = __bfloat162float(sconv_w[n * 4 + 2]);
                float w3 = __bfloat162float(sconv_w[n * 4 + 3]);
                float s0 = __bfloat162float(sconv_state[0 * N + n]);
                float s1 = __bfloat162float(sconv_state[1 * N + n]);
                float s2 = __bfloat162float(sconv_state[2 * N + n]);
                float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
                if (Y_bf16) Y_bf16[n] = __float2bfloat16(y);
                if (Y_fp32) Y_fp32[n] = y;
                sconv_state[0 * N + n] = __float2bfloat16(s1);
                sconv_state[1 * N + n] = __float2bfloat16(s2);
                sconv_state[2 * N + n] = __float2bfloat16(xt);
            } else {
                if (Y_fp32) Y_fp32[n] = v;
                if (Y_bf16) Y_bf16[n] = __float2bfloat16(v);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                float v = acc[m] * kNvfp4InvScaleBoost;
                if (Y_fp32) Y_fp32[static_cast<int64_t>(m) * N + n] = v;
                if (Y_bf16) Y_bf16[static_cast<int64_t>(m) * N + n] = __float2bfloat16(v);
            }
        }
    }
}

// Single-pass M=9..16 W4A16 GEMM (reads W_fp4 ONCE for all M<=16 rows, full SM saturation, zero local-mem spills)
template <int M_CAP, int WARPS_PER_BLK>
__global__ void nvfp4_w4a16_med_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int M, int N, int K)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * WARPS_PER_BLK + wid;
    int m0 = blockIdx.y * M_CAP;
    if (n >= N || m0 >= M) return;
    int m_cnt = (M - m0 < M_CAP) ? (M - m0) : M_CAP;

    int K_s = K >> 4;
    const uint8_t* w_row = W_fp4 + static_cast<int64_t>(n) * (K >> 1);
    const uint8_t* sc_row = W_scale + static_cast<int64_t>(n) * K_s;

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K_s; blk += 32) {
        uint2 w8 = __ldcs(reinterpret_cast<const uint2*>(w_row + blk * 8));
        float sc = e4m3_to_f32(sc_row[blk]);
        __nv_bfloat162 wb[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            wb[p]     = e2m1x2_to_bf16x2((w8.x >> (p * 8)) & 0xFFu);
            wb[4 + p] = e2m1x2_to_bf16x2((w8.y >> (p * 8)) & 0xFFu);
        }
        int k_off = blk * 16;
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < m_cnt) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * K + k_off);
                uint4 x0 = __ldg(&xp[0]);
                uint4 x1 = __ldg(&xp[1]);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                __nv_bfloat162 s2 = __hmul2(wb[0], p0[0]);
                #pragma unroll
                for (int i = 1; i < 4; ++i) s2 = __hfma2(wb[i], p0[i], s2);
                #pragma unroll
                for (int i = 0; i < 4; ++i) s2 = __hfma2(wb[4 + i], p1[i], s2);
                float2 sf = __bfloat1622float2(s2);
                acc[m] = fmaf(sf.x + sf.y, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < m_cnt) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < m_cnt) {
                float v = acc[m] * kNvfp4InvScaleBoost;
                if (Y_fp32) Y_fp32[static_cast<int64_t>(m0 + m) * N + n] = v;
                if (Y_bf16) Y_bf16[static_cast<int64_t>(m0 + m) * N + n] = __float2bfloat16(v);
            }
        }
    }
}

template <int MT, int NT>
__global__ void __launch_bounds__(256) nvfp4_w4a16_tc_gemm_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int M, int N, int K)
{
    constexpr int TC = 4;
    constexpr int ROW_ELEMS = TC * 32;
    constexpr int ROW_STRIDE = ROW_ELEMS + 8;
    __shared__ uint16_t sx[MT * 16 * ROW_STRIDE];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int m_base = blockIdx.y * (MT * 16);
    const int nb0 = blockIdx.x * (8 * NT) + wid * NT;
    const int N8 = (N + 7) >> 3;
    const int KT = K >> 5;
    const int K_half = K >> 1;
    const int K_s = K >> 4;

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    for (int kt0 = 0; kt0 < KT; kt0 += TC) {
        const int cur_tc = (kt0 + TC <= KT) ? TC : (KT - kt0);
        const int total_vecs = (MT * 16) * (cur_tc * 4);
        const int vecs_per_row = cur_tc * 4;
        for (int idx = tid; idx < total_vecs; idx += 256) {
            int r = idx / vecs_per_row;
            int c8 = (idx - r * vecs_per_row) * 8;
            int gm = m_base + r;
            uint4 v = (gm < M) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + kt0 * 32 + c8)
                               : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sx + r * ROW_STRIDE + c8) = v;
        }
        __syncthreads();

        for (int tc = 0; tc < cur_tc; ++tc) {
            int kt = kt0 + tc;
            uint32_t b0[NT], b1[NT], b2[NT], b3[NT];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n_row = (nb0 + nt) * 8 + g;
                if (n_row < N) {
                    const uint8_t* wptr = W_fp4 + static_cast<int64_t>(n_row) * K_half + kt * 16;
                    const uint8_t* sptr = W_scale + static_cast<int64_t>(n_row) * K_s + kt * 2;
                    float sc0 = e4m3_to_f32(sptr[0]);
                    float sc1 = e4m3_to_f32(sptr[1]);
                    b0[nt] = nvfp4_byte_to_bf16x2_scaled(wptr[t], sc0);
                    b1[nt] = nvfp4_byte_to_bf16x2_scaled(wptr[4 + t], sc0);
                    b2[nt] = nvfp4_byte_to_bf16x2_scaled(wptr[8 + t], sc1);
                    b3[nt] = nvfp4_byte_to_bf16x2_scaled(wptr[12 + t], sc1);
                } else {
                    b0[nt] = 0; b1[nt] = 0; b2[nt] = 0; b3[nt] = 0;
                }
            }

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint16_t* r0 = sx + (mt * 16 + g) * ROW_STRIDE + tc * 32;
                const uint16_t* r1 = sx + (mt * 16 + g + 8) * ROW_STRIDE + tc * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0 + 2 * t);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(r1 + 2 * t);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0 + 2 * t + 8);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(r1 + 2 * t + 8);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nb0 + nt < N8) {
                        bf16x_mma_m16n8k16(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt]);
                    }
                }
                a0 = *reinterpret_cast<const uint32_t*>(r0 + 16 + 2 * t);
                a1 = *reinterpret_cast<const uint32_t*>(r1 + 16 + 2 * t);
                a2 = *reinterpret_cast<const uint32_t*>(r0 + 16 + 2 * t + 8);
                a3 = *reinterpret_cast<const uint32_t*>(r1 + 16 + 2 * t + 8);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nb0 + nt < N8) {
                        bf16x_mma_m16n8k16(acc[mt][nt], a0, a1, a2, a3, b2[nt], b3[nt]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int row0 = m_base + mt * 16 + g;
        int row1 = row0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int col0 = (nb0 + nt) * 8 + 2 * t;
            int col1 = col0 + 1;
            if (row0 < M) {
                if (col0 < N) {
                    float v = acc[mt][nt][0] * kNvfp4InvScaleBoost;
                    if (Y_fp32) Y_fp32[static_cast<size_t>(row0) * N + col0] = v;
                    if (Y_bf16) Y_bf16[static_cast<size_t>(row0) * N + col0] = __float2bfloat16(v);
                }
                if (col1 < N) {
                    float v = acc[mt][nt][1] * kNvfp4InvScaleBoost;
                    if (Y_fp32) Y_fp32[static_cast<size_t>(row0) * N + col1] = v;
                    if (Y_bf16) Y_bf16[static_cast<size_t>(row0) * N + col1] = __float2bfloat16(v);
                }
            }
            if (row1 < M) {
                if (col0 < N) {
                    float v = acc[mt][nt][2] * kNvfp4InvScaleBoost;
                    if (Y_fp32) Y_fp32[static_cast<size_t>(row1) * N + col0] = v;
                    if (Y_bf16) Y_bf16[static_cast<size_t>(row1) * N + col0] = __float2bfloat16(v);
                }
                if (col1 < N) {
                    float v = acc[mt][nt][3] * kNvfp4InvScaleBoost;
                    if (Y_fp32) Y_fp32[static_cast<size_t>(row1) * N + col1] = v;
                    if (Y_bf16) Y_bf16[static_cast<size_t>(row1) * N + col1] = __float2bfloat16(v);
                }
            }
        }
    }
}

template <int BM, int BN = 128, int NTHREADS = 256>
__global__ void __launch_bounds__(NTHREADS, 2) nvfp4_w4a4_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int M, int N, int K)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int NWARPS = NTHREADS / 32;
    constexpr int WM = BM / 32;
    constexpr int WN = NWARPS / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int NI_TILES = WARP_N / 8;
    static_assert(NI_TILES >= 4 && (NI_TILES % 4) == 0, "NI_TILES must be a positive multiple of 4");

    const int m_base = blockIdx.y * BM;
    const int n_base = blockIdx.x * BN;
    if (m_base >= M || n_base >= N) return;

    __shared__ __align__(128) uint8_t sm_a[2][BM][80];
    __shared__ __align__(128) uint8_t sm_b[2][BN][80];
    __shared__ uint32_t sm_sfa[2][BM][2];
    __shared__ uint32_t sm_sfb[2][BN][2];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = wid / WN;
    const int wn = wid % WN;
    const int m_off = wm * 32;
    const int n_off = wn * WARP_N;

    const int K_bytes = K >> 1;
    const int K_s = K >> 4;
    const int num_k = K >> 7;

    auto issue_b = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BN * 4; idx += NTHREADS) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < N && bcol < K_bytes) {
                cp_async_cg_16(&sm_b[st][r][c4 << 4], W_fp4 + static_cast<int64_t>(row) * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int r = tid; r < BN; r += NTHREADS) {
            int row = n_base + r;
            if (row < N) {
                cp_async_ca_8(&sm_sfb[st][r][0], W_scale + static_cast<int64_t>(row) * K_s + k_s);
            } else {
                sm_sfb[st][r][0] = 0u;
                sm_sfb[st][r][1] = 0u;
            }
        }
        cp_async_commit();
    };

    auto quant_a = [&](int st, int k_base) {
        #pragma unroll
        for (int gidx = tid; gidx < BM * 8; gidx += NTHREADS) {
            int r = gidx >> 3;
            int g16 = gidx & 7;
            int gm = m_base + r;
            uint8_t* dst_s = reinterpret_cast<uint8_t*>(&sm_sfa[st][r][0]);
            if (gm < M) {
                const __nv_bfloat16* xptr = X + static_cast<size_t>(gm) * K + k_base + (g16 << 4);
                uint4 v0 = *reinterpret_cast<const uint4*>(xptr);
                uint4 v1 = *reinterpret_cast<const uint4*>(xptr + 8);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
                float f[16];
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 a = __bfloat1622float2(p0[i]);
                    float2 b = __bfloat1622float2(p1[i]);
                    f[i * 2 + 0] = a.x; f[i * 2 + 1] = a.y;
                    f[8 + i * 2 + 0] = b.x; f[8 + i * 2 + 1] = b.y;
                    amax = fmaxf(amax, fmaxf(fabsf(a.x), fabsf(a.y)));
                    amax = fmaxf(amax, fmaxf(fabsf(b.x), fabsf(b.y)));
                }
                uint8_t s_u8 = 0;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    float sc = fminf(448.0f, amax * (1.0f / 6.0f));
                    s_u8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3));
                    if (s_u8 == 0 && amax > 1e-6f) s_u8 = 1;
                    float s_real = e4m3_to_f32(s_u8);
                    if (s_real > 0.0f) inv_s = 1.0f / s_real;
                }
                uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(f[0] * inv_s, f[1] * inv_s), __NV_E2M1, cudaRoundNearest));
                uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(f[2] * inv_s, f[3] * inv_s), __NV_E2M1, cudaRoundNearest));
                uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(f[4] * inv_s, f[5] * inv_s), __NV_E2M1, cudaRoundNearest));
                uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(f[6] * inv_s, f[7] * inv_s), __NV_E2M1, cudaRoundNearest));
                uint8_t b4 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(f[8] * inv_s, f[9] * inv_s), __NV_E2M1, cudaRoundNearest));
                uint8_t b5 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(f[10] * inv_s, f[11] * inv_s), __NV_E2M1, cudaRoundNearest));
                uint8_t b6 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(f[12] * inv_s, f[13] * inv_s), __NV_E2M1, cudaRoundNearest));
                uint8_t b7 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(f[14] * inv_s, f[15] * inv_s), __NV_E2M1, cudaRoundNearest));
                uint32_t w0 = uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
                uint32_t w1 = uint32_t(b4) | (uint32_t(b5) << 8) | (uint32_t(b6) << 16) | (uint32_t(b7) << 24);
                *reinterpret_cast<uint2*>(&sm_a[st][r][g16 << 3]) = make_uint2(w0, w1);
                dst_s[g16] = s_u8;
            } else {
                *reinterpret_cast<uint2*>(&sm_a[st][r][g16 << 3]) = make_uint2(0u, 0u);
                dst_s[g16] = 0u;
            }
        }
    };

    float acc[2][NI_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NI_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_b(0, 0, 0);
    quant_a(0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_b(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa = sm_sfa[cur_st][m_off + t * 8 + g][k_step];
            int mat = lane >> 3;
            int sub_r = lane & 7;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac = byte_off + ((mat >= 2) ? 16 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm_a[cur_st][ar][ac]);
            }
            #pragma unroll
            for (int ng = 0; ng < NI_TILES / 4; ++ng) {
                uint32_t sfb = sm_sfb[cur_st][n_off + ng * 32 + t * 8 + g][k_step];
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc = byte_off + ((mat & 1) << 4);
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bc]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bc]);

                mma_nvfp4_m16n8k64<0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);

                mma_nvfp4_m16n8k64<1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa, sfb);
            }
        }
        if (kt + 1 < num_k) {
            quant_a(cur_st ^ 1, (kt + 1) * 128);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int row0 = m_base + m_off + mi * 16 + g;
        int row1 = row0 + 8;
        #pragma unroll
        for (int ni = 0; ni < NI_TILES; ++ni) {
            int col0 = n_base + n_off + ni * 8 + 2 * t;
            int col1 = col0 + 1;
            if (row0 < M) {
                if (col0 < N) {
                    float v = acc[mi][ni][0] * kNvfp4InvScaleBoost;
                    if (Y_fp32) Y_fp32[static_cast<size_t>(row0) * N + col0] = v;
                    if (Y_bf16) Y_bf16[static_cast<size_t>(row0) * N + col0] = __float2bfloat16(v);
                }
                if (col1 < N) {
                    float v = acc[mi][ni][1] * kNvfp4InvScaleBoost;
                    if (Y_fp32) Y_fp32[static_cast<size_t>(row0) * N + col1] = v;
                    if (Y_bf16) Y_bf16[static_cast<size_t>(row0) * N + col1] = __float2bfloat16(v);
                }
            }
            if (row1 < M) {
                if (col0 < N) {
                    float v = acc[mi][ni][2] * kNvfp4InvScaleBoost;
                    if (Y_fp32) Y_fp32[static_cast<size_t>(row1) * N + col0] = v;
                    if (Y_bf16) Y_bf16[static_cast<size_t>(row1) * N + col0] = __float2bfloat16(v);
                }
                if (col1 < N) {
                    float v = acc[mi][ni][3] * kNvfp4InvScaleBoost;
                    if (Y_fp32) Y_fp32[static_cast<size_t>(row1) * N + col1] = v;
                    if (Y_bf16) Y_bf16[static_cast<size_t>(row1) * N + col1] = __float2bfloat16(v);
                }
            }
        }
    }
#endif
}

template <int BM, int BN, int NTHREADS, int WM_CFG>
__global__ void __launch_bounds__(NTHREADS, 2) nvfp4_w4a4_tc_gemm_prequant_kernel(
    const uint8_t* __restrict__ X_fp4,
    const uint8_t* __restrict__ X_scale,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int M, int N, int K)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int NWARPS = NTHREADS / 32;
    constexpr int WM = WM_CFG;
    constexpr int WN = NWARPS / WM;
    constexpr int WARP_M = BM / WM;
    constexpr int MI_TILES = WARP_M / 16;
    constexpr int WARP_N = BN / WN;
    constexpr int NI_TILES = WARP_N / 8;
    static_assert(MI_TILES >= 2 && MI_TILES <= 3, "MI_TILES must be 2 or 3");
    static_assert(NI_TILES >= 4 && (NI_TILES % 4) == 0, "NI_TILES must be a positive multiple of 4");

    const int m_base = blockIdx.y * BM;
    const int n_base = blockIdx.x * BN;
    if (m_base >= M || n_base >= N) return;

    __shared__ __align__(128) uint8_t sm_a[2][BM][80];
    __shared__ __align__(128) uint8_t sm_b[2][BN][80];
    __shared__ uint32_t sm_sfa[2][BM][2];
    __shared__ uint32_t sm_sfb[2][BN][2];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = wid / WN;
    const int wn = wid % WN;
    const int m_off = wm * WARP_M;
    const int n_off = wn * WARP_N;

    const int K_bytes = K >> 1;
    const int K_s = K >> 4;
    const int num_k = K >> 7;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += NTHREADS) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int gm = m_base + r;
            int bcol = k_byte + (c4 << 4);
            if (gm < M && bcol < K_bytes) {
                cp_async_cg_16(&sm_a[st][r][c4 << 4], X_fp4 + static_cast<int64_t>(gm) * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * 4; idx += NTHREADS) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < N && bcol < K_bytes) {
                cp_async_cg_16(&sm_b[st][r][c4 << 4], W_fp4 + static_cast<int64_t>(row) * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int r = tid; r < BM; r += NTHREADS) {
            int gm = m_base + r;
            if (gm < M) {
                cp_async_ca_8(&sm_sfa[st][r][0], X_scale + static_cast<int64_t>(gm) * K_s + k_s);
            } else {
                sm_sfa[st][r][0] = 0u;
                sm_sfa[st][r][1] = 0u;
            }
        }
        #pragma unroll
        for (int r = tid; r < BN; r += NTHREADS) {
            int row = n_base + r;
            if (row < N) {
                cp_async_ca_8(&sm_sfb[st][r][0], W_scale + static_cast<int64_t>(row) * K_s + k_s);
            } else {
                sm_sfb[st][r][0] = 0u;
                sm_sfb[st][r][1] = 0u;
            }
        }
        cp_async_commit();
    };

    float acc[MI_TILES][NI_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < MI_TILES; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NI_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0, 0, 0);

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa0 = sm_sfa[cur_st][m_off + t * 8 + g][k_step];
            uint32_t sfa1 = 0u;
            if constexpr (MI_TILES == 3) {
                int r_sfa1 = m_off + 32 + t * 8 + g;
                sfa1 = sm_sfa[cur_st][r_sfa1 < BM ? r_sfa1 : (BM - 1)][k_step];
            }
            int mat = lane >> 3;
            int sub_r = lane & 7;
            uint32_t a_reg[MI_TILES][4];
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                int ar = m_off + mi * 16 + ((mat & 1) << 3) + sub_r;
                int ac = byte_off + ((mat >= 2) ? 16 : 0);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm_a[cur_st][ar][ac]);
            }
            #pragma unroll
            for (int ng = 0; ng < NI_TILES / 4; ++ng) {
                uint32_t sfb = sm_sfb[cur_st][n_off + ng * 32 + t * 8 + g][k_step];
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc = byte_off + ((mat & 1) << 4);
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bc]);
                ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bc]);

                mma_nvfp4_m16n8k64<0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa0, sfb);
                mma_nvfp4_m16n8k64<0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa0, sfb);
                mma_nvfp4_m16n8k64<0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa0, sfb);
                mma_nvfp4_m16n8k64<0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                         a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa0, sfb);

                mma_nvfp4_m16n8k64<1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa0, sfb);
                mma_nvfp4_m16n8k64<1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa0, sfb);
                mma_nvfp4_m16n8k64<1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa0, sfb);
                mma_nvfp4_m16n8k64<1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
                                         a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_3, b1_3, sfa0, sfb);

                if constexpr (MI_TILES == 3) {
                    mma_nvfp4_m16n8k64<0, 0>(acc[2][ng * 4 + 0][0], acc[2][ng * 4 + 0][1], acc[2][ng * 4 + 0][2], acc[2][ng * 4 + 0][3],
                                             a_reg[2][0], a_reg[2][1], a_reg[2][2], a_reg[2][3], b0_0, b1_0, sfa1, sfb);
                    mma_nvfp4_m16n8k64<0, 1>(acc[2][ng * 4 + 1][0], acc[2][ng * 4 + 1][1], acc[2][ng * 4 + 1][2], acc[2][ng * 4 + 1][3],
                                             a_reg[2][0], a_reg[2][1], a_reg[2][2], a_reg[2][3], b0_1, b1_1, sfa1, sfb);
                    mma_nvfp4_m16n8k64<0, 2>(acc[2][ng * 4 + 2][0], acc[2][ng * 4 + 2][1], acc[2][ng * 4 + 2][2], acc[2][ng * 4 + 2][3],
                                             a_reg[2][0], a_reg[2][1], a_reg[2][2], a_reg[2][3], b0_2, b1_2, sfa1, sfb);
                    mma_nvfp4_m16n8k64<0, 3>(acc[2][ng * 4 + 3][0], acc[2][ng * 4 + 3][1], acc[2][ng * 4 + 3][2], acc[2][ng * 4 + 3][3],
                                             a_reg[2][0], a_reg[2][1], a_reg[2][2], a_reg[2][3], b0_3, b1_3, sfa1, sfb);
                }
            }
        }
        __syncthreads();
    }

    const bool vec2 = ((N & 1) == 0);
    #pragma unroll
    for (int mi = 0; mi < MI_TILES; ++mi) {
        int row0 = m_base + m_off + mi * 16 + g;
        int row1 = row0 + 8;
        #pragma unroll
        for (int ni = 0; ni < NI_TILES; ++ni) {
            int col0 = n_base + n_off + ni * 8 + 2 * t;
            int col1 = col0 + 1;
            if (row0 < M) {
                if (vec2 && col1 < N) {
                    float v0 = acc[mi][ni][0] * kNvfp4InvScaleBoost;
                    float v1 = acc[mi][ni][1] * kNvfp4InvScaleBoost;
                    size_t idx = static_cast<size_t>(row0) * N + col0;
                    if (Y_bf16) *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + idx) = __floats2bfloat162_rn(v0, v1);
                    if (Y_fp32) *reinterpret_cast<float2*>(Y_fp32 + idx) = make_float2(v0, v1);
                } else {
                    if (col0 < N) {
                        float v = acc[mi][ni][0] * kNvfp4InvScaleBoost;
                        if (Y_fp32) Y_fp32[static_cast<size_t>(row0) * N + col0] = v;
                        if (Y_bf16) Y_bf16[static_cast<size_t>(row0) * N + col0] = __float2bfloat16(v);
                    }
                    if (col1 < N) {
                        float v = acc[mi][ni][1] * kNvfp4InvScaleBoost;
                        if (Y_fp32) Y_fp32[static_cast<size_t>(row0) * N + col1] = v;
                        if (Y_bf16) Y_bf16[static_cast<size_t>(row0) * N + col1] = __float2bfloat16(v);
                    }
                }
            }
            if (row1 < M) {
                if (vec2 && col1 < N) {
                    float v0 = acc[mi][ni][2] * kNvfp4InvScaleBoost;
                    float v1 = acc[mi][ni][3] * kNvfp4InvScaleBoost;
                    size_t idx = static_cast<size_t>(row1) * N + col0;
                    if (Y_bf16) *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + idx) = __floats2bfloat162_rn(v0, v1);
                    if (Y_fp32) *reinterpret_cast<float2*>(Y_fp32 + idx) = make_float2(v0, v1);
                } else {
                    if (col0 < N) {
                        float v = acc[mi][ni][2] * kNvfp4InvScaleBoost;
                        if (Y_fp32) Y_fp32[static_cast<size_t>(row1) * N + col0] = v;
                        if (Y_bf16) Y_bf16[static_cast<size_t>(row1) * N + col0] = __float2bfloat16(v);
                    }
                    if (col1 < N) {
                        float v = acc[mi][ni][3] * kNvfp4InvScaleBoost;
                        if (Y_fp32) Y_fp32[static_cast<size_t>(row1) * N + col1] = v;
                        if (Y_bf16) Y_bf16[static_cast<size_t>(row1) * N + col1] = __float2bfloat16(v);
                    }
                }
            }
        }
    }
#endif
}

static uint8_t* g_w4a4_x_fp4 = nullptr;
static uint8_t* g_w4a4_x_sc = nullptr;
static constexpr int kW4A4PrequantMaxM = 256;
static constexpr int kW4A4PrequantMaxK = 8192;

void init_nvfp4_w4a4_scratch() {
    if (g_w4a4_x_fp4) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    int maj = 0, min = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    if (maj * 10 + min >= 120) {
        cudaMalloc(&g_w4a4_x_fp4, (size_t)kW4A4PrequantMaxM * (kW4A4PrequantMaxK / 2));
        cudaMalloc(&g_w4a4_x_sc, (size_t)kW4A4PrequantMaxM * (kW4A4PrequantMaxK / 16));
    }
}

void launch_nvfp4_w4a4_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_scale,
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    static int dev_sm = 0;
    if (dev_sm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int maj = 0, min = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        dev_sm = maj * 10 + min;
        if (dev_sm >= 120) {
            cudaFuncSetAttribute(nvfp4_w4a4_tc_gemm_kernel<64, 32, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(nvfp4_w4a4_tc_gemm_kernel<64, 64, 128>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(nvfp4_w4a4_tc_gemm_kernel<64, 128, 256>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(nvfp4_w4a4_tc_gemm_kernel<128, 128, 256>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(nvfp4_w4a4_tc_gemm_prequant_kernel<64, 32, 64, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(nvfp4_w4a4_tc_gemm_prequant_kernel<64, 64, 128, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(nvfp4_w4a4_tc_gemm_prequant_kernel<64, 128, 256, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(nvfp4_w4a4_tc_gemm_prequant_kernel<128, 64, 256, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(nvfp4_w4a4_tc_gemm_prequant_kernel<192, 64, 256, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
    }
    if (!g_w4a4_x_fp4 && dev_sm >= 120) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            init_nvfp4_w4a4_scratch();
        }
    }
    static const bool disable_w4a4 = (getenv("WARPGRID_NO_NVFP4_W4A4") != nullptr && atoi(getenv("WARPGRID_NO_NVFP4_W4A4")) != 0);
    if (!disable_w4a4 && dev_sm >= 120 && M >= 32 && (K % 128) == 0) {
        if (g_w4a4_x_fp4 && g_w4a4_x_sc && M <= kW4A4PrequantMaxM && K <= kW4A4PrequantMaxK) {
            int K_s = K >> 4;
            int q_threads = (K_s <= 512) ? ((K_s + 31) & ~31) : 128;
            quantize_bf16_to_nvfp4_rowwise_kernel<<<dim3((K_s + q_threads - 1) / q_threads, M), q_threads, 0, stream>>>(
                x, g_w4a4_x_fp4, g_w4a4_x_sc, M, K);
            if (M <= 64 && N <= 8192) {
                int gx = (N + 31) / 32;
                nvfp4_w4a4_tc_gemm_prequant_kernel<64, 32, 64, 2><<<dim3(gx, 1), 64, 0, stream>>>(
                    g_w4a4_x_fp4, g_w4a4_x_sc, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            } else if (M <= 64) {
                int gx = (N + 127) / 128;
                nvfp4_w4a4_tc_gemm_prequant_kernel<64, 128, 256, 2><<<dim3(gx, 1), 256, 0, stream>>>(
                    g_w4a4_x_fp4, g_w4a4_x_sc, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            } else if (N <= 2304) {
                int gx = (N + 31) / 32;
                int gy = (M + 63) / 64;
                nvfp4_w4a4_tc_gemm_prequant_kernel<64, 32, 64, 2><<<dim3(gx, gy), 64, 0, stream>>>(
                    g_w4a4_x_fp4, g_w4a4_x_sc, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            } else if (M <= 128) {
                int gx = (N + 63) / 64;
                nvfp4_w4a4_tc_gemm_prequant_kernel<128, 64, 256, 4><<<dim3(gx, 1), 256, 0, stream>>>(
                    g_w4a4_x_fp4, g_w4a4_x_sc, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            } else if (M <= 192) {
                int gx = (N + 63) / 64;
                nvfp4_w4a4_tc_gemm_prequant_kernel<192, 64, 256, 4><<<dim3(gx, 1), 256, 0, stream>>>(
                    g_w4a4_x_fp4, g_w4a4_x_sc, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            } else {
                int gx = (N + 63) / 64;
                int gy = (M + 127) / 128;
                nvfp4_w4a4_tc_gemm_prequant_kernel<128, 64, 256, 4><<<dim3(gx, gy), 256, 0, stream>>>(
                    g_w4a4_x_fp4, g_w4a4_x_sc, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            }
            return;
        }
        if (M <= 64 && N <= 8192) {
            int gx = (N + 31) / 32;
            nvfp4_w4a4_tc_gemm_kernel<64, 32, 64><<<dim3(gx, 1), 64, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
        } else if (M <= 256 && N <= 8192) {
            int gx = (N + 63) / 64;
            int gy = (M + 63) / 64;
            nvfp4_w4a4_tc_gemm_kernel<64, 64, 128><<<dim3(gx, gy), 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
        } else if (M <= 64) {
            int gx = (N + 127) / 128;
            nvfp4_w4a4_tc_gemm_kernel<64, 128, 256><<<dim3(gx, 1), 256, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
        } else {
            int gx = (N + 127) / 128;
            int gy = (M + 127) / 128;
            nvfp4_w4a4_tc_gemm_kernel<128, 128, 256><<<dim3(gx, gy), 256, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
        }
        return;
    }
    launch_nvfp4_w4a16_gemm(x, w_fp4, w_scale, out_bf16, out_fp32, M, N, K, stream);
}

__global__ void nvfp4_w4a16_t1_16t_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    int N, int K,
    const __nv_bfloat16* __restrict__ sconv_w = nullptr,
    __nv_bfloat16* __restrict__ sconv_state = nullptr)
{
    int sub_id = threadIdx.x >> 4;
    int sub_lane = threadIdx.x & 15;
    int n = blockIdx.x * 2 + sub_id;
    if (n >= N) return;

    int K_s = K >> 4;
    const uint8_t* w_row = W_fp4 + static_cast<int64_t>(n) * (K >> 1);
    const uint8_t* sc_row = W_scale + static_cast<int64_t>(n) * K_s;

    float acc = 0.0f;
    for (int blk = sub_lane; blk < K_s; blk += 16) {
        uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_row + blk * 8));
        float sc = e4m3_to_f32(sc_row[blk]);
        const uint4* xp = reinterpret_cast<const uint4*>(X + blk * 16);
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        float loc0 = 0.0f, loc1 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 wf0 = e2m1x2_to_f32x2((w8.x >> (p * 8)) & 0xFFu);
            float2 xf0 = __bfloat1622float2(p0[p]);
            loc0 = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, loc0));
            float2 wf1 = e2m1x2_to_f32x2((w8.y >> (p * 8)) & 0xFFu);
            float2 xf1 = __bfloat1622float2(p1[p]);
            loc1 = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, loc1));
        }
        acc = fmaf(loc0 + loc1, sc, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
    if (sub_lane == 0) {
        float v = acc * kNvfp4InvScaleBoost;
        if (sconv_w) {
            float xt = __bfloat162float(__float2bfloat16(v));
            float w0 = __bfloat162float(sconv_w[n * 4 + 0]);
            float w1 = __bfloat162float(sconv_w[n * 4 + 1]);
            float w2 = __bfloat162float(sconv_w[n * 4 + 2]);
            float w3 = __bfloat162float(sconv_w[n * 4 + 3]);
            float s0 = __bfloat162float(sconv_state[0 * N + n]);
            float s1 = __bfloat162float(sconv_state[1 * N + n]);
            float s2 = __bfloat162float(sconv_state[2 * N + n]);
            float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
            if (Y_bf16) Y_bf16[n] = __float2bfloat16(y);
            if (Y_fp32) Y_fp32[n] = y;
            sconv_state[0 * N + n] = __float2bfloat16(s1);
            sconv_state[1 * N + n] = __float2bfloat16(s2);
            sconv_state[2 * N + n] = __float2bfloat16(xt);
        } else {
            if (Y_fp32) Y_fp32[n] = v;
            if (Y_bf16) Y_bf16[n] = __float2bfloat16(v);
        }
    }
}

void launch_nvfp4_w4a16_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_scale,
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    int M, int N, int K,
    cudaStream_t stream,
    const __nv_bfloat16* sconv_w,
    __nv_bfloat16* sconv_state)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 8) {
        if (N <= 512) {
            switch (M) {
                case 1: nvfp4_w4a16_small_gemm_kernel<1, 1><<<N, 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K, sconv_w, sconv_state); break;
                case 2: nvfp4_w4a16_small_gemm_kernel<2, 1><<<N, 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 3: nvfp4_w4a16_small_gemm_kernel<3, 1><<<N, 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 4: nvfp4_w4a16_small_gemm_kernel<4, 1><<<N, 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 5: nvfp4_w4a16_small_gemm_kernel<5, 1><<<N, 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 6: nvfp4_w4a16_small_gemm_kernel<6, 1><<<N, 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 7: nvfp4_w4a16_small_gemm_kernel<7, 1><<<N, 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 8: nvfp4_w4a16_small_gemm_kernel<8, 1><<<N, 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
            }
        } else {
            if (M == 1 && N <= 2560 && (K & 255) == 0) {
                static int cached_sms_fp4 = 0;
                if (cached_sms_fp4 == 0) {
                    int sm = 48;
                    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
                    cached_sms_fp4 = max(1, sm);
                }
                if (cached_sms_fp4 >= 128) {
                    nvfp4_w4a16_t1_16t_kernel<<<(N + 1) / 2, 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K, sconv_w, sconv_state);
                    return;
                }
            }
            int grid = (N + 3) / 4;
            switch (M) {
                case 1: nvfp4_w4a16_small_gemm_kernel<1, 4><<<grid, 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K, sconv_w, sconv_state); break;
                case 2: nvfp4_w4a16_small_gemm_kernel<2, 4><<<grid, 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 3: nvfp4_w4a16_small_gemm_kernel<3, 4><<<grid, 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 4: nvfp4_w4a16_small_gemm_kernel<4, 4><<<grid, 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 5: nvfp4_w4a16_small_gemm_kernel<5, 4><<<grid, 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 6: nvfp4_w4a16_small_gemm_kernel<6, 4><<<grid, 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 7: nvfp4_w4a16_small_gemm_kernel<7, 4><<<grid, 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
                case 8: nvfp4_w4a16_small_gemm_kernel<8, 4><<<grid, 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, N, K); break;
            }
        }
        return;
    }
    if (M <= 32 && N <= 16384) {
        if (M <= 12) {
            if (N <= 512) {
                nvfp4_w4a16_med_gemm_kernel<12, 1><<<dim3(N, 1), 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            } else {
                nvfp4_w4a16_med_gemm_kernel<12, 4><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            }
        } else {
            int gy = (M + 15) / 16;
            if (N <= 512) {
                nvfp4_w4a16_med_gemm_kernel<16, 1><<<dim3(N, gy), 32, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            } else {
                nvfp4_w4a16_med_gemm_kernel<16, 4><<<dim3((N + 3) / 4, gy), 128, 0, stream>>>(x, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
            }
        }
        return;
    }
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x);
    constexpr int NT = 2;
    const int N8 = (N + 7) >> 3;
    const int gx = (N8 + 8 * NT - 1) / (8 * NT);
    if (M <= 16) {
        nvfp4_w4a16_tc_gemm_kernel<1, NT><<<dim3(gx, 1), 256, 0, stream>>>(x_u16, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
    } else if (M <= 32) {
        nvfp4_w4a16_tc_gemm_kernel<2, NT><<<dim3(gx, 1), 256, 0, stream>>>(x_u16, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
    } else if (M <= 48) {
        nvfp4_w4a16_tc_gemm_kernel<3, NT><<<dim3(gx, 1), 256, 0, stream>>>(x_u16, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
    } else {
        int gy = (M + 63) / 64;
        nvfp4_w4a16_tc_gemm_kernel<4, NT><<<dim3(gx, gy), 256, 0, stream>>>(x_u16, w_fp4, w_scale, out_bf16, out_fp32, M, N, K);
    }
}

__global__ void __launch_bounds__(256) rdma_allreduce_bf16_kernel(
    __nv_bfloat16* __restrict__ buf,
    uint8_t* __restrict__ d_send_buf,
    const uint8_t* __restrict__ d_recv_buf,
    RdmaCtrlBlock* __restrict__ ctrl,
    size_t count,
    size_t slot_bytes)
{
    __shared__ int rdma_err;
    if (threadIdx.x == 0) {
        uint32_t err = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(err) : "l"(&ctrl->error_flag) : "memory");
        rdma_err = (err != 0u) ? 1 : 0;
    }
    __syncthreads();
    if (rdma_err) return;

    const uint32_t seq = ctrl->gpu_seq;
    const uint32_t tag = seq + 1u;
    const uint32_t slot = seq & 1u;
    __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(d_send_buf + static_cast<size_t>(slot) * slot_bytes);
    const __nv_bfloat16* rp = reinterpret_cast<const __nv_bfloat16*>(d_recv_buf + static_cast<size_t>(slot) * slot_bytes);

    const bool vec_ok = ((reinterpret_cast<uintptr_t>(buf) & 15u) == 0u) && ((count & 7u) == 0u);
    if (vec_ok) {
        const size_t n_vec = count >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(buf);
        uint4* dst4 = reinterpret_cast<uint4*>(sp);
        for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < count; i += blockDim.x) {
            sp[i] = buf[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        ctrl->gpu_seq = tag;
        ctrl->bytes = static_cast<uint32_t>(count * 2u);
        ctrl->slot = slot;
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_tag), "r"(tag) : "memory");
        uint32_t done = 0u;
        uint32_t err = 0u;
        uint64_t t0 = 0ull;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(done) : "l"(&ctrl->done_tag) : "memory");
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(err) : "l"(&ctrl->error_flag) : "memory");
            if (static_cast<int32_t>(done - tag) < 0 && err == 0u) {
                uint64_t now = 0ull;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                if (now - t0 >= 30000000000ULL) {
                    err = 2u;
                    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->error_flag), "r"(err) : "memory");
                    __threadfence_system();
                    break;
                }
                __nanosleep(32);
            }
        } while (static_cast<int32_t>(done - tag) < 0 && err == 0u);
        rdma_err = (err != 0u) ? 1 : 0;
        __threadfence_system();
    }
    __syncthreads();
    if (rdma_err) return;

    if (vec_ok) {
        const size_t n_vec = count >> 3;
        uint4* dst4 = reinterpret_cast<uint4*>(buf);
        const uint4* r4 = reinterpret_cast<const uint4*>(rp);
        for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
            uint4 a = dst4[i];
            uint4 b = r4[i];
            __nv_bfloat162* ap = reinterpret_cast<__nv_bfloat162*>(&a);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b);
            ap[0] = __hadd2(ap[0], bp[0]);
            ap[1] = __hadd2(ap[1], bp[1]);
            ap[2] = __hadd2(ap[2], bp[2]);
            ap[3] = __hadd2(ap[3], bp[3]);
            dst4[i] = a;
        }
    } else {
        for (size_t i = threadIdx.x; i < count; i += blockDim.x) {
            buf[i] = __hadd(buf[i], rp[i]);
        }
    }
}

void launch_rdma_allreduce_bf16(
    void* buf,
    void* d_send_buf,
    const void* d_recv_buf,
    RdmaCtrlBlock* d_ctrl,
    size_t count,
    size_t slot_bytes,
    cudaStream_t stream)
{
    if (count == 0) return;
    rdma_allreduce_bf16_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(buf),
        reinterpret_cast<uint8_t*>(d_send_buf),
        reinterpret_cast<const uint8_t*>(d_recv_buf),
        d_ctrl, count, slot_bytes);
}

__global__ void rdma_allreduce_f32_kernel(
    float* __restrict__ buf,
    uint8_t* __restrict__ d_send_buf,
    const uint8_t* __restrict__ d_recv_buf,
    RdmaCtrlBlock* __restrict__ ctrl,
    size_t count,
    size_t slot_bytes)
{
    __shared__ int rdma_err;
    if (threadIdx.x == 0) {
        uint32_t err = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(err) : "l"(&ctrl->error_flag) : "memory");
        rdma_err = (err != 0u) ? 1 : 0;
    }
    __syncthreads();
    if (rdma_err) return;

    const uint32_t seq = ctrl->gpu_seq;
    const uint32_t tag = seq + 1u;
    const uint32_t slot = seq & 1u;
    float* sp = reinterpret_cast<float*>(d_send_buf + static_cast<size_t>(slot) * slot_bytes);
    const float* rp = reinterpret_cast<const float*>(d_recv_buf + static_cast<size_t>(slot) * slot_bytes);

    const bool vec_ok = ((reinterpret_cast<uintptr_t>(buf) & 15u) == 0u) && ((count & 3u) == 0u);
    if (vec_ok) {
        const size_t n_vec = count >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(buf);
        float4* dst4 = reinterpret_cast<float4*>(sp);
        for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < count; i += blockDim.x) {
            sp[i] = buf[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        ctrl->gpu_seq = tag;
        ctrl->bytes = static_cast<uint32_t>(count * 4u);
        ctrl->slot = slot;
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_tag), "r"(tag) : "memory");
        uint32_t done = 0u;
        uint32_t err = 0u;
        uint64_t t0 = 0ull;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(done) : "l"(&ctrl->done_tag) : "memory");
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(err) : "l"(&ctrl->error_flag) : "memory");
            if (static_cast<int32_t>(done - tag) < 0 && err == 0u) {
                uint64_t now = 0ull;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                if (now - t0 >= 30000000000ULL) {
                    err = 2u;
                    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->error_flag), "r"(err) : "memory");
                    __threadfence_system();
                    break;
                }
                __nanosleep(32);
            }
        } while (static_cast<int32_t>(done - tag) < 0 && err == 0u);
        rdma_err = (err != 0u) ? 1 : 0;
        __threadfence_system();
    }
    __syncthreads();
    if (rdma_err) return;

    if (vec_ok) {
        const size_t n_vec = count >> 2;
        float4* dst4 = reinterpret_cast<float4*>(buf);
        const float4* r4 = reinterpret_cast<const float4*>(rp);
        for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
            float4 a = dst4[i];
            float4 b = r4[i];
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            dst4[i] = a;
        }
    } else {
        for (size_t i = threadIdx.x; i < count; i += blockDim.x) {
            buf[i] += rp[i];
        }
    }
}

void launch_rdma_allreduce_f32(
    void* buf,
    void* d_send_buf,
    const void* d_recv_buf,
    RdmaCtrlBlock* d_ctrl,
    size_t count,
    size_t slot_bytes,
    cudaStream_t stream)
{
    if (count == 0) return;
    rdma_allreduce_f32_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<float*>(buf),
        reinterpret_cast<uint8_t*>(d_send_buf),
        reinterpret_cast<const uint8_t*>(d_recv_buf),
        d_ctrl, count, slot_bytes);
}

__global__ void nvfp4_qkv_gemv_t1_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const uint8_t* __restrict__ w_qrgs_fp4,
    const uint8_t* __restrict__ w_qrgs_sc,
    const uint8_t* __restrict__ w_kv_fp4,
    const uint8_t* __restrict__ w_kv_sc,
    __nv_bfloat16* __restrict__ y_qrgs,
    __nv_bfloat16* __restrict__ y_k,
    __nv_bfloat16* __restrict__ y_v,
    int qrgs_dim, int kv_dim, int K)
{
    int sub_id = threadIdx.x >> 4;
    int sub_lane = threadIdx.x & 15;
    int g_row = blockIdx.x * 8 + sub_id;
    int n_tot = qrgs_dim + 2 * kv_dim;
    if (g_row >= n_tot) return;

    int K_h = K >> 1;
    int K_s = K >> 4;
    const __nv_bfloat16* X;
    const uint8_t* w_row;
    const uint8_t* sc_row;
    __nv_bfloat16* Y_dst;
    if (g_row < qrgs_dim) {
        X = q_in;
        w_row = w_qrgs_fp4 + (int64_t)g_row * K_h;
        sc_row = w_qrgs_sc + (int64_t)g_row * K_s;
        Y_dst = y_qrgs + g_row;
    } else if (g_row < qrgs_dim + kv_dim) {
        int r = g_row - qrgs_dim;
        X = k_in;
        w_row = w_kv_fp4 + (int64_t)r * K_h;
        sc_row = w_kv_sc + (int64_t)r * K_s;
        Y_dst = y_k + r;
    } else {
        int r = g_row - qrgs_dim - kv_dim;
        X = v_in;
        w_row = w_kv_fp4 + (int64_t)(kv_dim + r) * K_h;
        sc_row = w_kv_sc + (int64_t)(kv_dim + r) * K_s;
        Y_dst = y_v + r;
    }

    float acc = 0.0f;
    for (int blk = sub_lane; blk < K_s; blk += 16) {
        uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_row + blk * 8));
        float sc = e4m3_to_f32(sc_row[blk]);
        const uint4* xp = reinterpret_cast<const uint4*>(X + blk * 16);
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        float loc0 = 0.0f, loc1 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 wf0 = e2m1x2_to_f32x2((w8.x >> (p * 8)) & 0xFFu);
            float2 xf0 = __bfloat1622float2(p0[p]);
            loc0 = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, loc0));
            float2 wf1 = e2m1x2_to_f32x2((w8.y >> (p * 8)) & 0xFFu);
            float2 xf1 = __bfloat1622float2(p1[p]);
            loc1 = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, loc1));
        }
        acc = fmaf(loc0 + loc1, sc, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
    if (sub_lane == 0) {
        *Y_dst = __float2bfloat16(acc * kNvfp4InvScaleBoost);
    }
}

void launch_nvfp4_qkv_gemv_t1(
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint8_t* w_qrgs_fp4, const uint8_t* w_qrgs_sc,
    const uint8_t* w_kv_fp4, const uint8_t* w_kv_sc,
    __nv_bfloat16* y_qrgs, __nv_bfloat16* y_k, __nv_bfloat16* y_v,
    int qrgs_dim, int kv_dim, int K, cudaStream_t stream)
{
    int n_tot = qrgs_dim + 2 * kv_dim;
    nvfp4_qkv_gemv_t1_kernel<<<(n_tot + 7) / 8, 128, 0, stream>>>(
        q_in, k_in, v_in, w_qrgs_fp4, w_qrgs_sc, w_kv_fp4, w_kv_sc,
        y_qrgs, y_k, y_v, qrgs_dim, kv_dim, K);
}

} // namespace ink
