#include "models/qwen4/cuda/kernels.cuh"
#include "tp_comm.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <mma.h>
#include <cooperative_groups.h>
#include <float.h>
#include <math.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace ink {

__device__ __forceinline__ float q4_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t u = (uint32_t)b;
    uint32_t sign = (u & 0x80u) << 24;
    uint32_t mag  = u & 0x7Fu;
    if (mag < 8u) {
        if (mag == 0u) return __uint_as_float(sign);
        uint32_t fbits = __float_as_uint((float)mag * (1.0f / 512.0f));
        return __uint_as_float(sign | (fbits & 0x7FFFFFFFu));
    }
    if (mag == 0x7Fu) return __uint_as_float(0x7FC00000u);
    uint32_t exp  = (mag >> 3) + 120u;
    uint32_t mant = (mag & 7u) << 20;
    return __uint_as_float(sign | (exp << 23) | mant);
}

__device__ __forceinline__ float q4_e2m1_to_f32(uint8_t nib) {
    uint32_t u = (uint32_t)nib;
    uint32_t mag = u & 7u;
    uint32_t bf = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3F00u : (0x3F00u + (mag << 6)));
    uint32_t bits = (bf | ((u & 8u) << 12)) << 16;
    return __uint_as_float(bits);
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

__device__ __forceinline__ float q4_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFF, v, off);
    return v;
}

__device__ __forceinline__ float q4_halfwarp_sum(float v) {
    v += 0.0f; // normalize -0.0f to +0.0f to match 32-lane q4_warp_sum with idle upper half
    for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off, 16);
    return v;
}

__device__ __forceinline__ float q4_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = q4_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = q4_warp_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void q4_mma_m16n8k16_bf16(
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
    __trap();
#endif
}

__device__ __forceinline__ uint32_t q4_pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    uint16_t a = *reinterpret_cast<const uint16_t*>(&lo);
    uint16_t b = *reinterpret_cast<const uint16_t*>(&hi);
    return (uint32_t)a | ((uint32_t)b << 16);
}

// ---------------------------------------------------------------------------
// 1. Gemma-style (1 + w) RMSNorm (supports grouped normalization; fast single-pass uint4 for group_size==2048)
// ---------------------------------------------------------------------------
__global__ void qwen4_rmsnorm_vec2048_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int total_dim, float eps) {
    int num_groups = total_dim >> 11;
    int row = blockIdx.x / num_groups;
    int g   = blockIdx.x - row * num_groups;
    int tid = threadIdx.x; // 0..255 (each owns 8 elements = 1 uint4)
    size_t base = (size_t)row * total_dim + (size_t)g * 2048 + tid * 8;
    size_t wbase = (size_t)g * 2048 + tid * 8;

    uint4 xv = *reinterpret_cast<const uint4*>(x + base);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float vf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(xb[j]);
        vf[2 * j]     = f.x;
        vf[2 * j + 1] = f.y;
        ss += f.x * f.x + f.y * f.y;
    }
    __shared__ float smem[32];
    ss = q4_block_sum(ss, smem);
    float inv = rsqrtf(ss * (1.0f / 2048.0f) + eps);

    uint4 wv = *reinterpret_cast<const uint4*>(w + wbase);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        ob[j] = __floats2bfloat162_rn(vf[2 * j] * inv * (1.0f + wf.x),
                                      vf[2 * j + 1] * inv * (1.0f + wf.y));
    }
    *reinterpret_cast<uint4*>(out + base) = ov;
}

__global__ void qwen4_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int total_dim, int group_size, float eps) {
    int num_groups = total_dim / group_size;
    int row = blockIdx.x / num_groups;
    int g   = blockIdx.x % num_groups;
    size_t base = (size_t)row * total_dim + (size_t)g * group_size;
    size_t wbase = (size_t)g * group_size;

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
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int rows, int total_dim, int group_size, float eps, cudaStream_t stream) {
    int num_groups = total_dim / group_size;
    int blocks = rows * num_groups;
    if (group_size == 2048) {
        qwen4_rmsnorm_vec2048_kernel<<<blocks, 256, 0, stream>>>(x, w, out, total_dim, eps);
        return;
    }
    int threads = (group_size >= 256) ? 256 : 128;
    qwen4_rmsnorm_kernel<<<blocks, threads, 0, stream>>>(x, w, out, total_dim, group_size, eps);
}

// ---------------------------------------------------------------------------
// 2. Hyper-Connections helpers (vectorized uint4 + fused inject+RMSNorm)
// ---------------------------------------------------------------------------
__global__ void qwen4_hc_silu_scale_kernel(__nv_bfloat16* x, int n, float inv_hc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __bfloat162float(x[idx]) * inv_hc;
        x[idx] = __float2bfloat16(q4_silu(v));
    }
}

void launch_qwen4_hc_silu_scale(__nv_bfloat16* x, int n, float inv_hc, cudaStream_t stream) {
    int threads = 256;
    qwen4_hc_silu_scale_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(x, n, inv_hc);
}

__global__ void qwen4_hc_silu_scale_split_inj_kernel(
    const __nv_bfloat16* __restrict__ down_inj,
    __nv_bfloat16* __restrict__ hc_down,
    __nv_bfloat16* __restrict__ hc_inj,
    int T, int lowrank, int hc_count, int in_stride, float inv_hc) {
    int out_cols = lowrank + hc_count;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * out_cols) return;
    int t = idx / out_cols;
    int c = idx - t * out_cols;
    __nv_bfloat16 raw = down_inj[(size_t)t * in_stride + c];
    if (c < lowrank) {
        float v = __bfloat162float(raw) * inv_hc;
        hc_down[(size_t)t * lowrank + c] = __float2bfloat16(v * q4_sigmoid(v));
    } else {
        hc_inj[(size_t)t * hc_count + (c - lowrank)] = raw;
    }
}

void launch_qwen4_hc_silu_scale_split_inj(
    const __nv_bfloat16* down_inj, __nv_bfloat16* hc_down, __nv_bfloat16* hc_inj,
    int T, int lowrank, int hc_count, float inv_hc, cudaStream_t stream,
    int in_stride) {
    int stride = (in_stride > 0) ? in_stride : (lowrank + hc_count);
    int n = T * (lowrank + hc_count);
    qwen4_hc_silu_scale_split_inj_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        down_inj, hc_down, hc_inj, T, lowrank, hc_count, stride, inv_hc);
}

__global__ void qwen4_hc_mix_vec8_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ up_logits,
    __nv_bfloat16* __restrict__ mixed_out,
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
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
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
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob[j] = __floats2bfloat162_rn(acc[2 * j] * inv_hc, acc[2 * j + 1] * inv_hc);
    }
    *reinterpret_cast<uint4*>(mixed_out + (size_t)idx8 * 8) = ov;
}

__global__ void qwen4_hc_mix_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ up_logits,
    __nv_bfloat16* __restrict__ mixed_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        size_t off = ((size_t)t * hc_count + s) * D + d;
        float w = q4_sigmoid(__bfloat162float(up_logits[off]));
        acc += w * __bfloat162float(x_norm[off]);
    }
    mixed_out[idx] = __float2bfloat16(acc / (float)hc_count);
}

void launch_qwen4_hc_mix(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* up_logits, __nv_bfloat16* mixed_out,
    int T, int hc_count, int D, cudaStream_t stream) {
    if ((D & 7) == 0) {
        int n8 = T * (D >> 3);
        qwen4_hc_mix_vec8_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(
            x_norm, up_logits, mixed_out, T, hc_count, D);
        return;
    }
    int n = T * D;
    int threads = 256;
    qwen4_hc_mix_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        x_norm, up_logits, mixed_out, T, hc_count, D);
}

__global__ void qwen4_hc_inject_vec8_kernel(
    const __nv_bfloat16* __restrict__ hyper_in,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    __nv_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int D8 = D >> 3;
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx8 >= T * hc_count * D8) return;
    int ts = idx8 / D8;
    int d8 = idx8 - ts * D8;
    int t = ts / hc_count;
    int s = ts - t * hc_count;
    float w = 2.0f * q4_sigmoid(__bfloat162float(inj_logits[t * hc_count + s]) / (float)hc_count);
    size_t hoff = (size_t)idx8 * 8;
    size_t soff = (size_t)t * D + d8 * 8;
    uint4 hv = *reinterpret_cast<const uint4*>(hyper_in + hoff);
    uint4 sv = *reinterpret_cast<const uint4*>(sub_out + soff);
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 hf = __bfloat1622float2(hb[j]);
        float2 sf = __bfloat1622float2(sb[j]);
        ob[j] = __floats2bfloat162_rn(hf.x + w * sf.x, hf.y + w * sf.y);
    }
    *reinterpret_cast<uint4*>(hyper_out + hoff) = ov;
}

__global__ void qwen4_hc_inject_kernel(
    const __nv_bfloat16* __restrict__ hyper_in,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    __nv_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hc_count * D;
    if (idx >= total) return;
    int d = idx % D;
    int ts = idx / D;
    int t = ts / hc_count;
    int s = ts % hc_count;
    float w = 2.0f * q4_sigmoid(__bfloat162float(inj_logits[(size_t)t * hc_count + s]) / (float)hc_count);
    float val = __bfloat162float(hyper_in[idx]) + w * __bfloat162float(sub_out[(size_t)t * D + d]);
    hyper_out[idx] = __float2bfloat16(val);
}

void launch_qwen4_hc_inject(
    const __nv_bfloat16* hyper_in, const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits, __nv_bfloat16* hyper_out,
    int T, int hc_count, int D, cudaStream_t stream) {
    if ((D & 7) == 0) {
        int n8 = T * hc_count * (D >> 3);
        qwen4_hc_inject_vec8_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(
            hyper_in, sub_out, inj_logits, hyper_out, T, hc_count, D);
        return;
    }
    int n = T * hc_count * D;
    int threads = 256;
    qwen4_hc_inject_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        hyper_in, sub_out, inj_logits, hyper_out, T, hc_count, D);
}

__device__ __forceinline__ size_t q4_mxfp8_swizzle_idx(int row, int col, int K_s_pad) {
    int tm = row >> 7;
    int tk = col >> 2;
    int m_in = row & 127;
    int k_in = col & 3;
    return ((size_t)tm * (K_s_pad >> 2) + tk) * 512 + (m_in & 31) * 16 + (m_in >> 5) * 4 + k_in;
}

__device__ __forceinline__ void q4_mxfp8_ue8m0_scale(float bmax, uint8_t& s_u8, float& inv_s) {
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

// Fused HC inject + next grouped (1+w) RMSNorm (D == 2048) + optional MXFP8 quant of hyper_norm_out
// + optional fused GPU-driven RDMA recv sum (bit-exact BF16 __hadd2 before inject).
__global__ void qwen4_hc_inject_rmsnorm_vec2048_kernel(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ hyper_norm_out,
    int T_real, int hc_count, float eps,
    uint8_t* __restrict__ mxfp8_out,
    uint8_t* __restrict__ mxfp8_sc_out,
    const uint8_t* __restrict__ rdma_recv_base,
    const RdmaCtrlBlock* __restrict__ rdma_ctrl,
    size_t rdma_slot_bytes,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_glogit) {
    int t = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x; // 0..255 (8 elems per thread)
    size_t hoff = ((size_t)t * hc_count + s) * 2048 + tid * 8;

    if (t >= T_real) {
        if (mxfp8_out) {
            *reinterpret_cast<uint2*>(mxfp8_out + hoff) = make_uint2(0, 0);
            if ((tid & 3) == 0) {
                int grp = s * 64 + (tid >> 2);
                mxfp8_sc_out[q4_mxfp8_swizzle_idx(t, grp, hc_count * 64)] = 127u;
            }
        }
        return;
    }

    float w = 2.0f * q4_sigmoid(__bfloat162float(inj_logits[t * hc_count + s]) / (float)hc_count);
    size_t soff = (size_t)t * 2048 + tid * 8;
    size_t woff = (size_t)s * 2048 + tid * 8;

    uint4 hv = *reinterpret_cast<const uint4*>(hyper + hoff);
    uint4 sv = *reinterpret_cast<const uint4*>(sub_out + soff);
    if (shared_out && shared_glogit) {
        float sg = q4_sigmoid(__bfloat162float(shared_glogit[t]));
        uint4 shv = *reinterpret_cast<const uint4*>(shared_out + soff);
        __nv_bfloat162* sp2 = reinterpret_cast<__nv_bfloat162*>(&sv);
        const __nv_bfloat162* shp2 = reinterpret_cast<const __nv_bfloat162*>(&shv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf0 = __bfloat1622float2(sp2[j]);
            float2 shf = __bfloat1622float2(shp2[j]);
            sp2[j] = __floats2bfloat162_rn(sf0.x + sg * shf.x, sf0.y + sg * shf.y);
        }
    }
    if (rdma_recv_base && rdma_ctrl) {
        if (rdma_ctrl->error_flag == 0u) {
            uint32_t slot = (rdma_ctrl->gpu_seq - 1u) & 1u;
            const __nv_bfloat16* rp = reinterpret_cast<const __nv_bfloat16*>(rdma_recv_base + (size_t)slot * rdma_slot_bytes);
            uint4 rv = *reinterpret_cast<const uint4*>(rp + soff);
            __nv_bfloat162* sp2 = reinterpret_cast<__nv_bfloat162*>(&sv);
            const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
            sp2[0] = __hadd2(sp2[0], rp2[0]);
            sp2[1] = __hadd2(sp2[1], rp2[1]);
            sp2[2] = __hadd2(sp2[2], rp2[2]);
            sp2[3] = __hadd2(sp2[3], rp2[3]);
        }
    }
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);

    float vf[8];
    float ss = 0.0f;
    uint4 hout;
    __nv_bfloat162* hob = reinterpret_cast<__nv_bfloat162*>(&hout);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 hf = __bfloat1622float2(hb[j]);
        float2 sf = __bfloat1622float2(sb[j]);
        float r0 = hf.x + w * sf.x;
        float r1 = hf.y + w * sf.y;
        hob[j] = __floats2bfloat162_rn(r0, r1);
        float2 rf = __bfloat1622float2(hob[j]); // match BF16 rounded value seen by standalone rmsnorm
        vf[2 * j]     = rf.x;
        vf[2 * j + 1] = rf.y;
        ss += rf.x * rf.x + rf.y * rf.y;
    }
    *reinterpret_cast<uint4*>(hyper + hoff) = hout;

    __shared__ float smem[32];
    ss = q4_block_sum(ss, smem);
    float inv = rsqrtf(ss * (1.0f / 2048.0f) + eps);

    uint4 wv = *reinterpret_cast<const uint4*>(next_norm_w + woff);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 nout;
    __nv_bfloat162* nob = reinterpret_cast<__nv_bfloat162*>(&nout);
    float2 nf[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        nf[j].x = vf[2 * j]     * inv * (1.0f + wf.x);
        nf[j].y = vf[2 * j + 1] * inv * (1.0f + wf.y);
        nob[j] = __floats2bfloat162_rn(nf[j].x, nf[j].y);
    }
    if (hyper_norm_out) {
        *reinterpret_cast<uint4*>(hyper_norm_out + hoff) = nout;
    }

    if (mxfp8_out) {
        float bmax = fmaxf(fmaxf(fmaxf(fabsf(nf[0].x), fabsf(nf[0].y)), fmaxf(fabsf(nf[1].x), fabsf(nf[1].y))),
                           fmaxf(fmaxf(fabsf(nf[2].x), fabsf(nf[2].y)), fmaxf(fabsf(nf[3].x), fabsf(nf[3].y))));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        uint8_t s_u8 = 127u;
        float inv_s = 0.0f;
        q4_mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
        if ((tid & 3) == 0) {
            int grp = s * 64 + (tid >> 2);
            mxfp8_sc_out[q4_mxfp8_swizzle_idx(t, grp, hc_count * 64)] = s_u8;
        }
        uint32_t w0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(nf[0].x * inv_s, nf[0].y * inv_s), __NV_SATFINITE, __NV_E4M3)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(nf[1].x * inv_s, nf[1].y * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
        uint32_t w1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(nf[2].x * inv_s, nf[2].y * inv_s), __NV_SATFINITE, __NV_E4M3)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(nf[3].x * inv_s, nf[3].y * inv_s), __NV_SATFINITE, __NV_E4M3) << 16);
        *reinterpret_cast<uint2*>(mxfp8_out + hoff) = make_uint2(w0, w1);
    }
}

__device__ __forceinline__ uint32_t q4_e2m1_nib_to_bf16_u16(uint32_t nib) {
    uint32_t mag = nib & 7u;
    uint32_t bf = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3F00u : (0x3F00u + (mag << 6)));
    return bf | ((nib & 8u) << 12);
}

__device__ __forceinline__ __nv_bfloat162 q4_e2m1x2_to_bf16x2(uint32_t byte_val) {
    uint32_t packed = q4_e2m1_nib_to_bf16_u16(byte_val & 0xFu) |
                      (q4_e2m1_nib_to_bf16_u16((byte_val >> 4) & 0xFu) << 16);
    return *reinterpret_cast<const __nv_bfloat162*>(&packed);
}

__device__ __forceinline__ __half2 q4_e2m1x2_to_half2(uint32_t byte_val) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte_val, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ __half2 q4_bf16x2_to_half2(__nv_bfloat162 v) {
    return __float22half2_rn(__bfloat1622float2(v));
}

static constexpr float kQ4Nvfp4InvScaleBoost = 1.0f / 128.0f;

__global__ void qwen4_hc_down_silu_inj_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_sc,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    __nv_bfloat16* __restrict__ hc_down_out,
    __nv_bfloat16* __restrict__ hc_inj_out,
    int T, int hc_count, int hc_lowrank, int hc_D, float gscale) {
    int r = blockIdx.x;
    int m0 = blockIdx.y * 8;
    if (m0 >= T) return;
    int m_cnt = (T - m0 < 8) ? (T - m0) : 8;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem[4][8];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (r < hc_lowrank) {
        int K_s = hc_D >> 4;
        const uint8_t* w_row = w_down_fp4 + (size_t)r * (hc_D >> 1);
        const uint8_t* sc_row = w_down_sc + (size_t)r * K_s;
        for (int blk = tid; blk < K_s; blk += 128) {
            uint2 w8 = __ldcs(reinterpret_cast<const uint2*>(w_row + blk * 8));
            float sc = q4_fp8_e4m3_to_f32(sc_row[blk]);
            __nv_bfloat162 wb[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                wb[p]     = q4_e2m1x2_to_bf16x2((w8.x >> (p * 8)) & 0xFFu);
                wb[4 + p] = q4_e2m1x2_to_bf16x2((w8.y >> (p * 8)) & 0xFFu);
            }
            int k_off = blk * 16;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cnt) {
                    const uint4* xp = reinterpret_cast<const uint4*>(x_norm + (size_t)(m0 + m) * hc_D + k_off);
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
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                acc[m] = q4_warp_sum(acc[m]);
                if (lane == 0) smem[wid][m] = acc[m];
            }
        }
        __syncthreads();
        if (wid == 0 && lane < m_cnt) {
            float tot = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
            float v = tot * (gscale / (float)hc_count);
            hc_down_out[(size_t)(m0 + lane) * hc_lowrank + r] = __float2bfloat16(q4_silu(v));
        }
    } else if (w_inj_bf16) {
        int s = r - hc_lowrank;
        if (s >= hc_count) return;
        int K8 = hc_D >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_inj_bf16 + (size_t)s * hc_D);
        for (int i = tid; i < K8; i += 128) {
            uint4 wv = __ldcs(&w4[i]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cnt) {
                    const uint4* xp = reinterpret_cast<const uint4*>(x_norm + (size_t)(m0 + m) * hc_D);
                    uint4 xv = __ldg(&xp[i]);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    __nv_bfloat162 s2 = __hmul2(wb[0], xb[0]);
                    #pragma unroll
                    for (int j = 1; j < 4; ++j) s2 = __hfma2(wb[j], xb[j], s2);
                    float2 sf = __bfloat1622float2(s2);
                    acc[m] += sf.x + sf.y;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                acc[m] = q4_warp_sum(acc[m]);
                if (lane == 0) smem[wid][m] = acc[m];
            }
        }
        __syncthreads();
        if (wid == 0 && lane < m_cnt) {
            float tot = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
            hc_inj_out[(size_t)(m0 + lane) * hc_count + s] = __float2bfloat16(tot);
        }
    }
}

// SPEC-17C: FP32-accumulated 16-element NVFP4 dot product (zero 7-bit BF16 mantissa drift,
// zero FP16 overflow, 100% memory-bandwidth bound on sm_89).
__device__ __forceinline__ float q4_nvfp4_dot16_bf16_hc(
    uint32_t lo, uint32_t hi, const __nv_bfloat162* p0, const __nv_bfloat162* p1) {
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint8_t b0 = (lo >> (p * 8)) & 0xFFu;
        float2 x0 = __bfloat1622float2(p0[p]);
        acc = fmaf(q4_e2m1_to_f32(b0 & 0xFu), x0.x, acc);
        acc = fmaf(q4_e2m1_to_f32(b0 >> 4),   x0.y, acc);
        uint8_t b1 = (hi >> (p * 8)) & 0xFFu;
        float2 x1 = __bfloat1622float2(p1[p]);
        acc = fmaf(q4_e2m1_to_f32(b1 & 0xFu), x1.x, acc);
        acc = fmaf(q4_e2m1_to_f32(b1 >> 4),   x1.y, acc);
    }
    return acc;
}

__global__ void qwen4_hc_down_silu_inj_nvfp4_t1_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_sc,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    __nv_bfloat16* __restrict__ hc_down_out,
    __nv_bfloat16* __restrict__ hc_inj_out,
    int hc_count, int hc_lowrank, int hc_D, float gscale) {
    int ltid = threadIdx.x; // 0..127
    int wid = ltid >> 5;    // 0..3
    int lane = ltid & 31;
    int r = blockIdx.x;
    int total_r = hc_lowrank + (w_inj_bf16 ? hc_count : 0);
    if (r >= total_r) return;

    __shared__ float smem[4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 870)
    __shared__ uint32_t s_e2m1_pair[256];
    for (int i = ltid; i < 256; i += 128) {
        s_e2m1_pair[i] = q4_e2m1_nib_to_bf16_u16((uint32_t)i & 0xFu) |
                         (q4_e2m1_nib_to_bf16_u16(((uint32_t)i >> 4) & 0xFu) << 16);
    }
    __syncthreads();
#endif

    float acc = 0.0f;
    if (r < hc_lowrank) {
        const int K_32 = hc_D >> 5;
        const uint4* w_row = reinterpret_cast<const uint4*>(w_down_fp4 + (size_t)r * (hc_D >> 1));
        const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w_down_sc + (size_t)r * (hc_D >> 4));
        const uint4* x4 = reinterpret_cast<const uint4*>(x_norm);
        for (int g = ltid; g < K_32; g += 128) {
            uint4 w16 = __ldcs(&w_row[g]);
            uint16_t sc2 = __ldcs(&sc_row[g]);
            uint4 x0 = __ldg(&x4[g * 4 + 0]);
            uint4 x1 = __ldg(&x4[g * 4 + 1]);
            uint4 x2 = __ldg(&x4[g * 4 + 2]);
            uint4 x3 = __ldg(&x4[g * 4 + 3]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 870)
            auto dot16_lut = [&](uint32_t lo, uint32_t hi, const __nv_bfloat162* p0, const __nv_bfloat162* p1) -> float {
                uint32_t w00 = s_e2m1_pair[lo & 0xFFu];
                uint32_t w10 = s_e2m1_pair[hi & 0xFFu];
                __nv_bfloat162 s0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w00), p0[0]);
                __nv_bfloat162 s1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w10), p1[0]);
                #pragma unroll
                for (int p = 1; p < 4; ++p) {
                    uint32_t wa = s_e2m1_pair[(lo >> (p * 8)) & 0xFFu];
                    uint32_t wb = s_e2m1_pair[(hi >> (p * 8)) & 0xFFu];
                    s0 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&wa), p0[p], s0);
                    s1 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&wb), p1[p], s1);
                }
                float2 f0 = __bfloat1622float2(s0);
                float2 f1 = __bfloat1622float2(s1);
                return (f0.x + f0.y) + (f1.x + f1.y);
            };
            acc = fmaf(dot16_lut(w16.x, w16.y,
                                 reinterpret_cast<const __nv_bfloat162*>(&x0),
                                 reinterpret_cast<const __nv_bfloat162*>(&x1)),
                       q4_fp8_e4m3_to_f32(sc2 & 0xFFu), acc);
            acc = fmaf(dot16_lut(w16.z, w16.w,
                                 reinterpret_cast<const __nv_bfloat162*>(&x2),
                                 reinterpret_cast<const __nv_bfloat162*>(&x3)),
                       q4_fp8_e4m3_to_f32(sc2 >> 8), acc);
#else
            acc = fmaf(q4_nvfp4_dot16_bf16_hc(w16.x, w16.y,
                                              reinterpret_cast<const __nv_bfloat162*>(&x0),
                                              reinterpret_cast<const __nv_bfloat162*>(&x1)),
                       q4_fp8_e4m3_to_f32(sc2 & 0xFFu), acc);
            acc = fmaf(q4_nvfp4_dot16_bf16_hc(w16.z, w16.w,
                                              reinterpret_cast<const __nv_bfloat162*>(&x2),
                                              reinterpret_cast<const __nv_bfloat162*>(&x3)),
                       q4_fp8_e4m3_to_f32(sc2 >> 8), acc);
#endif
        }
        acc = q4_warp_sum(acc);
        if (lane == 0) smem[wid] = acc;
        __syncthreads();
        if (ltid == 0) {
            float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            hc_down_out[r] = __float2bfloat16(q4_silu(tot * (gscale / (float)hc_count)));
        }
    } else if (w_inj_bf16) {
        int s = r - hc_lowrank;
        int K8 = hc_D >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_inj_bf16 + (size_t)s * hc_D);
        const uint4* x4 = reinterpret_cast<const uint4*>(x_norm);
        for (int i = ltid; i < K8; i += 128) {
            uint4 wv = __ldcs(&w4[i]);
            uint4 xv = __ldg(&x4[i]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wb[j]);
                float2 xf = __bfloat1622float2(xb[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        acc = q4_warp_sum(acc);
        if (lane == 0) smem[wid] = acc;
        __syncthreads();
        if (ltid == 0) {
            float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            hc_inj_out[s] = __float2bfloat16(tot);
        }
    }
}

void launch_qwen4_hc_down_silu_inj_nvfp4(
    const __nv_bfloat16* x_norm,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    const __nv_bfloat16* w_inj_bf16,
    __nv_bfloat16* hc_down_out, __nv_bfloat16* hc_inj_out,
    int T, int hc_count, int hc_lowrank, int hc_D, cudaStream_t stream,
    float gscale) {
    if (T == 1) {
        int total_r = hc_lowrank + (w_inj_bf16 ? hc_count : 0);
        qwen4_hc_down_silu_inj_nvfp4_t1_kernel<<<total_r, 128, 0, stream>>>(
            x_norm, w_down_fp4, w_down_sc, w_inj_bf16, hc_down_out, hc_inj_out,
            hc_count, hc_lowrank, hc_D, gscale);
        return;
    }
    dim3 grid(hc_lowrank + (w_inj_bf16 ? hc_count : 0), (T + 7) / 8);
    qwen4_hc_down_silu_inj_nvfp4_kernel<<<grid, 128, 0, stream>>>(
        x_norm, w_down_fp4, w_down_sc, w_inj_bf16, hc_down_out, hc_inj_out,
        T, hc_count, hc_lowrank, hc_D, gscale);
}

__global__ void qwen4_hc_up_mix_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_sc,
    __nv_bfloat16* __restrict__ mixed_out,
    int T, int hc_count, int D, float gscale) {
    // Specialized for hc_lowrank == 256 (K_s == 16): 8 half-warps (16 threads each) per block
    int m0 = blockIdx.y * 8;
    if (m0 >= T) return;
    int m_cnt = (T - m0 < 8) ? (T - m0) : 8;
    int tid = threadIdx.x;

    __shared__ __nv_bfloat16 s_down[8][256];
    // Load m_cnt * 256 BF16 = m_cnt * 32 uint4s across 128 threads
    int total_u4 = m_cnt * 32;
    for (int idx = tid; idx < total_u4; idx += 128) {
        int m = idx >> 5;
        int c8 = (idx & 31) << 3;
        *reinterpret_cast<uint4*>(&s_down[m][c8]) =
            *reinterpret_cast<const uint4*>(hc_down + (size_t)(m0 + m) * 256 + c8);
    }
    __syncthreads();

    int hw = tid >> 4;     // 0..7
    int lane16 = tid & 15; // 0..15 -> 1 NVFP4 group of 16
    int d = blockIdx.x * 8 + hw;
    if (d >= D) return;

    float mix_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < hc_count; ++s) {
        size_t n = (size_t)s * D + d;
        uint2 w8 = __ldcs(reinterpret_cast<const uint2*>(w_up_fp4 + n * 128 + lane16 * 8));
        float sc = q4_fp8_e4m3_to_f32(w_up_sc[n * 16 + lane16]);
        __nv_bfloat162 wb[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            wb[p]     = q4_e2m1x2_to_bf16x2((w8.x >> (p * 8)) & 0xFFu);
            wb[4 + p] = q4_e2m1x2_to_bf16x2((w8.y >> (p * 8)) & 0xFFu);
        }
        int k_off = lane16 * 16;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                const uint4* xp = reinterpret_cast<const uint4*>(&s_down[m][k_off]);
                uint4 x0 = xp[0];
                uint4 x1 = xp[1];
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                __nv_bfloat162 s2 = __hmul2(wb[0], p0[0]);
                #pragma unroll
                for (int i = 1; i < 4; ++i) s2 = __hfma2(wb[i], p0[i], s2);
                #pragma unroll
                for (int i = 0; i < 4; ++i) s2 = __hfma2(wb[4 + i], p1[i], s2);
                float2 sf = __bfloat1622float2(s2);
                float val = (sf.x + sf.y) * sc;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    val += __shfl_down_sync(0xFFFFFFFFu, val, off, 16);
                }
                if (lane16 == 0) {
                    float up_v = val * gscale;
                    float xn = __bfloat162float(x_norm[((size_t)(m0 + m) * hc_count + s) * D + d]);
                    mix_acc[m] += q4_sigmoid(up_v) * xn;
                }
            }
        }
    }
    if (lane16 == 0) {
        float inv_hc = 1.0f / (float)hc_count;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                mixed_out[(size_t)(m0 + m) * D + d] = __float2bfloat16(mix_acc[m] * inv_hc);
            }
        }
    }
}

// SPEC-17C: 1-wave T=1 fused NVFP4 HC up + sigmoid mix (uint4 16B coalesced + FP32 accumulation)
__global__ void qwen4_hc_up_mix_nvfp4_t1_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_sc,
    __nv_bfloat16* __restrict__ mixed_out,
    int hc_count, int D, float gscale) {
    int tid = threadIdx.x; // 0..127
    __shared__ __nv_bfloat162 s_down[128];
    s_down[tid] = *reinterpret_cast<const __nv_bfloat162*>(hc_down + tid * 2);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 870)
    __shared__ uint32_t s_e2m1_pair[256];
    for (int i = tid; i < 256; i += 128) {
        s_e2m1_pair[i] = q4_e2m1_nib_to_bf16_u16((uint32_t)i & 0xFu) |
                         (q4_e2m1_nib_to_bf16_u16(((uint32_t)i >> 4) & 0xFu) << 16);
    }
#endif
    __syncthreads();

    int hw = tid >> 4;     // 0..7
    int lane16 = tid & 15; // 0..15 -> 1 NVFP4 group of 16
    int d = blockIdx.x * 8 + hw;
    if (d >= D) return;

    const __nv_bfloat162* xp = &s_down[lane16 * 8];
    __nv_bfloat162 p0[4] = {xp[0], xp[1], xp[2], xp[3]};
    __nv_bfloat162 p1[4] = {xp[4], xp[5], xp[6], xp[7]};

    float mix_acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        size_t n = (size_t)s * D + d;
        uint2 w8 = __ldcs(reinterpret_cast<const uint2*>(w_up_fp4 + n * 128 + lane16 * 8));
        float sc = q4_fp8_e4m3_to_f32(__ldcs(&w_up_sc[n * 16 + lane16]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 870)
        uint32_t w00 = s_e2m1_pair[w8.x & 0xFFu];
        uint32_t w10 = s_e2m1_pair[w8.y & 0xFFu];
        __nv_bfloat162 s0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w00), p0[0]);
        __nv_bfloat162 s1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w10), p1[0]);
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            uint32_t wa = s_e2m1_pair[(w8.x >> (p * 8)) & 0xFFu];
            uint32_t wb = s_e2m1_pair[(w8.y >> (p * 8)) & 0xFFu];
            s0 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&wa), p0[p], s0);
            s1 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&wb), p1[p], s1);
        }
        float2 f0 = __bfloat1622float2(s0);
        float2 f1 = __bfloat1622float2(s1);
        float val = ((f0.x + f0.y) + (f1.x + f1.y)) * sc;
#else
        float val = q4_nvfp4_dot16_bf16_hc(w8.x, w8.y, p0, p1) * sc;
#endif
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off, 16);
        }
        if (lane16 == 0) {
            float up_v = val * gscale;
            float xn = __bfloat162float(x_norm[(size_t)s * D + d]);
            mix_acc += q4_sigmoid(up_v) * xn;
        }
    }
    if (lane16 == 0) {
        mixed_out[d] = __float2bfloat16(mix_acc * (1.0f / (float)hc_count));
    }
}

void launch_qwen4_hc_up_mix_nvfp4(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* hc_down,
    const uint8_t* w_up_fp4, const uint8_t* w_up_sc,
    __nv_bfloat16* mixed_out,
    int T, int hc_count, int hc_lowrank, int D, cudaStream_t stream,
    float gscale) {
    (void)hc_lowrank;
    if (T == 1) {
        qwen4_hc_up_mix_nvfp4_t1_kernel<<<(D + 7) / 8, 128, 0, stream>>>(
            x_norm, hc_down, w_up_fp4, w_up_sc, mixed_out, hc_count, D, gscale);
        return;
    }
    dim3 grid((D + 7) / 8, (T + 7) / 8);
    qwen4_hc_up_mix_nvfp4_kernel<<<grid, 128, 0, stream>>>(
        x_norm, hc_down, w_up_fp4, w_up_sc, mixed_out, T, hc_count, D, gscale);
}

// Fused lossless BF16 HC down + SiLU(x / hc) + optional block_inject (T <= 8, FP32 accumulation)
// 2 rows per 256-thread block -> 130 blocks <= 188 SMs (1 single wave at T=1..8!)
__global__ void qwen4_hc_down_silu_inj_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ w_down_bf16,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    __nv_bfloat16* __restrict__ hc_down_out,
    __nv_bfloat16* __restrict__ hc_inj_out,
    int T, int hc_count, int hc_lowrank, int hc_D) {
    int sub = threadIdx.x >> 7;   // 0 or 1
    int ltid = threadIdx.x & 127; // 0..127
    int wid = ltid >> 5;          // 0..3
    int lane = ltid & 31;
    int r = blockIdx.x * 2 + sub;
    int total_r = hc_lowrank + (w_inj_bf16 ? hc_count : 0);
    if (r >= total_r) return;

    int K8 = hc_D >> 3;
    const uint4* w4 = (r < hc_lowrank)
        ? reinterpret_cast<const uint4*>(w_down_bf16 + (size_t)r * hc_D)
        : reinterpret_cast<const uint4*>(w_inj_bf16 + (size_t)(r - hc_lowrank) * hc_D);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = ltid; i < K8; i += 128) {
        uint4 wv = __ldcs(&w4[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < T) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_norm + (size_t)m * hc_D) + i);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xb[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                    acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
                }
            }
        }
    }
    __shared__ float smem[2][4][8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < T) {
            float v = q4_warp_sum(acc[m]);
            if (lane == 0) smem[sub][wid][m] = v;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < T) {
        float tot = (smem[sub][0][lane] + smem[sub][1][lane]) + (smem[sub][2][lane] + smem[sub][3][lane]);
        if (r < hc_lowrank) {
            float tot_bf16 = __bfloat162float(__float2bfloat16(tot));
            hc_down_out[(size_t)lane * hc_lowrank + r] = __float2bfloat16(q4_silu(tot_bf16 * (1.0f / (float)hc_count)));
        } else {
            hc_inj_out[(size_t)lane * hc_count + (r - hc_lowrank)] = __float2bfloat16(tot);
        }
    }
}

// Dedicated T=1 lossless BF16 HC down + SiLU(x/hc) + optional block_inject (1 row per 128-thread block -> 260 blocks across 188 SMs)
__global__ void qwen4_hc_down_silu_inj_bf16_t1_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ w_down_bf16,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    __nv_bfloat16* __restrict__ hc_down_out,
    __nv_bfloat16* __restrict__ hc_inj_out,
    int hc_count, int hc_lowrank, int hc_D) {
    int ltid = threadIdx.x; // 0..127
    int wid = ltid >> 5;
    int lane = ltid & 31;
    int r = blockIdx.x;
    int total_r = hc_lowrank + (w_inj_bf16 ? hc_count : 0);
    if (r >= total_r) return;

    int K8 = hc_D >> 3;
    const uint4* w4 = (r < hc_lowrank)
        ? reinterpret_cast<const uint4*>(w_down_bf16 + (size_t)r * hc_D)
        : reinterpret_cast<const uint4*>(w_inj_bf16 + (size_t)(r - hc_lowrank) * hc_D);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_norm);

    float acc = 0.0f;
    for (int i = ltid; i < K8; i += 128) {
        uint4 wv = __ldcs(&w4[i]);
        uint4 xv = __ldg(&x4[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float2 xf = __bfloat1622float2(xb[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    __shared__ float smem[4];
    acc = q4_warp_sum(acc);
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (ltid == 0) {
        float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
        if (r < hc_lowrank) {
            float tot_bf16 = __bfloat162float(__float2bfloat16(tot));
            hc_down_out[r] = __float2bfloat16(q4_silu(tot_bf16 * (1.0f / (float)hc_count)));
        } else {
            hc_inj_out[r - hc_lowrank] = __float2bfloat16(tot);
        }
    }
}

void launch_qwen4_hc_down_silu_inj_bf16(
    const __nv_bfloat16* x_norm,
    const __nv_bfloat16* w_down_bf16,
    const __nv_bfloat16* w_inj_bf16,
    __nv_bfloat16* hc_down_out, __nv_bfloat16* hc_inj_out,
    int T, int hc_count, int hc_lowrank, int hc_D, cudaStream_t stream) {
    int total_r = hc_lowrank + (w_inj_bf16 ? hc_count : 0);
    if (T == 1) {
        qwen4_hc_down_silu_inj_bf16_t1_kernel<<<total_r, 128, 0, stream>>>(
            x_norm, w_down_bf16, w_inj_bf16, hc_down_out, hc_inj_out,
            hc_count, hc_lowrank, hc_D);
        return;
    }
    qwen4_hc_down_silu_inj_bf16_kernel<<<(total_r + 1) / 2, 256, 0, stream>>>(
        x_norm, w_down_bf16, w_inj_bf16, hc_down_out, hc_inj_out,
        T, hc_count, hc_lowrank, hc_D);
}

// Fused lossless BF16 HC up (K=256) + sigmoid-weighted stream mix (T <= 8, zero d_hc_up DRAM traffic)
// 16 cols per 256-thread block (16 half-warps, each lane owns 2 uint4 = 16 BF16s) -> 128 blocks <= 188 SMs!
__global__ void qwen4_hc_up_mix_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    const __nv_bfloat16* __restrict__ w_up_bf16,
    __nv_bfloat16* __restrict__ mixed_out,
    int T, int hc_count, int D) {
    int tid = threadIdx.x; // 0..255
    __shared__ uint4 s_down[8][32]; // 8 * 256 BF16 = 4 KB
    int total_u4 = T * 32;
    for (int idx = tid; idx < total_u4; idx += 256) {
        int m = idx >> 5;
        int c = idx & 31;
        s_down[m][c] = *reinterpret_cast<const uint4*>(hc_down + (size_t)m * 256 + c * 8);
    }
    __syncthreads();

    int hw = tid >> 4;     // 0..15
    int lane16 = tid & 15; // 0..15 -> 2 uint4s = 16 BF16 elements
    int d = blockIdx.x * 16 + hw;
    if (d >= D) return;

    float mix_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < hc_count; ++s) {
        size_t n = (size_t)s * D + d;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_up_bf16 + n * 256);
        uint4 w0 = __ldcs(&w4[lane16 * 2]);
        uint4 w1 = __ldcs(&w4[lane16 * 2 + 1]);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float2 wf0[4], wf1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf0[j] = __bfloat1622float2(wb0[j]);
            wf1[j] = __bfloat1622float2(wb1[j]);
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < T) {
                uint4 x0 = s_down[m][lane16 * 2];
                uint4 x1 = s_down[m][lane16 * 2 + 1];
                const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float val = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf0 = __bfloat1622float2(xb0[j]);
                    float2 xf1 = __bfloat1622float2(xb1[j]);
                    val = fmaf(wf0[j].x, xf0.x, val);
                    val = fmaf(wf0[j].y, xf0.y, val);
                    val = fmaf(wf1[j].x, xf1.x, val);
                    val = fmaf(wf1[j].y, xf1.y, val);
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    val += __shfl_down_sync(0xFFFFFFFFu, val, off, 16);
                }
                if (lane16 == 0) {
                    float val_bf16 = __bfloat162float(__float2bfloat16(val));
                    float xn = __bfloat162float(x_norm[((size_t)m * hc_count + s) * D + d]);
                    mix_acc[m] += q4_sigmoid(val_bf16) * xn;
                }
            }
        }
    }
    if (lane16 == 0) {
        float inv_hc = 1.0f / (float)hc_count;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < T) mixed_out[(size_t)m * D + d] = __float2bfloat16(mix_acc[m] * inv_hc);
        }
    }
}

// Dedicated T=1 lossless BF16 HC up + sigmoid mix (8 cols per 128-thread block -> 256 blocks across 188 SMs)
__global__ void qwen4_hc_up_mix_bf16_t1_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    const __nv_bfloat16* __restrict__ w_up_bf16,
    __nv_bfloat16* __restrict__ mixed_out,
    int hc_count, int D) {
    int tid = threadIdx.x; // 0..127
    __shared__ uint4 s_down[32]; // 256 BF16 = 512 B
    if (tid < 32) {
        s_down[tid] = *reinterpret_cast<const uint4*>(hc_down + tid * 8);
    }
    __syncthreads();

    int hw = tid >> 4;     // 0..7
    int lane16 = tid & 15; // 0..15 -> 2 uint4 = 16 BF16
    int d = blockIdx.x * 8 + hw;
    if (d >= D) return;

    uint4 x0 = s_down[lane16 * 2];
    uint4 x1 = s_down[lane16 * 2 + 1];
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    float2 xf0[4], xf1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        xf0[j] = __bfloat1622float2(xb0[j]);
        xf1[j] = __bfloat1622float2(xb1[j]);
    }

    float mix_acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        size_t n = (size_t)s * D + d;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_up_bf16 + n * 256);
        uint4 w0 = __ldcs(&w4[lane16 * 2]);
        uint4 w1 = __ldcs(&w4[lane16 * 2 + 1]);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float val = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf0 = __bfloat1622float2(wb0[j]);
            float2 wf1 = __bfloat1622float2(wb1[j]);
            val = fmaf(wf0.x, xf0[j].x, val);
            val = fmaf(wf0.y, xf0[j].y, val);
            val = fmaf(wf1.x, xf1[j].x, val);
            val = fmaf(wf1.y, xf1[j].y, val);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off, 16);
        }
        if (lane16 == 0) {
            float val_bf16 = __bfloat162float(__float2bfloat16(val));
            float xn = __bfloat162float(x_norm[(size_t)s * D + d]);
            mix_acc += q4_sigmoid(val_bf16) * xn;
        }
    }
    if (lane16 == 0) {
        mixed_out[d] = __float2bfloat16(mix_acc * (1.0f / (float)hc_count));
    }
}

void launch_qwen4_hc_up_mix_bf16(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* hc_down,
    const __nv_bfloat16* w_up_bf16,
    __nv_bfloat16* mixed_out,
    int T, int hc_count, int hc_lowrank, int D, cudaStream_t stream) {
    (void)hc_lowrank;
    if (T == 1) {
        qwen4_hc_up_mix_bf16_t1_kernel<<<(D + 7) / 8, 128, 0, stream>>>(
            x_norm, hc_down, w_up_bf16, mixed_out, hc_count, D);
        return;
    }
    qwen4_hc_up_mix_bf16_kernel<<<(D + 15) / 16, 256, 0, stream>>>(
        x_norm, hc_down, w_up_bf16, mixed_out, T, hc_count, D);
}

// Fused HC up-proj + sigmoid mix for prefill (T >= 32, hc_count=4, hc_lowrank=256, D % 64 == 0, BF16 TC)
// Grid: (D / 64, (T + 31) / 32), Block: 128 threads (4 warps: 2 along T x 2 along D)
__global__ void qwen4_hc_up_mix_tc_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ mixed_out,
    int T, int D) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int d0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0..3
    const int lane = tid & 31;      // 0..31
    const int grp_id = lane >> 2;   // 0..7
    const int tid_in = lane & 3;    // 0..3
    const int wt = wid >> 1;        // 0..1 (16 tokens)
    const int wd = wid & 1;         // 0..1 (32 features = 4 x 8)

    __shared__ __nv_bfloat16 s_A[32][264]; // 16,896 B: hc_down[32, 256]
    __shared__ __nv_bfloat16 s_B[64][72];  //  9,216 B: w_up[64, 64]

    // Load hc_down[t0..t0+31, 0..255] ONCE (32 * 32 = 1024 uint4 -> 8 per thread)
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int u = step * 128 + tid;
        int r = u >> 5;
        int k8 = u & 31;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t0 + r < T) {
            v = *reinterpret_cast<const uint4*>(hc_down + (size_t)(t0 + r) * 256 + k8 * 8);
        }
        *reinterpret_cast<uint4*>(&s_A[r][k8 * 8]) = v;
    }

    float mix_acc[4][4] = {{0.f}};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float up_acc[4][4] = {{0.f}};
        const __nv_bfloat16* w_s = w_up + (size_t)(s * D + d0) * 256;

        #pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 64) {
            // Load w_s[0..63, k0..k0+63] into s_B (64 * 8 = 512 uint4 -> 4 per thread)
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int u = step * 128 + tid;
                int n = u >> 3;
                int k8 = u & 7;
                *reinterpret_cast<uint4*>(&s_B[n][k8 * 8]) =
                    *reinterpret_cast<const uint4*>(w_s + (size_t)n * 256 + k0 + k8 * 8);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                int ka = k0 + kk + tid_in * 2;
                int kb = kk + tid_in * 2;
                uint32_t a[4];
                int ar0 = wt * 16 + grp_id;
                int ar1 = ar0 + 8;
                a[0] = *reinterpret_cast<const uint32_t*>(&s_A[ar0][ka]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_A[ar1][ka]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_A[ar0][ka + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_A[ar1][ka + 8]);
                #pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    int n_row = wd * 32 + ci * 8 + grp_id;
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_B[n_row][kb]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_B[n_row][kb + 8]);
                    q4_mma_m16n8k16_bf16(up_acc[ci], a, b, up_acc[ci]);
                }
            }
            __syncthreads();
        }

        // Stage x_norm[t0..t0+31, s, d0..d0+63] into s_B (reusing 9.2 KB smem!) via coalesced uint4 loads
        // 32 rows x 8 uint4s = 256 uint4s -> 2 uint4s per thread
        __nv_bfloat16* s_X = &s_B[0][0]; // [32][64] = 4,096 B
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int u = step * 128 + tid;
            int r = u >> 3;
            int c8 = u & 7;
            uint4 xv = make_uint4(0, 0, 0, 0);
            if (t0 + r < T) {
                xv = *reinterpret_cast<const uint4*>(x_norm + ((size_t)(t0 + r) * 4 + s) * D + d0 + c8 * 8);
            }
            *reinterpret_cast<uint4*>(s_X + r * 64 + c8 * 8) = xv;
        }
        __syncthreads();

        // Apply sigmoid(up_acc) * s_X and accumulate
        int lr0 = wt * 16 + grp_id;
        int lr1 = lr0 + 8;
        #pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            int lc0 = wd * 32 + ci * 8 + tid_in * 2;
            uint32_t xraw0 = *reinterpret_cast<const uint32_t*>(s_X + lr0 * 64 + lc0);
            float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw0));
            mix_acc[ci][0] += q4_sigmoid(up_acc[ci][0]) * xf0.x;
            mix_acc[ci][1] += q4_sigmoid(up_acc[ci][1]) * xf0.y;

            uint32_t xraw1 = *reinterpret_cast<const uint32_t*>(s_X + lr1 * 64 + lc0);
            float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw1));
            mix_acc[ci][2] += q4_sigmoid(up_acc[ci][2]) * xf1.x;
            mix_acc[ci][3] += q4_sigmoid(up_acc[ci][3]) * xf1.y;
        }
        __syncthreads();
    }

    // Stage mixed_out[32][64] into s_B (4,096 B), then coalesced uint4 stores to global memory!
    __nv_bfloat16* s_out = &s_B[0][0];
    int lr0 = wt * 16 + grp_id;
    int lr1 = lr0 + 8;
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        int lc0 = wd * 32 + ci * 8 + tid_in * 2;
        *reinterpret_cast<__nv_bfloat162*>(s_out + lr0 * 64 + lc0) =
            __floats2bfloat162_rn(mix_acc[ci][0] * 0.25f, mix_acc[ci][1] * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(s_out + lr1 * 64 + lc0) =
            __floats2bfloat162_rn(mix_acc[ci][2] * 0.25f, mix_acc[ci][3] * 0.25f);
    }
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int u = step * 128 + tid;
        int r = u >> 3;
        int c8 = u & 7;
        if (t0 + r < T) {
            *reinterpret_cast<uint4*>(mixed_out + (size_t)(t0 + r) * D + d0 + c8 * 8) =
                *reinterpret_cast<const uint4*>(s_out + r * 64 + c8 * 8);
        }
    }
#endif
}

void launch_qwen4_hc_up_mix_tc(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* hc_down, const __nv_bfloat16* w_up,
    __nv_bfloat16* mixed_out, int T, int hc_count, int hc_lowrank, int D, cudaStream_t stream) {
    (void)hc_count; (void)hc_lowrank;
    dim3 grid(D / 64, (T + 31) / 32);
    qwen4_hc_up_mix_tc_kernel<<<grid, 128, 0, stream>>>(x_norm, hc_down, w_up, mixed_out, T, D);
}

// 3f. Fused T=1 cooperative HC kernel for >=128-SM Blackwell (hc=4, D=2048, lowrank=256)
// Uses 2*num_sms blocks x 128 threads (376 blocks on 188 SMs) for 100% 188-SM saturation in ALL phases!
template <bool USE_NVFP4>
__global__ void __launch_bounds__(128, 4) qwen4_hc_fused_t1_coop_kernel(
    __nv_bfloat16* __restrict__ hyper,
    __nv_bfloat16* __restrict__ hyper_norm,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_glogit,
    const __nv_bfloat16* __restrict__ hc_norm_w,
    const __nv_bfloat16* __restrict__ w_down_bf16,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_sc,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    const __nv_bfloat16* __restrict__ w_up_bf16,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_sc,
    __nv_bfloat16* __restrict__ hc_down_buf,
    __nv_bfloat16* __restrict__ hc_inj_buf,
    __nv_bfloat16* __restrict__ mixed_out,
    float eps) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int bid = blockIdx.x;
    const int gdim = gridDim.x;

    // Phase 0: [optional add_shared + hc_inject] + grouped RMSNorm (4 blocks x 128 threads = 16 elems/thread)
    if (bid < 4) {
        const int s = bid;
        float vf[16];
        float ss = 0.0f;
        float w = sub_out ? (2.0f * q4_sigmoid(__bfloat162float(hc_inj_buf[s]) * 0.25f)) : 0.0f;
        float sg = (sub_out && shared_out && shared_glogit) ? q4_sigmoid(__bfloat162float(shared_glogit[0])) : 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col8 = (tid + p * 128) * 8;
            const size_t hoff = (size_t)s * 2048 + col8;
            uint4 hv = *reinterpret_cast<const uint4*>(hyper + hoff);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            if (sub_out) {
                uint4 sv = *reinterpret_cast<const uint4*>(sub_out + col8);
                if (shared_out && shared_glogit) {
                    uint4 shv = *reinterpret_cast<const uint4*>(shared_out + col8);
                    __nv_bfloat162* sp2 = reinterpret_cast<__nv_bfloat162*>(&sv);
                    const __nv_bfloat162* shp2 = reinterpret_cast<const __nv_bfloat162*>(&shv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 sf0 = __bfloat1622float2(sp2[j]);
                        float2 shf = __bfloat1622float2(shp2[j]);
                        sp2[j] = __floats2bfloat162_rn(sf0.x + sg * shf.x, sf0.y + sg * shf.y);
                    }
                }
                const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
                uint4 hout;
                __nv_bfloat162* hob = reinterpret_cast<__nv_bfloat162*>(&hout);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 hf = __bfloat1622float2(hb[j]);
                    float2 sf = __bfloat1622float2(sb[j]);
                    hob[j] = __floats2bfloat162_rn(hf.x + w * sf.x, hf.y + w * sf.y);
                    float2 rf = __bfloat1622float2(hob[j]);
                    vf[p * 8 + 2 * j]     = rf.x;
                    vf[p * 8 + 2 * j + 1] = rf.y;
                    ss += rf.x * rf.x + rf.y * rf.y;
                }
                *reinterpret_cast<uint4*>(hyper + hoff) = hout;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 hf = __bfloat1622float2(hb[j]);
                    vf[p * 8 + 2 * j]     = hf.x;
                    vf[p * 8 + 2 * j + 1] = hf.y;
                    ss += hf.x * hf.x + hf.y * hf.y;
                }
            }
        }
        __shared__ float s_red[32];
        ss = q4_block_sum(ss, s_red);
        float inv = rsqrtf(ss * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col8 = (tid + p * 128) * 8;
            const size_t hoff = (size_t)s * 2048 + col8;
            uint4 wv = *reinterpret_cast<const uint4*>(hc_norm_w + hoff);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 nout;
            __nv_bfloat162* nob = reinterpret_cast<__nv_bfloat162*>(&nout);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wb[j]);
                nob[j] = __floats2bfloat162_rn(vf[p * 8 + 2 * j] * inv * (1.0f + wf.x),
                                               vf[p * 8 + 2 * j + 1] * inv * (1.0f + wf.y));
            }
            *reinterpret_cast<uint4*>(hyper_norm + hoff) = nout;
        }
    }
    grid.sync();

    // Phase 1: hc_down (256 rows) + optional hc_inj (4 rows), 1 row per 128-thread block (260 <= 376 -> 1 pass!)
    const int total_r = 256 + (w_inj_bf16 ? 4 : 0);
    __shared__ float s_p1[4];
    for (int r = bid; r < total_r; r += gdim) {
        float acc = 0.0f;
        if (r < 256) {
            if constexpr (USE_NVFP4) {
                const uint2* w_row = reinterpret_cast<const uint2*>(w_down_fp4 + (size_t)r * 4096);
                const uint8_t* sc_row = w_down_sc + (size_t)r * 512;
                const uint4* x4 = reinterpret_cast<const uint4*>(hyper_norm);
                #pragma unroll
                for (int blk = tid; blk < 512; blk += 128) {
                    uint2 w8 = __ldcs(&w_row[blk]);
                    float sc = q4_fp8_e4m3_to_f32(__ldcs(&sc_row[blk]));
                    uint4 x0 = __ldg(&x4[blk * 2]);
                    uint4 x1 = __ldg(&x4[blk * 2 + 1]);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    __half2 s2 = __hmul2(q4_e2m1x2_to_half2(w8.x & 0xFFu), q4_bf16x2_to_half2(p0[0]));
                    #pragma unroll
                    for (int p = 1; p < 4; ++p) s2 = __hfma2(q4_e2m1x2_to_half2((w8.x >> (p * 8)) & 0xFFu), q4_bf16x2_to_half2(p0[p]), s2);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) s2 = __hfma2(q4_e2m1x2_to_half2((w8.y >> (p * 8)) & 0xFFu), q4_bf16x2_to_half2(p1[p]), s2);
                    float2 sf = __half22float2(s2);
                    acc = fmaf(sf.x + sf.y, sc, acc);
                }
            } else {
                const uint4* w4 = reinterpret_cast<const uint4*>(w_down_bf16 + (size_t)r * 8192);
                const uint4* x4 = reinterpret_cast<const uint4*>(hyper_norm);
                #pragma unroll 4
                for (int i = tid; i < 1024; i += 128) {
                    uint4 wv = __ldcs(&w4[i]);
                    uint4 xv = __ldg(&x4[i]);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = __bfloat1622float2(wb[j]);
                        float2 xf = __bfloat1622float2(xb[j]);
                        acc = fmaf(wf.x, xf.x, acc);
                        acc = fmaf(wf.y, xf.y, acc);
                    }
                }
            }
            acc = q4_warp_sum(acc);
            if (lane == 0) s_p1[wid] = acc;
            __syncthreads();
            if (tid == 0) {
                float tot = (s_p1[0] + s_p1[1]) + (s_p1[2] + s_p1[3]);
                if constexpr (USE_NVFP4) {
                    hc_down_buf[r] = __float2bfloat16(q4_silu(tot * (kQ4Nvfp4InvScaleBoost * 0.25f)));
                } else {
                    float tot_bf16 = __bfloat162float(__float2bfloat16(tot));
                    hc_down_buf[r] = __float2bfloat16(q4_silu(tot_bf16 * 0.25f));
                }
            }
        } else if (w_inj_bf16) {
            int s = r - 256;
            const uint4* w4 = reinterpret_cast<const uint4*>(w_inj_bf16 + (size_t)s * 8192);
            const uint4* x4 = reinterpret_cast<const uint4*>(hyper_norm);
            #pragma unroll 4
            for (int i = tid; i < 1024; i += 128) {
                uint4 wv = __ldcs(&w4[i]);
                uint4 xv = __ldg(&x4[i]);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __bfloat1622float2(wb[j]);
                    float2 xf = __bfloat1622float2(xb[j]);
                    acc = fmaf(wf.x, xf.x, acc);
                    acc = fmaf(wf.y, xf.y, acc);
                }
            }
            acc = q4_warp_sum(acc);
            if (lane == 0) s_p1[wid] = acc;
            __syncthreads();
            if (tid == 0) {
                float tot = (s_p1[0] + s_p1[1]) + (s_p1[2] + s_p1[3]);
                hc_inj_buf[s] = __float2bfloat16(tot);
            }
        }
        __syncthreads();
    }
    grid.sync();

    // Phase 2: hc_up_mix (2048 cols, 8 half-warps per 128-thread block -> 256 <= 376 -> 1 pass!)
    __shared__ __half2 s_down_h2[128];
    __shared__ uint4 s_down_u4[32];
    if constexpr (USE_NVFP4) {
        s_down_h2[tid] = q4_bf16x2_to_half2(*reinterpret_cast<const __nv_bfloat162*>(hc_down_buf + tid * 2));
    } else {
        if (tid < 32) {
            s_down_u4[tid] = *reinterpret_cast<const uint4*>(hc_down_buf + tid * 8);
        }
    }
    __syncthreads();

    const int hw = tid >> 4;     // 0..7
    const int lane16 = tid & 15; // 0..15
    for (int d = bid * 8 + hw; d < 2048; d += gdim * 8) {
        float mix_acc = 0.0f;
        if constexpr (USE_NVFP4) {
            const __half2* xp = &s_down_h2[lane16 * 8];
            __half2 p0[4] = {xp[0], xp[1], xp[2], xp[3]};
            __half2 p1[4] = {xp[4], xp[5], xp[6], xp[7]};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                size_t n = (size_t)s * 2048 + d;
                uint2 w8 = __ldcs(reinterpret_cast<const uint2*>(w_up_fp4 + n * 128 + lane16 * 8));
                float sc = q4_fp8_e4m3_to_f32(__ldcs(&w_up_sc[n * 16 + lane16]));
                __half2 s2 = __hmul2(q4_e2m1x2_to_half2(w8.x & 0xFFu), p0[0]);
                #pragma unroll
                for (int p = 1; p < 4; ++p) s2 = __hfma2(q4_e2m1x2_to_half2((w8.x >> (p * 8)) & 0xFFu), p0[p], s2);
                #pragma unroll
                for (int p = 0; p < 4; ++p) s2 = __hfma2(q4_e2m1x2_to_half2((w8.y >> (p * 8)) & 0xFFu), p1[p], s2);
                float2 sf = __half22float2(s2);
                float val = (sf.x + sf.y) * sc;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off, 16);
                if (lane16 == 0) {
                    float up_v = val * kQ4Nvfp4InvScaleBoost;
                    float xn = __bfloat162float(hyper_norm[(size_t)s * 2048 + d]);
                    mix_acc += q4_sigmoid(up_v) * xn;
                }
            }
        } else {
            uint4 x0 = s_down_u4[lane16 * 2];
            uint4 x1 = s_down_u4[lane16 * 2 + 1];
            const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float2 xf0[4], xf1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                xf0[j] = __bfloat1622float2(xb0[j]);
                xf1[j] = __bfloat1622float2(xb1[j]);
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                size_t n = (size_t)s * 2048 + d;
                const uint4* w4 = reinterpret_cast<const uint4*>(w_up_bf16 + n * 256);
                uint4 w0 = __ldcs(&w4[lane16 * 2]);
                uint4 w1 = __ldcs(&w4[lane16 * 2 + 1]);
                const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
                const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
                float val = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf0 = __bfloat1622float2(wb0[j]);
                    float2 wf1 = __bfloat1622float2(wb1[j]);
                    val = fmaf(wf0.x, xf0[j].x, val);
                    val = fmaf(wf0.y, xf0[j].y, val);
                    val = fmaf(wf1.x, xf1[j].x, val);
                    val = fmaf(wf1.y, xf1[j].y, val);
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off, 16);
                if (lane16 == 0) {
                    float val_bf16 = __bfloat162float(__float2bfloat16(val));
                    float xn = __bfloat162float(hyper_norm[(size_t)s * 2048 + d]);
                    mix_acc += q4_sigmoid(val_bf16) * xn;
                }
            }
        }
        if (lane16 == 0) {
            mixed_out[d] = __float2bfloat16(mix_acc * 0.25f);
        }
    }
}

void launch_qwen4_hc_fused_t1_coop(
    __nv_bfloat16* hyper, __nv_bfloat16* hyper_norm,
    const __nv_bfloat16* sub_out, const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_glogit,
    const __nv_bfloat16* hc_norm_w,
    const __nv_bfloat16* w_down_bf16, const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    const __nv_bfloat16* w_inj_bf16,
    const __nv_bfloat16* w_up_bf16, const uint8_t* w_up_fp4, const uint8_t* w_up_sc,
    __nv_bfloat16* hc_down_buf, __nv_bfloat16* hc_inj_buf, __nv_bfloat16* mixed_out,
    int num_sms, float eps, bool use_nvfp4, cudaStream_t stream) {
    int blocks = num_sms * 2;
    if (blocks > 376) blocks = 376;
    if (blocks < 260) blocks = 260;
    void* args[] = {
        &hyper, &hyper_norm, &sub_out, &shared_out, &shared_glogit, &hc_norm_w,
        &w_down_bf16, &w_down_fp4, &w_down_sc, &w_inj_bf16,
        &w_up_bf16, &w_up_fp4, &w_up_sc,
        &hc_down_buf, &hc_inj_buf, &mixed_out, &eps
    };
    if (use_nvfp4) {
        cudaLaunchCooperativeKernel((const void*)qwen4_hc_fused_t1_coop_kernel<true>,
                                    dim3(blocks), dim3(128), args, 0, stream);
    } else {
        cudaLaunchCooperativeKernel((const void*)qwen4_hc_fused_t1_coop_kernel<false>,
                                    dim3(blocks), dim3(128), args, 0, stream);
    }
}

// 3g. SPEC-20B: Fused T=1 cooperative NVFP4 HC with custom gscale & exact FP32 accumulation (hc=4, D=2048, lowrank=256).
// Eliminates 2 kernel launches + keeps d_hyper_norm & d_hc_down L2-resident across all 3 HC phases on sm_80+.
__global__ void __launch_bounds__(128, 4) qwen4_hc_fused_t1_nvfp4_gs_coop_kernel(
    __nv_bfloat16* __restrict__ hyper,
    __nv_bfloat16* __restrict__ hyper_norm,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_glogit,
    const __nv_bfloat16* __restrict__ hc_norm_w,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_sc,
    float down_gscale,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_sc,
    float up_gscale,
    __nv_bfloat16* __restrict__ hc_down_buf,
    __nv_bfloat16* __restrict__ hc_inj_buf,
    __nv_bfloat16* __restrict__ mixed_out,
    float eps) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int bid = blockIdx.x;
    const int gdim = gridDim.x;

    // Phase 0: [optional add_shared + hc_inject] + grouped (1+w) RMSNorm (4 blocks x 128 threads, 0 register spills)
    if (bid < 4) {
        const int s = bid;
        float ss = 0.0f;
        const float w_inj = sub_out ? (2.0f * q4_sigmoid(__bfloat162float(hc_inj_buf[s]) * 0.25f)) : 0.0f;
        const float sg = (sub_out && shared_out && shared_glogit) ? q4_sigmoid(__bfloat162float(shared_glogit[0])) : 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col8 = (tid + p * 128) * 8;
            const size_t hoff = (size_t)s * 2048 + col8;
            uint4 hv = *reinterpret_cast<const uint4*>(hyper + hoff);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            if (sub_out) {
                uint4 sv = *reinterpret_cast<const uint4*>(sub_out + col8);
                if (shared_out && shared_glogit) {
                    uint4 shv = *reinterpret_cast<const uint4*>(shared_out + col8);
                    __nv_bfloat162* sp2 = reinterpret_cast<__nv_bfloat162*>(&sv);
                    const __nv_bfloat162* shp2 = reinterpret_cast<const __nv_bfloat162*>(&shv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 sf0 = __bfloat1622float2(sp2[j]);
                        float2 shf = __bfloat1622float2(shp2[j]);
                        sp2[j] = __floats2bfloat162_rn(sf0.x + sg * shf.x, sf0.y + sg * shf.y);
                    }
                }
                const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
                uint4 hout;
                __nv_bfloat162* hob = reinterpret_cast<__nv_bfloat162*>(&hout);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 hf = __bfloat1622float2(hb[j]);
                    float2 sf = __bfloat1622float2(sb[j]);
                    hob[j] = __floats2bfloat162_rn(hf.x + w_inj * sf.x, hf.y + w_inj * sf.y);
                    float2 rf = __bfloat1622float2(hob[j]);
                    ss = fmaf(rf.x, rf.x, ss);
                    ss = fmaf(rf.y, rf.y, ss);
                }
                *reinterpret_cast<uint4*>(hyper + hoff) = hout;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 hf = __bfloat1622float2(hb[j]);
                    ss = fmaf(hf.x, hf.x, ss);
                    ss = fmaf(hf.y, hf.y, ss);
                }
            }
        }
        __shared__ float s_red[32];
        ss = q4_block_sum(ss, s_red);
        const float inv = rsqrtf(ss * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col8 = (tid + p * 128) * 8;
            const size_t hoff = (size_t)s * 2048 + col8;
            uint4 hv = *reinterpret_cast<const uint4*>(hyper + hoff);
            uint4 wv = *reinterpret_cast<const uint4*>(hc_norm_w + hoff);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 nout;
            __nv_bfloat162* nob = reinterpret_cast<__nv_bfloat162*>(&nout);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hb[j]);
                float2 wf = __bfloat1622float2(wb[j]);
                nob[j] = __floats2bfloat162_rn(hf.x * inv * (1.0f + wf.x),
                                               hf.y * inv * (1.0f + wf.y));
            }
            *reinterpret_cast<uint4*>(hyper_norm + hoff) = nout;
        }
    }
    grid.sync();

    // Phase 1: hc_down (256 NVFP4 rows) + optional hc_inj (4 BF16 rows), exact FP32 accumulation
    const int total_r = 256 + (w_inj_bf16 ? 4 : 0);
    __shared__ float s_p1[4];
    for (int r = bid; r < total_r; r += gdim) {
        float acc = 0.0f;
        if (r < 256) {
            const uint4* w_row = reinterpret_cast<const uint4*>(w_down_fp4 + (size_t)r * 4096);
            const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w_down_sc + (size_t)r * 512);
            const uint4* x4 = reinterpret_cast<const uint4*>(hyper_norm);
            #pragma unroll
            for (int g = tid; g < 256; g += 128) {
                uint4 w16 = __ldcs(&w_row[g]);
                uint16_t sc2 = __ldcs(&sc_row[g]);
                uint4 x0 = __ldg(&x4[g * 4 + 0]);
                uint4 x1 = __ldg(&x4[g * 4 + 1]);
                uint4 x2 = __ldg(&x4[g * 4 + 2]);
                uint4 x3 = __ldg(&x4[g * 4 + 3]);
                acc = fmaf(q4_nvfp4_dot16_bf16_hc(w16.x, w16.y,
                                                  reinterpret_cast<const __nv_bfloat162*>(&x0),
                                                  reinterpret_cast<const __nv_bfloat162*>(&x1)),
                           q4_fp8_e4m3_to_f32(sc2 & 0xFFu), acc);
                acc = fmaf(q4_nvfp4_dot16_bf16_hc(w16.z, w16.w,
                                                  reinterpret_cast<const __nv_bfloat162*>(&x2),
                                                  reinterpret_cast<const __nv_bfloat162*>(&x3)),
                           q4_fp8_e4m3_to_f32(sc2 >> 8), acc);
            }
            acc = q4_warp_sum(acc);
            if (lane == 0) s_p1[wid] = acc;
            __syncthreads();
            if (tid == 0) {
                float tot = (s_p1[0] + s_p1[1]) + (s_p1[2] + s_p1[3]);
                hc_down_buf[r] = __float2bfloat16(q4_silu(tot * (down_gscale * 0.25f)));
            }
        } else if (w_inj_bf16) {
            const int s = r - 256;
            const uint4* w4 = reinterpret_cast<const uint4*>(w_inj_bf16 + (size_t)s * 8192);
            const uint4* x4 = reinterpret_cast<const uint4*>(hyper_norm);
            for (int i = tid; i < 1024; i += 128) {
                uint4 wv = __ldcs(&w4[i]);
                uint4 xv = __ldg(&x4[i]);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __bfloat1622float2(wb[j]);
                    float2 xf = __bfloat1622float2(xb[j]);
                    acc = fmaf(wf.x, xf.x, acc);
                    acc = fmaf(wf.y, xf.y, acc);
                }
            }
            acc = q4_warp_sum(acc);
            if (lane == 0) s_p1[wid] = acc;
            __syncthreads();
            if (tid == 0) {
                float tot = (s_p1[0] + s_p1[1]) + (s_p1[2] + s_p1[3]);
                hc_inj_buf[s] = __float2bfloat16(tot);
            }
        }
        __syncthreads();
    }
    grid.sync();

    // Phase 2: hc_up (K=256 NVFP4) + sigmoid-weighted stream mix (8 half-warps per 128-thread block)
    __shared__ __nv_bfloat162 s_down[128];
    s_down[tid] = *reinterpret_cast<const __nv_bfloat162*>(hc_down_buf + tid * 2);
    __syncthreads();

    const int hw = tid >> 4;     // 0..7
    const int lane16 = tid & 15; // 0..15 -> 1 NVFP4 group of 16
    const __nv_bfloat162* xp = &s_down[lane16 * 8];
    const __nv_bfloat162 p0[4] = {xp[0], xp[1], xp[2], xp[3]};
    const __nv_bfloat162 p1[4] = {xp[4], xp[5], xp[6], xp[7]};

    for (int d = bid * 8 + hw; d < 2048; d += gdim * 8) {
        float mix_acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t n = (size_t)s * 2048 + d;
            uint2 w8 = __ldcs(reinterpret_cast<const uint2*>(w_up_fp4 + n * 128 + lane16 * 8));
            float sc = q4_fp8_e4m3_to_f32(__ldcs(&w_up_sc[n * 16 + lane16]));
            float val = q4_nvfp4_dot16_bf16_hc(w8.x, w8.y, p0, p1) * sc;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                val += __shfl_down_sync(0xFFFFFFFFu, val, off, 16);
            }
            if (lane16 == 0) {
                float up_v = val * up_gscale;
                float xn = __bfloat162float(hyper_norm[(size_t)s * 2048 + d]);
                mix_acc += q4_sigmoid(up_v) * xn;
            }
        }
        if (lane16 == 0) {
            mixed_out[d] = __float2bfloat16(mix_acc * 0.25f);
        }
    }
}

int qwen4_hc_fused_t1_nvfp4_gs_coop_blocks(int num_sms) {
    if (const char* no_coop = std::getenv("WARPGRID_Q4_NO_HC_COOP")) {
        if (std::atoi(no_coop) != 0) return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int coop_ok = 0;
    if (cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess || !coop_ok) {
        return 0;
    }
    int max_b = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_b, qwen4_hc_fused_t1_nvfp4_gs_coop_kernel, 128, 0) != cudaSuccess || max_b <= 0) {
        return 0;
    }
    int blocks = num_sms * max_b;
    if (blocks > 260) blocks = 260;
    return (blocks >= 4) ? blocks : 0;
}

void launch_qwen4_hc_fused_t1_nvfp4_gs_coop(
    __nv_bfloat16* hyper, __nv_bfloat16* hyper_norm,
    const __nv_bfloat16* sub_out, const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_glogit,
    const __nv_bfloat16* hc_norm_w,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc, float down_gscale,
    const __nv_bfloat16* w_inj_bf16,
    const uint8_t* w_up_fp4, const uint8_t* w_up_sc, float up_gscale,
    __nv_bfloat16* hc_down_buf, __nv_bfloat16* hc_inj_buf, __nv_bfloat16* mixed_out,
    int coop_blocks, float eps, cudaStream_t stream) {
    void* args[] = {
        &hyper, &hyper_norm, &sub_out, &shared_out, &shared_glogit, &hc_norm_w,
        &w_down_fp4, &w_down_sc, &down_gscale, &w_inj_bf16,
        &w_up_fp4, &w_up_sc, &up_gscale,
        &hc_down_buf, &hc_inj_buf, &mixed_out, &eps
    };
    cudaLaunchCooperativeKernel((const void*)qwen4_hc_fused_t1_nvfp4_gs_coop_kernel,
                                dim3(coop_blocks), dim3(128), args, 0, stream);
}

void launch_qwen4_hc_inject_rmsnorm(
    __nv_bfloat16* hyper, const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits, const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* hyper_norm_out,
    int T, int hc_count, int D, float eps, cudaStream_t stream,
    uint8_t* mxfp8_out, uint8_t* mxfp8_sc_out,
    const void* rdma_recv_base, const RdmaCtrlBlock* rdma_ctrl,
    size_t rdma_slot_bytes,
    const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_glogit) {
    if (D == 2048) {
        int T_grid = mxfp8_out ? (((T + 15) / 16) * 16) : T;
        qwen4_hc_inject_rmsnorm_vec2048_kernel<<<dim3(T_grid, hc_count), 256, 0, stream>>>(
            hyper, sub_out, inj_logits, next_norm_w, hyper_norm_out, T, hc_count, eps,
            mxfp8_out, mxfp8_sc_out,
            reinterpret_cast<const uint8_t*>(rdma_recv_base), rdma_ctrl, rdma_slot_bytes,
            shared_out, shared_glogit);
        return;
    }
    launch_qwen4_hc_inject(hyper, sub_out, inj_logits, hyper, T, hc_count, D, stream);
    launch_qwen4_rmsnorm(hyper, next_norm_w, hyper_norm_out, T, hc_count * D, D, eps, stream);
}

__global__ void qwen4_rdma_exchange_small_kernel(
    const __nv_bfloat16* __restrict__ buf,
    uint8_t* __restrict__ send_base,
    RdmaCtrlBlock* __restrict__ ctrl,
    size_t count,
    size_t slot_bytes) {
    __shared__ uint32_t s_seq;
    __shared__ int s_err;
    if (threadIdx.x == 0) {
        uint32_t err = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(err) : "l"(&ctrl->error_flag) : "memory");
        s_err = (err != 0u) ? 1 : 0;
        s_seq = ctrl->gpu_seq;
    }
    __syncthreads();
    if (s_err) return;
    const uint32_t seq = s_seq;
    const uint32_t tag = seq + 1u;
    const uint32_t slot = seq & 1u;
    __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(send_base + (size_t)slot * slot_bytes);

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
        __threadfence_system();
    }
}

__global__ void qwen4_rdma_copy_to_send_kernel(
    const __nv_bfloat16* __restrict__ buf,
    uint8_t* __restrict__ send_base,
    const RdmaCtrlBlock* __restrict__ ctrl,
    size_t count,
    size_t slot_bytes) {
    if (ctrl->error_flag != 0u) return;
    const uint32_t seq = ctrl->gpu_seq;
    const uint32_t slot = seq & 1u;
    __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(send_base + (size_t)slot * slot_bytes);
    const size_t n_vec = count >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(buf);
    uint4* dst4 = reinterpret_cast<uint4*>(sp);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        dst4[i] = src4[i];
    }
}

__global__ void qwen4_rdma_signal_wait_kernel(
    RdmaCtrlBlock* __restrict__ ctrl,
    size_t count) {
    if (threadIdx.x != 0) return;
    uint32_t err0 = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(err0) : "l"(&ctrl->error_flag) : "memory");
    if (err0 != 0u) return;
    const uint32_t seq = ctrl->gpu_seq;
    const uint32_t tag = seq + 1u;
    const uint32_t slot = seq & 1u;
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
    __threadfence_system();
}

__global__ void qwen4_rdma_add_recv_kernel(
    __nv_bfloat16* __restrict__ buf,
    const uint8_t* __restrict__ recv_base,
    const RdmaCtrlBlock* __restrict__ ctrl,
    size_t count,
    size_t slot_bytes) {
    if (ctrl->error_flag != 0u) return;
    const uint32_t slot = (ctrl->gpu_seq - 1u) & 1u;
    const __nv_bfloat16* rp = reinterpret_cast<const __nv_bfloat16*>(recv_base + (size_t)slot * slot_bytes);
    const size_t n_vec = count >> 3;
    uint4* dst4 = reinterpret_cast<uint4*>(buf);
    const uint4* r4 = reinterpret_cast<const uint4*>(rp);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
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
}

void launch_qwen4_rdma_exchange_bf16(
    const __nv_bfloat16* buf,
    void* d_send_buf,
    RdmaCtrlBlock* d_ctrl,
    size_t count,
    size_t slot_bytes,
    cudaStream_t stream) {
    if (count == 0) return;
    const bool vec_ok = ((reinterpret_cast<uintptr_t>(buf) & 15u) == 0u) && ((count & 7u) == 0u);
    if (!vec_ok || count * 2u <= 8192u) {
        qwen4_rdma_exchange_small_kernel<<<1, 256, 0, stream>>>(
            buf, reinterpret_cast<uint8_t*>(d_send_buf), d_ctrl, count, slot_bytes);
    } else {
        size_t n_vec = count >> 3;
        int blocks = (int)std::min<size_t>(48, (n_vec + 255) / 256);
        qwen4_rdma_copy_to_send_kernel<<<blocks, 256, 0, stream>>>(
            buf, reinterpret_cast<uint8_t*>(d_send_buf), d_ctrl, count, slot_bytes);
        qwen4_rdma_signal_wait_kernel<<<1, 32, 0, stream>>>(d_ctrl, count);
    }
}

void launch_qwen4_rdma_add_bf16(
    __nv_bfloat16* buf,
    const void* d_recv_buf,
    const RdmaCtrlBlock* d_ctrl,
    size_t count,
    size_t slot_bytes,
    cudaStream_t stream) {
    if (count == 0) return;
    size_t n_vec = count >> 3;
    int blocks = (int)std::min<size_t>(48, (n_vec + 255) / 256);
    qwen4_rdma_add_recv_kernel<<<blocks, 256, 0, stream>>>(
        buf, reinterpret_cast<const uint8_t*>(d_recv_buf), d_ctrl, count, slot_bytes);
}

__global__ void qwen4_split_2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_a,
    __nv_bfloat16* __restrict__ dst_b,
    int T, int dim_a, int dim_b) {
    int total = dim_a + dim_b;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * total) return;
    int t = idx / total;
    int c = idx - t * total;
    if (c < dim_a) dst_a[(size_t)t * dim_a + c] = src[idx];
    else           dst_b[(size_t)t * dim_b + (c - dim_a)] = src[idx];
}

__global__ void qwen4_split_2d_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_a,
    __nv_bfloat16* __restrict__ dst_b,
    int T, int dim_a8, int dim_b8) {
    int tot8 = dim_a8 + dim_b8;
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx8 >= T * tot8) return;
    int t = idx8 / tot8;
    int c8 = idx8 - t * tot8;
    uint4 v = reinterpret_cast<const uint4*>(src)[idx8];
    if (c8 < dim_a8) reinterpret_cast<uint4*>(dst_a)[(size_t)t * dim_a8 + c8] = v;
    else             reinterpret_cast<uint4*>(dst_b)[(size_t)t * dim_b8 + (c8 - dim_a8)] = v;
}

void launch_qwen4_split_2d_bf16(
    const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
    int T, int dim_a, int dim_b, cudaStream_t stream) {
    if (((dim_a | dim_b) & 7) == 0) {
        int n8 = T * ((dim_a + dim_b) >> 3);
        qwen4_split_2d_bf16_vec8_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(
            src, dst_a, dst_b, T, dim_a >> 3, dim_b >> 3);
        return;
    }
    int n = T * (dim_a + dim_b);
    qwen4_split_2d_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst_a, dst_b, T, dim_a, dim_b);
}

__global__ void qwen4_swiglu_stacked_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int T, int inter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * inter) return;
    int t = idx / inter;
    int c = idx - t * inter;
    size_t row = (size_t)t * (2 * inter);
    float g = __bfloat162float(gate_up[row + c]);
    float u = __bfloat162float(gate_up[row + inter + c]);
    out[idx] = __float2bfloat16(q4_silu(g) * u);
}

void launch_qwen4_swiglu_stacked(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out,
    int T, int inter, cudaStream_t stream) {
    int n = T * inter;
    qwen4_swiglu_stacked_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate_up, out, T, inter);
}

__global__ void qwen4_repeat_hc_kernel(
    const __nv_bfloat16* __restrict__ embed, __nv_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * hc_count * D) return;
    int d = idx % D;
    int t = (idx / D) / hc_count;
    hyper_out[idx] = embed[(size_t)t * D + d];
}

void launch_qwen4_repeat_hc(
    const __nv_bfloat16* embed, __nv_bfloat16* hyper_out,
    int T, int hc_count, int D, cudaStream_t stream) {
    int n = T * hc_count * D;
    int threads = 256;
    qwen4_repeat_hc_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(embed, hyper_out, T, hc_count, D);
}

__global__ void qwen4_ple_staged_fp8_to_bf16_kernel(
    const uint8_t* __restrict__ d_staged_fp8,
    int n_elems,
    float weight_scale,
    __nv_bfloat16* __restrict__ d_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        uint8_t q8 = d_staged_fp8[idx];
        float val = q4_fp8_e4m3_to_f32(q8) * weight_scale;
        d_out[idx] = __float2bfloat16(val);
    }
}

void launch_qwen4_ple_staged_fp8_to_bf16(
    const uint8_t* d_staged_fp8, int n_elems, float weight_scale,
    __nv_bfloat16* d_out, cudaStream_t stream) {
    if (n_elems <= 0) return;
    int threads = 256;
    int blocks = (n_elems + threads - 1) / threads;
    qwen4_ple_staged_fp8_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        d_staged_fp8, n_elems, weight_scale, d_out);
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
    __nv_bfloat16* __restrict__ d_out) {
    // Grid: (T, 16), Block: 128 threads (1 head_dim_per_ngram = 128)
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;

    // Fetch token history at positions [t+2, t+1, t] in [hist0, hist1, tok[0..T-1]]
    auto get_hist = [&](int idx) -> int64_t {
        if (idx < 2) return d_slot_tok_hist[idx];
        return (int64_t)d_tokens[idx - 2];
    };
    int cur_idx = t + 2;
    int64_t s0 = get_hist(cur_idx);
    int64_t prev1 = get_hist(cur_idx - 1);
    int64_t prev2 = get_hist(cur_idx - 2);
    // _shift_right_ignore_eos: if prev1 == eos, segment starts at cur_idx -> both s1 and s2 = eos
    // if prev1 != eos and prev2 == eos, segment starts at cur_idx-1 -> s1 = prev1, s2 = eos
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
    __nv_bfloat16* d_out, cudaStream_t stream) {
    dim3 grid(T, 16);
    qwen4_ple_ngram_lookup_kernel<<<grid, 128, 0, stream>>>(
        d_tokens, T, eos_token_id, d_slot_tok_hist,
        d_layer_multipliers, d_head_vocab_sizes, d_head_offsets,
        d_shard_ptrs, rows_per_shard, weight_scale, d_out);
    qwen4_ple_update_hist_kernel<<<1, 1, 0, stream>>>(d_tokens, T, d_slot_tok_hist);
}

__global__ void qwen4_ple_staged_rows_kernel(const uint8_t* __restrict__ d_rows, float weight_scale,
                                             __nv_bfloat16* __restrict__ d_out) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const uint8_t q8 = d_rows[((size_t)t * 16 + h) * 128 + d];
    d_out[(size_t)t * 2048 + h * 128 + d] = __float2bfloat16(q4_fp8_e4m3_to_f32(q8) * weight_scale);
}

void launch_qwen4_ple_staged_rows(const uint8_t* d_rows, int T, float weight_scale, __nv_bfloat16* d_out,
                                  cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(T, 16);
    qwen4_ple_staged_rows_kernel<<<grid, 128, 0, stream>>>(d_rows, weight_scale, d_out);
}

__global__ void qwen4_ple_gate_kernel(
    const __nv_bfloat16* __restrict__ key_norm,
    const __nv_bfloat16* __restrict__ query_norm,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ gated_out,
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
    const __nv_bfloat16* key_norm, const __nv_bfloat16* query_norm,
    const __nv_bfloat16* value, __nv_bfloat16* gated_out,
    int T, int hc_count, int D, cudaStream_t stream) {
    qwen4_ple_gate_kernel<<<T * hc_count, 256, 0, stream>>>(
        key_norm, query_norm, value, gated_out, hc_count, D);
}

__global__ void qwen4_dilated_conv1d_silu_add_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out,
    int T, int C, int K, int dilation,
    __nv_bfloat16* __restrict__ snap_states) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int state_len = (K - 1) * dilation;
    float w0 = __bfloat162float(conv_w[c * K + 0]);
    float w1 = __bfloat162float(conv_w[c * K + 1]);
    float w2 = __bfloat162float(conv_w[c * K + 2]);
    float w3 = __bfloat162float(conv_w[c * K + 3]);

    // Keep ring of last state_len values in local array (max state_len = 9)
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
            __nv_bfloat16* dst = snap_states + (size_t)t * state_len * C;
            for (int i = 0; i < state_len; ++i) dst[(size_t)i * C + c] = __float2bfloat16(hist[i]);
        }
    }
    for (int i = 0; i < state_len; ++i) {
        conv_state[(size_t)i * C + c] = __float2bfloat16(hist[i]);
    }
}

void launch_qwen4_dilated_conv1d_silu_add(
    const __nv_bfloat16* x, const __nv_bfloat16* residual,
    const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* out, int T, int C, int K, int dilation, cudaStream_t stream,
    __nv_bfloat16* snap_states) {
    int threads = 256;
    qwen4_dilated_conv1d_silu_add_kernel<<<(C + threads - 1) / threads, threads, 0, stream>>>(
        x, residual, conv_w, conv_state, out, T, C, K, dilation, snap_states);
}

__global__ void qwen4_ple_ngram_lookup_batch_kernel(
    const int32_t* __restrict__ d_tokens, int B, int L, int32_t eos_token_id,
    int64_t* const* __restrict__ d_slot_hist_ptrs,
    const int64_t* __restrict__ d_mult,
    const int64_t* __restrict__ d_head_vs,
    const int64_t* __restrict__ d_head_off,
    const uint8_t* const* __restrict__ d_shard_ptrs,
    int64_t rows_per_shard, float weight_scale,
    __nv_bfloat16* __restrict__ d_out) {
    int bl = blockIdx.x;
    int b = bl / L;
    int t = bl - b * L;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (b >= B) return;

    const int32_t* toks = d_tokens + (size_t)b * L;
    const int64_t* hist = d_slot_hist_ptrs[b];
    auto get_hist = [&](int idx) -> int64_t {
        if (idx < 2) return hist[idx];
        return (int64_t)toks[idx - 2];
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
    d_out[(size_t)bl * 2048 + h * 128 + d] = __float2bfloat16(val);
}

__global__ void qwen4_ple_update_hist_batch_kernel(
    const int32_t* __restrict__ d_tokens, int B, int L,
    int64_t* const* __restrict__ d_slot_hist_ptrs) {
    int b = threadIdx.x;
    if (b >= B) return;
    const int32_t* toks = d_tokens + (size_t)b * L;
    int64_t* hist = d_slot_hist_ptrs[b];
    if (L >= 2) {
        hist[0] = (int64_t)toks[L - 2];
        hist[1] = (int64_t)toks[L - 1];
    } else if (L == 1) {
        hist[0] = hist[1];
        hist[1] = (int64_t)toks[0];
    }
}

void launch_qwen4_ple_ngram_lookup_batch(
    const int32_t* d_tokens, int B, int L, int32_t eos_token_id,
    int64_t* const* d_slot_hist_ptrs,
    const int64_t* d_layer_multipliers,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_head_offsets,
    const uint8_t* const* d_shard_ptrs,
    int64_t rows_per_shard, float weight_scale,
    __nv_bfloat16* d_out, cudaStream_t stream) {
    dim3 grid(B * L, 16);
    qwen4_ple_ngram_lookup_batch_kernel<<<grid, 128, 0, stream>>>(
        d_tokens, B, L, eos_token_id, d_slot_hist_ptrs,
        d_layer_multipliers, d_head_vocab_sizes, d_head_offsets,
        d_shard_ptrs, rows_per_shard, weight_scale, d_out);
    qwen4_ple_update_hist_batch_kernel<<<1, B, 0, stream>>>(d_tokens, B, L, d_slot_hist_ptrs);
}

__global__ void qwen4_dilated_conv1d_silu_add_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* const* __restrict__ d_conv_state_ptrs,
    __nv_bfloat16* __restrict__ out,
    int B, int L, int C, int K, int dilation,
    __nv_bfloat16* const* __restrict__ d_snap_state_ptrs) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;
    int state_len = (K - 1) * dilation;
    float w0 = __bfloat162float(conv_w[c * K + 0]);
    float w1 = __bfloat162float(conv_w[c * K + 1]);
    float w2 = __bfloat162float(conv_w[c * K + 2]);
    float w3 = __bfloat162float(conv_w[c * K + 3]);

    __nv_bfloat16* conv_state = d_conv_state_ptrs[b];
    __nv_bfloat16* snap_states = d_snap_state_ptrs ? d_snap_state_ptrs[b] : nullptr;
    size_t base_off = (size_t)b * L * C;

    float hist[12];
    for (int i = 0; i < state_len; ++i) {
        hist[i] = __bfloat162float(conv_state[(size_t)i * C + c]);
    }
    for (int t = 0; t < L; ++t) {
        size_t idx = base_off + (size_t)t * C + c;
        float cur = __bfloat162float(x[idx]);
        float acc = w0 * hist[0] + w1 * hist[dilation] + w2 * hist[2 * dilation] + w3 * cur;
        float res = __bfloat162float(residual[idx]);
        out[idx] = __float2bfloat16(res + q4_silu(acc));
        for (int i = 0; i < state_len - 1; ++i) hist[i] = hist[i + 1];
        hist[state_len - 1] = cur;
        if (snap_states) {
            __nv_bfloat16* dst = snap_states + (size_t)t * state_len * C;
            for (int i = 0; i < state_len; ++i) dst[(size_t)i * C + c] = __float2bfloat16(hist[i]);
        }
    }
    for (int i = 0; i < state_len; ++i) {
        conv_state[(size_t)i * C + c] = __float2bfloat16(hist[i]);
    }
}

void launch_qwen4_dilated_conv1d_silu_add_batch(
    const __nv_bfloat16* x, const __nv_bfloat16* residual,
    const __nv_bfloat16* conv_w, __nv_bfloat16* const* d_conv_state_ptrs,
    __nv_bfloat16* out, int B, int L, int C, int K, int dilation, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_state_ptrs) {
    int threads = 256;
    dim3 grid((C + threads - 1) / threads, B);
    qwen4_dilated_conv1d_silu_add_batch_kernel<<<grid, threads, 0, stream>>>(
        x, residual, conv_w, d_conv_state_ptrs, out, B, L, C, K, dilation, d_snap_state_ptrs);
}

// ---------------------------------------------------------------------------
// 4. Linear Attention (Gated DeltaNet)
// ---------------------------------------------------------------------------
__global__ void qwen4_causal_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out,
    int T, int C, int K,
    __nv_bfloat16* __restrict__ snap_states,
    int x_row_stride) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int x_str = (x_row_stride > 0) ? x_row_stride : C;
    float w0 = __bfloat162float(conv_w[c * K + 0]);
    float w1 = __bfloat162float(conv_w[c * K + 1]);
    float w2 = __bfloat162float(conv_w[c * K + 2]);
    float w3 = __bfloat162float(conv_w[c * K + 3]);
    float s0 = __bfloat162float(conv_state[0 * C + c]);
    float s1 = __bfloat162float(conv_state[1 * C + c]);
    float s2 = __bfloat162float(conv_state[2 * C + c]);
    for (int t = 0; t < T; ++t) {
        float cur = __bfloat162float(x[(size_t)t * x_str + c]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[(size_t)t * C + c] = __float2bfloat16(q4_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (snap_states) {
            __nv_bfloat16* dst = snap_states + (size_t)t * 3 * C;
            dst[0 * C + c] = __float2bfloat16(s0);
            dst[1 * C + c] = __float2bfloat16(s1);
            dst[2 * C + c] = __float2bfloat16(s2);
        }
    }
    conv_state[0 * C + c] = __float2bfloat16(s0);
    conv_state[1 * C + c] = __float2bfloat16(s1);
    conv_state[2 * C + c] = __float2bfloat16(s2);
}

// Tiled parallel vectorized causal conv1d (K=4) + SiLU for prefill (T >= 64, C % 8 == 0, snap_states == nullptr)
// Grid: ((C/8 + 127)/128, (T + 63)/64), Block: 128 threads (each handles 8 channels x 64 tokens)
__global__ void qwen4_causal_conv1d_silu_prefill_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out,
    int T, int C) {
    int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    int C8 = C >> 3;
    if (c8 >= C8) return;
    int t0 = blockIdx.y * 64;
    int t_end = min(T, t0 + 64);

    // Load weights for 8 channels (each channel has 4 contiguous BF16 weights)
    float w0[8], w1[8], w2[8], w3[8];
    int c_base = c8 * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 wv = *reinterpret_cast<const uint2*>(conv_w + (size_t)(c_base + j) * 4);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 f0 = __bfloat1622float2(wb[0]);
        float2 f1 = __bfloat1622float2(wb[1]);
        w0[j] = f0.x; w1[j] = f0.y; w2[j] = f1.x; w3[j] = f1.y;
    }

    auto load_row8 = [&](int t, float dst[8]) {
        uint4 v;
        if (t < 0) {
            v = *reinterpret_cast<const uint4*>(conv_state + (size_t)(t + 3) * C + c_base);
        } else {
            v = *reinterpret_cast<const uint4*>(x + (size_t)t * C + c_base);
        }
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(vb[j]);
            dst[2 * j]     = f.x;
            dst[2 * j + 1] = f.y;
        }
    };

    float s0[8], s1[8], s2[8];
    load_row8(t0 - 3, s0);
    load_row8(t0 - 2, s1);
    load_row8(t0 - 1, s2);

    for (int t = t0; t < t_end; ++t) {
        uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)t * C + c_base);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cf = __bfloat1622float2(xb[j]);
            int i0 = 2 * j, i1 = i0 + 1;
            float a0 = w0[i0] * s0[i0] + w1[i0] * s1[i0] + w2[i0] * s2[i0] + w3[i0] * cf.x;
            float a1 = w0[i1] * s0[i1] + w1[i1] * s1[i1] + w2[i1] * s2[i1] + w3[i1] * cf.y;
            ob[j] = __floats2bfloat162_rn(q4_silu(a0), q4_silu(a1));
            s0[i0] = s1[i0]; s1[i0] = s2[i0]; s2[i0] = cf.x;
            s0[i1] = s1[i1]; s1[i1] = s2[i1]; s2[i1] = cf.y;
        }
        *reinterpret_cast<uint4*>(out + (size_t)t * C + c_base) = ov;
    }
}

__global__ void qwen4_causal_conv1d_state_update_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ conv_state,
    int T, int C) {
    int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    int C8 = C >> 3;
    if (c8 >= C8) return;
    int c_base = c8 * 8;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)(T - 3 + r) * C + c_base);
        *reinterpret_cast<uint4*>(conv_state + (size_t)r * C + c_base) = v;
    }
}

void launch_qwen4_causal_conv1d_silu(
    const __nv_bfloat16* x, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* out, int T, int C, int K, cudaStream_t stream,
    __nv_bfloat16* snap_states, int x_row_stride) {
    if (snap_states == nullptr && x_row_stride == 0 && K == 4 && (C & 7) == 0 && T >= 64) {
        int C8 = C >> 3;
        dim3 grid((C8 + 127) / 128, (T + 63) / 64);
        qwen4_causal_conv1d_silu_prefill_vec8_kernel<<<grid, 128, 0, stream>>>(
            x, conv_w, conv_state, out, T, C);
        qwen4_causal_conv1d_state_update_vec8_kernel<<<(C8 + 255) / 256, 256, 0, stream>>>(
            x, conv_state, T, C);
        return;
    }
    int threads = 256;
    qwen4_causal_conv1d_silu_kernel<<<(C + threads - 1) / threads, threads, 0, stream>>>(
        x, conv_w, conv_state, out, T, C, K, snap_states, x_row_stride);
}

// Coalesced Gated DeltaNet recurrent step: 4 blocks/V-head, 128 threads/block (4 warps).
// 100% coalesced 128-bit float4 layout with 256 blocks (32 V-heads x 8 col-blocks) to saturate 188 SMs!
// Each block owns 16 contiguous columns (4 float4s): c4 = tid & 3 (0..3), r_grp = tid >> 2 (0..31 -> 4 rows/thread).
__global__ void qwen4_gated_delta_rule_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state, // [num_v_heads, 128, 128]
    __nv_bfloat16* __restrict__ out, // [T, num_v_heads, 128]
    int T, int num_k_heads, int num_v_heads, int head_dim,
    float* __restrict__ snap_states,
    bool snap_pre_only,
    int ab_row_stride) {
    int hv = blockIdx.x;
    int col_blk = blockIdx.y; // 0..7 (each covers 16 cols = 4 float4s)
    int hk = hv / (num_v_heads / num_k_heads);
    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;
    int lane = tid & 31;
    int c4 = tid & 3;      // 0..3
    int r_grp = tid >> 2;  // 0..31 (each thread owns 4 rows)
    int j4 = col_blk * 4 + c4;
    int i_base = r_grp * 4;
    int ab_str = (ab_row_stride > 0) ? ab_row_stride : num_v_heads;

    int key_dim = num_k_heads * head_dim;
    int val_dim = num_v_heads * head_dim;
    int qkv_stride = key_dim * 2 + val_dim;

    float4* S_head4 = reinterpret_cast<float4*>(state + (size_t)hv * head_dim * head_dim);
    float4 s_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_reg[r] = __ldcs(&S_head4[(i_base + r) * 32 + j4]);
    }
    if (snap_states && snap_pre_only) {
        float4* S_pre4 = reinterpret_cast<float4*>(snap_states + (size_t)hv * head_dim * head_dim);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            __stcs(&S_pre4[(i_base + r) * 32 + j4], s_reg[r]);
        }
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float smem[32];
    __shared__ float4 s_red4[4][4];

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float q_scale = rsqrtf((float)head_dim);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = qkv_conv + (size_t)t * qkv_stride;
        float q_val = __bfloat162float(row[hk * 128 + tid]);
        float k_val = __bfloat162float(row[key_dim + hk * 128 + tid]);
        const __nv_bfloat16* v_ptr = row + 2 * key_dim + hv * 128 + j4 * 4;
        float v0 = __bfloat162float(v_ptr[0]);
        float v1 = __bfloat162float(v_ptr[1]);
        float v2 = __bfloat162float(v_ptr[2]);
        float v3 = __bfloat162float(v_ptr[3]);

        float q_ss = q4_block_sum(q_val * q_val, smem);
        s_q[tid] = q_val * rsqrtf(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_block_sum(k_val * k_val, smem);
        s_k[tid] = k_val * rsqrtf(k_ss + 1e-6f);
        __syncthreads();

        float a_val = __bfloat162float(a_in[(size_t)t * ab_str + hv]);
        float b_val = __bfloat162float(b_in[(size_t)t * ab_str + hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float4 sv = s_reg[r];
            sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
            s_reg[r] = sv;
            float sk = s_k[i_base + r];
            kv0 = fmaf(sv.x, sk, kv0);
            kv1 = fmaf(sv.y, sk, kv1);
            kv2 = fmaf(sv.z, sk, kv2);
            kv3 = fmaf(sv.w, sk, kv3);
        }
        // Reduce across 8 r_grps within each warp (stride 4, 8, 16)
        kv0 += __shfl_xor_sync(0xFFFFFFFFu, kv0, 16); kv0 += __shfl_xor_sync(0xFFFFFFFFu, kv0, 8); kv0 += __shfl_xor_sync(0xFFFFFFFFu, kv0, 4);
        kv1 += __shfl_xor_sync(0xFFFFFFFFu, kv1, 16); kv1 += __shfl_xor_sync(0xFFFFFFFFu, kv1, 8); kv1 += __shfl_xor_sync(0xFFFFFFFFu, kv1, 4);
        kv2 += __shfl_xor_sync(0xFFFFFFFFu, kv2, 16); kv2 += __shfl_xor_sync(0xFFFFFFFFu, kv2, 8); kv2 += __shfl_xor_sync(0xFFFFFFFFu, kv2, 4);
        kv3 += __shfl_xor_sync(0xFFFFFFFFu, kv3, 16); kv3 += __shfl_xor_sync(0xFFFFFFFFu, kv3, 8); kv3 += __shfl_xor_sync(0xFFFFFFFFu, kv3, 4);
        if (lane < 4) s_red4[wid][c4] = make_float4(kv0, kv1, kv2, kv3);
        __syncthreads();
        float4 r0 = s_red4[0][c4], r1 = s_red4[1][c4], r2 = s_red4[2][c4], r3 = s_red4[3][c4];
        float d0 = (v0 - ((r0.x + r1.x) + (r2.x + r3.x))) * beta;
        float d1 = (v1 - ((r0.y + r1.y) + (r2.y + r3.y))) * beta;
        float d2 = (v2 - ((r0.z + r1.z) + (r2.z + r3.z))) * beta;
        float d3 = (v3 - ((r0.w + r1.w) + (r2.w + r3.w))) * beta;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float sk = s_k[i_base + r];
            float sq = s_q[i_base + r];
            float4 sv = s_reg[r];
            sv.x = fmaf(sk, d0, sv.x);
            sv.y = fmaf(sk, d1, sv.y);
            sv.z = fmaf(sk, d2, sv.z);
            sv.w = fmaf(sk, d3, sv.w);
            s_reg[r] = sv;
            o0 = fmaf(sv.x, sq, o0);
            o1 = fmaf(sv.y, sq, o1);
            o2 = fmaf(sv.z, sq, o2);
            o3 = fmaf(sv.w, sq, o3);
        }
        o0 += __shfl_xor_sync(0xFFFFFFFFu, o0, 16); o0 += __shfl_xor_sync(0xFFFFFFFFu, o0, 8); o0 += __shfl_xor_sync(0xFFFFFFFFu, o0, 4);
        o1 += __shfl_xor_sync(0xFFFFFFFFu, o1, 16); o1 += __shfl_xor_sync(0xFFFFFFFFu, o1, 8); o1 += __shfl_xor_sync(0xFFFFFFFFu, o1, 4);
        o2 += __shfl_xor_sync(0xFFFFFFFFu, o2, 16); o2 += __shfl_xor_sync(0xFFFFFFFFu, o2, 8); o2 += __shfl_xor_sync(0xFFFFFFFFu, o2, 4);
        o3 += __shfl_xor_sync(0xFFFFFFFFu, o3, 16); o3 += __shfl_xor_sync(0xFFFFFFFFu, o3, 8); o3 += __shfl_xor_sync(0xFFFFFFFFu, o3, 4);
        __syncthreads();
        if (lane < 4) s_red4[wid][c4] = make_float4(o0, o1, o2, o3);
        __syncthreads();
        if (tid < 4) {
            float4 a0 = s_red4[0][c4], a1 = s_red4[1][c4], a2 = s_red4[2][c4], a3 = s_red4[3][c4];
            __nv_bfloat16* out_ptr = out + (size_t)t * val_dim + hv * 128 + j4 * 4;
            out_ptr[0] = __float2bfloat16((a0.x + a1.x) + (a2.x + a3.x));
            out_ptr[1] = __float2bfloat16((a0.y + a1.y) + (a2.y + a3.y));
            out_ptr[2] = __float2bfloat16((a0.z + a1.z) + (a2.z + a3.z));
            out_ptr[3] = __float2bfloat16((a0.w + a1.w) + (a2.w + a3.w));
        }
        if (snap_states && !snap_pre_only && t < T - 1) {
            float4* S_snap4 = reinterpret_cast<float4*>(
                snap_states + ((size_t)t * num_v_heads + hv) * head_dim * head_dim);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                __stcs(&S_snap4[(i_base + r) * 32 + j4], s_reg[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        __stcs(&S_head4[(i_base + r) * 32 + j4], s_reg[r]);
    }
}

void launch_qwen4_gated_delta_rule(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* state, __nv_bfloat16* out,
    int T, int num_k_heads, int num_v_heads, int head_dim, cudaStream_t stream,
    float* snap_states, bool snap_pre_only, int ab_row_stride) {
    dim3 grid(num_v_heads, 8);
    qwen4_gated_delta_rule_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, a, b, A_log, dt_bias, state, out, T, num_k_heads, num_v_heads, head_dim,
        snap_states, snap_pre_only, ab_row_stride);
}

// Fast lossless rollback replay: loads coalesced S_pre, replays `accepted_len` steps in registers, writes S_out
__global__ void qwen4_gated_delta_rule_replay_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ ab_interleaved, // [T, 2 * num_v_heads] (a then b per token)
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const float* __restrict__ state_pre,
    float* __restrict__ state_out,
    int accepted_len, int num_k_heads, int num_v_heads, int head_dim) {
    int hv = blockIdx.x;
    int col_blk = blockIdx.y; // 0..3
    int hk = hv / (num_v_heads / num_k_heads);
    int tid = threadIdx.x;
    int col_local = tid & 31;
    int sub = tid >> 5;
    int j = col_blk * 32 + col_local;
    int i_base = sub * 32;

    int key_dim = num_k_heads * head_dim;
    int val_dim = num_v_heads * head_dim;
    int qkv_stride = key_dim * 2 + val_dim;

    const float* S_in = state_pre + (size_t)hv * head_dim * head_dim;
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = S_in[(i_base + r) * 128 + j];
    }

    __shared__ float s_k[128];
    __shared__ float smem[32];
    __shared__ float s_red[4][32];

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);

    for (int t = 0; t < accepted_len; ++t) {
        const __nv_bfloat16* row = qkv_conv + (size_t)t * qkv_stride;
        float k_val = __bfloat162float(row[key_dim + hk * 128 + tid]);
        float v_val = __bfloat162float(row[2 * key_dim + hv * 128 + j]);
        float k_ss = q4_block_sum(k_val * k_val, smem);
        s_k[tid] = k_val * rsqrtf(k_ss + 1e-6f);
        __syncthreads();

        const __nv_bfloat16* ab_row = ab_interleaved + (size_t)t * (2 * num_v_heads);
        float a_val = __bfloat162float(ab_row[hv]);
        float b_val = __bfloat162float(ab_row[num_v_heads + hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv_mem = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float s_ij = s_reg[r] * decay;
            s_reg[r] = s_ij;
            kv_mem += s_ij * s_k[i_base + r];
        }
        s_red[sub][col_local] = kv_mem;
        __syncthreads();
        kv_mem = s_red[0][col_local] + s_red[1][col_local] + s_red[2][col_local] + s_red[3][col_local];

        float delta = (v_val - kv_mem) * beta;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] += s_k[i_base + r] * delta;
        }
        __syncthreads();
    }

    float* S_dst = state_out + (size_t)hv * head_dim * head_dim;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        S_dst[(i_base + r) * 128 + j] = s_reg[r];
    }
}

void launch_qwen4_gated_delta_rule_replay(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* ab_interleaved,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    const float* state_pre, float* state_out,
    int accepted_len, int num_k_heads, int num_v_heads, int head_dim, cudaStream_t stream) {
    if (accepted_len <= 0) return;
    dim3 grid(num_v_heads, 4);
    qwen4_gated_delta_rule_replay_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, ab_interleaved, A_log, dt_bias, state_pre, state_out,
        accepted_len, num_k_heads, num_v_heads, head_dim);
}

// ---------------------------------------------------------------------------
// 4b. Chunked WY-representation Gated DeltaNet Prefill (C=64, head_dim=128, BF16 TC + FP32 state)
// ---------------------------------------------------------------------------
__global__ void qwen4_deltanet_chunk_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ Q_buf,
    __nv_bfloat16* __restrict__ K_buf,
    __nv_bfloat16* __restrict__ Q_scaled,
    __nv_bfloat16* __restrict__ K_scaled,
    __nv_bfloat16* __restrict__ K_beta_g,
    __nv_bfloat16* __restrict__ V_beta,
    float* __restrict__ G_buf,
    float* __restrict__ G_last,
    float* __restrict__ beta_buf,
    int num_k_heads, int num_v_heads, int num_chunks) {
    constexpr int C = 64;
    constexpr int D = 128;
    int hv = blockIdx.x;
    int c  = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31;
    int wid = tid >> 5;
    int hk = hv / (num_v_heads / num_k_heads);

    int key_dim = num_k_heads * D;
    int val_dim = num_v_heads * D;
    int qkv_stride = key_dim * 2 + val_dim;
    int t0 = c * C;

    __shared__ float s_g[C];
    __shared__ float s_beta[C];
    __shared__ float smem_q[4];
    __shared__ float smem_k[4];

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
        const __nv_bfloat16* row = qkv_conv + (size_t)(t0 + i) * qkv_stride;
        float q_val = __bfloat162float(row[hk * D + tid]);
        float k_val = __bfloat162float(row[key_dim + hk * D + tid]);
        float v_val = __bfloat162float(row[2 * key_dim + hv * D + tid]);

        float qs = q4_warp_sum(q_val * q_val);
        float ks = q4_warp_sum(k_val * k_val);
        if (lane == 0) {
            smem_q[wid] = qs;
            smem_k[wid] = ks;
        }
        __syncthreads();
        float q_ss = smem_q[0] + smem_q[1] + smem_q[2] + smem_q[3];
        float k_ss = smem_k[0] + smem_k[1] + smem_k[2] + smem_k[3];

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
        __syncthreads();
    }
}

__global__ void qwen4_deltanet_chunk_wy_solve_kernel(
    const float* __restrict__ A_raw,
    const float* __restrict__ M_raw,
    __nv_bfloat16* __restrict__ T_wy_out,
    __nv_bfloat16* __restrict__ M_out,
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

__global__ void qwen4_deltanet_s_to_bf16_and_scale_kernel(
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ state_bf16,
    const float* __restrict__ G_last,
    int num_chunks, int c, int head_dim) {
    int hv = blockIdx.y;
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int n = head_dim * head_dim;
    if (idx >= n) return;
    float scale = expf(G_last[(size_t)hv * num_chunks + c]);
    size_t off = (size_t)hv * n + idx;
    float4 v = *reinterpret_cast<const float4*>(state + off);
    uint2 out_b;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_b);
    ob[0] = __floats2bfloat162_rn(v.x, v.y);
    ob[1] = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(state_bf16 + off) = out_b;
    v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
    *reinterpret_cast<float4*>(state + off) = v;
}

__global__ void qwen4_deltanet_chunk_out_kernel(
    const __nv_bfloat16* __restrict__ O_buf,
    __nv_bfloat16* __restrict__ out,
    int T_chunks, int num_v_heads, int head_dim) {
    int t = blockIdx.x;
    int hv = blockIdx.y;
    int d8 = threadIdx.x; // 0..15 (16 * 8 = 128)
    if (t >= T_chunks) return;
    const uint4* src = reinterpret_cast<const uint4*>(O_buf + ((size_t)hv * T_chunks + t) * head_dim);
    uint4* dst = reinterpret_cast<uint4*>(out + ((size_t)t * num_v_heads + hv) * head_dim);
    dst[d8] = src[d8];
}

void launch_qwen4_deltanet_chunk_prep(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    __nv_bfloat16* Q_buf, __nv_bfloat16* K_buf, __nv_bfloat16* Q_scaled, __nv_bfloat16* K_scaled,
    __nv_bfloat16* K_beta_g, __nv_bfloat16* V_beta, float* G_buf, float* G_last, float* beta_buf,
    int T_chunks, int num_k_heads, int num_v_heads, int head_dim, int chunk_size,
    cudaStream_t stream) {
    (void)head_dim;
    int num_chunks = T_chunks / chunk_size;
    dim3 grid(num_v_heads, num_chunks);
    qwen4_deltanet_chunk_prep_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, a, b, A_log, dt_bias,
        Q_buf, K_buf, Q_scaled, K_scaled, K_beta_g, V_beta, G_buf, G_last, beta_buf,
        num_k_heads, num_v_heads, num_chunks);
}

void launch_qwen4_deltanet_chunk_wy_solve(
    const float* A_raw, const float* M_raw,
    __nv_bfloat16* T_wy_out, __nv_bfloat16* M_out,
    const float* G_buf, const float* beta_buf,
    int num_v_heads, int num_chunks, int chunk_size, cudaStream_t stream) {
    (void)chunk_size;
    dim3 grid(num_v_heads, num_chunks);
    qwen4_deltanet_chunk_wy_solve_kernel<<<grid, 64, 0, stream>>>(
        A_raw, M_raw, T_wy_out, M_out, G_buf, beta_buf, num_chunks);
}

void launch_qwen4_deltanet_s_to_bf16_and_scale(
    float* state, __nv_bfloat16* state_bf16, const float* G_last,
    int num_v_heads, int num_chunks, int c, int head_dim, cudaStream_t stream) {
    int n4 = (head_dim * head_dim) / 4;
    dim3 grid((n4 + 255) / 256, num_v_heads);
    qwen4_deltanet_s_to_bf16_and_scale_kernel<<<grid, 256, 0, stream>>>(
        state, state_bf16, G_last, num_chunks, c, head_dim);
}

void launch_qwen4_deltanet_chunk_out(
    const __nv_bfloat16* O_buf, __nv_bfloat16* out,
    int T_chunks, int num_v_heads, int head_dim, int chunk_size, cudaStream_t stream) {
    (void)chunk_size;
    dim3 grid(T_chunks, num_v_heads);
    qwen4_deltanet_chunk_out_kernel<<<grid, head_dim / 8, 0, stream>>>(
        O_buf, out, T_chunks, num_v_heads, head_dim);
}

// Fused inter-chunk DeltaNet recurrence: keeps S[128, 32] FP32 in registers across ALL nc chunks!
// Grid: (num_v_heads, 4), Block: 128 threads (4 warps). Uses m16n8k16 BF16 Tensor Cores.
__global__ void qwen4_deltanet_recurrence_tc_kernel(
    float* __restrict__ state,             // [H, 128, 128] FP32
    __nv_bfloat16* __restrict__ U_buf,     // [H, nc, 64, 128] BF16 (in; out only if M_buf == nullptr)
    __nv_bfloat16* __restrict__ O_buf,     // [H, nc, 64, 128] BF16 (out)
    const __nv_bfloat16* __restrict__ W_buf,  // [H, nc, 64, 128] BF16
    const __nv_bfloat16* __restrict__ Qs_buf, // [H, nc, 64, 128] BF16
    const __nv_bfloat16* __restrict__ Ks_buf, // [H, nc, 64, 128] BF16
    const float* __restrict__ G_last,      // [H, nc] FP32
    int num_chunks,
    const __nv_bfloat16* __restrict__ M_buf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int hv = blockIdx.x;
    const int col_blk = blockIdx.y; // 0..3 (32 columns per block)
    const int col_start = col_blk * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0..3
    const int lane = tid & 31;      // 0..31
    const int grp_id = lane >> 2;   // 0..7
    const int tid_in = lane & 3;    // 0..3

    // Load S_reg[8][4] = S[wid*32 + ri*16 + grp_id (+8), col_start + ci*8 + tid_in*2 (+1)]
    float* S_head = state + (size_t)hv * 128 * 128;
    float S_reg[8][4];
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int r0 = wid * 32 + ri * 16 + grp_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            int c0 = col_start + ci * 8 + tid_in * 2;
            int idx = ri * 4 + ci;
            S_reg[idx][0] = S_head[r0 * 128 + c0];
            S_reg[idx][1] = S_head[r0 * 128 + c0 + 1];
            S_reg[idx][2] = S_head[r1 * 128 + c0];
            S_reg[idx][3] = S_head[r1 * 128 + c0 + 1];
        }
    }

    // Shared memory: ~30.7 KB -> 3 blocks/SM on Blackwell (100 KB smem/SM)
    __shared__ __nv_bfloat16 s_X[64][136];   // 17,408 B: reused for W_c, Qs_c, Ks_c
    __shared__ __nv_bfloat16 s_ST[32][136];  //  8,704 B: S_bf16 transposed [local_col][row]
    __shared__ __nv_bfloat16 s_UT[32][72];   //  4,608 B: updated U_c transposed [local_col][t]

    const size_t h_base = (size_t)hv * num_chunks * 64 * 128;

    for (int c = 0; c < num_chunks; ++c) {
        const size_t c_base = h_base + (size_t)c * 64 * 128;
        const float decay = expf(G_last[(size_t)hv * num_chunks + c]);

        // 1. Snapshot S_reg -> s_ST (BF16) and scale S_reg *= decay
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int r0 = wid * 32 + ri * 16 + grp_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                int lc0 = ci * 8 + tid_in * 2;
                int idx = ri * 4 + ci;
                s_ST[lc0][r0]     = __float2bfloat16(S_reg[idx][0]);
                s_ST[lc0 + 1][r0] = __float2bfloat16(S_reg[idx][1]);
                s_ST[lc0][r1]     = __float2bfloat16(S_reg[idx][2]);
                s_ST[lc0 + 1][r1] = __float2bfloat16(S_reg[idx][3]);
                S_reg[idx][0] *= decay;
                S_reg[idx][1] *= decay;
                S_reg[idx][2] *= decay;
                S_reg[idx][3] *= decay;
            }
        }

        // Load W_c[64, 128] into s_X (1024 uint4 -> 8 per thread)
        const __nv_bfloat16* W_c = W_buf + c_base;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int u = step * 128 + tid;
            int r = u >> 4;
            int d8 = u & 15;
            *reinterpret_cast<uint4*>(&s_X[r][d8 * 8]) =
                *reinterpret_cast<const uint4*>(W_c + (size_t)r * 128 + d8 * 8);
        }
        __syncthreads();

        // 2. U_c[64, 32] -= W_c[64, 128] @ S[128, 32]
        {
            float acc[4][4] = {{0.f}};
            int t_base = wid * 16;
            #pragma unroll
            for (int k = 0; k < 128; k += 16) {
                uint32_t a[4];
                int kcol = k + tid_in * 2;
                a[0] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id][kcol]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id + 8][kcol]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id][kcol + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id + 8][kcol + 8]);
                #pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    uint32_t b[2];
                    int lc = ci * 8 + grp_id;
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_ST[lc][kcol]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_ST[lc][kcol + 8]);
                    q4_mma_m16n8k16_bf16(acc[ci], a, b, acc[ci]);
                }
            }
            __nv_bfloat16* U_c = U_buf + c_base;
            int t0 = t_base + grp_id;
            int t1 = t0 + 8;
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                int lc0 = ci * 8 + tid_in * 2;
                int gc0 = col_start + lc0;
                uint32_t u0_raw = *reinterpret_cast<const uint32_t*>(U_c + (size_t)t0 * 128 + gc0);
                uint32_t u1_raw = *reinterpret_cast<const uint32_t*>(U_c + (size_t)t1 * 128 + gc0);
                float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0_raw));
                float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1_raw));
                __nv_bfloat162 n0 = __floats2bfloat162_rn(u0.x - acc[ci][0], u0.y - acc[ci][1]);
                __nv_bfloat162 n1 = __floats2bfloat162_rn(u1.x - acc[ci][2], u1.y - acc[ci][3]);
                if (!M_buf) {
                    *reinterpret_cast<__nv_bfloat162*>(U_c + (size_t)t0 * 128 + gc0) = n0;
                    *reinterpret_cast<__nv_bfloat162*>(U_c + (size_t)t1 * 128 + gc0) = n1;
                }
                s_UT[lc0][t0]     = __low2bfloat16(n0);
                s_UT[lc0 + 1][t0] = __high2bfloat16(n0);
                s_UT[lc0][t1]     = __low2bfloat16(n1);
                s_UT[lc0 + 1][t1] = __high2bfloat16(n1);
            }
        }
        __syncthreads();

        // 3. O_c[64, 32] = Qs_c[64, 128] @ S[128, 32]
        const __nv_bfloat16* Qs_c = Qs_buf + c_base;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int u = step * 128 + tid;
            int r = u >> 4;
            int d8 = u & 15;
            *reinterpret_cast<uint4*>(&s_X[r][d8 * 8]) =
                *reinterpret_cast<const uint4*>(Qs_c + (size_t)r * 128 + d8 * 8);
        }
        __syncthreads();
        {
            float acc[4][4] = {{0.f}};
            int t_base = wid * 16;
            #pragma unroll
            for (int k = 0; k < 128; k += 16) {
                uint32_t a[4];
                int kcol = k + tid_in * 2;
                a[0] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id][kcol]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id + 8][kcol]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id][kcol + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id + 8][kcol + 8]);
                #pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    uint32_t b[2];
                    int lc = ci * 8 + grp_id;
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_ST[lc][kcol]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_ST[lc][kcol + 8]);
                    q4_mma_m16n8k16_bf16(acc[ci], a, b, acc[ci]);
                }
            }
            if (M_buf) {
                __syncthreads();
                const __nv_bfloat16* M_c = M_buf + ((size_t)hv * num_chunks + c) * 64 * 64;
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    int u = step * 128 + tid;
                    int r = u >> 3;
                    int c8 = u & 7;
                    *reinterpret_cast<uint4*>(&s_X[r][c8 * 8]) =
                        *reinterpret_cast<const uint4*>(M_c + (size_t)r * 64 + c8 * 8);
                }
                __syncthreads();
                #pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    uint32_t a[4];
                    int kcol = k + tid_in * 2;
                    a[0] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id][kcol]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id + 8][kcol]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id][kcol + 8]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&s_X[t_base + grp_id + 8][kcol + 8]);
                    #pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        uint32_t b[2];
                        int lc = ci * 8 + grp_id;
                        b[0] = *reinterpret_cast<const uint32_t*>(&s_UT[lc][kcol]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&s_UT[lc][kcol + 8]);
                        q4_mma_m16n8k16_bf16(acc[ci], a, b, acc[ci]);
                    }
                }
            }
            __nv_bfloat16* O_c = O_buf + c_base;
            int t0 = t_base + grp_id;
            int t1 = t0 + 8;
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                int gc0 = col_start + ci * 8 + tid_in * 2;
                *reinterpret_cast<__nv_bfloat162*>(O_c + (size_t)t0 * 128 + gc0) =
                    __floats2bfloat162_rn(acc[ci][0], acc[ci][1]);
                *reinterpret_cast<__nv_bfloat162*>(O_c + (size_t)t1 * 128 + gc0) =
                    __floats2bfloat162_rn(acc[ci][2], acc[ci][3]);
            }
        }
        __syncthreads();

        // 4. S_reg[128, 32] += Ks_c^T[128, 64] @ U_c[64, 32]
        const __nv_bfloat16* Ks_c = Ks_buf + c_base;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int u = step * 128 + tid;
            int r = u >> 4;
            int d8 = u & 15;
            *reinterpret_cast<uint4*>(&s_X[r][d8 * 8]) =
                *reinterpret_cast<const uint4*>(Ks_c + (size_t)r * 128 + d8 * 8);
        }
        __syncthreads();
        {
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                int k0 = k + tid_in * 2;
                int k1 = k0 + 8;
                uint32_t b_arr[4][2];
                #pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    int lc = ci * 8 + grp_id;
                    b_arr[ci][0] = *reinterpret_cast<const uint32_t*>(&s_UT[lc][k0]);
                    b_arr[ci][1] = *reinterpret_cast<const uint32_t*>(&s_UT[lc][k1]);
                }
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    int dr0 = wid * 32 + ri * 16 + grp_id;
                    int dr1 = dr0 + 8;
                    uint32_t a[4];
                    a[0] = q4_pack_bf16x2(s_X[k0][dr0], s_X[k0 + 1][dr0]);
                    a[1] = q4_pack_bf16x2(s_X[k0][dr1], s_X[k0 + 1][dr1]);
                    a[2] = q4_pack_bf16x2(s_X[k1][dr0], s_X[k1 + 1][dr0]);
                    a[3] = q4_pack_bf16x2(s_X[k1][dr1], s_X[k1 + 1][dr1]);
                    #pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        q4_mma_m16n8k16_bf16(S_reg[ri * 4 + ci], a, b_arr[ci], S_reg[ri * 4 + ci]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Store final S_reg back to global FP32 state
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int r0 = wid * 32 + ri * 16 + grp_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            int c0 = col_start + ci * 8 + tid_in * 2;
            int idx = ri * 4 + ci;
            S_head[r0 * 128 + c0]     = S_reg[idx][0];
            S_head[r0 * 128 + c0 + 1] = S_reg[idx][1];
            S_head[r1 * 128 + c0]     = S_reg[idx][2];
            S_head[r1 * 128 + c0 + 1] = S_reg[idx][3];
        }
    }
#endif
}

void launch_qwen4_deltanet_recurrence_tc(
    float* state, __nv_bfloat16* U_buf, __nv_bfloat16* O_buf,
    const __nv_bfloat16* W_buf, const __nv_bfloat16* Qs_buf, const __nv_bfloat16* Ks_buf,
    const float* G_last, int num_v_heads, int num_chunks, cudaStream_t stream,
    const __nv_bfloat16* M_buf) {
    dim3 grid(num_v_heads, 4);
    qwen4_deltanet_recurrence_tc_kernel<<<grid, 128, 0, stream>>>(
        state, U_buf, O_buf, W_buf, Qs_buf, Ks_buf, G_last, num_chunks, M_buf);
}

// Fused DeltaNet prefill prep + M=Q@K^T + A=K@K^T + in-place WY solve + W=Twy@Kbg + U=Twy@Vb (C=64, D=128)
// Eliminates 6 separate launches and ~444 MB/layer of intermediate DRAM traffic (100% lossless BF16 TC).
__global__ void __launch_bounds__(128, 2) qwen4_deltanet_chunk_prep_wy_fused_tc_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ W_out,
    __nv_bfloat16* __restrict__ U_out,
    __nv_bfloat16* __restrict__ Qs_out,
    __nv_bfloat16* __restrict__ Ks_out,
    __nv_bfloat16* __restrict__ M_out,
    float* __restrict__ G_last,
    int num_k_heads, int num_v_heads, int num_chunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int C = 64;
    constexpr int D = 128;
    const int hv = blockIdx.x;
    const int c  = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;   // 0..31
    const int grp_id = lane >> 2;// 0..7
    const int tid_in = lane & 3; // 0..3
    const int hk = hv / (num_v_heads / num_k_heads);

    const int key_dim = num_k_heads * D;
    const int val_dim = num_v_heads * D;
    const int qkv_stride = key_dim * 2 + val_dim;
    const int t0 = c * C;
    const size_t hc_idx = (size_t)hv * num_chunks + c;
    const size_t base_hc = hc_idx * (size_t)C * D;

    __shared__ __nv_bfloat16 s_K[64][136]; // 17,408 B: K_norm -> K_beta_g -> V_beta
    __shared__ union {
        __nv_bfloat16 q[64][136];          // 17,408 B: Q_norm
        float a[64][65];                   // 16,640 B: A -> T_wy (in-place)
    } s_QA;
    __shared__ __nv_bfloat16 s_Twy[64][72];//  9,216 B: T_wy BF16
    __shared__ float s_g[64];
    __shared__ float s_beta[64];
    __shared__ float s_row[64];

    // Phase 1: G cumsum and beta
    if (tid < C) {
        float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
        float dt_b = __bfloat162float(dt_bias[hv]);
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
        G_last[hc_idx] = acc;
    }
    __syncthreads();

    const float G_end = s_g[C - 1];
    const float q_scale = rsqrtf((float)D);

    // Phase 1b: 4 warps process 4 rows at a time (32 lanes x 4 elems = 128 dims, zero __syncthreads()!)
    for (int i = wid; i < C; i += 4) {
        const __nv_bfloat16* row = qkv_conv + (size_t)(t0 + i) * qkv_stride;
        int d0 = lane * 4;
        uint2 qraw = *reinterpret_cast<const uint2*>(row + hk * D + d0);
        uint2 kraw = *reinterpret_cast<const uint2*>(row + key_dim + hk * D + d0);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qraw);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kraw);
        float2 q0 = __bfloat1622float2(qp[0]);
        float2 q1 = __bfloat1622float2(qp[1]);
        float2 k0 = __bfloat1622float2(kp[0]);
        float2 k1 = __bfloat1622float2(kp[1]);

        float q_ss = q4_warp_sum(q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y);
        float k_ss = q4_warp_sum(k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y);
        q_ss = __shfl_sync(0xFFFFFFFFu, q_ss, 0);
        k_ss = __shfl_sync(0xFFFFFFFFu, k_ss, 0);

        float q_inv = rsqrtf(q_ss + 1e-6f) * q_scale;
        float k_inv = rsqrtf(k_ss + 1e-6f);
        q0.x *= q_inv; q0.y *= q_inv; q1.x *= q_inv; q1.y *= q_inv;
        k0.x *= k_inv; k0.y *= k_inv; k1.x *= k_inv; k1.y *= k_inv;

        __nv_bfloat162 qn0 = __floats2bfloat162_rn(q0.x, q0.y);
        __nv_bfloat162 qn1 = __floats2bfloat162_rn(q1.x, q1.y);
        __nv_bfloat162 kn0 = __floats2bfloat162_rn(k0.x, k0.y);
        __nv_bfloat162 kn1 = __floats2bfloat162_rn(k1.x, k1.y);
        *reinterpret_cast<uint2*>(&s_QA.q[i][d0]) = make_uint2(*reinterpret_cast<uint32_t*>(&qn0), *reinterpret_cast<uint32_t*>(&qn1));
        *reinterpret_cast<uint2*>(&s_K[i][d0])    = make_uint2(*reinterpret_cast<uint32_t*>(&kn0), *reinterpret_cast<uint32_t*>(&kn1));

        float Gt = s_g[i];
        float exp_Gt = expf(Gt);
        float exp_end = expf(G_end - Gt);
        __nv_bfloat162 qs0 = __floats2bfloat162_rn(q0.x * exp_Gt, q0.y * exp_Gt);
        __nv_bfloat162 qs1 = __floats2bfloat162_rn(q1.x * exp_Gt, q1.y * exp_Gt);
        __nv_bfloat162 ks0 = __floats2bfloat162_rn(k0.x * exp_end, k0.y * exp_end);
        __nv_bfloat162 ks1 = __floats2bfloat162_rn(k1.x * exp_end, k1.y * exp_end);
        *reinterpret_cast<uint2*>(Qs_out + base_hc + (size_t)i * D + d0) = make_uint2(*reinterpret_cast<uint32_t*>(&qs0), *reinterpret_cast<uint32_t*>(&qs1));
        *reinterpret_cast<uint2*>(Ks_out + base_hc + (size_t)i * D + d0) = make_uint2(*reinterpret_cast<uint32_t*>(&ks0), *reinterpret_cast<uint32_t*>(&ks1));
    }
    __syncthreads();

    // Phase 2: M[64, 64] = s_Q @ s_K^T -> causal mask * exp(Gi - Gj) -> M_out (BF16)
    {
        float m_acc[8][4];
        #pragma unroll
        for (int cj = 0; cj < 8; ++cj)
            m_acc[cj][0] = m_acc[cj][1] = m_acc[cj][2] = m_acc[cj][3] = 0.0f;

        const int r_base = wid * 16;
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            int kcol = k + tid_in * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&s_QA.q[r_base + grp_id][kcol]);
            a[1] = *reinterpret_cast<const uint32_t*>(&s_QA.q[r_base + grp_id + 8][kcol]);
            a[2] = *reinterpret_cast<const uint32_t*>(&s_QA.q[r_base + grp_id][kcol + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&s_QA.q[r_base + grp_id + 8][kcol + 8]);
            #pragma unroll
            for (int cj = 0; cj < 8; ++cj) {
                uint32_t b[2];
                int kr = cj * 8 + grp_id;
                b[0] = *reinterpret_cast<const uint32_t*>(&s_K[kr][kcol]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_K[kr][kcol + 8]);
                q4_mma_m16n8k16_bf16(m_acc[cj], a, b, m_acc[cj]);
            }
        }
        const int r0 = r_base + grp_id;
        const int r1 = r0 + 8;
        const float Gr0 = s_g[r0];
        const float Gr1 = s_g[r1];
        __nv_bfloat16* M_c = M_out + hc_idx * (size_t)C * C;
        #pragma unroll
        for (int cj = 0; cj < 8; ++cj) {
            int c0 = cj * 8 + tid_in * 2;
            int c1 = c0 + 1;
            float Gc0 = s_g[c0], Gc1 = s_g[c1];
            float v00 = (r0 >= c0) ? (m_acc[cj][0] * expf(Gr0 - Gc0)) : 0.0f;
            float v01 = (r0 >= c1) ? (m_acc[cj][1] * expf(Gr0 - Gc1)) : 0.0f;
            float v10 = (r1 >= c0) ? (m_acc[cj][2] * expf(Gr1 - Gc0)) : 0.0f;
            float v11 = (r1 >= c1) ? (m_acc[cj][3] * expf(Gr1 - Gc1)) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(M_c + r0 * C + c0) = __floats2bfloat162_rn(v00, v01);
            *reinterpret_cast<__nv_bfloat162*>(M_c + r1 * C + c0) = __floats2bfloat162_rn(v10, v11);
        }
    }
    __syncthreads();

    // Phase 3: A[64, 64] = s_K @ s_K^T -> strict lower * beta[i] * exp(Gi - Gj) -> s_QA.a[64][65]
    {
        float a_acc[8][4];
        #pragma unroll
        for (int cj = 0; cj < 8; ++cj)
            a_acc[cj][0] = a_acc[cj][1] = a_acc[cj][2] = a_acc[cj][3] = 0.0f;

        const int r_base = wid * 16;
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            int kcol = k + tid_in * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&s_K[r_base + grp_id][kcol]);
            a[1] = *reinterpret_cast<const uint32_t*>(&s_K[r_base + grp_id + 8][kcol]);
            a[2] = *reinterpret_cast<const uint32_t*>(&s_K[r_base + grp_id][kcol + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&s_K[r_base + grp_id + 8][kcol + 8]);
            #pragma unroll
            for (int cj = 0; cj < 8; ++cj) {
                uint32_t b[2];
                int kr = cj * 8 + grp_id;
                b[0] = *reinterpret_cast<const uint32_t*>(&s_K[kr][kcol]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_K[kr][kcol + 8]);
                q4_mma_m16n8k16_bf16(a_acc[cj], a, b, a_acc[cj]);
            }
        }
        const int r0 = r_base + grp_id;
        const int r1 = r0 + 8;
        const float Gr0 = s_g[r0], br0 = s_beta[r0];
        const float Gr1 = s_g[r1], br1 = s_beta[r1];
        #pragma unroll
        for (int cj = 0; cj < 8; ++cj) {
            int c0 = cj * 8 + tid_in * 2;
            int c1 = c0 + 1;
            float Gc0 = s_g[c0], Gc1 = s_g[c1];
            s_QA.a[r0][c0] = (r0 > c0) ? (a_acc[cj][0] * br0 * expf(Gr0 - Gc0)) : ((r0 == c0) ? 1.0f : 0.0f);
            s_QA.a[r0][c1] = (r0 > c1) ? (a_acc[cj][1] * br0 * expf(Gr0 - Gc1)) : ((r0 == c1) ? 1.0f : 0.0f);
            s_QA.a[r1][c0] = (r1 > c0) ? (a_acc[cj][2] * br1 * expf(Gr1 - Gc0)) : ((r1 == c0) ? 1.0f : 0.0f);
            s_QA.a[r1][c1] = (r1 > c1) ? (a_acc[cj][3] * br1 * expf(Gr1 - Gc1)) : ((r1 == c1) ? 1.0f : 0.0f);
        }
    }
    __syncthreads();

    // Phase 4: In-place WY solve T_wy = (I + A)^{-1} in s_QA.a[64][65]
    for (int i = 1; i < C; ++i) {
        if (tid < C) {
            s_row[tid] = (tid < i) ? s_QA.a[i][tid] : 0.0f;
        }
        __syncthreads();
        if (tid < i) {
            float sum = -s_row[tid];
            #pragma unroll 4
            for (int k = tid + 1; k < i; ++k) {
                sum -= s_row[k] * s_QA.a[k][tid];
            }
            s_QA.a[i][tid] = sum;
        }
        __syncthreads();
    }

    // Pack T_wy FP32 -> s_Twy[64][72] BF16 (4096 elems -> 32 per thread)
    for (int idx = tid; idx < C * C; idx += 128) {
        int r = idx >> 6;
        int col = idx & 63;
        s_Twy[r][col] = __float2bfloat16(s_QA.a[r][col]);
    }

    // Phase 5: Scale s_K in-place by beta[i] * exp(G[i]) -> K_beta_g[64, 128]
    for (int i = wid; i < C; i += 4) {
        int d0 = lane * 4;
        float sc = s_beta[i] * expf(s_g[i]);
        uint2 raw = *reinterpret_cast<const uint2*>(&s_K[i][d0]);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 k0 = __bfloat1622float2(kp[0]);
        float2 k1 = __bfloat1622float2(kp[1]);
        __nv_bfloat162 o0 = __floats2bfloat162_rn(k0.x * sc, k0.y * sc);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(k1.x * sc, k1.y * sc);
        *reinterpret_cast<uint2*>(&s_K[i][d0]) = make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
    __syncthreads();

    // Compute W_out[64, 128] = s_Twy[64, 64] @ s_K[64, 128] (m16n8k16 BF16 TC)
    {
        const int r_base = wid * 16;
        const int r0 = r_base + grp_id;
        const int r1 = r0 + 8;
        __nv_bfloat16* W_c = W_out + base_hc;
        #pragma unroll
        for (int n_half = 0; n_half < 2; ++n_half) {
            float w_acc[8][4];
            #pragma unroll
            for (int ci = 0; ci < 8; ++ci)
                w_acc[ci][0] = w_acc[ci][1] = w_acc[ci][2] = w_acc[ci][3] = 0.0f;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                int k0 = k + tid_in * 2;
                int k1 = k0 + 8;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_Twy[r0][k0]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_Twy[r1][k0]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_Twy[r0][k1]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_Twy[r1][k1]);
                #pragma unroll
                for (int ci = 0; ci < 8; ++ci) {
                    int dn = n_half * 64 + ci * 8 + grp_id;
                    uint32_t b[2];
                    b[0] = q4_pack_bf16x2(s_K[k0][dn], s_K[k0 + 1][dn]);
                    b[1] = q4_pack_bf16x2(s_K[k1][dn], s_K[k1 + 1][dn]);
                    q4_mma_m16n8k16_bf16(w_acc[ci], a, b, w_acc[ci]);
                }
            }
            #pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                int dc0 = n_half * 64 + ci * 8 + tid_in * 2;
                *reinterpret_cast<__nv_bfloat162*>(W_c + (size_t)r0 * D + dc0) = __floats2bfloat162_rn(w_acc[ci][0], w_acc[ci][1]);
                *reinterpret_cast<__nv_bfloat162*>(W_c + (size_t)r1 * D + dc0) = __floats2bfloat162_rn(w_acc[ci][2], w_acc[ci][3]);
            }
        }
    }
    __syncthreads();

    // Phase 6: Load V_beta[64, 128] into s_K, then U_out[64, 128] = s_Twy[64, 64] @ s_K[64, 128]
    for (int i = wid; i < C; i += 4) {
        const __nv_bfloat16* row = qkv_conv + (size_t)(t0 + i) * qkv_stride + 2 * key_dim + hv * D;
        int d0 = lane * 4;
        float bt = s_beta[i];
        uint2 raw = *reinterpret_cast<const uint2*>(row + d0);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 v0 = __bfloat1622float2(vp[0]);
        float2 v1 = __bfloat1622float2(vp[1]);
        __nv_bfloat162 o0 = __floats2bfloat162_rn(v0.x * bt, v0.y * bt);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(v1.x * bt, v1.y * bt);
        *reinterpret_cast<uint2*>(&s_K[i][d0]) = make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
    __syncthreads();

    {
        const int r_base = wid * 16;
        const int r0 = r_base + grp_id;
        const int r1 = r0 + 8;
        __nv_bfloat16* U_c = U_out + base_hc;
        #pragma unroll
        for (int n_half = 0; n_half < 2; ++n_half) {
            float u_acc[8][4];
            #pragma unroll
            for (int ci = 0; ci < 8; ++ci)
                u_acc[ci][0] = u_acc[ci][1] = u_acc[ci][2] = u_acc[ci][3] = 0.0f;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                int k0 = k + tid_in * 2;
                int k1 = k0 + 8;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_Twy[r0][k0]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_Twy[r1][k0]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_Twy[r0][k1]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_Twy[r1][k1]);
                #pragma unroll
                for (int ci = 0; ci < 8; ++ci) {
                    int dn = n_half * 64 + ci * 8 + grp_id;
                    uint32_t b[2];
                    b[0] = q4_pack_bf16x2(s_K[k0][dn], s_K[k0 + 1][dn]);
                    b[1] = q4_pack_bf16x2(s_K[k1][dn], s_K[k1 + 1][dn]);
                    q4_mma_m16n8k16_bf16(u_acc[ci], a, b, u_acc[ci]);
                }
            }
            #pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                int dc0 = n_half * 64 + ci * 8 + tid_in * 2;
                *reinterpret_cast<__nv_bfloat162*>(U_c + (size_t)r0 * D + dc0) = __floats2bfloat162_rn(u_acc[ci][0], u_acc[ci][1]);
                *reinterpret_cast<__nv_bfloat162*>(U_c + (size_t)r1 * D + dc0) = __floats2bfloat162_rn(u_acc[ci][2], u_acc[ci][3]);
            }
        }
    }
#else
    (void)qkv_conv; (void)a_in; (void)b_in; (void)A_log; (void)dt_bias;
    (void)W_out; (void)U_out; (void)Qs_out; (void)Ks_out; (void)M_out; (void)G_last;
    (void)num_k_heads; (void)num_v_heads; (void)num_chunks;
#endif
}

void launch_qwen4_deltanet_chunk_prep_wy_fused_tc(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    __nv_bfloat16* W_out, __nv_bfloat16* U_out,
    __nv_bfloat16* Q_scaled, __nv_bfloat16* K_scaled,
    __nv_bfloat16* M_out, float* G_last,
    int T_chunks, int num_k_heads, int num_v_heads, cudaStream_t stream) {
    int nc = T_chunks / 64;
    if (nc <= 0) return;
    dim3 grid(num_v_heads, nc);
    qwen4_deltanet_chunk_prep_wy_fused_tc_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, a, b, A_log, dt_bias, W_out, U_out, Q_scaled, K_scaled, M_out, G_last,
        num_k_heads, num_v_heads, nc);
}

// Fused chunk_out transpose ([H, T_chunks, 128]) + 1-centered RMSNorm * gate(z) -> out ([T_chunks, H, 128])
// 4 warps/block = 4 rows, 1 warp (32 lanes x 4 elems = 128) per (t, hv) row, zero __syncthreads()!
__global__ void qwen4_deltanet_chunk_out_rmsnorm_gated_kernel(
    const __nv_bfloat16* __restrict__ O_buf,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int T_chunks, int num_v_heads, float eps, bool use_sigmoid,
    uint8_t* __restrict__ mxfp8_out,
    uint8_t* __restrict__ mxfp8_sc_out) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    int total_rows = T_chunks * num_v_heads;
    if (row >= total_rows) return;
    int t = row / num_v_heads;
    int hv = row - t * num_v_heads;

    size_t src_off = ((size_t)hv * T_chunks + t) * 128 + lane * 4;
    size_t dst_off = (size_t)row * 128 + lane * 4;

    uint2 ov = *reinterpret_cast<const uint2*>(O_buf + src_off);
    const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&ov);
    float2 f0 = __bfloat1622float2(ob[0]);
    float2 f1 = __bfloat1622float2(ob[1]);
    float ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    ss = __shfl_sync(0xFFFFFFFFu, q4_warp_sum(ss), 0);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    uint2 wv = *reinterpret_cast<const uint2*>(w + lane * 4);
    uint2 zv = *reinterpret_cast<const uint2*>(z + dst_off);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zv);
    float2 w0 = __bfloat1622float2(wb[0]);
    float2 w1 = __bfloat1622float2(wb[1]);
    float2 z0 = __bfloat1622float2(zb[0]);
    float2 z1 = __bfloat1622float2(zb[1]);

    auto apply = [&](float v, float wi, float zi) -> float {
        float vn = __bfloat162float(__float2bfloat16(v * inv)) * wi;
        float g = use_sigmoid ? q4_sigmoid(zi) : q4_silu(zi);
        return vn * g;
    };
    float r0 = apply(f0.x, w0.x, z0.x);
    float r1 = apply(f0.y, w0.y, z0.y);
    float r2 = apply(f1.x, w1.x, z1.x);
    float r3 = apply(f1.y, w1.y, z1.y);
    if (out) {
        uint2 res;
        __nv_bfloat162* rb = reinterpret_cast<__nv_bfloat162*>(&res);
        rb[0] = __floats2bfloat162_rn(r0, r1);
        rb[1] = __floats2bfloat162_rn(r2, r3);
        *reinterpret_cast<uint2*>(out + dst_off) = res;
    }
    if (mxfp8_out && mxfp8_sc_out) {
        float bmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
        uint8_t s_u8 = 127u;
        float inv_s = 0.0f;
        q4_mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
        if ((lane & 7) == 0) {
            mxfp8_sc_out[q4_mxfp8_swizzle_idx(t, hv * 4 + (lane >> 3), num_v_heads * 4)] = s_u8;
        }
        uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(r0 * inv_s, r1 * inv_s), __NV_SATFINITE, __NV_E4M3);
        uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(r2 * inv_s, r3 * inv_s), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(mxfp8_out + dst_off) = lo | (hi << 16);
    }
}

void launch_qwen4_deltanet_chunk_out_rmsnorm_gated(
    const __nv_bfloat16* O_buf, const __nv_bfloat16* z, const __nv_bfloat16* w,
    __nv_bfloat16* out, int T_chunks, int num_v_heads, int head_dim, float eps, bool use_sigmoid,
    cudaStream_t stream, uint8_t* mxfp8_out, uint8_t* mxfp8_sc_out) {
    if (head_dim == 128) {
        int rows = T_chunks * num_v_heads;
        qwen4_deltanet_chunk_out_rmsnorm_gated_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(
            O_buf, z, w, out, T_chunks, num_v_heads, eps, use_sigmoid, mxfp8_out, mxfp8_sc_out);
        return;
    }
    launch_qwen4_deltanet_chunk_out(O_buf, out, T_chunks, num_v_heads, head_dim, 64, stream);
    launch_qwen4_rmsnorm_gated(out, z, w, out, T_chunks * num_v_heads, head_dim, eps, use_sigmoid, stream);
}

__global__ void qwen4_bf16_to_f32_bulk_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

void launch_qwen4_bf16_to_f32(const __nv_bfloat16* src, float* dst, int n, cudaStream_t stream) {
    qwen4_bf16_to_f32_bulk_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
}

__global__ void qwen4_hc_mean_kernel(
    const __nv_bfloat16* __restrict__ hyper, __nv_bfloat16* __restrict__ out,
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
    const __nv_bfloat16* hyper, __nv_bfloat16* out, int T, int hc_count, int D, cudaStream_t stream) {
    int n = T * D;
    qwen4_hc_mean_kernel<<<(n + 255) / 256, 256, 0, stream>>>(hyper, out, T, hc_count, D);
}

__global__ void qwen4_rmsnorm_gated_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int head_dim, float eps, bool use_sigmoid,
    int z_tok_stride, int num_v_heads) {
    int row = blockIdx.x;
    size_t base = (size_t)row * head_dim;
    size_t z_base = base;
    if (z_tok_stride > 0 && num_v_heads > 0) {
        int t = row / num_v_heads;
        int hv = row - t * num_v_heads;
        z_base = (size_t)t * z_tok_stride + (size_t)hv * head_dim;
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
    const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w,
    __nv_bfloat16* out, int rows, int head_dim, float eps, bool use_sigmoid, cudaStream_t stream,
    int z_tok_stride, int num_v_heads) {
    qwen4_rmsnorm_gated_kernel<<<rows, 128, 0, stream>>>(
        x, z, w, out, head_dim, eps, use_sigmoid, z_tok_stride, num_v_heads);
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
    const __nv_bfloat16* __restrict__ q_proj_out, // [T, Hq, 2*HD]
    const __nv_bfloat16* __restrict__ k_in,       // [T, Hkv, HD]
    const __nv_bfloat16* __restrict__ v_in,       // [T, Hkv, HD]
    const __nv_bfloat16* __restrict__ q_norm_w,   // [HD]
    const __nv_bfloat16* __restrict__ k_norm_w,   // [HD]
    __nv_bfloat16* __restrict__ q_out,            // [T, Hq, HD]
    __nv_bfloat16* __restrict__ gate_out,         // [T, Hq, HD]
    __nv_bfloat16* __restrict__ k_cache,          // [max_seq, Hkv, HD]
    __nv_bfloat16* __restrict__ v_cache,          // [max_seq, Hkv, HD]
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps,
    const int32_t* __restrict__ d_mrope_pos, int mrope_prompt_len, int mrope_delta) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];

    auto rope_pos_for_pair = [&](int pair_idx) -> int {
        if (!d_mrope_pos) return pos;
        if (pos < mrope_prompt_len) {
            int axis = pair_idx % 3;
            return d_mrope_pos[pos * 3 + axis];
        }
        return pos + mrope_delta;
    };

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
            q4_apply_rope_pair(x0, x1, d, rope_pos_for_pair(d), rotary_dim, rope_theta);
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
            q4_apply_rope_pair(x0, x1, d, rope_pos_for_pair(d), rotary_dim, rope_theta);
            k_cache[cache_base + d] = __float2bfloat16(x0);
            k_cache[cache_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            k_cache[cache_base + d] = __float2bfloat16(s_buf[d]);
        }
    }
}

void launch_qwen4_attn_qk_prep_and_cache(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream,
    const int32_t* d_mrope_pos, int mrope_prompt_len, int mrope_delta) {
    dim3 grid(T, Hq + Hkv);
    qwen4_attn_qk_prep_kernel<<<grid, head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, k_cache, v_cache,
        T, start_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps,
        d_mrope_pos, mrope_prompt_len, mrope_delta);
}

// QSA Indexer Q prep (norm + partial RoPE)
__global__ void qwen4_qsa_q_prep_kernel(
    const __nv_bfloat16* __restrict__ idx_qk, // [T, (n_heads+1)*head_dim]
    const __nv_bfloat16* __restrict__ q_norm_w,
    __nv_bfloat16* __restrict__ idx_q_out,    // [T, n_heads, head_dim]
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[128];

    size_t in_base = (size_t)t * (n_heads + 1) * head_dim + h * head_dim;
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

// QSA Indexer K compression: mean-pool complete 4-token groups -> k_norm -> RoPE at group_start_pos
__global__ void qwen4_qsa_k_compress_kernel(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_tail,
    __nv_bfloat16* __restrict__ comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps,
    __nv_bfloat16* __restrict__ snap_tail) {
    // Single block of 128 threads handles sequential tail + completed groups cleanly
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
            __nv_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

// Parallel QSA Indexer K compression for completed groups when snap_tail == nullptr
__global__ void qwen4_qsa_k_compress_parallel_kernel(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_tail,
    __nv_bfloat16* __restrict__ comp_k_cache,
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
        __nv_bfloat16 v = (pos < start_pos)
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
    const __nv_bfloat16* __restrict__ idx_qk,
    __nv_bfloat16* __restrict__ k_tail,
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
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out, __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_tail) {
    dim3 qgrid(T, n_heads);
    qwen4_qsa_q_prep_kernel<<<qgrid, head_dim, 0, stream>>>(
        idx_qk, q_norm_w, idx_q_out, T, start_pos, n_heads, head_dim, rotary_dim, rope_theta, eps);
    int first_grp = start_pos / compress_ratio;
    int end_grp = (start_pos + T) / compress_ratio;
    int num_grps = end_grp - first_grp;
    if (snap_tail == nullptr && num_grps > 0 && head_dim <= 128) {
        qwen4_qsa_k_compress_parallel_kernel<<<num_grps, head_dim, 0, stream>>>(
            idx_qk, k_norm_w, k_tail, comp_k_cache,
            first_grp, start_pos, n_heads, head_dim, rotary_dim, compress_ratio, rope_theta, eps);
        if ((start_pos + T) % compress_ratio != 0) {
            qwen4_qsa_k_tail_update_kernel<<<1, head_dim, 0, stream>>>(
                idx_qk, k_tail, T, start_pos, n_heads, head_dim, compress_ratio);
        }
    } else {
        qwen4_qsa_k_compress_kernel<<<1, head_dim, 0, stream>>>(
            idx_qk, k_norm_w, k_tail, comp_k_cache, T, start_pos, n_heads, head_dim, rotary_dim,
            compress_ratio, rope_theta, eps, snap_tail);
    }
}

// WMMA BF16 Tensor Core QSA group scoring: 1 warp per (4 Q tokens x 16 K groups), idx_heads=4, idx_dim=128
__global__ void qwen4_qsa_score_groups_wmma_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    float* __restrict__ scores,
    int T, int start_pos, int num_groups_stride, int compress_ratio) {
    using namespace nvcuda;
    int g0 = blockIdx.x * 16;
    int t0 = blockIdx.y * 4;
    int lane = threadIdx.x; // 0..31

    __shared__ __nv_bfloat16 s_Q[16 * 128]; // 4 KB: 4 tokens x 4 heads
    __shared__ __nv_bfloat16 s_K[16 * 128]; // 4 KB: 16 groups
    __shared__ float s_S[16 * 16];          // 1 KB

    int t_valid = min(4, T - t0);
    int g_valid = min(16, num_groups_stride - g0);
    // Load s_Q[16, 128] (256 uint4s / 32 = 8 per thread)
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int u = step * 32 + lane; // 0..255
        int r = u >> 4;           // 0..15 (dt*4 + h)
        int d8 = u & 15;          // 0..15
        int dt = r >> 2;
        uint4* dst = reinterpret_cast<uint4*>(s_Q + r * 128 + d8 * 8);
        if (dt < t_valid) {
            *dst = *reinterpret_cast<const uint4*>(idx_q + ((size_t)(t0 + dt) * 4 + (r & 3)) * 128 + d8 * 8);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    // Load s_K[16, 128] (256 uint4s / 32 = 8 per thread)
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

    const float scale = 0.08838834764831845f; // rsqrt(128)
    for (int idx = lane; idx < 64; idx += 32) {
        int dt = idx >> 4; // 0..3
        int dg = idx & 15; // 0..15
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

// QSA group scoring kernel: scores[t, g] = sum_{h=0..3} relu(dot(idx_q[t, h], comp_k[g])) / sqrt(128)
__global__ void qwen4_qsa_score_groups_kernel(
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

// Select top group_budget groups per query token t (block per t, 256 threads)
__global__ void qwen4_qsa_topk_groups_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups, // [T, group_budget]
    int T, int start_pos, int num_groups_stride, int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int pos = start_pos + t;
    int complete_groups = (pos + 1) / compress_ratio;
    int32_t* out = selected_groups + (size_t)t * group_budget;

    if (complete_groups <= group_budget) {
        for (int i = threadIdx.x; i < group_budget; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    // Simple parallel threshold / top-K via radix/selection on single thread for now (complete_groups <= 65K)
    // Optimize to parallel bitonic/radix topk in hill-climbing if needed.
    const float* row = scores + (size_t)t * num_groups_stride;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    // Iterative top-k in chunks: find max, mark selected in shared or use threshold binary search!
    const int sink_groups = min(4, complete_groups);
    const int local_start = max(sink_groups, complete_groups - 16);
    const int reserved = sink_groups + (complete_groups - local_start);
    const int rem_budget = max(0, group_budget - reserved);

    // Binary search on score threshold over non-reserved middle groups [sink_groups, local_start)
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

    // Parallel deterministic top-K group selection with recency-first tie-breaking.
    // Always preserve attention sinks (first 4 groups) and recent local window (last 16 groups)
    // so QSA never blinds the model to the system header or immediately preceding context.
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

// Sparse / Full GQA-8 Attention (head_dim=256) + sigmoid(gate)
// Grid: (T, Hq), Block: 256 threads (1 thread per head_dim element)
__global__ void qwen4_sparse_attn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups, // nullptr if dense (pos+1 <= budget)
    __nv_bfloat16* __restrict__ out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x; // 0..255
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
        // Unfinished tail group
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

// WMMA BF16 Tensor Core FlashAttention-2 for dense causal prefill (T >= 16, head_dim = 256)
// Grid: ((T + 15) / 16, Hq), Block: 128 threads (4 warps)
__global__ void qwen4_dense_attn_prefill_wmma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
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

    __shared__ __nv_bfloat16 s_Q[16 * 256];     // 8 KB
    __shared__ __nv_bfloat16 s_KV[16 * 256];    // 8 KB (reused for K then V)
    __shared__ float s_S[4][256];               // 4 KB (4 warps partial QK^T)
    __shared__ __nv_bfloat16 s_P[16 * 16];      // 512 B
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_O[16 * 256];             // 16 KB running output

    // Load s_Q[16, 256] (512 uint4s = 4 per thread) and zero s_O
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int r = idx >> 5;
        int c8 = idx & 31;
        uint4* dst = reinterpret_cast<uint4*>(s_Q + r * 256 + c8 * 8);
        if (r < t_valid) {
            const uint4* src = reinterpret_cast<const uint4*>(
                q + ((size_t)(tb + r) * Hq + hq) * 256 + c8 * 8);
            *dst = *src;
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    for (int i = tid; i < 16 * 256; i += 128) s_O[i] = 0.0f;
    if (tid < 16) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    __syncthreads();

    int max_kv_pos = start_pos + tb + t_valid - 1;
    for (int kv0 = 0; kv0 <= max_kv_pos; kv0 += 16) {
        int kv_valid = min(16, max_kv_pos - kv0 + 1);
        // Load K tile [16, 256]
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int c = idx >> 5;
            int d8 = idx & 31;
            uint4* dst = reinterpret_cast<uint4*>(s_KV + c * 256 + d8 * 8);
            if (c < kv_valid) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    k_cache + ((size_t)(kv0 + c) * Hkv + hkv) * 256 + d8 * 8);
                *dst = *src;
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // QK^T: each warp accumulates 64 dims (4 x 16)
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

        // Sum 4 warps + scale + causal mask -> s_S[0][r*16 + c]
        for (int i = tid; i < 256; i += 128) {
            int r = i >> 4;
            int c = i & 15;
            int q_pos = start_pos + tb + r;
            int k_pos = kv0 + c;
            if (r < t_valid && c < kv_valid && k_pos <= q_pos) {
                float sum = s_S[0][i] + s_S[1][i] + s_S[2][i] + s_S[3][i];
                s_S[0][i] = sum * scale;
            } else {
                s_S[0][i] = -FLT_MAX;
            }
        }
        __syncthreads();

        // Online softmax: 16 threads (1 per row r)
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
        // Load V tile [16, 256] into s_KV in parallel? Wait for softmax sync first so s_KV is free
        __syncthreads();

        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int c = idx >> 5;
            int d8 = idx & 31;
            uint4* dst = reinterpret_cast<uint4*>(s_KV + c * 256 + d8 * 8);
            if (c < kv_valid) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    v_cache + ((size_t)(kv0 + c) * Hkv + hkv) * 256 + d8 * 8);
                *dst = *src;
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
        // Rescale s_O by s_alpha[r]
        for (int i = tid; i < 16 * 256; i += 128) {
            int r = i >> 8;
            s_O[i] *= s_alpha[r];
        }
        __syncthreads();

        // PV: each warp handles 4 tiles of 16 dims (64 dims/warp)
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

    // Final normalize + sigmoid(gate) + write out
    for (int i = tid; i < t_valid * 256; i += 128) {
        int r = i >> 8;
        int d = i & 255;
        float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        size_t o_off = ((size_t)(tb + r) * Hq + hq) * 256 + d;
        float g_val = q4_sigmoid(__bfloat162float(gate[o_off]));
        out[o_off] = __float2bfloat16(s_O[i] * inv_l * g_val);
    }
}

// GQA-8 Warp-Vectorized Sparse Attention for Prefill (T >= 1, head_dim=256, compress_ratio=4, Hq == Hkv * 8)
// Grid: (T, Hkv), Block: 256 threads (8 warps = 8 Q heads sharing 1 KV head, 32 lanes * 8 elems = 256)
__global__ void qwen4_sparse_attn_prefill_gqa8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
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

        // Compute all valid_cnt (<=4) QK dots first, then do ONE softmax rescale per group
        float dots[4];
        float g_max = -FLT_MAX;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < valid_cnt) {
                uint4 kv = s_K[r][lane];
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 kf = __bfloat1622float2(kb[j]);
                    dot += q_reg[2 * j] * kf.x + q_reg[2 * j + 1] * kf.y;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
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
                uint4 vv = s_V[r][lane];
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 vf = __bfloat1622float2(vb[j]);
                    acc[2 * j]     += p * vf.x;
                    acc[2 * j + 1] += p * vf.y;
                }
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
        float o0 = acc[2 * j]     * inv_l * q4_sigmoid(gf.x);
        float o1 = acc[2 * j + 1] * inv_l * q4_sigmoid(gf.y);
        ob[j] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<uint4*>(out + q_base) = ov;
}

// Tensor Core (m16n8k16 BF16) GQA-8 Sparse Attention for Prefill (head_dim=256, compress_ratio=4, Hq=Hkv*8)
// Processes 16 KV tokens (4 QSA groups) x 8 Q heads per MMA step with register-resident O accumulators.
// Grid: (T, Hkv), Block: 128 threads (4 warps, each owns 64 dims of head_dim=256).
__global__ void qwen4_sparse_attn_prefill_gqa8_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    int start_pos, int Hq, int Hkv, int compress_ratio, int group_budget) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0..3
    const int lane = tid & 31;      // 0..31
    const int grp_id = lane >> 2;   // 0..7
    const int tid_in = lane & 3;    // 0..3
    const int pos = start_pos + t;
    const float scale = 0.0625f;    // rsqrt(256)

    // Preload Q[8, d_start..d_start+63] into MMA B-fragments (4 steps of k=16)
    const int d_start = wid * 64;
    const size_t q_tok_base = ((size_t)t * Hq + (size_t)hkv * 8) * 256;
    uint32_t q_frag[4][2];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        size_t q_off = q_tok_base + (size_t)grp_id * 256 + d_start + ki * 16 + tid_in * 2;
        q_frag[ki][0] = *reinterpret_cast<const uint32_t*>(q + q_off);
        q_frag[ki][1] = *reinterpret_cast<const uint32_t*>(q + q_off + 8);
    }

    // Shared memory: ~19.5 KB -> >=4 blocks/SM on Blackwell (100 KB smem/SM)
    __shared__ __nv_bfloat16 s_K[16][264];   // 8448 B (padded to avoid bank conflicts)
    __shared__ __nv_bfloat16 s_V[16][264];   // 8448 B
    __shared__ float s_S[4][16][8];          // 2048 B
    __shared__ __nv_bfloat16 s_P[8][16];     // 256 B
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ uint8_t s_valid[16];

    if (tid < 8) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }

    // Register-resident O accumulators: 4 tiles of 16 dims = 64 dims per warp
    float o_acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f;
        o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }

    auto process_tile16 = [&](const int kv_pos_arr[16]) {
        if (tid < 16) {
            s_valid[tid] = (kv_pos_arr[tid] >= 0 && kv_pos_arr[tid] <= pos) ? 1 : 0;
        }
        // Load K[16, 256] and V[16, 256] (512 uint4 each -> 4 uint4 per thread)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx = step * 128 + tid;
            int r = idx >> 5;
            int d8 = idx & 31;
            int kp = kv_pos_arr[r];
            uint4 kv_val = make_uint4(0, 0, 0, 0);
            uint4 vv_val = make_uint4(0, 0, 0, 0);
            if (kp >= 0 && kp <= pos) {
                size_t kv_off = ((size_t)kp * Hkv + hkv) * 256 + d8 * 8;
                kv_val = *reinterpret_cast<const uint4*>(k_cache + kv_off);
                vv_val = *reinterpret_cast<const uint4*>(v_cache + kv_off);
            }
            *reinterpret_cast<uint4*>(&s_K[r][d8 * 8]) = kv_val;
            *reinterpret_cast<uint4*>(&s_V[r][d8 * 8]) = vv_val;
        }
        __syncthreads();

        // 1. QK^T: K[16, 64] @ Q^T[64, 8] -> partial S[16, 8] per warp
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int col = d_start + ki * 16 + tid_in * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&s_K[grp_id][col]);
            a[1] = *reinterpret_cast<const uint32_t*>(&s_K[grp_id + 8][col]);
            a[2] = *reinterpret_cast<const uint32_t*>(&s_K[grp_id][col + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&s_K[grp_id + 8][col + 8]);
            q4_mma_m16n8k16_bf16(s_acc, a, q_frag[ki], s_acc);
        }
        s_S[wid][grp_id][tid_in * 2]         = s_acc[0];
        s_S[wid][grp_id][tid_in * 2 + 1]     = s_acc[1];
        s_S[wid][grp_id + 8][tid_in * 2]     = s_acc[2];
        s_S[wid][grp_id + 8][tid_in * 2 + 1] = s_acc[3];
        __syncthreads();

        // 2. Parallel Online Softmax: 128 threads = 8 Q heads x 16 KV tokens
        {
            int h = tid >> 4;   // 0..7
            int r = tid & 15;   // 0..15
            float s = s_valid[r]
                ? ((s_S[0][r][h] + s_S[1][r][h] + s_S[2][r][h] + s_S[3][r][h]) * scale)
                : -FLT_MAX;
            float g_max = s;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, off));
            }
            float m_old = s_m[h];
            float m_new = fmaxf(m_old, g_max);
            float alpha = (m_old > -1e30f) ? __expf(m_old - m_new) : 0.0f;
            float p = (s > -1e30f) ? __expf(s - m_new) : 0.0f;
            float l_sum = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l_sum += __shfl_xor_sync(0xFFFFFFFFu, l_sum, off);
            }
            s_P[h][r] = __float2bfloat16(p);
            if (r == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + l_sum;
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // 3. Rescale register O accumulators & accumulate O^T[256, 8] += V^T[256, 16] @ P[16, 8]
        float a0 = s_alpha[tid_in * 2];
        float a1 = s_alpha[tid_in * 2 + 1];
        uint32_t pb[2];
        pb[0] = *reinterpret_cast<const uint32_t*>(&s_P[grp_id][tid_in * 2]);
        pb[1] = *reinterpret_cast<const uint32_t*>(&s_P[grp_id][tid_in * 2 + 8]);
        int k0 = tid_in * 2;
        int k1 = k0 + 8;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o_acc[j][0] *= a0; o_acc[j][1] *= a1;
            o_acc[j][2] *= a0; o_acc[j][3] *= a1;
            int dr0 = d_start + j * 16 + grp_id;
            int dr1 = dr0 + 8;
            uint32_t va[4];
            va[0] = q4_pack_bf16x2(s_V[k0][dr0], s_V[k0 + 1][dr0]);
            va[1] = q4_pack_bf16x2(s_V[k0][dr1], s_V[k0 + 1][dr1]);
            va[2] = q4_pack_bf16x2(s_V[k1][dr0], s_V[k1 + 1][dr0]);
            va[3] = q4_pack_bf16x2(s_V[k1][dr1], s_V[k1 + 1][dr1]);
            q4_mma_m16n8k16_bf16(o_acc[j], va, pb, o_acc[j]);
        }
        __syncthreads();
    };

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        for (int kv0 = 0; kv0 <= pos; kv0 += 16) {
            int kv_pos_arr[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) kv_pos_arr[r] = kv0 + r;
            process_tile16(kv_pos_arr);
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; gi += 4) {
            int kv_pos_arr[16];
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                int32_t g = (gi + sg < group_budget) ? grps[gi + sg] : -1;
                int base_p = (g >= 0) ? (g * 4) : -1;
                #pragma unroll
                for (int sr = 0; sr < 4; ++sr) {
                    kv_pos_arr[sg * 4 + sr] = (base_p >= 0) ? (base_p + sr) : -1;
                }
            }
            process_tile16(kv_pos_arr);
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        int tail_cnt = pos + 1 - tail_start;
        if (tail_cnt > 0) {
            int kv_pos_arr[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) kv_pos_arr[r] = (r < tail_cnt) ? (tail_start + r) : -1;
            process_tile16(kv_pos_arr);
        }
    }

    // Final epilogue: scatter register O -> s_out (reusing s_K, 8192 B = 8*256 floats), then coalesced write
    float* s_out = reinterpret_cast<float*>(&s_K[0][0]);
    int h0 = tid_in * 2;
    int h1 = h0 + 1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int dr0 = d_start + j * 16 + grp_id;
        int dr1 = dr0 + 8;
        s_out[h0 * 256 + dr0] = o_acc[j][0];
        s_out[h1 * 256 + dr0] = o_acc[j][1];
        s_out[h0 * 256 + dr1] = o_acc[j][2];
        s_out[h1 * 256 + dr1] = o_acc[j][3];
    }
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int idx = step * 128 + tid; // 0..255 (8 heads x 32 uint4s)
        int h = idx >> 5;
        int d8 = idx & 31;
        float inv_l = (s_l[h] > 0.0f) ? (1.0f / s_l[h]) : 0.0f;
        size_t o_off = q_tok_base + (size_t)h * 256 + d8 * 8;
        uint4 gv = *reinterpret_cast<const uint4*>(gate + o_off);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        const float* op = s_out + h * 256 + d8 * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(gb[j]);
            float o0 = op[2 * j]     * inv_l * q4_sigmoid(gf.x);
            float o1 = op[2 * j + 1] * inv_l * q4_sigmoid(gf.y);
            ob[j] = __floats2bfloat162_rn(o0, o1);
        }
        *reinterpret_cast<uint4*>(out + o_off) = ov;
    }
#endif
}

void launch_qwen4_sparse_attn(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __nv_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    int max_pos = start_pos + T - 1;
    int group_budget = budget / compress_ratio;

    // Fast path: split straddling chunk so [0 .. budget) ALWAYS uses 16x16 dense WMMA
    if (start_pos < budget && max_pos + 1 > budget && head_dim == 256) {
        int dense_T = budget - start_pos;
        if (dense_T >= 16) {
            dim3 fgrid((dense_T + 15) / 16, Hq);
            qwen4_dense_attn_prefill_wmma_kernel<<<fgrid, 128, 0, stream>>>(
                q, gate, k_cache, v_cache, out, dense_T, start_pos, Hq, Hkv, head_dim);
            // Advance pointers to sparse tail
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
            qwen4_qsa_score_groups_wmma_kernel<<<sgrid, 32, 0, stream>>>(
                idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups, compress_ratio);
        } else {
            int threads = 128;
            dim3 sgrid((max_groups + threads - 1) / threads, T);
            qwen4_qsa_score_groups_kernel<<<sgrid, threads, 0, stream>>>(
                idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups, idx_heads, idx_dim, compress_ratio);
        }
        qwen4_qsa_topk_groups_kernel<<<T, 256, 0, stream>>>(
            d_group_scores, d_selected_groups, T, start_pos, max_groups, compress_ratio, group_budget);
        sel_ptr = d_selected_groups;
    } else if (T >= 16 && head_dim == 256) {
        dim3 fgrid((T + 15) / 16, Hq);
        qwen4_dense_attn_prefill_wmma_kernel<<<fgrid, 128, 0, stream>>>(
            q, gate, k_cache, v_cache, out, T, start_pos, Hq, Hkv, head_dim);
        return;
    }
    if (head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        if (T >= 16) {
            qwen4_sparse_attn_prefill_gqa8_tc_kernel<<<dim3(T, Hkv), 128, 0, stream>>>(
                q, gate, k_cache, v_cache, sel_ptr, out, start_pos, Hq, Hkv, compress_ratio, group_budget);
        } else {
            qwen4_sparse_attn_prefill_gqa8_kernel<<<dim3(T, Hkv), 256, 0, stream>>>(
                q, gate, k_cache, v_cache, sel_ptr, out, start_pos, Hq, Hkv, compress_ratio, group_budget);
        }
    } else {
        dim3 agrid(T, Hq);
        qwen4_sparse_attn_kernel<<<agrid, head_dim, 0, stream>>>(
            q, gate, k_cache, v_cache, sel_ptr, out, T, start_pos, Hq, Hkv, head_dim, compress_ratio, group_budget);
    }
}

// CUDA-Graph-safe T=1 decode kernels reading pos from device pointer d_pos
__global__ void qwen4_attn_qk_prep_decode_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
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
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    qwen4_attn_qk_prep_decode_dpos_kernel<<<Hq + Hkv, head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, k_cache, v_cache,
        d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_decode_dpos_kernel(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_tail,
    __nv_bfloat16* __restrict__ comp_k_cache,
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
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out, __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream) {
    (void)q_norm_w; (void)idx_q_out; // dense decode (pos < budget) only needs K compression maintained
    qwen4_qsa_k_compress_decode_dpos_kernel<<<1, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, k_tail, comp_k_cache, d_pos, n_heads, head_dim, rotary_dim,
        compress_ratio, rope_theta, eps);
}

__global__ void qwen4_dense_attn_decode_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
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
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    __nv_bfloat16* out, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream) {
    qwen4_dense_attn_decode_dpos_kernel<<<Hq, head_dim, 0, stream>>>(
        q, gate, k_cache, v_cache, out, d_pos, Hq, Hkv, head_dim);
}

// General T>=1 CUDA-Graph-safe verify kernels reading start_pos from d_pos
__global__ void qwen4_attn_qk_prep_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ d_pos,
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
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    qwen4_attn_qk_prep_dpos_kernel<<<dim3(T, Hq + Hkv), head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, k_cache, v_cache,
        d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_dpos_kernel(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_tail, __nv_bfloat16* __restrict__ comp_k_cache,
    int T, const int32_t* __restrict__ d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps,
    __nv_bfloat16* __restrict__ snap_tail) {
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
            __nv_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_k_compress_dpos(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_tail) {
    qwen4_qsa_k_compress_dpos_kernel<<<1, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, k_tail, comp_k_cache, T, d_pos, n_heads, head_dim, rotary_dim,
        compress_ratio, rope_theta, eps, snap_tail);
}

__global__ void qwen4_dense_attn_dpos_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out, const int32_t* __restrict__ d_pos,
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
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    __nv_bfloat16* out, int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream) {
    qwen4_dense_attn_dpos_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
        q, gate, k_cache, v_cache, out, d_pos, Hq, Hkv, head_dim);
}

// CUDA-Graph-safe QSA Q prep (no-op when start_pos + T <= budget)
__global__ void qwen4_qsa_q_prep_dpos_kernel(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w,
    __nv_bfloat16* __restrict__ idx_q_out,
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

    size_t in_base = (size_t)t * (n_heads + 1) * head_dim + h * head_dim;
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
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out, __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, int budget, float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_tail) {
    qwen4_qsa_q_prep_dpos_kernel<<<dim3(T, n_heads), head_dim, 0, stream>>>(
        idx_qk, q_norm_w, idx_q_out, T, d_pos, n_heads, head_dim, rotary_dim, budget, rope_theta, eps);
    qwen4_qsa_k_compress_dpos_kernel<<<1, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, k_tail, comp_k_cache, T, d_pos, n_heads, head_dim, rotary_dim,
        compress_ratio, rope_theta, eps, snap_tail);
}

// CUDA-Graph-safe grid-stride QSA group scoring (fixed grid (64, T), no-op when pos+1 <= budget)
__global__ void qwen4_qsa_score_groups_dpos_kernel(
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

// CUDA-Graph-safe parallel deterministic top-K group selection (no-op when pos+1 <= budget)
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
    int32_t* out = selected_groups + (size_t)t * group_budget;

    if (complete_groups <= group_budget) {
        for (int i = threadIdx.x; i < group_budget; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    const float* row = scores + (size_t)t * max_groups_stride;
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

// CUDA-Graph-safe unified dense-or-sparse attention reading *d_pos
__global__ void qwen4_sparse_attn_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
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

// GQA-8 Warp-Vectorized Split-K FlashDecoding for both Dense (pos+1 <= budget) and Sparse QSA (pos+1 > budget)
// Grid: (T, Hkv, S=8), Block: 256 threads (8 warps = 8 Q heads per KV head, 32 lanes * 8 elems = 256 head_dim)
static constexpr int kQ4SplitK = 8;

__global__ void qwen4_sparse_attn_splitk_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ part_o,   // [T, Hq, S, 256]
    float* __restrict__ part_ml,  // [T, Hq, S, 2]
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int s = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7 (Q head within GQA-8 group)
    const int lane = tid & 31;  // 0..31 (owns 8 consecutive BF16 dims)
    const int hq = hkv * 8 + wid;
    const int pos = (*d_pos) + t;
    const float scale = 0.0625f; // rsqrtf(256.0f)

    // Load Q[t, hq, lane*8 .. lane*8+7] into registers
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

        // Compute all valid_cnt (<=4) QK dots first, then do ONE softmax rescale per group
        float dots[4];
        float g_max = -FLT_MAX;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < valid_cnt) {
                uint4 kv = s_K[r][lane];
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 kf = __bfloat1622float2(kb[j]);
                    dot += q_reg[2 * j] * kf.x + q_reg[2 * j + 1] * kf.y;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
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
                uint4 vv = s_V[r][lane];
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 vf = __bfloat1622float2(vb[j]);
                    acc[2 * j]     += p * vf.x;
                    acc[2 * j + 1] += p * vf.y;
                }
            }
        }
        __syncthreads();
    };

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 4) / 4;
        int b_start = (n_blks * s) / kQ4SplitK;
        int b_end   = (n_blks * (s + 1)) / kQ4SplitK;
        for (int b = b_start; b < b_end; ++b) {
            int base_p = b * 4;
            int valid_cnt = min(4, pos + 1 - base_p);
            process_group(base_p, valid_cnt);
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        int gi_start = (group_budget * s) / kQ4SplitK;
        int gi_end   = (group_budget * (s + 1)) / kQ4SplitK;
        for (int gi = gi_start; gi < gi_end; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        if (s == kQ4SplitK - 1) {
            int complete_groups = (pos + 1) / compress_ratio;
            int tail_start = complete_groups * compress_ratio;
            int tail_cnt = pos + 1 - tail_start;
            if (tail_cnt > 0) process_group(tail_start, tail_cnt);
        }
    }

    size_t ml_idx = (((size_t)t * Hq + hq) * kQ4SplitK + s) * 2;
    if (lane == 0) {
        part_ml[ml_idx]     = m_i;
        part_ml[ml_idx + 1] = l_i;
    }
    size_t o_base = (((size_t)t * Hq + hq) * kQ4SplitK + s) * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        part_o[o_base + j] = acc[j];
    }
}

__global__ void qwen4_sparse_attn_splitk_reduce_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int Hq) {
    const int t = blockIdx.x;
    const int hq = blockIdx.y;
    const int d = threadIdx.x; // 0..255

    float m_max = -FLT_MAX;
    float m_arr[kQ4SplitK], l_arr[kQ4SplitK];
    size_t ml_base = ((size_t)t * Hq + hq) * kQ4SplitK * 2;
    #pragma unroll
    for (int s = 0; s < kQ4SplitK; ++s) {
        m_arr[s] = part_ml[ml_base + s * 2];
        l_arr[s] = part_ml[ml_base + s * 2 + 1];
        if (l_arr[s] > 0.0f && m_arr[s] > m_max) m_max = m_arr[s];
    }
    float l_tot = 0.0f;
    float o_acc = 0.0f;
    size_t o_base = ((size_t)t * Hq + hq) * kQ4SplitK * 256 + d;
    #pragma unroll
    for (int s = 0; s < kQ4SplitK; ++s) {
        if (l_arr[s] > 0.0f) {
            float w = expf(m_arr[s] - m_max);
            l_tot += w * l_arr[s];
            o_acc += w * part_o[o_base + (size_t)s * 256];
        }
    }
    float o_val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    size_t q_base = ((size_t)t * Hq + hq) * 256 + d;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base]));
    out[q_base] = __float2bfloat16(o_val * g_val);
}

void launch_qwen4_sparse_attn_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    int group_budget = budget / compress_ratio;
    qwen4_qsa_score_groups_dpos_kernel<<<dim3(64, T), 128, 0, stream>>>(
        idx_q, comp_k_cache, d_group_scores, T, d_pos, max_groups_stride,
        idx_heads, idx_dim, compress_ratio, budget);
    qwen4_qsa_topk_groups_dpos_kernel<<<T, 256, 0, stream>>>(
        d_group_scores, d_selected_groups, T, d_pos, max_groups_stride,
        compress_ratio, group_budget, budget);
    if (d_part_o && d_part_ml && head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_splitk_dpos_kernel<<<dim3(T, Hkv, kQ4SplitK), 256, 0, stream>>>(
            q, k_cache, v_cache, d_selected_groups, d_part_o, d_part_ml, d_pos,
            Hq, Hkv, compress_ratio, group_budget, budget);
        qwen4_sparse_attn_splitk_reduce_kernel<<<dim3(T, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
    } else {
        qwen4_sparse_attn_dpos_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache, v_cache, d_selected_groups, out, d_pos,
            Hq, Hkv, head_dim, compress_ratio, group_budget, budget);
    }
}

// ---------------------------------------------------------------------------
// 6. MoE Router (E=256, top-8, softmax + norm_topk_prob)
// ---------------------------------------------------------------------------
__global__ void qwen4_moe_router_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int E, int K, bool norm_topk_prob) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 256 threads for E=256
    __shared__ float s_prob[256];
    __shared__ float smem[32];

    float val = (tid < E) ? __bfloat162float(logits[(size_t)t * E + tid]) : -FLT_MAX;
    // Max reduce
    s_prob[tid] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_prob[tid + s] > s_prob[tid]) s_prob[tid] = s_prob[tid + s];
        __syncthreads();
    }
    float max_v = s_prob[0];
    float ex = (tid < E) ? expf(val - max_v) : 0.0f;
    float sum_ex = q4_block_sum(ex, smem);
    s_prob[tid] = ex / sum_ex;
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float best_v = -1.0f;
            int best_i = 0;
            for (int e = 0; e < E; ++e) {
                if (s_prob[e] > best_v) {
                    best_v = s_prob[e];
                    best_i = e;
                }
            }
            topk_ids[(size_t)t * K + k] = best_i;
            topk_weights[(size_t)t * K + k] = best_v;
            wsum += best_v;
            s_prob[best_i] = -2.0f;
        }
        if (norm_topk_prob && wsum > 0.0f) {
            for (int k = 0; k < K; ++k) topk_weights[(size_t)t * K + k] /= wsum;
        }
    }
}

__global__ void qwen4_moe_router_warp256_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int E, int K, bool norm_topk_prob) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    float v[8];
    float mx = -FLT_MAX;
    const __nv_bfloat16* row = logits + (size_t)t * E;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane + i * 32;
        float val = (idx < E) ? __bfloat162float(row[idx]) : -FLT_MAX;
        v[i] = val;
        if (val > mx) mx = val;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (ov > mx) mx = ov;
    }
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane + i * 32;
        float ex = (idx < E) ? expf(v[i] - mx) : 0.0f;
        v[i] = ex;
        sum += ex;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = v[i] / sum;
    }

    int out_ids[8];
    float out_wts[8];
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -1.0f;
        int bi = E;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            if (idx < E && v[i] > bv) {
                bv = v[i];
                bi = idx;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if ((bi & 31) == lane) {
            int slot = bi >> 5;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == slot) v[i] = -2.0f;
            }
        }
        if (lane == 0) {
            out_ids[k] = bi;
            out_wts[k] = bv;
            wsum += bv;
        }
    }
    if (lane == 0) {
        float inv_w = (norm_topk_prob && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < K; ++k) {
            topk_ids[(size_t)t * K + k] = out_ids[k];
            topk_weights[(size_t)t * K + k] = out_wts[k] * inv_w;
        }
    }
}

void launch_qwen4_moe_router(
    const __nv_bfloat16* logits, int32_t* topk_ids, float* topk_weights,
    int T, int E, int K, bool norm_topk_prob, cudaStream_t stream) {
    if (E <= 256 && K <= 8) {
        qwen4_moe_router_warp256_kernel<<<T, 32, 0, stream>>>(logits, topk_ids, topk_weights, E, K, norm_topk_prob);
        return;
    }
    qwen4_moe_router_kernel<<<T, 256, 0, stream>>>(logits, topk_ids, topk_weights, E, K, norm_topk_prob);
}

// SPEC-20B: Standalone T=1 zero-sync mapped pinned host handoff kernel (1 block x 256 threads).
// Copies topk_ids (+ optional topk_weights & x_bf16[D]) to mapped pinned host memory, fences at system
// scope, and publishes incremented monotonic ready_seq via st.release.sys.global.u32.
__global__ void qwen4_export_t1_handoff_kernel(
    const int32_t* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_weights,
    const __nv_bfloat16* __restrict__ d_x,
    Qwen4T1HandoffHeader* __restrict__ dst_hdr,
    uint16_t* __restrict__ dst_x_bf16,
    uint32_t* __restrict__ d_gpu_seq,
    int K, int D) {
    const int tid = threadIdx.x;
    if (tid < K) {
        dst_hdr->topk_ids[tid] = d_topk_ids[tid];
        if (d_topk_weights != nullptr) {
            dst_hdr->topk_weights[tid] = d_topk_weights[tid];
        }
    }
    if (d_x != nullptr && dst_x_bf16 != nullptr) {
        if ((D & 7) == 0 && (reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) {
            const int n4 = D >> 3;
            const uint4* src4 = reinterpret_cast<const uint4*>(d_x);
            uint4* dst4 = reinterpret_cast<uint4*>(dst_x_bf16);
            for (int i = tid; i < n4; i += blockDim.x) {
                dst4[i] = src4[i];
            }
        } else {
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(d_x);
            for (int i = tid; i < D; i += blockDim.x) {
                dst_x_bf16[i] = src16[i];
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t next_seq = (*d_gpu_seq) + 1u;
        *d_gpu_seq = next_seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&dst_hdr->ready_seq), "r"(next_seq) : "memory");
#else
        *reinterpret_cast<volatile uint32_t*>(&dst_hdr->ready_seq) = next_seq;
#endif
    }
}

void launch_qwen4_export_t1_handoff(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const __nv_bfloat16* d_x,
    Qwen4T1HandoffHeader* d_handoff_hdr,
    uint16_t* d_handoff_x,
    uint32_t* d_gpu_seq,
    int K, int D,
    cudaStream_t stream) {
    qwen4_export_t1_handoff_kernel<<<1, 256, 0, stream>>>(
        d_topk_ids, d_topk_weights, d_x, d_handoff_hdr, d_handoff_x, d_gpu_seq, K, D);
}

// SPEC-20B: Fused T=1 MoE router (softmax + top-K) + mapped pinned host handoff (1 block x 256 threads).
// Overlaps optional 4 KiB d_x PCIe write with router softmax/top-K and publishes ready_seq with zero extra launch.
__global__ void qwen4_moe_router_t1_handoff_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ d_x,
    Qwen4T1HandoffHeader* __restrict__ dst_hdr,
    uint16_t* __restrict__ dst_x_bf16,
    uint32_t* __restrict__ d_gpu_seq,
    int E, int K, int D,
    bool norm_topk_prob,
    bool export_weights) {
    const int tid = threadIdx.x; // 256 threads for E=256
    __shared__ float s_prob[256];
    __shared__ float smem[32];
    __shared__ int32_t s_ids[8];
    __shared__ float s_w[8];

    // Issue optional x_bf16[D] mapped pinned writes early so PCIe transactions overlap softmax/top-K
    if (d_x != nullptr && dst_x_bf16 != nullptr) {
        if ((D & 7) == 0 && (reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) {
            const int n4 = D >> 3;
            const uint4* src4 = reinterpret_cast<const uint4*>(d_x);
            uint4* dst4 = reinterpret_cast<uint4*>(dst_x_bf16);
            for (int i = tid; i < n4; i += blockDim.x) {
                dst4[i] = src4[i];
            }
        } else {
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(d_x);
            for (int i = tid; i < D; i += blockDim.x) {
                dst_x_bf16[i] = src16[i];
            }
        }
    }

    float val = (tid < E) ? __bfloat162float(logits[tid]) : -FLT_MAX;
    s_prob[tid] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_prob[tid + s] > s_prob[tid]) s_prob[tid] = s_prob[tid + s];
        __syncthreads();
    }
    float max_v = s_prob[0];
    float ex = (tid < E) ? expf(val - max_v) : 0.0f;
    float sum_ex = q4_block_sum(ex, smem);
    s_prob[tid] = ex / sum_ex;
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float best_v = -1.0f;
            int best_i = 0;
            for (int e = 0; e < E; ++e) {
                if (s_prob[e] > best_v) {
                    best_v = s_prob[e];
                    best_i = e;
                }
            }
            s_ids[k] = best_i;
            s_w[k] = best_v;
            wsum += best_v;
            s_prob[best_i] = -2.0f;
        }
        if (norm_topk_prob && wsum > 0.0f) {
            for (int k = 0; k < K; ++k) s_w[k] /= wsum;
        }
        for (int k = 0; k < K; ++k) {
            topk_ids[k] = s_ids[k];
            topk_weights[k] = s_w[k];
            if (dst_hdr != nullptr) {
                dst_hdr->topk_ids[k] = s_ids[k];
                if (export_weights) {
                    dst_hdr->topk_weights[k] = s_w[k];
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0 && dst_hdr != nullptr && d_gpu_seq != nullptr) {
        __threadfence_system();
        const uint32_t next_seq = (*d_gpu_seq) + 1u;
        *d_gpu_seq = next_seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&dst_hdr->ready_seq), "r"(next_seq) : "memory");
#else
        *reinterpret_cast<volatile uint32_t*>(&dst_hdr->ready_seq) = next_seq;
#endif
    }
}

void launch_qwen4_moe_router_t1_handoff(
    const __nv_bfloat16* logits,
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* d_x,
    Qwen4T1HandoffHeader* d_handoff_hdr,
    uint16_t* d_handoff_x,
    uint32_t* d_gpu_seq,
    int E, int K, int D,
    bool norm_topk_prob,
    bool export_weights,
    cudaStream_t stream) {
    qwen4_moe_router_t1_handoff_kernel<<<1, 256, 0, stream>>>(
        logits, topk_ids, topk_weights, d_x, d_handoff_hdr, d_handoff_x, d_gpu_seq,
        E, K, D, norm_topk_prob, export_weights);
}

// Fused T=1 cooperative router GEMV (E=256, D=2048) + softmax + top-K (256 blocks x 128 threads on >=128 SMs)
__global__ void __launch_bounds__(128, 4) qwen4_moe_router_fused_t1_coop_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate,
    __nv_bfloat16* __restrict__ logits_scratch,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int E, int D, int K, bool norm_topk_prob) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    const int e = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (e < E) {
        const int K8 = D >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        const uint4* w4 = reinterpret_cast<const uint4*>(w_gate + (size_t)e * D);
        float acc = 0.0f;
        #pragma unroll 2
        for (int i = tid; i < K8; i += 128) {
            uint4 wv = __ldcs(&w4[i]);
            uint4 xv = __ldg(&x4[i]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wb[j]);
                float2 xf = __bfloat1622float2(xb[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        __shared__ float s_red[4];
        acc = q4_warp_sum(acc);
        if (lane == 0) s_red[wid] = acc;
        __syncthreads();
        if (tid == 0) {
            logits_scratch[e] = __float2bfloat16((s_red[0] + s_red[1]) + (s_red[2] + s_red[3]));
        }
    }
    grid.sync();

    if (e == 0) {
        __shared__ float s_prob[256];
        __shared__ float s_max[4];
        __shared__ float s_red[32];
        float v0 = (tid < E) ? __bfloat162float(logits_scratch[tid]) : -FLT_MAX;
        float v1 = (tid + 128 < E) ? __bfloat162float(logits_scratch[tid + 128]) : -FLT_MAX;
        float mx = fmaxf(v0, v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0) s_max[wid] = mx;
        __syncthreads();
        mx = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float p0 = (tid < E) ? expf(v0 - mx) : 0.0f;
        float p1 = (tid + 128 < E) ? expf(v1 - mx) : 0.0f;
        float sum = q4_block_sum(p0 + p1, s_red);
        float inv_sum = 1.0f / sum;
        if (tid < E) s_prob[tid] = p0 * inv_sum;
        if (tid + 128 < E) s_prob[tid + 128] = p1 * inv_sum;
        __syncthreads();
        if (tid == 0) {
            float wsum = 0.0f;
            for (int k = 0; k < K; ++k) {
                float best_v = -1.0f;
                int best_i = 0;
                for (int ee = 0; ee < E; ++ee) {
                    if (s_prob[ee] > best_v) {
                        best_v = s_prob[ee];
                        best_i = ee;
                    }
                }
                topk_ids[k] = best_i;
                topk_weights[k] = best_v;
                wsum += best_v;
                s_prob[best_i] = -2.0f;
            }
            if (norm_topk_prob && wsum > 0.0f) {
                for (int k = 0; k < K; ++k) topk_weights[k] /= wsum;
            }
        }
    }
}

void launch_qwen4_moe_router_fused_t1_coop(
    const __nv_bfloat16* x, const __nv_bfloat16* w_gate,
    __nv_bfloat16* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int E, int D, int K, bool norm_topk_prob, cudaStream_t stream) {
    void* args[] = { &x, &w_gate, &logits_scratch, &topk_ids, &topk_weights, &E, &D, &K, &norm_topk_prob };
    cudaLaunchCooperativeKernel((const void*)qwen4_moe_router_fused_t1_coop_kernel,
                                dim3(E), dim3(128), args, 0, stream);
}

// ---------------------------------------------------------------------------
// 7. ModelOpt NVFP4 MoE (Vectorized uint2 + uint4 loads)
// ---------------------------------------------------------------------------
// Pass 1: gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, inter / 4), Block: 128 threads (4 warps, 1 warp per output row)
template <bool USE_LDG>
__global__ void qwen4_moe_nvfp4_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_buf,
    int D, int inter, int K, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk / K;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + wid;
    if (row >= inter) return;

    const __nv_bfloat16* x_row = x + (size_t)t * D;
    size_t w_stride_row = (size_t)D / 2;
    size_t sc_stride_row = (size_t)D / 16;
    size_t e_w_off = ((size_t)e * inter + row) * w_stride_row;
    size_t e_sc_off = ((size_t)e * inter + row) * sc_stride_row;

    const uint2* wg2 = reinterpret_cast<const uint2*>(w_gate + e_w_off);
    const uint8_t* wg_sc = w_gate_sc + e_sc_off;
    const uint2* wu2 = reinterpret_cast<const uint2*>(w_up + e_w_off);
    const uint8_t* wu_sc = w_up_sc + e_sc_off;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_row);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    int num_groups = D / 16;
    for (int g = lane; g < num_groups; g += 32) {
        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
        uint2 bg2 = USE_LDG ? __ldg(&wg2[g]) : __ldcs(&wg2[g]);
        uint2 bu2 = USE_LDG ? __ldg(&wu2[g]) : __ldcs(&wu2[g]);
        uint4 xv0 = __ldg(&x4[g * 2]);
        uint4 xv1 = __ldg(&x4[g * 2 + 1]);
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        __half2 xh0[4], xh1[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            xh0[b] = q4_bf16x2_to_half2(xb0[b]);
            xh1[b] = q4_bf16x2_to_half2(xb1[b]);
        }

        __half2 sg2 = __hmul2(q4_e2m1x2_to_half2(bg2.x & 0xFFu), xh0[0]);
        __half2 su2 = __hmul2(q4_e2m1x2_to_half2(bu2.x & 0xFFu), xh0[0]);
        #pragma unroll
        for (int b = 1; b < 4; ++b) {
            sg2 = __hfma2(q4_e2m1x2_to_half2((bg2.x >> (b * 8)) & 0xFFu), xh0[b], sg2);
            su2 = __hfma2(q4_e2m1x2_to_half2((bu2.x >> (b * 8)) & 0xFFu), xh0[b], su2);
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            sg2 = __hfma2(q4_e2m1x2_to_half2((bg2.y >> (b * 8)) & 0xFFu), xh1[b], sg2);
            su2 = __hfma2(q4_e2m1x2_to_half2((bu2.y >> (b * 8)) & 0xFFu), xh1[b], su2);
        }
        float2 fg = __half22float2(sg2);
        float2 fu = __half22float2(su2);
        acc_g = fmaf(fg.x + fg.y, sg, acc_g);
        acc_u = fmaf(fu.x + fu.y, su, acc_u);
    }
    acc_g = q4_warp_sum(acc_g) * w_gate_gs[e];
    acc_u = q4_warp_sum(acc_u) * w_up_gs[e];
    if (lane == 0) {
        act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(acc_g) * acc_u);
    }
}

// Pass 2: down_proj weighted sum across K experts -> out[t, D]
// Grid: (T, D / 4), Block: 128 threads (4 warps, 1 warp per output dim d)
template <bool USE_LDG>
__global__ void qwen4_moe_nvfp4_down_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ out,
    int D, int inter, int K, int e_start, int e_count) {
    int t = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + wid;
    if (d >= D) return;

    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;
    int num_groups = inter / 16; // 32 groups -> 1 group per lane

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int e = topk_ids[tk] - e_start;
        if (e < 0 || e >= e_count) continue;
        float rw = topk_weights[tk];
        const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)tk * inter);
        size_t e_w_off = ((size_t)e * D + d) * w_stride_row;
        size_t e_sc_off = ((size_t)e * D + d) * sc_stride_row;
        const uint2* wd2 = reinterpret_cast<const uint2*>(w_down + e_w_off);
        const uint8_t* wd_sc = w_down_sc + e_sc_off;

        float acc = 0.0f;
        for (int g = lane; g < num_groups; g += 32) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = USE_LDG ? __ldg(&wd2[g]) : __ldcs(&wd2[g]);
            uint4 av0 = __ldg(&a4[g * 2]);
            uint4 av1 = __ldg(&a4[g * 2 + 1]);
            const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
            const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
            __half2 sd2 = __hmul2(q4_e2m1x2_to_half2(bd2.x & 0xFFu), q4_bf16x2_to_half2(ab0[0]));
            #pragma unroll
            for (int b = 1; b < 4; ++b) {
                sd2 = __hfma2(q4_e2m1x2_to_half2((bd2.x >> (b * 8)) & 0xFFu), q4_bf16x2_to_half2(ab0[b]), sd2);
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                sd2 = __hfma2(q4_e2m1x2_to_half2((bd2.y >> (b * 8)) & 0xFFu), q4_bf16x2_to_half2(ab1[b]), sd2);
            }
            float2 fd = __half22float2(sd2);
            acc = fmaf(fd.x + fd.y, sd, acc);
        }
        acc = q4_warp_sum(acc) * w_down_gs[e];
        total += acc * rw;
    }
    if (lane == 0) {
        out[(size_t)t * D + d] = __float2bfloat16(total);
    }
}

// Fast small-T (T <= 15) MoE NVFP4 gate_up (D==2048): 8 warps/block + smem __half2 s_x + unrolled 4x MLP loads
template <bool USE_LDG>
__global__ void qwen4_moe_nvfp4_gate_up_smallt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_buf,
    int inter, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk >> 3;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;    // 0..7
    int lane = tid & 31;
    int row = blockIdx.y * 8 + wid;

    __shared__ __half2 s_x[1024]; // 2048 half = 4 KB
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)t * 2048);
    {
        uint4 xv = __ldg(&x4[tid]);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        s_x[tid * 4 + 0] = q4_bf16x2_to_half2(xb[0]);
        s_x[tid * 4 + 1] = q4_bf16x2_to_half2(xb[1]);
        s_x[tid * 4 + 2] = q4_bf16x2_to_half2(xb[2]);
        s_x[tid * 4 + 3] = q4_bf16x2_to_half2(xb[3]);
    }
    __syncthreads();
    if (row >= inter) return;

    size_t e_w_off = ((size_t)e * inter + row) * 1024;
    size_t e_sc_off = ((size_t)e * inter + row) * 128;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w_gate + e_w_off);
    const uint8_t* wg_sc = w_gate_sc + e_sc_off;
    const uint2* wu2 = reinterpret_cast<const uint2*>(w_up + e_w_off);
    const uint8_t* wu_sc = w_up_sc + e_sc_off;

    // Issue all 4 groups' weight loads concurrently for 4x GDDR7 MLP
    uint2 bg[4], bu[4];
    uint8_t sgb[4], sub[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int g = lane + it * 32;
        bg[it] = USE_LDG ? __ldg(&wg2[g]) : __ldcs(&wg2[g]);
        bu[it] = USE_LDG ? __ldg(&wu2[g]) : __ldcs(&wu2[g]);
        sgb[it] = USE_LDG ? __ldg(&wg_sc[g]) : __ldcs(&wg_sc[g]);
        sub[it] = USE_LDG ? __ldg(&wu_sc[g]) : __ldcs(&wu_sc[g]);
    }

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int g = lane + it * 32;
        const __half2* xh = &s_x[g * 8];
        float sg = q4_fp8_e4m3_to_f32(sgb[it]);
        float su = q4_fp8_e4m3_to_f32(sub[it]);
        __half2 sg2 = __hmul2(q4_e2m1x2_to_half2(bg[it].x & 0xFFu), xh[0]);
        __half2 su2 = __hmul2(q4_e2m1x2_to_half2(bu[it].x & 0xFFu), xh[0]);
        #pragma unroll
        for (int b = 1; b < 4; ++b) {
            sg2 = __hfma2(q4_e2m1x2_to_half2((bg[it].x >> (b * 8)) & 0xFFu), xh[b], sg2);
            su2 = __hfma2(q4_e2m1x2_to_half2((bu[it].x >> (b * 8)) & 0xFFu), xh[b], su2);
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            sg2 = __hfma2(q4_e2m1x2_to_half2((bg[it].y >> (b * 8)) & 0xFFu), xh[4 + b], sg2);
            su2 = __hfma2(q4_e2m1x2_to_half2((bu[it].y >> (b * 8)) & 0xFFu), xh[4 + b], su2);
        }
        float2 fg = __half22float2(sg2);
        float2 fu = __half22float2(su2);
        acc_g = fmaf(fg.x + fg.y, sg, acc_g);
        acc_u = fmaf(fu.x + fu.y, su, acc_u);
    }
    acc_g = q4_warp_sum(acc_g) * w_gate_gs[e];
    acc_u = q4_warp_sum(acc_u) * w_up_gs[e];
    if (lane == 0) {
        act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(acc_g) * acc_u);
    }
}

// Fast small-T (T <= 15) MoE NVFP4 down (inter==512, K==8): 8 warps/block + smem s_act,
// prefetches all 8 experts' w_down concurrently (8x MLP), and does 1 single warp-sum instead of 8!
template <bool USE_LDG>
__global__ void qwen4_moe_nvfp4_down_smallt_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ out,
    int D, int e_start, int e_count) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;    // 0..7
    int lane = tid & 31;
    int d = blockIdx.y * 8 + wid;

    __shared__ __half2 s_act[8][256]; // 8 * 512 half = 8 KB
    __shared__ int32_t s_e[8];
    __shared__ float s_scale[8];
    if (tid < 8) {
        int tk = t * 8 + tid;
        int e = topk_ids[tk] - e_start;
        s_e[tid] = (e >= 0 && e < e_count) ? e : -1;
        s_scale[tid] = (e >= 0 && e < e_count) ? (w_down_gs[e] * topk_weights[tk]) : 0.0f;
    }
    const uint4* act4 = reinterpret_cast<const uint4*>(act_buf + (size_t)t * 8 * 512);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * 256; // 0..511 (each uint4 = 8 BF16 = 4 __half2; 64 uint4 per expert)
        int k = idx >> 6;
        int c = (idx & 63) << 2;
        uint4 av = __ldg(&act4[idx]);
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
        s_act[k][c + 0] = q4_bf16x2_to_half2(ab[0]);
        s_act[k][c + 1] = q4_bf16x2_to_half2(ab[1]);
        s_act[k][c + 2] = q4_bf16x2_to_half2(ab[2]);
        s_act[k][c + 3] = q4_bf16x2_to_half2(ab[3]);
    }
    __syncthreads();
    if (d >= D) return;

    // Issue all 8 experts' weight loads concurrently (8x GDDR7 MLP)
    uint2 bd[8];
    uint8_t sdb[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int e = s_e[k];
        if (e >= 0) {
            size_t e_w_off = ((size_t)e * D + d) * 256;
            size_t e_sc_off = ((size_t)e * D + d) * 32;
            const uint2* wd2 = reinterpret_cast<const uint2*>(w_down + e_w_off);
            bd[k] = USE_LDG ? __ldg(&wd2[lane]) : __ldcs(&wd2[lane]);
            sdb[k] = USE_LDG ? __ldg(&w_down_sc[e_sc_off + lane]) : __ldcs(&w_down_sc[e_sc_off + lane]);
        }
    }

    float lane_total = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (s_e[k] >= 0) {
            const __half2* ah = &s_act[k][lane * 8];
            float sd = q4_fp8_e4m3_to_f32(sdb[k]) * s_scale[k];
            __half2 sd2 = __hmul2(q4_e2m1x2_to_half2(bd[k].x & 0xFFu), ah[0]);
            #pragma unroll
            for (int b = 1; b < 4; ++b) {
                sd2 = __hfma2(q4_e2m1x2_to_half2((bd[k].x >> (b * 8)) & 0xFFu), ah[b], sd2);
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                sd2 = __hfma2(q4_e2m1x2_to_half2((bd[k].y >> (b * 8)) & 0xFFu), ah[4 + b], sd2);
            }
            float2 fd = __half22float2(sd2);
            lane_total = fmaf(fd.x + fd.y, sd, lane_total);
        }
    }
    float total = q4_warp_sum(lane_total);
    if (lane == 0) {
        out[(size_t)t * D + d] = __float2bfloat16(total);
    }
}

void launch_qwen4_moe_nvfp4(
    const __nv_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __nv_bfloat16* act_buf, __nv_bfloat16* out,
    int T, int D, int inter, int K, cudaStream_t stream,
    int e_start, int e_count) {
    dim3 g1(T * K, (inter + 3) / 4);
    dim3 g2(T, (D + 3) / 4);
    if (T >= 1 && T <= 15 && D == 2048 && inter == 512 && K == 8) {
        dim3 g1s(T * K, (inter + 7) / 8);
        dim3 g2s(T, (D + 7) / 8);
        if (T >= 4) {
            qwen4_moe_nvfp4_gate_up_smallt_kernel<true><<<g1s, 256, 0, stream>>>(
                x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs, act_buf, inter, e_start, e_count);
            qwen4_moe_nvfp4_down_smallt_kernel<true><<<g2s, 256, 0, stream>>>(
                act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs, out, D, e_start, e_count);
        } else {
            qwen4_moe_nvfp4_gate_up_smallt_kernel<false><<<g1s, 256, 0, stream>>>(
                x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs, act_buf, inter, e_start, e_count);
            qwen4_moe_nvfp4_down_smallt_kernel<false><<<g2s, 256, 0, stream>>>(
                act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs, out, D, e_start, e_count);
        }
        return;
    }
    if (T >= 4) {
        qwen4_moe_nvfp4_gate_up_kernel<true><<<g1, 128, 0, stream>>>(
            x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs, act_buf, D, inter, K, e_start, e_count);
        qwen4_moe_nvfp4_down_kernel<true><<<g2, 128, 0, stream>>>(
            act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs, out, D, inter, K, e_start, e_count);
    } else {
        qwen4_moe_nvfp4_gate_up_kernel<false><<<g1, 128, 0, stream>>>(
            x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs, act_buf, D, inter, K, e_start, e_count);
        qwen4_moe_nvfp4_down_kernel<false><<<g2, 128, 0, stream>>>(
            act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs, out, D, inter, K, e_start, e_count);
    }
}

// ---------------------------------------------------------------------------
// 7-Q3. Slot-Indexed Q3 MoE (Q3_G32_SYM_FP8 + Zero Stack Spills on sm_89)
// ---------------------------------------------------------------------------

// SPEC-14B0: Register symmetric 4-magnitude Q3 Lloyd-Max LUT (100% bit-identical to kQ4Q3LmLut[0..7],
// eliminating __constant__ bank serialization across lanes).
__device__ __forceinline__ float q4_q3_lut_reg(uint32_t c) {
    uint32_t m = (c & 4u) ? (c & 3u) : (3u - (c & 3u));
    float mag = (m == 0u) ? 0.245094f
              : (m == 1u) ? 0.756005f
              : (m == 2u) ? 1.343909f
                          : 2.151946f;
    return (c & 4u) ? mag : -mag;
}

// Dot product of 16 x 3-bit codes (packed little-endian in 48 bits: lo=bits 0..31, hi=bits 32..47)
// against 16 BF16s (passed in two uint4 vectors x0, x1) in FP32 with direct FMA.
__device__ __forceinline__ float q4_q3_dot16(uint32_t lo, uint32_t hi, uint4 x0, uint4 x1) {
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    float2 v01 = __bfloat1622float2(p0[0]);
    float dot_val = fmaf(q4_q3_lut_reg(lo & 7u), v01.x, 0.0f);
    dot_val = fmaf(q4_q3_lut_reg((lo >> 3) & 7u), v01.y, dot_val);

    float2 v23 = __bfloat1622float2(p0[1]);
    dot_val = fmaf(q4_q3_lut_reg((lo >> 6) & 7u), v23.x, dot_val);
    dot_val = fmaf(q4_q3_lut_reg((lo >> 9) & 7u), v23.y, dot_val);

    float2 v45 = __bfloat1622float2(p0[2]);
    dot_val = fmaf(q4_q3_lut_reg((lo >> 12) & 7u), v45.x, dot_val);
    dot_val = fmaf(q4_q3_lut_reg((lo >> 15) & 7u), v45.y, dot_val);

    float2 v67 = __bfloat1622float2(p0[3]);
    dot_val = fmaf(q4_q3_lut_reg((lo >> 18) & 7u), v67.x, dot_val);
    dot_val = fmaf(q4_q3_lut_reg((lo >> 21) & 7u), v67.y, dot_val);

    float2 v89 = __bfloat1622float2(p1[0]);
    dot_val = fmaf(q4_q3_lut_reg((lo >> 24) & 7u), v89.x, dot_val);
    dot_val = fmaf(q4_q3_lut_reg((lo >> 27) & 7u), v89.y, dot_val);

    uint32_t c10 = ((lo >> 30) & 3u) | ((hi & 1u) << 2);
    float2 v1011 = __bfloat1622float2(p1[1]);
    dot_val = fmaf(q4_q3_lut_reg(c10), v1011.x, dot_val);
    dot_val = fmaf(q4_q3_lut_reg((hi >> 1) & 7u), v1011.y, dot_val);

    float2 v1213 = __bfloat1622float2(p1[2]);
    dot_val = fmaf(q4_q3_lut_reg((hi >> 4) & 7u), v1213.x, dot_val);
    dot_val = fmaf(q4_q3_lut_reg((hi >> 7) & 7u), v1213.y, dot_val);

    float2 v1415 = __bfloat1622float2(p1[3]);
    dot_val = fmaf(q4_q3_lut_reg((hi >> 10) & 7u), v1415.x, dot_val);
    dot_val = fmaf(q4_q3_lut_reg((hi >> 13) & 7u), v1415.y, dot_val);

    return dot_val;
}

// Pass 1: Gate + Up + SiLU slot-indexed kernel
// Grid: (num_work, (inter + 3) / 4), Block: 128 (4 warps, 1 warp per row = blockIdx.y * 4 + wid)
__global__ void qwen4_moe_q3_gate_up_slot_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ d_work_tk,
    const int32_t* __restrict__ d_work_slot,
    int num_work,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* __restrict__ act_buf,
    int D, int inter, int K) {
    int w = blockIdx.x;
    if (w >= num_work) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + wid;
    if (row >= inter) return;

    int tk = d_work_tk[w];
    int slot = d_work_slot[w];
    if (slot < 0) return;
    const uint8_t* base = d_slot_ptrs[slot];
    if (!base) return;

    int t = tk / K;

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(D / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(D / 32);
    int num_groups = D / 32;

    const uint8_t* wg_ptr = base + layout.gate_q3_off + (size_t)row * w_stride_row;
    const uint32_t* wg3 = reinterpret_cast<const uint32_t*>(wg_ptr);
    const uint8_t* wg_sc = base + layout.gate_sc_off + (size_t)row * sc_stride_row;
    float gate_gs = *reinterpret_cast<const float*>(base + layout.gate_gs_off);

    const uint8_t* wu_ptr = base + layout.up_q3_off + (size_t)row * w_stride_row;
    const uint32_t* wu3 = reinterpret_cast<const uint32_t*>(wu_ptr);
    const uint8_t* wu_sc = base + layout.up_sc_off + (size_t)row * sc_stride_row;
    float up_gs = *reinterpret_cast<const float*>(base + layout.up_gs_off);

    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)t * D);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int g = lane; g < num_groups; g += 32) {
        uint32_t gw0 = wg3[g * 3 + 0];
        uint32_t gw1 = wg3[g * 3 + 1];
        uint32_t gw2 = wg3[g * 3 + 2];

        uint32_t uw0 = wu3[g * 3 + 0];
        uint32_t uw1 = wu3[g * 3 + 1];
        uint32_t uw2 = wu3[g * 3 + 2];

        uint4 x0 = __ldg(&x4[g * 4 + 0]);
        uint4 x1 = __ldg(&x4[g * 4 + 1]);
        float lg = q4_q3_dot16(gw0, gw1 & 0xFFFFu, x0, x1);
        float lu = q4_q3_dot16(uw0, uw1 & 0xFFFFu, x0, x1);

        uint4 x2 = __ldg(&x4[g * 4 + 2]);
        uint4 x3 = __ldg(&x4[g * 4 + 3]);
        lg += q4_q3_dot16((gw1 >> 16) | (gw2 << 16), gw2 >> 16, x2, x3);
        lu += q4_q3_dot16((uw1 >> 16) | (uw2 << 16), uw2 >> 16, x2, x3);

        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);

        acc_g = fmaf(lg, sg, acc_g);
        acc_u = fmaf(lu, su, acc_u);
    }

    acc_g = q4_warp_sum(acc_g) * gate_gs;
    acc_u = q4_warp_sum(acc_u) * up_gs;

    if (lane == 0) {
        act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(acc_g) * acc_u);
    }
}

void launch_qwen4_moe_q3_gate_up_slot(
    const __nv_bfloat16* x,
    const int32_t* d_work_tk,
    const int32_t* d_work_slot,
    int num_work,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* act_buf,
    int D, int inter, int K,
    cudaStream_t stream) {
    if (num_work <= 0) return;
    dim3 grid(num_work, (inter + 3) / 4);
    qwen4_moe_q3_gate_up_slot_kernel<<<grid, 128, 0, stream>>>(
        x, d_work_tk, d_work_slot, num_work, d_slot_ptrs, layout, act_buf, D, inter, K);
}

// Pass 2A: Decode T==1 fast path down_proj
// Grid: (D + 3) / 4, Block: 128 (4 warps, 1 warp per d = blockIdx.x * 4 + wid)
__global__ void qwen4_moe_q3_down_slot_t1_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ d_slot_for_k,
    const float* __restrict__ topk_weights,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* __restrict__ out,
    int D, int inter, int K) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(inter / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(inter / 32);
    int num_groups = inter / 32;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int slot = d_slot_for_k[k];
        if (slot < 0) {
            total = fmaf(0.0f, topk_weights[k], total);
            continue;
        }
        const uint8_t* base = d_slot_ptrs[slot];
        if (!base) {
            total = fmaf(0.0f, topk_weights[k], total);
            continue;
        }

        const uint8_t* wd_ptr = base + layout.down_q3_off + (size_t)d * w_stride_row;
        const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(wd_ptr);
        const uint8_t* wd_sc = base + layout.down_sc_off + (size_t)d * sc_stride_row;
        float down_gs = *reinterpret_cast<const float*>(base + layout.down_gs_off);

        const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)k * inter);

        float acc = 0.0f;
        for (int g = lane; g < num_groups; g += 32) {
            uint32_t dw0 = wd3[g * 3 + 0];
            uint32_t dw1 = wd3[g * 3 + 1];
            uint32_t dw2 = wd3[g * 3 + 2];

            uint4 a0 = __ldg(&a4[g * 4 + 0]);
            uint4 a1 = __ldg(&a4[g * 4 + 1]);
            float ld = q4_q3_dot16(dw0, dw1 & 0xFFFFu, a0, a1);

            uint4 a2 = __ldg(&a4[g * 4 + 2]);
            uint4 a3 = __ldg(&a4[g * 4 + 3]);
            ld += q4_q3_dot16((dw1 >> 16) | (dw2 << 16), dw2 >> 16, a2, a3);

            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            acc = fmaf(ld, sd, acc);
        }
        acc = q4_warp_sum(acc) * down_gs;
        total = fmaf(acc, topk_weights[k], total);
    }
    if (lane == 0) {
        out[d] = __float2bfloat16(total);
    }
}

// SPEC-14B0: Half-warp 16-lane fast path for inter <= 512 (num_groups <= 16), 8 rows/block, bit-exact
__global__ void qwen4_moe_q3_down_slot_t1_hw16_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ d_slot_for_k,
    const float* __restrict__ topk_weights,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* __restrict__ out,
    int D, int inter, int K) {
    int hwid = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int d = blockIdx.x * 8 + hwid;
    if (d >= D) return;

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(inter / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(inter / 32);
    int num_groups = inter / 32;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int slot = d_slot_for_k[k];
        if (slot < 0) {
            total = fmaf(0.0f, topk_weights[k], total);
            continue;
        }
        const uint8_t* base = d_slot_ptrs[slot];
        if (!base) {
            total = fmaf(0.0f, topk_weights[k], total);
            continue;
        }
        float down_gs = *reinterpret_cast<const float*>(base + layout.down_gs_off);
        float acc = 0.0f;
        if (hlane < num_groups) {
            const uint8_t* wd_ptr = base + layout.down_q3_off + (size_t)d * w_stride_row;
            const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(wd_ptr);
            const uint8_t* wd_sc = base + layout.down_sc_off + (size_t)d * sc_stride_row;
            const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)k * inter);

            uint32_t dw0 = wd3[hlane * 3 + 0];
            uint32_t dw1 = wd3[hlane * 3 + 1];
            uint32_t dw2 = wd3[hlane * 3 + 2];

            uint4 a0 = __ldg(&a4[hlane * 4 + 0]);
            uint4 a1 = __ldg(&a4[hlane * 4 + 1]);
            float ld = q4_q3_dot16(dw0, dw1 & 0xFFFFu, a0, a1);

            uint4 a2 = __ldg(&a4[hlane * 4 + 2]);
            uint4 a3 = __ldg(&a4[hlane * 4 + 3]);
            ld += q4_q3_dot16((dw1 >> 16) | (dw2 << 16), dw2 >> 16, a2, a3);

            float sd = q4_fp8_e4m3_to_f32(wd_sc[hlane]);
            acc = fmaf(ld, sd, acc);
        }
        acc = q4_halfwarp_sum(acc) * down_gs;
        total = fmaf(acc, topk_weights[k], total);
    }
    if (hlane == 0) {
        out[d] = __float2bfloat16(total);
    }
}

void launch_qwen4_moe_q3_down_slot_t1(
    const __nv_bfloat16* act_buf,
    const int32_t* d_slot_for_k,
    const float* topk_weights,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* out,
    int D, int inter, int K,
    cudaStream_t stream) {
    if (inter / 32 <= 16) {
        int grid = (D + 7) / 8;
        qwen4_moe_q3_down_slot_t1_hw16_kernel<<<grid, 128, 0, stream>>>(
            act_buf, d_slot_for_k, topk_weights, d_slot_ptrs, layout, out, D, inter, K);
    } else {
        int grid = (D + 3) / 4;
        qwen4_moe_q3_down_slot_t1_kernel<<<grid, 128, 0, stream>>>(
            act_buf, d_slot_for_k, topk_weights, d_slot_ptrs, layout, out, D, inter, K);
    }
}

// SPEC-14C: Register-safe selector for K=8 slot IDs passed by value (0 B local stack)
__device__ __forceinline__ int32_t q4_select_slot8(const Qwen4SlotIdsK8& slots, int k) {
    switch (k) {
        case 0: return slots.s[0];
        case 1: return slots.s[1];
        case 2: return slots.s[2];
        case 3: return slots.s[3];
        case 4: return slots.s[4];
        case 5: return slots.s[5];
        case 6: return slots.s[6];
        case 7: return slots.s[7];
        default: return -1;
    }
}

__global__ void qwen4_moe_q3_gate_up_slot_t1_val_kernel(
    const __nv_bfloat16* __restrict__ x,
    Qwen4SlotIdsK8 slots,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* __restrict__ act_buf,
    int D, int inter) {
    int k = blockIdx.x;
    if (k >= 8) return;
    int slot = q4_select_slot8(slots, k);
    if (slot < 0) return;
    const uint8_t* base = d_slot_ptrs[slot];
    if (!base) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.y * 4 + wid) * 2;
    if (row0 >= inter) return;
    const bool has_r1 = (row0 + 1 < inter);

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(D / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(D / 32);
    int num_groups = D / 32;

    const uint32_t* wg3_0 = reinterpret_cast<const uint32_t*>(base + layout.gate_q3_off + (size_t)row0 * w_stride_row);
    const uint8_t* wg_sc0 = base + layout.gate_sc_off + (size_t)row0 * sc_stride_row;
    const uint32_t* wu3_0 = reinterpret_cast<const uint32_t*>(base + layout.up_q3_off + (size_t)row0 * w_stride_row);
    const uint8_t* wu_sc0 = base + layout.up_sc_off + (size_t)row0 * sc_stride_row;

    const uint32_t* wg3_1 = has_r1 ? reinterpret_cast<const uint32_t*>(base + layout.gate_q3_off + (size_t)(row0 + 1) * w_stride_row) : wg3_0;
    const uint8_t* wg_sc1 = has_r1 ? (base + layout.gate_sc_off + (size_t)(row0 + 1) * sc_stride_row) : wg_sc0;
    const uint32_t* wu3_1 = has_r1 ? reinterpret_cast<const uint32_t*>(base + layout.up_q3_off + (size_t)(row0 + 1) * w_stride_row) : wu3_0;
    const uint8_t* wu_sc1 = has_r1 ? (base + layout.up_sc_off + (size_t)(row0 + 1) * sc_stride_row) : wu_sc0;

    float gate_gs = *reinterpret_cast<const float*>(base + layout.gate_gs_off);
    float up_gs   = *reinterpret_cast<const float*>(base + layout.up_gs_off);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;

    for (int g = lane; g < num_groups; g += 32) {
        uint4 x0 = __ldg(&x4[g * 4 + 0]);
        uint4 x1 = __ldg(&x4[g * 4 + 1]);
        uint4 x2 = __ldg(&x4[g * 4 + 2]);
        uint4 x3 = __ldg(&x4[g * 4 + 3]);

        uint32_t gw0 = __ldcs(&wg3_0[g * 3 + 0]);
        uint32_t gw1 = __ldcs(&wg3_0[g * 3 + 1]);
        uint32_t gw2 = __ldcs(&wg3_0[g * 3 + 2]);
        float lg0 = q4_q3_dot16(gw0, gw1 & 0xFFFFu, x0, x1) + q4_q3_dot16((gw1 >> 16) | (gw2 << 16), gw2 >> 16, x2, x3);
        acc_g0 = fmaf(lg0, q4_fp8_e4m3_to_f32(__ldcs(&wg_sc0[g])), acc_g0);

        uint32_t uw0 = __ldcs(&wu3_0[g * 3 + 0]);
        uint32_t uw1 = __ldcs(&wu3_0[g * 3 + 1]);
        uint32_t uw2 = __ldcs(&wu3_0[g * 3 + 2]);
        float lu0 = q4_q3_dot16(uw0, uw1 & 0xFFFFu, x0, x1) + q4_q3_dot16((uw1 >> 16) | (uw2 << 16), uw2 >> 16, x2, x3);
        acc_u0 = fmaf(lu0, q4_fp8_e4m3_to_f32(__ldcs(&wu_sc0[g])), acc_u0);

        if (has_r1) {
            uint32_t gw0b = __ldcs(&wg3_1[g * 3 + 0]);
            uint32_t gw1b = __ldcs(&wg3_1[g * 3 + 1]);
            uint32_t gw2b = __ldcs(&wg3_1[g * 3 + 2]);
            float lg1 = q4_q3_dot16(gw0b, gw1b & 0xFFFFu, x0, x1) + q4_q3_dot16((gw1b >> 16) | (gw2b << 16), gw2b >> 16, x2, x3);
            acc_g1 = fmaf(lg1, q4_fp8_e4m3_to_f32(__ldcs(&wg_sc1[g])), acc_g1);

            uint32_t uw0b = __ldcs(&wu3_1[g * 3 + 0]);
            uint32_t uw1b = __ldcs(&wu3_1[g * 3 + 1]);
            uint32_t uw2b = __ldcs(&wu3_1[g * 3 + 2]);
            float lu1 = q4_q3_dot16(uw0b, uw1b & 0xFFFFu, x0, x1) + q4_q3_dot16((uw1b >> 16) | (uw2b << 16), uw2b >> 16, x2, x3);
            acc_u1 = fmaf(lu1, q4_fp8_e4m3_to_f32(__ldcs(&wu_sc1[g])), acc_u1);
        }
    }

    acc_g0 = q4_warp_sum(acc_g0) * gate_gs;
    acc_u0 = q4_warp_sum(acc_u0) * up_gs;
    if (lane == 0) {
        act_buf[(size_t)k * inter + row0] = __float2bfloat16(q4_silu(acc_g0) * acc_u0);
    }
    if (has_r1) {
        acc_g1 = q4_warp_sum(acc_g1) * gate_gs;
        acc_u1 = q4_warp_sum(acc_u1) * up_gs;
        if (lane == 0) {
            act_buf[(size_t)k * inter + (row0 + 1)] = __float2bfloat16(q4_silu(acc_g1) * acc_u1);
        }
    }
}

__global__ void qwen4_moe_q3_down_slot_t1_hw16_val_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    Qwen4SlotIdsK8 slots,
    const float* __restrict__ topk_weights,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* __restrict__ out,
    int D, int inter,
    float* __restrict__ out_f32) {
    int hwid = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int d0 = (blockIdx.x * 8 + hwid) * 2;
    if (d0 >= D) return;
    const bool has_d1 = (d0 + 1 < D);

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(inter / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(inter / 32);
    int num_groups = inter / 32;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int slot = q4_select_slot8(slots, k);
        if (slot < 0) continue;
        const uint8_t* base = d_slot_ptrs[slot];
        if (!base) continue;
        float down_gs = *reinterpret_cast<const float*>(base + layout.down_gs_off);
        float w_k = topk_weights[k];
        float acc0 = 0.0f, acc1 = 0.0f;
        if (hlane < num_groups) {
            const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)k * inter);
            uint4 a0 = __ldg(&a4[hlane * 4 + 0]);
            uint4 a1 = __ldg(&a4[hlane * 4 + 1]);
            uint4 a2 = __ldg(&a4[hlane * 4 + 2]);
            uint4 a3 = __ldg(&a4[hlane * 4 + 3]);

            const uint32_t* wd3_0 = reinterpret_cast<const uint32_t*>(base + layout.down_q3_off + (size_t)d0 * w_stride_row);
            const uint8_t* wd_sc0 = base + layout.down_sc_off + (size_t)d0 * sc_stride_row;
            uint32_t dw0 = __ldcs(&wd3_0[hlane * 3 + 0]);
            uint32_t dw1 = __ldcs(&wd3_0[hlane * 3 + 1]);
            uint32_t dw2 = __ldcs(&wd3_0[hlane * 3 + 2]);
            float ld0 = q4_q3_dot16(dw0, dw1 & 0xFFFFu, a0, a1) + q4_q3_dot16((dw1 >> 16) | (dw2 << 16), dw2 >> 16, a2, a3);
            acc0 = ld0 * q4_fp8_e4m3_to_f32(__ldcs(&wd_sc0[hlane]));

            if (has_d1) {
                const uint32_t* wd3_1 = reinterpret_cast<const uint32_t*>(base + layout.down_q3_off + (size_t)(d0 + 1) * w_stride_row);
                const uint8_t* wd_sc1 = base + layout.down_sc_off + (size_t)(d0 + 1) * sc_stride_row;
                uint32_t dw0b = __ldcs(&wd3_1[hlane * 3 + 0]);
                uint32_t dw1b = __ldcs(&wd3_1[hlane * 3 + 1]);
                uint32_t dw2b = __ldcs(&wd3_1[hlane * 3 + 2]);
                float ld1 = q4_q3_dot16(dw0b, dw1b & 0xFFFFu, a0, a1) + q4_q3_dot16((dw1b >> 16) | (dw2b << 16), dw2b >> 16, a2, a3);
                acc1 = ld1 * q4_fp8_e4m3_to_f32(__ldcs(&wd_sc1[hlane]));
            }
        }
        acc0 = q4_halfwarp_sum(acc0) * down_gs;
        total0 = fmaf(acc0, w_k, total0);
        if (has_d1) {
            acc1 = q4_halfwarp_sum(acc1) * down_gs;
            total1 = fmaf(acc1, w_k, total1);
        }
    }
    if (hlane == 0) {
        if (out_f32) {
            out_f32[d0] = total0;
            if (has_d1) out_f32[d0 + 1] = total1;
        } else {
            out[d0] = __float2bfloat16(total0);
            if (has_d1) out[d0 + 1] = __float2bfloat16(total1);
        }
    }
}

__global__ void qwen4_moe_q3_down_slot_t1_w32_val_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    Qwen4SlotIdsK8 slots,
    const float* __restrict__ topk_weights,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* __restrict__ out,
    int D, int inter,
    float* __restrict__ out_f32) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(inter / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(inter / 32);
    int num_groups = inter / 32;

    float total = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int slot = q4_select_slot8(slots, k);
        if (slot < 0) {
            total = fmaf(0.0f, topk_weights[k], total);
            continue;
        }
        const uint8_t* base = d_slot_ptrs[slot];
        if (!base) {
            total = fmaf(0.0f, topk_weights[k], total);
            continue;
        }

        const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(base + layout.down_q3_off + (size_t)d * w_stride_row);
        const uint8_t* wd_sc = base + layout.down_sc_off + (size_t)d * sc_stride_row;
        float down_gs = *reinterpret_cast<const float*>(base + layout.down_gs_off);
        const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)k * inter);

        float acc = 0.0f;
        for (int g = lane; g < num_groups; g += 32) {
            uint32_t dw0 = wd3[g * 3 + 0];
            uint32_t dw1 = wd3[g * 3 + 1];
            uint32_t dw2 = wd3[g * 3 + 2];

            uint4 a0 = __ldg(&a4[g * 4 + 0]);
            uint4 a1 = __ldg(&a4[g * 4 + 1]);
            float ld = q4_q3_dot16(dw0, dw1 & 0xFFFFu, a0, a1);

            uint4 a2 = __ldg(&a4[g * 4 + 2]);
            uint4 a3 = __ldg(&a4[g * 4 + 3]);
            ld += q4_q3_dot16((dw1 >> 16) | (dw2 << 16), dw2 >> 16, a2, a3);

            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            acc = fmaf(ld, sd, acc);
        }
        acc = q4_warp_sum(acc) * down_gs;
        total = fmaf(acc, topk_weights[k], total);
    }
    if (lane == 0) {
        if (out_f32) {
            out_f32[d] = total;
        } else {
            out[d] = __float2bfloat16(total);
        }
    }
}

void launch_qwen4_moe_q3_gate_up_slot_t1_val(
    const __nv_bfloat16* x,
    Qwen4SlotIdsK8 slots,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* act_buf,
    int D, int inter,
    cudaStream_t stream) {
    dim3 grid(8, (inter + 7) / 8);
    qwen4_moe_q3_gate_up_slot_t1_val_kernel<<<grid, 128, 0, stream>>>(
        x, slots, d_slot_ptrs, layout, act_buf, D, inter);
}

void launch_qwen4_moe_q3_down_slot_t1_val(
    const __nv_bfloat16* act_buf,
    Qwen4SlotIdsK8 slots,
    const float* topk_weights,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* out,
    int D, int inter,
    cudaStream_t stream,
    float* out_f32) {
    if (inter / 32 <= 16) {
        int grid = (D + 15) / 16;
        qwen4_moe_q3_down_slot_t1_hw16_val_kernel<<<grid, 128, 0, stream>>>(
            act_buf, slots, topk_weights, d_slot_ptrs, layout, out, D, inter, out_f32);
    } else {
        int grid = (D + 3) / 4;
        qwen4_moe_q3_down_slot_t1_w32_val_kernel<<<grid, 128, 0, stream>>>(
            act_buf, slots, topk_weights, d_slot_ptrs, layout, out, D, inter, out_f32);
    }
}

__global__ void qwen4_add_f32_to_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const float* __restrict__ add_f32,
    const float* __restrict__ gpu_f32,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float base = gpu_f32 ? gpu_f32[i] : __bfloat162float(dst[i]);
        dst[i] = __float2bfloat16(base + add_f32[i]);
    }
}

void launch_qwen4_add_f32_to_bf16(
    __nv_bfloat16* dst,
    const float* add_f32,
    int n,
    cudaStream_t stream,
    const float* gpu_f32) {
    if (n <= 0) return;
    qwen4_add_f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, add_f32, gpu_f32, n);
}

// ---------------------------------------------------------------------------
// SPEC-15A.2: L2-Hot 4 MiB Single-Address Q3_G32 -> FP16/BF16 Tensor-Core MoE Kernels
// Zero-spill, coalesced uint4 stores, gscale deferred to FP32 SwiGLU / FP32 scatter.
// ---------------------------------------------------------------------------

template <bool TO_FP16>
__device__ __forceinline__ uint4 q4_q3_unpack8_to_u4(uint32_t bits24, float sc) {
    float v0 = q4_q3_lut_reg((bits24 >>  0) & 7u) * sc;
    float v1 = q4_q3_lut_reg((bits24 >>  3) & 7u) * sc;
    float v2 = q4_q3_lut_reg((bits24 >>  6) & 7u) * sc;
    float v3 = q4_q3_lut_reg((bits24 >>  9) & 7u) * sc;
    float v4 = q4_q3_lut_reg((bits24 >> 12) & 7u) * sc;
    float v5 = q4_q3_lut_reg((bits24 >> 15) & 7u) * sc;
    float v6 = q4_q3_lut_reg((bits24 >> 18) & 7u) * sc;
    float v7 = q4_q3_lut_reg((bits24 >> 21) & 7u) * sc;
    uint4 out;
    if constexpr (TO_FP16) {
        __half2* p = reinterpret_cast<__half2*>(&out);
        p[0] = __floats2half2_rn(v0, v1);
        p[1] = __floats2half2_rn(v2, v3);
        p[2] = __floats2half2_rn(v4, v5);
        p[3] = __floats2half2_rn(v6, v7);
    } else {
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&out);
        p[0] = __floats2bfloat162_rn(v0, v1);
        p[1] = __floats2bfloat162_rn(v2, v3);
        p[2] = __floats2bfloat162_rn(v4, v5);
        p[3] = __floats2bfloat162_rn(v6, v7);
    }
    return out;
}

template <bool TO_FP16>
__global__ void qwen4_dequant_q3_gate_up_slot_kernel(
    const uint8_t* const* __restrict__ d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    uint4* __restrict__ out_u4,
    int D, int inter) {
    int num_groups = D >> 5;
    int total_groups = 2 * inter * num_groups;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_groups || slot < 0) return;
    const uint8_t* base = d_slot_ptrs[slot];
    if (!base) return;

    int r = idx / num_groups;
    int g = idx - r * num_groups;
    bool is_up = (r >= inter);
    int local_r = is_up ? (r - inter) : r;

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(D >> 3) * 3u);
    uint32_t sc_stride_row = static_cast<uint32_t>(num_groups);
    const uint32_t* w3 = reinterpret_cast<const uint32_t*>(
        base + (is_up ? layout.up_q3_off : layout.gate_q3_off) + (size_t)local_r * w_stride_row);
    const uint8_t* sc_ptr =
        base + (is_up ? layout.up_sc_off : layout.gate_sc_off) + (size_t)local_r * sc_stride_row;

    uint32_t w0 = __ldg(&w3[g * 3 + 0]);
    uint32_t w1 = __ldg(&w3[g * 3 + 1]);
    uint32_t w2 = __ldg(&w3[g * 3 + 2]);
    float sc = q4_fp8_e4m3_to_f32(__ldg(&sc_ptr[g]));

    uint4* dst = out_u4 + (size_t)idx * 4;
    dst[0] = q4_q3_unpack8_to_u4<TO_FP16>(w0 & 0xFFFFFFu, sc);
    dst[1] = q4_q3_unpack8_to_u4<TO_FP16>(((w0 >> 24) | (w1 << 8)) & 0xFFFFFFu, sc);
    dst[2] = q4_q3_unpack8_to_u4<TO_FP16>(((w1 >> 16) | (w2 << 16)) & 0xFFFFFFu, sc);
    dst[3] = q4_q3_unpack8_to_u4<TO_FP16>((w2 >> 8) & 0xFFFFFFu, sc);
}

template <bool TO_FP16>
__global__ void qwen4_dequant_q3_down_slot_kernel(
    const uint8_t* const* __restrict__ d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    uint4* __restrict__ out_u4,
    int D, int inter) {
    int num_groups = inter >> 5;
    int total_groups = D * num_groups;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_groups || slot < 0) return;
    const uint8_t* base = d_slot_ptrs[slot];
    if (!base) return;

    int d = idx / num_groups;
    int g = idx - d * num_groups;

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(inter >> 3) * 3u);
    uint32_t sc_stride_row = static_cast<uint32_t>(num_groups);
    const uint32_t* w3 = reinterpret_cast<const uint32_t*>(
        base + layout.down_q3_off + (size_t)d * w_stride_row);
    const uint8_t* sc_ptr =
        base + layout.down_sc_off + (size_t)d * sc_stride_row;

    uint32_t w0 = __ldg(&w3[g * 3 + 0]);
    uint32_t w1 = __ldg(&w3[g * 3 + 1]);
    uint32_t w2 = __ldg(&w3[g * 3 + 2]);
    float sc = q4_fp8_e4m3_to_f32(__ldg(&sc_ptr[g]));

    uint4* dst = out_u4 + (size_t)idx * 4;
    dst[0] = q4_q3_unpack8_to_u4<TO_FP16>(w0 & 0xFFFFFFu, sc);
    dst[1] = q4_q3_unpack8_to_u4<TO_FP16>(((w0 >> 24) | (w1 << 8)) & 0xFFFFFFu, sc);
    dst[2] = q4_q3_unpack8_to_u4<TO_FP16>(((w1 >> 16) | (w2 << 16)) & 0xFFFFFFu, sc);
    dst[3] = q4_q3_unpack8_to_u4<TO_FP16>((w2 >> 8) & 0xFFFFFFu, sc);
}

template <bool TO_FP16>
__global__ void qwen4_moe_tc_gather_x_kernel(
    const __nv_bfloat16* __restrict__ d_x,
    const int32_t* __restrict__ d_work_tk,
    int start, int cnt, int M_pad,
    uint4* __restrict__ out_u4,
    int D, int K) {
    int vecs_per_row = D >> 3;
    int total_vecs = M_pad * vecs_per_row;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    int m = idx / vecs_per_row;
    int v = idx - m * vecs_per_row;
    if (m >= cnt) {
        out_u4[idx] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    int tk = __ldg(&d_work_tk[start + m]);
    int t = tk / K;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(d_x + (size_t)t * D);
    uint4 raw = __ldg(&src_u4[v]);
    if constexpr (!TO_FP16) {
        out_u4[idx] = raw;
    } else {
        const __nv_bfloat162* src_bf = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint4 dst_u4;
        __half2* dst_h = reinterpret_cast<__half2*>(&dst_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fv = __bfloat1622float2(src_bf[p]);
            if (!isnan(fv.x)) fv.x = fminf(65504.0f, fmaxf(-65504.0f, fv.x));
            if (!isnan(fv.y)) fv.y = fminf(65504.0f, fmaxf(-65504.0f, fv.y));
            dst_h[p] = __floats2half2_rn(fv.x, fv.y);
        }
        out_u4[idx] = dst_u4;
    }
}

template <bool TO_FP16>
__global__ void qwen4_moe_tc_swiglu_f32_kernel(
    const float* __restrict__ d_gu_f32,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    int cnt, int M_pad, int inter,
    void* __restrict__ d_act_16) {
    int total = M_pad * inter;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total || slot < 0) return;

    int m = idx / inter;
    int r = idx - m * inter;
    float out_v = 0.0f;
    if (m < cnt) {
        const uint8_t* base = d_slot_ptrs[slot];
        if (base) {
            float gate_gs = *reinterpret_cast<const float*>(base + layout.gate_gs_off);
            float up_gs = *reinterpret_cast<const float*>(base + layout.up_gs_off);
            size_t row_off = (size_t)m * (size_t)(2 * inter);
            float g = d_gu_f32[row_off + r] * gate_gs;
            float u = d_gu_f32[row_off + inter + r] * up_gs;
            out_v = q4_silu(g) * u;
        }
    }
    if constexpr (TO_FP16) {
        if (!isnan(out_v)) out_v = fminf(65504.0f, fmaxf(-65504.0f, out_v));
        reinterpret_cast<__half*>(d_act_16)[idx] = __float2half_rn(out_v);
    } else {
        reinterpret_cast<__nv_bfloat16*>(d_act_16)[idx] = __float2bfloat16(out_v);
    }
}

__global__ void qwen4_moe_tc_scatter_down_f32_kernel(
    const float* __restrict__ d_down_f32,
    const int32_t* __restrict__ d_work_tk,
    int start, int cnt,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    float* __restrict__ d_down_tk_f32,
    int D) {
    int vecs_per_row = D >> 2;
    int total_vecs = cnt * vecs_per_row;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vecs || slot < 0) return;
    const uint8_t* base = d_slot_ptrs[slot];
    if (!base) return;

    float down_gs = *reinterpret_cast<const float*>(base + layout.down_gs_off);
    int m = idx / vecs_per_row;
    int v = idx - m * vecs_per_row;
    int tk = __ldg(&d_work_tk[start + m]);

    float4 src = reinterpret_cast<const float4*>(d_down_f32)[idx];
    float4 dst = make_float4(src.x * down_gs, src.y * down_gs, src.z * down_gs, src.w * down_gs);
    reinterpret_cast<float4*>(d_down_tk_f32 + (size_t)tk * D)[v] = dst;
}

void launch_qwen4_dequant_q3_gate_up_slot(
    const uint8_t* const* d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    void* d_out_16,
    int D, int inter, bool to_fp16,
    cudaStream_t stream) {
    int total_groups = 2 * inter * (D >> 5);
    if (total_groups <= 0) return;
    int grid = (total_groups + 255) / 256;
    if (to_fp16) {
        qwen4_dequant_q3_gate_up_slot_kernel<true><<<grid, 256, 0, stream>>>(
            d_slot_ptrs, slot, layout, reinterpret_cast<uint4*>(d_out_16), D, inter);
    } else {
        qwen4_dequant_q3_gate_up_slot_kernel<false><<<grid, 256, 0, stream>>>(
            d_slot_ptrs, slot, layout, reinterpret_cast<uint4*>(d_out_16), D, inter);
    }
}

void launch_qwen4_dequant_q3_down_slot(
    const uint8_t* const* d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    void* d_out_16,
    int D, int inter, bool to_fp16,
    cudaStream_t stream) {
    int total_groups = D * (inter >> 5);
    if (total_groups <= 0) return;
    int grid = (total_groups + 255) / 256;
    if (to_fp16) {
        qwen4_dequant_q3_down_slot_kernel<true><<<grid, 256, 0, stream>>>(
            d_slot_ptrs, slot, layout, reinterpret_cast<uint4*>(d_out_16), D, inter);
    } else {
        qwen4_dequant_q3_down_slot_kernel<false><<<grid, 256, 0, stream>>>(
            d_slot_ptrs, slot, layout, reinterpret_cast<uint4*>(d_out_16), D, inter);
    }
}

void launch_qwen4_moe_tc_gather_x(
    const __nv_bfloat16* d_x,
    const int32_t* d_work_tk,
    int start, int cnt, int M_pad,
    void* d_out_x16,
    int D, int K, bool to_fp16,
    cudaStream_t stream) {
    int total_vecs = M_pad * (D >> 3);
    if (total_vecs <= 0) return;
    int grid = (total_vecs + 255) / 256;
    if (to_fp16) {
        qwen4_moe_tc_gather_x_kernel<true><<<grid, 256, 0, stream>>>(
            d_x, d_work_tk, start, cnt, M_pad, reinterpret_cast<uint4*>(d_out_x16), D, K);
    } else {
        qwen4_moe_tc_gather_x_kernel<false><<<grid, 256, 0, stream>>>(
            d_x, d_work_tk, start, cnt, M_pad, reinterpret_cast<uint4*>(d_out_x16), D, K);
    }
}

void launch_qwen4_moe_tc_swiglu_f32(
    const float* d_gu_f32,
    const uint8_t* const* d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    int cnt, int M_pad, int inter, bool to_fp16,
    void* d_act_16,
    cudaStream_t stream) {
    int total = M_pad * inter;
    if (total <= 0) return;
    int grid = (total + 255) / 256;
    if (to_fp16) {
        qwen4_moe_tc_swiglu_f32_kernel<true><<<grid, 256, 0, stream>>>(
            d_gu_f32, d_slot_ptrs, slot, layout, cnt, M_pad, inter, d_act_16);
    } else {
        qwen4_moe_tc_swiglu_f32_kernel<false><<<grid, 256, 0, stream>>>(
            d_gu_f32, d_slot_ptrs, slot, layout, cnt, M_pad, inter, d_act_16);
    }
}

void launch_qwen4_moe_tc_scatter_down_f32(
    const float* d_down_f32,
    const int32_t* d_work_tk,
    int start, int cnt,
    const uint8_t* const* d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    float* d_down_tk_f32,
    int D,
    cudaStream_t stream) {
    int total_vecs = cnt * (D >> 2);
    if (total_vecs <= 0) return;
    int grid = (total_vecs + 255) / 256;
    qwen4_moe_tc_scatter_down_f32_kernel<<<grid, 256, 0, stream>>>(
        d_down_f32, d_work_tk, start, cnt, d_slot_ptrs, slot, layout, d_down_tk_f32, D);
}

// Pass 2B: Prefill T>1 wave-safe path down_proj into FP32 per-tk buffer
// Grid: (num_work, (D + 3) / 4), Block: 128 (4 warps, 1 warp per d = blockIdx.y * 4 + wid)
__global__ void qwen4_moe_q3_down_slot_work_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ d_work_tk,
    const int32_t* __restrict__ d_work_slot,
    int num_work,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    float* __restrict__ d_down_tk_f32,
    int D, int inter) {
    int w = blockIdx.x;
    if (w >= num_work) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + wid;
    if (d >= D) return;

    int tk = d_work_tk[w];
    int slot = d_work_slot[w];
    if (slot < 0) {
        if (lane == 0) d_down_tk_f32[(size_t)tk * D + d] = 0.0f;
        return;
    }
    const uint8_t* base = d_slot_ptrs[slot];
    if (!base) {
        if (lane == 0) d_down_tk_f32[(size_t)tk * D + d] = 0.0f;
        return;
    }

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(inter / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(inter / 32);
    int num_groups = inter / 32;

    const uint8_t* wd_ptr = base + layout.down_q3_off + (size_t)d * w_stride_row;
    const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(wd_ptr);
    const uint8_t* wd_sc = base + layout.down_sc_off + (size_t)d * sc_stride_row;
    float down_gs = *reinterpret_cast<const float*>(base + layout.down_gs_off);

    const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)tk * inter);

    float acc = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        uint32_t dw0 = wd3[g * 3 + 0];
        uint32_t dw1 = wd3[g * 3 + 1];
        uint32_t dw2 = wd3[g * 3 + 2];

        uint4 a0 = __ldg(&a4[g * 4 + 0]);
        uint4 a1 = __ldg(&a4[g * 4 + 1]);
        float ld = q4_q3_dot16(dw0, dw1 & 0xFFFFu, a0, a1);

        uint4 a2 = __ldg(&a4[g * 4 + 2]);
        uint4 a3 = __ldg(&a4[g * 4 + 3]);
        ld += q4_q3_dot16((dw1 >> 16) | (dw2 << 16), dw2 >> 16, a2, a3);

        float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
        acc = fmaf(ld, sd, acc);
    }
    acc = q4_warp_sum(acc) * down_gs;
    if (lane == 0) {
        d_down_tk_f32[(size_t)tk * D + d] = acc;
    }
}

void launch_qwen4_moe_q3_down_slot_work(
    const __nv_bfloat16* act_buf,
    const int32_t* d_work_tk,
    const int32_t* d_work_slot,
    int num_work,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    float* d_down_tk_f32,
    int D, int inter,
    cudaStream_t stream) {
    if (num_work <= 0) return;
    dim3 grid(num_work, (D + 3) / 4);
    qwen4_moe_q3_down_slot_work_kernel<<<grid, 128, 0, stream>>>(
        act_buf, d_work_tk, d_work_slot, num_work, d_slot_ptrs, layout, d_down_tk_f32, D, inter);
}

// SPEC-14B1: Grouped multi-token exact Q3 MoE Gate+Up+SiLU (1..8 tokens sharing 1 expert slot)
// Bit-identical to qwen4_moe_q3_gate_up_slot_kernel (same FP32 FMA order per token, zero scratch, 0 spills).
__global__ void qwen4_moe_q3_gate_up_grouped_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ d_work_tk,
    const int4* __restrict__ d_grp_meta,
    int num_groups,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* __restrict__ act_buf,
    int D, int inter, int K) {
    int grp = blockIdx.x;
    if (grp >= num_groups) return;

    int4 meta = d_grp_meta[grp];
    int slot = meta.x;
    int start = meta.y;
    int cnt = meta.z;
    if (slot < 0 || cnt <= 0) return;
    const uint8_t* base = d_slot_ptrs[slot];
    if (!base) return;

    __shared__ int32_t s_tk[8];
    __shared__ int32_t s_t[8];
    if (threadIdx.x < cnt) {
        int32_t tk = d_work_tk[start + threadIdx.x];
        s_tk[threadIdx.x] = tk;
        s_t[threadIdx.x] = tk / K;
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + wid;
    if (row >= inter) return;

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(D / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(D / 32);
    int num_k_groups = D / 32;

    const uint32_t* wg3 = reinterpret_cast<const uint32_t*>(base + layout.gate_q3_off + (size_t)row * w_stride_row);
    const uint8_t* wg_sc = base + layout.gate_sc_off + (size_t)row * sc_stride_row;
    float gate_gs = *reinterpret_cast<const float*>(base + layout.gate_gs_off);

    const uint32_t* wu3 = reinterpret_cast<const uint32_t*>(base + layout.up_q3_off + (size_t)row * w_stride_row);
    const uint8_t* wu_sc = base + layout.up_sc_off + (size_t)row * sc_stride_row;
    float up_gs = *reinterpret_cast<const float*>(base + layout.up_gs_off);

    float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int g = lane; g < num_k_groups; g += 32) {
        uint32_t gw0 = wg3[g * 3 + 0];
        uint32_t gw1 = wg3[g * 3 + 1];
        uint32_t gw2 = wg3[g * 3 + 2];
        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        uint32_t g_hi0 = gw1 & 0xFFFFu;
        uint32_t g_lo1 = (gw1 >> 16) | (gw2 << 16);
        uint32_t g_hi1 = gw2 >> 16;

        uint32_t uw0 = wu3[g * 3 + 0];
        uint32_t uw1 = wu3[g * 3 + 1];
        uint32_t uw2 = wu3[g * 3 + 2];
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
        uint32_t u_hi0 = uw1 & 0xFFFFu;
        uint32_t u_lo1 = (uw1 >> 16) | (uw2 << 16);
        uint32_t u_hi1 = uw2 >> 16;

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)s_t[m] * D);
            uint4 x0 = __ldg(&x4[g * 4 + 0]);
            uint4 x1 = __ldg(&x4[g * 4 + 1]);
            float lg = q4_q3_dot16(gw0, g_hi0, x0, x1);
            float lu = q4_q3_dot16(uw0, u_hi0, x0, x1);

            uint4 x2 = __ldg(&x4[g * 4 + 2]);
            uint4 x3 = __ldg(&x4[g * 4 + 3]);
            lg += q4_q3_dot16(g_lo1, g_hi1, x2, x3);
            lu += q4_q3_dot16(u_lo1, u_hi1, x2, x3);

            acc_g[m] = fmaf(lg, sg, acc_g[m]);
            acc_u[m] = fmaf(lu, su, acc_u[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float ag = q4_warp_sum(acc_g[m]) * gate_gs;
        float au = q4_warp_sum(acc_u[m]) * up_gs;
        if (lane == 0) {
            act_buf[(size_t)s_tk[m] * inter + row] = __float2bfloat16(q4_silu(ag) * au);
        }
    }
}

void launch_qwen4_moe_q3_gate_up_grouped(
    const __nv_bfloat16* x,
    const int32_t* d_work_tk,
    const int4* d_grp_meta,
    int num_groups,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* act_buf,
    int D, int inter, int K,
    cudaStream_t stream) {
    if (num_groups <= 0) return;
    dim3 grid(num_groups, (inter + 3) / 4);
    qwen4_moe_q3_gate_up_grouped_kernel<<<grid, 128, 0, stream>>>(
        x, d_work_tk, d_grp_meta, num_groups, d_slot_ptrs, layout, act_buf, D, inter, K);
}

// SPEC-14B1: Grouped multi-token exact Q3 MoE Down (half-warp 16-lane when inter<=512, 8 rows/block)
__global__ void qwen4_moe_q3_down_grouped_hw16_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ d_work_tk,
    const int4* __restrict__ d_grp_meta,
    int num_groups,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    float* __restrict__ d_down_tk_f32,
    int D, int inter) {
    int grp = blockIdx.x;
    if (grp >= num_groups) return;

    int4 meta = d_grp_meta[grp];
    int slot = meta.x;
    int start = meta.y;
    int cnt = meta.z;
    if (cnt <= 0) return;

    __shared__ int32_t s_tk[8];
    if (threadIdx.x < cnt) {
        s_tk[threadIdx.x] = d_work_tk[start + threadIdx.x];
    }
    __syncthreads();

    int hwid = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int d = blockIdx.y * 8 + hwid;
    if (d >= D) return;

    const uint8_t* base = (slot >= 0) ? d_slot_ptrs[slot] : nullptr;
    if (!base) {
        if (hlane == 0) {
            for (int m = 0; m < cnt; ++m) {
                d_down_tk_f32[(size_t)s_tk[m] * D + d] = 0.0f;
            }
        }
        return;
    }

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(inter / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(inter / 32);
    int num_k_groups = inter / 32;
    float down_gs = *reinterpret_cast<const float*>(base + layout.down_gs_off);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (hlane < num_k_groups) {
        const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(base + layout.down_q3_off + (size_t)d * w_stride_row);
        const uint8_t* wd_sc = base + layout.down_sc_off + (size_t)d * sc_stride_row;
        uint32_t dw0 = wd3[hlane * 3 + 0];
        uint32_t dw1 = wd3[hlane * 3 + 1];
        uint32_t dw2 = wd3[hlane * 3 + 2];
        float sd = q4_fp8_e4m3_to_f32(wd_sc[hlane]);
        uint32_t d_hi0 = dw1 & 0xFFFFu;
        uint32_t d_lo1 = (dw1 >> 16) | (dw2 << 16);
        uint32_t d_hi1 = dw2 >> 16;

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)s_tk[m] * inter);
            uint4 a0 = __ldg(&a4[hlane * 4 + 0]);
            uint4 a1 = __ldg(&a4[hlane * 4 + 1]);
            float ld = q4_q3_dot16(dw0, d_hi0, a0, a1);

            uint4 a2 = __ldg(&a4[hlane * 4 + 2]);
            uint4 a3 = __ldg(&a4[hlane * 4 + 3]);
            ld += q4_q3_dot16(d_lo1, d_hi1, a2, a3);

            acc[m] = fmaf(ld, sd, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float v = q4_halfwarp_sum(acc[m]) * down_gs;
        if (hlane == 0) {
            d_down_tk_f32[(size_t)s_tk[m] * D + d] = v;
        }
    }
}

__global__ void qwen4_moe_q3_down_grouped_w32_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ d_work_tk,
    const int4* __restrict__ d_grp_meta,
    int num_groups,
    const uint8_t* const* __restrict__ d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    float* __restrict__ d_down_tk_f32,
    int D, int inter) {
    int grp = blockIdx.x;
    if (grp >= num_groups) return;

    int4 meta = d_grp_meta[grp];
    int slot = meta.x;
    int start = meta.y;
    int cnt = meta.z;
    if (cnt <= 0) return;

    __shared__ int32_t s_tk[8];
    if (threadIdx.x < cnt) {
        s_tk[threadIdx.x] = d_work_tk[start + threadIdx.x];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + wid;
    if (d >= D) return;

    const uint8_t* base = (slot >= 0) ? d_slot_ptrs[slot] : nullptr;
    if (!base) {
        if (lane == 0) {
            for (int m = 0; m < cnt; ++m) {
                d_down_tk_f32[(size_t)s_tk[m] * D + d] = 0.0f;
            }
        }
        return;
    }

    uint32_t w_stride_row = static_cast<uint32_t>((size_t)(inter / 8) * 3);
    uint32_t sc_stride_row = static_cast<uint32_t>(inter / 32);
    int num_k_groups = inter / 32;
    const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(base + layout.down_q3_off + (size_t)d * w_stride_row);
    const uint8_t* wd_sc = base + layout.down_sc_off + (size_t)d * sc_stride_row;
    float down_gs = *reinterpret_cast<const float*>(base + layout.down_gs_off);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int g = lane; g < num_k_groups; g += 32) {
        uint32_t dw0 = wd3[g * 3 + 0];
        uint32_t dw1 = wd3[g * 3 + 1];
        uint32_t dw2 = wd3[g * 3 + 2];
        float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
        uint32_t d_hi0 = dw1 & 0xFFFFu;
        uint32_t d_lo1 = (dw1 >> 16) | (dw2 << 16);
        uint32_t d_hi1 = dw2 >> 16;

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)s_tk[m] * inter);
            uint4 a0 = __ldg(&a4[g * 4 + 0]);
            uint4 a1 = __ldg(&a4[g * 4 + 1]);
            float ld = q4_q3_dot16(dw0, d_hi0, a0, a1);

            uint4 a2 = __ldg(&a4[g * 4 + 2]);
            uint4 a3 = __ldg(&a4[g * 4 + 3]);
            ld += q4_q3_dot16(d_lo1, d_hi1, a2, a3);

            acc[m] = fmaf(ld, sd, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float v = q4_warp_sum(acc[m]) * down_gs;
        if (lane == 0) {
            d_down_tk_f32[(size_t)s_tk[m] * D + d] = v;
        }
    }
}

void launch_qwen4_moe_q3_down_grouped(
    const __nv_bfloat16* act_buf,
    const int32_t* d_work_tk,
    const int4* d_grp_meta,
    int num_groups,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    float* d_down_tk_f32,
    int D, int inter,
    cudaStream_t stream) {
    if (num_groups <= 0) return;
    if (inter / 32 <= 16) {
        dim3 grid(num_groups, (D + 7) / 8);
        qwen4_moe_q3_down_grouped_hw16_kernel<<<grid, 128, 0, stream>>>(
            act_buf, d_work_tk, d_grp_meta, num_groups, d_slot_ptrs, layout, d_down_tk_f32, D, inter);
    } else {
        dim3 grid(num_groups, (D + 3) / 4);
        qwen4_moe_q3_down_grouped_w32_kernel<<<grid, 128, 0, stream>>>(
            act_buf, d_work_tk, d_grp_meta, num_groups, d_slot_ptrs, layout, d_down_tk_f32, D, inter);
    }
}

// Reduction kernel: per-(t, k) FP32 down outputs -> out[t, D] BF16 in exact k order
__global__ void qwen4_moe_reduce_tk_f32_to_bf16_kernel(
    const float* __restrict__ d_down_tk_f32,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    int T, int D, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elems = T * D;
    if (idx >= total_elems) return;

    int t = idx / D;
    int d = idx % D;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        size_t tk = (size_t)t * K + k;
        float down_val = d_down_tk_f32[tk * D + d];
        float w = topk_weights[tk];
        total = fmaf(down_val, w, total);
    }
    out[idx] = __float2bfloat16(total);
}

void launch_qwen4_moe_reduce_tk_f32_to_bf16(
    const float* d_down_tk_f32,
    const float* topk_weights,
    __nv_bfloat16* out,
    int T, int D, int K,
    cudaStream_t stream) {
    int total_elems = T * D;
    if (total_elems <= 0) return;
    int threads = 256;
    int blocks = (total_elems + threads - 1) / threads;
    qwen4_moe_reduce_tk_f32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        d_down_tk_f32, topk_weights, out, T, D, K);
}

__global__ void qwen4_moe_scatter_cpu_down_f32_kernel(
    const float* __restrict__ src_down,
    const int32_t* __restrict__ d_tk_ids,
    int n_tasks,
    float* __restrict__ d_down_tk_f32,
    int D) {
    int c = blockIdx.y;
    if (c >= n_tasks) return;
    int32_t tk = d_tk_ids[c];
    if (tk < 0) return;
    if ((D & 3) == 0) {
        int d4 = blockIdx.x * blockDim.x + threadIdx.x;
        int D4 = D >> 2;
        if (d4 >= D4) return;
        const float4* s4 = reinterpret_cast<const float4*>(src_down + (size_t)c * D);
        float4* dst4 = reinterpret_cast<float4*>(d_down_tk_f32 + (size_t)tk * D);
        dst4[d4] = s4[d4];
    } else {
        int d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d >= D) return;
        d_down_tk_f32[(size_t)tk * D + d] = src_down[(size_t)c * D + d];
    }
}

void launch_qwen4_moe_scatter_cpu_down_f32(
    const float* src_down,
    const int32_t* d_tk_ids,
    int n_tasks,
    float* d_down_tk_f32,
    int D,
    cudaStream_t stream) {
    if (n_tasks <= 0 || D <= 0) return;
    int threads = 256;
    int work_x = ((D & 3) == 0) ? (D >> 2) : D;
    dim3 grid((work_x + threads - 1) / threads, n_tasks);
    qwen4_moe_scatter_cpu_down_f32_kernel<<<grid, threads, 0, stream>>>(
        src_down, d_tk_ids, n_tasks, d_down_tk_f32, D);
}

// ---------------------------------------------------------------------------
// 7b. Grouped WMMA BF16 Tensor Core NVFP4 MoE for Prefill (T >= 16)
// Reads each expert's NVFP4 weights ONCE per layer with zero DRAM dequant writes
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
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ offsets, int e_count,
    __nv_bfloat16* __restrict__ x_sorted, int D, int K) {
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

__device__ __forceinline__ void q4_dequant_16_fp4_to_bf16_vec(
    uint2 packed, uint8_t sc_byte, __nv_bfloat16* __restrict__ dst) {
    float sc = q4_fp8_e4m3_to_f32(sc_byte);
    uint4 out0, out1;
    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    uint32_t w = packed.x;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w & 0xFFu), __NV_E2M1);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
        p0[b] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        w >>= 8;
    }
    w = packed.y;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w & 0xFFu), __NV_E2M1);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
        p1[b] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        w >>= 8;
    }
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = out0;
    dst4[1] = out1;
}

// Grid: (inter / 32, E), Block: 128 threads (BM=64, BK=64, BN=32; expert-major L2 locality + coalesced 32B sectors)
__global__ void qwen4_moe_nvfp4_gate_up_wmma_kernel(
    const __nv_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int row0 = blockIdx.x * 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ union {
        struct {
            __nv_bfloat16 s_A[4][64 * 16];
            __nv_bfloat16 s_Wg[4][32 * 16];
            __nv_bfloat16 s_Wu[4][32 * 16];
        } k;
        float s_out[4][256];
    } smem;

    size_t w_stride_row = (size_t)D / 2;
    size_t sc_stride_row = (size_t)D / 16;
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    int num_groups = D / 16;
    int r_w = tid >> 2;
    int kh_w = tid & 3;
    int row_w = row0 + r_w;
    size_t row_w_base = ((size_t)e * inter + row_w) * w_stride_row;
    size_t row_sc_base = ((size_t)e * inter + row_w) * sc_stride_row;

    for (int m0 = 0; m0 < cnt; m0 += 64) {
        int m_rem = min(64, cnt - m0);
        int n_mtiles = (m_rem + 15) >> 4;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(acc[mt], 0.0f);

        for (int g = 0; g < num_groups; g += 4) {
            int k0 = g * 16;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int u = step * 128 + tid;
                int m = u >> 3;
                int k8 = u & 7;
                int kh = k8 >> 1;
                int half = k8 & 1;
                uint4* dst4 = reinterpret_cast<uint4*>(smem.k.s_A[kh] + m * 16 + half * 8);
                if (m < m_rem) {
                    *dst4 = *reinterpret_cast<const uint4*>(
                        x_sorted + (size_t)(start + m0 + m) * D + k0 + k8 * 8);
                } else {
                    *dst4 = make_uint4(0, 0, 0, 0);
                }
            }
            {
                uint2 pg = *reinterpret_cast<const uint2*>(w_gate + row_w_base + (size_t)(g + kh_w) * 8);
                uint8_t sg = w_gate_sc[row_sc_base + g + kh_w];
                uint2 pu = *reinterpret_cast<const uint2*>(w_up + row_w_base + (size_t)(g + kh_w) * 8);
                uint8_t su = w_up_sc[row_sc_base + g + kh_w];
                q4_dequant_16_fp4_to_bf16_vec(pg, sg, smem.k.s_Wg[kh_w] + r_w * 16);
                q4_dequant_16_fp4_to_bf16_vec(pu, su, smem.k.s_Wu[kh_w] + r_w * 16);
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                const __nv_bfloat16* w_ptr = ((wid < 2) ? smem.k.s_Wg[kh] : smem.k.s_Wu[kh]) + (wid & 1) * 256;
                wmma::load_matrix_sync(b_frag, w_ptr, 16);
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt < n_mtiles) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                        wmma::load_matrix_sync(a_frag, smem.k.s_A[kh] + mt * 256, 16);
                        wmma::mma_sync(acc[mt], a_frag, b_frag, acc[mt]);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < n_mtiles) {
                int mv = min(16, m_rem - mt * 16);
                wmma::store_matrix_sync(smem.s_out[wid], acc[mt], 16, wmma::mem_row_major);
                __syncthreads();
                for (int idx = tid; idx < mv * 32; idx += 128) {
                    int m = idx >> 5;
                    int r = idx & 31;
                    int sub = r >> 4;
                    int rr = r & 15;
                    float gv = smem.s_out[sub][m * 16 + rr] * gs_g;
                    float uv = smem.s_out[2 + sub][m * 16 + rr] * gs_u;
                    act_sorted[(size_t)(start + m0 + mt * 16 + m) * inter + row0 + r] = __float2bfloat16(q4_silu(gv) * uv);
                }
                __syncthreads();
            }
        }
    }
}

// Grid: (D / 64, E), Block: 128 threads (BM=64, BK=64, BN=64; expert-major L2 locality + coalesced 32B sectors)
__global__ void qwen4_moe_nvfp4_down_wmma_kernel(
    const __nv_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int d0 = blockIdx.x * 64;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ union {
        struct {
            __nv_bfloat16 s_A[4][64 * 16];
            __nv_bfloat16 s_Wd[4][64 * 16];
        } k;
        float s_out[4][256];
    } smem;

    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;
    float gs_d = w_down_gs[e];
    int num_groups = inter / 16;
    int r_sub = tid >> 2;
    int kh_w = tid & 3;

    for (int m0 = 0; m0 < cnt; m0 += 64) {
        int m_rem = min(64, cnt - m0);
        int n_mtiles = (m_rem + 15) >> 4;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(acc[mt], 0.0f);

        for (int g = 0; g < num_groups; g += 4) {
            int k0 = g * 16;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int u = step * 128 + tid;
                int m = u >> 3;
                int k8 = u & 7;
                int kh = k8 >> 1;
                int half = k8 & 1;
                uint4* dst4 = reinterpret_cast<uint4*>(smem.k.s_A[kh] + m * 16 + half * 8);
                if (m < m_rem) {
                    *dst4 = *reinterpret_cast<const uint4*>(
                        act_sorted + (size_t)(start + m0 + m) * inter + k0 + k8 * 8);
                } else {
                    *dst4 = make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                int r = rb * 32 + r_sub;
                int d = d0 + r;
                size_t w_off = ((size_t)e * D + d) * w_stride_row + (size_t)(g + kh_w) * 8;
                size_t sc_off = ((size_t)e * D + d) * sc_stride_row + (g + kh_w);
                uint2 packed = *reinterpret_cast<const uint2*>(w_down + w_off);
                q4_dequant_16_fp4_to_bf16_vec(packed, w_down_sc[sc_off], smem.k.s_Wd[kh_w] + r * 16);
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, smem.k.s_Wd[kh] + wid * 256, 16);
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt < n_mtiles) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                        wmma::load_matrix_sync(a_frag, smem.k.s_A[kh] + mt * 256, 16);
                        wmma::mma_sync(acc[mt], a_frag, b_frag, acc[mt]);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < n_mtiles) {
                int mv = min(16, m_rem - mt * 16);
                wmma::store_matrix_sync(smem.s_out[wid], acc[mt], 16, wmma::mem_row_major);
                __syncthreads();
                for (int idx = tid; idx < mv * 64; idx += 128) {
                    int m = idx >> 6;
                    int r = idx & 63;
                    int sub = r >> 4;
                    int rr = r & 15;
                    down_sorted[(size_t)(start + m0 + mt * 16 + m) * D + d0 + r] =
                        __float2bfloat16(smem.s_out[sub][m * 16 + rr] * gs_d);
                }
                __syncthreads();
            }
        }
    }
}

__global__ void qwen4_moe_scatter_add_kernel(
    const __nv_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ tk_to_sorted,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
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

// ---------------------------------------------------------------------------
// 7c. Blackwell m16n8k64 NVFP4 W4A4 Tensor Core Grouped MoE for Prefill
//     (fast_fp8 on sm_100+; eliminates d_x_sorted, BF16 act_buf, d_down_sorted,
//      and scatter_add DRAM traffic)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q4_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void q4_cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void q4_cp_async_ca_8(void* smem_ptr, const void* glob_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void q4_cp_async_ca_4(void* smem_ptr, const void* glob_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void q4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void q4_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void q4_red_global_add_v4_bf16x2(__nv_bfloat16* ptr, uint4 v) {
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
__device__ __forceinline__ void q4_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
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

__global__ void qwen4_quantize_bf16_to_nvfp4_rowwise_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale,
    int T, int D) {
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
        float s_real = q4_fp8_e4m3_to_f32(s_u8);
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

static uint8_t* g_q4_w4a4_x_fp4 = nullptr;
static uint8_t* g_q4_w4a4_x_sc = nullptr;
static float*   g_q4_w4a4_splitk = nullptr;
static constexpr int kQ4W4A4MaxM = 64;
static constexpr int kQ4W4A4MaxK = 8192;
static constexpr int kQ4W4A4SplitK = 8;
static constexpr int kQ4W4A4SplitMaxN = 256;

void init_qwen4_w4a4_scratch() {
    if (!g_q4_w4a4_x_fp4) {
        cudaMalloc(&g_q4_w4a4_x_fp4, (size_t)kQ4W4A4MaxM * (kQ4W4A4MaxK >> 1));
    }
    if (!g_q4_w4a4_x_sc) {
        cudaMalloc(&g_q4_w4a4_x_sc, (size_t)kQ4W4A4MaxM * (kQ4W4A4MaxK >> 4));
    }
    if (!g_q4_w4a4_splitk) {
        cudaMalloc(&g_q4_w4a4_splitk, (size_t)kQ4W4A4SplitK * kQ4W4A4MaxM * kQ4W4A4SplitMaxN * sizeof(float));
    }
}

template <int BM>
__global__ void __launch_bounds__(BM == 16 ? 32 : 64, 4)
qwen4_nvfp4_w4a4_small_gemm_kernel(
    const uint8_t* __restrict__ X_fp4,
    const uint8_t* __restrict__ X_scale,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int NTHREADS = (BM == 16) ? 32 : 64;
    const int n_base = blockIdx.x * 32;
    const int m_block = blockIdx.y * BM;
    if (n_base >= N || m_block >= M) return;

    __shared__ alignas(16) uint8_t sm_a[2][BM][80];
    __shared__ alignas(16) uint8_t sm_b[2][32][80];
    __shared__ alignas(8) uint32_t sm_sfa[2][32][2];
    __shared__ alignas(8) uint32_t sm_sfb[2][32][2];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_off = wid * 16;

    const int K_bytes = K >> 1;
    const int K_s = K >> 4;
    const int num_k = K >> 7;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += NTHREADS) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int gr = m_block + r;
            int bcol = k_byte + (c4 << 4);
            if (gr < M && bcol < K_bytes) {
                q4_cp_async_cg_16(&sm_a[st][r][c4 << 4], X_fp4 + (int64_t)gr * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 32 * 4; idx += NTHREADS) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < N && bcol < K_bytes) {
                q4_cp_async_cg_16(&sm_b[st][r][c4 << 4], W_fp4 + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int r = tid; r < 32; r += NTHREADS) {
            int gr = m_block + r;
            if (r < BM && gr < M) {
                q4_cp_async_ca_8(&sm_sfa[st][r][0], X_scale + (int64_t)gr * K_s + k_s);
            } else {
                sm_sfa[st][r][0] = 0u;
                sm_sfa[st][r][1] = 0u;
            }
        }
        #pragma unroll
        for (int r = tid; r < 32; r += NTHREADS) {
            int row = n_base + r;
            if (row < N) {
                q4_cp_async_ca_8(&sm_sfb[st][r][0], W_scale + (int64_t)row * K_s + k_s);
            } else {
                sm_sfb[st][r][0] = 0u;
                sm_sfb[st][r][1] = 0u;
            }
        }
        q4_cp_async_commit();
    };

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    issue_stage(0, 0, 0);
    const int mat = lane >> 3;
    const int sub_r = lane & 7;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            q4_cp_async_wait<1>();
        } else {
            q4_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa = sm_sfa[cur_st][t * 8 + g][k_step];
            uint32_t sfb = sm_sfb[cur_st][t * 8 + g][k_step];
            uint32_t a0, a1, a2, a3;
            int ar = m_off + ((mat & 1) << 3) + sub_r;
            int ac = byte_off + ((mat >= 2) ? 16 : 0);
            q4_ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur_st][ar][ac]);

            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            int br01 = (mat >> 1) * 8 + sub_r;
            int bc = byte_off + ((mat & 1) << 4);
            q4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bc]);
            q4_ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bc]);

            if constexpr (BM == 16) {
                q4_mma_nvfp4_m16n8k64<0, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 2>(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 3>(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3, sfa, sfb);
            } else {
                if (wid == 0) {
                    q4_mma_nvfp4_m16n8k64<0, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<0, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<0, 2>(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<0, 3>(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3, sfa, sfb);
                } else {
                    q4_mma_nvfp4_m16n8k64<1, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<1, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<1, 2>(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<1, 3>(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }

    constexpr float kInvScaleBoost = 1.0f / 128.0f;
    const int gm0 = m_block + m_off + g;
    const int gm1 = m_block + m_off + g + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int gc = n_base + ni * 8 + t * 2;
        if (gc + 1 < N) {
            if (gm0 < M) {
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (int64_t)gm0 * N + gc) =
                    __floats2bfloat162_rn(acc[ni][0] * kInvScaleBoost, acc[ni][1] * kInvScaleBoost);
            }
            if (gm1 < M) {
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (int64_t)gm1 * N + gc) =
                    __floats2bfloat162_rn(acc[ni][2] * kInvScaleBoost, acc[ni][3] * kInvScaleBoost);
            }
        }
    }
#else
    (void)X_fp4; (void)X_scale; (void)W_fp4; (void)W_scale; (void)out_bf16;
    (void)M; (void)N; (void)K;
#endif
}

void launch_qwen4_nvfp4_w4a4_small_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_scale,
    __nv_bfloat16* out_bf16,
    int M, int N, int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || !g_q4_w4a4_x_fp4 || !g_q4_w4a4_x_sc) return;
    int K_s = K >> 4;
    int q_threads = (K_s <= 512) ? ((K_s + 31) & ~31) : 128;
    qwen4_quantize_bf16_to_nvfp4_rowwise_kernel<<<dim3((K_s + q_threads - 1) / q_threads, M), q_threads, 0, stream>>>(
        x, g_q4_w4a4_x_fp4, g_q4_w4a4_x_sc, M, K);
    int gx = (N + 31) / 32;
    if (M <= 16) {
        qwen4_nvfp4_w4a4_small_gemm_kernel<16><<<dim3(gx, 1), 32, 0, stream>>>(
            g_q4_w4a4_x_fp4, g_q4_w4a4_x_sc, w_fp4, w_scale, out_bf16, M, N, K);
    } else {
        qwen4_nvfp4_w4a4_small_gemm_kernel<32><<<dim3(gx, (M + 31) / 32), 64, 0, stream>>>(
            g_q4_w4a4_x_fp4, g_q4_w4a4_x_sc, w_fp4, w_scale, out_bf16, M, N, K);
    }
}

template <int BM>
__global__ void __launch_bounds__(BM == 16 ? 32 : 64, 4)
qwen4_nvfp4_w4a4_splitk_kernel(
    const uint8_t* __restrict__ X_fp4,
    const uint8_t* __restrict__ X_scale,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale,
    float* __restrict__ partial_out,
    int M, int N, int K, int split_k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int NTHREADS = (BM == 16) ? 32 : 64;
    const int n_base = blockIdx.x * 32;
    const int sk = blockIdx.y;
    const int m_block = blockIdx.z * BM;
    if (n_base >= N || m_block >= M) return;

    const int total_k_tiles = K >> 7;
    const int kt_per_split = total_k_tiles / split_k;
    const int kt_start = sk * kt_per_split;
    const int kt_end = (sk + 1 == split_k) ? total_k_tiles : (kt_start + kt_per_split);

    __shared__ alignas(16) uint8_t sm_a[2][BM][80];
    __shared__ alignas(16) uint8_t sm_b[2][32][80];
    __shared__ alignas(8) uint32_t sm_sfa[2][32][2];
    __shared__ alignas(8) uint32_t sm_sfb[2][32][2];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_off = wid * 16;

    const int K_bytes = K >> 1;
    const int K_s = K >> 4;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += NTHREADS) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int gr = m_block + r;
            int bcol = k_byte + (c4 << 4);
            if (gr < M && bcol < K_bytes) {
                q4_cp_async_cg_16(&sm_a[st][r][c4 << 4], X_fp4 + (int64_t)gr * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 32 * 4; idx += NTHREADS) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int row = n_base + r;
            int bcol = k_byte + (c4 << 4);
            if (row < N && bcol < K_bytes) {
                q4_cp_async_cg_16(&sm_b[st][r][c4 << 4], W_fp4 + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int r = tid; r < 32; r += NTHREADS) {
            int gr = m_block + r;
            if (r < BM && gr < M) {
                q4_cp_async_ca_8(&sm_sfa[st][r][0], X_scale + (int64_t)gr * K_s + k_s);
            } else {
                sm_sfa[st][r][0] = 0u;
                sm_sfa[st][r][1] = 0u;
            }
        }
        #pragma unroll
        for (int r = tid; r < 32; r += NTHREADS) {
            int row = n_base + r;
            if (row < N) {
                q4_cp_async_ca_8(&sm_sfb[st][r][0], W_scale + (int64_t)row * K_s + k_s);
            } else {
                sm_sfb[st][r][0] = 0u;
                sm_sfb[st][r][1] = 0u;
            }
        }
        q4_cp_async_commit();
    };

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    issue_stage(0, kt_start * 64, kt_start * 8);
    const int mat = lane >> 3;
    const int sub_r = lane & 7;

    for (int kt = kt_start; kt < kt_end; ++kt) {
        int cur_st = (kt - kt_start) & 1;
        if (kt + 1 < kt_end) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            q4_cp_async_wait<1>();
        } else {
            q4_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa = sm_sfa[cur_st][t * 8 + g][k_step];
            uint32_t sfb = sm_sfb[cur_st][t * 8 + g][k_step];
            uint32_t a0, a1, a2, a3;
            int ar = m_off + ((mat & 1) << 3) + sub_r;
            int ac = byte_off + ((mat >= 2) ? 16 : 0);
            q4_ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur_st][ar][ac]);

            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            int br01 = (mat >> 1) * 8 + sub_r;
            int bc = byte_off + ((mat & 1) << 4);
            q4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bc]);
            q4_ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bc]);

            if constexpr (BM == 16) {
                q4_mma_nvfp4_m16n8k64<0, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 2>(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 3>(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3, sfa, sfb);
            } else {
                if (wid == 0) {
                    q4_mma_nvfp4_m16n8k64<0, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<0, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<0, 2>(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<0, 3>(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3, sfa, sfb);
                } else {
                    q4_mma_nvfp4_m16n8k64<1, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<1, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<1, 2>(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2, sfa, sfb);
                    q4_mma_nvfp4_m16n8k64<1, 3>(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }

    float* pbase = partial_out + (size_t)sk * M * N;
    const int gm0 = m_block + m_off + g;
    const int gm1 = m_block + m_off + g + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int gc = n_base + ni * 8 + t * 2;
        if (gc + 1 < N) {
            if (gm0 < M) {
                *reinterpret_cast<float2*>(pbase + (size_t)gm0 * N + gc) = make_float2(acc[ni][0], acc[ni][1]);
            }
            if (gm1 < M) {
                *reinterpret_cast<float2*>(pbase + (size_t)gm1 * N + gc) = make_float2(acc[ni][2], acc[ni][3]);
            }
        }
    }
#else
    (void)X_fp4; (void)X_scale; (void)W_fp4; (void)W_scale; (void)partial_out;
    (void)M; (void)N; (void)K; (void)split_k;
#endif
}

__global__ void qwen4_w4a4_splitk_reduce_silu_kernel(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int split_k, float scale) {
    int m = blockIdx.x;
    int n = threadIdx.x;
    if (m >= M || n >= N) return;
    float s = 0.0f;
    size_t stride = (size_t)M * N;
    size_t off = (size_t)m * N + n;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < split_k) s += partial[(size_t)k * stride + off];
    }
    out[off] = __float2bfloat16(q4_silu(s * scale));
}

void launch_qwen4_hc_down_silu_w4a4_tc(
    const __nv_bfloat16* x_norm,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    __nv_bfloat16* hc_down_out,
    int T, int hc_count, int hc_lowrank, int hc_D,
    cudaStream_t stream) {
    if (T <= 0 || !g_q4_w4a4_x_fp4 || !g_q4_w4a4_x_sc || !g_q4_w4a4_splitk) return;
    int K_s = hc_D >> 4;
    qwen4_quantize_bf16_to_nvfp4_rowwise_kernel<<<dim3((K_s + 127) / 128, T), 128, 0, stream>>>(
        x_norm, g_q4_w4a4_x_fp4, g_q4_w4a4_x_sc, T, hc_D);
    if (T <= 16) {
        dim3 grid(hc_lowrank / 32, kQ4W4A4SplitK, 1);
        qwen4_nvfp4_w4a4_splitk_kernel<16><<<grid, 32, 0, stream>>>(
            g_q4_w4a4_x_fp4, g_q4_w4a4_x_sc, w_down_fp4, w_down_sc, g_q4_w4a4_splitk,
            T, hc_lowrank, hc_D, kQ4W4A4SplitK);
    } else {
        dim3 grid(hc_lowrank / 32, kQ4W4A4SplitK, (T + 31) / 32);
        qwen4_nvfp4_w4a4_splitk_kernel<32><<<grid, 64, 0, stream>>>(
            g_q4_w4a4_x_fp4, g_q4_w4a4_x_sc, w_down_fp4, w_down_sc, g_q4_w4a4_splitk,
            T, hc_lowrank, hc_D, kQ4W4A4SplitK);
    }
    float scale = (1.0f / 128.0f) / (float)hc_count;
    qwen4_w4a4_splitk_reduce_silu_kernel<<<T, hc_lowrank, 0, stream>>>(
        g_q4_w4a4_splitk, hc_down_out, T, hc_lowrank, kQ4W4A4SplitK, scale);
}

// Blackwell sm_100+ NVFP4 m16n8k64 TC fused HC up-proj + sigmoid mix + optional d_mixed MXFP8 quant
// Grid: (D / 64, (T + 31) / 32), Block: 128 threads (4 warps: 2 along T x 2 along D)
__global__ void __launch_bounds__(128, 4) qwen4_hc_up_mix_nvfp4_tc_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_sc,
    __nv_bfloat16* __restrict__ mixed_out,
    int T, int D,
    uint8_t* __restrict__ mxfp8_out,
    uint8_t* __restrict__ mxfp8_sc_out,
    const uint8_t* __restrict__ x_mxfp8,
    const uint8_t* __restrict__ x_mxfp8_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int d0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mat = lane >> 3;
    const int sub_r = lane & 7;
    const int wt = wid >> 1;      // 0..1 (16 tokens)
    const int wd = wid & 1;       // 0..1 (32 features = 4 x 8)
    const int m_off = wt * 16;
    const int n_off = wd * 32;

    alignas(16) __shared__ uint8_t  sm_A[32][128];   // 4,096 B: quantized hc_down[32, 256]
    alignas(16) __shared__ uint32_t sm_sfA[32][4];   //   512 B: scales for hc_down
    alignas(16) __shared__ uint8_t  sm_B[64][128];   // 8,192 B: w_up_fp4[64, 256] (reused for s_X & s_out)
    alignas(16) __shared__ uint32_t sm_sfB[64][4];   // 1,024 B: w_up_sc[64, 16]

    // 1. Quantize hc_down[t0..t0+31, 0..255] -> sm_A (XOR-swizzled) + sm_sfA (512 groups -> 4 per thread)
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int u = step * 128 + tid;
        int r = u >> 4;     // 0..31
        int grp = u & 15;   // 0..15 (16-elem group)
        int c16 = grp >> 1; // 0..7
        int half = grp & 1;
        int byte_off = ((c16 ^ (r & 7)) << 4) + (half << 3);
        if (t0 + r < T) {
            const uint4* row4 = reinterpret_cast<const uint4*>(hc_down + (size_t)(t0 + r) * 256 + (grp << 4));
            uint4 r0 = __ldg(&row4[0]);
            uint4 r1 = __ldg(&row4[1]);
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
                float s_real = q4_fp8_e4m3_to_f32(s_u8);
                if (s_real > 0.0f) inv_s = 1.0f / s_real;
            }
            reinterpret_cast<uint8_t*>(&sm_sfA[r][0])[grp] = s_u8;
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
            *reinterpret_cast<uint2*>(&sm_A[r][byte_off]) = make_uint2(w0, w1);
        } else {
            reinterpret_cast<uint8_t*>(&sm_sfA[r][0])[grp] = 0;
            *reinterpret_cast<uint2*>(&sm_A[r][byte_off]) = make_uint2(0u, 0u);
        }
    }

    float mix_acc[4][4] = {{0.f}};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t w_row_base = (size_t)s * D + d0;
        const uint8_t* w_fp4_s = w_up_fp4 + w_row_base * 128;
        const uint8_t* w_sc_s  = w_up_sc  + w_row_base * 16;

        // Load w_up_fp4[64, 128 B] (512 uint4s -> 4 per thread) + w_up_sc[64, 16 B] (64 uint4s)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int u = step * 128 + tid;
            int n = u >> 3;      // 0..63
            int c16 = u & 7;     // 0..7
            int c_swiz = (c16 ^ (n & 7)) << 4;
            q4_cp_async_cg_16(&sm_B[n][c_swiz], w_fp4_s + (size_t)n * 128 + (c16 << 4));
        }
        if (tid < 64) {
            q4_cp_async_cg_16(&sm_sfB[tid][0], w_sc_s + (size_t)tid * 16);
        }
        q4_cp_async_commit();
        q4_cp_async_wait<0>();
        __syncthreads();

        float up_acc[4][4] = {{0.f}};
        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            uint32_t sfa = sm_sfA[m_off + (t & 1) * 8 + g][k_step];
            uint32_t sfb = sm_sfB[n_off + t * 8 + g][k_step];

            uint32_t a0, a1, a2, a3;
            int ar = m_off + ((mat & 1) << 3) + sub_r;
            int ac16 = k_step * 2 + ((mat >= 2) ? 1 : 0);
            int ac_swiz = (ac16 ^ (ar & 7)) << 4;
            q4_ldmatrix_x4(a0, a1, a2, a3, &sm_A[ar][ac_swiz]);

            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            int br01 = n_off + (mat >> 1) * 8 + sub_r;
            int bc16 = k_step * 2 + (mat & 1);
            int bc01_swiz = (bc16 ^ (br01 & 7)) << 4;
            int br23 = br01 + 16;
            int bc23_swiz = (bc16 ^ (br23 & 7)) << 4;
            q4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_B[br01][bc01_swiz]);
            q4_ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_B[br23][bc23_swiz]);

            q4_mma_nvfp4_m16n8k64<0, 0>(up_acc[0][0], up_acc[0][1], up_acc[0][2], up_acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
            q4_mma_nvfp4_m16n8k64<0, 1>(up_acc[1][0], up_acc[1][1], up_acc[1][2], up_acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
            q4_mma_nvfp4_m16n8k64<0, 2>(up_acc[2][0], up_acc[2][1], up_acc[2][2], up_acc[2][3], a0, a1, a2, a3, b0_2, b1_2, sfa, sfb);
            q4_mma_nvfp4_m16n8k64<0, 3>(up_acc[3][0], up_acc[3][1], up_acc[3][2], up_acc[3][3], a0, a1, a2, a3, b0_3, b1_3, sfa, sfb);
        }
        __syncthreads();

        // Stage x_norm[t0..t0+31, s, d0..d0+63] into sm_B (either compressed MXFP8 = 2 KB or BF16 = 4 KB)
        if (x_mxfp8 && x_mxfp8_sc) {
            uint8_t* s_X8 = &sm_B[0][0]; // [32][64] = 2,048 B
            float* s_Xsc = reinterpret_cast<float*>(&sm_B[32][0]); // [32][2] = 256 B
            {
                int r = tid >> 2;  // 0..31
                int c16 = tid & 3; // 0..3 (16 bytes per thread -> 64 bytes/row)
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (t0 + r < T) {
                    xv = *reinterpret_cast<const uint4*>(x_mxfp8 + ((size_t)(t0 + r) * 4 + s) * D + d0 + c16 * 16);
                }
                *reinterpret_cast<uint4*>(s_X8 + r * 64 + c16 * 16) = xv;
            }
            if (tid < 64) {
                int r = tid >> 1;      // 0..31
                int sub = tid & 1;     // 0..1
                float sc_f = 0.0f;
                if (t0 + r < T) {
                    int grp = s * (D >> 5) + (d0 >> 5) + sub;
                    uint8_t u8 = x_mxfp8_sc[q4_mxfp8_swizzle_idx(t0 + r, grp, 4 * (D >> 5))];
                    uint32_t bits = (uint32_t)u8 << 23;
                    sc_f = __uint_as_float(bits);
                }
                s_Xsc[r * 2 + sub] = sc_f;
            }
            __syncthreads();

            int lr0 = m_off + g;
            int lr1 = lr0 + 8;
            int sub = wd; // wd==0 -> cols 0..31 (sub=0), wd==1 -> cols 32..63 (sub=1)
            float sc0 = s_Xsc[lr0 * 2 + sub];
            float sc1 = s_Xsc[lr1 * 2 + sub];
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                int lc0 = n_off + ci * 8 + t * 2;
                uint16_t raw0 = *reinterpret_cast<const uint16_t*>(s_X8 + lr0 * 64 + lc0);
                __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw0, __NV_E4M3);
                float2 xf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                mix_acc[ci][0] += q4_sigmoid(up_acc[ci][0] * kQ4Nvfp4InvScaleBoost) * (xf0.x * sc0);
                mix_acc[ci][1] += q4_sigmoid(up_acc[ci][1] * kQ4Nvfp4InvScaleBoost) * (xf0.y * sc0);

                uint16_t raw1 = *reinterpret_cast<const uint16_t*>(s_X8 + lr1 * 64 + lc0);
                __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw1, __NV_E4M3);
                float2 xf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                mix_acc[ci][2] += q4_sigmoid(up_acc[ci][2] * kQ4Nvfp4InvScaleBoost) * (xf1.x * sc1);
                mix_acc[ci][3] += q4_sigmoid(up_acc[ci][3] * kQ4Nvfp4InvScaleBoost) * (xf1.y * sc1);
            }
        } else {
            __nv_bfloat16* s_X = reinterpret_cast<__nv_bfloat16*>(&sm_B[0][0]);
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int u = step * 128 + tid;
                int r = u >> 3;
                int c8 = u & 7;
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (t0 + r < T) {
                    xv = *reinterpret_cast<const uint4*>(x_norm + ((size_t)(t0 + r) * 4 + s) * D + d0 + c8 * 8);
                }
                *reinterpret_cast<uint4*>(s_X + r * 64 + c8 * 8) = xv;
            }
            __syncthreads();

            int lr0 = m_off + g;
            int lr1 = lr0 + 8;
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                int lc0 = n_off + ci * 8 + t * 2;
                uint32_t xraw0 = *reinterpret_cast<const uint32_t*>(s_X + lr0 * 64 + lc0);
                float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw0));
                mix_acc[ci][0] += q4_sigmoid(up_acc[ci][0] * kQ4Nvfp4InvScaleBoost) * xf0.x;
                mix_acc[ci][1] += q4_sigmoid(up_acc[ci][1] * kQ4Nvfp4InvScaleBoost) * xf0.y;

                uint32_t xraw1 = *reinterpret_cast<const uint32_t*>(s_X + lr1 * 64 + lc0);
                float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw1));
                mix_acc[ci][2] += q4_sigmoid(up_acc[ci][2] * kQ4Nvfp4InvScaleBoost) * xf1.x;
                mix_acc[ci][3] += q4_sigmoid(up_acc[ci][3] * kQ4Nvfp4InvScaleBoost) * xf1.y;
            }
        }
        __syncthreads();
    }

    // Stage mixed_out[32][64] into sm_B (4,096 B)
    __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(&sm_B[0][0]);
    int lr0 = m_off + g;
    int lr1 = lr0 + 8;
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        int lc0 = n_off + ci * 8 + t * 2;
        *reinterpret_cast<__nv_bfloat162*>(s_out + lr0 * 64 + lc0) =
            __floats2bfloat162_rn(mix_acc[ci][0] * 0.25f, mix_acc[ci][1] * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(s_out + lr1 * 64 + lc0) =
            __floats2bfloat162_rn(mix_acc[ci][2] * 0.25f, mix_acc[ci][3] * 0.25f);
    }
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int u = step * 128 + tid;
        int r = u >> 3;
        int c8 = u & 7;
        if (t0 + r < T) {
            *reinterpret_cast<uint4*>(mixed_out + (size_t)(t0 + r) * D + d0 + c8 * 8) =
                *reinterpret_cast<const uint4*>(s_out + r * 64 + c8 * 8);
        }
    }

    // Optional fused MXFP8 quantization of d_mixed[t0..t0+31, d0..d0+63]
    if (mxfp8_out && mxfp8_sc_out) {
        const int T_pad = ((T + 15) / 16) * 16;
        const int r = tid >> 2;         // 0..31
        const int q = tid & 3;          // 0..3
        const int sub_grp = q >> 1;     // 0..1 (32-elem MXFP8 block)
        const int half = q & 1;         // 0..1 (16 elems per thread)
        const int c_start = sub_grp * 32 + half * 16;
        const int t_row = t0 + r;
        const int grp_idx = (d0 >> 5) + sub_grp;
        if (t_row < T) {
            const uint4* src4 = reinterpret_cast<const uint4*>(s_out + r * 64 + c_start);
            uint4 v0 = src4[0];
            uint4 v1 = src4[1];
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f[8];
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i]     = __bfloat1622float2(p0[i]);
                f[4 + i] = __bfloat1622float2(p1[i]);
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f[i].x), fabsf(f[i].y)),
                                         fmaxf(fabsf(f[4 + i].x), fabsf(f[4 + i].y))));
            }
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
            uint8_t s_u8 = 127u;
            float inv_s = 0.0f;
            q4_mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
            if (half == 0) {
                mxfp8_sc_out[q4_mxfp8_swizzle_idx(t_row, grp_idx, D >> 5)] = s_u8;
            }
            uint32_t out_w[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(
                    make_float2(f[2 * i].x * inv_s, f[2 * i].y * inv_s), __NV_SATFINITE, __NV_E4M3);
                uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(
                    make_float2(f[2 * i + 1].x * inv_s, f[2 * i + 1].y * inv_s), __NV_SATFINITE, __NV_E4M3);
                out_w[i] = lo | (hi << 16);
            }
            *reinterpret_cast<uint4*>(mxfp8_out + (size_t)t_row * D + d0 + c_start) =
                make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        } else if (t_row < T_pad) {
            if (half == 0) {
                mxfp8_sc_out[q4_mxfp8_swizzle_idx(t_row, grp_idx, D >> 5)] = 127u;
            }
            *reinterpret_cast<uint4*>(mxfp8_out + (size_t)t_row * D + d0 + c_start) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
#else
    (void)x_norm; (void)hc_down; (void)w_up_fp4; (void)w_up_sc; (void)mixed_out;
    (void)T; (void)D; (void)mxfp8_out; (void)mxfp8_sc_out; (void)x_mxfp8; (void)x_mxfp8_sc;
#endif
}

void launch_qwen4_hc_up_mix_nvfp4_tc(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* hc_down,
    const uint8_t* w_up_fp4, const uint8_t* w_up_sc,
    __nv_bfloat16* mixed_out, int T, int hc_count, int hc_lowrank, int D, cudaStream_t stream,
    uint8_t* mxfp8_out, uint8_t* mxfp8_sc_out,
    const uint8_t* x_mxfp8, const uint8_t* x_mxfp8_sc) {
    (void)hc_count; (void)hc_lowrank;
    dim3 grid(D / 64, (T + 31) / 32);
    qwen4_hc_up_mix_nvfp4_tc_kernel<<<grid, 128, 0, stream>>>(
        x_norm, hc_down, w_up_fp4, w_up_sc, mixed_out, T, D, mxfp8_out, mxfp8_sc_out, x_mxfp8, x_mxfp8_sc);
}

template <int BM>
__global__ void qwen4_moe_prefix_and_tiles_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ tiles,
    int32_t* __restrict__ tile_cnt,
    int E) {
    if (threadIdx.x != 0) return;
    int sum = 0;
    int nt = 0;
    for (int e = 0; e < E; ++e) {
        offsets[e] = sum;
        cursors[e] = sum;
        int c = counts[e];
        for (int off = 0; off < c; off += BM) {
            tiles[nt * 2 + 0] = e;
            tiles[nt * 2 + 1] = sum + off;
            ++nt;
        }
        sum += c;
    }
    offsets[E] = sum;
    tile_cnt[0] = nt;
}

__global__ void qwen4_moe_scatter_route_tc_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int TK, int K, int e_start, int e_count,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_wt) {
    int tk = blockIdx.x * blockDim.x + threadIdx.x;
    if (tk < TK) {
        int el = topk_ids[tk] - e_start;
        if (el >= 0 && el < e_count) {
            int pos = atomicAdd(&cursors[el], 1);
            sorted_tok[pos] = tk / K;
            sorted_wt[pos] = topk_weights[tk];
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(256, 2) qwen4_moe_nvfp4_gate_up_swiglu_quant_tc_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_scale,
    int D, int inter) {
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);
    int j_base = blockIdx.y * 64;
    if (j_base >= inter) return;
    int n_base = j_base * 2;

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
    const uint8_t* wg_exp = w_gate    + (int64_t)e * inter * K_bytes;
    const uint8_t* wu_exp = w_up      + (int64_t)e * inter * K_bytes;
    const uint8_t* sg_exp = w_gate_sc + (int64_t)e * inter * K_s;
    const uint8_t* su_exp = w_up_sc   + (int64_t)e * inter * K_s;
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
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
                q4_cp_async_cg_16(&sm_a[st][r][c4 << 4], x_fp4 + (int64_t)sm_tok[r] * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        // Interleave even rows = w_gate[j], odd rows = w_up[j] so gate & up land in the same thread's acc[0]/acc[1].
        #pragma unroll
        for (int idx = tid; idx < 128 * 4; idx += 256) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int j = j_base + (r >> 1);
            int bcol = k_byte + (c4 << 4);
            if (j < inter && bcol < K_bytes) {
                const uint8_t* w_src = (r & 1) ? wu_exp : wg_exp;
                q4_cp_async_cg_16(&sm_b[st][r][c4 << 4], w_src + (int64_t)j * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 7) == 0) && (k_s + 8 <= K_s)) {
            if (tid < 128) {
                if (tid < BM) {
                    if (tid < m_len) {
                        q4_cp_async_ca_8(&sm_sfa[st][tid][0], x_scale + (int64_t)sm_tok[tid] * K_s + k_s);
                    } else {
                        sm_sfa[st][tid][0] = 0u;
                        sm_sfa[st][tid][1] = 0u;
                    }
                }
            } else {
                int r = tid - 128;
                int j = j_base + (r >> 1);
                if (j < inter) {
                    const uint8_t* s_src = (r & 1) ? su_exp : sg_exp;
                    q4_cp_async_ca_8(&sm_sfb[st][r][0], s_src + (int64_t)j * K_s + k_s);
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
                    q4_cp_async_ca_4(&sm_sfa[st][r][ks_sub], x_scale + (int64_t)sm_tok[r] * K_s + scol);
                } else {
                    sm_sfa[st][r][ks_sub] = 0u;
                }
            }
            {
                int r = tid >> 1;
                int ks_sub = tid & 1;
                int j = j_base + (r >> 1);
                int scol = k_s + (ks_sub << 2);
                if (j < inter && scol < K_s) {
                    const uint8_t* s_src = (r & 1) ? su_exp : sg_exp;
                    q4_cp_async_ca_4(&sm_sfb[st][r][ks_sub], s_src + (int64_t)j * K_s + scol);
                } else {
                    sm_sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        q4_cp_async_commit();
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
            q4_cp_async_wait<1>();
        } else {
            q4_cp_async_wait<0>();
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
                q4_ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm_a[cur_st][ar][ac]);
            }
            #pragma unroll
            for (int ng = 0; ng < NI_TILES / 4; ++ng) {
                uint32_t sfb = sm_sfb[cur_st][n_off + ng * 32 + t * 8 + g][k_step];
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc = byte_off + ((mat & 1) << 4);
                q4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bc]);
                q4_ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bc]);

                q4_mma_nvfp4_m16n8k64<0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                            a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                            a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                            a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                            a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);

                q4_mma_nvfp4_m16n8k64<1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                            a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                            a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                            a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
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
            float s_real = q4_fp8_e4m3_to_f32(s_u8);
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
                float g0 = acc[mi][ni][0] * gs_g;
                float u0 = acc[mi][ni][1] * gs_u;
                y0[s] = (g0 / (1.0f + __expf(-g0))) * u0;

                float g8 = acc[mi][ni][2] * gs_g;
                float u8 = acc[mi][ni][3] * gs_u;
                y8[s] = (g8 / (1.0f + __expf(-g8))) * u8;
            }
            quant_store_16(r0, blk_j, y0[0], y0[1], y0[2], y0[3]);
            quant_store_16(r8, blk_j, y8[0], y8[1], y8[2], y8[3]);
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(256, 2) qwen4_moe_nvfp4_down_tc_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int inter) {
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
    const uint8_t* w_exp = w_down    + (int64_t)e * D * K_bytes;
    const uint8_t* s_exp = w_down_sc + (int64_t)e * D * K_s;
    float gscale = w_down_gs[e];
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
                q4_cp_async_cg_16(&sm.ab.a[st][r][c4 << 4], act_fp4 + (int64_t)(m_base + r) * K_bytes + bcol);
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
                q4_cp_async_cg_16(&sm.ab.b[st][r][c4 << 4], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (((K_s & 7) == 0) && (k_s + 8 <= K_s)) {
            if (tid < 128) {
                if (tid < BM) {
                    if (tid < m_len) {
                        q4_cp_async_ca_8(&sm.ab.sfa[st][tid][0], act_scale + (int64_t)(m_base + tid) * K_s + k_s);
                    } else {
                        sm.ab.sfa[st][tid][0] = 0u;
                        sm.ab.sfa[st][tid][1] = 0u;
                    }
                }
            } else {
                int r = tid - 128;
                int row = n_base + r;
                if (row < D) {
                    q4_cp_async_ca_8(&sm.ab.sfb[st][r][0], s_exp + (int64_t)row * K_s + k_s);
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
                    q4_cp_async_ca_4(&sm.ab.sfa[st][r][ks_sub], act_scale + (int64_t)(m_base + r) * K_s + scol);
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
                    q4_cp_async_ca_4(&sm.ab.sfb[st][r][ks_sub], s_exp + (int64_t)row * K_s + scol);
                } else {
                    sm.ab.sfb[st][r][ks_sub] = 0u;
                }
            }
        }
        q4_cp_async_commit();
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
            q4_cp_async_wait<1>();
        } else {
            q4_cp_async_wait<0>();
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
                q4_ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &sm.ab.a[cur_st][ar][ac]);
            }
            #pragma unroll
            for (int ng = 0; ng < NI_TILES / 4; ++ng) {
                uint32_t sfb = sm.ab.sfb[cur_st][n_off + ng * 32 + t * 8 + g][k_step];
                uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                int br01 = n_off + (ng * 4 + (mat >> 1)) * 8 + sub_r;
                int bc = byte_off + ((mat & 1) << 4);
                q4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.ab.b[cur_st][br01][bc]);
                q4_ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm.ab.b[cur_st][br01 + 16][bc]);

                q4_mma_nvfp4_m16n8k64<0, 0>(acc[0][ng * 4 + 0][0], acc[0][ng * 4 + 0][1], acc[0][ng * 4 + 0][2], acc[0][ng * 4 + 0][3],
                                            a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_0, b1_0, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 1>(acc[0][ng * 4 + 1][0], acc[0][ng * 4 + 1][1], acc[0][ng * 4 + 1][2], acc[0][ng * 4 + 1][3],
                                            a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_1, b1_1, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 2>(acc[0][ng * 4 + 2][0], acc[0][ng * 4 + 2][1], acc[0][ng * 4 + 2][2], acc[0][ng * 4 + 2][3],
                                            a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_2, b1_2, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<0, 3>(acc[0][ng * 4 + 3][0], acc[0][ng * 4 + 3][1], acc[0][ng * 4 + 3][2], acc[0][ng * 4 + 3][3],
                                            a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], b0_3, b1_3, sfa, sfb);

                q4_mma_nvfp4_m16n8k64<1, 0>(acc[1][ng * 4 + 0][0], acc[1][ng * 4 + 0][1], acc[1][ng * 4 + 0][2], acc[1][ng * 4 + 0][3],
                                            a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_0, b1_0, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<1, 1>(acc[1][ng * 4 + 1][0], acc[1][ng * 4 + 1][1], acc[1][ng * 4 + 1][2], acc[1][ng * 4 + 1][3],
                                            a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_1, b1_1, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<1, 2>(acc[1][ng * 4 + 2][0], acc[1][ng * 4 + 2][1], acc[1][ng * 4 + 2][2], acc[1][ng * 4 + 2][3],
                                            a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3], b0_2, b1_2, sfa, sfb);
                q4_mma_nvfp4_m16n8k64<1, 3>(acc[1][ng * 4 + 3][0], acc[1][ng * 4 + 3][1], acc[1][ng * 4 + 3][2], acc[1][ng * 4 + 3][3],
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
            q4_red_global_add_v4_bf16x2(out_bf16 + (int64_t)tok * D + out_col, v);
        }
    }
}

// Grouped W4A16 Hardware-FP4 MoE for batched decode (T = 16..96, D == 2048, inter == 512):
// Reads each active expert's NVFP4 weights ONCE for up to BM=8 tokens using sm_120a hardware cvt.rn.f16x2.e2m1x2,
// 100% lossless (no FP4 activation quantization), zero WMMA padding waste, zero d_x_sorted / d_down_sorted DRAM traffic!
template <int BM>
__global__ void __launch_bounds__(256, 2) qwen4_moe_nvfp4_gate_up_grouped_w4a16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_sorted,
    int inter) {
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);

    int tid = threadIdx.x; // 0..255 (8 warps)
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.y * 8 + wid;

    __shared__ int32_t sm_tok[BM];
    __shared__ __half2 s_x[BM][256]; // 512 halfs per token (1 chunk of D=2048) = 8 KB
    if (tid < m_len) sm_tok[tid] = sorted_tok[m_base + tid];
    __syncthreads();

    size_t e_w_off = ((size_t)e * inter + row) * 1024;
    size_t e_sc_off = ((size_t)e * inter + row) * 128;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w_gate + e_w_off);
    const uint8_t* wg_sc = w_gate_sc + e_sc_off;
    const uint2* wu2 = reinterpret_cast<const uint2*>(w_up + e_w_off);
    const uint8_t* wu_sc = w_up_sc + e_sc_off;

    float acc_g[BM];
    float acc_u[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    // 4 chunks of 512 elements along D=2048
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        int k8_base = ch * 64; // 64 uint4s = 512 BF16s
        // Load m_len * 64 uint4s across 256 threads
        int total_u4 = m_len * 64;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int m = idx >> 6;
            int c = idx & 63;
            const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)sm_tok[m] * 2048);
            uint4 xv = __ldg(&x4[k8_base + c]);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            s_x[m][c * 4 + 0] = q4_bf16x2_to_half2(xb[0]);
            s_x[m][c * 4 + 1] = q4_bf16x2_to_half2(xb[1]);
            s_x[m][c * 4 + 2] = q4_bf16x2_to_half2(xb[2]);
            s_x[m][c * 4 + 3] = q4_bf16x2_to_half2(xb[3]);
        }
        __syncthreads();

        if (row < inter) {
            int g = ch * 32 + lane;
            uint2 bg = __ldcs(&wg2[g]);
            uint2 bu = __ldcs(&wu2[g]);
            float sg = q4_fp8_e4m3_to_f32(__ldcs(&wg_sc[g]));
            float su = q4_fp8_e4m3_to_f32(__ldcs(&wu_sc[g]));
            __half2 hg[8], hu[8];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                hg[b]     = q4_e2m1x2_to_half2((bg.x >> (b * 8)) & 0xFFu);
                hg[4 + b] = q4_e2m1x2_to_half2((bg.y >> (b * 8)) & 0xFFu);
                hu[b]     = q4_e2m1x2_to_half2((bu.x >> (b * 8)) & 0xFFu);
                hu[4 + b] = q4_e2m1x2_to_half2((bu.y >> (b * 8)) & 0xFFu);
            }
            for (int m = 0; m < m_len; ++m) {
                const __half2* xh = &s_x[m][lane * 8];
                __half2 sg2 = __hmul2(hg[0], xh[0]);
                __half2 su2 = __hmul2(hu[0], xh[0]);
                #pragma unroll
                for (int b = 1; b < 8; ++b) {
                    sg2 = __hfma2(hg[b], xh[b], sg2);
                    su2 = __hfma2(hu[b], xh[b], su2);
                }
                float2 fg = __half22float2(sg2);
                float2 fu = __half22float2(su2);
                acc_g[m] = fmaf(fg.x + fg.y, sg, acc_g[m]);
                acc_u[m] = fmaf(fu.x + fu.y, su, acc_u[m]);
            }
        }
        __syncthreads();
    }

    if (row < inter) {
        float gs_g = w_gate_gs[e];
        float gs_u = w_up_gs[e];
        for (int m = 0; m < m_len; ++m) {
            float gv = q4_warp_sum(acc_g[m]) * gs_g;
            float uv = q4_warp_sum(acc_u[m]) * gs_u;
            if (lane == 0) {
                act_sorted[(size_t)(m_base + m) * inter + row] = __float2bfloat16(q4_silu(gv) * uv);
            }
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(256, 2) qwen4_moe_nvfp4_down_grouped_w4a16_kernel(
    const __nv_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ out,
    int D) {
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);

    int tid = threadIdx.x; // 0..255 (8 warps)
    int wid = tid >> 5;
    int lane = tid & 31;
    int d0 = blockIdx.y * 8;
    int d = d0 + wid;

    __shared__ int32_t sm_tok[BM];
    __shared__ float sm_wt[BM];
    __shared__ __half2 s_act[BM][256]; // BM * 512 half = 8 KB
    __shared__ __nv_bfloat16 sm_out[BM][8];
    if (tid < m_len) {
        sm_tok[tid] = sorted_tok[m_base + tid];
        sm_wt[tid] = sorted_wt[m_base + tid] * w_down_gs[e];
    }
    int total_u4 = m_len * 64;
    const uint4* act4 = reinterpret_cast<const uint4*>(act_sorted + (size_t)m_base * 512);
    for (int idx = tid; idx < total_u4; idx += 256) {
        int m = idx >> 6;
        int c = idx & 63;
        uint4 av = __ldg(&act4[idx]);
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
        s_act[m][c * 4 + 0] = q4_bf16x2_to_half2(ab[0]);
        s_act[m][c * 4 + 1] = q4_bf16x2_to_half2(ab[1]);
        s_act[m][c * 4 + 2] = q4_bf16x2_to_half2(ab[2]);
        s_act[m][c * 4 + 3] = q4_bf16x2_to_half2(ab[3]);
    }
    __syncthreads();

    if (d < D) {
        size_t e_w_off = ((size_t)e * D + d) * 256;
        size_t e_sc_off = ((size_t)e * D + d) * 32;
        uint2 bd = __ldcs(reinterpret_cast<const uint2*>(w_down + e_w_off) + lane);
        float sd = q4_fp8_e4m3_to_f32(__ldcs(&w_down_sc[e_sc_off + lane]));
        __half2 hd[8];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            hd[b]     = q4_e2m1x2_to_half2((bd.x >> (b * 8)) & 0xFFu);
            hd[4 + b] = q4_e2m1x2_to_half2((bd.y >> (b * 8)) & 0xFFu);
        }
        for (int m = 0; m < m_len; ++m) {
            const __half2* ah = &s_act[m][lane * 8];
            __half2 sd2 = __hmul2(hd[0], ah[0]);
            #pragma unroll
            for (int b = 1; b < 8; ++b) {
                sd2 = __hfma2(hd[b], ah[b], sd2);
            }
            float2 fd = __half22float2(sd2);
            float acc = q4_warp_sum((fd.x + fd.y) * sd);
            if (lane == 0) {
                sm_out[m][wid] = __float2bfloat16(acc * sm_wt[m]);
            }
        }
    }
    __syncthreads();
    if (tid < m_len && d0 + 7 < D) {
        uint4 v = *reinterpret_cast<const uint4*>(&sm_out[tid][0]);
        q4_red_global_add_v4_bf16x2(out + (size_t)sm_tok[tid] * D + d0, v);
    }
}

// Fast BM=16 Blackwell NVFP4 TC MoE kernels for batched decode (T <= 128, 128 threads = 4 warps along N, 4x fewer MMAs than BM=64!)
__global__ void __launch_bounds__(128, 3) qwen4_moe_nvfp4_gate_up_swiglu_quant_tc_bm16_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_scale,
    int D, int inter) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(16, m_end - m_base);
    int j_base = blockIdx.y * 64;
    if (j_base >= inter) return;
    int n_base = j_base * 2;

    __shared__ alignas(16) uint8_t sm_a[2][16][80];
    __shared__ alignas(16) uint8_t sm_b[2][128][80];
    __shared__ alignas(8) uint32_t sm_sfa[2][32][2];
    __shared__ alignas(8) uint32_t sm_sfb[2][128][2];
    __shared__ int32_t sm_tok[16];

    int tid = threadIdx.x; // 0..127 (4 warps along N, each warp owns 32 N rows = 16 gate + 16 up)
    if (tid < 16) sm_tok[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int n_off = wid * 32;

    int K_bytes = D >> 1;
    int K_s = D >> 4;
    const uint8_t* wg_exp = w_gate    + (int64_t)e * inter * K_bytes;
    const uint8_t* wu_exp = w_up      + (int64_t)e * inter * K_bytes;
    const uint8_t* sg_exp = w_gate_sc + (int64_t)e * inter * K_s;
    const uint8_t* su_exp = w_up_sc   + (int64_t)e * inter * K_s;
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    int inter_half = inter >> 1;
    int inter_s = inter >> 4;
    int num_k = (D + 127) >> 7;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        if (tid < 64) {
            int r = tid >> 2;
            int c4 = tid & 3;
            int bcol = k_byte + (c4 << 4);
            if (r < m_len && bcol < K_bytes) {
                q4_cp_async_cg_16(&sm_a[st][r][c4 << 4], x_fp4 + (int64_t)sm_tok[r] * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 128 * 4; idx += 128) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int j = j_base + (r >> 1);
            int bcol = k_byte + (c4 << 4);
            if (j < inter && bcol < K_bytes) {
                const uint8_t* w_src = (r & 1) ? wu_exp : wg_exp;
                q4_cp_async_cg_16(&sm_b[st][r][c4 << 4], w_src + (int64_t)j * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 32) {
            if (tid < m_len) {
                q4_cp_async_ca_8(&sm_sfa[st][tid][0], x_scale + (int64_t)sm_tok[tid] * K_s + k_s);
            } else {
                sm_sfa[st][tid][0] = 0u;
                sm_sfa[st][tid][1] = 0u;
            }
        }
        {
            int j = j_base + (tid >> 1);
            if (j < inter) {
                const uint8_t* s_src = (tid & 1) ? su_exp : sg_exp;
                q4_cp_async_ca_8(&sm_sfb[st][tid][0], s_src + (int64_t)j * K_s + k_s);
            } else {
                sm_sfb[st][tid][0] = 0u;
                sm_sfb[st][tid][1] = 0u;
            }
        }
        q4_cp_async_commit();
    };

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    issue_stage(0, 0, 0);
    int mat = lane >> 3;
    int sub_r = lane & 7;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            q4_cp_async_wait<1>();
        } else {
            q4_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa = sm_sfa[cur_st][t * 8 + g][k_step];
            uint32_t sfb = sm_sfb[cur_st][n_off + t * 8 + g][k_step];
            uint32_t a0, a1, a2, a3;
            int ar = ((mat & 1) << 3) + sub_r;
            int ac = byte_off + ((mat >= 2) ? 16 : 0);
            q4_ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur_st][ar][ac]);

            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            int br01 = n_off + (mat >> 1) * 8 + sub_r;
            int bc = byte_off + ((mat & 1) << 4);
            q4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b[cur_st][br01][bc]);
            q4_ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm_b[cur_st][br01 + 16][bc]);

            q4_mma_nvfp4_m16n8k64<0, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
            q4_mma_nvfp4_m16n8k64<0, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
            q4_mma_nvfp4_m16n8k64<0, 2>(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2, sfa, sfb);
            q4_mma_nvfp4_m16n8k64<0, 3>(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3, sfa, sfb);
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
            float s_real = q4_fp8_e4m3_to_f32(s_u8);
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
    float y0[4], y8[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float g0 = acc[s][0] * gs_g;
        float u0 = acc[s][1] * gs_u;
        y0[s] = (g0 / (1.0f + __expf(-g0))) * u0;
        float g8 = acc[s][2] * gs_g;
        float u8 = acc[s][3] * gs_u;
        y8[s] = (g8 / (1.0f + __expf(-g8))) * u8;
    }
    quant_store_16(g, blk_j, y0[0], y0[1], y0[2], y0[3]);
    quant_store_16(g + 8, blk_j, y8[0], y8[1], y8[2], y8[3]);
#else
    (void)x_fp4; (void)x_scale; (void)offsets; (void)sorted_tok; (void)tiles; (void)tile_cnt;
    (void)w_gate; (void)w_gate_sc; (void)w_gate_gs; (void)w_up; (void)w_up_sc; (void)w_up_gs;
    (void)act_fp4; (void)act_scale; (void)D; (void)inter;
#endif
}

__global__ void __launch_bounds__(128, 3) qwen4_moe_nvfp4_down_tc_bm16_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int inter) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    int tidx = blockIdx.y;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(16, m_end - m_base);
    int n_base = blockIdx.x * 128;
    if (n_base >= D) return;

    __shared__ union {
        struct {
            alignas(16) uint8_t a[2][16][80];
            alignas(16) uint8_t b[2][128][80];
            alignas(8) uint32_t sfa[2][32][2];
            alignas(8) uint32_t sfb[2][128][2];
        } ab;
        alignas(16) __nv_bfloat16 c[16][128];
    } sm;
    __shared__ int32_t sm_tok[16];
    __shared__ float sm_wt[16];

    int tid = threadIdx.x; // 0..127 (4 warps along N, 32 cols each -> 128 cols)
    if (tid < 16) {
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
    const uint8_t* w_exp = w_down    + (int64_t)e * D * K_bytes;
    const uint8_t* s_exp = w_down_sc + (int64_t)e * D * K_s;
    float gscale = w_down_gs[e];
    int num_k = (inter + 127) >> 7;
    int hw = tid >> 4; // 0..7
    int hl = tid & 15; // 0..15 -> 16 * 8 = 128 cols
    int out_col = n_base + hl * 8;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        if (tid < 64) {
            int r = tid >> 2;
            int c4 = tid & 3;
            int bcol = k_byte + (c4 << 4);
            if (r < m_len && bcol < K_bytes) {
                q4_cp_async_cg_16(&sm.ab.a[st][r][c4 << 4], act_fp4 + (int64_t)(m_base + r) * K_bytes + bcol);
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
                q4_cp_async_cg_16(&sm.ab.b[st][r][c4 << 4], w_exp + (int64_t)row * K_bytes + bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm.ab.b[st][r][c4 << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 32) {
            if (tid < m_len) {
                q4_cp_async_ca_8(&sm.ab.sfa[st][tid][0], act_scale + (int64_t)(m_base + tid) * K_s + k_s);
            } else {
                sm.ab.sfa[st][tid][0] = 0u;
                sm.ab.sfa[st][tid][1] = 0u;
            }
        }
        {
            int row = n_base + tid;
            if (row < D) {
                q4_cp_async_ca_8(&sm.ab.sfb[st][tid][0], s_exp + (int64_t)row * K_s + k_s);
            } else {
                sm.ab.sfb[st][tid][0] = 0u;
                sm.ab.sfb[st][tid][1] = 0u;
            }
        }
        q4_cp_async_commit();
    };

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    issue_stage(0, 0, 0);
    int mat = lane >> 3;
    int sub_r = lane & 7;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < num_k) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            q4_cp_async_wait<1>();
        } else {
            q4_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int byte_off = k_step * 32;
            uint32_t sfa = sm.ab.sfa[cur_st][t * 8 + g][k_step];
            uint32_t sfb = sm.ab.sfb[cur_st][n_off + t * 8 + g][k_step];
            uint32_t a0, a1, a2, a3;
            int ar = ((mat & 1) << 3) + sub_r;
            int ac = byte_off + ((mat >= 2) ? 16 : 0);
            q4_ldmatrix_x4(a0, a1, a2, a3, &sm.ab.a[cur_st][ar][ac]);

            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            int br01 = n_off + (mat >> 1) * 8 + sub_r;
            int bc = byte_off + ((mat & 1) << 4);
            q4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.ab.b[cur_st][br01][bc]);
            q4_ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &sm.ab.b[cur_st][br01 + 16][bc]);

            q4_mma_nvfp4_m16n8k64<0, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
            q4_mma_nvfp4_m16n8k64<0, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
            q4_mma_nvfp4_m16n8k64<0, 2>(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2, sfa, sfb);
            q4_mma_nvfp4_m16n8k64<0, 3>(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3, sfa, sfb);
        }
        __syncthreads();
    }

    float sc0 = gscale * sm_wt[g];
    float sc8 = gscale * sm_wt[g + 8];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int c = n_off + ni * 8 + t * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.c[g][c]) = __floats2bfloat162_rn(acc[ni][0] * sc0, acc[ni][1] * sc0);
        *reinterpret_cast<__nv_bfloat162*>(&sm.c[g + 8][c]) = __floats2bfloat162_rn(acc[ni][2] * sc8, acc[ni][3] * sc8);
    }
    __syncthreads();
    if (out_col + 7 < D) {
        for (int r = hw; r < m_len; r += 8) {
            int tok = sm_tok[r];
            uint4 v = *reinterpret_cast<const uint4*>(&sm.c[r][hl * 8]);
            q4_red_global_add_v4_bf16x2(out_bf16 + (int64_t)tok * D + out_col, v);
        }
    }
#else
    (void)act_fp4; (void)act_scale; (void)offsets; (void)sorted_tok; (void)sorted_wt;
    (void)tiles; (void)tile_cnt; (void)w_down; (void)w_down_sc; (void)w_down_gs;
    (void)out_bf16; (void)D; (void)inter;
#endif
}

static bool q4_supports_nvfp4_tc() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        int major = 0;
        cudaFuncAttributes attr{};
        bool ok = (cudaGetDevice(&dev) == cudaSuccess) &&
                  (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                  (major >= 10) &&
                  (cudaFuncGetAttributes(&attr, qwen4_moe_nvfp4_gate_up_swiglu_quant_tc_kernel<64>) == cudaSuccess) &&
                  (attr.binaryVersion >= 100);
        if (ok) {
            const char* env = std::getenv("WARPGRID_Q4_MOE_TC");
            if (env && std::strcmp(env, "0") == 0) ok = false;
        }
        if (ok) {
            cudaFuncSetAttribute(qwen4_moe_nvfp4_gate_up_swiglu_quant_tc_kernel<64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(qwen4_moe_nvfp4_down_tc_kernel<64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        cached = ok ? 1 : 0;
    }
    return cached == 1;
}

void launch_qwen4_moe_nvfp4_prefill(
    const __nv_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __nv_bfloat16* d_x_sorted, __nv_bfloat16* act_buf, __nv_bfloat16* d_down_sorted,
    __nv_bfloat16* out, int T, int E, int D, int inter, int K, cudaStream_t stream,
    int e_start, int e_count, bool use_nvfp4_tc) {
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    int TK = T * K;

    // Fast grouped W4A16 hardware-FP4 MoE (BM=8) for LOSSLESS batched decode T <= 96 (100% lossless, zero WMMA padding waste!)
    // For --fast-fp8 (use_nvfp4_tc), BM=16 hardware NVFP4 TC below is even faster!
    bool try_grouped_w4a16 = (!use_nvfp4_tc) && (D == 2048) && (inter == 512) && (T <= 96);
    if (try_grouped_w4a16) {
        constexpr int BM = 8;
        auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
        int max_tiles = (TK + BM - 1) / BM + e_count;
        size_t tok_bytes   = align256((size_t)TK * sizeof(int32_t));
        size_t wt_bytes    = align256((size_t)TK * sizeof(float));
        size_t tiles_bytes = align256((size_t)max_tiles * 2 * sizeof(int32_t));
        size_t meta_bytes  = tok_bytes + wt_bytes + tiles_bytes + sizeof(int32_t);
        size_t down_avail  = sizeof(__nv_bfloat16) * (size_t)TK * D;
        if (meta_bytes <= down_avail) {
            uint8_t* meta       = reinterpret_cast<uint8_t*>(d_down_sorted);
            int32_t* sorted_tok = reinterpret_cast<int32_t*>(meta);
            float*   sorted_wt  = reinterpret_cast<float*>(meta + tok_bytes);
            int32_t* tiles      = reinterpret_cast<int32_t*>(meta + tok_bytes + wt_bytes);
            int32_t* tile_cnt   = reinterpret_cast<int32_t*>(meta + tok_bytes + wt_bytes + tiles_bytes);

            cudaMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
            qwen4_moe_count_experts_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
                topk_ids, TK, e_start, e_count, d_exp_counts);
            qwen4_moe_prefix_and_tiles_kernel<BM><<<1, 1, 0, stream>>>(
                d_exp_counts, d_exp_offsets, d_exp_cursors, tiles, tile_cnt, e_count);
            qwen4_moe_scatter_route_tc_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, TK, K, e_start, e_count, d_exp_cursors, sorted_tok, sorted_wt);

            dim3 g1(max_tiles, inter / 8);
            qwen4_moe_nvfp4_gate_up_grouped_w4a16_kernel<BM><<<g1, 256, 0, stream>>>(
                x, d_exp_offsets, sorted_tok, tiles, tile_cnt,
                w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                act_buf, inter);

            cudaMemsetAsync(out, 0, sizeof(__nv_bfloat16) * (size_t)T * D, stream);
            dim3 g2(max_tiles, D / 8);
            qwen4_moe_nvfp4_down_grouped_w4a16_kernel<BM><<<g2, 256, 0, stream>>>(
                act_buf, d_exp_offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                w_down, w_down_sc, w_down_gs, out, D);
            return;
        }
    }

    if (use_nvfp4_tc && (D % 128 == 0) && (inter % 64 == 0) && q4_supports_nvfp4_tc()) {
        const bool use_bm16 = (T <= 128) && ((D >> 4) % 8 == 0) && ((inter >> 4) % 8 == 0);
        const int bm_val = use_bm16 ? 16 : 64;
        auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
        int max_tiles = (TK + bm_val - 1) / bm_val + e_count;

        size_t x_fp4_bytes   = align256((size_t)T * (D >> 1));
        size_t x_sc_bytes    = (size_t)T * (D >> 4);
        size_t act_fp4_bytes = align256((size_t)TK * (inter >> 1));
        size_t act_sc_bytes  = (size_t)TK * (inter >> 4);
        size_t tok_bytes     = align256((size_t)TK * sizeof(int32_t));
        size_t wt_bytes      = align256((size_t)TK * sizeof(float));
        size_t tiles_bytes   = align256((size_t)max_tiles * 2 * sizeof(int32_t));
        size_t meta_bytes    = tok_bytes + wt_bytes + tiles_bytes + sizeof(int32_t);

        size_t x_avail    = sizeof(__nv_bfloat16) * (size_t)TK * D;
        size_t act_avail  = sizeof(__nv_bfloat16) * (size_t)TK * inter;
        size_t down_avail = sizeof(__nv_bfloat16) * (size_t)TK * D;

        if (x_fp4_bytes + x_sc_bytes <= x_avail &&
            act_fp4_bytes + act_sc_bytes <= act_avail &&
            meta_bytes <= down_avail) {
            uint8_t* x_fp4   = reinterpret_cast<uint8_t*>(d_x_sorted);
            uint8_t* x_sc    = x_fp4 + x_fp4_bytes;
            uint8_t* act_fp4 = reinterpret_cast<uint8_t*>(act_buf);
            uint8_t* act_sc  = act_fp4 + act_fp4_bytes;
            uint8_t* meta    = reinterpret_cast<uint8_t*>(d_down_sorted);
            int32_t* sorted_tok = reinterpret_cast<int32_t*>(meta);
            float*   sorted_wt  = reinterpret_cast<float*>(meta + tok_bytes);
            int32_t* tiles      = reinterpret_cast<int32_t*>(meta + tok_bytes + wt_bytes);
            int32_t* tile_cnt   = reinterpret_cast<int32_t*>(meta + tok_bytes + wt_bytes + tiles_bytes);

            cudaMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
            qwen4_moe_count_experts_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
                topk_ids, TK, e_start, e_count, d_exp_counts);
            if (use_bm16) {
                qwen4_moe_prefix_and_tiles_kernel<16><<<1, 1, 0, stream>>>(
                    d_exp_counts, d_exp_offsets, d_exp_cursors, tiles, tile_cnt, e_count);
            } else {
                qwen4_moe_prefix_and_tiles_kernel<64><<<1, 1, 0, stream>>>(
                    d_exp_counts, d_exp_offsets, d_exp_cursors, tiles, tile_cnt, e_count);
            }
            qwen4_moe_scatter_route_tc_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, TK, K, e_start, e_count, d_exp_cursors, sorted_tok, sorted_wt);

            int K_s = D >> 4;
            dim3 q_grid((K_s + 127) / 128, T);
            qwen4_quantize_bf16_to_nvfp4_rowwise_kernel<<<q_grid, 128, 0, stream>>>(x, x_fp4, x_sc, T, D);

            dim3 g1(max_tiles, inter / 64);
            if (use_bm16) {
                qwen4_moe_nvfp4_gate_up_swiglu_quant_tc_bm16_kernel<<<g1, 128, 0, stream>>>(
                    x_fp4, x_sc, d_exp_offsets, sorted_tok, tiles, tile_cnt,
                    w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                    act_fp4, act_sc, D, inter);
            } else {
                qwen4_moe_nvfp4_gate_up_swiglu_quant_tc_kernel<64><<<g1, 256, 0, stream>>>(
                    x_fp4, x_sc, d_exp_offsets, sorted_tok, tiles, tile_cnt,
                    w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                    act_fp4, act_sc, D, inter);
            }

            cudaMemsetAsync(out, 0, sizeof(__nv_bfloat16) * (size_t)T * D, stream);
            dim3 g2(D / 128, max_tiles);
            if (use_bm16) {
                qwen4_moe_nvfp4_down_tc_bm16_kernel<<<g2, 128, 0, stream>>>(
                    act_fp4, act_sc, d_exp_offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                    w_down, w_down_sc, w_down_gs, out, D, inter);
            } else {
                qwen4_moe_nvfp4_down_tc_kernel<64><<<g2, 256, 0, stream>>>(
                    act_fp4, act_sc, d_exp_offsets, sorted_tok, sorted_wt, tiles, tile_cnt,
                    w_down, w_down_sc, w_down_gs, out, D, inter);
            }
            return;
        }
    }

    cudaMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
    qwen4_moe_count_experts_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(topk_ids, TK, e_start, e_count, d_exp_counts);
    qwen4_moe_prefix_sum_kernel<<<1, 1, 0, stream>>>(d_exp_counts, d_exp_offsets, d_exp_cursors, e_count);
    qwen4_moe_scatter_route_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
        topk_ids, TK, e_start, e_count, d_exp_cursors, d_sorted_tk, d_tk_to_sorted);
    qwen4_moe_gather_x_kernel<<<TK, 256, 0, stream>>>(x, d_sorted_tk, d_exp_offsets, e_count, d_x_sorted, D, K);

    dim3 g1(inter / 32, e_count);
    qwen4_moe_nvfp4_gate_up_wmma_kernel<<<g1, 128, 0, stream>>>(
        d_x_sorted, d_exp_offsets,
        w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
        act_buf, D, inter);

    dim3 g2(D / 64, e_count);
    qwen4_moe_nvfp4_down_wmma_kernel<<<g2, 128, 0, stream>>>(
        act_buf, d_exp_offsets, w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);

    dim3 g3(T, (D + 255) / 256);
    qwen4_moe_scatter_add_kernel<<<g3, 256, 0, stream>>>(
        d_down_sorted, d_tk_to_sorted, topk_weights, out, T, D, K);
}

__device__ __forceinline__ __half2 q4_fp8x2_to_half2(uint16_t packed2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(packed2, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&raw);
#else
    float a = q4_fp8_e4m3_to_f32(static_cast<uint8_t>(packed2 & 0xFFu));
    float b = q4_fp8_e4m3_to_f32(static_cast<uint8_t>(packed2 >> 8));
    return __floats2half2_rn(a, b);
#endif
}

__device__ __forceinline__ float q4_fp8_dot16_bf2_f32(uint4 w16, const __nv_bfloat162* x8) {
    const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = words[i];
        float2 w0 = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(u & 0xFFFFu)));
        float2 w1 = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(u >> 16)));
        float2 x0 = __bfloat1622float2(x8[i * 2 + 0]);
        float2 x1 = __bfloat1622float2(x8[i * 2 + 1]);
        sum = fmaf(w0.x, x0.x, sum);
        sum = fmaf(w0.y, x0.y, sum);
        sum = fmaf(w1.x, x1.x, sum);
        sum = fmaf(w1.y, x1.y, sum);
    }
    return sum;
}

__device__ __forceinline__ void q4_unpack_16_fp8_to_bf16_vec(uint4 w16, __nv_bfloat16* dst) {
    const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
    uint4 out0, out1;
    __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = words[i];
        float2 f0 = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(u & 0xFFFFu)));
        float2 f1 = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(u >> 16)));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
        if (i < 2) {
            o0[i * 2 + 0] = b0;
            o0[i * 2 + 1] = b1;
        } else {
            o1[(i - 2) * 2 + 0] = b0;
            o1[(i - 2) * 2 + 1] = b1;
        }
    }
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = out0;
    dst4[1] = out1;
}

template <bool USE_LDG>
__global__ void qwen4_moe_fp8_b128_gate_up_smallt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const float* __restrict__ w_gate_sc,
    const uint8_t* __restrict__ w_up,   const float* __restrict__ w_up_sc,
    __nv_bfloat16* __restrict__ act_buf,
    int inter, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk >> 3;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.y * 8 + wid;

    __shared__ __nv_bfloat162 s_x[1024];
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)t * 2048);
    {
        uint4* s_x4 = reinterpret_cast<uint4*>(s_x);
        s_x4[tid] = __ldg(&x4[tid]);
    }
    __syncthreads();
    if (row >= inter) return;

    const size_t row_off = ((size_t)e * inter + row) * 2048u;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + row_off);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w_up + row_off);
    const int rb = row >> 7;
    const int inter_blk = (inter + 127) >> 7;
    const size_t sc_base = ((size_t)e * inter_blk + rb) * 16u;
    const float* sc_g = w_gate_sc + sc_base;
    const float* sc_u = w_up_sc + sc_base;

    uint4 bg[4], bu[4];
    float sg[4], su[4];
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int col16 = iter * 32 + lane;
        int cb = col16 >> 3;
        bg[iter] = USE_LDG ? __ldg(&wg4[col16]) : __ldcs(&wg4[col16]);
        bu[iter] = USE_LDG ? __ldg(&wu4[col16]) : __ldcs(&wu4[col16]);
        sg[iter] = __ldg(&sc_g[cb]);
        su[iter] = __ldg(&sc_u[cb]);
    }

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int col16 = iter * 32 + lane;
        const __nv_bfloat162* xp = &s_x[col16 * 8];
        acc_g = fmaf(q4_fp8_dot16_bf2_f32(bg[iter], xp), sg[iter], acc_g);
        acc_u = fmaf(q4_fp8_dot16_bf2_f32(bu[iter], xp), su[iter], acc_u);
    }
    acc_g = q4_warp_sum(acc_g);
    acc_u = q4_warp_sum(acc_u);
    if (lane == 0) {
        act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(acc_g) * acc_u);
    }
}

template <bool USE_LDG>
__global__ void qwen4_moe_fp8_b128_down_smallt_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const float* __restrict__ w_down_sc,
    __nv_bfloat16* __restrict__ out,
    int D, int e_start, int e_count) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int d = blockIdx.y * 8 + wid;

    __shared__ __nv_bfloat162 s_act[8][256];
    __shared__ int s_e[8];
    __shared__ float s_w[8];

    if (tid < 8) {
        int tk = t * 8 + tid;
        int e = topk_ids[tk] - e_start;
        s_e[tid] = (e >= 0 && e < e_count) ? e : -1;
        s_w[tid] = topk_weights[tk];
    }
    const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)(t * 8) * 512u);
    uint4* s_act4 = reinterpret_cast<uint4*>(s_act);
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int idx = step * 256 + tid;
        s_act4[idx] = __ldg(&a4[idx]);
    }
    __syncthreads();
    if (d >= D) return;

    const int db = d >> 7;
    const int d_blk = (D + 127) >> 7;
    const int cb = lane >> 3;

    uint4 bd[8];
    float sd[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int e = s_e[k];
        if (e >= 0) {
            const uint4* wd4 = reinterpret_cast<const uint4*>(w_down + ((size_t)e * D + d) * 512u);
            bd[k] = USE_LDG ? __ldg(&wd4[lane]) : __ldcs(&wd4[lane]);
            sd[k] = __ldg(&w_down_sc[((size_t)e * d_blk + db) * 4u + cb]) * s_w[k];
        }
    }

    float lane_total = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (s_e[k] >= 0) {
            lane_total = fmaf(q4_fp8_dot16_bf2_f32(bd[k], &s_act[k][lane * 8]), sd[k], lane_total);
        }
    }
    float total = q4_warp_sum(lane_total);
    if (lane == 0) {
        out[(size_t)t * D + d] = __float2bfloat16(total);
    }
}

template <bool USE_LDG>
__global__ void qwen4_moe_fp8_b128_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const float* __restrict__ w_gate_sc,
    const uint8_t* __restrict__ w_up,   const float* __restrict__ w_up_sc,
    __nv_bfloat16* __restrict__ act_buf,
    int D, int inter, int K, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk / K;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + wid;
    if (row >= inter) return;

    const __nv_bfloat16* x_row = x + (size_t)t * D;
    const size_t row_off = ((size_t)e * inter + row) * (size_t)D;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + row_off);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w_up + row_off);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
    const int d_blk = (D + 127) >> 7;
    const int inter_blk = (inter + 127) >> 7;
    const size_t sc_base = ((size_t)e * inter_blk + (row >> 7)) * (size_t)d_blk;
    const float* sc_g = w_gate_sc + sc_base;
    const float* sc_u = w_up_sc + sc_base;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    const int n_col16 = D >> 4;
    for (int col16 = lane; col16 < n_col16; col16 += 32) {
        int cb = col16 >> 3;
        uint4 bg = USE_LDG ? __ldg(&wg4[col16]) : __ldcs(&wg4[col16]);
        uint4 bu = USE_LDG ? __ldg(&wu4[col16]) : __ldcs(&wu4[col16]);
        uint4 xv0 = __ldg(&x4[col16 * 2]);
        uint4 xv1 = __ldg(&x4[col16 * 2 + 1]);
        __nv_bfloat162 xb[8];
        memcpy(&xb[0], &xv0, sizeof(uint4));
        memcpy(&xb[4], &xv1, sizeof(uint4));
        acc_g = fmaf(q4_fp8_dot16_bf2_f32(bg, xb), __ldg(&sc_g[cb]), acc_g);
        acc_u = fmaf(q4_fp8_dot16_bf2_f32(bu, xb), __ldg(&sc_u[cb]), acc_u);
    }
    acc_g = q4_warp_sum(acc_g);
    acc_u = q4_warp_sum(acc_u);
    if (lane == 0) {
        act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(acc_g) * acc_u);
    }
}

template <bool USE_LDG>
__global__ void qwen4_moe_fp8_b128_down_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const float* __restrict__ w_down_sc,
    __nv_bfloat16* __restrict__ out,
    int D, int inter, int K, int e_start, int e_count) {
    int t = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + wid;
    if (d >= D) return;

    const int d_blk = (D + 127) >> 7;
    const int inter_blk = (inter + 127) >> 7;
    const int db = d >> 7;
    const int n_col16 = inter >> 4;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int e = topk_ids[tk] - e_start;
        if (e < 0 || e >= e_count) continue;
        float rw = topk_weights[tk];
        const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)tk * inter);
        const uint4* wd4 = reinterpret_cast<const uint4*>(w_down + ((size_t)e * D + d) * (size_t)inter);
        const float* sc_d = w_down_sc + ((size_t)e * d_blk + db) * (size_t)inter_blk;

        float acc = 0.0f;
        for (int col16 = lane; col16 < n_col16; col16 += 32) {
            int cb = col16 >> 3;
            uint4 bd = USE_LDG ? __ldg(&wd4[col16]) : __ldcs(&wd4[col16]);
            uint4 av0 = __ldg(&a4[col16 * 2]);
            uint4 av1 = __ldg(&a4[col16 * 2 + 1]);
            __nv_bfloat162 ab[8];
            memcpy(&ab[0], &av0, sizeof(uint4));
            memcpy(&ab[4], &av1, sizeof(uint4));
            acc = fmaf(q4_fp8_dot16_bf2_f32(bd, ab), __ldg(&sc_d[cb]), acc);
        }
        total += q4_warp_sum(acc) * rw;
    }
    if (lane == 0) {
        out[(size_t)t * D + d] = __float2bfloat16(total);
    }
}

void launch_qwen4_moe_fp8_b128(
    const __nv_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    __nv_bfloat16* act_buf, __nv_bfloat16* out,
    int T, int D, int inter, int K, cudaStream_t stream,
    int e_start, int e_count) {
    if (T <= 0) return;
    if (e_count < 0) e_count = 256;
    if (T >= 1 && T <= 15 && D == 2048 && inter == 512 && K == 8) {
        dim3 g1s(T * K, (inter + 7) / 8);
        dim3 g2s(T, (D + 7) / 8);
        if (T >= 4) {
            qwen4_moe_fp8_b128_gate_up_smallt_kernel<true><<<g1s, 256, 0, stream>>>(
                x, topk_ids, w_gate, w_gate_sc, w_up, w_up_sc, act_buf, inter, e_start, e_count);
            qwen4_moe_fp8_b128_down_smallt_kernel<true><<<g2s, 256, 0, stream>>>(
                act_buf, topk_ids, topk_weights, w_down, w_down_sc, out, D, e_start, e_count);
        } else {
            qwen4_moe_fp8_b128_gate_up_smallt_kernel<false><<<g1s, 256, 0, stream>>>(
                x, topk_ids, w_gate, w_gate_sc, w_up, w_up_sc, act_buf, inter, e_start, e_count);
            qwen4_moe_fp8_b128_down_smallt_kernel<false><<<g2s, 256, 0, stream>>>(
                act_buf, topk_ids, topk_weights, w_down, w_down_sc, out, D, e_start, e_count);
        }
        return;
    }
    dim3 g1(T * K, (inter + 3) / 4);
    dim3 g2(T, (D + 3) / 4);
    if (T >= 4) {
        qwen4_moe_fp8_b128_gate_up_kernel<true><<<g1, 128, 0, stream>>>(
            x, topk_ids, w_gate, w_gate_sc, w_up, w_up_sc, act_buf, D, inter, K, e_start, e_count);
        qwen4_moe_fp8_b128_down_kernel<true><<<g2, 128, 0, stream>>>(
            act_buf, topk_ids, topk_weights, w_down, w_down_sc, out, D, inter, K, e_start, e_count);
    } else {
        qwen4_moe_fp8_b128_gate_up_kernel<false><<<g1, 128, 0, stream>>>(
            x, topk_ids, w_gate, w_gate_sc, w_up, w_up_sc, act_buf, D, inter, K, e_start, e_count);
        qwen4_moe_fp8_b128_down_kernel<false><<<g2, 128, 0, stream>>>(
            act_buf, topk_ids, topk_weights, w_down, w_down_sc, out, D, inter, K, e_start, e_count);
    }
}

__global__ void qwen4_moe_fp8_b128_gate_up_wmma_kernel(
    const __nv_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const float* __restrict__ w_gate_sc,
    const uint8_t* __restrict__ w_up,   const float* __restrict__ w_up_sc,
    __nv_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int row0 = blockIdx.x * 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ union {
        struct {
            __nv_bfloat16 s_A[4][64 * 16];
            __nv_bfloat16 s_Wg[4][32 * 16];
            __nv_bfloat16 s_Wu[4][32 * 16];
        } k;
        float s_out[4][256];
    } smem;

    const int d_blk = (D + 127) >> 7;
    const int inter_blk = (inter + 127) >> 7;
    const int rb = row0 >> 7;
    const float* sc_g = w_gate_sc + ((size_t)e * inter_blk + rb) * (size_t)d_blk;
    const float* sc_u = w_up_sc + ((size_t)e * inter_blk + rb) * (size_t)d_blk;
    int r_w = tid >> 2;
    int kh_w = tid & 3;
    int row_w = row0 + r_w;
    size_t row_w_base = ((size_t)e * inter + row_w) * (size_t)D;

    for (int m0 = 0; m0 < cnt; m0 += 64) {
        int m_rem = min(64, cnt - m0);
        int n_mtiles = (m_rem + 15) >> 4;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(acc[mt], 0.0f);

        for (int kb = 0; kb < D; kb += 128) {
            float sc = (wid < 2) ? __ldg(&sc_g[kb >> 7]) : __ldg(&sc_u[kb >> 7]);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> k_acc[4];
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(k_acc[mt], 0.0f);

            #pragma unroll
            for (int half_blk = 0; half_blk < 2; ++half_blk) {
                int k0 = kb + half_blk * 64;
                if (k0 >= D) break;
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    int u = step * 128 + tid;
                    int m = u >> 3;
                    int k8 = u & 7;
                    int kh = k8 >> 1;
                    int half = k8 & 1;
                    uint4* dst4 = reinterpret_cast<uint4*>(smem.k.s_A[kh] + m * 16 + half * 8);
                    if (m < m_rem) {
                        *dst4 = *reinterpret_cast<const uint4*>(
                            x_sorted + (size_t)(start + m0 + m) * D + k0 + k8 * 8);
                    } else {
                        *dst4 = make_uint4(0, 0, 0, 0);
                    }
                }
                {
                    uint4 pg = *reinterpret_cast<const uint4*>(w_gate + row_w_base + (size_t)(k0 + kh_w * 16));
                    uint4 pu = *reinterpret_cast<const uint4*>(w_up + row_w_base + (size_t)(k0 + kh_w * 16));
                    q4_unpack_16_fp8_to_bf16_vec(pg, smem.k.s_Wg[kh_w] + r_w * 16);
                    q4_unpack_16_fp8_to_bf16_vec(pu, smem.k.s_Wu[kh_w] + r_w * 16);
                }
                __syncthreads();

                #pragma unroll
                for (int kh = 0; kh < 4; ++kh) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                    const __nv_bfloat16* w_ptr = ((wid < 2) ? smem.k.s_Wg[kh] : smem.k.s_Wu[kh]) + (wid & 1) * 256;
                    wmma::load_matrix_sync(b_frag, w_ptr, 16);
                    #pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (mt < n_mtiles) {
                            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                            wmma::load_matrix_sync(a_frag, smem.k.s_A[kh] + mt * 256, 16);
                            wmma::mma_sync(k_acc[mt], a_frag, b_frag, k_acc[mt]);
                        }
                    }
                }
                __syncthreads();
            }

            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < n_mtiles) {
                    #pragma unroll
                    for (int i = 0; i < acc[mt].num_elements; ++i) {
                        acc[mt].x[i] = fmaf(k_acc[mt].x[i], sc, acc[mt].x[i]);
                    }
                }
            }
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < n_mtiles) {
                int mv = min(16, m_rem - mt * 16);
                wmma::store_matrix_sync(smem.s_out[wid], acc[mt], 16, wmma::mem_row_major);
                __syncthreads();
                for (int idx = tid; idx < mv * 32; idx += 128) {
                    int m = idx >> 5;
                    int r = idx & 31;
                    int sub = r >> 4;
                    int rr = r & 15;
                    float gv = smem.s_out[sub][m * 16 + rr];
                    float uv = smem.s_out[2 + sub][m * 16 + rr];
                    act_sorted[(size_t)(start + m0 + mt * 16 + m) * inter + row0 + r] = __float2bfloat16(q4_silu(gv) * uv);
                }
                __syncthreads();
            }
        }
    }
}

__global__ void qwen4_moe_fp8_b128_down_wmma_kernel(
    const __nv_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const float* __restrict__ w_down_sc,
    __nv_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int d0 = blockIdx.x * 64;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ union {
        struct {
            __nv_bfloat16 s_A[4][64 * 16];
            __nv_bfloat16 s_Wd[4][64 * 16];
        } k;
        float s_out[4][256];
    } smem;

    const int d_blk = (D + 127) >> 7;
    const int inter_blk = (inter + 127) >> 7;
    const int db = d0 >> 7;
    const float* sc_d = w_down_sc + ((size_t)e * d_blk + db) * (size_t)inter_blk;
    int r_sub = tid >> 2;
    int kh_w = tid & 3;

    for (int m0 = 0; m0 < cnt; m0 += 64) {
        int m_rem = min(64, cnt - m0);
        int n_mtiles = (m_rem + 15) >> 4;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(acc[mt], 0.0f);

        for (int kb = 0; kb < inter; kb += 128) {
            float sd = __ldg(&sc_d[kb >> 7]);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> k_acc[4];
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(k_acc[mt], 0.0f);

            #pragma unroll
            for (int half_blk = 0; half_blk < 2; ++half_blk) {
                int k0 = kb + half_blk * 64;
                if (k0 >= inter) break;
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    int u = step * 128 + tid;
                    int m = u >> 3;
                    int k8 = u & 7;
                    int kh = k8 >> 1;
                    int half = k8 & 1;
                    uint4* dst4 = reinterpret_cast<uint4*>(smem.k.s_A[kh] + m * 16 + half * 8);
                    if (m < m_rem) {
                        *dst4 = *reinterpret_cast<const uint4*>(
                            act_sorted + (size_t)(start + m0 + m) * inter + k0 + k8 * 8);
                    } else {
                        *dst4 = make_uint4(0, 0, 0, 0);
                    }
                }
                #pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    int r = rb * 32 + r_sub;
                    int d = d0 + r;
                    uint4 packed = *reinterpret_cast<const uint4*>(
                        w_down + ((size_t)e * D + d) * (size_t)inter + (size_t)(k0 + kh_w * 16));
                    q4_unpack_16_fp8_to_bf16_vec(packed, smem.k.s_Wd[kh_w] + r * 16);
                }
                __syncthreads();

                #pragma unroll
                for (int kh = 0; kh < 4; ++kh) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                    wmma::load_matrix_sync(b_frag, smem.k.s_Wd[kh] + wid * 256, 16);
                    #pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (mt < n_mtiles) {
                            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                            wmma::load_matrix_sync(a_frag, smem.k.s_A[kh] + mt * 256, 16);
                            wmma::mma_sync(k_acc[mt], a_frag, b_frag, k_acc[mt]);
                        }
                    }
                }
                __syncthreads();
            }

            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < n_mtiles) {
                    #pragma unroll
                    for (int i = 0; i < acc[mt].num_elements; ++i) {
                        acc[mt].x[i] = fmaf(k_acc[mt].x[i], sd, acc[mt].x[i]);
                    }
                }
            }
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < n_mtiles) {
                int mv = min(16, m_rem - mt * 16);
                wmma::store_matrix_sync(smem.s_out[wid], acc[mt], 16, wmma::mem_row_major);
                __syncthreads();
                for (int idx = tid; idx < mv * 64; idx += 128) {
                    int m = idx >> 6;
                    int r = idx & 63;
                    int sub = r >> 4;
                    int rr = r & 15;
                    down_sorted[(size_t)(start + m0 + mt * 16 + m) * D + d0 + r] =
                        __float2bfloat16(smem.s_out[sub][m * 16 + rr]);
                }
                __syncthreads();
            }
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(256, 2) qwen4_moe_fp8_b128_gate_up_grouped_w8a16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w_gate, const float* __restrict__ w_gate_sc,
    const uint8_t* __restrict__ w_up,   const float* __restrict__ w_up_sc,
    __nv_bfloat16* __restrict__ act_sorted,
    int inter, int K) {
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.y * 8 + wid;

    __shared__ int32_t sm_tok[BM];
    __shared__ __nv_bfloat162 s_x[BM][256];
    if (tid < m_len) sm_tok[tid] = sorted_tk[m_base + tid] / K;
    __syncthreads();

    const size_t row_off = ((size_t)e * inter + row) * 2048u;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + row_off);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w_up + row_off);
    const int inter_blk = (inter + 127) >> 7;
    const size_t sc_base = ((size_t)e * inter_blk + (row >> 7)) * 16u;
    const float* sc_g = w_gate_sc + sc_base;
    const float* sc_u = w_up_sc + sc_base;

    float acc_g[BM];
    float acc_u[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        int k8_base = ch * 64;
        int total_u4 = m_len * 64;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int m = idx >> 6;
            int c = idx & 63;
            const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)sm_tok[m] * 2048u);
            reinterpret_cast<uint4*>(s_x[m])[c] = __ldg(&x4[k8_base + c]);
        }
        __syncthreads();

        if (row < inter) {
            int col16 = ch * 32 + lane;
            int cb = col16 >> 3;
            uint4 bg = __ldcs(&wg4[col16]);
            uint4 bu = __ldcs(&wu4[col16]);
            float sg = __ldg(&sc_g[cb]);
            float su = __ldg(&sc_u[cb]);
            float2 fg[8], fu[8];
            const uint32_t g_words[4] = {bg.x, bg.y, bg.z, bg.w};
            const uint32_t u_words[4] = {bu.x, bu.y, bu.z, bu.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                fg[i * 2 + 0] = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(g_words[i] & 0xFFFFu)));
                fg[i * 2 + 1] = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(g_words[i] >> 16)));
                fu[i * 2 + 0] = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(u_words[i] & 0xFFFFu)));
                fu[i * 2 + 1] = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(u_words[i] >> 16)));
            }
            for (int m = 0; m < m_len; ++m) {
                const __nv_bfloat162* xp = &s_x[m][lane * 8];
                float pg = 0.0f;
                float pu = 0.0f;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    float2 xf = __bfloat1622float2(xp[b]);
                    pg = fmaf(fg[b].x, xf.x, pg);
                    pg = fmaf(fg[b].y, xf.y, pg);
                    pu = fmaf(fu[b].x, xf.x, pu);
                    pu = fmaf(fu[b].y, xf.y, pu);
                }
                acc_g[m] = fmaf(pg, sg, acc_g[m]);
                acc_u[m] = fmaf(pu, su, acc_u[m]);
            }
        }
        __syncthreads();
    }

    if (row < inter) {
        for (int m = 0; m < m_len; ++m) {
            float gv = q4_warp_sum(acc_g[m]);
            float uv = q4_warp_sum(acc_u[m]);
            if (lane == 0) {
                act_sorted[(size_t)(m_base + m) * inter + row] = __float2bfloat16(q4_silu(gv) * uv);
            }
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(256, 2) qwen4_moe_fp8_b128_down_grouped_w8a16_kernel(
    const __nv_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ w_down, const float* __restrict__ w_down_sc,
    __nv_bfloat16* __restrict__ down_sorted,
    int D) {
    int tidx = blockIdx.x;
    if (tidx >= tile_cnt[0]) return;
    int e = tiles[tidx * 2 + 0];
    int m_base = tiles[tidx * 2 + 1];
    int m_end = offsets[e + 1];
    int m_len = min(BM, m_end - m_base);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int d = blockIdx.y * 8 + wid;

    __shared__ __nv_bfloat162 s_act[BM][256];
    int total_u4 = m_len * 64;
    const uint4* act4 = reinterpret_cast<const uint4*>(act_sorted + (size_t)m_base * 512u);
    for (int idx = tid; idx < total_u4; idx += 256) {
        int m = idx >> 6;
        int c = idx & 63;
        reinterpret_cast<uint4*>(s_act[m])[c] = __ldg(&act4[idx]);
    }
    __syncthreads();

    if (d < D) {
        const uint4* wd4 = reinterpret_cast<const uint4*>(w_down + ((size_t)e * D + d) * 512u);
        uint4 bd = __ldcs(&wd4[lane]);
        const int d_blk = (D + 127) >> 7;
        float sd = __ldg(&w_down_sc[((size_t)e * d_blk + (d >> 7)) * 4u + (lane >> 3)]);
        float2 fd[8];
        const uint32_t d_words[4] = {bd.x, bd.y, bd.z, bd.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            fd[i * 2 + 0] = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(d_words[i] & 0xFFFFu)));
            fd[i * 2 + 1] = __half22float2(q4_fp8x2_to_half2(static_cast<uint16_t>(d_words[i] >> 16)));
        }
        for (int m = 0; m < m_len; ++m) {
            const __nv_bfloat162* ap = &s_act[m][lane * 8];
            float pd = 0.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                float2 af = __bfloat1622float2(ap[b]);
                pd = fmaf(fd[b].x, af.x, pd);
                pd = fmaf(fd[b].y, af.y, pd);
            }
            float acc = q4_warp_sum(pd * sd);
            if (lane == 0) {
                down_sorted[(size_t)(m_base + m) * D + d] = __float2bfloat16(acc);
            }
        }
    }
}

void launch_qwen4_moe_fp8_b128_prefill(
    const __nv_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __nv_bfloat16* d_x_sorted, __nv_bfloat16* act_buf, __nv_bfloat16* d_down_sorted,
    __nv_bfloat16* out, int T, int E, int D, int inter, int K, cudaStream_t stream,
    int e_start, int e_count, bool use_fp8_tc) {
    (void)use_fp8_tc;
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    int TK = T * K;

    if (D == 2048 && inter == 512 && T <= 96) {
        constexpr int BM = 8;
        auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
        int max_tiles = (TK + BM - 1) / BM + e_count;
        size_t tiles_bytes = align256((size_t)max_tiles * 2 * sizeof(int32_t));
        size_t meta_bytes = tiles_bytes + sizeof(int32_t);
        size_t x_avail = sizeof(__nv_bfloat16) * (size_t)TK * D;
        if (meta_bytes <= x_avail) {
            uint8_t* meta = reinterpret_cast<uint8_t*>(d_x_sorted);
            int32_t* tiles = reinterpret_cast<int32_t*>(meta);
            int32_t* tile_cnt = reinterpret_cast<int32_t*>(meta + tiles_bytes);

            cudaMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
            qwen4_moe_count_experts_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
                topk_ids, TK, e_start, e_count, d_exp_counts);
            qwen4_moe_prefix_and_tiles_kernel<BM><<<1, 1, 0, stream>>>(
                d_exp_counts, d_exp_offsets, d_exp_cursors, tiles, tile_cnt, e_count);
            qwen4_moe_scatter_route_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
                topk_ids, TK, e_start, e_count, d_exp_cursors, d_sorted_tk, d_tk_to_sorted);

            dim3 g1(max_tiles, inter / 8);
            qwen4_moe_fp8_b128_gate_up_grouped_w8a16_kernel<BM><<<g1, 256, 0, stream>>>(
                x, d_exp_offsets, d_sorted_tk, tiles, tile_cnt,
                w_gate, w_gate_sc, w_up, w_up_sc, act_buf, inter, K);

            dim3 g2(max_tiles, D / 8);
            qwen4_moe_fp8_b128_down_grouped_w8a16_kernel<BM><<<g2, 256, 0, stream>>>(
                act_buf, d_exp_offsets, tiles, tile_cnt,
                w_down, w_down_sc, d_down_sorted, D);

            dim3 g3(T, (D + 255) / 256);
            qwen4_moe_scatter_add_kernel<<<g3, 256, 0, stream>>>(
                d_down_sorted, d_tk_to_sorted, topk_weights, out, T, D, K);
            return;
        }
    }

    cudaMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
    qwen4_moe_count_experts_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(topk_ids, TK, e_start, e_count, d_exp_counts);
    qwen4_moe_prefix_sum_kernel<<<1, 1, 0, stream>>>(d_exp_counts, d_exp_offsets, d_exp_cursors, e_count);
    qwen4_moe_scatter_route_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
        topk_ids, TK, e_start, e_count, d_exp_cursors, d_sorted_tk, d_tk_to_sorted);
    qwen4_moe_gather_x_kernel<<<TK, 256, 0, stream>>>(x, d_sorted_tk, d_exp_offsets, e_count, d_x_sorted, D, K);

    dim3 g1(inter / 32, e_count);
    qwen4_moe_fp8_b128_gate_up_wmma_kernel<<<g1, 128, 0, stream>>>(
        d_x_sorted, d_exp_offsets,
        w_gate, w_gate_sc, w_up, w_up_sc,
        act_buf, D, inter);

    dim3 g2(D / 64, e_count);
    qwen4_moe_fp8_b128_down_wmma_kernel<<<g2, 128, 0, stream>>>(
        act_buf, d_exp_offsets, w_down, w_down_sc, d_down_sorted, D, inter);

    dim3 g3(T, (D + 255) / 256);
    qwen4_moe_scatter_add_kernel<<<g3, 256, 0, stream>>>(
        d_down_sorted, d_tk_to_sorted, topk_weights, out, T, D, K);
}

__global__ void qwen4_argmax_batch_kernel(
    const __nv_bfloat16* __restrict__ logits, int V, int32_t idx_offset,
    float* __restrict__ d_out_vals, int32_t* __restrict__ d_out_ids) {
    int b = blockIdx.x;
    const __nv_bfloat16* row = logits + (size_t)b * V;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    int v4 = V >> 2;
    const uint2* row2 = reinterpret_cast<const uint2*>(row);
    for (int i = threadIdx.x; i < v4; i += blockDim.x) {
        uint2 raw = __ldg(&row2[i]);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(p[0]);
        float2 f1 = __bfloat1622float2(p[1]);
        int base = i << 2;
        if (f0.x > best_v) { best_v = f0.x; best_i = base + 0; }
        if (f0.y > best_v) { best_v = f0.y; best_i = base + 1; }
        if (f1.x > best_v) { best_v = f1.x; best_i = base + 2; }
        if (f1.y > best_v) { best_v = f1.y; best_i = base + 3; }
    }
    for (int i = (v4 << 2) + threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = s_val[threadIdx.x + s];
            int32_t oi = s_idx[threadIdx.x + s];
            if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (d_out_vals) d_out_vals[b] = s_val[0];
        d_out_ids[b] = s_idx[0] + idx_offset;
    }
}

void launch_qwen4_argmax_batch(
    const __nv_bfloat16* logits, int B, int V, int32_t* d_out_ids, cudaStream_t stream) {
    qwen4_argmax_batch_kernel<<<B, 256, 0, stream>>>(logits, V, 0, nullptr, d_out_ids);
}

void launch_qwen4_argmax_val_batch(
    const __nv_bfloat16* logits, int B, int V, int32_t idx_offset,
    float* d_out_vals, int32_t* d_out_ids, cudaStream_t stream) {
    qwen4_argmax_batch_kernel<<<B, 256, 0, stream>>>(logits, V, idx_offset, d_out_vals, d_out_ids);
}

// ---------------------------------------------------------------------------
// 8. Shared Expert, Embed, Argmax
// ---------------------------------------------------------------------------
__global__ void qwen4_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(q4_silu(__bfloat162float(gate[idx])) * __bfloat162float(up[idx]));
    }
}

void launch_qwen4_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    int n, cudaStream_t stream) {
    int threads = 256;
    qwen4_swiglu_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(gate, up, out, n);
}

__global__ void qwen4_add_gated_shared_kernel(
    __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate_logit,
    int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    float g = q4_sigmoid(__bfloat162float(shared_gate_logit[t]));
    float v = __bfloat162float(moe_out[idx]) + g * __bfloat162float(shared_out[idx]);
    moe_out[idx] = __float2bfloat16(v);
}

void launch_qwen4_add_gated_shared(
    __nv_bfloat16* moe_out, const __nv_bfloat16* shared_out,
    const __nv_bfloat16* shared_gate_logit, int T, int D, cudaStream_t stream) {
    int n = T * D;
    int threads = 256;
    qwen4_add_gated_shared_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        moe_out, shared_out, shared_gate_logit, T, D);
}

__global__ void qwen4_embed_kernel(
    const __nv_bfloat16* __restrict__ embed_w, const int32_t* __restrict__ d_tokens,
    __nv_bfloat16* __restrict__ out, int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    int tok = d_tokens[t];
    out[idx] = embed_w[(size_t)tok * D + d];
}

void launch_qwen4_embed(
    const __nv_bfloat16* embed_w, const int32_t* d_tokens, __nv_bfloat16* out,
    int T, int D, cudaStream_t stream) {
    int n = T * D;
    int threads = 256;
    qwen4_embed_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(embed_w, d_tokens, out, T, D);
}

__global__ void qwen4_argmax_kernel(
    const __nv_bfloat16* __restrict__ logits, int V, int32_t* __restrict__ d_out_id) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    int v8 = V >> 3;
    const uint4* row4 = reinterpret_cast<const uint4*>(logits);
    for (int i = threadIdx.x; i < v8; i += blockDim.x) {
        uint4 raw = __ldg(&row4[i]);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        int base = i << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            if (f.x > best_v) { best_v = f.x; best_i = base + 2 * j; }
            if (f.y > best_v) { best_v = f.y; best_i = base + 2 * j + 1; }
        }
    }
    for (int i = (v8 << 3) + threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(logits[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        best_v = (lane < nwarps) ? s_val[lane] : -FLT_MAX;
        best_i = (lane < nwarps) ? s_idx[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) *d_out_id = best_i;
    }
}

// Fast vectorized BF16 GEMV for M=1 tiny-N projections (block_inject, in_proj_a/b, router, shared_gate)
__global__ void qwen4_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    int row = blockIdx.x;
    if (row >= N) return;
    int K8 = K / 8;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            acc += xf.x * wf.x + xf.y * wf.y;
        }
    }
    __shared__ float smem[32];
    acc = q4_block_sum(acc, smem);
    if (threadIdx.x == 0) out[row] = __float2bfloat16(acc);
}

// High-bandwidth vectorized BF16 GEMV for M=1 wide-N projections (replaces cuBLAS M=1 on 188-SM sm_120a)
// 4 warps/block, 1 warp per output row, streaming __ldcs uint4 weight loads, FP32 accumulation (100% lossless)
__global__ void qwen4_bf16_gemv_wide_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;
    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldcs(&w4[i]);
        uint4 xv = __ldg(&x4[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float2 xf = __bfloat1622float2(xb[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    acc = q4_warp_sum(acc);
    if (lane == 0) out[row] = __float2bfloat16(acc);
}

void launch_qwen4_bf16_gemv(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int N, int K, cudaStream_t stream) {
    if (N >= 32) {
        qwen4_bf16_gemv_wide_kernel<<<(N + 3) / 4, 128, 0, stream>>>(x, w, out, N, K);
        return;
    }
    int threads = (K >= 2048) ? 256 : 128;
    qwen4_bf16_gemv_kernel<<<N, threads, 0, stream>>>(x, w, out, N, K);
}

template <int M_VAL>
__global__ void qwen4_bf16_gemm_small_m_wide_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;
    int K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldcs(&w4[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb[j]);
                acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v = q4_warp_sum(acc[m]);
        if (lane == 0) out[(size_t)m * N + row] = __float2bfloat16(v);
    }
}

void launch_qwen4_bf16_gemm_small_m_wide(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int M, int N, int K, cudaStream_t stream) {
    int grid = (N + 3) / 4;
    switch (M) {
        case 2: qwen4_bf16_gemm_small_m_wide_kernel<2><<<grid, 128, 0, stream>>>(x, w, out, N, K); break;
        case 3: qwen4_bf16_gemm_small_m_wide_kernel<3><<<grid, 128, 0, stream>>>(x, w, out, N, K); break;
        case 4: qwen4_bf16_gemm_small_m_wide_kernel<4><<<grid, 128, 0, stream>>>(x, w, out, N, K); break;
        case 5: qwen4_bf16_gemm_small_m_wide_kernel<5><<<grid, 128, 0, stream>>>(x, w, out, N, K); break;
        case 6: qwen4_bf16_gemm_small_m_wide_kernel<6><<<grid, 128, 0, stream>>>(x, w, out, N, K); break;
        case 7: qwen4_bf16_gemm_small_m_wide_kernel<7><<<grid, 128, 0, stream>>>(x, w, out, N, K); break;
        default: qwen4_bf16_gemm_small_m_wide_kernel<8><<<grid, 128, 0, stream>>>(x, w, out, N, K); break;
    }
}

template <int MAX_M>
__global__ void qwen4_bf16_gemm_small_mn_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    int row = blockIdx.x;
    if (row >= N) return;
    int K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        uint4 wv = __ldcs(&w4[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xb[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                    acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
                }
            }
        }
    }
    __shared__ float smem[8][MAX_M];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]);
            if (lane == 0) smem[wid][m] = v;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < M) {
        float tot = 0.0f;
        for (int w_i = 0; w_i < nw; ++w_i) tot += smem[w_i][lane];
        out[(size_t)lane * N + row] = __float2bfloat16(tot);
    }
}

void launch_qwen4_bf16_gemm_small_mn(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int M, int N, int K, cudaStream_t stream) {
    int threads = (K >= 2048) ? 256 : 128;
    if (M <= 8) {
        qwen4_bf16_gemm_small_mn_kernel<8><<<N, threads, 0, stream>>>(x, w, out, M, N, K);
    } else {
        qwen4_bf16_gemm_small_mn_kernel<16><<<N, threads, 0, stream>>>(x, w, out, M, N, K);
    }
}

// General-purpose zero-spill NVFP4 W4A16 GEMM with explicit gscale for small M (1..15)
// SPEC-14A: uses __ldg (L2-friendly) + FP32 block accumulation (matching cuBLAS CUBLAS_COMPUTE_32F).
__global__ void qwen4_nvfp4_gs_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float gscale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K,
    int split_row,
    float gscale2) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.y;
    int n = blockIdx.x * 4 + wid;
    if (m >= M || n >= N) return;

    int K_s = K >> 4;
    const uint2* w_row = reinterpret_cast<const uint2*>(w_fp4 + (size_t)n * (K >> 1));
    const uint8_t* sc_row = w_sc + (size_t)n * K_s;
    const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)m * K);

    float acc = 0.0f;
    for (int blk = lane; blk < K_s; blk += 32) {
        uint2 w8 = __ldg(&w_row[blk]);
        float sc = q4_fp8_e4m3_to_f32(__ldg(&sc_row[blk]));

        uint4 x0 = __ldg(&x_row[blk * 2]);
        uint4 x1 = __ldg(&x_row[blk * 2 + 1]);

        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        float bsum = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 wf = __half22float2(q4_e2m1x2_to_half2((w8.x >> (p * 8)) & 0xFFu));
            float2 xf = __bfloat1622float2(p0[p]);
            bsum = fmaf(wf.x, xf.x, bsum);
            bsum = fmaf(wf.y, xf.y, bsum);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 wf = __half22float2(q4_e2m1x2_to_half2((w8.y >> (p * 8)) & 0xFFu));
            float2 xf = __bfloat1622float2(p1[p]);
            bsum = fmaf(wf.x, xf.x, bsum);
            bsum = fmaf(wf.y, xf.y, bsum);
        }
        acc = fmaf(bsum, sc, acc);
    }
    float eff_gs = (split_row > 0 && n >= split_row) ? gscale2 : gscale;
    acc = q4_warp_sum(acc) * eff_gs;
    if (lane == 0) {
        out[(size_t)m * N + n] = __float2bfloat16(acc);
    }
}

// SPEC-17C: Fast T=1 NVFP4 W4A16 GEMV (2 output rows/warp, uint4 16B coalesced weight loads,
// exact FP32 accumulation + __ldcs streaming weights, 0 B spills, 100% lossless parity).
__device__ __forceinline__ float q4_nvfp4_dot16_bf16(
    uint32_t lo, uint32_t hi, const __nv_bfloat162* p0, const __nv_bfloat162* p1) {
    return q4_nvfp4_dot16_bf16_hc(lo, hi, p0, p1);
}

__global__ void qwen4_nvfp4_gs_gemv_t1_2row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float gscale,
    __nv_bfloat16* __restrict__ out,
    int N, int K,
    int split_row,
    float gscale2) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 4 + wid) * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);

    const int K_32 = K >> 5; // 32 weights = 16 bytes (uint4) = 2 NVFP4 blocks of 16
    const uint4* w_row0 = reinterpret_cast<const uint4*>(w_fp4 + (size_t)n0 * (K >> 1));
    const uint16_t* sc_row0 = reinterpret_cast<const uint16_t*>(w_sc + (size_t)n0 * (K >> 4));
    const uint4* w_row1 = has_n1 ? reinterpret_cast<const uint4*>(w_fp4 + (size_t)(n0 + 1) * (K >> 1)) : w_row0;
    const uint16_t* sc_row1 = has_n1 ? reinterpret_cast<const uint16_t*>(w_sc + (size_t)(n0 + 1) * (K >> 4)) : sc_row0;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int g = lane; g < K_32; g += 32) {
        uint4 x0 = __ldg(&x4[g * 4 + 0]);
        uint4 x1 = __ldg(&x4[g * 4 + 1]);
        uint4 x2 = __ldg(&x4[g * 4 + 2]);
        uint4 x3 = __ldg(&x4[g * 4 + 3]);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);

        uint4 w0 = __ldcs(&w_row0[g]);
        uint16_t s0 = __ldcs(&sc_row0[g]);
        acc0 = fmaf(q4_nvfp4_dot16_bf16(w0.x, w0.y, p0, p1), q4_fp8_e4m3_to_f32(s0 & 0xFFu), acc0);
        acc0 = fmaf(q4_nvfp4_dot16_bf16(w0.z, w0.w, p2, p3), q4_fp8_e4m3_to_f32(s0 >> 8), acc0);

        if (has_n1) {
            uint4 w1 = __ldcs(&w_row1[g]);
            uint16_t s1 = __ldcs(&sc_row1[g]);
            acc1 = fmaf(q4_nvfp4_dot16_bf16(w1.x, w1.y, p0, p1), q4_fp8_e4m3_to_f32(s1 & 0xFFu), acc1);
            acc1 = fmaf(q4_nvfp4_dot16_bf16(w1.z, w1.w, p2, p3), q4_fp8_e4m3_to_f32(s1 >> 8), acc1);
        }
    }

    float eff_gs0 = (split_row > 0 && n0 >= split_row) ? gscale2 : gscale;
    acc0 = q4_warp_sum(acc0) * eff_gs0;
    if (lane == 0) out[n0] = __float2bfloat16(acc0);
    if (has_n1) {
        float eff_gs1 = (split_row > 0 && (n0 + 1) >= split_row) ? gscale2 : gscale;
        acc1 = q4_warp_sum(acc1) * eff_gs1;
        if (lane == 0) out[n0 + 1] = __float2bfloat16(acc1);
    }
}

// SPEC-21: Weight-reusing small-M (M = 2..8) NVFP4 W4A16 GEMM (1 row/warp, uint4 16B weight loads,
// 1x E2M1 dequant reused across all M tokens in registers, exact FP32 accumulation, 0 B spills).
// Eliminates M-times VRAM weight re-reading during speculative verify (L=2..8) and small-batch decode.
template <int M_TOK>
__global__ void qwen4_nvfp4_gs_gemm_small_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float gscale,
    __nv_bfloat16* __restrict__ out,
    int N, int K,
    int split_row,
    float gscale2) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int K_32 = K >> 5;
    const int K_8 = K >> 3;  // uint4 elements per activation row (8 BF16 = 16 B)
    const uint4* w_row = reinterpret_cast<const uint4*>(w_fp4 + (size_t)n * (K >> 1));
    const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w_sc + (size_t)n * (K >> 4));
    const uint4* x4_base = reinterpret_cast<const uint4*>(x);

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    for (int g = lane; g < K_32; g += 32) {
        uint4 w = __ldcs(&w_row[g]);
        uint16_t s = __ldcs(&sc_row[g]);
        float sc_lo = q4_fp8_e4m3_to_f32(s & 0xFFu);
        float sc_hi = q4_fp8_e4m3_to_f32(s >> 8);

        // Unpack first 16 E2M1 weights once and reuse across all M_TOK activations.
        // Interleaved p0[p], p1[p] FMA order is 0-ULP bit-exact to qwen4_nvfp4_gs_gemv_t1_2row_kernel (T=1 decode)!
        float2 wf[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            wf[p]     = __half22float2(q4_e2m1x2_to_half2((w.x >> (p * 8)) & 0xFFu));
            wf[p + 4] = __half22float2(q4_e2m1x2_to_half2((w.y >> (p * 8)) & 0xFFu));
        }
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            const uint4* xm = x4_base + (size_t)m * K_8 + g * 4;
            uint4 x0 = __ldg(&xm[0]);
            uint4 x1 = __ldg(&xm[1]);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float bsum = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf0 = __bfloat1622float2(p0[p]);
                bsum = fmaf(wf[p].x, xf0.x, bsum);
                bsum = fmaf(wf[p].y, xf0.y, bsum);
                float2 xf1 = __bfloat1622float2(p1[p]);
                bsum = fmaf(wf[p + 4].x, xf1.x, bsum);
                bsum = fmaf(wf[p + 4].y, xf1.y, bsum);
            }
            acc[m] = fmaf(bsum, sc_lo, acc[m]);
        }

        // Unpack second 16 E2M1 weights once (reusing wf[8] registers) and reuse across M_TOK activations
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            wf[p]     = __half22float2(q4_e2m1x2_to_half2((w.z >> (p * 8)) & 0xFFu));
            wf[p + 4] = __half22float2(q4_e2m1x2_to_half2((w.w >> (p * 8)) & 0xFFu));
        }
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            const uint4* xm = x4_base + (size_t)m * K_8 + g * 4;
            uint4 x2 = __ldg(&xm[2]);
            uint4 x3 = __ldg(&xm[3]);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
            float bsum = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf2 = __bfloat1622float2(p2[p]);
                bsum = fmaf(wf[p].x, xf2.x, bsum);
                bsum = fmaf(wf[p].y, xf2.y, bsum);
                float2 xf3 = __bfloat1622float2(p3[p]);
                bsum = fmaf(wf[p + 4].x, xf3.x, bsum);
                bsum = fmaf(wf[p + 4].y, xf3.y, bsum);
            }
            acc[m] = fmaf(bsum, sc_hi, acc[m]);
        }
    }

    const float eff_gs = (split_row > 0 && n >= split_row) ? gscale2 : gscale;
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float v = q4_warp_sum(acc[m]) * eff_gs;
        if (lane == 0) out[(size_t)m * N + n] = __float2bfloat16(v);
    }
}

void launch_qwen4_nvfp4_gs_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float gscale,
    __nv_bfloat16* out,
    int M, int N, int K,
    cudaStream_t stream,
    int split_row,
    float gscale2) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1 && (K & 31) == 0) {
        qwen4_nvfp4_gs_gemv_t1_2row_kernel<<<(N + 7) / 8, 128, 0, stream>>>(
            x, w_fp4, w_sc, gscale, out, N, K, split_row, gscale2);
        return;
    }
    if (M >= 2 && M <= 8 && (K & 31) == 0) {
        const int blocks = (N + 3) / 4;
        switch (M) {
            case 2: qwen4_nvfp4_gs_gemm_small_m_kernel<2><<<blocks, 128, 0, stream>>>(x, w_fp4, w_sc, gscale, out, N, K, split_row, gscale2); return;
            case 3: qwen4_nvfp4_gs_gemm_small_m_kernel<3><<<blocks, 128, 0, stream>>>(x, w_fp4, w_sc, gscale, out, N, K, split_row, gscale2); return;
            case 4: qwen4_nvfp4_gs_gemm_small_m_kernel<4><<<blocks, 128, 0, stream>>>(x, w_fp4, w_sc, gscale, out, N, K, split_row, gscale2); return;
            case 5: qwen4_nvfp4_gs_gemm_small_m_kernel<5><<<blocks, 128, 0, stream>>>(x, w_fp4, w_sc, gscale, out, N, K, split_row, gscale2); return;
            case 6: qwen4_nvfp4_gs_gemm_small_m_kernel<6><<<blocks, 128, 0, stream>>>(x, w_fp4, w_sc, gscale, out, N, K, split_row, gscale2); return;
            case 7: qwen4_nvfp4_gs_gemm_small_m_kernel<7><<<blocks, 128, 0, stream>>>(x, w_fp4, w_sc, gscale, out, N, K, split_row, gscale2); return;
            case 8: qwen4_nvfp4_gs_gemm_small_m_kernel<8><<<blocks, 128, 0, stream>>>(x, w_fp4, w_sc, gscale, out, N, K, split_row, gscale2); return;
        }
    }
    dim3 grid((N + 3) / 4, M);
    qwen4_nvfp4_gs_gemm_kernel<<<grid, 128, 0, stream>>>(
        x, w_fp4, w_sc, gscale, out, M, N, K, split_row, gscale2);
}

// SPEC-20B: Quad-segment gscale T=1 NVFP4 W4A16 GEMV (2 rows/warp, uint4 16B loads, 0 B spills).
// Fuses attn_q + attn_k + attn_v + idx_qk into a single GEMV reading d_mixed once per full-attn layer.
__device__ __forceinline__ float q4_quad_gscale(int n, const Qwen4Nvfp4QuadScale& qs) {
    if (n < qs.split1) return qs.gs0;
    if (n < qs.split2) return qs.gs1;
    if (n < qs.split3) return qs.gs2;
    return qs.gs3;
}

__global__ void qwen4_nvfp4_gs_gemv_quad_t1_2row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    Qwen4Nvfp4QuadScale qs,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + wid) * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);

    const int K_32 = K >> 5;
    const uint4* w_row0 = reinterpret_cast<const uint4*>(w_fp4 + (size_t)n0 * (K >> 1));
    const uint16_t* sc_row0 = reinterpret_cast<const uint16_t*>(w_sc + (size_t)n0 * (K >> 4));
    const uint4* w_row1 = has_n1 ? reinterpret_cast<const uint4*>(w_fp4 + (size_t)(n0 + 1) * (K >> 1)) : w_row0;
    const uint16_t* sc_row1 = has_n1 ? reinterpret_cast<const uint16_t*>(w_sc + (size_t)(n0 + 1) * (K >> 4)) : sc_row0;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int g = lane; g < K_32; g += 32) {
        uint4 x0 = __ldg(&x4[g * 4 + 0]);
        uint4 x1 = __ldg(&x4[g * 4 + 1]);
        uint4 x2 = __ldg(&x4[g * 4 + 2]);
        uint4 x3 = __ldg(&x4[g * 4 + 3]);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);

        uint4 w0 = __ldcs(&w_row0[g]);
        uint16_t s0 = __ldcs(&sc_row0[g]);
        acc0 = fmaf(q4_nvfp4_dot16_bf16(w0.x, w0.y, p0, p1), q4_fp8_e4m3_to_f32(s0 & 0xFFu), acc0);
        acc0 = fmaf(q4_nvfp4_dot16_bf16(w0.z, w0.w, p2, p3), q4_fp8_e4m3_to_f32(s0 >> 8), acc0);

        if (has_n1) {
            uint4 w1 = __ldcs(&w_row1[g]);
            uint16_t s1 = __ldcs(&sc_row1[g]);
            acc1 = fmaf(q4_nvfp4_dot16_bf16(w1.x, w1.y, p0, p1), q4_fp8_e4m3_to_f32(s1 & 0xFFu), acc1);
            acc1 = fmaf(q4_nvfp4_dot16_bf16(w1.z, w1.w, p2, p3), q4_fp8_e4m3_to_f32(s1 >> 8), acc1);
        }
    }

    acc0 = q4_warp_sum(acc0) * q4_quad_gscale(n0, qs);
    if (lane == 0) out[n0] = __float2bfloat16(acc0);
    if (has_n1) {
        acc1 = q4_warp_sum(acc1) * q4_quad_gscale(n0 + 1, qs);
        if (lane == 0) out[n0 + 1] = __float2bfloat16(acc1);
    }
}

void launch_qwen4_nvfp4_gs_gemv_quad_t1(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    Qwen4Nvfp4QuadScale qs,
    __nv_bfloat16* out,
    int N, int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    qwen4_nvfp4_gs_gemv_quad_t1_2row_kernel<<<(N + 7) / 8, 128, 0, stream>>>(
        x, w_fp4, w_sc, qs, out, N, K);
}

// SPEC-20B: Fused T=1 NVFP4 stacked gate+up GEMV + SwiGLU (1 warp per output row, reads x once).
// Bit-exact match with launch_qwen4_nvfp4_gs_gemm + launch_qwen4_swiglu_stacked (rounds gate/up to BF16 before SiLU).
__global__ void qwen4_nvfp4_gate_up_swiglu_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float gate_gs,
    float up_gs,
    __nv_bfloat16* __restrict__ out,
    int inter, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + wid;
    if (r >= inter) return;

    const int K_32 = K >> 5;
    const size_t row_fp4 = static_cast<size_t>(K >> 1);
    const size_t row_sc  = static_cast<size_t>(K >> 4);
    const uint4* wg_row = reinterpret_cast<const uint4*>(w_fp4 + (size_t)r * row_fp4);
    const uint16_t* sg_row = reinterpret_cast<const uint16_t*>(w_sc + (size_t)r * row_sc);
    const uint4* wu_row = reinterpret_cast<const uint4*>(w_fp4 + (size_t)(r + inter) * row_fp4);
    const uint16_t* su_row = reinterpret_cast<const uint16_t*>(w_sc + (size_t)(r + inter) * row_sc);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int g = lane; g < K_32; g += 32) {
        uint4 x0 = __ldg(&x4[g * 4 + 0]);
        uint4 x1 = __ldg(&x4[g * 4 + 1]);
        uint4 x2 = __ldg(&x4[g * 4 + 2]);
        uint4 x3 = __ldg(&x4[g * 4 + 3]);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);

        uint4 wg = __ldcs(&wg_row[g]);
        uint16_t sg = __ldcs(&sg_row[g]);
        acc_g = fmaf(q4_nvfp4_dot16_bf16(wg.x, wg.y, p0, p1), q4_fp8_e4m3_to_f32(sg & 0xFFu), acc_g);
        acc_g = fmaf(q4_nvfp4_dot16_bf16(wg.z, wg.w, p2, p3), q4_fp8_e4m3_to_f32(sg >> 8), acc_g);

        uint4 wu = __ldcs(&wu_row[g]);
        uint16_t su = __ldcs(&su_row[g]);
        acc_u = fmaf(q4_nvfp4_dot16_bf16(wu.x, wu.y, p0, p1), q4_fp8_e4m3_to_f32(su & 0xFFu), acc_u);
        acc_u = fmaf(q4_nvfp4_dot16_bf16(wu.z, wu.w, p2, p3), q4_fp8_e4m3_to_f32(su >> 8), acc_u);
    }

    acc_g = q4_warp_sum(acc_g) * gate_gs;
    acc_u = q4_warp_sum(acc_u) * up_gs;
    if (lane == 0) {
        float g_bf = __bfloat162float(__float2bfloat16(acc_g));
        float u_bf = __bfloat162float(__float2bfloat16(acc_u));
        out[r] = __float2bfloat16(q4_silu(g_bf) * u_bf);
    }
}

void launch_qwen4_nvfp4_gate_up_swiglu_t1(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float gate_gs,
    float up_gs,
    __nv_bfloat16* out,
    int inter, int K,
    cudaStream_t stream) {
    if (inter <= 0 || K <= 0) return;
    qwen4_nvfp4_gate_up_swiglu_t1_kernel<<<(inter + 3) / 4, 128, 0, stream>>>(
        x, w_fp4, w_sc, gate_gs, up_gs, out, inter, K);
}

// SPEC-14A: Coalesced zero-spill NVFP4 dequantization (without gscale; gscale goes to cuBLAS alpha)
// 1 thread per 16-element NVFP4 block. E2M1 x E4M3 is exact in BF16 and FP16!
__global__ void qwen4_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
    int total_blks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_fp4) + idx);
    float sc = q4_fp8_e4m3_to_f32(__ldg(w_sc + idx));

    uint4 o0, o1;
    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 wf0 = __half22float2(q4_e2m1x2_to_half2((w8.x >> (p * 8)) & 0xFFu));
        p0[p] = __floats2bfloat162_rn(wf0.x * sc, wf0.y * sc);
        float2 wf1 = __half22float2(q4_e2m1x2_to_half2((w8.y >> (p * 8)) & 0xFFu));
        p1[p] = __floats2bfloat162_rn(wf1.x * sc, wf1.y * sc);
    }
    uint4* dst = reinterpret_cast<uint4*>(out) + (size_t)idx * 2;
    dst[0] = o0;
    dst[1] = o1;
}

__global__ void qwen4_dequant_nvfp4_to_fp16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    __half* __restrict__ out,
    int total_blks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_fp4) + idx);
    float sc = q4_fp8_e4m3_to_f32(__ldg(w_sc + idx));

    uint4 o0, o1;
    __half2* p0 = reinterpret_cast<__half2*>(&o0);
    __half2* p1 = reinterpret_cast<__half2*>(&o1);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 wf0 = __half22float2(q4_e2m1x2_to_half2((w8.x >> (p * 8)) & 0xFFu));
        float a0 = fminf(65504.0f, fmaxf(-65504.0f, wf0.x * sc));
        float b0 = fminf(65504.0f, fmaxf(-65504.0f, wf0.y * sc));
        p0[p] = __floats2half2_rn(a0, b0);

        float2 wf1 = __half22float2(q4_e2m1x2_to_half2((w8.y >> (p * 8)) & 0xFFu));
        float a1 = fminf(65504.0f, fmaxf(-65504.0f, wf1.x * sc));
        float b1 = fminf(65504.0f, fmaxf(-65504.0f, wf1.y * sc));
        p1[p] = __floats2half2_rn(a1, b1);
    }
    uint4* dst = reinterpret_cast<uint4*>(out) + (size_t)idx * 2;
    dst[0] = o0;
    dst[1] = o1;
}

__global__ void qwen4_dequant_nvfp4_to_f32_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float* __restrict__ out,
    int total_blks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_fp4) + idx);
    float sc = q4_fp8_e4m3_to_f32(__ldg(w_sc + idx));

    float2* dst = reinterpret_cast<float2*>(out) + (size_t)idx * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 wf0 = __half22float2(q4_e2m1x2_to_half2((w8.x >> (p * 8)) & 0xFFu));
        dst[p] = make_float2(wf0.x * sc, wf0.y * sc);
        float2 wf1 = __half22float2(q4_e2m1x2_to_half2((w8.y >> (p * 8)) & 0xFFu));
        dst[4 + p] = make_float2(wf1.x * sc, wf1.y * sc);
    }
}

__global__ void qwen4_bf16_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(in[idx]);
    if (!isnan(v)) {
        v = fminf(65504.0f, fmaxf(-65504.0f, v));
    }
    out[idx] = __float2half_rn(v);
}

__global__ void qwen4_f32_to_bf16_kernel(
    const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16(in[idx]);
}

void launch_qwen4_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4, const uint8_t* w_sc, __nv_bfloat16* out,
    int N, int K, cudaStream_t stream) {
    int total_blks = N * (K >> 4);
    if (total_blks <= 0) return;
    qwen4_dequant_nvfp4_to_bf16_kernel<<<(total_blks + 255) / 256, 256, 0, stream>>>(
        w_fp4, w_sc, out, total_blks);
}

void launch_qwen4_dequant_nvfp4_to_fp16(
    const uint8_t* w_fp4, const uint8_t* w_sc, __half* out,
    int N, int K, cudaStream_t stream) {
    int total_blks = N * (K >> 4);
    if (total_blks <= 0) return;
    qwen4_dequant_nvfp4_to_fp16_kernel<<<(total_blks + 255) / 256, 256, 0, stream>>>(
        w_fp4, w_sc, out, total_blks);
}

void launch_qwen4_dequant_nvfp4_to_f32(
    const uint8_t* w_fp4, const uint8_t* w_sc, float* out,
    int N, int K, cudaStream_t stream) {
    int total_blks = N * (K >> 4);
    if (total_blks <= 0) return;
    qwen4_dequant_nvfp4_to_f32_kernel<<<(total_blks + 255) / 256, 256, 0, stream>>>(
        w_fp4, w_sc, out, total_blks);
}

void launch_qwen4_bf16_to_fp16(
    const __nv_bfloat16* in, __half* out, int n, cudaStream_t stream) {
    if (n <= 0) return;
    qwen4_bf16_to_fp16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(in, out, n);
}

void launch_qwen4_f32_to_bf16(
    const float* in, __nv_bfloat16* out, int n, cudaStream_t stream) {
    if (n <= 0) return;
    qwen4_f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(in, out, n);
}

// Fused shared_down (NVFP4) * sigmoid(glogit) + moe_out -> moe_out for M <= 8
template <int M_CONST>
__global__ void qwen4_shared_down_add_gated_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ shared_gate,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_sc,
    const __nv_bfloat16* __restrict__ shared_glogit,
    __nv_bfloat16* __restrict__ moe_out,
    int D, int sh_inter,
    float gscale) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    int K_s = sh_inter >> 4;
    const uint8_t* w_row = w_down_fp4 + (size_t)d * (sh_inter >> 1);
    const uint8_t* sc_row = w_down_sc + (size_t)d * K_s;

    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K_s; blk += 32) {
        uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_row + blk * 8));
        float sc = q4_fp8_e4m3_to_f32(__ldg(sc_row + blk));
        __nv_bfloat162 wb[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            wb[p]     = q4_e2m1x2_to_bf16x2((w8.x >> (p * 8)) & 0xFFu);
            wb[4 + p] = q4_e2m1x2_to_bf16x2((w8.y >> (p * 8)) & 0xFFu);
        }
        int k_off = blk * 16;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(shared_gate + (size_t)m * sh_inter + k_off);
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float s_f32 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __bfloat1622float2(wb[i]);
                float2 xf = __bfloat1622float2(p0[i]);
                s_f32 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, s_f32));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __bfloat1622float2(wb[4 + i]);
                float2 xf = __bfloat1622float2(p1[i]);
                s_f32 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, s_f32));
            }
            acc[m] = fmaf(s_f32, sc, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        acc[m] = q4_warp_sum(acc[m]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float g = q4_sigmoid(__bfloat162float(shared_glogit[m]));
            float sh = acc[m] * gscale;
            size_t idx = (size_t)m * D + d;
            moe_out[idx] = __float2bfloat16(__bfloat162float(moe_out[idx]) + g * sh);
        }
    }
}

void launch_qwen4_shared_down_add_gated_nvfp4(
    const __nv_bfloat16* shared_gate,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    const __nv_bfloat16* shared_glogit,
    __nv_bfloat16* moe_out,
    int M, int D, int sh_inter, cudaStream_t stream,
    float gscale) {
    int grid = (D + 3) / 4;
    switch (M) {
        case 1: qwen4_shared_down_add_gated_nvfp4_kernel<1><<<grid, 128, 0, stream>>>(shared_gate, w_down_fp4, w_down_sc, shared_glogit, moe_out, D, sh_inter, gscale); break;
        case 2: qwen4_shared_down_add_gated_nvfp4_kernel<2><<<grid, 128, 0, stream>>>(shared_gate, w_down_fp4, w_down_sc, shared_glogit, moe_out, D, sh_inter, gscale); break;
        case 3: qwen4_shared_down_add_gated_nvfp4_kernel<3><<<grid, 128, 0, stream>>>(shared_gate, w_down_fp4, w_down_sc, shared_glogit, moe_out, D, sh_inter, gscale); break;
        case 4: qwen4_shared_down_add_gated_nvfp4_kernel<4><<<grid, 128, 0, stream>>>(shared_gate, w_down_fp4, w_down_sc, shared_glogit, moe_out, D, sh_inter, gscale); break;
        case 5: qwen4_shared_down_add_gated_nvfp4_kernel<5><<<grid, 128, 0, stream>>>(shared_gate, w_down_fp4, w_down_sc, shared_glogit, moe_out, D, sh_inter, gscale); break;
        case 6: qwen4_shared_down_add_gated_nvfp4_kernel<6><<<grid, 128, 0, stream>>>(shared_gate, w_down_fp4, w_down_sc, shared_glogit, moe_out, D, sh_inter, gscale); break;
        case 7: qwen4_shared_down_add_gated_nvfp4_kernel<7><<<grid, 128, 0, stream>>>(shared_gate, w_down_fp4, w_down_sc, shared_glogit, moe_out, D, sh_inter, gscale); break;
        case 8: qwen4_shared_down_add_gated_nvfp4_kernel<8><<<grid, 128, 0, stream>>>(shared_gate, w_down_fp4, w_down_sc, shared_glogit, moe_out, D, sh_inter, gscale); break;
    }
}

void launch_qwen4_argmax(
    const __nv_bfloat16* logits, int V, int32_t* d_out_id, cudaStream_t stream) {
    qwen4_argmax_kernel<<<1, 1024, 0, stream>>>(logits, V, d_out_id);
}

// ---------------------------------------------------------------------------
// 9. Batched multi-slot kernels (B concurrent slots, L tokens/slot, T = B * L)
// ---------------------------------------------------------------------------
__global__ void qwen4_causal_conv1d_silu_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* const* __restrict__ d_states,
    __nv_bfloat16* __restrict__ out,
    int L, int C, int ksize,
    __nv_bfloat16* const* __restrict__ d_snap_states,
    int x_row_stride) {
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int S = ksize - 1;
    int x_str = (x_row_stride > 0) ? x_row_stride : C;
    __nv_bfloat16* conv_state = d_states[b];
    __nv_bfloat16* snap_state = d_snap_states ? d_snap_states[b] : nullptr;

    float h[4] = {};
    for (int i = 0; i < S; ++i) h[i] = __bfloat162float(conv_state[(size_t)i * C + c]);
    float wk[4] = {};
    for (int k = 0; k < ksize; ++k) wk[k] = __bfloat162float(w[(size_t)c * ksize + k]);

    int tok_base = b * L;
    for (int t = 0; t < L; ++t) {
        float xt = __bfloat162float(x[(size_t)(tok_base + t) * x_str + c]);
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
    const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* const* d_states, __nv_bfloat16* out,
    int B, int L, int C, int ksize, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_states,
    int x_row_stride) {
    dim3 grid((C + 255) / 256, B);
    qwen4_causal_conv1d_silu_batch_kernel<<<grid, 256, 0, stream>>>(
        x, w, d_states, out, L, C, ksize, d_snap_states, x_row_stride);
}

__global__ void qwen4_gated_delta_rule_batch_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* const* __restrict__ d_states,
    __nv_bfloat16* __restrict__ out,
    int L, int num_k_heads, int num_v_heads, int head_dim,
    float* const* __restrict__ d_snap_states,
    int ab_row_stride) {
    int hv = blockIdx.x;
    int col_blk = blockIdx.y; // 0..3 (each block covers 32 cols = 8 float4s)
    int b = blockIdx.z;
    int hk = hv / (num_v_heads / num_k_heads);
    int tid = threadIdx.x;     // 0..127
    int wid = tid >> 5;        // 0..3
    int lane = tid & 31;       // 0..31
    // 100% coalesced 128-bit float4 layout: 8 lanes cover 32 contiguous floats (128B cache line)
    int c4 = tid & 7;          // 0..7
    int r_grp = tid >> 3;      // 0..15 (each thread owns 8 rows)
    int j4 = col_blk * 8 + c4;
    int i_base = r_grp * 8;

    int key_dim = num_k_heads * head_dim;
    int val_dim = num_v_heads * head_dim;
    int qkv_stride = key_dim * 2 + val_dim;
    int ab_str = (ab_row_stride > 0) ? ab_row_stride : num_v_heads;

    float4* S_head4 = reinterpret_cast<float4*>(d_states[b] + (size_t)hv * head_dim * head_dim);
    float* snap_states = d_snap_states ? d_snap_states[b] : nullptr;

    float4 s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = __ldcs(&S_head4[(i_base + r) * 32 + j4]);
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float smem[32];
    __shared__ float4 s_red4[4][8];

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float q_scale = rsqrtf((float)head_dim);

    int tok_base = b * L;
    for (int t = 0; t < L; ++t) {
        int gt = tok_base + t;
        const __nv_bfloat16* row = qkv_conv + (size_t)gt * qkv_stride;
        float q_val = __bfloat162float(row[hk * 128 + tid]);
        float k_val = __bfloat162float(row[key_dim + hk * 128 + tid]);
        const __nv_bfloat16* v_ptr = row + 2 * key_dim + hv * 128 + j4 * 4;
        float v0 = __bfloat162float(v_ptr[0]);
        float v1 = __bfloat162float(v_ptr[1]);
        float v2 = __bfloat162float(v_ptr[2]);
        float v3 = __bfloat162float(v_ptr[3]);

        float q_ss = q4_block_sum(q_val * q_val, smem);
        s_q[tid] = q_val * rsqrtf(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_block_sum(k_val * k_val, smem);
        s_k[tid] = k_val * rsqrtf(k_ss + 1e-6f);
        __syncthreads();

        float a_val = __bfloat162float(a_in[(size_t)gt * ab_str + hv]);
        float b_val = __bfloat162float(b_in[(size_t)gt * ab_str + hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float4 sv = s_reg[r];
            sv.x *= decay;
            sv.y *= decay;
            sv.z *= decay;
            sv.w *= decay;
            s_reg[r] = sv;
            float sk = s_k[i_base + r];
            kv0 = fmaf(sv.x, sk, kv0);
            kv1 = fmaf(sv.y, sk, kv1);
            kv2 = fmaf(sv.z, sk, kv2);
            kv3 = fmaf(sv.w, sk, kv3);
        }
        kv0 += __shfl_xor_sync(0xFFFFFFFFu, kv0, 16); kv0 += __shfl_xor_sync(0xFFFFFFFFu, kv0, 8);
        kv1 += __shfl_xor_sync(0xFFFFFFFFu, kv1, 16); kv1 += __shfl_xor_sync(0xFFFFFFFFu, kv1, 8);
        kv2 += __shfl_xor_sync(0xFFFFFFFFu, kv2, 16); kv2 += __shfl_xor_sync(0xFFFFFFFFu, kv2, 8);
        kv3 += __shfl_xor_sync(0xFFFFFFFFu, kv3, 16); kv3 += __shfl_xor_sync(0xFFFFFFFFu, kv3, 8);
        if (lane < 8) {
            s_red4[wid][c4] = make_float4(kv0, kv1, kv2, kv3);
        }
        __syncthreads();
        float4 r0 = s_red4[0][c4], r1 = s_red4[1][c4], r2 = s_red4[2][c4], r3 = s_red4[3][c4];
        float d0 = (v0 - ((r0.x + r1.x) + (r2.x + r3.x))) * beta;
        float d1 = (v1 - ((r0.y + r1.y) + (r2.y + r3.y))) * beta;
        float d2 = (v2 - ((r0.z + r1.z) + (r2.z + r3.z))) * beta;
        float d3 = (v3 - ((r0.w + r1.w) + (r2.w + r3.w))) * beta;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sk = s_k[i_base + r];
            float sq = s_q[i_base + r];
            float4 sv = s_reg[r];
            sv.x = fmaf(sk, d0, sv.x);
            sv.y = fmaf(sk, d1, sv.y);
            sv.z = fmaf(sk, d2, sv.z);
            sv.w = fmaf(sk, d3, sv.w);
            s_reg[r] = sv;
            o0 = fmaf(sv.x, sq, o0);
            o1 = fmaf(sv.y, sq, o1);
            o2 = fmaf(sv.z, sq, o2);
            o3 = fmaf(sv.w, sq, o3);
        }
        o0 += __shfl_xor_sync(0xFFFFFFFFu, o0, 16); o0 += __shfl_xor_sync(0xFFFFFFFFu, o0, 8);
        o1 += __shfl_xor_sync(0xFFFFFFFFu, o1, 16); o1 += __shfl_xor_sync(0xFFFFFFFFu, o1, 8);
        o2 += __shfl_xor_sync(0xFFFFFFFFu, o2, 16); o2 += __shfl_xor_sync(0xFFFFFFFFu, o2, 8);
        o3 += __shfl_xor_sync(0xFFFFFFFFu, o3, 16); o3 += __shfl_xor_sync(0xFFFFFFFFu, o3, 8);
        __syncthreads();
        if (lane < 8) {
            s_red4[wid][c4] = make_float4(o0, o1, o2, o3);
        }
        __syncthreads();

        if (tid < 8) {
            float4 a0 = s_red4[0][c4], a1 = s_red4[1][c4], a2 = s_red4[2][c4], a3 = s_red4[3][c4];
            __nv_bfloat16* out_ptr = out + (size_t)gt * val_dim + hv * 128 + j4 * 4;
            out_ptr[0] = __float2bfloat16((a0.x + a1.x) + (a2.x + a3.x));
            out_ptr[1] = __float2bfloat16((a0.y + a1.y) + (a2.y + a3.y));
            out_ptr[2] = __float2bfloat16((a0.z + a1.z) + (a2.z + a3.z));
            out_ptr[3] = __float2bfloat16((a0.w + a1.w) + (a2.w + a3.w));
        }
        if (snap_states && t < L - 1) {
            float4* S_snap4 = reinterpret_cast<float4*>(
                snap_states + ((size_t)t * num_v_heads + hv) * head_dim * head_dim);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                __stcs(&S_snap4[(i_base + r) * 32 + j4], s_reg[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        __stcs(&S_head4[(i_base + r) * 32 + j4], s_reg[r]);
    }
}

void launch_qwen4_gated_delta_rule_batch(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* const* d_states, __nv_bfloat16* out,
    int B, int L, int num_k_heads, int num_v_heads, int head_dim, cudaStream_t stream,
    float* const* d_snap_states,
    int ab_row_stride) {
    dim3 grid(num_v_heads, 4, B);
    qwen4_gated_delta_rule_batch_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, a, b, A_log, dt_bias, d_states, out, L, num_k_heads, num_v_heads, head_dim, d_snap_states, ab_row_stride);
}

__global__ void qwen4_attn_qk_prep_batch_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* const* __restrict__ d_k_caches, __nv_bfloat16* const* __restrict__ d_v_caches,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt % L;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    if (h < Hq) {
        size_t in_base = ((size_t)gt * Hq + h) * (2 * head_dim);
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
        __nv_bfloat16* k_cache = d_k_caches[b];
        __nv_bfloat16* v_cache = d_v_caches[b];
        size_t in_base = ((size_t)gt * Hkv + kh) * head_dim;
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
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* const* d_k_caches, __nv_bfloat16* const* d_v_caches,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream) {
    qwen4_attn_qk_prep_batch_kernel<<<dim3(B * L, Hq + Hkv), head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, d_k_caches, d_v_caches,
        L, d_positions, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_batch_kernel(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* const* __restrict__ d_k_tails, __nv_bfloat16* const* __restrict__ d_comp_ks,
    int L, const int32_t* __restrict__ d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio, float rope_theta, float eps,
    __nv_bfloat16* const* __restrict__ d_snap_tails) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    int start_pos = d_positions[b];
    __nv_bfloat16* k_tail = d_k_tails[b];
    __nv_bfloat16* comp_k_cache = d_comp_ks[b];
    __nv_bfloat16* snap_tail = d_snap_tails ? d_snap_tails[b] : nullptr;

    __shared__ float smem[32];
    __shared__ float s_buf[128];
    int k_offset = n_heads * head_dim;
    int stride = (n_heads + 1) * head_dim;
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
            __nv_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_k_compress_batch(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* const* d_k_tails, __nv_bfloat16* const* d_comp_ks,
    int B, int L, const int32_t* d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio,
    float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_tails) {
    qwen4_qsa_k_compress_batch_kernel<<<B, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, d_k_tails, d_comp_ks, L, d_positions,
        n_heads, head_dim, rotary_dim, compress_ratio, rope_theta, eps, d_snap_tails);
}

__global__ void qwen4_dense_attn_batch_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* const* __restrict__ d_k_caches, __nv_bfloat16* const* __restrict__ d_v_caches,
    __nv_bfloat16* __restrict__ out, int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt % L;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    const __nv_bfloat16* k_cache = d_k_caches[b];
    const __nv_bfloat16* v_cache = d_v_caches[b];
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

// Split-K (8 splits) vectorized uint4 warp-per-split FlashDecoding for head_dim=256 (ZERO __syncthreads!)
__global__ void qwen4_dense_attn_batch_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv) {
    constexpr int HD = 256;
    constexpr int SPLITS = 8;
    int gt = blockIdx.x;
    int hq = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x; // 0..31 -> 8 contiguous dims [lane*8 .. lane*8+7]

    int b = gt / L;
    int t = gt - b * L;
    int pos = d_positions[b] + t;
    int kv_len = pos + 1;
    int chunk = (kv_len + SPLITS - 1) / SPLITS;
    int kv_start = sp * chunk;
    int kv_end = (kv_start + chunk < kv_len) ? (kv_start + chunk) : kv_len;

    size_t ml_off = ((size_t)gt * Hq + hq) * SPLITS + sp;
    if (kv_start >= kv_end) {
        if (lane == 0) {
            part_ml[ml_off * 2 + 0] = -FLT_MAX;
            part_ml[ml_off * 2 + 1] = 0.0f;
        }
        return;
    }

    int hkv = hq / (Hq / Hkv);
    const __nv_bfloat16* k_cache = d_k_caches[b];
    const __nv_bfloat16* v_cache = d_v_caches[b];

    float scale = rsqrtf((float)HD);
    size_t q_base = ((size_t)gt * Hq + hq) * HD + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(qb[j]);
        qf[2 * j]     = f.x * scale;
        qf[2 * j + 1] = f.y * scale;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kv_pos = kv_start; kv_pos < kv_end; ++kv_pos) {
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * HD + lane * 8;
        uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_base));
        uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_base));
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 kf = __bfloat1622float2(kb[j]);
            dot = fmaf(qf[2 * j], kf.x, dot);
            dot = fmaf(qf[2 * j + 1], kf.y, dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 vf = __bfloat1622float2(vb[j]);
            acc[2 * j]     = acc[2 * j] * alpha + p * vf.x;
            acc[2 * j + 1] = acc[2 * j + 1] * alpha + p * vf.y;
        }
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

__global__ void qwen4_dense_attn_batch_reduce_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int Hq) {
    constexpr int HD = 256;
    constexpr int SPLITS = 8;
    int gt = blockIdx.x;
    int hq = blockIdx.y;
    int d = threadIdx.x; // 0..255
    size_t base_sp = ((size_t)gt * Hq + hq) * SPLITS;

    float m_max = -FLT_MAX;
    float ms[SPLITS], ls[SPLITS];
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        ms[s] = part_ml[(base_sp + s) * 2 + 0];
        ls[s] = part_ml[(base_sp + s) * 2 + 1];
        if (ls[s] > 0.0f && ms[s] > m_max) m_max = ms[s];
    }

    float l_tot = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        if (ls[s] > 0.0f) {
            float w = expf(ms[s] - m_max);
            l_tot += ls[s] * w;
            acc += part_o[(base_sp + s) * HD + d] * w;
        }
    }
    float o_val = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    size_t q_base = ((size_t)gt * Hq + hq) * HD;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// GQA-8 Shared-KV Split-K Dense Attention for batched decode (8x less KV cache reads!)
// Grid: (B * L, Hkv, 8), Block: 256 threads (8 warps = 8 Q heads sharing 1 KV head)
__global__ void qwen4_dense_attn_batch_splitk_gqa8_kernel(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv) {
    constexpr int HD = 256;
    constexpr int SPLITS = 8;
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int hkv = blockIdx.y;
    int sp = blockIdx.z;
    int wid = threadIdx.x >> 5;  // 0..7 (Q head within GQA-8 group)
    int lane = threadIdx.x & 31; // 0..31 (8 elements of HD=256)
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

    const __nv_bfloat16* k_cache = d_k_caches[b];
    const __nv_bfloat16* v_cache = d_v_caches[b];

    float scale = rsqrtf((float)HD);
    size_t q_base = ((size_t)gt * Hq + hq) * HD + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(qb[j]);
        qf[2 * j]     = f.x * scale;
        qf[2 * j + 1] = f.y * scale;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ uint4 s_k[8][32]; // 8 tokens x 256 BF16 = 4 KB
    __shared__ uint4 s_v[8][32]; // 8 tokens x 256 BF16 = 4 KB

    for (int base_p = kv_start; base_p < kv_end; base_p += 8) {
        int n_tok = min(8, kv_end - base_p);
        // Each warp cooperatively loads 1 K token and 1 V token (100% coalesced 512B!)
        if (wid < n_tok) {
            size_t kv_base = ((size_t)(base_p + wid) * Hkv + hkv) * HD + lane * 8;
            s_k[wid][lane] = __ldcs(reinterpret_cast<const uint4*>(k_cache + kv_base));
            s_v[wid][lane] = __ldcs(reinterpret_cast<const uint4*>(v_cache + kv_base));
        }
        __syncthreads();

        for (int ti = 0; ti < n_tok; ++ti) {
            uint4 kv = s_k[ti][lane];
            uint4 vv = s_v[ti][lane];
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 kf = __bfloat1622float2(kb[j]);
                dot = fmaf(qf[2 * j], kf.x, dot);
                dot = fmaf(qf[2 * j + 1], kf.y, dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float m_new = fmaxf(m_i, dot);
            float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 vf = __bfloat1622float2(vb[j]);
                acc[2 * j]     = acc[2 * j] * alpha + p * vf.x;
                acc[2 * j + 1] = acc[2 * j + 1] * alpha + p * vf.y;
            }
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

void launch_qwen4_dense_attn_batch(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches, __nv_bfloat16* const* d_v_caches,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, cudaStream_t stream) {
    if (head_dim == 256 && d_part_o && d_part_ml) {
        if (Hq == Hkv * 8) {
            qwen4_dense_attn_batch_splitk_gqa8_kernel<<<dim3(B * L, Hkv, 8), 256, 0, stream>>>(
                q, d_k_caches, d_v_caches, d_part_o, d_part_ml, L, d_positions, Hq, Hkv);
        } else {
            qwen4_dense_attn_batch_splitk_kernel<<<dim3(B * L, Hq, 8), 32, 0, stream>>>(
                q, d_k_caches, d_v_caches, d_part_o, d_part_ml, L, d_positions, Hq, Hkv);
        }
        qwen4_dense_attn_batch_reduce_kernel<<<dim3(B * L, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
        return;
    }
    qwen4_dense_attn_batch_kernel<<<dim3(B * L, Hq), head_dim, 0, stream>>>(
        q, gate, d_k_caches, d_v_caches, out, L, d_positions, Hq, Hkv, head_dim);
}

// ---------------------------------------------------------------------------
// Batched CUDA-Graph-safe QSA Sparse-or-Dense Attention (multi-slot B >= 2)
// ---------------------------------------------------------------------------
__global__ void qwen4_qsa_q_prep_batch_kernel(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w,
    __nv_bfloat16* __restrict__ idx_q_out,
    int L, const int32_t* __restrict__ d_positions,
    int n_heads, int head_dim, int rotary_dim, int budget,
    float rope_theta, float eps) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int pos = d_positions[b] + t;
    if (pos + 1 <= budget) return;
    int h = blockIdx.y;
    int d = threadIdx.x;
    __shared__ float smem[32];
    __shared__ float s_buf[128];

    size_t in_base = (size_t)gt * (n_heads + 1) * head_dim + h * head_dim;
    size_t out_base = ((size_t)gt * n_heads + h) * head_dim;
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

void launch_qwen4_qsa_prep_and_compress_batch(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out,
    __nv_bfloat16* const* d_k_tails, __nv_bfloat16* const* d_comp_ks,
    int B, int L, const int32_t* d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio, int budget,
    float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_tails) {
    qwen4_qsa_q_prep_batch_kernel<<<dim3(B * L, n_heads), head_dim, 0, stream>>>(
        idx_qk, q_norm_w, idx_q_out, L, d_positions, n_heads, head_dim, rotary_dim, budget, rope_theta, eps);
    qwen4_qsa_k_compress_batch_kernel<<<B, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, d_k_tails, d_comp_ks, L, d_positions,
        n_heads, head_dim, rotary_dim, compress_ratio, rope_theta, eps, d_snap_tails);
}

// Coalesced half-warp (16 lanes * 8 BF16 = 128 dims) QSA group scoring with L-token reuse of comp_k
// Grid: (32, B), Block: 256 (16 half-warps = 16 groups per block wave)
__global__ void qwen4_qsa_score_groups_batch_hw128_kernel(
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
    int total_u4 = L * idx_heads * 16; // 128 BF16 = 16 uint4 per head
    const uint4* g_iq4 = reinterpret_cast<const uint4*>(idx_q + (size_t)(b * L) * idx_heads * 128);
    uint4* s_iq4 = reinterpret_cast<uint4*>(s_idx_q);
    for (int i = threadIdx.x; i < total_u4; i += blockDim.x) {
        s_iq4[i] = g_iq4[i];
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;    // 0..15
    int lane = threadIdx.x & 15;  // 0..15 -> 8 BF16 elements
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

__global__ void qwen4_qsa_score_groups_batch_generic_kernel(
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

__global__ void qwen4_qsa_topk_groups_batch_kernel(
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
    int32_t* out = selected_groups + (size_t)gt * group_budget;

    if (complete_groups <= group_budget) {
        for (int i = threadIdx.x; i < group_budget; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    const float* row = scores + (size_t)gt * max_groups_stride;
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

// Batched GQA-8 Warp-Vectorized Split-K FlashDecoding for BOTH Dense (pos+1 <= budget) and Sparse QSA (pos+1 > budget)
// Grid: (B * L, Hkv, S=8), Block: 256 threads (8 warps = 8 Q heads per KV head, 1/8th KV bandwidth!)
__global__ void qwen4_sparse_attn_splitk_batch_kernel(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ part_o,   // [B*L, Hq, S, 256]
    float* __restrict__ part_ml,  // [B*L, Hq, S, 2]
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget) {
    const int gt = blockIdx.x;
    const int b = gt / L;
    const int t = gt - b * L;
    const int hkv = blockIdx.y;
    const int s = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7 (Q head within GQA-8 group)
    const int lane = tid & 31;  // 0..31 (owns 8 consecutive BF16 dims)
    const int hq = hkv * 8 + wid;
    const int pos = d_positions[b] + t;
    const float scale = 0.0625f; // rsqrtf(256.0f)

    const __nv_bfloat16* k_cache = d_k_caches[b];
    const __nv_bfloat16* v_cache = d_v_caches[b];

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

    __shared__ uint4 s_K[4][32];
    __shared__ uint4 s_V[4][32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_group = [&](int base_p, int valid_cnt) {
        if (wid < 4) {
            if (wid < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + wid) * Hkv + hkv) * 256 + lane * 8;
                s_K[wid][lane] = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_base));
            }
        } else {
            int r = wid - 4;
            if (r < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + r) * Hkv + hkv) * 256 + lane * 8;
                s_V[r][lane] = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_base));
            }
        }
        __syncthreads();

        float dots[4];
        float g_max = -FLT_MAX;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < valid_cnt) {
                uint4 kv = s_K[r][lane];
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 kf = __bfloat1622float2(kb[j]);
                    dot = fmaf(q_reg[2 * j], kf.x, dot);
                    dot = fmaf(q_reg[2 * j + 1], kf.y, dot);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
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
                uint4 vv = s_V[r][lane];
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 vf = __bfloat1622float2(vb[j]);
                    acc[2 * j]     = fmaf(p, vf.x, acc[2 * j]);
                    acc[2 * j + 1] = fmaf(p, vf.y, acc[2 * j + 1]);
                }
            }
        }
        __syncthreads();
    };

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 4) / 4;
        int b_start = (n_blks * s) / kQ4SplitK;
        int b_end   = (n_blks * (s + 1)) / kQ4SplitK;
        for (int bi = b_start; bi < b_end; ++bi) {
            int base_p = bi * 4;
            int valid_cnt = min(4, pos + 1 - base_p);
            process_group(base_p, valid_cnt);
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)gt * group_budget;
        int gi_start = (group_budget * s) / kQ4SplitK;
        int gi_end   = (group_budget * (s + 1)) / kQ4SplitK;
        for (int gi = gi_start; gi < gi_end; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        if (s == kQ4SplitK - 1) {
            int complete_groups = (pos + 1) / compress_ratio;
            int tail_start = complete_groups * compress_ratio;
            int tail_cnt = pos + 1 - tail_start;
            if (tail_cnt > 0) process_group(tail_start, tail_cnt);
        }
    }

    size_t ml_idx = (((size_t)gt * Hq + hq) * kQ4SplitK + s) * 2;
    if (lane == 0) {
        part_ml[ml_idx]     = m_i;
        part_ml[ml_idx + 1] = l_i;
    }
    size_t o_base = (((size_t)gt * Hq + hq) * kQ4SplitK + s) * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        part_o[o_base + j] = acc[j];
    }
}

__global__ void qwen4_sparse_attn_batch_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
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
    const __nv_bfloat16* k_cache = d_k_caches[b];
    const __nv_bfloat16* v_cache = d_v_caches[b];
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)gt * Hq + hq) * head_dim;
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
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) {
            attend_token(kv_pos);
        }
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

void launch_qwen4_sparse_attn_batch(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches, __nv_bfloat16* const* d_v_caches,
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
        qwen4_qsa_score_groups_batch_hw128_kernel<<<dim3(32, B), 256, smem_bytes, stream>>>(
            idx_q, d_comp_ks, d_group_scores, L, d_positions, max_groups_stride,
            idx_heads, compress_ratio, budget);
    } else {
        qwen4_qsa_score_groups_batch_generic_kernel<<<dim3(64, T), 128, 0, stream>>>(
            idx_q, d_comp_ks, d_group_scores, L, d_positions, max_groups_stride,
            idx_heads, idx_dim, compress_ratio, budget);
    }
    qwen4_qsa_topk_groups_batch_kernel<<<T, 256, 0, stream>>>(
        d_group_scores, d_selected_groups, L, d_positions, max_groups_stride,
        compress_ratio, group_budget, budget);
    if (d_part_o && d_part_ml && head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_splitk_batch_kernel<<<dim3(T, Hkv, kQ4SplitK), 256, 0, stream>>>(
            q, d_k_caches, d_v_caches, d_selected_groups, d_part_o, d_part_ml,
            L, d_positions, Hq, Hkv, compress_ratio, group_budget, budget);
        qwen4_sparse_attn_splitk_reduce_kernel<<<dim3(T, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
    } else {
        qwen4_sparse_attn_batch_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, d_k_caches, d_v_caches, d_selected_groups, out,
            L, d_positions, Hq, Hkv, head_dim, compress_ratio, group_budget, budget);
    }
}

// ---------------------------------------------------------------------------
// 11. Pre-quantized NVFP4_MIXED dense kernels + Q3_G32_SYM_FP8 & 3-Tier Hybrid MoE kernels
// ---------------------------------------------------------------------------
__device__ __constant__ float kQ4Q3LmLutDev[8] = {
    -2.1519460678100586f,
    -1.3439090251922607f,
    -0.7560049891471863f,
    -0.24509400129318237f,
     0.24509400129318237f,
     0.7560049891471863f,
     1.3439090251922607f,
     2.1519460678100586f
};

__device__ __forceinline__ float q4_q3_dot16_dev(
    uint32_t lo, uint32_t hi, const __nv_bfloat16* x) {
    float acc = 0.0f;
    uint32_t c10 = ((lo >> 30) & 3u) | ((hi & 1u) << 2);
    acc = fmaf(kQ4Q3LmLutDev[(lo >>  0) & 7u], __bfloat162float(x[ 0]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >>  3) & 7u], __bfloat162float(x[ 1]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >>  6) & 7u], __bfloat162float(x[ 2]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >>  9) & 7u], __bfloat162float(x[ 3]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 12) & 7u], __bfloat162float(x[ 4]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 15) & 7u], __bfloat162float(x[ 5]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 18) & 7u], __bfloat162float(x[ 6]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 21) & 7u], __bfloat162float(x[ 7]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 24) & 7u], __bfloat162float(x[ 8]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 27) & 7u], __bfloat162float(x[ 9]), acc);
    acc = fmaf(kQ4Q3LmLutDev[c10],             __bfloat162float(x[10]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >>  1) & 7u], __bfloat162float(x[11]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >>  4) & 7u], __bfloat162float(x[12]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >>  7) & 7u], __bfloat162float(x[13]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >> 10) & 7u], __bfloat162float(x[14]), acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >> 13) & 7u], __bfloat162float(x[15]), acc);
    return acc;
}

__device__ __forceinline__ float q4_nvfp4_dot16_dev(
    const uint8_t* w8, const __nv_bfloat16* x) {
    uint2 packed = *reinterpret_cast<const uint2*>(w8);
    float acc = 0.0f;
    uint32_t p0 = packed.x;
    uint32_t p1 = packed.y;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = (p0 >> (i * 8)) & 0xFFu;
        acc = fmaf(q4_e2m1_to_f32(b & 0xFu), __bfloat162float(x[2 * i + 0]), acc);
        acc = fmaf(q4_e2m1_to_f32(b >> 4),   __bfloat162float(x[2 * i + 1]), acc);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = (p1 >> (i * 8)) & 0xFFu;
        acc = fmaf(q4_e2m1_to_f32(b & 0xFu), __bfloat162float(x[8 + 2 * i + 0]), acc);
        acc = fmaf(q4_e2m1_to_f32(b >> 4),   __bfloat162float(x[8 + 2 * i + 1]), acc);
    }
    return acc;
}

__device__ __forceinline__ float q4_q3_dot16_f32_dev(
    uint32_t lo, uint32_t hi, const float* x) {
    float acc = 0.0f;
    uint32_t c10 = ((lo >> 30) & 3u) | ((hi & 1u) << 2);
    acc = fmaf(kQ4Q3LmLutDev[(lo >>  0) & 7u], x[ 0], acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >>  3) & 7u], x[ 1], acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >>  6) & 7u], x[ 2], acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >>  9) & 7u], x[ 3], acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 12) & 7u], x[ 4], acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 15) & 7u], x[ 5], acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 18) & 7u], x[ 6], acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 21) & 7u], x[ 7], acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 24) & 7u], x[ 8], acc);
    acc = fmaf(kQ4Q3LmLutDev[(lo >> 27) & 7u], x[ 9], acc);
    acc = fmaf(kQ4Q3LmLutDev[c10],             x[10], acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >>  1) & 7u], x[11], acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >>  4) & 7u], x[12], acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >>  7) & 7u], x[13], acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >> 10) & 7u], x[14], acc);
    acc = fmaf(kQ4Q3LmLutDev[(hi >> 13) & 7u], x[15], acc);
    return acc;
}

__device__ __forceinline__ float q4_nvfp4_dot16_f32_dev(
    const uint8_t* w8, const float* x) {
    uint2 packed = *reinterpret_cast<const uint2*>(w8);
    float acc = 0.0f;
    uint32_t p0 = packed.x;
    uint32_t p1 = packed.y;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = (p0 >> (i * 8)) & 0xFFu;
        acc = fmaf(q4_e2m1_to_f32(b & 0xFu), x[2 * i + 0], acc);
        acc = fmaf(q4_e2m1_to_f32(b >> 4),   x[2 * i + 1], acc);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = (p1 >> (i * 8)) & 0xFFu;
        acc = fmaf(q4_e2m1_to_f32(b & 0xFu), x[8 + 2 * i + 0], acc);
        acc = fmaf(q4_e2m1_to_f32(b >> 4),   x[8 + 2 * i + 1], acc);
    }
    return acc;
}

__device__ __forceinline__ float q4_nvfp4_dot16_bf16x2_lut_dev(
    uint2 packed, const __nv_bfloat162 b0[4], const __nv_bfloat162 b1[4],
    const uint32_t* __restrict__ s_e2m1_pair) {
    uint32_t p0 = packed.x;
    uint32_t p1 = packed.y;
    uint32_t w00 = s_e2m1_pair[p0 & 0xFFu];
    uint32_t w10 = s_e2m1_pair[p1 & 0xFFu];
    __nv_bfloat162 s0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w00), b0[0]);
    __nv_bfloat162 s1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w10), b1[0]);
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        uint32_t w0 = s_e2m1_pair[(p0 >> (i * 8)) & 0xFFu];
        uint32_t w1 = s_e2m1_pair[(p1 >> (i * 8)) & 0xFFu];
        s0 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&w0), b0[i], s0);
        s1 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&w1), b1[i], s1);
    }
    float2 f0 = __bfloat1622float2(s0);
    float2 f1 = __bfloat1622float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

// Fast decode (M == 1) scaled NVFP4 W4A16 GEMV:
// - 1 KiB shared E2M1x2->BF16x2 pair LUT (1 LDS per 2 FP4 weights instead of ~10 ALU ops)
// - Pure bit-math FP8 E4M3 scale decode (zero software FP8 emulation)
// - Vectorized 128-bit uint4 loads for X kept as BF16x2 reused across ROWS_PER_WARP rows
template <int ROWS_PER_WARP>
__global__ void qwen4_nvfp4_w4a16_scaled_t1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ Y,
    int N, int K) {
    __shared__ uint32_t s_e2m1_pair[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_e2m1_pair[i] = q4_e2m1_nib_to_bf16_u16((uint32_t)i & 0xFu) |
                         (q4_e2m1_nib_to_bf16_u16(((uint32_t)i >> 4) & 0xFu) << 16);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_base = (blockIdx.x * 4 + wid) * ROWS_PER_WARP;
    if (n_base >= N) return;

    int num_groups = K >> 4;
    size_t w_stride = (size_t)(K >> 1);
    size_t s_stride = (size_t)num_groups;

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    const bool full_rows = (n_base + ROWS_PER_WARP <= N);
    for (int g = lane; g < num_groups; g += 32) {
        const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)g * 16);
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        uint2 w8[ROWS_PER_WARP];
        uint8_t sc_u8[ROWS_PER_WARP];
        if (full_rows) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                size_t row = (size_t)(n_base + r);
                w8[r]    = __ldg(reinterpret_cast<const uint2*>(W_fp4 + row * w_stride + (size_t)g * 8));
                sc_u8[r] = __ldg(W_sc + row * s_stride + g);
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                acc[r] = fmaf(q4_nvfp4_dot16_bf16x2_lut_dev(w8[r], b0, b1, s_e2m1_pair),
                              q4_fp8_e4m3_to_f32(sc_u8[r]), acc[r]);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (n_base + r < N) {
                    size_t row = (size_t)(n_base + r);
                    uint2 wr = __ldg(reinterpret_cast<const uint2*>(W_fp4 + row * w_stride + (size_t)g * 8));
                    uint8_t sr = __ldg(W_sc + row * s_stride + g);
                    acc[r] = fmaf(q4_nvfp4_dot16_bf16x2_lut_dev(wr, b0, b1, s_e2m1_pair),
                                  q4_fp8_e4m3_to_f32(sr), acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float v = q4_warp_sum(acc[r]) * global_scale;
        if (lane == 0 && (n_base + r) < N) {
            Y[n_base + r] = __float2bfloat16(v);
        }
    }
}

// Scaled NVFP4 W4A16 GEMM: 4 warps/block, 1 warp per output row n, grid = ((N+3)/4, M)
__global__ void qwen4_nvfp4_w4a16_scaled_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K) {
    __shared__ uint32_t s_e2m1_pair[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_e2m1_pair[i] = q4_e2m1_nib_to_bf16_u16((uint32_t)i & 0xFu) |
                         (q4_e2m1_nib_to_bf16_u16(((uint32_t)i >> 4) & 0xFu) << 16);
    }
    __syncthreads();

    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + wid;
    if (m >= M || n >= N) return;

    int num_groups = K >> 4;
    const __nv_bfloat16* xm = X + (size_t)m * K;
    const uint8_t* wn = W_fp4 + (size_t)n * (K >> 1);
    const uint8_t* sn = W_sc  + (size_t)n * num_groups;

    float acc = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const uint4* xp = reinterpret_cast<const uint4*>(xm + (size_t)g * 16);
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        uint2 w8 = __ldg(reinterpret_cast<const uint2*>(wn + (size_t)g * 8));
        float sc = q4_fp8_e4m3_to_f32(__ldg(&sn[g]));
        acc = fmaf(q4_nvfp4_dot16_bf16x2_lut_dev(w8, b0, b1, s_e2m1_pair), sc, acc);
    }
    acc = q4_warp_sum(acc) * global_scale;
    if (lane == 0) {
        Y[(size_t)m * N + n] = __float2bfloat16(acc);
    }
}

// Small-M (2..8) Scaled NVFP4 W4A16 GEMM: loads W_fp4 & W_sc ONCE per row n and reuses
// decoded BF16x2 weights across all M tokens (critical for speculative verify & DFlash2).
__global__ void qwen4_nvfp4_w4a16_scaled_smallm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K) {
    __shared__ uint32_t s_e2m1_pair[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_e2m1_pair[i] = q4_e2m1_nib_to_bf16_u16((uint32_t)i & 0xFu) |
                         (q4_e2m1_nib_to_bf16_u16(((uint32_t)i >> 4) & 0xFu) << 16);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    int num_groups = K >> 4;
    const uint8_t* wn = W_fp4 + (size_t)n * (K >> 1);
    const uint8_t* sn = W_sc  + (size_t)n * num_groups;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = lane; g < num_groups; g += 32) {
        uint2 w8 = __ldg(reinterpret_cast<const uint2*>(wn + (size_t)g * 8));
        float sc = q4_fp8_e4m3_to_f32(__ldg(&sn[g]));
        __nv_bfloat162 wp[8];
        uint32_t u0 = s_e2m1_pair[w8.x & 0xFFu];
        uint32_t u1 = s_e2m1_pair[(w8.x >> 8) & 0xFFu];
        uint32_t u2 = s_e2m1_pair[(w8.x >> 16) & 0xFFu];
        uint32_t u3 = s_e2m1_pair[(w8.x >> 24) & 0xFFu];
        uint32_t u4 = s_e2m1_pair[w8.y & 0xFFu];
        uint32_t u5 = s_e2m1_pair[(w8.y >> 8) & 0xFFu];
        uint32_t u6 = s_e2m1_pair[(w8.y >> 16) & 0xFFu];
        uint32_t u7 = s_e2m1_pair[(w8.y >> 24) & 0xFFu];
        wp[0] = *reinterpret_cast<const __nv_bfloat162*>(&u0);
        wp[1] = *reinterpret_cast<const __nv_bfloat162*>(&u1);
        wp[2] = *reinterpret_cast<const __nv_bfloat162*>(&u2);
        wp[3] = *reinterpret_cast<const __nv_bfloat162*>(&u3);
        wp[4] = *reinterpret_cast<const __nv_bfloat162*>(&u4);
        wp[5] = *reinterpret_cast<const __nv_bfloat162*>(&u5);
        wp[6] = *reinterpret_cast<const __nv_bfloat162*>(&u6);
        wp[7] = *reinterpret_cast<const __nv_bfloat162*>(&u7);
        for (int m = 0; m < M; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)m * K + (size_t)g * 16);
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            __nv_bfloat162 a0 = __hmul2(wp[0], b0[0]);
            __nv_bfloat162 a1 = __hmul2(wp[4], b1[0]);
            a0 = __hfma2(wp[1], b0[1], a0);
            a1 = __hfma2(wp[5], b1[1], a1);
            a0 = __hfma2(wp[2], b0[2], a0);
            a1 = __hfma2(wp[6], b1[2], a1);
            a0 = __hfma2(wp[3], b0[3], a0);
            a1 = __hfma2(wp[7], b1[3], a1);
            float2 f0 = __bfloat1622float2(a0);
            float2 f1 = __bfloat1622float2(a1);
            acc[m] = fmaf((f0.x + f0.y) + (f1.x + f1.y), sc, acc[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = q4_warp_sum(acc[m]) * global_scale;
        if (lane == 0) {
            Y[(size_t)m * N + n] = __float2bfloat16(s);
        }
    }
}

void launch_qwen4_nvfp4_w4a16_scaled(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_scale,
    float global_scale,
    __nv_bfloat16* out_bf16,
    int M, int N, int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        if (N >= 512) {
            int grid = (N + 15) / 16;
            qwen4_nvfp4_w4a16_scaled_t1_kernel<4><<<grid, 128, 0, stream>>>(
                x, w_fp4, w_scale, global_scale, out_bf16, N, K);
        } else {
            int grid = (N + 3) / 4;
            qwen4_nvfp4_w4a16_scaled_t1_kernel<1><<<grid, 128, 0, stream>>>(
                x, w_fp4, w_scale, global_scale, out_bf16, N, K);
        }
        return;
    }
    if (M <= 8) {
        int grid = (N + 3) / 4;
        qwen4_nvfp4_w4a16_scaled_smallm_kernel<<<grid, 128, 0, stream>>>(
            x, w_fp4, w_scale, global_scale, out_bf16, M, N, K);
        return;
    }
    dim3 grid((N + 3) / 4, M);
    qwen4_nvfp4_w4a16_scaled_kernel<<<grid, 128, 0, stream>>>(
        x, w_fp4, w_scale, global_scale, out_bf16, M, N, K);
}

struct Qwen4Nvfp4MultiArgs {
    const uint8_t* fp4[4];
    const uint8_t* sc[4];
    float gs[4];
    __nv_bfloat16* out[4];
    int N[4];
    int blk_end[4];
    int num_mats;
};

template <int ROWS_PER_WARP>
__global__ void qwen4_nvfp4_w4a16_scaled_multi_t1_kernel(
    const __nv_bfloat16* __restrict__ X,
    Qwen4Nvfp4MultiArgs args,
    int K) {
    __shared__ uint32_t s_e2m1_pair[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_e2m1_pair[i] = q4_e2m1_nib_to_bf16_u16((uint32_t)i & 0xFu) |
                         (q4_e2m1_nib_to_bf16_u16(((uint32_t)i >> 4) & 0xFu) << 16);
    }
    __syncthreads();

    int bx = blockIdx.x;
    int m = 0;
    int local_bx = bx;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.num_mats && bx >= args.blk_end[i]) {
            m = i + 1;
            local_bx = bx - args.blk_end[i];
        }
    }
    if (m >= args.num_mats) return;

    const int N = args.N[m];
    const uint8_t* __restrict__ W_fp4 = args.fp4[m];
    const uint8_t* __restrict__ W_sc  = args.sc[m];
    const float global_scale = args.gs[m];
    __nv_bfloat16* __restrict__ Y = args.out[m];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_base = (local_bx * 4 + wid) * ROWS_PER_WARP;
    if (n_base >= N) return;

    int num_groups = K >> 4;
    size_t w_stride = (size_t)(K >> 1);
    size_t s_stride = (size_t)num_groups;

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    const bool full_rows = (n_base + ROWS_PER_WARP <= N);
    for (int g = lane; g < num_groups; g += 32) {
        const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)g * 16);
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        uint2 w8[ROWS_PER_WARP];
        uint8_t sc_u8[ROWS_PER_WARP];
        if (full_rows) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                size_t row = (size_t)(n_base + r);
                w8[r]    = __ldg(reinterpret_cast<const uint2*>(W_fp4 + row * w_stride + (size_t)g * 8));
                sc_u8[r] = __ldg(W_sc + row * s_stride + g);
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                acc[r] = fmaf(q4_nvfp4_dot16_bf16x2_lut_dev(w8[r], b0, b1, s_e2m1_pair),
                              q4_fp8_e4m3_to_f32(sc_u8[r]), acc[r]);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (n_base + r < N) {
                    size_t row = (size_t)(n_base + r);
                    uint2 wr = __ldg(reinterpret_cast<const uint2*>(W_fp4 + row * w_stride + (size_t)g * 8));
                    uint8_t sr = __ldg(W_sc + row * s_stride + g);
                    acc[r] = fmaf(q4_nvfp4_dot16_bf16x2_lut_dev(wr, b0, b1, s_e2m1_pair),
                                  q4_fp8_e4m3_to_f32(sr), acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float v = q4_warp_sum(acc[r]) * global_scale;
        if (lane == 0 && (n_base + r) < N) {
            Y[n_base + r] = __float2bfloat16(v);
        }
    }
}

void launch_qwen4_nvfp4_w4a16_scaled_multi_t1(
    const __nv_bfloat16* x,
    const Qwen4Nvfp4MatDesc* mats,
    int num_mats,
    int K,
    cudaStream_t stream) {
    if (num_mats <= 0 || num_mats > 4 || K <= 0) return;
    Qwen4Nvfp4MultiArgs args{};
    args.num_mats = num_mats;
    int total_blks = 0;
    for (int i = 0; i < num_mats; ++i) {
        args.fp4[i] = mats[i].fp4;
        args.sc[i]  = mats[i].sc;
        args.gs[i]  = mats[i].global_scale;
        args.out[i] = mats[i].out;
        args.N[i]   = mats[i].N;
        total_blks += (mats[i].N + 15) / 16;
        args.blk_end[i] = total_blks;
    }
    if (total_blks > 0) {
        qwen4_nvfp4_w4a16_scaled_multi_t1_kernel<4><<<total_blks, 128, 0, stream>>>(x, args, K);
    }
}

__global__ void qwen4_bf16_gemv_pair_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W0, __nv_bfloat16* __restrict__ Y0, int N0,
    const __nv_bfloat16* __restrict__ W1, __nv_bfloat16* __restrict__ Y1, int N1,
    int K) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + wid;
    const __nv_bfloat16* W = nullptr;
    __nv_bfloat16* Y = nullptr;
    int row = 0;
    if (idx < N0) {
        W = W0; Y = Y0; row = idx;
    } else if (idx < N0 + N1) {
        W = W1; Y = Y1; row = idx - N0;
    } else {
        return;
    }
    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc = 0.0f;
    for (int i = lane; i < K8; i += 32) {
        uint4 xv = __ldg(&x4[i]);
        uint4 wv = __ldg(&w4[i]);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    acc = q4_warp_sum(acc);
    if (lane == 0) Y[row] = __float2bfloat16(acc);
}

void launch_qwen4_bf16_gemv_pair(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w0, __nv_bfloat16* y0, int N0,
    const __nv_bfloat16* w1, __nv_bfloat16* y1, int N1,
    int K, cudaStream_t stream) {
    int total = N0 + N1;
    if (total <= 0 || K <= 0) return;
    qwen4_bf16_gemv_pair_kernel<<<(total + 3) / 4, 128, 0, stream>>>(x, w0, y0, N0, w1, y1, N1, K);
}

// Resident Q3_G32_SYM_FP8 MoE kernels
__device__ __forceinline__ void q4_load_bf16x16_to_f32(const __nv_bfloat16* __restrict__ p, float out[16]) {
    const uint4* xp = reinterpret_cast<const uint4*>(p);
    uint4 x0 = __ldg(&xp[0]);
    uint4 x1 = __ldg(&xp[1]);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b0[i]);
        out[2 * i + 0] = f0.x;
        out[2 * i + 1] = f0.y;
        float2 f1 = __bfloat1622float2(b1[i]);
        out[8 + 2 * i + 0] = f1.x;
        out[8 + 2 * i + 1] = f1.y;
    }
}

__device__ __forceinline__ float q4_q3_dot16_bf16x2_lut_dev(
    uint32_t lo, uint32_t hi,
    const __nv_bfloat162 b0[4], const __nv_bfloat162 b1[4],
    const uint32_t* __restrict__ s_q3_pair) {
    uint32_t w0 = s_q3_pair[(lo >>  0) & 63u];
    uint32_t w1 = s_q3_pair[(lo >>  6) & 63u];
    uint32_t w2 = s_q3_pair[(lo >> 12) & 63u];
    uint32_t w3 = s_q3_pair[(lo >> 18) & 63u];
    uint32_t w4 = s_q3_pair[(lo >> 24) & 63u];
    uint32_t w5 = s_q3_pair[((lo >> 30) & 3u) | ((hi & 15u) << 2)];
    uint32_t w6 = s_q3_pair[(hi >>  4) & 63u];
    uint32_t w7 = s_q3_pair[(hi >> 10) & 63u];
    __nv_bfloat162 s0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w0), b0[0]);
    __nv_bfloat162 s1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w4), b1[0]);
    s0 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&w1), b0[1], s0);
    s1 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&w5), b1[1], s1);
    s0 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&w2), b0[2], s0);
    s1 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&w6), b1[2], s1);
    s0 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&w3), b0[3], s0);
    s1 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&w7), b1[3], s1);
    float2 f0 = __bfloat1622float2(s0);
    float2 f1 = __bfloat1622float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

// 4 warps/block, ROWS_PER_WARP output rows per warp (reuses x across 4 rows -> 4x less x traffic + 4x MLP)
template <int ROWS_PER_WARP>
__global__ void qwen4_moe_q3_resident_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_buf,
    int T, int D, int inter, int K, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk / K;
    int e_global = topk_ids[tk];
    int e = e_global - e_start;
    if (e < 0 || e >= e_count) return;

    __shared__ uint32_t s_q3_pair[64];
    if (threadIdx.x < 64) {
        __nv_bfloat162 v = __floats2bfloat162_rn(
            kQ4Q3LmLutDev[threadIdx.x & 7u],
            kQ4Q3LmLutDev[(threadIdx.x >> 3) & 7u]);
        s_q3_pair[threadIdx.x] = *reinterpret_cast<const uint32_t*>(&v);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_base = (blockIdx.y * 4 + wid) * ROWS_PER_WARP;
    if (row_base >= inter) return;

    size_t w_stride_row = (size_t)(D >> 3) * 3u;
    size_t sc_stride_row = (size_t)(D >> 5);
    size_t base_w_off = ((size_t)e * inter + row_base) * w_stride_row;
    size_t base_sc_off = ((size_t)e * inter + row_base) * sc_stride_row;
    const __nv_bfloat16* xt = x + (size_t)t * D;

    float acc_g[ROWS_PER_WARP], acc_u[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

    int num_groups = D >> 5;
    const bool full_rows = (row_base + ROWS_PER_WARP <= inter);
    for (int g = lane; g < num_groups; g += 32) {
        const uint4* xp = reinterpret_cast<const uint4*>(xt + g * 32);
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        uint4 x2 = __ldg(&xp[2]);
        uint4 x3 = __ldg(&xp[3]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
        int g3 = g * 3;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            if (full_rows || (row_base + r) < inter) {
                const uint32_t* wg3 = reinterpret_cast<const uint32_t*>(w_gate + base_w_off + (size_t)r * w_stride_row);
                const uint8_t* wg_sc = w_gate_sc + base_sc_off + (size_t)r * sc_stride_row;
                const uint32_t* wu3 = reinterpret_cast<const uint32_t*>(w_up + base_w_off + (size_t)r * w_stride_row);
                const uint8_t* wu_sc = w_up_sc + base_sc_off + (size_t)r * sc_stride_row;
                float sg = q4_fp8_e4m3_to_f32(__ldg(&wg_sc[g]));
                float su = q4_fp8_e4m3_to_f32(__ldg(&wu_sc[g]));
                uint32_t gw0 = __ldg(&wg3[g3 + 0]), gw1 = __ldg(&wg3[g3 + 1]), gw2 = __ldg(&wg3[g3 + 2]);
                uint32_t uw0 = __ldg(&wu3[g3 + 0]), uw1 = __ldg(&wu3[g3 + 1]), uw2 = __ldg(&wu3[g3 + 2]);
                float lg = q4_q3_dot16_bf16x2_lut_dev(gw0, gw1 & 0xFFFFu, b0, b1, s_q3_pair)
                         + q4_q3_dot16_bf16x2_lut_dev((gw1 >> 16) | (gw2 << 16), gw2 >> 16, b2, b3, s_q3_pair);
                float lu = q4_q3_dot16_bf16x2_lut_dev(uw0, uw1 & 0xFFFFu, b0, b1, s_q3_pair)
                         + q4_q3_dot16_bf16x2_lut_dev((uw1 >> 16) | (uw2 << 16), uw2 >> 16, b2, b3, s_q3_pair);
                acc_g[r] = fmaf(lg, sg, acc_g[r]);
                acc_u[r] = fmaf(lu, su, acc_u[r]);
            }
        }
    }
    float ggs = w_gate_gs[e];
    float ugs = w_up_gs[e];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float vg = q4_warp_sum(acc_g[r]) * ggs;
        float vu = q4_warp_sum(acc_u[r]) * ugs;
        if (lane == 0 && (row_base + r) < inter) {
            act_buf[(size_t)tk * inter + row_base + r] = __float2bfloat16(q4_silu(vg) * vu);
        }
    }
}

template <int ROWS_PER_WARP>
__global__ void qwen4_moe_q3_resident_down_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ out,
    int T, int D, int inter, int K, int e_start, int e_count, bool accumulate, float* __restrict__ fp32_accum) {
    __shared__ uint32_t s_q3_pair[64];
    if (threadIdx.x < 64) {
        __nv_bfloat162 v = __floats2bfloat162_rn(
            kQ4Q3LmLutDev[threadIdx.x & 7u],
            kQ4Q3LmLutDev[(threadIdx.x >> 3) & 7u]);
        s_q3_pair[threadIdx.x] = *reinterpret_cast<const uint32_t*>(&v);
    }
    __syncthreads();

    int t = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d_base = (blockIdx.y * 4 + wid) * ROWS_PER_WARP;
    if (t >= T || d_base >= D) return;

    size_t w_stride_row = (size_t)(inter >> 3) * 3u;
    size_t sc_stride_row = (size_t)(inter >> 5);
    int num_groups = inter >> 5;
    const bool full_rows = (d_base + ROWS_PER_WARP <= D);

    float total[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) total[r] = 0.0f;

    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int e = topk_ids[tk] - e_start;
        if (e < 0 || e >= e_count) continue;
        float rw = topk_weights[tk];
        const __nv_bfloat16* at = act_buf + (size_t)tk * inter;
        size_t base_w_off = ((size_t)e * D + d_base) * w_stride_row;
        size_t base_sc_off = ((size_t)e * D + d_base) * sc_stride_row;

        float acc[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

        for (int g = lane; g < num_groups; g += 32) {
            const uint4* ap = reinterpret_cast<const uint4*>(at + g * 32);
            uint4 a0 = __ldg(&ap[0]);
            uint4 a1 = __ldg(&ap[1]);
            uint4 a2 = __ldg(&ap[2]);
            uint4 a3 = __ldg(&ap[3]);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&a3);
            int g3 = g * 3;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (full_rows || (d_base + r) < D) {
                    const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(w_down + base_w_off + (size_t)r * w_stride_row);
                    const uint8_t* wd_sc = w_down_sc + base_sc_off + (size_t)r * sc_stride_row;
                    float sd = q4_fp8_e4m3_to_f32(__ldg(&wd_sc[g]));
                    uint32_t dw0 = __ldg(&wd3[g3 + 0]), dw1 = __ldg(&wd3[g3 + 1]), dw2 = __ldg(&wd3[g3 + 2]);
                    float ld = q4_q3_dot16_bf16x2_lut_dev(dw0, dw1 & 0xFFFFu, b0, b1, s_q3_pair)
                             + q4_q3_dot16_bf16x2_lut_dev((dw1 >> 16) | (dw2 << 16), dw2 >> 16, b2, b3, s_q3_pair);
                    acc[r] = fmaf(ld, sd, acc[r]);
                }
            }
        }
        float dgs = w_down_gs[e] * rw;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            total[r] = fmaf(q4_warp_sum(acc[r]), dgs, total[r]);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int d = d_base + r;
            if (d < D) {
                float v = total[r];
                if (fp32_accum != nullptr) {
                    if (!accumulate) {
                        fp32_accum[(size_t)t * D + d] = v;
                    } else {
                        v += fp32_accum[(size_t)t * D + d];
                        out[(size_t)t * D + d] = __float2bfloat16(v);
                    }
                } else {
                    if (accumulate) v += __bfloat162float(out[(size_t)t * D + d]);
                    out[(size_t)t * D + d] = __float2bfloat16(v);
                }
            }
        }
    }
}

void launch_qwen4_moe_q3_resident(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __nv_bfloat16* act_buf,
    __nv_bfloat16* out,
    int T, int D, int inter, int K,
    cudaStream_t stream,
    int e_start, int e_count, bool accumulate, float* fp32_accum) {
    if (e_count < 0) e_count = 256;
    dim3 g1(T * K, (inter + 15) / 16);
    qwen4_moe_q3_resident_gate_up_kernel<4><<<g1, 128, 0, stream>>>(
        x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
        act_buf, T, D, inter, K, e_start, e_count);
    dim3 g2(T, (D + 15) / 16);
    qwen4_moe_q3_resident_down_kernel<4><<<g2, 128, 0, stream>>>(
        act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs,
        out, T, D, inter, K, e_start, e_count, accumulate, fp32_accum);
}

// Grouped-by-expert Q3_G32_SYM_FP8 prefill kernels: amortize Q3 weight reads across up to BM=8
// tokens routed to the same expert per tile (eliminates ~8x redundant unified-RAM weight reads).
template <int BM>
__global__ void qwen4_moe_q3_prefill_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= inter) return;

    size_t w_stride_row = (size_t)(D >> 3) * 3u;
    size_t sc_stride_row = (size_t)(D >> 5);
    size_t e_w_off = ((size_t)e * inter + row) * w_stride_row;
    size_t e_sc_off = ((size_t)e * inter + row) * sc_stride_row;

    const uint32_t* wg3 = reinterpret_cast<const uint32_t*>(w_gate + e_w_off);
    const uint8_t* wg_sc = w_gate_sc + e_sc_off;
    const uint32_t* wu3 = reinterpret_cast<const uint32_t*>(w_up + e_w_off);
    const uint8_t* wu_sc = w_up_sc + e_sc_off;
    const float gs_g = w_gate_gs[e];
    const float gs_u = w_up_gs[e];
    const int num_groups = D >> 5;

    for (int m0 = 0; m0 < cnt; m0 += BM) {
        int mb = cnt - m0;
        if (mb > BM) mb = BM;
        float acc_g[BM], acc_u[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (int g = lane; g < num_groups; g += 32) {
            float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
            float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
            int g3 = g * 3;
            uint32_t gw0 = wg3[g3 + 0], gw1 = wg3[g3 + 1], gw2 = wg3[g3 + 2];
            uint32_t uw0 = wu3[g3 + 0], uw1 = wu3[g3 + 1], uw2 = wu3[g3 + 2];
            uint32_t gw_lo1 = gw1 & 0xFFFFu, gw_hi0 = (gw1 >> 16) | (gw2 << 16), gw_hi1 = gw2 >> 16;
            uint32_t uw_lo1 = uw1 & 0xFFFFu, uw_hi0 = (uw1 >> 16) | (uw2 << 16), uw_hi1 = uw2 >> 16;
            for (int m = 0; m < mb; ++m) {
                const __nv_bfloat16* xg = x_sorted + (size_t)(start + m0 + m) * D + g * 32;
                float lg = q4_q3_dot16_dev(gw0, gw_lo1, xg) + q4_q3_dot16_dev(gw_hi0, gw_hi1, xg + 16);
                float lu = q4_q3_dot16_dev(uw0, uw_lo1, xg) + q4_q3_dot16_dev(uw_hi0, uw_hi1, xg + 16);
                acc_g[m] = fmaf(lg, sg, acc_g[m]);
                acc_u[m] = fmaf(lu, su, acc_u[m]);
            }
        }
        for (int m = 0; m < mb; ++m) {
            float g_val = q4_warp_sum(acc_g[m]) * gs_g;
            float u_val = q4_warp_sum(acc_u[m]) * gs_u;
            if (lane == 0) {
                act_sorted[(size_t)(start + m0 + m) * inter + row] = __float2bfloat16(q4_silu(g_val) * u_val);
            }
        }
    }
}

template <int BM>
__global__ void qwen4_moe_q3_prefill_down_kernel(
    const __nv_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    size_t w_stride_row = (size_t)(inter >> 3) * 3u;
    size_t sc_stride_row = (size_t)(inter >> 5);
    size_t e_w_off = ((size_t)e * D + d) * w_stride_row;
    size_t e_sc_off = ((size_t)e * D + d) * sc_stride_row;

    const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(w_down + e_w_off);
    const uint8_t* wd_sc = w_down_sc + e_sc_off;
    const float gs_d = w_down_gs[e];
    const int num_groups = inter >> 5;

    for (int m0 = 0; m0 < cnt; m0 += BM) {
        int mb = cnt - m0;
        if (mb > BM) mb = BM;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        for (int g = lane; g < num_groups; g += 32) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            int g3 = g * 3;
            uint32_t dw0 = wd3[g3 + 0], dw1 = wd3[g3 + 1], dw2 = wd3[g3 + 2];
            uint32_t dw_lo1 = dw1 & 0xFFFFu, dw_hi0 = (dw1 >> 16) | (dw2 << 16), dw_hi1 = dw2 >> 16;
            for (int m = 0; m < mb; ++m) {
                const __nv_bfloat16* ag = act_sorted + (size_t)(start + m0 + m) * inter + g * 32;
                float ld = q4_q3_dot16_dev(dw0, dw_lo1, ag) + q4_q3_dot16_dev(dw_hi0, dw_hi1, ag + 16);
                acc[m] = fmaf(ld, sd, acc[m]);
            }
        }
        for (int m = 0; m < mb; ++m) {
            float val = q4_warp_sum(acc[m]) * gs_d;
            if (lane == 0) {
                down_sorted[(size_t)(start + m0 + m) * D + d] = __float2bfloat16(val);
            }
        }
    }
}

__device__ __forceinline__ void q4_dequant_16_q3_to_bf16_vec(
    uint32_t lo, uint32_t hi, float sc, __nv_bfloat16* __restrict__ dst) {
    uint4 out0, out1;
    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    uint32_t c10 = ((lo >> 30) & 3u) | ((hi & 1u) << 2);
    p0[0] = __floats2bfloat162_rn(kQ4Q3LmLutDev[(lo >>  0) & 7u] * sc, kQ4Q3LmLutDev[(lo >>  3) & 7u] * sc);
    p0[1] = __floats2bfloat162_rn(kQ4Q3LmLutDev[(lo >>  6) & 7u] * sc, kQ4Q3LmLutDev[(lo >>  9) & 7u] * sc);
    p0[2] = __floats2bfloat162_rn(kQ4Q3LmLutDev[(lo >> 12) & 7u] * sc, kQ4Q3LmLutDev[(lo >> 15) & 7u] * sc);
    p0[3] = __floats2bfloat162_rn(kQ4Q3LmLutDev[(lo >> 18) & 7u] * sc, kQ4Q3LmLutDev[(lo >> 21) & 7u] * sc);
    p1[0] = __floats2bfloat162_rn(kQ4Q3LmLutDev[(lo >> 24) & 7u] * sc, kQ4Q3LmLutDev[(lo >> 27) & 7u] * sc);
    p1[1] = __floats2bfloat162_rn(kQ4Q3LmLutDev[c10] * sc,             kQ4Q3LmLutDev[(hi >>  1) & 7u] * sc);
    p1[2] = __floats2bfloat162_rn(kQ4Q3LmLutDev[(hi >>  4) & 7u] * sc, kQ4Q3LmLutDev[(hi >>  7) & 7u] * sc);
    p1[3] = __floats2bfloat162_rn(kQ4Q3LmLutDev[(hi >> 10) & 7u] * sc, kQ4Q3LmLutDev[(hi >> 13) & 7u] * sc);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = out0;
    dst4[1] = out1;
}

// Grid: (inter / 32, E), Block: 128 threads (BM=64, BK=64, BN=32; BF16 Tensor Core WMMA on Q3_G32 weights)
__global__ void qwen4_moe_q3_gate_up_wmma_kernel(
    const __nv_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int row0 = blockIdx.x * 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ union {
        struct {
            __nv_bfloat16 s_A[4][64 * 16];
            __nv_bfloat16 s_Wg[4][32 * 16];
            __nv_bfloat16 s_Wu[4][32 * 16];
        } k;
        float s_out[4][256];
    } smem;

    size_t w_stride_row = (size_t)(D >> 3) * 3u;
    size_t sc_stride_row = (size_t)(D >> 5);
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    int num_groups32 = D >> 5;
    int r_w = tid >> 2;
    int kh_w = tid & 3;
    int g32_sub = kh_w >> 1;
    int half16 = kh_w & 1;
    int row_w = row0 + r_w;
    const uint32_t* wg3 = reinterpret_cast<const uint32_t*>(w_gate + ((size_t)e * inter + row_w) * w_stride_row);
    const uint8_t* wg_sc = w_gate_sc + ((size_t)e * inter + row_w) * sc_stride_row;
    const uint32_t* wu3 = reinterpret_cast<const uint32_t*>(w_up + ((size_t)e * inter + row_w) * w_stride_row);
    const uint8_t* wu_sc = w_up_sc + ((size_t)e * inter + row_w) * sc_stride_row;

    for (int m0 = 0; m0 < cnt; m0 += 64) {
        int m_rem = min(64, cnt - m0);
        int n_mtiles = (m_rem + 15) >> 4;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(acc[mt], 0.0f);

        for (int g = 0; g < num_groups32; g += 2) {
            int k0 = g * 32;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int u = step * 128 + tid;
                int m = u >> 3;
                int k8 = u & 7;
                int kh = k8 >> 1;
                int half = k8 & 1;
                uint4* dst4 = reinterpret_cast<uint4*>(smem.k.s_A[kh] + m * 16 + half * 8);
                if (m < m_rem) {
                    *dst4 = *reinterpret_cast<const uint4*>(
                        x_sorted + (size_t)(start + m0 + m) * D + k0 + k8 * 8);
                } else {
                    *dst4 = make_uint4(0, 0, 0, 0);
                }
            }
            {
                int gg = g + g32_sub;
                int g3 = gg * 3;
                float sg = q4_fp8_e4m3_to_f32(wg_sc[gg]);
                float su = q4_fp8_e4m3_to_f32(wu_sc[gg]);
                uint32_t gw0 = wg3[g3 + 0], gw1 = wg3[g3 + 1], gw2 = wg3[g3 + 2];
                uint32_t uw0 = wu3[g3 + 0], uw1 = wu3[g3 + 1], uw2 = wu3[g3 + 2];
                uint32_t glo = half16 ? ((gw1 >> 16) | (gw2 << 16)) : gw0;
                uint32_t ghi = half16 ? (gw2 >> 16) : (gw1 & 0xFFFFu);
                uint32_t ulo = half16 ? ((uw1 >> 16) | (uw2 << 16)) : uw0;
                uint32_t uhi = half16 ? (uw2 >> 16) : (uw1 & 0xFFFFu);
                q4_dequant_16_q3_to_bf16_vec(glo, ghi, sg, smem.k.s_Wg[kh_w] + r_w * 16);
                q4_dequant_16_q3_to_bf16_vec(ulo, uhi, su, smem.k.s_Wu[kh_w] + r_w * 16);
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                const __nv_bfloat16* w_ptr = ((wid < 2) ? smem.k.s_Wg[kh] : smem.k.s_Wu[kh]) + (wid & 1) * 256;
                wmma::load_matrix_sync(b_frag, w_ptr, 16);
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt < n_mtiles) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                        wmma::load_matrix_sync(a_frag, smem.k.s_A[kh] + mt * 256, 16);
                        wmma::mma_sync(acc[mt], a_frag, b_frag, acc[mt]);
                    }
                }
            }
            __syncthreads();
        }

        for (int mt = 0; mt < n_mtiles; ++mt) {
            int mv = min(16, m_rem - mt * 16);
            wmma::store_matrix_sync(smem.s_out[wid], acc[mt], 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < mv * 32; idx += 128) {
                int m = idx >> 5;
                int r = idx & 31;
                int sub = r >> 4;
                int rr = r & 15;
                float gv = smem.s_out[sub][m * 16 + rr] * gs_g;
                float uv = smem.s_out[2 + sub][m * 16 + rr] * gs_u;
                act_sorted[(size_t)(start + m0 + mt * 16 + m) * inter + row0 + r] = __float2bfloat16(q4_silu(gv) * uv);
            }
            __syncthreads();
        }
    }
}

// Grid: (D / 64, E), Block: 128 threads (BM=64, BK=64, BN=64; BF16 Tensor Core WMMA on Q3_G32 weights)
__global__ void qwen4_moe_q3_down_wmma_kernel(
    const __nv_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int d0 = blockIdx.x * 64;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ union {
        struct {
            __nv_bfloat16 s_A[4][64 * 16];
            __nv_bfloat16 s_Wd[4][64 * 16];
        } k;
        float s_out[4][256];
    } smem;

    size_t w_stride_row = (size_t)(inter >> 3) * 3u;
    size_t sc_stride_row = (size_t)(inter >> 5);
    float gs_d = w_down_gs[e];
    int num_groups32 = inter >> 5;
    int r_sub = tid >> 2;
    int kh_w = tid & 3;
    int g32_sub = kh_w >> 1;
    int half16 = kh_w & 1;

    for (int m0 = 0; m0 < cnt; m0 += 64) {
        int m_rem = min(64, cnt - m0);
        int n_mtiles = (m_rem + 15) >> 4;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(acc[mt], 0.0f);

        for (int g = 0; g < num_groups32; g += 2) {
            int k0 = g * 32;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int u = step * 128 + tid;
                int m = u >> 3;
                int k8 = u & 7;
                int kh = k8 >> 1;
                int half = k8 & 1;
                uint4* dst4 = reinterpret_cast<uint4*>(smem.k.s_A[kh] + m * 16 + half * 8);
                if (m < m_rem) {
                    *dst4 = *reinterpret_cast<const uint4*>(
                        act_sorted + (size_t)(start + m0 + m) * inter + k0 + k8 * 8);
                } else {
                    *dst4 = make_uint4(0, 0, 0, 0);
                }
            }
            int gg = g + g32_sub;
            int g3 = gg * 3;
            #pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                int r = rb * 32 + r_sub;
                int d = d0 + r;
                const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(w_down + ((size_t)e * D + d) * w_stride_row);
                float sd = q4_fp8_e4m3_to_f32(w_down_sc[((size_t)e * D + d) * sc_stride_row + gg]);
                uint32_t dw0 = wd3[g3 + 0], dw1 = wd3[g3 + 1], dw2 = wd3[g3 + 2];
                uint32_t dlo = half16 ? ((dw1 >> 16) | (dw2 << 16)) : dw0;
                uint32_t dhi = half16 ? (dw2 >> 16) : (dw1 & 0xFFFFu);
                q4_dequant_16_q3_to_bf16_vec(dlo, dhi, sd, smem.k.s_Wd[kh_w] + r * 16);
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, smem.k.s_Wd[kh] + wid * 256, 16);
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt < n_mtiles) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                        wmma::load_matrix_sync(a_frag, smem.k.s_A[kh] + mt * 256, 16);
                        wmma::mma_sync(acc[mt], a_frag, b_frag, acc[mt]);
                    }
                }
            }
            __syncthreads();
        }

        for (int mt = 0; mt < n_mtiles; ++mt) {
            int mv = min(16, m_rem - mt * 16);
            wmma::store_matrix_sync(smem.s_out[wid], acc[mt], 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < mv * 64; idx += 128) {
                int m = idx >> 6;
                int r = idx & 63;
                int sub = r >> 4;
                int rr = r & 15;
                float v = smem.s_out[sub][m * 16 + rr] * gs_d;
                down_sorted[(size_t)(start + m0 + mt * 16 + m) * D + d0 + r] = __float2bfloat16(v);
            }
            __syncthreads();
        }
    }
}

void launch_qwen4_moe_q3_prefill(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __nv_bfloat16* d_x_sorted, __nv_bfloat16* act_buf, __nv_bfloat16* d_down_sorted,
    __nv_bfloat16* out, int T, int E, int D, int inter, int K,
    cudaStream_t stream,
    int e_start, int e_count) {
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    int TK = T * K;
    cudaMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
    qwen4_moe_count_experts_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(topk_ids, TK, e_start, e_count, d_exp_counts);
    qwen4_moe_prefix_sum_kernel<<<1, 1, 0, stream>>>(d_exp_counts, d_exp_offsets, d_exp_cursors, e_count);
    qwen4_moe_scatter_route_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
        topk_ids, TK, e_start, e_count, d_exp_cursors, d_sorted_tk, d_tk_to_sorted);
    qwen4_moe_gather_x_kernel<<<TK, 256, 0, stream>>>(x, d_sorted_tk, d_exp_offsets, e_count, d_x_sorted, D, K);

    if ((D % 64) == 0 && (inter % 64) == 0) {
        dim3 g1(inter / 32, e_count);
        qwen4_moe_q3_gate_up_wmma_kernel<<<g1, 128, 0, stream>>>(
            d_x_sorted, d_exp_offsets,
            w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
            act_buf, D, inter);

        dim3 g2(D / 64, e_count);
        qwen4_moe_q3_down_wmma_kernel<<<g2, 128, 0, stream>>>(
            act_buf, d_exp_offsets, w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);
    } else {
        dim3 g1((inter + 3) / 4, e_count);
        qwen4_moe_q3_prefill_gate_up_kernel<8><<<g1, 128, 0, stream>>>(
            d_x_sorted, d_exp_offsets,
            w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
            act_buf, D, inter);

        dim3 g2((D + 3) / 4, e_count);
        qwen4_moe_q3_prefill_down_kernel<8><<<g2, 128, 0, stream>>>(
            act_buf, d_exp_offsets, w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);
    }

    dim3 g3(T, (D + 255) / 256);
    qwen4_moe_scatter_add_kernel<<<g3, 256, 0, stream>>>(
        d_down_sorted, d_tk_to_sorted, topk_weights, out, T, D, K);
}

// =========================================================================
// Q2_G32_SYM_FP8 (2.25 bpw Lloyd-Max 4-level LUT, group_size=32) MoE Kernels
// =========================================================================
__device__ __constant__ float kQ4Q2LmLutDev[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};

__device__ __forceinline__ float q4_q2_dot16_dev(uint32_t w32, const __nv_bfloat16* __restrict__ x) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_bfloat162 xv = reinterpret_cast<const __nv_bfloat162*>(x)[i];
        float2 xf = __bfloat1622float2(xv);
        acc = fmaf(kQ4Q2LmLutDev[(w32 >> (4 * i)) & 3u], xf.x, acc);
        acc = fmaf(kQ4Q2LmLutDev[(w32 >> (4 * i + 2)) & 3u], xf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ void q4_dequant_16_q2_to_bf16_vec(
    uint32_t w32, float sc, __nv_bfloat16* __restrict__ dst) {
    uint4 out0, out1;
    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    p0[0] = __floats2bfloat162_rn(kQ4Q2LmLutDev[(w32 >>  0) & 3u] * sc, kQ4Q2LmLutDev[(w32 >>  2) & 3u] * sc);
    p0[1] = __floats2bfloat162_rn(kQ4Q2LmLutDev[(w32 >>  4) & 3u] * sc, kQ4Q2LmLutDev[(w32 >>  6) & 3u] * sc);
    p0[2] = __floats2bfloat162_rn(kQ4Q2LmLutDev[(w32 >>  8) & 3u] * sc, kQ4Q2LmLutDev[(w32 >> 10) & 3u] * sc);
    p0[3] = __floats2bfloat162_rn(kQ4Q2LmLutDev[(w32 >> 12) & 3u] * sc, kQ4Q2LmLutDev[(w32 >> 14) & 3u] * sc);
    p1[0] = __floats2bfloat162_rn(kQ4Q2LmLutDev[(w32 >> 16) & 3u] * sc, kQ4Q2LmLutDev[(w32 >> 18) & 3u] * sc);
    p1[1] = __floats2bfloat162_rn(kQ4Q2LmLutDev[(w32 >> 20) & 3u] * sc, kQ4Q2LmLutDev[(w32 >> 22) & 3u] * sc);
    p1[2] = __floats2bfloat162_rn(kQ4Q2LmLutDev[(w32 >> 24) & 3u] * sc, kQ4Q2LmLutDev[(w32 >> 26) & 3u] * sc);
    p1[3] = __floats2bfloat162_rn(kQ4Q2LmLutDev[(w32 >> 28) & 3u] * sc, kQ4Q2LmLutDev[(w32 >> 30) & 3u] * sc);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = out0;
    dst4[1] = out1;
}

__device__ __forceinline__ float q4_q2_dot16_f32_dev(uint32_t w32, const float* x) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc = fmaf(kQ4Q2LmLutDev[(w32 >> (4 * i)) & 3u],     x[2 * i + 0], acc);
        acc = fmaf(kQ4Q2LmLutDev[(w32 >> (4 * i + 2)) & 3u], x[2 * i + 1], acc);
    }
    return acc;
}

__device__ __forceinline__ float q4_q2_dot16_bf16x2_lut_dev(
    uint32_t w32,
    const __nv_bfloat162 b0[4], const __nv_bfloat162 b1[4],
    const uint32_t* __restrict__ s_q2_pair) {
    uint32_t w00 = s_q2_pair[w32 & 15u];
    uint32_t w10 = s_q2_pair[(w32 >> 16) & 15u];
    __nv_bfloat162 s0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w00), b0[0]);
    __nv_bfloat162 s1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&w10), b1[0]);
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        uint32_t wa = s_q2_pair[(w32 >> (4 * i)) & 15u];
        uint32_t wb = s_q2_pair[(w32 >> (16 + 4 * i)) & 15u];
        s0 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&wa), b0[i], s0);
        s1 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&wb), b1[i], s1);
    }
    float2 f0 = __bfloat1622float2(s0);
    float2 f1 = __bfloat1622float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

template <int ROWS_PER_WARP>
__global__ void qwen4_moe_q2_resident_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_buf,
    int T, int D, int inter, int K, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk / K;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;

    __shared__ uint32_t s_q2_pair[16];
    if (threadIdx.x < 16) {
        __nv_bfloat162 v = __floats2bfloat162_rn(
            kQ4Q2LmLutDev[threadIdx.x & 3u],
            kQ4Q2LmLutDev[(threadIdx.x >> 2) & 3u]);
        s_q2_pair[threadIdx.x] = *reinterpret_cast<const uint32_t*>(&v);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_base = (blockIdx.y * 4 + wid) * ROWS_PER_WARP;
    if (row_base >= inter) return;

    size_t w_stride_row = (size_t)(D >> 2);
    size_t sc_stride_row = (size_t)(D >> 5);
    size_t base_w_off = ((size_t)e * inter + row_base) * w_stride_row;
    size_t base_sc_off = ((size_t)e * inter + row_base) * sc_stride_row;
    const __nv_bfloat16* xt = x + (size_t)t * D;

    float acc_g[ROWS_PER_WARP], acc_u[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

    int num_groups = D >> 5;
    const bool full_rows = (row_base + ROWS_PER_WARP <= inter);
    for (int g = lane; g < num_groups; g += 32) {
        const uint4* xp = reinterpret_cast<const uint4*>(xt + g * 32);
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        uint4 x2 = __ldg(&xp[2]);
        uint4 x3 = __ldg(&xp[3]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            if (full_rows || (row_base + r) < inter) {
                const uint32_t* wg2 = reinterpret_cast<const uint32_t*>(w_gate + base_w_off + (size_t)r * w_stride_row);
                const uint8_t* wg_sc = w_gate_sc + base_sc_off + (size_t)r * sc_stride_row;
                const uint32_t* wu2 = reinterpret_cast<const uint32_t*>(w_up + base_w_off + (size_t)r * w_stride_row);
                const uint8_t* wu_sc = w_up_sc + base_sc_off + (size_t)r * sc_stride_row;
                float sg = q4_fp8_e4m3_to_f32(__ldg(&wg_sc[g]));
                float su = q4_fp8_e4m3_to_f32(__ldg(&wu_sc[g]));
                float lg = q4_q2_dot16_bf16x2_lut_dev(__ldg(&wg2[g * 2]), b0, b1, s_q2_pair)
                         + q4_q2_dot16_bf16x2_lut_dev(__ldg(&wg2[g * 2 + 1]), b2, b3, s_q2_pair);
                float lu = q4_q2_dot16_bf16x2_lut_dev(__ldg(&wu2[g * 2]), b0, b1, s_q2_pair)
                         + q4_q2_dot16_bf16x2_lut_dev(__ldg(&wu2[g * 2 + 1]), b2, b3, s_q2_pair);
                acc_g[r] = fmaf(lg, sg, acc_g[r]);
                acc_u[r] = fmaf(lu, su, acc_u[r]);
            }
        }
    }
    float ggs = w_gate_gs[e];
    float ugs = w_up_gs[e];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float vg = q4_warp_sum(acc_g[r]) * ggs;
        float vu = q4_warp_sum(acc_u[r]) * ugs;
        if (lane == 0 && (row_base + r) < inter) {
            act_buf[(size_t)tk * inter + row_base + r] = __float2bfloat16(q4_silu(vg) * vu);
        }
    }
}

template <int ROWS_PER_WARP>
__global__ void qwen4_moe_q2_resident_down_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ out,
    int T, int D, int inter, int K, int e_start, int e_count, bool accumulate, float* __restrict__ fp32_accum) {
    __shared__ uint32_t s_q2_pair[16];
    if (threadIdx.x < 16) {
        __nv_bfloat162 v = __floats2bfloat162_rn(
            kQ4Q2LmLutDev[threadIdx.x & 3u],
            kQ4Q2LmLutDev[(threadIdx.x >> 2) & 3u]);
        s_q2_pair[threadIdx.x] = *reinterpret_cast<const uint32_t*>(&v);
    }
    __syncthreads();

    int t = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d_base = (blockIdx.y * 4 + wid) * ROWS_PER_WARP;
    if (t >= T || d_base >= D) return;

    size_t w_stride_row = (size_t)(inter >> 2);
    size_t sc_stride_row = (size_t)(inter >> 5);
    int num_groups = inter >> 5;
    const bool full_rows = (d_base + ROWS_PER_WARP <= D);

    float total[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) total[r] = 0.0f;

    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int e = topk_ids[tk] - e_start;
        if (e < 0 || e >= e_count) continue;
        float rw = topk_weights[tk];
        const __nv_bfloat16* at = act_buf + (size_t)tk * inter;
        size_t base_w_off = ((size_t)e * D + d_base) * w_stride_row;
        size_t base_sc_off = ((size_t)e * D + d_base) * sc_stride_row;

        float acc[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

        for (int g = lane; g < num_groups; g += 32) {
            const uint4* ap = reinterpret_cast<const uint4*>(at + g * 32);
            uint4 a0 = __ldg(&ap[0]);
            uint4 a1 = __ldg(&ap[1]);
            uint4 a2 = __ldg(&ap[2]);
            uint4 a3 = __ldg(&ap[3]);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&a3);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (full_rows || (d_base + r) < D) {
                    const uint32_t* wd2 = reinterpret_cast<const uint32_t*>(w_down + base_w_off + (size_t)r * w_stride_row);
                    const uint8_t* wd_sc = w_down_sc + base_sc_off + (size_t)r * sc_stride_row;
                    float sd = q4_fp8_e4m3_to_f32(__ldg(&wd_sc[g]));
                    float ld = q4_q2_dot16_bf16x2_lut_dev(__ldg(&wd2[g * 2]), b0, b1, s_q2_pair)
                             + q4_q2_dot16_bf16x2_lut_dev(__ldg(&wd2[g * 2 + 1]), b2, b3, s_q2_pair);
                    acc[r] = fmaf(ld, sd, acc[r]);
                }
            }
        }
        float dgs = w_down_gs[e] * rw;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            total[r] = fmaf(q4_warp_sum(acc[r]), dgs, total[r]);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int d = d_base + r;
            if (d < D) {
                float v = total[r];
                if (fp32_accum != nullptr) {
                    if (!accumulate) {
                        fp32_accum[(size_t)t * D + d] = v;
                    } else {
                        v += fp32_accum[(size_t)t * D + d];
                        out[(size_t)t * D + d] = __float2bfloat16(v);
                    }
                } else {
                    if (accumulate) v += __bfloat162float(out[(size_t)t * D + d]);
                    out[(size_t)t * D + d] = __float2bfloat16(v);
                }
            }
        }
    }
}

void launch_qwen4_moe_q2_resident(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __nv_bfloat16* act_buf,
    __nv_bfloat16* out,
    int T, int D, int inter, int K,
    cudaStream_t stream,
    int e_start, int e_count, bool accumulate, float* fp32_accum) {
    if (e_count < 0) e_count = 256;
    dim3 g1(T * K, (inter + 15) / 16);
    qwen4_moe_q2_resident_gate_up_kernel<4><<<g1, 128, 0, stream>>>(
        x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
        act_buf, T, D, inter, K, e_start, e_count);
    dim3 g2(T, (D + 15) / 16);
    qwen4_moe_q2_resident_down_kernel<4><<<g2, 128, 0, stream>>>(
        act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs,
        out, T, D, inter, K, e_start, e_count, accumulate, fp32_accum);
}

__global__ void qwen4_moe_q2_gate_up_wmma_kernel(
    const __nv_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int row0 = blockIdx.x * 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ union {
        struct {
            __nv_bfloat16 s_A[4][64 * 16];
            __nv_bfloat16 s_Wg[4][32 * 16];
            __nv_bfloat16 s_Wu[4][32 * 16];
        } k;
        float s_out[4][256];
    } smem;

    size_t w_stride_row = (size_t)(D >> 2);
    size_t sc_stride_row = (size_t)(D >> 5);
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    int num_groups32 = D >> 5;
    int r_w = tid >> 2;
    int kh_w = tid & 3;
    int g32_sub = kh_w >> 1;
    int half16 = kh_w & 1;
    int row_w = row0 + r_w;
    const uint32_t* wg2 = reinterpret_cast<const uint32_t*>(w_gate + ((size_t)e * inter + row_w) * w_stride_row);
    const uint8_t* wg_sc = w_gate_sc + ((size_t)e * inter + row_w) * sc_stride_row;
    const uint32_t* wu2 = reinterpret_cast<const uint32_t*>(w_up + ((size_t)e * inter + row_w) * w_stride_row);
    const uint8_t* wu_sc = w_up_sc + ((size_t)e * inter + row_w) * sc_stride_row;

    for (int m0 = 0; m0 < cnt; m0 += 64) {
        int m_rem = min(64, cnt - m0);
        int n_mtiles = (m_rem + 15) >> 4;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(acc[mt], 0.0f);

        for (int g = 0; g < num_groups32; g += 2) {
            int k0 = g * 32;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int u = step * 128 + tid;
                int m = u >> 3;
                int k8 = u & 7;
                int kh = k8 >> 1;
                int half = k8 & 1;
                uint4* dst4 = reinterpret_cast<uint4*>(smem.k.s_A[kh] + m * 16 + half * 8);
                if (m < m_rem) {
                    *dst4 = *reinterpret_cast<const uint4*>(
                        x_sorted + (size_t)(start + m0 + m) * D + k0 + k8 * 8);
                } else {
                    *dst4 = make_uint4(0, 0, 0, 0);
                }
            }
            {
                int gg = g + g32_sub;
                float sg = q4_fp8_e4m3_to_f32(wg_sc[gg]);
                float su = q4_fp8_e4m3_to_f32(wu_sc[gg]);
                q4_dequant_16_q2_to_bf16_vec(wg2[gg * 2 + half16], sg, smem.k.s_Wg[kh_w] + r_w * 16);
                q4_dequant_16_q2_to_bf16_vec(wu2[gg * 2 + half16], su, smem.k.s_Wu[kh_w] + r_w * 16);
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                const __nv_bfloat16* w_ptr = ((wid < 2) ? smem.k.s_Wg[kh] : smem.k.s_Wu[kh]) + (wid & 1) * 256;
                wmma::load_matrix_sync(b_frag, w_ptr, 16);
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt < n_mtiles) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                        wmma::load_matrix_sync(a_frag, smem.k.s_A[kh] + mt * 256, 16);
                        wmma::mma_sync(acc[mt], a_frag, b_frag, acc[mt]);
                    }
                }
            }
            __syncthreads();
        }

        for (int mt = 0; mt < n_mtiles; ++mt) {
            int mv = min(16, m_rem - mt * 16);
            wmma::store_matrix_sync(smem.s_out[wid], acc[mt], 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < mv * 32; idx += 128) {
                int m = idx >> 5;
                int r = idx & 31;
                int sub = r >> 4;
                int rr = r & 15;
                float gv = smem.s_out[sub][m * 16 + rr] * gs_g;
                float uv = smem.s_out[2 + sub][m * 16 + rr] * gs_u;
                act_sorted[(size_t)(start + m0 + mt * 16 + m) * inter + row0 + r] = __float2bfloat16(q4_silu(gv) * uv);
            }
            __syncthreads();
        }
    }
}

__global__ void qwen4_moe_q2_down_wmma_kernel(
    const __nv_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.y;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int d0 = blockIdx.x * 64;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ union {
        struct {
            __nv_bfloat16 s_A[4][64 * 16];
            __nv_bfloat16 s_Wd[4][64 * 16];
        } k;
        float s_out[4][256];
    } smem;

    size_t w_stride_row = (size_t)(inter >> 2);
    size_t sc_stride_row = (size_t)(inter >> 5);
    float gs_d = w_down_gs[e];
    int num_groups32 = inter >> 5;
    int r_sub = tid >> 2;
    int kh_w = tid & 3;
    int g32_sub = kh_w >> 1;
    int half16 = kh_w & 1;

    for (int m0 = 0; m0 < cnt; m0 += 64) {
        int m_rem = min(64, cnt - m0);
        int n_mtiles = (m_rem + 15) >> 4;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(acc[mt], 0.0f);

        for (int g = 0; g < num_groups32; g += 2) {
            int k0 = g * 32;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int u = step * 128 + tid;
                int m = u >> 3;
                int k8 = u & 7;
                int kh = k8 >> 1;
                int half = k8 & 1;
                uint4* dst4 = reinterpret_cast<uint4*>(smem.k.s_A[kh] + m * 16 + half * 8);
                if (m < m_rem) {
                    *dst4 = *reinterpret_cast<const uint4*>(
                        act_sorted + (size_t)(start + m0 + m) * inter + k0 + k8 * 8);
                } else {
                    *dst4 = make_uint4(0, 0, 0, 0);
                }
            }
            int gg = g + g32_sub;
            #pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                int r = rb * 32 + r_sub;
                int d = d0 + r;
                const uint32_t* wd2 = reinterpret_cast<const uint32_t*>(w_down + ((size_t)e * D + d) * w_stride_row);
                float sd = q4_fp8_e4m3_to_f32(w_down_sc[((size_t)e * D + d) * sc_stride_row + gg]);
                q4_dequant_16_q2_to_bf16_vec(wd2[gg * 2 + half16], sd, smem.k.s_Wd[kh_w] + r * 16);
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, smem.k.s_Wd[kh] + wid * 256, 16);
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt < n_mtiles) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                        wmma::load_matrix_sync(a_frag, smem.k.s_A[kh] + mt * 256, 16);
                        wmma::mma_sync(acc[mt], a_frag, b_frag, acc[mt]);
                    }
                }
            }
            __syncthreads();
        }

        for (int mt = 0; mt < n_mtiles; ++mt) {
            int mv = min(16, m_rem - mt * 16);
            wmma::store_matrix_sync(smem.s_out[wid], acc[mt], 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < mv * 64; idx += 128) {
                int m = idx >> 6;
                int r = idx & 63;
                int sub = r >> 4;
                int rr = r & 15;
                float v = smem.s_out[sub][m * 16 + rr] * gs_d;
                down_sorted[(size_t)(start + m0 + mt * 16 + m) * D + d0 + r] = __float2bfloat16(v);
            }
            __syncthreads();
        }
    }
}

void launch_qwen4_moe_q2_prefill(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __nv_bfloat16* d_x_sorted, __nv_bfloat16* act_buf, __nv_bfloat16* d_down_sorted,
    __nv_bfloat16* out, int T, int E, int D, int inter, int K,
    cudaStream_t stream,
    int e_start, int e_count) {
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    int TK = T * K;
    cudaMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
    qwen4_moe_count_experts_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(topk_ids, TK, e_start, e_count, d_exp_counts);
    qwen4_moe_prefix_sum_kernel<<<1, 1, 0, stream>>>(d_exp_counts, d_exp_offsets, d_exp_cursors, e_count);
    qwen4_moe_scatter_route_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
        topk_ids, TK, e_start, e_count, d_exp_cursors, d_sorted_tk, d_tk_to_sorted);
    qwen4_moe_gather_x_kernel<<<TK, 256, 0, stream>>>(x, d_sorted_tk, d_exp_offsets, e_count, d_x_sorted, D, K);

    dim3 g1(inter / 32, e_count);
    qwen4_moe_q2_gate_up_wmma_kernel<<<g1, 128, 0, stream>>>(
        d_x_sorted, d_exp_offsets,
        w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
        act_buf, D, inter);

    dim3 g2(D / 64, e_count);
    qwen4_moe_q2_down_wmma_kernel<<<g2, 128, 0, stream>>>(
        act_buf, d_exp_offsets, w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);

    dim3 g3(T, (D + 255) / 256);
    qwen4_moe_scatter_add_kernel<<<g3, 256, 0, stream>>>(
        d_down_sorted, d_tk_to_sorted, topk_weights, out, T, D, K);
}

// Tiered 3-Tier Hybrid MoE kernels (slot-indexed contiguous VRAM pool / PCIe staging)
// Uses FP32 intermediate SwiGLU activations and FP32 accumulation across VRAM/CPU/PCIe waves
// to eliminate multi-wave BF16 truncation drift and match CPU FP32 precision.
__global__ void qwen4_moe_tiered_gate_up_kernel(
    bool is_q3,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ pool,
    Qwen4TieredOffsets off,
    const int32_t* __restrict__ job_tokens,
    const int32_t* __restrict__ job_slots,
    float* __restrict__ act_buf_f32,
    int num_jobs, int D, int inter) {
    int job = blockIdx.x;
    if (job >= num_jobs) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + wid;
    if (row >= inter) return;

    int t = job_tokens[job];
    int slot = job_slots[job];
    const uint8_t* sb = pool + (size_t)slot * off.slot_stride;
    const float* gs = reinterpret_cast<const float*>(sb + off.off_gs);
    const __nv_bfloat16* xt = x + (size_t)t * D;

    float acc_g = 0.0f, acc_u = 0.0f;
    if (is_q3) {
        size_t w_stride = (size_t)(D >> 3) * 3u;
        size_t sc_stride = (size_t)(D >> 5);
        const uint32_t* wg3 = reinterpret_cast<const uint32_t*>(sb + off.off_gate_w + (size_t)row * w_stride);
        const uint8_t* wg_sc = sb + off.off_gate_sc + (size_t)row * sc_stride;
        const uint32_t* wu3 = reinterpret_cast<const uint32_t*>(sb + off.off_up_w + (size_t)row * w_stride);
        const uint8_t* wu_sc = sb + off.off_up_sc + (size_t)row * sc_stride;
        int num_groups = D >> 5;
        for (int g = lane; g < num_groups; g += 32) {
            float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
            float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
            int g3 = g * 3;
            uint32_t gw0 = wg3[g3 + 0], gw1 = wg3[g3 + 1], gw2 = wg3[g3 + 2];
            uint32_t uw0 = wu3[g3 + 0], uw1 = wu3[g3 + 1], uw2 = wu3[g3 + 2];
            const __nv_bfloat16* xg = xt + g * 32;
            float lg = q4_q3_dot16_dev(gw0, gw1 & 0xFFFFu, xg)
                     + q4_q3_dot16_dev((gw1 >> 16) | (gw2 << 16), gw2 >> 16, xg + 16);
            float lu = q4_q3_dot16_dev(uw0, uw1 & 0xFFFFu, xg)
                     + q4_q3_dot16_dev((uw1 >> 16) | (uw2 << 16), uw2 >> 16, xg + 16);
            acc_g = fmaf(lg, sg, acc_g);
            acc_u = fmaf(lu, su, acc_u);
        }
    } else {
        size_t w_stride = (size_t)(D >> 1);
        size_t sc_stride = (size_t)(D >> 4);
        const uint8_t* wg = sb + off.off_gate_w + (size_t)row * w_stride;
        const uint8_t* wg_sc = sb + off.off_gate_sc + (size_t)row * sc_stride;
        const uint8_t* wu = sb + off.off_up_w + (size_t)row * w_stride;
        const uint8_t* wu_sc = sb + off.off_up_sc + (size_t)row * sc_stride;
        int num_groups = D >> 4;
        for (int g = lane; g < num_groups; g += 32) {
            float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
            float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
            const __nv_bfloat16* xg = xt + g * 16;
            acc_g = fmaf(q4_nvfp4_dot16_dev(wg + (size_t)g * 8, xg), sg, acc_g);
            acc_u = fmaf(q4_nvfp4_dot16_dev(wu + (size_t)g * 8, xg), su, acc_u);
        }
    }
    acc_g = q4_warp_sum(acc_g) * gs[0];
    acc_u = q4_warp_sum(acc_u) * gs[1];
    if (lane == 0) {
        act_buf_f32[(size_t)job * inter + row] = q4_silu(acc_g) * acc_u;
    }
}

__global__ void qwen4_moe_tiered_down_kernel(
    bool is_q3,
    const float* __restrict__ act_buf_f32,
    const uint8_t* __restrict__ pool,
    Qwen4TieredOffsets off,
    const int32_t* __restrict__ job_slots,
    const float* __restrict__ job_weights,
    const int32_t* __restrict__ tok_offsets,
    float* __restrict__ out_f32,
    bool add_to_out,
    int T, int D, int inter) {
    int t = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + wid;
    if (t >= T || d >= D) return;

    int j0 = tok_offsets[t];
    int j1 = tok_offsets[t + 1];
    if (j0 >= j1) {
        if (!add_to_out && lane == 0) out_f32[(size_t)t * D + d] = 0.0f;
        return;
    }

    float total = 0.0f;
    for (int job = j0; job < j1; ++job) {
        int slot = job_slots[job];
        float rw = job_weights[job];
        const uint8_t* sb = pool + (size_t)slot * off.slot_stride;
        const float* gs = reinterpret_cast<const float*>(sb + off.off_gs);
        const float* at = act_buf_f32 + (size_t)job * inter;

        float acc = 0.0f;
        if (is_q3) {
            size_t w_stride = (size_t)(inter >> 3) * 3u;
            size_t sc_stride = (size_t)(inter >> 5);
            const uint32_t* wd3 = reinterpret_cast<const uint32_t*>(sb + off.off_down_w + (size_t)d * w_stride);
            const uint8_t* wd_sc = sb + off.off_down_sc + (size_t)d * sc_stride;
            int num_groups = inter >> 5;
            for (int g = lane; g < num_groups; g += 32) {
                float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
                int g3 = g * 3;
                uint32_t dw0 = wd3[g3 + 0], dw1 = wd3[g3 + 1], dw2 = wd3[g3 + 2];
                const float* ag = at + g * 32;
                float ld = q4_q3_dot16_f32_dev(dw0, dw1 & 0xFFFFu, ag)
                         + q4_q3_dot16_f32_dev((dw1 >> 16) | (dw2 << 16), dw2 >> 16, ag + 16);
                acc = fmaf(ld, sd, acc);
            }
        } else {
            size_t w_stride = (size_t)(inter >> 1);
            size_t sc_stride = (size_t)(inter >> 4);
            const uint8_t* wd = sb + off.off_down_w + (size_t)d * w_stride;
            const uint8_t* wd_sc = sb + off.off_down_sc + (size_t)d * sc_stride;
            int num_groups = inter >> 4;
            for (int g = lane; g < num_groups; g += 32) {
                float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
                const float* ag = at + g * 16;
                acc = fmaf(q4_nvfp4_dot16_f32_dev(wd + (size_t)g * 8, ag), sd, acc);
            }
        }
        acc = q4_warp_sum(acc) * gs[2];
        total = fmaf(acc, rw, total);
    }
    if (lane == 0) {
        size_t oidx = (size_t)t * D + d;
        if (add_to_out) {
            total += out_f32[oidx];
        }
        out_f32[oidx] = total;
    }
}

void launch_qwen4_moe_tiered(
    bool is_q3,
    const __nv_bfloat16* x,
    const uint8_t* d_pool_base,
    const Qwen4TieredOffsets& off,
    const int32_t* d_job_tokens,
    const int32_t* d_job_slots,
    const float* d_job_weights,
    const int32_t* d_tok_offsets,
    int num_jobs, int T, int D, int inter,
    float* act_buf_f32,
    float* out_f32,
    bool add_to_out,
    cudaStream_t stream) {
    if (num_jobs > 0) {
        dim3 g1(num_jobs, (inter + 3) / 4);
        qwen4_moe_tiered_gate_up_kernel<<<g1, 128, 0, stream>>>(
            is_q3, x, d_pool_base, off, d_job_tokens, d_job_slots, act_buf_f32, num_jobs, D, inter);
    }
    dim3 g2(T, (D + 3) / 4);
    qwen4_moe_tiered_down_kernel<<<g2, 128, 0, stream>>>(
        is_q3, act_buf_f32, d_pool_base, off, d_job_slots, d_job_weights, d_tok_offsets,
        out_f32, add_to_out, T, D, inter);
}

__global__ void qwen4_bf16_add_inplace_ext_kernel(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

void launch_qwen4_bf16_add_inplace_ext(
    __nv_bfloat16* dst, const __nv_bfloat16* src, int n, cudaStream_t stream) {
    if (n <= 0) return;
    qwen4_bf16_add_inplace_ext_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, n);
}

__global__ void qwen4_f32_add_inplace_ext_kernel(
    float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += src[i];
    }
}

void launch_qwen4_f32_add_inplace_ext(
    float* dst, const float* src, int n, cudaStream_t stream) {
    if (n <= 0) return;
    qwen4_f32_add_inplace_ext_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, n);
}

__global__ void qwen4_f32_to_bf16_ext_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

void launch_qwen4_f32_to_bf16_ext(
    const float* src, __nv_bfloat16* dst, int n, cudaStream_t stream) {
    if (n <= 0) return;
    qwen4_f32_to_bf16_ext_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
}

// ============================================================================
// Adaptive-Loop Sidecar CUDA Kernels
// ============================================================================

__device__ __forceinline__ float q4_loop_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void qwen4_loop_entry_prep_kernel(
    const __nv_bfloat16* __restrict__ anchor,
    const __nv_bfloat16* __restrict__ s_prev,
    const float* __restrict__ norm_s_w,
    const float* __restrict__ norm_a_w,
    float* __restrict__ cat_out,
    float* __restrict__ s_hat_out,
    float* __restrict__ af_rms_out,
    int T, int hc, int H, float eps, int mul_ref_rms)
{
    int tok = blockIdx.x;
    int c = blockIdx.y;
    if (tok >= T || c >= hc) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int SD = hc * H;
    int64_t base = (int64_t)tok * SD + (int64_t)c * H;
    int w_base = c * H;

    float sq_s = 0.0f, sq_a = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float sv = __bfloat162float(s_prev[base + d]);
        float av = __bfloat162float(anchor[base + d]);
        sq_s += sv * sv;
        sq_a += av * av;
    }
    sq_s = q4_loop_warp_sum(sq_s);
    sq_a = q4_loop_warp_sum(sq_a);
    __shared__ float sm_s[8], sm_a[8];
    if (lane == 0) { sm_s[wid] = sq_s; sm_a[wid] = sq_a; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, ta = 0.0f;
        for (int i = 0; i < 8; ++i) { ts += sm_s[i]; ta += sm_a[i]; }
        sm_s[0] = rsqrtf(ts / (float)H + eps);
        float a_mean = ta / (float)H + eps;
        sm_a[0] = rsqrtf(a_mean);
        sm_a[1] = sqrtf(a_mean);
        af_rms_out[(int64_t)tok * hc + c] = sm_a[1];
    }
    __syncthreads();
    float inv_s = sm_s[0], inv_a = sm_a[0], af_rms = sm_a[1];

    int64_t cat_ns_base = (int64_t)tok * (2 * SD) + (int64_t)c * H;
    int64_t cat_na_base = cat_ns_base + SD;
    float sq_ns = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float sv = __bfloat162float(s_prev[base + d]);
        float av = __bfloat162float(anchor[base + d]);
        float ns_v = sv * inv_s * norm_s_w[w_base + d];
        float na_v = av * inv_a * norm_a_w[w_base + d];
        cat_out[cat_ns_base + d] = ns_v;
        cat_out[cat_na_base + d] = na_v;
        sq_ns += ns_v * ns_v;
    }
    sq_ns = q4_loop_warp_sum(sq_ns);
    __shared__ float sm_ns[8];
    if (lane == 0) sm_ns[wid] = sq_ns;
    __syncthreads();
    if (tid == 0) {
        float tns = 0.0f;
        for (int i = 0; i < 8; ++i) tns += sm_ns[i];
        float ns_rms = sqrtf(tns / (float)H + eps);
        sm_ns[0] = mul_ref_rms ? af_rms : (af_rms / ns_rms);
    }
    __syncthreads();
    float s_scale = sm_ns[0];
    for (int d = tid; d < H; d += 256) {
        s_hat_out[base + d] = cat_out[cat_ns_base + d] * s_scale;
    }
}

__global__ void qwen4_loop_bf16w_f32io_proj_kernel(
    const float* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y,
    int T, int N, int K)
{
    int n = blockIdx.x;
    int t0 = blockIdx.y * 8;
    if (n >= N || t0 >= T) return;
    int nt = (T - t0) < 8 ? (T - t0) : 8;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const __nv_bfloat16* w_row = W + (int64_t)n * K;
    __shared__ float sm[8][4];

    if (nt == 1) {
        const float* x0 = X + (int64_t)t0 * K;
        float a0 = 0.0f;
        for (int k = tid * 4; k < K; k += 128 * 4) {
            float4 xv = *reinterpret_cast<const float4*>(x0 + k);
            uint2 wbits = *reinterpret_cast<const uint2*>(w_row + k);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wbits);
            a0 += xv.x * __bfloat162float(wb[0]) + xv.y * __bfloat162float(wb[1])
                + xv.z * __bfloat162float(wb[2]) + xv.w * __bfloat162float(wb[3]);
        }
        a0 = q4_loop_warp_sum(a0);
        if (lane == 0) sm[0][wid] = a0;
        __syncthreads();
        if (tid == 0) Y[(int64_t)t0 * N + n] = (sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3]);
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = tid * 4; k < K; k += 128 * 4) {
        uint2 wbits = *reinterpret_cast<const uint2*>(w_row + k);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wbits);
        float w0 = __bfloat162float(wb[0]), w1 = __bfloat162float(wb[1]);
        float w2 = __bfloat162float(wb[2]), w3 = __bfloat162float(wb[3]);
        for (int b = 0; b < nt; ++b) {
            float4 xv = *reinterpret_cast<const float4*>(X + (int64_t)(t0 + b) * K + k);
            acc[b] += xv.x * w0 + xv.y * w1 + xv.z * w2 + xv.w * w3;
        }
    }
    for (int b = 0; b < nt; ++b) {
        float s = q4_loop_warp_sum(acc[b]);
        if (lane == 0) sm[b][wid] = s;
    }
    __syncthreads();
    if (tid < nt) {
        Y[(int64_t)(t0 + tid) * N + n] = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
    }
}

__global__ void qwen4_loop_entry_combine_kernel(
    const __nv_bfloat16* __restrict__ anchor,
    const float* __restrict__ s_hat,
    const float* __restrict__ delta,
    const float* __restrict__ af_rms,
    const float* __restrict__ gs_tanh,
    const float* __restrict__ gm_eff,
    __nv_bfloat16* __restrict__ out,
    int T, int hc, int H, float eps, int delta_rms_match)
{
    int tok = blockIdx.x;
    int c = blockIdx.y;
    if (tok >= T || c >= hc) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int SD = hc * H;
    int64_t base = (int64_t)tok * SD + (int64_t)c * H;
    int w_base = c * H;

    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sq_d = 0.0f;
        for (int d = tid; d < H; d += 256) {
            float dv = delta[base + d];
            sq_d += dv * dv;
        }
        sq_d = q4_loop_warp_sum(sq_d);
        __shared__ float sm[8];
        if (lane == 0) sm[wid] = sq_d;
        __syncthreads();
        if (tid == 0) {
            float td = 0.0f;
            for (int i = 0; i < 8; ++i) td += sm[i];
            sm[0] = af_rms[(int64_t)tok * hc + c] / sqrtf(td / (float)H + eps);
        }
        __syncthreads();
        d_scale = sm[0];
    }
    for (int d = tid; d < H; d += 256) {
        float av = __bfloat162float(anchor[base + d]);
        float sh = s_hat[base + d];
        float dv = delta[base + d] * d_scale;
        out[base + d] = __float2bfloat16(av + gs_tanh[w_base + d] * (sh - av) + gm_eff[w_base + d] * dv);
    }
}

__global__ void qwen4_loop_mixer_norm_kernel(
    const __nv_bfloat16* __restrict__ m_prev,
    const float* __restrict__ norm_w,
    float* __restrict__ u_out,
    int T, int hc, int H, float eps)
{
    int tok = blockIdx.x;
    int c = blockIdx.y;
    if (tok >= T || c >= hc) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int SD = hc * H;
    int64_t base = (int64_t)tok * SD + (int64_t)c * H;
    int w_base = c * H;

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float v = __bfloat162float(m_prev[base + d]);
        sq += v * v;
    }
    sq = q4_loop_warp_sum(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i) t += sm[i];
        sm[0] = rsqrtf(t / (float)H + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int d = tid; d < H; d += 256) {
        u_out[base + d] = __bfloat162float(m_prev[base + d]) * inv * norm_w[w_base + d];
    }
}

__global__ void qwen4_loop_mixer_combine_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ g_eff,
    const float* __restrict__ dk_eff,
    int T, int hc, int H, float eps, int delta_rms_match)
{
    int tok = blockIdx.x;
    int c = blockIdx.y;
    if (tok >= T || c >= hc) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int SD = hc * H;
    int64_t base = (int64_t)tok * SD + (int64_t)c * H;
    int w_base = c * H;

    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sq_x = 0.0f, sq_d = 0.0f;
        for (int d = tid; d < H; d += 256) {
            float xv = __bfloat162float(x[base + d]);
            float dv = delta[base + d];
            sq_x += xv * xv;
            sq_d += dv * dv;
        }
        sq_x = q4_loop_warp_sum(sq_x);
        sq_d = q4_loop_warp_sum(sq_d);
        __shared__ float sm_x[8], sm_d[8];
        if (lane == 0) { sm_x[wid] = sq_x; sm_d[wid] = sq_d; }
        __syncthreads();
        if (tid == 0) {
            float tx = 0.0f, td = 0.0f;
            for (int i = 0; i < 8; ++i) { tx += sm_x[i]; td += sm_d[i]; }
            sm_x[0] = sqrtf(tx / (float)H + eps) / sqrtf(td / (float)H + eps);
        }
        __syncthreads();
        d_scale = sm_x[0];
    }
    for (int d = tid; d < H; d += 256) {
        float xv = __bfloat162float(x[base + d]);
        float dv = delta[base + d] * d_scale;
        x[base + d] = __float2bfloat16(xv + dk_eff[w_base + d] * xv + g_eff[w_base + d] * dv);
    }
}

__global__ void qwen4_loop_hc_syndrome_kernel(
    const __nv_bfloat16* __restrict__ h,
    float* __restrict__ syndrome,
    int T, int hc, int H)
{
    int tok = blockIdx.x;
    if (tok >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int SD = hc * H;
    int64_t base = (int64_t)tok * SD;

    __shared__ float inv_norm[8];
    __shared__ float sm[8];
    for (int c = 0; c < hc; ++c) {
        float sq = 0.0f;
        int64_t cbase = base + (int64_t)c * H;
        for (int d = tid; d < H; d += 256) {
            float v = __bfloat162float(h[cbase + d]);
            sq += v * v;
        }
        sq = q4_loop_warp_sum(sq);
        if (lane == 0) sm[wid] = sq;
        __syncthreads();
        if (tid == 0) {
            float t = 0.0f;
            for (int i = 0; i < 8; ++i) t += sm[i];
            inv_norm[c] = 1.0f / (sqrtf(t) + 1e-8f);
        }
        __syncthreads();
    }
    float sum_sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) {
            s += __bfloat162float(h[base + (int64_t)c * H + d]) * inv_norm[c];
        }
        sum_sq += s * s;
    }
    sum_sq = q4_loop_warp_sum(sum_sq);
    if (lane == 0) sm[wid] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        syndrome[tok] = (float)hc - tot / (float)hc;
    }
}

__global__ void qwen4_loop_masked_copy_kernel(
    const __nv_bfloat16* __restrict__ src,
    const uint8_t* __restrict__ mask,
    __nv_bfloat16* __restrict__ dst,
    int T, int SD)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * SD;
    if (gid >= total) return;
    if (mask[gid / SD] != 0) dst[gid] = src[gid];
}

__global__ void qwen4_loop_kv_snap_dpos_kernel(
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ idx_comp_k,
    __nv_bfloat16* __restrict__ snap_k,
    __nv_bfloat16* __restrict__ snap_v,
    __nv_bfloat16* __restrict__ snap_idx_comp_k,
    const int32_t* __restrict__ d_pos,
    int kv_dim, int idx_dim, int compress_ratio, int is_restore)
{
    int pos = d_pos[0];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < kv_dim) {
        int64_t off = (int64_t)pos * kv_dim + tid;
        if (!is_restore) {
            snap_k[tid] = k_cache[off];
            snap_v[tid] = v_cache[off];
        } else {
            k_cache[off] = snap_k[tid];
            v_cache[off] = snap_v[tid];
        }
    }
    if (tid < idx_dim) {
        int g = pos / compress_ratio;
        int64_t off = (int64_t)g * idx_dim + tid;
        if (!is_restore) {
            snap_idx_comp_k[tid] = idx_comp_k[off];
        } else {
            idx_comp_k[off] = snap_idx_comp_k[tid];
        }
    }
}

void launch_qwen4_loop_entry_prep(
    const __nv_bfloat16* anchor, const __nv_bfloat16* s_prev,
    const float* norm_s_w, const float* norm_a_w,
    float* cat_out, float* s_hat_out, float* af_rms_out,
    int T, int hc, int H, float eps, bool mul_ref_rms, cudaStream_t stream) {
    qwen4_loop_entry_prep_kernel<<<dim3(T, hc), 256, 0, stream>>>(
        anchor, s_prev, norm_s_w, norm_a_w, cat_out, s_hat_out, af_rms_out,
        T, hc, H, eps, mul_ref_rms ? 1 : 0);
}

void launch_qwen4_loop_bf16w_f32io_proj(
    const float* X, const __nv_bfloat16* W, float* Y,
    int T, int N, int K, cudaStream_t stream) {
    qwen4_loop_bf16w_f32io_proj_kernel<<<dim3(N, (T + 7) / 8), 128, 0, stream>>>(X, W, Y, T, N, K);
}

void launch_qwen4_loop_entry_combine(
    const __nv_bfloat16* anchor, const float* s_hat, const float* delta,
    const float* af_rms, const float* gs_tanh, const float* gm_eff,
    __nv_bfloat16* out, int T, int hc, int H, float eps, bool delta_rms_match,
    cudaStream_t stream) {
    qwen4_loop_entry_combine_kernel<<<dim3(T, hc), 256, 0, stream>>>(
        anchor, s_hat, delta, af_rms, gs_tanh, gm_eff, out,
        T, hc, H, eps, delta_rms_match ? 1 : 0);
}

void launch_qwen4_loop_mixer_norm(
    const __nv_bfloat16* m_prev, const float* norm_w, float* u_out,
    int T, int hc, int H, float eps, cudaStream_t stream) {
    qwen4_loop_mixer_norm_kernel<<<dim3(T, hc), 256, 0, stream>>>(m_prev, norm_w, u_out, T, hc, H, eps);
}

void launch_qwen4_loop_mixer_combine(
    __nv_bfloat16* x, const float* delta, const float* g_eff, const float* dk_eff,
    int T, int hc, int H, float eps, bool delta_rms_match, cudaStream_t stream) {
    qwen4_loop_mixer_combine_kernel<<<dim3(T, hc), 256, 0, stream>>>(
        x, delta, g_eff, dk_eff, T, hc, H, eps, delta_rms_match ? 1 : 0);
}

void launch_qwen4_loop_hc_syndrome(
    const __nv_bfloat16* h, float* syndrome,
    int T, int hc, int H, cudaStream_t stream) {
    qwen4_loop_hc_syndrome_kernel<<<T, 256, 0, stream>>>(h, syndrome, T, hc, H);
}

void launch_qwen4_loop_masked_copy(
    const __nv_bfloat16* src, const uint8_t* mask, __nv_bfloat16* dst,
    int T, int SD, cudaStream_t stream) {
    int total = T * SD;
    qwen4_loop_masked_copy_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src, mask, dst, T, SD);
}

void launch_qwen4_loop_kv_snap_dpos(
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, __nv_bfloat16* idx_comp_k,
    __nv_bfloat16* snap_k,  __nv_bfloat16* snap_v,  __nv_bfloat16* snap_idx_comp_k,
    const int32_t* d_pos, int kv_dim, int idx_dim, int compress_ratio,
    bool is_restore, cudaStream_t stream) {
    int n = kv_dim > idx_dim ? kv_dim : idx_dim;
    qwen4_loop_kv_snap_dpos_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        k_cache, v_cache, idx_comp_k, snap_k, snap_v, snap_idx_comp_k,
        d_pos, kv_dim, idx_dim, compress_ratio, is_restore ? 1 : 0);
}

// ============================================================================
// SPEC-16A: Certified LM-Head Screening (Clean-Room Apache-2.0)
// ============================================================================

__device__ __forceinline__ int32_t q4_float_to_ordered_i32(float f) {
    uint32_t u = __float_as_uint(f);
    // Strict monotonic bijection IEEE-754 float -> signed int32_t for atomicMax(int*, int):
    //   -FLT_MAX -> 0x80800000 (-2139095040), -0.0f -> 0xFFFFFFFF (-1),
    //   +0.0f    -> 0x00000000 (0),           +FLT_MAX -> 0x7F7FFFFF (+2139095039).
    return static_cast<int32_t>((u & 0x80000000u) ? (u ^ 0x7FFFFFFFu) : u);
}

__device__ __forceinline__ float q4_ordered_i32_to_float(int32_t o) {
    uint32_t u = static_cast<uint32_t>(o);
    u = (u & 0x80000000u) ? (u ^ 0x7FFFFFFFu) : u;
    return __uint_as_float(u);
}

__global__ void qwen4_quantize_bf16_to_q8_certified_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_scale,
    float* __restrict__ out_err_l2,
    int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* w = w_bf16 + static_cast<size_t>(row) * K;
    int8_t* qrow = out_q + static_cast<size_t>(row) * K;

    __shared__ double s_buf[8];
    __shared__ int s_nonfin;
    __shared__ float s_scale;
    if (threadIdx.x == 0) s_nonfin = 0;
    __syncthreads();

    double local_amax = 0.0;
    double local_w2 = 0.0;
    int local_nf = 0;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float fv = __bfloat162float(w[j]);
        if (!isfinite(fv)) {
            local_nf = 1;
        } else {
            double dv = static_cast<double>(fv);
            double av = fabs(dv);
            if (av > local_amax) local_amax = av;
            local_w2 += dv * dv;
        }
    }
    if (local_nf) atomicOr(&s_nonfin, 1);

    // Warp + block max for local_amax
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) {
        double o = __shfl_down_sync(0xFFFFFFFFu, local_amax, off);
        if (o > local_amax) local_amax = o;
    }
    if (lane == 0) s_buf[wid] = local_amax;
    __syncthreads();
    if (wid == 0) {
        double m = (lane < (blockDim.x >> 5)) ? s_buf[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            double o = __shfl_down_sync(0xFFFFFFFFu, m, off);
            if (o > m) m = o;
        }
        if (lane == 0) {
            float sc = (m > 0.0) ? static_cast<float>(m / 127.0) : 1.0f;
            if (!isfinite(sc) || sc <= 0.0f) sc = 1.0f;
            s_scale = sc;
        }
    }
    __syncthreads();

    // Warp + block sum for local_w2
    for (int off = 16; off > 0; off >>= 1) {
        local_w2 += __shfl_down_sync(0xFFFFFFFFu, local_w2, off);
    }
    if (lane == 0) s_buf[wid] = local_w2;
    __syncthreads();
    double row_w2 = 0.0;
    if (wid == 0) {
        double v = (lane < (blockDim.x >> 5)) ? s_buf[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) s_buf[0] = v;
    }
    __syncthreads();
    row_w2 = s_buf[0];

    if (s_nonfin != 0) {
        for (int j = threadIdx.x; j < K; j += blockDim.x) qrow[j] = 0;
        if (threadIdx.x == 0) {
            out_scale[row] = 1.0f;
            out_err_l2[row] = INFINITY;
        }
        return;
    }

    const float scale = s_scale;
    const double inv_scale = 1.0 / static_cast<double>(scale);
    double local_err2 = 0.0;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        double dv = static_cast<double>(__bfloat162float(w[j]));
        double qd = rint(dv * inv_scale);
        if (qd > 127.0) qd = 127.0;
        if (qd < -127.0) qd = -127.0;
        int8_t qi = static_cast<int8_t>(qd);
        qrow[j] = qi;
        double d = dv - static_cast<double>(qi) * static_cast<double>(scale);
        local_err2 += d * d;
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_err2 += __shfl_down_sync(0xFFFFFFFFu, local_err2, off);
    }
    if (lane == 0) s_buf[wid] = local_err2;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < (blockDim.x >> 5)) ? s_buf[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            constexpr double kU = 5.9604644775390625e-8; // 2^-24
            double nu = static_cast<double>(K) * kU;
            double gamma_k = (nu < 0.5) ? (nu / (1.0 - nu)) : 1.0;
            double e_cert = (1.0 + 1e-5) * sqrt(v) + 4.0 * gamma_k * sqrt(row_w2);
            out_scale[row] = scale;
            out_err_l2[row] = isfinite(e_cert) ? static_cast<float>(e_cert) : INFINITY;
        }
    }
}

__global__ void qwen4_lm_head_screen_prep_kernel(
    const __nv_bfloat16* __restrict__ x, int K,
    float* __restrict__ d_x_norm,
    int32_t* __restrict__ d_lmax_ord,
    int32_t* __restrict__ d_surv_count,
    int32_t* __restrict__ d_nonfinite) {
    __shared__ double s_sum[8];
    __shared__ int s_nf;
    if (threadIdx.x == 0) s_nf = 0;
    __syncthreads();

    double local_ss = 0.0;
    int nf = 0;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float fv = __bfloat162float(x[j]);
        if (!isfinite(fv)) {
            nf = 1;
        } else {
            double dv = static_cast<double>(fv);
            local_ss += dv * dv;
        }
    }
    if (nf) atomicOr(&s_nf, 1);

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) {
        local_ss += __shfl_down_sync(0xFFFFFFFFu, local_ss, off);
    }
    if (lane == 0) s_sum[wid] = local_ss;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            double xn = sqrt(v);
            bool bad = (s_nf != 0) || !isfinite(xn);
            *d_x_norm = bad ? 0.0f : static_cast<float>(xn);
            *d_lmax_ord = q4_float_to_ordered_i32(-FLT_MAX);
            *d_surv_count = 0;
            *d_nonfinite = bad ? 1 : 0;
        }
    }
}

// Pass 1: 4 warps/block, 1 warp/row, streaming int4 (16 x int8) loads -> FP32 dot against BF16 x (NO __dp4a!).
__global__ void qwen4_lm_head_screen_pass1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q_w,
    const float* __restrict__ scale_w,
    const float* __restrict__ err_l2,
    const float* __restrict__ d_x_norm,
    float* __restrict__ d_yhat,
    int32_t* __restrict__ d_lmax_ord,
    int32_t* __restrict__ d_nonfinite,
    int V, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;

    __shared__ float s_lb[4];
    __shared__ int s_valid[4];
    if (lane == 0) {
        s_lb[wid] = -FLT_MAX;
        s_valid[wid] = 0;
    }

    if (row < V) {
        const float x_norm = *d_x_norm;
        const int8_t* qrow = q_w + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        const int K16 = K >> 4;
        const int4* q16 = reinterpret_cast<const int4*>(qrow);
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        #pragma unroll 2
        for (int i = lane; i < K16; i += 32) {
            int4 qv = __ldcs(&q16[i]);
            uint4 xv0 = __ldg(&x8[2 * i]);
            uint4 xv1 = __ldg(&x8[2 * i + 1]);
            const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
            const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb0[j]);
                acc = fmaf(static_cast<float>(qb[2 * j]),     xf.x, acc);
                acc = fmaf(static_cast<float>(qb[2 * j + 1]), xf.y, acc);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb1[j]);
                acc = fmaf(static_cast<float>(qb[8 + 2 * j]),     xf.x, acc);
                acc = fmaf(static_cast<float>(qb[8 + 2 * j + 1]), xf.y, acc);
            }
        }
        // Handle K not multiple of 16 cleanly
        for (int j = (K16 << 4) + lane; j < K; j += 32) {
            acc = fmaf(static_cast<float>(qrow[j]), __bfloat162float(x[j]), acc);
        }
        acc = q4_warp_sum(acc);
        if (lane == 0) {
            const float er = err_l2[row];
            const float yh = acc * scale_w[row];
            const float lb = yh - er * x_norm;
            const float ub = yh + er * x_norm;
            if (!isfinite(er) || !isfinite(yh) || !isfinite(lb) || !isfinite(ub)) {
                atomicOr(d_nonfinite, 1);
                d_yhat[row] = 0.0f;
            } else {
                d_yhat[row] = yh;
                s_lb[wid] = lb;
                s_valid[wid] = 1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bmax = -FLT_MAX;
        bool any = false;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_valid[w] && (!any || s_lb[w] > bmax)) {
                bmax = s_lb[w];
                any = true;
            }
        }
        if (any && isfinite(bmax)) {
            atomicMax(d_lmax_ord, q4_float_to_ordered_i32(bmax));
        }
    }
}

__global__ void qwen4_lm_head_screen_pass2_collect_kernel(
    const float* __restrict__ d_yhat,
    const float* __restrict__ err_l2,
    const float* __restrict__ d_x_norm,
    const int32_t* __restrict__ d_lmax_ord,
    const int32_t* __restrict__ d_nonfinite,
    int32_t* __restrict__ d_survivors,
    int32_t* __restrict__ d_surv_count,
    int V, int max_survivors) {
    if (*d_nonfinite != 0) return;
    const float lmax = q4_ordered_i32_to_float(*d_lmax_ord);
    if (!isfinite(lmax)) return;
    const float x_norm = *d_x_norm;
    // Conservative BF16 ULP margin so baseline BF16-rounded ties are never pruned.
    const float ulp_bf16 = fabsf(lmax) * (1.0f / 128.0f) + 1e-3f;
    const float thresh = lmax - ulp_bf16;

    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int r = base + t;
        if (r < V) {
            const float ub = d_yhat[r] + err_l2[r] * x_norm;
            if (ub >= thresh) {
                int idx = atomicAdd(d_surv_count, 1);
                if (idx < max_survivors) {
                    d_survivors[idx] = r;
                }
            }
        }
    }
}

// Pass 3 (VRAM mode): exact BF16 dot using IDENTICAL stride-32 uint4 fmaf + q4_warp_sum + __float2bfloat16
// arithmetic as qwen4_bf16_gemv_wide_kernel (guarantees 100% bit-exact parity with baseline M=1).
__global__ void qwen4_lm_head_screen_refine_vram_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    const int32_t* __restrict__ d_survivors,
    const int32_t* __restrict__ d_surv_count,
    const int32_t* __restrict__ d_nonfinite,
    float* __restrict__ d_surv_logits,
    int32_t* __restrict__ d_argmax,
    int32_t* __restrict__ d_need_fallback,
    int K, int max_survivors) {
    const int sc = *d_surv_count;
    const int nf = *d_nonfinite;
    const int lane = threadIdx.x & 31;
    if (nf != 0 || sc <= 0 || sc > max_survivors) {
        if (blockIdx.x == 0 && lane == 0) *d_need_fallback = 1;
        return;
    }
    if (sc == 1) {
        if (blockIdx.x == 0 && lane == 0) {
            *d_need_fallback = 0;
            *d_argmax = d_survivors[0];
        }
        return;
    }
    if (blockIdx.x == 0 && lane == 0) *d_need_fallback = 0;
    if (blockIdx.x >= sc) return;

    const int row = d_survivors[blockIdx.x];
    const int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * K);
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldcs(&w4[i]);
        uint4 xv = __ldg(&x4[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float2 xf = __bfloat1622float2(xb[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    for (int j = (K8 << 3) + lane; j < K; j += 32) {
        acc = fmaf(__bfloat162float(w_bf16[static_cast<size_t>(row) * K + j]), __bfloat162float(x[j]), acc);
    }
    acc = q4_warp_sum(acc);
    if (lane == 0) {
        d_surv_logits[blockIdx.x] = __bfloat162float(__float2bfloat16(acc));
    }
}

__global__ void qwen4_lm_head_screen_refine_packed_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ d_packed_rows,
    int sc, float* __restrict__ d_surv_logits, int K) {
    if (blockIdx.x >= sc) return;
    const int lane = threadIdx.x & 31;
    const int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(d_packed_rows + static_cast<size_t>(blockIdx.x) * K);
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldcs(&w4[i]);
        uint4 xv = __ldg(&x4[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float2 xf = __bfloat1622float2(xb[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    for (int j = (K8 << 3) + lane; j < K; j += 32) {
        acc = fmaf(__bfloat162float(d_packed_rows[static_cast<size_t>(blockIdx.x) * K + j]), __bfloat162float(x[j]), acc);
    }
    acc = q4_warp_sum(acc);
    if (lane == 0) {
        d_surv_logits[blockIdx.x] = __bfloat162float(__float2bfloat16(acc));
    }
}

__global__ void qwen4_lm_head_screen_pick_argmax_kernel(
    const int32_t* __restrict__ d_survivors,
    const float* __restrict__ d_surv_logits,
    const int32_t* __restrict__ d_surv_count,
    const int32_t* __restrict__ d_need_fallback,
    int32_t* __restrict__ d_argmax,
    int override_sc) {
    if (override_sc <= 0) {
        if (*d_need_fallback != 0) return;
        const int sc = *d_surv_count;
        if (sc <= 1) return;
        override_sc = sc;
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    bool have = false;
    for (int i = threadIdx.x; i < override_sc; i += blockDim.x) {
        float v = d_surv_logits[i];
        int32_t id = d_survivors[i];
        if (!have || v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
            have = true;
        }
    }
    if (!have) { best_v = -FLT_MAX; best_i = INT_MAX; }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        best_v = (lane < nwarps) ? s_val[lane] : -FLT_MAX;
        best_i = (lane < nwarps) ? s_idx[lane] : INT_MAX;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) *d_argmax = best_i;
    }
}

// SPEC-20A: Row-planar 4+2 packed Q6_G64 certified quantizer and screen pass 1.
__device__ __forceinline__ float q4_q6_dot8(uint32_t ql_w, uint32_t qh_16, const float* xp) {
    float s = 0.0f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int u = static_cast<int>(((ql_w >> (t * 4)) & 0x0Fu) |
                                       (((qh_16 >> (t * 2)) & 0x03u) << 4));
        s = fmaf(static_cast<float>(u - 31), xp[t], s);
    }
    return s;
}

__global__ void qwen4_quantize_bf16_to_q6_g64_certified_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ out_q6,
    uint16_t* __restrict__ out_scales_f16,
    float* __restrict__ out_err_l2,
    int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int G = K >> 6;
    const __nv_bfloat16* w = w_bf16 + static_cast<size_t>(row) * static_cast<size_t>(K);
    uint32_t* qrow_u32 = reinterpret_cast<uint32_t*>(
        out_q6 + static_cast<size_t>(row) * static_cast<size_t>(G) * 48u);
    uint16_t* srow = out_scales_f16 + static_cast<size_t>(row) * static_cast<size_t>(G);

    __shared__ uint8_t s_u[8][64];
    __shared__ double s_w2[8];
    __shared__ double s_err2[8];
    __shared__ int s_nonfin;

    if (threadIdx.x == 0) s_nonfin = 0;
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t plane_u32 = static_cast<size_t>(G) * 4u;

    double local_w2 = 0.0;
    double local_err2 = 0.0;
    int local_nf = 0;

    for (int g = wid; g < G; g += 8) {
        const int base = g << 6;
        const float f0 = __bfloat162float(w[base + 2 * lane]);
        const float f1 = __bfloat162float(w[base + 2 * lane + 1]);
        double d0 = 0.0;
        double d1 = 0.0;
        if (!isfinite(f0) || !isfinite(f1)) {
            local_nf = 1;
        } else {
            d0 = static_cast<double>(f0);
            d1 = static_cast<double>(f1);
        }
        double g_amax = fmax(fabs(d0), fabs(d1));
        local_w2 += d0 * d0 + d1 * d1;

        for (int off = 16; off > 0; off >>= 1) {
            double o = __shfl_xor_sync(0xFFFFFFFFu, g_amax, off);
            if (o > g_amax) g_amax = o;
        }

        uint16_t sc_bits = 0u;
        if (g_amax > 0.0) {
            const double s = g_amax / 31.0;
            if (s >= 65504.0) {
                sc_bits = 0x7BFFu;
            } else {
                const __half sh = __float2half_rn(static_cast<float>(s));
                sc_bits = __half_as_ushort(sh);
                if ((sc_bits & 0x7FFFu) == 0u) sc_bits = 0x0001u;
                else if ((sc_bits & 0x7C00u) == 0x7C00u) sc_bits = 0x7BFFu;
            }
        }
        const double sc_d = static_cast<double>(__half2float(__ushort_as_half(sc_bits)));
        const double inv_sc = (sc_d > 0.0) ? (1.0 / sc_d) : 0.0;

        int q0 = 0;
        int q1 = 0;
        if (sc_d > 0.0) {
            double qd0 = rint(d0 * inv_sc);
            if (qd0 > 31.0) qd0 = 31.0;
            if (qd0 < -31.0) qd0 = -31.0;
            q0 = static_cast<int>(qd0);
            double qd1 = rint(d1 * inv_sc);
            if (qd1 > 31.0) qd1 = 31.0;
            if (qd1 < -31.0) qd1 = -31.0;
            q1 = static_cast<int>(qd1);
        }
        const double e0 = d0 - static_cast<double>(q0) * sc_d;
        const double e1 = d1 - static_cast<double>(q1) * sc_d;
        local_err2 += e0 * e0 + e1 * e1;

        s_u[wid][2 * lane]     = static_cast<uint8_t>(q0 + 31);
        s_u[wid][2 * lane + 1] = static_cast<uint8_t>(q1 + 31);
        __syncwarp();

        if (lane < 4) {
            uint32_t word = 0u;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                word |= static_cast<uint32_t>(s_u[wid][lane * 8 + t] & 0x0Fu) << (t * 4);
            }
            qrow_u32[static_cast<size_t>(g) * 4u + lane] = word;
        } else if (lane < 8) {
            const int widx = lane - 4;
            uint32_t word = 0u;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                word |= static_cast<uint32_t>(s_u[wid][32 + widx * 8 + t] & 0x0Fu) << (t * 4);
            }
            qrow_u32[plane_u32 + static_cast<size_t>(g) * 4u + widx] = word;
        } else if (lane < 12) {
            const int widx = lane - 8;
            uint32_t word = 0u;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                word |= static_cast<uint32_t>((s_u[wid][widx * 16 + t] >> 4) & 0x03u) << (t * 2);
            }
            qrow_u32[2u * plane_u32 + static_cast<size_t>(g) * 4u + widx] = word;
        }
        if (lane == 0) {
            srow[g] = sc_bits;
        }
        __syncwarp();
    }

    if (local_nf) atomicOr(&s_nonfin, 1);

    for (int off = 16; off > 0; off >>= 1) {
        local_w2 += __shfl_down_sync(0xFFFFFFFFu, local_w2, off);
        local_err2 += __shfl_down_sync(0xFFFFFFFFu, local_err2, off);
    }
    if (lane == 0) {
        s_w2[wid] = local_w2;
        s_err2[wid] = local_err2;
    }
    __syncthreads();

    if (s_nonfin != 0) {
        const size_t total_u32 = plane_u32 * 3u;
        for (size_t i = threadIdx.x; i < total_u32; i += blockDim.x) qrow_u32[i] = 0u;
        for (int g = threadIdx.x; g < G; g += blockDim.x) srow[g] = 0u;
        if (threadIdx.x == 0) out_err_l2[row] = INFINITY;
        return;
    }

    if (wid == 0) {
        double w2_sum = (lane < 8) ? s_w2[lane] : 0.0;
        double err2_sum = (lane < 8) ? s_err2[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            w2_sum += __shfl_down_sync(0xFFFFFFFFu, w2_sum, off);
            err2_sum += __shfl_down_sync(0xFFFFFFFFu, err2_sum, off);
        }
        if (lane == 0) {
            constexpr double kU = 5.9604644775390625e-8; // 2^-24
            const double nu = static_cast<double>(K) * kU;
            const double gamma_k = (nu < 0.5) ? (nu / (1.0 - nu)) : 1.0;
            const double e_cert = (1.0 + 1e-5) * sqrt(err2_sum) + 4.0 * gamma_k * sqrt(w2_sum);
            out_err_l2[row] = isfinite(e_cert) ? static_cast<float>(e_cert) : INFINITY;
        }
    }
}

// SPEC-20A Pass 1: 8 warps/block (256 threads), 1 warp/row, shared-memory x tiled in 32-group (2048-elem) blocks
// with +1 float padding per group (0 shared bank conflicts) and 100% coalesced 3 x uint4 row-planar loads.
__global__ void qwen4_lm_head_screen_q6_g64_pass1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q6_w,
    const uint16_t* __restrict__ scales_f16,
    const float* __restrict__ err_l2,
    const float* __restrict__ d_x_norm,
    float* __restrict__ d_yhat,
    int32_t* __restrict__ d_lmax_ord,
    int32_t* __restrict__ d_nonfinite,
    int V, int K) {
    // Do not early-return on *d_nonfinite here: other CTAs write d_nonfinite via atomicOr
    // during this launch, and an early return before __syncthreads() would diverge CTAs.
    // Downstream pass2/refine kernels consume *d_nonfinite after kernel boundary.
    constexpr int kTileGroups = 32;
    constexpr int kGroupStride = 65; // +1 float eliminates 32-way bank conflicts across lanes
    __shared__ float sx[kTileGroups * kGroupStride]; // 8320 B
    __shared__ float s_lb[8];
    __shared__ int s_valid[8];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    const int G = K >> 6;

    if (lane == 0) {
        s_lb[wid] = -FLT_MAX;
        s_valid[wid] = 0;
    }

    const uint4* row_u4 = (row < V)
        ? reinterpret_cast<const uint4*>(q6_w + static_cast<size_t>(row) * static_cast<size_t>(G) * 48u)
        : nullptr;
    const uint16_t* row_scales = (row < V)
        ? (scales_f16 + static_cast<size_t>(row) * static_cast<size_t>(G))
        : nullptr;

    float acc = 0.0f;
    for (int tile_start = 0; tile_start < G; tile_start += kTileGroups) {
        const int tile_groups = min(kTileGroups, G - tile_start);
        const int tile_elems = tile_groups << 6;
        for (int idx = threadIdx.x; idx < tile_elems; idx += 256) {
            const int lg = idx >> 6;
            const int lk = idx & 63;
            sx[lg * kGroupStride + lk] = __bfloat162float(__ldg(&x[(tile_start << 6) + idx]));
        }
        __syncthreads();

        if (row < V && lane < tile_groups) {
            const int g = tile_start + lane;
            const uint4 ql0 = __ldcs(&row_u4[g]);
            const uint4 ql1 = __ldcs(&row_u4[G + g]);
            const uint4 qh  = __ldcs(&row_u4[2 * G + g]);
            const float sc  = __half2float(__ushort_as_half(__ldcs(&row_scales[g])));
            const float* xg = sx + lane * kGroupStride;
            const float gsum = q4_q6_dot8(ql0.x, qh.x,       xg + 0)
                             + q4_q6_dot8(ql0.y, qh.x >> 16, xg + 8)
                             + q4_q6_dot8(ql0.z, qh.y,       xg + 16)
                             + q4_q6_dot8(ql0.w, qh.y >> 16, xg + 24)
                             + q4_q6_dot8(ql1.x, qh.z,       xg + 32)
                             + q4_q6_dot8(ql1.y, qh.z >> 16, xg + 40)
                             + q4_q6_dot8(ql1.z, qh.w,       xg + 48)
                             + q4_q6_dot8(ql1.w, qh.w >> 16, xg + 56);
            acc = fmaf(sc, gsum, acc);
        }
        if (tile_start + kTileGroups < G) __syncthreads();
    }

    if (row < V) {
        const float x_norm = *d_x_norm;
        acc = q4_warp_sum(acc);
        if (lane == 0) {
            const float er = err_l2[row];
            const float lb = acc - er * x_norm;
            const float ub = acc + er * x_norm;
            if (!isfinite(er) || !isfinite(acc) || !isfinite(lb) || !isfinite(ub)) {
                atomicOr(d_nonfinite, 1);
                d_yhat[row] = 0.0f;
            } else {
                d_yhat[row] = acc;
                s_lb[wid] = lb;
                s_valid[wid] = 1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bmax = -FLT_MAX;
        bool any = false;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_valid[w] && (!any || s_lb[w] > bmax)) {
                bmax = s_lb[w];
                any = true;
            }
        }
        if (any && isfinite(bmax)) {
            atomicMax(d_lmax_ord, q4_float_to_ordered_i32(bmax));
        }
    }
}

void launch_qwen4_quantize_bf16_to_q8_certified(
    const __nv_bfloat16* w_bf16, int8_t* out_q, float* out_scale, float* out_err_l2,
    int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    qwen4_quantize_bf16_to_q8_certified_kernel<<<N, 256, 0, stream>>>(
        w_bf16, out_q, out_scale, out_err_l2, N, K);
}

void launch_qwen4_quantize_bf16_to_q6_g64_certified(
    const __nv_bfloat16* w_bf16,
    uint8_t* out_q6, uint16_t* out_scales_f16, float* out_err_l2,
    int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 64) != 0) return;
    qwen4_quantize_bf16_to_q6_g64_certified_kernel<<<N, 256, 0, stream>>>(
        w_bf16, out_q6, out_scales_f16, out_err_l2, N, K);
}

void launch_qwen4_lm_head_q8_screen(
    const __nv_bfloat16* x,
    const int8_t* q_w, const float* scale_w, const float* err_l2,
    float* d_yhat, float* d_x_norm, int32_t* d_lmax_ord,
    int32_t* d_survivors, int32_t* d_surv_count, int32_t* d_nonfinite,
    int V, int K, int max_survivors, cudaStream_t stream) {
    qwen4_lm_head_screen_prep_kernel<<<1, 256, 0, stream>>>(
        x, K, d_x_norm, d_lmax_ord, d_surv_count, d_nonfinite);
    qwen4_lm_head_screen_pass1_kernel<<<(V + 3) / 4, 128, 0, stream>>>(
        x, q_w, scale_w, err_l2, d_x_norm, d_yhat, d_lmax_ord, d_nonfinite, V, K);
    qwen4_lm_head_screen_pass2_collect_kernel<<<(V + 1023) / 1024, 256, 0, stream>>>(
        d_yhat, err_l2, d_x_norm, d_lmax_ord, d_nonfinite, d_survivors, d_surv_count, V, max_survivors);
}

void launch_qwen4_head_screen_q6_g64(
    const __nv_bfloat16* x,
    const uint8_t* q6_w, const uint16_t* scales_f16, const float* err_l2,
    float* d_yhat, float* d_x_norm, int32_t* d_lmax_ord,
    int32_t* d_survivors, int32_t* d_surv_count, int32_t* d_nonfinite,
    int V, int K, int max_survivors, cudaStream_t stream) {
    if (V <= 0 || K <= 0 || (K % 64) != 0) return;
    qwen4_lm_head_screen_prep_kernel<<<1, 256, 0, stream>>>(
        x, K, d_x_norm, d_lmax_ord, d_surv_count, d_nonfinite);
    qwen4_lm_head_screen_q6_g64_pass1_kernel<<<(V + 7) / 8, 256, 0, stream>>>(
        x, q6_w, scales_f16, err_l2, d_x_norm, d_yhat, d_lmax_ord, d_nonfinite, V, K);
    qwen4_lm_head_screen_pass2_collect_kernel<<<(V + 1023) / 1024, 256, 0, stream>>>(
        d_yhat, err_l2, d_x_norm, d_lmax_ord, d_nonfinite, d_survivors, d_surv_count, V, max_survivors);
}

void launch_qwen4_lm_head_screen_refine_vram(
    const __nv_bfloat16* x, const __nv_bfloat16* w_bf16,
    const int32_t* d_survivors, const int32_t* d_surv_count, const int32_t* d_nonfinite,
    float* d_surv_logits, int32_t* d_argmax, int32_t* d_need_fallback,
    int K, int max_survivors, cudaStream_t stream) {
    qwen4_lm_head_screen_refine_vram_kernel<<<max_survivors, 32, 0, stream>>>(
        x, w_bf16, d_survivors, d_surv_count, d_nonfinite,
        d_surv_logits, d_argmax, d_need_fallback, K, max_survivors);
    qwen4_lm_head_screen_pick_argmax_kernel<<<1, 256, 0, stream>>>(
        d_survivors, d_surv_logits, d_surv_count, d_need_fallback, d_argmax, 0);
}

void launch_qwen4_lm_head_screen_refine_packed(
    const __nv_bfloat16* x, const __nv_bfloat16* d_packed_rows,
    const int32_t* d_survivors, int sc,
    float* d_surv_logits, int32_t* d_argmax,
    int K, cudaStream_t stream) {
    if (sc <= 0) return;
    qwen4_lm_head_screen_refine_packed_kernel<<<sc, 32, 0, stream>>>(
        x, d_packed_rows, sc, d_surv_logits, K);
    qwen4_lm_head_screen_pick_argmax_kernel<<<1, 256, 0, stream>>>(
        d_survivors, d_surv_logits, nullptr, nullptr, d_argmax, sc);
}

// ============================================================================
// SPEC-20C: Certified Sampling LM-Head Screen (temp > 0: top_k / min_p / tail-mass)
// ============================================================================

__device__ __forceinline__ float q4_screen_ulp_bf16(float abs_val) {
    return abs_val * (1.0f / 128.0f) + 1e-3f;
}

__global__ void qwen4_lm_head_screen_sampled_prep_kernel(
    uint32_t* __restrict__ d_hist,
    float* __restrict__ d_thresh_f32,
    float* __restrict__ d_lmax_safe_f32,
    float* __restrict__ d_pruned_mass_ub,
    int32_t* __restrict__ d_tail_tightened,
    int32_t* __restrict__ d_surv_count) {
    const int tid = threadIdx.x;
    if (tid < 256) d_hist[tid] = 0u;
    if (tid == 0) {
        *d_thresh_f32 = -FLT_MAX;
        *d_lmax_safe_f32 = -FLT_MAX;
        *d_pruned_mass_ub = 0.0f;
        *d_tail_tightened = 0;
        *d_surv_count = 0;
    }
}

__device__ __forceinline__ int q4_screen_delta_to_bin(float delta) {
    if (delta <= 0.0f) return 0;
    if (delta <= 16.0f) return static_cast<int>(ceilf(delta * 8.0f));                    // [1..128], step 0.125
    if (delta <= 48.0f) return 128 + static_cast<int>(ceilf((delta - 16.0f) * 2.0f));   // [129..192], step 0.5
    if (delta <= 172.0f) return 192 + static_cast<int>(ceilf((delta - 48.0f) * 0.5f));  // [193..254], step 2.0
    return 255;
}

__device__ __forceinline__ float q4_screen_bin_to_edge(int bin) {
    if (bin <= 0) return 0.0f;
    if (bin <= 128) return 0.125f * static_cast<float>(bin);
    if (bin <= 192) return 16.0f + 0.5f * static_cast<float>(bin - 128);
    return 48.0f + 2.0f * static_cast<float>(bin - 192);
}

// 256-bin piecewise shared-memory histogram of (lmax_safe_raw - lb_safe):
// bins [0..128] = 0.125 step (0..16), [129..192] = 0.5 step (16..48), [193..254] = 2.0 step (48..172).
// Every row placed in bin b < 255 strictly satisfies lb_safe >= lmax_safe_raw - q4_screen_bin_to_edge(b).
__global__ void qwen4_lm_head_screen_topk_hist_kernel(
    const float* __restrict__ d_yhat,
    const float* __restrict__ err_l2,
    const float* __restrict__ d_x_norm,
    const int32_t* __restrict__ d_lmax_ord,
    const int32_t* __restrict__ d_nonfinite,
    uint32_t* __restrict__ d_hist,
    int V) {
    if (*d_nonfinite != 0) return;
    const float lmax = q4_ordered_i32_to_float(*d_lmax_ord);
    if (!isfinite(lmax)) return;
    const float x_norm = *d_x_norm;
    const float lmax_safe_raw = lmax - q4_screen_ulp_bf16(fabsf(lmax));

    __shared__ uint32_t sh[256];
    sh[threadIdx.x] = 0u;
    __syncthreads();

    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int r = base + t;
        if (r < V) {
            const float yh = d_yhat[r];
            const float margin = err_l2[r] * x_norm;
            const float ulp = q4_screen_ulp_bf16(fabsf(yh) + margin);
            const float lb_safe = yh - margin - ulp;
            const int bin = q4_screen_delta_to_bin(lmax_safe_raw - lb_safe);
            atomicAdd(&sh[bin], 1u);
        }
    }
    __syncthreads();
    const uint32_t cnt = sh[threadIdx.x];
    if (cnt > 0u) {
        atomicAdd(&d_hist[threadIdx.x], cnt);
    }
}

__global__ void qwen4_lm_head_screen_resolve_thresh_kernel(
    const uint32_t* __restrict__ d_hist,
    const int32_t* __restrict__ d_lmax_ord,
    int32_t* __restrict__ d_nonfinite,
    float* __restrict__ d_thresh_f32,
    float* __restrict__ d_lmax_safe_f32,
    int32_t* __restrict__ d_tail_tightened,
    float temp, float top_p, int top_k_eff, float min_p, float dry_lmax_shift) {
    if (threadIdx.x != 0) return;
    if (*d_nonfinite != 0) return;
    const float lmax = q4_ordered_i32_to_float(*d_lmax_ord);
    if (!isfinite(lmax) || !(temp > 0.0f)) {
        *d_nonfinite = 1;
        return;
    }
    const float lmax_safe_raw = lmax - q4_screen_ulp_bf16(fabsf(lmax));
    const float lmax_safe = lmax_safe_raw - fmaxf(0.0f, dry_lmax_shift);
    *d_lmax_safe_f32 = lmax_safe;

    float tau = -FLT_MAX;
    bool have_tau = false;
    int32_t tail_tightened = 0;

    if (top_k_eff > 0) {
        uint32_t cum = 0u;
        int found_bin = 255;
        for (int b = 0; b < 255; ++b) {
            cum += d_hist[b];
            if (cum >= static_cast<uint32_t>(top_k_eff)) {
                found_bin = b;
                break;
            }
        }
        if (found_bin < 255) {
            const float tau_k = lmax_safe_raw - q4_screen_bin_to_edge(found_bin);
            tau = have_tau ? fmaxf(tau, tau_k) : tau_k;
            have_tau = true;
        }
    }

    if (min_p > 0.0f) {
        const float clamped_mp = fminf(1.0f, min_p);
        const float tau_mp = lmax_safe + temp * logf(clamped_mp) - 1e-3f;
        tau = have_tau ? fmaxf(tau, tau_mp) : tau_mp;
        have_tau = true;
    }

    if (min_p <= 0.0f && top_p < 1.0f) {
        // ln(1e-9) = -20.72326583694641; also tightens low-temp top_k + top_p via certified tail-mass sandwich!
        const float tau_tail = lmax_safe + temp * (-20.723266f) - 1e-3f;
        if (top_k_eff <= 0) {
            tau = have_tau ? fmaxf(tau, tau_tail) : tau_tail;
            have_tau = true;
        } else if (!have_tau || tau_tail > tau) {
            tau = tau_tail;
            have_tau = true;
            tail_tightened = 1;
        }
    }

    if (!have_tau || !isfinite(tau)) {
        *d_nonfinite = 1;
        return;
    }
    *d_thresh_f32 = tau;
    *d_tail_tightened = tail_tightened;
}

__global__ void qwen4_lm_head_screen_pass2_sampled_kernel(
    const float* __restrict__ d_yhat,
    const float* __restrict__ err_l2,
    const float* __restrict__ d_x_norm,
    const float* __restrict__ d_thresh_f32,
    const float* __restrict__ d_lmax_safe_f32,
    const int32_t* __restrict__ d_nonfinite,
    int32_t* __restrict__ d_survivors,
    int32_t* __restrict__ d_surv_count,
    float* __restrict__ d_pruned_mass_ub,
    int V, int max_survivors,
    float inv_temp, bool accum_pruned_mass, int32_t force_include_tok) {
    if (*d_nonfinite != 0) return;
    const float tau = *d_thresh_f32;
    const float lmax_safe = *d_lmax_safe_f32;
    if (!isfinite(tau) || !isfinite(lmax_safe)) return;
    const float x_norm = *d_x_norm;

    float local_mass = 0.0f;
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int r = base + t;
        if (r < V) {
            const float yh = d_yhat[r];
            const float margin = err_l2[r] * x_norm;
            const float ulp = q4_screen_ulp_bf16(fabsf(yh) + margin);
            const float ub_safe = yh + margin + ulp;
            if (ub_safe >= tau || r == force_include_tok) {
                const int idx = atomicAdd(d_surv_count, 1);
                if (idx < max_survivors) {
                    d_survivors[idx] = r;
                }
            } else if (accum_pruned_mass) {
                // Outward-rounded upper bound on exp((ub_safe - lmax_safe) / temp);
                // discarded z_ub <= -80 terms are upper-bounded by V * 1.81e-35 on host.
                const float z_ub = (ub_safe - lmax_safe) * inv_temp + 1e-4f;
                if (z_ub > -80.0f) {
                    local_mass += expf(z_ub) * (1.0f + 1e-5f);
                }
            }
        }
    }
    if (accum_pruned_mass) {
        local_mass = q4_warp_sum(local_mass);
        if ((threadIdx.x & 31) == 0 && local_mass > 0.0f) {
            if (isfinite(local_mass)) {
                atomicAdd(d_pruned_mass_ub, local_mass);
            } else {
                atomicAdd(d_pruned_mass_ub, INFINITY);
            }
        }
    }
}

__global__ void qwen4_lm_head_screen_refine_vram_logits_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    const int32_t* __restrict__ d_survivors,
    int sc, float* __restrict__ d_surv_logits, int K) {
    if (blockIdx.x >= sc) return;
    const int lane = threadIdx.x & 31;
    const int row = d_survivors[blockIdx.x];
    const int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * K);
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldcs(&w4[i]);
        uint4 xv = __ldg(&x4[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float2 xf = __bfloat1622float2(xb[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    for (int j = (K8 << 3) + lane; j < K; j += 32) {
        acc = fmaf(__bfloat162float(w_bf16[static_cast<size_t>(row) * K + j]), __bfloat162float(x[j]), acc);
    }
    acc = q4_warp_sum(acc);
    if (lane == 0) {
        d_surv_logits[blockIdx.x] = __bfloat162float(__float2bfloat16(acc));
    }
}

static void launch_qwen4_lm_head_screen_sampled_tail(
    const float* d_yhat, const float* err_l2, const float* d_x_norm, const int32_t* d_lmax_ord,
    uint32_t* d_hist, float* d_thresh_f32, float* d_lmax_safe_f32, float* d_pruned_mass_ub,
    int32_t* d_tail_tightened,
    int32_t* d_survivors, int32_t* d_surv_count, int32_t* d_nonfinite,
    int V, int max_survivors,
    float temp, float top_p, int top_k_eff, float min_p, float dry_lmax_shift, int32_t force_include_tok,
    cudaStream_t stream) {
    qwen4_lm_head_screen_sampled_prep_kernel<<<1, 256, 0, stream>>>(
        d_hist, d_thresh_f32, d_lmax_safe_f32, d_pruned_mass_ub, d_tail_tightened, d_surv_count);
    if (top_k_eff > 0) {
        qwen4_lm_head_screen_topk_hist_kernel<<<(V + 1023) / 1024, 256, 0, stream>>>(
            d_yhat, err_l2, d_x_norm, d_lmax_ord, d_nonfinite, d_hist, V);
    }
    qwen4_lm_head_screen_resolve_thresh_kernel<<<1, 1, 0, stream>>>(
        d_hist, d_lmax_ord, d_nonfinite, d_thresh_f32, d_lmax_safe_f32, d_tail_tightened,
        temp, top_p, top_k_eff, min_p, dry_lmax_shift);
    const bool accum_pruned_mass = (min_p <= 0.0f && top_p < 1.0f);
    qwen4_lm_head_screen_pass2_sampled_kernel<<<(V + 1023) / 1024, 256, 0, stream>>>(
        d_yhat, err_l2, d_x_norm, d_thresh_f32, d_lmax_safe_f32, d_nonfinite,
        d_survivors, d_surv_count, d_pruned_mass_ub,
        V, max_survivors, 1.0f / temp, accum_pruned_mass, force_include_tok);
}

void launch_qwen4_lm_head_q8_screen_sampled(
    const __nv_bfloat16* x,
    const int8_t* q_w, const float* scale_w, const float* err_l2,
    float* d_yhat, float* d_x_norm, int32_t* d_lmax_ord,
    uint32_t* d_hist, float* d_thresh_f32, float* d_lmax_safe_f32, float* d_pruned_mass_ub,
    int32_t* d_tail_tightened,
    int32_t* d_survivors, int32_t* d_surv_count, int32_t* d_nonfinite,
    int V, int K, int max_survivors,
    float temp, float top_p, int top_k_eff, float min_p, float dry_lmax_shift, int32_t force_include_tok,
    cudaStream_t stream) {
    if (V <= 0 || K <= 0 || !(temp > 0.0f)) return;
    qwen4_lm_head_screen_prep_kernel<<<1, 256, 0, stream>>>(
        x, K, d_x_norm, d_lmax_ord, d_surv_count, d_nonfinite);
    qwen4_lm_head_screen_pass1_kernel<<<(V + 3) / 4, 128, 0, stream>>>(
        x, q_w, scale_w, err_l2, d_x_norm, d_yhat, d_lmax_ord, d_nonfinite, V, K);
    launch_qwen4_lm_head_screen_sampled_tail(
        d_yhat, err_l2, d_x_norm, d_lmax_ord,
        d_hist, d_thresh_f32, d_lmax_safe_f32, d_pruned_mass_ub, d_tail_tightened,
        d_survivors, d_surv_count, d_nonfinite,
        V, max_survivors, temp, top_p, top_k_eff, min_p, dry_lmax_shift, force_include_tok, stream);
}

void launch_qwen4_head_screen_q6_g64_sampled(
    const __nv_bfloat16* x,
    const uint8_t* q6_w, const uint16_t* scales_f16, const float* err_l2,
    float* d_yhat, float* d_x_norm, int32_t* d_lmax_ord,
    uint32_t* d_hist, float* d_thresh_f32, float* d_lmax_safe_f32, float* d_pruned_mass_ub,
    int32_t* d_tail_tightened,
    int32_t* d_survivors, int32_t* d_surv_count, int32_t* d_nonfinite,
    int V, int K, int max_survivors,
    float temp, float top_p, int top_k_eff, float min_p, float dry_lmax_shift, int32_t force_include_tok,
    cudaStream_t stream) {
    if (V <= 0 || K <= 0 || (K % 64) != 0 || !(temp > 0.0f)) return;
    qwen4_lm_head_screen_prep_kernel<<<1, 256, 0, stream>>>(
        x, K, d_x_norm, d_lmax_ord, d_surv_count, d_nonfinite);
    qwen4_lm_head_screen_q6_g64_pass1_kernel<<<(V + 7) / 8, 256, 0, stream>>>(
        x, q6_w, scales_f16, err_l2, d_x_norm, d_yhat, d_lmax_ord, d_nonfinite, V, K);
    launch_qwen4_lm_head_screen_sampled_tail(
        d_yhat, err_l2, d_x_norm, d_lmax_ord,
        d_hist, d_thresh_f32, d_lmax_safe_f32, d_pruned_mass_ub, d_tail_tightened,
        d_survivors, d_surv_count, d_nonfinite,
        V, max_survivors, temp, top_p, top_k_eff, min_p, dry_lmax_shift, force_include_tok, stream);
}

void launch_qwen4_lm_head_screen_refine_vram_logits(
    const __nv_bfloat16* x, const __nv_bfloat16* w_bf16,
    const int32_t* d_survivors, int sc,
    float* d_surv_logits, int K, cudaStream_t stream) {
    if (sc <= 0) return;
    qwen4_lm_head_screen_refine_vram_logits_kernel<<<sc, 32, 0, stream>>>(
        x, w_bf16, d_survivors, sc, d_surv_logits, K);
}

void launch_qwen4_lm_head_screen_refine_packed_logits(
    const __nv_bfloat16* x, const __nv_bfloat16* d_packed_rows,
    int sc, float* d_surv_logits, int K, cudaStream_t stream) {
    if (sc <= 0) return;
    qwen4_lm_head_screen_refine_packed_kernel<<<sc, 32, 0, stream>>>(
        x, d_packed_rows, sc, d_surv_logits, K);
}

__global__ void qwen4_imatrix_accum_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, double* __restrict__ accum, int T, int D) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    double sum = 0.0;
    for (int t = 0; t < T; ++t) {
        double v = static_cast<double>(__bfloat162float(x[static_cast<size_t>(t) * D + j]));
        sum += v * v;
    }
    accum[j] += sum;
}

void launch_qwen4_imatrix_accum_bf16(
    const __nv_bfloat16* x, double* d_accum, int T, int D, cudaStream_t stream) {
    if (T <= 0 || D <= 0 || !x || !d_accum) return;
    qwen4_imatrix_accum_bf16_kernel<<<(D + 255) / 256, 256, 0, stream>>>(x, d_accum, T, D);
}

} // namespace ink
