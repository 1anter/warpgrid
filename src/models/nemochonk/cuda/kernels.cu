#include "models/nemochonk/cuda/kernels.cuh"
#include <cuda_fp8.h>
#include <cmath>

namespace ink {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    int n_warps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) total = warp_sum(total);
    if (threadIdx.x == 0) smem[0] = total;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale) {
    float c = clamp_scale * tanhf(x / clamp_scale);
    float cb = __bfloat162float(__float2bfloat16(c));
    float r = cb > 0.0f ? cb : 0.0f;
    return r * r;
}

__device__ __forceinline__ float d_mxfp4_e2m1(uint8_t nibble) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nibble & 0x0Fu];
}

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t exp_bits) {
    return __uint_as_float((uint32_t)exp_bits << 23);
}

__global__ void nemochonk_embed_broadcast_kernel(
    const int32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ tok_emb,
    __nv_bfloat16* __restrict__ streams,
    int dim,
    int num_residuals) {
    int t = blockIdx.x;
    int tid = tok_ids[t];
    const __nv_bfloat16* src = tok_emb + (int64_t)tid * dim;
    __nv_bfloat16* dst_base = streams + (int64_t)t * num_residuals * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        __nv_bfloat16 val = src[d];
        for (int s = 0; s < num_residuals; ++s) {
            dst_base[(int64_t)s * dim + d] = val;
        }
    }
}

__global__ void nemochonk_wide_residual_read_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit,
    __nv_bfloat16* __restrict__ out,
    int dim,
    int num_residuals) {
    __shared__ float factors[8];
    if (threadIdx.x < num_residuals) {
        float f = d_sigmoid(read_logit[threadIdx.x]);
        factors[threadIdx.x] = __bfloat162float(__float2bfloat16(f));
    }
    __syncthreads();
    int t = blockIdx.x;
    const __nv_bfloat16* row = streams + (int64_t)t * num_residuals * dim;
    __nv_bfloat16* dst = out + (int64_t)t * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_residuals; ++s) {
            acc = fmaf(factors[s], __bfloat162float(row[(int64_t)s * dim + d]), acc);
        }
        dst[d] = __float2bfloat16(acc);
    }
}

__global__ void nemochonk_wide_residual_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int dim,
    int num_residuals,
    float eps) {
    __shared__ float smem[32];
    __shared__ float factors[8];
    if (threadIdx.x < num_residuals) {
        float f = d_sigmoid(read_logit[threadIdx.x]);
        factors[threadIdx.x] = __bfloat162float(__float2bfloat16(f));
    }
    __syncthreads();

    int t = blockIdx.x;
    const __nv_bfloat16* row = streams + (int64_t)t * num_residuals * dim;
    __nv_bfloat16* dst = out + (int64_t)t * dim;

    if ((dim & 7) == 0 && dim <= 8192) {
        int d8 = dim >> 3;
        float mb_reg[4][8];
        float sq_sum = 0.0f;
        int slot = 0;
        for (int i = threadIdx.x; i < d8; i += blockDim.x, ++slot) {
            float mix[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < num_residuals; ++s) {
                float fac = factors[s];
                uint4 rv = reinterpret_cast<const uint4*>(row + (int64_t)s * dim)[i];
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f2 = __bfloat1622float2(r2[j]);
                    mix[2 * j] = fmaf(fac, f2.x, mix[2 * j]);
                    mix[2 * j + 1] = fmaf(fac, f2.y, mix[2 * j + 1]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mb = __bfloat162float(__float2bfloat16(mix[j]));
                mb_reg[slot][j] = mb;
                sq_sum = fmaf(mb, mb, sq_sum);
            }
        }
        float total_sq = block_sum(sq_sum, smem);
        float inv_rms = rsqrtf(total_sq / (float)dim + eps);

        const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        slot = 0;
        for (int i = threadIdx.x; i < d8; i += blockDim.x, ++slot) {
            uint4 wv = w4[i];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 ov;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2[j]);
                o2[j] = __floats2bfloat162_rn(
                    mb_reg[slot][2 * j] * inv_rms * wf.x,
                    mb_reg[slot][2 * j + 1] * inv_rms * wf.y);
            }
            dst4[i] = ov;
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
    float total_sq = block_sum(sq_sum, smem);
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

__global__ void nemochonk_wide_residual_write_kernel(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    int dim,
    int num_residuals,
    float max_forget) {
    __shared__ float w_fac[8];
    __shared__ float r_fac[8];
    if (threadIdx.x < num_residuals) {
        w_fac[threadIdx.x] = 2.0f * d_sigmoid(write_logit[threadIdx.x]);
        r_fac[threadIdx.x] = 1.0f - max_forget * d_sigmoid(-retention_logit[threadIdx.x]);
    }
    __syncthreads();

    int t = blockIdx.x;
    __nv_bfloat16* row = streams + (int64_t)t * num_residuals * dim;
    const __nv_bfloat16* upd = update + (int64_t)t * dim;
    const __nv_bfloat16* ext = extra_update ? (extra_update + (int64_t)t * dim) : nullptr;

    if ((dim & 7) == 0) {
        int d8 = dim >> 3;
        const uint4* u4 = reinterpret_cast<const uint4*>(upd);
        const uint4* e4 = ext ? reinterpret_cast<const uint4*>(ext) : nullptr;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 uv = u4[i];
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float uf[8];
            if (e4) {
                uint4 ev = e4[i];
                const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&ev);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 a = __bfloat1622float2(u2[j]);
                    float2 b = __bfloat1622float2(e2[j]);
                    uf[2 * j] = a.x + b.x;
                    uf[2 * j + 1] = a.y + b.y;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 a = __bfloat1622float2(u2[j]);
                    uf[2 * j] = a.x;
                    uf[2 * j + 1] = a.y;
                }
            }
            for (int s = 0; s < num_residuals; ++s) {
                uint4* s4 = reinterpret_cast<uint4*>(row + (int64_t)s * dim);
                uint4 xv = s4[i];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                uint4 ov;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                float wf = w_fac[s];
                float rf = r_fac[s];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    o2[j] = __floats2bfloat162_rn(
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

template <typename OutT>
__global__ void nemochonk_bf16_gemv_smem_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int N,
    int K) {
    extern __shared__ __nv_bfloat16 s_x_bf16[];
    int k8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x_bf16);
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        sx4[i] = x4[i];
    }
    for (int k = (k8 << 3) + threadIdx.x; k < K; k += blockDim.x) {
        s_x_bf16[k] = x[k];
    }
    __syncthreads();

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const __nv_bfloat16* w_row = W + (int64_t)warp_id * K;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int i = lane;
    for (; i + 32 < k8; i += 64) {
        uint4 xv0 = sx4[i];
        uint4 wv0 = w4[i];
        uint4 xv1 = sx4[i + 32];
        uint4 wv1 = w4[i + 32];
        const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* w2_0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* w2_1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf0 = __bfloat1622float2(x2_0[j]);
            float2 wf0 = __bfloat1622float2(w2_0[j]);
            acc0 = fmaf(xf0.x, wf0.x, acc0);
            acc0 = fmaf(xf0.y, wf0.y, acc0);
            float2 xf1 = __bfloat1622float2(x2_1[j]);
            float2 wf1 = __bfloat1622float2(w2_1[j]);
            acc1 = fmaf(xf1.x, wf1.x, acc1);
            acc1 = fmaf(xf1.y, wf1.y, acc1);
        }
    }
    for (; i < k8; i += 32) {
        uint4 xv = sx4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            acc0 = fmaf(xf.x, wf.x, acc0);
            acc0 = fmaf(xf.y, wf.y, acc0);
        }
    }
    float acc = acc0 + acc1;
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(s_x_bf16[k]), __bfloat162float(w_row[k]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            y[warp_id] = __float2bfloat16(acc);
        } else {
            y[warp_id] = acc;
        }
    }
}

template <typename OutT>
__global__ void nemochonk_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int N,
    int K) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const __nv_bfloat16* w_row = W + (int64_t)warp_id * K;
    float acc = 0.0f;
    int k8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    for (int i = lane; i < k8; i += 32) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(x[k]), __bfloat162float(w_row[k]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            y[warp_id] = __float2bfloat16(acc);
        } else {
            y[warp_id] = acc;
        }
    }
}

template <typename OutT>
__global__ void nemochonk_mxfp8_linear_smem_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    OutT* __restrict__ y,
    int T,
    int N,
    int K) {
    extern __shared__ __nv_bfloat16 s_x_mxfp8[];
    constexpr int kTile = 1024;
    int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    const uint8_t* w_row = (n < N) ? (W_fp8 + (int64_t)n * K) : nullptr;
    int n_blocks = K >> 5;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = 0; k0 < K; k0 += kTile) {
        int k_len = (k0 + kTile <= K) ? kTile : (K - k0);
        int tile_v4 = k_len >> 3;
        int total_v4 = T * tile_v4;
        uint4* sx4 = reinterpret_cast<uint4*>(s_x_mxfp8);
        for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
            int t = i / tile_v4;
            int c = i - t * tile_v4;
            sx4[i] = reinterpret_cast<const uint4*>(x + (int64_t)t * K + k0)[c];
        }
        __syncthreads();

        if (n < N) {
            for (int k_sub = 0; k_sub < k_len; k_sub += 512) {
                int local_off = k_sub + (lane << 4);
                if (local_off < k_len) {
                    int k_off = k0 + local_off;
                    int blk = k_off >> 5;
                    float sc = W_scale_f32
                        ? W_scale_f32[(int64_t)n * n_blocks + blk]
                        : d_e8m0_to_f32(W_scale_u8[(int64_t)n * n_blocks + blk]);
                    uint4 wv = *reinterpret_cast<const uint4*>(w_row + k_off);
                    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                    float wf[16];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        __nv_fp8_e4m3 q;
                        q.__x = wb[j];
                        wf[j] = (float)q * sc;
                    }
                    for (int t = 0; t < T; ++t) {
                        const uint4* xs = reinterpret_cast<const uint4*>(s_x_mxfp8 + (int64_t)t * k_len + local_off);
                        uint4 x0 = xs[0];
                        uint4 x1 = xs[1];
                        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                        float a = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 f0 = __bfloat1622float2(b0[j]);
                            float2 f1 = __bfloat1622float2(b1[j]);
                            a = fmaf(f0.x, wf[j * 2 + 0], a);
                            a = fmaf(f0.y, wf[j * 2 + 1], a);
                            a = fmaf(f1.x, wf[8 + j * 2 + 0], a);
                            a = fmaf(f1.y, wf[8 + j * 2 + 1], a);
                        }
                        acc[t] += a;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (n >= N) return;
    for (int t = 0; t < T; ++t) {
        float sum = warp_sum(acc[t]);
        if (lane == 0) {
            if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
                y[(int64_t)t * N + n] = __float2bfloat16(sum);
            } else {
                y[(int64_t)t * N + n] = sum;
            }
        }
    }
}

template <typename OutT>
__global__ void nemochonk_mxfp8_linear_fast_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    OutT* __restrict__ y,
    int T,
    int N,
    int K) {
    int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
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
                : d_e8m0_to_f32(W_scale_u8[(int64_t)n * n_blocks + blk]);
            uint4 wv = *reinterpret_cast<const uint4*>(w_row + k_off);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            float wf[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                __nv_fp8_e4m3 q;
                q.__x = wb[j];
                wf[j] = (float)q * sc;
            }
            for (int t = 0; t < T; ++t) {
                const uint4* xs = reinterpret_cast<const uint4*>(x + (int64_t)t * K + k_off);
                uint4 x0 = xs[0];
                uint4 x1 = xs[1];
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float a = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]);
                    float2 f1 = __bfloat1622float2(b1[j]);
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
        float sum = warp_sum(acc[t]);
        if (lane == 0) {
            if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
                y[(int64_t)t * N + n] = __float2bfloat16(sum);
            } else {
                y[(int64_t)t * N + n] = sum;
            }
        }
    }
}

template <typename OutT>
__global__ void nemochonk_mxfp8_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    OutT* __restrict__ y,
    int T,
    int N,
    int K) {
    int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (n >= N || t >= T) return;

    const __nv_bfloat16* x_row = x + (int64_t)t * K;
    const uint8_t* w_row = W_fp8 + (int64_t)n * K;
    int n_blocks = K >> 5;
    float acc = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        float sc = W_scale_f32
            ? W_scale_f32[(int64_t)n * n_blocks + blk]
            : d_e8m0_to_f32(W_scale_u8[(int64_t)n * n_blocks + blk]);
        int k = (blk << 5) + lane;
        __nv_fp8_e4m3 fq;
        fq.__x = w_row[k];
        float wf = (float)fq * sc;
        acc = fmaf(__bfloat162float(x_row[k]), wf, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            y[(int64_t)t * N + n] = __float2bfloat16(acc);
        } else {
            y[(int64_t)t * N + n] = acc;
        }
    }
}

__global__ void nemochonk_gdp_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_conv,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ x_out,
    int T,
    int C,
    int kernel_size,
    __nv_bfloat16* __restrict__ conv_ckpts) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int state_len = kernel_size - 1;
    const __nv_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    __nv_bfloat16* st = conv_state + (int64_t)c * state_len;

    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]);

    __nv_bfloat16 s0 = st[0];
    __nv_bfloat16 s1 = st[1];
    __nv_bfloat16 s2 = st[2];

    for (int t = 0; t < T; ++t) {
        __nv_bfloat16 xt = x_in[(int64_t)t * C + c];
        float acc = __bfloat162float(s0) * w0 +
                    __bfloat162float(s1) * w1 +
                    __bfloat162float(s2) * w2 +
                    __bfloat162float(xt) * w3;
        x_out[(int64_t)t * C + c] = __float2bfloat16(d_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (conv_ckpts) {
            __nv_bfloat16* ck = conv_ckpts + ((int64_t)t * C + c) * state_len;
            ck[0] = s0;
            ck[1] = s1;
            ck[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__global__ void nemochonk_gdp_conv1d_silu_tree_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_conv,
    const __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ x_out,
    const int32_t* __restrict__ d_parent,
    int T,
    int C,
    int kernel_size,
    __nv_bfloat16* __restrict__ conv_ckpts) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int state_len = kernel_size - 1;
    const __nv_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    const __nv_bfloat16* st = conv_state + (int64_t)c * state_len;

    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]);

    __nv_bfloat16 init0 = st[0];
    __nv_bfloat16 init1 = st[1];
    __nv_bfloat16 init2 = st[2];

    for (int t = 0; t < T; ++t) {
        int p1 = d_parent[t];
        int p2 = (p1 >= 0) ? d_parent[p1] : -1;
        int p3 = (p2 >= 0) ? d_parent[p2] : -1;
        __nv_bfloat16 s0, s1, s2;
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
        __nv_bfloat16 xt = x_in[(int64_t)t * C + c];
        float acc = __bfloat162float(s0) * w0 +
                    __bfloat162float(s1) * w1 +
                    __bfloat162float(s2) * w2 +
                    __bfloat162float(xt) * w3;
        x_out[(int64_t)t * C + c] = __float2bfloat16(d_silu(acc));
        if (conv_ckpts) {
            __nv_bfloat16* ck = conv_ckpts + ((int64_t)t * C + c) * state_len;
            ck[0] = s1;
            ck[1] = s2;
            ck[2] = xt;
        }
    }
}

__global__ void nemochonk_gdp_conv1d_silu_prefill_k4_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_conv,
    const __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ x_out,
    int T,
    int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int t0 = blockIdx.y * 8;
    int t_end = t0 + 8;
    if (t_end > T) t_end = T;

    const __nv_bfloat16* wc = w_conv + (int64_t)c * 4;
    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]);

    const __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    auto load_hist = [&](int idx) -> __nv_bfloat16 {
        if (idx < 0) return st[3 + idx];
        return x_in[(int64_t)idx * C + c];
    };

    __nv_bfloat16 s0 = load_hist(t0 - 3);
    __nv_bfloat16 s1 = load_hist(t0 - 2);
    __nv_bfloat16 s2 = load_hist(t0 - 1);

    for (int t = t0; t < t_end; ++t) {
        __nv_bfloat16 xt = x_in[(int64_t)t * C + c];
        float acc = __bfloat162float(s0) * w0 +
                    __bfloat162float(s1) * w1 +
                    __bfloat162float(s2) * w2 +
                    __bfloat162float(xt) * w3;
        x_out[(int64_t)t * C + c] = __float2bfloat16(d_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
}

__global__ void nemochonk_gdp_conv1d_state_update_k4_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ conv_state,
    int T,
    int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    st[0] = x_in[(int64_t)(T - 3) * C + c];
    st[1] = x_in[(int64_t)(T - 2) * C + c];
    st[2] = x_in[(int64_t)(T - 1) * C + c];
}

__global__ void nemochonk_gdp_conv1d_silu_batch_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_conv,
    __nv_bfloat16* const* __restrict__ conv_state_ptrs,
    const int32_t* __restrict__ d_slots,
    __nv_bfloat16* __restrict__ x_out,
    int C,
    int kernel_size) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C) return;
    int state_len = kernel_size - 1;
    const __nv_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    __nv_bfloat16* st = conv_state_ptrs[d_slots[b]] + (int64_t)c * state_len;

    __nv_bfloat16 s0 = st[0];
    __nv_bfloat16 s1 = st[1];
    __nv_bfloat16 s2 = st[2];
    __nv_bfloat16 xt = x_in[(int64_t)b * C + c];
    float acc = __bfloat162float(s0) * __bfloat162float(wc[0]) +
                __bfloat162float(s1) * __bfloat162float(wc[1]) +
                __bfloat162float(s2) * __bfloat162float(wc[2]) +
                __bfloat162float(xt) * __bfloat162float(wc[3]);
    x_out[(int64_t)b * C + c] = __float2bfloat16(d_silu(acc));
    st[0] = s1;
    st[1] = s2;
    st[2] = xt;
}

__global__ void nemochonk_gdp_recurrence_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_in,
    const __nv_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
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

    int warp = threadIdx.x >> 5;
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
        int r = warp + i * 8;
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

    for (int t = 0; t < T; ++t) {
        if (threadIdx.x == 0) {
            float dec = __bfloat162float(decay_in[(int64_t)t * n_heads + h]);
            float g = -a_exp * d_softplus(dec + dt_b);
            if (has_lower_bound && g < lower_bound) g = lower_bound;
            s_decay_mult = expf(g);
            for (int j = 0; j < num_householder; ++j) {
                float b = __bfloat162float(beta_in[((int64_t)t * n_heads + h) * num_householder + j]);
                s_beta[j] = d_sigmoid(b);
            }
        }
        if (threadIdx.x < d_k) {
            s_q[threadIdx.x] = __bfloat162float(q[((int64_t)t * n_heads + h) * d_k + threadIdx.x]);
        }
        __syncthreads();

        float q_sq = (threadIdx.x < d_k) ? (s_q[threadIdx.x] * s_q[threadIdx.x]) : 0.0f;
        float q_norm = sqrtf(block_sum(q_sq, s_red)) + 1e-6f;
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
            float k_norm = sqrtf(block_sum(k_sq, s_red)) + 1e-6f;
            if (threadIdx.x < d_k) s_k[j][threadIdx.x] /= k_norm;
        }
        __syncthreads();

        float dm = s_decay_mult;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_reg[i][0] *= dm;
            s_reg[i][1] *= dm;
            s_reg[i][2] *= dm;
            s_reg[i][3] *= dm;
        }

        int c0 = lane * 4;
        for (int j = 0; j < num_householder; ++j) {
            float k0 = s_k[j][c0 + 0];
            float k1 = s_k[j][c0 + 1];
            float k2 = s_k[j][c0 + 2];
            float k3 = s_k[j][c0 + 3];
            float bj = s_beta[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = warp + i * 8;
                if (r < d_v) {
                    float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                    dot = warp_sum(dot);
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
            int r = warp + i * 8;
            if (r < d_v) {
                float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
                dot = warp_sum(dot);
                if (lane == 0) {
                    out[((int64_t)t * n_heads + h) * d_v + r] = __float2bfloat16(dot * inv_sqrt_dk);
                }
            }
        }
        if (ssm_ckpts) {
            float* C_h = ssm_ckpts + ((int64_t)t * n_heads + h) * d_v * d_k;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = warp + i * 8;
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
        int r = warp + i * 8;
        if (r < d_v) {
            float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
            reinterpret_cast<float4*>(S_h + (int64_t)r * d_k)[lane] = fv;
        }
    }
}

__global__ void nemochonk_gdp_recurrence_tree_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_in,
    const __nv_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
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

    int warp = threadIdx.x >> 5;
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
        int r = warp + i * 8;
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
    int cur_state_node = -1;

    for (int t = 0; t < T; ++t) {
        const int par = d_parent[t];
        if (par != cur_state_node) {
            const float* src_S = (par < 0) ? S_h : (ssm_ckpts + ((int64_t)par * n_heads + h) * d_v * d_k);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = warp + i * 8;
                if (r < d_v) {
                    float4 fv = reinterpret_cast<const float4*>(src_S + (int64_t)r * d_k)[lane];
                    s_reg[i][0] = fv.x;
                    s_reg[i][1] = fv.y;
                    s_reg[i][2] = fv.z;
                    s_reg[i][3] = fv.w;
                }
            }
        }

        if (threadIdx.x == 0) {
            float dec = __bfloat162float(decay_in[(int64_t)t * n_heads + h]);
            float g = -a_exp * d_softplus(dec + dt_b);
            if (has_lower_bound && g < lower_bound) g = lower_bound;
            s_decay_mult = expf(g);
            for (int j = 0; j < num_householder; ++j) {
                float b = __bfloat162float(beta_in[((int64_t)t * n_heads + h) * num_householder + j]);
                s_beta[j] = d_sigmoid(b);
            }
        }
        if (threadIdx.x < d_k) {
            s_q[threadIdx.x] = __bfloat162float(q[((int64_t)t * n_heads + h) * d_k + threadIdx.x]);
        }
        __syncthreads();

        float q_sq = (threadIdx.x < d_k) ? (s_q[threadIdx.x] * s_q[threadIdx.x]) : 0.0f;
        float q_norm = sqrtf(block_sum(q_sq, s_red)) + 1e-6f;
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
            float k_norm = sqrtf(block_sum(k_sq, s_red)) + 1e-6f;
            if (threadIdx.x < d_k) s_k[j][threadIdx.x] /= k_norm;
        }
        __syncthreads();

        float dm = s_decay_mult;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_reg[i][0] *= dm;
            s_reg[i][1] *= dm;
            s_reg[i][2] *= dm;
            s_reg[i][3] *= dm;
        }

        int c0 = lane * 4;
        for (int j = 0; j < num_householder; ++j) {
            float k0 = s_k[j][c0 + 0];
            float k1 = s_k[j][c0 + 1];
            float k2 = s_k[j][c0 + 2];
            float k3 = s_k[j][c0 + 3];
            float bj = s_beta[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = warp + i * 8;
                if (r < d_v) {
                    float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                    dot = warp_sum(dot);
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
            int r = warp + i * 8;
            if (r < d_v) {
                float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
                dot = warp_sum(dot);
                if (lane == 0) {
                    out[((int64_t)t * n_heads + h) * d_v + r] = __float2bfloat16(dot * inv_sqrt_dk);
                }
            }
        }
        if (ssm_ckpts) {
            float* C_h = ssm_ckpts + ((int64_t)t * n_heads + h) * d_v * d_k;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = warp + i * 8;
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

__global__ void nemochonk_gdp_recurrence_batch_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_in,
    const __nv_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* const* __restrict__ ssm_state_ptrs,
    const int32_t* __restrict__ d_slots,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads) return;

    int warp = threadIdx.x >> 5;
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
        int r = warp + i * 8;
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

    if (threadIdx.x == 0) {
        float dec = __bfloat162float(decay_in[(int64_t)b * n_heads + h]);
        float g = -a_exp * d_softplus(dec + dt_b);
        if (has_lower_bound && g < lower_bound) g = lower_bound;
        s_decay_mult = expf(g);
        for (int j = 0; j < num_householder; ++j) {
            float bv = __bfloat162float(beta_in[((int64_t)b * n_heads + h) * num_householder + j]);
            s_beta[j] = d_sigmoid(bv);
        }
    }
    if (threadIdx.x < d_k) {
        s_q[threadIdx.x] = __bfloat162float(q[((int64_t)b * n_heads + h) * d_k + threadIdx.x]);
    }
    __syncthreads();

    float q_sq = (threadIdx.x < d_k) ? (s_q[threadIdx.x] * s_q[threadIdx.x]) : 0.0f;
    float q_norm = sqrtf(block_sum(q_sq, s_red)) + 1e-6f;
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
        float k_norm = sqrtf(block_sum(k_sq, s_red)) + 1e-6f;
        if (threadIdx.x < d_k) s_k[j][threadIdx.x] /= k_norm;
    }
    __syncthreads();

    float dm = s_decay_mult;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_reg[i][0] *= dm;
        s_reg[i][1] *= dm;
        s_reg[i][2] *= dm;
        s_reg[i][3] *= dm;
    }

    int c0 = lane * 4;
    for (int j = 0; j < num_householder; ++j) {
        float k0 = s_k[j][c0 + 0];
        float k1 = s_k[j][c0 + 1];
        float k2 = s_k[j][c0 + 2];
        float k3 = s_k[j][c0 + 3];
        float bj = s_beta[j];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = warp + i * 8;
            if (r < d_v) {
                float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                dot = warp_sum(dot);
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
        int r = warp + i * 8;
        if (r < d_v) {
            float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
            dot = warp_sum(dot);
            if (lane == 0) {
                out[((int64_t)b * n_heads + h) * d_v + r] = __float2bfloat16(dot * inv_sqrt_dk);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = warp + i * 8;
        if (r < d_v) {
            float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
            reinterpret_cast<float4*>(S_h + (int64_t)r * d_k)[lane] = fv;
        }
    }
}

__global__ void nemochonk_gdp_gated_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ y_in,
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int d_v,
    float eps) {
    int t = blockIdx.y;
    int h = blockIdx.x;
    int lane = threadIdx.x;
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
            float zv = yv * d_silu(gv);
            z_reg[i] = zv;
            sq += zv * zv;
        }
    }
    sq = warp_sum(sq);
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
    __nv_bfloat16* __restrict__ x,
    int n_elems,
    float clamp_scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float v = __bfloat162float(x[idx]);
    x[idx] = __float2bfloat16(d_clamped_relu2(v, clamp_scale));
}

__global__ void nemochonk_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int dim,
    float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    const __nv_bfloat16* src = x + (int64_t)t * dim;
    __nv_bfloat16* dst = y + (int64_t)t * dim;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    float total = block_sum(sq, smem);
    float inv_rms = rsqrtf(total / (float)dim + eps);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        dst[d] = __float2bfloat16(v * inv_rms * __bfloat162float(w[d]));
    }
}

__global__ void nemochonk_f32_to_bf16_kernel(
    const float* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    y[idx] = __float2bfloat16(x[idx]);
}

__global__ void nemochonk_mxfp8_dequant_bf16_kernel(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K) {
    int64_t total_blocks = (int64_t)N * (int64_t)(K >> 5);
    int64_t blk_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk_idx >= total_blocks) return;
    float sc = W_scale_f32 ? W_scale_f32[blk_idx] : d_e8m0_to_f32(W_scale_u8[blk_idx]);
    const uint4* src = reinterpret_cast<const uint4*>(W_fp8 + (blk_idx << 5));
    uint4* dst = reinterpret_cast<uint4*>(out_bf16 + (blk_idx << 5));
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint4 wv = src[half];
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        uint4 o0, o1;
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_fp8_e4m3 q0, q1, q2, q3;
            q0.__x = wb[2 * j];
            q1.__x = wb[2 * j + 1];
            q2.__x = wb[8 + 2 * j];
            q3.__x = wb[8 + 2 * j + 1];
            b0[j] = __floats2bfloat162_rn((float)q0 * sc, (float)q1 * sc);
            b1[j] = __floats2bfloat162_rn((float)q2 * sc, (float)q3 * sc);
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
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_sel_ids[32];
    __shared__ float s_sel_scores[32];

    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        float l = row[e];
        float s = d_sigmoid(l);
        float b = biases ? biases[e] : 0.0f;
        s_scores[e] = s;
        s_keys[e] = bias_on_logits ? (l + b) : (s + b);
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;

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
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, offset);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, offset);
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
            for (int offset = 16; offset > 0; offset >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wbv, offset);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wbi, offset);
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
    const __nv_bfloat16* __restrict__ h_lat,
    const int32_t* __restrict__ slot_ids,
    const uint8_t* __restrict__ w1_packed,
    const uint8_t* __restrict__ w1_scale,
    __nv_bfloat16* __restrict__ inter_out,
    int topk,
    int I,
    int D_lat,
    float clamp_scale) {
    int k_idx = blockIdx.y;
    int t = blockIdx.z;
    int32_t sid = slot_ids[(int64_t)t * topk + k_idx];
    if (sid < 0) return;

    extern __shared__ float s_x_f32[];
    const __nv_bfloat16* x = h_lat + (int64_t)t * D_lat;
    for (int d = threadIdx.x; d < D_lat; d += blockDim.x) {
        s_x_f32[d] = __bfloat162float(x[d]);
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
        float sc = d_e8m0_to_f32(s_row[blk]);
        const uint4 wv = reinterpret_cast<const uint4*>(w_row)[blk];
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        const float* xb = s_x_f32 + (blk << 5);
        float blk_acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wb[j];
            blk_acc = fmaf(xb[2 * j], d_mxfp4_e2m1(byte & 0x0Fu), blk_acc);
            blk_acc = fmaf(xb[2 * j + 1], d_mxfp4_e2m1(byte >> 4), blk_acc);
        }
        acc = fmaf(blk_acc, sc, acc);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (lane8 == 0) {
        inter_out[((int64_t)t * topk + k_idx) * I + row] = __float2bfloat16(d_clamped_relu2(acc, clamp_scale));
    }
}

__global__ void nemochonk_mxfp4_expert_w2_splitk_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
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

    int warps_per_block = blockDim.x >> 5;
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= D_lat) return;

    float wt = topk_wts[(int64_t)t * topk + k_idx];
    int half_i = I >> 1;
    int n_blocks = I >> 5;
    const __nv_bfloat16* x = inter_in + ((int64_t)t * topk + k_idx) * I;
    const uint8_t* w_row = w2_packed + ((int64_t)sid * D_lat + row) * half_i;
    const uint8_t* s_row = w2_scale + ((int64_t)sid * D_lat + row) * n_blocks;

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        float sc = d_e8m0_to_f32(s_row[blk]);
        const uint4 wv = reinterpret_cast<const uint4*>(w_row)[blk];
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        const uint4* xv4 = reinterpret_cast<const uint4*>(x + (blk << 5));
        float blk_acc = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 xg = xv4[g];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xg);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t byte = wb[g * 4 + j];
                float2 xf = __bfloat1622float2(x2[j]);
                blk_acc = fmaf(xf.x, d_mxfp4_e2m1(byte & 0x0Fu), blk_acc);
                blk_acc = fmaf(xf.y, d_mxfp4_e2m1(byte >> 4), blk_acc);
            }
        }
        acc = fmaf(blk_acc, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        atomicAdd(&y_lat_f32[(int64_t)t * D_lat + row], acc * wt);
    }
}

__global__ void nemochonk_moe_group_slots_kernel(
    const int32_t* __restrict__ slot_ids,
    int32_t* __restrict__ d_num_active,
    int32_t* __restrict__ grp_slots,
    int32_t* __restrict__ grp_offsets,
    int32_t* __restrict__ grp_toks,
    int32_t* __restrict__ grp_ks,
    int total_pairs,
    int topk,
    int e_count) {
    __shared__ int32_t s_counts[1024];
    __shared__ int32_t s_offsets[1024];
    __shared__ int32_t s_slot_to_grp[1024];
    for (int s = threadIdx.x; s < e_count; s += blockDim.x) {
        s_counts[s] = 0;
        s_slot_to_grp[s] = -1;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
        int32_t sid = slot_ids[i];
        if (sid >= 0 && sid < e_count) {
            atomicAdd(&s_counts[sid], 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int na = 0;
        int off = 0;
        for (int s = 0; s < e_count; ++s) {
            int c = s_counts[s];
            if (c > 0) {
                s_slot_to_grp[s] = na;
                grp_slots[na] = s;
                grp_offsets[na] = off;
                s_offsets[na] = off;
                off += c;
                ++na;
            }
        }
        grp_offsets[na] = off;
        d_num_active[0] = na;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
        int32_t sid = slot_ids[i];
        if (sid >= 0 && sid < e_count) {
            int g = s_slot_to_grp[sid];
            int pos = atomicAdd(&s_offsets[g], 1);
            grp_toks[pos] = i / topk;
            grp_ks[pos] = i % topk;
        }
    }
}

__global__ void nemochonk_mxfp4_grouped_w1_kernel(
    const __nv_bfloat16* __restrict__ h_lat,
    const int32_t* __restrict__ d_num_active,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ grp_offsets,
    const int32_t* __restrict__ grp_toks,
    const int32_t* __restrict__ grp_ks,
    const uint8_t* __restrict__ w1_packed,
    const uint8_t* __restrict__ w1_scale,
    __nv_bfloat16* __restrict__ inter_out,
    int topk,
    int I,
    int D_lat,
    float clamp_scale,
    int tile_m) {
    extern __shared__ __nv_bfloat16 s_x_grp[];
    int e = blockIdx.y;
    if (d_num_active && e >= d_num_active[0]) return;
    int sid = grp_slots[e];
    int m0 = grp_offsets[e];
    int m1 = grp_offsets[e + 1];
    if (sid < 0 || m0 >= m1) return;

    int sub_id = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int rows_per_block = blockDim.x >> 3;
    int row = blockIdx.x * rows_per_block + sub_id;

    int half_d = D_lat >> 1;
    int n_blocks = D_lat >> 5;
    const uint8_t* w_row = (row < I) ? (w1_packed + ((int64_t)sid * I + row) * half_d) : nullptr;
    const uint8_t* s_row = (row < I) ? (w1_scale + ((int64_t)sid * I + row) * n_blocks) : nullptr;

    if (m1 - m0 == 1) {
        int t = grp_toks[m0];
        int k_idx = grp_ks[m0];
        float* s_x_f32 = reinterpret_cast<float*>(s_x_grp);
        const __nv_bfloat16* x = h_lat + (int64_t)t * D_lat;
        for (int d = threadIdx.x; d < D_lat; d += blockDim.x) {
            s_x_f32[d] = __bfloat162float(x[d]);
        }
        __syncthreads();
        if (row >= I) return;
        float acc = 0.0f;
        for (int blk = lane8; blk < n_blocks; blk += 8) {
            float sc = d_e8m0_to_f32(s_row[blk]);
            const uint4 wv = reinterpret_cast<const uint4*>(w_row)[blk];
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            const float* xb = s_x_f32 + (blk << 5);
            float blk_acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = wb[j];
                blk_acc = fmaf(xb[2 * j], d_mxfp4_e2m1(byte & 0x0Fu), blk_acc);
                blk_acc = fmaf(xb[2 * j + 1], d_mxfp4_e2m1(byte >> 4), blk_acc);
            }
            acc = fmaf(blk_acc, sc, acc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (lane8 == 0) {
            inter_out[((int64_t)t * topk + k_idx) * I + row] = __float2bfloat16(d_clamped_relu2(acc, clamp_scale));
        }
        return;
    }

    for (int p0 = m0; p0 < m1; p0 += tile_m) {
        int m = (p0 + tile_m <= m1) ? tile_m : (m1 - p0);
        int toks[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int ks[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int u = 0; u < m; ++u) {
            toks[u] = grp_toks[p0 + u];
            ks[u] = grp_ks[p0 + u];
        }
        int row_v4 = D_lat >> 3;
        int total_v4 = m * row_v4;
        uint4* sx4 = reinterpret_cast<uint4*>(s_x_grp);
        for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
            int u = i / row_v4;
            int c = i - u * row_v4;
            sx4[i] = reinterpret_cast<const uint4*>(h_lat + (int64_t)toks[u] * D_lat)[c];
        }
        __syncthreads();

        if (row < I) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int blk = lane8; blk < n_blocks; blk += 8) {
                float sc = d_e8m0_to_f32(s_row[blk]);
                const uint4 wv = reinterpret_cast<const uint4*>(w_row)[blk];
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                float blk_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float w0 = d_mxfp4_e2m1(wb[g * 4 + 0] & 0x0Fu);
                    float w1 = d_mxfp4_e2m1(wb[g * 4 + 0] >> 4);
                    float w2 = d_mxfp4_e2m1(wb[g * 4 + 1] & 0x0Fu);
                    float w3 = d_mxfp4_e2m1(wb[g * 4 + 1] >> 4);
                    float w4 = d_mxfp4_e2m1(wb[g * 4 + 2] & 0x0Fu);
                    float w5 = d_mxfp4_e2m1(wb[g * 4 + 2] >> 4);
                    float w6 = d_mxfp4_e2m1(wb[g * 4 + 3] & 0x0Fu);
                    float w7 = d_mxfp4_e2m1(wb[g * 4 + 3] >> 4);
                    for (int u = 0; u < m; ++u) {
                        uint4 xg = reinterpret_cast<const uint4*>(s_x_grp + (int64_t)u * D_lat + (blk << 5))[g];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xg);
                        float2 f0 = __bfloat1622float2(x2[0]);
                        float2 f1 = __bfloat1622float2(x2[1]);
                        float2 f2 = __bfloat1622float2(x2[2]);
                        float2 f3 = __bfloat1622float2(x2[3]);
                        float b = blk_acc[u];
                        b = fmaf(f0.x, w0, b);
                        b = fmaf(f0.y, w1, b);
                        b = fmaf(f1.x, w2, b);
                        b = fmaf(f1.y, w3, b);
                        b = fmaf(f2.x, w4, b);
                        b = fmaf(f2.y, w5, b);
                        b = fmaf(f3.x, w6, b);
                        b = fmaf(f3.y, w7, b);
                        blk_acc[u] = b;
                    }
                }
                for (int u = 0; u < m; ++u) {
                    acc[u] = fmaf(blk_acc[u], sc, acc[u]);
                }
            }
            for (int u = 0; u < m; ++u) {
                float a = acc[u];
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                if (lane8 == 0) {
                    inter_out[((int64_t)toks[u] * topk + ks[u]) * I + row] = __float2bfloat16(d_clamped_relu2(a, clamp_scale));
                }
            }
        }
        __syncthreads();
    }
}

__global__ void nemochonk_mxfp4_grouped_w2_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ d_num_active,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ grp_offsets,
    const int32_t* __restrict__ grp_toks,
    const int32_t* __restrict__ grp_ks,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ y_lat_f32,
    int topk,
    int D_lat,
    int I) {
    int e = blockIdx.y;
    if (d_num_active && e >= d_num_active[0]) return;
    int sid = grp_slots[e];
    int m0 = grp_offsets[e];
    int m1 = grp_offsets[e + 1];
    if (sid < 0 || m0 >= m1) return;

    int warps_per_block = blockDim.x >> 5;
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= D_lat) return;

    int half_i = I >> 1;
    int n_blocks = I >> 5;
    const uint8_t* w_row = w2_packed + ((int64_t)sid * D_lat + row) * half_i;
    const uint8_t* s_row = w2_scale + ((int64_t)sid * D_lat + row) * n_blocks;

    if (m1 - m0 == 1) {
        int t = grp_toks[m0];
        int k_idx = grp_ks[m0];
        float wt = topk_wts[(int64_t)t * topk + k_idx];
        const __nv_bfloat16* x = inter_in + ((int64_t)t * topk + k_idx) * I;
        float acc = 0.0f;
        for (int blk = lane; blk < n_blocks; blk += 32) {
            float sc = d_e8m0_to_f32(s_row[blk]);
            const uint4 wv = reinterpret_cast<const uint4*>(w_row)[blk];
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            const uint4* xv4 = reinterpret_cast<const uint4*>(x + (blk << 5));
            float blk_acc = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint4 xg = xv4[g];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xg);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint8_t byte = wb[g * 4 + j];
                    float2 xf = __bfloat1622float2(x2[j]);
                    blk_acc = fmaf(xf.x, d_mxfp4_e2m1(byte & 0x0Fu), blk_acc);
                    blk_acc = fmaf(xf.y, d_mxfp4_e2m1(byte >> 4), blk_acc);
                }
            }
            acc = fmaf(blk_acc, sc, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            atomicAdd(&y_lat_f32[(int64_t)t * D_lat + row], acc * wt);
        }
        return;
    }

    for (int p0 = m0; p0 < m1; p0 += 8) {
        int m = (p0 + 8 <= m1) ? 8 : (m1 - p0);
        int toks[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float wts[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const __nv_bfloat16* xs[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        for (int u = 0; u < m; ++u) {
            int t = grp_toks[p0 + u];
            int k = grp_ks[p0 + u];
            toks[u] = t;
            wts[u] = topk_wts[(int64_t)t * topk + k];
            xs[u] = inter_in + ((int64_t)t * topk + k) * I;
        }
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int blk = lane; blk < n_blocks; blk += 32) {
            float sc = d_e8m0_to_f32(s_row[blk]);
            const uint4 wv = reinterpret_cast<const uint4*>(w_row)[blk];
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            float blk_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float w0 = d_mxfp4_e2m1(wb[g * 4 + 0] & 0x0Fu);
                float w1 = d_mxfp4_e2m1(wb[g * 4 + 0] >> 4);
                float w2 = d_mxfp4_e2m1(wb[g * 4 + 1] & 0x0Fu);
                float w3 = d_mxfp4_e2m1(wb[g * 4 + 1] >> 4);
                float w4 = d_mxfp4_e2m1(wb[g * 4 + 2] & 0x0Fu);
                float w5 = d_mxfp4_e2m1(wb[g * 4 + 2] >> 4);
                float w6 = d_mxfp4_e2m1(wb[g * 4 + 3] & 0x0Fu);
                float w7 = d_mxfp4_e2m1(wb[g * 4 + 3] >> 4);
                for (int u = 0; u < m; ++u) {
                    uint4 xg = reinterpret_cast<const uint4*>(xs[u] + (blk << 5))[g];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xg);
                    float2 f0 = __bfloat1622float2(x2[0]);
                    float2 f1 = __bfloat1622float2(x2[1]);
                    float2 f2 = __bfloat1622float2(x2[2]);
                    float2 f3 = __bfloat1622float2(x2[3]);
                    float b = blk_acc[u];
                    b = fmaf(f0.x, w0, b);
                    b = fmaf(f0.y, w1, b);
                    b = fmaf(f1.x, w2, b);
                    b = fmaf(f1.y, w3, b);
                    b = fmaf(f2.x, w4, b);
                    b = fmaf(f2.y, w5, b);
                    b = fmaf(f3.x, w6, b);
                    b = fmaf(f3.y, w7, b);
                    blk_acc[u] = b;
                }
            }
            for (int u = 0; u < m; ++u) {
                acc[u] = fmaf(blk_acc[u], sc, acc[u]);
            }
        }
        for (int u = 0; u < m; ++u) {
            float a = warp_sum(acc[u]);
            if (lane == 0) {
                atomicAdd(&y_lat_f32[(int64_t)toks[u] * D_lat + row], a * wts[u]);
            }
        }
    }
}

__global__ void nemochonk_mxfp4_expert_w2_accum_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ slot_ids,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ y_lat,
    int topk,
    int D_lat,
    int I) {
    int warps_per_block = blockDim.x >> 5;
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * warps_per_block + warp_in_block;
    int t = blockIdx.y;
    if (row >= D_lat) return;

    int half_i = I >> 1;
    int n_blocks = I >> 5;
    float total = 0.0f;

    for (int k_idx = 0; k_idx < topk; ++k_idx) {
        int32_t sid = slot_ids[(int64_t)t * topk + k_idx];
        if (sid < 0) continue;
        float wt = topk_wts[(int64_t)t * topk + k_idx];
        const __nv_bfloat16* x = inter_in + ((int64_t)t * topk + k_idx) * I;
        const uint8_t* w_row = w2_packed + ((int64_t)sid * D_lat + row) * half_i;
        const uint8_t* s_row = w2_scale + ((int64_t)sid * D_lat + row) * n_blocks;

        float acc = 0.0f;
        for (int blk = lane; blk < n_blocks; blk += 32) {
            float sc = d_e8m0_to_f32(s_row[blk]);
            const uint4 wv = reinterpret_cast<const uint4*>(w_row)[blk];
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            const uint4* xv4 = reinterpret_cast<const uint4*>(x + (blk << 5));
            float blk_acc = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint4 xg = xv4[g];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xg);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint8_t byte = wb[g * 4 + j];
                    float2 xf = __bfloat1622float2(x2[j]);
                    blk_acc = fmaf(xf.x, d_mxfp4_e2m1(byte & 0x0Fu), blk_acc);
                    blk_acc = fmaf(xf.y, d_mxfp4_e2m1(byte >> 4), blk_acc);
                }
            }
            acc = fmaf(blk_acc, sc, acc);
        }
        total = fmaf(acc, wt, total);
    }
    total = warp_sum(total);
    if (lane == 0) {
        y_lat[(int64_t)t * D_lat + row] = __float2bfloat16(total);
    }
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
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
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
        int n_warps = (blockDim.x + 31) >> 5;
        best_v = (lane < n_warps) ? s_val[lane] : -1e30f;
        best_i = (lane < n_warps) ? s_idx[lane] : 0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_id[0] = best_i;
    }
}

__global__ void nemochonk_argmax_f32_local_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_pair,
    int vocab_local,
    int vocab_start) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    float best_v = -1e30f;
    int32_t best_i = vocab_start;
    for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
        float v = logits[i];
        int32_t gid = vocab_start + i;
        if (v > best_v) {
            best_v = v;
            best_i = gid;
        }
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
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
        int n_warps = (blockDim.x + 31) >> 5;
        best_v = (lane < n_warps) ? s_val[lane] : -1e30f;
        best_i = (lane < n_warps) ? s_idx[lane] : vocab_start;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_pair[0] = best_v;
            out_pair[1] = __int_as_float(best_i);
        }
    }
}

__global__ void nemochonk_argmax_pair_reduce_kernel(
    const float* __restrict__ all_pairs,
    int32_t* __restrict__ out_id,
    int tp_size) {
    int t = blockIdx.x;
    if (threadIdx.x != 0) return;
    float best_v = all_pairs[(int64_t)t * 2];
    int32_t best_i = __float_as_int(all_pairs[(int64_t)t * 2 + 1]);
    for (int r = 1; r < tp_size; ++r) {
        int64_t off = ((int64_t)r * gridDim.x + t) * 2;
        float v = all_pairs[off];
        int32_t id = __float_as_int(all_pairs[off + 1]);
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }
    out_id[t] = best_i;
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
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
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
        int n_warps = (blockDim.x + 31) >> 5;
        best_v = (lane < n_warps) ? s_val[lane] : -1e30f;
        best_i = (lane < n_warps) ? s_idx[lane] : 0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_ids[t] = best_i;
    }
}

__global__ void nemochonk_argmax_f32_local_batch_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_pairs,
    int vocab_local,
    int vocab_start) {
    int t = blockIdx.x;
    const float* row = logits + (int64_t)t * vocab_local;
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    float best_v = -1e30f;
    int32_t best_i = vocab_start;
    for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
        float v = row[i];
        int32_t gid = vocab_start + i;
        if (v > best_v) {
            best_v = v;
            best_i = gid;
        }
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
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
        int n_warps = (blockDim.x + 31) >> 5;
        best_v = (lane < n_warps) ? s_val[lane] : -1e30f;
        best_i = (lane < n_warps) ? s_idx[lane] : vocab_start;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_pairs[2 * t] = best_v;
            out_pairs[2 * t + 1] = __int_as_float(best_i);
        }
    }
}

__global__ void nemochonk_embed_rows_kernel(
    const int32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ tok_emb,
    __nv_bfloat16* __restrict__ out,
    int dim) {
    int t = blockIdx.x;
    int tid = tok_ids[t];
    const __nv_bfloat16* src = tok_emb + (int64_t)tid * dim;
    __nv_bfloat16* dst = out + (int64_t)t * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        dst[d] = src[d];
    }
}

__global__ void nemochonk_concat_2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int dim) {
    int t = blockIdx.x;
    const __nv_bfloat16* sa = a + (int64_t)t * dim;
    const __nv_bfloat16* sb = b + (int64_t)t * dim;
    __nv_bfloat16* dst = out + (int64_t)t * (2 * dim);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        dst[d] = sa[d];
        dst[dim + d] = sb[d];
    }
}

__global__ void nemochonk_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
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
    const __nv_bfloat16* tok_emb,
    __nv_bfloat16* streams,
    int T,
    int dim,
    int num_residuals,
    cudaStream_t stream) {
    nemochonk_embed_broadcast_kernel<<<T, 256, 0, stream>>>(tok_ids, tok_emb, streams, dim, num_residuals);
}

void launch_nemochonk_wide_residual_read_rmsnorm(
    const __nv_bfloat16* streams,
    const float* read_logit,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    int T,
    int dim,
    int num_residuals,
    float eps,
    cudaStream_t stream) {
    nemochonk_wide_residual_read_rmsnorm_kernel<<<T, 256, 0, stream>>>(
        streams, read_logit, norm_w, out, dim, num_residuals, eps);
}

void launch_nemochonk_wide_residual_read(
    const __nv_bfloat16* streams,
    const float* read_logit,
    __nv_bfloat16* out,
    int T,
    int dim,
    int num_residuals,
    cudaStream_t stream) {
    nemochonk_wide_residual_read_kernel<<<T, 256, 0, stream>>>(
        streams, read_logit, out, dim, num_residuals);
}

void launch_nemochonk_wide_residual_write(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const float* write_logit,
    const float* retention_logit,
    int T,
    int dim,
    int num_residuals,
    float max_forget,
    cudaStream_t stream) {
    nemochonk_wide_residual_write_kernel<<<T, 256, 0, stream>>>(
        streams, update, extra_update, write_logit, retention_logit, dim, num_residuals, max_forget);
}

void launch_nemochonk_bf16_gemv(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream) {
    int warps_per_block = 8;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    if (K <= 16384) {
        size_t smem = (size_t)K * sizeof(__nv_bfloat16);
        nemochonk_bf16_gemv_smem_kernel<__nv_bfloat16><<<blocks, warps_per_block * 32, smem, stream>>>(x, W, y, N, K);
    } else {
        nemochonk_bf16_gemv_kernel<__nv_bfloat16><<<blocks, warps_per_block * 32, 0, stream>>>(x, W, y, N, K);
    }
}

void launch_nemochonk_bf16_gemv_f32(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    float* y,
    int N,
    int K,
    cudaStream_t stream) {
    int warps_per_block = 8;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    if (K <= 16384) {
        size_t smem = (size_t)K * sizeof(__nv_bfloat16);
        nemochonk_bf16_gemv_smem_kernel<float><<<blocks, warps_per_block * 32, smem, stream>>>(x, W, y, N, K);
    } else {
        nemochonk_bf16_gemv_kernel<float><<<blocks, warps_per_block * 32, 0, stream>>>(x, W, y, N, K);
    }
}

void launch_nemochonk_mxfp8_linear(
    const __nv_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    __nv_bfloat16* y,
    int T,
    int N,
    int K,
    cudaStream_t stream) {
    int warps_per_block = 8;
    if (T >= 1 && T <= 8 && (K & 31) == 0) {
        int blocks = (N + warps_per_block - 1) / warps_per_block;
        int tile_k = (K < 1024) ? K : 1024;
        size_t smem = (size_t)T * (size_t)tile_k * sizeof(__nv_bfloat16);
        nemochonk_mxfp8_linear_smem_kernel<__nv_bfloat16><<<blocks, warps_per_block * 32, smem, stream>>>(
            x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K);
        return;
    }
    dim3 grid((N + warps_per_block - 1) / warps_per_block, T);
    nemochonk_mxfp8_linear_kernel<__nv_bfloat16><<<grid, warps_per_block * 32, 0, stream>>>(
        x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K);
}

void launch_nemochonk_mxfp8_linear_f32(
    const __nv_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    float* y,
    int T,
    int N,
    int K,
    cudaStream_t stream) {
    int warps_per_block = 8;
    if (T >= 1 && T <= 8 && (K & 31) == 0) {
        int blocks = (N + warps_per_block - 1) / warps_per_block;
        int tile_k = (K < 1024) ? K : 1024;
        size_t smem = (size_t)T * (size_t)tile_k * sizeof(__nv_bfloat16);
        nemochonk_mxfp8_linear_smem_kernel<float><<<blocks, warps_per_block * 32, smem, stream>>>(
            x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K);
        return;
    }
    dim3 grid((N + warps_per_block - 1) / warps_per_block, T);
    nemochonk_mxfp8_linear_kernel<float><<<grid, warps_per_block * 32, 0, stream>>>(
        x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K);
}

void launch_nemochonk_gdp_conv1d_silu_batch(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_conv,
    __nv_bfloat16* const* conv_state_ptrs,
    const int32_t* d_slots,
    __nv_bfloat16* x_out,
    int B,
    int C,
    int kernel_size,
    cudaStream_t stream) {
    dim3 grid((C + 255) / 256, B);
    nemochonk_gdp_conv1d_silu_batch_kernel<<<grid, 256, 0, stream>>>(
        x_in, w_conv, conv_state_ptrs, d_slots, x_out, C, kernel_size);
}

void launch_nemochonk_gdp_recurrence_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* decay_in,
    const __nv_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    float* const* ssm_state_ptrs,
    const int32_t* d_slots,
    __nv_bfloat16* out,
    int B,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    cudaStream_t stream) {
    dim3 grid(n_heads, B);
    nemochonk_gdp_recurrence_batch_kernel<<<grid, 256, 0, stream>>>(
        q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state_ptrs, d_slots, out,
        n_heads, d_k, d_v, num_householder, has_lower_bound, lower_bound);
}

void launch_nemochonk_gdp_conv1d_silu(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_conv,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* x_out,
    int T,
    int C,
    int kernel_size,
    cudaStream_t stream,
    __nv_bfloat16* conv_ckpts) {
    int blocks = (C + 255) / 256;
    if (T >= 16 && kernel_size == 4 && conv_ckpts == nullptr) {
        dim3 grid(blocks, (T + 7) / 8);
        nemochonk_gdp_conv1d_silu_prefill_k4_kernel<<<grid, 256, 0, stream>>>(
            x_in, w_conv, conv_state, x_out, T, C);
        nemochonk_gdp_conv1d_state_update_k4_kernel<<<blocks, 256, 0, stream>>>(
            x_in, conv_state, T, C);
        return;
    }
    nemochonk_gdp_conv1d_silu_kernel<<<blocks, 256, 0, stream>>>(
        x_in, w_conv, conv_state, x_out, T, C, kernel_size, conv_ckpts);
}

__global__ void nemochonk_gdp_recurrence_prefill_dk128_dv64_nh3_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_in,
    const __nv_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int T,
    int n_heads,
    bool has_lower_bound,
    float lower_bound) {
    int h = blockIdx.x;
    int v_half = blockIdx.y;
    if (h >= n_heads) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v_base = v_half * 32;

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][32];
    __shared__ float s_beta[3];
    __shared__ float s_decay_mult;

    float* S_h = ssm_state + (int64_t)h * 64 * 128;
    float s_reg[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = v_base + warp + i * 8;
        float4 fv = reinterpret_cast<const float4*>(S_h + (int64_t)r * 128)[lane];
        s_reg[i][0] = fv.x;
        s_reg[i][1] = fv.y;
        s_reg[i][2] = fv.z;
        s_reg[i][3] = fv.w;
    }

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float inv_sqrt_dk = rsqrtf(128.0f);
    const int c0 = lane * 4;

    for (int t = 0; t < T; ++t) {
        if (warp == 0) {
            const __nv_bfloat16* qp = q + ((int64_t)t * n_heads + h) * 128 + c0;
            float q0 = __bfloat162float(qp[0]);
            float q1 = __bfloat162float(qp[1]);
            float q2 = __bfloat162float(qp[2]);
            float q3 = __bfloat162float(qp[3]);
            float sq = warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float inv = 1.0f / (sqrtf(sq) + 1e-6f);
            s_q[c0 + 0] = q0 * inv;
            s_q[c0 + 1] = q1 * inv;
            s_q[c0 + 2] = q2 * inv;
            s_q[c0 + 3] = q3 * inv;
        } else if (warp <= 3) {
            int j = warp - 1;
            const __nv_bfloat16* kp = k + (((int64_t)t * n_heads + h) * 3 + j) * 128 + c0;
            float k0 = __bfloat162float(kp[0]);
            float k1 = __bfloat162float(kp[1]);
            float k2 = __bfloat162float(kp[2]);
            float k3 = __bfloat162float(kp[3]);
            float sq = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float inv = 1.0f / (sqrtf(sq) + 1e-6f);
            s_k[j][c0 + 0] = k0 * inv;
            s_k[j][c0 + 1] = k1 * inv;
            s_k[j][c0 + 2] = k2 * inv;
            s_k[j][c0 + 3] = k3 * inv;
        } else if (warp == 4) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                s_v[j][lane] = __bfloat162float(v[(((int64_t)t * n_heads + h) * 3 + j) * 64 + v_base + lane]);
            }
            if (lane == 0) {
                float dec = __bfloat162float(decay_in[(int64_t)t * n_heads + h]);
                float g = -a_exp * d_softplus(dec + dt_b);
                if (has_lower_bound && g < lower_bound) g = lower_bound;
                s_decay_mult = expf(g);
            } else if (lane <= 3) {
                int j = lane - 1;
                s_beta[j] = d_sigmoid(__bfloat162float(beta_in[((int64_t)t * n_heads + h) * 3 + j]));
            }
        }
        __syncthreads();

        float dm = s_decay_mult;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_reg[i][0] *= dm;
            s_reg[i][1] *= dm;
            s_reg[i][2] *= dm;
            s_reg[i][3] *= dm;
        }

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            float k0 = s_k[j][c0 + 0];
            float k1 = s_k[j][c0 + 1];
            float k2 = s_k[j][c0 + 2];
            float k3 = s_k[j][c0 + 3];
            float b = s_beta[j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int rl = warp + i * 8;
                float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                float pred = warp_sum(dot);
                float err = b * (s_v[j][rl] - pred);
                s_reg[i][0] += err * k0;
                s_reg[i][1] += err * k1;
                s_reg[i][2] += err * k2;
                s_reg[i][3] += err * k3;
            }
        }

        float q0 = s_q[c0 + 0];
        float q1 = s_q[c0 + 1];
        float q2 = s_q[c0 + 2];
        float q3 = s_q[c0 + 3];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = v_base + warp + i * 8;
            float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
            float yv = warp_sum(dot) * inv_sqrt_dk;
            if (lane == 0) {
                out[((int64_t)t * n_heads + h) * 64 + r] = __float2bfloat16(yv);
            }
        }
        if (t + 1 < T) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = v_base + warp + i * 8;
        float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
        reinterpret_cast<float4*>(S_h + (int64_t)r * 128)[lane] = fv;
    }
}

void launch_nemochonk_gdp_recurrence(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* decay_in,
    const __nv_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    cudaStream_t stream,
    float* ssm_ckpts) {
    if (T >= 8 && d_k == 128 && d_v == 64 && num_householder == 3 && ssm_ckpts == nullptr) {
        nemochonk_gdp_recurrence_prefill_dk128_dv64_nh3_kernel<<<dim3(n_heads, 2), 256, 0, stream>>>(
            q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state, out,
            T, n_heads, has_lower_bound, lower_bound);
        return;
    }
    nemochonk_gdp_recurrence_kernel<<<n_heads, 256, 0, stream>>>(
        q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state, out,
        T, n_heads, d_k, d_v, num_householder, has_lower_bound, lower_bound, ssm_ckpts);
}

void launch_nemochonk_gdp_conv1d_silu_tree(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_conv,
    const __nv_bfloat16* conv_state,
    __nv_bfloat16* x_out,
    const int32_t* d_parent,
    int T,
    int C,
    int kernel_size,
    cudaStream_t stream,
    __nv_bfloat16* conv_ckpts) {
    int blocks = (C + 255) / 256;
    nemochonk_gdp_conv1d_silu_tree_kernel<<<blocks, 256, 0, stream>>>(
        x_in, w_conv, conv_state, x_out, d_parent, T, C, kernel_size, conv_ckpts);
}

void launch_nemochonk_gdp_recurrence_tree(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* decay_in,
    const __nv_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    const float* ssm_state,
    __nv_bfloat16* out,
    const int32_t* d_parent,
    int T,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    cudaStream_t stream,
    float* ssm_ckpts) {
    nemochonk_gdp_recurrence_tree_kernel<<<n_heads, 256, 0, stream>>>(
        q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state, out, d_parent,
        T, n_heads, d_k, d_v, num_householder, has_lower_bound, lower_bound, ssm_ckpts);
}

void launch_nemochonk_gdp_gated_rmsnorm(
    const __nv_bfloat16* y_in,
    const __nv_bfloat16* gate_in,
    const __nv_bfloat16* o_norm_w,
    __nv_bfloat16* out,
    int T,
    int n_heads,
    int d_v,
    float eps,
    cudaStream_t stream) {
    dim3 grid(n_heads, T);
    nemochonk_gdp_gated_rmsnorm_kernel<<<grid, 32, 0, stream>>>(y_in, gate_in, o_norm_w, out, n_heads, d_v, eps);
}

void launch_nemochonk_clamped_relu2_bf16(
    __nv_bfloat16* x,
    int n_elems,
    float clamp_scale,
    cudaStream_t stream) {
    int blocks = (n_elems + 255) / 256;
    nemochonk_clamped_relu2_bf16_kernel<<<blocks, 256, 0, stream>>>(x, n_elems, clamp_scale);
}

void launch_nemochonk_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int T,
    int dim,
    float eps,
    cudaStream_t stream) {
    nemochonk_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(x, w, y, dim, eps);
}

void launch_nemochonk_f32_to_bf16(
    const float* x,
    __nv_bfloat16* y,
    int n_elems,
    cudaStream_t stream) {
    int blocks = (n_elems + 255) / 256;
    nemochonk_f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(x, y, n_elems);
}

void launch_nemochonk_mxfp8_dequant_bf16(
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream) {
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
    cudaStream_t stream,
    int32_t* topk_slot_ids,
    int e_start,
    int e_count) {
    int ec = (e_count > 0) ? e_count : num_experts;
    nemochonk_moe_router_topk_kernel<<<T, 256, 0, stream>>>(
        logits, biases, topk_ids, topk_wts, topk_slot_ids,
        num_experts, topk, routed_scale, bias_on_logits, e_start, ec);
}

void launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
    const __nv_bfloat16* h_lat,
    const int32_t* slot_ids,
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    __nv_bfloat16* inter_out,
    int T,
    int topk,
    int I,
    int D_lat,
    float clamp_scale,
    cudaStream_t stream) {
    int threads = 256;
    int rows_per_block = threads >> 3;
    dim3 grid((I + rows_per_block - 1) / rows_per_block, topk, T);
    size_t smem = (size_t)D_lat * sizeof(float);
    nemochonk_mxfp4_expert_w1_clamped_relu2_kernel<<<grid, threads, smem, stream>>>(
        h_lat, slot_ids, w1_packed, w1_scale, inter_out, topk, I, D_lat, clamp_scale);
}

void launch_nemochonk_mxfp4_expert_w2_accum(
    const __nv_bfloat16* inter_in,
    const int32_t* slot_ids,
    const float* topk_wts,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    __nv_bfloat16* y_lat,
    int T,
    int topk,
    int D_lat,
    int I,
    cudaStream_t stream,
    float* y_lat_f32,
    bool accumulate) {
    if (y_lat_f32) {
        if (!accumulate) {
            cudaMemsetAsync(y_lat_f32, 0, (size_t)T * (size_t)D_lat * sizeof(float), stream);
        }
        int warps_per_block = 8;
        dim3 grid((D_lat + warps_per_block - 1) / warps_per_block, topk, T);
        nemochonk_mxfp4_expert_w2_splitk_kernel<<<grid, warps_per_block * 32, 0, stream>>>(
            inter_in, slot_ids, topk_wts, w2_packed, w2_scale, y_lat_f32, topk, D_lat, I);
        launch_nemochonk_f32_to_bf16(y_lat_f32, y_lat, T * D_lat, stream);
        return;
    }
    int warps_per_block = 8;
    dim3 grid((D_lat + warps_per_block - 1) / warps_per_block, T);
    nemochonk_mxfp4_expert_w2_accum_kernel<<<grid, warps_per_block * 32, 0, stream>>>(
        inter_in, slot_ids, topk_wts, w2_packed, w2_scale, y_lat, topk, D_lat, I);
}

void launch_nemochonk_moe_group_slots_gpu(
    const int32_t* slot_ids,
    int32_t* d_num_active,
    int32_t* grp_slots,
    int32_t* grp_offsets,
    int32_t* grp_toks,
    int32_t* grp_ks,
    int T,
    int topk,
    int e_count,
    cudaStream_t stream) {
    if (T <= 0 || topk <= 0 || e_count <= 0) return;
    nemochonk_moe_group_slots_kernel<<<1, 256, 0, stream>>>(
        slot_ids, d_num_active, grp_slots, grp_offsets, grp_toks, grp_ks,
        T * topk, topk, e_count);
}

void launch_nemochonk_mxfp4_expert_grouped(
    const __nv_bfloat16* h_lat,
    const int32_t* grp_slots,
    const int32_t* grp_offsets,
    const int32_t* grp_toks,
    const int32_t* grp_ks,
    const float* topk_wts,
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    __nv_bfloat16* inter_buf,
    float* y_lat_f32,
    __nv_bfloat16* y_lat,
    int T,
    int topk,
    int num_active_slots,
    int I,
    int D_lat,
    float clamp_scale,
    bool accumulate,
    cudaStream_t stream,
    const int32_t* d_num_active) {
    if (!accumulate) {
        cudaMemsetAsync(y_lat_f32, 0, (size_t)T * (size_t)D_lat * sizeof(float), stream);
    }
    if (num_active_slots > 0) {
        int rows_per_block = 32;
        dim3 g1((I + rows_per_block - 1) / rows_per_block, num_active_slots);
        size_t row_bytes = (size_t)D_lat * sizeof(__nv_bfloat16);
        int tile_m = (row_bytes > 0u) ? (int)(48u * 1024u / row_bytes) : 8;
        if (tile_m > 8) tile_m = 8;
        if (tile_m < 1) tile_m = 1;
        size_t smem = (size_t)tile_m * row_bytes;
        size_t smem_f32 = (size_t)D_lat * sizeof(float);
        if (smem < smem_f32) smem = smem_f32;
        nemochonk_mxfp4_grouped_w1_kernel<<<g1, 256, smem, stream>>>(
            h_lat, d_num_active, grp_slots, grp_offsets, grp_toks, grp_ks,
            w1_packed, w1_scale, inter_buf, topk, I, D_lat, clamp_scale, tile_m);
        int warps_per_block = 8;
        dim3 g2((D_lat + warps_per_block - 1) / warps_per_block, num_active_slots);
        nemochonk_mxfp4_grouped_w2_kernel<<<g2, warps_per_block * 32, 0, stream>>>(
            inter_buf, d_num_active, grp_slots, grp_offsets, grp_toks, grp_ks, topk_wts,
            w2_packed, w2_scale, y_lat_f32, topk, D_lat, I);
    }
    launch_nemochonk_f32_to_bf16(y_lat_f32, y_lat, T * D_lat, stream);
}

void launch_nemochonk_argmax_f32(
    const float* logits,
    int32_t* out_id,
    int vocab_size,
    cudaStream_t stream) {
    nemochonk_argmax_f32_kernel<<<1, 1024, 0, stream>>>(logits, out_id, vocab_size);
}

void launch_nemochonk_argmax_f32_local(
    const float* logits,
    float* out_pair,
    int vocab_local,
    int vocab_start,
    cudaStream_t stream) {
    nemochonk_argmax_f32_local_kernel<<<1, 1024, 0, stream>>>(logits, out_pair, vocab_local, vocab_start);
}

void launch_nemochonk_argmax_pair_reduce(
    const float* all_pairs,
    int32_t* out_id,
    int tp_size,
    cudaStream_t stream) {
    nemochonk_argmax_pair_reduce_kernel<<<1, 32, 0, stream>>>(all_pairs, out_id, tp_size);
}

void launch_nemochonk_argmax_f32_batch(
    const float* logits,
    int32_t* out_ids,
    int T,
    int vocab_size,
    cudaStream_t stream) {
    nemochonk_argmax_f32_batch_kernel<<<T, 1024, 0, stream>>>(logits, out_ids, vocab_size);
}

void launch_nemochonk_argmax_f32_local_batch(
    const float* logits,
    float* out_pairs,
    int T,
    int vocab_local,
    int vocab_start,
    cudaStream_t stream) {
    nemochonk_argmax_f32_local_batch_kernel<<<T, 1024, 0, stream>>>(logits, out_pairs, vocab_local, vocab_start);
}

void launch_nemochonk_argmax_pair_reduce_batch(
    const float* all_pairs,
    int32_t* out_ids,
    int T,
    int tp_size,
    cudaStream_t stream) {
    nemochonk_argmax_pair_reduce_kernel<<<T, 32, 0, stream>>>(all_pairs, out_ids, tp_size);
}

void launch_nemochonk_embed_rows(
    const int32_t* tok_ids,
    const __nv_bfloat16* tok_emb,
    __nv_bfloat16* out,
    int T,
    int dim,
    cudaStream_t stream) {
    nemochonk_embed_rows_kernel<<<T, 256, 0, stream>>>(tok_ids, tok_emb, out, dim);
}

void launch_nemochonk_concat_2d_bf16(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int T,
    int dim,
    cudaStream_t stream) {
    nemochonk_concat_2d_bf16_kernel<<<T, 256, 0, stream>>>(a, b, out, dim);
}

void launch_nemochonk_residual_add_bf16(
    __nv_bfloat16* res,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    int n_elems,
    cudaStream_t stream) {
    int blocks = (n_elems + 255) / 256;
    nemochonk_residual_add_bf16_kernel<<<blocks, 256, 0, stream>>>(res, a, b, n_elems);
}

namespace {

__device__ __forceinline__ void nc_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t nc_ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint64_t nc_rdma_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t nc_rdma_wait_seq_or_abort(
    const uint32_t* __restrict__ ctrl_done,
    uint32_t target_seq,
    const uint32_t* __restrict__ ctrl_abort) {
    constexpr uint64_t kTimeoutNs = 30ULL * 1000000000ULL;
    const uint64_t t0 = nc_rdma_globaltimer_ns();
    while ((int32_t)(nc_ld_acquire_sys_u32(ctrl_done) - target_seq) < 0) {
        uint32_t ab = nc_ld_acquire_sys_u32(ctrl_abort);
        if (ab != 0u) return ab;
        if (nc_rdma_globaltimer_ns() - t0 >= kTimeoutNs) {
            nc_st_release_sys_u32(const_cast<uint32_t*>(ctrl_abort), 2u);
            __threadfence_system();
            return 2u;
        }
        __nanosleep(64);
    }
    return 0u;
}

__global__ void nemochonk_rdma_send_bf16_signal_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ send_arena,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    uint32_t* __restrict__ d_seq_counter,
    uint32_t* __restrict__ ctrl_elems,
    uint32_t* __restrict__ ctrl_doorbell) {
    uint32_t next_seq = *d_seq_counter + 1u;
    uint32_t slot = next_seq & slot_mask;
    uint16_t* dst = send_arena + (size_t)slot * slot_elems;
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t n4 = elems >> 2;
    const uint2* s2 = reinterpret_cast<const uint2*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (uint32_t i = gid; i < n4; i += stride) {
        d2[i] = s2[i];
    }
    for (uint32_t i = (n4 << 2) + gid; i < elems; i += stride) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        if (gridDim.x == 1u || (atomicAdd(d_seq_counter + 1u, 1u) + 1u) == gridDim.x) {
            if (gridDim.x > 1u) d_seq_counter[1] = 0u;
            *d_seq_counter = next_seq;
            *ctrl_elems = elems;
            __threadfence_system();
            nc_st_release_sys_u32(ctrl_doorbell, next_seq);
        }
    }
}

__global__ void nemochonk_rdma_wait_add_bf16_kernel(
    const uint16_t* __restrict__ send_arena,
    const uint16_t* __restrict__ recv_arena,
    uint16_t* __restrict__ dst,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    const uint32_t* __restrict__ d_seq_counter,
    const uint32_t* __restrict__ ctrl_done,
    const uint32_t* __restrict__ ctrl_abort) {
    uint32_t cur_seq = *d_seq_counter;
    uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_aborted;
    if (tid == 0u) {
        s_aborted = nc_rdma_wait_seq_or_abort(ctrl_done, cur_seq, ctrl_abort);
    }
    __syncthreads();
    if (s_aborted != 0u) return;
    uint32_t slot = cur_seq & slot_mask;
    const uint16_t* local_bf16 = send_arena + (size_t)slot * slot_elems;
    const uint16_t* peer_bf16 = recv_arena + (size_t)slot * slot_elems;
    uint32_t n4 = elems >> 2;
    const uint2* a2 = reinterpret_cast<const uint2*>(local_bf16);
    const uint2* b2 = reinterpret_cast<const uint2*>(peer_bf16);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (uint32_t i = tid; i < n4; i += blockDim.x) {
        uint2 av = a2[i];
        uint2 bv;
        asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(bv.x), "=r"(bv.y) : "l"(b2 + i));
        __nv_bfloat162 ah0, bh0, ah1, bh1;
        memcpy(&ah0, &av.x, 4); memcpy(&bh0, &bv.x, 4);
        memcpy(&ah1, &av.y, 4); memcpy(&bh1, &bv.y, 4);
        float2 af0 = __bfloat1622float2(ah0), bf0 = __bfloat1622float2(bh0);
        float2 af1 = __bfloat1622float2(ah1), bf1 = __bfloat1622float2(bh1);
        __nv_bfloat162 r0 = __floats2bfloat162_rn(af0.x + bf0.x, af0.y + bf0.y);
        __nv_bfloat162 r1 = __floats2bfloat162_rn(af1.x + bf1.x, af1.y + bf1.y);
        uint2 out;
        memcpy(&out.x, &r0, 4); memcpy(&out.y, &r1, 4);
        d2[i] = out;
    }
    for (uint32_t i = (n4 << 2) + tid; i < elems; i += blockDim.x) {
        uint16_t pv;
        asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(pv) : "l"(peer_bf16 + i));
        __nv_bfloat16 la, pb;
        memcpy(&la, &local_bf16[i], 2); memcpy(&pb, &pv, 2);
        __nv_bfloat16 r = __float2bfloat16(__bfloat162float(la) + __bfloat162float(pb));
        memcpy(&dst[i], &r, 2);
    }
}

}

void launch_nemochonk_rdma_send_bf16_signal(
    const uint16_t* src,
    uint16_t* send_arena,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    uint32_t* d_seq_counter,
    uint32_t* ctrl_elems,
    uint32_t* ctrl_doorbell,
    cudaStream_t stream) {
    if (elems == 0u) return;
    uint32_t n4 = (elems + 3u) >> 2;
    uint32_t pblk = (n4 + 255u) / 256u;
    if (pblk < 1u) pblk = 1u;
    if (pblk > 16u) pblk = 16u;
    nemochonk_rdma_send_bf16_signal_kernel<<<pblk, 256, 0, stream>>>(
        src, send_arena, elems, slot_elems, slot_mask, d_seq_counter, ctrl_elems, ctrl_doorbell);
}

void launch_nemochonk_rdma_wait_add_bf16(
    const uint16_t* send_arena,
    const uint16_t* recv_arena,
    uint16_t* dst,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    const uint32_t* d_seq_counter,
    const uint32_t* ctrl_done,
    const uint32_t* ctrl_abort,
    cudaStream_t stream) {
    if (elems == 0u) return;
    nemochonk_rdma_wait_add_bf16_kernel<<<1, 256, 0, stream>>>(
        send_arena, recv_arena, dst, elems, slot_elems, slot_mask, d_seq_counter, ctrl_done, ctrl_abort);
}

namespace {

__device__ __forceinline__ void reap_atomic_add_f64(double* addr, double val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
}

__global__ void nemochonk_mxfp4_expert_w2_per_slot_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ slot_ids,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ per_slot_out,
    int topk,
    int D_lat,
    int I) {
    int k_idx = blockIdx.y;
    int t = blockIdx.z;
    int64_t sl = (int64_t)t * topk + k_idx;
    int32_t sid = slot_ids[sl];
    if (sid < 0) return;

    int warps_per_block = blockDim.x >> 5;
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= D_lat) return;

    int half_i = I >> 1;
    int n_blocks = I >> 5;
    const __nv_bfloat16* x = inter_in + sl * I;
    const uint8_t* w_row = w2_packed + ((int64_t)sid * D_lat + row) * half_i;
    const uint8_t* s_row = w2_scale + ((int64_t)sid * D_lat + row) * n_blocks;

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        float sc = d_e8m0_to_f32(s_row[blk]);
        const uint4 wv = reinterpret_cast<const uint4*>(w_row)[blk];
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        const uint4* xv4 = reinterpret_cast<const uint4*>(x + (blk << 5));
        float blk_acc = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 xg = xv4[g];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xg);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t byte = wb[g * 4 + j];
                float2 xf = __bfloat1622float2(x2[j]);
                blk_acc = fmaf(xf.x, d_mxfp4_e2m1(byte & 0x0Fu), blk_acc);
                blk_acc = fmaf(xf.y, d_mxfp4_e2m1(byte >> 4), blk_acc);
            }
        }
        acc = fmaf(blk_acc, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        per_slot_out[sl * D_lat + row] = acc;
    }
}

__global__ void nemochonk_reap_accum_kernel(
    const float* __restrict__ expert_out,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ moe_wts,
    unsigned long long* __restrict__ reap_hits,
    double* __restrict__ reap_mass_sum,
    double* __restrict__ reap_saliency_sum,
    int moe_layer_idx,
    int num_experts,
    int D_lat,
    int e_start,
    int e_count) {
    int64_t sl = (int64_t)blockIdx.x;
    int32_t e = moe_ids[sl];
    if (e < e_start || e >= e_start + e_count || e < 0 || e >= num_experts) return;

    const float* row = expert_out + sl * D_lat;
    double sq = 0.0;
    for (int d = (int)threadIdx.x; d < D_lat; d += (int)blockDim.x) {
        double v = static_cast<double>(row[d]);
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    __shared__ double smem[8];
    int lane = (int)(threadIdx.x & 31u);
    int warp = (int)(threadIdx.x >> 5);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        double total = (lane < 8) ? smem[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xFFFFFFFFu, total, off);
        }
        if (lane == 0) {
            double norm2 = sqrt(total);
            double w = static_cast<double>(moe_wts[sl]);
            size_t idx = (size_t)moe_layer_idx * (size_t)num_experts + (size_t)e;
            atomicAdd(&reap_hits[idx], 1ULL);
            reap_atomic_add_f64(&reap_mass_sum[idx], w);
            reap_atomic_add_f64(&reap_saliency_sum[idx], w * norm2);
        }
    }
}

__global__ void nemochonk_reap_reduce_ylat_kernel(
    const float* __restrict__ expert_out,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ moe_wts,
    __nv_bfloat16* __restrict__ y_lat,
    int T,
    int topk,
    int D_lat,
    int e_start,
    int e_count) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D_lat;
    if (idx >= total) return;
    int t = (int)(idx / D_lat);
    int d = (int)(idx - (int64_t)t * D_lat);
    float acc = 0.0f;
    int64_t base = (int64_t)t * topk;
    for (int k = 0; k < topk; ++k) {
        int32_t e = moe_ids[base + k];
        if (e >= e_start && e < e_start + e_count) {
            acc += moe_wts[base + k] * expert_out[(base + k) * D_lat + d];
        }
    }
    y_lat[idx] = __float2bfloat16(acc);
}

}

void launch_nemochonk_mxfp4_expert_w2_per_slot(
    const __nv_bfloat16* inter_in,
    const int32_t* slot_ids,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    float* per_slot_out,
    int T,
    int topk,
    int D_lat,
    int I,
    cudaStream_t stream) {
    if (T <= 0 || topk <= 0 || D_lat <= 0 || I <= 0) return;
    int warps_per_block = 8;
    dim3 grid((D_lat + warps_per_block - 1) / warps_per_block, topk, T);
    nemochonk_mxfp4_expert_w2_per_slot_kernel<<<grid, warps_per_block * 32, 0, stream>>>(
        inter_in, slot_ids, w2_packed, w2_scale, per_slot_out, topk, D_lat, I);
}

void launch_nemochonk_reap_accum_and_reduce(
    const float* expert_out,
    const int32_t* moe_ids,
    const float* moe_wts,
    __nv_bfloat16* y_lat,
    unsigned long long* reap_hits,
    double* reap_mass_sum,
    double* reap_saliency_sum,
    int moe_layer_idx,
    int num_experts,
    int T,
    int topk,
    int D_lat,
    int e_start,
    int e_count,
    cudaStream_t stream) {
    if (T <= 0 || topk <= 0 || D_lat <= 0) return;
    int slots = T * topk;
    nemochonk_reap_accum_kernel<<<slots, 256, 0, stream>>>(
        expert_out, moe_ids, moe_wts,
        reap_hits, reap_mass_sum, reap_saliency_sum,
        moe_layer_idx, num_experts, D_lat, e_start, e_count);
    int64_t total = (int64_t)T * D_lat;
    int blocks = (int)((total + 255) / 256);
    nemochonk_reap_reduce_ylat_kernel<<<blocks, 256, 0, stream>>>(
        expert_out, moe_ids, moe_wts, y_lat, T, topk, D_lat, e_start, e_count);
}

__global__ void nemochonk_mtp_greedy_accept_and_setup_kernel(
    const int32_t* __restrict__ d_tok_ids,
    const int32_t* __restrict__ d_verify_argmax,
    const int32_t* __restrict__ d_verify_pos,
    const __nv_bfloat16* __restrict__ d_verify_h,
    int32_t* __restrict__ d_acc,
    int32_t* __restrict__ d_emitted,
    int32_t* __restrict__ d_next_anchor,
    int32_t* __restrict__ d_next_mtp_pos,
    __nv_bfloat16* __restrict__ d_last_hidden,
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
    const __nv_bfloat16* src = d_verify_h + (int64_t)acc * (int64_t)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        d_last_hidden[d] = src[d];
    }
}

void launch_nemochonk_mtp_greedy_accept_and_setup(
    const int32_t* d_tok_ids,
    const int32_t* d_verify_argmax,
    const int32_t* d_verify_pos,
    const __nv_bfloat16* d_verify_h,
    int32_t* d_acc,
    int32_t* d_emitted,
    int32_t* d_next_anchor,
    int32_t* d_next_mtp_pos,
    __nv_bfloat16* d_last_hidden,
    int T,
    int next_B,
    int D,
    cudaStream_t stream) {
    if (T <= 0 || D <= 0) return;
    nemochonk_mtp_greedy_accept_and_setup_kernel<<<1, 256, 0, stream>>>(
        d_tok_ids, d_verify_argmax, d_verify_pos, d_verify_h,
        d_acc, d_emitted, d_next_anchor, d_next_mtp_pos, d_last_hidden,
        T, next_B, D);
}

__global__ void nemochonk_gdp_rollback_from_device_kernel(
    const int32_t* __restrict__ d_acc,
    int T,
    __nv_bfloat16* const* __restrict__ d_gdp_q,
    const __nv_bfloat16* const* __restrict__ d_ckpt_q,
    int q_elems,
    __nv_bfloat16* const* __restrict__ d_gdp_k,
    const __nv_bfloat16* const* __restrict__ d_ckpt_k,
    int k_elems,
    __nv_bfloat16* const* __restrict__ d_gdp_v,
    const __nv_bfloat16* const* __restrict__ d_ckpt_v,
    int v_elems,
    float* const* __restrict__ d_gdp_ssm,
    const float* const* __restrict__ d_ckpt_ssm,
    int ssm_elems) {
    const int acc = d_acc[0];
    if (acc < 0 || acc >= T - 1) return;
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    __nv_bfloat16* dq = d_gdp_q[g];
    const __nv_bfloat16* sq = d_ckpt_q[g] + (int64_t)acc * (int64_t)q_elems;
    for (int i = tid; i < q_elems; i += bdim) dq[i] = sq[i];

    __nv_bfloat16* dk = d_gdp_k[g];
    const __nv_bfloat16* sk = d_ckpt_k[g] + (int64_t)acc * (int64_t)k_elems;
    for (int i = tid; i < k_elems; i += bdim) dk[i] = sk[i];

    __nv_bfloat16* dv = d_gdp_v[g];
    const __nv_bfloat16* sv = d_ckpt_v[g] + (int64_t)acc * (int64_t)v_elems;
    for (int i = tid; i < v_elems; i += bdim) dv[i] = sv[i];

    float* ds = d_gdp_ssm[g];
    const float* ss = d_ckpt_ssm[g] + (int64_t)acc * (int64_t)ssm_elems;
    for (int i = tid; i < ssm_elems; i += bdim) ds[i] = ss[i];
}

void launch_nemochonk_gdp_rollback_from_device(
    const int32_t* d_acc,
    int T,
    int num_gdp_blocks,
    __nv_bfloat16* const* d_gdp_q,
    const __nv_bfloat16* const* d_ckpt_q,
    int q_elems,
    __nv_bfloat16* const* d_gdp_k,
    const __nv_bfloat16* const* d_ckpt_k,
    int k_elems,
    __nv_bfloat16* const* d_gdp_v,
    const __nv_bfloat16* const* d_ckpt_v,
    int v_elems,
    float* const* d_gdp_ssm,
    const float* const* d_ckpt_ssm,
    int ssm_elems,
    cudaStream_t stream) {
    if (num_gdp_blocks <= 0 || T <= 1) return;
    nemochonk_gdp_rollback_from_device_kernel<<<num_gdp_blocks, 256, 0, stream>>>(
        d_acc, T,
        d_gdp_q, d_ckpt_q, q_elems,
        d_gdp_k, d_ckpt_k, k_elems,
        d_gdp_v, d_ckpt_v, v_elems,
        d_gdp_ssm, d_ckpt_ssm, ssm_elems);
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
    const __nv_bfloat16* __restrict__ d_h0,
    int32_t* __restrict__ d_step1_toks,
    __nv_bfloat16* __restrict__ d_step1_h,
    DFlash2TreeResult* __restrict__ d_tree,
    const DFlash2SelectParams* __restrict__ d_sel,
    int tree_size,
    int top_k_in,
    int D) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const __nv_bfloat16 v = d_h0[i];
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
    const __nv_bfloat16* d_h0,
    int32_t* d_step1_toks,
    __nv_bfloat16* d_step1_h,
    DFlash2TreeResult* d_tree,
    const DFlash2SelectParams* d_sel,
    int tree_size,
    int top_k_in,
    int D,
    cudaStream_t stream) {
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
    cudaStream_t stream) {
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
    cudaStream_t stream) {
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
    cudaStream_t stream) {
    nemochonk_mtp_sample_step_kernel<<<1, 1, 0, stream>>>(
        d_top_vals, d_top_ids, d_out_tok, d_out_q, d_sel, step_idx, top_k_in);
}

__global__ void nemochonk_q4_linear_f32_kernel(
    const __nv_bfloat16* __restrict__ X,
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
    const uint4* x_row = reinterpret_cast<const uint4*>(X + (int64_t)m * K);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        __half sh;
        memcpy(&sh, &s_row[blk], sizeof(sh));
        const float sc = __half2float(sh);
        const uint4 wv = w_row[blk];
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float blk_acc = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t w = words[g];
            const uint4 xv = x_row[blk * 4 + g];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (w >> (j * 8)) & 0xFFu;
                const float2 xf = __bfloat1622float2(x2[j]);
                blk_acc = fmaf(xf.x, static_cast<float>(static_cast<int>(byte & 0xFu) - 8), blk_acc);
                blk_acc = fmaf(xf.y, static_cast<float>(static_cast<int>((byte >> 4) & 0xFu) - 8), blk_acc);
            }
        }
        acc = fmaf(blk_acc, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        Y_f32[(int64_t)m * N + n] = acc;
    }
}

__global__ void nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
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

    const __nv_bfloat16* srow = src + static_cast<size_t>(t) * D;
    __nv_bfloat16* drow = dst + (static_cast<size_t>(t) * 3u + static_cast<size_t>(tap_slot)) * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += bdim) {
        const float v = __bfloat162float(srow[d]);
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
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
        drow[d] = __float2bfloat16_rn(__bfloat162float(srow[d]) * inv);
    }
}

__global__ void nemochonk_eagle3_build_hcat_bf16_kernel(
    const __nv_bfloat16* __restrict__ taps,
    const __nv_bfloat16* __restrict__ h_final,
    __nv_bfloat16* __restrict__ h_cat,
    int T,
    int D,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* t0 = taps + (static_cast<size_t>(t) * 3u + 0u) * D;
    const __nv_bfloat16* t1 = taps + (static_cast<size_t>(t) * 3u + 1u) * D;
    const __nv_bfloat16* t2 = h_final + static_cast<size_t>(t) * D;
    __nv_bfloat16* dst = h_cat + static_cast<size_t>(t) * (3u * static_cast<size_t>(D));

    float sq2 = 0.0f;
    for (int d = tid; d < D; d += bdim) {
        dst[d] = t0[d];
        dst[D + d] = t1[d];
        const float v2 = __bfloat162float(t2[d]);
        sq2 = fmaf(v2, v2, sq2);
    }
    sq2 = warp_sum(sq2);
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
        dst[2 * D + d] = __float2bfloat16_rn(__bfloat162float(t2[d]) * inv2);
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
    const __nv_bfloat16* x,
    const uint8_t* w_q4,
    const uint16_t* w_sc_f16,
    float* y_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    dim3 grid((N + 3) / 4, M);
    nemochonk_q4_linear_f32_kernel<<<grid, 128, 0, stream>>>(x, w_q4, w_sc_f16, y_f32, M, N, K);
}

void launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    int T,
    int D,
    int tap_slot,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || D <= 0) return;
    nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(src, dst, T, D, tap_slot, eps);
}

void launch_nemochonk_eagle3_build_hcat_bf16(
    const __nv_bfloat16* taps,
    const __nv_bfloat16* h_final,
    __nv_bfloat16* h_cat,
    int T,
    int D,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || D <= 0) return;
    nemochonk_eagle3_build_hcat_bf16_kernel<<<T, 256, 0, stream>>>(taps, h_final, h_cat, T, D, eps);
}

void launch_nemochonk_map_ids_i32(
    int32_t* ids,
    const int32_t* row_to_vocab,
    int count,
    cudaStream_t stream) {
    if (count <= 0) return;
    nemochonk_map_ids_i32_kernel<<<(count + 255) / 256, 256, 0, stream>>>(ids, row_to_vocab, count);
}

namespace {

__global__ void nemochonk_gdp_conv1d_silu_ragged_batch_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_conv,
    __nv_bfloat16* const* __restrict__ conv_state_ptrs,
    __nv_bfloat16* const* __restrict__ conv_ckpt_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_offsets,
    const int32_t* __restrict__ d_lens,
    __nv_bfloat16* __restrict__ x_out,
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
    const __nv_bfloat16* wc = w_conv + (int64_t)c * kernel_size;
    __nv_bfloat16* st = conv_state_ptrs[sid] + (int64_t)c * state_len;
    __nv_bfloat16* ckpt_base = conv_ckpt_ptrs ? conv_ckpt_ptrs[sid] : nullptr;

    const float w0 = __bfloat162float(wc[0]);
    const float w1 = __bfloat162float(wc[1]);
    const float w2 = __bfloat162float(wc[2]);
    const float w3 = __bfloat162float(wc[3]);

    __nv_bfloat16 s0 = st[0];
    __nv_bfloat16 s1 = st[1];
    __nv_bfloat16 s2 = st[2];

    for (int t = 0; t < L; ++t) {
        const int row = off + t;
        const __nv_bfloat16 xt = x_in[(int64_t)row * C + c];
        const float acc = __bfloat162float(s0) * w0 +
                          __bfloat162float(s1) * w1 +
                          __bfloat162float(s2) * w2 +
                          __bfloat162float(xt) * w3;
        x_out[(int64_t)row * C + c] = __float2bfloat16(d_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (ckpt_base && L > 1) {
            __nv_bfloat16* ck = ckpt_base + ((int64_t)t * C + c) * state_len;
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
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_in,
    const __nv_bfloat16* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* const* __restrict__ ssm_state_ptrs,
    float* const* __restrict__ ssm_ckpt_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_offsets,
    const int32_t* __restrict__ d_lens,
    __nv_bfloat16* __restrict__ out,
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

    const int warp = threadIdx.x >> 5;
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
        int r = warp + i * 8;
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

    for (int t = 0; t < L; ++t) {
        const int row = off + t;
        if (threadIdx.x == 0) {
            float dec = __bfloat162float(decay_in[(int64_t)row * n_heads + h]);
            float g = -a_exp * d_softplus(dec + dt_b);
            if (has_lower_bound && g < lower_bound) g = lower_bound;
            s_decay_mult = expf(g);
            for (int j = 0; j < num_householder; ++j) {
                float bv = __bfloat162float(beta_in[((int64_t)row * n_heads + h) * num_householder + j]);
                s_beta[j] = d_sigmoid(bv);
            }
        }
        if (threadIdx.x < d_k) {
            s_q[threadIdx.x] = __bfloat162float(q[((int64_t)row * n_heads + h) * d_k + threadIdx.x]);
        }
        __syncthreads();

        float q_sq = (threadIdx.x < d_k) ? (s_q[threadIdx.x] * s_q[threadIdx.x]) : 0.0f;
        float q_norm = sqrtf(block_sum(q_sq, s_red)) + 1e-6f;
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
            float k_norm = sqrtf(block_sum(k_sq, s_red)) + 1e-6f;
            if (threadIdx.x < d_k) s_k[j][threadIdx.x] /= k_norm;
        }
        __syncthreads();

        float dm = s_decay_mult;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_reg[i][0] *= dm;
            s_reg[i][1] *= dm;
            s_reg[i][2] *= dm;
            s_reg[i][3] *= dm;
        }

        int c0 = lane * 4;
        for (int j = 0; j < num_householder; ++j) {
            float k0 = s_k[j][c0 + 0];
            float k1 = s_k[j][c0 + 1];
            float k2 = s_k[j][c0 + 2];
            float k3 = s_k[j][c0 + 3];
            float bj = s_beta[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = warp + i * 8;
                if (r < d_v) {
                    float dot = s_reg[i][0] * k0 + s_reg[i][1] * k1 + s_reg[i][2] * k2 + s_reg[i][3] * k3;
                    dot = warp_sum(dot);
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
            int r = warp + i * 8;
            if (r < d_v) {
                float dot = s_reg[i][0] * q0 + s_reg[i][1] * q1 + s_reg[i][2] * q2 + s_reg[i][3] * q3;
                dot = warp_sum(dot);
                if (lane == 0) {
                    out[((int64_t)row * n_heads + h) * d_v + r] = __float2bfloat16(dot * inv_sqrt_dk);
                }
            }
        }
        if (ckpt_base && L > 1) {
            float* C_h = ckpt_base + ((int64_t)t * n_heads + h) * d_v * d_k;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = warp + i * 8;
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
        int r = warp + i * 8;
        if (r < d_v) {
            float4 fv = make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
            reinterpret_cast<float4*>(S_h + (int64_t)r * d_k)[lane] = fv;
        }
    }
}

__global__ void nemochonk_mtp_tap_ring_push_batch_kernel(
    const __nv_bfloat16* __restrict__ d_e3_taps,
    const __nv_bfloat16* __restrict__ d_h_final,
    __nv_bfloat16* const* __restrict__ d_ring_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_write_indices,
    int D,
    bool has_3tap) {
    const int b = blockIdx.x;
    const int widx = d_write_indices[b];
    if (widx < 0) return;
    const int sid = d_slots[b];
    __nv_bfloat16* ring = d_ring_ptrs[sid];
    if (!ring) return;
    if (has_3tap) {
        const __nv_bfloat16* src_t = d_e3_taps + static_cast<size_t>(b) * 3u * static_cast<size_t>(D);
        const __nv_bfloat16* src_h = d_h_final + static_cast<size_t>(b) * static_cast<size_t>(D);
        __nv_bfloat16* dst = ring + static_cast<size_t>(widx) * 3u * static_cast<size_t>(D);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst[d] = src_t[d];
            dst[D + d] = src_t[D + d];
            dst[2 * D + d] = src_h[d];
        }
    } else {
        const __nv_bfloat16* src_h = d_h_final + static_cast<size_t>(b) * static_cast<size_t>(D);
        __nv_bfloat16* dst = ring + static_cast<size_t>(widx) * static_cast<size_t>(D);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst[d] = src_h[d];
        }
    }
}

__global__ void nemochonk_mtp_tap_ring_extract_h_kernel(
    const __nv_bfloat16* __restrict__ d_ring_base,
    __nv_bfloat16* __restrict__ d_out_h,
    int ring_start,
    int D,
    bool has_3tap) {
    const int t = blockIdx.x;
    const size_t stride = has_3tap ? (3u * static_cast<size_t>(D)) : static_cast<size_t>(D);
    const size_t h_off = has_3tap ? (2u * static_cast<size_t>(D)) : 0u;
    const __nv_bfloat16* src = d_ring_base + static_cast<size_t>(ring_start + t) * stride + h_off;
    __nv_bfloat16* dst = d_out_h + static_cast<size_t>(t) * static_cast<size_t>(D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

}

void launch_nemochonk_gdp_conv1d_silu_ragged_batch(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_conv,
    __nv_bfloat16* const* conv_state_ptrs,
    __nv_bfloat16* const* conv_ckpt_ptrs,
    const int32_t* d_slots,
    const int32_t* d_offsets,
    const int32_t* d_lens,
    __nv_bfloat16* x_out,
    int B,
    int C,
    int kernel_size,
    cudaStream_t stream) {
    if (B <= 0 || C <= 0) return;
    dim3 grid((C + 255) / 256, B);
    nemochonk_gdp_conv1d_silu_ragged_batch_kernel<<<grid, 256, 0, stream>>>(
        x_in, w_conv, conv_state_ptrs, conv_ckpt_ptrs, d_slots, d_offsets, d_lens, x_out, C, kernel_size);
}

void launch_nemochonk_gdp_recurrence_ragged_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* decay_in,
    const __nv_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    float* const* ssm_state_ptrs,
    float* const* ssm_ckpt_ptrs,
    const int32_t* d_slots,
    const int32_t* d_offsets,
    const int32_t* d_lens,
    __nv_bfloat16* out,
    int B,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    cudaStream_t stream) {
    if (B <= 0 || n_heads <= 0) return;
    dim3 grid(n_heads, B);
    nemochonk_gdp_recurrence_ragged_batch_kernel<<<grid, 256, 0, stream>>>(
        q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state_ptrs, ssm_ckpt_ptrs,
        d_slots, d_offsets, d_lens, out,
        n_heads, d_k, d_v, num_householder, has_lower_bound, lower_bound);
}

void launch_nemochonk_mtp_tap_ring_push_batch(
    const __nv_bfloat16* d_e3_taps,
    const __nv_bfloat16* d_h_final,
    __nv_bfloat16* const* d_ring_ptrs,
    const int32_t* d_slots,
    const int32_t* d_write_indices,
    int B,
    int D,
    bool has_3tap,
    cudaStream_t stream) {
    if (B <= 0 || D <= 0) return;
    nemochonk_mtp_tap_ring_push_batch_kernel<<<B, 256, 0, stream>>>(
        d_e3_taps, d_h_final, d_ring_ptrs, d_slots, d_write_indices, D, has_3tap);
}

void launch_nemochonk_mtp_tap_ring_extract_h(
    const __nv_bfloat16* d_ring_base,
    __nv_bfloat16* d_out_h,
    int ring_start,
    int N,
    int D,
    bool has_3tap,
    cudaStream_t stream) {
    if (N <= 0 || D <= 0) return;
    nemochonk_mtp_tap_ring_extract_h_kernel<<<N, 256, 0, stream>>>(
        d_ring_base, d_out_h, ring_start, D, has_3tap);
}

}
