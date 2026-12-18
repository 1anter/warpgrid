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

__global__ void nemochonk_mxfp8_linear_fast_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    __nv_bfloat16* __restrict__ y,
    int T,
    int N,
    int K) {
    int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (n >= N) return;

    const uint8_t* w_row = W_fp8 + (int64_t)n * K;
    int n_blocks = K >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < n_blocks; blk += 32) {
        float sc = W_scale_f32
            ? W_scale_f32[(int64_t)n * n_blocks + blk]
            : d_e8m0_to_f32(W_scale_u8[(int64_t)n * n_blocks + blk]);
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row + (blk << 5));
        uint4 wv0 = w4[0];
        uint4 wv1 = w4[1];
        const uint8_t* wb0 = reinterpret_cast<const uint8_t*>(&wv0);
        const uint8_t* wb1 = reinterpret_cast<const uint8_t*>(&wv1);
        float wf[32];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            __nv_fp8_e4m3 q0; q0.__x = wb0[j];
            __nv_fp8_e4m3 q1; q1.__x = wb1[j];
            wf[j] = (float)q0 * sc;
            wf[16 + j] = (float)q1 * sc;
        }
        for (int t = 0; t < T; ++t) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x + (int64_t)t * K + (blk << 5));
            float blk_acc = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint4 xg = x4[g];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xg);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    blk_acc = fmaf(xf.x, wf[g * 8 + j * 2], blk_acc);
                    blk_acc = fmaf(xf.y, wf[g * 8 + j * 2 + 1], blk_acc);
                }
            }
            acc[t] += blk_acc;
        }
    }
    for (int t = 0; t < T; ++t) {
        float sum = warp_sum(acc[t]);
        if (lane == 0) y[(int64_t)t * N + n] = __float2bfloat16(sum);
    }
}

__global__ void nemochonk_mxfp8_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale_f32,
    const uint8_t* __restrict__ W_scale_u8,
    __nv_bfloat16* __restrict__ y,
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
        y[(int64_t)t * N + n] = __float2bfloat16(acc);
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
    if (threadIdx.x != 0) return;
    const float* row = logits + (int64_t)t * num_experts;
    int32_t* out_ids = topk_ids + (int64_t)t * topk;
    float* out_wts = topk_wts + (int64_t)t * topk;
    int32_t* out_slots = topk_slot_ids ? (topk_slot_ids + (int64_t)t * topk) : nullptr;

    float best_keys[32];
    float best_scores[32];
    int32_t best_ids[32];
    for (int k = 0; k < topk; ++k) {
        best_keys[k] = -1e30f;
        best_scores[k] = 0.0f;
        best_ids[k] = -1;
    }
    for (int e = 0; e < num_experts; ++e) {
        float l = row[e];
        float s = d_sigmoid(l);
        float b = biases ? biases[e] : 0.0f;
        float key = bias_on_logits ? (l + b) : (s + b);
        if (key > best_keys[topk - 1]) {
            int pos = topk - 1;
            while (pos > 0 && key > best_keys[pos - 1]) {
                best_keys[pos] = best_keys[pos - 1];
                best_scores[pos] = best_scores[pos - 1];
                best_ids[pos] = best_ids[pos - 1];
                --pos;
            }
            best_keys[pos] = key;
            best_scores[pos] = s;
            best_ids[pos] = e;
        }
    }
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) sum += best_scores[k];
    float inv_sum = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
    for (int k = 0; k < topk; ++k) {
        int32_t eid = best_ids[k];
        out_ids[k] = eid;
        out_wts[k] = best_scores[k] * inv_sum;
        if (out_slots) {
            out_slots[k] = (eid >= e_start && eid < e_start + e_count) ? (eid - e_start) : -1;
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
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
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
    if (T >= 1 && T <= 4 && (K & 31) == 0) {
        int blocks = (N + warps_per_block - 1) / warps_per_block;
        nemochonk_mxfp8_linear_fast_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
            x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K);
        return;
    }
    dim3 grid((N + warps_per_block - 1) / warps_per_block, T);
    nemochonk_mxfp8_linear_kernel<<<grid, warps_per_block * 32, 0, stream>>>(
        x, W_fp8, W_scale_f32, W_scale_u8, y, T, N, K);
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
    nemochonk_gdp_conv1d_silu_kernel<<<blocks, 256, 0, stream>>>(
        x_in, w_conv, conv_state, x_out, T, C, kernel_size, conv_ckpts);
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
    nemochonk_gdp_recurrence_kernel<<<n_heads, 256, 0, stream>>>(
        q, k, v, decay_in, beta_in, A_log, dt_bias, ssm_state, out,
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
    nemochonk_moe_router_topk_kernel<<<T, 32, 0, stream>>>(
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
    float* y_lat_f32) {
    if (y_lat_f32) {
        cudaMemsetAsync(y_lat_f32, 0, (size_t)T * (size_t)D_lat * sizeof(float), stream);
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

void launch_nemochonk_argmax_f32(
    const float* logits,
    int32_t* out_id,
    int vocab_size,
    cudaStream_t stream) {
    nemochonk_argmax_f32_kernel<<<1, 256, 0, stream>>>(logits, out_id, vocab_size);
}

void launch_nemochonk_argmax_f32_local(
    const float* logits,
    float* out_pair,
    int vocab_local,
    int vocab_start,
    cudaStream_t stream) {
    nemochonk_argmax_f32_local_kernel<<<1, 256, 0, stream>>>(logits, out_pair, vocab_local, vocab_start);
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
    nemochonk_argmax_f32_batch_kernel<<<T, 256, 0, stream>>>(logits, out_ids, vocab_size);
}

void launch_nemochonk_argmax_f32_local_batch(
    const float* logits,
    float* out_pairs,
    int T,
    int vocab_local,
    int vocab_start,
    cudaStream_t stream) {
    nemochonk_argmax_f32_local_batch_kernel<<<T, 256, 0, stream>>>(logits, out_pairs, vocab_local, vocab_start);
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

}
