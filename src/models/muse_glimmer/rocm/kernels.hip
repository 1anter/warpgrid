#include "models/muse_glimmer/rocm/kernels.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace ink {

namespace {

__device__ __forceinline__ float mg_bf2f(__hip_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __hip_bfloat16 mg_f2bf(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float mg_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

__device__ __forceinline__ float mg_e4m3(uint8_t code) {
    const uint32_t mag = code & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint32_t sign = (uint32_t)(code & 0x80u) << 24;
    if (mag < 8u) {
        const float v = (float)mag * 0x1p-9f;
        return (code & 0x80u) ? -v : v;
    }
    const uint32_t bits = sign | ((mag << 20) + (120u << 23));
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
    return smem[0];
}

__device__ __forceinline__ float mg_nvfp4_block16_dot(
    const __hip_bfloat16* x_blk,
    const uint8_t* w_blk,
    uint8_t sc_byte) {
    const float sc = mg_e4m3(sc_byte);
    const uint2 w8 = *reinterpret_cast<const uint2*>(w_blk);
    const uint4 xv0 = *reinterpret_cast<const uint4*>(x_blk);
    const uint4 xv1 = *reinterpret_cast<const uint4*>(x_blk + 8);
    const __hip_bfloat16* xb0 = reinterpret_cast<const __hip_bfloat16*>(&xv0);
    const __hip_bfloat16* xb1 = reinterpret_cast<const __hip_bfloat16*>(&xv1);
    float acc = 0.0f;
    uint32_t w = w8.x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc += mg_bf2f(xb0[2 * i]) * mg_e2m1(w & 0xFu);
        acc += mg_bf2f(xb0[2 * i + 1]) * mg_e2m1((w >> 4) & 0xFu);
        w >>= 8;
    }
    w = w8.y;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc += mg_bf2f(xb1[2 * i]) * mg_e2m1(w & 0xFu);
        acc += mg_bf2f(xb1[2 * i + 1]) * mg_e2m1((w >> 4) & 0xFu);
        w >>= 8;
    }
    return acc * sc;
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
        uint32_t w = w8.x;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vals[2 * i] = mg_e2m1(w & 0xFu) * sc;
            vals[2 * i + 1] = mg_e2m1((w >> 4) & 0xFu) * sc;
            w >>= 8;
        }
        w = w8.y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vals[8 + 2 * i] = mg_e2m1(w & 0xFu) * sc;
            vals[8 + 2 * i + 1] = mg_e2m1((w >> 4) & 0xFu) * sc;
            w >>= 8;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            ss += vals[i] * vals[i];
            out_row[b * 16 + i] = mg_f2bf(vals[i]);
        }
    }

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

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = mg_bf2f(xr[i]);
        ss += v * v;
    }
    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);

    if (w) {
        if (centered) {
            for (int i = threadIdx.x; i < D; i += blockDim.x) {
                orow[i] = mg_f2bf(mg_bf2f(xr[i]) * inv_rms * (1.0f + mg_bf2f(w[i])));
            }
        } else {
            for (int i = threadIdx.x; i < D; i += blockDim.x) {
                orow[i] = mg_f2bf(mg_bf2f(xr[i]) * inv_rms * mg_bf2f(w[i]));
            }
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            orow[i] = mg_f2bf(mg_bf2f(xr[i]) * inv_rms);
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
    const __hip_bfloat16* sr = sub_out + (size_t)r * (size_t)D;
    __hip_bfloat16* rr = residual + (size_t)r * (size_t)D;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = mg_bf2f(sr[i]);
        ss += v * v;
    }
    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float normed = mg_bf2f(sr[i]) * inv_rms * (1.0f + mg_bf2f(w[i]));
        rr[i] = mg_f2bf(mg_bf2f(rr[i]) + normed);
    }
}

__global__ void mg_nvfp4_gemv_kernel(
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
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const __hip_bfloat16* xm = x + (size_t)m * (size_t)K;
    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sum = 0.0f;
    for (int b = lane; b < n_blks; b += warpSize) {
        sum += mg_nvfp4_block16_dot(xm + b * 16, wr + (size_t)b * 8u, sr[b]);
    }
    sum = mg_warp_sum(sum);
    if (lane == 0) {
        y[(size_t)m * (size_t)N + (size_t)row] = mg_f2bf(sum * global_scale);
    }
}

__global__ void mg_nvfp4_gemv_qkvg_kernel(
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
    const int m = blockIdx.y;
    const int total_N = Nq + Nk + Nv + Ng;
    if (g_row >= total_N || m >= M) return;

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

    const __hip_bfloat16* xm = x + (size_t)m * (size_t)K;
    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)l_row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)l_row * (size_t)n_blks;

    float sum = 0.0f;
    for (int b = lane; b < n_blks; b += warpSize) {
        sum += mg_nvfp4_block16_dot(xm + b * 16, wr + (size_t)b * 8u, sr[b]);
    }
    sum = mg_warp_sum(sum);
    if (lane == 0) {
        y_dst[(size_t)m * (size_t)l_N + (size_t)l_row] = mg_f2bf(sum * gs);
    }
}

__global__ void mg_nvfp4_gate_up_swiglu_kernel(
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
    const int m = blockIdx.y;
    if (row >= inter || m >= M) return;

    const __hip_bfloat16* xm = x + (size_t)m * (size_t)K;
    const int n_blks = K >> 4;
    const uint8_t* wgr = wg_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sgr = wg_sc + (size_t)row * (size_t)n_blks;
    const uint8_t* wur = wu_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sur = wu_sc + (size_t)row * (size_t)n_blks;

    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (int b = lane; b < n_blks; b += warpSize) {
        const __hip_bfloat16* x_blk = xm + b * 16;
        g_sum += mg_nvfp4_block16_dot(x_blk, wgr + (size_t)b * 8u, sgr[b]);
        u_sum += mg_nvfp4_block16_dot(x_blk, wur + (size_t)b * 8u, sur[b]);
    }
    g_sum = mg_warp_sum(g_sum) * gsg;
    u_sum = mg_warp_sum(u_sum) * gsu;
    if (lane == 0) {
        const float silu_g = g_sum / (1.0f + expf(-g_sum));
        out[(size_t)m * (size_t)inter + (size_t)row] = mg_f2bf(silu_g * u_sum);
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

__global__ void mg_nvfp4_lm_head_softcap_kernel(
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
    const int m = blockIdx.y;
    if (row >= V || m >= M) return;

    const __hip_bfloat16* xm = x + (size_t)m * (size_t)K;
    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sum = 0.0f;
    for (int b = lane; b < n_blks; b += warpSize) {
        sum += mg_nvfp4_block16_dot(xm + b * 16, wr + (size_t)b * 8u, sr[b]);
    }
    sum = mg_warp_sum(sum);
    if (lane == 0) {
        float val = sum * global_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        logits_out[(size_t)m * (size_t)V + (size_t)row] = val;
    }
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

void launch_mg_nvfp4_gemv(
    const __hip_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int ws = mg_device_warp_size();
    const int warps_per_block = 4;
    const int threads = warps_per_block * ws;
    dim3 grid((N + warps_per_block - 1) / warps_per_block, M);
    hipLaunchKernelGGL(
        mg_nvfp4_gemv_kernel, grid, dim3(threads), 0, stream,
        x, w_fp4, w_sc, global_scale, y, M, N, K);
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
    const int threads = warps_per_block * ws;
    dim3 grid((total_N + warps_per_block - 1) / warps_per_block, M);
    hipLaunchKernelGGL(
        mg_nvfp4_gemv_qkvg_kernel, grid, dim3(threads), 0, stream,
        x, wq_fp4, wq_sc, gsq, Nq, yq,
        wk_fp4, wk_sc, gsk, Nk, yk,
        wv_fp4, wv_sc, gsv, Nv, yv,
        wg_fp4, wg_sc, gsg, Ng, yg,
        M, K);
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
    const int threads = warps_per_block * ws;
    dim3 grid((inter + warps_per_block - 1) / warps_per_block, M);
    hipLaunchKernelGGL(
        mg_nvfp4_gate_up_swiglu_kernel, grid, dim3(threads), 0, stream,
        x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
}

void launch_mg_swiglu(
    const __hip_bfloat16* gate,
    const __hip_bfloat16* up,
    __hip_bfloat16* out,
    int n,
    hipStream_t stream) {
    if (n <= 0) return;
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
    hipStream_t stream) {
    if (T <= 0) return;
    const int ws = mg_device_warp_size();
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
    const int threads = warps_per_block * ws;
    dim3 grid((V + warps_per_block - 1) / warps_per_block, M);
    hipLaunchKernelGGL(
        mg_nvfp4_lm_head_softcap_kernel, grid, dim3(threads), 0, stream,
        x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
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

}
