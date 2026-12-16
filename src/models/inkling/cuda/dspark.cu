#include "models/inkling/cuda/dspark.hpp"
#include "models/inkling/cuda/kernels.cuh"
#include "prefix_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <chrono>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    throw std::runtime_error(cudaGetErrorString(e)); } } while(0)

#define CHECK_CUBLAS(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); \
    throw std::runtime_error("cuBLAS error"); } } while(0)

namespace ink {

// ============================================================================
// DSpark CUDA Kernels
// ============================================================================

__device__ __forceinline__ float ds_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float ds_block_sum(float v) {
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = ds_warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? sm[lane] : 0.0f;
    if (wid == 0) v = ds_warp_sum(v);
    return v;
}

// Mix 4 target aux states [4, stride, D] with alpha[4] + RMSNorm(weight) -> out[T, D]
__global__ void dflare_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ aux, // [4, aux_stride] where row t of tap j is aux[j*aux_stride + t*D]
    int aux_stride,
    const float* __restrict__ alpha,       // [4]
    const __nv_bfloat16* __restrict__ w,   // [D]
    __nv_bfloat16* __restrict__ out,       // [T, D]
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
    float reg[12];
    float sum_sq = 0.0f;
    int k = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        int64_t off = (int64_t)t * D + d;
        float v = a0 * __bfloat162float(aux[0LL * aux_stride + off])
                + a1 * __bfloat162float(aux[1LL * aux_stride + off])
                + a2 * __bfloat162float(aux[2LL * aux_stride + off])
                + a3 * __bfloat162float(aux[3LL * aux_stride + off]);
        reg[k++] = v;
        sum_sq += v * v;
    }
    sum_sq = ds_block_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    k = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out[(int64_t)t * D + d] = __float2bfloat16(reg[k++] * rstd * __bfloat162float(w[d]));
    }
}

// Per-head RMSNorm + NeoX RoPE (in-place on x[T, n_heads, head_dim])
__global__ void qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w, // [head_dim] or nullptr
    int start_pos, const int32_t* __restrict__ d_start_pos, int T, int n_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int half = head_dim / 2; // 64
    int i = threadIdx.x;     // 64 threads

    __nv_bfloat16* row = x + ((int64_t)t * n_heads + h) * head_dim;
    float x1 = __bfloat162float(row[i]);
    float x2 = __bfloat162float(row[half + i]);

    if (norm_w) {
        float sq = x1 * x1 + x2 * x2;
        sq = ds_block_sum(sq);
        __shared__ float s_inv;
        if (i == 0) s_inv = rsqrtf(sq / (float)head_dim + eps);
        __syncthreads();
        float inv = s_inv;
        x1 = __bfloat162float(__float2bfloat16(x1 * inv * __bfloat162float(norm_w[i])));
        x2 = __bfloat162float(__float2bfloat16(x2 * inv * __bfloat162float(norm_w[half + i])));
    }
    int sp = d_start_pos ? *d_start_pos : start_pos;
    float pos = (float)(sp + t);
    float inv_freq = powf(rope_theta, -2.0f * (float)i / (float)head_dim);
    float ang = pos * inv_freq;
    float c = cosf(ang), s = sinf(ang);
    row[i]        = __float2bfloat16(x1 * c - x2 * s);
    row[half + i] = __float2bfloat16(x2 * c + x1 * s);
}

// Write K/V [T, kv_heads, head_dim] into draft KV cache at positions [start_pos .. start_pos+T-1]
__global__ void draft_write_kv_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int start_pos, const int32_t* __restrict__ d_start_pos, int T, int cap, bool is_local, int kv_dim)
{
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= kv_dim) return;
    int sp = d_start_pos ? *d_start_pos : start_pos;
    int pos = sp + t;
    int slot = is_local ? (pos % cap) : pos;
    k_cache[(int64_t)slot * kv_dim + d] = k_in[(int64_t)t * kv_dim + d];
    v_cache[(int64_t)slot * kv_dim + d] = v_in[(int64_t)t * kv_dim + d];
}

// Multi-warp bidirectional block attention for draft block [anchor_pos .. anchor_pos + B - 1]
// 4 warps (128 threads) per (h, b) for high bandwidth even at 130K+ context!
__global__ void draft_block_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [B, 24, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [cap, 8, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [cap, 8, 128]
    __nv_bfloat16* __restrict__ out,           // [B, 24, 128]
    int anchor_pos, const int32_t* __restrict__ d_anchor_pos, int B, int cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads || b >= B) return;
    int kv_h = h / (n_heads / n_kv_heads);
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    int ap = d_anchor_pos ? *d_anchor_pos : anchor_pos;
    int k_end = ap + B;
    int k_start = is_local ? max(0, ap - window_size) : 0;

    const __nv_bfloat16* q_ptr = Q + ((int64_t)b * n_heads + h) * head_dim;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q_ptr[lane + i * 32]);
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int kv_stride = n_kv_heads * head_dim;

    for (int kp = k_start + wid; kp < k_end; kp += nwarps) {
        int slot = is_local ? (kp % cap) : kp;
        const __nv_bfloat16* k_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __nv_bfloat16* v_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
        dot = __shfl_sync(0xffffffff, ds_warp_sum(dot), 0) * inv_sqrt_d;
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * __bfloat162float(v_ptr[lane + i * 32]);
        m_val = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_acc[8][128];
    if (lane == 0) { sm_m[wid] = m_val; sm_l[wid] = l_val; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[wid][lane + i * 32] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float gm = -1e30f;
        for (int w = 0; w < nwarps; ++w) if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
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
        float inv_l = 1.0f / gl;
        __nv_bfloat16* o_ptr = out + ((int64_t)b * n_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_ptr[lane + i * 32] = __float2bfloat16(gacc[i] * inv_l);
    }
}

// Fused add + rmsnorm: res += x; out = rmsnorm(res, w)
__global__ void add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int64_t off = (int64_t)t * D;
    float reg[12];
    float sum_sq = 0.0f;
    int k = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(res[off + d]) + __bfloat162float(x[off + d]);
        res[off + d] = __float2bfloat16(v);
        reg[k++] = v;
        sum_sq += v * v;
    }
    sum_sq = ds_block_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    k = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out[off + d] = __float2bfloat16(reg[k++] * rstd * __bfloat162float(w[d]));
    }
}

__global__ void silu_mul_kernel(
    __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float gv = __bfloat162float(g[i]);
        float uv = __bfloat162float(u[i]);
        float s = gv / (1.0f + expf(-gv));
        g[i] = __float2bfloat16(s * uv);
    }
}

__global__ void embed_draft_block_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    const __nv_bfloat16* __restrict__ embed_w,
    const __nv_bfloat16* __restrict__ embed_norm_w,
    const __nv_bfloat16* __restrict__ mask_embed,
    __nv_bfloat16* __restrict__ out,
    int B, int D, float eps)
{
    int b = blockIdx.x;
    if (b >= B) return;
    __nv_bfloat16* dst = out + (int64_t)b * D;
    if (b > 0) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = mask_embed[d];
        return;
    }
    int32_t anchor_tok = *d_anchor_tok;
    const __nv_bfloat16* row = embed_w + (int64_t)anchor_tok * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]);
        sum_sq += v * v;
    }
    sum_sq = ds_block_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(row[d]) * rstd * __bfloat162float(embed_norm_w[d]));
    }
}

// Assemble Markov RNN input: [state(256), markov_w1[*prev_tok_ptr](256), draft_h(2304), f_rnn(2304)] -> [5120]
__global__ void assemble_markov_in_dev_kernel(
    const __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ markov_w1,
    const int32_t* __restrict__ prev_tok_ptr,
    const __nv_bfloat16* __restrict__ draft_h,
    const __nv_bfloat16* __restrict__ f_rnn,
    __nv_bfloat16* __restrict__ out,
    int rank, int D)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = 2 * rank + 2 * D;
    if (i >= total) return;
    int32_t prev_tok = *prev_tok_ptr;
    if (i < rank) out[i] = state[i];
    else if (i < 2 * rank) out[i] = markov_w1[(int64_t)prev_tok * rank + (i - rank)];
    else if (i < 2 * rank + D) out[i] = draft_h[i - 2 * rank];
    else out[i] = f_rnn[i - 2 * rank - D];
}

// Markov gate: raw[3*rank] + bias[3*rank], updates state[rank], writes latent[rank]
__global__ void markov_gate_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ state,
    __nv_bfloat16* __restrict__ latent,
    int rank)
{
    int c = threadIdx.x;
    if (c >= rank) return;
    float g = __bfloat162float(__float2bfloat16(raw[c] + bias[c]));
    float cand = __bfloat162float(__float2bfloat16(raw[rank + c] + bias[rank + c]));
    float o = __bfloat162float(__float2bfloat16(raw[2 * rank + c] + bias[2 * rank + c]));
    float st = __bfloat162float(state[c]);
    g = 1.0f / (1.0f + expf(-g));
    cand = tanhf(cand);
    state[c] = __float2bfloat16(g * st + (1.0f - g) * cand);
    latent[c] = __float2bfloat16(tanhf(o));
}

// Argmax of base_logits[V] (BF16) + fold_b[V] (FP32) + markov_bias[V] (FP32)
// If draft_to_target != nullptr, maps winning pruned index back to full target token ID.
__global__ void markov_argmax_kernel(
    const __nv_bfloat16* __restrict__ base_logits,
    const float* __restrict__ fold_b,
    const float* __restrict__ markov_bias,
    const int32_t* __restrict__ draft_to_target,
    int32_t* __restrict__ out_tok,
    int V)
{
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(base_logits[i]) + fold_b[i] + markov_bias[i];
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
        if (lane == 0) *out_tok = draft_to_target ? draft_to_target[best_i] : best_i;
    }
}

__global__ void dflash2_embed_block_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    int32_t mask_id,
    const __nv_bfloat16* __restrict__ embed_w,
    const __nv_bfloat16* __restrict__ embed_norm_w,
    __nv_bfloat16* __restrict__ out,
    int B, int D, float eps)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int32_t tok = (b == 0) ? *d_anchor_tok : mask_id;
    const __nv_bfloat16* row = embed_w + (int64_t)tok * D;
    __nv_bfloat16* dst = out + (int64_t)b * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]);
        sum_sq += v * v;
    }
    sum_sq = ds_block_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(row[d]) * rstd * __bfloat162float(embed_norm_w[d]));
    }
}

__global__ void dflash2_concat_taps_kernel(
    const __nv_bfloat16* __restrict__ aux_states,
    int aux_stride,
    __nv_bfloat16* __restrict__ out,
    int T, int D)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= 4 * D) return;
    int tap = col / D;
    int d = col - tap * D;
    out[(int64_t)t * 4 * D + col] = aux_states[(int64_t)tap * aux_stride + (int64_t)t * D + d];
}

__global__ void dflash2_grouped_dyn_conv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_k,
    const __nv_bfloat16* __restrict__ dyn_k,
    __nv_bfloat16* __restrict__ out,
    int T, int D, int group_size, int half_idx)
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
    out[(int64_t)t * D + d] = __float2bfloat16(fmaf(w0, x0, w1 * x1));
}

__global__ void dflash2_block_attn_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int anchor_pos, const int32_t* __restrict__ d_anchor_pos,
    int B, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= B) return;
    int kv_h = h / (n_heads / n_kv_heads);
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    int ap = d_anchor_pos ? *d_anchor_pos : anchor_pos;
    int q_pos = ap + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = ap;

    const __nv_bfloat16* q_ptr = q_blk + ((int64_t)t * n_heads + h) * head_dim;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q_ptr[lane + i * 32]);
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int kv_stride = n_kv_heads * head_dim;

    for (int kp = c_start + wid; kp < c_end; kp += nwarps) {
        int slot = kp % cap;
        const __nv_bfloat16* k_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __nv_bfloat16* v_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
        dot = __shfl_sync(0xffffffff, ds_warp_sum(dot), 0) * inv_sqrt_d;
        float m_new = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * __bfloat162float(v_ptr[lane + i * 32]);
        m_val = m_new;
    }

    for (int j = wid; j < B; j += nwarps) {
        const __nv_bfloat16* k_ptr = k_blk + (int64_t)j * kv_stride + kv_h * head_dim;
        const __nv_bfloat16* v_ptr = v_blk + (int64_t)j * kv_stride + kv_h * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
        dot = __shfl_sync(0xffffffff, ds_warp_sum(dot), 0) * inv_sqrt_d;
        float m_new = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * __bfloat162float(v_ptr[lane + i * 32]);
        m_val = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_acc[8][128];
    if (lane == 0) { sm_m[wid] = m_val; sm_l[wid] = l_val; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[wid][lane + i * 32] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float gm = -1e30f;
        for (int w = 0; w < nwarps; ++w) if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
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
        float inv_l = 1.0f / gl;
        __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_ptr[lane + i * 32] = __float2bfloat16(gacc[i] * inv_l);
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

template <typename LogitT>
__device__ __forceinline__ float df2_load_logit(const LogitT* row, int i);

template <>
__device__ __forceinline__ float df2_load_logit<float>(const float* row, int i) {
    return row[i];
}

template <>
__device__ __forceinline__ float df2_load_logit<__nv_bfloat16>(const __nv_bfloat16* row, int i) {
    return __bfloat162float(row[i]);
}

template <typename LogitT>
__device__ __forceinline__ LogitT df2_neg_inf();

template <>
__device__ __forceinline__ float df2_neg_inf<float>() {
    return -1e30f;
}

template <>
__device__ __forceinline__ __nv_bfloat16 df2_neg_inf<__nv_bfloat16>() {
    return __float2bfloat16(-65504.0f);
}

template <typename LogitT>
__global__ void dflash2_topk16_kernel(
    LogitT* __restrict__ logits,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ draft_to_target,
    int M, int V)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const LogitT* row = logits + (int64_t)m * V;
    int tid = threadIdx.x;
    constexpr int kBins = 2048;
    constexpr int kMaxCand = 512;
    __shared__ uint32_t s_hist[kBins];
    __shared__ int s_thr_bin;
    __shared__ int s_cand_cnt;
    __shared__ float s_cand_v[kMaxCand];
    __shared__ int32_t s_cand_i[kMaxCand];

    for (int b = tid; b < kBins; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();

    if constexpr (sizeof(LogitT) == 4) {
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
        if (aligned4) {
            int v4 = V >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i = tid; i < v4; i += blockDim.x) {
                float4 fv = row4[i];
                atomicAdd(&s_hist[float_to_ordered_u32(fv.x) >> 21], 1u);
                atomicAdd(&s_hist[float_to_ordered_u32(fv.y) >> 21], 1u);
                atomicAdd(&s_hist[float_to_ordered_u32(fv.z) >> 21], 1u);
                atomicAdd(&s_hist[float_to_ordered_u32(fv.w) >> 21], 1u);
            }
            for (int i = (v4 << 2) + tid; i < V; i += blockDim.x) {
                atomicAdd(&s_hist[float_to_ordered_u32(df2_load_logit(row, i)) >> 21], 1u);
            }
        } else {
            for (int i = tid; i < V; i += blockDim.x) {
                atomicAdd(&s_hist[float_to_ordered_u32(df2_load_logit(row, i)) >> 21], 1u);
            }
        }
    } else {
        const bool aligned8 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
        if (aligned8) {
            int v8 = V >> 3;
            const uint4* row8 = reinterpret_cast<const uint4*>(row);
            for (int i = tid; i < v8; i += blockDim.x) {
                uint4 qv = row8[i];
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&qv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p[j]);
                    atomicAdd(&s_hist[float_to_ordered_u32(f.x) >> 21], 1u);
                    atomicAdd(&s_hist[float_to_ordered_u32(f.y) >> 21], 1u);
                }
            }
            for (int i = (v8 << 3) + tid; i < V; i += blockDim.x) {
                atomicAdd(&s_hist[float_to_ordered_u32(df2_load_logit(row, i)) >> 21], 1u);
            }
        } else {
            for (int i = tid; i < V; i += blockDim.x) {
                atomicAdd(&s_hist[float_to_ordered_u32(df2_load_logit(row, i)) >> 21], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0;
        int tb = 0;
        for (int b = kBins - 1; b >= 0; --b) {
            acc += s_hist[b];
            if (acc >= 16u) {
                tb = b;
                break;
            }
        }
        s_thr_bin = tb;
        s_cand_cnt = 0;
    }
    __syncthreads();

    const uint32_t thr_bin = (uint32_t)s_thr_bin;
    if constexpr (sizeof(LogitT) == 4) {
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
        if (aligned4) {
            int v4 = V >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i = tid; i < v4; i += blockDim.x) {
                float4 fv = row4[i];
                int base = i << 2;
                float vals[4] = {fv.x, fv.y, fv.z, fv.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t bin = float_to_ordered_u32(vals[j]) >> 21;
                    if (bin >= thr_bin) {
                        int pos = atomicAdd(&s_cand_cnt, 1);
                        if (pos < kMaxCand) {
                            s_cand_v[pos] = vals[j];
                            s_cand_i[pos] = base + j;
                        }
                    }
                }
            }
            for (int i = (v4 << 2) + tid; i < V; i += blockDim.x) {
                float v = df2_load_logit(row, i);
                if ((float_to_ordered_u32(v) >> 21) >= thr_bin) {
                    int pos = atomicAdd(&s_cand_cnt, 1);
                    if (pos < kMaxCand) {
                        s_cand_v[pos] = v;
                        s_cand_i[pos] = i;
                    }
                }
            }
        } else {
            for (int i = tid; i < V; i += blockDim.x) {
                float v = df2_load_logit(row, i);
                if ((float_to_ordered_u32(v) >> 21) >= thr_bin) {
                    int pos = atomicAdd(&s_cand_cnt, 1);
                    if (pos < kMaxCand) {
                        s_cand_v[pos] = v;
                        s_cand_i[pos] = i;
                    }
                }
            }
        }
    } else {
        const bool aligned8 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
        if (aligned8) {
            int v8 = V >> 3;
            const uint4* row8 = reinterpret_cast<const uint4*>(row);
            for (int i = tid; i < v8; i += blockDim.x) {
                uint4 qv = row8[i];
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&qv);
                int base = i << 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p[j]);
                    if ((float_to_ordered_u32(f.x) >> 21) >= thr_bin) {
                        int pos = atomicAdd(&s_cand_cnt, 1);
                        if (pos < kMaxCand) {
                            s_cand_v[pos] = f.x;
                            s_cand_i[pos] = base + 2 * j;
                        }
                    }
                    if ((float_to_ordered_u32(f.y) >> 21) >= thr_bin) {
                        int pos = atomicAdd(&s_cand_cnt, 1);
                        if (pos < kMaxCand) {
                            s_cand_v[pos] = f.y;
                            s_cand_i[pos] = base + 2 * j + 1;
                        }
                    }
                }
            }
            for (int i = (v8 << 3) + tid; i < V; i += blockDim.x) {
                float v = df2_load_logit(row, i);
                if ((float_to_ordered_u32(v) >> 21) >= thr_bin) {
                    int pos = atomicAdd(&s_cand_cnt, 1);
                    if (pos < kMaxCand) {
                        s_cand_v[pos] = v;
                        s_cand_i[pos] = i;
                    }
                }
            }
        } else {
            for (int i = tid; i < V; i += blockDim.x) {
                float v = df2_load_logit(row, i);
                if ((float_to_ordered_u32(v) >> 21) >= thr_bin) {
                    int pos = atomicAdd(&s_cand_cnt, 1);
                    if (pos < kMaxCand) {
                        s_cand_v[pos] = v;
                        s_cand_i[pos] = i;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (s_cand_cnt <= kMaxCand) {
        if (tid == 0) {
            int n = s_cand_cnt;
            int lim = (n < 16) ? n : 16;
            for (int k = 0; k < lim; ++k) {
                int best = k;
                float bv = s_cand_v[k];
                int32_t bi = s_cand_i[k];
                for (int j = k + 1; j < n; ++j) {
                    float vj = s_cand_v[j];
                    int32_t ij = s_cand_i[j];
                    if (vj > bv || (vj == bv && ij < bi)) {
                        bv = vj;
                        bi = ij;
                        best = j;
                    }
                }
                if (best != k) {
                    s_cand_v[best] = s_cand_v[k];
                    s_cand_i[best] = s_cand_i[k];
                    s_cand_v[k] = bv;
                    s_cand_i[k] = bi;
                }
                top_vals[(int64_t)m * 16 + k] = bv;
                top_ids[(int64_t)m * 16 + k] = draft_to_target ? draft_to_target[bi] : bi;
            }
            for (int k = lim; k < 16; ++k) {
                top_vals[(int64_t)m * 16 + k] = -1e30f;
                top_ids[(int64_t)m * 16 + k] = draft_to_target ? draft_to_target[0] : 0;
            }
        }
        return;
    }

    __shared__ float sm_v[32];
    __shared__ int sm_i[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    int nw = (blockDim.x + 31) >> 5;
    LogitT* mrow = logits + (int64_t)m * V;

    for (int k = 0; k < 16; ++k) {
        float best_v = -1e30f;
        int best_i = 0;
        for (int i = tid; i < V; i += blockDim.x) {
            float v = df2_load_logit(mrow, i);
            if (v > best_v) {
                best_v = v;
                best_i = i;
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
        if (lane == 0) {
            sm_v[wid] = best_v;
            sm_i[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            best_v = (lane < nw) ? sm_v[lane] : -1e30f;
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
                top_vals[(int64_t)m * 16 + k] = best_v;
                top_ids[(int64_t)m * 16 + k] = draft_to_target ? draft_to_target[best_i] : best_i;
                mrow[best_i] = df2_neg_inf<LogitT>();
            }
        }
        __threadfence_block();
        __syncthreads();
    }
}

__device__ __forceinline__ double df2_keyed_uniform01(uint64_t seed, uint32_t pos, uint32_t token_id) {
    uint64_t x = seed ^ (static_cast<uint64_t>(pos) * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    uint64_t h = x ^ (x >> 31);
    return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ void dflash2_select_path_body(
    int32_t anchor_tok,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_tok,
    int nd, int rank,
    const DFlash2SelectParams* __restrict__ sel_params,
    DraftTokenDist* __restrict__ out_q)
{
    int r = threadIdx.x;
    __shared__ int32_t s_pred;
    __shared__ float s_scores[16];
    __shared__ int32_t s_cids[16];
    if (r == 0) s_pred = anchor_tok;
    __syncthreads();

    const float inv_temp = sel_params ? sel_params->inv_temp : 0.0f;
    const float top_p = sel_params ? sel_params->top_p : 1.0f;
    const int32_t top_k = sel_params ? sel_params->top_k : 0;
    const float softcap = sel_params ? sel_params->softcap : 0.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool use_keyed = sel_params && (sel_params->use_keyed_coupling != 0);
    const uint64_t keyed_seed = sel_params ? sel_params->keyed_seed : 0ULL;
    const uint32_t keyed_base_pos = sel_params ? sel_params->keyed_base_pos : 0u;

    for (int pos = 0; pos < nd; ++pos) {
        int32_t pred = s_pred;
        float pv = (r < rank)
            ? (__bfloat162float(pred_cb[(int64_t)pred * rank + r]) * __bfloat162float(h_sel[(int64_t)pos * rank + r]))
            : 0.0f;
        for (int k = 0; k < 16; ++k) {
            int32_t cid = top_ids[pos * 16 + k];
            float prod = (r < rank) ? (pv * __bfloat162float(succ_cb[(int64_t)cid * rank + r])) : 0.0f;
            float corr = ds_block_sum(prod);
            if (r == 0) {
                float raw = top_vals[pos * 16 + k] + corr;
                s_scores[k] = (softcap > 0.0f) ? (tanhf(raw * inv_cap) * softcap) : raw;
                s_cids[k] = cid;
            }
            __syncthreads();
        }
        if (r == 0) {
            float pre_conf = 0.0f;
            if (out_q) {
                float pre_max = -1e38f;
                float pre_s[16];
                for (int k = 0; k < 16; ++k) {
                    float raw = top_vals[pos * 16 + k];
                    float v = (softcap > 0.0f) ? (tanhf(raw * inv_cap) * softcap) : raw;
                    pre_s[k] = v;
                    if (v > pre_max) pre_max = v;
                }
                float conf_scale = (inv_temp > 0.0f) ? inv_temp : 1.0f;
                float pre_sum = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    pre_sum += expf((pre_s[k] - pre_max) * conf_scale);
                }
                pre_conf = (pre_sum > 0.0f) ? (1.0f / pre_sum) : 0.0f;
            }
            if (inv_temp <= 0.0f) {
                float best_s = s_scores[0];
                int32_t best_tok = s_cids[0];
                for (int k = 1; k < 16; ++k) {
                    if (s_scores[k] > best_s || (s_scores[k] == best_s && s_cids[k] < best_tok)) {
                        best_s = s_scores[k];
                        best_tok = s_cids[k];
                    }
                }
                out_tok[pos] = best_tok;
                s_pred = best_tok;
                if (out_q) {
                    out_q[pos].count = 1;
                    out_q[pos].probs[0] = 1.0f;
                    out_q[pos].ids[0] = best_tok;
                    out_q[pos].pre_conf = pre_conf;
                }
            } else {
                float vals[16];
                int32_t ids[16];
                float max_s = s_scores[0];
                for (int k = 0; k < 16; ++k) {
                    vals[k] = s_scores[k];
                    ids[k] = s_cids[k];
                    if (vals[k] > max_s) max_s = vals[k];
                }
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
                        if (cum >= top_p) {
                            cut = k + 1;
                            break;
                        }
                    }
                    keep = cut;
                    sum_w = 0.0f;
                    for (int k = 0; k < keep; ++k) sum_w += vals[k];
                }
                float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;
                int32_t chosen = ids[keep - 1];
                if (use_keyed) {
                    double best_g = -1e300;
                    bool found = false;
                    for (int k = 0; k < keep; ++k) {
                        float p = vals[k] * inv_sum;
                        if (out_q) {
                            out_q[pos].probs[k] = p;
                            out_q[pos].ids[k] = ids[k];
                        }
                        if (p > 0.0f) {
                            double uk = df2_keyed_uniform01(keyed_seed, keyed_base_pos + static_cast<uint32_t>(pos), static_cast<uint32_t>(ids[k]));
                            double g = log(static_cast<double>(p)) - log(-log(uk));
                            if (!found || g > best_g || (g == best_g && ids[k] < chosen)) {
                                best_g = g;
                                chosen = ids[k];
                                found = true;
                            }
                        }
                    }
                } else {
                    float u = sel_params->u[pos];
                    float acc = 0.0f;
                    bool picked = false;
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
                }
                if (out_q) {
                    out_q[pos].count = keep;
                    out_q[pos].pre_conf = pre_conf;
                }
                out_tok[pos] = chosen;
                s_pred = chosen;
            }
        }
        __syncthreads();
    }
}

__global__ void dflash2_select_path_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_tok,
    int nd, int rank,
    const DFlash2SelectParams* __restrict__ sel_params,
    DraftTokenDist* __restrict__ out_q)
{
    dflash2_select_path_body(
        *d_anchor_tok, top_vals, top_ids, h_sel, pred_cb, succ_cb,
        out_tok, nd, rank, sel_params, out_q);
}

__global__ void dflash2_embed_block_batch_kernel(
    const int32_t* __restrict__ d_anchor_toks,
    int32_t mask_id,
    const __nv_bfloat16* __restrict__ embed_w,
    const __nv_bfloat16* __restrict__ embed_norm_w,
    __nv_bfloat16* __restrict__ out,
    int blk, int B_seq, int D, float eps)
{
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= blk || b >= B_seq) return;
    int32_t tok = (t == 0) ? d_anchor_toks[b] : mask_id;
    const __nv_bfloat16* row = embed_w + (int64_t)tok * D;
    __nv_bfloat16* dst = out + (int64_t)(b * blk + t) * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]);
        sum_sq += v * v;
    }
    sum_sq = ds_block_sum(sum_sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(row[d]) * rstd * __bfloat162float(embed_norm_w[d]));
    }
}

__global__ void dflash2_grouped_dyn_conv_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_k,
    const __nv_bfloat16* __restrict__ dyn_k,
    __nv_bfloat16* __restrict__ out,
    int blk, int B_seq, int D, int group_size, int half_idx)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int b = blockIdx.z;
    if (b >= B_seq || t >= blk || d >= D) return;
    int row = b * blk + t;
    int nG = D / group_size;
    int g = d / group_size;
    int64_t d_base = (int64_t)row * 4 * nG + (int64_t)half_idx * 2 * nG + g;
    float w0 = __bfloat162float(base_k[d]) + __bfloat162float(dyn_k[d_base]);
    float w1 = __bfloat162float(base_k[D + d]) + __bfloat162float(dyn_k[d_base + nG]);
    float x0 = __bfloat162float(x[(int64_t)row * D + d]);
    float x1 = (t > 0) ? __bfloat162float(x[(int64_t)(row - 1) * D + d]) : 0.0f;
    out[(int64_t)row * D + d] = __float2bfloat16(fmaf(w0, x0, w1 * x1));
}

__global__ void qk_norm_rope_batch_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ d_anchor_pos,
    int blk, int B_seq, int n_heads, int head_dim, float theta, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int b = blockIdx.z;
    if (h >= n_heads || t >= blk || b >= B_seq) return;
    int half_d = head_dim / 2;
    int i = threadIdx.x;
    if (i >= half_d) return;
    int row = b * blk + t;
    __nv_bfloat16* ptr = x + ((int64_t)row * n_heads + h) * head_dim;
    float x0 = __bfloat162float(ptr[i]);
    float x1 = __bfloat162float(ptr[i + half_d]);
    float ss = ds_block_sum(x0 * x0 + x1 * x1);
    __shared__ float s_rstd;
    if (i == 0) s_rstd = rsqrtf(ss / (float)head_dim + eps);
    __syncthreads();
    float rstd = s_rstd;
    float v0 = x0 * rstd * __bfloat162float(norm_w[i]);
    float v1 = x1 * rstd * __bfloat162float(norm_w[i + half_d]);
    float pos = (float)(d_anchor_pos[b] + t);
    float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
    float ang = pos * freq;
    float cs, sn;
    sincosf(ang, &sn, &cs);
    ptr[i] = __float2bfloat16(v0 * cs - v1 * sn);
    ptr[i + half_d] = __float2bfloat16(v0 * sn + v1 * cs);
}

__global__ void dflash2_block_attn_batch_gqa4_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_cache_base,
    const __nv_bfloat16* __restrict__ v_cache_base,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_anchor_pos,
    int blk, int B_seq, int cap, int window_size,
    int n_heads, int n_kv_heads)
{
    int kv_h = blockIdx.x;
    int b = blockIdx.y;
    if (kv_h >= n_kv_heads || b >= B_seq) return;
    int t = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    int ap = d_anchor_pos[b];
    int slot_id = d_slot_ids[b];
    int kv_stride = n_kv_heads * 128;
    int64_t slot_off = static_cast<int64_t>(slot_id) * cap * kv_stride;
    const __nv_bfloat16* k_cache = k_cache_base + slot_off;
    const __nv_bfloat16* v_cache = v_cache_base + slot_off;

    int blk_c_start = (ap + 1 > window_size) ? (ap + 1 - window_size) : 0;
    int my_c_start = (ap + t + 1 > window_size) ? (ap + t + 1 - window_size) : 0;
    int c_end = ap;
    int row_base = b * blk;

    float qv[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int h = kv_h * 4 + g;
        const __nv_bfloat16* q_ptr = q_blk + ((int64_t)(row_base + t) * n_heads + h) * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) qv[g][i] = __bfloat162float(q_ptr[lane + i * 32]);
    }
    const float inv_sqrt_d = rsqrtf(128.0f);

    float m_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
    }

    __shared__ __align__(16) __nv_bfloat16 sm_k[32][128];
    __shared__ __align__(16) __nv_bfloat16 sm_v[32][128];

    for (int k_base = blk_c_start; k_base < c_end; k_base += 32) {
        int tile_len = min(32, c_end - k_base);
        int total_u4 = tile_len * 16;
        for (int idx = tid; idx < total_u4; idx += nthreads) {
            int kk = idx >> 4;
            int col = idx & 15;
            int slot = (k_base + kk) % cap;
            int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_h * 128;
            reinterpret_cast<uint4*>(sm_k[kk])[col] = reinterpret_cast<const uint4*>(k_cache + base)[col];
            reinterpret_cast<uint4*>(sm_v[kk])[col] = reinterpret_cast<const uint4*>(v_cache + base)[col];
        }
        __syncthreads();
        for (int kk = 0; kk < tile_len; ++kk) {
            if (k_base + kk < my_c_start) continue;
            float kv0 = __bfloat162float(sm_k[kk][lane + 0]);
            float kv1 = __bfloat162float(sm_k[kk][lane + 32]);
            float kv2 = __bfloat162float(sm_k[kk][lane + 64]);
            float kv3 = __bfloat162float(sm_k[kk][lane + 96]);
            float vv0 = __bfloat162float(sm_v[kk][lane + 0]);
            float vv1 = __bfloat162float(sm_v[kk][lane + 32]);
            float vv2 = __bfloat162float(sm_v[kk][lane + 64]);
            float vv3 = __bfloat162float(sm_v[kk][lane + 96]);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float dot = fmaf(qv[g][0], kv0, fmaf(qv[g][1], kv1, fmaf(qv[g][2], kv2, qv[g][3] * kv3)));
                dot = __shfl_sync(0xffffffff, ds_warp_sum(dot), 0) * inv_sqrt_d;
                float nm = fmaxf(m_val[g], dot);
                float alpha = (l_val[g] > 0.0f) ? expf(m_val[g] - nm) : 0.0f;
                float beta = expf(dot - nm);
                l_val[g] = l_val[g] * alpha + beta;
                acc[g][0] = acc[g][0] * alpha + beta * vv0;
                acc[g][1] = acc[g][1] * alpha + beta * vv1;
                acc[g][2] = acc[g][2] * alpha + beta * vv2;
                acc[g][3] = acc[g][3] * alpha + beta * vv3;
                m_val[g] = nm;
            }
        }
        __syncthreads();
    }

    int blk_u4 = blk * 16;
    for (int idx = tid; idx < blk_u4; idx += nthreads) {
        int kk = idx >> 4;
        int col = idx & 15;
        int64_t base = ((int64_t)(row_base + kk) * n_kv_heads + kv_h) * 128;
        reinterpret_cast<uint4*>(sm_k[kk])[col] = reinterpret_cast<const uint4*>(k_blk + base)[col];
        reinterpret_cast<uint4*>(sm_v[kk])[col] = reinterpret_cast<const uint4*>(v_blk + base)[col];
    }
    __syncthreads();

    for (int kk = 0; kk < blk; ++kk) {
        float kv0 = __bfloat162float(sm_k[kk][lane + 0]);
        float kv1 = __bfloat162float(sm_k[kk][lane + 32]);
        float kv2 = __bfloat162float(sm_k[kk][lane + 64]);
        float kv3 = __bfloat162float(sm_k[kk][lane + 96]);
        float vv0 = __bfloat162float(sm_v[kk][lane + 0]);
        float vv1 = __bfloat162float(sm_v[kk][lane + 32]);
        float vv2 = __bfloat162float(sm_v[kk][lane + 64]);
        float vv3 = __bfloat162float(sm_v[kk][lane + 96]);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float dot = fmaf(qv[g][0], kv0, fmaf(qv[g][1], kv1, fmaf(qv[g][2], kv2, qv[g][3] * kv3)));
            dot = __shfl_sync(0xffffffff, ds_warp_sum(dot), 0) * inv_sqrt_d;
            float nm = fmaxf(m_val[g], dot);
            float alpha = (l_val[g] > 0.0f) ? expf(m_val[g] - nm) : 0.0f;
            float beta = expf(dot - nm);
            l_val[g] = l_val[g] * alpha + beta;
            acc[g][0] = acc[g][0] * alpha + beta * vv0;
            acc[g][1] = acc[g][1] * alpha + beta * vv1;
            acc[g][2] = acc[g][2] * alpha + beta * vv2;
            acc[g][3] = acc[g][3] * alpha + beta * vv3;
            m_val[g] = nm;
        }
    }

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int h = kv_h * 4 + g;
        __nv_bfloat16* o_ptr = out + ((int64_t)(row_base + t) * n_heads + h) * 128;
        float inv_l = (l_val[g] > 0.0f) ? (1.0f / l_val[g]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_ptr[lane + i * 32] = __float2bfloat16(acc[g][i] * inv_l);
    }
}

__global__ void dflash2_block_attn_batch_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_cache_base,
    const __nv_bfloat16* __restrict__ v_cache_base,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_anchor_pos,
    int blk, int B_seq, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int b = blockIdx.z;
    if (h >= n_heads || t >= blk || b >= B_seq) return;
    int kv_h = h / (n_heads / n_kv_heads);
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    int ap = d_anchor_pos[b];
    int slot_id = d_slot_ids[b];
    int kv_stride = n_kv_heads * head_dim;
    int64_t slot_off = (int64_t)slot_id * cap * kv_stride;
    const __nv_bfloat16* k_cache = k_cache_base + slot_off;
    const __nv_bfloat16* v_cache = v_cache_base + slot_off;

    int q_pos = ap + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = ap;

    int row_base = b * blk;
    const __nv_bfloat16* q_ptr = q_blk + ((int64_t)(row_base + t) * n_heads + h) * head_dim;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q_ptr[lane + i * 32]);
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kp = c_start + wid; kp < c_end; kp += nwarps) {
        int slot = kp % cap;
        const __nv_bfloat16* k_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __nv_bfloat16* v_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
        dot = __shfl_sync(0xffffffff, ds_warp_sum(dot), 0) * inv_sqrt_d;
        float nm = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? expf(m_val - nm) : 0.0f;
        float beta = expf(dot - nm);
        l_val = l_val * alpha + beta;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + beta * __bfloat162float(v_ptr[lane + i * 32]);
        m_val = nm;
    }
    for (int kt = wid; kt < blk; kt += nwarps) {
        const __nv_bfloat16* k_ptr = k_blk + ((int64_t)(row_base + kt) * n_kv_heads + kv_h) * head_dim;
        const __nv_bfloat16* v_ptr = v_blk + ((int64_t)(row_base + kt) * n_kv_heads + kv_h) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(k_ptr[lane + i * 32]), dot);
        dot = __shfl_sync(0xffffffff, ds_warp_sum(dot), 0) * inv_sqrt_d;
        float nm = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? expf(m_val - nm) : 0.0f;
        float beta = expf(dot - nm);
        l_val = l_val * alpha + beta;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + beta * __bfloat162float(v_ptr[lane + i * 32]);
        m_val = nm;
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][128];
    if (lane == 0) { sm_m[wid] = m_val; sm_l[wid] = l_val; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_a[wid][lane + i * 32] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float gm = -1e30f;
        for (int w = 0; w < nwarps; ++w) if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
        float gl = 0.0f;
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                #pragma unroll
                for (int i = 0; i < 4; ++i) gacc[i] += sm_a[w][lane + i * 32] * sc;
            }
        }
        float inv_l = 1.0f / gl;
        __nv_bfloat16* o_ptr = out + ((int64_t)(row_base + t) * n_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_ptr[lane + i * 32] = __float2bfloat16(gacc[i] * inv_l);
    }
}

__global__ void dflash2_extract_mask_hidden_batch_kernel(
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ out,
    int B_seq, int nd, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = blockIdx.y;
    if (idx >= B_seq * nd || d >= D) return;
    int b = idx / nd;
    int p = idx - b * nd;
    int src_row = b * (nd + 1) + (p + 1);
    out[(int64_t)idx * D + d] = res[(int64_t)src_row * D + d];
}

__global__ void dflash2_concat_taps_gather_kernel(
    const __nv_bfloat16* __restrict__ aux_states,
    int aux_stride,
    const int32_t* __restrict__ src_idx,
    __nv_bfloat16* __restrict__ out,
    int T, int D)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= 4 * D) return;
    int tap = col / D;
    int d = col - tap * D;
    int s = src_idx[t];
    out[(int64_t)t * 4 * D + col] = aux_states[(int64_t)tap * aux_stride + (int64_t)s * D + d];
}

__global__ void qk_norm_rope_scatter_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ dst_pos,
    int T, int n_heads, int head_dim, float theta, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int half_d = head_dim / 2;
    int i = threadIdx.x;
    if (i >= half_d) return;
    __nv_bfloat16* ptr = x + ((int64_t)t * n_heads + h) * head_dim;
    float x0 = __bfloat162float(ptr[i]);
    float x1 = __bfloat162float(ptr[i + half_d]);
    float ss = ds_block_sum(x0 * x0 + x1 * x1);
    __shared__ float s_rstd;
    if (i == 0) s_rstd = rsqrtf(ss / (float)head_dim + eps);
    __syncthreads();
    float rstd = s_rstd;
    float v0 = x0 * rstd * __bfloat162float(norm_w[i]);
    float v1 = x1 * rstd * __bfloat162float(norm_w[i + half_d]);
    float pos = (float)dst_pos[t];
    float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
    float ang = pos * freq;
    float cs, sn;
    sincosf(ang, &sn, &cs);
    ptr[i] = __float2bfloat16(v0 * cs - v1 * sn);
    ptr[i + half_d] = __float2bfloat16(v0 * sn + v1 * cs);
}

__global__ void draft_write_kv_scatter_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache_base,
    __nv_bfloat16* __restrict__ v_cache_base,
    const int32_t* __restrict__ dst_slot,
    const int32_t* __restrict__ dst_pos,
    int T, int cap, int kv_dim)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || d >= kv_dim) return;
    int sid = dst_slot[t];
    int pos = dst_pos[t] % cap;
    int64_t dst_off = ((int64_t)sid * cap + pos) * kv_dim + d;
    k_cache_base[dst_off] = k_in[(int64_t)t * kv_dim + d];
    v_cache_base[dst_off] = v_in[(int64_t)t * kv_dim + d];
}

__device__ __forceinline__ float ds_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    }
    return v;
}

__global__ void draft_write_kv_fp8_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    int start_pos, int T, int cap, int n_kv_heads)
{
    int kv_h = blockIdx.x;
    int t = blockIdx.y;
    if (kv_h >= n_kv_heads || t >= T) return;
    int lane = threadIdx.x;
    int64_t src_head = ((int64_t)t * n_kv_heads + kv_h) * 128;
    const __nv_bfloat16* kp = k_in + src_head;
    const __nv_bfloat16* vp = v_in + src_head;
    float kf[4], vf[4];
    float kamax = 0.0f, vamax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        kf[i] = __bfloat162float(kp[d]);
        vf[i] = __bfloat162float(vp[d]);
        kamax = fmaxf(kamax, fabsf(kf[i]));
        vamax = fmaxf(vamax, fabsf(vf[i]));
    }
    kamax = ds_warp_max(kamax);
    vamax = ds_warp_max(vamax);
    float ksc = (kamax > 0.0f) ? (kamax * (1.0f / 448.0f)) : 1.0f;
    float vsc = (vamax > 0.0f) ? (vamax * (1.0f / 448.0f)) : 1.0f;
    float inv_k = (kamax > 0.0f) ? (1.0f / ksc) : 0.0f;
    float inv_v = (vamax > 0.0f) ? (1.0f / vsc) : 0.0f;
    int pos = (start_pos + t) % cap;
    int64_t dst_sc = (int64_t)pos * n_kv_heads + kv_h;
    if (lane == 0) {
        k_scale_fp8[dst_sc] = ksc;
        v_scale_fp8[dst_sc] = vsc;
    }
    uint32_t kpack = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(kf[0] * inv_k, kf[1] * inv_k), __NV_SATFINITE, __NV_E4M3)
                   | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(kf[2] * inv_k, kf[3] * inv_k), __NV_SATFINITE, __NV_E4M3) << 16);
    uint32_t vpack = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(vf[0] * inv_v, vf[1] * inv_v), __NV_SATFINITE, __NV_E4M3)
                   | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(vf[2] * inv_v, vf[3] * inv_v), __NV_SATFINITE, __NV_E4M3) << 16);
    reinterpret_cast<uint32_t*>(k_cache_fp8 + dst_sc * 128)[lane] = kpack;
    reinterpret_cast<uint32_t*>(v_cache_fp8 + dst_sc * 128)[lane] = vpack;
}

__global__ void draft_write_kv_scatter_fp8_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    const int32_t* __restrict__ dst_slot,
    const int32_t* __restrict__ dst_pos,
    int total_T, int cap, int n_kv_heads)
{
    int kv_h = blockIdx.x;
    int t = blockIdx.y;
    if (kv_h >= n_kv_heads || t >= total_T) return;
    int lane = threadIdx.x;
    int64_t src_head = ((int64_t)t * n_kv_heads + kv_h) * 128;
    const __nv_bfloat16* kp = k_in + src_head;
    const __nv_bfloat16* vp = v_in + src_head;
    float kf[4], vf[4];
    float kamax = 0.0f, vamax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        kf[i] = __bfloat162float(kp[d]);
        vf[i] = __bfloat162float(vp[d]);
        kamax = fmaxf(kamax, fabsf(kf[i]));
        vamax = fmaxf(vamax, fabsf(vf[i]));
    }
    kamax = ds_warp_max(kamax);
    vamax = ds_warp_max(vamax);
    float ksc = (kamax > 0.0f) ? (kamax * (1.0f / 448.0f)) : 1.0f;
    float vsc = (vamax > 0.0f) ? (vamax * (1.0f / 448.0f)) : 1.0f;
    float inv_k = (kamax > 0.0f) ? (1.0f / ksc) : 0.0f;
    float inv_v = (vamax > 0.0f) ? (1.0f / vsc) : 0.0f;
    int slot = dst_slot[t];
    int pos = dst_pos[t] % cap;
    int64_t dst_sc = ((int64_t)slot * cap + pos) * n_kv_heads + kv_h;
    if (lane == 0) {
        k_scale_fp8[dst_sc] = ksc;
        v_scale_fp8[dst_sc] = vsc;
    }
    uint32_t kpack = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(kf[0] * inv_k, kf[1] * inv_k), __NV_SATFINITE, __NV_E4M3)
                   | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(kf[2] * inv_k, kf[3] * inv_k), __NV_SATFINITE, __NV_E4M3) << 16);
    uint32_t vpack = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(vf[0] * inv_v, vf[1] * inv_v), __NV_SATFINITE, __NV_E4M3)
                   | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(vf[2] * inv_v, vf[3] * inv_v), __NV_SATFINITE, __NV_E4M3) << 16);
    reinterpret_cast<uint32_t*>(k_cache_fp8 + dst_sc * 128)[lane] = kpack;
    reinterpret_cast<uint32_t*>(v_cache_fp8 + dst_sc * 128)[lane] = vpack;
}

__global__ void dflash2_select_path_batch_kernel(
    const int32_t* __restrict__ d_anchor_toks,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_tok,
    int B_seq, int nd, int rank,
    const DFlash2SelectParams* __restrict__ sel_params,
    DraftTokenDist* __restrict__ out_q)
{
    int b = blockIdx.x;
    if (b >= B_seq) return;
    dflash2_select_path_body(
        d_anchor_toks[b],
        top_vals + (int64_t)b * nd * 16,
        top_ids + (int64_t)b * nd * 16,
        h_sel + (int64_t)b * nd * rank,
        pred_cb, succ_cb,
        out_tok + (int64_t)b * nd,
        nd, rank,
        sel_params ? (sel_params + b) : nullptr,
        out_q ? (out_q + (int64_t)b * nd) : nullptr);
}

void launch_dflash2_concat_taps(
    const __nv_bfloat16* aux_states, int aux_stride,
    __nv_bfloat16* out, int T, int D, cudaStream_t stream)
{
    dflash2_concat_taps_kernel<<<dim3((4 * D + 255) / 256, T), 256, 0, stream>>>(
        aux_states, aux_stride, out, T, D);
}

void launch_dflash2_grouped_dyn_conv(
    const __nv_bfloat16* x, const __nv_bfloat16* base_k, const __nv_bfloat16* dyn_k,
    __nv_bfloat16* out, int T, int D, int group_size, int half_idx, cudaStream_t stream)
{
    dflash2_grouped_dyn_conv_kernel<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
        x, base_k, dyn_k, out, T, D, group_size, half_idx);
}

__global__ void dflash2_block_attn_gqa4_split_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    int anchor_pos, const int32_t* __restrict__ d_anchor_pos,
    int blk, int num_splits, int cap, int window_size,
    int n_heads, int n_kv_heads)
{
    int kv_h = blockIdx.x;
    int s = blockIdx.y;
    if (kv_h >= n_kv_heads || s >= num_splits) return;
    int t = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    if (t >= blk) return;

    int ap = d_anchor_pos ? *d_anchor_pos : anchor_pos;
    int kv_stride = n_kv_heads * 128;
    int blk_c_start = (ap + 1 > window_size) ? (ap + 1 - window_size) : 0;
    int my_c_start = (ap + t + 1 > window_size) ? (ap + t + 1 - window_size) : 0;
    int c_end = ap;
    int total_c = max(0, c_end - blk_c_start);
    int chunk = (total_c + num_splits - 1) / num_splits;
    int s_start = blk_c_start + s * chunk;
    int s_end = min(c_end, s_start + chunk);

    float qv[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int h = kv_h * 4 + g;
        const __nv_bfloat16* q_ptr = q_blk + ((int64_t)t * n_heads + h) * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) qv[g][i] = __bfloat162float(q_ptr[lane + i * 32]);
    }
    const float inv_sqrt_d = rsqrtf(128.0f);

    float m_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
    }

    __shared__ __align__(16) __nv_bfloat16 sm_k[32][128];
    __shared__ __align__(16) __nv_bfloat16 sm_v[32][128];

    for (int k_base = s_start; k_base < s_end; k_base += 32) {
        int tile_len = min(32, s_end - k_base);
        int total_u4 = tile_len * 16;
        for (int idx = tid; idx < total_u4; idx += nthreads) {
            int kk = idx >> 4;
            int col = idx & 15;
            int slot = (k_base + kk) % cap;
            int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_h * 128;
            reinterpret_cast<uint4*>(sm_k[kk])[col] = reinterpret_cast<const uint4*>(k_cache + base)[col];
            reinterpret_cast<uint4*>(sm_v[kk])[col] = reinterpret_cast<const uint4*>(v_cache + base)[col];
        }
        __syncthreads();
        for (int kk = 0; kk < tile_len; ++kk) {
            if (k_base + kk < my_c_start) continue;
            float kv0 = __bfloat162float(sm_k[kk][lane + 0]);
            float kv1 = __bfloat162float(sm_k[kk][lane + 32]);
            float kv2 = __bfloat162float(sm_k[kk][lane + 64]);
            float kv3 = __bfloat162float(sm_k[kk][lane + 96]);
            float vv0 = __bfloat162float(sm_v[kk][lane + 0]);
            float vv1 = __bfloat162float(sm_v[kk][lane + 32]);
            float vv2 = __bfloat162float(sm_v[kk][lane + 64]);
            float vv3 = __bfloat162float(sm_v[kk][lane + 96]);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float dot = fmaf(qv[g][0], kv0, fmaf(qv[g][1], kv1, fmaf(qv[g][2], kv2, qv[g][3] * kv3)));
                dot = __shfl_sync(0xffffffff, ds_warp_sum(dot), 0) * inv_sqrt_d;
                float nm = fmaxf(m_val[g], dot);
                float alpha = (l_val[g] > 0.0f) ? expf(m_val[g] - nm) : 0.0f;
                float beta = expf(dot - nm);
                l_val[g] = l_val[g] * alpha + beta;
                acc[g][0] = acc[g][0] * alpha + beta * vv0;
                acc[g][1] = acc[g][1] * alpha + beta * vv1;
                acc[g][2] = acc[g][2] * alpha + beta * vv2;
                acc[g][3] = acc[g][3] * alpha + beta * vv3;
                m_val[g] = nm;
            }
        }
        __syncthreads();
    }

    if (s == num_splits - 1) {
        int blk_u4 = blk * 16;
        for (int idx = tid; idx < blk_u4; idx += nthreads) {
            int kk = idx >> 4;
            int col = idx & 15;
            int64_t base = ((int64_t)kk * n_kv_heads + kv_h) * 128;
            reinterpret_cast<uint4*>(sm_k[kk])[col] = reinterpret_cast<const uint4*>(k_blk + base)[col];
            reinterpret_cast<uint4*>(sm_v[kk])[col] = reinterpret_cast<const uint4*>(v_blk + base)[col];
        }
        __syncthreads();
        for (int kk = 0; kk < blk; ++kk) {
            float kv0 = __bfloat162float(sm_k[kk][lane + 0]);
            float kv1 = __bfloat162float(sm_k[kk][lane + 32]);
            float kv2 = __bfloat162float(sm_k[kk][lane + 64]);
            float kv3 = __bfloat162float(sm_k[kk][lane + 96]);
            float vv0 = __bfloat162float(sm_v[kk][lane + 0]);
            float vv1 = __bfloat162float(sm_v[kk][lane + 32]);
            float vv2 = __bfloat162float(sm_v[kk][lane + 64]);
            float vv3 = __bfloat162float(sm_v[kk][lane + 96]);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float dot = fmaf(qv[g][0], kv0, fmaf(qv[g][1], kv1, fmaf(qv[g][2], kv2, qv[g][3] * kv3)));
                dot = __shfl_sync(0xffffffff, ds_warp_sum(dot), 0) * inv_sqrt_d;
                float nm = fmaxf(m_val[g], dot);
                float alpha = (l_val[g] > 0.0f) ? expf(m_val[g] - nm) : 0.0f;
                float beta = expf(dot - nm);
                l_val[g] = l_val[g] * alpha + beta;
                acc[g][0] = acc[g][0] * alpha + beta * vv0;
                acc[g][1] = acc[g][1] * alpha + beta * vv1;
                acc[g][2] = acc[g][2] * alpha + beta * vv2;
                acc[g][3] = acc[g][3] * alpha + beta * vv3;
                m_val[g] = nm;
            }
        }
    }

    if (num_splits == 1 || split_scratch == nullptr) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int h = kv_h * 4 + g;
            __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * 128;
            float inv_l = (l_val[g] > 0.0f) ? (1.0f / l_val[g]) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) o_ptr[lane + i * 32] = __float2bfloat16(acc[g][i] * inv_l);
        }
    } else {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int h = kv_h * 4 + g;
            float* dst = split_scratch + (((int64_t)t * n_heads + h) * num_splits + s) * 130;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + i * 32] = acc[g][i];
            if (lane == 0) {
                dst[128] = m_val[g];
                dst[129] = l_val[g];
            }
        }
    }
}

__global__ void dflash2_block_attn_gqa4_merge_kernel(
    const float* __restrict__ split_scratch,
    __nv_bfloat16* __restrict__ out,
    int num_splits, int n_heads)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    const float* base = split_scratch + ((int64_t)t * n_heads + h) * num_splits * 130;
    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = base[s * 130 + 129];
        if (ls > 0.0f) m_max = fmaxf(m_max, base[s * 130 + 128]);
    }
    float l_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
        const float* p = base + s * 130;
        float ls = p[129];
        if (ls <= 0.0f) continue;
        float w = expf(p[128] - m_max);
        l_sum += ls * w;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += p[lane + i * 32] * w;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o_ptr[lane + i * 32] = __float2bfloat16(acc[i] * inv_l);
}

void launch_dflash2_block_attn(
    const __nv_bfloat16* q_blk, const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, __nv_bfloat16* out,
    int anchor_pos, const int32_t* d_anchor_pos, int B, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim, cudaStream_t stream,
    float* split_scratch)
{
    if (head_dim == 128 && n_heads == n_kv_heads * 4 && B >= 1 && B <= 8) {
        int num_splits = (split_scratch != nullptr) ? 6 : 1;
        dflash2_block_attn_gqa4_split_kernel<<<dim3(n_kv_heads, num_splits), B * 32, 0, stream>>>(
            q_blk, k_blk, v_blk, k_cache, v_cache, out, split_scratch,
            anchor_pos, d_anchor_pos, B, num_splits, cap, window_size, n_heads, n_kv_heads);
        if (num_splits > 1) {
            dflash2_block_attn_gqa4_merge_kernel<<<dim3(n_heads, B), 32, 0, stream>>>(
                split_scratch, out, num_splits, n_heads);
        }
        return;
    }
    dflash2_block_attn_kernel<<<dim3(n_heads, B), 128, 0, stream>>>(
        q_blk, k_blk, v_blk, k_cache, v_cache, out,
        anchor_pos, d_anchor_pos, B, cap, window_size, n_heads, n_kv_heads, head_dim);
}

void launch_dflash2_topk16(
    float* logits, float* top_vals, int32_t* top_ids,
    const int32_t* draft_to_target, int M, int V, cudaStream_t stream)
{
    dflash2_topk16_kernel<float><<<M, 512, 0, stream>>>(logits, top_vals, top_ids, draft_to_target, M, V);
}

void launch_dflash2_topk16_bf16(
    __nv_bfloat16* logits, float* top_vals, int32_t* top_ids,
    const int32_t* draft_to_target, int M, int V, cudaStream_t stream)
{
    dflash2_topk16_kernel<__nv_bfloat16><<<M, 512, 0, stream>>>(logits, top_vals, top_ids, draft_to_target, M, V);
}

void launch_dflash2_select_path(
    const int32_t* d_anchor_tok, const float* top_vals, const int32_t* top_ids,
    const __nv_bfloat16* h_sel, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    int32_t* out_tok, int nd, int rank, cudaStream_t stream,
    const DFlash2SelectParams* sel_params, DraftTokenDist* out_q)
{
    dflash2_select_path_kernel<<<1, 256, 0, stream>>>(
        d_anchor_tok, top_vals, top_ids, h_sel, pred_cb, succ_cb, out_tok, nd, rank, sel_params, out_q);
}

// ============================================================================
// DSparkDrafter Implementation
// ============================================================================

DSparkDrafter::~DSparkDrafter() {
    for (int s = 0; s < kMaxDFlash2Slots; ++s) {
        for (int k = 0; k < 8; ++k) {
            if (draft_graph_execs[s][k]) cudaGraphExecDestroy(draft_graph_execs[s][k]);
            if (draft_graphs[s][k]) cudaGraphDestroy(draft_graphs[s][k]);
        }
    }
    for (int b = 0; b <= kMaxDFlash2Slots; ++b) {
        for (int k = 0; k < 8; ++k) {
            if (batch_draft_graph_execs[b][k]) cudaGraphExecDestroy(batch_draft_graph_execs[b][k]);
            if (batch_draft_graphs[b][k]) cudaGraphDestroy(batch_draft_graphs[b][k]);
        }
    }
    for (auto& kv : df2_mxfp8_plans) {
        if (kv.second.layoutA) cublasLtMatrixLayoutDestroy(kv.second.layoutA);
        if (kv.second.layoutB) cublasLtMatrixLayoutDestroy(kv.second.layoutB);
        if (kv.second.layoutD) cublasLtMatrixLayoutDestroy(kv.second.layoutD);
    }
    if (df2_mxfp8_desc) cublasLtMatmulDescDestroy(df2_mxfp8_desc);
    if (cublas_lt) cublasLtDestroy(cublas_lt);
    for (void* p : allocs) cudaFree(p);
    if (df2_snap_host_arena) cudaFreeHost(df2_snap_host_arena);
}

void* DSparkDrafter::alloc_gpu(size_t bytes) {
    void* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, bytes));
    allocs.push_back(p);
    return p;
}

void DSparkDrafter::linear_bf16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N, int K)
{
    if ((K & 7) == 0) {
        if (M == 1) {
            launch_bf16_gemv(X, W, Y, nullptr, N, K, stream);
            return;
        }
        if (M >= 2 && M <= 8) {
            launch_bf16_small_gemm(X, W, Y, nullptr, M, N, K, stream);
            return;
        }
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K,
        &beta, Y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void DSparkDrafter::linear_bf16_to_fp32(
    const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int K)
{
    if (M == 1) {
        launch_bf16_gemv(X, W, nullptr, Y, N, K, stream);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K,
        &beta, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

bool DSparkDrafter::linear_mxfp8_bf16(
    const __nv_bfloat16* X, const uint8_t* W_fp8, const uint8_t* W_sc,
    __nv_bfloat16* Y, int M, int N, int K, bool reuse_quant_x)
{
    if (!df2_mxfp8_ready || !W_fp8 || !W_sc) return false;
    int M_pad = ((M + 15) / 16) * 16;
    if (!reuse_quant_x) {
        launch_quantize_bf16_to_mxfp8(X, df2_x_mxfp8, df2_x_mxfp8_sc, M, M_pad, K, stream);
    }
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(df2_mxfp8_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_sc, sizeof(W_sc)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(df2_mxfp8_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &df2_x_mxfp8_sc, sizeof(df2_x_mxfp8_sc)));

    uint64_t key = ((uint64_t)M_pad << 36) | ((uint64_t)N << 16) | (uint64_t)K;
    auto it = df2_mxfp8_plans.find(key);
    if (it == df2_mxfp8_plans.end()) {
        Df2LtPlan plan{};
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutA, CUDA_R_8F_E4M3, K, N, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutB, CUDA_R_8F_E4M3, K, M_pad, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutD, CUDA_R_16BF, N, M_pad, N));
        cublasLtMatmulPreference_t pref;
        CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
        CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &df2_lt_ws_bytes, sizeof(df2_lt_ws_bytes)));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        cublasStatus_t st_h = cublasLtMatmulAlgoGetHeuristic(
            cublas_lt, df2_mxfp8_desc, plan.layoutA, plan.layoutB, plan.layoutD, plan.layoutD,
            pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st_h != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.layoutA);
            cublasLtMatrixLayoutDestroy(plan.layoutB);
            cublasLtMatrixLayoutDestroy(plan.layoutD);
            return false;
        }
        plan.algo = heur.algo;
        it = df2_mxfp8_plans.emplace(key, plan).first;
    }

    const Df2LtPlan& plan = it->second;
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasLtMatmul(
        cublas_lt, df2_mxfp8_desc, &alpha,
        W_fp8, plan.layoutA, df2_x_mxfp8, plan.layoutB,
        &beta, Y, plan.layoutD, Y, plan.layoutD,
        &plan.algo, df2_lt_ws, df2_lt_ws_bytes, stream));
    return true;
}

void DSparkDrafter::load(
    const std::string& model_dir,
    const __nv_bfloat16* embed_w, const __nv_bfloat16* embed_norm_w, const __nv_bfloat16* unembed_w,
    cublasHandle_t shared_cublas, cudaStream_t shared_stream, int max_seq, int max_ctx_chunk,
    const std::string& draft_vocab_file, int n_dspark_slots)
{
    auto t0 = std::chrono::steady_clock::now();
    target_embed_w = embed_w;
    target_embed_norm_w = embed_norm_w;
    target_unembed_w = unembed_w;
    cublas = shared_cublas;
    stream = shared_stream;
    max_seq_len = max_seq;
    max_dspark_slots = n_dspark_slots;

    st.open(model_dir + "/mtp.safetensors");
    std::vector<uint8_t> scratch;

    // fuse_weight [4, 4] BF16 -> softmax per row -> FP32 d_fuse_alpha [4, 4]
    {
        std::vector<uint8_t> raw;
        st.load_to_host("fuse_weight", raw);
        const __nv_bfloat16* fw = reinterpret_cast<const __nv_bfloat16*>(raw.data());
        float fa[16];
        for (int r = 0; r < 4; ++r) {
            float m = -1e30f;
            for (int c = 0; c < 4; ++c) m = fmaxf(m, __bfloat162float(fw[r * 4 + c]));
            float s = 0.0f;
            for (int c = 0; c < 4; ++c) { fa[r * 4 + c] = expf(__bfloat162float(fw[r * 4 + c]) - m); s += fa[r * 4 + c]; }
            for (int c = 0; c < 4; ++c) fa[r * 4 + c] /= s;
        }
        d_fuse_alpha = (float*)alloc_gpu(16 * sizeof(float));
        CHECK_CUDA(cudaMemcpy(d_fuse_alpha, fa, sizeof(fa), cudaMemcpyHostToDevice));
    }

    d_mask_embed = (__nv_bfloat16*)st.load_to_gpu("mask_embed", scratch);
    d_final_norm = (__nv_bfloat16*)st.load_to_gpu("norm.weight", scratch);

    layers.resize(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        auto& lw = layers[i];
        lw.is_local = (i == 0 || i == 2);
        std::string p = "layers." + std::to_string(i) + ".";
        lw.dflare_norm  = (__nv_bfloat16*)st.load_to_gpu(p + "dflare_norm.weight", scratch);
        lw.input_ln     = (__nv_bfloat16*)st.load_to_gpu(p + "input_layernorm.weight", scratch);
        lw.post_attn_ln = (__nv_bfloat16*)st.load_to_gpu(p + "post_attention_layernorm.weight", scratch);
        lw.q_proj       = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.q_proj.weight", scratch);
        lw.k_proj       = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.k_proj.weight", scratch);
        lw.v_proj       = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.v_proj.weight", scratch);
        lw.k_proj_ctx   = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.k_proj_ctx.weight", scratch);
        lw.v_proj_ctx   = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.v_proj_ctx.weight", scratch);
        lw.o_proj       = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.o_proj.weight", scratch);
        lw.q_norm       = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.q_norm.weight", scratch);
        lw.k_norm       = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.k_norm.weight", scratch);
        lw.k_norm_ctx   = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.k_norm_ctx.weight", scratch);
        lw.gate_proj    = (__nv_bfloat16*)st.load_to_gpu(p + "mlp.gate_proj.weight", scratch);
        lw.up_proj      = (__nv_bfloat16*)st.load_to_gpu(p + "mlp.up_proj.weight", scratch);
        lw.down_proj    = (__nv_bfloat16*)st.load_to_gpu(p + "mlp.down_proj.weight", scratch);

        // Quantize draft layer weights to per-row FP8 E4M3 for 2x draft bandwidth!
        auto qfp8 = [&](const __nv_bfloat16* src, uint8_t*& dst_w, float*& dst_s, int N, int K) {
            dst_w = (uint8_t*)alloc_gpu((size_t)N * K);
            dst_s = (float*)alloc_gpu((size_t)N * sizeof(float));
            launch_quantize_bf16_to_fp8_rowwise(src, dst_w, dst_s, N, K, stream);
        };
        int q_dim = num_heads * head_dim;
        int kv_dim = num_kv_heads * head_dim;
        qfp8(lw.q_proj,    lw.q_fp8,    lw.q_sc,    q_dim, hidden_size);
        qfp8(lw.k_proj,    lw.k_fp8,    lw.k_sc,    kv_dim, hidden_size);
        qfp8(lw.v_proj,    lw.v_fp8,    lw.v_sc,    kv_dim, hidden_size);
        qfp8(lw.o_proj,    lw.o_fp8,    lw.o_sc,    hidden_size, q_dim);
        qfp8(lw.gate_proj, lw.gate_fp8, lw.gate_sc, inter_size, hidden_size);
        qfp8(lw.up_proj,   lw.up_fp8,   lw.up_sc,   inter_size, hidden_size);
        qfp8(lw.down_proj, lw.down_fp8, lw.down_sc, hidden_size, inter_size);
    }

    // Markov head weights
    d_markov_dflare_norm = (__nv_bfloat16*)st.load_to_gpu("markov_head.dflare_norm.weight", scratch);
    d_markov_w1 = (__nv_bfloat16*)st.load_to_gpu("markov_head.markov_w1.weight", scratch);
    d_rnn_proj_w = (__nv_bfloat16*)st.load_to_gpu("markov_head.rnn_proj.weight", scratch);
    {
        std::vector<uint8_t> raw;
        st.load_to_host("markov_head.rnn_proj.bias", raw);
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(raw.data());
        std::vector<float> fb(3 * markov_rank);
        for (int i = 0; i < 3 * markov_rank; ++i) fb[i] = __bfloat162float(bp[i]);
        d_rnn_proj_b = (float*)alloc_gpu(fb.size() * sizeof(float));
        CHECK_CUDA(cudaMemcpy(d_rnn_proj_b, fb.data(), fb.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Build frequency-ranked pruned draft unembed if draft_vocab_file is provided
    const __nv_bfloat16* draft_unembed_src = target_unembed_w;
    if (!draft_vocab_file.empty()) {
        std::ifstream vf(draft_vocab_file, std::ios::binary | std::ios::ate);
        if (!vf) throw std::runtime_error("Cannot open draft vocab file: " + draft_vocab_file);
        size_t nbytes = (size_t)vf.tellg();
        if (nbytes == 0 || (nbytes % sizeof(int32_t)) != 0) {
            throw std::runtime_error("Invalid draft vocab file size: " + draft_vocab_file);
        }
        vf.seekg(0);
        draft_vocab_size = (int)(nbytes / sizeof(int32_t));
        std::vector<int32_t> h_map(draft_vocab_size);
        vf.read(reinterpret_cast<char*>(h_map.data()), (std::streamsize)nbytes);

        for (int r = 0; r < draft_vocab_size; ++r) {
            if (h_map[r] < 0 || h_map[r] >= vocab_size) {
                throw std::runtime_error("DFlash2 draft vocab ID out of range: " + std::to_string(h_map[r]));
            }
        }
        d_draft_to_target = (int32_t*)alloc_gpu(nbytes);
        CHECK_CUDA(cudaMemcpy(d_draft_to_target, h_map.data(), nbytes, cudaMemcpyHostToDevice));

        d_pruned_unembed = (__nv_bfloat16*)alloc_gpu((size_t)draft_vocab_size * hidden_size * sizeof(__nv_bfloat16));
        launch_gather_bf16(target_unembed_w, d_draft_to_target, d_pruned_unembed, draft_vocab_size, hidden_size, stream);
        draft_unembed_src = d_pruned_unembed;
    } else {
        draft_vocab_size = vocab_size;
        d_pruned_unembed = const_cast<__nv_bfloat16*>(target_unembed_w);
        d_draft_to_target = nullptr;
    }

    // Fold hidden_out.weight [2304, 256] and hidden_out.bias [2304] into draft_unembed_src [draft_vocab, 2304]
    {
        __nv_bfloat16* d_ho_w = (__nv_bfloat16*)st.load_to_gpu("markov_head.hidden_out.weight", scratch);
        __nv_bfloat16* d_ho_b = (__nv_bfloat16*)st.load_to_gpu("markov_head.hidden_out.bias", scratch);
        d_fold_w = (__nv_bfloat16*)alloc_gpu((size_t)draft_vocab_size * markov_rank * sizeof(__nv_bfloat16));
        d_fold_b = (float*)alloc_gpu((size_t)draft_vocab_size * sizeof(float));

        float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            markov_rank, draft_vocab_size, hidden_size,
            &alpha, d_ho_w, CUDA_R_16BF, markov_rank,
            draft_unembed_src, CUDA_R_16BF, hidden_size,
            &beta, d_fold_w, CUDA_R_16BF, markov_rank,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

        launch_bf16_gemv(d_ho_b, draft_unembed_src, nullptr, d_fold_b, draft_vocab_size, hidden_size, stream);

        // Quantize pruned draft unembed & folded Markov head to per-row FP8 E4M3!
        d_pruned_unembed_fp8 = (uint8_t*)alloc_gpu((size_t)draft_vocab_size * hidden_size);
        d_pruned_unembed_sc  = (float*)alloc_gpu((size_t)draft_vocab_size * sizeof(float));
        launch_quantize_bf16_to_fp8_rowwise(draft_unembed_src, d_pruned_unembed_fp8, d_pruned_unembed_sc, draft_vocab_size, hidden_size, stream);

        d_fold_w_fp8 = (uint8_t*)alloc_gpu((size_t)draft_vocab_size * markov_rank);
        d_fold_w_sc  = (float*)alloc_gpu((size_t)draft_vocab_size * sizeof(float));
        launch_quantize_bf16_to_fp8_rowwise(d_fold_w, d_fold_w_fp8, d_fold_w_sc, draft_vocab_size, markov_rank, stream);
    }

    // Allocate draft KV caches for max_dspark_slots
    for (int i = 0; i < num_layers; ++i) {
        kv_cap[i] = layers[i].is_local ? (sliding_window + block_size + 16) : max_seq_len;
        size_t sz = (size_t)max_dspark_slots * kv_cap[i] * num_kv_heads * head_dim * sizeof(__nv_bfloat16);
        d_k_cache[i] = (__nv_bfloat16*)alloc_gpu(sz);
        d_v_cache[i] = (__nv_bfloat16*)alloc_gpu(sz);
    }

    // Allocate workspace
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    d_ctx_mix = (__nv_bfloat16*)alloc_gpu((size_t)max_ctx_chunk * hidden_size * sizeof(__nv_bfloat16));
    d_ctx_k   = (__nv_bfloat16*)alloc_gpu((size_t)max_ctx_chunk * kv_dim * sizeof(__nv_bfloat16));
    d_ctx_v   = (__nv_bfloat16*)alloc_gpu((size_t)max_ctx_chunk * kv_dim * sizeof(__nv_bfloat16));

    d_x        = (__nv_bfloat16*)alloc_gpu((size_t)block_size * hidden_size * sizeof(__nv_bfloat16));
    d_res      = (__nv_bfloat16*)alloc_gpu((size_t)block_size * hidden_size * sizeof(__nv_bfloat16));
    d_q        = (__nv_bfloat16*)alloc_gpu((size_t)block_size * q_dim * sizeof(__nv_bfloat16));
    d_k        = (__nv_bfloat16*)alloc_gpu((size_t)block_size * kv_dim * sizeof(__nv_bfloat16));
    d_v        = (__nv_bfloat16*)alloc_gpu((size_t)block_size * kv_dim * sizeof(__nv_bfloat16));
    d_attn_out = (__nv_bfloat16*)alloc_gpu((size_t)block_size * q_dim * sizeof(__nv_bfloat16));
    d_proj_out = (__nv_bfloat16*)alloc_gpu((size_t)block_size * hidden_size * sizeof(__nv_bfloat16));
    d_mlp_g    = (__nv_bfloat16*)alloc_gpu((size_t)block_size * inter_size * sizeof(__nv_bfloat16));
    d_mlp_u    = (__nv_bfloat16*)alloc_gpu((size_t)block_size * inter_size * sizeof(__nv_bfloat16));
    d_f_rnn    = (__nv_bfloat16*)alloc_gpu((size_t)hidden_size * sizeof(__nv_bfloat16));
    d_base_logits = (__nv_bfloat16*)alloc_gpu((size_t)(block_size - 1) * draft_vocab_size * sizeof(__nv_bfloat16));
    d_rnn_in   = (__nv_bfloat16*)alloc_gpu((size_t)(2 * markov_rank + 2 * hidden_size) * sizeof(__nv_bfloat16));
    d_rnn_raw  = (float*)alloc_gpu((size_t)3 * markov_rank * sizeof(float));
    d_rnn_state  = (__nv_bfloat16*)alloc_gpu((size_t)markov_rank * sizeof(__nv_bfloat16));
    d_rnn_latent = (__nv_bfloat16*)alloc_gpu((size_t)markov_rank * sizeof(__nv_bfloat16));
    d_markov_bias = (float*)alloc_gpu((size_t)draft_vocab_size * sizeof(float));
    d_draft_tok = (int32_t*)alloc_gpu(8 * sizeof(int32_t));
    d_anchor_tok = (int32_t*)alloc_gpu(sizeof(int32_t));
    d_anchor_pos = (int32_t*)alloc_gpu(sizeof(int32_t));

    CHECK_CUDA(cudaStreamSynchronize(stream));
    loaded = true;
    auto t1 = std::chrono::steady_clock::now();
    fprintf(stderr, "[warpgrid] Loaded DSpark drafter (FP8 W8A16, draft_vocab=%d, slots=%d) in %.2f s\n",
            draft_vocab_size, max_dspark_slots, std::chrono::duration<double>(t1 - t0).count());
}

static bool is_ascii_bpe_token(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 33 && c <= 126) {
            ++i;
        } else if (c == 0xC4 && i + 1 < s.size()) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if (c1 == 0xA0 || c1 == 0x8A || c1 == 0x89 || c1 == 0x8D) {
                i += 2;
            } else {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

static bool is_pure_digits_token(const std::string& s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

static std::string parse_json_token_str(const std::string& content, size_t& p) {
    size_t n = content.size();
    std::string tok;
    tok.reserve(32);
    while (p < n && content[p] != '"') {
        if (content[p] == '\\' && p + 1 < n) {
            char esc = content[p + 1];
            if (esc == 'u' && p + 6 <= n) {
                unsigned int cp = 0;
                for (int k = 0; k < 4; ++k) {
                    char h = content[p + 2 + k];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned int)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned int)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned int)(h - 'A' + 10);
                }
                if (cp == 0x0120) { tok.push_back((char)0xC4); tok.push_back((char)0xA0); }
                else if (cp == 0x010A) { tok.push_back((char)0xC4); tok.push_back((char)0x8A); }
                else if (cp == 0x0109) { tok.push_back((char)0xC4); tok.push_back((char)0x89); }
                else if (cp == 0x010D) { tok.push_back((char)0xC4); tok.push_back((char)0x8D); }
                else if (cp >= 33 && cp <= 126) { tok.push_back((char)cp); }
                else { tok.push_back((char)0xFF); }
                p += 6;
                continue;
            }
            tok.push_back(esc);
            p += 2;
            continue;
        }
        tok.push_back(content[p++]);
    }
    if (p < n && content[p] == '"') ++p;
    return tok;
}

std::vector<int32_t> build_hot_draft_vocab_map(
    int vocab_size, int hot_size,
    const std::string& tokenizer_json_path,
    int special_start)
{
    if (hot_size <= 0 || hot_size >= vocab_size) return {};
    int n_special = (vocab_size > special_start) ? (vocab_size - special_start) : 0;
    if (n_special >= hot_size) n_special = 0;

    if (!tokenizer_json_path.empty()) {
        std::ifstream tf(tokenizer_json_path, std::ios::binary);
        if (tf) {
            std::string content((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            std::unordered_map<std::string, int> use_cnt;
            size_t mpos = content.find("\"merges\"");
            if (mpos != std::string::npos) {
                size_t arr = content.find('[', mpos + 8);
                if (arr != std::string::npos) {
                    use_cnt.reserve(262144);
                    size_t p = arr + 1;
                    size_t n = content.size();
                    int depth = 1;
                    while (p < n && depth > 0) {
                        char ch = content[p];
                        if (ch == '[') { ++depth; ++p; }
                        else if (ch == ']') { --depth; ++p; }
                        else if (ch == '"') {
                            ++p;
                            std::string s = parse_json_token_str(content, p);
                            size_t sp = s.find(' ');
                            if (sp != std::string::npos && depth == 1) {
                                use_cnt[s.substr(0, sp)]++;
                                use_cnt[s.substr(sp + 1)]++;
                            } else {
                                use_cnt[std::move(s)]++;
                            }
                        } else {
                            ++p;
                        }
                    }
                }
            }
            size_t vpos = content.find("\"vocab\"");
            if (vpos != std::string::npos) {
                size_t brace = content.find('{', vpos + 7);
                if (brace != std::string::npos) {
                    std::vector<std::tuple<int, int, int, int32_t>> scored;
                    scored.reserve((size_t)vocab_size);
                    for (int tid = special_start; tid < special_start + n_special; ++tid) {
                        scored.emplace_back(0, 0, 0, tid);
                    }
                    size_t p = brace + 1;
                    size_t n = content.size();
                    while (p < n) {
                        while (p < n && (content[p] == ' ' || content[p] == '\n' || content[p] == '\r' || content[p] == '\t' || content[p] == ',')) ++p;
                        if (p >= n || content[p] == '}') break;
                        if (content[p] != '"') { ++p; continue; }
                        ++p;
                        std::string tok = parse_json_token_str(content, p);
                        while (p < n && content[p] != ':') ++p;
                        if (p < n && content[p] == ':') ++p;
                        while (p < n && (content[p] == ' ' || content[p] == '\t')) ++p;
                        int32_t tid = 0;
                        bool has_num = false;
                        while (p < n && content[p] >= '0' && content[p] <= '9') {
                            tid = tid * 10 + (content[p++] - '0');
                            has_num = true;
                        }
                        if (!has_num || tid < 0 || tid >= special_start) continue;
                        auto it = use_cnt.find(tok);
                        int uc = (it != use_cnt.end()) ? it->second : 0;
                        if (tid < 10000) {
                            scored.emplace_back(1, 0, 0, tid);
                        } else if (is_pure_digits_token(tok)) {
                            scored.emplace_back(2, (int)tok.size(), 0, tid);
                        } else if (tid >= 149860 && is_ascii_bpe_token(tok)) {
                            scored.emplace_back(3, 0, 0, tid);
                        } else if (is_ascii_bpe_token(tok)) {
                            scored.emplace_back(4, -uc, (int)tok.size(), tid);
                        } else {
                            scored.emplace_back(5, -uc, 0, tid);
                        }
                    }
                    if ((int)scored.size() >= hot_size) {
                        std::nth_element(scored.begin(), scored.begin() + hot_size, scored.end());
                        scored.resize((size_t)hot_size);
                        std::vector<int32_t> h_map;
                        h_map.reserve((size_t)hot_size);
                        for (const auto& e : scored) h_map.push_back(std::get<3>(e));
                        std::sort(h_map.begin(), h_map.end());
                        return h_map;
                    }
                }
            }
        }
    }

    int n_bpe = hot_size - n_special;
    std::vector<int32_t> h_map;
    h_map.reserve((size_t)hot_size);
    for (int i = 0; i < n_bpe; ++i) h_map.push_back(i);
    for (int i = special_start; i < special_start + n_special; ++i) h_map.push_back(i);
    return h_map;
}

void DSparkDrafter::load_dflash2(
    const std::string& df2_dir,
    const __nv_bfloat16* embed_w, const __nv_bfloat16* embed_norm_w, const __nv_bfloat16* unembed_w,
    cublasHandle_t shared_cublas, cudaStream_t shared_stream,
    int max_ctx_chunk, const std::string& draft_vocab_file, int n_dspark_slots,
    const std::string& tokenizer_json_path,
    const SafetensorsFile* target_st,
    bool low_mem)
{
    auto t0 = std::chrono::steady_clock::now();
    target_embed_w = embed_w;
    target_embed_norm_w = embed_norm_w;
    target_unembed_w = unembed_w;
    cublas = shared_cublas;
    stream = shared_stream;
    max_dspark_slots = n_dspark_slots;

    st.open_dir(df2_dir);
    std::vector<uint8_t> scratch;

    auto qfp8 = [&](const __nv_bfloat16* src, uint8_t*& dst_w, float*& dst_s, int N, int K) {
        dst_w = (uint8_t*)alloc_gpu((size_t)N * K);
        dst_s = (float*)alloc_gpu((size_t)N * sizeof(float));
        launch_quantize_bf16_to_fp8_rowwise(src, dst_w, dst_s, N, K, stream);
    };
    auto qfp4 = [&](const __nv_bfloat16* src, uint8_t*& dst_w, uint8_t*& dst_s, int N, int K) {
        dst_w = (uint8_t*)alloc_gpu((size_t)N * (size_t)(K >> 1));
        dst_s = (uint8_t*)alloc_gpu((size_t)N * (size_t)(K >> 4));
        launch_quantize_bf16_to_nvfp4(src, dst_w, dst_s, N, K, stream);
    };
    int cuda_dev = 0;
    int cc_major = 0;
    CHECK_CUDA(cudaGetDevice(&cuda_dev));
    CHECK_CUDA(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev));
    const bool has_blackwell_tc = (cc_major >= 10);
    if (!has_blackwell_tc) use_nvfp4 = false;

    auto qmxfp8 = [&](const __nv_bfloat16* src, uint8_t*& dst_w, uint8_t*& dst_s, int N, int K) {
        dst_w = (uint8_t*)alloc_gpu((size_t)N * (size_t)K);
        dst_s = (uint8_t*)alloc_gpu((size_t)N * (size_t)(K >> 5));
        launch_quantize_bf16_to_mxfp8(src, dst_w, dst_s, N, N, K, stream);
    };

    df2_fc = (__nv_bfloat16*)st.load_to_gpu("fc.weight", scratch);
    qfp8(df2_fc, df2_fc_fp8, df2_fc_sc, hidden_size, 4 * hidden_size);
    if (use_nvfp4) qfp4(df2_fc, df2_fc_fp4, df2_fc_fp4_sc, hidden_size, 4 * hidden_size);
    df2_hidden_norm = (__nv_bfloat16*)st.load_to_gpu("hidden_norm.weight", scratch);
    df2_final_norm = (__nv_bfloat16*)st.load_to_gpu("norm.weight", scratch);
    df2_sel_hproj = (__nv_bfloat16*)st.load_to_gpu("candidate_selector.hidden_projection.weight", scratch);
    df2_sel_pred_cb = (__nv_bfloat16*)st.load_to_gpu("candidate_selector.predecessor_codebook", scratch);
    df2_sel_succ_cb = (__nv_bfloat16*)st.load_to_gpu("candidate_selector.successor_codebook", scratch);

    int q_dim = df2_heads * df2_head_dim;
    int kv_dim = df2_kv_heads * df2_head_dim;
    df2_layers.resize(df2_num_layers);
    for (int i = 0; i < df2_num_layers; ++i) {
        auto& lw = df2_layers[i];
        std::string p = "layers." + std::to_string(i) + ".";
        lw.input_ln = (__nv_bfloat16*)st.load_to_gpu(p + "input_layernorm.weight", scratch);
        lw.post_ln = (__nv_bfloat16*)st.load_to_gpu(p + "post_attention_layernorm.weight", scratch);
        lw.q_norm = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.q_norm.weight", scratch);
        lw.k_norm = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.k_norm.weight", scratch);
        lw.attn_conv_base = (__nv_bfloat16*)st.load_to_gpu(p + "attention_conv.base_kernel", scratch);
        lw.attn_conv_proj = (__nv_bfloat16*)st.load_to_gpu(p + "attention_conv.kernel_projection.weight", scratch);
        lw.mlp_conv_base = (__nv_bfloat16*)st.load_to_gpu(p + "mlp_conv.base_kernel", scratch);
        lw.mlp_conv_proj = (__nv_bfloat16*)st.load_to_gpu(p + "mlp_conv.kernel_projection.weight", scratch);
        auto load_qfp8_maybe_drop_bf16 = [&](const std::string& name, __nv_bfloat16*& dst_bf16,
                                             uint8_t*& dst_fp8, float*& dst_sc,
                                             uint8_t*& dst_fp4, uint8_t*& dst_fp4_sc,
                                             uint8_t*& dst_mx, uint8_t*& dst_mx_sc,
                                             bool do_mxfp8, int N, int K) {
            if (low_mem) {
                st.load_to_host(name, scratch);
                __nv_bfloat16* tmp_w = nullptr;
                CHECK_CUDA(cudaMalloc(&tmp_w, scratch.size()));
                CHECK_CUDA(cudaMemcpy(tmp_w, scratch.data(), scratch.size(), cudaMemcpyHostToDevice));
                qfp8(tmp_w, dst_fp8, dst_sc, N, K);
                if (use_nvfp4) qfp4(tmp_w, dst_fp4, dst_fp4_sc, N, K);
                if (do_mxfp8) qmxfp8(tmp_w, dst_mx, dst_mx_sc, N, K);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                cudaFree(tmp_w);
                dst_bf16 = nullptr;
            } else {
                dst_bf16 = (__nv_bfloat16*)st.load_to_gpu(name, scratch);
                qfp8(dst_bf16, dst_fp8, dst_sc, N, K);
                if (use_nvfp4) qfp4(dst_bf16, dst_fp4, dst_fp4_sc, N, K);
                if (do_mxfp8) qmxfp8(dst_bf16, dst_mx, dst_mx_sc, N, K);
            }
        };

        const bool do_mxfp8 = has_blackwell_tc && !use_nvfp4 &&
            (hidden_size % 128) == 0 && (q_dim % 128) == 0 && (kv_dim % 128) == 0 && (df2_inter % 128) == 0;
        lw.k_proj = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.k_proj.weight", scratch);
        lw.v_proj = (__nv_bfloat16*)st.load_to_gpu(p + "self_attn.v_proj.weight", scratch);
        qfp8(lw.k_proj, lw.k_fp8, lw.k_sc, kv_dim, hidden_size);
        qfp8(lw.v_proj, lw.v_fp8, lw.v_sc, kv_dim, hidden_size);
        if (use_nvfp4) {
            qfp4(lw.k_proj, lw.k_fp4, lw.k_fp4_sc, kv_dim, hidden_size);
            qfp4(lw.v_proj, lw.v_fp4, lw.v_fp4_sc, kv_dim, hidden_size);
        }
        if (do_mxfp8) {
            qmxfp8(lw.k_proj, lw.k_mxfp8, lw.k_mxfp8_sc, kv_dim, hidden_size);
            qmxfp8(lw.v_proj, lw.v_mxfp8, lw.v_mxfp8_sc, kv_dim, hidden_size);
        }
        load_qfp8_maybe_drop_bf16(p + "self_attn.q_proj.weight", lw.q_proj, lw.q_fp8, lw.q_sc, lw.q_fp4, lw.q_fp4_sc, lw.q_mxfp8, lw.q_mxfp8_sc, do_mxfp8, q_dim, hidden_size);
        load_qfp8_maybe_drop_bf16(p + "self_attn.o_proj.weight", lw.o_proj, lw.o_fp8, lw.o_sc, lw.o_fp4, lw.o_fp4_sc, lw.o_mxfp8, lw.o_mxfp8_sc, do_mxfp8, hidden_size, q_dim);
        load_qfp8_maybe_drop_bf16(p + "mlp.gate_proj.weight", lw.gate_proj, lw.gate_fp8, lw.gate_sc, lw.gate_fp4, lw.gate_fp4_sc, lw.gate_mxfp8, lw.gate_mxfp8_sc, do_mxfp8, df2_inter, hidden_size);
        load_qfp8_maybe_drop_bf16(p + "mlp.up_proj.weight", lw.up_proj, lw.up_fp8, lw.up_sc, lw.up_fp4, lw.up_fp4_sc, lw.up_mxfp8, lw.up_mxfp8_sc, do_mxfp8, df2_inter, hidden_size);
        load_qfp8_maybe_drop_bf16(p + "mlp.down_proj.weight", lw.down_proj, lw.down_fp8, lw.down_sc, lw.down_fp4, lw.down_fp4_sc, lw.down_mxfp8, lw.down_mxfp8_sc, do_mxfp8, hidden_size, df2_inter);
    }

    auto build_pruned_from_map = [&](const std::vector<int32_t>& h_map) -> const __nv_bfloat16* {
        draft_vocab_size = (int)h_map.size();
        size_t nbytes = h_map.size() * sizeof(int32_t);
        for (int r = 0; r < draft_vocab_size; ++r) {
            if (h_map[r] < 0 || h_map[r] >= vocab_size) {
                throw std::runtime_error("DFlash2 draft vocab ID out of range: " + std::to_string(h_map[r]));
            }
        }
        d_draft_to_target = (int32_t*)alloc_gpu(nbytes);
        CHECK_CUDA(cudaMemcpy(d_draft_to_target, h_map.data(), nbytes, cudaMemcpyHostToDevice));
        size_t pruned_bytes = (size_t)draft_vocab_size * hidden_size * sizeof(__nv_bfloat16);
        __nv_bfloat16* tmp_pruned = nullptr;
        if (low_mem) {
            CHECK_CUDA(cudaMalloc(&tmp_pruned, pruned_bytes));
        } else {
            tmp_pruned = (__nv_bfloat16*)alloc_gpu(pruned_bytes);
            d_pruned_unembed = tmp_pruned;
        }
        if (target_unembed_w != nullptr) {
            launch_gather_bf16(target_unembed_w, d_draft_to_target, tmp_pruned, draft_vocab_size, hidden_size, stream);
        } else if (target_st != nullptr) {
            std::vector<uint8_t> h_pruned(pruned_bytes);
            const size_t row_bytes = (size_t)hidden_size * sizeof(__nv_bfloat16);
            const uint8_t* mapped = target_st->tensor_ptr("model.llm.unembed.weight");
            for (int r = 0; r < draft_vocab_size; ++r) {
                size_t src_off = (size_t)h_map[r] * row_bytes;
                if (mapped != nullptr) {
                    std::memcpy(h_pruned.data() + (size_t)r * row_bytes, mapped + src_off, row_bytes);
                } else {
                    target_st->read_slice("model.llm.unembed.weight", src_off, h_pruned.data() + (size_t)r * row_bytes, row_bytes);
                }
            }
            CHECK_CUDA(cudaMemcpy(tmp_pruned, h_pruned.data(), pruned_bytes, cudaMemcpyHostToDevice));
        } else {
            throw std::runtime_error("DFlash2 requires either target_unembed_w or target_st");
        }
        return tmp_pruned;
    };

    const __nv_bfloat16* draft_unembed_src = target_unembed_w;
    bool free_tmp_pruned = false;
    if (!draft_vocab_file.empty()) {
        std::ifstream vf(draft_vocab_file, std::ios::binary | std::ios::ate);
        if (!vf) throw std::runtime_error("Cannot open draft vocab file: " + draft_vocab_file);
        size_t nbytes = (size_t)vf.tellg();
        if (nbytes == 0 || (nbytes % sizeof(int32_t)) != 0) {
            throw std::runtime_error("Invalid draft vocab file size (must be non-empty multiple of 4 bytes): " + draft_vocab_file);
        }
        vf.seekg(0);
        std::vector<int32_t> h_map(nbytes / sizeof(int32_t));
        vf.read(reinterpret_cast<char*>(h_map.data()), (std::streamsize)nbytes);
        draft_unembed_src = build_pruned_from_map(h_map);
        free_tmp_pruned = low_mem;
    } else {
        int hot_vocab = default_dflash2_hot_vocab_size(vocab_size);
        if (const char* env_hot = std::getenv("WARPGRID_DFLASH2_HOT_VOCAB")) {
            hot_vocab = std::atoi(env_hot);
        }
        std::vector<int32_t> h_map = build_hot_draft_vocab_map(vocab_size, hot_vocab, tokenizer_json_path);
        if (!h_map.empty()) {
            draft_unembed_src = build_pruned_from_map(h_map);
            free_tmp_pruned = low_mem;
        } else if (target_unembed_w != nullptr) {
            draft_vocab_size = vocab_size;
            d_pruned_unembed = const_cast<__nv_bfloat16*>(target_unembed_w);
            d_draft_to_target = nullptr;
        } else {
            std::vector<int32_t> all_ids((size_t)vocab_size);
            for (int r = 0; r < vocab_size; ++r) all_ids[r] = r;
            draft_unembed_src = build_pruned_from_map(all_ids);
            free_tmp_pruned = low_mem;
        }
    }
    qfp8(draft_unembed_src, d_pruned_unembed_fp8, d_pruned_unembed_sc, draft_vocab_size, hidden_size);
    if (use_nvfp4) {
        qfp4(draft_unembed_src, d_pruned_unembed_fp4, d_pruned_unembed_fp4_sc, draft_vocab_size, hidden_size);
    } else if (has_blackwell_tc && (hidden_size % 128) == 0 && (q_dim % 128) == 0 && (kv_dim % 128) == 0 && (df2_inter % 128) == 0) {
        CHECK_CUBLAS(cublasLtCreate(&cublas_lt));
        CHECK_CUBLAS(cublasLtMatmulDescCreate(&df2_mxfp8_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(df2_mxfp8_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(df2_mxfp8_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(df2_mxfp8_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(df2_mxfp8_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
        df2_lt_ws_bytes = 16ULL * 1024 * 1024;
        df2_lt_ws = alloc_gpu(df2_lt_ws_bytes);
        int max_m_pad = ((std::max(1, max_dspark_slots) * df2_block + 127) / 128) * 128;
        int max_k = std::max({hidden_size, q_dim, df2_inter});
        df2_x_mxfp8 = (uint8_t*)alloc_gpu((size_t)max_m_pad * (size_t)max_k);
        df2_x_mxfp8_sc = (uint8_t*)alloc_gpu((size_t)max_m_pad * (size_t)(max_k >> 5));
        CHECK_CUDA(cudaMemsetAsync(df2_x_mxfp8_sc, 127, (size_t)max_m_pad * (size_t)(max_k >> 5), stream));
        if ((draft_vocab_size % 128) == 0) {
            qmxfp8(draft_unembed_src, d_pruned_unembed_mxfp8, d_pruned_unembed_mxfp8_sc, draft_vocab_size, hidden_size);
        }
        df2_mxfp8_ready = true;
    }
    if (free_tmp_pruned) {
        CHECK_CUDA(cudaStreamSynchronize(stream));
        cudaFree(const_cast<__nv_bfloat16*>(draft_unembed_src));
        d_pruned_unembed = nullptr;
    }

    df2_kv_cap = df2_window + df2_block + 16;
    const char* env_df2_fp8 = getenv("WARPGRID_DF2_KV_FP8");
    bool enable_df2_fp8 = (env_df2_fp8 == nullptr) ? true : (atoi(env_df2_fp8) != 0);
    df2_kv_fp8 = use_nvfp4 && enable_df2_fp8 && df2_head_dim == 128 && df2_heads == df2_kv_heads * 4;
    for (int i = 0; i < df2_num_layers; ++i) {
        if (df2_kv_fp8) {
            size_t sz_fp8 = (size_t)max_dspark_slots * df2_kv_cap * kv_dim;
            size_t sz_sc = (size_t)max_dspark_slots * df2_kv_cap * df2_kv_heads * sizeof(float);
            df2_k_cache_fp8[i] = (uint8_t*)alloc_gpu(sz_fp8);
            df2_v_cache_fp8[i] = (uint8_t*)alloc_gpu(sz_fp8);
            df2_k_sc[i] = (float*)alloc_gpu(sz_sc);
            df2_v_sc[i] = (float*)alloc_gpu(sz_sc);
        } else {
            size_t sz = (size_t)max_dspark_slots * df2_kv_cap * kv_dim * sizeof(__nv_bfloat16);
            df2_k_cache[i] = (__nv_bfloat16*)alloc_gpu(sz);
            df2_v_cache[i] = (__nv_bfloat16*)alloc_gpu(sz);
        }
    }

    int ctx_cap = std::max(max_ctx_chunk, df2_window);
    df2_ctx_cat = (__nv_bfloat16*)alloc_gpu((size_t)ctx_cap * 4 * hidden_size * sizeof(__nv_bfloat16));
    df2_ctx_fc = (__nv_bfloat16*)alloc_gpu((size_t)ctx_cap * hidden_size * sizeof(__nv_bfloat16));
    df2_ctx_norm = (__nv_bfloat16*)alloc_gpu((size_t)ctx_cap * hidden_size * sizeof(__nv_bfloat16));
    df2_ctx_k = (__nv_bfloat16*)alloc_gpu((size_t)ctx_cap * kv_dim * sizeof(__nv_bfloat16));
    df2_ctx_v = (__nv_bfloat16*)alloc_gpu((size_t)ctx_cap * kv_dim * sizeof(__nv_bfloat16));

    df2_max_batch = std::max(1, max_dspark_slots);
    int max_blk_toks = ((df2_max_batch * df2_block + 15) / 16) * 16;
    int max_nd_toks = ((df2_max_batch * (df2_block - 1) + 15) / 16) * 16;
    int dyn_dim = 4 * (hidden_size / df2_group_size);
    df2_res = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * hidden_size * sizeof(__nv_bfloat16));
    df2_mask_res = (__nv_bfloat16*)alloc_gpu((size_t)max_nd_toks * hidden_size * sizeof(__nv_bfloat16));
    df2_x = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * hidden_size * sizeof(__nv_bfloat16));
    df2_xc = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * hidden_size * sizeof(__nv_bfloat16));
    df2_dyn = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * dyn_dim * sizeof(__nv_bfloat16));
    df2_q = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * q_dim * sizeof(__nv_bfloat16));
    df2_k = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * kv_dim * sizeof(__nv_bfloat16));
    df2_v = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * kv_dim * sizeof(__nv_bfloat16));
    df2_attn_out = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * q_dim * sizeof(__nv_bfloat16));
    df2_attn_split = (float*)alloc_gpu((size_t)std::max(1, max_dspark_slots) * df2_block * df2_heads * 6 * 130 * sizeof(float));
    df2_proj_out = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * hidden_size * sizeof(__nv_bfloat16));
    df2_mlp_g = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * df2_inter * sizeof(__nv_bfloat16));
    df2_mlp_u = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * df2_inter * sizeof(__nv_bfloat16));
    df2_h_sel = (__nv_bfloat16*)alloc_gpu((size_t)max_blk_toks * df2_sel_rank * sizeof(__nv_bfloat16));
    df2_logits = (float*)alloc_gpu((size_t)max_nd_toks * draft_vocab_size * sizeof(float));
    df2_top_v = (float*)alloc_gpu((size_t)max_blk_toks * 16 * sizeof(float));
    df2_top_i = (int32_t*)alloc_gpu((size_t)max_blk_toks * 16 * sizeof(int32_t));
    d_draft_tok = (int32_t*)alloc_gpu((size_t)df2_max_batch * 8 * sizeof(int32_t));
    d_df2_sel_params = (DFlash2SelectParams*)alloc_gpu((size_t)df2_max_batch * sizeof(DFlash2SelectParams));
    d_df2_q_out = (DraftTokenDist*)alloc_gpu((size_t)max_nd_toks * sizeof(DraftTokenDist));
    d_anchor_tok = (int32_t*)alloc_gpu(sizeof(int32_t));
    d_anchor_pos = (int32_t*)alloc_gpu(sizeof(int32_t));
    d_batch_anchor_tok = (int32_t*)alloc_gpu((size_t)df2_max_batch * sizeof(int32_t));
    d_batch_anchor_pos = (int32_t*)alloc_gpu((size_t)df2_max_batch * sizeof(int32_t));
    d_batch_slot_ids = (int32_t*)alloc_gpu((size_t)df2_max_batch * sizeof(int32_t));
    d_ctx_src_idx = (int32_t*)alloc_gpu((size_t)max_blk_toks * sizeof(int32_t));
    d_ctx_dst_slot = (int32_t*)alloc_gpu((size_t)max_blk_toks * sizeof(int32_t));
    d_ctx_dst_pos = (int32_t*)alloc_gpu((size_t)max_blk_toks * sizeof(int32_t));

    CHECK_CUDA(cudaStreamSynchronize(stream));
    df2_mode = true;
    loaded = true;
    auto t1 = std::chrono::steady_clock::now();
    fprintf(stderr, "[warpgrid] Loaded DFlash2 drafter (%d layers, %s, draft_vocab=%d, SWA=%d, slots=%d) in %.2f s\n",
            df2_num_layers, use_nvfp4 ? "NVFP4 W4A16" : "FP8 W8A16", draft_vocab_size, df2_window, max_dspark_slots,
            std::chrono::duration<double>(t1 - t0).count());
}

void DSparkDrafter::store_dflash2_context_kv(
    const __nv_bfloat16* aux_states, int aux_stride, int T, int start_pos, int slot_id)
{
    int D = hidden_size;
    if (T > df2_window) {
        int skip = T - df2_window;
        aux_states += (int64_t)skip * D;
        start_pos += skip;
        T = df2_window;
    }
    int kv_dim = df2_kv_heads * df2_head_dim;
    launch_dflash2_concat_taps(aux_states, aux_stride, df2_ctx_cat, T, D, stream);
    if (use_nvfp4 && df2_fc_fp4 && T <= 8) {
        launch_nvfp4_w4a16_gemm(df2_ctx_cat, df2_fc_fp4, df2_fc_fp4_sc, df2_ctx_fc, nullptr, T, D, 4 * D, stream);
    } else if (T <= 8) {
        launch_fp8_small_gemm(df2_ctx_cat, df2_fc_fp8, df2_fc_sc, df2_ctx_fc, nullptr, T, D, 4 * D, stream);
    } else {
        linear_bf16(df2_ctx_cat, df2_fc, df2_ctx_fc, T, D, 4 * D);
    }
    launch_rmsnorm(df2_ctx_fc, df2_hidden_norm, df2_ctx_norm, T, D, df2_eps, stream);

    for (int i = 0; i < df2_num_layers; ++i) {
        const auto& lw = df2_layers[i];
        int64_t slot_off = (int64_t)slot_id * df2_kv_cap * kv_dim;
        if (use_nvfp4 && lw.k_fp4 && T <= 8) {
            launch_nvfp4_w4a16_gemm(df2_ctx_norm, lw.k_fp4, lw.k_fp4_sc, df2_ctx_k, nullptr, T, kv_dim, D, stream);
            launch_nvfp4_w4a16_gemm(df2_ctx_norm, lw.v_fp4, lw.v_fp4_sc, df2_ctx_v, nullptr, T, kv_dim, D, stream);
        } else if (T <= 8) {
            launch_fp8_small_gemm(df2_ctx_norm, lw.k_fp8, lw.k_sc, df2_ctx_k, nullptr, T, kv_dim, D, stream);
            launch_fp8_small_gemm(df2_ctx_norm, lw.v_fp8, lw.v_sc, df2_ctx_v, nullptr, T, kv_dim, D, stream);
        } else {
            linear_bf16(df2_ctx_norm, lw.k_proj, df2_ctx_k, T, kv_dim, D);
            linear_bf16(df2_ctx_norm, lw.v_proj, df2_ctx_v, T, kv_dim, D);
        }
        qk_norm_rope_kernel<<<dim3(df2_kv_heads, T), df2_head_dim / 2, 0, stream>>>(
            df2_ctx_k, lw.k_norm, start_pos, nullptr, T, df2_kv_heads, df2_head_dim, df2_rope_theta, df2_eps);
        if (df2_kv_fp8) {
            int64_t slot_sc_off = (int64_t)slot_id * df2_kv_cap * df2_kv_heads;
            draft_write_kv_fp8_kernel<<<dim3(df2_kv_heads, T), 32, 0, stream>>>(
                df2_ctx_k, df2_ctx_v,
                df2_k_cache_fp8[i] + slot_off, df2_v_cache_fp8[i] + slot_off,
                df2_k_sc[i] + slot_sc_off, df2_v_sc[i] + slot_sc_off,
                start_pos, T, df2_kv_cap, df2_kv_heads);
        } else {
            draft_write_kv_kernel<<<dim3((kv_dim + 255) / 256, T), 256, 0, stream>>>(
                df2_ctx_k, df2_ctx_v, df2_k_cache[i] + slot_off, df2_v_cache[i] + slot_off,
                start_pos, nullptr, T, df2_kv_cap, true, kv_dim);
        }
    }
}

void DSparkDrafter::store_dflash2_context_kv_batch(
    const __nv_bfloat16* aux_states, int aux_stride,
    const int32_t* h_counts, const int32_t* h_start_pos,
    const int32_t* h_slot_ids, const int32_t* h_aux_offsets, int B)
{
    if (!df2_mode || B <= 0) return;
    int cap_t = df2_max_batch * df2_block;
    std::vector<int32_t> h_src, h_slot, h_pos;
    h_src.reserve((size_t)cap_t);
    h_slot.reserve((size_t)cap_t);
    h_pos.reserve((size_t)cap_t);
    int total_T = 0;
    for (int b = 0; b < B; ++b) {
        int cnt = h_counts[b];
        if (cnt <= 0 || h_slot_ids[b] >= max_dspark_slots) continue;
        if (total_T + cnt > cap_t) {
            for (int k = 0; k < B; ++k) {
                if (h_counts[k] > 0 && h_slot_ids[k] < max_dspark_slots) {
                    store_dflash2_context_kv(
                        aux_states + (int64_t)h_aux_offsets[k] * hidden_size,
                        aux_stride, h_counts[k], h_start_pos[k], h_slot_ids[k]);
                }
            }
            return;
        }
        for (int j = 0; j < cnt; ++j) {
            h_src.push_back(h_aux_offsets[b] + j);
            h_slot.push_back(h_slot_ids[b]);
            h_pos.push_back(h_start_pos[b] + j);
            ++total_T;
        }
    }
    if (total_T <= 0) return;
    int D = hidden_size;
    int kv_dim = df2_kv_heads * df2_head_dim;
    CHECK_CUDA(cudaMemcpyAsync(d_ctx_src_idx, h_src.data(), (size_t)total_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_ctx_dst_slot, h_slot.data(), (size_t)total_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_ctx_dst_pos, h_pos.data(), (size_t)total_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    dflash2_concat_taps_gather_kernel<<<dim3((4 * D + 255) / 256, total_T), 256, 0, stream>>>(
        aux_states, aux_stride, d_ctx_src_idx, df2_ctx_cat, total_T, D);
    if (use_nvfp4 && df2_fc_fp4) {
        if (total_T >= 32) {
            launch_nvfp4_w4a4_gemm(df2_ctx_cat, df2_fc_fp4, df2_fc_fp4_sc, df2_ctx_fc, nullptr, total_T, D, 4 * D, stream);
        } else {
            launch_nvfp4_w4a16_gemm(df2_ctx_cat, df2_fc_fp4, df2_fc_fp4_sc, df2_ctx_fc, nullptr, total_T, D, 4 * D, stream);
        }
    } else if (total_T <= 8) {
        launch_fp8_small_gemm(df2_ctx_cat, df2_fc_fp8, df2_fc_sc, df2_ctx_fc, nullptr, total_T, D, 4 * D, stream);
    } else {
        linear_bf16(df2_ctx_cat, df2_fc, df2_ctx_fc, total_T, D, 4 * D);
    }
    launch_rmsnorm(df2_ctx_fc, df2_hidden_norm, df2_ctx_norm, total_T, D, df2_eps, stream);

    for (int i = 0; i < df2_num_layers; ++i) {
        const auto& lw = df2_layers[i];
        if (use_nvfp4 && lw.k_fp4) {
            if (total_T >= 32) {
                launch_nvfp4_w4a4_gemm(df2_ctx_norm, lw.k_fp4, lw.k_fp4_sc, df2_ctx_k, nullptr, total_T, kv_dim, D, stream);
                launch_nvfp4_w4a4_gemm(df2_ctx_norm, lw.v_fp4, lw.v_fp4_sc, df2_ctx_v, nullptr, total_T, kv_dim, D, stream);
            } else {
                launch_nvfp4_w4a16_gemm(df2_ctx_norm, lw.k_fp4, lw.k_fp4_sc, df2_ctx_k, nullptr, total_T, kv_dim, D, stream);
                launch_nvfp4_w4a16_gemm(df2_ctx_norm, lw.v_fp4, lw.v_fp4_sc, df2_ctx_v, nullptr, total_T, kv_dim, D, stream);
            }
        } else if (total_T <= 8) {
            launch_fp8_small_gemm(df2_ctx_norm, lw.k_fp8, lw.k_sc, df2_ctx_k, nullptr, total_T, kv_dim, D, stream);
            launch_fp8_small_gemm(df2_ctx_norm, lw.v_fp8, lw.v_sc, df2_ctx_v, nullptr, total_T, kv_dim, D, stream);
        } else {
            linear_bf16(df2_ctx_norm, lw.k_proj, df2_ctx_k, total_T, kv_dim, D);
            linear_bf16(df2_ctx_norm, lw.v_proj, df2_ctx_v, total_T, kv_dim, D);
        }
        qk_norm_rope_scatter_kernel<<<dim3(df2_kv_heads, total_T), df2_head_dim / 2, 0, stream>>>(
            df2_ctx_k, lw.k_norm, d_ctx_dst_pos, total_T, df2_kv_heads, df2_head_dim, df2_rope_theta, df2_eps);
        if (df2_kv_fp8) {
            draft_write_kv_scatter_fp8_kernel<<<dim3(df2_kv_heads, total_T), 32, 0, stream>>>(
                df2_ctx_k, df2_ctx_v,
                df2_k_cache_fp8[i], df2_v_cache_fp8[i],
                df2_k_sc[i], df2_v_sc[i],
                d_ctx_dst_slot, d_ctx_dst_pos, total_T, df2_kv_cap, df2_kv_heads);
        } else {
            draft_write_kv_scatter_kernel<<<dim3((kv_dim + 255) / 256, total_T), 256, 0, stream>>>(
                df2_ctx_k, df2_ctx_v, df2_k_cache[i], df2_v_cache[i],
                d_ctx_dst_slot, d_ctx_dst_pos, total_T, df2_kv_cap, kv_dim);
        }
    }
}

void DSparkDrafter::draft_dflash2_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q)
{
    int nd = std::max(1, std::min(df2_block - 1, num_draft));
    DFlash2SelectParams sp{};
    if (sel_params) {
        sp = *sel_params;
    } else {
        sp.inv_temp = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.softcap = softcap;
    }
    CHECK_CUDA(cudaMemcpyAsync(d_anchor_tok, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_anchor_pos, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_df2_sel_params, &sp, sizeof(DFlash2SelectParams), cudaMemcpyHostToDevice, stream));

    auto run_body = [&]() {
        int B = nd + 1;
        int D = hidden_size;
        int q_dim = df2_heads * df2_head_dim;
        int kv_dim = df2_kv_heads * df2_head_dim;
        int dyn_dim = 4 * (D / df2_group_size);

        dflash2_embed_block_kernel<<<B, 256, 0, stream>>>(
            d_anchor_tok, df2_mask_id, target_embed_w, target_embed_norm_w, df2_res, B, D, df2_eps);

        for (int i = 0; i < df2_num_layers; ++i) {
            const auto& lw = df2_layers[i];
            int64_t slot_off = (int64_t)slot_id * df2_kv_cap * kv_dim;

            launch_rmsnorm(df2_res, lw.input_ln, df2_x, B, D, df2_eps, stream);
            linear_bf16(df2_x, lw.attn_conv_proj, df2_dyn, B, dyn_dim, D);
            launch_dflash2_grouped_dyn_conv(df2_x, lw.attn_conv_base, df2_dyn, df2_xc, B, D, df2_group_size, 0, stream);

            if (use_nvfp4 && lw.q_fp4) {
                launch_nvfp4_w4a16_gemm(df2_xc, lw.q_fp4, lw.q_fp4_sc, df2_q, nullptr, B, q_dim, D, stream);
                launch_nvfp4_w4a16_gemm(df2_xc, lw.k_fp4, lw.k_fp4_sc, df2_k, nullptr, B, kv_dim, D, stream);
                launch_nvfp4_w4a16_gemm(df2_xc, lw.v_fp4, lw.v_fp4_sc, df2_v, nullptr, B, kv_dim, D, stream);
            } else {
                launch_fp8_small_gemm(df2_xc, lw.q_fp8, lw.q_sc, df2_q, nullptr, B, q_dim, D, stream);
                launch_fp8_small_gemm(df2_xc, lw.k_fp8, lw.k_sc, df2_k, nullptr, B, kv_dim, D, stream);
                launch_fp8_small_gemm(df2_xc, lw.v_fp8, lw.v_sc, df2_v, nullptr, B, kv_dim, D, stream);
            }

            qk_norm_rope_kernel<<<dim3(df2_heads, B), df2_head_dim / 2, 0, stream>>>(
                df2_q, lw.q_norm, 0, d_anchor_pos, B, df2_heads, df2_head_dim, df2_rope_theta, df2_eps);
            qk_norm_rope_kernel<<<dim3(df2_kv_heads, B), df2_head_dim / 2, 0, stream>>>(
                df2_k, lw.k_norm, 0, d_anchor_pos, B, df2_kv_heads, df2_head_dim, df2_rope_theta, df2_eps);

            if (df2_kv_fp8) {
                int64_t slot_sc_off = (int64_t)slot_id * df2_kv_cap * df2_kv_heads;
                launch_dflash2_block_attn_fp8_tc(
                    df2_q, df2_k, df2_v,
                    df2_k_cache_fp8[i] + slot_off, df2_v_cache_fp8[i] + slot_off,
                    df2_k_sc[i] + slot_sc_off, df2_v_sc[i] + slot_sc_off,
                    df2_attn_out, 0, nullptr, d_anchor_pos,
                    B, 1, df2_kv_cap, df2_window, df2_heads, df2_kv_heads, df2_head_dim,
                    df2_attn_split, stream);
            } else if (df2_head_dim == 128 && df2_heads == df2_kv_heads * 4 && B <= 8) {
                launch_dflash2_block_attn_bf16_tc(
                    df2_q, df2_k, df2_v,
                    df2_k_cache[i] + slot_off, df2_v_cache[i] + slot_off,
                    df2_attn_out, 0, nullptr, d_anchor_pos,
                    B, 1, df2_kv_cap, df2_window, df2_heads, df2_kv_heads, df2_head_dim,
                    df2_attn_split, stream);
            } else {
                launch_dflash2_block_attn(
                    df2_q, df2_k, df2_v, df2_k_cache[i] + slot_off, df2_v_cache[i] + slot_off, df2_attn_out,
                    0, d_anchor_pos, B, df2_kv_cap, df2_window, df2_heads, df2_kv_heads, df2_head_dim, stream,
                    df2_attn_split);
            }

            if (use_nvfp4 && lw.o_fp4) {
                launch_nvfp4_w4a16_gemm(df2_attn_out, lw.o_fp4, lw.o_fp4_sc, df2_proj_out, nullptr, B, D, q_dim, stream);
            } else {
                launch_fp8_small_gemm(df2_attn_out, lw.o_fp8, lw.o_sc, df2_proj_out, nullptr, B, D, q_dim, stream);
            }
            launch_dflash2_grouped_dyn_conv(df2_proj_out, lw.attn_conv_base + 2 * D, df2_dyn, df2_xc, B, D, df2_group_size, 1, stream);

            add_rmsnorm_kernel<<<B, 256, 0, stream>>>(df2_xc, df2_res, lw.post_ln, df2_x, B, D, df2_eps);
            linear_bf16(df2_x, lw.mlp_conv_proj, df2_dyn, B, dyn_dim, D);
            launch_dflash2_grouped_dyn_conv(df2_x, lw.mlp_conv_base, df2_dyn, df2_xc, B, D, df2_group_size, 0, stream);

            if (use_nvfp4 && lw.gate_fp4) {
                launch_nvfp4_w4a16_gemm(df2_xc, lw.gate_fp4, lw.gate_fp4_sc, df2_mlp_g, nullptr, B, df2_inter, D, stream);
                launch_nvfp4_w4a16_gemm(df2_xc, lw.up_fp4, lw.up_fp4_sc, df2_mlp_u, nullptr, B, df2_inter, D, stream);
                silu_mul_kernel<<<(B * df2_inter + 255) / 256, 256, 0, stream>>>(df2_mlp_g, df2_mlp_u, B * df2_inter);
                launch_nvfp4_w4a16_gemm(df2_mlp_g, lw.down_fp4, lw.down_fp4_sc, df2_proj_out, nullptr, B, D, df2_inter, stream);
            } else {
                launch_fp8_small_gemm(df2_xc, lw.gate_fp8, lw.gate_sc, df2_mlp_g, nullptr, B, df2_inter, D, stream);
                launch_fp8_small_gemm(df2_xc, lw.up_fp8, lw.up_sc, df2_mlp_u, nullptr, B, df2_inter, D, stream);
                silu_mul_kernel<<<(B * df2_inter + 255) / 256, 256, 0, stream>>>(df2_mlp_g, df2_mlp_u, B * df2_inter);
                launch_fp8_small_gemm(df2_mlp_g, lw.down_fp8, lw.down_sc, df2_proj_out, nullptr, B, D, df2_inter, stream);
            }

            launch_dflash2_grouped_dyn_conv(df2_proj_out, lw.mlp_conv_base + 2 * D, df2_dyn, df2_xc, B, D, df2_group_size, 1, stream);
            launch_add_bf16(df2_res, df2_xc, df2_res, B * D, stream);
        }

        launch_rmsnorm(df2_res + D, df2_final_norm, df2_x, nd, D, df2_eps, stream);
        if (use_nvfp4 && d_pruned_unembed_fp4) {
            launch_nvfp4_w4a16_gemm(df2_x, d_pruned_unembed_fp4, d_pruned_unembed_fp4_sc, nullptr, df2_logits, nd, draft_vocab_size, D, stream);
        } else {
            launch_fp8_small_gemm(df2_x, d_pruned_unembed_fp8, d_pruned_unembed_sc, nullptr, df2_logits, nd, draft_vocab_size, D, stream);
        }
        linear_bf16(df2_x, df2_sel_hproj, df2_h_sel, nd, df2_sel_rank, D);
        launch_dflash2_topk16(df2_logits, df2_top_v, df2_top_i, d_draft_to_target, nd, draft_vocab_size, stream);
        launch_dflash2_select_path(d_anchor_tok, df2_top_v, df2_top_i, df2_h_sel, df2_sel_pred_cb, df2_sel_succ_cb, d_draft_tok, nd, df2_sel_rank, stream, d_df2_sel_params, d_df2_q_out);
    };

    if (use_cuda_graph && slot_id >= 0 && slot_id < kMaxDFlash2Slots && nd >= 1 && nd <= 7) {
        if (!draft_graph_execs[slot_id][nd]) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            run_body();
            CHECK_CUDA(cudaStreamEndCapture(stream, &draft_graphs[slot_id][nd]));
            CHECK_CUDA(cudaGraphInstantiate(&draft_graph_execs[slot_id][nd], draft_graphs[slot_id][nd], nullptr, nullptr, 0));
        }
        CHECK_CUDA(cudaGraphLaunch(draft_graph_execs[slot_id][nd], stream));
    } else {
        run_body();
    }
    CHECK_CUDA(cudaMemcpyAsync(h_out_drafts, d_draft_tok, (size_t)nd * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    if (h_out_q) {
        CHECK_CUDA(cudaMemcpyAsync(h_out_q, d_df2_q_out, (size_t)nd * sizeof(DraftTokenDist), cudaMemcpyDeviceToHost, stream));
    }
    last_df2_q_stride = nd;
    CHECK_CUDA(cudaStreamSynchronize(stream));
}

void DSparkDrafter::draft_dflash2_tokens_batch(
    const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
    const int32_t* h_slot_ids, int B_seq, int num_draft,
    int32_t* h_out_drafts,
    const DFlash2SelectParams* h_sel_params,
    DraftTokenDist* h_out_q)
{
    if (B_seq <= 0) return;
    if (B_seq == 1 || !df2_mode || B_seq > df2_max_batch) {
        for (int b = 0; b < B_seq; ++b) {
            draft_dflash2_tokens(
                h_anchor_toks[b], h_anchor_pos[b], num_draft,
                h_out_drafts + (size_t)b * num_draft, h_slot_ids[b],
                h_sel_params ? (h_sel_params + b) : nullptr,
                h_out_q ? (h_out_q + (size_t)b * num_draft) : nullptr);
        }
        return;
    }

    int nd = std::max(1, std::min(df2_block - 1, num_draft));
    int blk = nd + 1;
    int total_B = B_seq * blk;
    int total_nd = B_seq * nd;
    int D = hidden_size;
    int q_dim = df2_heads * df2_head_dim;
    int kv_dim = df2_kv_heads * df2_head_dim;
    int dyn_dim = 4 * (D / df2_group_size);

    std::vector<DFlash2SelectParams> sp_vec((size_t)B_seq);
    for (int b = 0; b < B_seq; ++b) {
        if (h_sel_params) {
            sp_vec[(size_t)b] = h_sel_params[b];
        } else {
            sp_vec[(size_t)b] = {};
            sp_vec[(size_t)b].top_p = 1.0f;
            sp_vec[(size_t)b].softcap = softcap;
        }
    }

    CHECK_CUDA(cudaMemcpyAsync(d_batch_anchor_tok, h_anchor_toks, (size_t)B_seq * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_anchor_pos, h_anchor_pos, (size_t)B_seq * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_slot_ids, h_slot_ids, (size_t)B_seq * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_df2_sel_params, sp_vec.data(), (size_t)B_seq * sizeof(DFlash2SelectParams), cudaMemcpyHostToDevice, stream));

    auto run_batch_body = [&]() {
        auto linear_fp8_chunked = [&](const __nv_bfloat16* X, const uint8_t* W_fp8, const float* W_sc,
                                      __nv_bfloat16* Y, int M, int N, int K) {
            for (int off = 0; off < M; off += 8) {
                int ch = std::min(8, M - off);
                launch_fp8_small_gemm(X + (int64_t)off * K, W_fp8, W_sc,
                                      Y + (int64_t)off * N, nullptr, ch, N, K, stream);
            }
        };
        dflash2_embed_block_batch_kernel<<<dim3(blk, B_seq), 256, 0, stream>>>(
            d_batch_anchor_tok, df2_mask_id, target_embed_w, target_embed_norm_w, df2_res, blk, B_seq, D, df2_eps);

        for (int i = 0; i < df2_num_layers; ++i) {
            const auto& lw = df2_layers[i];
            launch_rmsnorm(df2_res, lw.input_ln, df2_x, total_B, D, df2_eps, stream);
            linear_bf16(df2_x, lw.attn_conv_proj, df2_dyn, total_B, dyn_dim, D);
            dflash2_grouped_dyn_conv_batch_kernel<<<dim3((D + 255) / 256, blk, B_seq), 256, 0, stream>>>(
                df2_x, lw.attn_conv_base, df2_dyn, df2_xc, blk, B_seq, D, df2_group_size, 0);

            if (use_nvfp4 && lw.q_fp4) {
                launch_nvfp4_w4a4_gemm(df2_xc, lw.q_fp4, lw.q_fp4_sc, df2_q, nullptr, total_B, q_dim, D, stream);
                launch_nvfp4_w4a4_gemm(df2_xc, lw.k_fp4, lw.k_fp4_sc, df2_k, nullptr, total_B, kv_dim, D, stream);
                launch_nvfp4_w4a4_gemm(df2_xc, lw.v_fp4, lw.v_fp4_sc, df2_v, nullptr, total_B, kv_dim, D, stream);
            } else if (df2_mxfp8_ready && total_B >= 16 && lw.q_mxfp8 &&
                       linear_mxfp8_bf16(df2_xc, lw.q_mxfp8, lw.q_mxfp8_sc, df2_q, total_B, q_dim, D, false)) {
                if (!linear_mxfp8_bf16(df2_xc, lw.k_mxfp8, lw.k_mxfp8_sc, df2_k, total_B, kv_dim, D, true)) {
                    linear_bf16(df2_xc, lw.k_proj, df2_k, total_B, kv_dim, D);
                }
                if (!linear_mxfp8_bf16(df2_xc, lw.v_mxfp8, lw.v_mxfp8_sc, df2_v, total_B, kv_dim, D, true)) {
                    linear_bf16(df2_xc, lw.v_proj, df2_v, total_B, kv_dim, D);
                }
            } else if (lw.q_proj != nullptr) {
                linear_bf16(df2_xc, lw.q_proj, df2_q, total_B, q_dim, D);
                linear_bf16(df2_xc, lw.k_proj, df2_k, total_B, kv_dim, D);
                linear_bf16(df2_xc, lw.v_proj, df2_v, total_B, kv_dim, D);
            } else {
                linear_fp8_chunked(df2_xc, lw.q_fp8, lw.q_sc, df2_q, total_B, q_dim, D);
                linear_bf16(df2_xc, lw.k_proj, df2_k, total_B, kv_dim, D);
                linear_bf16(df2_xc, lw.v_proj, df2_v, total_B, kv_dim, D);
            }

            qk_norm_rope_batch_kernel<<<dim3(df2_heads, blk, B_seq), df2_head_dim / 2, 0, stream>>>(
                df2_q, lw.q_norm, d_batch_anchor_pos, blk, B_seq, df2_heads, df2_head_dim, df2_rope_theta, df2_eps);
            qk_norm_rope_batch_kernel<<<dim3(df2_kv_heads, blk, B_seq), df2_head_dim / 2, 0, stream>>>(
                df2_k, lw.k_norm, d_batch_anchor_pos, blk, B_seq, df2_kv_heads, df2_head_dim, df2_rope_theta, df2_eps);

            if (df2_kv_fp8 && df2_head_dim == 128 && df2_heads == df2_kv_heads * 4 && blk <= 8) {
                launch_dflash2_block_attn_fp8_tc(
                    df2_q, df2_k, df2_v,
                    df2_k_cache_fp8[i], df2_v_cache_fp8[i],
                    df2_k_sc[i], df2_v_sc[i],
                    df2_attn_out, 0, d_batch_slot_ids, d_batch_anchor_pos,
                    blk, B_seq, df2_kv_cap, df2_window, df2_heads, df2_kv_heads, df2_head_dim,
                    df2_attn_split, stream);
            } else if (df2_head_dim == 128 && df2_heads == df2_kv_heads * 4 && blk <= 8) {
                launch_dflash2_block_attn_bf16_tc(
                    df2_q, df2_k, df2_v,
                    df2_k_cache[i], df2_v_cache[i],
                    df2_attn_out, 0, d_batch_slot_ids, d_batch_anchor_pos,
                    blk, B_seq, df2_kv_cap, df2_window, df2_heads, df2_kv_heads, df2_head_dim,
                    df2_attn_split, stream);
            } else {
                dflash2_block_attn_batch_kernel<<<dim3(df2_heads, blk, B_seq), 128, 0, stream>>>(
                    df2_q, df2_k, df2_v, df2_k_cache[i], df2_v_cache[i], df2_attn_out,
                    d_batch_slot_ids, d_batch_anchor_pos, blk, B_seq, df2_kv_cap, df2_window,
                    df2_heads, df2_kv_heads, df2_head_dim);
            }

            if (use_nvfp4 && lw.o_fp4) {
                launch_nvfp4_w4a4_gemm(df2_attn_out, lw.o_fp4, lw.o_fp4_sc, df2_proj_out, nullptr, total_B, D, q_dim, stream);
            } else if (!(df2_mxfp8_ready && total_B >= 16 && lw.o_mxfp8 &&
                         linear_mxfp8_bf16(df2_attn_out, lw.o_mxfp8, lw.o_mxfp8_sc, df2_proj_out, total_B, D, q_dim, false))) {
                if (lw.o_proj != nullptr) {
                    linear_bf16(df2_attn_out, lw.o_proj, df2_proj_out, total_B, D, q_dim);
                } else {
                    linear_fp8_chunked(df2_attn_out, lw.o_fp8, lw.o_sc, df2_proj_out, total_B, D, q_dim);
                }
            }
            dflash2_grouped_dyn_conv_batch_kernel<<<dim3((D + 255) / 256, blk, B_seq), 256, 0, stream>>>(
                df2_proj_out, lw.attn_conv_base + 2 * D, df2_dyn, df2_xc, blk, B_seq, D, df2_group_size, 1);

            add_rmsnorm_kernel<<<total_B, 256, 0, stream>>>(df2_xc, df2_res, lw.post_ln, df2_x, total_B, D, df2_eps);
            linear_bf16(df2_x, lw.mlp_conv_proj, df2_dyn, total_B, dyn_dim, D);
            dflash2_grouped_dyn_conv_batch_kernel<<<dim3((D + 255) / 256, blk, B_seq), 256, 0, stream>>>(
                df2_x, lw.mlp_conv_base, df2_dyn, df2_xc, blk, B_seq, D, df2_group_size, 0);

            if (use_nvfp4 && lw.gate_fp4) {
                launch_nvfp4_w4a4_gemm(df2_xc, lw.gate_fp4, lw.gate_fp4_sc, df2_mlp_g, nullptr, total_B, df2_inter, D, stream);
                launch_nvfp4_w4a4_gemm(df2_xc, lw.up_fp4, lw.up_fp4_sc, df2_mlp_u, nullptr, total_B, df2_inter, D, stream);
                silu_mul_kernel<<<(total_B * df2_inter + 255) / 256, 256, 0, stream>>>(df2_mlp_g, df2_mlp_u, total_B * df2_inter);
                launch_nvfp4_w4a4_gemm(df2_mlp_g, lw.down_fp4, lw.down_fp4_sc, df2_proj_out, nullptr, total_B, D, df2_inter, stream);
            } else if (df2_mxfp8_ready && total_B >= 16 && lw.gate_mxfp8 &&
                       linear_mxfp8_bf16(df2_xc, lw.gate_mxfp8, lw.gate_mxfp8_sc, df2_mlp_g, total_B, df2_inter, D, false)) {
                if (!linear_mxfp8_bf16(df2_xc, lw.up_mxfp8, lw.up_mxfp8_sc, df2_mlp_u, total_B, df2_inter, D, true)) {
                    if (lw.up_proj != nullptr) {
                        linear_bf16(df2_xc, lw.up_proj, df2_mlp_u, total_B, df2_inter, D);
                    } else {
                        linear_fp8_chunked(df2_xc, lw.up_fp8, lw.up_sc, df2_mlp_u, total_B, df2_inter, D);
                    }
                }
                silu_mul_kernel<<<(total_B * df2_inter + 255) / 256, 256, 0, stream>>>(df2_mlp_g, df2_mlp_u, total_B * df2_inter);
                if (!linear_mxfp8_bf16(df2_mlp_g, lw.down_mxfp8, lw.down_mxfp8_sc, df2_proj_out, total_B, D, df2_inter, false)) {
                    if (lw.down_proj != nullptr) {
                        linear_bf16(df2_mlp_g, lw.down_proj, df2_proj_out, total_B, D, df2_inter);
                    } else {
                        linear_fp8_chunked(df2_mlp_g, lw.down_fp8, lw.down_sc, df2_proj_out, total_B, D, df2_inter);
                    }
                }
            } else if (lw.gate_proj != nullptr) {
                linear_bf16(df2_xc, lw.gate_proj, df2_mlp_g, total_B, df2_inter, D);
                linear_bf16(df2_xc, lw.up_proj, df2_mlp_u, total_B, df2_inter, D);
                silu_mul_kernel<<<(total_B * df2_inter + 255) / 256, 256, 0, stream>>>(df2_mlp_g, df2_mlp_u, total_B * df2_inter);
                linear_bf16(df2_mlp_g, lw.down_proj, df2_proj_out, total_B, D, df2_inter);
            } else {
                linear_fp8_chunked(df2_xc, lw.gate_fp8, lw.gate_sc, df2_mlp_g, total_B, df2_inter, D);
                linear_fp8_chunked(df2_xc, lw.up_fp8, lw.up_sc, df2_mlp_u, total_B, df2_inter, D);
                silu_mul_kernel<<<(total_B * df2_inter + 255) / 256, 256, 0, stream>>>(df2_mlp_g, df2_mlp_u, total_B * df2_inter);
                linear_fp8_chunked(df2_mlp_g, lw.down_fp8, lw.down_sc, df2_proj_out, total_B, D, df2_inter);
            }

            dflash2_grouped_dyn_conv_batch_kernel<<<dim3((D + 255) / 256, blk, B_seq), 256, 0, stream>>>(
                df2_proj_out, lw.mlp_conv_base + 2 * D, df2_dyn, df2_xc, blk, B_seq, D, df2_group_size, 1);
            launch_add_bf16(df2_res, df2_xc, df2_res, total_B * D, stream);
        }

        dflash2_extract_mask_hidden_batch_kernel<<<dim3((D + 255) / 256, total_nd), 256, 0, stream>>>(
            df2_res, df2_mask_res, B_seq, nd, D);
        launch_rmsnorm(df2_mask_res, df2_final_norm, df2_x, total_nd, D, df2_eps, stream);
        bool df2_logits_bf16 = false;
        __nv_bfloat16* df2_logits_b = reinterpret_cast<__nv_bfloat16*>(df2_logits);
        if (use_nvfp4 && d_pruned_unembed_fp4) {
            launch_nvfp4_w4a4_gemm(df2_x, d_pruned_unembed_fp4, d_pruned_unembed_fp4_sc, df2_logits_b, nullptr, total_nd, draft_vocab_size, D, stream);
            df2_logits_bf16 = true;
        } else if (df2_mxfp8_ready && d_pruned_unembed_mxfp8 && total_nd >= 16 &&
                   linear_mxfp8_bf16(df2_x, d_pruned_unembed_mxfp8, d_pruned_unembed_mxfp8_sc, df2_logits_b, total_nd, draft_vocab_size, D, false)) {
            df2_logits_bf16 = true;
        } else if (d_pruned_unembed_fp8 && (total_nd <= 16 || d_pruned_unembed == nullptr)) {
            for (int off = 0; off < total_nd; off += 8) {
                int ch = std::min(8, total_nd - off);
                launch_fp8_small_gemm(df2_x + (int64_t)off * D, d_pruned_unembed_fp8, d_pruned_unembed_sc,
                                      df2_logits_b + (int64_t)off * draft_vocab_size, nullptr, ch, draft_vocab_size, D, stream);
            }
            df2_logits_bf16 = true;
        } else if (target_unembed_bf16x && d_draft_to_target == nullptr && draft_vocab_size == vocab_size && (D % 32) == 0) {
            launch_bf16x_lm_head(df2_x, target_unembed_bf16x, df2_logits, total_nd, draft_vocab_size, D, 0.0f, stream);
        } else {
            linear_bf16_to_fp32(df2_x, d_pruned_unembed, df2_logits, total_nd, draft_vocab_size, D);
        }
        linear_bf16(df2_x, df2_sel_hproj, df2_h_sel, total_nd, df2_sel_rank, D);
        if (df2_logits_bf16) {
            launch_dflash2_topk16_bf16(reinterpret_cast<__nv_bfloat16*>(df2_logits), df2_top_v, df2_top_i, d_draft_to_target, total_nd, draft_vocab_size, stream);
        } else {
            launch_dflash2_topk16(df2_logits, df2_top_v, df2_top_i, d_draft_to_target, total_nd, draft_vocab_size, stream);
        }
        dflash2_select_path_batch_kernel<<<B_seq, 256, 0, stream>>>(
            d_batch_anchor_tok, df2_top_v, df2_top_i, df2_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
            d_draft_tok, B_seq, nd, df2_sel_rank, d_df2_sel_params, d_df2_q_out);
    };

    if (use_cuda_graph && B_seq >= 2 && B_seq <= kMaxDFlash2Slots && nd >= 1 && nd <= 7) {
        if (!batch_draft_graph_execs[B_seq][nd]) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_batch_body();
            CHECK_CUDA(cudaStreamEndCapture(stream, &batch_draft_graphs[B_seq][nd]));
            CHECK_CUDA(cudaGraphInstantiate(&batch_draft_graph_execs[B_seq][nd], batch_draft_graphs[B_seq][nd], nullptr, nullptr, 0));
        }
        CHECK_CUDA(cudaGraphLaunch(batch_draft_graph_execs[B_seq][nd], stream));
    } else {
        run_batch_body();
    }

    CHECK_CUDA(cudaMemcpyAsync(h_out_drafts, d_draft_tok, (size_t)total_nd * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    if (h_out_q) {
        CHECK_CUDA(cudaMemcpyAsync(h_out_q, d_df2_q_out, (size_t)total_nd * sizeof(DraftTokenDist), cudaMemcpyDeviceToHost, stream));
    }
    last_df2_q_stride = nd;
    CHECK_CUDA(cudaStreamSynchronize(stream));
}

void DSparkDrafter::store_context_kv(
    const __nv_bfloat16* aux_states, int aux_stride, int T, int start_pos, int slot_id)
{
    if (df2_mode) {
        store_dflash2_context_kv(aux_states, aux_stride, T, start_pos, slot_id);
        return;
    }
    int kv_dim = num_kv_heads * head_dim;
    for (int i = 0; i < num_layers; ++i) {
        const auto& lw = layers[i];
        int64_t slot_off = (int64_t)slot_id * kv_cap[i] * kv_dim;
        dflare_mix_rmsnorm_kernel<<<T, 256, 0, stream>>>(
            aux_states, aux_stride, d_fuse_alpha + i * 4, lw.dflare_norm,
            d_ctx_mix, T, hidden_size, rms_norm_eps);
        linear_bf16(d_ctx_mix, lw.k_proj_ctx, d_ctx_k, T, kv_dim, hidden_size);
        linear_bf16(d_ctx_mix, lw.v_proj_ctx, d_ctx_v, T, kv_dim, hidden_size);
        qk_norm_rope_kernel<<<dim3(num_kv_heads, T), head_dim / 2, 0, stream>>>(
            d_ctx_k, lw.k_norm_ctx, start_pos, nullptr, T, num_kv_heads, head_dim, rope_theta, rms_norm_eps);
        draft_write_kv_kernel<<<dim3((kv_dim + 255) / 256, T), 256, 0, stream>>>(
            d_ctx_k, d_ctx_v, d_k_cache[i] + slot_off, d_v_cache[i] + slot_off,
            start_pos, nullptr, T, kv_cap[i], lw.is_local, kv_dim);
    }
}

void DSparkDrafter::draft_tokens(
    int32_t anchor_tok, int anchor_pos,
    const __nv_bfloat16* last_aux, int aux_stride,
    int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params,
    DraftTokenDist* h_out_q)
{
    if (df2_mode) {
        draft_dflash2_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
        return;
    }
    CHECK_CUDA(cudaMemcpyAsync(d_anchor_tok, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_anchor_pos, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    auto run_body = [&]() {
        int B = block_size; // 8
        int q_dim = num_heads * head_dim;
        int kv_dim = num_kv_heads * head_dim;

        // 1. Embed [anchor_tok, mask, mask, ..., mask] -> d_res[8, 2304]
        embed_draft_block_kernel<<<B, 256, 0, stream>>>(
            d_anchor_tok, target_embed_w, target_embed_norm_w, d_mask_embed,
            d_res, B, hidden_size, rms_norm_eps);

        // 2. Run 3 draft transformer layers
        for (int i = 0; i < num_layers; ++i) {
            const auto& lw = layers[i];
            int64_t slot_off = (int64_t)slot_id * kv_cap[i] * kv_dim;
            if (i == 0) {
                launch_rmsnorm(d_res, lw.input_ln, d_x, B, hidden_size, rms_norm_eps, stream);
            } else {
                add_rmsnorm_kernel<<<B, 256, 0, stream>>>(d_proj_out, d_res, lw.input_ln, d_x, B, hidden_size, rms_norm_eps);
            }
            launch_fp8_small_gemm(d_x, lw.q_fp8, lw.q_sc, d_q, nullptr, B, q_dim, hidden_size, stream);
            launch_fp8_small_gemm(d_x, lw.k_fp8, lw.k_sc, d_k, nullptr, B, kv_dim, hidden_size, stream);
            launch_fp8_small_gemm(d_x, lw.v_fp8, lw.v_sc, d_v, nullptr, B, kv_dim, hidden_size, stream);
            qk_norm_rope_kernel<<<dim3(num_heads, B), head_dim / 2, 0, stream>>>(
                d_q, lw.q_norm, 0, d_anchor_pos, B, num_heads, head_dim, rope_theta, rms_norm_eps);
            qk_norm_rope_kernel<<<dim3(num_kv_heads, B), head_dim / 2, 0, stream>>>(
                d_k, lw.k_norm, 0, d_anchor_pos, B, num_kv_heads, head_dim, rope_theta, rms_norm_eps);
            draft_write_kv_kernel<<<dim3((kv_dim + 255) / 256, B), 256, 0, stream>>>(
                d_k, d_v, d_k_cache[i] + slot_off, d_v_cache[i] + slot_off,
                0, d_anchor_pos, B, kv_cap[i], lw.is_local, kv_dim);

            draft_block_attn_kernel<<<dim3(num_heads, B), 128, 0, stream>>>(
                d_q, d_k_cache[i] + slot_off, d_v_cache[i] + slot_off, d_attn_out,
                0, d_anchor_pos, B, kv_cap[i], lw.is_local, sliding_window,
                num_heads, num_kv_heads, head_dim);
            launch_fp8_small_gemm(d_attn_out, lw.o_fp8, lw.o_sc, d_proj_out, nullptr, B, hidden_size, q_dim, stream);

            add_rmsnorm_kernel<<<B, 256, 0, stream>>>(d_proj_out, d_res, lw.post_attn_ln, d_x, B, hidden_size, rms_norm_eps);
            launch_fp8_small_gemm(d_x, lw.gate_fp8, lw.gate_sc, d_mlp_g, nullptr, B, inter_size, hidden_size, stream);
            launch_fp8_small_gemm(d_x, lw.up_fp8, lw.up_sc, d_mlp_u, nullptr, B, inter_size, hidden_size, stream);
            silu_mul_kernel<<<(B * inter_size + 255) / 256, 256, 0, stream>>>(d_mlp_g, d_mlp_u, B * inter_size);
            launch_fp8_small_gemm(d_mlp_g, lw.down_fp8, lw.down_sc, d_proj_out, nullptr, B, hidden_size, inter_size, stream);
        }
        // Final norm -> d_x[8, 2304]
        add_rmsnorm_kernel<<<B, 256, 0, stream>>>(d_proj_out, d_res, d_final_norm, d_x, B, hidden_size, rms_norm_eps);

        // 3. Base logits for draft steps 1..num_draft in ONE FP8 W8A16 GEMM (pruned draft vocab!)
        launch_fp8_small_gemm(d_x + hidden_size, d_pruned_unembed_fp8, d_pruned_unembed_sc, d_base_logits, nullptr, num_draft, draft_vocab_size, hidden_size, stream);

        // 4. Compute f_rnn from last_aux (row 3 of fuse_alpha)
        dflare_mix_rmsnorm_kernel<<<1, 256, 0, stream>>>(
            last_aux, aux_stride, d_fuse_alpha + 3 * 4, d_markov_dflare_norm,
            d_f_rnn, 1, hidden_size, rms_norm_eps);

        // 5. Recurrent Markov head for s = 0..num_draft-1 (zero host sync inside loop!)
        CHECK_CUDA(cudaMemsetAsync(d_rnn_state, 0, markov_rank * sizeof(__nv_bfloat16), stream));
        int rnn_in_dim = 2 * markov_rank + 2 * hidden_size;

        for (int s = 0; s < num_draft; ++s) {
            const int32_t* prev_ptr = (s == 0) ? d_anchor_tok : (d_draft_tok + s - 1);
            assemble_markov_in_dev_kernel<<<(rnn_in_dim + 255) / 256, 256, 0, stream>>>(
                d_rnn_state, d_markov_w1, prev_ptr,
                d_x + (int64_t)(s + 1) * hidden_size, d_f_rnn,
                d_rnn_in, markov_rank, hidden_size);
            linear_bf16_to_fp32(d_rnn_in, d_rnn_proj_w, d_rnn_raw, 1, 3 * markov_rank, rnn_in_dim);
            markov_gate_kernel<<<1, markov_rank, 0, stream>>>(
                d_rnn_raw, d_rnn_proj_b, d_rnn_state, d_rnn_latent, markov_rank);
            launch_fp8_small_gemm(d_rnn_latent, d_fold_w_fp8, d_fold_w_sc, nullptr, d_markov_bias, 1, draft_vocab_size, markov_rank, stream);
            markov_argmax_kernel<<<1, 1024, 0, stream>>>(
                d_base_logits + (int64_t)s * draft_vocab_size, d_fold_b, d_markov_bias,
                d_draft_to_target, d_draft_tok + s, draft_vocab_size);
        }
    };

    if (use_cuda_graph && slot_id >= 0 && slot_id < 8 && num_draft >= 1 && num_draft <= 7) {
        if (!draft_graph_execs[slot_id][num_draft]) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            run_body();
            CHECK_CUDA(cudaStreamEndCapture(stream, &draft_graphs[slot_id][num_draft]));
            CHECK_CUDA(cudaGraphInstantiate(&draft_graph_execs[slot_id][num_draft], draft_graphs[slot_id][num_draft], nullptr, nullptr, 0));
        }
        CHECK_CUDA(cudaGraphLaunch(draft_graph_execs[slot_id][num_draft], stream));
    } else {
        run_body();
    }
    CHECK_CUDA(cudaMemcpyAsync(h_out_drafts, d_draft_tok, num_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
}

void DSparkDrafter::alloc_df2_snapshots(int num_snaps, int num_vram_snaps) {
    if (!df2_mode || num_snaps <= 0 || df2_kv_cap <= 0) return;
    if (num_vram_snaps < 0 || num_vram_snaps > num_snaps) num_vram_snaps = num_snaps;
    const int host_snaps = num_snaps - num_vram_snaps;
    int kv_dim = df2_kv_heads * df2_head_dim;
    const size_t kAlign = 256;
    auto round_up = [&](size_t b) { return (b + kAlign - 1) & ~(kAlign - 1); };
    const size_t one_kv = df2_kv_fp8 ? (size_t)df2_kv_cap * kv_dim
                                     : (size_t)df2_kv_cap * kv_dim * sizeof(__nv_bfloat16);
    const size_t one_sc = df2_kv_fp8 ? (size_t)df2_kv_cap * df2_kv_heads * sizeof(float) : 0;
    if (host_snaps > 0) {
        size_t host_bytes = (size_t)df2_num_layers *
            (2 * round_up((size_t)host_snaps * one_kv) + 2 * round_up((size_t)host_snaps * one_sc));
        if (cudaHostAlloc(&df2_snap_host_arena, host_bytes, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            df2_snap_host_arena = nullptr;
            num_snaps = num_vram_snaps;  // host tier unavailable: snapshot ids >= this are skipped
        }
    }
    const bool reuse_vram = (num_vram_snaps > 0 && df2_snaps_in_vram == num_vram_snaps &&
                             (df2_kv_fp8 ? (df2_k_snap_fp8[0] != nullptr) : (df2_k_snap[0] != nullptr)));
    df2_num_snapshots = num_snaps;
    df2_snaps_in_vram = num_vram_snaps;
    size_t host_off = 0;
    auto carve = [&](size_t bytes) -> void* {
        if (!df2_snap_host_arena || bytes == 0) return nullptr;
        void* p = static_cast<uint8_t*>(df2_snap_host_arena) + host_off;
        host_off += round_up(bytes);
        return p;
    };
    for (int i = 0; i < df2_num_layers; ++i) {
        if (df2_kv_fp8) {
            if (!reuse_vram) {
                size_t sz_fp8 = (size_t)num_vram_snaps * one_kv;
                size_t sz_sc = (size_t)num_vram_snaps * one_sc;
                df2_k_snap_fp8[i] = (uint8_t*)alloc_gpu(sz_fp8);
                df2_v_snap_fp8[i] = (uint8_t*)alloc_gpu(sz_fp8);
                df2_k_sc_snap[i] = (float*)alloc_gpu(sz_sc);
                df2_v_sc_snap[i] = (float*)alloc_gpu(sz_sc);
            }
            df2_k_snap_fp8_h[i] = (uint8_t*)carve((size_t)host_snaps * one_kv);
            df2_v_snap_fp8_h[i] = (uint8_t*)carve((size_t)host_snaps * one_kv);
            df2_k_sc_snap_h[i] = (float*)carve((size_t)host_snaps * one_sc);
            df2_v_sc_snap_h[i] = (float*)carve((size_t)host_snaps * one_sc);
        } else {
            if (!reuse_vram) {
                size_t sz = (size_t)num_vram_snaps * one_kv;
                df2_k_snap[i] = (__nv_bfloat16*)alloc_gpu(sz);
                df2_v_snap[i] = (__nv_bfloat16*)alloc_gpu(sz);
            }
            df2_k_snap_h[i] = (__nv_bfloat16*)carve((size_t)host_snaps * one_kv);
            df2_v_snap_h[i] = (__nv_bfloat16*)carve((size_t)host_snaps * one_kv);
        }
    }
}

void DSparkDrafter::save_df2_snapshot(int slot_id, int snap_id, cudaStream_t s) {
    if (!df2_mode || df2_num_snapshots <= 0) return;
    if (slot_id < 0 || slot_id >= max_dspark_slots || snap_id < 0 || snap_id >= df2_num_snapshots) return;
    int kv_dim = df2_kv_heads * df2_head_dim;
    const int nv = df2_snaps_in_vram;
    // cudaMemcpyDefault: snapshot ids >= df2_snaps_in_vram live in pinned host RAM.
    if (df2_kv_fp8) {
        size_t one_fp8 = (size_t)df2_kv_cap * kv_dim;
        size_t one_sc_el = (size_t)df2_kv_cap * df2_kv_heads;
        int64_t src_off = (int64_t)slot_id * df2_kv_cap * kv_dim;
        int64_t src_sc = (int64_t)slot_id * df2_kv_cap * df2_kv_heads;
        for (int i = 0; i < df2_num_layers; ++i) {
            uint8_t* kd = split_snapshot_ptr(df2_k_snap_fp8[i], df2_k_snap_fp8_h[i], snap_id, nv, one_fp8);
            uint8_t* vd = split_snapshot_ptr(df2_v_snap_fp8[i], df2_v_snap_fp8_h[i], snap_id, nv, one_fp8);
            float* ksd = split_snapshot_ptr(df2_k_sc_snap[i], df2_k_sc_snap_h[i], snap_id, nv, one_sc_el);
            float* vsd = split_snapshot_ptr(df2_v_sc_snap[i], df2_v_sc_snap_h[i], snap_id, nv, one_sc_el);
            if (!kd || !vd || !ksd || !vsd) continue;
            CHECK_CUDA(cudaMemcpyAsync(kd, df2_k_cache_fp8[i] + src_off, one_fp8, cudaMemcpyDefault, s));
            CHECK_CUDA(cudaMemcpyAsync(vd, df2_v_cache_fp8[i] + src_off, one_fp8, cudaMemcpyDefault, s));
            CHECK_CUDA(cudaMemcpyAsync(ksd, df2_k_sc[i] + src_sc, one_sc_el * sizeof(float), cudaMemcpyDefault, s));
            CHECK_CUDA(cudaMemcpyAsync(vsd, df2_v_sc[i] + src_sc, one_sc_el * sizeof(float), cudaMemcpyDefault, s));
        }
        return;
    }
    size_t one_el = (size_t)df2_kv_cap * kv_dim;
    int64_t src_off = (int64_t)slot_id * df2_kv_cap * kv_dim;
    for (int i = 0; i < df2_num_layers; ++i) {
        __nv_bfloat16* kd = split_snapshot_ptr(df2_k_snap[i], df2_k_snap_h[i], snap_id, nv, one_el);
        __nv_bfloat16* vd = split_snapshot_ptr(df2_v_snap[i], df2_v_snap_h[i], snap_id, nv, one_el);
        if (!kd || !vd) continue;
        CHECK_CUDA(cudaMemcpyAsync(kd, df2_k_cache[i] + src_off, one_el * sizeof(__nv_bfloat16), cudaMemcpyDefault, s));
        CHECK_CUDA(cudaMemcpyAsync(vd, df2_v_cache[i] + src_off, one_el * sizeof(__nv_bfloat16), cudaMemcpyDefault, s));
    }
}

void DSparkDrafter::restore_df2_snapshot(int slot_id, int snap_id, cudaStream_t s) {
    if (!df2_mode || df2_num_snapshots <= 0) return;
    if (slot_id < 0 || slot_id >= max_dspark_slots || snap_id < 0 || snap_id >= df2_num_snapshots) return;
    int kv_dim = df2_kv_heads * df2_head_dim;
    const int nv = df2_snaps_in_vram;
    if (df2_kv_fp8) {
        size_t one_fp8 = (size_t)df2_kv_cap * kv_dim;
        size_t one_sc_el = (size_t)df2_kv_cap * df2_kv_heads;
        int64_t dst_off = (int64_t)slot_id * df2_kv_cap * kv_dim;
        int64_t dst_sc = (int64_t)slot_id * df2_kv_cap * df2_kv_heads;
        for (int i = 0; i < df2_num_layers; ++i) {
            const uint8_t* ks = split_snapshot_ptr(df2_k_snap_fp8[i], df2_k_snap_fp8_h[i], snap_id, nv, one_fp8);
            const uint8_t* vs = split_snapshot_ptr(df2_v_snap_fp8[i], df2_v_snap_fp8_h[i], snap_id, nv, one_fp8);
            const float* kss = split_snapshot_ptr(df2_k_sc_snap[i], df2_k_sc_snap_h[i], snap_id, nv, one_sc_el);
            const float* vss = split_snapshot_ptr(df2_v_sc_snap[i], df2_v_sc_snap_h[i], snap_id, nv, one_sc_el);
            if (!ks || !vs || !kss || !vss) continue;
            CHECK_CUDA(cudaMemcpyAsync(df2_k_cache_fp8[i] + dst_off, ks, one_fp8, cudaMemcpyDefault, s));
            CHECK_CUDA(cudaMemcpyAsync(df2_v_cache_fp8[i] + dst_off, vs, one_fp8, cudaMemcpyDefault, s));
            CHECK_CUDA(cudaMemcpyAsync(df2_k_sc[i] + dst_sc, kss, one_sc_el * sizeof(float), cudaMemcpyDefault, s));
            CHECK_CUDA(cudaMemcpyAsync(df2_v_sc[i] + dst_sc, vss, one_sc_el * sizeof(float), cudaMemcpyDefault, s));
        }
        return;
    }
    size_t one_el = (size_t)df2_kv_cap * kv_dim;
    int64_t dst_off = (int64_t)slot_id * df2_kv_cap * kv_dim;
    for (int i = 0; i < df2_num_layers; ++i) {
        const __nv_bfloat16* ks = split_snapshot_ptr(df2_k_snap[i], df2_k_snap_h[i], snap_id, nv, one_el);
        const __nv_bfloat16* vs = split_snapshot_ptr(df2_v_snap[i], df2_v_snap_h[i], snap_id, nv, one_el);
        if (!ks || !vs) continue;
        CHECK_CUDA(cudaMemcpyAsync(df2_k_cache[i] + dst_off, ks, one_el * sizeof(__nv_bfloat16), cudaMemcpyDefault, s));
        CHECK_CUDA(cudaMemcpyAsync(df2_v_cache[i] + dst_off, vs, one_el * sizeof(__nv_bfloat16), cudaMemcpyDefault, s));
    }
}

} // namespace ink
