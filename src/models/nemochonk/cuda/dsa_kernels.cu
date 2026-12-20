#include "models/nemochonk/cuda/dsa_kernels.cuh"
#include <cuda_fp8.h>
#include <cmath>

namespace ink {

namespace {

__device__ __forceinline__ float dsa_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dsa_warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ float dsa_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = dsa_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    int n_warps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) total = dsa_warp_sum(total);
    if (threadIdx.x == 0) smem[0] = total;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float dsa_ue8m0_scale(float amax, float amax_floor) {
    float a = amax > amax_floor ? amax : amax_floor;
    float s = a / 448.0f;
    uint32_t u = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint8_t dsa_f32_to_fp8_e4m3(float v) {
    float c = fminf(fmaxf(v, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(c);
    return q.__x;
}

__device__ __forceinline__ float dsa_fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return (float)q;
}

__global__ void nemochonk_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    int dim,
    float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    const __nv_bfloat16* src = x + (int64_t)t * dim;
    __nv_bfloat16* dst = y + (int64_t)t * dim;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        sum += __bfloat162float(src[d]);
    }
    float mean = dsa_block_sum(sum, smem) / (float)dim;

    float var_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float diff = __bfloat162float(src[d]) - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(dsa_block_sum(var_sum, smem) / (float)dim + eps);

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float norm = (__bfloat162float(src[d]) - mean) * inv_std;
        float val = norm * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        dst[d] = __float2bfloat16(val);
    }
}

__global__ void nemochonk_indexer_q_quant_scale_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ weights,
    uint8_t* __restrict__ q_fp8,
    float* __restrict__ w_scaled,
    int n_heads,
    int head_dim,
    float weights_scale,
    float amax_floor) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;

    const __nv_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * head_dim;
    uint8_t* out_row = q_fp8 + ((int64_t)t * n_heads + h) * head_dim;

    float vals[4];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        float v = (c < head_dim) ? __bfloat162float(q_row[c]) : 0.0f;
        vals[i] = v;
        float av = fabsf(v);
        if (av > amax) amax = av;
    }
    amax = dsa_warp_max(amax);
    float q_scale = dsa_ue8m0_scale(amax, amax_floor);
    float inv_scale = (q_scale == 0.0f) ? 0.0f : (1.0f / q_scale);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        if (c < head_dim) {
            out_row[c] = dsa_f32_to_fp8_e4m3(vals[i] * inv_scale);
        }
    }
    if (lane == 0) {
        float w = __bfloat162float(weights[(int64_t)t * n_heads + h]);
        w_scaled[(int64_t)t * n_heads + h] = w * q_scale * weights_scale;
    }
}

__global__ void nemochonk_indexer_k_norm_cache_write_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_b,
    uint8_t* __restrict__ k_cache,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int head_dim,
    float eps,
    float amax_floor,
    uint8_t* const* __restrict__ k_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    int pos = d_slots ? d_pos[t] : ((d_pos ? d_pos[0] : start_pos) + t);
    uint8_t* base_cache = d_slots ? k_cache_ptrs[d_slots[t]] : k_cache;

    const __nv_bfloat16* src = k + (int64_t)t * head_dim;
    float vals[4];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        float v = (c < head_dim) ? __bfloat162float(src[c]) : 0.0f;
        vals[i] = v;
        sum += v;
    }
    float mean = dsa_warp_sum(sum) / (float)head_dim;

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float diff = vals[i] - mean;
        vals[i] = diff;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(dsa_warp_sum(var_sum) / (float)head_dim + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        if (c < head_dim) {
            float v = vals[i] * inv_std * __bfloat162float(k_norm_w[c]) + __bfloat162float(k_norm_b[c]);
            vals[i] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
    }
    amax = dsa_warp_max(amax);
    float k_scale = dsa_ue8m0_scale(amax, amax_floor);
    float inv_scale = (k_scale == 0.0f) ? 0.0f : (1.0f / k_scale);

    uint8_t* dst = base_cache + (int64_t)pos * kNemoChonkIndexerRowBytes;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        if (c < head_dim) {
            dst[c] = dsa_f32_to_fp8_e4m3(vals[i] * inv_scale);
        }
    }
    if (lane == 0) {
        *reinterpret_cast<float*>(dst + head_dim) = k_scale;
    }
}

__global__ void nemochonk_indexer_score_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_scaled,
    const uint8_t* __restrict__ k_cache,
    float* __restrict__ score_scratch,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_heads,
    int head_dim,
    int topk,
    int max_seq_len,
    uint8_t* const* __restrict__ k_cache_ptrs,
    const int32_t* __restrict__ d_slots,
    const uint32_t* __restrict__ d_tree_ancestor_mask) {
    int t = blockIdx.y;
    int base_pos = d_pos ? d_pos[0] : start_pos;
    int pos = d_slots ? d_pos[t] : (base_pos + t);
    int scan_len = pos + 1;
    uint32_t amask = 0u;
    int vis_len = scan_len;
    if (d_tree_ancestor_mask) {
        amask = d_tree_ancestor_mask[t];
        vis_len = base_pos + __popc(amask);
    }
    if (vis_len <= topk) return;

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= scan_len) return;

    if (d_tree_ancestor_mask && j >= base_pos && (((amask >> (j - base_pos)) & 1u) == 0u)) {
        score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
        return;
    }

    const uint8_t* base_cache = d_slots ? k_cache_ptrs[d_slots[t]] : k_cache;
    const uint8_t* k_row = base_cache + (int64_t)j * kNemoChonkIndexerRowBytes;
    float s_k = *reinterpret_cast<const float*>(k_row + head_dim);
    float total = 0.0f;

    for (int h = 0; h < n_heads; ++h) {
        const uint8_t* q_row = q_fp8 + ((int64_t)t * n_heads + h) * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < head_dim; ++c) {
            dot = fmaf(dsa_fp8_e4m3_to_f32(q_row[c]), dsa_fp8_e4m3_to_f32(k_row[c]), dot);
        }
        float val = dot * s_k;
        if (val > 0.0f) {
            total = fmaf(w_scaled[(int64_t)t * n_heads + h], val, total);
        }
    }
    score_scratch[(int64_t)t * max_seq_len + j] = total;
}

__global__ void nemochonk_indexer_select_topk_kernel(
    const float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_indices,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int topk,
    int max_seq_len,
    const int32_t* __restrict__ d_slots,
    const uint32_t* __restrict__ d_tree_ancestor_mask) {
    int t = blockIdx.x;
    int base_pos = d_pos ? d_pos[0] : start_pos;
    int pos = d_slots ? d_pos[t] : (base_pos + t);
    int scan_len = pos + 1;
    int32_t* out = topk_indices + (int64_t)t * topk;

    uint32_t amask = 0u;
    int vis_len = scan_len;
    if (d_tree_ancestor_mask) {
        amask = d_tree_ancestor_mask[t];
        vis_len = base_pos + __popc(amask);
    }

    if (vis_len <= topk) {
        if (d_tree_ancestor_mask) {
            __shared__ int32_t s_anc[32];
            __shared__ int s_anc_cnt;
            if (threadIdx.x == 0) {
                int cnt = 0;
                for (int s = 0; s <= t && cnt < 32; ++s) {
                    if ((amask >> s) & 1u) {
                        s_anc[cnt++] = base_pos + s;
                    }
                }
                s_anc_cnt = cnt;
            }
            __syncthreads();
            int total_vis = base_pos + s_anc_cnt;
            for (int i = threadIdx.x; i < topk; i += blockDim.x) {
                if (i < base_pos) out[i] = i;
                else if (i < total_vis) out[i] = s_anc[i - base_pos];
                else out[i] = -1;
            }
            return;
        }
        for (int i = threadIdx.x; i < topk; i += blockDim.x) {
            out[i] = (i < scan_len) ? i : -1;
        }
        return;
    }

    auto is_vis = [&](int j) -> bool {
        if (!d_tree_ancestor_mask || j < base_pos) return true;
        return ((amask >> (j - base_pos)) & 1u) != 0u;
    };

    const float* scores = score_scratch + (int64_t)t * max_seq_len;
    __shared__ float s_min;
    __shared__ float s_max;
    __shared__ float s_thresh;
    __shared__ int s_count;
    __shared__ int s_write_idx;

    float lo_v = 1e30f;
    float hi_v = -1e30f;
    for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
        if (!is_vis(j)) continue;
        float v = scores[j];
        if (v < lo_v) lo_v = v;
        if (v > hi_v) hi_v = v;
    }
    __shared__ float s_red[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = (blockDim.x + 31) >> 5;

    float w_hi = dsa_warp_max(hi_v);
    if (lane == 0) s_red[warp] = w_hi;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < n_warps) ? s_red[lane] : -1e30f;
        x = dsa_warp_max(x);
        if (lane == 0) s_max = x;
    }
    __syncthreads();

    float w_lo = -dsa_warp_max(-lo_v);
    if (lane == 0) s_red[warp] = w_lo;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < n_warps) ? s_red[lane] : 1e30f;
        x = -dsa_warp_max(-x);
        if (lane == 0) s_min = x;
    }
    __syncthreads();

    float lo = s_min;
    float hi = s_max;
    for (int iter = 0; iter < 32; ++iter) {
        float mid = 0.5f * (lo + hi);
        if (threadIdx.x == 0) s_count = 0;
        __syncthreads();
        int local_cnt = 0;
        for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
            if (!is_vis(j)) continue;
            if (scores[j] > mid) ++local_cnt;
        }
        if (local_cnt > 0) atomicAdd(&s_count, local_cnt);
        __syncthreads();
        if (s_count > topk) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        s_thresh = hi;
        s_write_idx = 0;
    }
    __syncthreads();

    float thresh = s_thresh;
    for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
        if (!is_vis(j)) continue;
        if (scores[j] > thresh) {
            int slot = atomicAdd(&s_write_idx, 1);
            if (slot < topk) out[slot] = j;
        }
    }
    __syncthreads();

    bool need_tie = (s_write_idx < topk);
    __syncthreads();
    if (need_tie) {
        for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
            if (!is_vis(j)) continue;
            if (scores[j] <= thresh && scores[j] >= lo) {
                int slot = atomicAdd(&s_write_idx, 1);
                if (slot < topk) out[slot] = j;
            }
        }
    }
    __syncthreads();

    bool need_fill = (s_write_idx < topk);
    __syncthreads();
    if (need_fill) {
        for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
            if (!is_vis(j)) continue;
            if (scores[j] < lo) {
                int slot = atomicAdd(&s_write_idx, 1);
                if (slot < topk) out[slot] = j;
            }
        }
    }
}

__global__ void nemochonk_kv_fp8_cache_write_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    uint8_t* __restrict__ kv_cache,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int head_dim,
    float amax_floor,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    int pos = d_slots ? d_pos[t] : ((d_pos ? d_pos[0] : start_pos) + t);
    uint8_t* base_cache = d_slots ? kv_cache_ptrs[d_slots[t]] : kv_cache;

    uint8_t* row = base_cache + (int64_t)pos * kNemoChonkKvRowBytes;
    float* scales = reinterpret_cast<float*>(row + 2 * head_dim);
    constexpr int kGroup = 128;

    for (int part = 0; part < 2; ++part) {
        const __nv_bfloat16* src = (part == 0) ? (k + (int64_t)t * head_dim) : (v + (int64_t)t * head_dim);
        for (int g = 0; g < head_dim / kGroup; ++g) {
            float vals[4];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int c = g * kGroup + lane + i * 32;
                float x = __bfloat162float(src[c]);
                vals[i] = x;
                float ax = fabsf(x);
                if (ax > amax) amax = ax;
            }
            amax = dsa_warp_max(amax);
            float sc = dsa_ue8m0_scale(amax, amax_floor);
            float inv_sc = (sc == 0.0f) ? 0.0f : (1.0f / sc);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int c = g * kGroup + lane + i * 32;
                row[part * head_dim + c] = dsa_f32_to_fp8_e4m3(vals[i] * inv_sc);
            }
            if (lane == 0) {
                scales[part * (head_dim / kGroup) + g] = sc;
            }
        }
    }
}

__global__ void nemochonk_sparse_mqa_attn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int head_dim,
    int topk,
    float scale,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;

    const uint8_t* base_cache = d_slots ? kv_cache_ptrs[d_slots[t]] : kv_cache;
    const __nv_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * head_dim;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = lane + i * 32;
        q_reg[i] = __bfloat162float(q_row[c]);
        acc[i] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int step = 0; step < topk; ++step) {
        int32_t j = idx_row[step];
        if (j < 0) break;
        const uint8_t* row = base_cache + (int64_t)j * kNemoChonkKvRowBytes;
        const float* scales = reinterpret_cast<const float*>(row + 2 * head_dim);
        float sk0 = scales[0];
        float sk1 = scales[1];
        float sv0 = scales[2];
        float sv1 = scales[3];

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = lane + i * 32;
            dot0 = fmaf(q_reg[i], dsa_fp8_e4m3_to_f32(row[c]), dot0);
            dot1 = fmaf(q_reg[i + 4], dsa_fp8_e4m3_to_f32(row[128 + c]), dot1);
        }
        float qk = (dsa_warp_sum(dot0) * sk0 + dsa_warp_sum(dot1) * sk1) * scale;

        float m_new = fmaxf(m_i, qk);
        float alpha = expf(m_i - m_new);
        float p = expf(qk - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        float p_sv0 = p * sv0;
        float p_sv1 = p * sv1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = lane + i * 32;
            acc[i] = acc[i] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32(row[256 + c]);
            acc[i + 4] = acc[i + 4] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32(row[384 + c]);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat16* dst = out + ((int64_t)t * n_heads + h) * head_dim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = lane + i * 32;
        dst[c] = __float2bfloat16(acc[i] * inv_l);
    }
}

__global__ void nemochonk_sparse_mqa_attn_prefill_8h_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int topk,
    float scale) {
    constexpr int kTileK = 16;
    constexpr int kRowU4 = kNemoChonkKvRowBytes / 16;
    __shared__ alignas(16) uint8_t s_kv[kTileK][kNemoChonkKvRowBytes];
    __shared__ int32_t s_idx[kTileK];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int h = blockIdx.x * 8 + warp;
    int t = blockIdx.y;

    const __nv_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * 256;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    float q_reg[8];
    float acc[8];
    {
        const __nv_bfloat162* q2_lo = reinterpret_cast<const __nv_bfloat162*>(q_row + lane * 4);
        const __nv_bfloat162* q2_hi = reinterpret_cast<const __nv_bfloat162*>(q_row + 128 + lane * 4);
        float2 a0 = __bfloat1622float2(q2_lo[0]);
        float2 a1 = __bfloat1622float2(q2_lo[1]);
        float2 b0 = __bfloat1622float2(q2_hi[0]);
        float2 b1 = __bfloat1622float2(q2_hi[1]);
        q_reg[0] = a0.x;
        q_reg[1] = a0.y;
        q_reg[2] = a1.x;
        q_reg[3] = a1.y;
        q_reg[4] = b0.x;
        q_reg[5] = b0.y;
        q_reg[6] = b1.x;
        q_reg[7] = b1.y;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int base = 0; base < topk; base += kTileK) {
        int tile_n = topk - base;
        if (tile_n > kTileK) tile_n = kTileK;

        if (tid < kTileK) {
            s_idx[tid] = (tid < tile_n) ? idx_row[base + tid] : -1;
        }
        __syncthreads();

        int valid_n = 0;
        while (valid_n < tile_n && s_idx[valid_n] >= 0) ++valid_n;
        if (valid_n == 0) break;

        int total_u4 = valid_n * kRowU4;
        for (int i = tid; i < total_u4; i += 256) {
            int s = i / kRowU4;
            int u = i - s * kRowU4;
            const uint4* src = reinterpret_cast<const uint4*>(kv_cache + (int64_t)s_idx[s] * kNemoChonkKvRowBytes);
            reinterpret_cast<uint4*>(s_kv[s])[u] = src[u];
        }
        __syncthreads();

        for (int s = 0; s < valid_n; ++s) {
            const uint8_t* row = s_kv[s];
            const float* scales = reinterpret_cast<const float*>(row + 512);
            float sk0 = scales[0];
            float sk1 = scales[1];
            float sv0 = scales[2];
            float sv1 = scales[3];

            uint32_t k0_pack = *reinterpret_cast<const uint32_t*>(row + lane * 4);
            uint32_t k1_pack = *reinterpret_cast<const uint32_t*>(row + 128 + lane * 4);
            float dot0 = q_reg[0] * dsa_fp8_e4m3_to_f32((uint8_t)(k0_pack & 0xFFu))
                       + q_reg[1] * dsa_fp8_e4m3_to_f32((uint8_t)((k0_pack >> 8) & 0xFFu))
                       + q_reg[2] * dsa_fp8_e4m3_to_f32((uint8_t)((k0_pack >> 16) & 0xFFu))
                       + q_reg[3] * dsa_fp8_e4m3_to_f32((uint8_t)((k0_pack >> 24) & 0xFFu));
            float dot1 = q_reg[4] * dsa_fp8_e4m3_to_f32((uint8_t)(k1_pack & 0xFFu))
                       + q_reg[5] * dsa_fp8_e4m3_to_f32((uint8_t)((k1_pack >> 8) & 0xFFu))
                       + q_reg[6] * dsa_fp8_e4m3_to_f32((uint8_t)((k1_pack >> 16) & 0xFFu))
                       + q_reg[7] * dsa_fp8_e4m3_to_f32((uint8_t)((k1_pack >> 24) & 0xFFu));
            float qk = (dsa_warp_sum(dot0) * sk0 + dsa_warp_sum(dot1) * sk1) * scale;

            float m_new = fmaxf(m_i, qk);
            float alpha = expf(m_i - m_new);
            float p = expf(qk - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            float p_sv0 = p * sv0;
            float p_sv1 = p * sv1;
            uint32_t v0_pack = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
            uint32_t v1_pack = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
            acc[0] = acc[0] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)(v0_pack & 0xFFu));
            acc[1] = acc[1] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 8) & 0xFFu));
            acc[2] = acc[2] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 16) & 0xFFu));
            acc[3] = acc[3] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 24) & 0xFFu));
            acc[4] = acc[4] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)(v1_pack & 0xFFu));
            acc[5] = acc[5] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 8) & 0xFFu));
            acc[6] = acc[6] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 16) & 0xFFu));
            acc[7] = acc[7] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 24) & 0xFFu));
        }
        __syncthreads();
        if (valid_n < tile_n) break;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat16* dst = out + ((int64_t)t * n_heads + h) * 256;
    __nv_bfloat162* dst2_lo = reinterpret_cast<__nv_bfloat162*>(dst + lane * 4);
    __nv_bfloat162* dst2_hi = reinterpret_cast<__nv_bfloat162*>(dst + 128 + lane * 4);
    dst2_lo[0] = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
    dst2_lo[1] = __floats2bfloat162_rn(acc[2] * inv_l, acc[3] * inv_l);
    dst2_hi[0] = __floats2bfloat162_rn(acc[4] * inv_l, acc[5] * inv_l);
    dst2_hi[1] = __floats2bfloat162_rn(acc[6] * inv_l, acc[7] * inv_l);
}

__global__ void nemochonk_causal_softmax_f32_to_bf16_kernel(
    const float* __restrict__ scores,
    __nv_bfloat16* __restrict__ probs,
    int T,
    int n_heads,
    float scale) {
    int row_idx = blockIdx.x;
    int t = row_idx / n_heads;
    int valid = t + 1;
    const float* s_row = scores + (int64_t)row_idx * T;
    __nv_bfloat16* p_row = probs + (int64_t)row_idx * T;

    __shared__ float smem[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float local_m = -1e30f;
    for (int j = tid; j < valid; j += blockDim.x) {
        float v = s_row[j] * scale;
        if (v > local_m) local_m = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, off));
    }
    if (lane == 0) smem[warp] = local_m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float m_max = smem[0];

    float local_l = 0.0f;
    for (int j = tid; j < valid; j += blockDim.x) {
        local_l += expf(s_row[j] * scale - m_max);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_l += __shfl_xor_sync(0xffffffffu, local_l, off);
    }
    if (lane == 0) smem[warp] = local_l;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float inv_l = (smem[0] > 0.0f) ? (1.0f / smem[0]) : 0.0f;

    __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
    for (int j = tid; j < T; j += blockDim.x) {
        if (j < valid) {
            p_row[j] = __float2bfloat16(expf(s_row[j] * scale - m_max) * inv_l);
        } else {
            p_row[j] = zero_bf16;
        }
    }
}

} // namespace

void launch_nemochonk_layernorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b,
    __nv_bfloat16* y,
    int T,
    int dim,
    float eps,
    cudaStream_t stream) {
    nemochonk_layernorm_bf16_kernel<<<T, 256, 0, stream>>>(x, w, b, y, dim, eps);
}

void launch_nemochonk_indexer_q_quant_scale(
    const __nv_bfloat16* q,
    const __nv_bfloat16* weights,
    uint8_t* q_fp8,
    float* w_scaled,
    int T,
    int n_heads,
    int head_dim,
    float weights_scale,
    float amax_floor,
    cudaStream_t stream) {
    dim3 grid(T, n_heads);
    nemochonk_indexer_q_quant_scale_kernel<<<grid, 32, 0, stream>>>(
        q, weights, q_fp8, w_scaled, n_heads, head_dim, weights_scale, amax_floor);
}

void launch_nemochonk_indexer_k_norm_cache_write(
    const __nv_bfloat16* k,
    const __nv_bfloat16* k_norm_w,
    const __nv_bfloat16* k_norm_b,
    uint8_t* k_cache,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int head_dim,
    float eps,
    float amax_floor,
    cudaStream_t stream,
    uint8_t* const* k_cache_ptrs,
    const int32_t* d_slots) {
    nemochonk_indexer_k_norm_cache_write_kernel<<<T, 32, 0, stream>>>(
        k, k_norm_w, k_norm_b, k_cache, start_pos, d_pos, head_dim, eps, amax_floor, k_cache_ptrs, d_slots);
}

void launch_nemochonk_indexer_score_topk(
    const uint8_t* q_fp8,
    const float* w_scaled,
    const uint8_t* k_cache,
    float* score_scratch,
    int32_t* topk_indices,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int n_heads,
    int head_dim,
    int topk,
    int max_seq_len,
    cudaStream_t stream,
    uint8_t* const* k_cache_ptrs,
    const int32_t* d_slots,
    const uint32_t* d_tree_ancestor_mask) {
    int max_pos = (d_pos || d_slots) ? max_seq_len : (start_pos + T);
    if (max_pos > topk) {
        dim3 score_grid((max_pos + 127) / 128, T);
        nemochonk_indexer_score_kernel<<<score_grid, 128, 0, stream>>>(
            q_fp8, w_scaled, k_cache, score_scratch, start_pos, d_pos, n_heads, head_dim, topk, max_seq_len, k_cache_ptrs, d_slots, d_tree_ancestor_mask);
    }
    nemochonk_indexer_select_topk_kernel<<<T, 256, 0, stream>>>(
        score_scratch, topk_indices, start_pos, d_pos, topk, max_seq_len, d_slots, d_tree_ancestor_mask);
}

void launch_nemochonk_kv_fp8_cache_write(
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    uint8_t* kv_cache,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int head_dim,
    float amax_floor,
    cudaStream_t stream,
    uint8_t* const* kv_cache_ptrs,
    const int32_t* d_slots) {
    nemochonk_kv_fp8_cache_write_kernel<<<T, 32, 0, stream>>>(
        k, v, kv_cache, start_pos, d_pos, head_dim, amax_floor, kv_cache_ptrs, d_slots);
}

void launch_nemochonk_sparse_mqa_attn(
    const __nv_bfloat16* q,
    const uint8_t* kv_cache,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int T,
    int n_heads,
    int head_dim,
    int topk,
    float scale,
    cudaStream_t stream,
    uint8_t* const* kv_cache_ptrs,
    const int32_t* d_slots) {
    if (T >= 8 && head_dim == 256 && (n_heads & 7) == 0 && d_slots == nullptr) {
        dim3 grid(n_heads >> 3, T);
        nemochonk_sparse_mqa_attn_prefill_8h_kernel<<<grid, 256, 0, stream>>>(
            q, kv_cache, topk_indices, out, n_heads, topk, scale);
        return;
    }
    dim3 grid(n_heads, T);
    nemochonk_sparse_mqa_attn_kernel<<<grid, 32, 0, stream>>>(
        q, kv_cache, topk_indices, out, n_heads, head_dim, topk, scale, kv_cache_ptrs, d_slots);
}

void launch_nemochonk_causal_softmax_f32_to_bf16(
    const float* scores,
    __nv_bfloat16* probs,
    int T,
    int n_heads,
    float scale,
    cudaStream_t stream) {
    nemochonk_causal_softmax_f32_to_bf16_kernel<<<T * n_heads, 256, 0, stream>>>(
        scores, probs, T, n_heads, scale);
}

} // namespace ink
