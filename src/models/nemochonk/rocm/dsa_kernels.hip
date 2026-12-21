#include "models/nemochonk/rocm/dsa_kernels.hpp"
#include <cmath>
#include <cstring>

namespace ink {

namespace {

__device__ __forceinline__ float dsa_wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float dsa_wave32_max(float v) {
    float o;
    o = __shfl_xor(v, 16, 32); if (o > v) v = o;
    o = __shfl_xor(v, 8, 32); if (o > v) v = o;
    o = __shfl_xor(v, 4, 32); if (o > v) v = o;
    o = __shfl_xor(v, 2, 32); if (o > v) v = o;
    o = __shfl_xor(v, 1, 32); if (o > v) v = o;
    return v;
}

__device__ __forceinline__ float dsa_wave_sum(float v) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset);
    }
    return v;
}

__device__ __forceinline__ float dsa_wave_max(float v) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        float o = __shfl_xor(v, offset);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ float dsa_block_sum(float v, float* smem) {
    int lane = threadIdx.x & (warpSize - 1);
    int warp = threadIdx.x / warpSize;
    v = dsa_wave_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    int n_warps = (blockDim.x + warpSize - 1) / warpSize;
    float total = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) total = dsa_wave_sum(total);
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
    uint32_t bits = __float_as_uint(c);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits == 0u) return sign;
    int exp = (int)((abs_bits >> 23) & 0xFFu) - 127;
    uint32_t mant = abs_bits & 0x7FFFFFu;
    int e_fp8 = exp + 7;
    if (e_fp8 <= 0) {
        int shift = 1 - e_fp8;
        if (shift > 4) return sign;
        uint32_t full = 0x800000u | mant;
        uint32_t shifted = full >> (shift + 20);
        uint32_t rem_mask = (1u << (shift + 20)) - 1u;
        uint32_t rem = full & rem_mask;
        uint32_t half = 1u << (shift + 19);
        if (rem > half || (rem == half && (shifted & 1u))) ++shifted;
        if (shifted >= 8u) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (shifted & 7u));
    }
    uint32_t m3 = mant >> 20;
    uint32_t rem = mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            ++e_fp8;
        }
    }
    if (e_fp8 > 15 || (e_fp8 == 15 && m3 >= 7u)) {
        return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | ((uint32_t)e_fp8 << 3) | (m3 & 7u));
}

__device__ __forceinline__ float dsa_fp8_e4m3_to_f32(uint8_t b) {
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

__global__ void nemochonk_layernorm_bf16_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    const __hip_bfloat16* __restrict__ b,
    __hip_bfloat16* __restrict__ y,
    int dim,
    float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    const __hip_bfloat16* src = x + (int64_t)t * dim;
    __hip_bfloat16* dst = y + (int64_t)t * dim;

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
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ weights,
    uint8_t* __restrict__ q_fp8,
    float* __restrict__ w_scaled,
    int n_heads,
    int head_dim,
    float weights_scale,
    float amax_floor) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    if (lane >= 32) return;

    const __hip_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * head_dim;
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
    amax = dsa_wave32_max(amax);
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
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_b,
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
    if (lane >= 32) return;
    int pos = d_slots ? d_pos[t] : ((d_pos ? d_pos[0] : start_pos) + t);
    uint8_t* base_cache = d_slots ? k_cache_ptrs[d_slots[t]] : k_cache;

    const __hip_bfloat16* src = k + (int64_t)t * head_dim;
    float vals[4];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        float v = (c < head_dim) ? __bfloat162float(src[c]) : 0.0f;
        vals[i] = v;
        sum += v;
    }
    float mean = dsa_wave32_sum(sum) / (float)head_dim;

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float diff = vals[i] - mean;
        vals[i] = diff;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(dsa_wave32_sum(var_sum) / (float)head_dim + eps);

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
    amax = dsa_wave32_max(amax);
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

    int j_start = blockIdx.x * blockDim.x + threadIdx.x;
    int j_stride = gridDim.x * blockDim.x;
    const uint8_t* base_cache = d_slots ? k_cache_ptrs[d_slots[t]] : k_cache;

    if (head_dim == 128 && n_heads == 4) {
        __shared__ float s_q[4][128];
        __shared__ float s_w[4];
        const uint8_t* q_base = q_fp8 + (int64_t)t * 4 * 128;
        for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
            s_q[idx >> 7][idx & 127] = dsa_fp8_e4m3_to_f32(q_base[idx]);
        }
        if (threadIdx.x < 4) {
            s_w[threadIdx.x] = w_scaled[(int64_t)t * 4 + threadIdx.x];
        }
        __syncthreads();

        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
        for (int j = j_start; j < scan_len; j += j_stride) {
            if (d_tree_ancestor_mask && j >= base_pos && (((amask >> (j - base_pos)) & 1u) == 0u)) {
                score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
                continue;
            }
            const uint8_t* k_row = base_cache + (int64_t)j * kNemoChonkIndexerRowBytes;
            float s_k = *reinterpret_cast<const float*>(k_row + 128);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_row);
            #pragma unroll
            for (int g = 0; g < 32; ++g) {
                uint32_t kv = k32[g];
                int c0 = g * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float kf = dsa_fp8_e4m3_to_f32((uint8_t)((kv >> (i * 8)) & 0xFFu));
                    int c = c0 + i;
                    d0 = fmaf(s_q[0][c], kf, d0);
                    d1 = fmaf(s_q[1][c], kf, d1);
                    d2 = fmaf(s_q[2][c], kf, d2);
                    d3 = fmaf(s_q[3][c], kf, d3);
                }
            }
            float total = 0.0f;
            float v0 = d0 * s_k; if (v0 > 0.0f) total = fmaf(w0, v0, total);
            float v1 = d1 * s_k; if (v1 > 0.0f) total = fmaf(w1, v1, total);
            float v2 = d2 * s_k; if (v2 > 0.0f) total = fmaf(w2, v2, total);
            float v3 = d3 * s_k; if (v3 > 0.0f) total = fmaf(w3, v3, total);
            score_scratch[(int64_t)t * max_seq_len + j] = total;
        }
        return;
    }

    for (int j = j_start; j < scan_len; j += j_stride) {
        if (d_tree_ancestor_mask && j >= base_pos && (((amask >> (j - base_pos)) & 1u) == 0u)) {
            score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
            continue;
        }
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
    __shared__ float s_red[32];

    float lo_v = 1e30f;
    float hi_v = -1e30f;
    for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
        if (!is_vis(j)) continue;
        float v = scores[j];
        if (v < lo_v) lo_v = v;
        if (v > hi_v) hi_v = v;
    }
    int lane = threadIdx.x & (warpSize - 1);
    int warp = threadIdx.x / warpSize;
    int n_warps = (blockDim.x + warpSize - 1) / warpSize;

    float w_hi = dsa_wave_max(hi_v);
    if (lane == 0) s_red[warp] = w_hi;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < n_warps) ? s_red[lane] : -1e30f;
        x = dsa_wave_max(x);
        if (lane == 0) s_max = x;
    }
    __syncthreads();

    float w_lo = -dsa_wave_max(-lo_v);
    if (lane == 0) s_red[warp] = w_lo;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < n_warps) ? s_red[lane] : 1e30f;
        x = -dsa_wave_max(-x);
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
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v,
    uint8_t* __restrict__ kv_cache,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int head_dim,
    float amax_floor,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    if (lane >= 32) return;
    int pos = d_slots ? d_pos[t] : ((d_pos ? d_pos[0] : start_pos) + t);
    uint8_t* base_cache = d_slots ? kv_cache_ptrs[d_slots[t]] : kv_cache;

    uint8_t* row = base_cache + (int64_t)pos * kNemoChonkKvRowBytes;
    float* scales = reinterpret_cast<float*>(row + 2 * head_dim);
    constexpr int kGroup = 128;

    for (int part = 0; part < 2; ++part) {
        const __hip_bfloat16* src = (part == 0) ? (k + (int64_t)t * head_dim) : (v + (int64_t)t * head_dim);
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
            amax = dsa_wave32_max(amax);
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
    const __hip_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __hip_bfloat16* __restrict__ out,
    int n_heads,
    int head_dim,
    int topk,
    float scale,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (lane >= 32) return;

    const uint8_t* base_cache = d_slots ? kv_cache_ptrs[d_slots[t]] : kv_cache;
    const __hip_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * head_dim;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    float q_reg[8];
    float acc[8];
    const uint4* q4 = reinterpret_cast<const uint4*>(q_row);
    {
        uint4 qv0 = q4[lane];
        const uint32_t* q2 = reinterpret_cast<const uint32_t*>(&qv0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_reg[j * 2 + 0] = __uint_as_float((q2[j] & 0xFFFFu) << 16);
            q_reg[j * 2 + 1] = __uint_as_float(q2[j] & 0xFFFF0000u);
            acc[j * 2 + 0] = 0.0f;
            acc[j * 2 + 1] = 0.0f;
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    int c_base = lane * 8;
    for (int step = 0; step < topk; ++step) {
        int32_t j = idx_row[step];
        if (j < 0) break;
        const uint8_t* row = base_cache + (int64_t)j * kNemoChonkKvRowBytes;
        const float* scales = reinterpret_cast<const float*>(row + 2 * head_dim);
        float sk = (c_base < 128) ? scales[0] : scales[1];
        float sv = (c_base < 128) ? scales[2] : scales[3];

        uint2 kv = *reinterpret_cast<const uint2*>(row + c_base);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q_reg[i], dsa_fp8_e4m3_to_f32(kb[i]), dot);
        }
        float qk = dsa_wave32_sum(dot * sk) * scale;

        float m_new = fmaxf(m_i, qk);
        float alpha = expf(m_i - m_new);
        float p = expf(qk - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        float p_sv = p * sv;
        uint2 vv = *reinterpret_cast<const uint2*>(row + 256 + c_base);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(p_sv, dsa_fp8_e4m3_to_f32(vb[i]), acc[i] * alpha);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __hip_bfloat16* dst = out + ((int64_t)t * n_heads + h) * head_dim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[c_base + i] = __float2bfloat16(acc[i] * inv_l);
    }
}

}

void launch_nemochonk_layernorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    const __hip_bfloat16* b,
    __hip_bfloat16* y,
    int T,
    int dim,
    float eps,
    hipStream_t stream) {
    nemochonk_layernorm_bf16_kernel<<<T, 256, 0, stream>>>(x, w, b, y, dim, eps);
}

void launch_nemochonk_indexer_q_quant_scale(
    const __hip_bfloat16* q,
    const __hip_bfloat16* weights,
    uint8_t* q_fp8,
    float* w_scaled,
    int T,
    int n_heads,
    int head_dim,
    float weights_scale,
    float amax_floor,
    hipStream_t stream) {
    dim3 grid(T, n_heads);
    nemochonk_indexer_q_quant_scale_kernel<<<grid, 32, 0, stream>>>(
        q, weights, q_fp8, w_scaled, n_heads, head_dim, weights_scale, amax_floor);
}

void launch_nemochonk_indexer_k_norm_cache_write(
    const __hip_bfloat16* k,
    const __hip_bfloat16* k_norm_w,
    const __hip_bfloat16* k_norm_b,
    uint8_t* k_cache,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int head_dim,
    float eps,
    float amax_floor,
    hipStream_t stream,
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
    hipStream_t stream,
    uint8_t* const* k_cache_ptrs,
    const int32_t* d_slots,
    const uint32_t* d_tree_ancestor_mask) {
    int max_pos = (d_pos || d_slots) ? max_seq_len : (start_pos + T);
    if (max_pos > topk) {
        int score_blocks = (max_pos + 127) / 128;
        if (score_blocks > 256) score_blocks = 256;
        dim3 score_grid(score_blocks, T);
        nemochonk_indexer_score_kernel<<<score_grid, 128, 0, stream>>>(
            q_fp8, w_scaled, k_cache, score_scratch, start_pos, d_pos, n_heads, head_dim, topk, max_seq_len, k_cache_ptrs, d_slots, d_tree_ancestor_mask);
    }
    nemochonk_indexer_select_topk_kernel<<<T, 256, 0, stream>>>(
        score_scratch, topk_indices, start_pos, d_pos, topk, max_seq_len, d_slots, d_tree_ancestor_mask);
}

void launch_nemochonk_kv_fp8_cache_write(
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    uint8_t* kv_cache,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int head_dim,
    float amax_floor,
    hipStream_t stream,
    uint8_t* const* kv_cache_ptrs,
    const int32_t* d_slots) {
    nemochonk_kv_fp8_cache_write_kernel<<<T, 32, 0, stream>>>(
        k, v, kv_cache, start_pos, d_pos, head_dim, amax_floor, kv_cache_ptrs, d_slots);
}

void launch_nemochonk_sparse_mqa_attn(
    const __hip_bfloat16* q,
    const uint8_t* kv_cache,
    const int32_t* topk_indices,
    __hip_bfloat16* out,
    int T,
    int n_heads,
    int head_dim,
    int topk,
    float scale,
    hipStream_t stream,
    uint8_t* const* kv_cache_ptrs,
    const int32_t* d_slots) {
    dim3 grid(n_heads, T);
    nemochonk_sparse_mqa_attn_kernel<<<grid, 32, 0, stream>>>(
        q, kv_cache, topk_indices, out, n_heads, head_dim, topk, scale, kv_cache_ptrs, d_slots);
}

}
