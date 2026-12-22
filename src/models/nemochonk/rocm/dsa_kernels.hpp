#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {

static constexpr int kNemoChonkIndexerRowBytes = 132;
static constexpr int kNemoChonkKvRowBytes = 528;

void launch_nemochonk_layernorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    const __hip_bfloat16* b,
    __hip_bfloat16* y,
    int T,
    int dim,
    float eps,
    hipStream_t stream);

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
    hipStream_t stream);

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
    uint8_t* const* k_cache_ptrs = nullptr,
    const int32_t* d_slots = nullptr);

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
    uint8_t* const* k_cache_ptrs = nullptr,
    const int32_t* d_slots = nullptr,
    const uint32_t* d_tree_ancestor_mask = nullptr);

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
    uint8_t* const* kv_cache_ptrs = nullptr,
    const int32_t* d_slots = nullptr);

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
    uint8_t* const* kv_cache_ptrs = nullptr,
    const int32_t* d_slots = nullptr,
    float* d_splitk_out = nullptr,
    float* d_splitk_ml = nullptr,
    int max_splitk_t = 0,
    int n_splits = 0);

}
