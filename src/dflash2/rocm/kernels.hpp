#pragma once
#include "sampling.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink::dflash2_rocm {

void launch_fill_block_tokens(
    const int32_t* d_anchor_tok,
    int32_t mask_id,
    int32_t* out_tokens,
    int B,
    hipStream_t stream);

void launch_embed_lookup(
    const int32_t* tok_ids,
    const __hip_bfloat16* embeddings,
    __hip_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    hipStream_t stream);

void launch_concat_taps(
    const __hip_bfloat16* taps,
    int stride,
    __hip_bfloat16* out,
    int T,
    int D,
    int n_taps,
    hipStream_t stream);

void launch_rmsnorm(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* out,
    int M,
    int D,
    float eps,
    hipStream_t stream);

void launch_add_rmsnorm(
    __hip_bfloat16* res,
    const __hip_bfloat16* add_src,
    const __hip_bfloat16* w,
    __hip_bfloat16* out,
    int M,
    int D,
    float eps,
    hipStream_t stream);

void launch_head_norm_rope(
    __hip_bfloat16* x,
    const __hip_bfloat16* w,
    int T,
    int H,
    int HD,
    int start_pos,
    const int32_t* d_start_pos,
    float theta,
    float eps,
    int use_rope,
    hipStream_t stream);

void launch_store_ring_kv(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
    int T,
    int start_pos,
    int cap,
    int kv_dim,
    hipStream_t stream);

void launch_grouped_dyn_conv(
    const __hip_bfloat16* x,
    const __hip_bfloat16* base_k,
    const __hip_bfloat16* dyn_k,
    __hip_bfloat16* out,
    int T,
    int D,
    int group_size,
    int kernel_size,
    int half_idx,
    hipStream_t stream);

void launch_block_attn(
    const __hip_bfloat16* q_blk,
    const __hip_bfloat16* k_blk,
    const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    __hip_bfloat16* out,
    const int32_t* d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    hipStream_t stream);

inline int select_block_attn_splits(int cap, int window_size, int head_dim) {
    if (head_dim != 128) return 1;
    if (window_size == 0 && cap >= 1024) return 16;
    if (window_size >= 512 && cap >= 512) return 8;
    return 1;
}

void launch_block_attn_splitk(
    const __hip_bfloat16* q_blk,
    const __hip_bfloat16* k_blk,
    const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    float* part_o,
    float* part_ml,
    __hip_bfloat16* out,
    const int32_t* d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int num_splits,
    hipStream_t stream);

void launch_swiglu_inplace(
    __hip_bfloat16* gate_out,
    const __hip_bfloat16* up,
    int n,
    hipStream_t stream);

void launch_topk_f32(
    float* logits,
    float* top_vals,
    int32_t* top_ids,
    const int32_t* draft_to_target,
    int M,
    int V,
    int K,
    hipStream_t stream);

void launch_select_path(
    const int32_t* d_anchor_tok,
    const float* top_vals,
    const int32_t* top_ids,
    const __hip_bfloat16* h_sel,
    const __hip_bfloat16* pred_cb,
    const __hip_bfloat16* succ_cb,
    int32_t* out_drafts,
    DraftTokenDist* out_q,
    int nd,
    int sel_rank,
    int top_k,
    hipStream_t stream,
    const DFlash2SelectParams* d_sel_params = nullptr);

void launch_gather_rows_u8(
    const uint8_t* src,
    const int32_t* ids,
    uint8_t* dst,
    int M,
    int row_bytes,
    hipStream_t stream);

}
