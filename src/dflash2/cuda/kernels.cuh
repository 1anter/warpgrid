#pragma once
#include "sampling.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink::dflash2_cuda {

void launch_fill_block_tokens(
    const int32_t* d_anchor_tok,
    int32_t mask_id,
    int32_t* out_tokens,
    int B,
    cudaStream_t stream);

void launch_embed_lookup(
    const int32_t* tok_ids,
    const __nv_bfloat16* embeddings,
    __nv_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    cudaStream_t stream);

void launch_embed_pair(
    const __nv_bfloat16* anchor_emb,
    const __nv_bfloat16* mask_emb,
    __nv_bfloat16* out,
    int B,
    int D,
    cudaStream_t stream);

void launch_concat_taps(
    const __nv_bfloat16* taps,
    int stride,
    __nv_bfloat16* out,
    int T,
    int D,
    int n_taps,
    cudaStream_t stream);

void launch_concat_taps_batch(
    const __nv_bfloat16* taps,
    int stride,
    const int32_t* aux_idx,
    __nv_bfloat16* out,
    int T,
    int D,
    int n_taps,
    cudaStream_t stream);

void launch_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int M,
    int D,
    float eps,
    cudaStream_t stream);

void launch_add_rmsnorm(
    __nv_bfloat16* res,
    const __nv_bfloat16* add_src,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int M,
    int D,
    float eps,
    cudaStream_t stream);

void launch_head_norm_rope(
    __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int T,
    int H,
    int HD,
    int start_pos,
    const int32_t* d_start_pos,
    float theta,
    float eps,
    int use_rope,
    cudaStream_t stream);

void launch_head_norm_rope_batch(
    __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int T,
    int H,
    int HD,
    const int32_t* d_pos_arr,
    float theta,
    float eps,
    int use_rope,
    cudaStream_t stream);

void launch_store_ring_kv(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int T,
    int start_pos,
    int cap,
    int kv_dim,
    cudaStream_t stream);

void launch_store_ring_kv_batch(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache_base,
    __nv_bfloat16* v_cache_base,
    const int32_t* d_pos_arr,
    const int32_t* d_slot_arr,
    int T,
    int cap,
    int kv_dim,
    cudaStream_t stream);

void launch_grouped_dyn_conv(
    const __nv_bfloat16* x,
    const __nv_bfloat16* base_k,
    const __nv_bfloat16* dyn_k,
    __nv_bfloat16* out,
    int T,
    int D,
    int group_size,
    int kernel_size,
    int half_idx,
    cudaStream_t stream);

void launch_block_attn(
    const __nv_bfloat16* q_blk,
    const __nv_bfloat16* k_blk,
    const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    const int32_t* d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    cudaStream_t stream);

inline int select_block_attn_splits(int cap, int window_size, int head_dim) {
    if (head_dim != 128) return 1;
    if (window_size == 0 && cap >= 1024) return 16;
    if (window_size >= 512 && cap >= 512) return 8;
    return 1;
}

void launch_block_attn_splitk(
    const __nv_bfloat16* q_blk,
    const __nv_bfloat16* k_blk,
    const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    float* part_o,
    float* part_ml,
    __nv_bfloat16* out,
    const int32_t* d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int num_splits,
    cudaStream_t stream);

void launch_swiglu_inplace(
    __nv_bfloat16* gate_out,
    const __nv_bfloat16* up,
    int n,
    cudaStream_t stream);

void launch_topk_f32(
    float* logits,
    float* top_vals,
    int32_t* top_ids,
    const int32_t* draft_to_target,
    int M,
    int V,
    int K,
    cudaStream_t stream,
    int32_t id_offset = 0);

void launch_topk_bf16(
    __nv_bfloat16* logits,
    float* top_vals,
    int32_t* top_ids,
    const int32_t* draft_to_target,
    int M,
    int V,
    int K,
    cudaStream_t stream,
    int32_t id_offset = 0);

void launch_pack_topk_f32(
    const float* top_vals,
    const int32_t* top_ids,
    float* packed_out,
    int total_items,
    cudaStream_t stream);

void launch_merge_topk_f32(
    const float* all_packed,
    float* out_vals,
    int32_t* out_ids,
    int M,
    int K,
    int tp_size,
    cudaStream_t stream);

void launch_select_path(
    const int32_t* d_anchor_tok,
    const float* top_vals,
    const int32_t* top_ids,
    const __nv_bfloat16* h_sel,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t* out_drafts,
    DraftTokenDist* out_q,
    int nd,
    int sel_rank,
    int top_k,
    cudaStream_t stream,
    const DFlash2SelectParams* d_sel_params = nullptr);

void launch_select_tree(
    const int32_t* d_anchor_tok,
    const float* top_vals,
    const int32_t* top_ids,
    const __nv_bfloat16* h_sel,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    DFlash2TreeResult* out_tree,
    int nd,
    int tree_size,
    int sel_rank,
    int top_k,
    cudaStream_t stream,
    const DFlash2SelectParams* d_sel_params = nullptr);

void launch_gather_rows_bf16(
    const __nv_bfloat16* src,
    const int32_t* ids,
    __nv_bfloat16* dst,
    int M,
    int D,
    cudaStream_t stream);

void launch_gather_rows_u8(
    const uint8_t* src,
    const int32_t* ids,
    uint8_t* dst,
    int M,
    int row_bytes,
    cudaStream_t stream);

}
