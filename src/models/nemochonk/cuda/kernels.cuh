#pragma once
#include "sampling.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

void launch_nemochonk_embed_broadcast(
    const int32_t* tok_ids,
    const __nv_bfloat16* tok_emb,
    __nv_bfloat16* streams,
    int T,
    int dim,
    int num_residuals,
    cudaStream_t stream);

void launch_nemochonk_wide_residual_read_rmsnorm(
    const __nv_bfloat16* streams,
    const float* read_logit,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    int T,
    int dim,
    int num_residuals,
    float eps,
    cudaStream_t stream);

void launch_nemochonk_wide_residual_read(
    const __nv_bfloat16* streams,
    const float* read_logit,
    __nv_bfloat16* out,
    int T,
    int dim,
    int num_residuals,
    cudaStream_t stream);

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
    cudaStream_t stream);

void launch_nemochonk_bf16_gemv(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N,
    int K,
    cudaStream_t stream);

void launch_nemochonk_bf16_gemv_f32(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    float* y,
    int N,
    int K,
    cudaStream_t stream);

void launch_nemochonk_mxfp8_linear(
    const __nv_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    __nv_bfloat16* y,
    int T,
    int N,
    int K,
    cudaStream_t stream);

void launch_nemochonk_mxfp8_linear_f32(
    const __nv_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    float* y,
    int T,
    int N,
    int K,
    cudaStream_t stream);

void launch_nemochonk_mxfp8_dequant_bf16(
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream);

void launch_nemochonk_gdp_conv1d_silu_batch(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_conv,
    __nv_bfloat16* const* conv_state_ptrs,
    const int32_t* d_slots,
    __nv_bfloat16* x_out,
    int B,
    int C,
    int kernel_size,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

void launch_nemochonk_mtp_tap_ring_push_batch(
    const __nv_bfloat16* d_e3_taps,
    const __nv_bfloat16* d_h_final,
    __nv_bfloat16* const* d_ring_ptrs,
    const int32_t* d_slots,
    const int32_t* d_write_indices,
    int B,
    int D,
    bool has_3tap,
    cudaStream_t stream);

void launch_nemochonk_mtp_tap_ring_extract_h(
    const __nv_bfloat16* d_ring_base,
    __nv_bfloat16* d_out_h,
    int ring_start,
    int N,
    int D,
    bool has_3tap,
    cudaStream_t stream);

void launch_nemochonk_gdp_conv1d_silu(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_conv,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* x_out,
    int T,
    int C,
    int kernel_size,
    cudaStream_t stream,
    __nv_bfloat16* conv_ckpts = nullptr);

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
    float* ssm_ckpts = nullptr);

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
    __nv_bfloat16* conv_ckpts);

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
    float* ssm_ckpts);

void launch_nemochonk_gdp_gated_rmsnorm(
    const __nv_bfloat16* y_in,
    const __nv_bfloat16* gate_in,
    const __nv_bfloat16* o_norm_w,
    __nv_bfloat16* out,
    int T,
    int n_heads,
    int d_v,
    float eps,
    cudaStream_t stream);

void launch_nemochonk_clamped_relu2_bf16(
    __nv_bfloat16* x,
    int n_elems,
    float clamp_scale,
    cudaStream_t stream);

void launch_nemochonk_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int T,
    int dim,
    float eps,
    cudaStream_t stream);

void launch_nemochonk_f32_to_bf16(
    const float* x,
    __nv_bfloat16* y,
    int n_elems,
    cudaStream_t stream);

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
    int32_t* topk_slot_ids = nullptr,
    int e_start = 0,
    int e_count = 0);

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
    cudaStream_t stream);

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
    float* y_lat_f32 = nullptr,
    bool accumulate = false);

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
    cudaStream_t stream);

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
    const int32_t* d_num_active = nullptr);

void launch_nemochonk_argmax_f32(
    const float* logits,
    int32_t* out_id,
    int vocab_size,
    cudaStream_t stream);

void launch_nemochonk_argmax_f32_local(
    const float* logits,
    float* out_pair,
    int vocab_local,
    int vocab_start,
    cudaStream_t stream);

void launch_nemochonk_argmax_pair_reduce(
    const float* all_pairs,
    int32_t* out_id,
    int tp_size,
    cudaStream_t stream);

void launch_nemochonk_argmax_f32_batch(
    const float* logits,
    int32_t* out_ids,
    int T,
    int vocab_size,
    cudaStream_t stream);

void launch_nemochonk_argmax_f32_local_batch(
    const float* logits,
    float* out_pairs,
    int T,
    int vocab_local,
    int vocab_start,
    cudaStream_t stream);

void launch_nemochonk_argmax_pair_reduce_batch(
    const float* all_pairs,
    int32_t* out_ids,
    int T,
    int tp_size,
    cudaStream_t stream);

void launch_nemochonk_embed_rows(
    const int32_t* tok_ids,
    const __nv_bfloat16* tok_emb,
    __nv_bfloat16* out,
    int T,
    int dim,
    cudaStream_t stream);

void launch_nemochonk_concat_2d_bf16(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int T,
    int dim,
    cudaStream_t stream);

void launch_nemochonk_residual_add_bf16(
    __nv_bfloat16* res,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    int n_elems,
    cudaStream_t stream);

void launch_nemochonk_rdma_send_bf16_signal(
    const uint16_t* src,
    uint16_t* send_arena,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    uint32_t* d_seq_counter,
    uint32_t* ctrl_elems,
    uint32_t* ctrl_doorbell,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

void launch_nemochonk_mtp_tree_select_step1(
    const float* d_top_vals,
    const int32_t* d_top_ids,
    int32_t* d_step2_tok,
    DFlash2TreeResult* d_tree,
    const DFlash2SelectParams* d_sel,
    int tree_size,
    int top_k_in,
    cudaStream_t stream);

void launch_nemochonk_mtp_tree_select_step2(
    const float* d_top_vals,
    const int32_t* d_top_ids,
    DFlash2TreeResult* d_tree,
    const DFlash2SelectParams* d_sel,
    int tree_size,
    int top_k_in,
    cudaStream_t stream);

void launch_nemochonk_mtp_sample_step(
    const float* d_top_vals,
    const int32_t* d_top_ids,
    int32_t* d_out_tok,
    DraftTokenDist* d_out_q,
    const DFlash2SelectParams* d_sel,
    int step_idx,
    int top_k_in,
    cudaStream_t stream);

void launch_nemochonk_q4_linear_f32(
    const __nv_bfloat16* x,
    const uint8_t* w_q4,
    const uint16_t* w_sc_f16,
    float* y_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream);

void launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    int T,
    int D,
    int tap_slot,
    float eps,
    cudaStream_t stream);

void launch_nemochonk_eagle3_build_hcat_bf16(
    const __nv_bfloat16* taps,
    const __nv_bfloat16* h_final,
    __nv_bfloat16* h_cat,
    int T,
    int D,
    float eps,
    cudaStream_t stream);

void launch_nemochonk_map_ids_i32(
    int32_t* ids,
    const int32_t* row_to_vocab,
    int count,
    cudaStream_t stream);

}
