#pragma once
#include "sampling.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {

void launch_nemochonk_embed_broadcast(
    const int32_t* tok_ids,
    const __hip_bfloat16* tok_emb,
    __hip_bfloat16* streams,
    int T,
    int dim,
    int num_residuals,
    hipStream_t stream);

void launch_nemochonk_wide_residual_read_rmsnorm(
    const __hip_bfloat16* streams,
    const float* read_logit,
    const __hip_bfloat16* norm_w,
    __hip_bfloat16* out,
    int T,
    int dim,
    int num_residuals,
    float eps,
    hipStream_t stream);

void launch_nemochonk_wide_residual_read(
    const __hip_bfloat16* streams,
    const float* read_logit,
    __hip_bfloat16* out,
    int T,
    int dim,
    int num_residuals,
    hipStream_t stream);

void launch_nemochonk_wide_residual_read_rmsnorm_dual(
    const __hip_bfloat16* streams,
    const float* read_logit0,
    const __hip_bfloat16* norm_w0,
    __hip_bfloat16* out0,
    const float* read_logit1,
    const __hip_bfloat16* norm_w1,
    __hip_bfloat16* out1,
    int T,
    int dim,
    int num_residuals,
    float eps,
    hipStream_t stream);

void launch_nemochonk_wide_residual_write(
    __hip_bfloat16* streams,
    const __hip_bfloat16* update,
    const __hip_bfloat16* extra_update,
    const float* write_logit,
    const float* retention_logit,
    int T,
    int dim,
    int num_residuals,
    float max_forget,
    hipStream_t stream);

void launch_nemochonk_bf16_gemv(
    const __hip_bfloat16* x,
    const __hip_bfloat16* W,
    __hip_bfloat16* y,
    int N,
    int K,
    hipStream_t stream);

void launch_nemochonk_bf16_gemv_f32(
    const __hip_bfloat16* x,
    const __hip_bfloat16* W,
    float* y,
    int N,
    int K,
    hipStream_t stream);

void launch_nemochonk_bf16_linear(
    const __hip_bfloat16* x,
    const __hip_bfloat16* W,
    __hip_bfloat16* y,
    int T,
    int N,
    int K,
    hipStream_t stream,
    bool apply_clamped_relu2 = false,
    float clamp_scale = 16.0f);

void launch_nemochonk_bf16_linear_f32(
    const __hip_bfloat16* x,
    const __hip_bfloat16* W,
    float* y,
    int T,
    int N,
    int K,
    hipStream_t stream);

void launch_nemochonk_mxfp8_linear(
    const __hip_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    __hip_bfloat16* y,
    int T,
    int N,
    int K,
    hipStream_t stream,
    bool apply_clamped_relu2 = false,
    float clamp_scale = 16.0f);

void launch_nemochonk_mxfp8_linear_f32(
    const __hip_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    float* y,
    int T,
    int N,
    int K,
    hipStream_t stream);

void launch_nemochonk_mxfp8_dequant_bf16(
    const uint8_t* W_fp8,
    const float* W_scale_f32,
    const uint8_t* W_scale_u8,
    __hip_bfloat16* out_bf16,
    int N,
    int K,
    hipStream_t stream);

void launch_nemochonk_gdp_conv1d_silu_batch(
    const __hip_bfloat16* x_in,
    const __hip_bfloat16* w_conv,
    __hip_bfloat16* const* conv_state_ptrs,
    const int32_t* d_slots,
    __hip_bfloat16* x_out,
    int B,
    int C,
    int kernel_size,
    hipStream_t stream);

void launch_nemochonk_gdp_recurrence_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    const __hip_bfloat16* decay_in,
    const __hip_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    float* const* ssm_state_ptrs,
    const int32_t* d_slots,
    __hip_bfloat16* out,
    int B,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream);

void launch_nemochonk_gdp_conv1d_silu_ragged_batch(
    const __hip_bfloat16* x_in,
    const __hip_bfloat16* w_conv,
    __hip_bfloat16* const* conv_state_ptrs,
    __hip_bfloat16* const* conv_ckpt_ptrs,
    const int32_t* d_slots,
    const int32_t* d_offsets,
    const int32_t* d_lens,
    __hip_bfloat16* x_out,
    int B,
    int C,
    int kernel_size,
    hipStream_t stream);

void launch_nemochonk_gdp_recurrence_ragged_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    const __hip_bfloat16* decay_in,
    const __hip_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    float* const* ssm_state_ptrs,
    float* const* ssm_ckpt_ptrs,
    const int32_t* d_slots,
    const int32_t* d_offsets,
    const int32_t* d_lens,
    __hip_bfloat16* out,
    int B,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream);

void launch_nemochonk_mtp_tap_ring_push_batch(
    const __hip_bfloat16* d_e3_taps,
    const __hip_bfloat16* d_h_final,
    __hip_bfloat16* const* d_ring_ptrs,
    const int32_t* d_slots,
    const int32_t* d_write_indices,
    int B,
    int D,
    bool has_3tap,
    hipStream_t stream);

void launch_nemochonk_mtp_tap_ring_extract_h(
    const __hip_bfloat16* d_ring_base,
    __hip_bfloat16* d_out_h,
    int ring_start,
    int N,
    int D,
    bool has_3tap,
    hipStream_t stream);

void launch_nemochonk_gdp_conv1d_silu(
    const __hip_bfloat16* x_in,
    const __hip_bfloat16* w_conv,
    __hip_bfloat16* conv_state,
    __hip_bfloat16* x_out,
    int T,
    int C,
    int kernel_size,
    hipStream_t stream,
    __hip_bfloat16* conv_ckpts = nullptr);

void launch_nemochonk_gdp_conv1d_silu_qkv(
    const __hip_bfloat16* q_in,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* w_q,
    const __hip_bfloat16* w_k,
    const __hip_bfloat16* w_v,
    __hip_bfloat16* st_q,
    __hip_bfloat16* st_k,
    __hip_bfloat16* st_v,
    __hip_bfloat16* q_out,
    __hip_bfloat16* k_out,
    __hip_bfloat16* v_out,
    int T,
    int Cq,
    int Ck,
    int Cv,
    int kernel_size,
    hipStream_t stream,
    __hip_bfloat16* ck_q = nullptr,
    __hip_bfloat16* ck_k = nullptr,
    __hip_bfloat16* ck_v = nullptr);

void launch_nemochonk_gdp_conv1d_silu_qkv_batch(
    const __hip_bfloat16* q_in,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* w_q,
    const __hip_bfloat16* w_k,
    const __hip_bfloat16* w_v,
    __hip_bfloat16* const* st_q_ptrs,
    __hip_bfloat16* const* st_k_ptrs,
    __hip_bfloat16* const* st_v_ptrs,
    const int32_t* d_slots,
    __hip_bfloat16* q_out,
    __hip_bfloat16* k_out,
    __hip_bfloat16* v_out,
    int B,
    int Cq,
    int Ck,
    int Cv,
    int kernel_size,
    hipStream_t stream);

void launch_nemochonk_split_4_bf16(
    const __hip_bfloat16* src,
    __hip_bfloat16* dst0,
    __hip_bfloat16* dst1,
    __hip_bfloat16* dst2,
    __hip_bfloat16* dst3,
    int T,
    int c0,
    int c1,
    int c2,
    int c3,
    hipStream_t stream);

void launch_nemochonk_split_2_bf16(
    const __hip_bfloat16* src,
    __hip_bfloat16* dst0,
    __hip_bfloat16* dst1,
    int T,
    int c0,
    int c1,
    hipStream_t stream);

void launch_nemochonk_gdp_recurrence(
    const __hip_bfloat16* q,
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    const __hip_bfloat16* decay_in,
    const __hip_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    float* ssm_state,
    __hip_bfloat16* out,
    int T,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream,
    float* ssm_ckpts = nullptr);

void launch_nemochonk_gdp_gated_rmsnorm(
    const __hip_bfloat16* y_in,
    const __hip_bfloat16* gate_in,
    const __hip_bfloat16* o_norm_w,
    __hip_bfloat16* out,
    int T,
    int n_heads,
    int d_v,
    float eps,
    hipStream_t stream);

void launch_nemochonk_clamped_relu2_bf16(
    __hip_bfloat16* x,
    int n_elems,
    float clamp_scale,
    hipStream_t stream);

void launch_nemochonk_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* y,
    int T,
    int dim,
    float eps,
    hipStream_t stream);

void launch_nemochonk_f32_to_bf16(
    const float* x,
    __hip_bfloat16* y,
    int n_elems,
    hipStream_t stream);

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
    hipStream_t stream,
    int32_t* topk_slot_ids = nullptr,
    int e_start = 0,
    int e_count = 0);

void launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
    const __hip_bfloat16* h_lat,
    const int32_t* slot_ids,
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    __hip_bfloat16* inter_out,
    int T,
    int topk,
    int I,
    int D_lat,
    float clamp_scale,
    hipStream_t stream);

void launch_nemochonk_mxfp4_expert_w2_accum(
    const __hip_bfloat16* inter_in,
    const int32_t* slot_ids,
    const float* topk_wts,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    __hip_bfloat16* y_lat,
    int T,
    int topk,
    int D_lat,
    int I,
    hipStream_t stream,
    float* y_lat_f32 = nullptr,
    bool accumulate = false);

void launch_nemochonk_moe_group_tokens(
    const int32_t* slot_ids,
    int32_t* expert_offsets,
    int32_t* sorted_pairs,
    int T,
    int topk,
    int num_experts,
    hipStream_t stream);

void launch_nemochonk_moe_group_tokens_compact(
    const int32_t* slot_ids,
    int32_t* active_experts,
    int32_t* active_offsets,
    int32_t* sorted_pairs,
    int32_t* num_active,
    int T,
    int topk,
    int num_experts,
    hipStream_t stream);

void launch_nemochonk_mxfp4_expert_w1_grouped_small(
    const __hip_bfloat16* h_lat,
    const int32_t* active_experts,
    const int32_t* active_offsets,
    const int32_t* sorted_pairs,
    const int32_t* num_active,
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    __hip_bfloat16* inter_out,
    int max_active,
    int topk,
    int I,
    int D_lat,
    float clamp_scale,
    hipStream_t stream);

void launch_nemochonk_mxfp4_expert_w2_grouped_small(
    const __hip_bfloat16* inter_in,
    const int32_t* active_experts,
    const int32_t* active_offsets,
    const int32_t* sorted_pairs,
    const int32_t* num_active,
    const float* topk_wts,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    float* y_lat_f32,
    __hip_bfloat16* y_lat,
    int T,
    int max_active,
    int topk,
    int D_lat,
    int I,
    hipStream_t stream,
    bool accumulate = false);

void launch_nemochonk_mxfp4_expert_w1_grouped(
    const __hip_bfloat16* h_lat,
    const int32_t* expert_offsets,
    const int32_t* sorted_pairs,
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    __hip_bfloat16* inter_out,
    int num_experts,
    int topk,
    int I,
    int D_lat,
    float clamp_scale,
    hipStream_t stream);

void launch_nemochonk_mxfp4_expert_w2_grouped(
    const __hip_bfloat16* inter_in,
    const int32_t* expert_offsets,
    const int32_t* sorted_pairs,
    const float* topk_wts,
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    float* y_lat_f32,
    __hip_bfloat16* y_lat,
    int T,
    int num_experts,
    int topk,
    int D_lat,
    int I,
    hipStream_t stream,
    bool accumulate = false);

void launch_nemochonk_argmax_f32(
    const float* logits,
    int32_t* out_id,
    int vocab_size,
    hipStream_t stream);

void launch_nemochonk_argmax_f32_batch(
    const float* logits,
    int32_t* out_ids,
    int T,
    int vocab_size,
    hipStream_t stream);

void launch_nemochonk_embed_rows(
    const int32_t* tok_ids,
    const __hip_bfloat16* tok_emb,
    __hip_bfloat16* out,
    int T,
    int dim,
    hipStream_t stream);

void launch_nemochonk_concat_2d_bf16(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    __hip_bfloat16* out,
    int T,
    int dim,
    hipStream_t stream);

void launch_nemochonk_residual_add_bf16(
    __hip_bfloat16* res,
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    int n_elems,
    hipStream_t stream);

void launch_nemochonk_mtp_greedy_accept_and_setup(
    const int32_t* d_tok_ids,
    const int32_t* d_verify_argmax,
    const int32_t* d_verify_pos,
    const __hip_bfloat16* d_verify_h,
    int32_t* d_acc,
    int32_t* d_emitted,
    int32_t* d_next_anchor,
    int32_t* d_next_mtp_pos,
    __hip_bfloat16* d_last_hidden,
    int T,
    int next_B,
    int D,
    hipStream_t stream);

void launch_nemochonk_gdp_rollback_from_device(
    const int32_t* d_acc,
    int T,
    int num_gdp_blocks,
    __hip_bfloat16* const* d_gdp_q,
    const __hip_bfloat16* const* d_ckpt_q,
    int q_elems,
    __hip_bfloat16* const* d_gdp_k,
    const __hip_bfloat16* const* d_ckpt_k,
    int k_elems,
    __hip_bfloat16* const* d_gdp_v,
    const __hip_bfloat16* const* d_ckpt_v,
    int v_elems,
    float* const* d_gdp_ssm,
    const float* const* d_ckpt_ssm,
    int ssm_elems,
    hipStream_t stream);

void launch_nemochonk_gdp_conv1d_silu_tree(
    const __hip_bfloat16* x_in,
    const __hip_bfloat16* w_conv,
    const __hip_bfloat16* conv_state,
    __hip_bfloat16* x_out,
    const int32_t* d_parent,
    int T,
    int C,
    int kernel_size,
    hipStream_t stream,
    __hip_bfloat16* conv_ckpts);

void launch_nemochonk_gdp_recurrence_tree(
    const __hip_bfloat16* q,
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    const __hip_bfloat16* decay_in,
    const __hip_bfloat16* beta_in,
    const float* A_log,
    const float* dt_bias,
    const float* ssm_state,
    __hip_bfloat16* out,
    const int32_t* d_parent,
    int T,
    int n_heads,
    int d_k,
    int d_v,
    int num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream,
    float* ssm_ckpts);

void launch_nemochonk_mtp_tree_select_step0(
    const int32_t* d_anchor_tok,
    const float* d_top_vals,
    const int32_t* d_top_ids,
    const __hip_bfloat16* d_h0,
    int32_t* d_step1_toks,
    __hip_bfloat16* d_step1_h,
    DFlash2TreeResult* d_tree,
    const DFlash2SelectParams* d_sel,
    int tree_size,
    int top_k_in,
    int D,
    hipStream_t stream);

void launch_nemochonk_mtp_tree_select_step1(
    const float* d_top_vals,
    const int32_t* d_top_ids,
    int32_t* d_step2_tok,
    DFlash2TreeResult* d_tree,
    const DFlash2SelectParams* d_sel,
    int tree_size,
    int top_k_in,
    hipStream_t stream);

void launch_nemochonk_mtp_tree_select_step2(
    const float* d_top_vals,
    const int32_t* d_top_ids,
    DFlash2TreeResult* d_tree,
    const DFlash2SelectParams* d_sel,
    int tree_size,
    int top_k_in,
    hipStream_t stream);

void launch_nemochonk_mtp_sample_step(
    const float* d_top_vals,
    const int32_t* d_top_ids,
    int32_t* d_out_tok,
    DraftTokenDist* d_out_q,
    const DFlash2SelectParams* d_sel,
    int step_idx,
    int top_k_in,
    hipStream_t stream);

void launch_nemochonk_quantize_bf16_to_mxfp4(
    const __hip_bfloat16* w_bf16,
    uint8_t* w_mxfp4,
    uint8_t* w_scale_e8m0,
    int N,
    int K,
    hipStream_t stream);

void launch_nemochonk_quantize_mxfp8_to_mxfp4(
    const uint8_t* w_fp8,
    const float* w_scale_f32,
    const uint8_t* w_scale_u8,
    uint8_t* w_mxfp4,
    uint8_t* w_scale_e8m0,
    int N,
    int K,
    hipStream_t stream);

void launch_nemochonk_mxfp4_linear(
    const __hip_bfloat16* x,
    const uint8_t* w_mxfp4,
    const uint8_t* w_scale_e8m0,
    __hip_bfloat16* y,
    int T,
    int N,
    int K,
    hipStream_t stream,
    bool apply_clamped_relu2 = false,
    float clamp_scale = 0.0f);

void launch_nemochonk_q4_linear_f32(
    const __hip_bfloat16* x,
    const uint8_t* w_q4,
    const uint16_t* w_sc_f16,
    float* y_f32,
    int M,
    int N,
    int K,
    hipStream_t stream);

void launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(
    const __hip_bfloat16* src,
    __hip_bfloat16* dst,
    int T,
    int D,
    int tap_slot,
    float eps,
    hipStream_t stream);

void launch_nemochonk_eagle3_build_hcat_bf16(
    const __hip_bfloat16* taps,
    const __hip_bfloat16* h_final,
    __hip_bfloat16* h_cat,
    int T,
    int D,
    float eps,
    hipStream_t stream);

void launch_nemochonk_map_ids_i32(
    int32_t* ids,
    const int32_t* row_to_vocab,
    int count,
    hipStream_t stream);

}
