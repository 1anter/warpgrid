#pragma once
#include "../dspark_sampled_chain.hpp"
#include "../gguf.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace ink::cuda_gguf {

void launch_gemv(GgmlType type, const float* x, const uint8_t* w, float* y,
                 uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream);

void launch_gemv_xbf16(GgmlType type, const uint16_t* x, const uint8_t* w, float* y,
                       uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream);

void launch_gemv_gate_up_swiglu(GgmlType type, const float* x, const uint8_t* wg, const uint8_t* wu,
                                float* y, uint32_t M, uint32_t N, uint32_t K,
                                float clamp_val, cudaStream_t stream);

void launch_grouped_gemv(GgmlType type, const float* x, const uint8_t* w, float* y,
                         uint32_t T, uint32_t G, uint32_t N, uint32_t K,
                         uint32_t group_stride_bytes, cudaStream_t stream);

void launch_moe_indexed(GgmlType type, const float* x, const uint8_t* w,
                        const int32_t* topk_ids, float* y,
                        uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                        uint32_t expert_stride_bytes, cudaStream_t stream,
                        uint32_t e_start = 0u, uint32_t e_count = 0u);

void launch_moe_down_accum(GgmlType type, const float* x, const uint8_t* w,
                           const int32_t* topk_ids, const float* topk_w, float* y,
                           uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                           uint32_t expert_stride_bytes, cudaStream_t stream,
                           uint32_t e_start = 0u, uint32_t e_count = 0u);

void launch_moe_gate_up_swiglu(GgmlType type, const float* x, const uint8_t* wg,
                               const uint8_t* wu, const int32_t* topk_ids, float* y,
                               uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                               uint32_t expert_stride_bytes, float clamp_val, cudaStream_t stream,
                               uint32_t e_start = 0u, uint32_t e_count = 0u);

void launch_mhc_expand(const float* x, float* streams, uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream);
void launch_mhc_expand(const float* x, uint16_t* streams, uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream);
void launch_bf16_stream0_to_f32(const uint16_t* streams, float* out_hidden, uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream);

void launch_rmsnorm(const float* x, const float* w, float* y, uint32_t T, uint32_t D, float eps, cudaStream_t stream);

void launch_rmsnorm_unweighted(const float* x, float* y, uint32_t T, uint32_t D, float eps, cudaStream_t stream);

void launch_rmsnorm_inv(const float* x, float* inv_out, uint32_t T, uint32_t D, float eps, cudaStream_t stream);
void launch_rmsnorm_inv(const uint16_t* x, float* inv_out, uint32_t T, uint32_t D, float eps, cudaStream_t stream);

void launch_hc_mixes(const float* raw, const float* scale, const float* base,
                     float* out_pre, float* out_post, float* out_comb,
                     uint32_t T, uint32_t hc, uint32_t sinkhorn_iters, float eps, cudaStream_t stream,
                     const float* inv_rms = nullptr);

void launch_hc_pre(const float* streams, const float* pre_w, float* out_hidden,
                   uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream);
void launch_hc_pre(const uint16_t* streams, const float* pre_w, float* out_hidden,
                   uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream);

void launch_hc_post(const float* sub, const float* residual, const float* post_w,
                    const float* comb_w, float* out_streams,
                    uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream);
void launch_hc_post(const float* sub, const uint16_t* residual, const float* post_w,
                    const float* comb_w, uint16_t* out_streams,
                    uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream);
void launch_hc_post(const uint16_t* sub_bf16, const uint16_t* residual, const float* post_w,
                    const float* comb_w, uint16_t* out_streams,
                    uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream,
                    const uint16_t* sub_peer_bf16 = nullptr);
void launch_hc_post_rmsnorm_inv_bf16(const float* sub, const uint16_t* residual,
                                     const float* post_w, const float* comb_w,
                                     uint16_t* out_streams, float* inv_out,
                                     uint32_t T, uint32_t D, uint32_t hc, float eps,
                                     cudaStream_t stream);
void launch_hc_post_rmsnorm_inv_bf16(const uint16_t* sub_bf16, const uint16_t* residual,
                                     const float* post_w, const float* comb_w,
                                     uint16_t* out_streams, float* inv_out,
                                     uint32_t T, uint32_t D, uint32_t hc, float eps,
                                     cudaStream_t stream,
                                     const uint16_t* sub_peer_bf16 = nullptr);
void launch_hc_post_rmsnorm_inv_hc_fn_bf16(const float* sub, const uint16_t* residual,
                                           const float* post_w, const float* comb_w,
                                           const uint16_t* hc_fn_bf16,
                                           uint16_t* out_streams, float* inv_out, float* hc_raw_out,
                                           uint32_t T, uint32_t D, float eps, cudaStream_t stream);
void launch_hc_post_rmsnorm_inv_hc_fn_bf16(const uint16_t* sub_bf16, const uint16_t* residual,
                                           const float* post_w, const float* comb_w,
                                           const uint16_t* hc_fn_bf16,
                                           uint16_t* out_streams, float* inv_out, float* hc_raw_out,
                                           uint32_t T, uint32_t D, float eps, cudaStream_t stream,
                                           const uint16_t* sub_peer_bf16 = nullptr);

void launch_engram_apply(float* streams, const float* ekv, const float* gate,
                         uint32_t T, uint32_t D, uint32_t hc, float eps, cudaStream_t stream);
void launch_engram_apply(uint16_t* streams, const float* ekv, const float* gate,
                         uint32_t T, uint32_t D, uint32_t hc, float eps, cudaStream_t stream);

void launch_rope_partial(float* x, uint32_t T, uint32_t start_pos, uint32_t pos_stride,
                         uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                         uint32_t n_rot, uint32_t inverse, float freq_base, cudaStream_t stream);

void launch_comp_group_reduce(const float* raw_kv, const float* raw_score, const float* norm_w,
                              float* comp_kv, uint32_t n_blocks, uint32_t ratio,
                              uint32_t head_dim, float eps, cudaStream_t stream,
                              uint32_t start_raw_pos = 0u, uint32_t raw_cap = 0u);

void launch_indexer_score_topk(const float* idx_q, const uint16_t* comp_ik, const float* idx_w,
                               float* scratch_scores, int32_t* out_topk,
                               uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
                               uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio,
                               uint32_t sliding_window, uint32_t top_k, float iw_scale, cudaStream_t stream,
                               bool force_single_cta = false,
                               const int32_t* slot_bt = nullptr, uint32_t epb = 0u);

void launch_mqa_flash_mma_prefill(const float* q, const uint16_t* kv_cache, const uint16_t* comp_kv,
                                  const int32_t* topk_sel, const float* sinks, float* out,
                                  uint32_t T, uint32_t start_pos, uint32_t n_heads,
                                  uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                  uint32_t n_rot = 0u, float freq_base = 10000.0f,
                                  const uint16_t* wo_a_suh = nullptr, uint16_t* out_xh_f16 = nullptr,
                                  uint32_t kv_ring_cap = 0u, uint32_t swa_min_pos = 0u);

void launch_mqa_sink_attn(const float* q, const uint16_t* kv_cache, const float* sinks, float* out,
                          uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                          uint32_t sliding_window, float scale, cudaStream_t stream,
                          uint32_t n_rot = 0u, float freq_base = 10000.0f,
                          const uint16_t* wo_a_suh = nullptr, uint16_t* out_xh_f16 = nullptr,
                          uint32_t kv_ring_cap = 0u, uint32_t swa_min_pos = 0u);

void launch_mqa_sink_comp_attn(const float* q, const uint16_t* kv_cache, const uint16_t* comp_kv,
                               const int32_t* topk_sel, const float* sinks, float* out,
                               uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                               uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                               uint32_t n_rot = 0u, float freq_base = 10000.0f,
                               const uint16_t* wo_a_suh = nullptr, uint16_t* out_xh_f16 = nullptr,
                               uint32_t kv_ring_cap = 0u, uint32_t swa_min_pos = 0u);

void launch_kv_write_f16(const float* src, uint16_t* kv_cache_slot, uint32_t T, uint32_t start_pos,
                         uint32_t head_dim, cudaStream_t stream, uint32_t ring_cap = 0u,
                         const int32_t* slot_bt = nullptr, uint32_t epb = 0u);

void launch_router_sqrtsoftplus_topk(const float* logits, const float* bias,
                                     int32_t* out_ids, float* out_w,
                                     uint32_t T, uint32_t E, uint32_t top_k,
                                     uint32_t has_bias, float route_scale, cudaStream_t stream,
                                     float router_top_p = 1.0f, uint32_t router_min_k = 0u,
                                     const uint8_t* image_mask = nullptr, const float* bias_vl = nullptr);

void launch_swiglu(const float* gate, const float* up, float* out, uint32_t n, float clamp_val, cudaStream_t stream);

void launch_zero(float* dst, uint32_t n, cudaStream_t stream);

void launch_argmax(const float* logits, int32_t* out_tok, uint32_t vocab_size, cudaStream_t stream);

void launch_argmax_batch_val_idx(const float* logits, float* out_val, int32_t* out_idx,
                                 uint32_t B, uint32_t local_V, uint32_t idx_offset, cudaStream_t stream);

void launch_argmax_reduce_ranks(const float* all_vals, const int32_t* all_idxs, int32_t* out_toks,
                                uint32_t B, uint32_t tp_size, cudaStream_t stream);

void launch_deinterleave_tp_logits(const float* src_ag, float* dst_logits,
                                   uint32_t B, uint32_t tp_size, uint32_t local_V, cudaStream_t stream);

void launch_hc_mean_to_tap(const float* streams, float* dst_taps, uint32_t T, uint32_t D,
                           uint32_t hc, uint32_t n_taps, uint32_t tap_idx, cudaStream_t stream);
void launch_hc_mean_to_tap(const uint16_t* streams, float* dst_taps, uint32_t T, uint32_t D,
                           uint32_t hc, uint32_t n_taps, uint32_t tap_idx, cudaStream_t stream);

void launch_dspark_kv_ring_write(const float* kv_in, float* kv_ring, uint32_t count,
                                 uint32_t start_pos, uint32_t n_swa, uint32_t head_dim, cudaStream_t stream);

void launch_dspark_mqa_sink_attn(const float* q, const float* kv_ring, const float* kv_blk,
                                 const float* sinks, float* out, uint32_t B, uint32_t n_heads,
                                 uint32_t head_dim, uint32_t anchor_pos, uint32_t n_swa,
                                 float scale, cudaStream_t stream);

void launch_markov_bias_add_bf16(const float* base_logits, const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                                 const int32_t* prev_tok_buf, float* out_logits,
                                 uint32_t vocab_size, uint32_t rank, cudaStream_t stream,
                                 uint32_t w1_vocab_size = 0u);
void launch_markov_bias_add_i8(const float* base_logits, const uint16_t* w1_bf16,
                               const int8_t* w2_i8, const float* w2_scale,
                               const int32_t* prev_tok_buf, float* out_logits,
                               uint32_t vocab_size, uint32_t rank, cudaStream_t stream,
                               uint32_t w1_vocab_size = 0u);
void launch_markov_bias_argmax_bf16(const float* base_logits, const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                                    const int32_t* prev_tok_buf, float* out_val, int32_t* out_idx,
                                    uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                    cudaStream_t stream, uint32_t w1_vocab_size = 0u);

void launch_markov_bias_argmax_bf16_batched(const float* base_logits, const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                                            const int32_t* markov_toks, float* out_val, int32_t* out_idx,
                                            uint32_t S, uint32_t L, uint32_t step_i,
                                            uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                            cudaStream_t stream, uint32_t w1_vocab_size = 0u);

void launch_quantize_bf16_to_i8_rowwise(const uint16_t* src_bf16, int8_t* dst_i8, float* dst_scale,
                                        uint32_t rows, uint32_t cols, cudaStream_t stream);

void launch_markov_bias_argmax_i8_batched(const float* base_logits, const uint16_t* w1_bf16,
                                          const int8_t* w2_i8, const float* w2_scale,
                                          const int32_t* markov_toks, float* out_val, int32_t* out_idx,
                                          uint32_t S, uint32_t L, uint32_t step_i,
                                          uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                          cudaStream_t stream, uint32_t w1_vocab_size = 0u,
                                          bool share_base = false);

// Step-0 top-3 sibling extraction (S=1, step_i=0): writes local top-3 vals/idxs + (max_v, sum_exp) in slot 3.
void launch_markov_bias_top3_i8(const float* base_logits_row0, const uint16_t* w1_bf16,
                                const int8_t* w2_i8, const float* w2_scale,
                                const int32_t* markov_toks,
                                float* out_val4, int32_t* out_idx4,
                                uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                cudaStream_t stream, uint32_t w1_vocab_size = 0u);
// Merge top-3 + log-sum-exp across tp_size ranks; writes main/sib1/sib2 roots into markov_toks[b*(L+1)+1] and probs[0..2].
void launch_markov_top3_reduce_ranks(const float* val_ag, const int32_t* idx_ag,
                                     int32_t* dst_markov_toks, float* dst_probs3,
                                     uint32_t L, uint32_t tp_size, cudaStream_t stream);

// Step-1 batched argmax for S=3 (main + 2 pos-0 siblings) plus top-2 + log-sum-exp for s=0 (pos-1 rank-2 branch).
void launch_markov_bias_step1_tree_i8(const float* base_logits, const uint16_t* w1_bf16,
                                      const int8_t* w2_i8, const float* w2_scale,
                                      const int32_t* markov_toks,
                                      float* out_val5, int32_t* out_idx5,
                                      uint32_t L, uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                      cudaStream_t stream, uint32_t w1_vocab_size = 0u);
void launch_markov_step1_tree_reduce_ranks(const float* val_ag, const int32_t* idx_ag,
                                           int32_t* dst_markov_toks, float* dst_probs_p1,
                                           uint32_t L, uint32_t tp_size, cudaStream_t stream);

void launch_markov_scatter_toks(const int32_t* src_argmax, int32_t* dst_markov_toks,
                                uint32_t S, uint32_t L, uint32_t step_i, cudaStream_t stream);

void launch_rope_partial_batched(float* x, const int32_t* d_positions, uint32_t B,
                                 uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                                 uint32_t n_rot, uint32_t inverse, float freq_base, cudaStream_t stream);

void launch_kv_write_batched(const float* kv_norm, float* kv_cache,
                             const int32_t* d_slots, const int32_t* d_positions,
                             uint32_t B, uint32_t max_seq_len, uint32_t head_dim, cudaStream_t stream);

void launch_kv_write_f16_batched(const float* kv_norm, uint16_t* kv_cache,
                                 const int32_t* d_slots, const int32_t* d_positions,
                                 uint32_t B, uint32_t max_seq_len, uint32_t head_dim, cudaStream_t stream);

void launch_mqa_sink_attn_batched(const float* q, const uint16_t* kv_cache, const float* sinks, float* out,
                                  const int32_t* d_slots, const int32_t* d_positions,
                                  uint32_t B, uint32_t max_seq_len, uint32_t n_heads, uint32_t head_dim,
                                  uint32_t sliding_window, float scale, cudaStream_t stream);

void launch_rope_partial_dpos(float* x, const int32_t* d_pos_slot, uint32_t T, uint32_t pos_stride,
                              uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                              uint32_t n_rot, uint32_t inverse, float freq_base, cudaStream_t stream,
                              const int32_t* d_tree_pos = nullptr);

void launch_kv_write_dpos(const float* src, float* kv_cache, const int32_t* d_pos_slot,
                          uint32_t T, uint32_t max_seq_len, uint32_t head_dim, cudaStream_t stream);

void launch_kv_write_f16_dpos(const float* src, uint16_t* kv_cache, const int32_t* d_pos_slot,
                              uint32_t T, uint32_t max_seq_len, uint32_t head_dim, cudaStream_t stream);

void launch_comp_group_reduce_dpos(const float* raw_kv_base, const float* raw_score_base, const float* norm_w,
                                   float* out_comp_kv, const int32_t* d_pos_slot,
                                   uint32_t T, uint32_t max_new, uint32_t max_seq_len,
                                   uint32_t ratio, uint32_t head_dim, float eps, cudaStream_t stream,
                                   const int32_t* d_tree_pos = nullptr, const int32_t* d_tree_parent = nullptr);

void launch_comp_scatter_rope_dpos(const float* new_kv, const float* new_ik,
                                   uint16_t* dst_comp_kv_base, uint16_t* dst_comp_ik_base,
                                   const int32_t* d_pos_slot, uint32_t T, uint32_t max_new,
                                   uint32_t max_comp, uint32_t ratio, uint32_t head_dim,
                                   uint32_t idx_dim, uint32_t n_rot, float freq_base, cudaStream_t stream,
                                   const int32_t* comp_bt = nullptr, uint32_t max_blocks_per_slot = 0u);

void launch_comp_group_reduce_batched(const float* raw_kv_base, const float* raw_score_base, const float* norm_w,
                                      float* out_comp_kv, const int32_t* slots, const int32_t* positions,
                                      uint32_t B, uint32_t max_seq_len, uint32_t ratio,
                                      uint32_t head_dim, float eps, cudaStream_t stream);

void launch_comp_scatter_rope_batched(const float* new_kv, const float* new_ik,
                                      uint16_t* dst_comp_kv_base, uint16_t* dst_comp_ik_base,
                                      const int32_t* slots, const int32_t* positions,
                                      uint32_t B, uint32_t max_comp, uint32_t ratio, uint32_t head_dim,
                                      uint32_t idx_dim, uint32_t n_rot, float freq_base, cudaStream_t stream,
                                      const int32_t* comp_bt = nullptr, uint32_t max_blocks_per_slot = 0u);

void launch_indexer_score_topk_dpos(const float* idx_q, const uint16_t* comp_ik_base, const float* idx_w,
                                    float* scratch_scores, int32_t* out_topk, const int32_t* d_pos_slot,
                                    uint32_t T, uint32_t max_comp, uint32_t n_idx_head, uint32_t idx_dim,
                                    uint32_t ratio, uint32_t sliding_window, uint32_t top_k,
                                    float iw_scale, cudaStream_t stream,
                                    const int32_t* d_tree_pos = nullptr, const uint8_t* d_tree_mask = nullptr,
                                    bool force_single_cta = false,
                                    const int32_t* comp_bt = nullptr, uint32_t max_blocks_per_slot = 0u);

void launch_mqa_sink_attn_dpos(const float* q, const uint16_t* kv_cache_base, const uint16_t* comp_kv_base,
                               const int32_t* topk_sel, const float* sinks, float* out,
                               const int32_t* d_pos_slot, uint32_t T, uint32_t max_seq_len,
                               uint32_t max_comp, uint32_t ratio, uint32_t n_heads, uint32_t head_dim,
                               uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                               uint32_t n_rot = 0u, float freq_base = 0.0f,
                               float* split_out_scratch = nullptr, float* split_ml_scratch = nullptr);

void launch_dspark_mqa_sink_attn_dpos(const float* q, const float* kv_ring_base, const float* kv_blk,
                                      const float* sinks, float* out, const int32_t* d_pos_slot,
                                      uint32_t B, uint32_t n_heads, uint32_t head_dim, uint32_t n_swa,
                                      float scale, cudaStream_t stream);

void launch_dspark_mqa_sink_attn_batched(const float* q, const float* kv_ring_base, const float* kv_blk,
                                         const float* sinks, float* out,
                                         const int32_t* d_slots, const int32_t* d_anchor_pos,
                                         uint32_t S, uint32_t L, uint32_t n_heads, uint32_t head_dim,
                                         uint32_t n_swa, float scale, cudaStream_t stream);

void launch_f32_to_bf16(const float* src, uint16_t* dst, size_t n, cudaStream_t stream);
void launch_copy_u4(const void* src, void* dst, size_t n_bytes, cudaStream_t stream);
void launch_bf16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t stream);
void launch_rdma_pack_bf16_signal(const float* src, uint16_t* send_arena,
                                  uint32_t elems, uint32_t slot_elems, uint32_t slot_mask,
                                  uint32_t* d_seq_counter, uint32_t* ctrl_elems, uint32_t* ctrl_doorbell,
                                  cudaStream_t stream);
void launch_rdma_wait_add_bf16(const uint16_t* send_arena, const uint16_t* recv_arena, float* dst,
                               uint32_t elems, uint32_t slot_elems, uint32_t slot_mask,
                               const uint32_t* d_seq_counter, const uint32_t* ctrl_done,
                               const uint32_t* ctrl_abort, cudaStream_t stream);
void launch_rdma_big_signal(uint32_t byte_off, uint32_t bytes, uint32_t job_mask,
                            uint32_t* d_big_seq, uint32_t* ctrl_big_jobs,
                            uint32_t* ctrl_big_doorbell, cudaStream_t stream);
void launch_rdma_big_wait(uint32_t lag, const uint32_t* d_big_seq,
                          const uint32_t* ctrl_big_done, const uint32_t* ctrl_abort,
                          cudaStream_t stream);
void launch_rdma_bcast_send_f32(const float* src0, uint32_t n0,
                                const float* src1, uint32_t n1,
                                const float* src2, uint32_t n2,
                                uint16_t* send_arena, uint32_t slot_elems, uint32_t slot_mask,
                                uint32_t* d_seq_counter, uint32_t* ctrl_elems,
                                uint32_t* ctrl_doorbell, const uint32_t* ctrl_done,
                                const uint32_t* ctrl_abort, cudaStream_t stream);
void launch_rdma_bcast_recv_f32(float* dst0, uint32_t n0,
                                float* dst1, uint32_t n1,
                                float* dst2, uint32_t n2,
                                const uint16_t* recv_arena, uint32_t slot_elems, uint32_t slot_mask,
                                uint32_t* d_seq_counter, uint32_t* ctrl_elems,
                                uint32_t* ctrl_doorbell, const uint32_t* ctrl_done,
                                const uint32_t* ctrl_abort, cudaStream_t stream);
void launch_rdma_exchange_2_f32(const float* src0, const float* src1,
                                float* dst0, float* dst1, uint32_t n, uint32_t tp_rank,
                                uint16_t* send_arena, const uint16_t* recv_arena,
                                uint32_t slot_elems, uint32_t slot_mask,
                                uint32_t* d_seq_counter, uint32_t* ctrl_elems,
                                uint32_t* ctrl_doorbell, const uint32_t* ctrl_done,
                                const uint32_t* ctrl_abort, cudaStream_t stream);
void launch_rdma_exchange_u32(const uint32_t* src, uint32_t* dst, uint32_t n_u32, uint32_t tp_rank,
                              uint16_t* send_arena, const uint16_t* recv_arena,
                              uint32_t slot_elems, uint32_t slot_mask,
                              uint32_t* d_seq_counter, uint32_t* ctrl_elems,
                              uint32_t* ctrl_doorbell, const uint32_t* ctrl_done,
                              const uint32_t* ctrl_abort, cudaStream_t stream);
void launch_dspark_confidence_f16(const float* h_norm, const uint16_t* markov_w1_bf16,
                                  const uint16_t* conf_w_f16, const int32_t* markov_toks,
                                  float* out_probs, uint32_t S, uint32_t L, uint32_t D,
                                  uint32_t rank, uint32_t vocab_size, cudaStream_t stream);
void launch_indexer_score_topk_batched(const float* idx_q, const uint16_t* comp_ik_base, const float* idx_w,
                                       float* scratch_scores, int32_t* out_topk,
                                       const int32_t* d_slots, const int32_t* d_pos, uint32_t B,
                                       uint32_t max_comp, uint32_t n_idx_head, uint32_t idx_dim,
                                       uint32_t ratio, uint32_t sliding_window, uint32_t top_k,
                                       float iw_scale, cudaStream_t stream,
                                       bool force_single_cta = false,
                                       const int32_t* comp_bt = nullptr, uint32_t max_blocks_per_slot = 0u);
void launch_mqa_sink_comp_attn_batched(const float* q, const uint16_t* kv_cache_base, const uint16_t* comp_kv_base,
                                       const int32_t* topk_sel, const float* sinks, float* out,
                                       const int32_t* d_slots, const int32_t* d_pos, uint32_t B,
                                       uint32_t max_seq_len, uint32_t max_comp, uint32_t ratio,
                                       uint32_t n_heads, uint32_t head_dim, uint32_t sliding_window,
                                       uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                       uint32_t n_rot = 0u, float freq_base = 0.0f,
                                       float* split_out_scratch = nullptr, float* split_ml_scratch = nullptr);
void launch_kv_norm_rope_write_f16_dpos(const float* kv_in, const float* norm_w,
                                        uint16_t* kv_cache_base, const int32_t* d_pos_slot,
                                        uint32_t T, uint32_t max_seq_len, uint32_t head_dim,
                                        uint32_t n_nope, uint32_t n_rot, float freq_base,
                                        float eps, cudaStream_t stream);
void launch_kv_norm_rope_write_f16_batched(const float* kv_in, const float* norm_w,
                                           uint16_t* kv_cache_base, const int32_t* d_slots,
                                           const int32_t* d_pos, uint32_t B, uint32_t max_seq_len,
                                           uint32_t head_dim, uint32_t n_nope, uint32_t n_rot,
                                           float freq_base, float eps, cudaStream_t stream);
void launch_rdma_wait_add_hc_post_bf16(const uint16_t* send_arena, const uint16_t* recv_arena,
                                       const uint16_t* residual, const float* post_w, const float* comb_w,
                                       uint16_t* out_streams, float* inv_out,
                                       uint32_t T, uint32_t D, uint32_t hc, float eps,
                                       uint32_t slot_elems, uint32_t slot_mask,
                                       const uint32_t* d_seq_counter, const uint32_t* ctrl_done,
                                       const uint32_t* ctrl_abort, cudaStream_t stream);
void launch_gather_rows_f32(const float* src, const int32_t* d_src_idx, float* dst,
                            uint32_t n_rows, uint32_t row_elems, cudaStream_t stream);
void launch_dspark_kv_ring_write_batched(const float* src, float* kv_ring_base,
                                         const int32_t* d_slots, const int32_t* d_pos,
                                         uint32_t n_rows, uint32_t n_swa, uint32_t head_dim, cudaStream_t stream);
void launch_l2_prefetch_3(const uint8_t* p0, size_t n0,
                          const uint8_t* p1, size_t n1,
                          const uint8_t* p2, size_t n2,
                          cudaStream_t stream);

// FP8 E4M3 KV cache (head_dim=512, 8 group-64 FP32 scales per row -> 544 B/row).
void launch_kv_write_fp8(const float* src, uint8_t* dst, float* dst_scales,
                         uint32_t T, uint32_t start_pos, uint32_t head_dim, cudaStream_t stream,
                         uint32_t ring_cap = 0u,
                         const int32_t* slot_bt = nullptr, uint32_t epb = 0u);
void launch_kv_norm_rope_write_fp8_dpos(const float* kv_in, const float* norm_w,
                                        uint8_t* kv_cache_base, float* kv_scales_base,
                                        const int32_t* d_pos_slot,
                                        uint32_t T, uint32_t max_seq_len, uint32_t head_dim,
                                        uint32_t n_nope, uint32_t n_rot, float freq_base,
                                        float eps, cudaStream_t stream,
                                        const int32_t* d_tree_pos = nullptr);
void launch_kv_norm_rope_write_fp8_batched(const float* kv_in, const float* norm_w,
                                           uint8_t* kv_cache_base, float* kv_scales_base,
                                           const int32_t* d_slots, const int32_t* d_pos,
                                           uint32_t B, uint32_t max_seq_len, uint32_t head_dim,
                                           uint32_t n_nope, uint32_t n_rot, float freq_base,
                                           float eps, cudaStream_t stream);
void launch_comp_scatter_rope_fp8_dpos(const float* new_kv, const float* new_ik,
                                       uint8_t* dst_comp_kv_base, float* dst_comp_scales_base,
                                       uint16_t* dst_comp_ik_base,
                                       const int32_t* d_pos_slot, uint32_t T, uint32_t max_new,
                                       uint32_t max_comp, uint32_t ratio, uint32_t head_dim,
                                       uint32_t idx_dim, uint32_t n_rot, float freq_base, cudaStream_t stream,
                                       const int32_t* d_tree_pos = nullptr,
                                       const int32_t* comp_bt = nullptr, uint32_t max_blocks_per_slot = 0u);
void launch_comp_scatter_rope_fp8_batched(const float* new_kv, const float* new_ik,
                                          uint8_t* dst_comp_kv_base, float* dst_comp_scales_base,
                                          uint16_t* dst_comp_ik_base,
                                          const int32_t* d_slots, const int32_t* d_pos, uint32_t B,
                                          uint32_t max_comp, uint32_t ratio, uint32_t head_dim,
                                          uint32_t idx_dim, uint32_t n_rot, float freq_base, cudaStream_t stream,
                                          const int32_t* comp_bt = nullptr, uint32_t max_blocks_per_slot = 0u);
void launch_mqa_sink_attn_fp8(const float* q, const uint8_t* kv_cache, const float* kv_scales,
                              const float* sinks, float* out,
                              uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                              uint32_t sliding_window, float scale, cudaStream_t stream,
                              uint32_t n_rot = 0u, float freq_base = 0.0f,
                              const uint16_t* wo_a_suh = nullptr, uint16_t* out_xh_f16 = nullptr,
                              uint32_t kv_ring_cap = 0u, bool q_is_bf16 = false,
                              uint32_t swa_min_pos = 0u);
void launch_mqa_sink_comp_attn_fp8(const float* q, const uint8_t* kv_cache, const float* kv_scales,
                                   const uint8_t* comp_kv, const float* comp_scales,
                                   const int32_t* topk_sel, const float* sinks, float* out,
                                   uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                                   uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                   uint32_t n_rot = 0u, float freq_base = 0.0f,
                                   const uint16_t* wo_a_suh = nullptr, uint16_t* out_xh_f16 = nullptr,
                                   uint32_t kv_ring_cap = 0u, bool q_is_bf16 = false,
                                   uint32_t swa_min_pos = 0u);
void launch_mqa_sink_attn_dpos_fp8(const float* q, const uint8_t* kv_cache_base, const float* kv_scales_base,
                                   const uint8_t* comp_kv_base, const float* comp_scales_base,
                                   const int32_t* topk_sel, const float* sinks, float* out,
                                   const int32_t* d_pos_slot, uint32_t T, uint32_t max_seq_len,
                                   uint32_t max_comp, uint32_t ratio, uint32_t n_heads, uint32_t head_dim,
                                   uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                   uint32_t n_rot = 0u, float freq_base = 0.0f,
                                   float* split_out_scratch = nullptr, float* split_ml_scratch = nullptr,
                                   const int32_t* d_tree_pos = nullptr, const uint8_t* d_tree_mask = nullptr);

// Compact winning sibling KV rows [anchor_pos + src_off .. +count) down to [anchor_pos + 1 .. +count).
void launch_compact_kv_fp8(uint8_t* kv_cache_base, float* kv_scales_base,
                           float* comp_raw_kv_base, float* comp_raw_score_base,
                           uint32_t slot, uint32_t kv_ring_cap,
                           uint32_t anchor_pos, uint32_t src_off, uint32_t count,
                           cudaStream_t stream, uint32_t comp_raw_cap = 0u);
void launch_mqa_sink_comp_attn_batched_fp8(const float* q, const uint8_t* kv_cache_base, const float* kv_scales_base,
                                           const uint8_t* comp_kv_base, const float* comp_scales_base,
                                           const int32_t* topk_sel, const float* sinks, float* out,
                                           const int32_t* d_slots, const int32_t* d_pos, uint32_t B,
                                           uint32_t max_seq_len, uint32_t max_comp, uint32_t ratio,
                                           uint32_t n_heads, uint32_t head_dim, uint32_t sliding_window,
                                           uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                           uint32_t n_rot = 0u, float freq_base = 0.0f,
                                           float* split_out_scratch = nullptr, float* split_ml_scratch = nullptr);

// Device-side BF16 embedding lookup + verify->commit->draft chaining helpers.
void launch_embed_bf16_to_f32(const uint16_t* embed_bf16, const int32_t* d_toks, float* out_f32,
                              uint32_t T, uint32_t D, uint32_t vocab_size, cudaStream_t stream);
void launch_verify_accept_prepare_draft(const int32_t* d_verify_in, const int32_t* d_verify_out,
                                        int32_t* d_out_emitted, int32_t* d_pos_slot,
                                        int32_t* d_markov_toks, int32_t* d_embed_toks,
                                        uint32_t cur_k, int32_t start_pos, int32_t slot_id,
                                        uint32_t next_B, int32_t mask_token_id, cudaStream_t stream,
                                        uint32_t sib0_off = 0u, uint32_t sib0_len = 0u,
                                        uint32_t sib1_off = 0u, uint32_t sib1_len = 0u,
                                        uint32_t sib0_depth = 0u, uint32_t sib1_depth = 0u);
void launch_dspark_kv_ring_write_dcount(const float* src_kv, float* kv_ring_slot,
                                        const int32_t* d_count, uint32_t max_count,
                                        uint32_t start_pos, uint32_t n_swa, uint32_t head_dim,
                                        cudaStream_t stream);
void launch_batch_verify_accept_prepare_draft(const int32_t* d_verify_in, const int32_t* d_verify_out,
                                              const int32_t* d_seq_meta, int32_t* d_out_emitted,
                                              int32_t* d_batch_slots, int32_t* d_batch_pos,
                                              int32_t* d_markov_toks, int32_t* d_embed_toks,
                                              uint32_t S, uint32_t next_L, int32_t mask_token_id,
                                              cudaStream_t stream);
void launch_dspark_kv_ring_write_ragged_dcount(const float* src_kv, float* kv_ring_base,
                                               const int32_t* d_seq_meta, const int32_t* d_emitted,
                                               uint32_t S, uint32_t max_L, uint32_t n_swa,
                                               uint32_t head_dim, cudaStream_t stream);

// Fused 1-kernel mHC boundary (T <= 8, hc_mult == 4, BF16 hc_fn): GEMV + Sinkhorn hc_mixes with self-resetting atomic ticket.
void launch_gemv_xbf16_hc_mixes(const uint16_t* streams, const uint8_t* fn_bf16,
                                const float* scale, const float* base, const float* inv_rms,
                                float* out_pre, float* out_post, float* out_comb,
                                uint32_t T, uint32_t K, uint32_t sinkhorn_iters, float hc_eps,
                                cudaStream_t stream);

// Copy contiguous column slice [col_off .. col_off + local_K) of each row [T, full_K] into [T, local_K].
void launch_slice_cols_f32(const float* src, float* dst, uint32_t T, uint32_t full_K,
                           uint32_t local_K, uint32_t col_off, cudaStream_t stream);

// Remap routed expert IDs to packed static-hot IDs [0..n_hot) and optional dynamic VRAM cache IDs
// [n_hot..n_hot+dyn_slots) -> [0..dyn_slots), flagging out_cold_flag only on genuine misses (< 0),
// and optionally incrementing per-layer online hit counters and dynamic VRAM hit counters.
// CUDA-graph safe (reads mutable device indirection table at a fixed address).
void launch_cold_moe_remap_ids(const int32_t* topk_ids, const int32_t* expert_to_slot,
                               int32_t* out_hot_ids, uint32_t* out_cold_flag,
                               uint64_t* layer_hit_counts,
                               uint32_t n_slots, uint32_t n_experts,
                               cudaStream_t stream,
                               int32_t* out_dyn_ids = nullptr,
                               uint32_t n_hot = 0u,
                               uint32_t* out_dyn_hit_count = nullptr,
                               uint32_t* out_dyn_slot_hits = nullptr,
                               uint32_t* out_first_miss_layer = nullptr,
                               uint32_t layer_idx = 0u);

void launch_dspark_pack_topk_rows(const void* d_sums, const void* d_cands, uint32_t cand_stride,
                                  DsparkTopKShardRow* d_out_rows, uint32_t M, cudaStream_t stream);
void launch_dspark_sampled_verify_prepare_draft(
    const DsparkTopKShardRow* d_shards_ag,
    int num_shards,
    int T,
    int vocab_size,
    float temp,
    float top_p,
    int top_k,
    uint64_t step_seed,
    const DsparkDist* d_draft_q,
    const int32_t* d_verify_in,
    int32_t* d_out_emitted,
    int32_t* d_pos_slot,
    int32_t* d_markov_toks,
    int32_t* d_embed_toks,
    DsparkChainedSampledResult* d_res,
    int32_t start_pos,
    int32_t slot_id,
    uint32_t next_B,
    int32_t mask_token_id,
    cudaStream_t stream);
void launch_dspark_sampled_markov_step(
    const DsparkTopKShardRow* d_shards_ag,
    int num_shards,
    int vocab_size,
    float temp,
    float top_p,
    int top_k,
    uint64_t step_seed,
    uint32_t step_i,
    DsparkDist* d_draft_q,
    int32_t* d_markov_toks,
    DsparkChainedSampledResult* d_res,
    cudaStream_t stream);

}
