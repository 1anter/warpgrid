#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {
namespace rocm_ds41 {

void launch_rmsnorm(const float* x, const float* w, float* y, uint32_t T, uint32_t D, float eps, hipStream_t stream);
void launch_rmsnorm_unweighted(const float* x, float* y, uint32_t T, uint32_t D, float eps, hipStream_t stream);
void launch_rmsnorm_inv_bf16(const uint16_t* x, float* inv_out, uint32_t T, uint32_t D, float eps, hipStream_t stream);

void launch_mhc_expand_bf16(const float* x, uint16_t* streams, uint32_t T, uint32_t D, uint32_t hc, hipStream_t stream);
void launch_bf16_stream0_to_f32(const uint16_t* streams, float* out_hidden, uint32_t T, uint32_t D, uint32_t hc, hipStream_t stream);

void launch_hc_mixes(const float* raw, const float* scale, const float* base,
                     float* out_pre, float* out_post, float* out_comb,
                     uint32_t T, uint32_t hc, uint32_t sinkhorn_iters, float eps,
                     hipStream_t stream, const float* inv_rms = nullptr);

void launch_hc_pre_bf16(const uint16_t* streams, const float* pre_w, float* out_hidden,
                        uint32_t T, uint32_t D, uint32_t hc, hipStream_t stream);

void launch_hc_post_bf16(const float* sub, const uint16_t* residual, const float* post_w,
                         const float* comb_w, uint16_t* out_streams,
                         uint32_t T, uint32_t D, uint32_t hc, hipStream_t stream);

void launch_engram_apply_bf16(uint16_t* streams, const float* ekv, const float* gate,
                              uint32_t T, uint32_t D, uint32_t hc, float eps, hipStream_t stream);

void launch_rope_partial(float* x, uint32_t T, uint32_t start_pos, uint32_t pos_stride,
                         uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                         uint32_t n_rot, uint32_t inverse, float freq_base, hipStream_t stream);

void launch_rope_partial_dpos(float* x, const int32_t* d_pos, uint32_t n_heads, uint32_t head_dim,
                              uint32_t n_nope, uint32_t n_rot, uint32_t inverse, float freq_base,
                              hipStream_t stream);

void launch_comp_group_reduce(const float* raw_kv, const float* raw_score, const float* norm_w,
                              uint16_t* comp_kv_f16, uint32_t n_blocks, uint32_t start_comp,
                              uint32_t ratio, uint32_t head_dim, float eps, hipStream_t stream,
                              uint32_t start_raw_pos = 0u, uint32_t raw_cap = 0u);

void launch_comp_group_reduce_dpos(const float* raw_kv, const float* raw_score, const float* norm_w,
                                   uint16_t* comp_kv_f16, float* comp_tmp_kv, const int32_t* d_pos,
                                   uint32_t ratio, uint32_t head_dim, float eps, uint32_t raw_cap,
                                   hipStream_t stream);

void launch_comp_finish_dpos(float* comp_tmp_kv, float* idx_k_tmp,
                             uint16_t* comp_kv_f16, uint16_t* comp_ik_f16,
                             const int32_t* d_pos, uint32_t ratio,
                             uint32_t head_dim, uint32_t idx_dim,
                             uint32_t n_rot, float freq_base, hipStream_t stream);

void launch_indexer_score_topk(const float* idx_q, const uint16_t* comp_ik, const float* idx_w,
                               float* scratch_scores, int32_t* out_topk,
                               uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
                               uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio,
                               uint32_t sliding_window, uint32_t top_k, float iw_scale, hipStream_t stream);

void launch_indexer_score_topk_dpos(const float* idx_q, const uint16_t* comp_ik, const float* idx_w,
                                    float* scratch_scores, int32_t* out_topk,
                                    const int32_t* d_pos, uint32_t max_comp,
                                    uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio,
                                    uint32_t sliding_window, uint32_t top_k, float iw_scale, hipStream_t stream);

void launch_kv_write_f16(const float* src, uint16_t* kv_cache_slot, uint32_t T, uint32_t start_pos,
                         uint32_t head_dim, hipStream_t stream, uint32_t ring_cap = 0u);

void launch_kv_write_f16_dpos(const float* src, uint16_t* kv_cache_slot, const int32_t* d_pos,
                              uint32_t head_dim, hipStream_t stream, uint32_t ring_cap = 0u);

void launch_mqa_sink_attn(const float* q, const uint16_t* kv_cache, const float* sinks, float* out,
                          uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                          uint32_t sliding_window, float scale, hipStream_t stream,
                          uint32_t kv_ring_cap = 0u, uint32_t swa_min_pos = 0u);

void launch_mqa_sink_attn_dpos(const float* q, const uint16_t* kv_cache, const float* sinks, float* out,
                               const int32_t* d_pos, uint32_t n_heads, uint32_t head_dim,
                               uint32_t sliding_window, float scale, hipStream_t stream,
                               uint32_t kv_ring_cap = 0u);

void launch_mqa_sink_comp_attn(const float* q, const uint16_t* kv_cache, const uint16_t* comp_kv,
                               const int32_t* topk_sel, const float* sinks, float* out,
                               uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                               uint32_t sliding_window, uint32_t n_comp_sel, float scale, hipStream_t stream,
                               uint32_t kv_ring_cap = 0u, uint32_t swa_min_pos = 0u);

void launch_mqa_sink_comp_attn_dpos(const float* q, const uint16_t* kv_cache, const uint16_t* comp_kv,
                                    const int32_t* topk_sel, const float* sinks, float* out,
                                    const int32_t* d_pos, uint32_t n_heads, uint32_t head_dim,
                                    uint32_t sliding_window, uint32_t n_comp_sel, float scale, hipStream_t stream,
                                    uint32_t kv_ring_cap = 0u);

void launch_copy_to_ring_f32_dpos(const float* src, float* ring_dst, const int32_t* d_pos,
                                  uint32_t row_elems, uint32_t ring_cap, hipStream_t stream);

void launch_router_sqrtsoftplus_topk(const float* logits, const float* bias,
                                     int32_t* out_ids, float* out_w,
                                     uint32_t T, uint32_t E, uint32_t top_k,
                                     uint32_t has_bias, float route_scale, hipStream_t stream,
                                     float router_top_p = 1.0f, uint32_t router_min_k = 0u);

void launch_embed_lookup_bf16(const uint16_t* embed_bf16, const int32_t* tokens, float* out_f32,
                              uint32_t T, uint32_t D, uint32_t vocab_size, hipStream_t stream);

void launch_bf16_linear_f32(const float* x_f32, const uint16_t* w_bf16, float* y_f32,
                            uint32_t M, uint32_t N, uint32_t K, hipStream_t stream);

void launch_bf16_linear_xbf16_f32(const uint16_t* x_bf16, const uint16_t* w_bf16, float* y_f32,
                                  uint32_t M, uint32_t N, uint32_t K, hipStream_t stream);

void launch_argmax_batch(const float* logits, int32_t* out_toks, uint32_t B, uint32_t vocab_size, hipStream_t stream);

void launch_hc_mean_to_tap_bf16(const uint16_t* streams, float* dst_taps, uint32_t T, uint32_t D,
                                uint32_t hc, uint32_t n_taps, uint32_t tap_idx, hipStream_t stream);

void launch_dspark_kv_ring_write(const float* kv_in, float* kv_ring, uint32_t count,
                                 uint32_t start_pos, uint32_t n_swa, uint32_t head_dim, hipStream_t stream);

void launch_dspark_mqa_sink_attn(const float* q, const float* kv_ring, const float* kv_blk,
                                 const float* sinks, float* out, uint32_t B, uint32_t n_heads,
                                 uint32_t head_dim, uint32_t anchor_pos, uint32_t n_swa,
                                 float scale, hipStream_t stream);

void launch_markov_bias_add_bf16(const float* base_logits, const uint16_t* w1_bf16,
                                 const uint16_t* w2_bf16, const int32_t* prev_tok_buf,
                                 float* out_logits, uint32_t V, uint32_t R, uint32_t V_w1,
                                 hipStream_t stream);

void launch_rope_partial_batched(float* x, const int32_t* d_pos, uint32_t N_tot,
                                 uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                                 uint32_t n_rot, uint32_t inverse, float freq_base,
                                 hipStream_t stream);

void launch_kv_write_f16_batched(const float* src, uint16_t* const* kv_ptrs,
                                 const int32_t* d_slots, const int32_t* d_pos,
                                 uint32_t N_tot, uint32_t head_dim, uint32_t ring_cap,
                                 hipStream_t stream);

void launch_copy_to_ring_f32_batched(const float* src, float* const* ring_ptrs,
                                     const int32_t* d_slots, const int32_t* d_pos,
                                     uint32_t N_tot, uint32_t row_elems, uint32_t ring_cap,
                                     hipStream_t stream);

void launch_comp_group_reduce_batched(float* const* raw_kv_ptrs, float* const* raw_score_ptrs,
                                      const float* norm_w, uint16_t* const* comp_kv_ptrs,
                                      float* comp_tmp_kv, const int32_t* d_slots, const int32_t* d_pos,
                                      uint32_t N_tot, uint32_t ratio, uint32_t head_dim,
                                      float eps, uint32_t raw_cap, hipStream_t stream);

void launch_comp_finish_batched(float* comp_tmp_kv, float* idx_k_tmp,
                                uint16_t* const* comp_kv_ptrs, uint16_t* const* comp_ik_ptrs,
                                const int32_t* d_slots, const int32_t* d_pos,
                                uint32_t N_tot, uint32_t ratio,
                                uint32_t head_dim, uint32_t idx_dim,
                                uint32_t n_rot, float freq_base, hipStream_t stream);

void launch_indexer_score_topk_batched(const float* idx_q, uint16_t* const* comp_ik_ptrs,
                                       const float* idx_w, float* scratch_scores, int32_t* out_topk,
                                       const int32_t* d_slots, const int32_t* d_pos,
                                       uint32_t N_tot, uint32_t max_comp,
                                       uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio,
                                       uint32_t top_k, float iw_scale, hipStream_t stream);

void launch_mqa_sink_attn_batched(const float* q, uint16_t* const* kv_ptrs,
                                  uint16_t* const* comp_kv_ptrs, const int32_t* topk_sel,
                                  const float* sinks, float* out,
                                  const int32_t* d_slots, const int32_t* d_pos,
                                  uint32_t N_tot, uint32_t n_heads, uint32_t head_dim,
                                  uint32_t sliding_window, uint32_t n_comp_sel,
                                  float scale, uint32_t kv_ring_cap, hipStream_t stream);

void launch_hc_mean_to_tap_bf16_batched(const uint16_t* streams, float* const* taps_ptrs,
                                        const int32_t* d_slots, const int32_t* d_tap_rows,
                                        uint32_t N_tot, uint32_t D, uint32_t hc,
                                        uint32_t n_taps, uint32_t tap_idx, hipStream_t stream);

void launch_add_f32(float* dst, const float* src, uint32_t n, hipStream_t stream);
void launch_zero_f32(float* dst, uint32_t n, hipStream_t stream);
void launch_copy_to_ring_f32(const float* src, float* ring_dst, uint32_t T, uint32_t start_pos,
                             uint32_t row_elems, uint32_t ring_cap, hipStream_t stream);
void launch_f32_to_bf16(const float* src, uint16_t* dst, size_t n, hipStream_t stream);
void launch_bf16_to_f32(const uint16_t* src, float* dst, size_t n, hipStream_t stream);
void launch_f16_to_f32(const uint16_t* src, float* dst, size_t n, hipStream_t stream);
uint64_t get_ds41_rocm_scratch_generation();

void release_ds41_rocm_scratch();

}
}
