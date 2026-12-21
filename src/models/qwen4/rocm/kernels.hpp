#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <span>

namespace ink {

// Gemma-style (1 + w) RMSNorm, supports grouped normalization (e.g. hc_count=4 groups of group_size=2048)
void launch_qwen4_rmsnorm(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int rows, int total_dim, int group_size, float eps, hipStream_t stream,
    uint8_t* out_fp8 = nullptr);

// Hyper-Connection helpers:
// 1. Scale by 1/hc_count and apply SiLU in-place on [T, hc_lowrank]
void launch_qwen4_hc_silu_scale(
    __hip_bfloat16* x, int n, float inv_hc, hipStream_t stream);

// 1b. Split stacked [T, in_stride] -> hc_down = silu(x * inv_hc), hc_inj = raw
void launch_qwen4_hc_silu_scale_split_inj(
    const __hip_bfloat16* down_inj, __hip_bfloat16* hc_down, __hip_bfloat16* hc_inj,
    int T, int lowrank, int hc_count, float inv_hc, hipStream_t stream,
    int in_stride = 0);

// Vectorized 4-way row-split [T, N0+N1+N2+N3] -> y0[T,N0], y1[T,N1], y2[T,N2], y3[T,N3]
void launch_qwen4_split_4way(
    const __hip_bfloat16* src,
    __hip_bfloat16* y0, int N0,
    __hip_bfloat16* y1, int N1,
    __hip_bfloat16* y2, int N2,
    __hip_bfloat16* y3, int N3,
    int T, hipStream_t stream);

// Pre-swizzle BF16 weight [N, K] into wave64 16x16x32 MFMA layout [N/16, K/32, 64] of uint4 (1024B/wave64!)
void launch_qwen4_swizzle_bf16_mfma(
    const __hip_bfloat16* w_in, __hip_bfloat16* w_out, int N, int K, hipStream_t stream);

// Fused gfx950 split-K MFMA HC down + SiLU/scale + inject split -> hc_down & hc_inj
void launch_qwen4_hc_down_silu_inj_mfma(
    const __hip_bfloat16* hyper_norm, const __hip_bfloat16* w_down_inj_swz,
    float* d_part_buf, __hip_bfloat16* hc_down, __hip_bfloat16* hc_inj,
    int T, int hc_count, int D, int lowrank, float inv_hc, hipStream_t stream);

// Fused gfx950 MFMA HC up + sigmoid * hyper_norm + stream mean -> mixed_out (zero d_hc_up, zero hc_mix!)
// Optional mixed_fp8 writes OCP FP8 E4M3 copy alongside BF16 mixed_out with zero extra kernel launch.
void launch_qwen4_hc_up_mix_mfma(
    const __hip_bfloat16* hc_down, const __hip_bfloat16* w_up_swz,
    const __hip_bfloat16* hyper_norm, __hip_bfloat16* mixed_out,
    int T, int hc_count, int D, int lowrank, hipStream_t stream,
    uint8_t* mixed_fp8 = nullptr);

// Pre-swizzle FP8 weight [N, K] into wave64 16x16x128 FP8 MFMA layout [N/16, K/128, 64, 32]
void launch_qwen4_swizzle_fp8_mfma(
    const uint8_t* w_in, uint8_t* w_out, int N, int K, hipStream_t stream);

// Fused gfx950 FP8 E4M3 16x16x128 split-K MFMA HC down + SiLU/scale + inject split -> hc_down & hc_inj (& optional hc_down_fp8)
void launch_qwen4_hc_down_silu_inj_fp8_mfma(
    const uint8_t* hyper_norm_fp8, const uint8_t* w_down_inj_fp8_swz, const float* d_w_scale,
    float* d_part_buf, __hip_bfloat16* hc_down, uint8_t* hc_down_fp8, __hip_bfloat16* hc_inj,
    int T, int hc_count, int D, int lowrank, float inv_hc, hipStream_t stream);

// Fused gfx950 FP8 E4M3 16x16x128 MFMA HC up + sigmoid * hyper_norm + stream mean -> mixed_out (& optional mixed_fp8)
void launch_qwen4_hc_up_mix_fp8_mfma(
    const uint8_t* hc_down_fp8, const uint8_t* w_up_fp8_swz, const float* d_w_scale,
    const __hip_bfloat16* hyper_norm, __hip_bfloat16* mixed_out,
    int T, int hc_count, int D, int lowrank, hipStream_t stream,
    uint8_t* mixed_fp8 = nullptr);

// Per-tensor BF16 -> OCP FP8 E4M3 weight quantization (runs once at load time for --fast-fp8)
void launch_qwen4_quantize_bf16_to_fp8_pertensor(
    const __hip_bfloat16* src, uint8_t* dst, float* d_scale, size_t n, hipStream_t stream);

// 2. Mix: mixed[t, d] = mean_{s=0..hc-1}( sigmoid(up[t, s*D + d]) * x_norm[t, s*D + d] )
void launch_qwen4_hc_mix(
    const __hip_bfloat16* x_norm, const __hip_bfloat16* up_logits, __hip_bfloat16* mixed_out,
    int T, int hc_count, int D, hipStream_t stream);

// 3. Inject: out[t, s*D + d] = hyper_in[t, s*D + d] + (2 * sigmoid(inj_logits[t, s] / hc)) * sub_out[t, d]
void launch_qwen4_hc_inject(
    const __hip_bfloat16* hyper_in, const __hip_bfloat16* sub_out,
    const __hip_bfloat16* inj_logits, __hip_bfloat16* hyper_out,
    int T, int hc_count, int D, hipStream_t stream);

// 3b. Fused HC inject (in-place on hyper) + grouped (1+w) RMSNorm -> hyper_norm_out
void launch_qwen4_hc_inject_rmsnorm(
    __hip_bfloat16* hyper, const __hip_bfloat16* sub_out,
    const __hip_bfloat16* inj_logits, const __hip_bfloat16* next_norm_w,
    __hip_bfloat16* hyper_norm_out,
    int T, int hc_count, int D, float eps, hipStream_t stream,
    uint8_t* out_fp8 = nullptr);

// Repeat [T, D] -> [T, hc_count * D]
void launch_qwen4_repeat_hc(
    const __hip_bfloat16* embed, __hip_bfloat16* hyper_out,
    int T, int hc_count, int D, hipStream_t stream);

// PLE N-gram FP8 lookup (supports 128 shards of 1,250,028 rows x 128 cols)
// Updates token_hist [context_len=2] in-place for the slot.
void launch_qwen4_ple_ngram_lookup(
    const int32_t* d_tokens, int T, int32_t eos_token_id,
    int64_t* d_slot_tok_hist,
    const int64_t* d_layer_multipliers,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_head_offsets,
    const uint8_t* const* d_shard_ptrs,
    int64_t rows_per_shard, float weight_scale,
    __hip_bfloat16* d_out,
    hipStream_t stream);

// PLE NVMe staging: dequant FP8 rows staged on the host into BF16 embeddings.
// d_staged holds T*16*128 FP8 bytes gathered by the host (layout [t][h][128]);
// d_out is T*2048 BF16. Replaces the shard-pointer read of launch_qwen4_ple_ngram_lookup
// when the PLE table lives outside VRAM (WARPGRID_Q4_NVME_PLE=1).
void launch_qwen4_ple_dequant_staged(
    const uint8_t* d_staged, int n_rows, float weight_scale,
    __hip_bfloat16* d_out, hipStream_t stream);

// Standalone token-history update (same kernel launch_qwen4_ple_ngram_lookup runs
// internally); exposed for the NVMe staged path which splits lookup into
// host-stage -> dequant -> update.
void launch_qwen4_ple_update_hist(
    const int32_t* d_tokens, int T, int64_t* d_slot_tok_hist, hipStream_t stream);

// Standalone batch token-history update (same kernel launch_qwen4_ple_ngram_lookup_batch
// runs internally); exposed for the NVMe staged batch path.
void launch_qwen4_ple_update_hist_batch(
    const int32_t* d_tokens, int B, int L,
    int64_t* const* d_slot_tok_hist_ptrs, hipStream_t stream);

// PLE gate: gated_value[t, s, d] = sigmoid(sign(g)*sqrt(max(|g|,1e-6))) * value[t, d]
// where g[t, s] = sum_d(key_norm[t, s, d] * query_norm[t, s, d]) / sqrt(D)
void launch_qwen4_ple_gate(
    const __hip_bfloat16* key_norm, const __hip_bfloat16* query_norm,
    const __hip_bfloat16* value, __hip_bfloat16* gated_out,
    int T, int hc_count, int D, hipStream_t stream);

// Dilated causal depthwise conv1d + SiLU + residual add:
// out[t, c] = residual[t, c] + silu(sum_{k=0..K-1} w[c, k] * x[t - (K-1-k)*dilation, c])
// Updates conv_state [(K-1)*dilation, C] in-place.
void launch_qwen4_dilated_conv1d_silu_add(
    const __hip_bfloat16* x, const __hip_bfloat16* residual,
    const __hip_bfloat16* conv_w, __hip_bfloat16* conv_state,
    __hip_bfloat16* out, int T, int C, int K, int dilation, hipStream_t stream,
    __hip_bfloat16* snap_states = nullptr);

// Linear Attention: depthwise causal conv1d (k=4, d=1) + SiLU, updates conv_state [3, C]
// Optional snap_states [T, 3, C] saves per-token post-step conv_state for zero-recompute speculative rollback
void launch_qwen4_causal_conv1d_silu(
    const __hip_bfloat16* x, const __hip_bfloat16* conv_w, __hip_bfloat16* conv_state,
    __hip_bfloat16* out, int T, int C, int K, hipStream_t stream,
    __hip_bfloat16* snap_states = nullptr);

// Packed BF16 [T, 8192 + 4096 + 32 + 32], four-tap convolution, no verification snapshots.
bool try_qwen4_projected_conv_gfx1100(
    const __hip_bfloat16* packed, const __hip_bfloat16* weights, __hip_bfloat16* state,
    __hip_bfloat16* out, __hip_bfloat16* z, __hip_bfloat16* a, __hip_bfloat16* b,
    int T, hipStream_t stream);

// Optional scratch reuses the consumed packed input projection on gfx1100.
// Linear Attention: Gated DeltaNet recurrent step (handles both T=1 decode and T>1 prefill)
// Optional snap_states [T-1, 32, 128, 128] FP32 saves per-token post-step state for t < T-1
void launch_qwen4_gated_delta_rule(
    const __hip_bfloat16* qkv_conv, const __hip_bfloat16* a, const __hip_bfloat16* b,
    const __hip_bfloat16* A_log, const __hip_bfloat16* dt_bias,
    float* state, __hip_bfloat16* out,
    int T, int num_k_heads, int num_v_heads, int head_dim, hipStream_t stream,
    float* snap_states = nullptr, std::span<__hip_bfloat16> scratch = {});

// Chunked WY-representation Gated DeltaNet Prefill (C=64, head_dim=128, CDNA 4 gfx950 MFMA)
bool qwen4_rocm_supports_chunked_deltanet();
bool qwen4_rocm_supports_chunked_deltanet_prefill();

void launch_qwen4_deltanet_chunk_prep(
    const __hip_bfloat16* qkv_conv, const __hip_bfloat16* a, const __hip_bfloat16* b,
    const __hip_bfloat16* A_log, const __hip_bfloat16* dt_bias,
    __hip_bfloat16* Q_buf, __hip_bfloat16* K_buf, __hip_bfloat16* Q_scaled, __hip_bfloat16* K_scaled,
    __hip_bfloat16* K_beta_g, __hip_bfloat16* V_beta, float* G_buf, float* G_last, float* beta_buf,
    int T_chunks, int num_k_heads, int num_v_heads, int head_dim, int chunk_size, hipStream_t stream);

void launch_qwen4_deltanet_chunk_wy_solve(
    const float* A_raw, const float* M_raw,
    __hip_bfloat16* T_wy_out, __hip_bfloat16* M_out,
    const float* G_buf, const float* beta_buf,
    int num_v_heads, int num_chunks, int chunk_size, hipStream_t stream);

void launch_qwen4_deltanet_recurrence_gfx950(
    float* state, __hip_bfloat16* U_buf, __hip_bfloat16* O_buf,
    const __hip_bfloat16* W_buf, const __hip_bfloat16* Qs_buf, const __hip_bfloat16* Ks_buf,
    const float* G_last, int num_v_heads, int num_chunks, hipStream_t stream);

void launch_qwen4_deltanet_chunk_out_rmsnorm_gated(
    const __hip_bfloat16* O_buf, const __hip_bfloat16* z, const __hip_bfloat16* w,
    __hip_bfloat16* out, int T_chunks, int num_v_heads, int head_dim, float eps, bool use_sigmoid,
    hipStream_t stream);

// Bulk BF16 -> FP32 conversion
void launch_qwen4_bf16_to_f32(
    const __hip_bfloat16* src, float* dst, int n, hipStream_t stream);

// In-place BF16 elementwise add: dst[i] += src[i]
void launch_qwen4_bf16_add_inplace(
    __hip_bfloat16* dst, const __hip_bfloat16* src, int n, hipStream_t stream);

// Mean across hc_count streams: out[t, d] = mean_s(hyper[t, s, d])
void launch_qwen4_hc_mean(
    const __hip_bfloat16* hyper, __hip_bfloat16* out, int T, int hc_count, int D, hipStream_t stream);

// 1-centered RMSNorm * sigmoid(z) (or silu(z)) per head_dim=128
void launch_qwen4_rmsnorm_gated(
    const __hip_bfloat16* x, const __hip_bfloat16* z, const __hip_bfloat16* w,
    __hip_bfloat16* out, int rows, int head_dim, float eps, bool use_sigmoid, hipStream_t stream,
    int z_tok_stride = 0, int num_heads = 0);

// Full Attention: split q_proj [T, Hq, 2*HD] -> Q [T, Hq, HD] & gate [T, Hq, HD],
// apply (1+w) q_norm / k_norm, partial RoPE (rotary_dim=64, theta=1e7), write K/V into cache at start_pos
void launch_qwen4_attn_qk_prep_and_cache(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream);

// QSA Indexer: prep Q [T, 4, 128] (norm+RoPE) and update compressed K cache [max_groups, 128]
// (mean-pool every 4 raw K tokens -> k_norm -> RoPE at group_start_pos)
void launch_qwen4_qsa_prep_and_compress(
    const __hip_bfloat16* idx_qk,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* idx_q_out,
    __hip_bfloat16* k_tail,
    __hip_bfloat16* comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* snap_tail = nullptr);

// Device aliases of the pinned, authoritative BF16 history for one layer.
struct Qwen4MappedKV {
    const __hip_bfloat16* k = nullptr;
    const __hip_bfloat16* v = nullptr;
};

// Full Attention + QSA sparse attention + sigmoid(gate)
// Attends causally to all tokens when total_len <= budget, or to top-(budget/4) QSA groups + tail when > budget
// With mapped history, only the new token must already be in the device stage.
// Single-token decode can reuse the idle split-attention workspace. An empty
// or undersized span keeps the original attention kernel.
void launch_qwen4_sparse_attn(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    const __hip_bfloat16* idx_q, const __hip_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __hip_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    hipStream_t stream, const Qwen4MappedKV* history = nullptr,
    std::span<float> decode_scratch = {});

// HIP-Graph-safe T>=1 variants reading start_pos from device pointer d_pos
void launch_qwen4_attn_qk_prep_dpos(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream);

void launch_qwen4_qsa_k_compress_dpos(
    const __hip_bfloat16* idx_qk, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* snap_tail = nullptr);

void launch_qwen4_qsa_prep_and_compress_dpos(
    const __hip_bfloat16* idx_qk,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* idx_q_out, __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, int budget, float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* snap_tail = nullptr);

void launch_qwen4_sparse_attn_dpos(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    const __hip_bfloat16* idx_q, const __hip_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __hip_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    hipStream_t stream, float* d_split_buf = nullptr);

void launch_qwen4_dense_attn_dpos(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    __hip_bfloat16* out, int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    hipStream_t stream);

// HIP-Graph-safe T=1 decode variants reading position from device pointer d_pos
void launch_qwen4_attn_qk_prep_decode_dpos(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream);

void launch_qwen4_qsa_prep_decode_dpos(
    const __hip_bfloat16* idx_qk,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* idx_q_out, __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, hipStream_t stream);

void launch_qwen4_dense_attn_decode_dpos(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    __hip_bfloat16* out, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    hipStream_t stream);

// Native NVFP4 Dequantization (E2M1 + E4M3 block-16 + global scale -> BF16)
void launch_dequantize_nvfp4_to_bf16(
    const uint8_t* W_fp4, const uint8_t* W_sc, float global_scale,
    __hip_bfloat16* dst_bf16, int N, int K, hipStream_t stream);

// The source records have the same layout as the disk staging buffer:
// (weights, block scales) x (gate, up, down), then three FP32 scales.
// Pass descriptors by value so the host can reuse them immediately.
struct Qwen4ExpertBatch {
    static constexpr int capacity = 8;
    struct Entry { const uint8_t* src; int slot; };
    Entry entries[capacity];
};
struct Qwen4ExpertPool {
    uint8_t* weights[3];
    uint8_t* scales[3];
    float* globals[3];
};
void launch_qwen4_expert_gather(Qwen4ExpertBatch batch, int count, Qwen4ExpertPool pool,
                                size_t weight_bytes, size_t scale_bytes, hipStream_t stream);

// MoE Router: softmax(logits) -> top-K (K=8, E=256), norm_topk_prob=true
void launch_qwen4_moe_router(
    const __hip_bfloat16* logits, int32_t* topk_ids, float* topk_weights,
    int T, int E, int K, bool norm_topk_prob, hipStream_t stream);

// MoE NVFP4 (ModelOpt format: separate packed w_gate, w_up, w_down with per-expert weight_scale_2)
void launch_qwen4_moe_nvfp4(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __hip_bfloat16* act_buf,
    __hip_bfloat16* out,
    int T, int D, int inter, int K, hipStream_t stream,
    int e_start = 0, int e_count = 256);

// Grouped NVFP4 MoE for prefill (T >= 16): sorts tokens by expert and reuses expert weights across tiles
// For cold pools, active_experts is the number of distinct valid routed slots.
void launch_qwen4_moe_nvfp4_prefill(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts,
    int32_t* d_exp_offsets,
    int32_t* d_exp_cursors,
    int32_t* d_sorted_tk,
    int32_t* d_tk_to_sorted,
    __hip_bfloat16* d_x_sorted,
    __hip_bfloat16* act_buf,
    __hip_bfloat16* d_down_sorted,
    __hip_bfloat16* out,
    int T, int E, int D, int inter, int K, hipStream_t stream,
    int e_start = 0, int e_count = -1,
    int32_t* d_tile_buf = nullptr, int active_experts = 0);

void launch_qwen4_moe_fp8(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    __hip_bfloat16* act_buf,
    __hip_bfloat16* out,
    int T, int D, int inter, int K, hipStream_t stream,
    int e_start = 0, int e_count = 256);

void launch_qwen4_moe_fp8_prefill(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    int32_t* d_exp_counts,
    int32_t* d_exp_offsets,
    int32_t* d_exp_cursors,
    int32_t* d_sorted_tk,
    int32_t* d_tk_to_sorted,
    __hip_bfloat16* d_x_sorted,
    __hip_bfloat16* act_buf,
    __hip_bfloat16* d_down_sorted,
    __hip_bfloat16* out,
    int T, int E, int D, int inter, int K, hipStream_t stream,
    int e_start = 0, int e_count = -1,
    int32_t* d_tile_buf = nullptr);

void launch_qwen4_moe_shared_fp8(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    const __hip_bfloat16* sh_w_gate, const __hip_bfloat16* sh_w_up,
    const __hip_bfloat16* sh_w_down, const __hip_bfloat16* sh_w_glogit,
    __hip_bfloat16* act_buf, __hip_bfloat16* sh_act_buf, __hip_bfloat16* sh_glogit_buf,
    __hip_bfloat16* out_or_null,
    __hip_bfloat16* hyper_inout, const __hip_bfloat16* hc_inj_logits, int hc_count,
    int T, int D, int inter, int sh_inter, int K, hipStream_t stream,
    int e_start = 0, int e_count = 256,
    const uint8_t* sh_w_gate_fp4 = nullptr, const uint8_t* sh_w_gate_sc = nullptr, float sh_w_gate_gs = 1.0f,
    const uint8_t* sh_w_up_fp4 = nullptr, const uint8_t* sh_w_up_sc = nullptr, float sh_w_up_gs = 1.0f,
    const uint8_t* sh_w_down_fp4 = nullptr, const uint8_t* sh_w_down_sc = nullptr, float sh_w_down_gs = 1.0f);

// Pre-swizzle NVFP4 weights & scales into 100%-coalesced wave64 16x16x32 MFMA layout
void launch_qwen4_swizzle_nvfp4_mfma(
    const uint8_t* w_in, const uint8_t* sc_in,
    uint8_t* w_out, uint8_t* sc_out,
    int E, int N, int K, hipStream_t stream);

// Pre-swizzle & interleave gate+up NVFP4 weights into uint2 {wg, wu} and uint16_t {sg, su} for 2x wider loads!
void launch_qwen4_swizzle_nvfp4_gu_mfma(
    const uint8_t* wg_in, const uint8_t* sg_in,
    const uint8_t* wu_in, const uint8_t* su_in,
    uint8_t* wgu_out, uint8_t* sgu_out,
    int E, int N, int K, hipStream_t stream);

// Pre-swizzle NVFP4 weights & scales into gfx950 wave64 16x16x128 FP8 MFMA layout (--fast-fp8)
void launch_qwen4_swizzle_nvfp4_gu_k128_mfma(
    const uint8_t* wg_in, const uint8_t* sg_in,
    const uint8_t* wu_in, const uint8_t* su_in,
    uint8_t* wgu_out, uint8_t* sgu_out,
    int E, int N, int K, hipStream_t stream);

void launch_qwen4_swizzle_nvfp4_dn_k128_mfma(
    const uint8_t* w_in, const uint8_t* sc_in,
    uint8_t* w_out, uint8_t* sc_out,
    int E, int N, int K, hipStream_t stream);

// Lean BM=16 grouped gfx950 FP8xNVFP4 16x16x128 MFMA MoE for --fast-fp8 batched decode (T=8..128)
void launch_qwen4_moe_nvfp4_grouped_bm16_fp8(
    const __hip_bfloat16* x_bf16,
    const uint8_t* x_fp8,
    uint8_t* x_fp8_scratch,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gu_k128, const uint8_t* s_gu_k128, const float* w_gate_gs, const float* w_up_gs,
    const uint8_t* w_dn_k128, const uint8_t* s_dn_k128, const float* w_down_gs,
    int32_t* d_exp_offsets,
    int32_t* d_sorted_tk,
    int32_t* d_tk_to_sorted,
    int32_t* d_tile_buf,
    uint8_t* act_fp8_buf,
    __hip_bfloat16* d_down_sorted,
    __hip_bfloat16* out_or_null,
    const __hip_bfloat16* shared_out,
    const __hip_bfloat16* shared_glogit,
    __hip_bfloat16* hyper_inout,
    const __hip_bfloat16* hc_inj_logits,
    int hc_count,
    int T, int E, int D, int inter, int K, hipStream_t stream,
    int e_start = 0, int e_count = -1,
    const __hip_bfloat16* shared_act = nullptr,
    const __hip_bfloat16* shared_down_swz = nullptr,
    int sh_inter = 0);

// Lean BM=16 grouped MFMA NVFP4 MoE for batched decode (T=8..128, gfx950) with optional fused shared+HC epilogue
void launch_qwen4_moe_nvfp4_grouped_bm16(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gu_swz, const uint8_t* w_gu_sc_swz, const float* w_gate_gs, const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_offsets,
    int32_t* d_sorted_tk,
    int32_t* d_tk_to_sorted,
    int32_t* d_tile_buf,
    __hip_bfloat16* act_buf,
    __hip_bfloat16* d_down_sorted,
    __hip_bfloat16* out_or_null,
    const __hip_bfloat16* shared_out,
    const __hip_bfloat16* shared_glogit,
    __hip_bfloat16* hyper_inout,
    const __hip_bfloat16* hc_inj_logits,
    int hc_count,
    int T, int E, int D, int inter, int K, hipStream_t stream,
    int e_start = 0, int e_count = -1,
    const __hip_bfloat16* shared_act = nullptr,
    const __hip_bfloat16* shared_down_swz = nullptr,
    int sh_inter = 0);

// Shared expert SiLU(gate) * up and final sigmoid(shared_gate) * down + routed_out
void launch_qwen4_swiglu(
    const __hip_bfloat16* gate, const __hip_bfloat16* up, __hip_bfloat16* out,
    int n, hipStream_t stream);

// Fused router + shared_swiglu_split from stacked [T, E + 2*sh_inter + 16] -> topk_ids, topk_weights, sh_act, sh_glogit
void launch_qwen4_router_and_shared_swiglu(
    const __hip_bfloat16* stacked,
    int32_t* topk_ids, float* topk_weights,
    __hip_bfloat16* sh_act, __hip_bfloat16* sh_glogit,
    int T, int E, int K, bool norm_topk_prob, int sh_inter, int stride, hipStream_t stream);

// Fused split+SwiGLU from stacked [T, 2*sh_inter + 16] -> sh_act[T, sh_inter] & sh_glogit[T]
void launch_qwen4_shared_swiglu_split(
    const __hip_bfloat16* stacked, __hip_bfloat16* sh_act, __hip_bfloat16* sh_glogit,
    int T, int sh_inter, int stride, hipStream_t stream);

void launch_qwen4_add_gated_shared(
    __hip_bfloat16* moe_out, const __hip_bfloat16* shared_out,
    const __hip_bfloat16* shared_gate_logit, int T, int D, hipStream_t stream);

// Embedding lookup [T] -> [T, D]
void launch_qwen4_embed(
    const __hip_bfloat16* embed_w, const int32_t* d_tokens, __hip_bfloat16* out,
    int T, int D, hipStream_t stream);

// Fast vectorized BF16 GEMV for tiny-N projections (M=1, N<=256: block_inject, in_proj_a/b, router, shared_gate)
void launch_qwen4_bf16_gemv(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int N, int K, hipStream_t stream);

// Lever 2: Fused HC + Shared + 4-way Dense BF16 GEMV kernels (M <= 8, wave64/wave32 portable)
void launch_qwen4_hc_rmsnorm_and_inj(
    __hip_bfloat16* hyper, const __hip_bfloat16* hc_norm_w,
    const __hip_bfloat16* block_inject_w, // nullptr when compute_inject == false
    __hip_bfloat16* hyper_norm_out, __hip_bfloat16* hc_inj_out,
    int T, int hc_count, int D, float eps, hipStream_t stream,
    const __hip_bfloat16* prev_sub_out = nullptr,
    const __hip_bfloat16* prev_inj_logits = nullptr);

void launch_qwen4_hc_rmsnorm_down_silu_inj_nvfp4(
    const __hip_bfloat16* hyper_in,
    __hip_bfloat16* hyper_out,
    const __hip_bfloat16* hc_norm_w,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    const __hip_bfloat16* w_inj,
    __hip_bfloat16* hyper_norm_out,
    __hip_bfloat16* out_down,
    __hip_bfloat16* out_inj,
    int M, int hc_count, int D, int lowrank, float eps, float inv_hc, hipStream_t stream,
    const __hip_bfloat16* prev_sub_out = nullptr,
    const __hip_bfloat16* prev_inj_logits = nullptr,
    float w_down_gs = 1.0f);

void launch_qwen4_hc_up_mix_nvfp4(
    const __hip_bfloat16* hc_down,
    const uint8_t* w_up_fp4, const uint8_t* w_up_sc,
    const __hip_bfloat16* hyper_norm, __hip_bfloat16* mixed_out,
    int M, int hc_count, int D, int lowrank, hipStream_t stream,
    float w_up_gs = 1.0f);

void launch_qwen4_nvfp4_gemv_4way(
    const __hip_bfloat16* x,
    const uint8_t* w0_fp4, const uint8_t* w0_sc, int N0, __hip_bfloat16* y0,
    const uint8_t* w1_fp4, const uint8_t* w1_sc, int N1, __hip_bfloat16* y1,
    const uint8_t* w2_fp4, const uint8_t* w2_sc, const __hip_bfloat16* w2_bf16, int N2, __hip_bfloat16* y2,
    const uint8_t* w3_fp4, const uint8_t* w3_sc, const __hip_bfloat16* w3_bf16, int N3, __hip_bfloat16* y3,
    int M, int K, hipStream_t stream,
    float gs0 = 1.0f, float gs1 = 1.0f, float gs2 = 1.0f, float gs3 = 1.0f);

void launch_qwen4_hc_rmsnorm_down_silu_inj(
    const __hip_bfloat16* hyper_in,
    __hip_bfloat16* hyper_out, // non-null (distinct from hyper_in!) when prev_sub_out != nullptr
    const __hip_bfloat16* hc_norm_w,
    const __hip_bfloat16* w_down,
    const __hip_bfloat16* w_inj,
    __hip_bfloat16* hyper_norm_out,
    __hip_bfloat16* out_down,
    __hip_bfloat16* out_inj,
    int M, int hc_count, int D, int lowrank, float eps, float inv_hc, hipStream_t stream,
    const __hip_bfloat16* prev_sub_out = nullptr,
    const __hip_bfloat16* prev_inj_logits = nullptr);

void launch_qwen4_moe_shared_nvfp4(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    const __hip_bfloat16* sh_w_gate, const __hip_bfloat16* sh_w_up,
    const __hip_bfloat16* sh_w_down, const __hip_bfloat16* sh_w_glogit,
    __hip_bfloat16* act_buf, __hip_bfloat16* sh_act_buf, __hip_bfloat16* sh_glogit_buf,
    __hip_bfloat16* out_or_null,
    __hip_bfloat16* hyper_inout, const __hip_bfloat16* hc_inj_logits, int hc_count,
    int T, int D, int inter, int sh_inter, int K, hipStream_t stream,
    int e_start = 0, int e_count = 256,
    const uint8_t* sh_w_gate_fp4 = nullptr, const uint8_t* sh_w_gate_sc = nullptr, float sh_w_gate_gs = 1.0f,
    const uint8_t* sh_w_up_fp4 = nullptr, const uint8_t* sh_w_up_sc = nullptr, float sh_w_up_gs = 1.0f,
    const uint8_t* sh_w_down_fp4 = nullptr, const uint8_t* sh_w_down_sc = nullptr, float sh_w_down_gs = 1.0f);

void launch_qwen4_hc_down_silu(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int M, int N, int K, float inv_hc, hipStream_t stream,
    const __hip_bfloat16* w_inj = nullptr, __hip_bfloat16* out_inj = nullptr, int hc_count = 0);

void launch_qwen4_hc_up_mix(
    const __hip_bfloat16* hc_down, const __hip_bfloat16* w_up,
    const __hip_bfloat16* hyper_norm, __hip_bfloat16* mixed_out,
    int M, int hc_count, int D, int lowrank, hipStream_t stream);

void launch_qwen4_shared_gate_up_swiglu(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w_gate, const __hip_bfloat16* w_up,
    const __hip_bfloat16* w_glogit, // [1, D] shared_expert_gate
    __hip_bfloat16* act_out, __hip_bfloat16* glogit_out,
    int M, int sh_inter, int D, hipStream_t stream);

void launch_qwen4_shared_down_add(
    const __hip_bfloat16* act, const __hip_bfloat16* w_down,
    const __hip_bfloat16* glogit, __hip_bfloat16* moe_inout,
    int M, int D, int sh_inter, hipStream_t stream);

void launch_qwen4_bf16_gemv_4way(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w0, int N0, __hip_bfloat16* y0,
    const __hip_bfloat16* w1, int N1, __hip_bfloat16* y1,
    const __hip_bfloat16* w2, int N2, __hip_bfloat16* y2,
    const __hip_bfloat16* w3, int N3, __hip_bfloat16* y3,
    int M, int K, hipStream_t stream);

// Batched argmax over [B, V] BF16 logits -> d_out_ids[B]
void launch_qwen4_argmax_batch(
    const __hip_bfloat16* logits, int B, int V, int32_t* d_out_ids, hipStream_t stream);

// Argmax over [V] BF16 logits
void launch_qwen4_argmax(
    const __hip_bfloat16* logits, int V, int32_t* d_out_id, hipStream_t stream);

// ---------------------------------------------------------------------------
// Batched multi-slot kernels (B concurrent slots, L tokens per slot, T = B * L)
// ---------------------------------------------------------------------------
void launch_qwen4_ple_ngram_lookup_batch(
    const int32_t* d_tokens, int B, int L, int32_t eos_token_id,
    int64_t* const* d_slot_tok_hist_ptrs,
    const int64_t* d_layer_multipliers,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_head_offsets,
    const uint8_t* const* d_shard_ptrs,
    int64_t rows_per_shard, float ngram_weight_scale,
    __hip_bfloat16* d_out, hipStream_t stream);

void launch_qwen4_dilated_conv1d_silu_add_batch(
    const __hip_bfloat16* x, const __hip_bfloat16* residual,
    const __hip_bfloat16* conv_w, __hip_bfloat16* const* d_conv_state_ptrs,
    __hip_bfloat16* out, int B, int L, int C, int K, int dilation, hipStream_t stream,
    __hip_bfloat16* const* d_snap_state_ptrs = nullptr);

void launch_qwen4_causal_conv1d_silu_batch(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* const* d_states,
    __hip_bfloat16* out,
    int B, int L, int C, int ksize, hipStream_t stream,
    __hip_bfloat16* const* d_snap_states = nullptr,
    int x_stride = 0);

void launch_qwen4_gated_delta_rule_batch(
    const __hip_bfloat16* qkv_conv,
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    const __hip_bfloat16* A_log,
    const __hip_bfloat16* dt_bias,
    float* const* d_states,
    __hip_bfloat16* out,
    int B, int L, int num_k_heads, int num_v_heads, int head_dim, hipStream_t stream,
    float* const* d_snap_states = nullptr,
    int ab_stride = 0);

// Fully fused L=1 batched DeltaNet: causal_conv1d_silu + gated_delta_rule + rmsnorm_gated (1 launch/layer!)
void launch_qwen4_deltanet_fused_l1_batch(
    const __hip_bfloat16* qkvzab,
    const __hip_bfloat16* conv_w,
    __hip_bfloat16* const* d_conv_states,
    const __hip_bfloat16* A_log,
    const __hip_bfloat16* dt_bias,
    float* const* d_ssm_states,
    const __hip_bfloat16* norm_w,
    __hip_bfloat16* out,
    int B, int num_k_heads, int num_v_heads, int head_dim, int ksize,
    float eps, bool use_sigmoid, int in_stride, hipStream_t stream,
    uint8_t* out_fp8 = nullptr,
    float* qk_scratch = nullptr);

// Fully fused T=1 single-slot DeltaNet (separate qkv/z/a/b buffers -> 1 launch/layer, -60 launches/step!)
void launch_qwen4_deltanet_fused_c1(
    const __hip_bfloat16* qkv,
    const __hip_bfloat16* z,
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    const __hip_bfloat16* conv_w,
    __hip_bfloat16* conv_state,
    const __hip_bfloat16* A_log,
    const __hip_bfloat16* dt_bias,
    float* ssm_state,
    const __hip_bfloat16* norm_w,
    __hip_bfloat16* out,
    int num_k_heads, int num_v_heads, int head_dim, int ksize,
    float eps, bool use_sigmoid, hipStream_t stream,
    float* qk_scratch = nullptr);

void launch_qwen4_attn_qk_prep_batch(
    const __hip_bfloat16* q_proj_out,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* const* d_k_caches, __hip_bfloat16* const* d_v_caches,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    hipStream_t stream,
    int qkv_stride = 0);

// Fused L=1 batched attn_qk_prep + qsa_k_compress (-10 kernel launches/step!)
void launch_qwen4_attn_qk_prep_and_qsa_l1_batch(
    const __hip_bfloat16* qkvi,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* const* d_k_caches, __hip_bfloat16* const* d_v_caches,
    const __hip_bfloat16* idx_k_norm_w,
    __hip_bfloat16* const* d_k_tails, __hip_bfloat16* const* d_comp_ks,
    int B, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int idx_n_heads, int idx_head_dim,
    int rotary_dim, int compress_ratio, float rope_theta, float eps,
    int qkvi_stride, hipStream_t stream);

void launch_qwen4_qsa_k_compress_batch(
    const __hip_bfloat16* idx_qk, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* const* d_k_tails, __hip_bfloat16* const* d_comp_ks,
    int B, int L, const int32_t* d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio,
    float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* const* d_snap_tails = nullptr,
    int in_stride = 0);

void launch_qwen4_dense_attn_batch(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    __hip_bfloat16* const* d_k_caches, __hip_bfloat16* const* d_v_caches,
    __hip_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, hipStream_t stream,
    float* d_split_buf = nullptr, int split_cap_ts = 0,
    uint8_t* out_fp8 = nullptr);

// ---------------------------------------------------------------------------
// Qwen4 DFlash2 helper kernels
// ---------------------------------------------------------------------------
void launch_qwen4_df2_concat_taps(
    const __hip_bfloat16* taps, int stride, __hip_bfloat16* out,
    int T, int D, int n_taps, hipStream_t stream);

void launch_qwen4_df2_embed_block(
    const int32_t* d_anchor_tok, int32_t mask_id,
    const __hip_bfloat16* embed_w, __hip_bfloat16* out,
    int B, int D, hipStream_t stream);

void launch_qwen4_df2_head_norm_rope(
    __hip_bfloat16* x, const __hip_bfloat16* w,
    int T, int H, int HD, int start_pos, float theta, float eps, hipStream_t stream,
    const int32_t* d_start_pos = nullptr);

void launch_qwen4_df2_store_ring_kv(
    const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int T, int start_pos, int cap, int kv_dim, hipStream_t stream);

void launch_qwen4_attn_qk_prep_and_cache_fp8(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale, float* v_scale,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream);

void launch_qwen4_attn_qk_prep_dpos_fp8(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale, float* v_scale,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream);

void launch_qwen4_attn_qk_prep_batch_fp8(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    uint8_t* const* d_k_caches_fp8, uint8_t* const* d_v_caches_fp8,
    float* const* d_k_scales, float* const* d_v_scales,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream, int qkv_stride = 0);

void launch_qwen4_sparse_attn_fp8(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    const __hip_bfloat16* idx_q, const __hip_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __hip_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    hipStream_t stream);

void launch_qwen4_sparse_attn_dpos_fp8(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    const __hip_bfloat16* idx_q, const __hip_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __hip_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    hipStream_t stream, float* d_split_buf = nullptr);

void launch_qwen4_dense_attn_batch_fp8(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    uint8_t* const* d_k_caches_fp8, uint8_t* const* d_v_caches_fp8,
    float* const* d_k_scales, float* const* d_v_scales,
    __hip_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, hipStream_t stream,
    float* d_split_buf = nullptr, int split_cap_ts = 0,
    uint8_t* out_fp8 = nullptr);

} // namespace ink
