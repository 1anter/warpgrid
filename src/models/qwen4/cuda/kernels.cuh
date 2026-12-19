#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

struct RdmaCtrlBlock;

// Multi-block GPU-driven RDMA BF16 exchange (copies buf -> send slot, signals & waits for peer recv slot)
void launch_qwen4_rdma_exchange_bf16(
    const __nv_bfloat16* buf,
    void* d_send_buf,
    RdmaCtrlBlock* d_ctrl,
    size_t count,
    size_t slot_bytes,
    cudaStream_t stream);

// Multi-block GPU-driven RDMA BF16 add (buf += recv slot) for non-fused paths
void launch_qwen4_rdma_add_bf16(
    __nv_bfloat16* buf,
    const void* d_recv_buf,
    const RdmaCtrlBlock* d_ctrl,
    size_t count,
    size_t slot_bytes,
    cudaStream_t stream);

// Gemma-style (1 + w) RMSNorm, supports grouped normalization (e.g. hc_count=4 groups of group_size=2048)
void launch_qwen4_rmsnorm(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int rows, int total_dim, int group_size, float eps, cudaStream_t stream);

// Hyper-Connection helpers:
// 1. Scale by 1/hc_count and apply SiLU in-place on [T, hc_lowrank]
void launch_qwen4_hc_silu_scale(
    __nv_bfloat16* x, int n, float inv_hc, cudaStream_t stream);

void launch_qwen4_hc_silu_scale_split_inj(
    const __nv_bfloat16* down_inj, __nv_bfloat16* hc_down, __nv_bfloat16* hc_inj,
    int T, int lowrank, int hc_count, float inv_hc, cudaStream_t stream,
    int in_stride = 0);

// 2. Mix: mixed[t, d] = mean_{s=0..hc-1}( sigmoid(up[t, s*D + d]) * x_norm[t, s*D + d] )
void launch_qwen4_hc_mix(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* up_logits, __nv_bfloat16* mixed_out,
    int T, int hc_count, int D, cudaStream_t stream);

// 3. Inject: out[t, s*D + d] = hyper_in[t, s*D + d] + (2 * sigmoid(inj_logits[t, s] / hc)) * sub_out[t, d]
void launch_qwen4_hc_inject(
    const __nv_bfloat16* hyper_in, const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits, __nv_bfloat16* hyper_out,
    int T, int hc_count, int D, cudaStream_t stream);

// 3b. Fused Inject + next grouped (1+w) RMSNorm: updates hyper in-place AND writes normalized hyper_norm
void launch_qwen4_hc_inject_rmsnorm(
    __nv_bfloat16* hyper, const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits, const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* hyper_norm_out,
    int T, int hc_count, int D, float eps, cudaStream_t stream,
    uint8_t* mxfp8_out = nullptr, uint8_t* mxfp8_sc_out = nullptr,
    const void* rdma_recv_base = nullptr, const RdmaCtrlBlock* rdma_ctrl = nullptr,
    size_t rdma_slot_bytes = 0,
    const __nv_bfloat16* shared_out = nullptr, const __nv_bfloat16* shared_glogit = nullptr);

// 3c. Fused NVFP4 HC down + SiLU(x / hc) + optional BF16 block_inject (188-SM split-K)
void launch_qwen4_hc_down_silu_inj_nvfp4(
    const __nv_bfloat16* x_norm,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    const __nv_bfloat16* w_inj_bf16,
    __nv_bfloat16* hc_down_out, __nv_bfloat16* hc_inj_out,
    int T, int hc_count, int hc_lowrank, int hc_D, cudaStream_t stream,
    float gscale = 1.0f / 128.0f);

// 3d. Fused NVFP4 HC up (K=256) + sigmoid-weighted stream mix (zero d_hc_up DRAM traffic)
void launch_qwen4_hc_up_mix_nvfp4(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* hc_down,
    const uint8_t* w_up_fp4, const uint8_t* w_up_sc,
    __nv_bfloat16* mixed_out,
    int T, int hc_count, int hc_lowrank, int D, cudaStream_t stream,
    float gscale = 1.0f / 128.0f);

// 3d-bf16. Fused lossless BF16 HC down + SiLU(x / hc) + optional block_inject (T <= 8, 1-wave on 188 SMs)
void launch_qwen4_hc_down_silu_inj_bf16(
    const __nv_bfloat16* x_norm,
    const __nv_bfloat16* w_down_bf16,
    const __nv_bfloat16* w_inj_bf16,
    __nv_bfloat16* hc_down_out, __nv_bfloat16* hc_inj_out,
    int T, int hc_count, int hc_lowrank, int hc_D, cudaStream_t stream);

// 3d-bf16b. Fused lossless BF16 HC up (K=256) + sigmoid-weighted stream mix (T <= 8, 1-wave on 188 SMs)
void launch_qwen4_hc_up_mix_bf16(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* hc_down,
    const __nv_bfloat16* w_up_bf16,
    __nv_bfloat16* mixed_out,
    int T, int hc_count, int hc_lowrank, int D, cudaStream_t stream);

// 3e. Fused BF16 TC HC up (K=256) + sigmoid-weighted stream mix for prefill (zero d_hc_up DRAM traffic)
void launch_qwen4_hc_up_mix_tc(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* hc_down, const __nv_bfloat16* w_up,
    __nv_bfloat16* mixed_out, int T, int hc_count, int hc_lowrank, int D, cudaStream_t stream);

// Blackwell sm_100+ NVFP4 m16n8k64 TC fused HC up-proj + sigmoid mix + optional d_mixed MXFP8 quant
// When x_mxfp8/x_mxfp8_sc are provided, reads compressed E4M3 x_norm (half DRAM bandwidth) instead of BF16 x_norm.
void launch_qwen4_hc_up_mix_nvfp4_tc(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* hc_down,
    const uint8_t* w_up_fp4, const uint8_t* w_up_sc,
    __nv_bfloat16* mixed_out, int T, int hc_count, int hc_lowrank, int D, cudaStream_t stream,
    uint8_t* mxfp8_out = nullptr, uint8_t* mxfp8_sc_out = nullptr,
    const uint8_t* x_mxfp8 = nullptr, const uint8_t* x_mxfp8_sc = nullptr);

// 3f. Fused T=1 cooperative HC: [optional add_shared+inject] + rmsnorm + down+silu+inj + up+mix (1 launch on >=128 SMs)
void launch_qwen4_hc_fused_t1_coop(
    __nv_bfloat16* hyper, __nv_bfloat16* hyper_norm,
    const __nv_bfloat16* sub_out, const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_glogit,
    const __nv_bfloat16* hc_norm_w,
    const __nv_bfloat16* w_down_bf16, const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    const __nv_bfloat16* w_inj_bf16,
    const __nv_bfloat16* w_up_bf16, const uint8_t* w_up_fp4, const uint8_t* w_up_sc,
    __nv_bfloat16* hc_down_buf, __nv_bfloat16* hc_inj_buf, __nv_bfloat16* mixed_out,
    int num_sms, float eps, bool use_nvfp4, cudaStream_t stream);

// 3g. SPEC-20B: Fused T=1 cooperative NVFP4 HC with custom gscale + exact FP32 accumulation (works on sm_80+, 0 B spills)
// Returns >0 cooperative block count supported on the current device (0 if cooperative launch unavailable).
int qwen4_hc_fused_t1_nvfp4_gs_coop_blocks(int num_sms);
void launch_qwen4_hc_fused_t1_nvfp4_gs_coop(
    __nv_bfloat16* hyper, __nv_bfloat16* hyper_norm,
    const __nv_bfloat16* sub_out, const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_glogit,
    const __nv_bfloat16* hc_norm_w,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc, float down_gscale,
    const __nv_bfloat16* w_inj_bf16,
    const uint8_t* w_up_fp4, const uint8_t* w_up_sc, float up_gscale,
    __nv_bfloat16* hc_down_buf, __nv_bfloat16* hc_inj_buf, __nv_bfloat16* mixed_out,
    int coop_blocks, float eps, cudaStream_t stream);

// Split stacked [T, dimA + dimB] -> A [T, dimA] and B [T, dimB] (for T > 1 stacked projections)
void launch_qwen4_split_2d_bf16(
    const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
    int T, int dim_a, int dim_b, cudaStream_t stream);

// SwiGLU on stacked [T, 2 * inter] -> [T, inter]
void launch_qwen4_swiglu_stacked(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out,
    int T, int inter, cudaStream_t stream);

// Repeat [T, D] -> [T, hc_count * D]
void launch_qwen4_repeat_hc(
    const __nv_bfloat16* embed, __nv_bfloat16* hyper_out,
    int T, int hc_count, int D, cudaStream_t stream);

// Convert staged FP8 E4M3 elements to BF16 with weight scale (deterministic PLE offload)
void launch_qwen4_ple_staged_fp8_to_bf16(
    const uint8_t* d_staged_fp8, int n_elems, float weight_scale,
    __nv_bfloat16* d_out, cudaStream_t stream);

// PLE N-gram FP8 lookup (supports 128 shards of 1,250,028 rows x 128 cols)
// Updates token_hist [context_len=2] in-place for the slot.
void launch_qwen4_ple_ngram_lookup(
    const int32_t* d_tokens, int T, int32_t eos_token_id,
    int64_t* d_slot_tok_hist, // [context_len=2]
    const int64_t* d_layer_multipliers, // [3]
    const int64_t* d_head_vocab_sizes,  // [16]
    const int64_t* d_head_offsets,      // [16]
    const uint8_t* const* d_shard_ptrs, // [128]
    int64_t rows_per_shard, float weight_scale,
    __nv_bfloat16* d_out, // [T, 2048]
    cudaStream_t stream);

/** Converts PLE rows already gathered on the host, [T][16][128] FP8 E4M3, to the [T, 2048] BF16 the lookup writes. */
void launch_qwen4_ple_staged_rows(const uint8_t* d_rows, int T, float weight_scale, __nv_bfloat16* d_out,
                                  cudaStream_t stream);

// PLE gate: gated_value[t, s, d] = sigmoid(sign(g)*sqrt(max(|g|,1e-6))) * value[t, d]
// where g[t, s] = sum_d(key_norm[t, s, d] * query_norm[t, s, d]) / sqrt(D)
void launch_qwen4_ple_gate(
    const __nv_bfloat16* key_norm, const __nv_bfloat16* query_norm,
    const __nv_bfloat16* value, __nv_bfloat16* gated_out,
    int T, int hc_count, int D, cudaStream_t stream);

// Dilated causal depthwise conv1d + SiLU + residual add:
// out[t, c] = residual[t, c] + silu(sum_{k=0..K-1} w[c, k] * x[t - (K-1-k)*dilation, c])
// Updates conv_state [(K-1)*dilation, C] in-place.
void launch_qwen4_dilated_conv1d_silu_add(
    const __nv_bfloat16* x, const __nv_bfloat16* residual,
    const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* out, int T, int C, int K, int dilation, cudaStream_t stream,
    __nv_bfloat16* snap_states = nullptr);

// Batched PLE N-gram lookup + history update across B slots (CUDA-graph capturable)
void launch_qwen4_ple_ngram_lookup_batch(
    const int32_t* d_tokens, int B, int L, int32_t eos_token_id,
    int64_t* const* d_slot_hist_ptrs,
    const int64_t* d_layer_multipliers,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_head_offsets,
    const uint8_t* const* d_shard_ptrs,
    int64_t rows_per_shard, float weight_scale,
    __nv_bfloat16* d_out, cudaStream_t stream);

// Batched PLE dilated conv1d + SiLU + residual add across B slots (CUDA-graph capturable)
void launch_qwen4_dilated_conv1d_silu_add_batch(
    const __nv_bfloat16* x, const __nv_bfloat16* residual,
    const __nv_bfloat16* conv_w, __nv_bfloat16* const* d_conv_state_ptrs,
    __nv_bfloat16* out, int B, int L, int C, int K, int dilation, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_state_ptrs = nullptr);

// Linear Attention: depthwise causal conv1d (k=4, d=1) + SiLU, updates conv_state [3, C]
// Optional snap_states [T, 3, C] saves per-token post-step conv_state for zero-recompute speculative rollback
void launch_qwen4_causal_conv1d_silu(
    const __nv_bfloat16* x, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* out, int T, int C, int K, cudaStream_t stream,
    __nv_bfloat16* snap_states = nullptr, int x_row_stride = 0);

// Linear Attention: Gated DeltaNet recurrent step (handles both T=1 decode and T>1 prefill)
// Optional snap_states saves per-token post-step state [T-1, H, 128, 128] FP32, or ONLY S_pre [H, 128, 128] FP32 when snap_pre_only=true
void launch_qwen4_gated_delta_rule(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* state, __nv_bfloat16* out,
    int T, int num_k_heads, int num_v_heads, int head_dim, cudaStream_t stream,
    float* snap_states = nullptr, bool snap_pre_only = false, int ab_row_stride = 0);

// Replay `accepted_len` steps from saved S_pre -> state (used for fast lossless speculative rollback)
void launch_qwen4_gated_delta_rule_replay(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* ab_interleaved,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    const float* state_pre, float* state_out,
    int accepted_len, int num_k_heads, int num_v_heads, int head_dim, cudaStream_t stream);

// Chunked WY-representation Gated DeltaNet helpers (prefill T >= 64, chunk_size=64, head_dim=128, BF16 TC + FP32 state)
void launch_qwen4_deltanet_chunk_prep(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    __nv_bfloat16* Q_buf, __nv_bfloat16* K_buf, __nv_bfloat16* Q_scaled, __nv_bfloat16* K_scaled,
    __nv_bfloat16* K_beta_g, __nv_bfloat16* V_beta, float* G_buf, float* G_last, float* beta_buf,
    int T_chunks, int num_k_heads, int num_v_heads, int head_dim, int chunk_size,
    cudaStream_t stream);

void launch_qwen4_deltanet_chunk_wy_solve(
    const float* A_raw, const float* M_raw,
    __nv_bfloat16* T_wy_out, __nv_bfloat16* M_out,
    const float* G_buf, const float* beta_buf,
    int num_v_heads, int num_chunks, int chunk_size, cudaStream_t stream);

void launch_qwen4_deltanet_s_to_bf16_and_scale(
    float* state, __nv_bfloat16* state_bf16, const float* G_last,
    int num_v_heads, int num_chunks, int c, int head_dim, cudaStream_t stream);

void launch_qwen4_deltanet_chunk_out(
    const __nv_bfloat16* O_buf, __nv_bfloat16* out,
    int T_chunks, int num_v_heads, int head_dim, int chunk_size, cudaStream_t stream);

// Fused inter-chunk recurrence (nc chunks of 64, head_dim=128) with register-resident FP32 state + m16n8k16 BF16 TC
// Also fuses O_c += M_c @ U_c when M_buf != nullptr (eliminates U_c DRAM write + hoisted batched GEMM!)
void launch_qwen4_deltanet_recurrence_tc(
    float* state, __nv_bfloat16* U_buf, __nv_bfloat16* O_buf,
    const __nv_bfloat16* W_buf, const __nv_bfloat16* Qs_buf, const __nv_bfloat16* Ks_buf,
    const float* G_last, int num_v_heads, int num_chunks, cudaStream_t stream,
    const __nv_bfloat16* M_buf = nullptr);

// Fused DeltaNet prefill prep + M=Q@K^T + A=K@K^T + in-place WY solve + W=Twy@Kbg + U=Twy@Vb (C=64, D=128)
void launch_qwen4_deltanet_chunk_prep_wy_fused_tc(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    __nv_bfloat16* W_out, __nv_bfloat16* U_out,
    __nv_bfloat16* Q_scaled, __nv_bfloat16* K_scaled,
    __nv_bfloat16* M_out, float* G_last,
    int T_chunks, int num_k_heads, int num_v_heads, cudaStream_t stream);

// Fused chunk_out transpose ([H, T_chunks, 128]) + 1-centered RMSNorm * gate(z) -> out ([T_chunks, H, 128]) and/or MXFP8
void launch_qwen4_deltanet_chunk_out_rmsnorm_gated(
    const __nv_bfloat16* O_buf, const __nv_bfloat16* z, const __nv_bfloat16* w,
    __nv_bfloat16* out, int T_chunks, int num_v_heads, int head_dim, float eps, bool use_sigmoid,
    cudaStream_t stream, uint8_t* mxfp8_out = nullptr, uint8_t* mxfp8_sc_out = nullptr);

// Restore BF16 DeltaNet snapshot -> FP32 state
void launch_qwen4_bf16_to_f32(
    const __nv_bfloat16* src, float* dst, int n, cudaStream_t stream);

// Mean across hc_count streams: out[t, d] = mean_s(hyper[t, s, d])
void launch_qwen4_hc_mean(
    const __nv_bfloat16* hyper, __nv_bfloat16* out, int T, int hc_count, int D, cudaStream_t stream);

// 1-centered RMSNorm * sigmoid(z) (or silu(z)) per head_dim=128
void launch_qwen4_rmsnorm_gated(
    const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w,
    __nv_bfloat16* out, int rows, int head_dim, float eps, bool use_sigmoid, cudaStream_t stream,
    int z_tok_stride = 0, int num_v_heads = 0);

// Full Attention: split q_proj [T, Hq, 2*HD] -> Q [T, Hq, HD] & gate [T, Hq, HD],
// apply (1+w) q_norm / k_norm, partial RoPE (rotary_dim=64, theta=1e7), write K/V into cache at start_pos
void launch_qwen4_attn_qk_prep_and_cache(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream,
    const int32_t* d_mrope_pos = nullptr, int mrope_prompt_len = 0, int mrope_delta = 0);

// QSA Indexer: prep Q [T, 4, 128] (norm+RoPE) and update compressed K cache [max_groups, 128]
// (mean-pool every 4 raw K tokens -> k_norm -> RoPE at group_start_pos)
void launch_qwen4_qsa_prep_and_compress(
    const __nv_bfloat16* idx_qk, // [T, 5 * 128]
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out,    // [T, 4, 128]
    __nv_bfloat16* k_tail,       // [4, 128] per-slot tail buffer
    __nv_bfloat16* comp_k_cache, // [max_groups, 128]
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_tail = nullptr);

// Full Attention + QSA sparse attention + sigmoid(gate)
// Attends causally to all tokens when total_len <= budget, or to top-(budget/4) QSA groups + tail when > budget
void launch_qwen4_sparse_attn(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __nv_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream);

// CUDA-Graph-safe T>=1 variants reading start_pos from device pointer d_pos (works for both dense and sparse QSA up to max_seq_len)
void launch_qwen4_attn_qk_prep_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream);

void launch_qwen4_qsa_k_compress_dpos(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_tail = nullptr);

void launch_qwen4_qsa_prep_and_compress_dpos(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out, __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, int budget, float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_tail = nullptr);

void launch_qwen4_sparse_attn_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream);

void launch_qwen4_dense_attn_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    __nv_bfloat16* out, int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream);

// CUDA-Graph-safe T=1 decode variants reading position from device pointer d_pos
void launch_qwen4_attn_qk_prep_decode_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream);

void launch_qwen4_qsa_prep_decode_dpos(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out, __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream);

void launch_qwen4_dense_attn_decode_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    __nv_bfloat16* out, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream);

// MoE Router: softmax(logits) -> top-K (K=8, E=256), norm_topk_prob=true
void launch_qwen4_moe_router(
    const __nv_bfloat16* logits, int32_t* topk_ids, float* topk_weights,
    int T, int E, int K, bool norm_topk_prob, cudaStream_t stream);

// Fused T=1 cooperative router GEMV (E=256, D=2048) + softmax + top-K (256 blocks x 128 threads on >=128 SMs)
void launch_qwen4_moe_router_fused_t1_coop(
    const __nv_bfloat16* x, const __nv_bfloat16* w_gate,
    __nv_bfloat16* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int E, int D, int K, bool norm_topk_prob, cudaStream_t stream);

struct Qwen4Q3ExpertSlotLayout {
    static constexpr uint32_t kAbiVersion = 1;
    uint32_t abi_version = kAbiVersion;
    int D = 2048;
    int inter = 512;

    uint32_t gate_q3_off = 0;
    uint32_t gate_sc_off = 0;
    uint32_t gate_gs_off = 0;
    uint32_t up_q3_off   = 0;
    uint32_t up_sc_off   = 0;
    uint32_t up_gs_off   = 0;
    uint32_t down_q3_off = 0;
    uint32_t down_sc_off = 0;
    uint32_t down_gs_off = 0;

    uint32_t gate_q3_bytes = 0;
    uint32_t gate_sc_bytes = 0;
    uint32_t down_q3_bytes = 0;
    uint32_t down_sc_bytes = 0;
    uint32_t slot_stride   = 0; // rounded up to multiple of 4096

    static inline uint32_t align_up_u32(uint32_t v, uint32_t align) noexcept {
        return (v + (align - 1u)) & ~(align - 1u);
    }

    static inline Qwen4Q3ExpertSlotLayout compute(int d, int inter_sz) noexcept {
        Qwen4Q3ExpertSlotLayout L;
        L.abi_version = kAbiVersion;
        L.D = d;
        L.inter = inter_sz;
        L.gate_q3_bytes = static_cast<uint32_t>((size_t)inter_sz * ((size_t)(d / 8) * 3));
        L.gate_sc_bytes = static_cast<uint32_t>((size_t)inter_sz * (size_t)(d / 32));
        L.down_q3_bytes = static_cast<uint32_t>((size_t)d * ((size_t)(inter_sz / 8) * 3));
        L.down_sc_bytes = static_cast<uint32_t>((size_t)d * (size_t)(inter_sz / 32));
        uint32_t off = 0;
        L.gate_q3_off = off; off = align_up_u32(off + L.gate_q3_bytes, 256u);
        L.gate_sc_off = off; off = align_up_u32(off + L.gate_sc_bytes, 256u);
        L.gate_gs_off = off; off = align_up_u32(off + 4u, 256u);
        L.up_q3_off   = off; off = align_up_u32(off + L.gate_q3_bytes, 256u);
        L.up_sc_off   = off; off = align_up_u32(off + L.gate_sc_bytes, 256u);
        L.up_gs_off   = off; off = align_up_u32(off + 4u, 256u);
        L.down_q3_off = off; off = align_up_u32(off + L.down_q3_bytes, 256u);
        L.down_sc_off = off; off = align_up_u32(off + L.down_sc_bytes, 256u);
        L.down_gs_off = off; off = align_up_u32(off + 4u, 256u);
        L.slot_stride = align_up_u32(off, 4096u);
        return L;
    }
};

// MoE NVFP4 (ModelOpt format: separate packed w_gate, w_up, w_down with per-expert weight_scale_2)
// Adds weighted routed expert output + sigmoid(shared_gate) * shared_out into out[T, D]
void launch_qwen4_moe_nvfp4(
    const __nv_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __nv_bfloat16* act_buf, // [T * K, inter]
    __nv_bfloat16* out,     // [T, D]
    int T, int D, int inter, int K, cudaStream_t stream,
    int e_start = 0, int e_count = 256);

// Pass 1 (Gate + Up + SiLU) over a worklist of (tk_idx, slot_idx) items.
// d_work_tk[w] is tk = t * K + k; d_work_slot[w] indexes d_slot_ptrs[slot_idx].
// Writes act_buf[tk * inter + row] (BF16).
void launch_qwen4_moe_q3_gate_up_slot(
    const __nv_bfloat16* x,
    const int32_t* d_work_tk,
    const int32_t* d_work_slot,
    int num_work,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* act_buf,
    int D, int inter, int K,
    cudaStream_t stream);

// Pass 2A (Decode T==1 fast path): fused weighted sum across k=0..K-1 in exact k order -> out[D] BF16.
// d_slot_for_k[k] indexes d_slot_ptrs; if < 0, expert k is skipped.
void launch_qwen4_moe_q3_down_slot_t1(
    const __nv_bfloat16* act_buf,
    const int32_t* d_slot_for_k,
    const float* topk_weights,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* out,
    int D, int inter, int K,
    cudaStream_t stream);

// Pass 2B (Prefill T>1 wave-safe path): computes per-(t,k) FP32 down output for each work item
// into d_down_tk_f32[tk * D + d], followed by deterministic exact-k reduction -> out[T, D] BF16.
void launch_qwen4_moe_q3_down_slot_work(
    const __nv_bfloat16* act_buf,
    const int32_t* d_work_tk,
    const int32_t* d_work_slot,
    int num_work,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    float* d_down_tk_f32,
    int D, int inter,
    cudaStream_t stream);

// SPEC-14B1: Grouped multi-token exact Q3 MoE (up to 8 tokens per group sharing 1 expert slot)
// d_grp_meta[g] = int4{slot, start_idx_in_work_tk, count (1..8), 0}
void launch_qwen4_moe_q3_gate_up_grouped(
    const __nv_bfloat16* x,
    const int32_t* d_work_tk,
    const int4* d_grp_meta,
    int num_groups,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* act_buf,
    int D, int inter, int K,
    cudaStream_t stream);

void launch_qwen4_moe_q3_down_grouped(
    const __nv_bfloat16* act_buf,
    const int32_t* d_work_tk,
    const int4* d_grp_meta,
    int num_groups,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    float* d_down_tk_f32,
    int D, int inter,
    cudaStream_t stream);

// SPEC-14C: Pass K=8 VRAM slot IDs by value in T=1 decode (eliminates 3 H2D metadata copies/layer)
struct Qwen4SlotIdsK8 {
    int32_t s[8];
};

// SPEC-20B: Zero-sync mapped pinned host handoff header for T=1 MoE routing.
// Layout: [0..63] cache-line isolated ready_seq, [64..95] topk_ids[8], [96..127] topk_weights[8],
// followed immediately (at byte offset 128) by uint16_t x_bf16[D] when hybrid_cpu_miss is active.
struct alignas(64) Qwen4T1HandoffHeader {
    uint32_t ready_seq;
    uint32_t pad0[15];
    int32_t  topk_ids[8];
    float    topk_weights[8];
};
static_assert(sizeof(Qwen4T1HandoffHeader) == 128, "Qwen4T1HandoffHeader must be 128 bytes");

// SPEC-20B: Export T=1 router top-K (+ optional topk_weights & x_bf16[D]) to mapped pinned host memory
// and publish monotonic ready_seq via system-scope release store (zero cudaMemcpyAsync / cudaEventSynchronize).
void launch_qwen4_export_t1_handoff(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const __nv_bfloat16* d_x,
    Qwen4T1HandoffHeader* d_handoff_hdr,
    uint16_t* d_handoff_x,
    uint32_t* d_gpu_seq,
    int K, int D,
    cudaStream_t stream);

// SPEC-20B: Fused T=1 MoE router (softmax + top-K) + mapped pinned host handoff (1 block x 256 threads).
void launch_qwen4_moe_router_t1_handoff(
    const __nv_bfloat16* logits,
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* d_x,
    Qwen4T1HandoffHeader* d_handoff_hdr,
    uint16_t* d_handoff_x,
    uint32_t* d_gpu_seq,
    int E, int K, int D,
    bool norm_topk_prob,
    bool export_weights,
    cudaStream_t stream);

void launch_qwen4_moe_q3_gate_up_slot_t1_val(
    const __nv_bfloat16* x,
    Qwen4SlotIdsK8 slots,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* act_buf,
    int D, int inter,
    cudaStream_t stream);

void launch_qwen4_moe_q3_down_slot_t1_val(
    const __nv_bfloat16* act_buf,
    Qwen4SlotIdsK8 slots,
    const float* topk_weights,
    const uint8_t* const* d_slot_ptrs,
    Qwen4Q3ExpertSlotLayout layout,
    __nv_bfloat16* out,
    int D, int inter,
    cudaStream_t stream,
    float* out_f32 = nullptr);

// SPEC-17A: Merge CPU-computed RAM-miss expert partial output (FP32) with GPU partial output into BF16.
// When gpu_f32 != nullptr, performs exact single BF16 rounding: dst[i] = bf16(gpu_f32[i] + add_f32[i]).
void launch_qwen4_add_f32_to_bf16(
    __nv_bfloat16* dst,
    const float* add_f32,
    int n,
    cudaStream_t stream,
    const float* gpu_f32 = nullptr);

// SPEC-15A.2: L2-hot 4 MiB single-address Q3_G32 -> FP16/BF16 Tensor-Core MoE helpers
void launch_qwen4_dequant_q3_gate_up_slot(
    const uint8_t* const* d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    void* d_out_16, // [2 * inter, D] (__half if to_fp16 else __nv_bfloat16)
    int D, int inter, bool to_fp16,
    cudaStream_t stream);

void launch_qwen4_dequant_q3_down_slot(
    const uint8_t* const* d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    void* d_out_16, // [D, inter] (__half if to_fp16 else __nv_bfloat16)
    int D, int inter, bool to_fp16,
    cudaStream_t stream);

void launch_qwen4_moe_tc_gather_x(
    const __nv_bfloat16* d_x,
    const int32_t* d_work_tk,
    int start, int cnt, int M_pad,
    void* d_out_x16, // [M_pad, D] (__half if to_fp16 else __nv_bfloat16)
    int D, int K, bool to_fp16,
    cudaStream_t stream);

void launch_qwen4_moe_tc_swiglu_f32(
    const float* d_gu_f32, // [M_pad, 2 * inter]
    const uint8_t* const* d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    int cnt, int M_pad, int inter, bool to_fp16,
    void* d_act_16, // [M_pad, inter] (__half if to_fp16 else __nv_bfloat16)
    cudaStream_t stream);

void launch_qwen4_moe_tc_scatter_down_f32(
    const float* d_down_f32, // [M_pad, D]
    const int32_t* d_work_tk,
    int start, int cnt,
    const uint8_t* const* d_slot_ptrs,
    int slot,
    Qwen4Q3ExpertSlotLayout layout,
    float* d_down_tk_f32,
    int D,
    cudaStream_t stream);

// SPEC-14A: NVFP4 dequantization (without gscale; gscale passed as cuBLAS FP32 alpha) + dtype converters
void launch_qwen4_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4, const uint8_t* w_sc, __nv_bfloat16* out,
    int N, int K, cudaStream_t stream);

void launch_qwen4_dequant_nvfp4_to_fp16(
    const uint8_t* w_fp4, const uint8_t* w_sc, __half* out,
    int N, int K, cudaStream_t stream);

void launch_qwen4_dequant_nvfp4_to_f32(
    const uint8_t* w_fp4, const uint8_t* w_sc, float* out,
    int N, int K, cudaStream_t stream);

void launch_qwen4_bf16_to_fp16(
    const __nv_bfloat16* in, __half* out, int n, cudaStream_t stream);

void launch_qwen4_f32_to_bf16(
    const float* in, __nv_bfloat16* out, int n, cudaStream_t stream);

void launch_qwen4_moe_reduce_tk_f32_to_bf16(
    const float* d_down_tk_f32,
    const float* topk_weights,
    __nv_bfloat16* out,
    int T, int D, int K,
    cudaStream_t stream);

// SPEC-19B: Scatter unweighted FP32 CPU-computed M==1 expert outputs [n_tasks, D]
// into d_down_tk_f32[d_tk_ids[c] * D + d] prior to single-rounding exact-k reduction.
void launch_qwen4_moe_scatter_cpu_down_f32(
    const float* src_down,
    const int32_t* d_tk_ids,
    int n_tasks,
    float* d_down_tk_f32,
    int D,
    cudaStream_t stream);

// Shared expert SiLU(gate) * up and final sigmoid(shared_gate) * down + routed_out
void launch_qwen4_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    int n, cudaStream_t stream);

void launch_qwen4_add_gated_shared(
    __nv_bfloat16* moe_out, const __nv_bfloat16* shared_out,
    const __nv_bfloat16* shared_gate_logit, int T, int D, cudaStream_t stream);

// Embedding lookup [T] -> [T, D]
void launch_qwen4_embed(
    const __nv_bfloat16* embed_w, const int32_t* d_tokens, __nv_bfloat16* out,
    int T, int D, cudaStream_t stream);

// Fast vectorized BF16 GEMV for tiny-N projections (M=1, N<=256: block_inject, in_proj_a/b, router, shared_gate)
void launch_qwen4_bf16_gemv(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int N, int K, cudaStream_t stream);

// Fast vectorized BF16 small-M GEMM for tiny-N projections (M<=8, N<=64: in_proj_ab, shared_expert_gate)
void launch_qwen4_bf16_gemm_small_mn(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int M, int N, int K, cudaStream_t stream);

void launch_qwen4_bf16_gemm_small_m_wide(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int M, int N, int K, cudaStream_t stream);

// Clean, zero-spill general-purpose NVFP4 W4A16 GEMM with explicit gscale for all M >= 1
// SPEC-15A.3: optional split_row/gscale2 supports zero-copy U8 dual-gscale stacked projections.
void launch_qwen4_nvfp4_gs_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float gscale,
    __nv_bfloat16* out,
    int M, int N, int K,
    cudaStream_t stream,
    int split_row = 0,
    float gscale2 = 0.0f);

// SPEC-20B: Quad-segment gscale descriptor for T=1 stacked NVFP4 GEMV (attn_q + k + v + idx_qk).
struct Qwen4Nvfp4QuadScale {
    int split1;
    int split2;
    int split3;
    float gs0;
    float gs1;
    float gs2;
    float gs3;
};

void launch_qwen4_nvfp4_gs_gemv_quad_t1(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    Qwen4Nvfp4QuadScale qs,
    __nv_bfloat16* out,
    int N, int K,
    cudaStream_t stream);

// SPEC-20B: Fused T=1 NVFP4 stacked gate+up GEMV + SwiGLU (reads x once per row pair, bit-exact BF16).
void launch_qwen4_nvfp4_gate_up_swiglu_t1(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float gate_gs,
    float up_gs,
    __nv_bfloat16* out,
    int inter, int K,
    cudaStream_t stream);

// Fused shared_down (NVFP4) * sigmoid(glogit) + moe_out -> moe_out (M<=8, eliminates d_shared_out & add_gated_shared)
void launch_qwen4_shared_down_add_gated_nvfp4(
    const __nv_bfloat16* shared_gate,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    const __nv_bfloat16* shared_glogit,
    __nv_bfloat16* moe_out,
    int M, int D, int sh_inter, cudaStream_t stream,
    float gscale = 1.0f / 128.0f);

// Grouped WMMA BF16 Tensor Core NVFP4 MoE for prefill (T >= 16): reads each expert ONCE per layer
void launch_qwen4_moe_nvfp4_prefill(
    const __nv_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts,      // [e_count]
    int32_t* d_exp_offsets,     // [e_count + 1]
    int32_t* d_exp_cursors,     // [e_count]
    int32_t* d_sorted_tk,       // [T * K]
    int32_t* d_tk_to_sorted,    // [T * K]
    __nv_bfloat16* d_x_sorted,  // [T * K, D]
    __nv_bfloat16* act_buf,     // [T * K, inter]
    __nv_bfloat16* d_down_sorted,// [T * K, D]
    __nv_bfloat16* out,         // [T, D]
    int T, int E, int D, int inter, int K, cudaStream_t stream,
    int e_start = 0, int e_count = -1, bool use_nvfp4_tc = false);

// Batched argmax over [B, V] BF16 logits -> d_out_ids[B]
void launch_qwen4_argmax_batch(
    const __nv_bfloat16* logits, int B, int V, int32_t* d_out_ids, cudaStream_t stream);

// Batched argmax returning both (max_val, max_idx + idx_offset) for TP-sharded LM head
void launch_qwen4_argmax_val_batch(
    const __nv_bfloat16* logits, int B, int V, int32_t idx_offset,
    float* d_out_vals, int32_t* d_out_ids, cudaStream_t stream);

// Argmax over [V] BF16 logits
void launch_qwen4_argmax(
    const __nv_bfloat16* logits, int V, int32_t* d_out_id, cudaStream_t stream);

// ---------------------------------------------------------------------------
// Batched multi-slot kernels (B concurrent slots, L tokens per slot, T = B * L)
// ---------------------------------------------------------------------------
void launch_qwen4_causal_conv1d_silu_batch(
    const __nv_bfloat16* x,         // [B * L, x_row_stride >= C]
    const __nv_bfloat16* w,         // [C, ksize]
    __nv_bfloat16* const* d_states, // [B] each [(ksize-1), C]
    __nv_bfloat16* out,             // [B * L, C]
    int B, int L, int C, int ksize, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_states = nullptr,
    int x_row_stride = 0);

void launch_qwen4_gated_delta_rule_batch(
    const __nv_bfloat16* qkv_conv,  // [B * L, qkv_dim]
    const __nv_bfloat16* a,         // [B * L, ab_row_stride >= num_v_heads]
    const __nv_bfloat16* b,         // [B * L, ab_row_stride >= num_v_heads]
    const __nv_bfloat16* A_log,     // [num_v_heads]
    const __nv_bfloat16* dt_bias,   // [num_v_heads]
    float* const* d_states,         // [B] each [num_v_heads, 128, 128] FP32
    __nv_bfloat16* out,             // [B * L, val_dim]
    int B, int L, int num_k_heads, int num_v_heads, int head_dim, cudaStream_t stream,
    float* const* d_snap_states = nullptr,
    int ab_row_stride = 0);

void launch_qwen4_attn_qk_prep_batch(
    const __nv_bfloat16* q_proj_out,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* const* d_k_caches, __nv_bfloat16* const* d_v_caches,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream);

void launch_qwen4_qsa_k_compress_batch(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* const* d_k_tails, __nv_bfloat16* const* d_comp_ks,
    int B, int L, const int32_t* d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio,
    float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_tails = nullptr);

void launch_qwen4_qsa_prep_and_compress_batch(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out,
    __nv_bfloat16* const* d_k_tails, __nv_bfloat16* const* d_comp_ks,
    int B, int L, const int32_t* d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio, int budget,
    float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_tails = nullptr);

void launch_qwen4_dense_attn_batch(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches, __nv_bfloat16* const* d_v_caches,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, cudaStream_t stream);

void launch_qwen4_sparse_attn_batch(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches, __nv_bfloat16* const* d_v_caches,
    const __nv_bfloat16* idx_q, __nv_bfloat16* const* d_comp_ks,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int B, int L, const int32_t* d_positions, int max_groups_stride,
    int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream);

// Blackwell sm_100+ NVFP4 W4A4 small-M TC GEMM (M <= 32, K % 128 == 0, N % 32 == 0)
void init_qwen4_w4a4_scratch();
void launch_qwen4_nvfp4_w4a4_small_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_scale,
    __nv_bfloat16* out_bf16,
    int M, int N, int K,
    cudaStream_t stream);

// Blackwell sm_100+ NVFP4 W4A4 Split-K=8 HC down + SiLU(x / hc) (M <= 32, N == 256, K == 8192)
void launch_qwen4_hc_down_silu_w4a4_tc(
    const __nv_bfloat16* x_norm,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    __nv_bfloat16* hc_down_out,
    int T, int hc_count, int hc_lowrank, int hc_D,
    cudaStream_t stream);

// Scaled NVFP4 W4A16 GEMM (supports arbitrary pre-quantized weight_scale_2 global_scale on sm_80+)
void launch_qwen4_nvfp4_w4a16_scaled(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_scale,
    float global_scale,
    __nv_bfloat16* out_bf16,
    int M, int N, int K,
    cudaStream_t stream);

struct Qwen4Nvfp4MatDesc {
    const uint8_t* fp4;
    const uint8_t* sc;
    float global_scale;
    __nv_bfloat16* out;
    int N;
};

// Multi-output fused T=1 scaled NVFP4 GEMV (shares input X across up to 4 matrices with independent global_scale)
void launch_qwen4_nvfp4_w4a16_scaled_multi_t1(
    const __nv_bfloat16* x,
    const Qwen4Nvfp4MatDesc* mats,
    int num_mats,
    int K,
    cudaStream_t stream);

// Fused T=1 BF16 GEMV pair (shares input X across 2 small matrices, e.g. lin_in_proj_a & lin_in_proj_b)
void launch_qwen4_bf16_gemv_pair(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w0, __nv_bfloat16* y0, int N0,
    const __nv_bfloat16* w1, __nv_bfloat16* y1, int N1,
    int K, cudaStream_t stream);
// Resident Q3_G32_SYM_FP8 MoE forward (3.25 bpw Lloyd-Max 8-level LUT, group_size=32)
void launch_qwen4_moe_q3_resident(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __nv_bfloat16* act_buf,
    __nv_bfloat16* out,
    int T, int D, int inter, int K,
    cudaStream_t stream,
    int e_start = 0, int e_count = -1, bool accumulate = false, float* fp32_accum = nullptr);

void launch_qwen4_moe_q3_prefill(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __nv_bfloat16* d_x_sorted, __nv_bfloat16* act_buf, __nv_bfloat16* d_down_sorted,
    __nv_bfloat16* out, int T, int E, int D, int inter, int K,
    cudaStream_t stream,
    int e_start = 0, int e_count = -1);

// Resident Q2_G32_SYM_FP8 MoE forward (2.25 bpw Lloyd-Max 4-level LUT, group_size=32)
void launch_qwen4_moe_q2_resident(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __nv_bfloat16* act_buf,
    __nv_bfloat16* out,
    int T, int D, int inter, int K,
    cudaStream_t stream,
    int e_start = 0, int e_count = -1, bool accumulate = false, float* fp32_accum = nullptr);

void launch_qwen4_moe_q2_prefill(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __nv_bfloat16* d_x_sorted, __nv_bfloat16* act_buf, __nv_bfloat16* d_down_sorted,
    __nv_bfloat16* out, int T, int E, int D, int inter, int K,
    cudaStream_t stream,
    int e_start = 0, int e_count = -1);

void launch_qwen4_moe_fp8_b128(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    __nv_bfloat16* act_buf,
    __nv_bfloat16* out,
    int T, int D, int inter, int K,
    cudaStream_t stream,
    int e_start = 0, int e_count = -1);

void launch_qwen4_moe_fp8_b128_prefill(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __nv_bfloat16* d_x_sorted, __nv_bfloat16* act_buf, __nv_bfloat16* d_down_sorted,
    __nv_bfloat16* out, int T, int E, int D, int inter, int K,
    cudaStream_t stream,
    int e_start = 0, int e_count = -1, bool use_fp8_tc = false);

// Tiered 3-Tier Hybrid MoE (VRAM LFU pool / PCIe-staged slots) for Q3_G32_SYM_FP8 & NVFP4
struct Qwen4TieredOffsets {
    size_t slot_stride = 0;
    size_t off_gate_w = 0, off_gate_sc = 0;
    size_t off_up_w = 0,   off_up_sc = 0;
    size_t off_down_w = 0, off_down_sc = 0;
    size_t off_gs = 0; // float[3]: {gate_gs, up_gs, down_gs}
};

void launch_qwen4_moe_tiered(
    bool is_q3,
    const __nv_bfloat16* x,
    const uint8_t* d_pool_base,
    const Qwen4TieredOffsets& off,
    const int32_t* d_job_tokens,
    const int32_t* d_job_slots,
    const float* d_job_weights,
    const int32_t* d_tok_offsets,
    int num_jobs, int T, int D, int inter,
    float* act_buf_f32,
    float* out_f32,
    bool add_to_out,
    cudaStream_t stream);

void launch_qwen4_bf16_add_inplace_ext(
    __nv_bfloat16* dst, const __nv_bfloat16* src, int n, cudaStream_t stream);

void launch_qwen4_f32_add_inplace_ext(
    float* dst, const float* src, int n, cudaStream_t stream);

void launch_qwen4_f32_to_bf16_ext(
    const float* src, __nv_bfloat16* dst, int n, cudaStream_t stream);

// Adaptive-Loop Sidecar kernels
void launch_qwen4_loop_entry_prep(
    const __nv_bfloat16* anchor, const __nv_bfloat16* s_prev,
    const float* norm_s_w, const float* norm_a_w,
    float* cat_out, float* s_hat_out, float* af_rms_out,
    int T, int hc, int H, float eps, bool mul_ref_rms, cudaStream_t stream);

void launch_qwen4_loop_bf16w_f32io_proj(
    const float* X, const __nv_bfloat16* W, float* Y,
    int T, int N, int K, cudaStream_t stream);

void launch_qwen4_loop_entry_combine(
    const __nv_bfloat16* anchor, const float* s_hat, const float* delta,
    const float* af_rms, const float* gs_tanh, const float* gm_eff,
    __nv_bfloat16* out, int T, int hc, int H, float eps, bool delta_rms_match,
    cudaStream_t stream);

void launch_qwen4_loop_mixer_norm(
    const __nv_bfloat16* m_prev, const float* norm_w, float* u_out,
    int T, int hc, int H, float eps, cudaStream_t stream);

void launch_qwen4_loop_mixer_combine(
    __nv_bfloat16* x, const float* delta, const float* g_eff, const float* dk_eff,
    int T, int hc, int H, float eps, bool delta_rms_match, cudaStream_t stream);

void launch_qwen4_loop_hc_syndrome(
    const __nv_bfloat16* h, float* syndrome,
    int T, int hc, int H, cudaStream_t stream);

void launch_qwen4_loop_masked_copy(
    const __nv_bfloat16* src, const uint8_t* mask, __nv_bfloat16* dst,
    int T, int SD, cudaStream_t stream);

void launch_qwen4_loop_kv_snap_dpos(
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, __nv_bfloat16* idx_comp_k,
    __nv_bfloat16* snap_k,  __nv_bfloat16* snap_v,  __nv_bfloat16* snap_idx_comp_k,
    const int32_t* d_pos, int kv_dim, int idx_dim, int compress_ratio,
    bool is_restore, cudaStream_t stream);

// SPEC-16A: Certified LM-Head Screening (Clean-Room Apache-2.0)
// Quantizes BF16 weight rows to symmetric int8 + FP32 scale + FP64-computed Cauchy-Schwarz + Higham L2 bound.
void launch_qwen4_quantize_bf16_to_q8_certified(
    const __nv_bfloat16* w_bf16, int8_t* out_q, float* out_scale, float* out_err_l2,
    int N, int K, cudaStream_t stream);

// SPEC-20A: Certified Q6_G64 LM-Head Screening (Clean-Room Apache-2.0)
// Quantizes BF16 weight rows (K multiple of 64) to row-planar 4+2 packed 6-bit codes
// (48 bytes = 3 x uint4 per 64-weight group) + IEEE FP16 group scales + FP64 Cauchy-Schwarz + Higham L2 bound.
void launch_qwen4_quantize_bf16_to_q6_g64_certified(
    const __nv_bfloat16* w_bf16,
    uint8_t* out_q6, uint16_t* out_scales_f16, float* out_err_l2,
    int N, int K, cudaStream_t stream);

// Runs Pass 0 (||x||_2 + init), Pass 1 (Q8 screen + monotonic atomicMax L_max), Pass 2 (collect certified survivors).
// Returns survivor list in d_survivors[0..min(*d_surv_count, max_survivors)-1].
void launch_qwen4_lm_head_q8_screen(
    const __nv_bfloat16* x,
    const int8_t* q_w, const float* scale_w, const float* err_l2,
    float* d_yhat, float* d_x_norm, int32_t* d_lmax_ord,
    int32_t* d_survivors, int32_t* d_surv_count, int32_t* d_nonfinite,
    int V, int K, int max_survivors, cudaStream_t stream);

// SPEC-20A: Runs Pass 0 (||x||_2 + init), Pass 1 (Q6_G64 screen + monotonic atomicMax L_max), Pass 2 (collect certified survivors).
// Returns survivor list in d_survivors[0..min(*d_surv_count, max_survivors)-1].
void launch_qwen4_head_screen_q6_g64(
    const __nv_bfloat16* x,
    const uint8_t* q6_w, const uint16_t* scales_f16, const float* err_l2,
    float* d_yhat, float* d_x_norm, int32_t* d_lmax_ord,
    int32_t* d_survivors, int32_t* d_surv_count, int32_t* d_nonfinite,
    int V, int K, int max_survivors, cudaStream_t stream);

// Pass 3 (VRAM BF16 mode): exact BF16-rounded refinement over certified survivors (or early-exit if |S|==1) + pick argmax.
// Sets *d_need_fallback = 1 if nonfinite || surv_count == 0 || surv_count > max_survivors.
void launch_qwen4_lm_head_screen_refine_vram(
    const __nv_bfloat16* x, const __nv_bfloat16* w_bf16,
    const int32_t* d_survivors, const int32_t* d_surv_count, const int32_t* d_nonfinite,
    float* d_surv_logits, int32_t* d_argmax, int32_t* d_need_fallback,
    int K, int max_survivors, cudaStream_t stream);

// Pass 3 (Host-offloaded packed BF16 mode): exact BF16-rounded refinement over sc contiguous rows in d_packed_rows[sc, K].
void launch_qwen4_lm_head_screen_refine_packed(
    const __nv_bfloat16* x, const __nv_bfloat16* d_packed_rows,
    const int32_t* d_survivors, int sc,
    float* d_surv_logits, int32_t* d_argmax,
    int K, cudaStream_t stream);

// SPEC-20C: Certified Sampling LM-Head Screen (temp > 0, top_k / min_p / top_p tail-mass).
// Runs Pass 0+1 (Q8 or Q6_G64), resolves tight certified threshold (via 256-bin histogram for top_k),
// and collects certified survivors into d_survivors[0..min(*d_surv_count, max_survivors)-1],
// plus worst-case pruned softmax weight upper bound in *d_pruned_mass_ub when tail-mass mode is active.
void launch_qwen4_lm_head_q8_screen_sampled(
    const __nv_bfloat16* x,
    const int8_t* q_w, const float* scale_w, const float* err_l2,
    float* d_yhat, float* d_x_norm, int32_t* d_lmax_ord,
    uint32_t* d_hist, float* d_thresh_f32, float* d_lmax_safe_f32, float* d_pruned_mass_ub,
    int32_t* d_tail_tightened,
    int32_t* d_survivors, int32_t* d_surv_count, int32_t* d_nonfinite,
    int V, int K, int max_survivors,
    float temp, float top_p, int top_k_eff, float min_p, float dry_lmax_shift, int32_t force_include_tok,
    cudaStream_t stream);

void launch_qwen4_head_screen_q6_g64_sampled(
    const __nv_bfloat16* x,
    const uint8_t* q6_w, const uint16_t* scales_f16, const float* err_l2,
    float* d_yhat, float* d_x_norm, int32_t* d_lmax_ord,
    uint32_t* d_hist, float* d_thresh_f32, float* d_lmax_safe_f32, float* d_pruned_mass_ub,
    int32_t* d_tail_tightened,
    int32_t* d_survivors, int32_t* d_surv_count, int32_t* d_nonfinite,
    int V, int K, int max_survivors,
    float temp, float top_p, int top_k_eff, float min_p, float dry_lmax_shift, int32_t force_include_tok,
    cudaStream_t stream);

// Pass 3 (Sampled logits): exact BF16-rounded logits for all sc survivors (without argmax).
void launch_qwen4_lm_head_screen_refine_vram_logits(
    const __nv_bfloat16* x, const __nv_bfloat16* w_bf16,
    const int32_t* d_survivors, int sc,
    float* d_surv_logits, int K, cudaStream_t stream);

void launch_qwen4_lm_head_screen_refine_packed_logits(
    const __nv_bfloat16* x, const __nv_bfloat16* d_packed_rows,
    int sc, float* d_surv_logits, int K, cudaStream_t stream);

// SPEC-22: Deterministic FP64 activation importance accumulation (E[x_j^2] for --dump-imatrix).
// 1 thread per column j < D -> zero atomics, 0 B spills, 100% deterministic.
void launch_qwen4_imatrix_accum_bf16(
    const __nv_bfloat16* x, double* d_accum, int T, int D, cudaStream_t stream);

} // namespace ink
