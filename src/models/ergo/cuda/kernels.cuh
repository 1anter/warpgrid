#pragma once
#include "models/ergo/config.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

void ergo_embed_lookup(
    const __nv_bfloat16* d_embed,
    const int32_t* d_tokens,
    __nv_bfloat16* d_out,
    int T, int D, cudaStream_t stream);

void ergo_rmsnorm_f32w(
    const __nv_bfloat16* x,
    const float* w,
    __nv_bfloat16* out,
    int T, int D, float eps, cudaStream_t stream);

void ergo_residual_scale_add(
    const __nv_bfloat16* residual,
    const float* residual_scale,
    const __nv_bfloat16* sub_out,
    __nv_bfloat16* out,
    int T, int D, cudaStream_t stream);

void ergo_post_norm_res_add_next_norm(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* proj_out,
    const float* post_norm_w,
    const float* res_scale,
    const float* next_norm_w,
    __nv_bfloat16* next_norm_out,
    int T, int D, float eps, cudaStream_t stream);

void ergo_qk_norm_rope(
    __nv_bfloat16* qkv,
    const float* q_norm_w,
    const float* k_norm_w,
    int T, int start_pos,
    int n_heads, int n_kv_heads, int head_dim,
    bool apply_rope, float rope_theta, float eps,
    cudaStream_t stream);

void ergo_kv_write_and_attn(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    __nv_bfloat16* attn_out,
    int T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim,
    int window_size, float attn_scale,
    cudaStream_t stream,
    float* split_buf = nullptr);

void ergo_kv_write_and_attn_fp8(
    const __nv_bfloat16* qkv,
    uint8_t* k_cache_fp8,
    uint8_t* v_cache_fp8,
    __nv_bfloat16* attn_out,
    int T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim,
    int window_size, float attn_scale,
    cudaStream_t stream,
    float* split_buf = nullptr);

void ergo_relu2_inplace(__nv_bfloat16* x, int64_t n, cudaStream_t stream);

void ergo_router_sigmoid_topk(
    const float* logits,
    const float* router_bias,
    int32_t* topk_ids,
    float* topk_wts,
    int T, int E, int K, float scaling_factor,
    cudaStream_t stream,
    float router_top_p = 1.0f,
    int router_min_k = 0);

void ergo_expert_output_rmsnorm_accum(
    const float* expert_out,
    const float* norm_scale,
    float weight,
    float* accum_out,
    int D, float eps, cudaStream_t stream);

void ergo_bf16_output_rmsnorm_accum(
    const __nv_bfloat16* shared_out,
    const float* norm_scale,
    float weight,
    float* accum_out,
    int D, float eps, cudaStream_t stream, int T = 1);

void ergo_bf16_gemv_f32_col(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_kn,
    float* y,
    int N, int K, cudaStream_t stream);

void ergo_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t n, cudaStream_t stream);
void ergo_bf16_to_f32(const __nv_bfloat16* src, float* dst, int64_t n, cudaStream_t stream);

void ergo_exl3_hadamard128_pre_bf16_to_bf16(
    const __nv_bfloat16* x,
    const uint16_t* suh_f16,
    __nv_bfloat16* out_bf16,
    int M, int K, cudaStream_t stream);

void ergo_exl3_hadamard128_post_svh_bf16(
    __nv_bfloat16* y,
    const uint16_t* svh_f16,
    int M, int N, bool apply_relu2, cudaStream_t stream);

void ergo_exl3_hadamard128_post_svh_f32(
    float* y,
    const uint16_t* svh_f16,
    int M, int N, cudaStream_t stream);

void ergo_exl3_dequant_inner_bf16(
    const uint8_t* trellis,
    uint16_t bpb,
    int N, int K,
    __nv_bfloat16* out_bf16,
    cudaStream_t stream);

void ergo_exl3_gemv_bf16_in(
    const __nv_bfloat16* x_bf16,
    const uint8_t* trellis,
    const uint16_t* suh_f16,
    const uint16_t* svh_f16,
    float* xh_scratch,
    float* y_f32,
    __nv_bfloat16* y_bf16,
    int M, int N, int K,
    uint16_t bpb,
    bool apply_relu2,
    cudaStream_t stream);

void ergo_exl3_gemv_f32_in(
    const float* x_f32,
    const uint8_t* trellis,
    const uint16_t* suh_f16,
    const uint16_t* svh_f16,
    float* xh_scratch,
    float* y_f32,
    int M, int N, int K,
    uint16_t bpb,
    bool apply_relu2,
    cudaStream_t stream);

void ergo_fp8_rowwise_dequant_bf16(
    const uint8_t* w_fp8,
    const float* w_scale,
    __nv_bfloat16* out_bf16,
    int rows, int cols, cudaStream_t stream);

void ergo_fp8_rowwise_gemv(
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const float* w_scale,
    __nv_bfloat16* y,
    int N, int K, cudaStream_t stream);

void ergo_fp8_rowwise_gemm_small(
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const float* w_scale,
    __nv_bfloat16* y,
    int M, int N, int K, cudaStream_t stream);

void ergo_moe_expert_up_relu2(
    const __nv_bfloat16* x,
    const uint8_t* blob,
    const ErgoExpertLayout& layout,
    float* inter_out,
    cudaStream_t stream);

void ergo_moe_expert_down(
    const float* inter_in,
    const uint8_t* blob,
    const ErgoExpertLayout& layout,
    float* out_f32,
    cudaStream_t stream);

struct ErgoBatchRows {
    int m = 0;
    int idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

void ergo_moe_expert_up_relu2_batch(
    const __nv_bfloat16* x_table,
    ErgoBatchRows rows,
    int x_stride,
    const uint8_t* blob,
    const ErgoExpertLayout& layout,
    float* inter_out,
    cudaStream_t stream);

void ergo_moe_expert_down_batch(
    const float* inter_in,
    int M,
    const uint8_t* blob,
    const ErgoExpertLayout& layout,
    float* out_f32,
    cudaStream_t stream);

void ergo_moe_expert_dequant_bf16(
    const uint8_t* blob,
    const ErgoExpertLayout& layout,
    bool is_down,
    __nv_bfloat16* out_bf16,
    cudaStream_t stream);

void ergo_hadamard64_rows_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    int M, int D, cudaStream_t stream);

void ergo_hadamard64_rows_f32(
    const float* src,
    float* dst,
    int M, int D, cudaStream_t stream);

void ergo_gather_rows_bf16(
    const __nv_bfloat16* src,
    const int32_t* row_ids,
    __nv_bfloat16* dst,
    int M, int D, cudaStream_t stream);

void ergo_expert_batch_rmsnorm_accum(
    const float* expert_out,
    const float* norm_scale,
    const int32_t* row_ids,
    const float* wts,
    float* accum_out,
    int M, int D, float eps, cudaStream_t stream);

void ergo_add_f32_inplace(
    float* dst,
    const float* src,
    int64_t n, cudaStream_t stream);

void ergo_argmax_bf16(
    const __nv_bfloat16* logits,
    int32_t* d_out_tok,
    int V, cudaStream_t stream);

void ergo_transpose_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    int rows, int cols, cudaStream_t stream);

void ergo_gather_chunk_rows_bf16(
    const __nv_bfloat16* chunk,
    const int32_t* d_hot_map,
    int draft_vocab, int row_start, int chunk_rows,
    __nv_bfloat16* d_out, int D, cudaStream_t stream);

bool ergo_exl3_expert_fused_mma(
    const __nv_bfloat16* x_bf16_or_table,
    const int32_t* row_ids_or_null,
    const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint16_t up_bpb,
    const uint8_t* dn_trellis, const uint16_t* dn_suh, const uint16_t* dn_svh, uint16_t dn_bpb,
    float* xh_scratch, float* out_f32,
    int M, int I_moe, int D, cudaStream_t stream);

}
