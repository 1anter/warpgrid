#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

void launch_mg_embed_norm_nvfp4(
    const int32_t* d_tokens,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    float eps,
    cudaStream_t stream);

void launch_mg_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    cudaStream_t stream);

void launch_mg_centered_rmsnorm_residual_add(
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* w,
    __nv_bfloat16* residual,
    int rows,
    int D,
    float eps,
    cudaStream_t stream);

void launch_mg_post_norm_res_pre_norm(
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* post_w,
    __nv_bfloat16* residual,
    const __nv_bfloat16* next_w,
    __nv_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    cudaStream_t stream);

void launch_mg_nvfp4_gemv(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream);

void launch_mg_nvfp4_gemv_qkvg(
    const __nv_bfloat16* x,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Nq, __nv_bfloat16* yq,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int Nk, __nv_bfloat16* yk,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Nv, __nv_bfloat16* yv,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Ng, __nv_bfloat16* yg,
    int M,
    int K,
    cudaStream_t stream);

void launch_mg_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* x,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    __nv_bfloat16* out,
    int M,
    int inter,
    int K,
    cudaStream_t stream);

void launch_mg_swiglu(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int n,
    cudaStream_t stream);

void launch_mg_qk_norm_rope_kv_write(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream);

void launch_mg_qk_norm_rope_kv_write_batch(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream);

void launch_mg_attn_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream);

void launch_mg_attn_gated_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    __nv_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream);

void launch_mg_nvfp4_lm_head_softcap(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    cudaStream_t stream);

void launch_mg_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* dst_bf16,
    int N,
    int K,
    cudaStream_t stream);

void launch_mg_nvfp4_bf16_tc_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream);

void launch_mg_argmax_f32(
    const float* logits,
    int B,
    int V,
    int32_t* d_out_ids,
    cudaStream_t stream);

void launch_mg_swizzle_nvfp4_scales(
    const uint8_t* src,
    uint8_t* dst,
    int N,
    int K_s,
    cudaStream_t stream);

void launch_mg_quant_bf16_to_nvfp4_swiz(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int K,
    cudaStream_t stream);

void launch_mg_swiglu_quant_nvfp4_swiz(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I,
    cudaStream_t stream);

}
