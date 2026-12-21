#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {

void launch_mg_embed_norm_nvfp4(
    const int32_t* d_tokens,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    float eps,
    hipStream_t stream);

void launch_mg_rmsnorm(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    hipStream_t stream);

void launch_mg_centered_rmsnorm_residual_add(
    const __hip_bfloat16* sub_out,
    const __hip_bfloat16* w,
    __hip_bfloat16* residual,
    int rows,
    int D,
    float eps,
    hipStream_t stream);

void launch_mg_post_norm_res_pre_norm(
    const __hip_bfloat16* sub_out,
    const __hip_bfloat16* post_w,
    __hip_bfloat16* residual,
    const __hip_bfloat16* next_w,
    __hip_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    hipStream_t stream);

void launch_mg_nvfp4_gemv(
    const __hip_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    hipStream_t stream,
    float* splitk_scratch = nullptr,
    size_t splitk_scratch_floats = 0);

void launch_mg_nvfp4_gemv_qkvg(
    const __hip_bfloat16* x,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Nq, __hip_bfloat16* yq,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int Nk, __hip_bfloat16* yk,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Nv, __hip_bfloat16* yv,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Ng, __hip_bfloat16* yg,
    int M,
    int K,
    hipStream_t stream);

void launch_mg_nvfp4_gate_up_swiglu(
    const __hip_bfloat16* x,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    __hip_bfloat16* out,
    int M,
    int inter,
    int K,
    hipStream_t stream);

void launch_mg_swiglu(
    const __hip_bfloat16* gate,
    const __hip_bfloat16* up,
    __hip_bfloat16* out,
    int n,
    hipStream_t stream);

void launch_mg_qk_norm_rope_kv_write(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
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
    hipStream_t stream);

void launch_mg_qk_norm_rope_kv_write_batch(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* const* d_k_caches,
    __hip_bfloat16* const* d_v_caches,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    hipStream_t stream);

struct MuseGlimmerAttnSplitkScratch {
    float* m = nullptr;
    float* l = nullptr;
    float* o = nullptr;
    int max_T = 0;
    int max_Hq = 0;
    int max_splits = 0;
};

void launch_mg_attn_gated(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    __hip_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk = nullptr);

void launch_mg_attn_gated_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    __hip_bfloat16* const* d_k_caches,
    __hip_bfloat16* const* d_v_caches,
    __hip_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    hipStream_t stream);

void launch_mg_nvfp4_lm_head_softcap(
    const __hip_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    hipStream_t stream);

void launch_mg_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* dst_bf16,
    int N,
    int K,
    hipStream_t stream);

void launch_mg_argmax_f32(
    const float* logits,
    int B,
    int V,
    int32_t* d_out_ids,
    hipStream_t stream);

void launch_mg_add_inplace(
    __hip_bfloat16* dst,
    const __hip_bfloat16* src,
    int n,
    hipStream_t stream);

}
