#pragma once
#include "models/nemochonk/config.hpp"
#include "models/nemochonk/cuda/kernels.cuh"
#include "safetensors.hpp"
#include "sampling.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ink {

void launch_ncdf_grouped_dyn_conv(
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

void launch_ncdf_head_norm_rope(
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

void launch_ncdf_block_attn(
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

void launch_ncdf_topk(
    float* logits,
    float* top_vals,
    int32_t* top_ids,
    int M,
    int V,
    int K,
    cudaStream_t stream);

struct NemoChonkDf2LayerCuda {
    __nv_bfloat16* input_ln = nullptr;
    __nv_bfloat16* post_ln = nullptr;
    __nv_bfloat16* q_norm = nullptr;
    __nv_bfloat16* k_norm = nullptr;
    __nv_bfloat16* attn_conv_base = nullptr;
    __nv_bfloat16* attn_conv_proj = nullptr;
    __nv_bfloat16* mlp_conv_base = nullptr;
    __nv_bfloat16* mlp_conv_proj = nullptr;
    __nv_bfloat16* q_proj = nullptr;
    __nv_bfloat16* k_proj = nullptr;
    __nv_bfloat16* v_proj = nullptr;
    __nv_bfloat16* o_proj = nullptr;
    __nv_bfloat16* gate_proj = nullptr;
    __nv_bfloat16* up_proj = nullptr;
    __nv_bfloat16* down_proj = nullptr;
};

class NemoChonkDFlash2Cuda {
public:
    SafetensorsFile st;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    const __nv_bfloat16* target_embed = nullptr;
    const __nv_bfloat16* target_lm_bf16 = nullptr;
    const uint8_t* target_lm_fp8 = nullptr;
    const float* target_lm_scale_f32 = nullptr;
    const uint8_t* target_lm_scale_u8 = nullptr;
    const uint8_t* target_lm_exl3_trellis = nullptr;
    const uint16_t* target_lm_exl3_suh = nullptr;
    const uint16_t* target_lm_exl3_svh = nullptr;
    int target_lm_exl3_bits = 0;
    bool target_lm_exl3_n_major = false;
    int target_vocab_size = 262144;
    int target_vocab_local = 262144;

    NemoChonkDFlash2Config cfg;
    int hot_vocab = 65536;
    int swa_window = 0;
    int max_kv_cap = 0;
    int max_slots = 1;
    bool loaded = false;

    __nv_bfloat16* df2_fc = nullptr;
    __nv_bfloat16* df2_hidden_norm = nullptr;
    __nv_bfloat16* df2_final_norm = nullptr;
    __nv_bfloat16* df2_sel_hproj = nullptr;
    __nv_bfloat16* df2_sel_pred_cb = nullptr;
    __nv_bfloat16* df2_sel_succ_cb = nullptr;
    std::vector<NemoChonkDf2LayerCuda> layers;

    std::vector<int> layer_kv_cap;
    std::vector<__nv_bfloat16*> k_cache;
    std::vector<__nv_bfloat16*> v_cache;

    __nv_bfloat16* d_ctx_cat = nullptr;
    __nv_bfloat16* d_ctx_fc = nullptr;
    __nv_bfloat16* d_ctx_norm = nullptr;
    __nv_bfloat16* d_ctx_k = nullptr;
    __nv_bfloat16* d_ctx_v = nullptr;
    int max_ctx_cap = 0;

    int32_t* d_df2_tokens = nullptr;
    __nv_bfloat16* d_res = nullptr;
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_xc = nullptr;
    __nv_bfloat16* d_dyn = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_proj_out = nullptr;
    __nv_bfloat16* d_mlp_g = nullptr;
    __nv_bfloat16* d_mlp_u = nullptr;
    __nv_bfloat16* d_h_sel = nullptr;
    float* d_logits_f32 = nullptr;
    float* d_exl3_xh = nullptr;
    float* d_top_v = nullptr;
    int32_t* d_top_i = nullptr;
    int32_t* d_anchor_tok = nullptr;
    int32_t* d_anchor_pos = nullptr;
    int32_t* d_draft_tok = nullptr;
    DraftTokenDist* d_q_out = nullptr;

    bool use_cuda_graph = true;
    std::vector<std::array<cudaGraphExec_t, 17>> draft_graphs;
    std::vector<void*> allocs;

    ~NemoChonkDFlash2Cuda();

    void load(const std::string& df2_dir,
              const __nv_bfloat16* embed_bf16,
              const __nv_bfloat16* lm_bf16,
              const uint8_t* lm_fp8,
              const float* lm_scale_f32,
              const uint8_t* lm_scale_u8,
              int vocab_size,
              int vocab_local,
              int target_dim,
              int max_seq_len,
              cublasHandle_t shared_cublas,
              cudaStream_t shared_stream,
              int max_ctx_chunk,
              int n_slots,
              const uint8_t* lm_exl3_trellis = nullptr,
              const uint16_t* lm_exl3_suh = nullptr,
              const uint16_t* lm_exl3_svh = nullptr,
              int lm_exl3_bits = 0,
              bool lm_exl3_n_major = false);

    void reset_slot(int slot_id);
    void store_context_kv(const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    int draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                     const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);

private:
    void* gpu_alloc(size_t bytes);
    __nv_bfloat16* load_bf16(const std::string& name);
    void bf16_linear(const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N, int K);
    void lm_head_f32(const __nv_bfloat16* X, float* Y, int M);
};

}
