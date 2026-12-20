#pragma once
#include "dflash2/cuda/engine.cuh"
#include "models/nemochonk/config.hpp"
#include "models/nemochonk/cuda/kernels.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ink {

struct NemoChonkDf2Nvfp4 {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
};

struct NemoChonkDf2LayerWeights {
    NemoChonkDf2Nvfp4 q_fp4;
    NemoChonkDf2Nvfp4 k_fp4;
    NemoChonkDf2Nvfp4 v_fp4;
    NemoChonkDf2Nvfp4 o_fp4;
    NemoChonkDf2Nvfp4 gate_fp4;
    NemoChonkDf2Nvfp4 up_fp4;
    NemoChonkDf2Nvfp4 down_fp4;
    __nv_bfloat16* q_bf16 = nullptr;
    __nv_bfloat16* k_bf16 = nullptr;
    __nv_bfloat16* v_bf16 = nullptr;
    __nv_bfloat16* o_bf16 = nullptr;
    __nv_bfloat16* gate_bf16 = nullptr;
    __nv_bfloat16* up_bf16 = nullptr;
    __nv_bfloat16* down_bf16 = nullptr;
    __nv_bfloat16* attn_conv_proj = nullptr;
    __nv_bfloat16* mlp_conv_proj = nullptr;
};

inline void launch_ncdf_grouped_dyn_conv(
    const __nv_bfloat16* x,
    const __nv_bfloat16* base_k,
    const __nv_bfloat16* dyn_k,
    __nv_bfloat16* out,
    int T,
    int D,
    int group_size,
    int kernel_size,
    int half_idx,
    cudaStream_t stream) {
    dflash2_cuda::launch_grouped_dyn_conv(x, base_k, dyn_k, out, T, D, group_size, kernel_size, half_idx, stream);
}

inline void launch_ncdf_head_norm_rope(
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
    cudaStream_t stream) {
    dflash2_cuda::launch_head_norm_rope(x, w, T, H, HD, start_pos, d_start_pos, theta, eps, use_rope, stream);
}

inline void launch_ncdf_block_attn(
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
    cudaStream_t stream) {
    dflash2_cuda::launch_block_attn(
        q_blk, k_blk, v_blk, k_cache, v_cache, out, d_anchor_pos,
        blk, cap, window_size, n_heads, n_kv_heads, head_dim, stream);
}

inline void launch_ncdf_topk(
    float* logits,
    float* top_vals,
    int32_t* top_ids,
    int M,
    int V,
    int K,
    cudaStream_t stream) {
    dflash2_cuda::launch_topk_f32(logits, top_vals, top_ids, nullptr, M, V, K, stream);
}

class NemoChonkDFlash2Cuda {
public:
    DFlash2CudaEngine engine;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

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
    int target_vocab_start = 0;
    int tp_size = 1;
    int tp_rank = 0;
    bool use_nvfp4 = false;

    NemoChonkDFlash2Config cfg;
    int hot_vocab = 65536;
    int swa_window = 0;
    int max_kv_cap = 0;
    int max_slots = 1;
    bool loaded = false;
    bool use_cuda_graph = true;

    NemoChonkDf2Nvfp4 df2_fc_fp4;
    __nv_bfloat16* df2_fc_bf16 = nullptr;
    __nv_bfloat16* df2_sel_hproj = nullptr;
    std::vector<NemoChonkDf2LayerWeights> nvfp4_layers;

    float* d_logits_f32 = nullptr;
    float* d_exl3_xh = nullptr;
    float* d_local_top_v = nullptr;
    int32_t* d_local_top_i = nullptr;
    float* d_topk_send_f32 = nullptr;
    float* d_topk_all_f32 = nullptr;
    std::function<void(const float*, float*, size_t, cudaStream_t)> allgather_f32_fn;

    ~NemoChonkDFlash2Cuda() = default;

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
              bool lm_exl3_n_major = false,
              int in_tp_size = 1,
              int in_tp_rank = 0,
              int vocab_start = 0,
              bool draft_nvfp4 = false,
              std::function<void(__nv_bfloat16*, size_t, cudaStream_t)> allreduce_bf16_fn = nullptr,
              std::function<void(const float*, float*, size_t, cudaStream_t)> in_allgather_f32_fn = nullptr);

    void reset_slot(int slot_id);
    void store_context_kv(const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    int draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                     const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
    int draft_tree(int32_t anchor_tok, int anchor_pos, int num_draft, int tree_size,
                   DFlash2TreeResult* h_out_tree, int slot_id = 0,
                   const DFlash2SelectParams* sel_params = nullptr);

private:
    NemoChonkDf2Nvfp4 quant_nvfp4(const __nv_bfloat16* w, int N, int K);
    void linear_proj(const __nv_bfloat16* X, const __nv_bfloat16* W_bf16, const NemoChonkDf2Nvfp4& W_fp4,
                     __nv_bfloat16* Y, int M, int N, int K, cudaStream_t st);
    void lm_head_f32(const __nv_bfloat16* X, float* Y, int M, cudaStream_t st);
};

}
