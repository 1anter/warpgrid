#pragma once
#include "models/inkling/cuda/dspark.hpp"
#include "models/muse_glimmer/cuda/kernels.cuh"
#include "safetensors.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ink {

struct MuseGlimmerDf2Nvfp4 {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
    int N = 0;
    int K = 0;
    float global_scale = 1.0f;
};

struct MuseGlimmerDf2Layer {
    __nv_bfloat16* input_ln = nullptr;
    __nv_bfloat16* post_ln = nullptr;
    __nv_bfloat16* q_norm = nullptr;
    __nv_bfloat16* k_norm = nullptr;
    __nv_bfloat16* attn_conv_base = nullptr;
    __nv_bfloat16* attn_conv_proj = nullptr;
    __nv_bfloat16* mlp_conv_base = nullptr;
    __nv_bfloat16* mlp_conv_proj = nullptr;
    MuseGlimmerDf2Nvfp4 q_proj;
    MuseGlimmerDf2Nvfp4 k_proj;
    MuseGlimmerDf2Nvfp4 v_proj;
    MuseGlimmerDf2Nvfp4 o_proj;
    MuseGlimmerDf2Nvfp4 gate_proj;
    MuseGlimmerDf2Nvfp4 up_proj;
    MuseGlimmerDf2Nvfp4 down_proj;
};

class MuseGlimmerDFlash2 {
public:
    SafetensorsFile st;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    const uint8_t* target_embed_fp4 = nullptr;
    const uint8_t* target_embed_sc = nullptr;
    float target_embed_gscale = 1.0f;
    float target_rms_eps = 1e-5f;
    float target_output_mult = 1.0f;
    float target_logit_softcap = 20.0f;

    int num_layers = 5;
    int hidden_size = 6656;
    int num_heads = 32;
    int num_kv_heads = 8;
    int head_dim = 128;
    int inter_size = 19968;
    int block_size = 16;
    int window_size = 2048;
    int kv_cap = 2048;
    int group_size = 16;
    int sel_rank = 256;
    int32_t mask_id = 201818;
    float rope_theta = 500000.0f;
    float rms_norm_eps = 1e-5f;
    int vocab_size = 202048;
    int draft_vocab_size = 65536;
    bool loaded = false;

    std::vector<int> target_layer_ids = {1, 13, 25, 37, 49};

    MuseGlimmerDf2Nvfp4 df2_fc;
    __nv_bfloat16* df2_hidden_norm = nullptr;
    __nv_bfloat16* df2_final_norm = nullptr;
    __nv_bfloat16* df2_sel_hproj = nullptr;
    __nv_bfloat16* df2_sel_pred_cb = nullptr;
    __nv_bfloat16* df2_sel_succ_cb = nullptr;
    std::vector<MuseGlimmerDf2Layer> layers;

    int32_t* d_draft_to_target = nullptr;
    MuseGlimmerDf2Nvfp4 pruned_lm_head;

    int max_slots = 4;
    std::vector<__nv_bfloat16*> k_cache;
    std::vector<__nv_bfloat16*> v_cache;

    __nv_bfloat16* d_ctx_cat = nullptr;
    __nv_bfloat16* d_ctx_fc = nullptr;
    __nv_bfloat16* d_ctx_norm = nullptr;
    __nv_bfloat16* d_ctx_k = nullptr;
    __nv_bfloat16* d_ctx_v = nullptr;
    __nv_bfloat16* d_dequant_scratch = nullptr;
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
    __nv_bfloat16* d_mlp_act = nullptr;
    __nv_bfloat16* d_h_sel = nullptr;
    float* d_logits_f32 = nullptr;
    float* d_top_v = nullptr;
    int32_t* d_top_i = nullptr;
    int32_t* d_anchor_tok = nullptr;
    int32_t* d_anchor_pos = nullptr;
    int32_t* d_draft_tok = nullptr;
    DFlash2SelectParams* d_sel_params = nullptr;
    DraftTokenDist* d_q_out = nullptr;

    bool use_cuda_graph = true;
    std::vector<std::array<cudaGraphExec_t, 17>> draft_graphs;
    std::vector<void*> allocs;

    ~MuseGlimmerDFlash2();

    void load(const std::string& df2_dir,
              const uint8_t* embed_fp4,
              const uint8_t* embed_sc,
              float embed_gscale,
              const uint8_t* lm_head_fp4,
              const uint8_t* lm_head_sc,
              float lm_head_gscale,
              int target_vocab_size,
              float output_mult,
              float logit_softcap,
              float target_eps,
              cublasHandle_t shared_cublas,
              cudaStream_t shared_stream,
              int max_ctx_chunk,
              int n_slots,
              const std::string& tokenizer_json_path);

    void reset_slot(int slot_id);
    void store_context_kv(const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    int draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                     const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);

private:
    void* gpu_alloc(size_t bytes);
    __nv_bfloat16* load_bf16(const std::string& name);
    MuseGlimmerDf2Nvfp4 load_nvfp4(const std::string& prefix, int N, int K);
    void nvfp4_linear(const __nv_bfloat16* X, const MuseGlimmerDf2Nvfp4& W, __nv_bfloat16* Y, int M);
    void bf16_linear(const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N, int K);
};

}
