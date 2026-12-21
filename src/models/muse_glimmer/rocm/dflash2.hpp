#pragma once
#include "dflash2/rocm/engine.hpp"
#include "models/inkling/rocm/kernels.hpp"
#include "models/muse_glimmer/rocm/kernels.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdint>
#include <string>
#include <vector>

namespace ink {

struct MuseGlimmerDf2Nvfp4Rocm {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
    int N = 0;
    int K = 0;
    float global_scale = 1.0f;
};

struct MuseGlimmerDf2LayerRocm {
    __hip_bfloat16* attn_conv_proj = nullptr;
    __hip_bfloat16* mlp_conv_proj = nullptr;
    MuseGlimmerDf2Nvfp4Rocm q_proj;
    MuseGlimmerDf2Nvfp4Rocm k_proj;
    MuseGlimmerDf2Nvfp4Rocm v_proj;
    MuseGlimmerDf2Nvfp4Rocm o_proj;
    MuseGlimmerDf2Nvfp4Rocm gate_proj;
    MuseGlimmerDf2Nvfp4Rocm up_proj;
    MuseGlimmerDf2Nvfp4Rocm down_proj;
};

class MuseGlimmerDFlash2Rocm {
public:
    DFlash2RocmEngine engine;
    hipblasHandle_t hipblas = nullptr;
    hipStream_t stream = nullptr;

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
    int max_slots = 4;
    bool loaded = false;
    bool use_hip_graph = true;

    std::vector<int> target_layer_ids = {1, 13, 25, 37, 49};

    MuseGlimmerDf2Nvfp4Rocm df2_fc;
    __hip_bfloat16* df2_sel_hproj = nullptr;
    std::vector<MuseGlimmerDf2LayerRocm> layers;

    int32_t* d_draft_to_target = nullptr;
    MuseGlimmerDf2Nvfp4Rocm pruned_lm_head;
    __hip_bfloat16* d_dequant_scratch = nullptr;
    __hip_bfloat16* d_mlp_act = nullptr;
    __hip_bfloat16* d_mlp_up = nullptr;
    float* d_splitk_scratch = nullptr;
    size_t splitk_scratch_floats = 0;
    float* d_logits_f32 = nullptr;

    ~MuseGlimmerDFlash2Rocm() = default;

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
              hipblasHandle_t shared_hipblas,
              hipStream_t shared_stream,
              int max_ctx_chunk,
              int n_slots);

    void reset_slot(int slot_id);
    void store_context_kv(const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    int draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                     const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);

private:
    MuseGlimmerDf2Nvfp4Rocm load_nvfp4(SafetensorsFile& st, const std::string& prefix, int N, int K);
    void nvfp4_linear(const __hip_bfloat16* X, const MuseGlimmerDf2Nvfp4Rocm& W, __hip_bfloat16* Y, int M, hipStream_t st);
};

}
