#pragma once
#include "models/nemochonk/config.hpp"
#include "models/nemochonk/rocm/kernels.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ink {

struct NemoChonkDf2LayerRocm {
    __hip_bfloat16* input_ln = nullptr;
    __hip_bfloat16* post_ln = nullptr;
    __hip_bfloat16* q_norm = nullptr;
    __hip_bfloat16* k_norm = nullptr;
    __hip_bfloat16* attn_conv_base = nullptr;
    __hip_bfloat16* attn_conv_proj = nullptr;
    __hip_bfloat16* mlp_conv_base = nullptr;
    __hip_bfloat16* mlp_conv_proj = nullptr;
    __hip_bfloat16* q_proj = nullptr;
    __hip_bfloat16* k_proj = nullptr;
    __hip_bfloat16* v_proj = nullptr;
    __hip_bfloat16* o_proj = nullptr;
    __hip_bfloat16* gate_proj = nullptr;
    __hip_bfloat16* up_proj = nullptr;
    __hip_bfloat16* down_proj = nullptr;
};

class NemoChonkDFlash2Rocm {
public:
    SafetensorsFile st;
    hipblasHandle_t hipblas = nullptr;
    hipStream_t stream = nullptr;

    const __hip_bfloat16* target_embed = nullptr;
    const __hip_bfloat16* target_lm_bf16 = nullptr;
    const uint8_t* target_lm_fp8 = nullptr;
    const float* target_lm_scale_f32 = nullptr;
    const uint8_t* target_lm_scale_u8 = nullptr;
    const uint8_t* target_lm_exl3_trellis = nullptr;
    const uint16_t* target_lm_exl3_suh = nullptr;
    const uint16_t* target_lm_exl3_svh = nullptr;
    uint32_t target_lm_exl3_bits_x2 = 0;
    uint16_t* d_lm_exl3_xh = nullptr;
    int target_vocab_size = 262144;

    NemoChonkDFlash2Config cfg;
    int hot_vocab = 65536;
    int swa_window = 0;
    int max_kv_cap = 0;
    int max_slots = 1;
    bool loaded = false;

    __hip_bfloat16* df2_fc = nullptr;
    __hip_bfloat16* df2_hidden_norm = nullptr;
    __hip_bfloat16* df2_final_norm = nullptr;
    __hip_bfloat16* df2_sel_hproj = nullptr;
    __hip_bfloat16* df2_sel_pred_cb = nullptr;
    __hip_bfloat16* df2_sel_succ_cb = nullptr;
    std::vector<NemoChonkDf2LayerRocm> layers;

    std::vector<int> layer_kv_cap;
    std::vector<__hip_bfloat16*> k_cache;
    std::vector<__hip_bfloat16*> v_cache;

    __hip_bfloat16* d_ctx_cat = nullptr;
    __hip_bfloat16* d_ctx_fc = nullptr;
    __hip_bfloat16* d_ctx_norm = nullptr;
    __hip_bfloat16* d_ctx_k = nullptr;
    __hip_bfloat16* d_ctx_v = nullptr;
    int max_ctx_cap = 0;

    int32_t* d_df2_tokens = nullptr;
    __hip_bfloat16* d_res = nullptr;
    __hip_bfloat16* d_x = nullptr;
    __hip_bfloat16* d_xc = nullptr;
    __hip_bfloat16* d_dyn = nullptr;
    __hip_bfloat16* d_q = nullptr;
    __hip_bfloat16* d_k = nullptr;
    __hip_bfloat16* d_v = nullptr;
    __hip_bfloat16* d_attn_out = nullptr;
    __hip_bfloat16* d_proj_out = nullptr;
    __hip_bfloat16* d_mlp_g = nullptr;
    __hip_bfloat16* d_mlp_u = nullptr;
    __hip_bfloat16* d_h_sel = nullptr;
    float* d_logits_f32 = nullptr;
    float* d_top_v = nullptr;
    int32_t* d_top_i = nullptr;
    int32_t* d_anchor_tok = nullptr;
    int32_t* d_anchor_pos = nullptr;
    int32_t* d_draft_tok = nullptr;
    DraftTokenDist* d_q_out = nullptr;

    bool use_hip_graph = true;
    std::vector<std::array<hipGraphExec_t, 17>> draft_graphs;
    std::vector<void*> allocs;

    ~NemoChonkDFlash2Rocm();

    void load(const std::string& df2_dir,
              const __hip_bfloat16* embed_bf16,
              const __hip_bfloat16* lm_bf16,
              const uint8_t* lm_fp8,
              const float* lm_scale_f32,
              const uint8_t* lm_scale_u8,
              int vocab_size,
              int target_dim,
              int max_seq_len,
              hipblasHandle_t shared_hipblas,
              hipStream_t shared_stream,
              int max_ctx_chunk,
              int n_slots);

    void reset_slot(int slot_id);
    void store_context_kv(const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    int draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                     const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);

private:
    void* gpu_alloc(size_t bytes);
    __hip_bfloat16* load_bf16(const std::string& name);
    void bf16_linear(const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y, int M, int N, int K);
    void lm_head_f32(const __hip_bfloat16* X, float* Y, int M);
};

}
