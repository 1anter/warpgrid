#pragma once
#include "dflash2/config.hpp"
#include "dflash2/rocm/kernels.hpp"
#include "safetensors.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ink {

struct DFlash2RocmLayerWeights {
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

struct DFlash2RocmTargetHooks {
    std::function<void(SafetensorsFile&, const DFlash2Config&)> load_weights;
    std::function<void(const int32_t*, int32_t, __hip_bfloat16*, int, int, hipStream_t)> embed_block;
    std::function<void(const __hip_bfloat16*, __hip_bfloat16*, int, hipStream_t)> fc_proj;
    std::function<void(int, const __hip_bfloat16*, __hip_bfloat16*, int, hipStream_t)> attn_conv_proj;
    std::function<void(int, const __hip_bfloat16*, __hip_bfloat16*, int, hipStream_t)> mlp_conv_proj;
    std::function<void(int, const __hip_bfloat16*, __hip_bfloat16*, __hip_bfloat16*, __hip_bfloat16*, int, hipStream_t)> qkv_proj;
    std::function<void(int, const __hip_bfloat16*, __hip_bfloat16*, __hip_bfloat16*, int, hipStream_t)> kv_proj;
    std::function<void(int, const __hip_bfloat16*, __hip_bfloat16*, int, hipStream_t)> o_proj;
    std::function<void(int, const __hip_bfloat16*, __hip_bfloat16*, int, hipStream_t)> mlp_forward;
    std::function<void(int, const __hip_bfloat16*, const __hip_bfloat16*, const __hip_bfloat16*,
                       const __hip_bfloat16*, const __hip_bfloat16*, __hip_bfloat16*,
                       const int32_t*, int, int, int, hipStream_t)> block_attn;
    std::function<void(const __hip_bfloat16*, int, float*, int32_t*, hipStream_t)> lm_head_and_topk;
    std::function<void(const __hip_bfloat16*, __hip_bfloat16*, int, hipStream_t)> sel_hproj;
    std::function<void(const int32_t*, const float*, const int32_t*, const __hip_bfloat16*,
                       const __hip_bfloat16*, const __hip_bfloat16*, int32_t*,
                       const DFlash2SelectParams*, DraftTokenDist*, int, int, int, hipStream_t)> select_path;
    std::function<DFlash2SelectParams(const DFlash2SelectParams*)> resolve_select_params;
};

struct DFlash2RocmLoadOptions {
    std::string df2_dir;
    DFlash2Config defaults = DFlash2Config::nemochonk_defaults();
    int expected_hidden_size = 0;
    int target_vocab_size = 262144;
    int max_seq_len = 32768;
    int override_kv_cap = 0;
    hipblasHandle_t hipblas = nullptr;
    hipStream_t stream = nullptr;
    int max_ctx_chunk = 256;
    int ctx_cap_limit = 256;
    int n_slots = 1;
    bool use_bf16_default_weights = true;
    bool allocate_default_mlp_scratch = true;
    int max_graph_block = 16;
    const __hip_bfloat16* target_embed_bf16 = nullptr;
    const __hip_bfloat16* target_lm_bf16 = nullptr;
    int default_hot_vocab = 65536;
};

class DFlash2RocmEngine {
public:
    SafetensorsFile st;
    hipblasHandle_t hipblas = nullptr;
    hipStream_t stream = nullptr;
    DFlash2Config cfg;
    DFlash2RocmTargetHooks hooks;

    const __hip_bfloat16* default_embed_bf16 = nullptr;
    const __hip_bfloat16* default_lm_bf16 = nullptr;
    int target_vocab_size = 0;
    int default_hot_vocab = 0;
    int swa_window = 0;
    int max_kv_cap = 0;
    int max_slots = 1;
    int max_ctx_cap = 0;
    int max_graph_block = 16;
    bool use_hip_graph = true;
    bool loaded = false;

    __hip_bfloat16* df2_fc = nullptr;
    __hip_bfloat16* df2_hidden_norm = nullptr;
    __hip_bfloat16* df2_final_norm = nullptr;
    __hip_bfloat16* df2_sel_hproj = nullptr;
    __hip_bfloat16* df2_sel_pred_cb = nullptr;
    __hip_bfloat16* df2_sel_succ_cb = nullptr;
    std::vector<DFlash2RocmLayerWeights> layers;

    std::vector<int> layer_kv_cap;
    std::vector<__hip_bfloat16*> k_cache;
    std::vector<__hip_bfloat16*> v_cache;

    __hip_bfloat16* d_ctx_cat = nullptr;
    __hip_bfloat16* d_ctx_fc = nullptr;
    __hip_bfloat16* d_ctx_norm = nullptr;
    __hip_bfloat16* d_ctx_k = nullptr;
    __hip_bfloat16* d_ctx_v = nullptr;

    int32_t* d_df2_tokens = nullptr;
    __hip_bfloat16* d_res = nullptr;
    __hip_bfloat16* d_x = nullptr;
    __hip_bfloat16* d_xc = nullptr;
    __hip_bfloat16* d_dyn = nullptr;
    __hip_bfloat16* d_q = nullptr;
    __hip_bfloat16* d_k = nullptr;
    __hip_bfloat16* d_v = nullptr;
    __hip_bfloat16* d_attn_out = nullptr;
    float* d_attn_part_o = nullptr;
    float* d_attn_part_ml = nullptr;
    __hip_bfloat16* d_proj_out = nullptr;
    __hip_bfloat16* d_mlp_g = nullptr;
    __hip_bfloat16* d_mlp_u = nullptr;
    __hip_bfloat16* d_h_sel = nullptr;
    float* d_default_logits_f32 = nullptr;
    float* d_top_v = nullptr;
    int32_t* d_top_i = nullptr;
    int32_t* d_anchor_tok = nullptr;
    int32_t* d_anchor_pos = nullptr;
    int32_t* d_draft_tok = nullptr;
    DFlash2SelectParams* d_sel_params = nullptr;
    DraftTokenDist* d_q_out = nullptr;

    std::vector<std::array<hipGraphExec_t, 17>> draft_graphs;
    std::vector<void*> allocs;

    ~DFlash2RocmEngine();

    void* gpu_alloc(size_t bytes);
    __hip_bfloat16* load_bf16(const std::string& name);
    void bf16_linear(const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y, int M, int N, int K);

    void load(const DFlash2RocmLoadOptions& opts, DFlash2RocmTargetHooks target_hooks);
    void invalidate_draft_graphs();
    void reset_slot(int slot_id);
    void store_context_kv(const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    int draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                     const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
};

}
