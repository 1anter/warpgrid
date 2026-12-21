#pragma once
#include "dflash2/config.hpp"
#include "dflash2/cuda/kernels.cuh"
#include "safetensors.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ink {

struct DFlash2CudaLayerWeights {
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

struct DFlash2CudaTargetHooks {
    std::function<void(SafetensorsFile&, const DFlash2Config&)> load_weights;
    std::function<void(int32_t, int, cudaStream_t)> prepare_anchor;
    std::function<void(const int32_t*, int32_t, __nv_bfloat16*, int, int, cudaStream_t)> embed_block;
    std::function<void(const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t)> fc_proj;
    std::function<void(int, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t)> attn_conv_proj;
    std::function<void(int, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t)> mlp_conv_proj;
    std::function<void(int, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t)> qkv_proj;
    std::function<void(int, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t)> kv_proj;
    std::function<void(int, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t)> o_proj;
    std::function<void(int, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t)> mlp_forward;
    std::function<void(int, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
                       const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*,
                       const int32_t*, int, int, int, cudaStream_t)> block_attn;
    std::function<void(const __nv_bfloat16*, int, float*, int32_t*, cudaStream_t)> lm_head_and_topk;
    std::function<void(const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t)> sel_hproj;
    std::function<void(const int32_t*, const float*, const int32_t*, const __nv_bfloat16*,
                       const __nv_bfloat16*, const __nv_bfloat16*, int32_t*,
                       const DFlash2SelectParams*, DraftTokenDist*, int, int, int, cudaStream_t)> select_path;
    std::function<DFlash2SelectParams(const DFlash2SelectParams*)> resolve_select_params;
    std::function<void(__nv_bfloat16*, size_t, cudaStream_t)> allreduce_bf16;
};

struct DFlash2CudaLoadOptions {
    std::string df2_dir;
    DFlash2Config defaults = DFlash2Config::nemochonk_defaults();
    int expected_hidden_size = 0;
    int target_vocab_size = 262144;
    int max_seq_len = 32768;
    int override_kv_cap = 0;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    int max_ctx_chunk = 256;
    int ctx_cap_limit = 256;
    int n_slots = 1;
    bool use_bf16_default_weights = true;
    bool allocate_default_mlp_scratch = true;
    bool allocate_batch_ctx_buffers = false;
    bool use_tensor_op_cublas = false;
    int max_graph_block = 16;
    const __nv_bfloat16* target_embed_bf16 = nullptr;
    const __nv_bfloat16* target_lm_bf16 = nullptr;
    int default_hot_vocab = 65536;
    int tp_size = 1;
    int tp_rank = 0;
};

class DFlash2CudaEngine {
public:
    SafetensorsFile st;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    DFlash2Config cfg;
    DFlash2TpPlan tp_plan;
    DFlash2CudaTargetHooks hooks;

    const __nv_bfloat16* default_embed_bf16 = nullptr;
    const __nv_bfloat16* default_lm_bf16 = nullptr;
    int target_vocab_size = 0;
    int default_hot_vocab = 0;
    int swa_window = 0;
    int max_kv_cap = 0;
    int max_slots = 1;
    int max_ctx_cap = 0;
    int max_graph_block = 16;
    bool use_tensor_op_cublas = false;
    bool use_cuda_graph = true;
    bool loaded = false;

    __nv_bfloat16* df2_fc = nullptr;
    __nv_bfloat16* df2_hidden_norm = nullptr;
    __nv_bfloat16* df2_final_norm = nullptr;
    __nv_bfloat16* df2_sel_hproj = nullptr;
    __nv_bfloat16* df2_sel_pred_cb = nullptr;
    __nv_bfloat16* df2_sel_succ_cb = nullptr;
    std::vector<DFlash2CudaLayerWeights> layers;

    std::vector<int> layer_kv_cap;
    std::vector<__nv_bfloat16*> k_cache;
    std::vector<__nv_bfloat16*> v_cache;

    __nv_bfloat16* d_ctx_cat = nullptr;
    __nv_bfloat16* d_ctx_fc = nullptr;
    __nv_bfloat16* d_ctx_norm = nullptr;
    __nv_bfloat16* d_ctx_k = nullptr;
    __nv_bfloat16* d_ctx_v = nullptr;
    int32_t* d_ctx_aux_idx = nullptr;
    int32_t* d_ctx_pos = nullptr;
    int32_t* d_ctx_slot = nullptr;
    std::vector<int32_t> h_ctx_aux_idx;
    std::vector<int32_t> h_ctx_pos;
    std::vector<int32_t> h_ctx_slot;

    int32_t* d_df2_tokens = nullptr;
    __nv_bfloat16* d_res = nullptr;
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_xc = nullptr;
    __nv_bfloat16* d_dyn = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    float* d_attn_part_o = nullptr;
    float* d_attn_part_ml = nullptr;
    __nv_bfloat16* d_proj_out = nullptr;
    __nv_bfloat16* d_mlp_g = nullptr;
    __nv_bfloat16* d_mlp_u = nullptr;
    __nv_bfloat16* d_h_sel = nullptr;
    float* d_default_logits_f32 = nullptr;
    float* d_top_v = nullptr;
    int32_t* d_top_i = nullptr;
    int32_t* d_anchor_tok = nullptr;
    int32_t* d_anchor_pos = nullptr;
    int32_t* d_draft_tok = nullptr;
    DFlash2SelectParams* d_sel_params = nullptr;
    DraftTokenDist* d_q_out = nullptr;
    DFlash2TreeResult* d_tree_out = nullptr;

    std::vector<std::array<cudaGraphExec_t, 17>> draft_graphs;
    std::vector<std::array<cudaGraphExec_t, 256>> draft_tree_graphs;
    std::vector<void*> allocs;

    ~DFlash2CudaEngine();

    void* gpu_alloc(size_t bytes);
    __nv_bfloat16* load_bf16(const std::string& name);
    __nv_bfloat16* load_bf16_rows(const std::string& name, int row_start, int row_count, int cols);
    __nv_bfloat16* load_bf16_cols(const std::string& name, int rows, int full_cols, int col_start, int col_count);
    void bf16_linear(const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N, int K);

    void load(const DFlash2CudaLoadOptions& opts, DFlash2CudaTargetHooks target_hooks);
    void reset_slot(int slot_id);
    void store_context_kv(const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    void store_context_kv_batch(const __nv_bfloat16* aux_taps, int aux_stride,
                                const int32_t* counts, const int32_t* start_pos,
                                const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B);
    int draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                     const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B_seq, int num_draft, int32_t* h_out_drafts_flat,
                            const DFlash2SelectParams* h_sel_params = nullptr, DraftTokenDist* h_out_q_flat = nullptr);
    int draft_tree(int32_t anchor_tok, int anchor_pos, int num_draft, int tree_size,
                   DFlash2TreeResult* h_out_tree, int slot_id = 0,
                   const DFlash2SelectParams* sel_params = nullptr);

private:
    void run_draft_backbone(int B, int nd, int slot_id, const int32_t* d_at, const int32_t* d_ap);
};

}
