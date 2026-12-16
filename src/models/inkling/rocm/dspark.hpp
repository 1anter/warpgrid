#pragma once
#include "models/inkling/config.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

struct DFlash2LayerWeightsRocm {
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

class DSparkDrafterRocm {
public:
    SafetensorsFile st;
    hipblasHandle_t hipblas = nullptr;
    hipblasLtHandle_t lt_handle = nullptr;
    void* d_lt_workspace = nullptr;
    static constexpr size_t kDf2LtWorkspaceBytes = 16 * 1024 * 1024;
    hipStream_t stream = nullptr;

    const __hip_bfloat16* target_embed_w = nullptr;
    const __hip_bfloat16* target_embed_norm_w = nullptr;
    const __hip_bfloat16* target_unembed_w = nullptr;
    int last_df2_q_stride = 0;

    int hidden_size = 2304;
    int vocab_size = 200058;
    int draft_vocab_size = 200058;
    float softcap = 30.0f;
    int max_dspark_slots = 4;

    bool loaded = false;
    bool df2_mode = false;

    int df2_num_layers = 5;
    int df2_heads = 32;
    int df2_kv_heads = 8;
    int df2_head_dim = 128;
    int df2_inter = 6912;
    int df2_block = 8;
    int df2_window = 2048;
    int df2_kv_cap = 0;
    int df2_group_size = 16;
    int df2_sel_rank = 256;
    int32_t df2_mask_id = 200056;
    float df2_rope_theta = 10000.0f;
    float df2_eps = 1e-6f;

    __hip_bfloat16* df2_fc = nullptr;
    __hip_bfloat16* df2_hidden_norm = nullptr;
    __hip_bfloat16* df2_final_norm = nullptr;
    __hip_bfloat16* df2_sel_hproj = nullptr;
    __hip_bfloat16* df2_sel_pred_cb = nullptr;
    __hip_bfloat16* df2_sel_succ_cb = nullptr;
    __hip_bfloat16* d_pruned_unembed = nullptr;
    int32_t* d_draft_to_target = nullptr;
    std::vector<DFlash2LayerWeightsRocm> df2_layers;

    __hip_bfloat16* df2_k_cache[5] = {};
    __hip_bfloat16* df2_v_cache[5] = {};
    __hip_bfloat16* df2_k_snap[5] = {};
    __hip_bfloat16* df2_v_snap[5] = {};
    int df2_num_snapshots = 0;
    bool df2_snaps_host_backed = false;
    bool df2_snaps_host_pinned = true;
    std::vector<void*> host_allocs;
    std::vector<void*> pageable_host_allocs;

    __hip_bfloat16* df2_ctx_cat = nullptr;
    __hip_bfloat16* df2_ctx_fc = nullptr;
    __hip_bfloat16* df2_ctx_norm = nullptr;
    __hip_bfloat16* df2_ctx_k = nullptr;
    __hip_bfloat16* df2_ctx_v = nullptr;

    __hip_bfloat16* df2_res = nullptr;
    __hip_bfloat16* df2_x = nullptr;
    __hip_bfloat16* df2_xc = nullptr;
    __hip_bfloat16* df2_dyn = nullptr;
    __hip_bfloat16* df2_q = nullptr;
    __hip_bfloat16* df2_k = nullptr;
    __hip_bfloat16* df2_v = nullptr;
    __hip_bfloat16* df2_attn_out = nullptr;
    __hip_bfloat16* df2_proj_out = nullptr;
    __hip_bfloat16* df2_mlp_g = nullptr;
    __hip_bfloat16* df2_mlp_u = nullptr;
    __hip_bfloat16* df2_h_sel = nullptr;
    float* df2_logits = nullptr;
    float* df2_top_v = nullptr;
    int32_t* df2_top_i = nullptr;
    int32_t* d_blk_toks = nullptr;
    int32_t* d_draft_tok = nullptr;
    int32_t* d_anchor_tok = nullptr;
    int32_t* d_anchor_pos = nullptr;
    int32_t* d_slot_ids = nullptr;
    DFlash2SelectParams* d_df2_sel_params = nullptr;
    DraftTokenDist* d_df2_q_out = nullptr;
    int32_t* d_ctx_aux_idx = nullptr;
    int32_t* d_ctx_slots = nullptr;
    int32_t* d_ctx_pos = nullptr;
    int df2_ctx_cap = 0;

    bool use_hip_graph = true;
    hipGraphExec_t draft_graphs[kMaxDFlash2Slots][8] = {};
    bool draft_warmed[kMaxDFlash2Slots][8] = {};
    hipGraphExec_t batch_draft_graphs[kMaxDFlash2Slots + 1][8] = {};
    bool batch_draft_warmed[kMaxDFlash2Slots + 1][8] = {};

    std::vector<void*> allocs;

    DSparkDrafterRocm() = default;
    ~DSparkDrafterRocm();

    void load_dflash2(
        const std::string& df2_dir,
        const __hip_bfloat16* embed_w,
        const __hip_bfloat16* embed_norm_w,
        const __hip_bfloat16* unembed_w,
        hipblasHandle_t shared_hipblas,
        hipStream_t shared_stream,
        int max_ctx_chunk,
        const std::string& draft_vocab_file = "",
        int n_dspark_slots = 4);

    void alloc_df2_snapshots(int num_snaps, bool host_backed = false);
    void save_df2_snapshot(int slot_id, int snap_id, hipStream_t s);
    void restore_df2_snapshot(int slot_id, int snap_id, hipStream_t s);

    void store_context_kv_batch(
        const __hip_bfloat16* aux_states, int aux_stride,
        const int32_t* counts, const int32_t* start_pos,
        const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B);

    void store_context_kv(
        const __hip_bfloat16* aux_states, int aux_stride,
        int T, int start_pos, int slot_id = 0);

    void draft_tokens(
        int32_t anchor_tok, int anchor_pos, int num_draft,
        int32_t* h_out_drafts, int slot_id = 0,
        const DFlash2SelectParams* sel_params = nullptr,
        DraftTokenDist* h_out_q = nullptr);

    void draft_tokens_batch(
        const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
        const int32_t* h_slot_ids, int B_seq, int num_draft,
        int32_t* h_out_drafts,
        const DFlash2SelectParams* h_sel_params = nullptr,
        DraftTokenDist* h_out_q = nullptr);

private:
    void* alloc_gpu(size_t bytes);
    void linear_bf16(const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y, int M, int N, int K);
    void linear_bf16_to_fp32(const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y, int M, int N, int K);
};

}
