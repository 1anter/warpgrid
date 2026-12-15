#pragma once
#include "models/inkling/cuda/dspark.hpp"
#include "models/inkling/cuda/kernels.cuh"
#include "models/qwen4/cuda/kernels.cuh"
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

struct Qwen4Df2Nvfp4 {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
};

struct Qwen4Df2Layer {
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
    Qwen4Df2Nvfp4 q_fp4, k_fp4, v_fp4, o_fp4, gate_fp4, up_fp4, down_fp4;
    Qwen4Df2Nvfp4 gate_up_fp4;
    Qwen4Df2Nvfp4 attn_conv_proj_fp4, mlp_conv_proj_fp4;
};

class Qwen4DFlash2 {
public:
    SafetensorsFile st;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    const __nv_bfloat16* target_embed_w = nullptr;
    const __nv_bfloat16* target_unembed_w = nullptr;
    std::function<void(int32_t, __nv_bfloat16*)> stream_embed_row_fn;
    const uint16_t* host_embed_w = nullptr;      // SPEC-17B: Host mmap BF16 embed_tokens (low-mem 6 GiB mode)
    __nv_bfloat16* d_anchor_embed = nullptr;     // [max_slots * hidden_size] per-slot 4 KiB
    __nv_bfloat16* d_mask_embed = nullptr;       // [hidden_size] 4 KiB
    uint16_t* h_anchor_embed_pin = nullptr;      // [max_slots * hidden_size] pinned per-slot 4 KiB
    float pruned_unembed_gscale = 1.0f;          // != 1.0f when gathered from prequant lm_head_fp4
    bool pruned_unembed_custom_gscale = false;   // true when pruned_unembed_fp4 came directly from lm_head_fp4_src

    int num_layers = 5;
    int hidden_size = 2048;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int inter_size = 6144;
    int block_size = 8;
    int window_size = 2048;
    int kv_cap = 2048;
    int group_size = 16;
    int sel_rank = 256;
    int32_t mask_id = 248077;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;
    int vocab_size = 248320;
    int draft_vocab_size = 65536;
    bool use_nvfp4 = false;
    bool loaded = false;

    std::vector<int> target_layer_ids = {19, 23, 27, 31, 35};

    __nv_bfloat16* df2_fc = nullptr;          // [2048, 10240]
    Qwen4Df2Nvfp4  df2_fc_fp4;
    __nv_bfloat16* df2_hidden_norm = nullptr; // [2048]
    __nv_bfloat16* df2_final_norm = nullptr;  // [2048]
    __nv_bfloat16* df2_sel_hproj = nullptr;   // [256, 2048]
    Qwen4Df2Nvfp4  df2_sel_hproj_fp4;
    __nv_bfloat16* df2_sel_pred_cb = nullptr; // [248320, 256]
    __nv_bfloat16* df2_sel_succ_cb = nullptr; // [248320, 256]
    std::vector<Qwen4Df2Layer> layers;

    // Hot-64K pruned LM head
    int32_t* d_draft_to_target = nullptr;
    __nv_bfloat16* d_pruned_unembed = nullptr;
    Qwen4Df2Nvfp4  pruned_unembed_fp4;

    // Per-slot KV caches [max_slots * kv_cap * kv_dim]
    int max_slots = 4;
    std::vector<__nv_bfloat16*> k_cache; // [5]
    std::vector<__nv_bfloat16*> v_cache; // [5]

    // Scratch buffers
    __nv_bfloat16* d_ctx_cat = nullptr;   // [max_ctx, 5 * 2048]
    __nv_bfloat16* d_ctx_fc = nullptr;    // [max_ctx, 2048]
    __nv_bfloat16* d_ctx_norm = nullptr;  // [max_ctx, 2048]
    __nv_bfloat16* d_ctx_k = nullptr;     // [max_ctx, 256]
    __nv_bfloat16* d_ctx_v = nullptr;     // [max_ctx, 256]
    int32_t*       d_ctx_aux_idx = nullptr; // [max_ctx]
    int32_t*       d_ctx_pos = nullptr;     // [max_ctx]
    int32_t*       d_ctx_slot = nullptr;    // [max_ctx]
    std::vector<int32_t> h_ctx_aux_idx;
    std::vector<int32_t> h_ctx_pos;
    std::vector<int32_t> h_ctx_slot;
    int            max_ctx_cap = 0;
    __nv_bfloat16* d_res = nullptr;       // [8, 2048]
    __nv_bfloat16* d_x = nullptr;         // [8, 2048]
    __nv_bfloat16* d_xc = nullptr;        // [8, 2048]
    __nv_bfloat16* d_dyn = nullptr;       // [8, 512]
    __nv_bfloat16* d_q = nullptr;         // [8, 2048]
    __nv_bfloat16* d_k = nullptr;         // [8, 256]
    __nv_bfloat16* d_v = nullptr;         // [8, 256]
    __nv_bfloat16* d_attn_out = nullptr;  // [8, 2048]
    __nv_bfloat16* d_proj_out = nullptr;  // [8, 2048]
    __nv_bfloat16* d_mlp_g = nullptr;     // [8, 6144]
    __nv_bfloat16* d_mlp_u = nullptr;     // [8, 6144]
    __nv_bfloat16* d_mlp_gu = nullptr;    // [8, 12288] (fused gate+up output)
    __nv_bfloat16* d_h_sel = nullptr;     // [7, 256]
    __nv_bfloat16* d_logits_bf16 = nullptr;// [7, draft_vocab_size]
    float*         d_top_v = nullptr;     // [7, 16]
    int32_t*       d_top_i = nullptr;     // [7, 16]
    int32_t*       d_anchor_tok = nullptr;    // [max_slots]
    int32_t*       d_anchor_pos = nullptr;    // [max_slots]
    int32_t*       d_draft_tok = nullptr;     // [max_slots * block_size]
    DFlash2SelectParams* d_sel_params = nullptr; // [max_slots]
    DraftTokenDist*      d_q_out = nullptr;      // [max_slots * block_size]

    bool use_cuda_graph = true;
    std::vector<std::array<cudaGraphExec_t, 9>> draft_graphs;

    std::vector<void*> allocs;

    ~Qwen4DFlash2();

    void load(const std::string& df2_dir,
              const __nv_bfloat16* embed_w,
              const __nv_bfloat16* unembed_w,
              int target_vocab_size,
              cublasHandle_t shared_cublas,
              cudaStream_t shared_stream,
              int max_ctx_chunk,
              int n_slots,
              const std::string& tokenizer_json_path,
              bool fast_nvfp4,
              const uint16_t* host_embed_bf16 = nullptr,
              const uint16_t* host_unembed_bf16 = nullptr,
              bool low_mem_diet = false,
              const uint8_t* lm_head_fp4_src = nullptr,
              const uint8_t* lm_head_sc_src = nullptr,
              float lm_head_gscale = 1.0f,
              std::function<void(int32_t, __nv_bfloat16*)> embed_row_fn = nullptr,
              bool free_bf16_after_nvfp4 = false);

    void store_context_kv(const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    void store_context_kv_batch(const __nv_bfloat16* aux_taps, int aux_stride,
                                const int32_t* counts, const int32_t* start_pos,
                                const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B);
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                      const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B_seq, int num_draft, int32_t* h_out_drafts_flat,
                            const DFlash2SelectParams* h_sel_params = nullptr, DraftTokenDist* h_out_q_flat = nullptr);

private:
    void* gpu_alloc(size_t bytes);
    Qwen4Df2Nvfp4 quant_nvfp4(const __nv_bfloat16* w, int N, int K);
    void linear_proj(const __nv_bfloat16* X, const __nv_bfloat16* W_bf16, const Qwen4Df2Nvfp4& W_fp4,
                     __nv_bfloat16* Y, int M, int N, int K);
};

} // namespace ink
