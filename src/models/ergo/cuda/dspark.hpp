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

struct ErgoDsNvfp4 {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
};

struct ErgoDsLayer {
    __nv_bfloat16* input_ln = nullptr;
    __nv_bfloat16* post_ln = nullptr;
    __nv_bfloat16* q_norm = nullptr;
    __nv_bfloat16* k_norm = nullptr;
    __nv_bfloat16* q_proj = nullptr;
    __nv_bfloat16* k_proj = nullptr;
    __nv_bfloat16* v_proj = nullptr;
    __nv_bfloat16* o_proj = nullptr;
    __nv_bfloat16* gate_proj = nullptr;
    __nv_bfloat16* up_proj = nullptr;
    __nv_bfloat16* down_proj = nullptr;
    ErgoDsNvfp4 q_fp4, k_fp4, v_fp4, o_fp4, gate_fp4, up_fp4, down_fp4;
    ErgoDsNvfp4 gate_up_fp4;
};

class ErgoDSpark {
public:
    SafetensorsFile st;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    const __nv_bfloat16* target_embed_w = nullptr;

    int num_layers = 5;
    int hidden_size = 8192;
    int num_heads = 64;
    int num_kv_heads = 8;
    int head_dim = 128;
    int inter_size = 16384;
    int block_size = 8;
    int window_size = 32768;
    int kv_cap = 8192;
    int markov_rank = 256;
    int32_t mask_id = 4;
    float rope_theta = 1000000.0f;
    float rms_norm_eps = 1e-12f;
    int vocab_size = 262144;
    int draft_vocab_size = 65536;
    int max_slots = 1;
    bool loaded = false;
    bool use_nvfp4 = true;

    std::vector<int> target_layer_ids = {1, 16, 31, 46, 61};

    __nv_bfloat16* ds_fc = nullptr;
    ErgoDsNvfp4 ds_fc_fp4;
    __nv_bfloat16* ds_hidden_norm = nullptr;
    __nv_bfloat16* ds_final_norm = nullptr;
    __nv_bfloat16* ds_markov_w1 = nullptr;
    __nv_bfloat16* ds_markov_w2 = nullptr;
    __nv_bfloat16* d_markov_w2_pruned = nullptr;
    __nv_bfloat16* d_markov_bias = nullptr;
    __nv_bfloat16* d_markov_prev = nullptr;
    __nv_bfloat16* d_h_sel_ones = nullptr;
    bool markov_enabled = true;

    std::vector<ErgoDsLayer> layers;

    int32_t* d_draft_to_target = nullptr;
    __nv_bfloat16* d_pruned_unembed = nullptr;
    ErgoDsNvfp4 pruned_unembed_fp4;

    std::vector<__nv_bfloat16*> k_cache;
    std::vector<__nv_bfloat16*> v_cache;

    __nv_bfloat16* d_ctx_cat = nullptr;
    __nv_bfloat16* d_ctx_fc = nullptr;
    __nv_bfloat16* d_ctx_norm = nullptr;
    __nv_bfloat16* d_ctx_k = nullptr;
    __nv_bfloat16* d_ctx_v = nullptr;
    int max_ctx_cap = 0;

    __nv_bfloat16* d_res = nullptr;
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_proj_out = nullptr;
    __nv_bfloat16* d_mlp_g = nullptr;
    __nv_bfloat16* d_mlp_u = nullptr;
    __nv_bfloat16* d_mlp_gu = nullptr;
    __nv_bfloat16* d_logits_bf16 = nullptr;
    float* d_top_v = nullptr;
    int32_t* d_top_i = nullptr;
    int32_t* d_anchor_tok = nullptr;
    int32_t* d_anchor_pos = nullptr;
    int32_t* d_draft_tok = nullptr;
    DFlash2SelectParams* d_sel_params = nullptr;
    DraftTokenDist* d_q_out = nullptr;

    std::vector<void*> allocs;

    ~ErgoDSpark();

    void load(
        const std::string& dspark_dir,
        const __nv_bfloat16* embed_w,
        const uint8_t* lm_head_fp8,
        const float* lm_head_scale,
        const __nv_bfloat16* lm_head_bf16,
        int target_vocab_size,
        cublasHandle_t shared_cublas,
        cudaStream_t shared_stream,
        int max_seq_len,
        int max_ctx_chunk,
        int n_slots,
        const std::string& tokenizer_json_path = "",
        bool fast_nvfp4 = true,
        std::function<void(const std::vector<int32_t>&, const int32_t*, __nv_bfloat16*)> gather_unembed_fn = nullptr);

    void store_context_kv(const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);

    void draft_tokens(
        int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts,
        int slot_id = 0, const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);

private:
    void* gpu_alloc(size_t bytes);
    ErgoDsNvfp4 quant_nvfp4(const __nv_bfloat16* w, int N, int K);
    void linear_proj(const __nv_bfloat16* X, const __nv_bfloat16* W_bf16, const ErgoDsNvfp4& W_fp4,
                     __nv_bfloat16* Y, int M, int N, int K);
};

}
