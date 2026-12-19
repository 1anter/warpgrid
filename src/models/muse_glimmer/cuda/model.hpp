#pragma once
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/cuda/kernels.cuh"
#include "models/qwen4/cuda/kernels.cuh"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ink {

struct MuseGlimmerNvfp4Weight {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
    int N = 0;
    int K = 0;
    float global_scale = 1.0f;
};

struct MuseGlimmerLayerWeightsCuda {
    bool is_sliding = true;
    float rope_theta = 500000.0f;
    int kv_cap = 2048;

    __nv_bfloat16* input_layernorm = nullptr;
    __nv_bfloat16* post_attention_layernorm = nullptr;
    __nv_bfloat16* pre_feedforward_layernorm = nullptr;
    __nv_bfloat16* post_feedforward_layernorm = nullptr;

    MuseGlimmerNvfp4Weight q_proj;
    MuseGlimmerNvfp4Weight k_proj;
    MuseGlimmerNvfp4Weight v_proj;
    MuseGlimmerNvfp4Weight gate_proj;
    MuseGlimmerNvfp4Weight o_proj;

    MuseGlimmerNvfp4Weight mlp_gate_proj;
    MuseGlimmerNvfp4Weight mlp_up_proj;
    MuseGlimmerNvfp4Weight mlp_down_proj;
};

struct MuseGlimmerSlotCacheCuda {
    std::vector<__nv_bfloat16*> k_caches;
    std::vector<__nv_bfloat16*> v_caches;
};

class MuseGlimmerModel {
public:
    MuseGlimmerConfig cfg;
    SafetensorsFile st;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    int max_seq_len = 32768;
    int max_batch_tokens = 512;
    int max_slots = 4;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    int tp_size = 1;
    int draft_k = 0;
    bool spec_ngram = false;
    std::string dflash2_dir;

    MuseGlimmerNvfp4Weight embed_tokens;
    MuseGlimmerNvfp4Weight lm_head;
    __nv_bfloat16* final_norm = nullptr;
    std::vector<MuseGlimmerLayerWeightsCuda> layers;
    std::vector<MuseGlimmerSlotCacheCuda> slots;

    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_out_ids = nullptr;
    __nv_bfloat16* d_hidden = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    __nv_bfloat16* d_gate = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_sub_out = nullptr;
    __nv_bfloat16* d_mlp_gate = nullptr;
    __nv_bfloat16* d_mlp_up = nullptr;
    __nv_bfloat16* d_mlp_act = nullptr;
    __nv_bfloat16* d_dequant_scratch = nullptr;
    float* d_logits_f32 = nullptr;

    int32_t* d_batch_positions = nullptr;
    __nv_bfloat16** d_batch_k_ptrs = nullptr;
    __nv_bfloat16** d_batch_v_ptrs = nullptr;
    std::vector<__nv_bfloat16*> h_batch_k_ptrs;
    std::vector<__nv_bfloat16*> h_batch_v_ptrs;

    bool use_cuda_graph = true;
    bool profile_stages = false;
    std::vector<cudaGraphExec_t> decode_graphs;

    std::string gpu_name_;
    double vram_total_mib_ = 0.0;
    double model_load_s_ = 0.0;
    float logit_softcap_ = 20.0f;
    size_t kv_bytes_total_ = 0;
    size_t weight_bytes_total_ = 0;
    bool unified_memory_ = false;
    std::vector<void*> owned_allocs;

    ~MuseGlimmerModel();

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 4);
    void reset_cache(int slot_id = 0);
    int prefill_mega_chunk_size() const { return max_batch_tokens; }
    size_t kv_bytes_allocated() const { return kv_bytes_total_; }
    void fill_runtime_profile(RuntimeProfile& p) const;

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens);
    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return false; }
    bool supports_ragged_prefill() const { return false; }
    int max_dspark_slots() const { return 0; }
    int dspark_swa_window() const { return 0; }
    int effective_batch_draft_k(int, int, bool = false) const { return 0; }
    void set_slot_block_table(int, const int32_t*, int) {}
    void set_common_prefix_pages(int) {}
    void save_boundary_snapshot(int, int) {}
    void restore_boundary_snapshot(int, int) {}
    bool export_prefix_to_ssd(int, const std::vector<int64_t>&, int, const std::vector<int32_t>&, int) { return false; }
    bool import_prefix_from_ssd(const std::vector<int64_t>&, RadixPrefixCache&, PrefixMatch&) { return false; }
    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    template <typename... Args> void commit_dspark_context(Args&&...) {}
    template <typename... Args> void commit_dspark_context_batch(Args&&...) {}
    template <typename... Args> void draft_tokens(Args&&...) {}
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    template <typename... Args> void forward_verify_greedy(Args&&...) {}
    template <typename... Args> void forward_batch_verify_greedy(Args&&...) {}
    template <typename... Args> SpecVerifyResult forward_verify_sampled(Args&&...) { return {}; }
    template <typename... Args> void forward_batch_verify_sampled(Args&&...) {}
    template <typename... Args> void rollback_conv_states(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    void reset_profile() {}
    void print_profile() {}
    void print_loop_stats() const {}
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}

private:
    void* gpu_alloc(size_t bytes);
    __nv_bfloat16* load_bf16_tensor(const std::string& name);
    MuseGlimmerNvfp4Weight load_nvfp4_tensor(const std::string& prefix, int N, int K);
    void linear_proj(int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C);
    void forward_tokens_gpu(int T, int start_pos, int slot_id, bool graph_t1);
    void forward_batch_decode_gpu(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B);
    void destroy_graphs();
};

}
