#pragma once
#include "elastic_decode.hpp"
#include "models/ergo/config.hpp"
#include "models/ergo/hicache.hpp"
#include "models/ergo/hot_experts.hpp"
#include "models/ergo/cuda/kernels.cuh"
#include "models/ergo/cuda/tier_pool.hpp"
#include "models/ergo/cuda/cpu_expert.hpp"
#include "models/ergo/cuda/dspark.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "runtime_profile.hpp"
#include "tp_comm.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ink {

struct ColdMoeMetrics;

struct ErgoLinearWeight {
    __nv_bfloat16* bf16 = nullptr;
    uint8_t* fp8 = nullptr;
    float* scale = nullptr;
    uint8_t* exl3_trellis = nullptr;
    uint16_t* exl3_suh = nullptr;
    uint16_t* exl3_svh = nullptr;
    uint16_t exl3_bpb = 0;
    int rows = 0;
    int cols = 0;
    bool is_fp8() const { return fp8 != nullptr && scale != nullptr; }
    bool is_exl3() const { return exl3_trellis != nullptr && exl3_suh != nullptr && exl3_svh != nullptr && exl3_bpb >= 16u; }
};

struct ErgoLayerWeights {
    bool is_dense = false;
    bool is_global_attn = false;
    int moe_layer_idx = -1;

    float* attn_norm = nullptr;
    float* post_attn_norm = nullptr;
    float* post_attn_res_scale = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffn_norm = nullptr;
    float* post_ffn_res_scale = nullptr;

    float* q_norm = nullptr;
    float* k_norm = nullptr;
    ErgoLinearWeight wqkv;
    ErgoLinearWeight wq;
    ErgoLinearWeight wk;
    ErgoLinearWeight wv;
    ErgoLinearWeight wo;

    ErgoLinearWeight dense_up;
    ErgoLinearWeight dense_down;

    __nv_bfloat16* gate_kernel = nullptr;
    float* router_bias = nullptr;
    ErgoLinearWeight shared_up;
    ErgoLinearWeight shared_down;
    float* shared_out_norm = nullptr;
    float* expert_out_norm = nullptr;
};

struct ErgoSlotState {
    std::vector<__nv_bfloat16*> k_cache;
    std::vector<__nv_bfloat16*> v_cache;
    std::vector<uint8_t*> k_cache_fp8;
    std::vector<uint8_t*> v_cache_fp8;
    std::vector<int> kv_capacity;
};

class ErgoModel {
public:
    ErgoConfig cfg;
    int max_seq_len = 32768;
    int max_chunk = 512;
    int max_batch_tokens = 512;
    int max_slots = 1;
    int num_snapshots = 0;
    int num_kv_blocks = 0;
    int draft_k = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    TpNcclComm tp_comm;
    ErgoTpPlan tp_plan;
    std::string dflash2_dir;
    float router_top_p = 1.0f;
    int router_min_k = 0;
    float router_cold_top_p = 1.0f;
    float router_cold_drop_wt = 0.0f;
    double hicache_ram_gb = -1.0;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    size_t vram_expert_budget_bytes = 0;
    bool use_uva_zerocopy = false;
    bool kv_fp8_global = true;
    bool has_hadamard_experts = false;
    bool tp_any_nvme = false;
    bool tp_decode_layer_sync = true;
    bool has_exl3_weights = false;
    bool has_exl3_dense = false;
    bool has_exl3_experts = false;
    double model_load_s = 0.0;

    static constexpr int kMaxPeerGpus = ErgoTierPool::kMaxPeerGpus;
    struct ErgoPeerGpu {
        int dev = 0;
        bool active = false;
        cublasHandle_t cublas = nullptr;
        cudaStream_t stream = nullptr;
        cudaStream_t dma_stream = nullptr;
        cudaEvent_t ev_done = nullptr;
        cudaEvent_t ev_dma[2] = {nullptr, nullptr};
        cudaEvent_t ev_comp[2] = {nullptr, nullptr};
        __nv_bfloat16* d_norm = nullptr;
        __nv_bfloat16* d_norm_h64 = nullptr;
        float* d_inter = nullptr;
        float* d_out = nullptr;
        float* d_exl3_xh = nullptr;
        __nv_bfloat16* d_expert_w_bf16 = nullptr;
        __nv_bfloat16* d_prefill_exp_x = nullptr;
        __nv_bfloat16* d_prefill_exp_inter = nullptr;
        float* d_prefill_exp_out = nullptr;
        float* d_moe_accum = nullptr;
        float* d_expert_norm = nullptr;
        std::vector<float*> d_layer_expert_norm;
        int32_t* d_prefill_row_ids = nullptr;
        float* d_prefill_row_wts = nullptr;
        uint8_t* d_stage[2] = {nullptr, nullptr};
        float* h_out_pinned = nullptr;
        float* d_out_on_0 = nullptr;
        float* d_prefill_accum_on_0 = nullptr;
    };

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    int num_peer_gpus = 0;
    ErgoPeerGpu peer_gpus[kMaxPeerGpus]{};
    cudaEvent_t ev_norm_ready_g0 = nullptr;

    __nv_bfloat16* d_tok_embeddings = nullptr;
    float* d_final_norm = nullptr;
    ErgoLinearWeight lm_head;

    std::vector<ErgoLayerWeights> layers;
    std::vector<ErgoSlotState> slots;
    ErgoTierPool tier_pool;
    ErgoCpuExpertPool cpu_pool;
    ErgoDSpark dspark;
    SafetensorsFile st_backing;
    int cpu_drain_max_experts = 0;
    ErgoHotExpertProfile hot_profile;
    std::string hot_log_path;
    uint64_t hot_log_tokens = 0;

    __nv_bfloat16* d_aux_taps = nullptr;
    int aux_tap_stride = 0;
    int aux_tap_count = 0;
    __nv_bfloat16* d_verify_logits = nullptr;
    int32_t* d_verify_argmax = nullptr;
    int max_verify_t = 8;
    int max_batch_g1_out = 64;
    int max_batch_cpu_out = 64;

    std::vector<void*> owned_allocs;
    SsdPrefixCacheStore ssd_cache;
    ErgoHiCachePlan hicache_plan{};
    bool hicache_host_backed = false;
    bool hicache_host_pinned = false;
    bool hicache_unified_mem = false;
    cudaEvent_t hicache_io_ev = nullptr;
    std::vector<void*> hicache_host_allocs;
    std::vector<bool> hicache_host_is_pinned;
    std::vector<uint8_t*> kv_pool_k;
    std::vector<uint8_t*> kv_pool_v;
    std::vector<uint8_t*> local_snap_k;
    std::vector<uint8_t*> local_snap_v;
    std::vector<int32_t> snap_pos;
    std::vector<std::vector<int64_t>> snap_ssd_tokens;
    std::vector<int> snap_ssd_blocks;
    std::vector<SsdKvPayload> snap_staged_payload;
    std::vector<std::vector<int32_t>> slot_block_tables;
    std::vector<int> slot_pos;
    std::vector<int> slot_synced_blocks;
    std::vector<int> global_layer_ids;
    std::vector<int> local_layer_ids;
    uint64_t hicache_saves = 0;
    uint64_t hicache_restores = 0;
    uint64_t hicache_bytes_saved = 0;
    uint64_t hicache_bytes_restored = 0;

    int32_t* d_tok_ids = nullptr;
    __nv_bfloat16* d_hidden = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_norm_h64 = nullptr;
    __nv_bfloat16* d_qkv = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    float* d_attn_split = nullptr;
    __nv_bfloat16* d_proj_out = nullptr;
    __nv_bfloat16* d_ffn_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    __nv_bfloat16* d_fp8_dequant_scratch = nullptr;
    size_t fp8_scratch_elems = 0;
    float* d_exl3_xh = nullptr;
    float* d_exl3_x_f32 = nullptr;
    float* d_exl3_y_f32 = nullptr;

    float* d_router_logits = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_wts = nullptr;
    std::vector<int32_t> h_topk_ids;
    std::vector<float> h_topk_wts;

    float* d_expert_inter = nullptr;
    float* d_expert_out = nullptr;
    float* d_cpu_out = nullptr;
    float* d_moe_accum = nullptr;
    __nv_bfloat16* d_prefill_exp_x = nullptr;
    __nv_bfloat16* d_prefill_exp_inter = nullptr;
    float* d_prefill_exp_out = nullptr;
    int32_t* d_prefill_row_ids = nullptr;
    float* d_prefill_row_wts = nullptr;
    int32_t* h_prefill_row_ids_pinned = nullptr;
    float* h_prefill_row_wts_pinned = nullptr;
    __nv_bfloat16* d_logits = nullptr;
    __nv_bfloat16* d_logits_local = nullptr;
    int32_t* d_argmax_out = nullptr;
    __nv_bfloat16* d_verify_logits_local = nullptr;

    __nv_bfloat16* h_norm_bf16_pinned = nullptr;
    std::vector<float> h_norm_f32;
    std::vector<float> h_cpu_inter;
    float* h_cpu_out_pinned = nullptr;

    ~ErgoModel();

    void load(const std::string& model_dir, int max_seq = 32768, int chunk = 512, int n_slots = 1);
    void run_tp_worker_loop();
    void abort_tp() { if (tp_size > 1) tp_comm.abort(); }
    void reset_cache(int slot_id = 0);

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

    void forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int32_t* h_out_tokens);
    void forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return ssd_cache.enabled() && hicache_plan.ssd_enabled; }
    bool ssd_only_snapshots() const { return hicache_plan.mode == ErgoHiCacheMode::Tier3SsdOnly; }
    bool snapshots_include_dspark() const { return false; }
    bool supports_ragged_prefill() const { return false; }
    int inplace_prefix_max_truncate() const { return max_chunk; }
    int max_dspark_slots() const { return dspark.loaded ? 1 : 0; }
    int dspark_swa_window() const { return dspark.loaded ? dspark.window_size : 0; }
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::Ergo, false);
    }
    int effective_batch_draft_k(int, int, bool = false) const {
        return 0;
    }
    void fill_cold_moe_metrics(ColdMoeMetrics& cm) const;
    void fill_runtime_profile(RuntimeProfile& p) const;

    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks);
    void set_common_prefix_pages(int) {}
    void save_boundary_snapshot(int slot_id, int snap_id);
    bool restore_boundary_snapshot(int slot_id, int snap_id);
    bool export_prefix_to_ssd(int slot_id, const std::vector<int64_t>& tokens,
                              int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id);
    bool import_prefix_from_ssd(const std::vector<int64_t>& prompt_tokens,
                                RadixPrefixCache& pcache, PrefixMatch& out_match);
    void commit_dspark_context(int T, int start_pos, int slot_id = 0, int aux_offset = 0);
    template <typename... Args> void commit_dspark_context_batch(Args&&...) {}
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts,
                      int slot_id = 0, const DFlash2SelectParams* sel_params = nullptr,
                      DraftTokenDist* h_out_q = nullptr);
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id = 0);
    template <typename... Args> void forward_batch_verify_greedy(Args&&...) {}
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos, float temp, float top_p,
        std::mt19937& rng, const ThinkingBudgetTracker* think_tracker, int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f, const DryRepetitionTracker* dry_tracker = nullptr, int slot_id = 0);
    template <typename... Args> void forward_batch_verify_sampled(Args&&...) {}
    template <typename... Args> void rollback_conv_states(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}

private:
    void* gpu_alloc(size_t bytes);
    void* hicache_host_alloc(size_t bytes);
    void init_hicache_and_ssd(const std::string& model_dir, bool is_unified_mem);
    uint64_t compute_ssd_fingerprint(const std::string& model_dir) const;
    bool validate_ssd_payload(const SsdKvPayload& payload, int& out_num_blocks, int32_t& out_pos) const;
    bool export_prefix_to_ssd_local(int slot_id, const std::vector<int64_t>& tokens,
                                    int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id);
    bool import_ssd_payload_local(const SsdKvPayload& payload, const std::vector<int32_t>& blocks, int snap_id);
    bool restore_ssd_payload_to_slot(int slot_id, const SsdKvPayload& payload);
    float* upload_f32(const SafetensorsFile& st, const std::string& name);
    float* upload_f32_rows(const SafetensorsFile& st, const std::string& name, int row_start, int local_rows, int row_elems);
    __nv_bfloat16* upload_bf16(const SafetensorsFile& st, const std::string& name);
    ErgoLinearWeight upload_linear(const SafetensorsFile& st, const std::string& name, int rows, int cols, bool need_gemm_scratch = true);
    ErgoLinearWeight upload_linear_rows(const SafetensorsFile& st, const std::string& name, int row_start, int local_rows, int cols, bool need_gemm_scratch = true, int total_rows = 0);
    ErgoLinearWeight upload_linear_cols(const SafetensorsFile& st, const std::string& name, int rows, int total_cols, int col_start, int local_cols, bool need_gemm_scratch = true);
    ErgoLinearWeight upload_linear_qkv(const SafetensorsFile& st, const std::string& name,
                                       int q_start_row, int q_local_rows, int q_total_rows,
                                       int kv_start_row, int kv_local_rows, int kv_total_rows,
                                       int cols, bool need_gemm_scratch = true);
    void bcast_tp_cmd(const TpStepCmd& cmd,
                      const std::vector<int32_t>& toks = {},
                      const std::vector<int32_t>& slot_ids = {},
                      const std::vector<int32_t>& pos = {});
    static std::string resolve_exl3_prefix(const SafetensorsFile& st, const std::string& name);
    static std::string resolve_exl3_expert_prefix(const SafetensorsFile& st, int layer_idx, int expert_idx);
    void run_exl3_expert_single(const __nv_bfloat16* x_bf16, const uint8_t* blob, const ErgoExpertLayout& layout,
                                float* xh_buf, float* inter_out, float* out_f32, cudaStream_t st_exec);
    void run_exl3_expert_batch_small(const __nv_bfloat16* x_table, ErgoBatchRows rows, int x_stride,
                                     const uint8_t* blob, const ErgoExpertLayout& layout,
                                     float* xh_buf, float* inter_out, float* out_f32, cudaStream_t st_exec);
    void gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C);
    void gemm_bf16_to_f32_nt(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, float* C);
    void linear_proj(int M, const __nv_bfloat16* A, const ErgoLinearWeight& W, __nv_bfloat16* C);
    void forward_hidden(const int32_t* h_tokens, int T, int start_pos, int slot_id, bool all_logits = false,
                        const int32_t* batch_slots = nullptr, const int32_t* batch_positions = nullptr,
                        int aux_write_offset = 0);
};

}
