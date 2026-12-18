#pragma once
#include "ds_tp_comm.hpp"
#include "model_backend.hpp"
#include "models/nemochonk/config.hpp"
#include "models/nemochonk/cuda/kernels.cuh"
#include "models/nemochonk/cuda/dsa_kernels.cuh"
#include "safetensors.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ink {

struct NemoChonkLinearWeight {
    __nv_bfloat16* bf16 = nullptr;
    uint8_t* fp8 = nullptr;
    float* scale_f32 = nullptr;
    uint8_t* scale_u8 = nullptr;
    int rows = 0;
    int cols = 0;
    bool is_mxfp8() const { return fp8 != nullptr && (scale_f32 != nullptr || scale_u8 != nullptr); }
};

struct NemoChonkColdLayerCache {
    std::vector<int32_t> slot_expert;
    std::vector<uint64_t> slot_stamp;
    uint64_t tick = 0;
};

struct NemoChonkBlockWeights {
    NemoChonkBlockSpec spec;

    float* attn_read_logit = nullptr;
    float* attn_write_logit = nullptr;
    float* attn_ret_logit = nullptr;
    __nv_bfloat16* attn_norm = nullptr;

    NemoChonkLinearWeight wq;
    NemoChonkLinearWeight wk;
    NemoChonkLinearWeight wv;
    NemoChonkLinearWeight wo;
    NemoChonkLinearWeight wo_gate;
    NemoChonkLinearWeight w_decay;
    NemoChonkLinearWeight w_beta;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float* A_log = nullptr;
    float* dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;

    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NemoChonkLinearWeight idx_wq_b;
    NemoChonkLinearWeight idx_wk;
    NemoChonkLinearWeight idx_weights_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;

    float* ffn_read_logit = nullptr;
    float* ffn_write_logit = nullptr;
    float* ffn_ret_logit = nullptr;
    __nv_bfloat16* ffn_norm = nullptr;

    NemoChonkLinearWeight dense_w1;
    NemoChonkLinearWeight dense_w2;

    float* sc_read_logit = nullptr;
    __nv_bfloat16* sc_norm = nullptr;
    __nv_bfloat16* gate_w = nullptr;
    float* router_biases = nullptr;
    NemoChonkLinearWeight down_proj;
    __nv_bfloat16* routed_norm = nullptr;
    NemoChonkLinearWeight up_proj;
    NemoChonkLinearWeight shared_w1;
    NemoChonkLinearWeight shared_w2;
    uint8_t* exp_w1 = nullptr;
    uint8_t* exp_w1_scale = nullptr;
    uint8_t* exp_w2 = nullptr;
    uint8_t* exp_w2_scale = nullptr;
    NemoChonkColdLayerCache cold_cache;
};

struct NemoChonkSlotState {
    std::vector<__nv_bfloat16*> gdp_q_conv;
    std::vector<__nv_bfloat16*> gdp_k_conv;
    std::vector<__nv_bfloat16*> gdp_v_conv;
    std::vector<float*> gdp_ssm;
    std::vector<uint8_t*> dsa_idx_k_cache;
    std::vector<uint8_t*> dsa_kv_cache;
    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    bool decode_graph_captured = false;
};

class NemoChonkModel : public ModelBackend {
public:
    NemoChonkConfig cfg;
    NemoChonkTpPlan tp_plan;
    NemoChonkColdMoePlan cold_plan;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    DsTpNcclComm tp_comm;
    int cold_moe_pct = 0;
    std::string moe_nvme_dir;
    bool spec_ngram = false;
    double model_load_s = 0.0;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    int cold_fd = -1;
    std::string cold_file_path;
    std::vector<uint8_t> cold_stage_buf;

    __nv_bfloat16* d_tok_embeddings = nullptr;
    float* d_final_read_logit = nullptr;
    __nv_bfloat16* d_final_norm = nullptr;
    __nv_bfloat16* d_lm_head = nullptr;

    std::vector<NemoChonkBlockWeights> blocks;
    std::vector<NemoChonkSlotState> slots;
    std::vector<void*> owned_allocs;

    int32_t* d_tok_ids = nullptr;
    int32_t* d_decode_pos = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_local_argmax_pair = nullptr;
    float* d_all_argmax_pairs = nullptr;
    __nv_bfloat16* d_streams = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_sc_norm = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;

    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    __nv_bfloat16* d_q_conv = nullptr;
    __nv_bfloat16* d_k_conv = nullptr;
    __nv_bfloat16* d_v_conv = nullptr;
    __nv_bfloat16* d_gate = nullptr;
    __nv_bfloat16* d_decay = nullptr;
    __nv_bfloat16* d_beta = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_attn_normed = nullptr;

    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    uint8_t* d_idx_q_fp8 = nullptr;
    float* d_idx_w_scaled = nullptr;
    float* d_idx_scores = nullptr;
    int32_t* d_topk_indices = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_moe_ids = nullptr;
    int32_t* d_moe_slot_ids = nullptr;
    float* d_moe_wts = nullptr;
    __nv_bfloat16* d_h_lat = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_y_lat_f32 = nullptr;
    __nv_bfloat16* d_y_lat = nullptr;
    __nv_bfloat16* d_y_lat_normed = nullptr;
    float* d_logits_local = nullptr;
    float* d_logits = nullptr;

    int max_chunk = 512;

    NemoChonkModel() = default;
    ~NemoChonkModel() override;

    std::string arch_name() const override { return "nemochonk"; }
    void load(const std::string& model_path, int max_seq = 32768, int max_chunk = 512, int n_slots = 1) override;
    void reset_cache(int slot_id = 0) override;
    void run_tp_worker_loop();
    void shutdown_tp_workers();
    void abort_tp() { if (tp_size > 1) tp_comm.abort(); }

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) override;
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) override;
    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens) override;
    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    bool ssd_cache_enabled() const { return false; }
    bool ssd_only_snapshots() const { return false; }
    bool snapshots_include_dspark() const { return false; }
    bool supports_ragged_prefill() const { return false; }
    int inplace_prefix_max_truncate() const { return 0; }
    int dspark_swa_window() const { return 0; }
    int effective_batch_draft_k(int, int, bool = false) const { return 0; }
    int prefill_mega_chunk_size() const { return max_chunk; }
    int vision_patch_size() const { return 14; }
    int vision_merge_size() const { return 2; }
    void set_common_prefix_pages(int) {}
    void set_next_forward_is_prefill(bool) {}
    void set_prefill_tail_remaining(int) {}
    void spec_seed_history(int, const std::vector<int32_t>&) {}
    using ModelBackend::draft_tokens;
    using ModelBackend::draft_tokens_batch;
    using ModelBackend::forward_batch_decode_sampled;
    using ModelBackend::forward_verify_sampled;
    using ModelBackend::forward_batch_verify_sampled;
    void draft_tokens(int32_t, int, int, int32_t*, int, const DFlash2SelectParams*, DraftTokenDist*) {}
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    SpecVerifyResult forward_verify_sampled(
        const int32_t*, int, int, float, float, std::mt19937&, const ThinkingBudgetTracker*,
        int = 0, const std::vector<std::vector<std::pair<double, int32_t>>>* = nullptr,
        float = 0.0f, const DryRepetitionTracker* = nullptr, int = 0) { return {}; }
    template <typename... Args> void forward_batch_verify_sampled(Args&&...) {}
    template <typename... Args> void prepare_slot_mrope(Args&&...) {}
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}

private:
    void* gpu_alloc(size_t bytes);
    float* upload_f32_from_tensor(const SafetensorsFile& st, const std::string& name, int row_start = 0, int row_count = -1);
    __nv_bfloat16* upload_bf16_from_tensor(const SafetensorsFile& st, const std::string& name, int row_start = 0, int row_count = -1, int row_cols = 0);
    NemoChonkLinearWeight upload_linear_rows(const SafetensorsFile& st, const std::string& base_name, int total_rows, int cols, int row_start, int local_rows);
    NemoChonkLinearWeight upload_linear_cols(const SafetensorsFile& st, const std::string& base_name, int rows, int total_cols, int col_start, int local_cols);
    void resolve_cold_slots(NemoChonkBlockWeights& bw, int tok_offset, int T_sub);
    void allreduce_bf16(__nv_bfloat16* dev_buf, size_t count);
    void linear_proj(int T, const __nv_bfloat16* x, const NemoChonkLinearWeight& W, __nv_bfloat16* y);
    void linear_bf16_to_f32(int T, const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int N, int K);
    void run_forward_chunk(int T, int start_pos, const int32_t* d_pos_ptr, int slot_id, bool compute_logits, bool need_full_logits);
    void bcast_tp_cmd(const DsTpStepCmd& cmd, const int32_t* tokens = nullptr, int n_toks = 0);
    void execute_reset_cache_local(int slot_id);
    int32_t execute_forward_greedy_local(const int32_t* h_tokens, int T, int start_pos, int slot_id);
    void execute_forward_logits_local(const int32_t* h_tokens, int T, int start_pos, std::vector<float>* h_logits, int slot_id);
};

}
