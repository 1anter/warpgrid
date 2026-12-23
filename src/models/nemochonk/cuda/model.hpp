#pragma once
#include "ds_tp_comm.hpp"
#include "elastic_decode.hpp"
#include "expert_pool.hpp"
#include "model_backend.hpp"
#include "models/nemochonk/config.hpp"
#include "models/nemochonk/cuda/dflash2.cuh"
#include "models/nemochonk/cuda/kernels.cuh"
#include "models/nemochonk/cuda/dsa_kernels.cuh"
#include "cuda/kernels_exl3.cuh"
#include "ngram_suffix_drafter.hpp"
#include "prefix_cache.hpp"
#include "reap_profile.hpp"
#include "safetensors.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>
#ifdef WARPGRID_USE_IO_URING
#include <liburing.h>
#endif

namespace ink {

struct NemoChonkLinearWeight {
    __nv_bfloat16* bf16 = nullptr;
    uint8_t* fp8 = nullptr;
    float* scale_f32 = nullptr;
    uint8_t* scale_u8 = nullptr;
    uint8_t* exl3_trellis = nullptr;
    uint16_t* exl3_suh = nullptr;
    uint16_t* exl3_svh = nullptr;
    uint32_t exl3_bits = 0;
    bool exl3_n_major = false;
    uint8_t* nvfp4 = nullptr;
    uint8_t* nvfp4_scale = nullptr;
    int rows = 0;
    int cols = 0;
    bool is_mxfp8() const { return fp8 != nullptr && (scale_f32 != nullptr || scale_u8 != nullptr); }
    bool is_exl3() const { return exl3_trellis != nullptr && exl3_bits > 0; }
    bool is_nvfp4() const { return nvfp4 != nullptr && nvfp4_scale != nullptr; }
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
    uint8_t* exp_w1_trellis = nullptr;
    uint16_t* exp_w1_suh = nullptr;
    uint16_t* exp_w1_svh = nullptr;
    uint32_t exp_w1_bits = 0;
    uint32_t exp_w1_stride_bytes = 0;
    uint8_t* exp_w2_trellis = nullptr;
    uint16_t* exp_w2_suh = nullptr;
    uint16_t* exp_w2_svh = nullptr;
    uint32_t exp_w2_bits = 0;
    uint32_t exp_w2_stride_bytes = 0;
    uint8_t* d_exp_w1_bits_x2 = nullptr;
    uint64_t* d_exp_w1_offsets = nullptr;
    uint8_t* d_exp_w2_bits_x2 = nullptr;
    uint64_t* d_exp_w2_offsets = nullptr;
    uint32_t* d_exp_inter = nullptr;
    uint64_t* d_exp_inter_offsets = nullptr;
    uint32_t exp_max_inter = 0;
    bool exp_w1_mixed = false;
    bool exp_w2_mixed = false;
    bool exp_var_inter = false;
    bool has_exl3_experts() const { return exp_w1_trellis != nullptr && (exp_w1_bits > 0 || exp_w1_mixed || exp_var_inter); }
    NemoChonkColdMoePlan cold_plan;
    size_t cold_file_base_offset = 0;
    NemoChonkColdLayerCache cold_cache;
};

struct NemoChonkMtpDraftHead {
    int rows = 0;
    int cols = 0;
    bool is_identity = true;
    int32_t* d_row_to_vocab = nullptr;
    uint8_t* d_q4_w = nullptr;
    uint16_t* d_q4_sc = nullptr;
    NemoChonkLinearWeight exl3_hot;
};

struct NemoChonkMtpWeights {
    bool loaded = false;
    bool has_3tap = false;
    int num_experts = 0;
    int e_start = 0;
    int e_count = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    __nv_bfloat16* norm_out = nullptr;
    NemoChonkLinearWeight mtp_linear;
    NemoChonkLinearWeight fc_3tap;
    NemoChonkBlockWeights layer;
    NemoChonkMtpDraftHead draft_head;
};

struct NemoChonkSlotState {
    std::vector<__nv_bfloat16*> gdp_q_conv;
    std::vector<__nv_bfloat16*> gdp_k_conv;
    std::vector<__nv_bfloat16*> gdp_v_conv;
    std::vector<float*> gdp_ssm;
    std::vector<__nv_bfloat16*> ckpt_q_conv;
    std::vector<__nv_bfloat16*> ckpt_k_conv;
    std::vector<__nv_bfloat16*> ckpt_v_conv;
    std::vector<float*> ckpt_ssm;
    std::vector<uint8_t*> dsa_idx_k_cache;
    std::vector<uint8_t*> dsa_kv_cache;
    uint8_t* mtp_idx_k_cache = nullptr;
    uint8_t* mtp_kv_cache = nullptr;
    __nv_bfloat16* mtp_last_hidden = nullptr;
    __nv_bfloat16* mtp_tap_ring = nullptr;
    MtpTapRingState mtp_ring;
    bool verify_pending = false;
    bool last_draft_skipped_mtp = false;
    bool mtp_context_valid = true;
    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    bool decode_graph_captured = false;
    cudaGraph_t decode_logits_graph = nullptr;
    cudaGraphExec_t decode_logits_graph_exec = nullptr;
    bool decode_logits_graph_captured = false;
    cudaGraph_t verify_graphs[17] = {};
    cudaGraphExec_t verify_graph_execs[17] = {};
    bool verify_graph_captured[17] = {};
    cudaGraph_t verify_logits_graphs[17] = {};
    cudaGraphExec_t verify_logits_graph_execs[17] = {};
    bool verify_logits_graph_captured[17] = {};
    cudaGraph_t tree_verify_graphs[17] = {};
    cudaGraphExec_t tree_verify_graph_execs[17] = {};
    bool tree_verify_graph_captured[17] = {};
    cudaGraph_t tree_verify_logits_graphs[17] = {};
    cudaGraphExec_t tree_verify_logits_graph_execs[17] = {};
    bool tree_verify_logits_graph_captured[17] = {};
    cudaGraph_t mtp_draft_graphs[16] = {};
    cudaGraphExec_t mtp_draft_graph_execs[16] = {};
    bool mtp_draft_graph_captured[16] = {};
    cudaGraph_t mtp_chain_graphs[17][16] = {};
    cudaGraphExec_t mtp_chain_graph_execs[17][16] = {};
    bool mtp_chain_graph_captured[17][16] = {};
    cudaGraph_t mtp_sampled_draft_graphs[16] = {};
    cudaGraphExec_t mtp_sampled_draft_graph_execs[16] = {};
    bool mtp_sampled_draft_graph_captured[16] = {};
    cudaGraph_t mtp_tree_draft_graphs[9] = {};
    cudaGraphExec_t mtp_tree_draft_graph_execs[9] = {};
    bool mtp_tree_draft_graph_captured[9] = {};
    __nv_bfloat16** d_gdp_q_arr = nullptr;
    __nv_bfloat16** d_gdp_k_arr = nullptr;
    __nv_bfloat16** d_gdp_v_arr = nullptr;
    float** d_gdp_ssm_arr = nullptr;
    __nv_bfloat16** d_ckpt_q_arr = nullptr;
    __nv_bfloat16** d_ckpt_k_arr = nullptr;
    __nv_bfloat16** d_ckpt_v_arr = nullptr;
    float** d_ckpt_ssm_arr = nullptr;
    bool chain_draft_valid = false;
    int32_t chain_draft_anchor = 0;
    int32_t chain_draft_pos = -1;
    int32_t chain_draft_k = 0;
    int32_t chain_drafts[16] = {};
    std::vector<int32_t> block_table;
    int prefilled_pos = 0;
    int saved_blocks = 0;
};

struct NemoChonkCudaBoundarySnapshot {
    int pos = 0;
    bool df2_valid = false;
    bool mtp_valid = false;
    std::vector<__nv_bfloat16*> gdp_q_conv;
    std::vector<__nv_bfloat16*> gdp_k_conv;
    std::vector<__nv_bfloat16*> gdp_v_conv;
    std::vector<float*> gdp_ssm;
    __nv_bfloat16* mtp_last_hidden = nullptr;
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
    bool auto_peer_cold_moe = false;
    std::vector<bool> peer_owned_layers;
    int expert_bank_layer_start = -1;
    int expert_bank_layer_end = -1;
    bool is_peer_owned_layer(int b) const {
        return b >= 0 && static_cast<size_t>(b) < peer_owned_layers.size() &&
               peer_owned_layers[static_cast<size_t>(b)];
    }
    std::string moe_nvme_dir;
    std::string rank_cache_dir;
    std::string mtp_model_dir;
    std::string eagle3_path;
    int mtp_draft_vocab = -1;
    bool fast_fp8 = false;
    bool draft_nvfp4 = false;
    bool spec_ngram = false;
    double model_load_s = 0.0;
    uint64_t cold_hits = 0;
    uint64_t cold_misses = 0;
    static constexpr int kMaxVerifyT = 16;
    int verify_cp_width = 0;
    bool df2_cluster_enabled = false;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    int cold_fd = -1;
    std::string cold_file_path;
    std::vector<uint8_t> cold_stage_buf;
    uint8_t* h_cold_stage_pinned = nullptr;
    int32_t* h_cold_ids_pinned = nullptr;
    int32_t* h_cold_slots_pinned = nullptr;
#ifdef WARPGRID_USE_IO_URING
    struct io_uring cold_ring{};
    bool cold_ring_ready = false;
#endif
    bool stream_to_peer = false;
    bool recv_from_peer = false;
    FILE* rank_cache_w = nullptr;
    FILE* rank_cache_r = nullptr;

    __nv_bfloat16* d_tok_embeddings = nullptr;
    float* d_final_read_logit = nullptr;
    __nv_bfloat16* d_final_norm = nullptr;
    NemoChonkLinearWeight lm_head;

    std::vector<NemoChonkBlockWeights> blocks;
    NemoChonkMtpWeights mtp;
    NemoChonkDFlash2Cuda df2;
    __nv_bfloat16* d_aux_taps = nullptr;
    int df2_aux_stride = 0;
    std::vector<int> df2_precommitted_len;
    std::vector<int> df2_committed_start;
    std::vector<int> df2_committed_end;
    std::vector<NemoChonkSlotState> slots;
    std::vector<uint8_t*> kv_pool_dsa_idx_k;
    std::vector<uint8_t*> kv_pool_dsa_kv;
    uint8_t* kv_pool_mtp_idx_k = nullptr;
    uint8_t* kv_pool_mtp_kv = nullptr;
    std::vector<__nv_bfloat16*> kv_pool_df2_k;
    std::vector<__nv_bfloat16*> kv_pool_df2_v;
    std::vector<NemoChonkCudaBoundarySnapshot> snapshots;
    std::vector<NgramSuffixDrafter> ngram_drafters;
    std::vector<__nv_bfloat16**> d_gdp_q_conv_ptrs;
    std::vector<__nv_bfloat16**> d_gdp_k_conv_ptrs;
    std::vector<__nv_bfloat16**> d_gdp_v_conv_ptrs;
    std::vector<float**> d_gdp_ssm_ptrs;
    std::vector<__nv_bfloat16**> d_ckpt_q_conv_ptrs;
    std::vector<__nv_bfloat16**> d_ckpt_k_conv_ptrs;
    std::vector<__nv_bfloat16**> d_ckpt_v_conv_ptrs;
    std::vector<float**> d_ckpt_ssm_ptrs;
    __nv_bfloat16** d_mtp_tap_ring_ptrs = nullptr;
    int32_t* d_mtp_ring_widx = nullptr;
    int32_t* d_ragged_slots = nullptr;
    int32_t* d_ragged_offsets = nullptr;
    int32_t* d_ragged_lens = nullptr;
    int32_t* d_packed_row_slots = nullptr;
    int32_t* d_packed_row_pos = nullptr;
    int max_packed_verify_rows = kMaxVerifyT;
    std::vector<uint8_t**> d_dsa_idx_k_ptrs;
    std::vector<uint8_t**> d_dsa_kv_ptrs;
    std::vector<cudaGraph_t> batch_graphs;
    std::vector<cudaGraphExec_t> batch_graph_execs;
    std::vector<bool> batch_graph_captured;
    std::vector<void*> owned_allocs;

    int32_t* d_tok_ids = nullptr;
    int32_t* d_decode_pos = nullptr;
    int32_t* d_verify_pos = nullptr;
    int32_t* d_tree_parent = nullptr;
    uint32_t* d_tree_ancestor_mask = nullptr;
    int32_t* d_mtp_pos = nullptr;
    int32_t* d_batch_slots = nullptr;
    int32_t* d_batch_pos = nullptr;
    int32_t* d_batch_argmax = nullptr;
    float* d_batch_local_pairs = nullptr;
    float* d_batch_all_pairs = nullptr;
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
    float* d_dsa_splitk_out = nullptr;
    float* d_dsa_splitk_ml = nullptr;
    static constexpr int kDsaSplitkMaxT = 8;
    static constexpr int kDsaSplitkN = 8;

    __nv_bfloat16* d_dense_inter = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_moe_ids = nullptr;
    int32_t* d_moe_slot_ids = nullptr;
    int32_t* d_moe_grp_num_active = nullptr;
    int32_t* d_moe_grp_slots = nullptr;
    int32_t* d_moe_grp_offsets = nullptr;
    int32_t* d_moe_grp_toks = nullptr;
    int32_t* d_moe_grp_ks = nullptr;
    float* d_moe_wts = nullptr;
    __nv_bfloat16* d_h_lat = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_y_lat_f32 = nullptr;
    __nv_bfloat16* d_y_lat = nullptr;
    __nv_bfloat16* d_y_lat_normed = nullptr;
    float* d_logits_local = nullptr;
    float* d_logits = nullptr;
    __nv_bfloat16* d_verify_h = nullptr;
    int32_t* d_verify_argmax = nullptr;
    float* d_verify_local_pairs = nullptr;
    float* d_verify_all_pairs = nullptr;
    __nv_bfloat16* d_mtp_e = nullptr;
    __nv_bfloat16* d_mtp_h = nullptr;
    __nv_bfloat16* d_mtp_eh = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    __nv_bfloat16* d_e3_taps = nullptr;
    __nv_bfloat16* d_e3_hcat = nullptr;
    __nv_bfloat16* d_e3_delta = nullptr;
    __nv_bfloat16* d_fp8_dequant_bf16 = nullptr;
    size_t fp8_dequant_cap_elems = 0;
    bool has_exl3_weights = false;
    bool has_skipped_peer_exl3_layers = false;
    float* d_exl3_xh = nullptr;
    float* d_exl3_y_f32 = nullptr;
    int32_t* d_mtp_tok = nullptr;
    int32_t* d_chain_acc = nullptr;
    int32_t* d_chain_emitted = nullptr;
    int32_t* d_chain_next_anchor = nullptr;
    int32_t* d_chain_mtp_pos = nullptr;
    __nv_bfloat16* d_mtp_tree_h0 = nullptr;
    __nv_bfloat16* d_mtp_tree_h1 = nullptr;
    __nv_bfloat16* d_mtp_tree_h2 = nullptr;
    __nv_bfloat16* d_mtp_step1_h = nullptr;
    int32_t* d_mtp_step1_toks = nullptr;
    int32_t* d_mtp_step2_tok = nullptr;
    uint32_t* d_mtp_step1_amask = nullptr;
    float* d_mtp_top_vals = nullptr;
    int32_t* d_mtp_top_ids = nullptr;
    float* d_mtp_top_packed = nullptr;
    float* d_mtp_top_all = nullptr;
    DFlash2TreeResult* d_mtp_tree_out = nullptr;
    DFlash2SelectParams* d_mtp_sel_params = nullptr;
    DraftTokenDist* d_mtp_q_out = nullptr;
    float* h_verify_logits_pinned = nullptr;
    std::vector<int> reap_layer_block_idx;
    unsigned long long* d_reap_hits = nullptr;
    double* d_reap_mass_sum = nullptr;
    double* d_reap_saliency_sum = nullptr;
    float* d_reap_expert_out = nullptr;
    float* d_reap_ones = nullptr;

    int max_chunk = 512;

    NemoChonkModel() = default;
    ~NemoChonkModel() override;

    std::string arch_name() const override { return "nemochonk"; }
    bool supports_reap_profile() const override { return reap_profile_enabled && d_reap_hits != nullptr; }
    std::string dump_reap_profile_tsv(bool reset = false) override;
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
    bool snapshots_include_dspark() const { return df2.loaded && num_snapshots > 0; }
    bool supports_ragged_prefill() const { return false; }
    int inplace_prefix_max_truncate() const { return 0; }
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) override;
    void save_boundary_snapshot(int slot_id, int snap_id) override;
    void restore_boundary_snapshot(int slot_id, int snap_id) override;
    int dspark_swa_window() const { return df2.loaded ? df2.swa_window : 0; }
    int dspark_kv_capacity() const { return df2.loaded ? df2.max_kv_cap : 0; }
    int max_dspark_slots() const override { return (df2.loaded || mtp.loaded || spec_ngram) ? max_slots : 0; }
    bool supports_mtp_tap_ring() const { return mtp.loaded && !df2.loaded && tp_size == 1; }
    bool supports_heterogeneous_batch_verify() const {
        return mtp.loaded && !df2.loaded && tp_size == 1 && !has_skipped_peer_exl3_layers;
    }
    int max_packed_verify_tokens() const { return max_packed_verify_rows; }
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::NemoChonk, df2.loaded, spec_ngram && !mtp.loaded && !df2.loaded);
    }
    int effective_batch_draft_k(int B, int requested_k, bool = false) const {
        if (requested_k <= 0 || B <= 0) return 0;
        if (df2.loaded) {
            return (B == 1) ? std::min(requested_k, draft_k) : 0;
        }
        if (mtp.loaded && tp_size == 1 && B <= max_slots) {
            return (B == 1) ? std::min(requested_k, draft_k)
                            : std::min(requested_k, std::min(draft_k, kElasticMaxDraftK));
        }
        if ((mtp.loaded || spec_ngram) && B == 1) {
            return std::min(requested_k, draft_k);
        }
        return 0;
    }
    int forward_spec_step_greedy(int32_t anchor_tok, int anchor_pos, int k_draft, int32_t* h_out_tokens, int slot_id = 0);
    int try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0);
    int draft_tokens_adaptive(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0) override {
        return try_draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
    }
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0) override {
        int got = try_draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
        for (int i = got; i < num_draft; ++i) h_out_drafts[i] = anchor_tok;
    }
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id,
                      const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q);
    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) override {
        forward_verify_greedy_slot(h_tokens, T, start_pos, h_out_tokens, 0);
    }
    void forward_verify_greedy_slot(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id);
    bool forward_verify_commit_draft(
        const int32_t* h_verify_in, int T, int start_pos, int next_B,
        int32_t* h_verify_out, int32_t* h_next_drafts,
        float* h_next_probs, int slot_id = 0) override;
    void rollback_conv_states(int accepted_len, int slot_id = 0) override;
    void execute_df2_commit_local(int count, int start_pos, int slot_id, int aux_tok_offset);
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0) override;
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) override;
    bool supports_dflash2_tree() const override { return df2.loaded && dflash2_tree; }
    bool supports_mtp_tree() const override { return mtp.loaded && !df2.loaded && mtp_tree; }
    bool supports_mtp_sampled_draft() const override { return mtp.loaded && !df2.loaded; }
    int draft_mtp_tree(int32_t anchor_tok, int anchor_pos, int tree_size,
                       DFlash2TreeResult* h_out_tree, int slot_id = 0,
                       const DFlash2SelectParams* sel_params = nullptr) override;
    int draft_mtp_sampled_tokens(int32_t anchor_tok, int anchor_pos, int num_draft,
                                 const DFlash2SelectParams& sel_params,
                                 int32_t* h_out_drafts, DraftTokenDist* h_out_q,
                                 int slot_id = 0);
    int draft_dflash2_tree(int32_t anchor_tok, int anchor_pos, int num_draft, int tree_size,
                           DFlash2TreeResult* h_out_tree, int slot_id = 0,
                           const DFlash2SelectParams* sel_params = nullptr) override;
    void forward_verify_tree_greedy(const DFlash2TreeResult& tree, int start_pos,
                                    int32_t* h_out_argmax, int slot_id = 0) override;
    SpecTreeVerifyResult forward_verify_tree_sampled(
        const DFlash2TreeResult& tree, int start_pos, float temperature, float top_p,
        std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
        int top_k = 0, float min_p = 0.0f, const DryRepetitionTracker* dry_tracker = nullptr, int slot_id = 0) override;
    void commit_dflash2_tree_path(const int32_t* path_nodes, int emitted, int anchor_pos, int slot_id = 0) override;
    int prefill_mega_chunk_size() const { return max_chunk; }
    int vision_patch_size() const { return 14; }
    int vision_merge_size() const { return 2; }
    void set_common_prefix_pages(int) {}
    void set_next_forward_is_prefill(bool) {}
    void set_prefill_tail_remaining(int) {}
    void spec_seed_history(int slot_id, const std::vector<int32_t>& toks) {
        if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
            ngram_drafters[(size_t)slot_id].restore_history(toks);
        }
    }
    bool spec_seed_history(int slot_id, const int32_t* tokens, int n) {
        if (df2.loaded || slot_id < 0 || slot_id >= max_slots) return false;
        bool seeded = false;
        if (spec_ngram && tokens && n > 0 && slot_id < (int)ngram_drafters.size()) {
            std::vector<int32_t> hist(tokens, tokens + n);
            ngram_drafters[(size_t)slot_id].restore_history(hist);
            seeded = true;
        }
        if (mtp.loaded && slot_id < (int)slots.size() && slots[(size_t)slot_id].mtp_context_valid) {
            seeded = true;
        }
        return seeded;
    }
    using ModelBackend::draft_tokens_batch;
    using ModelBackend::forward_batch_decode_sampled;
    using ModelBackend::forward_verify_sampled;
    using ModelBackend::forward_batch_verify_sampled;
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, int32_t* h_out_tokens) override {
        if (B <= 0 || L <= 0) return;
        if (supports_heterogeneous_batch_verify() && B > 1) {
            std::vector<int32_t> h_lens((size_t)B, L);
            forward_batch_verify_ragged_greedy(h_tokens, h_slots, h_positions, h_lens.data(), B, h_out_tokens);
            return;
        }
        for (int b = 0; b < B; ++b) {
            forward_verify_greedy_slot(h_tokens + b * L, L, h_positions[b], h_out_tokens + b * L, h_slots[b]);
        }
    }
    void forward_batch_verify_ragged_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, int32_t* h_out_tokens) override;
    void forward_batch_verify_ragged_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, std::vector<float>& h_logits_flat);
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p,
        std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
        int top_k = 0, const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists = nullptr,
        float min_p = 0.0f, const DryRepetitionTracker* dry_tracker = nullptr, int slot_id = 0);
    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* h_out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* q_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr) {
        for (int b = 0; b < B; ++b) {
            h_out_results[b] = forward_verify_sampled(
                h_tokens + b * L, L, h_positions[b],
                temps ? temps[b] : 0.0f, top_ps ? top_ps[b] : 1.0f, *rngs[b],
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0,
                q_dists ? q_dists[b] : nullptr,
                min_ps ? min_ps[b] : 0.0f,
                dry_trackers ? dry_trackers[b] : nullptr,
                h_slots[b]);
        }
    }
    template <typename... Args> void prepare_slot_mrope(Args&&...) {}
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    void rollback_conv_states_batch(const int32_t* h_lens, const int32_t* h_slots, int B) {
        for (int b = 0; b < B; ++b) {
            rollback_conv_states(h_lens[b], h_slots[b]);
        }
    }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    void set_expert_pool(ExpertPoolClient* pool, int deadline_ms = kExpertPoolDefaultDeadlineMs);
    std::string expert_pool_quant_format() const;
    bool eval_routed_experts(
        int block_idx, int T, int K,
        const uint16_t* h_lat_bf16, const int32_t* h_ids, const float* h_wts,
        uint16_t* h_out_bf16);

private:
    ExpertPoolClient* expert_pool_ = nullptr;
    int expert_pool_deadline_ms_ = kExpertPoolDefaultDeadlineMs;
    std::vector<uint16_t> h_pool_lat_in_;
    std::vector<int32_t> h_pool_ids_;
    std::vector<float> h_pool_wts_;
    std::vector<uint16_t> h_pool_lat_out_;
    std::mutex expert_pool_eval_mu_;
    void* gpu_alloc(size_t bytes);
    void send_peer_blob(const void* data, size_t bytes);
    void recv_peer_blob(void* data, size_t bytes);
    void cache_write_blob(const void* data, size_t bytes);
    void cache_read_blob(void* data, size_t bytes);
    float* upload_f32_from_tensor(const SafetensorsFile& st, const std::string& name, int row_start = 0, int row_count = -1, int peer_row_start = -1, int peer_row_count = -1);
    __nv_bfloat16* upload_bf16_from_tensor(const SafetensorsFile& st, const std::string& name, int row_start = 0, int row_count = -1, int row_cols = 0, int peer_row_start = -1, int peer_row_count = -1);
    NemoChonkLinearWeight upload_linear_rows(const SafetensorsFile& st, const std::string& base_name, int total_rows, int cols, int row_start, int local_rows, bool allow_fast_fp8 = true, int peer_row_start = -1, int peer_local_rows = -1);
    NemoChonkLinearWeight upload_linear_cols(const SafetensorsFile& st, const std::string& base_name, int rows, int total_cols, int col_start, int local_cols, bool allow_fast_fp8 = true, int peer_col_start = -1, int peer_local_cols = -1);
    void read_cold_experts_parallel(const std::vector<std::pair<off_t, uint8_t*>>& reqs);
    bool resolve_cold_slots(NemoChonkBlockWeights& bw, int tok_offset, int T_sub);
    void run_cold_moe_prefill(NemoChonkBlockWeights& bw, int T);
    void run_moe_routed_experts(NemoChonkBlockWeights& bw, int T, bool allow_prefill_cold, bool record_reap = true, int e_start_override = -1, int e_count_override = -1);
    void maybe_quantize_mtp_nvfp4(NemoChonkLinearWeight& W);
    void copy_local_reap_profile(ReapProfileBuffer& out, bool reset);
    void allreduce_bf16(__nv_bfloat16* dev_buf, size_t count);
    void check_rdma_ok() const;
    void linear_proj(int T, const __nv_bfloat16* x, const NemoChonkLinearWeight& W, __nv_bfloat16* y);
    void linear_bf16_to_f32(int T, const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int N, int K);
    void lm_head_proj(int T, const __nv_bfloat16* x, float* y);
    void mtp_draft_lm_head_proj(int T, const __nv_bfloat16* x, float* y);
    void run_mtp_draft_argmax(const __nv_bfloat16* x, int32_t* d_out_tok);
    void run_eagle3_fuse_in_place(int T, __nv_bfloat16* d_h, const __nv_bfloat16* taps_base = nullptr);
    void run_forward_chunk(int T, int start_pos, const int32_t* d_pos_ptr, int slot_id, bool compute_logits, bool need_full_logits, bool save_verify_ckpts = false, bool all_t_logits = false, const int32_t* d_tree_parent_ptr = nullptr, const uint32_t* d_tree_ancestor_mask_ptr = nullptr);
    void run_batch_decode_step(int B, bool need_full_logits);
    void run_batch_verify_ragged_step(int B, int total_rows, bool need_full_logits);
    void flush_mtp_tap_ring(int slot_id);
    void record_mtp_tap_ring_batch(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B);
    void run_mtp_step(int T, int mtp_pos, const int32_t* d_toks, const __nv_bfloat16* d_prev_h, __nv_bfloat16* d_out_h, int32_t* d_out_tok, int slot_id, const int32_t* d_mtp_pos_ptr = nullptr, const uint32_t* d_tree_ancestor_mask_ptr = nullptr);
    void run_mtp_topk16(int M);
    void run_mtp_kv_commit(int T, int mtp_pos, const int32_t* d_toks, const __nv_bfloat16* d_prev_h, int slot_id, const int32_t* d_mtp_pos_ptr = nullptr);
    void execute_verify_commit_draft_local(const int32_t* h_verify_in, int T, int start_pos, int next_B, int32_t* h_verify_out, int32_t* h_next_drafts, int slot_id);
    void execute_draft_local(const int32_t* h_prefix, int n_prefix, int anchor_pos, int num_mtp, int32_t* h_out_drafts, int slot_id);
    void execute_draft_sampled_local(int32_t anchor_tok, int anchor_pos, int num_mtp, const DFlash2SelectParams& sel_params, int32_t* h_out_drafts, DraftTokenDist* h_out_q, int slot_id);
    void execute_draft_mtp_tree_local(int32_t anchor_tok, int anchor_pos, int tree_size, const DFlash2SelectParams* sel_params, DFlash2TreeResult* h_out_tree, int slot_id);
    void execute_verify_local(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id);
    void execute_verify_logits_local(const int32_t* h_tokens, int T, int start_pos, float* h_logits_out, int slot_id);
    void execute_verify_tree_local(const int32_t* h_tokens, const int32_t* h_parent, const uint32_t* h_amask, int T, int start_pos, int32_t* h_out_argmax, int slot_id);
    void execute_verify_tree_logits_local(const int32_t* h_tokens, const int32_t* h_parent, const uint32_t* h_amask, int T, int start_pos, float* h_logits_out, int slot_id);
    void execute_tree_commit_local(const int32_t* path_nodes, int emitted, int anchor_pos, int slot_id);
    void execute_rollback_local(int accepted_len, int slot_id);
    void execute_batch_decode_greedy_local(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens);
    void execute_batch_decode_logits_local(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>* h_logits_flat);
    void bcast_tp_cmd(const DsTpStepCmd& cmd, const int32_t* tokens = nullptr, int n_toks = 0);
    void execute_reset_cache_local(int slot_id);
    void execute_set_slot_block_table_local(int slot_id, const int32_t* blocks, int num_blocks);
    void execute_save_boundary_snapshot_local(int slot_id, int snap_id);
    void execute_restore_boundary_snapshot_local(int slot_id, int snap_id);
    int32_t execute_forward_greedy_local(const int32_t* h_tokens, int T, int start_pos, int slot_id);
    void execute_forward_logits_local(const int32_t* h_tokens, int T, int start_pos, std::vector<float>* h_logits, int slot_id);
};

}
