#pragma once
#include "ds_tp_comm.hpp"
#include "elastic_decode.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/cuda/dflash2.hpp"
#include "models/muse_glimmer/cuda/kernels.cuh"
#include "ngram_drafter.hpp"
#include "pp_comm.hpp"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

struct MuseGlimmerNvfp4Weight {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
    uint8_t* sc_swiz = nullptr;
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
    cublasLtHandle_t cublas_lt = nullptr;
    cublasLtMatmulDesc_t fp4_lt_desc = nullptr;
    struct Fp4LtPlan {
        cublasLtMatrixLayout_t layoutA = nullptr;
        cublasLtMatrixLayout_t layoutB = nullptr;
        cublasLtMatrixLayout_t layoutD = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };
    std::unordered_map<uint64_t, Fp4LtPlan> fp4_lt_plans;
    void* d_lt_workspace = nullptr;
    static constexpr size_t kLtWorkspaceBytes = 32ull * 1024ull * 1024ull;
    uint8_t* d_act_fp4 = nullptr;
    uint8_t* d_act_sc_swiz = nullptr;
    bool has_blackwell_tc = false;
    bool use_nvfp4_tc_prefill = false;
    bool use_nvfp4_tc_attn = false;

    int max_seq_len = 32768;
    int max_batch_tokens = 1024;
    int max_slots = 4;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    int inplace_max_trunc_ = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master;
    DsTpNcclComm tp_comm;
    bool tp_workers_shutdown_ = false;
    bool tp_failed_over_ = false;
    int tp_q_heads_ = 0;
    int tp_q_head_start_ = 0;
    int tp_kv_heads_ = 0;
    int tp_kv_head_start_ = 0;
    int tp_inter_local_ = 0;
    int tp_inter_start_ = 0;
    int draft_k = 0;
    bool spec_ngram = false;
    std::string dflash2_dir;
    PpConfig pp_cfg;
    std::unique_ptr<PpComm> pp_comm;
    int pp_layer_start = 0;
    int pp_layer_end = -1;
    uint64_t pp_req_seq = 0;
    std::vector<std::vector<int32_t>> pp_slot_history;
    std::vector<bool> pp_slot_needs_replay;
    std::vector<uint16_t> pp_act_buf;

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
    std::vector<cudaGraphExec_t> batch_decode_graphs;
    std::vector<std::array<cudaGraphExec_t, 17>> verify_greedy_graphs;
    std::vector<std::array<cudaGraphExec_t, 17>> verify_logits_graphs;
    std::vector<std::vector<int32_t>> slot_ngram_hist;
    std::vector<NgramGateState> slot_ngram_gate;
    std::vector<size_t> slot_ngram_pre_verify_len;
    MuseGlimmerDFlash2 df2;
    __nv_bfloat16* d_aux_taps = nullptr;
    int aux_stride = 0;

    struct StageProfile {
        double embed_ms = 0.0;
        double norm_ms = 0.0;
        double qkvg_ms = 0.0;
        double attn_ms = 0.0;
        double oproj_ms = 0.0;
        double mlp_gu_ms = 0.0;
        double mlp_dn_ms = 0.0;
        double lm_head_ms = 0.0;
        int steps = 0;
    } prof;

    std::string gpu_name_;
    double vram_total_mib_ = 0.0;
    double model_load_s_ = 0.0;
    float logit_softcap_ = 20.0f;
    size_t kv_bytes_total_ = 0;
    size_t weight_bytes_total_ = 0;
    bool unified_memory_ = false;
    std::vector<void*> owned_allocs;

    ~MuseGlimmerModel();

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 1024, int n_slots = 4);
    void reset_cache(int slot_id = 0);
    int prefill_mega_chunk_size() const { return max_batch_tokens; }
    int inplace_prefix_max_truncate() const { return inplace_max_trunc_; }
    size_t kv_bytes_allocated() const { return kv_bytes_total_; }
    void fill_runtime_profile(RuntimeProfile& p) const;

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);
    bool supports_tail_sampling() const {
        return pp_cfg.enabled() && pp_cfg.role == PpRole::Head && pp_comm && !pp_comm->is_failed_over();
    }
    int32_t forward_and_sample(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, int top_k, float min_p,
        std::mt19937& rng, int slot_id = 0);
    int32_t forward_and_sample_with_params(
        const int32_t* h_tokens, int T, int start_pos,
        const PpSamplingParams& sp, int slot_id = 0);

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
    int max_dspark_slots() const { return (df2.loaded || (spec_ngram && draft_k > 0)) ? max_slots : 0; }
    int dspark_swa_window() const { return df2.loaded ? df2.window_size : 0; }
    int dspark_kv_cap() const { return df2.loaded ? df2.kv_cap : 0; }
    ElasticDecodePolicy elastic_decode_policy() const {
        auto pol = elastic_policy_for(ElasticModelFamily::MuseGlimmer, df2.loaded, spec_ngram);
        if (df2.loaded && df2.block_size > 1) {
            pol.max_solo_k = std::min(pol.max_solo_k, df2.block_size - 1);
        }
        return pol;
    }
    int effective_batch_draft_k(int batch_size, int requested_k, bool any_stochastic = false) const {
        if (!df2.loaded && !spec_ngram) return 0;
        return elastic_batch_draft_k(
            elastic_decode_policy(), batch_size, requested_k, any_stochastic, max_batch_tokens);
    }
    void set_slot_block_table(int, const int32_t*, int) {}
    void set_common_prefix_pages(int) {}
    void save_boundary_snapshot(int, int) {}
    void restore_boundary_snapshot(int, int) {}
    bool export_prefix_to_ssd(int, const std::vector<int64_t>&, int, const std::vector<int32_t>&, int) { return false; }
    bool import_prefix_from_ssd(const std::vector<int64_t>&, RadixPrefixCache&, PrefixMatch&) { return false; }
    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    void commit_dspark_context(int accepted_len, int start_pos, int slot_id = 0, int aux_tok_offset = 0);
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
        if (!counts || !start_pos || !slot_ids) return;
        for (int b = 0; b < B; ++b) {
            if (counts[b] > 0) {
                commit_dspark_context(counts[b], start_pos[b], slot_ids[b],
                                      aux_tok_offsets ? aux_tok_offsets[b] : 0);
            }
        }
    }
    bool spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset = false);
    int try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0);
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                      const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr) {
        if (df2.loaded) {
            (void)df2.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
        } else {
            (void)try_draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
        }
    }
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B_seq, int num_draft, int32_t* h_out_drafts,
                            const DFlash2SelectParams* h_sel_params = nullptr,
                            DraftTokenDist* h_out_q = nullptr) {
        for (int b = 0; b < B_seq; ++b) {
            draft_tokens(h_anchors[b], h_pos[b], num_draft,
                         h_out_drafts + (size_t)b * (size_t)num_draft, h_slots[b],
                         h_sel_params ? &h_sel_params[b] : nullptr,
                         h_out_q ? (h_out_q + (size_t)b * (size_t)num_draft) : nullptr);
        }
    }
    void forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id = 0, int aux_tok_offset = 0);
    void forward_batch_verify_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int L, int32_t* h_out_tokens) {
        for (int b = 0; b < B; ++b) {
            forward_verify_greedy(h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                                  h_out_tokens + (size_t)b * (size_t)L, h_slots[b], b * L);
        }
    }
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int L, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker = nullptr,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr,
        int slot_id = 0,
        int aux_tok_offset = 0);
    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps,
        std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers,
        SpecVerifyResult* h_out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr) {
        for (int b = 0; b < B; ++b) {
            h_out_results[b] = forward_verify_sampled(
                h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                temps[b], top_ps[b], *rngs[b],
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0,
                draft_dists ? draft_dists[b] : nullptr,
                min_ps ? min_ps[b] : 0.0f,
                dry_trackers ? dry_trackers[b] : nullptr,
                h_slots[b],
                b * L);
        }
    }
    void rollback_conv_states(int accepted_len, int slot_id = 0);
    void rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B) {
        for (int b = 0; b < B; ++b) {
            rollback_conv_states(h_accepted_lens[b], h_slot_ids[b]);
        }
    }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    void reset_profile();
    void print_profile();
    void print_loop_stats() const {}
    void run_tp_worker_loop();
    void shutdown_tp_workers();
    void run_pp_worker_loop();

private:
    enum class MgTpOp : int32_t {
        Shutdown = 0,
        ResetCache = 1,
        ForwardGreedy = 2,
        ForwardLogits = 3,
        ForwardBatchDecodeGreedy = 4,
        ForwardBatchDecodeLogits = 5,
        PpForwardAct = 6,
        PpForwardBatchAct = 7,
        ForwardSampled = 8,
        ForwardBatchDecodeSampled = 9,
        PpRebalance = 10,
    };
    struct MgTpCmd {
        MgTpOp op = MgTpOp::Shutdown;
        int32_t T = 0;
        int32_t start_pos = 0;
        int32_t slot_id = 0;
        uint32_t flags = 0;
    };
    void* gpu_alloc(size_t bytes);
    void gpu_free(void* ptr);
    void release_nvfp4_weight(MuseGlimmerNvfp4Weight& w);
    __nv_bfloat16* load_bf16_tensor(const std::string& name);
    MuseGlimmerNvfp4Weight load_nvfp4_tensor(const std::string& prefix, int N, int K, bool need_swiz = false);
    MuseGlimmerNvfp4Weight load_nvfp4_tensor_sharded(
        const std::string& prefix, int full_N, int full_K,
        int row_start, int local_N, int col_start, int local_K, bool need_swiz = false);
    void reset_cache_local(int slot_id);
    int32_t forward_and_greedy_impl(const int32_t* h_tokens, int T, int start_pos, int slot_id);
    int32_t forward_and_sample_impl(const int32_t* h_tokens, int T, int start_pos, const PpSamplingParams& sp, int slot_id);
    void forward_logits_impl(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id);
    void forward_batch_decode_greedy_impl(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens);
    void forward_batch_decode_tail_sampled_impl(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, const PpSamplingParams* sp, int32_t* h_out_tokens);
    void forward_batch_decode_logits_impl(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits_flat);
    void linear_proj(int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C);
    void linear_proj_nvfp4_lt(int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C, bool reuse_quant_x = false);
    void forward_tokens_gpu(int T, int start_pos, int slot_id, bool graph_t1, bool all_logits = false,
                            int layer_begin = 0, int layer_end = -1, bool run_embed = true, bool run_lm_head = true,
                            int aux_tok_offset = 0);
    void pp_local_failover_replay(const int32_t* h_tokens, int T, int start_pos, int slot_id, bool all_logits,
                                  bool force_full_replay = false);
    void forward_batch_decode_kernels_gpu(int B, int layer_begin = 0, int layer_end = -1,
                                          bool run_embed = true, bool run_lm_head = true);
    void forward_batch_decode_gpu(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                  int B, bool do_argmax,
                                  int layer_begin = 0, int layer_end = -1,
                                  bool run_embed = true, bool run_lm_head = true);
    std::string lm_prefix_;
    int sliding_kv_cap_ = 2048;
    uint64_t pp_bytes_per_layer_ = 1ull;

    bool load_pp_layer_range(int ls, int le, bool need_tail_head, uint64_t& out_used, uint64_t& out_total);
    void reset_cache_kv_only(int slot_id);
    void pp_record_slot_tokens(int slot_id, int start_pos, const int32_t* toks, int n);
    void pp_apply_rebalanced_range(int new_ls, int new_le, bool promoted_to_tail);
    void pp_enter_local_fallback_after_replay_failure(int active_slot_id);
    void pp_replay_slot_if_needed(int slot_id, int target_pos);
    int32_t pp_replay_slot_pipeline_greedy(int slot_id);
    void pp_replay_slot_pipeline_logits(int slot_id, std::vector<float>& h_logits);
    int32_t pp_replay_slot_pipeline_sampled(int slot_id, const PpSamplingParams& sp);
    void destroy_graphs();
};

}
