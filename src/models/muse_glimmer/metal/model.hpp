#pragma once
#include "elastic_decode.hpp"
#include "models/muse_glimmer/config.hpp"
#include "ngram_drafter.hpp"
#include "pp_comm.hpp"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ink {

class MuseGlimmerModel {
public:
    MuseGlimmerConfig cfg;
    SafetensorsFile st;

    int max_seq_len = 32768;
    int max_batch_tokens = 512;
    int max_slots = 4;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    int inplace_max_trunc_ = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master;
    int draft_k = 0;
    bool spec_ngram = false;
    bool profile_stages = false;
    std::string dflash2_dir;
    PpConfig pp_cfg;
    std::unique_ptr<PpComm> pp_comm;
    int pp_layer_start = 0;
    int pp_layer_end = -1;
    uint64_t pp_req_seq = 0;
    std::vector<std::vector<int32_t>> pp_slot_history;
    std::vector<bool> pp_slot_needs_replay;

    struct DFlash2Info {
        bool loaded = false;
        int block_size = 16;
        int window = 2048;
        int kv_cap = 2048;
    } df2;

    MuseGlimmerModel();
    ~MuseGlimmerModel();

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 4);
    void reset_cache(int slot_id = 0);
    int prefill_mega_chunk_size() const { return max_batch_tokens; }
    int inplace_prefix_max_truncate() const { return inplace_max_trunc_; }
    size_t kv_bytes_allocated() const;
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
    int max_dspark_slots() const { return ((df2.loaded || spec_ngram) && draft_k > 0) ? max_slots : 0; }
    int dspark_swa_window() const { return df2.loaded ? df2.window : 0; }
    int dspark_kv_cap() const { return df2.loaded ? df2.kv_cap : 0; }
    ElasticDecodePolicy elastic_decode_policy() const {
        auto pol = elastic_policy_for(ElasticModelFamily::MuseGlimmer, df2.loaded, spec_ngram);
        if (df2.loaded && df2.block_size > 1) {
            pol.max_solo_k = std::min(pol.max_solo_k, std::max(1, df2.block_size - 1));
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
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0);
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B);

    bool spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset = false);
    int try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0);
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                      const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B_seq, int num_draft, int32_t* h_out_drafts,
                            const DFlash2SelectParams* h_sel_params = nullptr,
                            DraftTokenDist* h_out_q = nullptr);

    void forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id = 0);
    void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, int32_t* h_out_tokens);
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int L, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker = nullptr,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr,
        int slot_id = 0);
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
        const DryRepetitionTracker* const* dry_trackers = nullptr);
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
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}
    void run_pp_worker_loop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string lm_prefix_;
    int sliding_kv_cap_ = 2048;
    uint64_t pp_bytes_per_layer_ = 1ull;

    bool load_pp_layer_range(int ls, int le, bool need_tail_head, uint64_t& mem_used, uint64_t& mem_total);
    void reset_cache_kv_only(int slot_id);
    bool try_pp_rebalance_on_head(uint32_t dead_stage_rank, bool truncate_beyond_dead = false);
    bool pp_fallback_head_after_replay_failure(int active_slot_id);
    void pp_record_slot_tokens(int slot_id, int start_pos, const int32_t* toks, int n);
    void pp_replay_slot_if_needed(int slot_id, int target_pos);
    int32_t pp_replay_slot_pipeline_greedy(int slot_id);
    void pp_replay_slot_pipeline_logits(int slot_id, std::vector<float>& h_logits);
    int32_t pp_replay_slot_pipeline_sampled(int slot_id, const PpSamplingParams& sp);
};

}
