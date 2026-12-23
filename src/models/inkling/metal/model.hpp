#pragma once
#include "elastic_decode.hpp"
#include "models/inkling/config.hpp"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "hicache_policy.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "ssd_prefix_cache.hpp"
#include "vision_preprocess.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink {

struct ColdMoeMetrics;

class Inkling2Model {
public:
    struct Impl;

    InklingConfig cfg;
    SafetensorsFile st;

    int max_slots = 8;
    int max_seq_len = 32768;
    int max_batch_tokens = 2048;
    int max_blocks_per_seq = 0;
    int num_kv_blocks = 0;
    int num_snapshots = 0;

    int draft_k = 0;
    std::string draft_vocab_file;
    std::string dflash2_dir;
    int moe_group_thresh = 64;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master;
    bool use_bf16_gemv = true;
    bool use_cuda_graph = true;
    bool head_nvfp4 = false;
    bool draft_nvfp4 = false;
    bool dense_nvfp4 = false;
    bool moe_nvfp4 = false;
    bool local_kv_fp8 = false;
    bool kv_int4 = false;
    bool low_mem = false;
    bool disable_vision = false;
    bool hybrid_moe = false;
    bool no_hybrid_moe = false;
    bool max_slots_explicit = false;
    bool max_chunk_explicit = false;
    double vram_budget_gb = 0.0;
    double hicache_ram_gb = -1.0;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    SsdPrefixCacheStore ssd_cache;
    double kv_budget_gb = 0.0;
    bool profile_stages = false;
    int prefill_topk = 0;         // 0 = disabled (exact full top-K)
    int prefill_exact_tail = 64;  // last N tokens of prompt keep full top-K
    int prefill_tail_remaining = 0;

    void set_prefill_tail_remaining(int rem) { prefill_tail_remaining = rem > 0 ? rem : 0; }
    bool next_forward_is_prefill = false;
    void set_next_forward_is_prefill(bool pf) { next_forward_is_prefill = pf; }

    Inkling2Model();
    ~Inkling2Model();
    Inkling2Model(const Inkling2Model&) = delete;
    Inkling2Model& operator=(const Inkling2Model&) = delete;

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 8);
    void reset_cache(int slot_id = 0);
    void save_prefill_snapshot(int slot_id);
    void restore_prefill_snapshot(int slot_id);
    void save_boundary_snapshot(int slot_id, int snap_id);
    void restore_boundary_snapshot(int slot_id, int snap_id);
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks);

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);

    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens);

    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits);

    bool supports_ragged_prefill() const { return false; }
    void set_common_prefix_pages(int) {}
    bool ssd_cache_enabled() const { return ssd_cache.enabled(); }
    void fill_cold_moe_metrics(ColdMoeMetrics& cm) const;
    uint64_t compute_model_fingerprint(const std::string& model_dir) const;
    bool export_prefix_to_ssd(int slot_id, const std::vector<int64_t>& tokens,
                              int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id);
    bool import_prefix_from_ssd(const std::vector<int64_t>& prompt_tokens,
                                RadixPrefixCache& pcache, PrefixMatch& out_match);

    void forward_ragged_prefill_greedy(
        const int32_t* h_tokens, const int32_t* h_tok_slots, const int32_t* h_tok_pos,
        const int32_t* h_slots, const int32_t* h_offsets,
        int B, int total_T, int32_t* h_out_tokens,
        const float* = nullptr, const float* = nullptr,
        const int* = nullptr, std::mt19937* const* = nullptr,
        const float* = nullptr);

    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens);

    void forward_verify_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits);

    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker = nullptr,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr);

    void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, int32_t* h_out_tokens);

    void forward_batch_verify_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, std::vector<float>& h_logits);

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
        for (int b = 0; b < B; ++b) rollback_conv_states(h_accepted_lens[b], h_slot_ids[b]);
    }

    int dspark_swa_window() const { return !dflash2_dir.empty() ? 2048 : 0; }
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0);
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
        for (int b = 0; b < B; ++b) commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets[b]);
    }

    int max_dspark_slots() const;
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::Inkling2Mini, !dflash2_dir.empty());
    }
    int effective_batch_draft_k(int batch_size, int requested_k, bool any_stochastic = false) const {
        if (max_dspark_slots() <= 0 || draft_k <= 0) return 0;
        return elastic_batch_draft_k(
            elastic_decode_policy(), batch_size, requested_k, any_stochastic, max_batch_tokens);
    }

    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                      const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);

    void draft_tokens_batch(
        const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
        const int32_t* h_slot_ids, int B, int num_draft,
        int32_t* h_out_drafts,
        const DFlash2SelectParams* h_sel_params = nullptr,
        DraftTokenDist* h_out_q = nullptr);

    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

    void reset_profile();
    void print_profile() const;
    void enable_imatrix_capture(bool enable);
    void save_imatrix(const std::string& path) const;
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}
    bool has_vision() const;
    void fill_runtime_profile(RuntimeProfile& p) const;
    void prepare_slot_vision(int slot_id, const std::vector<PreprocessedImage>& images,
                             const std::vector<int32_t>& prompt_ids, int32_t image_token_id);
    void clear_slot_vision(int slot_id);

private:
    std::unique_ptr<Impl> impl_;
};

}
