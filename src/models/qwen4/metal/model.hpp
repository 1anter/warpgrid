#pragma once
#include "elastic_decode.hpp"
#include "expert_pool.hpp"
#include "models/qwen4/config.hpp"
#include "models/qwen4/loop_sidecar.hpp"
#include "prefix_cache.hpp"
#include "hicache_policy.hpp"
#include "runtime_profile.hpp"
#include "ssd_prefix_cache.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "vision_preprocess.hpp"
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ink {

struct ColdMoeMetrics;

class Qwen4Model {
public:
    struct Impl;

    Qwen4Config cfg;
    SafetensorsFile st;

    int max_slots = 4;
    int max_seq_len = 32768;
    int max_batch_tokens = 512;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    bool prefix_cache_enabled = true;
    double hicache_ram_gb = -1.0;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    SsdPrefixCacheStore ssd_cache;
    int draft_k = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    std::string dflash2_dir;
    bool spec_ngram = false;      // prompt-lookup N-gram drafter (--spec-ngram); DFlash2 wins when it loads
    int32_t think_id = -1;        // <think> / </think>: the N-gram drafter pauses inside reasoning blocks
    int32_t think_end_id = -1;
    std::string loop_sidecar_path;
    std::string loop_mode = "auto";
    bool use_cuda_graph = false;
    bool profile_stages = false;
    bool fast_fp8 = false;
    bool head_nvfp4 = false;
    bool dense_nvfp4 = false;
    bool batch_spec_enabled = false;
    bool low_mem = false;
    bool disable_vision = false;
    bool hybrid_moe = false;
    bool no_hybrid_moe = false;
    double vram_budget_gb = 0.0;
    int prefill_topk = 0;         // 0 = disabled (exact full top-K)
    int prefill_exact_tail = 64;  // last N tokens of prompt keep full top-K
    int prefill_tail_remaining = 0; // tokens remaining in prompt after current forward call

    struct DFlash2Stub {
        bool loaded = false;
    } df2;

    Qwen4Model();
    ~Qwen4Model();
    Qwen4Model(const Qwen4Model&) = delete;
    Qwen4Model& operator=(const Qwen4Model&) = delete;

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 4);
    void reset_cache(int slot_id = 0);
    void reset_slot(int slot_id = 0) { reset_cache(slot_id); }

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

    void forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int32_t* h_out_tokens);
    void forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, std::vector<float>& h_logits_flat);

    void forward_batch_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                              int B, int32_t* h_out_tokens) {
        forward_batch_decode_greedy(h_tokens, h_slots, h_positions, B, h_out_tokens);
    }
    void forward_batch_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                              int B, std::vector<float>& h_logits_flat) {
        forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, h_logits_flat);
    }

    bool has_vision() const;
    int  vision_patch_size() const { return cfg.vision_patch_size; }
    int  vision_merge_size() const { return cfg.vision_spatial_merge_size; }
    bool ssd_cache_enabled() const { return ssd_cache.enabled(); }
    void fill_runtime_profile(RuntimeProfile& p) const;
    void fill_cold_moe_metrics(ColdMoeMetrics& cm) const;
    bool supports_ragged_prefill() const;
    int  max_dspark_slots() const;
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::Qwen4, !dflash2_dir.empty(), ngram_drafter_active());
    }
    int  effective_batch_draft_k(int batch_size, int requested_k, bool any_stochastic = false) const {
        return elastic_batch_draft_k(
            elastic_decode_policy(), batch_size, requested_k, any_stochastic, max_batch_tokens);
    }
    bool spec_verify_ready() const;
    bool ngram_drafter_active() const;
    // Cache hit (in-place, snapshot or SSD): the slot holds prompt tokens [0, n) it did not forward.
    // Returns true when the N-gram drafter took them and the request may speculate.
    bool spec_seed_history(int slot_id, const int32_t* tokens, int n);
    void set_think_tokens(int32_t t_id, int32_t te_id) { think_id = t_id; think_end_id = te_id; }
    bool nvme_ple_enabled() const;
    bool cold_moe_enabled() const;
    int  cold_moe_pool_slots() const;
    bool cold_depth_first_enabled() const;
    int  prefill_mega_chunk_size() const;
    void set_prefill_tail_remaining(int rem) { prefill_tail_remaining = rem > 0 ? rem : 0; }
    bool next_forward_is_prefill = false;
    void set_next_forward_is_prefill(bool pf) { next_forward_is_prefill = pf; }

    void clear_slot_vision(int slot_id);
    void prepare_slot_mrope(int slot_id, const std::vector<PreprocessedImage>& images,
                            const std::vector<int32_t>& prompt_ids, int32_t image_token_id);
    void prepare_slot_vision(int slot_id, const std::vector<PreprocessedImage>& images,
                             const std::vector<int32_t>& prompt_ids, int32_t image_token_id);
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks);
    void set_common_prefix_pages(int) {}
    void save_boundary_snapshot(int slot_id, int snap_id);
    void restore_boundary_snapshot(int slot_id, int snap_id);
    bool export_prefix_to_ssd(int slot_id, const std::vector<int64_t>& tokens,
                              int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id);
    bool import_prefix_from_ssd(const std::vector<int64_t>& prompt_tokens,
                                RadixPrefixCache& pcache, PrefixMatch& out_match);
    int dspark_swa_window() const { return !dflash2_dir.empty() ? 2048 : 0; }
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0);
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B);
    // N-gram drafter: number of drafts proposed for the anchor at `pos` (0 = miss, gated or inactive;
    // out_drafts is then untouched).
    int try_draft_tokens(int32_t anchor_tok, int pos, int k, int32_t* out_drafts, int slot_id = 0);
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                      const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B, int num_draft, int32_t* h_out_drafts,
                            const DFlash2SelectParams* h_sel_params = nullptr,
                            DraftTokenDist* h_out_q = nullptr);
    void forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id = 0);
    void forward_batch_verify_greedy(const int32_t* h_tokens, const int32_t* h_slots,
                                     const int32_t* h_positions, int B, int L, int32_t* h_out_tokens);
    void forward_batch_verify_greedy_ragged(const int32_t* h_tokens, const int32_t* h_slots,
                                            const int32_t* h_positions, const int32_t* h_lens,
                                            int B, int32_t* h_out_tokens);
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
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);
    void forward_batch_verify_sampled_ragged(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);
    void rollback_conv_states(int accepted_len, int slot_id = 0);
    void rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B);
    void forward_ragged_prefill_greedy(
        const int32_t* h_tokens, const int32_t* h_tok_slots, const int32_t* h_tok_pos,
        const int32_t* h_slots, const int32_t* h_offsets,
        int B, int total_T, int32_t* h_out_tokens,
        const float* temps = nullptr, const float* top_ps = nullptr,
        const int* top_ks = nullptr, std::mt19937* const* rngs = nullptr,
        const float* min_ps = nullptr);

    void reset_profile();
    void print_profile();
    void reset_loop_stats();
    void print_loop_stats() const;
    Qwen4LoopStats get_loop_stats() const;
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}
    void set_expert_pool(ExpertPoolClient* pool, int deadline_ms = kExpertPoolDefaultDeadlineMs);
    std::string expert_pool_quant_format() const;
    bool eval_routed_experts(
        int layer_idx, int T, int K,
        const uint16_t* act_bf16, const int32_t* ids, const float* weights,
        uint16_t* out_bf16);

private:
    std::unique_ptr<Impl> impl_;
};

} // namespace ink
