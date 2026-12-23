#pragma once
#include "elastic_decode.hpp"
#include "expert_pool.hpp"
#include "model_backend.hpp"
#include "models/nemochonk/config.hpp"
#include "ngram_suffix_drafter.hpp"
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ink {

struct NemoChonkMetalLinearView {
    bool is_fp8 = false;
    int rows = 0;
    int cols = 0;
    bool is_mxfp8() const { return is_fp8; }
};

struct NemoChonkMetalMtpView {
    bool loaded = false;
    bool has_3tap = false;
    int num_experts = 0;
    int draft_vocab = 0;
};

struct NemoChonkMetalDf2View {
    bool loaded = false;
    int block_size = 16;
    int swa_window = 0;
    int kv_cap = 0;
};

class NemoChonkModel : public ModelBackend {
public:
    NemoChonkConfig cfg;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    int cold_moe_pct = 0;
    bool auto_peer_cold_moe = false;
    std::vector<bool> peer_owned_layers;
    int expert_bank_layer_start = -1;
    int expert_bank_layer_end = -1;
    std::string moe_nvme_dir;
    std::string rank_cache_dir;
    bool fast_fp8 = false;
    bool draft_nvfp4 = false;
    bool spec_ngram = false;
    std::string eagle3_path;
    int mtp_draft_vocab = -1;
    bool use_cuda_graph = false;
    uint64_t cold_hits = 0;
    uint64_t cold_misses = 0;
    double model_load_s = 0.0;
    static constexpr int kMaxVerifyT = 16;

    NemoChonkMetalLinearView lm_head;
    NemoChonkMetalMtpView mtp;
    NemoChonkMetalDf2View df2;
    int max_chunk = 512;
    int max_packed_verify_rows = kMaxVerifyT;

    NemoChonkModel();
    ~NemoChonkModel() override;

    std::string arch_name() const override { return "nemochonk"; }
    void set_expert_pool(ExpertPoolClient* pool, int deadline_ms = kExpertPoolDefaultDeadlineMs);
    std::string expert_pool_quant_format() const;
    bool eval_routed_experts(
        int block_idx, int T, int K,
        const uint16_t* h_lat_bf16, const int32_t* h_ids, const float* h_wts,
        uint16_t* h_out_bf16);
    void load(const std::string& model_path, int max_seq = 32768, int max_chunk = 512, int n_slots = 1) override;
    void reset_cache(int slot_id = 0) override;
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}
    void abort_tp() {}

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
    int dspark_kv_capacity() const { return df2.loaded ? df2.kv_cap : 0; }
    int max_dspark_slots() const override { return (df2.loaded || mtp.loaded || spec_ngram) ? max_slots : 0; }
    bool supports_mtp_tap_ring() const { return mtp.loaded && !df2.loaded && dflash2_dir.empty() && tp_size == 1; }
    bool supports_heterogeneous_batch_verify() const { return mtp.loaded && !df2.loaded && dflash2_dir.empty() && tp_size == 1; }
    int max_packed_verify_tokens() const { return max_packed_verify_rows; }
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::NemoChonk, df2.loaded || !dflash2_dir.empty(), spec_ngram && !mtp.loaded && !df2.loaded);
    }
    int effective_batch_draft_k(int B, int requested_k, bool = false) const {
        if (requested_k <= 0 || B <= 0) return 0;
        if (df2.loaded || !dflash2_dir.empty()) {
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
        int32_t* h_verify_out, int32_t* h_next_drafts, float* h_next_probs = nullptr, int slot_id = 0) override;
    void rollback_conv_states(int accepted_len, int slot_id = 0) override;
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0) override;
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) override;
    int prefill_mega_chunk_size() const { return max_chunk; }
    int vision_patch_size() const { return 14; }
    int vision_merge_size() const { return 2; }
    void set_common_prefix_pages(int) {}
    void set_next_forward_is_prefill(bool) {}
    void set_prefill_tail_remaining(int) {}
    void spec_seed_history(int slot_id, const std::vector<int32_t>& toks);
    bool spec_seed_history(int slot_id, const int32_t* tokens, int n);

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
    void rollback_conv_states_batch(const int32_t* h_lens, const int32_t* h_slots, int B);
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
