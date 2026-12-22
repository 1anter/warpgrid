#pragma once
#include "../cache_reclaim.hpp"
#include "../deepseek_config.hpp"
#include "../ds_cold_moe.hpp"
#include "../engram.hpp"
#include "../expert_pool.hpp"
#include "../gguf.hpp"
#include "../model_backend.hpp"
#include "../tokenizer.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink {

struct DeepSeekV41Model : public ModelBackend {
    DeepSeekConfig cfg;
    GgufFile gguf;
    EngramTable engram;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    std::vector<bool> peer_owned_layers;
    std::string rank_cache_dir;
    DsColdMoeConfig cold_moe;
    CacheRetentionConfig cache_retention;
    float router_top_p = 1.0f;
    int router_min_k = 0;
    bool disable_vision = false;
    double kv_budget_gb = 0.0;
    int dspark_conf_mode = -1;

    DeepSeekV41Model();
    ~DeepSeekV41Model() override;
    DeepSeekV41Model(const DeepSeekV41Model&) = delete;
    DeepSeekV41Model& operator=(const DeepSeekV41Model&) = delete;

    std::string arch_name() const override { return cfg.arch; }

    void load(const std::string& model_path, int max_seq = 32768, int max_chunk = 512, int n_slots = 1) override;
    void run_tp_worker();
    void load_tokenizer(Tokenizer& tok) const;
    void reset_cache(int slot_id = 0) override;
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) override;
    void save_boundary_snapshot(int slot_id, int snap_id) override;
    void restore_boundary_snapshot(int slot_id, int snap_id) override;
    bool has_vision() const override;
    DeepSeekVisionPreprocessSpec vision_preprocess_spec() const override;
    void prepare_slot_vision(int slot_id, const std::vector<PreprocessedImage>& images,
                             const std::vector<int32_t>& prompt_ids, int32_t image_token_id) override;
    void clear_slot_vision(int slot_id) override;
    void reset_dspark_cache(int slot_id = 0) override;
    SlotPrefixCacheInfo slot_prefix_cache_info() const override;
    bool supports_slot_state_spill() const override;
    uint64_t slot_state_fingerprint() const override;
    void fill_cold_moe_metrics(ColdMoeMetrics& cm) const override;
    void fill_cache_storage_metrics(CacheStorageMetrics& cs) const override;
    RuntimeProfile runtime_profile() const override;
    bool export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) override;
    bool import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) override;
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) override;
    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) override;
    int exact_decoder_suffix_min_rows() const override;
    void set_prefill_decoder_suffix(bool encoder_only, int suffix_origin) override;
    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) override;
    void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, int32_t* h_out_tokens) override;
    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens) override;
    bool forward_batch_prefill_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int n_reqs, int32_t* h_out_tokens) override;
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0) override;
    void commit_dspark_context_batch(const int32_t* h_counts, const int32_t* h_start_pos,
                                     const int32_t* h_slots, const int32_t* h_aux_offsets, int B) override;
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0) override;
    void draft_tokens_with_conf(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, float* h_out_probs, int slot_id = 0);
    int draft_tokens_adaptive(int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* h_out_drafts, int slot_id = 0) override;
    int select_draft_k_from_probs(const float* probs, int B, int slot_id = 0, int seq_pos = 0) override;
    bool forward_verify_commit_draft(const int32_t* h_verify_in, int T, int start_pos, int next_B,
                                     int32_t* h_verify_out, int32_t* h_next_drafts,
                                     float* h_next_probs, int slot_id = 0) override;
    bool forward_verify_commit_draft_sampled(
        const int32_t* h_verify_in, int T, int start_pos, int next_B,
        float temp, float top_p, int top_k, uint64_t step_seed,
        const DraftTokenDist* h_init_q,
        SpecVerifyResult* h_verify_out, int32_t* h_next_drafts,
        int slot_id = 0) override;
    bool supports_dspark_tree() const override;
    void draft_tokens_tree_candidates(int32_t anchor_tok, int anchor_pos, int B,
                                      int32_t* h_main_drafts, float* h_main_probs,
                                      int32_t h_sib_drafts[3][3], float h_sib_probs[5],
                                      int slot_id = 0) override;
    DraftTreePlan select_draft_tree(int32_t anchor_tok, int anchor_pos,
                                    const int32_t* main_drafts, const float* main_probs, int B,
                                    const int32_t sib_drafts[3][3], const float sib_probs[5],
                                    int max_emit, int slot_id = 0) override;
    bool forward_verify_tree_commit_draft(const DraftTreePlan& tree, int start_pos, int next_B,
                                          int32_t* h_verify_out, int32_t* h_next_drafts,
                                          float* h_next_probs, int32_t h_next_sib_drafts[3][3],
                                          float h_next_sib_probs[5], int slot_id = 0) override;
    void compact_tree_kv_and_commit_dspark(int slot_id, int anchor_pos, int src_off, int acc_len, int dst_off = 1) override;
    float calibrate_dspark_prob(int pos_idx, float raw_p) const override;
    void record_dspark_feedback(const float* probs, int drafted, int accepted, int slot_id = 0,
                                double round_ms = 0.0, int batch_size = 1, int total_rows = 0,
                                int seq_pos = 0, bool update_latency_ewma = true) override;
    double estimate_dspark_round_ms(int batch_size, int total_rows, int seq_pos, double prior_ms) const override;
    void draft_tokens_batch(const int32_t* anchor_toks, const int32_t* anchor_pos,
                            const int32_t* slots, int S, int num_draft, int32_t* h_out_drafts) override;
    void draft_tokens_batch_with_conf(const int32_t* anchor_toks, const int32_t* anchor_pos,
                                      const int32_t* slots, int S, int num_draft,
                                      int32_t* h_out_drafts, float* h_out_probs) override;
    void forward_batch_verify_ragged_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, int32_t* h_out_tokens) override;
    bool forward_batch_verify_ragged_commit_draft(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, int next_L,
        int32_t* h_verify_out, int32_t* h_next_drafts, float* h_next_probs) override;
    bool supports_sampled_verify() const override { return true; }
    void draft_tokens_sampled(
        int32_t anchor_tok, int anchor_pos, int num_draft,
        float temp, float top_p, std::mt19937& rng,
        int32_t* h_out_drafts, DraftTokenDist* h_out_q = nullptr,
        float* h_out_probs = nullptr, int slot_id = 0, int top_k = 0) override;
    void draft_tokens_batch_sampled(
        const int32_t* anchor_toks, const int32_t* anchor_pos,
        const int32_t* slots, int S, int num_draft,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        int32_t* h_out_drafts, DraftTokenDist* h_out_q = nullptr,
        float* h_out_probs = nullptr, const int* top_ks = nullptr) override;
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        int slot_id = 0, int top_k = 0) override;
    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
        SpecVerifyResult* h_out_results, const int* top_ks = nullptr) override;
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, const float* temps, const float* top_ps, std::mt19937* const* rngs,
        int32_t* h_out_tokens, const int* top_ks = nullptr) override;
    int max_dspark_slots() const override;
    int max_batch_verify_tokens() const override { return 32; }
    bool has_dspark_confidence() const override;
    bool is_router_pruned() const override { return router_top_p < 1.0f; }
    void reset_profile() override;
    void print_profile() const override;
    void enable_imatrix_capture(bool enable) override;
    void save_imatrix(const std::string& path) const override;
    void set_expert_pool(ExpertPoolClient* pool, int deadline_ms = kExpertPoolDefaultDeadlineMs);
    std::string expert_pool_quant_format() const;
    bool eval_routed_experts(
        int layer_idx, int T, int K,
        const uint16_t* act_bf16, const int32_t* ids, const float* weights,
        uint16_t* out_bf16);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
