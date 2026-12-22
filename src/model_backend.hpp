#pragma once
#include "runtime_profile.hpp"
#include "sampling.hpp"
#include "vision_preprocess.hpp"
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ink {

struct ColdMoeMetrics;
struct CacheStorageMetrics;

class ModelBackend {
public:
    int max_slots = 8;
    int max_seq_len = 32768;
    int max_batch_tokens = 2048;
    int max_blocks_per_seq = 0;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    bool prefix_cache_enabled = true;

    int draft_k = 0;
    std::string draft_vocab_file;
    std::string dflash2_dir;
    bool dflash2_tree = false;
    int dflash2_tree_size = 8;
    bool mtp_tree = false;
    int mtp_tree_size = 6;
    std::string dspark_path;
    std::string engram_path;
    int moe_group_thresh = 64;
    bool use_bf16_gemv = true;
    bool use_cuda_graph = true;
    bool profile_stages = false;
    bool reap_profile_enabled = false;
    std::string reap_profile_out;

    virtual ~ModelBackend() = default;
    virtual void fill_cold_moe_metrics(ColdMoeMetrics&) const {}
    virtual void fill_cache_storage_metrics(CacheStorageMetrics&) const {}

    virtual std::string arch_name() const = 0;

    virtual void load(const std::string& model_path, int max_seq = 32768, int max_chunk = 512, int n_slots = 8) = 0;
    virtual void reset_cache(int slot_id = 0) = 0;
    virtual bool has_vision() const { return false; }
    virtual DeepSeekVisionPreprocessSpec vision_preprocess_spec() const { return {}; }
    virtual void prepare_slot_vision(int slot_id, const std::vector<PreprocessedImage>& images,
                                     const std::vector<int32_t>& prompt_ids, int32_t image_token_id) {
        (void)slot_id; (void)images; (void)prompt_ids; (void)image_token_id;
    }
    virtual void clear_slot_vision(int slot_id) { (void)slot_id; }
    virtual void reset_dspark_cache(int slot_id = 0) { (void)slot_id; }
    virtual void save_prefill_snapshot(int slot_id) { (void)slot_id; }
    virtual void restore_prefill_snapshot(int slot_id) { (void)slot_id; }
    virtual void save_boundary_snapshot(int slot_id, int snap_id) {
        (void)slot_id;
        (void)snap_id;
    }
    virtual void restore_boundary_snapshot(int slot_id, int snap_id) {
        (void)slot_id;
        (void)snap_id;
    }
    virtual void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
        (void)slot_id;
        (void)blocks;
        (void)num_blocks;
    }

    virtual int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) = 0;
    virtual int exact_decoder_suffix_min_rows() const { return 0; }
    virtual void set_prefill_decoder_suffix(bool encoder_only, int suffix_origin) {
        (void)encoder_only;
        (void)suffix_origin;
    }

    virtual void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens) = 0;

    virtual bool forward_batch_prefill_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int n_reqs, int32_t* h_out_tokens) {
        (void)h_tokens; (void)h_slots; (void)h_positions; (void)h_lens; (void)n_reqs; (void)h_out_tokens;
        return false;
    }

    virtual void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
        (void)h_tokens;
        (void)T;
        (void)start_pos;
        (void)h_out_tokens;
    }

    virtual void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, int32_t* h_out_tokens) {
        (void)h_tokens;
        (void)h_slots;
        (void)h_positions;
        (void)B;
        (void)L;
        (void)h_out_tokens;
    }

    virtual void rollback_conv_states(int accepted_len, int slot_id = 0) {
        (void)accepted_len;
        (void)slot_id;
    }

    virtual void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0) {
        (void)count;
        (void)start_pos;
        (void)slot_id;
        (void)aux_tok_offset;
    }

    virtual void commit_dspark_context_batch(const int32_t* h_counts, const int32_t* h_start_pos,
                                             const int32_t* h_slots, const int32_t* h_aux_offsets, int B) {
        for (int b = 0; b < B; ++b) {
            if (h_counts[b] > 0) {
                commit_dspark_context(h_counts[b], h_start_pos[b], h_slots[b], h_aux_offsets[b]);
            }
        }
    }

    virtual int max_dspark_slots() const { return 0; }
    virtual int max_batch_verify_tokens() const { return 8; }
    virtual bool has_dspark_confidence() const { return false; }
    virtual bool is_router_pruned() const { return false; }
    virtual bool supports_reap_profile() const { return false; }
    virtual std::string dump_reap_profile_tsv(bool reset = false) {
        (void)reset;
        return {};
    }
    struct SlotPrefixCacheInfo {
        bool enabled = false;
        int kv_ring_cap = 0;
        int sliding_window = 0;
        int comp_ratio_align = 1;
        int dspark_swa = 0;
    };
    virtual SlotPrefixCacheInfo slot_prefix_cache_info() const { return {}; }
    virtual bool in_place_prefix_cache() const { return false; }
    virtual bool supports_slot_state_spill() const { return false; }
    virtual uint64_t slot_state_fingerprint() const { return 0; }
    virtual RuntimeProfile runtime_profile() const { return {}; }
    virtual bool export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) {
        (void)slot_id;
        (void)valid_len;
        (void)out;
        return false;
    }
    virtual bool import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) {
        (void)slot_id;
        (void)valid_len;
        (void)in;
        return false;
    }

    virtual void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0) {
        (void)anchor_tok;
        (void)anchor_pos;
        (void)num_draft;
        (void)h_out_drafts;
        (void)slot_id;
    }

    virtual void draft_tokens_batch(const int32_t* anchor_toks, const int32_t* anchor_pos,
                                    const int32_t* slots, int S, int num_draft, int32_t* h_out_drafts) {
        for (int s = 0; s < S; ++s) {
            draft_tokens(anchor_toks[s], anchor_pos[s], num_draft, h_out_drafts + s * num_draft, slots[s]);
        }
    }

    virtual void draft_tokens_batch_with_conf(const int32_t* anchor_toks, const int32_t* anchor_pos,
                                              const int32_t* slots, int S, int num_draft,
                                              int32_t* h_out_drafts, float* h_out_probs) {
        draft_tokens_batch(anchor_toks, anchor_pos, slots, S, num_draft, h_out_drafts);
        if (h_out_probs) {
            for (int i = 0; i < S * num_draft; ++i) h_out_probs[i] = 0.5f;
        }
    }

    virtual void forward_batch_verify_ragged_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, int32_t* h_out_tokens) {
        int off = 0;
        for (int b = 0; b < B; ++b) {
            int L = h_lens[b];
            forward_batch_verify_greedy(h_tokens + off, h_slots + b, h_positions + b, 1, L, h_out_tokens + off);
            off += L;
        }
    }

    virtual int draft_tokens_adaptive(int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* h_out_drafts, int slot_id = 0) {
        draft_tokens(anchor_tok, anchor_pos, max_draft, h_out_drafts, slot_id);
        return max_draft;
    }
    virtual int select_draft_k_from_probs(const float* probs, int B, int slot_id = 0, int seq_pos = 0) {
        (void)probs; (void)slot_id; (void)seq_pos;
        return B;
    }
    virtual bool forward_verify_commit_draft(const int32_t* h_verify_in, int T, int start_pos, int next_B,
                                             int32_t* h_verify_out, int32_t* h_next_drafts,
                                             float* h_next_probs, int slot_id = 0) {
        (void)h_verify_in; (void)T; (void)start_pos; (void)next_B;
        (void)h_verify_out; (void)h_next_drafts; (void)h_next_probs; (void)slot_id;
        return false;
    }
    virtual bool forward_verify_commit_draft_sampled(
        const int32_t* h_verify_in, int T, int start_pos, int next_B,
        float temp, float top_p, int top_k, uint64_t step_seed,
        const DraftTokenDist* h_init_q,
        SpecVerifyResult* h_verify_out, int32_t* h_next_drafts,
        int slot_id = 0) {
        (void)h_verify_in; (void)T; (void)start_pos; (void)next_B;
        (void)temp; (void)top_p; (void)top_k; (void)step_seed;
        (void)h_init_q; (void)h_verify_out; (void)h_next_drafts; (void)slot_id;
        return false;
    }
    virtual bool forward_batch_verify_ragged_commit_draft(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, int next_L,
        int32_t* h_verify_out, int32_t* h_next_drafts, float* h_next_probs) {
        (void)h_tokens; (void)h_slots; (void)h_positions; (void)h_lens;
        (void)B; (void)next_L; (void)h_verify_out; (void)h_next_drafts; (void)h_next_probs;
        return false;
    }
    struct DraftTreePlan {
        int k_main = 0;
        int len_sib[2] = {0, 0};
        int total_rows = 1;
        int32_t tokens[8] = {};
        int32_t pos[8] = {};
        uint8_t mask[8] = {};
        int32_t parent_row[8] = {};
        int sib_off[2] = {0, 0};
        int sib_depth[2] = {0, 0};
    };
    virtual bool supports_dspark_tree() const { return false; }
    virtual void draft_tokens_tree_candidates(int32_t anchor_tok, int anchor_pos, int B,
                                              int32_t* h_main_drafts, float* h_main_probs,
                                              int32_t h_sib_drafts[3][3], float h_sib_probs[5],
                                              int slot_id = 0) {
        draft_tokens(anchor_tok, anchor_pos, B, h_main_drafts, slot_id);
        for (int j = 0; j < B; ++j) h_main_probs[j] = 0.5f;
        for (int s = 0; s < 3; ++s) for (int j = 0; j < 3; ++j) h_sib_drafts[s][j] = 0;
        h_sib_probs[0] = 1.0f; h_sib_probs[1] = 0.0f; h_sib_probs[2] = 0.0f;
        h_sib_probs[3] = 1.0f; h_sib_probs[4] = 0.0f;
    }
    virtual DraftTreePlan select_draft_tree(int32_t anchor_tok, int anchor_pos,
                                            const int32_t* main_drafts, const float* main_probs, int B,
                                            const int32_t sib_drafts[3][3], const float sib_probs[5],
                                            int max_emit, int slot_id = 0) {
        (void)sib_drafts; (void)sib_probs;
        DraftTreePlan plan{};
        int k = std::min(select_draft_k_from_probs(main_probs, B, slot_id), std::max(0, max_emit - 1));
        plan.k_main = k;
        plan.total_rows = 1 + k;
        plan.tokens[0] = anchor_tok; plan.pos[0] = anchor_pos; plan.mask[0] = 1u; plan.parent_row[0] = -1;
        for (int j = 0; j < k; ++j) {
            plan.tokens[j + 1] = main_drafts[j];
            plan.pos[j + 1] = anchor_pos + j + 1;
            plan.mask[j + 1] = (uint8_t)((1u << (j + 2)) - 1u);
            plan.parent_row[j + 1] = j;
        }
        return plan;
    }
    virtual bool forward_verify_tree_commit_draft(const DraftTreePlan& tree, int start_pos, int next_B,
                                                  int32_t* h_verify_out, int32_t* h_next_drafts,
                                                  float* h_next_probs, int32_t h_next_sib_drafts[3][3],
                                                  float h_next_sib_probs[5], int slot_id = 0) {
        (void)tree; (void)start_pos; (void)next_B; (void)h_verify_out;
        (void)h_next_drafts; (void)h_next_probs; (void)h_next_sib_drafts; (void)h_next_sib_probs; (void)slot_id;
        return false;
    }
    virtual void compact_tree_kv_and_commit_dspark(int slot_id, int anchor_pos, int src_off, int acc_len, int dst_off = 1) {
        (void)slot_id; (void)anchor_pos; (void)src_off; (void)acc_len; (void)dst_off;
    }
    virtual bool supports_dflash2_tree() const { return false; }
    virtual bool supports_mtp_tree() const { return false; }
    virtual bool supports_mtp_sampled_draft() const { return false; }
    virtual int draft_mtp_tree(int32_t anchor_tok, int anchor_pos, int tree_size,
                               DFlash2TreeResult* h_out_tree, int slot_id = 0,
                               const DFlash2SelectParams* sel_params = nullptr) {
        (void)anchor_tok; (void)anchor_pos; (void)tree_size;
        (void)h_out_tree; (void)slot_id; (void)sel_params;
        return 0;
    }
    virtual void commit_mtp_tree_path(const int32_t* path_nodes, int emitted, int anchor_pos, int slot_id = 0) {
        commit_dflash2_tree_path(path_nodes, emitted, anchor_pos, slot_id);
    }
    virtual int draft_dflash2_tree(int32_t anchor_tok, int anchor_pos, int num_draft, int tree_size,
                                   DFlash2TreeResult* h_out_tree, int slot_id = 0,
                                   const DFlash2SelectParams* sel_params = nullptr) {
        (void)anchor_tok; (void)anchor_pos; (void)num_draft; (void)tree_size;
        (void)h_out_tree; (void)slot_id; (void)sel_params;
        return 0;
    }
    virtual void forward_verify_tree_greedy(const DFlash2TreeResult& tree, int start_pos,
                                            int32_t* h_out_argmax, int slot_id = 0) {
        (void)tree; (void)start_pos; (void)h_out_argmax; (void)slot_id;
    }
    virtual SpecTreeVerifyResult forward_verify_tree_sampled(
        const DFlash2TreeResult& tree, int start_pos, float temperature, float top_p,
        std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
        int top_k = 0, float min_p = 0.0f, const DryRepetitionTracker* dry_tracker = nullptr, int slot_id = 0) {
        (void)tree; (void)start_pos; (void)temperature; (void)top_p;
        (void)rng; (void)think_tracker; (void)top_k; (void)min_p; (void)dry_tracker; (void)slot_id;
        return {};
    }
    virtual void commit_dflash2_tree_path(const int32_t* path_nodes, int emitted, int anchor_pos, int slot_id = 0) {
        (void)path_nodes; (void)emitted; (void)anchor_pos; (void)slot_id;
    }
    virtual float calibrate_dspark_prob(int pos_idx, float raw_p) const {
        (void)pos_idx;
        return raw_p;
    }
    virtual void record_dspark_feedback(const float* probs, int drafted, int accepted, int slot_id = 0,
                                        double round_ms = 0.0, int batch_size = 1, int total_rows = 0,
                                        int seq_pos = 0, bool update_latency_ewma = true) {
        (void)probs; (void)drafted; (void)accepted; (void)slot_id; (void)round_ms;
        (void)batch_size; (void)total_rows; (void)seq_pos; (void)update_latency_ewma;
    }
    virtual double estimate_dspark_round_ms(int batch_size, int total_rows, int seq_pos, double prior_ms) const {
        (void)batch_size; (void)total_rows; (void)seq_pos;
        return prior_ms;
    }

    virtual void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) = 0;

    virtual bool supports_tail_sampling() const { return false; }

    virtual int32_t forward_and_sample(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, int top_k, float min_p,
        std::mt19937& rng, int slot_id = 0) {
        std::vector<float> logits;
        forward_logits(h_tokens, T, start_pos, logits, slot_id);
        return sample_token(logits, temp, top_p, rng, 0.0f, -1, 0.0f, top_k, min_p);
    }

    virtual bool supports_sampled_verify() const { return false; }

    virtual void draft_tokens_sampled(
        int32_t anchor_tok, int anchor_pos, int num_draft,
        float temp, float top_p, std::mt19937& rng,
        int32_t* h_out_drafts, DraftTokenDist* h_out_q = nullptr,
        float* h_out_probs = nullptr, int slot_id = 0, int top_k = 0) {
        (void)temp; (void)top_p; (void)rng; (void)top_k;
        draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
        if (h_out_q) {
            for (int i = 0; i < num_draft; ++i) {
                h_out_q[i].count = 1;
                h_out_q[i].probs[0] = 1.0f;
                h_out_q[i].ids[0] = h_out_drafts[i];
                h_out_q[i].pre_conf = 0.5f;
            }
        }
        if (h_out_probs) {
            for (int i = 0; i < num_draft; ++i) h_out_probs[i] = 0.5f;
        }
    }

    virtual void draft_tokens_batch_sampled(
        const int32_t* anchor_toks, const int32_t* anchor_pos,
        const int32_t* slots, int S, int num_draft,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        int32_t* h_out_drafts, DraftTokenDist* h_out_q = nullptr,
        float* h_out_probs = nullptr, const int* top_ks = nullptr) {
        for (int s = 0; s < S; ++s) {
            draft_tokens_sampled(
                anchor_toks[s], anchor_pos[s], num_draft,
                temps ? temps[s] : 0.0f, top_ps ? top_ps[s] : 1.0f, *rngs[s],
                h_out_drafts + s * num_draft,
                h_out_q ? (h_out_q + s * num_draft) : nullptr,
                h_out_probs ? (h_out_probs + s * num_draft) : nullptr,
                slots[s], top_ks ? top_ks[s] : 0);
        }
    }

    virtual SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        int slot_id = 0, int top_k = 0) {
        (void)draft_dists;
        SpecVerifyResult res{};
        if (T <= 0) return res;
        std::vector<float> logits;
        if (T == 1) {
            forward_logits(h_tokens, 1, start_pos, logits, slot_id);
            res.next_token = (temp > 0.0f) ? sample_token(logits, temp, top_p, rng, 0.0f, -1, 0.0f, top_k) : argmax_token(logits.data(), (int)logits.size());
            return res;
        }
        for (int i = 0; i < T - 1; ++i) {
            forward_logits(h_tokens + i, 1, start_pos + i, logits, slot_id);
            int32_t tok = (temp > 0.0f) ? sample_token(logits, temp, top_p, rng, 0.0f, -1, 0.0f, top_k) : argmax_token(logits.data(), (int)logits.size());
            if (tok == h_tokens[i + 1]) {
                ++res.accepted;
            } else {
                res.next_token = tok;
                return res;
            }
        }
        forward_logits(h_tokens + T - 1, 1, start_pos + T - 1, logits, slot_id);
        res.next_token = (temp > 0.0f) ? sample_token(logits, temp, top_p, rng, 0.0f, -1, 0.0f, top_k) : argmax_token(logits.data(), (int)logits.size());
        return res;
    }

    virtual void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
        SpecVerifyResult* h_out_results, const int* top_ks = nullptr) {
        for (int b = 0; b < B; ++b) {
            h_out_results[b] = forward_verify_sampled(
                h_tokens + b * L, L, h_positions[b],
                temps ? temps[b] : 0.0f, top_ps ? top_ps[b] : 1.0f, *rngs[b],
                draft_dists ? draft_dists[b] : nullptr, h_slots[b],
                top_ks ? top_ks[b] : 0);
        }
    }

    virtual void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, const float* temps, const float* top_ps, std::mt19937* const* rngs,
        int32_t* h_out_tokens, const int* top_ks = nullptr) {
        std::vector<float> logits;
        for (int b = 0; b < B; ++b) {
            forward_logits(h_tokens + b, 1, h_positions[b], logits, h_slots[b]);
            float t = temps ? temps[b] : 0.0f;
            float p = top_ps ? top_ps[b] : 1.0f;
            int k = top_ks ? top_ks[b] : 0;
            h_out_tokens[b] = (t > 0.0f) ? sample_token(logits, t, p, *rngs[b], 0.0f, -1, 0.0f, k)
                                         : argmax_token(logits.data(), (int)logits.size());
        }
    }

    virtual void reset_profile() {}
    virtual void print_profile() const {}
    virtual void enable_imatrix_capture(bool enable) { (void)enable; }
    virtual void save_imatrix(const std::string& path) const { (void)path; }
};

}
