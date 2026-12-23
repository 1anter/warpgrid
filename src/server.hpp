#pragma once
#include "elastic_decode.hpp"
#include "http_server_common.hpp"
#include "json_schema_grammar.hpp"
#include "loop_guard.hpp"
#include "prefill_scout.hpp"
#include "prefix_cache.hpp"
#include "models/ergo/hicache.hpp"
#include "sampling.hpp"
#include "vision_preprocess.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace ink {

template <typename> struct member_fn_owner;
template <typename C, typename R, typename... A>
struct member_fn_owner<R (C::*)(A...)> { using type = C; };

template <typename M>
inline int try_draft_tokens_compat(M& model, int32_t anchor, int pos, int k, int32_t* out_drafts, int slot_id) {
    if constexpr (requires { model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id); }) {
        // If a subclass (e.g. a test double inheriting GenericTransformerModel) shadows draft_tokens()
        // without shadowing try_draft_tokens(), respect its draft_tokens() override.
        if constexpr (requires { &M::draft_tokens; &M::try_draft_tokens; }) {
            if constexpr (std::is_same_v<typename member_fn_owner<decltype(&M::draft_tokens)>::type,
                                         typename member_fn_owner<decltype(&M::try_draft_tokens)>::type>) {
                return model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id);
            } else {
                model.draft_tokens(anchor, pos, k, out_drafts, slot_id);
                return k;
            }
        } else {
            return model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id);
        }
    } else {
        model.draft_tokens(anchor, pos, k, out_drafts, slot_id);
        return k;
    }
}

template <typename M>
inline bool try_forward_verify_commit_draft_compat(
    M& model, const int32_t* h_verify_in, int T, int start_pos, int next_B,
    int32_t* h_verify_out, int32_t* h_next_drafts, float* h_next_probs, int slot_id) {
    if constexpr (requires {
        model.forward_verify_commit_draft(
            h_verify_in, T, start_pos, next_B, h_verify_out, h_next_drafts, h_next_probs, slot_id);
    }) {
        return model.forward_verify_commit_draft(
            h_verify_in, T, start_pos, next_B, h_verify_out, h_next_drafts, h_next_probs, slot_id);
    } else {
        (void)model; (void)h_verify_in; (void)T; (void)start_pos; (void)next_B;
        (void)h_verify_out; (void)h_next_drafts; (void)h_next_probs; (void)slot_id;
        return false;
    }
}

template <typename M>
inline bool supports_mtp_tap_ring_compat(const M& model) {
    if constexpr (requires { { model.supports_mtp_tap_ring() } -> std::convertible_to<bool>; }) {
        return model.supports_mtp_tap_ring();
    } else {
        (void)model;
        return false;
    }
}

template <typename M>
inline bool supports_heterogeneous_batch_verify_compat(const M& model) {
    if constexpr (requires { { model.supports_heterogeneous_batch_verify() } -> std::convertible_to<bool>; }) {
        return model.supports_heterogeneous_batch_verify();
    } else {
        (void)model;
        return false;
    }
}

template <typename M>
inline int max_packed_verify_tokens_compat(const M& model) {
    if constexpr (requires { { model.max_packed_verify_tokens() } -> std::convertible_to<int>; }) {
        return model.max_packed_verify_tokens();
    } else {
        (void)model;
        return kSampledVerifyMaxRows;
    }
}

template <typename M>
inline ElasticDecodePolicy elastic_decode_policy_compat(const M& model) {
    if constexpr (requires { { model.elastic_decode_policy() } -> std::convertible_to<ElasticDecodePolicy>; }) {
        return model.elastic_decode_policy();
    } else {
        return elastic_policy_for(ElasticModelFamily::GenericGguf, !model.dflash2_dir.empty());
    }
}

template <typename ModelT>
class OpenAIServer : public HttpServerBase {
    ModelT& model_;
    Tokenizer& tok_;
    PrefillScout prefill_scout_;
    float default_temp_ = kDefaultTemperature;
    float default_top_p_ = kDefaultTopP;
    int default_top_k_ = kDefaultTopK;
    float default_min_p_ = kDefaultMinP;
    float default_dry_multiplier_ = kDefaultDryMultiplier;
    float default_dry_base_ = kDefaultDryBase;
    int default_dry_allowed_length_ = kDefaultDryAllowedLength;
    int default_dry_penalty_last_n_ = kDefaultDryPenaltyLastN;
    int default_thinking_budget_ = 0;
    int default_reserve_answer_tokens_ = 0;
    bool verbose_ = false;
    bool loop_stop_ = true;
    LoopAction loop_action_ = LoopAction::Stop;
    bool loop_nudge_ = false;
    int loop_tool_threshold_ = 3;
    std::vector<uint8_t> dry_breaker_table_;
    mutable std::once_flag json_vocab_once_;
    JsonSchemaVocabIndex json_vocab_index_;

    struct RequestState : public RequestChannel {
        uint64_t req_id = 0;
        std::vector<int32_t> prompt_ids;
        std::vector<int64_t> cache_keys;
        std::vector<PreprocessedImage> images;
        int max_tokens = 512;
        float temperature = kDefaultTemperature;
        float top_p = kDefaultTopP;
        int top_k = kDefaultTopK;
        float min_p = kDefaultMinP;
        uint32_t seed = 42;
        std::mt19937 rng{42};
        ThinkingBudgetTracker think_tracker;
        DryRepetitionTracker dry_tracker;
        std::unique_ptr<JsonSchemaMatcher> grammar;
        bool grammar_active() const { return grammar && grammar->is_active(); }
        bool grammar_constraining() const { return grammar && grammar->is_constraining(); }
        std::chrono::steady_clock::time_point t_start{};
        uint64_t start_unix_ns = 0;

        // Runtime state owned by GPU worker
        int slot_id = -1;
        std::atomic<int> assigned_slot{-1};
        int pos = 0;
        int cached_tokens = 0;
        int32_t hit_snap_id = -1;
        bool in_place_hit = false;
        int shared_checkpoint_pos = 0;
        int system_checkpoint_pos = 0;
        bool prefill_initialized = false;
        bool prefill_done = false;
        bool can_commit_ds = false;
        int cp_shared = 0;
        int decoder_suffix_origin = 0;
        std::vector<int> cp_positions;
        size_t cp_idx = 0;
        int generated = 0;
        int32_t last_tok = 0;
        bool dspark_ready = false;
        int dyn_k = 5;
        bool chain_draft_valid = false;
        int32_t chain_draft_anchor = 0;
        int32_t chain_draft_pos = -1;
        int chain_draft_k = 0;
        int32_t chain_drafts[kMaxDraftTokens] = {};
        std::atomic<int> spec_steps{0};
        std::atomic<int> spec_drafted{0};
        std::atomic<int> spec_accepted{0};
        std::atomic<bool> used_dflash2{false};
        DFlash2BypassGuard df2_bypass_guard;
        ElasticDecodeController elastic_ctrl;
    };

    struct ReapDumpRequest {
        bool reset = false;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::string tsv;
        std::string error;
    };

    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<std::shared_ptr<RequestState>> pending_;
    std::deque<std::shared_ptr<ReapDumpRequest>> pending_reap_;
    std::atomic<bool> stop_worker_{false};
    std::thread worker_;

    void drain_pending_reap_requests(const std::string& reason) {
        std::deque<std::shared_ptr<ReapDumpRequest>> drained;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            drained.swap(pending_reap_);
        }
        for (auto& rr : drained) {
            std::lock_guard<std::mutex> rlk(rr->mu);
            rr->error = reason;
            rr->done = true;
            rr->cv.notify_all();
        }
    }

    void worker_loop() {
        std::vector<std::shared_ptr<RequestState>> active;
        std::shared_ptr<RequestState> admitting_req;
        run_worker_with_boundary([&]() {
        int max_slots = model_.max_slots;
        const bool use_inplace_cache = (model_.num_snapshots == 0);
        int inplace_max_trunc = 0;
        if constexpr (requires { model_.inplace_prefix_max_truncate(); }) {
            inplace_max_trunc = model_.inplace_prefix_max_truncate();
        }
        std::vector<bool> slot_used(max_slots, false);
        std::vector<bool> slot_dspark_valid(max_slots, false);
        std::vector<int> slot_dspark_start(max_slots, -1);
        std::vector<int> slot_dspark_written(max_slots, 0);
        std::vector<bool> snap_dspark_valid(std::max(0, model_.num_snapshots), false);
        std::vector<int> snap_dspark_pos(std::max(0, model_.num_snapshots), 0);
        std::vector<std::vector<int32_t>> slot_blocks(max_slots);
        std::vector<std::vector<int64_t>> slot_inplace_toks(max_slots);
        std::vector<int> slot_inplace_hwm(max_slots, 0);
        std::vector<int> slot_inplace_min_swa(max_slots, 0);
        RadixPrefixCache prefix_cache;
        prefix_cache.init(model_.num_kv_blocks, model_.num_snapshots);
        metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                 prefix_cache.total_blocks());
        std::vector<float> logits;
        std::vector<float> verify_logits;

        auto ensure_blocks = [&](int sid, int end_pos) -> bool {
            int needed = (end_pos + kKvBlockSize - 1) / kKvBlockSize;
            if ((int)slot_blocks[sid].size() >= needed) return true;
            auto evict_idle_inplace_slot = [&]() -> bool {
                if (!use_inplace_cache) return false;
                int victim = -1;
                size_t victim_len = std::numeric_limits<size_t>::max();
                for (int s = 0; s < max_slots; ++s) {
                    if (s == sid || slot_used[s] || slot_blocks[s].empty()) continue;
                    if (slot_inplace_toks[s].size() < victim_len) {
                        victim_len = slot_inplace_toks[s].size();
                        victim = s;
                    }
                }
                if (victim < 0) return false;
                prefix_cache.release_slot_blocks(slot_blocks[victim]);
                slot_inplace_toks[victim].clear();
                slot_inplace_hwm[victim] = 0;
                slot_inplace_min_swa[victim] = 0;
                slot_dspark_valid[victim] = false;
                slot_dspark_start[victim] = -1;
                slot_dspark_written[victim] = 0;
                return true;
            };
            while ((int)slot_blocks[sid].size() < needed) {
                int32_t blk = prefix_cache.alloc_block();
                while (blk < 0 && evict_idle_inplace_slot()) {
                    blk = prefix_cache.alloc_block();
                }
                if (blk < 0) {
                    metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                             prefix_cache.total_blocks());
                    return false;
                }
                slot_blocks[sid].push_back(blk);
            }
            model_.set_slot_block_table(sid, slot_blocks[sid].data(), (int)slot_blocks[sid].size());
            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                     prefix_cache.total_blocks());
            return true;
        };

        auto ensure_elastic_ctrl = [&](const std::shared_ptr<RequestState>& r) {
            if (!r->elastic_ctrl.configured()) {
                r->elastic_ctrl.configure(model_.draft_k, elastic_decode_policy_compat(model_));
                r->dyn_k = r->elastic_ctrl.current_solo_k();
            }
        };

        auto publish_slot = [&](const std::shared_ptr<RequestState>& r, bool spec_active = false) {
            r->assigned_slot.store(r->slot_id, std::memory_order_release);
            SlotTelemetry st;
            st.slot_id = r->slot_id;
            st.req_id = r->req_id;
            st.active = true;
            st.pos = r->pos;
            st.cached_tokens = r->cached_tokens;
            st.generated = r->generated;
            st.dflash2_active = spec_active && r->dspark_ready && !model_.dflash2_dir.empty();
            st.elastic_mode = elastic_decode_mode_name(r->elastic_ctrl.last_mode());
            st.elastic_k = r->elastic_ctrl.last_planned_k();
            st.temperature = r->temperature;
            metrics_.update_slot(st);
            metrics_.update_cold_moe_metrics(collect_cold_moe_metrics(model_));
        };
        auto release_slot = [&](int sid, bool keep_inplace = true) {
            if (!(use_inplace_cache && keep_inplace && !slot_inplace_toks[sid].empty())) {
                prefix_cache.release_slot_blocks(slot_blocks[sid]);
                slot_inplace_toks[sid].clear();
                slot_inplace_hwm[sid] = 0;
                slot_inplace_min_swa[sid] = 0;
                slot_dspark_valid[sid] = false;
                slot_dspark_start[sid] = -1;
                slot_dspark_written[sid] = 0;
            } else {
                slot_inplace_hwm[sid] = std::max(slot_inplace_hwm[sid], (int)slot_inplace_toks[sid].size());
            }
            slot_used[sid] = false;
            metrics_.clear_slot(sid);
            metrics_.update_cold_moe_metrics(collect_cold_moe_metrics(model_));
            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                     prefix_cache.total_blocks());
        };

        auto finish_active_at = [&](size_t idx,
                                    const std::string& err = "",
                                    int status = 500,
                                    const char* type = "server_error",
                                    const char* code = "internal_error",
                                    bool keep_inplace = true) {
            auto& r = active[idx];
            if (r->hit_snap_id >= 0) {
                prefix_cache.release_snapshot_pin(r->hit_snap_id);
                r->hit_snap_id = -1;
            }
            int sid = r->slot_id;
            r->mark_done(err, status, type, code);
            if (sid >= 0 && sid < max_slots) {
                release_slot(sid, keep_inplace);
            }
            active.erase(active.begin() + (ptrdiff_t)idx);
        };

        auto drain_all_requests = [&](const std::string& reason, int status,
                                      const char* type, const char* code) {
            if (admitting_req) {
                auto r = std::move(admitting_req);
                if (r->hit_snap_id >= 0) {
                    prefix_cache.release_snapshot_pin(r->hit_snap_id);
                    r->hit_snap_id = -1;
                }
                int sid = r->slot_id;
                metrics_.on_dequeue();
                r->mark_done(reason, status, type, code);
                if (sid >= 0 && sid < max_slots && slot_used[sid]) {
                    release_slot(sid, false);
                }
            }
            while (!active.empty()) {
                finish_active_at(active.size() - 1, reason, status, type, code, false);
            }
            drain_pending_requests(sched_mu_, pending_, reason, status, type, code);
            drain_pending_reap_requests(reason);
        };

        auto has_active_leader = [&]() -> bool {
            for (const auto& r : active) {
                if (!r->prefill_done && r->shared_checkpoint_pos > 0 && r->pos < r->shared_checkpoint_pos) {
                    return true;
                }
            }
            return false;
        };

        VcapCostTracker vcap_cost_tracker;

        while (!stop_worker_) {
            {
                std::deque<std::shared_ptr<ReapDumpRequest>> reap_batch;
                {
                    std::lock_guard<std::mutex> lk(sched_mu_);
                    if (!pending_reap_.empty()) reap_batch.swap(pending_reap_);
                }
                for (auto& rr : reap_batch) {
                    std::string tsv;
                    std::string err;
                    try {
                        if constexpr (requires { model_.dump_reap_profile_tsv(rr->reset); }) {
                            tsv = model_.dump_reap_profile_tsv(rr->reset);
                        } else {
                            err = "reap profiling not supported";
                        }
                    } catch (const std::exception& e) {
                        err = e.what();
                    }
                    std::lock_guard<std::mutex> rlk(rr->mu);
                    rr->tsv = std::move(tsv);
                    rr->error = std::move(err);
                    rr->done = true;
                    rr->cv.notify_all();
                }
            }
            // 1. Admit pending requests into free slots using cross-slot paged RadixPrefixCache!
            {
                std::unique_lock<std::mutex> lk(sched_mu_);
                if (active.empty() && pending_.empty() && pending_reap_.empty()) {
                    sched_cv_.wait(lk, [&]() { return stop_worker_ || !pending_.empty() || !pending_reap_.empty(); });
                    if (stop_worker_) break;
                }
                if (active.empty() && pending_.empty() && !pending_reap_.empty()) continue;
                prune_cancelled_pending_locked(pending_);
                while (!pending_.empty() && (int)active.size() < max_slots && !has_active_leader()) {
                    int first_free = -1;
                    for (int s = 0; s < max_slots; ++s) {
                        if (!slot_used[s]) { first_free = s; break; }
                    }
                    if (first_free < 0) break;

                    // Pick the pending request with the smallest remaining uncached prefill
                    // (so cache-hit requests aren't head-of-line blocked behind cold 30K prefills!).
                    size_t best_idx = 0;
                    int best_rem = std::numeric_limits<int>::max();
                    int best_peek_hit = 0;
                    int best_slot = first_free;
                    for (size_t i = 0; i < pending_.size(); ++i) {
                        const auto& cview = pending_[i]->cache_keys;
                        int hit = 0;
                        int chosen_slot = first_free;
                        if (use_inplace_cache) {
                            int best_s_hit = -1;
                            size_t best_s_len = std::numeric_limits<size_t>::max();
                            for (int s = 0; s < max_slots; ++s) {
                                if (slot_used[s]) continue;
                                int hwm = std::max(slot_inplace_hwm[s], (int)slot_inplace_toks[s].size());
                                int sh = match_inplace_slot_prefix_lcp(slot_inplace_toks[s], cview, inplace_max_trunc);
                                if (inplace_max_trunc > 0 && sh > 0 && sh < hwm - inplace_max_trunc) sh = 0;
                                if (sh > 0 && slot_inplace_min_swa[s] > 0) {
                                    int swa = model_.cfg.sliding_window_size;
                                    int need_earliest = (swa > 0) ? std::max(0, sh - swa) : 0;
                                    if (need_earliest < slot_inplace_min_swa[s]) sh = 0;
                                }
                                size_t slen = slot_inplace_toks[s].size();
                                if (sh > best_s_hit || (sh == best_s_hit && slen < best_s_len)) {
                                    best_s_hit = sh;
                                    best_s_len = slen;
                                    chosen_slot = s;
                                }
                            }
                            hit = std::max(0, best_s_hit);
                        } else {
                            hit = prefix_cache.peek_prefix_hit(cview);
                        }
                        int rem = (int)pending_[i]->prompt_ids.size() - hit;
                        if (rem < best_rem) {
                            best_rem = rem;
                            best_idx = i;
                            best_peek_hit = hit;
                            best_slot = chosen_slot;
                        }
                    }

                    auto req = pending_[best_idx];
                    const auto& req_cview = req->cache_keys;
                    int peek_hit = best_peek_hit;
                    int shared_lcp = 0;
                    if (!use_inplace_cache) {
                        for (size_t j = 0; j < pending_.size(); ++j) {
                            if (j == best_idx) continue;
                            const auto& other_cview = pending_[j]->cache_keys;
                            int lcp = compute_lcp_aligned(req_cview, other_cview);
                            if (lcp > peek_hit && lcp > shared_lcp) shared_lcp = lcp;
                        }
                    }

                    admitting_req = req;
                    pending_.erase(pending_.begin() + (ptrdiff_t)best_idx);
                    if (use_inplace_cache) {
                        int hwm = std::max(slot_inplace_hwm[best_slot], (int)slot_inplace_toks[best_slot].size());
                        int inplace_hit = match_inplace_slot_prefix_lcp(slot_inplace_toks[best_slot], req_cview, inplace_max_trunc);
                        if (inplace_max_trunc > 0 && inplace_hit > 0 && inplace_hit < hwm - inplace_max_trunc) inplace_hit = 0;
                        if (inplace_hit > 0 && slot_inplace_min_swa[best_slot] > 0) {
                            int swa = model_.cfg.sliding_window_size;
                            int need_earliest = (swa > 0) ? std::max(0, inplace_hit - swa) : 0;
                            if (need_earliest < slot_inplace_min_swa[best_slot]) inplace_hit = 0;
                        }
                        slot_used[best_slot] = true;
                        req->slot_id = best_slot;
                        req->hit_snap_id = -1;
                        req->shared_checkpoint_pos = 0;
                        if (inplace_hit > 0) {
                            slot_inplace_hwm[best_slot] = hwm;
                            slot_inplace_toks[best_slot].resize(inplace_hit);
                            req->cached_tokens = inplace_hit;
                            req->in_place_hit = true;
                        } else {
                            prefix_cache.release_slot_blocks(slot_blocks[best_slot]);
                            slot_inplace_toks[best_slot].clear();
                            slot_inplace_hwm[best_slot] = 0;
                            slot_inplace_min_swa[best_slot] = 0;
                            slot_dspark_valid[best_slot] = false;
                            slot_dspark_start[best_slot] = -1;
                            slot_dspark_written[best_slot] = 0;
                            req->cached_tokens = 0;
                            req->in_place_hit = false;
                        }
                    } else {
                        PrefixMatch match = prefix_cache.acquire_prefix(req_cview);
                        if (match.hit_tokens == 0 && model_.ssd_cache_enabled()) {
                            if (model_.import_prefix_from_ssd(req_cview, prefix_cache, match) &&
                                match.snap_id >= 0 && match.snap_id < (int)snap_dspark_valid.size()) {
                                snap_dspark_valid[match.snap_id] = false;
                                snap_dspark_pos[match.snap_id] = 0;
                            }
                        }
                        slot_used[first_free] = true;
                        slot_blocks[first_free] = std::move(match.phys_blocks);
                        req->slot_id = first_free;
                        req->cached_tokens = match.hit_tokens;
                        req->hit_snap_id = match.snap_id;
                        req->in_place_hit = false;
                        if (shared_lcp > req->shared_checkpoint_pos) {
                            req->shared_checkpoint_pos = shared_lcp;
                        }
                    }
                    int admitted_slot = req->slot_id;
                    if (!slot_blocks[admitted_slot].empty()) {
                        model_.set_slot_block_table(admitted_slot, slot_blocks[admitted_slot].data(),
                                                    (int)slot_blocks[admitted_slot].size());
                    }
                    active.push_back(req);
                    admitting_req.reset();
                    metrics_.on_dequeue();
                    publish_slot(req);
                    if (shared_lcp > peek_hit) {
                        // Break so leader prefills & checkpoints shared_lcp before admitting followers
                        break;
                    }
                }
            }

            // 2. Chunked Prefill Interleaving:
            //    - Finish any tiny remaining prefills (<= 1 chunk, e.g. cache hits & short prompts) immediately.
            //    - If any request just finished prefill (generated < 4), go straight to decode so it emits
            //      its first visible SSE token without waiting behind a cold 30K prefill chunk.
            //    - Otherwise run ONE prefill chunk (max_chunk) on ONE prefilling request (leader first),
            //      then interleave batched decode steps for all ready-to-decode slots!
            int chunk = model_.max_batch_tokens;
            bool defer_heavy_for_ttft = false;
            size_t prefilling_cnt = 0;
            size_t decoding_cnt = 0;
            for (const auto& r : active) {
                if (r->prefill_done) {
                    ++decoding_cnt;
                    if (r->generated < 4) defer_heavy_for_ttft = true;
                } else {
                    ++prefilling_cnt;
                }
            }
            int max_heavy_chunks = max_heavy_prefill_chunks_per_iter(prefilling_cnt, decoding_cnt);
            int heavy_chunks_done = 0;

            for (size_t idx = 0; idx < active.size(); ) {
                auto& r = active[idx];
                if (r->prefill_done || r->prefill_initialized) { ++idx; continue; }
                if (r->cancelled.load(std::memory_order_relaxed)) {
                    finish_active_at(idx);
                    continue;
                }
                int plen = (int)r->prompt_ids.size();
                int clamped_max_tokens = clamp_max_tokens(plen, r->max_tokens, model_.max_seq_len);
                if (clamped_max_tokens <= 0) {
                    finish_active_at(idx, format_context_length_exceeded_message(plen, model_.max_seq_len),
                                     400, "invalid_request_error", "context_length_exceeded", true);
                    continue;
                }
                r->max_tokens = clamped_max_tokens;
                if (!ensure_blocks(r->slot_id, plen)) {
                    finish_active_at(idx, "KV cache block pool exhausted",
                                     503, "server_error", "kv_cache_exhausted", false);
                    continue;
                }
                bool restored_df2 = false;
                if (r->in_place_hit) {
                    r->pos = r->cached_tokens;
                } else if (r->cached_tokens > 0) {
                    int32_t hsid = r->hit_snap_id;
                    bool restore_ok = true;
                    if constexpr (std::is_same_v<decltype(model_.restore_boundary_snapshot(r->slot_id, hsid)), bool>) {
                        restore_ok = model_.restore_boundary_snapshot(r->slot_id, hsid);
                    } else {
                        model_.restore_boundary_snapshot(r->slot_id, hsid);
                    }
                    prefix_cache.release_snapshot_pin(hsid);
                    r->hit_snap_id = -1;
                    if (!restore_ok) {
                        prefix_cache.invalidate_snapshot(hsid);
                        if (hsid >= 0 && hsid < (int)snap_dspark_valid.size()) {
                            snap_dspark_valid[hsid] = false;
                            snap_dspark_pos[hsid] = 0;
                        }
                        prefix_cache.release_slot_blocks(slot_blocks[r->slot_id]);
                        r->cached_tokens = 0;
                        if (!ensure_blocks(r->slot_id, plen)) {
                            finish_active_at(idx, "KV cache block pool exhausted",
                                             503, "server_error", "kv_cache_exhausted", false);
                            continue;
                        }
                        model_.reset_cache(r->slot_id);
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = 0;
                        r->pos = 0;
                    } else {
                        bool is_ngram_spec = false;
                        if constexpr (requires { model_.spec_ngram; }) {
                            is_ngram_spec = model_.spec_ngram && model_.dflash2_dir.empty();
                        }
                        restored_df2 = is_ngram_spec
                            ? (r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0)
                            : can_resume_dflash2_from_snapshot(
                                  !model_.dflash2_dir.empty(),
                                  r->slot_id,
                                  model_.max_dspark_slots(),
                                  model_.draft_k,
                                  hsid,
                                  r->cached_tokens,
                                  snap_dspark_valid,
                                  snap_dspark_pos);
                        slot_dspark_valid[r->slot_id] = restored_df2;
                        const int swa_r = model_.dspark_swa_window();
                        slot_dspark_start[r->slot_id] = restored_df2 ? ((swa_r > 0) ? std::max(0, r->cached_tokens - swa_r) : 0) : -1;
                        slot_dspark_written[r->slot_id] = restored_df2 ? r->cached_tokens : 0;
                        r->pos = r->cached_tokens;
                    }
                } else {
                    model_.reset_cache(r->slot_id);
                    r->pos = 0;
                }
                if constexpr (requires { model_.spec_seed_history(r->slot_id, r->prompt_ids.data(), r->cached_tokens); }) {
                    if (r->cached_tokens > 0 &&
                        model_.spec_seed_history(r->slot_id, r->prompt_ids.data(), r->cached_tokens)) {
                        restored_df2 = true;
                        slot_dspark_valid[r->slot_id] = true;
                        const int swa_s = model_.dspark_swa_window();
                        slot_dspark_start[r->slot_id] = (swa_s > 0) ? std::max(0, r->cached_tokens - swa_s) : 0;
                        slot_dspark_written[r->slot_id] = r->cached_tokens;
                    }
                }
                if (!r->images.empty() && has_image_tokens_at_or_after(r->prompt_ids, tok_.image_token_id, r->pos)) {
                    try {
                        model_.prepare_slot_vision(r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                    } catch (const std::exception& e) {
                        finish_active_at(idx, e.what(), 400, "invalid_request_error", "vision_error", false);
                        continue;
                    }
                } else {
                    model_.clear_slot_vision(r->slot_id);
                    if (!r->images.empty()) {
                        if constexpr (requires(ModelT& m) {
                            m.prepare_slot_mrope(r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                        }) {
                            model_.prepare_slot_mrope(r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                        }
                    }
                }
                r->can_commit_ds = false;
                if (r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0) {
                    int df2_swa = model_.dspark_swa_window();
                    int df2_cap = df2_swa;
                    if constexpr (requires(const ModelT& m) { m.dspark_kv_cap(); }) {
                        df2_cap = std::max(df2_cap, model_.dspark_kv_cap());
                    }
                    if (r->cached_tokens == 0) {
                        slot_dspark_valid[r->slot_id] = true;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = 0;
                        r->can_commit_ds = true;
                    } else if ((r->in_place_hit || restored_df2) && slot_dspark_valid[r->slot_id] &&
                               can_resume_dspark_in_place(slot_dspark_start[r->slot_id], slot_dspark_written[r->slot_id], r->cached_tokens, plen, df2_swa, df2_cap)) {
                        slot_dspark_written[r->slot_id] = r->cached_tokens;
                        r->can_commit_ds = true;
                    } else if (df2_swa > 0 && (plen - r->cached_tokens) >= df2_swa) {
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = r->cached_tokens;
                        r->can_commit_ds = true;
                    }
                }
                bool unhashed_images = !r->images.empty() && r->cache_keys.empty();
                int cache_lim = unhashed_images
                    ? cacheable_text_prefix_len(r->prompt_ids, tok_.image_token_id, true)
                    : plen;
                r->cp_shared = (!use_inplace_cache && r->shared_checkpoint_pos > r->pos &&
                                r->shared_checkpoint_pos <= cache_lim && r->shared_checkpoint_pos < plen)
                    ? r->shared_checkpoint_pos : 0;
                r->cp_positions = !use_inplace_cache
                    ? plan_prefill_checkpoints(plen, cache_lim, r->pos, r->cp_shared, unhashed_images,
                                               model_.num_snapshots, r->system_checkpoint_pos)
                    : std::vector<int>{};
                r->cp_idx = 0;
                r->prefill_initialized = true;
                ++idx;
            }

            if (model_.supports_ragged_prefill()) {
                while (true) {
                    std::vector<RaggedPrefillCandidate> cands;
                    std::vector<int> cand_lens(active.size(), 0);
                    bool leader_active = has_active_leader();
                    for (size_t idx = 0; idx < active.size(); ++idx) {
                        auto& r = active[idx];
                        if (r->prefill_done || r->cancelled.load(std::memory_order_relaxed) || r->grammar_active()) continue;
                        int plen = (int)r->prompt_ids.size();
                        int p = r->pos;
                        int rem = plen - p;
                        bool is_tiny = (rem <= chunk);
                        bool is_leader = (r->cp_shared > 0 && p < r->cp_shared);
                        int n = std::min(chunk, rem);
                        int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                        if (next_cp > 0 && p < next_cp && p + n > next_cp) {
                            n = next_cp - p;
                        }
                        cand_lens[idx] = n;
                        bool eligible = is_tiny && (!leader_active || is_leader);
                        cands.push_back({idx, n, !r->images.empty(), false, eligible});
                    }
                    auto sel = plan_ragged_prefill_batch(cands, chunk, model_.cfg.sliding_window_size, max_slots);
                    if (sel.empty()) break;

                    int B = (int)sel.size();
                    std::vector<int32_t> h_tokens;
                    std::vector<int32_t> h_tok_slots;
                    std::vector<int32_t> h_tok_pos;
                    std::vector<int32_t> h_slots(B);
                    std::vector<int32_t> h_offsets(B + 1, 0);
                    std::vector<int32_t> h_out(B, 0);
                    std::vector<float> b_temps(B), b_top_ps(B), b_min_ps(B);
                    std::vector<int> b_top_ks(B);
                    std::vector<std::mt19937*> b_rngs(B);
                    bool any_stoch = false;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[sel[b]];
                        int p = r->pos;
                        int n = cand_lens[sel[b]];
                        h_slots[b] = r->slot_id;
                        h_offsets[b] = (int32_t)h_tokens.size();
                        bool is_final_chunk = (p + n == (int)r->prompt_ids.size());
                        b_temps[b] = is_final_chunk ? r->temperature : 0.0f;
                        b_top_ps[b] = r->top_p;
                        b_top_ks[b] = r->top_k;
                        b_min_ps[b] = is_final_chunk ? r->min_p : 0.0f;
                        b_rngs[b] = &r->rng;
                        if (b_temps[b] > 0.0f) any_stoch = true;
                        for (int t = 0; t < n; ++t) {
                            h_tokens.push_back(r->prompt_ids[p + t]);
                            h_tok_slots.push_back(r->slot_id);
                            h_tok_pos.push_back(p + t);
                        }
                    }
                    h_offsets[B] = (int32_t)h_tokens.size();

                    int min_pos = h_tok_pos[0];
                    for (int t = 1; t < h_offsets[B]; ++t) min_pos = std::min(min_pos, h_tok_pos[t]);
                    int common_pages = use_inplace_cache ? 0
                        : compute_common_prefix_pages(slot_blocks, h_slots.data(), B, min_pos, model_.cfg.rel_extent);
                    model_.set_common_prefix_pages(common_pages);

                    model_.forward_ragged_prefill_greedy(
                        h_tokens.data(), h_tok_slots.data(), h_tok_pos.data(),
                        h_slots.data(), h_offsets.data(), B, h_offsets[B], h_out.data(),
                        any_stoch ? b_temps.data() : nullptr,
                        any_stoch ? b_top_ps.data() : nullptr,
                        any_stoch ? b_top_ks.data() : nullptr,
                        any_stoch ? b_rngs.data() : nullptr,
                        any_stoch ? b_min_ps.data() : nullptr);

                    std::vector<size_t> finished_indices;
                    for (int b = 0; b < B; ++b) {
                        size_t aidx = sel[b];
                        auto& r = active[aidx];
                        int plen = (int)r->prompt_ids.size();
                        int p = r->pos;
                        int n = cand_lens[aidx];
                        bool last = (p + n == plen);
                        if (use_inplace_cache) {
                            slot_inplace_toks[r->slot_id].insert(
                                slot_inplace_toks[r->slot_id].end(),
                                r->prompt_ids.begin() + p,
                                r->prompt_ids.begin() + p + n);
                        }
                        if (r->can_commit_ds) {
                            // Pure sliding-window drafters (DFlash2) only attend to the last df2_swa
                            // tokens; skip earlier rows unless needed for an upcoming prefix checkpoint.
                            int df2_swa = model_.dspark_swa_window();
                            int next_cp_target = (r->cp_idx < r->cp_positions.size() && r->cp_positions[r->cp_idx] > 0)
                                                 ? std::min(plen, r->cp_positions[r->cp_idx]) : plen;
                            int tail_start = (df2_swa > 0) ? std::max(0, next_cp_target - df2_swa) : 0;
                            if (p + n > tail_start) {
                                int skip = std::max(0, tail_start - p);
                                model_.commit_dspark_context(n - skip, p + skip, r->slot_id, h_offsets[b] + skip);
                                if (slot_dspark_start[r->slot_id] < 0) slot_dspark_start[r->slot_id] = p + skip;
                                slot_dspark_written[r->slot_id] = p + n;
                                if (!slot_dspark_valid[r->slot_id] && df2_swa > 0 &&
                                    (p + n - slot_dspark_start[r->slot_id]) >= std::min(p + n, df2_swa)) {
                                    slot_dspark_valid[r->slot_id] = true;
                                }
                                r->dspark_ready = slot_dspark_valid[r->slot_id];
                            }
                        }
                        p += n;
                        r->pos = p;
                        publish_slot(r);
                        int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                        if (next_cp > 0 && p == next_cp) {
                            r->cp_idx++;
                            int32_t sid = prefix_cache.alloc_snapshot();
                            int32_t attached_sid = prefix_cache.publish_prefix(r->cache_keys, p / kKvBlockSize,
                                                                               slot_blocks[r->slot_id], sid);
                            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                                     prefix_cache.total_blocks());
                            model_.set_slot_block_table(r->slot_id, slot_blocks[r->slot_id].data(),
                                                        (int)slot_blocks[r->slot_id].size());
                            if (sid >= 0 && attached_sid == sid) {
                                model_.save_boundary_snapshot(r->slot_id, sid);
                                bool model_snaps_dspark = true;
                                if constexpr (requires(const ModelT& m) { m.snapshots_include_dspark(); }) {
                                    model_snaps_dspark = model_.snapshots_include_dspark();
                                }
                                bool df2_ok = model_snaps_dspark && !model_.dflash2_dir.empty() && r->can_commit_ds &&
                                              slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == p;
                                if (sid < (int)snap_dspark_valid.size()) {
                                    snap_dspark_valid[sid] = df2_ok;
                                    snap_dspark_pos[sid] = df2_ok ? p : 0;
                                }
                            } else if (sid >= 0 && sid < (int)snap_dspark_valid.size()) {
                                snap_dspark_valid[sid] = false;
                                snap_dspark_pos[sid] = 0;
                            }
                            if (attached_sid >= 0 && model_.ssd_cache_enabled()) {
                                const bool exp_ok = model_.export_prefix_to_ssd(
                                    r->slot_id, r->cache_keys, p / kKvBlockSize,
                                    slot_blocks[r->slot_id], attached_sid);
                                if constexpr (requires(const ModelT& m) { m.ssd_only_snapshots(); }) {
                                    if (!exp_ok && model_.ssd_only_snapshots()) {
                                        prefix_cache.invalidate_snapshot(attached_sid);
                                    }
                                }
                            }
                        }
                        if (last) {
                            int32_t first_tok = h_out[b];
                            r->prefill_done = true;
                            r->last_tok = first_tok;
                            r->think_tracker.on_token(first_tok);
                            r->dry_tracker.on_token(first_tok);
                            r->generated = 1;
                            r->push_token(first_tok);
                            publish_slot(r);
                            defer_heavy_for_ttft = true;
                            if (tok_.is_stop_token(first_tok) || r->generated >= r->max_tokens) {
                                finished_indices.push_back(aidx);
                            }
                        }
                    }
                    for (auto it = finished_indices.rbegin(); it != finished_indices.rend(); ++it) {
                        auto& r = active[*it];
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)(*it));
                    }
                }
            }

            for (size_t idx = 0; idx < active.size(); ) {
                auto& r = active[idx];
                if (r->prefill_done) { ++idx; continue; }
                if (r->cancelled.load(std::memory_order_relaxed)) {
                    finish_active_at(idx);
                    continue;
                }
                int plen = (int)r->prompt_ids.size();

                int rem = plen - r->pos;
                bool is_tiny = (rem <= chunk);
                bool is_leader = (r->cp_shared > 0 && r->pos < r->cp_shared);
                if (!is_tiny) {
                    if (heavy_chunks_done >= max_heavy_chunks || defer_heavy_for_ttft) { ++idx; continue; }
                    if (has_active_leader() && !is_leader) { ++idx; continue; }
                }

                int prefill_chunk = chunk;
                if constexpr (requires(const ModelT& m) { m.prefill_mega_chunk_size(); }) {
                    prefill_chunk = std::max(chunk, model_.prefill_mega_chunk_size());
                }
                int p = r->pos;
                int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                int min_suffix_rows = 0;
                if constexpr (requires(const ModelT& m) { m.exact_decoder_suffix_min_rows(); }) {
                    min_suffix_rows = model_.exact_decoder_suffix_min_rows();
                }
                ExactDecoderSuffixPlan splan = plan_exact_decoder_suffix_chunk(
                    p, prefill_chunk, plen, next_cp, min_suffix_rows,
                    r->decoder_suffix_origin, true, kKvBlockSize);
                int n = splan.chunk_len;
                bool encoder_only = splan.encoder_only;
                bool last = (p + n == plen);
                if constexpr (requires(ModelT& m, int rem) { m.set_prefill_tail_remaining(rem); }) {
                    model_.set_prefill_tail_remaining(plen - (p + n));
                }
                if constexpr (requires(ModelT& m, bool eo, int so) { m.set_prefill_decoder_suffix(eo, so); }) {
                    model_.set_prefill_decoder_suffix(encoder_only, encoder_only ? 0 : splan.suffix_origin);
                }
                if constexpr (requires(ModelT& m, bool pf) { m.set_next_forward_is_prefill(pf); }) {
                    model_.set_next_forward_is_prefill(true);
                }
                int32_t first_tok = 0;
                bool used_tail_sample = false;
                if constexpr (requires(ModelT& m, const int32_t* toks, int len, int pos,
                                       float temp, float top_p, int top_k, float min_p,
                                       std::mt19937& rng, int slot) {
                    { m.supports_tail_sampling() } -> std::convertible_to<bool>;
                    { m.forward_and_sample(toks, len, pos, temp, top_p, top_k, min_p, rng, slot) } -> std::convertible_to<int32_t>;
                }) {
                    if (last && r->temperature > 0.0f && !r->grammar_constraining() && model_.supports_tail_sampling()) {
                        first_tok = model_.forward_and_sample(
                            r->prompt_ids.data() + p, n, p,
                            r->temperature, r->top_p, r->top_k, r->min_p, r->rng, r->slot_id);
                        used_tail_sample = true;
                    }
                }
                if (!used_tail_sample) {
                    if (last && (r->temperature > 0.0f || r->grammar_constraining())) {
                        model_.forward_logits(r->prompt_ids.data() + p, n, p, logits, r->slot_id);
                        if (r->grammar_constraining()) {
                            r->grammar->apply_mask(logits.data(), (int)logits.size());
                        }
                        first_tok = sample_token(logits, r->temperature, r->top_p, r->rng,
                                                 model_.cfg.final_logit_softcapping, -1, 0.0f, r->top_k, r->min_p);
                    } else {
                        first_tok = model_.forward_and_greedy(r->prompt_ids.data() + p, n, p, r->slot_id);
                    }
                }
                if (encoder_only) {
                    r->decoder_suffix_origin = splan.suffix_origin;
                    if (use_inplace_cache) {
                        int exact_swa = exact_decoder_suffix_min_valid_swa(
                            splan.suffix_origin, min_suffix_rows, model_.cfg.sliding_window_size);
                        slot_inplace_min_swa[r->slot_id] = std::max(slot_inplace_min_swa[r->slot_id], exact_swa);
                    }
                }
                if (use_inplace_cache) {
                    const auto& cvec = r->cache_keys;
                    slot_inplace_toks[r->slot_id].insert(
                        slot_inplace_toks[r->slot_id].end(),
                        cvec.begin() + p,
                        cvec.begin() + p + n);
                }
                if (r->can_commit_ds && !encoder_only) {
                    // Pure sliding-window drafters (DFlash2) only attend to the last df2_swa
                    // tokens; skip earlier rows unless needed for an upcoming prefix checkpoint.
                    int df2_swa = model_.dspark_swa_window();
                    int next_cp_target = (r->cp_idx < r->cp_positions.size() && r->cp_positions[r->cp_idx] > 0)
                                         ? std::min(plen, r->cp_positions[r->cp_idx]) : plen;
                    int tail_start = (df2_swa > 0) ? std::max(0, next_cp_target - df2_swa) : 0;
                    if (p + n > tail_start) {
                        int skip = std::max(0, tail_start - p);
                        model_.commit_dspark_context(n - skip, p + skip, r->slot_id, skip);
                        if (slot_dspark_start[r->slot_id] < 0) slot_dspark_start[r->slot_id] = p + skip;
                        slot_dspark_written[r->slot_id] = p + n;
                        if (!slot_dspark_valid[r->slot_id] && df2_swa > 0 &&
                            (p + n - slot_dspark_start[r->slot_id]) >= std::min(p + n, df2_swa)) {
                            slot_dspark_valid[r->slot_id] = true;
                        }
                        r->dspark_ready = slot_dspark_valid[r->slot_id];
                    }
                }
                p += n;
                r->pos = p;
                publish_slot(r);

                if (next_cp > 0 && p == next_cp) {
                    r->cp_idx++;
                    int32_t sid = prefix_cache.alloc_snapshot();
                    int32_t attached_sid = prefix_cache.publish_prefix(r->cache_keys, p / kKvBlockSize,
                                                                       slot_blocks[r->slot_id], sid);
                    metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                             prefix_cache.total_blocks());
                    model_.set_slot_block_table(r->slot_id, slot_blocks[r->slot_id].data(),
                                                (int)slot_blocks[r->slot_id].size());
                    if (sid >= 0 && attached_sid == sid) {
                        model_.save_boundary_snapshot(r->slot_id, sid);
                        bool model_snaps_dspark = true;
                        if constexpr (requires(const ModelT& m) { m.snapshots_include_dspark(); }) {
                            model_snaps_dspark = model_.snapshots_include_dspark();
                        }
                        bool df2_ok = model_snaps_dspark && !model_.dflash2_dir.empty() && r->can_commit_ds &&
                                      slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == p;
                        if (sid < (int)snap_dspark_valid.size()) {
                            snap_dspark_valid[sid] = df2_ok;
                            snap_dspark_pos[sid] = df2_ok ? p : 0;
                        }
                    } else if (sid >= 0 && sid < (int)snap_dspark_valid.size()) {
                        snap_dspark_valid[sid] = false;
                        snap_dspark_pos[sid] = 0;
                    }
                    if (attached_sid >= 0 && model_.ssd_cache_enabled()) {
                        const bool exp_ok = model_.export_prefix_to_ssd(
                            r->slot_id, r->cache_keys, p / kKvBlockSize,
                            slot_blocks[r->slot_id], attached_sid);
                        if constexpr (requires(const ModelT& m) { m.ssd_only_snapshots(); }) {
                            if (!exp_ok && model_.ssd_only_snapshots()) {
                                prefix_cache.invalidate_snapshot(attached_sid);
                            }
                        }
                    }
                }
                if (!is_tiny) ++heavy_chunks_done;

                if (last) {
                    r->prefill_done = true;
                    r->last_tok = first_tok;
                    r->think_tracker.on_token(first_tok);
                    r->dry_tracker.on_token(first_tok);
                    if (r->grammar) r->grammar->on_token(first_tok);
                    r->generated = 1;
                    r->push_token(first_tok);
                    publish_slot(r);
                    defer_heavy_for_ttft = true;
                    if (tok_.is_stop_token(first_tok) || r->generated >= r->max_tokens) {
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)idx);
                        continue;
                    }
                } else if (!is_tiny && heavy_chunks_done < max_heavy_chunks && !defer_heavy_for_ttft &&
                           (!has_active_leader() || is_leader)) {
                    continue;
                }
                ++idx;
            }

            if (active.empty()) continue;

            // Collect ready-to-decode slots
            std::vector<size_t> dec_indices;
            dec_indices.reserve(active.size());
            for (size_t i = 0; i < active.size(); ++i) {
                if (active[i]->prefill_done) dec_indices.push_back(i);
            }
            bool any_prefilling = (dec_indices.size() < active.size());

            // If more requests arrived and we have free slots (and aren't waiting on a leader),
            // admit them before decoding unless we have new decoders waiting for their first visible token!
            bool has_pending = false;
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                has_pending = !pending_.empty();
            }
            if (dec_indices.empty()) continue;
            if (has_pending && (int)active.size() < max_slots && !has_active_leader() && !defer_heavy_for_ttft) {
                continue;
            }

            // 3. Single active request on slot 0 with DSpark / N-gram enabled -> speculative decode!
            bool skip_batched_spec = false;
            if (!any_prefilling && active.size() == 1 && (!has_pending || (int)active.size() >= max_slots) && active[0]->slot_id == 0 &&
                !active[0]->grammar_constraining() &&
                (model_.dflash2_dir.empty() ||
                 (slot_dspark_valid[active[0]->slot_id] && slot_dspark_written[active[0]->slot_id] == active[0]->pos)) &&
                can_use_speculative_slot(active[0]->dspark_ready, model_.draft_k, active[0]->slot_id,
                                         model_.max_dspark_slots(), false, active[0]->temperature))
            {
                auto& r = active[0];
                if (r->cancelled) {
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                    continue;
                }
                bool is_df2 = !model_.dflash2_dir.empty();
                int rem = r->max_tokens - r->generated;
                if (rem <= 0) {
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                    continue;
                }
                int ctx_rem = std::max(0, model_.max_seq_len - r->pos - 1);
                ensure_elastic_ctrl(r);
                auto eplan = r->elastic_ctrl.plan_width(
                    1, model_.draft_k, rem, ctx_rem, r->temperature > 0.0f, model_.max_batch_tokens);
                int cur_k = eplan.width;
                if (cur_k == 0) {
                    skip_batched_spec = true;
                }
                if (cur_k >= 1) {
                if constexpr (requires(ModelT& m, DFlash2TreeResult& t, int32_t* argmax, const int32_t* path, std::mt19937& g) {
                    { m.supports_mtp_tree() } -> std::convertible_to<bool>;
                    m.draft_mtp_tree(0, 0, 2, &t, 0, nullptr);
                    m.forward_verify_tree_greedy(t, 0, argmax, 0);
                    m.forward_verify_tree_sampled(t, 0, 1.0f, 1.0f, g, nullptr, 0, 0.0f, nullptr, 0);
                    m.commit_mtp_tree_path(path, 1, 0, 0);
                    m.mtp_tree_size;
                }) {
                if (!is_df2 && model_.supports_mtp_tree() && !r->grammar_active() && r->pos >= 1) {
                    const int tree_cap = std::min(std::clamp(model_.mtp_tree_size, 2, kMaxDf2TreeNodes),
                                                  std::max(0, model_.max_seq_len - r->pos));
                    if (tree_cap >= 2) {
                        if (!ensure_blocks(r->slot_id, r->pos + tree_cap)) {
                            finish_active_at(0, "KV cache block pool exhausted",
                                             503, "server_error", "kv_cache_exhausted", false);
                            continue;
                        }
                        DFlash2SelectParams sel_p{};
                        const DFlash2SelectParams* sel_ptr = nullptr;
                        if (r->temperature > 0.0f) {
                            sel_p.inv_temp = 1.0f / r->temperature;
                            sel_p.top_p = r->top_p;
                            sel_p.top_k = r->top_k;
                            sel_p.min_p = r->min_p;
                            sel_p.softcap = model_.cfg.final_logit_softcapping;
                            sel_p.keyed_seed = (static_cast<uint64_t>(r->rng()) << 32) | static_cast<uint64_t>(r->rng());
                            sel_ptr = &sel_p;
                        }
                        DFlash2TreeResult tree{};
                        const int n_nodes = model_.draft_mtp_tree(r->last_tok, r->pos, tree_cap, &tree, r->slot_id, sel_ptr);
                        if (n_nodes >= 2) {
                            const bool need_logits = (r->temperature > 0.0f) ||
                                                     r->think_tracker.may_trigger_within(n_nodes) ||
                                                     r->dry_tracker.enabled();
                            SpecTreeVerifyResult vr{};
                            if (!need_logits) {
                                int32_t verify_argmax[kMaxDf2TreeNodes] = {};
                                model_.forward_verify_tree_greedy(tree, r->pos, verify_argmax, r->slot_id);
                                vr = speculative_verify_tree_greedy(tree, verify_argmax);
                            } else {
                                vr = model_.forward_verify_tree_sampled(
                                    tree, r->pos, r->temperature, r->top_p, r->rng,
                                    &r->think_tracker, r->top_k, r->min_p, &r->dry_tracker, r->slot_id);
                            }
                            r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                            r->spec_drafted.fetch_add(n_nodes - 1, std::memory_order_relaxed);
                            r->spec_accepted.fetch_add(vr.accepted, std::memory_order_relaxed);

                            const int emitted = std::min(vr.accepted + 1, std::max(1, rem));
                            if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                                slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + n_nodes);
                                for (int k = 0; k < emitted; ++k) {
                                    slot_inplace_toks[r->slot_id].push_back(tree.token_id[vr.path_nodes[k]]);
                                }
                            }
                            model_.commit_mtp_tree_path(vr.path_nodes, emitted, r->pos, r->slot_id);
                            slot_dspark_written[r->slot_id] = r->pos + emitted;

                            bool done = false;
                            for (int j = 0; j < vr.accepted && !done && r->generated < r->max_tokens; ++j) {
                                r->think_tracker.on_token(vr.accepted_tokens[j]);
                                r->dry_tracker.on_token(vr.accepted_tokens[j]);
                                if (r->grammar) r->grammar->on_token(vr.accepted_tokens[j]);
                                r->push_token(vr.accepted_tokens[j]);
                                r->generated++;
                                if (tok_.is_stop_token(vr.accepted_tokens[j])) done = true;
                            }
                            if (!done && r->generated < r->max_tokens) {
                                r->last_tok = vr.next_token;
                                r->think_tracker.on_token(r->last_tok);
                                r->dry_tracker.on_token(r->last_tok);
                                if (r->grammar) r->grammar->on_token(r->last_tok);
                                r->push_token(r->last_tok);
                                r->generated++;
                                if (tok_.is_stop_token(r->last_tok)) done = true;
                            }
                            r->pos += emitted;
                            publish_slot(r, true);
                            if (done || r->generated >= r->max_tokens) {
                                r->mark_done();
                                release_slot(r->slot_id);
                                active.clear();
                            }
                            continue;
                        }
                    }
                }
                }
                static const bool vcap_enabled = !(getenv("WARPGRID_DFLASH2_VCAP") != nullptr && atoi(getenv("WARPGRID_DFLASH2_VCAP")) == 0);
                static const int force_verify_k = (getenv("WARPGRID_BATCH_K") != nullptr) ? atoi(getenv("WARPGRID_BATCH_K")) : 0;
                if constexpr (requires(ModelT& m, DFlash2TreeResult& t, int32_t* argmax, const int32_t* path, std::mt19937& g) {
                    { m.supports_dflash2_tree() } -> std::convertible_to<bool>;
                    m.draft_dflash2_tree(0, 0, 1, 2, &t, 0, nullptr);
                    m.forward_verify_tree_greedy(t, 0, argmax, 0);
                    m.forward_verify_tree_sampled(t, 0, 1.0f, 1.0f, g, nullptr, 0, 0.0f, nullptr, 0);
                    m.commit_dflash2_tree_path(path, 1, 0, 0);
                    m.dflash2_tree_size;
                }) {
                if (is_df2 && model_.supports_dflash2_tree() && !r->grammar_active()) {
                    bool skip_tree_df2 = false;
                    if (vcap_enabled && force_verify_k <= 0) {
                        if (should_probe_vcap_t1(true, true, force_verify_k, r->pos, vcap_cost_tracker)) {
                            vcap_cost_tracker.mark_t1_probed(r->pos);
                            skip_tree_df2 = true;
                        } else if (r->df2_bypass_guard.should_skip_spec()) {
                            r->df2_bypass_guard.on_skipped_step();
                            skip_tree_df2 = true;
                        }
                    }
                    if (skip_tree_df2) {
                        skip_batched_spec = true;
                    } else {
                    const int tree_cap = std::min(std::clamp(model_.dflash2_tree_size, 2, kMaxDf2TreeNodes),
                                                  std::max(0, model_.max_seq_len - r->pos));
                    if (tree_cap >= 2) {
                        if (!ensure_blocks(r->slot_id, r->pos + tree_cap)) {
                            finish_active_at(0, "KV cache block pool exhausted",
                                             503, "server_error", "kv_cache_exhausted", false);
                            continue;
                        }
                        DFlash2SelectParams sel_p{};
                        const DFlash2SelectParams* sel_ptr = nullptr;
                        if (r->temperature > 0.0f) {
                            sel_p.inv_temp = 1.0f / r->temperature;
                            sel_p.top_p = r->top_p;
                            sel_p.top_k = r->top_k;
                            sel_p.min_p = r->min_p;
                            sel_p.softcap = model_.cfg.final_logit_softcapping;
                            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                            for (int j = 0; j < 16; ++j) sel_p.u[j] = udist(r->rng);
                            sel_p.keyed_seed = (static_cast<uint64_t>(r->rng()) << 32) | static_cast<uint64_t>(r->rng());
                            sel_ptr = &sel_p;
                        }
                        auto t_vcap0 = std::chrono::steady_clock::now();
                        DFlash2TreeResult tree{};
                        const int n_nodes = model_.draft_dflash2_tree(r->last_tok, r->pos, cur_k, tree_cap, &tree, r->slot_id, sel_ptr);
                        if (n_nodes >= 2) {
                            const bool need_logits = (r->temperature > 0.0f) ||
                                                     r->think_tracker.may_trigger_within(n_nodes) ||
                                                     r->dry_tracker.enabled();
                            SpecTreeVerifyResult vr{};
                            if (!need_logits) {
                                int32_t verify_argmax[kMaxDf2TreeNodes] = {};
                                model_.forward_verify_tree_greedy(tree, r->pos, verify_argmax, r->slot_id);
                                vr = speculative_verify_tree_greedy(tree, verify_argmax);
                            } else {
                                vr = model_.forward_verify_tree_sampled(
                                    tree, r->pos, r->temperature, r->top_p, r->rng,
                                    &r->think_tracker, r->top_k, r->min_p, &r->dry_tracker, r->slot_id);
                            }
                            r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                            r->spec_drafted.fetch_add(n_nodes - 1, std::memory_order_relaxed);
                            r->spec_accepted.fetch_add(vr.accepted, std::memory_order_relaxed);
                            r->used_dflash2.store(true, std::memory_order_relaxed);

                            const int emitted = std::min(vr.accepted + 1, std::max(1, rem));
                            if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                                slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + n_nodes);
                                for (int k = 0; k < emitted; ++k) {
                                    slot_inplace_toks[r->slot_id].push_back(tree.token_id[vr.path_nodes[k]]);
                                }
                            }
                            model_.commit_dflash2_tree_path(vr.path_nodes, emitted, r->pos, r->slot_id);
                            slot_dspark_written[r->slot_id] = r->pos + emitted;
                            double round_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_vcap0).count();
                            if (round_ms >= 0.5) {
                                vcap_cost_tracker.observe(1, n_nodes, r->pos, round_ms, model_.tp_size);
                                if (vcap_enabled && force_verify_k <= 0 && vcap_cost_tracker.has_entry(1, 1, r->pos)) {
                                    double t1_ms = vcap_cost_tracker.cost_ms(1, 1, r->pos, model_.tp_size);
                                    r->df2_bypass_guard.observe_spec_round(emitted, round_ms, t1_ms);
                                }
                            }

                            bool done = false;
                            for (int j = 0; j < vr.accepted && !done && r->generated < r->max_tokens; ++j) {
                                r->think_tracker.on_token(vr.accepted_tokens[j]);
                                r->dry_tracker.on_token(vr.accepted_tokens[j]);
                                if (r->grammar) r->grammar->on_token(vr.accepted_tokens[j]);
                                r->push_token(vr.accepted_tokens[j]);
                                r->generated++;
                                if (tok_.is_stop_token(vr.accepted_tokens[j])) done = true;
                            }
                            if (!done && r->generated < r->max_tokens) {
                                r->last_tok = vr.next_token;
                                r->think_tracker.on_token(r->last_tok);
                                r->dry_tracker.on_token(r->last_tok);
                                if (r->grammar) r->grammar->on_token(r->last_tok);
                                r->push_token(r->last_tok);
                                r->generated++;
                                if (tok_.is_stop_token(r->last_tok)) done = true;
                            }
                            r->pos += emitted;
                            publish_slot(r, true);
                            if (done || r->generated >= r->max_tokens) {
                                r->mark_done();
                                release_slot(r->slot_id);
                                active.clear();
                            }
                            continue;
                        }
                    }
                    }
                }
                }
                if (!skip_batched_spec) {
                int32_t drafts[kMaxDraftTokens], verify_in[kMaxDraftTokens], verify_out[kMaxDraftTokens];
                if (!ensure_blocks(r->slot_id, r->pos + cur_k + 1)) {
                    finish_active_at(0, "KV cache block pool exhausted",
                                     503, "server_error", "kv_cache_exhausted", false);
                    continue;
                }
                bool need_logits_verify = (r->temperature > 0.0f) || r->think_tracker.may_trigger_within(cur_k + 1);
                DraftTokenDist h_q_dists[kMaxDraftTokens] = {};
                std::vector<std::vector<std::pair<double, int32_t>>> q_vec;
                const std::vector<std::vector<std::pair<double, int32_t>>>* q_ptr = nullptr;
                int verify_k = cur_k;
                bool skip_df2_pre_draft = false;
                if (is_df2 && vcap_enabled && force_verify_k <= 0) {
                    if (should_probe_vcap_t1(true, true, force_verify_k, r->pos, vcap_cost_tracker)) {
                        vcap_cost_tracker.mark_t1_probed(r->pos);
                        skip_df2_pre_draft = true;
                        verify_k = 0;
                    } else if (r->df2_bypass_guard.should_skip_spec()) {
                        r->df2_bypass_guard.on_skipped_step();
                        skip_df2_pre_draft = true;
                        verify_k = 0;
                    }
                }
                auto t_vcap0 = std::chrono::steady_clock::now();
                if (skip_df2_pre_draft) {
                } else if (is_df2 && r->temperature > 0.0f) {
                    DFlash2SelectParams sel_p{};
                    sel_p.inv_temp = 1.0f / r->temperature;
                    sel_p.top_p = r->top_p;
                    sel_p.top_k = r->top_k;
                    sel_p.min_p = r->min_p;
                    sel_p.softcap = model_.cfg.final_logit_softcapping;
                    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                    for (int j = 0; j < cur_k; ++j) sel_p.u[j] = udist(r->rng);
                    model_.draft_tokens(r->last_tok, r->pos, cur_k, drafts, 0, &sel_p, h_q_dists);
                    double draft_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap0).count();
                    if (force_verify_k > 0) {
                        verify_k = std::min(cur_k, force_verify_k);
                    } else if (vcap_enabled && cur_k > 1) {
                        float confs[kMaxDraftTokens];
                        for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                        verify_k = select_vcap_verify_k(1, cur_k, rem, model_.max_batch_tokens, confs, cur_k, r->pos, model_.tp_size, &vcap_cost_tracker, true, draft_ms);
                    }
                    if (verify_k > 0) {
                        q_vec = draft_token_dists_to_vec(h_q_dists, verify_k);
                        q_ptr = &q_vec;
                    }
                } else if (is_df2) {
                    model_.draft_tokens(r->last_tok, r->pos, cur_k, drafts, 0, nullptr, h_q_dists);
                    double draft_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap0).count();
                    if (force_verify_k > 0) {
                        verify_k = std::min(cur_k, force_verify_k);
                    } else if (vcap_enabled && cur_k > 1) {
                        float confs[kMaxDraftTokens];
                        for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                        verify_k = select_vcap_verify_k(1, cur_k, rem, model_.max_batch_tokens, confs, cur_k, r->pos, model_.tp_size, &vcap_cost_tracker, true, draft_ms);
                    }
                } else {
                    if (!need_logits_verify && !r->grammar_active() && r->chain_draft_valid &&
                        r->chain_draft_anchor == r->last_tok && r->chain_draft_pos == r->pos &&
                        r->chain_draft_k >= cur_k) {
                        for (int j = 0; j < cur_k; ++j) drafts[j] = r->chain_drafts[j];
                        verify_k = cur_k;
                        r->chain_draft_valid = false;
                    } else {
                        r->chain_draft_valid = false;
                        bool drafted_sampled = false;
                        if constexpr (requires(ModelT& m, const DFlash2SelectParams& sp, int32_t* d, DraftTokenDist* q) {
                            { m.supports_mtp_sampled_draft() } -> std::convertible_to<bool>;
                            m.draft_mtp_sampled_tokens(0, 0, 1, sp, d, q, 0);
                        }) {
                            if (r->temperature > 0.0f && model_.supports_mtp_sampled_draft() && !r->grammar_active()) {
                                DFlash2SelectParams sel_p{};
                                sel_p.inv_temp = 1.0f / r->temperature;
                                sel_p.top_p = r->top_p;
                                sel_p.top_k = r->top_k;
                                sel_p.min_p = r->min_p;
                                sel_p.softcap = model_.cfg.final_logit_softcapping;
                                sel_p.keyed_seed = (static_cast<uint64_t>(r->rng()) << 32) | static_cast<uint64_t>(r->rng());
                                verify_k = model_.draft_mtp_sampled_tokens(r->last_tok, r->pos, cur_k, sel_p, drafts, h_q_dists, r->slot_id);
                                if (verify_k > 0) {
                                    q_vec = draft_token_dists_to_vec(h_q_dists, verify_k);
                                    q_ptr = &q_vec;
                                    drafted_sampled = true;
                                }
                            }
                        }
                        if (!drafted_sampled) {
                            verify_k = try_draft_tokens_compat(model_, r->last_tok, r->pos, cur_k, drafts, 0);
                        }
                    }
                }
                if (r->grammar_active() && verify_k > 0) {
                    int32_t trig = r->grammar->trigger_token_id();
                    if (r->last_tok == trig) {
                        verify_k = 0;
                    } else {
                        for (int j = 0; j < verify_k; ++j) {
                            if (drafts[j] == trig) {
                                verify_k = 0;
                                break;
                            }
                        }
                    }
                }
                if (verify_k <= 0) {
                    if (is_df2 && !skip_df2_pre_draft && vcap_enabled && force_verify_k <= 0) {
                        r->df2_bypass_guard.observe_bypass();
                    }
                    skip_batched_spec = true;
                } else {
                verify_in[0] = r->last_tok;
                for (int j = 0; j < verify_k; ++j) verify_in[j + 1] = drafts[j];
                if (!need_logits_verify && r->dry_tracker.may_penalize_block(drafts, verify_k)) {
                    need_logits_verify = true;
                }
                int acc = 0;
                int32_t next_tok = 0;
                bool chained = false;
                int chained_next_b = 0;
                int32_t chained_next_drafts[kMaxDraftTokens] = {};
                if (!need_logits_verify) {
                    if (!is_df2 && rem >= verify_k + 1) {
                        int want_next_b = (rem > verify_k + 1 && !r->grammar_active() &&
                                           (r->pos + verify_k + cur_k <= model_.max_seq_len)) ? cur_k : 0;
                        chained = try_forward_verify_commit_draft_compat(
                            model_, verify_in, verify_k + 1, r->pos, want_next_b,
                            verify_out, chained_next_drafts, nullptr, r->slot_id);
                        if (chained) chained_next_b = want_next_b;
                    }
                    if (!chained) {
                        model_.forward_verify_greedy(verify_in, verify_k + 1, r->pos, verify_out);
                    }
                    for (int j = 0; j < verify_k; ++j) {
                        if (verify_out[j] == drafts[j]) ++acc;
                        else break;
                    }
                    next_tok = verify_out[acc];
                } else {
                    auto sr = model_.forward_verify_sampled(
                        verify_in, verify_k + 1, r->pos, r->temperature, r->top_p, r->rng,
                        &r->think_tracker, r->top_k, q_ptr, r->min_p, &r->dry_tracker);
                    acc = sr.accepted;
                    next_tok = sr.next_token;
                }
                r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                r->spec_drafted.fetch_add(verify_k, std::memory_order_relaxed);
                r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                if (is_df2) r->used_dflash2.store(true, std::memory_order_relaxed);
                int emitted = std::min(acc + 1, std::max(1, rem));
                if (verify_k > 0) {
                    double round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap0).count();
                    r->elastic_ctrl.observe_spec_round(1, verify_k, acc, emitted, round_ms);
                    r->dyn_k = r->elastic_ctrl.current_solo_k();
                }
                if (!chained && emitted < verify_k + 1) model_.rollback_conv_states(emitted);
                if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                    slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + verify_k + 1);
                    slot_inplace_toks[r->slot_id].insert(
                        slot_inplace_toks[r->slot_id].end(),
                        verify_in,
                        verify_in + emitted);
                }
                if (!chained) {
                    model_.commit_dspark_context(emitted, r->pos);
                }
                if (chained && chained_next_b > 0 && emitted == acc + 1) {
                    r->chain_draft_valid = true;
                    r->chain_draft_anchor = next_tok;
                    r->chain_draft_pos = r->pos + emitted;
                    r->chain_draft_k = chained_next_b;
                    for (int j = 0; j < chained_next_b; ++j) r->chain_drafts[j] = chained_next_drafts[j];
                }
                slot_dspark_written[r->slot_id] = r->pos + emitted;
                if (is_df2) {
                    double round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap0).count();
                    if (round_ms >= 0.5) {
                        vcap_cost_tracker.observe(1, verify_k + 1, r->pos, round_ms, model_.tp_size);
                        if (vcap_enabled && force_verify_k <= 0 && vcap_cost_tracker.has_entry(1, 1, r->pos)) {
                            double t1_ms = vcap_cost_tracker.cost_ms(1, 1, r->pos, model_.tp_size);
                            r->df2_bypass_guard.observe_spec_round(emitted, round_ms, t1_ms);
                        }
                    }
                }

                bool done = false;
                for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                    r->think_tracker.on_token(drafts[j]);
                    r->dry_tracker.on_token(drafts[j]);
                    if (r->grammar) r->grammar->on_token(drafts[j]);
                    r->push_token(drafts[j]);
                    r->generated++;
                    if (tok_.is_stop_token(drafts[j])) done = true;
                }
                if (!done && r->generated < r->max_tokens) {
                    r->last_tok = next_tok;
                    r->think_tracker.on_token(r->last_tok);
                    r->dry_tracker.on_token(r->last_tok);
                    if (r->grammar) r->grammar->on_token(r->last_tok);
                    r->push_token(r->last_tok);
                    r->generated++;
                    if (tok_.is_stop_token(r->last_tok)) done = true;
                }
                r->pos += emitted;
                publish_slot(r, true);
                if (done || r->generated >= r->max_tokens) {
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                }
                continue;
                }
                }
                }
            }

            // 3b. Batched DSpark speculative decode for B = 1..2 active sequences on DSpark slots (0..1)!
            if (!skip_batched_spec && can_run_batched_speculative((int)dec_indices.size(), model_.max_dspark_slots(), model_.draft_k)) {
                int B = (int)dec_indices.size();
                if constexpr (requires(ModelT& m, const int32_t* t, const int32_t* s, const int32_t* p, const int32_t* l, int b, int32_t* out, std::vector<float>& logits_out) {
                    { m.supports_heterogeneous_batch_verify() } -> std::convertible_to<bool>;
                    m.forward_batch_verify_ragged_greedy(t, s, p, l, b, out);
                    m.forward_batch_verify_ragged_logits(t, s, p, l, b, logits_out);
                }) {
                if (model_.dflash2_dir.empty() && model_.supports_heterogeneous_batch_verify() && B <= kMaxDFlash2Slots) {
                    for (int k = B - 1; k >= 0; --k) {
                        if (active[dec_indices[k]]->cancelled.load(std::memory_order_relaxed)) {
                            finish_active_at(dec_indices[k]);
                            dec_indices.erase(dec_indices.begin() + k);
                            for (size_t m = (size_t)k; m < dec_indices.size(); ++m) dec_indices[m]--;
                        }
                    }
                    B = (int)dec_indices.size();
                    if (B == 0) continue;
                    std::vector<HeterogeneousVerifySlotRequest> h_reqs((size_t)B);
                    bool any_stochastic = false;
                    bool any_grammar = false;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[dec_indices[b]];
                        ensure_elastic_ctrl(r);
                        bool gram_block = r->grammar_constraining() ||
                                          (r->grammar_active() && r->last_tok == r->grammar->trigger_token_id());
                        h_reqs[(size_t)b].slot_id = r->slot_id;
                        h_reqs[(size_t)b].pos = r->pos;
                        h_reqs[(size_t)b].desired_k = r->elastic_ctrl.current_solo_k();
                        h_reqs[(size_t)b].rem_tokens = std::max(1, r->max_tokens - r->generated);
                        h_reqs[(size_t)b].ctx_rem = std::max(0, model_.max_seq_len - r->pos - 1);
                        h_reqs[(size_t)b].grammar_constraining = gram_block;
                        h_reqs[(size_t)b].mtp_ready = can_use_speculative_slot(
                            r->dspark_ready, model_.draft_k, r->slot_id,
                            model_.max_dspark_slots(), r->cancelled, r->temperature);
                        if (r->grammar_constraining()) any_grammar = true;
                        if (r->temperature > 0.0f || r->think_tracker.may_trigger_within(model_.draft_k + 1) || r->dry_tracker.is_armed()) {
                            any_stochastic = true;
                        }
                    }
                    int max_k_slot = model_.effective_batch_draft_k(B, model_.draft_k, any_stochastic);
                    int max_rows = std::min(kSampledVerifyMaxRows, max_packed_verify_tokens_compat(model_));
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[dec_indices[b]];
                        auto ep = r->elastic_ctrl.plan_width(
                            B, max_k_slot, h_reqs[(size_t)b].rem_tokens, h_reqs[(size_t)b].ctx_rem,
                            any_stochastic, max_rows, true);
                        h_reqs[(size_t)b].desired_k = ep.width;
                    }
                    auto plan = build_heterogeneous_packed_plan(h_reqs, max_k_slot, max_rows);
                    if (plan.any_speculating) {
                        bool blocks_ok = true;
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[dec_indices[b]];
                            if (!ensure_blocks(r->slot_id, r->pos + plan.slot_lens[(size_t)b])) {
                                blocks_ok = false;
                                break;
                            }
                        }
                        if (blocks_ok) {
                            int32_t drafts[kMaxDFlash2Slots][kMaxDraftTokens] = {};
                            DraftTokenDist h_batch_q[kMaxDFlash2Slots * kMaxDraftTokens] = {};
                            std::vector<std::vector<std::pair<double, int32_t>>> b_q_vecs[kMaxDFlash2Slots];
                            const std::vector<std::vector<std::pair<double, int32_t>>>* b_q_ptrs[kMaxDFlash2Slots] = {};
                            auto t_het0 = std::chrono::steady_clock::now();
                            bool any_drafted = false;
                            for (int b = 0; b < B; ++b) {
                                int kb = plan.slot_k[(size_t)b];
                                if (kb <= 0) continue;
                                auto& r = active[dec_indices[b]];
                                int got = 0;
                                bool drafted_sampled = false;
                                if constexpr (requires(ModelT& m, const DFlash2SelectParams& sp, int32_t* d, DraftTokenDist* q) {
                                    { m.supports_mtp_sampled_draft() } -> std::convertible_to<bool>;
                                    m.draft_mtp_sampled_tokens(0, 0, 1, sp, d, q, 0);
                                }) {
                                    if (r->temperature > 0.0f && model_.supports_mtp_sampled_draft() && !r->grammar_active()) {
                                        DFlash2SelectParams sel_p{};
                                        sel_p.inv_temp = 1.0f / r->temperature;
                                        sel_p.top_p = r->top_p;
                                        sel_p.top_k = r->top_k;
                                        sel_p.min_p = r->min_p;
                                        sel_p.softcap = model_.cfg.final_logit_softcapping;
                                        sel_p.keyed_seed = (static_cast<uint64_t>(r->rng()) << 32) | static_cast<uint64_t>(r->rng());
                                        got = model_.draft_mtp_sampled_tokens(
                                            r->last_tok, r->pos, kb, sel_p, drafts[b],
                                            h_batch_q + (size_t)b * kMaxDraftTokens, r->slot_id);
                                        if (got > 0) {
                                            b_q_vecs[b] = draft_token_dists_to_vec(h_batch_q + (size_t)b * kMaxDraftTokens, got);
                                            b_q_ptrs[b] = &b_q_vecs[b];
                                            drafted_sampled = true;
                                        }
                                    }
                                }
                                if (!drafted_sampled) {
                                    got = try_draft_tokens_compat(model_, r->last_tok, r->pos, kb, drafts[b], r->slot_id);
                                }
                                if (got < 0) got = 0;
                                if (got > kb) got = kb;
                                if (r->grammar_active() && got > 0) {
                                    int32_t trig = r->grammar->trigger_token_id();
                                    for (int j = 0; j < got; ++j) {
                                        if (drafts[b][j] == trig) {
                                            got = 0;
                                            break;
                                        }
                                    }
                                }
                                plan.slot_k[(size_t)b] = got;
                                plan.slot_lens[(size_t)b] = got + 1;
                                if (got > 0) any_drafted = true;
                            }
                            if (any_drafted) {
                                int total_rows = 0;
                                int32_t verify_in[kSampledVerifyMaxRows] = {};
                                int32_t verify_out[kSampledVerifyMaxRows] = {};
                                int32_t h_slots[kMaxDFlash2Slots] = {};
                                int32_t h_pos[kMaxDFlash2Slots] = {};
                                for (int b = 0; b < B; ++b) {
                                    auto& r = active[dec_indices[b]];
                                    plan.slot_offsets[(size_t)b] = total_rows;
                                    h_slots[b] = r->slot_id;
                                    h_pos[b] = r->pos;
                                    verify_in[total_rows] = r->last_tok;
                                    for (int j = 0; j < plan.slot_k[(size_t)b]; ++j) {
                                        verify_in[total_rows + j + 1] = drafts[b][j];
                                    }
                                    if (!any_stochastic && plan.slot_k[(size_t)b] > 0 &&
                                        r->dry_tracker.may_penalize_block(drafts[b], plan.slot_k[(size_t)b])) {
                                        any_stochastic = true;
                                    }
                                    total_rows += plan.slot_lens[(size_t)b];
                                }
                                int min_pos = h_pos[0];
                                for (int b = 1; b < B; ++b) min_pos = std::min(min_pos, h_pos[b]);
                                int common_pages = use_inplace_cache ? 0
                                    : compute_common_prefix_pages(slot_blocks, h_slots, B, min_pos, model_.cfg.rel_extent);
                                model_.set_common_prefix_pages(common_pages);
                                const bool use_logits_path = any_stochastic || any_grammar;
                                if (!use_logits_path) {
                                    model_.forward_batch_verify_ragged_greedy(
                                        verify_in, h_slots, h_pos, plan.slot_lens.data(), B, verify_out);
                                } else {
                                    model_.forward_batch_verify_ragged_logits(
                                        verify_in, h_slots, h_pos, plan.slot_lens.data(), B, verify_logits);
                                }
                                const size_t V = (size_t)model_.cfg.unpadded_vocab_size;
                                double round_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_het0).count();
                                int32_t c_counts[kMaxDFlash2Slots], c_starts[kMaxDFlash2Slots], c_slots[kMaxDFlash2Slots], c_aux_offs[kMaxDFlash2Slots];
                                int32_t rb_lens[kMaxDFlash2Slots], rb_slots[kMaxDFlash2Slots];
                                int c_n = 0;
                                int rb_n = 0;
                                std::vector<std::pair<int32_t, float>> dry_pens;
                                for (int b = B - 1; b >= 0; --b) {
                                    auto& r = active[dec_indices[b]];
                                    const int kb = plan.slot_k[(size_t)b];
                                    const int Lb = plan.slot_lens[(size_t)b];
                                    const int off = plan.slot_offsets[(size_t)b];
                                    int acc = 0;
                                    int32_t next_tok = 0;
                                    if (!use_logits_path) {
                                        for (int j = 0; j < kb; ++j) {
                                            if (verify_out[off + j] == drafts[b][j]) ++acc;
                                            else break;
                                        }
                                        next_tok = verify_out[off + acc];
                                    } else if (kb == 0) {
                                        float* row_logits = verify_logits.data() + (size_t)off * V;
                                        if (r->grammar_constraining()) {
                                            r->grammar->apply_mask(row_logits, model_.cfg.unpadded_vocab_size);
                                        }
                                        float tb = r->think_tracker.end_message_bias();
                                        int32_t btok = (tb > 0.0f) ? r->think_tracker.end_message_id : -1;
                                        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
                                        if (r->dry_tracker.is_armed()) {
                                            r->dry_tracker.compute_penalties(nullptr, 0, dry_pens);
                                            if (!dry_pens.empty()) dp = &dry_pens;
                                        }
                                        next_tok = sample_token(
                                            row_logits, model_.cfg.unpadded_vocab_size,
                                            r->temperature, r->top_p, r->rng,
                                            model_.cfg.final_logit_softcapping,
                                            btok, tb, r->top_k, r->min_p, dp);
                                    } else {
                                        float* row_logits = verify_logits.data() + (size_t)off * V;
                                        auto sr = speculative_verify_sequence(
                                            row_logits, kb, model_.cfg.unpadded_vocab_size, drafts[b],
                                            r->temperature, r->top_p, r->rng,
                                            model_.cfg.final_logit_softcapping,
                                            b_q_ptrs[b], &r->think_tracker, r->top_k, r->min_p, &r->dry_tracker);
                                        acc = sr.accepted;
                                        next_tok = sr.next_token;
                                    }
                                    int rem_b = r->max_tokens - r->generated;
                                    int emitted = std::min(acc + 1, std::max(1, rem_b));
                                    if (kb > 0) {
                                        r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                                        r->spec_drafted.fetch_add(kb, std::memory_order_relaxed);
                                        r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                                        r->elastic_ctrl.observe_spec_round(B, kb, acc, emitted, round_ms);
                                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                                    } else {
                                        r->elastic_ctrl.observe_plain_step(B, round_ms);
                                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                                    }
                                    if (emitted < Lb) {
                                        rb_lens[rb_n] = emitted;
                                        rb_slots[rb_n] = r->slot_id;
                                        ++rb_n;
                                    }
                                    if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                                        slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + Lb);
                                        slot_inplace_toks[r->slot_id].insert(
                                            slot_inplace_toks[r->slot_id].end(),
                                            verify_in + off,
                                            verify_in + off + emitted);
                                    }
                                    c_counts[c_n] = emitted;
                                    c_starts[c_n] = r->pos;
                                    c_slots[c_n] = r->slot_id;
                                    c_aux_offs[c_n] = off;
                                    ++c_n;
                                    slot_dspark_written[r->slot_id] = r->pos + emitted;
                                    bool done = false;
                                    for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                                        r->think_tracker.on_token(drafts[b][j]);
                                        r->dry_tracker.on_token(drafts[b][j]);
                                        if (r->grammar) r->grammar->on_token(drafts[b][j]);
                                        r->push_token(drafts[b][j]);
                                        r->generated++;
                                        if (tok_.is_stop_token(drafts[b][j])) done = true;
                                    }
                                    if (!done && r->generated < r->max_tokens) {
                                        r->last_tok = next_tok;
                                        r->think_tracker.on_token(r->last_tok);
                                        r->dry_tracker.on_token(r->last_tok);
                                        if (r->grammar) r->grammar->on_token(r->last_tok);
                                        r->push_token(r->last_tok);
                                        r->generated++;
                                        if (tok_.is_stop_token(r->last_tok)) done = true;
                                    }
                                    r->pos += emitted;
                                    publish_slot(r, kb > 0);
                                    if (done || r->generated >= r->max_tokens || r->cancelled.load(std::memory_order_relaxed)) {
                                        r->mark_done();
                                        release_slot(r->slot_id);
                                        active.erase(active.begin() + (ptrdiff_t)dec_indices[b]);
                                    }
                                }
                                if (rb_n > 0) {
                                    model_.rollback_conv_states_batch(rb_lens, rb_slots, rb_n);
                                }
                                if (c_n > 0) {
                                    model_.commit_dspark_context_batch(c_counts, c_starts, c_slots, c_aux_offs, c_n);
                                }
                                continue;
                            }
                        }
                    }
                    skip_batched_spec = true;
                }
                }
                if (!skip_batched_spec) {
                bool all_ds = true;
                bool any_stochastic = false;
                int min_rem = 1000000;
                int min_ctx_rem = 1000000;
                for (int b = 0; b < B; ++b) {
                    auto& r = active[dec_indices[b]];
                    if (r->grammar_constraining() ||
                        (!model_.dflash2_dir.empty() &&
                         (!slot_dspark_valid[r->slot_id] || slot_dspark_written[r->slot_id] != r->pos)) ||
                        !can_use_speculative_slot(r->dspark_ready, model_.draft_k, r->slot_id,
                                                  model_.max_dspark_slots(), r->cancelled, r->temperature)) {
                        all_ds = false;
                        break;
                    }
                    if (r->temperature > 0.0f || r->think_tracker.may_trigger_within(model_.draft_k + 1)) any_stochastic = true;
                    min_rem = std::min(min_rem, r->max_tokens - r->generated);
                    min_ctx_rem = std::min(min_ctx_rem, std::max(0, model_.max_seq_len - r->pos - 1));
                }
                int eff_rem = std::min((B > 1 && min_rem >= 1) ? model_.draft_k : min_rem, min_ctx_rem);
                int batch_k = select_batch_verify_k(!model_.dflash2_dir.empty(), B, model_.draft_k, eff_rem, model_.max_batch_tokens);
                if constexpr (requires(const ModelT& m) { m.effective_batch_draft_k(B, batch_k, any_stochastic); }) {
                    batch_k = model_.effective_batch_draft_k(B, batch_k, any_stochastic);
                } else if constexpr (requires(const ModelT& m) { m.effective_batch_draft_k(B, batch_k); }) {
                    batch_k = model_.effective_batch_draft_k(B, batch_k);
                }
                if (all_ds && batch_k >= 1) {
                    int elastic_batch_k = batch_k;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[dec_indices[b]];
                        ensure_elastic_ctrl(r);
                        int rem_b = std::max(1, r->max_tokens - r->generated);
                        int ctx_b = std::max(0, model_.max_seq_len - r->pos - 1);
                        auto ep = r->elastic_ctrl.plan_width(
                            B, batch_k, rem_b, ctx_b, any_stochastic, model_.max_batch_tokens);
                        elastic_batch_k = std::min(elastic_batch_k, ep.width);
                    }
                    batch_k = elastic_batch_k;
                }
                if (all_ds && batch_k >= 1 && B <= kMaxDFlash2Slots && B * (batch_k + 1) <= kSampledVerifyMaxRows) {
                    int L = batch_k + 1;
                    int32_t drafts[kMaxDFlash2Slots][kMaxDraftTokens];
                    int32_t verify_in[kSampledVerifyMaxRows], verify_out[kSampledVerifyMaxRows];
                    int32_t h_slots[kMaxDFlash2Slots], h_pos[kMaxDFlash2Slots];
                    bool blocks_ok = true;
                    for (int b = 0; b < B; ++b) {
                        if (!ensure_blocks(active[dec_indices[b]]->slot_id, active[dec_indices[b]]->pos + L)) { blocks_ok = false; break; }
                    }
                    if (blocks_ok) {
                    bool is_df2 = !model_.dflash2_dir.empty();
                    int32_t h_anchors[kMaxDFlash2Slots];
                    DFlash2SelectParams h_sel_params[kMaxDFlash2Slots];
                    DraftTokenDist h_batch_q[kMaxDFlash2Slots * kMaxDraftTokens];
                    int32_t flat_drafts[kMaxDFlash2Slots * kMaxDraftTokens];
                    float confs[kMaxDFlash2Slots * kMaxDraftTokens];
                    std::vector<std::vector<std::pair<double, int32_t>>> b_q_vecs[kMaxDFlash2Slots];
                    const std::vector<std::vector<std::pair<double, int32_t>>>* b_q_ptrs[kMaxDFlash2Slots] = {};
                    int max_seq_pos = 0;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[dec_indices[b]];
                        h_slots[b] = r->slot_id;
                        h_pos[b] = r->pos;
                        if (r->pos > max_seq_pos) max_seq_pos = r->pos;
                        h_anchors[b] = r->last_tok;
                        h_sel_params[b] = {};
                        h_sel_params[b].softcap = model_.cfg.final_logit_softcapping;
                        if (is_df2 && r->temperature > 0.0f) {
                            h_sel_params[b].inv_temp = 1.0f / r->temperature;
                            h_sel_params[b].top_p = r->top_p;
                            h_sel_params[b].top_k = r->top_k;
                            h_sel_params[b].min_p = r->min_p;
                            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                            for (int j = 0; j < batch_k; ++j) h_sel_params[b].u[j] = udist(r->rng);
                        } else {
                            h_sel_params[b].inv_temp = 0.0f;
                            h_sel_params[b].top_p = 1.0f;
                            h_sel_params[b].top_k = 0;
                        }
                    }
                    static const bool vcap_enabled = !(getenv("WARPGRID_DFLASH2_VCAP") != nullptr && atoi(getenv("WARPGRID_DFLASH2_VCAP")) == 0);
                    static const int force_verify_k = (getenv("WARPGRID_BATCH_K") != nullptr) ? atoi(getenv("WARPGRID_BATCH_K")) : 0;
                    int draft_k_batch = is_df2 ? std::min(model_.draft_k, std::max(batch_k, 1)) : batch_k;
                    auto t_vcap_batch0 = std::chrono::steady_clock::now();
                    if (is_df2 && B > 1) {
                        model_.draft_tokens_batch(
                            h_anchors, h_pos, h_slots, B, draft_k_batch,
                            flat_drafts, any_stochastic ? h_sel_params : nullptr,
                            h_batch_q);
                        if (force_verify_k > 0) {
                            batch_k = std::min(batch_k, force_verify_k);
                        } else if (vcap_enabled && draft_k_batch > 1 && should_use_batch_vcap(is_df2, B, any_stochastic)) {
                            for (int b = 0; b < B; ++b) {
                                for (int j = 0; j < draft_k_batch; ++j) {
                                    confs[(size_t)b * draft_k_batch + j] = h_batch_q[(size_t)b * draft_k_batch + j].pre_conf;
                                }
                            }
                            int vk = select_vcap_verify_k(B, batch_k, eff_rem, model_.max_batch_tokens, confs, draft_k_batch, max_seq_pos, model_.tp_size, &vcap_cost_tracker);
                            batch_k = select_adaptive_batch_verify_k(is_df2, B, vk);
                        } else {
                            batch_k = select_adaptive_batch_verify_k(is_df2, B, batch_k);
                        }
                        L = batch_k + 1;
                        for (int b = 0; b < B; ++b) {
                            verify_in[b * L + 0] = h_anchors[b];
                            for (int j = 0; j < batch_k; ++j) {
                                drafts[b][j] = flat_drafts[(size_t)b * draft_k_batch + j];
                                verify_in[b * L + j + 1] = drafts[b][j];
                            }
                            if (active[dec_indices[b]]->temperature > 0.0f) {
                                b_q_vecs[b] = draft_token_dists_to_vec(h_batch_q + (size_t)b * draft_k_batch, batch_k);
                                b_q_ptrs[b] = &b_q_vecs[b];
                            }
                        }
                    } else {
                        bool skip_b1_pre_draft = false;
                        if (is_df2 && B == 1 && vcap_enabled && force_verify_k <= 0) {
                            auto& r0 = active[dec_indices[0]];
                            if (should_probe_vcap_t1(true, true, force_verify_k, r0->pos, vcap_cost_tracker)) {
                                vcap_cost_tracker.mark_t1_probed(r0->pos);
                                skip_b1_pre_draft = true;
                                batch_k = 0;
                            } else if (r0->df2_bypass_guard.should_skip_spec()) {
                                r0->df2_bypass_guard.on_skipped_step();
                                skip_b1_pre_draft = true;
                                batch_k = 0;
                            }
                        }
                        if (!skip_b1_pre_draft) {
                        int max_non_df2_k = 0;
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[dec_indices[b]];
                            if (is_df2 && r->temperature > 0.0f) {
                                model_.draft_tokens(r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id,
                                                    &h_sel_params[b], h_batch_q + (size_t)b * draft_k_batch);
                            } else if (is_df2) {
                                model_.draft_tokens(r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id,
                                                    nullptr, h_batch_q + (size_t)b * draft_k_batch);
                            } else {
                                int got = try_draft_tokens_compat(model_, r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id);
                                if (got < 0) got = 0;
                                if (got > draft_k_batch) got = draft_k_batch;
                                for (int j = got; j < draft_k_batch; ++j) drafts[b][j] = r->last_tok;
                                if (got > max_non_df2_k) max_non_df2_k = got;
                            }
                        }
                        double b_draft_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_vcap_batch0).count();
                        if (!is_df2) {
                            batch_k = std::min(batch_k, max_non_df2_k);
                            L = batch_k + 1;
                        }
                        if (is_df2) {
                            if (force_verify_k > 0) {
                                batch_k = std::min(draft_k_batch, force_verify_k);
                            } else if (vcap_enabled && draft_k_batch > 1) {
                                for (int b = 0; b < B; ++b) {
                                    for (int j = 0; j < draft_k_batch; ++j) {
                                        confs[(size_t)b * draft_k_batch + j] = h_batch_q[(size_t)b * draft_k_batch + j].pre_conf;
                                    }
                                }
                                batch_k = select_vcap_verify_k(B, draft_k_batch, eff_rem, model_.max_batch_tokens, confs, draft_k_batch, max_seq_pos, model_.tp_size, &vcap_cost_tracker, B == 1, b_draft_ms);
                                if (B == 1 && batch_k <= 0) {
                                    active[dec_indices[0]]->df2_bypass_guard.observe_bypass();
                                }
                            }
                            L = batch_k + 1;
                        }
                        if (batch_k > 0) {
                            for (int b = 0; b < B; ++b) {
                                auto& r = active[dec_indices[b]];
                                verify_in[b * L + 0] = r->last_tok;
                                for (int j = 0; j < batch_k; ++j) verify_in[b * L + j + 1] = drafts[b][j];
                                if (is_df2 && r->temperature > 0.0f) {
                                    b_q_vecs[b] = draft_token_dists_to_vec(h_batch_q + (size_t)b * draft_k_batch, batch_k);
                                    b_q_ptrs[b] = &b_q_vecs[b];
                                }
                            }
                        }
                        }
                    }
                    if (batch_k > 0) {
                        for (int b = 0; b < B && batch_k > 0; ++b) {
                            auto& rb = active[dec_indices[b]];
                            if (rb->grammar_active()) {
                                int32_t trig = rb->grammar->trigger_token_id();
                                if (rb->last_tok == trig) {
                                    batch_k = 0;
                                    break;
                                }
                                for (int j = 0; j < batch_k; ++j) {
                                    if (drafts[b][j] == trig) {
                                        batch_k = 0;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (batch_k > 0) {
                    SpecVerifyResult batch_sr[kMaxDFlash2Slots];
                    if (!any_stochastic) {
                        for (int b = 0; b < B; ++b) {
                            if (active[dec_indices[b]]->dry_tracker.may_penalize_block(drafts[b], batch_k)) {
                                any_stochastic = true;
                                break;
                            }
                        }
                    }
                    int min_pos = h_pos[0];
                    for (int b = 1; b < B; ++b) min_pos = std::min(min_pos, h_pos[b]);
                    int common_pages = use_inplace_cache ? 0
                        : compute_common_prefix_pages(slot_blocks, h_slots, B, min_pos, model_.cfg.rel_extent);
                    model_.set_common_prefix_pages(common_pages);
                    if (!any_stochastic) {
                        model_.forward_batch_verify_greedy(verify_in, h_slots, h_pos, B, L, verify_out);
                    } else {
                        float b_temps[kMaxDFlash2Slots], b_top_ps[kMaxDFlash2Slots], b_min_ps[kMaxDFlash2Slots];
                        int b_top_ks[kMaxDFlash2Slots];
                        std::mt19937* b_rngs[kMaxDFlash2Slots];
                        const ThinkingBudgetTracker* b_thinks[kMaxDFlash2Slots];
                        const DryRepetitionTracker* b_drys[kMaxDFlash2Slots];
                        for (int b = 0; b < B; ++b) {
                            auto& rb = active[dec_indices[b]];
                            b_temps[b] = rb->temperature;
                            b_top_ps[b] = rb->top_p;
                            b_min_ps[b] = rb->min_p;
                            b_top_ks[b] = rb->top_k;
                            b_rngs[b] = &rb->rng;
                            b_thinks[b] = &rb->think_tracker;
                            b_drys[b] = &rb->dry_tracker;
                        }
                        model_.forward_batch_verify_sampled(
                            verify_in, h_slots, h_pos, B, L,
                            b_temps, b_top_ps, b_rngs, b_thinks, batch_sr,
                            b_top_ks, is_df2 ? b_q_ptrs : nullptr, b_min_ps, b_drys);
                    }

                    int32_t c_counts[kMaxDFlash2Slots], c_starts[kMaxDFlash2Slots], c_slots[kMaxDFlash2Slots], c_aux_offs[kMaxDFlash2Slots];
                    int32_t rb_lens[kMaxDFlash2Slots], rb_slots[kMaxDFlash2Slots];
                    int c_n = 0;
                    int rb_n = 0;
                    double batch_round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap_batch0).count();
                    std::shared_ptr<RequestState> b0_req = (B == 1) ? active[dec_indices[0]] : nullptr;
                    int b0_emitted = 0;
                    for (int b = B - 1; b >= 0; --b) {
                        auto& r = active[dec_indices[b]];
                        int acc = 0;
                        int32_t next_tok = 0;
                        if (!any_stochastic) {
                            for (int j = 0; j < batch_k; ++j) {
                                if (verify_out[b * L + j] == drafts[b][j]) ++acc;
                                else break;
                            }
                            next_tok = verify_out[b * L + acc];
                        } else {
                            acc = batch_sr[b].accepted;
                            next_tok = batch_sr[b].next_token;
                        }
                        int rem_b = r->max_tokens - r->generated;
                        int emitted = std::min(acc + 1, std::max(1, rem_b));
                        if (b == 0) b0_emitted = emitted;
                        r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                        r->spec_drafted.fetch_add(batch_k, std::memory_order_relaxed);
                        r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                        r->elastic_ctrl.observe_spec_round(B, batch_k, acc, emitted, batch_round_ms);
                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                        if (!model_.dflash2_dir.empty()) r->used_dflash2.store(true, std::memory_order_relaxed);
                        if (emitted < L) {
                            rb_lens[rb_n] = emitted;
                            rb_slots[rb_n] = r->slot_id;
                            ++rb_n;
                        }
                        if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                            slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + L);
                            slot_inplace_toks[r->slot_id].insert(
                                slot_inplace_toks[r->slot_id].end(),
                                verify_in + b * L,
                                verify_in + b * L + emitted);
                        }
                        c_counts[c_n] = emitted;
                        c_starts[c_n] = r->pos;
                        c_slots[c_n] = r->slot_id;
                        c_aux_offs[c_n] = b * L;
                        ++c_n;
                        slot_dspark_written[r->slot_id] = r->pos + emitted;
                        bool done = false;
                        for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                            r->think_tracker.on_token(drafts[b][j]);
                            r->dry_tracker.on_token(drafts[b][j]);
                            if (r->grammar) r->grammar->on_token(drafts[b][j]);
                            r->push_token(drafts[b][j]);
                            r->generated++;
                            if (tok_.is_stop_token(drafts[b][j])) done = true;
                        }
                        if (!done && r->generated < r->max_tokens) {
                            r->last_tok = next_tok;
                            r->think_tracker.on_token(r->last_tok);
                            r->dry_tracker.on_token(r->last_tok);
                            if (r->grammar) r->grammar->on_token(r->last_tok);
                            r->push_token(r->last_tok);
                            r->generated++;
                            if (tok_.is_stop_token(r->last_tok)) done = true;
                        }
                        r->pos += emitted;
                        publish_slot(r, true);
                        if (done || r->generated >= r->max_tokens) {
                            r->mark_done();
                            release_slot(r->slot_id);
                            active.erase(active.begin() + (ptrdiff_t)dec_indices[b]);
                        }
                    }
                    if (rb_n > 0) {
                        model_.rollback_conv_states_batch(rb_lens, rb_slots, rb_n);
                    }
                    if (c_n > 0) {
                        model_.commit_dspark_context_batch(c_counts, c_starts, c_slots, c_aux_offs, c_n);
                    }
                    if (is_df2) {
                        double round_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_vcap_batch0).count();
                        if (round_ms >= 0.5) {
                            vcap_cost_tracker.observe(B, L, max_seq_pos, round_ms, model_.tp_size);
                            if (B == 1 && b0_req && vcap_enabled && force_verify_k <= 0 &&
                                vcap_cost_tracker.has_entry(1, 1, max_seq_pos)) {
                                double t1_ms = vcap_cost_tracker.cost_ms(1, 1, max_seq_pos, model_.tp_size);
                                b0_req->df2_bypass_guard.observe_spec_round(b0_emitted, round_ms, t1_ms);
                            }
                        }
                    }
                    continue;
                    } // if (batch_k > 0)
                    }
                }
                }
            }

            // 4. Parallel continuous-batching decode step across ALL ready-to-decode sequences!
            // When prefilling slots are interleaved, run up to 4 decode steps per chunk so newly
            // finished cache-hit requests emit their first visible token immediately and stream smoothly.
            int decode_burst = (any_prefilling && (active.size() - dec_indices.size()) <= 1) ? 4 : 1;
            for (int step = 0; step < decode_burst; ++step) {
                std::vector<size_t> batch_idx;
                batch_idx.reserve(active.size());
                for (size_t i = 0; i < active.size(); ++i) {
                    if (active[i]->prefill_done) batch_idx.push_back(i);
                }
                for (int k = (int)batch_idx.size() - 1; k >= 0; --k) {
                    auto& r = active[batch_idx[k]];
                    if (r->cancelled.load(std::memory_order_relaxed)) {
                        finish_active_at(batch_idx[k]);
                        batch_idx.erase(batch_idx.begin() + k);
                        for (size_t m = (size_t)k; m < batch_idx.size(); ++m) batch_idx[m]--;
                        continue;
                    }
                    if (!ensure_blocks(r->slot_id, r->pos + 1)) {
                        finish_active_at(batch_idx[k], "KV cache block pool exhausted",
                                         503, "server_error", "kv_cache_exhausted", false);
                        batch_idx.erase(batch_idx.begin() + k);
                        for (size_t m = (size_t)k; m < batch_idx.size(); ++m) batch_idx[m]--;
                    }
                }
                if (batch_idx.empty()) break;
                int B = (int)batch_idx.size();
                std::vector<int32_t> h_toks(B), h_slots(B), h_pos(B), h_out(B);
                std::vector<uint8_t> keep_ds(B, 0);
                bool any_stochastic = false;
                bool any_grammar = false;
                const bool has_mtp_tap_ring = supports_mtp_tap_ring_compat(model_);
                for (int b = 0; b < B; ++b) {
                    auto& r = active[batch_idx[b]];
                    keep_ds[b] = (!r->grammar_constraining() && r->dspark_ready && r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0 &&
                                  B <= model_.max_batch_tokens &&
                                  slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == r->pos) ? 1 : 0;
                    if (!keep_ds[b] && !has_mtp_tap_ring) {
                        r->dspark_ready = false;
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                    }
                    if (r->grammar_constraining()) any_grammar = true;
                    if (r->temperature > 0.0f || r->think_tracker.end_message_bias() > 0.0f || r->dry_tracker.is_armed()) any_stochastic = true;
                    h_toks[b] = r->last_tok;
                    h_slots[b] = r->slot_id;
                    h_pos[b] = r->pos;
                }
                int min_pos = h_pos[0];
                for (int b = 1; b < B; ++b) min_pos = std::min(min_pos, h_pos[b]);
                int common_pages = use_inplace_cache ? 0
                    : compute_common_prefix_pages(slot_blocks, h_slots.data(), B, min_pos, model_.cfg.rel_extent);
                model_.set_common_prefix_pages(common_pages);
                auto run_logits_decode = [&]() {
                    model_.forward_batch_decode_logits(h_toks.data(), h_slots.data(), h_pos.data(), B, verify_logits);
                    const size_t V = (size_t)model_.cfg.unpadded_vocab_size;
                    std::vector<std::pair<int32_t, float>> dry_pens;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[batch_idx[b]];
                        float* row_logits = verify_logits.data() + (size_t)b * V;
                        if (r->grammar_constraining()) {
                            r->grammar->apply_mask(row_logits, model_.cfg.unpadded_vocab_size);
                        }
                        float tb = r->think_tracker.end_message_bias();
                        int32_t btok = (tb > 0.0f) ? r->think_tracker.end_message_id : -1;
                        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
                        if (r->dry_tracker.is_armed()) {
                            r->dry_tracker.compute_penalties(nullptr, 0, dry_pens);
                            if (!dry_pens.empty()) dp = &dry_pens;
                        }
                        h_out[b] = sample_token(row_logits,
                                                model_.cfg.unpadded_vocab_size,
                                                r->temperature, r->top_p, r->rng,
                                                model_.cfg.final_logit_softcapping,
                                                btok, tb, r->top_k, r->min_p, dp);
                    }
                };
                auto t_plain0 = std::chrono::steady_clock::now();
                if (!any_stochastic && !any_grammar) {
                    model_.forward_batch_decode_greedy(h_toks.data(), h_slots.data(), h_pos.data(), B, h_out.data());
                } else if constexpr (requires(ModelT& m,
                                              const int32_t* t, const int32_t* s, const int32_t* p, int n,
                                              const float* temps, const float* top_ps, std::mt19937* const* rngs,
                                              const ThinkingBudgetTracker* const* thinks, int32_t* out,
                                              const int* top_ks, const float* min_ps,
                                              const DryRepetitionTracker* const* drys) {
                    m.forward_batch_decode_sampled(t, s, p, n, temps, top_ps, rngs, thinks, out, top_ks, min_ps, drys);
                }) {
                    if (!any_grammar) {
                        std::vector<float> b_temps(B), b_top_ps(B), b_min_ps(B);
                        std::vector<int> b_top_ks(B);
                        std::vector<std::mt19937*> b_rngs(B);
                        std::vector<const ThinkingBudgetTracker*> b_thinks(B);
                        std::vector<const DryRepetitionTracker*> b_drys(B);
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[batch_idx[b]];
                            b_temps[b] = r->temperature;
                            b_top_ps[b] = r->top_p;
                            b_min_ps[b] = r->min_p;
                            b_top_ks[b] = r->top_k;
                            b_rngs[b] = &r->rng;
                            b_thinks[b] = (r->think_tracker.end_message_bias() > 0.0f) ? &r->think_tracker : nullptr;
                            b_drys[b] = r->dry_tracker.is_armed() ? &r->dry_tracker : nullptr;
                        }
                        model_.forward_batch_decode_sampled(
                            h_toks.data(), h_slots.data(), h_pos.data(), B,
                            b_temps.data(), b_top_ps.data(), b_rngs.data(), b_thinks.data(),
                            h_out.data(), b_top_ks.data(), b_min_ps.data(), b_drys.data());
                    } else {
                        run_logits_decode();
                    }
                } else {
                    run_logits_decode();
                }
                for (int b = 0; b < B; ++b) {
                    if (keep_ds[b]) {
                        model_.commit_dspark_context(1, h_pos[b], h_slots[b], b);
                        slot_dspark_written[h_slots[b]] = h_pos[b] + 1;
                    } else if (has_mtp_tap_ring) {
                        slot_dspark_written[h_slots[b]] = h_pos[b] + 1;
                    }
                }
                double plain_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_plain0).count();
                if (model_.draft_k > 0) {
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[batch_idx[b]];
                        ensure_elastic_ctrl(r);
                        r->elastic_ctrl.observe_plain_step(B, plain_ms);
                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                    }
                }
                if (B == 1 && !model_.dflash2_dir.empty()) {
                    if (plain_ms >= 0.5) {
                        vcap_cost_tracker.observe(1, 1, h_pos[0], plain_ms, model_.tp_size);
                    }
                }

                for (int b = B - 1; b >= 0; --b) {
                    size_t ai = batch_idx[b];
                    auto& r = active[ai];
                    if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                        slot_inplace_toks[r->slot_id].push_back(h_toks[b]);
                    }
                    if (r->cancelled) {
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)ai);
                        continue;
                    }
                    r->last_tok = h_out[b];
                    r->think_tracker.on_token(r->last_tok);
                    r->dry_tracker.on_token(r->last_tok);
                    if (r->grammar) r->grammar->on_token(r->last_tok);
                    r->pos += 1;
                    r->generated += 1;
                    r->push_token(r->last_tok);
                    publish_slot(r, false);
                    if (tok_.is_stop_token(r->last_tok) || r->generated >= r->max_tokens) {
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)ai);
                    }
                }
            }
        }
        if (stop_worker_) {
            drain_all_requests("server shutting down", 503, "server_error", "service_unavailable");
        }
        }, [&](const std::string& reason) {
            if constexpr (requires { model_.abort_tp(); }) {
                model_.abort_tp();
            }
            if (admitting_req) {
                auto r = std::move(admitting_req);
                metrics_.on_dequeue();
                r->mark_done(reason, 503, "server_error", "worker_unhealthy");
            }
            while (!active.empty()) {
                auto r = std::move(active.back());
                active.pop_back();
                if (r) {
                    if (r->slot_id >= 0) metrics_.clear_slot(r->slot_id);
                    r->mark_done(reason, 503, "server_error", "worker_unhealthy");
                }
            }
            drain_pending_requests(sched_mu_, pending_, reason, 503, "server_error", "worker_unhealthy");
            drain_pending_reap_requests(reason);
        });
    }

    void handle_reap_profile(socket_t fd, bool reset, const std::string& cors) override {
        bool supported = false;
        if constexpr (requires { model_.supports_reap_profile(); }) {
            supported = model_.supports_reap_profile();
        }
        if (!supported) {
            send_json(fd, 404, "{\"error\":\"reap profiling not enabled\"}", cors);
            return;
        }
        if (!is_healthy() || stop_worker_.load(std::memory_order_acquire)) {
            send_json(fd, 503,
                      format_openai_error_json(unhealthy_reason(), "server_error", "worker_unhealthy"),
                      cors);
            return;
        }
        auto rr = std::make_shared<ReapDumpRequest>();
        rr->reset = reset;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (stop_worker_.load(std::memory_order_acquire)) {
                send_json(fd, 503,
                          format_openai_error_json("server shutting down", "server_error", "service_unavailable"),
                          cors);
                return;
            }
            if (!is_healthy()) {
                send_json(fd, 503,
                          format_openai_error_json(unhealthy_reason(), "server_error", "worker_unhealthy"),
                          cors);
                return;
            }
            pending_reap_.push_back(rr);
        }
        sched_cv_.notify_one();
        {
            std::unique_lock<std::mutex> rlk(rr->mu);
            rr->cv.wait(rlk, [&]() { return rr->done; });
        }
        if (!rr->error.empty()) {
            send_json(fd, 500, std::string("{\"error\":") + json::escape_str(rr->error) + "}", cors);
            return;
        }
        send_text(fd, 200, "text/tab-separated-values; charset=utf-8", rr->tsv, cors);
    }

    enum class ParseMode { None, Header, Thinking, Content, ToolJson };

    void handle_chat(socket_t fd, const json::Value& req) override {
        bool stream = req.contains("stream") && req["stream"].as_bool(false);
        std::string req_err, req_param;
        if (!validate_chat_request_params(req, req_err, req_param)) {
            metrics_.on_request_error();
            send_json(fd, 400, std::string("{\"error\":{\"message\":") + json::escape_str(req_err) +
                               ",\"type\":\"invalid_request_error\",\"param\":" + json::escape_str(req_param) + "}}");
            return;
        }
        std::vector<std::string> stop_seqs;
        std::string stop_err;
        if (!parse_stop_sequences(req, stop_seqs, stop_err)) {
            metrics_.on_request_error();
            send_json(fd, 400, std::string("{\"error\":{\"message\":") + json::escape_str(stop_err) +
                               ",\"type\":\"invalid_request_error\",\"param\":\"stop\"}}");
            return;
        }
        ResponseFormatConfig rf_cfg;
        std::string rf_err;
        if (!parse_response_format(req, rf_cfg, rf_err)) {
            metrics_.on_request_error();
            send_json(fd, 400, std::string("{\"error\":{\"message\":") + json::escape_str(rf_err) +
                               ",\"type\":\"invalid_request_error\",\"param\":\"response_format\"}}");
            return;
        }
        auto st = std::make_shared<RequestState>();
        st->max_tokens = resolve_requested_max_tokens(req, model_.max_seq_len);
        auto sp = parse_sampling_params(
            req, default_temp_, default_top_p_, default_thinking_budget_, default_top_k_,
            default_min_p_, default_dry_multiplier_, default_dry_base_,
            default_dry_allowed_length_, default_dry_penalty_last_n_);
        st->temperature = sp.temperature;
        st->top_p = sp.top_p;
        st->top_k = sp.top_k;
        st->min_p = sp.min_p;
        st->seed = sp.seed;
        st->rng.seed(st->seed);
        st->think_tracker.budget = sp.thinking_budget;
        st->dry_tracker.multiplier = sp.dry_multiplier;
        st->dry_tracker.base = sp.dry_base;
        st->dry_tracker.allowed_length = sp.dry_allowed_length;
        st->dry_tracker.penalty_last_n = sp.dry_penalty_last_n;
        if (!dry_breaker_table_.empty()) {
            st->dry_tracker.breakers = dry_breaker_table_.data();
            st->dry_tracker.breaker_size = dry_breaker_table_.size();
        }
        st->t_start = std::chrono::steady_clock::now();
        st->start_unix_ns = now_unix_ns();

        int vis_patch = 20;
        int vis_merge = 2;
        if constexpr (requires(const ModelT& m) { m.vision_patch_size(); }) {
            vis_patch = model_.vision_patch_size();
        }
        if constexpr (requires(const ModelT& m) { m.vision_merge_size(); }) {
            vis_merge = model_.vision_merge_size();
        }
        if (!extract_and_preprocess_images(req, st->images, 576, vis_patch, vis_merge)) {
            metrics_.on_request_error();
            send_json(fd, 400, "{\"error\":\"invalid or unsupported image_url (base64 data:image/... URLs only)\"}");
            return;
        }
        if (!st->images.empty() && !model_.has_vision()) {
            metrics_.on_request_error();
            send_json(fd, 400, "{\"error\":\"loaded model checkpoint has no vision encoder\"}");
            return;
        }
        std::vector<int> img_counts;
        img_counts.reserve(st->images.size());
        for (const auto& img : st->images) img_counts.push_back(img.num_tokens());
        st->prompt_ids = tok_.encode_chat(req, img_counts.empty() ? nullptr : &img_counts);
        st->think_tracker.configure(
            tok_.thinking_id, tok_.thinking_end_id, tok_.end_message_id,
            tok_.prompt_opens_thinking(st->prompt_ids));
        if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
            st->think_tracker.configure_muse(
                tok_.muse_start_id, tok_.muse_message_id, tok_.muse_eom_id,
                [this](int32_t id) { return tok_.decode_token(id, false); },
                tok_.prompt_opens_muse_content(st->prompt_ids));
        }
        if (rf_cfg.type != ResponseFormatType::Text) {
            const ToolGrammarMode tg_mode = resolve_tool_grammar_mode(req);
            if (tg_mode != ToolGrammarMode::SkipJsonForToolCall) {
                std::call_once(json_vocab_once_, [&]() { json_vocab_index_.build(tok_); });
                std::string g_err;
                st->grammar = build_request_grammar_matcher(
                    rf_cfg, &json_vocab_index_, tok_, st->prompt_ids, g_err,
                    tg_mode == ToolGrammarMode::JsonOrToolCall);
                if (!st->grammar) {
                    metrics_.on_request_error();
                    send_json(fd, 400, std::string("{\"error\":{\"message\":") + json::escape_str(g_err) +
                                       ",\"type\":\"invalid_request_error\",\"param\":\"response_format\"}}");
                    return;
                }
            }
        }
        if (prefill_scout_.enabled() && st->images.empty()) {
            auto scout_res = prefill_scout_.prune(st->prompt_ids);
            if (scout_res.applied) {
                st->prompt_ids = std::move(scout_res.pruned_tokens);
            }
        }
        if (!st->images.empty()) {
            int expected_img_toks = 0;
            for (int c : img_counts) expected_img_toks += c;
            int actual_img_toks = 0;
            for (int32_t id : st->prompt_ids) {
                if (id == tok_.image_token_id) actual_img_toks++;
            }
            if (actual_img_toks != expected_img_toks) {
                metrics_.on_request_error();
                send_json(fd, 400, "{\"error\":\"image placeholder token count mismatch\"}");
                return;
            }
            std::vector<uint64_t> img_hashes;
            img_hashes.reserve(st->images.size());
            for (const auto& img : st->images) img_hashes.push_back(img.content_hash);
            st->cache_keys = build_multimodal_cache_keys(st->prompt_ids, tok_.image_token_id, img_counts, img_hashes);
        } else {
            st->cache_keys.reserve(st->prompt_ids.size());
            for (int32_t t : st->prompt_ids) st->cache_keys.push_back(static_cast<int64_t>(t));
        }
        int prompt_len = (int)st->prompt_ids.size();
        // Identify system + tool-schema boundary so concurrent agents sharing the same system
        // prompt + tools hit RadixPrefixCache on Turn 1 even when their user/task suffixes diverge.
        // Inkling emits a separate tool_declare message before leading system/developer messages.
        int leading_sys_msgs = 1;
        if (tok_.chat_template == Tokenizer::ChatTemplate::Inkling) {
            int cnt = 0;
            if (req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty()) {
                ++cnt;
            }
            if (req.contains("messages") && req["messages"].is_array()) {
                for (const auto& m : req["messages"].arr) {
                    if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) break;
                    const std::string& role = m["role"].str;
                    if (role == "system" || role == "developer") ++cnt;
                    else break;
                }
            }
            if (cnt > 0) leading_sys_msgs = cnt;
        } else if (tok_.chat_template == Tokenizer::ChatTemplate::Ergo) {
            leading_sys_msgs = ergo_leading_system_message_count(req);
        }
        st->system_checkpoint_pos = find_system_boundary_checkpoint(
            st->prompt_ids, tok_.end_message_id, leading_sys_msgs);
        // Identify message-turn boundary (end of system/history before the final user message)
        // so single-snapshot low-mem mode and persistent SSD prefix cache share long documents across queries!
        if (st->shared_checkpoint_pos == 0) {
            st->shared_checkpoint_pos = find_turn_boundary_checkpoint(st->prompt_ids, tok_.end_message_id);
        }

        int clamped_max_tokens = clamp_max_tokens(prompt_len, st->max_tokens, model_.max_seq_len);
        if (clamped_max_tokens <= 0) {
            metrics_.on_request_error();
            fprintf(stderr, "[warpgrid] req_error 400 prompt=%d exceeds max_seq_len=%d\n",
                    prompt_len, model_.max_seq_len);
            send_json(fd, 400, format_context_length_exceeded_error_json(prompt_len, model_.max_seq_len));
            return;
        }
        st->req_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
        st->max_tokens = clamped_max_tokens;
        const int reserve_ans = parse_reserve_answer_tokens(req, default_reserve_answer_tokens_);
        st->think_tracker.budget = compute_effective_thinking_budget(
            sp.thinking_budget, clamped_max_tokens, reserve_ans);

        bool loop_nudge_applied = false;
        SessionLoopResult session_loop_res;
        if (loop_stop_ && req.contains("messages") && req["messages"].is_array()) {
            session_loop_res = SessionLoopAnalyzer::analyze(req["messages"], loop_tool_threshold_);
            if (session_loop_res.triggered) {
                const char* act_str = loop_action_name(loop_action_);
                fprintf(stderr, "[warpgrid] warn: session_loop req#%llu prompt=%d tier=%s repeats=%d action=%s detail=\"%s\"\n",
                        (unsigned long long)st->req_id, prompt_len, session_loop_res.tier.c_str(),
                        session_loop_res.repeats, act_str, session_loop_res.detail.c_str());
                std::string extra_hdr = "X-WarpGrid-Loop-Detected: "
                    + SessionLoopAnalyzer::format_header_value(session_loop_res.tier, session_loop_res.repeats, act_str)
                    + "\r\n";
                if (loop_action_ == LoopAction::ContextError) {
                    metrics_.on_request_error();
                    send_json(fd, 400,
                              SessionLoopAnalyzer::format_context_error_json(
                                  session_loop_res.tier, session_loop_res.repeats, session_loop_res.detail),
                              extra_hdr);
                    return;
                }
                std::string notice = (loop_action_ == LoopAction::CompactHint)
                    ? ("[warpgrid] Loop detected (" + session_loop_res.detail + "). Compacting context or changing approach is recommended.")
                    : ("[warpgrid] Stopped repetition loop (" + session_loop_res.detail + ").");
                json::Value loop_meta = SessionLoopAnalyzer::make_loop_json(
                    session_loop_res.tier, session_loop_res.repeats, act_str, session_loop_res.detail);
                if (stream) {
                    if (!send_sse_headers(fd, extra_hdr)) return;
                    std::string c1 = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                        + json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":"
                        + json::escape_str(notice) + "},\"finish_reason\":null}]}";
                    send_all(fd, "data: " + c1 + "\n\n");
                    send_sse_done(fd, served_name_, "stop", prompt_len, 0, 0,
                                  ",\"warpgrid_loop\":" + json::dump(loop_meta));
                } else {
                    json::Value resp = build_chat_completion_response(
                        served_name_, notice, "", {}, "stop", prompt_len, 0, 0);
                    resp["warpgrid_loop"] = std::move(loop_meta);
                    send_json(fd, 200, json::dump(resp), extra_hdr);
                }
                return;
            }
            if (session_loop_res.warn && loop_nudge_) {
                st->temperature = std::max(st->temperature, 1.0f);
                st->top_p = 1.0f;
                st->min_p = 0.0f;
                loop_nudge_applied = true;
                fprintf(stderr, "[warpgrid] info: loop_nudge req#%llu tier=%s repeats=%d -> temp=%.2f top_p=1.00 min_p=0.00\n",
                        (unsigned long long)st->req_id, session_loop_res.tier.c_str(),
                        session_loop_res.repeats, st->temperature);
            }
        }

        if (verbose_) {
            fprintf(stderr, "[warpgrid-v] req#%llu start prompt=%d max_tokens=%d temp=%.2f top_p=%.2f stream=%d\n",
                    (unsigned long long)st->req_id, prompt_len, st->max_tokens, st->temperature, st->top_p, (int)stream);
        }

        if (stream) {
            std::string extra_hdr;
            if (loop_nudge_applied) {
                extra_hdr = "X-WarpGrid-Loop-Detected: "
                    + SessionLoopAnalyzer::format_header_value(session_loop_res.tier, session_loop_res.repeats, "nudge")
                    + "\r\n";
            }
            if (!send_sse_headers(fd, extra_hdr)) return;
        }

        if (!enqueue_request_or_reject(sched_mu_, sched_cv_, pending_, stop_worker_, fd, stream, st)) {
            return;
        }

        const bool muse_prefilled_content = tok_.prompt_opens_muse_content(st->prompt_ids);
        ParseMode mode = muse_prefilled_content ? ParseMode::Content : ParseMode::None;
        bool gemma4_channel_hdr = false;
        std::string gemma4_hdr_buf;
        bool muse_in_header = (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) && !muse_prefilled_content;
        std::string muse_hdr_buf;
        bool muse_in_atem = false;
        std::string muse_atem_buf;
        std::string full_reasoning, full_content, tool_buf, recent_tail;
        std::string pending_reasoning_utf8, pending_content_utf8;
        std::vector<json::Value> tool_calls;
        int completion_tokens = 0;
        std::string finish_reason = "length";
        const json::Value* req_tools = (req.contains("tools") && req["tools"].is_array()) ? &req["tools"] : nullptr;

        auto parse_mode_name = [](ParseMode m) -> const char* {
            switch (m) {
                case ParseMode::Header: return "header";
                case ParseMode::Thinking: return "thinking";
                case ParseMode::Content: return "content";
                case ParseMode::ToolJson: return "tool_json";
                default: return "none";
            }
        };
        auto publish_stream_state = [&]() {
            int sid = st->assigned_slot.load(std::memory_order_acquire);
            if (sid >= 0) {
                metrics_.update_slot_stream(sid, st->req_id, parse_mode_name(mode), tool_buf.size(), recent_tail);
            }
        };
        auto set_mode = [&](ParseMode next_mode) {
            if (mode == next_mode) return;
            ParseMode prev = mode;
            mode = next_mode;
            if (verbose_) {
                int sid = st->assigned_slot.load(std::memory_order_acquire);
                fprintf(stderr, "[warpgrid-v] req#%llu slot=%d gen=%d mode=%s->%s tool_buf=%zuB\n",
                        (unsigned long long)st->req_id, sid, completion_tokens,
                        parse_mode_name(prev), parse_mode_name(mode), tool_buf.size());
            }
            publish_stream_state();
        };

        const int ka_ms = keepalive_interval_ms_.load(std::memory_order_relaxed);
        SseDeltaEmitter sse{fd, served_name_, stream, ka_ms};
        StopSequenceMatcher stop_matcher(std::move(stop_seqs));
        bool stop_triggered = false;

        auto flush_pending_utf8 = [&]() -> bool {
            bool ok = true;
            if (!pending_reasoning_utf8.empty()) {
                ok = sse.flush_utf8("reasoning", pending_reasoning_utf8, full_reasoning) && ok;
            }
            if (!stop_triggered && stop_matcher.active()) {
                std::string tail = stop_matcher.flush();
                if (!tail.empty()) {
                    ok = sse.push_utf8("content", pending_content_utf8, tail, full_content) && ok;
                }
            }
            if (!pending_content_utf8.empty()) {
                ok = sse.flush_utf8("content", pending_content_utf8, full_content) && ok;
            }
            return ok;
        };

        auto emit_content_piece = [&](const std::string& text) -> bool {
            if (text.empty()) return true;
            auto sr = stop_matcher.push(text);
            bool ok = true;
            if (!sr.emit.empty()) {
                ok = sse.push_utf8("content", pending_content_utf8, sr.emit, full_content);
            }
            if (sr.matched) {
                stop_triggered = true;
                if (ok) {
                    ok = sse.flush_utf8("content", pending_content_utf8, full_content);
                }
                finish_reason = "stop";
            }
            return ok;
        };

        auto finish_tool_buf = [&]() {
            if (tool_buf.empty()) return;
            try {
                size_t first_nw = tool_buf.find_first_not_of(" \t\r\n");
                if (first_nw != std::string::npos && tool_buf[first_nw] == '<' &&
                    tool_buf.find("<atem:invoke", first_nw) != std::string::npos) {
                    auto calls = Tokenizer::parse_atem_tool_calls(tool_buf, req_tools);
                    if (calls.empty()) throw std::runtime_error("invalid atem tool_call payload");
                    for (auto& c : calls) {
                        json::Value tc;
                        tc["id"] = json::Value{json::Value::String, false, 0,
                            "call_" + std::to_string(st->start_unix_ns / 1000000ULL) + "_" +
                            std::to_string(st->req_id) + "_" + std::to_string(tool_calls.size())};
                        tc["type"] = json::Value{json::Value::String, false, 0, "function"};
                        tc["function"]["name"] = json::Value{json::Value::String, false, 0, c.first};
                        tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, c.second};
                        sse.send_tool_call(tc, tool_calls.size());
                        tool_calls.push_back(std::move(tc));
                    }
                    tool_buf.clear();
                    return;
                }
                std::string fname, fargs;
                if (!tok_.parse_tool_call(tool_buf, fname, fargs, req_tools)) {
                    throw std::runtime_error("invalid tool_call payload");
                }
                json::Value tc;
                tc["id"] = json::Value{json::Value::String, false, 0,
                    "call_" + std::to_string(st->start_unix_ns / 1000000ULL) + "_" +
                    std::to_string(st->req_id) + "_" + std::to_string(tool_calls.size())};
                tc["type"] = json::Value{json::Value::String, false, 0, "function"};
                tc["function"]["name"] = json::Value{json::Value::String, false, 0, fname};
                tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, fargs};
                sse.send_tool_call(tc, tool_calls.size());
                tool_calls.push_back(std::move(tc));
            } catch (...) {
                fprintf(stderr, "[warpgrid] warn: dropped unparseable tool_call (%zu bytes)\n", tool_buf.size());
            }
            tool_buf.clear();
        };

        auto flush_muse_atem = [&]() -> bool {
            bool ok = true;
            if (!muse_atem_buf.empty()) {
                std::string rem = std::move(muse_atem_buf);
                muse_atem_buf.clear();
                ok = emit_content_piece(rem);
            }
            if (muse_in_atem) {
                muse_in_atem = false;
                finish_tool_buf();
            }
            return ok;
        };

        auto maybe_keepalive = [&]() -> bool {
            return sse.maybe_keepalive();
        };

        bool client_ok = true;
        bool loop_stopped = false;
        LoopDetection intra_loop_det;
        RepetitionLoopDetector loop_detector;
        double ttft_ms = 0.0;
        bool got_first = false;
        while (client_ok) {
            int32_t tid = -1;
            bool woke = false;
            {
                std::unique_lock<std::mutex> lk(st->mu);
                woke = st->cv.wait_for(lk, std::chrono::milliseconds(ka_ms),
                                       [&]() { return !st->tokens.empty() || st->finished; });
                if (woke) {
                    if (st->tokens.empty()) break;
                    tid = st->tokens.front();
                    st->tokens.pop_front();
                }
            }
            if (!woke) {
                client_ok = maybe_keepalive();
                continue;
            }
            if (!got_first) {
                got_first = true;
                ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st->t_start).count();
            }
            ++completion_tokens;
            if (tok_.is_stop_token(tid)) {
                client_ok = flush_muse_atem() && client_ok;
                client_ok = flush_pending_utf8() && client_ok;
                finish_tool_buf();
                finish_reason = tool_calls.empty() ? "stop" : "tool_calls";
                break;
            }
            if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
                if ((tok_.muse_start_id >= 0 && tid == tok_.muse_start_id) ||
                    (tok_.muse_eom_id >= 0 && tid == tok_.muse_eom_id)) {
                    client_ok = flush_muse_atem() && client_ok;
                    client_ok = flush_pending_utf8() && client_ok;
                    if (mode == ParseMode::ToolJson) finish_tool_buf();
                    muse_in_header = true;
                    muse_hdr_buf.clear();
                    continue;
                }
                if (tok_.muse_message_id >= 0 && tid == tok_.muse_message_id) {
                    client_ok = flush_muse_atem() && client_ok;
                    client_ok = flush_pending_utf8() && client_ok;
                    if (mode == ParseMode::ToolJson) finish_tool_buf();
                    std::string recip;
                    size_t tp = muse_hdr_buf.find("to=");
                    if (tp != std::string::npos) {
                        tp += 3;
                        size_t te = muse_hdr_buf.find_first_of(" \t\r\n", tp);
                        recip = (te == std::string::npos) ? muse_hdr_buf.substr(tp) : muse_hdr_buf.substr(tp, te - tp);
                    }
                    if (recip == "self") {
                        set_mode(ParseMode::Thinking);
                    } else if (recip.empty() || recip == "user" || recip == "commentary") {
                        set_mode(ParseMode::Content);
                    } else {
                        tool_buf.clear();
                        set_mode(ParseMode::ToolJson);
                    }
                    muse_in_header = false;
                    muse_hdr_buf.clear();
                    continue;
                }
                if (muse_in_header) {
                    muse_hdr_buf += tok_.decode_token(tid, false);
                    continue;
                }
            }
            if (tok_.uses_think_tags()) {
                if (completion_tokens == 1 && tok_.prompt_opens_thinking(st->prompt_ids)) {
                    set_mode(ParseMode::Thinking);
                }
                if (tid == tok_.thinking_id && tok_.thinking_id >= 0) {
                    client_ok = flush_pending_utf8();
                    gemma4_channel_hdr = (tok_.chat_template == Tokenizer::ChatTemplate::Gemma4);
                    gemma4_hdr_buf.clear();
                    set_mode(ParseMode::Thinking);
                    continue;
                } else if (tid == tok_.thinking_end_id && tok_.thinking_end_id >= 0) {
                    client_ok = flush_pending_utf8();
                    gemma4_channel_hdr = false;
                    gemma4_hdr_buf.clear();
                    set_mode(ParseMode::Content);
                    continue;
                } else if (mode != ParseMode::Thinking && tid == tok_.invoke_tool_id && tok_.invoke_tool_id >= 0) {
                    client_ok = flush_pending_utf8();
                    if (tok_.chat_template == Tokenizer::ChatTemplate::Mistral5 &&
                        mode == ParseMode::ToolJson && !tool_buf.empty()) {
                        finish_tool_buf();
                    }
                    bool had_buf = !tool_buf.empty();
                    tool_buf.clear();
                    set_mode(ParseMode::ToolJson);
                    if (had_buf) publish_stream_state();
                    continue;
                } else if (mode == ParseMode::ToolJson && tid == tok_.tool_call_end_id && tok_.tool_call_end_id >= 0) {
                    client_ok = flush_pending_utf8();
                    finish_tool_buf();
                    set_mode(ParseMode::Content);
                    continue;
                } else if (tok_.chat_template == Tokenizer::ChatTemplate::Gemma4 &&
                           mode != ParseMode::Thinking && !tool_calls.empty() &&
                           tok_.tool_response_id >= 0 && tid == tok_.tool_response_id) {
                    client_ok = flush_pending_utf8();
                    finish_tool_buf();
                    finish_reason = "tool_calls";
                    st->cancelled.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            if (tok_.message_model_id >= 0 && tid == tok_.message_model_id) {
                client_ok = flush_pending_utf8();
                finish_tool_buf();
                set_mode(ParseMode::Header);
            } else if (tok_.thinking_id >= 0 && tid == tok_.thinking_id) {
                client_ok = flush_pending_utf8();
                set_mode(ParseMode::Thinking);
            } else if (tok_.content_text_id >= 0 && tid == tok_.content_text_id) {
                client_ok = flush_pending_utf8();
                set_mode(ParseMode::Content);
            } else if (tok_.invoke_tool_id >= 0 && tid == tok_.invoke_tool_id) {
                client_ok = flush_pending_utf8();
                bool had_buf = !tool_buf.empty();
                tool_buf.clear();
                set_mode(ParseMode::ToolJson);
                if (had_buf) publish_stream_state();
            } else if (tok_.end_message_id >= 0 && tid == tok_.end_message_id) {
                client_ok = flush_pending_utf8();
                if (mode == ParseMode::ToolJson) finish_tool_buf();
                set_mode(ParseMode::None);
            } else {
                std::string piece = tok_.decode_token(tid, true);
                std::string tail_piece = piece.empty() ? tok_.decode_token(tid, false) : piece;
                if (!tail_piece.empty()) {
                    recent_tail += tail_piece;
                    if (recent_tail.size() > 512) {
                        size_t cut = recent_tail.size() - 256;
                        while (cut < recent_tail.size() && (static_cast<unsigned char>(recent_tail[cut]) & 0xC0) == 0x80) {
                            ++cut;
                        }
                        recent_tail.erase(0, cut);
                    }
                }
                if (mode == ParseMode::Thinking) {
                    if (gemma4_channel_hdr) {
                        gemma4_hdr_buf += piece;
                        size_t nl = gemma4_hdr_buf.find('\n');
                        if (nl != std::string::npos) {
                            gemma4_channel_hdr = false;
                            std::string rest = gemma4_hdr_buf.substr(nl + 1);
                            gemma4_hdr_buf.clear();
                            if (!rest.empty()) {
                                client_ok = sse.push_utf8("reasoning", pending_reasoning_utf8, rest, full_reasoning);
                            }
                        } else if (gemma4_hdr_buf.size() >= 16) {
                            gemma4_channel_hdr = false;
                            std::string flush_s = std::move(gemma4_hdr_buf);
                            gemma4_hdr_buf.clear();
                            client_ok = sse.push_utf8("reasoning", pending_reasoning_utf8, flush_s, full_reasoning);
                        }
                    } else {
                        client_ok = sse.push_utf8("reasoning", pending_reasoning_utf8, piece, full_reasoning);
                    }
                } else if (mode == ParseMode::Content || mode == ParseMode::None) {
                    if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
                        static constexpr const char kAtemOpen[] = "<atem:function_calls>";
                        static constexpr size_t kAtemOpenLen = 21;
                        static constexpr const char kAtemClose[] = "</atem:function_calls>";
                        static constexpr size_t kAtemCloseLen = 22;
                        if (muse_in_atem) {
                            tool_buf += piece;
                        } else {
                            muse_atem_buf += piece;
                        }
                        while (true) {
                            if (!muse_in_atem) {
                                size_t op = muse_atem_buf.find(kAtemOpen);
                                if (op != std::string::npos) {
                                    if (op > 0) {
                                        client_ok = emit_content_piece(muse_atem_buf.substr(0, op));
                                        if (stop_triggered || !client_ok) break;
                                    }
                                    tool_buf = muse_atem_buf.substr(op);
                                    muse_atem_buf.clear();
                                    muse_in_atem = true;
                                } else {
                                    size_t hold = 0;
                                    size_t max_k = std::min(muse_atem_buf.size(), kAtemOpenLen - 1);
                                    for (size_t k = max_k; k > 0; --k) {
                                        if (muse_atem_buf.compare(muse_atem_buf.size() - k, k, kAtemOpen, k) == 0) {
                                            hold = k;
                                            break;
                                        }
                                    }
                                    if (muse_atem_buf.size() > hold) {
                                        size_t emit_n = muse_atem_buf.size() - hold;
                                        client_ok = emit_content_piece(muse_atem_buf.substr(0, emit_n));
                                        muse_atem_buf.erase(0, emit_n);
                                    }
                                    break;
                                }
                            }
                            if (muse_in_atem) {
                                size_t cp = tool_buf.find(kAtemClose);
                                if (cp != std::string::npos) {
                                    std::string after = tool_buf.substr(cp + kAtemCloseLen);
                                    tool_buf.erase(cp + kAtemCloseLen);
                                    finish_tool_buf();
                                    muse_in_atem = false;
                                    if (!after.empty()) {
                                        muse_atem_buf += after;
                                        continue;
                                    }
                                }
                                break;
                            }
                        }
                        if (stop_triggered) break;
                    } else {
                        client_ok = emit_content_piece(piece);
                        if (stop_triggered) break;
                    }
                } else if (mode == ParseMode::ToolJson) {
                    tool_buf += (tok_.chat_template == Tokenizer::ChatTemplate::Gemma4 ||
                                 tok_.chat_template == Tokenizer::ChatTemplate::Mistral5)
                                    ? tok_.decode_token(tid, false)
                                    : piece;
                }
                if (completion_tokens == 1 || (completion_tokens & 15) == 0) {
                    publish_stream_state();
                }
                if (verbose_ && (completion_tokens & 255) == 0) {
                    int sid = st->assigned_slot.load(std::memory_order_acquire);
                    fprintf(stderr, "[warpgrid-v] req#%llu slot=%d gen=%d mode=%s tool_buf=%zuB tail=\"%s\"\n",
                            (unsigned long long)st->req_id, sid, completion_tokens,
                            parse_mode_name(mode), tool_buf.size(),
                            format_log_snippet(recent_tail, 160).c_str());
                }
            }
            if (loop_stop_) {
                LoopDetection ld = loop_detector.push(tid);
                if (ld.triggered) {
                    int sid = st->assigned_slot.load(std::memory_order_acquire);
                    fprintf(stderr, "[warpgrid] warn: loop_stop req#%llu slot=%d gen=%d mode=%s kind=%s period=%d repeats=%d tail=\"%s\"\n",
                            (unsigned long long)st->req_id, sid, completion_tokens,
                            parse_mode_name(mode), ld.ngram ? "ngram" : "periodic", ld.period, ld.repeats,
                            format_log_snippet(recent_tail, 160).c_str());
                    intra_loop_det = ld;
                    loop_stopped = true;
                    break;
                }
            }
            if (client_ok) {
                client_ok = maybe_keepalive();
            }
        }
        RequestErrorInfo worker_err = st->read_error();
        auto record_telemetry = [&](bool cancelled, const std::string& fin_reason) {
            RequestTelemetryInput tin;
            tin.req_id = st->req_id;
            tin.slot_id = st->slot_id;
            tin.prompt_tokens = prompt_len;
            tin.cached_tokens = st->cached_tokens;
            tin.completion_tokens = completion_tokens;
            tin.ttft_ms = ttft_ms;
            tin.temperature = st->temperature;
            tin.t_start = st->t_start;
            tin.start_unix_ns = st->start_unix_ns;
            tin.spec_steps = st->spec_steps.load(std::memory_order_relaxed);
            tin.spec_drafted = st->spec_drafted.load(std::memory_order_relaxed);
            tin.spec_accepted = st->spec_accepted.load(std::memory_order_relaxed);
            tin.used_dflash2 = st->used_dflash2.load(std::memory_order_relaxed);
            tin.cancelled = cancelled;
            tin.finish_reason = fin_reason;
            tin.error = worker_err.message;
            record_request_telemetry(tin);
        };

        if (!client_ok) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            st->wait_until_finished(stop_worker_);
            record_telemetry(true, "cancelled");
            return;
        }
        if (!worker_err.message.empty()) {
            record_telemetry(false, "error");
            send_client_error(fd, stream, worker_err);
            return;
        }
        if (loop_stopped) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait(lk, [&]() { return st->finished || stop_worker_.load(std::memory_order_relaxed); });
            }
            flush_muse_atem();
            flush_pending_utf8();
            tool_buf.clear();
            if (full_content.empty() && tool_calls.empty()) {
                const std::string note = "[warpgrid] stopped a repetition loop; please retry with a simpler step.";
                full_content = note;
                sse.send_delta("content", note);
            }
            finish_reason = "stop";
        } else if (stop_triggered) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait(lk, [&]() { return st->finished || stop_worker_.load(std::memory_order_relaxed); });
            }
            finish_reason = "stop";
        } else {
            flush_muse_atem();
            flush_pending_utf8();
            finish_tool_buf();
            if (finish_reason == "length" && !tool_calls.empty()) {
                // Keep "length" if truncated by max_tokens, otherwise finish_reason was already set.
            }
        }
        record_telemetry(false, loop_stopped ? "loop_stop" : finish_reason);

        bool has_loop_meta = loop_stopped || loop_nudge_applied;
        json::Value loop_meta;
        std::string loop_hdr;
        if (loop_stopped) {
            std::string tier = intra_loop_det.ngram ? "intra_gen_ngram" : "intra_gen";
            std::string det = (intra_loop_det.ngram ? "16-tok ngram x" : "period=" + std::to_string(intra_loop_det.period) + " x")
                + std::to_string(intra_loop_det.repeats);
            if (!stream && loop_action_ == LoopAction::ContextError) {
                metrics_.on_request_error();
                std::string err_hdr = "X-WarpGrid-Loop-Detected: "
                    + SessionLoopAnalyzer::format_header_value(tier, intra_loop_det.repeats, "context-error") + "\r\n";
                send_json(fd, 400, SessionLoopAnalyzer::format_context_error_json(tier, intra_loop_det.repeats, det), err_hdr);
                return;
            }
            // Streaming responses already committed HTTP 200 headers; report the action actually performed.
            std::string act = (stream && loop_action_ == LoopAction::ContextError)
                ? "stop"
                : std::string(loop_action_name(loop_action_));
            loop_meta = SessionLoopAnalyzer::make_loop_json(tier, intra_loop_det.repeats, act, det);
            loop_hdr = "X-WarpGrid-Loop-Detected: "
                + SessionLoopAnalyzer::format_header_value(tier, intra_loop_det.repeats, act) + "\r\n";
        } else if (loop_nudge_applied) {
            loop_meta = SessionLoopAnalyzer::make_loop_json(
                session_loop_res.tier, session_loop_res.repeats, "nudge", session_loop_res.detail);
            loop_hdr = "X-WarpGrid-Loop-Detected: "
                + SessionLoopAnalyzer::format_header_value(session_loop_res.tier, session_loop_res.repeats, "nudge") + "\r\n";
        }

        const bool truncated_in_reasoning =
            (!loop_stopped && finish_reason == "length" && full_content.empty() &&
             tool_calls.empty() && !full_reasoning.empty());
        json::Value trunc_warn;
        if (truncated_in_reasoning) {
            fprintf(stderr,
                    "[warpgrid] warn: truncated_in_reasoning req#%llu prompt=%d completion=%d max_seq_len=%d "
                    "(content empty; raise --max-seq-len or set --reserve-answer-tokens)\n",
                    (unsigned long long)st->req_id, prompt_len, completion_tokens, model_.max_seq_len);
            trunc_warn["code"] = json::Value{json::Value::String, false, 0, "truncated_in_reasoning"};
            trunc_warn["prompt_tokens"] = json::Value{json::Value::Number, false, (double)prompt_len};
            trunc_warn["completion_tokens"] = json::Value{json::Value::Number, false, (double)completion_tokens};
            trunc_warn["max_seq_len"] = json::Value{json::Value::Number, false, (double)model_.max_seq_len};
            trunc_warn["message"] = json::Value{
                json::Value::String, false, 0,
                "Token/context limit reached during reasoning before final content was emitted; "
                "increase --max-seq-len or set --reserve-answer-tokens."};
            loop_hdr += "X-WarpGrid-Truncated-In-Reasoning: true\r\n";
        }

        if (stream) {
            std::string extra_fields;
            if (has_loop_meta) extra_fields += ",\"warpgrid_loop\":" + json::dump(loop_meta);
            if (truncated_in_reasoning) extra_fields += ",\"warpgrid_warning\":" + json::dump(trunc_warn);
            send_sse_done(fd, served_name_, finish_reason, prompt_len, completion_tokens, st->cached_tokens, extra_fields);
        } else {
            json::Value resp = build_chat_completion_response(
                served_name_, full_content, full_reasoning, std::move(tool_calls),
                finish_reason, prompt_len, completion_tokens, st->cached_tokens);
            if (has_loop_meta) {
                resp["warpgrid_loop"] = std::move(loop_meta);
            }
            if (truncated_in_reasoning) {
                resp["warpgrid_warning"] = std::move(trunc_warn);
            }
            send_json(fd, 200, json::dump(resp), loop_hdr);
        }
    }

    void on_before_start() override {
        metrics_.set_vision_enabled(model_.has_vision());
        metrics_.set_runtime_profile(collect_runtime_profile(model_)); // once, before serving
        metrics_.update_cold_moe_metrics(collect_cold_moe_metrics(model_));
        worker_ = std::thread(&OpenAIServer::worker_loop, this);
    }

    void on_request_stop() override {
        stop_worker_.store(true, std::memory_order_release);
        sched_cv_.notify_all();
    }

    void log_listening() const override {
        fprintf(stderr, "[warpgrid] Listening on %s:%d (version: %s, model: %s, max_slots=%d, continuous batching ON, auth=%s, dashboard=%s, default_temp=%.2f, default_top_p=%.2f, default_top_k=%d, default_min_p=%.2f, dry=%.2f/%.2f/%d/%d, verbose=%s, loop_stop=%s(%s,nudge=%s,thresh=%d), thinking_budget=%d, reserve_answer=%d)\n",
                bind_host_.c_str(), port_, warpgrid_version(), served_name_.c_str(), model_.max_slots, api_key_.empty() ? "OFF" : "ON",
                dashboard_enabled_ ? "ON (/dashboard)" : "OFF",
                default_temp_, default_top_p_, default_top_k_, default_min_p_,
                default_dry_multiplier_, default_dry_base_, default_dry_allowed_length_, default_dry_penalty_last_n_,
                verbose_ ? "ON" : "OFF", loop_stop_ ? "ON" : "OFF",
                loop_action_name(loop_action_), loop_nudge_ ? "ON" : "OFF", loop_tool_threshold_,
                default_thinking_budget_, default_reserve_answer_tokens_);
    }

public:
    OpenAIServer(ModelT& m, Tokenizer& t, std::string name, int port,
                 std::string otlp_endpoint = "", std::string api_key = "",
                 float default_temp = kDefaultTemperature, float default_top_p = kDefaultTopP,
                 bool verbose = false, bool loop_stop = true, int default_thinking_budget = 0,
                 float default_min_p = kDefaultMinP,
                 float default_dry_multiplier = kDefaultDryMultiplier,
                 float default_dry_base = kDefaultDryBase,
                 int default_dry_allowed_length = kDefaultDryAllowedLength,
                 int default_dry_penalty_last_n = kDefaultDryPenaltyLastN,
                 bool dashboard_enabled = false,
                 std::string dashboard_cors_origin = "",
                 LoopAction loop_action = LoopAction::Stop,
                 bool loop_nudge = false,
                 int loop_tool_threshold = 3,
                 int default_top_k = kDefaultTopK,
                 int default_reserve_answer_tokens = 0)
        : HttpServerBase(
              std::move(name), port, std::move(otlp_endpoint), std::move(api_key),
              dashboard_enabled, std::move(dashboard_cors_origin),
              [&]() -> std::string {
                  if constexpr (requires(const ModelT& x) { x.backend_name(); }) {
                      return m.backend_name();
                  } else {
#ifdef WARPGRID_METAL
                      return "metal";
#elif defined(WARPGRID_ROCM)
                      return "rocm";
#elif defined(WARPGRID_NO_CUDA)
                      return "cpu";
#else
                      return "cuda";
#endif
                  }
              }(),
              m.max_slots, m.max_seq_len, !m.dflash2_dir.empty()),
          model_(m),
          tok_(t),
          default_temp_(default_temp),
          default_top_p_(default_top_p),
          default_top_k_(std::max(0, default_top_k)),
          default_min_p_(clamp_finite_float(default_min_p, 0.0f, 1.0f, kDefaultMinP)),
          default_dry_multiplier_(clamp_finite_float(default_dry_multiplier, 0.0f, 100.0f, kDefaultDryMultiplier)),
          default_dry_base_(clamp_finite_float(default_dry_base, 1.0f, 10.0f, kDefaultDryBase)),
          default_dry_allowed_length_(std::min(64, std::max(1, default_dry_allowed_length))),
          default_dry_penalty_last_n_(std::min(8192, std::max(0, default_dry_penalty_last_n))),
          default_thinking_budget_(std::max(0, default_thinking_budget)),
          default_reserve_answer_tokens_(std::max(0, default_reserve_answer_tokens)),
          verbose_(verbose),
          loop_stop_(loop_stop),
          loop_action_(loop_action),
          loop_nudge_(loop_nudge),
          loop_tool_threshold_(std::max(2, loop_tool_threshold)),
          dry_breaker_table_(t.build_dry_breaker_table()) {}

    ~OpenAIServer() override {
        shutdown_worker_and_clients(stop_worker_, sched_cv_, worker_);
    }

    void set_prefill_scout(const PrefillScoutConfig& cfg) {
        prefill_scout_.configure(cfg);
    }
};

} // namespace ink
