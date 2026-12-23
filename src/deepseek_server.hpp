#pragma once
#include "csa2_paged_pool.hpp"
#include "elastic_decode.hpp"
#include "http_server_common.hpp"
#include "dsml_stream.hpp"
#include "json_schema_grammar.hpp"
#include "model_backend.hpp"
#include "prefix_cache.hpp"
#include "ssd_prefix_cache.hpp"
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
#include <unordered_set>
#include <vector>

namespace ink {

// Compute the stable prefill-boundary checkpoint for persistent SSD spill.
// Strips trailing assistant-turn opener tokens that change when re-rendered as history on the next turn
// (e.g. `<｜Assistant｜><think>` -> `<｜Assistant｜></think>...` in DeepSeek-V4.1, or `<think>\n` in R1)
// and aligns down to comp_ratio_align so CSA2 partial tails are clean.
inline int compute_deepseek_ssd_prefill_checkpoint(const std::vector<int32_t>& prompt_ids,
                                                   const Tokenizer& tok,
                                                   int comp_ratio_align = 1) {
    int plen = (int)prompt_ids.size();
    if (plen <= 2) return 0;

    static const std::string kDsAsstTag = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
    int end = plen;
    int trimmed = 0;
    while (end > 1 && trimmed < 4) {
        int32_t tid = prompt_ids[(size_t)(end - 1)];
        std::string s = tok.decode_token(tid, false);
        bool is_asst = (s == kDsAsstTag);
        bool unstable = is_asst ||
            (tok.thinking_id >= 0 && tid == tok.thinking_id) ||
            (tok.thinking_end_id >= 0 && tid == tok.thinking_end_id) ||
            s == "<think>" || s == "</think>" ||
            (!s.empty() && s.find_first_not_of(" \t\r\n") == std::string::npos);
        if (!unstable) break;
        --end;
        ++trimmed;
        if (is_asst) break;
    }
    if (end == plen) end = plen - 1;
    int align = std::max(1, comp_ratio_align);
    if (align > 1) {
        end = (end / align) * align;
    }
    return (end > 0 && end < plen) ? end : 0;
}

class DeepSeekOpenAIServer : public HttpServerBase {
    static constexpr int kMaxBatchSlots = 8;
    static constexpr int kMaxVerifyTokensPerSlot = 9;
    static constexpr int kMaxBatchVerifyTokens = 48;
    static constexpr int kMaxBatchDraftTokens = kMaxBatchSlots * kMaxDraftTokens;
    static constexpr int kMaxBatchUniformVerifyTokens = 32;
    static constexpr int kMaxChainedBatchVerifyTokens = 24;
    static constexpr size_t kMaxBatchPrefillReqs = 16;
    static constexpr int kShortBatchPrefillMaxTokens = 512;
    static constexpr int kShortPrefillWorkMaxTokens = 1024;
    static constexpr int kDefaultDeepSeekKeepaliveMs = 1000;

    ModelBackend& model_;
    Tokenizer& tok_;
    DeepSeekSsdSlotCache* ssd_cache_ = nullptr;
    float default_temp_ = 1.0f;
    int default_top_k_ = kDefaultTopK;
    int default_thinking_budget_ = 0;
    int default_reserve_answer_tokens_ = 0;
    mutable std::once_flag json_vocab_once_;
    JsonSchemaVocabIndex json_vocab_index_;

    struct RequestState : public RequestChannel {
        uint64_t req_id = 0;
        std::vector<int32_t> prompt_ids;
        std::vector<PreprocessedImage> images;
        int max_tokens = 512;
        float temperature = 0.0f;
        float top_p = 1.0f;
        int top_k = kDefaultTopK;
        uint32_t seed = 42;
        std::mt19937 rng{42};
        ThinkingBudgetTracker think_tracker;
        std::unique_ptr<JsonSchemaMatcher> grammar;
        bool grammar_active() const { return grammar && grammar->is_active(); }
        bool grammar_constraining() const { return grammar && grammar->is_constraining(); }
        std::chrono::steady_clock::time_point t_start{};
        uint64_t start_unix_ns = 0;

        // Runtime state owned by GPU worker
        int slot_id = -1;
        int pos = 0;
        int cached_tokens = 0;
        int32_t hit_snap_id = -1;
        int shared_checkpoint_pos = 0;
        bool prefill_initialized = false;
        bool prefill_done = false;
        bool can_commit_ds = false;
        bool reuse_dspark_cache = false;
        bool in_place_hit = false;
        int cp_shared = 0;
        int cp_end = 0;
        int cp_ssd = 0;
        int generated = 0;
        int32_t last_tok = 0;
        bool dspark_ready = false;
        int decoder_suffix_origin = 0;
        int dyn_k = 3;
        float spec_ema = 2.5f;
        ElasticDecodeController elastic_ctrl;
        std::atomic<int> spec_steps{0};
        std::atomic<int> spec_drafted{0};
        std::atomic<int> spec_accepted{0};
        std::atomic<bool> used_dflash2{false};
    };

    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<std::shared_ptr<RequestState>> pending_;
    std::atomic<bool> stop_worker_{false};
    bool ssd_profile_dirty_ = false;
    std::thread worker_;

    static int32_t sample_token(const std::vector<float>& logits, float temp, float top_p,
                                std::mt19937& rng, int top_k = 0,
                                int32_t bias_tok = -1, float bias_val = 0.0f) {
        return ink::sample_token(logits, temp, top_p, rng, 0.0f, bias_tok, bias_val, top_k);
    }

    void worker_loop() {
        std::vector<std::shared_ptr<RequestState>> active;
        std::shared_ptr<RequestState> admitting_req;
        struct SsdFlushGuard {
            DeepSeekSsdSlotCache* cache;
            ~SsdFlushGuard() { if (cache != nullptr) cache->flush(); }
        } ssd_flush_guard{ssd_cache_};

        run_worker_with_boundary([&]() {
        int max_slots = model_.max_slots;
        std::vector<bool> slot_used(max_slots, false);
        std::vector<bool> slot_dspark_valid(max_slots, false);
        std::vector<int> slot_dspark_start(max_slots, -1);
        std::vector<int> slot_dspark_written(max_slots, 0);
        std::vector<std::vector<int32_t>> slot_blocks(max_slots);
        std::vector<NgramSuffixDrafter> ngram_drafters((size_t)max_slots);
        const char* env_hybrid_suffix = std::getenv("WARPGRID_DS_HYBRID_SUFFIX");
        const bool hybrid_suffix_enabled = !(env_hybrid_suffix && env_hybrid_suffix[0] == '0' && env_hybrid_suffix[1] == '\0');
        for (int s = 0; s < max_slots; ++s) {
            ngram_drafters[(size_t)s].set_min_order(3);
            ngram_drafters[(size_t)s].set_thinking_tokens(tok_.thinking_id, tok_.thinking_end_id);
            if (tok_.vocab_size() > 0) ngram_drafters[(size_t)s].set_vocab_size(tok_.vocab_size());
        }
        RadixPrefixCache prefix_cache;
        prefix_cache.init(model_.num_kv_blocks, model_.num_snapshots);
        ModelBackend::SlotPrefixCacheInfo slot_pc_info = model_.slot_prefix_cache_info();
        SlotPrefixCache slot_pc;
        if (slot_pc_info.enabled) {
            slot_pc.init(max_slots, slot_pc_info.kv_ring_cap, slot_pc_info.sliding_window,
                         slot_pc_info.comp_ratio_align, slot_pc_info.dspark_swa);
        }
        std::vector<float> logits;

        auto ensure_blocks = [&](int sid, int end_pos, bool* out_preempted = nullptr) -> bool {
            int padded_pos = (!slot_pc_info.enabled && model_.max_seq_len > 0)
                ? std::min(model_.max_seq_len, end_pos + 32)
                : end_pos;
            int needed = (padded_pos + kKvBlockSize - 1) / kKvBlockSize;
            if ((int)slot_blocks[sid].size() >= needed) return true;
            while ((int)slot_blocks[sid].size() < needed) {
                int32_t blk = prefix_cache.alloc_block();
                if (blk < 0 && !slot_pc_info.enabled) {
                    size_t req_idx = active.size();
                    for (size_t k = 0; k < active.size(); ++k) {
                        if (active[k] && active[k]->slot_id == sid) { req_idx = k; break; }
                    }
                    int victim_idx = -1;
                    for (int pass = 0; pass < 2 && victim_idx < 0; ++pass) {
                        for (size_t i = active.size(); i-- > 0;) {
                            if (i <= req_idx) break;
                            const auto& cand = active[i];
                            if (!cand || cand->slot_id == sid || cand->slot_id < 0) continue;
                            if (pass == 0 && (cand->prefill_done || cand->generated > 0)) continue;
                            if (pass == 1 && cand->generated > 0) continue;
                            victim_idx = (int)i;
                            break;
                        }
                    }
                    if (victim_idx >= 0) {
                        auto victim = active[(size_t)victim_idx];
                        int vsid = victim->slot_id;
                        int min_suf = model_.exact_decoder_suffix_min_rows();
                        bool dec_ok = (victim->decoder_suffix_origin <= 0) ||
                                      (victim->pos >= victim->decoder_suffix_origin + min_suf);
                        if (dec_ok && ssd_cache_ != nullptr && ssd_cache_->enabled() && model_.supports_slot_state_spill() &&
                            victim->pos >= 1024 && victim->pos <= (int)victim->prompt_ids.size()) {
                            std::vector<int32_t> vtoks(victim->prompt_ids.begin(), victim->prompt_ids.begin() + victim->pos);
                            if (!ssd_cache_->has_exact_snapshot(vtoks)) {
                                std::vector<uint8_t> payload;
                                if (model_.export_slot_state(vsid, victim->pos, payload)) {
                                    ssd_cache_->save(vtoks, payload);
                                    fprintf(stderr, "[warpgrid-ssd] pool-pressure spilled slot %d: %d tokens (%.1f MiB)\n",
                                            vsid, victim->pos, (double)payload.size() / (1024.0 * 1024.0));
                                }
                            }
                        }
                        if (victim->hit_snap_id >= 0) {
                            prefix_cache.release_snapshot_pin(victim->hit_snap_id);
                            victim->hit_snap_id = -1;
                        }
                        prefix_cache.release_slot_blocks(slot_blocks[vsid]);
                        slot_used[vsid] = false;
                        slot_dspark_valid[vsid] = false;
                        slot_dspark_start[vsid] = -1;
                        slot_dspark_written[vsid] = 0;
                        metrics_.clear_slot(vsid);
                        victim->slot_id = -1;
                        victim->pos = 0;
                        victim->cached_tokens = 0;
                        victim->prefill_initialized = false;
                        victim->prefill_done = false;
                        victim->dspark_ready = false;
                        victim->decoder_suffix_origin = 0;
                        active.erase(active.begin() + victim_idx);
                        if (out_preempted) *out_preempted = true;
                        {
                            std::lock_guard<std::mutex> lk(sched_mu_);
                            pending_.push_front(std::move(victim));
                        }
                        metrics_.on_enqueue();
                        blk = prefix_cache.alloc_block();
                    }
                }
                if (blk < 0) return false;
                slot_blocks[sid].push_back(blk);
            }
            model_.set_slot_block_table(sid, slot_blocks[sid].data(), (int)slot_blocks[sid].size());
            return true;
        };

        auto publish_kv_usage = [&]() {
            ColdMoeMetrics cold;
            model_.fill_cold_moe_metrics(cold);
            if (cold.available) metrics_.update_cold_moe_metrics(cold);
            if (slot_pc_info.enabled) {
                int blocks_per_slot = (model_.max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
                int total_blocks = max_slots * blocks_per_slot;
                int used_blocks = 0;
                for (int s = 0; s < max_slots; ++s) {
                    int tok_len = (int)slot_pc.slot_len(s);
                    for (const auto& ar : active) {
                        if (ar->slot_id == s && ar->pos > tok_len) tok_len = ar->pos;
                    }
                    if (tok_len > 0) {
                        used_blocks += std::min(blocks_per_slot, (tok_len + kKvBlockSize - 1) / kKvBlockSize);
                    }
                }
                metrics_.update_kv_usage(used_blocks, total_blocks);
            } else if (model_.num_kv_blocks > 0) {
                int used_blocks = 0;
                for (int s = 0; s < max_slots; ++s) {
                    if (slot_used[s]) used_blocks += (int)slot_blocks[s].size();
                }
                metrics_.update_kv_usage(used_blocks, model_.num_kv_blocks);
            }
        };

        auto publish_runtime_profile = [&]() {
            RuntimeProfile rp = model_.runtime_profile();
            if (ssd_cache_ != nullptr && ssd_cache_->enabled()) {
                rp.ssd_cache_enabled = true;
                rp.ssd_cache_dirs = ssd_cache_->num_dirs();
                rp.prefix_snapshots = (int)ssd_cache_->entry_count();
            } else {
                rp.prefix_snapshots = model_.num_snapshots;
            }
            if (!rp.kv_format.empty() || !rp.gpu_name.empty() || rp.ssd_cache_enabled) {
                metrics_.set_runtime_profile(rp);
            }
        };
        publish_runtime_profile();
        {
            CacheStorageMetrics cache_storage;
            model_.fill_cache_storage_metrics(cache_storage);
            if (cache_storage.available) metrics_.update_cache_storage_metrics(cache_storage);
        }
        publish_kv_usage();

        auto ensure_elastic_ctrl = [&](const std::shared_ptr<RequestState>& r) {
            if (!r->elastic_ctrl.configured()) {
                r->elastic_ctrl.configure(
                    model_.draft_k,
                    elastic_policy_for(ElasticModelFamily::DeepSeekV41, !model_.dflash2_dir.empty()));
                r->dyn_k = r->elastic_ctrl.current_solo_k();
            }
        };

        auto publish_slot = [&](const std::shared_ptr<RequestState>& r) {
            SlotTelemetry st;
            st.slot_id = r->slot_id;
            st.req_id = r->req_id;
            st.active = true;
            st.pos = r->pos;
            st.cached_tokens = r->cached_tokens;
            st.generated = r->generated;
            st.dflash2_active = r->dspark_ready && !model_.dflash2_dir.empty();
            st.elastic_mode = elastic_decode_mode_name(r->elastic_ctrl.last_mode());
            st.elastic_k = r->elastic_ctrl.last_planned_k();
            st.temperature = r->temperature;
            metrics_.update_slot(st);
            publish_kv_usage();
        };
        auto release_slot = [&](int sid) {
            prefix_cache.release_slot_blocks(slot_blocks[sid]);
            if (slot_pc_info.enabled) slot_pc.touch_slot(sid);
            slot_used[sid] = false;
            metrics_.clear_slot(sid);
            publish_kv_usage();
        };

        auto finish_active_at = [&](size_t idx,
                                    const std::string& err = "",
                                    int status = 500,
                                    const char* type = "server_error",
                                    const char* code = "internal_error") {
            auto& r = active[idx];
            if (r->hit_snap_id >= 0) {
                prefix_cache.release_snapshot_pin(r->hit_snap_id);
                r->hit_snap_id = -1;
            }
            int sid = r->slot_id;
            if (sid >= 0 && sid < max_slots &&
                (!err.empty() || slot_dspark_written[sid] != r->pos)) {
                slot_dspark_valid[sid] = false;
                slot_dspark_start[sid] = -1;
            }
            r->mark_done(err, status, type, code);
            if (sid >= 0 && sid < max_slots) {
                release_slot(sid);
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
                    release_slot(sid);
                }
            }
            while (!active.empty()) {
                finish_active_at(active.size() - 1, reason, status, type, code);
            }
            drain_pending_requests(sched_mu_, pending_, reason, status, type, code);
        };

        static constexpr int kSsdMinSpillTokens = 1024;
        static constexpr int kSsdMinGainTokens = 512;
        const bool ssd_spill_enabled = (ssd_cache_ != nullptr && ssd_cache_->enabled() &&
                                        model_.supports_slot_state_spill());

        size_t last_published_ssd_entries = ssd_spill_enabled ? ssd_cache_->entry_count() : 0;
        auto maybe_refresh_ssd_profile = [&]() {
            if (!ssd_spill_enabled) return;
            size_t cur = ssd_cache_->entry_count();
            if (cur != last_published_ssd_entries) {
                last_published_ssd_entries = cur;
                publish_runtime_profile();
            }
        };

        auto try_spill_slot_tokens = [&](int sid, const std::vector<int32_t>& toks, bool sync = false) {
            if (!ssd_spill_enabled || sid < 0 || sid >= max_slots) return;
            int valid_len = (int)toks.size();
            if (valid_len < kSsdMinSpillTokens) return;
            if (ssd_cache_->has_exact_snapshot(toks)) return;
            auto t0 = std::chrono::steady_clock::now();
            std::vector<uint8_t> payload;
            if (!model_.export_slot_state(sid, valid_len, payload)) return;
            const double export_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            const double payload_mib = (double)payload.size() / (1024.0 * 1024.0);
            if (sync) {
                if (ssd_cache_->save(toks, payload)) {
                    double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    fprintf(stderr, "[warpgrid-ssd] spilled slot %d: %d tokens (%.1f MiB) in %.1f ms\n",
                            sid, valid_len, payload_mib, ms);
                    maybe_refresh_ssd_profile();
                }
                return;
            }
            std::vector<int32_t> toks_copy = toks;
            bool queued = ssd_cache_->save_async(
                std::move(toks_copy), std::move(payload),
                [this, sid, valid_len, payload_mib, export_ms](bool ok, double io_ms) {
                    if (ok) {
                        fprintf(stderr, "[warpgrid-ssd] spilled slot %d: %d tokens (%.1f MiB) async (export %.1f ms, disk %.1f ms)\n",
                                sid, valid_len, payload_mib, export_ms, io_ms);
                        {
                            std::lock_guard<std::mutex> lk(sched_mu_);
                            ssd_profile_dirty_ = true;
                        }
                        sched_cv_.notify_one();
                    } else {
                        fprintf(stderr, "[warpgrid-ssd] async spill failed for slot %d: %d tokens (%.1f MiB)\n",
                                sid, valid_len, payload_mib);
                    }
                });
            if (!queued) {
                fprintf(stderr, "[warpgrid-ssd] skipped async spill for slot %d: %d tokens (%.1f MiB) (queue full or duplicate)\n",
                        sid, valid_len, payload_mib);
            }
        };

        auto try_spill_slot = [&](int sid, bool sync = false) {
            if (!ssd_spill_enabled || sid < 0 || sid >= max_slots) return;
            if (slot_pc_info.enabled) {
                const auto& toks = slot_pc.slot_tokens(sid);
                int valid_len = (int)toks.size();
                if (valid_len < kSsdMinSpillTokens) return;
                int mw = slot_pc.slot_max_written(sid);
                if (slot_pc_info.sliding_window > 0 && slot_pc_info.kv_ring_cap > 0 &&
                    mw > slot_pc_info.kv_ring_cap &&
                    (mw - valid_len) > (slot_pc_info.kv_ring_cap - slot_pc_info.sliding_window)) {
                    return;
                }
                if (!slot_pc.slot_swa_complete(sid, valid_len)) {
                    return;
                }
                try_spill_slot_tokens(sid, toks, sync);
                return;
            }
            int min_suf = model_.exact_decoder_suffix_min_rows();
            for (const auto& ar : active) {
                if (ar && ar->slot_id == sid && ar->pos >= kSsdMinSpillTokens &&
                    ar->pos <= (int)ar->prompt_ids.size()) {
                    if (ar->decoder_suffix_origin > 0 && ar->pos < ar->decoder_suffix_origin + min_suf) {
                        return;
                    }
                    std::vector<int32_t> toks(ar->prompt_ids.begin(), ar->prompt_ids.begin() + ar->pos);
                    try_spill_slot_tokens(sid, toks, sync);
                    return;
                }
            }
        };

        auto has_active_leader = [&]() -> bool {
            for (const auto& r : active) {
                if (!r->prefill_done && r->shared_checkpoint_pos > 0 && r->pos < r->shared_checkpoint_pos) {
                    return true;
                }
            }
            return false;
        };

        // Pre-warm decode & speculative CUDA graphs at startup so the first request pays zero capture latency.
        const char* skip_wu = std::getenv("WARPGRID_SKIP_WARMUP");
        bool do_warmup = !(skip_wu && skip_wu[0] == '1' && skip_wu[1] == '\0');
        int max_wu_t = std::min({model_.supports_dspark_tree() ? kMaxDraftTokens : 6, model_.supports_dspark_tree() ? kMaxDraftTokens : (model_.draft_k + 1), model_.max_batch_tokens, std::max(0, model_.max_seq_len - 1)});
        int wu_b = std::min({5, model_.draft_k, model_.max_batch_tokens, std::max(0, model_.max_seq_len - 1)});
        if (do_warmup && model_.draft_k > 0 && model_.max_dspark_slots() > 0 && max_slots > 0 &&
            model_.dflash2_dir.empty() && max_wu_t >= 1 && wu_b >= 1 && ensure_blocks(0, max_wu_t + 2)) {
            auto t_wu0 = std::chrono::steady_clock::now();
            int32_t w_toks[kMaxDraftTokens] = {1, 1, 1, 1, 1, 1, 1, 1};
            int32_t w_out[kMaxDraftTokens] = {};
            int32_t w_drafts[kMaxDraftTokens] = {};
            // Two passes per shape: pass 0 warms lazy scratch/cuBLAS, pass 1 captures the CUDA graph.
            for (int rep = 0; rep < 2; ++rep) {
                model_.forward_and_greedy(w_toks, 1, 0, 0);
            }
            model_.commit_dspark_context(1, 0);
            int wb_start = model_.has_dspark_confidence() ? std::min(3, wu_b) : std::min(2, wu_b);
            for (int wb = wb_start; wb <= wu_b; ++wb) {
                for (int rep = 0; rep < 2; ++rep) {
                    model_.draft_tokens(w_toks[0], 1, wb, w_drafts, 0);
                }
            }
            for (int wt = 2; wt <= max_wu_t; ++wt) {
                for (int rep = 0; rep < 2; ++rep) {
                    model_.forward_verify_greedy(w_toks, wt, 1, w_out);
                }
            }
            release_slot(0);
            if (slot_pc_info.enabled) slot_pc.clear_slot(0);
            slot_dspark_valid[0] = false;
            slot_dspark_start[0] = -1;
            slot_dspark_written[0] = 0;
            double wu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wu0).count();
            fprintf(stderr, "[server] warmed up & captured decode/spec CUDA graphs (T=1..%d, draft B=%d) in %.1f ms\n",
                    max_wu_t, wu_b, wu_ms);
        }

        const char* spec_timing_env = std::getenv("WARPGRID_SPEC_TIMING");
        bool log_spec_timing = (spec_timing_env && spec_timing_env[0] == '1' && spec_timing_env[1] == '\0');
        struct SpecTimingAccum {
            double draft_ms = 0.0;
            double verify_ms = 0.0;
            double commit_ms = 0.0;
            double other_ms = 0.0;
            double verify_ms_by_t[9] = {};
            int verify_cnt_by_t[9] = {};
            int steps = 0;
            int drafted = 0;
            int accepted = 0;
            int sib_wins = 0;
            void reset() { *this = SpecTimingAccum{}; }
        } c1_timing, c1_sampled_timing;
        const void* c1_cached_req = nullptr;
        int c1_cached_pos = -1;
        int c1_cached_B = 0;
        int32_t c1_cached_drafts[kMaxDraftTokens] = {};
        float c1_cached_probs[kMaxDraftTokens] = {};
        int32_t c1_cached_sib_drafts[3][3] = {};
        float c1_cached_sib_probs[5] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        const void* c1_sampled_cached_req = nullptr;
        int c1_sampled_cached_pos = -1;
        int c1_sampled_cached_B = 0;
        float c1_sampled_cached_temp = 0.0f;
        float c1_sampled_cached_top_p = 1.0f;
        int c1_sampled_cached_top_k = 0;
        int32_t c1_sampled_cached_drafts[kMaxDraftTokens] = {};
        auto invalidate_c1_sampled_cache = [&]() {
            c1_sampled_cached_req = nullptr;
            c1_sampled_cached_pos = -1;
            c1_sampled_cached_B = 0;
        };
        int batch_cached_B = 0;
        int batch_cached_L = 0;
        const void* batch_cached_reqs[kMaxBatchSlots] = {};
        int32_t batch_cached_slots[kMaxBatchSlots] = {};
        int32_t batch_cached_pos[kMaxBatchSlots] = {};
        int32_t batch_cached_anchors[kMaxBatchSlots] = {};
        int32_t batch_cached_drafts[kMaxBatchVerifyTokens] = {};
        float batch_cached_probs[kMaxBatchVerifyTokens] = {};
        auto invalidate_batch_draft_cache = [&]() {
            batch_cached_B = 0;
            batch_cached_L = 0;
        };

        double decode_burst_budget_ms = 0.0;
        if (const char* env_burst = std::getenv("WARPGRID_DECODE_BURST_MS")) {
            char* endp = nullptr;
            double v = std::strtod(env_burst, &endp);
            if (endp && endp != env_burst && std::isfinite(v) && v >= 0.0) {
                decode_burst_budget_ms = v;
            }
        }
        bool decode_burst_active = false;
        auto decode_burst_start = std::chrono::steady_clock::now();

        while (!stop_worker_) {
            maybe_refresh_ssd_profile();
            // Decode-priority bounded burst: when at least one request is already decoding,
            // let active decoders run uninterrupted for up to `decode_burst_budget_ms` before
            // admitting/prefilling incoming requests. Short turns finish at full decode tok/s
            // without mid-stream prefill stalls, while long turns still yield fairly and
            // incoming arrivals coalesce for batched prefill.
            bool has_active_decoders = false;
            bool has_short_prefill_work = false;
            for (const auto& r : active) {
                if (r->prefill_done && !r->cancelled) {
                    has_active_decoders = true;
                } else if (!r->prefill_done && !r->cancelled && r->prompt_ids.size() <= (size_t)kShortPrefillWorkMaxTokens) {
                    has_short_prefill_work = true;
                }
            }
            if (has_active_decoders && !has_short_prefill_work) {
                std::lock_guard<std::mutex> lk(sched_mu_);
                for (const auto& p_req : pending_) {
                    if (p_req && !p_req->cancelled.load(std::memory_order_relaxed) &&
                        p_req->prompt_ids.size() <= (size_t)kShortPrefillWorkMaxTokens) {
                        has_short_prefill_work = true;
                        break;
                    }
                }
            }
            bool yield_for_prefill = false;
            if (!has_active_decoders) {
                decode_burst_active = false;
            } else if (has_short_prefill_work) {
                // Short-context prefills (<= 1024 total tokens) complete in milliseconds and
                // should join the decode batch immediately without deferral.
                yield_for_prefill = true;
            } else {
                auto now = std::chrono::steady_clock::now();
                if (!decode_burst_active) {
                    decode_burst_active = true;
                    decode_burst_start = now;
                }
                double burst_elapsed_ms = std::chrono::duration<double, std::milli>(now - decode_burst_start).count();
                if (decode_burst_budget_ms <= 0.0 || burst_elapsed_ms >= decode_burst_budget_ms) {
                    yield_for_prefill = true;
                }
            }
            bool defer_prefill_for_decode = has_active_decoders && !yield_for_prefill;
            bool ran_prefill_work = false;

            // 1. Admit pending requests into free slots using cross-slot paged RadixPrefixCache!
            if (!defer_prefill_for_decode) {
                std::unique_lock<std::mutex> lk(sched_mu_);
                if (active.empty() && pending_.empty()) {
                    sched_cv_.wait(lk, [&]() { return stop_worker_ || ssd_profile_dirty_ || !pending_.empty(); });
                    if (stop_worker_) break;
                    if (ssd_profile_dirty_) {
                        ssd_profile_dirty_ = false;
                        lk.unlock();
                        maybe_refresh_ssd_profile();
                        continue;
                    }
                    if (max_slots >= 2 && pending_.size() == 1 && pending_[0]->prompt_ids.size() <= (size_t)kShortBatchPrefillMaxTokens) {
                        auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(1500);
                        sched_cv_.wait_until(lk, deadline, [&]() { return stop_worker_ || (int)pending_.size() >= max_slots; });
                        if (stop_worker_) break;
                    }
                }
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
                    for (size_t i = 0; i < pending_.size(); ++i) {
                        int hit = 0;
                        if (slot_pc_info.enabled) {
                            int live_hit = slot_pc.peek_best_hit(pending_[i]->prompt_ids, slot_used, model_.max_dspark_slots(),
                                                                 model_.draft_k > 0 && (pending_[i]->temperature <= 0.0f || model_.supports_sampled_verify()),
                                                                 &slot_dspark_valid, &slot_dspark_written);
                            int ssd_hit = ssd_spill_enabled
                                ? ssd_cache_->peek_best_match(pending_[i]->prompt_ids, kSsdMinSpillTokens) : 0;
                            hit = (ssd_hit >= kSsdMinSpillTokens && ssd_hit >= live_hit + kSsdMinGainTokens)
                                ? ssd_hit : live_hit;
                        } else {
                            int vram_hit = prefix_cache.peek_prefix_hit(pending_[i]->prompt_ids);
                            int ssd_hit = ssd_spill_enabled
                                ? ssd_cache_->peek_best_match(pending_[i]->prompt_ids, kSsdMinSpillTokens) : 0;
                            hit = (ssd_hit >= kSsdMinSpillTokens && ssd_hit >= vram_hit + kSsdMinGainTokens)
                                ? ssd_hit : vram_hit;
                        }
                        int rem = (int)pending_[i]->prompt_ids.size() - hit;
                        if (rem < best_rem) {
                            best_rem = rem;
                            best_idx = i;
                            best_peek_hit = hit;
                        }
                    }

                    auto req = pending_[best_idx];
                    int peek_hit = best_peek_hit;
                    // Leader/follower detection: if another queued request shares a longer uncached
                    // prefix with `req`, admit `req` alone first so it prefills and publishes that
                    // shared prefix before followers are admitted!
                    int shared_lcp = 0;
                    if (!slot_pc_info.enabled) {
                        for (size_t j = 0; j < pending_.size(); ++j) {
                            if (j == best_idx) continue;
                            int lcp = compute_lcp_aligned(req->prompt_ids, pending_[j]->prompt_ids);
                            if (lcp > peek_hit && lcp > shared_lcp) shared_lcp = lcp;
                        }
                    }

                    admitting_req = req;
                    pending_.erase(pending_.begin() + (ptrdiff_t)best_idx);
                    if (slot_pc_info.enabled) {
                        SlotPrefixSelection sel{};
                        int ssd_hit = 0;
                        if (req->images.empty()) {
                            sel = slot_pc.select_slot(
                                req->prompt_ids, slot_used, model_.max_dspark_slots(),
                                model_.draft_k > 0 && (req->temperature <= 0.0f || model_.supports_sampled_verify()),
                                &slot_dspark_valid, &slot_dspark_written);
                            ssd_hit = ssd_spill_enabled
                                ? ssd_cache_->peek_best_match(req->prompt_ids, kSsdMinSpillTokens) : 0;
                        }
                        bool restored_ssd = false;
                        int sid = (sel.slot_id >= 0) ? sel.slot_id : first_free;
                        int hit_tokens = sel.hit_tokens;
                        bool reuse_dspark = sel.dspark_reusable;

                        if (ssd_spill_enabled && ssd_hit >= kSsdMinSpillTokens &&
                            ssd_hit >= sel.hit_tokens + kSsdMinGainTokens) {
                            int evict_sid = slot_pc.select_evict_slot(slot_used);
                            if (evict_sid < 0) evict_sid = first_free;
                            lk.unlock();
                            try_spill_slot(evict_sid);
                            auto t_imp0 = std::chrono::steady_clock::now();
                            std::vector<int32_t> snap_toks;
                            std::vector<uint8_t> snap_payload;
                            if (ssd_cache_->load_best_match(req->prompt_ids, snap_toks, snap_payload, kSsdMinSpillTokens) &&
                                !snap_toks.empty() && snap_toks.size() < req->prompt_ids.size() &&
                                model_.import_slot_state(evict_sid, (int)snap_toks.size(), snap_payload)) {
                                slot_pc.restore_slot(evict_sid, snap_toks);
                                sid = evict_sid;
                                hit_tokens = (int)snap_toks.size();
                                restored_ssd = true;
                                reuse_dspark = false;
                                slot_dspark_valid[sid] = false;
                                slot_dspark_start[sid] = -1;
                                slot_dspark_written[sid] = 0;
                                double imp_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_imp0).count();
                                fprintf(stderr, "[warpgrid-ssd] restored slot %d: %d/%zu tokens (%.1f MiB) in %.1f ms\n",
                                        sid, hit_tokens, req->prompt_ids.size(),
                                        (double)snap_payload.size() / (1024.0 * 1024.0), imp_ms);
                            }
                            lk.lock();
                        }

                        if (!restored_ssd && ssd_spill_enabled &&
                            slot_pc.slot_len(sid) >= (size_t)kSsdMinSpillTokens &&
                            (hit_tokens == 0 || slot_pc.slot_len(sid) > (size_t)hit_tokens + (size_t)kSsdMinGainTokens)) {
                            lk.unlock();
                            try_spill_slot(sid);
                            lk.lock();
                        }

                        if (req->cancelled.load(std::memory_order_relaxed)) {
                            admitting_req.reset();
                            metrics_.on_dequeue();
                            req->mark_done();
                            continue;
                        }

                        slot_used[sid] = true;
                        slot_blocks[sid].clear();
                        req->slot_id = sid;
                        req->cached_tokens = hit_tokens;
                        req->reuse_dspark_cache = reuse_dspark;
                        req->in_place_hit = (hit_tokens > 0 && !restored_ssd);
                        req->hit_snap_id = -1;
                        req->shared_checkpoint_pos = 0;
                    } else {
                        int vram_hit = req->images.empty() ? prefix_cache.peek_prefix_hit(req->prompt_ids) : 0;
                        int ssd_hit = (ssd_spill_enabled && req->images.empty())
                            ? ssd_cache_->peek_best_match(req->prompt_ids, kSsdMinSpillTokens) : 0;
                        bool restored_ssd = false;
                        if (ssd_spill_enabled && ssd_hit >= kSsdMinSpillTokens &&
                            ssd_hit >= vram_hit + kSsdMinGainTokens) {
                            lk.unlock();
                            auto t_imp0 = std::chrono::steady_clock::now();
                            std::vector<int32_t> snap_toks;
                            std::vector<uint8_t> snap_payload;
                            if (ssd_cache_->load_best_match(req->prompt_ids, snap_toks, snap_payload, kSsdMinSpillTokens) &&
                                !snap_toks.empty() && snap_toks.size() < req->prompt_ids.size() &&
                                ensure_blocks(first_free, (int)snap_toks.size()) &&
                                model_.import_slot_state(first_free, (int)snap_toks.size(), snap_payload)) {
                                slot_used[first_free] = true;
                                req->slot_id = first_free;
                                req->cached_tokens = (int)snap_toks.size();
                                req->hit_snap_id = -1;
                                req->shared_checkpoint_pos = (model_.num_snapshots > 0 && shared_lcp > req->cached_tokens) ? shared_lcp : 0;
                                slot_dspark_valid[first_free] = false;
                                slot_dspark_start[first_free] = -1;
                                slot_dspark_written[first_free] = 0;
                                if (model_.num_snapshots > 0 &&
                                    snap_toks.size() >= (size_t)kKvBlockSize &&
                                    (snap_toks.size() % (size_t)kKvBlockSize) == 0u) {
                                    int32_t snap_sid = prefix_cache.alloc_snapshot();
                                    if (snap_sid >= 0) model_.save_boundary_snapshot(first_free, snap_sid);
                                    prefix_cache.publish_prefix(snap_toks, (int)snap_toks.size() / kKvBlockSize,
                                                                slot_blocks[first_free], snap_sid);
                                    model_.set_slot_block_table(first_free, slot_blocks[first_free].data(),
                                                                (int)slot_blocks[first_free].size());
                                }
                                restored_ssd = true;
                                double imp_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_imp0).count();
                                fprintf(stderr, "[warpgrid-ssd] restored paged slot %d: %d/%zu tokens (%.1f MiB) in %.1f ms\n",
                                        first_free, req->cached_tokens, req->prompt_ids.size(),
                                        (double)snap_payload.size() / (1024.0 * 1024.0), imp_ms);
                            } else {
                                prefix_cache.release_slot_blocks(slot_blocks[first_free]);
                            }
                            lk.lock();
                        }
                        if (req->cancelled.load(std::memory_order_relaxed)) {
                            if (restored_ssd) {
                                release_slot(first_free);
                            }
                            admitting_req.reset();
                            metrics_.on_dequeue();
                            req->mark_done();
                            continue;
                        }
                        if (!restored_ssd) {
                            PrefixMatch match{};
                            if (req->images.empty()) {
                                match = prefix_cache.acquire_prefix(req->prompt_ids);
                            }
                            slot_used[first_free] = true;
                            slot_blocks[first_free] = std::move(match.phys_blocks);
                            req->slot_id = first_free;
                            req->cached_tokens = match.hit_tokens;
                            req->hit_snap_id = match.snap_id;
                            req->shared_checkpoint_pos = (model_.num_snapshots > 0) ? shared_lcp : 0;
                            if (!slot_blocks[first_free].empty()) {
                                model_.set_slot_block_table(first_free, slot_blocks[first_free].data(),
                                                            (int)slot_blocks[first_free].size());
                            }
                        }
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
            int chunk = has_active_decoders ? std::min(model_.max_batch_tokens, kShortPrefillWorkMaxTokens) : model_.max_batch_tokens;
            bool did_heavy_chunk = false;
            bool defer_heavy_for_ttft = false;
            bool pool_blocked_admission = false;
            for (const auto& r : active) {
                if (r->prefill_done && r->generated < 4) { defer_heavy_for_ttft = true; break; }
            }

            if (!defer_prefill_for_decode) {
            // 2a. Initialize any newly admitted prefilling requests, then batch-prefill
            //     concurrent short greedy prompts in one shared dense+MoE forward pass.
            for (size_t idx = 0; idx < active.size(); ) {
                auto r = active[idx];
                if (r->prefill_done || r->prefill_initialized) { ++idx; continue; }
                if (r->cancelled.load(std::memory_order_relaxed)) {
                    finish_active_at(idx);
                    continue;
                }
                int plen = (int)r->prompt_ids.size();
                if (plen >= model_.max_seq_len) {
                    finish_active_at(idx, format_context_length_exceeded_message(plen, model_.max_seq_len),
                                     400, "invalid_request_error", "context_length_exceeded");
                    continue;
                }
                if (r->max_tokens > model_.max_seq_len - plen) {
                    r->max_tokens = model_.max_seq_len - plen;
                }
                if (r->cached_tokens == 0 && model_.in_place_prefix_cache()) {
                    prefix_cache.init(model_.num_kv_blocks, model_.num_snapshots);
                }
                bool preempted_init = false;
                if (!ensure_blocks(r->slot_id, plen, &preempted_init)) {
                    size_t cur_idx = idx;
                    if (preempted_init) {
                        for (size_t j = 0; j < active.size(); ++j) {
                            if (active[j] == r) { cur_idx = j; break; }
                        }
                    }
                    if (!slot_pc_info.enabled && active.size() > 1) {
                        int dsid = r->slot_id;
                        if (r->hit_snap_id >= 0) {
                            prefix_cache.release_snapshot_pin(r->hit_snap_id);
                            r->hit_snap_id = -1;
                        }
                        prefix_cache.release_slot_blocks(slot_blocks[dsid]);
                        slot_used[dsid] = false;
                        slot_dspark_valid[dsid] = false;
                        slot_dspark_start[dsid] = -1;
                        slot_dspark_written[dsid] = 0;
                        metrics_.clear_slot(dsid);
                        r->slot_id = -1;
                        r->pos = 0;
                        r->cached_tokens = 0;
                        r->prefill_initialized = false;
                        r->prefill_done = false;
                        r->dspark_ready = false;
                        r->decoder_suffix_origin = 0;
                        auto deferred = active[cur_idx];
                        active.erase(active.begin() + (ptrdiff_t)cur_idx);
                        {
                            std::lock_guard<std::mutex> lk(sched_mu_);
                            pending_.push_back(std::move(deferred));
                        }
                        metrics_.on_enqueue();
                        pool_blocked_admission = true;
                        break;
                    }
                    finish_active_at(cur_idx, "KV cache block pool exhausted",
                                     503, "server_error", "kv_cache_exhausted");
                    if (preempted_init) break;
                    continue;
                }
                if (preempted_init) {
                    for (size_t j = 0; j < active.size(); ++j) {
                        if (active[j] == r) { idx = j; break; }
                    }
                }
                invalidate_batch_draft_cache();
                if (r->slot_id == 0) {
                    c1_cached_B = 0;
                    c1_cached_req = nullptr;
                    c1_cached_pos = -1;
                    invalidate_c1_sampled_cache();
                }
                r->can_commit_ds = false;
                if (slot_pc_info.enabled) {
                    slot_pc.on_admit(r->slot_id, r->cached_tokens);
                    if (r->cached_tokens > 0) {
                        r->pos = r->cached_tokens;
                        if (r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0 &&
                            (r->temperature <= 0.0f || model_.supports_sampled_verify())) {
                            int ds_swa = slot_pc_info.dspark_swa;
                            int ds_cap = ds_swa;
                            if ((r->reuse_dspark_cache || r->in_place_hit) && slot_dspark_valid[r->slot_id] &&
                                can_resume_dspark_in_place(slot_dspark_start[r->slot_id], slot_dspark_written[r->slot_id],
                                                           r->cached_tokens, plen, ds_swa, ds_cap)) {
                                if (ds_swa > 0 && slot_dspark_written[r->slot_id] > r->cached_tokens &&
                                    slot_dspark_written[r->slot_id] > ds_cap) {
                                    slot_dspark_start[r->slot_id] = -1;
                                }
                                slot_dspark_written[r->slot_id] = r->cached_tokens;
                                r->can_commit_ds = true;
                            } else {
                                model_.reset_dspark_cache(r->slot_id);
                                slot_dspark_valid[r->slot_id] = false;
                                slot_dspark_start[r->slot_id] = -1;
                                slot_dspark_written[r->slot_id] = r->cached_tokens;
                                r->can_commit_ds = true;
                            }
                        } else {
                            slot_dspark_valid[r->slot_id] = false;
                            slot_dspark_start[r->slot_id] = -1;
                            slot_dspark_written[r->slot_id] = 0;
                        }
                    } else {
                        model_.reset_cache(r->slot_id);
                        r->pos = 0;
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = 0;
                        if (r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0) {
                            r->can_commit_ds = true;
                        }
                    }
                } else {
                    if (r->cached_tokens > 0) {
                        if (r->hit_snap_id >= 0) {
                            model_.restore_boundary_snapshot(r->slot_id, r->hit_snap_id);
                            prefix_cache.release_snapshot_pin(r->hit_snap_id);
                            r->hit_snap_id = -1;
                        }
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                        r->pos = r->cached_tokens;
                        if (r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0 &&
                            (r->temperature <= 0.0f || model_.supports_sampled_verify())) {
                            model_.reset_dspark_cache(r->slot_id);
                            slot_dspark_written[r->slot_id] = r->cached_tokens;
                            r->can_commit_ds = true;
                        }
                    } else {
                        model_.reset_cache(r->slot_id);
                        r->pos = 0;
                        slot_dspark_start[r->slot_id] = -1;
                    }
                    if (r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0 && r->cached_tokens == 0) {
                        slot_dspark_valid[r->slot_id] = true;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = 0;
                        r->can_commit_ds = true;
                    }
                }
                if (!r->images.empty() && has_image_tokens_at_or_after(r->prompt_ids, tok_.image_token_id, r->pos)) {
                    try {
                        model_.prepare_slot_vision(r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                    } catch (const std::exception& e) {
                        finish_active_at(idx, e.what(), 400, "invalid_request_error", "vision_error");
                        continue;
                    }
                } else {
                    model_.clear_slot_vision(r->slot_id);
                }
                bool need_cp_split = (model_.num_snapshots > 0) && r->images.empty();
                r->cp_shared = (need_cp_split && r->shared_checkpoint_pos > r->pos && r->shared_checkpoint_pos < plen)
                    ? r->shared_checkpoint_pos : 0;
                r->cp_end = (need_cp_split && plen > kKvBlockSize)
                    ? (((plen - 1) / kKvBlockSize) * kKvBlockSize) : 0;
                if (r->cp_end <= r->pos) r->cp_end = 0;
                r->cp_ssd = 0;
                if (ssd_spill_enabled && r->images.empty() && plen >= kSsdMinSpillTokens && (plen - r->pos) >= kSsdMinGainTokens) {
                    int cand = compute_deepseek_ssd_prefill_checkpoint(r->prompt_ids, tok_, slot_pc_info.comp_ratio_align);
                    if (cand >= kSsdMinSpillTokens && cand > r->pos && cand < plen) {
                        r->cp_ssd = cand;
                    }
                }
                r->prefill_initialized = true;
                ++idx;
            }

            {
                std::vector<size_t> bp_idx;
                int bp_total_T = 0;
                for (size_t idx = 0; idx < active.size() && bp_idx.size() < kMaxBatchPrefillReqs; ++idx) {
                    const auto& r = active[idx];
                    if (r->prefill_done || r->cancelled || !r->prefill_initialized || !r->images.empty()) continue;
                    if (r->temperature > 0.0f || r->grammar_active() || r->think_tracker.end_message_bias() > 0.0f || r->cp_shared > 0 || r->cp_end > 0 || r->cp_ssd > 0) continue;
                    int plen = (int)r->prompt_ids.size();
                    int rem = plen - r->pos;
                    if (rem <= 0 || rem > kShortBatchPrefillMaxTokens) continue;
                    if (bp_total_T + rem > chunk) continue;
                    bp_idx.push_back(idx);
                    bp_total_T += rem;
                }
                if (bp_idx.size() >= 2) {
                    int n_bp = (int)bp_idx.size();
                    std::vector<int32_t> bp_tokens;
                    bp_tokens.reserve((size_t)bp_total_T);
                    std::vector<int32_t> bp_slots(n_bp), bp_pos(n_bp), bp_lens(n_bp), bp_offs(n_bp), bp_out(n_bp, 0);
                    int off = 0;
                    for (int j = 0; j < n_bp; ++j) {
                        const auto& r = active[bp_idx[(size_t)j]];
                        int rem = (int)r->prompt_ids.size() - r->pos;
                        bp_slots[(size_t)j] = r->slot_id;
                        bp_pos[(size_t)j] = r->pos;
                        bp_lens[(size_t)j] = rem;
                        bp_offs[(size_t)j] = off;
                        bp_tokens.insert(bp_tokens.end(), r->prompt_ids.begin() + r->pos, r->prompt_ids.end());
                        off += rem;
                    }
                    if (model_.forward_batch_prefill_greedy(
                            bp_tokens.data(), bp_slots.data(), bp_pos.data(), bp_lens.data(), n_bp, bp_out.data())) {
                        ran_prefill_work = true;
                        std::vector<int32_t> ds_counts, ds_pos, ds_slots, ds_offs;
                        std::vector<size_t> finished_idx;
                        for (int j = 0; j < n_bp; ++j) {
                            auto& r = active[bp_idx[(size_t)j]];
                            int32_t first_tok = bp_out[(size_t)j];
                            r->prefill_done = true;
                            r->last_tok = first_tok;
                            r->think_tracker.on_token(first_tok);
                            r->generated = 1;
                            r->push_token(first_tok);
                            bool finished_on_first = (first_tok == tok_.eos_id || r->generated >= r->max_tokens);
                            if (r->can_commit_ds && !finished_on_first) {
                                ds_counts.push_back(bp_lens[(size_t)j]);
                                ds_pos.push_back(bp_pos[(size_t)j]);
                                ds_slots.push_back(bp_slots[(size_t)j]);
                                ds_offs.push_back(bp_offs[(size_t)j]);
                                if (slot_dspark_start[r->slot_id] < 0) slot_dspark_start[r->slot_id] = bp_pos[(size_t)j];
                                slot_dspark_written[r->slot_id] = bp_pos[(size_t)j] + bp_lens[(size_t)j];
                                slot_dspark_valid[r->slot_id] = true;
                                r->dspark_ready = true;
                            } else if (r->can_commit_ds && finished_on_first) {
                                slot_dspark_valid[r->slot_id] = false;
                                slot_dspark_start[r->slot_id] = -1;
                            }
                            if (slot_pc_info.enabled) {
                                slot_pc.record_tokens(r->slot_id, bp_pos[(size_t)j],
                                                      r->prompt_ids.data() + bp_pos[(size_t)j], bp_lens[(size_t)j]);
                            }
                            r->pos = bp_pos[(size_t)j] + bp_lens[(size_t)j];
                            publish_slot(r);
                            defer_heavy_for_ttft = true;
                            if (finished_on_first) finished_idx.push_back(bp_idx[(size_t)j]);
                        }
                        if (!ds_counts.empty()) {
                            model_.commit_dspark_context_batch(
                                ds_counts.data(), ds_pos.data(), ds_slots.data(), ds_offs.data(), (int)ds_counts.size());
                        }
                        for (auto it = finished_idx.rbegin(); it != finished_idx.rend(); ++it) {
                            auto& r = active[*it];
                            r->mark_done();
                            release_slot(r->slot_id);
                            active.erase(active.begin() + (ptrdiff_t)(*it));
                        }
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
                    if (did_heavy_chunk || defer_heavy_for_ttft) { ++idx; continue; }
                    if (has_active_leader() && !is_leader) { ++idx; continue; }
                }

                int p = r->pos;
                int next_cp = 0;
                auto consider_cp = [&](int cp) {
                    if (cp > p && (next_cp == 0 || cp < next_cp)) next_cp = cp;
                };
                consider_cp(r->cp_shared);
                consider_cp(r->cp_end);
                consider_cp(r->cp_ssd);
                ExactDecoderSuffixPlan splan = plan_exact_decoder_suffix_chunk(
                    p, chunk, plen, next_cp, model_.exact_decoder_suffix_min_rows(),
                    r->decoder_suffix_origin, true, kKvBlockSize);
                int n = splan.chunk_len;
                bool encoder_only = splan.encoder_only;
                bool last = (p + n == plen);
                model_.set_prefill_decoder_suffix(encoder_only, encoder_only ? 0 : splan.suffix_origin);
                int32_t first_tok = 0;
                const float prefill_tb = last ? r->think_tracker.end_message_bias() : 0.0f;
                if (last && (r->temperature > 0.0f || r->grammar_constraining() || prefill_tb > 0.0f)) {
                    model_.forward_logits(r->prompt_ids.data() + p, n, p, logits, r->slot_id);
                    if (r->grammar_constraining()) {
                        r->grammar->apply_mask(logits.data(), (int)logits.size());
                    }
                    const int32_t prefill_btok = (prefill_tb > 0.0f) ? r->think_tracker.end_message_id : -1;
                    first_tok = sample_token(logits, r->temperature, r->top_p, r->rng, r->top_k, prefill_btok, prefill_tb);
                } else {
                    first_tok = model_.forward_and_greedy(r->prompt_ids.data() + p, n, p, r->slot_id);
                }
                ran_prefill_work = true;
                if (encoder_only) {
                    r->decoder_suffix_origin = splan.suffix_origin;
                }
                if (last) {
                    r->prefill_done = true;
                    r->last_tok = first_tok;
                    r->think_tracker.on_token(first_tok);
                    if (r->grammar) r->grammar->on_token(first_tok);
                    r->generated = 1;
                    r->push_token(first_tok);
                    if (hybrid_suffix_enabled && r->slot_id >= 0 && r->slot_id < max_slots) {
                        ngram_drafters[(size_t)r->slot_id].sync_history(r->prompt_ids, r->cached_tokens);
                    }
                }
                bool finished_on_first = (last && (first_tok == tok_.eos_id || r->generated >= r->max_tokens));
                if (r->can_commit_ds && !encoder_only && !finished_on_first) {
                    model_.commit_dspark_context(n, p, r->slot_id);
                    if (slot_dspark_start[r->slot_id] < 0) slot_dspark_start[r->slot_id] = p;
                    slot_dspark_written[r->slot_id] = p + n;
                    slot_dspark_valid[r->slot_id] = true;
                    r->dspark_ready = true;
                } else if (r->can_commit_ds && finished_on_first) {
                    slot_dspark_valid[r->slot_id] = false;
                    slot_dspark_start[r->slot_id] = -1;
                }
                if (slot_pc_info.enabled && r->images.empty()) {
                    slot_pc.record_tokens(r->slot_id, p, r->prompt_ids.data() + p, n);
                    if (encoder_only) {
                        int exact_swa = exact_decoder_suffix_min_valid_swa(
                            splan.suffix_origin, model_.exact_decoder_suffix_min_rows(), slot_pc_info.sliding_window);
                        slot_pc.set_min_valid_swa(r->slot_id, exact_swa);
                    }
                }
                p += n;
                r->pos = p;
                publish_slot(r);

                if (r->cp_ssd > 0 && p == r->cp_ssd) {
                    try_spill_slot(r->slot_id);
                    r->cp_ssd = 0;
                }

                if ((r->cp_shared > 0 && p == r->cp_shared) || (r->cp_end > 0 && p == r->cp_end)) {
                    int32_t sid = prefix_cache.alloc_snapshot();
                    if (sid >= 0) model_.save_boundary_snapshot(r->slot_id, sid);
                    prefix_cache.publish_prefix(r->prompt_ids, p / kKvBlockSize,
                                                slot_blocks[r->slot_id], sid);
                    model_.set_slot_block_table(r->slot_id, slot_blocks[r->slot_id].data(),
                                                (int)slot_blocks[r->slot_id].size());
                }
                if (!is_tiny) did_heavy_chunk = true;

                if (last) {
                    defer_heavy_for_ttft = true;
                    if (finished_on_first) {
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)idx);
                        continue;
                    }
                }
                ++idx;
            }
            if (yield_for_prefill && ran_prefill_work) {
                decode_burst_active = false;
            }
            } // !defer_prefill_for_decode

            if (active.empty()) continue;

            // Collect ready-to-decode slots
            std::vector<size_t> dec_indices;
            dec_indices.reserve(active.size());
            for (size_t i = 0; i < active.size(); ++i) {
                if (active[i]->prefill_done) dec_indices.push_back(i);
            }
            bool any_prefilling = (dec_indices.size() < active.size());

            // If more requests arrived and we have free slots (and aren't waiting on a leader),
            // admit them before decoding unless we have new decoders waiting for their first visible token
            // or we are inside a decode-priority burst!
            bool has_pending = false;
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                has_pending = !pending_.empty();
            }
            if (dec_indices.empty()) continue;
            if (has_pending && !pool_blocked_admission && (int)active.size() < max_slots && !has_active_leader() && !defer_heavy_for_ttft && !defer_prefill_for_decode) {
                continue;
            }

            // 3. Single active request on slot 0 with DSpark enabled -> speculative decode!
            bool skip_ds_batched_spec = false;
            if (!any_prefilling && active.size() == 1 && (!has_pending || pool_blocked_admission || defer_prefill_for_decode || (int)active.size() >= max_slots) &&
                active[0]->slot_id == 0 && active[0]->dspark_ready && model_.draft_k > 0 &&
                !active[0]->grammar_active() &&
                !active[0]->think_tracker.may_trigger_within(std::max(model_.draft_k, 7) + 1) &&
                (active[0]->temperature <= 0.0f || model_.supports_sampled_verify()))
            {
                invalidate_batch_draft_cache();
                auto& r = active[0];
                if (r->cancelled) {
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                    continue;
                }
                ensure_elastic_ctrl(r);
                int ctx_rem_solo = std::max(0, model_.max_seq_len - r->pos - 1);
                if (r->temperature > 0.0f) {
                    int rem_gen = r->max_tokens - r->generated;
                    if (rem_gen <= 0) {
                        invalidate_c1_sampled_cache();
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.clear();
                        continue;
                    }
                    auto eplan_s = r->elastic_ctrl.plan_width(
                        1, std::min(7, model_.draft_k), rem_gen, ctx_rem_solo, true, model_.max_batch_tokens);
                    int cur_k = eplan_s.width;
                    if (cur_k <= 0) {
                        invalidate_c1_sampled_cache();
                        skip_ds_batched_spec = true;
                    }
                    if (!skip_ds_batched_spec) {
                    int need_pos = std::min(model_.max_seq_len, r->pos + cur_k + 1);
                    if (!ensure_blocks(r->slot_id, need_pos)) {
                        invalidate_c1_sampled_cache();
                        finish_active_at(0, "KV cache block pool exhausted",
                                         503, "server_error", "kv_cache_exhausted");
                        continue;
                    }
                    c1_cached_B = 0;
                    c1_cached_req = nullptr;
                    c1_cached_pos = -1;
                    auto t_s0 = std::chrono::steady_clock::now();
                    int32_t drafts[kMaxDraftTokens] = {}, verify_in[kMaxDraftTokens] = {};
                    DraftTokenDist q_dists[kMaxDraftTokens] = {};
                    bool can_try_chain = (r->top_k >= 1 && r->top_k <= 64);
                    bool used_cached_sampled = (
                        can_try_chain &&
                        c1_sampled_cached_req == r.get() &&
                        c1_sampled_cached_pos == r->pos &&
                        c1_sampled_cached_B > 0 &&
                        c1_sampled_cached_temp == r->temperature &&
                        c1_sampled_cached_top_p == r->top_p &&
                        c1_sampled_cached_top_k == r->top_k);
                    if (used_cached_sampled) {
                        cur_k = std::min(cur_k, c1_sampled_cached_B);
                        for (int j = 0; j < cur_k; ++j) drafts[j] = c1_sampled_cached_drafts[j];
                    } else {
                        model_.draft_tokens_sampled(r->last_tok, r->pos, cur_k, r->temperature, r->top_p, r->rng,
                                                    drafts, q_dists, nullptr, 0, r->top_k);
                    }
                    auto t_s_after_draft = std::chrono::steady_clock::now();
                    verify_in[0] = r->last_tok;
                    for (int j = 0; j < cur_k; ++j) verify_in[j + 1] = drafts[j];
                    int next_B = (rem_gen > 1) ? std::min(7, model_.draft_k) : 0;
                    SpecVerifyResult vres{};
                    bool chained_sampled = false;
                    if (can_try_chain) {
                        uint64_t step_seed = ((uint64_t)(uint32_t)r->rng() << 32) | (uint64_t)(uint32_t)r->rng();
                        chained_sampled = model_.forward_verify_commit_draft_sampled(
                            verify_in, cur_k + 1, r->pos, next_B,
                            r->temperature, r->top_p, r->top_k, step_seed,
                            used_cached_sampled ? nullptr : q_dists,
                            &vres, c1_sampled_cached_drafts, 0);
                    }
                    if (!chained_sampled) {
                        invalidate_c1_sampled_cache();
                        if (used_cached_sampled) {
                            model_.draft_tokens_sampled(r->last_tok, r->pos, cur_k, r->temperature, r->top_p, r->rng,
                                                        drafts, q_dists, nullptr, 0, r->top_k);
                            for (int j = 0; j < cur_k; ++j) verify_in[j + 1] = drafts[j];
                        }
                        auto q_vec = draft_token_dists_to_vec(q_dists, cur_k);
                        vres = model_.forward_verify_sampled(
                            verify_in, cur_k + 1, r->pos, r->temperature, r->top_p, r->rng, &q_vec, 0, r->top_k);
                    }
                    auto t_s_after_verify = std::chrono::steady_clock::now();
                    int acc = std::clamp(vres.accepted, 0, cur_k);
                    int32_t bonus_tok = vres.next_token;
                    int emitted = acc + 1;
                    r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                    r->spec_drafted.fetch_add(cur_k, std::memory_order_relaxed);
                    r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                    if (chained_sampled) {
                        if (next_B > 0) {
                            c1_sampled_cached_req = r.get();
                            c1_sampled_cached_pos = r->pos + emitted;
                            c1_sampled_cached_B = next_B;
                            c1_sampled_cached_temp = r->temperature;
                            c1_sampled_cached_top_p = r->top_p;
                            c1_sampled_cached_top_k = r->top_k;
                        } else {
                            invalidate_c1_sampled_cache();
                        }
                    } else {
                        if (emitted < cur_k + 1) model_.rollback_conv_states(emitted, 0);
                        model_.commit_dspark_context(emitted, r->pos, 0);
                    }
                    slot_dspark_written[r->slot_id] = r->pos + emitted;
                    auto t_s_after_commit = std::chrono::steady_clock::now();
                    if (log_spec_timing) {
                        double d_ms = std::chrono::duration<double, std::milli>(t_s_after_draft - t_s0).count();
                        double v_ms = std::chrono::duration<double, std::milli>(t_s_after_verify - t_s_after_draft).count();
                        double c_ms = std::chrono::duration<double, std::milli>(t_s_after_commit - t_s_after_verify).count();
                        c1_sampled_timing.draft_ms += d_ms;
                        c1_sampled_timing.verify_ms += v_ms;
                        c1_sampled_timing.commit_ms += c_ms;
                        int vt = std::min(cur_k + 1, 8);
                        c1_sampled_timing.verify_ms_by_t[vt] += v_ms;
                        c1_sampled_timing.verify_cnt_by_t[vt] += 1;
                        c1_sampled_timing.steps += 1;
                        c1_sampled_timing.drafted += cur_k;
                        c1_sampled_timing.accepted += acc;
                    }
                    double sampled_round_ms = std::chrono::duration<double, std::milli>(t_s_after_commit - t_s0).count();
                    r->elastic_ctrl.observe_spec_round(1, cur_k, acc, emitted, sampled_round_ms);
                    r->dyn_k = r->elastic_ctrl.current_solo_k();
                    r->spec_ema = (float)(r->elastic_ctrl.ema_accept_rate() * (double)std::max(1, cur_k));
                    bool done = false;
                    for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                        r->think_tracker.on_token(drafts[j]);
                        r->push_token(drafts[j]);
                        r->generated++;
                        if (drafts[j] == tok_.eos_id) done = true;
                    }
                    if (!done && r->generated < r->max_tokens) {
                        r->last_tok = bonus_tok;
                        r->think_tracker.on_token(r->last_tok);
                        r->push_token(r->last_tok);
                        r->generated++;
                        if (r->last_tok == tok_.eos_id) done = true;
                    }
                    if (slot_pc_info.enabled && r->images.empty()) {
                        int32_t committed_toks[8];
                        committed_toks[0] = verify_in[0];
                        for (int j = 0; j < acc; ++j) committed_toks[j + 1] = drafts[j];
                        slot_pc.record_tokens(r->slot_id, r->pos, committed_toks, emitted, r->pos + cur_k + 1);
                    }
                    r->pos += emitted;
                    publish_slot(r);
                    if (done || r->generated >= r->max_tokens) {
                        invalidate_c1_sampled_cache();
                        if (log_spec_timing && c1_sampled_timing.steps > 0) {
                            double st = (double)c1_sampled_timing.steps;
                            fprintf(stderr,
                                    "[spec_timing c=1 sampled] steps=%d mean_k=%.2f mean_a=%.2f draft=%.2fms verify=%.2fms commit=%.2fms tot=%.2fms | by_T:",
                                    c1_sampled_timing.steps, (double)c1_sampled_timing.drafted / st, (double)c1_sampled_timing.accepted / st,
                                    c1_sampled_timing.draft_ms / st, c1_sampled_timing.verify_ms / st, c1_sampled_timing.commit_ms / st,
                                    (c1_sampled_timing.draft_ms + c1_sampled_timing.verify_ms + c1_sampled_timing.commit_ms) / st);
                            for (int vt = 1; vt <= 8; ++vt) {
                                if (c1_sampled_timing.verify_cnt_by_t[vt] > 0) {
                                    fprintf(stderr, " T=%d:%.2fms(%d)", vt,
                                            c1_sampled_timing.verify_ms_by_t[vt] / (double)c1_sampled_timing.verify_cnt_by_t[vt],
                                            c1_sampled_timing.verify_cnt_by_t[vt]);
                                }
                            }
                            fprintf(stderr, "\n");
                            c1_sampled_timing.reset();
                        }
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.clear();
                    }
                    continue;
                    }
                }
                if (!skip_ds_batched_spec) {
                invalidate_c1_sampled_cache();
                bool is_df2 = !model_.dflash2_dir.empty();
                bool use_conf_c1 = (!is_df2 && model_.has_dspark_confidence());
                int rem_gen_g = r->max_tokens - r->generated;
                if (rem_gen_g <= 0) {
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                    continue;
                }
                auto eplan_g = r->elastic_ctrl.plan_width(
                    1, model_.draft_k, rem_gen_g, ctx_rem_solo, false, model_.max_batch_tokens);
                int conf_b = model_.draft_k;
                int cur_k = (eplan_g.width <= 0)
                    ? 0
                    : std::min(is_df2 ? eplan_g.width : (use_conf_c1 ? conf_b : eplan_g.width), rem_gen_g);
                if (cur_k <= 0) {
                    skip_ds_batched_spec = true;
                } else {
                int32_t drafts[kMaxDraftTokens], verify_in[kMaxDraftTokens], verify_out[kMaxDraftTokens];
                int need_pos = std::min(model_.max_seq_len, r->pos + (model_.supports_dspark_tree() ? std::max(cur_k + 1, kMaxDraftTokens) : (cur_k + 1)));
                if (!ensure_blocks(r->slot_id, need_pos)) {
                    finish_active_at(0, "KV cache block pool exhausted",
                                     503, "server_error", "kv_cache_exhausted");
                    continue;
                }
                auto t_round0 = std::chrono::steady_clock::now();
                bool use_tree_c1 = (!is_df2 && use_conf_c1 && model_.supports_dspark_tree());
                bool used_cached_draft = (c1_cached_req == r.get() && c1_cached_pos == r->pos && c1_cached_B > 0);
                bool used_suffix_draft = false;
                ModelBackend::DraftTreePlan tree{};
                if (hybrid_suffix_enabled && !is_df2 && r->pos >= 3) {
                    int suffix_max_k = std::min({7, model_.max_batch_tokens - 1, r->max_tokens - r->generated});
                    int n_suf = select_hybrid_suffix_draft(ngram_drafters[0], r->last_tok, r->pos, suffix_max_k, drafts, 2);
                    if (n_suf >= 3) {
                        used_suffix_draft = true;
                        use_tree_c1 = false;
                        cur_k = n_suf;
                        c1_cached_B = 0;
                        c1_cached_req = nullptr;
                        c1_cached_pos = -1;
                        tree.k_main = cur_k;
                        tree.total_rows = cur_k + 1;
                        tree.tokens[0] = r->last_tok; tree.pos[0] = r->pos; tree.mask[0] = 1u; tree.parent_row[0] = -1;
                        for (int j = 0; j < cur_k; ++j) {
                            tree.tokens[j + 1] = drafts[j];
                            tree.pos[j + 1] = r->pos + j + 1;
                            tree.mask[j + 1] = (uint8_t)((1u << (j + 2)) - 1u);
                            tree.parent_row[j + 1] = j;
                        }
                    }
                }
                if (used_suffix_draft) {
                } else if (use_tree_c1) {
                    int32_t main_cand[8] = {};
                    float main_p[8] = {};
                    int32_t sib_cand[3][3] = {};
                    float sib_p[5] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f};
                    int avail_b = 0;
                    if (used_cached_draft) {
                        avail_b = std::min(c1_cached_B, cur_k);
                        for (int j = 0; j < avail_b; ++j) {
                            main_cand[j] = c1_cached_drafts[j];
                            main_p[j] = c1_cached_probs[j];
                        }
                        std::memcpy(sib_cand, c1_cached_sib_drafts, sizeof(sib_cand));
                        std::memcpy(sib_p, c1_cached_sib_probs, sizeof(sib_p));
                        c1_cached_B = 0;
                        c1_cached_req = nullptr;
                        c1_cached_pos = -1;
                    } else {
                        avail_b = cur_k;
                        model_.draft_tokens_tree_candidates(r->last_tok, r->pos, avail_b, main_cand, main_p, sib_cand, sib_p, 0);
                    }
                    tree = model_.select_draft_tree(r->last_tok, r->pos, main_cand, main_p, avail_b,
                                                    sib_cand, sib_p, r->max_tokens - r->generated, 0);
                    cur_k = tree.k_main;
                    for (int j = 0; j < cur_k; ++j) drafts[j] = main_cand[j];
                } else {
                    if (used_cached_draft) {
                        int avail_b = std::min(c1_cached_B, cur_k);
                        cur_k = model_.select_draft_k_from_probs(c1_cached_probs, avail_b, 0, r->pos);
                        for (int j = 0; j < cur_k; ++j) drafts[j] = c1_cached_drafts[j];
                        c1_cached_B = 0;
                        c1_cached_req = nullptr;
                        c1_cached_pos = -1;
                    } else {
                        cur_k = model_.draft_tokens_adaptive(r->last_tok, r->pos, cur_k, drafts, 0);
                    }
                    tree.k_main = cur_k;
                    tree.total_rows = cur_k + 1;
                    tree.tokens[0] = r->last_tok; tree.pos[0] = r->pos; tree.mask[0] = 1u; tree.parent_row[0] = -1;
                    for (int j = 0; j < cur_k; ++j) {
                        tree.tokens[j + 1] = drafts[j];
                        tree.pos[j + 1] = r->pos + j + 1;
                        tree.mask[j + 1] = (uint8_t)((1u << (j + 2)) - 1u);
                        tree.parent_row[j + 1] = j;
                    }
                }
                auto t_after_draft = std::chrono::steady_clock::now();
                int verify_T = tree.total_rows;
                for (int j = 0; j < verify_T; ++j) verify_in[j] = tree.tokens[j];
                int next_B = (!is_df2 && use_conf_c1 && (r->max_tokens - r->generated) > 1) ? conf_b : 0;
                bool chained = false;
                if (next_B > 0) {
                    if (use_tree_c1) {
                        chained = model_.forward_verify_tree_commit_draft(
                            tree, r->pos, next_B, verify_out,
                            c1_cached_drafts, c1_cached_probs,
                            c1_cached_sib_drafts, c1_cached_sib_probs, 0);
                    } else {
                        chained = model_.forward_verify_commit_draft(
                            verify_in, cur_k + 1, r->pos, next_B, verify_out,
                            c1_cached_drafts, c1_cached_probs, 0);
                    }
                }
                if (!chained) {
                    // Fallback linear verify if tree graph unavailable
                    verify_T = cur_k + 1;
                    model_.forward_verify_greedy(verify_in, verify_T, r->pos, verify_out);
                    tree.len_sib[0] = 0;
                    tree.len_sib[1] = 0;
                }
                auto t_after_verify = std::chrono::steady_clock::now();

                int acc = 0;
                int won_sib = -1;
                int32_t accepted_toks[8] = {};
                int32_t bonus_tok = verify_out[0];
                if (cur_k > 0 && verify_out[0] == drafts[0]) {
                    for (int j = 0; j < cur_k; ++j) {
                        if (verify_out[j] == drafts[j]) {
                            accepted_toks[acc++] = drafts[j];
                        } else {
                            break;
                        }
                    }
                    bonus_tok = verify_out[acc];
                    if (acc == 1) {
                        for (int s = 0; s < 2; ++s) {
                            if (tree.len_sib[s] > 0 && tree.sib_depth[s] == 1 && verify_out[1] == tree.tokens[tree.sib_off[s]]) {
                                won_sib = s;
                                int off = tree.sib_off[s];
                                accepted_toks[acc++] = tree.tokens[off];
                                for (int j = 1; j < tree.len_sib[s]; ++j) {
                                    if (verify_out[off + j - 1] == tree.tokens[off + j]) {
                                        accepted_toks[acc++] = tree.tokens[off + j];
                                    } else {
                                        break;
                                    }
                                }
                                bonus_tok = verify_out[off + acc - 2];
                                break;
                            }
                        }
                    }
                } else {
                    for (int s = 0; s < 2; ++s) {
                        if (tree.len_sib[s] > 0 && tree.sib_depth[s] == 0 && verify_out[0] == tree.tokens[tree.sib_off[s]]) {
                            won_sib = s;
                            int off = tree.sib_off[s];
                            accepted_toks[acc++] = tree.tokens[off];
                            for (int j = 1; j < tree.len_sib[s]; ++j) {
                                if (verify_out[off + j - 1] == tree.tokens[off + j]) {
                                    accepted_toks[acc++] = tree.tokens[off + j];
                                } else {
                                    break;
                                }
                            }
                            bonus_tok = verify_out[off + acc - 1];
                            break;
                        }
                    }
                }
                r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                r->spec_drafted.fetch_add(verify_T - 1, std::memory_order_relaxed);
                r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                int emitted = acc + 1;
                if (won_sib >= 0) {
                    model_.compact_tree_kv_and_commit_dspark(0, r->pos, tree.sib_off[won_sib], acc, tree.sib_depth[won_sib] + 1);
                    c1_timing.sib_wins += 1;
                    if (chained) {
                        c1_cached_req = r.get();
                        c1_cached_pos = r->pos + emitted;
                        c1_cached_B = next_B;
                    } else {
                        c1_cached_B = 0;
                        c1_cached_req = nullptr;
                        c1_cached_pos = -1;
                    }
                } else if (chained) {
                    c1_cached_req = r.get();
                    c1_cached_pos = r->pos + emitted;
                    c1_cached_B = next_B;
                } else {
                    if (emitted < verify_T) model_.rollback_conv_states(emitted);
                    model_.commit_dspark_context(emitted, r->pos);
                    c1_cached_B = 0;
                    c1_cached_req = nullptr;
                    c1_cached_pos = -1;
                }
                slot_dspark_written[r->slot_id] = r->pos + emitted;
                auto t_after_commit = std::chrono::steady_clock::now();
                double round_ms = std::chrono::duration<double, std::milli>(t_after_commit - t_round0).count();
                if (use_conf_c1) {
                    model_.record_dspark_feedback(nullptr, cur_k, (won_sib >= 0) ? tree.sib_depth[won_sib] : acc,
                                                  0, round_ms, 1, verify_T, r->pos, true);
                }
                if (log_spec_timing) {
                    double d_ms = std::chrono::duration<double, std::milli>(t_after_draft - t_round0).count();
                    double v_ms = std::chrono::duration<double, std::milli>(t_after_verify - t_after_draft).count();
                    double c_ms = std::chrono::duration<double, std::milli>(t_after_commit - t_after_verify).count();
                    c1_timing.draft_ms += d_ms;
                    c1_timing.verify_ms += v_ms;
                    c1_timing.commit_ms += c_ms;
                    int vt = std::min(verify_T, 8);
                    c1_timing.verify_ms_by_t[vt] += v_ms;
                    c1_timing.verify_cnt_by_t[vt] += 1;
                    c1_timing.steps += 1;
                    c1_timing.drafted += (verify_T - 1);
                    c1_timing.accepted += acc;
                }
                if (is_df2) r->used_dflash2.store(true, std::memory_order_relaxed);
                r->elastic_ctrl.observe_spec_round(1, std::max(1, verify_T - 1), acc, emitted, round_ms);
                r->dyn_k = r->elastic_ctrl.current_solo_k();
                r->spec_ema = (float)(r->elastic_ctrl.ema_accept_rate() * (double)std::max(1, verify_T - 1));

                bool done = false;
                for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                    r->think_tracker.on_token(accepted_toks[j]);
                    r->push_token(accepted_toks[j]);
                    r->generated++;
                    if (accepted_toks[j] == tok_.eos_id) done = true;
                }
                if (!done && r->generated < r->max_tokens) {
                    r->last_tok = bonus_tok;
                    r->think_tracker.on_token(r->last_tok);
                    r->push_token(r->last_tok);
                    r->generated++;
                    if (r->last_tok == tok_.eos_id) done = true;
                }
                if (hybrid_suffix_enabled) {
                    int32_t committed_toks[9];
                    committed_toks[0] = verify_in[0];
                    for (int j = 0; j < acc; ++j) committed_toks[j + 1] = accepted_toks[j];
                    ngram_drafters[0].observe(r->pos, committed_toks, emitted);
                    if (used_suffix_draft) {
                        ngram_drafters[0].on_commit(r->pos, emitted);
                    }
                }
                if (slot_pc_info.enabled && r->images.empty()) {
                    int32_t committed_toks[8];
                    committed_toks[0] = verify_in[0];
                    for (int j = 0; j < acc; ++j) committed_toks[j + 1] = accepted_toks[j];
                    slot_pc.record_tokens(r->slot_id, r->pos, committed_toks, emitted, r->pos + verify_T);
                }
                r->pos += emitted;
                publish_slot(r);
                if (done || r->generated >= r->max_tokens) {
                    if (c1_timing.sib_wins > 0) {
                        fprintf(stderr, "[warpgrid] tree_spec slot=%d steps=%llu sib_wins=%d mean_a=%.2f\n",
                                r->slot_id, (unsigned long long)r->spec_steps.load(), c1_timing.sib_wins,
                                r->spec_steps.load() > 0 ? (double)(r->spec_accepted.load() + r->spec_steps.load()) / (double)r->spec_steps.load() : 1.0);
                        c1_timing.sib_wins = 0;
                    }
                    if (log_spec_timing && c1_timing.steps > 0) {
                        double st = (double)c1_timing.steps;
                        fprintf(stderr,
                                "[spec_timing c=1] steps=%d mean_k=%.2f mean_a=%.2f draft=%.2fms verify=%.2fms commit=%.2fms tot=%.2fms | by_T:",
                                c1_timing.steps, (double)c1_timing.drafted / st, (double)c1_timing.accepted / st,
                                c1_timing.draft_ms / st, c1_timing.verify_ms / st, c1_timing.commit_ms / st,
                                (c1_timing.draft_ms + c1_timing.verify_ms + c1_timing.commit_ms) / st);
                        for (int vt = 1; vt <= 8; ++vt) {
                            if (c1_timing.verify_cnt_by_t[vt] > 0) {
                                fprintf(stderr, " T=%d:%.2fms(n=%d)", vt,
                                        c1_timing.verify_ms_by_t[vt] / (double)c1_timing.verify_cnt_by_t[vt],
                                        c1_timing.verify_cnt_by_t[vt]);
                            }
                        }
                        fprintf(stderr, "\n");
                        c1_timing.reset();
                    }
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                }
                continue;
                }
                }
            }

            if (!skip_ds_batched_spec && !any_prefilling && active.size() >= 1 && (int)active.size() <= kMaxBatchSlots &&
                (!has_pending || pool_blocked_admission || defer_prefill_for_decode || (int)active.size() >= max_slots) && model_.draft_k > 0) {
                int B = (int)active.size();
                bool all_ds = true;
                bool any_sampled = false;
                int min_rem = 1000000;
                for (int b = 0; b < B; ++b) {
                    auto& r = active[b];
                    if (r->cancelled || r->slot_id >= model_.max_dspark_slots() ||
                        r->grammar_active() ||
                        r->think_tracker.may_trigger_within(model_.draft_k + 1) ||
                        !r->dspark_ready || (r->temperature > 0.0f && !model_.supports_sampled_verify())) {
                        all_ds = false;
                        break;
                    }
                    if (r->temperature > 0.0f) any_sampled = true;
                    min_rem = std::min(min_rem, r->max_tokens - r->generated);
                }
                int conc_cap = elastic_batch_draft_k(
                    ElasticModelFamily::DeepSeekV41, !model_.dflash2_dir.empty(),
                    B, model_.draft_k, any_sampled, model_.max_batch_verify_tokens());
                int max_k_for_b = (B == 1) ? model_.draft_k : std::min(conc_cap, std::max(1, model_.max_batch_verify_tokens() / B - 1));
                int batch_k = std::min(kMaxDraftTokens, std::min(max_k_for_b, std::min(model_.draft_k, min_rem)));
                int slot_elastic_k[kMaxBatchSlots] = {};
                bool any_slot_elastic = false;
                if (all_ds && batch_k >= 1) {
                    int elastic_bk = batch_k;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[b];
                        ensure_elastic_ctrl(r);
                        int rem_b = std::max(1, r->max_tokens - r->generated);
                        int ctx_b = std::max(0, model_.max_seq_len - r->pos - 1);
                        auto ep = r->elastic_ctrl.plan_width(
                            B, model_.draft_k, rem_b, ctx_b, any_sampled, model_.max_batch_verify_tokens());
                        slot_elastic_k[b] = ep.width;
                        if (ep.width > 0) any_slot_elastic = true;
                        elastic_bk = std::min(elastic_bk, ep.width);
                    }
                    batch_k = elastic_bk;
                }
                bool use_conf_ragged = (!any_sampled && B >= 2 && model_.has_dspark_confidence() && min_rem >= 1 && any_slot_elastic);
                if (all_ds && (use_conf_ragged || (batch_k >= 1 && B * (batch_k + 1) <= kMaxBatchUniformVerifyTokens))) {
                    int32_t drafts[kMaxBatchSlots][kMaxDraftTokens];
                    float flat_probs[kMaxBatchVerifyTokens] = {};
                    int32_t verify_in[kMaxBatchVerifyTokens], verify_out[kMaxBatchVerifyTokens];
                    SpecVerifyResult sampled_res[kMaxBatchSlots] = {};
                    int32_t h_slots[kMaxBatchSlots], h_pos[kMaxBatchSlots], h_anchors[kMaxBatchSlots], h_lens[kMaxBatchSlots], h_offs[kMaxBatchSlots];
                    int max_bv = model_.max_batch_verify_tokens();
                    int draft_L = use_conf_ragged
                        ? std::min(model_.draft_k, (B == 2) ? 4 : ((B <= 4) ? 5 : 3))
                        : batch_k;
                    bool blocks_ok = (draft_L >= 1);
                    bool batch_preempted = false;
                    for (int b = 0; b < B && blocks_ok && !batch_preempted; ++b) {
                        if (!ensure_blocks(active[b]->slot_id, active[b]->pos + draft_L + 1, &batch_preempted)) blocks_ok = false;
                    }
                    if (batch_preempted) {
                        continue;
                    }
                    if (blocks_ok) {
                    int max_batch_pos = 0;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[b];
                        h_slots[b] = r->slot_id;
                        h_pos[b] = r->pos;
                        if (r->pos > max_batch_pos) max_batch_pos = r->pos;
                        h_anchors[b] = r->last_tok;
                    }
                    using BClk = std::chrono::steady_clock;
                    auto t_batch_round0 = BClk::now();
                    int total_v_used = 0;
                    bool batch_chained = false;
                    if (any_sampled) {
                        invalidate_batch_draft_cache();
                        int L = batch_k + 1;
                        total_v_used = B * L;
                        float temps[kMaxBatchSlots], top_ps[kMaxBatchSlots];
                        int top_ks[kMaxBatchSlots];
                        std::mt19937* rngs[kMaxBatchSlots];
                        for (int b = 0; b < B; ++b) {
                            temps[b] = active[b]->temperature;
                            top_ps[b] = active[b]->top_p;
                            top_ks[b] = active[b]->top_k;
                            rngs[b] = &active[b]->rng;
                        }
                        int32_t flat_drafts[kMaxBatchDraftTokens] = {};
                        DraftTokenDist flat_q[kMaxBatchDraftTokens] = {};
                        model_.draft_tokens_batch_sampled(
                            h_anchors, h_pos, h_slots, B, batch_k, temps, top_ps, rngs, flat_drafts, flat_q, nullptr, top_ks);
                        std::vector<std::vector<std::pair<double, int32_t>>> q_vecs[kMaxBatchSlots];
                        const std::vector<std::vector<std::pair<double, int32_t>>>* q_ptrs[kMaxBatchSlots];
                        for (int b = 0; b < B; ++b) {
                            h_offs[b] = b * L;
                            h_lens[b] = L;
                            verify_in[b * L + 0] = h_anchors[b];
                            for (int j = 0; j < batch_k; ++j) {
                                drafts[b][j] = flat_drafts[b * batch_k + j];
                                verify_in[b * L + j + 1] = drafts[b][j];
                            }
                            q_vecs[b] = draft_token_dists_to_vec(flat_q + b * batch_k, batch_k);
                            q_ptrs[b] = &q_vecs[b];
                        }
                        model_.forward_batch_verify_sampled(
                            verify_in, h_slots, h_pos, B, L, temps, top_ps, rngs, q_ptrs, sampled_res, top_ks);
                    } else if (use_conf_ragged) {
                        static const bool kBatchSpecTiming = []() {
                            const char* e = std::getenv("WARPGRID_SPEC_TIMING");
                            return e && e[0] == '1';
                        }();
                        auto bt0 = t_batch_round0;
                        int32_t flat_drafts[kMaxBatchVerifyTokens];
                        bool used_cached_batch_draft = (batch_cached_B == B && batch_cached_L == draft_L);
                        if (used_cached_batch_draft) {
                            for (int b = 0; b < B; ++b) {
                                if (batch_cached_reqs[b] != active[b].get() ||
                                    batch_cached_slots[b] != h_slots[b] ||
                                    batch_cached_pos[b] != h_pos[b] ||
                                    batch_cached_anchors[b] != h_anchors[b]) {
                                    used_cached_batch_draft = false;
                                    break;
                                }
                            }
                        }
                        if (used_cached_batch_draft) {
                            std::memcpy(flat_drafts, batch_cached_drafts, (size_t)(B * draft_L) * sizeof(int32_t));
                            std::memcpy(flat_probs, batch_cached_probs, (size_t)(B * draft_L) * sizeof(float));
                            invalidate_batch_draft_cache();
                        } else {
                            invalidate_batch_draft_cache();
                            model_.draft_tokens_batch_with_conf(h_anchors, h_pos, h_slots, B, draft_L, flat_drafts, flat_probs);
                        }
                        auto bt1 = kBatchSpecTiming ? BClk::now() : BClk::time_point{};
                        float surv[kMaxBatchSlots][kMaxDraftTokens];
                        int k_alloc[kMaxBatchSlots] = {};
                        int k_max[kMaxBatchSlots] = {};
                        for (int b = 0; b < B; ++b) {
                            int rem = active[b]->max_tokens - active[b]->generated;
                            k_max[b] = std::min({draft_L, slot_elastic_k[b], std::max(0, rem - 1)});
                            float prod = 1.0f;
                            for (int j = 0; j < draft_L; ++j) {
                                drafts[b][j] = flat_drafts[b * draft_L + j];
                                prod *= std::clamp(model_.calibrate_dspark_prob(j, flat_probs[b * draft_L + j]), 0.0f, 1.0f);
                                surv[b][j] = prod;
                            }
                        }
                        int T_max = (B == 2) ? 10 : ((B == 3) ? 12 : ((B == 4) ? 16 : std::min(kMaxChainedBatchVerifyTokens, std::min(max_bv, B * (draft_L + 1)))));
                        // Cost-derived greedy joint allocation with bucketed total_v (<=4 CUDA graphs per B).
                        const bool batch_pruned = model_.is_router_pruned();
                        auto est_batch_ms = [&](int tv) -> float {
                            double prior = dspark_batch_prior_round_ms(B, tv, batch_pruned);
                            return (float)model_.estimate_dspark_round_ms(B, tv, max_batch_pos, prior);
                        };
                        float total_E = (float)B;
                        int total_v = B;
                        int best_k_alloc[kMaxBatchSlots] = {};
                        float best_rate = total_E / est_batch_ms(total_v);
                        auto is_bucket = [&](int tv) -> bool {
                            if (tv == T_max || tv == B) return true;
                            if (B == 2) return (tv == 4 || tv == 6 || tv == 8);
                            if (B == 3) return (tv == 6 || tv == 9);
                            if (B == 4) return (tv == 8 || tv == 12);
                            return (tv == 12 || tv == 16 || tv == 20);
                        };
                        while (total_v < T_max) {
                            int best_b = -1;
                            float best_s = -1.0f;
                            for (int b = 0; b < B; ++b) {
                                if (k_alloc[b] < k_max[b] && surv[b][k_alloc[b]] > best_s) {
                                    best_s = surv[b][k_alloc[b]];
                                    best_b = b;
                                }
                            }
                            if (best_b < 0) break;
                            k_alloc[best_b]++;
                            total_E += best_s;
                            total_v++;
                            if (is_bucket(total_v)) {
                                float rate = total_E / est_batch_ms(total_v);
                                if (rate > best_rate + 1e-6f) {
                                    best_rate = rate;
                                    for (int b = 0; b < B; ++b) best_k_alloc[b] = k_alloc[b];
                                }
                            }
                        }
                        for (int b = 0; b < B; ++b) k_alloc[b] = best_k_alloc[b];
                        int off = 0;
                        for (int b = 0; b < B; ++b) {
                            h_offs[b] = off;
                            h_lens[b] = k_alloc[b] + 1;
                            verify_in[off++] = h_anchors[b];
                            for (int j = 0; j < k_alloc[b]; ++j) verify_in[off++] = drafts[b][j];
                        }
                        total_v_used = off;
                        auto bt2 = kBatchSpecTiming ? BClk::now() : BClk::time_point{};
                        if (B >= 2 && B <= kMaxBatchSlots && draft_L >= 1 && B * draft_L <= kMaxBatchUniformVerifyTokens && B * (draft_L + 1) <= kMaxBatchVerifyTokens &&
                            total_v_used <= kMaxChainedBatchVerifyTokens) {
                            batch_chained = model_.forward_batch_verify_ragged_commit_draft(
                                verify_in, h_slots, h_pos, h_lens, B, draft_L,
                                verify_out, batch_cached_drafts, batch_cached_probs);
                        }
                        if (!batch_chained) {
                            model_.forward_batch_verify_ragged_greedy(verify_in, h_slots, h_pos, h_lens, B, verify_out);
                        }
                        if (kBatchSpecTiming) {
                            auto bt3 = BClk::now();
                            double d_ms = std::chrono::duration<double, std::milli>(bt1 - bt0).count();
                            double v_ms = std::chrono::duration<double, std::milli>(bt3 - bt2).count();
                            fprintf(stderr, "[spec-batch] B=%d draft_L=%d total_v=%d chained=%d cached=%d draft=%.2fms verify=%.2fms\n",
                                    B, draft_L, off, batch_chained ? 1 : 0, used_cached_batch_draft ? 1 : 0, d_ms, v_ms);
                        }
                    } else {
                        invalidate_batch_draft_cache();
                        int L = batch_k + 1;
                        total_v_used = B * L;
                        if (B >= 2) {
                            int32_t flat_drafts[kMaxBatchUniformVerifyTokens];
                            model_.draft_tokens_batch(h_anchors, h_pos, h_slots, B, batch_k, flat_drafts);
                            for (int b = 0; b < B; ++b) {
                                h_offs[b] = b * L;
                                h_lens[b] = L;
                                verify_in[b * L + 0] = h_anchors[b];
                                for (int j = 0; j < batch_k; ++j) {
                                    drafts[b][j] = flat_drafts[b * batch_k + j];
                                    verify_in[b * L + j + 1] = drafts[b][j];
                                }
                            }
                        } else {
                            for (int b = 0; b < B; ++b) {
                                model_.draft_tokens(h_anchors[b], h_pos[b], batch_k, drafts[b], h_slots[b]);
                                h_offs[b] = b * L;
                                h_lens[b] = L;
                                verify_in[b * L + 0] = h_anchors[b];
                                for (int j = 0; j < batch_k; ++j) verify_in[b * L + j + 1] = drafts[b][j];
                            }
                        }
                        model_.forward_batch_verify_greedy(verify_in, h_slots, h_pos, B, L, verify_out);
                    }

                    int32_t commit_counts[kMaxBatchSlots] = {}, commit_pos[kMaxBatchSlots] = {}, commit_slots[kMaxBatchSlots] = {}, commit_offs[kMaxBatchSlots] = {};
                    int n_commit = 0;
                    int fb_prob_offs[kMaxBatchSlots] = {}, fb_k[kMaxBatchSlots] = {}, fb_acc[kMaxBatchSlots] = {}, fb_slots[kMaxBatchSlots] = {};
                    int n_fb = 0;
                    bool any_finished = false;
                    for (int b = B - 1; b >= 0; --b) {
                        auto& r = active[b];
                        int off_b = h_offs[b];
                        int L_b = h_lens[b];
                        int k_b = L_b - 1;
                        int acc = 0;
                        int32_t bonus_tok = 0;
                        if (any_sampled) {
                            acc = std::clamp(sampled_res[b].accepted, 0, k_b);
                            bonus_tok = sampled_res[b].next_token;
                        } else {
                            for (int j = 0; j < k_b; ++j) {
                                if (verify_out[off_b + j] == drafts[b][j]) ++acc;
                                else break;
                            }
                            bonus_tok = verify_out[off_b + acc];
                        }
                        int emitted = acc + 1;
                        r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                        r->spec_drafted.fetch_add(k_b, std::memory_order_relaxed);
                        r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                        if (use_conf_ragged) {
                            fb_prob_offs[n_fb] = b * draft_L;
                            fb_k[n_fb] = k_b;
                            fb_acc[n_fb] = acc;
                            fb_slots[n_fb] = r->slot_id;
                            ++n_fb;
                        }
                        double ds_batch_ms = std::chrono::duration<double, std::milli>(
                            BClk::now() - t_batch_round0).count();
                        if (k_b > 0) {
                            r->elastic_ctrl.observe_spec_round(B, k_b, acc, emitted, ds_batch_ms);
                        } else {
                            r->elastic_ctrl.observe_plain_step(B, ds_batch_ms);
                        }
                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                        r->spec_ema = (float)(r->elastic_ctrl.ema_accept_rate() * (double)std::max(1, k_b));
                        if (!model_.dflash2_dir.empty()) r->used_dflash2.store(true, std::memory_order_relaxed);
                        if (emitted < L_b) model_.rollback_conv_states(emitted, r->slot_id);
                        commit_counts[n_commit] = emitted;
                        commit_pos[n_commit] = r->pos;
                        commit_slots[n_commit] = r->slot_id;
                        commit_offs[n_commit] = off_b;
                        ++n_commit;
                        slot_dspark_written[r->slot_id] = r->pos + emitted;
                        bool done = false;
                        for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                            r->think_tracker.on_token(drafts[b][j]);
                            r->push_token(drafts[b][j]);
                            r->generated++;
                            if (drafts[b][j] == tok_.eos_id) done = true;
                        }
                        if (!done && r->generated < r->max_tokens) {
                            r->last_tok = bonus_tok;
                            r->think_tracker.on_token(r->last_tok);
                            r->push_token(r->last_tok);
                            r->generated++;
                            if (r->last_tok == tok_.eos_id) done = true;
                        }
                        int32_t committed_toks[kMaxVerifyTokensPerSlot];
                        committed_toks[0] = h_anchors[b];
                        for (int j = 0; j < acc; ++j) committed_toks[j + 1] = drafts[b][j];
                        if (slot_pc_info.enabled && r->images.empty()) {
                            slot_pc.record_tokens(r->slot_id, r->pos, committed_toks, emitted, r->pos + L_b);
                        }
                        if (r->slot_id >= 0 && r->slot_id < (int)ngram_drafters.size()) {
                            ngram_drafters[(size_t)r->slot_id].observe(r->pos, committed_toks, emitted);
                        }
                        r->pos += emitted;
                        publish_slot(r);
                        if (done || r->generated >= r->max_tokens) {
                            any_finished = true;
                            r->mark_done();
                            release_slot(r->slot_id);
                            active.erase(active.begin() + b);
                        }
                    }
                    if (!batch_chained && n_commit > 0) {
                        model_.commit_dspark_context_batch(commit_counts, commit_pos, commit_slots, commit_offs, n_commit);
                    }
                    if (batch_chained && !any_finished && (int)active.size() == B) {
                        bool cache_ok = true;
                        for (int b = 0; b < B; ++b) {
                            if (active[b]->cancelled || active[b]->pos + draft_L >= model_.max_seq_len ||
                                active[b]->think_tracker.may_trigger_within(draft_L + 1)) {
                                cache_ok = false;
                                break;
                            }
                        }
                        if (cache_ok) {
                            batch_cached_B = B;
                            batch_cached_L = draft_L;
                            for (int b = 0; b < B; ++b) {
                                batch_cached_reqs[b] = active[b].get();
                                batch_cached_slots[b] = active[b]->slot_id;
                                batch_cached_pos[b] = active[b]->pos;
                                batch_cached_anchors[b] = active[b]->last_tok;
                            }
                        } else {
                            invalidate_batch_draft_cache();
                        }
                    } else {
                        invalidate_batch_draft_cache();
                    }
                    if (use_conf_ragged && n_fb > 0) {
                        double batch_round_ms = std::chrono::duration<double, std::milli>(
                            BClk::now() - t_batch_round0).count();
                        for (int i = 0; i < n_fb; ++i) {
                            model_.record_dspark_feedback(flat_probs + fb_prob_offs[i], fb_k[i], fb_acc[i],
                                                          fb_slots[i], batch_round_ms, B, total_v_used,
                                                          max_batch_pos, i == 0);
                        }
                    }
                    continue;
                    }
                }
            }

            // 4. Parallel continuous-batching decode step across ALL ready-to-decode sequences!
            // When prefilling slots are interleaved, run up to 4 decode steps per chunk so newly
            // finished cache-hit requests emit their first visible token immediately and stream smoothly.
            invalidate_batch_draft_cache();
            int decode_burst = any_prefilling ? 4 : 1;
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
                    bool dec_preempted = false;
                    if (!ensure_blocks(r->slot_id, r->pos + 1, &dec_preempted)) {
                        size_t cur_i = batch_idx[k];
                        if (dec_preempted) {
                            for (size_t j = 0; j < active.size(); ++j) {
                                if (active[j] == r) { cur_i = j; break; }
                            }
                        }
                        finish_active_at(cur_i, "KV cache block pool exhausted",
                                         503, "server_error", "kv_cache_exhausted");
                        if (dec_preempted) { batch_idx.clear(); break; }
                        batch_idx.erase(batch_idx.begin() + k);
                        for (size_t m = (size_t)k; m < batch_idx.size(); ++m) batch_idx[m]--;
                    } else if (dec_preempted) {
                        batch_idx.clear();
                        break;
                    }
                }
                if (batch_idx.empty()) break;
                const int total_B = (int)batch_idx.size();
                auto t_ds_plain0 = std::chrono::steady_clock::now();
                std::vector<int32_t> all_toks(total_B), all_pos(total_B), all_out(total_B);
                std::vector<int> batched_pos_in_batch;
                batched_pos_in_batch.reserve(total_B);
                bool can_batch_sampled = model_.supports_sampled_verify();
                for (int b = 0; b < total_B; ++b) {
                    auto& r = active[batch_idx[b]];
                    all_toks[b] = r->last_tok;
                    all_pos[b] = r->pos;
                    const float tb = r->think_tracker.end_message_bias();
                    if ((r->temperature > 0.0f && !can_batch_sampled) || r->grammar_constraining() || tb > 0.0f) {
                        const bool keep_ds_logit = (tb > 0.0f && !r->grammar_constraining() &&
                                                    (r->temperature <= 0.0f || can_batch_sampled) &&
                                                    r->dspark_ready && model_.draft_k > 0 &&
                                                    r->slot_id >= 0 && r->slot_id < model_.max_dspark_slots());
                        if (!keep_ds_logit) {
                            r->dspark_ready = false;
                            slot_dspark_valid[r->slot_id] = false;
                            slot_dspark_start[r->slot_id] = -1;
                        }
                        model_.forward_logits(&all_toks[b], 1, r->pos, logits, r->slot_id);
                        if (keep_ds_logit) {
                            model_.commit_dspark_context(1, r->pos, r->slot_id, 0);
                            slot_dspark_written[r->slot_id] = r->pos + 1;
                        }
                        if (r->grammar_constraining()) {
                            r->grammar->apply_mask(logits.data(), (int)logits.size());
                        }
                        const int32_t btok = (tb > 0.0f) ? r->think_tracker.end_message_id : -1;
                        all_out[b] = sample_token(logits, r->temperature, r->top_p, r->rng, r->top_k, btok, tb);
                    } else {
                        batched_pos_in_batch.push_back(b);
                    }
                }
                const int batched_B = (int)batched_pos_in_batch.size();
                for (int off = 0; off < batched_B; off += kMaxBatchSlots) {
                    int B = std::min(kMaxBatchSlots, batched_B - off);
                    int32_t h_toks[kMaxBatchSlots], h_slots[kMaxBatchSlots], h_pos[kMaxBatchSlots], h_out[kMaxBatchSlots];
                    float h_temps[kMaxBatchSlots], h_top_ps[kMaxBatchSlots];
                    int h_top_ks[kMaxBatchSlots];
                    std::mt19937* h_rngs[kMaxBatchSlots];
                    bool any_chunk_sampled = false;
                    bool keep_ds_all = (batched_B <= kMaxBatchSlots && B >= 1 && model_.draft_k > 0);
                    for (int i = 0; i < B; ++i) {
                        auto& r = active[batch_idx[batched_pos_in_batch[off + i]]];
                        if (r->temperature > 0.0f) any_chunk_sampled = true;
                        if (keep_ds_all && (!r->dspark_ready || r->slot_id >= model_.max_dspark_slots())) {
                            keep_ds_all = false;
                        }
                    }
                    for (int i = 0; i < B; ++i) {
                        int b = batched_pos_in_batch[off + i];
                        auto& r = active[batch_idx[b]];
                        if (!keep_ds_all) {
                            r->dspark_ready = false;
                            slot_dspark_valid[r->slot_id] = false;
                            slot_dspark_start[r->slot_id] = -1;
                        }
                        h_toks[i] = all_toks[b];
                        h_slots[i] = r->slot_id;
                        h_pos[i] = all_pos[b];
                        h_temps[i] = r->temperature;
                        h_top_ps[i] = r->top_p;
                        h_top_ks[i] = r->top_k;
                        h_rngs[i] = &r->rng;
                    }
                    if (any_chunk_sampled) {
                        model_.forward_batch_decode_sampled(h_toks, h_slots, h_pos, B, h_temps, h_top_ps, h_rngs, h_out, h_top_ks);
                        if (keep_ds_all) {
                            for (int i = 0; i < B; ++i) {
                                model_.commit_dspark_context(1, h_pos[i], h_slots[i], i);
                                slot_dspark_written[h_slots[i]] = h_pos[i] + 1;
                            }
                        }
                    } else if (keep_ds_all) {
                        if (B == 1) {
                            h_out[0] = model_.forward_and_greedy(&h_toks[0], 1, h_pos[0], h_slots[0]);
                        } else {
                            model_.forward_batch_verify_greedy(h_toks, h_slots, h_pos, B, 1, h_out);
                        }
                        for (int i = 0; i < B; ++i) {
                            model_.commit_dspark_context(1, h_pos[i], h_slots[i], i);
                            slot_dspark_written[h_slots[i]] = h_pos[i] + 1;
                        }
                    } else {
                        model_.forward_batch_decode_greedy(h_toks, h_slots, h_pos, B, h_out);
                    }
                    for (int i = 0; i < B; ++i) {
                        all_out[batched_pos_in_batch[off + i]] = h_out[i];
                    }
                }

                double ds_plain_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_ds_plain0).count();
                if (model_.draft_k > 0) {
                    for (int b = 0; b < total_B; ++b) {
                        auto& r = active[batch_idx[b]];
                        ensure_elastic_ctrl(r);
                        r->elastic_ctrl.observe_plain_step(total_B, ds_plain_ms);
                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                    }
                }
                for (int b = total_B - 1; b >= 0; --b) {
                    size_t ai = batch_idx[b];
                    auto& r = active[ai];
                    if (slot_pc_info.enabled && r->images.empty()) {
                        slot_pc.record_tokens(r->slot_id, all_pos[b], &all_toks[b], 1, all_pos[b] + 1);
                    }
                    if (r->slot_id >= 0 && r->slot_id < (int)ngram_drafters.size()) {
                        ngram_drafters[(size_t)r->slot_id].observe(all_pos[b], &all_toks[b], 1);
                    }
                    if (r->cancelled) {
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)ai);
                        continue;
                    }
                    r->last_tok = all_out[b];
                    r->think_tracker.on_token(r->last_tok);
                    if (r->grammar) r->grammar->on_token(r->last_tok);
                    r->pos += 1;
                    r->generated += 1;
                    r->push_token(r->last_tok);
                    publish_slot(r);
                    if (r->last_tok == tok_.eos_id || r->generated >= r->max_tokens) {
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
        if (ssd_spill_enabled) {
            for (int s = 0; s < max_slots; ++s) {
                if (!slot_used[s]) try_spill_slot(s, /*sync=*/true);
            }
            ssd_cache_->flush();
            maybe_refresh_ssd_profile();
        }
        }, [&](const std::string& reason) {
            if (ssd_cache_ != nullptr) ssd_cache_->flush();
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
        });
    }

    enum class ParseMode { None, Header, Thinking, Content, ToolJson, DsmlTool };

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
        auto sp = parse_sampling_params(req, default_temp_, 1.0f, default_thinking_budget_, default_top_k_);
        st->temperature = sp.temperature;
        st->top_p = sp.top_p;
        st->top_k = sp.top_k;
        st->seed = sp.seed;
        st->rng.seed(st->seed);
        st->t_start = std::chrono::steady_clock::now();
        st->start_unix_ns = now_unix_ns();

        if (!extract_and_preprocess_deepseek_images(req, st->images, model_.vision_preprocess_spec())) {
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
        std::string prompt = tok_.render_chat_for_format(req, img_counts.empty() ? nullptr : &img_counts);
        st->prompt_ids = tok_.encode(prompt);
        const int32_t think_start = (tok_.think_start_id >= 0) ? tok_.think_start_id : tok_.thinking_id;
        const int32_t think_end = (tok_.think_end_id >= 0) ? tok_.think_end_id : tok_.thinking_end_id;
        const bool starts_in_thinking =
            (tok_.chat_format == ChatFormat::DeepSeek &&
             ((prompt.size() >= 7 && prompt.rfind("<think>") == prompt.size() - 7) ||
              (prompt.size() >= 8 && prompt.rfind("<think>\n") == prompt.size() - 8))) ||
            (think_start >= 0 && !st->prompt_ids.empty() && st->prompt_ids.back() == think_start);
        st->think_tracker.configure(think_start, think_end, tok_.end_message_id, starts_in_thinking);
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
        if (!st->images.empty()) {
            int expected_img_toks = 0;
            for (int c : img_counts) expected_img_toks += c;
            int actual_img_toks = 0;
            for (int32_t id : st->prompt_ids) {
                if (id == tok_.image_token_id) ++actual_img_toks;
            }
            if (actual_img_toks != expected_img_toks) {
                metrics_.on_request_error();
                send_json(fd, 400, "{\"error\":\"image placeholder token count mismatch\"}");
                return;
            }
        }
        int prompt_len = (int)st->prompt_ids.size();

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

        if (stream) {
            if (!send_sse_headers(fd)) return;
        }

        if (!enqueue_request_or_reject(sched_mu_, sched_cv_, pending_, stop_worker_, fd, stream, st)) {
            return;
        }

        ParseMode mode = (tok_.chat_format == ChatFormat::DeepSeek &&
                          prompt.size() >= 7 &&
                          prompt.rfind("<think>") == prompt.size() - 7)
            ? ParseMode::Thinking
            : ParseMode::None;
        std::string full_reasoning, full_content, tool_buf, dsml_pending;
        std::vector<json::Value> tool_calls;
        int completion_tokens = 0;
        std::string finish_reason = "length";
        bool client_ok = true;

        std::string utf8_reasoning_pending;
        std::string utf8_content_pending;
        SseDeltaEmitter sse{fd, served_name_, stream};
        StopSequenceMatcher stop_matcher(std::move(stop_seqs));
        bool stop_triggered = false;

        auto emit_utf8_delta = [&](const std::string& field, std::string& pending,
                                   const std::string& text, std::string& full_buf) -> bool {
            return sse.push_utf8(field, pending, text, full_buf);
        };

        auto flush_utf8_buf = [&](const std::string& field, std::string& pending, std::string& full_buf) {
            if (pending.empty()) return;
            if (client_ok) {
                client_ok = sse.flush_utf8(field, pending, full_buf);
            } else {
                full_buf += pending;
                pending.clear();
            }
        };

        auto emit_content_with_stop = [&](const std::string& text) -> bool {
            auto sr = stop_matcher.push(text);
            bool ok = true;
            if (!sr.emit.empty()) {
                ok = emit_utf8_delta("content", utf8_content_pending, sr.emit, full_content);
            }
            if (sr.matched) {
                stop_triggered = true;
                if (ok && !utf8_content_pending.empty()) {
                    ok = sse.flush_utf8("content", utf8_content_pending, full_content);
                }
                finish_reason = "stop";
            }
            return ok;
        };

        auto flush_stop_pending = [&]() {
            if (!stop_triggered && stop_matcher.active()) {
                std::string tail = stop_matcher.flush();
                if (!tail.empty()) {
                    if (client_ok) {
                        client_ok = emit_utf8_delta("content", utf8_content_pending, tail, full_content);
                    } else {
                        full_content += tail;
                    }
                }
            }
        };

        auto emit_tool_call = [&](const std::string& fname, const std::string& fargs) {
            json::Value tc;
            tc["id"] = json::Value{json::Value::String, false, 0, "call_" + std::to_string(tool_calls.size())};
            tc["type"] = json::Value{json::Value::String, false, 0, "function"};
            tc["function"]["name"] = json::Value{json::Value::String, false, 0, fname};
            tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, fargs};
            sse.send_tool_call(tc, tool_calls.size());
            tool_calls.push_back(std::move(tc));
        };

        std::unordered_set<std::string> offered_tools;
        if (req.contains("tools") && req["tools"].is_array()) {
            for (const auto& t : req["tools"].arr) {
                if (!t.is_object()) continue;
                const auto& fn = (t.contains("function") && t["function"].is_object()) ? t["function"] : t;
                if (fn.contains("name") && fn["name"].is_string()) {
                    const std::string tname = fn["name"].as_str();
                    if (!tname.empty()) offered_tools.insert(tname);
                }
            }
        }
        bool tool_choice_none = req.contains("tool_choice") && req["tool_choice"].is_string() &&
                                req["tool_choice"].as_str() == "none";
        const bool allow_dsml_tools = !offered_tools.empty() && !tool_choice_none;

        DsmlStreamParser dsml_parser(
            [&](const std::string& tname) {
                return allow_dsml_tools && offered_tools.count(tname) > 0;
            },
            [&](size_t cidx, const std::string& fname) {
                if (client_ok) {
                    client_ok = sse.send_tool_call_delta(cidx, "call_" + std::to_string(cidx), fname, "");
                }
            },
            [&](size_t cidx, const std::string& frag) {
                if (client_ok) {
                    client_ok = sse.send_tool_call_delta(cidx, "", "", frag);
                }
            },
            [&](const std::string& fname, const std::string& fargs) {
                json::Value tc;
                tc["id"] = json::Value{json::Value::String, false, 0, "call_" + std::to_string(tool_calls.size())};
                tc["type"] = json::Value{json::Value::String, false, 0, "function"};
                tc["function"]["name"] = json::Value{json::Value::String, false, 0, fname};
                tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, fargs};
                tool_calls.push_back(std::move(tc));
            });

        auto finish_dsml_buf = [&]() {
            if (!tool_buf.empty()) {
                dsml_parser.feed(tool_buf);
                tool_buf.clear();
            }
            dsml_parser.finish();
        };

        auto flush_dsml_pending = [&]() {
            if (!dsml_pending.empty()) {
                if (!stop_triggered) {
                    client_ok = emit_content_with_stop(dsml_pending);
                }
                dsml_pending.clear();
            }
            flush_stop_pending();
            flush_utf8_buf("reasoning", utf8_reasoning_pending, full_reasoning);
            flush_utf8_buf("content", utf8_content_pending, full_content);
        };

        auto finish_tool_buf = [&]() {
            if (mode == ParseMode::DsmlTool) {
                finish_dsml_buf();
                return;
            }
            if (tool_buf.empty()) return;
            try {
                auto obj = json::parse(tool_buf);
                std::string fname = obj["name"].as_str();
                std::string fargs = json::dump(obj["args"]);
                emit_tool_call(fname, fargs);
            } catch (...) {}
            tool_buf.clear();
        };

        const int ka_ms = keepalive_interval_ms_.load(std::memory_order_relaxed);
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
                if (stream) {
                    // Write-side keepalive detects closed sockets without rejecting shutdown(SHUT_WR) half-closes.
                    client_ok = send_all(fd, kSseKeepaliveFrame);
                } else if (is_socket_write_broken(fd)) {
                    client_ok = false;
                }
                continue;
            }
            if (!got_first) {
                got_first = true;
                ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st->t_start).count();
            }
            ++completion_tokens;
            if (tid == tok_.eos_id) {
                flush_dsml_pending();
                finish_tool_buf();
                finish_reason = tool_calls.empty() ? "stop" : "tool_calls";
                break;
            }
            if (tok_.chat_format == ChatFormat::DeepSeek) {
                if (tok_.think_start_id >= 0 && tid == tok_.think_start_id) {
                    mode = ParseMode::Thinking;
                } else if (tok_.think_end_id >= 0 && tid == tok_.think_end_id) {
                    flush_utf8_buf("reasoning", utf8_reasoning_pending, full_reasoning);
                    mode = ParseMode::Content;
                } else {
                    std::string piece = tok_.decode_token(tid, true);
                    if (mode == ParseMode::Thinking) {
                        client_ok = emit_utf8_delta("reasoning", utf8_reasoning_pending, piece, full_reasoning);
                    } else if (mode == ParseMode::DsmlTool) {
                        tool_buf += piece;
                        static const char* kCloseTags[] = {
                            "</｜DSML｜ calls>", "</｜DSML｜calls>",
                            "</｜DSML｜ function_calls>", "</｜DSML｜function_calls>"
                        };
                        bool closed_dsml = false;
                        for (const char* ct : kCloseTags) {
                            size_t cp = tool_buf.find(ct);
                            if (cp != std::string::npos) {
                                std::string after = tool_buf.substr(cp + std::strlen(ct));
                                tool_buf.resize(cp);
                                finish_dsml_buf();
                                mode = ParseMode::Content;
                                if (!after.empty()) dsml_pending += after;
                                closed_dsml = true;
                                break;
                            }
                        }
                        if (!closed_dsml && !tool_buf.empty()) {
                            size_t hold = 0;
                            size_t lt = tool_buf.rfind('<');
                            if (lt != std::string::npos) {
                                std::string tail = tool_buf.substr(lt);
                                for (const char* ct : kCloseTags) {
                                    size_t ct_len = std::strlen(ct);
                                    if (tail.size() < ct_len && std::memcmp(ct, tail.data(), tail.size()) == 0) {
                                        hold = std::max(hold, tail.size());
                                    }
                                }
                            }
                            size_t feed_len = tool_buf.size() - hold;
                            if (feed_len > 0) {
                                std::string seg = tool_buf.substr(0, feed_len);
                                tool_buf.erase(0, feed_len);
                                dsml_parser.feed(seg);
                            }
                        }
                    } else if (!allow_dsml_tools) {
                        if (!stop_triggered) {
                            client_ok = emit_content_with_stop(piece);
                        }
                    } else {
                        dsml_pending += piece;
                        static const char* kOpenTags[] = {
                            "<｜DSML｜ calls>", "<｜DSML｜calls>",
                            "<｜DSML｜ function_calls>", "<｜DSML｜function_calls>"
                        };
                        bool opened = false;
                        for (const char* ot : kOpenTags) {
                            size_t op = dsml_pending.find(ot);
                            if (op != std::string::npos) {
                                if (op > 0) {
                                    std::string pre = dsml_pending.substr(0, op);
                                    client_ok = emit_content_with_stop(pre);
                                    if (stop_triggered) {
                                        dsml_pending.clear();
                                        opened = true;
                                        break;
                                    }
                                }
                                flush_stop_pending();
                                flush_utf8_buf("content", utf8_content_pending, full_content);
                                tool_buf = dsml_pending.substr(op + std::strlen(ot));
                                dsml_pending.clear();
                                dsml_parser.reset(tool_calls.size());
                                mode = ParseMode::DsmlTool;
                                opened = true;
                                break;
                            }
                        }
                        if (!opened) {
                            // Hold back only a trailing prefix that could still match an open DSML tag.
                            size_t hold = 0;
                            size_t lt = dsml_pending.rfind('<');
                            if (lt != std::string::npos) {
                                std::string tail = dsml_pending.substr(lt);
                                for (const char* ot : kOpenTags) {
                                    size_t ot_len = std::strlen(ot);
                                    if (tail.size() < ot_len && std::memcmp(ot, tail.data(), tail.size()) == 0) {
                                        hold = tail.size();
                                        break;
                                    }
                                }
                            }
                            size_t emit_len = dsml_pending.size() - hold;
                            if (emit_len > 0) {
                                std::string chunk = dsml_pending.substr(0, emit_len);
                                dsml_pending.erase(0, emit_len);
                                client_ok = emit_content_with_stop(chunk);
                            }
                        }
                    }
                }
            } else if (tid == tok_.message_model_id) {
                flush_stop_pending();
                flush_utf8_buf("content", utf8_content_pending, full_content);
                finish_tool_buf();
                mode = ParseMode::Header;
            } else if (tid == tok_.thinking_id) {
                flush_stop_pending();
                flush_utf8_buf("content", utf8_content_pending, full_content);
                mode = ParseMode::Thinking;
            } else if (tid == tok_.content_text_id) {
                mode = ParseMode::Content;
            } else if (tid == tok_.invoke_tool_id) {
                flush_stop_pending();
                flush_utf8_buf("content", utf8_content_pending, full_content);
                mode = ParseMode::ToolJson;
                tool_buf.clear();
            } else if (tid == tok_.end_message_id) {
                flush_stop_pending();
                flush_utf8_buf("content", utf8_content_pending, full_content);
                if (mode == ParseMode::ToolJson) finish_tool_buf();
                mode = ParseMode::None;
            } else {
                std::string piece = tok_.decode_token(tid, true);
                if (mode == ParseMode::Thinking) {
                    client_ok = emit_utf8_delta("reasoning", utf8_reasoning_pending, piece, full_reasoning);
                } else if (mode == ParseMode::Content || mode == ParseMode::None) {
                    client_ok = emit_content_with_stop(piece);
                } else if (mode == ParseMode::ToolJson) {
                    tool_buf += piece;
                }
            }
            if (stop_triggered) break;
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
        if (stop_triggered) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            st->wait_until_finished(stop_worker_);
            finish_reason = "stop";
        } else {
            flush_dsml_pending();
            finish_tool_buf();
        }
        record_telemetry(false, finish_reason);

        if (stream) {
            send_sse_done(fd, served_name_, finish_reason, prompt_len, completion_tokens, st->cached_tokens);
        } else {
            json::Value resp = build_chat_completion_response(
                served_name_, full_content, full_reasoning, std::move(tool_calls),
                finish_reason, prompt_len, completion_tokens, st->cached_tokens);
            send_json(fd, 200, json::dump(resp));
        }
    }

    void on_before_start() override {
        metrics_.set_vision_enabled(model_.has_vision());
        worker_ = std::thread(&DeepSeekOpenAIServer::worker_loop, this);
    }

    void on_request_stop() override {
        stop_worker_.store(true, std::memory_order_release);
        sched_cv_.notify_all();
    }

    void log_listening() const override {
        fprintf(stderr, "[warpgrid] Listening on %s:%d (version: %s, model: %s, max_slots=%d, continuous batching ON, auth=%s, dashboard=%s, default_temp=%.2f, default_top_k=%d, thinking_budget=%d, reserve_answer=%d)\n",
                bind_host_.c_str(), port_, warpgrid_version(), served_name_.c_str(), model_.max_slots, api_key_.empty() ? "OFF" : "ON",
                dashboard_enabled_ ? "ON (/dashboard)" : "OFF", default_temp_, default_top_k_,
                default_thinking_budget_, default_reserve_answer_tokens_);
    }

public:
    DeepSeekOpenAIServer(ModelBackend& m, Tokenizer& t, std::string name, int port,
                 std::string otlp_endpoint = "", std::string api_key = "",
                 bool dashboard_enabled = false, std::string dashboard_cors_origin = "",
                 DeepSeekSsdSlotCache* ssd_cache = nullptr,
                 float default_temp = 1.0f,
                 int default_top_k = kDefaultTopK,
                 int default_thinking_budget = 0,
                 int default_reserve_answer_tokens = 0)
        : HttpServerBase(
              std::move(name), port, std::move(otlp_endpoint), std::move(api_key),
              dashboard_enabled, std::move(dashboard_cors_origin),
#ifdef WARPGRID_METAL
              "metal",
#elif defined(WARPGRID_ROCM)
              "rocm",
#else
              "cuda",
#endif
              m.max_slots, m.max_seq_len, !m.dflash2_dir.empty()),
          model_(m),
          tok_(t),
          ssd_cache_(ssd_cache),
          default_temp_(clamp_finite_float(default_temp, 0.0f, 100.0f, 1.0f)),
          default_top_k_(std::max(0, default_top_k)),
          default_thinking_budget_(std::max(0, default_thinking_budget)),
          default_reserve_answer_tokens_(std::max(0, default_reserve_answer_tokens)) {
        set_keepalive_interval_ms(kDefaultDeepSeekKeepaliveMs);
    }

    size_t pending_count() {
        std::lock_guard<std::mutex> lk(sched_mu_);
        return pending_.size();
    }

    ~DeepSeekOpenAIServer() override {
        shutdown_worker_and_clients(stop_worker_, sched_cv_, worker_);
    }
};

} // namespace ink
