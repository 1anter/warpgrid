#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "expert_offload.hpp"

namespace ink {
namespace tier {

// 1. ResidualRouterLookahead (DALI-style):
// Evaluates router gate weights for future layer L+1 using layer L residual/activation h_l.
// Produces deterministic Top-k expert selection with tie-break by smaller expert ID.
struct ResidualRouterLookahead {
    static void predict_topk(const float* h_l, const float* w_gate_next, int E, int D, int k,
                             int32_t* out_ids, float* out_scores = nullptr) {
        if (!h_l || !w_gate_next || E <= 0 || D <= 0 || k <= 0 || !out_ids) return;
        int top_k = std::min(k, E);

        struct Cand {
            double score;
            int32_t id;
        };

        std::vector<Cand> cands(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
            const float* w = w_gate_next + static_cast<size_t>(e) * static_cast<size_t>(D);
            double sum = 0.0;
            for (int d = 0; d < D; ++d) {
                sum += static_cast<double>(h_l[d]) * static_cast<double>(w[d]);
            }
            cands[static_cast<size_t>(e)] = {sum, static_cast<int32_t>(e)};
        }

        auto comp = [](const Cand& a, const Cand& b) noexcept {
            if (a.score != b.score) return a.score > b.score; // Descending score
            return a.id < b.id; // Deterministic tie-break: smaller expert ID first
        };

        if (top_k < E) {
            std::partial_sort(cands.begin(), cands.begin() + top_k, cands.end(), comp);
        } else {
            std::sort(cands.begin(), cands.end(), comp);
        }

        for (int i = 0; i < top_k; ++i) {
            out_ids[i] = cands[static_cast<size_t>(i)].id;
            if (out_scores) {
                out_scores[i] = static_cast<float>(cands[static_cast<size_t>(i)].score);
            }
        }
    }
};

// 2. BeladyPinPolicy (SeqMoE-style) with Pin Starvation Protection:
// Tracks predicted_use_step, expiry_step, and pin_generation for (layer, expert) keys.
// Strictly caps pinned slots (<= max_pinned_fraction, always leaving >= 1 unpinned slot if num_slots >= 2).
class BeladyPinPolicy {
public:
    struct PinEntry {
        uint64_t predicted_step = 0;
        uint64_t expiry_step = 0;
        uint64_t pin_generation = 0;
    };

private:
    double max_pinned_fraction_ = 0.50;
    uint64_t generation_counter_ = 0;
    std::unordered_map<uint64_t, PinEntry> pins_;
    std::unordered_set<uint64_t> demoted_;

    static uint64_t make_key(int layer, int expert) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert));
    }

public:
    explicit BeladyPinPolicy(double max_pinned_fraction = 0.50)
        : max_pinned_fraction_((max_pinned_fraction < 0.0) ? 0.0 : ((max_pinned_fraction > 0.50) ? 0.50 : max_pinned_fraction)) {}

    void set_max_pinned_fraction(double f) noexcept {
        max_pinned_fraction_ = (f < 0.0) ? 0.0 : ((f > 0.50) ? 0.50 : f);
    }

    double max_pinned_fraction() const noexcept { return max_pinned_fraction_; }

    int max_pinned_slots(int num_slots) const noexcept {
        if (num_slots <= 1) return 0;
        int allowed = static_cast<int>(static_cast<double>(num_slots) * max_pinned_fraction_);
        if (allowed > num_slots - 1) allowed = num_slots - 1;
        return std::max(0, allowed);
    }

    void pin_lookahead(int layer, int expert, uint64_t predicted_step, uint64_t current_step, uint64_t ttl_steps) {
        uint64_t k = make_key(layer, expert);
        demoted_.erase(k);
        PinEntry& e = pins_[k];
        e.predicted_step = predicted_step;
        e.expiry_step = current_step + ttl_steps;
        e.pin_generation = ++generation_counter_;
    }

    void unpin(int layer, int expert) noexcept {
        pins_.erase(make_key(layer, expert));
    }

    // SPEC-16B: Demote an unused wrong-prefetch entry to the eviction tail (only call for was_prefetched && !used).
    void demote_to_eviction_tail(int layer, int expert) {
        uint64_t k = make_key(layer, expert);
        pins_.erase(k);
        demoted_.insert(k);
    }

    // Clear demoted state on cache hit, reload, or eviction so reloaded experts are never penalized.
    void clear_demoted(int layer, int expert) noexcept {
        demoted_.erase(make_key(layer, expert));
    }

    bool is_demoted(int layer, int expert) const noexcept {
        return demoted_.count(make_key(layer, expert)) > 0;
    }

    size_t demoted_count() const noexcept {
        return demoted_.size();
    }

    void clear_expired(uint64_t current_step) {
        for (auto it = pins_.begin(); it != pins_.end(); ) {
            if (it->second.expiry_step <= current_step) {
                it = pins_.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool is_pinned(int layer, int expert, uint64_t current_step) const noexcept {
        auto it = pins_.find(make_key(layer, expert));
        if (it == pins_.end()) return false;
        return it->second.expiry_step > current_step;
    }

    uint64_t predicted_step(int layer, int expert, uint64_t current_step) const noexcept {
        auto it = pins_.find(make_key(layer, expert));
        if (it == pins_.end() || it->second.expiry_step <= current_step) {
            return std::numeric_limits<uint64_t>::max();
        }
        return it->second.predicted_step;
    }

    size_t active_pins_count(uint64_t current_step) const noexcept {
        size_t c = 0;
        for (const auto& kv : pins_) {
            if (kv.second.expiry_step > current_step) ++c;
        }
        return c;
    }

    void reset() noexcept {
        pins_.clear();
        demoted_.clear();
        generation_counter_ = 0;
    }

    // Select victim slot using ink::expert_victim with Belady optimal distance + LFU-aged LRU tie-breaking.
    // Optional is_ineligible(slot) predicate protects hardware/CPU-pinned slots (e.g. pin_count > 0)
    // which must NEVER be evicted even on demand loads.
    template <typename IsOccupied, typename KeyOfSlot, typename RankOfSlot, typename IsIneligible>
    int select_victim(int num_slots, bool is_demand, uint64_t current_step,
                      IsOccupied&& is_occupied, KeyOfSlot&& key_of_slot, RankOfSlot&& rank_of_slot,
                      IsIneligible&& is_ineligible, bool* out_was_demoted = nullptr) {
        if (out_was_demoted) *out_was_demoted = false;
        if (num_slots <= 0) return -1;

        auto slot_is_pinned = [&](int i) noexcept -> bool {
            auto [l, e] = key_of_slot(i);
            return (l >= 0 && e >= 0) && is_pinned(l, e, current_step);
        };

        auto slot_is_demoted = [&](int i) noexcept -> bool {
            auto [l, e] = key_of_slot(i);
            return (l >= 0 && e >= 0) && !is_pinned(l, e, current_step) && is_demoted(l, e);
        };

        auto belady_priority = [&](int i) noexcept -> uint64_t {
            auto [l, e] = key_of_slot(i);
            uint64_t pred = (l >= 0 && e >= 0) ? predicted_step(l, e, current_step) : std::numeric_limits<uint64_t>::max();
            uint64_t dist = (pred == std::numeric_limits<uint64_t>::max())
                                ? std::numeric_limits<uint64_t>::max()
                                : (pred >= current_step ? (pred - current_step) : 0ULL);
            // ink::expert_victim evicts smaller primary key first -> invert Belady distance
            return std::numeric_limits<uint64_t>::max() - dist;
        };

        // Count occupied eligible slots that are currently lookahead-pinned
        int pinned_in_cache = 0;
        for (int i = 0; i < num_slots; ++i) {
            if (is_ineligible(i) || !is_occupied(i)) continue;
            if (slot_is_pinned(i)) {
                ++pinned_in_cache;
            }
        }

        // Guardrail: if speculative prefetch and pinned slots in cache reach or exceed limit,
        // still allow filling a free eligible slot, but reject evicting occupied slots.
        const bool reject_eviction = (!is_demand && pinned_in_cache >= max_pinned_slots(num_slots));

        // Precedence via ink::expert_victim: empty > eligible demoted (not pinned) > unpinned > pinned (demand only).
        const int free_or_demoted = ink::expert_victim(
            num_slots,
            [&](int i) noexcept { return !is_ineligible(i) && !is_occupied(i); },
            [&](int i) noexcept { return !reject_eviction && !is_ineligible(i) && slot_is_demoted(i); },
            [](int) noexcept { return uint64_t(0); },
            rank_of_slot);
        if (free_or_demoted >= 0) {
            if (is_occupied(free_or_demoted)) {
                if (out_was_demoted) *out_was_demoted = true;
                auto [vl, ve] = key_of_slot(free_or_demoted);
                if (vl >= 0 && ve >= 0) clear_demoted(vl, ve);
            }
            return free_or_demoted;
        }

        const int victim = ink::expert_victim(
            num_slots,
            [](int) noexcept { return false; },
            [&](int i) noexcept { return !reject_eviction && !is_ineligible(i) && !slot_is_pinned(i); },
            belady_priority,
            rank_of_slot);
        if (victim >= 0) {
            return victim;
        }

        // Demand load override when 100% of eligible occupied slots are lookahead-pinned
        if (is_demand) {
            const int best_pinned = ink::expert_victim(
                num_slots,
                [](int) noexcept { return false; },
                [&](int i) noexcept { return !is_ineligible(i); },
                belady_priority,
                rank_of_slot);
            if (best_pinned >= 0) {
                auto [vl, ve] = key_of_slot(best_pinned);
                if (vl >= 0 && ve >= 0) {
                    unpin(vl, ve);
                }
                return best_pinned;
            }
        }

        return -1;
    }

    template <typename IsOccupied, typename KeyOfSlot, typename RankOfSlot>
    int select_victim(int num_slots, bool is_demand, uint64_t current_step,
                      IsOccupied&& is_occupied, KeyOfSlot&& key_of_slot, RankOfSlot&& rank_of_slot) {
        return select_victim(
            num_slots, is_demand, current_step,
            std::forward<IsOccupied>(is_occupied),
            std::forward<KeyOfSlot>(key_of_slot),
            std::forward<RankOfSlot>(rank_of_slot),
            [](int) noexcept { return false; });
    }
};

// 3. AdaptiveRooflineGovernor (Specter-style) with anti-oscillation hysteresis:
// Dynamically modulates prefetch depth according to sliding EWMA hit rate and wasted bytes.
// Automatically enters exponential cooldown upon adversarial or random routing patterns.
class AdaptiveRooflineGovernor {
public:
    int max_depth = 8;
    int window_steps = 16;
    int min_samples = 8;
    double min_hit_rate = 0.45;
    double promote_hit_rate = 0.70;
    double max_waste_ratio = 0.55;
    int base_cooldown_steps = 32;
    int max_cooldown_steps = 256;
    double ewma_alpha = 0.35;

private:
    int current_depth_ = 8;
    int cooldown_remaining_ = 0;
    int current_cooldown_backoff_ = 32;
    uint64_t step_clock_ = 0;

    // Window metrics
    uint64_t window_useful_count_ = 0;
    uint64_t window_wasted_count_ = 0;
    uint64_t window_useful_bytes_ = 0;
    uint64_t window_wasted_bytes_ = 0;

    // Sliding EWMA
    double ewma_hit_rate_ = 1.0;
    double ewma_waste_ratio_ = 0.0;
    bool ewma_initialized_ = false;

    // Lifetime totals
    uint64_t total_useful_prefetches_ = 0;
    uint64_t total_wasted_prefetches_ = 0;
    uint64_t total_useful_bytes_ = 0;
    uint64_t total_wasted_bytes_ = 0;
    uint64_t throttle_events_ = 0;
    uint64_t promote_events_ = 0;

public:
    AdaptiveRooflineGovernor() {
        current_depth_ = max_depth;
        current_cooldown_backoff_ = base_cooldown_steps;
    }

    explicit AdaptiveRooflineGovernor(int max_d) : max_depth(max_d) {
        current_depth_ = max_d;
        current_cooldown_backoff_ = base_cooldown_steps;
    }

    void configure(int max_d) noexcept {
        max_depth = max_d;
        current_depth_ = max_d;
        cooldown_remaining_ = 0;
        current_cooldown_backoff_ = base_cooldown_steps;
    }

    void set_current_depth(int d) noexcept {
        current_depth_ = std::max(0, std::min(max_depth, d));
    }

    int effective_depth() const noexcept {
        if (max_depth <= 0 || cooldown_remaining_ > 0) {
            return 0;
        }
        return current_depth_;
    }

    void record_useful(uint64_t bytes) noexcept {
        ++window_useful_count_;
        window_useful_bytes_ += bytes;
        ++total_useful_prefetches_;
        total_useful_bytes_ += bytes;
    }

    void record_wasted(uint64_t bytes) noexcept {
        ++window_wasted_count_;
        window_wasted_bytes_ += bytes;
        ++total_wasted_prefetches_;
        total_wasted_bytes_ += bytes;
    }

    void on_step() noexcept {
        ++step_clock_;
        if (cooldown_remaining_ > 0) {
            --cooldown_remaining_;
        }

        if (window_steps > 0 && (step_clock_ % static_cast<uint64_t>(window_steps)) == 0ULL) {
            uint64_t window_samples = window_useful_count_ + window_wasted_count_;
            if (window_samples >= static_cast<uint64_t>(min_samples)) {
                double win_hit_rate = static_cast<double>(window_useful_count_) / static_cast<double>(window_samples);
                uint64_t window_bytes = window_useful_bytes_ + window_wasted_bytes_;
                double win_waste_ratio = (window_bytes > 0)
                                             ? (static_cast<double>(window_wasted_bytes_) / static_cast<double>(window_bytes))
                                             : 0.0;

                if (!ewma_initialized_) {
                    ewma_hit_rate_ = win_hit_rate;
                    ewma_waste_ratio_ = win_waste_ratio;
                    ewma_initialized_ = true;
                } else {
                    ewma_hit_rate_ = (1.0 - ewma_alpha) * ewma_hit_rate_ + ewma_alpha * win_hit_rate;
                    ewma_waste_ratio_ = (1.0 - ewma_alpha) * ewma_waste_ratio_ + ewma_alpha * win_waste_ratio;
                }

                // Throttle condition: hit rate below threshold OR waste ratio above threshold.
                // Keep probe depth >= 1 (when max_depth > 0) while cooldown_remaining_ drives
                // effective_depth() == 0, preventing permanent lockout once locality returns.
                if (ewma_hit_rate_ < min_hit_rate || ewma_waste_ratio_ > max_waste_ratio) {
                    current_depth_ = (max_depth > 0) ? std::max(1, current_depth_ / 2) : 0;
                    cooldown_remaining_ = current_cooldown_backoff_;
                    current_cooldown_backoff_ = std::min(max_cooldown_steps, current_cooldown_backoff_ * 2);
                    ++throttle_events_;
                }
                // Promote condition: hit rate high AND waste ratio low
                else if (ewma_hit_rate_ >= promote_hit_rate && ewma_waste_ratio_ <= 0.30) {
                    if (current_depth_ < max_depth) {
                        current_depth_ = std::min(max_depth, current_depth_ + 1);
                        current_cooldown_backoff_ = base_cooldown_steps; // Reset backoff on promote!
                        ++promote_events_;
                    }
                }
            }

            // Reset window counters for next evaluation interval
            window_useful_count_ = 0;
            window_wasted_count_ = 0;
            window_useful_bytes_ = 0;
            window_wasted_bytes_ = 0;
        }
    }

    int current_depth() const noexcept { return current_depth_; }
    int cooldown_remaining() const noexcept { return cooldown_remaining_; }
    int current_cooldown_backoff() const noexcept { return current_cooldown_backoff_; }
    uint64_t step_clock() const noexcept { return step_clock_; }
    double ewma_hit_rate() const noexcept { return ewma_hit_rate_; }
    double ewma_waste_ratio() const noexcept { return ewma_waste_ratio_; }
    uint64_t total_useful_prefetches() const noexcept { return total_useful_prefetches_; }
    uint64_t total_wasted_prefetches() const noexcept { return total_wasted_prefetches_; }
    uint64_t total_useful_bytes() const noexcept { return total_useful_bytes_; }
    uint64_t total_wasted_bytes() const noexcept { return total_wasted_bytes_; }
    uint64_t throttle_events() const noexcept { return throttle_events_; }
    uint64_t promote_events() const noexcept { return promote_events_; }
};

// 4. DeterministicNgramPrefetcher (Qwen4 PLE / DeepSeek Engram):
// Maps global ngram / embedding row IDs into deduplicated, bounds-checked, sorted shard slices
// with 100% accuracy and 0% wasted I/O bytes.
struct DeterministicNgramPrefetcher {
    struct TableSpec {
        int num_shards = 1;
        int64_t rows_per_shard = 0;
        size_t row_bytes = 0;
    };

    struct ShardSlice {
        int shard_idx = 0;
        uint64_t byte_offset = 0;
        size_t byte_len = 0;
        int64_t global_row = 0;
    };

    static std::vector<ShardSlice> plan_reads(const int64_t* global_rows, int count, const TableSpec& spec) {
        if (!global_rows || count <= 0 || spec.num_shards <= 0 || spec.rows_per_shard <= 0 || spec.row_bytes == 0) {
            return {};
        }

        int64_t max_global_rows = static_cast<int64_t>(spec.num_shards) * spec.rows_per_shard;

        std::vector<int64_t> valid_rows;
        valid_rows.reserve(static_cast<size_t>(count));
        std::unordered_set<int64_t> seen;
        for (int i = 0; i < count; ++i) {
            int64_t row = global_rows[i];
            if (row >= 0 && row < max_global_rows) {
                if (seen.insert(row).second) {
                    valid_rows.push_back(row);
                }
            }
        }

        std::vector<ShardSlice> slices;
        slices.reserve(valid_rows.size());
        for (int64_t row : valid_rows) {
            ShardSlice s;
            s.shard_idx = static_cast<int>(row / spec.rows_per_shard);
            s.byte_offset = static_cast<uint64_t>(row % spec.rows_per_shard) * static_cast<uint64_t>(spec.row_bytes);
            s.byte_len = spec.row_bytes;
            s.global_row = row;
            slices.push_back(s);
        }

        // Sort by (shard_idx, byte_offset) for sequential NVMe coalescing
        std::sort(slices.begin(), slices.end(), [](const ShardSlice& a, const ShardSlice& b) noexcept {
            if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
            return a.byte_offset < b.byte_offset;
        });

        return slices;
    }
};

// 5. PieceIoCoordinator (SPEC-16B, Clean-Room Apache-2.0):
// Piece-level 3-queue priority I/O scheduler (Demand > Predicted > Background) with
// atomic 6-state routing settlement (Hit, Takeover, Promote, Cancel, Abandon, Demote)
// and monotonic op_gen tags so abandoned in-flight buffers are never freed before CQE arrival.
class PieceIoCoordinator {
public:
    enum class Priority : uint8_t { Demand = 0, Predicted = 1, Background = 2 };

    struct PieceTask {
        int layer = -1;
        int expert = -1;
        int piece_idx = 0;
        int total_pieces = 1;
        uint64_t bytes = 0;
        Priority priority = Priority::Demand;
        uint64_t op_gen = 0;       // Assigned at dispatch; unique anti-ABA token
        int stage_slot = -1;       // Owned staging buffer slot until CQE lands
    };

    struct SettlementReport {
        uint64_t hits = 0;
        uint64_t takeovers = 0;
        uint64_t promotions = 0;
        uint64_t cancels = 0;
        uint64_t abandons = 0;
        uint64_t demotes = 0;
        std::vector<std::pair<int, int>> experts_to_demote;
    };

    struct Stats {
        uint64_t demand_bytes = 0;
        uint64_t prefetch_useful_bytes = 0;
        uint64_t prefetch_wasted_bytes = 0;
        uint64_t background_bytes = 0;
        uint64_t hits = 0;
        uint64_t takeovers = 0;
        uint64_t promotions = 0;
        uint64_t cancels = 0;
        uint64_t abandons = 0;
        uint64_t demotes = 0;
    };

private:
    struct ExpertJob {
        int layer = -1;
        int expert = -1;
        int total_pieces = 0;
        uint64_t bytes_per_piece = 0;
        Priority priority = Priority::Predicted;
        int pieces_submitted = 0;
        int pieces_completed = 0;
        bool abandoned = false;
        bool settled = false;
        bool selected = false;
    };

    struct InFlightEntry {
        PieceTask task;
        uint64_t expert_key = 0;
        bool abandoned_after_submit = false;
    };

    int max_inflight_ = 16;
    int max_predicted_inflight_ = 8;
    int max_background_inflight_ = 2;
    uint64_t next_op_gen_ = 1;

    int demand_inflight_ = 0;
    int predicted_inflight_ = 0;
    int background_inflight_ = 0;

    std::deque<PieceTask> demand_q_;
    std::deque<PieceTask> predicted_q_;
    std::deque<PieceTask> background_q_;
    std::deque<int> free_stage_slots_;
    std::unordered_map<uint64_t, ExpertJob> jobs_;
    std::unordered_map<uint64_t, InFlightEntry> inflight_; // op_gen -> entry
    std::unordered_set<uint64_t> published_experts_;       // completed & valid (not abandoned)
    Stats stats_{};

    static uint64_t make_key(int layer, int expert) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert));
    }

public:
    explicit PieceIoCoordinator(int max_inflight = 16,
                                int max_predicted_inflight = 8,
                                int max_background_inflight = 2)
        : max_inflight_(std::max(1, max_inflight)),
          max_predicted_inflight_(std::clamp(max_predicted_inflight, 0, std::max(1, max_inflight) / 2)),
          max_background_inflight_(std::clamp(max_background_inflight, 0, 2)) {
        for (int i = 0; i < max_inflight_; ++i) free_stage_slots_.push_back(i);
    }

    // Evict/invalidate a previously published expert (e.g. after Demote or cache eviction) so it can be re-enqueued (fixes H4).
    void evict_expert(int layer, int expert) {
        const uint64_t key = make_key(layer, expert);
        published_experts_.erase(key);
        auto it = jobs_.find(key);
        if (it != jobs_.end() && it->second.pieces_completed >= it->second.total_pieces) {
            jobs_.erase(it);
        }
    }

    // Queue an expert split into `total_pieces` pieces under the requested priority.
    // For Demand: if a Predicted/Background job already exists for this expert, upgrades/promotes it to Demand (fixes H4).
    bool enqueue_expert(int layer, int expert, int total_pieces, uint64_t bytes_per_piece, Priority prio) {
        if (layer < 0 || expert < 0 || total_pieces <= 0) return false;
        const uint64_t key = make_key(layer, expert);
        if (published_experts_.count(key) > 0) return false;
        auto existing = jobs_.find(key);
        if (existing != jobs_.end()) {
            if (prio == Priority::Demand && existing->second.priority != Priority::Demand) {
                // Upgrade queued Predicted/Background pieces to Demand immediately (fixes H4)
                auto& src_q = (existing->second.priority == Priority::Predicted) ? predicted_q_ : background_q_;
                existing->second.priority = Priority::Demand;
                existing->second.selected = true;
                std::deque<PieceTask> kept;
                while (!src_q.empty()) {
                    PieceTask t = src_q.front();
                    src_q.pop_front();
                    if (make_key(t.layer, t.expert) == key) {
                        t.priority = Priority::Demand;
                        demand_q_.push_back(t);
                    } else {
                        kept.push_back(t);
                    }
                }
                src_q.swap(kept);
                return true;
            }
            return false;
        }

        ExpertJob job{};
        job.layer = layer;
        job.expert = expert;
        job.total_pieces = total_pieces;
        job.bytes_per_piece = bytes_per_piece;
        job.priority = prio;
        job.selected = (prio == Priority::Demand);
        jobs_[key] = job;

        auto& q = (prio == Priority::Demand) ? demand_q_
                 : (prio == Priority::Predicted ? predicted_q_ : background_q_);
        for (int p = 0; p < total_pieces; ++p) {
            PieceTask t{};
            t.layer = layer;
            t.expert = expert;
            t.piece_idx = p;
            t.total_pieces = total_pieces;
            t.bytes = bytes_per_piece;
            t.priority = prio;
            q.push_back(t);
        }
        return true;
    }

    // Pop the highest-priority eligible piece respecting strict queue caps and staging slot ownership.
    bool dispatch_next(PieceTask& out_task) {
        if (free_stage_slots_.empty()) return false;
        if (total_inflight() >= max_inflight_) return false;

        std::deque<PieceTask>* src_q = nullptr;
        if (!demand_q_.empty()) {
            src_q = &demand_q_;
        } else if (!predicted_q_.empty() && predicted_inflight_ < max_predicted_inflight_) {
            src_q = &predicted_q_;
        } else if (!background_q_.empty() &&
                   demand_inflight_ == 0 && demand_q_.empty() && predicted_q_.empty() &&
                   background_inflight_ < max_background_inflight_) {
            src_q = &background_q_;
        } else {
            return false;
        }

        PieceTask t = src_q->front();
        src_q->pop_front();
        const uint64_t key = make_key(t.layer, t.expert);
        auto it = jobs_.find(key);
        if (it == jobs_.end() || it->second.abandoned) {
            return dispatch_next(out_task); // skip stale/abandoned queued piece
        }

        t.op_gen = next_op_gen_++;
        t.stage_slot = free_stage_slots_.front();
        free_stage_slots_.pop_front();
        it->second.pieces_submitted++;

        if (t.priority == Priority::Demand) ++demand_inflight_;
        else if (t.priority == Priority::Predicted) ++predicted_inflight_;
        else ++background_inflight_;

        inflight_[t.op_gen] = InFlightEntry{t, key, false};
        out_task = t;
        return true;
    }

    // Complete an in-flight piece by its unique op_gen token.
    // Releases its staging slot ONLY here (guaranteeing zero UAF on abandoned pieces).
    // Returns true if this completion finished and published a non-abandoned expert.
    bool on_piece_completed(uint64_t op_gen, bool io_ok = true) {
        auto it = inflight_.find(op_gen);
        if (it == inflight_.end()) return false;

        InFlightEntry ent = it->second;
        inflight_.erase(it);

        // Return staging buffer slot now that kernel/DMA CQE has landed
        if (ent.task.stage_slot >= 0) {
            free_stage_slots_.push_back(ent.task.stage_slot);
        }
        if (ent.task.priority == Priority::Demand && demand_inflight_ > 0) --demand_inflight_;
        else if (ent.task.priority == Priority::Predicted && predicted_inflight_ > 0) --predicted_inflight_;
        else if (ent.task.priority == Priority::Background && background_inflight_ > 0) --background_inflight_;

        auto jit = jobs_.find(ent.expert_key);
        if (ent.abandoned_after_submit || jit == jobs_.end()) {
            stats_.prefetch_wasted_bytes += ent.task.bytes;
            return false;
        }

        ExpertJob& job = jit->second;
        if (job.abandoned || !io_ok) {
            // I/O failure or abandoned job: purge remaining queued pieces, mark all other in-flight
            // pieces of this expert as abandoned, and remove job so future Demand enqueues are never blocked (fixes H3/H4)!
            stats_.prefetch_wasted_bytes += ent.task.bytes;
            auto purge_q = [&](std::deque<PieceTask>& q) {
                std::deque<PieceTask> kept;
                while (!q.empty()) {
                    PieceTask pt = q.front();
                    q.pop_front();
                    if (make_key(pt.layer, pt.expert) != ent.expert_key) kept.push_back(pt);
                }
                q.swap(kept);
            };
            purge_q(demand_q_);
            purge_q(predicted_q_);
            purge_q(background_q_);
            for (auto& ikv : inflight_) {
                if (ikv.second.expert_key == ent.expert_key) {
                    ikv.second.abandoned_after_submit = true;
                }
            }
            jobs_.erase(jit);
            return false;
        }

        if (ent.task.priority == Priority::Demand) {
            stats_.demand_bytes += ent.task.bytes;
        } else if (ent.task.priority == Priority::Predicted) {
            if (job.selected) stats_.prefetch_useful_bytes += ent.task.bytes;
            else stats_.prefetch_useful_bytes += ent.task.bytes; // adjusted on Demote if unselected
        } else {
            stats_.background_bytes += ent.task.bytes;
        }

        ++job.pieces_completed;
        if (job.pieces_completed >= job.total_pieces) {
            published_experts_.insert(ent.expert_key);
            return true;
        }
        return false;
    }

    // Idempotent 6-state routing settlement when layer `layer`'s real routing arrives.
    SettlementReport settle_layer_routing(int layer, const std::vector<int>& real_experts) {
        SettlementReport rep{};
        std::unordered_set<uint64_t> real_set;
        real_set.reserve(real_experts.size());
        for (int e : real_experts) {
            if (e >= 0) real_set.insert(make_key(layer, e));
        }

        // Collect all unsettled Predicted jobs for this layer
        std::vector<uint64_t> layer_keys;
        for (const auto& kv : jobs_) {
            if (kv.second.layer == layer && kv.second.priority == Priority::Predicted && !kv.second.settled) {
                layer_keys.push_back(kv.first);
            }
        }

        for (uint64_t key : layer_keys) {
            auto jit = jobs_.find(key);
            if (jit == jobs_.end()) continue;
            ExpertJob& job = jit->second;
            job.settled = true;
            const bool is_real = (real_set.count(key) > 0);
            job.selected = is_real;
            const bool is_done = (published_experts_.count(key) > 0) || (job.pieces_completed >= job.total_pieces);
            const bool any_submitted = (job.pieces_submitted > 0);

            if (is_real) {
                if (is_done) {
                    // 1. HIT
                    ++rep.hits;
                    ++stats_.hits;
                } else if (!any_submitted) {
                    // 2. TAKEOVER: move all queued pieces from Predicted -> Demand
                    ++rep.takeovers;
                    ++stats_.takeovers;
                    job.priority = Priority::Demand;
                    std::deque<PieceTask> kept;
                    while (!predicted_q_.empty()) {
                        PieceTask t = predicted_q_.front();
                        predicted_q_.pop_front();
                        if (make_key(t.layer, t.expert) == key) {
                            t.priority = Priority::Demand;
                            demand_q_.push_back(t);
                        } else {
                            kept.push_back(t);
                        }
                    }
                    predicted_q_.swap(kept);
                } else {
                    // 3. PROMOTE: keep submitted/completed pieces, move unsent pieces -> Demand
                    ++rep.promotions;
                    ++stats_.promotions;
                    job.priority = Priority::Demand;
                    std::deque<PieceTask> kept;
                    while (!predicted_q_.empty()) {
                        PieceTask t = predicted_q_.front();
                        predicted_q_.pop_front();
                        if (make_key(t.layer, t.expert) == key) {
                            t.priority = Priority::Demand;
                            demand_q_.push_back(t);
                        } else {
                            kept.push_back(t);
                        }
                    }
                    predicted_q_.swap(kept);
                }
            } else {
                if (is_done) {
                    // 6. DEMOTE: completed wrong prefetch -> mark for Belady eviction tail
                    ++rep.demotes;
                    ++stats_.demotes;
                    uint64_t total_b = static_cast<uint64_t>(job.total_pieces) * job.bytes_per_piece;
                    if (stats_.prefetch_useful_bytes >= total_b) stats_.prefetch_useful_bytes -= total_b;
                    stats_.prefetch_wasted_bytes += total_b;
                    rep.experts_to_demote.emplace_back(job.layer, job.expert);
                } else if (!any_submitted) {
                    // 4. CANCEL: remove queued pieces immediately (0 bytes wasted)
                    ++rep.cancels;
                    ++stats_.cancels;
                    job.abandoned = true;
                    std::deque<PieceTask> kept;
                    while (!predicted_q_.empty()) {
                        PieceTask t = predicted_q_.front();
                        predicted_q_.pop_front();
                        if (make_key(t.layer, t.expert) != key) kept.push_back(t);
                    }
                    predicted_q_.swap(kept);
                    jobs_.erase(jit);
                } else {
                    // 5. ABANDON: drop unsent pieces; mark submitted pieces abandoned so their staging slots
                    // stay held until CQE lands, and erase job immediately so future Demand enqueues succeed (fixes H4/M4)!
                    ++rep.abandons;
                    ++stats_.abandons;
                    uint64_t completed_b = static_cast<uint64_t>(job.pieces_completed) * job.bytes_per_piece;
                    if (stats_.prefetch_useful_bytes >= completed_b) stats_.prefetch_useful_bytes -= completed_b;
                    stats_.prefetch_wasted_bytes += completed_b;
                    std::deque<PieceTask> kept;
                    while (!predicted_q_.empty()) {
                        PieceTask t = predicted_q_.front();
                        predicted_q_.pop_front();
                        if (make_key(t.layer, t.expert) != key) kept.push_back(t);
                    }
                    predicted_q_.swap(kept);
                    for (auto& ikv : inflight_) {
                        if (ikv.second.expert_key == key) {
                            ikv.second.abandoned_after_submit = true;
                        }
                    }
                    jobs_.erase(jit);
                }
            }
        }
        return rep;
    }

    // Map PieceIoCoordinator::Priority directly onto ink::ExpertFileRange::priority
    // (0 = Demand / highest, 1 = Predicted, 2 = Background).
    static constexpr uint8_t to_range_priority(Priority p) noexcept {
        return static_cast<uint8_t>(p);
    }

    // Build a shared ink::ExpertFileRange for non-blocking piece submission via AsyncBlockReader.
    static ink::ExpertFileRange make_expert_range(const PieceTask& task, int fd, uint64_t file_offset,
                                                  void* dst, int buf_index = -1, int fallback_fd = -1) noexcept {
        return ink::ExpertFileRange{
            fd,
            file_offset,
            static_cast<uint8_t*>(dst),
            static_cast<size_t>(task.bytes),
            to_range_priority(task.priority),
            buf_index,
            fallback_fd
        };
    }

    // Add a dispatched PieceTask into a shared ink::ExpertReadBatch so bounds checks, overlap
    // checks, deduplication, priority ordering, short-read retry, cancellation, and fallback
    // remain strictly in src/expert_offload.hpp.
    template <size_t Capacity>
    static void add_piece_to_batch(ink::ExpertReadBatch<Capacity>& batch, const PieceTask& task,
                                   int fd, uint64_t file_offset, size_t dest_offset,
                                   int buf_index = -1, int fallback_fd = -1) {
        batch.file(fd, file_offset, dest_offset, static_cast<size_t>(task.bytes),
                   to_range_priority(task.priority), buf_index, fallback_fd);
    }

    // Dispatch up to Capacity eligible pieces in strict priority order, execute them through
    // ink::ExpertReadBatch<Capacity>::execute_batched(batch_read), and settle piece completions
    // (marking pieces failed on exception so staging slots and jobs are never leaked).
    // `map_piece(const PieceTask&, int& fd, uint64_t& file_offset, size_t& dest_offset, int& buf_index, int& fallback_fd)`
    template <size_t Capacity, class MapPiece, class BatchRead>
    ink::ExpertReadStats dispatch_and_execute_batch(void* dst, size_t capacity,
                                                    MapPiece&& map_piece,
                                                    BatchRead&& batch_read,
                                                    size_t* out_dispatched = nullptr) {
        ink::ExpertReadBatch<Capacity> batch(dst, capacity);
        std::vector<PieceTask> dispatched;
        dispatched.reserve(Capacity);
        try {
            while (dispatched.size() < Capacity) {
                PieceTask t{};
                if (!dispatch_next(t)) break;
                dispatched.push_back(t);
                int fd = -1;
                uint64_t file_offset = 0;
                size_t dest_offset = 0;
                int buf_index = -1;
                int fallback_fd = -1;
                map_piece(t, fd, file_offset, dest_offset, buf_index, fallback_fd);
                add_piece_to_batch(batch, t, fd, file_offset, dest_offset, buf_index, fallback_fd);
            }
            if (out_dispatched) *out_dispatched = dispatched.size();
            if (dispatched.empty()) return {};
            const auto stats = batch.execute_batched(std::forward<BatchRead>(batch_read));
            for (const auto& t : dispatched) {
                (void)on_piece_completed(t.op_gen, true);
            }
            return stats;
        } catch (...) {
            for (const auto& t : dispatched) {
                (void)on_piece_completed(t.op_gen, false);
            }
            throw;
        }
    }

    int total_inflight() const noexcept { return demand_inflight_ + predicted_inflight_ + background_inflight_; }
    int demand_inflight() const noexcept { return demand_inflight_; }
    int predicted_inflight() const noexcept { return predicted_inflight_; }
    int background_inflight() const noexcept { return background_inflight_; }
    size_t demand_queued() const noexcept { return demand_q_.size(); }
    size_t predicted_queued() const noexcept { return predicted_q_.size(); }
    size_t background_queued() const noexcept { return background_q_.size(); }
    size_t free_stage_slots() const noexcept { return free_stage_slots_.size(); }
    bool is_published(int layer, int expert) const noexcept { return published_experts_.count(make_key(layer, expert)) > 0; }
    const Stats& stats() const noexcept { return stats_; }
};

} // namespace tier
} // namespace ink
