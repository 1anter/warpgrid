#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
        PinEntry& e = pins_[k];
        e.predicted_step = predicted_step;
        e.expiry_step = current_step + ttl_steps;
        e.pin_generation = ++generation_counter_;
    }

    void unpin(int layer, int expert) noexcept {
        pins_.erase(make_key(layer, expert));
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
        generation_counter_ = 0;
    }

    // Select victim slot using ink::expert_victim with Belady optimal distance + LFU-aged LRU tie-breaking.
    // Optional is_ineligible(slot) predicate protects hardware/CPU-pinned slots (e.g. pin_count > 0)
    // which must NEVER be evicted even on demand loads.
    template <typename IsOccupied, typename KeyOfSlot, typename RankOfSlot, typename IsIneligible>
    int select_victim(int num_slots, bool is_demand, uint64_t current_step,
                      IsOccupied&& is_occupied, KeyOfSlot&& key_of_slot, RankOfSlot&& rank_of_slot,
                      IsIneligible&& is_ineligible) {
        if (num_slots <= 0) return -1;

        auto slot_is_pinned = [&](int i) noexcept -> bool {
            auto [l, e] = key_of_slot(i);
            return (l >= 0 && e >= 0) && is_pinned(l, e, current_step);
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

        const int victim = ink::expert_victim(
            num_slots,
            [&](int i) noexcept { return !is_ineligible(i) && !is_occupied(i); },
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

} // namespace tier
} // namespace ink
