#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ink {

/**
 * Learns the periodic order in which MoE layers run and tells how many layer calls remain until a given
 * layer runs again. A period is the sequence of calls between two visits of the first layer ever seen:
 * one decode step when that layer runs once per step, one loop pass when it is itself inside a repeated
 * block. Until a full period has been seen every distance is kUnknown.
 */
class LayerScheduleTracker {
public:
    static constexpr uint64_t kUnknown = std::numeric_limits<uint64_t>::max();

    void on_layer(int layer) {
        if (layer < 0) return;
        if (first_layer_ < 0) first_layer_ = layer;
        if (layer == first_layer_ && !current_.empty()) {
            period_.swap(current_);
            current_.clear();
            first_index_.clear();
            for (size_t i = 0; i < period_.size(); ++i) {
                const size_t l = static_cast<size_t>(period_[i]);
                if (l >= first_index_.size()) first_index_.resize(l + 1, kUnknown);
                if (first_index_[l] == kUnknown) first_index_[l] = i;
            }
        }
        current_.push_back(layer);
        refresh_distances();
    }

    bool learned() const { return !period_.empty(); }

    /** The layer the learned schedule runs after the current call, or -1 when no schedule fits the calls. */
    int next_layer() const {
        if (period_.empty() || current_.empty()) return -1;
        const size_t p = current_.size() - 1;
        if (p >= period_.size() || period_[p] != current_.back()) return -1;
        return period_[(p + 1) % period_.size()];
    }
    size_t period_length() const { return period_.size(); }

    uint64_t distance_to_next_use(int layer) const {
        if (layer < 0 || static_cast<size_t>(layer) >= next_use_.size()) return kUnknown;
        return next_use_[static_cast<size_t>(layer)];
    }

    void reset() {
        first_layer_ = -1;
        period_.clear();
        current_.clear();
        first_index_.clear();
        next_use_.clear();
    }

private:
    void refresh_distances() {
        next_use_.assign(first_index_.size(), kUnknown);
        if (period_.empty()) return;
        const size_t p = current_.size() - 1;
        if (p >= period_.size() || period_[p] != current_.back()) return;
        const uint64_t period = period_.size();
        for (size_t l = 0; l < first_index_.size(); ++l) {
            if (first_index_[l] != kUnknown) next_use_[l] = period - p + first_index_[l];
        }
        for (size_t q = period_.size(); q-- > p + 1;) next_use_[static_cast<size_t>(period_[q])] = q - p;
    }

    int first_layer_ = -1;
    std::vector<int> period_;
    std::vector<int> current_;
    std::vector<uint64_t> first_index_;
    std::vector<uint64_t> next_use_;
};

/** Experts each layer routed to during its most recent visit, in first-use order. */
class ExpertUsageHistory {
public:
    void begin_visit(int layer) {
        if (layer < 0) return;
        slot(layer).clear();
    }

    void record(int layer, int expert) {
        if (layer < 0) return;
        auto& v = slot(layer);
        for (int e : v)
            if (e == expert) return;
        v.push_back(expert);
    }

    const std::vector<int>& last_visit(int layer) const {
        static const std::vector<int> kEmpty;
        if (layer < 0 || static_cast<size_t>(layer) >= by_layer_.size()) return kEmpty;
        return by_layer_[static_cast<size_t>(layer)];
    }

    void reset() { by_layer_.clear(); }

private:
    std::vector<int>& slot(int layer) {
        if (static_cast<size_t>(layer) >= by_layer_.size()) by_layer_.resize(static_cast<size_t>(layer) + 1);
        return by_layer_[static_cast<size_t>(layer)];
    }

    std::vector<std::vector<int>> by_layer_;
};

/**
 * Counts one more slot load and, once per rehits.size() loads, halves every slot's rehit count, so the
 * protection a slot earned long ago fades instead of pinning it for the whole run. Returns true when it aged.
 */
inline bool age_rehits_after_load(std::vector<uint32_t>& rehits, uint64_t& loads_since_aging) {
    if (rehits.empty()) return false;
    if (++loads_since_aging < rehits.size()) return false;
    loads_since_aging = 0;
    for (uint32_t& r : rehits) r >>= 1;
    return true;
}

/**
 * Picks the expert slot to overwrite among the num_slots for which allowed(i) holds. An empty slot
 * (layer_at(i) < 0) goes first. Then slots never hit again since they were loaded (rehits_at(i) == 0), the
 * one whose layer runs again furthest in the learned schedule first (Belady's choice at layer granularity),
 * ties broken by the oldest touch_at(i). Slots that were hit again go last, oldest touch first, so experts
 * reused across loop passes outlive one-off loads. With no schedule learned all distances are equal.
 * Returns -1 when no slot is allowed.
 */
template <typename LayerAt, typename TouchAt, typename RehitsAt, typename Allowed>
int select_expert_victim(int num_slots, const LayerScheduleTracker& schedule, LayerAt layer_at, TouchAt touch_at,
                         RehitsAt rehits_at, Allowed allowed) {
    int victim = -1;
    bool victim_protected = true;
    uint64_t best_distance = 0;
    uint64_t best_touch = std::numeric_limits<uint64_t>::max();
    for (int i = 0; i < num_slots; ++i) {
        if (!allowed(i)) continue;
        const int layer = layer_at(i);
        if (layer < 0) return i;
        const bool is_protected = rehits_at(i) > 0;
        const uint64_t distance = is_protected ? 0 : schedule.distance_to_next_use(layer);
        const uint64_t touch = touch_at(i);
        bool better = victim < 0;
        if (!better && is_protected != victim_protected) better = !is_protected;
        if (!better && is_protected == victim_protected)
            better = distance > best_distance || (distance == best_distance && touch < best_touch);
        if (better) {
            victim = i;
            victim_protected = is_protected;
            best_distance = distance;
            best_touch = touch;
        }
    }
    return victim;
}

}
