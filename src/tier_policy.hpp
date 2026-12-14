#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace ink {

struct TierLfuAgedLruPolicy {
    static uint64_t decay_period(int num_slots) {
        return std::max<uint64_t>(256u, static_cast<uint64_t>(std::max(0, num_slots)) * 4u);
    }

    static void decay(std::vector<uint32_t>& hit_counts) {
        for (auto& count : hit_counts) count >>= 1;
    }

    static uint64_t expert_score(uint32_t hit_count) {
        return static_cast<uint64_t>(hit_count);
    }

    static uint64_t rank(uint64_t frequency_score, uint64_t last_step, int num_slots) {
        const uint64_t weight = static_cast<uint64_t>(std::max(1, num_slots));
        const uint64_t limit = std::numeric_limits<uint64_t>::max();
        if (frequency_score > (limit - last_step) / weight) return limit;
        return frequency_score * weight + last_step;
    }

    template <typename IsOccupied, typename ScoreAt, typename LastStepAt>
    static int select_slot(int num_slots, uint64_t candidate_score, uint64_t now,
                           IsOccupied is_occupied, ScoreAt score_at, LastStepAt last_step_at) {
        if (num_slots <= 0) return -1;
        int victim = -1;
        uint64_t best_rank = std::numeric_limits<uint64_t>::max();
        uint64_t best_step = std::numeric_limits<uint64_t>::max();
        for (int s = 0; s < num_slots; ++s) {
            if (!is_occupied(s)) return s;
            const uint64_t last = last_step_at(s);
            const uint64_t candidate_rank = rank(score_at(s), last, num_slots);
            if (candidate_rank < best_rank ||
                (candidate_rank == best_rank && last < best_step)) {
                best_rank = candidate_rank;
                best_step = last;
                victim = s;
            }
        }

        if (victim < 0) return -1;
        const uint64_t victim_score = score_at(victim);
        if (best_step == 0) return candidate_score >= victim_score ? victim : -1;

        const uint64_t admission_rank = rank(candidate_score, now, num_slots);
        const uint64_t hysteresis = 3u * static_cast<uint64_t>(std::max(1, num_slots));
        const uint64_t threshold = (best_rank > std::numeric_limits<uint64_t>::max() - hysteresis)
                                     ? std::numeric_limits<uint64_t>::max()
                                     : best_rank + hysteresis;
        return admission_rank > threshold ? victim : -1;
    }
};

}
