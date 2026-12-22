#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ink {

inline constexpr int kMtpTapRingCap = 64;
inline constexpr int kElasticMaxDraftK = 3;
inline constexpr int kMaxPackedVerifyRows = 64;

inline size_t mtp_tap_ring_bytes(int max_slots, int dim, bool has_3tap) {
    if (max_slots <= 0 || dim <= 0) return 0;
    const size_t taps_per_row = has_3tap ? 3u : 1u;
    return static_cast<size_t>(kMtpTapRingCap) *
           static_cast<size_t>(max_slots) *
           taps_per_row *
           static_cast<size_t>(dim) *
           2u;
}

struct MtpTapRingFlushSegment {
    int ring_start = 0;
    int len = 0;
    int32_t first_pos = 0;
    bool use_prev_hidden = false;
};

struct MtpTapRingState {
    int head = 0;
    int count = 0;
    int last_committed_pos = -1;
    int32_t tokens[kMtpTapRingCap] = {};
    int32_t positions[kMtpTapRingCap] = {};

    void reset() {
        head = 0;
        count = 0;
        last_committed_pos = -1;
    }

    bool empty() const { return count == 0; }
    bool full() const { return count >= kMtpTapRingCap; }
    bool needs_flush_before_push() const { return count >= kMtpTapRingCap; }

    int32_t expected_next_pos() const {
        if (count > 0) {
            const int last_idx = (head + count - 1) % kMtpTapRingCap;
            return positions[last_idx] + 1;
        }
        return (last_committed_pos >= 0) ? (last_committed_pos + 1) : 0;
    }

    bool is_continuous_at(int32_t pos) const {
        if (pos < 0) return false;
        if (count > 0 || last_committed_pos >= 0) {
            return pos == expected_next_pos();
        }
        return true;
    }

    int push_slot(int32_t tok, int32_t pos) {
        if (count >= kMtpTapRingCap) return -1;
        const int idx = (head + count) % kMtpTapRingCap;
        tokens[idx] = tok;
        positions[idx] = pos;
        ++count;
        return idx;
    }

    int plan_flush(MtpTapRingFlushSegment* out, int max_segments) const {
        if (count <= 0 || !out || max_segments <= 0) return 0;
        int n_seg = 0;
        int done = 0;
        while (done < count && n_seg < max_segments) {
            const int start_idx = (head + done) % kMtpTapRingCap;
            int seg_len = 1;
            int32_t prev_pos = positions[start_idx];
            while (done + seg_len < count) {
                const int next_idx = (head + done + seg_len) % kMtpTapRingCap;
                if (next_idx == 0) break;
                if (positions[next_idx] != prev_pos + 1) break;
                prev_pos = positions[next_idx];
                ++seg_len;
            }
            out[n_seg].ring_start = start_idx;
            out[n_seg].len = seg_len;
            out[n_seg].first_pos = positions[start_idx];
            out[n_seg].use_prev_hidden = (positions[start_idx] > 0);
            ++n_seg;
            done += seg_len;
        }
        return n_seg;
    }

    void mark_flushed() {
        if (count > 0) {
            const int last_idx = (head + count - 1) % kMtpTapRingCap;
            last_committed_pos = positions[last_idx];
        }
        head = 0;
        count = 0;
    }
};

class ElasticSoloKController {
public:
    static constexpr double kEmaAlpha = 0.25;
    static constexpr int kMinPauseCooldown = 8;
    static constexpr int kMaxPauseCooldown = 32;

    explicit ElasticSoloKController(int max_draft_k = kElasticMaxDraftK) {
        reset(max_draft_k);
    }

    void reset(int max_draft_k = kElasticMaxDraftK) {
        max_k_ = std::max(0, max_draft_k);
        cur_k_ = std::min(max_k_, kElasticMaxDraftK);
        ema_accept_rate_ = 0.55;
        ema_plain_ms_ = 0.0;
        ema_spec_tps_ = 0.0;
        pause_steps_remaining_ = 0;
        pause_backoff_level_ = 0;
        low_streak_ = 0;
        high_streak_ = 0;
        in_probe_ = false;
    }

    int current_k() const { return cur_k_; }
    int max_k() const { return max_k_; }
    int pause_steps_remaining() const { return pause_steps_remaining_; }
    double ema_accept_rate() const { return ema_accept_rate_; }
    double ema_plain_ms() const { return ema_plain_ms_; }
    double ema_spec_tps() const { return ema_spec_tps_; }
    bool is_paused() const { return cur_k_ == 0 && max_k_ > 0; }

    void observe_spec_round(int verify_k, int accepted, int emitted, double round_ms) {
        if (max_k_ <= 0 || verify_k <= 0) return;
        const int clamped_acc = std::clamp(accepted, 0, verify_k);
        const int clamped_emit = std::max(1, emitted);
        const double step_rate = static_cast<double>(clamped_acc) / static_cast<double>(verify_k);
        ema_accept_rate_ = (1.0 - kEmaAlpha) * ema_accept_rate_ + kEmaAlpha * step_rate;

        double step_tps = 0.0;
        if (round_ms > 0.0 && std::isfinite(round_ms)) {
            step_tps = static_cast<double>(clamped_emit) / round_ms;
            ema_spec_tps_ = (ema_spec_tps_ > 0.0)
                ? ((1.0 - kEmaAlpha) * ema_spec_tps_ + kEmaAlpha * step_tps)
                : step_tps;
        }

        const bool has_plain = (ema_plain_ms_ > 0.0 && std::isfinite(ema_plain_ms_));
        const double plain_tps = has_plain ? (1.0 / ema_plain_ms_) : 0.0;

        if (clamped_acc >= 1 && (!has_plain || step_tps <= 0.0 || step_tps >= 1.02 * plain_tps)) {
            low_streak_ = 0;
            pause_backoff_level_ = 0;
            in_probe_ = false;
        }

        if ((clamped_acc == verify_k || clamped_acc >= 2) && cur_k_ < max_k_) {
            ++high_streak_;
            low_streak_ = 0;
            if (clamped_acc == verify_k || high_streak_ >= 2) {
                cur_k_ = std::min(max_k_, cur_k_ + 1);
                high_streak_ = 0;
            }
            return;
        }

        high_streak_ = 0;

        if (cur_k_ >= 2) {
            const bool slow_vs_plain = has_plain && ema_spec_tps_ > 0.0 && (ema_spec_tps_ < 1.02 * plain_tps);
            if (clamped_acc == 0 && (ema_accept_rate_ < 0.16 || slow_vs_plain)) {
                ++low_streak_;
                if (low_streak_ >= 3) {
                    cur_k_ = std::max(1, cur_k_ - 1);
                    low_streak_ = 0;
                }
            } else {
                low_streak_ = 0;
            }
            return;
        }

        if (cur_k_ == 1) {
            const bool probe_failed = in_probe_ && clamped_acc == 0;
            const bool slow_vs_plain = has_plain && step_tps > 0.0 && (ema_spec_tps_ < 0.98 * plain_tps) && (ema_accept_rate_ < 0.16);
            const bool cold_reject = !has_plain && clamped_acc == 0 && (ema_accept_rate_ < 0.16);
            if (probe_failed || slow_vs_plain || cold_reject) {
                ++low_streak_;
                if (probe_failed || low_streak_ >= 2) {
                    cur_k_ = 0;
                    pause_steps_remaining_ = std::min(kMaxPauseCooldown, kMinPauseCooldown << std::min(2, pause_backoff_level_));
                    pause_backoff_level_ = std::min(2, pause_backoff_level_ + 1);
                    low_streak_ = 0;
                    in_probe_ = false;
                }
            } else {
                low_streak_ = 0;
            }
        }
    }

    void observe_plain_step(double round_ms) {
        if (round_ms > 0.0 && std::isfinite(round_ms)) {
            ema_plain_ms_ = (ema_plain_ms_ > 0.0)
                ? ((1.0 - kEmaAlpha) * ema_plain_ms_ + kEmaAlpha * round_ms)
                : round_ms;
        }
        if (cur_k_ == 0 && max_k_ > 0) {
            if (pause_steps_remaining_ > 0) {
                --pause_steps_remaining_;
            }
            if (pause_steps_remaining_ <= 0) {
                cur_k_ = 1;
                in_probe_ = true;
                low_streak_ = 0;
                high_streak_ = 0;
            }
        }
    }

private:
    int max_k_ = kElasticMaxDraftK;
    int cur_k_ = kElasticMaxDraftK;
    double ema_accept_rate_ = 0.55;
    double ema_plain_ms_ = 0.0;
    double ema_spec_tps_ = 0.0;
    int pause_steps_remaining_ = 0;
    int pause_backoff_level_ = 0;
    int low_streak_ = 0;
    int high_streak_ = 0;
    bool in_probe_ = false;
};

struct HeterogeneousVerifySlotRequest {
    int32_t slot_id = 0;
    int32_t pos = 0;
    int desired_k = 0;
    int rem_tokens = 1;
    int ctx_rem = 0;
    bool grammar_constraining = false;
    bool mtp_ready = true;
};

struct HeterogeneousPackedVerifyPlan {
    int batch_size = 0;
    int total_rows = 0;
    bool any_speculating = false;
    std::vector<int> slot_k;
    std::vector<int32_t> slot_lens;
    std::vector<int32_t> slot_offsets;
    std::vector<int32_t> row_slots;
    std::vector<int32_t> row_positions;
};

inline HeterogeneousPackedVerifyPlan build_heterogeneous_packed_plan(
    const std::vector<HeterogeneousVerifySlotRequest>& reqs,
    int max_k_per_slot,
    int max_total_rows = kMaxPackedVerifyRows) {
    HeterogeneousPackedVerifyPlan plan{};
    const int B = static_cast<int>(reqs.size());
    if (B <= 0 || max_total_rows < B) return plan;

    plan.batch_size = B;
    plan.slot_k.assign(static_cast<size_t>(B), 0);
    plan.slot_lens.assign(static_cast<size_t>(B), 1);
    plan.slot_offsets.assign(static_cast<size_t>(B), 0);

    int total_rows = B;
    for (int b = 0; b < B; ++b) {
        const auto& r = reqs[static_cast<size_t>(b)];
        if (r.grammar_constraining || !r.mtp_ready || r.desired_k <= 0 || max_k_per_slot <= 0) {
            continue;
        }
        const int max_by_rem = std::max(0, r.rem_tokens - 1);
        const int max_by_ctx = std::max(0, r.ctx_rem);
        int k = std::min({r.desired_k, max_k_per_slot, max_by_rem, max_by_ctx});
        if (k < 0) k = 0;
        plan.slot_k[static_cast<size_t>(b)] = k;
        total_rows += k;
    }

    while (total_rows > max_total_rows) {
        int best_b = -1;
        int best_k = 0;
        for (int b = 0; b < B; ++b) {
            if (plan.slot_k[static_cast<size_t>(b)] > best_k) {
                best_k = plan.slot_k[static_cast<size_t>(b)];
                best_b = b;
            }
        }
        if (best_b < 0) break;
        --plan.slot_k[static_cast<size_t>(best_b)];
        --total_rows;
    }

    plan.total_rows = total_rows;
    plan.row_slots.reserve(static_cast<size_t>(total_rows));
    plan.row_positions.reserve(static_cast<size_t>(total_rows));
    int off = 0;
    for (int b = 0; b < B; ++b) {
        const int k = plan.slot_k[static_cast<size_t>(b)];
        const int L = k + 1;
        if (k > 0) plan.any_speculating = true;
        plan.slot_lens[static_cast<size_t>(b)] = L;
        plan.slot_offsets[static_cast<size_t>(b)] = off;
        for (int t = 0; t < L; ++t) {
            plan.row_slots.push_back(reqs[static_cast<size_t>(b)].slot_id);
            plan.row_positions.push_back(reqs[static_cast<size_t>(b)].pos + t);
        }
        off += L;
    }
    return plan;
}

}
