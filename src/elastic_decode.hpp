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

enum class ElasticModelFamily : uint8_t {
    NemoChonk = 0,
    Qwen4,
    MuseGlimmer,
    Inkling2Mini,
    DeepSeekV41,
    Ergo,
    GenericGguf,
};

enum class ElasticDecodeMode : uint8_t {
    Off = 0,
    SoloAdaptive,
    BatchElastic,
    HeterogeneousPacked,
    Paused,
};

inline const char* elastic_model_family_name(ElasticModelFamily family) {
    switch (family) {
        case ElasticModelFamily::NemoChonk: return "nemochonk";
        case ElasticModelFamily::Qwen4: return "qwen4";
        case ElasticModelFamily::MuseGlimmer: return "muse_glimmer";
        case ElasticModelFamily::Inkling2Mini: return "inkling2_mini";
        case ElasticModelFamily::DeepSeekV41: return "deepseek_v41";
        case ElasticModelFamily::Ergo: return "ergo";
        case ElasticModelFamily::GenericGguf: return "generic_gguf";
    }
    return "generic_gguf";
}

inline const char* elastic_decode_mode_name(ElasticDecodeMode mode) {
    switch (mode) {
        case ElasticDecodeMode::Off: return "off";
        case ElasticDecodeMode::SoloAdaptive: return "solo_adaptive";
        case ElasticDecodeMode::BatchElastic: return "batch_elastic";
        case ElasticDecodeMode::HeterogeneousPacked: return "heterogeneous_packed";
        case ElasticDecodeMode::Paused: return "paused";
    }
    return "off";
}

struct ElasticDecodePolicy {
    int max_solo_k = kElasticMaxDraftK;
    int initial_solo_k = kElasticMaxDraftK;
    int max_batch_k_c2 = 3;
    int max_batch_k_c4 = 3;
    int max_batch_k_hi = 2;
    int max_batch_spec_b = 16;
    int max_total_verify_rows = kMaxPackedVerifyRows;
    bool allow_stochastic_batch = true;
    bool allow_pause_to_zero = true;
};

inline ElasticDecodePolicy elastic_policy_for(
    ElasticModelFamily family, bool is_dflash2, bool is_ngram = false) {
    ElasticDecodePolicy p{};
    switch (family) {
        case ElasticModelFamily::NemoChonk:
            if (is_dflash2) {
                p.max_solo_k = 15;
                p.initial_solo_k = 7;
                p.max_batch_k_c2 = 0;
                p.max_batch_k_c4 = 0;
                p.max_batch_k_hi = 0;
                p.max_batch_spec_b = 1;
                p.max_total_verify_rows = 512;
                p.allow_stochastic_batch = false;
                p.allow_pause_to_zero = false;
            } else if (is_ngram) {
                p.max_solo_k = 7;
                p.initial_solo_k = 5;
                p.max_batch_k_c2 = 0;
                p.max_batch_k_c4 = 0;
                p.max_batch_k_hi = 0;
                p.max_batch_spec_b = 1;
                p.max_total_verify_rows = kMaxPackedVerifyRows;
                p.allow_stochastic_batch = true;
                p.allow_pause_to_zero = true;
            } else {
                p.max_solo_k = kElasticMaxDraftK;
                p.initial_solo_k = kElasticMaxDraftK;
                p.max_batch_k_c2 = kElasticMaxDraftK;
                p.max_batch_k_c4 = kElasticMaxDraftK;
                p.max_batch_k_hi = kElasticMaxDraftK;
                p.max_batch_spec_b = 16;
                p.max_total_verify_rows = kMaxPackedVerifyRows;
                p.allow_stochastic_batch = true;
                p.allow_pause_to_zero = true;
            }
            return p;
        case ElasticModelFamily::Qwen4:
            if (is_dflash2) {
                p.max_solo_k = 15;
                p.initial_solo_k = 7;
                p.max_batch_k_c2 = 3;
                p.max_batch_k_c4 = 3;
                p.max_batch_k_hi = 2;
                p.max_batch_spec_b = 16;
                p.max_total_verify_rows = 512;
                p.allow_stochastic_batch = false;
                p.allow_pause_to_zero = false;
            } else {
                p.max_solo_k = 7;
                p.initial_solo_k = 5;
                p.max_batch_k_c2 = 3;
                p.max_batch_k_c4 = 2;
                p.max_batch_k_hi = 2;
                p.max_batch_spec_b = 16;
                p.max_total_verify_rows = kMaxPackedVerifyRows;
                p.allow_stochastic_batch = false;
                p.allow_pause_to_zero = true;
            }
            return p;
        case ElasticModelFamily::MuseGlimmer:
            if (is_dflash2) {
                p.max_solo_k = 15;
                p.initial_solo_k = 7;
                p.max_batch_k_c2 = 3;
                p.max_batch_k_c4 = 2;
                p.max_batch_k_hi = 1;
                p.max_batch_spec_b = 16;
                p.max_total_verify_rows = 512;
                p.allow_stochastic_batch = true;
                p.allow_pause_to_zero = false;
            } else {
                p.max_solo_k = 7;
                p.initial_solo_k = 5;
                p.max_batch_k_c2 = 3;
                p.max_batch_k_c4 = 2;
                p.max_batch_k_hi = 1;
                p.max_batch_spec_b = 16;
                p.max_total_verify_rows = kMaxPackedVerifyRows;
                p.allow_stochastic_batch = true;
                p.allow_pause_to_zero = true;
            }
            return p;
        case ElasticModelFamily::Inkling2Mini:
            p.max_solo_k = 15;
            p.initial_solo_k = 7;
            p.max_batch_k_c2 = 4;
            p.max_batch_k_c4 = 3;
            p.max_batch_k_hi = 2;
            p.max_batch_spec_b = 16;
            p.max_total_verify_rows = is_dflash2 ? 512 : kMaxPackedVerifyRows;
            p.allow_stochastic_batch = true;
            p.allow_pause_to_zero = !is_dflash2;
            return p;
        case ElasticModelFamily::DeepSeekV41:
            p.max_solo_k = 7;
            p.initial_solo_k = 5;
            p.max_batch_k_c2 = 3;
            p.max_batch_k_c4 = 3;
            p.max_batch_k_hi = 2;
            p.max_batch_spec_b = 16;
            p.max_total_verify_rows = kMaxPackedVerifyRows;
            p.allow_stochastic_batch = true;
            p.allow_pause_to_zero = !is_dflash2;
            return p;
        case ElasticModelFamily::Ergo:
            p.max_solo_k = 7;
            p.initial_solo_k = 5;
            p.max_batch_k_c2 = 0;
            p.max_batch_k_c4 = 0;
            p.max_batch_k_hi = 0;
            p.max_batch_spec_b = 1;
            p.max_total_verify_rows = kMaxPackedVerifyRows;
            p.allow_stochastic_batch = false;
            p.allow_pause_to_zero = true;
            return p;
        case ElasticModelFamily::GenericGguf:
            p.max_solo_k = 15;
            p.initial_solo_k = 5;
            p.max_batch_k_c2 = 3;
            p.max_batch_k_c4 = 2;
            p.max_batch_k_hi = 1;
            p.max_batch_spec_b = 16;
            p.max_total_verify_rows = kMaxPackedVerifyRows;
            p.allow_stochastic_batch = true;
            p.allow_pause_to_zero = true;
            return p;
    }
    return p;
}

inline int elastic_batch_draft_k(
    const ElasticDecodePolicy& policy,
    int batch_size,
    int requested_k,
    bool any_stochastic = false,
    int max_batch_tokens = 2048) {
    if (batch_size <= 0 || requested_k <= 0) return 0;
    if (batch_size == 1) {
        return std::min(requested_k, std::max(0, policy.max_solo_k));
    }
    if (batch_size > policy.max_batch_spec_b) return 0;
    if (any_stochastic && !policy.allow_stochastic_batch) return 0;
    const int conc_cap = (batch_size == 2) ? policy.max_batch_k_c2
                       : ((batch_size <= 4) ? policy.max_batch_k_c4 : policy.max_batch_k_hi);
    if (conc_cap <= 0) return 0;
    const int row_budget = std::min(std::max(1, max_batch_tokens), std::max(1, policy.max_total_verify_rows));
    const int max_k_by_rows = (row_budget / batch_size) - 1;
    if (max_k_by_rows <= 0) return 0;
    return std::min({requested_k, conc_cap, max_k_by_rows});
}

inline int elastic_batch_draft_k(
    ElasticModelFamily family,
    bool is_dflash2,
    int batch_size,
    int requested_k,
    bool any_stochastic = false,
    int max_batch_tokens = 2048,
    bool is_ngram = false) {
    return elastic_batch_draft_k(
        elastic_policy_for(family, is_dflash2, is_ngram),
        batch_size,
        requested_k,
        any_stochastic,
        max_batch_tokens);
}

struct ElasticWidthPlan {
    int width = 0;
    ElasticDecodeMode mode = ElasticDecodeMode::Off;
    bool resumed_solo = false;
};

class ElasticDecodeController {
public:
    static constexpr double kEmaAlpha = 0.25;
    static constexpr int kMinPauseCooldown = 8;
    static constexpr int kMaxPauseCooldown = 32;

    ElasticDecodeController() = default;

    ElasticDecodeController(int max_draft_k, const ElasticDecodePolicy& policy) {
        configure(max_draft_k, policy);
    }

    void configure(int max_draft_k, const ElasticDecodePolicy& policy) {
        policy_ = policy;
        max_k_ = std::min(std::max(0, max_draft_k), std::max(0, policy_.max_solo_k));
        const int init_k = std::min(max_k_, std::max(1, policy_.initial_solo_k));
        solo_k_ = (max_k_ > 0) ? init_k : 0;
        saved_solo_k_ = solo_k_;
        ema_accept_rate_ = 0.55;
        ema_plain_ms_ = 0.0;
        ema_spec_tps_ = 0.0;
        pause_steps_remaining_ = 0;
        pause_backoff_level_ = 0;
        low_streak_ = 0;
        high_streak_ = 0;
        in_probe_ = false;
        last_concurrency_ = 1;
        last_planned_k_ = 0;
        last_mode_ = ElasticDecodeMode::Off;
        configured_ = true;
    }

    bool configured() const { return configured_; }
    int max_k() const { return max_k_; }
    int current_solo_k() const { return solo_k_; }
    int last_planned_k() const { return last_planned_k_; }
    int last_concurrency() const { return last_concurrency_; }
    ElasticDecodeMode last_mode() const { return last_mode_; }
    int pause_steps_remaining() const { return pause_steps_remaining_; }
    double ema_accept_rate() const { return ema_accept_rate_; }
    double ema_plain_ms() const { return ema_plain_ms_; }
    double ema_spec_tps() const { return ema_spec_tps_; }
    bool is_paused() const { return solo_k_ == 0 && max_k_ > 0; }
    const ElasticDecodePolicy& policy() const { return policy_; }

    ElasticWidthPlan plan_width(
        int concurrency,
        int model_max_k,
        int rem_tokens,
        int ctx_rem,
        bool any_stochastic = false,
        int max_batch_tokens = 2048,
        bool heterogeneous = false) {
        ElasticWidthPlan out{};
        const int eff_max_k = std::min(max_k_, std::max(0, model_max_k));
        if (concurrency <= 0 || eff_max_k <= 0 || rem_tokens <= 0 || ctx_rem <= 0) {
            last_planned_k_ = 0;
            last_mode_ = ElasticDecodeMode::Off;
            return out;
        }

        const bool entering_wave = (last_concurrency_ <= 1 && concurrency > 1);
        const bool leaving_wave = (last_concurrency_ > 1 && concurrency == 1);
        if (entering_wave && solo_k_ > 0) {
            saved_solo_k_ = solo_k_;
        }
        if (leaving_wave && !is_paused() && saved_solo_k_ > 0) {
            solo_k_ = std::clamp(std::max(solo_k_, saved_solo_k_), 1, eff_max_k);
            out.resumed_solo = true;
        }
        last_concurrency_ = concurrency;

        if (is_paused()) {
            out.width = 0;
            out.mode = ElasticDecodeMode::Paused;
            last_planned_k_ = 0;
            last_mode_ = out.mode;
            return out;
        }

        if (concurrency == 1) {
            out.width = std::min({solo_k_, eff_max_k, rem_tokens, ctx_rem});
            out.mode = (out.width > 0) ? ElasticDecodeMode::SoloAdaptive : ElasticDecodeMode::Off;
            last_planned_k_ = out.width;
            last_mode_ = out.mode;
            return out;
        }

        const int batch_cap = elastic_batch_draft_k(
            policy_, concurrency, eff_max_k, any_stochastic, max_batch_tokens);
        out.width = std::min({solo_k_, batch_cap, rem_tokens, ctx_rem});
        if (out.width > 0) {
            out.mode = heterogeneous ? ElasticDecodeMode::HeterogeneousPacked : ElasticDecodeMode::BatchElastic;
        } else {
            out.mode = ElasticDecodeMode::Off;
        }
        last_planned_k_ = out.width;
        last_mode_ = out.mode;
        return out;
    }

    void observe_spec_round(int concurrency, int verify_k, int accepted, int emitted, double round_ms) {
        if (max_k_ <= 0 || verify_k <= 0) return;
        const int clamped_acc = std::clamp(accepted, 0, verify_k);
        const int clamped_emit = std::max(1, emitted);
        const double step_rate = static_cast<double>(clamped_acc) / static_cast<double>(verify_k);
        ema_accept_rate_ = (1.0 - kEmaAlpha) * ema_accept_rate_ + kEmaAlpha * step_rate;

        double step_tps = 0.0;
        if (round_ms > 0.0 && std::isfinite(round_ms)) {
            step_tps = static_cast<double>(clamped_emit) / round_ms;
            if (concurrency <= 1) {
                ema_spec_tps_ = (ema_spec_tps_ > 0.0)
                    ? ((1.0 - kEmaAlpha) * ema_spec_tps_ + kEmaAlpha * step_tps)
                    : step_tps;
            }
        }

        const bool has_plain = (concurrency <= 1 && ema_plain_ms_ > 0.0 && std::isfinite(ema_plain_ms_));
        const double plain_tps = has_plain ? (1.0 / ema_plain_ms_) : 0.0;

        if (clamped_acc >= 1 && (!has_plain || step_tps <= 0.0 || step_tps >= 1.02 * plain_tps)) {
            low_streak_ = 0;
            pause_backoff_level_ = 0;
            in_probe_ = false;
        }

        if ((clamped_acc == verify_k || clamped_acc >= 2) && solo_k_ < max_k_) {
            ++high_streak_;
            low_streak_ = 0;
            if (clamped_acc == verify_k || high_streak_ >= 2) {
                solo_k_ = std::min(max_k_, solo_k_ + 1);
                if (concurrency <= 1) saved_solo_k_ = std::max(saved_solo_k_, solo_k_);
                high_streak_ = 0;
            }
            return;
        }

        high_streak_ = 0;

        if (solo_k_ >= 2) {
            const bool slow_vs_plain = has_plain && ema_spec_tps_ > 0.0 && (ema_spec_tps_ < 1.02 * plain_tps);
            if (clamped_acc == 0 && (ema_accept_rate_ < 0.28 || slow_vs_plain)) {
                ++low_streak_;
                if (low_streak_ >= 2) {
                    solo_k_ = std::max(1, solo_k_ - 1);
                    if (concurrency <= 1) saved_solo_k_ = solo_k_;
                    low_streak_ = 0;
                }
            } else {
                low_streak_ = 0;
            }
            return;
        }

        if (solo_k_ == 1) {
            if (!policy_.allow_pause_to_zero) {
                low_streak_ = 0;
                return;
            }
            const bool probe_failed = in_probe_ && clamped_acc == 0;
            const bool slow_vs_plain = has_plain && step_tps > 0.0 && (ema_spec_tps_ < 0.98 * plain_tps) && (ema_accept_rate_ < 0.20);
            const bool cold_reject = !has_plain && clamped_acc == 0 && (ema_accept_rate_ < 0.20);
            if (probe_failed || slow_vs_plain || cold_reject) {
                ++low_streak_;
                if (probe_failed || low_streak_ >= 2) {
                    solo_k_ = 0;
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

    void observe_plain_step(int concurrency, double round_ms) {
        if (concurrency <= 1 && round_ms > 0.0 && std::isfinite(round_ms)) {
            ema_plain_ms_ = (ema_plain_ms_ > 0.0)
                ? ((1.0 - kEmaAlpha) * ema_plain_ms_ + kEmaAlpha * round_ms)
                : round_ms;
        }
        if (solo_k_ == 0 && max_k_ > 0) {
            if (pause_steps_remaining_ > 0) {
                --pause_steps_remaining_;
            }
            if (pause_steps_remaining_ <= 0) {
                solo_k_ = 1;
                in_probe_ = true;
                low_streak_ = 0;
                high_streak_ = 0;
            }
        }
    }

private:
    ElasticDecodePolicy policy_{};
    int max_k_ = kElasticMaxDraftK;
    int solo_k_ = kElasticMaxDraftK;
    int saved_solo_k_ = kElasticMaxDraftK;
    double ema_accept_rate_ = 0.55;
    double ema_plain_ms_ = 0.0;
    double ema_spec_tps_ = 0.0;
    int pause_steps_remaining_ = 0;
    int pause_backoff_level_ = 0;
    int low_streak_ = 0;
    int high_streak_ = 0;
    bool in_probe_ = false;
    int last_concurrency_ = 1;
    int last_planned_k_ = 0;
    ElasticDecodeMode last_mode_ = ElasticDecodeMode::Off;
    bool configured_ = false;
};

}
