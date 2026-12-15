#pragma once
#include <algorithm>
#include <cstdint>
#include <span>

namespace ink {

// Zero-RAM Prompt-Lookup / N-gram drafting (--spec-ngram), backend-free: callers own the per-slot
// token history and one NgramGateState per slot.
inline constexpr int kNgramMaxOrder = 4;
inline constexpr int kNgramMinOrder = 2;
inline constexpr int kNgramMinHistory = 3;
inline constexpr int kNgramCooldownTokens = 16;
inline constexpr int kNgramProbeK = 2;
inline constexpr int kNgramMinGateSteps = 3;
inline constexpr float kNgramMinAcceptRate = 0.35f;

struct NgramGateState {
    int last_drafted = 0;
    int steps = 0;
    int cooldown = 0;
    bool probe_next = false;
    bool in_thinking = false;
    float accept_ema = 1.0f;
};

// think_id / think_end_id < 0 = that marker is not tracked.
inline void ngram_gate_track_think(NgramGateState& ng, int32_t tok, int32_t think_id, int32_t think_end_id) {
    if (think_id >= 0 && tok == think_id) ng.in_thinking = true;
    if (think_end_id >= 0 && tok == think_end_id) ng.in_thinking = false;
}

// Adaptive N-gram gating: during free-form reasoning prose (e.g. <think>) where acceptance
// drops below 35%, pause speculative drafting for 16 tokens then run a cheap k<=2 probe.
// Returns the draft budget for this step (0 = gated, no lookup; else k, or min(k, 2) on a probe).
inline int ngram_gate_budget(NgramGateState& ng, int32_t anchor_tok, int k, int32_t think_id, int32_t think_end_id) {
    ngram_gate_track_think(ng, anchor_tok, think_id, think_end_id);
    if (ng.in_thinking) {
        ng.last_drafted = 0;
        return 0;
    }
    if (ng.cooldown > 0) {
        --ng.cooldown;
        if (ng.cooldown == 0) ng.probe_next = true;
        ng.last_drafted = 0;
        return 0;
    }
    return ng.probe_next ? std::min(k, kNgramProbeK) : k;
}

// Search backward for the longest matching suffix (n = 4, 3, 2) ending with `anchor_tok` (the token at
// position hist.size(), not yet in `hist`); the most recent occurrence wins within one n.
// Hit: writes up to min(max_drafts, k) continuation tokens, pads out_drafts[avail..k) with hist.back() and
// returns avail. Miss (or k <= 0, max_drafts <= 0, null out_drafts): returns 0 and leaves out_drafts untouched.
inline int ngram_lookup(std::span<const int32_t> hist, int32_t anchor_tok, int max_drafts, int k, int32_t* out_drafts) {
    if (!out_drafts || k <= 0 || max_drafts <= 0) return 0;
    max_drafts = std::min(max_drafts, k);
    const int hlen = (int)hist.size();
    if (hlen < kNgramMinHistory) return 0;
    for (int n = kNgramMaxOrder; n >= kNgramMinOrder; --n) {
        if (hlen < n) continue;
        for (int start = hlen - n; start >= 0; --start) {
            if (start + n >= hlen) continue;
            if (hist[(size_t)(start + n - 1)] != anchor_tok) continue;
            bool ok = true;
            for (int m = 0; m < n - 1; ++m) {
                if (hist[(size_t)(start + m)] != hist[(size_t)(hlen - (n - 1) + m)]) { ok = false; break; }
            }
            if (ok) {
                int avail = std::min(max_drafts, hlen - (start + n));
                for (int j = 0; j < avail; ++j) out_drafts[j] = hist[(size_t)(start + n + j)];
                for (int j = avail; j < k; ++j) out_drafts[j] = hist[(size_t)(hlen - 1)];
                return avail;
            }
        }
    }
    return 0;
}

// One drafting step: gate (when `ng` is non-null) then lookup. Returns the number of drafts proposed
// (0..k) and records it in ng->last_drafted for ngram_gate_record_commit().
inline int ngram_draft(std::span<const int32_t> hist, int32_t anchor_tok, int k, int32_t* out_drafts,
                       NgramGateState* ng = nullptr, int32_t think_id = -1, int32_t think_end_id = -1) {
    if (k <= 0) return 0;
    int eff_k = k;
    if (ng) {
        eff_k = ngram_gate_budget(*ng, anchor_tok, k, think_id, think_end_id);
        if (eff_k <= 0) return 0;
    }
    const int avail = ngram_lookup(hist, anchor_tok, eff_k, k, out_drafts);
    if (ng) ng->last_drafted = avail;
    return avail;
}

// Acceptance accounting after a verify step that committed `n_tokens` (anchor + accepted drafts).
inline void ngram_gate_record_commit(NgramGateState& ng, int n_tokens) {
    if (ng.last_drafted <= 0) return;
    const int acc = std::clamp(n_tokens - 1, 0, ng.last_drafted);
    const float rate = static_cast<float>(acc) / static_cast<float>(ng.last_drafted);
    ng.last_drafted = 0;
    ng.steps += 1;
    if (ng.probe_next) {
        ng.probe_next = false;
        if (rate < kNgramMinAcceptRate) {
            ng.accept_ema = rate;
            ng.cooldown = kNgramCooldownTokens;
        } else {
            ng.accept_ema = std::max(0.5f, rate);
        }
        return;
    }
    ng.accept_ema = (ng.steps == 1) ? rate : (0.65f * ng.accept_ema + 0.35f * rate);
    if (ng.steps >= kNgramMinGateSteps && ng.accept_ema < kNgramMinAcceptRate) {
        ng.cooldown = kNgramCooldownTokens;
    }
}

} // namespace ink
