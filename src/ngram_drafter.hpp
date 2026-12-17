#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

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

enum class Qwen4SpecNgramBackend { Cuda, Metal, Rocm };

inline constexpr Qwen4SpecNgramBackend kQwen4SpecNgramBuildBackend =
#if defined(WARPGRID_METAL)
    Qwen4SpecNgramBackend::Metal;
#elif defined(WARPGRID_ROCM)
    Qwen4SpecNgramBackend::Rocm;
#else
    Qwen4SpecNgramBackend::Cuda;
#endif

// Startup warning for --spec-ngram on Qwen4 safetensors; nullptr where the backend drafts with it.
inline const char* qwen4_spec_ngram_warning(bool spec_ngram, Qwen4SpecNgramBackend backend) {
    if (!spec_ngram || backend != Qwen4SpecNgramBackend::Rocm) return nullptr;
    return "[warpgrid] warn: --spec-ngram is not wired for Qwen4 on ROCm (supported: GGUF, Qwen4 CUDA, "
           "Qwen4 Apple Metal); ignoring it\n";
}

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

// Per-slot token window + gate for engines whose forwards see tokens by position but whose commit
// call does not (the server's commit_dspark_context(count, start_pos, slot)). `toks` holds the tokens
// at positions [base, base + toks.size()); a forward at position p invalidates everything at or after p.
struct NgramSlotHistory {
    std::vector<int32_t> toks;
    int base = 0;
    int think_tracked_end = 0; // gate.in_thinking reflects the tokens in [base, think_tracked_end)
    NgramGateState gate;

    int end() const { return base + (int)toks.size(); }

    void reset() {
        toks.clear();
        base = 0;
        think_tracked_end = 0;
        gate = NgramGateState{};
    }

    // Cache hit: the slot holds the known tokens [0, n) without having forwarded them. Starts a fresh gate.
    void seed(const int32_t* tokens, int n) {
        reset();
        if (tokens && n > 0) toks.assign(tokens, tokens + n);
    }

    void truncate(int end_pos) {
        if (end_pos < base) {
            toks.clear();
            base = std::max(0, end_pos);
        } else if (end_pos < end()) {
            toks.resize((size_t)(end_pos - base));
        }
        if (think_tracked_end > end_pos || think_tracked_end < base) {
            gate.in_thinking = false;
            think_tracked_end = base;
        }
    }

    // Tokens forwarded at positions [pos, pos + n). A write that is not contiguous with the window
    // (cache restore, position below base) restarts it at `pos`.
    void record(const int32_t* tokens, int n, int pos) {
        if (!tokens || n <= 0 || pos < 0) return;
        if (pos < base || pos > end()) {
            toks.clear();
            base = pos;
            think_tracked_end = pos;
            gate.in_thinking = false;
        } else {
            truncate(pos);
        }
        toks.insert(toks.end(), tokens, tokens + n);
    }

    void sync_think(int upto, int32_t think_id, int32_t think_end_id) {
        upto = std::min(upto, end());
        for (int p = std::max(think_tracked_end, base); p < upto; ++p) {
            ngram_gate_track_think(gate, toks[(size_t)(p - base)], think_id, think_end_id);
        }
        think_tracked_end = std::max(think_tracked_end, upto);
    }

    // The slot now holds exactly the tokens below start_pos + n_tokens (prefill chunk, plain decode
    // step, or a verify step that kept the anchor plus the accepted drafts).
    void commit(int n_tokens, int start_pos, int32_t think_id, int32_t think_end_id) {
        const int end_pos = std::max(0, start_pos + n_tokens);
        truncate(end_pos);
        sync_think(end_pos, think_id, think_end_id);
        ngram_gate_record_commit(gate, n_tokens);
    }

    // Drafts for the anchor at `pos`. Returns 0 (out_drafts untouched) unless the window reaches pos.
    int draft(int32_t anchor_tok, int pos, int k, int32_t* out_drafts, int32_t think_id, int32_t think_end_id) {
        if (k <= 0 || !out_drafts || pos < 0) return 0;
        truncate(pos);
        if (end() != pos) {
            gate.last_drafted = 0;
            return 0;
        }
        sync_think(pos, think_id, think_end_id);
        return ngram_draft(toks, anchor_tok, k, out_drafts, &gate, think_id, think_end_id);
    }
};

} // namespace ink
