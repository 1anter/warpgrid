#pragma once
// SPEC-21: Zero-VRAM CPU N-gram / Suffix Speculative Drafter (100% Lossless)
//
// Maintains an O(1)-append, O(1)-rollback multi-order suffix hash index over each slot's
// prompt + generated token history (~1-2 MiB host RAM per slot, 0 B VRAM).
//
// On lookup, finds the longest recency-biased matching suffix of order n in [max_n .. min_n]
// (default n = 6, 5, 4, 3, 2) ending with `anchor_tok` at position `pos`, and proposes up to
// `eff_k` continuation tokens. Returns 0 on miss so the caller executes a normal T=1 decode
// step with zero speculative overhead.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

struct NgramDrafterStats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t gated_skips = 0;
    uint64_t drafted_tokens = 0;
    uint64_t accepted_tokens = 0;
    uint64_t verify_steps = 0;
    uint64_t order_hits[7] = {};  // indexed by match order 2..6
};

class NgramSuffixDrafter {
public:
    static constexpr uint32_t kHashBits = 16;
    static constexpr uint32_t kHashSize = 1u << kHashBits;  // 65,536 buckets (256 KiB per table)
    static constexpr uint32_t kHashMask = kHashSize - 1u;
    static constexpr int kMinOrder = 2;
    static constexpr int kMaxOrder = 6;
    static constexpr int kMaxChainWalk = 64;

    NgramSuffixDrafter() {
        head2_.assign(kHashSize, -1);
        head3_.assign(kHashSize, -1);
    }

    void reset() {
        tokens_.clear();
        prev2_.clear();
        prev3_.clear();
        think_transitions_.clear();
        std::fill(head2_.begin(), head2_.end(), -1);
        std::fill(head3_.begin(), head3_.end(), -1);
        reset_gate();
    }

    void reset_gate() {
        accept_ema_ = 0.65f;
        steps_ = 0;
        cooldown_ = 0;
        probe_next_ = false;
        in_thinking_ = false;
        last_drafted_ = 0;
    }

    void set_thinking_tokens(int32_t think_start_id, int32_t think_end_id) {
        think_start_id_ = think_start_id;
        think_end_id_ = think_end_id;
    }

    void set_vocab_size(int32_t vocab_size) {
        vocab_size_ = vocab_size;
    }

    // Minimum match order (2..6). Use 3 or 4 on CPU-offload GPUs where verify cost scales with unique experts.
    void set_min_order(int min_order) {
        min_order_base_ = std::clamp(min_order, kMinOrder, kMaxOrder);
    }

    size_t size() const { return tokens_.size(); }
    const std::vector<int32_t>& tokens() const { return tokens_; }
    const NgramDrafterStats& stats() const { return stats_; }
    void reset_stats() { stats_ = NgramDrafterStats{}; }

    // Truncate history to `new_len` tokens in O(old_len - new_len) time while keeping hash chains
    // and thinking-state delimiter stack exact.
    void truncate(size_t new_len) {
        if (new_len >= tokens_.size()) return;
        if (new_len == 0) {
            tokens_.clear();
            prev2_.clear();
            prev3_.clear();
            think_transitions_.clear();
            in_thinking_ = false;
            std::fill(head2_.begin(), head2_.end(), -1);
            std::fill(head3_.begin(), head3_.end(), -1);
            return;
        }
        for (size_t i = tokens_.size(); i > new_len; --i) {
            const size_t pos = i - 1;
            if (pos >= 1) {
                const uint32_t h2 = hash2(tokens_[pos - 1], tokens_[pos]);
                if (head2_[h2] == static_cast<int32_t>(pos)) {
                    head2_[h2] = prev2_[pos];
                }
            }
            if (pos >= 2) {
                const uint32_t h3 = hash3(tokens_[pos - 2], tokens_[pos - 1], tokens_[pos]);
                if (head3_[h3] == static_cast<int32_t>(pos)) {
                    head3_[h3] = prev3_[pos];
                }
            }
        }
        tokens_.resize(new_len);
        prev2_.resize(new_len);
        prev3_.resize(new_len);
        while (!think_transitions_.empty() && think_transitions_.back().first >= new_len) {
            think_transitions_.pop_back();
        }
        in_thinking_ = think_transitions_.empty() ? false : think_transitions_.back().second;
    }

    // Record `count` tokens starting at `start_pos`.
    // Handles fresh prefill, chunked prefill, in-place prefix reuse, and speculative rollback seamlessly.
    void observe(int start_pos, const int32_t* toks, int count) {
        if (!toks || count <= 0 || start_pos < 0) return;
        const size_t sp = static_cast<size_t>(start_pos);
        if (sp < tokens_.size()) {
            truncate(sp);
        } else if (sp > tokens_.size()) {
            // Discontinuous jump (e.g. caller skipped history); reset to avoid misaligned indices.
            reset();
            return;
        }
        const size_t needed = tokens_.size() + static_cast<size_t>(count);
        if (count > 16 && tokens_.capacity() < needed) {
            const size_t cap = std::max(tokens_.capacity() * 2, needed);
            tokens_.reserve(cap);
            prev2_.reserve(cap);
            prev3_.reserve(cap);
        }
        for (int i = 0; i < count; ++i) {
            const int32_t t = toks[i];
            const size_t pos = tokens_.size();
            if (think_start_id_ >= 0 && t == think_start_id_) {
                in_thinking_ = true;
                think_transitions_.emplace_back(pos, true);
            } else if (think_end_id_ >= 0 && t == think_end_id_) {
                in_thinking_ = false;
                think_transitions_.emplace_back(pos, false);
            }
            tokens_.push_back(t);
            if (pos >= 1) {
                const uint32_t h2 = hash2(tokens_[pos - 1], t);
                prev2_.push_back(head2_[h2]);
                head2_[h2] = static_cast<int32_t>(pos);
            } else {
                prev2_.push_back(-1);
            }
            if (pos >= 2) {
                const uint32_t h3 = hash3(tokens_[pos - 2], tokens_[pos - 1], t);
                prev3_.push_back(head3_[h3]);
                head3_[h3] = static_cast<int32_t>(pos);
            } else {
                prev3_.push_back(-1);
            }
        }
    }

    // Replace full history from a saved snapshot (e.g. prefix cache restore).
    void restore_history(const std::vector<int32_t>& snap_toks) {
        reset();
        if (!snap_toks.empty()) {
            observe(0, snap_toks.data(), static_cast<int>(snap_toks.size()));
            // Recompute thinking state from restored prefix
            if (think_start_id_ >= 0 || think_end_id_ >= 0) {
                for (int32_t t : snap_toks) {
                    if (think_start_id_ >= 0 && t == think_start_id_) in_thinking_ = true;
                    if (think_end_id_ >= 0 && t == think_end_id_) in_thinking_ = false;
                }
            }
        }
    }

    void sync_history(const std::vector<int32_t>& prompt, int cached_tokens = 0) {
        if (prompt.empty()) {
            reset();
            return;
        }
        const size_t prefix_len = (cached_tokens > 0)
            ? std::min<size_t>(static_cast<size_t>(cached_tokens), prompt.size())
            : 0u;
        if (prefix_len > 0 &&
            tokens_.size() >= prefix_len &&
            (tokens_.size() - prefix_len) < prefix_len &&
            std::memcmp(tokens_.data(), prompt.data(), prefix_len * sizeof(int32_t)) == 0) {
            if (tokens_.size() > prefix_len) {
                truncate(prefix_len);
            }
            reset_gate();
            in_thinking_ = think_transitions_.empty() ? false : think_transitions_.back().second;
            if (prefix_len < prompt.size()) {
                observe(static_cast<int>(prefix_len), prompt.data() + prefix_len,
                        static_cast<int>(prompt.size() - prefix_len));
            }
            return;
        }
        restore_history(prompt);
    }

    // Called after a verify or normal step commits `emitted` tokens starting at `start_pos`.
    // Truncates any rejected draft tail and updates the adaptive acceptance EMA gate.
    void on_commit(int start_pos, int emitted) {
        if (start_pos >= 0 && emitted >= 0) {
            const size_t committed_end = static_cast<size_t>(start_pos) + static_cast<size_t>(emitted);
            if (committed_end < tokens_.size()) {
                truncate(committed_end);
            }
            if (think_start_id_ >= 0 || think_end_id_ >= 0) {
                const size_t s_idx = static_cast<size_t>(start_pos);
                const size_t e_idx = std::min(committed_end, tokens_.size());
                for (size_t i = s_idx; i < e_idx; ++i) {
                    if (think_start_id_ >= 0 && tokens_[i] == think_start_id_) in_thinking_ = true;
                    if (think_end_id_ >= 0 && tokens_[i] == think_end_id_) in_thinking_ = false;
                }
            }
        }
        if (last_drafted_ <= 0) return;
        const int acc = std::clamp(emitted - 1, 0, last_drafted_);
        const float rate = static_cast<float>(acc) / static_cast<float>(last_drafted_);
        stats_.verify_steps += 1;
        stats_.drafted_tokens += static_cast<uint64_t>(last_drafted_);
        stats_.accepted_tokens += static_cast<uint64_t>(acc);
        last_drafted_ = 0;
        steps_ += 1;
        if (probe_next_) {
            probe_next_ = false;
            if (rate < 0.30f) {
                accept_ema_ = rate;
                cooldown_ = 12;
            } else {
                accept_ema_ = std::max(0.50f, rate);
            }
            return;
        }
        accept_ema_ = (steps_ == 1) ? rate : (0.65f * accept_ema_ + 0.35f * rate);
        if (steps_ >= 3 && accept_ema_ < 0.28f) {
            cooldown_ = 12;
        }
    }

    // Propose up to `max_k` lossless continuation tokens given `anchor_tok` at position `pos`.
    // Returns actual number of drafted tokens (0..max_k). Returns 0 on miss or gated skip.
    int try_draft(int32_t anchor_tok, int pos, int max_k, int32_t* out_drafts, bool allow_gate = true) {
        if (!out_drafts || max_k <= 0 || pos < 1) return 0;
        if (vocab_size_ > 0 && (anchor_tok < 0 || anchor_tok >= vocab_size_)) return 0;

        if (static_cast<size_t>(pos) < tokens_.size()) {
            truncate(static_cast<size_t>(pos));
        }
        const int hlen = static_cast<int>(tokens_.size());
        if (hlen != pos || hlen < 2) {
            last_drafted_ = 0;
            return 0;
        }

        stats_.lookups += 1;

        int eff_k = max_k;
        int min_order = min_order_base_;
        if (allow_gate) {
            if (think_start_id_ >= 0 && anchor_tok == think_start_id_) in_thinking_ = true;
            if (think_end_id_ >= 0 && anchor_tok == think_end_id_) in_thinking_ = false;
            if (in_thinking_) {
                // Inside <think> prose, only draft on high-confidence >=3-gram matches to avoid waste.
                min_order = std::max(min_order, 3);
                eff_k = std::min(eff_k, 4);
            }
            if (cooldown_ > 0) {
                --cooldown_;
                if (cooldown_ == 0) probe_next_ = true;
                last_drafted_ = 0;
                stats_.gated_skips += 1;
                return 0;
            }
            if (probe_next_) {
                eff_k = std::min(eff_k, 2);
                min_order = std::max(min_order, 3);
            }
        }

        // Find longest recency-biased suffix match ending with `anchor_tok`.
        // The suffix being matched is: [..., tokens_[hlen-2], tokens_[hlen-1], anchor_tok].
        // A match ending at index `end_idx` in `tokens_` means:
        //   tokens_[end_idx] == anchor_tok,
        //   tokens_[end_idx - 1] == tokens_[hlen - 1], ...,
        //   and continuation starts at `end_idx + 1 < hlen`.
        int best_order = 0;
        int best_end = -1;

        // Pass 1: 3-gram hash table covers all orders n = 3..kMaxOrder in O(chain) time.
        if (hlen >= 2) {
            const int32_t t_m2 = tokens_[static_cast<size_t>(hlen - 2)];
            const int32_t t_m1 = tokens_[static_cast<size_t>(hlen - 1)];
            const uint32_t h3 = hash3(t_m2, t_m1, anchor_tok);
            int cur = head3_[h3];
            int walked = 0;
            while (cur >= 2 && walked < kMaxChainWalk) {
                ++walked;
                if (cur + 1 < hlen &&
                    tokens_[static_cast<size_t>(cur)] == anchor_tok &&
                    tokens_[static_cast<size_t>(cur - 1)] == t_m1 &&
                    tokens_[static_cast<size_t>(cur - 2)] == t_m2) {
                    int order = 3;
                    while (order < kMaxOrder &&
                           cur - order >= 0 &&
                           hlen - order >= 0 &&
                           tokens_[static_cast<size_t>(cur - order)] == tokens_[static_cast<size_t>(hlen - order)]) {
                        ++order;
                    }
                    // Strictly prefer longer match; among equal order, first seen is most recent.
                    if (order > best_order) {
                        best_order = order;
                        best_end = cur;
                        if (best_order == kMaxOrder) break;
                    }
                }
                cur = prev3_[static_cast<size_t>(cur)];
            }
        }

        // Pass 2: 2-gram fallback if no >=3-gram matched and min_order <= 2.
        if (best_order < 3 && min_order <= 2) {
            const int32_t t_m1 = tokens_[static_cast<size_t>(hlen - 1)];
            const uint32_t h2 = hash2(t_m1, anchor_tok);
            int cur = head2_[h2];
            int walked = 0;
            while (cur >= 1 && walked < kMaxChainWalk) {
                ++walked;
                if (cur + 1 < hlen &&
                    tokens_[static_cast<size_t>(cur)] == anchor_tok &&
                    tokens_[static_cast<size_t>(cur - 1)] == t_m1) {
                    best_order = 2;
                    best_end = cur;
                    break;  // most recent 2-gram match
                }
                cur = prev2_[static_cast<size_t>(cur)];
            }
        }

        if (best_end < 0 || best_order < min_order) {
            last_drafted_ = 0;
            stats_.misses += 1;
            return 0;
        }

        // Scale draft horizon by match confidence (order):
        //   n >= 4: full eff_k (high-confidence verbatim copy / identifier / JSON / code block)
        //   n == 3: up to min(eff_k, 4) (or full eff_k when acceptance is strong)
        //   n == 2: conservative cap (2 when acceptance moderate, up to 3 when strong)
        int order_cap = eff_k;
        if (best_order == 2) {
            order_cap = (accept_ema_ >= 0.60f) ? std::min(eff_k, 3) : std::min(eff_k, 2);
        } else if (best_order == 3 && accept_ema_ < 0.55f) {
            order_cap = std::min(eff_k, 4);
        }

        const int avail = std::min(order_cap, hlen - (best_end + 1));
        if (avail <= 0) {
            last_drafted_ = 0;
            stats_.misses += 1;
            return 0;
        }

        for (int j = 0; j < avail; ++j) {
            const int32_t tok = tokens_[static_cast<size_t>(best_end + 1 + j)];
            if (vocab_size_ > 0 && (tok < 0 || tok >= vocab_size_)) {
                // Reject corrupted token id cleanly
                last_drafted_ = 0;
                stats_.misses += 1;
                return 0;
            }
            out_drafts[j] = tok;
        }

        stats_.hits += 1;
        if (best_order >= 2 && best_order <= 6) {
            stats_.order_hits[best_order] += 1;
        }
        last_drafted_ = avail;
        return avail;
    }

private:
    static inline uint32_t mix32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static inline uint32_t hash2(int32_t a, int32_t b) {
        uint32_t h = static_cast<uint32_t>(a) * 0x9e3779b1u ^
                     mix32(static_cast<uint32_t>(b) + 0x85ebca6bu);
        return mix32(h) & kHashMask;
    }

    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint32_t h = static_cast<uint32_t>(a) * 0x9e3779b1u ^
                     mix32(static_cast<uint32_t>(b) + 0x85ebca6bu) ^
                     mix32(static_cast<uint32_t>(c) * 0xc2b2ae35u);
        return mix32(h) & kHashMask;
    }

    std::vector<int32_t> tokens_;
    std::vector<int32_t> prev2_;
    std::vector<int32_t> prev3_;
    std::vector<int32_t> head2_;
    std::vector<int32_t> head3_;
    std::vector<std::pair<size_t, bool>> think_transitions_;

    int32_t vocab_size_ = 0;
    int32_t think_start_id_ = -1;
    int32_t think_end_id_ = -1;
    int min_order_base_ = kMinOrder;

    float accept_ema_ = 0.65f;
    int steps_ = 0;
    int cooldown_ = 0;
    bool probe_next_ = false;
    bool in_thinking_ = false;
    int last_drafted_ = 0;

    NgramDrafterStats stats_{};
};

}  // namespace ink
