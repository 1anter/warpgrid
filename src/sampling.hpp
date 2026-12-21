#pragma once
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {

inline constexpr float kDefaultTemperature = 0.6f;
inline constexpr float kDefaultTopP = 0.95f;
inline constexpr int kDefaultTopK = 0;
inline constexpr float kDefaultMinP = 0.0f;
inline constexpr float kDefaultDryMultiplier = 0.0f;
inline constexpr float kDefaultDryBase = 1.75f;
inline constexpr int kDefaultDryAllowedLength = 3;
inline constexpr int kDefaultDryPenaltyLastN = 1024;

struct SamplingParams {
    float temperature = kDefaultTemperature;
    float top_p = kDefaultTopP;
    int top_k = kDefaultTopK;
    float min_p = kDefaultMinP;
    uint32_t seed = 42;
    int thinking_budget = 0;
    float dry_multiplier = kDefaultDryMultiplier;
    float dry_base = kDefaultDryBase;
    int dry_allowed_length = kDefaultDryAllowedLength;
    int dry_penalty_last_n = kDefaultDryPenaltyLastN;
};

inline bool is_dry_sequence_breaker_piece(const std::string& piece) {
    for (char c : piece) {
        if (c == '\n' || c == ':' || c == '"' || c == '*' || c == '{' || c == '}' || c == ';') {
            return true;
        }
    }
    return false;
}

class DryRepetitionTracker {
    std::vector<int32_t> hist_;
    size_t head_ = 0;
    size_t count_ = 0;
    int non_breaker_run_ = 0;
    bool armed_ = false;

    int32_t hist_at(size_t idx) const {
        size_t cap = hist_.size();
        size_t start = (count_ == cap) ? head_ : 0;
        return hist_[(start + idx) % cap];
    }

    int32_t seq_at(size_t idx, size_t base_drop, const int32_t* extra, int extra_len) const {
        size_t abs_idx = idx + base_drop;
        if (abs_idx < count_) return hist_at(abs_idx);
        (void)extra_len;
        return extra[abs_idx - count_];
    }

public:
    float multiplier = 0.0f;
    float base = kDefaultDryBase;
    int allowed_length = kDefaultDryAllowedLength;
    int penalty_last_n = kDefaultDryPenaltyLastN;
    const uint8_t* breakers = nullptr;
    size_t breaker_size = 0;

    bool enabled() const {
        return multiplier > 0.0f && penalty_last_n > 0 && allowed_length > 0;
    }

    bool is_armed() const {
        return enabled() && armed_;
    }

    bool is_breaker(int32_t tok) const {
        return breakers != nullptr && tok >= 0 && static_cast<size_t>(tok) < breaker_size && breakers[tok] != 0;
    }

    void reset() {
        head_ = 0;
        count_ = 0;
        non_breaker_run_ = 0;
        armed_ = false;
    }

    void on_token(int32_t tok) {
        if (!enabled()) return;
        size_t cap = static_cast<size_t>(penalty_last_n);
        if (hist_.size() != cap) {
            hist_.assign(cap, 0);
            head_ = 0;
            count_ = 0;
            non_breaker_run_ = 0;
            armed_ = false;
        }
        hist_[head_] = tok;
        head_ = (head_ + 1) % cap;
        if (count_ < cap) ++count_;

        if (is_breaker(tok)) {
            non_breaker_run_ = 0;
            return;
        }
        ++non_breaker_run_;

        if (armed_) return;
        const size_t min_len = static_cast<size_t>(allowed_length);
        if (non_breaker_run_ < allowed_length || count_ <= min_len) return;

        for (size_t end_idx = count_ - 2; end_idx + 1 >= min_len; --end_idx) {
            if (hist_at(end_idx) == tok) {
                bool match = true;
                for (size_t k = 1; k < min_len; ++k) {
                    if (hist_at(end_idx - k) != hist_at(count_ - 1 - k)) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    armed_ = true;
                    return;
                }
            }
            if (end_idx == 0) break;
        }
    }

    int first_armed_prefix(const int32_t* extra_prefix, int extra_len) const {
        if (!enabled()) return -1;
        if (armed_) return 0;
        if (!extra_prefix || extra_len <= 0) return -1;
        const size_t cap = static_cast<size_t>(penalty_last_n);
        const size_t min_len = static_cast<size_t>(allowed_length);
        int run = non_breaker_run_;
        for (int i = 0; i < extra_len; ++i) {
            int32_t tok = extra_prefix[i];
            if (is_breaker(tok)) {
                run = 0;
                continue;
            }
            ++run;
            const size_t total = count_ + static_cast<size_t>(i + 1);
            const size_t n = std::min(total, cap);
            const size_t base_drop = total - n;
            if (run < allowed_length || n <= min_len) continue;
            for (size_t end_idx = n - 2; end_idx + 1 >= min_len; --end_idx) {
                if (seq_at(end_idx, base_drop, extra_prefix, i + 1) == tok) {
                    bool match = true;
                    for (size_t k = 1; k < min_len; ++k) {
                        if (seq_at(end_idx - k, base_drop, extra_prefix, i + 1) !=
                            seq_at(n - 1 - k, base_drop, extra_prefix, i + 1)) {
                            match = false;
                            break;
                        }
                    }
                    if (match) return i + 1;
                }
                if (end_idx == 0) break;
            }
        }
        return -1;
    }

    void compute_penalties(
        const int32_t* extra_prefix,
        int extra_len,
        std::vector<std::pair<int32_t, float>>& out,
        bool force_armed = false) const {
        out.clear();
        if (!enabled()) return;
        if (!extra_prefix || extra_len < 0) extra_len = 0;
        if (!armed_ && !force_armed) {
            if (first_armed_prefix(extra_prefix, extra_len) < 0) return;
        }
        const size_t total = count_ + static_cast<size_t>(extra_len);
        const size_t cap = static_cast<size_t>(penalty_last_n);
        const size_t n = std::min(total, cap);
        const size_t base_drop = total - n;
        const size_t min_len = static_cast<size_t>(allowed_length);
        if (n <= min_len) return;

        size_t rep_limit = 0;
        while (rep_limit < n && !is_breaker(seq_at(n - 1 - rep_limit, base_drop, extra_prefix, extra_len))) {
            ++rep_limit;
        }
        if (rep_limit < min_len) return;

        auto rev_at = [&](size_t k) -> int32_t {
            return seq_at(n - 1 - k, base_drop, extra_prefix, extra_len);
        };

        std::vector<size_t> z(n, 0);
        z[0] = n;
        size_t l = 0;
        size_t r = 0;
        const int max_exponent = (base > 1.000001f) ? static_cast<int>(88.7228391f / std::log(base)) : 0;

        for (size_t k = 1; k < n; ++k) {
            if (k < r) {
                z[k] = std::min(r - k, z[k - l]);
            }
            while (k + z[k] < n && rev_at(z[k]) == rev_at(k + z[k])) {
                ++z[k];
            }
            if (k + z[k] > r) {
                l = k;
                r = k + z[k];
            }
            size_t match_len = std::min(z[k], rep_limit);
            if (match_len >= min_len) {
                int32_t cand = rev_at(k - 1);
                if (!is_breaker(cand)) {
                    int repeat_exp = static_cast<int>(match_len - min_len);
                    float pen = multiplier;
                    if (base > 1.000001f) {
                        if (repeat_exp > max_exponent) repeat_exp = max_exponent;
                        pen = multiplier * std::pow(base, static_cast<float>(repeat_exp));
                    }
                    if (!std::isfinite(pen)) pen = 1e30f;
                    bool updated = false;
                    for (auto& kv : out) {
                        if (kv.first == cand) {
                            if (pen > kv.second) kv.second = pen;
                            updated = true;
                            break;
                        }
                    }
                    if (!updated) out.push_back({cand, pen});
                }
            }
        }
        if (out.size() > 1) {
            std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
        }
    }

    bool may_penalize_block(const int32_t* drafts, int num_draft) const {
        if (!enabled()) return false;
        if (num_draft < 0) num_draft = 0;
        int arm_at = first_armed_prefix(drafts, num_draft);
        if (arm_at < 0) return false;
        std::vector<std::pair<int32_t, float>> tmp;
        for (int i = arm_at; i <= num_draft; ++i) {
            compute_penalties(drafts, i, tmp, true);
            if (!tmp.empty()) return true;
        }
        return false;
    }
};

struct ThinkingBudgetTracker {
    int budget = 0;
    int32_t thinking_id = -1;
    int32_t end_message_id = -1;
    bool in_thinking = false;
    int thinking_tokens = 0;
    bool muse_mode = false;
    int32_t muse_start_id = -1;
    int32_t muse_message_id = -1;
    bool muse_in_header = false;
    std::string muse_hdr_buf;
    std::function<std::string(int32_t)> muse_decode;

    void configure(int32_t think_start, int32_t think_end, int32_t end_msg, bool starts_in_thinking) {
        muse_mode = false;
        muse_in_header = false;
        muse_hdr_buf.clear();
        muse_decode = nullptr;
        thinking_id = think_start;
        end_message_id = (think_end >= 0) ? think_end : end_msg;
        in_thinking = starts_in_thinking && (thinking_id >= 0) && (end_message_id >= 0);
        thinking_tokens = 0;
    }

    void configure_muse(int32_t start_id, int32_t msg_id, int32_t eom_id,
                        std::function<std::string(int32_t)> decode_fn,
                        bool starts_in_content = false) {
        muse_mode = (msg_id >= 0 && eom_id >= 0);
        muse_start_id = start_id;
        muse_message_id = msg_id;
        end_message_id = eom_id;
        thinking_id = msg_id;
        muse_in_header = muse_mode && !starts_in_content;
        muse_hdr_buf.clear();
        muse_decode = std::move(decode_fn);
        in_thinking = false;
        thinking_tokens = 0;
    }

    void on_token(int32_t tid) {
        if (budget <= 0) return;
        if (muse_mode) {
            if ((muse_start_id >= 0 && tid == muse_start_id) || tid == end_message_id) {
                in_thinking = false;
                muse_in_header = true;
                muse_hdr_buf.clear();
                return;
            }
            if (tid == muse_message_id) {
                in_thinking = (muse_hdr_buf.find("to=self") != std::string::npos);
                if (in_thinking) thinking_tokens = 0;
                muse_in_header = false;
                muse_hdr_buf.clear();
                return;
            }
            if (muse_in_header) {
                if (muse_decode) muse_hdr_buf += muse_decode(tid);
                return;
            }
            if (in_thinking) {
                ++thinking_tokens;
            }
            return;
        }
        if (thinking_id < 0 || end_message_id < 0) return;
        if (tid == thinking_id) {
            in_thinking = true;
            thinking_tokens = 0;
        } else if (tid == end_message_id) {
            in_thinking = false;
        } else if (in_thinking) {
            ++thinking_tokens;
        }
    }

    float end_message_bias() const {
        if (budget <= 0 || !in_thinking || thinking_tokens < budget) return 0.0f;
        int past = thinking_tokens - budget;
        return std::min(static_cast<float>(past + 1) * 0.5f, 30.0f);
    }

    bool may_trigger_within(int block_len) const {
        if (budget <= 0 || end_message_id < 0 || block_len <= 0) return false;
        if (in_thinking) return (thinking_tokens + block_len) > budget;
        return block_len > budget;
    }
};

struct SpecVerifyResult {
    int accepted = 0;
    int32_t next_token = 0;
};

struct DraftTokenDist {
    float probs[16];
    int32_t ids[16];
    int32_t count;
    float pre_conf;
};

static constexpr int kMaxDf2TreeNodes = 16;
static constexpr int kMaxMtpTreeNodes = 8;

struct DFlash2TreeResult {
    int32_t num_nodes = 0;
    int32_t token_id[kMaxDf2TreeNodes] = {};
    int32_t parent[kMaxDf2TreeNodes] = {};
    int32_t depth[kMaxDf2TreeNodes] = {};
    uint32_t ancestor_mask[kMaxDf2TreeNodes] = {};
    float node_score[kMaxDf2TreeNodes] = {};
    DraftTokenDist q_dist[kMaxDf2TreeNodes] = {};
};

struct SpecTreeVerifyResult {
    int accepted = 0;
    int32_t next_token = 0;
    int32_t accepted_tokens[kMaxDf2TreeNodes] = {};
    int32_t path_nodes[kMaxDf2TreeNodes] = {};
};

inline float compute_topk_pre_conf(const float* scores, int count, float best_score) {
    if (!scores || count <= 0) return 1.0f;
    float sum = 0.0f;
    for (int k = 0; k < count; ++k) {
        float diff = scores[k] - best_score;
        if (diff > 0.0f) diff = 0.0f;
        if (diff > -80.0f) sum += std::exp(diff);
    }
    if (!(sum > 0.0f)) return 1.0f;
    float p = 1.0f / sum;
    return (p < 0.0f) ? 0.0f : ((p > 1.0f) ? 1.0f : p);
}

struct DFlash2SelectParams {
    float inv_temp;
    float top_p;
    int32_t top_k;
    float softcap;
    float u[16];
    uint64_t keyed_seed;
    uint32_t keyed_base_pos;
    int32_t use_keyed_coupling;
    float min_p = 0.0f;
};

inline uint64_t mtp_splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void mtp_select_wor_from_topk(
    const float* top_vals,
    const int32_t* top_ids,
    int top_k_in,
    int want_n,
    float inv_temp,
    float top_p,
    int top_k_filter,
    float min_p,
    uint64_t seed,
    int32_t* out_toks,
    DraftTokenDist* out_q) {
    const int k_cap = std::min(16, std::max(0, top_k_in));
    if (k_cap == 0 || want_n <= 0) {
        if (out_q) {
            out_q->count = 0;
            out_q->pre_conf = 0.0f;
        }
        return;
    }
    int order[16];
    for (int i = 0; i < k_cap; ++i) order[i] = i;
    for (int i = 0; i < k_cap; ++i) {
        int best = i;
        for (int j = i + 1; j < k_cap; ++j) {
            const float vj = top_vals[order[j]];
            const float vb = top_vals[order[best]];
            if (vj > vb || (vj == vb && top_ids[order[j]] < top_ids[order[best]])) {
                best = j;
            }
        }
        int tmp = order[i];
        order[i] = order[best];
        order[best] = tmp;
    }

    if (!(inv_temp > 0.0f)) {
        for (int r = 0; r < want_n; ++r) {
            out_toks[r] = top_ids[order[std::min(r, k_cap - 1)]];
        }
        if (out_q) {
            out_q->count = 1;
            out_q->ids[0] = top_ids[order[0]];
            out_q->probs[0] = 1.0f;
            out_q->pre_conf = 1.0f;
        }
        return;
    }

    int eff_k = k_cap;
    if (top_k_filter > 0 && top_k_filter < eff_k) eff_k = top_k_filter;

    float probs[16] = {};
    int32_t ids[16] = {};
    const float max_v = top_vals[order[0]] * inv_temp;
    float sum = 0.0f;
    for (int i = 0; i < eff_k; ++i) {
        const float d = top_vals[order[i]] * inv_temp - max_v;
        const float p = (d > -80.0f) ? std::exp(d) : 0.0f;
        probs[i] = p;
        ids[i] = top_ids[order[i]];
        sum += p;
    }
    if (sum > 0.0f) {
        const float inv_s = 1.0f / sum;
        for (int i = 0; i < eff_k; ++i) probs[i] *= inv_s;
    } else {
        probs[0] = 1.0f;
        eff_k = 1;
    }

    int kept = eff_k;
    if (min_p > 0.0f) {
        const float thresh = probs[0] * min_p;
        int n_keep = 1;
        for (int i = 1; i < kept; ++i) {
            if (probs[i] >= thresh) n_keep = i + 1;
            else break;
        }
        kept = n_keep;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int n_keep = kept;
        for (int i = 0; i < kept; ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                n_keep = i + 1;
                break;
            }
        }
        kept = std::max(1, n_keep);
    }

    float norm_s = 0.0f;
    for (int i = 0; i < kept; ++i) norm_s += probs[i];
    if (norm_s > 0.0f) {
        const float inv_n = 1.0f / norm_s;
        for (int i = 0; i < kept; ++i) probs[i] *= inv_n;
    } else {
        probs[0] = 1.0f;
        kept = 1;
    }

    if (out_q) {
        out_q->count = kept;
        for (int i = 0; i < kept; ++i) {
            out_q->ids[i] = ids[i];
            out_q->probs[i] = probs[i];
        }
        out_q->pre_conf = probs[0];
    }

    bool used[16] = {};
    uint64_t rng_st = seed;
    for (int r = 0; r < want_n; ++r) {
        float rem_sum = 0.0f;
        for (int i = 0; i < kept; ++i) {
            if (!used[i]) rem_sum += probs[i];
        }
        int pick = -1;
        if (rem_sum > 0.0f) {
            const double u = static_cast<double>(mtp_splitmix64(rng_st) >> 11) * (1.0 / 9007199254740992.0);
            float target = static_cast<float>(u) * rem_sum;
            float acc = 0.0f;
            for (int i = 0; i < kept; ++i) {
                if (used[i]) continue;
                acc += probs[i];
                pick = i;
                if (acc >= target) break;
            }
        }
        if (pick >= 0) {
            used[pick] = true;
            out_toks[r] = ids[pick];
        } else {
            int32_t fallback = top_ids[order[0]];
            for (int i = 0; i < k_cap; ++i) {
                const int32_t cand = top_ids[order[i]];
                bool dup = false;
                for (int prev = 0; prev < r; ++prev) {
                    if (out_toks[prev] == cand) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    fallback = cand;
                    break;
                }
            }
            out_toks[r] = fallback;
        }
    }
}

inline std::vector<std::vector<std::pair<double, int32_t>>> draft_token_dists_to_vec(
    const DraftTokenDist* src, int num_draft) {
    std::vector<std::vector<std::pair<double, int32_t>>> out;
    if (!src || num_draft <= 0) return out;
    out.resize((size_t)num_draft);
    for (int i = 0; i < num_draft; ++i) {
        int cnt = std::min(16, std::max(0, src[i].count));
        out[(size_t)i].reserve((size_t)cnt);
        double s = 0.0;
        for (int k = 0; k < cnt; ++k) {
            double p = (double)src[i].probs[k];
            if (p > 0.0) {
                out[(size_t)i].push_back({p, src[i].ids[k]});
                s += p;
            }
        }
        if (s > 0.0) {
            double inv = 1.0 / s;
            for (auto& kv : out[(size_t)i]) kv.first *= inv;
        }
    }
    return out;
}

inline int32_t sample_draft_token_and_dist(
    const std::vector<std::pair<double, int32_t>>& dist,
    std::mt19937& rng,
    DraftTokenDist* out_q,
    float pre_conf = 0.5f) {
    if (dist.empty()) {
        if (out_q) {
            out_q->count = 0;
            out_q->pre_conf = pre_conf;
        }
        return 0;
    }
    std::vector<std::pair<double, int32_t>> top;
    top.reserve(std::min<size_t>(dist.size(), 16u));
    for (const auto& kv : dist) {
        if (kv.first > 0.0) top.push_back(kv);
    }
    if (top.empty()) {
        int32_t fallback_id = dist[0].second;
        if (out_q) {
            out_q->count = 1;
            out_q->probs[0] = 1.0f;
            out_q->ids[0] = fallback_id;
            out_q->pre_conf = pre_conf;
        }
        return fallback_id;
    }
    if (top.size() > 16u) {
        std::partial_sort(top.begin(), top.begin() + 16, top.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
        top.resize(16u);
    }
    double sum = 0.0;
    for (const auto& kv : top) sum += kv.first;
    if (sum > 0.0) {
        double inv = 1.0 / sum;
        for (auto& kv : top) kv.first *= inv;
    }
    if (out_q) {
        out_q->count = (int32_t)top.size();
        out_q->pre_conf = pre_conf;
        for (size_t k = 0; k < top.size(); ++k) {
            out_q->probs[k] = (float)top[k].first;
            out_q->ids[k] = top[k].second;
        }
    }
    // Sample from the exact float-rounded normalized distribution stored in DraftTokenDist
    // so the draft distribution q(x) passed to speculative_verify_from_shards matches 100%.
    double fsum = 0.0;
    for (size_t k = 0; k < top.size(); ++k) {
        double p = (double)(float)top[k].first;
        top[k].first = p;
        fsum += p;
    }
    if (fsum > 0.0) {
        double inv = 1.0 / fsum;
        for (auto& kv : top) kv.first *= inv;
    }
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    double u = udist(rng);
    double cum = 0.0;
    for (const auto& kv : top) {
        cum += kv.first;
        if (u < cum) return kv.second;
    }
    return top.back().second;
}

inline constexpr int kSampledVerifyMaxCand = 512;
inline constexpr int kSampledVerifyMaxRows = 512;
inline constexpr int kMaxDFlash2Slots = 64;

struct SampledRowSummary {
    float local_max;
    float local_sum;
    float u_bound;
    int32_t count;
};

struct SampledCand {
    float weight;
    int32_t id;
};

constexpr int kMaxGpuDryPerRow = 64;
constexpr int kMaxGpuDryTotal = kSampledVerifyMaxRows * 16;

struct SparseDryEntry {
    int32_t token_id;
    float penalty;
};

inline bool pack_sparse_dry_block(
    const DryRepetitionTracker* dry_tracker,
    const int32_t* drafts,
    int num_draft,
    int row_offset,
    int32_t* row_offsets,
    std::vector<SparseDryEntry>& entries,
    int max_per_row = kMaxGpuDryPerRow,
    int max_total = kMaxGpuDryTotal) {
    const size_t start_sz = entries.size();
    const int rows = std::max(0, num_draft) + 1;
    if (!row_offsets || row_offset < 0 || row_offset + rows > kSampledVerifyMaxRows) return false;
    if (dry_tracker == nullptr || !dry_tracker->enabled()) {
        for (int i = 0; i < rows; ++i) {
            row_offsets[row_offset + i] = static_cast<int32_t>(start_sz);
        }
        row_offsets[row_offset + rows] = static_cast<int32_t>(start_sz);
        return true;
    }
    const int arm_at = dry_tracker->first_armed_prefix(drafts, std::max(0, num_draft));
    if (arm_at < 0) {
        for (int i = 0; i < rows; ++i) {
            row_offsets[row_offset + i] = static_cast<int32_t>(start_sz);
        }
        row_offsets[row_offset + rows] = static_cast<int32_t>(start_sz);
        return true;
    }
    std::vector<std::pair<int32_t, float>> tmp;
    for (int i = 0; i < rows; ++i) {
        row_offsets[row_offset + i] = static_cast<int32_t>(entries.size());
        if (i < arm_at) continue;
        dry_tracker->compute_penalties(drafts, i, tmp, true);
        if (static_cast<int>(tmp.size()) > max_per_row ||
            static_cast<int>(entries.size() + tmp.size()) > max_total) {
            entries.resize(start_sz);
            for (int j = 0; j <= rows; ++j) {
                row_offsets[row_offset + j] = static_cast<int32_t>(start_sz);
            }
            return false;
        }
        for (const auto& kv : tmp) {
            entries.push_back({kv.first, kv.second});
        }
    }
    row_offsets[row_offset + rows] = static_cast<int32_t>(entries.size());
    return true;
}

struct SampledVerifyExtractArgs {
    float inv_temps[kSampledVerifyMaxRows];
    float top_ps[kSampledVerifyMaxRows];
    int32_t top_ks[kSampledVerifyMaxRows];
    int32_t bias_toks[kSampledVerifyMaxRows];
    float bias_vals[kSampledVerifyMaxRows];
};

struct GpuBlockVerifyParams {
    float temps[kMaxDFlash2Slots];
    float top_ps[kMaxDFlash2Slots];
    int32_t top_ks[kMaxDFlash2Slots];
    uint64_t seeds[kMaxDFlash2Slots];
    int32_t draft_stride;
    int32_t vocab_size;
};

inline void fill_verify_row_args(
    SampledVerifyExtractArgs& args,
    int row_offset,
    int num_draft,
    const int32_t* drafts,
    float temp,
    float top_p,
    const ThinkingBudgetTracker* think_tracker,
    int top_k = 0) {
    ThinkingBudgetTracker local_think = think_tracker ? *think_tracker : ThinkingBudgetTracker{};
    const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
    const float inv_t = (temp > 0.0f) ? (1.0f / temp) : 0.0f;
    for (int i = 0; i <= num_draft; ++i) {
        int r = row_offset + i;
        if (r >= kSampledVerifyMaxRows) break;
        args.inv_temps[r] = inv_t;
        args.top_ps[r] = top_p;
        args.top_ks[r] = top_k;
        float bval = use_think_bias ? local_think.end_message_bias() : 0.0f;
        args.bias_toks[r] = (bval > 0.0f) ? local_think.end_message_id : -1;
        args.bias_vals[r] = bval;
        if (use_think_bias && i < num_draft) {
            local_think.on_token(drafts[i]);
        }
    }
}

inline float clamp_finite_float(double v, float lo, float hi, float fallback) {
    if (!std::isfinite(v)) return fallback;
    float fv = static_cast<float>(v);
    if (fv < lo) return lo;
    if (fv > hi) return hi;
    return fv;
}

inline SamplingParams parse_sampling_params(
    const json::Value& req,
    float default_temp = kDefaultTemperature,
    float default_top_p = kDefaultTopP,
    int default_thinking_budget = 0,
    int default_top_k = kDefaultTopK,
    float default_min_p = kDefaultMinP,
    float default_dry_multiplier = kDefaultDryMultiplier,
    float default_dry_base = kDefaultDryBase,
    int default_dry_allowed_length = kDefaultDryAllowedLength,
    int default_dry_penalty_last_n = kDefaultDryPenaltyLastN) {
    SamplingParams p;
    p.temperature = clamp_finite_float(default_temp, 0.0f, 100.0f, kDefaultTemperature);
    p.top_p = clamp_finite_float(default_top_p, 0.0f, 1.0f, kDefaultTopP);
    p.top_k = std::max(0, default_top_k);
    p.min_p = clamp_finite_float(default_min_p, 0.0f, 1.0f, kDefaultMinP);
    p.thinking_budget = std::max(0, default_thinking_budget);
    p.dry_multiplier = clamp_finite_float(default_dry_multiplier, 0.0f, 100.0f, kDefaultDryMultiplier);
    p.dry_base = clamp_finite_float(default_dry_base, 1.0f, 10.0f, kDefaultDryBase);
    p.dry_allowed_length = std::min(64, std::max(1, default_dry_allowed_length));
    p.dry_penalty_last_n = std::min(8192, std::max(0, default_dry_penalty_last_n));
    if (req.contains("temperature") && req["temperature"].is_number()) {
        p.temperature = clamp_finite_float(req["temperature"].as_double(p.temperature), 0.0f, 100.0f, p.temperature);
    }
    if (req.contains("top_p") && req["top_p"].is_number()) {
        p.top_p = clamp_finite_float(req["top_p"].as_double(p.top_p), 0.0f, 1.0f, p.top_p);
    }
    if (req.contains("top_k") && req["top_k"].is_number()) {
        p.top_k = std::max(0, req["top_k"].as_int(p.top_k));
    }
    if (req.contains("min_p") && req["min_p"].is_number()) {
        p.min_p = clamp_finite_float(req["min_p"].as_double(p.min_p), 0.0f, 1.0f, p.min_p);
    }
    if (req.contains("seed") && req["seed"].is_number()) {
        p.seed = (uint32_t)req["seed"].as_i64(42);
    }
    if (req.contains("thinking_budget") && req["thinking_budget"].is_number()) {
        p.thinking_budget = std::max(0, req["thinking_budget"].as_int(p.thinking_budget));
    } else if (req.contains("thinking") && req["thinking"].is_object() &&
               req["thinking"].contains("budget_tokens") && req["thinking"]["budget_tokens"].is_number()) {
        p.thinking_budget = std::max(0, req["thinking"]["budget_tokens"].as_int(p.thinking_budget));
    }
    bool dry_multiplier_explicit = false;
    if (req.contains("dry_multiplier") && req["dry_multiplier"].is_number()) {
        p.dry_multiplier = clamp_finite_float(req["dry_multiplier"].as_double(p.dry_multiplier), 0.0f, 100.0f, p.dry_multiplier);
        dry_multiplier_explicit = true;
    }
    if (req.contains("dry_base") && req["dry_base"].is_number()) {
        p.dry_base = clamp_finite_float(req["dry_base"].as_double(p.dry_base), 1.0f, 10.0f, p.dry_base);
    }
    if (req.contains("dry_allowed_length") && req["dry_allowed_length"].is_number()) {
        p.dry_allowed_length = std::min(64, std::max(1, req["dry_allowed_length"].as_int(p.dry_allowed_length)));
    }
    if (req.contains("dry_penalty_last_n") && req["dry_penalty_last_n"].is_number()) {
        p.dry_penalty_last_n = std::min(8192, std::max(0, req["dry_penalty_last_n"].as_int(p.dry_penalty_last_n)));
    }
    // Greedy decoding (temperature == 0.0) must remain exact argmax unless the
    // caller explicitly opted into DRY on this request.
    if (p.temperature <= 0.0f && !dry_multiplier_explicit) {
        p.dry_multiplier = 0.0f;
    }
    return p;
}

// Compute the effective thinking budget when reserving tokens for the final answer
// inside the clamped completion window (prevents long reasoning chains from exhausting
// max_seq_len / max_tokens and returning empty content).
inline int compute_effective_thinking_budget(int requested_budget, int clamped_max_tokens,
                                             int reserve_answer_tokens) {
    const int req = std::max(0, requested_budget);
    if (reserve_answer_tokens <= 0 || clamped_max_tokens <= 0) return req;
    const int cap = (clamped_max_tokens > reserve_answer_tokens)
                        ? (clamped_max_tokens - reserve_answer_tokens)
                        : std::max(1, clamped_max_tokens / 4);
    return (req > 0) ? std::min(req, cap) : cap;
}

inline int parse_reserve_answer_tokens(const json::Value& req, int default_reserve = 0) {
    int reserve = std::max(0, default_reserve);
    if (req.contains("reserve_answer_tokens") && req["reserve_answer_tokens"].is_number()) {
        reserve = std::max(0, req["reserve_answer_tokens"].as_int(reserve));
    }
    return reserve;
}

inline bool can_use_speculative_slot(
    bool dspark_ready, int draft_k, int slot_id, int max_dspark_slots, bool cancelled, float) {
    return !cancelled && dspark_ready && draft_k > 0 && slot_id >= 0 && slot_id < max_dspark_slots;
}

inline int32_t argmax_token(const float* logits, int vocab_size) {
    if (vocab_size <= 0 || !logits) return 0;
    int32_t best = 0;
    float bv = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > bv) {
            bv = logits[i];
            best = i;
        }
    }
    return best;
}

inline float apply_softcap_scalar(float v, float softcap, float inv_cap) {
    if (v == -std::numeric_limits<float>::infinity()) return v;
    return (softcap > 0.0f) ? (std::tanh(v * inv_cap) * softcap) : v;
}

inline std::vector<std::pair<double, int32_t>> build_filtered_distribution(
    const float* logits, int vocab_size, float temp, float top_p, float softcap = 0.0f,
    int32_t bias_tok = -1, float bias_val = 0.0f, int top_k = 0,
    float min_p = 0.0f,
    const std::vector<std::pair<int32_t, float>>* dry_penalties = nullptr) {
    std::vector<std::pair<double, int32_t>> probs;
    if (vocab_size <= 0 || !logits) return probs;
    const bool has_bias = (bias_tok >= 0 && bias_tok < vocab_size && bias_val != 0.0f);
    const bool has_dry = (dry_penalties != nullptr && !dry_penalties->empty());
    std::vector<std::pair<int32_t, float>> sorted_dry;
    const std::pair<int32_t, float>* dp = nullptr;
    size_t dp_n = 0;
    if (has_dry) {
        bool strict_sorted = true;
        for (size_t k = 1; k < dry_penalties->size(); ++k) {
            if ((*dry_penalties)[k].first <= (*dry_penalties)[k - 1].first) {
                strict_sorted = false;
                break;
            }
        }
        if (strict_sorted) {
            dp = dry_penalties->data();
            dp_n = dry_penalties->size();
        } else {
            sorted_dry = *dry_penalties;
            std::sort(sorted_dry.begin(), sorted_dry.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first < b.first;
                return a.second > b.second;
            });
            size_t w = 0;
            for (size_t k = 0; k < sorted_dry.size(); ++k) {
                if (w == 0 || sorted_dry[k].first != sorted_dry[w - 1].first) {
                    sorted_dry[w++] = sorted_dry[k];
                }
            }
            sorted_dry.resize(w);
            dp = sorted_dry.data();
            dp_n = sorted_dry.size();
        }
    }
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    if (temp <= 0.0f) {
        if (!has_bias && !has_dry) {
            probs.push_back({1.0, argmax_token(logits, vocab_size)});
            return probs;
        }
        size_t dp_idx = 0;
        while (dp_idx < dp_n && dp[dp_idx].first < 0) ++dp_idx;
        int32_t best = 0;
        float bv = -1e38f;
        for (int i = 0; i < vocab_size; ++i) {
            float v = apply_softcap_scalar(logits[i], softcap, inv_cap);
            if (has_bias && i == bias_tok) v += bias_val;
            if (dp_idx < dp_n && dp[dp_idx].first == i) {
                v -= dp[dp_idx].second;
                ++dp_idx;
            }
            if (i == 0 || v > bv) {
                bv = v;
                best = i;
            }
        }
        probs.push_back({1.0, best});
        return probs;
    }

    const float inv_t = 1.0f / temp;
    float max_l = 0.0f;
    if (!has_dry) {
        float max_raw = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > max_raw) max_raw = logits[i];
        }
        max_l = apply_softcap_scalar(max_raw, softcap, inv_cap);
        if (has_bias) {
            float biased = apply_softcap_scalar(logits[bias_tok], softcap, inv_cap) + bias_val;
            if (biased > max_l) max_l = biased;
        }
    } else {
        size_t dp_idx = 0;
        while (dp_idx < dp_n && dp[dp_idx].first < 0) ++dp_idx;
        for (int i = 0; i < vocab_size; ++i) {
            float v = apply_softcap_scalar(logits[i], softcap, inv_cap);
            if (has_bias && i == bias_tok) v += bias_val;
            if (dp_idx < dp_n && dp[dp_idx].first == i) {
                v -= dp[dp_idx].second;
                ++dp_idx;
            }
            if (i == 0 || v > max_l) max_l = v;
        }
    }

    const double prune_eps = (vocab_size > 1024 && top_k <= 0 && min_p <= 0.0f) ? 1e-9 : 0.0;
    const bool use_min_p_floor = (min_p > 0.0f) && !(has_bias && bias_val < 0.0f);
    const float min_p_logit_floor = use_min_p_floor
        ? (max_l + temp * (static_cast<float>(std::log(std::min(1.0, static_cast<double>(min_p)))) - 1e-4f))
        : -std::numeric_limits<float>::infinity();
    probs.reserve(vocab_size > 1024 ? 1024 : (size_t)vocab_size);
    double sum = 0.0;
    size_t dp_idx = 0;
    while (dp_idx < dp_n && dp[dp_idx].first < 0) ++dp_idx;
    for (int i = 0; i < vocab_size; ++i) {
        float v = apply_softcap_scalar(logits[i], softcap, inv_cap);
        if (has_bias && i == bias_tok) v += bias_val;
        if (dp_idx < dp_n && dp[dp_idx].first == i) {
            v -= dp[dp_idx].second;
            ++dp_idx;
        }
        if (use_min_p_floor && v < min_p_logit_floor) continue;
        double w = std::exp((double)(v - max_l) * (double)inv_t);
        sum += w;
        if (w > prune_eps) {
            probs.push_back({w, i});
        }
    }
    if (probs.empty() || sum <= 0.0) {
        probs.clear();
        probs.push_back({1.0, argmax_token(logits, vocab_size)});
        return probs;
    }

    auto cmp_desc = [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    bool sorted = false;
    if (top_k > 0 && top_k < (int)probs.size()) {
        std::partial_sort(probs.begin(), probs.begin() + top_k, probs.end(), cmp_desc);
        probs.resize((size_t)top_k);
        sorted = true;
        sum = 0.0;
        for (const auto& kv : probs) sum += kv.first;
    }

    if (min_p > 0.0f) {
        const double clamped_min_p = std::min(1.0, static_cast<double>(min_p));
        double max_w = 0.0;
        size_t best_idx = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (i == 0 || probs[i].first > max_w ||
                (probs[i].first == max_w && probs[i].second < probs[best_idx].second)) {
                max_w = probs[i].first;
                best_idx = i;
            }
        }
        auto best_pair = probs[best_idx];
        const double thresh = clamped_min_p * max_w;
        size_t write = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (probs[i].first >= thresh) {
                probs[write++] = probs[i];
            }
        }
        if (write == 0) {
            probs[0] = best_pair;
            write = 1;
        }
        probs.resize(write);
        sum = 0.0;
        for (const auto& kv : probs) sum += kv.first;
    }

    if (top_p < 1.0f) {
        if (!sorted) {
            std::sort(probs.begin(), probs.end(), cmp_desc);
        }
        size_t cut = 1;
        if (top_p > 0.0f) {
            double cum = 0.0;
            cut = probs.size();
            for (size_t i = 0; i < probs.size(); ++i) {
                cum += probs[i].first / sum;
                if (cum >= (double)top_p) {
                    cut = i + 1;
                    break;
                }
            }
        }
        probs.resize(cut);
        sum = 0.0;
        for (const auto& kv : probs) sum += kv.first;
    }

    const double inv_sum = 1.0 / sum;
    for (auto& kv : probs) kv.first *= inv_sum;
    return probs;
}

inline int32_t sample_from_distribution(
    const std::vector<std::pair<double, int32_t>>& dist, std::mt19937& rng) {
    if (dist.empty()) return 0;
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    double r = udist(rng);
    double acc = 0.0;
    for (const auto& kv : dist) {
        acc += kv.first;
        if (r < acc) return kv.second;
    }
    return dist.back().second;
}

inline int32_t sample_token(
    const float* logits, int vocab_size, float temp, float top_p, std::mt19937& rng,
    float softcap = 0.0f, int32_t bias_tok = -1, float bias_val = 0.0f, int top_k = 0,
    float min_p = 0.0f,
    const std::vector<std::pair<int32_t, float>>* dry_penalties = nullptr) {
    const bool has_dry = (dry_penalties != nullptr && !dry_penalties->empty());
    if (temp <= 0.0f && !has_dry && !(bias_tok >= 0 && bias_tok < vocab_size && bias_val != 0.0f)) {
        return argmax_token(logits, vocab_size);
    }
    auto dist = build_filtered_distribution(
        logits, vocab_size, temp, top_p, softcap, bias_tok, bias_val, top_k, min_p, dry_penalties);
    return sample_from_distribution(dist, rng);
}

inline int32_t sample_token(
    const std::vector<float>& logits, float temp, float top_p, std::mt19937& rng,
    float softcap = 0.0f, int32_t bias_tok = -1, float bias_val = 0.0f, int top_k = 0,
    float min_p = 0.0f,
    const std::vector<std::pair<int32_t, float>>* dry_penalties = nullptr) {
    return sample_token(logits.data(), (int)logits.size(), temp, top_p, rng,
                        softcap, bias_tok, bias_val, top_k, min_p, dry_penalties);
}

inline double lookup_prob(const std::vector<std::pair<double, int32_t>>& dist, int32_t tid) {
    for (const auto& kv : dist) {
        if (kv.second == tid) return kv.first;
    }
    return 0.0;
}

inline bool speculative_accept_or_resample(
    const std::vector<std::pair<double, int32_t>>& p,
    int32_t draft_tok,
    const std::vector<std::pair<double, int32_t>>* q,
    std::mt19937& rng,
    int32_t& out_token) {
    const double p_x = lookup_prob(p, draft_tok);
    double alpha = 0.0;
    if (!q) {
        alpha = std::min(1.0, std::max(0.0, p_x));
    } else {
        const double q_x = lookup_prob(*q, draft_tok);
        alpha = (q_x > 0.0) ? std::min(1.0, std::max(0.0, p_x / q_x)) : 0.0;
    }

    std::uniform_real_distribution<double> udist(0.0, 1.0);
    if (udist(rng) < alpha) {
        out_token = draft_tok;
        return true;
    }

    std::vector<std::pair<double, int32_t>> residual;
    residual.reserve(p.size());
    double res_sum = 0.0;
    if (!q) {
        for (const auto& kv : p) {
            if (kv.second != draft_tok && kv.first > 0.0) {
                residual.push_back(kv);
                res_sum += kv.first;
            }
        }
    } else {
        for (const auto& kv : p) {
            double w = kv.first - lookup_prob(*q, kv.second);
            if (w > 0.0) {
                residual.push_back({w, kv.second});
                res_sum += w;
            }
        }
    }

    if (res_sum <= 0.0) {
        out_token = draft_tok;
        return false;
    }
    const double inv_sum = 1.0 / res_sum;
    for (auto& kv : residual) kv.first *= inv_sum;
    out_token = sample_from_distribution(residual, rng);
    return false;
}

inline SpecVerifyResult speculative_block_verify_distributions(
    const std::vector<std::vector<std::pair<double, int32_t>>>& target_dists,
    const std::vector<std::vector<std::pair<double, int32_t>>>& draft_dists,
    const int32_t* drafts,
    int num_draft,
    std::mt19937& rng) {
    SpecVerifyResult res{};
    if (num_draft <= 0) {
        res.accepted = 0;
        res.next_token = target_dists.empty() ? 0 : sample_from_distribution(target_dists[0], rng);
        return res;
    }

    std::vector<double> c((size_t)num_draft + 1, 0.0);
    c[0] = 1.0;
    for (int i = 0; i < num_draft; ++i) {
        if (c[(size_t)i] <= 0.0) {
            c[(size_t)i + 1] = 0.0;
            continue;
        }
        double p_x = lookup_prob(target_dists[(size_t)i], drafts[i]);
        double q_x = lookup_prob(draft_dists[(size_t)i], drafts[i]);
        c[(size_t)i + 1] = (q_x > 0.0 && p_x > 0.0) ? std::min(1.0, c[(size_t)i] * (p_x / q_x)) : 0.0;
    }

    std::uniform_real_distribution<double> udist(0.0, 1.0);
    if (udist(rng) < c[(size_t)num_draft]) {
        res.accepted = num_draft;
        res.next_token = sample_from_distribution(target_dists[(size_t)num_draft], rng);
        return res;
    }

    std::vector<std::pair<double, int32_t>> residual;
    for (int j = num_draft - 1; j >= 1; --j) {
        double cj = c[(size_t)j];
        if (cj <= 0.0) continue;
        const auto& p_next = target_dists[(size_t)j];
        const auto& q_next = draft_dists[(size_t)j];
        double d_j = 0.0;
        for (const auto& kv : q_next) {
            double diff = kv.first - cj * lookup_prob(p_next, kv.second);
            if (diff > 0.0) d_j += diff;
        }
        residual.clear();
        residual.reserve(p_next.size());
        double t_j = 0.0;
        for (const auto& kv : p_next) {
            double w = cj * kv.first - lookup_prob(q_next, kv.second);
            if (w > 0.0) {
                residual.push_back({w, kv.second});
                t_j += w;
            }
        }
        if (d_j > 0.0 && t_j > 0.0) {
            double alpha_j = std::min(1.0, t_j / d_j);
            if (udist(rng) < alpha_j) {
                double inv_t = 1.0 / t_j;
                for (auto& kv : residual) kv.first *= inv_t;
                res.accepted = j;
                res.next_token = sample_from_distribution(residual, rng);
                while (res.accepted < num_draft && res.next_token == drafts[res.accepted]) {
                    ++res.accepted;
                    res.next_token = sample_from_distribution(target_dists[(size_t)res.accepted], rng);
                }
                return res;
            }
        }
    }

    const auto& p0 = target_dists[0];
    const auto& q0 = draft_dists[0];
    residual.clear();
    residual.reserve(p0.size());
    double res_sum = 0.0;
    for (const auto& kv : p0) {
        double w = kv.first - lookup_prob(q0, kv.second);
        if (w > 0.0) {
            residual.push_back({w, kv.second});
            res_sum += w;
        }
    }
    res.accepted = 0;
    if (res_sum > 0.0) {
        double inv_s = 1.0 / res_sum;
        for (auto& kv : residual) kv.first *= inv_s;
        res.next_token = sample_from_distribution(residual, rng);
    } else {
        res.next_token = sample_from_distribution(p0, rng);
    }
    while (res.accepted < num_draft && res.next_token == drafts[res.accepted]) {
        ++res.accepted;
        res.next_token = sample_from_distribution(target_dists[(size_t)res.accepted], rng);
    }
    return res;
}

inline uint64_t keyed_noise_hash(uint64_t seed, uint32_t pos, uint32_t token_id) {
    uint64_t x = seed ^ (static_cast<uint64_t>(pos) * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double keyed_uniform01(uint64_t seed, uint32_t pos, uint32_t token_id) {
    uint64_t h = keyed_noise_hash(seed, pos, token_id);
    return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

inline double keyed_gumbel_score(double log_prob, uint64_t seed, uint32_t pos, uint32_t token_id) {
    double u = keyed_uniform01(seed, pos, token_id);
    return log_prob - std::log(-std::log(u));
}

inline int32_t sample_keyed_gumbel_from_dist(
    const std::vector<std::pair<double, int32_t>>& dist,
    uint64_t seed,
    uint32_t pos) {
    if (dist.empty()) return 0;
    double best_score = -1e300;
    int32_t best_id = dist[0].second;
    bool found = false;
    for (const auto& kv : dist) {
        if (kv.first <= 0.0) continue;
        double sc = keyed_gumbel_score(std::log(kv.first), seed, pos, static_cast<uint32_t>(kv.second));
        if (!found || sc > best_score || (sc == best_score && kv.second < best_id)) {
            best_score = sc;
            best_id = kv.second;
            found = true;
        }
    }
    return best_id;
}

inline SpecVerifyResult speculative_verify_keyed_coupling(
    const std::vector<std::vector<std::pair<double, int32_t>>>& target_dists,
    const int32_t* drafts,
    int num_draft,
    uint64_t seed,
    uint32_t base_pos) {
    SpecVerifyResult res{};
    for (int i = 0; i < num_draft; ++i) {
        int32_t tok = sample_keyed_gumbel_from_dist(target_dists[(size_t)i], seed, base_pos + (uint32_t)i);
        if (tok == drafts[i]) {
            ++res.accepted;
        } else {
            res.next_token = tok;
            return res;
        }
    }
    res.next_token = sample_keyed_gumbel_from_dist(
        target_dists[(size_t)num_draft], seed, base_pos + (uint32_t)num_draft);
    return res;
}

inline std::vector<std::pair<double, int32_t>> build_compressed_full_vocab_dist(
    const std::vector<std::pair<double, int32_t>>& cand_probs,
    double outside_mass,
    int32_t outside_token) {
    std::vector<std::pair<double, int32_t>> out;
    out.reserve(cand_probs.size() + 1);
    double sum = 0.0;
    for (const auto& kv : cand_probs) {
        if (kv.first > 0.0) {
            out.push_back(kv);
            sum += kv.first;
        }
    }
    if (outside_mass > 0.0 && outside_token >= 0) {
        out.push_back({outside_mass, outside_token});
        sum += outside_mass;
    }
    if (sum > 0.0) {
        double inv_s = 1.0 / sum;
        for (auto& kv : out) kv.first *= inv_s;
    }
    return out;
}

inline SpecVerifyResult speculative_verify_sequence(
    const float* target_logits,
    int num_draft,
    int vocab_size,
    const int32_t* drafts,
    float temp,
    float top_p,
    std::mt19937& rng,
    float softcap = 0.0f,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
    const ThinkingBudgetTracker* think_tracker = nullptr,
    int top_k = 0,
    float min_p = 0.0f,
    const DryRepetitionTracker* dry_tracker = nullptr) {
    SpecVerifyResult res;
    ThinkingBudgetTracker local_think = think_tracker ? *think_tracker : ThinkingBudgetTracker{};
    const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
    const int dry_arm_at = (dry_tracker != nullptr) ? dry_tracker->first_armed_prefix(drafts, num_draft) : -1;
    const bool use_dry = (dry_arm_at >= 0);

    if (temp <= 0.0f && !use_think_bias && !use_dry) {
        for (int i = 0; i < num_draft; ++i) {
            int32_t t = argmax_token(target_logits + (size_t)i * (size_t)vocab_size, vocab_size);
            if (t == drafts[i]) {
                ++res.accepted;
            } else {
                res.next_token = t;
                return res;
            }
        }
        res.next_token = argmax_token(target_logits + (size_t)num_draft * (size_t)vocab_size, vocab_size);
        return res;
    }

    std::vector<std::pair<int32_t, float>> dry_pens;
    if (draft_dists && (int)draft_dists->size() >= num_draft) {
        std::vector<std::vector<std::pair<double, int32_t>>> target_dists((size_t)num_draft + 1);
        for (int i = 0; i <= num_draft; ++i) {
            float bval = use_think_bias ? local_think.end_message_bias() : 0.0f;
            int32_t btok = (bval > 0.0f) ? local_think.end_message_id : -1;
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (use_dry && i >= dry_arm_at) {
                dry_tracker->compute_penalties(drafts, i, dry_pens, true);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            target_dists[(size_t)i] = build_filtered_distribution(
                target_logits + (size_t)i * (size_t)vocab_size, vocab_size, temp, top_p, softcap,
                btok, bval, top_k, min_p, dp);
            if (use_think_bias && i < num_draft) local_think.on_token(drafts[i]);
        }
        return speculative_block_verify_distributions(target_dists, *draft_dists, drafts, num_draft, rng);
    }

    for (int i = 0; i < num_draft; ++i) {
        float bval = use_think_bias ? local_think.end_message_bias() : 0.0f;
        int32_t btok = (bval > 0.0f) ? local_think.end_message_id : -1;
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (use_dry && i >= dry_arm_at) {
            dry_tracker->compute_penalties(drafts, i, dry_pens, true);
            if (!dry_pens.empty()) dp = &dry_pens;
        }
        auto p_i = build_filtered_distribution(
            target_logits + (size_t)i * (size_t)vocab_size, vocab_size, temp, top_p, softcap,
            btok, bval, top_k, min_p, dp);
        int32_t tok = 0;
        if (speculative_accept_or_resample(p_i, drafts[i], nullptr, rng, tok)) {
            ++res.accepted;
            if (use_think_bias) local_think.on_token(drafts[i]);
        } else {
            res.next_token = tok;
            return res;
        }
    }
    float bval_k = use_think_bias ? local_think.end_message_bias() : 0.0f;
    int32_t btok_k = (bval_k > 0.0f) ? local_think.end_message_id : -1;
    const std::vector<std::pair<int32_t, float>>* dp_k = nullptr;
    if (use_dry && num_draft >= dry_arm_at) {
        dry_tracker->compute_penalties(drafts, num_draft, dry_pens, true);
        if (!dry_pens.empty()) dp_k = &dry_pens;
    }
    auto p_k = build_filtered_distribution(
        target_logits + (size_t)num_draft * (size_t)vocab_size, vocab_size, temp, top_p, softcap,
        btok_k, bval_k, top_k, min_p, dp_k);
    res.next_token = sample_from_distribution(p_k, rng);
    return res;
}

inline SpecTreeVerifyResult speculative_verify_tree_greedy(
    const DFlash2TreeResult& tree,
    const int32_t* verify_argmax) {
    SpecTreeVerifyResult res{};
    if (tree.num_nodes <= 0 || !verify_argmax) return res;
    const int n = std::min(tree.num_nodes, kMaxDf2TreeNodes);
    int cur = 0;
    res.path_nodes[0] = 0;
    while (true) {
        const int32_t target_tok = verify_argmax[cur];
        int matched = -1;
        for (int c = cur + 1; c < n; ++c) {
            if (tree.parent[c] == cur && tree.token_id[c] == target_tok) {
                matched = c;
                break;
            }
        }
        if (matched < 0) {
            res.next_token = target_tok;
            return res;
        }
        res.accepted_tokens[res.accepted] = target_tok;
        ++res.accepted;
        res.path_nodes[res.accepted] = matched;
        cur = matched;
    }
}

inline SpecTreeVerifyResult speculative_verify_tree_sampled(
    const DFlash2TreeResult& tree,
    const float* target_logits,
    int vocab_size,
    float temp,
    float top_p,
    std::mt19937& rng,
    float softcap = 0.0f,
    const ThinkingBudgetTracker* think_tracker = nullptr,
    int top_k = 0,
    float min_p = 0.0f,
    const DryRepetitionTracker* dry_tracker = nullptr) {
    SpecTreeVerifyResult res{};
    if (tree.num_nodes <= 0 || !target_logits || vocab_size <= 0) return res;
    const int n = std::min(tree.num_nodes, kMaxDf2TreeNodes);
    ThinkingBudgetTracker local_think = think_tracker ? *think_tracker : ThinkingBudgetTracker{};
    const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
    const bool use_dry = (dry_tracker != nullptr && dry_tracker->enabled());
    std::vector<std::pair<int32_t, float>> dry_pens;
    std::uniform_real_distribution<double> udist(0.0, 1.0);

    int cur = 0;
    res.path_nodes[0] = 0;
    while (true) {
        const float bval = use_think_bias ? local_think.end_message_bias() : 0.0f;
        const int32_t btok = (bval > 0.0f) ? local_think.end_message_id : -1;
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (use_dry) {
            dry_tracker->compute_penalties(res.accepted_tokens, res.accepted, dry_pens, false);
            if (!dry_pens.empty()) dp = &dry_pens;
        }
        auto p = build_filtered_distribution(
            target_logits + (size_t)cur * (size_t)vocab_size, vocab_size, temp, top_p, softcap,
            btok, bval, top_k, min_p, dp);

        int children[kMaxDf2TreeNodes];
        int m = 0;
        for (int c = cur + 1; c < n; ++c) {
            if (tree.parent[c] == cur) {
                children[m++] = c;
            }
        }
        if (m == 0) {
            res.next_token = sample_from_distribution(p, rng);
            return res;
        }

        if (temp <= 0.0f) {
            const int32_t best_tok = p.empty() ? 0 : p[0].second;
            int matched = -1;
            for (int j = 0; j < m; ++j) {
                if (tree.token_id[children[j]] == best_tok) {
                    matched = children[j];
                    break;
                }
            }
            if (matched < 0) {
                res.next_token = best_tok;
                return res;
            }
            res.accepted_tokens[res.accepted] = best_tok;
            ++res.accepted;
            res.path_nodes[res.accepted] = matched;
            if (use_think_bias) local_think.on_token(best_tok);
            cur = matched;
            continue;
        }

        std::vector<std::pair<double, int32_t>> p_res = p;
        std::vector<std::pair<double, int32_t>> q_res;
        const DraftTokenDist& q_src = tree.q_dist[children[0]];
        const int q_cnt = std::min(16, std::max(0, q_src.count));
        q_res.reserve((size_t)q_cnt);
        double q_sum0 = 0.0;
        for (int k = 0; k < q_cnt; ++k) {
            const double qp = static_cast<double>(q_src.probs[k]);
            if (qp > 0.0) {
                q_res.push_back({qp, q_src.ids[k]});
                q_sum0 += qp;
            }
        }
        if (q_sum0 > 0.0) {
            const double inv_q0 = 1.0 / q_sum0;
            for (auto& kv : q_res) kv.first *= inv_q0;
        }

        bool accepted_child = false;
        for (int j = 0; j < m; ++j) {
            const int c = children[j];
            const int32_t x = tree.token_id[c];
            const double px = lookup_prob(p_res, x);
            const double qx = lookup_prob(q_res, x);
            const double u = udist(rng);
            if (qx > 0.0 && u * qx < px) {
                res.accepted_tokens[res.accepted] = x;
                ++res.accepted;
                res.path_nodes[res.accepted] = c;
                if (use_think_bias) local_think.on_token(x);
                cur = c;
                accepted_child = true;
                break;
            }

            std::vector<std::pair<double, int32_t>> p_next;
            p_next.reserve(p_res.size());
            double p_sum = 0.0;
            for (const auto& kv : p_res) {
                const double w = kv.first - lookup_prob(q_res, kv.second);
                if (w > 0.0) {
                    p_next.push_back({w, kv.second});
                    p_sum += w;
                }
            }
            if (p_sum > 0.0) {
                const double inv_p = 1.0 / p_sum;
                for (auto& kv : p_next) kv.first *= inv_p;
                p_res = std::move(p_next);
            } else {
                p_res.clear();
                break;
            }

            std::vector<std::pair<double, int32_t>> q_next;
            q_next.reserve(q_res.size());
            double q_sum = 0.0;
            for (const auto& kv : q_res) {
                if (kv.second != x && kv.first > 0.0) {
                    q_next.push_back(kv);
                    q_sum += kv.first;
                }
            }
            if (q_sum > 0.0) {
                const double inv_q = 1.0 / q_sum;
                for (auto& kv : q_next) kv.first *= inv_q;
                q_res = std::move(q_next);
            } else {
                q_res.clear();
            }
        }
        if (accepted_child) continue;

        res.next_token = p_res.empty() ? sample_from_distribution(p, rng) : sample_from_distribution(p_res, rng);
        return res;
    }
}

inline bool build_filtered_distribution_from_shards(
    const SampledRowSummary* summaries,
    const SampledCand* const* shard_cands,
    int num_shards,
    int vocab_size,
    float temp,
    float top_p,
    std::vector<std::pair<double, int32_t>>& out_dist,
    int top_k = 0) {
    out_dist.clear();
    if (num_shards <= 0 || !summaries || !shard_cands) return false;
    if (temp <= 0.0f) {
        float best_val = -1e38f;
        int32_t best_id = -1;
        bool found = false;
        for (int s = 0; s < num_shards; ++s) {
            if (summaries[s].count != 1 || !shard_cands[s]) return false;
            float v = summaries[s].local_max;
            int32_t id = shard_cands[s][0].id;
            if (!std::isfinite(v)) return false;
            if (!found || v > best_val || (v == best_val && id < best_id)) {
                best_val = v;
                best_id = id;
                found = true;
            }
        }
        if (!found) return false;
        out_dist.push_back({1.0, best_id});
        return true;
    }

    double global_max = (double)summaries[0].local_max;
    if (!std::isfinite(global_max)) return false;
    for (int s = 1; s < num_shards; ++s) {
        double sm = (double)summaries[s].local_max;
        if (!std::isfinite(sm)) return false;
        if (sm > global_max) global_max = sm;
    }

    const double inv_t = 1.0 / (double)temp;
    double global_sum = 0.0;
    double u_global = 0.0;
    for (int s = 0; s < num_shards; ++s) {
        int cnt = summaries[s].count;
        if (cnt < 0 || cnt > kSampledVerifyMaxCand) return false;
        double scale = std::exp(((double)summaries[s].local_max - global_max) * inv_t);
        double rs = (double)summaries[s].local_sum * scale;
        if (!std::isfinite(rs) || rs < 0.0) return false;
        global_sum += rs;
        double ur = (double)summaries[s].u_bound * scale;
        if (!std::isfinite(ur)) return false;
        if (ur > u_global) u_global = ur;
        if (cnt > 0) {
            if (!shard_cands[s]) return false;
            for (int j = 0; j < cnt; ++j) {
                double w = (double)shard_cands[s][j].weight * scale;
                if (w > 0.0) {
                    out_dist.push_back({w, shard_cands[s][j].id});
                }
            }
        }
    }
    if (out_dist.empty() || global_sum <= 0.0 || !std::isfinite(global_sum)) return false;

    auto cmp_desc = [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    if (top_k > 0) {
        std::sort(out_dist.begin(), out_dist.end(), cmp_desc);
        size_t need = std::min((size_t)top_k, (size_t)vocab_size);
        bool all_topk_exact =
            (out_dist.size() >= need && (need == (size_t)vocab_size || out_dist[need - 1].first > u_global)) ||
            (u_global <= 0.0 && !out_dist.empty());
        if (all_topk_exact) {
            if (out_dist.size() > need) out_dist.resize(need);
            double topk_sum = 0.0;
            for (const auto& kv : out_dist) topk_sum += kv.first;
            if (topk_sum <= 0.0) return false;
            if (top_p < 1.0f) {
                size_t cut = 1;
                if (top_p > 0.0f) {
                    double cum = 0.0;
                    cut = out_dist.size();
                    for (size_t i = 0; i < out_dist.size(); ++i) {
                        cum += out_dist[i].first / topk_sum;
                        if (std::fabs(cum - (double)top_p) <= 1e-5) return false;
                        if (cum > (double)top_p) {
                            cut = i + 1;
                            break;
                        }
                    }
                }
                out_dist.resize(cut);
                double sum = 0.0;
                for (const auto& kv : out_dist) sum += kv.first;
                if (sum <= 0.0) return false;
                const double inv_sum = 1.0 / sum;
                for (auto& kv : out_dist) kv.first *= inv_sum;
                return true;
            }
            const double inv_sum = 1.0 / topk_sum;
            for (auto& kv : out_dist) kv.first *= inv_sum;
            return true;
        }
        if (top_p >= 1.0f) return false;
        size_t have_n = std::min(need, out_dist.size());
        size_t n_cert = 0;
        double sum_cert = 0.0;
        while (n_cert < have_n && out_dist[n_cert].first > u_global) {
            sum_cert += out_dist[n_cert].first;
            ++n_cert;
        }
        if (n_cert == 0) return false;
        double sum_have = 0.0;
        for (size_t i = 0; i < have_n; ++i) sum_have += out_dist[i].first;
        double sum_upper = sum_cert + (double)(need - n_cert) * u_global;
        if (sum_have <= 0.0 || sum_upper <= 0.0) return false;
        size_t cut_lo = 0, cut_hi = 0;
        if (top_p <= 0.0f) {
            cut_lo = cut_hi = 1;
        } else {
            double cum_lo = 0.0, cum_hi = 0.0;
            for (size_t i = 0; i < n_cert; ++i) {
                cum_lo += out_dist[i].first / sum_upper;
                cum_hi += out_dist[i].first / sum_have;
                if (std::fabs(cum_lo - (double)top_p) <= 1e-5 || std::fabs(cum_hi - (double)top_p) <= 1e-5) return false;
                if (cut_hi == 0 && cum_hi > (double)top_p) cut_hi = i + 1;
                if (cut_lo == 0 && cum_lo > (double)top_p) cut_lo = i + 1;
            }
        }
        if (cut_lo == 0 || cut_lo != cut_hi) return false;
        out_dist.resize(cut_lo);
        double sum = 0.0;
        for (const auto& kv : out_dist) sum += kv.first;
        if (sum <= 0.0) return false;
        const double inv_sum = 1.0 / sum;
        for (auto& kv : out_dist) kv.first *= inv_sum;
        return true;
    }

    if (top_p < 1.0f) {
        std::sort(out_dist.begin(), out_dist.end(), cmp_desc);
        size_t cut = 1;
        if (top_p > 0.0f) {
            double cum = 0.0;
            bool reached = false;
            for (size_t i = 0; i < out_dist.size(); ++i) {
                cum += out_dist[i].first / global_sum;
                if (std::fabs(cum - (double)top_p) <= 1e-5) return false;
                if (cum > (double)top_p) {
                    cut = i + 1;
                    reached = true;
                    break;
                }
            }
            if (!reached) return false;
        }
        if (out_dist[cut - 1].first <= u_global) return false;
        out_dist.resize(cut);
        double sum = 0.0;
        for (const auto& kv : out_dist) sum += kv.first;
        if (sum <= 0.0) return false;
        const double inv_sum = 1.0 / sum;
        for (auto& kv : out_dist) kv.first *= inv_sum;
        return true;
    }

    const double prune_eps = (vocab_size > 1024) ? 1e-9 : 0.0;
    if (u_global > prune_eps * 1.001 + 1e-12) return false;
    if (prune_eps > 0.0) {
        out_dist.erase(
            std::remove_if(out_dist.begin(), out_dist.end(),
                           [prune_eps](const auto& kv) { return kv.first <= prune_eps; }),
            out_dist.end());
    }
    if (out_dist.empty()) return false;
    std::sort(out_dist.begin(), out_dist.end(), [](const auto& a, const auto& b) {
        return a.second < b.second;
    });
    const double inv_sum = 1.0 / global_sum;
    for (auto& kv : out_dist) kv.first *= inv_sum;
    return true;
}

inline bool speculative_verify_from_shards(
    const SampledRowSummary* summaries_by_shard_row,
    const SampledCand* cands_by_shard_row,
    int num_shards,
    int row_stride,
    int row_offset,
    int num_draft,
    int vocab_size,
    const int32_t* drafts,
    float temp,
    float top_p,
    std::mt19937& rng,
    SpecVerifyResult& out_res,
    int top_k = 0,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr) {
    out_res = SpecVerifyResult{};
    std::mt19937 saved_rng = rng;
    std::vector<SampledRowSummary> row_sums((size_t)num_shards);
    std::vector<const SampledCand*> row_cands((size_t)num_shards);

    auto load_row = [&](int r) {
        for (int s = 0; s < num_shards; ++s) {
            int idx = s * row_stride + row_offset + r;
            row_sums[(size_t)s] = summaries_by_shard_row[idx];
            row_cands[(size_t)s] = cands_by_shard_row + (size_t)idx * kSampledVerifyMaxCand;
        }
    };

    if (draft_dists && (int)draft_dists->size() >= num_draft) {
        std::vector<std::vector<std::pair<double, int32_t>>> target_dists((size_t)num_draft + 1);
        for (int i = 0; i <= num_draft; ++i) {
            load_row(i);
            if (!build_filtered_distribution_from_shards(
                    row_sums.data(), row_cands.data(), num_shards, vocab_size, temp, top_p, target_dists[(size_t)i], top_k)) {
                rng = saved_rng;
                return false;
            }
        }
        out_res = speculative_block_verify_distributions(target_dists, *draft_dists, drafts, num_draft, rng);
        return true;
    }

    std::vector<std::pair<double, int32_t>> dist;
    dist.reserve(256);
    for (int i = 0; i < num_draft; ++i) {
        load_row(i);
        if (!build_filtered_distribution_from_shards(
                row_sums.data(), row_cands.data(), num_shards, vocab_size, temp, top_p, dist, top_k)) {
            rng = saved_rng;
            return false;
        }
        int32_t tok = 0;
        if (speculative_accept_or_resample(dist, drafts[i], nullptr, rng, tok)) {
            ++out_res.accepted;
        } else {
            out_res.next_token = tok;
            return true;
        }
    }
    load_row(num_draft);
    if (!build_filtered_distribution_from_shards(
            row_sums.data(), row_cands.data(), num_shards, vocab_size, temp, top_p, dist, top_k)) {
        rng = saved_rng;
        return false;
    }
    out_res.next_token = sample_from_distribution(dist, rng);
    return true;
}

struct LoopDetection {
    bool triggered = false;
    int period = 0;
    int repeats = 0;
    bool ngram = false;
};

class RepetitionLoopDetector {
    static constexpr size_t kMaxWindow = 512;
    static constexpr size_t kNgramWindow = 8192;
    static constexpr size_t kNgramLen = 24;
    static constexpr int kNgramMinRepeats = 10;

    std::vector<int32_t> hist_;
    size_t head_ = 0;
    size_t count_ = 0;

    std::vector<int32_t> ng_ring_;
    size_t ng_head_ = 0;
    size_t total_pushed_ = 0;

    struct NgramEntry {
        uint64_t hash = 0;
        size_t pos = 0;
        bool valid = false;
    };
    std::vector<NgramEntry> ng_evict_;
    size_t ng_evict_head_ = 0;
    std::unordered_map<uint64_t, int> ng_counts_;
    std::unordered_map<uint64_t, size_t> ng_last_pos_;

    int32_t at_rev(size_t rev_idx) const {
        size_t idx = (head_ + kMaxWindow - 1 - rev_idx) % kMaxWindow;
        return hist_[idx];
    }

    uint64_t hash_last_ngram() const {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = kNgramLen; i > 0; --i) {
            size_t idx = (ng_head_ + kNgramWindow - i) % kNgramWindow;
            uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(ng_ring_[idx]));
            h ^= v;
            h *= 1099511628211ULL;
        }
        return h;
    }

    static int min_repeats_for_period(int period) {
        if (period == 1) return 64;
        if (period == 2) return 32;
        if (period == 3) return 22;
        if (period <= 8) return 16;
        if (period <= 32) return 10;
        return 6;
    }

public:
    RepetitionLoopDetector()
        : hist_(kMaxWindow, 0), ng_ring_(kNgramWindow, 0), ng_evict_(kNgramWindow) {}

    LoopDetection push(int32_t tok) {
        hist_[head_] = tok;
        head_ = (head_ + 1) % kMaxWindow;
        if (count_ < kMaxWindow) ++count_;

        ng_ring_[ng_head_] = tok;
        ng_head_ = (ng_head_ + 1) % kNgramWindow;
        ++total_pushed_;

        // Maintain rolling 24-token n-gram window (checked after exact periodic p=1..64)
        bool ngram_triggered = false;
        int ngram_repeats = 0;
        if (total_pushed_ >= kNgramLen) {
            NgramEntry& slot = ng_evict_[ng_evict_head_];
            if (slot.valid) {
                auto it = ng_counts_.find(slot.hash);
                if (it != ng_counts_.end()) {
                    if (--(it->second) <= 0) {
                        ng_counts_.erase(it);
                        ng_last_pos_.erase(slot.hash);
                    }
                }
                slot.valid = false;
            }
            uint64_t h = hash_last_ngram();
            auto lp = ng_last_pos_.find(h);
            // Only count occurrences separated by >64 tokens so exact periodic detector (p=1..64)
            // handles short periods while this n-gram detector cleanly covers long periods (65..2048).
            bool long_span_repeat = (lp == ng_last_pos_.end()) || (total_pushed_ - lp->second > 64);
            if (long_span_repeat) {
                ng_last_pos_[h] = total_pushed_;
                int c = ++ng_counts_[h];
                slot = {h, total_pushed_, true};
                if (c >= kNgramMinRepeats) {
                    ngram_triggered = true;
                    ngram_repeats = c;
                }
            }
            ng_evict_head_ = (ng_evict_head_ + 1) % kNgramWindow;
        }

        if (count_ >= 64) {
            for (int p = 1; p <= 64; ++p) {
                int need = min_repeats_for_period(p);
                size_t total = static_cast<size_t>(p) * static_cast<size_t>(need);
                if (count_ < total) continue;
                bool match = true;
                for (size_t i = static_cast<size_t>(p); i < total; ++i) {
                    if (at_rev(i) != at_rev(i % static_cast<size_t>(p))) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    return {true, p, need, false};
                }
            }
        }
        if (ngram_triggered) {
            return {true, static_cast<int>(kNgramLen), ngram_repeats, true};
        }
        return {};
    }
};

}
