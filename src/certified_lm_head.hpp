#pragma once
// SPEC-16A: Certified LM-Head Screening (Clean-Room Apache-2.0).
// Mathematically lossless output-head pruning via Cauchy-Schwarz L2 residual bounds
// plus Higham FP32 dot-product error margin and optional BF16-rounded argmax parity.
// Pure portable C++20 (compiles under NO_CUDA=1 on Linux/macOS/Windows MinGW and CUDA).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace ink {

struct HeadScreenStats {
    uint64_t calls = 0;
    uint64_t early_exit_1 = 0;
    uint64_t refined_multi = 0;
    uint64_t fallbacks = 0;
    uint64_t survivors_sum = 0;
    uint64_t vocab_size = 0;

    double avg_survivors() const noexcept {
        return calls > 0 ? static_cast<double>(survivors_sum) / static_cast<double>(calls) : 0.0;
    }
    double prune_pct() const noexcept {
        if (calls == 0 || vocab_size == 0) return 0.0;
        double frac = avg_survivors() / static_cast<double>(vocab_size);
        return std::max(0.0, (1.0 - frac) * 100.0);
    }
};

namespace screen {

inline constexpr double kFloat32UnitRoundoff = 5.9604644775390625e-8; // 2^-24
inline constexpr double kCertSafetyFactor = 1.0 + 1e-5;
inline constexpr int kDefaultMaxSurvivors = 512;

// Higham gamma_n = (n * u) / (1 - n * u) for n-element FP32 inner product.
inline double higham_gamma_f32(int K) noexcept {
    if (K <= 0) return 0.0;
    const double nu = static_cast<double>(K) * kFloat32UnitRoundoff;
    if (nu >= 0.5) return 1.0;
    return nu / (1.0 - nu);
}

// Conservative upper bound on 1 ULP of IEEE-754 BF16 at magnitude |v|.
inline float ulp_bf16_bound(float v) noexcept {
    if (!std::isfinite(v)) return std::numeric_limits<float>::infinity();
    return std::fabs(v) * (1.0f / 128.0f) + 1e-3f;
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Round-to-nearest-even FP32 -> BF16 -> FP32 matching CUDA __float2bfloat16 semantics.
inline float round_f32_to_bf16_f32(float x) noexcept {
    if (std::isnan(x)) return x;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(uint32_t));
    if ((u & 0x7F800000u) == 0x7F800000u) return x; // Inf
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

// Quantize one weight row W[0..K-1] into symmetric int8 + FP32 scale and compute
// the certified Cauchy-Schwarz + Higham FP32 residual bound e_row in FP64.
// Non-finite inputs force e_row = +inf (fail-closed).
inline void quantize_row_q8_certified(const float* w_row, int K,
                                      int8_t* out_q, float& out_scale, float& out_err_l2) noexcept {
    if (!w_row || !out_q || K <= 0) {
        out_scale = 1.0f;
        out_err_l2 = std::numeric_limits<float>::infinity();
        return;
    }
    double amax = 0.0;
    double w_norm2 = 0.0;
    for (int j = 0; j < K; ++j) {
        double v = static_cast<double>(w_row[j]);
        if (!std::isfinite(v)) {
            for (int t = 0; t < K; ++t) out_q[t] = 0;
            out_scale = 1.0f;
            out_err_l2 = std::numeric_limits<float>::infinity();
            return;
        }
        double av = std::fabs(v);
        if (av > amax) amax = av;
        w_norm2 += v * v;
    }

    float scale = (amax > 0.0) ? static_cast<float>(amax / 127.0) : 1.0f;
    if (!std::isfinite(scale) || scale <= 0.0f) scale = 1.0f;
    const double inv_scale = 1.0 / static_cast<double>(scale);

    double err2 = 0.0;
    for (int j = 0; j < K; ++j) {
        double v = static_cast<double>(w_row[j]);
        double qd = std::nearbyint(v * inv_scale);
        if (qd > 127.0) qd = 127.0;
        if (qd < -127.0) qd = -127.0;
        int8_t qi = static_cast<int8_t>(qd);
        out_q[j] = qi;
        double wh = static_cast<double>(qi) * static_cast<double>(scale);
        double d = v - wh;
        err2 += d * d;
    }

    // Rigorous bound: (1 + 1e-5) * ||W_i - W_hat_i||_2 + 4 * gamma_K * ||W_i||_2
    // Covers both exact quantization residual and FP32 dot-product rounding in both screened and exact paths.
    const double gamma_k = higham_gamma_f32(K);
    const double e_cert = kCertSafetyFactor * std::sqrt(err2) + 4.0 * gamma_k * std::sqrt(w_norm2);
    out_scale = scale;
    out_err_l2 = std::isfinite(e_cert) ? static_cast<float>(e_cert) : std::numeric_limits<float>::infinity();
}

// Convenience overload directly from BF16 raw uint16_t row.
inline void quantize_row_bf16_to_q8_certified(const uint16_t* w_bf16, int K,
                                              int8_t* out_q, float& out_scale, float& out_err_l2) noexcept {
    if (!w_bf16 || !out_q || K <= 0) {
        out_scale = 1.0f;
        out_err_l2 = std::numeric_limits<float>::infinity();
        return;
    }
    double amax = 0.0;
    double w_norm2 = 0.0;
    for (int j = 0; j < K; ++j) {
        double v = static_cast<double>(bf16_bits_to_f32(w_bf16[j]));
        if (!std::isfinite(v)) {
            for (int t = 0; t < K; ++t) out_q[t] = 0;
            out_scale = 1.0f;
            out_err_l2 = std::numeric_limits<float>::infinity();
            return;
        }
        double av = std::fabs(v);
        if (av > amax) amax = av;
        w_norm2 += v * v;
    }

    float scale = (amax > 0.0) ? static_cast<float>(amax / 127.0) : 1.0f;
    if (!std::isfinite(scale) || scale <= 0.0f) scale = 1.0f;
    const double inv_scale = 1.0 / static_cast<double>(scale);

    double err2 = 0.0;
    for (int j = 0; j < K; ++j) {
        double v = static_cast<double>(bf16_bits_to_f32(w_bf16[j]));
        double qd = std::nearbyint(v * inv_scale);
        if (qd > 127.0) qd = 127.0;
        if (qd < -127.0) qd = -127.0;
        int8_t qi = static_cast<int8_t>(qd);
        out_q[j] = qi;
        double wh = static_cast<double>(qi) * static_cast<double>(scale);
        double d = v - wh;
        err2 += d * d;
    }

    const double gamma_k = higham_gamma_f32(K);
    const double e_cert = kCertSafetyFactor * std::sqrt(err2) + 4.0 * gamma_k * std::sqrt(w_norm2);
    out_scale = scale;
    out_err_l2 = std::isfinite(e_cert) ? static_cast<float>(e_cert) : std::numeric_limits<float>::infinity();
}

// Host portable certified LM-head screener (supports exact FP32 or BF16-rounded argmax and Top-K).
class CertifiedLmHeadHost {
    int V_ = 0;
    int K_ = 0;
    int max_survivors_ = kDefaultMaxSurvivors;
    std::vector<int8_t> q_weights_;
    std::vector<float> scales_;
    std::vector<float> err_l2_;
    mutable HeadScreenStats stats_{};

public:
    CertifiedLmHeadHost() = default;

    void build_from_f32(const float* w_f32, int V, int K, int max_survivors = kDefaultMaxSurvivors) {
        V_ = V;
        K_ = K;
        max_survivors_ = std::max(1, max_survivors);
        q_weights_.assign(static_cast<size_t>(V) * static_cast<size_t>(K), 0);
        scales_.assign(static_cast<size_t>(V), 1.0f);
        err_l2_.assign(static_cast<size_t>(V), std::numeric_limits<float>::infinity());
        stats_ = HeadScreenStats{};
        stats_.vocab_size = static_cast<uint64_t>(V);

        for (int r = 0; r < V; ++r) {
            quantize_row_q8_certified(
                w_f32 + static_cast<size_t>(r) * static_cast<size_t>(K), K,
                q_weights_.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                scales_[static_cast<size_t>(r)],
                err_l2_[static_cast<size_t>(r)]);
        }
    }

    void build_from_bf16(const uint16_t* w_bf16, int V, int K, int max_survivors = kDefaultMaxSurvivors) {
        V_ = V;
        K_ = K;
        max_survivors_ = std::max(1, max_survivors);
        q_weights_.assign(static_cast<size_t>(V) * static_cast<size_t>(K), 0);
        scales_.assign(static_cast<size_t>(V), 1.0f);
        err_l2_.assign(static_cast<size_t>(V), std::numeric_limits<float>::infinity());
        stats_ = HeadScreenStats{};
        stats_.vocab_size = static_cast<uint64_t>(V);

        for (int r = 0; r < V; ++r) {
            quantize_row_bf16_to_q8_certified(
                w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K), K,
                q_weights_.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                scales_[static_cast<size_t>(r)],
                err_l2_[static_cast<size_t>(r)]);
        }
    }

    // Exact greedy argmax via certified screening.
    // exact_row_dot(int row) must return the exact logit for `row` (FP32 or BF16-rounded).
    // When `bf16_rounded_oracle` is true, adds ulp_bf16(|L_max|) to the pruning margin so
    // BF16-rounding ties are never pruned.
    template <typename ExactRowDotFn>
    int32_t greedy_argmax(const float* x, ExactRowDotFn&& exact_row_dot,
                          bool bf16_rounded_oracle = false,
                          int* out_survivor_count = nullptr,
                          bool* out_used_fallback = nullptr) const {
        ++stats_.calls;
        if (out_survivor_count) *out_survivor_count = 0;
        if (out_used_fallback) *out_used_fallback = false;
        if (V_ <= 0 || K_ <= 0 || !x) return 0;

        auto full_fallback = [&]() -> int32_t {
            ++stats_.fallbacks;
            stats_.survivors_sum += static_cast<uint64_t>(V_);
            if (out_survivor_count) *out_survivor_count = V_;
            if (out_used_fallback) *out_used_fallback = true;
            float best_v = -std::numeric_limits<float>::infinity();
            int32_t best_i = 0;
            bool have_best = false;
            for (int r = 0; r < V_; ++r) {
                float v = exact_row_dot(r);
                if (bf16_rounded_oracle) v = round_f32_to_bf16_f32(v);
                if (!have_best || v > best_v) {
                    best_v = v;
                    best_i = r;
                    have_best = true;
                }
            }
            return best_i;
        };

        // 1. Compute ||x||_2 and fail-closed on non-finite activation
        double x_ss = 0.0;
        for (int j = 0; j < K_; ++j) {
            if (!std::isfinite(x[j])) return full_fallback();
            x_ss += static_cast<double>(x[j]) * static_cast<double>(x[j]);
        }
        const double x_norm_d = std::sqrt(x_ss);
        if (!std::isfinite(x_norm_d)) return full_fallback();
        const float x_norm = static_cast<float>(x_norm_d);

        // 2. Screen pass: compute yhat[r] and global certified lower bound L_max
        std::vector<float> yhat(static_cast<size_t>(V_));
        float lmax = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < V_; ++r) {
            const float er = err_l2_[static_cast<size_t>(r)];
            if (!std::isfinite(er)) return full_fallback();
            const int8_t* qr = q_weights_.data() + static_cast<size_t>(r) * static_cast<size_t>(K_);
            float acc = 0.0f;
            for (int j = 0; j < K_; ++j) {
                acc = std::fma(static_cast<float>(qr[j]), x[j], acc);
            }
            const float yh = acc * scales_[static_cast<size_t>(r)];
            const float lb = yh - er * x_norm;
            const float ub = yh + er * x_norm;
            if (!std::isfinite(yh) || !std::isfinite(lb) || !std::isfinite(ub)) {
                return full_fallback();
            }
            yhat[static_cast<size_t>(r)] = yh;
            if (lb > lmax) lmax = lb;
        }
        if (!std::isfinite(lmax)) return full_fallback();

        // 3. Collect certified survivors
        const float margin = bf16_rounded_oracle
            ? ulp_bf16_bound(lmax)
            : (1e-5f * (1.0f + std::fabs(lmax)));
        const float thresh = lmax - margin;

        std::vector<int32_t> survivors;
        survivors.reserve(32);
        for (int r = 0; r < V_; ++r) {
            const float ub = yhat[static_cast<size_t>(r)] + err_l2_[static_cast<size_t>(r)] * x_norm;
            if (ub >= thresh) {
                survivors.push_back(r);
                if (static_cast<int>(survivors.size()) > max_survivors_) {
                    return full_fallback();
                }
            }
        }

        if (survivors.empty()) return full_fallback();

        stats_.survivors_sum += survivors.size();
        if (out_survivor_count) *out_survivor_count = static_cast<int>(survivors.size());

        // 4. Certified early-exit: unique survivor is mathematically guaranteed to be exact argmax
        if (survivors.size() == 1) {
            ++stats_.early_exit_1;
            return survivors[0];
        }

        // 5. Exact refinement on certified survivors only (tie-break: smallest row ID)
        ++stats_.refined_multi;
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_i = survivors[0];
        bool have_best = false;
        for (int32_t r : survivors) {
            float v = exact_row_dot(r);
            if (bf16_rounded_oracle) v = round_f32_to_bf16_f32(v);
            if (!have_best || v > best_v || (v == best_v && r < best_i)) {
                best_v = v;
                best_i = r;
                have_best = true;
            }
        }
        return best_i;
    }

    // Certified Top-K exact extraction (returns top_k pairs of {logit, id} sorted descending,
    // deterministic tie-break by smaller id).
    template <typename ExactRowDotFn>
    std::vector<std::pair<float, int32_t>> exact_topk(const float* x, int top_k,
                                                      ExactRowDotFn&& exact_row_dot,
                                                      bool bf16_rounded_oracle = false,
                                                      int* out_survivor_count = nullptr,
                                                      bool* out_used_fallback = nullptr) const {
        ++stats_.calls;
        if (out_survivor_count) *out_survivor_count = 0;
        if (out_used_fallback) *out_used_fallback = false;
        if (V_ <= 0 || K_ <= 0 || top_k <= 0 || !x) return {};
        const int K_eff = std::min(top_k, V_);

        auto cmp_pair = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            const bool a_nan = std::isnan(a.first);
            const bool b_nan = std::isnan(b.first);
            if (a_nan != b_nan) return !a_nan; // Finite values always sort before NaN (strict weak ordering)
            if (!a_nan && a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };

        auto full_fallback = [&]() -> std::vector<std::pair<float, int32_t>> {
            ++stats_.fallbacks;
            stats_.survivors_sum += static_cast<uint64_t>(V_);
            if (out_survivor_count) *out_survivor_count = V_;
            if (out_used_fallback) *out_used_fallback = true;
            std::vector<std::pair<float, int32_t>> all(static_cast<size_t>(V_));
            for (int r = 0; r < V_; ++r) {
                float v = exact_row_dot(r);
                if (bf16_rounded_oracle) v = round_f32_to_bf16_f32(v);
                all[static_cast<size_t>(r)] = {v, r};
            }
            std::partial_sort(all.begin(), all.begin() + K_eff, all.end(), cmp_pair);
            all.resize(static_cast<size_t>(K_eff));
            return all;
        };

        double x_ss = 0.0;
        for (int j = 0; j < K_; ++j) {
            if (!std::isfinite(x[j])) return full_fallback();
            x_ss += static_cast<double>(x[j]) * static_cast<double>(x[j]);
        }
        const double x_norm_d = std::sqrt(x_ss);
        if (!std::isfinite(x_norm_d)) return full_fallback();
        const float x_norm = static_cast<float>(x_norm_d);

        std::vector<float> yhat(static_cast<size_t>(V_));
        std::vector<float> lbs(static_cast<size_t>(V_));
        for (int r = 0; r < V_; ++r) {
            const float er = err_l2_[static_cast<size_t>(r)];
            if (!std::isfinite(er)) return full_fallback();
            const int8_t* qr = q_weights_.data() + static_cast<size_t>(r) * static_cast<size_t>(K_);
            float acc = 0.0f;
            for (int j = 0; j < K_; ++j) {
                acc = std::fma(static_cast<float>(qr[j]), x[j], acc);
            }
            const float yh = acc * scales_[static_cast<size_t>(r)];
            const float lb = yh - er * x_norm;
            const float ub = yh + er * x_norm;
            if (!std::isfinite(yh) || !std::isfinite(lb) || !std::isfinite(ub)) {
                return full_fallback();
            }
            yhat[static_cast<size_t>(r)] = yh;
            lbs[static_cast<size_t>(r)] = lb;
        }

        // Find K_eff-th largest lower bound L_(K)
        std::nth_element(lbs.begin(), lbs.begin() + (K_eff - 1), lbs.end(), std::greater<float>());
        const float lk = lbs[static_cast<size_t>(K_eff - 1)];
        const float margin = bf16_rounded_oracle
            ? ulp_bf16_bound(lk)
            : (1e-5f * (1.0f + std::fabs(lk)));
        const float thresh = lk - margin;

        const int surv_cap = std::max(max_survivors_, K_eff * 8);
        std::vector<int32_t> survivors;
        survivors.reserve(static_cast<size_t>(K_eff * 4));
        for (int r = 0; r < V_; ++r) {
            const float ub = yhat[static_cast<size_t>(r)] + err_l2_[static_cast<size_t>(r)] * x_norm;
            if (ub >= thresh) {
                survivors.push_back(r);
                if (static_cast<int>(survivors.size()) > surv_cap) {
                    return full_fallback();
                }
            }
        }
        if (static_cast<int>(survivors.size()) < K_eff) return full_fallback();

        stats_.survivors_sum += survivors.size();
        if (out_survivor_count) *out_survivor_count = static_cast<int>(survivors.size());
        ++stats_.refined_multi;

        std::vector<std::pair<float, int32_t>> refined;
        refined.reserve(survivors.size());
        for (int32_t r : survivors) {
            float v = exact_row_dot(r);
            if (bf16_rounded_oracle) v = round_f32_to_bf16_f32(v);
            refined.push_back({v, r});
        }
        std::partial_sort(refined.begin(), refined.begin() + K_eff, refined.end(), cmp_pair);
        refined.resize(static_cast<size_t>(K_eff));
        return refined;
    }

    int vocab_size() const noexcept { return V_; }
    int hidden_size() const noexcept { return K_; }
    const int8_t* q_weights() const noexcept { return q_weights_.data(); }
    const float* scales() const noexcept { return scales_.data(); }
    const float* err_l2() const noexcept { return err_l2_.data(); }
    const HeadScreenStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept {
        stats_ = HeadScreenStats{};
        stats_.vocab_size = static_cast<uint64_t>(V_);
    }
};

} // namespace screen
} // namespace ink
