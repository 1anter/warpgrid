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
inline constexpr int kDefaultMaxSurvivors = 1024;
inline constexpr int kQ6GroupSize = 64;
inline constexpr int kQ6BytesPerGroup = 48; // 3 x 16B planes per 64-weight group (ql_lo, ql_hi, qh)
inline constexpr int kQ6Bias = 31;           // unsigned 6-bit code u = q + 31 in [0, 62]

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

// Portable IEEE-754 FP16 <-> FP32 bit conversions (round-to-nearest-even, matches CUDA __half).
inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_f16_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 255) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u); // quiet NaN
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }
    int32_t hexp = static_cast<int32_t>(exp) - 127 + 15;
    if (hexp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (hexp <= 0) {
        if (hexp < -10) return sign;
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - hexp);
        const uint32_t half_mant = full_mant >> shift;
        const uint32_t rem = full_mant & ((1u << shift) - 1u);
        const uint32_t half_bit = 1u << (shift - 1u);
        uint32_t rounded = half_mant;
        if (rem > half_bit || (rem == half_bit && (half_mant & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t round_bias = 0x0FFFu + ((mant >> 13) & 1u);
    uint32_t rounded = mant + round_bias;
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++hexp;
        if (hexp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(hexp) << 10) | (rounded >> 13));
}

inline uint16_t q6_scale_to_f16_bits(double amax_g) noexcept {
    if (!(amax_g > 0.0)) return 0x0000u; // all-zero group -> scale 0.0
    const double s = amax_g / 31.0;
    if (s >= 65504.0) return 0x7BFFu; // max finite FP16
    const uint16_t bits = f32_to_f16_bits(static_cast<float>(s));
    if ((bits & 0x7FFFu) == 0u) return 0x0001u; // smallest positive FP16 subnormal (2^-24)
    if ((bits & 0x7C00u) == 0x7C00u) return 0x7BFFu;
    return bits;
}

inline size_t q6_g64_row_bytes(int K) noexcept {
    return static_cast<size_t>(K / kQ6GroupSize) * static_cast<size_t>(kQ6BytesPerGroup);
}

// SPEC-20A: Row-planar 4+2 packed Q6_G64 quantization with exact FP64 Cauchy-Schwarz + Higham L2 bound.
// Layout per row of K weights (K multiple of 64, G = K / 64 groups, total 48*G bytes = 3*G uint4):
//   Plane 0 (bytes [0 .. 16*G-1]):    group g at 16*g -> 4 x uint32_t holding low 4 bits of weights 0..31
//   Plane 1 (bytes [16*G .. 32*G-1]): group g at 16*G + 16*g -> 4 x uint32_t holding low 4 bits of weights 32..63
//   Plane 2 (bytes [32*G .. 48*G-1]): group g at 32*G + 16*g -> 4 x uint32_t holding high 2 bits of weights 0..63
// Non-finite inputs or invalid K force out_err_l2 = +inf (fail-closed).
template <typename ReadValFn>
inline void quantize_row_q6_g64_certified_impl(ReadValFn&& read_val, int K,
                                               uint8_t* out_q6, uint16_t* out_scales_f16,
                                               float& out_err_l2) noexcept {
    if (!out_q6 || !out_scales_f16 || K <= 0 || (K % kQ6GroupSize) != 0) {
        out_err_l2 = std::numeric_limits<float>::infinity();
        return;
    }
    const int G = K / kQ6GroupSize;
    const size_t plane_bytes = static_cast<size_t>(G) * 16u;

    auto fail_closed = [&]() noexcept {
        std::memset(out_q6, 0, plane_bytes * 3u);
        std::memset(out_scales_f16, 0, static_cast<size_t>(G) * sizeof(uint16_t));
        out_err_l2 = std::numeric_limits<float>::infinity();
    };

    double w_norm2 = 0.0;
    double err2 = 0.0;
    uint8_t u_codes[kQ6GroupSize];

    for (int g = 0; g < G; ++g) {
        const int base = g * kQ6GroupSize;
        double amax_g = 0.0;
        for (int k = 0; k < kQ6GroupSize; ++k) {
            const double v = static_cast<double>(read_val(base + k));
            if (!std::isfinite(v)) {
                fail_closed();
                return;
            }
            const double av = std::fabs(v);
            if (av > amax_g) amax_g = av;
            w_norm2 += v * v;
        }

        const uint16_t sc_bits = q6_scale_to_f16_bits(amax_g);
        const double sc_d = static_cast<double>(f16_bits_to_f32(sc_bits));
        const double inv_sc = (sc_d > 0.0) ? (1.0 / sc_d) : 0.0;
        out_scales_f16[static_cast<size_t>(g)] = sc_bits;

        for (int k = 0; k < kQ6GroupSize; ++k) {
            const double v = static_cast<double>(read_val(base + k));
            int qi = 0;
            if (sc_d > 0.0) {
                double qd = std::nearbyint(v * inv_sc);
                if (qd > 31.0) qd = 31.0;
                if (qd < -31.0) qd = -31.0;
                qi = static_cast<int>(qd);
            }
            u_codes[k] = static_cast<uint8_t>(qi + kQ6Bias);
            const double wh = static_cast<double>(qi) * sc_d;
            const double d = v - wh;
            err2 += d * d;
        }

        // Pack Plane 0 (ql_lo: weights 0..31) and Plane 1 (ql_hi: weights 32..63)
        uint32_t ql0[4] = {0u, 0u, 0u, 0u};
        uint32_t ql1[4] = {0u, 0u, 0u, 0u};
        uint32_t qh[4]  = {0u, 0u, 0u, 0u};
        for (int w = 0; w < 4; ++w) {
            uint32_t p0 = 0u, p1 = 0u;
            for (int t = 0; t < 8; ++t) {
                p0 |= static_cast<uint32_t>(u_codes[w * 8 + t] & 0x0Fu) << (t * 4);
                p1 |= static_cast<uint32_t>(u_codes[32 + w * 8 + t] & 0x0Fu) << (t * 4);
            }
            ql0[w] = p0;
            ql1[w] = p1;

            uint32_t ph = 0u;
            for (int t = 0; t < 16; ++t) {
                ph |= static_cast<uint32_t>((u_codes[w * 16 + t] >> 4) & 0x03u) << (t * 2);
            }
            qh[w] = ph;
        }

        const size_t goff = static_cast<size_t>(g) * 16u;
        std::memcpy(out_q6 + goff, ql0, 16u);
        std::memcpy(out_q6 + plane_bytes + goff, ql1, 16u);
        std::memcpy(out_q6 + 2u * plane_bytes + goff, qh, 16u);
    }

    const double gamma_k = higham_gamma_f32(K);
    const double e_cert = kCertSafetyFactor * std::sqrt(err2) + 4.0 * gamma_k * std::sqrt(w_norm2);
    out_err_l2 = std::isfinite(e_cert) ? static_cast<float>(e_cert) : std::numeric_limits<float>::infinity();
}

inline void quantize_row_q6_g64_certified(const float* w_row, int K,
                                          uint8_t* out_q6, uint16_t* out_scales_f16,
                                          float& out_err_l2) noexcept {
    if (!w_row) {
        out_err_l2 = std::numeric_limits<float>::infinity();
        return;
    }
    quantize_row_q6_g64_certified_impl([w_row](int j) noexcept { return w_row[j]; },
                                       K, out_q6, out_scales_f16, out_err_l2);
}

inline void quantize_row_bf16_to_q6_g64_certified(const uint16_t* w_bf16, int K,
                                                  uint8_t* out_q6, uint16_t* out_scales_f16,
                                                  float& out_err_l2) noexcept {
    if (!w_bf16) {
        out_err_l2 = std::numeric_limits<float>::infinity();
        return;
    }
    quantize_row_q6_g64_certified_impl([w_bf16](int j) noexcept { return bf16_bits_to_f32(w_bf16[j]); },
                                       K, out_q6, out_scales_f16, out_err_l2);
}

inline float dequant_dot_q6_g64_row(const uint8_t* q6_row, const uint16_t* scales_f16,
                                    const float* x, int K) noexcept {
    const int G = K / kQ6GroupSize;
    const size_t plane_bytes = static_cast<size_t>(G) * 16u;
    auto dot8 = [](uint32_t ql_w, uint32_t qh_16, const float* xp) noexcept -> float {
        float s = 0.0f;
        for (int t = 0; t < 8; ++t) {
            const int u = static_cast<int>(((ql_w >> (t * 4)) & 0x0Fu) |
                                           (((qh_16 >> (t * 2)) & 0x03u) << 4));
            s = std::fma(static_cast<float>(u - kQ6Bias), xp[t], s);
        }
        return s;
    };

    float acc = 0.0f;
    for (int g = 0; g < G; ++g) {
        const size_t goff = static_cast<size_t>(g) * 16u;
        uint32_t ql0[4], ql1[4], qh[4];
        std::memcpy(ql0, q6_row + goff, 16u);
        std::memcpy(ql1, q6_row + plane_bytes + goff, 16u);
        std::memcpy(qh,  q6_row + 2u * plane_bytes + goff, 16u);
        const float* xg = x + static_cast<size_t>(g) * kQ6GroupSize;
        const float gsum = dot8(ql0[0], qh[0],        xg + 0)
                         + dot8(ql0[1], qh[0] >> 16,  xg + 8)
                         + dot8(ql0[2], qh[1],        xg + 16)
                         + dot8(ql0[3], qh[1] >> 16,  xg + 24)
                         + dot8(ql1[0], qh[2],        xg + 32)
                         + dot8(ql1[1], qh[2] >> 16,  xg + 40)
                         + dot8(ql1[2], qh[3],        xg + 48)
                         + dot8(ql1[3], qh[3] >> 16,  xg + 56);
        acc = std::fma(f16_bits_to_f32(scales_f16[static_cast<size_t>(g)]), gsum, acc);
    }
    return acc;
}

// Host portable certified LM-head screener (supports Q8 and Q6_G64, exact FP32 or BF16-rounded argmax and Top-K).
class CertifiedLmHeadHost {
    int V_ = 0;
    int K_ = 0;
    int max_survivors_ = kDefaultMaxSurvivors;
    int screen_bits_ = 8;
    std::vector<int8_t> q_weights_;
    std::vector<float> scales_;
    std::vector<uint8_t> q6_weights_;
    std::vector<uint16_t> q6_scales_f16_;
    std::vector<float> err_l2_;
    mutable HeadScreenStats stats_{};

    float screen_dot_row(int r, const float* x) const noexcept {
        if (screen_bits_ == 6) {
            const size_t G = static_cast<size_t>(K_ / kQ6GroupSize);
            const size_t row_bytes = G * static_cast<size_t>(kQ6BytesPerGroup);
            return dequant_dot_q6_g64_row(
                q6_weights_.data() + static_cast<size_t>(r) * row_bytes,
                q6_scales_f16_.data() + static_cast<size_t>(r) * G,
                x, K_);
        }
        const int8_t* qr = q_weights_.data() + static_cast<size_t>(r) * static_cast<size_t>(K_);
        float acc = 0.0f;
        for (int j = 0; j < K_; ++j) {
            acc = std::fma(static_cast<float>(qr[j]), x[j], acc);
        }
        return acc * scales_[static_cast<size_t>(r)];
    }

public:
    CertifiedLmHeadHost() = default;

    void build_from_f32(const float* w_f32, int V, int K, int max_survivors = kDefaultMaxSurvivors) {
        V_ = V;
        K_ = K;
        max_survivors_ = std::max(1, max_survivors);
        screen_bits_ = 8;
        q6_weights_.clear();
        q6_scales_f16_.clear();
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
        screen_bits_ = 8;
        q6_weights_.clear();
        q6_scales_f16_.clear();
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

    void build_from_f32_q6_g64(const float* w_f32, int V, int K, int max_survivors = kDefaultMaxSurvivors) {
        if (K <= 0 || (K % kQ6GroupSize) != 0) {
            build_from_f32(w_f32, V, K, max_survivors);
            return;
        }
        V_ = V;
        K_ = K;
        max_survivors_ = std::max(1, max_survivors);
        screen_bits_ = 6;
        q_weights_.clear();
        scales_.clear();
        const size_t G = static_cast<size_t>(K / kQ6GroupSize);
        const size_t row_bytes = G * static_cast<size_t>(kQ6BytesPerGroup);
        q6_weights_.assign(static_cast<size_t>(V) * row_bytes, 0u);
        q6_scales_f16_.assign(static_cast<size_t>(V) * G, 0u);
        err_l2_.assign(static_cast<size_t>(V), std::numeric_limits<float>::infinity());
        stats_ = HeadScreenStats{};
        stats_.vocab_size = static_cast<uint64_t>(V);

        for (int r = 0; r < V; ++r) {
            quantize_row_q6_g64_certified(
                w_f32 + static_cast<size_t>(r) * static_cast<size_t>(K), K,
                q6_weights_.data() + static_cast<size_t>(r) * row_bytes,
                q6_scales_f16_.data() + static_cast<size_t>(r) * G,
                err_l2_[static_cast<size_t>(r)]);
        }
    }

    void build_from_bf16_q6_g64(const uint16_t* w_bf16, int V, int K, int max_survivors = kDefaultMaxSurvivors) {
        if (K <= 0 || (K % kQ6GroupSize) != 0) {
            build_from_bf16(w_bf16, V, K, max_survivors);
            return;
        }
        V_ = V;
        K_ = K;
        max_survivors_ = std::max(1, max_survivors);
        screen_bits_ = 6;
        q_weights_.clear();
        scales_.clear();
        const size_t G = static_cast<size_t>(K / kQ6GroupSize);
        const size_t row_bytes = G * static_cast<size_t>(kQ6BytesPerGroup);
        q6_weights_.assign(static_cast<size_t>(V) * row_bytes, 0u);
        q6_scales_f16_.assign(static_cast<size_t>(V) * G, 0u);
        err_l2_.assign(static_cast<size_t>(V), std::numeric_limits<float>::infinity());
        stats_ = HeadScreenStats{};
        stats_.vocab_size = static_cast<uint64_t>(V);

        for (int r = 0; r < V; ++r) {
            quantize_row_bf16_to_q6_g64_certified(
                w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K), K,
                q6_weights_.data() + static_cast<size_t>(r) * row_bytes,
                q6_scales_f16_.data() + static_cast<size_t>(r) * G,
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
            const float yh = screen_dot_row(r, x);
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
            const float yh = screen_dot_row(r, x);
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
    int screen_bits() const noexcept { return screen_bits_; }
    const int8_t* q_weights() const noexcept { return q_weights_.data(); }
    const float* scales() const noexcept { return scales_.data(); }
    const uint8_t* q6_weights() const noexcept { return q6_weights_.data(); }
    const uint16_t* q6_scales_f16() const noexcept { return q6_scales_f16_.data(); }
    const float* err_l2() const noexcept { return err_l2_.data(); }
    const HeadScreenStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept {
        stats_ = HeadScreenStats{};
        stats_.vocab_size = static_cast<uint64_t>(V_);
    }
};

// SPEC-20C: Mathematically exact filtered sampling distribution over a certified survivor subset.
// Matches ink::build_filtered_distribution (src/sampling.hpp) bit-for-bit when the survivor set
// is guaranteed to contain all tokens surviving top_k / min_p / tail-mass pruning.
// Sets certified_ok = false (fail-closed) whenever any invariant or tail-mass certificate fails.
// Never consumes RNG on failure so the caller can safely fall back to exact full-vocab sampling.
inline std::vector<std::pair<double, int32_t>> build_filtered_distribution_from_survivors(
    const int32_t* survivor_ids, const float* survivor_logits, int sc,
    int vocab_size, float temp, float top_p, int top_k, float min_p,
    int32_t bias_tok, float bias_val,
    const std::vector<std::pair<int32_t, float>>* dry_penalties,
    double pruned_mass_ub,
    bool& certified_ok,
    bool tail_tightened = false,
    float tail_tau = -std::numeric_limits<float>::infinity()) {
    certified_ok = false;
    std::vector<std::pair<double, int32_t>> probs;
    if (!survivor_ids || !survivor_logits || sc <= 0 || vocab_size <= 0) return probs;
    if (!(temp > 0.0f) || !std::isfinite(temp)) return probs;
    if (!std::isfinite(pruned_mass_ub) || pruned_mass_ub < 0.0) return probs;

    const bool has_bias = (bias_tok >= 0 && bias_tok < vocab_size && bias_val != 0.0f);
    const bool has_dry = (dry_penalties != nullptr && !dry_penalties->empty());
    const bool tail_mass_mode = (top_k <= 0 && min_p <= 0.0f);
    if (tail_mass_mode && !(top_p < 1.0f)) {
        // Pure temperature sampling without top_k, min_p, or top_p requires exact full-vocab Z.
        return probs;
    }
    if (tail_tightened && !(top_p < 1.0f && std::isfinite(tail_tau))) {
        return probs;
    }

    // Build adjusted logits over unique valid survivors and verify bias_tok presence if active.
    struct AdjSurv {
        int32_t id;
        float val;
    };
    std::vector<AdjSurv> adj;
    adj.reserve(static_cast<size_t>(sc));
    bool saw_bias_tok = !has_bias;
    for (int i = 0; i < sc; ++i) {
        const int32_t id = survivor_ids[i];
        float v = survivor_logits[i];
        if (id < 0 || id >= vocab_size || !std::isfinite(v)) return probs;
        if (has_bias && id == bias_tok) {
            v += bias_val;
            saw_bias_tok = true;
        }
        if (has_dry) {
            for (const auto& kv : *dry_penalties) {
                if (kv.first == id) {
                    v -= kv.second;
                    break;
                }
            }
        }
        if (!std::isfinite(v)) return probs;
        adj.push_back({id, v});
    }
    if (!saw_bias_tok) return probs;

    // Sort by ascending id to match full-vocab scan order and deduplicate defensively.
    std::sort(adj.begin(), adj.end(), [](const AdjSurv& a, const AdjSurv& b) {
        return a.id < b.id;
    });
    size_t uniq_n = 0;
    for (size_t i = 0; i < adj.size(); ++i) {
        if (uniq_n == 0 || adj[i].id != adj[uniq_n - 1].id) {
            adj[uniq_n++] = adj[i];
        }
    }
    adj.resize(uniq_n);

    if (top_k > 0 && !tail_tightened && static_cast<int>(adj.size()) < std::min(top_k, vocab_size)) {
        return probs;
    }

    float max_l = adj[0].val;
    for (size_t i = 1; i < adj.size(); ++i) {
        if (adj[i].val > max_l) max_l = adj[i].val;
    }

    const float inv_t = 1.0f / temp;
    const double prune_eps = (vocab_size > 1024 && top_k <= 0 && min_p <= 0.0f) ? 1e-9 : 0.0;
    struct WeightedSurv {
        double w;
        int32_t id;
        float val;
    };
    std::vector<WeightedSurv> wprobs;
    wprobs.reserve(adj.size());
    double sum = 0.0;
    for (const auto& item : adj) {
        const double w = std::exp(static_cast<double>(item.val - max_l) * static_cast<double>(inv_t));
        sum += w;
        if (w > prune_eps) {
            wprobs.push_back({w, item.id, item.val});
        }
    }
    if (wprobs.empty() || !(sum > 0.0) || !std::isfinite(sum)) {
        return probs;
    }

    auto cmp_desc = [](const WeightedSurv& a, const WeightedSurv& b) {
        if (a.w != b.w) return a.w > b.w;
        return a.id < b.id;
    };
    bool sorted = false;
    if (top_k > 0 && top_k < vocab_size) {
        if (top_k < static_cast<int>(wprobs.size())) {
            std::partial_sort(wprobs.begin(), wprobs.begin() + top_k, wprobs.end(), cmp_desc);
            wprobs.resize(static_cast<size_t>(top_k));
        } else {
            // Preserve reference full-vocab top_k sort order even when survivor count <= top_k
            std::sort(wprobs.begin(), wprobs.end(), cmp_desc);
        }
        sorted = true;
        sum = 0.0;
        for (const auto& kv : wprobs) sum += kv.w;
    }

    if (min_p > 0.0f) {
        const double clamped_min_p = std::min(1.0, static_cast<double>(min_p));
        double max_w = 0.0;
        size_t best_idx = 0;
        for (size_t i = 0; i < wprobs.size(); ++i) {
            if (i == 0 || wprobs[i].w > max_w ||
                (wprobs[i].w == max_w && wprobs[i].id < wprobs[best_idx].id)) {
                max_w = wprobs[i].w;
                best_idx = i;
            }
        }
        auto best_pair = wprobs[best_idx];
        const double thresh = clamped_min_p * max_w;
        size_t write = 0;
        for (size_t i = 0; i < wprobs.size(); ++i) {
            if (wprobs[i].w >= thresh) {
                wprobs[write++] = wprobs[i];
            }
        }
        if (write == 0) {
            wprobs[0] = best_pair;
            write = 1;
        }
        wprobs.resize(write);
        sum = 0.0;
        for (const auto& kv : wprobs) sum += kv.w;
    }

    if (top_p < 1.0f) {
        if (!sorted) {
            std::sort(wprobs.begin(), wprobs.end(), cmp_desc);
        }
        struct CutRes {
            size_t cut;
            bool reached;
        };
        auto compute_cut = [&](double denom) -> CutRes {
            if (!(top_p > 0.0f)) return {1u, true};
            if (!(denom > 0.0) || !std::isfinite(denom)) return {wprobs.size(), false};
            double cum = 0.0;
            for (size_t i = 0; i < wprobs.size(); ++i) {
                cum += wprobs[i].w / denom;
                if (cum >= static_cast<double>(top_p)) {
                    return {i + 1u, true};
                }
            }
            return {wprobs.size(), false};
        };
        const CutRes cut_mid = compute_cut(sum);
        if (tail_mass_mode || tail_tightened) {
            // Rigorous outward accumulation-error bounds covering BOTH:
            // (a) GPU FP32 accumulation of pruned mass + discarded z <= -80 tail, and
            // (b) Host FP64 retained-term accumulation discrepancy between full-vocab and survivor-only sums.
            const double gamma_v = higham_gamma_f32(vocab_size);
            if (!(gamma_v < 0.25)) return probs;
            constexpr double kFloat64UnitRoundoff = 1.1102230246251565e-16; // 2^-53
            const double vu64 = static_cast<double>(vocab_size) * kFloat64UnitRoundoff;
            if (!(vu64 < 0.25)) return probs;
            const double gamma64 = vu64 / (1.0 - vu64);
            const double fp64_sum_err = 4.0 * gamma64 * sum;
            const double pruned_ub_strict =
                pruned_mass_ub * (1.0 + 4.0 * gamma_v) + static_cast<double>(vocab_size) * 1.81e-35;

            double uncertain_kept = 0.0;
            if (tail_tightened) {
                for (size_t i = 0; i < cut_mid.cut; ++i) {
                    if (wprobs[i].val < tail_tau) {
                        return probs;
                    }
                }
                for (size_t i = cut_mid.cut; i < wprobs.size(); ++i) {
                    if (wprobs[i].val < tail_tau) {
                        uncertain_kept += wprobs[i].w;
                    }
                }
            }
            const double sum_lo = sum - fp64_sum_err - uncertain_kept * (1.0 + 4.0 * gamma64);
            const double sum_hi = sum + fp64_sum_err + pruned_ub_strict;
            const CutRes cut_lo = compute_cut(sum_lo);
            const CutRes cut_hi = compute_cut(sum_hi);
            // Both endpoints must actually REACH top_p (never certify on survivor exhaustion!) at identical cut.
            if (!(sum_lo > 0.0) || !cut_lo.reached || !cut_hi.reached ||
                cut_lo.cut != cut_mid.cut || cut_hi.cut != cut_mid.cut) {
                return probs;
            }
        }
        wprobs.resize(cut_mid.cut);
        sum = 0.0;
        for (const auto& kv : wprobs) sum += kv.w;
    }

    if (!(sum > 0.0) || !std::isfinite(sum)) {
        return probs;
    }
    const double inv_sum = 1.0 / sum;
    probs.reserve(wprobs.size());
    for (const auto& kv : wprobs) probs.push_back({kv.w * inv_sum, kv.id});
    certified_ok = true;
    return probs;
}

} // namespace screen
} // namespace ink
