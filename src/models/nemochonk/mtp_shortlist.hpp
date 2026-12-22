#pragma once
#include "models/nemochonk/config.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace ink {

static constexpr int kNemoChonkDefaultMtpDraftVocab = 65536;
static constexpr int kNemoChonkEagle3TapBlock0 = 3;
static constexpr int kNemoChonkEagle3TapBlock1 = 21;
static constexpr int kNemoChonkQ4GroupSize = 32;

inline uint16_t nemochonk_f32_to_bf16_rn(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float nemochonk_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline uint16_t nemochonk_f32_to_f16_rn(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp_u = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp_u == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int exp = static_cast<int>(exp_u) - 112;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x800000u) >> (13 - exp);
        return static_cast<uint16_t>(sign | ((m + 1u) >> 1));
    }
    const uint32_t round_bit = (mant & 0x1000u) ? 1u : 0u;
    uint32_t m10 = (mant >> 13) + round_bit;
    uint32_t e5 = static_cast<uint32_t>(exp);
    if (m10 >= 0x400u) {
        m10 = 0u;
        ++e5;
        if (e5 >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (e5 << 10) | (m10 & 0x3FFu));
}

inline float nemochonk_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 113u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline int nemochonk_resolve_mtp_draft_vocab(int vocab_size, int requested_draft_vocab, int align = 128) {
    if (vocab_size <= 0 || requested_draft_vocab == 0) {
        return 0;
    }
    int step = (align >= 16) ? align : 16;
    int target = (requested_draft_vocab < 0)
        ? ((vocab_size > kNemoChonkDefaultMtpDraftVocab) ? kNemoChonkDefaultMtpDraftVocab : 0)
        : requested_draft_vocab;
    if (target <= 0 || target >= vocab_size) {
        return 0;
    }
    target = (target / step) * step;
    if (target < step) {
        target = (vocab_size >= step) ? step : 0;
    }
    return (target > 0 && target < vocab_size) ? target : 0;
}

inline std::vector<int32_t> nemochonk_build_mtp_shortlist_ids(
    int vocab_size,
    int draft_vocab,
    const std::vector<int32_t>* custom_ids = nullptr) {
    std::vector<int32_t> ids;
    if (vocab_size <= 0 || draft_vocab <= 0 || draft_vocab >= vocab_size) {
        return ids;
    }
    ids.reserve(static_cast<size_t>(draft_vocab));
    if (custom_ids != nullptr && !custom_ids->empty()) {
        std::unordered_set<int32_t> seen;
        seen.reserve(static_cast<size_t>(draft_vocab) * 2u);
        for (int32_t vid : *custom_ids) {
            if (vid >= 0 && vid < vocab_size && seen.insert(vid).second) {
                ids.push_back(vid);
                if (static_cast<int>(ids.size()) == draft_vocab) break;
            }
        }
        for (int32_t vid = 0; vid < vocab_size && static_cast<int>(ids.size()) < draft_vocab; ++vid) {
            if (seen.insert(vid).second) {
                ids.push_back(vid);
            }
        }
    } else {
        ids.resize(static_cast<size_t>(draft_vocab));
        for (int32_t i = 0; i < draft_vocab; ++i) {
            ids[static_cast<size_t>(i)] = i;
        }
    }
    return ids;
}

inline bool nemochonk_is_identity_shortlist(const std::vector<int32_t>& row_to_vocab) {
    for (size_t i = 0; i < row_to_vocab.size(); ++i) {
        if (row_to_vocab[i] != static_cast<int32_t>(i)) {
            return false;
        }
    }
    return true;
}

inline void nemochonk_quantize_f32_group32_to_q4(
    const float* vals,
    uint8_t* out_q4_16b,
    uint16_t* out_scale_f16) {
    float amax = 0.0f;
    for (int i = 0; i < kNemoChonkQ4GroupSize; ++i) {
        const float a = std::fabs(vals[i]);
        if (a > amax) amax = a;
    }
    const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
    const uint16_t sc_h = nemochonk_f32_to_f16_rn(scale);
    *out_scale_f16 = sc_h;
    const float sc_eff = nemochonk_f16_to_f32(sc_h);
    const float inv = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    for (int j = 0; j < 16; ++j) {
        const int q0 = std::clamp(static_cast<int>(std::lrintf(vals[2 * j] * inv)), -7, 7) + 8;
        const int q1 = std::clamp(static_cast<int>(std::lrintf(vals[2 * j + 1] * inv)), -7, 7) + 8;
        out_q4_16b[j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
}

inline void nemochonk_quantize_bf16_row_to_q4(
    const uint16_t* bf16_row,
    int cols,
    uint8_t* out_q4,
    uint16_t* out_scales_f16) {
    const int n_groups = cols / kNemoChonkQ4GroupSize;
    float tmp[kNemoChonkQ4GroupSize];
    for (int g = 0; g < n_groups; ++g) {
        const uint16_t* src = bf16_row + static_cast<size_t>(g) * kNemoChonkQ4GroupSize;
        for (int i = 0; i < kNemoChonkQ4GroupSize; ++i) {
            tmp[i] = nemochonk_bf16_to_f32(src[i]);
        }
        nemochonk_quantize_f32_group32_to_q4(
            tmp,
            out_q4 + static_cast<size_t>(g) * 16u,
            out_scales_f16 + static_cast<size_t>(g));
    }
}

inline void nemochonk_quantize_fp8_row_to_q4(
    const uint8_t* fp8_row,
    const float* scale_f32,
    const uint8_t* scale_u8,
    int cols,
    uint8_t* out_q4,
    uint16_t* out_scales_f16) {
    const int n_groups = cols / kNemoChonkQ4GroupSize;
    float tmp[kNemoChonkQ4GroupSize];
    for (int g = 0; g < n_groups; ++g) {
        float sc = 1.0f;
        if (scale_f32 != nullptr) {
            sc = scale_f32[g];
        } else if (scale_u8 != nullptr) {
            sc = std::ldexp(1.0f, static_cast<int>(scale_u8[g]) - 127);
        }
        const uint8_t* src = fp8_row + static_cast<size_t>(g) * kNemoChonkQ4GroupSize;
        for (int i = 0; i < kNemoChonkQ4GroupSize; ++i) {
            tmp[i] = nemochonk_fp8_e4m3_to_f32(src[i]) * sc;
        }
        nemochonk_quantize_f32_group32_to_q4(
            tmp,
            out_q4 + static_cast<size_t>(g) * 16u,
            out_scales_f16 + static_cast<size_t>(g));
    }
}

inline float nemochonk_q4_row_dot_f32(
    const uint8_t* q4_row,
    const uint16_t* scales_f16,
    const float* x,
    int cols) {
    const int n_groups = cols / kNemoChonkQ4GroupSize;
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const float sc = nemochonk_f16_to_f32(scales_f16[g]);
        const uint8_t* qp = q4_row + static_cast<size_t>(g) * 16u;
        const float* xp = x + static_cast<size_t>(g) * kNemoChonkQ4GroupSize;
        float gsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qp[j];
            const float w0 = static_cast<float>(static_cast<int>(byte & 0xFu) - 8);
            const float w1 = static_cast<float>(static_cast<int>((byte >> 4) & 0xFu) - 8);
            gsum = std::fmaf(w0, xp[2 * j], gsum);
            gsum = std::fmaf(w1, xp[2 * j + 1], gsum);
        }
        acc = std::fmaf(gsum, sc, acc);
    }
    return acc;
}

inline void nemochonk_eagle3_unit_rmsnorm_bf16(
    const uint16_t* src,
    uint16_t* dst,
    int dim,
    float eps) {
    float sq = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float v = nemochonk_bf16_to_f32(src[d]);
        sq = std::fmaf(v, v, sq);
    }
    const float inv = 1.0f / std::sqrt(sq / static_cast<float>(dim) + eps);
    for (int d = 0; d < dim; ++d) {
        dst[d] = nemochonk_f32_to_bf16_rn(nemochonk_bf16_to_f32(src[d]) * inv);
    }
}

inline void nemochonk_eagle3_build_hcat_bf16(
    const uint16_t* u0,
    const uint16_t* u1,
    const uint16_t* h_final,
    uint16_t* h_cat,
    int dim,
    float eps) {
    std::memcpy(h_cat, u0, static_cast<size_t>(dim) * sizeof(uint16_t));
    std::memcpy(h_cat + dim, u1, static_cast<size_t>(dim) * sizeof(uint16_t));
    nemochonk_eagle3_unit_rmsnorm_bf16(h_final, h_cat + 2 * dim, dim, eps);
}

inline void nemochonk_eagle3_fuse_3tap_bf16(
    const uint16_t* u0,
    const uint16_t* u1,
    const uint16_t* h_final,
    const uint16_t* fc_3tap_bf16,
    uint16_t* out_fused,
    int dim,
    float eps) {
    std::vector<uint16_t> h_cat(static_cast<size_t>(3 * dim));
    nemochonk_eagle3_build_hcat_bf16(u0, u1, h_final, h_cat.data(), dim, eps);
    const int in_dim = 3 * dim;
    for (int r = 0; r < dim; ++r) {
        const uint16_t* wrow = fc_3tap_bf16 + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        float acc = 0.0f;
        for (int c = 0; c < in_dim; ++c) {
            acc = std::fmaf(nemochonk_bf16_to_f32(wrow[c]), nemochonk_bf16_to_f32(h_cat[c]), acc);
        }
        const float delta = nemochonk_bf16_to_f32(nemochonk_f32_to_bf16_rn(acc));
        const float base = nemochonk_bf16_to_f32(h_final[r]);
        out_fused[r] = nemochonk_f32_to_bf16_rn(base + delta);
    }
}

struct NemoChonkEagle3Overlay {
    SafetensorsFile st;
    bool loaded = false;

    void open(const std::string& path) {
        if (path.empty()) return;
        st.open(path);
        loaded = true;
    }

    bool active() const { return loaded; }

    const SafetensorsFile* resolve_tensor(
        const SafetensorsFile& base,
        const std::string& overlay_key,
        const std::string& base_key,
        std::string& out_key) const {
        if (loaded && !overlay_key.empty() && st.has(overlay_key)) {
            out_key = overlay_key;
            return &st;
        }
        out_key = base_key;
        return &base;
    }

    const SafetensorsFile* resolve_linear(
        const SafetensorsFile& base,
        const std::string& overlay_base,
        const std::string& base_name,
        std::string& out_base) const {
        if (loaded && !overlay_base.empty() &&
            (st.has(overlay_base + ".weight") || st.has(overlay_base + ".trellis"))) {
            out_base = overlay_base;
            return &st;
        }
        out_base = base_name;
        return &base;
    }

    bool has_3tap(const SafetensorsFile& base, const SafetensorsFile*& out_st) const {
        if (loaded && (st.has("mtp_fc_3tap.weight") || st.has("mtp_fc_3tap.trellis"))) {
            out_st = &st;
            return true;
        }
        if (base.has("mtp_fc_3tap.weight") || base.has("mtp_fc_3tap.trellis")) {
            out_st = &base;
            return true;
        }
        out_st = nullptr;
        return false;
    }

    static void validate_3tap_shape(const SafetensorsFile& src, int dim) {
        if (src.has("mtp_fc_3tap.weight")) {
            const auto& ti = src.info("mtp_fc_3tap.weight");
            if (ti.shape.size() < 2 || ti.shape[0] != dim || ti.shape[1] != 3 * dim) {
                throw std::runtime_error(
                    "mtp_fc_3tap.weight shape mismatch: expected [" + std::to_string(dim) +
                    ", " + std::to_string(3 * dim) + "]");
            }
            return;
        }
        const auto& ti = src.info("mtp_fc_3tap.trellis");
        const int64_t exp_tk = static_cast<int64_t>(3 * dim) / 16;
        const int64_t exp_tn = static_cast<int64_t>(dim) / 16;
        if (ti.shape.size() != 3 || ti.shape[0] != exp_tk || ti.shape[1] != exp_tn) {
            throw std::runtime_error(
                "mtp_fc_3tap.trellis shape mismatch: expected [" + std::to_string(exp_tk) +
                ", " + std::to_string(exp_tn) + ", *]");
        }
    }
};

inline bool nemochonk_build_q4_draft_head_host(
    const SafetensorsFile& st,
    const std::string& lm_base,
    int cols,
    const std::vector<int32_t>& ids,
    bool is_identity,
    std::vector<uint8_t>& out_q4,
    std::vector<uint16_t>& out_sc) {
    const int dv = static_cast<int>(ids.size());
    if (dv <= 0 || cols <= 0 || (cols % kNemoChonkQ4GroupSize) != 0 || !st.has(lm_base + ".weight")) {
        return false;
    }
    const int ng = cols / kNemoChonkQ4GroupSize;
    out_q4.resize(static_cast<size_t>(dv) * static_cast<size_t>(cols / 2));
    out_sc.resize(static_cast<size_t>(dv) * static_cast<size_t>(ng));
    const auto& wti = st.info(lm_base + ".weight");
    const int n_thr = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));

    if (wti.dtype == "BF16") {
        std::vector<uint16_t> raw_w(static_cast<size_t>(dv) * static_cast<size_t>(cols));
        if (is_identity) {
            st.read_slice(lm_base + ".weight", 0u, raw_w.data(), raw_w.size() * sizeof(uint16_t));
        } else {
            for (int r = 0; r < dv; ++r) {
                st.read_slice(lm_base + ".weight",
                              static_cast<size_t>(ids[static_cast<size_t>(r)]) * static_cast<size_t>(cols) * sizeof(uint16_t),
                              raw_w.data() + static_cast<size_t>(r) * static_cast<size_t>(cols),
                              static_cast<size_t>(cols) * sizeof(uint16_t));
            }
        }
        std::vector<std::thread> workers;
        for (int t = 0; t < n_thr; ++t) {
            workers.emplace_back([&, t]() {
                const int r0 = (dv * t) / n_thr;
                const int r1 = (dv * (t + 1)) / n_thr;
                for (int r = r0; r < r1; ++r) {
                    nemochonk_quantize_bf16_row_to_q4(
                        raw_w.data() + static_cast<size_t>(r) * static_cast<size_t>(cols), cols,
                        out_q4.data() + static_cast<size_t>(r) * static_cast<size_t>(cols / 2),
                        out_sc.data() + static_cast<size_t>(r) * static_cast<size_t>(ng));
                }
            });
        }
        for (auto& th : workers) th.join();
        return true;
    }

    if (wti.dtype == "F8_E4M3") {
        const std::string sn = st.has(lm_base + ".weight_scale")
            ? (lm_base + ".weight_scale")
            : (lm_base + ".qscale_weight");
        if (!st.has(sn)) return false;
        const auto& sti = st.info(sn);
        const bool is_u8 = (sti.dtype == "U8" || sti.dtype == "F8_E8M0");
        const bool is_f32 = (sti.dtype == "F32");
        const bool is_bf16 = (sti.dtype == "BF16");
        const bool is_f16 = (sti.dtype == "F16");
        if (!is_u8 && !is_f32 && !is_bf16 && !is_f16) return false;

        std::vector<uint8_t> raw_w(static_cast<size_t>(dv) * static_cast<size_t>(cols));
        std::vector<float> raw_sf;
        std::vector<uint8_t> raw_su;
        if (is_u8) {
            raw_su.resize(static_cast<size_t>(dv) * static_cast<size_t>(ng));
        } else {
            raw_sf.resize(static_cast<size_t>(dv) * static_cast<size_t>(ng));
        }
        if (is_identity) {
            st.read_slice(lm_base + ".weight", 0u, raw_w.data(), raw_w.size());
            if (is_u8) {
                st.read_slice(sn, 0u, raw_su.data(), raw_su.size());
            } else if (is_f32) {
                st.read_slice(sn, 0u, raw_sf.data(), raw_sf.size() * sizeof(float));
            } else {
                std::vector<uint16_t> raw_s16(raw_sf.size());
                st.read_slice(sn, 0u, raw_s16.data(), raw_s16.size() * sizeof(uint16_t));
                for (size_t i = 0; i < raw_s16.size(); ++i) {
                    raw_sf[i] = is_bf16 ? nemochonk_bf16_to_f32(raw_s16[i]) : nemochonk_f16_to_f32(raw_s16[i]);
                }
            }
        } else {
            std::vector<uint16_t> row_s16(is_bf16 || is_f16 ? static_cast<size_t>(ng) : 0u);
            for (int r = 0; r < dv; ++r) {
                const size_t vid = static_cast<size_t>(ids[static_cast<size_t>(r)]);
                st.read_slice(lm_base + ".weight", vid * static_cast<size_t>(cols),
                              raw_w.data() + static_cast<size_t>(r) * static_cast<size_t>(cols), static_cast<size_t>(cols));
                if (is_u8) {
                    st.read_slice(sn, vid * static_cast<size_t>(ng),
                                  raw_su.data() + static_cast<size_t>(r) * static_cast<size_t>(ng), static_cast<size_t>(ng));
                } else if (is_f32) {
                    st.read_slice(sn, vid * static_cast<size_t>(ng) * sizeof(float),
                                  raw_sf.data() + static_cast<size_t>(r) * static_cast<size_t>(ng), static_cast<size_t>(ng) * sizeof(float));
                } else {
                    st.read_slice(sn, vid * static_cast<size_t>(ng) * sizeof(uint16_t),
                                  row_s16.data(), static_cast<size_t>(ng) * sizeof(uint16_t));
                    float* dst_row = raw_sf.data() + static_cast<size_t>(r) * static_cast<size_t>(ng);
                    for (int g = 0; g < ng; ++g) {
                        dst_row[g] = is_bf16 ? nemochonk_bf16_to_f32(row_s16[static_cast<size_t>(g)])
                                             : nemochonk_f16_to_f32(row_s16[static_cast<size_t>(g)]);
                    }
                }
            }
        }
        std::vector<std::thread> workers;
        for (int t = 0; t < n_thr; ++t) {
            workers.emplace_back([&, t]() {
                const int r0 = (dv * t) / n_thr;
                const int r1 = (dv * (t + 1)) / n_thr;
                for (int r = r0; r < r1; ++r) {
                    nemochonk_quantize_fp8_row_to_q4(
                        raw_w.data() + static_cast<size_t>(r) * static_cast<size_t>(cols),
                        raw_sf.empty() ? nullptr : (raw_sf.data() + static_cast<size_t>(r) * static_cast<size_t>(ng)),
                        raw_su.empty() ? nullptr : (raw_su.data() + static_cast<size_t>(r) * static_cast<size_t>(ng)),
                        cols,
                        out_q4.data() + static_cast<size_t>(r) * static_cast<size_t>(cols / 2),
                        out_sc.data() + static_cast<size_t>(r) * static_cast<size_t>(ng));
                }
            });
        }
        for (auto& th : workers) th.join();
        return true;
    }

    return false;
}

inline void nemochonk_shortlist_rejection_marginal(
    const std::vector<float>& target_p,
    const std::vector<int32_t>& row_to_vocab,
    const std::vector<float>& shortlist_q,
    std::vector<float>& out_marginal) {
    const size_t V = target_p.size();
    std::vector<float> full_q(V, 0.0f);
    for (size_t r = 0; r < row_to_vocab.size() && r < shortlist_q.size(); ++r) {
        const int32_t vid = row_to_vocab[r];
        if (vid >= 0 && static_cast<size_t>(vid) < V) {
            full_q[static_cast<size_t>(vid)] += shortlist_q[r];
        }
    }
    double accept_mass = 0.0;
    std::vector<double> residual(V, 0.0);
    double res_sum = 0.0;
    for (size_t v = 0; v < V; ++v) {
        const double pv = static_cast<double>(target_p[v]);
        const double qv = static_cast<double>(full_q[v]);
        const double acc = std::min(pv, qv);
        accept_mass += acc;
        const double r = std::max(0.0, pv - qv);
        residual[v] = r;
        res_sum += r;
    }
    const double reject_prob = std::max(0.0, 1.0 - accept_mass);
    out_marginal.resize(V);
    for (size_t v = 0; v < V; ++v) {
        const double pv = static_cast<double>(target_p[v]);
        const double qv = static_cast<double>(full_q[v]);
        const double acc_v = std::min(pv, qv);
        const double rej_v = (res_sum > 0.0) ? (reject_prob * (residual[v] / res_sum)) : 0.0;
        out_marginal[v] = static_cast<float>(acc_v + rej_v);
    }
}

inline int32_t nemochonk_shortlist_rejection_sample_step(
    const std::vector<float>& target_p,
    const std::vector<int32_t>& row_to_vocab,
    const std::vector<float>& shortlist_q,
    std::mt19937& rng) {
    const size_t V = target_p.size();
    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
    float u_prop = udist(rng);
    size_t chosen_r = shortlist_q.size() - 1u;
    float cdf = 0.0f;
    for (size_t r = 0; r < shortlist_q.size(); ++r) {
        cdf += shortlist_q[r];
        if (u_prop <= cdf) {
            chosen_r = r;
            break;
        }
    }
    const int32_t draft_tok = row_to_vocab[chosen_r];
    const float qd = shortlist_q[chosen_r];
    const float pd = target_p[static_cast<size_t>(draft_tok)];
    if (qd > 0.0f && udist(rng) <= std::min(1.0f, pd / qd)) {
        return draft_tok;
    }
    std::vector<float> full_q(V, 0.0f);
    for (size_t r = 0; r < row_to_vocab.size() && r < shortlist_q.size(); ++r) {
        full_q[static_cast<size_t>(row_to_vocab[r])] += shortlist_q[r];
    }
    double res_sum = 0.0;
    for (size_t v = 0; v < V; ++v) {
        res_sum += std::max(0.0, static_cast<double>(target_p[v]) - static_cast<double>(full_q[v]));
    }
    double u_res = static_cast<double>(udist(rng)) * res_sum;
    double rcdf = 0.0;
    for (size_t v = 0; v < V; ++v) {
        rcdf += std::max(0.0, static_cast<double>(target_p[v]) - static_cast<double>(full_q[v]));
        if (u_res <= rcdf) {
            return static_cast<int32_t>(v);
        }
    }
    return static_cast<int32_t>(V - 1u);
}

}
