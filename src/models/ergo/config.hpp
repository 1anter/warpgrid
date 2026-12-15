#pragma once
#include "expert_offload.hpp"
#include "json.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ink {

enum class ErgoExpertQuant : uint8_t {
    MXFP4 = 0,
    Q3_G32 = 1,
    Q2_G32 = 2,
    Q2_G64 = 3,
    Q2_UP_Q3_DN = 4,
    Q2_K_ASYM = 5,
    Q3_G64 = 6,
    Q2_K_H64 = 7,
    Q1_58_H64 = 8,
    EXL3 = 9,
};

inline bool ergo_expert_is_hadamard(ErgoExpertQuant q) {
    return q == ErgoExpertQuant::Q2_K_H64 || q == ErgoExpertQuant::Q1_58_H64;
}

inline const char* ergo_expert_quant_name(ErgoExpertQuant q) {
    switch (q) {
        case ErgoExpertQuant::MXFP4: return "mxfp4";
        case ErgoExpertQuant::Q3_G32: return "q3_g32";
        case ErgoExpertQuant::Q2_G32: return "q2_g32";
        case ErgoExpertQuant::Q2_G64: return "q2_g64";
        case ErgoExpertQuant::Q2_UP_Q3_DN: return "q2_up_q3_dn";
        case ErgoExpertQuant::Q2_K_ASYM: return "q2_k_asym";
        case ErgoExpertQuant::Q3_G64: return "q3_g64";
        case ErgoExpertQuant::Q2_K_H64: return "q2_k_h64";
        case ErgoExpertQuant::Q1_58_H64: return "q1_58_h64";
        case ErgoExpertQuant::EXL3: return "exl3";
    }
    return "mxfp4";
}

inline ErgoExpertQuant parse_ergo_expert_quant(const std::string& s) {
    if (s == "q3_g32" || s == "Q3_G32") return ErgoExpertQuant::Q3_G32;
    if (s == "q2_g32" || s == "Q2_G32") return ErgoExpertQuant::Q2_G32;
    if (s == "q2_g64" || s == "Q2_G64") return ErgoExpertQuant::Q2_G64;
    if (s == "q2_up_q3_dn" || s == "Q2_UP_Q3_DN") return ErgoExpertQuant::Q2_UP_Q3_DN;
    if (s == "q2_k_asym" || s == "Q2_K_ASYM") return ErgoExpertQuant::Q2_K_ASYM;
    if (s == "q3_g64" || s == "Q3_G64") return ErgoExpertQuant::Q3_G64;
    if (s == "q2_k_h64" || s == "Q2_K_H64") return ErgoExpertQuant::Q2_K_H64;
    if (s == "q1_58_h64" || s == "Q1_58_H64") return ErgoExpertQuant::Q1_58_H64;
    if (s == "exl3" || s == "EXL3") return ErgoExpertQuant::EXL3;
    return ErgoExpertQuant::MXFP4;
}

// EXL3 (mul1 trellis) bit-width and byte-size utilities.
// A trellis tensor has shape [K_in/16, N_out/16, bpb] with dtype=I16, where bpb = int(16 * K_bpw)
// is an even integer in [16, 128] (supporting 1.0..8.0 bpw in 1/8-bit steps: integer 1..8,
// half-bit 1.5/2.5/3.5, quarter-bit 2.25/2.75/3.25, eighth-bit 2.625, etc.).
struct ErgoExl3Spec {
    static constexpr bool is_valid_bpb(uint16_t bpb) {
        return bpb >= 16u && bpb <= 128u && ((bpb & 1u) == 0u);
    }

    static constexpr bool is_integer_bpb(uint16_t bpb) {
        return is_valid_bpb(bpb) && ((bpb & 15u) == 0u);
    }

    static constexpr bool is_half_bpb(uint16_t bpb) {
        return is_valid_bpb(bpb) && ((bpb & 15u) == 8u);
    }

    static inline uint16_t bpb_from_bpw(double bpw) {
        long long v = std::llround(bpw * 16.0);
        if (v < 16) v = 16;
        if (v > 128) v = 128;
        if ((v & 1LL) != 0) ++v;
        return static_cast<uint16_t>(v);
    }

    static constexpr double bpw_from_bpb(uint16_t bpb) {
        return static_cast<double>(bpb) / 16.0;
    }

    static constexpr uint32_t frac_mask_for_bpb(uint16_t bpb) {
        const uint32_t extra = bpb & 15u;
        if (extra == 0u) return 0u;
        if (extra == 8u) return 0xAAAAu;
        uint32_t mask = 0u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            if ((((j + 1u) * extra) >> 4) > ((j * extra) >> 4)) {
                mask |= (1u << j);
            }
        }
        return mask;
    }

    static constexpr size_t trellis_bytes(int rows_out, int cols_in, uint16_t bpb) {
        return (size_t)(cols_in / 16) * (size_t)(rows_out / 16) * (size_t)bpb * sizeof(uint16_t);
    }

    static constexpr size_t linear_bytes(int rows_out, int cols_in, uint16_t bpb) {
        return trellis_bytes(rows_out, cols_in, bpb) +
               ((size_t)cols_in + (size_t)rows_out) * sizeof(uint16_t);
    }

    static inline float f16_bits_to_f32(uint16_t h) {
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t u = 0;
        if (e == 0) {
            if (m == 0) {
                u = s;
            } else {
                float f = (float)m * (1.0f / 16777216.0f);
                return s ? -f : f;
            }
        } else if (e == 31) {
            u = s | 0x7F800000u | (m << 13);
        } else {
            u = s | ((e + 112u) << 23) | (m << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    }

    static inline uint16_t f32_to_f16_bits(float f) {
        uint32_t x = 0;
        std::memcpy(&x, &f, sizeof(x));
        uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
        int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return sign;
            mant = (mant | 0x00800000u) >> (1 - exp);
            uint32_t rb = (mant + 0x00000FFFu + ((mant >> 13) & 1u)) >> 13;
            return (uint16_t)(sign | rb);
        }
        if (exp >= 31) {
            if (((x >> 23) & 0xFFu) == 0xFFu && mant != 0) {
                return (uint16_t)(sign | 0x7E00u | (mant >> 13));
            }
            return (uint16_t)(sign | 0x7C00u);
        }
        uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
        if (rounded & 0x00800000u) {
            rounded = 0;
            ++exp;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
        return (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)(rounded >> 13));
    }

    static inline float decode_mul1_host(uint16_t state) {
        uint32_t x = (uint32_t)state * 0x83DCD12Du;
        uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu) + 0x6400u;
        float fsum = f16_bits_to_f32((uint16_t)sum);
        float k_inv = f16_bits_to_f32(0x1EEEu);
        float k_bias = f16_bits_to_f32(0xC931u);
        return f16_bits_to_f32(f32_to_f16_bits(fsum * k_inv + k_bias));
    }

    static inline void decode_tile_host(const uint32_t* tile_words, uint16_t bpb, float out_16x16[16][16]) {
        const int nw = (int)(bpb >> 1);
        const int ka = (int)(bpb >> 4);
        const uint32_t mask = frac_mask_for_bpb(bpb);
        const int R = nw * 32;
        int prefix[16];
        int acc = 0;
        for (int j = 0; j < 16; ++j) {
            acc += ka + (int)((mask >> j) & 1u);
            prefix[j] = acc;
        }
        for (int i = 0; i < 256; ++i) {
            const int end_bit = (i >> 4) * (int)bpb + prefix[i & 15];
            int start = (end_bit - 16) % R;
            if (start < 0) start += R;
            const int wi = start >> 5;
            const int o = start & 31;
            const uint64_t v = ((uint64_t)tile_words[wi] << 32) | (uint64_t)tile_words[(wi + 1) % nw];
            const uint16_t state = (uint16_t)((v >> (48 - o)) & 0xFFFFu);
            const int lane = i >> 3;
            const int j = i & 7;
            const int r0 = (lane & 3) * 2;
            const int c0 = lane >> 2;
            const int r = r0 + (j & 1) + ((j & 2) ? 8 : 0);
            const int c = c0 + ((j & 4) ? 8 : 0);
            out_16x16[r][c] = decode_mul1_host(state);
        }
    }

    static inline void fwht128_host(float* v, size_t n) {
        if ((n & 127u) != 0u) {
            throw std::invalid_argument("ErgoExl3Spec::fwht128_host: length must be a multiple of 128");
        }
        const float inv_sqrt128 = 0.08838834764831845f;
        for (size_t base = 0; base < n; base += 128) {
            for (size_t len = 1; len < 128; len <<= 1) {
                for (size_t i = 0; i < 128; i += (len << 1)) {
                    for (size_t j = 0; j < len; ++j) {
                        float a = v[base + i + j];
                        float b = v[base + i + j + len];
                        v[base + i + j] = a + b;
                        v[base + i + j + len] = a - b;
                    }
                }
            }
            for (size_t i = 0; i < 128; ++i) v[base + i] *= inv_sqrt128;
        }
    }
};

struct ErgoExpertLayout {
    ErgoExpertQuant quant = ErgoExpertQuant::MXFP4;
    int hidden_size = 8192;
    int moe_inter = 4096;
    uint16_t up_bpb = 0;
    uint16_t down_bpb = 0;

    size_t off_up_a = 0, len_up_a = 0;
    size_t off_up_b = 0, len_up_b = 0;
    size_t off_up_sc = 0, len_up_sc = 0;

    size_t off_down_a = 0, len_down_a = 0;
    size_t off_down_b = 0, len_down_b = 0;
    size_t off_down_sc = 0, len_down_sc = 0;

    size_t total_bytes = 0;

    static size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }

    static ErgoExpertLayout make_exl3(int D, int I, uint16_t up_bpb_in, uint16_t down_bpb_in) {
        if (!ErgoExl3Spec::is_valid_bpb(up_bpb_in) || !ErgoExl3Spec::is_valid_bpb(down_bpb_in)) {
            throw std::runtime_error("ErgoExpertLayout::make_exl3: invalid EXL3 bpb (" +
                                     std::to_string(up_bpb_in) + ", " + std::to_string(down_bpb_in) + ")");
        }
        ErgoExpertLayout l{};
        l.quant = ErgoExpertQuant::EXL3;
        l.hidden_size = D;
        l.moe_inter = I;
        l.up_bpb = up_bpb_in;
        l.down_bpb = down_bpb_in;
        size_t cur = 0;
        auto add = [&](size_t& off, size_t& len, size_t bytes) {
            off = cur;
            len = bytes;
            cur = align64(cur + bytes);
        };
        // up_proj: [I, D], trellis [D/16, I/16, up_bpb] I16, suh [D] F16, svh [I] F16
        add(l.off_up_a, l.len_up_a, ErgoExl3Spec::trellis_bytes(I, D, up_bpb_in));
        add(l.off_up_sc, l.len_up_sc, (size_t)D * sizeof(uint16_t));
        add(l.off_up_b, l.len_up_b, (size_t)I * sizeof(uint16_t));
        // down_proj: [D, I], trellis [I/16, D/16, down_bpb] I16, suh [I] F16, svh [D] F16
        add(l.off_down_a, l.len_down_a, ErgoExl3Spec::trellis_bytes(D, I, down_bpb_in));
        add(l.off_down_sc, l.len_down_sc, (size_t)I * sizeof(uint16_t));
        add(l.off_down_b, l.len_down_b, (size_t)D * sizeof(uint16_t));
        l.total_bytes = cur;
        return l;
    }

    static ErgoExpertLayout make(ErgoExpertQuant q, int D, int I) {
        if (q == ErgoExpertQuant::EXL3) {
            return make_exl3(D, I, 40u, 40u);
        }
        ErgoExpertLayout l{};
        l.quant = q;
        l.hidden_size = D;
        l.moe_inter = I;
        size_t cur = 0;
        auto add = [&](size_t& off, size_t& len, size_t bytes) {
            off = cur;
            len = bytes;
            cur = align64(cur + bytes);
        };
        if (q == ErgoExpertQuant::MXFP4) {
            add(l.off_up_a, l.len_up_a, (size_t)I * (D / 2));
            add(l.off_up_sc, l.len_up_sc, (size_t)I * (D / 32));
            add(l.off_down_a, l.len_down_a, (size_t)D * (I / 2));
            add(l.off_down_sc, l.len_down_sc, (size_t)D * (I / 32));
        } else if (q == ErgoExpertQuant::Q3_G32) {
            add(l.off_up_a, l.len_up_a, (size_t)I * (D / 4));
            add(l.off_up_b, l.len_up_b, (size_t)I * (D / 8));
            add(l.off_up_sc, l.len_up_sc, (size_t)I * (D / 32) * sizeof(uint16_t));
            add(l.off_down_a, l.len_down_a, (size_t)D * (I / 4));
            add(l.off_down_b, l.len_down_b, (size_t)D * (I / 8));
            add(l.off_down_sc, l.len_down_sc, (size_t)D * (I / 32) * sizeof(uint16_t));
        } else if (q == ErgoExpertQuant::Q2_G32) {
            add(l.off_up_a, l.len_up_a, (size_t)I * (D / 4));
            add(l.off_up_sc, l.len_up_sc, (size_t)I * (D / 32) * sizeof(uint16_t));
            add(l.off_down_a, l.len_down_a, (size_t)D * (I / 4));
            add(l.off_down_sc, l.len_down_sc, (size_t)D * (I / 32) * sizeof(uint16_t));
        } else if (q == ErgoExpertQuant::Q2_UP_Q3_DN) {
            add(l.off_up_a, l.len_up_a, (size_t)I * (D / 4));
            add(l.off_up_sc, l.len_up_sc, (size_t)I * (D / 32) * sizeof(uint16_t));
            add(l.off_down_a, l.len_down_a, (size_t)D * (I / 4));
            add(l.off_down_b, l.len_down_b, (size_t)D * (I / 8));
            add(l.off_down_sc, l.len_down_sc, (size_t)D * (I / 32) * sizeof(uint16_t));
        } else if (q == ErgoExpertQuant::Q2_K_ASYM || q == ErgoExpertQuant::Q2_K_H64) {
            add(l.off_up_a, l.len_up_a, (size_t)I * (D / 4));
            add(l.off_up_sc, l.len_up_sc, (size_t)I * (D / 64) * sizeof(uint16_t));
            add(l.off_up_b, l.len_up_b, (size_t)I * (D / 64) * sizeof(uint16_t));
            add(l.off_down_a, l.len_down_a, (size_t)D * (I / 4));
            add(l.off_down_sc, l.len_down_sc, (size_t)D * (I / 64) * sizeof(uint16_t));
            add(l.off_down_b, l.len_down_b, (size_t)D * (I / 64) * sizeof(uint16_t));
        } else if (q == ErgoExpertQuant::Q1_58_H64) {
            add(l.off_up_a, l.len_up_a, (size_t)I * (D / 64) * 13u);
            add(l.off_up_sc, l.len_up_sc, (size_t)I * (D / 64) * sizeof(uint16_t));
            add(l.off_down_a, l.len_down_a, (size_t)D * (I / 64) * 13u);
            add(l.off_down_sc, l.len_down_sc, (size_t)D * (I / 64) * sizeof(uint16_t));
        } else if (q == ErgoExpertQuant::Q3_G64) {
            add(l.off_up_a, l.len_up_a, (size_t)I * (D / 4));
            add(l.off_up_b, l.len_up_b, (size_t)I * (D / 8));
            add(l.off_up_sc, l.len_up_sc, (size_t)I * (D / 64) * sizeof(uint16_t));
            add(l.off_down_a, l.len_down_a, (size_t)D * (I / 4));
            add(l.off_down_b, l.len_down_b, (size_t)D * (I / 8));
            add(l.off_down_sc, l.len_down_sc, (size_t)D * (I / 64) * sizeof(uint16_t));
        } else {
            add(l.off_up_a, l.len_up_a, (size_t)I * (D / 4));
            add(l.off_up_sc, l.len_up_sc, (size_t)I * (D / 64) * sizeof(uint16_t));
            add(l.off_down_a, l.len_down_a, (size_t)D * (I / 4));
            add(l.off_down_sc, l.len_down_sc, (size_t)D * (I / 64) * sizeof(uint16_t));
        }
        l.total_bytes = cur;
        return l;
    }
};

struct ErgoTierPlan {
    int num_gpus = 1;
    size_t total_vram_bytes = 0;
    size_t total_ram_bytes = 0;
    size_t non_expert_bytes = 0;
    size_t kv_cache_bytes = 0;
    size_t activation_reserve_bytes = 0;
    size_t vram_expert_budget_bytes = 0;
    size_t ram_expert_budget_bytes = 0;

    int total_experts = 0;
    int hot_experts = 0;
    int cold_experts = 0;
    size_t hot_expert_blob_bytes = 0;
    size_t cold_expert_blob_bytes = 0;
    size_t total_expert_bytes = 0;
    size_t total_model_bytes = 0;

    int vram_hot_slots = 0;
    int ram_cold_slots = 0;
    int nvme_spill_experts = 0;
    size_t nvme_spill_bytes = 0;

    bool fits_zero_nvme_spill() const { return nvme_spill_experts == 0; }
};

struct ErgoConfig {
    int vocab_size = 262144;
    int unpadded_vocab_size = 262144;
    int hidden_size = 8192;
    int num_hidden_layers = 64;
    int num_dense_blocks = 1;
    int first_dense_intermediate_size = 32768;
    int intermediate_size = 4096;
    int moe_intermediate_size = 4096;
    int shared_intermediate_size = 8192;

    int num_attention_heads = 64;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int global_attention_every_n_layers = 4;
    int local_attention_window = 512;
    float global_attention_scale = 0.0f;
    float rope_theta = 1000000.0f;

    int num_experts = 256;
    int num_experts_per_tok = 8;
    float moe_routed_scaling_factor = 2.8284271247461903f;
    bool moe_expert_output_rms_norm = true;
    int moe_latent_size = 0;
    std::string moe_routing_method = "sigmoid_topk";
    std::string moe_load_balance_strategy = "deepseek";

    float rms_norm_eps = 1e-12f;
    int max_position_embeddings = 1048576;
    bool tie_word_embeddings = false;
    int bos_token_id = 2;
    int eos_token_id = 1;
    int ctrl100_token_id = 248;
    int pad_token_id = 0;

    std::string model_flavor = "55b";
    std::string quant_method = "mxfp4";
    std::string exl3_codebook = "mul1";
    std::string exl3_out_scales = "always";
    double exl3_dense_bits = 5.0;
    double exl3_head_bits = 6.0;
    double exl3_up_bits = 2.5;
    double exl3_down_bits = 2.5;

    bool is_exl3() const { return quant_method == "exl3" || quant_method == "EXL3"; }

    bool warpgrid_smart_quant = false;
    int smart_quant_version = 1;
    std::string dense_quant = "bf16";
    ErgoExpertQuant hot_expert_quant = ErgoExpertQuant::MXFP4;
    ErgoExpertQuant cold_expert_quant = ErgoExpertQuant::MXFP4;
    float hot_expert_ratio = 1.0f;

    int sliding_window_size = 512;
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;

    bool is_dense_layer(int layer_idx) const {
        return layer_idx >= 0 && layer_idx < num_dense_blocks;
    }

    bool is_global_attention(int layer_idx) const {
        if (global_attention_every_n_layers <= 0) return true;
        return ((layer_idx + 1) % global_attention_every_n_layers) == 0;
    }

    bool uses_rope(int layer_idx) const {
        return !is_global_attention(layer_idx);
    }

    int num_moe_layers() const {
        return std::max(0, num_hidden_layers - num_dense_blocks);
    }

    int num_global_layers() const {
        int n = 0;
        for (int i = 0; i < num_hidden_layers; ++i) {
            if (is_global_attention(i)) ++n;
        }
        return n;
    }

    int num_local_layers() const {
        return num_hidden_layers - num_global_layers();
    }

    float attention_scale(int layer_idx) const {
        if (is_global_attention(layer_idx) && global_attention_scale > 0.0f) {
            return global_attention_scale;
        }
        return 1.0f / std::sqrt((float)head_dim);
    }

    size_t non_expert_weight_bytes(bool dense_fp8 = true, bool embed_bf16 = true) const {
        const size_t D = (size_t)hidden_size;
        const size_t V = (size_t)vocab_size;
        const size_t qkv_out = (size_t)(num_attention_heads + 2 * num_key_value_heads) * (size_t)head_dim;
        const size_t w_elem = dense_fp8 ? 1u : 2u;

        size_t bytes = 0;
        bytes += V * D * (embed_bf16 ? 2u : 4u);
        if (!tie_word_embeddings) {
            bytes += V * D * (dense_fp8 ? 1u : 2u);
        }
        bytes += D * 4u;

        for (int l = 0; l < num_hidden_layers; ++l) {
            bytes += qkv_out * D * w_elem;
            bytes += D * D * w_elem;
            if (dense_fp8) bytes += (qkv_out + D) * 4u;
            bytes += (size_t)head_dim * 2u * 4u;
            bytes += D * 6u * 4u;

            if (is_dense_layer(l)) {
                bytes += (size_t)first_dense_intermediate_size * D * 2u * w_elem;
                if (dense_fp8) bytes += ((size_t)first_dense_intermediate_size + D) * 4u;
            } else {
                bytes += (size_t)shared_intermediate_size * D * 2u * w_elem;
                if (dense_fp8) bytes += ((size_t)shared_intermediate_size + D) * 4u;
                bytes += D * (size_t)num_experts * 2u;
                bytes += (size_t)num_experts * 4u;
                if (moe_expert_output_rms_norm) {
                    bytes += (size_t)(num_experts + 1) * D * 4u;
                }
            }
        }
        return bytes;
    }

    size_t kv_cache_bytes_for(int max_seq_len, int max_slots, bool fp8_kv = false) const {
        const size_t kv_elem = fp8_kv ? 1u : 2u;
        const size_t kv_dim = (size_t)num_key_value_heads * (size_t)head_dim;
        const size_t local_len = (size_t)std::min(max_seq_len, local_attention_window);
        const size_t global_len = (size_t)std::max(1, max_seq_len);
        const size_t per_slot =
            (size_t)num_local_layers() * local_len * 2u * kv_dim * kv_elem +
            (size_t)num_global_layers() * global_len * 2u * kv_dim * kv_elem;
        return per_slot * (size_t)std::max(1, max_slots);
    }

    ErgoTierPlan plan_tiers(int num_gpus,
                            size_t vram_per_gpu_bytes,
                            size_t host_ram_bytes,
                            int max_seq_len = 65536,
                            int max_slots = 1,
                            ErgoExpertQuant hot_q = ErgoExpertQuant::Q3_G32,
                            ErgoExpertQuant cold_q = ErgoExpertQuant::Q2_G64,
                            double hot_ratio = 0.10,
                            bool dense_fp8 = true,
                            bool fp8_kv = true,
                            size_t os_ram_reserve_bytes = (size_t)16u << 30,
                            size_t act_vram_reserve_per_gpu = (size_t)6u << 30) const {
        ErgoTierPlan p{};
        p.num_gpus = std::max(1, num_gpus);
        p.total_vram_bytes = (size_t)p.num_gpus * vram_per_gpu_bytes;
        p.total_ram_bytes = host_ram_bytes;
        p.non_expert_bytes = non_expert_weight_bytes(dense_fp8, true);
        p.kv_cache_bytes = kv_cache_bytes_for(max_seq_len, max_slots, fp8_kv);
        p.activation_reserve_bytes = (size_t)p.num_gpus * act_vram_reserve_per_gpu;

        const size_t vram_fixed = p.non_expert_bytes + p.kv_cache_bytes + p.activation_reserve_bytes;
        p.vram_expert_budget_bytes = (p.total_vram_bytes > vram_fixed) ? (p.total_vram_bytes - vram_fixed) : 0u;
        p.ram_expert_budget_bytes = (host_ram_bytes > os_ram_reserve_bytes) ? (host_ram_bytes - os_ram_reserve_bytes) : 0u;

        p.total_experts = num_moe_layers() * num_experts;
        const double clamped = std::max(0.0, std::min(1.0, hot_ratio));
        p.hot_experts = (int)std::llround((double)p.total_experts * clamped);
        p.cold_experts = p.total_experts - p.hot_experts;

        p.hot_expert_blob_bytes = ErgoExpertLayout::make(hot_q, hidden_size, moe_intermediate_size).total_bytes;
        p.cold_expert_blob_bytes = ErgoExpertLayout::make(cold_q, hidden_size, moe_intermediate_size).total_bytes;
        p.total_expert_bytes = (size_t)p.hot_experts * p.hot_expert_blob_bytes +
                               (size_t)p.cold_experts * p.cold_expert_blob_bytes;
        p.total_model_bytes = p.non_expert_bytes + p.total_expert_bytes;

        size_t vram_left = p.vram_expert_budget_bytes;
        size_t vram_hot_used_experts = (p.hot_expert_blob_bytes > 0)
            ? std::min((size_t)p.hot_experts, vram_left / p.hot_expert_blob_bytes)
            : 0u;
        vram_left -= vram_hot_used_experts * p.hot_expert_blob_bytes;
        size_t vram_cold_used_experts = (p.cold_expert_blob_bytes > 0)
            ? std::min((size_t)p.cold_experts, vram_left / p.cold_expert_blob_bytes)
            : 0u;
        p.vram_hot_slots = (int)(vram_hot_used_experts + vram_cold_used_experts);

        size_t rem_hot = (size_t)p.hot_experts - vram_hot_used_experts;
        size_t rem_cold = (size_t)p.cold_experts - vram_cold_used_experts;

        size_t ram_left = p.ram_expert_budget_bytes;
        size_t ram_hot = (p.hot_expert_blob_bytes > 0) ? std::min(rem_hot, ram_left / p.hot_expert_blob_bytes) : 0u;
        ram_left -= ram_hot * p.hot_expert_blob_bytes;
        size_t ram_cold = (p.cold_expert_blob_bytes > 0) ? std::min(rem_cold, ram_left / p.cold_expert_blob_bytes) : 0u;

        p.ram_cold_slots = (int)(ram_hot + ram_cold);
        size_t spill_hot = rem_hot - ram_hot;
        size_t spill_cold = rem_cold - ram_cold;
        p.nvme_spill_experts = (int)(spill_hot + spill_cold);
        p.nvme_spill_bytes = spill_hot * p.hot_expert_blob_bytes + spill_cold * p.cold_expert_blob_bytes;
        return p;
    }

    static bool is_ergo_model_dir(const std::string& model_dir) {
        std::ifstream f(model_dir + "/config.json");
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        try {
            auto root = json::parse(ss.str());
            if (root.contains("model_type") && root["model_type"].is_string()) {
                if (root["model_type"].as_str() == "ergo") return true;
            }
            if (root.contains("architectures") && root["architectures"].is_array()) {
                for (const auto& a : root["architectures"].arr) {
                    if (a.is_string() && a.as_str().find("ErgoForCausalLM") != std::string::npos) {
                        return true;
                    }
                }
            }
        } catch (...) {}
        return false;
    }

    static ErgoConfig load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open Ergo config.json: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        auto root = json::parse(ss.str());

        ErgoConfig c;
        c.vocab_size = root["vocab_size"].as_int(c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.hidden_size = root["hidden_size"].as_int(c.hidden_size);
        c.num_hidden_layers = root["num_hidden_layers"].as_int(c.num_hidden_layers);
        c.num_dense_blocks = root["num_dense_blocks"].as_int(c.num_dense_blocks);
        c.first_dense_intermediate_size = root["first_dense_intermediate_size"].as_int(c.first_dense_intermediate_size);
        c.intermediate_size = root["intermediate_size"].as_int(c.intermediate_size);
        c.moe_intermediate_size = root["moe_intermediate_size"].as_int(c.moe_intermediate_size);
        c.shared_intermediate_size = root["shared_intermediate_size"].as_int(c.shared_intermediate_size);

        c.num_attention_heads = root["num_attention_heads"].as_int(c.num_attention_heads);
        c.num_key_value_heads = root["num_key_value_heads"].as_int(c.num_key_value_heads);
        c.head_dim = root["head_dim"].as_int(c.head_dim);
        c.global_attention_every_n_layers = root["global_attention_every_n_layers"].as_int(c.global_attention_every_n_layers);
        c.local_attention_window = root["local_attention_window"].as_int(c.local_attention_window);
        c.sliding_window_size = c.local_attention_window;
        if (root.contains("global_attention_scale") && root["global_attention_scale"].is_number()) {
            c.global_attention_scale = (float)root["global_attention_scale"].as_double(0.0);
        }
        c.rope_theta = (float)root["rope_theta"].as_double(c.rope_theta);

        c.num_experts = root["num_experts"].as_int(c.num_experts);
        c.num_experts_per_tok = root["num_experts_per_tok"].as_int(c.num_experts_per_tok);
        c.moe_routed_scaling_factor = (float)root["moe_routed_scaling_factor"].as_double(c.moe_routed_scaling_factor);
        if (root.contains("moe_expert_output_rms_norm")) {
            c.moe_expert_output_rms_norm = root["moe_expert_output_rms_norm"].as_bool(true);
        }
        c.moe_latent_size = root["moe_latent_size"].as_int(c.moe_latent_size);
        if (root.contains("moe_routing_method") && root["moe_routing_method"].is_string()) {
            c.moe_routing_method = root["moe_routing_method"].as_str();
        }
        if (root.contains("moe_load_balance_strategy") && root["moe_load_balance_strategy"].is_string()) {
            c.moe_load_balance_strategy = root["moe_load_balance_strategy"].as_str();
        }

        c.rms_norm_eps = (float)root["rms_norm_eps"].as_double(c.rms_norm_eps);
        c.max_position_embeddings = root["max_position_embeddings"].as_int(c.max_position_embeddings);
        if (root.contains("tie_word_embeddings")) {
            c.tie_word_embeddings = root["tie_word_embeddings"].as_bool(false);
        }
        if (root.contains("bos_token_id")) c.bos_token_id = root["bos_token_id"].as_int(c.bos_token_id);
        if (root.contains("pad_token_id")) c.pad_token_id = root["pad_token_id"].as_int(c.pad_token_id);
        if (root.contains("eos_token_id")) {
            if (root["eos_token_id"].is_array() && !root["eos_token_id"].arr.empty()) {
                c.eos_token_id = root["eos_token_id"].arr[0].as_int(c.eos_token_id);
                if (root["eos_token_id"].arr.size() > 1) {
                    c.ctrl100_token_id = root["eos_token_id"].arr[1].as_int(c.ctrl100_token_id);
                }
            } else {
                c.eos_token_id = root["eos_token_id"].as_int(c.eos_token_id);
            }
        }

        if (root.contains("model_flavor") && root["model_flavor"].is_string()) {
            c.model_flavor = root["model_flavor"].as_str();
        }
        if (root.contains("quantization_config") && root["quantization_config"].is_object()) {
            const auto& qc = root["quantization_config"];
            if (qc.contains("quant_method") && qc["quant_method"].is_string()) {
                c.quant_method = qc["quant_method"].as_str();
            }
            if (qc.contains("codebook") && qc["codebook"].is_string()) {
                c.exl3_codebook = qc["codebook"].as_str();
            }
            if (c.is_exl3() && c.exl3_codebook != "mul1") {
                throw std::runtime_error("Unsupported EXL3 codebook '" + c.exl3_codebook +
                                         "' in Ergo config.json (only 'mul1' is supported)");
            }
            if (qc.contains("out_scales") && qc["out_scales"].is_string()) {
                c.exl3_out_scales = qc["out_scales"].as_str();
            }
            if (qc.contains("dense_bits") && qc["dense_bits"].is_number()) {
                c.exl3_dense_bits = qc["dense_bits"].as_double(c.exl3_dense_bits);
            }
            if (qc.contains("head_bits") && qc["head_bits"].is_number()) {
                c.exl3_head_bits = qc["head_bits"].as_double(c.exl3_head_bits);
            }
            if (qc.contains("bits_per_projection") && qc["bits_per_projection"].is_object()) {
                const auto& bpp = qc["bits_per_projection"];
                if (bpp.contains("up_proj") && bpp["up_proj"].is_number()) {
                    c.exl3_up_bits = bpp["up_proj"].as_double(c.exl3_up_bits);
                }
                if (bpp.contains("down_proj") && bpp["down_proj"].is_number()) {
                    c.exl3_down_bits = bpp["down_proj"].as_double(c.exl3_down_bits);
                }
            }
        }
        if (root.contains("warpgrid_smart_quant") && root["warpgrid_smart_quant"].is_object()) {
            const auto& wq = root["warpgrid_smart_quant"];
            c.warpgrid_smart_quant = true;
            c.smart_quant_version = wq["format_version"].as_int(1);
            if (wq.contains("dense_quant") && wq["dense_quant"].is_string()) {
                c.dense_quant = wq["dense_quant"].as_str();
            }
            if (wq.contains("hot_expert_quant") && wq["hot_expert_quant"].is_string()) {
                c.hot_expert_quant = parse_ergo_expert_quant(wq["hot_expert_quant"].as_str());
            }
            if (wq.contains("cold_expert_quant") && wq["cold_expert_quant"].is_string()) {
                c.cold_expert_quant = parse_ergo_expert_quant(wq["cold_expert_quant"].as_str());
            }
            if (wq.contains("hot_expert_ratio") && wq["hot_expert_ratio"].is_number()) {
                c.hot_expert_ratio = (float)wq["hot_expert_ratio"].as_double(c.hot_expert_ratio);
            }
        }
        return c;
    }
};

struct ErgoBatchChunker {
    static int next_chunk(int remaining, int max_batch) {
        if (remaining <= 0 || max_batch <= 0) return 0;
        return remaining < max_batch ? remaining : max_batch;
    }
};

struct ErgoGpu0Schedule {
    static int tier_rank(bool is_vram, bool is_nvme) {
        if (is_vram) return 0;
        if (!is_nvme) return 1;
        return 2;
    }
};

struct ErgoKvPolicy {
    static bool use_fp8_for_layer(const ErgoConfig& cfg, int layer_idx, bool fp8_kv_enabled) {
        return fp8_kv_enabled && cfg.is_global_attention(layer_idx);
    }

    static size_t total_kv_bytes(const ErgoConfig& cfg, int max_seq_len, int max_slots, bool fp8_kv_enabled,
                                 int kv_heads_override = 0, int max_chunk = 4096) {
        const int n_kv = (kv_heads_override > 0) ? kv_heads_override : cfg.num_key_value_heads;
        const size_t kv_dim = (size_t)n_kv * (size_t)cfg.head_dim;
        const size_t local_len = (size_t)std::min(std::max(1, max_seq_len),
                                                  cfg.local_attention_window + std::max(0, max_chunk));
        const size_t global_len = (size_t)std::max(1, max_seq_len);
        const size_t global_elem = fp8_kv_enabled ? 1u : 2u;
        const size_t per_slot =
            (size_t)cfg.num_local_layers() * local_len * 2u * kv_dim * 2u +
            (size_t)cfg.num_global_layers() * global_len * 2u * kv_dim * global_elem;
        return per_slot * (size_t)std::max(1, max_slots);
    }
};

struct ErgoTpPlan {
    int tp_size = 1;
    int tp_rank = 0;

    int q_head_start = 0;
    int q_heads_local = 0;
    int kv_head_start = 0;
    int kv_heads_local = 0;
    bool kv_sharded = false;

    int q_dim_local = 0;
    int kv_dim_local = 0;
    int qkv_dim_local = 0;

    int dense_inter_start = 0;
    int dense_inter_local = 0;
    int shared_inter_start = 0;
    int shared_inter_local = 0;

    int expert_start = 0;
    int expert_end = 0;
    int experts_local = 0;

    int vocab_start = 0;
    int vocab_local = 0;

    bool owns_expert(int eid) const {
        return eid >= expert_start && eid < expert_end;
    }

    int local_expert_index(int eid) const {
        return eid - expert_start;
    }

    static ErgoTpPlan make(const ErgoConfig& cfg, int tp_size, int tp_rank) {
        if (tp_size < 1) {
            throw std::runtime_error("ErgoTpPlan: tp_size must be >= 1");
        }
        if (tp_rank < 0 || tp_rank >= tp_size) {
            throw std::runtime_error("ErgoTpPlan: tp_rank out of range");
        }
        if (cfg.num_attention_heads % tp_size != 0) {
            throw std::runtime_error("ErgoTpPlan: num_attention_heads not divisible by tp_size");
        }
        if (cfg.num_experts % tp_size != 0) {
            throw std::runtime_error("ErgoTpPlan: num_experts not divisible by tp_size");
        }
        if (cfg.first_dense_intermediate_size % tp_size != 0) {
            throw std::runtime_error("ErgoTpPlan: first_dense_intermediate_size not divisible by tp_size");
        }
        if (cfg.shared_intermediate_size % tp_size != 0) {
            throw std::runtime_error("ErgoTpPlan: shared_intermediate_size not divisible by tp_size");
        }
        if (cfg.vocab_size % tp_size != 0) {
            throw std::runtime_error("ErgoTpPlan: vocab_size not divisible by tp_size");
        }

        ErgoTpPlan p{};
        p.tp_size = tp_size;
        p.tp_rank = tp_rank;

        p.q_heads_local = cfg.num_attention_heads / tp_size;
        p.q_head_start = tp_rank * p.q_heads_local;

        if (cfg.num_key_value_heads % tp_size == 0) {
            p.kv_heads_local = cfg.num_key_value_heads / tp_size;
            p.kv_head_start = tp_rank * p.kv_heads_local;
            p.kv_sharded = (tp_size > 1);
        } else if (cfg.num_key_value_heads > 0 && (tp_size % cfg.num_key_value_heads == 0)) {
            int ranks_per_kv = tp_size / cfg.num_key_value_heads;
            p.kv_heads_local = 1;
            p.kv_head_start = tp_rank / ranks_per_kv;
            p.kv_sharded = (cfg.num_key_value_heads > 1);
        } else {
            throw std::runtime_error("ErgoTpPlan: num_key_value_heads incompatible with tp_size GQA sharding");
        }

        p.q_dim_local = p.q_heads_local * cfg.head_dim;
        p.kv_dim_local = p.kv_heads_local * cfg.head_dim;
        p.qkv_dim_local = (p.q_heads_local + 2 * p.kv_heads_local) * cfg.head_dim;

        p.dense_inter_local = cfg.first_dense_intermediate_size / tp_size;
        p.dense_inter_start = tp_rank * p.dense_inter_local;

        p.shared_inter_local = cfg.shared_intermediate_size / tp_size;
        p.shared_inter_start = tp_rank * p.shared_inter_local;

        p.experts_local = cfg.num_experts / tp_size;
        p.expert_start = tp_rank * p.experts_local;
        p.expert_end = p.expert_start + p.experts_local;

        p.vocab_local = cfg.vocab_size / tp_size;
        p.vocab_start = tp_rank * p.vocab_local;
        return p;
    }
};

struct ErgoTpMemoryPlan {
    int tp_size = 1;
    size_t rank_mem_bytes = 0;
    size_t non_expert_bytes_per_rank = 0;
    size_t expert_bytes_per_rank = 0;
    size_t kv_cache_bytes_per_rank = 0;
    size_t activation_reserve_bytes = 0;
    size_t total_used_bytes_per_rank = 0;
    size_t free_bytes_per_rank = 0;
    int experts_per_rank = 0;
    int total_experts_cluster = 0;

    bool fits() const { return total_used_bytes_per_rank <= rank_mem_bytes; }

    static ErgoTpMemoryPlan compute(const ErgoConfig& cfg,
                                    int tp_size,
                                    size_t rank_mem_bytes,
                                    int max_seq_len = 32768,
                                    int max_slots = 1,
                                    ErgoExpertQuant hot_q = ErgoExpertQuant::Q2_K_H64,
                                    ErgoExpertQuant cold_q = ErgoExpertQuant::Q2_K_H64,
                                    double hot_ratio = 1.0,
                                    bool dense_fp8 = true,
                                    bool fp8_kv = true,
                                    size_t activation_reserve_bytes = (size_t)2560u << 20,
                                    int max_chunk = 4096) {
        auto tp = ErgoTpPlan::make(cfg, tp_size, 0);
        const size_t D = (size_t)cfg.hidden_size;
        const size_t V = (size_t)cfg.vocab_size;
        const size_t V_loc = (size_t)tp.vocab_local;
        const size_t QKV_loc = (size_t)tp.qkv_dim_local;
        const size_t Q_loc = (size_t)tp.q_dim_local;
        const size_t w_elem = dense_fp8 ? 1u : 2u;

        size_t non_exp = 0;
        // Replicated tok_embeddings (BF16) + final norm (F32)
        non_exp += V * D * 2u;
        non_exp += D * 4u;
        // Row-sharded lm_head
        if (!cfg.tie_word_embeddings) {
            non_exp += V_loc * D * (dense_fp8 ? 1u : 2u);
            if (dense_fp8) non_exp += V_loc * 4u;
        }
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            non_exp += QKV_loc * D * w_elem;
            non_exp += D * Q_loc * w_elem;
            if (dense_fp8) non_exp += (QKV_loc + D) * 4u;
            non_exp += (size_t)cfg.head_dim * 2u * 4u;
            non_exp += D * 6u * 4u;
            if (cfg.is_dense_layer(l)) {
                non_exp += (size_t)tp.dense_inter_local * D * 2u * w_elem;
                if (dense_fp8) non_exp += ((size_t)tp.dense_inter_local + D) * 4u;
            } else {
                non_exp += (size_t)tp.shared_inter_local * D * 2u * w_elem;
                if (dense_fp8) non_exp += ((size_t)tp.shared_inter_local + D) * 4u;
                // Replicated router
                non_exp += D * (size_t)cfg.num_experts * 2u;
                non_exp += (size_t)cfg.num_experts * 4u;
                if (cfg.moe_expert_output_rms_norm) {
                    // Shared out norm + sharded expert_out_norm [experts_local, D]
                    non_exp += (size_t)(tp.experts_local + 1) * D * 4u;
                }
            }
        }

        const int total_exp = cfg.num_moe_layers() * cfg.num_experts;
        const int exp_per_rank = cfg.num_moe_layers() * tp.experts_local;
        const double clamped = std::max(0.0, std::min(1.0, hot_ratio));
        const int hot_per_rank = (int)std::llround((double)exp_per_rank * clamped);
        const int cold_per_rank = exp_per_rank - hot_per_rank;
        const size_t hot_blob = ErgoExpertLayout::make(hot_q, cfg.hidden_size, cfg.moe_intermediate_size).total_bytes;
        const size_t cold_blob = ErgoExpertLayout::make(cold_q, cfg.hidden_size, cfg.moe_intermediate_size).total_bytes;

        ErgoTpMemoryPlan m{};
        m.tp_size = tp_size;
        m.rank_mem_bytes = rank_mem_bytes;
        m.non_expert_bytes_per_rank = non_exp;
        m.expert_bytes_per_rank = (size_t)hot_per_rank * hot_blob + (size_t)cold_per_rank * cold_blob;
        m.kv_cache_bytes_per_rank = ErgoKvPolicy::total_kv_bytes(
            cfg, max_seq_len, max_slots, fp8_kv, tp.kv_heads_local, max_chunk);
        m.activation_reserve_bytes = activation_reserve_bytes;
        m.total_used_bytes_per_rank = m.non_expert_bytes_per_rank + m.expert_bytes_per_rank +
                                      m.kv_cache_bytes_per_rank + m.activation_reserve_bytes;
        m.free_bytes_per_rank = (rank_mem_bytes > m.total_used_bytes_per_rank)
            ? (rank_mem_bytes - m.total_used_bytes_per_rank) : 0u;
        m.experts_per_rank = exp_per_rank;
        m.total_experts_cluster = total_exp;
        return m;
    }

    static ErgoTpMemoryPlan compute_exl3(const ErgoConfig& cfg,
                                         int tp_size,
                                         size_t rank_mem_bytes,
                                         int max_seq_len = 32768,
                                         int max_slots = 1,
                                         const std::vector<std::pair<uint16_t, uint16_t>>& per_expert_bpb = {},
                                         bool fp8_kv = true,
                                         size_t activation_reserve_bytes = (size_t)6144u << 20,
                                         int max_chunk = 4096,
                                         bool unified_memory = true,
                                         bool dense_exl3 = true) {
        auto tp = ErgoTpPlan::make(cfg, tp_size, 0);
        if ((cfg.hidden_size & 127) != 0 || (cfg.moe_intermediate_size & 127) != 0) {
            throw std::runtime_error("ErgoTpMemoryPlan::compute_exl3: hidden_size and moe_intermediate_size must be 128-aligned");
        }
        if (dense_exl3) {
            if ((tp.q_dim_local & 127) != 0 || (tp.kv_dim_local & 127) != 0 ||
                (tp.dense_inter_local & 127) != 0 || (tp.shared_inter_local & 127) != 0 ||
                (!cfg.tie_word_embeddings && (tp.vocab_local & 127) != 0)) {
                throw std::runtime_error("ErgoTpMemoryPlan::compute_exl3: EXL3 sharded projection dims must be 128-aligned");
            }
        }
        const size_t D = (size_t)cfg.hidden_size;
        const size_t V = (size_t)cfg.vocab_size;
        const uint16_t dense_bpb = ErgoExl3Spec::bpb_from_bpw(cfg.exl3_dense_bits);
        const uint16_t head_bpb = ErgoExl3Spec::bpb_from_bpw(cfg.exl3_head_bits);
        auto dense_proj_bytes = [&](int rows_out, int cols_in, uint16_t bpb) -> size_t {
            return dense_exl3
                ? ErgoExl3Spec::linear_bytes(rows_out, cols_in, bpb)
                : ((size_t)rows_out * (size_t)cols_in * sizeof(uint16_t));
        };

        size_t non_exp = 0;
        // Replicated tok_embeddings (BF16 on GPU) + final norm (F32) + output head (always allocated separately)
        non_exp += V * D * 2u;
        non_exp += D * 4u;
        non_exp += dense_proj_bytes(tp.vocab_local, cfg.hidden_size, head_bpb);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            non_exp += dense_proj_bytes(tp.qkv_dim_local, cfg.hidden_size, dense_bpb);
            non_exp += dense_proj_bytes(cfg.hidden_size, tp.q_dim_local, dense_bpb);
            non_exp += (size_t)cfg.head_dim * 2u * 4u;
            non_exp += D * 6u * 4u;
            if (cfg.is_dense_layer(l)) {
                non_exp += dense_proj_bytes(tp.dense_inter_local, cfg.hidden_size, dense_bpb);
                non_exp += dense_proj_bytes(cfg.hidden_size, tp.dense_inter_local, dense_bpb);
            } else {
                non_exp += dense_proj_bytes(tp.shared_inter_local, cfg.hidden_size, dense_bpb);
                non_exp += dense_proj_bytes(cfg.hidden_size, tp.shared_inter_local, dense_bpb);
                non_exp += D * (size_t)cfg.num_experts * 2u;
                non_exp += (size_t)cfg.num_experts * 4u;
                if (cfg.moe_expert_output_rms_norm) {
                    non_exp += (size_t)(tp.experts_local + 1) * D * 4u;
                }
            }
        }

        const int total_exp = cfg.num_moe_layers() * cfg.num_experts;
        const int exp_per_rank = cfg.num_moe_layers() * tp.experts_local;
        size_t exp_bytes_per_rank = 0;
        size_t max_expert_blob_bytes = 0;
        if (!per_expert_bpb.empty()) {
            for (int r = 0; r < tp_size; ++r) {
                auto tpr = ErgoTpPlan::make(cfg, tp_size, r);
                size_t rank_bytes = 0;
                for (int ml = 0; ml < cfg.num_moe_layers(); ++ml) {
                    for (int e = tpr.expert_start; e < tpr.expert_end; ++e) {
                        size_t idx = (size_t)(ml * cfg.num_experts + e) % per_expert_bpb.size();
                        const auto& pr = per_expert_bpb[idx];
                        const size_t blob = ErgoExpertLayout::make_exl3(
                            cfg.hidden_size, cfg.moe_intermediate_size, pr.first, pr.second).total_bytes;
                        max_expert_blob_bytes = std::max(max_expert_blob_bytes, blob);
                        rank_bytes += blob;
                    }
                }
                exp_bytes_per_rank = std::max(exp_bytes_per_rank, rank_bytes);
            }
        } else {
            const uint16_t up_bpb = ErgoExl3Spec::bpb_from_bpw(cfg.exl3_up_bits);
            const uint16_t dn_bpb = ErgoExl3Spec::bpb_from_bpw(cfg.exl3_down_bits);
            const size_t blob = ErgoExpertLayout::make_exl3(
                cfg.hidden_size, cfg.moe_intermediate_size, up_bpb, dn_bpb).total_bytes;
            max_expert_blob_bytes = blob;
            exp_bytes_per_rank = (size_t)exp_per_rank * blob;
        }

        const size_t chunk_u = (size_t)std::max(1, max_chunk);
        const size_t max_exl3_k = (size_t)std::max({
            cfg.hidden_size, tp.q_dim_local, tp.dense_inter_local, tp.shared_inter_local, cfg.moe_intermediate_size});
        const size_t attn_out_w = std::max(D, (size_t)tp.q_dim_local);
        const size_t proj_out_w = std::max(D, (size_t)tp.kv_dim_local);
        const size_t min_chunk_scratch =
            (dense_exl3 ? (chunk_u * max_exl3_k * sizeof(float))
                        : ((size_t)std::max(cfg.hidden_size, cfg.moe_intermediate_size) * sizeof(float))) + // d_exl3_xh
            chunk_u * D * sizeof(float) * 2u +                                 // d_moe_accum + d_prefill_exp_out
            chunk_u * (D * 4u + attn_out_w + proj_out_w + (size_t)tp.qkv_dim_local +
                       (size_t)tp.dense_inter_local + (size_t)tp.shared_inter_local +
                       (size_t)cfg.moe_intermediate_size) * sizeof(uint16_t);  // BF16 activation buffers
        const size_t dequant_elems = std::max<size_t>(
            (size_t)cfg.moe_intermediate_size * D,
            (dense_exl3 && (!ErgoExl3Spec::is_integer_bpb(dense_bpb) || dense_bpb == 16u || dense_bpb == 112u))
                ? std::max({(size_t)tp.dense_inter_local * D,
                            (size_t)tp.shared_inter_local * D,
                            (size_t)tp.qkv_dim_local * D,
                            (size_t)tp.q_dim_local * D})
                : 0u);
        const size_t dequant_scratch_bytes = dequant_elems * sizeof(uint16_t);
        const size_t runtime_reserve = std::max(
            activation_reserve_bytes,
            unified_memory ? ((size_t)6144u << 20) : ((size_t)2560u << 20));
        const size_t staging_slots = unified_memory ? 10u : 2u; // 2x device stage + 8x pinned NVMe stage on UMA
        const size_t staging_bytes = ErgoExpertLayout::align64(max_expert_blob_bytes) * staging_slots;

        ErgoTpMemoryPlan m{};
        m.tp_size = tp_size;
        m.rank_mem_bytes = rank_mem_bytes;
        m.non_expert_bytes_per_rank = non_exp;
        m.expert_bytes_per_rank = exp_bytes_per_rank;
        m.kv_cache_bytes_per_rank = ErgoKvPolicy::total_kv_bytes(cfg, max_seq_len, max_slots, fp8_kv, tp.kv_heads_local, max_chunk);
        m.activation_reserve_bytes = runtime_reserve + min_chunk_scratch + dequant_scratch_bytes + staging_bytes;
        m.total_used_bytes_per_rank = m.non_expert_bytes_per_rank + m.expert_bytes_per_rank +
                                      m.kv_cache_bytes_per_rank + m.activation_reserve_bytes;
        m.free_bytes_per_rank = (rank_mem_bytes > m.total_used_bytes_per_rank)
            ? (rank_mem_bytes - m.total_used_bytes_per_rank) : 0u;
        m.experts_per_rank = exp_per_rank;
        m.total_experts_cluster = total_exp;
        return m;
    }
};

inline bool ergo_expert_quant_is_valid(uint8_t q) {
    return q <= static_cast<uint8_t>(ErgoExpertQuant::Q1_58_H64);
}

inline void ergo_validate_packed_experts(
    int num_experts,
    const uint8_t* qmap,
    size_t qmap_len,
    const int64_t* offsets,
    size_t offsets_len,
    size_t packed_nbytes,
    int hidden_size,
    int moe_inter_size,
    size_t staging_stride,
    const std::string& layer_prefix) {
    if (num_experts <= 0) {
        throw std::runtime_error(layer_prefix + ": num_experts must be > 0");
    }
    if (qmap_len != static_cast<size_t>(num_experts)) {
        throw std::runtime_error(layer_prefix + "expert_quant_map length mismatch: expected " +
                                 std::to_string(num_experts) + ", got " + std::to_string(qmap_len));
    }
    if (offsets_len != static_cast<size_t>(num_experts) + 1u) {
        throw std::runtime_error(layer_prefix + "expert_offsets length mismatch: expected " +
                                 std::to_string(num_experts + 1) + ", got " + std::to_string(offsets_len));
    }
    if (offsets[0] != 0) {
        throw std::runtime_error(layer_prefix + "expert_offsets[0] must be 0, got " +
                                 std::to_string(offsets[0]));
    }
    for (int e = 0; e < num_experts; ++e) {
        if (!ergo_expert_quant_is_valid(qmap[e])) {
            throw std::runtime_error(layer_prefix + "expert_quant_map[" + std::to_string(e) +
                                     "] has invalid quant ID " + std::to_string((int)qmap[e]));
        }
        const int64_t off0 = offsets[e];
        const int64_t off1 = offsets[e + 1];
        if (off0 < 0 || off1 < off0 || static_cast<uint64_t>(off1) > static_cast<uint64_t>(packed_nbytes)) {
            throw std::runtime_error(layer_prefix + "expert_offsets[" + std::to_string(e) + "] range [" +
                                     std::to_string(off0) + ", " + std::to_string(off1) +
                                     "] out of bounds for experts_packed (" + std::to_string(packed_nbytes) + " bytes)");
        }
        const size_t len = static_cast<size_t>(off1 - off0);
        const auto q = static_cast<ErgoExpertQuant>(qmap[e]);
        const size_t expected = ErgoExpertLayout::make(q, hidden_size, moe_inter_size).total_bytes;
        if (len != expected) {
            throw std::runtime_error(layer_prefix + "expert " + std::to_string(e) + " (" +
                                     ergo_expert_quant_name(q) + ") blob size " + std::to_string(len) +
                                     " does not match expected layout size " + std::to_string(expected));
        }
        if (staging_stride > 0 && len > staging_stride) {
            throw std::runtime_error(layer_prefix + "expert " + std::to_string(e) + " (" +
                                     ergo_expert_quant_name(q) + ") blob size " + std::to_string(len) +
                                     " exceeds staging stride " + std::to_string(staging_stride));
        }
    }
}

struct ErgoTpLaunchConfig {
    uint32_t magic = 0x4552474Fu;
    uint32_t version = 2u;
    int32_t tp_size = 1;
    int32_t max_seq_len = 0;
    int32_t max_chunk = 0;
    int32_t max_slots = 0;
    int32_t hidden_size = 0;
    int32_t num_hidden_layers = 0;
    int32_t num_attention_heads = 0;
    int32_t num_key_value_heads = 0;
    int32_t head_dim = 0;
    int32_t vocab_size = 0;
    int32_t num_experts = 0;
    int32_t num_experts_per_tok = 0;
    int32_t moe_intermediate_size = 0;
    int32_t first_dense_intermediate_size = 0;
    int32_t shared_intermediate_size = 0;
    int32_t local_attention_window = 0;
    int32_t num_dense_blocks = 0;
    int32_t global_attention_every_n_layers = 0;

    static ErgoTpLaunchConfig make(const ErgoConfig& cfg, int tp_size, int max_seq_len, int max_chunk, int max_slots) {
        ErgoTpLaunchConfig c{};
        c.tp_size = tp_size;
        c.max_seq_len = max_seq_len;
        c.max_chunk = max_chunk;
        c.max_slots = max_slots;
        c.hidden_size = cfg.hidden_size;
        c.num_hidden_layers = cfg.num_hidden_layers;
        c.num_attention_heads = cfg.num_attention_heads;
        c.num_key_value_heads = cfg.num_key_value_heads;
        c.head_dim = cfg.head_dim;
        c.vocab_size = cfg.vocab_size;
        c.num_experts = cfg.num_experts;
        c.num_experts_per_tok = cfg.num_experts_per_tok;
        c.moe_intermediate_size = cfg.moe_intermediate_size;
        c.first_dense_intermediate_size = cfg.first_dense_intermediate_size;
        c.shared_intermediate_size = cfg.shared_intermediate_size;
        c.local_attention_window = cfg.local_attention_window;
        c.num_dense_blocks = cfg.num_dense_blocks;
        c.global_attention_every_n_layers = cfg.global_attention_every_n_layers;
        return c;
    }

    static bool matches(const ErgoTpLaunchConfig& a, const ErgoTpLaunchConfig& b, std::string* mismatch = nullptr) {
        auto chk = [&](const char* name, auto va, auto vb) -> bool {
            if (va == vb) return true;
            if (mismatch) {
                *mismatch = std::string(name) + " mismatch (" + std::to_string(va) + " vs " + std::to_string(vb) + ")";
            }
            return false;
        };
        return chk("magic", a.magic, b.magic) &&
               chk("version", a.version, b.version) &&
               chk("tp_size", a.tp_size, b.tp_size) &&
               chk("max_seq_len", a.max_seq_len, b.max_seq_len) &&
               chk("max_chunk", a.max_chunk, b.max_chunk) &&
               chk("max_slots", a.max_slots, b.max_slots) &&
               chk("hidden_size", a.hidden_size, b.hidden_size) &&
               chk("num_hidden_layers", a.num_hidden_layers, b.num_hidden_layers) &&
               chk("num_attention_heads", a.num_attention_heads, b.num_attention_heads) &&
               chk("num_key_value_heads", a.num_key_value_heads, b.num_key_value_heads) &&
               chk("head_dim", a.head_dim, b.head_dim) &&
               chk("vocab_size", a.vocab_size, b.vocab_size) &&
               chk("num_experts", a.num_experts, b.num_experts) &&
               chk("num_experts_per_tok", a.num_experts_per_tok, b.num_experts_per_tok) &&
               chk("moe_intermediate_size", a.moe_intermediate_size, b.moe_intermediate_size) &&
               chk("first_dense_intermediate_size", a.first_dense_intermediate_size, b.first_dense_intermediate_size) &&
               chk("shared_intermediate_size", a.shared_intermediate_size, b.shared_intermediate_size) &&
               chk("local_attention_window", a.local_attention_window, b.local_attention_window) &&
               chk("num_dense_blocks", a.num_dense_blocks, b.num_dense_blocks) &&
               chk("global_attention_every_n_layers", a.global_attention_every_n_layers, b.global_attention_every_n_layers);
    }
};

template <typename CtrlLink>
inline void ergo_tp_validate_config_agreement(
    CtrlLink& ctrl, int tp_size, int tp_rank, const ErgoTpLaunchConfig& local_cfg) {
    if (tp_size <= 1) return;
    if (tp_rank == 0) {
        ctrl.broadcast_bytes(&local_cfg, sizeof(local_cfg));
        bool ok = true;
        std::string first_err;
        for (int w = 0; w < tp_size - 1; ++w) {
            ErgoTpLaunchConfig peer_cfg{};
            ctrl.recv_from_worker(w, &peer_cfg, sizeof(peer_cfg));
            std::string reason;
            if (!ErgoTpLaunchConfig::matches(local_cfg, peer_cfg, &reason)) {
                ok = false;
                if (first_err.empty()) {
                    first_err = "rank 0 vs worker " + std::to_string(w + 1) + ": " + reason;
                }
            }
        }
        uint8_t verdict = ok ? 1u : 0u;
        ctrl.broadcast_bytes(&verdict, 1);
        if (!ok) {
            throw std::runtime_error("Ergo TP config mismatch (" + first_err + ")");
        }
    } else {
        ErgoTpLaunchConfig master_cfg{};
        ctrl.recv_bytes(&master_cfg, sizeof(master_cfg));
        ctrl.send_to_master(&local_cfg, sizeof(local_cfg));
        uint8_t verdict = 0u;
        ctrl.recv_bytes(&verdict, 1);
        if (verdict == 0u) {
            std::string reason;
            if (!ErgoTpLaunchConfig::matches(master_cfg, local_cfg, &reason)) {
                throw std::runtime_error("Ergo TP config mismatch on rank " + std::to_string(tp_rank) +
                                         " (" + reason + ")");
            }
            throw std::runtime_error("Ergo TP config mismatch on another rank; aborting rank " +
                                     std::to_string(tp_rank));
        }
    }
}

struct ErgoParallelTaskRunner {
    template <typename Fn>
    static void run(size_t num_tasks, int max_threads, Fn&& fn) {
        if (num_tasks == 0) return;
        const int n_thr = std::max(1, std::min<int>(max_threads, static_cast<int>(num_tasks)));
        std::atomic<size_t> next_task{0};
        std::atomic<bool> failed{false};
        std::mutex err_mtx;
        std::exception_ptr first_err;
        std::vector<std::thread> workers;
        workers.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            workers.emplace_back([&]() {
                try {
                    while (!failed.load(std::memory_order_relaxed)) {
                        size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= num_tasks) break;
                        fn(idx);
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
        for (auto& th : workers) th.join();
        if (first_err) std::rethrow_exception(first_err);
    }
};

template <int kSlots>
using ErgoAsyncSlotQueue = ExpertReadQueue<kSlots>;

inline size_t parse_proc_meminfo_available_bytes(const std::string& meminfo_text) {
    size_t pos = 0;
    while (pos < meminfo_text.size()) {
        size_t eol = meminfo_text.find('\n', pos);
        if (eol == std::string::npos) eol = meminfo_text.size();
        const std::string line = meminfo_text.substr(pos, eol - pos);
        if (line.rfind("MemAvailable:", 0) == 0) {
            size_t i = 13;
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
            unsigned long long kb = 0;
            bool any_digit = false;
            while (i < line.size() && line[i] >= '0' && line[i] <= '9') {
                any_digit = true;
                unsigned long long digit = static_cast<unsigned long long>(line[i] - '0');
                if (kb > (std::numeric_limits<unsigned long long>::max() - digit) / 10ULL) {
                    kb = std::numeric_limits<unsigned long long>::max();
                    break;
                }
                kb = kb * 10ULL + digit;
                ++i;
            }
            if (!any_digit) return 0u;
            if (kb > static_cast<unsigned long long>(std::numeric_limits<size_t>::max() / 1024u)) {
                return std::numeric_limits<size_t>::max();
            }
            return static_cast<size_t>(kb) * 1024u;
        }
        pos = (eol < meminfo_text.size()) ? (eol + 1) : eol;
    }
    return 0u;
}

inline size_t read_linux_mem_available_bytes() {
#ifdef __linux__
    std::ifstream in("/proc/meminfo");
    if (!in.is_open()) return 0u;
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse_proc_meminfo_available_bytes(content);
#else
    return 0u;
#endif
}

inline int compute_ergo_default_dyn_slots(size_t pool_budget_bytes, size_t max_blob_bytes,
                                          size_t exact_local_expert_bytes, int effective_experts,
                                          size_t pinned_ram_budget) {
    if (pinned_ram_budget > 0) return 64;
    const size_t slot_stride = ErgoExpertLayout::align64(max_blob_bytes);
    if (slot_stride == 0 || effective_experts <= 0) return 0;
    const size_t stage_bytes = slot_stride * 2u;
    if (pool_budget_bytes <= stage_bytes) return 0;
    const size_t usable_pool = (pool_budget_bytes - stage_bytes) & ~size_t(63u);
    const size_t max_needed = (exact_local_expert_bytes > 0)
        ? ErgoExpertLayout::align64(exact_local_expert_bytes)
        : static_cast<size_t>(effective_experts) * slot_stride;
    if (usable_pool >= max_needed) return 0;
    const int max_slots = expert_slot_count(usable_pool, slot_stride, effective_experts);
    if (max_slots < 5) return 0;
    return std::min(1024, std::max(1, max_slots / 5));
}

inline size_t compute_ergo_per_layer_vram_budget(size_t rem_vram_bytes, size_t layer_bytes,
                                                 size_t rem_needed_bytes, int rem_layers,
                                                 bool all_local_fit_vram) {
    if (all_local_fit_vram) return std::min(layer_bytes, rem_vram_bytes);
    if (rem_needed_bytes > 0) {
        const size_t proportional = static_cast<size_t>(
            (static_cast<__uint128_t>(rem_vram_bytes) * static_cast<__uint128_t>(layer_bytes)) /
            static_cast<__uint128_t>(rem_needed_bytes));
        return std::min(layer_bytes, std::min(rem_vram_bytes, proportional));
    }
    return rem_vram_bytes / static_cast<size_t>(std::max(1, rem_layers));
}

}
