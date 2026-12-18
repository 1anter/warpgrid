#pragma once
#include "deepseek_config.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ink {

inline constexpr bool exl3_is_valid_bits_x2(uint32_t bits_x2) {
    return bits_x2 == 3u || bits_x2 == 4u || bits_x2 == 5u || bits_x2 == 6u ||
           bits_x2 == 7u || bits_x2 == 8u || bits_x2 == 10u || bits_x2 == 12u ||
           bits_x2 == 16u;
}

inline constexpr uint32_t exl3_bits_x2_from_trellis_shape(int64_t dim2) {
    if (dim2 <= 0 || (dim2 % 8) != 0) return 0u;
    uint32_t bx2 = (uint32_t)(dim2 / 8);
    return exl3_is_valid_bits_x2(bx2) ? bx2 : 0u;
}

inline constexpr uint32_t exl3_tile_words(uint32_t bits_x2) {
    return bits_x2 * 4u;
}

inline constexpr uint32_t exl3_tile_bytes(uint32_t bits_x2) {
    return bits_x2 * 16u;
}

inline constexpr size_t exl3_trellis_bytes(uint32_t K, uint32_t N, uint32_t bits_x2) {
    return (size_t)(K / 16u) * (size_t)(N / 16u) * (size_t)exl3_tile_bytes(bits_x2);
}

inline constexpr int exl3_bit_offset_x2(int t_offset, int bits_x2) {
    return (((t_offset + 257) * bits_x2) >> 1) - 16;
}

inline float exl3_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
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
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t exl3_f32_to_f16_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255u) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t h_exp = (int32_t)exp - 127 + 15;
    if (h_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (h_exp <= 0) {
        if (h_exp < -10) return (uint16_t)sign;
        uint32_t sig = mant | 0x800000u;
        uint32_t shift = (uint32_t)(14 - h_exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t sticky = sig & (round_bit - 1u);
        uint32_t res = sig >> shift;
        if ((sig & round_bit) && (sticky != 0u || (res & 1u))) ++res;
        return (uint16_t)(sign | res);
    }
    uint32_t round_bit = 0x1000u;
    uint32_t sticky = mant & 0x0FFFu;
    uint32_t h_mant = mant >> 13;
    if ((mant & round_bit) && (sticky != 0u || (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)h_exp << 10) | h_mant);
}

inline float exl3_decode_mul1_f32(uint16_t idx) {
    uint32_t x = (uint32_t)idx * 0x83DCD12Du;
    uint32_t b0 = x & 0xffu;
    uint32_t b1 = (x >> 8) & 0xffu;
    uint32_t b2 = (x >> 16) & 0xffu;
    uint32_t b3 = (x >> 24) & 0xffu;
    uint16_t sum = (uint16_t)(b0 + b1 + b2 + b3 + 0x6400u);
    float fsum = exl3_f16_bits_to_f32(sum);
    float k_inv = exl3_f16_bits_to_f32(0x1eee);
    float k_bias = exl3_f16_bits_to_f32(0xc931);
    return exl3_f16_bits_to_f32(exl3_f32_to_f16_bits(std::fma(fsum, k_inv, k_bias)));
}

inline void exl3_fwht128_cpu(float* v, size_t n) {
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

inline void exl3_decode_tile_cpu(const uint32_t* tile_words, int bits_x2, float out_16x16[16][16]) {
    int nwords = bits_x2 * 4;
    for (int lane = 0; lane < 32; ++lane) {
        int r0 = (lane % 4) * 2;
        int c0 = lane / 4;
        int rows[8] = {r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9};
        int cols[8] = {c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8};
        for (int j = 0; j < 8; ++j) {
            int t_off = lane * 8 + j;
            int b0 = exl3_bit_offset_x2(t_off, bits_x2);
            int b1 = b0 + 16;
            int i0 = b0 >> 5;
            int i1 = (b1 - 1) >> 5;
            int s0 = ((i1 + 1) << 5) - b1;
            int m0 = (i0 >= nwords) ? (i0 - nwords) : i0;
            int m1 = (i1 >= nwords) ? (i1 - nwords) : i1;
            uint32_t a = tile_words[m0];
            uint32_t b = tile_words[m1];
            uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
            uint16_t state = (uint16_t)((merged >> s0) & 0xffffu);
            out_16x16[rows[j]][cols[j]] = exl3_decode_mul1_f32(state);
        }
    }
}

inline void exl3_gemv_cpu(const float* x, const uint32_t* trellis,
                          const uint16_t* suh, const uint16_t* svh,
                          float* y, uint32_t M, uint32_t N, uint32_t K, int bits_x2) {
    uint32_t tiles_k = K / 16u;
    uint32_t tiles_n = N / 16u;
    size_t tile_words = (size_t)exl3_tile_words((uint32_t)bits_x2);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> xh(K);
        for (uint32_t k = 0; k < K; ++k) {
            xh[k] = x[(size_t)m * K + k] * exl3_f16_bits_to_f32(suh[k]);
        }
        exl3_fwht128_cpu(xh.data(), xh.size());

        std::vector<float> yh(N, 0.0f);
        float tile[16][16];
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                exl3_decode_tile_cpu(trellis + ((size_t)tk * tiles_n + tn) * tile_words, bits_x2, tile);
                for (int r = 0; r < 16; ++r) {
                    float xv = xh[tk * 16u + (uint32_t)r];
                    for (int c = 0; c < 16; ++c) {
                        yh[tn * 16u + (uint32_t)c] += xv * tile[r][c];
                    }
                }
            }
        }
        exl3_fwht128_cpu(yh.data(), yh.size());
        for (uint32_t n = 0; n < N; ++n) {
            y[(size_t)m * N + n] = yh[n] * exl3_f16_bits_to_f32(svh[n]);
        }
    }
}

inline void exl3_repack_trellis_n_major(std::vector<uint8_t>& buf,
                                        uint32_t tiles_k, uint32_t tiles_n, uint32_t bits_x2) {
    size_t tile_bytes = (size_t)exl3_tile_bytes(bits_x2);
    size_t blk_bytes = 8u * tile_bytes;
    uint32_t n_blocks = tiles_n >> 3;
    std::vector<uint8_t> out(buf.size());
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        size_t dst_base = (size_t)nb * (size_t)tiles_k * blk_bytes;
        size_t src_col = (size_t)nb * blk_bytes;
        size_t src_row_stride = (size_t)tiles_n * tile_bytes;
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            std::memcpy(out.data() + dst_base + (size_t)tk * blk_bytes,
                        buf.data() + (size_t)tk * src_row_stride + src_col, blk_bytes);
        }
    }
    buf.swap(out);
}

struct DeepSeekRocmEpPlan {
    int e_start = 0;
    int e_count = 0;
};

inline DeepSeekRocmEpPlan deepseek_v41_rocm_ep_plan(int n_routed_experts, int tp_size, int tp_rank) {
    DeepSeekRocmEpPlan plan;
    if (n_routed_experts <= 0) return plan;
    if (tp_size <= 1) {
        plan.e_start = 0;
        plan.e_count = n_routed_experts;
        return plan;
    }
    int base = n_routed_experts / tp_size;
    int rem = n_routed_experts % tp_size;
    plan.e_start = tp_rank * base + std::min(tp_rank, rem);
    plan.e_count = base + (tp_rank < rem ? 1 : 0);
    return plan;
}

inline bool deepseek_v41_rocm_validate_config(const DeepSeekConfig& cfg) {
    if (cfg.num_hidden_layers <= 0 || cfg.hidden_size <= 0 || (cfg.hidden_size % 128) != 0) return false;
    if (cfg.head_dim <= 0 || (cfg.head_dim % 16) != 0) return false;
    if (cfg.n_routed_experts <= 0 || cfg.n_routed_experts > 512) return false;
    if (cfg.encoder_layers < 0 || cfg.encoder_layers > cfg.num_hidden_layers) return false;
    return true;
}

inline bool deepseek_v41_should_apply_fp8_scale(const std::string& dtype, bool has_scale) {
    return has_scale && (dtype == "F8_E4M3" || dtype == "F8_E4M3FN");
}

inline int deepseek_v41_comp_stop_layer(const DeepSeekConfig& cfg) {
    if (cfg.encoder_layers <= 0 || cfg.encoder_layers >= cfg.num_hidden_layers) return 0;
    int stop = cfg.encoder_layers;
    for (int l = cfg.encoder_layers; l < cfg.num_hidden_layers; ++l) {
        if (cfg.compress_ratio_for(l) > 0 && l < (int)cfg.kv_src.size() && cfg.kv_src[(size_t)l] == l) {
            stop = l;
            break;
        }
    }
    return stop;
}

inline int deepseek_v41_exact_decoder_suffix_min_rows(int sliding_window, int num_hidden_layers, int comp_stop_layer) {
    if (sliding_window <= 0 || comp_stop_layer <= 0 || comp_stop_layer >= num_hidden_layers) return 0;
    int n_dec = num_hidden_layers - comp_stop_layer;
    return sliding_window + n_dec * (sliding_window - 1);
}

}
