#pragma once
#include "deepseek_config.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace ink {

inline constexpr bool exl3_is_valid_bits_x2(uint32_t bits_x2) {
    return bits_x2 >= 2u && bits_x2 <= 16u;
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

inline constexpr uint32_t exl3_choose_rocm_split_k(uint32_t base_blocks, uint32_t tiles_k, uint32_t cu_count) {
    uint32_t target_blocks = 1024u;
    uint32_t min_tiles = 2u;
    uint32_t max_sk = 64u;
    if (cu_count > 0u && cu_count <= 64u) {
        target_blocks = cu_count * 6u;
        min_tiles = 4u;
        max_sk = 32u;
    } else if (cu_count > 64u) {
        uint32_t scaled = cu_count * 4u;
        target_blocks = (scaled > 1024u) ? scaled : 1024u;
    }
    if (base_blocks == 0u || base_blocks >= target_blocks || tiles_k < min_tiles * 2u) {
        return 1u;
    }
    uint32_t sk = 1u;
    while (base_blocks * sk < target_blocks && (tiles_k / (sk * 2u)) >= min_tiles && sk < max_sk) {
        sk <<= 1;
    }
    return sk;
}

inline constexpr bool exl3_rocm_moe_use_gfx11_wmma(
    bool is_gfx11_wmma, uint32_t T, uint32_t N, uint32_t K, uint32_t e_count) {
    return is_gfx11_wmma && T >= 16u && e_count > 0u && e_count <= 512u &&
           N > 0u && K > 0u && (N & 127u) == 0u && (K & 127u) == 0u;
}

inline constexpr uint32_t exl3_rocm_moe_wmma_max_tiles(
    uint32_t slots, uint32_t e_count, uint32_t tile_m) {
    if (slots == 0u || e_count == 0u || tile_m == 0u) return 0u;
    if (slots <= e_count) return slots;
    return (slots / tile_m) + e_count;
}

inline uint16_t exl3_ext_bit_u96(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t off) {
    if (off == 0u) return (uint16_t)(u0 >> 16);
    if (off <= 16u) return (uint16_t)((u0 >> (16u - off)) & 0xffffu);
    if (off < 32u) return (uint16_t)(((u0 << (off - 16u)) | (u1 >> (48u - off))) & 0xffffu);
    if (off == 32u) return (uint16_t)(u1 >> 16);
    if (off <= 48u) return (uint16_t)((u1 >> (48u - off)) & 0xffffu);
    if (off < 64u) return (uint16_t)(((u1 << (off - 48u)) | (u2 >> (80u - off))) & 0xffffu);
    return (uint16_t)((u2 >> (80u - off)) & 0xffffu);
}

inline void exl3_extract_dq8_states_cpu(const uint32_t* tile_words, uint32_t lane,
                                        uint32_t bits_x2, uint16_t out_states[8]) {
    uint32_t nwords = bits_x2 * 4u;
    uint32_t b0 = (((lane * 8u + 257u) * bits_x2) >> 1) - 16u;
    uint32_t i0 = b0 >> 5;
    uint32_t align = b0 & 31u;
    uint32_t inv = (32u - align) & 31u;
    uint32_t a0 = tile_words[i0 % nwords];
    uint32_t a1 = tile_words[(i0 + 1u) % nwords];
    uint32_t a2 = tile_words[(i0 + 2u) % nwords];
    uint32_t a3 = (bits_x2 >= 14u) ? tile_words[(i0 + 3u) % nwords] : 0u;
    uint32_t u0 = (align == 0u) ? a0 : ((a0 << align) | (a1 >> inv));
    uint32_t u1 = (align == 0u) ? a1 : ((a1 << align) | (a2 >> inv));
    uint32_t u2 = (bits_x2 >= 14u) ? ((align == 0u) ? a2 : ((a2 << align) | (a3 >> inv))) : 0u;
    uint32_t base_off = (257u * bits_x2) >> 1;
    for (uint32_t j = 0; j < 8u; ++j) {
        uint32_t off = (((257u + j) * bits_x2) >> 1) - base_off;
        out_states[j] = exl3_ext_bit_u96(u0, u1, u2, off);
    }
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

inline uint16_t exl3_f32_to_bf16_rn_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

inline void exl3_decode_embedding_rows_bf16(
    const uint16_t* trellis,
    const uint16_t* signs,
    size_t n_rows,
    size_t hidden_dim,
    size_t row_words,
    uint16_t* out_bf16) {
    if (n_rows == 0 || hidden_dim == 0) return;
    const size_t groups = (hidden_dim + 255u) / 256u;
    if (groups == 0 || (row_words % groups) != 0) {
        throw std::runtime_error("Invalid EXL3 embedding trellis row_words");
    }
    const size_t words_per_group = row_words / groups;
    if (words_per_group <= 1) {
        throw std::runtime_error("Invalid EXL3 embedding trellis words_per_group");
    }
    const size_t n_stream = words_per_group - 1u;
    if (((n_stream * 16u) % 256u) != 0) {
        throw std::runtime_error("Invalid EXL3 embedding trellis ring bit width");
    }
    const uint32_t K = (uint32_t)((n_stream * 16u) / 256u);
    if (K == 0u || K > 16u) {
        throw std::runtime_error("Invalid EXL3 embedding trellis K");
    }
    std::vector<float> mul1_lut(65536u);
    for (uint32_t s = 0; s < 65536u; ++s) {
        mul1_lut[s] = exl3_decode_mul1_f32((uint16_t)s);
    }
    std::vector<float> signs_f32(groups * 256u);
    for (size_t i = 0; i < groups * 256u; ++i) {
        signs_f32[i] = exl3_f16_bits_to_f32(signs[i]) * (1.0f / 16.0f);
    }
    const uint32_t mask = (K == 16u) ? 0xFFFFu : ((1u << K) - 1u);
    const uint32_t n_rolls = (15u + K) / K;

    auto worker = [&](size_t r_begin, size_t r_end) {
        uint32_t sym[256];
        float vals[256];
        for (size_t r = r_begin; r < r_end; ++r) {
            const uint16_t* row_ptr = trellis + r * row_words;
            uint16_t* dst = out_bf16 + r * hidden_dim;
            for (size_t g = 0; g < groups; ++g) {
                const uint16_t* ring = row_ptr + g * words_per_group;
                const float scale = exl3_f16_bits_to_f32(ring[0]);
                const uint16_t* stream = ring + 1;
                for (size_t i = 0; i < 256u; ++i) {
                    size_t bit = i * K;
                    size_t wi = bit >> 4;
                    size_t wnext = (wi + 1u == n_stream) ? 0u : (wi + 1u);
                    uint32_t win = (uint32_t)stream[wi] | ((uint32_t)stream[wnext] << 16);
                    sym[i] = (win >> (bit & 15u)) & mask;
                }
                for (size_t i = 0; i < 256u; ++i) {
                    uint32_t st = 0u;
                    for (uint32_t j = 0; j < n_rolls; ++j) {
                        st |= sym[(i + 256u - j) & 255u] << (j * K);
                    }
                    vals[i] = mul1_lut[st & 0xFFFFu] * scale;
                }
                for (size_t len = 1; len < 256u; len <<= 1) {
                    for (size_t i = 0; i < 256u; i += (len << 1)) {
                        for (size_t j = 0; j < len; ++j) {
                            float a = vals[i + j];
                            float b = vals[i + j + len];
                            vals[i + j] = a + b;
                            vals[i + j + len] = a - b;
                        }
                    }
                }
                const float* sg = signs_f32.data() + g * 256u;
                const size_t base = g * 256u;
                const size_t lim = std::min<size_t>(256u, hidden_dim - base);
                for (size_t i = 0; i < lim; ++i) {
                    dst[base + i] = exl3_f32_to_bf16_rn_bits(vals[i] * sg[i]);
                }
            }
        }
    };

    const size_t n_threads = std::min<size_t>(
        std::max<size_t>(1u, std::thread::hardware_concurrency()),
        std::max<size_t>(1u, n_rows / 1024u));
    if (n_threads <= 1u) {
        worker(0, n_rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    const size_t chunk = (n_rows + n_threads - 1u) / n_threads;
    for (size_t t = 0; t < n_threads; ++t) {
        size_t s = t * chunk;
        if (s >= n_rows) break;
        size_t e = std::min(n_rows, s + chunk);
        pool.emplace_back(worker, s, e);
    }
    for (auto& th : pool) th.join();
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
