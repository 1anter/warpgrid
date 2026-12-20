#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

inline constexpr uint32_t kDsSlotStateVersionV1 = 1u;
inline constexpr uint32_t kDsSlotStateVersionV2 = 2u;
inline constexpr uint32_t kDsSlotFlagFp8Kv = 1u << 0;
inline constexpr uint32_t kDsSlotFlagFp16CompIk = 1u << 1;

// IEEE 754 binary32 -> binary16 round-to-nearest-even (bit-identical to CUDA __float2half_rn).
inline uint16_t ds_fp32_to_fp16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        uint32_t payload = mant >> 13;
        return static_cast<uint16_t>(sign | 0x7E00u | (payload ? payload : 1u));
    }

    int exp_h = static_cast<int>(exp) - 112;
    if (exp_h >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp_h <= 0) {
        if (exp_h < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - exp_h; // [14..24]
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }

    const uint32_t round_bias = 0x0FFFu + ((mant >> 13) & 1u);
    uint32_t m_rounded = mant + round_bias;
    if ((m_rounded & 0x800000u) != 0u) {
        m_rounded = 0u;
        ++exp_h;
        if (exp_h >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp_h) << 10) | (m_rounded >> 13));
}

// IEEE 754 binary16 -> binary32 exact conversion (bit-identical to CUDA __half2float).
inline float ds_fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 113u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct DsSlotStateHeader {
    char magic[8] = {'D', 'S', 'S', 'L', 'O', 'T', '0', '1'};
    uint32_t version = kDsSlotStateVersionV2;
    uint32_t valid_len = 0;
    uint32_t num_layers = 0;
    uint32_t head_dim = 0;
    uint32_t index_head_dim = 0;
    uint32_t sliding_window = 0;
    uint32_t kv_ring_cap = 0;
    uint32_t comp_raw_cap = 0;
    uint32_t swa_start = 0;
    uint32_t swa_rows = 0;
    uint32_t flags = kDsSlotFlagFp16CompIk; // bit 0: fp8 kv_cache; bit 1: fp16 comp_ik (v2)
    uint32_t hist_len = 0;
};

struct DsSlotLayerView {
    uint8_t* kv_cache = nullptr;
    uint16_t* kv_cache_f16 = nullptr;
    float* kv_scales = nullptr;
    float* comp_raw_kv = nullptr;
    float* comp_raw_score = nullptr;
    uint8_t* comp_kv = nullptr;
    uint16_t* comp_kv_f16 = nullptr;
    float* comp_kv_scales = nullptr;
    uint16_t* comp_ik = nullptr;
    int compress_ratio = 0; // > 0 iff this layer owns CSA2 KV (kv_src[l] == l)
};

struct DsSlotStateLayout {
    int max_slots = 0;
    int max_seq_len = 0;
    int num_layers = 0;
    int head_dim = 0;
    int index_head_dim = 0;
    int sliding_window = 0;
    size_t kv_ring_cap = 0;
    size_t comp_raw_cap = 0;
    const int32_t* comp_block_table = nullptr;
    int comp_block_table_len = 0;
    uint32_t comp_block_tokens = 64u;
};

struct DsCompBlockRun {
    int32_t phys_start = 0;
    size_t elem_count = 0;
};

inline bool ds_coalesce_comp_block_runs(const int32_t* block_table,
                                        int block_table_len,
                                        size_t epb,
                                        size_t n_comp,
                                        std::vector<DsCompBlockRun>& out_runs) {
    out_runs.clear();
    if (n_comp == 0) return true;
    if (!block_table || block_table_len <= 0 || epb == 0) return false;
    size_t done = 0;
    int lb = 0;
    while (done < n_comp) {
        if (lb >= block_table_len) return false;
        int32_t pb = block_table[lb];
        if (pb < 0) return false;
        size_t cnt = std::min(epb, n_comp - done);
        int32_t cur_pb = pb;
        size_t run_elems = cnt;
        done += cnt;
        ++lb;
        while (done < n_comp && cnt == epb) {
            if (lb >= block_table_len) return false;
            int32_t next_pb = block_table[lb];
            if (next_pb < 0) return false;
            if (next_pb != cur_pb + 1) break;
            size_t next_cnt = std::min(epb, n_comp - done);
            run_elems += next_cnt;
            cur_pb = next_pb;
            cnt = next_cnt;
            done += next_cnt;
            ++lb;
        }
        out_runs.push_back(DsCompBlockRun{pb, run_elems});
    }
    return true;
}

inline void ds_slot_swa_window(const DsSlotStateLayout& layout, int valid_len,
                               uint32_t& out_start, uint32_t& out_rows) {
    if (valid_len <= 0 || layout.kv_ring_cap == 0) {
        out_start = 0u;
        out_rows = 0u;
        return;
    }
    if (layout.sliding_window > 0 && valid_len > layout.sliding_window) {
        out_start = (uint32_t)(valid_len - layout.sliding_window);
    } else {
        out_start = 0u;
    }
    size_t span = (size_t)valid_len - (size_t)out_start;
    out_rows = (uint32_t)std::min(span, layout.kv_ring_cap);
}

inline size_t ds_slot_state_compute_bytes(const DsSlotStateLayout& layout,
                                          const std::vector<DsSlotLayerView>& layers,
                                          int valid_len,
                                          uint32_t version = kDsSlotStateVersionV2) {
    if (valid_len <= 0 || valid_len > layout.max_seq_len || layout.num_layers <= 0 ||
        (int)layers.size() != layout.num_layers || layout.kv_ring_cap == 0) {
        return 0;
    }
    if (version != kDsSlotStateVersionV1 && version != kDsSlotStateVersionV2) {
        return 0;
    }
    uint32_t swa_start = 0u, swa_rows = 0u;
    ds_slot_swa_window(layout, valid_len, swa_start, swa_rows);
    bool is_fp8 = (layers[0].kv_cache != nullptr);
    const size_t comp_ik_elem_bytes = (version >= kDsSlotStateVersionV2) ? sizeof(uint16_t) : sizeof(float);

    size_t total = sizeof(DsSlotStateHeader) + (size_t)valid_len * sizeof(int32_t);
    for (int l = 0; l < layout.num_layers; ++l) {
        const auto& kv = layers[(size_t)l];
        if (is_fp8) {
            if (!kv.kv_cache || !kv.kv_scales) return 0;
            total += (size_t)swa_rows * (size_t)layout.head_dim * sizeof(uint8_t);
            total += (size_t)swa_rows * 8u * sizeof(float);
        } else {
            if (!kv.kv_cache_f16) return 0;
            total += (size_t)swa_rows * (size_t)layout.head_dim * sizeof(uint16_t);
        }
        int ratio = kv.compress_ratio;
        if (ratio > 0) {
            size_t max_comp = (size_t)(layout.max_seq_len / ratio) + 16u;
            size_t n_comp = std::min(max_comp, (size_t)(valid_len / ratio));
            if (n_comp > 0) {
                if (kv.comp_kv) {
                    if (!kv.comp_kv_scales) return 0;
                    total += n_comp * (size_t)layout.head_dim * sizeof(uint8_t);
                    total += n_comp * 8u * sizeof(float);
                } else {
                    if (!kv.comp_kv_f16) return 0;
                    total += n_comp * (size_t)layout.head_dim * sizeof(uint16_t);
                }
                if (!kv.comp_ik) return 0;
                total += n_comp * (size_t)layout.index_head_dim * comp_ik_elem_bytes;
            }
            size_t tail_start = (size_t)(valid_len / ratio) * (size_t)ratio;
            size_t tail_rows = std::min((size_t)valid_len - tail_start, layout.comp_raw_cap);
            if (tail_rows > 0) {
                if (kv.comp_raw_kv) total += tail_rows * (size_t)layout.head_dim * sizeof(float);
                if (ratio > 1 && kv.comp_raw_score) total += tail_rows * (size_t)layout.head_dim * sizeof(float);
            }
        }
    }
    return total;
}

inline bool ds_validate_slot_state(const DsSlotStateLayout& layout,
                                   const std::vector<DsSlotLayerView>& layers,
                                   int valid_len, const std::vector<uint8_t>& in) {
    if (valid_len <= 0 || valid_len > layout.max_seq_len) return false;
    if (in.size() < sizeof(DsSlotStateHeader)) return false;
    DsSlotStateHeader hdr{};
    std::memcpy(&hdr, in.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "DSSLOT01", 8) != 0) return false;
    if (hdr.version != kDsSlotStateVersionV1 && hdr.version != kDsSlotStateVersionV2) return false;
    if (hdr.version == kDsSlotStateVersionV1 && (hdr.flags & kDsSlotFlagFp16CompIk) != 0u) return false;
    if (hdr.version == kDsSlotStateVersionV2 && (hdr.flags & kDsSlotFlagFp16CompIk) == 0u) return false;
    if (hdr.valid_len != (uint32_t)valid_len) return false;
    if (hdr.num_layers != (uint32_t)layout.num_layers) return false;
    if (hdr.head_dim != (uint32_t)layout.head_dim) return false;
    if (hdr.index_head_dim != (uint32_t)layout.index_head_dim) return false;
    if (hdr.sliding_window != (uint32_t)layout.sliding_window) return false;
    if (hdr.kv_ring_cap != (uint32_t)layout.kv_ring_cap) return false;
    if (hdr.comp_raw_cap != (uint32_t)layout.comp_raw_cap) return false;
    if (hdr.hist_len != (uint32_t)valid_len) return false;

    uint32_t swa_start = 0u, swa_rows = 0u;
    ds_slot_swa_window(layout, valid_len, swa_start, swa_rows);
    if (hdr.swa_start != swa_start || hdr.swa_rows != swa_rows) return false;

    bool is_fp8 = (!layers.empty() && layers[0].kv_cache != nullptr);
    if (((hdr.flags & kDsSlotFlagFp8Kv) != 0u) != is_fp8) return false;

    size_t expected = ds_slot_state_compute_bytes(layout, layers, valid_len, hdr.version);
    return expected > 0 && in.size() == expected;
}

inline void ds_copy_ring_host_out(uint8_t* dst, const uint8_t* slot_base,
                                  size_t start_pos, size_t count, size_t ring_cap,
                                  size_t row_bytes) {
    if (count == 0 || row_bytes == 0 || ring_cap == 0) return;
    size_t ring_start = start_pos % ring_cap;
    size_t first = std::min(count, ring_cap - ring_start);
    std::memcpy(dst, slot_base + ring_start * row_bytes, first * row_bytes);
    if (first < count) {
        std::memcpy(dst + first * row_bytes, slot_base, (count - first) * row_bytes);
    }
}

inline void ds_copy_ring_host_in(uint8_t* slot_base, const uint8_t* src,
                                 size_t start_pos, size_t count, size_t ring_cap,
                                 size_t row_bytes) {
    if (count == 0 || row_bytes == 0 || ring_cap == 0) return;
    size_t ring_start = start_pos % ring_cap;
    size_t first = std::min(count, ring_cap - ring_start);
    std::memcpy(slot_base + ring_start * row_bytes, src, first * row_bytes);
    if (first < count) {
        std::memcpy(slot_base, src + first * row_bytes, (count - first) * row_bytes);
    }
}

// Host-memory export/import mirrors ds_export_slot_state_cuda / ds_import_slot_state_cuda
// for deterministic unit testing of v2 roundtrip and v1->v2 legacy restore parity.
inline bool ds_export_slot_state_host(const DsSlotStateLayout& layout,
                                      const std::vector<DsSlotLayerView>& layers,
                                      const std::vector<int32_t>& tok_history,
                                      int slot_id, int valid_len,
                                      std::vector<uint8_t>& out) {
    if (slot_id < 0 || slot_id >= layout.max_slots) return false;
    size_t total = ds_slot_state_compute_bytes(layout, layers, valid_len, kDsSlotStateVersionV2);
    if (total == 0) return false;

    uint32_t swa_start = 0u, swa_rows = 0u;
    ds_slot_swa_window(layout, valid_len, swa_start, swa_rows);
    bool is_fp8 = (layers[0].kv_cache != nullptr);

    DsSlotStateHeader hdr{};
    hdr.version = kDsSlotStateVersionV2;
    hdr.valid_len = (uint32_t)valid_len;
    hdr.num_layers = (uint32_t)layout.num_layers;
    hdr.head_dim = (uint32_t)layout.head_dim;
    hdr.index_head_dim = (uint32_t)layout.index_head_dim;
    hdr.sliding_window = (uint32_t)layout.sliding_window;
    hdr.kv_ring_cap = (uint32_t)layout.kv_ring_cap;
    hdr.comp_raw_cap = (uint32_t)layout.comp_raw_cap;
    hdr.swa_start = swa_start;
    hdr.swa_rows = swa_rows;
    hdr.flags = (is_fp8 ? kDsSlotFlagFp8Kv : 0u) | kDsSlotFlagFp16CompIk;
    hdr.hist_len = (uint32_t)valid_len;

    out.resize(total);
    size_t off = 0;
    std::memcpy(out.data() + off, &hdr, sizeof(hdr));
    off += sizeof(hdr);

    size_t hist_bytes = (size_t)valid_len * sizeof(int32_t);
    size_t copy_toks = std::min(tok_history.size(), (size_t)valid_len);
    if (copy_toks > 0) std::memcpy(out.data() + off, tok_history.data(), copy_toks * sizeof(int32_t));
    if (copy_toks < (size_t)valid_len) {
        std::memset(out.data() + off + copy_toks * sizeof(int32_t), 0,
                    ((size_t)valid_len - copy_toks) * sizeof(int32_t));
    }
    off += hist_bytes;

    size_t kv_slot_elems = layout.kv_ring_cap * (size_t)layout.head_dim;
    size_t kv_slot_scale_elems = layout.kv_ring_cap * 8u;
    size_t cr_slot_elems = layout.comp_raw_cap * (size_t)layout.head_dim;

    for (int l = 0; l < layout.num_layers; ++l) {
        const auto& kv = layers[(size_t)l];
        if (is_fp8) {
            size_t row_b = (size_t)layout.head_dim * sizeof(uint8_t);
            ds_copy_ring_host_out(out.data() + off, kv.kv_cache + (size_t)slot_id * kv_slot_elems,
                                  swa_start, swa_rows, layout.kv_ring_cap, row_b);
            off += (size_t)swa_rows * row_b;
            size_t sc_row_b = 8u * sizeof(float);
            ds_copy_ring_host_out(out.data() + off,
                                  reinterpret_cast<const uint8_t*>(kv.kv_scales + (size_t)slot_id * kv_slot_scale_elems),
                                  swa_start, swa_rows, layout.kv_ring_cap, sc_row_b);
            off += (size_t)swa_rows * sc_row_b;
        } else {
            size_t row_b = (size_t)layout.head_dim * sizeof(uint16_t);
            ds_copy_ring_host_out(out.data() + off,
                                  reinterpret_cast<const uint8_t*>(kv.kv_cache_f16 + (size_t)slot_id * kv_slot_elems),
                                  swa_start, swa_rows, layout.kv_ring_cap, row_b);
            off += (size_t)swa_rows * row_b;
        }
        int ratio = kv.compress_ratio;
        if (ratio > 0) {
            size_t max_comp = (size_t)(layout.max_seq_len / ratio) + 16u;
            size_t n_comp = std::min(max_comp, (size_t)(valid_len / ratio));
            if (n_comp > 0) {
                const bool paged = (layout.comp_block_table != nullptr && layout.comp_block_tokens >= (uint32_t)ratio);
                const size_t epb = paged ? (size_t)(layout.comp_block_tokens / (uint32_t)ratio) : n_comp;
                auto copy_comp_out = [&](const uint8_t* pool_base, size_t row_bytes) -> bool {
                    if (!paged) {
                        size_t nb = n_comp * row_bytes;
                        std::memcpy(out.data() + off, pool_base + (size_t)slot_id * max_comp * row_bytes, nb);
                        off += nb;
                        return true;
                    }
                    size_t done = 0;
                    int lb = 0;
                    while (done < n_comp) {
                        if (lb >= layout.comp_block_table_len) return false;
                        int32_t pb = layout.comp_block_table[lb];
                        if (pb < 0) return false;
                        size_t cnt = std::min(epb, n_comp - done);
                        size_t nb = cnt * row_bytes;
                        std::memcpy(out.data() + off, pool_base + (size_t)pb * epb * row_bytes, nb);
                        off += nb;
                        done += cnt;
                        ++lb;
                    }
                    return true;
                };
                if (kv.comp_kv) {
                    if (!copy_comp_out(kv.comp_kv, (size_t)layout.head_dim * sizeof(uint8_t))) return false;
                    if (!copy_comp_out(reinterpret_cast<const uint8_t*>(kv.comp_kv_scales), 8u * sizeof(float))) return false;
                } else {
                    if (!copy_comp_out(reinterpret_cast<const uint8_t*>(kv.comp_kv_f16), (size_t)layout.head_dim * sizeof(uint16_t))) return false;
                }
                if (!copy_comp_out(reinterpret_cast<const uint8_t*>(kv.comp_ik), (size_t)layout.index_head_dim * sizeof(uint16_t))) return false;
            }
            size_t tail_start = (size_t)(valid_len / ratio) * (size_t)ratio;
            size_t tail_rows = std::min((size_t)valid_len - tail_start, layout.comp_raw_cap);
            if (tail_rows > 0) {
                size_t cr_row_b = (size_t)layout.head_dim * sizeof(float);
                if (kv.comp_raw_kv) {
                    ds_copy_ring_host_out(out.data() + off,
                                          reinterpret_cast<const uint8_t*>(kv.comp_raw_kv + (size_t)slot_id * cr_slot_elems),
                                          tail_start, tail_rows, layout.comp_raw_cap, cr_row_b);
                    off += tail_rows * cr_row_b;
                }
                if (ratio > 1 && kv.comp_raw_score) {
                    ds_copy_ring_host_out(out.data() + off,
                                          reinterpret_cast<const uint8_t*>(kv.comp_raw_score + (size_t)slot_id * cr_slot_elems),
                                          tail_start, tail_rows, layout.comp_raw_cap, cr_row_b);
                    off += tail_rows * cr_row_b;
                }
            }
        }
    }
    return off == total;
}

inline bool ds_import_slot_state_host(const DsSlotStateLayout& layout,
                                      const std::vector<DsSlotLayerView>& layers,
                                      std::vector<int32_t>& tok_history,
                                      int slot_id, int valid_len,
                                      const std::vector<uint8_t>& in) {
    if (slot_id < 0 || slot_id >= layout.max_slots) return false;
    if (!ds_validate_slot_state(layout, layers, valid_len, in)) return false;

    DsSlotStateHeader hdr{};
    std::memcpy(&hdr, in.data(), sizeof(hdr));
    bool is_fp8 = ((hdr.flags & kDsSlotFlagFp8Kv) != 0u);
    bool is_ik_f16 = (hdr.version >= kDsSlotStateVersionV2) && ((hdr.flags & kDsSlotFlagFp16CompIk) != 0u);
    size_t off = sizeof(hdr);

    tok_history.resize((size_t)valid_len);
    std::memcpy(tok_history.data(), in.data() + off, (size_t)valid_len * sizeof(int32_t));
    off += (size_t)valid_len * sizeof(int32_t);

    size_t kv_slot_elems = layout.kv_ring_cap * (size_t)layout.head_dim;
    size_t kv_slot_scale_elems = layout.kv_ring_cap * 8u;
    size_t cr_slot_elems = layout.comp_raw_cap * (size_t)layout.head_dim;

    for (int l = 0; l < layout.num_layers; ++l) {
        const auto& kv = layers[(size_t)l];
        if (is_fp8) {
            uint8_t* base = kv.kv_cache + (size_t)slot_id * kv_slot_elems;
            float* sc_base = kv.kv_scales + (size_t)slot_id * kv_slot_scale_elems;
            if (hdr.swa_rows < layout.kv_ring_cap) {
                std::memset(base, 0, kv_slot_elems * sizeof(uint8_t));
                std::memset(sc_base, 0, kv_slot_scale_elems * sizeof(float));
            }
            size_t row_b = (size_t)layout.head_dim * sizeof(uint8_t);
            ds_copy_ring_host_in(base, in.data() + off, hdr.swa_start, hdr.swa_rows, layout.kv_ring_cap, row_b);
            off += (size_t)hdr.swa_rows * row_b;
            size_t sc_row_b = 8u * sizeof(float);
            ds_copy_ring_host_in(reinterpret_cast<uint8_t*>(sc_base), in.data() + off,
                                 hdr.swa_start, hdr.swa_rows, layout.kv_ring_cap, sc_row_b);
            off += (size_t)hdr.swa_rows * sc_row_b;
        } else {
            uint16_t* base_f16 = kv.kv_cache_f16 + (size_t)slot_id * kv_slot_elems;
            if (hdr.swa_rows < layout.kv_ring_cap) {
                std::memset(base_f16, 0, kv_slot_elems * sizeof(uint16_t));
            }
            size_t row_b = (size_t)layout.head_dim * sizeof(uint16_t);
            ds_copy_ring_host_in(reinterpret_cast<uint8_t*>(base_f16), in.data() + off,
                                 hdr.swa_start, hdr.swa_rows, layout.kv_ring_cap, row_b);
            off += (size_t)hdr.swa_rows * row_b;
        }
        int ratio = kv.compress_ratio;
        if (ratio > 0) {
            size_t max_comp = (size_t)(layout.max_seq_len / ratio) + 16u;
            size_t n_comp = std::min(max_comp, (size_t)(valid_len / ratio));
            if (n_comp > 0) {
                const bool paged = (layout.comp_block_table != nullptr && layout.comp_block_tokens >= (uint32_t)ratio);
                const size_t epb = paged ? (size_t)(layout.comp_block_tokens / (uint32_t)ratio) : n_comp;
                auto copy_comp_in = [&](uint8_t* pool_base, size_t row_bytes) -> bool {
                    if (!paged) {
                        size_t nb = n_comp * row_bytes;
                        std::memcpy(pool_base + (size_t)slot_id * max_comp * row_bytes, in.data() + off, nb);
                        off += nb;
                        return true;
                    }
                    size_t done = 0;
                    int lb = 0;
                    while (done < n_comp) {
                        if (lb >= layout.comp_block_table_len) return false;
                        int32_t pb = layout.comp_block_table[lb];
                        if (pb < 0) return false;
                        size_t cnt = std::min(epb, n_comp - done);
                        size_t nb = cnt * row_bytes;
                        std::memcpy(pool_base + (size_t)pb * epb * row_bytes, in.data() + off, nb);
                        off += nb;
                        done += cnt;
                        ++lb;
                    }
                    return true;
                };
                if (kv.comp_kv) {
                    if (!copy_comp_in(kv.comp_kv, (size_t)layout.head_dim * sizeof(uint8_t))) return false;
                    if (!copy_comp_in(reinterpret_cast<uint8_t*>(kv.comp_kv_scales), 8u * sizeof(float))) return false;
                } else {
                    if (!copy_comp_in(reinterpret_cast<uint8_t*>(kv.comp_kv_f16), (size_t)layout.head_dim * sizeof(uint16_t))) return false;
                }
                if (is_ik_f16) {
                    if (!copy_comp_in(reinterpret_cast<uint8_t*>(kv.comp_ik), (size_t)layout.index_head_dim * sizeof(uint16_t))) return false;
                } else if (!paged) {
                    size_t ik_elems = n_comp * (size_t)layout.index_head_dim;
                    uint16_t* dst_ik = kv.comp_ik + (size_t)slot_id * max_comp * (size_t)layout.index_head_dim;
                    for (size_t i = 0; i < ik_elems; ++i) {
                        float v = 0.0f;
                        std::memcpy(&v, in.data() + off + i * sizeof(float), sizeof(float));
                        dst_ik[i] = ds_fp32_to_fp16_rn(v);
                    }
                    off += ik_elems * sizeof(float);
                } else {
                    size_t done = 0;
                    int lb = 0;
                    while (done < n_comp) {
                        if (lb >= layout.comp_block_table_len) return false;
                        int32_t pb = layout.comp_block_table[lb];
                        if (pb < 0) return false;
                        size_t cnt = std::min(epb, n_comp - done);
                        size_t elems = cnt * (size_t)layout.index_head_dim;
                        uint16_t* dst_ik = kv.comp_ik + (size_t)pb * epb * (size_t)layout.index_head_dim;
                        for (size_t i = 0; i < elems; ++i) {
                            float v = 0.0f;
                            std::memcpy(&v, in.data() + off + i * sizeof(float), sizeof(float));
                            dst_ik[i] = ds_fp32_to_fp16_rn(v);
                        }
                        off += elems * sizeof(float);
                        done += cnt;
                        ++lb;
                    }
                }
            }
            if (kv.comp_raw_kv) {
                std::memset(kv.comp_raw_kv + (size_t)slot_id * cr_slot_elems, 0, cr_slot_elems * sizeof(float));
            }
            if (ratio > 1 && kv.comp_raw_score) {
                std::memset(kv.comp_raw_score + (size_t)slot_id * cr_slot_elems, 0, cr_slot_elems * sizeof(float));
            }
            size_t tail_start = (size_t)(valid_len / ratio) * (size_t)ratio;
            size_t tail_rows = std::min((size_t)valid_len - tail_start, layout.comp_raw_cap);
            if (tail_rows > 0) {
                size_t cr_row_b = (size_t)layout.head_dim * sizeof(float);
                if (kv.comp_raw_kv) {
                    ds_copy_ring_host_in(reinterpret_cast<uint8_t*>(kv.comp_raw_kv + (size_t)slot_id * cr_slot_elems),
                                         in.data() + off, tail_start, tail_rows, layout.comp_raw_cap, cr_row_b);
                    off += tail_rows * cr_row_b;
                }
                if (ratio > 1 && kv.comp_raw_score) {
                    ds_copy_ring_host_in(reinterpret_cast<uint8_t*>(kv.comp_raw_score + (size_t)slot_id * cr_slot_elems),
                                         in.data() + off, tail_start, tail_rows, layout.comp_raw_cap, cr_row_b);
                    off += tail_rows * cr_row_b;
                }
            }
        }
    }
    return off == in.size();
}

} // namespace ink
