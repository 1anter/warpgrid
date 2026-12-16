#pragma once
#include "../ds_slot_state_format.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

inline cudaError_t ds_copy_ring_d2h(uint8_t* h_dst, const uint8_t* d_slot_base,
                                    size_t start_pos, size_t count, size_t ring_cap,
                                    size_t row_bytes, cudaStream_t stream) {
    if (count == 0 || row_bytes == 0 || ring_cap == 0) return cudaSuccess;
    size_t ring_start = start_pos % ring_cap;
    size_t first = std::min(count, ring_cap - ring_start);
    cudaError_t err = cudaMemcpyAsync(h_dst, d_slot_base + ring_start * row_bytes,
                                      first * row_bytes, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    if (first < count) {
        size_t rem = count - first;
        err = cudaMemcpyAsync(h_dst + first * row_bytes, d_slot_base,
                              rem * row_bytes, cudaMemcpyDeviceToHost, stream);
    }
    return err;
}

inline cudaError_t ds_copy_ring_h2d(uint8_t* d_slot_base, const uint8_t* h_src,
                                    size_t start_pos, size_t count, size_t ring_cap,
                                    size_t row_bytes, cudaStream_t stream) {
    if (count == 0 || row_bytes == 0 || ring_cap == 0) return cudaSuccess;
    size_t ring_start = start_pos % ring_cap;
    size_t first = std::min(count, ring_cap - ring_start);
    cudaError_t err = cudaMemcpyAsync(d_slot_base + ring_start * row_bytes, h_src,
                                      first * row_bytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    if (first < count) {
        size_t rem = count - first;
        err = cudaMemcpyAsync(d_slot_base, h_src + first * row_bytes,
                              rem * row_bytes, cudaMemcpyHostToDevice, stream);
    }
    return err;
}

inline bool ds_export_slot_state_cuda(const DsSlotStateLayout& layout,
                                      const std::vector<DsSlotLayerView>& layers,
                                      const std::vector<int32_t>& tok_history,
                                      int slot_id, int valid_len,
                                      std::vector<uint8_t>& out,
                                      cudaStream_t stream) {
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

    // Copy token history (pad with 0 if shorter than valid_len)
    size_t hist_bytes = (size_t)valid_len * sizeof(int32_t);
    size_t copy_toks = std::min(tok_history.size(), (size_t)valid_len);
    if (copy_toks > 0) {
        std::memcpy(out.data() + off, tok_history.data(), copy_toks * sizeof(int32_t));
    }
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
            const uint8_t* base = kv.kv_cache + (size_t)slot_id * kv_slot_elems;
            if (ds_copy_ring_d2h(out.data() + off, base, swa_start, swa_rows,
                                 layout.kv_ring_cap, row_b, stream) != cudaSuccess) {
                return false;
            }
            off += (size_t)swa_rows * row_b;

            size_t sc_row_b = 8u * sizeof(float);
            const uint8_t* sc_base = reinterpret_cast<const uint8_t*>(
                kv.kv_scales + (size_t)slot_id * kv_slot_scale_elems);
            if (ds_copy_ring_d2h(out.data() + off, sc_base, swa_start, swa_rows,
                                 layout.kv_ring_cap, sc_row_b, stream) != cudaSuccess) {
                return false;
            }
            off += (size_t)swa_rows * sc_row_b;
        } else {
            size_t row_b = (size_t)layout.head_dim * sizeof(uint16_t);
            const uint8_t* base = reinterpret_cast<const uint8_t*>(
                kv.kv_cache_f16 + (size_t)slot_id * kv_slot_elems);
            if (ds_copy_ring_d2h(out.data() + off, base, swa_start, swa_rows,
                                 layout.kv_ring_cap, row_b, stream) != cudaSuccess) {
                return false;
            }
            off += (size_t)swa_rows * row_b;
        }

        int ratio = kv.compress_ratio;
        if (ratio > 0) {
            size_t max_comp = (size_t)(layout.max_seq_len / ratio) + 16u;
            size_t n_comp = std::min(max_comp, (size_t)(valid_len / ratio));
            if (n_comp > 0) {
                const bool paged = (layout.comp_block_table != nullptr && layout.comp_block_tokens >= (uint32_t)ratio);
                const size_t epb = paged ? (size_t)(layout.comp_block_tokens / (uint32_t)ratio) : n_comp;
                auto copy_comp_d2h = [&](const uint8_t* pool_base, size_t row_bytes) -> bool {
                    if (!paged) {
                        size_t nb = n_comp * row_bytes;
                        if (cudaMemcpyAsync(out.data() + off, pool_base + (size_t)slot_id * max_comp * row_bytes,
                                            nb, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                            return false;
                        }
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
                        if (cudaMemcpyAsync(out.data() + off, pool_base + (size_t)pb * epb * row_bytes,
                                            nb, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                            return false;
                        }
                        off += nb;
                        done += cnt;
                        ++lb;
                    }
                    return true;
                };
                if (kv.comp_kv) {
                    if (!copy_comp_d2h(kv.comp_kv, (size_t)layout.head_dim * sizeof(uint8_t))) return false;
                    if (!copy_comp_d2h(reinterpret_cast<const uint8_t*>(kv.comp_kv_scales), 8u * sizeof(float))) return false;
                } else {
                    if (!copy_comp_d2h(reinterpret_cast<const uint8_t*>(kv.comp_kv_f16), (size_t)layout.head_dim * sizeof(uint16_t))) return false;
                }
                if (!copy_comp_d2h(reinterpret_cast<const uint8_t*>(kv.comp_ik), (size_t)layout.index_head_dim * sizeof(uint16_t))) return false;
            }
            size_t tail_start = (size_t)(valid_len / ratio) * (size_t)ratio;
            size_t tail_rows = std::min((size_t)valid_len - tail_start, layout.comp_raw_cap);
            if (tail_rows > 0) {
                size_t cr_row_b = (size_t)layout.head_dim * sizeof(float);
                if (kv.comp_raw_kv) {
                    const uint8_t* cr_base = reinterpret_cast<const uint8_t*>(
                        kv.comp_raw_kv + (size_t)slot_id * cr_slot_elems);
                    if (ds_copy_ring_d2h(out.data() + off, cr_base, tail_start, tail_rows,
                                         layout.comp_raw_cap, cr_row_b, stream) != cudaSuccess) {
                        return false;
                    }
                    off += tail_rows * cr_row_b;
                }
                if (ratio > 1 && kv.comp_raw_score) {
                    const uint8_t* sc_base = reinterpret_cast<const uint8_t*>(
                        kv.comp_raw_score + (size_t)slot_id * cr_slot_elems);
                    if (ds_copy_ring_d2h(out.data() + off, sc_base, tail_start, tail_rows,
                                         layout.comp_raw_cap, cr_row_b, stream) != cudaSuccess) {
                        return false;
                    }
                    off += tail_rows * cr_row_b;
                }
            }
        }
    }

    if (off != total) return false;
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

inline bool ds_import_slot_state_cuda(const DsSlotStateLayout& layout,
                                      const std::vector<DsSlotLayerView>& layers,
                                      std::vector<int32_t>& tok_history,
                                      int slot_id, int valid_len,
                                      const std::vector<uint8_t>& in,
                                      cudaStream_t stream) {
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

    // Keep legacy v1 FP32->FP16 converted buffers alive until stream sync completes.
    std::vector<std::vector<uint16_t>> legacy_ik_bufs;

    for (int l = 0; l < layout.num_layers; ++l) {
        const auto& kv = layers[(size_t)l];
        if (is_fp8) {
            uint8_t* base = kv.kv_cache + (size_t)slot_id * kv_slot_elems;
            float* sc_base_f = kv.kv_scales + (size_t)slot_id * kv_slot_scale_elems;
            if (hdr.swa_rows < layout.kv_ring_cap) {
                cudaMemsetAsync(base, 0, kv_slot_elems * sizeof(uint8_t), stream);
                cudaMemsetAsync(sc_base_f, 0, kv_slot_scale_elems * sizeof(float), stream);
            }
            size_t row_b = (size_t)layout.head_dim * sizeof(uint8_t);
            if (ds_copy_ring_h2d(base, in.data() + off, hdr.swa_start, hdr.swa_rows,
                                 layout.kv_ring_cap, row_b, stream) != cudaSuccess) {
                return false;
            }
            off += (size_t)hdr.swa_rows * row_b;

            size_t sc_row_b = 8u * sizeof(float);
            if (ds_copy_ring_h2d(reinterpret_cast<uint8_t*>(sc_base_f), in.data() + off,
                                 hdr.swa_start, hdr.swa_rows, layout.kv_ring_cap, sc_row_b, stream) != cudaSuccess) {
                return false;
            }
            off += (size_t)hdr.swa_rows * sc_row_b;
        } else {
            uint16_t* base_f16 = kv.kv_cache_f16 + (size_t)slot_id * kv_slot_elems;
            if (hdr.swa_rows < layout.kv_ring_cap) {
                cudaMemsetAsync(base_f16, 0, kv_slot_elems * sizeof(uint16_t), stream);
            }
            size_t row_b = (size_t)layout.head_dim * sizeof(uint16_t);
            if (ds_copy_ring_h2d(reinterpret_cast<uint8_t*>(base_f16), in.data() + off,
                                 hdr.swa_start, hdr.swa_rows, layout.kv_ring_cap, row_b, stream) != cudaSuccess) {
                return false;
            }
            off += (size_t)hdr.swa_rows * row_b;
        }

        int ratio = kv.compress_ratio;
        if (ratio > 0) {
            size_t max_comp = (size_t)(layout.max_seq_len / ratio) + 16u;
            size_t n_comp = std::min(max_comp, (size_t)(valid_len / ratio));
            if (n_comp > 0) {
                const bool paged = (layout.comp_block_table != nullptr && layout.comp_block_tokens >= (uint32_t)ratio);
                const size_t epb = paged ? (size_t)(layout.comp_block_tokens / (uint32_t)ratio) : n_comp;
                auto copy_comp_h2d = [&](uint8_t* pool_base, size_t row_bytes) -> bool {
                    if (!paged) {
                        size_t nb = n_comp * row_bytes;
                        if (cudaMemcpyAsync(pool_base + (size_t)slot_id * max_comp * row_bytes,
                                            in.data() + off, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                            return false;
                        }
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
                        if (cudaMemcpyAsync(pool_base + (size_t)pb * epb * row_bytes,
                                            in.data() + off, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                            return false;
                        }
                        off += nb;
                        done += cnt;
                        ++lb;
                    }
                    return true;
                };
                if (kv.comp_kv) {
                    if (!copy_comp_h2d(kv.comp_kv, (size_t)layout.head_dim * sizeof(uint8_t))) return false;
                    if (!copy_comp_h2d(reinterpret_cast<uint8_t*>(kv.comp_kv_scales), 8u * sizeof(float))) return false;
                } else {
                    if (!copy_comp_h2d(reinterpret_cast<uint8_t*>(kv.comp_kv_f16), (size_t)layout.head_dim * sizeof(uint16_t))) return false;
                }
                if (is_ik_f16) {
                    if (!copy_comp_h2d(reinterpret_cast<uint8_t*>(kv.comp_ik), (size_t)layout.index_head_dim * sizeof(uint16_t))) return false;
                } else if (!paged) {
                    size_t ik_elems = n_comp * (size_t)layout.index_head_dim;
                    uint16_t* dst_ik = kv.comp_ik + (size_t)slot_id * max_comp * (size_t)layout.index_head_dim;
                    legacy_ik_bufs.emplace_back(ik_elems);
                    auto& tmp = legacy_ik_bufs.back();
                    for (size_t i = 0; i < ik_elems; ++i) {
                        float v = 0.0f;
                        std::memcpy(&v, in.data() + off + i * sizeof(float), sizeof(float));
                        tmp[i] = ds_fp32_to_fp16_rn(v);
                    }
                    if (cudaMemcpyAsync(dst_ik, tmp.data(), ik_elems * sizeof(uint16_t),
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        return false;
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
                        legacy_ik_bufs.emplace_back(elems);
                        auto& tmp = legacy_ik_bufs.back();
                        for (size_t i = 0; i < elems; ++i) {
                            float v = 0.0f;
                            std::memcpy(&v, in.data() + off + i * sizeof(float), sizeof(float));
                            tmp[i] = ds_fp32_to_fp16_rn(v);
                        }
                        uint16_t* dst_ik = kv.comp_ik + (size_t)pb * epb * (size_t)layout.index_head_dim;
                        if (cudaMemcpyAsync(dst_ik, tmp.data(), elems * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                            return false;
                        }
                        off += elems * sizeof(float);
                        done += cnt;
                        ++lb;
                    }
                }
            }
            if (kv.comp_raw_kv) {
                cudaMemsetAsync(kv.comp_raw_kv + (size_t)slot_id * cr_slot_elems, 0,
                                cr_slot_elems * sizeof(float), stream);
            }
            if (ratio > 1 && kv.comp_raw_score) {
                cudaMemsetAsync(kv.comp_raw_score + (size_t)slot_id * cr_slot_elems, 0,
                                cr_slot_elems * sizeof(float), stream);
            }
            size_t tail_start = (size_t)(valid_len / ratio) * (size_t)ratio;
            size_t tail_rows = std::min((size_t)valid_len - tail_start, layout.comp_raw_cap);
            if (tail_rows > 0) {
                size_t cr_row_b = (size_t)layout.head_dim * sizeof(float);
                if (kv.comp_raw_kv) {
                    uint8_t* cr_base = reinterpret_cast<uint8_t*>(
                        kv.comp_raw_kv + (size_t)slot_id * cr_slot_elems);
                    if (ds_copy_ring_h2d(cr_base, in.data() + off, tail_start, tail_rows,
                                         layout.comp_raw_cap, cr_row_b, stream) != cudaSuccess) {
                        return false;
                    }
                    off += tail_rows * cr_row_b;
                }
                if (ratio > 1 && kv.comp_raw_score) {
                    uint8_t* sc_base = reinterpret_cast<uint8_t*>(
                        kv.comp_raw_score + (size_t)slot_id * cr_slot_elems);
                    if (ds_copy_ring_h2d(sc_base, in.data() + off, tail_start, tail_rows,
                                         layout.comp_raw_cap, cr_row_b, stream) != cudaSuccess) {
                        return false;
                    }
                    off += tail_rows * cr_row_b;
                }
            }
        }
    }

    if (off != in.size()) return false;
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

} // namespace ink
