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

class DsPinnedStagingBuf {
    uint8_t* ptr_ = nullptr;
    size_t cap_ = 0;
    cudaStream_t stream_ = nullptr;
    bool pending_gpu_ = false;
public:
    DsPinnedStagingBuf(size_t want_bytes, cudaStream_t stream) : stream_(stream) {
        static constexpr size_t kMaxStageBytes = 16ULL * 1024ULL * 1024ULL;
        size_t alloc_bytes = std::min(want_bytes, kMaxStageBytes);
        if (alloc_bytes == 0) return;
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, alloc_bytes, cudaHostAllocDefault) == cudaSuccess && raw != nullptr) {
            ptr_ = static_cast<uint8_t*>(raw);
            cap_ = alloc_bytes;
        }
    }
    ~DsPinnedStagingBuf() {
        if (ptr_ != nullptr) {
            if (pending_gpu_) {
                (void)cudaStreamSynchronize(stream_);
            }
            (void)cudaFreeHost(ptr_);
        }
    }
    DsPinnedStagingBuf(const DsPinnedStagingBuf&) = delete;
    DsPinnedStagingBuf& operator=(const DsPinnedStagingBuf&) = delete;
    uint8_t* data() const { return ptr_; }
    size_t capacity() const { return cap_; }
    void mark_pending(bool v) { pending_gpu_ = v; }
};

class DsStagedD2H {
    struct PendingSeg {
        uint8_t* h_dst;
        size_t stage_off;
        size_t nbytes;
    };
    DsPinnedStagingBuf buf_;
    cudaStream_t stream_;
    size_t used_ = 0;
    std::vector<PendingSeg> segs_;
public:
    DsStagedD2H(size_t total_bytes, cudaStream_t stream)
        : buf_(total_bytes, stream), stream_(stream) {}

    bool flush() {
        if (segs_.empty()) return true;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        buf_.mark_pending(false);
        const uint8_t* base = buf_.data();
        for (const auto& s : segs_) {
            std::memcpy(s.h_dst, base + s.stage_off, s.nbytes);
        }
        segs_.clear();
        used_ = 0;
        return true;
    }

    bool copy(uint8_t* h_dst, const uint8_t* d_src, size_t nbytes) {
        if (nbytes == 0) return true;
        if (buf_.data() == nullptr) {
            return cudaMemcpyAsync(h_dst, d_src, nbytes, cudaMemcpyDeviceToHost, stream_) == cudaSuccess;
        }
        const size_t cap = buf_.capacity();
        if (nbytes > cap) {
            if (!flush()) return false;
            size_t done = 0;
            while (done < nbytes) {
                size_t chunk = std::min(cap, nbytes - done);
                if (cudaMemcpyAsync(buf_.data(), d_src + done, chunk, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
                    return false;
                }
                buf_.mark_pending(true);
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
                buf_.mark_pending(false);
                std::memcpy(h_dst + done, buf_.data(), chunk);
                done += chunk;
            }
            return true;
        }
        if (used_ + nbytes > cap) {
            if (!flush()) return false;
        }
        if (cudaMemcpyAsync(buf_.data() + used_, d_src, nbytes, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            return false;
        }
        buf_.mark_pending(true);
        segs_.push_back(PendingSeg{h_dst, used_, nbytes});
        used_ += nbytes;
        return true;
    }

    bool copy_ring(uint8_t* h_dst, const uint8_t* d_slot_base,
                   size_t start_pos, size_t count, size_t ring_cap, size_t row_bytes) {
        if (count == 0 || row_bytes == 0 || ring_cap == 0) return true;
        size_t ring_start = start_pos % ring_cap;
        size_t first = std::min(count, ring_cap - ring_start);
        if (!copy(h_dst, d_slot_base + ring_start * row_bytes, first * row_bytes)) return false;
        if (first < count) {
            size_t rem = count - first;
            if (!copy(h_dst + first * row_bytes, d_slot_base, rem * row_bytes)) return false;
        }
        return true;
    }

    bool finish() {
        if (!flush()) return false;
        return cudaStreamSynchronize(stream_) == cudaSuccess;
    }
};

class DsStagedH2D {
    DsPinnedStagingBuf buf_;
    cudaStream_t stream_;
    size_t used_ = 0;
public:
    DsStagedH2D(size_t total_bytes, cudaStream_t stream)
        : buf_(total_bytes, stream), stream_(stream) {}

    bool is_pinned() const { return buf_.data() != nullptr; }

    bool flush() {
        if (used_ == 0) return true;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        buf_.mark_pending(false);
        used_ = 0;
        return true;
    }

    bool copy(uint8_t* d_dst, const uint8_t* h_src, size_t nbytes) {
        if (nbytes == 0) return true;
        if (buf_.data() == nullptr) {
            return cudaMemcpyAsync(d_dst, h_src, nbytes, cudaMemcpyHostToDevice, stream_) == cudaSuccess;
        }
        const size_t cap = buf_.capacity();
        if (nbytes > cap) {
            if (!flush()) return false;
            size_t done = 0;
            while (done < nbytes) {
                size_t chunk = std::min(cap, nbytes - done);
                std::memcpy(buf_.data(), h_src + done, chunk);
                if (cudaMemcpyAsync(d_dst + done, buf_.data(), chunk, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                    return false;
                }
                buf_.mark_pending(true);
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
                buf_.mark_pending(false);
                done += chunk;
            }
            return true;
        }
        if (used_ + nbytes > cap) {
            if (!flush()) return false;
        }
        std::memcpy(buf_.data() + used_, h_src, nbytes);
        if (cudaMemcpyAsync(d_dst, buf_.data() + used_, nbytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            return false;
        }
        buf_.mark_pending(true);
        used_ += nbytes;
        return true;
    }

    bool copy_ring(uint8_t* d_slot_base, const uint8_t* h_src,
                   size_t start_pos, size_t count, size_t ring_cap, size_t row_bytes) {
        if (count == 0 || row_bytes == 0 || ring_cap == 0) return true;
        size_t ring_start = start_pos % ring_cap;
        size_t first = std::min(count, ring_cap - ring_start);
        if (!copy(d_slot_base + ring_start * row_bytes, h_src, first * row_bytes)) return false;
        if (first < count) {
            size_t rem = count - first;
            if (!copy(d_slot_base, h_src + first * row_bytes, rem * row_bytes)) return false;
        }
        return true;
    }

    bool finish() {
        if (!flush()) return false;
        return cudaStreamSynchronize(stream_) == cudaSuccess;
    }
};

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

    DsStagedD2H d2h(total > off ? (total - off) : 0, stream);
    std::vector<DsCompBlockRun> comp_runs;

    for (int l = 0; l < layout.num_layers; ++l) {
        const auto& kv = layers[(size_t)l];
        if (is_fp8) {
            size_t row_b = (size_t)layout.head_dim * sizeof(uint8_t);
            const uint8_t* base = kv.kv_cache + (size_t)slot_id * kv_slot_elems;
            if (!d2h.copy_ring(out.data() + off, base, swa_start, swa_rows, layout.kv_ring_cap, row_b)) {
                return false;
            }
            off += (size_t)swa_rows * row_b;

            size_t sc_row_b = 8u * sizeof(float);
            const uint8_t* sc_base = reinterpret_cast<const uint8_t*>(
                kv.kv_scales + (size_t)slot_id * kv_slot_scale_elems);
            if (!d2h.copy_ring(out.data() + off, sc_base, swa_start, swa_rows, layout.kv_ring_cap, sc_row_b)) {
                return false;
            }
            off += (size_t)swa_rows * sc_row_b;
        } else {
            size_t row_b = (size_t)layout.head_dim * sizeof(uint16_t);
            const uint8_t* base = reinterpret_cast<const uint8_t*>(
                kv.kv_cache_f16 + (size_t)slot_id * kv_slot_elems);
            if (!d2h.copy_ring(out.data() + off, base, swa_start, swa_rows, layout.kv_ring_cap, row_b)) {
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
                if (paged && !ds_coalesce_comp_block_runs(layout.comp_block_table, layout.comp_block_table_len, epb, n_comp, comp_runs)) {
                    return false;
                }
                auto copy_comp_d2h = [&](const uint8_t* pool_base, size_t row_bytes) -> bool {
                    if (!paged) {
                        size_t nb = n_comp * row_bytes;
                        if (!d2h.copy(out.data() + off, pool_base + (size_t)slot_id * max_comp * row_bytes, nb)) {
                            return false;
                        }
                        off += nb;
                        return true;
                    }
                    for (const auto& run : comp_runs) {
                        size_t nb = run.elem_count * row_bytes;
                        if (!d2h.copy(out.data() + off, pool_base + (size_t)run.phys_start * epb * row_bytes, nb)) {
                            return false;
                        }
                        off += nb;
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
                    if (!d2h.copy_ring(out.data() + off, cr_base, tail_start, tail_rows, layout.comp_raw_cap, cr_row_b)) {
                        return false;
                    }
                    off += tail_rows * cr_row_b;
                }
                if (ratio > 1 && kv.comp_raw_score) {
                    const uint8_t* sc_base = reinterpret_cast<const uint8_t*>(
                        kv.comp_raw_score + (size_t)slot_id * cr_slot_elems);
                    if (!d2h.copy_ring(out.data() + off, sc_base, tail_start, tail_rows, layout.comp_raw_cap, cr_row_b)) {
                        return false;
                    }
                    off += tail_rows * cr_row_b;
                }
            }
        }
    }

    if (off != total) return false;
    return d2h.finish();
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

    std::vector<std::vector<uint16_t>> legacy_ik_bufs;
    std::vector<uint16_t> staged_ik_tmp;
    DsStagedH2D h2d(in.size() > off ? (in.size() - off) : 0, stream);
    std::vector<DsCompBlockRun> comp_runs;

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
            if (!h2d.copy_ring(base, in.data() + off, hdr.swa_start, hdr.swa_rows, layout.kv_ring_cap, row_b)) {
                return false;
            }
            off += (size_t)hdr.swa_rows * row_b;

            size_t sc_row_b = 8u * sizeof(float);
            if (!h2d.copy_ring(reinterpret_cast<uint8_t*>(sc_base_f), in.data() + off,
                               hdr.swa_start, hdr.swa_rows, layout.kv_ring_cap, sc_row_b)) {
                return false;
            }
            off += (size_t)hdr.swa_rows * sc_row_b;
        } else {
            uint16_t* base_f16 = kv.kv_cache_f16 + (size_t)slot_id * kv_slot_elems;
            if (hdr.swa_rows < layout.kv_ring_cap) {
                cudaMemsetAsync(base_f16, 0, kv_slot_elems * sizeof(uint16_t), stream);
            }
            size_t row_b = (size_t)layout.head_dim * sizeof(uint16_t);
            if (!h2d.copy_ring(reinterpret_cast<uint8_t*>(base_f16), in.data() + off,
                               hdr.swa_start, hdr.swa_rows, layout.kv_ring_cap, row_b)) {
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
                if (paged && !ds_coalesce_comp_block_runs(layout.comp_block_table, layout.comp_block_table_len, epb, n_comp, comp_runs)) {
                    return false;
                }
                auto copy_comp_h2d = [&](uint8_t* pool_base, size_t row_bytes) -> bool {
                    if (!paged) {
                        size_t nb = n_comp * row_bytes;
                        if (!h2d.copy(pool_base + (size_t)slot_id * max_comp * row_bytes, in.data() + off, nb)) {
                            return false;
                        }
                        off += nb;
                        return true;
                    }
                    for (const auto& run : comp_runs) {
                        size_t nb = run.elem_count * row_bytes;
                        if (!h2d.copy(pool_base + (size_t)run.phys_start * epb * row_bytes, in.data() + off, nb)) {
                            return false;
                        }
                        off += nb;
                    }
                    return true;
                };
                if (kv.comp_kv) {
                    if (!copy_comp_h2d(kv.comp_kv, (size_t)layout.head_dim * sizeof(uint8_t))) return false;
                    if (!copy_comp_h2d(reinterpret_cast<uint8_t*>(kv.comp_kv_scales), 8u * sizeof(float))) return false;
                } else {
                    if (!copy_comp_h2d(reinterpret_cast<uint8_t*>(kv.comp_kv_f16), (size_t)layout.head_dim * sizeof(uint16_t))) return false;
                }
                auto copy_legacy_ik = [&](uint16_t* dst_ik, size_t elems) -> bool {
                    std::vector<uint16_t>* tmp_ptr = nullptr;
                    if (h2d.is_pinned()) {
                        staged_ik_tmp.resize(elems);
                        tmp_ptr = &staged_ik_tmp;
                    } else {
                        legacy_ik_bufs.emplace_back(elems);
                        tmp_ptr = &legacy_ik_bufs.back();
                    }
                    for (size_t i = 0; i < elems; ++i) {
                        float v = 0.0f;
                        std::memcpy(&v, in.data() + off + i * sizeof(float), sizeof(float));
                        (*tmp_ptr)[i] = ds_fp32_to_fp16_rn(v);
                    }
                    if (!h2d.copy(reinterpret_cast<uint8_t*>(dst_ik),
                                  reinterpret_cast<const uint8_t*>(tmp_ptr->data()),
                                  elems * sizeof(uint16_t))) {
                        return false;
                    }
                    off += elems * sizeof(float);
                    return true;
                };
                if (is_ik_f16) {
                    if (!copy_comp_h2d(reinterpret_cast<uint8_t*>(kv.comp_ik), (size_t)layout.index_head_dim * sizeof(uint16_t))) return false;
                } else if (!paged) {
                    size_t ik_elems = n_comp * (size_t)layout.index_head_dim;
                    uint16_t* dst_ik = kv.comp_ik + (size_t)slot_id * max_comp * (size_t)layout.index_head_dim;
                    if (!copy_legacy_ik(dst_ik, ik_elems)) return false;
                } else {
                    for (const auto& run : comp_runs) {
                        size_t elems = run.elem_count * (size_t)layout.index_head_dim;
                        uint16_t* dst_ik = kv.comp_ik + (size_t)run.phys_start * epb * (size_t)layout.index_head_dim;
                        if (!copy_legacy_ik(dst_ik, elems)) return false;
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
                    if (!h2d.copy_ring(cr_base, in.data() + off, tail_start, tail_rows, layout.comp_raw_cap, cr_row_b)) {
                        return false;
                    }
                    off += tail_rows * cr_row_b;
                }
                if (ratio > 1 && kv.comp_raw_score) {
                    uint8_t* sc_base = reinterpret_cast<uint8_t*>(
                        kv.comp_raw_score + (size_t)slot_id * cr_slot_elems);
                    if (!h2d.copy_ring(sc_base, in.data() + off, tail_start, tail_rows, layout.comp_raw_cap, cr_row_b)) {
                        return false;
                    }
                    off += tail_rows * cr_row_b;
                }
            }
        }
    }

    if (off != in.size()) return false;
    return h2d.finish();
}

} // namespace ink
