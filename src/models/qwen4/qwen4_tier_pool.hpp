#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#endif

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "async_io.hpp"
#include "expert_offload.hpp"
#include "predictive_tier_orchestrator.hpp"
#include "safetensors.hpp"
#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/qwen4_q3_cpu_avx2.hpp"

namespace ink {

#ifndef Q4_TIER_CUDA_CHECK
#define Q4_TIER_CUDA_CHECK(call)                                                      \
    do {                                                                              \
        cudaError_t _err = (call);                                                    \
        if (_err != cudaSuccess) {                                                    \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" + \
                                     std::to_string(__LINE__) + " - " +               \
                                     cudaGetErrorString(_err));                       \
        }                                                                             \
    } while (0)
#endif

#ifndef Q4_TIER_CUBLAS_CHECK
#define Q4_TIER_CUBLAS_CHECK(call)                                                      \
    do {                                                                                \
        cublasStatus_t _st = (call);                                                    \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                             \
            throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" + \
                                     std::to_string(__LINE__) + " - status=" +          \
                                     std::to_string(static_cast<int>(_st)));            \
        }                                                                               \
    } while (0)
#endif

// ---------------------------------------------------------------------------
// 1. Bit-Exact CPU PLE N-Gram Hash & History Helpers (Rules 1 & 2)
// ---------------------------------------------------------------------------

inline void qwen4_ple_ngram_locate(
    const int32_t* h_tokens, int T, int32_t eos_token_id,
    const int64_t h_hist_in[2],
    const int64_t mult[3],
    const int64_t head_vs[16],
    const int64_t head_off[16],
    int64_t* out_global_rows /*[T * 16]*/) noexcept {
    if (!out_global_rows || T <= 0) return;

    auto get_hist = [&](int idx) noexcept -> int64_t {
        if (idx < 2) return h_hist_in[idx];
        return static_cast<int64_t>(h_tokens[idx - 2]);
    };

    for (int t = 0; t < T; ++t) {
        int cur_idx = t + 2;
        int64_t s0 = get_hist(cur_idx);
        int64_t prev1 = get_hist(cur_idx - 1);
        int64_t prev2 = get_hist(cur_idx - 2);

        int64_t s1 = (prev1 == static_cast<int64_t>(eos_token_id)) ? static_cast<int64_t>(eos_token_id) : prev1;
        int64_t s2 = (prev1 == static_cast<int64_t>(eos_token_id) || prev2 == static_cast<int64_t>(eos_token_id))
                         ? static_cast<int64_t>(eos_token_id)
                         : prev2;

        for (int h = 0; h < 16; ++h) {
            int64_t mixed = (s0 * mult[0]) ^ (s1 * mult[1]);
            if (h >= 8) {
                mixed ^= (s2 * mult[2]);
            }
            int64_t vs = head_vs[h];
            int64_t r = (vs > 0) ? (mixed % vs) : 0;
            if (r < 0) r += vs;
            out_global_rows[static_cast<size_t>(t) * 16 + h] = r + head_off[h];
        }
    }
}

#ifndef WARPGRID_QWEN4_PLE_ADVANCE_HIST_DEFINED
#define WARPGRID_QWEN4_PLE_ADVANCE_HIST_DEFINED
inline void qwen4_ple_advance_hist(int64_t h_hist[2], const int32_t* h_tokens, int T) noexcept {
    if (!h_hist) return;
    if (T >= 2 && h_tokens) {
        h_hist[0] = static_cast<int64_t>(h_tokens[T - 2]);
        h_hist[1] = static_cast<int64_t>(h_tokens[T - 1]);
    } else if (T == 1 && h_tokens) {
        h_hist[0] = h_hist[1];
        h_hist[1] = static_cast<int64_t>(h_tokens[0]);
    }
}
#endif

// ---------------------------------------------------------------------------
// 2. Qwen4PleOffload (Rule 1 + Rule 2)
// ---------------------------------------------------------------------------

class Qwen4PleOffload {
    int split_ngram_parts_ = 0;
    int max_T_ = 0;
    int64_t rows_per_shard_ = 1250028;
    float weight_scale_ = 1.0f;

    int64_t mult_[3] = {0, 0, 0};
    int64_t head_vs_[16] = {0};
    int64_t head_off_[16] = {0};

    std::vector<int> shard_fds_;
    std::vector<uint64_t> shard_base_offs_;
    std::vector<int64_t> shard_rows_;
    ink::tier::DeterministicNgramPrefetcher::TableSpec table_spec_;

    ink::AsyncBlockReader reader_{64, true};

    // Double-buffered pinned host staging (max_T * 2048 B)
    ink::AlignedPinnedBuffer h_staged_fp8_[2];
    // Double-buffered device staging (max_T * 2048 B)
    uint8_t* d_staged_fp8_[2] = {nullptr, nullptr};
    cudaEvent_t h2d_done_[2] = {nullptr, nullptr};
    bool buf_in_flight_[2] = {false, false};
    int next_buf_ = 0;

    int last_slot_id_ = -1;
    uint64_t last_epoch_ = 0;

public:
    uint64_t logical_bytes = 0;
    uint64_t physical_bytes = 0;
    uint64_t batch_reads = 0;
    uint64_t unique_rows_read = 0;
    uint64_t total_rows_requested = 0;

    Qwen4PleOffload() = default;

    ~Qwen4PleOffload() {
        release();
    }

    Qwen4PleOffload(const Qwen4PleOffload&) = delete;
    Qwen4PleOffload& operator=(const Qwen4PleOffload&) = delete;

    Qwen4PleOffload(Qwen4PleOffload&& o) noexcept
        : split_ngram_parts_(o.split_ngram_parts_),
          max_T_(o.max_T_),
          rows_per_shard_(o.rows_per_shard_),
          weight_scale_(o.weight_scale_),
          shard_fds_(std::move(o.shard_fds_)),
          shard_base_offs_(std::move(o.shard_base_offs_)),
          shard_rows_(std::move(o.shard_rows_)),
          table_spec_(o.table_spec_),
          reader_(std::move(o.reader_)),
          next_buf_(o.next_buf_),
          last_slot_id_(o.last_slot_id_),
          last_epoch_(o.last_epoch_),
          logical_bytes(o.logical_bytes),
          physical_bytes(o.physical_bytes),
          batch_reads(o.batch_reads),
          unique_rows_read(o.unique_rows_read),
          total_rows_requested(o.total_rows_requested) {
        std::memcpy(mult_, o.mult_, sizeof(mult_));
        std::memcpy(head_vs_, o.head_vs_, sizeof(head_vs_));
        std::memcpy(head_off_, o.head_off_, sizeof(head_off_));
        for (int b = 0; b < 2; ++b) {
            h_staged_fp8_[b] = std::move(o.h_staged_fp8_[b]);
            d_staged_fp8_[b] = o.d_staged_fp8_[b];
            h2d_done_[b] = o.h2d_done_[b];
            buf_in_flight_[b] = o.buf_in_flight_[b];
            o.d_staged_fp8_[b] = nullptr;
            o.h2d_done_[b] = nullptr;
            o.buf_in_flight_[b] = false;
        }
    }

    Qwen4PleOffload& operator=(Qwen4PleOffload&& o) noexcept {
        if (this != &o) {
            release();
            split_ngram_parts_ = o.split_ngram_parts_;
            max_T_ = o.max_T_;
            rows_per_shard_ = o.rows_per_shard_;
            weight_scale_ = o.weight_scale_;
            shard_fds_ = std::move(o.shard_fds_);
            shard_base_offs_ = std::move(o.shard_base_offs_);
            shard_rows_ = std::move(o.shard_rows_);
            table_spec_ = o.table_spec_;
            reader_ = std::move(o.reader_);
            next_buf_ = o.next_buf_;
            last_slot_id_ = o.last_slot_id_;
            last_epoch_ = o.last_epoch_;
            logical_bytes = o.logical_bytes;
            physical_bytes = o.physical_bytes;
            batch_reads = o.batch_reads;
            unique_rows_read = o.unique_rows_read;
            total_rows_requested = o.total_rows_requested;
            std::memcpy(mult_, o.mult_, sizeof(mult_));
            std::memcpy(head_vs_, o.head_vs_, sizeof(head_vs_));
            std::memcpy(head_off_, o.head_off_, sizeof(head_off_));
            for (int b = 0; b < 2; ++b) {
                h_staged_fp8_[b] = std::move(o.h_staged_fp8_[b]);
                d_staged_fp8_[b] = o.d_staged_fp8_[b];
                h2d_done_[b] = o.h2d_done_[b];
                buf_in_flight_[b] = o.buf_in_flight_[b];
                o.d_staged_fp8_[b] = nullptr;
                o.h2d_done_[b] = nullptr;
                o.buf_in_flight_[b] = false;
            }
        }
        return *this;
    }

    void release() noexcept {
        for (int b = 0; b < 2; ++b) {
            if (buf_in_flight_[b] && h2d_done_[b]) {
                cudaEventSynchronize(h2d_done_[b]);
            }
            if (d_staged_fp8_[b]) {
                cudaFree(d_staged_fp8_[b]);
                d_staged_fp8_[b] = nullptr;
            }
            if (h2d_done_[b]) {
                cudaEventDestroy(h2d_done_[b]);
                h2d_done_[b] = nullptr;
            }
            h_staged_fp8_[b].release();
            buf_in_flight_[b] = false;
        }
        shard_fds_.clear();
        shard_base_offs_.clear();
        shard_rows_.clear();
    }

    void init(const SafetensorsFile& st, const std::string& ep, int split_ngram_parts, int max_T, bool allow_io_uring = true) {
        release();
        if (split_ngram_parts <= 0 || max_T <= 0) {
            throw std::invalid_argument("Qwen4PleOffload::init: split_ngram_parts and max_T must be positive");
        }
        split_ngram_parts_ = split_ngram_parts;
        max_T_ = max_T;

        reader_ = ink::AsyncBlockReader(64, allow_io_uring);

        st.read_into(ep + ".layer_multipliers", mult_, sizeof(mult_));
        st.read_into(ep + ".ngram_heads_vocab_sizes", head_vs_, sizeof(head_vs_));
        st.read_into(ep + ".ngram_heads_offsets", head_off_, sizeof(head_off_));
        for (int h = 0; h < 16; ++h) {
            if (head_vs_[h] <= 0) {
                throw std::runtime_error("Qwen4PleOffload::init: non-positive PLE head vocab size at head " + std::to_string(h));
            }
        }

        weight_scale_ = 1.0f;
        if (st.has(ep + ".ngram_embedding.weight_scale")) {
            st.read_into(ep + ".ngram_embedding.weight_scale", &weight_scale_, sizeof(float));
        }

        shard_fds_.resize(split_ngram_parts_);
        shard_base_offs_.resize(split_ngram_parts_);
        shard_rows_.resize(split_ngram_parts_);

        for (int s = 0; s < split_ngram_parts_; ++s) {
            std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
            const auto& m = st.info(sname);
            if (m.shape.empty() || m.shape[0] <= 0) {
                throw std::runtime_error("Qwen4PleOffload::init: invalid shard shape for " + sname);
            }
            const int64_t s_rows = m.shape[0];
            if (static_cast<uint64_t>(s_rows) > m.nbytes / 128ULL) {
                throw std::runtime_error("Qwen4PleOffload::init: shard byte size too small for " + sname);
            }
            if (s == 0) {
                rows_per_shard_ = s_rows;
            } else if ((s < split_ngram_parts_ - 1 && s_rows != rows_per_shard_) || s_rows > rows_per_shard_) {
                throw std::runtime_error("Qwen4PleOffload::init: inconsistent shard row count for " + sname);
            }
            int fd = -1;
            uint64_t file_off = 0;
            if (!st.slice_location(sname, 0, m.nbytes, fd, file_off)) {
                throw std::runtime_error("Qwen4PleOffload::init: slice_location failed for " + sname);
            }
            shard_fds_[s] = fd;
            shard_base_offs_[s] = file_off;
            shard_rows_[s] = s_rows;
        }

        table_spec_.num_shards = split_ngram_parts_;
        table_spec_.rows_per_shard = rows_per_shard_;
        table_spec_.row_bytes = 128;

        size_t stage_bytes = static_cast<size_t>(max_T_) * 2048ULL;
        h_staged_fp8_[0].allocate(stage_bytes, true);
        h_staged_fp8_[1].allocate(stage_bytes, true);

        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_staged_fp8_[0], stage_bytes));
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_staged_fp8_[1], stage_bytes));

        Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&h2d_done_[0], cudaEventDisableTiming));
        Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&h2d_done_[1], cudaEventDisableTiming));
        buf_in_flight_[0] = false;
        buf_in_flight_[1] = false;
        next_buf_ = 0;
    }

    bool stage_and_upload(
        const int32_t* h_tokens, int T, int32_t eos_token_id,
        const int64_t h_hist_in[2], int slot_id, uint64_t ple_epoch,
        cudaStream_t stream, uint8_t** out_d_fp8) {
        if (!out_d_fp8) return false;
        if (T <= 0 || T > max_T_) return false;
        if (rows_per_shard_ <= 0 || split_ngram_parts_ <= 0 ||
            static_cast<int>(shard_rows_.size()) != split_ngram_parts_) {
            throw std::runtime_error("Qwen4PleOffload::stage_and_upload: invalid PLE shard configuration");
        }
        for (int h = 0; h < 16; ++h) {
            if (head_vs_[h] <= 0) {
                throw std::runtime_error("Qwen4PleOffload::stage_and_upload: invalid PLE head vocab size");
            }
        }

        std::vector<int64_t> global_rows(static_cast<size_t>(T) * 16ULL);
        qwen4_ple_ngram_locate(h_tokens, T, eos_token_id, h_hist_in, mult_, head_vs_, head_off_, global_rows.data());

        // Validate every mapped row against each shard's actual row count (final shard may be shorter)
        for (int64_t row : global_rows) {
            if (row < 0) {
                throw std::out_of_range("Qwen4PleOffload::stage_and_upload: negative PLE row index");
            }
            int64_t shard = row / rows_per_shard_;
            int64_t local_row = row % rows_per_shard_;
            if (shard < 0 || shard >= static_cast<int64_t>(shard_rows_.size()) ||
                local_row < 0 || local_row >= shard_rows_[static_cast<size_t>(shard)]) {
                throw std::out_of_range("Qwen4PleOffload::stage_and_upload: PLE shard/row index out of range");
            }
        }

        auto slices = ink::tier::DeterministicNgramPrefetcher::plan_reads(global_rows.data(), T * 16, table_spec_);
        if (slices.empty()) {
            throw std::out_of_range("Qwen4PleOffload::stage_and_upload: PLE read plan is empty");
        }

        std::vector<uint8_t> unique_buf(slices.size() * 128ULL);

        struct PageKey {
            int fd;
            uint64_t page;
            bool operator==(const PageKey& o) const noexcept { return fd == o.fd && page == o.page; }
        };
        struct PageKeyHash {
            size_t operator()(const PageKey& k) const noexcept {
                return (static_cast<size_t>(k.fd) << 32) ^ static_cast<size_t>(k.page);
            }
        };
        std::unordered_set<PageKey, PageKeyHash> touched_pages;

        auto transport = reader_.batch_transport();
        for (size_t base = 0; base < slices.size(); base += 128) {
            const size_t chunk = std::min<size_t>(128, slices.size() - base);
            ink::ExpertReadBatch<128> batch(unique_buf.data() + base * 128ULL, chunk * 128ULL);
            for (size_t i = 0; i < chunk; ++i) {
                const auto& s = slices[base + i];
                if (s.shard_idx < 0 || s.shard_idx >= split_ngram_parts_ ||
                    s.byte_offset > static_cast<uint64_t>(shard_rows_[s.shard_idx]) * 128ULL - 128ULL) {
                    throw std::out_of_range("Qwen4PleOffload::stage_and_upload: PLE slice out of shard bounds");
                }
                const int fd = shard_fds_[s.shard_idx];
                const uint64_t off = shard_base_offs_[s.shard_idx] + s.byte_offset;
                batch.file(fd, off, i * 128ULL, 128ULL);

                uint64_t p_start = off / 4096ULL;
                uint64_t p_end = (off + 127ULL) / 4096ULL;
                for (uint64_t p = p_start; p <= p_end; ++p) {
                    touched_pages.insert({fd, p});
                }
            }
            (void)batch.execute_batched(transport);
        }

        // Telemetry accounting
        logical_bytes += static_cast<uint64_t>(T) * 16ULL * 128ULL;
        total_rows_requested += static_cast<uint64_t>(T) * 16ULL;
        unique_rows_read += static_cast<uint64_t>(slices.size());
        ++batch_reads;
        physical_bytes += static_cast<uint64_t>(touched_pages.size()) * 4096ULL;

        int b = next_buf_;
        next_buf_ ^= 1;
        if (buf_in_flight_[b]) {
            Q4_TIER_CUDA_CHECK(cudaEventSynchronize(h2d_done_[b]));
            buf_in_flight_[b] = false;
        }

        uint8_t* h_dst = static_cast<uint8_t*>(h_staged_fp8_[b].data());
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 16; ++h) {
                int64_t row = global_rows[static_cast<size_t>(t) * 16 + h];
                auto it = std::lower_bound(slices.begin(), slices.end(), row,
                                           [](const ink::tier::DeterministicNgramPrefetcher::ShardSlice& s, int64_t val) noexcept {
                                               return s.global_row < val;
                                           });
                if (it == slices.end() || it->global_row != row) {
                    throw std::out_of_range("Qwen4PleOffload::stage_and_upload: missing PLE slice for row " + std::to_string(row));
                }
                size_t slice_idx = std::distance(slices.begin(), it);
                const uint8_t* src_ptr = unique_buf.data() + slice_idx * 128ULL;
                uint8_t* dst_ptr = h_dst + (static_cast<size_t>(t) * 2048ULL + static_cast<size_t>(h) * 128ULL);
                std::memcpy(dst_ptr, src_ptr, 128ULL);
            }
        }

        size_t upload_bytes = static_cast<size_t>(T) * 2048ULL;
        Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_staged_fp8_[b], h_staged_fp8_[b].data(),
                                           upload_bytes, cudaMemcpyHostToDevice, stream));
        Q4_TIER_CUDA_CHECK(cudaEventRecord(h2d_done_[b], stream));
        buf_in_flight_[b] = true;
        last_slot_id_ = slot_id;
        last_epoch_ = ple_epoch;

        *out_d_fp8 = d_staged_fp8_[b];
        return true;
    }

    bool lookup_and_dequant_to_bf16(
        const int32_t* h_tokens, int T, int32_t eos_token_id,
        const int64_t h_hist_in[2], int slot_id, uint64_t ple_epoch,
        __nv_bfloat16* d_out, cudaStream_t stream) {
        uint8_t* d_fp8 = nullptr;
        if (!stage_and_upload(h_tokens, T, eos_token_id, h_hist_in, slot_id, ple_epoch, stream, &d_fp8)) {
            return false;
        }
        int last_buf = next_buf_ ^ 1;
        launch_qwen4_ple_staged_fp8_to_bf16(d_fp8, T * 2048, weight_scale_, d_out, stream);
        if (h2d_done_[last_buf]) {
            Q4_TIER_CUDA_CHECK(cudaEventRecord(h2d_done_[last_buf], stream));
        }
        return true;
    }

    const std::string& io_path() const noexcept { return reader_.effective_io_path(); }
    float weight_scale() const noexcept { return weight_scale_; }
    int64_t rows_per_shard() const noexcept { return rows_per_shard_; }
    int split_ngram_parts() const noexcept { return split_ngram_parts_; }
    int last_slot_id() const noexcept { return last_slot_id_; }
    uint64_t last_epoch() const noexcept { return last_epoch_; }
};

// ---------------------------------------------------------------------------
// 3. Qwen4MoeTierPool (Rules 3, 4, 5)
// ---------------------------------------------------------------------------

class Qwen4MoeTierPool {
public:
    enum class MoeTcDtype : int { OFF = 0, FP16 = 1, BF16 = 2 };

    struct Telemetry {
        uint64_t vram_hits = 0;
        uint64_t ram_hits = 0;
        uint64_t nvme_reads = 0;
        uint64_t prefetch_useful_bytes = 0;
        uint64_t prefetch_wasted_bytes = 0;
        uint64_t governor_throttles = 0;
        uint64_t prefill_waves = 0;
        uint64_t decode_steps = 0;
        uint64_t bypass_inserts = 0;
        uint64_t tc_experts_executed = 0;
        uint64_t simt_experts_executed = 0;
        uint64_t cpu_miss_experts = 0;
        uint64_t verify_cpu_miss_experts = 0;
        uint64_t zero_sync_handoffs = 0;
        int num_vram_slots = 0;
        int num_ram_slots = 0;
        int total_experts = 0;
        int soft_pin_layers = 0;
        int decode_bypass_slots = 0;
    };

private:
    struct ExpertDiskInfo {
        int fd = -1;
        uint64_t file_off = 0;
        size_t total_bytes = 0;
        bool contiguous_on_disk = false;
        int sub_fd[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
        uint64_t sub_off[9] = {0};
        size_t rel_off[9] = {0};
        size_t nbytes[9] = {0};
    };

    struct VramSlotMeta {
        int owner = -1;
        int layer = -1;
        int expert = -1;
        uint64_t generation = 0;
        uint64_t last_use_step = 0;
        int pin_count = 0;
        cudaEvent_t compute_done = nullptr;
        bool event_recorded = false;
        bool soft_pinned = false;
    };

    struct RamSlotMeta {
        int owner = -1;
        int layer = -1;
        int expert = -1;
        uint64_t generation = 0;
        uint64_t last_use_step = 0;
        int pin_count = 0;
        bool was_prefetched = false;
        bool prefetch_used = false;
    };

    int num_layers_ = 0;
    int num_experts_ = 0;
    int total_experts_ = 0;
    int D_ = 0;
    int inter_ = 0;
    int num_vram_slots_ = 0;
    int num_ram_slots_ = 0;
    int max_T_ = 0;
    int K_ = 0;
    int prefetch_depth_ = 2;

    Qwen4Q3ExpertSlotLayout layout_;
    uint64_t step_ = 0;
    Telemetry telemetry_;

    // Tier-1 VRAM Pool
    uint8_t* d_vram_pool_ = nullptr;
    const uint8_t** d_vram_slot_ptrs_ = nullptr;
    std::vector<VramSlotMeta> vram_slots_;

    // Tier-2 Host RAM Pool
    uint8_t* h_ram_pool_ = nullptr;
    std::vector<RamSlotMeta> ram_slots_;

    // Pinned H2D staging ring (kPinRing = 128 = 2x wave_cap to eliminate mid-wave host stalls)
    static constexpr int kPinRing = 128;
    ink::AlignedPinnedBuffer h_staging_ring_[kPinRing];
    cudaEvent_t staging_h2d_done_[kPinRing] = {nullptr};
    bool staging_in_flight_[kPinRing] = {false};
    int next_staging_slot_ = 0;

    // SPEC-14C: Dedicated async H2D stream + 2 device wave banks (zero host sync on compute_done)
    cudaStream_t h2d_stream_ = nullptr;
    int32_t* d_work_tk_[2] = {nullptr, nullptr};
    int32_t* d_work_slot_[2] = {nullptr, nullptr};
    int4* d_grp_meta_[2] = {nullptr, nullptr};
    cudaEvent_t wave_h2d_done_[2] = {nullptr, nullptr};
    cudaEvent_t wave_compute_done_[2] = {nullptr, nullptr};
    bool wave_compute_recorded_[2] = {false, false};
    cudaEvent_t decode_h2d_done_ = nullptr;
    int32_t* d_slot_for_k_ = nullptr;
    float* d_down_tk_f32_ = nullptr;
    cudaEvent_t topk_ready_ev_ = nullptr;

    // Host pinned transfer buffers (double-buffered worklists protected by per-buffer cudaEvent)
    ink::AlignedPinnedBuffer h_topk_ids_pin_;
    ink::AlignedPinnedBuffer h_topk_weights_pin_;
    ink::AlignedPinnedBuffer h_work_tk_pin_[2];
    ink::AlignedPinnedBuffer h_work_slot_pin_[2];
    ink::AlignedPinnedBuffer h_grp_meta_pin_[2];
    ink::AlignedPinnedBuffer h_slot_for_k_pin_[2];
    cudaEvent_t work_h2d_done_[2] = {nullptr, nullptr};
    bool work_in_flight_[2] = {false, false};
    int next_work_buf_ = 0;

    // Reusable NVMe batch read scratch (avoids per-wave mmap/munmap page-fault churn)
    std::vector<uint8_t> nvme_raw_scratch_;

    // SPEC-14C: Regime-aware cache policy (dynamic prefill soft-pin <=6 layers -> flush-free TinyLFU/LFU + bypass ring)
    int max_soft_pin_layers_ = 0;
    bool has_active_soft_pins_ = false;
    int decode_bypass_count_ = 0;
    int decode_bypass_cursor_ = 0;
    uint64_t decode_decay_counter_ = 0;
    static constexpr uint64_t kFreqDecayInterval = 2560; // ~64 decode tokens x 40 layers
    std::vector<uint32_t> expert_freq_;

    // SPEC-15A.2: L2-hot 4 MiB single-address Q3 -> FP16/BF16 Tensor-Core MoE scratch (8.25 MiB total <= 12 MiB L2)
    static constexpr int kMaxTcTileM = 256;
    MoeTcDtype moe_tc_dtype_ = MoeTcDtype::OFF;
    int moe_tc_thresh_ = 8;
    void* d_moe_tc_w_ = nullptr;        // [max(2*inter*D, D*inter)] x 2B = 4 MiB (gate+up fused, overwritten by down!)
    void* d_moe_tc_x_ = nullptr;        // [kMaxTcTileM, D] x 2B = 1 MiB
    float* d_moe_tc_gu_f32_ = nullptr;  // [kMaxTcTileM, 2*inter] x 4B = 1 MiB
    void* d_moe_tc_act_ = nullptr;      // [kMaxTcTileM, inter] x 2B = 0.25 MiB
    float* d_moe_tc_down_f32_ = nullptr;// [kMaxTcTileM, D] x 4B = 2 MiB

    // SPEC-17A + SPEC-19B: Hybrid GPU+CPU parallel RAM-miss Q3 MoE executor
    // (decode T==1 & speculative verify 2<=T<=8, 2-buffer ping-pong)
    static constexpr int kMaxHybridVerifyT = 8;
    static constexpr int kDefaultVerifyCpuCap = 12;
    static constexpr int kMaxVerifyCpuCap = 64;
    static constexpr int kDefaultT1CpuMissMax = 4;
    bool hybrid_cpu_miss_ = false;
    bool pending_promo_h2d_ = false;
    int verify_cpu_miss_cap_ = kDefaultVerifyCpuCap;
    int t1_cpu_miss_max_ = kDefaultT1CpuMissMax;
    std::unique_ptr<Qwen4CpuMissExecutor> cpu_miss_exec_;
    ink::AlignedPinnedBuffer h_x_t1_pin_;
    ink::AlignedPinnedBuffer h_cpu_out_pin_[2];
    ink::AlignedPinnedBuffer h_cpu_verify_down_pin_[2];
    ink::AlignedPinnedBuffer h_cpu_verify_tk_pin_[2];
    float* d_cpu_out_f32_ = nullptr;
    float* d_gpu_out_f32_ = nullptr;
    float* d_cpu_verify_down_f32_ = nullptr;
    int32_t* d_cpu_verify_tk_ = nullptr;
    cudaEvent_t cpu_out_h2d_done_[2] = {nullptr, nullptr};
    bool cpu_out_h2d_in_flight_[2] = {false, false};
    int next_cpu_out_buf_ = 0;
    cudaEvent_t cpu_verify_h2d_done_[2] = {nullptr, nullptr};
    bool cpu_verify_h2d_in_flight_[2] = {false, false};
    int next_cpu_verify_buf_ = 0;

    // SPEC-20B: Zero-sync mapped pinned host handoff for T==1 decode routing
    bool zero_sync_handoff_ = false;
    void* h_handoff_raw_ = nullptr;
    void* d_handoff_raw_ = nullptr;
    Qwen4T1HandoffHeader* h_handoff_hdr_ = nullptr;
    Qwen4T1HandoffHeader* d_handoff_hdr_ = nullptr;
    uint16_t* h_handoff_x_ = nullptr;
    uint16_t* d_handoff_x_ = nullptr;
    uint32_t* d_handoff_gpu_seq_ = nullptr;
    uint32_t expected_handoff_seq_ = 0;

    // Tier-3 NVMe reader, async prefetch queue (ink::ExpertReadQueue), & policy
    ink::AsyncBlockReader nvme_reader_{128, true};
    ink::ExpertReadQueue<1> prefetch_queue_;
    ink::AsyncBlockReader prefetch_reader_{64, true};
    std::vector<uint8_t> prefetch_raw_scratch_;
    std::atomic<bool> prefetch_cancel_{false};
    struct PendingPrefetchItem {
        int layer = -1;
        int expert = -1;
        int ram_slot = -1;
        bool ok = false;
    };
    std::vector<PendingPrefetchItem> pending_prefetch_;
    bool prefetch_in_flight_ = false;
    ink::tier::BeladyPinPolicy vram_belady_{0.40};
    ink::tier::BeladyPinPolicy ram_belady_{0.40};
    ink::tier::AdaptiveRooflineGovernor governor_;

    // Global lookups: (layer * num_experts + expert) -> slot index (-1 if absent)
    std::vector<int> vram_map_;
    std::vector<int> ram_map_;
    std::vector<ExpertDiskInfo> disk_info_;
    std::mutex exec_mu_;

    void unpack_expert_to_slot(const uint8_t* raw_buf, uint8_t* dst_slot, const ExpertDiskInfo& info) const noexcept {
        // Map disk subtensors strictly to 256-byte aligned layout offsets
        std::memcpy(dst_slot + layout_.gate_q3_off, raw_buf + info.rel_off[0], info.nbytes[0]);
        std::memcpy(dst_slot + layout_.gate_sc_off, raw_buf + info.rel_off[1], info.nbytes[1]);
        std::memcpy(dst_slot + layout_.gate_gs_off, raw_buf + info.rel_off[2], info.nbytes[2]);
        std::memcpy(dst_slot + layout_.up_q3_off,   raw_buf + info.rel_off[3], info.nbytes[3]);
        std::memcpy(dst_slot + layout_.up_sc_off,   raw_buf + info.rel_off[4], info.nbytes[4]);
        std::memcpy(dst_slot + layout_.up_gs_off,   raw_buf + info.rel_off[5], info.nbytes[5]);
        std::memcpy(dst_slot + layout_.down_q3_off, raw_buf + info.rel_off[6], info.nbytes[6]);
        std::memcpy(dst_slot + layout_.down_sc_off, raw_buf + info.rel_off[7], info.nbytes[7]);
        std::memcpy(dst_slot + layout_.down_gs_off, raw_buf + info.rel_off[8], info.nbytes[8]);
    }

    void read_expert_into_slot(const ExpertDiskInfo& info, uint8_t* dst_slot,
                               ink::AsyncBlockReader& reader,
                               std::vector<uint8_t>& raw_scratch,
                               const std::atomic<bool>* cancel = nullptr) const {
        auto transport = reader.batch_transport(cancel);
        if (info.contiguous_on_disk) {
            if (raw_scratch.size() < info.total_bytes) {
                raw_scratch.resize(info.total_bytes);
            }
            ink::ExpertReadBatch<1> batch(raw_scratch.data(), info.total_bytes);
            batch.file(info.fd, info.file_off, 0, info.total_bytes);
            (void)batch.execute_batched(transport);
            unpack_expert_to_slot(raw_scratch.data(), dst_slot, info);
        } else {
            const size_t layout_offs[9] = {
                layout_.gate_q3_off, layout_.gate_sc_off, layout_.gate_gs_off,
                layout_.up_q3_off,   layout_.up_sc_off,   layout_.up_gs_off,
                layout_.down_q3_off, layout_.down_sc_off, layout_.down_gs_off
            };
            ink::ExpertReadBatch<9> batch(dst_slot, layout_.slot_stride);
            for (int i = 0; i < 9; ++i) {
                batch.file(info.sub_fd[i], info.sub_off[i], layout_offs[i], info.nbytes[i]);
            }
            (void)batch.execute_batched(transport);
        }
    }

    void clear_ram_slot_meta(int ram_slot) noexcept {
        ram_slots_[ram_slot].owner = -1;
        ram_slots_[ram_slot].layer = -1;
        ram_slots_[ram_slot].expert = -1;
        ram_slots_[ram_slot].was_prefetched = false;
        ram_slots_[ram_slot].prefetch_used = false;
    }

    void clear_vram_slot_meta(int vram_slot) noexcept {
        vram_slots_[vram_slot].owner = -1;
        vram_slots_[vram_slot].layer = -1;
        vram_slots_[vram_slot].expert = -1;
        vram_slots_[vram_slot].soft_pinned = false;
    }

    void drain_pending_prefetch(bool cancel_first = false) noexcept {
        if (!prefetch_in_flight_) return;
        if (cancel_first) {
            prefetch_cancel_.store(true, std::memory_order_release);
        }
        prefetch_queue_.wait(0, /*rethrow=*/false);
        prefetch_in_flight_ = false;
        for (const auto& item : pending_prefetch_) {
            const int rs = item.ram_slot;
            if (rs < 0 || rs >= num_ram_slots_) continue;
            if (item.ok && !cancel_first) {
                const int e_id = item.layer * num_experts_ + item.expert;
                if (e_id >= 0 && e_id < total_experts_ && ram_map_[e_id] < 0) {
                    ink::replace_expert_slot(
                        ram_slots_[rs].owner, e_id,
                        [] {},
                        [&] { clear_ram_slot_meta(rs); });
                    ram_slots_[rs].layer = item.layer;
                    ram_slots_[rs].expert = item.expert;
                    ram_slots_[rs].generation++;
                    ram_slots_[rs].last_use_step = step_;
                    ram_slots_[rs].was_prefetched = true;
                    ram_slots_[rs].prefetch_used = false;
                    ram_map_[e_id] = rs;
                } else {
                    clear_ram_slot_meta(rs);
                }
            } else {
                clear_ram_slot_meta(rs);
            }
            if (ram_slots_[rs].pin_count > 0) {
                ram_slots_[rs].pin_count--;
            }
        }
        pending_prefetch_.clear();
        if (cancel_first) {
            prefetch_cancel_.store(false, std::memory_order_release);
        }
    }

    void fetch_expert_to_ram(int layer, int expert, int ram_slot, bool was_prefetched) {
        int e_id = layer * num_experts_ + expert;
        const auto& info = disk_info_[e_id];
        uint8_t* dst_slot = h_ram_pool_ + static_cast<size_t>(ram_slot) * layout_.slot_stride;

        ink::replace_expert_slot(
            ram_slots_[ram_slot].owner, e_id,
            [&] {
                read_expert_into_slot(info, dst_slot, nvme_reader_, nvme_raw_scratch_);
            },
            [&] {
                clear_ram_slot_meta(ram_slot);
                if (e_id >= 0 && e_id < static_cast<int>(ram_map_.size()) && ram_map_[e_id] == ram_slot) {
                    ram_map_[e_id] = -1;
                }
            });

        ram_slots_[ram_slot].layer = layer;
        ram_slots_[ram_slot].expert = expert;
        ram_slots_[ram_slot].generation++;
        ram_slots_[ram_slot].last_use_step = step_;
        ram_slots_[ram_slot].was_prefetched = was_prefetched;
        ram_slots_[ram_slot].prefetch_used = false;
        ram_map_[e_id] = ram_slot;
    }

    void batch_fetch_experts_to_ram(const std::vector<std::pair<int, int>>& missing_experts,
                                    const std::vector<int>& target_ram_slots,
                                    bool was_prefetched) {
        if (missing_experts.empty()) return;
        size_t count = missing_experts.size();

        // Invalidate target slot owners before I/O so any failure leaves owner = -1
        for (size_t i = 0; i < count; ++i) {
            clear_ram_slot_meta(target_ram_slots[i]);
        }

        size_t total_contig_bytes = 0;
        std::vector<size_t> scratch_offs(count, 0);
        std::vector<size_t> contig_indices;
        contig_indices.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            int l = missing_experts[i].first;
            int e = missing_experts[i].second;
            int e_id = l * num_experts_ + e;
            const auto& info = disk_info_[e_id];
            if (info.contiguous_on_disk) {
                scratch_offs[i] = total_contig_bytes;
                total_contig_bytes += info.total_bytes;
                contig_indices.push_back(i);
            }
        }
        if (total_contig_bytes > nvme_raw_scratch_.size()) {
            nvme_raw_scratch_.resize(total_contig_bytes);
        }

        // Route all contiguous expert reads through ink::ExpertReadBatch<64>::execute_batched
        auto transport = nvme_reader_.batch_transport();
        for (size_t base = 0; base < contig_indices.size(); base += 64) {
            const size_t n = std::min<size_t>(64, contig_indices.size() - base);
            const size_t chunk_off = scratch_offs[contig_indices[base]];
            const size_t last_idx = contig_indices[base + n - 1];
            const int last_eid = missing_experts[last_idx].first * num_experts_ + missing_experts[last_idx].second;
            const size_t chunk_cap = (scratch_offs[last_idx] - chunk_off) + disk_info_[last_eid].total_bytes;
            ink::ExpertReadBatch<64> batch(nvme_raw_scratch_.data() + chunk_off, chunk_cap);
            for (size_t j = 0; j < n; ++j) {
                const size_t idx = contig_indices[base + j];
                const int e_id = missing_experts[idx].first * num_experts_ + missing_experts[idx].second;
                const auto& info = disk_info_[e_id];
                batch.file(info.fd, info.file_off, scratch_offs[idx] - chunk_off, info.total_bytes);
            }
            (void)batch.execute_batched(transport);
        }

        for (size_t i = 0; i < count; ++i) {
            int l = missing_experts[i].first;
            int e = missing_experts[i].second;
            int ram_slot = target_ram_slots[i];
            int e_id = l * num_experts_ + e;
            const auto& info = disk_info_[e_id];
            uint8_t* dst_slot = h_ram_pool_ + static_cast<size_t>(ram_slot) * layout_.slot_stride;

            if (info.contiguous_on_disk) {
                ink::replace_expert_slot(
                    ram_slots_[ram_slot].owner, e_id,
                    [&] {
                        unpack_expert_to_slot(nvme_raw_scratch_.data() + scratch_offs[i], dst_slot, info);
                    },
                    [&] {
                        clear_ram_slot_meta(ram_slot);
                    });
            } else {
                fetch_expert_to_ram(l, e, ram_slot, was_prefetched);
                continue;
            }

            ram_slots_[ram_slot].layer = l;
            ram_slots_[ram_slot].expert = e;
            ram_slots_[ram_slot].generation++;
            ram_slots_[ram_slot].last_use_step = step_;
            ram_slots_[ram_slot].was_prefetched = was_prefetched;
            ram_slots_[ram_slot].prefetch_used = false;
            ram_map_[e_id] = ram_slot;
        }
    }

    void stage_ram_to_vram_async(int ram_slot, int vram_slot, cudaStream_t stream) {
        int ring_idx = next_staging_slot_;
        next_staging_slot_ = (next_staging_slot_ + 1) % kPinRing;

        if (staging_in_flight_[ring_idx]) {
            Q4_TIER_CUDA_CHECK(cudaEventSynchronize(staging_h2d_done_[ring_idx]));
            staging_in_flight_[ring_idx] = false;
        }

        uint8_t* ram_ptr = h_ram_pool_ + static_cast<size_t>(ram_slot) * layout_.slot_stride;
        std::memcpy(h_staging_ring_[ring_idx].data(), ram_ptr, layout_.slot_stride);

        uint8_t* vram_dst = d_vram_pool_ + static_cast<size_t>(vram_slot) * layout_.slot_stride;
        Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(vram_dst, h_staging_ring_[ring_idx].data(),
                                           layout_.slot_stride, cudaMemcpyHostToDevice, stream));
        Q4_TIER_CUDA_CHECK(cudaEventRecord(staging_h2d_done_[ring_idx], stream));
        staging_in_flight_[ring_idx] = true;
    }

public:
    Qwen4MoeTierPool() = default;

    ~Qwen4MoeTierPool() {
        release();
    }

    Qwen4MoeTierPool(const Qwen4MoeTierPool&) = delete;
    Qwen4MoeTierPool& operator=(const Qwen4MoeTierPool&) = delete;

    Qwen4MoeTierPool(Qwen4MoeTierPool&&) = delete;
    Qwen4MoeTierPool& operator=(Qwen4MoeTierPool&&) = delete;

    void release() noexcept {
        drain_pending_prefetch(/*cancel_first=*/true);
        prefetch_queue_.shutdown();
        prefetch_raw_scratch_.clear();
        if (h2d_stream_) {
            cudaStreamSynchronize(h2d_stream_);
        }
        for (int i = 0; i < kPinRing; ++i) {
            if (staging_in_flight_[i] && staging_h2d_done_[i]) {
                cudaEventSynchronize(staging_h2d_done_[i]);
            }
            if (staging_h2d_done_[i]) {
                cudaEventDestroy(staging_h2d_done_[i]);
                staging_h2d_done_[i] = nullptr;
            }
            h_staging_ring_[i].release();
            staging_in_flight_[i] = false;
        }

        for (int b = 0; b < 2; ++b) {
            if (work_in_flight_[b] && work_h2d_done_[b]) {
                cudaEventSynchronize(work_h2d_done_[b]);
            }
            if (work_h2d_done_[b]) {
                cudaEventDestroy(work_h2d_done_[b]);
                work_h2d_done_[b] = nullptr;
            }
            if (wave_compute_recorded_[b] && wave_compute_done_[b]) {
                cudaEventSynchronize(wave_compute_done_[b]);
            }
            if (wave_h2d_done_[b]) {
                cudaEventDestroy(wave_h2d_done_[b]);
                wave_h2d_done_[b] = nullptr;
            }
            if (wave_compute_done_[b]) {
                cudaEventDestroy(wave_compute_done_[b]);
                wave_compute_done_[b] = nullptr;
            }
            wave_compute_recorded_[b] = false;
            work_in_flight_[b] = false;
            h_work_tk_pin_[b].release();
            h_work_slot_pin_[b].release();
            h_grp_meta_pin_[b].release();
            h_slot_for_k_pin_[b].release();
            if (d_work_tk_[b]) { cudaFree(d_work_tk_[b]); d_work_tk_[b] = nullptr; }
            if (d_work_slot_[b]) { cudaFree(d_work_slot_[b]); d_work_slot_[b] = nullptr; }
            if (d_grp_meta_[b]) { cudaFree(d_grp_meta_[b]); d_grp_meta_[b] = nullptr; }
        }
        next_work_buf_ = 0;

        if (decode_h2d_done_) {
            cudaEventDestroy(decode_h2d_done_);
            decode_h2d_done_ = nullptr;
        }

        for (auto& s : vram_slots_) {
            if (s.event_recorded && s.compute_done) {
                cudaEventSynchronize(s.compute_done);
            }
            if (s.compute_done) {
                cudaEventDestroy(s.compute_done);
                s.compute_done = nullptr;
            }
        }
        vram_slots_.clear();

        if (h2d_stream_) {
            cudaStreamDestroy(h2d_stream_);
            h2d_stream_ = nullptr;
        }

        if (d_vram_pool_) {
            cudaFree(d_vram_pool_);
            d_vram_pool_ = nullptr;
        }
        if (d_vram_slot_ptrs_) {
            cudaFree(const_cast<uint8_t**>(d_vram_slot_ptrs_));
            d_vram_slot_ptrs_ = nullptr;
        }
        if (d_slot_for_k_) { cudaFree(d_slot_for_k_); d_slot_for_k_ = nullptr; }
        if (d_down_tk_f32_) { cudaFree(d_down_tk_f32_); d_down_tk_f32_ = nullptr; }
        if (d_moe_tc_w_) { cudaFree(d_moe_tc_w_); d_moe_tc_w_ = nullptr; }
        if (d_moe_tc_x_) { cudaFree(d_moe_tc_x_); d_moe_tc_x_ = nullptr; }
        if (d_moe_tc_gu_f32_) { cudaFree(d_moe_tc_gu_f32_); d_moe_tc_gu_f32_ = nullptr; }
        if (d_moe_tc_act_) { cudaFree(d_moe_tc_act_); d_moe_tc_act_ = nullptr; }
        if (d_moe_tc_down_f32_) { cudaFree(d_moe_tc_down_f32_); d_moe_tc_down_f32_ = nullptr; }
        if (d_cpu_out_f32_) { cudaFree(d_cpu_out_f32_); d_cpu_out_f32_ = nullptr; }
        if (d_gpu_out_f32_) { cudaFree(d_gpu_out_f32_); d_gpu_out_f32_ = nullptr; }
        if (d_cpu_verify_down_f32_) { cudaFree(d_cpu_verify_down_f32_); d_cpu_verify_down_f32_ = nullptr; }
        if (d_cpu_verify_tk_) { cudaFree(d_cpu_verify_tk_); d_cpu_verify_tk_ = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (cpu_out_h2d_in_flight_[b] && cpu_out_h2d_done_[b]) {
                cudaEventSynchronize(cpu_out_h2d_done_[b]);
            }
            if (cpu_out_h2d_done_[b]) { cudaEventDestroy(cpu_out_h2d_done_[b]); cpu_out_h2d_done_[b] = nullptr; }
            cpu_out_h2d_in_flight_[b] = false;
            h_cpu_out_pin_[b].release();

            if (cpu_verify_h2d_in_flight_[b] && cpu_verify_h2d_done_[b]) {
                cudaEventSynchronize(cpu_verify_h2d_done_[b]);
            }
            if (cpu_verify_h2d_done_[b]) { cudaEventDestroy(cpu_verify_h2d_done_[b]); cpu_verify_h2d_done_[b] = nullptr; }
            cpu_verify_h2d_in_flight_[b] = false;
            h_cpu_verify_down_pin_[b].release();
            h_cpu_verify_tk_pin_[b].release();
        }
        next_cpu_out_buf_ = 0;
        next_cpu_verify_buf_ = 0;
        pending_promo_h2d_ = false;
        h_x_t1_pin_.release();
        cpu_miss_exec_.reset();
        if (d_handoff_gpu_seq_) { cudaFree(d_handoff_gpu_seq_); d_handoff_gpu_seq_ = nullptr; }
        if (h_handoff_raw_) { cudaFreeHost(h_handoff_raw_); h_handoff_raw_ = nullptr; }
        d_handoff_raw_ = nullptr;
        h_handoff_hdr_ = nullptr;
        d_handoff_hdr_ = nullptr;
        h_handoff_x_ = nullptr;
        d_handoff_x_ = nullptr;
        expected_handoff_seq_ = 0;
        zero_sync_handoff_ = false;
        if (topk_ready_ev_) { cudaEventDestroy(topk_ready_ev_); topk_ready_ev_ = nullptr; }

        if (h_ram_pool_) {
            std::free(h_ram_pool_);
            h_ram_pool_ = nullptr;
        }
        ram_slots_.clear();

        h_topk_ids_pin_.release();
        h_topk_weights_pin_.release();

        nvme_raw_scratch_.clear();
        expert_freq_.clear();
        max_soft_pin_layers_ = 0;
        has_active_soft_pins_ = false;
        decode_bypass_count_ = 0;
        decode_bypass_cursor_ = 0;
        decode_decay_counter_ = 0;

        vram_map_.clear();
        ram_map_.clear();
        disk_info_.clear();
    }

    void init(
        const SafetensorsFile& st,
        int num_layers, int num_experts, int D, int inter,
        int num_vram_slots, int num_ram_slots, int max_T, int K,
        int prefetch_depth = 2,
        bool preload_all_ram = false,
        bool allow_io_uring = true,
        MoeTcDtype moe_tc_dtype = MoeTcDtype::OFF,
        int moe_tc_thresh = 8,
        bool hybrid_cpu_miss = false,
        int cpu_threads = 0) {
        release();
        moe_tc_dtype_ = moe_tc_dtype;
        moe_tc_thresh_ = std::max(1, moe_tc_thresh);
        hybrid_cpu_miss_ = hybrid_cpu_miss;

        num_layers_ = num_layers;
        num_experts_ = num_experts;
        total_experts_ = num_layers * num_experts;
        D_ = D;
        inter_ = inter;
        if (max_T <= 0 || K <= 0 || D_ <= 0 || inter_ <= 0) {
            throw std::runtime_error("Qwen4MoeTierPool::init: invalid non-positive dimensions");
        }
        max_T_ = max_T;
        K_ = K;

        int min_slots = std::max(1, std::min(K_, num_experts_));
        if (num_vram_slots < min_slots) {
            throw std::runtime_error("Qwen4MoeTierPool::init: num_vram_slots (" +
                std::to_string(num_vram_slots) + ") < min_slots (" +
                std::to_string(min_slots) + ")");
        }
        if (num_ram_slots < min_slots) {
            throw std::runtime_error("Qwen4MoeTierPool::init: num_ram_slots (" +
                std::to_string(num_ram_slots) + ") < min_slots (" +
                std::to_string(min_slots) + ")");
        }
        num_vram_slots_ = num_vram_slots;
        num_ram_slots_ = num_ram_slots;

        prefetch_depth_ = prefetch_depth;
        step_ = 0;

        layout_ = Qwen4Q3ExpertSlotLayout::compute(D_, inter_);

        // H4: Reset policy instances & configure governor
        vram_belady_ = ink::tier::BeladyPinPolicy(0.40);
        ram_belady_ = ink::tier::BeladyPinPolicy(0.40);
        governor_ = ink::tier::AdaptiveRooflineGovernor();
        governor_.configure(prefetch_depth_);
        nvme_reader_ = ink::AsyncBlockReader(128, allow_io_uring);
        prefetch_reader_ = ink::AsyncBlockReader(64, allow_io_uring);
        prefetch_cancel_.store(false, std::memory_order_release);
        if (prefetch_depth_ > 0) {
            prefetch_queue_.start(1);
        }

        telemetry_ = Telemetry{};
        telemetry_.num_vram_slots = num_vram_slots_;
        telemetry_.num_ram_slots = num_ram_slots_;
        telemetry_.total_experts = total_experts_;

        // Determine tensor name prefix ("model.language_model.layers." vs "model.layers.")
        std::string prefix = "model.language_model.layers.";
        std::string test_k = prefix + "0.mlp.experts.0.gate_proj.weight_q3";
        if (!st.has(test_k)) {
            prefix = "model.layers.";
        }

        const char* kSubtensors[9] = {
            "gate_proj.weight_q3",
            "gate_proj.weight_q3_scale",
            "gate_proj.weight_q3_scale_2",
            "up_proj.weight_q3",
            "up_proj.weight_q3_scale",
            "up_proj.weight_q3_scale_2",
            "down_proj.weight_q3",
            "down_proj.weight_q3_scale",
            "down_proj.weight_q3_scale_2"
        };

        const size_t expected_bytes[9] = {
            static_cast<size_t>(inter_) * (static_cast<size_t>(D_ / 8) * 3ULL), // gate_q3
            static_cast<size_t>(inter_) * static_cast<size_t>(D_ / 32),          // gate_sc
            sizeof(float),                                                      // gate_gs (4)
            static_cast<size_t>(inter_) * (static_cast<size_t>(D_ / 8) * 3ULL), // up_q3
            static_cast<size_t>(inter_) * static_cast<size_t>(D_ / 32),          // up_sc
            sizeof(float),                                                      // up_gs (4)
            static_cast<size_t>(D_) * (static_cast<size_t>(inter_ / 8) * 3ULL), // down_q3
            static_cast<size_t>(D_) * static_cast<size_t>(inter_ / 32),          // down_sc
            sizeof(float)                                                       // down_gs (4)
        };

        const size_t layout_offs[9] = {
            layout_.gate_q3_off,
            layout_.gate_sc_off,
            layout_.gate_gs_off,
            layout_.up_q3_off,
            layout_.up_sc_off,
            layout_.up_gs_off,
            layout_.down_q3_off,
            layout_.down_sc_off,
            layout_.down_gs_off
        };

        disk_info_.resize(total_experts_);
        for (int l = 0; l < num_layers_; ++l) {
            for (int e = 0; e < num_experts_; ++e) {
                int e_id = l * num_experts_ + e;
                auto& info = disk_info_[e_id];

                int common_fd = -1;
                uint64_t min_off = std::numeric_limits<uint64_t>::max();
                uint64_t max_end = 0;
                bool same_fd = true;
                uint64_t tensor_offs[9] = {0};

                for (int i = 0; i < 9; ++i) {
                    std::string tname = prefix + std::to_string(l) + ".mlp.experts." + std::to_string(e) + "." + kSubtensors[i];
                    const auto& m = st.info(tname);
                    if (m.nbytes != expected_bytes[i]) {
                        throw std::runtime_error("Qwen4MoeTierPool::init: exact size mismatch for tensor " + tname +
                                                 ": got " + std::to_string(m.nbytes) +
                                                 ", expected " + std::to_string(expected_bytes[i]));
                    }
                    if (layout_offs[i] + m.nbytes > layout_.slot_stride) {
                        throw std::runtime_error("Qwen4MoeTierPool::init: tensor offset + size exceeds slot_stride for " + tname +
                                                 ": layout_off=" + std::to_string(layout_offs[i]) +
                                                 ", nbytes=" + std::to_string(m.nbytes) +
                                                 ", slot_stride=" + std::to_string(layout_.slot_stride));
                    }
                    info.nbytes[i] = m.nbytes;
                    int fd = -1;
                    uint64_t file_off = 0;
                    if (!st.slice_location(tname, 0, m.nbytes, fd, file_off)) {
                        throw std::runtime_error("Qwen4MoeTierPool::init: slice_location failed for " + tname);
                    }
                    info.sub_fd[i] = fd;
                    info.sub_off[i] = file_off;
                    tensor_offs[i] = file_off;
                    if (i == 0) common_fd = fd;
                    else if (fd != common_fd) same_fd = false;

                    if (file_off < min_off) min_off = file_off;
                    uint64_t end = file_off + m.nbytes;
                    if (end > max_end) max_end = end;
                }

                info.fd = common_fd;
                info.file_off = min_off;
                info.total_bytes = (max_end >= min_off) ? static_cast<size_t>(max_end - min_off) : 0;
                bool bounds_ok = true;
                for (int i = 0; i < 9; ++i) {
                    info.rel_off[i] = static_cast<size_t>(tensor_offs[i] - min_off);
                    if (info.total_bytes < info.rel_off[i] + info.nbytes[i]) {
                        bounds_ok = false;
                    }
                }
                info.contiguous_on_disk = same_fd && bounds_ok && (info.total_bytes <= 1280000ULL);
            }
        }

        // Allocate Tier-1 VRAM pool
        size_t vram_bytes = static_cast<size_t>(num_vram_slots_) * layout_.slot_stride;
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_vram_pool_, vram_bytes));

        std::vector<const uint8_t*> h_slot_ptrs(num_vram_slots_);
        for (int s = 0; s < num_vram_slots_; ++s) {
            h_slot_ptrs[s] = d_vram_pool_ + static_cast<size_t>(s) * layout_.slot_stride;
        }
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_vram_slot_ptrs_, sizeof(const uint8_t*) * num_vram_slots_));
        Q4_TIER_CUDA_CHECK(cudaMemcpy(const_cast<uint8_t**>(d_vram_slot_ptrs_), h_slot_ptrs.data(),
                                     sizeof(const uint8_t*) * num_vram_slots_, cudaMemcpyHostToDevice));

        vram_slots_.resize(num_vram_slots_);
        for (int s = 0; s < num_vram_slots_; ++s) {
            Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&vram_slots_[s].compute_done, cudaEventDisableTiming));
            vram_slots_[s].event_recorded = false;
        }

        // Allocate Tier-2 Host RAM pool (aligned posix_memalign, no global cudaHostRegister)
        size_t total_ram_bytes = static_cast<size_t>(num_ram_slots_) * layout_.slot_stride;
        void* p_ram = nullptr;
        int ret = ::posix_memalign(&p_ram, 4096, total_ram_bytes);
        if (ret != 0 || !p_ram) {
            throw std::bad_alloc();
        }
        h_ram_pool_ = static_cast<uint8_t*>(p_ram);
        std::memset(h_ram_pool_, 0, total_ram_bytes);
        ram_slots_.resize(num_ram_slots_);

        // Allocate Pinned H2D staging ring
        for (int i = 0; i < kPinRing; ++i) {
            h_staging_ring_[i].allocate(layout_.slot_stride, true);
            Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&staging_h2d_done_[i], cudaEventDisableTiming));
            staging_in_flight_[i] = false;
        }
        next_staging_slot_ = 0;

        // Allocate device scratch buffers with checked multiplication
        size_t work_elems = 0;
        if (__builtin_mul_overflow(static_cast<size_t>(max_T_), static_cast<size_t>(K_), &work_elems)) {
            throw std::runtime_error("Qwen4MoeTierPool::init: integer overflow in work_elems calculation");
        }
        size_t work_tk_bytes = 0;
        if (__builtin_mul_overflow(work_elems, sizeof(int32_t), &work_tk_bytes)) {
            throw std::runtime_error("Qwen4MoeTierPool::init: integer overflow in work_tk_bytes calculation");
        }
        size_t slot_for_k_bytes = 0;
        if (__builtin_mul_overflow(static_cast<size_t>(K_), sizeof(int32_t), &slot_for_k_bytes)) {
            throw std::runtime_error("Qwen4MoeTierPool::init: integer overflow in slot_for_k_bytes calculation");
        }
        size_t d_down_elems = 0;
        if (__builtin_mul_overflow(work_elems, static_cast<size_t>(D_), &d_down_elems)) {
            throw std::runtime_error("Qwen4MoeTierPool::init: integer overflow in d_down_elems calculation");
        }
        size_t d_down_bytes = 0;
        if (__builtin_mul_overflow(d_down_elems, sizeof(float), &d_down_bytes)) {
            throw std::runtime_error("Qwen4MoeTierPool::init: integer overflow in d_down_bytes calculation");
        }

        Q4_TIER_CUDA_CHECK(cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) {
            Q4_TIER_CUDA_CHECK(cudaMalloc(&d_work_tk_[b], work_tk_bytes));
            Q4_TIER_CUDA_CHECK(cudaMalloc(&d_work_slot_[b], work_tk_bytes));
            Q4_TIER_CUDA_CHECK(cudaMalloc(&d_grp_meta_[b], work_elems * sizeof(int4)));
            Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&wave_h2d_done_[b], cudaEventDisableTiming));
            Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&wave_compute_done_[b], cudaEventDisableTiming));
            wave_compute_recorded_[b] = false;
        }
        Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&decode_h2d_done_, cudaEventDisableTiming));
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_slot_for_k_, slot_for_k_bytes));
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_down_tk_f32_, d_down_bytes));
        Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&topk_ready_ev_, cudaEventDisableTiming));

        // SPEC-15A.2: Allocate L2-hot 4 MiB single-address TC scratch (8.25 MiB total) when MoE TC enabled
        if (moe_tc_dtype_ != MoeTcDtype::OFF) {
            ensure_moe_tc_scratch();
        }

        // SPEC-17A + SPEC-19B: Allocate Hybrid GPU+CPU parallel RAM-miss buffers (2-buffer ping-pong) & worker pool
        verify_cpu_miss_cap_ = kDefaultVerifyCpuCap;
        if (const char* vc = std::getenv("WARPGRID_Q4_VERIFY_CPU_CAP")) {
            verify_cpu_miss_cap_ = std::max(0, std::min(kMaxVerifyCpuCap, std::atoi(vc)));
        }
        t1_cpu_miss_max_ = kDefaultT1CpuMissMax;
        if (const char* cm = std::getenv("WARPGRID_Q4_CPU_MISS_MAX")) {
            t1_cpu_miss_max_ = std::max(0, std::min(8, std::atoi(cm)));
        }
        if (hybrid_cpu_miss_) {
            const size_t x_pin_tokens = static_cast<size_t>(std::max(1, std::min(max_T_, kMaxHybridVerifyT)));
            h_x_t1_pin_.allocate(x_pin_tokens * static_cast<size_t>(D_) * sizeof(uint16_t), true);
            const size_t verify_cap_alloc = static_cast<size_t>(std::max(1, verify_cpu_miss_cap_));
            for (int b = 0; b < 2; ++b) {
                h_cpu_out_pin_[b].allocate(static_cast<size_t>(D_) * sizeof(float), true);
                Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&cpu_out_h2d_done_[b], cudaEventDisableTiming));
                cpu_out_h2d_in_flight_[b] = false;

                h_cpu_verify_down_pin_[b].allocate(verify_cap_alloc * static_cast<size_t>(D_) * sizeof(float), true);
                h_cpu_verify_tk_pin_[b].allocate(verify_cap_alloc * sizeof(int32_t), true);
                Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&cpu_verify_h2d_done_[b], cudaEventDisableTiming));
                cpu_verify_h2d_in_flight_[b] = false;
            }
            next_cpu_out_buf_ = 0;
            next_cpu_verify_buf_ = 0;
            Q4_TIER_CUDA_CHECK(cudaMalloc(&d_cpu_out_f32_, static_cast<size_t>(D_) * sizeof(float)));
            Q4_TIER_CUDA_CHECK(cudaMalloc(&d_gpu_out_f32_, static_cast<size_t>(D_) * sizeof(float)));
            Q4_TIER_CUDA_CHECK(cudaMalloc(&d_cpu_verify_down_f32_, verify_cap_alloc * static_cast<size_t>(D_) * sizeof(float)));
            Q4_TIER_CUDA_CHECK(cudaMalloc(&d_cpu_verify_tk_, verify_cap_alloc * sizeof(int32_t)));
            pending_promo_h2d_ = false;
            cpu_miss_exec_ = std::make_unique<Qwen4CpuMissExecutor>(cpu_threads);
        }

        // Allocate host transfer pinned buffers (double-buffered worklists)
        h_topk_ids_pin_.allocate(work_tk_bytes, true);
        size_t topk_weights_bytes = 0;
        if (__builtin_mul_overflow(work_elems, sizeof(float), &topk_weights_bytes)) {
            throw std::runtime_error("Qwen4MoeTierPool::init: integer overflow in topk_weights_bytes calculation");
        }
        h_topk_weights_pin_.allocate(topk_weights_bytes, true);
        for (int b = 0; b < 2; ++b) {
            h_work_tk_pin_[b].allocate(work_tk_bytes, true);
            h_work_slot_pin_[b].allocate(work_tk_bytes, true);
            h_grp_meta_pin_[b].allocate(work_elems * sizeof(int4), true);
            h_slot_for_k_pin_[b].allocate(slot_for_k_bytes, true);
            Q4_TIER_CUDA_CHECK(cudaEventCreateWithFlags(&work_h2d_done_[b], cudaEventDisableTiming));
            work_in_flight_[b] = false;
        }
        next_work_buf_ = 0;

        // SPEC-20B: Zero-sync mapped pinned host handoff for T==1 decode routing
        bool allow_zero_sync = (K_ <= 8);
        if (const char* nzs = std::getenv("WARPGRID_Q4_NO_ZEROSYNC")) {
            if (std::atoi(nzs) != 0) allow_zero_sync = false;
        }
        if (allow_zero_sync) {
            int cur_dev = 0;
            int can_map = 0;
            if (cudaGetDevice(&cur_dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, cur_dev) == cudaSuccess &&
                can_map != 0) {
                const size_t handoff_bytes = sizeof(Qwen4T1HandoffHeader) + static_cast<size_t>(D_) * sizeof(uint16_t);
                void* h_raw = nullptr;
                void* d_raw = nullptr;
                if (cudaHostAlloc(&h_raw, handoff_bytes, cudaHostAllocMapped) == cudaSuccess) {
                    std::memset(h_raw, 0, handoff_bytes);
                    if (cudaHostGetDevicePointer(&d_raw, h_raw, 0) == cudaSuccess) {
                        uint32_t* d_seq = nullptr;
                        if (cudaMalloc(&d_seq, sizeof(uint32_t)) == cudaSuccess &&
                            cudaMemset(d_seq, 0, sizeof(uint32_t)) == cudaSuccess) {
                            h_handoff_raw_ = h_raw;
                            d_handoff_raw_ = d_raw;
                            h_handoff_hdr_ = reinterpret_cast<Qwen4T1HandoffHeader*>(h_raw);
                            d_handoff_hdr_ = reinterpret_cast<Qwen4T1HandoffHeader*>(d_raw);
                            h_handoff_x_ = reinterpret_cast<uint16_t*>(
                                static_cast<uint8_t*>(h_raw) + sizeof(Qwen4T1HandoffHeader));
                            d_handoff_x_ = reinterpret_cast<uint16_t*>(
                                static_cast<uint8_t*>(d_raw) + sizeof(Qwen4T1HandoffHeader));
                            d_handoff_gpu_seq_ = d_seq;
                            expected_handoff_seq_ = 0;
                            zero_sync_handoff_ = true;
                        } else {
                            if (d_seq) cudaFree(d_seq);
                            cudaFreeHost(h_raw);
                        }
                    } else {
                        cudaFreeHost(h_raw);
                    }
                }
            }
        }

        // SPEC-14C: Dynamic prefill soft-pin budget (<= 6 layers, leaving >= 2*wave_cap working slots)
        // and decode TinyLFU/LFU bypass ring (>= 2*K slots when pool >= 64 slots)
        int init_wave_cap = std::max(1, std::min(num_vram_slots_ / 2, 64));
        int working_reserve = std::max(2 * init_wave_cap, 128);
        int avail_for_pin = (num_vram_slots_ > working_reserve) ? (num_vram_slots_ - working_reserve) : 0;
        max_soft_pin_layers_ = std::min(6, ink::expert_slot_count(avail_for_pin, std::max(1, num_experts_), num_layers_));
        has_active_soft_pins_ = false;

        int desired_bypass = std::max(2 * K_, 32);
        decode_bypass_count_ = (num_vram_slots_ >= std::max(64, desired_bypass * 2)) ? desired_bypass : 0;
        decode_bypass_cursor_ = 0;
        decode_decay_counter_ = 0;
        expert_freq_.assign(total_experts_, 0u);
        telemetry_.soft_pin_layers = max_soft_pin_layers_;
        telemetry_.decode_bypass_slots = decode_bypass_count_;

        // Lookup maps initialized to -1 (absent)
        vram_map_.assign(total_experts_, -1);
        ram_map_.assign(total_experts_, -1);

        // Preload all experts into Tier-2 RAM if requested and budget permits
        if (preload_all_ram && num_ram_slots_ >= total_experts_) {
            for (int start = 0; start < total_experts_; start += 64) {
                int end = std::min(total_experts_, start + 64);
                std::vector<std::pair<int, int>> batch_experts;
                std::vector<int> target_ram_slots;
                for (int idx = start; idx < end; ++idx) {
                    int l = idx / num_experts_;
                    int e = idx % num_experts_;
                    batch_experts.push_back({l, e});
                    target_ram_slots.push_back(idx);
                }
                batch_fetch_experts_to_ram(batch_experts, target_ram_slots, false);
            }
#ifdef __linux__
            // Drop duplicate OS page cache for preloaded MoE shards so cgroup memory
            // accounting (anon + file) does not double-count the 12+ GiB expert pool.
            std::vector<int> seen_fds;
            for (const auto& info : disk_info_) {
                if (info.fd >= 0 && std::find(seen_fds.begin(), seen_fds.end(), info.fd) == seen_fds.end()) {
                    seen_fds.push_back(info.fd);
                    (void)::posix_fadvise(info.fd, 0, 0, POSIX_FADV_DONTNEED);
                }
            }
#endif
        }
    }

    void ensure_moe_tc_scratch() {
        if (d_moe_tc_w_ != nullptr) return;
        size_t w_elems = std::max<size_t>(
            static_cast<size_t>(2) * static_cast<size_t>(inter_) * static_cast<size_t>(D_),
            static_cast<size_t>(D_) * static_cast<size_t>(inter_));
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_moe_tc_w_, w_elems * 2ULL));
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_moe_tc_x_, static_cast<size_t>(kMaxTcTileM) * static_cast<size_t>(D_) * 2ULL));
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_moe_tc_gu_f32_, static_cast<size_t>(kMaxTcTileM) * 2ULL * static_cast<size_t>(inter_) * sizeof(float)));
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_moe_tc_act_, static_cast<size_t>(kMaxTcTileM) * static_cast<size_t>(inter_) * 2ULL));
        Q4_TIER_CUDA_CHECK(cudaMalloc(&d_moe_tc_down_f32_, static_cast<size_t>(kMaxTcTileM) * static_cast<size_t>(D_) * sizeof(float)));
    }

    void set_moe_tc_config(MoeTcDtype dtype, int thresh = 8) {
        std::lock_guard<std::mutex> lk(exec_mu_);
        moe_tc_dtype_ = dtype;
        moe_tc_thresh_ = std::max(1, thresh);
        if (moe_tc_dtype_ != MoeTcDtype::OFF && D_ > 0 && inter_ > 0) {
            ensure_moe_tc_scratch();
        }
    }

    MoeTcDtype moe_tc_dtype() const noexcept { return moe_tc_dtype_; }
    int moe_tc_thresh() const noexcept { return moe_tc_thresh_; }

    void execute_layer(
        int layer,
        const __nv_bfloat16* d_x,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        __nv_bfloat16* d_act_buf,
        __nv_bfloat16* d_out,
        int T,
        cudaStream_t stream,
        const float* h_lookahead_hidden = nullptr,
        const float* h_next_router_w = nullptr,
        cublasHandle_t cublas = nullptr,
        bool handoff_pre_exported = false) {
        std::lock_guard<std::mutex> lk(exec_mu_);
        drain_pending_prefetch(false);
        if (T <= 0) return;
        if (T > max_T_) {
            throw std::invalid_argument("Qwen4MoeTierPool::execute_layer: T (" + std::to_string(T) +
                                        ") exceeds max_T_ (" + std::to_string(max_T_) + ")");
        }
        ++step_;

        const size_t topk_count = static_cast<size_t>(T) * static_cast<size_t>(K_);
        const bool use_cpu_miss_t1 = (T == 1 && K_ == 8 && hybrid_cpu_miss_ && cpu_miss_exec_ != nullptr);
        const bool use_cpu_miss_verify = (T >= 2 && T <= kMaxHybridVerifyT && K_ == 8 &&
                                          hybrid_cpu_miss_ && cpu_miss_exec_ != nullptr &&
                                          verify_cpu_miss_cap_ > 0);
        const int32_t* topk_ids = nullptr;
        const float* topk_w_t1 = nullptr;
        const uint16_t* h_x_u16_t1 = nullptr;

        // Step 1: Retrieve topk_ids (+ optional weights & x) on host.
        // SPEC-20B: Zero-sync mapped pinned handoff for T==1 (zero cudaMemcpyAsync, zero cudaEventRecord/Sync).
        if (T == 1 && zero_sync_handoff_) {
            if (!handoff_pre_exported) {
                launch_qwen4_export_t1_handoff(
                    d_topk_ids,
                    use_cpu_miss_t1 ? d_topk_weights : nullptr,
                    use_cpu_miss_t1 ? d_x : nullptr,
                    d_handoff_hdr_,
                    use_cpu_miss_t1 ? d_handoff_x_ : nullptr,
                    d_handoff_gpu_seq_,
                    K_, D_, stream);
            }
            const uint32_t target_seq = ++expected_handoff_seq_;
            bool flushed_stream = false;
            uint32_t spins = 0;
            while (__atomic_load_n(&h_handoff_hdr_->ready_seq, __ATOMIC_ACQUIRE) != target_seq) {
                ++spins;
                if (spins == 16 && !flushed_stream) {
                    cudaError_t qerr = cudaStreamQuery(stream);
                    if (qerr != cudaSuccess && qerr != cudaErrorNotReady) {
                        throw std::runtime_error(std::string("Qwen4MoeTierPool zero-sync CUDA error: ") +
                                                 cudaGetErrorString(qerr));
                    }
                    flushed_stream = true;
                } else if (spins < 4000u) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                } else {
                    std::this_thread::yield();
                    if ((spins & 0x3FFFu) == 0u) {
                        cudaError_t qerr = cudaStreamQuery(stream);
                        if (qerr == cudaSuccess) {
                            if (__atomic_load_n(&h_handoff_hdr_->ready_seq, __ATOMIC_ACQUIRE) == target_seq) {
                                break;
                            }
                            throw std::runtime_error(
                                "Qwen4MoeTierPool zero-sync handoff watchdog: stream completed without matching ready_seq");
                        } else if (qerr != cudaErrorNotReady) {
                            throw std::runtime_error(std::string("Qwen4MoeTierPool zero-sync CUDA error: ") +
                                                     cudaGetErrorString(qerr));
                        }
                    }
                }
            }
            ++telemetry_.zero_sync_handoffs;
            topk_ids = h_handoff_hdr_->topk_ids;
            topk_w_t1 = h_handoff_hdr_->topk_weights;
            h_x_u16_t1 = h_handoff_x_;
        } else {
            // Legacy pinned D2H memcpy + lightweight event sync (T > 1 or fallback when zero-sync disabled)
            Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids_pin_.data(), d_topk_ids,
                                               topk_count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            if (use_cpu_miss_t1) {
                // Piggyback 4 KiB x + 32 B topk_weights onto the exact same topk_ready_ev_ (zero extra sync)
                Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(h_x_t1_pin_.data(), d_x,
                                                   static_cast<size_t>(D_) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(h_topk_weights_pin_.data(), d_topk_weights,
                                                   static_cast<size_t>(K_) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            } else if (use_cpu_miss_verify) {
                // SPEC-19B: Piggyback [T, D] BF16 (<= 32 KiB) onto the exact same topk_ready_ev_ (zero extra sync)
                Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(h_x_t1_pin_.data(), d_x,
                                                   static_cast<size_t>(T) * static_cast<size_t>(D_) * sizeof(uint16_t),
                                                   cudaMemcpyDeviceToHost, stream));
            }
            Q4_TIER_CUDA_CHECK(cudaEventRecord(topk_ready_ev_, stream));
            Q4_TIER_CUDA_CHECK(cudaEventSynchronize(topk_ready_ev_));
            topk_ids = reinterpret_cast<const int32_t*>(h_topk_ids_pin_.data());
            topk_w_t1 = reinterpret_cast<const float*>(h_topk_weights_pin_.data());
            h_x_u16_t1 = reinterpret_cast<const uint16_t*>(h_x_t1_pin_.data());
        }

        // -------------------------------------------------------------------
        // Fast path: Decode (T == 1)
        // -------------------------------------------------------------------
        if (T == 1) {
            ++telemetry_.decode_steps;

            // SPEC-14C (Codex M2): Release all prefill soft-pin flags once on flush-free transition
            // to decode while preserving vram_map_, resident experts, and TinyLFU frequencies.
            if (has_active_soft_pins_) {
                for (auto& s : vram_slots_) s.soft_pinned = false;
                has_active_soft_pins_ = false;
            }

            // Collect unique experts for this step
            std::vector<int> unique_experts;
            unique_experts.reserve(K_);
            for (int k = 0; k < K_; ++k) {
                int e = topk_ids[k];
                if (e >= 0 && e < num_experts_) {
                    if (std::find(unique_experts.begin(), unique_experts.end(), e) == unique_experts.end()) {
                        unique_experts.push_back(e);
                    }
                }
            }

            // RAII guard for pinned slots in decode (zero pin_count leak on exception)
            struct DecodePinGuard {
                std::vector<VramSlotMeta>& vslots;
                std::vector<RamSlotMeta>& rslots;
                std::vector<int> ram;
                std::vector<int> vram;
                void release_all() noexcept {
                    for (int vs : vram) vslots[vs].pin_count--;
                    for (int rs : ram) rslots[rs].pin_count--;
                    vram.clear();
                    ram.clear();
                }
                ~DecodePinGuard() { release_all(); }
            } dec_pins{vram_slots_, ram_slots_};
            auto& pinned_ram_slots = dec_pins.ram;
            auto& pinned_vram_slots = dec_pins.vram;
            pinned_ram_slots.reserve(unique_experts.size());
            pinned_vram_slots.reserve(unique_experts.size());

            // Check VRAM and RAM hits vs misses; pin RAM hits before allocating RAM misses
            std::vector<std::pair<int, int>> missing_ram;
            std::vector<int> ram_targets;
            for (int e : unique_experts) {
                int e_id = layer * num_experts_ + e;
                if (vram_map_[e_id] >= 0) {
                    ++telemetry_.vram_hits;
                    int vs = vram_map_[e_id];
                    vram_belady_.clear_demoted(layer, e);
                    vram_slots_[vs].last_use_step = step_;
                    vram_slots_[vs].pin_count++;
                    pinned_vram_slots.push_back(vs);
                } else if (ram_map_[e_id] >= 0) {
                    ++telemetry_.ram_hits;
                    int rs = ram_map_[e_id];
                    if (ram_slots_[rs].was_prefetched && !ram_slots_[rs].prefetch_used) {
                        ram_slots_[rs].prefetch_used = true;
                        telemetry_.prefetch_useful_bytes += layout_.slot_stride;
                        governor_.record_useful(layout_.slot_stride);
                    }
                    ram_slots_[rs].last_use_step = step_;
                    ram_slots_[rs].pin_count++;
                    pinned_ram_slots.push_back(rs);
                } else {
                    ++telemetry_.nvme_reads;
                }
            }

            // Batch fetch RAM misses into Tier-2 RAM
            for (int e : unique_experts) {
                int e_id = layer * num_experts_ + e;
                if (vram_map_[e_id] < 0 && ram_map_[e_id] < 0) {
                    int victim = ram_belady_.select_victim(
                        num_ram_slots_, true /* is_demand */, step_,
                        [&](int s) noexcept { return ram_slots_[s].owner >= 0; },
                        [&](int s) noexcept { return std::make_pair(ram_slots_[s].layer, ram_slots_[s].expert); },
                        [&](int s) noexcept { return ram_slots_[s].last_use_step; },
                        [&](int s) noexcept { return ram_slots_[s].pin_count > 0; });
                    if (victim < 0) {
                        throw std::runtime_error("Qwen4MoeTierPool: RAM pool exhausted / all pinned!");
                    }
                    if (ram_slots_[victim].owner >= 0) {
                        int old_id = ram_slots_[victim].owner;
                        if (ram_slots_[victim].was_prefetched && !ram_slots_[victim].prefetch_used) {
                            telemetry_.prefetch_wasted_bytes += layout_.slot_stride;
                            governor_.record_wasted(layout_.slot_stride);
                        }
                        ram_map_[old_id] = -1;
                        clear_ram_slot_meta(victim);
                    }
                    ram_slots_[victim].pin_count++;
                    pinned_ram_slots.push_back(victim);
                    missing_ram.push_back({layer, e});
                    ram_targets.push_back(victim);
                }
            }
            if (!missing_ram.empty()) {
                batch_fetch_experts_to_ram(missing_ram, ram_targets, false);
            }

            // SPEC-14C: Flush-free transition to TinyLFU/LFU with periodic decay + bypass ring (>= 2K)
            if (++decode_decay_counter_ >= kFreqDecayInterval) {
                decode_decay_counter_ = 0;
                for (uint32_t& f : expert_freq_) f >>= 1;
            }
            for (int e : unique_experts) {
                int e_id = layer * num_experts_ + e;
                if (expert_freq_[e_id] < 0xFFFFFFFCu) expert_freq_[e_id] += 2u;
            }

            // Promote VRAM misses into Tier-1 VRAM via async h2d_stream_ (zero host sync on compute_done)
            const int main_slots = num_vram_slots_ - decode_bypass_count_;
            // SPEC-20B: With the ~0.098 ms/expert fused AVX2 Q3 kernel, routing 1..t1_cpu_miss_max_
            // (default 3) RAM-resident misses to CPU in parallel with GPU VRAM hits avoids 0.15-0.45 ms
            // serial PCIe H2D stalls while still promoting hot experts asynchronously on h2d_stream_.
            // Also eliminates the O(num_vram_slots) coldest-slot scan previously run on every layer!
            int layer_ram_misses = 0;
            if (use_cpu_miss_t1 && t1_cpu_miss_max_ > 0) {
                for (int e : unique_experts) {
                    int e_id = layer * num_experts_ + e;
                    if (vram_map_[e_id] < 0 && ram_map_[e_id] >= 0) {
                        ++layer_ram_misses;
                    }
                }
            }
            const bool dispatch_cpu_miss = use_cpu_miss_t1 &&
                layer_ram_misses >= 1 && layer_ram_misses <= t1_cpu_miss_max_;
            if (dispatch_cpu_miss) {
                // Ensure any previous layer's async promotion on h2d_stream_ is visible to GPU stream
                if (pending_promo_h2d_) {
                    Q4_TIER_CUDA_CHECK(cudaStreamWaitEvent(stream, decode_h2d_done_, 0));
                    pending_promo_h2d_ = false;
                }

                // Partition K=8 routed experts: VRAM hits run on GPU, RAM misses run in parallel on CPU!
                const float* topk_w = topk_w_t1;
                Qwen4SlotIdsK8 slot_ids{};
                Qwen4CpuMissExecutor::ExpertTask cpu_tasks[8];
                int n_cpu = 0;
                bool any_vram_hit = false;
                for (int k = 0; k < 8; ++k) {
                    int e = topk_ids[k];
                    int vs = -1;
                    if (e >= 0 && e < num_experts_) {
                        int e_id = layer * num_experts_ + e;
                        vs = vram_map_[e_id];
                        if (vs < 0) {
                            int rs = ram_map_[e_id];
                            if (rs >= 0) {
                                cpu_tasks[n_cpu].base = h_ram_pool_ + static_cast<size_t>(rs) * layout_.slot_stride;
                                cpu_tasks[n_cpu].weight = topk_w[k];
                                ++n_cpu;
                            }
                        } else {
                            any_vram_hit = true;
                        }
                    }
                    slot_ids.s[k] = vs;
                }

                // 1) Launch GPU VRAM-hit experts IMMEDIATELY (non-blocking, zero PCIe wait!)
                //    When n_cpu > 0, write GPU partial sum in FP32 so GPU+CPU merge has a single BF16 rounding.
                if (any_vram_hit) {
                    launch_qwen4_moe_q3_gate_up_slot_t1_val(d_x, slot_ids, d_vram_slot_ptrs_, layout_, d_act_buf, D_, inter_, stream);
                    launch_qwen4_moe_q3_down_slot_t1_val(d_act_buf, slot_ids, d_topk_weights, d_vram_slot_ptrs_, layout_,
                                                         d_out, D_, inter_, stream,
                                                         (n_cpu > 0) ? d_gpu_out_f32_ : nullptr);
                } else if (n_cpu > 0) {
                    Q4_TIER_CUDA_CHECK(cudaMemsetAsync(d_gpu_out_f32_, 0, sizeof(float) * static_cast<size_t>(D_), stream));
                } else {
                    Q4_TIER_CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(__nv_bfloat16) * static_cast<size_t>(D_), stream));
                }

                // 2) IN PARALLEL ON CPU: compute all RAM-miss experts directly in Host Tier-2 RAM
                //    Uses 2-buffer ping-pong so CPU never stalls on the previous layer's GPU H2D!
                if (n_cpu > 0) {
                    telemetry_.cpu_miss_experts += static_cast<uint64_t>(n_cpu);
                    int cb = next_cpu_out_buf_;
                    next_cpu_out_buf_ ^= 1;
                    if (cpu_out_h2d_in_flight_[cb]) {
                        Q4_TIER_CUDA_CHECK(cudaEventSynchronize(cpu_out_h2d_done_[cb]));
                        cpu_out_h2d_in_flight_[cb] = false;
                    }
                    float* h_cpu_out = reinterpret_cast<float*>(h_cpu_out_pin_[cb].data());
                    const uint16_t* h_x_u16 = h_x_u16_t1;
                    cpu_miss_exec_->execute_t1(h_x_u16, cpu_tasks, n_cpu, layout_, D_, inter_, h_cpu_out);

                    // Upload 8 KiB FP32 partial result & merge with GPU FP32 partial sum (single BF16 rounding)
                    Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_cpu_out_f32_, h_cpu_out,
                                                       sizeof(float) * static_cast<size_t>(D_), cudaMemcpyHostToDevice, stream));
                    Q4_TIER_CUDA_CHECK(cudaEventRecord(cpu_out_h2d_done_[cb], stream));
                    cpu_out_h2d_in_flight_[cb] = true;
                    launch_qwen4_add_f32_to_bf16(d_out, d_cpu_out_f32_, D_, stream, d_gpu_out_f32_);

                    // 3) Background async promotion ONLY for genuinely hot experts (zero stall on current token,
                    //    zero cold-expert PCIe waste, zero bypass-ring thrashing!)
                    bool any_bg_promo = false;
                    for (int e : unique_experts) {
                        int e_id = layer * num_experts_ + e;
                        if (vram_map_[e_id] >= 0) continue;
                        int rs = ram_map_[e_id];
                        if (rs < 0) continue;
                        bool victim_was_demoted = false;
                        int victim = vram_belady_.select_victim(
                            main_slots, true /* is_demand */, step_,
                            [&](int s) noexcept { return vram_slots_[s].owner >= 0; },
                            [&](int s) noexcept { return std::make_pair(vram_slots_[s].layer, vram_slots_[s].expert); },
                            [&](int s) noexcept {
                                if (vram_slots_[s].owner < 0) return 0ULL;
                                int sid = vram_slots_[s].owner;
                                uint64_t f = static_cast<uint64_t>(expert_freq_[sid]);
                                return (f << 32) | (vram_slots_[s].last_use_step & 0xFFFFFFFFULL);
                            },
                            [&](int s) noexcept { return vram_slots_[s].pin_count > 0; },
                            &victim_was_demoted);
                        if (victim < 0) continue;
                        // Admit only if slot is empty, victim was demoted, or candidate freq >= victim freq
                        bool admit = (vram_slots_[victim].owner < 0) || victim_was_demoted;
                        if (!admit) {
                            int vic_id = vram_slots_[victim].owner;
                            admit = (expert_freq_[e_id] >= expert_freq_[vic_id]);
                        }
                        if (!admit) continue;
                        if (vram_slots_[victim].event_recorded) {
                            Q4_TIER_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, vram_slots_[victim].compute_done, 0));
                            vram_slots_[victim].event_recorded = false;
                        }
                        if (vram_slots_[victim].owner >= 0) {
                            vram_map_[vram_slots_[victim].owner] = -1;
                        }
                        ink::replace_expert_slot(
                            vram_slots_[victim].owner, e_id,
                            [&] {
                                stage_ram_to_vram_async(rs, victim, h2d_stream_);
                            },
                            [&] {
                                clear_vram_slot_meta(victim);
                                vram_map_[e_id] = -1;
                            });
                        any_bg_promo = true;
                        vram_slots_[victim].layer = layer;
                        vram_slots_[victim].expert = e;
                        vram_slots_[victim].generation++;
                        vram_slots_[victim].last_use_step = step_;
                        vram_slots_[victim].soft_pinned = false;
                        vram_map_[e_id] = victim;
                    }
                    if (any_bg_promo) {
                        Q4_TIER_CUDA_CHECK(cudaEventRecord(decode_h2d_done_, h2d_stream_));
                        pending_promo_h2d_ = true;
                    }
                }
            } else {
            bool any_decode_h2d = false;
            if (pending_promo_h2d_) {
                Q4_TIER_CUDA_CHECK(cudaStreamWaitEvent(stream, decode_h2d_done_, 0));
                pending_promo_h2d_ = false;
            }
            for (int e : unique_experts) {
                int e_id = layer * num_experts_ + e;
                if (vram_map_[e_id] < 0) {
                    bool victim_was_demoted = false;
                    int victim = vram_belady_.select_victim(
                        main_slots, true /* is_demand */, step_,
                        [&](int s) noexcept { return vram_slots_[s].owner >= 0; },
                        [&](int s) noexcept { return std::make_pair(vram_slots_[s].layer, vram_slots_[s].expert); },
                        [&](int s) noexcept {
                            if (vram_slots_[s].owner < 0) return 0ULL;
                            int sid = vram_slots_[s].owner;
                            uint64_t f = static_cast<uint64_t>(expert_freq_[sid]);
                            return (f << 32) | (vram_slots_[s].last_use_step & 0xFFFFFFFFULL);
                        },
                        [&](int s) noexcept { return vram_slots_[s].pin_count > 0; },
                        &victim_was_demoted);

                    // TinyLFU admission gate: if candidate is colder than coldest main slot, use bypass ring.
                    // SPEC-16B: never protect a demoted wrong-prefetch victim with TinyLFU bypass (fixes M1)!
                    if (decode_bypass_count_ > 0 && victim >= 0 && vram_slots_[victim].owner >= 0 &&
                        !victim_was_demoted) {
                        int vic_id = vram_slots_[victim].owner;
                        if (expert_freq_[e_id] < expert_freq_[vic_id]) {
                            int bypass_off = ink::expert_victim(
                                decode_bypass_count_,
                                [&](int tries) noexcept {
                                    int cand = main_slots + ((decode_bypass_cursor_ + tries) % decode_bypass_count_);
                                    return vram_slots_[cand].pin_count == 0;
                                },
                                [](int) noexcept { return false; },
                                [](int) noexcept { return 0; },
                                [](int) noexcept { return 0; });
                            if (bypass_off >= 0) {
                                int cand = main_slots + ((decode_bypass_cursor_ + bypass_off) % decode_bypass_count_);
                                decode_bypass_cursor_ = (decode_bypass_cursor_ + bypass_off + 1) % decode_bypass_count_;
                                victim = cand;
                                ++telemetry_.bypass_inserts;
                            }
                        }
                    }

                    if (victim < 0) {
                        victim = vram_belady_.select_victim(
                            num_vram_slots_, true /* is_demand */, step_,
                            [&](int s) noexcept { return vram_slots_[s].owner >= 0; },
                            [&](int s) noexcept { return std::make_pair(vram_slots_[s].layer, vram_slots_[s].expert); },
                            [&](int s) noexcept { return vram_slots_[s].last_use_step; },
                            [&](int s) noexcept { return vram_slots_[s].pin_count > 0; });
                    }
                    if (victim < 0) {
                        throw std::runtime_error("Qwen4MoeTierPool: VRAM pool exhausted / all pinned!");
                    }
                    if (vram_slots_[victim].event_recorded) {
                        Q4_TIER_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, vram_slots_[victim].compute_done, 0));
                        vram_slots_[victim].event_recorded = false;
                    }
                    if (vram_slots_[victim].owner >= 0) {
                        vram_map_[vram_slots_[victim].owner] = -1;
                    }
                    int rs = ram_map_[e_id];
                    ink::replace_expert_slot(
                        vram_slots_[victim].owner, e_id,
                        [&] {
                            stage_ram_to_vram_async(rs, victim, h2d_stream_);
                        },
                        [&] {
                            clear_vram_slot_meta(victim);
                            vram_map_[e_id] = -1;
                        });
                    any_decode_h2d = true;
                    vram_slots_[victim].layer = layer;
                    vram_slots_[victim].expert = e;
                    vram_slots_[victim].generation++;
                    vram_slots_[victim].last_use_step = step_;
                    vram_slots_[victim].soft_pinned = false;
                    vram_slots_[victim].pin_count++;
                    pinned_vram_slots.push_back(victim);
                    vram_map_[e_id] = victim;
                }
            }

            if (any_decode_h2d) {
                Q4_TIER_CUDA_CHECK(cudaEventRecord(decode_h2d_done_, h2d_stream_));
                Q4_TIER_CUDA_CHECK(cudaStreamWaitEvent(stream, decode_h2d_done_, 0));
            }

            // SPEC-14C: Pass K=8 slot IDs directly by value (eliminates 3 H2D metadata copies/layer)
            if (K_ == 8) {
                Qwen4SlotIdsK8 slot_ids{};
                for (int k = 0; k < 8; ++k) {
                    int e = topk_ids[k];
                    slot_ids.s[k] = (e >= 0 && e < num_experts_) ? vram_map_[layer * num_experts_ + e] : -1;
                }
                launch_qwen4_moe_q3_gate_up_slot_t1_val(d_x, slot_ids, d_vram_slot_ptrs_, layout_, d_act_buf, D_, inter_, stream);
                launch_qwen4_moe_q3_down_slot_t1_val(d_act_buf, slot_ids, d_topk_weights, d_vram_slot_ptrs_, layout_, d_out, D_, inter_, stream);
            } else {
                // Fallback for K != 8: double-buffered worklist H2D upload
                int wb = next_work_buf_;
                next_work_buf_ ^= 1;
                if (work_in_flight_[wb]) {
                    Q4_TIER_CUDA_CHECK(cudaEventSynchronize(work_h2d_done_[wb]));
                    work_in_flight_[wb] = false;
                }
                int32_t* h_work_tk = reinterpret_cast<int32_t*>(h_work_tk_pin_[wb].data());
                int32_t* h_work_slot = reinterpret_cast<int32_t*>(h_work_slot_pin_[wb].data());
                int32_t* h_slot_for_k = reinterpret_cast<int32_t*>(h_slot_for_k_pin_[wb].data());

                for (int k = 0; k < K_; ++k) {
                    int e = topk_ids[k];
                    int vs = -1;
                    if (e >= 0 && e < num_experts_) {
                        vs = vram_map_[layer * num_experts_ + e];
                    }
                    h_work_tk[k] = k;
                    h_work_slot[k] = vs;
                    h_slot_for_k[k] = vs;
                }

                Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_work_tk_[wb], h_work_tk, K_ * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_work_slot_[wb], h_work_slot, K_ * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_slot_for_k_, h_slot_for_k, K_ * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                Q4_TIER_CUDA_CHECK(cudaEventRecord(work_h2d_done_[wb], stream));
                work_in_flight_[wb] = true;

                launch_qwen4_moe_q3_gate_up_slot(d_x, d_work_tk_[wb], d_work_slot_[wb], K_, d_vram_slot_ptrs_, layout_, d_act_buf, D_, inter_, K_, stream);
                launch_qwen4_moe_q3_down_slot_t1(d_act_buf, d_slot_for_k_, d_topk_weights, d_vram_slot_ptrs_, layout_, d_out, D_, inter_, K_, stream);
            }
            } // end if (dispatch_cpu_miss) else

            // Record compute_done event on each active VRAM slot and unpin exact pinned sets
            for (int vs : pinned_vram_slots) {
                Q4_TIER_CUDA_CHECK(cudaEventRecord(vram_slots_[vs].compute_done, stream));
                vram_slots_[vs].event_recorded = true;
            }
            dec_pins.release_all();

            // Asynchronous prefetch lookahead for layer L+1 via ink::ExpertReadQueue<1>
            if (prefetch_depth_ > 0 && h_lookahead_hidden && h_next_router_w && layer + 1 < num_layers_ && num_ram_slots_ < total_experts_) {
                governor_.on_step();
                int depth = governor_.effective_depth();
                if (depth > 0) {
                    std::vector<int32_t> pred_ids(depth);
                    ink::tier::ResidualRouterLookahead::predict_topk(
                        h_lookahead_hidden, h_next_router_w, num_experts_, D_, depth, pred_ids.data());
                    pending_prefetch_.clear();

                    for (int p = 0; p < depth; ++p) {
                        int pe = pred_ids[p];
                        int next_id = (layer + 1) * num_experts_ + pe;
                        if (ram_map_[next_id] >= 0) {
                            ram_belady_.pin_lookahead(layer + 1, pe, step_ + 1, step_, 2);
                        } else {
                            int victim = ram_belady_.select_victim(
                                num_ram_slots_, false /* is_demand = false */, step_,
                                [&](int s) noexcept { return ram_slots_[s].owner >= 0; },
                                [&](int s) noexcept { return std::make_pair(ram_slots_[s].layer, ram_slots_[s].expert); },
                                [&](int s) noexcept { return ram_slots_[s].last_use_step; },
                                [&](int s) noexcept { return ram_slots_[s].pin_count > 0; });
                            if (victim >= 0) {
                                ram_belady_.pin_lookahead(layer + 1, pe, step_ + 1, step_, 2);
                                if (ram_slots_[victim].owner >= 0) {
                                    int old_id = ram_slots_[victim].owner;
                                    if (ram_slots_[victim].was_prefetched && !ram_slots_[victim].prefetch_used) {
                                        telemetry_.prefetch_wasted_bytes += layout_.slot_stride;
                                        governor_.record_wasted(layout_.slot_stride);
                                    }
                                    ram_map_[old_id] = -1;
                                }
                                clear_ram_slot_meta(victim);
                                ram_slots_[victim].pin_count++;
                                pending_prefetch_.push_back(PendingPrefetchItem{layer + 1, pe, victim, false});
                            }
                        }
                    }
                    if (!pending_prefetch_.empty()) {
                        prefetch_cancel_.store(false, std::memory_order_release);
                        prefetch_queue_.submit(0, [this]() {
                            size_t count = pending_prefetch_.size();
                            size_t total_contig_bytes = 0;
                            std::vector<size_t> scratch_offs(count, 0);
                            std::vector<size_t> contig_indices;
                            contig_indices.reserve(count);
                            for (size_t i = 0; i < count; ++i) {
                                int e_id = pending_prefetch_[i].layer * num_experts_ + pending_prefetch_[i].expert;
                                const auto& info = disk_info_[e_id];
                                if (info.contiguous_on_disk) {
                                    scratch_offs[i] = total_contig_bytes;
                                    total_contig_bytes += info.total_bytes;
                                    contig_indices.push_back(i);
                                }
                            }
                            if (total_contig_bytes > prefetch_raw_scratch_.size()) {
                                prefetch_raw_scratch_.resize(total_contig_bytes);
                            }
                            auto transport = prefetch_reader_.batch_transport(&prefetch_cancel_);
                            for (size_t base = 0; base < contig_indices.size(); base += 64) {
                                const size_t n = std::min<size_t>(64, contig_indices.size() - base);
                                const size_t chunk_off = scratch_offs[contig_indices[base]];
                                const size_t last_idx = contig_indices[base + n - 1];
                                const int last_eid = pending_prefetch_[last_idx].layer * num_experts_ + pending_prefetch_[last_idx].expert;
                                const size_t chunk_cap = (scratch_offs[last_idx] - chunk_off) + disk_info_[last_eid].total_bytes;
                                ink::ExpertReadBatch<64> batch(prefetch_raw_scratch_.data() + chunk_off, chunk_cap);
                                for (size_t j = 0; j < n; ++j) {
                                    const size_t idx = contig_indices[base + j];
                                    const int e_id = pending_prefetch_[idx].layer * num_experts_ + pending_prefetch_[idx].expert;
                                    const auto& info = disk_info_[e_id];
                                    batch.file(info.fd, info.file_off, scratch_offs[idx] - chunk_off, info.total_bytes);
                                }
                                (void)batch.execute_batched(transport);
                            }
                            for (size_t i = 0; i < count; ++i) {
                                auto& item = pending_prefetch_[i];
                                const int e_id = item.layer * num_experts_ + item.expert;
                                const auto& info = disk_info_[e_id];
                                uint8_t* dst_slot = h_ram_pool_ + static_cast<size_t>(item.ram_slot) * layout_.slot_stride;
                                if (info.contiguous_on_disk) {
                                    unpack_expert_to_slot(prefetch_raw_scratch_.data() + scratch_offs[i], dst_slot, info);
                                } else {
                                    read_expert_into_slot(info, dst_slot, prefetch_reader_, prefetch_raw_scratch_, &prefetch_cancel_);
                                }
                                item.ok = true;
                            }
                        });
                        prefetch_in_flight_ = true;
                    }
                } else if (governor_.cooldown_remaining() > 0) {
                    ++telemetry_.governor_throttles;
                }
            }
            return;
        }

        // -------------------------------------------------------------------
        // Wave-Pinned Prefill / Speculative Verify path (T > 1, Rule 4: zero thrashing / zero UAF)
        // -------------------------------------------------------------------
        if (pending_promo_h2d_) {
            Q4_TIER_CUDA_CHECK(cudaStreamWaitEvent(stream, decode_h2d_done_, 0));
            pending_promo_h2d_ = false;
        }
        std::vector<std::vector<int32_t>> expert_to_tk(num_experts_);
        bool had_invalid_route = false;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K_; ++k) {
                int32_t e = topk_ids[t * K_ + k];
                if (e >= 0 && e < num_experts_) {
                    expert_to_tk[e].push_back(t * K_ + k);
                } else {
                    had_invalid_route = true;
                }
            }
        }

        if (had_invalid_route) {
            Q4_TIER_CUDA_CHECK(cudaMemsetAsync(d_down_tk_f32_, 0,
                                               topk_count * static_cast<size_t>(D_) * sizeof(float), stream));
        }

        std::vector<int> active_experts;
        active_experts.reserve(num_experts_);
        for (int e = 0; e < num_experts_; ++e) {
            if (!expert_to_tk[e].empty()) {
                active_experts.push_back(e);
                // SPEC-14C: Seed global frequency histogram from real prefill chunks (T >= 16) for decode TinyLFU.
                // Skip when T < 16 so speculative verify does not double-increment TinyLFU below.
                if (T >= 16) {
                    int e_id = layer * num_experts_ + e;
                    uint32_t add = std::min<uint32_t>(3u, static_cast<uint32_t>(expert_to_tk[e].size()));
                    if (expert_freq_[e_id] < 6u) {
                        expert_freq_[e_id] = std::min<uint32_t>(6u, expert_freq_[e_id] + add);
                    }
                }
            }
        }

        // Only engage multi-chunk prefill soft-pin for real prefill chunks (T >= 16), not small speculative verify/batched decode!
        // SPEC-17B: When transitioning from prefill (T >= 16) into speculative verify (2 <= T < 16),
        // release all prefill soft-pin flags immediately so layers 0..3 do NOT lock ~1024 VRAM slots!
        const bool is_spec_verify = (T < 16);
        if (is_spec_verify && has_active_soft_pins_) {
            for (auto& s : vram_slots_) s.soft_pinned = false;
            has_active_soft_pins_ = false;
        }
        if (is_spec_verify) {
            if (++decode_decay_counter_ >= kFreqDecayInterval) {
                decode_decay_counter_ = 0;
                for (uint32_t& f : expert_freq_) f >>= 1;
            }
            for (int e : active_experts) {
                int e_id = layer * num_experts_ + e;
                if (expert_freq_[e_id] < 0xFFFFFFFCu) expert_freq_[e_id] += 2u;
            }
        }

        // SPEC-19B: In speculative verify (2 <= T <= 8), partition active_experts into:
        //   1) VRAM hits -> Wave 0 (immediate GPU execution, zero PCIe wait)
        //   2) RAM-resident M==1 misses (up to verify_cpu_miss_cap_, coldest first) -> parallel AVX2 CPU workers
        //   3) Remaining GPU misses (M>=2, NVMe misses, overflow) -> Wave 1 async H2D + GPU execution
        struct CpuRamPinGuard {
            std::vector<RamSlotMeta>& rslots;
            std::vector<int> ram;
            void release_all() noexcept {
                for (int rs : ram) rslots[rs].pin_count--;
                ram.clear();
            }
            ~CpuRamPinGuard() { release_all(); }
        } cpu_ram_pins{ram_slots_};

        std::vector<Qwen4CpuMissExecutor::BatchM1Task> cpu_tasks;
        std::vector<int32_t> cpu_tk_ids;
        std::vector<int> gpu_experts;
        std::vector<std::pair<size_t, size_t>> gpu_wave_ranges;

        if (use_cpu_miss_verify) {
            std::vector<int> vram_hits;
            std::vector<int> ram_m1_cands;
            std::vector<int> gpu_misses;
            vram_hits.reserve(active_experts.size());
            ram_m1_cands.reserve(active_experts.size());
            gpu_misses.reserve(active_experts.size());

            for (int e : active_experts) {
                int e_id = layer * num_experts_ + e;
                if (vram_map_[e_id] >= 0) {
                    vram_hits.push_back(e);
                } else if (ram_map_[e_id] >= 0 && expert_to_tk[e].size() == 1) {
                    ram_m1_cands.push_back(e);
                } else {
                    gpu_misses.push_back(e);
                }
            }

            int max_cpu_pins = verify_cpu_miss_cap_;
            if (num_ram_slots_ < total_experts_) {
                int ram_headroom = std::max(0, num_ram_slots_ - std::max(2, K_));
                max_cpu_pins = std::min(max_cpu_pins, ram_headroom);
            }
            if (static_cast<int>(ram_m1_cands.size()) > max_cpu_pins) {
                if (max_cpu_pins > 0) {
                    auto mid = ram_m1_cands.begin() + max_cpu_pins;
                    std::nth_element(ram_m1_cands.begin(), mid, ram_m1_cands.end(),
                                     [&](int a, int b) noexcept {
                                         uint32_t fa = expert_freq_[layer * num_experts_ + a];
                                         uint32_t fb = expert_freq_[layer * num_experts_ + b];
                                         return (fa != fb) ? (fa < fb) : (a < b);
                                     });
                    gpu_misses.insert(gpu_misses.end(), mid, ram_m1_cands.end());
                    ram_m1_cands.resize(static_cast<size_t>(max_cpu_pins));
                } else {
                    gpu_misses.insert(gpu_misses.end(), ram_m1_cands.begin(), ram_m1_cands.end());
                    ram_m1_cands.clear();
                }
            }

            // Pin every CPU-dispatched RAM slot BEFORE any GPU wave or NVMe demand fetch
            cpu_ram_pins.ram.reserve(ram_m1_cands.size());
            cpu_tasks.reserve(ram_m1_cands.size());
            cpu_tk_ids.reserve(ram_m1_cands.size());
            for (int e : ram_m1_cands) {
                int e_id = layer * num_experts_ + e;
                int rs = ram_map_[e_id];
                ++telemetry_.ram_hits;
                if (ram_slots_[rs].was_prefetched && !ram_slots_[rs].prefetch_used) {
                    ram_slots_[rs].prefetch_used = true;
                    telemetry_.prefetch_useful_bytes += layout_.slot_stride;
                    governor_.record_useful(layout_.slot_stride);
                }
                ram_slots_[rs].last_use_step = step_;
                ram_slots_[rs].pin_count++;
                cpu_ram_pins.ram.push_back(rs);

                int32_t tk = expert_to_tk[e][0];
                cpu_tasks.push_back(Qwen4CpuMissExecutor::BatchM1Task{
                    h_ram_pool_ + static_cast<size_t>(rs) * layout_.slot_stride,
                    tk / K_
                });
                cpu_tk_ids.push_back(tk);
            }

            gpu_experts.reserve(vram_hits.size() + gpu_misses.size());
            gpu_experts.insert(gpu_experts.end(), vram_hits.begin(), vram_hits.end());
            const size_t hits_end = gpu_experts.size();
            gpu_experts.insert(gpu_experts.end(), gpu_misses.begin(), gpu_misses.end());

            const int avail_ram_for_waves = std::max(1, num_ram_slots_ - static_cast<int>(cpu_ram_pins.ram.size()));
            int wave_cap = std::max(1, std::min(num_vram_slots_ / 2, 64));
            if (avail_ram_for_waves < wave_cap) {
                wave_cap = std::max(1, avail_ram_for_waves / 2);
            }
            for (size_t s = 0; s < hits_end; s += static_cast<size_t>(wave_cap)) {
                gpu_wave_ranges.push_back({s, std::min(hits_end, s + static_cast<size_t>(wave_cap))});
            }
            for (size_t s = hits_end; s < gpu_experts.size(); s += static_cast<size_t>(wave_cap)) {
                gpu_wave_ranges.push_back({s, std::min(gpu_experts.size(), s + static_cast<size_t>(wave_cap))});
            }
        } else {
            gpu_experts = std::move(active_experts);
            int wave_cap = std::max(1, std::min(num_vram_slots_ / 2, 64));
            if (num_ram_slots_ < wave_cap) {
                wave_cap = std::max(1, num_ram_slots_ / 2);
            }
            for (size_t s = 0; s < gpu_experts.size(); s += static_cast<size_t>(wave_cap)) {
                gpu_wave_ranges.push_back({s, std::min(gpu_experts.size(), s + static_cast<size_t>(wave_cap))});
            }
        }

        const int avail_ram_for_waves = std::max(1, num_ram_slots_ - static_cast<int>(cpu_ram_pins.ram.size()));
        int eff_wave_cap = std::max(1, std::min(num_vram_slots_ / 2, 64));
        if (avail_ram_for_waves < eff_wave_cap) {
            eff_wave_cap = std::max(1, avail_ram_for_waves / 2);
        }
        const bool layer_soft_pin = (!is_spec_verify) && (layer < max_soft_pin_layers_);
        const int non_soft_pin_vram = is_spec_verify
            ? num_vram_slots_
            : (num_vram_slots_ - max_soft_pin_layers_ * num_experts_);
        const bool hold_prev_bank = (2 * eff_wave_cap <= non_soft_pin_vram) && (2 * eff_wave_cap <= avail_ram_for_waves);

        // RAII guard for 2-bank pinned slot tracking (prevents pin_count leak on exception)
        struct BankPinGuard {
            std::vector<VramSlotMeta>& vslots;
            std::vector<RamSlotMeta>& rslots;
            std::vector<int> vram[2];
            std::vector<int> ram[2];
            void unpin_bank(int b) noexcept {
                for (int vs : vram[b]) vslots[vs].pin_count--;
                for (int rs : ram[b]) rslots[rs].pin_count--;
                vram[b].clear();
                ram[b].clear();
            }
            ~BankPinGuard() {
                unpin_bank(0);
                unpin_bank(1);
            }
        } bank_pins{vram_slots_, ram_slots_};

        for (size_t wave_idx = 0; wave_idx < gpu_wave_ranges.size(); ++wave_idx) {
            size_t wave_start = gpu_wave_ranges[wave_idx].first;
            size_t wave_end   = gpu_wave_ranges[wave_idx].second;
            int bank = static_cast<int>(wave_idx & 1ULL);

            // Release bank from wave w-2 (and wave w-1 if pool cannot hold two concurrent banks)
            bank_pins.unpin_bank(bank);
            if (!hold_prev_bank) {
                bank_pins.unpin_bank(bank ^ 1);
            }

            auto& pinned_ram_slots = bank_pins.ram[bank];
            auto& pinned_vram_slots = bank_pins.vram[bank];
            pinned_ram_slots.reserve(wave_end - wave_start);
            pinned_vram_slots.reserve(wave_end - wave_start);

            // Pass A: Pin existing VRAM hits and RAM hits FIRST so misses never evict this wave's hits
            for (size_t i = wave_start; i < wave_end; ++i) {
                int e = gpu_experts[i];
                int e_id = layer * num_experts_ + e;
                if (vram_map_[e_id] >= 0) {
                    ++telemetry_.vram_hits;
                    int vs = vram_map_[e_id];
                    vram_belady_.clear_demoted(layer, e);
                    vram_slots_[vs].last_use_step = step_;
                    if (layer_soft_pin) {
                        vram_slots_[vs].soft_pinned = true;
                        has_active_soft_pins_ = true;
                    }
                    vram_slots_[vs].pin_count++;
                    pinned_vram_slots.push_back(vs);
                } else if (ram_map_[e_id] >= 0) {
                    ++telemetry_.ram_hits;
                    int rs = ram_map_[e_id];
                    if (ram_slots_[rs].was_prefetched && !ram_slots_[rs].prefetch_used) {
                        ram_slots_[rs].prefetch_used = true;
                        telemetry_.prefetch_useful_bytes += layout_.slot_stride;
                        governor_.record_useful(layout_.slot_stride);
                    }
                    ram_slots_[rs].last_use_step = step_;
                    ram_slots_[rs].pin_count++;
                    pinned_ram_slots.push_back(rs);
                }
            }

            // Pass B: Batch-fetch RAM misses through ink::ExpertReadBatch<64>
            std::vector<std::pair<int, int>> missing_ram;
            std::vector<int> ram_targets;
            for (size_t i = wave_start; i < wave_end; ++i) {
                int e = gpu_experts[i];
                int e_id = layer * num_experts_ + e;
                if (vram_map_[e_id] < 0 && ram_map_[e_id] < 0) {
                    ++telemetry_.nvme_reads;
                    int victim = ram_belady_.select_victim(
                        num_ram_slots_, true /* is_demand */, step_,
                        [&](int s) noexcept { return ram_slots_[s].owner >= 0; },
                        [&](int s) noexcept { return std::make_pair(ram_slots_[s].layer, ram_slots_[s].expert); },
                        [&](int s) noexcept { return ram_slots_[s].last_use_step; },
                        [&](int s) noexcept { return ram_slots_[s].pin_count > 0; });
                    if (victim < 0) {
                        throw std::runtime_error("Qwen4MoeTierPool: RAM pool exhausted / all pinned in prefill wave!");
                    }
                    if (ram_slots_[victim].owner >= 0) {
                        int old_id = ram_slots_[victim].owner;
                        if (ram_slots_[victim].was_prefetched && !ram_slots_[victim].prefetch_used) {
                            telemetry_.prefetch_wasted_bytes += layout_.slot_stride;
                            governor_.record_wasted(layout_.slot_stride);
                        }
                        ram_map_[old_id] = -1;
                        clear_ram_slot_meta(victim);
                    }
                    ram_slots_[victim].pin_count++;
                    pinned_ram_slots.push_back(victim);
                    missing_ram.push_back({layer, e});
                    ram_targets.push_back(victim);
                }
            }
            if (!missing_ram.empty()) {
                batch_fetch_experts_to_ram(missing_ram, ram_targets, false);
            }

            // Pass C: Promote VRAM misses into Tier-1 VRAM on dedicated h2d_stream_
            // For speculative verify (T < 16): use TinyLFU + bypass ring so cold verify experts NEVER evict hot VRAM slots!
            const int main_slots_v = is_spec_verify ? (num_vram_slots_ - decode_bypass_count_) : num_vram_slots_;
            for (size_t i = wave_start; i < wave_end; ++i) {
                int e = gpu_experts[i];
                int e_id = layer * num_experts_ + e;
                if (vram_map_[e_id] < 0) {
                    int victim = -1;
                    if (is_spec_verify) {
                        bool victim_was_demoted = false;
                        victim = vram_belady_.select_victim(
                            main_slots_v, true /* is_demand */, step_,
                            [&](int s) noexcept { return vram_slots_[s].owner >= 0; },
                            [&](int s) noexcept { return std::make_pair(vram_slots_[s].layer, vram_slots_[s].expert); },
                            [&](int s) noexcept {
                                if (vram_slots_[s].owner < 0) return 0ULL;
                                int sid = vram_slots_[s].owner;
                                uint64_t f = static_cast<uint64_t>(expert_freq_[sid]);
                                return (f << 32) | (vram_slots_[s].last_use_step & 0xFFFFFFFFULL);
                            },
                            [&](int s) noexcept { return vram_slots_[s].pin_count > 0; },
                            &victim_was_demoted);
                        if (decode_bypass_count_ > 0 && victim >= 0 && vram_slots_[victim].owner >= 0 && !victim_was_demoted) {
                            int vic_id = vram_slots_[victim].owner;
                            if (expert_freq_[e_id] < expert_freq_[vic_id]) {
                                int bypass_off = ink::expert_victim(
                                    decode_bypass_count_,
                                    [&](int tries) noexcept {
                                        int cand = main_slots_v + ((decode_bypass_cursor_ + tries) % decode_bypass_count_);
                                        return vram_slots_[cand].pin_count == 0;
                                    },
                                    [](int) noexcept { return false; },
                                    [](int) noexcept { return 0; },
                                    [](int) noexcept { return 0; });
                                if (bypass_off >= 0) {
                                    int cand = main_slots_v + ((decode_bypass_cursor_ + bypass_off) % decode_bypass_count_);
                                    decode_bypass_cursor_ = (decode_bypass_cursor_ + bypass_off + 1) % decode_bypass_count_;
                                    victim = cand;
                                    ++telemetry_.bypass_inserts;
                                }
                            }
                        }
                    } else {
                        victim = vram_belady_.select_victim(
                            num_vram_slots_, true /* is_demand */, step_,
                            [&](int s) noexcept { return vram_slots_[s].owner >= 0; },
                            [&](int s) noexcept { return std::make_pair(vram_slots_[s].layer, vram_slots_[s].expert); },
                            [&](int s) noexcept { return vram_slots_[s].last_use_step; },
                            [&](int s) noexcept { return vram_slots_[s].pin_count > 0 || vram_slots_[s].soft_pinned; });
                    }
                    if (victim < 0) {
                        victim = vram_belady_.select_victim(
                            num_vram_slots_, true /* is_demand */, step_,
                            [&](int s) noexcept { return vram_slots_[s].owner >= 0; },
                            [&](int s) noexcept { return std::make_pair(vram_slots_[s].layer, vram_slots_[s].expert); },
                            [&](int s) noexcept { return vram_slots_[s].last_use_step; },
                            [&](int s) noexcept { return vram_slots_[s].pin_count > 0; });
                    }
                    if (victim < 0) {
                        throw std::runtime_error("Qwen4MoeTierPool: VRAM pool exhausted / all pinned in prefill wave!");
                    }
                    if (vram_slots_[victim].event_recorded) {
                        Q4_TIER_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, vram_slots_[victim].compute_done, 0));
                        vram_slots_[victim].event_recorded = false;
                    }
                    if (vram_slots_[victim].owner >= 0) {
                        vram_map_[vram_slots_[victim].owner] = -1;
                    }
                    int rs = ram_map_[e_id];
                    ink::replace_expert_slot(
                        vram_slots_[victim].owner, e_id,
                        [&] {
                            stage_ram_to_vram_async(rs, victim, h2d_stream_);
                        },
                        [&] {
                            clear_vram_slot_meta(victim);
                            vram_map_[e_id] = -1;
                        });
                    vram_slots_[victim].layer = layer;
                    vram_slots_[victim].expert = e;
                    vram_slots_[victim].generation++;
                    vram_slots_[victim].last_use_step = step_;
                    vram_slots_[victim].soft_pinned = layer_soft_pin;
                    if (layer_soft_pin) has_active_soft_pins_ = true;
                    vram_slots_[victim].pin_count++;
                    pinned_vram_slots.push_back(victim);
                    vram_map_[e_id] = victim;
                }
            }

            // Build contiguous expert-grouped worklist:
            // SPEC-15A.2: Experts with cnt >= moe_tc_thresh_ use L2-hot 4 MiB TC path (when cublas != nullptr & dtype != OFF);
            // small-M experts (cnt < moe_tc_thresh_) fall back to exact SIMT grouped tiles (BM <= 8).
            struct TcExpertSpan {
                int slot;
                int start;
                int cnt;
            };
            const bool use_moe_tc = (cublas != nullptr && moe_tc_dtype_ != MoeTcDtype::OFF &&
                                     d_moe_tc_w_ != nullptr && (D_ % 32) == 0 && (inter_ % 32) == 0);
            std::vector<int32_t> wave_tk;
            std::vector<int4> wave_groups;
            std::vector<TcExpertSpan> wave_tc_experts;
            for (size_t i = wave_start; i < wave_end; ++i) {
                int e = gpu_experts[i];
                int e_id = layer * num_experts_ + e;
                int vs = vram_map_[e_id];
                const auto& tks = expert_to_tk[e];
                int base_idx = static_cast<int>(wave_tk.size());
                for (int tk : tks) {
                    wave_tk.push_back(tk);
                }
                int total_e = static_cast<int>(tks.size());
                if (use_moe_tc && total_e >= moe_tc_thresh_) {
                    wave_tc_experts.push_back({vs, base_idx, total_e});
                } else {
                    ++telemetry_.simt_experts_executed;
                    for (int off = 0; off < total_e; off += 8) {
                        int cnt = std::min(8, total_e - off);
                        wave_groups.push_back(make_int4(vs, base_idx + off, cnt, 0));
                    }
                }
            }

            int num_work = static_cast<int>(wave_tk.size());
            int num_groups = static_cast<int>(wave_groups.size());
            if (num_work > 0 && (num_groups > 0 || !wave_tc_experts.empty())) {
                // Wait on h2d_stream_ (GPU-side!) for bank's previous compute to finish before overwriting d_work_tk_[bank]/d_grp_meta_[bank]
                if (wave_compute_recorded_[bank]) {
                    Q4_TIER_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, wave_compute_done_[bank], 0));
                    wave_compute_recorded_[bank] = false;
                }
                if (work_in_flight_[bank]) {
                    Q4_TIER_CUDA_CHECK(cudaEventSynchronize(work_h2d_done_[bank]));
                    work_in_flight_[bank] = false;
                }
                int32_t* h_work_tk = reinterpret_cast<int32_t*>(h_work_tk_pin_[bank].data());
                std::memcpy(h_work_tk, wave_tk.data(), num_work * sizeof(int32_t));
                Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_work_tk_[bank], h_work_tk, num_work * sizeof(int32_t), cudaMemcpyHostToDevice, h2d_stream_));
                if (num_groups > 0) {
                    int4* h_grp_meta = reinterpret_cast<int4*>(h_grp_meta_pin_[bank].data());
                    std::memcpy(h_grp_meta, wave_groups.data(), num_groups * sizeof(int4));
                    Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_grp_meta_[bank], h_grp_meta, num_groups * sizeof(int4), cudaMemcpyHostToDevice, h2d_stream_));
                }
                Q4_TIER_CUDA_CHECK(cudaEventRecord(work_h2d_done_[bank], h2d_stream_));
                work_in_flight_[bank] = true;

                // Signal compute stream that bank's expert weights + metadata H2D are complete
                Q4_TIER_CUDA_CHECK(cudaEventRecord(wave_h2d_done_[bank], h2d_stream_));
                Q4_TIER_CUDA_CHECK(cudaStreamWaitEvent(stream, wave_h2d_done_[bank], 0));

                // 1) Small-M exact SIMT grouped fallback
                if (num_groups > 0) {
                    launch_qwen4_moe_q3_gate_up_grouped(d_x, d_work_tk_[bank], d_grp_meta_[bank], num_groups, d_vram_slot_ptrs_, layout_, d_act_buf, D_, inter_, K_, stream);
                    launch_qwen4_moe_q3_down_grouped(d_act_buf, d_work_tk_[bank], d_grp_meta_[bank], num_groups, d_vram_slot_ptrs_, layout_, d_down_tk_f32_, D_, inter_, stream);
                }

                // 2) SPEC-15A.2 L2-hot 4 MiB single-address Tensor-Core MoE (CUBLAS_COMPUTE_32F, C in FP32)
                if (!wave_tc_experts.empty()) {
                    struct CublasStreamGuard {
                        cublasHandle_t handle = nullptr;
                        cudaStream_t prev = nullptr;
                        bool restore = false;
                        CublasStreamGuard(cublasHandle_t h, cudaStream_t s) : handle(h) {
                            Q4_TIER_CUBLAS_CHECK(cublasGetStream(handle, &prev));
                            if (prev != s) {
                                Q4_TIER_CUBLAS_CHECK(cublasSetStream(handle, s));
                                restore = true;
                            }
                        }
                        ~CublasStreamGuard() {
                            if (restore && handle) {
                                (void)cublasSetStream(handle, prev);
                            }
                        }
                    } cublas_stream_guard(cublas, stream);
                    const bool to_fp16 = (moe_tc_dtype_ == MoeTcDtype::FP16);
                    const cudaDataType_t dt16 = to_fp16 ? CUDA_R_16F : CUDA_R_16BF;
                    const float alpha = 1.0f;
                    const float beta = 0.0f;

                    for (const auto& sp : wave_tc_experts) {
                        ++telemetry_.tc_experts_executed;
                        for (int m_off = 0; m_off < sp.cnt; m_off += kMaxTcTileM) {
                            const int tile_cnt = std::min(kMaxTcTileM, sp.cnt - m_off);
                            const int M_pad = ((tile_cnt + 7) / 8) * 8;

                            // Dequant gate+up [2*inter, D] = 4 MiB into single L2-hot address
                            launch_qwen4_dequant_q3_gate_up_slot(
                                d_vram_slot_ptrs_, sp.slot, layout_, d_moe_tc_w_, D_, inter_, to_fp16, stream);
                            launch_qwen4_moe_tc_gather_x(
                                d_x, d_work_tk_[bank], sp.start + m_off, tile_cnt, M_pad, d_moe_tc_x_, D_, K_, to_fp16, stream);
                            Q4_TIER_CUBLAS_CHECK(cublasGemmEx(
                                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                2 * inter_, M_pad, D_,
                                &alpha,
                                d_moe_tc_w_, dt16, D_,
                                d_moe_tc_x_, dt16, D_,
                                &beta,
                                d_moe_tc_gu_f32_, CUDA_R_32F, 2 * inter_,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                            launch_qwen4_moe_tc_swiglu_f32(
                                d_moe_tc_gu_f32_, d_vram_slot_ptrs_, sp.slot, layout_,
                                tile_cnt, M_pad, inter_, to_fp16, d_moe_tc_act_, stream);

                            // Overwrite the SAME 4 MiB L2-hot buffer with down [D, inter] = 2 MiB
                            launch_qwen4_dequant_q3_down_slot(
                                d_vram_slot_ptrs_, sp.slot, layout_, d_moe_tc_w_, D_, inter_, to_fp16, stream);
                            Q4_TIER_CUBLAS_CHECK(cublasGemmEx(
                                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                D_, M_pad, inter_,
                                &alpha,
                                d_moe_tc_w_, dt16, inter_,
                                d_moe_tc_act_, dt16, inter_,
                                &beta,
                                d_moe_tc_down_f32_, CUDA_R_32F, D_,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                            launch_qwen4_moe_tc_scatter_down_f32(
                                d_moe_tc_down_f32_, d_work_tk_[bank], sp.start + m_off, tile_cnt,
                                d_vram_slot_ptrs_, sp.slot, layout_, d_down_tk_f32_, D_, stream);
                        }
                    }
                }

                Q4_TIER_CUDA_CHECK(cudaEventRecord(wave_compute_done_[bank], stream));
                wave_compute_recorded_[bank] = true;
            }

            // Record compute_done on every VRAM slot in this wave (unpinned when this bank cycles or at layer end)
            for (int vs : pinned_vram_slots) {
                Q4_TIER_CUDA_CHECK(cudaEventRecord(vram_slots_[vs].compute_done, stream));
                vram_slots_[vs].event_recorded = true;
            }
            ++telemetry_.prefill_waves;
        }
        bank_pins.unpin_bank(0);
        bank_pins.unpin_bank(1);

        // SPEC-19B: Execute RAM-resident M==1 missed experts in parallel on AVX2 CPU worker pool
        // while GPU SMs & PCIe DMA execute Wave 0 (VRAM hits) + Wave 1 (GPU misses), then scatter
        // unweighted FP32 down projections into d_down_tk_f32_ prior to single-rounding exact-k reduce.
        if (!cpu_tasks.empty()) {
            const int n_cpu = static_cast<int>(cpu_tasks.size());
            telemetry_.cpu_miss_experts += static_cast<uint64_t>(n_cpu);
            telemetry_.verify_cpu_miss_experts += static_cast<uint64_t>(n_cpu);

            int cb = next_cpu_verify_buf_;
            next_cpu_verify_buf_ ^= 1;
            if (cpu_verify_h2d_in_flight_[cb]) {
                Q4_TIER_CUDA_CHECK(cudaEventSynchronize(cpu_verify_h2d_done_[cb]));
                cpu_verify_h2d_in_flight_[cb] = false;
            }

            float* h_cpu_down = reinterpret_cast<float*>(h_cpu_verify_down_pin_[cb].data());
            int32_t* h_cpu_tk = reinterpret_cast<int32_t*>(h_cpu_verify_tk_pin_[cb].data());
            std::memcpy(h_cpu_tk, cpu_tk_ids.data(), static_cast<size_t>(n_cpu) * sizeof(int32_t));

            const uint16_t* h_x_u16 = reinterpret_cast<const uint16_t*>(h_x_t1_pin_.data());
            cpu_miss_exec_->execute_batch_m1(h_x_u16, T, cpu_tasks.data(), n_cpu, layout_, D_, inter_, h_cpu_down);

            // All CPU workers have joined — safe to unpin RAM slots immediately
            cpu_ram_pins.release_all();

            Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_cpu_verify_down_f32_, h_cpu_down,
                                               static_cast<size_t>(n_cpu) * static_cast<size_t>(D_) * sizeof(float),
                                               cudaMemcpyHostToDevice, stream));
            Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_cpu_verify_tk_, h_cpu_tk,
                                               static_cast<size_t>(n_cpu) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
            Q4_TIER_CUDA_CHECK(cudaEventRecord(cpu_verify_h2d_done_[cb], stream));
            cpu_verify_h2d_in_flight_[cb] = true;

            launch_qwen4_moe_scatter_cpu_down_f32(d_cpu_verify_down_f32_, d_cpu_verify_tk_,
                                                  n_cpu, d_down_tk_f32_, D_, stream);
        } else {
            cpu_ram_pins.release_all();
        }

        // Deterministic exact-k reduction: FP32 d_down_tk_f32_ -> BF16 d_out
        launch_qwen4_moe_reduce_tk_f32_to_bf16(d_down_tk_f32_, d_topk_weights, d_out, T, D_, K_, stream);
    }

    bool fetch_expert_host(int layer, int expert, uint8_t* dst_slot) {
        if (!dst_slot || layer < 0 || layer >= num_layers_ || expert < 0 || expert >= num_experts_) {
            return false;
        }
        int e_id = layer * num_experts_ + expert;
        if (e_id >= static_cast<int>(disk_info_.size())) return false;
        std::vector<uint8_t> raw_buf;
        read_expert_into_slot(disk_info_[e_id], dst_slot, nvme_reader_, raw_buf);
        return true;
    }

    bool preload_expert_into_slot_for_test(int layer, int expert, int vram_slot, cudaStream_t stream = nullptr) {
        std::lock_guard<std::mutex> lk(exec_mu_);
        drain_pending_prefetch(false);
        if (vram_slot < 0 || vram_slot >= num_vram_slots_) return false;
        std::vector<uint8_t> h_slot(layout_.slot_stride);
        if (!fetch_expert_host(layer, expert, h_slot.data())) return false;

        if (h2d_stream_) {
            cudaStreamSynchronize(h2d_stream_);
        }
        if (vram_slots_[vram_slot].event_recorded && vram_slots_[vram_slot].compute_done) {
            cudaEventSynchronize(vram_slots_[vram_slot].compute_done);
            vram_slots_[vram_slot].event_recorded = false;
        }
        if (vram_slots_[vram_slot].owner >= 0) {
            vram_map_[vram_slots_[vram_slot].owner] = -1;
        }

        int e_id = layer * num_experts_ + expert;
        int prev_slot = vram_map_[e_id];
        if (prev_slot >= 0 && prev_slot != vram_slot) {
            if (vram_slots_[prev_slot].event_recorded && vram_slots_[prev_slot].compute_done) {
                cudaEventSynchronize(vram_slots_[prev_slot].compute_done);
                vram_slots_[prev_slot].event_recorded = false;
            }
            clear_vram_slot_meta(prev_slot);
            vram_map_[e_id] = -1;
        }

        uint8_t* d_slot = d_vram_pool_ + static_cast<size_t>(vram_slot) * layout_.slot_stride;
        try {
            ink::replace_expert_slot(
                vram_slots_[vram_slot].owner, e_id,
                [&] {
                    Q4_TIER_CUDA_CHECK(cudaMemcpyAsync(d_slot, h_slot.data(), layout_.slot_stride, cudaMemcpyHostToDevice, stream));
                    if (stream) Q4_TIER_CUDA_CHECK(cudaStreamSynchronize(stream));
                    else Q4_TIER_CUDA_CHECK(cudaDeviceSynchronize());
                },
                [&] {
                    clear_vram_slot_meta(vram_slot);
                    vram_map_[e_id] = -1;
                });
        } catch (...) {
            return false;
        }

        vram_slots_[vram_slot].layer = layer;
        vram_slots_[vram_slot].expert = expert;
        vram_slots_[vram_slot].generation++;
        vram_slots_[vram_slot].last_use_step = step_;
        vram_slots_[vram_slot].soft_pinned = false;
        vram_map_[e_id] = vram_slot;
        return true;
    }

    int get_vram_slot_for_expert(int layer, int expert) const noexcept {
        if (layer < 0 || layer >= num_layers_ || expert < 0 || expert >= num_experts_) return -1;
        int e_id = layer * num_experts_ + expert;
        return (e_id >= 0 && e_id < (int)vram_map_.size()) ? vram_map_[e_id] : -1;
    }

    std::pair<int, int> get_vram_slot_occupant(int vram_slot) const noexcept {
        if (vram_slot < 0 || vram_slot >= num_vram_slots_) return {-1, -1};
        return {vram_slots_[vram_slot].layer, vram_slots_[vram_slot].expert};
    }

    const Telemetry& telemetry() const noexcept { return telemetry_; }
    void reset_telemetry() noexcept {
        telemetry_.vram_hits = 0;
        telemetry_.ram_hits = 0;
        telemetry_.nvme_reads = 0;
        telemetry_.prefetch_useful_bytes = 0;
        telemetry_.prefetch_wasted_bytes = 0;
        telemetry_.governor_throttles = 0;
        telemetry_.prefill_waves = 0;
        telemetry_.decode_steps = 0;
        telemetry_.bypass_inserts = 0;
        telemetry_.tc_experts_executed = 0;
        telemetry_.simt_experts_executed = 0;
        telemetry_.cpu_miss_experts = 0;
        telemetry_.verify_cpu_miss_experts = 0;
        telemetry_.zero_sync_handoffs = 0;
    }

    bool zero_sync_handoff_active() const noexcept { return zero_sync_handoff_; }
    bool hybrid_cpu_miss_active() const noexcept { return hybrid_cpu_miss_ && cpu_miss_exec_ != nullptr && K_ == 8; }
    Qwen4T1HandoffHeader* d_handoff_hdr() const noexcept { return d_handoff_hdr_; }
    uint16_t* d_handoff_x() const noexcept { return d_handoff_x_; }
    uint32_t* d_handoff_gpu_seq() const noexcept { return d_handoff_gpu_seq_; }

    const Qwen4Q3ExpertSlotLayout& layout() const noexcept { return layout_; }
    int num_vram_slots() const noexcept { return num_vram_slots_; }
    int num_ram_slots() const noexcept { return num_ram_slots_; }
    int total_experts() const noexcept { return total_experts_; }
    int max_soft_pin_layers() const noexcept { return max_soft_pin_layers_; }
    int decode_bypass_count() const noexcept { return decode_bypass_count_; }
    uint32_t expert_frequency(int layer, int expert) const noexcept {
        if (layer < 0 || layer >= num_layers_ || expert < 0 || expert >= num_experts_) return 0;
        int e_id = layer * num_experts_ + expert;
        return (e_id >= 0 && e_id < (int)expert_freq_.size()) ? expert_freq_[e_id] : 0;
    }
    const uint8_t* const* d_vram_slot_ptrs() const noexcept { return d_vram_slot_ptrs_; }
    uint8_t* d_vram_pool() noexcept { return d_vram_pool_; }
    uint8_t* h_ram_pool() noexcept { return h_ram_pool_; }
};

} // namespace ink
