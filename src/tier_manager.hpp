#pragma once
#include "cold_moe_cache.hpp"
#include "expert_offload.hpp"
#include "cpu_moe.hpp"
#include "expert_eviction.hpp"
#include "memory_budget.hpp"
#include "models/inkling/cuda/kernels.cuh"
#include "models/inkling/cuda/quant_q3_q2.cuh"
#include "safetensors.hpp"
#include "tier_policy.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ink {

// Byte layout of a single packed MoE expert (same contiguous format in VRAM slots, PCIe staging, and RAM LRU).
struct ExpertBlobLayout {
    MoeQuantKind kind = MoeQuantKind::NVFP4;
    int D = 0;
    int inter = 0;

    size_t off_w13_a = 0, len_w13_a = 0;
    size_t off_w13_b = 0, len_w13_b = 0;
    size_t off_w13_sc = 0, len_w13_sc = 0;
    size_t off_w13_mn = 0, len_w13_mn = 0;

    size_t off_w2_a = 0, len_w2_a = 0;
    size_t off_w2_b = 0, len_w2_b = 0;
    size_t off_w2_sc = 0, len_w2_sc = 0;
    size_t off_w2_mn = 0, len_w2_mn = 0;

    size_t total_bytes = 0;

    static size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }

    static ExpertBlobLayout make(MoeQuantKind k, int D_, int inter_) {
        ExpertBlobLayout l{};
        l.kind = k;
        l.D = D_;
        l.inter = inter_;
        size_t cur = 0;
        auto add = [&](size_t& off, size_t& len, size_t bytes) {
            off = cur;
            len = bytes;
            cur = align64(cur + bytes);
        };
        if (k == MoeQuantKind::Q3_G64) {
            add(l.off_w13_a,  l.len_w13_a,  (size_t)(2 * inter_) * (D_ / 4));
            add(l.off_w13_b,  l.len_w13_b,  (size_t)(2 * inter_) * (D_ / 8));
            add(l.off_w13_sc, l.len_w13_sc, (size_t)(2 * inter_) * (D_ / 64) * sizeof(uint16_t));
            add(l.off_w13_mn, l.len_w13_mn, (size_t)(2 * inter_) * (D_ / 64) * sizeof(uint16_t));
            add(l.off_w2_a,   l.len_w2_a,   (size_t)D_ * (inter_ / 4));
            add(l.off_w2_b,   l.len_w2_b,   (size_t)D_ * (inter_ / 8));
            add(l.off_w2_sc,  l.len_w2_sc,  (size_t)D_ * (inter_ / 64) * sizeof(uint16_t));
            add(l.off_w2_mn,  l.len_w2_mn,  (size_t)D_ * (inter_ / 64) * sizeof(uint16_t));
        } else if (k == MoeQuantKind::Q2_G64) {
            add(l.off_w13_a,  l.len_w13_a,  (size_t)(2 * inter_) * (D_ / 4));
            add(l.off_w13_sc, l.len_w13_sc, (size_t)(2 * inter_) * (D_ / 64) * sizeof(uint16_t));
            add(l.off_w13_mn, l.len_w13_mn, (size_t)(2 * inter_) * (D_ / 64) * sizeof(uint16_t));
            add(l.off_w2_a,   l.len_w2_a,   (size_t)D_ * (inter_ / 4));
            add(l.off_w2_sc,  l.len_w2_sc,  (size_t)D_ * (inter_ / 64) * sizeof(uint16_t));
            add(l.off_w2_mn,  l.len_w2_mn,  (size_t)D_ * (inter_ / 64) * sizeof(uint16_t));
        } else if (k == MoeQuantKind::NVFP4) {
            add(l.off_w13_a,  l.len_w13_a,  (size_t)(2 * inter_) * (D_ / 2));
            add(l.off_w13_b,  l.len_w13_b,  (size_t)(2 * inter_) * (D_ / 16));
            add(l.off_w2_a,   l.len_w2_a,   (size_t)D_ * (inter_ / 2));
            add(l.off_w2_b,   l.len_w2_b,   (size_t)D_ * (inter_ / 16));
        } else { // MXFP8
            add(l.off_w13_a,  l.len_w13_a,  (size_t)(2 * inter_) * D_);
            add(l.off_w13_b,  l.len_w13_b,  (size_t)(2 * inter_) * (D_ / 32));
            add(l.off_w2_a,   l.len_w2_a,   (size_t)D_ * inter_);
            add(l.off_w2_b,   l.len_w2_b,   (size_t)D_ * (inter_ / 32));
        }
        l.total_bytes = cur;
        return l;
    }
};

struct TieredLayerBacking {
    int layer_id = 0;
    int visit_weight = 1; // 3 for loop-core layers L6..L17, 1 for prelude/coda
    int E = 0;
    ExpertBlobLayout layout;

    // Tensor names in SafetensorsFile (used for read_slice fallback / bounded RAM mode)
    std::string t_w13_a, t_w13_b, t_w13_sc, t_w13_mn;
    std::string t_w2_a, t_w2_b, t_w2_sc, t_w2_mn;

    // Zero-copy mmap pointers into SafetensorsFile (nullptr if unmapped)
    const uint8_t* p_w13_a = nullptr;
    const uint8_t* p_w13_b = nullptr;
    const uint8_t* p_w13_sc = nullptr;
    const uint8_t* p_w13_mn = nullptr;
    const uint8_t* p_w2_a = nullptr;
    const uint8_t* p_w2_b = nullptr;
    const uint8_t* p_w2_sc = nullptr;
    const uint8_t* p_w2_mn = nullptr;

    std::vector<float> h_w13_gscale;
    std::vector<float> h_w2_gscale;
};

struct TierManagerStats {
    uint64_t total_expert_calls = 0;
    uint64_t vram_hits = 0;
    uint64_t cpu_executions = 0;
    uint64_t pcie_streams = 0;
    uint64_t vram_promotions = 0;
    uint64_t ram_lru_misses = 0;
    uint64_t lfu_decays = 0;
    uint64_t ram_pinned_dmas = 0;
    uint64_t ram_uva_zerocopy = 0;
    uint64_t prefetch_issued = 0;
    uint64_t prefetch_hits = 0;
    uint64_t ghost_hits = 0;
    uint64_t scan_rejections = 0;
    uint64_t nvme_bytes_read = 0;
};

// 3-Tier Hybrid MoE Expert Manager (Tier 1: VRAM Fixed-Slot Pool, Tier 2: RAM/mmap + CPU AVX2, Tier 3: NVMe SSD).
// Opt-in only; zero overhead on default VRAM-resident execution path.
class MoeTierManager {
    struct VramSlot {
        int layer = -1;
        int expert = -1;
        uint64_t score = 0;
        uint64_t last_step = 0;
        bool promo_inflight = false;
        cudaEvent_t done_ev = nullptr;
    };

    const SafetensorsFile* st_ = nullptr;
    int num_layers_ = 0;
    int E_ = 0;
    int D_ = 0;
    int inter_ = 0;
    int max_T_ = 0;
    int K_ = 0;
    int act_f32_cap_rows_ = 0;
    float gate_cap_ = 4.0f;
    float up_cap_ = 25.0f;
    bool initialized_ = false;
    bool bounded_ram_mode_ = false; // true when --ram-budget caps RAM LRU (Tier 3 NVMe paging)

    std::vector<TieredLayerBacking> layers_;
    size_t slot_stride_ = 0;
    int num_vram_slots_ = 0;
    int max_vram_slots_cap_ = -1; // optional cap (primarily for deterministic constrained-VRAM tests)
    uint8_t* d_vram_pool_ = nullptr;
    std::vector<VramSlot> slots_;
    std::vector<int32_t> slot_of_;         // [num_layers * E] -> slot index or -1
    std::vector<uint32_t> hit_counts_;     // [num_layers * E]
    std::vector<uint32_t> decode_profile_counts_;
    uint64_t decode_step_clock_ = 0;
    IndexedMinHeapVictimSelector vram_victim_sel_;
    IndexedMinHeapVictimSelector ram_victim_sel_;
    TinyLfuGhostFilter vram_ghost_;
    ColdStartPrefillWarmup prefill_warmup_;
    std::string freq_profile_path_;
    uint64_t freq_profile_fingerprint_ = 0;
    std::chrono::steady_clock::time_point last_profile_save_ = std::chrono::steady_clock::now();

    // 2-slot double-buffered pinned host + VRAM staging ring for async PCIe streaming
    static constexpr int kStageBufs = 2;
    uint8_t* h_stage_[kStageBufs] = {};
    uint8_t* d_stage_[kStageBufs] = {};
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t copy_done_ev_[kStageBufs] = {};
    cudaEvent_t comp_done_ev_[kStageBufs] = {};
    bool stage_copy_pending_[kStageBufs] = {};
    bool stage_comp_pending_[kStageBufs] = {};

    // Pinned host buffers for overlapped GPU + CPU decode/verify
    uint16_t* h_x_bf16_ = nullptr;
    float* h_cpu_out_fp32_ = nullptr;
    float* d_cpu_out_fp32_ = nullptr;
    int32_t* h_topk_ids_ = nullptr;
    float* h_topk_wts_ = nullptr;
    int32_t* h_packed_tok_ = nullptr;
    float* h_packed_wt_ = nullptr;

    // Reusable host vectors for mega-batch prefill (T > max_T_), avoiding per-layer allocations.
    std::vector<int32_t> mega_topk_ids_;
    std::vector<float> mega_topk_wts_;
    std::vector<int32_t> mega_packed_tok_;
    std::vector<float> mega_packed_wt_;

    // Optional bounded Tier-2 RAM LRU pool (used only when --ram-budget is set for Tier 3 NVMe paging)
    int num_ram_slots_ = 0;
    std::vector<uint8_t> ram_pool_;
    uint8_t* ram_pool_pinned_ = nullptr;
    uint8_t* ram_pool_dev_ = nullptr;
    bool enable_uva_zerocopy_ = false;
    bool integrated_memory_ = false;
    static constexpr int kExpertReadThreads = 4;
    size_t host_mem_available_bytes_ = 0;
    std::vector<int> ram_slot_layer_;
    std::vector<int> ram_slot_expert_;
    std::vector<uint64_t> ram_slot_touch_;
    std::vector<uint32_t> ram_slot_rehits_;
    LayerScheduleTracker layer_schedule_;
    ExpertUsageHistory expert_usage_;

    static constexpr uint8_t kSlotReady = 1;
    static constexpr uint8_t kSlotLoading = 0;
    static constexpr uint8_t kSlotFailed = 2;
    struct PrefetchJob {
        int slot = -1;
        int layer = -1;
        int expert = -1;
        cudaEvent_t wait_ev = nullptr;
    };
    int prefetch_mode_ = -1;
    int direct_mode_ = -1;
    int loop_eviction_mode_ = -1;
    uint64_t ram_loads_since_aging_ = 0;
    bool prefetch_enabled_ = false;
    std::unique_ptr<std::atomic<uint8_t>[]> ram_slot_state_;
    std::vector<uint8_t> ram_slot_prefetched_;
    std::mutex prefetch_mu_;
    std::condition_variable prefetch_cv_;
    std::vector<PrefetchJob> prefetch_queue_;
    size_t prefetch_inflight_ = 0;
    bool prefetch_stop_ = false;
    int prefetch_device_ = 0;
    std::thread prefetch_thread_;
    std::vector<int32_t> ram_slot_of_; // [num_layers * E] -> ram slot or -1
    std::vector<cudaEvent_t> ram_slot_done_ev_;
    std::vector<uint8_t> ram_slot_busy_;
    std::vector<uint8_t> ram_slot_cpu_pin_;
    uint64_t ram_touch_clock_ = 0;

    std::unique_ptr<CpuMoeExecutor> cpu_exec_;
    int cpu_pcie_threshold_ = 3; // M < threshold executes on CPU; M >= threshold streams over PCIe to GPU Tensor Cores
    bool auto_cpu_pcie_split_ = false;
    double cal_h2d_ms_ = 0.30;
    double cal_cpu_m1_ms_ = 0.80;
    double cal_cpu_m4_ms_ = 0.0;
    bool dynamic_promote_ = true;
    TierManagerStats stats_{};

    static void check_cuda(cudaError_t e, const char* msg) {
        if (e != cudaSuccess) {
            throw std::runtime_error(std::string("MoeTierManager CUDA error (") + msg + "): " + cudaGetErrorString(e));
        }
    }

    int key_idx(int layer, int expert) const { return layer * E_ + expert; }

    uint8_t* ram_pool_data() {
        return ram_pool_pinned_ ? ram_pool_pinned_ : ram_pool_.data();
    }

    const uint8_t* ram_pool_data() const {
        return ram_pool_pinned_ ? ram_pool_pinned_ : ram_pool_.data();
    }

    bool ram_slot_is_idle(int slot) {
        if (!ram_slot_busy_[slot]) return true;
        cudaError_t status = cudaEventQuery(ram_slot_done_ev_[slot]);
        if (status == cudaSuccess) {
            ram_slot_busy_[slot] = 0;
            return true;
        }
        if (status == cudaErrorNotReady) return false;
        check_cuda(status, "ram_slot_query");
        return false;
    }

    void wait_ram_slot_idle(int slot) {
        if (!ram_slot_busy_[slot]) return;
        check_cuda(cudaEventSynchronize(ram_slot_done_ev_[slot]), "ram_slot_sync");
        ram_slot_busy_[slot] = 0;
    }

    void begin_ram_slot_use(int slot, cudaStream_t stream) {
        if (!ram_slot_done_ev_[slot]) {
            check_cuda(cudaEventCreateWithFlags(&ram_slot_done_ev_[slot], cudaEventDisableTiming), "ram_slot_ev");
        }
        if (ram_slot_busy_[slot]) {
            check_cuda(cudaStreamWaitEvent(stream, ram_slot_done_ev_[slot], 0), "wait_ram_slot");
        }
    }

    void end_ram_slot_use(int slot, cudaStream_t stream) {
        check_cuda(cudaEventRecord(ram_slot_done_ev_[slot], stream), "record_ram_slot");
        ram_slot_busy_[slot] = 1;
    }

    void read_expert_blob(const TieredLayerBacking& lb, int expert, uint8_t* dst) {
        const auto& lo = lb.layout;
        ExpertReadBatch<8> batch(dst, lo.total_bytes);
        auto add = [&](const std::string& name, const uint8_t* ptr, size_t len, size_t offset) {
            if (!len) return;
            const size_t available = st_->info(name).nbytes;
            if (expert < 0 || static_cast<size_t>(expert) >= available / len)
                throw std::out_of_range("Inkling expert slice out of bounds");
            const size_t start = static_cast<size_t>(expert) * len;
            if (ptr) batch.mapped(ptr, available, start, offset, len);
            else batch.tensor(*st_, name, start, offset, len);
        };
        add(lb.t_w13_a, lb.p_w13_a, lo.len_w13_a, lo.off_w13_a);
        add(lb.t_w13_b, lb.p_w13_b, lo.len_w13_b, lo.off_w13_b);
        add(lb.t_w13_sc, lb.p_w13_sc, lo.len_w13_sc, lo.off_w13_sc);
        add(lb.t_w13_mn, lb.p_w13_mn, lo.len_w13_mn, lo.off_w13_mn);
        add(lb.t_w2_a, lb.p_w2_a, lo.len_w2_a, lo.off_w2_a);
        add(lb.t_w2_b, lb.p_w2_b, lo.len_w2_b, lo.off_w2_b);
        add(lb.t_w2_sc, lb.p_w2_sc, lo.len_w2_sc, lo.off_w2_sc);
        add(lb.t_w2_mn, lb.p_w2_mn, lo.len_w2_mn, lo.off_w2_mn);
        const auto traffic = batch.execute();
        stats_.nvme_bytes_read += traffic.file_bytes + (bounded_ram_mode_ ? traffic.mapped_bytes : 0);
    }

    int ensure_ram_expert(int layer, int expert) {
        const int key = key_idx(layer, expert);
        expert_usage_.record(layer, expert);
        int slot = ram_slot_of_[key];
        if (slot >= 0 && wait_slot_loaded(slot)) {
            ram_slot_touch_[slot] = ++ram_touch_clock_;
            if (ram_slot_prefetched_[slot]) {
                ram_slot_prefetched_[slot] = 0;
                ++stats_.prefetch_hits;
            } else {
                ++ram_slot_rehits_[slot];
            }
            return slot;
        }
        if (slot >= 0) {
            load_expert_into_slot(slot, layer, expert);
            return slot;
        }

        ++stats_.ram_lru_misses;
        auto layer_at = [&](int i) { return ram_slot_layer_[i]; };
        auto touch_at = [&](int i) { return ram_slot_touch_[i]; };
        const bool lru = lru_eviction();
        auto rehits_at = [&](int i) { return lru ? 0u : ram_slot_rehits_[i]; };
        auto unpinned = [&](int i) {
            return (ram_slot_cpu_pin_.empty() || !ram_slot_cpu_pin_[i]) && slot_state(i) != kSlotLoading;
        };
        int victim = select_expert_victim(num_ram_slots_, eviction_schedule(), layer_at, touch_at, rehits_at, [&](int i) {
            return unpinned(i) && (ram_slot_layer_[i] < 0 || ram_slot_is_idle(i));
        });
        if (victim < 0) {
            victim = select_expert_victim(num_ram_slots_, eviction_schedule(), layer_at, touch_at, rehits_at, unpinned);
            if (victim < 0) {
                drain_prefetch();
                victim = select_expert_victim(num_ram_slots_, eviction_schedule(), layer_at, touch_at, rehits_at, unpinned);
            }
            wait_ram_slot_idle(victim);
        }

        assign_slot(victim, layer, expert);
        load_expert_into_slot(victim, layer, expert);
        return victim;
    }

    std::vector<SafetensorsFile::SliceRequest> expert_slice_requests(int layer, int expert, uint8_t* dst) const {
        const auto& lb = layers_[layer];
        const auto& lo = lb.layout;
        return {
            {lb.t_w13_a,  (size_t)expert * lo.len_w13_a,  dst + lo.off_w13_a,  lo.len_w13_a},
            {lb.t_w13_b,  (size_t)expert * lo.len_w13_b,  dst + lo.off_w13_b,  lo.len_w13_b},
            {lb.t_w13_sc, (size_t)expert * lo.len_w13_sc, dst + lo.off_w13_sc, lo.len_w13_sc},
            {lb.t_w13_mn, (size_t)expert * lo.len_w13_mn, dst + lo.off_w13_mn, lo.len_w13_mn},
            {lb.t_w2_a,   (size_t)expert * lo.len_w2_a,   dst + lo.off_w2_a,   lo.len_w2_a},
            {lb.t_w2_b,   (size_t)expert * lo.len_w2_b,   dst + lo.off_w2_b,   lo.len_w2_b},
            {lb.t_w2_sc,  (size_t)expert * lo.len_w2_sc,  dst + lo.off_w2_sc,  lo.len_w2_sc},
            {lb.t_w2_mn,  (size_t)expert * lo.len_w2_mn,  dst + lo.off_w2_mn,  lo.len_w2_mn},
        };
    }

    uint8_t slot_state(int slot) const {
        return ram_slot_state_ ? ram_slot_state_[slot].load(std::memory_order_acquire) : kSlotReady;
    }

    void assign_slot(int slot, int layer, int expert) {
        if (ram_slot_layer_[slot] >= 0) {
            ram_slot_of_[key_idx(ram_slot_layer_[slot], ram_slot_expert_[slot])] = -1;
        }
        ram_slot_layer_[slot] = layer;
        ram_slot_expert_[slot] = expert;
        ram_slot_touch_[slot] = ++ram_touch_clock_;
        age_rehits_after_load(ram_slot_rehits_, ram_loads_since_aging_);
        ram_slot_rehits_[slot] = 0;
        ram_slot_prefetched_[slot] = 0;
        ram_slot_of_[key_idx(layer, expert)] = slot;
    }

    void load_expert_into_slot(int slot, int layer, int expert) {
        uint8_t* dst = ram_pool_data() + static_cast<size_t>(slot) * slot_stride_;
        try {
            st_->pread_batch(expert_slice_requests(layer, expert, dst), kExpertReadThreads, expert_reads_direct());
        } catch (...) {
            if (ram_slot_layer_[slot] >= 0) {
                const size_t k = key_idx(ram_slot_layer_[slot], ram_slot_expert_[slot]);
                if (ram_slot_of_[k] == slot) ram_slot_of_[k] = -1;
            }
            ram_slot_layer_[slot] = -1;
            ram_slot_expert_[slot] = -1;
            ram_slot_prefetched_[slot] = 0;
            if (ram_slot_state_) ram_slot_state_[slot].store(kSlotFailed, std::memory_order_release);
            throw;
        }
        ram_slot_prefetched_[slot] = 0;
        if (ram_slot_state_) ram_slot_state_[slot].store(kSlotReady, std::memory_order_release);
    }

    bool wait_slot_loaded(int slot) {
        if (slot_state(slot) == kSlotLoading) {
            std::unique_lock<std::mutex> lk(prefetch_mu_);
            prefetch_cv_.wait(lk, [&] { return slot_state(slot) != kSlotLoading; });
        }
        return slot_state(slot) == kSlotReady;
    }

    void drain_prefetch() {
        std::unique_lock<std::mutex> lk(prefetch_mu_);
        prefetch_cv_.wait(lk, [&] { return prefetch_queue_.empty() && prefetch_inflight_ == 0; });
    }

    void prefetch_worker() {
        cudaSetDevice(prefetch_device_);
        std::unique_lock<std::mutex> lk(prefetch_mu_);
        for (;;) {
            prefetch_cv_.wait(lk, [&] { return prefetch_stop_ || !prefetch_queue_.empty(); });
            if (prefetch_queue_.empty()) return;
            const PrefetchJob job = prefetch_queue_.front();
            prefetch_queue_.erase(prefetch_queue_.begin());
            ++prefetch_inflight_;
            lk.unlock();
            uint8_t state = kSlotReady;
            try {
                if (job.wait_ev) check_cuda(cudaEventSynchronize(job.wait_ev), "prefetch_wait_slot");
                uint8_t* dst = ram_pool_data() + static_cast<size_t>(job.slot) * slot_stride_;
                st_->pread_batch(expert_slice_requests(job.layer, job.expert, dst), kExpertReadThreads, expert_reads_direct());
            } catch (...) {
                state = kSlotFailed;
            }
            lk.lock();
            ram_slot_state_[job.slot].store(state, std::memory_order_release);
            --prefetch_inflight_;
            prefetch_cv_.notify_all();
        }
    }

    void start_prefetch_thread() {
        stop_prefetch_thread();
        expert_usage_.reset();
        prefetch_enabled_ = expert_prefetch() && bounded_ram_mode_ &&
                            num_ram_slots_ > 0;
        ram_slot_state_.reset(new std::atomic<uint8_t>[static_cast<size_t>(std::max(1, num_ram_slots_))]);
        for (int i = 0; i < std::max(1, num_ram_slots_); ++i) ram_slot_state_[i].store(kSlotReady);
        ram_slot_prefetched_.assign((size_t)num_ram_slots_, 0);
        if (!prefetch_enabled_) return;
        prefetch_stop_ = false;
        if (cudaGetDevice(&prefetch_device_) != cudaSuccess) prefetch_device_ = 0;
        try {
            prefetch_thread_ = std::thread([this] { prefetch_worker(); });
        } catch (const std::system_error&) {
            prefetch_enabled_ = false;
        }
    }

    void stop_prefetch_thread() noexcept {
        {
            std::lock_guard<std::mutex> lk(prefetch_mu_);
            prefetch_stop_ = true;
            prefetch_cv_.notify_all();
        }
        if (prefetch_thread_.joinable()) prefetch_thread_.join();
        prefetch_queue_.clear();
        prefetch_inflight_ = 0;
        prefetch_enabled_ = false;
    }

    void issue_next_layer_prefetch() {
        if (!prefetch_enabled_) return;
        const int next = layer_schedule_.next_layer();
        if (next < 0 || next >= num_layers_) return;
        const std::vector<int>& want = expert_usage_.last_visit(next);
        if (want.empty()) return;
        const size_t cap = std::max<size_t>(1, static_cast<size_t>(num_ram_slots_) / 2);
        auto is_target = [&](int i) {
            if (ram_slot_layer_[i] != next) return false;
            for (int e : want)
                if (ram_slot_expert_[i] == e) return true;
            return false;
        };
        auto layer_at = [&](int i) { return ram_slot_layer_[i]; };
        auto touch_at = [&](int i) { return ram_slot_touch_[i]; };
        const bool lru = lru_eviction();
        auto rehits_at = [&](int i) { return lru ? 0u : ram_slot_rehits_[i]; };
        std::vector<PrefetchJob> jobs;
        for (int e : want) {
            if (jobs.size() >= cap) break;
            if (e < 0 || e >= E_ || ram_slot_of_[key_idx(next, e)] >= 0) continue;
            const int victim = select_expert_victim(num_ram_slots_, eviction_schedule(), layer_at, touch_at, rehits_at, [&](int i) {
                return (ram_slot_cpu_pin_.empty() || !ram_slot_cpu_pin_[i]) && slot_state(i) == kSlotReady && !is_target(i);
            });
            if (victim < 0) break;
            PrefetchJob job;
            job.slot = victim;
            job.layer = next;
            job.expert = e;
            job.wait_ev = ram_slot_busy_[victim] ? ram_slot_done_ev_[victim] : nullptr;
            assign_slot(victim, next, e);
            ram_slot_prefetched_[victim] = 1;
            ram_slot_state_[victim].store(kSlotLoading, std::memory_order_release);
            jobs.push_back(job);
        }
        if (jobs.empty()) return;
        stats_.prefetch_issued += jobs.size();
        std::lock_guard<std::mutex> lk(prefetch_mu_);
        prefetch_queue_.insert(prefetch_queue_.end(), jobs.begin(), jobs.end());
        prefetch_cv_.notify_all();
    }

    void maybe_decay_hit_counts() {
        ++decode_step_clock_;
        const uint64_t period = TierLfuAgedLruPolicy::decay_period(num_vram_slots_);
        if ((decode_step_clock_ % period) != 0u) return;
        TierLfuAgedLruPolicy::decay(hit_counts_);
        for (int s = 0; s < num_vram_slots_; ++s) {
            auto& slot = slots_[s];
            if (slot.layer < 0) continue;
            const uint64_t count = std::max<uint64_t>(1u, hit_counts_[key_idx(slot.layer, slot.expert)]);
            slot.score = TierLfuAgedLruPolicy::expert_score(static_cast<uint32_t>(count));
            const uint64_t r = TierLfuAgedLruPolicy::rank(slot.score, slot.last_step, num_vram_slots_);
            vram_victim_sel_.set_entry_unchecked(s, r, slot.last_step);
        }
        vram_victim_sel_.rebuild();
        ++stats_.lfu_decays;
        if (!freq_profile_path_.empty()) {
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::seconds>(now - last_profile_save_).count() >= 30) {
                last_profile_save_ = now;
                try { save_freq_profile(); } catch (...) {}
            }
        }
    }

    // Pack one expert into contiguous ExpertBlobLayout at `dst` (for H2D DMA or RAM LRU).
    void pack_expert_blob(int layer, int expert, uint8_t* dst) {
        const auto& lb = layers_[layer];
        const auto& lo = lb.layout;
        // If bounded RAM LRU is active, serve from RAM or load from NVMe into LRU slot
        if (bounded_ram_mode_ && num_ram_slots_ > 0) {
            const int rs = ensure_ram_expert(layer, expert);
            std::memcpy(dst, ram_pool_data() + static_cast<size_t>(rs) * slot_stride_, lo.total_bytes);
            return;
        }
        read_expert_blob(lb, expert, dst);
    }

    // Build zero-copy ExpertWeightView for CpuMoeExecutor (either direct mmap or bounded RAM LRU slot).
    ExpertWeightView get_cpu_expert_view(int layer, int expert, std::vector<uint8_t>& fallback_buf, int* out_ram_slot = nullptr) {
        if (out_ram_slot) *out_ram_slot = -1;
        const auto& lb = layers_[layer];
        const auto& lo = lb.layout;
        ExpertWeightView vw{};
        vw.kind = lo.kind;
        if (lo.kind == MoeQuantKind::NVFP4) {
            vw.w13_gscale = lb.h_w13_gscale[expert];
            vw.w2_gscale = lb.h_w2_gscale[expert];
        }

        if (!bounded_ram_mode_ && lb.p_w13_a != nullptr) {
            // Zero-copy direct view into mmap'd SafetensorsFile!
            vw.w13_a = lb.p_w13_a + (size_t)expert * lo.len_w13_a;
            vw.w13_b = lb.p_w13_b ? (lb.p_w13_b + (size_t)expert * lo.len_w13_b) : nullptr;
            vw.w13_sc_f16 = lb.p_w13_sc ? reinterpret_cast<const uint16_t*>(lb.p_w13_sc + (size_t)expert * lo.len_w13_sc) : nullptr;
            vw.w13_mn_f16 = lb.p_w13_mn ? reinterpret_cast<const uint16_t*>(lb.p_w13_mn + (size_t)expert * lo.len_w13_mn) : nullptr;
            vw.w2_a = lb.p_w2_a + (size_t)expert * lo.len_w2_a;
            vw.w2_b = lb.p_w2_b ? (lb.p_w2_b + (size_t)expert * lo.len_w2_b) : nullptr;
            vw.w2_sc_f16 = lb.p_w2_sc ? reinterpret_cast<const uint16_t*>(lb.p_w2_sc + (size_t)expert * lo.len_w2_sc) : nullptr;
            vw.w2_mn_f16 = lb.p_w2_mn ? reinterpret_cast<const uint16_t*>(lb.p_w2_mn + (size_t)expert * lo.len_w2_mn) : nullptr;
            return vw;
        }

        // Bounded RAM LRU (Tier 3 NVMe -> Tier 2 RAM)
        const uint8_t* blob = nullptr;
        if (bounded_ram_mode_ && num_ram_slots_ > 0) {
            const int rs = ensure_ram_expert(layer, expert);
            if (out_ram_slot) *out_ram_slot = rs;
            blob = ram_pool_data() + static_cast<size_t>(rs) * slot_stride_;
        } else {
            fallback_buf.resize(lo.total_bytes);
            pack_expert_blob(layer, expert, fallback_buf.data());
            blob = fallback_buf.data();
        }

        vw.w13_a = blob + lo.off_w13_a;
        vw.w13_b = lo.len_w13_b ? (blob + lo.off_w13_b) : nullptr;
        vw.w13_sc_f16 = lo.len_w13_sc ? reinterpret_cast<const uint16_t*>(blob + lo.off_w13_sc) : nullptr;
        vw.w13_mn_f16 = lo.len_w13_mn ? reinterpret_cast<const uint16_t*>(blob + lo.off_w13_mn) : nullptr;
        vw.w2_a = blob + lo.off_w2_a;
        vw.w2_b = lo.len_w2_b ? (blob + lo.off_w2_b) : nullptr;
        vw.w2_sc_f16 = lo.len_w2_sc ? reinterpret_cast<const uint16_t*>(blob + lo.off_w2_sc) : nullptr;
        vw.w2_mn_f16 = lo.len_w2_mn ? reinterpret_cast<const uint16_t*>(blob + lo.off_w2_mn) : nullptr;
        return vw;
    }

    // Launch GPU computation for one packed expert at `d_blob` on `stream`.
    // Uses direct quantized kernel for M <= 8, and dequant + cuBLAS BF16 Tensor Cores for M > 8!
    void launch_gpu_expert_blob(
        int layer, int expert, const uint8_t* d_blob,
        const __nv_bfloat16* x, const int32_t* d_tok_idx, const float* d_gammas,
        int M,
        float* d_act_f32, float* d_out_fp32,
        __nv_bfloat16* d_w13_bf16, __nv_bfloat16* d_w2_bf16,
        __nv_bfloat16* d_exp_x, __nv_bfloat16* d_exp_gu,
        __nv_bfloat16* d_exp_act, __nv_bfloat16* d_exp_down,
        cublasHandle_t cublas, cudaStream_t stream) const
    {
        const auto& lb = layers_[layer];
        const auto& lo = lb.layout;
        if (M <= 8) {
            if (lo.kind == MoeQuantKind::Q3_G64) {
                launch_moe_single_expert_q3(
                    x, d_tok_idx, d_gammas,
                    d_blob + lo.off_w13_a, d_blob + lo.off_w13_b,
                    reinterpret_cast<const __half*>(d_blob + lo.off_w13_sc),
                    reinterpret_cast<const __half*>(d_blob + lo.off_w13_mn),
                    d_blob + lo.off_w2_a, d_blob + lo.off_w2_b,
                    reinterpret_cast<const __half*>(d_blob + lo.off_w2_sc),
                    reinterpret_cast<const __half*>(d_blob + lo.off_w2_mn),
                    d_act_f32, d_out_fp32, M, D_, inter_, gate_cap_, up_cap_, stream);
            } else if (lo.kind == MoeQuantKind::Q2_G64) {
                launch_moe_single_expert_q2(
                    x, d_tok_idx, d_gammas,
                    d_blob + lo.off_w13_a,
                    reinterpret_cast<const __half*>(d_blob + lo.off_w13_sc),
                    reinterpret_cast<const __half*>(d_blob + lo.off_w13_mn),
                    d_blob + lo.off_w2_a,
                    reinterpret_cast<const __half*>(d_blob + lo.off_w2_sc),
                    reinterpret_cast<const __half*>(d_blob + lo.off_w2_mn),
                    d_act_f32, d_out_fp32, M, D_, inter_, gate_cap_, up_cap_, stream);
            } else if (lo.kind == MoeQuantKind::NVFP4) {
                launch_moe_single_expert_nvfp4(
                    x, d_tok_idx, d_gammas,
                    d_blob + lo.off_w13_a, d_blob + lo.off_w13_b, lb.h_w13_gscale[expert],
                    d_blob + lo.off_w2_a, d_blob + lo.off_w2_b, lb.h_w2_gscale[expert],
                    d_act_f32, d_out_fp32, M, D_, inter_, gate_cap_, up_cap_, stream);
            } else {
                launch_moe_single_expert_mxfp8(
                    x, d_tok_idx, d_gammas,
                    d_blob + lo.off_w13_a, d_blob + lo.off_w13_b,
                    d_blob + lo.off_w2_a, d_blob + lo.off_w2_b,
                    d_act_f32, d_out_fp32, M, D_, inter_, gate_cap_, up_cap_, stream);
            }
            return;
        }

        // Prefill / larger batch (M > 8): dequant to BF16 ONCE + cuBLAS BF16 Tensor Cores!
        // When M > max_T_ (e.g. depth-first mega-batch prefill), chunk token rows into max_T_
        // slices so d_exp_x/gu/act/down never overflow while W13/W2 are still dequantized once.
        if (lo.kind == MoeQuantKind::Q3_G64) {
            launch_dequant_q3_matrix(
                d_blob + lo.off_w13_a, d_blob + lo.off_w13_b,
                reinterpret_cast<const __half*>(d_blob + lo.off_w13_sc),
                reinterpret_cast<const __half*>(d_blob + lo.off_w13_mn),
                0, d_w13_bf16, 2 * inter_, D_, stream);
            launch_dequant_q3_matrix(
                d_blob + lo.off_w2_a, d_blob + lo.off_w2_b,
                reinterpret_cast<const __half*>(d_blob + lo.off_w2_sc),
                reinterpret_cast<const __half*>(d_blob + lo.off_w2_mn),
                0, d_w2_bf16, D_, inter_, stream);
        } else if (lo.kind == MoeQuantKind::Q2_G64) {
            launch_dequant_q2_matrix(
                d_blob + lo.off_w13_a,
                reinterpret_cast<const __half*>(d_blob + lo.off_w13_sc),
                reinterpret_cast<const __half*>(d_blob + lo.off_w13_mn),
                0, d_w13_bf16, 2 * inter_, D_, stream);
            launch_dequant_q2_matrix(
                d_blob + lo.off_w2_a,
                reinterpret_cast<const __half*>(d_blob + lo.off_w2_sc),
                reinterpret_cast<const __half*>(d_blob + lo.off_w2_mn),
                0, d_w2_bf16, D_, inter_, stream);
        } else if (lo.kind == MoeQuantKind::MXFP8) {
            launch_dequant_mxfp8_matrix(d_blob + lo.off_w13_a, d_blob + lo.off_w13_b, 0, d_w13_bf16, 2 * inter_, D_, stream);
            launch_dequant_mxfp8_matrix(d_blob + lo.off_w2_a, d_blob + lo.off_w2_b, 0, d_w2_bf16, D_, inter_, stream);
        } else {
            // NVFP4 single-expert fallback: chunk M to fit d_act_f32 capacity safely (moe_single_nvfp4_w2 uses atomicAdd).
            const int cap_m = (act_f32_cap_rows_ > 0)
                                  ? act_f32_cap_rows_
                                  : std::max(1, std::min(max_T_, 16) * std::max(1, K_));
            for (int off = 0; off < M; off += cap_m) {
                const int ch = std::min(cap_m, M - off);
                launch_moe_single_expert_nvfp4(
                    x, d_tok_idx + off, d_gammas + off,
                    d_blob + lo.off_w13_a, d_blob + lo.off_w13_b, lb.h_w13_gscale[expert],
                    d_blob + lo.off_w2_a, d_blob + lo.off_w2_b, lb.h_w2_gscale[expert],
                    d_act_f32, d_out_fp32, ch, D_, inter_, gate_cap_, up_cap_, stream);
            }
            return;
        }
        const int slice_cap = std::max(1, max_T_);
        for (int off = 0; off < M; off += slice_cap) {
            const int ch = std::min(slice_cap, M - off);
            launch_gather_bf16(x, d_tok_idx + off, d_exp_x, ch, D_, stream);
            {
                float alpha = 1.0f, beta = 0.0f;
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             2 * inter_, ch, D_, &alpha,
                             d_w13_bf16, CUDA_R_16BF, D_,
                             d_exp_x, CUDA_R_16BF, D_, &beta,
                             d_exp_gu, CUDA_R_16BF, 2 * inter_,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
            launch_swiglu_softcap_bf16(d_exp_gu, d_gammas + off, d_exp_act, ch, inter_, gate_cap_, up_cap_, stream);
            {
                float alpha = 1.0f, beta = 0.0f;
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             D_, ch, inter_, &alpha,
                             d_w2_bf16, CUDA_R_16BF, inter_,
                             d_exp_act, CUDA_R_16BF, inter_, &beta,
                             d_exp_down, CUDA_R_16BF, D_,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
            launch_scatter_add_bf16_to_fp32(d_exp_down, d_tok_idx + off, d_out_fp32, ch, D_, stream);
        }
    }

    int select_eviction_slot(uint64_t candidate_key, uint64_t candidate_score) {
        if (num_vram_slots_ <= 0) return -1;
        int free_slot = vram_victim_sel_.peek_free_slot();
        if (free_slot >= 0) return free_slot;
        uint64_t best_rank = 0;
        uint64_t best_step = 0;
        int victim = vram_victim_sel_.peek_min(&best_rank, &best_step);
        if (victim < 0) return -1;
        const uint64_t victim_score = slots_[victim].score;
        if (best_step == 0) {
            return candidate_score >= victim_score ? victim : -1;
        }
        const uint64_t admission_rank = TierLfuAgedLruPolicy::rank(candidate_score, decode_step_clock_, num_vram_slots_);
        const uint64_t hysteresis = 3u * static_cast<uint64_t>(std::max(1, num_vram_slots_));
        const uint64_t threshold = (best_rank > std::numeric_limits<uint64_t>::max() - hysteresis)
                                     ? std::numeric_limits<uint64_t>::max()
                                     : best_rank + hysteresis;
        if (admission_rank <= threshold) return -1;
        bool admitted = vram_ghost_.should_admit(candidate_key, candidate_score, victim_score);
        stats_.ghost_hits = vram_ghost_.ghost_hits();
        stats_.scan_rejections = vram_ghost_.scan_rejections();
        return admitted ? victim : -1;
    }

    void update_vram_slot_heap(int slot) {
        if (slot < 0 || slot >= num_vram_slots_) return;
        const auto& sl = slots_[slot];
        if (sl.layer < 0) return;
        const uint64_t r = TierLfuAgedLruPolicy::rank(sl.score, sl.last_step, num_vram_slots_);
        vram_victim_sel_.upsert(slot, r, sl.last_step);
    }

public:
    MoeTierManager() = default;
    ~MoeTierManager() { release(); }

    MoeTierManager(const MoeTierManager&) = delete;
    MoeTierManager& operator=(const MoeTierManager&) = delete;

    void set_freq_profile(const std::string& path, uint64_t model_fingerprint) {
        freq_profile_path_ = path;
        freq_profile_fingerprint_ = model_fingerprint;
    }

    bool save_freq_profile() const {
        if (freq_profile_path_.empty() || decode_profile_counts_.empty() || num_layers_ <= 0 || E_ <= 0) return false;
        ExpertFreqProfileData data;
        data.model_fingerprint = freq_profile_fingerprint_;
        data.num_layers = static_cast<uint32_t>(num_layers_);
        data.num_experts = static_cast<uint32_t>(E_);
        for (int l = 0; l < num_layers_; ++l) {
            for (int e = 0; e < E_; ++e) {
                uint32_t c = decode_profile_counts_[key_idx(l, e)];
                if (c > 0u) {
                    data.entries.push_back(ExpertFreqEntry{
                        static_cast<uint32_t>(l),
                        static_cast<uint32_t>(e),
                        c
                    });
                }
            }
        }
        return save_expert_freq_profile(freq_profile_path_, data);
    }

    void release() noexcept {
        stop_prefetch_thread();
        ram_slot_state_.reset();
        if (initialized_ && !freq_profile_path_.empty() && decode_step_clock_ > 0) {
            try { save_freq_profile(); } catch (...) {}
        }
        for (size_t i = 0; i < ram_slot_done_ev_.size(); ++i) {
            if (ram_slot_done_ev_[i]) {
                if (i < ram_slot_busy_.size() && ram_slot_busy_[i]) {
                    cudaEventSynchronize(ram_slot_done_ev_[i]);
                }
                cudaEventDestroy(ram_slot_done_ev_[i]);
            }
        }
        ram_slot_done_ev_.clear();
        ram_slot_busy_.clear();
        if (ram_pool_pinned_) { cudaFreeHost(ram_pool_pinned_); ram_pool_pinned_ = nullptr; }
        ram_pool_dev_ = nullptr;
        ram_pool_.clear();
        for (auto& sl : slots_) {
            if (sl.done_ev) { cudaEventDestroy(sl.done_ev); sl.done_ev = nullptr; }
        }
        slots_.clear();
        if (d_vram_pool_) { cudaFree(d_vram_pool_); d_vram_pool_ = nullptr; }
        for (int b = 0; b < kStageBufs; ++b) {
            if (h_stage_[b]) { cudaFreeHost(h_stage_[b]); h_stage_[b] = nullptr; }
            if (d_stage_[b]) { cudaFree(d_stage_[b]); d_stage_[b] = nullptr; }
            if (copy_done_ev_[b]) { cudaEventDestroy(copy_done_ev_[b]); copy_done_ev_[b] = nullptr; }
            if (comp_done_ev_[b]) { cudaEventDestroy(comp_done_ev_[b]); comp_done_ev_[b] = nullptr; }
            stage_copy_pending_[b] = false;
            stage_comp_pending_[b] = false;
        }
        if (copy_stream_) { cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
        if (h_x_bf16_) { cudaFreeHost(h_x_bf16_); h_x_bf16_ = nullptr; }
        if (h_cpu_out_fp32_) { cudaFreeHost(h_cpu_out_fp32_); h_cpu_out_fp32_ = nullptr; }
        if (d_cpu_out_fp32_) { cudaFree(d_cpu_out_fp32_); d_cpu_out_fp32_ = nullptr; }
        if (h_topk_ids_) { cudaFreeHost(h_topk_ids_); h_topk_ids_ = nullptr; }
        if (h_topk_wts_) { cudaFreeHost(h_topk_wts_); h_topk_wts_ = nullptr; }
        if (h_packed_tok_) { cudaFreeHost(h_packed_tok_); h_packed_tok_ = nullptr; }
        if (h_packed_wt_) { cudaFreeHost(h_packed_wt_); h_packed_wt_ = nullptr; }
        mega_topk_ids_.clear();
        mega_topk_wts_.clear();
        mega_packed_tok_.clear();
        mega_packed_wt_.clear();
        bounded_ram_mode_ = false;
        num_ram_slots_ = 0;
        initialized_ = false;
    }

    bool active() const { return initialized_; }
    int num_vram_slots() const { return num_vram_slots_; }
    int num_ram_slots() const { return num_ram_slots_; }
    int populated_vram_slots() const {
        int n = 0;
        for (const auto& sl : slots_) if (sl.layer >= 0) ++n;
        return n;
    }
    int populated_ram_slots() const {
        int n = 0;
        for (int l : ram_slot_layer_) if (l >= 0) ++n;
        return n;
    }
    int cpu_pcie_threshold() const { return cpu_pcie_threshold_; }
    const TierManagerStats& stats() const { return stats_; }
    void reset_stats() {
        stats_ = TierManagerStats{};
        vram_ghost_.reset_counters();
    }
    bool bounded_ram_mode() const { return bounded_ram_mode_; }
    bool ram_pool_is_pinned() const { return ram_pool_pinned_ != nullptr; }
    bool uva_zerocopy_available() const { return ram_pool_dev_ != nullptr; }
    void set_uva_zerocopy(bool enabled) { enable_uva_zerocopy_ = enabled; }
    /**
     * Integrated-GPU mode (unified memory): experts live in one mapped host pool that kernels read
     * in place, with no separate device pool and no host-to-device copies.
     */
    void set_integrated_memory(bool enabled) { integrated_memory_ = enabled; }
    bool integrated_memory() const { return integrated_memory_; }
    /** Schedule the victim choice uses: the learned one, or an empty one under plain LRU eviction. */
    const LayerScheduleTracker& eviction_schedule() const {
        static const LayerScheduleTracker kNone;
        return lru_eviction() ? kNone : layer_schedule_;
    }
    /** Forces O_DIRECT expert loads on or off; they apply only on integrated memory. */
    void set_expert_direct_io(bool enabled) { direct_mode_ = enabled ? 1 : 0; }
    /**
     * Whether expert loads bypass the page cache (O_DIRECT): only on integrated memory, and only when
     * WARPGRID_EXPERT_DIRECT_IO=1 or set_expert_direct_io(true) asks for it. Off by default.
     */
    bool expert_reads_direct() const {
        if (!integrated_memory_) return false;
        const int env = env_switch("WARPGRID_EXPERT_DIRECT_IO", -1);
        return env >= 0 ? env > 0 : direct_mode_ > 0;
    }
    /** Forces the next-layer expert prefetch on or off. */
    void set_expert_prefetch(bool enabled) { prefetch_mode_ = enabled ? 1 : 0; }
    /** Whether expert prefetch runs: WARPGRID_EXPERT_PREFETCH, else set_expert_prefetch. Off by default. */
    bool expert_prefetch() const {
        const int env = env_switch("WARPGRID_EXPERT_PREFETCH", -1);
        if (env >= 0) return env > 0;
        return prefetch_mode_ > 0;
    }
    /** Reads an integer switch from the environment, returning fallback when it is unset or empty. */
    static int env_switch(const char* name, int fallback) {
        const char* v = std::getenv(name);
        return (v != nullptr && *v != '\0') ? std::atoi(v) : fallback;
    }
    /** Forces the loop-aware eviction schedule for RAM expert slots on or off. */
    void set_expert_loop_eviction(bool enabled) { loop_eviction_mode_ = enabled ? 1 : 0; }
    /**
     * Whether RAM expert slots use plain least-recently-used eviction instead of the loop-aware schedule:
     * WARPGRID_EXPERT_EVICT=lru or =loop, else set_expert_loop_eviction. LRU by default.
     */
    bool lru_eviction() const {
        const char* v = std::getenv("WARPGRID_EXPERT_EVICT");
        if (v != nullptr && std::strcmp(v, "lru") == 0) return true;
        if (v != nullptr && std::strcmp(v, "loop") == 0) return false;
        return loop_eviction_mode_ <= 0;
    }
    void set_host_mem_available_bytes(size_t bytes) { host_mem_available_bytes_ = bytes; }
    void set_max_vram_slots(int cap) { max_vram_slots_cap_ = cap; }
    // Read-only startup calibration / pool shape (for the dashboard runtime profile).
    double cal_h2d_ms() const { return cal_h2d_ms_; }
    double cal_cpu_m1_ms() const { return cal_cpu_m1_ms_; }
    double cal_cpu_m4_ms() const { return cal_cpu_m4_ms_; }
    bool auto_cpu_pcie_split() const { return auto_cpu_pcie_split_; }
    int vram_pool_slots() const { return num_vram_slots_; }
    int total_experts() const { return num_layers_ * E_; }
    int cpu_threads() const { return cpu_exec_ ? cpu_exec_->num_threads() : 0; }

    // Register all layers' safetensors metadata without loading expert weights to VRAM yet.
    void register_layers(const SafetensorsFile* st, int num_layers, int E, int D, int inter, int K,
                         int max_T, float gate_cap, float up_cap,
                         int loop_core_start, int loop_core_end, int loop_num_passes) {
        st_ = st;
        num_layers_ = num_layers;
        E_ = E;
        D_ = D;
        inter_ = inter;
        K_ = K;
        max_T_ = max_T;
        gate_cap_ = gate_cap;
        up_cap_ = up_cap;

        layers_.clear();
        layers_.resize(num_layers);
        slot_stride_ = 0;

        for (int i = 0; i < num_layers; ++i) {
            auto& lb = layers_[i];
            lb.layer_id = i;
            lb.E = E;
            lb.visit_weight = (i >= loop_core_start && i < loop_core_end) ? loop_num_passes : 1;
            std::string p = "model.llm.layers." + std::to_string(i) + ".mlp.experts.";

            if (st_->has(p + "w13_q3_lo")) {
                lb.layout = ExpertBlobLayout::make(MoeQuantKind::Q3_G64, D, inter);
                lb.t_w13_a  = p + "w13_q3_lo";
                lb.t_w13_b  = p + "w13_q3_hi";
                lb.t_w13_sc = p + "w13_q3_scale";
                lb.t_w13_mn = p + "w13_q3_min";
                lb.t_w2_a   = p + "w2_q3_lo";
                lb.t_w2_b   = p + "w2_q3_hi";
                lb.t_w2_sc  = p + "w2_q3_scale";
                lb.t_w2_mn  = p + "w2_q3_min";
            } else if (st_->has(p + "w13_q2_weight")) {
                lb.layout = ExpertBlobLayout::make(MoeQuantKind::Q2_G64, D, inter);
                lb.t_w13_a  = p + "w13_q2_weight";
                lb.t_w13_sc = p + "w13_q2_scale";
                lb.t_w13_mn = p + "w13_q2_min";
                lb.t_w2_a   = p + "w2_q2_weight";
                lb.t_w2_sc  = p + "w2_q2_scale";
                lb.t_w2_mn  = p + "w2_q2_min";
            } else if (st_->info(p + "w13_weight").dtype == "F8_E4M3") {
                lb.layout = ExpertBlobLayout::make(MoeQuantKind::MXFP8, D, inter);
                lb.t_w13_a = p + "w13_weight";
                lb.t_w13_b = p + "w13_weight_scale";
                lb.t_w2_a  = p + "w2_weight";
                lb.t_w2_b  = p + "w2_weight_scale";
            } else {
                lb.layout = ExpertBlobLayout::make(MoeQuantKind::NVFP4, D, inter);
                lb.t_w13_a = p + "w13_weight";
                lb.t_w13_b = p + "w13_weight_scale";
                lb.t_w2_a  = p + "w2_weight";
                lb.t_w2_b  = p + "w2_weight_scale";
                std::vector<uint8_t> a13_raw, d13_raw, a2_raw, d2_raw;
                st_->load_to_host(p + "w13_weight_amax", a13_raw);
                st_->load_to_host(p + "w13_weight_outer_scale_denominator", d13_raw);
                st_->load_to_host(p + "w2_weight_amax", a2_raw);
                st_->load_to_host(p + "w2_weight_outer_scale_denominator", d2_raw);
                const float* a13 = reinterpret_cast<const float*>(a13_raw.data());
                const float* a2 = reinterpret_cast<const float*>(a2_raw.data());
                float d13 = *reinterpret_cast<const float*>(d13_raw.data());
                float d2 = *reinterpret_cast<const float*>(d2_raw.data());
                lb.h_w13_gscale.resize(E);
                lb.h_w2_gscale.resize(E);
                for (int e = 0; e < E; ++e) {
                    lb.h_w13_gscale[e] = a13[e] / d13;
                    lb.h_w2_gscale[e] = a2[e] / d2;
                }
            }

            lb.p_w13_a  = lb.t_w13_a.empty()  ? nullptr : st_->tensor_ptr(lb.t_w13_a);
            lb.p_w13_b  = lb.t_w13_b.empty()  ? nullptr : st_->tensor_ptr(lb.t_w13_b);
            lb.p_w13_sc = lb.t_w13_sc.empty() ? nullptr : st_->tensor_ptr(lb.t_w13_sc);
            lb.p_w13_mn = lb.t_w13_mn.empty() ? nullptr : st_->tensor_ptr(lb.t_w13_mn);
            lb.p_w2_a   = lb.t_w2_a.empty()   ? nullptr : st_->tensor_ptr(lb.t_w2_a);
            lb.p_w2_b   = lb.t_w2_b.empty()   ? nullptr : st_->tensor_ptr(lb.t_w2_b);
            lb.p_w2_sc  = lb.t_w2_sc.empty()  ? nullptr : st_->tensor_ptr(lb.t_w2_sc);
            lb.p_w2_mn  = lb.t_w2_mn.empty()  ? nullptr : st_->tensor_ptr(lb.t_w2_mn);

            slot_stride_ = std::max(slot_stride_, lb.layout.total_bytes);
        }
    }

    void set_act_f32_cap_rows(int rows) { act_f32_cap_rows_ = rows; }

    size_t total_model_expert_bytes() const {
        size_t sum = 0;
        for (const auto& lb : layers_) sum += (size_t)lb.E * lb.layout.total_bytes;
        return sum;
    }

    void allocate_ram_pool(size_t pool_budget, const char* budget_flag) {
        const int total_experts = num_layers_ * E_;
        const size_t slots_fit = pool_budget / slot_stride_;
        if (slots_fit == 0) {
            throw std::runtime_error(
                std::string(budget_flag) + " (" + std::to_string((double)pool_budget / (1024.0 * 1024.0 * 1024.0)) +
                " GiB) is too small to hold even 1 MoE expert slot (" +
                std::to_string((double)slot_stride_ / (1024.0 * 1024.0)) + " MiB)");
        }
        bounded_ram_mode_ = true;
        num_ram_slots_ = static_cast<int>(std::min<size_t>(slots_fit, static_cast<size_t>(total_experts)));
        const size_t total_ram_bytes = static_cast<size_t>(num_ram_slots_) * slot_stride_;
        cudaError_t pin_status = cudaHostAlloc(&ram_pool_pinned_, total_ram_bytes, cudaHostAllocMapped);
        if (pin_status != cudaSuccess) {
            ram_pool_pinned_ = nullptr;
            cudaGetLastError();
            ram_pool_.resize(total_ram_bytes);
        } else {
            int device = 0;
            int can_map = 0;
            if (cudaGetDevice(&device) == cudaSuccess &&
                cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device) == cudaSuccess &&
                can_map != 0) {
                cudaError_t map_status = cudaHostGetDevicePointer(&ram_pool_dev_, ram_pool_pinned_, 0);
                if (map_status != cudaSuccess) {
                    ram_pool_dev_ = nullptr;
                    cudaGetLastError();
                }
            }
        }
        ram_slot_layer_.assign((size_t)num_ram_slots_, -1);
        ram_slot_expert_.assign((size_t)num_ram_slots_, -1);
        ram_slot_touch_.assign((size_t)num_ram_slots_, 0);
        ram_slot_rehits_.assign((size_t)num_ram_slots_, 0);
        layer_schedule_.reset();
        ram_slot_of_.assign((size_t)total_experts, -1);
        ram_slot_done_ev_.assign((size_t)num_ram_slots_, nullptr);
        ram_slot_busy_.assign((size_t)num_ram_slots_, 0);
        ram_slot_cpu_pin_.assign((size_t)num_ram_slots_, 0);
        start_prefetch_thread();
    }

    // Allocate fixed-size VRAM slot pool (after dense weights, KV cache, workspace, and DFlash2 are allocated!),
    // allocate 2-slot pinned staging ring, optional bounded RAM LRU pool, and pre-warm hot loop-core experts.
    void finalize_allocations(double vram_budget_gb, double ram_budget_gb,
                              int cpu_threads, int cpu_max_m_override,
                              cudaStream_t compute_stream) {
        if (slot_stride_ == 0) return;

        // Allocate 2-slot double-buffered pinned host + VRAM staging ring (~2 x 3.5-8 MB)
        check_cuda(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "copy_stream");
        for (int b = 0; b < kStageBufs; ++b) {
            check_cuda(cudaHostAlloc(&h_stage_[b], slot_stride_, cudaHostAllocWriteCombined), "h_stage");
            check_cuda(cudaMalloc(&d_stage_[b], slot_stride_), "d_stage");
            check_cuda(cudaEventCreateWithFlags(&copy_done_ev_[b], cudaEventDisableTiming), "copy_ev");
            check_cuda(cudaEventCreateWithFlags(&comp_done_ev_[b], cudaEventDisableTiming), "comp_ev");
        }

        // Pinned host buffers for overlapped GPU + CPU MoE (at least 4 rows for M=4 startup calibration)
        const int host_t_cap = std::max(max_T_, 4);
        check_cuda(cudaHostAlloc(&h_x_bf16_, (size_t)host_t_cap * D_ * sizeof(uint16_t), cudaHostAllocDefault), "h_x");
        check_cuda(cudaHostAlloc(&h_cpu_out_fp32_, (size_t)host_t_cap * D_ * sizeof(float), cudaHostAllocDefault), "h_cpu_out");
        check_cuda(cudaMalloc(&d_cpu_out_fp32_, (size_t)host_t_cap * D_ * sizeof(float)), "d_cpu_out");
        check_cuda(cudaHostAlloc(&h_topk_ids_, (size_t)max_T_ * K_ * sizeof(int32_t), cudaHostAllocDefault), "h_ids");
        check_cuda(cudaHostAlloc(&h_topk_wts_, (size_t)max_T_ * K_ * sizeof(float), cudaHostAllocDefault), "h_wts");
        check_cuda(cudaHostAlloc(&h_packed_tok_, (size_t)max_T_ * K_ * sizeof(int32_t), cudaHostAllocDefault), "h_ptok");
        check_cuda(cudaHostAlloc(&h_packed_wt_, (size_t)max_T_ * K_ * sizeof(float), cudaHostAllocDefault), "h_pwt");

        size_t free_mem = 0, total_mem = 0;
        check_cuda(cudaMemGetInfo(&free_mem, &total_mem), "MemGetInfo");
        ExpertPoolInputs pool_in;
        pool_in.integrated = integrated_memory_;
        pool_in.total_bytes = total_mem;
        pool_in.free_bytes = free_mem;
        pool_in.mem_available_bytes = host_mem_available_bytes_;
        pool_in.requested_gb = vram_budget_gb;
        const size_t avail_for_pool = integrated_memory_ ? 0 : plan_expert_pool_bytes(pool_in);

        const int total_experts = num_layers_ * E_;
        num_vram_slots_ = expert_slot_count(avail_for_pool, slot_stride_, total_experts);
        if (max_vram_slots_cap_ >= 0) {
            num_vram_slots_ = std::min(num_vram_slots_, max_vram_slots_cap_);
        }
        if (num_vram_slots_ > 0) {
            check_cuda(cudaMalloc(&d_vram_pool_, (size_t)num_vram_slots_ * slot_stride_), "d_vram_pool");
            slots_.resize(num_vram_slots_);
            for (int s = 0; s < num_vram_slots_; ++s) {
                check_cuda(cudaEventCreateWithFlags(&slots_[s].done_ev, cudaEventDisableTiming), "slot_ev");
            }
        }

        slot_of_.assign((size_t)total_experts, -1);
        hit_counts_.assign((size_t)total_experts, 0);
        decode_profile_counts_.assign((size_t)total_experts, 0);
        vram_victim_sel_.init(num_vram_slots_);
        vram_ghost_.init(static_cast<size_t>(std::max(16, num_vram_slots_ * 2)));
        prefill_warmup_.reset(16u);

        if (integrated_memory_) {
            pool_in.requested_gb = (ram_budget_gb > 0.0) ? ram_budget_gb : vram_budget_gb;
            allocate_ram_pool(plan_expert_pool_bytes(pool_in), "--vram-budget/--ram-budget");
            enable_uva_zerocopy_ = true;
        } else if (ram_budget_gb > 0.0) {
            size_t ram_bytes = static_cast<size_t>(ram_budget_gb * 1024.0 * 1024.0 * 1024.0);
            if (ram_bytes < total_model_expert_bytes()) {
                constexpr size_t kMaxPinnedRamBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
                allocate_ram_pool(std::min(ram_bytes, kMaxPinnedRamBytes), "--ram-budget");
            }
        }
        if (const char* env_uva = std::getenv("WARPGRID_UVA_ZEROCOPY")) {
            if (env_uva[0] == '1') enable_uva_zerocopy_ = true;
            else if (env_uva[0] == '0') enable_uva_zerocopy_ = false;
        }

        cpu_exec_ = std::make_unique<CpuMoeExecutor>(cpu_threads);

        int filled = 0;
        auto load_prewarm_slot = [&](int l, int e, uint32_t seeded_hits) {
            int s = filled++;
            pack_expert_blob(l, e, h_stage_[0]);
            check_cuda(cudaMemcpyAsync(d_vram_pool_ + (size_t)s * slot_stride_,
                                       h_stage_[0], layers_[l].layout.total_bytes,
                                       cudaMemcpyHostToDevice, compute_stream), "prewarm_h2d");
            check_cuda(cudaStreamSynchronize(compute_stream), "prewarm_sync");
            slots_[s].layer = l;
            slots_[s].expert = e;
            slots_[s].score = (seeded_hits > 0u)
                ? TierLfuAgedLruPolicy::expert_score(seeded_hits)
                : 1ULL;
            slots_[s].last_step = seeded_hits > 0u ? 1u : 0u;
            slot_of_[key_idx(l, e)] = s;
            update_vram_slot_heap(s);
        };

        if (!freq_profile_path_.empty() && num_vram_slots_ > 0) {
            ExpertFreqProfileData loaded;
            if (load_expert_freq_profile(freq_profile_path_, freq_profile_fingerprint_,
                                         static_cast<uint32_t>(num_layers_),
                                         static_cast<uint32_t>(E_), loaded) &&
                !loaded.entries.empty()) {
                for (const auto& entry : loaded.entries) {
                    const int k = key_idx(static_cast<int>(entry.layer), static_cast<int>(entry.expert));
                    hit_counts_[k] = entry.count;
                    decode_profile_counts_[k] = entry.count;
                }
                auto top_experts = select_prewarm_experts(loaded.entries, num_vram_slots_);
                for (const auto& entry : top_experts) {
                    if (filled >= num_vram_slots_) break;
                    int l = static_cast<int>(entry.layer);
                    int e = static_cast<int>(entry.expert);
                    if (slot_of_[key_idx(l, e)] >= 0) continue;
                    load_prewarm_slot(l, e, entry.count);
                }
                if (filled > 0) prefill_warmup_.mark_warm();
            }
        }

        for (int pass = 0; pass < 2 && filled < num_vram_slots_; ++pass) {
            bool want_loop = (pass == 0);
            for (int e = 0; e < E_ && filled < num_vram_slots_; ++e) {
                for (int l = 0; l < num_layers_ && filled < num_vram_slots_; ++l) {
                    bool is_loop = (layers_[l].visit_weight > 1);
                    if (is_loop != want_loop) continue;
                    if (slot_of_[key_idx(l, e)] >= 0) continue;
                    load_prewarm_slot(l, e, 0u);
                }
            }
        }

        if (cpu_max_m_override >= 0) {
            cpu_pcie_threshold_ = cpu_max_m_override + 1;
            auto_cpu_pcie_split_ = false;
        } else if (integrated_memory_ && ram_pool_dev_) {
            cpu_pcie_threshold_ = 1;
            auto_cpu_pcie_split_ = false;
        } else {
            auto_cpu_pcie_split_ = true;
            calibrate_cpu_vs_pcie(compute_stream);
        }

        initialized_ = true;
        fprintf(stderr,
                "[warpgrid-tier] Hybrid MoE active: VRAM pool=%d/%d experts (%.2f GiB, slot=%.2f MiB), "
                "RAM pool=%d experts (%.2f GiB), CPU threads=%d, CPU->PCIe threshold M>=%d, Tier3-RAM-LRU=%s, RAM-pool=%s, UVA=%s, unified=%s, direct-io=%s\n",
                num_vram_slots_, total_experts,
                ((double)num_vram_slots_ * slot_stride_) / (1024.0 * 1024.0 * 1024.0),
                (double)slot_stride_ / (1024.0 * 1024.0),
                num_ram_slots_, ((double)num_ram_slots_ * slot_stride_) / (1024.0 * 1024.0 * 1024.0),
                cpu_exec_->num_threads(), cpu_pcie_threshold_,
                bounded_ram_mode_ ? "ON (NVMe-backed)" : "mmap-direct",
                bounded_ram_mode_ ? (ram_pool_pinned_ ? "pinned" : "pageable-fallback") : "n/a",
                (enable_uva_zerocopy_ && ram_pool_dev_) ? "ON" : "OFF",
                integrated_memory_ ? "ON" : "OFF",
                (expert_reads_direct() && st_ != nullptr && st_->direct_io_available()) ? "ON" : "OFF");
    }

    // Quick startup microbenchmark: compare 1-expert CPU AVX2 vs 1-expert PCIe H2D + GPU at M=1,2,4.
    void calibrate_cpu_vs_pcie(cudaStream_t stream) {
        if (layers_.empty() || !cpu_exec_) return;
        std::memset(h_x_bf16_, 0, (size_t)4 * D_ * sizeof(uint16_t));
        std::memset(h_cpu_out_fp32_, 0, (size_t)4 * D_ * sizeof(float));
        int32_t tids[4] = {0, 1, 2, 3};
        float gams[4] = {0.5f, 0.5f, 0.5f, 0.5f};

        // Measure PCIe H2D of 1 expert blob (warmed)
        pack_expert_blob(0, 0, h_stage_[0]);
        cudaMemcpyAsync(d_stage_[0], h_stage_[0], layers_[0].layout.total_bytes, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 5; ++r) {
            cudaMemcpyAsync(d_stage_[0], h_stage_[0], layers_[0].layout.total_bytes, cudaMemcpyHostToDevice, stream);
        }
        cudaStreamSynchronize(stream);
        double h2d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;

        // Measure CPU 1-expert at M=1 across distinct experts (busting L3 cache to measure true DRAM bandwidth!)
        // and M=4 (warmed to exclude cold mmap page faults and first thread wakeup).
        // Robustness: resolve every expert view BEFORE any timer starts (get_cpu_expert_view can page in
        // cold NVMe/mmap data or fill a RAM-LRU slot), warm each expert once, then take kM1Samples timed
        // samples of kM1PerSample distinct experts and use the MEDIAN. A single page-fault spike used to
        // inflate the plain mean (0.709 ms vs 0.215 ms) and pin cpu_pcie_threshold_=1 for the whole run.
        constexpr int kM1Samples = 5;
        constexpr int kM1PerSample = 3;
        int n_cal = std::min(E_, 16);
        if (bounded_ram_mode_ && num_ram_slots_ > 0) n_cal = std::min(n_cal, num_ram_slots_);  // no LRU slot reuse
        // No zero-copy view (no mmap tensor_ptr and no RAM-LRU slot): each expert view would need its own
        // packed copy (total_bytes each), a 16x temporary RAM spike. Calibrate on one reused buffer instead.
        const bool view_needs_copy = bounded_ram_mode_ ? (num_ram_slots_ <= 0) : (layers_[0].p_w13_a == nullptr);
        if (view_needs_copy) n_cal = std::min(n_cal, 1);
        std::vector<std::vector<uint8_t>> fbs((size_t)n_cal);  // one buffer per expert: views must not alias
        std::vector<ExpertWeightView> cal_views((size_t)n_cal);
        for (int e = 0; e < n_cal; ++e) cal_views[(size_t)e] = get_cpu_expert_view(0, e, fbs[(size_t)e]);
        for (int e = 0; e < n_cal; ++e) {
            cpu_exec_->run_single_expert(cal_views[(size_t)e], h_x_bf16_, tids, gams, h_cpu_out_fp32_, 1, D_, inter_, gate_cap_, up_cap_);
        }
        double m1_samples[kM1Samples];
        int next_e = 0;  // round-robin from the least recently touched expert (keeps the L3 cold)
        for (int r = 0; r < kM1Samples; ++r) {
            auto c0 = std::chrono::steady_clock::now();
            for (int j = 0; j < kM1PerSample; ++j) {
                cpu_exec_->run_single_expert(cal_views[(size_t)next_e], h_x_bf16_, tids, gams, h_cpu_out_fp32_, 1, D_, inter_, gate_cap_, up_cap_);
                next_e = (next_e + 1) % n_cal;
            }
            m1_samples[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count() / (double)kM1PerSample;
        }
        double cpu_m1_ms = calibration_median(m1_samples, kM1Samples);

        const ExpertWeightView& vw = cal_views[0];
        double m4_samples[3];
        for (int r = 0; r < 3; ++r) {
            auto c1 = std::chrono::steady_clock::now();
            cpu_exec_->run_single_expert(vw, h_x_bf16_, tids, gams, h_cpu_out_fp32_, 4, D_, inter_, gate_cap_, up_cap_);
            m4_samples[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c1).count();
        }
        double cpu_m4_ms = calibration_median(m4_samples, 3);

        cal_h2d_ms_ = h2d_ms;
        cal_cpu_m1_ms_ = cpu_m1_ms;
        cal_cpu_m4_ms_ = cpu_m4_ms;

        // Pick crossover: CPU wins whenever cpu_time < h2d_time + pack + gpu_kernel_time (~0.14ms)
        double pcie_m1 = h2d_ms + 0.14;
        if (cpu_m1_ms >= pcie_m1 * 1.15) {
            cpu_pcie_threshold_ = 1; // PCIe is faster even at M=1 (still split-overlapped with CPU on multi-miss decode!)
        } else if (cpu_m4_ms < pcie_m1) {
            cpu_pcie_threshold_ = 5; // CPU is faster even at M=4
        } else {
            cpu_pcie_threshold_ = 3; // CPU for M=1..2, PCIe async stream for M>=3
        }
        fprintf(stderr, "[warpgrid-tier] Calibrated: H2D=%.3f ms/exp, CPU(M=1)=%.3f ms, CPU(M=4)=%.3f ms -> M>=%d on GPU-PCIe (parallel CPU split=%s)\n",
                h2d_ms, cpu_m1_ms, cpu_m4_ms, cpu_pcie_threshold_, auto_cpu_pcie_split_ ? "ON" : "OFF");
    }

    // Execute MoE for `layer` across `T` tokens using all 3 tiers (VRAM pool + overlapped CPU + async PCIe stream).
    void execute_layer_moe(
        int layer,
        const __nv_bfloat16* d_x,
        const int32_t* d_topk_ids,
        const float* d_topk_wts,
        int32_t* d_exp_tok_idx,
        float* d_exp_gammas,
        float* d_act_f32,
        float* d_moe_out_fp32,
        __nv_bfloat16* d_out,
        __nv_bfloat16* d_w13_bf16,
        __nv_bfloat16* d_w2_bf16,
        __nv_bfloat16* d_exp_x,
        __nv_bfloat16* d_exp_gu,
        __nv_bfloat16* d_exp_act,
        __nv_bfloat16* d_exp_down,
        int T,
        cublasHandle_t cublas,
        cudaStream_t stream)
    {
        layer_schedule_.on_layer(layer);
        expert_usage_.begin_visit(layer);
        const size_t tk = (size_t)T * K_;
        const bool is_mega = (T > max_T_);
        int32_t* h_ids_ptr = h_topk_ids_;
        float* h_wts_ptr = h_topk_wts_;
        int32_t* h_ptok_ptr = h_packed_tok_;
        float* h_pwt_ptr = h_packed_wt_;
        if (is_mega) {
            if (mega_topk_ids_.size() < tk) {
                mega_topk_ids_.resize(tk);
                mega_topk_wts_.resize(tk);
                mega_packed_tok_.resize(tk);
                mega_packed_wt_.resize(tk);
            }
            h_ids_ptr = mega_topk_ids_.data();
            h_wts_ptr = mega_topk_wts_.data();
            h_ptok_ptr = mega_packed_tok_.data();
            h_pwt_ptr = mega_packed_wt_.data();
        }
        const bool eager_x_d2h = (!is_mega && T <= 16 && (cpu_pcie_threshold_ > 1 || auto_cpu_pcie_split_));
        check_cuda(cudaMemcpyAsync(h_ids_ptr, d_topk_ids, tk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "copy_ids");
        check_cuda(cudaMemcpyAsync(h_wts_ptr, d_topk_wts, tk * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy_wts");
        if (eager_x_d2h) {
            check_cuda(cudaMemcpyAsync(h_x_bf16_, d_x, (size_t)T * D_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "x_d2h_eager");
        }
        check_cuda(cudaMemsetAsync(d_moe_out_fp32, 0, (size_t)T * D_ * sizeof(float), stream), "zero_out");
        check_cuda(cudaStreamSynchronize(stream), "sync_router");

        int counts[128] = {};
        int offsets[129] = {};
        int cur[128] = {};
        for (size_t i = 0; i < tk; ++i) counts[h_ids_ptr[i]]++;
        for (int e = 0; e < E_; ++e) {
            offsets[e + 1] = offsets[e] + counts[e];
            cur[e] = offsets[e];
        }
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K_; ++k) {
                int e = h_ids_ptr[t * K_ + k];
                int pos = cur[e]++;
                h_ptok_ptr[pos] = t;
                h_pwt_ptr[pos] = h_wts_ptr[t * K_ + k];
            }
        }
        check_cuda(cudaMemcpyAsync(d_exp_tok_idx, h_ptok_ptr, tk * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ptok_h2d");
        check_cuda(cudaMemcpyAsync(d_exp_gammas, h_pwt_ptr, tk * sizeof(float), cudaMemcpyHostToDevice, stream), "pwt_h2d");

        const bool is_decode_like = (T <= 8);
        if (is_decode_like) {
            maybe_decay_hit_counts();
            if (prefill_warmup_.has_pending() && num_vram_slots_ > 0) {
                auto seeded = prefill_warmup_.consume_top_k(std::min(num_vram_slots_, 32));
                for (const auto& entry : seeded) {
                    const int el = static_cast<int>(entry.layer);
                    const int ee = static_cast<int>(entry.expert);
                    const int k = key_idx(el, ee);
                    const uint32_t boost = std::max<uint32_t>(1u, std::min<uint32_t>(entry.count, 8u));
                    if (hit_counts_[k] < boost) hit_counts_[k] = boost;
                    const int rs = slot_of_[k];
                    if (rs >= 0) {
                        slots_[rs].score = TierLfuAgedLruPolicy::expert_score(hit_counts_[k]);
                        slots_[rs].last_step = decode_step_clock_;
                        update_vram_slot_heap(rs);
                    }
                }
            }
            prefill_warmup_.on_decode_step();
        }

        struct ActiveExp { int e; int M; int off; int slot; };
        std::vector<ActiveExp> vram_hits;
        std::vector<ActiveExp> cpu_misses;
        std::vector<ActiveExp> stream_misses;
        vram_hits.reserve(32);
        cpu_misses.reserve(32);
        stream_misses.reserve(32);

        for (int e = 0; e < E_; ++e) {
            int M = counts[e];
            if (M == 0) continue;
            ++stats_.total_expert_calls;
            int k = key_idx(layer, e);
            // Keep prefill (T > 8) from uniformly polluting decode hit counts & evicting hot loop experts!
            if (is_decode_like) {
                if (hit_counts_[k] != std::numeric_limits<uint32_t>::max()) ++hit_counts_[k];
                if (decode_profile_counts_[k] != std::numeric_limits<uint32_t>::max()) ++decode_profile_counts_[k];
            } else if (prefill_warmup_.is_cold()) {
                prefill_warmup_.record_prefill_hit(static_cast<uint32_t>(layer), static_cast<uint32_t>(e), static_cast<uint32_t>(M));
            }
            int s = slot_of_[k];
            if (s >= 0) {
                ++stats_.vram_hits;
                if (is_decode_like) {
                    slots_[s].score = TierLfuAgedLruPolicy::expert_score(hit_counts_[k]);
                    slots_[s].last_step = decode_step_clock_;
                    update_vram_slot_heap(s);
                }
                vram_hits.push_back({e, M, offsets[e], s});
            } else if (M < cpu_pcie_threshold_) {
                ++stats_.cpu_executions;
                cpu_misses.push_back({e, M, offsets[e], -1});
            } else {
                ++stats_.pcie_streams;
                stream_misses.push_back({e, M, offsets[e], -1});
            }
        }

        // Decide promotion candidate UP FRONT (decode-only) so a promoted miss streams DIRECTLY into its VRAM slot!
        int promo_expert = -1;
        uint64_t promo_score = 0;
        int promo_victim = -1;
        if (is_decode_like && dynamic_promote_ && num_vram_slots_ > 0 && (!cpu_misses.empty() || !stream_misses.empty())) {
            for (const auto& a : cpu_misses) {
                uint64_t sc = TierLfuAgedLruPolicy::expert_score(hit_counts_[key_idx(layer, a.e)]);
                if (sc > promo_score) { promo_score = sc; promo_expert = a.e; }
            }
            for (const auto& a : stream_misses) {
                uint64_t sc = TierLfuAgedLruPolicy::expert_score(hit_counts_[key_idx(layer, a.e)]);
                if (sc > promo_score) { promo_score = sc; promo_expert = a.e; }
            }
            if (promo_expert >= 0) {
                const uint64_t promo_key = cold_moe_make_key(static_cast<uint32_t>(layer), static_cast<uint32_t>(promo_expert));
                promo_victim = select_eviction_slot(promo_key, promo_score);
                if (promo_victim < 0) promo_expert = -1;
            }
        }

        // Bidirectional 3-engine concurrent work-stealing for decode/verify (T <= 8):
        // Exact minimax optimizer minimizing max(n_cpu * cpu_m1, n_pcie * h2d + pack) so ALL 3 engines
        // (GPU VRAM-hits || PCIe DMA || CPU AVX2) only split when mathematically faster than pure PCIe or pure CPU!
        if (auto_cpu_pcie_split_ && is_decode_like && cal_cpu_m1_ms_ > 0.0) {
            const int total_misses = (int)(cpu_misses.size() + stream_misses.size());
            if (total_misses >= 1) {
                int target_cpu = 0;
                double best_t = (double)total_misses * cal_h2d_ms_ + 0.10;
                for (int nc = 1; nc <= total_misses; ++nc) {
                    int np = total_misses - nc;
                    double t_cpu = (double)nc * cal_cpu_m1_ms_ + 0.03;
                    double t_pcie = (np > 0) ? ((double)np * cal_h2d_ms_ + 0.10) : 0.0;
                    double t_both = std::max(t_cpu, t_pcie);
                    if (t_both + 0.02 < best_t) {
                        best_t = t_both;
                        target_cpu = nc;
                    }
                }

                // First: if promo_expert is in cpu_misses, move it to stream_misses for zero-copy inline VRAM promotion!
                if (promo_expert >= 0) {
                    for (size_t i = 0; i < cpu_misses.size(); ++i) {
                        if (cpu_misses[i].e == promo_expert) {
                            stream_misses.push_back(cpu_misses[i]);
                            cpu_misses.erase(cpu_misses.begin() + (ptrdiff_t)i);
                            --stats_.cpu_executions;
                            ++stats_.pcie_streams;
                            break;
                        }
                    }
                }

                // Balance from stream_misses -> cpu_misses (only M==1, never promo_expert)
                while ((int)cpu_misses.size() < target_cpu) {
                    int pick = -1;
                    for (size_t i = 0; i < stream_misses.size(); ++i) {
                        if (stream_misses[i].M == 1 && stream_misses[i].e != promo_expert) { pick = (int)i; break; }
                    }
                    if (pick < 0) break;
                    cpu_misses.push_back(stream_misses[pick]);
                    stream_misses.erase(stream_misses.begin() + pick);
                    ++stats_.cpu_executions;
                    --stats_.pcie_streams;
                }
                // Or balance from cpu_misses -> stream_misses if CPU got all misses!
                while ((int)cpu_misses.size() > target_cpu) {
                    stream_misses.push_back(cpu_misses.back());
                    cpu_misses.pop_back();
                    --stats_.cpu_executions;
                    ++stats_.pcie_streams;
                }
            }
        }

        // If we have CPU misses and didn't eagerly copy x [T, D] above, copy it BEFORE launching GPU hits so both overlap!
        std::vector<uint16_t> mega_x_buf;
        std::vector<float> mega_cpu_out_buf;
        uint16_t* cpu_x_ptr = h_x_bf16_;
        float* cpu_out_ptr = h_cpu_out_fp32_;
        if (!cpu_misses.empty()) {
            if (is_mega) {
                mega_x_buf.resize((size_t)T * D_);
                mega_cpu_out_buf.resize((size_t)T * D_);
                cpu_x_ptr = mega_x_buf.data();
                cpu_out_ptr = mega_cpu_out_buf.data();
            }
            if (!eager_x_d2h) {
                check_cuda(cudaMemcpyAsync(cpu_x_ptr, d_x, (size_t)T * D_ * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "x_d2h");
                check_cuda(cudaStreamSynchronize(stream), "sync_x");
            }
        }

        // 1. Launch ALL VRAM-resident hits asynchronously on GPU compute stream!
        for (const auto& a : vram_hits) {
            if (slots_[a.slot].promo_inflight) {
                check_cuda(cudaStreamWaitEvent(stream, slots_[a.slot].done_ev, 0), "wait_slot_promo_ready");
                slots_[a.slot].promo_inflight = false;
            }
            const uint8_t* d_blob = d_vram_pool_ + (size_t)a.slot * slot_stride_;
            launch_gpu_expert_blob(
                layer, a.e, d_blob, d_x, d_exp_tok_idx + a.off, d_exp_gammas + a.off,
                a.M, d_act_f32, d_moe_out_fp32,
                d_w13_bf16, d_w2_bf16, d_exp_x, d_exp_gu, d_exp_act, d_exp_down,
                cublas, stream);
            check_cuda(cudaEventRecord(slots_[a.slot].done_ev, stream), "rec_slot_done");
        }

        // Helper for direct pinned-RAM DMA, optional mapped-host UVA, and direct-to-VRAM promotion.
        bool promoted_inline = false;
        const size_t blob_bytes = layers_[layer].layout.total_bytes;
        auto enqueue_stream_miss = [&](size_t idx) {
            int buf = (int)(idx & 1u);
            const auto& a = stream_misses[idx];

            // Cold M=1 decode misses can execute straight from mapped host memory.
            if (enable_uva_zerocopy_ && ram_pool_dev_ && (a.M == 1 || integrated_memory_) && a.e != promo_expert) {
                const int ram_slot = ensure_ram_expert(layer, a.e);
                begin_ram_slot_use(ram_slot, stream);
                const uint8_t* d_blob = ram_pool_dev_ + static_cast<size_t>(ram_slot) * slot_stride_;
                launch_gpu_expert_blob(
                    layer, a.e, d_blob, d_x, d_exp_tok_idx + a.off, d_exp_gammas + a.off,
                    a.M, d_act_f32, d_moe_out_fp32,
                    d_w13_bf16, d_w2_bf16, d_exp_x, d_exp_gu, d_exp_act, d_exp_down,
                    cublas, stream);
                end_ram_slot_use(ram_slot, stream);
                ++stats_.ram_uva_zerocopy;
                return;
            }

            int ram_slot = -1;
            const uint8_t* h_src = nullptr;
            if (ram_pool_pinned_) {
                ram_slot = ensure_ram_expert(layer, a.e);
                h_src = ram_pool_pinned_ + static_cast<size_t>(ram_slot) * slot_stride_;
            } else {
                // Pageable fallback must retain the pinned staging copy.
                if (stage_copy_pending_[buf]) {
                    check_cuda(cudaEventSynchronize(copy_done_ev_[buf]), "wait_stage_hcopy");
                    stage_copy_pending_[buf] = false;
                }
                pack_expert_blob(layer, a.e, h_stage_[buf]);
                h_src = h_stage_[buf];
            }

            if (promo_victim >= 0 && a.e == promo_expert && !promoted_inline) {
                // Inline promotion copies directly from the Tier-2 pinned slot into VRAM.
                check_cuda(cudaStreamWaitEvent(copy_stream_, slots_[promo_victim].done_ev, 0), "wait_victim");
                if (slots_[promo_victim].layer >= 0) {
                    const uint64_t ev_key = cold_moe_make_key(
                        static_cast<uint32_t>(slots_[promo_victim].layer),
                        static_cast<uint32_t>(slots_[promo_victim].expert));
                    vram_ghost_.record_eviction(ev_key);
                    slot_of_[key_idx(slots_[promo_victim].layer, slots_[promo_victim].expert)] = -1;
                }
                uint8_t* d_dst = d_vram_pool_ + (size_t)promo_victim * slot_stride_;
                if (ram_slot >= 0) begin_ram_slot_use(ram_slot, copy_stream_);
                check_cuda(cudaMemcpyAsync(d_dst, h_src, blob_bytes,
                                           cudaMemcpyHostToDevice, copy_stream_), "promo_direct_h2d");
                check_cuda(cudaEventRecord(copy_done_ev_[buf], copy_stream_), "rec_promo_copy");
                if (ram_slot >= 0) {
                    end_ram_slot_use(ram_slot, copy_stream_);
                    ++stats_.ram_pinned_dmas;
                } else {
                    stage_copy_pending_[buf] = true;
                }

                check_cuda(cudaStreamWaitEvent(stream, copy_done_ev_[buf], 0), "wait_promo_copy");
                launch_gpu_expert_blob(
                    layer, a.e, d_dst, d_x, d_exp_tok_idx + a.off, d_exp_gammas + a.off,
                    a.M, d_act_f32, d_moe_out_fp32,
                    d_w13_bf16, d_w2_bf16, d_exp_x, d_exp_gu, d_exp_act, d_exp_down,
                    cublas, stream);
                check_cuda(cudaEventRecord(slots_[promo_victim].done_ev, stream), "rec_promo_slot_done");

                slots_[promo_victim].layer = layer;
                slots_[promo_victim].expert = a.e;
                slots_[promo_victim].score = promo_score;
                slots_[promo_victim].last_step = decode_step_clock_;
                slots_[promo_victim].promo_inflight = false;
                slot_of_[key_idx(layer, a.e)] = promo_victim;
                update_vram_slot_heap(promo_victim);
                ++stats_.vram_promotions;
                promoted_inline = true;
            } else {
                // GPU-side synchronization for device staging buffer reuse (ZERO CPU stall!)
                if (stage_comp_pending_[buf]) {
                    check_cuda(cudaStreamWaitEvent(copy_stream_, comp_done_ev_[buf], 0), "wait_stage_dcomp");
                }
                if (ram_slot >= 0) begin_ram_slot_use(ram_slot, copy_stream_);
                check_cuda(cudaMemcpyAsync(d_stage_[buf], h_src, blob_bytes,
                                           cudaMemcpyHostToDevice, copy_stream_), "stage_h2d");
                check_cuda(cudaEventRecord(copy_done_ev_[buf], copy_stream_), "rec_copy");
                if (ram_slot >= 0) {
                    end_ram_slot_use(ram_slot, copy_stream_);
                    ++stats_.ram_pinned_dmas;
                } else {
                    stage_copy_pending_[buf] = true;
                }

                check_cuda(cudaStreamWaitEvent(stream, copy_done_ev_[buf], 0), "wait_copy");
                launch_gpu_expert_blob(
                    layer, a.e, d_stage_[buf], d_x, d_exp_tok_idx + a.off, d_exp_gammas + a.off,
                    a.M, d_act_f32, d_moe_out_fp32,
                    d_w13_bf16, d_w2_bf16, d_exp_x, d_exp_gu, d_exp_act, d_exp_down,
                    cublas, stream);
                check_cuda(cudaEventRecord(comp_done_ev_[buf], stream), "rec_comp");
                stage_comp_pending_[buf] = true;
            }
        };

        // 2. TRUE 3-ENGINE CONCURRENCY: kick off ALL cpu_misses asynchronously on the P-core worker pool
        //    at t=0 so GPU SM (VRAM hits) + PCIe DMA (ALL stream_misses) + CPU AVX2 run 100% simultaneously,
        //    including in bounded Tier-2 RAM LRU mode (pinning CPU-read RAM slots against stream eviction)!
        bool cpu_async_launched = false;
        std::vector<int> cpu_pinned_slots;
        const bool can_async_mmap = (!bounded_ram_mode_ && layers_[layer].p_w13_a != nullptr);
        const bool can_async_ram = (bounded_ram_mode_ && num_ram_slots_ > (int)(cpu_misses.size() + stream_misses.size() + 2));
        if (!cpu_misses.empty() && (can_async_mmap || can_async_ram) && !stream_misses.empty()) {
            std::vector<ExpertWeightView> views;
            std::vector<const int32_t*> tptrs;
            std::vector<const float*> gptrs;
            std::vector<int> ms;
            views.reserve(cpu_misses.size());
            tptrs.reserve(cpu_misses.size());
            gptrs.reserve(cpu_misses.size());
            ms.reserve(cpu_misses.size());
            cpu_pinned_slots.reserve(cpu_misses.size());
            std::vector<uint8_t> dummy_fb;
            for (const auto& a : cpu_misses) {
                int rs = -1;
                views.push_back(get_cpu_expert_view(layer, a.e, dummy_fb, &rs));
                if (rs >= 0) {
                    ram_slot_cpu_pin_[rs] = 1;
                    ram_victim_sel_.remove(rs);
                    cpu_pinned_slots.push_back(rs);
                }
                tptrs.push_back(h_ptok_ptr + a.off);
                gptrs.push_back(h_pwt_ptr + a.off);
                ms.push_back(a.M);
            }
            cpu_exec_->start_batch_async(
                std::move(views), std::move(tptrs), std::move(gptrs), std::move(ms),
                cpu_x_ptr, cpu_out_ptr, T, D_, inter_, gate_cap_, up_cap_);
            cpu_async_launched = true;
        }

        // 3. Stream ALL stream_misses on main thread via non-blocking 3-stage PCIe pipeline!
        for (size_t idx = 0; idx < stream_misses.size(); ++idx) {
            enqueue_stream_miss(idx);
        }

        // 4. Finish / collect CPU AVX2 misses and accumulate into d_moe_out_fp32
        if (!cpu_misses.empty()) {
            if (cpu_async_launched) {
                cpu_exec_->wait_batch_async();
                for (int rs : cpu_pinned_slots) {
                    ram_slot_cpu_pin_[rs] = 0;
                    ram_victim_sel_.upsert(rs, ram_slot_touch_[rs], ram_slot_touch_[rs]);
                }
            } else {
                std::memset(cpu_out_ptr, 0, (size_t)T * D_ * sizeof(float));
                std::vector<uint8_t> fb;
                for (const auto& a : cpu_misses) {
                    ExpertWeightView vw = get_cpu_expert_view(layer, a.e, fb);
                    cpu_exec_->run_single_expert(
                        vw, cpu_x_ptr, h_ptok_ptr + a.off, h_pwt_ptr + a.off,
                        cpu_out_ptr, a.M, D_, inter_, gate_cap_, up_cap_);
                }
            }
            if (is_mega) {
                const int slice_cap = std::max(1, max_T_);
                for (int off = 0; off < T; off += slice_cap) {
                    const int ch = std::min(slice_cap, T - off);
                    check_cuda(cudaMemcpyAsync(d_cpu_out_fp32_, cpu_out_ptr + (size_t)off * D_,
                                               (size_t)ch * D_ * sizeof(float),
                                               cudaMemcpyHostToDevice, stream), "cpu_out_h2d");
                    launch_add_fp32_inplace(d_moe_out_fp32 + (size_t)off * D_, d_cpu_out_fp32_, ch * D_, stream);
                }
            } else {
                check_cuda(cudaMemcpyAsync(d_cpu_out_fp32_, cpu_out_ptr, (size_t)T * D_ * sizeof(float),
                                           cudaMemcpyHostToDevice, stream), "cpu_out_h2d");
                launch_add_fp32_inplace(d_moe_out_fp32, d_cpu_out_fp32_, T * D_, stream);
            }
        }

        // 5. Fallback promotion if the winning candidate ran on CPU (never blocks stream compute!)
        if (promo_victim >= 0 && promo_expert >= 0 && !promoted_inline) {
            check_cuda(cudaStreamWaitEvent(copy_stream_, slots_[promo_victim].done_ev, 0), "wait_victim_cpu");
            if (slots_[promo_victim].layer >= 0) {
                const uint64_t ev_key = cold_moe_make_key(
                    static_cast<uint32_t>(slots_[promo_victim].layer),
                    static_cast<uint32_t>(slots_[promo_victim].expert));
                vram_ghost_.record_eviction(ev_key);
                slot_of_[key_idx(slots_[promo_victim].layer, slots_[promo_victim].expert)] = -1;
            }
            int ram_slot = -1;
            const uint8_t* h_src = nullptr;
            if (ram_pool_pinned_) {
                ram_slot = ensure_ram_expert(layer, promo_expert);
                h_src = ram_pool_pinned_ + static_cast<size_t>(ram_slot) * slot_stride_;
                begin_ram_slot_use(ram_slot, copy_stream_);
            } else {
                if (stage_copy_pending_[0]) {
                    check_cuda(cudaEventSynchronize(copy_done_ev_[0]), "wait_promo_hcopy");
                    stage_copy_pending_[0] = false;
                }
                pack_expert_blob(layer, promo_expert, h_stage_[0]);
                h_src = h_stage_[0];
            }
            check_cuda(cudaMemcpyAsync(d_vram_pool_ + (size_t)promo_victim * slot_stride_,
                                       h_src, blob_bytes,
                                       cudaMemcpyHostToDevice, copy_stream_), "promote_cpu_h2d");
            check_cuda(cudaEventRecord(copy_done_ev_[0], copy_stream_), "rec_promote_cpu");
            if (ram_slot >= 0) {
                end_ram_slot_use(ram_slot, copy_stream_);
                ++stats_.ram_pinned_dmas;
            } else {
                stage_copy_pending_[0] = true;
            }
            // Make future GPU hits on this slot wait via slots_[promo_victim].done_ev (do NOT stall current layer!)
            check_cuda(cudaEventRecord(slots_[promo_victim].done_ev, copy_stream_), "rec_victim_ready");
            slots_[promo_victim].promo_inflight = true;
            slots_[promo_victim].layer = layer;
            slots_[promo_victim].expert = promo_expert;
            slots_[promo_victim].score = promo_score;
            slots_[promo_victim].last_step = decode_step_clock_;
            slot_of_[key_idx(layer, promo_expert)] = promo_victim;
            update_vram_slot_heap(promo_victim);
            ++stats_.vram_promotions;
        }

        issue_next_layer_prefetch();
        launch_fp32_to_bf16(d_moe_out_fp32, d_out, T * D_, stream);
    }
};

} // namespace ink
