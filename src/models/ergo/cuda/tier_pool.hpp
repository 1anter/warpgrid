#pragma once
#include "models/ergo/config.hpp"
#include "models/ergo/cuda/kernels.cuh"
#include "tier_manager.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ink {

struct ErgoExpertEntry {
    ErgoExpertQuant quant = ErgoExpertQuant::MXFP4;
    uint16_t up_bpb = 0;
    uint16_t down_bpb = 0;
    size_t blob_bytes = 0;
    uint8_t* h_pinned = nullptr;
    uint8_t* d_uva = nullptr;
    uint8_t* vram_ptr = nullptr;
    std::string nvme_tensor;
    size_t nvme_off = 0;
    int vram_slot = -1;
    int vram_dev = 0;
    bool vram_pinned = false;
};

struct ErgoAcquiredExpert {
    const uint8_t* ptr = nullptr;
    ErgoExpertQuant quant = ErgoExpertQuant::MXFP4;
    int stage_buf = -1;
    bool is_vram = false;
    uint16_t up_bpb = 0;
    uint16_t down_bpb = 0;
};

class ErgoTierPool {
    struct VramSlot {
        int moe_layer = -1;
        int expert = -1;
        uint64_t last_step = 0;
        bool promo_inflight = false;
        cudaEvent_t done_ev = nullptr;
        cudaEvent_t use_done_ev = nullptr;
    };

    enum class PrefetchKind : uint8_t { NONE = 0, RAM = 1 };

    struct PrefetchSlot {
        int moe_layer = -1;
        int expert = -1;
        PrefetchKind kind = PrefetchKind::NONE;
    };

    struct NvmeJob {
        int buf = -1;
        ErgoExpertQuant quant = ErgoExpertQuant::MXFP4;
        uint16_t up_bpb = 0;
        uint16_t down_bpb = 0;
        std::string tensor;
        size_t off = 0;
        size_t len = 0;
    };

    int num_moe_layers_ = 0;
    int num_experts_ = 0;
    int hidden_size_ = 0;
    int moe_inter_ = 0;
    size_t slot_stride_ = 0;
    size_t pool_total_bytes_ = 0;
    size_t pinned_vram_budget_bytes_ = 0;
    size_t pinned_vram_bytes_used_ = 0;
    int pinned_vram_experts_used_ = 0;
    int num_dynamic_slots_ = 0;
    int dyn_slots_filled_ = 0;
    uint64_t step_counter_ = 0;
    uint64_t decay_period_ = 256;
    bool initialized_ = false;
    bool use_uva_zerocopy_ = false;

    static constexpr int kNvmeSlots = 8;
    static constexpr int kNvmeThreads = 4;

    struct PeerGpuPool {
        uint8_t* d_vram_pool = nullptr;
        uint8_t* d_stage[2] = {nullptr, nullptr};
        size_t vram_budget_bytes = 0;
        size_t vram_bytes_used = 0;
        int vram_experts_used = 0;
        bool active = false;
    };
    uint8_t* d_vram_pool_ = nullptr;
    uint8_t* d_dynamic_base_ = nullptr;
    uint8_t* d_stage_[2] = {nullptr, nullptr};
    PeerGpuPool peers_[7]{};
    bool nvme_uva_zerocopy_ = false;
    uint8_t* h_nvme_stage_[kNvmeSlots] = {};
    uint8_t* d_nvme_stage_[kNvmeSlots] = {};
    cudaEvent_t nvme_stage_ev_[kNvmeSlots] = {};
    cudaEvent_t nvme_promo_ev_[kNvmeSlots] = {};
    cudaEvent_t stage_ready_ev_[2] = {nullptr, nullptr};
    cudaEvent_t stage_done_ev_[2] = {nullptr, nullptr};
    cudaEvent_t stage_promo_done_ev_[2] = {nullptr, nullptr};
    PrefetchSlot prefetched_[2]{};
    int nvme_owner_[kNvmeSlots] = {};
    int stage_toggle_ = 0;
    int nvme_experts_count_ = 0;
    cudaStream_t promo_stream_ = nullptr;
    cudaStream_t dma_stream_ = nullptr;
    std::function<void(const std::string&, size_t, uint8_t*, size_t)> nvme_reader_;
    std::function<void(const std::string&, uint16_t, uint16_t, uint8_t*, size_t)> exl3_nvme_reader_;

    ExpertReadQueue<kNvmeSlots> nvme_queue_;

    std::vector<uint8_t*> pinned_blocks_;
    std::vector<ErgoExpertEntry> entries_;
    std::vector<uint32_t> hit_counts_;
    std::vector<uint64_t> last_seen_step_;
    std::vector<VramSlot> dyn_slots_;
    ErgoExpertLayout layouts_[10];
    TierManagerStats stats_{};

    int flat_idx(int moe_layer, int expert) const {
        return moe_layer * num_experts_ + expert;
    }

    uint8_t* dyn_slot_ptr(int rel_slot) const {
        return d_dynamic_base_ + (size_t)rel_slot * slot_stride_;
    }

    void start_nvme_threads() {
        nvme_queue_.start(kNvmeThreads);
    }

    void wait_nvme_buf(int buf, bool rethrow = true) {
        nvme_queue_.wait(buf, rethrow);
    }

    void maybe_promote(int moe_layer, int expert, int idx, uint32_t score, uint64_t prev_seen_step,
                       ErgoExpertEntry& ent, cudaStream_t compute_stream,
                       const uint8_t* d_stage_src = nullptr, int stage_buf = -1) {
        if (num_dynamic_slots_ <= 0 || ent.vram_slot >= 0 || ent.vram_pinned) return;
        if (dyn_slots_filled_ >= num_dynamic_slots_) {
            const uint64_t reuse_window = std::max<uint64_t>(
                static_cast<uint64_t>(std::max(1, num_moe_layers_)) * 64u,
                static_cast<uint64_t>(num_dynamic_slots_) * 4u);
            const bool recent_repeat = (prev_seen_step > 0 && (step_counter_ - prev_seen_step) <= reuse_window);
            if (score < 2u && !recent_repeat) return;
        }
        const bool from_nvme_uva = (d_stage_src != nullptr && stage_buf <= -2);
        const bool from_device = (d_stage_src != nullptr && stage_buf >= 0);
        if (!from_device && !from_nvme_uva && ent.h_pinned == nullptr) return;
        int victim = TierLfuAgedLruPolicy::select_slot(
            num_dynamic_slots_,
            (uint64_t)score,
            step_counter_,
            [&](int s) { return dyn_slots_[s].moe_layer >= 0; },
            [&](int s) {
                const auto& vs = dyn_slots_[s];
                return (uint64_t)hit_counts_[flat_idx(vs.moe_layer, vs.expert)];
            },
            [&](int s) { return dyn_slots_[s].last_step; });
        if (victim < 0) return;
        auto& vs = dyn_slots_[victim];
        if (vs.promo_inflight) {
            if (cudaEventQuery(vs.done_ev) != cudaSuccess) return;
            vs.promo_inflight = false;
        }
        if (vs.moe_layer >= 0) {
            auto& old = entries_[flat_idx(vs.moe_layer, vs.expert)];
            old.vram_slot = -1;
            old.vram_ptr = nullptr;
            cudaEventRecord(vs.use_done_ev, compute_stream);
            cudaStreamWaitEvent(promo_stream_, vs.use_done_ev, 0);
        } else {
            ++dyn_slots_filled_;
        }
        vs.moe_layer = moe_layer;
        vs.expert = expert;
        vs.last_step = step_counter_;
        vs.promo_inflight = true;
        ent.vram_slot = victim;
        ent.vram_ptr = dyn_slot_ptr(victim);
        if (from_nvme_uva) {
            const int ns = (-2 - stage_buf) & (kNvmeSlots - 1);
            cudaMemcpyAsync(ent.vram_ptr, d_stage_src, ent.blob_bytes, cudaMemcpyDeviceToDevice, promo_stream_);
            cudaEventRecord(vs.done_ev, promo_stream_);
            cudaEventRecord(nvme_promo_ev_[ns], promo_stream_);
        } else if (from_device) {
            const int sb = stage_buf & 1;
            cudaStreamWaitEvent(promo_stream_, stage_ready_ev_[sb], 0);
            cudaMemcpyAsync(ent.vram_ptr, d_stage_src, ent.blob_bytes, cudaMemcpyDeviceToDevice, promo_stream_);
            cudaEventRecord(vs.done_ev, promo_stream_);
            cudaEventRecord(stage_promo_done_ev_[sb], promo_stream_);
        } else {
            cudaMemcpyAsync(ent.vram_ptr, ent.h_pinned, ent.blob_bytes, cudaMemcpyHostToDevice, promo_stream_);
            cudaEventRecord(vs.done_ev, promo_stream_);
        }
        ++stats_.vram_promotions;
    }

public:
    static constexpr int kMaxPeerGpus = 7;
    ~ErgoTierPool() { destroy(); }

    void destroy() {
        if (!initialized_) return;
        nvme_queue_.shutdown();
        if (promo_stream_) {
            cudaStreamSynchronize(promo_stream_);
            cudaStreamDestroy(promo_stream_);
            promo_stream_ = nullptr;
        }
        if (dma_stream_) {
            cudaStreamSynchronize(dma_stream_);
            cudaStreamDestroy(dma_stream_);
            dma_stream_ = nullptr;
        }
        for (auto& s : dyn_slots_) {
            if (s.done_ev) {
                cudaEventDestroy(s.done_ev);
                s.done_ev = nullptr;
            }
            if (s.use_done_ev) {
                cudaEventDestroy(s.use_done_ev);
                s.use_done_ev = nullptr;
            }
        }
        if (d_vram_pool_) {
            cudaFree(d_vram_pool_);
            d_vram_pool_ = nullptr;
        }
        for (int p = 0; p < kMaxPeerGpus; ++p) {
            if (!peers_[p].active) continue;
            cudaSetDevice(p + 1);
            if (peers_[p].d_vram_pool) {
                cudaFree(peers_[p].d_vram_pool);
                peers_[p].d_vram_pool = nullptr;
            }
            for (int i = 0; i < 2; ++i) {
                if (peers_[p].d_stage[i]) {
                    cudaFree(peers_[p].d_stage[i]);
                    peers_[p].d_stage[i] = nullptr;
                }
            }
            peers_[p] = PeerGpuPool{};
        }
        cudaSetDevice(0);
        d_dynamic_base_ = nullptr;
        for (int i = 0; i < 2; ++i) {
            if (d_stage_[i]) {
                cudaFree(d_stage_[i]);
                d_stage_[i] = nullptr;
            }
            if (stage_ready_ev_[i]) {
                cudaEventDestroy(stage_ready_ev_[i]);
                stage_ready_ev_[i] = nullptr;
            }
            if (stage_done_ev_[i]) {
                cudaEventDestroy(stage_done_ev_[i]);
                stage_done_ev_[i] = nullptr;
            }
            if (stage_promo_done_ev_[i]) {
                cudaEventDestroy(stage_promo_done_ev_[i]);
                stage_promo_done_ev_[i] = nullptr;
            }
            prefetched_[i] = PrefetchSlot{};
        }
        for (int i = 0; i < kNvmeSlots; ++i) {
            if (h_nvme_stage_[i]) {
                cudaFreeHost(h_nvme_stage_[i]);
                h_nvme_stage_[i] = nullptr;
            }
            d_nvme_stage_[i] = nullptr;
            if (nvme_stage_ev_[i]) {
                cudaEventDestroy(nvme_stage_ev_[i]);
                nvme_stage_ev_[i] = nullptr;
            }
            if (nvme_promo_ev_[i]) {
                cudaEventDestroy(nvme_promo_ev_[i]);
                nvme_promo_ev_[i] = nullptr;
            }
            nvme_owner_[i] = -1;
        }
        nvme_uva_zerocopy_ = false;
        nvme_experts_count_ = 0;
        for (void* p : pinned_blocks_) {
            if (p) cudaFreeHost(p);
        }
        pinned_blocks_.clear();
        entries_.clear();
        hit_counts_.clear();
        last_seen_step_.clear();
        dyn_slots_.clear();
        pool_total_bytes_ = 0;
        pinned_vram_budget_bytes_ = 0;
        pinned_vram_bytes_used_ = 0;
        pinned_vram_experts_used_ = 0;
        num_dynamic_slots_ = 0;
        dyn_slots_filled_ = 0;
        initialized_ = false;
    }

    void init(int num_moe_layers, int num_experts, int hidden_size, int moe_inter,
              size_t vram_budget_bytes, size_t slot_stride_override = 0,
              bool use_uva_zerocopy = false, int reserve_dynamic_slots = 64,
              int local_experts_override = 0, size_t exact_vram_cap_bytes = 0,
              bool nvme_uva_zerocopy = false) {
        destroy();
        num_moe_layers_ = num_moe_layers;
        num_experts_ = num_experts;
        hidden_size_ = hidden_size;
        moe_inter_ = moe_inter;
        use_uva_zerocopy_ = use_uva_zerocopy;
        nvme_uva_zerocopy_ = nvme_uva_zerocopy;

        layouts_[(int)ErgoExpertQuant::MXFP4] = ErgoExpertLayout::make(ErgoExpertQuant::MXFP4, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q3_G32] = ErgoExpertLayout::make(ErgoExpertQuant::Q3_G32, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q2_G32] = ErgoExpertLayout::make(ErgoExpertQuant::Q2_G32, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q2_G64] = ErgoExpertLayout::make(ErgoExpertQuant::Q2_G64, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q2_UP_Q3_DN] = ErgoExpertLayout::make(ErgoExpertQuant::Q2_UP_Q3_DN, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q2_K_ASYM] = ErgoExpertLayout::make(ErgoExpertQuant::Q2_K_ASYM, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q3_G64] = ErgoExpertLayout::make(ErgoExpertQuant::Q3_G64, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q2_K_H64] = ErgoExpertLayout::make(ErgoExpertQuant::Q2_K_H64, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q1_58_H64] = ErgoExpertLayout::make(ErgoExpertQuant::Q1_58_H64, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::EXL3] = ErgoExpertLayout::make(ErgoExpertQuant::EXL3, hidden_size, moe_inter);

        slot_stride_ = (slot_stride_override > 0)
            ? ErgoExpertLayout::align64(slot_stride_override)
            : layouts_[(int)ErgoExpertQuant::MXFP4].total_bytes;
        const int total_experts = num_moe_layers * num_experts;
        const int effective_experts = (local_experts_override > 0) ? local_experts_override : total_experts;
        entries_.assign(total_experts, ErgoExpertEntry{});
        hit_counts_.assign(total_experts, 0u);
        last_seen_step_.assign(total_experts, 0u);

        size_t stage_bytes = slot_stride_ * 2u;
        size_t pool_budget = (vram_budget_bytes > stage_bytes) ? (vram_budget_bytes - stage_bytes) : 0u;
        pool_total_bytes_ = pool_budget & ~size_t(63u);

        size_t max_needed = (exact_vram_cap_bytes > 0)
            ? ErgoExpertLayout::align64(exact_vram_cap_bytes)
            : (size_t)effective_experts * slot_stride_;
        const bool all_fit_in_vram = (pool_total_bytes_ >= max_needed);
        if (pool_total_bytes_ > max_needed) pool_total_bytes_ = max_needed;

        int max_slots_at_stride = expert_slot_count(pool_total_bytes_, slot_stride_, effective_experts);
        num_dynamic_slots_ = (!all_fit_in_vram && max_slots_at_stride < effective_experts)
            ? std::min(reserve_dynamic_slots, max_slots_at_stride)
            : 0;
        size_t dyn_bytes = (size_t)num_dynamic_slots_ * slot_stride_;
        pinned_vram_budget_bytes_ = (pool_total_bytes_ > dyn_bytes) ? (pool_total_bytes_ - dyn_bytes) : 0u;
        pinned_vram_bytes_used_ = 0;
        pinned_vram_experts_used_ = 0;
        dyn_slots_filled_ = 0;

        if (pool_total_bytes_ > 0) {
            cudaError_t err = cudaMalloc(&d_vram_pool_, pool_total_bytes_);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("ErgoTierPool VRAM alloc failed: ") + cudaGetErrorString(err));
            }
            d_dynamic_base_ = d_vram_pool_ + pinned_vram_budget_bytes_;
        }
        for (int i = 0; i < 2; ++i) {
            cudaError_t err = cudaMalloc(&d_stage_[i], slot_stride_);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("ErgoTierPool staging alloc failed: ") + cudaGetErrorString(err));
            }
            cudaEventCreateWithFlags(&stage_ready_ev_[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&stage_done_ev_[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&stage_promo_done_ev_[i], cudaEventDisableTiming);
            prefetched_[i] = PrefetchSlot{};
        }
        for (int i = 0; i < kNvmeSlots; ++i) {
            unsigned int alloc_flags = nvme_uva_zerocopy_ ? cudaHostAllocMapped : cudaHostAllocDefault;
            cudaError_t err = cudaHostAlloc(&h_nvme_stage_[i], slot_stride_, alloc_flags);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("ErgoTierPool NVMe host staging alloc failed: ") + cudaGetErrorString(err));
            }
            d_nvme_stage_[i] = nullptr;
            if (nvme_uva_zerocopy_) {
                void* dptr = nullptr;
                if (cudaHostGetDevicePointer(&dptr, h_nvme_stage_[i], 0) == cudaSuccess && dptr != nullptr) {
                    d_nvme_stage_[i] = static_cast<uint8_t*>(dptr);
                } else {
                    cudaGetLastError();
                }
            }
            cudaEventCreateWithFlags(&nvme_stage_ev_[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&nvme_promo_ev_[i], cudaEventDisableTiming);
            nvme_owner_[i] = -1;
        }
        cudaStreamCreateWithFlags(&promo_stream_, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&dma_stream_, cudaStreamNonBlocking);

        dyn_slots_.resize(num_dynamic_slots_);
        for (auto& s : dyn_slots_) {
            cudaEventCreateWithFlags(&s.done_ev, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&s.use_done_ev, cudaEventDisableTiming);
        }
        decay_period_ = TierLfuAgedLruPolicy::decay_period(std::max(1, num_dynamic_slots_));
        initialized_ = true;
    }

    bool init_peer_gpu(int dev, size_t budget_bytes) {
        if (dev < 1 || dev > kMaxPeerGpus) return false;
        size_t stage_bytes = slot_stride_ * 2u;
        if (budget_bytes <= stage_bytes) return false;
        auto& p = peers_[dev - 1];
        cudaSetDevice(dev);
        size_t budget = (budget_bytes - stage_bytes) & ~size_t(63u);
        size_t max_needed = (size_t)num_moe_layers_ * (size_t)num_experts_ * slot_stride_;
        if (budget > max_needed) budget = max_needed;
        if (cudaMalloc(&p.d_vram_pool, budget) != cudaSuccess) {
            cudaSetDevice(0);
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (cudaMalloc(&p.d_stage[i], slot_stride_) != cudaSuccess) {
                cudaFree(p.d_vram_pool);
                p.d_vram_pool = nullptr;
                for (int j = 0; j < i; ++j) {
                    cudaFree(p.d_stage[j]);
                    p.d_stage[j] = nullptr;
                }
                cudaSetDevice(0);
                return false;
            }
        }
        cudaSetDevice(0);
        p.vram_budget_bytes = budget;
        p.vram_bytes_used = 0;
        p.vram_experts_used = 0;
        p.active = true;
        return true;
    }

    bool init_peer_gpu1(size_t gpu1_budget_bytes) { return init_peer_gpu(1, gpu1_budget_bytes); }

    bool has_peer_gpu(int dev) const {
        return (dev >= 1 && dev <= kMaxPeerGpus) && peers_[dev - 1].active;
    }
    bool has_gpu1() const { return has_peer_gpu(1); }

    size_t remaining_peer_vram_bytes(int dev) const {
        if (dev < 1 || dev > kMaxPeerGpus) return 0u;
        const auto& p = peers_[dev - 1];
        return (p.vram_budget_bytes > p.vram_bytes_used) ? (p.vram_budget_bytes - p.vram_bytes_used) : 0u;
    }
    size_t remaining_gpu1_vram_bytes() const { return remaining_peer_vram_bytes(1); }

    int num_peer_vram_experts(int dev) const {
        return (dev >= 1 && dev <= kMaxPeerGpus) ? peers_[dev - 1].vram_experts_used : 0;
    }
    int total_peer_vram_experts() const {
        int tot = 0;
        for (int p = 0; p < kMaxPeerGpus; ++p) tot += peers_[p].vram_experts_used;
        return tot;
    }
    int num_gpu1_vram_experts() const { return num_peer_vram_experts(1); }

    uint8_t* peer_stage_ptr(int dev, int buf) const {
        return (dev >= 1 && dev <= kMaxPeerGpus) ? peers_[dev - 1].d_stage[buf & 1] : nullptr;
    }
    uint8_t* gpu1_stage_ptr(int buf) const { return peer_stage_ptr(1, buf); }

    bool register_vram_pinned_expert_peer(int dev, int moe_layer, int expert, ErgoExpertQuant q,
                                          const uint8_t* h_src, size_t blob_bytes, cudaStream_t pstream,
                                          uint16_t up_bpb = 0, uint16_t down_bpb = 0) {
        if (dev < 1 || dev > kMaxPeerGpus || !peers_[dev - 1].active) return false;
        auto& p = peers_[dev - 1];
        size_t aligned = ErgoExpertLayout::align64(blob_bytes);
        if (p.vram_bytes_used + aligned > p.vram_budget_bytes || blob_bytes > slot_stride_) return false;
        uint8_t* dst = p.d_vram_pool + p.vram_bytes_used;
        p.vram_bytes_used += aligned;
        ++p.vram_experts_used;
        cudaSetDevice(dev);
        cudaMemcpyAsync(dst, h_src, blob_bytes, cudaMemcpyHostToDevice, pstream);
        cudaSetDevice(0);

        int idx = flat_idx(moe_layer, expert);
        auto& e = entries_[idx];
        e.quant = q;
        e.up_bpb = up_bpb;
        e.down_bpb = down_bpb;
        e.blob_bytes = blob_bytes;
        e.h_pinned = nullptr;
        e.d_uva = nullptr;
        e.vram_ptr = dst;
        e.vram_slot = -1;
        e.vram_dev = (int8_t)dev;
        e.vram_pinned = true;
        return true;
    }

    bool register_vram_pinned_expert_gpu1(int moe_layer, int expert, ErgoExpertQuant q,
                                          const uint8_t* h_src, size_t blob_bytes, cudaStream_t g1_stream) {
        return register_vram_pinned_expert_peer(1, moe_layer, expert, q, h_src, blob_bytes, g1_stream);
    }

    bool is_peer_vram_expert(int moe_layer, int expert, int& out_dev,
                             const uint8_t*& out_ptr, ErgoExpertQuant& out_q) const {
        const auto& e = entries_[flat_idx(moe_layer, expert)];
        if (e.vram_pinned && e.vram_dev >= 1 && e.vram_ptr != nullptr) {
            out_dev = (int)e.vram_dev;
            out_ptr = e.vram_ptr;
            out_q = e.quant;
            return true;
        }
        return false;
    }

    bool is_gpu1_vram_expert(int moe_layer, int expert, const uint8_t*& out_ptr, ErgoExpertQuant& out_q) const {
        int dev = 0;
        return is_peer_vram_expert(moe_layer, expert, dev, out_ptr, out_q) && dev == 1;
    }

    size_t remaining_pinned_vram_bytes() const {
        return (pinned_vram_budget_bytes_ > pinned_vram_bytes_used_)
            ? (pinned_vram_budget_bytes_ - pinned_vram_bytes_used_)
            : 0u;
    }

    int remaining_pinned_vram_slots() const {
        return (slot_stride_ > 0) ? (int)(remaining_pinned_vram_bytes() / slot_stride_) : 0;
    }

    bool register_vram_pinned_expert(int moe_layer, int expert, ErgoExpertQuant q,
                                     const uint8_t* h_src, size_t blob_bytes, cudaStream_t stream,
                                     uint16_t up_bpb = 0, uint16_t down_bpb = 0) {
        size_t aligned = ErgoExpertLayout::align64(blob_bytes);
        if (pinned_vram_bytes_used_ + aligned > pinned_vram_budget_bytes_ || blob_bytes > slot_stride_) return false;
        uint8_t* dst = d_vram_pool_ + pinned_vram_bytes_used_;
        pinned_vram_bytes_used_ += aligned;
        ++pinned_vram_experts_used_;
        cudaMemcpyAsync(dst, h_src, blob_bytes, cudaMemcpyHostToDevice, stream);

        int idx = flat_idx(moe_layer, expert);
        auto& e = entries_[idx];
        e.quant = q;
        e.up_bpb = up_bpb;
        e.down_bpb = down_bpb;
        e.blob_bytes = blob_bytes;
        e.h_pinned = nullptr;
        e.d_uva = nullptr;
        e.vram_ptr = dst;
        e.vram_slot = -1;
        e.vram_pinned = true;
        return true;
    }

    uint8_t* alloc_layer_pinned_buffer(size_t total_bytes) {
        if (total_bytes == 0) return nullptr;
        uint8_t* ptr = nullptr;
        unsigned int flags = use_uva_zerocopy_ ? cudaHostAllocMapped : cudaHostAllocDefault;
        cudaError_t err = cudaHostAlloc(&ptr, total_bytes, flags);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("ErgoTierPool pinned DDR5 alloc failed: ") + cudaGetErrorString(err));
        }
        pinned_blocks_.push_back(ptr);
        return ptr;
    }

    void register_ram_expert(int moe_layer, int expert, ErgoExpertQuant q, uint8_t* h_pinned_ptr, size_t blob_bytes,
                             uint16_t up_bpb = 0, uint16_t down_bpb = 0) {
        if (blob_bytes > slot_stride_) {
            throw std::runtime_error("ErgoTierPool RAM expert blob (" + std::to_string(blob_bytes) +
                                     " bytes) exceeds staging stride (" + std::to_string(slot_stride_) + " bytes)");
        }
        int idx = flat_idx(moe_layer, expert);
        auto& e = entries_[idx];
        e.quant = q;
        e.up_bpb = up_bpb;
        e.down_bpb = down_bpb;
        e.blob_bytes = blob_bytes;
        e.h_pinned = h_pinned_ptr;
        e.vram_ptr = nullptr;
        e.vram_slot = -1;
        e.vram_pinned = false;
        if (use_uva_zerocopy_ && h_pinned_ptr) {
            void* dptr = nullptr;
            if (cudaHostGetDevicePointer(&dptr, h_pinned_ptr, 0) == cudaSuccess) {
                e.d_uva = static_cast<uint8_t*>(dptr);
            }
        }
    }

    void set_nvme_reader(std::function<void(const std::string&, size_t, uint8_t*, size_t)> fn) {
        nvme_reader_ = std::move(fn);
    }

    void set_exl3_nvme_reader(std::function<void(const std::string&, uint16_t, uint16_t, uint8_t*, size_t)> fn) {
        exl3_nvme_reader_ = std::move(fn);
    }

    void register_nvme_expert(int moe_layer, int expert, ErgoExpertQuant q,
                              const std::string& tensor, size_t off, size_t blob_bytes,
                              uint16_t up_bpb = 0, uint16_t down_bpb = 0) {
        if (blob_bytes > slot_stride_) {
            throw std::runtime_error("ErgoTierPool NVMe expert blob (" + std::to_string(blob_bytes) +
                                     " bytes) exceeds staging stride (" + std::to_string(slot_stride_) + " bytes)");
        }
        int idx = flat_idx(moe_layer, expert);
        auto& e = entries_[idx];
        e.quant = q;
        e.up_bpb = up_bpb;
        e.down_bpb = down_bpb;
        e.blob_bytes = blob_bytes;
        e.h_pinned = nullptr;
        e.d_uva = nullptr;
        e.vram_ptr = nullptr;
        e.nvme_tensor = tensor;
        e.nvme_off = off;
        e.vram_slot = -1;
        e.vram_pinned = false;
        ++nvme_experts_count_;
    }

    int num_nvme_experts() const { return nvme_experts_count_; }
    bool has_offloaded_experts() const {
        if (nvme_experts_count_ > 0) return true;
        for (const auto& e : entries_) {
            if (e.h_pinned != nullptr) return true;
        }
        return false;
    }

    const ErgoExpertLayout& layout_for(ErgoExpertQuant q) const {
        return layouts_[(int)q];
    }

    ErgoExpertLayout layout_for_expert(ErgoExpertQuant q, uint16_t up_bpb, uint16_t down_bpb) const {
        if (q == ErgoExpertQuant::EXL3 && up_bpb > 0 && down_bpb > 0) {
            return ErgoExpertLayout::make_exl3(hidden_size_, moe_inter_, up_bpb, down_bpb);
        }
        return layouts_[(int)q];
    }

    ErgoExpertLayout layout_for(int moe_layer, int expert) const {
        const auto& e = entries_[flat_idx(moe_layer, expert)];
        return layout_for_expert(e.quant, e.up_bpb, e.down_bpb);
    }

    bool is_ram_only_expert(int moe_layer, int expert, const uint8_t*& h_ptr, ErgoExpertQuant& q) const {
        const auto& e = entries_[flat_idx(moe_layer, expert)];
        if (e.vram_pinned || e.vram_slot >= 0 || e.h_pinned == nullptr) return false;
        h_ptr = e.h_pinned;
        q = e.quant;
        return true;
    }

    bool is_vram_resident(int moe_layer, int expert) const {
        const auto& e = entries_[flat_idx(moe_layer, expert)];
        return e.vram_pinned || e.vram_slot >= 0;
    }

    bool is_nvme_expert(int moe_layer, int expert) const {
        const auto& e = entries_[flat_idx(moe_layer, expert)];
        return !e.vram_pinned && e.vram_slot < 0 && e.h_pinned == nullptr;
    }

    void prefetch_nvme_slot(int moe_layer, int expert, int nvme_slot) {
        nvme_slot &= (kNvmeSlots - 1);
        const int idx = flat_idx(moe_layer, expert);
        if (nvme_owner_[nvme_slot] == idx) return;
        const auto& ent = entries_[idx];
        if (ent.vram_pinned || ent.vram_slot >= 0 || ent.h_pinned != nullptr) return;
        start_nvme_threads();
        const ErgoExpertQuant quant = ent.quant;
        const uint16_t up_bpb = ent.up_bpb;
        const uint16_t down_bpb = ent.down_bpb;
        const std::string tensor = ent.nvme_tensor;
        const size_t off = ent.nvme_off;
        const size_t len = ent.blob_bytes;
        replace_expert_slot(nvme_owner_[nvme_slot], idx, [&] {
            nvme_queue_.submit(nvme_slot, [this, nvme_slot, quant, up_bpb, down_bpb, tensor, off, len]() {
                cudaError_t serr = cudaEventSynchronize(nvme_stage_ev_[nvme_slot]);
                if (serr != cudaSuccess) {
                    throw std::runtime_error(std::string("ErgoTierPool NVMe stage sync failed: ") + cudaGetErrorString(serr));
                }
                if (d_nvme_stage_[nvme_slot]) {
                    cudaError_t perr = cudaEventSynchronize(nvme_promo_ev_[nvme_slot]);
                    if (perr != cudaSuccess) {
                        throw std::runtime_error(std::string("ErgoTierPool NVMe promo sync failed: ") + cudaGetErrorString(perr));
                    }
                }
                if (quant == ErgoExpertQuant::EXL3) {
                    if (!exl3_nvme_reader_) {
                        throw std::runtime_error("ErgoTierPool EXL3 NVMe reader is not configured");
                    }
                    exl3_nvme_reader_(tensor, up_bpb, down_bpb, h_nvme_stage_[nvme_slot], len);
                } else {
                    if (!nvme_reader_) {
                        throw std::runtime_error("ErgoTierPool NVMe reader is not configured");
                    }
                    nvme_reader_(tensor, off, h_nvme_stage_[nvme_slot], len);
                }
            });
        });
    }

    void prefetch_expert(int moe_layer, int expert, int buf) {
        int nvme_slot = buf & (kNvmeSlots - 1);
        buf &= 1;
        const auto& ent = entries_[flat_idx(moe_layer, expert)];
        if (ent.vram_pinned) {
            prefetched_[buf] = PrefetchSlot{};
            return;
        }
        if (ent.vram_slot >= 0) {
            prefetched_[buf] = PrefetchSlot{};
            return;
        }
        if (use_uva_zerocopy_ && ent.d_uva) {
            prefetched_[buf] = PrefetchSlot{};
            return;
        }
        if (ent.h_pinned != nullptr) {
            cudaStreamWaitEvent(dma_stream_, stage_done_ev_[buf], 0);
            cudaStreamWaitEvent(dma_stream_, stage_promo_done_ev_[buf], 0);
            cudaMemcpyAsync(d_stage_[buf], ent.h_pinned, ent.blob_bytes, cudaMemcpyHostToDevice, dma_stream_);
            cudaEventRecord(stage_ready_ev_[buf], dma_stream_);
            prefetched_[buf] = PrefetchSlot{moe_layer, expert, PrefetchKind::RAM};
            return;
        }
        prefetched_[buf] = PrefetchSlot{};
        if (nvme_owner_[nvme_slot] != flat_idx(moe_layer, expert))
            prefetch_nvme_slot(moe_layer, expert, nvme_slot);
    }

    static constexpr int nvme_slot_count() { return kNvmeSlots; }

    ErgoAcquiredExpert acquire_prefetched(int moe_layer, int expert, int seq_idx, cudaStream_t compute_stream,
                                          bool allow_promote = true, int nvme_slot_override = -1) {
        int nvme_slot = (nvme_slot_override >= 0 ? nvme_slot_override : seq_idx) & (kNvmeSlots - 1);
        int buf = seq_idx & 1;
        ++step_counter_;
        ++stats_.total_expert_calls;
        if (decay_period_ > 0 && (step_counter_ % decay_period_) == 0) {
            TierLfuAgedLruPolicy::decay(hit_counts_);
            ++stats_.lfu_decays;
        }

        const int idx = flat_idx(moe_layer, expert);
        auto& ent = entries_[idx];
        uint32_t score = ++hit_counts_[idx];
        const uint64_t prev_seen_step = last_seen_step_[idx];
        last_seen_step_[idx] = step_counter_;

        if (ent.vram_pinned) {
            ++stats_.vram_hits;
            return ErgoAcquiredExpert{ent.vram_ptr, ent.quant, -1, true, ent.up_bpb, ent.down_bpb};
        }
        if (ent.vram_slot >= 0) {
            auto& vs = dyn_slots_[ent.vram_slot];
            if (vs.promo_inflight) {
                if (cudaEventQuery(vs.done_ev) == cudaSuccess) {
                    vs.promo_inflight = false;
                } else {
                    cudaStreamWaitEvent(compute_stream, vs.done_ev, 0);
                }
            }
            vs.last_step = step_counter_;
            ++stats_.vram_hits;
            return ErgoAcquiredExpert{ent.vram_ptr, ent.quant, -1, true, ent.up_bpb, ent.down_bpb};
        }

        if (use_uva_zerocopy_ && ent.d_uva) {
            ++stats_.ram_uva_zerocopy;
            if (allow_promote) maybe_promote(moe_layer, expert, idx, score, prev_seen_step, ent, compute_stream);
            return ErgoAcquiredExpert{ent.d_uva, ent.quant, -1, false, ent.up_bpb, ent.down_bpb};
        }

        auto& pf = prefetched_[buf];
        if (pf.moe_layer == moe_layer && pf.expert == expert && pf.kind == PrefetchKind::RAM) {
            pf = PrefetchSlot{};
            cudaStreamWaitEvent(compute_stream, stage_ready_ev_[buf], 0);
            ++stats_.ram_pinned_dmas;
            ++stats_.pcie_streams;
            if (allow_promote) maybe_promote(moe_layer, expert, idx, score, prev_seen_step, ent, compute_stream);
            return ErgoAcquiredExpert{d_stage_[buf], ent.quant, buf, false, ent.up_bpb, ent.down_bpb};
        }

        pf = PrefetchSlot{};
        if (nvme_owner_[nvme_slot] == idx) {
            nvme_owner_[nvme_slot] = -1;
            wait_nvme_buf(nvme_slot, true);
            stats_.nvme_bytes_read += ent.blob_bytes;
            ++stats_.ram_lru_misses;
            ++stats_.pcie_streams;
            if (d_nvme_stage_[nvme_slot]) {
                const int uva_tag = -2 - nvme_slot;
                if (allow_promote) maybe_promote(moe_layer, expert, idx, score, prev_seen_step, ent, compute_stream, d_nvme_stage_[nvme_slot], uva_tag);
                return ErgoAcquiredExpert{d_nvme_stage_[nvme_slot], ent.quant, uva_tag, false, ent.up_bpb, ent.down_bpb};
            }
            cudaStreamWaitEvent(dma_stream_, stage_done_ev_[buf], 0);
            cudaStreamWaitEvent(dma_stream_, stage_promo_done_ev_[buf], 0);
            cudaMemcpyAsync(d_stage_[buf], h_nvme_stage_[nvme_slot], ent.blob_bytes, cudaMemcpyHostToDevice, dma_stream_);
            cudaEventRecord(nvme_stage_ev_[nvme_slot], dma_stream_);
            cudaEventRecord(stage_ready_ev_[buf], dma_stream_);
            cudaStreamWaitEvent(compute_stream, stage_ready_ev_[buf], 0);
            if (allow_promote) maybe_promote(moe_layer, expert, idx, score, prev_seen_step, ent, compute_stream, d_stage_[buf], buf);
            return ErgoAcquiredExpert{d_stage_[buf], ent.quant, buf, false, ent.up_bpb, ent.down_bpb};
        }

        if (ent.h_pinned != nullptr) {
            cudaStreamWaitEvent(dma_stream_, stage_done_ev_[buf], 0);
            cudaStreamWaitEvent(dma_stream_, stage_promo_done_ev_[buf], 0);
            cudaMemcpyAsync(d_stage_[buf], ent.h_pinned, ent.blob_bytes, cudaMemcpyHostToDevice, dma_stream_);
            cudaEventRecord(stage_ready_ev_[buf], dma_stream_);
            cudaStreamWaitEvent(compute_stream, stage_ready_ev_[buf], 0);
            ++stats_.ram_pinned_dmas;
            ++stats_.pcie_streams;
            if (allow_promote) maybe_promote(moe_layer, expert, idx, score, prev_seen_step, ent, compute_stream);
            return ErgoAcquiredExpert{d_stage_[buf], ent.quant, buf, false, ent.up_bpb, ent.down_bpb};
        }

        nvme_owner_[nvme_slot] = -1;
        wait_nvme_buf(nvme_slot, false);
        cudaError_t serr = cudaEventSynchronize(nvme_stage_ev_[nvme_slot]);
        if (serr != cudaSuccess) {
            throw std::runtime_error(std::string("ErgoTierPool NVMe stage sync failed: ") + cudaGetErrorString(serr));
        }
        if (d_nvme_stage_[nvme_slot]) {
            cudaError_t perr = cudaEventSynchronize(nvme_promo_ev_[nvme_slot]);
            if (perr != cudaSuccess) {
                throw std::runtime_error(std::string("ErgoTierPool NVMe promo sync failed: ") + cudaGetErrorString(perr));
            }
        }
        if (ent.quant == ErgoExpertQuant::EXL3) {
            if (!exl3_nvme_reader_) {
                throw std::runtime_error("ErgoTierPool EXL3 NVMe reader is not configured");
            }
            exl3_nvme_reader_(ent.nvme_tensor, ent.up_bpb, ent.down_bpb, h_nvme_stage_[nvme_slot], ent.blob_bytes);
        } else {
            if (!nvme_reader_) {
                throw std::runtime_error("ErgoTierPool NVMe reader is not configured");
            }
            nvme_reader_(ent.nvme_tensor, ent.nvme_off, h_nvme_stage_[nvme_slot], ent.blob_bytes);
        }
        stats_.nvme_bytes_read += ent.blob_bytes;
        ++stats_.ram_lru_misses;
        ++stats_.pcie_streams;
        if (d_nvme_stage_[nvme_slot]) {
            const int uva_tag = -2 - nvme_slot;
            if (allow_promote) maybe_promote(moe_layer, expert, idx, score, prev_seen_step, ent, compute_stream, d_nvme_stage_[nvme_slot], uva_tag);
            return ErgoAcquiredExpert{d_nvme_stage_[nvme_slot], ent.quant, uva_tag, false, ent.up_bpb, ent.down_bpb};
        }
        cudaStreamWaitEvent(dma_stream_, stage_done_ev_[buf], 0);
        cudaStreamWaitEvent(dma_stream_, stage_promo_done_ev_[buf], 0);
        cudaMemcpyAsync(d_stage_[buf], h_nvme_stage_[nvme_slot], ent.blob_bytes, cudaMemcpyHostToDevice, dma_stream_);
        cudaEventRecord(nvme_stage_ev_[nvme_slot], dma_stream_);
        cudaEventRecord(stage_ready_ev_[buf], dma_stream_);
        cudaStreamWaitEvent(compute_stream, stage_ready_ev_[buf], 0);
        if (allow_promote) maybe_promote(moe_layer, expert, idx, score, prev_seen_step, ent, compute_stream, d_stage_[buf], buf);
        return ErgoAcquiredExpert{d_stage_[buf], ent.quant, buf, false, ent.up_bpb, ent.down_bpb};
    }

    void release_stage(int buf, cudaStream_t compute_stream) {
        if (buf >= 0) {
            cudaEventRecord(stage_done_ev_[buf & 1], compute_stream);
        } else if (buf <= -2) {
            cudaEventRecord(nvme_stage_ev_[(-2 - buf) & (kNvmeSlots - 1)], compute_stream);
        }
    }

    const uint8_t* acquire_expert_blob(int moe_layer, int expert, ErgoExpertQuant& out_q, cudaStream_t compute_stream) {
        int buf = stage_toggle_;
        stage_toggle_ ^= 1;
        auto acq = acquire_prefetched(moe_layer, expert, buf, compute_stream);
        out_q = acq.quant;
        return acq.ptr;
    }

    int num_vram_slots() const { return pinned_vram_experts_used_ + num_dynamic_slots_; }
    int num_pinned_vram_slots() const { return pinned_vram_experts_used_; }
    int max_pinned_vram_slots() const { return pinned_vram_experts_used_; }
    int num_dynamic_vram_slots() const { return num_dynamic_slots_; }
    void record_cpu_execution(uint64_t count = 1) {
        stats_.total_expert_calls += count;
        stats_.cpu_executions += count;
    }

    void record_peer_execution(uint64_t vram_hits, uint64_t pcie_streams = 0) {
        stats_.total_expert_calls += vram_hits + pcie_streams;
        stats_.vram_hits += vram_hits;
        stats_.pcie_streams += pcie_streams;
    }

    const TierManagerStats& stats() const { return stats_; }
};

}
