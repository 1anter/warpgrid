#pragma once
// Shared host-side Cold-MoE offload primitives for Qwen4 ROCm.
// Built directly on src/expert_offload.hpp and src/tier_policy.hpp so ROCm and
// CUDA share the same slot sizing, victim selection, transactional slot
// replacement, bounds-checked expert read batches, and async read queue.
#include "expert_offload.hpp"
#include "models/qwen4/config.hpp"
#include "safetensors.hpp"
#include "tier_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {

// Disk-backed expert tensor slices for one routed NVFP4 expert (cold-MoE mode).
struct Qwen4ColdExpertSlices {
    SafetensorsFile::ResolvedSlice w_gate;
    SafetensorsFile::ResolvedSlice w_gate_sc;
    SafetensorsFile::ResolvedSlice w_gate_gs;
    SafetensorsFile::ResolvedSlice w_up;
    SafetensorsFile::ResolvedSlice w_up_sc;
    SafetensorsFile::ResolvedSlice w_up_gs;
    SafetensorsFile::ResolvedSlice w_down;
    SafetensorsFile::ResolvedSlice w_down_sc;
    SafetensorsFile::ResolvedSlice w_down_gs;
};

// Contiguous host staging layout for one Qwen4 NVFP4 routed expert.
struct Qwen4ColdExpertStageLayout {
    size_t gate_w_bytes = 0;
    size_t gate_sc_bytes = 0;
    size_t down_w_bytes = 0;
    size_t down_sc_bytes = 0;
    size_t off_gate_w = 0;
    size_t off_gate_sc = 0;
    size_t off_up_w = 0;
    size_t off_up_sc = 0;
    size_t off_down_w = 0;
    size_t off_down_sc = 0;
    size_t off_gs = 0;
    size_t raw_bytes = 0;
    size_t aligned_bytes = 0; // 64B-aligned slot stride for pinned async DMA ring

    static Qwen4ColdExpertStageLayout make(size_t gate_w, size_t gate_sc,
                                           size_t down_w, size_t down_sc) {
        Qwen4ColdExpertStageLayout lo{};
        lo.gate_w_bytes = gate_w;
        lo.gate_sc_bytes = gate_sc;
        lo.down_w_bytes = down_w;
        lo.down_sc_bytes = down_sc;
        size_t cur = 0;
        lo.off_gate_w = cur;
        cur += gate_w;
        lo.off_gate_sc = cur;
        cur += gate_sc;
        lo.off_up_w = cur;
        cur += gate_w;
        lo.off_up_sc = cur;
        cur += gate_sc;
        lo.off_down_w = cur;
        cur += down_w;
        lo.off_down_sc = cur;
        cur += down_sc;
        cur = (cur + 3u) & ~size_t(3u);
        lo.off_gs = cur;
        cur += 3u * sizeof(float);
        lo.raw_bytes = cur;
        lo.aligned_bytes = (cur + 63u) & ~size_t(63u);
        return lo;
    }

    // Consistent env parsing shared by loader and VRAM estimator:
    // values <= 0 or non-numeric mean "unset / use default or budget".
    static int parse_pool_slots_env(const char* env_val) {
        if (!env_val || !*env_val) return 0;
        char* end = nullptr;
        const long v = std::strtol(env_val, &end, 10);
        if (end == env_val || *end != '\0' || v <= 0) return 0;
        return (v > std::numeric_limits<int>::max())
            ? std::numeric_limits<int>::max()
            : static_cast<int>(v);
    }

    static double parse_positive_gb_env(const char* env_val) {
        if (!env_val || !*env_val) return 0.0;
        char* end = nullptr;
        const double v = std::strtod(env_val, &end);
        if (end == env_val || *end != '\0' || !std::isfinite(v) || v <= 0.0) return 0.0;
        return v;
    }

    // Clamp a requested VRAM pool budget (in GiB) against live available VRAM
    // after subtracting backend reservations (KV caches, prefix pool, scratch,
    // and headroom). Matches CUDA model.cu's free_after - headroom clamping.
    static size_t clamp_vram_budget_bytes(double requested_budget_gb,
                                          size_t free_vram_bytes,
                                          size_t reserve_bytes) {
        const size_t avail = (free_vram_bytes > reserve_bytes)
            ? (free_vram_bytes - reserve_bytes)
            : 0u;
        if (!(requested_budget_gb > 0.0) || !std::isfinite(requested_budget_gb)) {
            return avail;
        }
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const double req_d = requested_budget_gb * kGiB;
        if (req_d >= static_cast<double>(avail)) return avail;
        return static_cast<size_t>(req_d);
    }

    // Shared estimate of post-pool VRAM reservations (per-slot KV/linear/PLE
    // state, optional KV stage, optional RadixPrefixCache pool + snapshots, and
    // safety margin) so the loader and q4_vram_fit_max_seq clamp pool sizing
    // with the exact same reservation math.
    static size_t estimate_post_pool_vram_reserve(const Qwen4Config& cfg,
                                                  int max_seq,
                                                  int max_slots,
                                                  int chunk,
                                                  bool kv_stream,
                                                  double prefix_gb,
                                                  size_t margin_bytes = (2ULL << 30)) {
        const int eff_slots = std::max(1, max_slots);
        const int eff_seq = std::max(1, max_seq);
        const int n_lin = !cfg.is_linear_layer.empty()
            ? static_cast<int>(std::count(cfg.is_linear_layer.begin(), cfg.is_linear_layer.end(), true))
            : 30;
        const int n_full = std::max(0, cfg.num_hidden_layers - n_lin);
        const int lin_conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                               + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        const size_t lin_per_layer =
            static_cast<size_t>(std::max(0, cfg.linear_conv_kernel_dim - 1)) *
                static_cast<size_t>(lin_conv_dim) * 2u +
            static_cast<size_t>(cfg.linear_num_value_heads) *
                static_cast<size_t>(cfg.linear_key_head_dim) *
                static_cast<size_t>(cfg.linear_value_head_dim) * 4u;
        const size_t kv_per_seq =
            4u * static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim);
        const size_t ple_conv_state =
            static_cast<size_t>(std::max(0, cfg.ple_conv_kernel_size - 1)) *
            static_cast<size_t>(cfg.ngram_size) *
            static_cast<size_t>(cfg.hc_count) *
            static_cast<size_t>(cfg.hidden_size) * 2u;

        size_t prefix_bytes = 0;
        if (prefix_gb > 0.0 && n_full > 0 && cfg.indexer_compress_ratio > 0) {
            constexpr size_t kKvBlockSize = 64;
            const size_t blk_kv = kKvBlockSize * static_cast<size_t>(cfg.num_key_value_heads) *
                                  static_cast<size_t>(cfg.head_dim);
            const size_t blk_idx = (kKvBlockSize / static_cast<size_t>(cfg.indexer_compress_ratio)) *
                                   static_cast<size_t>(cfg.indexer_head_dim);
            const size_t bytes_per_block = static_cast<size_t>(n_full) * (2u * blk_kv + blk_idx) * 2u;
            const size_t cap_blocks = (bytes_per_block > 0)
                ? static_cast<size_t>(prefix_gb * 1073741824.0 / static_cast<double>(bytes_per_block))
                : 0u;
            const size_t snap_per = static_cast<size_t>(n_lin) * lin_per_layer +
                static_cast<size_t>(n_full) * static_cast<size_t>(cfg.indexer_compress_ratio) *
                    static_cast<size_t>(cfg.indexer_head_dim) * 2u +
                ple_conv_state;
            const size_t bps = static_cast<size_t>((eff_seq + static_cast<int>(kKvBlockSize) - 1) /
                                                   static_cast<int>(kKvBlockSize));
            const size_t nblocks = std::max({size_t(512), bps,
                                             std::min(static_cast<size_t>(eff_slots) * bps, cap_blocks)});
            prefix_bytes = bytes_per_block * nblocks + 16u * snap_per;
        }

        const size_t kv_slot = kv_stream ? 0u : static_cast<size_t>(n_full) * static_cast<size_t>(eff_seq) * kv_per_seq;
        const size_t groups = (cfg.indexer_compress_ratio > 0)
            ? static_cast<size_t>(eff_seq / cfg.indexer_compress_ratio + 2)
            : 2u;
        const size_t index_slot = static_cast<size_t>(n_full) *
            (static_cast<size_t>(cfg.indexer_compress_ratio) + groups) *
            static_cast<size_t>(cfg.indexer_head_dim) * 2u;
        const size_t per_slot = lin_per_layer * static_cast<size_t>(n_lin) + index_slot + kv_slot +
            8u * static_cast<size_t>(std::max(0, cfg.ngram_size - 1)) + ple_conv_state +
            static_cast<size_t>(std::max(0, chunk)) * static_cast<size_t>(cfg.hidden_size) * 2u / 8u;
        const size_t stage_bytes = kv_stream ? static_cast<size_t>(eff_seq) * kv_per_seq : 0u;
        return prefix_bytes + margin_bytes + stage_bytes + static_cast<size_t>(eff_slots) * per_slot;
    }

    // Plan VRAM pool slot count using the shared ink::expert_slot_count primitive.
    // Floor defaults to at least one full layer (`min_slots`, typically cfg.num_experts = 256)
    // so prefill chunks never fail with "unique experts exceed pool capacity".
    // When `max_budget_bytes` is bounded (< SIZE_MAX), both `--vram-budget` and the
    // default 4096-slot target are clamped against available free VRAM minus reserves.
    static int plan_pool_slots(int requested_slots, double budget_gb,
                               size_t expert_bytes, int total_experts,
                               int default_slots = 4096, int min_slots = 256,
                               size_t max_budget_bytes = std::numeric_limits<size_t>::max()) {
        if (total_experts <= 0 || expert_bytes == 0) return 0;
        const int floor_slots = std::min(std::max(1, min_slots), total_experts);
        if (requested_slots > 0) {
            return std::max(floor_slots, std::min(total_experts, requested_slots));
        }
        if (budget_gb > 0.0 && std::isfinite(budget_gb)) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            const double req_d = budget_gb * kGiB;
            const double capped_d = (max_budget_bytes < std::numeric_limits<size_t>::max())
                ? std::min(req_d, static_cast<double>(max_budget_bytes))
                : req_d;
            const int fit = expert_slot_count(capped_d,
                                              static_cast<double>(expert_bytes),
                                              total_experts);
            return std::max(floor_slots, fit);
        }
        const int target = std::max(1, default_slots);
        const double target_d = static_cast<double>(target) * static_cast<double>(expert_bytes);
        const double capped_d = (max_budget_bytes < std::numeric_limits<size_t>::max())
            ? std::min(target_d, static_cast<double>(max_budget_bytes))
            : target_d;
        const int fit = expert_slot_count(capped_d,
                                          static_cast<double>(expert_bytes),
                                          total_experts);
        return std::max(floor_slots, fit);
    }

    // Resolve whether Cold-MoE expert streaming should be enabled:
    // explicit WARPGRID_Q4_COLD_MOE=0/1 wins; otherwise default OFF on >40 GiB
    // gfx950 GPUs (e.g. MI350X) where the full 35B model fits resident in VRAM
    // with MFMA pre-swizzled kernels, and ON elsewhere (e.g. 20-24 GiB RDNA3/4).
    static bool resolve_cold_moe_enabled(const char* env_cold_moe,
                                         bool is_gfx950,
                                         size_t free_vram_bytes) {
        (void)is_gfx950;
        if (env_cold_moe && *env_cold_moe) {
            return std::atoi(env_cold_moe) != 0;
        }
        if (free_vram_bytes > (40ULL << 30)) {
            return false;
        }
        return true;
    }

    static bool resolve_nvme_ple_enabled(const char* env_nvme_ple,
                                         size_t free_vram_bytes) {
        if (env_nvme_ple && *env_nvme_ple) {
            return std::atoi(env_nvme_ple) != 0;
        }
        if (free_vram_bytes > (56ULL << 30)) {
            return false;
        }
        return true;
    }

    // Estimate pinned host RAM consumed by kv_stream host K/V mirrors across all
    // slots and full-attention layers (0 when kv_stream is disabled).
    static size_t estimate_kv_stream_host_bytes(const Qwen4Config& cfg,
                                                int max_seq,
                                                int max_slots,
                                                bool kv_stream) {
        if (!kv_stream) return 0u;
        const int eff_slots = std::max(1, max_slots);
        const int eff_seq = std::max(1, max_seq);
        const int n_lin = !cfg.is_linear_layer.empty()
            ? static_cast<int>(std::count(cfg.is_linear_layer.begin(), cfg.is_linear_layer.end(), true))
            : 30;
        const int n_full = std::max(0, cfg.num_hidden_layers - n_lin);
        const size_t kv_per_seq =
            4u * static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim);
        return static_cast<size_t>(eff_slots) * static_cast<size_t>(n_full) *
               static_cast<size_t>(eff_seq) * kv_per_seq;
    }

    // Resolve whether the L2 host RAM tier should be enabled:
    // explicit WARPGRID_Q4_COLD_RAM_TIER=0/1 wins; otherwise `--ram-budget > 0`
    // or `WARPGRID_Q4_COLD_RAM_GB > 0` enables the tier even on <25 GiB hosts,
    // matching CUDA's --ram-budget behavior.
    static bool resolve_ram_tier_enabled(const char* env_ram_tier,
                                         double ram_budget_gb,
                                         double env_ram_gb,
                                         double avail_host_gib,
                                         double auto_threshold_gib = 25.0) {
        if (env_ram_tier && *env_ram_tier) {
            return std::atoi(env_ram_tier) != 0;
        }
        if ((ram_budget_gb > 0.0 && std::isfinite(ram_budget_gb)) ||
            (env_ram_gb > 0.0 && std::isfinite(env_ram_gb))) {
            return true;
        }
        return avail_host_gib >= auto_threshold_gib;
    }

    // Plan L2 host RAM tier slot count using the shared ink::expert_slot_count primitive.
    static int plan_ram_tier_slots(bool ram_tier_enabled, double ram_budget_gb,
                                   size_t expert_bytes, int total_experts) {
        if (!ram_tier_enabled || total_experts <= 0 || expert_bytes == 0) return 0;
        if (ram_budget_gb > 0.0 && std::isfinite(ram_budget_gb)) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            return expert_slot_count(ram_budget_gb * kGiB,
                                     static_cast<double>(expert_bytes),
                                     total_experts);
        }
        const double full_bytes = static_cast<double>(total_experts) * static_cast<double>(expert_bytes);
        return expert_slot_count(full_bytes, static_cast<double>(expert_bytes), total_experts);
    }
};

// Read all 9 NVFP4 expert slices from disk into a host staging buffer using the
// shared bounds-checked ink::ExpertReadBatch primitive.
inline ExpertReadStats read_cold_expert_to_stage(const Qwen4ColdExpertSlices& es,
                                                 const Qwen4ColdExpertStageLayout& lo,
                                                 uint8_t* dst,
                                                 size_t dst_capacity) {
    ExpertReadBatch<9> batch(dst, dst_capacity);
    auto add_slice = [&](const SafetensorsFile::ResolvedSlice& rs, size_t dest_off, size_t size) {
        if (size == 0) return;
        if (rs.file_offset < 0 || size > rs.nbytes) {
            throw std::out_of_range("Qwen4 ROCm Cold-MoE expert slice out of bounds");
        }
        batch.file(rs.fd, static_cast<uint64_t>(rs.file_offset), dest_off, size);
    };
    auto add_gs_or_one = [&](const SafetensorsFile::ResolvedSlice& rs, size_t dest_off) {
        if (rs.nbytes == 0) {
            if (dest_off + sizeof(float) <= dst_capacity) {
                float one = 1.0f;
                std::memcpy(dst + dest_off, &one, sizeof(float));
            }
            return;
        }
        add_slice(rs, dest_off, sizeof(float));
    };
    add_slice(es.w_gate,    lo.off_gate_w,                    lo.gate_w_bytes);
    add_slice(es.w_gate_sc, lo.off_gate_sc,                   lo.gate_sc_bytes);
    add_gs_or_one(es.w_gate_gs, lo.off_gs);
    add_slice(es.w_up,      lo.off_up_w,                      lo.gate_w_bytes);
    add_slice(es.w_up_sc,   lo.off_up_sc,                     lo.gate_sc_bytes);
    add_gs_or_one(es.w_up_gs,   lo.off_gs + sizeof(float));
    add_slice(es.w_down,    lo.off_down_w,                    lo.down_w_bytes);
    add_slice(es.w_down_sc, lo.off_down_sc,                   lo.down_sc_bytes);
    add_gs_or_one(es.w_down_gs, lo.off_gs + 2u * sizeof(float));
    return batch.execute();
}

// Copy one expert blob from the L2 host RAM tier into a pinned DMA staging slot
// via ink::ExpertReadBatch::mapped.
inline ExpertReadStats stage_cold_expert_from_ram(const uint8_t* ram_src,
                                                  size_t ram_available,
                                                  const Qwen4ColdExpertStageLayout& lo,
                                                  uint8_t* dst,
                                                  size_t dst_capacity) {
    ExpertReadBatch<1> batch(dst, dst_capacity);
    batch.mapped(ram_src, ram_available, 0, 0, lo.raw_bytes);
    return batch.execute();
}

// Pool-aware Cold-MoE VRAM LRU backed by ink::expert_victim,
// ink::replace_expert_slot, and ink::TierLfuAgedLruPolicy.
class Qwen4ColdExpertLru {
    struct SlotEntry {
        int owner = -1;
        uint64_t last_used = 0;
        uint32_t freq = 0;
        bool pinned = false;
    };

    std::vector<SlotEntry> slots_;
    std::unordered_map<int, int> key_to_slot_;
    int experts_per_layer_ = 256;
    uint64_t tick_ = 1;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t lfu_decays_ = 0;

    void maybe_decay_freq() {
        const uint64_t period = TierLfuAgedLruPolicy::decay_period(static_cast<int>(slots_.size()));
        if ((tick_ % period) == 0u) {
            for (auto& entry : slots_) {
                entry.freq >>= 1;
            }
            ++lfu_decays_;
        }
    }

    int make_key(int layer_id, int expert_id) const {
        if (layer_id < 0 || expert_id < 0 || expert_id >= experts_per_layer_) {
            throw std::out_of_range("Qwen4ColdExpertLru: invalid (layer, expert) key");
        }
        const int64_t key64 = static_cast<int64_t>(layer_id) * static_cast<int64_t>(experts_per_layer_)
                            + static_cast<int64_t>(expert_id);
        if (key64 < 0 || key64 > std::numeric_limits<int>::max()) {
            throw std::overflow_error("Qwen4ColdExpertLru: expert key overflow");
        }
        return static_cast<int>(key64);
    }

public:
    struct BatchPinGuard {
        Qwen4ColdExpertLru* lru = nullptr;
        const std::vector<int>* slots = nullptr;
        ~BatchPinGuard() {
            if (lru && slots) lru->unpin_slots(*slots);
        }
    };

    void init(int num_slots, int experts_per_layer = 256) {
        slots_.assign(static_cast<size_t>(std::max(1, num_slots)), SlotEntry{});
        key_to_slot_.clear();
        key_to_slot_.reserve(slots_.size() * 2u);
        experts_per_layer_ = std::max(1, experts_per_layer);
        tick_ = 1;
        hits_ = 0;
        misses_ = 0;
        evictions_ = 0;
        lfu_decays_ = 0;
    }

    int capacity() const { return static_cast<int>(slots_.size()); }
    int experts_per_layer() const { return experts_per_layer_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t evictions() const { return evictions_; }
    uint64_t lfu_decays() const { return lfu_decays_; }
    uint64_t hit_count() const { return hits_; }
    uint64_t miss_count() const { return misses_; }
    uint64_t eviction_count() const { return evictions_; }

    int slot_owner(int slot) const {
        if (slot < 0 || slot >= capacity()) return -1;
        return slots_[static_cast<size_t>(slot)].owner;
    }

    bool is_pinned(int slot) const {
        if (slot < 0 || slot >= capacity()) return false;
        return slots_[static_cast<size_t>(slot)].pinned;
    }

    void invalidate_slot_range(int start_slot, int count) {
        const int s0 = std::max(0, start_slot);
        const int s1 = std::min(capacity(), start_slot + std::max(0, count));
        for (int s = s0; s < s1; ++s) {
            auto& entry = slots_[static_cast<size_t>(s)];
            if (entry.owner >= 0) {
                key_to_slot_.erase(entry.owner);
                entry.owner = -1;
            }
            entry.last_used = 0;
            entry.freq = 0;
            entry.pinned = false;
        }
    }

    void populate_contiguous(int layer_id, int start_slot, int num_experts) {
        if (start_slot < 0 || num_experts <= 0 || start_slot + num_experts > capacity()) {
            return;
        }
        invalidate_slot_range(start_slot, num_experts);
        for (int e = 0; e < num_experts; ++e) {
            const int key = make_key(layer_id, e);
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                auto& old_entry = slots_[static_cast<size_t>(it->second)];
                old_entry.owner = -1;
                old_entry.last_used = 0;
                old_entry.freq = 0;
                old_entry.pinned = false;
                key_to_slot_.erase(it);
            }
            const int s = start_slot + e;
            auto& entry = slots_[static_cast<size_t>(s)];
            entry.owner = key;
            entry.last_used = ++tick_;
            entry.freq = 1u;
            entry.pinned = false;
            key_to_slot_[key] = s;
        }
    }

    // Reserve and pin slots for all hits and misses in a layer batch.
    // Victim slots are evicted and left unowned (owner == -1) until
    // install_miss() succeeds via ink::replace_expert_slot.
    // Caller must pair with BatchPinGuard or unpin_slots(out_slots).
    void reserve_batch(int layer_id, const int32_t* unique_experts, int count,
                       std::vector<int>& out_slots,
                       std::vector<std::pair<int, int>>& out_misses) {
        out_slots.assign(static_cast<size_t>(std::max(0, count)), -1);
        out_misses.clear();
        if (count <= 0) return;

        const int cap = capacity();
        std::vector<int> pinned_slots;
        pinned_slots.reserve(static_cast<size_t>(count));

        auto release_all = [&]() {
            for (int s : pinned_slots) {
                slots_[static_cast<size_t>(s)].pinned = false;
            }
        };

        try {
            for (int i = 0; i < count; ++i) {
                const int key = make_key(layer_id, unique_experts[i]);
                auto it = key_to_slot_.find(key);
                if (it != key_to_slot_.end()) {
                    const int s = it->second;
                    auto& entry = slots_[static_cast<size_t>(s)];
                    entry.last_used = ++tick_;
                    if (entry.freq < 32u) ++entry.freq;
                    if (!entry.pinned) {
                        entry.pinned = true;
                        pinned_slots.push_back(s);
                    }
                    out_slots[static_cast<size_t>(i)] = s;
                    ++hits_;
                    maybe_decay_freq();
                }
            }

            for (int i = 0; i < count; ++i) {
                if (out_slots[static_cast<size_t>(i)] >= 0) continue;
                const int victim = expert_victim(
                    cap,
                    [&](int s) {
                        const auto& c = slots_[static_cast<size_t>(s)];
                        return !c.pinned && c.owner < 0;
                    },
                    [&](int s) { return !slots_[static_cast<size_t>(s)].pinned; },
                    [&](int s) {
                        const auto& c = slots_[static_cast<size_t>(s)];
                        return TierLfuAgedLruPolicy::rank(c.freq, c.last_used, cap);
                    },
                    [&](int s) { return slots_[static_cast<size_t>(s)].last_used; });
                if (victim < 0) {
                    throw std::runtime_error("Cold-MoE pool exhausted (all slots pinned)");
                }
                auto& entry = slots_[static_cast<size_t>(victim)];
                if (entry.owner >= 0) {
                    key_to_slot_.erase(entry.owner);
                    entry.owner = -1;
                    ++evictions_;
                }
                entry.last_used = 0;
                entry.freq = 0;
                entry.pinned = true;
                pinned_slots.push_back(victim);
                out_slots[static_cast<size_t>(i)] = victim;
                out_misses.emplace_back(unique_experts[i], victim);
            }
        } catch (...) {
            release_all();
            throw;
        }
    }

    // Transactionally publish one missed expert into its reserved pool slot.
    // If fill() throws, ink::replace_expert_slot leaves owner == -1 and the
    // entry is never published in key_to_slot_.
    template <class Fill>
    void install_miss(int layer_id, int expert_id, int slot, Fill&& fill) {
        if (slot < 0 || slot >= capacity()) {
            throw std::out_of_range("Qwen4ColdExpertLru::install_miss: slot out of bounds");
        }
        const int key = make_key(layer_id, expert_id);
        auto& entry = slots_[static_cast<size_t>(slot)];
        if (entry.owner >= 0) {
            key_to_slot_.erase(entry.owner);
        }
        replace_expert_slot(
            entry.owner,
            key,
            std::forward<Fill>(fill),
            [&]() {
                entry.last_used = 0;
                entry.freq = 0;
            });
        entry.last_used = ++tick_;
        entry.freq = 1u;
        key_to_slot_[key] = slot;
        ++misses_;
        maybe_decay_freq();
    }

    void unpin_slots(const std::vector<int>& slot_ids) {
        const int cap = capacity();
        for (int s : slot_ids) {
            if (s >= 0 && s < cap) {
                slots_[static_cast<size_t>(s)].pinned = false;
            }
        }
    }

    // Convenience non-transactional batch helper (commits misses immediately).
    void prepare_batch(int layer_id, const int32_t* unique_experts, int count,
                       std::vector<int>& out_slots,
                       std::vector<std::pair<int, int>>& out_misses) {
        reserve_batch(layer_id, unique_experts, count, out_slots, out_misses);
        BatchPinGuard guard{this, &out_slots};
        for (const auto& [eid, slot] : out_misses) {
            install_miss(layer_id, eid, slot, [] {});
        }
    }
};

// Optional L2 host RAM expert tier for Qwen4 ROCm.
// Supports both full direct-mapped mode (num_slots == total_experts) and
// bounded RAM LRU mode (0 < num_slots < total_experts), backed by
// ink::expert_slot_count, ink::expert_victim, ink::replace_expert_slot, and
// ink::ExpertReadBatch.
class Qwen4ColdRamTier {
    Qwen4ColdExpertStageLayout layout_{};
    int num_slots_ = 0;
    int total_experts_ = 0;
    bool direct_mapped_ = false;
    std::vector<uint8_t> buf_;
    // Optional caller-owned storage for stable, aligned, direct-mapped rows.
    uint8_t* mapped_ = nullptr;
    std::vector<int> slot_owner_;
    std::vector<uint64_t> slot_stamp_;
    std::vector<uint8_t> slot_pinned_;
    std::vector<int> expert_to_slot_;
    uint64_t clock_ = 0;
    std::mutex mtx_;

    uint8_t* slot_ptr(int slot) {
        if (mapped_) return mapped_ + static_cast<size_t>(slot) * layout_.aligned_bytes;
        return buf_.data() + static_cast<size_t>(slot) * layout_.raw_bytes;
    }

    const uint8_t* slot_ptr(int slot) const {
        if (mapped_) return mapped_ + static_cast<size_t>(slot) * layout_.aligned_bytes;
        return buf_.data() + static_cast<size_t>(slot) * layout_.raw_bytes;
    }

public:
    void reset() {
        std::lock_guard<std::mutex> lk(mtx_);
        num_slots_ = 0;
        total_experts_ = 0;
        direct_mapped_ = false;
        mapped_ = nullptr;
        buf_.clear();
        slot_owner_.clear();
        slot_stamp_.clear();
        slot_pinned_.clear();
        expert_to_slot_.clear();
        clock_ = 0;
    }

    void init(const Qwen4ColdExpertStageLayout& layout, int total_experts, int num_slots,
              uint8_t* mapped = nullptr) {
        if (mapped && (num_slots != total_experts || num_slots <= 0 || !layout.raw_bytes))
            throw std::invalid_argument("mapped experts require one RAM slot per expert");
        std::lock_guard<std::mutex> lk(mtx_);
        layout_ = layout;
        mapped_ = mapped;
        total_experts_ = std::max(0, total_experts);
        num_slots_ = std::max(0, std::min(num_slots, total_experts_));
        direct_mapped_ = (num_slots_ > 0 && num_slots_ == total_experts_);
        clock_ = 0;
        if (num_slots_ <= 0 || layout_.raw_bytes == 0) {
            num_slots_ = 0;
            direct_mapped_ = false;
            buf_.clear();
            slot_owner_.clear();
            slot_stamp_.clear();
            slot_pinned_.clear();
            expert_to_slot_.clear();
            return;
        }
        buf_.assign(mapped_ ? 0 : static_cast<size_t>(num_slots_) * layout_.raw_bytes, 0);
        slot_owner_.assign(static_cast<size_t>(num_slots_), -1);
        if (!direct_mapped_) {
            slot_stamp_.assign(static_cast<size_t>(num_slots_), 0);
            slot_pinned_.assign(static_cast<size_t>(num_slots_), 0);
            expert_to_slot_.assign(static_cast<size_t>(total_experts_), -1);
        } else {
            slot_stamp_.clear();
            slot_pinned_.clear();
            expert_to_slot_.clear();
        }
    }

    bool active() const { return num_slots_ > 0; }
    bool direct_mapped() const { return direct_mapped_; }
    int num_slots() const { return num_slots_; }
    size_t total_bytes() const {
        return mapped_ ? static_cast<size_t>(num_slots_) * layout_.aligned_bytes : buf_.size();
    }

    // Direct rows are immutable once published. The caller serializes requests
    // for the same gid, just as in stage_expert's direct path.
    ExpertReadStats ensure_direct(int gid, const Qwen4ColdExpertSlices& es, bool& hit) {
        if (!direct_mapped_ || gid < 0 || gid >= total_experts_)
            throw std::out_of_range("no direct RAM slot for expert");
        hit = slot_owner_[gid] == gid;
        ExpertReadStats stats{};
        if (!hit) {
            replace_expert_slot(slot_owner_[gid], gid, [&]() {
                stats = read_cold_expert_to_stage(es, layout_, slot_ptr(gid), layout_.raw_bytes);
            });
        }
        return stats;
    }

    int slot_owner(int slot) const {
        if (slot < 0 || slot >= num_slots_) return -1;
        return slot_owner_[static_cast<size_t>(slot)];
    }

    // Stage one expert (global id `gid`) into `dst[0..dst_capacity)`.
    // Thread-safe for concurrent ExpertReadQueue workers operating on distinct
    // `gid` values within a batch.
    ExpertReadStats stage_expert(int gid,
                                 const Qwen4ColdExpertSlices& es,
                                 uint8_t* dst,
                                 size_t dst_capacity,
                                 bool& out_ram_hit) {
        if (num_slots_ <= 0 || gid < 0 || gid >= total_experts_) {
            out_ram_hit = false;
            return read_cold_expert_to_stage(es, layout_, dst, dst_capacity);
        }

        if (direct_mapped_) {
            // Distinct gids touch disjoint slots; no lock needed.
            if (slot_owner_[static_cast<size_t>(gid)] == gid) {
                out_ram_hit = true;
                return stage_cold_expert_from_ram(slot_ptr(gid), layout_.raw_bytes,
                                                  layout_, dst, dst_capacity);
            }
            out_ram_hit = false;
            ExpertReadStats stats{};
            replace_expert_slot(slot_owner_[static_cast<size_t>(gid)], gid, [&]() {
                stats = read_cold_expert_to_stage(es, layout_, dst, dst_capacity);
                std::memcpy(slot_ptr(gid), dst, layout_.raw_bytes);
            });
            return stats;
        }

        // Bounded RAM LRU path: check hit under lock, copy while pinned.
        int hit_slot = -1;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            const int s = expert_to_slot_[static_cast<size_t>(gid)];
            if (s >= 0 && slot_owner_[static_cast<size_t>(s)] == gid) {
                hit_slot = s;
                slot_pinned_[static_cast<size_t>(s)] = 1;
                slot_stamp_[static_cast<size_t>(s)] = ++clock_;
            }
        }
        if (hit_slot >= 0) {
            struct Unpin {
                std::mutex& m;
                uint8_t& pin;
                ~Unpin() {
                    std::lock_guard<std::mutex> lk(m);
                    pin = 0;
                }
            } unpin{mtx_, slot_pinned_[static_cast<size_t>(hit_slot)]};
            out_ram_hit = true;
            return stage_cold_expert_from_ram(slot_ptr(hit_slot), layout_.raw_bytes,
                                              layout_, dst, dst_capacity);
        }

        // RAM miss: read from disk into `dst` without holding the RAM LRU lock
        // so concurrent ExpertReadQueue workers overlap NVMe I/O.
        out_ram_hit = false;
        const ExpertReadStats stats = read_cold_expert_to_stage(es, layout_, dst, dst_capacity);

        // Publish into bounded RAM LRU via ink::expert_victim + ink::replace_expert_slot.
        std::lock_guard<std::mutex> lk(mtx_);
        if (expert_to_slot_[static_cast<size_t>(gid)] >= 0) {
            return stats;
        }
        const int victim = expert_victim(
            num_slots_,
            [&](int s) {
                return !slot_pinned_[static_cast<size_t>(s)] &&
                       slot_owner_[static_cast<size_t>(s)] < 0;
            },
            [&](int s) { return !slot_pinned_[static_cast<size_t>(s)]; },
            [](int) { return 0u; },
            [&](int s) { return slot_stamp_[static_cast<size_t>(s)]; });
        if (victim >= 0) {
            const int old_gid = slot_owner_[static_cast<size_t>(victim)];
            if (old_gid >= 0) {
                expert_to_slot_[static_cast<size_t>(old_gid)] = -1;
            }
            replace_expert_slot(slot_owner_[static_cast<size_t>(victim)], gid, [&]() {
                std::memcpy(slot_ptr(victim), dst, layout_.raw_bytes);
            });
            slot_stamp_[static_cast<size_t>(victim)] = ++clock_;
            expert_to_slot_[static_cast<size_t>(gid)] = victim;
        }
        return stats;
    }
};

// Async pinned DMA ring coordinator built on ink::ExpertReadQueue<kSlots> and
// ink::replace_expert_slot.
// - Single-miss batches run inline on the caller thread (zero thread wakeup)
//   while still rotating the ring cursor to avoid unnecessary event stalls.
// - Multi-miss batches pipeline parallel host staging across worker threads
//   while the caller launches ordered async H2D copies and records per-slot
//   backend completion events.
template <int kSlots = 32>
class Qwen4ColdDmaRing {
    static_assert(kSlots > 0);
    ExpertReadQueue<kSlots> queue_;
    std::array<int, kSlots> slot_owner_{};
    std::array<bool, kSlots> slot_in_flight_{};
    int cursor_ = 0;

public:
    static constexpr int kRingSlots = kSlots;
    static constexpr int kDefaultIoThreads = 4;

    Qwen4ColdDmaRing() {
        slot_owner_.fill(-1);
        slot_in_flight_.fill(false);
    }

    ~Qwen4ColdDmaRing() { shutdown(); }

    void init(int num_io_threads = kDefaultIoThreads) {
        shutdown();
        if (num_io_threads > 0) {
            queue_.start(num_io_threads);
        }
    }

    void shutdown() {
        queue_.shutdown();
        slot_owner_.fill(-1);
        slot_in_flight_.fill(false);
        cursor_ = 0;
    }

    int cursor() const { return cursor_; }

    int slot_owner(int ring_idx) const {
        if (ring_idx < 0 || ring_idx >= kSlots) return -1;
        return slot_owner_[static_cast<size_t>(ring_idx)];
    }

    bool slot_in_flight(int ring_idx) const {
        if (ring_idx < 0 || ring_idx >= kSlots) return false;
        return slot_in_flight_[static_cast<size_t>(ring_idx)];
    }

    // Pipeline `count` misses across the rotating pinned DMA ring.
    //   key_at(i)            -> non-negative global expert id for miss i
    //   wait_dma_done(r)     -> waits on backend event for ring slot r if in-flight
    //   stage_host(i, r)     -> fills pinned host staging slot r (may run on worker)
    //   launch_h2d(i, r)     -> launches async H2D + records backend event on slot r
    //                           (runs on caller thread in exact miss order)
    template <class KeyAt, class WaitDmaDone, class StageHost, class LaunchH2d>
    void pipeline_misses(size_t count,
                         KeyAt key_at,
                         WaitDmaDone wait_dma_done,
                         StageHost stage_host,
                         LaunchH2d launch_h2d) {
        if (count == 0) return;
        const int base_cursor = cursor_;
        size_t consumed = 0;
        struct CursorGuard {
            int& cursor;
            int base;
            size_t& consumed_ref;
            ~CursorGuard() {
                cursor = (base + static_cast<int>(consumed_ref % static_cast<size_t>(kSlots))) % kSlots;
            }
        } cursor_guard{cursor_, base_cursor, consumed};

        queue_.pipeline(
            count,
            [&](size_t i, size_t qslot) {
                const int ring_idx = (base_cursor + static_cast<int>(qslot)) % kSlots;
                if (slot_in_flight_[static_cast<size_t>(ring_idx)]) {
                    wait_dma_done(ring_idx);
                    slot_in_flight_[static_cast<size_t>(ring_idx)] = false;
                }
                const int key = key_at(i);
                replace_expert_slot(
                    slot_owner_[static_cast<size_t>(ring_idx)],
                    key,
                    [&]() { stage_host(i, ring_idx); });
            },
            [&](size_t i, size_t qslot) {
                const int ring_idx = (base_cursor + static_cast<int>(qslot)) % kSlots;
                launch_h2d(i, ring_idx);
                slot_in_flight_[static_cast<size_t>(ring_idx)] = true;
                ++consumed;
            });
    }
};

} // namespace ink
