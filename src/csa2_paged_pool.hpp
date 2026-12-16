#pragma once
#include "hicache_policy.hpp"
#include "ngram_suffix_drafter.hpp"
#include "prefix_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ink {

inline constexpr int kCsa2BlockTokens = kKvBlockSize;

struct Csa2LayerSpec {
    int compress_ratio = 0;
    bool is_fp8 = true;
    int head_dim = 512;
    int index_head_dim = 128;
};

struct Csa2PoolBudgetInput {
    int max_slots = 8;
    int max_seq_len = 262144;
    double requested_kv_budget_gb = 0.0;
    size_t free_vram_bytes = 0;
    size_t total_vram_bytes = 0;
    size_t os_avail_bytes = 0;
    size_t post_kv_overhead_bytes = 0;
    bool is_unified_memory = false;
    std::vector<Csa2LayerSpec> csa2_layers;
};

struct Csa2PoolBudgetResult {
    int num_blocks = 0;
    int max_blocks_per_slot = 0;
    int num_snapshots = 0;
    size_t bytes_per_block = 0;
    size_t pool_bytes = 0;
    size_t active_token_capacity = 0;
};

inline size_t csa2_entries_per_block(int compress_ratio) noexcept {
    if (compress_ratio <= 0) return 0;
    int epb = kCsa2BlockTokens / compress_ratio;
    return static_cast<size_t>(std::max(1, epb));
}

inline size_t csa2_bytes_per_block(const std::vector<Csa2LayerSpec>& layers) noexcept {
    size_t total = 0;
    for (const auto& l : layers) {
        if (l.compress_ratio <= 0) continue;
        size_t epb = csa2_entries_per_block(l.compress_ratio);
        size_t kv_row = l.is_fp8
            ? (static_cast<size_t>(l.head_dim) * sizeof(uint8_t) + 8u * sizeof(float))
            : (static_cast<size_t>(l.head_dim) * sizeof(uint16_t));
        size_t ik_row = static_cast<size_t>(l.index_head_dim) * sizeof(uint16_t);
        total += epb * (kv_row + ik_row);
    }
    return total;
}

inline Csa2PoolBudgetResult compute_csa2_paged_pool_budget(const Csa2PoolBudgetInput& in) noexcept {
    Csa2PoolBudgetResult res{};
    int slots = std::max(1, in.max_slots);
    int seq = std::max(kCsa2BlockTokens, in.max_seq_len);
    res.max_blocks_per_slot = (seq + kCsa2BlockTokens - 1) / kCsa2BlockTokens;
    res.bytes_per_block = csa2_bytes_per_block(in.csa2_layers);
    if (res.bytes_per_block == 0) {
        res.num_blocks = slots * res.max_blocks_per_slot;
        res.active_token_capacity = static_cast<size_t>(res.num_blocks) * static_cast<size_t>(kCsa2BlockTokens);
        return res;
    }

    const size_t full_static_blocks = static_cast<size_t>(slots) * static_cast<size_t>(res.max_blocks_per_slot);
    const size_t min_blocks = static_cast<size_t>(res.max_blocks_per_slot);
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

    size_t target_bytes = 0;
    if (in.requested_kv_budget_gb > 0.0 && std::isfinite(in.requested_kv_budget_gb)) {
        target_bytes = static_cast<size_t>(in.requested_kv_budget_gb * kGiB);
    } else {
        size_t reserve_bytes = in.is_unified_memory
            ? static_cast<size_t>(4.6 * kGiB)
            : static_cast<size_t>(1.0 * kGiB);
        size_t avail = in.is_unified_memory && in.os_avail_bytes > 0
            ? in.os_avail_bytes
            : (in.free_vram_bytes > 0 ? in.free_vram_bytes : in.total_vram_bytes / 4u);
        size_t overhead = in.post_kv_overhead_bytes + reserve_bytes;
        size_t headroom = (avail > overhead) ? (avail - overhead) : 0u;
        size_t default_cap = static_cast<size_t>(2.5 * kGiB);
        if (in.total_vram_bytes > 0) {
            default_cap = std::max(default_cap, in.total_vram_bytes / 8u);
        }
        target_bytes = std::min(headroom, default_cap);
    }

    size_t blocks = target_bytes / res.bytes_per_block;
    if (blocks < min_blocks) blocks = min_blocks;
    if (blocks > full_static_blocks) blocks = full_static_blocks;
    if (blocks > static_cast<size_t>(std::numeric_limits<int>::max())) {
        blocks = static_cast<size_t>(std::numeric_limits<int>::max());
    }

    res.num_blocks = static_cast<int>(blocks);
    res.pool_bytes = static_cast<size_t>(res.num_blocks) * res.bytes_per_block;
    res.active_token_capacity = static_cast<size_t>(res.num_blocks) * static_cast<size_t>(kCsa2BlockTokens);
    res.num_snapshots = in.is_unified_memory ? 4 : std::clamp(slots * 2, 16, 32);
    return res;
}

inline int csa2_sync_tp_pool_blocks(int local_blocks, int peer_min_blocks) noexcept {
    if (peer_min_blocks <= 0) return std::max(0, local_blocks);
    if (local_blocks <= 0) return 0;
    return std::min(local_blocks, peer_min_blocks);
}

class Csa2PagedBlockAllocator {
    int total_blocks_ = 0;
    int max_slots_ = 0;
    int max_blocks_per_slot_ = 0;
    std::vector<int32_t> free_list_;
    std::vector<int> refcounts_;
    std::vector<std::vector<int32_t>> slot_tables_;

public:
    void init(int total_blocks, int max_slots, int max_blocks_per_slot) {
        total_blocks_ = std::max(0, total_blocks);
        max_slots_ = std::max(0, max_slots);
        max_blocks_per_slot_ = std::max(0, max_blocks_per_slot);
        free_list_.clear();
        free_list_.reserve(static_cast<size_t>(total_blocks_));
        for (int i = total_blocks_ - 1; i >= 0; --i) {
            free_list_.push_back(i);
        }
        refcounts_.assign(static_cast<size_t>(total_blocks_), 0);
        slot_tables_.assign(static_cast<size_t>(max_slots_), {});
    }

    int total_blocks() const noexcept { return total_blocks_; }
    int free_blocks() const noexcept { return static_cast<int>(free_list_.size()); }
    int max_blocks_per_slot() const noexcept { return max_blocks_per_slot_; }

    int refcount(int32_t phys_blk) const noexcept {
        if (phys_blk < 0 || phys_blk >= total_blocks_) return 0;
        return refcounts_[static_cast<size_t>(phys_blk)];
    }

    bool is_shared(int32_t phys_blk) const noexcept {
        return refcount(phys_blk) > 1;
    }

    int32_t alloc_block() {
        if (free_list_.empty()) return -1;
        int32_t blk = free_list_.back();
        free_list_.pop_back();
        refcounts_[static_cast<size_t>(blk)] = 1;
        return blk;
    }

    void retain_block(int32_t phys_blk) {
        if (phys_blk < 0 || phys_blk >= total_blocks_) return;
        refcounts_[static_cast<size_t>(phys_blk)]++;
    }

    void release_block(int32_t phys_blk) {
        if (phys_blk < 0 || phys_blk >= total_blocks_) return;
        int& rc = refcounts_[static_cast<size_t>(phys_blk)];
        if (rc <= 0) return;
        --rc;
        if (rc == 0) {
            free_list_.push_back(phys_blk);
        }
    }

    bool ensure_slot_blocks(int slot_id, int end_pos, std::vector<int32_t>& out_table) {
        if (slot_id < 0 || slot_id >= max_slots_) return false;
        int needed = (end_pos <= 0) ? 0 : ((end_pos + kCsa2BlockTokens - 1) / kCsa2BlockTokens);
        if (needed > max_blocks_per_slot_) return false;
        auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
        if (static_cast<int>(tbl.size()) >= needed) {
            out_table = tbl;
            return true;
        }
        int to_alloc = needed - static_cast<int>(tbl.size());
        if (free_blocks() < to_alloc) return false;
        for (int i = 0; i < to_alloc; ++i) {
            int32_t blk = alloc_block();
            if (blk < 0) return false;
            tbl.push_back(blk);
        }
        out_table = tbl;
        return true;
    }

    bool share_prefix_blocks(int dst_slot, const std::vector<int32_t>& prefix_blocks) {
        if (dst_slot < 0 || dst_slot >= max_slots_) return false;
        if (static_cast<int>(prefix_blocks.size()) > max_blocks_per_slot_) return false;
        release_slot(dst_slot);
        auto& tbl = slot_tables_[static_cast<size_t>(dst_slot)];
        tbl.reserve(prefix_blocks.size());
        for (int32_t blk : prefix_blocks) {
            if (blk < 0 || blk >= total_blocks_ || refcounts_[static_cast<size_t>(blk)] <= 0) {
                release_slot(dst_slot);
                return false;
            }
            retain_block(blk);
            tbl.push_back(blk);
        }
        return true;
    }

    int32_t cow_diverge_block(int slot_id, int logical_blk, int32_t* out_src_phys = nullptr) {
        if (slot_id < 0 || slot_id >= max_slots_) return -1;
        auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
        if (logical_blk < 0 || logical_blk >= static_cast<int>(tbl.size())) return -1;
        int32_t cur = tbl[static_cast<size_t>(logical_blk)];
        if (out_src_phys) *out_src_phys = cur;
        if (!is_shared(cur)) return cur;
        int32_t fresh = alloc_block();
        if (fresh < 0) return -1;
        release_block(cur);
        tbl[static_cast<size_t>(logical_blk)] = fresh;
        return fresh;
    }

    void release_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= max_slots_) return;
        auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
        for (int32_t blk : tbl) {
            release_block(blk);
        }
        tbl.clear();
    }

    int select_spill_victim(int requesting_slot,
                            const std::vector<bool>& active_slots,
                            const std::vector<uint64_t>& last_touch,
                            const std::vector<int>& slot_positions) const noexcept {
        int victim = -1;
        uint64_t oldest_touch = std::numeric_limits<uint64_t>::max();
        int best_reclaimable = -1;
        for (int s = 0; s < max_slots_; ++s) {
            if (s == requesting_slot) continue;
            if (s >= static_cast<int>(active_slots.size()) || !active_slots[static_cast<size_t>(s)]) continue;
            const auto& tbl = slot_tables_[static_cast<size_t>(s)];
            int reclaimable = 0;
            for (int32_t blk : tbl) {
                if (blk >= 0 && blk < total_blocks_ && refcounts_[static_cast<size_t>(blk)] == 1) {
                    ++reclaimable;
                }
            }
            if (reclaimable <= 0 && (s >= static_cast<int>(slot_positions.size()) || slot_positions[static_cast<size_t>(s)] <= 0)) {
                continue;
            }
            uint64_t ts = (s < static_cast<int>(last_touch.size())) ? last_touch[static_cast<size_t>(s)] : 0ull;
            if (victim < 0 || ts < oldest_touch || (ts == oldest_touch && reclaimable > best_reclaimable)) {
                victim = s;
                oldest_touch = ts;
                best_reclaimable = reclaimable;
            }
        }
        return victim;
    }

    const std::vector<int32_t>& slot_table(int slot_id) const {
        return slot_tables_[static_cast<size_t>(slot_id)];
    }
};

inline int select_hybrid_suffix_draft(NgramSuffixDrafter& drafter,
                                      int32_t anchor_tok,
                                      int pos,
                                      int max_k,
                                      int32_t* out_drafts,
                                      int min_suffix_drafts = 2) {
    if (!out_drafts || max_k <= 0 || pos < 1) return 0;
    int min_req = std::min(std::max(1, min_suffix_drafts), max_k);
    int n = drafter.try_draft(anchor_tok, pos, max_k, out_drafts, true);
    if (n < min_req) {
        return 0;
    }
    return n;
}

}
