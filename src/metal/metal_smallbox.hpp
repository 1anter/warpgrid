#pragma once
#include "cold_moe_cache.hpp"
#include "expert_offload.hpp"
#include "prefix_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {

struct MetalMemoryPlanInput {
    double phys_ram_gib = 16.0;
    double gpu_ws_gib = 14.0;
    double file_gib = 12.9;
    double outer_moe_gib = 0.0;
    double core_moe_gib = 0.0;
    double vision_gib = 0.0;
    size_t expert_bytes = 0;
    int n_outer_layers = 0;
    int n_experts_per_layer = 128;
    int n_global_visits = 8;
    int n_local_visits = 40;
    int kv_dim = 1024;
    int num_kv_heads = 8;
    int sliding_window_size = 1024;
    int max_batch_tokens = 256;
    bool has_dflash2 = false;
    bool has_dspark = false;
    bool has_vision = false;
    bool disable_vision = false;
    int requested_slots = 1;
    int requested_seq = 65536;
    bool low_mem_flag = false;
    bool hybrid_flag = false;
    bool no_hybrid_flag = false;
    double vram_budget_gb = 0.0;
    bool ssd_cache_enabled = false;
    bool kv_int4 = false;
};

struct MetalMemoryPlan {
    bool gpu_low_mem = false;
    bool enable_cold_moe = false;
    bool budget_impossible = false;
    int num_cold_outer_layers = 0;
    int cold_pool_slots = 0;
    int final_slots = 1;
    int final_seq = 32768;
    int final_snapshots = 0;
    double wired_budget_gib = 0.0;
    double avail_kv_gib = 0.0;
    double est_kv_gib = 0.0;
    double min_required_gib = 0.0;
};

inline double estimate_metal_kv_gib(const MetalMemoryPlanInput& in, int slots, int seq, int snaps) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    double g_per_tok = in.kv_int4
        ? (1.0625 * (double)in.kv_dim + 4.25 * (double)in.num_kv_heads)
        : (2.0 * (double)in.kv_dim + 2.0 * (double)in.num_kv_heads * 4.0);
    double g_bytes = (double)in.n_global_visits * slots * seq * g_per_tok;
    double l_bytes = (double)in.n_local_visits * (slots + snaps) *
                     (in.sliding_window_size + in.max_batch_tokens) * 2.0 * in.kv_dim * 2.0;
    double d_bytes = 0.0;
    if (in.has_dflash2) {
        d_bytes = 5.0 * (double)(std::min(2, slots) + snaps) * 2072.0 * 2.0 * in.kv_dim * 2.0;
    } else if (in.has_dspark) {
        d_bytes = (double)std::min(2, slots) * (seq + 24) * 2.0 * in.kv_dim * 2.0;
    }
    return (g_bytes + l_bytes + d_bytes) / kGiB;
}

inline int clamp_cold_pool_slots(int computed_slots, int min_pool_slots, int max_cold_experts) {
    if (max_cold_experts <= 0) return 0;
    computed_slots = std::max(std::min(min_pool_slots, max_cold_experts), computed_slots);
    return std::min(max_cold_experts, std::max(16, computed_slots));
}

inline MetalMemoryPlan plan_metal_memory(const MetalMemoryPlanInput& in) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    MetalMemoryPlan plan;
    plan.gpu_low_mem = in.low_mem_flag || (in.gpu_ws_gib <= 24.0);
    plan.final_slots = std::max(1, in.requested_slots);
    plan.final_seq = std::max(2048, in.requested_seq);

    double weight_mult = plan.gpu_low_mem ? 0.98 : 1.15;
    double draft_gib = in.has_dflash2 ? 0.85 : (in.has_dspark ? 0.60 : 0.0);
    double vision_saved_gib = (in.has_vision && in.disable_vision) ? in.vision_gib : 0.0;
    double eff_file_gib = std::max(0.1, in.file_gib - vision_saved_gib);
    double full_weight_gib = eff_file_gib * weight_mult + draft_gib;

    double full_budget_gib = (in.vram_budget_gb > 0.0)
        ? in.vram_budget_gb
        : (plan.gpu_low_mem
            ? std::min(in.phys_ram_gib - 1.2, std::max(in.gpu_ws_gib * 1.04, in.phys_ram_gib - 1.9))
            : (in.gpu_ws_gib * 0.90));

    auto default_snaps = [&](int slots) -> int {
        if (plan.gpu_low_mem && slots == 1) return in.ssd_cache_enabled ? 1 : 0;
        if (slots >= 4 && in.gpu_ws_gib >= 48.0) return std::min(16, std::max(slots, 12));
        return std::min(16, slots);
    };

    int req_snaps = default_snaps(plan.final_slots);
    double req_kv_gib = estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, req_snaps);
    bool full_fits = (full_weight_gib + req_kv_gib <= full_budget_gib);

    bool can_offload = !in.no_hybrid_flag && in.n_outer_layers > 0 &&
                       in.outer_moe_gib > 0.05 && in.expert_bytes > 0 && in.n_experts_per_layer > 0;
    bool want_hybrid = can_offload && (in.hybrid_flag || in.vram_budget_gb > 0.0 || !full_fits);

    if (!want_hybrid) {
        plan.enable_cold_moe = false;
        plan.num_cold_outer_layers = 0;
        plan.cold_pool_slots = 0;
        plan.wired_budget_gib = full_budget_gib;
        int min_snaps = in.ssd_cache_enabled ? 1 : 0;
        double min_kv_gib = estimate_metal_kv_gib(in, 1, 2048, min_snaps);
        plan.min_required_gib = full_weight_gib + min_kv_gib;
        if (in.vram_budget_gb > 0.0 && plan.min_required_gib > in.vram_budget_gb) {
            plan.budget_impossible = true;
            return plan;
        }
        plan.avail_kv_gib = std::max(min_kv_gib, full_budget_gib - full_weight_gib);

        while (plan.final_slots > 1 &&
               estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, default_snaps(plan.final_slots)) > plan.avail_kv_gib) {
            plan.final_slots -= 1;
        }
        while (plan.final_seq > 2048 &&
               estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, default_snaps(plan.final_slots)) > plan.avail_kv_gib) {
            plan.final_seq = std::max(2048, plan.final_seq / 2);
        }
        int snaps = default_snaps(plan.final_slots);
        if (snaps > 0 && !in.ssd_cache_enabled &&
            estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, snaps) > plan.avail_kv_gib) {
            snaps = 0;
        }
        if (!plan.gpu_low_mem && snaps > 0) {
            double slots_kv_gib = estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, 0);
            double one_snap_gib = estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, 1) - slots_kv_gib;
            double rem_kv_gib = std::max(0.0, plan.avail_kv_gib - slots_kv_gib);
            int budgeted = compute_budgeted_num_snapshots(rem_kv_gib, one_snap_gib, snaps, 128, 0.25);
            if (estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, budgeted) <= plan.avail_kv_gib) {
                snaps = budgeted;
            }
        }
        if (plan.gpu_low_mem && plan.final_slots == 1 && snaps == 0 &&
            estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, 1) <= plan.avail_kv_gib) {
            snaps = 1;
        }
        plan.final_snapshots = snaps;
        plan.est_kv_gib = estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, plan.final_snapshots);
        return plan;
    }

    double hybrid_budget_gib = (in.vram_budget_gb > 0.0)
        ? in.vram_budget_gb
        : (plan.gpu_low_mem
            ? std::min(in.gpu_ws_gib * 0.94, std::max(in.phys_ram_gib - 2.4, in.gpu_ws_gib * 0.85))
            : (in.gpu_ws_gib * 0.90));

    double scratch_gib = (in.max_batch_tokens <= 256) ? 0.25 : 0.40;
    double resident_base_gib = std::max(0.1, full_weight_gib - in.outer_moe_gib * weight_mult) + scratch_gib;
    double per_expert_gib = (double)in.expert_bytes / kGiB;
    double per_outer_layer_gib = in.outer_moe_gib / (double)in.n_outer_layers;

    int min_snaps = in.ssd_cache_enabled ? 1 : 0;
    double min_kv_gib = estimate_metal_kv_gib(in, 1, 2048, min_snaps);
    int min_pool_slots = in.n_experts_per_layer;
    double min_pool_gib = (double)min_pool_slots * per_expert_gib;
    if (resident_base_gib + min_pool_gib + min_kv_gib > hybrid_budget_gib) {
        min_pool_slots = std::min(in.n_experts_per_layer, 64);
        min_pool_gib = (double)min_pool_slots * per_expert_gib;
    }

    plan.min_required_gib = resident_base_gib + min_pool_gib + min_kv_gib;
    if (in.vram_budget_gb > 0.0 && plan.min_required_gib > in.vram_budget_gb) {
        plan.budget_impossible = true;
        plan.enable_cold_moe = false;
        plan.wired_budget_gib = hybrid_budget_gib;
        return plan;
    }

    plan.enable_cold_moe = true;
    plan.wired_budget_gib = hybrid_budget_gib;
    plan.avail_kv_gib = std::max(min_kv_gib, hybrid_budget_gib - resident_base_gib - min_pool_gib);

    auto hybrid_snaps = [&](int slots) -> int {
        if (plan.gpu_low_mem && slots == 1) return 1;
        return default_snaps(slots);
    };

    while (plan.final_slots > 1 &&
           estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, hybrid_snaps(plan.final_slots)) > plan.avail_kv_gib) {
        plan.final_slots -= 1;
    }
    while (plan.final_seq > 2048 &&
           estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, hybrid_snaps(plan.final_slots)) > plan.avail_kv_gib) {
        plan.final_seq = std::max(2048, plan.final_seq / 2);
    }

    int snaps = hybrid_snaps(plan.final_slots);
    if (snaps > 0 && !in.ssd_cache_enabled &&
        estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, snaps) > plan.avail_kv_gib) {
        snaps = 0;
    }
    plan.final_snapshots = snaps;
    plan.est_kv_gib = estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, plan.final_snapshots);

    double leftover_gib = std::max(min_pool_gib, hybrid_budget_gib - resident_base_gib - plan.est_kv_gib);
    double desired_pool_gib = std::min(leftover_gib, std::max(min_pool_gib, 2.0 * (double)in.n_experts_per_layer * per_expert_gib));
    double extra_for_resident_gib = std::max(0.0, leftover_gib - desired_pool_gib);
    int resident_outer = (per_outer_layer_gib > 1e-6)
        ? std::min(in.n_outer_layers - 1, (int)std::floor(extra_for_resident_gib / (per_outer_layer_gib * weight_mult)))
        : 0;
    resident_outer = std::max(0, resident_outer);
    plan.num_cold_outer_layers = in.n_outer_layers - resident_outer;

    double pool_budget_gib = std::max(min_pool_gib, leftover_gib - (double)resident_outer * per_outer_layer_gib * weight_mult);
    int max_cold_experts = plan.num_cold_outer_layers * in.n_experts_per_layer;
    int computed_slots = (per_expert_gib > 1e-9) ? expert_slot_count(pool_budget_gib, per_expert_gib, max_cold_experts) : min_pool_slots;
    plan.cold_pool_slots = clamp_cold_pool_slots(computed_slots, min_pool_slots, max_cold_experts);
    return plan;
}

class MetalColdExpertLru {
    struct SlotEntry {
        uint64_t key = UINT64_MAX;
        uint64_t last_used = 0;
        uint64_t prefill_order = 0;
        uint32_t freq = 0;
        bool pinned = false;
    };

    struct SavedDecodeMeta {
        uint64_t last_used = 0;
        uint32_t freq = 0;
        uint64_t decay_epoch = 0;
    };

    std::vector<SlotEntry> slots_;
    std::unordered_map<uint64_t, int> key_to_slot_;
    std::unordered_map<uint64_t, SavedDecodeMeta> saved_decode_meta_;
    std::unordered_map<uint64_t, uint32_t> freq_profile_;
    IndexedMinHeapVictimSelector victim_sel_;
    TinyLfuGhostFilter ghost_;
    ColdStartPrefillWarmup prefill_warmup_;
    uint64_t tick_ = 1;
    uint64_t prefill_tick_ = 1;
    uint64_t decay_epoch_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t lfu_decays_ = 0;

    uint64_t slot_rank(const SlotEntry& entry) const {
        if (entry.last_used == 0u && entry.freq == 0u) return 0u;
        const uint64_t freq_weight = static_cast<uint64_t>(std::max<size_t>(1u, slots_.size()));
        const uint64_t limit = std::numeric_limits<uint64_t>::max();
        const uint64_t f = static_cast<uint64_t>(entry.freq);
        if (f > (limit - entry.last_used) / freq_weight) return limit;
        return std::max<uint64_t>(1u, entry.last_used + f * freq_weight);
    }

    uint64_t slot_order(const SlotEntry& entry) const {
        return (entry.last_used == 0u && entry.freq == 0u) ? entry.prefill_order : entry.last_used;
    }

    uint32_t aged_saved_freq(const SavedDecodeMeta& meta) const {
        const uint64_t elapsed = (decay_epoch_ > meta.decay_epoch) ? (decay_epoch_ - meta.decay_epoch) : 0u;
        return (elapsed >= 32u) ? 0u : (meta.freq >> static_cast<uint32_t>(elapsed));
    }

    void maybe_decay_freq() {
        const uint64_t period = std::max<uint64_t>(256u, static_cast<uint64_t>(slots_.size()) * 4u);
        if ((tick_ % period) == 0u) {
            ++decay_epoch_;
            for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
                auto& entry = slots_[static_cast<size_t>(s)];
                entry.freq >>= 1;
                if (entry.key != UINT64_MAX && !entry.pinned) {
                    victim_sel_.set_entry_unchecked(s, slot_rank(entry), slot_order(entry));
                }
            }
            victim_sel_.rebuild();
            ++lfu_decays_;
        }
    }

    static uint64_t make_key(int layer_id, int expert_id) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer_id)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert_id));
    }

    void bump_profile_freq(uint64_t key, uint32_t delta = 1u) {
        auto& cur = freq_profile_[key];
        if (cur > std::numeric_limits<uint32_t>::max() - delta) {
            cur = std::numeric_limits<uint32_t>::max();
        } else {
            cur += delta;
        }
    }

public:
    void init(int num_slots) {
        const int cap = std::max(1, num_slots);
        slots_.assign(static_cast<size_t>(cap), SlotEntry{});
        key_to_slot_.clear();
        key_to_slot_.reserve(slots_.size() * 2u);
        saved_decode_meta_.clear();
        freq_profile_.clear();
        victim_sel_.init(cap);
        ghost_.init(static_cast<size_t>(cap) * 2u);
        prefill_warmup_.reset(16u);
        tick_ = 1;
        prefill_tick_ = 1;
        decay_epoch_ = 0;
        hits_ = 0;
        misses_ = 0;
        evictions_ = 0;
        lfu_decays_ = 0;
    }

    int capacity() const { return static_cast<int>(slots_.size()); }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t evictions() const { return evictions_; }
    uint64_t ghost_hits() const { return ghost_.ghost_hits(); }
    uint64_t scan_rejections() const { return ghost_.scan_rejections(); }
    uint64_t lfu_decays() const { return lfu_decays_; }
    bool is_cold_start() const { return prefill_warmup_.is_cold(); }
    bool has_pending_prefill_warmup() const { return prefill_warmup_.has_pending(); }
    void on_decode_step() { prefill_warmup_.on_decode_step(); }

    std::vector<ExpertFreqEntry> export_freq_profile() const {
        std::vector<ExpertFreqEntry> out;
        out.reserve(freq_profile_.size());
        for (const auto& kv : freq_profile_) {
            if (kv.second == 0u) continue;
            out.push_back(ExpertFreqEntry{
                static_cast<uint32_t>(kv.first >> 32),
                static_cast<uint32_t>(kv.first & 0xFFFFFFFFu),
                kv.second
            });
        }
        return out;
    }

    std::vector<std::pair<ExpertFreqEntry, int>> prewarm_from_profile(
        const std::vector<ExpertFreqEntry>& entries, int max_slots = -1, bool record_profile = true) {
        if (record_profile) {
            for (const auto& e : entries) {
                if (e.count > 0u) {
                    bump_profile_freq(cold_moe_make_key(e.layer, e.expert), e.count);
                }
            }
        }
        const int cap = static_cast<int>(slots_.size());
        const int limit = (max_slots < 0) ? cap : std::min(cap, max_slots);
        auto selected = select_prewarm_experts(entries, limit);
        std::vector<std::pair<ExpertFreqEntry, int>> placed;
        std::vector<int> protected_slots;
        placed.reserve(selected.size());
        protected_slots.reserve(selected.size());
        for (size_t idx = selected.size(); idx-- > 0;) {
            const auto& e = selected[idx];
            const uint64_t key = cold_moe_make_key(e.layer, e.expert);
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                int s = it->second;
                auto& entry = slots_[static_cast<size_t>(s)];
                victim_sel_.remove(s);
                entry.freq = std::min<uint32_t>(32u, std::max<uint32_t>(entry.freq, std::min<uint32_t>(e.count, 16u)));
                entry.last_used = ++tick_;
                entry.pinned = true;
                protected_slots.push_back(s);
                continue;
            }
            int s = victim_sel_.acquire_free_slot();
            if (s < 0) {
                s = victim_sel_.peek_min();
                if (s < 0) break;
                victim_sel_.remove(s);
                auto& old_entry = slots_[static_cast<size_t>(s)];
                if (old_entry.key != UINT64_MAX) {
                    key_to_slot_.erase(old_entry.key);
                }
            }
            auto& entry = slots_[static_cast<size_t>(s)];
            entry.key = key;
            entry.last_used = ++tick_;
            entry.freq = std::max<uint32_t>(1u, std::min<uint32_t>(e.count, 16u));
            entry.pinned = true;
            key_to_slot_[key] = s;
            protected_slots.push_back(s);
            placed.emplace_back(e, s);
        }
        for (int s : protected_slots) {
            auto& entry = slots_[static_cast<size_t>(s)];
            entry.pinned = false;
            if (entry.key != UINT64_MAX) {
                victim_sel_.upsert(s, slot_rank(entry), slot_order(entry));
            }
        }
        if (!protected_slots.empty()) prefill_warmup_.mark_warm();
        std::reverse(placed.begin(), placed.end());
        return placed;
    }

    void record_cold_prefill_hits(int layer_id, const int32_t* expert_ids, int count) {
        if (!prefill_warmup_.is_cold() || !expert_ids || count <= 0) return;
        for (int i = 0; i < count; ++i) {
            if (expert_ids[i] >= 0) {
                prefill_warmup_.record_prefill_hit(
                    static_cast<uint32_t>(layer_id),
                    static_cast<uint32_t>(expert_ids[i]),
                    1u);
            }
        }
    }

    std::vector<std::pair<ExpertFreqEntry, int>> apply_cold_prefill_warmup(int max_k) {
        auto top = prefill_warmup_.consume_top_k(max_k);
        if (top.empty()) return {};
        return prewarm_from_profile(top, max_k, false);
    }

    void invalidate_slot_range(int start_slot, int count) {
        int s0 = std::max(0, start_slot);
        int s1 = std::min(static_cast<int>(slots_.size()), start_slot + std::max(0, count));
        for (int s = s0; s < s1; ++s) {
            auto& entry = slots_[static_cast<size_t>(s)];
            if (entry.key != UINT64_MAX) {
                if (entry.last_used > 0u || entry.freq > 0u) {
                    saved_decode_meta_[entry.key] = {entry.last_used, entry.freq, decay_epoch_};
                }
                key_to_slot_.erase(entry.key);
                entry.key = UINT64_MAX;
            }
            entry.last_used = 0;
            entry.prefill_order = 0;
            entry.freq = 0;
            entry.pinned = false;
            victim_sel_.release_slot(s);
        }
    }

    void populate_contiguous(int layer_id, int start_slot, int num_experts, bool is_decode_like = true) {
        if (start_slot < 0 || num_experts <= 0 ||
            start_slot + num_experts > static_cast<int>(slots_.size())) {
            return;
        }
        std::vector<SavedDecodeMeta> saved(static_cast<size_t>(num_experts));
        for (int e = 0; e < num_experts; ++e) {
            uint64_t key = make_key(layer_id, e);
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                const auto& prev = slots_[static_cast<size_t>(it->second)];
                if (prev.last_used > 0u || prev.freq > 0u) {
                    saved[static_cast<size_t>(e)] = {prev.last_used, prev.freq, decay_epoch_};
                }
                saved_decode_meta_.erase(key);
            } else {
                auto sit = saved_decode_meta_.find(key);
                if (sit != saved_decode_meta_.end()) {
                    saved[static_cast<size_t>(e)] = {sit->second.last_used, aged_saved_freq(sit->second), decay_epoch_};
                    saved_decode_meta_.erase(sit);
                }
            }
        }
        invalidate_slot_range(start_slot, num_experts);
        for (int e = 0; e < num_experts; ++e) {
            uint64_t key = make_key(layer_id, e);
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                int old_s = it->second;
                auto& old_entry = slots_[static_cast<size_t>(old_s)];
                old_entry.key = UINT64_MAX;
                old_entry.last_used = 0;
                old_entry.prefill_order = 0;
                old_entry.freq = 0;
                old_entry.pinned = false;
                key_to_slot_.erase(it);
                victim_sel_.release_slot(old_s);
            }
            saved_decode_meta_.erase(key);
            int s = start_slot + e;
            auto& entry = slots_[static_cast<size_t>(s)];
            entry.key = key;
            const auto& prev = saved[static_cast<size_t>(e)];
            if (is_decode_like) {
                entry.last_used = ++tick_;
                entry.prefill_order = 0;
                entry.freq = (prev.freq > 0u) ? std::min<uint32_t>(32u, prev.freq + 1u) : 1u;
            } else if (prev.last_used > 0u || prev.freq > 0u) {
                entry.last_used = prev.last_used;
                entry.prefill_order = 0;
                entry.freq = prev.freq;
            } else {
                entry.last_used = 0;
                entry.prefill_order = ++prefill_tick_;
                entry.freq = 0;
            }
            entry.pinned = false;
            key_to_slot_[key] = s;
            victim_sel_.upsert(s, slot_rank(entry), slot_order(entry));
        }
    }

    void prepare_batch(int layer_id, const int32_t* unique_experts, int count,
                       std::vector<int>& out_slots,
                       std::vector<std::pair<int, int>>& out_misses,
                       bool is_decode_like = true) {
        out_slots.assign(static_cast<size_t>(count), -1);
        out_misses.clear();
        std::vector<int> pinned_slots;
        pinned_slots.reserve(static_cast<size_t>(count));

        for (int i = 0; i < count; ++i) {
            uint64_t key = make_key(layer_id, unique_experts[i]);
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                int s = it->second;
                auto& entry = slots_[static_cast<size_t>(s)];
                victim_sel_.remove(s);
                if (is_decode_like) {
                    entry.last_used = ++tick_;
                    entry.prefill_order = 0;
                    if (entry.freq < 32u) ++entry.freq;
                    bump_profile_freq(key, 1u);
                    maybe_decay_freq();
                } else if (entry.last_used == 0u && entry.freq == 0u) {
                    entry.prefill_order = ++prefill_tick_;
                }
                entry.pinned = true;
                pinned_slots.push_back(s);
                out_slots[static_cast<size_t>(i)] = s;
                ++hits_;
            }
        }

        for (int i = 0; i < count; ++i) {
            if (out_slots[static_cast<size_t>(i)] >= 0) continue;
            int victim = victim_sel_.acquire_free_slot();
            bool evicted = false;
            if (victim < 0) {
                victim = victim_sel_.peek_min();
                if (victim < 0) continue;
                victim_sel_.remove(victim);
                evicted = true;
            }
            auto& entry = slots_[static_cast<size_t>(victim)];
            if (entry.key != UINT64_MAX) {
                if (!is_decode_like && (entry.last_used > 0u || entry.freq > 0u)) {
                    saved_decode_meta_[entry.key] = {entry.last_used, entry.freq, decay_epoch_};
                }
                if (is_decode_like) {
                    ghost_.record_eviction(entry.key);
                }
                key_to_slot_.erase(entry.key);
                ++evictions_;
            }
            uint64_t key = make_key(layer_id, unique_experts[i]);
            entry.key = key;
            SavedDecodeMeta prev{};
            bool had_saved = false;
            auto sit = saved_decode_meta_.find(key);
            if (sit != saved_decode_meta_.end()) {
                prev = {sit->second.last_used, aged_saved_freq(sit->second), decay_epoch_};
                had_saved = (prev.last_used > 0u || prev.freq > 0u);
                saved_decode_meta_.erase(sit);
            }
            if (is_decode_like) {
                const bool recurring = ghost_.observe_miss(key);
                entry.last_used = ++tick_;
                entry.prefill_order = 0;
                if (had_saved) {
                    entry.freq = std::min<uint32_t>(32u, prev.freq + 1u);
                } else if (evicted && !recurring && slots_.size() > 1u) {
                    entry.freq = 0u;
                    ghost_.record_scan_rejection();
                } else if (recurring) {
                    entry.freq = 2u;
                } else {
                    entry.freq = 1u;
                }
                bump_profile_freq(key, 1u);
                maybe_decay_freq();
            } else if (had_saved) {
                entry.last_used = prev.last_used;
                entry.prefill_order = 0;
                entry.freq = prev.freq;
            } else {
                entry.last_used = 0;
                entry.prefill_order = ++prefill_tick_;
                entry.freq = 0;
            }
            entry.pinned = true;
            pinned_slots.push_back(victim);
            key_to_slot_[key] = victim;
            out_slots[static_cast<size_t>(i)] = victim;
            out_misses.emplace_back(unique_experts[i], victim);
            ++misses_;
        }

        for (int s : pinned_slots) {
            auto& entry = slots_[static_cast<size_t>(s)];
            entry.pinned = false;
            if (entry.key != UINT64_MAX) {
                victim_sel_.upsert(s, slot_rank(entry), slot_order(entry));
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B Metal Low-Memory Planner & PLE N-gram CPU Helpers
// ---------------------------------------------------------------------------
struct Qwen4MetalMemoryPlanInput {
    double phys_ram_gib = 16.0;
    double gpu_ws_gib = 10.67;
    double dense_gib = 5.30;
    double fp8_dense_saved_gib = 0.0;
    double embed_gib = 0.0;
    double ple_table_gib = 19.07;
    double moe_gib = 16.88;
    size_t expert_bytes = 1769484; // NVFP4 routed expert (D=2048, inter=512)
    int num_layers = 40;
    int num_linear_layers = 30;
    int num_full_layers = 10;
    int num_experts_per_layer = 256;
    int num_kv_heads = 2;
    int head_dim = 256;
    int indexer_head_dim = 128;
    int indexer_compress_ratio = 4;
    int linear_num_value_heads = 32;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int requested_slots = 4;
    int requested_seq = 32768;
    int requested_chunk = 512;
    bool low_mem_flag = false;
    bool fast_fp8_flag = false;
    bool fp8_dense_env_set = false;
    bool fp8_dense_env_val = false;
    bool nvme_ple_env_set = false;
    bool nvme_ple_env_val = false;
    bool nvme_embed_env_set = false;
    bool nvme_embed_env_val = false;
    bool kv_nvme_env_set = false;
    bool kv_nvme_env_val = false;
    bool hybrid_flag = false;
    bool no_hybrid_flag = false;
    double vram_budget_gb = 0.0;
    bool spec_ngram = false;
    size_t ple_conv_state_bytes = 147456; // [9, 8192] BF16
};

struct Qwen4MetalMemoryPlan {
    bool gpu_low_mem = false;
    bool fp8_dense = false;
    bool nvme_embed = false;
    bool nvme_ple = false;
    bool kv_nvme = false;
    bool enable_cold_moe = false;
    bool budget_impossible = false;
    int num_resident_moe_layers = 40;
    int num_cold_moe_layers = 0;
    int cold_pool_slots = 0;
    int final_slots = 4;
    int final_seq = 32768;
    int final_chunk = 512;
    double wired_budget_gib = 0.0;
    double avail_kv_gib = 0.0;
    double est_kv_gib = 0.0;
    double min_required_gib = 0.0;
    double est_total_gib = 0.0;
    double est_verify_snap_gib = 0.0;
};

constexpr size_t kQwen4VerifyMaxTokens = 8;

// Speculative verify rollback snapshots: kQwen4VerifyMaxTokens copies of every recurrent per-slot state.
inline double estimate_qwen4_metal_verify_snap_gib(const Qwen4MetalMemoryPlanInput& in, int slots) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double lin_per_slot = (double)in.num_linear_layers * (
        (double)in.linear_num_value_heads * (double)in.linear_key_head_dim * (double)in.linear_value_head_dim * 4.0 +
        3.0 * 8192.0 * 2.0);
    const double tail_per_slot = (double)in.num_full_layers *
        (double)std::max(1, in.indexer_compress_ratio) * (double)in.indexer_head_dim * 2.0;
    const double per_slot = lin_per_slot + tail_per_slot + (double)in.ple_conv_state_bytes;
    return ((double)slots * (double)kQwen4VerifyMaxTokens * per_slot) / kGiB;
}

inline double estimate_qwen4_metal_kv_gib(const Qwen4MetalMemoryPlanInput& in, int slots, int seq) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const int cr = std::max(1, in.indexer_compress_ratio);
    const double lin_per_slot = (double)in.num_linear_layers * (
        (double)in.linear_num_value_heads * (double)in.linear_key_head_dim * (double)in.linear_value_head_dim * 4.0 +
        3.0 * 8192.0 * 2.0);
    const double full_per_slot = (double)in.num_full_layers * (
        2.0 * (double)seq * (double)in.num_kv_heads * (double)in.head_dim * 2.0 +
        (double)(seq / cr + 2) * (double)in.indexer_head_dim * 2.0);
    return ((double)slots * (lin_per_slot + full_per_slot)) / kGiB;
}

inline double estimate_qwen4_metal_kv_nvme_gib(const Qwen4MetalMemoryPlanInput& in, int slots, int seq) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const int cr = std::max(1, in.indexer_compress_ratio);
    const double lin_per_slot = (double)in.num_linear_layers * (
        (double)in.linear_num_value_heads * (double)in.linear_key_head_dim * (double)in.linear_value_head_dim * 4.0 +
        3.0 * 8192.0 * 2.0);
    const double idx_per_slot = (double)in.num_full_layers * (
        (double)(seq / cr + 2) * (double)in.indexer_head_dim * 2.0);
    return ((double)slots * (lin_per_slot + idx_per_slot)) / kGiB + 0.06;
}

inline Qwen4MetalMemoryPlan plan_qwen4_metal_memory(const Qwen4MetalMemoryPlanInput& in) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    Qwen4MetalMemoryPlan plan;
    plan.gpu_low_mem = in.low_mem_flag || (in.phys_ram_gib <= 32.0) || (in.gpu_ws_gib <= 24.0);
    plan.final_slots = std::max(1, in.requested_slots);
    plan.final_seq = std::max(2048, in.requested_seq);
    plan.final_chunk = std::max(1, in.requested_chunk);
    if (plan.gpu_low_mem && plan.final_chunk > 256) {
        plan.final_chunk = 256;
    } else if (in.phys_ram_gib < 64.0 && plan.final_chunk > 1024) {
        plan.final_chunk = 1024;
    }

    const double budget_gib = (in.vram_budget_gb > 0.0)
        ? in.vram_budget_gb
        : (plan.gpu_low_mem
            ? std::min(in.phys_ram_gib * 0.66, in.gpu_ws_gib * 0.98)
            : (in.gpu_ws_gib * 0.90));
    plan.wired_budget_gib = budget_gib;

    const double scratch_gib = (plan.final_chunk <= 256) ? 0.25 : 0.45;
    const double min_kv_gib = estimate_qwen4_metal_kv_gib(in, 1, 2048);
    auto est_spec = [&](int s) -> double {
        return in.spec_ngram ? estimate_qwen4_metal_verify_snap_gib(in, s) : 0.0;
    };
    const double min_spec_gib = est_spec(1);

    // 1. Decide FP8 dense weights, NVMe PLE, and NVMe embed modes
    if (in.fp8_dense_env_set) {
        plan.fp8_dense = in.fp8_dense_env_val && (in.fp8_dense_saved_gib > 0.0);
    } else {
        plan.fp8_dense = (in.fast_fp8_flag || plan.gpu_low_mem) && (in.fp8_dense_saved_gib > 0.0);
    }

    const double eff_dense_after_fp8 = std::max(0.1, in.dense_gib - (plan.fp8_dense ? in.fp8_dense_saved_gib : 0.0));

    if (in.nvme_ple_env_set) {
        plan.nvme_ple = in.nvme_ple_env_val;
    } else {
        double all_resident_min = eff_dense_after_fp8 + in.ple_table_gib + in.moe_gib + scratch_gib + min_kv_gib + min_spec_gib;
        plan.nvme_ple = plan.gpu_low_mem || (all_resident_min > budget_gib);
    }

    if (in.nvme_embed_env_set) {
        plan.nvme_embed = in.nvme_embed_env_val && (in.embed_gib > 0.0);
    } else {
        plan.nvme_embed = plan.nvme_ple && plan.gpu_low_mem && (in.embed_gib > 0.0);
    }

    const double eff_dense_gib = std::max(0.1, eff_dense_after_fp8 - (plan.nvme_embed ? in.embed_gib : 0.0));
    const double active_ple_gib = plan.nvme_ple ? 0.0 : in.ple_table_gib;
    const double resident_no_moe_gib = eff_dense_gib + active_ple_gib + scratch_gib;
    const double full_weight_gib = resident_no_moe_gib + in.moe_gib;
    const bool full_moe_fits = (full_weight_gib + min_kv_gib + min_spec_gib <= budget_gib);

    const bool can_offload_moe = !in.no_hybrid_flag && in.num_layers > 0 &&
                                 in.moe_gib > 0.05 && in.expert_bytes > 0 && in.num_experts_per_layer > 0;
    const bool force_cold_sim = in.low_mem_flag && in.vram_budget_gb <= 0.0 && in.phys_ram_gib > 32.0 &&
                                (full_weight_gib + min_kv_gib + min_spec_gib > 10.56);
    const bool want_cold_moe = can_offload_moe && (in.hybrid_flag || force_cold_sim || !full_moe_fits);

    if (!want_cold_moe) {
        plan.enable_cold_moe = false;
        plan.num_resident_moe_layers = in.num_layers;
        plan.num_cold_moe_layers = 0;
        plan.cold_pool_slots = 0;
        plan.min_required_gib = full_weight_gib + min_kv_gib + min_spec_gib;
        if (in.vram_budget_gb > 0.0 && plan.min_required_gib > in.vram_budget_gb) {
            plan.budget_impossible = true;
            return plan;
        }
        plan.avail_kv_gib = std::max(min_kv_gib, budget_gib - full_weight_gib);
        auto kv_room = [&](int s) -> double {
            return in.spec_ngram ? std::max(min_kv_gib, budget_gib - full_weight_gib - est_spec(s))
                                 : plan.avail_kv_gib;
        };
        const bool auto_kv_nvme = (in.requested_seq > 131072) &&
                                  (estimate_qwen4_metal_kv_gib(in, plan.final_slots, plan.final_seq) > kv_room(plan.final_slots));
        plan.kv_nvme = in.kv_nvme_env_set ? in.kv_nvme_env_val : auto_kv_nvme;
        auto est_kv = [&](int s, int l) -> double {
            return plan.kv_nvme ? estimate_qwen4_metal_kv_nvme_gib(in, s, l)
                                : estimate_qwen4_metal_kv_gib(in, s, l);
        };
        while (plan.final_slots > 1 && est_kv(plan.final_slots, plan.final_seq) > kv_room(plan.final_slots)) {
            plan.final_slots -= 1;
        }
        while (plan.final_seq > 2048 && est_kv(plan.final_slots, plan.final_seq) > kv_room(plan.final_slots)) {
            plan.final_seq = std::max(2048, plan.final_seq / 2);
        }
        plan.est_kv_gib = est_kv(plan.final_slots, plan.final_seq);
        plan.est_verify_snap_gib = est_spec(plan.final_slots);
        plan.est_total_gib = full_weight_gib + plan.est_kv_gib + plan.est_verify_snap_gib;
        return plan;
    }

    // 2. Cold-MoE LRU pool planning
    const double per_expert_gib = (double)in.expert_bytes / kGiB;
    int min_pool_slots = in.num_experts_per_layer;
    double min_pool_gib = (double)min_pool_slots * per_expert_gib;
    if (resident_no_moe_gib + min_pool_gib + min_kv_gib + min_spec_gib > budget_gib) {
        min_pool_slots = std::min(in.num_experts_per_layer, 64);
        min_pool_gib = (double)min_pool_slots * per_expert_gib;
    }

    plan.min_required_gib = resident_no_moe_gib + min_pool_gib + min_kv_gib + min_spec_gib;
    if (in.vram_budget_gb > 0.0 && plan.min_required_gib > in.vram_budget_gb) {
        plan.budget_impossible = true;
        plan.enable_cold_moe = false;
        return plan;
    }

    plan.enable_cold_moe = true;
    const double leftover_total_gib = std::max(min_pool_gib + min_kv_gib + min_spec_gib, budget_gib - resident_no_moe_gib);

    // Reserve KV cap so the Cold-MoE LRU pool stays generous (~6-8 GiB on 16 GB Mac mini).
    // When the user explicitly requests single-slot long context (--max-slots 1 --max-seq-len > 16384),
    // allow up to 35% of leftover RAM (capped at 3.2 GiB) so 131K context fits alongside ~5,000+ hot experts.
    const bool single_slot_long_ctx = (in.requested_slots == 1 && in.requested_seq > 16384);
    const double kv_cap_gib = (plan.gpu_low_mem && in.phys_ram_gib <= 24.0)
        ? (single_slot_long_ctx
            ? std::max(min_kv_gib, std::min(leftover_total_gib * 0.35, 3.2))
            : std::max(min_kv_gib, std::min(leftover_total_gib * 0.10, 0.50)))
        : std::max(min_kv_gib, std::min(leftover_total_gib * 0.25, 2.0));
    plan.avail_kv_gib = std::min(std::max(min_kv_gib, leftover_total_gib - min_pool_gib), kv_cap_gib);

    auto kv_room = [&](int s) -> double {
        return in.spec_ngram
            ? std::min(plan.avail_kv_gib, std::max(min_kv_gib, leftover_total_gib - min_pool_gib - est_spec(s)))
            : plan.avail_kv_gib;
    };

    const bool auto_kv_nvme = (in.requested_seq > 131072) &&
                              (estimate_qwen4_metal_kv_gib(in, plan.final_slots, plan.final_seq) > kv_room(plan.final_slots));
    plan.kv_nvme = in.kv_nvme_env_set ? in.kv_nvme_env_val : auto_kv_nvme;
    auto est_kv = [&](int s, int l) -> double {
        return plan.kv_nvme ? estimate_qwen4_metal_kv_nvme_gib(in, s, l)
                            : estimate_qwen4_metal_kv_gib(in, s, l);
    };

    while (plan.final_slots > 1 && est_kv(plan.final_slots, plan.final_seq) > kv_room(plan.final_slots)) {
        plan.final_slots -= 1;
    }
    while (plan.final_seq > 2048 && est_kv(plan.final_slots, plan.final_seq) > kv_room(plan.final_slots)) {
        plan.final_seq = std::max(2048, plan.final_seq / 2);
    }
    plan.est_kv_gib = est_kv(plan.final_slots, plan.final_seq);
    plan.est_verify_snap_gib = est_spec(plan.final_slots);

    double pool_budget_gib = std::max(min_pool_gib, budget_gib - resident_no_moe_gib - plan.est_kv_gib - plan.est_verify_snap_gib);
    // When --low-mem is explicitly used on a large-RAM machine without --vram-budget, cap pool to ~6.5 GiB
    // so LRU streaming behavior matches a 16 GB box instead of allocating all 10,240 experts.
    if (in.low_mem_flag && in.phys_ram_gib > 32.0 && in.vram_budget_gb <= 0.0) {
        pool_budget_gib = std::min(pool_budget_gib, 6.5);
    }

    plan.num_resident_moe_layers = 0;
    plan.num_cold_moe_layers = in.num_layers;
    const int max_cold_experts = plan.num_cold_moe_layers * in.num_experts_per_layer;
    int computed_slots = (per_expert_gib > 1e-9) ? expert_slot_count(pool_budget_gib, per_expert_gib, max_cold_experts) : min_pool_slots;
    plan.cold_pool_slots = clamp_cold_pool_slots(computed_slots, min_pool_slots, max_cold_experts);
    plan.est_total_gib = resident_no_moe_gib + plan.est_kv_gib + (double)plan.cold_pool_slots * per_expert_gib +
                         plan.est_verify_snap_gib;
    return plan;
}

// --dflash2 with --spec-ngram: when DFlash2 will load (resident MoE), the plan is the plain --dflash2 one,
// which does not charge verify snapshots; under Cold-MoE DFlash2 is skipped and the N-gram charge stands.
inline Qwen4MetalMemoryPlan plan_qwen4_metal_memory_for_drafter(Qwen4MetalMemoryPlanInput in, bool dflash2_usable) {
    if (in.spec_ngram && dflash2_usable) {
        Qwen4MetalMemoryPlanInput df2_in = in;
        df2_in.spec_ngram = false;
        const Qwen4MetalMemoryPlan df2_plan = plan_qwen4_metal_memory(df2_in);
        if (!df2_plan.enable_cold_moe && !df2_plan.budget_impossible) return df2_plan;
    }
    return plan_qwen4_metal_memory(in);
}

struct Qwen4VerifySnapshotPlanInput {
    int num_linear_layers = 0;
    int num_full_layers = 0;
    int slots = 0;
    size_t lin_conv_state_bytes = 0; // per linear layer
    size_t lin_ssm_state_bytes = 0;  // per linear layer
    size_t idx_k_tail_bytes = 0;     // per full layer
    size_t ple_conv_state_bytes = 0;
    bool dflash2_requested = false;
    bool dflash2_pipelines_ready = false;
    bool spec_ngram = false;
    bool cold_moe_active = false;
};

struct Qwen4VerifySnapshotPlan {
    bool dflash2_enabled = false;
    bool allocate = false;
    size_t conv_snap_bytes = 0;     // per linear layer
    size_t ssm_snap_bytes = 0;      // per linear layer
    size_t qsa_tail_snap_bytes = 0; // per full layer
    size_t ple_conv_snap_bytes = 0;
    size_t per_slot_bytes = 0;
    size_t total_bytes = 0;
};

inline Qwen4VerifySnapshotPlan plan_qwen4_verify_snapshots(const Qwen4VerifySnapshotPlanInput& in) {
    Qwen4VerifySnapshotPlan plan;
    plan.dflash2_enabled = in.dflash2_requested && in.dflash2_pipelines_ready && !in.cold_moe_active;
    plan.allocate = (plan.dflash2_enabled || in.spec_ngram) && in.slots > 0;
    if (!plan.allocate) return plan;
    const size_t n_lin = (size_t)std::max(0, in.num_linear_layers);
    const size_t n_full = (size_t)std::max(0, in.num_full_layers);
    plan.conv_snap_bytes = kQwen4VerifyMaxTokens * in.lin_conv_state_bytes;
    plan.ssm_snap_bytes = kQwen4VerifyMaxTokens * in.lin_ssm_state_bytes;
    plan.qsa_tail_snap_bytes = kQwen4VerifyMaxTokens * in.idx_k_tail_bytes;
    plan.ple_conv_snap_bytes = kQwen4VerifyMaxTokens * in.ple_conv_state_bytes;
    plan.per_slot_bytes = n_lin * (plan.conv_snap_bytes + plan.ssm_snap_bytes) +
                          n_full * plan.qsa_tail_snap_bytes + plan.ple_conv_snap_bytes;
    plan.total_bytes = (size_t)in.slots * plan.per_slot_bytes;
    return plan;
}

enum class Qwen4SpecDrafter { None, DFlash2, Ngram };

struct Qwen4SpecDrafterPlan {
    Qwen4SpecDrafter drafter = Qwen4SpecDrafter::None;
    int draft_k = 0;
};

constexpr int kQwen4NgramDefaultDraftK = 5;

// --dflash2 and --spec-ngram together: DFlash2 drafts when it loaded (Cold-MoE skips it), otherwise the
// prompt-lookup drafter does, provided the verify rollback state exists. None keeps the requested draft_k.
inline Qwen4SpecDrafterPlan select_qwen4_spec_drafter(bool dflash2_loaded, int dflash2_block, bool spec_ngram,
                                                      bool verify_ready, int requested_draft_k) {
    Qwen4SpecDrafterPlan plan;
    plan.draft_k = requested_draft_k;
    if (dflash2_loaded) {
        plan.drafter = Qwen4SpecDrafter::DFlash2;
        plan.draft_k = std::min(requested_draft_k, std::max(0, dflash2_block - 1));
    } else if (spec_ngram && verify_ready) {
        plan.drafter = Qwen4SpecDrafter::Ngram;
        const int k = requested_draft_k > 0 ? requested_draft_k : kQwen4NgramDefaultDraftK;
        plan.draft_k = std::clamp(k, 1, (int)kQwen4VerifyMaxTokens - 1);
    }
    return plan;
}

struct Qwen4PleLocation {
    int64_t shard = 0;
    int64_t local_row = 0;
    int64_t global_row = 0;
};

// Bit-exact CPU mirror of qwen4_ple_ngram_lookup_kernel index math.
inline Qwen4PleLocation qwen4_ple_ngram_locate(
    const int32_t* tokens,
    const int64_t slot_tok_hist[2],
    const int64_t mult[3],
    const int64_t head_vs[16],
    const int64_t head_off[16],
    int32_t eos_token_id,
    int64_t rows_per_shard,
    uint32_t t,
    uint32_t h)
{
    const int64_t s0    = static_cast<int64_t>(tokens[t]);
    const int64_t prev1 = (t < 1u) ? slot_tok_hist[1] : static_cast<int64_t>(tokens[t - 1u]);
    const int64_t prev2 = (t < 2u) ? slot_tok_hist[t] : static_cast<int64_t>(tokens[t - 2u]);

    const int64_t eos = static_cast<int64_t>(eos_token_id);
    const int64_t s1 = (prev1 == eos) ? eos : prev1;
    const int64_t s2 = (prev1 == eos || prev2 == eos) ? eos : prev2;

    int64_t mixed = static_cast<int64_t>(static_cast<uint64_t>(s0) * static_cast<uint64_t>(mult[0])) ^
                    static_cast<int64_t>(static_cast<uint64_t>(s1) * static_cast<uint64_t>(mult[1]));
    if (h >= 8u) {
        mixed ^= static_cast<int64_t>(static_cast<uint64_t>(s2) * static_cast<uint64_t>(mult[2]));
    }
    const int64_t vs = head_vs[h];
    int64_t r = mixed % vs;
    if (r < 0) r += vs;
    const int64_t global_row = r + head_off[h];
    Qwen4PleLocation loc;
    loc.global_row = global_row;
    loc.shard = global_row / rows_per_shard;
    loc.local_row = global_row % rows_per_shard;
    return loc;
}

inline float qwen4_fp8_e4m3_to_f32(uint8_t b) {
    static constexpr float kE4M3Lut[256] = {
        0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
        0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
        0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
        0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
        0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
        0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
        0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
        1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
        2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
        4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
        8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
        16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
        32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
        64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
        128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
        256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
        -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
        -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
        -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
        -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
        -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
        -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
        -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
        -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
        -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
        -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
        -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
        -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
        -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
        -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
        -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
        -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
    };
    return kE4M3Lut[b];
}

inline uint16_t qwen4_f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline void qwen4_ple_dequant_fp8_to_bf16(const uint8_t* src, uint16_t* dst, size_t n, float weight_scale) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = qwen4_f32_to_bf16_rne(qwen4_fp8_e4m3_to_f32(src[i]) * weight_scale);
    }
}

struct Qwen4VerifyBatchChunk {
    int seg_start = 0;
    int seg_count = 0;
    int token_offset = 0;
    int total_tokens = 0;
    std::vector<int32_t> local_offsets;
};

inline std::vector<Qwen4VerifyBatchChunk> plan_qwen4_verify_batch_chunks(
    const int32_t* seg_lens, int B, int max_batch_tokens, int max_segs_per_chunk = 64) {
    std::vector<Qwen4VerifyBatchChunk> chunks;
    if (!seg_lens || B <= 0) return chunks;
    const int tok_cap = std::max(1, max_batch_tokens);
    const int seg_cap = std::max(1, max_segs_per_chunk);
    int seg = 0;
    int tok_off = 0;
    while (seg < B) {
        Qwen4VerifyBatchChunk c;
        c.seg_start = seg;
        c.token_offset = tok_off;
        c.local_offsets.push_back(0);
        while (seg < B && c.seg_count < seg_cap) {
            const int len = std::max(1, seg_lens[seg]);
            if (c.seg_count > 0 && c.total_tokens + len > tok_cap) break;
            c.total_tokens += len;
            c.local_offsets.push_back(c.total_tokens);
            c.seg_count += 1;
            seg += 1;
        }
        tok_off += c.total_tokens;
        chunks.push_back(std::move(c));
    }
    return chunks;
}

inline bool qwen4_verify_batch_has_duplicate_slots(const int32_t* h_slots, int B) {
    if (!h_slots || B <= 1) return false;
    for (int i = 0; i < B; ++i) {
        for (int j = i + 1; j < B; ++j) {
            if (h_slots[i] == h_slots[j]) return true;
        }
    }
    return false;
}

inline std::vector<int32_t> plan_qwen4_df2_commit_offsets(const int32_t* counts, int B) {
    std::vector<int32_t> offs;
    if (B <= 0) return offs;
    offs.reserve(static_cast<size_t>(B) + 1u);
    int32_t acc = 0;
    offs.push_back(0);
    for (int b = 0; b < B; ++b) {
        int32_t c = (counts && counts[b] > 0) ? counts[b] : 0;
        acc += c;
        offs.push_back(acc);
    }
    return offs;
}

enum class Qwen4Bf16GemmKernel {
    Gemv,
    Gemv1Sg,
    Gemv1RowTg,
    SmallGemm,
    Tiled32,
    Tiled32x64Mpp,
    Tiled64,
    Tiled128x64
};

inline Qwen4Bf16GemmKernel select_qwen4_bf16_gemm_kernel(
    uint32_t M, uint32_t N, uint32_t K, bool out_fp32,
    bool has_tiled32x64, bool has_tiled128x64, bool has_tiled_f32, bool zero_offsets = true) {
    if (!out_fp32) {
        if (M >= 128u && N >= 64u && (K & 31u) == 0u && has_tiled128x64) {
            return Qwen4Bf16GemmKernel::Tiled128x64;
        }
        if (M >= 32u && (K & 31u) == 0u) {
            return Qwen4Bf16GemmKernel::Tiled64;
        }
        if (M >= 9u && (K & 31u) == 0u) {
            return has_tiled32x64 ? Qwen4Bf16GemmKernel::Tiled32x64Mpp : Qwen4Bf16GemmKernel::Tiled32;
        }
        if (M >= 1u && M <= 8u && N <= 512u && (K & 3u) == 0u && zero_offsets) {
            return Qwen4Bf16GemmKernel::Gemv1RowTg;
        }
    } else {
        if (M >= 9u && (K & 31u) == 0u) {
            if (has_tiled32x64) return Qwen4Bf16GemmKernel::Tiled32x64Mpp;
            if (has_tiled_f32) return Qwen4Bf16GemmKernel::Tiled32;
        }
    }
    if (M >= 2u && M <= 8u && N > 128u && (K & 3u) == 0u) {
        return Qwen4Bf16GemmKernel::SmallGemm;
    }
    if (N <= 128u && (K & 3u) == 0u) {
        return Qwen4Bf16GemmKernel::Gemv1Sg;
    }
    return Qwen4Bf16GemmKernel::Gemv;
}

}
