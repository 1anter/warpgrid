#pragma once

#include "hicache_policy.hpp"
#include "models/ergo/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace ink {

enum class ErgoHiCacheMode : int32_t {
    Disabled = 0,
    Tier1Vram = 1,
    Tier2HostRam = 2,
    Tier3SsdOnly = 3,
};

struct ErgoHiCacheGeometry {
    int num_global_layers = 0;
    int num_local_layers = 0;
    int kv_heads_local = 0;
    int head_dim = 0;
    int kv_dim_local = 0;
    int local_window = 0;
    bool kv_fp8_global = true;
    size_t global_elem_bytes = 1;
    size_t bytes_per_kv_block = 0;
    size_t bytes_per_snapshot = 0;
};

struct ErgoHiCacheRequest {
    ErgoConfig cfg;
    int tp_size = 1;
    int tp_rank = 0;
    int max_slots = 1;
    int max_seq_len = 32768;
    bool kv_fp8_global = true;
    bool unified_memory = false;
    double vram_total_gib = 0.0;
    double vram_free_gib = 0.0;
    double host_mem_avail_gib = 0.0;
    bool host_mem_known = true;
    double requested_ram_gb = -1.0;
    double os_headroom_gb = 4.0;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    int prefix_cache_env = -1;
    bool prefix_gb_env_set = false;
    double prefix_gb_env = 0.0;
    int snapshots_env = -1;
};

struct ErgoHiCachePlan {
    ErgoHiCacheMode mode = ErgoHiCacheMode::Disabled;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    bool ssd_enabled = false;
    size_t vram_pool_bytes = 0;
    size_t ram_pool_bytes = 0;
    ErgoHiCacheGeometry geom{};
    std::string reason;
};

inline ErgoHiCacheGeometry compute_ergo_hicache_geometry(
    const ErgoConfig& cfg,
    int tp_size,
    int tp_rank,
    int max_seq_len,
    bool kv_fp8_global)
{
    ErgoHiCacheGeometry g{};
    const int eff_tp = std::max(1, tp_size);
    const int eff_rank = std::clamp(tp_rank, 0, eff_tp - 1);
    const ErgoTpPlan tp = ErgoTpPlan::make(cfg, eff_tp, eff_rank);
    g.num_global_layers = cfg.num_global_layers();
    g.num_local_layers = cfg.num_local_layers();
    g.kv_heads_local = tp.kv_heads_local;
    g.head_dim = cfg.head_dim;
    g.kv_dim_local = tp.kv_dim_local;
    g.local_window = std::min(std::max(1, max_seq_len), std::max(1, cfg.local_attention_window));
    g.kv_fp8_global = kv_fp8_global;
    g.global_elem_bytes = kv_fp8_global ? 1u : 2u;

    uint64_t blk_bytes = 0;
    uint64_t tmp = 0;
    if (hicache_checked_mul_u64(static_cast<uint64_t>(std::max(0, g.num_global_layers)), 2u, tmp) &&
        hicache_checked_mul_u64(tmp, static_cast<uint64_t>(kKvBlockSize), tmp) &&
        hicache_checked_mul_u64(tmp, static_cast<uint64_t>(std::max(0, g.kv_dim_local)), tmp) &&
        hicache_checked_mul_u64(tmp, static_cast<uint64_t>(g.global_elem_bytes), blk_bytes) &&
        blk_bytes <= std::numeric_limits<size_t>::max()) {
        g.bytes_per_kv_block = static_cast<size_t>(blk_bytes);
    }

    uint64_t snap_bytes = 0;
    if (hicache_checked_mul_u64(static_cast<uint64_t>(std::max(0, g.num_local_layers)), 2u, tmp) &&
        hicache_checked_mul_u64(tmp, static_cast<uint64_t>(g.local_window), tmp) &&
        hicache_checked_mul_u64(tmp, static_cast<uint64_t>(std::max(0, g.kv_dim_local)), tmp) &&
        hicache_checked_mul_u64(tmp, 2u, snap_bytes) &&
        snap_bytes <= std::numeric_limits<size_t>::max()) {
        g.bytes_per_snapshot = static_cast<size_t>(snap_bytes);
    }
    return g;
}

inline int compute_ergo_ssd_only_snapshots(double ssd_cache_gb, size_t bytes_per_block, size_t bytes_per_snapshot, int max_seq_len) noexcept {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double cap_gib = (std::isfinite(ssd_cache_gb) && ssd_cache_gb > 0.0) ? ssd_cache_gb : 8.0;
    const int ref_blocks = std::max(1, std::min(max_seq_len, 16384) / kKvBlockSize);
    const double est_entry_gib =
        (static_cast<double>(ref_blocks) * static_cast<double>(bytes_per_block) +
         static_cast<double>(bytes_per_snapshot)) / kGiB;
    if (!std::isfinite(est_entry_gib) || est_entry_gib <= 0.0) return 4;
    const int fit = static_cast<int>(cap_gib / est_entry_gib);
    return std::clamp(fit, 4, 16);
}

inline ErgoHiCachePlan resolve_ergo_hicache_plan(const ErgoHiCacheRequest& req) {
    ErgoHiCachePlan out{};
    out.geom = compute_ergo_hicache_geometry(
        req.cfg, req.tp_size, req.tp_rank, req.max_seq_len, req.kv_fp8_global);

    const uint64_t eff_slots = static_cast<uint64_t>(std::max(1, req.max_slots));
    const uint64_t eff_seq = static_cast<uint64_t>(std::max(1, req.max_seq_len));
    const uint64_t blocks_per_seq = (eff_seq + static_cast<uint64_t>(kKvBlockSize) - 1u) /
                                    static_cast<uint64_t>(kKvBlockSize);
    uint64_t min_blocks_u64 = 0;
    if (!hicache_checked_mul_u64(eff_slots, blocks_per_seq, min_blocks_u64) ||
        min_blocks_u64 > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        out.num_kv_blocks = std::numeric_limits<int>::max();
        out.reason = "overflow in logical KV block count";
        return out;
    }
    const int min_logical_blocks = static_cast<int>(min_blocks_u64);
    out.num_kv_blocks = min_logical_blocks;

    if (req.prefix_cache_env == 0) {
        out.reason = "disabled via prefix cache env=0";
        return out;
    }
    if (out.geom.bytes_per_kv_block == 0 || out.geom.bytes_per_snapshot == 0) {
        out.reason = "invalid zero block/snapshot size";
        return out;
    }

    const bool has_ssd = !req.ssd_cache_dir.empty();
    const double eff_req_ram = std::isfinite(req.requested_ram_gb) ? req.requested_ram_gb : -1.0;
    const double eff_vram_free = (std::isfinite(req.vram_free_gib) && req.vram_free_gib > 0.0) ? req.vram_free_gib : 0.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    constexpr double kVramSafetyReserveGiB = 2.0;

    auto make_ssd_only = [&](const std::string& why) -> ErgoHiCachePlan {
        ErgoHiCachePlan p = out;
        p.mode = ErgoHiCacheMode::Tier3SsdOnly;
        p.num_kv_blocks = min_logical_blocks;
        p.num_snapshots = (req.snapshots_env > 0)
            ? std::clamp(req.snapshots_env, 1, 64)
            : compute_ergo_ssd_only_snapshots(req.ssd_cache_gb, out.geom.bytes_per_kv_block,
                                              out.geom.bytes_per_snapshot, req.max_seq_len);
        p.ssd_enabled = true;
        p.vram_pool_bytes = 0;
        p.ram_pool_bytes = 0;
        p.reason = why;
        return p;
    };

    if (has_ssd && eff_req_ram == 0.0) {
        return make_ssd_only("tier3_ssd_only_zero_vram");
    }

    HiCacheBudgetRequest hc_req{};
    hc_req.low_mem = (req.vram_total_gib <= 16.5) || (eff_vram_free < 4.0);
    hc_req.unified_memory = req.unified_memory;
    hc_req.vram_total_gib = req.vram_total_gib;
    hc_req.host_mem_avail_gib = req.host_mem_avail_gib;
    hc_req.host_mem_known = req.host_mem_known;
    hc_req.requested_ram_gb = eff_req_ram;
    hc_req.os_headroom_gb = req.os_headroom_gb;
    hc_req.max_slots = req.max_slots;
    hc_req.max_seq_len = req.max_seq_len;
    hc_req.bytes_per_block = out.geom.bytes_per_kv_block;
    hc_req.bytes_per_snapshot = out.geom.bytes_per_snapshot;
    hc_req.prefix_cache_env = req.prefix_cache_env;
    hc_req.prefix_gb_env_set = req.prefix_gb_env_set;
    hc_req.prefix_gb_env = req.prefix_gb_env;

    HiCachePlan hc = compute_hicache_plan(hc_req);
    if (hc.enabled && hc.host_backed) {
        const uint64_t kv_bytes = static_cast<uint64_t>(hc.num_kv_blocks) * static_cast<uint64_t>(out.geom.bytes_per_kv_block);
        const uint64_t sn_bytes = static_cast<uint64_t>(hc.num_snapshots) * static_cast<uint64_t>(out.geom.bytes_per_snapshot);
        out.mode = ErgoHiCacheMode::Tier2HostRam;
        out.num_kv_blocks = hc.num_kv_blocks;
        out.num_snapshots = hc.num_snapshots;
        out.ssd_enabled = has_ssd;
        out.vram_pool_bytes = 0;
        out.ram_pool_bytes = static_cast<size_t>(kv_bytes + sn_bytes);
        out.reason = hc.reason;
        return out;
    }

    if (hc.enabled && !hc.host_backed) {
        const double one_snap_gib = static_cast<double>(out.geom.bytes_per_snapshot) / kGiB;
        const double usable_vram_gib = std::max(0.0, eff_vram_free - kVramSafetyReserveGiB);
        const double min_tier1_gib = hc.kv_pool_gib + 2.0 * one_snap_gib;
        if (hc.num_kv_blocks >= min_logical_blocks && usable_vram_gib >= min_tier1_gib) {
            int snaps = hc.num_snapshots;
            if (req.snapshots_env >= 0) {
                snaps = req.snapshots_env;
            } else {
                const double free_after_pool_gib = std::max(0.0, usable_vram_gib - hc.kv_pool_gib);
                snaps = compute_budgeted_num_snapshots(
                    free_after_pool_gib * 0.75, one_snap_gib, 4, 64, 0.25);
            }
            if (snaps > 0) {
                const uint64_t kv_bytes = static_cast<uint64_t>(hc.num_kv_blocks) * static_cast<uint64_t>(out.geom.bytes_per_kv_block);
                const uint64_t sn_bytes = static_cast<uint64_t>(snaps) * static_cast<uint64_t>(out.geom.bytes_per_snapshot);
                out.mode = ErgoHiCacheMode::Tier1Vram;
                out.num_kv_blocks = hc.num_kv_blocks;
                out.num_snapshots = snaps;
                out.ssd_enabled = has_ssd;
                out.vram_pool_bytes = static_cast<size_t>(kv_bytes + sn_bytes);
                out.ram_pool_bytes = 0;
                out.reason = hc.reason;
                return out;
            }
        }
        if (has_ssd) {
            return make_ssd_only(req.unified_memory ? "tier3_ssd_only_uma_tight_vram" : "tier3_ssd_only_tight_vram");
        }
        out.reason = "insufficient post-preload VRAM headroom for Tier-1 prefix pool";
        return out;
    }

    if (has_ssd) {
        return make_ssd_only("tier3_ssd_only_fallback");
    }
    out.reason = hc.reason;
    return out;
}

inline void ergo_apply_tp_hicache_agreement(
    ErgoHiCachePlan& plan,
    int agreed_kv_blocks,
    int agreed_snapshots,
    bool agreed_ssd) noexcept
{
    plan.ssd_enabled = plan.ssd_enabled && agreed_ssd;
    if (agreed_snapshots <= 0 || agreed_kv_blocks <= 0 ||
        (plan.mode == ErgoHiCacheMode::Tier3SsdOnly && !plan.ssd_enabled)) {
        plan.mode = ErgoHiCacheMode::Disabled;
        plan.num_snapshots = 0;
        plan.ssd_enabled = false;
        plan.vram_pool_bytes = 0;
        plan.ram_pool_bytes = 0;
        return;
    }
    plan.num_kv_blocks = agreed_kv_blocks;
    plan.num_snapshots = agreed_snapshots;
    if (plan.mode == ErgoHiCacheMode::Tier1Vram) {
        plan.vram_pool_bytes =
            static_cast<size_t>(plan.num_kv_blocks) * plan.geom.bytes_per_kv_block +
            static_cast<size_t>(plan.num_snapshots) * plan.geom.bytes_per_snapshot;
        plan.ram_pool_bytes = 0;
    } else if (plan.mode == ErgoHiCacheMode::Tier2HostRam) {
        plan.vram_pool_bytes = 0;
        plan.ram_pool_bytes =
            static_cast<size_t>(plan.num_kv_blocks) * plan.geom.bytes_per_kv_block +
            static_cast<size_t>(plan.num_snapshots) * plan.geom.bytes_per_snapshot;
    } else if (plan.mode == ErgoHiCacheMode::Tier3SsdOnly) {
        plan.vram_pool_bytes = 0;
        plan.ram_pool_bytes = 0;
    }
}

inline int ergo_leading_system_message_count(const json::Value& req) noexcept {
    int cnt = 0;
    if (req.contains("messages") && req["messages"].is_array()) {
        for (const auto& m : req["messages"].arr) {
            if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) break;
            const std::string& role = m["role"].str;
            if (role == "system" || role == "developer") ++cnt;
            else break;
        }
    }
    return std::max(1, cnt);
}

inline std::string ergo_namespace_ssd_cache_dir(const std::string& ssd_cache_dir, int tp_size, int tp_rank) {
    if (ssd_cache_dir.empty() || tp_size <= 1) return ssd_cache_dir;
    const std::string suffix = "/tp_r" + std::to_string(std::max(0, tp_rank)) +
                               "_of_" + std::to_string(tp_size);
    std::string out;
    size_t pos = 0;
    while (pos <= ssd_cache_dir.size()) {
        size_t comma = ssd_cache_dir.find(',', pos);
        std::string part = (comma == std::string::npos)
            ? ssd_cache_dir.substr(pos)
            : ssd_cache_dir.substr(pos, comma - pos);
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.front()))) part.erase(part.begin());
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.back()))) part.pop_back();
        if (!part.empty()) {
            while (part.size() > 1 && (part.back() == '/' || part.back() == '\\')) part.pop_back();
            if (!out.empty()) out.push_back(',');
            out += part + suffix;
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

inline bool ergo_pack_slot_ssd_payload(
    const ErgoHiCacheGeometry& geom,
    int hidden_size,
    int local_cap,
    const std::vector<int64_t>& tokens,
    int num_blocks,
    const std::vector<const uint8_t*>& global_k,
    const std::vector<const uint8_t*>& global_v,
    const std::vector<const uint8_t*>& local_k,
    const std::vector<const uint8_t*>& local_v,
    SsdKvPayload& out_payload)
{
    if (num_blocks <= 0 || local_cap <= 0 || geom.local_window <= 0) return false;
    if (static_cast<int>(global_k.size()) != geom.num_global_layers ||
        static_cast<int>(global_v.size()) != geom.num_global_layers ||
        static_cast<int>(local_k.size()) != geom.num_local_layers ||
        static_cast<int>(local_v.size()) != geom.num_local_layers) {
        return false;
    }
    const uint64_t pos_u64 = static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(kKvBlockSize);
    if (pos_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        tokens.size() < pos_u64) {
        return false;
    }
    const int32_t pos = static_cast<int32_t>(pos_u64);
    const size_t g_row_bytes = static_cast<size_t>(geom.kv_dim_local) * geom.global_elem_bytes;
    const size_t g_layer_bytes = static_cast<size_t>(pos) * g_row_bytes;
    const size_t l_row_bytes = static_cast<size_t>(geom.kv_dim_local) * 2u;
    const int win = std::min(pos, geom.local_window);
    const size_t l_layer_bytes = static_cast<size_t>(geom.local_window) * l_row_bytes;

    out_payload = SsdKvPayload{};
    out_payload.hdr.num_blocks = static_cast<uint32_t>(num_blocks);
    out_payload.hdr.num_global_visits = static_cast<uint32_t>(geom.num_global_layers);
    out_payload.hdr.num_local_visits = static_cast<uint32_t>(geom.num_local_layers);
    out_payload.hdr.kv_dim = static_cast<uint32_t>(geom.kv_dim_local);
    out_payload.hdr.num_kv_heads = static_cast<uint32_t>(geom.kv_heads_local);
    out_payload.hdr.hidden_size = static_cast<uint32_t>(hidden_size);
    out_payload.hdr.local_cap = static_cast<uint32_t>(geom.local_window);
    out_payload.hdr.flags = geom.kv_fp8_global ? kSsdKvFlagErgoCudaFp8 : kSsdKvFlagErgoCudaBf16;
    out_payload.tokens.assign(tokens.begin(), tokens.begin() + static_cast<size_t>(pos));

    out_payload.global_kv_raw.resize(static_cast<size_t>(geom.num_global_layers) * 2u * g_layer_bytes);
    size_t g_off = 0;
    for (int g = 0; g < geom.num_global_layers; ++g) {
        if (!global_k[g] || !global_v[g]) return false;
        std::memcpy(out_payload.global_kv_raw.data() + g_off, global_k[g], g_layer_bytes);
        g_off += g_layer_bytes;
        std::memcpy(out_payload.global_kv_raw.data() + g_off, global_v[g], g_layer_bytes);
        g_off += g_layer_bytes;
    }

    out_payload.local_snap_raw.assign(sizeof(int32_t) + static_cast<size_t>(geom.num_local_layers) * 2u * l_layer_bytes, 0);
    size_t l_off = 0;
    std::memcpy(out_payload.local_snap_raw.data() + l_off, &pos, sizeof(int32_t));
    l_off += sizeof(int32_t);

    const int live_start = pos - win;
    for (int l = 0; l < geom.num_local_layers; ++l) {
        if (!local_k[l] || !local_v[l]) return false;
        for (int i = 0; i < win; ++i) {
            const int ring_idx = (live_start + i) % local_cap;
            std::memcpy(out_payload.local_snap_raw.data() + l_off + static_cast<size_t>(i) * l_row_bytes,
                        local_k[l] + static_cast<size_t>(ring_idx) * l_row_bytes, l_row_bytes);
        }
        l_off += l_layer_bytes;
        for (int i = 0; i < win; ++i) {
            const int ring_idx = (live_start + i) % local_cap;
            std::memcpy(out_payload.local_snap_raw.data() + l_off + static_cast<size_t>(i) * l_row_bytes,
                        local_v[l] + static_cast<size_t>(ring_idx) * l_row_bytes, l_row_bytes);
        }
        l_off += l_layer_bytes;
    }
    return true;
}

inline bool ergo_unpack_slot_ssd_payload(
    const ErgoHiCacheGeometry& geom,
    int hidden_size,
    int local_cap,
    const SsdKvPayload& payload,
    const std::vector<uint8_t*>& global_k,
    const std::vector<uint8_t*>& global_v,
    const std::vector<uint8_t*>& local_k,
    const std::vector<uint8_t*>& local_v,
    int32_t* out_pos = nullptr)
{
    const int num_blocks = static_cast<int>(payload.hdr.num_blocks);
    if (num_blocks <= 0 || local_cap <= 0 || geom.local_window <= 0) return false;
    const uint32_t want_flag = geom.kv_fp8_global ? kSsdKvFlagErgoCudaFp8 : kSsdKvFlagErgoCudaBf16;
    if (payload.hdr.flags != want_flag) return false;
    if (static_cast<int>(payload.hdr.num_global_visits) != geom.num_global_layers ||
        static_cast<int>(payload.hdr.num_local_visits) != geom.num_local_layers ||
        static_cast<int>(payload.hdr.kv_dim) != geom.kv_dim_local ||
        static_cast<int>(payload.hdr.num_kv_heads) != geom.kv_heads_local ||
        static_cast<int>(payload.hdr.hidden_size) != hidden_size ||
        static_cast<int>(payload.hdr.local_cap) != geom.local_window) {
        return false;
    }
    if (static_cast<int>(global_k.size()) != geom.num_global_layers ||
        static_cast<int>(global_v.size()) != geom.num_global_layers ||
        static_cast<int>(local_k.size()) != geom.num_local_layers ||
        static_cast<int>(local_v.size()) != geom.num_local_layers) {
        return false;
    }
    const uint64_t pos_u64 = static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(kKvBlockSize);
    if (pos_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        payload.tokens.size() != pos_u64) {
        return false;
    }
    const int32_t pos = static_cast<int32_t>(pos_u64);
    const size_t g_row_bytes = static_cast<size_t>(geom.kv_dim_local) * geom.global_elem_bytes;
    const size_t g_layer_bytes = static_cast<size_t>(pos) * g_row_bytes;
    const size_t l_row_bytes = static_cast<size_t>(geom.kv_dim_local) * 2u;
    const size_t l_layer_bytes = static_cast<size_t>(geom.local_window) * l_row_bytes;
    const size_t want_g = static_cast<size_t>(geom.num_global_layers) * 2u * g_layer_bytes;
    const size_t want_l = sizeof(int32_t) + static_cast<size_t>(geom.num_local_layers) * 2u * l_layer_bytes;
    if (payload.global_kv_raw.size() != want_g || payload.local_snap_raw.size() != want_l) return false;

    int32_t hdr_pos = 0;
    std::memcpy(&hdr_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    if (hdr_pos != pos) return false;

    size_t g_off = 0;
    for (int g = 0; g < geom.num_global_layers; ++g) {
        if (!global_k[g] || !global_v[g]) return false;
        std::memcpy(global_k[g], payload.global_kv_raw.data() + g_off, g_layer_bytes);
        g_off += g_layer_bytes;
        std::memcpy(global_v[g], payload.global_kv_raw.data() + g_off, g_layer_bytes);
        g_off += g_layer_bytes;
    }

    size_t l_off = sizeof(int32_t);
    const int win = std::min(pos, geom.local_window);
    const int live_start = pos - win;
    for (int l = 0; l < geom.num_local_layers; ++l) {
        if (!local_k[l] || !local_v[l]) return false;
        for (int i = 0; i < win; ++i) {
            const int ring_idx = (live_start + i) % local_cap;
            std::memcpy(local_k[l] + static_cast<size_t>(ring_idx) * l_row_bytes,
                        payload.local_snap_raw.data() + l_off + static_cast<size_t>(i) * l_row_bytes, l_row_bytes);
        }
        l_off += l_layer_bytes;
        for (int i = 0; i < win; ++i) {
            const int ring_idx = (live_start + i) % local_cap;
            std::memcpy(local_v[l] + static_cast<size_t>(ring_idx) * l_row_bytes,
                        payload.local_snap_raw.data() + l_off + static_cast<size_t>(i) * l_row_bytes, l_row_bytes);
        }
        l_off += l_layer_bytes;
    }
    if (out_pos) *out_pos = pos;
    return true;
}

}
