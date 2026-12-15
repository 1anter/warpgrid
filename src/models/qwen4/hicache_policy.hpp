#pragma once
// SPEC-23: WarpGrid Native 3-Tier HiCache Policy & SSD Serialization for Qwen4 CUDA.
// Pure C++20 header (zero CUDA dependencies, 100% host/ASan/UBSan testable).
//
// Completes the 3-tier symmetry alongside MoE/PLE weight tiering:
//   Tier-1 VRAM  : Active slot contiguous KV + DeltaNet state (0 extra VRAM for cross-request cache)
//   Tier-2 RAM   : Host pinned/pageable DDR5 RadixPrefixCache KV block pool + DeltaNet/PLE snapshots
//   Tier-3 NVMe  : Persistent SsdPrefixCacheStore backing (src/ssd_prefix_cache.hpp)

#include "../../prefix_cache.hpp"
#include "../../ssd_prefix_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace ink {

inline double clamp_host_mem_with_cgroup_gib(double meminfo_avail_gib,
                                             bool meminfo_known,
                                             bool cgroup_limited,
                                             uint64_t cgroup_limit_bytes,
                                             uint64_t cgroup_usage_bytes,
                                             bool* out_known = nullptr) noexcept {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    if (!meminfo_known && !cgroup_limited) {
        if (out_known) *out_known = false;
        return 0.0;
    }
    if (out_known) *out_known = true;
    double avail_gib = (meminfo_known && std::isfinite(meminfo_avail_gib)) ? std::max(0.0, meminfo_avail_gib) : 0.0;
    if (cgroup_limited) {
        const uint64_t cg_rem = (cgroup_limit_bytes > cgroup_usage_bytes)
            ? (cgroup_limit_bytes - cgroup_usage_bytes)
            : 0ULL;
        const double cg_avail_gib = static_cast<double>(cg_rem) / kGiB;
        avail_gib = meminfo_known ? std::min(avail_gib, cg_avail_gib) : cg_avail_gib;
    }
    return avail_gib;
}

enum class CgroupProbeStatus {
    Unlimited,  // No memory cgroup limit active (no memory hierarchy or all accessible levels unlimited)
    Limited,    // One or more memory cgroup limits found; remaining_bytes is the tightest remaining allowance
    Unresolved  // Applicable memory cgroup hierarchy could not be resolved safely -> caller must fail closed
};

struct CgroupProbeResult {
    CgroupProbeStatus status = CgroupProbeStatus::Unlimited;
    uint64_t remaining_bytes = 0;
};

// Resolve Linux cgroup v2 and v1 memory hierarchies via /proc/self/mountinfo
// (supporting v2 subtree mounts, combined/custom v1 memory mounts, and nested
// ancestor limits) and return the tightest remaining allowance across all
// accessible limiting levels. Fails closed (Unresolved) if an applicable memory
// cgroup entry cannot be safely resolved.
inline CgroupProbeResult probe_cgroup_memory_from_proc(const std::string& proc_cgroup_content,
                                                       const std::string& proc_mountinfo_content) {
    enum class ReadStatus { Value, Unlimited, Missing, Error };
    auto read_u64_strict = [](const std::string& path, bool allow_max, bool v1_unlimited_sentinel,
                              uint64_t& out) -> ReadStatus {
        errno = 0;
        std::ifstream f(path);
        if (!f) {
            return (errno == ENOENT || errno == ENOTDIR) ? ReadStatus::Missing : ReadStatus::Error;
        }
        std::string tok;
        if (!(f >> tok)) return ReadStatus::Error;
        if (allow_max && tok == "max") return ReadStatus::Unlimited;
        if (tok.empty() || tok[0] < '0' || tok[0] > '9') return ReadStatus::Error;
        errno = 0;
        char* endp = nullptr;
        unsigned long long v = std::strtoull(tok.c_str(), &endp, 10);
        if (errno == ERANGE || !endp || *endp != '\0') return ReadStatus::Error;
        out = static_cast<uint64_t>(v);
        if (v1_unlimited_sentinel && out >= (1ULL << 60)) return ReadStatus::Unlimited;
        return ReadStatus::Value;
    };
    auto v2_memory_controller_confirmed_absent = [](const std::string& dir) -> bool {
        // Confirm absence only when memory.current is ENOENT AND cgroup.controllers is readable without "memory".
        errno = 0;
        std::ifstream curf(dir + "/memory.current");
        if (curf || (errno != ENOENT && errno != ENOTDIR)) return false;
        std::ifstream ctrlf(dir + "/cgroup.controllers");
        if (!ctrlf) return false;
        std::string tok;
        while (ctrlf >> tok) {
            if (tok == "memory") return false;
        }
        return true;
    };
    auto file_readable = [](const std::string& path) -> bool {
        std::ifstream f(path);
        return static_cast<bool>(f);
    };
    auto has_ctrl_token = [](const std::string& ctrl, const char* target) -> bool {
        size_t pos = 0;
        while (pos <= ctrl.size()) {
            size_t comma = ctrl.find(',', pos);
            size_t len = (comma == std::string::npos) ? (ctrl.size() - pos) : (comma - pos);
            if (ctrl.compare(pos, len, target) == 0) return true;
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return false;
    };
    auto unescape_mountinfo = [](const std::string& s) -> std::string {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '\\' && i + 3 < s.size() &&
                s[i + 1] >= '0' && s[i + 1] <= '7' &&
                s[i + 2] >= '0' && s[i + 2] <= '7' &&
                s[i + 3] >= '0' && s[i + 3] <= '7') {
                unsigned val = static_cast<unsigned>((s[i + 1] - '0') * 64 +
                                                     (s[i + 2] - '0') * 8 +
                                                     (s[i + 3] - '0'));
                out.push_back(static_cast<char>(val));
                i += 3;
            } else {
                out.push_back(s[i]);
            }
        }
        return out;
    };
    auto split_abs_path = [](const std::string& raw, std::vector<std::string>& parts) -> bool {
        parts.clear();
        std::string s = raw;
        while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
        if (s.empty() || s[0] != '/') return false;
        size_t pos = 0;
        while (pos < s.size()) {
            while (pos < s.size() && s[pos] == '/') ++pos;
            if (pos >= s.size()) break;
            size_t end = s.find('/', pos);
            std::string comp = (end == std::string::npos) ? s.substr(pos) : s.substr(pos, end - pos);
            if (comp == ".." || comp == ".") return false; // Reject traversal components
            if (!comp.empty()) parts.push_back(std::move(comp));
            if (end == std::string::npos) break;
            pos = end + 1;
        }
        return true;
    };

    struct CgroupMount {
        bool is_v2 = false;
        std::vector<std::string> root_parts;
        std::string mount_point;
        std::string super_opts;
    };
    std::vector<CgroupMount> mounts;
    {
        std::istringstream mif(proc_mountinfo_content);
        std::string line;
        while (std::getline(mif, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            std::vector<std::string> toks;
            std::istringstream ls(line);
            std::string tok;
            while (ls >> tok) toks.push_back(std::move(tok));
            size_t sep = 0;
            while (sep < toks.size() && toks[sep] != "-") ++sep;
            if (sep < 6 || sep + 3 >= toks.size()) continue;
            const std::string& fstype = toks[sep + 1];
            const std::string& super_opts = toks[sep + 3];
            if (fstype != "cgroup2" && fstype != "cgroup") continue;
            if (fstype == "cgroup" && !has_ctrl_token(super_opts, "memory")) continue;

            CgroupMount cm;
            cm.is_v2 = (fstype == "cgroup2");
            if (!split_abs_path(unescape_mountinfo(toks[3]), cm.root_parts)) continue;
            cm.mount_point = unescape_mountinfo(toks[4]);
            while (cm.mount_point.size() > 1 && cm.mount_point.back() == '/') {
                cm.mount_point.pop_back();
            }
            cm.super_opts = super_opts;
            mounts.push_back(std::move(cm));
        }
    }

    bool cg_limited = false;
    bool any_unresolved = false;
    uint64_t min_rem = std::numeric_limits<uint64_t>::max();
    auto record_limit = [&](uint64_t lim, uint64_t cur) {
        const uint64_t rem = (lim > cur) ? (lim - cur) : 0ULL;
        if (!cg_limited || rem < min_rem) {
            min_rem = rem;
        }
        cg_limited = true;
    };

    std::istringstream cgf(proc_cgroup_content);
    std::string line;
    while (std::getline(cgf, line)) {
        size_t c1 = line.find(':');
        if (c1 == std::string::npos) continue;
        size_t c2 = line.find(':', c1 + 1);
        if (c2 == std::string::npos) continue;
        std::string ctrl = line.substr(c1 + 1, c2 - c1 - 1);
        std::string rel = line.substr(c2 + 1);

        const bool is_v2_entry = ctrl.empty();
        const bool is_v1_mem_entry = !is_v2_entry && has_ctrl_token(ctrl, "memory");
        if (!is_v2_entry && !is_v1_mem_entry) continue;

        std::vector<std::string> rel_parts;
        if (!split_abs_path(rel, rel_parts)) {
            any_unresolved = true;
            continue;
        }

        bool entry_resolved = false;
        for (const auto& cm : mounts) {
            if (cm.is_v2 != is_v2_entry) continue;
            if (rel_parts.size() < cm.root_parts.size()) continue;
            if (!std::equal(cm.root_parts.begin(), cm.root_parts.end(), rel_parts.begin())) continue;

            std::vector<std::string> dirs;
            dirs.reserve(rel_parts.size() - cm.root_parts.size() + 1);
            std::string cur = cm.mount_point;
            dirs.push_back(cur);
            for (size_t i = cm.root_parts.size(); i < rel_parts.size(); ++i) {
                if (!cur.empty() && cur.back() != '/') cur += "/";
                cur += rel_parts[i];
                dirs.push_back(cur);
            }

            const std::string& leaf = dirs.back();
            const bool leaf_ok = is_v2_entry
                ? (file_readable(leaf + "/memory.max") ||
                   file_readable(leaf + "/memory.current") ||
                   file_readable(leaf + "/cgroup.controllers") ||
                   file_readable(leaf + "/cgroup.procs"))
                : (file_readable(leaf + "/memory.limit_in_bytes") ||
                   file_readable(leaf + "/memory.usage_in_bytes") ||
                   file_readable(leaf + "/cgroup.procs"));
            if (!leaf_ok) continue;
            entry_resolved = true;

            // Walk every level from leaf up through every intermediate ancestor to mount_point.
            // Distinguish confirmed unlimited / controller-absent from unreadable or malformed limits.
            for (size_t i = dirs.size(); i-- > 0;) {
                const std::string& dir = dirs[i];
                uint64_t lim = 0, cur_bytes = 0;
                if (is_v2_entry) {
                    const ReadStatus lim_st = read_u64_strict(dir + "/memory.max", true, false, lim);
                    if (lim_st == ReadStatus::Value) {
                        // Honor numeric zero limits as well (0 bytes remaining)
                        const ReadStatus cur_st = read_u64_strict(dir + "/memory.current", false, false, cur_bytes);
                        if (cur_st == ReadStatus::Value) {
                            record_limit(lim, cur_bytes);
                        } else {
                            any_unresolved = true;
                        }
                    } else if (lim_st == ReadStatus::Error) {
                        any_unresolved = true;
                    } else if (lim_st == ReadStatus::Missing) {
                        const bool is_true_v2_root = (i == 0 && cm.root_parts.empty());
                        if (is_true_v2_root) {
                            // True cgroup v2 root has no memory.max unless cgroupns-virtualized;
                            // verify memory.current is also absent.
                            uint64_t dummy = 0;
                            if (read_u64_strict(dir + "/memory.current", false, false, dummy) != ReadStatus::Missing) {
                                any_unresolved = true;
                            }
                        } else if (!v2_memory_controller_confirmed_absent(dir)) {
                            any_unresolved = true;
                        }
                    }
                } else {
                    const ReadStatus lim_st = read_u64_strict(dir + "/memory.limit_in_bytes", false, true, lim);
                    if (lim_st == ReadStatus::Value) {
                        const ReadStatus cur_st = read_u64_strict(dir + "/memory.usage_in_bytes", false, false, cur_bytes);
                        if (cur_st == ReadStatus::Value) {
                            record_limit(lim, cur_bytes);
                        } else {
                            any_unresolved = true;
                        }
                    } else if (lim_st != ReadStatus::Unlimited) {
                        // Missing or unreadable/malformed limit in a mounted v1 memory hierarchy -> fail closed
                        any_unresolved = true;
                    }
                }
            }
        }

        if (!entry_resolved) {
            any_unresolved = true;
        }
    }

    CgroupProbeResult res;
    if (any_unresolved) {
        res.status = CgroupProbeStatus::Unresolved;
        res.remaining_bytes = 0;
    } else if (cg_limited) {
        res.status = CgroupProbeStatus::Limited;
        res.remaining_bytes = min_rem;
    } else {
        res.status = CgroupProbeStatus::Unlimited;
        res.remaining_bytes = 0;
    }
    return res;
}

inline double read_host_mem_available_gib(bool* out_known = nullptr) {
    if (out_known) *out_known = false;
#if defined(__linux__)
    bool meminfo_known = false;
    double meminfo_avail_gib = 0.0;
    {
        std::ifstream mf("/proc/meminfo");
        if (mf) {
            std::string key;
            uint64_t kb = 0;
            std::string unit;
            uint64_t avail_kb = 0;
            uint64_t free_kb = 0;
            bool saw_avail = false;
            bool saw_free = false;
            while (mf >> key >> kb >> unit) {
                if (key == "MemAvailable:") {
                    avail_kb = kb;
                    saw_avail = true;
                    break;
                }
                if (key == "MemFree:") {
                    free_kb = kb;
                    saw_free = true;
                }
            }
            if (saw_avail || saw_free) {
                meminfo_known = true;
                const uint64_t best_kb = saw_avail ? avail_kb : free_kb;
                meminfo_avail_gib = static_cast<double>(best_kb) / (1024.0 * 1024.0);
            }
        }
    }

    // Clamp against Linux container cgroup v2/v1 memory limits (via mountinfo + full ancestor walk)
    CgroupProbeResult cg_res;
    {
        std::ifstream cgf("/proc/self/cgroup");
        std::ifstream mif("/proc/self/mountinfo");
        if (cgf) {
            std::ostringstream cg_ss, mi_ss;
            cg_ss << cgf.rdbuf();
            if (mif) mi_ss << mif.rdbuf();
            cg_res = probe_cgroup_memory_from_proc(cg_ss.str(), mi_ss.str());
        }
    }
    if (cg_res.status == CgroupProbeStatus::Unresolved) {
        // Fail closed: do not fall back to host-wide MemAvailable when cgroup hierarchy is unresolved
        if (out_known) *out_known = false;
        return 0.0;
    }

    return clamp_host_mem_with_cgroup_gib(
        meminfo_avail_gib, meminfo_known,
        cg_res.status == CgroupProbeStatus::Limited,
        cg_res.remaining_bytes, 0ULL, out_known);
#else
    return 0.0;
#endif
}

inline bool hicache_checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool hicache_checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

struct HiCacheBudgetRequest {
    bool low_mem = false;
    double vram_total_gib = 0.0;
    double host_mem_avail_gib = 0.0;
    bool host_mem_known = true;     // false when host memory measurement failed (fail closed!)
    double requested_ram_gb = -1.0; // <0: auto, 0: off (legacy VRAM-only policy), >0: explicit host RAM GiB
    double os_headroom_gb = 4.0;    // Safe OS reserve so HiCache never pushes preloaded MoE weights into swap
    int max_slots = 1;
    int max_seq_len = 32768;
    size_t bytes_per_block = 0;
    size_t bytes_per_snapshot = 0;
    int prefix_cache_env = -1;      // -1: unset, 0: force off, 1: force on
    bool prefix_gb_env_set = false; // true if WARPGRID_Q4_PREFIX_GB was explicitly provided
    double prefix_gb_env = 0.0;     // WARPGRID_Q4_PREFIX_GB value for Tier-1 VRAM mode
};

struct HiCachePlan {
    bool enabled = false;
    bool host_backed = false;       // true = Tier-2 Host RAM (0 B VRAM), false = Tier-1 VRAM
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    double budget_gib = 0.0;
    double kv_pool_gib = 0.0;
    double snap_pool_gib = 0.0;
    std::string reason;
};

inline HiCachePlan compute_hicache_plan(const HiCacheBudgetRequest& req) {
    HiCachePlan plan;
    const uint64_t eff_slots_u64 = static_cast<uint64_t>(std::max(1, req.max_slots));
    const uint64_t eff_seq_u64 = static_cast<uint64_t>(std::max(1, req.max_seq_len));
    const uint64_t blocks_per_seq_u64 = (eff_seq_u64 + static_cast<uint64_t>(kKvBlockSize) - 1u) /
                                        static_cast<uint64_t>(kKvBlockSize);
    uint64_t min_logical_blocks_u64 = 0;
    if (!hicache_checked_mul_u64(eff_slots_u64, blocks_per_seq_u64, min_logical_blocks_u64) ||
        min_logical_blocks_u64 > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        plan.num_kv_blocks = std::numeric_limits<int>::max();
        plan.reason = "overflow in logical KV block count";
        return plan;
    }
    const int blocks_per_seq = static_cast<int>(blocks_per_seq_u64);
    const int min_logical_blocks = static_cast<int>(min_logical_blocks_u64);
    plan.num_kv_blocks = min_logical_blocks;
    plan.num_snapshots = 0;

    if (req.prefix_cache_env == 0) {
        plan.reason = "disabled via WARPGRID_Q4_PREFIX_CACHE=0";
        return plan;
    }
    if (req.bytes_per_block == 0 || req.bytes_per_snapshot == 0) {
        plan.reason = "invalid zero block/snapshot size";
        return plan;
    }

    const bool req_ram_finite = std::isfinite(req.requested_ram_gb);
    const double eff_req_ram = req_ram_finite ? req.requested_ram_gb : -1.0;
    const double eff_vram_gib = std::isfinite(req.vram_total_gib) ? req.vram_total_gib : 0.0;
    const bool is_low_vram = req.low_mem && eff_vram_gib <= 16.5;
    const bool want_host_ram =
        (eff_req_ram > 0.0) ||
        (eff_req_ram < 0.0 && is_low_vram && req.prefix_cache_env != 1);

    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    constexpr double kMaxCapGiB = 4096.0;

    if (!want_host_ram) {
        // Legacy Tier-1 VRAM RadixPrefixCache policy (unchanged for >16.5 GiB GPUs or explicit opt-out)
        bool enable_vram_cache = !is_low_vram || (req.prefix_cache_env == 1);
        if (!enable_vram_cache) {
            plan.reason = "disabled on <=16.5 GiB GPU (--hicache-ram-gb 0)";
            return plan;
        }
        double cap_gb = req.low_mem ? 1.0 : 8.0;
        if (req.prefix_gb_env_set) {
            // Preserve legacy clamp semantics (present <=0 clamps to 0.5 GiB; non-finite rejected to safe cap)
            cap_gb = std::isfinite(req.prefix_gb_env)
                ? std::clamp(req.prefix_gb_env, 0.5, kMaxCapGiB)
                : 0.5;
        }
        const double raw_cap_blocks = (cap_gb * kGiB) / static_cast<double>(req.bytes_per_block);
        const int cap_blocks = (!std::isfinite(raw_cap_blocks) || raw_cap_blocks >= static_cast<double>(std::numeric_limits<int>::max()))
            ? std::numeric_limits<int>::max()
            : std::max(1, static_cast<int>(raw_cap_blocks));
        plan.enabled = true;
        plan.host_backed = false;
        plan.num_kv_blocks = req.low_mem
            ? std::min(min_logical_blocks, cap_blocks)
            : std::max(std::max(512, blocks_per_seq), std::min(min_logical_blocks, cap_blocks));
        plan.num_snapshots = req.low_mem ? 4 : 16;
        plan.budget_gib = cap_gb;
        plan.kv_pool_gib = static_cast<double>(plan.num_kv_blocks) * static_cast<double>(req.bytes_per_block) / kGiB;
        plan.snap_pool_gib = static_cast<double>(plan.num_snapshots) * static_cast<double>(req.bytes_per_snapshot) / kGiB;
        plan.reason = "tier1_vram";
        return plan;
    }

    // Tier-2 Host DDR5 RAM HiCache (0 B extra VRAM, fail-closed when host RAM cannot be verified)
    if (!req.host_mem_known || !std::isfinite(req.host_mem_avail_gib) || req.host_mem_avail_gib <= 0.0) {
        plan.reason = "host available memory unknown or exhausted (failing closed to preserve OS stability)";
        return plan;
    }

    const double headroom = std::isfinite(req.os_headroom_gb)
        ? std::clamp(req.os_headroom_gb, 2.0, 1024.0)
        : 4.0;
    double budget_gib = 0.0;
    const double safe_avail = std::max(0.0, req.host_mem_avail_gib - headroom);
    if (eff_req_ram > 0.0) {
        // Respect the same OS headroom reserve (default 4 GiB, overridable >=2 GiB via
        // WARPGRID_Q4_PRELOAD_HEADROOM_GB) in explicit mode too so host OOM is prevented.
        budget_gib = std::min(std::min(eff_req_ram, kMaxCapGiB), safe_avail);
    } else {
        // Auto mode on <=16.5 GiB GPUs: take up to 50% of post-preload safe RAM, capped at 4.0 GiB
        budget_gib = std::min(safe_avail * 0.5, 4.0);
    }

    uint64_t min_blocks_bytes = 0;
    uint64_t min_snaps_bytes = 0;
    uint64_t min_total_bytes = 0;
    if (!hicache_checked_mul_u64(min_logical_blocks_u64, static_cast<uint64_t>(req.bytes_per_block), min_blocks_bytes) ||
        !hicache_checked_mul_u64(2u, static_cast<uint64_t>(req.bytes_per_snapshot), min_snaps_bytes) ||
        !hicache_checked_add_u64(min_blocks_bytes, min_snaps_bytes, min_total_bytes)) {
        plan.reason = "overflow in minimum HiCache byte calculation";
        return plan;
    }

    const double min_required_gib = static_cast<double>(min_total_bytes) / kGiB;
    if (!std::isfinite(budget_gib) || budget_gib <= 0.0 || budget_gib < min_required_gib) {
        plan.enabled = false;
        plan.host_backed = false;
        plan.budget_gib = std::isfinite(budget_gib) ? budget_gib : 0.0;
        plan.reason = "insufficient post-preload host RAM headroom for HiCache (need >= " +
                      std::to_string(min_required_gib) + " GiB, safe budget " +
                      std::to_string(plan.budget_gib) + " GiB)";
        return plan;
    }

    const double budget_bytes_d = std::clamp(budget_gib * kGiB, 0.0, static_cast<double>(std::numeric_limits<uint64_t>::max() / 2u));
    const uint64_t budget_bytes = static_cast<uint64_t>(budget_bytes_d);
    // Reserve up to 35% of budget for DeltaNet/PLE boundary snapshots (clamped to [2, 16]),
    // while guaranteeing enough remaining bytes for at least min_logical_blocks KV blocks.
    const uint64_t max_snap_bytes_by_floor =
        (budget_bytes > min_blocks_bytes) ? (budget_bytes - min_blocks_bytes) : 0ULL;
    const uint64_t target_snap_bytes = std::min(
        max_snap_bytes_by_floor,
        std::max<uint64_t>(min_snaps_bytes, static_cast<uint64_t>(budget_bytes_d * 0.35)));
    const uint64_t n_snaps_u64 = std::clamp<uint64_t>(
        target_snap_bytes / static_cast<uint64_t>(req.bytes_per_snapshot), 2u, 16u);
    const int n_snaps = static_cast<int>(n_snaps_u64);

    uint64_t actual_snap_bytes = 0;
    if (!hicache_checked_mul_u64(n_snaps_u64, static_cast<uint64_t>(req.bytes_per_snapshot), actual_snap_bytes)) {
        plan.reason = "overflow in snapshot byte budget";
        return plan;
    }
    const uint64_t rem_for_kv = (budget_bytes > actual_snap_bytes) ? (budget_bytes - actual_snap_bytes) : min_blocks_bytes;
    const uint64_t n_blocks_u64 = std::min<uint64_t>(
        static_cast<uint64_t>(std::numeric_limits<int>::max()),
        std::max<uint64_t>(min_logical_blocks_u64, rem_for_kv / static_cast<uint64_t>(req.bytes_per_block)));
    const int n_blocks = static_cast<int>(n_blocks_u64);

    plan.enabled = true;
    plan.host_backed = true;
    plan.num_kv_blocks = n_blocks;
    plan.num_snapshots = n_snaps;
    plan.budget_gib = budget_gib;
    plan.kv_pool_gib = static_cast<double>(n_blocks) * static_cast<double>(req.bytes_per_block) / kGiB;
    plan.snap_pool_gib = static_cast<double>(n_snaps) * static_cast<double>(req.bytes_per_snapshot) / kGiB;
    plan.reason = (eff_req_ram > 0.0) ? "tier2_host_ram_explicit" : "tier2_host_ram_auto";
    return plan;
}

// Host-testable layout descriptor for Qwen4 CUDA Tier-3 NVMe SSD Prefix Cache payloads.
struct Qwen4CudaSsdLayout {
    bool fp8_kv = false;
    int n_full = 0;
    int n_lin = 0;
    int kv_heads_loc = 0;
    int head_dim = 0;
    int hidden_size = 0;
    int indexer_compress_ratio = 4;
    int indexer_head_dim = 128;
    int max_seq_len = 32768;

    size_t blk_kv_bytes = 0;      // per full layer per 64-tok block (K or V)
    size_t blk_sc_bytes = 0;      // per full layer per 64-tok block (FP8 scale, 0 if BF16)
    size_t blk_idx_bytes = 0;     // per full layer per 64-tok block (idx_comp_k BF16)

    size_t conv_bytes = 0;        // per linear layer
    size_t ssm_bytes = 0;         // per linear layer
    size_t tail_bytes = 0;        // per full layer
    size_t ple_tok_hist_bytes = 0;
    size_t ple_conv_bytes = 0;

    uint32_t expected_flags() const noexcept {
        return fp8_kv ? kSsdKvFlagQwen4CudaFp8 : kSsdKvFlagQwen4CudaBf16;
    }

    size_t per_layer_block_bytes() const noexcept {
        return fp8_kv
            ? (2u * blk_kv_bytes + 2u * blk_sc_bytes + blk_idx_bytes)
            : (2u * blk_kv_bytes + blk_idx_bytes);
    }

    size_t expected_global_bytes(int num_blocks) const noexcept {
        if (num_blocks <= 0 || n_full <= 0) return 0;
        const size_t plb = per_layer_block_bytes();
        const size_t total_blks = static_cast<size_t>(n_full) * static_cast<size_t>(num_blocks);
        if (plb > 0 && total_blks > std::numeric_limits<size_t>::max() / plb) return 0;
        return total_blks * plb;
    }

    size_t expected_local_bytes() const noexcept {
        if (n_lin < 0 || n_full <= 0) return 0;
        return sizeof(int32_t)
             + static_cast<size_t>(n_lin) * (conv_bytes + ssm_bytes)
             + static_cast<size_t>(n_full) * tail_bytes
             + ple_tok_hist_bytes
             + ple_conv_bytes;
    }
};

struct Qwen4CudaHostPoolView {
    // Non-owning raw byte pointers (Host RAM pointers when hicache_host_backed == true)
    std::vector<uint8_t*> kv_k;        // [n_full]
    std::vector<uint8_t*> kv_v;        // [n_full]
    std::vector<uint8_t*> kv_k_scale;  // [n_full] (only when fp8_kv)
    std::vector<uint8_t*> kv_v_scale;  // [n_full] (only when fp8_kv)
    std::vector<uint8_t*> kv_idx;      // [n_full]

    std::vector<uint8_t*> snap_lin_conv; // [n_lin]
    std::vector<uint8_t*> snap_lin_ssm;  // [n_lin]
    std::vector<uint8_t*> snap_idx_tail; // [n_full]
    uint8_t* snap_ple_tok_hist = nullptr;
    uint8_t* snap_ple_conv = nullptr;
    int32_t snap_pos = 0;
};

inline bool qwen4_cuda_pack_ssd_payload_from_host(
    const Qwen4CudaSsdLayout& lay,
    const Qwen4CudaHostPoolView& src,
    const std::vector<int64_t>& tokens,
    int num_blocks,
    int num_kv_blocks,
    const std::vector<int32_t>& phys_blocks,
    SsdKvPayload& out_payload)
{
    const int max_blocks_per_seq = (lay.max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    if (num_blocks <= 0 || num_blocks > max_blocks_per_seq) return false;
    if (static_cast<int>(phys_blocks.size()) < num_blocks) return false;
    if (static_cast<int>(tokens.size()) < num_blocks * kKvBlockSize) return false;
    if (src.snap_pos != num_blocks * kKvBlockSize) return false;
    for (int b = 0; b < num_blocks; ++b) {
        if (phys_blocks[b] < 0 || phys_blocks[b] >= num_kv_blocks) return false;
    }
    if (static_cast<int>(src.kv_k.size()) != lay.n_full ||
        static_cast<int>(src.kv_v.size()) != lay.n_full ||
        static_cast<int>(src.kv_idx.size()) != lay.n_full ||
        static_cast<int>(src.snap_lin_conv.size()) != lay.n_lin ||
        static_cast<int>(src.snap_lin_ssm.size()) != lay.n_lin ||
        static_cast<int>(src.snap_idx_tail.size()) != lay.n_full ||
        !src.snap_ple_tok_hist || !src.snap_ple_conv) {
        return false;
    }
    if (lay.fp8_kv &&
        (static_cast<int>(src.kv_k_scale.size()) != lay.n_full ||
         static_cast<int>(src.kv_v_scale.size()) != lay.n_full)) {
        return false;
    }

    const size_t g_bytes = lay.expected_global_bytes(num_blocks);
    const size_t l_bytes = lay.expected_local_bytes();
    if (g_bytes == 0 || l_bytes == 0) return false;

    out_payload = SsdKvPayload{};
    out_payload.hdr.num_blocks        = static_cast<uint32_t>(num_blocks);
    out_payload.hdr.num_global_visits = static_cast<uint32_t>(lay.n_full);
    out_payload.hdr.num_local_visits  = static_cast<uint32_t>(lay.n_lin);
    out_payload.hdr.kv_dim            = static_cast<uint32_t>(lay.kv_heads_loc * lay.head_dim);
    out_payload.hdr.num_kv_heads      = static_cast<uint32_t>(lay.kv_heads_loc);
    out_payload.hdr.hidden_size       = static_cast<uint32_t>(lay.hidden_size);
    out_payload.hdr.local_cap         = static_cast<uint32_t>(lay.indexer_compress_ratio);
    out_payload.hdr.flags             = lay.expected_flags();
    out_payload.tokens.assign(tokens.begin(), tokens.begin() + static_cast<size_t>(num_blocks) * kKvBlockSize);

    out_payload.global_kv_raw.resize(g_bytes);
    size_t g_off = 0;
    for (int fi = 0; fi < lay.n_full; ++fi) {
        const uint8_t* k_base   = src.kv_k[fi];
        const uint8_t* v_base   = src.kv_v[fi];
        const uint8_t* idx_base = src.kv_idx[fi];
        const uint8_t* ks_base  = lay.fp8_kv ? src.kv_k_scale[fi] : nullptr;
        const uint8_t* vs_base  = lay.fp8_kv ? src.kv_v_scale[fi] : nullptr;
        for (int b = 0; b < num_blocks; ++b) {
            const size_t phys = static_cast<size_t>(phys_blocks[b]);
            std::memcpy(out_payload.global_kv_raw.data() + g_off, k_base + phys * lay.blk_kv_bytes, lay.blk_kv_bytes);
            g_off += lay.blk_kv_bytes;
            std::memcpy(out_payload.global_kv_raw.data() + g_off, v_base + phys * lay.blk_kv_bytes, lay.blk_kv_bytes);
            g_off += lay.blk_kv_bytes;
            if (lay.fp8_kv) {
                std::memcpy(out_payload.global_kv_raw.data() + g_off, ks_base + phys * lay.blk_sc_bytes, lay.blk_sc_bytes);
                g_off += lay.blk_sc_bytes;
                std::memcpy(out_payload.global_kv_raw.data() + g_off, vs_base + phys * lay.blk_sc_bytes, lay.blk_sc_bytes);
                g_off += lay.blk_sc_bytes;
            }
            std::memcpy(out_payload.global_kv_raw.data() + g_off, idx_base + phys * lay.blk_idx_bytes, lay.blk_idx_bytes);
            g_off += lay.blk_idx_bytes;
        }
    }

    out_payload.local_snap_raw.resize(l_bytes);
    size_t l_off = 0;
    const int32_t sn_pos = src.snap_pos;
    std::memcpy(out_payload.local_snap_raw.data() + l_off, &sn_pos, sizeof(int32_t));
    l_off += sizeof(int32_t);
    for (int li = 0; li < lay.n_lin; ++li) {
        std::memcpy(out_payload.local_snap_raw.data() + l_off, src.snap_lin_conv[li], lay.conv_bytes);
        l_off += lay.conv_bytes;
        std::memcpy(out_payload.local_snap_raw.data() + l_off, src.snap_lin_ssm[li], lay.ssm_bytes);
        l_off += lay.ssm_bytes;
    }
    for (int fi = 0; fi < lay.n_full; ++fi) {
        std::memcpy(out_payload.local_snap_raw.data() + l_off, src.snap_idx_tail[fi], lay.tail_bytes);
        l_off += lay.tail_bytes;
    }
    std::memcpy(out_payload.local_snap_raw.data() + l_off, src.snap_ple_tok_hist, lay.ple_tok_hist_bytes);
    l_off += lay.ple_tok_hist_bytes;
    std::memcpy(out_payload.local_snap_raw.data() + l_off, src.snap_ple_conv, lay.ple_conv_bytes);
    l_off += lay.ple_conv_bytes;

    return g_off == g_bytes && l_off == l_bytes;
}

inline bool qwen4_cuda_validate_ssd_payload(
    const Qwen4CudaSsdLayout& lay,
    const SsdKvPayload& payload,
    int& out_num_blocks)
{
    out_num_blocks = 0;
    if (payload.hdr.flags != lay.expected_flags()) return false;
    const int max_blocks_per_seq = (lay.max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    const int num_blocks = static_cast<int>(payload.hdr.num_blocks);
    if (num_blocks <= 0 || num_blocks > max_blocks_per_seq) return false;
    if (static_cast<int>(payload.hdr.num_global_visits) != lay.n_full ||
        static_cast<int>(payload.hdr.num_local_visits) != lay.n_lin ||
        static_cast<int>(payload.hdr.kv_dim) != lay.kv_heads_loc * lay.head_dim ||
        static_cast<int>(payload.hdr.num_kv_heads) != lay.kv_heads_loc ||
        static_cast<int>(payload.hdr.hidden_size) != lay.hidden_size ||
        static_cast<int>(payload.hdr.local_cap) != lay.indexer_compress_ratio) {
        return false;
    }
    const size_t expected_g = lay.expected_global_bytes(num_blocks);
    const size_t expected_l = lay.expected_local_bytes();
    if (expected_g == 0 || expected_l == 0) return false;
    if (payload.global_kv_raw.size() != expected_g ||
        payload.local_snap_raw.size() != expected_l ||
        payload.tokens.size() != static_cast<size_t>(num_blocks) * kKvBlockSize) {
        return false;
    }
    int32_t sn_pos = 0;
    std::memcpy(&sn_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    if (sn_pos != num_blocks * kKvBlockSize) return false;
    out_num_blocks = num_blocks;
    return true;
}

inline bool qwen4_cuda_unpack_ssd_payload_to_host(
    const Qwen4CudaSsdLayout& lay,
    const SsdKvPayload& payload,
    const std::vector<int32_t>& phys_blocks,
    int num_kv_blocks,
    Qwen4CudaHostPoolView& dst)
{
    int num_blocks = 0;
    if (!qwen4_cuda_validate_ssd_payload(lay, payload, num_blocks)) return false;
    if (static_cast<int>(phys_blocks.size()) < num_blocks) return false;
    for (int b = 0; b < num_blocks; ++b) {
        if (phys_blocks[b] < 0 || phys_blocks[b] >= num_kv_blocks) return false;
    }
    if (static_cast<int>(dst.kv_k.size()) != lay.n_full ||
        static_cast<int>(dst.kv_v.size()) != lay.n_full ||
        static_cast<int>(dst.kv_idx.size()) != lay.n_full ||
        static_cast<int>(dst.snap_lin_conv.size()) != lay.n_lin ||
        static_cast<int>(dst.snap_lin_ssm.size()) != lay.n_lin ||
        static_cast<int>(dst.snap_idx_tail.size()) != lay.n_full ||
        !dst.snap_ple_tok_hist || !dst.snap_ple_conv) {
        return false;
    }
    if (lay.fp8_kv &&
        (static_cast<int>(dst.kv_k_scale.size()) != lay.n_full ||
         static_cast<int>(dst.kv_v_scale.size()) != lay.n_full)) {
        return false;
    }

    size_t g_off = 0;
    for (int fi = 0; fi < lay.n_full; ++fi) {
        uint8_t* k_base   = dst.kv_k[fi];
        uint8_t* v_base   = dst.kv_v[fi];
        uint8_t* idx_base = dst.kv_idx[fi];
        uint8_t* ks_base  = lay.fp8_kv ? dst.kv_k_scale[fi] : nullptr;
        uint8_t* vs_base  = lay.fp8_kv ? dst.kv_v_scale[fi] : nullptr;
        for (int b = 0; b < num_blocks; ++b) {
            const size_t phys = static_cast<size_t>(phys_blocks[b]);
            std::memcpy(k_base + phys * lay.blk_kv_bytes, payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes);
            g_off += lay.blk_kv_bytes;
            std::memcpy(v_base + phys * lay.blk_kv_bytes, payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes);
            g_off += lay.blk_kv_bytes;
            if (lay.fp8_kv) {
                std::memcpy(ks_base + phys * lay.blk_sc_bytes, payload.global_kv_raw.data() + g_off, lay.blk_sc_bytes);
                g_off += lay.blk_sc_bytes;
                std::memcpy(vs_base + phys * lay.blk_sc_bytes, payload.global_kv_raw.data() + g_off, lay.blk_sc_bytes);
                g_off += lay.blk_sc_bytes;
            }
            std::memcpy(idx_base + phys * lay.blk_idx_bytes, payload.global_kv_raw.data() + g_off, lay.blk_idx_bytes);
            g_off += lay.blk_idx_bytes;
        }
    }

    size_t l_off = 0;
    int32_t sn_pos = 0;
    std::memcpy(&sn_pos, payload.local_snap_raw.data() + l_off, sizeof(int32_t));
    l_off += sizeof(int32_t);
    dst.snap_pos = sn_pos;
    for (int li = 0; li < lay.n_lin; ++li) {
        std::memcpy(dst.snap_lin_conv[li], payload.local_snap_raw.data() + l_off, lay.conv_bytes);
        l_off += lay.conv_bytes;
        std::memcpy(dst.snap_lin_ssm[li], payload.local_snap_raw.data() + l_off, lay.ssm_bytes);
        l_off += lay.ssm_bytes;
    }
    for (int fi = 0; fi < lay.n_full; ++fi) {
        std::memcpy(dst.snap_idx_tail[fi], payload.local_snap_raw.data() + l_off, lay.tail_bytes);
        l_off += lay.tail_bytes;
    }
    std::memcpy(dst.snap_ple_tok_hist, payload.local_snap_raw.data() + l_off, lay.ple_tok_hist_bytes);
    l_off += lay.ple_tok_hist_bytes;
    std::memcpy(dst.snap_ple_conv, payload.local_snap_raw.data() + l_off, lay.ple_conv_bytes);
    l_off += lay.ple_conv_bytes;
    return true;
}

} // namespace ink
