#pragma once

#include "prefix_cache.hpp"
#include "ssd_prefix_cache.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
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
    Unlimited,
    Limited,
    Unresolved
};

struct CgroupProbeResult {
    CgroupProbeStatus status = CgroupProbeStatus::Unlimited;
    uint64_t remaining_bytes = 0;
};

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
            if (comp == ".." || comp == ".") return false;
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

            for (size_t i = dirs.size(); i-- > 0;) {
                const std::string& dir = dirs[i];
                uint64_t lim = 0, cur_bytes = 0;
                if (is_v2_entry) {
                    const ReadStatus lim_st = read_u64_strict(dir + "/memory.max", true, false, lim);
                    if (lim_st == ReadStatus::Value) {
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

inline bool hicache_parse_nonneg_double(const char* raw, double& out) noexcept {
    if (!raw) return false;
    while (*raw && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (*raw == '\0') return false;
    errno = 0;
    char* endp = nullptr;
    const double v = std::strtod(raw, &endp);
    if (errno == ERANGE || endp == raw) return false;
    while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
    if (*endp != '\0') return false;
    if (!std::isfinite(v) || v < 0.0) return false;
    out = v;
    return true;
}

inline double resolve_hicache_ram_gb(double cli_ram_gb,
                                     const char* generic_env_val,
                                     const char* legacy_env_val = nullptr) noexcept {
    if (std::isfinite(cli_ram_gb) && cli_ram_gb >= 0.0) {
        return cli_ram_gb;
    }
    double parsed = 0.0;
    if (hicache_parse_nonneg_double(generic_env_val, parsed)) {
        return parsed;
    }
    if (hicache_parse_nonneg_double(legacy_env_val, parsed)) {
        return parsed;
    }
    return -1.0;
}

inline double resolve_hicache_ram_gb_from_env(double cli_ram_gb,
                                              const char* legacy_env_name = "WARPGRID_Q4_HICACHE_RAM_GB") noexcept {
    const char* generic_val = std::getenv("WARPGRID_HICACHE_RAM_GB");
    const char* legacy_val = (legacy_env_name && legacy_env_name[0] != '\0')
        ? std::getenv(legacy_env_name)
        : nullptr;
    return resolve_hicache_ram_gb(cli_ram_gb, generic_val, legacy_val);
}

inline double resolve_hicache_headroom_gb(const char* generic_env_val,
                                          const char* legacy_env_val = nullptr) noexcept {
    double parsed = 0.0;
    if (hicache_parse_nonneg_double(generic_env_val, parsed) && parsed > 0.0) {
        return std::clamp(parsed, 2.0, 1024.0);
    }
    if (hicache_parse_nonneg_double(legacy_env_val, parsed) && parsed > 0.0) {
        return std::clamp(parsed, 2.0, 1024.0);
    }
    return 4.0;
}

inline double resolve_hicache_headroom_gb_from_env(
    const char* legacy_env_name = "WARPGRID_Q4_PRELOAD_HEADROOM_GB") noexcept {
    const char* generic_val = std::getenv("WARPGRID_HICACHE_HEADROOM_GB");
    const char* legacy_val = (legacy_env_name && legacy_env_name[0] != '\0')
        ? std::getenv(legacy_env_name)
        : nullptr;
    return resolve_hicache_headroom_gb(generic_val, legacy_val);
}

inline bool hicache_should_use_tier3_ssd(const std::string& ssd_cache_dir,
                                         bool prefix_pool_ready,
                                         int tp_size = 1) noexcept {
    return !ssd_cache_dir.empty() && prefix_pool_ready && tp_size == 1;
}

inline void hicache_hash_checkpoint_files(Sha256Hasher& sha, const std::string& model_dir) {
    auto hash_file_sample = [&](const std::string& p) {
        std::ifstream sf(p, std::ios::binary);
        if (!sf) return;
        sf.seekg(0, std::ios::end);
        const std::streamoff fsz = sf.tellg();
        if (fsz <= 0) return;
        uint64_t fsz_u64 = static_cast<uint64_t>(fsz);
        sha.update(&fsz_u64, sizeof(fsz_u64));
        try {
            auto ftime = std::filesystem::last_write_time(p).time_since_epoch().count();
            sha.update(&ftime, sizeof(ftime));
        } catch (...) {}
        constexpr int kNumSamples = 8;
        char sbuf[4096];
        sf.seekg(0, std::ios::beg);
        if (p.size() >= 12 && p.compare(p.size() - 12, 12, ".safetensors") == 0 && fsz >= 8) {
            uint64_t hdr_len = 0;
            sf.read(reinterpret_cast<char*>(&hdr_len), 8);
            if (sf.gcount() == 8) {
                sha.update(&hdr_len, 8);
                const uint64_t cap_hdr = std::min<uint64_t>(hdr_len, 4ULL * 1024ULL * 1024ULL);
                uint64_t rem = cap_hdr;
                while (rem > 0 && sf) {
                    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, sizeof(sbuf)));
                    sf.read(sbuf, static_cast<std::streamsize>(chunk));
                    const std::streamsize got = sf.gcount();
                    if (got <= 0) break;
                    sha.update(sbuf, static_cast<size_t>(got));
                    rem -= static_cast<uint64_t>(got);
                }
            }
        }
        for (int si = 0; si < kNumSamples; ++si) {
            const std::streamoff max_off = std::max<std::streamoff>(0, fsz - static_cast<std::streamoff>(sizeof(sbuf)));
            const std::streamoff off = (kNumSamples > 1)
                ? static_cast<std::streamoff>((static_cast<uint64_t>(max_off) * static_cast<uint64_t>(si)) /
                                              static_cast<uint64_t>(kNumSamples - 1))
                : 0;
            sf.clear();
            sf.seekg(off, std::ios::beg);
            sf.read(sbuf, sizeof(sbuf));
            if (sf.gcount() > 0) sha.update(sbuf, static_cast<size_t>(sf.gcount()));
        }
    };
    hash_file_sample(model_dir + "/config.json");
    hash_file_sample(model_dir + "/tokenizer.json");
    hash_file_sample(model_dir + "/model.safetensors.index.json");
    std::vector<std::string> shard_paths;
    try {
        for (const auto& ent : std::filesystem::directory_iterator(model_dir)) {
            if (!ent.is_regular_file()) continue;
            std::string fname = ent.path().filename().string();
            if (fname.size() >= 12 && fname.compare(fname.size() - 12, 12, ".safetensors") == 0) {
                shard_paths.push_back(ent.path().string());
            }
        }
    } catch (...) {}
    std::sort(shard_paths.begin(), shard_paths.end());
    for (const auto& sp : shard_paths) {
        std::string bname = std::filesystem::path(sp).filename().string();
        sha.update(bname.data(), bname.size());
        hash_file_sample(sp);
    }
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
    bool unified_memory = false;
    bool snapshots_only_host = false;
    double vram_total_gib = 0.0;
    double host_mem_avail_gib = 0.0;
    bool host_mem_known = true;
    double requested_ram_gb = -1.0;
    double os_headroom_gb = 4.0;
    int max_slots = 1;
    int max_seq_len = 32768;
    size_t bytes_per_block = 0;
    size_t bytes_per_snapshot = 0;
    int prefix_cache_env = -1;
    bool prefix_gb_env_set = false;
    double prefix_gb_env = 0.0;
};

struct HiCachePlan {
    bool enabled = false;
    bool host_backed = false;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    double budget_gib = 0.0;
    double kv_pool_gib = 0.0;
    double snap_pool_gib = 0.0;
    std::string reason;
};

inline bool resolve_prefix_cache_enabled(bool no_prefix_cache_flag, int expert_bank_serve_port) noexcept {
    return !no_prefix_cache_flag && expert_bank_serve_port <= 0;
}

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
        plan.reason = "disabled via prefix cache env=0";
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
    const bool want_host_ram = !req.unified_memory && (
        (eff_req_ram > 0.0) ||
        (eff_req_ram < 0.0 && is_low_vram && req.prefix_cache_env != 1));

    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    constexpr double kMaxCapGiB = 4096.0;

    if (!want_host_ram) {
        bool enable_vram_cache = req.unified_memory || !is_low_vram || (req.prefix_cache_env == 1);
        if (!enable_vram_cache) {
            plan.reason = "disabled on <=16.5 GiB GPU (--hicache-ram-gb 0)";
            return plan;
        }
        double cap_gb = req.low_mem ? 1.0 : 8.0;
        if (req.prefix_gb_env_set) {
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
        plan.reason = req.unified_memory ? "tier1_uma_bypass_tier2" : "tier1_vram";
        return plan;
    }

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
        budget_gib = std::min(std::min(eff_req_ram, kMaxCapGiB), safe_avail);
    } else {
        budget_gib = std::min(safe_avail * 0.5, 4.0);
    }

    uint64_t min_blocks_bytes = 0;
    uint64_t min_snaps_bytes = 0;
    uint64_t min_total_bytes = 0;
    if (req.snapshots_only_host) {
        if (!hicache_checked_mul_u64(2u, static_cast<uint64_t>(req.bytes_per_snapshot), min_snaps_bytes)) {
            plan.reason = "overflow in minimum HiCache byte calculation";
            return plan;
        }
        min_total_bytes = min_snaps_bytes;
    } else if (!hicache_checked_mul_u64(min_logical_blocks_u64, static_cast<uint64_t>(req.bytes_per_block), min_blocks_bytes) ||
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
    const uint64_t max_snap_bytes_by_floor =
        (budget_bytes > min_blocks_bytes) ? (budget_bytes - min_blocks_bytes) : 0ULL;
    const uint64_t target_snap_bytes = req.snapshots_only_host
        ? budget_bytes
        : std::min(max_snap_bytes_by_floor,
                   std::max<uint64_t>(min_snaps_bytes, static_cast<uint64_t>(budget_bytes_d * 0.35)));
    const uint64_t n_snaps_u64 = std::clamp<uint64_t>(
        target_snap_bytes / static_cast<uint64_t>(req.bytes_per_snapshot), 2u, 16u);
    const int n_snaps = static_cast<int>(n_snaps_u64);

    uint64_t actual_snap_bytes = 0;
    if (!hicache_checked_mul_u64(n_snaps_u64, static_cast<uint64_t>(req.bytes_per_snapshot), actual_snap_bytes)) {
        plan.reason = "overflow in snapshot byte budget";
        return plan;
    }
    int n_blocks = min_logical_blocks;
    if (!req.snapshots_only_host) {
        const uint64_t rem_for_kv = (budget_bytes > actual_snap_bytes) ? (budget_bytes - actual_snap_bytes) : min_blocks_bytes;
        const uint64_t n_blocks_u64 = std::min<uint64_t>(
            static_cast<uint64_t>(std::numeric_limits<int>::max()),
            std::max<uint64_t>(min_logical_blocks_u64, rem_for_kv / static_cast<uint64_t>(req.bytes_per_block)));
        n_blocks = static_cast<int>(n_blocks_u64);
    }

    plan.enabled = true;
    plan.host_backed = true;
    plan.num_kv_blocks = n_blocks;
    plan.num_snapshots = n_snaps;
    plan.budget_gib = budget_gib;
    plan.kv_pool_gib = req.snapshots_only_host
        ? 0.0
        : (static_cast<double>(n_blocks) * static_cast<double>(req.bytes_per_block) / kGiB);
    plan.snap_pool_gib = static_cast<double>(n_snaps) * static_cast<double>(req.bytes_per_snapshot) / kGiB;
    plan.reason = (eff_req_ram > 0.0) ? "tier2_host_ram_explicit" : "tier2_host_ram_auto";
    return plan;
}

struct HiCacheKvBlockPlane {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    size_t block_bytes = 0;
};

struct HiCacheBlobSlice {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    size_t bytes = 0;
};

inline bool hicache_compute_planes_bytes(
    const std::vector<HiCacheKvBlockPlane>& planes,
    int num_blocks,
    uint64_t& out_bytes) noexcept
{
    out_bytes = 0;
    if (num_blocks <= 0 || planes.empty()) return false;
    uint64_t per_block_total = 0;
    for (const auto& pl : planes) {
        if (!hicache_checked_add_u64(per_block_total, static_cast<uint64_t>(pl.block_bytes), per_block_total)) {
            return false;
        }
    }
    return hicache_checked_mul_u64(per_block_total, static_cast<uint64_t>(num_blocks), out_bytes) && out_bytes > 0;
}

inline bool hicache_compute_snapshot_bytes(
    const std::vector<HiCacheBlobSlice>& slices,
    uint64_t& out_bytes) noexcept
{
    out_bytes = sizeof(int32_t);
    for (const auto& sl : slices) {
        if (!hicache_checked_add_u64(out_bytes, static_cast<uint64_t>(sl.bytes), out_bytes)) {
            return false;
        }
    }
    return out_bytes > sizeof(int32_t);
}

inline bool hicache_pack_kv_blocks_and_snapshot(
    const SsdKvEntryHeader& hdr_template,
    const std::vector<int64_t>& tokens,
    int num_blocks,
    int num_pool_blocks,
    const std::vector<int32_t>& phys_blocks,
    int32_t snap_pos,
    const std::vector<HiCacheKvBlockPlane>& planes,
    const std::vector<HiCacheBlobSlice>& snap_slices,
    SsdKvPayload& out_payload)
{
    if (num_blocks <= 0 || num_pool_blocks <= 0) return false;
    if (static_cast<int>(phys_blocks.size()) < num_blocks) return false;
    const uint64_t expected_tokens = static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(kKvBlockSize);
    if (tokens.size() < expected_tokens) return false;
    if (static_cast<uint64_t>(snap_pos) != expected_tokens) return false;
    for (int b = 0; b < num_blocks; ++b) {
        if (phys_blocks[b] < 0 || phys_blocks[b] >= num_pool_blocks) return false;
    }

    const size_t num_layers = (hdr_template.num_global_visits > 0)
        ? static_cast<size_t>(hdr_template.num_global_visits)
        : 1u;
    if (planes.empty() || (planes.size() % num_layers) != 0) return false;
    const size_t planes_per_layer = planes.size() / num_layers;

    for (const auto& pl : planes) {
        if (pl.block_bytes > 0 && !pl.src) return false;
    }
    for (const auto& sl : snap_slices) {
        if (sl.bytes > 0 && !sl.src) return false;
    }

    uint64_t g_bytes = 0;
    uint64_t l_bytes = 0;
    if (!hicache_compute_planes_bytes(planes, num_blocks, g_bytes) ||
        !hicache_compute_snapshot_bytes(snap_slices, l_bytes)) {
        return false;
    }
    if (g_bytes > std::numeric_limits<size_t>::max() ||
        l_bytes > std::numeric_limits<size_t>::max()) {
        return false;
    }

    out_payload = SsdKvPayload{};
    out_payload.hdr = hdr_template;
    out_payload.hdr.num_blocks = static_cast<uint32_t>(num_blocks);
    out_payload.tokens.assign(tokens.begin(), tokens.begin() + static_cast<size_t>(expected_tokens));

    out_payload.global_kv_raw.resize(static_cast<size_t>(g_bytes));
    size_t g_off = 0;
    for (size_t layer = 0; layer < num_layers; ++layer) {
        for (int b = 0; b < num_blocks; ++b) {
            const size_t phys = static_cast<size_t>(phys_blocks[b]);
            for (size_t p = 0; p < planes_per_layer; ++p) {
                const auto& pl = planes[layer * planes_per_layer + p];
                if (pl.block_bytes > 0) {
                    std::memcpy(out_payload.global_kv_raw.data() + g_off,
                                pl.src + phys * pl.block_bytes,
                                pl.block_bytes);
                    g_off += pl.block_bytes;
                }
            }
        }
    }

    out_payload.local_snap_raw.resize(static_cast<size_t>(l_bytes));
    size_t l_off = 0;
    std::memcpy(out_payload.local_snap_raw.data() + l_off, &snap_pos, sizeof(int32_t));
    l_off += sizeof(int32_t);
    for (const auto& sl : snap_slices) {
        if (sl.bytes > 0) {
            std::memcpy(out_payload.local_snap_raw.data() + l_off, sl.src, sl.bytes);
            l_off += sl.bytes;
        }
    }

    return g_off == static_cast<size_t>(g_bytes) && l_off == static_cast<size_t>(l_bytes);
}

inline bool hicache_unpack_kv_blocks_and_snapshot(
    const SsdKvPayload& payload,
    int num_pool_blocks,
    const std::vector<int32_t>& phys_blocks,
    const std::vector<HiCacheKvBlockPlane>& planes,
    const std::vector<HiCacheBlobSlice>& snap_slices,
    int32_t* out_snap_pos = nullptr)
{
    const int num_blocks = static_cast<int>(payload.hdr.num_blocks);
    if (num_blocks <= 0 || num_pool_blocks <= 0) return false;
    if (static_cast<int>(phys_blocks.size()) < num_blocks) return false;
    for (int b = 0; b < num_blocks; ++b) {
        if (phys_blocks[b] < 0 || phys_blocks[b] >= num_pool_blocks) return false;
    }

    const size_t num_layers = (payload.hdr.num_global_visits > 0)
        ? static_cast<size_t>(payload.hdr.num_global_visits)
        : 1u;
    if (planes.empty() || (planes.size() % num_layers) != 0) return false;
    const size_t planes_per_layer = planes.size() / num_layers;

    for (const auto& pl : planes) {
        if (pl.block_bytes > 0 && !pl.dst) return false;
    }
    for (const auto& sl : snap_slices) {
        if (sl.bytes > 0 && !sl.dst) return false;
    }

    uint64_t g_bytes = 0;
    uint64_t l_bytes = 0;
    if (!hicache_compute_planes_bytes(planes, num_blocks, g_bytes) ||
        !hicache_compute_snapshot_bytes(snap_slices, l_bytes)) {
        return false;
    }
    const uint64_t expected_tokens = static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(kKvBlockSize);
    if (payload.global_kv_raw.size() != g_bytes ||
        payload.local_snap_raw.size() != l_bytes ||
        payload.tokens.size() != expected_tokens) {
        return false;
    }

    int32_t sn_pos = 0;
    std::memcpy(&sn_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    if (sn_pos < 0 || static_cast<uint64_t>(sn_pos) != expected_tokens) return false;

    size_t g_off = 0;
    for (size_t layer = 0; layer < num_layers; ++layer) {
        for (int b = 0; b < num_blocks; ++b) {
            const size_t phys = static_cast<size_t>(phys_blocks[b]);
            for (size_t p = 0; p < planes_per_layer; ++p) {
                const auto& pl = planes[layer * planes_per_layer + p];
                if (pl.block_bytes > 0) {
                    std::memcpy(pl.dst + phys * pl.block_bytes,
                                payload.global_kv_raw.data() + g_off,
                                pl.block_bytes);
                    g_off += pl.block_bytes;
                }
            }
        }
    }

    size_t l_off = sizeof(int32_t);
    for (const auto& sl : snap_slices) {
        if (sl.bytes > 0) {
            std::memcpy(sl.dst, payload.local_snap_raw.data() + l_off, sl.bytes);
            l_off += sl.bytes;
        }
    }
    if (out_snap_pos) *out_snap_pos = sn_pos;
    return g_off == static_cast<size_t>(g_bytes) && l_off == static_cast<size_t>(l_bytes);
}

}
