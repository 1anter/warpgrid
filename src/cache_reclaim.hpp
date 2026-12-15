#pragma once
#include "json.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include "win32_compat.hpp"
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace ink {

enum class CacheArtifactKind : uint8_t {
    Wgrc = 0,
    Wgcm = 1,
};

inline const char* cache_artifact_kind_str(CacheArtifactKind k) noexcept {
    return (k == CacheArtifactKind::Wgrc) ? "wgrc" : "wgcm";
}

inline bool parse_cache_artifact_kind(const std::string& s, CacheArtifactKind& out) noexcept {
    if (s == "wgrc") {
        out = CacheArtifactKind::Wgrc;
        return true;
    }
    if (s == "wgcm") {
        out = CacheArtifactKind::Wgcm;
        return true;
    }
    return false;
}

inline constexpr const char* kCacheManifestFilename = ".wg_cache_manifest.json";
inline constexpr const char* kCacheManifestLockFilename = ".wg_cache_manifest.lock";
inline constexpr uint64_t kCacheDefaultSafetyMarginBytes = 2ull * 1024ull * 1024ull * 1024ull;

struct CacheRetentionConfig {
    double rank_cache_max_gb = 0.0;
    double moe_nvme_max_gb = 0.0;
    int keep_latest = 1;
    bool prune_caches = false;
    uint64_t safety_margin_bytes = kCacheDefaultSafetyMarginBytes;

    uint64_t max_bytes_for(CacheArtifactKind kind) const noexcept {
        double gb = (kind == CacheArtifactKind::Wgrc) ? rank_cache_max_gb : moe_nvme_max_gb;
        if (!(gb > 0.0) || !std::isfinite(gb)) return 0ull;
        double bytes = gb * 1024.0 * 1024.0 * 1024.0;
        if (bytes >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
            return std::numeric_limits<uint64_t>::max();
        }
        return static_cast<uint64_t>(bytes);
    }
};

inline int parse_cache_retention_cli_flag(int argc, const char* const* argv, int& i,
                                          CacheRetentionConfig& cfg, std::string& err) {
    if (i < 0 || i >= argc || !argv[i]) return 0;
    std::string a(argv[i]);
    auto parse_nonneg_double = [&](const char* flag_name, double& target) -> int {
        if (i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '\0') {
            err = std::string(flag_name) + " requires a non-negative number in GiB";
            return -1;
        }
        const char* val = argv[++i];
        char* endp = nullptr;
        errno = 0;
        double v = std::strtod(val, &endp);
        if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(v) || v < 0.0) {
            err = std::string("invalid ") + flag_name + " '" + val + "' (expected non-negative finite number)";
            return -1;
        }
        target = v;
        return 1;
    };
    if (a == "--rank-cache-max-gb") {
        return parse_nonneg_double("--rank-cache-max-gb", cfg.rank_cache_max_gb);
    }
    if (a == "--moe-nvme-max-gb") {
        return parse_nonneg_double("--moe-nvme-max-gb", cfg.moe_nvme_max_gb);
    }
    if (a == "--cache-keep-latest") {
        if (i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '\0') {
            err = "--cache-keep-latest requires an integer >= 1";
            return -1;
        }
        const char* val = argv[++i];
        char* endp = nullptr;
        errno = 0;
        long v = std::strtol(val, &endp, 10);
        if (errno != 0 || !endp || *endp != '\0' || v < 1 || v > 10000) {
            err = std::string("invalid --cache-keep-latest '") + val + "' (expected integer in [1, 10000])";
            return -1;
        }
        cfg.keep_latest = static_cast<int>(v);
        return 1;
    }
    if (a == "--prune-caches") {
        cfg.prune_caches = true;
        return 1;
    }
    return 0;
}

struct CacheArtifactEntry {
    CacheArtifactKind kind = CacheArtifactKind::Wgrc;
    std::string filename;
    uint32_t tp_rank = 0;
    std::string fingerprint;
    std::string model;
    uint64_t size_bytes = 0;
    int64_t mtime_sec = 0;
    int64_t last_used_sec = 0;
    bool active = false;
};

struct CacheReclaimResult {
    uint64_t files_removed = 0;
    uint64_t bytes_reclaimed = 0;
    uint64_t tmps_removed = 0;
    uint64_t active_evicted = 0;
    std::vector<std::string> removed_files;
    std::string reason;
    int64_t timestamp_sec = 0;
    bool space_satisfied = true;
};

struct CacheDirUsage {
    uint64_t wgrc_files = 0;
    uint64_t wgrc_bytes = 0;
    uint64_t wgcm_files = 0;
    uint64_t wgcm_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t disk_free_bytes = 0;
};

struct CacheStorageMetrics {
    bool available = false;
    std::string rank_cache_dir;
    std::string moe_nvme_dir;
    uint64_t wgrc_files = 0;
    uint64_t wgrc_bytes = 0;
    uint64_t wgcm_files = 0;
    uint64_t wgcm_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t disk_free_bytes = 0;
    uint64_t last_reclaim_files = 0;
    uint64_t last_reclaim_bytes = 0;
    uint64_t last_reclaim_tmps = 0;
    std::string last_reclaim_reason;
    int64_t last_reclaim_ts_sec = 0;
    uint64_t total_reclaimed_files = 0;
    uint64_t total_reclaimed_bytes = 0;
};

using DiskFreeFn = std::function<bool(const std::string& dir, uint64_t& out_free_bytes)>;

namespace cache_reclaim_detail {

inline bool is_hex16(const std::string& s) noexcept {
    if (s.size() != 16u) return false;
    for (char c : s) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline bool parse_uint32_exact(const std::string& s, uint32_t& out) noexcept {
    if (s.empty() || s.size() > 10u) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        v = v * 10ull + static_cast<uint64_t>(c - '0');
        if (v > std::numeric_limits<uint32_t>::max()) return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

inline int current_pid() noexcept {
#ifdef _WIN32
    return ::_getpid();
#else
    return static_cast<int>(::getpid());
#endif
}

inline bool is_pid_alive(int pid) noexcept {
    if (pid <= 0) return false;
    if (pid == current_pid()) return true;
#ifdef _WIN32
    return false;
#else
    if (::kill(static_cast<pid_t>(pid), 0) == 0) return true;
    return errno == EPERM;
#endif
}

inline int64_t wall_now_sec() noexcept {
    return static_cast<int64_t>(std::time(nullptr));
}

inline std::string canonical_dir_key(const std::string& dir) {
    if (dir.empty()) return {};
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p = fs::weakly_canonical(fs::path(dir), ec);
    if (ec || p.empty()) {
        p = fs::path(dir).lexically_normal();
    }
    return p.string();
}

inline bool is_tmp_file_locked(const std::filesystem::path& p) noexcept {
#ifdef _WIN32
    (void)p;
    return false;
#else
    int fd = ::open(p.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    bool locked = false;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno == EWOULDBLOCK || errno == EAGAIN) locked = true;
    } else {
        (void)::flock(fd, LOCK_UN);
    }
    ::close(fd);
    return locked;
#endif
}

inline bool validate_no_traversal(const std::filesystem::path& p, std::filesystem::path& out) noexcept {
    namespace fs = std::filesystem;
    if (p.empty()) return false;
    const std::string raw = p.string();
    if (raw.find('\0') != std::string::npos) return false;
    for (const auto& part : p) {
        if (part == "..") return false;
    }
    std::error_code ec;
    fs::path norm = fs::weakly_canonical(p, ec);
    if (ec || norm.empty()) {
        norm = p.lexically_normal();
    }
    for (const auto& part : norm) {
        if (part == "..") return false;
    }
    out = norm;
    return true;
}

class ManifestDirLock {
    std::unique_lock<std::mutex> mem_lk_;
    int fd_ = -1;

    static std::mutex& global_mutex() {
        static std::mutex m;
        return m;
    }

public:
    explicit ManifestDirLock(const std::string& dir) : mem_lk_(global_mutex()) {
        if (dir.empty()) return;
        namespace fs = std::filesystem;
        fs::path safe_dir;
        if (!validate_no_traversal(fs::path(dir), safe_dir)) return;
        std::error_code ec;
        fs::create_directories(safe_dir, ec);
#ifndef _WIN32
        fs::path lp = safe_dir / kCacheManifestLockFilename;
        if (lp.parent_path() != safe_dir) return;
        fd_ = ::open(lp.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0644);
        if (fd_ >= 0) {
            while (::flock(fd_, LOCK_EX) != 0 && errno == EINTR) {}
        }
#endif
    }

    ~ManifestDirLock() {
#ifndef _WIN32
        if (fd_ >= 0) {
            (void)::flock(fd_, LOCK_UN);
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    ManifestDirLock(const ManifestDirLock&) = delete;
    ManifestDirLock& operator=(const ManifestDirLock&) = delete;
};

inline bool stat_regular_no_follow(const std::filesystem::path& p, uint64_t& out_size, int64_t& out_mtime) noexcept {
#ifdef _WIN32
    std::error_code ec;
    auto st = std::filesystem::symlink_status(p, ec);
    if (ec || std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st)) return false;
    struct _stat64 s{};
    if (::_wstat64(p.c_str(), &s) != 0) return false;
    out_size = static_cast<uint64_t>(s.st_size);
    out_mtime = static_cast<int64_t>(s.st_mtime);
    return true;
#else
    struct stat s{};
    if (::lstat(p.c_str(), &s) != 0) return false;
    if (!S_ISREG(s.st_mode)) return false;
    out_size = static_cast<uint64_t>(s.st_size);
    out_mtime = static_cast<int64_t>(s.st_mtime);
    return true;
#endif
}

inline bool atomic_write_text_file(const std::filesystem::path& dst, const std::string& content, std::string& err) {
    namespace fs = std::filesystem;
    fs::path safe_dst;
    if (!validate_no_traversal(dst, safe_dst)) {
        err = "invalid manifest path";
        return false;
    }
    std::error_code ec;
    if (safe_dst.has_parent_path()) {
        fs::create_directories(safe_dst.parent_path(), ec);
        if (ec) {
            err = "create_directories failed: " + ec.message();
            return false;
        }
    }
    static std::atomic<uint64_t> s_seq{0};
    uint64_t seq = s_seq.fetch_add(1ull, std::memory_order_relaxed);
    fs::path tmp = safe_dst.string() + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(seq);

#ifdef _WIN32
    int fd = ::_open(tmp.string().c_str(), _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
    int fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0644);
#endif
    if (fd < 0) {
        err = std::string("open manifest tmp failed: ") + std::strerror(errno);
        return false;
    }

    size_t written = 0;
    while (written < content.size()) {
#ifdef _WIN32
        unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(content.size() - written, 1u << 30));
        int w = ::_write(fd, content.data() + written, chunk);
#else
        ssize_t w = ::write(fd, content.data() + written, content.size() - written);
#endif
        if (w <= 0) {
#ifndef _WIN32
            if (w < 0 && errno == EINTR) continue;
#endif
            err = std::string("write manifest tmp failed: ") + (w < 0 ? std::strerror(errno) : "0 bytes");
#ifdef _WIN32
            ::_close(fd);
#else
            ::close(fd);
#endif
            fs::remove(tmp, ec);
            return false;
        }
        written += static_cast<size_t>(w);
    }

#ifdef _WIN32
    bool synced = (::_commit(fd) == 0);
    ::_close(fd);
#else
    bool synced = (::fsync(fd) == 0);
    ::close(fd);
#endif
    if (!synced) {
        err = std::string("fsync manifest tmp failed: ") + std::strerror(errno);
        fs::remove(tmp, ec);
        return false;
    }

#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(), safe_dst.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        err = "MoveFileExW failed for manifest";
        fs::remove(tmp, ec);
        return false;
    }
#else
    fs::rename(tmp, safe_dst, ec);
    if (ec) {
        err = "rename manifest failed: " + ec.message();
        fs::remove(tmp, ec);
        return false;
    }
#endif
    return true;
}

}

inline bool query_disk_free_bytes(const std::string& dir, uint64_t& out_free_bytes) {
    out_free_bytes = 0ull;
    if (dir.empty()) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path cur(dir);
    while (!cur.empty() && !fs::exists(cur, ec)) {
        fs::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    if (cur.empty()) cur = fs::path(".");
#ifdef _WIN32
    auto sp = fs::space(cur, ec);
    if (ec) return false;
    out_free_bytes = static_cast<uint64_t>(sp.available);
    return true;
#else
    struct statvfs st{};
    if (::statvfs(cur.c_str(), &st) != 0) return false;
    uint64_t bsize = (st.f_frsize > 0) ? static_cast<uint64_t>(st.f_frsize) : static_cast<uint64_t>(st.f_bsize);
    uint64_t avail = static_cast<uint64_t>(st.f_bavail);
    if (bsize > 0 && avail > std::numeric_limits<uint64_t>::max() / bsize) {
        out_free_bytes = std::numeric_limits<uint64_t>::max();
    } else {
        out_free_bytes = avail * bsize;
    }
    return true;
#endif
}

inline bool parse_cache_artifact_filename(const std::string& filename,
                                          CacheArtifactKind& out_kind,
                                          uint32_t& out_rank,
                                          std::string& out_fp) {
    constexpr const char* kWgrcPrefix = "rank";
    constexpr const char* kWgrcSuffix = ".wgrc";
    constexpr const char* kWgcmPrefix = "cold_moe_rank";
    constexpr const char* kWgcmSuffix = ".wgcm";

    auto try_parse = [&](const char* prefix, const char* suffix, CacheArtifactKind kind) -> bool {
        const size_t plen = std::strlen(prefix);
        const size_t slen = std::strlen(suffix);
        if (filename.size() <= plen + slen + 17u) return false;
        if (filename.compare(0, plen, prefix) != 0) return false;
        if (filename.compare(filename.size() - slen, slen, suffix) != 0) return false;
        size_t us = filename.find('_', plen);
        if (us == std::string::npos || us <= plen) return false;
        std::string rank_str = filename.substr(plen, us - plen);
        std::string fp_str = filename.substr(us + 1, filename.size() - slen - (us + 1));
        uint32_t rank = 0;
        if (!cache_reclaim_detail::parse_uint32_exact(rank_str, rank)) return false;
        if (!cache_reclaim_detail::is_hex16(fp_str)) return false;
        out_kind = kind;
        out_rank = rank;
        out_fp = cache_reclaim_detail::to_lower_ascii(std::move(fp_str));
        return true;
    };

    return try_parse(kWgrcPrefix, kWgrcSuffix, CacheArtifactKind::Wgrc) ||
           try_parse(kWgcmPrefix, kWgcmSuffix, CacheArtifactKind::Wgcm);
}

inline bool parse_orphan_tmp_filename(const std::string& filename, int& out_rank, int& out_pid) {
    out_rank = -1;
    out_pid = -1;
    const std::string manifest_prefix = std::string(kCacheManifestFilename) + ".tmp.";
    auto extract_pid = [](const std::string& rest) -> int {
        size_t dot = rest.find('.');
        std::string first = (dot == std::string::npos) ? rest : rest.substr(0, dot);
        uint32_t pid_u = 0;
        if (!cache_reclaim_detail::parse_uint32_exact(first, pid_u)) return -1;
        if (pid_u == 0u || pid_u > static_cast<uint32_t>(std::numeric_limits<int>::max())) return -1;
        return static_cast<int>(pid_u);
    };

    if (filename.size() > manifest_prefix.size() &&
        filename.compare(0, manifest_prefix.size(), manifest_prefix) == 0) {
        out_rank = -1;
        out_pid = extract_pid(filename.substr(manifest_prefix.size()));
        return true;
    }

    size_t pos = filename.find(".tmp.");
    if (pos == std::string::npos || pos + 5u >= filename.size()) return false;
    std::string base = filename.substr(0, pos);
    std::string rest = filename.substr(pos + 5u);
    CacheArtifactKind kind{};
    uint32_t rank = 0;
    std::string fp;
    if (!parse_cache_artifact_filename(base, kind, rank, fp)) return false;
    out_rank = static_cast<int>(rank);
    out_pid = extract_pid(rest);
    return true;
}

inline std::string cache_artifact_filename(CacheArtifactKind kind, uint32_t tp_rank, const std::string& fp) {
    std::string lfp = cache_reclaim_detail::to_lower_ascii(fp);
    if (kind == CacheArtifactKind::Wgrc) {
        return "rank" + std::to_string(tp_rank) + "_" + lfp + ".wgrc";
    }
    return "cold_moe_rank" + std::to_string(tp_rank) + "_" + lfp + ".wgcm";
}

inline void log_cache_reclaim_result(const char* stage, const std::string& dir, const CacheReclaimResult& r) {
    double gib = static_cast<double>(r.bytes_reclaimed) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr,
                 "[warpgrid-cache-gc] %s dir=%s reclaimed=%.3f GiB (files=%llu, tmps=%llu, active_evicted=%llu, reason=%s)\n",
                 stage ? stage : "gc",
                 dir.c_str(),
                 gib,
                 static_cast<unsigned long long>(r.files_removed),
                 static_cast<unsigned long long>(r.tmps_removed),
                 static_cast<unsigned long long>(r.active_evicted),
                 r.reason.empty() ? "none" : r.reason.c_str());
}

class CacheReclaimer {
    CacheRetentionConfig cfg_{};
    DiskFreeFn disk_free_fn_;
    CacheReclaimResult last_reclaim_{};
    uint64_t total_reclaimed_files_ = 0;
    uint64_t total_reclaimed_bytes_ = 0;

    bool get_free_bytes(const std::string& dir, uint64_t& out_free) const {
        if (disk_free_fn_) return disk_free_fn_(dir, out_free);
        return query_disk_free_bytes(dir, out_free);
    }

    void record_reclaim(const CacheReclaimResult& r) {
        total_reclaimed_files_ += r.files_removed;
        total_reclaimed_bytes_ += r.bytes_reclaimed;
        if (r.files_removed > 0 || r.tmps_removed > 0 || r.bytes_reclaimed > 0 || !r.space_satisfied) {
            last_reclaim_ = r;
        }
    }

    std::vector<CacheArtifactEntry> reconcile_entries(const std::string& dir) const {
        std::vector<CacheArtifactEntry> manifest_entries;
        load_manifest(dir, manifest_entries);
        std::unordered_map<std::string, CacheArtifactEntry> by_name;
        for (auto& e : manifest_entries) {
            by_name[e.filename] = std::move(e);
        }

        std::vector<CacheArtifactEntry> live = scan_directory(dir);
        for (auto& e : live) {
            auto it = by_name.find(e.filename);
            if (it != by_name.end()) {
                e.model = it->second.model;
                e.last_used_sec = (it->second.last_used_sec > 0) ? it->second.last_used_sec : e.mtime_sec;
                e.active = it->second.active;
            } else {
                e.last_used_sec = e.mtime_sec;
                e.active = false;
            }
        }
        return live;
    }

    bool remove_regular_file(const std::filesystem::path& p, uint64_t& out_removed_bytes) const {
        out_removed_bytes = 0ull;
        uint64_t sz = 0;
        int64_t mt = 0;
        if (!cache_reclaim_detail::stat_regular_no_follow(p, sz, mt)) return false;
        std::error_code ec;
        if (!std::filesystem::remove(p, ec) || ec) return false;
        out_removed_bytes = sz;
        return true;
    }

    static bool lru_older(const CacheArtifactEntry& a, const CacheArtifactEntry& b) noexcept {
        if (a.last_used_sec != b.last_used_sec) return a.last_used_sec < b.last_used_sec;
        if (a.mtime_sec != b.mtime_sec) return a.mtime_sec < b.mtime_sec;
        return a.filename < b.filename;
    }

    void apply_retention_and_quota(const std::string& dir,
                                   std::vector<CacheArtifactEntry>& entries,
                                   int rank_filter,
                                   CacheReclaimResult& res) const {
        namespace fs = std::filesystem;
        const int keep_n = std::max(1, cfg_.keep_latest);

        std::unordered_set<std::string> doomed;

        for (CacheArtifactKind kind : {CacheArtifactKind::Wgrc, CacheArtifactKind::Wgcm}) {
            std::unordered_map<uint32_t, std::vector<size_t>> by_rank;
            for (size_t i = 0; i < entries.size(); ++i) {
                if (entries[i].kind != kind) continue;
                if (rank_filter >= 0 && static_cast<int>(entries[i].tp_rank) != rank_filter) continue;
                by_rank[entries[i].tp_rank].push_back(i);
            }
            for (auto& kv : by_rank) {
                auto& idxs = kv.second;
                if (static_cast<int>(idxs.size()) <= keep_n) continue;
                std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
                    if (entries[a].active != entries[b].active) return !entries[a].active;
                    return lru_older(entries[a], entries[b]);
                });
                size_t to_drop = idxs.size() - static_cast<size_t>(keep_n);
                for (size_t idx : idxs) {
                    if (to_drop == 0) break;
                    if (entries[idx].active) continue;
                    doomed.insert(entries[idx].filename);
                    --to_drop;
                }
            }
        }

        for (CacheArtifactKind kind : {CacheArtifactKind::Wgrc, CacheArtifactKind::Wgcm}) {
            uint64_t quota = cfg_.max_bytes_for(kind);
            if (quota == 0ull) continue;
            uint64_t cur_bytes = 0ull;
            std::vector<size_t> inactive_idxs;
            for (size_t i = 0; i < entries.size(); ++i) {
                if (entries[i].kind != kind) continue;
                if (doomed.count(entries[i].filename)) continue;
                cur_bytes += entries[i].size_bytes;
                if (!entries[i].active &&
                    (rank_filter < 0 || static_cast<int>(entries[i].tp_rank) == rank_filter)) {
                    inactive_idxs.push_back(i);
                }
            }
            if (cur_bytes <= quota) continue;
            std::sort(inactive_idxs.begin(), inactive_idxs.end(), [&](size_t a, size_t b) {
                return lru_older(entries[a], entries[b]);
            });
            for (size_t idx : inactive_idxs) {
                if (cur_bytes <= quota) break;
                doomed.insert(entries[idx].filename);
                cur_bytes = (cur_bytes >= entries[idx].size_bytes) ? (cur_bytes - entries[idx].size_bytes) : 0ull;
            }
        }

        if (doomed.empty()) return;

        std::vector<CacheArtifactEntry> kept;
        kept.reserve(entries.size());
        for (auto& e : entries) {
            if (doomed.count(e.filename)) {
                uint64_t removed_sz = 0ull;
                if (remove_regular_file(fs::path(dir) / e.filename, removed_sz)) {
                    res.files_removed += 1ull;
                    res.bytes_reclaimed += removed_sz;
                    res.removed_files.push_back(e.filename);
                } else {
                    kept.push_back(std::move(e));
                }
            } else {
                kept.push_back(std::move(e));
            }
        }
        entries = std::move(kept);
    }

public:
    explicit CacheReclaimer(CacheRetentionConfig cfg = {}, DiskFreeFn disk_free_fn = nullptr)
        : cfg_(cfg), disk_free_fn_(std::move(disk_free_fn)) {
        if (cfg_.keep_latest < 1) cfg_.keep_latest = 1;
    }

    const CacheRetentionConfig& config() const noexcept { return cfg_; }
    const CacheReclaimResult& last_reclaim() const noexcept { return last_reclaim_; }
    uint64_t total_reclaimed_files() const noexcept { return total_reclaimed_files_; }
    uint64_t total_reclaimed_bytes() const noexcept { return total_reclaimed_bytes_; }

    std::vector<CacheArtifactEntry> scan_directory(const std::string& dir) const {
        namespace fs = std::filesystem;
        std::vector<CacheArtifactEntry> out;
        if (dir.empty()) return out;
        std::error_code ec;
        if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return out;

        for (const auto& de : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            std::string fname = de.path().filename().string();
            CacheArtifactKind kind{};
            uint32_t rank = 0;
            std::string fp;
            if (!parse_cache_artifact_filename(fname, kind, rank, fp)) continue;
            uint64_t sz = 0;
            int64_t mt = 0;
            if (!cache_reclaim_detail::stat_regular_no_follow(de.path(), sz, mt)) continue;
            CacheArtifactEntry entry;
            entry.kind = kind;
            entry.filename = std::move(fname);
            entry.tp_rank = rank;
            entry.fingerprint = std::move(fp);
            entry.size_bytes = sz;
            entry.mtime_sec = mt;
            entry.last_used_sec = mt;
            out.push_back(std::move(entry));
        }
        std::sort(out.begin(), out.end(), [](const CacheArtifactEntry& a, const CacheArtifactEntry& b) {
            return a.filename < b.filename;
        });
        return out;
    }

    bool load_manifest(const std::string& dir, std::vector<CacheArtifactEntry>& out_entries) const {
        namespace fs = std::filesystem;
        out_entries.clear();
        if (dir.empty()) return false;
        fs::path safe_dir;
        if (!cache_reclaim_detail::validate_no_traversal(fs::path(dir), safe_dir)) return false;
        fs::path mp = safe_dir / kCacheManifestFilename;
        if (mp.parent_path() != safe_dir) return false;
        uint64_t sz = 0;
        int64_t mt = 0;
        if (!cache_reclaim_detail::stat_regular_no_follow(mp, sz, mt)) return false;
        std::ifstream f(mp, std::ios::binary);
        if (!f) return false;
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        try {
            auto root = json::parse(text);
            if (!root.is_object() || !root.contains("entries") || !root["entries"].is_array()) {
                return false;
            }
            for (const auto& item : root["entries"].arr) {
                if (!item.is_object()) continue;
                if (!item.contains("filename") || !item["filename"].is_string()) continue;
                CacheArtifactEntry e;
                e.filename = item["filename"].str;
                CacheArtifactKind parsed_kind{};
                uint32_t parsed_rank = 0;
                std::string parsed_fp;
                if (!parse_cache_artifact_filename(e.filename, parsed_kind, parsed_rank, parsed_fp)) continue;
                e.kind = parsed_kind;
                e.tp_rank = parsed_rank;
                e.fingerprint = parsed_fp;
                if (item.contains("kind") && item["kind"].is_string()) {
                    CacheArtifactKind k{};
                    if (parse_cache_artifact_kind(item["kind"].str, k)) e.kind = k;
                }
                if (item.contains("model") && item["model"].is_string()) e.model = item["model"].str;
                if (item.contains("size_bytes") && item["size_bytes"].is_number()) {
                    e.size_bytes = static_cast<uint64_t>(std::max(0.0, item["size_bytes"].num));
                }
                if (item.contains("mtime_sec") && item["mtime_sec"].is_number()) {
                    e.mtime_sec = static_cast<int64_t>(item["mtime_sec"].num);
                }
                if (item.contains("last_used_sec") && item["last_used_sec"].is_number()) {
                    e.last_used_sec = static_cast<int64_t>(item["last_used_sec"].num);
                }
                if (item.contains("active") && item["active"].is_bool()) {
                    e.active = item["active"].b;
                }
                out_entries.push_back(std::move(e));
            }
            return true;
        } catch (...) {
            out_entries.clear();
            return false;
        }
    }

    bool save_manifest(const std::string& dir,
                       const std::vector<CacheArtifactEntry>& entries,
                       std::string& err) const {
        if (dir.empty()) {
            err = "empty cache directory";
            return false;
        }
        json::Value root;
        root["version"] = json::Value{json::Value::Number, false, 1.0};
        root["updated_sec"] = json::Value{json::Value::Number, false, static_cast<double>(cache_reclaim_detail::wall_now_sec())};
        root["entries"].type = json::Value::Array;
        for (const auto& e : entries) {
            json::Value je;
            je["kind"] = json::Value{json::Value::String, false, 0, cache_artifact_kind_str(e.kind)};
            je["filename"] = json::Value{json::Value::String, false, 0, e.filename};
            je["tp_rank"] = json::Value{json::Value::Number, false, static_cast<double>(e.tp_rank)};
            je["fingerprint"] = json::Value{json::Value::String, false, 0, e.fingerprint};
            je["model"] = json::Value{json::Value::String, false, 0, e.model};
            je["size_bytes"] = json::Value{json::Value::Number, false, static_cast<double>(e.size_bytes)};
            je["mtime_sec"] = json::Value{json::Value::Number, false, static_cast<double>(e.mtime_sec)};
            je["last_used_sec"] = json::Value{json::Value::Number, false, static_cast<double>(e.last_used_sec)};
            je["active"] = json::Value{json::Value::Bool, e.active, 0};
            root["entries"].arr.push_back(std::move(je));
        }
        std::filesystem::path dst = std::filesystem::path(dir) / kCacheManifestFilename;
        return cache_reclaim_detail::atomic_write_text_file(dst, json::dump(root) + "\n", err);
    }

    CacheReclaimResult cleanup_orphan_tmps(const std::string& dir, int rank_filter = -1) {
        namespace fs = std::filesystem;
        CacheReclaimResult res;
        res.reason = "orphan_tmp_cleanup";
        res.timestamp_sec = cache_reclaim_detail::wall_now_sec();
        if (dir.empty()) return res;

        std::error_code ec;
        if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return res;

        std::vector<fs::path> candidates;
        for (const auto& de : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            std::string fname = de.path().filename().string();
            int tmp_rank = -1;
            int tmp_pid = -1;
            if (!parse_orphan_tmp_filename(fname, tmp_rank, tmp_pid)) continue;
            if (tmp_rank >= 0 && rank_filter >= 0 && tmp_rank != rank_filter) continue;
            if (tmp_pid > 0 && cache_reclaim_detail::is_pid_alive(tmp_pid)) continue;
            if (cache_reclaim_detail::is_tmp_file_locked(de.path())) continue;
            candidates.push_back(de.path());
        }
        std::sort(candidates.begin(), candidates.end());
        for (const auto& p : candidates) {
            uint64_t sz = 0ull;
            if (remove_regular_file(p, sz)) {
                res.tmps_removed += 1ull;
                res.bytes_reclaimed += sz;
                res.removed_files.push_back(p.filename().string());
            }
        }
        record_reclaim(res);
        return res;
    }

    CacheReclaimResult startup_gc(const std::string& dir, int rank_filter = -1) {
        CacheReclaimResult tmp_res = cleanup_orphan_tmps(dir, rank_filter);
        CacheReclaimResult res;
        res.reason = "startup_gc";
        res.timestamp_sec = cache_reclaim_detail::wall_now_sec();
        res.tmps_removed = tmp_res.tmps_removed;
        res.removed_files = tmp_res.removed_files;

        if (dir.empty()) return res;

        cache_reclaim_detail::ManifestDirLock dir_lock(dir);
        auto entries = reconcile_entries(dir);
        apply_retention_and_quota(dir, entries, rank_filter, res);

        if (!entries.empty() || res.files_removed > 0) {
            std::string merr;
            save_manifest(dir, entries, merr);
        }

        record_reclaim(res);
        res.bytes_reclaimed += tmp_res.bytes_reclaimed;
        if (res.files_removed > 0 || res.tmps_removed > 0) {
            last_reclaim_ = res;
        }
        return res;
    }

    bool touch_active(const std::string& dir,
                      CacheArtifactKind kind,
                      uint32_t tp_rank,
                      const std::string& fingerprint,
                      const std::string& model,
                      int64_t now_sec = 0) {
        if (dir.empty()) return false;
        const int64_t ts = (now_sec > 0) ? now_sec : cache_reclaim_detail::wall_now_sec();
        const std::string target = cache_artifact_filename(kind, tp_rank, fingerprint);
        cache_reclaim_detail::ManifestDirLock dir_lock(dir);
        auto entries = reconcile_entries(dir);
        bool found = false;
        for (auto& e : entries) {
            if (e.kind == kind && e.tp_rank == tp_rank) {
                if (e.filename == target) {
                    e.active = true;
                    e.last_used_sec = ts;
                    if (!model.empty()) e.model = model;
                    found = true;
                } else {
                    e.active = false;
                }
            }
        }
        if (!found) return false;
        std::string merr;
        return save_manifest(dir, entries, merr);
    }

    CacheReclaimResult prepare_write(const std::string& dir,
                                     CacheArtifactKind kind,
                                     uint32_t tp_rank,
                                     const std::string& target_fingerprint,
                                     uint64_t required_bytes,
                                     std::string& err) {
        namespace fs = std::filesystem;
        CacheReclaimResult res;
        res.reason = "pre_write_space";
        res.timestamp_sec = cache_reclaim_detail::wall_now_sec();
        err.clear();
        if (dir.empty()) return res;

        std::error_code ec;
        fs::create_directories(dir, ec);

        uint64_t free_bytes = 0ull;
        if (!get_free_bytes(dir, free_bytes)) {
            return res;
        }

        uint64_t needed_bytes = required_bytes;
        if (needed_bytes > std::numeric_limits<uint64_t>::max() - cfg_.safety_margin_bytes) {
            needed_bytes = std::numeric_limits<uint64_t>::max();
        } else {
            needed_bytes += cfg_.safety_margin_bytes;
        }
        if (free_bytes >= needed_bytes) {
            return res;
        }

        const std::string target_name = cache_artifact_filename(kind, tp_rank, target_fingerprint);
        cache_reclaim_detail::ManifestDirLock dir_lock(dir);
        auto entries = reconcile_entries(dir);

        auto priority = [&](const CacheArtifactEntry& e) -> int {
            if (!e.active && e.kind == kind && e.tp_rank == tp_rank) return 0;
            if (!e.active && e.kind == kind) return 1;
            if (!e.active) return 2;
            if (e.active && e.kind == kind && e.tp_rank == tp_rank) return 3;
            return 4;
        };

        std::vector<size_t> order;
        order.reserve(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].filename == target_name) continue;
            if (priority(entries[i]) >= 4) continue;
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            int pa = priority(entries[a]);
            int pb = priority(entries[b]);
            if (pa != pb) return pa < pb;
            return lru_older(entries[a], entries[b]);
        });

        std::unordered_set<std::string> removed_set;
        uint64_t effective_free = free_bytes;
        for (size_t idx : order) {
            if (effective_free >= needed_bytes) break;
            const auto& cand = entries[idx];
            uint64_t removed_sz = 0ull;
            if (remove_regular_file(fs::path(dir) / cand.filename, removed_sz)) {
                removed_set.insert(cand.filename);
                res.files_removed += 1ull;
                res.bytes_reclaimed += removed_sz;
                res.removed_files.push_back(cand.filename);
                if (cand.active) {
                    res.active_evicted += 1ull;
                    std::fprintf(stderr,
                                 "[warpgrid-cache-gc] pre-write eviction of active cache file %s (%.3f GiB) to satisfy disk space\n",
                                 cand.filename.c_str(),
                                 static_cast<double>(removed_sz) / (1024.0 * 1024.0 * 1024.0));
                }
                if (disk_free_fn_) {
                    effective_free += removed_sz;
                } else {
                    uint64_t fresh_free = 0ull;
                    if (get_free_bytes(dir, fresh_free)) {
                        effective_free = fresh_free;
                    } else {
                        effective_free += removed_sz;
                    }
                }
            }
        }

        if (!removed_set.empty()) {
            std::vector<CacheArtifactEntry> kept;
            kept.reserve(entries.size());
            for (auto& e : entries) {
                if (!removed_set.count(e.filename)) kept.push_back(std::move(e));
            }
            std::string merr;
            save_manifest(dir, kept, merr);
        }

        if (effective_free < needed_bytes) {
            res.space_satisfied = false;
            double need_gib = static_cast<double>(needed_bytes) / (1024.0 * 1024.0 * 1024.0);
            double free_gib = static_cast<double>(effective_free) / (1024.0 * 1024.0 * 1024.0);
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "insufficient disk space in %s: need %.2f GiB (incl. safety margin), only %.2f GiB free after reclamation",
                          dir.c_str(), need_gib, free_gib);
            err = buf;
        }
        record_reclaim(res);
        return res;
    }

    CacheReclaimResult commit_artifact(const std::string& dir,
                                       CacheArtifactKind kind,
                                       uint32_t tp_rank,
                                       const std::string& fingerprint,
                                       const std::string& model,
                                       int64_t now_sec = 0) {
        CacheReclaimResult res;
        res.reason = "post_commit_retention";
        res.timestamp_sec = (now_sec > 0) ? now_sec : cache_reclaim_detail::wall_now_sec();
        if (dir.empty()) return res;

        const std::string target = cache_artifact_filename(kind, tp_rank, fingerprint);
        cache_reclaim_detail::ManifestDirLock dir_lock(dir);
        auto entries = reconcile_entries(dir);
        for (auto& e : entries) {
            if (e.kind == kind && e.tp_rank == tp_rank) {
                if (e.filename == target) {
                    e.active = true;
                    e.last_used_sec = res.timestamp_sec;
                    if (!model.empty()) e.model = model;
                } else {
                    e.active = false;
                }
            }
        }

        apply_retention_and_quota(dir, entries, static_cast<int>(tp_rank), res);
        std::string merr;
        save_manifest(dir, entries, merr);
        record_reclaim(res);
        return res;
    }

    CacheDirUsage measure_usage(const std::string& dir) const {
        CacheDirUsage u;
        if (dir.empty()) return u;
        auto entries = scan_directory(dir);
        for (const auto& e : entries) {
            if (e.kind == CacheArtifactKind::Wgrc) {
                u.wgrc_files += 1ull;
                u.wgrc_bytes += e.size_bytes;
            } else {
                u.wgcm_files += 1ull;
                u.wgcm_bytes += e.size_bytes;
            }
            u.total_bytes += e.size_bytes;
        }
        get_free_bytes(dir, u.disk_free_bytes);
        return u;
    }

    CacheStorageMetrics collect_metrics(const std::string& rank_cache_dir,
                                        const std::string& moe_nvme_dir) const {
        CacheStorageMetrics m;
        m.rank_cache_dir = rank_cache_dir;
        m.moe_nvme_dir = moe_nvme_dir;
        m.available = !rank_cache_dir.empty() || !moe_nvme_dir.empty();
        if (!m.available) return m;

        const std::string k_rc = cache_reclaim_detail::canonical_dir_key(rank_cache_dir);
        const std::string k_cm = cache_reclaim_detail::canonical_dir_key(moe_nvme_dir);

        bool have_free = false;
        auto accumulate = [&](const std::string& d) {
            if (d.empty()) return;
            CacheDirUsage u = measure_usage(d);
            m.wgrc_files += u.wgrc_files;
            m.wgrc_bytes += u.wgrc_bytes;
            m.wgcm_files += u.wgcm_files;
            m.wgcm_bytes += u.wgcm_bytes;
            m.total_bytes += u.total_bytes;
            if (!have_free) {
                m.disk_free_bytes = u.disk_free_bytes;
                have_free = true;
            } else if (u.disk_free_bytes > 0 && u.disk_free_bytes < m.disk_free_bytes) {
                m.disk_free_bytes = u.disk_free_bytes;
            }
        };

        if (!rank_cache_dir.empty()) accumulate(rank_cache_dir);
        if (!moe_nvme_dir.empty() && k_cm != k_rc) accumulate(moe_nvme_dir);

        m.last_reclaim_files = last_reclaim_.files_removed;
        m.last_reclaim_bytes = last_reclaim_.bytes_reclaimed;
        m.last_reclaim_tmps = last_reclaim_.tmps_removed;
        m.last_reclaim_reason = last_reclaim_.reason;
        m.last_reclaim_ts_sec = last_reclaim_.timestamp_sec;
        m.total_reclaimed_files = total_reclaimed_files_;
        m.total_reclaimed_bytes = total_reclaimed_bytes_;
        return m;
    }
};

}
