#pragma once
#include "async_io.hpp"
#include "expert_offload.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include "win32_compat.hpp"
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ink {

inline constexpr uint32_t kDsColdMoeFileVersion = 1u;
inline constexpr uint64_t kDsColdMoeAlign = 4096ull;
inline constexpr int kDsColdMoeMaxPct = 50;
inline constexpr int kDsColdMoeMaxCacheMb = 1048576;
inline constexpr uint32_t kDsColdMoeMaxDynSlots = 512u;
inline constexpr uint32_t kDsColdMoeCkptStride = 4u;
inline constexpr int kDsColdMoeMaxGraphSegs = 24;
inline constexpr int kDsColdMoeDefaultSegLayers = 8;
inline constexpr uint64_t kDsColdMoeAutoFloorBytes = 4ull * 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kDsColdMoeAutoCapBytes = 2048ull * 1024ull * 1024ull;
inline constexpr uint64_t kDsColdMoeExplicitFloorBytes = 1024ull * 1024ull * 1024ull;

struct DsColdMoeConfig {
    int cold_pct = 0;                 // 0..50 (0 = disabled)
    int cache_mb = -1;
    std::string nvme_dir;             // backing dir (defaults to rank_cache_dir or /tmp/wg-ds-moe-nvme)
    std::string hot_experts_path;     // optional frequency profile input
    std::string export_profile_path;  // optional online hit-counter export path

    bool enabled() const noexcept { return cold_pct > 0; }
};

inline uint64_t ds_cold_moe_dyn_cache_budget_bytes(int cache_mb,
                                                   uint64_t cuda_free_bytes,
                                                   uint64_t os_avail_bytes) noexcept {
    if (cache_mb == 0) return 0ull;
    const uint64_t effective_free = (os_avail_bytes > 0ull)
        ? std::min<uint64_t>(cuda_free_bytes, os_avail_bytes)
        : cuda_free_bytes;
    if (cache_mb < 0) {
        if (effective_free <= kDsColdMoeAutoFloorBytes) return 0ull;
        const uint64_t spare = effective_free - kDsColdMoeAutoFloorBytes;
        return std::min<uint64_t>(spare / 2ull, kDsColdMoeAutoCapBytes);
    }
    if (effective_free <= kDsColdMoeExplicitFloorBytes) return 0ull;
    const uint64_t avail = effective_free - kDsColdMoeExplicitFloorBytes;
    const uint64_t want = static_cast<uint64_t>(cache_mb) << 20;
    return std::min<uint64_t>(avail, want);
}

inline uint32_t ds_cold_moe_checkpoint_count(uint32_t num_layers, uint32_t stride) noexcept {
    if (num_layers == 0u || stride == 0u || num_layers <= stride) return 0u;
    return (num_layers - 1u) / stride;
}

inline uint32_t ds_cold_moe_checkpoint_layer(uint32_t first_miss_layer,
                                             uint32_t stride,
                                             uint32_t num_layers) noexcept {
    if (stride == 0u || num_layers == 0u || first_miss_layer >= num_layers) return 0u;
    return (first_miss_layer / stride) * stride;
}

inline uint32_t ds_cold_moe_safe_checkpoint_layer(uint32_t first_miss_layer,
                                                  uint32_t stride,
                                                  uint32_t num_layers,
                                                  const int* topk_src,
                                                  size_t topk_src_len) noexcept {
    uint32_t ckpt = ds_cold_moe_checkpoint_layer(first_miss_layer, stride, num_layers);
    if (ckpt == 0u || !topk_src || topk_src_len == 0u) return ckpt;
    const size_t lim = std::min<size_t>(static_cast<size_t>(num_layers), topk_src_len);
    while (ckpt > 0u) {
        uint32_t earliest = ckpt;
        for (size_t l = static_cast<size_t>(ckpt); l < lim; ++l) {
            const int src = topk_src[l];
            if (src >= 0 && static_cast<uint32_t>(src) < earliest) {
                earliest = static_cast<uint32_t>(src);
            }
        }
        if (earliest == ckpt) break;
        ckpt = ds_cold_moe_checkpoint_layer(earliest, stride, num_layers);
    }
    return ckpt;
}

struct DsColdMoeGraphSegPlan {
    int n_segs = 0;
    int seg_start[kDsColdMoeMaxGraphSegs] = {};
    int seg_end[kDsColdMoeMaxGraphSegs] = {};
    int engram_idx[kDsColdMoeMaxGraphSegs] = {};
};

inline bool ds_cold_moe_use_segmented_resume(bool cold_moe_active,
                                             bool is_batched,
                                             bool allow_single_slot = false) noexcept {
    return cold_moe_active && (is_batched || allow_single_slot);
}

inline DsColdMoeGraphSegPlan ds_cold_moe_build_graph_segments(
    int num_layers,
    bool cold_moe_active,
    bool engram_overlap,
    const int* ple_layers,
    size_t ple_layers_len,
    int seg_layers = kDsColdMoeDefaultSegLayers) noexcept {
    DsColdMoeGraphSegPlan plan{};
    if (num_layers <= 0) return plan;
    const bool valid_engram = (engram_overlap && ple_layers != nullptr && ple_layers_len >= 2u &&
                               ple_layers[0] > 0 && ple_layers[1] > ple_layers[0] &&
                               ple_layers[1] < num_layers);
    if (!cold_moe_active) {
        if (valid_engram) {
            plan.n_segs = 3;
            plan.seg_start[0] = 0;             plan.seg_end[0] = ple_layers[0]; plan.engram_idx[0] = -1;
            plan.seg_start[1] = ple_layers[0]; plan.seg_end[1] = ple_layers[1]; plan.engram_idx[1] = 0;
            plan.seg_start[2] = ple_layers[1]; plan.seg_end[2] = num_layers;    plan.engram_idx[2] = 1;
        } else {
            plan.n_segs = 1;
            plan.seg_start[0] = 0;             plan.seg_end[0] = num_layers;    plan.engram_idx[0] = -1;
        }
        return plan;
    }
    int splits[kDsColdMoeMaxGraphSegs];
    int n_splits = 0;
    auto push_split = [&](int v) {
        if (v <= 0 || v >= num_layers) return;
        for (int i = 0; i < n_splits; ++i) {
            if (splits[i] == v) return;
        }
        if (n_splits < kDsColdMoeMaxGraphSegs - 1) {
            splits[n_splits++] = v;
        }
    };
    if (valid_engram) {
        push_split(ple_layers[0]);
        push_split(ple_layers[1]);
    }
    int stride = seg_layers > 0 ? seg_layers : kDsColdMoeDefaultSegLayers;
    const int min_stride = std::max(1, (num_layers + kDsColdMoeMaxGraphSegs - 4) / (kDsColdMoeMaxGraphSegs - 3));
    if (stride < min_stride) stride = min_stride;
    for (int l = stride; l < num_layers; l += stride) {
        push_split(l);
    }
    std::sort(splits, splits + n_splits);
    int prev = 0;
    for (int i = 0; i <= n_splits; ++i) {
        int cur = (i < n_splits) ? splits[i] : num_layers;
        if (cur <= prev) continue;
        int s = plan.n_segs++;
        plan.seg_start[s] = prev;
        plan.seg_end[s] = cur;
        plan.engram_idx[s] = -1;
        if (valid_engram) {
            if (prev == ple_layers[0]) plan.engram_idx[s] = 0;
            else if (prev == ple_layers[1]) plan.engram_idx[s] = 1;
        }
        prev = cur;
    }
    return plan;
}

inline int ds_cold_moe_find_segment(const DsColdMoeGraphSegPlan& plan,
                                    uint32_t layer) noexcept {
    for (int s = 0; s < plan.n_segs; ++s) {
        if (layer >= static_cast<uint32_t>(plan.seg_start[s]) &&
            layer < static_cast<uint32_t>(plan.seg_end[s])) {
            return s;
        }
    }
    return -1;
}

struct DsColdMoeSegResumeStats {
    uint64_t replays = 0;
    uint64_t replay_bursts = 0;
    uint64_t segments_resumed = 0;
    uint64_t replay_layers = 0;
};

template <typename LaunchSegFn, typename CheckMissFn, typename ReplaySegFn>
inline DsColdMoeSegResumeStats ds_cold_moe_run_segmented_resume(
    const DsColdMoeGraphSegPlan& plan,
    bool early_abort,
    LaunchSegFn&& launch_seg,
    CheckMissFn&& check_miss,
    ReplaySegFn&& replay_seg,
    int max_resumes = -1) {
    DsColdMoeSegResumeStats st{};
    int s_start = 0;
    int resumes_used = 0;
    while (s_start < plan.n_segs) {
        const int s_end = early_abort ? (s_start + 1) : plan.n_segs;
        for (int s = s_start; s < s_end; ++s) {
            launch_seg(s);
            if (st.replays > 0u) ++st.segments_resumed;
        }
        const uint32_t first_miss = check_miss(s_start, s_end);
        if (first_miss == 0xFFFFFFFFu) {
            s_start = s_end;
            continue;
        }
        int s_miss = ds_cold_moe_find_segment(plan, first_miss);
        if (s_miss < s_start) s_miss = s_start;
        if (s_miss >= s_end) s_miss = s_end - 1;
        if (st.replays == 0u) st.replays = 1u;
        ++st.replay_bursts;
        const bool force_tail = (max_resumes >= 0 && resumes_used >= max_resumes);
        const int s_replay_end = force_tail ? (plan.n_segs - 1) : s_miss;
        const uint32_t replay_l = replay_seg(first_miss, s_replay_end);
        if (plan.seg_end[s_replay_end] > static_cast<int>(replay_l)) {
            st.replay_layers += static_cast<uint64_t>(plan.seg_end[s_replay_end] - static_cast<int>(replay_l));
        }
        if (force_tail || s_replay_end >= plan.n_segs - 1) {
            break;
        }
        ++resumes_used;
        s_start = s_replay_end + 1;
    }
    return st;
}

// Parse a single Cold-MoE CLI flag at argv[i], advancing i if consumed.
// Returns: 1 = matched & valid, 0 = not a Cold-MoE flag, -1 = matched but invalid (err populated).
inline int parse_ds_cold_moe_cli_flag(int argc, const char* const* argv, int& i,
                                      DsColdMoeConfig& cfg, std::string& err) {
    if (i < 0 || i >= argc || !argv[i]) return 0;
    std::string a(argv[i]);
    if (a == "--cold-moe-pct") {
        if (i + 1 >= argc) {
            err = "--cold-moe-pct requires an integer in [0, 50]";
            return -1;
        }
        const char* val = argv[++i];
        char* endp = nullptr;
        errno = 0;
        long v = std::strtol(val, &endp, 10);
        if (errno != 0 || !endp || *endp != '\0' || v < 0 || v > kDsColdMoeMaxPct) {
            err = std::string("invalid --cold-moe-pct '") + val + "' (expected integer in [0, 50])";
            return -1;
        }
        cfg.cold_pct = static_cast<int>(v);
        return 1;
    }
    if (a == "--cold-moe-cache-mb") {
        if (i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '\0') {
            err = "--cold-moe-cache-mb requires 'auto' or a non-negative integer in MiB";
            return -1;
        }
        const char* val = argv[++i];
        if (std::strcmp(val, "auto") == 0) {
            cfg.cache_mb = -1;
            return 1;
        }
        char* endp = nullptr;
        errno = 0;
        long v = std::strtol(val, &endp, 10);
        if (errno != 0 || !endp || *endp != '\0' || v < 0 || v > kDsColdMoeMaxCacheMb) {
            err = std::string("invalid --cold-moe-cache-mb '") + val + "' (expected 'auto' or integer in [0, 1048576])";
            return -1;
        }
        cfg.cache_mb = static_cast<int>(v);
        return 1;
    }
    if (a == "--moe-nvme-dir") {
        if (i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '\0') {
            err = "--moe-nvme-dir requires a non-empty directory path";
            return -1;
        }
        cfg.nvme_dir = argv[++i];
        return 1;
    }
    if (a == "--hot-experts") {
        if (i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '\0') {
            err = "--hot-experts requires a file path";
            return -1;
        }
        cfg.hot_experts_path = argv[++i];
        return 1;
    }
    if (a == "--export-expert-profile") {
        if (i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '\0') {
            err = "--export-expert-profile requires a file path";
            return -1;
        }
        cfg.export_profile_path = argv[++i];
        return 1;
    }
    return 0;
}

inline uint64_t ds_cold_moe_fnv1a(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ull) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t ds_cold_moe_align_up(uint64_t v, uint64_t align = kDsColdMoeAlign) noexcept {
    return (v + align - 1ull) & ~(align - 1ull);
}

inline std::string ds_cold_moe_resolve_dir(const DsColdMoeConfig& cfg, const std::string& rank_cache_dir) {
    if (!cfg.nvme_dir.empty()) return cfg.nvme_dir;
    if (!rank_cache_dir.empty()) return rank_cache_dir;
    return "/tmp/wg-ds-moe-nvme";
}

inline std::string ds_cold_moe_file_path(const std::string& dir, uint32_t tp_rank, uint64_t fp) {
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fp));
    std::string fname = "cold_moe_rank" + std::to_string(tp_rank) + "_" + std::string(hex) + ".wgcm";
    return (std::filesystem::path(dir) / fname).string();
}

inline std::filesystem::path ds_cold_moe_fs_path(const std::string& p) {
    return std::filesystem::path(p);
}

// Parse optional expert routing frequency profile:
// Lines of "layer expert hits" (comments start with '#').
inline bool load_ds_expert_profile(const std::string& path,
                                   int num_layers, int n_experts,
                                   std::vector<uint64_t>& out_counts,
                                   std::string& err) {
    out_counts.assign(static_cast<size_t>(std::max(0, num_layers)) * static_cast<size_t>(std::max(0, n_experts)), 0ull);
    if (path.empty()) return true;
    std::ifstream f(ds_cold_moe_fs_path(path));
    if (!f) {
        err = "failed to open expert profile: " + path;
        return false;
    }
    std::string line;
    size_t line_no = 0;
    while (std::getline(f, line)) {
        ++line_no;
        auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream iss(line);
        int l = -1, e = -1;
        uint64_t cnt = 0;
        if (!(iss >> l)) continue; // blank/comment line
        if (!(iss >> e >> cnt)) {
            err = "malformed expert profile line " + std::to_string(line_no);
            return false;
        }
        if (l < 0 || l >= num_layers || e < 0 || e >= n_experts) {
            err = "out-of-range layer/expert at line " + std::to_string(line_no);
            return false;
        }
        out_counts[static_cast<size_t>(l) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)] += cnt;
    }
    return true;
}

// Atomically create a unique temporary file with exclusive flags (never follows symlinks).
inline bool ds_cold_moe_create_unique_temp(const std::string& base_path,
                                           int& out_fd,
                                           std::string& out_tmp_path,
                                           std::string& err) {
    out_fd = -1;
    out_tmp_path.clear();
#ifdef _WIN32
    static std::atomic<uint64_t> s_seq{0};
    const int pid = ::_getpid();
    for (int attempt = 0; attempt < 64; ++attempt) {
        uint64_t seq = s_seq.fetch_add(1ull, std::memory_order_relaxed);
        std::string cand = base_path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
        std::filesystem::path pcand = ds_cold_moe_fs_path(cand);
        HANDLE h = CreateFileW(pcand.c_str(), GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDWR | _O_BINARY);
            if (fd < 0) {
                CloseHandle(h);
                DeleteFileW(pcand.c_str());
                err = std::string("_open_osfhandle failed for ") + cand + ": " + std::strerror(errno);
                return false;
            }
            out_fd = fd;
            out_tmp_path = std::move(cand);
            return true;
        }
        DWORD le = GetLastError();
        if (le != ERROR_FILE_EXISTS && le != ERROR_ALREADY_EXISTS) {
            err = "CreateFileW failed for " + cand + " (error " + std::to_string(le) + ")";
            return false;
        }
    }
    err = "failed to create unique temp file for " + base_path;
    return false;
#else
    std::string tmpl = base_path + ".tmp." + std::to_string(static_cast<long>(::getpid())) + ".XXXXXX";
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    int fd = ::mkstemp(tmpl_buf.data());
    if (fd < 0) {
        err = std::string("mkstemp failed for ") + base_path + ": " + std::strerror(errno);
        return false;
    }
    (void)::flock(fd, LOCK_EX | LOCK_NB);
    out_fd = fd;
    out_tmp_path = std::string(tmpl_buf.data());
    return true;
#endif
}

inline void ds_cold_moe_close_fd(int& fd) noexcept {
    if (fd >= 0) {
#ifdef _WIN32
        ::_close(fd);
#else
        ::close(fd);
#endif
        fd = -1;
    }
}

// Atomically write per-layer expert routing hit counters.
inline bool save_ds_expert_profile(const std::string& path,
                                   int num_layers, int n_experts,
                                   const std::vector<uint64_t>& counts,
                                   std::string& err) {
    if (path.empty() || num_layers <= 0 || n_experts <= 0) {
        err = "invalid expert profile export arguments";
        return false;
    }
    if (counts.size() < static_cast<size_t>(num_layers) * static_cast<size_t>(n_experts)) {
        err = "expert hit counter buffer too small";
        return false;
    }
    std::error_code ec;
    std::filesystem::path dst = ds_cold_moe_fs_path(path);
    if (dst.has_parent_path()) {
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    int fd = -1;
    std::string tmp_path;
    if (!ds_cold_moe_create_unique_temp(path, fd, tmp_path, err)) {
        return false;
    }
    std::ostringstream oss;
    oss << "# warpgrid-ds-expert-profile v1\n";
    oss << "# layer expert hits\n";
    for (int l = 0; l < num_layers; ++l) {
        for (int e = 0; e < n_experts; ++e) {
            uint64_t c = counts[static_cast<size_t>(l) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)];
            if (c > 0ull) oss << l << ' ' << e << ' ' << c << '\n';
        }
    }
    const std::string data = oss.str();
    size_t written = 0;
    while (written < data.size()) {
#ifdef _WIN32
        unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(data.size() - written, 1u << 30));
        int w = ::_write(fd, data.data() + written, chunk);
#else
        ssize_t w = ::write(fd, data.data() + written, data.size() - written);
#endif
        if (w <= 0) {
#ifndef _WIN32
            if (w < 0 && errno == EINTR) continue;
#endif
            err = std::string("write failed for ") + tmp_path + ": " + (w < 0 ? std::strerror(errno) : "wrote 0 bytes");
            ds_cold_moe_close_fd(fd);
            std::filesystem::remove(ds_cold_moe_fs_path(tmp_path), ec);
            return false;
        }
        written += static_cast<size_t>(w);
    }
#ifdef _WIN32
    if (::_commit(fd) != 0) {
        err = std::string("_commit failed for ") + tmp_path + ": " + std::strerror(errno);
        ds_cold_moe_close_fd(fd);
        std::filesystem::remove(ds_cold_moe_fs_path(tmp_path), ec);
        return false;
    }
#else
    if (::fsync(fd) != 0) {
        err = std::string("fsync failed for ") + tmp_path + ": " + std::strerror(errno);
        ds_cold_moe_close_fd(fd);
        std::filesystem::remove(ds_cold_moe_fs_path(tmp_path), ec);
        return false;
    }
#endif
    ds_cold_moe_close_fd(fd);
    std::filesystem::rename(ds_cold_moe_fs_path(tmp_path), dst, ec);
    if (ec) {
        err = "failed renaming profile file: " + ec.message();
        std::filesystem::remove(ds_cold_moe_fs_path(tmp_path), ec);
        return false;
    }
    return true;
}

struct DsColdMoeLayerPlan {
    int layer = 0;
    uint32_t n_experts = 0;
    uint32_t n_hot = 0;
    uint32_t n_cold = 0;
    bool parity_split = false;

    // Indexed by original expert ID [0..n_experts-1]:
    // - Non-parity: hot -> [0..n_hot-1], cold -> -1.
    // - Parity: even hot k -> 2*k, odd hot k -> 2*k+1, cold -> -1.
    std::vector<int32_t> expert_to_hot;
    // Indexed by original expert ID [0..n_experts-1]: cold -> [0..n_cold-1], hot -> -1.
    std::vector<int32_t> expert_to_cold;

    // Non-parity: hot_orig[0..n_hot-1] = original expert IDs in hot pool order.
    std::vector<uint32_t> hot_orig;
    // Parity: hot_even_orig[0..n_hot/2-1], hot_odd_orig[0..n_hot/2-1] = original expert IDs.
    std::vector<uint32_t> hot_even_orig;
    std::vector<uint32_t> hot_odd_orig;
    // Cold experts in backing-file order: cold_orig[0..n_cold-1].
    std::vector<uint32_t> cold_orig;
};

struct DsColdMoePlan {
    int num_layers = 0;
    uint32_t n_experts = 0;
    int cold_pct = 0;
    bool parity_split = false;
    uint64_t fingerprint = 0;
    std::vector<DsColdMoeLayerPlan> layers;

    bool active() const noexcept { return cold_pct > 0 && !layers.empty(); }

    static DsColdMoePlan build(int num_layers, uint32_t n_experts, int cold_pct,
                               bool parity_split,
                               const std::vector<uint64_t>* profile_counts = nullptr) {
        DsColdMoePlan plan;
        plan.num_layers = num_layers;
        plan.n_experts = n_experts;
        plan.cold_pct = std::clamp(cold_pct, 0, kDsColdMoeMaxPct);
        plan.parity_split = parity_split && ((n_experts & 1u) == 0u);
        if (plan.cold_pct <= 0 || num_layers <= 0 || n_experts < 2u) {
            plan.cold_pct = 0;
            return plan;
        }

        plan.layers.resize(static_cast<size_t>(num_layers));
        uint64_t fp = 14695981039346656037ull;
        auto mix_u32 = [&](uint32_t v) { fp = ds_cold_moe_fnv1a(&v, sizeof(v), fp); };
        mix_u32(static_cast<uint32_t>(num_layers));
        mix_u32(n_experts);
        mix_u32(static_cast<uint32_t>(plan.cold_pct));
        mix_u32(plan.parity_split ? 1u : 0u);

        auto get_hits = [&](int l, uint32_t e) -> uint64_t {
            if (!profile_counts) return 0ull;
            size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_experts) + static_cast<size_t>(e);
            return (idx < profile_counts->size()) ? (*profile_counts)[idx] : 0ull;
        };

        for (int l = 0; l < num_layers; ++l) {
            auto& lp = plan.layers[static_cast<size_t>(l)];
            lp.layer = l;
            lp.n_experts = n_experts;
            lp.parity_split = plan.parity_split;
            lp.expert_to_hot.assign(n_experts, -1);
            lp.expert_to_cold.assign(n_experts, -1);

            if (plan.parity_split) {
                const uint32_t half_e = n_experts >> 1;
                uint32_t n_cold_half = (half_e * static_cast<uint32_t>(plan.cold_pct)) / 100u;
                if (n_cold_half >= half_e) n_cold_half = half_e - 1u;
                const uint32_t n_hot_half = half_e - n_cold_half;
                lp.n_hot = n_hot_half * 2u;
                lp.n_cold = n_cold_half * 2u;

                std::vector<uint32_t> evens(half_e), odds(half_e);
                for (uint32_t i = 0; i < half_e; ++i) {
                    evens[i] = 2u * i;
                    odds[i] = 2u * i + 1u;
                }
                auto cmp = [&](uint32_t a, uint32_t b) {
                    uint64_t ha = get_hits(l, a);
                    uint64_t hb = get_hits(l, b);
                    if (ha != hb) return ha > hb;
                    return a < b;
                };
                std::stable_sort(evens.begin(), evens.end(), cmp);
                std::stable_sort(odds.begin(), odds.end(), cmp);

                lp.hot_even_orig.assign(evens.begin(), evens.begin() + n_hot_half);
                lp.hot_odd_orig.assign(odds.begin(), odds.begin() + n_hot_half);
                // Keep hot pools sorted by original expert ID for cache locality.
                std::sort(lp.hot_even_orig.begin(), lp.hot_even_orig.end());
                std::sort(lp.hot_odd_orig.begin(), lp.hot_odd_orig.end());

                for (uint32_t k = 0; k < n_hot_half; ++k) {
                    lp.expert_to_hot[lp.hot_even_orig[k]] = static_cast<int32_t>(2u * k);
                    lp.expert_to_hot[lp.hot_odd_orig[k]] = static_cast<int32_t>(2u * k + 1u);
                }

                lp.cold_orig.reserve(lp.n_cold);
                for (uint32_t i = n_hot_half; i < half_e; ++i) lp.cold_orig.push_back(evens[i]);
                for (uint32_t i = n_hot_half; i < half_e; ++i) lp.cold_orig.push_back(odds[i]);
                std::sort(lp.cold_orig.begin(), lp.cold_orig.end());
                for (uint32_t c = 0; c < lp.n_cold; ++c) {
                    lp.expert_to_cold[lp.cold_orig[c]] = static_cast<int32_t>(c);
                }
            } else {
                uint32_t n_cold = (n_experts * static_cast<uint32_t>(plan.cold_pct)) / 100u;
                if (n_cold >= n_experts) n_cold = n_experts - 1u;
                const uint32_t n_hot = n_experts - n_cold;
                lp.n_hot = n_hot;
                lp.n_cold = n_cold;

                std::vector<uint32_t> order(n_experts);
                std::iota(order.begin(), order.end(), 0u);
                std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                    uint64_t ha = get_hits(l, a);
                    uint64_t hb = get_hits(l, b);
                    if (ha != hb) return ha > hb;
                    return a < b;
                });

                lp.hot_orig.assign(order.begin(), order.begin() + n_hot);
                std::sort(lp.hot_orig.begin(), lp.hot_orig.end());
                for (uint32_t k = 0; k < n_hot; ++k) {
                    lp.expert_to_hot[lp.hot_orig[k]] = static_cast<int32_t>(k);
                }

                lp.cold_orig.assign(order.begin() + n_hot, order.end());
                std::sort(lp.cold_orig.begin(), lp.cold_orig.end());
                for (uint32_t c = 0; c < n_cold; ++c) {
                    lp.expert_to_cold[lp.cold_orig[c]] = static_cast<int32_t>(c);
                }
            }

            fp = ds_cold_moe_fnv1a(lp.expert_to_hot.data(), lp.expert_to_hot.size() * sizeof(int32_t), fp);
        }

        plan.fingerprint = fp;
        return plan;
    }
};

struct DsColdMoeFileHeader {
    char magic[8] = {'W', 'G', 'C', 'M', 'O', 'E', '0', '1'};
    uint32_t version = kDsColdMoeFileVersion;
    uint32_t tp_size = 1;
    uint32_t tp_rank = 0;
    uint32_t num_layers = 0;
    uint32_t n_experts = 0;
    uint32_t cold_pct = 0;
    uint32_t parity_split = 0;
    uint32_t reserved0 = 0;
    uint64_t plan_fingerprint = 0;
    uint64_t model_fingerprint = 0;
    uint64_t num_records = 0;
    uint64_t index_offset = 0;
    uint64_t payload_offset = 0;
    uint64_t file_size = 0;
    uint64_t index_checksum = 0;
    uint64_t header_checksum = 0;
};

struct DsColdMoeRecord {
    uint32_t layer = 0;
    uint32_t orig_expert_id = 0;
    uint32_t is_odd = 0;
    uint32_t gate_bits = 0;
    uint32_t up_bits = 0;
    uint32_t down_bits = 0;
    uint32_t gate_rows = 0;
    uint32_t gate_cols = 0;
    uint32_t down_rows = 0;
    uint32_t down_cols = 0;
    uint32_t gate_t_bytes = 0;
    uint32_t up_t_bytes = 0;
    uint32_t down_t_bytes = 0;
    uint32_t suh_gate_bytes = 0;
    uint32_t svh_gate_bytes = 0;
    uint32_t suh_up_bytes = 0;
    uint32_t svh_up_bytes = 0;
    uint32_t suh_down_bytes = 0;
    uint32_t svh_down_bytes = 0;
    uint32_t reserved0 = 0;
    uint64_t file_offset = 0;
    uint64_t total_bytes = 0;
    uint64_t payload_checksum = 0;

    uint64_t expected_total_bytes() const noexcept {
        return static_cast<uint64_t>(gate_t_bytes) + suh_gate_bytes + svh_gate_bytes +
               up_t_bytes + suh_up_bytes + svh_up_bytes +
               down_t_bytes + suh_down_bytes + svh_down_bytes;
    }
};

inline uint64_t ds_cold_moe_header_checksum(const DsColdMoeFileHeader& hdr) noexcept {
    DsColdMoeFileHeader copy = hdr;
    copy.header_checksum = 0ull;
    return ds_cold_moe_fnv1a(&copy, sizeof(copy));
}

inline bool ds_cold_moe_pwrite_exact(int fd, const void* src, size_t nbytes, uint64_t off, std::string& err) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < nbytes) {
#ifdef _WIN32
        ssize_t w = ink::win32::pwrite_fd(fd, p + done, nbytes - done, static_cast<int64_t>(off + done));
#else
        ssize_t w = ::pwrite(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
#endif
        if (w < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            err = std::string("pwrite failed: ") + std::strerror(errno);
            return false;
        }
        if (w == 0) {
            err = "pwrite returned 0";
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

inline bool ds_cold_moe_pread_exact(int fd, void* dst, size_t nbytes, uint64_t off, std::string& err) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
#ifdef _WIN32
        ssize_t r = ink::win32::pread_fd(fd, p + done, nbytes - done, static_cast<int64_t>(off + done));
#else
        ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
#endif
        if (r < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "unexpected EOF in pread";
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

class DsColdMoeStoreWriter {
    int fd_ = -1;
    std::string final_path_;
    std::string tmp_path_;
    DsColdMoeFileHeader hdr_{};
    std::vector<DsColdMoeRecord> records_;
    uint64_t cursor_ = 0;

public:
    DsColdMoeStoreWriter() = default;
    ~DsColdMoeStoreWriter() { abort(); }
    DsColdMoeStoreWriter(const DsColdMoeStoreWriter&) = delete;
    DsColdMoeStoreWriter& operator=(const DsColdMoeStoreWriter&) = delete;

    bool begin(const std::string& path,
               uint32_t tp_size, uint32_t tp_rank,
               const DsColdMoePlan& plan,
               uint64_t model_fingerprint,
               uint64_t max_records,
               std::string& err) {
        abort();
        final_path_ = path;
        std::error_code ec;
        std::filesystem::path p = ds_cold_moe_fs_path(path);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path(), ec);
            if (ec) {
                err = "failed to create cold-moe dir: " + ec.message();
                return false;
            }
        }
        if (!ds_cold_moe_create_unique_temp(path, fd_, tmp_path_, err)) {
            return false;
        }
        hdr_ = DsColdMoeFileHeader{};
        hdr_.tp_size = tp_size;
        hdr_.tp_rank = tp_rank;
        hdr_.num_layers = static_cast<uint32_t>(plan.num_layers);
        hdr_.n_experts = plan.n_experts;
        hdr_.cold_pct = static_cast<uint32_t>(plan.cold_pct);
        hdr_.parity_split = plan.parity_split ? 1u : 0u;
        hdr_.plan_fingerprint = plan.fingerprint;
        hdr_.model_fingerprint = model_fingerprint;
        hdr_.index_offset = ds_cold_moe_align_up(sizeof(DsColdMoeFileHeader));
        hdr_.payload_offset = ds_cold_moe_align_up(hdr_.index_offset + max_records * sizeof(DsColdMoeRecord));
        cursor_ = hdr_.payload_offset;
        records_.clear();
        records_.reserve(static_cast<size_t>(max_records));
        return true;
    }

    bool append_expert(DsColdMoeRecord rec, const void* packed_payload, std::string& err) {
        if (fd_ < 0) {
            err = "writer not open";
            return false;
        }
        uint64_t expected = rec.expected_total_bytes();
        if (expected == 0ull || !packed_payload) {
            err = "empty cold expert payload";
            return false;
        }
        cursor_ = ds_cold_moe_align_up(cursor_);
        rec.file_offset = cursor_;
        rec.total_bytes = expected;
        rec.payload_checksum = ds_cold_moe_fnv1a(packed_payload, static_cast<size_t>(expected));
        if (!ds_cold_moe_pwrite_exact(fd_, packed_payload, static_cast<size_t>(expected), rec.file_offset, err)) {
            return false;
        }
#ifdef __linux__
        ::posix_fadvise(fd_, static_cast<off_t>(rec.file_offset), static_cast<off_t>(expected), POSIX_FADV_DONTNEED);
#endif
        cursor_ += expected;
        records_.push_back(rec);
        return true;
    }

    bool finalize(std::string& err, uint64_t* out_bytes = nullptr) {
        if (fd_ < 0) {
            err = "writer not open";
            return false;
        }
        hdr_.num_records = static_cast<uint64_t>(records_.size());
        hdr_.file_size = ds_cold_moe_align_up(cursor_);
        hdr_.index_checksum = records_.empty()
            ? 0ull
            : ds_cold_moe_fnv1a(records_.data(), records_.size() * sizeof(DsColdMoeRecord));
        hdr_.header_checksum = ds_cold_moe_header_checksum(hdr_);

        if (!records_.empty()) {
            size_t idx_bytes = records_.size() * sizeof(DsColdMoeRecord);
            if (hdr_.index_offset + idx_bytes > hdr_.payload_offset) {
                err = "record count exceeded reserved index space";
                return false;
            }
            if (!ds_cold_moe_pwrite_exact(fd_, records_.data(), idx_bytes, hdr_.index_offset, err)) {
                return false;
            }
        }
        if (!ds_cold_moe_pwrite_exact(fd_, &hdr_, sizeof(hdr_), 0ull, err)) {
            return false;
        }
#ifdef _WIN32
        errno_t ch_rc = ::_chsize_s(fd_, static_cast<__int64>(hdr_.file_size));
        if (ch_rc != 0) {
            err = std::string("_chsize_s failed: ") + std::strerror(ch_rc);
            abort();
            return false;
        }
        if (::_commit(fd_) != 0) {
            err = std::string("_commit failed: ") + std::strerror(errno);
            abort();
            return false;
        }
        ds_cold_moe_close_fd(fd_);
#else
        if (::ftruncate(fd_, static_cast<off_t>(hdr_.file_size)) != 0) {
            err = std::string("ftruncate failed: ") + std::strerror(errno);
            abort();
            return false;
        }
        if (::fsync(fd_) != 0) {
            err = std::string("fsync failed: ") + std::strerror(errno);
            abort();
            return false;
        }
#ifdef __linux__
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ds_cold_moe_close_fd(fd_);
#endif
        std::error_code ec;
#ifdef _WIN32
        std::filesystem::path ptmp = ds_cold_moe_fs_path(tmp_path_);
        std::filesystem::path pdst = ds_cold_moe_fs_path(final_path_);
        if (!MoveFileExW(ptmp.c_str(), pdst.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            DWORD le = GetLastError();
            DeleteFileW(ptmp.c_str());
            tmp_path_.clear();
            err = "MoveFileExW failed (error " + std::to_string(le) + ")";
            return false;
        }
#else
        std::filesystem::rename(ds_cold_moe_fs_path(tmp_path_), ds_cold_moe_fs_path(final_path_), ec);
        if (ec) {
            err = "rename failed: " + ec.message();
            std::filesystem::remove(ds_cold_moe_fs_path(tmp_path_), ec);
            tmp_path_.clear();
            return false;
        }
#endif
        tmp_path_.clear();
        if (out_bytes) *out_bytes = hdr_.file_size;
        return true;
    }

    void abort() noexcept {
        ds_cold_moe_close_fd(fd_);
        if (!tmp_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(ds_cold_moe_fs_path(tmp_path_), ec);
            tmp_path_.clear();
        }
    }
};

class DsColdMoeStoreReader {
    int fd_ = -1;
    std::string path_;
    DsColdMoeFileHeader hdr_{};
    std::vector<DsColdMoeRecord> records_;
    std::vector<int32_t> lookup_; // [layer * n_experts + orig_expert_id] -> index in records_, or -1

public:
    DsColdMoeStoreReader() = default;
    ~DsColdMoeStoreReader() { close(); }
    DsColdMoeStoreReader(const DsColdMoeStoreReader&) = delete;
    DsColdMoeStoreReader& operator=(const DsColdMoeStoreReader&) = delete;

    void close() noexcept {
        ds_cold_moe_close_fd(fd_);
        records_.clear();
        lookup_.clear();
    }

    bool is_open() const noexcept { return fd_ >= 0; }
    const DsColdMoeFileHeader& header() const noexcept { return hdr_; }
    size_t num_records() const noexcept { return records_.size(); }

    bool open_and_validate(const std::string& path,
                           uint32_t expected_tp_size,
                           uint32_t expected_tp_rank,
                           const DsColdMoePlan& expected_plan,
                           uint64_t expected_model_fp,
                           std::string& err) {
        close();
        path_ = path;
#ifdef _WIN32
        std::filesystem::path p = ds_cold_moe_fs_path(path);
        HANDLE h = CreateFileW(p.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "CreateFileW failed (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        fd_ = ::_open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY);
        if (fd_ < 0) {
            CloseHandle(h);
            err = std::string("_open_osfhandle failed: ") + std::strerror(errno);
            return false;
        }
        struct _stat64 st{};
        if (::_fstat64(fd_, &st) != 0 || st.st_size < static_cast<__int64>(sizeof(DsColdMoeFileHeader))) {
            err = "file too small or fstat failed";
            close();
            return false;
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = std::string("open failed: ") + std::strerror(errno);
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(DsColdMoeFileHeader))) {
            err = "file too small or fstat failed";
            close();
            return false;
        }
#endif
        const uint64_t actual_sz = static_cast<uint64_t>(st.st_size);
        if (!ds_cold_moe_pread_exact(fd_, &hdr_, sizeof(hdr_), 0ull, err)) {
            close();
            return false;
        }
        if (std::memcmp(hdr_.magic, "WGCMOE01", 8) != 0) {
            err = "bad magic";
            close();
            return false;
        }
        if (hdr_.version != kDsColdMoeFileVersion) {
            err = "unsupported version";
            close();
            return false;
        }
        if (hdr_.header_checksum != ds_cold_moe_header_checksum(hdr_)) {
            err = "header checksum mismatch";
            close();
            return false;
        }
        if (hdr_.tp_size != expected_tp_size || hdr_.tp_rank != expected_tp_rank ||
            hdr_.num_layers != static_cast<uint32_t>(expected_plan.num_layers) ||
            hdr_.n_experts != expected_plan.n_experts ||
            hdr_.cold_pct != static_cast<uint32_t>(expected_plan.cold_pct) ||
            hdr_.parity_split != (expected_plan.parity_split ? 1u : 0u) ||
            hdr_.plan_fingerprint != expected_plan.fingerprint ||
            hdr_.model_fingerprint != expected_model_fp) {
            err = "metadata/fingerprint mismatch";
            close();
            return false;
        }
        if (hdr_.file_size != actual_sz) {
            err = "file size mismatch";
            close();
            return false;
        }
        uint64_t max_possible_recs = static_cast<uint64_t>(hdr_.num_layers) * static_cast<uint64_t>(hdr_.n_experts);
        if (hdr_.num_records > max_possible_recs) {
            err = "num_records out of bounds";
            close();
            return false;
        }
        size_t idx_bytes = static_cast<size_t>(hdr_.num_records) * sizeof(DsColdMoeRecord);
        if (hdr_.index_offset > actual_sz || idx_bytes > actual_sz - hdr_.index_offset ||
            hdr_.index_offset + idx_bytes > hdr_.payload_offset) {
            err = "index table out of bounds";
            close();
            return false;
        }
        records_.resize(static_cast<size_t>(hdr_.num_records));
        if (idx_bytes > 0 && !ds_cold_moe_pread_exact(fd_, records_.data(), idx_bytes, hdr_.index_offset, err)) {
            close();
            return false;
        }
        uint64_t actual_idx_csum = records_.empty()
            ? 0ull
            : ds_cold_moe_fnv1a(records_.data(), idx_bytes);
        if (actual_idx_csum != hdr_.index_checksum) {
            err = "index checksum mismatch";
            close();
            return false;
        }
        lookup_.assign(static_cast<size_t>(max_possible_recs), -1);
        for (size_t i = 0; i < records_.size(); ++i) {
            const auto& r = records_[i];
            if (r.layer >= hdr_.num_layers || r.orig_expert_id >= hdr_.n_experts) {
                err = "record layer/expert out of range";
                close();
                return false;
            }
            if (r.total_bytes != r.expected_total_bytes() ||
                r.file_offset < hdr_.payload_offset ||
                r.file_offset > actual_sz ||
                r.total_bytes > actual_sz - r.file_offset) {
                err = "record payload out of bounds";
                close();
                return false;
            }
            lookup_[static_cast<size_t>(r.layer) * static_cast<size_t>(hdr_.n_experts) + static_cast<size_t>(r.orig_expert_id)] =
                static_cast<int32_t>(i);
        }
#ifdef __linux__
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
        return true;
    }

    const DsColdMoeRecord* find_record(uint32_t layer, uint32_t orig_expert_id) const noexcept {
        if (layer >= hdr_.num_layers || orig_expert_id >= hdr_.n_experts) return nullptr;
        int32_t idx = lookup_[static_cast<size_t>(layer) * static_cast<size_t>(hdr_.n_experts) + static_cast<size_t>(orig_expert_id)];
        return (idx >= 0) ? &records_[static_cast<size_t>(idx)] : nullptr;
    }

    template<size_t kMaxChunk = 32u, class BatchTransport, class Consume>
    ExpertReadStats stage_experts_batched(uint32_t layer, const uint32_t* ids, size_t count,
                                          uint8_t* stage_buf, size_t stage_cap,
                                          BatchTransport&& batch_transport,
                                          Consume&& consume,
                                          bool verify_checksum = false) const {
        static_assert(kMaxChunk > 0u, "kMaxChunk must be positive");
        ExpertReadStats total_stats{};
        if (count == 0u) return total_stats;
        if (!ids) {
            throw std::invalid_argument("Cold-MoE stage_experts_batched called with null ids");
        }
        if (fd_ < 0) {
            throw std::runtime_error("Cold-MoE stage_experts_batched: reader not open");
        }
        if (!stage_buf || stage_cap == 0u) {
            throw std::out_of_range("Cold-MoE stage_experts_batched: empty staging buffer");
        }

        size_t base = 0u;
        while (base < count) {
            ExpertReadBatch<kMaxChunk> batch(stage_buf, stage_cap);
            std::array<const DsColdMoeRecord*, kMaxChunk> recs{};
            std::array<size_t, kMaxChunk> dest_offs{};
            size_t sub_n = 0u;
            size_t cursor = 0u;

            while (base + sub_n < count && sub_n < kMaxChunk) {
                const uint32_t eid = ids[base + sub_n];
                const DsColdMoeRecord* rec = find_record(layer, eid);
                if (!rec) {
                    throw std::runtime_error("Cold-MoE NVMe record not found (layer=" + std::to_string(layer) +
                                             " expert=" + std::to_string(eid) + ")");
                }
                const size_t nbytes = static_cast<size_t>(rec->total_bytes);
                if (nbytes == 0u || rec->total_bytes != rec->expected_total_bytes()) {
                    throw std::runtime_error("Cold-MoE NVMe invalid record size (layer=" + std::to_string(layer) +
                                             " expert=" + std::to_string(eid) + ")");
                }
                const size_t aligned_off = static_cast<size_t>(ds_cold_moe_align_up(static_cast<uint64_t>(cursor), 64ull));
                if (aligned_off > stage_cap || nbytes > stage_cap - aligned_off) {
                    if (sub_n == 0u) {
                        throw std::out_of_range("Cold-MoE batched staging buffer too small for expert " +
                                                std::to_string(eid));
                    }
                    break;
                }
                batch.file(fd_, rec->file_offset, aligned_off, nbytes);
                recs[sub_n] = rec;
                dest_offs[sub_n] = aligned_off;
                cursor = aligned_off + nbytes;
                ++sub_n;
            }

            const ExpertReadStats sub_stats = batch.execute_batched(batch_transport);
            total_stats.file_bytes += sub_stats.file_bytes;
            total_stats.mapped_bytes += sub_stats.mapped_bytes;
            total_stats.reused_bytes += sub_stats.reused_bytes;

            for (size_t j = 0u; j < sub_n; ++j) {
                const DsColdMoeRecord& rec = *recs[j];
                const uint8_t* ptr = stage_buf + dest_offs[j];
                if (verify_checksum) {
                    const uint64_t actual = ds_cold_moe_fnv1a(ptr, static_cast<size_t>(rec.total_bytes));
                    if (actual != rec.payload_checksum) {
                        throw std::runtime_error("Cold-MoE batched payload checksum mismatch (layer=" +
                                                 std::to_string(layer) + " expert=" +
                                                 std::to_string(rec.orig_expert_id) + ")");
                    }
                }
                consume(base + j, rec, ptr);
            }
            base += sub_n;
        }
        return total_stats;
    }

    template<size_t kMaxChunk = 32u, class Consume>
    ExpertReadStats stage_experts_batched(uint32_t layer, const uint32_t* ids, size_t count,
                                          uint8_t* stage_buf, size_t stage_cap,
                                          AsyncBlockReader& io_reader,
                                          Consume&& consume,
                                          bool verify_checksum = false,
                                          const std::atomic<bool>* cancel = nullptr) const {
        return stage_experts_batched<kMaxChunk>(
            layer, ids, count, stage_buf, stage_cap,
            io_reader.batch_transport(cancel),
            std::forward<Consume>(consume),
            verify_checksum);
    }

    template<class Consume>
    void stage_experts(uint32_t layer, const uint32_t* ids, size_t count,
                       std::vector<uint8_t>& stage_buf, Consume consume) const {
        if (count == 0) return;
        if (!ids) {
            throw std::invalid_argument("Cold-MoE stage_experts called with null ids");
        }
        DsColdMoeRecord rec{};
        std::string error;
        for (size_t i = 0; i < count; ++i) {
            error.clear();
            if (!read_expert(layer, ids[i], stage_buf.data(), stage_buf.size(), rec, error)) {
                throw std::runtime_error("Cold-MoE NVMe read failed (layer=" + std::to_string(layer) +
                                         " expert=" + std::to_string(ids[i]) + "): " + error);
            }
            consume(i, rec, stage_buf.data());
        }
    }

    bool read_expert(uint32_t layer, uint32_t orig_expert_id,
                     void* dst, size_t dst_cap,
                     DsColdMoeRecord& out_rec,
                     std::string& err,
                     bool verify_checksum = false) const {
        if (fd_ < 0) {
            err = "reader not open";
            return false;
        }
        const DsColdMoeRecord* rec = find_record(layer, orig_expert_id);
        if (!rec) {
            err = "cold expert record not found";
            return false;
        }
        if (dst_cap < static_cast<size_t>(rec->total_bytes)) {
            err = "staging buffer too small for cold expert";
            return false;
        }
        try {
            ExpertReadBatch<1> batch(dst, dst_cap);
            batch.file(fd_, rec->file_offset, 0, static_cast<size_t>(rec->total_bytes));
            batch.execute();
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (verify_checksum) {
            uint64_t actual = ds_cold_moe_fnv1a(dst, static_cast<size_t>(rec->total_bytes));
            if (actual != rec->payload_checksum) {
                err = "cold expert payload checksum mismatch";
                return false;
            }
        }
        out_rec = *rec;
        return true;
    }
};

// Host-side dynamic VRAM cache directory for DeepSeek EXL3 Cold-MoE.
// Built directly on ink::expert_slot_count / ink::expert_victim / ink::replace_expert_slot.
// Maintains a flat indirection table h_expert_to_slot[layer * n_experts + orig_e]:
//   -1                          : uncached cold expert (NVMe backing store)
//   [0 .. n_hot)                : static GPU-resident hot expert
//   [n_hot .. n_hot+dyn_slots)  : dynamically cached cold expert in global VRAM pool
// Only table contents change between CUDA Graph launches (buffer pointers stay fixed -> zero recapture).
class DsColdVramCache {
public:
    struct Stats {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t promotions = 0;
        uint64_t evictions = 0;
        uint64_t rollbacks = 0;
        uint64_t decays = 0;
    };

    struct PromoteResult {
        int32_t dyn_slot = -1;
        bool already_resident = false;
        bool evicted = false;
        int evicted_layer = -1;
        uint32_t evicted_expert = 0;
    };

    static constexpr uint64_t kDecayInterval = 4096ull;

private:
    int num_layers_ = 0;
    uint32_t n_experts_ = 0;
    bool parity_split_ = false;
    uint32_t dyn_slots_ = 0;
    std::vector<uint32_t> layer_n_hot_;
    std::vector<int32_t> h_expert_to_slot_;
    std::vector<int> slot_owner_;
    std::vector<uint32_t> slot_freq_;
    std::vector<uint64_t> slot_stamp_;
    std::vector<uint64_t> slot_pin_epoch_;
    std::vector<uint8_t> dirty_layers_;
    bool dirty_ = false;
    uint64_t clock_ = 0;
    uint64_t epoch_ = 1;
    uint64_t access_ops_ = 0;
    Stats stats_{};

    void maybe_decay_frequencies() noexcept {
        ++access_ops_;
        if ((access_ops_ % kDecayInterval) != 0ull) return;
        for (uint32_t& f : slot_freq_) {
            f = (f > 1u) ? (f >> 1) : f;
        }
        ++stats_.decays;
    }

    bool valid_coord(int layer, uint32_t orig_e) const noexcept {
        return layer >= 0 && layer < num_layers_ && orig_e < n_experts_;
    }

    size_t flat_index(int layer, uint32_t orig_e) const noexcept {
        return static_cast<size_t>(layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(orig_e);
    }

public:
    DsColdVramCache() = default;

    void reset() noexcept {
        num_layers_ = 0;
        n_experts_ = 0;
        parity_split_ = false;
        dyn_slots_ = 0;
        layer_n_hot_.clear();
        h_expert_to_slot_.clear();
        slot_owner_.clear();
        slot_freq_.clear();
        slot_stamp_.clear();
        slot_pin_epoch_.clear();
        dirty_layers_.clear();
        dirty_ = false;
        clock_ = 0;
        epoch_ = 1;
        access_ops_ = 0;
        stats_ = Stats{};
    }

    void init(const DsColdMoePlan& plan, uint64_t budget_bytes, uint64_t slot_stride_bytes,
              uint32_t max_dyn_slots = kDsColdMoeMaxDynSlots) {
        reset();
        if (!plan.active() || plan.num_layers <= 0 || plan.n_experts == 0u) return;

        num_layers_ = plan.num_layers;
        n_experts_ = plan.n_experts;
        parity_split_ = plan.parity_split;

        uint64_t total_cold = 0ull;
        for (const auto& lp : plan.layers) total_cold += lp.n_cold;

        const uint64_t cap_u64 = std::min<uint64_t>(total_cold, static_cast<uint64_t>(max_dyn_slots));
        const int cap_limit = (cap_u64 > static_cast<uint64_t>(std::numeric_limits<int>::max()))
            ? std::numeric_limits<int>::max()
            : static_cast<int>(cap_u64);
        int raw_slots = ink::expert_slot_count(budget_bytes, slot_stride_bytes, cap_limit);
        if (parity_split_) raw_slots &= ~1;
        dyn_slots_ = static_cast<uint32_t>(std::max(0, raw_slots));

        layer_n_hot_.resize(static_cast<size_t>(num_layers_), 0u);
        h_expert_to_slot_.assign(static_cast<size_t>(num_layers_) * static_cast<size_t>(n_experts_), -1);
        for (int l = 0; l < num_layers_; ++l) {
            const auto& lp = plan.layers[static_cast<size_t>(l)];
            layer_n_hot_[static_cast<size_t>(l)] = lp.n_hot;
            std::memcpy(h_expert_to_slot_.data() + static_cast<size_t>(l) * static_cast<size_t>(n_experts_),
                        lp.expert_to_hot.data(),
                        static_cast<size_t>(n_experts_) * sizeof(int32_t));
        }
        slot_owner_.assign(dyn_slots_, -1);
        slot_freq_.assign(dyn_slots_, 0u);
        slot_stamp_.assign(dyn_slots_, 0ull);
        slot_pin_epoch_.assign(dyn_slots_, 0ull);
        dirty_layers_.assign(static_cast<size_t>(num_layers_), 1u);
        dirty_ = true;
    }

    bool active() const noexcept { return dyn_slots_ > 0u && !h_expert_to_slot_.empty(); }
    int num_layers() const noexcept { return num_layers_; }
    uint32_t n_experts() const noexcept { return n_experts_; }
    bool parity_split() const noexcept { return parity_split_; }
    uint32_t dyn_slots() const noexcept { return dyn_slots_; }
    uint32_t layer_n_hot(int layer) const noexcept {
        return (layer >= 0 && layer < num_layers_) ? layer_n_hot_[static_cast<size_t>(layer)] : 0u;
    }
    const std::vector<int32_t>& table() const noexcept { return h_expert_to_slot_; }
    const int32_t* data() const noexcept { return h_expert_to_slot_.data(); }
    size_t table_size() const noexcept { return h_expert_to_slot_.size(); }
    bool dirty() const noexcept { return dirty_; }
    bool layer_dirty(int layer) const noexcept {
        return layer >= 0 && layer < num_layers_ && dirty_layers_[static_cast<size_t>(layer)] != 0u;
    }
    void clear_dirty() noexcept {
        dirty_ = false;
        std::fill(dirty_layers_.begin(), dirty_layers_.end(), 0u);
    }
    const Stats& stats() const noexcept { return stats_; }
    int slot_owner(uint32_t dyn_slot) const noexcept {
        return (dyn_slot < dyn_slots_) ? slot_owner_[dyn_slot] : -1;
    }

    void begin_step() noexcept {
        ++epoch_;
    }

    int32_t lookup_slot(int layer, uint32_t orig_e) const noexcept {
        if (!valid_coord(layer, orig_e)) return -1;
        return h_expert_to_slot_[flat_index(layer, orig_e)];
    }

    int32_t lookup_dyn_slot(int layer, uint32_t orig_e) const noexcept {
        const int32_t s = lookup_slot(layer, orig_e);
        if (s < 0) return -1;
        const int32_t nh = static_cast<int32_t>(layer_n_hot_[static_cast<size_t>(layer)]);
        return (s >= nh) ? (s - nh) : -1;
    }

    bool is_resident(int layer, uint32_t orig_e) const noexcept {
        return lookup_slot(layer, orig_e) >= 0;
    }

    // Record a dynamic cache hit on host (updates LFU/LRU and pins slot for the current epoch).
    // Returns true if (layer, orig_e) is currently in the dynamic VRAM cache.
    bool record_hit(int layer, uint32_t orig_e) noexcept {
        const int32_t dyn = lookup_dyn_slot(layer, orig_e);
        if (dyn < 0) return false;
        const size_t idx = static_cast<size_t>(dyn);
        if (slot_freq_[idx] < std::numeric_limits<uint32_t>::max()) {
            ++slot_freq_[idx];
        }
        slot_stamp_[idx] = ++clock_;
        slot_pin_epoch_[idx] = epoch_;
        ++stats_.hits;
        maybe_decay_frequencies();
        return true;
    }

    // Ingest per-slot hit counts accumulated on device during CUDA Graph / eager execution.
    // Updates LFU frequency and LRU recency for active slots before victim selection so graph-resident
    // hits prevent hot dynamic experts from being evicted FIFO.
    uint64_t record_device_hits(const uint32_t* slot_hits, size_t count) noexcept {
        if (!slot_hits || !active()) return 0ull;
        const size_t n = std::min<size_t>(count, static_cast<size_t>(dyn_slots_));
        uint64_t total_ingested = 0ull;
        const uint64_t prev_bucket = access_ops_ / kDecayInterval;
        for (size_t s = 0u; s < n; ++s) {
            const uint32_t h = slot_hits[s];
            if (h == 0u || slot_owner_[s] < 0) continue;
            const uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
            slot_freq_[s] = (slot_freq_[s] > max_u32 - h) ? max_u32 : (slot_freq_[s] + h);
            slot_stamp_[s] = ++clock_;
            total_ingested += static_cast<uint64_t>(h);
        }
        if (total_ingested > 0ull) {
            stats_.hits += total_ingested;
            access_ops_ += total_ingested;
            const uint64_t new_bucket = access_ops_ / kDecayInterval;
            for (uint64_t b = prev_bucket; b < new_bucket; ++b) {
                for (uint32_t& f : slot_freq_) {
                    f = (f > 1u) ? (f >> 1) : f;
                }
                ++stats_.decays;
            }
        }
        return total_ingested;
    }

    // Check whether a batch of routed experts in `layer` would trigger a CUDA Graph cold miss.
    // Returns true if every routed expert is resident (static hot OR dynamically cached) -> zero replay!
    bool check_graph_resident(int layer, const uint32_t* expert_ids, size_t count,
                              uint32_t* out_dyn_hits = nullptr) noexcept {
        uint32_t dh = 0u;
        bool any_miss = false;
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t e = expert_ids[i];
            const int32_t s = lookup_slot(layer, e);
            if (s < 0) {
                any_miss = true;
            } else if (s >= static_cast<int32_t>(layer_n_hot_[static_cast<size_t>(layer)])) {
                ++dh;
            }
        }
        if (out_dyn_hits) *out_dyn_hits = dh;
        return !any_miss;
    }

    // Transactionally promote cold expert (layer, orig_e) into the dynamic VRAM cache pool.
    // Calls fill_slot(dyn_slot) to populate device storage before publishing ownership.
    // If fill_slot throws, rolls back slot ownership cleanly (never publishes partial data) and rethrows.
    template<class FillFn, class RollbackFn>
    PromoteResult promote(int layer, uint32_t orig_e,
                          FillFn&& fill_slot,
                          RollbackFn&& rollback_slot,
                          bool protect_current_epoch = true) {
        PromoteResult res{};
        if (!active() || !valid_coord(layer, orig_e)) return res;

        const int32_t cur = lookup_slot(layer, orig_e);
        const int32_t nh = static_cast<int32_t>(layer_n_hot_[static_cast<size_t>(layer)]);
        if (cur >= 0) {
            res.already_resident = true;
            if (cur >= nh) {
                res.dyn_slot = cur - nh;
                record_hit(layer, orig_e);
            }
            return res;
        }

        ++stats_.misses;

        const uint32_t parity_bit = orig_e & 1u;
        auto parity_ok = [&](int s) noexcept -> bool {
            return !parity_split_ || ((static_cast<uint32_t>(s) & 1u) == parity_bit);
        };

        const int victim = ink::expert_victim(
            static_cast<int>(dyn_slots_),
            [&](int s) noexcept { return parity_ok(s) && slot_owner_[static_cast<size_t>(s)] < 0; },
            [&](int s) noexcept {
                return parity_ok(s) &&
                       (!protect_current_epoch || slot_pin_epoch_[static_cast<size_t>(s)] < epoch_);
            },
            [&](int s) noexcept { return slot_freq_[static_cast<size_t>(s)]; },
            [&](int s) noexcept { return slot_stamp_[static_cast<size_t>(s)]; });
        if (victim < 0) {
            return res;
        }

        const size_t vidx = static_cast<size_t>(victim);
        const int prev_owner = slot_owner_[vidx];
        int prev_l = -1;
        uint32_t prev_e = 0u;
        if (prev_owner >= 0) {
            prev_l = prev_owner / static_cast<int>(n_experts_);
            prev_e = static_cast<uint32_t>(prev_owner % static_cast<int>(n_experts_));
            h_expert_to_slot_[static_cast<size_t>(prev_owner)] = -1;
            dirty_layers_[static_cast<size_t>(prev_l)] = 1u;
            dirty_ = true;
        }

        const int key = static_cast<int>(flat_index(layer, orig_e));
        ink::replace_expert_slot(
            slot_owner_[vidx],
            key,
            [&]() { fill_slot(victim); },
            [&]() {
                slot_freq_[vidx] = 0u;
                slot_stamp_[vidx] = 0ull;
                slot_pin_epoch_[vidx] = 0ull;
                ++stats_.rollbacks;
                rollback_slot(victim);
            });

        h_expert_to_slot_[static_cast<size_t>(key)] = nh + victim;
        slot_freq_[vidx] = 1u;
        slot_stamp_[vidx] = ++clock_;
        slot_pin_epoch_[vidx] = epoch_;
        dirty_layers_[static_cast<size_t>(layer)] = 1u;
        dirty_ = true;
        ++stats_.promotions;
        if (prev_owner >= 0) {
            ++stats_.evictions;
            res.evicted = true;
            res.evicted_layer = prev_l;
            res.evicted_expert = prev_e;
        }
        maybe_decay_frequencies();
        res.dyn_slot = victim;
        return res;
    }

    template<class FillFn>
    PromoteResult promote(int layer, uint32_t orig_e,
                          FillFn&& fill_slot,
                          bool protect_current_epoch = true) {
        return promote(layer, orig_e, std::forward<FillFn>(fill_slot), [](int) {}, protect_current_epoch);
    }

    // Invoke `sync_layer_fn(layer, row_ptr, n_experts)` for each dirty layer and clear dirty bits.
    template<class SyncLayerFn>
    size_t flush_dirty_layers(SyncLayerFn&& sync_layer_fn) {
        if (!dirty_) return 0u;
        size_t synced = 0u;
        for (int l = 0; l < num_layers_; ++l) {
            if (dirty_layers_[static_cast<size_t>(l)]) {
                sync_layer_fn(l, h_expert_to_slot_.data() + static_cast<size_t>(l) * static_cast<size_t>(n_experts_), n_experts_);
                dirty_layers_[static_cast<size_t>(l)] = 0u;
                ++synced;
            }
        }
        dirty_ = false;
        return synced;
    }
};

} // namespace ink
