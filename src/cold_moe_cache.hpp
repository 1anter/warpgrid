#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef _WIN32
#include "win32_compat.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ink {

struct ExpertFreqEntry {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint32_t count = 0;
};

struct ExpertFreqProfileHeader {
    char magic[8] = {'W', 'G', 'E', 'F', '0', '0', '0', '1'};
    uint32_t version = 1u;
    uint32_t num_layers = 0u;
    uint32_t num_experts = 0u;
    uint32_t entry_count = 0u;
    uint64_t model_fingerprint = 0u;
    uint64_t payload_checksum = 0u;
};

struct ExpertFreqProfileData {
    uint64_t model_fingerprint = 0u;
    uint32_t num_layers = 0u;
    uint32_t num_experts = 0u;
    std::vector<ExpertFreqEntry> entries;
};

inline uint64_t cold_moe_fnv1a_64(const void* data, size_t nbytes) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t cold_moe_make_key(uint32_t layer, uint32_t expert) {
    return (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(expert);
}

inline bool expert_freq_profile_disabled() {
    if (const char* env_path = std::getenv("WARPGRID_EXPERT_FREQ_PROFILE")) {
        std::string s(env_path);
        if (s == "0" || s == "off" || s == "false") return true;
    }
    return false;
}

inline std::string default_expert_freq_profile_path(const std::string& ssd_cache_dir, uint64_t model_fingerprint) {
    if (const char* env_path = std::getenv("WARPGRID_EXPERT_FREQ_PROFILE")) {
        std::string s(env_path);
        if (s == "0" || s == "off" || s == "false") return "";
        if (!s.empty()) return s;
    }
    char hex[20];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(model_fingerprint));
    const std::string filename = std::string("warpgrid_expert_freq_") + hex + ".bin";
    if (!ssd_cache_dir.empty()) {
        std::error_code ec;
        if (std::filesystem::is_directory(ssd_cache_dir, ec) && !ec) {
            return (std::filesystem::path(ssd_cache_dir) / filename).string();
        }
        size_t start = 0;
        while (start < ssd_cache_dir.size()) {
            size_t comma = ssd_cache_dir.find(',', start);
            std::string part = (comma == std::string::npos)
                ? ssd_cache_dir.substr(start)
                : ssd_cache_dir.substr(start, comma - start);
            size_t b = part.find_first_not_of(" \t\r\n");
            size_t e = part.find_last_not_of(" \t\r\n");
            if (b != std::string::npos) {
                return (std::filesystem::path(part.substr(b, e - b + 1)) / filename).string();
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    std::error_code ec;
    auto tmp = std::filesystem::temp_directory_path(ec);
    if (ec || tmp.empty()) return "";
    return (tmp / filename).string();
}

inline bool save_expert_freq_profile(const std::string& path, const ExpertFreqProfileData& data) {
    if (path.empty()) return false;
    constexpr size_t kMaxProfileEntries = 1u << 20;
    if (data.entries.size() > kMaxProfileEntries) return false;

    std::filesystem::path dst_path(path);
    if (dst_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst_path.parent_path(), ec);
        if (ec) return false;
    }

    ExpertFreqProfileHeader hdr{};
    hdr.num_layers = data.num_layers;
    hdr.num_experts = data.num_experts;
    hdr.entry_count = static_cast<uint32_t>(data.entries.size());
    hdr.model_fingerprint = data.model_fingerprint;
    const size_t payload_bytes = data.entries.size() * sizeof(ExpertFreqEntry);
    hdr.payload_checksum = payload_bytes > 0
        ? cold_moe_fnv1a_64(data.entries.data(), payload_bytes)
        : cold_moe_fnv1a_64(nullptr, 0);

#ifdef _WIN32
    static std::atomic<uint64_t> g_tmp_seq{0};
    HANDLE h = INVALID_HANDLE_VALUE;
    std::string tmp_path;
    const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
    for (int attempt = 0; attempt < 32; ++attempt) {
        const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
        tmp_path = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
        h = CreateFileA(tmp_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h != INVALID_HANDLE_VALUE) break;
        if (GetLastError() != ERROR_FILE_EXISTS) return false;
    }
    if (h == INVALID_HANDLE_VALUE) return false;

    auto write_all_win = [&](const void* src, size_t n) -> bool {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        size_t written = 0;
        while (written < n) {
            DWORD chunk = static_cast<DWORD>(std::min<size_t>(n - written, 1u << 24));
            DWORD got = 0;
            if (!WriteFile(h, p + written, chunk, &got, nullptr) || got == 0) return false;
            written += static_cast<size_t>(got);
        }
        return true;
    };

    bool ok = write_all_win(&hdr, sizeof(hdr));
    if (ok && payload_bytes > 0) ok = write_all_win(data.entries.data(), payload_bytes);
    if (ok) ok = (FlushFileBuffers(h) != 0);
    CloseHandle(h);
    if (!ok) {
        DeleteFileA(tmp_path.c_str());
        return false;
    }
    if (!MoveFileExA(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileA(tmp_path.c_str());
        return false;
    }
    return true;
#else
    std::string tmpl = path + ".tmp.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = ::mkstemp(buf.data());
    if (fd < 0) return false;
    std::string tmp_path(buf.data());

    auto write_all_posix = [&](const void* src, size_t n) -> bool {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        size_t written = 0;
        while (written < n) {
            ssize_t got = ::write(fd, p + written, n - written);
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return false;
            written += static_cast<size_t>(got);
        }
        return true;
    };

    bool ok = write_all_posix(&hdr, sizeof(hdr));
    if (ok && payload_bytes > 0) ok = write_all_posix(data.entries.data(), payload_bytes);
    if (ok) ok = (::fsync(fd) == 0);
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
#endif
}

inline bool load_expert_freq_profile(const std::string& path,
                                     uint64_t expected_fingerprint,
                                     uint32_t expected_layers,
                                     uint32_t expected_experts,
                                     ExpertFreqProfileData& out) {
    out = ExpertFreqProfileData{};
    if (path.empty()) return false;
    constexpr size_t kMaxProfileEntries = 1u << 20;

    ExpertFreqProfileHeader hdr{};
    std::vector<ExpertFreqEntry> entries;

#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    BY_HANDLE_FILE_INFORMATION fi{};
    if (!GetFileInformationByHandle(h, &fi) ||
        (fi.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) {
        CloseHandle(h);
        return false;
    }
    const uint64_t file_size = (static_cast<uint64_t>(fi.nFileSizeHigh) << 32) |
                               static_cast<uint64_t>(fi.nFileSizeLow);
    auto read_all_win = [&](void* dst, size_t n) -> bool {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t got_total = 0;
        while (got_total < n) {
            DWORD chunk = static_cast<DWORD>(std::min<size_t>(n - got_total, 1u << 24));
            DWORD got = 0;
            if (!ReadFile(h, p + got_total, chunk, &got, nullptr) || got == 0) return false;
            got_total += static_cast<size_t>(got);
        }
        return true;
    };
    if (file_size < sizeof(hdr) || !read_all_win(&hdr, sizeof(hdr))) {
        CloseHandle(h);
        return false;
    }
    const uint64_t expected_size = sizeof(hdr) + static_cast<uint64_t>(hdr.entry_count) * sizeof(ExpertFreqEntry);
    if (hdr.entry_count > kMaxProfileEntries || file_size != expected_size) {
        CloseHandle(h);
        return false;
    }
    entries.resize(hdr.entry_count);
    if (hdr.entry_count > 0 && !read_all_win(entries.data(), entries.size() * sizeof(ExpertFreqEntry))) {
        CloseHandle(h);
        return false;
    }
    CloseHandle(h);
#else
    int flags = O_RDONLY;
#ifdef O_NONBLOCK
    flags |= O_NONBLOCK;
#endif
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    int fd = ::open(path.c_str(), flags);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(hdr))) {
        ::close(fd);
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    auto read_all_posix = [&](void* dst, size_t n) -> bool {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t got_total = 0;
        while (got_total < n) {
            ssize_t got = ::read(fd, p + got_total, n - got_total);
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return false;
            got_total += static_cast<size_t>(got);
        }
        return true;
    };
    if (!read_all_posix(&hdr, sizeof(hdr))) {
        ::close(fd);
        return false;
    }
    const uint64_t expected_size = sizeof(hdr) + static_cast<uint64_t>(hdr.entry_count) * sizeof(ExpertFreqEntry);
    if (hdr.entry_count > kMaxProfileEntries || file_size != expected_size) {
        ::close(fd);
        return false;
    }
    entries.resize(hdr.entry_count);
    if (hdr.entry_count > 0 && !read_all_posix(entries.data(), entries.size() * sizeof(ExpertFreqEntry))) {
        ::close(fd);
        return false;
    }
    ::close(fd);
#endif

    static constexpr char kMagic[8] = {'W', 'G', 'E', 'F', '0', '0', '0', '1'};
    if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0 || hdr.version != 1u) return false;
    if (hdr.model_fingerprint != expected_fingerprint) return false;
    if (expected_layers > 0u && hdr.num_layers != expected_layers) return false;
    if (expected_experts > 0u && hdr.num_experts != expected_experts) return false;

    const size_t payload_bytes = entries.size() * sizeof(ExpertFreqEntry);
    const uint64_t checksum = payload_bytes > 0
        ? cold_moe_fnv1a_64(entries.data(), payload_bytes)
        : cold_moe_fnv1a_64(nullptr, 0);
    if (checksum != hdr.payload_checksum) return false;

    for (const auto& e : entries) {
        if (hdr.num_layers > 0u && e.layer >= hdr.num_layers) return false;
        if (hdr.num_experts > 0u && e.expert >= hdr.num_experts) return false;
    }

    out.model_fingerprint = hdr.model_fingerprint;
    out.num_layers = hdr.num_layers;
    out.num_experts = hdr.num_experts;
    out.entries = std::move(entries);
    return true;
}

inline std::vector<ExpertFreqEntry> select_prewarm_experts(
    const std::vector<ExpertFreqEntry>& entries,
    int max_slots,
    const std::vector<uint32_t>& layer_weights = {}) {
    if (max_slots <= 0 || entries.empty()) return {};

    std::unordered_map<uint64_t, uint32_t> merged;
    merged.reserve(entries.size() * 2);
    for (const auto& e : entries) {
        if (e.count == 0u) continue;
        const uint64_t k = cold_moe_make_key(e.layer, e.expert);
        auto& dst = merged[k];
        if (dst > std::numeric_limits<uint32_t>::max() - e.count) {
            dst = std::numeric_limits<uint32_t>::max();
        } else {
            dst += e.count;
        }
    }

    struct Ranked {
        ExpertFreqEntry entry;
        uint64_t weighted_score;
    };
    std::vector<Ranked> ranked;
    ranked.reserve(merged.size());
    for (const auto& kv : merged) {
        const uint32_t layer = static_cast<uint32_t>(kv.first >> 32);
        const uint32_t expert = static_cast<uint32_t>(kv.first & 0xFFFFFFFFu);
        const uint64_t w = (layer < layer_weights.size() && layer_weights[layer] > 0u)
            ? static_cast<uint64_t>(layer_weights[layer])
            : 1u;
        ranked.push_back(Ranked{
            ExpertFreqEntry{layer, expert, kv.second},
            static_cast<uint64_t>(kv.second) * w
        });
    }

    const size_t limit = std::min<size_t>(static_cast<size_t>(max_slots), ranked.size());
    auto cmp = [](const Ranked& a, const Ranked& b) {
        if (a.weighted_score != b.weighted_score) return a.weighted_score > b.weighted_score;
        if (a.entry.layer != b.entry.layer) return a.entry.layer < b.entry.layer;
        return a.entry.expert < b.entry.expert;
    };
    if (limit < ranked.size()) {
        std::partial_sort(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(limit), ranked.end(), cmp);
    } else {
        std::sort(ranked.begin(), ranked.end(), cmp);
    }

    std::vector<ExpertFreqEntry> out;
    out.reserve(limit);
    for (size_t i = 0; i < limit; ++i) out.push_back(ranked[i].entry);
    return out;
}

class ColdStartPrefillWarmup {
    uint64_t warmup_threshold_ = 16u;
    uint64_t decode_steps_ = 0u;
    bool seeded_ = false;
    std::unordered_map<uint64_t, uint32_t> scratch_;

public:
    explicit ColdStartPrefillWarmup(uint64_t warmup_threshold = 16u)
        : warmup_threshold_(warmup_threshold) {}

    void reset(uint64_t warmup_threshold = 16u) {
        warmup_threshold_ = warmup_threshold;
        decode_steps_ = 0u;
        seeded_ = false;
        scratch_.clear();
    }

    void mark_warm() {
        seeded_ = true;
        scratch_.clear();
    }

    bool is_cold() const {
        return !seeded_ && decode_steps_ < warmup_threshold_;
    }

    bool has_pending() const {
        return is_cold() && !scratch_.empty();
    }

    uint64_t decode_steps() const { return decode_steps_; }

    void on_decode_step() {
        ++decode_steps_;
        if (decode_steps_ >= warmup_threshold_ && !scratch_.empty()) {
            scratch_.clear();
        }
    }

    void record_prefill_hit(uint32_t layer, uint32_t expert, uint32_t weight = 1u) {
        if (!is_cold() || weight == 0u) return;
        const uint64_t key = cold_moe_make_key(layer, expert);
        auto& cur = scratch_[key];
        if (cur > std::numeric_limits<uint32_t>::max() - weight) {
            cur = std::numeric_limits<uint32_t>::max();
        } else {
            cur += weight;
        }
    }

    std::vector<ExpertFreqEntry> consume_top_k(int max_k, const std::vector<uint32_t>& layer_weights = {}) {
        if (!is_cold() || scratch_.empty() || max_k <= 0) return {};
        std::vector<ExpertFreqEntry> entries;
        entries.reserve(scratch_.size());
        for (const auto& kv : scratch_) {
            entries.push_back(ExpertFreqEntry{
                static_cast<uint32_t>(kv.first >> 32),
                static_cast<uint32_t>(kv.first & 0xFFFFFFFFu),
                kv.second
            });
        }
        seeded_ = true;
        scratch_.clear();
        return select_prewarm_experts(entries, max_k, layer_weights);
    }
};

class IndexedMinHeapVictimSelector {
    struct Node {
        int slot = -1;
        uint64_t rank = 0u;
        uint64_t last_step = 0u;
    };

    std::vector<Node> heap_;
    std::vector<int> pos_;
    std::vector<int> free_slots_;
    std::vector<int> free_pos_;

    void detach_free_slot(int slot) {
        int fidx = free_pos_[static_cast<size_t>(slot)];
        if (fidx < 0) return;
        const int last = static_cast<int>(free_slots_.size()) - 1;
        free_pos_[static_cast<size_t>(slot)] = -1;
        if (fidx != last) {
            int moved = free_slots_[static_cast<size_t>(last)];
            free_slots_[static_cast<size_t>(fidx)] = moved;
            free_pos_[static_cast<size_t>(moved)] = fidx;
        }
        free_slots_.pop_back();
    }

    static bool node_less(const Node& a, const Node& b) {
        if (a.rank != b.rank) return a.rank < b.rank;
        if (a.last_step != b.last_step) return a.last_step < b.last_step;
        return a.slot < b.slot;
    }

    void swap_nodes(int i, int j) {
        std::swap(heap_[static_cast<size_t>(i)], heap_[static_cast<size_t>(j)]);
        pos_[static_cast<size_t>(heap_[static_cast<size_t>(i)].slot)] = i;
        pos_[static_cast<size_t>(heap_[static_cast<size_t>(j)].slot)] = j;
    }

    void sift_up(int idx) {
        while (idx > 0) {
            int parent = (idx - 1) >> 1;
            if (!node_less(heap_[static_cast<size_t>(idx)], heap_[static_cast<size_t>(parent)])) break;
            swap_nodes(idx, parent);
            idx = parent;
        }
    }

    void sift_down(int idx) {
        const int n = static_cast<int>(heap_.size());
        while (true) {
            int left = (idx << 1) + 1;
            int right = left + 1;
            int smallest = idx;
            if (left < n && node_less(heap_[static_cast<size_t>(left)], heap_[static_cast<size_t>(smallest)])) {
                smallest = left;
            }
            if (right < n && node_less(heap_[static_cast<size_t>(right)], heap_[static_cast<size_t>(smallest)])) {
                smallest = right;
            }
            if (smallest == idx) break;
            swap_nodes(idx, smallest);
            idx = smallest;
        }
    }

public:
    void init(int num_slots) {
        const int n = std::max(0, num_slots);
        heap_.clear();
        heap_.reserve(static_cast<size_t>(n));
        pos_.assign(static_cast<size_t>(n), -1);
        free_slots_.resize(static_cast<size_t>(n));
        free_pos_.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            int slot = n - 1 - i;
            free_slots_[static_cast<size_t>(i)] = slot;
            free_pos_[static_cast<size_t>(slot)] = i;
        }
    }

    int capacity() const { return static_cast<int>(pos_.size()); }
    int free_count() const { return static_cast<int>(free_slots_.size()); }
    int active_count() const { return static_cast<int>(heap_.size()); }

    int peek_free_slot() const {
        return free_slots_.empty() ? -1 : free_slots_.back();
    }

    int acquire_free_slot() {
        if (free_slots_.empty()) return -1;
        int s = free_slots_.back();
        free_slots_.pop_back();
        free_pos_[static_cast<size_t>(s)] = -1;
        return s;
    }

    void release_slot(int slot) {
        if (slot < 0 || slot >= capacity()) return;
        remove(slot);
        if (free_pos_[static_cast<size_t>(slot)] < 0) {
            free_pos_[static_cast<size_t>(slot)] = static_cast<int>(free_slots_.size());
            free_slots_.push_back(slot);
        }
    }

    void upsert(int slot, uint64_t rank, uint64_t last_step) {
        if (slot < 0 || slot >= capacity()) return;
        detach_free_slot(slot);
        int idx = pos_[static_cast<size_t>(slot)];
        if (idx >= 0) {
            const Node old = heap_[static_cast<size_t>(idx)];
            heap_[static_cast<size_t>(idx)].rank = rank;
            heap_[static_cast<size_t>(idx)].last_step = last_step;
            if (node_less(heap_[static_cast<size_t>(idx)], old)) {
                sift_up(idx);
            } else {
                sift_down(idx);
            }
            return;
        }
        idx = static_cast<int>(heap_.size());
        heap_.push_back(Node{slot, rank, last_step});
        pos_[static_cast<size_t>(slot)] = idx;
        sift_up(idx);
    }

    void set_entry_unchecked(int slot, uint64_t rank, uint64_t last_step) {
        if (slot < 0 || slot >= capacity()) return;
        int idx = pos_[static_cast<size_t>(slot)];
        if (idx >= 0) {
            heap_[static_cast<size_t>(idx)].rank = rank;
            heap_[static_cast<size_t>(idx)].last_step = last_step;
        }
    }

    void remove(int slot) {
        if (slot < 0 || slot >= capacity()) return;
        int idx = pos_[static_cast<size_t>(slot)];
        if (idx < 0) return;
        const int last = static_cast<int>(heap_.size()) - 1;
        pos_[static_cast<size_t>(slot)] = -1;
        if (idx != last) {
            heap_[static_cast<size_t>(idx)] = heap_[static_cast<size_t>(last)];
            pos_[static_cast<size_t>(heap_[static_cast<size_t>(idx)].slot)] = idx;
            heap_.pop_back();
            sift_up(idx);
            sift_down(idx);
        } else {
            heap_.pop_back();
        }
    }

    int peek_min(uint64_t* out_rank = nullptr, uint64_t* out_last_step = nullptr) const {
        if (heap_.empty()) return -1;
        if (out_rank) *out_rank = heap_[0].rank;
        if (out_last_step) *out_last_step = heap_[0].last_step;
        return heap_[0].slot;
    }

    void rebuild() {
        const int n = static_cast<int>(heap_.size());
        for (int i = (n >> 1) - 1; i >= 0; --i) {
            sift_down(i);
        }
    }
};

class TinyLfuGhostFilter {
    size_t ghost_cap_ = 64u;
    size_t ring_head_ = 0u;
    std::vector<uint64_t> ring_;
    std::unordered_set<uint64_t> set_;

    size_t sketch_mask_ = 255u;
    std::vector<uint8_t> sketch_;
    uint64_t sketch_ops_ = 0u;
    uint64_t reset_window_ = 512u;

    uint64_t ghost_hits_ = 0u;
    uint64_t scan_rejections_ = 0u;

    static uint64_t mix64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    void increment_sketch(uint64_t key) {
        if (sketch_.empty()) return;
        const uint64_t h1 = mix64(key);
        const uint64_t h2 = mix64(key ^ 0x9e3779b97f4a7c15ULL);
        const size_t i1 = static_cast<size_t>(h1) & sketch_mask_;
        const size_t i2 = static_cast<size_t>(h2) & sketch_mask_;
        if (sketch_[i1] < 15u) ++sketch_[i1];
        if (sketch_[i2] < 15u) ++sketch_[i2];
        if (++sketch_ops_ >= reset_window_) {
            sketch_ops_ = 0u;
            for (auto& c : sketch_) c >>= 1;
        }
    }

    void insert_ghost_key(uint64_t key) {
        if (ring_.size() < ghost_cap_) {
            ring_.push_back(key);
        } else {
            set_.erase(ring_[ring_head_]);
            ring_[ring_head_] = key;
            ring_head_ = (ring_head_ + 1u) % ghost_cap_;
        }
        set_.insert(key);
    }

public:
    void init(size_t capacity) {
        ghost_cap_ = std::max<size_t>(8u, capacity);
        ring_.clear();
        ring_.reserve(ghost_cap_);
        ring_head_ = 0u;
        set_.clear();
        set_.reserve(ghost_cap_ * 2u);

        size_t sketch_sz = 64u;
        while (sketch_sz < ghost_cap_ * 4u && sketch_sz < (1u << 16)) sketch_sz <<= 1;
        sketch_mask_ = sketch_sz - 1u;
        sketch_.assign(sketch_sz, 0u);
        sketch_ops_ = 0u;
        reset_window_ = std::max<uint64_t>(256u, static_cast<uint64_t>(ghost_cap_) * 8u);
        ghost_hits_ = 0u;
        scan_rejections_ = 0u;
    }

    void reset() { init(ghost_cap_); }

    bool contains(uint64_t key) const {
        return set_.find(key) != set_.end();
    }

    uint32_t estimate(uint64_t key) const {
        if (sketch_.empty()) return 0u;
        const uint64_t h1 = mix64(key);
        const uint64_t h2 = mix64(key ^ 0x9e3779b97f4a7c15ULL);
        const uint8_t c1 = sketch_[static_cast<size_t>(h1) & sketch_mask_];
        const uint8_t c2 = sketch_[static_cast<size_t>(h2) & sketch_mask_];
        return static_cast<uint32_t>(std::min(c1, c2));
    }

    bool observe_miss(uint64_t key) {
        increment_sketch(key);
        if (set_.find(key) != set_.end()) {
            ++ghost_hits_;
            return true;
        }
        insert_ghost_key(key);
        return false;
    }

    void record_eviction(uint64_t key) {
        if (set_.find(key) != set_.end()) return;
        insert_ghost_key(key);
    }

    bool should_admit(uint64_t key, uint64_t candidate_score, uint64_t victim_score) {
        const bool recurring = observe_miss(key);
        if (victim_score == 0u) return true;
        if (recurring) {
            return candidate_score >= victim_score;
        }
        if (victim_score >= 2u && candidate_score <= victim_score) {
            ++scan_rejections_;
            return false;
        }
        return candidate_score > victim_score;
    }

    void record_scan_rejection() { ++scan_rejections_; }
    void reset_counters() {
        ghost_hits_ = 0u;
        scan_rejections_ = 0u;
    }

    uint64_t ghost_hits() const { return ghost_hits_; }
    uint64_t scan_rejections() const { return scan_rejections_; }
};

}
