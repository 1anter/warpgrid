#pragma once
#include "json.hpp"
#include "ssd_prefix_cache.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#include "win32_compat.hpp"
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#include <wchar.h>
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ink {

// Pre-sharded per-rank weight cache ("WGRC") for fast TP cold starts.
//
// Format layout (little-endian, fixed-size POD structs):
//   [0 .. 144)                         RankCacheHeader
//   [144 .. 144 + N*128)               RankCacheTensorEntry[N]
//   [payload_offset .. total_bytes)    4096-byte aligned contiguous tensor payloads
//
// Safety invariants:
// - Model fingerprint (32-byte SHA-256) binds model path, sorted shard metadata
//   (name, size, mtime), config.json content (if present), model geometry,
//   tp_size, sharding flags, and format version.
// - Rank fingerprint (32-byte SHA-256) binds model_fingerprint + tp_size + tp_rank + version,
//   guaranteeing strict isolation between ranks (rank 0 vs rank 1 can never collide or cross-load).
// - Atomic write-to-tmp + fsync + rename guarantees crash safety (no partial files visible).
// - Strict open-time validation (magic, header checksum, version, tp_size, tp_rank, flags,
//   both fingerprints, exact file size, table checksum, bounds/non-overlap, payload checksum fold)
//   plus streaming per-tensor payload checksum verification on read.

static constexpr char kRankCacheMagic[8] = {'W', 'G', 'R', 'C', '0', '0', '0', '1'};
static constexpr uint32_t kRankCacheVersion = 1u;
static constexpr uint64_t kRankCacheAlign = 4096ull;
static constexpr uint32_t kRankCacheMaxTensors = 65536u;
static constexpr uint32_t kRankCacheDefaultReservedSlots = 8192u;

static constexpr uint32_t kRankCacheFlagExl3        = 1u << 0;
static constexpr uint32_t kRankCacheFlagAttnTp      = 1u << 1;
static constexpr uint32_t kRankCacheFlagShexpTp     = 1u << 2;
static constexpr uint32_t kRankCacheFlagLmHeadTp    = 1u << 3;
static constexpr uint32_t kRankCacheFlagEngramTp    = 1u << 4;
static constexpr uint32_t kRankCacheFlagMoeTp       = 1u << 5;
static constexpr uint32_t kRankCacheFlagMoeTpParity = 1u << 6;
static constexpr uint32_t kRankCacheFlagExl3HalfBit = 1u << 7;

enum class RankCacheTensorKind : uint32_t {
    RawBytes  = 0u,
    Float32   = 1u,
    WeightBuf = 2u,
    Exl3Suh   = 3u,
    Exl3Svh   = 4u,
};

struct RankCacheHeader {
    char magic[8] = {'W', 'G', 'R', 'C', '0', '0', '0', '1'};
    uint32_t version = kRankCacheVersion;
    uint32_t flags = 0;
    uint32_t tp_size = 1;
    uint32_t tp_rank = 0;
    uint32_t num_tensors = 0;
    uint32_t reserved0 = 0;
    uint8_t model_fingerprint[32] = {};
    uint8_t rank_fingerprint[32] = {};
    uint64_t table_offset = 0;
    uint64_t payload_offset = 0;
    uint64_t total_file_bytes = 0;
    uint64_t table_checksum = 0;
    uint64_t payload_checksum = 0;
    uint64_t header_checksum = 0;
};
static_assert(sizeof(RankCacheHeader) == 144, "RankCacheHeader must be 144 bytes");

struct RankCacheTensorEntry {
    char name[64] = {};
    uint32_t kind = 0;
    uint32_t ggml_type = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t groups = 1;
    uint32_t group_stride_bytes = 0;
    uint32_t e_start = 0;
    uint32_t e_count = 0;
    uint32_t exl3_bits = 0;
    uint32_t exl3_flags = 0; // bit 0: exl3_n_major
    uint64_t data_offset = 0;
    uint64_t nbytes = 0;
    uint64_t checksum = 0;
};
static_assert(sizeof(RankCacheTensorEntry) == 128, "RankCacheTensorEntry must be 128 bytes");

struct RankCacheShardMeta {
    std::string name;
    uint64_t size_bytes = 0;
    int64_t mtime_sec = 0;
};

struct RankCacheModelSpec {
    std::string model_path;
    uint32_t tp_size = 1;
    uint32_t flags = 0;
    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
    int32_t num_hidden_layers = 0;
    int32_t num_attention_heads = 0;
    int32_t o_group_count = 0;
    int32_t o_lora_rank = 0;
    int32_t ffn_intermediate_size = 0;
    int32_t expert_intermediate_size = 0;
    int32_t n_routed_experts = 0;
    int32_t has_engram = 0;
    std::vector<int> compress_ratios;
    std::vector<int> kv_src;
    std::vector<int> topk_src;
    std::vector<int> ple_layers;
    std::vector<RankCacheShardMeta> shards;
    std::string config_json_bytes; // optional small config.json content for EXL3
};

// Chunk-boundary-invariant 64-bit streaming checksummer (4-lane unrolled for multi-GB/s throughput).
struct RankCacheChecksummer {
    static constexpr uint64_t kMul1 = 0x9e3779b97f4a7c15ULL;
    static constexpr uint64_t kMul2 = 0xbf58476d1ce4e5b9ULL;

    uint64_t h0 = 0x6a09e667f3bcc908ULL;
    uint64_t h1 = 0xbb67ae8584caa73bULL;
    uint64_t h2 = 0x3c6ef372fe94f82bULL;
    uint64_t h3 = 0xa54ff53a5f1d36f1ULL;
    uint8_t tail[32] = {};
    size_t tail_len = 0;
    uint64_t total_bytes = 0;

    inline void process_block32(const uint8_t* b) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, b + 0, 8);
        std::memcpy(&w1, b + 8, 8);
        std::memcpy(&w2, b + 16, 8);
        std::memcpy(&w3, b + 24, 8);
        h0 = (h0 ^ w0) * kMul1; h0 ^= (h0 >> 31);
        h1 = (h1 ^ w1) * kMul2; h1 ^= (h1 >> 29);
        h2 = (h2 ^ w2) * kMul1; h2 ^= (h2 >> 31);
        h3 = (h3 ^ w3) * kMul2; h3 ^= (h3 >> 29);
    }

    void update(const void* data, size_t nbytes) {
        if (!data || nbytes == 0) return;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bytes += static_cast<uint64_t>(nbytes);
        size_t i = 0;
        if (tail_len > 0) {
            size_t need = 32u - tail_len;
            if (nbytes < need) {
                std::memcpy(tail + tail_len, p, nbytes);
                tail_len += nbytes;
                return;
            }
            std::memcpy(tail + tail_len, p, need);
            process_block32(tail);
            tail_len = 0;
            i = need;
        }
        for (; i + 32u <= nbytes; i += 32u) {
            process_block32(p + i);
        }
        if (i < nbytes) {
            tail_len = nbytes - i;
            std::memcpy(tail, p + i, tail_len);
        }
    }

    uint64_t finalize() const {
        uint64_t h = h0 ^ ((h1 << 13) | (h1 >> 51)) ^ ((h2 << 29) | (h2 >> 35)) ^ ((h3 << 43) | (h3 >> 21));
        h = (h ^ total_bytes) * kMul1;
        h ^= (h >> 31);
        size_t i = 0;
        for (; i + 8u <= tail_len; i += 8u) {
            uint64_t w;
            std::memcpy(&w, tail + i, 8);
            h = (h ^ w) * kMul2;
            h ^= (h >> 29);
        }
        for (; i < tail_len; ++i) {
            h = (h ^ static_cast<uint64_t>(tail[i])) * 1099511628211ULL;
        }
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= (h >> 33);
        return h;
    }

    static uint64_t compute(const void* data, size_t nbytes) {
        RankCacheChecksummer c;
        c.update(data, nbytes);
        return c.finalize();
    }
};

inline uint64_t rank_cache_align_up(uint64_t v, uint64_t align = kRankCacheAlign) {
    return (v + align - 1ull) & ~(align - 1ull);
}

inline std::string rank_cache_hex(const std::array<uint8_t, 32>& digest, size_t num_bytes = 8u) {
    static constexpr char kHex[] = "0123456789abcdef";
    size_t n = std::min<size_t>(num_bytes, digest.size());
    std::string out;
    out.reserve(n * 2u);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(kHex[(digest[i] >> 4) & 0xFu]);
        out.push_back(kHex[digest[i] & 0xFu]);
    }
    return out;
}

inline std::vector<RankCacheShardMeta> collect_model_shard_metadata(const std::string& model_path) {
    namespace fs = std::filesystem;
    std::vector<RankCacheShardMeta> out;
    std::error_code ec;
    if (model_path.empty() || !fs::exists(model_path, ec)) return out;

    auto add_file = [&](const fs::path& p, const std::string& rel_name) {
#ifdef _WIN32
        struct _stat64 st{};
        if (::_wstat64(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
#else
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
#endif
            RankCacheShardMeta m;
            m.name = rel_name;
            m.size_bytes = static_cast<uint64_t>(st.st_size);
            m.mtime_sec = static_cast<int64_t>(st.st_mtime);
            out.push_back(std::move(m));
        }
    };

    if (fs::is_regular_file(model_path, ec)) {
        fs::path mp(model_path);
        static const std::regex gguf_shard_re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
        std::string fname = mp.filename().string();
        std::smatch sm;
        if (std::regex_match(fname, sm, gguf_shard_re)) {
            fs::path parent = mp.parent_path();
            if (parent.empty()) parent = fs::path(".");
            std::string prefix = sm[1].str();
            int total = std::stoi(sm[3].str());
            if (total > 1 && total <= 4096) {
                for (int idx = 1; idx <= total; ++idx) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", idx, total);
                    std::string sname = prefix + buf;
                    add_file(parent / sname, sname);
                }
            } else {
                add_file(mp, fname);
            }
        } else {
            add_file(mp, fname);
        }
    } else if (fs::is_directory(model_path, ec)) {
        std::unordered_set<std::string> seen_rel;
        auto add_unique = [&](const fs::path& p, const std::string& rel_name) {
            if (seen_rel.insert(rel_name).second) {
                add_file(p, rel_name);
            }
        };
        for (const auto& entry : fs::directory_iterator(model_path, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string ename = entry.path().filename().string();
            bool interesting = (ename == "config.json" ||
                                ename == "model.safetensors.index.json" ||
                                (ename.size() >= 12 && ename.compare(ename.size() - 12, 12, ".safetensors") == 0) ||
                                (ename.size() >= 5 && ename.compare(ename.size() - 5, 5, ".gguf") == 0));
            if (interesting) {
                add_unique(entry.path(), ename);
            }
        }
        // Also discover any nested shards referenced by model.safetensors.index.json.
        fs::path idx_path = fs::path(model_path) / "model.safetensors.index.json";
        if (fs::is_regular_file(idx_path, ec)) {
            try {
                std::ifstream idxf(idx_path);
                if (idxf) {
                    std::string text((std::istreambuf_iterator<char>(idxf)), std::istreambuf_iterator<char>());
                    auto j = json::parse(text);
                    if (j.is_object() && j.contains("weight_map") && j["weight_map"].is_object()) {
                        for (const auto& kv : j["weight_map"].obj) {
                            if (!kv.second.is_string()) continue;
                            const std::string& rel = kv.second.str;
                            if (rel.empty() || rel[0] == '/' || rel.find('\\') != std::string::npos || rel.find('\0') != std::string::npos) continue;
                            fs::path rp(rel);
                            if (rp.is_absolute()) continue;
                            bool bad = false;
                            for (const auto& part : rp) {
                                if (part == "..") { bad = true; break; }
                            }
                            if (bad) continue;
                            add_unique(fs::path(model_path) / rp, rel);
                        }
                    }
                }
            } catch (...) {
                // Ignore malformed index JSON here; loader will handle or reject it.
            }
        }
    }

    std::sort(out.begin(), out.end(), [](const RankCacheShardMeta& a, const RankCacheShardMeta& b) {
        return a.name < b.name;
    });
    return out;
}

inline std::array<uint8_t, 32> compute_model_fingerprint(const RankCacheModelSpec& spec) {
    Sha256Hasher h;
    auto feed_str = [&](const std::string& s) {
        uint64_t len = static_cast<uint64_t>(s.size());
        h.update(&len, sizeof(len));
        if (!s.empty()) h.update(s.data(), s.size());
    };
    auto feed_u32 = [&](uint32_t v) { h.update(&v, sizeof(v)); };
    auto feed_i32 = [&](int32_t v) { h.update(&v, sizeof(v)); };
    auto feed_u64 = [&](uint64_t v) { h.update(&v, sizeof(v)); };
    auto feed_i64 = [&](int64_t v) { h.update(&v, sizeof(v)); };
    auto feed_vec_i32 = [&](const std::vector<int>& v) {
        uint64_t n = static_cast<uint64_t>(v.size());
        h.update(&n, sizeof(n));
        for (int x : v) {
            int32_t x32 = static_cast<int32_t>(x);
            h.update(&x32, sizeof(x32));
        }
    };

    const char domain[] = "WGRC_MODEL_V1";
    h.update(domain, sizeof(domain));
    feed_u32(kRankCacheVersion);
    std::string canonical_path = spec.model_path;
    if (!canonical_path.empty()) {
        std::error_code pec;
        std::filesystem::path resolved = std::filesystem::weakly_canonical(canonical_path, pec);
        if (!pec && !resolved.empty()) {
            canonical_path = resolved.string();
        } else {
            std::filesystem::path abs_p = std::filesystem::absolute(canonical_path, pec);
            if (!pec && !abs_p.empty()) canonical_path = abs_p.lexically_normal().string();
        }
    }
    feed_str(canonical_path);
    feed_u32(spec.tp_size);
    feed_u32(spec.flags);
    feed_i32(spec.vocab_size);
    feed_i32(spec.hidden_size);
    feed_i32(spec.num_hidden_layers);
    feed_i32(spec.num_attention_heads);
    feed_i32(spec.o_group_count);
    feed_i32(spec.o_lora_rank);
    feed_i32(spec.ffn_intermediate_size);
    feed_i32(spec.expert_intermediate_size);
    feed_i32(spec.n_routed_experts);
    feed_i32(spec.has_engram);
    feed_vec_i32(spec.compress_ratios);
    feed_vec_i32(spec.kv_src);
    feed_vec_i32(spec.topk_src);
    feed_vec_i32(spec.ple_layers);
    feed_str(spec.config_json_bytes);

    std::vector<RankCacheShardMeta> sorted_shards = spec.shards;
    std::sort(sorted_shards.begin(), sorted_shards.end(), [](const RankCacheShardMeta& a, const RankCacheShardMeta& b) {
        return a.name < b.name;
    });
    feed_u64(static_cast<uint64_t>(sorted_shards.size()));
    for (const auto& s : sorted_shards) {
        feed_str(s.name);
        feed_u64(s.size_bytes);
        feed_i64(s.mtime_sec);
    }

    return h.finalize();
}

inline std::array<uint8_t, 32> derive_rank_fingerprint(const std::array<uint8_t, 32>& model_fp,
                                                       uint32_t tp_size,
                                                       uint32_t tp_rank) {
    Sha256Hasher h;
    const char domain[] = "WGRC_RANK_V1";
    h.update(domain, sizeof(domain));
    h.update(model_fp.data(), model_fp.size());
    h.update(&tp_size, sizeof(tp_size));
    h.update(&tp_rank, sizeof(tp_rank));
    uint32_t ver = kRankCacheVersion;
    h.update(&ver, sizeof(ver));
    return h.finalize();
}

inline std::string rank_cache_file_path(const std::string& cache_dir,
                                        uint32_t tp_rank,
                                        const std::array<uint8_t, 32>& rank_fp) {
    namespace fs = std::filesystem;
    std::string fname = "rank" + std::to_string(tp_rank) + "_" + rank_cache_hex(rank_fp, 8u) + ".wgrc";
    return (fs::path(cache_dir) / fname).string();
}

inline uint64_t compute_rank_cache_header_checksum(const RankCacheHeader& hdr) {
    return RankCacheChecksummer::compute(&hdr, offsetof(RankCacheHeader, header_checksum));
}

inline uint64_t compute_rank_cache_payload_fold(const std::vector<RankCacheTensorEntry>& entries) {
    RankCacheChecksummer c;
    for (const auto& e : entries) {
        c.update(&e.checksum, sizeof(e.checksum));
        c.update(&e.nbytes, sizeof(e.nbytes));
    }
    return c.finalize();
}

namespace detail {

inline bool pwrite_all(int fd, const void* buf, size_t nbytes, uint64_t offset, std::string& err) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < nbytes) {
#ifdef _WIN32
        if (_lseeki64(fd, static_cast<__int64>(offset + written), SEEK_SET) < 0) {
            err = "lseek failed: " + std::string(std::strerror(errno));
            return false;
        }
        unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(nbytes - written, 1u << 30));
        int r = ::_write(fd, p + written, chunk);
#else
        ssize_t r = ::pwrite(fd, p + written, nbytes - written, static_cast<off_t>(offset + written));
#endif
        if (r < 0) {
            if (errno == EINTR) continue;
            err = "pwrite failed: " + std::string(std::strerror(errno));
            return false;
        }
        if (r == 0) {
            err = "pwrite returned 0 bytes";
            return false;
        }
        written += static_cast<size_t>(r);
    }
    return true;
}

inline bool pread_all(int fd, void* buf, size_t nbytes, uint64_t offset, std::string& err) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < nbytes) {
#ifdef _WIN32
        if (_lseeki64(fd, static_cast<__int64>(offset + got), SEEK_SET) < 0) {
            err = "lseek failed: " + std::string(std::strerror(errno));
            return false;
        }
        unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(nbytes - got, 1u << 30));
        int r = ::_read(fd, p + got, chunk);
#else
        ssize_t r = ::pread(fd, p + got, nbytes - got, static_cast<off_t>(offset + got));
#endif
        if (r < 0) {
            if (errno == EINTR) continue;
            err = "pread failed: " + std::string(std::strerror(errno));
            return false;
        }
        if (r == 0) {
            err = "unexpected EOF during pread";
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

inline void evict_fd_range(int fd, uint64_t offset, uint64_t len) {
#ifdef __linux__
    if (fd >= 0 && len > 0) {
        ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
    }
#else
    (void)fd; (void)offset; (void)len;
#endif
}

} // namespace detail

class RankCacheWriter {
    int fd_ = -1;
    std::string final_path_;
    std::string tmp_path_;
    RankCacheHeader hdr_{};
    uint32_t reserved_slots_ = 0;
    uint64_t cursor_ = 0;
    uint64_t written_end_ = 0;
    uint64_t last_evict_off_ = 0;
    bool finalized_ = false;
    std::vector<RankCacheTensorEntry> entries_;
    std::unordered_map<std::string, bool> seen_names_;

    void cleanup_unfinalized() {
        if (fd_ >= 0) {
#ifdef _WIN32
            ::_close(fd_);
#else
            ::close(fd_);
#endif
            fd_ = -1;
        }
        if (!finalized_ && !tmp_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(tmp_path_, ec);
        }
        tmp_path_.clear();
    }

public:
    RankCacheWriter() = default;
    ~RankCacheWriter() { cleanup_unfinalized(); }
    RankCacheWriter(const RankCacheWriter&) = delete;
    RankCacheWriter& operator=(const RankCacheWriter&) = delete;

    bool open(const std::string& final_path,
              const std::array<uint8_t, 32>& model_fp,
              const std::array<uint8_t, 32>& rank_fp,
              uint32_t tp_size,
              uint32_t tp_rank,
              uint32_t flags,
              std::string& err,
              uint32_t reserved_slots = kRankCacheDefaultReservedSlots) {
        cleanup_unfinalized();
        finalized_ = false;
        entries_.clear();
        seen_names_.clear();

        if (reserved_slots == 0 || reserved_slots > kRankCacheMaxTensors) {
            err = "invalid reserved_slots";
            return false;
        }

        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path fp(final_path);
        fs::path parent = fp.parent_path();
        if (!parent.empty()) {
            fs::create_directories(parent, ec);
            if (ec) {
                err = "create_directories failed for " + parent.string() + ": " + ec.message();
                return false;
            }
        }

        static std::atomic<uint64_t> s_seq{0};
        uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        int pid = ::_getpid();
#else
        int pid = static_cast<int>(::getpid());
#endif
        final_path_ = final_path;
        tmp_path_ = final_path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);

#ifdef _WIN32
        fd_ = ::_open(tmp_path_.c_str(), _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        fd_ = ::open(tmp_path_.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0644);
#endif
        if (fd_ < 0) {
            err = "open tmp file failed (" + tmp_path_ + "): " + std::strerror(errno);
            tmp_path_.clear();
            return false;
        }

        reserved_slots_ = reserved_slots;
        hdr_ = RankCacheHeader{};
        std::memcpy(hdr_.magic, kRankCacheMagic, sizeof(kRankCacheMagic));
        hdr_.version = kRankCacheVersion;
        hdr_.flags = flags;
        hdr_.tp_size = tp_size;
        hdr_.tp_rank = tp_rank;
        hdr_.num_tensors = 0;
        hdr_.reserved0 = 0;
        std::memcpy(hdr_.model_fingerprint, model_fp.data(), 32);
        std::memcpy(hdr_.rank_fingerprint, rank_fp.data(), 32);
        hdr_.table_offset = sizeof(RankCacheHeader);
        uint64_t table_end = hdr_.table_offset + static_cast<uint64_t>(reserved_slots_) * sizeof(RankCacheTensorEntry);
        hdr_.payload_offset = rank_cache_align_up(table_end, kRankCacheAlign);
        cursor_ = hdr_.payload_offset;
        written_end_ = 0;
        last_evict_off_ = hdr_.payload_offset;
        return true;
    }

    // Stream a tensor payload via a caller-provided producer callback:
    // producer(uint64_t offset, uint64_t chunk_bytes, const void*& out_ptr) -> bool
    // Or use write_tensor_bytes() for contiguous host buffers.
    bool begin_tensor(const std::string& name,
                      const RankCacheTensorEntry& meta_in,
                      uint64_t nbytes,
                      RankCacheTensorEntry& out_entry,
                      std::string& err) {
        if (fd_ < 0) {
            err = "writer not open";
            return false;
        }
        if (name.empty() || name.size() >= sizeof(out_entry.name)) {
            err = "invalid tensor name length: " + name;
            return false;
        }
        if (entries_.size() >= reserved_slots_) {
            err = "exceeded reserved tensor slot count";
            return false;
        }
        if (seen_names_.count(name) > 0) {
            err = "duplicate tensor name: " + name;
            return false;
        }
        out_entry = meta_in;
        std::memset(out_entry.name, 0, sizeof(out_entry.name));
        std::memcpy(out_entry.name, name.data(), name.size());
        if (nbytes == 0) {
            out_entry.data_offset = std::max<uint64_t>(hdr_.payload_offset, written_end_);
        } else {
            cursor_ = rank_cache_align_up(cursor_, kRankCacheAlign);
            out_entry.data_offset = cursor_;
        }
        out_entry.nbytes = nbytes;
        out_entry.checksum = 0;
        return true;
    }

    bool write_tensor_chunk(uint64_t file_offset,
                            const void* data,
                            size_t nbytes,
                            RankCacheChecksummer& csum,
                            std::string& err) {
        if (nbytes == 0) return true;
        if (!detail::pwrite_all(fd_, data, nbytes, file_offset, err)) return false;
        csum.update(data, nbytes);
        uint64_t end_off = file_offset + static_cast<uint64_t>(nbytes);
        if (end_off > cursor_) cursor_ = end_off;
        if (end_off > written_end_) written_end_ = end_off;
        // Periodically drop dirty/clean pages behind write cursor on Linux unified-memory hosts.
        if (cursor_ >= last_evict_off_ + (256ull << 20)) {
#ifdef __linux__
            ::fdatasync(fd_);
            detail::evict_fd_range(fd_, last_evict_off_, cursor_ - last_evict_off_);
#endif
            last_evict_off_ = cursor_;
        }
        return true;
    }

    bool finish_tensor(RankCacheTensorEntry& entry, const RankCacheChecksummer& csum, std::string& err) {
        if (csum.total_bytes != entry.nbytes) {
            err = "tensor byte count mismatch for " + std::string(entry.name);
            return false;
        }
        entry.checksum = csum.finalize();
        seen_names_[std::string(entry.name)] = true;
        entries_.push_back(entry);
        return true;
    }

    bool write_tensor_bytes(const std::string& name,
                            const RankCacheTensorEntry& meta_in,
                            const void* data,
                            size_t nbytes,
                            std::string& err) {
        RankCacheTensorEntry entry{};
        if (!begin_tensor(name, meta_in, static_cast<uint64_t>(nbytes), entry, err)) return false;
        RankCacheChecksummer csum;
        if (nbytes > 0) {
            if (!write_tensor_chunk(entry.data_offset, data, nbytes, csum, err)) return false;
        }
        return finish_tensor(entry, csum, err);
    }

    bool finalize(std::string& err) {
        if (fd_ < 0) {
            err = "writer not open";
            return false;
        }
        hdr_.num_tensors = static_cast<uint32_t>(entries_.size());
        // Ensure file ends at least at payload_offset even if 0 tensors or all 0-byte tensors.
        uint64_t final_size = std::max<uint64_t>(cursor_, hdr_.payload_offset);
        if (written_end_ < final_size && final_size > 0) {
            uint8_t zero = 0;
            if (!detail::pwrite_all(fd_, &zero, 1, final_size - 1ull, err)) {
                cleanup_unfinalized();
                return false;
            }
            written_end_ = final_size;
        }
        hdr_.total_file_bytes = final_size;
        hdr_.table_checksum = entries_.empty()
            ? RankCacheChecksummer::compute(nullptr, 0)
            : RankCacheChecksummer::compute(entries_.data(), entries_.size() * sizeof(RankCacheTensorEntry));
        hdr_.payload_checksum = compute_rank_cache_payload_fold(entries_);
        hdr_.header_checksum = compute_rank_cache_header_checksum(hdr_);

        if (!entries_.empty()) {
            if (!detail::pwrite_all(fd_, entries_.data(), entries_.size() * sizeof(RankCacheTensorEntry), hdr_.table_offset, err)) {
                cleanup_unfinalized();
                return false;
            }
        }
        if (!detail::pwrite_all(fd_, &hdr_, sizeof(hdr_), 0, err)) {
            cleanup_unfinalized();
            return false;
        }

#ifdef _WIN32
        if (::_commit(fd_) != 0) {
            err = "_commit failed: " + std::string(std::strerror(errno));
            cleanup_unfinalized();
            return false;
        }
        ::_close(fd_);
#else
        if (::fsync(fd_) != 0) {
            err = "fsync failed: " + std::string(std::strerror(errno));
            cleanup_unfinalized();
            return false;
        }
        detail::evict_fd_range(fd_, 0, final_size);
        ::close(fd_);
#endif
        fd_ = -1;

        std::error_code ec;
        std::filesystem::rename(tmp_path_, final_path_, ec);
        if (ec) {
            err = "atomic rename failed (" + tmp_path_ + " -> " + final_path_ + "): " + ec.message();
            cleanup_unfinalized();
            return false;
        }

#ifndef _WIN32
        // Best-effort directory fsync for crash durability.
        std::filesystem::path parent = std::filesystem::path(final_path_).parent_path();
        if (!parent.empty()) {
            int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (dfd >= 0) {
                (void)::fsync(dfd);
                ::close(dfd);
            }
        }
#endif
        finalized_ = true;
        tmp_path_.clear();
        return true;
    }

    uint64_t total_bytes_written() const { return hdr_.total_file_bytes; }
    size_t num_tensors() const { return entries_.size(); }
};

class RankCacheReader {
    int fd_ = -1;
    std::string path_;
    RankCacheHeader hdr_{};
    std::vector<RankCacheTensorEntry> entries_;
    std::unordered_map<std::string, size_t> index_;
    uint64_t last_evict_off_ = 0;

public:
    RankCacheReader() = default;
    ~RankCacheReader() { close(); }
    RankCacheReader(const RankCacheReader&) = delete;
    RankCacheReader& operator=(const RankCacheReader&) = delete;

    void close() {
        if (fd_ >= 0) {
#ifdef _WIN32
            ::_close(fd_);
#else
            ::close(fd_);
#endif
            fd_ = -1;
        }
        entries_.clear();
        index_.clear();
        path_.clear();
    }

    bool is_open() const { return fd_ >= 0; }
    const RankCacheHeader& header() const { return hdr_; }
    const std::string& path() const { return path_; }
    size_t num_tensors() const { return entries_.size(); }

    bool open_and_validate(const std::string& path,
                           const std::array<uint8_t, 32>& expected_model_fp,
                           const std::array<uint8_t, 32>& expected_rank_fp,
                           uint32_t expected_tp_size,
                           uint32_t expected_tp_rank,
                           uint32_t expected_flags,
                           std::string& err) {
        close();

#ifdef _WIN32
        fd_ = ::_open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
        if (fd_ < 0) {
            err = "open failed: " + std::string(std::strerror(errno));
            return false;
        }

#ifdef _WIN32
        struct _stat64 st{};
        if (::_fstat64(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
#else
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
#endif
            err = "not a regular file";
            close();
            return false;
        }
        const uint64_t actual_file_size = static_cast<uint64_t>(st.st_size);
        if (actual_file_size < sizeof(RankCacheHeader)) {
            err = "file truncated (< header size)";
            close();
            return false;
        }

        if (!detail::pread_all(fd_, &hdr_, sizeof(hdr_), 0, err)) {
            close();
            return false;
        }

        if (std::memcmp(hdr_.magic, kRankCacheMagic, sizeof(kRankCacheMagic)) != 0) {
            err = "magic mismatch";
            close();
            return false;
        }
        const uint64_t expected_hdr_csum = compute_rank_cache_header_checksum(hdr_);
        if (hdr_.header_checksum != expected_hdr_csum) {
            err = "header checksum mismatch";
            close();
            return false;
        }
        if (hdr_.version != kRankCacheVersion) {
            err = "format version mismatch (got " + std::to_string(hdr_.version) + ")";
            close();
            return false;
        }
        if (hdr_.tp_size != expected_tp_size || hdr_.tp_rank != expected_tp_rank) {
            err = "TP rank/size mismatch (file tp=" + std::to_string(hdr_.tp_size) +
                  " rank=" + std::to_string(hdr_.tp_rank) + ")";
            close();
            return false;
        }
        if (hdr_.flags != expected_flags) {
            err = "sharding flags mismatch";
            close();
            return false;
        }
        if (std::memcmp(hdr_.model_fingerprint, expected_model_fp.data(), 32) != 0) {
            err = "model fingerprint mismatch";
            close();
            return false;
        }
        if (std::memcmp(hdr_.rank_fingerprint, expected_rank_fp.data(), 32) != 0) {
            err = "rank fingerprint mismatch";
            close();
            return false;
        }
        if (hdr_.total_file_bytes != actual_file_size) {
            err = "exact file size mismatch (header=" + std::to_string(hdr_.total_file_bytes) +
                  " disk=" + std::to_string(actual_file_size) + ")";
            close();
            return false;
        }
        if (hdr_.table_offset != sizeof(RankCacheHeader)) {
            err = "invalid table_offset";
            close();
            return false;
        }
        if (hdr_.num_tensors > kRankCacheMaxTensors) {
            err = "num_tensors exceeds maximum";
            close();
            return false;
        }
        const uint64_t table_bytes = static_cast<uint64_t>(hdr_.num_tensors) * sizeof(RankCacheTensorEntry);
        if (hdr_.payload_offset < hdr_.table_offset + table_bytes || hdr_.payload_offset > actual_file_size) {
            err = "invalid payload_offset";
            close();
            return false;
        }

        entries_.resize(hdr_.num_tensors);
        if (table_bytes > 0) {
            if (!detail::pread_all(fd_, entries_.data(), static_cast<size_t>(table_bytes), hdr_.table_offset, err)) {
                close();
                return false;
            }
        }
        const uint64_t actual_table_csum = entries_.empty()
            ? RankCacheChecksummer::compute(nullptr, 0)
            : RankCacheChecksummer::compute(entries_.data(), static_cast<size_t>(table_bytes));
        if (hdr_.table_checksum != actual_table_csum) {
            err = "tensor table checksum mismatch";
            close();
            return false;
        }
        const uint64_t actual_payload_fold = compute_rank_cache_payload_fold(entries_);
        if (hdr_.payload_checksum != actual_payload_fold) {
            err = "payload checksum fold mismatch";
            close();
            return false;
        }

        index_.reserve(entries_.size() * 2u + 1u);
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        ranges.reserve(entries_.size());
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            const void* nul = std::memchr(e.name, '\0', sizeof(e.name));
            if (!nul || nul == e.name) {
                err = "invalid tensor name at index " + std::to_string(i);
                close();
                return false;
            }
            std::string ename(e.name);
            if (index_.count(ename) > 0) {
                err = "duplicate tensor name: " + ename;
                close();
                return false;
            }
            if (e.data_offset < hdr_.payload_offset || e.data_offset > actual_file_size ||
                e.nbytes > actual_file_size - e.data_offset) {
                err = "tensor data out of bounds: " + ename;
                close();
                return false;
            }
            index_[ename] = i;
            if (e.nbytes > 0) {
                ranges.emplace_back(e.data_offset, e.data_offset + e.nbytes);
            }
        }

        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first < ranges[i - 1].second) {
                err = "overlapping tensor payload ranges";
                close();
                return false;
            }
        }

#ifdef __linux__
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        path_ = path;
        last_evict_off_ = hdr_.payload_offset;
        return true;
    }

    const RankCacheTensorEntry* find(const std::string& name) const {
        auto it = index_.find(name);
        if (it == index_.end()) return nullptr;
        return &entries_[it->second];
    }

    // Stream tensor bytes through caller-provided staging buffer(s).
    // on_chunk(const void* buf, size_t chunk_bytes, uint64_t tensor_offset) -> bool
    bool read_tensor_streamed(const std::string& name,
                              void* staging_buf,
                              size_t staging_bytes,
                              const std::function<bool(const void*, size_t, uint64_t)>& on_chunk,
                              std::string& err) {
        const RankCacheTensorEntry* e = find(name);
        if (!e) {
            err = "missing tensor in rank cache: " + name;
            return false;
        }
        if (e->nbytes == 0) {
            RankCacheChecksummer csum;
            if (csum.finalize() != e->checksum) {
                err = "empty tensor checksum mismatch: " + name;
                return false;
            }
            return true;
        }
        if (!staging_buf || staging_bytes == 0) {
            err = "invalid staging buffer";
            return false;
        }

        RankCacheChecksummer csum;
        uint64_t off = 0;
        while (off < e->nbytes) {
            size_t chunk = static_cast<size_t>(std::min<uint64_t>(staging_bytes, e->nbytes - off));
            if (!detail::pread_all(fd_, staging_buf, chunk, e->data_offset + off, err)) {
                return false;
            }
            csum.update(staging_buf, chunk);
            if (on_chunk && !on_chunk(staging_buf, chunk, off)) {
                err = "consumer callback rejected chunk for " + name;
                return false;
            }
            off += static_cast<uint64_t>(chunk);
        }

        if (csum.finalize() != e->checksum) {
            err = "payload checksum mismatch for tensor: " + name;
            return false;
        }

        uint64_t end_off = e->data_offset + e->nbytes;
        if (end_off >= last_evict_off_ + (256ull << 20)) {
            detail::evict_fd_range(fd_, last_evict_off_, end_off - last_evict_off_);
            last_evict_off_ = end_off;
        }
        return true;
    }

    // Double-buffered streaming read for overlapping NVMe pread with async H2D copies.
    // buf_idx alternates 0 and 1. Caller synchronizes buffer buf_idx before reuse.
    bool read_tensor_double_buffered(const std::string& name,
                                     void* buf0,
                                     void* buf1,
                                     size_t buf_bytes,
                                     const std::function<bool(int /*buf_idx*/, const void*, size_t, uint64_t)>& on_chunk,
                                     const std::function<void(int /*buf_idx*/)>& wait_buf,
                                     std::string& err) {
        const RankCacheTensorEntry* e = find(name);
        if (!e) {
            err = "missing tensor in rank cache: " + name;
            return false;
        }
        if (e->nbytes == 0) {
            RankCacheChecksummer csum;
            if (csum.finalize() != e->checksum) {
                err = "empty tensor checksum mismatch: " + name;
                return false;
            }
            return true;
        }
        if (!buf0 || !buf1 || buf_bytes == 0) {
            err = "invalid double staging buffers";
            return false;
        }

        void* bufs[2] = {buf0, buf1};
        RankCacheChecksummer csum;
        uint64_t off = 0;
        int cur = 0;
        while (off < e->nbytes) {
            if (wait_buf) wait_buf(cur);
            size_t chunk = static_cast<size_t>(std::min<uint64_t>(buf_bytes, e->nbytes - off));
            if (!detail::pread_all(fd_, bufs[cur], chunk, e->data_offset + off, err)) {
                return false;
            }
            csum.update(bufs[cur], chunk);
            if (on_chunk && !on_chunk(cur, bufs[cur], chunk, off)) {
                err = "consumer callback rejected chunk for " + name;
                return false;
            }
            off += static_cast<uint64_t>(chunk);
            cur ^= 1;
        }

        if (csum.finalize() != e->checksum) {
            err = "payload checksum mismatch for tensor: " + name;
            return false;
        }

        uint64_t end_off = e->data_offset + e->nbytes;
        if (end_off >= last_evict_off_ + (256ull << 20)) {
            detail::evict_fd_range(fd_, last_evict_off_, end_off - last_evict_off_);
            last_evict_off_ = end_off;
        }
        return true;
    }

    bool read_tensor_into(const std::string& name, void* dst, size_t dst_bytes, std::string& err) {
        const RankCacheTensorEntry* e = find(name);
        if (!e) {
            err = "missing tensor in rank cache: " + name;
            return false;
        }
        if (dst_bytes < e->nbytes) {
            err = "destination buffer too small for " + name;
            return false;
        }
        if (e->nbytes > 0) {
            if (!detail::pread_all(fd_, dst, static_cast<size_t>(e->nbytes), e->data_offset, err)) {
                return false;
            }
        }
        const uint64_t actual = RankCacheChecksummer::compute(dst, static_cast<size_t>(e->nbytes));
        if (actual != e->checksum) {
            err = "payload checksum mismatch for tensor: " + name;
            return false;
        }
        return true;
    }
};

} // namespace ink
