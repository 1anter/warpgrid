#pragma once
#include "json.hpp"
#if defined(WARPGRID_ROCM)
#include <hip/hip_runtime.h>
#elif !defined(WARPGRID_METAL)
#include <cuda_runtime.h>
#endif
#ifdef _WIN32
#include "win32_compat.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#endif
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <exception>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t offset = 0;    // relative to shard data_base
    size_t nbytes = 0;
    size_t shard_idx = 0; // index into shards_
};

class SafetensorsFile {
    struct Shard {
        int fd = -1;
        int fd_nocache = -1;
        int fd_direct = -1;
        void* mapped = nullptr;
        size_t file_size = 0;
        size_t data_base = 0;
        std::string path;
    };

    static constexpr uint64_t kMaxHeaderBytes = 256ULL * 1024ULL * 1024ULL;

    std::vector<Shard> shards_;
    std::unordered_map<std::string, TensorMeta> meta_;
#ifndef WARPGRID_METAL
    std::vector<void*> gpu_allocs_;
    std::unordered_map<std::string, void*> gpu_ptrs_;
#endif

    struct DirectIoState {
        std::atomic<uint64_t> bytes{0};
        std::mutex mu;
        std::vector<void*> free_bounce;
        ~DirectIoState() {
            for (void* p : free_bounce) std::free(p);
        }
    };
    static constexpr size_t kDirectAlign = 4096;
    static constexpr size_t kDirectBounceBytes = 4u << 20;
    std::shared_ptr<DirectIoState> direct_ = std::make_shared<DirectIoState>();

    static size_t dtype_itemsize(const std::string& dtype) {
        if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
        if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
        if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
        if (dtype == "F8_E4M3" || dtype == "F8_E5M2" || dtype == "F8_E8M0" || dtype == "I8" || dtype == "U8" || dtype == "BOOL") return 1;
        return 0;
    }

    static bool is_subpath_within(const std::filesystem::path& base, const std::filesystem::path& candidate) {
        auto b_it = base.begin();
        auto c_it = candidate.begin();
        for (; b_it != base.end(); ++b_it, ++c_it) {
            if (c_it == candidate.end() || *b_it != *c_it) return false;
        }
        return c_it != candidate.end();
    }

    static bool is_dir_within_or_equal(const std::filesystem::path& base, const std::filesystem::path& candidate) {
        auto b_it = base.begin();
        auto c_it = candidate.begin();
        for (; b_it != base.end(); ++b_it, ++c_it) {
            if (c_it == candidate.end() || *b_it != *c_it) return false;
        }
        return true;
    }

    static void validate_shard_relpath(const std::string& rel) {
        if (rel.empty()) {
            throw std::runtime_error("Invalid empty shard path in safetensors index");
        }
        if (rel.find('\0') != std::string::npos || rel.find('\\') != std::string::npos) {
            throw std::runtime_error("Invalid characters in shard path: " + rel);
        }
        if (rel[0] == '/') {
            throw std::runtime_error("Absolute shard path not allowed: " + rel);
        }
        std::filesystem::path p(rel);
        if (p.is_absolute() || p.has_root_name() || p.has_root_directory()) {
            throw std::runtime_error("Absolute shard path not allowed: " + rel);
        }
        for (const auto& part : p) {
            if (part == "..") {
                throw std::runtime_error("Path traversal rejected in shard path: " + rel);
            }
        }
    }

    static void pread_exact(int fd, void* dst, size_t nbytes, int64_t offset, const std::string& ctx) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t got = 0;
        while (got < nbytes) {
#ifdef _WIN32
            ssize_t r = ink::win32::pread_fd(fd, out + got, nbytes - got, offset + static_cast<int64_t>(got));
#else
            ssize_t r = ::pread(fd, out + got, nbytes - got, static_cast<off_t>(offset + static_cast<int64_t>(got)));
#endif
            if (r <= 0) throw std::runtime_error("pread failed for " + ctx);
            got += static_cast<size_t>(r);
        }
    }

    uint8_t* acquire_bounce() const {
        {
            std::lock_guard<std::mutex> lk(direct_->mu);
            if (!direct_->free_bounce.empty()) {
                void* p = direct_->free_bounce.back();
                direct_->free_bounce.pop_back();
                return static_cast<uint8_t*>(p);
            }
        }
        void* p = nullptr;
#ifdef _WIN32
        return nullptr;
#else
        if (::posix_memalign(&p, kDirectAlign, kDirectBounceBytes) != 0) return nullptr;
        return static_cast<uint8_t*>(p);
#endif
    }

    void release_bounce(uint8_t* p) const noexcept {
        if (p == nullptr) return;
        try {
            std::lock_guard<std::mutex> lk(direct_->mu);
            direct_->free_bounce.push_back(p);
        } catch (...) {
            std::free(p);
        }
    }

    /**
     * Copies the n bytes at off of an O_DIRECT descriptor into dst, one bounce-sized aligned window at
     * a time, and returns how many leading bytes were delivered: fewer than n only when the kernel
     * refuses the direct read (EINVAL), so the caller can finish the slice buffered.
     */
    size_t pread_direct_prefix(int fd_direct, uint8_t* bounce, void* dst, size_t n, off_t off,
                               const std::string& ctx) const {
#ifdef _WIN32
        (void)fd_direct; (void)bounce; (void)dst; (void)n; (void)off; (void)ctx;
        return 0;
#else
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            const uint64_t cur = static_cast<uint64_t>(off) + done;
            const size_t head = static_cast<size_t>(cur % kDirectAlign);
            const size_t take = std::min(n - done, kDirectBounceBytes - head);
            const DirectSpan sp = direct_read_span(cur, take, kDirectAlign);
            size_t got = 0;
            while (got < sp.head + take) {
                ssize_t r = ::pread(fd_direct, bounce + got, sp.len - got, static_cast<off_t>(sp.start + got));
                if (r < 0 && errno == EINTR) continue;
                if (r < 0 && errno == EINVAL && got == 0) return done;
                if (r <= 0) throw std::runtime_error("direct pread failed for " + ctx);
                got += static_cast<size_t>(r);
            }
            std::memcpy(out + done, bounce + sp.head, take);
            done += take;
            direct_->bytes.fetch_add(take, std::memory_order_relaxed);
        }
        return done;
#endif
    }

    size_t open_shard(const std::string& path, std::unordered_map<std::string, TensorMeta>& shard_meta) {
#ifdef _WIN32
        int fd = ::_open(path.c_str(), _O_RDONLY | _O_BINARY);
        if (fd < 0) throw std::runtime_error("Failed to open safetensors: " + path);

        struct __stat64 st_buf{};
        if (::_fstat64(fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode) || st_buf.st_size < 8) {
            ::_close(fd);
            throw std::runtime_error("Invalid safetensors file: " + path);
        }
        const size_t file_size = static_cast<size_t>(st_buf.st_size);

        uint64_t hlen = 0;
        if (ink::win32::pread_fd(fd, &hlen, 8, 0) != 8) {
            ::_close(fd);
            throw std::runtime_error("Failed to read safetensors header length: " + path);
        }
        if (hlen == 0 || hlen > kMaxHeaderBytes || hlen > file_size - 8) {
            ::_close(fd);
            throw std::runtime_error("Invalid safetensors header length in " + path);
        }

        const size_t data_base = 8 + static_cast<size_t>(hlen);
        const size_t data_size = file_size - data_base;

        void* mapped = ink::win32::mmap_readonly_fd(fd, file_size);
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open safetensors: " + path);

        struct stat st_buf{};
        if (::fstat(fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode) || st_buf.st_size < 8) {
            ::close(fd);
            throw std::runtime_error("Invalid safetensors file: " + path);
        }
        const size_t file_size = static_cast<size_t>(st_buf.st_size);

        uint64_t hlen = 0;
        if (::pread(fd, &hlen, 8, 0) != 8) {
            ::close(fd);
            throw std::runtime_error("Failed to read safetensors header length: " + path);
        }
        if (hlen == 0 || hlen > kMaxHeaderBytes || hlen > file_size - 8) {
            ::close(fd);
            throw std::runtime_error("Invalid safetensors header length in " + path);
        }

        const size_t data_base = 8 + static_cast<size_t>(hlen);
        const size_t data_size = file_size - data_base;

        void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            mapped = nullptr;
        }
#endif

        std::string hbuf;
        try {
            if (mapped != nullptr) {
                hbuf.assign(static_cast<const char*>(mapped) + 8, static_cast<size_t>(hlen));
            } else {
                hbuf.resize(static_cast<size_t>(hlen));
                pread_exact(fd, hbuf.data(), static_cast<size_t>(hlen), 8, path);
            }
            auto hdr = json::parse(hbuf);
            if (!hdr.is_object()) {
                throw std::runtime_error("Safetensors header is not a JSON object: " + path);
            }

            const size_t shard_idx = shards_.size();
            for (const auto& kv : hdr.obj) {
                if (kv.first == "__metadata__") continue;
                const auto& entry = kv.second;
                if (!entry.is_object() || !entry.contains("dtype") || !entry.contains("shape") ||
                    !entry.contains("data_offsets")) {
                    throw std::runtime_error("Malformed tensor entry '" + kv.first + "' in " + path);
                }
                const auto& shape_v = entry["shape"];
                const auto& offs_v = entry["data_offsets"];
                if (!shape_v.is_array() || !offs_v.is_array() || offs_v.arr.size() != 2) {
                    throw std::runtime_error("Malformed shape/data_offsets for '" + kv.first + "' in " + path);
                }
                int64_t s0_i = offs_v.arr[0].as_i64(-1);
                int64_t s1_i = offs_v.arr[1].as_i64(-1);
                if (s0_i < 0 || s1_i < 0 || s1_i < s0_i) {
                    throw std::runtime_error("Invalid data_offsets for '" + kv.first + "' in " + path);
                }
                const size_t s0 = static_cast<size_t>(s0_i);
                const size_t s1 = static_cast<size_t>(s1_i);
                if (s1 > data_size) {
                    throw std::runtime_error("Tensor '" + kv.first + "' exceeds file size in " + path);
                }

                TensorMeta m;
                m.dtype = entry["dtype"].as_str();
                m.offset = s0;
                m.nbytes = s1 - s0;
                m.shard_idx = shard_idx;

                size_t numel = 1;
                for (const auto& sv : shape_v.arr) {
                    int64_t d = sv.as_i64(-1);
                    if (d < 0) {
                        throw std::runtime_error("Negative shape dimension for '" + kv.first + "' in " + path);
                    }
                    m.shape.push_back(d);
                    if (d == 0) {
                        numel = 0;
                    } else if (numel > std::numeric_limits<size_t>::max() / static_cast<size_t>(d)) {
                        throw std::runtime_error("Shape overflow for '" + kv.first + "' in " + path);
                    } else {
                        numel *= static_cast<size_t>(d);
                    }
                }
                const size_t elem_sz = dtype_itemsize(m.dtype);
                if (elem_sz == 0) {
                    throw std::runtime_error("Unsupported safetensors dtype '" + m.dtype + "' for '" + kv.first + "' in " + path);
                }
                if (numel > std::numeric_limits<size_t>::max() / elem_sz || numel * elem_sz != m.nbytes) {
                    throw std::runtime_error("Tensor byte size mismatch for '" + kv.first + "' in " + path);
                }
                shard_meta.emplace(kv.first, std::move(m));
            }

            Shard sh;
            sh.fd = fd;
#ifdef __APPLE__
            int fd_nc = ::open(path.c_str(), O_RDONLY);
            if (fd_nc >= 0) {
                if (::fcntl(fd_nc, F_NOCACHE, 1) == 0) {
                    sh.fd_nocache = fd_nc;
                } else {
                    ::close(fd_nc);
                }
            }
#endif
#if defined(__linux__) && defined(O_DIRECT)
            sh.fd_direct = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
#endif
            sh.mapped = mapped;
            sh.file_size = file_size;
            sh.data_base = data_base;
            sh.path = path;
            shards_.push_back(std::move(sh));
            return shard_idx;
        } catch (...) {
#ifdef _WIN32
            if (mapped != nullptr) ink::win32::munmap_readonly(mapped, file_size);
            ::_close(fd);
#else
            if (mapped != nullptr) ::munmap(mapped, file_size);
            ::close(fd);
#endif
            throw;
        }
    }

public:
    SafetensorsFile() = default;
    ~SafetensorsFile() { close_all(); }
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    SafetensorsFile(SafetensorsFile&& other) noexcept
        : shards_(std::move(other.shards_)),
          meta_(std::move(other.meta_))
#ifndef WARPGRID_METAL
          ,
          gpu_allocs_(std::move(other.gpu_allocs_)),
          gpu_ptrs_(std::move(other.gpu_ptrs_))
#endif
    {
        other.shards_.clear();
        other.meta_.clear();
#ifndef WARPGRID_METAL
        other.gpu_allocs_.clear();
        other.gpu_ptrs_.clear();
#endif
        std::swap(direct_, other.direct_);
    }

    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept {
        if (this != &other) {
            close_all();
            shards_ = std::move(other.shards_);
            meta_ = std::move(other.meta_);
#ifndef WARPGRID_METAL
            gpu_allocs_ = std::move(other.gpu_allocs_);
            gpu_ptrs_ = std::move(other.gpu_ptrs_);
            other.gpu_allocs_.clear();
            other.gpu_ptrs_.clear();
#endif
            other.shards_.clear();
            other.meta_.clear();
            std::swap(direct_, other.direct_);
        }
        return *this;
    }

    void close_all() noexcept {
#if defined(WARPGRID_ROCM)
        for (void* p : gpu_allocs_) (void)hipFree(p);
        gpu_allocs_.clear();
        gpu_ptrs_.clear();
#elif !defined(WARPGRID_METAL)
        for (void* p : gpu_allocs_) cudaFree(p);
        gpu_allocs_.clear();
        gpu_ptrs_.clear();
#endif
        for (auto& sh : shards_) {
#ifdef _WIN32
            if (sh.mapped != nullptr && sh.file_size > 0) {
                ink::win32::munmap_readonly(sh.mapped, sh.file_size);
            }
            if (sh.fd >= 0) {
                ::_close(sh.fd);
            }
            if (sh.fd_nocache >= 0) {
                ::_close(sh.fd_nocache);
            }
            if (sh.fd_direct >= 0) {
                ::_close(sh.fd_direct);
            }
#else
            if (sh.mapped != nullptr && sh.file_size > 0) {
                ::munmap(sh.mapped, sh.file_size);
            }
            if (sh.fd >= 0) {
                ::close(sh.fd);
            }
            if (sh.fd_nocache >= 0) {
                ::close(sh.fd_nocache);
            }
            if (sh.fd_direct >= 0) {
                ::close(sh.fd_direct);
            }
#endif
        }
        shards_.clear();
        meta_.clear();
    }

    void open(const std::string& path) {
#ifdef _WIN32
        struct __stat64 st_buf{};
        if (::_stat64(path.c_str(), &st_buf) == 0 && S_ISDIR(st_buf.st_mode)) {
            open_dir(path);
            return;
        }
#else
        struct stat st_buf{};
        if (::stat(path.c_str(), &st_buf) == 0 && S_ISDIR(st_buf.st_mode)) {
            open_dir(path);
            return;
        }
#endif
        close_all();
        try {
            std::unordered_map<std::string, TensorMeta> shard_meta;
            open_shard(path, shard_meta);
            meta_ = std::move(shard_meta);
        } catch (...) {
            close_all();
            throw;
        }
    }

    void open_dir(const std::string& model_dir) {
        close_all();
        namespace fs = std::filesystem;
        const fs::path dir_path(model_dir);
        fs::path index_path = dir_path / "model.safetensors.index.json";
        std::error_code ec;
        if (!fs::is_regular_file(index_path, ec)) {
            fs::path consolidated = dir_path / "consolidated.safetensors.index.json";
            if (fs::is_regular_file(consolidated, ec)) {
                index_path = consolidated;
            }
        }
        if (fs::is_regular_file(index_path, ec)) {
            try {
                std::ifstream f(index_path);
                if (!f) throw std::runtime_error("Failed to open safetensors index: " + index_path.string());
                std::stringstream ss;
                ss << f.rdbuf();
                auto root = json::parse(ss.str());
                if (!root.is_object() || !root.contains("weight_map") || !root["weight_map"].is_object()) {
                    throw std::runtime_error("Invalid model.safetensors.index.json (missing weight_map): " + index_path.string());
                }
                const auto& wmap = root["weight_map"].obj;
                if (wmap.empty()) {
                    throw std::runtime_error("Empty weight_map in " + index_path.string());
                }

                const fs::path base_canon = fs::weakly_canonical(dir_path, ec);
                if (ec) {
                    throw std::runtime_error("Cannot resolve model directory: " + model_dir);
                }

                // Group tensors by validated shard path so each shard is opened/mmapped once.
                // Validate lexical path traversal and parent-directory canonical containment,
                // while allowing standard leaf-file symlinks (e.g., Hugging Face Hub snapshots
                // linking into sibling ../../blobs/<sha256>).
                std::unordered_map<std::string, std::vector<std::string>> shard_tensors;
                for (const auto& kv : wmap) {
                    const std::string& tname = kv.first;
                    const std::string& rel = kv.second.as_str();
                    validate_shard_relpath(rel);
                    fs::path rel_path(rel);
                    fs::path fname = rel_path.filename();
                    if (fname.empty() || fname == "." || fname == "..") {
                        throw std::runtime_error("Invalid shard filename in safetensors index: " + rel);
                    }
                    fs::path full = dir_path / rel_path;
                    fs::path parent_canon = fs::weakly_canonical(full.parent_path(), ec);
                    if (ec || !is_dir_within_or_equal(base_canon, parent_canon)) {
                        throw std::runtime_error("Shard path escapes model directory: " + rel);
                    }
                    fs::path validated_path = parent_canon / fname;
                    shard_tensors[validated_path.string()].push_back(tname);
                }

                for (const auto& skv : shard_tensors) {
                    std::unordered_map<std::string, TensorMeta> shard_meta;
                    open_shard(skv.first, shard_meta);
                    for (const std::string& tname : skv.second) {
                        auto it = shard_meta.find(tname);
                        if (it == shard_meta.end()) {
                            throw std::runtime_error("Tensor '" + tname + "' listed in index but missing from shard " + skv.first);
                        }
                        meta_.emplace(tname, std::move(it->second));
                    }
                }
                return;
            } catch (...) {
                close_all();
                throw;
            }
        }

        // Single-file fallback with highest priority (100% backward compatible).
        const fs::path single_01 = dir_path / "model-00001-of-00001.safetensors";
        if (fs::is_regular_file(single_01, ec)) {
            open(single_01.string());
            return;
        }

        // Index-free directory discovery: collect all *.safetensors files so companion expert shards
        // alongside model.safetensors (e.g., model.safetensors + model-experts-*.safetensors) are
        // loaded together, while standalone single-file checkpoints (including model.safetensors)
        // open directly.
        std::vector<fs::path> shard_files;
        if (fs::is_directory(dir_path, ec)) {
            for (const auto& entry : fs::directory_iterator(dir_path, ec)) {
                if (ec) break;
                std::error_code fec;
                if (!entry.is_regular_file(fec)) continue;
                const fs::path p = entry.path();
                if (p.extension() == ".safetensors") {
                    shard_files.push_back(p);
                }
            }
        }
        if (shard_files.size() == 1) {
            open(shard_files[0].string());
            return;
        }
        if (shard_files.size() > 1) {
            std::sort(shard_files.begin(), shard_files.end());
            try {
                for (const auto& sf : shard_files) {
                    std::unordered_map<std::string, TensorMeta> shard_meta;
                    open_shard(sf.string(), shard_meta);
                    for (auto& kv : shard_meta) {
                        auto [it, inserted] = meta_.emplace(kv.first, std::move(kv.second));
                        if (!inserted) {
                            throw std::runtime_error(
                                "Duplicate tensor '" + kv.first + "' found across safetensors shards: " +
                                shards_.at(it->second.shard_idx).path + " and " + sf.string());
                        }
                    }
                }
                return;
            } catch (...) {
                close_all();
                throw;
            }
        }
        throw std::runtime_error("No safetensors checkpoint found in directory: " + model_dir);
    }

    bool has(const std::string& name) const { return meta_.count(name) > 0; }
    const TensorMeta& info(const std::string& name) const {
        auto it = meta_.find(name);
        if (it == meta_.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }
    const TensorMeta& get(const std::string& name) const { return info(name); }

    size_t shard_count() const { return shards_.size(); }

    struct TensorFileSpan {
        size_t shard_idx = 0;
        off_t file_offset = 0;
        size_t nbytes = 0;
    };

    TensorFileSpan tensor_file_span(const std::string& name) const {
        const auto& m = info(name);
        const auto& sh = shards_.at(m.shard_idx);
        return {m.shard_idx, static_cast<off_t>(sh.data_base + m.offset), m.nbytes};
    }
    const std::unordered_map<std::string, TensorMeta>& tensors() const { return meta_; }

    size_t total_file_bytes() const {
        size_t total = 0;
        for (const auto& sh : shards_) total += sh.file_size;
        return total;
    }

    // Zero-copy pointer into mmap'd shard (returns nullptr if mmap was unavailable).
    const uint8_t* tensor_ptr(const std::string& name) const {
        const auto& m = info(name);
        const auto& sh = shards_.at(m.shard_idx);
        if (sh.mapped == nullptr) return nullptr;
        return static_cast<const uint8_t*>(sh.mapped) + sh.data_base + m.offset;
    }

#if defined(WARPGRID_ROCM)
    void* load_to_gpu(const std::string& name, std::vector<uint8_t>& host_scratch) {
        auto it = gpu_ptrs_.find(name);
        if (it != gpu_ptrs_.end()) return it->second;
        const auto& m = info(name);
        void* d_ptr = nullptr;
        hipError_t err = hipMalloc(&d_ptr, m.nbytes);
        if (err != hipSuccess) {
            throw std::runtime_error("hipMalloc failed for " + name + ": " + hipGetErrorString(err));
        }
        gpu_allocs_.push_back(d_ptr);
        gpu_ptrs_[name] = d_ptr;

        if (m.nbytes > 0) {
            if (host_scratch.size() < m.nbytes) host_scratch.resize(m.nbytes);
            pread_slice(name, 0, host_scratch.data(), m.nbytes);
            err = hipMemcpy(d_ptr, host_scratch.data(), m.nbytes, hipMemcpyHostToDevice);
            if (err != hipSuccess) {
                throw std::runtime_error("hipMemcpy failed for " + name + ": " + hipGetErrorString(err));
            }
        }
        return d_ptr;
    }
#elif !defined(WARPGRID_METAL)
    void* load_to_gpu(const std::string& name, std::vector<uint8_t>& host_scratch) {
        auto it = gpu_ptrs_.find(name);
        if (it != gpu_ptrs_.end()) return it->second;
        const auto& m = info(name);
        void* d_ptr = nullptr;
        cudaError_t err = cudaMalloc(&d_ptr, m.nbytes);
        if (err != cudaSuccess) {
            throw std::runtime_error("cudaMalloc failed for " + name + ": " + cudaGetErrorString(err));
        }
        gpu_allocs_.push_back(d_ptr);
        gpu_ptrs_[name] = d_ptr;

        if (m.nbytes > 0) {
            if (host_scratch.size() < m.nbytes) host_scratch.resize(m.nbytes);
            pread_slice(name, 0, host_scratch.data(), m.nbytes);
            err = cudaMemcpy(d_ptr, host_scratch.data(), m.nbytes, cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
                throw std::runtime_error("cudaMemcpy failed for " + name + ": " + cudaGetErrorString(err));
            }
        }
        return d_ptr;
    }

    /** Frees a buffer load_to_gpu returned and forgets its tensor; false when ptr is not one of them. */
    bool release_gpu(const void* ptr) {
        if (ptr == nullptr) return false;
        auto it = std::find(gpu_allocs_.begin(), gpu_allocs_.end(), ptr);
        if (it == gpu_allocs_.end()) return false;
        cudaFree(*it);
        gpu_allocs_.erase(it);
        for (auto m = gpu_ptrs_.begin(); m != gpu_ptrs_.end();) {
            if (m->second == ptr) m = gpu_ptrs_.erase(m);
            else ++m;
        }
        return true;
    }
#endif

    void read_slice(const std::string& name, size_t byte_offset, void* dst, size_t nbytes) const {
        const auto& m = info(name);
        if (byte_offset > m.nbytes || nbytes > m.nbytes - byte_offset) {
            throw std::runtime_error("Slice out of bounds for " + name);
        }
        if (nbytes == 0) return;
        const auto& sh = shards_.at(m.shard_idx);
        if (sh.mapped != nullptr) {
            std::memcpy(dst, static_cast<const uint8_t*>(sh.mapped) + sh.data_base + m.offset + byte_offset, nbytes);
        } else {
            pread_exact(sh.fd, dst, nbytes, static_cast<int64_t>(sh.data_base + m.offset + byte_offset), name);
        }
    }

    void pread_slice(const std::string& name, size_t byte_offset, void* dst, size_t nbytes) const {
        const auto& m = info(name);
        if (byte_offset > m.nbytes || nbytes > m.nbytes - byte_offset) {
            throw std::runtime_error("Slice out of bounds for " + name);
        }
        if (nbytes == 0) return;
        const auto& sh = shards_.at(m.shard_idx);
        pread_exact(sh.fd, dst, nbytes, static_cast<int64_t>(sh.data_base + m.offset + byte_offset), name);
    }

    bool slice_location(const std::string& name, size_t byte_offset, size_t nbytes,
                        int& out_fd, uint64_t& out_file_off) const noexcept {
        auto it = meta_.find(name);
        if (it == meta_.end()) return false;
        const auto& m = it->second;
        if (byte_offset > m.nbytes || nbytes > m.nbytes - byte_offset) return false;
        if (m.shard_idx >= shards_.size()) return false;
        const auto& sh = shards_[m.shard_idx];
        if (sh.fd < 0) return false;
        if (m.offset > sh.file_size) return false;
        uint64_t tensor_off = static_cast<uint64_t>(m.offset) + static_cast<uint64_t>(byte_offset);
        if (tensor_off < m.offset) return false;
        uint64_t file_off = static_cast<uint64_t>(sh.data_base) + tensor_off;
        if (file_off < sh.data_base) return false;
        if (file_off > sh.file_size || static_cast<uint64_t>(nbytes) > sh.file_size - file_off) return false;
        out_fd = sh.fd;
        out_file_off = file_off;
        return true;
    }

    struct ResolvedSlice {
        int fd = -1;
        int fd_nocache = -1;
        int fd_direct = -1;
        size_t shard_idx = 0;
        int64_t file_offset = 0;
        size_t nbytes = 0;
    };

    size_t num_shards() const { return shards_.size(); }
    const std::string& shard_path(size_t idx) const { return shards_.at(idx).path; }

    ResolvedSlice resolve(const std::string& name) const {
        const auto& m = info(name);
        const auto& sh = shards_.at(m.shard_idx);
        ResolvedSlice rs;
        rs.fd = sh.fd;
        rs.fd_nocache = (sh.fd_nocache >= 0) ? sh.fd_nocache : sh.fd;
        rs.fd_direct = sh.fd_direct;
        rs.shard_idx = m.shard_idx;
        rs.file_offset = static_cast<int64_t>(sh.data_base + m.offset);
        rs.nbytes = m.nbytes;
        return rs;
    }

    static void pread_resolved(const ResolvedSlice& rs, size_t byte_offset, void* dst, size_t nbytes, bool nocache = false) {
        if (byte_offset > rs.nbytes || nbytes > rs.nbytes - byte_offset) {
            throw std::runtime_error("Resolved slice out of bounds");
        }
        if (nbytes == 0) return;
        int use_fd = nocache ? rs.fd_nocache : rs.fd;
        pread_exact(use_fd, dst, nbytes, rs.file_offset + static_cast<int64_t>(byte_offset), "resolved_slice");
    }

    void pread_nocache_slice(const std::string& name, size_t byte_offset, void* dst, size_t nbytes) const {
        const auto& m = info(name);
        if (byte_offset > m.nbytes || nbytes > m.nbytes - byte_offset) {
            throw std::runtime_error("Slice out of bounds for " + name);
        }
        if (nbytes == 0) return;
        const auto& sh = shards_.at(m.shard_idx);
        int use_fd = (sh.fd_nocache >= 0) ? sh.fd_nocache : sh.fd;
        pread_exact(use_fd, dst, nbytes, static_cast<int64_t>(sh.data_base + m.offset + byte_offset), name);
    }

    /** One slice to read: nbytes of tensor `name` starting at byte_offset, written to dst. */
    struct SliceRequest {
        std::string name;
        size_t byte_offset = 0;
        void* dst = nullptr;
        size_t nbytes = 0;
    };

    /** Block-aligned file window [start, start + len) holding the n bytes at off, which begin head bytes into it. */
    struct DirectSpan {
        uint64_t start = 0;
        size_t len = 0;
        size_t head = 0;
    };

    static DirectSpan direct_read_span(uint64_t off, size_t n, size_t align) {
        DirectSpan sp;
        sp.start = off - off % align;
        sp.head = static_cast<size_t>(off - sp.start);
        sp.len = (sp.head + n + align - 1) / align * align;
        return sp;
    }

    /** True when at least one shard could be opened for O_DIRECT reads. */
    bool direct_io_available() const {
        for (const auto& sh : shards_) {
            if (sh.fd_direct >= 0) return true;
        }
        return false;
    }

    /** Payload bytes delivered through O_DIRECT reads since open (buffered fallbacks are not counted). */
    uint64_t direct_bytes_read() const { return direct_->bytes.load(std::memory_order_relaxed); }

    /**
     * Reads every slice with pread on up to max_threads threads (the caller is one of them),
     * bypassing the mapping so a cold read is one large I/O instead of a chain of page faults.
     * With direct set, slices of shards opened with O_DIRECT are read around the page cache through
     * reusable block-aligned bounce buffers, so a slice lands in RAM once; a shard or filesystem that
     * refuses O_DIRECT is read buffered instead. Zero-length requests are skipped without looking up
     * their tensor, so unused subtensors may carry an empty name. All other requests are bounds
     * checked before any read; if a helper thread cannot be started the remaining threads do its
     * share; the first read error is rethrown after all threads finish.
     */
    void pread_batch(const std::vector<SliceRequest>& reqs, int max_threads, bool direct = false) const {
        struct Job { int fd; int fd_direct; off_t off; void* dst; size_t n; const std::string* name; };
        std::vector<Job> jobs;
        jobs.reserve(reqs.size());
        for (const auto& r : reqs) {
            if (r.nbytes == 0) continue;
            const auto& m = info(r.name);
            if (r.byte_offset > m.nbytes || r.nbytes > m.nbytes - r.byte_offset) {
                throw std::runtime_error("Slice out of bounds for " + r.name);
            }
            const auto& sh = shards_.at(m.shard_idx);
            jobs.push_back({sh.fd, direct ? sh.fd_direct : -1,
                            static_cast<off_t>(sh.data_base + m.offset + r.byte_offset), r.dst, r.nbytes, &r.name});
        }
        if (jobs.empty()) return;
        const int nthreads = std::max(1, std::min(max_threads, static_cast<int>(jobs.size())));
        std::atomic<size_t> next{0};
        std::vector<std::exception_ptr> errors(static_cast<size_t>(nthreads));
        auto drain = [&](size_t worker) {
            uint8_t* bounce = nullptr;
            try {
                for (size_t i = next.fetch_add(1); i < jobs.size(); i = next.fetch_add(1)) {
                    const Job& j = jobs[i];
                    size_t done = 0;
                    if (j.fd_direct >= 0) {
                        if (bounce == nullptr) bounce = acquire_bounce();
                        if (bounce != nullptr) done = pread_direct_prefix(j.fd_direct, bounce, j.dst, j.n, j.off, *j.name);
                    }
                    if (done < j.n) {
                        pread_exact(j.fd, static_cast<uint8_t*>(j.dst) + done, j.n - done,
                                    j.off + static_cast<off_t>(done), *j.name);
                    }
                }
            } catch (...) {
                errors[worker] = std::current_exception();
                next.store(jobs.size());
            }
            release_bounce(bounce);
        };
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nthreads - 1));
        for (int t = 1; t < nthreads; ++t) {
            try {
                pool.emplace_back(drain, static_cast<size_t>(t));
            } catch (const std::system_error&) {
                break;
            }
        }
        drain(0);
        for (auto& th : pool) th.join();
        for (const auto& e : errors) {
            if (e) std::rethrow_exception(e);
        }
    }

    void advise_dontneed() const noexcept {
#ifndef _WIN32
        for (const auto& sh : shards_) {
            if (sh.mapped != nullptr && sh.file_size > 0) {
                ::madvise(sh.mapped, sh.file_size, MADV_DONTNEED);
            }
        }
#endif
    }

    void read_into(const std::string& name, void* dst, size_t dst_bytes) const {
        const auto& m = info(name);
        if (dst_bytes < m.nbytes) {
            throw std::runtime_error("Destination buffer too small for " + name);
        }
        read_slice(name, 0, dst, m.nbytes);
    }

    void load_to_host(const std::string& name, std::vector<uint8_t>& out) const {
        const auto& m = info(name);
        out.resize(m.nbytes);
        read_into(name, out.data(), out.size());
    }

    const std::unordered_map<std::string, TensorMeta>& all_meta() const { return meta_; }

    void enable_random_direct_io(const std::string& path) {
#ifdef __linux__
        if (shards_.empty()) return;
        auto& sh = shards_[0];
        if (sh.fd >= 0) ::posix_fadvise(sh.fd, 0, 0, POSIX_FADV_RANDOM);
        if (sh.fd_direct >= 0) {
            ::close(sh.fd_direct);
            sh.fd_direct = -1;
        }
        sh.fd_direct = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#else
        (void)path;
#endif
    }

    void enable_all_shards_direct_io() {
#ifdef __linux__
        for (auto& sh : shards_) {
            if (sh.fd_direct >= 0 || sh.path.empty()) continue;
            sh.fd_direct = ::open(sh.path.c_str(), O_RDONLY | O_DIRECT);
        }
#endif
    }

    int raw_fd() const { return shards_.empty() ? -1 : shards_[0].fd; }
    int direct_fd() const { return shards_.empty() ? -1 : shards_[0].fd_direct; }

    size_t tensor_abs_offset(const std::string& name) const {
        const auto& m = info(name);
        return shards_.at(m.shard_idx).data_base + m.offset;
    }

    void read_abs_slice(size_t abs_off, void* dst, size_t nbytes) const {
        if (shards_.empty()) throw std::runtime_error("SafetensorsFile not opened");
        const auto& sh = shards_[0];
        if (sh.fd_direct >= 0 && nbytes <= 4096u) {
            size_t aligned_off = abs_off & ~4095ull;
            size_t rel = abs_off - aligned_off;
            size_t aligned_len = (rel + nbytes + 4095ull) & ~4095ull;
            alignas(4096) uint8_t buf[8192];
            if (aligned_len <= sizeof(buf)) {
#ifdef _WIN32
                ssize_t r = ink::win32::pread_fd(sh.fd_direct, buf, aligned_len, static_cast<int64_t>(aligned_off));
#else
                ssize_t r = ::pread(sh.fd_direct, buf, aligned_len, static_cast<off_t>(aligned_off));
#endif
                if (r >= (ssize_t)(rel + nbytes)) {
                    std::memcpy(dst, buf + rel, nbytes);
                    return;
                }
            }
        }
        pread_exact(sh.fd, dst, nbytes, static_cast<int64_t>(abs_off), "abs_slice");
    }

    void evict_pages() const {
        advise_dontneed();
#ifdef __linux__
        for (const auto& sh : shards_) {
            if (sh.fd >= 0) ::posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
            if (sh.fd_nocache >= 0) ::posix_fadvise(sh.fd_nocache, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
    }
};

class ShardedSafetensors {
    SafetensorsFile file_;

public:
    ShardedSafetensors() = default;

    void open_dir(const std::string& dir) { file_.open_dir(dir); }
    bool has(const std::string& name) const { return file_.has(name); }
    const TensorMeta& info(const std::string& name) const { return file_.info(name); }
    void read_into(const std::string& name, void* dst, size_t dst_bytes) const {
        file_.read_into(name, dst, dst_bytes);
    }
    void read_slice(const std::string& name, size_t byte_off, void* dst, size_t nbytes) const {
        file_.read_slice(name, byte_off, dst, nbytes);
    }
    void evict_all_pages() const { file_.evict_pages(); }
    size_t num_shards() const { return file_.num_shards(); }
};
