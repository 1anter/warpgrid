#pragma once
// VkGgufBackend: Vulkan offload of the GenericTransformerModel projections (Q/K/V, O, gate/up, down and,
// when it fits, the LM head) straight from the mmap'd GGUF bytes.
//
// - Device: --vulkan-device <index | case-insensitive substring of the device name or vendor> ("intel",
//   "rtx", "amd", "llvmpipe", ...). Default: discrete GPU > integrated GPU > virtual > other; a software
//   rasterizer (llvmpipe / lavapipe / SwiftShader) only when named explicitly.
// - Budget: vram_budget_gb when > 0, else 70% of the largest DEVICE_LOCAL heap (and at most 90% of the
//   VK_EXT_memory_budget estimate); integrated / unified-memory devices are additionally capped at 50% of
//   host RAM, so the weight copies never push Linux into OOM.
// - upload(): F32 / Q4_0 / Q4_1 / Q8_0 / Q4_K / Q6_K matrices are copied verbatim (no requantization,
//   size padded to 4 bytes) while they fit the remaining budget and maxStorageBufferRange; anything else
//   returns -1 and the caller keeps that matrix on the CPU.
// - matmul() / matmul_group(): x[T, K] is uploaded once, 1..3 batched GEMMs (T on the dispatch z grid)
//   run in ONE VkBatch submit and the outputs come back through persistent staging buffers (device-local
//   scratch + host-visible staging on discrete GPUs, direct mapped access on unified memory): no
//   vkAllocateMemory per call once the scratch reached its high-water mark. Bias is added on the host.
// Thread-safe: every public call takes the backend mutex (the model also serializes its callers).
// Only compiled with -DWARPGRID_VULKAN (make NO_CUDA=1 VULKAN=1); the plain NO_CUDA build never sees it.
#include "../gguf_loader.hpp"
#include "vulkan_kernels.hpp"

#include <fcntl.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include "../win32_compat.hpp"
#else
#include <unistd.h>
#endif
#include <vector>

namespace ink {

namespace vkb {

using warpgrid::vulkan::DeviceInfo;

inline std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline bool is_software(const DeviceInfo& d) {
    return d.type == VK_PHYSICAL_DEVICE_TYPE_CPU || d.vendor == warpgrid::vulkan::Vendor::Software;
}

// discrete > integrated > virtual > other > software
inline int device_rank(const DeviceInfo& d) {
    if (is_software(d)) return 0;
    switch (d.type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
        default: return 1;
    }
}

// Resolves --vulkan-device. Empty / "auto": best hardware GPU (never a software rasterizer). An integer:
// that index. Anything else: devices whose name or vendor contains the (case-insensitive) string, best
// ranked first (a software device is fine here: it was named). Throws std::invalid_argument when nothing
// matches.
inline uint32_t pick_device(const std::vector<DeviceInfo>& devs, const std::string& spec_in) {
    if (devs.empty()) throw std::invalid_argument("no Vulkan device found");
    const std::string spec = lower(spec_in);
    auto better = [](const DeviceInfo& a, const DeviceInfo* b) {
        return !b || device_rank(a) > device_rank(*b) ||
               (device_rank(a) == device_rank(*b) && a.device_local_bytes > b->device_local_bytes);
    };
    const DeviceInfo* best = nullptr;
    if (spec.empty() || spec == "auto") {
        for (const auto& d : devs)
            if (!is_software(d) && better(d, best)) best = &d;
        if (!best)
            throw std::invalid_argument("no hardware Vulkan GPU found (only a software rasterizer); pass "
                                        "--vulkan-device llvmpipe to use it anyway");
        return best->index;
    }
    if (std::all_of(spec.begin(), spec.end(), [](unsigned char c) { return std::isdigit(c); })) {
        const unsigned long v = std::strtoul(spec.c_str(), nullptr, 10);
        for (const auto& d : devs)
            if (d.index == v) return d.index;
        throw std::invalid_argument("--vulkan-device index " + spec + " out of range (" + std::to_string(devs.size()) +
                                    " devices)");
    }
    for (const auto& d : devs) {
        const bool hit = lower(d.name).find(spec) != std::string::npos ||
                         lower(warpgrid::vulkan::vendor_name(d.vendor)).find(spec) != std::string::npos ||
                         (spec == "lavapipe" || spec == "software" || spec == "cpu" ? is_software(d) : false);
        if (hit && better(d, best)) best = &d;
    }
    if (!best) {
        std::string names;
        for (const auto& d : devs) names += (names.empty() ? "" : ", ") + std::to_string(d.index) + ":" + d.name;
        throw std::invalid_argument("--vulkan-device '" + spec_in + "' matches no device (" + names + ")");
    }
    return best->index;
}

// Weight budget in bytes coordinated with the host RAM envelope.
// host_envelope_bytes: remaining host RAM envelope (from --ram-budget or 70% of MemAvailable); 0 = uncoordinated.
// zero_copy_uma: true when UMA weights are imported zero-copy from mmap (VK_EXT_external_memory_host),
// eliminating the 2x host RAM duplication and unlocking ~85% of the host envelope instead of 50%.
inline uint64_t weight_budget_bytes(const DeviceInfo& d, double budget_gb, uint64_t host_envelope_bytes,
                                    bool zero_copy_uma = false) {
    uint64_t b;
    if (budget_gb > 0.0) {
        b = static_cast<uint64_t>(budget_gb * 1e9);
    } else {
        b = zero_copy_uma ? (d.device_local_bytes / 20 * 17) : (d.device_local_bytes / 10 * 7);
        if (d.device_local_budget > 0) b = std::min<uint64_t>(b, d.device_local_budget / 10 * 9);
    }
    const bool shares_ram = d.unified_memory || d.type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                            d.type == VK_PHYSICAL_DEVICE_TYPE_CPU;
    if (budget_gb <= 0.0 && shares_ram && host_envelope_bytes > 0) {
        const uint64_t uma_cap = zero_copy_uma ? ((host_envelope_bytes * 17ull) / 20ull) : (host_envelope_bytes / 2ull);
        b = std::min<uint64_t>(b, uma_cap);
    }
    if (d.device_local_bytes > 0) b = std::min<uint64_t>(b, d.device_local_bytes);
    return b;
}

/**
 * Bytes of the Vulkan budget the resident KV cache may take. A discrete GPU keeps a quarter of it; on a
 * device that shares host RAM the KV gets whatever the dense weights and the scratch reserve (budget / 16)
 * leave, and never less than that quarter.
 */
inline uint64_t resident_kv_cap_bytes(bool shares_ram, uint64_t budget, uint64_t dense_weight_bytes) {
    const uint64_t quarter = budget / 4;
    if (!shares_ram) return quarter;
    const uint64_t taken = dense_weight_bytes + budget / 16;
    return taken < budget ? std::max<uint64_t>(quarter, budget - taken) : quarter;
}

/**
 * Resident KV formats to try, widest first. want_q4 / want_q8 (--kv-int4 / --kv-q8) ask for that compression;
 * otherwise F32, then F16, Q8 and Q4, which the resident KV kernels accept only when head_dim is a multiple of
 * the 32-element block (can_quant) and kv_dim is even. force_f16 (--vulkan-kv-fp16) skips F32. Never empty: F32
 * is the last resort.
 */
inline std::vector<warpgrid::vulkan::VkKvFmt> resident_kv_candidates(bool can_quant, bool want_q4, bool want_q8,
                                                                      bool force_f16, bool even_kvd,
                                                                      bool disallow_q4 = false) {
    using F = warpgrid::vulkan::VkKvFmt;
    if (can_quant && want_q4) return disallow_q4 ? std::vector<F>{F::Q8} : std::vector<F>{F::Q4};
    if (can_quant && want_q8) return disallow_q4 ? std::vector<F>{F::Q8} : std::vector<F>{F::Q8, F::Q4};
    std::vector<F> out;
    if (!force_f16) out.push_back(F::F32);
    if (can_quant && even_kvd) out.push_back(F::F16);
    if (can_quant) {
        out.push_back(F::Q8);
        if (!disallow_q4) out.push_back(F::Q4);
    }
    if (out.empty()) out.push_back(F::F32);
    return out;
}

/**
 * Bytes the resident KV of format fmt may take: a share of the budget (a quarter for F32 and F16, a third for
 * Q8, two fifths for Q4) on a discrete GPU; on a device that shares host RAM, also whatever
 * resident_kv_cap_bytes leaves after weight_bytes. Never more than headroom.
 */
inline uint64_t resident_kv_budget(warpgrid::vulkan::VkKvFmt fmt, bool shares_ram, uint64_t budget, uint64_t headroom,
                                   uint64_t weight_bytes) {
    using F = warpgrid::vulkan::VkKvFmt;
    uint64_t cap = fmt == F::Q4 ? (budget * 2ull) / 5ull : (fmt == F::Q8 ? budget / 3ull : budget / 4ull);
    if (shares_ram) cap = std::max<uint64_t>(cap, resident_kv_cap_bytes(true, budget, weight_bytes));
    return std::min<uint64_t>(cap, headroom);
}

inline uint64_t host_ram_bytes() {
#ifdef _WIN32
    return ink::win32::total_ram_bytes();
#else
    const long pages = ::sysconf(_SC_PHYS_PAGES), psz = ::sysconf(_SC_PAGE_SIZE);
    return pages > 0 && psz > 0 ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(psz) : 0;
#endif
}

inline uint64_t host_available_ram_bytes() {
#ifdef _WIN32
    return ink::win32::available_ram_bytes();
#else
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        uint64_t avail = 0;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            char unit[16] = {};
            if (std::sscanf(line, "MemAvailable: %llu %15s", &kb, unit) == 2 && std::strcmp(unit, "kB") == 0) {
                avail = static_cast<uint64_t>(kb) * 1024ull;
                break;
            }
        }
        std::fclose(f);
        if (avail > 0) return avail;
    }
    return host_ram_bytes() / 2;
#endif
}

// Vulkan kernel for a GGUF tensor type, or false when the type / shape is not offloadable.
inline bool vk_format_of(uint32_t ggml_type, int64_t K, bool& is_f32, warpgrid::vulkan::GgufFmt& fmt) {
    using warpgrid::vulkan::GgufFmt;
    is_f32 = false;
    switch (ggml_type) {
        case gguf::GGML_F32: is_f32 = true; return K % 4 == 0;
        case gguf::GGML_F16: fmt = GgufFmt::F16; return K % 4 == 0;
        case gguf::GGML_Q4_0: fmt = GgufFmt::Q4_0; break;
        case gguf::GGML_Q4_1: fmt = GgufFmt::Q4_1; break;
        case gguf::GGML_Q8_0: fmt = GgufFmt::Q8_0; break;
        case gguf::GGML_Q2_K: fmt = GgufFmt::Q2_K; break;
        case gguf::GGML_Q4_K: fmt = GgufFmt::Q4_K; break;
        case gguf::GGML_Q5_K: fmt = GgufFmt::Q5_K; break;
        case gguf::GGML_Q6_K: fmt = GgufFmt::Q6_K; break;
        default: return false;
    }
    return K % warpgrid::vulkan::gguf_fmt_block_elems(fmt) == 0;
}

}  // namespace vkb

class VkGgufBackend {
public:
    VkGgufBackend() = default;
    ~VkGgufBackend() {
#ifndef _WIN32
        if (src_fd_ >= 0) ::close(src_fd_);
#endif
    }
    VkGgufBackend(const VkGgufBackend&) = delete;
    VkGgufBackend& operator=(const VkGgufBackend&) = delete;

    void init(const std::string& device_spec, double budget_gb, uint64_t host_envelope_bytes = 0) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        inst_ = std::make_unique<wv::Instance>("warpgrid-generic");
        const uint32_t idx = vkb::pick_device(inst_->devices(), device_spec);
        const wv::DeviceInfo& di = inst_->devices()[idx];
        ctx_ = std::make_unique<wv::VkContext>(*inst_, di);
        k_ = std::make_unique<wv::VkKernels>(*ctx_);
        batch_ = std::make_unique<wv::VkBatch>(*ctx_, 16);
        const uint64_t env = host_envelope_bytes > 0 ? host_envelope_bytes : (vkb::host_available_ram_bytes() * 7 / 10);
        budget_gb_ = budget_gb;
        host_env_ = env;
        budget_ = vkb::weight_budget_bytes(di, budget_gb, env, /*zero_copy_uma=*/false);
        // Scratch for activations comes out of the same pool (<= ~32 MiB at tmax=128); keep a 96 MiB reserve.
        reserve_ = std::min<uint64_t>(budget_ / 32, 96ull << 20);
        used_ = 0;
        zero_copy_bytes_ = 0;
        zero_copy_matrices_ = 0;
        zero_copy_uma_ = false;
        host_map_base_ = nullptr;
        host_map_end_ = 0;
        mats_.clear();
        imported_slices_.clear();
        if ((di.type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || di.unified_memory) &&
            di.vendor != wv::Vendor::Imagination) {
            prefill_min_t_ = 64;
        } else {
            prefill_min_t_ = 16;
        }
        if (k_) k_->prefill_min_t = static_cast<uint32_t>(prefill_min_t_);
    }

    int prefill_min_t() const { return k_ ? static_cast<int>(k_->effective_prefill_min_t()) : prefill_min_t_; }
    void set_prefill_min_t(int t) {
        prefill_min_t_ = std::max(0, t);
        if (k_) k_->prefill_min_t = static_cast<uint32_t>(prefill_min_t_);
    }

    // Attach an existing page-aligned host weight mapping (such as a read-only mmap'd GGUF file)
    // for zero-copy UMA GPU execution via VK_EXT_external_memory_host. Only activates on unified-memory
    // devices (Intel/AMD iGPU/APU); discrete GPUs keep copying weights to fast device-local VRAM.
    // Returns true if zero-copy import succeeded. Caller must keep [base, base + file_size) alive
    // until this VkGgufBackend is destroyed.
    bool attach_host_mapping(const uint8_t* base, size_t file_size, bool page_backed_mmap = true) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_ || !base || file_size == 0) return false;
        const wv::DeviceInfo& di = ctx_->info();
        if (!di.unified_memory || !ctx_->has_ext_memory_host()) return false;

        const uint64_t align = std::max<uint64_t>(4096ull, di.min_imported_host_ptr_align);
        if ((align & (align - 1)) != 0) return false;
        if ((reinterpret_cast<uintptr_t>(base) % align) != 0) return false;

        uint64_t safe_end = 0;
        if (page_backed_mmap) {
#ifdef _WIN32
            const uint64_t page_sz = 4096ull;
#else
            const long psz = ::sysconf(_SC_PAGE_SIZE);
            const uint64_t page_sz = (psz > 0) ? static_cast<uint64_t>(psz) : 4096ull;
#endif
            if (align <= page_sz) {
                safe_end = ((static_cast<uint64_t>(file_size) + align - 1ull) / align) * align;
            } else {
                safe_end = (static_cast<uint64_t>(file_size) / align) * align;
            }
        } else {
            safe_end = (static_cast<uint64_t>(file_size) / align) * align;
        }
        if (safe_end < align) return false;

        const uint64_t max_range = std::min<uint64_t>(di.max_storage_buffer_range, 1ull << 30);
        const uint64_t chunk_bytes = (max_range / align) * align;
        if (chunk_bytes < align) return false;

        std::vector<ImportedSlice> slices;
        try {
            for (uint64_t off = 0; off < safe_end; off += chunk_bytes) {
                const uint64_t len = std::min<uint64_t>(chunk_bytes, safe_end - off);
                auto buf = std::make_unique<wv::VkBuf>(wv::VkBuf::import_host_readonly(*ctx_, base + off, len));
                slices.push_back(ImportedSlice{off, len, std::move(buf)});
            }
        } catch (const std::exception&) {
            return false;  // Driver rejected host-pointer import: fall back cleanly to copy path.
        }
        if (slices.empty()) return false;

        imported_slices_ = std::move(slices);
        host_map_base_ = base;
        host_map_end_ = safe_end;
        zero_copy_uma_ = true;
        // Recompute UMA budget now that weights do not duplicate host RAM.
        budget_ = vkb::weight_budget_bytes(di, budget_gb_, host_env_, /*zero_copy_uma=*/true);
        reserve_ = std::min<uint64_t>(budget_ / 32, 96ull << 20);
        return true;
    }

    /**
     * Registers the file behind a read-only mapping [base, base + len) of weights. Later uploads of a matrix
     * inside that mapping read it from the file sequentially instead of copying from the mapping, which avoids
     * page faults when the cached file has been evicted; on a device that shares host RAM the uploaded range is
     * then dropped from the page cache so the file copy does not compete with the device copy.
     */
    void set_weight_source(const std::string& path, const uint8_t* base, size_t len) {
        std::lock_guard<std::mutex> lk(mu_);
#ifdef _WIN32
        (void)path; (void)base; (void)len;
        src_fd_ = -1;
        src_base_ = nullptr;
        src_len_ = 0;
#else
        if (src_fd_ >= 0) ::close(src_fd_);
        src_fd_ = -1;
        src_base_ = nullptr;
        src_len_ = 0;
        if (!base || len == 0) return;
        src_fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (src_fd_ < 0) return;
        src_base_ = base;
        src_len_ = len;
#endif
    }

    /** Matrix bytes uploaded by reading the registered weight file. */
    uint64_t file_upload_bytes() const { return file_upload_bytes_.load(std::memory_order_relaxed); }

    bool ready() const { return ctx_ != nullptr; }
    bool can_zero_copy_uma() const {
        return ctx_ != nullptr && ctx_->info().unified_memory && ctx_->has_ext_memory_host();
    }
    bool shares_host_ram() const {
        if (!ctx_) return false;
        const auto& d = ctx_->info();
        return d.unified_memory || d.type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
               d.type == VK_PHYSICAL_DEVICE_TYPE_CPU;
    }
    bool zero_copy_uma() const { return zero_copy_uma_; }
    const std::string& device_name() const { return ctx_->info().name; }
    const warpgrid::vulkan::DeviceInfo& device_info() const { return ctx_->info(); }
    uint64_t budget_bytes() const { return budget_; }
    bool resident_kv_fp16() const { return res_cfg_.kv_fmt == warpgrid::vulkan::VkKvFmt::F16; }
    uint64_t reserve_bytes() const { return reserve_; }
    uint64_t allocated_bytes() const { return used_; }
    uint64_t zero_copy_bytes() const { return zero_copy_bytes_; }
    uint64_t resident_bytes() const { return used_ + zero_copy_bytes_; }
    uint64_t remaining_bytes() const {
        const uint64_t total = used_ + zero_copy_bytes_;
        return budget_ > total + reserve_ ? (budget_ - total - reserve_) : 0;
    }
    int resident_matrices() const { return static_cast<int>(mats_.size()); }
    int zero_copy_matrices() const { return zero_copy_matrices_; }
    int resident_layers() const { return resident_layers_; }
    bool resident_has_head() const { return resident_layers_ > 0 && out_norm_id_ >= 0 && out_mat_id_ >= 0; }
    int resident_max_seq() const { return res_cfg_.max_kv_seq; }
    warpgrid::vulkan::VkKvFmt resident_kv_fmt() const { return res_cfg_.kv_fmt; }
    uint64_t resident_submits() const { return resident_submits_.load(std::memory_order_relaxed); }
    void reset_resident_submits() { resident_submits_.store(0, std::memory_order_relaxed); }

    /**
     * Sync a contiguous token range [start_pos, start_pos + count) for resident layer `layer` between host
     * FP32 buffers (layout [count, num_kv_heads * head_dim]) and the GPU KV pool (F32, F16, Q8 or Q4). Used to
     * hydrate GPU KV on RadixPrefixCache / SSD hits and mirror completed 64-token blocks back for OpenAIServer sharing.
     */
    void upload_kv_range(int layer, int start_pos, int count, const float* k_src, const float* v_src) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_ || layer < 0 || layer >= resident_layers_ || count <= 0 ||
            start_pos < 0 || start_pos > res_cfg_.max_kv_seq || count > res_cfg_.max_kv_seq - start_pos)
            throw std::invalid_argument("VkGgufBackend::upload_kv_range: invalid range");
        const uint64_t kvd = static_cast<uint64_t>(res_cfg_.num_kv_heads) * static_cast<uint64_t>(res_cfg_.head_dim);
        const uint64_t tok_bytes = wv::kv_token_bytes(res_cfg_.kv_fmt, kvd);
        const uint64_t off = static_cast<uint64_t>(start_pos) * tok_bytes;
        const uint64_t bytes = static_cast<uint64_t>(count) * tok_bytes;
        if (res_cfg_.kv_fmt == wv::VkKvFmt::F16) {
            const uint64_t n = static_cast<uint64_t>(count) * kvd;
            std::vector<uint16_t> kh(n), vh(n);
            for (uint64_t i = 0; i < n; ++i) {
                kh[i] = gguf::f32_to_fp16(k_src[i]);
                vh[i] = gguf::f32_to_fp16(v_src[i]);
            }
            kv_k_[static_cast<size_t>(layer)].upload(kh.data(), bytes, off);
            kv_v_[static_cast<size_t>(layer)].upload(vh.data(), bytes, off);
            return;
        }
        if (res_cfg_.kv_fmt == wv::VkKvFmt::F32) {
            kv_k_[static_cast<size_t>(layer)].upload(k_src, bytes, off);
            kv_v_[static_cast<size_t>(layer)].upload(v_src, bytes, off);
            return;
        }
        const uint64_t elems = static_cast<uint64_t>(count) * kvd;
        std::vector<uint32_t> qk(bytes / 4), qv(bytes / 4);
        if (res_cfg_.kv_fmt == wv::VkKvFmt::Q8) {
            wv::quantize_kv_q8(k_src, elems, qk.data());
            wv::quantize_kv_q8(v_src, elems, qv.data());
        } else {
            wv::quantize_kv_q4(k_src, elems, qk.data());
            wv::quantize_kv_q4(v_src, elems, qv.data());
        }
        kv_k_[static_cast<size_t>(layer)].upload(qk.data(), bytes, off);
        kv_v_[static_cast<size_t>(layer)].upload(qv.data(), bytes, off);
    }
    void download_kv_range(int layer, int start_pos, int count, float* k_dst, float* v_dst) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_ || layer < 0 || layer >= resident_layers_ || count <= 0 ||
            start_pos < 0 || start_pos > res_cfg_.max_kv_seq || count > res_cfg_.max_kv_seq - start_pos)
            throw std::invalid_argument("VkGgufBackend::download_kv_range: invalid range");
        const uint64_t kvd = static_cast<uint64_t>(res_cfg_.num_kv_heads) * static_cast<uint64_t>(res_cfg_.head_dim);
        const uint64_t tok_bytes = wv::kv_token_bytes(res_cfg_.kv_fmt, kvd);
        const uint64_t off = static_cast<uint64_t>(start_pos) * tok_bytes;
        const uint64_t bytes = static_cast<uint64_t>(count) * tok_bytes;
        if (res_cfg_.kv_fmt == wv::VkKvFmt::F16) {
            const uint64_t n = static_cast<uint64_t>(count) * kvd;
            std::vector<uint16_t> kh(n), vh(n);
            kv_k_[static_cast<size_t>(layer)].download(kh.data(), bytes, off);
            kv_v_[static_cast<size_t>(layer)].download(vh.data(), bytes, off);
            for (uint64_t i = 0; i < n; ++i) {
                k_dst[i] = gguf::fp16_to_f32(kh[i]);
                v_dst[i] = gguf::fp16_to_f32(vh[i]);
            }
            return;
        }
        if (res_cfg_.kv_fmt == wv::VkKvFmt::F32) {
            kv_k_[static_cast<size_t>(layer)].download(k_dst, bytes, off);
            kv_v_[static_cast<size_t>(layer)].download(v_dst, bytes, off);
            return;
        }
        const uint64_t elems = static_cast<uint64_t>(count) * kvd;
        std::vector<uint32_t> qk(bytes / 4), qv(bytes / 4);
        kv_k_[static_cast<size_t>(layer)].download(qk.data(), bytes, off);
        kv_v_[static_cast<size_t>(layer)].download(qv.data(), bytes, off);
        if (res_cfg_.kv_fmt == wv::VkKvFmt::Q8) {
            wv::dequantize_kv_q8(qk.data(), elems, k_dst);
            wv::dequantize_kv_q8(qv.data(), elems, v_dst);
        } else {
            wv::dequantize_kv_q4(qk.data(), elems, k_dst);
            wv::dequantize_kv_q4(qv.data(), elems, v_dst);
        }
    }

    // Upload a 1D fp32 vector (norm weights, biases, RoPE freq pairs). Returns vec id >= 0 or -1.
    int upload_vec(const std::vector<float>& v) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_ || v.empty()) return -1;
        const uint64_t raw = static_cast<uint64_t>(v.size()) * 4;
        if (used_ + zero_copy_bytes_ + raw + reserve_ > budget_) return -1;
        try {
            auto buf = std::make_unique<wv::VkBuf>(*ctx_, raw);
            buf->upload(v);
            used_ += raw;
            vecs_.push_back(std::move(buf));
            return static_cast<int>(vecs_.size()) - 1;
        } catch (const std::exception&) {
            return -1;
        }
    }

    int upload_raw_buf(const uint8_t* data, uint64_t raw) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_ || !data || raw == 0) return -1;
        const uint64_t padded = (raw + 31ull) & ~15ull;
        if (padded > ctx_->info().max_storage_buffer_range) return -1;
        if (used_ + zero_copy_bytes_ + padded + reserve_ > budget_) return -1;
        try {
            auto buf = std::make_unique<wv::VkBuf>(*ctx_, padded);
            if (!upload_from_source(*buf, data, raw)) {
                for (uint64_t off = 0; off < raw; off += kUploadChunk)
                    buf->upload(data + off, std::min(kUploadChunk, raw - off), off);
            }
            used_ += padded;
            raw_bufs_.push_back(std::move(buf));
            return static_cast<int>(raw_bufs_.size()) - 1;
        } catch (const std::exception&) {
            return -1;
        }
    }

    bool supports_gemma4_resident() const {
        if (!k_) return false;
        using K = warpgrid::vulkan::spirv::Kernel;
        return k_->has_pipeline(K::add_scale_f32) &&
               k_->has_pipeline(K::softcap_f32) &&
               k_->has_pipeline(K::moe_topk_softmax_f32) &&
               k_->has_pipeline(K::gemv_moe_q4_0_gate_up_gelu) &&
               k_->has_pipeline(K::gemv_moe_q4_0_down_acc);
    }

    struct Gemma4ResidentConfig {
        int hidden_size = 0, intermediate_size = 0, expert_intermediate = 0;
        int num_heads = 0, num_experts = 0, num_experts_used = 0;
        int max_kv_heads = 0, max_head_dim = 0;
        int max_kv_seq = 0, sliding_window = 1024;
        int vocab_size = 0;
        int num_layers = 0;
        int ple_dim = 0;
        float rms_eps = 1e-6f;
        float final_logit_softcapping = 30.0f;
    };

    struct Gemma4ResidentLayerDesc {
        int wq = -1, wk = -1, wv = -1, wo = -1;
        int wg = -1, wu = -1, wd = -1, wrouter = -1;
        int attn_norm = -1, post_attn_norm = -1, q_norm = -1, k_norm = -1;
        int ffn_norm = -1, post_ffn_norm_1 = -1, pre_ffn_norm_2 = -1;
        int post_ffn_norm_2 = -1, post_ffn_norm = -1;
        int router_scale = -1, down_exps_scale = -1;
        int gu_banks[4] = {-1, -1, -1, -1};
        int dn_banks[2] = {-1, -1};
        bool gu_is_q2_k = false;
        bool is_moe = true;
        bool has_kv = true;
        int kv_source = -1;
        int inp_gate = -1, ple_proj = -1, post_norm = -1;
        int num_kv_heads = 0, head_dim = 0, rope_dim = 0, sliding_window = 0;
        bool is_swa = true;
        float layer_output_scale = 1.0f;
    };

    bool resident_gemma4_active() const { return g4_resident_layers_ > 0; }
    int resident_gemma4_layers() const { return g4_resident_layers_; }
    bool resident_gemma4_has_head() const { return g4_resident_layers_ > 0 && out_norm_id_ >= 0 && out_mat_id_ >= 0; }

    int setup_resident_gemma4(const Gemma4ResidentConfig& cfg,
                              const std::vector<Gemma4ResidentLayerDesc>& descs,
                              const std::vector<double>& inv_freq_swa,
                              const std::vector<double>& inv_freq_global,
                              int out_norm_id, int out_mat_id) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        g4_resident_layers_ = 0;
        g4_layers_.clear();
        kv_k_.clear();
        kv_v_.clear();
        out_norm_id_ = -1;
        out_mat_id_ = -1;
        if (!ctx_ || !supports_gemma4_resident() || descs.empty() || cfg.max_kv_seq <= 0) return 0;

        auto upload_freqs = [&](const std::vector<double>& inv, wv::VkBuf& dst) -> bool {
            std::vector<float> fr(inv.size() * 2);
            for (size_t i = 0; i < inv.size(); ++i) {
                fr[2 * i] = static_cast<float>(inv[i]);
                fr[2 * i + 1] = static_cast<float>(inv[i] - static_cast<double>(fr[2 * i]));
            }
            try {
                dst = wv::VkBuf(*ctx_, fr.size() * 4);
                dst.upload(fr);
                return true;
            } catch (const std::exception&) {
                return false;
            }
        };
        if (!upload_freqs(inv_freq_swa, g4_rope_swa_) || !upload_freqs(inv_freq_global, g4_rope_global_)) return 0;

        std::vector<float> ones(static_cast<size_t>(cfg.max_head_dim), 1.0f);
        try {
            g4_ones_hd_ = wv::VkBuf(*ctx_, ones.size() * 4);
            g4_ones_hd_.upload(ones);
        } catch (const std::exception&) {
            return 0;
        }

        for (size_t l = 0; l < descs.size(); ++l) {
            const auto& d = descs[l];
            if (d.wq < 0 || d.wo < 0 || d.wg < 0 || d.wu < 0 || d.wd < 0 ||
                d.attn_norm < 0 || d.post_attn_norm < 0 || d.q_norm < 0 ||
                d.ffn_norm < 0 || d.post_ffn_norm < 0) {
                break;
            }
            if (d.has_kv && (d.wk < 0 || d.k_norm < 0)) break;
            if (d.is_moe && (d.wrouter < 0 || d.post_ffn_norm_1 < 0 || d.pre_ffn_norm_2 < 0 ||
                             d.post_ffn_norm_2 < 0 || d.router_scale < 0 || d.down_exps_scale < 0 ||
                             d.gu_banks[0] < 0 || d.gu_banks[1] < 0 || d.gu_banks[2] < 0 || d.gu_banks[3] < 0 ||
                             d.dn_banks[0] < 0 || d.dn_banks[1] < 0)) {
                break;
            }
            if (!d.has_kv) {
                if (d.kv_source < 0 || d.kv_source >= (int)kv_k_.size() || !kv_k_[(size_t)d.kv_source].handle()) break;
                kv_k_.push_back(wv::VkBuf{});
                kv_v_.push_back(wv::VkBuf{});
                g4_layers_.push_back(d);
                continue;
            }
            auto next_pow2_u64 = [](uint64_t v) {
                uint64_t p = 1;
                while (p < v) p <<= 1;
                return p;
            };
            const uint64_t kv_dim = static_cast<uint64_t>(d.num_kv_heads) * static_cast<uint64_t>(d.head_dim);
            const uint64_t kv_slots = (d.is_swa && d.sliding_window > 0)
                ? next_pow2_u64(static_cast<uint64_t>(d.sliding_window) + 64ull)
                : static_cast<uint64_t>(cfg.max_kv_seq);
            const uint64_t kv_one_bytes = kv_slots * wv::kv_token_bytes(wv::VkKvFmt::Q4, kv_dim);
            if (kv_one_bytes == 0 || kv_one_bytes > ctx_->info().max_storage_buffer_range) break;
            if (used_ + zero_copy_bytes_ + 2 * kv_one_bytes + reserve_ > budget_) break;
            try {
                wv::VkBuf bk(*ctx_, kv_one_bytes);
                wv::VkBuf bv(*ctx_, kv_one_bytes);
                kv_k_.push_back(std::move(bk));
                kv_v_.push_back(std::move(bv));
                used_ += 2 * kv_one_bytes;
                auto dc = d;
                dc.kv_source = static_cast<int>(l);
                g4_layers_.push_back(dc);
            } catch (const std::exception&) {
                break;
            }
        }
        g4_resident_layers_ = static_cast<int>(g4_layers_.size());
        if (g4_resident_layers_ == 0) return 0;
        g4_cfg_ = cfg;
        if (g4_resident_layers_ == (int)descs.size() && out_norm_id >= 0 && out_mat_id >= 0) {
            out_norm_id_ = out_norm_id;
            out_mat_id_ = out_mat_id;
        }
        uint32_t extra = 0;
        if (out_mat_id_ >= 0 && !mats_[static_cast<size_t>(out_mat_id_)]->slices.empty()) {
            extra += static_cast<uint32_t>(mats_[static_cast<size_t>(out_mat_id_)]->slices.size()) * 16u;
        }
        const uint32_t need_dispatches = std::max<uint32_t>(2048u, static_cast<uint32_t>(g4_resident_layers_) * 40u + extra + 64u);
        res_batch_ = std::make_unique<wv::VkBatch>(*ctx_, need_dispatches);
        return g4_resident_layers_;
    }

    bool forward_resident_gemma4(const float* x_in, float* x_out, float* logits_out, int T, int start_pos,
                                 bool compute_last_logits, bool compute_all_logits = false,
                                 const float* ple_in = nullptr) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_ || g4_resident_layers_ <= 0 || T <= 0)
            throw std::runtime_error("VkGgufBackend::forward_resident_gemma4: not configured");
        if (start_pos < 0 || start_pos + T > g4_cfg_.max_kv_seq)
            throw std::runtime_error("VkGgufBackend::forward_resident_gemma4: position exceeds GPU KV capacity");

        const uint32_t D = static_cast<uint32_t>(g4_cfg_.hidden_size);
        const uint32_t I = static_cast<uint32_t>(g4_cfg_.intermediate_size);
        const uint32_t Ie = static_cast<uint32_t>(g4_cfg_.expert_intermediate);
        const uint32_t Hq = static_cast<uint32_t>(g4_cfg_.num_heads);
        const uint32_t E = static_cast<uint32_t>(g4_cfg_.num_experts);
        const uint32_t K_top = static_cast<uint32_t>(g4_cfg_.num_experts_used);
        const uint32_t max_qd = Hq * static_cast<uint32_t>(g4_cfg_.max_head_dim);
        const uint32_t max_kvd = static_cast<uint32_t>(g4_cfg_.max_kv_heads) * static_cast<uint32_t>(g4_cfg_.max_head_dim);
        const uint32_t V = static_cast<uint32_t>(g4_cfg_.vocab_size);
        const uint32_t gu_epb = E / 4u;
        const uint32_t dn_epb = E / 2u;

        const wv::DeviceInfo& di = ctx_->info();
        const uint64_t max_tok_bytes = std::max<uint64_t>({uint64_t(D), uint64_t(I), uint64_t(max_qd), uint64_t(K_top) * Ie}) * 4ull;
        const int tmax = static_cast<int>(std::max<uint64_t>(
            1, std::min<uint64_t>({compute_all_logits ? 16ull : 64ull, uint64_t(di.max_wg_count[1]), uint64_t(di.max_wg_count[2]),
                                   di.max_storage_buffer_range / std::max<uint64_t>(1, max_tok_bytes)})));

        auto dispatch_gemv = [&](int mat_id, wv::BufView xv, wv::BufView yv, bool acc, uint32_t tc) {
            dispatch_mat(*res_batch_, *mats_[static_cast<size_t>(mat_id)], xv, yv, acc, tc);
        };

        bool produced_logits = false;
        for (int t0 = 0; t0 < T; t0 += tmax) {
            const uint32_t tc = static_cast<uint32_t>(std::min(tmax, T - t0));
            const bool is_last_chunk = (t0 + (int)tc == T);
            const bool do_all_head = compute_all_logits && out_norm_id_ >= 0 && out_mat_id_ >= 0 && logits_out != nullptr &&
                                     (uint64_t(tc) * V * 4ull <= di.max_storage_buffer_range);
            const bool do_head = do_all_head ||
                                 (compute_last_logits && is_last_chunk && out_norm_id_ >= 0 && out_mat_id_ >= 0 && logits_out != nullptr);

            const uint64_t xb = uint64_t(tc) * D * 4ull;
            const uint64_t max_qb = uint64_t(tc) * max_qd * 4ull;
            const uint64_t max_kvb = uint64_t(tc) * max_kvd * 4ull;
            const uint64_t ib = uint64_t(tc) * I * 4ull;
            const uint64_t rb = E > 0 ? uint64_t(tc) * E * 4ull : 64ull;
            const uint64_t kb = K_top > 0 ? uint64_t(tc) * K_top * 4ull : 64ull;
            const uint64_t mab = (K_top > 0 && Ie > 0) ? uint64_t(tc) * K_top * Ie * 4ull : 64ull;
            const uint32_t P = static_cast<uint32_t>(std::max(0, g4_cfg_.ple_dim));
            const uint64_t ple_layer_b = P > 0 ? uint64_t(tc) * P * 4ull : 0ull;
            const uint64_t ple_total_b = ple_layer_b * static_cast<uint64_t>(g4_resident_layers_);

            ensure(rx_, xb, false);
            ensure(rxn_, xb, false);
            ensure(rq_, max_qb, false);
            ensure(rk_, max_kvb, false);
            ensure(rv_, max_kvb, false);
            ensure(ratt_, max_qb, false);
            ensure(rg_, ib, false);
            ensure(ru_, ib, false);
            ensure(ract_, ib, false);
            ensure(g4_proj_, xb, false);
            ensure(g4_mlp_, xb, false);
            ensure(g4_moe_out_, xb, false);
            if (E > 0) {
                ensure(g4_rlog_, rb, false);
                ensure(g4_tids_, kb, false);
                ensure(g4_tw_, kb, false);
                ensure(g4_mact_, mab, false);
            }
            if (P > 0 && ple_in) {
                ensure(g4_ple_, ple_total_b, false);
                ensure(g4_ple_g_, ple_layer_b, false);
                if (!g4_ple_.host_mapped()) ensure(g4_sple_, ple_total_b, true);
                float* pdst = static_cast<float*>(g4_ple_.host_mapped() ? g4_ple_.mapped() : g4_sple_.mapped());
                const size_t Ltot = static_cast<size_t>(g4_cfg_.num_layers > 0 ? g4_cfg_.num_layers : g4_resident_layers_);
                for (int l = 0; l < g4_resident_layers_; ++l) {
                    float* pl = pdst + size_t(l) * size_t(tc) * P;
                    for (uint32_t ti = 0; ti < tc; ++ti) {
                        const float* src = ple_in + ((size_t(t0 + ti) * Ltot) + size_t(l)) * P;
                        std::memcpy(pl + size_t(ti) * P, src, size_t(P) * 4u);
                    }
                }
            }
            if (!rx_.host_mapped()) ensure(rsx_, xb, true);
            if (do_head) {
                const uint64_t lb = uint64_t(do_all_head ? tc : 1u) * V * 4ull;
                ensure(rlog_, lb, false);
                if (!rlog_.host_mapped()) ensure(rslog_, lb, true);
            }

            if (rx_.host_mapped()) {
                std::memcpy(rx_.mapped(), x_in + size_t(t0) * D, xb);
            } else {
                std::memcpy(rsx_.mapped(), x_in + size_t(t0) * D, xb);
            }

            res_batch_->begin();
            if (!rx_.host_mapped()) {
                res_batch_->copy(rsx_, rx_, xb);
                res_batch_->barrier();
            }
            if (P > 0 && ple_in && !g4_ple_.host_mapped()) {
                res_batch_->copy(g4_sple_, g4_ple_, ple_total_b);
                res_batch_->barrier();
            }

            const wv::BufView vx(rx_, 0, xb), vxn(rxn_, 0, xb);
            const wv::BufView vproj(g4_proj_, 0, xb), vmlp(g4_mlp_, 0, xb), vmoe(g4_moe_out_, 0, xb);
            const wv::BufView vg(rg_, 0, ib), vu(ru_, 0, ib), vact(ract_, 0, ib);
            const uint32_t chunk_pos = static_cast<uint32_t>(start_pos + t0);

            for (int l = 0; l < g4_resident_layers_; ++l) {
                const auto& ld = g4_layers_[static_cast<size_t>(l)];
                const uint32_t Hkv = static_cast<uint32_t>(ld.num_kv_heads);
                const uint32_t hd = static_cast<uint32_t>(ld.head_dim);
                const uint32_t qd = Hq * hd;
                const uint32_t kvd = Hkv * hd;
                const uint64_t qb = uint64_t(tc) * qd * 4ull;
                const uint64_t kvb = uint64_t(tc) * kvd * 4ull;
                const wv::BufView vq(rq_, 0, qb), vk(rk_, 0, kvb), vv(rv_, 0, kvb), vatt(ratt_, 0, qb);
                const wv::BufView vones(g4_ones_hd_, 0, uint64_t(hd) * 4ull);
                const uint32_t win = ld.is_swa ? static_cast<uint32_t>(ld.sliding_window) : 0u;
                uint32_t kv_ring = 0u;
                if (win > 0u) {
                    kv_ring = 1u;
                    while (kv_ring < win + 64u) kv_ring <<= 1u;
                }
                const wv::VkBuf& rbuf = ld.is_swa ? g4_rope_swa_ : g4_rope_global_;
                const size_t kvs = static_cast<size_t>(ld.kv_source >= 0 ? ld.kv_source : l);

                k_->rmsnorm(*res_batch_, vx, *vecs_[static_cast<size_t>(ld.attn_norm)], vxn, tc, D, g4_cfg_.rms_eps);
                res_batch_->barrier();

                dispatch_gemv(ld.wq, vxn, vq, false, tc);
                if (ld.has_kv) {
                    dispatch_gemv(ld.wk, vxn, vk, false, tc);
                    if (ld.wv >= 0) dispatch_gemv(ld.wv, vxn, vv, false, tc);
                }
                res_batch_->barrier();

                if (ld.has_kv && ld.wv < 0) {
                    res_batch_->copy(rk_, rv_, kvb);
                    res_batch_->barrier();
                }

                k_->rmsnorm(*res_batch_, vq, *vecs_[static_cast<size_t>(ld.q_norm)], vq, tc * Hq, hd, g4_cfg_.rms_eps);
                if (ld.has_kv) {
                    k_->rmsnorm(*res_batch_, vk, *vecs_[static_cast<size_t>(ld.k_norm)], vk, tc * Hkv, hd, g4_cfg_.rms_eps);
                    k_->rmsnorm(*res_batch_, vv, vones, vv, tc * Hkv, hd, g4_cfg_.rms_eps);
                }
                res_batch_->barrier();

                k_->rope_batch(*res_batch_, vq, rbuf, chunk_pos, hd, Hq, static_cast<uint32_t>(ld.rope_dim), true, 1.0f, tc);
                if (ld.has_kv) {
                    k_->rope_batch(*res_batch_, vk, rbuf, chunk_pos, hd, Hkv, static_cast<uint32_t>(ld.rope_dim), true, 1.0f, tc);
                }
                res_batch_->barrier();

                if (ld.has_kv) {
                    k_->kv_write(*res_batch_, vk, vv, kv_k_[kvs], kv_v_[kvs],
                                 chunk_pos, kvd, tc, wv::VkKvFmt::Q4, kv_ring);
                    res_batch_->barrier();
                }

                k_->attn_causal(*res_batch_, vq, kv_k_[kvs], kv_v_[kvs], vatt,
                                chunk_pos, Hq, Hkv, hd, win, 1.0f, tc, wv::VkKvFmt::Q4, kv_ring);
                res_batch_->barrier();

                dispatch_gemv(ld.wo, vatt, vproj, false, tc);
                res_batch_->barrier();

                k_->rmsnorm(*res_batch_, vproj, *vecs_[static_cast<size_t>(ld.post_attn_norm)], vproj, tc, D, g4_cfg_.rms_eps);
                res_batch_->barrier();

                k_->add_scale(*res_batch_, vx, vproj, vx, tc * D, 1.0f);
                res_batch_->barrier();

                if (ld.is_moe) {
                    const wv::BufView vrlog(g4_rlog_, 0, rb), vtids(g4_tids_, 0, kb), vtw(g4_tw_, 0, kb), vmact(g4_mact_, 0, mab);
                    k_->rmsnorm(*res_batch_, vx, *vecs_[static_cast<size_t>(ld.ffn_norm)], vxn, tc, D, g4_cfg_.rms_eps);
                    k_->rmsnorm(*res_batch_, vx, *vecs_[static_cast<size_t>(ld.router_scale)], vproj, tc, D, g4_cfg_.rms_eps);
                    k_->rmsnorm(*res_batch_, vx, *vecs_[static_cast<size_t>(ld.pre_ffn_norm_2)], vmlp, tc, D, g4_cfg_.rms_eps);
                    res_batch_->barrier();

                    dispatch_gemv(ld.wg, vxn, vg, false, tc);
                    dispatch_gemv(ld.wu, vxn, vu, false, tc);
                    dispatch_gemv(ld.wrouter, vproj, vrlog, false, tc);
                    res_batch_->barrier();

                    k_->gelu_mul(*res_batch_, vg, vu, vact, tc * I);
                    k_->moe_topk_softmax(*res_batch_, vrlog, *vecs_[static_cast<size_t>(ld.down_exps_scale)], vtids, vtw, E, K_top, tc);
                    res_batch_->barrier();

                    dispatch_gemv(ld.wd, vact, vproj, false, tc);
                    if (ld.gu_is_q2_k) {
                        k_->gemv_moe_q2_k_gate_up_gelu(
                            *res_batch_,
                            *raw_bufs_[static_cast<size_t>(ld.gu_banks[0])],
                            *raw_bufs_[static_cast<size_t>(ld.gu_banks[1])],
                            *raw_bufs_[static_cast<size_t>(ld.gu_banks[2])],
                            *raw_bufs_[static_cast<size_t>(ld.gu_banks[3])],
                            vmlp, vtids, vmact, Ie, D, K_top, gu_epb, tc);
                    } else {
                        k_->gemv_moe_q4_0_gate_up_gelu(
                            *res_batch_,
                            *raw_bufs_[static_cast<size_t>(ld.gu_banks[0])],
                            *raw_bufs_[static_cast<size_t>(ld.gu_banks[1])],
                            *raw_bufs_[static_cast<size_t>(ld.gu_banks[2])],
                            *raw_bufs_[static_cast<size_t>(ld.gu_banks[3])],
                            vmlp, vtids, vmact, Ie, D, K_top, gu_epb, tc);
                    }
                    res_batch_->barrier();

                    k_->rmsnorm(*res_batch_, vproj, *vecs_[static_cast<size_t>(ld.post_ffn_norm_1)], vmlp, tc, D, g4_cfg_.rms_eps);
                    k_->gemv_moe_q4_0_down_acc(
                        *res_batch_,
                        *raw_bufs_[static_cast<size_t>(ld.dn_banks[0])],
                        *raw_bufs_[static_cast<size_t>(ld.dn_banks[1])],
                        vmact, vtids, vtw, vmoe, D, Ie, K_top, dn_epb, tc);
                    res_batch_->barrier();

                    k_->rmsnorm(*res_batch_, vmoe, *vecs_[static_cast<size_t>(ld.post_ffn_norm_2)], vmoe, tc, D, g4_cfg_.rms_eps);
                    res_batch_->barrier();

                    k_->add_scale(*res_batch_, vmlp, vmoe, vproj, tc * D, 1.0f);
                    res_batch_->barrier();

                    k_->rmsnorm(*res_batch_, vproj, *vecs_[static_cast<size_t>(ld.post_ffn_norm)], vproj, tc, D, g4_cfg_.rms_eps);
                    res_batch_->barrier();

                    k_->add_scale(*res_batch_, vx, vproj, vx, tc * D, ld.layer_output_scale);
                    res_batch_->barrier();
                } else {
                    k_->rmsnorm(*res_batch_, vx, *vecs_[static_cast<size_t>(ld.ffn_norm)], vxn, tc, D, g4_cfg_.rms_eps);
                    res_batch_->barrier();

                    dispatch_gemv(ld.wg, vxn, vg, false, tc);
                    dispatch_gemv(ld.wu, vxn, vu, false, tc);
                    res_batch_->barrier();

                    k_->gelu_mul(*res_batch_, vg, vu, vact, tc * I);
                    res_batch_->barrier();

                    dispatch_gemv(ld.wd, vact, vproj, false, tc);
                    res_batch_->barrier();

                    k_->rmsnorm(*res_batch_, vproj, *vecs_[static_cast<size_t>(ld.post_ffn_norm)], vproj, tc, D, g4_cfg_.rms_eps);
                    res_batch_->barrier();

                    if (P > 0 && ple_in && ld.inp_gate >= 0 && ld.ple_proj >= 0 && ld.post_norm >= 0) {
                        k_->add_scale(*res_batch_, vx, vproj, vx, tc * D, 1.0f);
                        res_batch_->barrier();

                        const wv::BufView vpg(g4_ple_g_, 0, ple_layer_b);
                        const wv::BufView vple(g4_ple_, uint64_t(l) * ple_layer_b, ple_layer_b);
                        dispatch_gemv(ld.inp_gate, vx, vpg, false, tc);
                        res_batch_->barrier();

                        k_->gelu_mul(*res_batch_, vpg, vple, vpg, tc * P);
                        res_batch_->barrier();

                        dispatch_gemv(ld.ple_proj, vpg, vproj, false, tc);
                        res_batch_->barrier();

                        k_->rmsnorm(*res_batch_, vproj, *vecs_[static_cast<size_t>(ld.post_norm)], vproj, tc, D, g4_cfg_.rms_eps);
                        res_batch_->barrier();

                        k_->add_scale(*res_batch_, vx, vproj, vx, tc * D, ld.layer_output_scale);
                        res_batch_->barrier();
                    } else {
                        k_->add_scale(*res_batch_, vx, vproj, vx, tc * D, ld.layer_output_scale);
                        res_batch_->barrier();
                    }
                }
            }

            if (do_head) {
                const uint32_t n_head_toks = do_all_head ? tc : 1u;
                const uint64_t lb = uint64_t(n_head_toks) * V * 4ull;
                k_->rmsnorm(*res_batch_, vx, *vecs_[static_cast<size_t>(out_norm_id_)], vxn, tc, D, g4_cfg_.rms_eps);
                res_batch_->barrier();
                const wv::BufView vlog(rlog_, 0, lb);
                if (do_all_head) {
                    dispatch_gemv(out_mat_id_, vxn, vlog, false, tc);
                } else {
                    const uint64_t last_off = uint64_t(tc - 1) * D * 4ull;
                    const uint64_t align = std::max<uint64_t>(1, di.min_storage_offset_align);
                    if (last_off % align == 0) {
                        const wv::BufView vxn_last(rxn_, last_off, uint64_t(D) * 4ull);
                        dispatch_gemv(out_mat_id_, vxn_last, vlog, false, 1);
                    } else {
                        res_batch_->copy(rxn_, rx_, uint64_t(D) * 4ull, last_off, 0);
                        res_batch_->barrier();
                        const wv::BufView vxn0(rx_, 0, uint64_t(D) * 4ull);
                        dispatch_gemv(out_mat_id_, vxn0, vlog, false, 1);
                    }
                }
                if (!rlog_.host_mapped()) {
                    res_batch_->barrier();
                    res_batch_->copy(rlog_, rslog_, lb);
                }
            } else if (!rx_.host_mapped() && x_out) {
                res_batch_->copy(rx_, rsx_, xb);
            }

            res_batch_->end();
            res_batch_->submit_wait();
            resident_submits_.fetch_add(1, std::memory_order_relaxed);

            if (do_head) {
                const float* src = static_cast<const float*>(rlog_.host_mapped() ? rlog_.mapped() : rslog_.mapped());
                if (do_all_head) {
                    std::memcpy(logits_out + size_t(t0) * V, src, size_t(tc) * V * 4);
                } else {
                    std::memcpy(logits_out, src, size_t(V) * 4);
                }
                produced_logits = true;
            } else if (x_out) {
                const float* src = static_cast<const float*>(rx_.host_mapped() ? rx_.mapped() : rsx_.mapped());
                std::memcpy(x_out + size_t(t0) * D, src, xb);
            }
        }
        return produced_logits;
    }

    struct ResidentConfig {
        int hidden_size = 0, intermediate_size = 0;
        int num_heads = 0, num_kv_heads = 0, head_dim = 0;
        int rope_dim = 0;
        bool rope_neox = false;
        float rope_mscale = 1.0f;
        int no_rope_layer_step = 0;
        int sliding_window = 0;
        float rms_eps = 1e-6f;
        int vocab_size = 0;
        int max_kv_seq = 0;
        warpgrid::vulkan::VkKvFmt kv_fmt = warpgrid::vulkan::VkKvFmt::F32;
        bool has_qkv_bias = false;
        bool use_gelu = false;
        float attn_scale = 0.0f;
    };
    struct ResidentLayerDesc {
        int wq = -1, wk = -1, wv = -1, wo = -1, wg = -1, wu = -1, wd = -1;
        int attn_norm = -1, ffn_norm = -1;
        int bq = -1, bk = -1, bv = -1;
        int q_norm = -1, k_norm = -1;
    };

    /**
     * Configure full-layer GPU residency for the longest contiguous prefix [0 .. resident_layers) whose
     * weights, norms AND KV cache (rc.kv_fmt: F32, F16, Q8 or Q4) fit inside the remaining Vulkan budget.
     * Returns resident_layers.
     */
    int setup_resident(const ResidentConfig& rc, const std::vector<ResidentLayerDesc>& descs,
                       const std::vector<double>& inv_freq, int out_norm_id, int out_mat_id) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        resident_layers_ = 0;
        res_layers_.clear();
        kv_k_.clear();
        kv_v_.clear();
        out_norm_id_ = -1;
        out_mat_id_ = -1;
        if (!ctx_ || descs.empty() || rc.max_kv_seq <= 0) return 0;
        const warpgrid::vulkan::VkKvFmt eff_kv_fmt =
            (rc.kv_fmt == wv::VkKvFmt::Q4 && rc.has_qkv_bias) ? wv::VkKvFmt::Q8 : rc.kv_fmt;
        const int max_hd = (eff_kv_fmt == wv::VkKvFmt::Q4) ? (int)wv::spirv::kAttnMaxHeadDim : 256;
        if (rc.head_dim % 4 != 0 || rc.head_dim > max_hd) return 0;
        if (eff_kv_fmt != wv::VkKvFmt::F32 && (rc.head_dim % (int)wv::spirv::kKvQuantBlockElems) != 0) return 0;
        if (rc.num_kv_heads <= 0 || rc.num_heads % rc.num_kv_heads != 0) return 0;

        // Upload double-split (hi, lo) RoPE frequency table (preserves YaRN/linear/Llama-3 scaling).
        std::vector<float> fr(inv_freq.size() * 2);
        for (size_t i = 0; i < inv_freq.size(); ++i) {
            fr[2 * i] = static_cast<float>(inv_freq[i]);
            fr[2 * i + 1] = static_cast<float>(inv_freq[i] - static_cast<double>(fr[2 * i]));
        }
        try {
            rope_freqs_buf_ = wv::VkBuf(*ctx_, fr.size() * 4);
            rope_freqs_buf_.upload(fr);
        } catch (const std::exception&) {
            return 0;
        }

        const uint64_t kv_dim = static_cast<uint64_t>(rc.num_kv_heads) * static_cast<uint64_t>(rc.head_dim);
        const uint64_t kv_one_bytes = static_cast<uint64_t>(rc.max_kv_seq) * wv::kv_token_bytes(eff_kv_fmt, kv_dim);
        if (kv_one_bytes == 0 || kv_one_bytes > ctx_->info().max_storage_buffer_range) return 0;

        for (size_t l = 0; l < descs.size(); ++l) {
            const auto& d = descs[l];
            if (d.wq < 0 || d.wk < 0 || d.wv < 0 || d.wo < 0 || d.wg < 0 || d.wu < 0 || d.wd < 0 ||
                d.attn_norm < 0 || d.ffn_norm < 0) {
                break;
            }
            if (used_ + zero_copy_bytes_ + 2 * kv_one_bytes + reserve_ > budget_) break;
            try {
                wv::VkBuf bk(*ctx_, kv_one_bytes);
                wv::VkBuf bv(*ctx_, kv_one_bytes);
                kv_k_.push_back(std::move(bk));
                kv_v_.push_back(std::move(bv));
                used_ += 2 * kv_one_bytes;
                res_layers_.push_back(d);
            } catch (const std::exception&) {
                break;
            }
        }
        resident_layers_ = static_cast<int>(res_layers_.size());
        if (resident_layers_ == 0) return 0;
        res_cfg_ = rc;
        res_cfg_.kv_fmt = eff_kv_fmt;
        if (resident_layers_ == (int)descs.size() && out_norm_id >= 0 && out_mat_id >= 0) {
            out_norm_id_ = out_norm_id;
            out_mat_id_ = out_mat_id;
        }
        uint32_t extra_slice_dispatches = 0;
        for (const auto& ld : res_layers_) {
            for (int mid : {ld.wq, ld.wk, ld.wv, ld.wo, ld.wg, ld.wu, ld.wd}) {
                if (mid >= 0 && !mats_[static_cast<size_t>(mid)]->slices.empty()) {
                    extra_slice_dispatches += static_cast<uint32_t>(mats_[static_cast<size_t>(mid)]->slices.size());
                }
            }
        }
        if (out_mat_id_ >= 0 && !mats_[static_cast<size_t>(out_mat_id_)]->slices.empty()) {
            extra_slice_dispatches += static_cast<uint32_t>(mats_[static_cast<size_t>(out_mat_id_)]->slices.size());
        }
        res_has_sliced_layer_ = false;
        for (const auto& ld : res_layers_) {
            for (int mid : {ld.wq, ld.wk, ld.wv, ld.wo, ld.wg, ld.wu, ld.wd}) {
                if (mid >= 0 && !mats_[static_cast<size_t>(mid)]->slices.empty()) res_has_sliced_layer_ = true;
            }
        }
        const uint32_t need_dispatches = std::max<uint32_t>(
            1024u, static_cast<uint32_t>(resident_layers_) * 24u + extra_slice_dispatches + 64u);
        res_batch_ = std::make_unique<wv::VkBatch>(*ctx_, need_dispatches);
        return resident_layers_;
    }

    // Execute all `resident_layers_` in ONE VkBatch submit per chunk (1 submit/token during decode!).
    // If compute_last_logits && resident_has_head(), also computes output_norm + lm_head for the last token
    // of the final chunk directly on GPU and writes logits_out[vocab_size]; otherwise writes x_out[T * D].
    // Returns true if logits_out was produced on GPU.
    bool forward_resident(const float* x_in, float* x_out, float* logits_out, int T, int start_pos,
                          bool compute_last_logits) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_ || resident_layers_ <= 0 || T <= 0)
            throw std::runtime_error("VkGgufBackend::forward_resident: not configured");
        if (start_pos < 0 || start_pos + T > res_cfg_.max_kv_seq)
            throw std::runtime_error("VkGgufBackend::forward_resident: position exceeds GPU KV capacity");

        const uint32_t D = static_cast<uint32_t>(res_cfg_.hidden_size);
        const uint32_t I = static_cast<uint32_t>(res_cfg_.intermediate_size);
        const uint32_t Hq = static_cast<uint32_t>(res_cfg_.num_heads);
        const uint32_t Hkv = static_cast<uint32_t>(res_cfg_.num_kv_heads);
        const uint32_t hd = static_cast<uint32_t>(res_cfg_.head_dim);
        const uint32_t qd = Hq * hd;
        const uint32_t kvd = Hkv * hd;
        const uint32_t V = static_cast<uint32_t>(res_cfg_.vocab_size);
        const float attn_scale = (res_cfg_.attn_scale > 0.0f) ? res_cfg_.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd)));

        const wv::DeviceInfo& di = ctx_->info();
        const uint64_t max_tok_bytes = std::max<uint64_t>({uint64_t(D), uint64_t(I), uint64_t(qd)}) * 4ull;
        const int tmax = res_has_sliced_layer_ ? 1 : static_cast<int>(std::max<uint64_t>(
            1, std::min<uint64_t>({128ull, uint64_t(di.max_wg_count[1]), uint64_t(di.max_wg_count[2]),
                                   di.max_storage_buffer_range / std::max<uint64_t>(1, max_tok_bytes)})));

        auto dispatch_gemv = [&](int mat_id, wv::BufView xv, wv::BufView yv, bool acc, uint32_t tc) {
            const Mat& m = *mats_[static_cast<size_t>(mat_id)];
            dispatch_mat(*res_batch_, m, xv, yv, acc, tc);
        };

        bool produced_logits = false;
        for (int t0 = 0; t0 < T; t0 += tmax) {
            const uint32_t tc = static_cast<uint32_t>(std::min(tmax, T - t0));
            const bool is_last_chunk = (t0 + (int)tc == T);
            const bool do_head = compute_last_logits && is_last_chunk && out_norm_id_ >= 0 && out_mat_id_ >= 0 && logits_out != nullptr;
            const uint64_t xb = uint64_t(tc) * D * 4ull;
            const uint64_t qb = uint64_t(tc) * qd * 4ull;
            const uint64_t kvb = uint64_t(tc) * kvd * 4ull;
            const uint64_t ib = uint64_t(tc) * I * 4ull;

            ensure(rx_, xb, false);
            ensure(rxn_, xb, false);
            ensure(rq_, qb, false);
            ensure(rk_, kvb, false);
            ensure(rv_, kvb, false);
            ensure(ratt_, qb, false);
            ensure(rg_, ib, false);
            ensure(ru_, ib, false);
            ensure(ract_, ib, false);
            if (!rx_.host_mapped()) ensure(rsx_, xb, true);
            if (do_head) {
                const uint64_t lb = uint64_t(V) * 4ull;
                ensure(rlog_, lb, false);
                if (!rlog_.host_mapped()) ensure(rslog_, lb, true);
            }

            if (rx_.host_mapped()) {
                std::memcpy(rx_.mapped(), x_in + size_t(t0) * D, xb);
            } else {
                std::memcpy(rsx_.mapped(), x_in + size_t(t0) * D, xb);
            }

            res_batch_->begin();
            if (!rx_.host_mapped()) {
                res_batch_->copy(rsx_, rx_, xb);
                res_batch_->barrier();
            }

            const wv::BufView vx(rx_, 0, xb), vxn(rxn_, 0, xb);
            const wv::BufView vq(rq_, 0, qb), vk(rk_, 0, kvb), vv(rv_, 0, kvb), vatt(ratt_, 0, qb);
            const wv::BufView vg(rg_, 0, ib), vu(ru_, 0, ib), vact(ract_, 0, ib);
            const uint32_t chunk_pos = static_cast<uint32_t>(start_pos + t0);

            for (int l = 0; l < resident_layers_; ++l) {
                const auto& ld = res_layers_[static_cast<size_t>(l)];
                k_->rmsnorm(*res_batch_, vx, *vecs_[static_cast<size_t>(ld.attn_norm)], vxn, tc, D, res_cfg_.rms_eps);
                res_batch_->barrier();

                dispatch_gemv(ld.wq, vxn, vq, false, tc);
                dispatch_gemv(ld.wk, vxn, vk, false, tc);
                dispatch_gemv(ld.wv, vxn, vv, false, tc);
                res_batch_->barrier();

                if (ld.bq >= 0 || ld.bk >= 0 || ld.bv >= 0) {
                    if (ld.bq >= 0) k_->add_bias(*res_batch_, vq, *vecs_[static_cast<size_t>(ld.bq)], qd, tc);
                    if (ld.bk >= 0) k_->add_bias(*res_batch_, vk, *vecs_[static_cast<size_t>(ld.bk)], kvd, tc);
                    if (ld.bv >= 0) k_->add_bias(*res_batch_, vv, *vecs_[static_cast<size_t>(ld.bv)], kvd, tc);
                    res_batch_->barrier();
                }

                if (ld.q_norm >= 0 || ld.k_norm >= 0) {
                    if (ld.q_norm >= 0) k_->rmsnorm(*res_batch_, vq, *vecs_[static_cast<size_t>(ld.q_norm)], vq, tc * Hq, hd, res_cfg_.rms_eps);
                    if (ld.k_norm >= 0) k_->rmsnorm(*res_batch_, vk, *vecs_[static_cast<size_t>(ld.k_norm)], vk, tc * Hkv, hd, res_cfg_.rms_eps);
                    res_batch_->barrier();
                }

                const bool use_rope = !(res_cfg_.no_rope_layer_step > 0 && ((l + 1) % res_cfg_.no_rope_layer_step == 0));
                if (use_rope) {
                    k_->rope_batch(*res_batch_, vq, rope_freqs_buf_, chunk_pos, hd, Hq,
                                   static_cast<uint32_t>(res_cfg_.rope_dim), res_cfg_.rope_neox, res_cfg_.rope_mscale, tc);
                    k_->rope_batch(*res_batch_, vk, rope_freqs_buf_, chunk_pos, hd, Hkv,
                                   static_cast<uint32_t>(res_cfg_.rope_dim), res_cfg_.rope_neox, res_cfg_.rope_mscale, tc);
                    res_batch_->barrier();
                }

                k_->kv_write(*res_batch_, vk, vv, kv_k_[static_cast<size_t>(l)], kv_v_[static_cast<size_t>(l)],
                             chunk_pos, kvd, tc, res_cfg_.kv_fmt);
                res_batch_->barrier();

                k_->attn_causal(*res_batch_, vq, kv_k_[static_cast<size_t>(l)], kv_v_[static_cast<size_t>(l)], vatt,
                                chunk_pos, Hq, Hkv, hd, static_cast<uint32_t>(res_cfg_.sliding_window), attn_scale, tc,
                                res_cfg_.kv_fmt);
                res_batch_->barrier();

                dispatch_gemv(ld.wo, vatt, vx, true, tc);
                res_batch_->barrier();

                k_->rmsnorm(*res_batch_, vx, *vecs_[static_cast<size_t>(ld.ffn_norm)], vxn, tc, D, res_cfg_.rms_eps);
                res_batch_->barrier();

                dispatch_gemv(ld.wg, vxn, vg, false, tc);
                dispatch_gemv(ld.wu, vxn, vu, false, tc);
                res_batch_->barrier();

                if (res_cfg_.use_gelu) k_->gelu_mul(*res_batch_, vg, vu, vact, tc * I);
                else k_->silu_mul(*res_batch_, vg, vu, vact, tc * I);
                res_batch_->barrier();

                dispatch_gemv(ld.wd, vact, vx, true, tc);
                res_batch_->barrier();
            }

            if (do_head) {
                const uint64_t last_off = uint64_t(tc - 1) * D * 4ull;
                k_->rmsnorm(*res_batch_, vx, *vecs_[static_cast<size_t>(out_norm_id_)], vxn, tc, D, res_cfg_.rms_eps);
                res_batch_->barrier();
                const uint64_t align = std::max<uint64_t>(1, di.min_storage_offset_align);
                if (last_off % align == 0) {
                    const wv::BufView vxn_last(rxn_, last_off, uint64_t(D) * 4ull);
                    const wv::BufView vlog(rlog_, 0, uint64_t(V) * 4ull);
                    dispatch_gemv(out_mat_id_, vxn_last, vlog, false, 1);
                } else {
                    res_batch_->copy(rxn_, rx_, uint64_t(D) * 4ull, last_off, 0);
                    res_batch_->barrier();
                    const wv::BufView vxn0(rx_, 0, uint64_t(D) * 4ull);
                    const wv::BufView vlog(rlog_, 0, uint64_t(V) * 4ull);
                    dispatch_gemv(out_mat_id_, vxn0, vlog, false, 1);
                }
                if (!rlog_.host_mapped()) {
                    res_batch_->barrier();
                    res_batch_->copy(rlog_, rslog_, uint64_t(V) * 4ull);
                }
            } else if (!rx_.host_mapped() && x_out) {
                res_batch_->copy(rx_, rsx_, xb);
            }

            res_batch_->end();
            res_batch_->submit_wait();
            resident_submits_.fetch_add(1, std::memory_order_relaxed);

            if (do_head) {
                const float* src = static_cast<const float*>(rlog_.host_mapped() ? rlog_.mapped() : rslog_.mapped());
                std::memcpy(logits_out, src, size_t(V) * 4);
                produced_logits = true;
            } else if (x_out) {
                const float* src = static_cast<const float*>(rx_.host_mapped() ? rx_.mapped() : rsx_.mapped());
                std::memcpy(x_out + size_t(t0) * D, src, xb);
            }
        }
        return produced_logits;
    }

    // Uploads one [N, K] GGUF matrix (row-major rows of `row_bytes`) verbatim. Returns its id (>= 0), or -1
    // when the type / shape is not supported, it does not fit the remaining budget or a single storage
    // binding, or the allocation fails: the caller then keeps the matrix on the CPU.
    int upload(uint32_t ggml_type, const uint8_t* data, int64_t K, int64_t N) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_ || !data || K <= 0 || N <= 0 || K > (int64_t(1) << 30) || N > (int64_t(1) << 30)) return -1;
        bool f32 = false;
        wv::GgufFmt fmt = wv::GgufFmt::Q4_0;
        if (!vkb::vk_format_of(ggml_type, K, f32, fmt)) return -1;
        const uint64_t raw = f32 ? uint64_t(N) * uint64_t(K) * 4 : wv::gguf_fmt_bytes(fmt, size_t(N), size_t(K));
        const uint64_t padded = (raw + 31ull) & ~15ull;
        if (used_ + zero_copy_bytes_ + padded + reserve_ > budget_) return -1;
        auto m = std::make_unique<Mat>();
        if (padded > ctx_->info().max_storage_buffer_range) {
            const uint64_t row_bytes = raw / static_cast<uint64_t>(N);
            const uint64_t out_align_rows = std::max<uint64_t>(1ull, (ctx_->info().min_storage_offset_align + 3ull) / 4ull);
            const uint64_t slice_align = std::max<uint64_t>(4ull, out_align_rows * row_bytes);
            auto plan = wv::plan_matrix_row_slices(
                static_cast<uint32_t>(N), row_bytes, ctx_->info().max_storage_buffer_range - 4ull, slice_align);
            if (plan.empty()) return -1;
            uint64_t total_alloc = 0;
            try {
                for (const auto& sl : plan) {
                    const uint64_t sl_pad = wv::pad4(sl.byte_size);
                    if (used_ + zero_copy_bytes_ + total_alloc + sl_pad + reserve_ > budget_) return -1;
                    MatSlice ms;
                    ms.row_start = sl.row_start;
                    ms.row_count = sl.row_count;
                    ms.buf = wv::VkBuf(*ctx_, sl_pad);
                    if (!upload_from_source(ms.buf, data + sl.byte_offset, sl.byte_size)) {
                        for (uint64_t off = 0; off < sl.byte_size; off += kUploadChunk) {
                            ms.buf.upload(data + sl.byte_offset + off,
                                          std::min(kUploadChunk, sl.byte_size - off), off);
                        }
                    }
                    total_alloc += sl_pad;
                    m->slices.push_back(std::move(ms));
                }
            } catch (const std::exception&) {
                return -1;
            }
            m->f32 = f32;
            m->fmt = fmt;
            m->K = static_cast<uint32_t>(K);
            m->N = static_cast<uint32_t>(N);
            used_ += total_alloc;
            mats_.push_back(std::move(m));
            return static_cast<int>(mats_.size()) - 1;
        }
        bool bound_zero_copy = false;
        if (zero_copy_uma_ && host_map_base_) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(data);
            const uintptr_t base = reinterpret_cast<uintptr_t>(host_map_base_);
            const uint64_t ssbo_align = std::max<uint64_t>(1ull, ctx_->info().min_storage_offset_align);
            if (p >= base && (p - base) <= host_map_end_ && padded <= host_map_end_ - (p - base)) {
                const uint64_t rel = static_cast<uint64_t>(p - base);
                for (const auto& sl : imported_slices_) {
                    if (rel >= sl.base_off && (rel - sl.base_off) + padded <= sl.len) {
                        const uint64_t sub_off = rel - sl.base_off;
                        if ((sub_off % ssbo_align) == 0) {
                            m->alias = sl.buf.get();
                            m->offset = sub_off;
                            m->range = padded;
                            m->zero_copy = true;
                            bound_zero_copy = true;
                        }
                        break;
                    }
                }
                // Handle a tensor that straddles a 1 GiB chunk boundary by importing a dedicated aligned slice.
                if (!bound_zero_copy) {
                    const uint64_t host_align = std::max<uint64_t>(4096ull, ctx_->info().min_imported_host_ptr_align);
                    const uint64_t sl_off = (rel / host_align) * host_align;
                    const uint64_t sub_off = rel - sl_off;
                    const uint64_t sl_len = ((sub_off + padded + host_align - 1ull) / host_align) * host_align;
                    if ((sub_off % ssbo_align) == 0 && sl_off + sl_len <= host_map_end_ &&
                        sl_len <= ctx_->info().max_storage_buffer_range) {
                        try {
                            auto sbuf = std::make_unique<wv::VkBuf>(
                                wv::VkBuf::import_host_readonly(*ctx_, host_map_base_ + sl_off, sl_len));
                            m->alias = sbuf.get();
                            m->offset = sub_off;
                            m->range = padded;
                            m->zero_copy = true;
                            imported_slices_.push_back(ImportedSlice{sl_off, sl_len, std::move(sbuf)});
                            bound_zero_copy = true;
                        } catch (const std::exception&) {
                            bound_zero_copy = false;
                        }
                    }
                }
            }
        }
        if (!bound_zero_copy) {
            try {
                m->buf = wv::VkBuf(*ctx_, padded);
                if (!upload_from_source(m->buf, data, raw)) {
                    for (uint64_t off = 0; off < raw; off += kUploadChunk)
                        m->buf.upload(data + off, std::min(kUploadChunk, raw - off), off);
                }
            } catch (const std::exception&) {
                return -1;  // e.g. VK_ERROR_OUT_OF_DEVICE_MEMORY: this matrix stays on the CPU
            }
        }
        m->f32 = f32;
        m->fmt = fmt;
        m->K = static_cast<uint32_t>(K);
        m->N = static_cast<uint32_t>(N);
        if (bound_zero_copy) {
            zero_copy_bytes_ += padded;
            ++zero_copy_matrices_;
        } else {
            used_ += padded;
        }
        mats_.push_back(std::move(m));
        return static_cast<int>(mats_.size()) - 1;
    }

    // y[t*N + n] = W[n] . x[t*K] (+ bias[n]) for t < T.
    void matmul(int id, const float* x, int T, float* y, const std::vector<float>* bias = nullptr) {
        float* ys[1] = {y};
        const std::vector<float>* bs[1] = {bias};
        matmul_group(&id, 1, x, T, ys, bs);
    }

    // n (1..3) projections of the same x[T, K] (Q/K/V or gate/up): x uploaded once, every GEMM in one submit.
    void matmul_group(const int* ids, int n, const float* x, int T, float* const* ys, const std::vector<float>* const* biases) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_) throw std::runtime_error("VkGgufBackend: not initialized");
        if (n < 1 || n > kMaxGroup || T <= 0) throw std::invalid_argument("VkGgufBackend::matmul_group: bad arguments");
        const Mat* mats[kMaxGroup];
        uint32_t maxN = 0;
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= static_cast<int>(mats_.size()))
                throw std::invalid_argument("VkGgufBackend: matrix id not resident");
            mats[i] = mats_[static_cast<size_t>(ids[i])].get();
            if (mats[i]->K != mats[0]->K) throw std::invalid_argument("VkGgufBackend::matmul_group: K mismatch");
            maxN = std::max(maxN, mats[i]->N);
        }
        const uint32_t K = mats[0]->K;
        const wv::DeviceInfo& di = ctx_->info();
        const uint64_t align = std::max<uint64_t>(1ull, di.min_storage_offset_align);
        bool has_sliced = false;
        bool sliced_unaligned_stride = ((uint64_t(K) * 4ull) % align) != 0;
        uint32_t dispatches_per_tok = 0;
        for (int i = 0; i < n; ++i) {
            if (!mats[i]->slices.empty()) {
                has_sliced = true;
                if (((uint64_t(mats[i]->N) * 4ull) % align) != 0) sliced_unaligned_stride = true;
                dispatches_per_tok += static_cast<uint32_t>(mats[i]->slices.size());
            } else {
                dispatches_per_tok += 1u;
            }
        }
        if (dispatches_per_tok > batch_cap_) {
            batch_ = std::make_unique<wv::VkBatch>(*ctx_, dispatches_per_tok);
            batch_cap_ = dispatches_per_tok;
        }
        const uint64_t range = di.max_storage_buffer_range;
        const uint64_t per_tok = std::max<uint64_t>(uint64_t(K) * 4, uint64_t(maxN) * 4);
        uint64_t tok_lim = std::min<uint64_t>({uint64_t(di.max_wg_count[2]), range / per_tok, 4096ull});
        if (has_sliced) {
            tok_lim = std::min<uint64_t>(tok_lim, std::max<uint64_t>(1ull, batch_cap_ / dispatches_per_tok));
            if (sliced_unaligned_stride) tok_lim = 1ull;
        }
        const int tmax = static_cast<int>(std::max<uint64_t>(1ull, tok_lim));
        for (int t0 = 0; t0 < T; t0 += tmax) {
            const uint32_t tc = static_cast<uint32_t>(std::min(tmax, T - t0));
            const uint64_t xb = uint64_t(tc) * K * 4;
            ensure(dx_, xb, false);
            const bool x_direct = dx_.host_mapped();
            if (x_direct) {
                std::memcpy(dx_.mapped(), x + size_t(t0) * K, xb);
            } else {
                ensure(sx_, xb, true);
                std::memcpy(sx_.mapped(), x + size_t(t0) * K, xb);
            }
            for (int i = 0; i < n; ++i) {
                const uint64_t yb = uint64_t(tc) * mats[i]->N * 4;
                ensure(dy_[i], yb, false);
                if (!dy_[i].host_mapped()) ensure(sy_[i], yb, true);
            }
            batch_->begin();
            if (!x_direct) batch_->copy(sx_, dx_, xb);
            for (int i = 0; i < n; ++i) {
                const Mat& m = *mats[i];
                const wv::BufView xv(dx_, 0, xb), yv(dy_[i], 0, uint64_t(tc) * m.N * 4);
                dispatch_mat(*batch_, m, xv, yv, false, tc);
            }
            for (int i = 0; i < n; ++i)
                if (!dy_[i].host_mapped()) batch_->copy(dy_[i], sy_[i], uint64_t(tc) * mats[i]->N * 4);
            batch_->end();
            batch_->submit_wait();
            for (int i = 0; i < n; ++i) {
                const uint32_t N = mats[i]->N;
                const float* src = static_cast<const float*>(dy_[i].host_mapped() ? dy_[i].mapped() : sy_[i].mapped());
                float* dst = ys[i] + size_t(t0) * N;
                std::memcpy(dst, src, size_t(tc) * N * 4);
                const std::vector<float>* b = biases ? biases[i] : nullptr;
                if (b && !b->empty()) {
                    if (b->size() != N) throw std::invalid_argument("VkGgufBackend: bias length != N");
                    for (uint32_t t = 0; t < tc; ++t)
                        for (uint32_t r = 0; r < N; ++r) dst[size_t(t) * N + r] += (*b)[r];
                }
            }
        }
    }

    void moe_fused_t1(const float* x_moe, int D, int Ie,
                      const int* gate_ids, const int* up_ids, const int* down_ids,
                      const float* weights, int n_exp, bool use_gelu,
                      float* moe_out,
                      const float* x_mlp = nullptr, int I_mlp = 0,
                      int mlp_gate_id = -1, int mlp_up_id = -1, int mlp_down_id = -1,
                      float* mlp_out = nullptr,
                      const std::function<void()>& overlap_cpu_fn = nullptr) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_) throw std::runtime_error("VkGgufBackend: not initialized");
        const bool do_mlp = (x_mlp && mlp_out && I_mlp > 0 && mlp_gate_id >= 0 && mlp_up_id >= 0 && mlp_down_id >= 0);
        if (n_exp <= 0 && !do_mlp) {
            if (overlap_cpu_fn) overlap_cpu_fn();
            return;
        }
        const uint64_t align = std::max<uint64_t>(16ull, ctx_->info().min_storage_offset_align);
        auto align_up = [align](uint64_t v) { return (v + align - 1ull) & ~(align - 1ull); };
        const uint64_t d_stride = align_up(uint64_t(D) * 4ull);
        const uint64_t ie_stride = align_up(uint64_t(Ie) * 4ull);
        const uint64_t imlp_stride = do_mlp ? align_up(uint64_t(I_mlp) * 4ull) : 0ull;
        const uint64_t x_total = d_stride * (do_mlp ? 2ull : 1ull);
        const uint64_t g_total = ie_stride * uint64_t(n_exp) + imlp_stride;
        const uint64_t o_total = d_stride * uint64_t(n_exp + (do_mlp ? 1 : 0));

        const uint32_t need_disp = static_cast<uint32_t>(n_exp * 4 + (do_mlp ? 4 : 0) + 8);
        if (!moe_batch_ || moe_batch_cap_ < need_disp) {
            moe_batch_cap_ = std::max<uint32_t>(64u, need_disp);
            moe_batch_ = std::make_unique<wv::VkBatch>(*ctx_, moe_batch_cap_);
        }
        ensure(moe_x_, x_total, false);
        ensure(moe_g_, g_total, false);
        ensure(moe_u_, g_total, false);
        ensure(moe_a_, g_total, false);
        ensure(moe_o_, o_total, false);
        const bool x_direct = moe_x_.host_mapped();
        const bool o_direct = moe_o_.host_mapped();
        if (!x_direct) ensure(moe_sx_, x_total, true);
        if (!o_direct) ensure(moe_so_, o_total, true);

        uint8_t* xdst = static_cast<uint8_t*>(x_direct ? moe_x_.mapped() : moe_sx_.mapped());
        if (n_exp > 0) std::memcpy(xdst, x_moe, size_t(D) * 4u);
        if (do_mlp) std::memcpy(xdst + d_stride, x_mlp, size_t(D) * 4u);

        const wv::BufView x_moe_v(moe_x_, 0, uint64_t(D) * 4ull);
        const wv::BufView x_mlp_v(moe_x_, d_stride, uint64_t(D) * 4ull);

        moe_batch_->begin();
        if (!x_direct) moe_batch_->copy(moe_sx_, moe_x_, x_total);

        for (int k = 0; k < n_exp; ++k) {
            const uint64_t off = uint64_t(k) * ie_stride;
            const wv::BufView gv(moe_g_, off, uint64_t(Ie) * 4ull);
            const wv::BufView uv(moe_u_, off, uint64_t(Ie) * 4ull);
            dispatch_mat(*moe_batch_, *mats_[static_cast<size_t>(gate_ids[k])], x_moe_v, gv, false, 1);
            dispatch_mat(*moe_batch_, *mats_[static_cast<size_t>(up_ids[k])], x_moe_v, uv, false, 1);
        }
        if (do_mlp) {
            const uint64_t off = uint64_t(n_exp) * ie_stride;
            const wv::BufView gv(moe_g_, off, uint64_t(I_mlp) * 4ull);
            const wv::BufView uv(moe_u_, off, uint64_t(I_mlp) * 4ull);
            dispatch_mat(*moe_batch_, *mats_[static_cast<size_t>(mlp_gate_id)], x_mlp_v, gv, false, 1);
            dispatch_mat(*moe_batch_, *mats_[static_cast<size_t>(mlp_up_id)], x_mlp_v, uv, false, 1);
        }
        moe_batch_->barrier();

        for (int k = 0; k < n_exp; ++k) {
            const uint64_t off = uint64_t(k) * ie_stride;
            const wv::BufView gv(moe_g_, off, uint64_t(Ie) * 4ull);
            const wv::BufView uv(moe_u_, off, uint64_t(Ie) * 4ull);
            const wv::BufView av(moe_a_, off, uint64_t(Ie) * 4ull);
            if (use_gelu) k_->gelu_mul(*moe_batch_, gv, uv, av, static_cast<uint32_t>(Ie));
            else k_->silu_mul(*moe_batch_, gv, uv, av, static_cast<uint32_t>(Ie));
        }
        if (do_mlp) {
            const uint64_t off = uint64_t(n_exp) * ie_stride;
            const wv::BufView gv(moe_g_, off, uint64_t(I_mlp) * 4ull);
            const wv::BufView uv(moe_u_, off, uint64_t(I_mlp) * 4ull);
            const wv::BufView av(moe_a_, off, uint64_t(I_mlp) * 4ull);
            if (use_gelu) k_->gelu_mul(*moe_batch_, gv, uv, av, static_cast<uint32_t>(I_mlp));
            else k_->silu_mul(*moe_batch_, gv, uv, av, static_cast<uint32_t>(I_mlp));
        }
        moe_batch_->barrier();

        for (int k = 0; k < n_exp; ++k) {
            const wv::BufView av(moe_a_, uint64_t(k) * ie_stride, uint64_t(Ie) * 4ull);
            const wv::BufView ov(moe_o_, uint64_t(k) * d_stride, uint64_t(D) * 4ull);
            dispatch_mat(*moe_batch_, *mats_[static_cast<size_t>(down_ids[k])], av, ov, false, 1);
        }
        if (do_mlp) {
            const wv::BufView av(moe_a_, uint64_t(n_exp) * ie_stride, uint64_t(I_mlp) * 4ull);
            const wv::BufView ov(moe_o_, uint64_t(n_exp) * d_stride, uint64_t(D) * 4ull);
            dispatch_mat(*moe_batch_, *mats_[static_cast<size_t>(mlp_down_id)], av, ov, false, 1);
        }
        if (!o_direct) moe_batch_->copy(moe_o_, moe_so_, o_total);
        moe_batch_->end();
        moe_batch_->submit_async();

        if (overlap_cpu_fn) overlap_cpu_fn();

        moe_batch_->wait();

        const uint8_t* osrc = static_cast<const uint8_t*>(o_direct ? moe_o_.mapped() : moe_so_.mapped());
        for (int k = 0; k < n_exp; ++k) {
            const float* src = reinterpret_cast<const float*>(osrc + uint64_t(k) * d_stride);
            const float w = weights[k];
            for (int d = 0; d < D; ++d) moe_out[d] += w * src[d];
        }
        if (do_mlp) {
            std::memcpy(mlp_out, osrc + uint64_t(n_exp) * d_stride, size_t(D) * 4u);
        }
    }

    static constexpr int kMaxGroup = 3;

private:
    static constexpr uint64_t kUploadChunk = 64ull << 20;

    static bool pread_full(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
#ifdef _WIN32
        (void)fd; (void)dst; (void)n; (void)off;
        return false;
#else
        uint64_t got = 0;
        while (got < n) {
            const ssize_t r = ::pread(fd, dst + got, static_cast<size_t>(n - got), static_cast<off_t>(off + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            got += static_cast<uint64_t>(r);
        }
        return true;
#endif
    }

    bool upload_from_source(warpgrid::vulkan::VkBuf& buf, const uint8_t* data, uint64_t raw) {
        if (src_fd_ < 0 || data < src_base_ || raw > src_len_ ||
            static_cast<uint64_t>(data - src_base_) > src_len_ - raw)
            return false;
        const uint64_t file_off = static_cast<uint64_t>(data - src_base_);
        if (buf.host_mapped()) {
            uint8_t* dst = static_cast<uint8_t*>(buf.mapped());
            if (!pread_full(src_fd_, dst, raw, file_off)) return false;
            if (buf.size() > raw) std::memset(dst + raw, 0, static_cast<size_t>(buf.size() - raw));
        } else {
            std::vector<uint8_t> chunk(static_cast<size_t>(std::min(kUploadChunk, raw)));
            for (uint64_t off = 0; off < raw; off += kUploadChunk) {
                const uint64_t n = std::min(kUploadChunk, raw - off);
                if (!pread_full(src_fd_, chunk.data(), n, file_off + off)) return false;
                buf.upload(chunk.data(), n, off);
            }
        }
#if defined(POSIX_FADV_DONTNEED)
        if (shares_host_ram()) ::posix_fadvise(src_fd_, static_cast<off_t>(file_off), static_cast<off_t>(raw), POSIX_FADV_DONTNEED);
#endif
        file_upload_bytes_.fetch_add(raw, std::memory_order_relaxed);
        return true;
    }

    struct ImportedSlice {
        uint64_t base_off = 0;
        uint64_t len = 0;
        std::unique_ptr<warpgrid::vulkan::VkBuf> buf;
    };
    struct MatSlice {
        warpgrid::vulkan::VkBuf buf;
        uint32_t row_start = 0;
        uint32_t row_count = 0;
    };
    struct Mat {
        warpgrid::vulkan::VkBuf buf;
        const warpgrid::vulkan::VkBuf* alias = nullptr;
        uint64_t offset = 0;
        uint64_t range = 0;
        bool zero_copy = false;
        bool f32 = false;
        warpgrid::vulkan::GgufFmt fmt = warpgrid::vulkan::GgufFmt::Q4_0;
        uint32_t K = 0, N = 0;
        std::vector<MatSlice> slices;

        warpgrid::vulkan::BufView view() const {
            return zero_copy ? warpgrid::vulkan::BufView(*alias, offset, range)
                             : warpgrid::vulkan::BufView(buf, 0, VK_WHOLE_SIZE);
        }
    };

    void dispatch_mat(warpgrid::vulkan::VkBatch& b, const Mat& m, warpgrid::vulkan::BufView xv,
                      warpgrid::vulkan::BufView yv, bool acc, uint32_t tc) const {
        if (m.slices.empty()) {
            if (m.f32) k_->gemv_f32(b, m.view(), xv, yv, m.N, m.K, acc, tc);
            else k_->gemv_gguf(b, m.fmt, m.view(), xv, yv, m.N, m.K, acc, tc);
            return;
        }
        if (!m.f32 && tc >= 2 &&
            (m.fmt == warpgrid::vulkan::GgufFmt::Q4_K || m.fmt == warpgrid::vulkan::GgufFmt::Q6_K ||
             m.fmt == warpgrid::vulkan::GgufFmt::Q4_0)) {
            for (const auto& sl : m.slices) {
                const warpgrid::vulkan::BufView ws(sl.buf, 0, VK_WHOLE_SIZE);
                k_->gemv_gguf_mt_strided(b, m.fmt, ws, xv, yv, sl.row_count, m.K, tc, acc, m.N, sl.row_start);
            }
            return;
        }
        for (uint32_t t = 0; t < tc; ++t) {
            const uint64_t x_off = xv.offset + static_cast<uint64_t>(t) * m.K * 4ull;
            const warpgrid::vulkan::BufView xt(*xv.buf, x_off, static_cast<uint64_t>(m.K) * 4ull);
            for (const auto& sl : m.slices) {
                const uint64_t y_off = yv.offset + (static_cast<uint64_t>(t) * m.N + sl.row_start) * 4ull;
                const warpgrid::vulkan::BufView ys(*yv.buf, y_off, static_cast<uint64_t>(sl.row_count) * 4ull);
                const warpgrid::vulkan::BufView ws(sl.buf, 0, VK_WHOLE_SIZE);
                if (m.f32) k_->gemv_f32(b, ws, xt, ys, sl.row_count, m.K, acc, 1);
                else k_->gemv_gguf(b, m.fmt, ws, xt, ys, sl.row_count, m.K, acc, 1);
            }
        }
    }

    // Grows a scratch buffer to >= bytes (power-of-two steps, >= 64 KiB): allocations only at new
    // high-water marks, never per call in steady state.
    void ensure(warpgrid::vulkan::VkBuf& b, uint64_t bytes, bool host_visible) {
        if (b.handle() && b.size() >= bytes) return;
        uint64_t sz = 64ull << 10;
        while (sz < bytes) sz <<= 1;
        b = warpgrid::vulkan::VkBuf(*ctx_, sz, host_visible);
    }

    // Declaration order = reverse destruction order: buffers and the batch go before the context, the
    // context before the instance.
    std::unique_ptr<warpgrid::vulkan::Instance> inst_;
    std::unique_ptr<warpgrid::vulkan::VkContext> ctx_;
    std::unique_ptr<warpgrid::vulkan::VkKernels> k_;
    std::unique_ptr<warpgrid::vulkan::VkBatch> batch_;
    uint32_t batch_cap_ = 16;
    bool res_has_sliced_layer_ = false;
    std::vector<ImportedSlice> imported_slices_;
    std::vector<std::unique_ptr<Mat>> mats_;
    std::vector<std::unique_ptr<warpgrid::vulkan::VkBuf>> vecs_;
    std::vector<std::unique_ptr<warpgrid::vulkan::VkBuf>> raw_bufs_;
    ResidentConfig res_cfg_{};
    std::vector<ResidentLayerDesc> res_layers_;
    Gemma4ResidentConfig g4_cfg_{};
    std::vector<Gemma4ResidentLayerDesc> g4_layers_;
    int g4_resident_layers_ = 0;
    warpgrid::vulkan::VkBuf g4_rope_swa_, g4_rope_global_, g4_ones_hd_;
    warpgrid::vulkan::VkBuf g4_proj_, g4_mlp_, g4_moe_out_, g4_rlog_, g4_tids_, g4_tw_, g4_mact_;
    warpgrid::vulkan::VkBuf g4_ple_, g4_sple_, g4_ple_g_;
    std::vector<warpgrid::vulkan::VkBuf> kv_k_, kv_v_;
    warpgrid::vulkan::VkBuf rope_freqs_buf_;
    int resident_layers_ = 0;
    int prefill_min_t_ = 16;
    int out_norm_id_ = -1, out_mat_id_ = -1;
    std::atomic<uint64_t> resident_submits_{0};
    int src_fd_ = -1;
    const uint8_t* src_base_ = nullptr;
    size_t src_len_ = 0;
    std::atomic<uint64_t> file_upload_bytes_{0};
    std::unique_ptr<warpgrid::vulkan::VkBatch> res_batch_;
    std::unique_ptr<warpgrid::vulkan::VkBatch> moe_batch_;
    uint32_t moe_batch_cap_ = 0;
    warpgrid::vulkan::VkBuf moe_x_, moe_g_, moe_u_, moe_a_, moe_o_, moe_sx_, moe_so_;
    warpgrid::vulkan::VkBuf rx_, rxn_, rq_, rk_, rv_, ratt_, rg_, ru_, ract_, rlog_, rsx_, rslog_;
    warpgrid::vulkan::VkBuf dx_, sx_, dy_[kMaxGroup], sy_[kMaxGroup];
    double budget_gb_ = 0.0;
    uint64_t host_env_ = 0;
    uint64_t budget_ = 0, reserve_ = 0, used_ = 0, zero_copy_bytes_ = 0;
    int zero_copy_matrices_ = 0;
    bool zero_copy_uma_ = false;
    const uint8_t* host_map_base_ = nullptr;
    uint64_t host_map_end_ = 0;
    std::mutex mu_;
};

}  // namespace ink
