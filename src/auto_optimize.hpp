#pragma once

#include "gguf_loader.hpp"
#include "json.hpp"
#include "model_family.hpp"
#include "storage_preflight.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/mount.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/statfs.h>
#include <sys/statvfs.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
#if defined(__has_include)
#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define WARPGRID_AUTO_HAS_CUDA_RT 1
#endif
#endif
#endif

#if defined(WARPGRID_ROCM)
#if defined(__has_include)
#if __has_include(<hip/hip_runtime.h>)
#include <hip/hip_runtime.h>
#define WARPGRID_AUTO_HAS_HIP_RT 1
#endif
#endif
#endif

namespace ink::auto_opt {

inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kDiskSafetyMarginBytes = 16ull * kGiB;

enum class ModelArch {
    Unknown,
    DeepSeekV41Exl3,
    DeepSeekV41Gguf,
    Qwen4,
    Ergo,
    Inkling2,
    GenericGguf,
};

inline const char* model_arch_name(ModelArch a) noexcept {
    switch (a) {
        case ModelArch::DeepSeekV41Exl3: return "DeepSeek-V4.1-EXL3";
        case ModelArch::DeepSeekV41Gguf: return "DeepSeek-V4.1-GGUF";
        case ModelArch::Qwen4: return "Qwen4";
        case ModelArch::Ergo: return "Ergo";
        case ModelArch::Inkling2: return "Inkling2";
        case ModelArch::GenericGguf: return "Generic-GGUF";
        default: return "Unknown";
    }
}

enum class DrafterKind {
    None,
    EmbeddedDSpark,
    SiblingDFlash2,
    Mtp,
};

inline const char* drafter_kind_name(DrafterKind k) noexcept {
    switch (k) {
        case DrafterKind::EmbeddedDSpark: return "DSpark";
        case DrafterKind::SiblingDFlash2: return "DFlash2";
        case DrafterKind::Mtp: return "MTP";
        default: return "none";
    }
}

enum class ExplicitFlag : uint64_t {
    None = 0,
    MaxSlots = 1ull << 0,
    MaxSeqLen = 1ull << 1,
    MaxChunk = 1ull << 2,
    ColdMoePct = 1ull << 3,
    MoeNvmeDir = 1ull << 4,
    HotExperts = 1ull << 5,
    ExportExpertProfile = 1ull << 6,
    DraftK = 1ull << 7,
    DFlash2 = 1ull << 8,
    DSpark = 1ull << 9,
    RouterTopP = 1ull << 10,
    RouterMinK = 1ull << 11,
    SsdCacheDir = 1ull << 12,
    SsdCacheGb = 1ull << 13,
    RankCacheDir = 1ull << 14,
    EngramPath = 1ull << 15,
    LowMem = 1ull << 16,
    DisableVision = 1ull << 17,
    KvInt4 = 1ull << 18,
    KvQ8 = 1ull << 19,
};

inline constexpr bool has_flag(uint64_t mask, ExplicitFlag f) noexcept {
    return (mask & static_cast<uint64_t>(f)) != 0ull;
}

inline constexpr void set_flag(uint64_t& mask, ExplicitFlag f) noexcept {
    mask |= static_cast<uint64_t>(f);
}

struct HardwareProfile {
    std::string backend = "cpu";
    int gpu_count = 0;
    std::string gpu_name;
    uint64_t gpu_vram_bytes = 0;
    bool unified_memory = false;
    uint64_t os_total_ram_bytes = 0;
    uint64_t os_avail_ram_bytes = 0;
    uint64_t nvme_free_bytes = 0;
    std::string nvme_probe_path;
    bool nvme_is_tmpfs = false;
    bool nvme_hmb_suspected = false;
    int cpu_threads = 0;
    std::string cpu_isa = "auto";
    std::vector<std::string> rdma_interfaces;

    uint64_t effective_memory_per_rank_bytes() const noexcept {
        if (unified_memory) return gpu_vram_bytes > 0 ? gpu_vram_bytes : os_total_ram_bytes;
        if (gpu_vram_bytes > 0) return gpu_vram_bytes;
        return os_avail_ram_bytes > 0 ? os_avail_ram_bytes : os_total_ram_bytes;
    }
};

struct ModelProfile {
    std::string model_path;
    ModelArch arch = ModelArch::Unknown;
    std::string arch_name;
    std::string quant_method;
    uint64_t weight_bytes = 0;
    int64_t native_context_len = 0;
    int num_layers = 0;
    int num_routed_experts = 0;
    bool is_moe = false;
    DrafterKind drafter_kind = DrafterKind::None;
    std::string detected_dflash2_dir;
    std::string detected_dspark_path;
    std::string detected_engram_path;
    std::string detected_expert_profile_path;
};

struct AutoConfig {
    int tp_size = 1;
    int tp_rank = 0;
    int max_slots = 8;
    int max_seq_len = 32768;
    int max_chunk = 512;
    int cold_moe_pct = 0;
    std::string moe_nvme_dir;
    std::string hot_experts_path;
    std::string export_expert_profile_path;
    int draft_k = 0;
    std::string dflash2_dir;
    std::string dspark_path;
    float router_top_p = 1.0f;
    int router_min_k = 0;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    std::string rank_cache_dir;
    std::string engram_path;
    bool low_mem = false;
    bool disable_vision = false;
    bool kv_int4 = false;
    bool kv_q8 = false;
};

struct AutoDecision {
    std::string flag;
    std::string value;
    std::string reason;
    bool user_overridden = false;
};

struct AutoResolution {
    AutoConfig config;
    std::vector<AutoDecision> decisions;
    std::vector<std::string> warnings;
};

namespace detail {

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

inline bool icontains(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return true;
    return to_lower_ascii(hay).find(to_lower_ascii(needle)) != std::string::npos;
}

inline bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    return to_lower_ascii(s.substr(s.size() - suffix.size())) == to_lower_ascii(suffix);
}

inline std::string format_gib(uint64_t bytes) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.1f GiB", static_cast<double>(bytes) / static_cast<double>(kGiB));
    return buf;
}

inline std::string format_float_roundtrip(float v) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.7g", static_cast<double>(v));
    return buf;
}

inline std::string format_double_gb(double v) {
    char buf[48];
    if (std::fabs(v - std::round(v)) < 1e-6) {
        std::snprintf(buf, sizeof(buf), "%.0f", v);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f", v);
    }
    return buf;
}

inline std::string shell_quote_if_needed(const std::string& s) {
    auto is_safe = [](unsigned char c) {
        return std::isalnum(c) || c == '_' || c == '.' || c == '/' || c == ':' ||
               c == '@' || c == '%' || c == '+' || c == '=' || c == ',' || c == '-';
    };
    bool needs = s.empty();
    for (unsigned char c : s) {
        if (!is_safe(c)) {
            needs = true;
            break;
        }
    }
    if (!needs) return s;
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

inline std::filesystem::path find_existing_ancestor(const std::string& raw_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path cur = raw_path.empty() ? fs::path(".") : fs::path(raw_path);
    while (!cur.empty() && !fs::exists(cur, ec)) {
        auto parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    if (cur.empty() || !fs::exists(cur, ec)) cur = fs::path(".");
    return cur;
}

inline void probe_disk_space(const std::string& target_path,
                             uint64_t& free_bytes,
                             bool& is_tmpfs,
                             std::string& resolved_path) {
    free_bytes = 0;
    is_tmpfs = false;
    auto existing = find_existing_ancestor(target_path);
    resolved_path = existing.string();
#if defined(__APPLE__) || defined(__linux__)
    struct statvfs st{};
    if (::statvfs(resolved_path.c_str(), &st) == 0) {
        uint64_t unit = st.f_frsize > 0 ? static_cast<uint64_t>(st.f_frsize) : static_cast<uint64_t>(st.f_bsize);
        free_bytes = static_cast<uint64_t>(st.f_bavail) * unit;
    }
#if defined(__linux__)
    struct statfs sf{};
    if (::statfs(resolved_path.c_str(), &sf) == 0) {
        const unsigned long ft = static_cast<unsigned long>(sf.f_type);
        if (ft == 0x01021994ul || ft == 0x858458f6ul) is_tmpfs = true;
    }
#elif defined(__APPLE__)
    struct statfs sf{};
    if (::statfs(resolved_path.c_str(), &sf) == 0) {
        std::string fstype(sf.f_fstypename);
        if (icontains(fstype, "tmpfs") || icontains(fstype, "ramfs")) is_tmpfs = true;
    }
#endif
#elif defined(_WIN32)
    ULARGE_INTEGER avail{};
    if (GetDiskFreeSpaceExA(resolved_path.c_str(), &avail, nullptr, nullptr)) {
        free_bytes = static_cast<uint64_t>(avail.QuadPart);
    }
#endif
}

inline std::string probe_cpu_isa() {
#if defined(__APPLE__) && defined(__aarch64__)
    std::string isa = "arm64+dotprod";
    int v = 0;
    size_t sz = sizeof(v);
    if (::sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &sz, nullptr, 0) == 0 && v == 1) isa += "+i8mm";
    v = 0;
    sz = sizeof(v);
    if (::sysctlbyname("hw.optional.arm.FEAT_BF16", &v, &sz, nullptr, 0) == 0 && v == 1) isa += "+bf16";
    return isa;
#elif defined(__linux__)
    std::ifstream ifs("/proc/cpuinfo");
    if (ifs) {
        std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
#if defined(__x86_64__) || defined(_M_X64)
        if (content.find("avx512_vnni") != std::string::npos) return "avx512vnni";
        if (content.find("avx512f") != std::string::npos) return "avx512";
        if (content.find("avx_vnni") != std::string::npos) return "vnni";
        if (content.find("avx2") != std::string::npos) return "avx2";
        return "scalar";
#elif defined(__aarch64__)
        std::string isa = "arm64";
        if (content.find("asimddp") != std::string::npos) isa += "+dotprod";
        if (content.find("i8mm") != std::string::npos) isa += "+i8mm";
        if (content.find("bf16") != std::string::npos) isa += "+bf16";
        return isa;
#elif defined(__riscv)
        if (content.find("rv64") != std::string::npos && content.find('v') != std::string::npos) return "rvv";
        return "scalar";
#endif
    }
    return "auto";
#elif defined(__x86_64__) || defined(_M_X64)
    return "avx2";
#elif defined(__aarch64__)
    return "arm64";
#else
    return "scalar";
#endif
}

inline bool validate_no_traversal(const std::filesystem::path& p, std::filesystem::path& out) noexcept {
    namespace fs = std::filesystem;
    if (p.empty()) return false;
    const std::string raw = p.string();
    if (raw.find('\0') != std::string::npos) return false;
    std::error_code ec;
    fs::path norm = fs::weakly_canonical(p, ec);
    if (ec || norm.empty()) {
        norm = fs::absolute(p, ec).lexically_normal();
        if (ec || norm.empty()) return false;
    }
    for (const auto& part : norm) {
        if (part == "..") return false;
    }
    out = norm;
    return true;
}

inline bool is_valid_expert_profile_file(const std::filesystem::path& p) {
    std::filesystem::path safe_p;
    if (!validate_no_traversal(p, safe_p)) return false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(safe_p, ec)) return false;
    std::ifstream ifs(safe_p);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        long long layer = -1;
        long long expert = -1;
        long long count = 0;
        if ((iss >> layer >> expert >> count) && layer >= 0 && expert >= 0 && count > 0) {
            return true;
        }
    }
    return false;
}

inline bool is_weight_file(const std::filesystem::path& p) {
    std::string name = p.filename().string();
    return ends_with_ci(name, ".safetensors") || ends_with_ci(name, ".gguf") || ends_with_ci(name, ".bin");
}

inline bool is_dflash2_dir(const std::filesystem::path& dir) {
    std::filesystem::path safe_dir;
    if (!validate_no_traversal(dir, safe_dir)) return false;
    std::error_code ec;
    if (!std::filesystem::is_directory(safe_dir, ec)) return false;
    auto cfg = safe_dir / "config.json";
    if (cfg.parent_path() != safe_dir) return false;
    if (!std::filesystem::is_regular_file(cfg, ec)) return false;
    std::ifstream ifs(cfg);
    if (!ifs) return false;
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return icontains(text, "dflash") || icontains(text, "draft") || icontains(dir.filename().string(), "dflash");
}

inline std::string resolve_engram_candidate(const std::filesystem::path& p) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) {
        if (ends_with_ci(p.filename().string(), ".gguf") && icontains(p.filename().string(), "engram")) {
            return p.string();
        }
        return {};
    }
    if (std::filesystem::is_directory(p, ec)) {
        if (!icontains(p.filename().string(), "engram")) return {};
        bool has_safetensors = false;
        std::vector<std::filesystem::path> ggufs;
        for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
            if (ec || !entry.is_regular_file(ec)) continue;
            std::string fname = entry.path().filename().string();
            if (ends_with_ci(fname, ".safetensors")) has_safetensors = true;
            else if (ends_with_ci(fname, ".gguf")) ggufs.push_back(entry.path());
        }
        if (has_safetensors) return p.string();
        if (!ggufs.empty()) {
            std::sort(ggufs.begin(), ggufs.end());
            return ggufs.front().string();
        }
    }
    return {};
}

inline std::string strip_quant_suffix(const std::string& name) {
    static const char* kSuffixes[] = {"-NVFP4", "-nvfp4", "-EXL3", "-exl3", "-FP8", "-fp8", "-BF16", "-bf16"};
    for (const char* sfx : kSuffixes) {
        size_t slen = std::strlen(sfx);
        if (name.size() > slen && name.compare(name.size() - slen, slen, sfx) == 0) {
            return name.substr(0, name.size() - slen);
        }
    }
    return name;
}

inline bool detect_deepseek_gguf_arch(const std::string& gguf_path, std::string& arch_out, int64_t& ctx_out, int& layers_out) {
    try {
        ink::gguf::GgufFile gf;
        gf.open(gguf_path);
        arch_out = gf.get_str("general.architecture", "");
        if (!arch_out.empty()) {
            ctx_out = gf.get_int(arch_out + ".context_length", 0);
            layers_out = static_cast<int>(gf.get_int(arch_out + ".block_count", 0));
        }
        return arch_out == "deepseek41" || arch_out == "deepseek_v41" || arch_out == "deepseek41_flash";
    } catch (...) {
        return false;
    }
}

}

inline HardwareProfile probe_hardware(const std::string& cache_or_model_path = "") {
    HardwareProfile hw;
    unsigned int threads = std::thread::hardware_concurrency();
    hw.cpu_threads = threads > 0 ? static_cast<int>(threads) : 1;
    hw.cpu_isa = detail::probe_cpu_isa();

    detail::probe_disk_space(cache_or_model_path, hw.nvme_free_bytes, hw.nvme_is_tmpfs, hw.nvme_probe_path);

#if defined(__APPLE__)
    hw.backend = "metal";
    hw.gpu_count = 1;
    hw.unified_memory = true;
    char brand[256] = {};
    size_t brand_sz = sizeof(brand);
    if (::sysctlbyname("machdep.cpu.brand_string", brand, &brand_sz, nullptr, 0) == 0 && brand[0] != '\0') {
        hw.gpu_name = brand;
    } else {
        hw.gpu_name = "Apple Silicon";
    }
    uint64_t memsize = 0;
    size_t mem_sz = sizeof(memsize);
    if (::sysctlbyname("hw.memsize", &memsize, &mem_sz, nullptr, 0) == 0) {
        hw.os_total_ram_bytes = memsize;
        hw.gpu_vram_bytes = memsize;
    }
    vm_size_t page_size = 0;
    mach_port_t host = mach_host_self();
    if (host_page_size(host, &page_size) == KERN_SUCCESS) {
        vm_statistics64_data_t vm_stat{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
            uint64_t avail_pages = static_cast<uint64_t>(vm_stat.free_count) +
                                   static_cast<uint64_t>(vm_stat.inactive_count) +
                                   static_cast<uint64_t>(vm_stat.purgeable_count);
            hw.os_avail_ram_bytes = avail_pages * static_cast<uint64_t>(page_size);
        }
    }
    if (hw.os_avail_ram_bytes == 0) hw.os_avail_ram_bytes = hw.os_total_ram_bytes;
#elif defined(__linux__)
    {
        std::ifstream memf("/proc/meminfo");
        std::string line;
        while (std::getline(memf, line)) {
            if (line.compare(0, 9, "MemTotal:") == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(line.c_str() + 9, "%llu", &kb) == 1) hw.os_total_ram_bytes = kb * 1024ull;
            } else if (line.compare(0, 13, "MemAvailable:") == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) hw.os_avail_ram_bytes = kb * 1024ull;
            }
        }
        if (hw.os_avail_ram_bytes == 0) hw.os_avail_ram_bytes = hw.os_total_ram_bytes;
    }
    {
        std::error_code ec;
        std::filesystem::path ib_root("/sys/class/infiniband");
        if (std::filesystem::is_directory(ib_root, ec)) {
            for (const auto& entry : std::filesystem::directory_iterator(ib_root, ec)) {
                if (!ec) hw.rdma_interfaces.push_back(entry.path().filename().string());
            }
            std::sort(hw.rdma_interfaces.begin(), hw.rdma_interfaces.end());
        }
    }
    {
        auto vol = ink::storage::probe_storage_volume(hw.nvme_probe_path);
        hw.nvme_hmb_suspected = vol.dram_less_suspected;
    }
#if defined(WARPGRID_AUTO_HAS_CUDA_RT)
    {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
            hw.backend = "cuda";
            hw.gpu_count = dev_count;
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
                hw.gpu_name = prop.name;
                hw.gpu_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
                hw.unified_memory = (prop.integrated != 0) ||
                                    detail::icontains(hw.gpu_name, "GB10") ||
                                    detail::icontains(hw.gpu_name, "Grace");
            }
        }
    }
#elif defined(WARPGRID_AUTO_HAS_HIP_RT)
    {
        int dev_count = 0;
        if (hipGetDeviceCount(&dev_count) == hipSuccess && dev_count > 0) {
            hw.backend = "rocm";
            hw.gpu_count = dev_count;
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
                hw.gpu_name = prop.name;
                hw.gpu_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
                hw.unified_memory = (prop.integrated != 0);
            }
        }
    }
#endif
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        hw.os_total_ram_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        hw.os_avail_ram_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
    }
#endif
    return hw;
}

inline ModelProfile probe_model(const std::string& model_path, const std::string& moe_nvme_dir_hint = "") {
    namespace fs = std::filesystem;
    ModelProfile mp;
    mp.model_path = model_path;
    if (model_path.empty()) return mp;

    std::error_code ec;
    fs::path p;
    if (!detail::validate_no_traversal(fs::path(model_path), p)) return mp;
    if (!fs::exists(p, ec)) return mp;

    if (fs::is_regular_file(p, ec)) {
        mp.weight_bytes = static_cast<uint64_t>(fs::file_size(p, ec));
        if (detail::ends_with_ci(p.filename().string(), ".gguf")) {
            std::string arch_str;
            int64_t ctx = 0;
            int layers = 0;
            if (detail::detect_deepseek_gguf_arch(model_path, arch_str, ctx, layers)) {
                mp.arch = ModelArch::DeepSeekV41Gguf;
                mp.arch_name = arch_str;
                mp.quant_method = "gguf";
                mp.native_context_len = ctx;
                mp.num_layers = layers;
                mp.is_moe = true;
            } else {
                auto fam = ink::detect_model_family(model_path);
                mp.arch = ModelArch::GenericGguf;
                mp.arch_name = !fam.arch.empty() ? fam.arch : arch_str;
                mp.quant_method = "gguf";
                mp.native_context_len = fam.context_length > 0 ? fam.context_length : ctx;
                mp.num_layers = fam.num_layers > 0 ? fam.num_layers : layers;
                mp.is_moe = fam.is_moe;
            }
        }
        return mp;
    }

    if (!fs::is_directory(p, ec)) return mp;

    bool has_gguf = false;
    std::string first_gguf;
    bool has_embedded_dspark_file = false;
    for (const auto& entry : fs::directory_iterator(p, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec)) {
            if (detail::is_weight_file(entry.path())) {
                mp.weight_bytes += static_cast<uint64_t>(entry.file_size(ec));
            }
            std::string fname = entry.path().filename().string();
            if (detail::ends_with_ci(fname, ".gguf") && !detail::icontains(fname, "engram")) {
                if (!has_gguf) {
                    has_gguf = true;
                    first_gguf = entry.path().string();
                }
            }
            if (detail::icontains(fname, "dspark")) {
                has_embedded_dspark_file = true;
                if (mp.detected_dspark_path.empty()) mp.detected_dspark_path = entry.path().string();
            }
        }
    }

    fs::path safe_cfg;
    fs::path cfg_path = p / "config.json";
    if (detail::validate_no_traversal(cfg_path, safe_cfg) && fs::is_regular_file(safe_cfg, ec)) {
        std::ifstream cf(safe_cfg);
        if (cf) {
            std::string text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            try {
                auto j = json::parse(text);
                const json::Value& tc = (j.contains("text_config") && j["text_config"].is_object()) ? j["text_config"] : j;
                std::string mt;
                if (j.contains("model_type") && j["model_type"].is_string()) mt = j["model_type"].as_str();
                if (mt.empty() && tc.contains("model_type") && tc["model_type"].is_string()) mt = tc["model_type"].as_str();
                mp.arch_name = mt;

                std::string archs;
                if (j.contains("architectures") && j["architectures"].is_array()) {
                    for (const auto& a : j["architectures"].arr) {
                        if (a.is_string()) archs += a.as_str() + ";";
                    }
                }
                if (j.contains("quantization_config") && j["quantization_config"].is_object() &&
                    j["quantization_config"].contains("quant_method") &&
                    j["quantization_config"]["quant_method"].is_string()) {
                    mp.quant_method = j["quantization_config"]["quant_method"].as_str();
                }

                mp.native_context_len = tc.contains("max_position_embeddings") ? tc["max_position_embeddings"].as_i64(0) : 0;
                mp.num_layers = tc.contains("num_hidden_layers") ? tc["num_hidden_layers"].as_int(0) : 0;
                if (tc.contains("n_routed_experts")) mp.num_routed_experts = tc["n_routed_experts"].as_int(0);
                else if (tc.contains("num_experts")) mp.num_routed_experts = tc["num_experts"].as_int(0);
                mp.is_moe = mp.num_routed_experts > 0;

                bool is_ds41 = (mt == "deepseek_v41" || mt == "deepseek41" || detail::icontains(archs, "DeepseekV41"));
                if (is_ds41 && mp.quant_method == "exl3") {
                    mp.arch = ModelArch::DeepSeekV41Exl3;
                    mp.is_moe = true;
                } else if (mt == "qwen4_moe" || mt == "qwen4_moe_text" || mt == "qwen4" || detail::icontains(archs, "Qwen4Moe")) {
                    mp.arch = ModelArch::Qwen4;
                    mp.is_moe = true;
                } else if (mt == "ergo" || detail::icontains(archs, "ErgoForCausalLM")) {
                    mp.arch = ModelArch::Ergo;
                    mp.is_moe = true;
                } else if (mt == "inkling2" || mt == "inkling2_loop" || mt == "inkling" || detail::icontains(archs, "Inkling2")) {
                    mp.arch = ModelArch::Inkling2;
                    mp.is_moe = true;
                } else {
                    auto fam = ink::detect_model_family(model_path);
                    if (fam.family == ink::ModelFamily::Qwen4) mp.arch = ModelArch::Qwen4;
                    else if (fam.family == ink::ModelFamily::Ergo) mp.arch = ModelArch::Ergo;
                    else if (fam.family == ink::ModelFamily::Inkling2) mp.arch = ModelArch::Inkling2;
                    else if (fam.family == ink::ModelFamily::DeepSeekV2MLA) mp.arch = ModelArch::DeepSeekV41Gguf;
                    else if (has_gguf) mp.arch = ModelArch::GenericGguf;
                }

                if (tc.contains("num_nextn_predict_layers") && tc["num_nextn_predict_layers"].as_int(0) > 0) {
                    mp.drafter_kind = DrafterKind::Mtp;
                }
            } catch (...) {}
        }
    } else if (has_gguf) {
        std::string arch_str;
        int64_t ctx = 0;
        int layers = 0;
        if (detail::detect_deepseek_gguf_arch(first_gguf, arch_str, ctx, layers)) {
            mp.arch = ModelArch::DeepSeekV41Gguf;
            mp.arch_name = arch_str;
            mp.quant_method = "gguf";
            mp.native_context_len = ctx;
            mp.num_layers = layers;
            mp.is_moe = true;
        } else {
            auto fam = ink::detect_model_family(first_gguf);
            mp.arch = ModelArch::GenericGguf;
            mp.arch_name = !fam.arch.empty() ? fam.arch : arch_str;
            mp.quant_method = "gguf";
            mp.native_context_len = fam.context_length > 0 ? fam.context_length : ctx;
            mp.num_layers = fam.num_layers > 0 ? fam.num_layers : layers;
            mp.is_moe = fam.is_moe;
        }
    }

    if (mp.arch == ModelArch::DeepSeekV41Exl3 || has_embedded_dspark_file) {
        mp.drafter_kind = DrafterKind::EmbeddedDSpark;
    }

    fs::path parent = p.parent_path();
    std::string base = p.filename().string();
    std::string stripped = detail::strip_quant_suffix(base);

    std::vector<fs::path> dflash_candidates{
        p / "dflash2",
        p / "Dflash2",
    };
    if (!parent.empty()) {
        dflash_candidates.push_back(parent / (base + "-Dflash2"));
        dflash_candidates.push_back(parent / (base + "-dflash2"));
        if (stripped != base) {
            dflash_candidates.push_back(parent / (stripped + "-Dflash2"));
            dflash_candidates.push_back(parent / (stripped + "-dflash2"));
        }
    }
    for (const auto& cand : dflash_candidates) {
        if (detail::is_dflash2_dir(cand)) {
            mp.detected_dflash2_dir = cand.string();
            mp.drafter_kind = DrafterKind::SiblingDFlash2;
            break;
        }
    }

    std::vector<fs::path> engram_candidates{p / "engram"};
    if (!parent.empty()) engram_candidates.push_back(parent / "engram");
    for (const auto& cand : engram_candidates) {
        std::string resolved = detail::resolve_engram_candidate(cand);
        if (!resolved.empty()) {
            mp.detected_engram_path = std::move(resolved);
            break;
        }
    }
    if (mp.detected_engram_path.empty() && !parent.empty() && fs::is_directory(parent, ec)) {
        std::vector<std::string> siblings;
        for (const auto& entry : fs::directory_iterator(parent, ec)) {
            if (!ec && entry.path() != p) {
                std::string resolved = detail::resolve_engram_candidate(entry.path());
                if (!resolved.empty()) siblings.push_back(std::move(resolved));
            }
        }
        std::sort(siblings.begin(), siblings.end());
        if (!siblings.empty()) mp.detected_engram_path = siblings.front();
    }

    std::vector<fs::path> profile_candidates;
    if (!moe_nvme_dir_hint.empty()) profile_candidates.push_back(fs::path(moe_nvme_dir_hint) / "expert-profile.txt");
    profile_candidates.push_back(p / "expert-profile.txt");
    profile_candidates.push_back(fs::path("/tmp/wg-ds-cold-moe/expert-profile.txt"));
    for (const auto& cand : profile_candidates) {
        if (detail::is_valid_expert_profile_file(cand)) {
            mp.detected_expert_profile_path = cand.string();
            break;
        }
    }

    return mp;
}

inline AutoResolution resolve_policy(const HardwareProfile& hw,
                                     const ModelProfile& model,
                                     uint64_t explicit_flags,
                                     const AutoConfig& current) {
    AutoResolution res;
    res.config = current;

    auto set_int = [&](ExplicitFlag f, const char* name, int& dst, int val, const std::string& reason) {
        if (has_flag(explicit_flags, f)) {
            res.decisions.push_back({name, std::to_string(dst), "kept explicit user value", true});
            return;
        }
        dst = val;
        res.decisions.push_back({name, std::to_string(val), reason, false});
    };
    auto set_double = [&](ExplicitFlag f, const char* name, double& dst, double val, const std::string& reason) {
        if (has_flag(explicit_flags, f)) {
            res.decisions.push_back({name, detail::format_double_gb(dst), "kept explicit user value", true});
            return;
        }
        dst = val;
        res.decisions.push_back({name, detail::format_double_gb(val), reason, false});
    };
    auto set_float = [&](ExplicitFlag f, const char* name, float& dst, float val, const std::string& reason) {
        if (has_flag(explicit_flags, f)) {
            res.decisions.push_back({name, detail::format_float_roundtrip(dst), "kept explicit user value", true});
            return;
        }
        dst = val;
        res.decisions.push_back({name, detail::format_float_roundtrip(val), reason, false});
    };
    auto set_str = [&](ExplicitFlag f, const char* name, std::string& dst, const std::string& val, const std::string& reason) {
        if (has_flag(explicit_flags, f)) {
            res.decisions.push_back({name, dst, "kept explicit user value", true});
            return;
        }
        dst = val;
        res.decisions.push_back({name, val, reason, false});
    };
    auto set_bool = [&](ExplicitFlag f, const char* name, bool& dst, bool val, const std::string& reason) {
        if (has_flag(explicit_flags, f)) {
            res.decisions.push_back({name, dst ? "on" : "off", "kept explicit user value", true});
            return;
        }
        dst = val;
        res.decisions.push_back({name, val ? "on" : "off", reason, false});
    };

    const bool draft_explicitly_disabled = has_flag(explicit_flags, ExplicitFlag::DraftK) && current.draft_k <= 0;
    const int tp = std::max(1, current.tp_size);
    const uint64_t mem_per_rank = hw.effective_memory_per_rank_bytes();
    const uint64_t weights_per_rank = (model.weight_bytes + static_cast<uint64_t>(tp) - 1ull) / static_cast<uint64_t>(tp);

    uint64_t usable_mem = 0;
    if (hw.unified_memory) {
        if (mem_per_rank <= 24ull * kGiB) {
            usable_mem = (mem_per_rank * 66ull) / 100ull;
        } else {
            usable_mem = mem_per_rank > 14ull * kGiB ? (mem_per_rank - 14ull * kGiB) : 0ull;
        }
    } else {
        usable_mem = mem_per_rank > 4ull * kGiB ? (mem_per_rank - 4ull * kGiB) : ((mem_per_rank * 85ull) / 100ull);
    }

    uint64_t planned_nvme_bytes = 0;
    auto can_alloc_nvme = [&](uint64_t need_bytes, const char* feature_name) -> bool {
        if (hw.nvme_is_tmpfs) {
            res.warnings.push_back(std::string("Skipping ") + feature_name +
                                   ": storage path is RAM-backed (tmpfs/ramfs)");
            return false;
        }
        if (hw.nvme_free_bytes < planned_nvme_bytes + need_bytes + kDiskSafetyMarginBytes) {
            res.warnings.push_back(std::string("Skipping ") + feature_name + ": insufficient free NVMe space (" +
                                   detail::format_gib(hw.nvme_free_bytes) + " free, need " +
                                   detail::format_gib(planned_nvme_bytes + need_bytes + kDiskSafetyMarginBytes) +
                                   " incl. 16 GiB margin)");
            return false;
        }
        return true;
    };

    auto clamp_to_native = [&](int target) -> int {
        if (model.native_context_len > 0 && model.native_context_len < target) {
            return static_cast<int>(model.native_context_len);
        }
        return target;
    };

    if (hw.nvme_hmb_suspected) {
        res.warnings.push_back("Detected HMB-only / DRAM-less NVMe; Cold-MoE and SSD cache p99 latency may degrade");
    }

    if (model.arch == ModelArch::DeepSeekV41Exl3 || model.arch == ModelArch::DeepSeekV41Gguf) {
        int target_slots = 8;
        int target_seq = 300000;
        if (mem_per_rank >= 96ull * kGiB) {
            target_slots = 8;
            target_seq = clamp_to_native(300000);
        } else if (mem_per_rank >= 48ull * kGiB) {
            target_slots = 4;
            target_seq = clamp_to_native(131072);
        } else {
            target_slots = 1;
            target_seq = clamp_to_native(32768);
        }
        set_int(ExplicitFlag::MaxSlots, "--max-slots", res.config.max_slots, target_slots,
                "sized for " + detail::format_gib(mem_per_rank) + "/rank DeepSeek KV footprint");
        set_int(ExplicitFlag::MaxSeqLen, "--max-seq-len", res.config.max_seq_len, target_seq,
                "matched to rank memory and model context window");
        int target_chunk = (mem_per_rank >= 96ull * kGiB) ? 2048 : 1024;
        set_int(ExplicitFlag::MaxChunk, "--max-chunk", res.config.max_chunk, target_chunk,
                "DeepSeek-V4.1 prefill chunk size balancing MoE weight reuse and UMA headroom");

        set_float(ExplicitFlag::RouterTopP, "--router-top-p", res.config.router_top_p, 1.0f,
                  "lossless DeepSeek-V4.1 MoE routing by default (opt-in --router-top-p 0.85 --router-min-k 3 for extra throughput)");
        set_int(ExplicitFlag::RouterMinK, "--router-min-k", res.config.router_min_k, 0,
                "inactive under lossless router-top-p 1.0");

        if (model.arch == ModelArch::DeepSeekV41Exl3) {
            int want_cold = 0;
            if (usable_mem >= weights_per_rank + 10ull * kGiB) {
                want_cold = 0;
            } else if (usable_mem >= weights_per_rank + 6ull * kGiB) {
                want_cold = 5;
            } else {
                want_cold = 10;
            }
            if (want_cold > 0) {
                uint64_t cold_bytes = (weights_per_rank * static_cast<uint64_t>(want_cold)) / 100ull;
                if (!has_flag(explicit_flags, ExplicitFlag::ColdMoePct) &&
                    !can_alloc_nvme(cold_bytes, "--cold-moe-pct")) {
                    want_cold = 0;
                } else {
                    planned_nvme_bytes += cold_bytes;
                }
            }
            set_int(ExplicitFlag::ColdMoePct, "--cold-moe-pct", res.config.cold_moe_pct, want_cold,
                    want_cold == 0 ? "weights fit with comfortable OS/KV headroom"
                                   : "offload coldest routed experts to NVMe for OS/KV headroom");

            if (res.config.cold_moe_pct > 0) {
                std::string default_nvme_dir = !res.config.rank_cache_dir.empty()
                                                   ? res.config.rank_cache_dir
                                                   : "/tmp/wg-ds-cold-moe";
                set_str(ExplicitFlag::MoeNvmeDir, "--moe-nvme-dir", res.config.moe_nvme_dir, default_nvme_dir,
                        "NVMe backing directory for Cold-MoE store");
                if (!model.detected_expert_profile_path.empty()) {
                    set_str(ExplicitFlag::HotExperts, "--hot-experts", res.config.hot_experts_path,
                            model.detected_expert_profile_path, "reusing existing expert-profile.txt");
                } else if (current.tp_rank == 0) {
                    set_str(ExplicitFlag::ExportExpertProfile, "--export-expert-profile",
                            res.config.export_expert_profile_path,
                            res.config.moe_nvme_dir + "/expert-profile.txt",
                            "collect live expert routing hits for warm restarts");
                }
            }
        }

        if (model.drafter_kind == DrafterKind::EmbeddedDSpark ||
            !model.detected_dspark_path.empty() || !current.dspark_path.empty()) {
            if (!draft_explicitly_disabled && !model.detected_dspark_path.empty() && model.arch != ModelArch::DeepSeekV41Exl3) {
                set_str(ExplicitFlag::DSpark, "--dspark", res.config.dspark_path,
                        model.detected_dspark_path, "detected sibling DSpark drafter");
            }
            set_int(ExplicitFlag::DraftK, "--draft-k", res.config.draft_k, 5,
                    "embedded/detected DSpark speculative drafter present");
        }

        if (current.tp_rank == 0 && !model.detected_engram_path.empty()) {
            set_str(ExplicitFlag::EngramPath, "--engram", res.config.engram_path,
                    model.detected_engram_path, "detected sibling Engram sidecar");
        }

        if (tp > 1) {
            if (!has_flag(explicit_flags, ExplicitFlag::RankCacheDir)) {
                if (can_alloc_nvme(weights_per_rank, "--rank-cache")) {
                    planned_nvme_bytes += weights_per_rank;
                    std::string default_rc = !res.config.moe_nvme_dir.empty()
                                                 ? (res.config.moe_nvme_dir + "/rank-cache")
                                                 : "/tmp/wg-rank-cache";
                    set_str(ExplicitFlag::RankCacheDir, "--rank-cache", res.config.rank_cache_dir,
                            default_rc, "pre-sharded TP rank cache for fast warm restarts");
                }
            } else {
                res.decisions.push_back({"--rank-cache", res.config.rank_cache_dir, "kept explicit user value", true});
            }
        }

        if (current.tp_rank == 0) {
            if (!has_flag(explicit_flags, ExplicitFlag::SsdCacheDir)) {
                double want_gb = 0.0;
                if (can_alloc_nvme(64ull * kGiB, "--ssd-cache")) {
                    want_gb = 64.0;
                    planned_nvme_bytes += 64ull * kGiB;
                } else if (!hw.nvme_is_tmpfs && hw.nvme_free_bytes >= planned_nvme_bytes + 16ull * kGiB + kDiskSafetyMarginBytes) {
                    res.warnings.pop_back();
                    want_gb = 16.0;
                    planned_nvme_bytes += 16ull * kGiB;
                }
                if (want_gb > 0.0) {
                    std::string default_ssd = !res.config.moe_nvme_dir.empty()
                                                  ? (res.config.moe_nvme_dir + "/ssd-cache")
                                                  : (!res.config.rank_cache_dir.empty()
                                                         ? (res.config.rank_cache_dir + "/ssd-cache")
                                                         : "/tmp/wg-ds-ssd-cache");
                    set_str(ExplicitFlag::SsdCacheDir, "--ssd-cache", res.config.ssd_cache_dir,
                            default_ssd, "NVMe prefix/slot spill cache with safe disk headroom");
                    set_double(ExplicitFlag::SsdCacheGb, "--ssd-cache-gb", res.config.ssd_cache_gb, want_gb,
                               "quota sized within available NVMe headroom");
                }
            } else {
                res.decisions.push_back({"--ssd-cache", res.config.ssd_cache_dir, "kept explicit user value", true});
                if (has_flag(explicit_flags, ExplicitFlag::SsdCacheGb)) {
                    res.decisions.push_back({"--ssd-cache-gb", detail::format_double_gb(res.config.ssd_cache_gb),
                                             "kept explicit user value", true});
                }
            }
        }
    } else if (model.arch == ModelArch::Qwen4) {
        const bool tight_mem = (mem_per_rank <= 24ull * kGiB) || (weights_per_rank > usable_mem);
        if (tight_mem) {
            set_int(ExplicitFlag::MaxSlots, "--max-slots", res.config.max_slots, 1,
                    "single slot to fit within tight memory budget (" + detail::format_gib(mem_per_rank) + ")");
            set_int(ExplicitFlag::MaxSeqLen, "--max-seq-len", res.config.max_seq_len, clamp_to_native(16384),
                    "bounded context length for low-memory stability");
            set_int(ExplicitFlag::MaxChunk, "--max-chunk", res.config.max_chunk, 512,
                    "compact prefill chunk to limit scratch memory");
            set_bool(ExplicitFlag::LowMem, "--low-mem", res.config.low_mem, true,
                     "enable low-memory streaming/offload mode");
            set_bool(ExplicitFlag::DisableVision, "--no-vision", res.config.disable_vision, true,
                     "free vision encoder weights under tight memory");
        } else if (hw.backend == "metal") {
            const int target_slots = (mem_per_rank >= 64ull * kGiB) ? 4 : 2;
            const int target_seq = (mem_per_rank >= 96ull * kGiB) ? clamp_to_native(262144) : clamp_to_native(65536);
            set_int(ExplicitFlag::MaxSlots, "--max-slots", res.config.max_slots, target_slots,
                    "sized for Apple Silicon Metal unified memory (" + detail::format_gib(mem_per_rank) + ")");
            set_int(ExplicitFlag::MaxSeqLen, "--max-seq-len", res.config.max_seq_len, target_seq,
                    "full resident context window on high-RAM unified memory");
            set_int(ExplicitFlag::MaxChunk, "--max-chunk", res.config.max_chunk, 2048,
                    "optimal Metal prefill chunk size");
            if (model.drafter_kind == DrafterKind::SiblingDFlash2 || !current.dflash2_dir.empty()) {
                if (!draft_explicitly_disabled && !model.detected_dflash2_dir.empty()) {
                    set_str(ExplicitFlag::DFlash2, "--dflash2", res.config.dflash2_dir,
                            model.detected_dflash2_dir, "detected sibling DFlash2 drafter");
                }
                set_int(ExplicitFlag::DraftK, "--draft-k", res.config.draft_k, 5,
                        "optimal DFlash2 draft width on Metal");
            }
        } else {
            int target_slots = 4;
            int target_seq = clamp_to_native(131072);
            int target_chunk = 2048;
            if (hw.unified_memory) {
                target_slots = (mem_per_rank >= 96ull * kGiB) ? 4 : 2;
                target_seq = clamp_to_native(131072);
                target_chunk = 4096;
            } else if (mem_per_rank >= 80ull * kGiB) {
                target_slots = 8;
                target_seq = clamp_to_native(131072);
                target_chunk = 2048;
            } else if (mem_per_rank >= 32ull * kGiB) {
                target_slots = 4;
                target_seq = clamp_to_native(65536);
                target_chunk = 2048;
            } else {
                target_slots = 2;
                target_seq = clamp_to_native(32768);
                target_chunk = 1024;
            }
            set_int(ExplicitFlag::MaxSlots, "--max-slots", res.config.max_slots, target_slots,
                    "sized for " + detail::format_gib(mem_per_rank) + " " +
                        (hw.unified_memory ? "unified memory" : "discrete VRAM"));
            set_int(ExplicitFlag::MaxSeqLen, "--max-seq-len", res.config.max_seq_len, target_seq,
                    "balanced context length for resident Qwen4 KV cache");
            set_int(ExplicitFlag::MaxChunk, "--max-chunk", res.config.max_chunk, target_chunk,
                    "optimal CUDA/ROCm prefill chunk size");
            if (model.drafter_kind == DrafterKind::SiblingDFlash2 || !current.dflash2_dir.empty()) {
                if (!draft_explicitly_disabled && !model.detected_dflash2_dir.empty()) {
                    set_str(ExplicitFlag::DFlash2, "--dflash2", res.config.dflash2_dir,
                            model.detected_dflash2_dir, "detected sibling DFlash2 drafter");
                }
                set_int(ExplicitFlag::DraftK, "--draft-k", res.config.draft_k, 7,
                        "optimal DFlash2 draft width on CUDA/ROCm");
            }
        }
    } else if (model.arch == ModelArch::Inkling2) {
        const bool tight_mem = (mem_per_rank <= 24ull * kGiB) || (weights_per_rank > usable_mem);
        if (tight_mem) {
            set_int(ExplicitFlag::MaxSlots, "--max-slots", res.config.max_slots, 1, "low-memory single-slot mode");
            set_int(ExplicitFlag::MaxSeqLen, "--max-seq-len", res.config.max_seq_len, clamp_to_native(16384),
                    "bounded context for low-memory stability");
            set_int(ExplicitFlag::MaxChunk, "--max-chunk", res.config.max_chunk, 512, "compact prefill chunk");
            set_bool(ExplicitFlag::LowMem, "--low-mem", res.config.low_mem, true, "enable low-memory mode");
            set_bool(ExplicitFlag::DisableVision, "--no-vision", res.config.disable_vision, true,
                     "disable vision encoder under tight memory");
        } else {
            int target_slots = (mem_per_rank >= 80ull * kGiB) ? 8 : 4;
            int target_seq = (mem_per_rank >= 80ull * kGiB) ? clamp_to_native(131072) : clamp_to_native(65536);
            int target_chunk = (mem_per_rank >= 80ull * kGiB) ? 2048 : 1024;
            set_int(ExplicitFlag::MaxSlots, "--max-slots", res.config.max_slots, target_slots,
                    "sized for Inkling2 resident memory budget");
            set_int(ExplicitFlag::MaxSeqLen, "--max-seq-len", res.config.max_seq_len, target_seq,
                    "matched to memory headroom");
            set_int(ExplicitFlag::MaxChunk, "--max-chunk", res.config.max_chunk, target_chunk,
                    "balanced prefill throughput");
            if (model.drafter_kind != DrafterKind::None || !current.dflash2_dir.empty()) {
                if (!draft_explicitly_disabled && !model.detected_dflash2_dir.empty()) {
                    set_str(ExplicitFlag::DFlash2, "--dflash2", res.config.dflash2_dir,
                            model.detected_dflash2_dir, "detected sibling DFlash2 drafter");
                }
                set_int(ExplicitFlag::DraftK, "--draft-k", res.config.draft_k,
                        (hw.backend == "metal") ? 5 : 7, "speculative drafter present");
            }
        }
    } else if (model.arch == ModelArch::Ergo) {
        int target_slots = (mem_per_rank >= 96ull * kGiB) ? 4 : 2;
        int target_seq = (mem_per_rank >= 96ull * kGiB) ? clamp_to_native(131072) : clamp_to_native(32768);
        set_int(ExplicitFlag::MaxSlots, "--max-slots", res.config.max_slots, target_slots,
                "sized for Ergo MoE memory footprint");
        set_int(ExplicitFlag::MaxSeqLen, "--max-seq-len", res.config.max_seq_len, target_seq,
                "matched to rank memory budget");
        set_int(ExplicitFlag::MaxChunk, "--max-chunk", res.config.max_chunk, 4096,
                "optimal Ergo prefill chunk size");
        if (model.drafter_kind != DrafterKind::None || !current.dflash2_dir.empty()) {
            if (!draft_explicitly_disabled && !model.detected_dflash2_dir.empty()) {
                set_str(ExplicitFlag::DFlash2, "--dflash2", res.config.dflash2_dir,
                        model.detected_dflash2_dir, "detected sibling DFlash2 drafter");
            }
            set_int(ExplicitFlag::DraftK, "--draft-k", res.config.draft_k, 5, "speculative drafter present");
        }
    } else {
        int target_slots = 4;
        int target_seq = clamp_to_native(65536);
        bool want_kv_q8 = false;
        if (mem_per_rank <= 16ull * kGiB) {
            target_slots = 1;
            target_seq = clamp_to_native(16384);
            want_kv_q8 = true;
        } else if (mem_per_rank <= 32ull * kGiB) {
            target_slots = 2;
            target_seq = clamp_to_native(32768);
            want_kv_q8 = true;
        }
        set_int(ExplicitFlag::MaxSlots, "--max-slots", res.config.max_slots, target_slots,
                "sized for available host/GPU memory");
        set_int(ExplicitFlag::MaxSeqLen, "--max-seq-len", res.config.max_seq_len, target_seq,
                "bounded to model native context and memory budget");
        if (want_kv_q8 && !has_flag(explicit_flags, ExplicitFlag::KvInt4)) {
            set_bool(ExplicitFlag::KvQ8, "--kv-q8", res.config.kv_q8, true,
                     "halve KV cache RAM on <=32 GiB host");
        }
    }

    return res;
}

inline std::string format_summary(const HardwareProfile& hw,
                                  const ModelProfile& model,
                                  const AutoResolution& res) {
    std::ostringstream oss;
    oss << "[warpgrid-auto] Hardware: backend=" << hw.backend
        << ", gpu=" << (hw.gpu_name.empty() ? "none" : hw.gpu_name)
        << " (x" << hw.gpu_count << ", " << detail::format_gib(hw.effective_memory_per_rank_bytes())
        << (hw.unified_memory ? " unified" : " dedicated") << ")"
        << ", ram=" << detail::format_gib(hw.os_avail_ram_bytes) << "/" << detail::format_gib(hw.os_total_ram_bytes)
        << ", cpu=" << hw.cpu_threads << "T (" << hw.cpu_isa << ")"
        << ", nvme_free=" << detail::format_gib(hw.nvme_free_bytes)
        << (hw.nvme_is_tmpfs ? " [tmpfs]" : "");
    if (!hw.rdma_interfaces.empty()) {
        oss << ", rdma=";
        for (size_t i = 0; i < hw.rdma_interfaces.size(); ++i) {
            if (i) oss << ",";
            oss << hw.rdma_interfaces[i];
        }
    }
    oss << "\n";

    oss << "[warpgrid-auto] Model: arch=" << model_arch_name(model.arch);
    if (!model.quant_method.empty()) oss << " (" << model.quant_method << ")";
    oss << ", weights=" << detail::format_gib(model.weight_bytes)
        << ", native_ctx=" << model.native_context_len
        << ", drafter=" << drafter_kind_name(model.drafter_kind);
    if (res.config.tp_size > 1) {
        oss << ", tp=" << res.config.tp_size << " (rank " << res.config.tp_rank << ")";
    }
    oss << "\n";

    for (const auto& d : res.decisions) {
        oss << "[warpgrid-auto]   " << d.flag << " " << d.value
            << (d.user_overridden ? "  [user override]" : "")
            << "  (" << d.reason << ")\n";
    }
    for (const auto& w : res.warnings) {
        oss << "[warpgrid-auto] WARN: " << w << "\n";
    }
    return oss.str();
}

inline std::string format_equivalent_cli(const std::string& exe,
                                         const std::string& model_path,
                                         const AutoConfig& cfg) {
    std::ostringstream oss;
    oss << detail::shell_quote_if_needed(exe.empty() ? "./warpgrid" : exe);
    if (!model_path.empty()) oss << " --model " << detail::shell_quote_if_needed(model_path);
    if (cfg.tp_size > 1) {
        oss << " --tp-size " << cfg.tp_size << " --tp-rank " << cfg.tp_rank;
    }
    oss << " --max-slots " << cfg.max_slots
        << " --max-seq-len " << cfg.max_seq_len
        << " --max-chunk " << cfg.max_chunk;
    if (cfg.cold_moe_pct > 0) {
        oss << " --cold-moe-pct " << cfg.cold_moe_pct;
        if (!cfg.moe_nvme_dir.empty()) oss << " --moe-nvme-dir " << detail::shell_quote_if_needed(cfg.moe_nvme_dir);
        if (!cfg.hot_experts_path.empty()) oss << " --hot-experts " << detail::shell_quote_if_needed(cfg.hot_experts_path);
        if (!cfg.export_expert_profile_path.empty()) {
            oss << " --export-expert-profile " << detail::shell_quote_if_needed(cfg.export_expert_profile_path);
        }
    }
    if (!cfg.dflash2_dir.empty()) oss << " --dflash2 " << detail::shell_quote_if_needed(cfg.dflash2_dir);
    if (!cfg.dspark_path.empty()) oss << " --dspark " << detail::shell_quote_if_needed(cfg.dspark_path);
    if (cfg.draft_k > 0) oss << " --draft-k " << cfg.draft_k;
    if (cfg.router_top_p < 0.9999f) {
        oss << " --router-top-p " << detail::format_float_roundtrip(cfg.router_top_p)
            << " --router-min-k " << cfg.router_min_k;
    }
    if (!cfg.rank_cache_dir.empty()) oss << " --rank-cache " << detail::shell_quote_if_needed(cfg.rank_cache_dir);
    if (!cfg.ssd_cache_dir.empty()) {
        oss << " --ssd-cache " << detail::shell_quote_if_needed(cfg.ssd_cache_dir)
            << " --ssd-cache-gb " << detail::format_double_gb(cfg.ssd_cache_gb);
    }
    if (!cfg.engram_path.empty()) oss << " --engram " << detail::shell_quote_if_needed(cfg.engram_path);
    if (cfg.low_mem) oss << " --low-mem";
    if (cfg.disable_vision) oss << " --no-vision";
    if (cfg.kv_int4) oss << " --kv-int4";
    else if (cfg.kv_q8) oss << " --kv-q8";
    return oss.str();
}

}
