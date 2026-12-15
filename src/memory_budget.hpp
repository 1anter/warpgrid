#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>

namespace ink {

/** Parses "<key> <value> kB" from one meminfo line. False if the key matches but value/unit are invalid. */
inline bool parse_meminfo_kb_line(const char* line, const char* key, bool& matched, double& out_mib) {
    matched = false;
    const size_t klen = std::strlen(key);
    if (std::strncmp(line, key, klen) != 0) return true;
    matched = true;
    unsigned long long kb = 0;
    char unit[8] = {0};
    if (std::sscanf(line + klen, " %llu %7s", &kb, unit) != 2 || std::strcmp(unit, "kB") != 0) return false;
    out_mib = (double)kb / 1024.0;
    return true;
}

/**
 * Parses MemTotal / MemAvailable (kB) from a /proc/meminfo-formatted file. Returns false (and zeroes both
 * outputs) if either is missing or has an invalid value/unit.
 */
inline bool parse_meminfo_file(const char* path, double& total_mib, double& avail_mib) {
    total_mib = 0.0;
    avail_mib = 0.0;
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    char line[256];
    double tot = 0.0, avail = 0.0;
    bool have_total = false, have_avail = false, bad = false;
    while (!bad && (!have_total || !have_avail) && std::fgets(line, sizeof(line), f)) {
        bool matched = false;
        if (!parse_meminfo_kb_line(line, "MemTotal:", matched, tot)) bad = true;
        else if (matched) have_total = true;
        else if (!parse_meminfo_kb_line(line, "MemAvailable:", matched, avail)) bad = true;
        else if (matched) have_avail = true;
    }
    std::fclose(f);
    if (bad || !have_total || !have_avail) {
        total_mib = 0.0;
        avail_mib = 0.0;
        return false;
    }
    total_mib = tot;
    avail_mib = avail;
    return true;
}

/** MemTotal of this host in bytes, or 0 when /proc/meminfo is unavailable. */
inline size_t read_mem_total_bytes() {
    double total_mib = 0.0, avail_mib = 0.0;
    if (!parse_meminfo_file("/proc/meminfo", total_mib, avail_mib)) return 0;
    return static_cast<size_t>(total_mib * 1024.0 * 1024.0);
}

/** MemAvailable of this host in bytes, or 0 when /proc/meminfo is unavailable. */
inline size_t read_mem_available_bytes() {
    double total_mib = 0.0, avail_mib = 0.0;
    if (!parse_meminfo_file("/proc/meminfo", total_mib, avail_mib)) return 0;
    return static_cast<size_t>(avail_mib * 1024.0 * 1024.0);
}

/**
 * Memory facts used to size the MoE expert pool.
 * On an integrated GPU (Jetson, unified memory) free_bytes describes system RAM, so
 * mem_available_bytes (MemAvailable from /proc/meminfo) is preferred when known.
 * requested_gb <= 0 means no explicit --vram-budget.
 */
struct ExpertPoolInputs {
    bool integrated = false;
    size_t total_bytes = 0;
    size_t free_bytes = 0;
    size_t mem_available_bytes = 0;
    double requested_gb = 0.0;
};

/** Bytes of host RAM kept free for the OS and runtime on an integrated GPU: max(1 GiB, total / 8). */
inline size_t integrated_host_reserve_bytes(size_t total_bytes) {
    constexpr size_t GiB = 1ULL << 30;
    return std::max(GiB, total_bytes / 8);
}

/**
 * Bytes of host RAM the automatic expert pool leaves free on an integrated GPU: max(512 MiB, total / 16).
 * Smaller than the host reserve because the pool is the main consumer of RAM there: on an 8 GB
 * Jetson Orin Nano a 2.9 GiB pool decoded about twice as fast as the 2.4 GiB one the host reserve
 * allowed, with swap staying under 160 MiB.
 */
inline size_t integrated_pool_reserve_bytes(size_t total_bytes) {
    constexpr size_t MiB = 1ULL << 20;
    return std::max(512 * MiB, total_bytes / 16);
}

namespace detail {
inline size_t sub_floor0(size_t a, size_t b) { return a > b ? a - b : 0; }
inline size_t gb_to_bytes(double gb) { return gb > 0.0 ? static_cast<size_t>(gb * 1024.0 * 1024.0 * 1024.0) : 0; }
inline size_t integrated_available_bytes(const ExpertPoolInputs& in) {
    return in.mem_available_bytes > 0 ? in.mem_available_bytes : in.free_bytes;
}
}

/**
 * Bytes the device can still give to model weights before the system is under pressure.
 * Discrete: free device memory. Integrated: available host RAM minus the host reserve.
 */
inline size_t device_headroom_bytes(const ExpertPoolInputs& in) {
    if (!in.integrated) return in.free_bytes;
    return detail::sub_floor0(detail::integrated_available_bytes(in), integrated_host_reserve_bytes(in.total_bytes));
}

/**
 * Size of the expert pool.
 * Discrete: free - 420 MiB, capped by requested_gb as a total device budget.
 * Integrated: requested_gb is the pool size itself (capped to available - 512 MiB);
 * without a request the pool takes what is available minus integrated_pool_reserve_bytes.
 */
inline size_t plan_expert_pool_bytes(const ExpertPoolInputs& in) {
    constexpr size_t MiB = 1ULL << 20;
    const size_t requested = detail::gb_to_bytes(in.requested_gb);
    if (!in.integrated) {
        size_t pool = detail::sub_floor0(in.free_bytes, 420 * MiB);
        if (requested > 0) {
            const size_t used = detail::sub_floor0(in.total_bytes, in.free_bytes);
            pool = std::min(pool, detail::sub_floor0(requested, used));
        }
        return pool;
    }
    if (requested > 0) {
        return std::min(requested, detail::sub_floor0(detail::integrated_available_bytes(in), 512 * MiB));
    }
    return detail::sub_floor0(detail::integrated_available_bytes(in), integrated_pool_reserve_bytes(in.total_bytes));
}

/**
 * True when a model file of file_bytes can be read whole into the page cache and still leave the
 * host reserve free: file + max(1 GiB, total / 8) <= MemAvailable. Unknown MemAvailable means no.
 */
inline bool should_prewarm_file(size_t file_bytes, size_t mem_available_bytes, size_t mem_total_bytes) {
    if (file_bytes == 0 || mem_available_bytes == 0) return false;
    const size_t reserve = integrated_host_reserve_bytes(mem_total_bytes);
    return file_bytes <= mem_available_bytes && reserve <= mem_available_bytes - file_bytes;
}

/** True when the estimated MoE weights do not comfortably fit (more than 72% of the headroom). */
inline bool should_enable_hybrid(size_t est_moe_bytes, const ExpertPoolInputs& in) {
    return static_cast<double>(est_moe_bytes) > 0.72 * static_cast<double>(device_headroom_bytes(in));
}

}
