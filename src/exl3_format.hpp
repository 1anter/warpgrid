#pragma once
#include "exl3_math.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ink {

inline constexpr uint32_t kExl3SupportedBitsX2[] = {
    2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u
};

inline constexpr bool exl3_is_supported_bits_x2(uint32_t bits_x2) noexcept {
    return bits_x2 >= 2u && bits_x2 <= 16u;
}

inline std::string exl3_format_shape_str(const std::vector<int64_t>& shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ",";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

inline uint32_t exl3_bits_x2_from_trellis_dim2(int64_t dim2, const std::string& name = "") {
    if (dim2 <= 0 || (dim2 % 8) != 0) {
        throw std::runtime_error("Invalid EXL3 trellis dim2=" + std::to_string(dim2) +
                                 (name.empty() ? "" : (" for " + name)));
    }
    uint32_t bits_x2 = static_cast<uint32_t>(dim2 / 8);
    if (!exl3_is_supported_bits_x2(bits_x2)) {
        throw std::runtime_error("Unsupported EXL3 bits_x2=" + std::to_string(bits_x2) +
                                 (name.empty() ? "" : (" for " + name)));
    }
    return bits_x2;
}

inline size_t exl3_matrix_trellis_bytes(uint32_t rows_n, uint32_t cols_k, uint32_t bits_x2) {
    if ((rows_n % 16u) != 0u || (cols_k % 16u) != 0u || !exl3_is_supported_bits_x2(bits_x2)) {
        throw std::runtime_error("Invalid EXL3 matrix dimensions or bits_x2");
    }
    return static_cast<size_t>(cols_k / 16u) * static_cast<size_t>(rows_n / 16u) * static_cast<size_t>(exl3_tile_bytes(bits_x2));
}

inline uint32_t exl3_state_bit_end(uint32_t t_off, uint32_t bits_x2) noexcept {
    return ((t_off + 257u) * bits_x2) >> 1u;
}

struct Exl3MixedExpertLayout {
    std::vector<uint8_t> bits_x2;
    std::vector<uint64_t> offsets;
    uint64_t total_bytes = 0ull;
    uint32_t uniform_bits_x2 = 0u;
    uint32_t uniform_stride_bytes = 0u;
    uint32_t max_bits_x2 = 0u;
    uint32_t max_stride_bytes = 0u;
    bool is_uniform = true;
};

inline Exl3MixedExpertLayout exl3_build_mixed_expert_layout(
    uint32_t rows_n, uint32_t cols_k, const std::vector<uint8_t>& per_expert_bits_x2) {
    Exl3MixedExpertLayout out;
    out.bits_x2 = per_expert_bits_x2;
    out.offsets.resize(per_expert_bits_x2.size(), 0ull);
    if (per_expert_bits_x2.empty()) {
        return out;
    }
    uint32_t min_bx2 = 255u;
    uint32_t max_bx2 = 0u;
    uint64_t running = 0ull;
    for (size_t i = 0; i < per_expert_bits_x2.size(); ++i) {
        const uint32_t bx2 = static_cast<uint32_t>(per_expert_bits_x2[i]);
        const size_t bytes = exl3_matrix_trellis_bytes(rows_n, cols_k, bx2);
        out.offsets[i] = running;
        running += static_cast<uint64_t>(bytes);
        if (bx2 < min_bx2) min_bx2 = bx2;
        if (bx2 > max_bx2) max_bx2 = bx2;
        if (bytes > static_cast<size_t>(out.max_stride_bytes)) {
            out.max_stride_bytes = static_cast<uint32_t>(bytes);
        }
    }
    out.total_bytes = running;
    out.max_bits_x2 = max_bx2;
    out.is_uniform = (min_bx2 == max_bx2);
    if (out.is_uniform) {
        out.uniform_bits_x2 = min_bx2;
        out.uniform_stride_bytes = out.max_stride_bytes;
    }
    return out;
}

template <typename Fn>
inline void run_parallel_workers(uint32_t nthr, Fn&& worker) {
    if (nthr <= 1u) {
        worker(0u);
        return;
    }
    std::exception_ptr first_exc;
    std::mutex exc_mu;
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    threads.reserve(nthr);
    for (uint32_t ti = 0u; ti < nthr; ++ti) {
        threads.emplace_back([&, ti]() {
            try {
                if (failed.load(std::memory_order_relaxed)) return;
                worker(ti);
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(exc_mu);
                if (!first_exc) first_exc = std::current_exception();
            }
        });
    }
    for (auto& th : threads) {
        if (th.joinable()) th.join();
    }
    if (first_exc) {
        std::rethrow_exception(first_exc);
    }
}

}
