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

inline uint32_t exl3_validate_expert_hidden_dim(
    const std::vector<int64_t>& w1_trellis_shape,
    const std::vector<int64_t>& w2_trellis_shape,
    const std::vector<int64_t>& w1_svh_shape,
    const std::vector<int64_t>& w2_suh_shape,
    uint32_t expected_latent_dim,
    const std::string& label = "") {
    const std::string ctx = label.empty() ? "" : (" for " + label);
    if (w1_trellis_shape.size() != 3u || w2_trellis_shape.size() != 3u ||
        w1_svh_shape.size() != 1u || w2_suh_shape.size() != 1u) {
        throw std::runtime_error("Invalid EXL3 expert tensor ranks" + ctx);
    }
    if (w1_trellis_shape[0] <= 0 || w1_trellis_shape[1] <= 0 ||
        w2_trellis_shape[0] <= 0 || w2_trellis_shape[1] <= 0) {
        throw std::runtime_error("Invalid EXL3 expert trellis shape" + ctx);
    }
    const int64_t lat_w1 = w1_trellis_shape[0] * 16;
    const int64_t lat_w2 = w2_trellis_shape[1] * 16;
    if (expected_latent_dim > 0u &&
        (lat_w1 != static_cast<int64_t>(expected_latent_dim) ||
         lat_w2 != static_cast<int64_t>(expected_latent_dim))) {
        throw std::runtime_error("EXL3 expert latent dim mismatch" + ctx +
                                 ": expected " + std::to_string(expected_latent_dim) +
                                 ", got w1=" + std::to_string(lat_w1) +
                                 ", w2=" + std::to_string(lat_w2));
    }
    const int64_t i_w1 = w1_trellis_shape[1] * 16;
    const int64_t i_w2 = w2_trellis_shape[0] * 16;
    const int64_t i_svh = w1_svh_shape[0];
    const int64_t i_suh = w2_suh_shape[0];
    if (i_w1 != i_w2 || i_w1 != i_svh || i_w1 != i_suh) {
        throw std::runtime_error("EXL3 expert hidden dim mismatch" + ctx +
                                 ": w1.trellis=" + std::to_string(i_w1) +
                                 ", w2.trellis=" + std::to_string(i_w2) +
                                 ", w1.svh=" + std::to_string(i_svh) +
                                 ", w2.suh=" + std::to_string(i_suh));
    }
    if (i_w1 < 128 || (i_w1 % 128) != 0) {
        throw std::runtime_error("EXL3 expert hidden dim must be >= 128 and divisible by 128" +
                                 ctx + ", got " + std::to_string(i_w1));
    }
    return static_cast<uint32_t>(i_w1);
}

struct Exl3MixedExpertLayout {
    std::vector<uint8_t> bits_x2;
    std::vector<uint64_t> offsets;
    std::vector<uint32_t> inter_dims;
    std::vector<uint64_t> inter_offsets;
    uint64_t total_bytes = 0ull;
    uint64_t total_inter_elems = 0ull;
    uint32_t uniform_bits_x2 = 0u;
    uint32_t uniform_stride_bytes = 0u;
    uint32_t uniform_inter = 0u;
    uint32_t max_bits_x2 = 0u;
    uint32_t max_stride_bytes = 0u;
    uint32_t max_inter = 0u;
    bool is_uniform = true;
    bool is_uniform_bits = true;
    bool is_uniform_inter = true;
};

inline Exl3MixedExpertLayout exl3_build_variable_expert_layout(
    uint32_t fixed_dim,
    bool inter_is_rows,
    const std::vector<uint8_t>& per_expert_bits_x2,
    const std::vector<uint32_t>& per_expert_inter) {
    if (per_expert_bits_x2.size() != per_expert_inter.size()) {
        throw std::runtime_error("EXL3 expert bits_x2 and inter_dims size mismatch");
    }
    Exl3MixedExpertLayout out;
    out.bits_x2 = per_expert_bits_x2;
    out.inter_dims = per_expert_inter;
    out.offsets.resize(per_expert_bits_x2.size(), 0ull);
    out.inter_offsets.resize(per_expert_bits_x2.size(), 0ull);
    if (per_expert_bits_x2.empty()) {
        return out;
    }
    uint32_t min_bx2 = 255u;
    uint32_t max_bx2 = 0u;
    uint32_t min_inter = UINT32_MAX;
    uint32_t max_inter = 0u;
    uint64_t running = 0ull;
    uint64_t running_inter = 0ull;
    for (size_t i = 0; i < per_expert_bits_x2.size(); ++i) {
        const uint32_t bx2 = static_cast<uint32_t>(per_expert_bits_x2[i]);
        const uint32_t inter = per_expert_inter[i];
        if (inter < 128u || (inter % 128u) != 0u) {
            throw std::runtime_error("EXL3 expert hidden dim must be >= 128 and divisible by 128");
        }
        const uint32_t rows_n = inter_is_rows ? inter : fixed_dim;
        const uint32_t cols_k = inter_is_rows ? fixed_dim : inter;
        const size_t bytes = exl3_matrix_trellis_bytes(rows_n, cols_k, bx2);
        out.offsets[i] = running;
        out.inter_offsets[i] = running_inter;
        running += static_cast<uint64_t>(bytes);
        running_inter += static_cast<uint64_t>(inter);
        if (bx2 < min_bx2) min_bx2 = bx2;
        if (bx2 > max_bx2) max_bx2 = bx2;
        if (inter < min_inter) min_inter = inter;
        if (inter > max_inter) max_inter = inter;
        if (bytes > static_cast<size_t>(out.max_stride_bytes)) {
            out.max_stride_bytes = static_cast<uint32_t>(bytes);
        }
    }
    out.total_bytes = running;
    out.total_inter_elems = running_inter;
    out.max_bits_x2 = max_bx2;
    out.max_inter = max_inter;
    out.is_uniform_bits = (min_bx2 == max_bx2);
    out.is_uniform_inter = (min_inter == max_inter);
    out.is_uniform = out.is_uniform_bits && out.is_uniform_inter;
    if (out.is_uniform_bits) {
        out.uniform_bits_x2 = min_bx2;
    }
    if (out.is_uniform_inter) {
        out.uniform_inter = min_inter;
    }
    if (out.is_uniform) {
        out.uniform_stride_bytes = out.max_stride_bytes;
    }
    return out;
}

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
    out.is_uniform_bits = (min_bx2 == max_bx2);
    out.is_uniform_inter = true;
    out.is_uniform = out.is_uniform_bits;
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
