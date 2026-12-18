#pragma once
#include "exl3_math.hpp"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ink {

inline constexpr uint32_t kExl3SupportedBitsX2[] = {3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 16u};

inline constexpr bool exl3_is_supported_bits_x2(uint32_t bits_x2) noexcept {
    return bits_x2 == 3u || bits_x2 == 4u || bits_x2 == 5u || bits_x2 == 6u ||
           bits_x2 == 7u || bits_x2 == 8u || bits_x2 == 10u || bits_x2 == 12u || bits_x2 == 16u;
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

}
