#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

namespace warpgrid::vulkan {

struct MatrixRowSlice {
    uint32_t row_start = 0;
    uint32_t row_count = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;
};

inline std::vector<MatrixRowSlice> plan_matrix_row_slices(uint32_t total_rows, uint64_t row_bytes,
                                                          uint64_t max_ssbo_bytes, uint64_t offset_align = 4) {
    std::vector<MatrixRowSlice> slices;
    if (total_rows == 0 || row_bytes == 0 || max_ssbo_bytes == 0) return slices;
    if (row_bytes > max_ssbo_bytes) return slices;
    const uint64_t align = std::max<uint64_t>(1ull, offset_align);
    uint64_t max_rows_per_slice = max_ssbo_bytes / row_bytes;
    if (max_rows_per_slice == 0) return slices;
    if (max_rows_per_slice < total_rows && align > 1) {
        while (max_rows_per_slice > 0 && ((max_rows_per_slice * row_bytes) % align) != 0) {
            --max_rows_per_slice;
        }
        if (max_rows_per_slice == 0) return slices;
    }
    uint32_t row = 0;
    while (row < total_rows) {
        const uint32_t cnt = static_cast<uint32_t>(
            std::min<uint64_t>(max_rows_per_slice, static_cast<uint64_t>(total_rows - row)));
        MatrixRowSlice sl;
        sl.row_start = row;
        sl.row_count = cnt;
        sl.byte_offset = static_cast<uint64_t>(row) * row_bytes;
        sl.byte_size = static_cast<uint64_t>(cnt) * row_bytes;
        slices.push_back(sl);
        row += cnt;
    }
    return slices;
}

struct MobilePagedKvPlan {
    uint32_t total_blocks = 0;
    uint32_t blocks_per_slab = 0;
    uint32_t num_slabs = 0;
    uint64_t bytes_per_block = 0;
    uint64_t total_bytes = 0;
    bool fits_single_ssbo = false;
};

inline MobilePagedKvPlan plan_mobile_paged_kv(uint32_t max_seq, uint32_t block_size, uint64_t bytes_per_token,
                                              uint64_t max_ssbo_bytes) {
    MobilePagedKvPlan p;
    if (max_seq == 0 || block_size == 0 || bytes_per_token == 0 || max_ssbo_bytes == 0) return p;
    p.bytes_per_block = static_cast<uint64_t>(block_size) * bytes_per_token;
    if (p.bytes_per_block > max_ssbo_bytes) return p;
    p.total_blocks = (max_seq + block_size - 1u) / block_size;
    p.total_bytes = static_cast<uint64_t>(p.total_blocks) * p.bytes_per_block;
    const uint64_t cap_blocks = max_ssbo_bytes / p.bytes_per_block;
    p.blocks_per_slab = static_cast<uint32_t>(std::min<uint64_t>(p.total_blocks, cap_blocks));
    if (p.blocks_per_slab == 0) return p;
    p.num_slabs = (p.total_blocks + p.blocks_per_slab - 1u) / p.blocks_per_slab;
    p.fits_single_ssbo = (p.num_slabs == 1u);
    return p;
}

struct SubgroupPolicy {
    bool use_subgroups = false;
    uint32_t pinned_subgroup_size = 0;
};

inline SubgroupPolicy select_mobile_subgroup_policy(uint32_t vendor_id, uint32_t subgroup_size, uint32_t min_sg,
                                                    uint32_t max_sg, bool has_arith, bool has_ssc) {
    SubgroupPolicy pol;
    const bool sg_min_ok = (min_sg == 0 || min_sg >= 8);
    if (!has_arith || subgroup_size < 8 || !sg_min_ok) return pol;
    if (vendor_id == 0x1010u && subgroup_size >= 64u) {
        return pol;
    }
    pol.use_subgroups = true;
    if (has_ssc && vendor_id == 0x8086u && min_sg <= 32u && max_sg >= 32u) {
        pol.pinned_subgroup_size = 32u;
    }
    return pol;
}

enum class BackendChoice { Auto, Cpu, Vulkan, Invalid };

inline BackendChoice parse_backend_choice(const std::string& arg) {
    std::string lo = arg;
    for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lo == "vulkan" || lo == "vk") return BackendChoice::Vulkan;
    if (lo == "cpu") return BackendChoice::Cpu;
    if (lo == "auto") return BackendChoice::Auto;
    return BackendChoice::Invalid;
}

}
