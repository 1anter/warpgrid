#pragma once

#include "../../hicache_policy.hpp"

namespace ink {

struct Qwen4CudaSsdLayout {
    bool fp8_kv = false;
    int n_full = 0;
    int n_lin = 0;
    int kv_heads_loc = 0;
    int head_dim = 0;
    int hidden_size = 0;
    int indexer_compress_ratio = 4;
    int indexer_head_dim = 128;
    int max_seq_len = 32768;

    size_t blk_kv_bytes = 0;
    size_t blk_sc_bytes = 0;
    size_t blk_idx_bytes = 0;

    size_t conv_bytes = 0;
    size_t ssm_bytes = 0;
    size_t tail_bytes = 0;
    size_t ple_tok_hist_bytes = 0;
    size_t ple_conv_bytes = 0;

    uint32_t expected_flags() const noexcept {
        return fp8_kv ? kSsdKvFlagQwen4CudaFp8 : kSsdKvFlagQwen4CudaBf16;
    }

    size_t per_layer_block_bytes() const noexcept {
        return fp8_kv
            ? (2u * blk_kv_bytes + 2u * blk_sc_bytes + blk_idx_bytes)
            : (2u * blk_kv_bytes + blk_idx_bytes);
    }

    size_t expected_global_bytes(int num_blocks) const noexcept {
        if (num_blocks <= 0 || n_full <= 0) return 0;
        const size_t plb = per_layer_block_bytes();
        const size_t total_blks = static_cast<size_t>(n_full) * static_cast<size_t>(num_blocks);
        if (plb > 0 && total_blks > std::numeric_limits<size_t>::max() / plb) return 0;
        return total_blks * plb;
    }

    size_t expected_local_bytes() const noexcept {
        if (n_lin < 0 || n_full <= 0) return 0;
        return sizeof(int32_t)
             + static_cast<size_t>(n_lin) * (conv_bytes + ssm_bytes)
             + static_cast<size_t>(n_full) * tail_bytes
             + ple_tok_hist_bytes
             + ple_conv_bytes;
    }
};

struct Qwen4CudaHostPoolView {
    std::vector<uint8_t*> kv_k;
    std::vector<uint8_t*> kv_v;
    std::vector<uint8_t*> kv_k_scale;
    std::vector<uint8_t*> kv_v_scale;
    std::vector<uint8_t*> kv_idx;

    std::vector<uint8_t*> snap_lin_conv;
    std::vector<uint8_t*> snap_lin_ssm;
    std::vector<uint8_t*> snap_idx_tail;
    uint8_t* snap_ple_tok_hist = nullptr;
    uint8_t* snap_ple_conv = nullptr;
    int32_t snap_pos = 0;
};

inline bool qwen4_cuda_build_planes_and_slices(
    const Qwen4CudaSsdLayout& lay,
    const Qwen4CudaHostPoolView& view,
    bool for_read,
    std::vector<HiCacheKvBlockPlane>& planes,
    std::vector<HiCacheBlobSlice>& slices)
{
    if (lay.n_full <= 0 || lay.n_lin < 0) return false;
    if (static_cast<int>(view.kv_k.size()) != lay.n_full ||
        static_cast<int>(view.kv_v.size()) != lay.n_full ||
        static_cast<int>(view.kv_idx.size()) != lay.n_full ||
        static_cast<int>(view.snap_lin_conv.size()) != lay.n_lin ||
        static_cast<int>(view.snap_lin_ssm.size()) != lay.n_lin ||
        static_cast<int>(view.snap_idx_tail.size()) != lay.n_full ||
        !view.snap_ple_tok_hist || !view.snap_ple_conv) {
        return false;
    }
    if (lay.fp8_kv &&
        (static_cast<int>(view.kv_k_scale.size()) != lay.n_full ||
         static_cast<int>(view.kv_v_scale.size()) != lay.n_full)) {
        return false;
    }

    auto mk_plane = [for_read](uint8_t* ptr, size_t bytes) -> HiCacheKvBlockPlane {
        return for_read ? HiCacheKvBlockPlane{ptr, nullptr, bytes} : HiCacheKvBlockPlane{nullptr, ptr, bytes};
    };
    auto mk_slice = [for_read](uint8_t* ptr, size_t bytes) -> HiCacheBlobSlice {
        return for_read ? HiCacheBlobSlice{ptr, nullptr, bytes} : HiCacheBlobSlice{nullptr, ptr, bytes};
    };

    planes.clear();
    planes.reserve(static_cast<size_t>(lay.n_full) * (lay.fp8_kv ? 5u : 3u));
    for (int fi = 0; fi < lay.n_full; ++fi) {
        planes.push_back(mk_plane(view.kv_k[fi], lay.blk_kv_bytes));
        planes.push_back(mk_plane(view.kv_v[fi], lay.blk_kv_bytes));
        if (lay.fp8_kv) {
            planes.push_back(mk_plane(view.kv_k_scale[fi], lay.blk_sc_bytes));
            planes.push_back(mk_plane(view.kv_v_scale[fi], lay.blk_sc_bytes));
        }
        planes.push_back(mk_plane(view.kv_idx[fi], lay.blk_idx_bytes));
    }

    slices.clear();
    slices.reserve(static_cast<size_t>(lay.n_lin) * 2u + static_cast<size_t>(lay.n_full) + 2u);
    for (int li = 0; li < lay.n_lin; ++li) {
        slices.push_back(mk_slice(view.snap_lin_conv[li], lay.conv_bytes));
        slices.push_back(mk_slice(view.snap_lin_ssm[li], lay.ssm_bytes));
    }
    for (int fi = 0; fi < lay.n_full; ++fi) {
        slices.push_back(mk_slice(view.snap_idx_tail[fi], lay.tail_bytes));
    }
    slices.push_back(mk_slice(view.snap_ple_tok_hist, lay.ple_tok_hist_bytes));
    slices.push_back(mk_slice(view.snap_ple_conv, lay.ple_conv_bytes));
    return true;
}

inline bool qwen4_cuda_pack_ssd_payload_from_host(
    const Qwen4CudaSsdLayout& lay,
    const Qwen4CudaHostPoolView& src,
    const std::vector<int64_t>& tokens,
    int num_blocks,
    int num_kv_blocks,
    const std::vector<int32_t>& phys_blocks,
    SsdKvPayload& out_payload)
{
    const int max_blocks_per_seq = (lay.max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    if (num_blocks <= 0 || num_blocks > max_blocks_per_seq) return false;
    std::vector<HiCacheKvBlockPlane> planes;
    std::vector<HiCacheBlobSlice> slices;
    if (!qwen4_cuda_build_planes_and_slices(lay, src, true, planes, slices)) return false;

    SsdKvEntryHeader hdr{};
    hdr.num_blocks        = static_cast<uint32_t>(num_blocks);
    hdr.num_global_visits = static_cast<uint32_t>(lay.n_full);
    hdr.num_local_visits  = static_cast<uint32_t>(lay.n_lin);
    hdr.kv_dim            = static_cast<uint32_t>(lay.kv_heads_loc * lay.head_dim);
    hdr.num_kv_heads      = static_cast<uint32_t>(lay.kv_heads_loc);
    hdr.hidden_size       = static_cast<uint32_t>(lay.hidden_size);
    hdr.local_cap         = static_cast<uint32_t>(lay.indexer_compress_ratio);
    hdr.flags             = lay.expected_flags();

    return hicache_pack_kv_blocks_and_snapshot(
        hdr, tokens, num_blocks, num_kv_blocks, phys_blocks,
        src.snap_pos, planes, slices, out_payload);
}

inline bool qwen4_cuda_validate_ssd_payload(
    const Qwen4CudaSsdLayout& lay,
    const SsdKvPayload& payload,
    int& out_num_blocks)
{
    out_num_blocks = 0;
    if (payload.hdr.flags != lay.expected_flags()) return false;
    const int max_blocks_per_seq = (lay.max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    const int num_blocks = static_cast<int>(payload.hdr.num_blocks);
    if (num_blocks <= 0 || num_blocks > max_blocks_per_seq) return false;
    if (static_cast<int>(payload.hdr.num_global_visits) != lay.n_full ||
        static_cast<int>(payload.hdr.num_local_visits) != lay.n_lin ||
        static_cast<int>(payload.hdr.kv_dim) != lay.kv_heads_loc * lay.head_dim ||
        static_cast<int>(payload.hdr.num_kv_heads) != lay.kv_heads_loc ||
        static_cast<int>(payload.hdr.hidden_size) != lay.hidden_size ||
        static_cast<int>(payload.hdr.local_cap) != lay.indexer_compress_ratio) {
        return false;
    }
    const size_t expected_g = lay.expected_global_bytes(num_blocks);
    const size_t expected_l = lay.expected_local_bytes();
    if (expected_g == 0 || expected_l == 0) return false;
    if (payload.global_kv_raw.size() != expected_g ||
        payload.local_snap_raw.size() != expected_l ||
        payload.tokens.size() != static_cast<size_t>(num_blocks) * kKvBlockSize) {
        return false;
    }
    int32_t sn_pos = 0;
    std::memcpy(&sn_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    if (sn_pos != num_blocks * kKvBlockSize) return false;
    out_num_blocks = num_blocks;
    return true;
}

inline bool qwen4_cuda_unpack_ssd_payload_to_host(
    const Qwen4CudaSsdLayout& lay,
    const SsdKvPayload& payload,
    const std::vector<int32_t>& phys_blocks,
    int num_kv_blocks,
    Qwen4CudaHostPoolView& dst)
{
    int num_blocks = 0;
    if (!qwen4_cuda_validate_ssd_payload(lay, payload, num_blocks)) return false;
    std::vector<HiCacheKvBlockPlane> planes;
    std::vector<HiCacheBlobSlice> slices;
    if (!qwen4_cuda_build_planes_and_slices(lay, dst, false, planes, slices)) return false;

    int32_t sn_pos = 0;
    if (!hicache_unpack_kv_blocks_and_snapshot(
            payload, num_kv_blocks, phys_blocks, planes, slices, &sn_pos)) {
        return false;
    }
    dst.snap_pos = sn_pos;
    return true;
}

}
