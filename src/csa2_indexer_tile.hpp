#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

struct Csa2IndexerPrefillPlan {
    bool use_tiled = false;
    uint32_t tile_t = 32u;
    uint32_t tile_k = 128u;
    uint32_t grid_t = 0u;
    uint32_t grid_k = 0u;
    uint32_t max_n_elig = 0u;
    bool use_fast_radix = false;
};

static inline uint32_t csa2_f32_to_ordered_u32(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline Csa2IndexerPrefillPlan plan_csa2_indexer_prefill(
    uint32_t T,
    uint32_t start_pos,
    uint32_t n_comp,
    uint32_t n_idx_head,
    uint32_t idx_dim,
    uint32_t ratio,
    uint32_t top_k) {
    Csa2IndexerPrefillPlan plan{};
    if (T == 0u || ratio == 0u || top_k == 0u || n_comp == 0u) {
        return plan;
    }
    uint64_t end_pos = (uint64_t)start_pos + (uint64_t)T;
    uint64_t elig64 = end_pos / (uint64_t)ratio;
    uint32_t max_n_elig = (elig64 > (uint64_t)n_comp) ? n_comp : (uint32_t)elig64;
    plan.max_n_elig = max_n_elig;
    plan.use_fast_radix = (max_n_elig > top_k);

    if (T >= 8u && idx_dim == 128u && n_idx_head > 0u && n_idx_head <= 64u &&
        max_n_elig > top_k && max_n_elig >= 512u) {
        plan.use_tiled = true;
        plan.tile_t = 32u;
        plan.tile_k = 128u;
        plan.grid_t = (T + plan.tile_t - 1u) / plan.tile_t;
        plan.grid_k = (max_n_elig + plan.tile_k - 1u) / plan.tile_k;
    }
    return plan;
}

struct Csa2IndexerDecodeSplitPlan {
    uint32_t score_splits = 16u;
    bool use_multi_cta_topk = false;
    uint32_t topk_blocks = 1u;
};

static inline Csa2IndexerDecodeSplitPlan plan_csa2_indexer_decode_splits(
    uint32_t T,
    uint32_t max_comp) {
    Csa2IndexerDecodeSplitPlan plan{};
    if (T <= 2u) {
        plan.score_splits = (max_comp >= 65536u) ? 128u : 64u;
    } else if (T <= 8u) {
        plan.score_splits = (max_comp >= 65536u) ? 64u : 32u;
    } else {
        plan.score_splits = (max_comp >= 131072u) ? 32u : 16u;
    }
    if (T <= 8u && max_comp >= 32768u) {
        plan.use_multi_cta_topk = true;
        plan.topk_blocks = (T <= 2u) ? 48u : ((T <= 4u) ? 32u : 16u);
    }
    return plan;
}

struct Csa2IndexerTpShard {
    bool active = false;
    uint32_t shard_begin = 0u;
    uint32_t shard_len = 0u;
    uint32_t tail_begin = 0u;
};

static inline Csa2IndexerTpShard plan_csa2_indexer_tp_shard(
    uint32_t len,
    uint32_t n_comp,
    uint32_t top_k,
    int tp_size,
    int tp_rank) {
    Csa2IndexerTpShard sh{};
    if (tp_size > 1 && tp_rank >= 0 && tp_rank < tp_size &&
        n_comp > top_k && len >= (uint32_t)tp_size * 32u) {
        uint32_t slen = len / (uint32_t)tp_size;
        sh.active = true;
        sh.shard_begin = (uint32_t)tp_rank * slen;
        sh.shard_len = slen;
        sh.tail_begin = slen * (uint32_t)tp_size;
        return sh;
    }
    sh.active = false;
    sh.shard_begin = 0u;
    sh.shard_len = len;
    sh.tail_begin = len;
    return sh;
}

static inline void csa2_radix12_select_topk_host(
    const float* scores,
    uint32_t n_elig,
    uint32_t top_k,
    int32_t* out_idx) {
    if (top_k == 0u) {
        return;
    }
    if (n_elig <= top_k) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_idx[k] = (k < n_elig) ? (int32_t)k : -1;
        }
        return;
    }

    std::array<uint32_t, 4096> hist{};
    for (uint32_t c = 0u; c < n_elig; ++c) {
        uint32_t u = csa2_f32_to_ordered_u32(scores[c]);
        hist[u >> 20]++;
    }

    uint32_t rem = top_k;
    uint32_t bk = 0u;
    for (int b = 4095; b >= 0; --b) {
        uint32_t cnt = hist[(size_t)b];
        if (cnt >= rem) {
            bk = (uint32_t)b;
            break;
        }
        rem -= cnt;
    }

    struct Pair {
        uint32_t u;
        int32_t idx;
    };
    std::vector<Pair> selected;
    selected.reserve(top_k);
    uint32_t cnt_bk = hist[(size_t)bk];

    if (cnt_bk == rem) {
        for (uint32_t c = 0u; c < n_elig; ++c) {
            uint32_t u = csa2_f32_to_ordered_u32(scores[c]);
            if ((u >> 20) >= bk) {
                selected.push_back({u, (int32_t)c});
            }
        }
    } else if (cnt_bk <= 2048u) {
        std::vector<Pair> cands;
        cands.reserve(cnt_bk);
        for (uint32_t c = 0u; c < n_elig; ++c) {
            uint32_t u = csa2_f32_to_ordered_u32(scores[c]);
            uint32_t b = u >> 20;
            if (b > bk) {
                selected.push_back({u, (int32_t)c});
            } else if (b == bk) {
                cands.push_back({u, (int32_t)c});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Pair& a, const Pair& b) {
            if (a.u != b.u) return a.u > b.u;
            return a.idx < b.idx;
        });
        for (uint32_t i = 0u; i < rem; ++i) {
            selected.push_back(cands[i]);
        }
    } else {
        uint32_t thresh = bk << 20;
        uint32_t rem_k = rem;
        const uint32_t shifts[3] = {12u, 4u, 0u};
        const uint32_t widths[3] = {8u, 8u, 4u};
        for (int pass = 0; pass < 3; ++pass) {
            std::array<uint32_t, 256> h8{};
            uint32_t shift_u = shifts[pass];
            uint32_t bits = widths[pass];
            uint32_t mask_lo = (1u << bits) - 1u;
            uint32_t prefix_mask = ~((1u << (shift_u + bits)) - 1u);
            for (uint32_t c = 0u; c < n_elig; ++c) {
                uint32_t u = csa2_f32_to_ordered_u32(scores[c]);
                if ((u & prefix_mask) == thresh) {
                    h8[(u >> shift_u) & mask_lo]++;
                }
            }
            for (int b = (int)mask_lo; b >= 0; --b) {
                uint32_t cnt = h8[(size_t)b];
                if (cnt >= rem_k) {
                    thresh |= ((uint32_t)b << shift_u);
                    break;
                }
                rem_k -= cnt;
            }
        }
        uint32_t eq_taken = 0u;
        for (uint32_t c = 0u; c < n_elig; ++c) {
            uint32_t u = csa2_f32_to_ordered_u32(scores[c]);
            if (u > thresh) {
                selected.push_back({u, (int32_t)c});
            } else if (u == thresh && eq_taken < rem_k) {
                selected.push_back({u, (int32_t)c});
                eq_taken++;
            }
        }
    }

    if (top_k <= 512u) {
        std::sort(selected.begin(), selected.end(), [](const Pair& a, const Pair& b) {
            if (a.u != b.u) return a.u > b.u;
            return a.idx < b.idx;
        });
    }
    for (uint32_t k = 0u; k < top_k; ++k) {
        out_idx[k] = selected[k].idx;
    }
}

}
