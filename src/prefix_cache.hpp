#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

namespace ink {

static constexpr int kKvBlockSize = 64;

inline uint64_t hash_kv_block(uint64_t parent_hash, const int64_t* tokens, int count = kKvBlockSize) {
    uint64_t h = parent_hash ^ 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < count; ++i) {
        uint64_t x = static_cast<uint64_t>(tokens[i]) + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

inline uint64_t hash_kv_block(uint64_t parent_hash, const int32_t* tokens, int count = kKvBlockSize) {
    std::array<int64_t, kKvBlockSize> tmp{};
    int n = std::min(count, kKvBlockSize);
    for (int i = 0; i < n; ++i) tmp[i] = static_cast<int64_t>(tokens[i]);
    return hash_kv_block(parent_hash, tmp.data(), n);
}

inline int compute_lcp_aligned(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    if (i == n && i > 0) --i;
    return static_cast<int>((i / kKvBlockSize) * kKvBlockSize);
}

inline int compute_lcp_aligned(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    if (i == n && i > 0) --i;
    return static_cast<int>((i / kKvBlockSize) * kKvBlockSize);
}

struct PrefixMatch {
    int hit_tokens = 0;                // Multiple of kKvBlockSize, strictly < prompt.size()
    std::vector<int32_t> phys_blocks;  // Length = hit_tokens / kKvBlockSize (pinned with ref_count++)
    int32_t snap_id = -1;              // Boundary snapshot ID for local SWA + sconv at pos = hit_tokens
};

// Cross-slot Paged Global KV Block Allocator + Radix Prefix Cache + Boundary Snapshot Pool.
//
// Invariants:
// - Every cached node owns exactly one physical global KV block (kKvBlockSize = 64 tokens).
// - Published blocks are strictly immutable while in the cache or while ref_count > 0.
// - A prefix match only returns a boundary that has a valid local-SWA + sconv snapshot (snap_id >= 0).
// - Eviction only reclaims unreferenced leaf blocks (ref_count == 0 && children.empty()) in LRU order.
class RadixPrefixCache {
    struct Node {
        uint64_t hash = 0;
        std::array<int64_t, kKvBlockSize> tokens{};
        int32_t phys_block = -1;
        int32_t snap_id = -1;
        int depth = 0;
        int ref_count = 0;
        uint64_t last_touch = 0;
        uint64_t hit_count = 0;
        Node* parent = nullptr;
        std::unordered_map<uint64_t, std::unique_ptr<Node>> children;
    };

    int total_blocks_ = 0;
    int total_snaps_ = 0;
    uint64_t clock_ = 0;

    std::unique_ptr<Node> root_;
    std::deque<int32_t> free_blocks_;
    std::deque<int32_t> free_snaps_;
    // Pin counts for snapshots acquired by admitted requests awaiting restore_boundary_snapshot
    std::vector<int> snap_pins_;
    std::vector<bool> snap_invalidated_;
    // Map physical block ID -> owning radix node (nullptr if block is private/uncached)
    std::vector<Node*> block_owner_;
    // Track all allocated radix nodes (excluding root) for fast LRU victim selection
    std::vector<Node*> all_nodes_;

    static bool tokens_equal(const Node* n, const int64_t* toks) {
        for (int i = 0; i < kKvBlockSize; ++i) {
            if (n->tokens[i] != toks[i]) return false;
        }
        return true;
    }

    Node* find_child(Node* parent, uint64_t h, const int64_t* toks) const {
        auto it = parent->children.find(h);
        if (it != parent->children.end() && tokens_equal(it->second.get(), toks)) {
            return it->second.get();
        }
        for (const auto& kv : parent->children) {
            if (tokens_equal(kv.second.get(), toks)) return kv.second.get();
        }
        return nullptr;
    }

    void remove_from_all_nodes(Node* target) {
        for (size_t i = 0; i < all_nodes_.size(); ++i) {
            if (all_nodes_[i] == target) {
                all_nodes_[i] = all_nodes_.back();
                all_nodes_.pop_back();
                return;
            }
        }
    }

    bool evict_one_block() {
        Node* victim = nullptr;
        uint64_t best_ts = std::numeric_limits<uint64_t>::max();
        for (Node* n : all_nodes_) {
            if (n->ref_count == 0 && n->children.empty() &&
                !(n->snap_id >= 0 && snap_pins_[n->snap_id] > 0) &&
                n->last_touch < best_ts) {
                best_ts = n->last_touch;
                victim = n;
            }
        }
        if (!victim) return false;

        int32_t blk = victim->phys_block;
        int32_t sid = victim->snap_id;
        Node* parent = victim->parent;
        uint64_t h = victim->hash;

        remove_from_all_nodes(victim);
        if (blk >= 0 && blk < total_blocks_) {
            block_owner_[blk] = nullptr;
            free_blocks_.push_back(blk);
        }
        if (sid >= 0) {
            free_snaps_.push_back(sid);
        }
        if (parent) {
            // Erase by pointer match in case of hash collision
            auto it = parent->children.find(h);
            if (it != parent->children.end() && it->second.get() == victim) {
                parent->children.erase(it);
            } else {
                for (auto jt = parent->children.begin(); jt != parent->children.end(); ++jt) {
                    if (jt->second.get() == victim) {
                        parent->children.erase(jt);
                        break;
                    }
                }
            }
        }
        return true;
    }

    int32_t evict_one_snapshot() {
        Node* victim = nullptr;
        uint64_t best_prio = std::numeric_limits<uint64_t>::max();
        // Pass 0: evict unreferenced, unshared, never-hit leaf snapshots first (preserving longer
        //         unshared leaves over tiny ones via depth * 16).
        // Pass 1: evict unreferenced interior/frequently-hit snapshots (e.g. cold shared prefixes),
        //         protecting branching points (children.size() > 1) and high hit_count.
        // Pass 2: fallback to referenced (but unpinned) snapshots only if no unreferenced exist.
        for (int pass = 0; pass < 3 && !victim; ++pass) {
            for (Node* n : all_nodes_) {
                if (n->snap_id < 0 || snap_pins_[n->snap_id] != 0) continue;
                if (pass < 2 && n->ref_count != 0) continue;
                bool is_protected_shared = (!n->children.empty() || n->hit_count > 0);
                if (pass == 0 && is_protected_shared) continue;
                uint64_t prio = 0;
                if (pass == 0) {
                    prio = n->last_touch + static_cast<uint64_t>(n->depth) * 16ULL;
                } else {
                    uint64_t shared_bonus = (n->children.size() > 1)
                        ? (static_cast<uint64_t>(n->children.size() - 1) * 64ULL) : 0ULL;
                    uint64_t hit_bonus = std::min<uint64_t>(n->hit_count, 64ULL) * 32ULL;
                    prio = n->last_touch + shared_bonus + hit_bonus;
                }
                if (prio < best_prio) {
                    best_prio = prio;
                    victim = n;
                }
            }
        }
        if (!victim) return -1;
        int32_t sid = victim->snap_id;
        victim->snap_id = -1;
        return sid;
    }

public:
    RadixPrefixCache() : root_(std::make_unique<Node>()) {}

    void init(int total_blocks, int total_snaps) {
        total_blocks_ = total_blocks;
        total_snaps_ = total_snaps;
        clock_ = 0;
        root_ = std::make_unique<Node>();
        free_blocks_.clear();
        for (int i = 0; i < total_blocks_; ++i) free_blocks_.push_back(i);
        free_snaps_.clear();
        for (int i = 0; i < total_snaps_; ++i) free_snaps_.push_back(i);
        snap_pins_.assign(total_snaps_, 0);
        snap_invalidated_.assign(total_snaps_, false);
        block_owner_.assign(total_blocks_, nullptr);
        all_nodes_.clear();
    }

    int total_blocks() const { return total_blocks_; }
    int total_snapshots() const { return total_snaps_; }
    int free_block_count() const { return static_cast<int>(free_blocks_.size()); }
    int cached_block_count() const { return static_cast<int>(all_nodes_.size()); }

    int peek_prefix_hit(const std::vector<int64_t>& prompt) const {
        if (prompt.size() <= static_cast<size_t>(kKvBlockSize)) return 0;
        int max_blocks = static_cast<int>((prompt.size() - 1) / kKvBlockSize);
        const Node* cur = root_.get();
        uint64_t h = 0;
        int best_blocks = 0;
        for (int b = 0; b < max_blocks; ++b) {
            const int64_t* toks = prompt.data() + b * kKvBlockSize;
            h = hash_kv_block(h, toks);
            Node* nxt = find_child(const_cast<Node*>(cur), h, toks);
            if (!nxt) break;
            cur = nxt;
            if (cur->snap_id >= 0) best_blocks = b + 1;
        }
        return best_blocks * kKvBlockSize;
    }

    int peek_prefix_hit(const std::vector<int32_t>& prompt) const {
        std::vector<int64_t> wide(prompt.begin(), prompt.end());
        return peek_prefix_hit(wide);
    }

    PrefixMatch acquire_prefix(const std::vector<int64_t>& prompt) {
        PrefixMatch res;
        if (prompt.size() <= static_cast<size_t>(kKvBlockSize)) return res;
        int max_blocks = static_cast<int>((prompt.size() - 1) / kKvBlockSize);

        std::vector<Node*> path;
        path.reserve(max_blocks);
        Node* cur = root_.get();
        uint64_t h = 0;
        int best_len = 0;
        int32_t best_snap = -1;

        for (int b = 0; b < max_blocks; ++b) {
            const int64_t* toks = prompt.data() + b * kKvBlockSize;
            h = hash_kv_block(h, toks);
            Node* nxt = find_child(cur, h, toks);
            if (!nxt) break;
            cur = nxt;
            path.push_back(cur);
            if (cur->snap_id >= 0) {
                best_len = b + 1;
                best_snap = cur->snap_id;
            }
        }
        if (best_len == 0) return res;

        ++clock_;
        res.hit_tokens = best_len * kKvBlockSize;
        res.snap_id = best_snap;
        if (best_snap >= 0 && best_snap < total_snaps_) {
            snap_pins_[best_snap]++;
        }
        res.phys_blocks.reserve(best_len);
        for (int b = 0; b < best_len; ++b) {
            path[b]->ref_count++;
            path[b]->last_touch = clock_;
            path[b]->hit_count++;
            res.phys_blocks.push_back(path[b]->phys_block);
        }
        return res;
    }

    PrefixMatch acquire_prefix(const std::vector<int32_t>& prompt) {
        std::vector<int64_t> wide(prompt.begin(), prompt.end());
        return acquire_prefix(wide);
    }

    // Release a snapshot pin obtained via acquire_prefix() once restore_boundary_snapshot() completes.
    void release_snapshot_pin(int32_t snap_id) {
        if (snap_id >= 0 && snap_id < total_snaps_ && snap_pins_[snap_id] > 0) {
            snap_pins_[snap_id]--;
            if (snap_pins_[snap_id] == 0 && snap_invalidated_[snap_id]) {
                snap_invalidated_[snap_id] = false;
                free_snaps_.push_back(snap_id);
            }
        }
    }

    // Allocate one private writable physical block (evicting an LRU unreferenced cached leaf if needed).
    // Returns -1 if all physical blocks are currently pinned by active slots.
    int32_t alloc_block() {
        if (free_blocks_.empty()) {
            if (!evict_one_block()) return -1;
        }
        int32_t blk = free_blocks_.front();
        free_blocks_.pop_front();
        return blk;
    }

    // Allocate a boundary snapshot slot (evicting an LRU cached snapshot if needed).
    // Returns -1 if total_snaps_ == 0.
    int32_t alloc_snapshot() {
        if (total_snaps_ <= 0) return -1;
        if (!free_snaps_.empty()) {
            int32_t sid = free_snaps_.front();
            free_snaps_.pop_front();
            snap_invalidated_[sid] = false;
            return sid;
        }
        int32_t sid = evict_one_snapshot();
        if (sid >= 0) snap_invalidated_[sid] = false;
        return sid;
    }

    // Return an unattached snapshot slot obtained via alloc_snapshot() if publication is aborted.
    void recycle_unused_snapshot(int32_t snap_id) {
        if (snap_id >= 0 && snap_id < total_snaps_) {
            free_snaps_.push_back(snap_id);
        }
    }

    void invalidate_snapshot(int32_t snap_id) {
        if (snap_id < 0 || snap_id >= total_snaps_) return;
        bool detached = false;
        for (Node* n : all_nodes_) {
            if (n->snap_id == snap_id) {
                n->snap_id = -1;
                detached = true;
            }
        }
        if (snap_pins_[snap_id] == 0) {
            if (detached || snap_invalidated_[snap_id]) {
                snap_invalidated_[snap_id] = false;
                free_snaps_.push_back(snap_id);
            }
        } else if (detached) {
            snap_invalidated_[snap_id] = true;
        }
    }

    // Publish full blocks [0 .. num_full_blocks) of `tokens` into the radix cache,
    // attaching `snap_id` to the final block `num_full_blocks - 1` (if snap_id >= 0).
    // Any block in `slot_blocks` that is already cached in the radix tree is deduplicated:
    // the slot's duplicate private block is freed and replaced by the canonical cached block.
    // Returns the snap_id actually attached to the final block (may reuse an existing one if
    // already present, freeing the passed-in snap_id back to free_snaps_).
    int32_t publish_prefix(const std::vector<int64_t>& tokens,
                           int num_full_blocks,
                           std::vector<int32_t>& slot_blocks,
                           int32_t snap_id) {
        if (num_full_blocks <= 0 ||
            static_cast<int>(tokens.size()) < num_full_blocks * kKvBlockSize ||
            static_cast<int>(slot_blocks.size()) < num_full_blocks) {
            if (snap_id >= 0) free_snaps_.push_back(snap_id);
            return -1;
        }

        ++clock_;
        Node* cur = root_.get();
        uint64_t h = 0;

        for (int b = 0; b < num_full_blocks; ++b) {
            const int64_t* toks = tokens.data() + b * kKvBlockSize;
            h = hash_kv_block(h, toks);
            int32_t sblk = slot_blocks[b];

            Node* existing = find_child(cur, h, toks);
            if (existing) {
                existing->last_touch = clock_;
                if (existing->phys_block != sblk) {
                    if (sblk >= 0 && sblk < total_blocks_) {
                        if (block_owner_[sblk] != nullptr) {
                            block_owner_[sblk]->ref_count--;
                        } else {
                            free_blocks_.push_back(sblk);
                        }
                    }
                    existing->ref_count++;
                    slot_blocks[b] = existing->phys_block;
                }
                cur = existing;
            } else {
                auto node = std::make_unique<Node>();
                node->hash = h;
                for (int i = 0; i < kKvBlockSize; ++i) node->tokens[i] = toks[i];
                node->phys_block = sblk;
                node->snap_id = -1;
                node->depth = b + 1;
                node->ref_count = 1;
                node->last_touch = clock_;
                node->parent = cur;

                Node* raw = node.get();
                uint64_t map_key = h;
                while (cur->children.find(map_key) != cur->children.end()) ++map_key;
                raw->hash = map_key;
                cur->children.emplace(map_key, std::move(node));
                if (sblk >= 0 && sblk < total_blocks_) block_owner_[sblk] = raw;
                all_nodes_.push_back(raw);
                cur = raw;
            }
        }

        if (snap_id >= 0) {
            if (cur->snap_id >= 0 && cur->snap_id != snap_id) {
                free_snaps_.push_back(snap_id);
            } else {
                cur->snap_id = snap_id;
            }
        }
        return cur->snap_id;
    }

    int32_t publish_prefix(const std::vector<int32_t>& tokens,
                           int num_full_blocks,
                           std::vector<int32_t>& slot_blocks,
                           int32_t snap_id) {
        std::vector<int64_t> wide(tokens.begin(), tokens.end());
        return publish_prefix(wide, num_full_blocks, slot_blocks, snap_id);
    }

    // Release all blocks held by a finished or cancelled slot.
    // Cached blocks stay in the radix tree (with ref_count--) for future reuse;
    // uncached private blocks return immediately to free_blocks_.
    void release_slot_blocks(std::vector<int32_t>& slot_blocks) {
        ++clock_;
        for (int32_t blk : slot_blocks) {
            if (blk < 0 || blk >= total_blocks_) continue;
            Node* owner = block_owner_[blk];
            if (owner) {
                if (owner->ref_count > 0) owner->ref_count--;
                owner->last_touch = clock_;
            } else {
                free_blocks_.push_back(blk);
            }
        }
        slot_blocks.clear();
    }
};

inline int match_inplace_slot_prefix(const std::vector<int64_t>& slot_toks,
                                     const std::vector<int64_t>& prompt_ids) {
    int slen = static_cast<int>(slot_toks.size());
    int plen = static_cast<int>(prompt_ids.size());
    if (slen <= 0 || plen <= slen) return 0;
    if (!std::equal(slot_toks.begin(), slot_toks.end(), prompt_ids.begin())) return 0;
    return slen;
}

inline int match_inplace_slot_prefix_lcp(const std::vector<int64_t>& slot_toks,
                                         const std::vector<int64_t>& prompt_ids,
                                         int max_truncate) {
    if (max_truncate <= 0) return match_inplace_slot_prefix(slot_toks, prompt_ids);
    int slen = static_cast<int>(slot_toks.size());
    int plen = static_cast<int>(prompt_ids.size());
    if (slen <= 0 || plen <= 1) return 0;
    int lim = std::min(slen, plen - 1);
    int lcp = 0;
    while (lcp < lim && slot_toks[lcp] == prompt_ids[lcp]) ++lcp;
    if (lcp <= 0) return 0;
    if (slen - lcp > max_truncate) return 0;
    return lcp;
}

inline int match_inplace_slot_prefix(const std::vector<int32_t>& slot_toks,
                                     const std::vector<int32_t>& prompt_ids) {
    int slen = static_cast<int>(slot_toks.size());
    int plen = static_cast<int>(prompt_ids.size());
    if (slen <= 0 || plen <= slen) return 0;
    if (!std::equal(slot_toks.begin(), slot_toks.end(), prompt_ids.begin())) return 0;
    return slen;
}

inline bool can_resume_dflash2_from_snapshot(bool dflash2_enabled,
                                             int slot_id,
                                             int max_dspark_slots,
                                             int draft_k,
                                             int32_t snap_id,
                                             int cached_tokens,
                                             const std::vector<bool>& snap_valid,
                                             const std::vector<int>& snap_pos) {
    if (!dflash2_enabled || draft_k <= 0 || cached_tokens <= 0) return false;
    if (slot_id < 0 || slot_id >= max_dspark_slots) return false;
    if (snap_id < 0 || snap_id >= static_cast<int>(snap_valid.size())) return false;
    if (snap_id >= static_cast<int>(snap_pos.size())) return false;
    return snap_valid[snap_id] && snap_pos[snap_id] == cached_tokens;
}

inline bool can_run_batched_speculative(int batch_size, int max_dspark_slots, int draft_k) {
    return batch_size >= 1 && batch_size <= max_dspark_slots && draft_k > 0;
}

inline int default_dflash2_hot_vocab_size(int vocab_size) {
    return (vocab_size > 65536) ? 65536 : 0;
}

inline int adaptive_k_ctx_bucket(int seq_pos) {
    if (seq_pos < 8192) return 0;      // < 8K
    if (seq_pos < 32768) return 1;     // 8K - 32K
    if (seq_pos < 131072) return 2;    // 32K - 128K
    return 3;                          // 128K+
}

static constexpr int kAdaptiveKCtxBuckets = 4;

inline uint64_t adaptive_k_latency_key(int batch_size, int total_rows, int ctx_bucket) {
    uint64_t b = static_cast<uint64_t>(std::max(0, batch_size));
    uint64_t r = static_cast<uint64_t>(std::max(0, total_rows));
    uint64_t c = static_cast<uint64_t>(std::clamp(ctx_bucket, 0, kAdaptiveKCtxBuckets - 1));
    return (b << 24) | (r << 4) | c;
}

class AdaptiveKLatencyTracker {
public:
    static constexpr double kDefaultAlpha = 0.15;

    explicit AdaptiveKLatencyTracker(double alpha = kDefaultAlpha)
        : alpha_(std::clamp(alpha, 0.01, 1.0)) {}

    double alpha() const { return alpha_; }
    void reset() { ewma_ms_.clear(); }

    bool has_entry(int batch_size, int total_rows, int ctx_bucket) const {
        return ewma_ms_.find(adaptive_k_latency_key(batch_size, total_rows, ctx_bucket)) != ewma_ms_.end();
    }

    double estimate_ms(int batch_size, int total_rows, int ctx_bucket, double prior_ms) const {
        auto it = ewma_ms_.find(adaptive_k_latency_key(batch_size, total_rows, ctx_bucket));
        if (it != ewma_ms_.end()) return it->second;
        return prior_ms;
    }

    double observe(int batch_size, int total_rows, int ctx_bucket, double measured_ms, double prior_ms) {
        if (!(measured_ms > 0.0) || !std::isfinite(measured_ms)) {
            return estimate_ms(batch_size, total_rows, ctx_bucket, prior_ms);
        }
        uint64_t key = adaptive_k_latency_key(batch_size, total_rows, ctx_bucket);
        auto it = ewma_ms_.find(key);
        double cur = (it != ewma_ms_.end()) ? it->second : (prior_ms > 0.0 ? prior_ms : measured_ms);
        double next = (1.0 - alpha_) * cur + alpha_ * measured_ms;
        ewma_ms_[key] = next;
        return next;
    }

private:
    double alpha_ = kDefaultAlpha;
    std::unordered_map<uint64_t, double> ewma_ms_;
};

inline double dspark_c1_tree_prior_round_ms(int total_rows, bool pruned, bool tp_sharded) {
    static constexpr double kPrunedMs[7] = {0.0, 27.3, 31.0, 34.5, 37.7, 40.6, 43.3};
    static constexpr double kExactMs[7]  = {0.0, 29.2, 33.6, 37.8, 41.2, 44.3, 47.0};
    const double* tbl = pruned ? kPrunedMs : kExactMs;
    double extra_draft_ms = tp_sharded ? 0.0 : 2.9;
    int r = std::clamp(total_rows, 1, 6);
    double base = tbl[r];
    if (total_rows > 6) {
        double slope = pruned ? 2.7 : 2.7;
        base += slope * static_cast<double>(total_rows - 6);
    }
    return base + extra_draft_ms;
}

inline double dspark_c1_linear_prior_round_ms(int total_rows, bool pruned, bool tp_sharded) {
    double kDraftMs = tp_sharded ? 3.5 : 5.5;
    double kVerifyBaseMs = pruned ? 22.0 : 24.0;
    double kVerifySlopeMs = pruned ? 3.4 : 3.9;
    return kDraftMs + kVerifyBaseMs + kVerifySlopeMs * static_cast<double>(std::max(1, total_rows));
}

inline double dspark_batch_prior_round_ms(int batch_size, int total_rows, bool pruned) {
    int b = std::max(1, batch_size);
    double base_ms = (b == 2) ? 27.5 : (32.0 + 0.6 * static_cast<double>(b));
    double slope_ms = (b == 2)
        ? (pruned ? 3.08 : 3.85)
        : (pruned ? 3.2 : 4.0);
    return base_ms + slope_ms * static_cast<double>(std::max(1, total_rows));
}

inline double vcap_verify_cost_ms(int batch_size, int L, int tp_size = 1) {
    static constexpr double kRowCost[65] = {
        19.0, 20.5, 25.0, 27.8, 31.0, 34.0, 37.0, 39.8,
        42.5, 54.0, 58.0, 60.0, 62.0, 64.0, 66.0, 68.0,
        66.0, 68.0, 70.0, 72.0, 74.0, 76.0, 78.0, 80.0,
        82.0, 84.0, 86.0, 88.0, 90.0, 91.5, 93.0, 94.5,
        96.0, 97.5, 99.0, 100.5, 102.0, 103.0, 104.0, 105.0,
        106.0, 107.5, 109.0, 110.5, 112.0, 113.5, 115.0, 116.5,
        118.0, 119.0, 120.0, 121.0, 122.0, 123.0, 124.0, 125.0,
        126.0, 127.0, 128.0, 129.0, 130.0, 131.0, 132.0, 133.0,
        134.0
    };
    static constexpr double kRowCostTp2[9] = {
        12.0, 13.5, 15.8, 17.5, 19.0, 20.4, 21.8, 23.1, 24.4
    };
    int rows = batch_size * L;
    if (rows < 1) rows = 1;
    if (tp_size >= 2) {
        if (rows <= 8) return kRowCostTp2[rows];
        if (rows <= 64) return kRowCost[rows] * 0.62;
        return (kRowCost[64] + static_cast<double>(rows - 64) * 0.45) * 0.62;
    }
    if (rows <= 64) return kRowCost[rows];
    return kRowCost[64] + static_cast<double>(rows - 64) * 0.45;
}

inline double vcap_draft_cost_ms(int batch_size) {
    if (batch_size <= 1) return 2.0;
    if (batch_size == 2) return 2.2;
    if (batch_size <= 4) return 2.5;
    if (batch_size <= 8) return 2.9;
    if (batch_size <= 16) return 3.6;
    return 4.5;
}

inline double vcap_prior_round_cost_ms(int batch_size, int L, int max_seq_pos = 0, int tp_size = 1) {
    double draft_ms = vcap_draft_cost_ms(batch_size);
    double attn_ms = (max_seq_pos > 0)
        ? (static_cast<double>(max_seq_pos) * 7.5e-5 * static_cast<double>(batch_size) /
           static_cast<double>(std::max(1, tp_size)))
        : 0.0;
    return vcap_verify_cost_ms(batch_size, L, tp_size) + draft_ms + attn_ms;
}

class VcapCostTracker {
    AdaptiveKLatencyTracker tracker_;
    double prior_scale_ = 1.0;
    uint32_t t1_probed_mask_ = 0u;
public:
    explicit VcapCostTracker(double alpha = AdaptiveKLatencyTracker::kDefaultAlpha)
        : tracker_(alpha) {}

    double alpha() const { return tracker_.alpha(); }
    double prior_scale() const { return prior_scale_; }
    void reset() {
        tracker_.reset();
        prior_scale_ = 1.0;
        t1_probed_mask_ = 0u;
    }

    void mark_t1_probed(int max_seq_pos) {
        int b = adaptive_k_ctx_bucket(max_seq_pos);
        if (b >= 0 && b < 32) t1_probed_mask_ |= (1u << b);
    }

    bool t1_probed(int max_seq_pos) const {
        int b = adaptive_k_ctx_bucket(max_seq_pos);
        return (b >= 0 && b < 32) && ((t1_probed_mask_ & (1u << b)) != 0u);
    }

    bool has_entry(int batch_size, int L, int max_seq_pos = 0) const {
        int total_rows = std::max(1, batch_size) * std::max(1, L);
        return tracker_.has_entry(batch_size, total_rows, adaptive_k_ctx_bucket(max_seq_pos));
    }

    bool has_spec_entry(int batch_size, int max_seq_pos = 0, int max_l = 16) const {
        for (int l = 2; l <= max_l; ++l) {
            if (has_entry(batch_size, l, max_seq_pos)) return true;
        }
        return false;
    }

    double cost_ms(int batch_size, int L, int max_seq_pos = 0, int tp_size = 1) const {
        int total_rows = std::max(1, batch_size) * std::max(1, L);
        double prior = vcap_prior_round_cost_ms(batch_size, L, max_seq_pos, tp_size) * prior_scale_;
        return tracker_.estimate_ms(batch_size, total_rows, adaptive_k_ctx_bucket(max_seq_pos), prior);
    }

    double observe(int batch_size, int L, int max_seq_pos, double measured_ms, int tp_size = 1) {
        int total_rows = std::max(1, batch_size) * std::max(1, L);
        double raw_prior = vcap_prior_round_cost_ms(batch_size, L, max_seq_pos, tp_size);
        double prior = raw_prior * prior_scale_;
        double est = tracker_.observe(batch_size, total_rows, adaptive_k_ctx_bucket(max_seq_pos), measured_ms, prior);
        if (measured_ms > 0.0 && std::isfinite(measured_ms) && raw_prior > 0.0) {
            double ratio = std::clamp(measured_ms / raw_prior, 0.1, 20.0);
            double a = tracker_.alpha();
            prior_scale_ = (1.0 - a) * prior_scale_ + a * ratio;
        }
        return est;
    }
};

inline int select_vcap_verify_k(
    int batch_size,
    int max_draft_k,
    int min_rem,
    int max_batch_tokens,
    const float* batch_confs,
    int conf_stride,
    int max_seq_pos = 0,
    int tp_size = 1,
    const VcapCostTracker* cost_tracker = nullptr,
    bool allow_bypass = false,
    double bypass_overhead_ms = 0.0) {
    if (batch_size <= 0 || max_draft_k <= 0 || min_rem <= 0) return 0;
    int max_fit_l = max_batch_tokens / batch_size;
    if (max_fit_l < 2) return 0;
    int limit = std::min(max_draft_k, std::min(min_rem, max_fit_l - 1));
    if (limit <= 1 || !batch_confs) return limit;

    double best_rate = -1.0;
    int best_k = 1;
    if (allow_bypass && batch_size == 1 && cost_tracker != nullptr &&
        cost_tracker->has_entry(1, 1, max_seq_pos) &&
        cost_tracker->has_spec_entry(1, max_seq_pos, limit + 1)) {
        double raw_t1 = cost_tracker->cost_ms(1, 1, max_seq_pos, tp_size);
        double t1_cost = raw_t1 + std::max(0.0, bypass_overhead_ms);
        if (raw_t1 >= 1.0 && t1_cost > 0.0) {
            best_rate = 1.0 / t1_cost;
            best_k = 0;
        }
    }
    for (int k = 1; k <= limit; ++k) {
        double expected_toks = 0.0;
        for (int b = 0; b < batch_size; ++b) {
            double prod = 1.0;
            double e_b = 1.0;
            const float* row = batch_confs + static_cast<size_t>(b) * static_cast<size_t>(conf_stride);
            for (int j = 0; j < k; ++j) {
                double p = static_cast<double>(row[j]);
                if (p < 0.0) p = 0.0;
                if (p > 1.0) p = 1.0;
                prod *= p;
                e_b += prod;
            }
            expected_toks += e_b;
        }
        double cost_ms = cost_tracker
            ? cost_tracker->cost_ms(batch_size, k + 1, max_seq_pos, tp_size)
            : vcap_prior_round_cost_ms(batch_size, k + 1, max_seq_pos, tp_size);
        double rate = expected_toks / cost_ms;
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

inline bool should_probe_vcap_t1(
    bool is_df2,
    bool vcap_enabled,
    int force_verify_k,
    int pos,
    const VcapCostTracker& tracker) {
    return is_df2 && vcap_enabled && force_verify_k <= 0 &&
           tracker.has_spec_entry(1, pos) &&
           !tracker.has_entry(1, 1, pos) &&
           !tracker.t1_probed(pos);
}

class DFlash2BypassGuard {
    int consecutive_slow_ = 0;
    int cooldown_remaining_ = 0;
    int probe_streak_ = 0;
public:
    static constexpr int kSlowTrigger = 3;
    static constexpr int kBaseCooldown = 16;
    static constexpr int kMaxCooldown = 64;
    static constexpr double kMinSpeedRatio = 0.95;

    bool should_skip_spec() const { return cooldown_remaining_ > 0; }
    int cooldown_remaining() const { return cooldown_remaining_; }
    int consecutive_slow() const { return consecutive_slow_; }

    void on_skipped_step() {
        if (cooldown_remaining_ > 0) --cooldown_remaining_;
    }

    void observe_bypass() {
        ++consecutive_slow_;
        if (consecutive_slow_ >= kSlowTrigger) {
            ++probe_streak_;
            cooldown_remaining_ = std::min(kMaxCooldown, kBaseCooldown << std::min(2, probe_streak_ - 1));
            consecutive_slow_ = 0;
        }
    }

    void observe_spec_round(int emitted, double round_ms, double t1_ms) {
        if (emitted <= 0 || round_ms < 1.0 || t1_ms < 1.0) return;
        double spec_tps = static_cast<double>(emitted) / round_ms;
        double t1_tps = 1.0 / t1_ms;
        if (spec_tps < kMinSpeedRatio * t1_tps) {
            observe_bypass();
        } else {
            consecutive_slow_ = 0;
            probe_streak_ = 0;
        }
    }

    void reset() {
        consecutive_slow_ = 0;
        cooldown_remaining_ = 0;
        probe_streak_ = 0;
    }
};

inline int select_batch_verify_k(bool is_dflash2, int batch_size, int max_draft_k, int min_rem, int max_batch_tokens = 2048) {
    if (batch_size <= 0 || max_draft_k <= 0 || min_rem <= 0) return 0;
    int row_cap = is_dflash2 ? 512 : 64;
    int budget = std::min(max_batch_tokens, row_cap);
    int max_k_by_buf = (budget / batch_size) - 1;
    if (max_k_by_buf <= 0) return 0;
    int cap = 3;
    if (is_dflash2) {
        cap = (batch_size > 24) ? std::min(max_draft_k, 5) : max_draft_k;
    }
    return std::min(std::min(cap, max_k_by_buf), std::min(max_draft_k, min_rem));
}

inline int select_adaptive_batch_verify_k(bool is_dflash2, int batch_size, int vcap_k) {
    if (!is_dflash2 || vcap_k <= 1) return vcap_k;
    if (batch_size > 24) return std::min(vcap_k, 4);
    return vcap_k;
}

inline bool should_use_batch_vcap(bool is_dflash2, int batch_size, bool any_stochastic) {
    if (!is_dflash2 || batch_size <= 0) return false;
    if (batch_size == 1) return true;
    return !any_stochastic && batch_size < 8;
}

inline size_t global_kv_block_bytes(int n_kv_heads, int head_dim, bool kv_int4 = false) {
    if (kv_int4) {
        size_t kv_dim = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
        size_t blk_i4 = static_cast<size_t>(kKvBlockSize) * (kv_dim / 2u);
        size_t blk_sc4 = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(n_kv_heads) * 2u;
        size_t blk_mu = static_cast<size_t>(kKvBlockSize / 16u) * (kv_dim / 2u);
        size_t blk_musc = static_cast<size_t>(kKvBlockSize / 16u) * static_cast<size_t>(n_kv_heads) * 2u;
        return 2u * (blk_i4 + blk_sc4 + blk_mu + blk_musc);
    }
    return static_cast<size_t>(kKvBlockSize) *
           (2u * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) +
            2u * static_cast<size_t>(n_kv_heads) * sizeof(float));
}

inline int compute_paged_kv_blocks(
    int max_slots,
    int max_seq_len,
    int num_global_visits,
    int n_kv_heads,
    int head_dim,
    double kv_budget_gb,
    size_t fixed_kv_bytes,
    size_t free_mem_bytes,
    bool kv_int4 = false) {
    int max_blocks_per_seq = (std::max(1, max_seq_len) + kKvBlockSize - 1) / kKvBlockSize;
    int clamped_slots = std::max(1, max_slots);
    int64_t full_blocks = static_cast<int64_t>(clamped_slots) * static_cast<int64_t>(max_blocks_per_seq);
    if (num_global_visits <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
        return static_cast<int>(full_blocks);
    }
    size_t bytes_per_block = static_cast<size_t>(num_global_visits) *
                             global_kv_block_bytes(n_kv_heads, head_dim, kv_int4);
    if (bytes_per_block == 0) return static_cast<int>(full_blocks);

    size_t global_budget_bytes = 0;
    if (kv_budget_gb > 0.0) {
        size_t total_budget = static_cast<size_t>(kv_budget_gb * 1024.0 * 1024.0 * 1024.0);
        global_budget_bytes = (total_budget > fixed_kv_bytes) ? (total_budget - fixed_kv_bytes) : 0;
    } else if (clamped_slots > 8 && free_mem_bytes > 0) {
        size_t reserve = std::max<size_t>(16ULL << 30, free_mem_bytes / 4);
        size_t avail = (free_mem_bytes > reserve) ? (free_mem_bytes - reserve) : 0;
        global_budget_bytes = (avail > fixed_kv_bytes) ? (avail - fixed_kv_bytes) : 0;
    } else {
        return static_cast<int>(full_blocks);
    }

    int64_t budgeted = static_cast<int64_t>(global_budget_bytes / bytes_per_block);
    int64_t min_blocks = static_cast<int64_t>(max_blocks_per_seq);
    if (budgeted < min_blocks) budgeted = min_blocks;
    if (budgeted > full_blocks) budgeted = full_blocks;
    return static_cast<int>(budgeted);
}

inline int cacheable_text_prefix_len(const std::vector<int32_t>& prompt_ids,
                                     int32_t image_token_id,
                                     bool has_images) {
    if (!has_images) return static_cast<int>(prompt_ids.size());
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        if (prompt_ids[i] == image_token_id) return static_cast<int>(i);
    }
    return static_cast<int>(prompt_ids.size());
}

inline std::vector<int32_t> cacheable_prefix_tokens(const std::vector<int32_t>& prompt_ids,
                                                    int32_t image_token_id,
                                                    bool has_images) {
    int lim = cacheable_text_prefix_len(prompt_ids, image_token_id, has_images);
    int take = std::min(static_cast<int>(prompt_ids.size()), lim + 1);
    return std::vector<int32_t>(prompt_ids.begin(), prompt_ids.begin() + take);
}

inline int compute_prefill_checkpoint_end(int prompt_len,
                                          int cacheable_len,
                                          int start_pos,
                                          bool has_images) {
    int end = 0;
    if (!has_images) {
        if (prompt_len > kKvBlockSize) {
            end = ((prompt_len - 1) / kKvBlockSize) * kKvBlockSize;
        }
    } else {
        int lim = std::min(cacheable_len, prompt_len);
        int aligned = (lim / kKvBlockSize) * kKvBlockSize;
        if (aligned < prompt_len) end = aligned;
    }
    return (end > start_pos) ? end : 0;
}

// Find the block-aligned end of the leading system/tool-schema prefix (the `system_message_count`-th
// end-of-message delimiter) when at least one subsequent message delimiter follows (e.g. a user
// message). Returns 0 if no such boundary exists or if it is shorter than one KV block. Because it
// rounds down to kKvBlockSize, zero tokens from the diverging user/task message are included.
inline int find_system_boundary_checkpoint(const std::vector<int32_t>& prompt_ids,
                                           int32_t end_message_id,
                                           int system_message_count = 1) {
    const int prompt_len = static_cast<int>(prompt_ids.size());
    const int target_count = std::max(1, system_message_count);
    if (end_message_id < 0 || prompt_len <= kKvBlockSize) return 0;
    int seen = 0;
    int target_end = -1;
    for (int idx = 0; idx < prompt_len; ++idx) {
        if (prompt_ids[idx] == end_message_id) {
            ++seen;
            if (seen == target_count) {
                target_end = idx;
            } else if (seen > target_count && target_end >= 0) {
                int aligned = ((target_end + 1) / kKvBlockSize) * kKvBlockSize;
                if (aligned >= kKvBlockSize && aligned < prompt_len) {
                    return aligned;
                }
                return 0;
            }
        }
    }
    return 0;
}

// Find the block-aligned message-turn boundary before the final user message (second-to-last
// end_message_id). Requires at least 4 KV blocks so tiny prompts don't add extra splits.
inline int find_turn_boundary_checkpoint(const std::vector<int32_t>& prompt_ids,
                                         int32_t end_message_id) {
    const int prompt_len = static_cast<int>(prompt_ids.size());
    if (end_message_id < 0 || prompt_len <= 4 * kKvBlockSize) return 0;
    int seen_end = 0;
    for (int idx = prompt_len - 1; idx >= 0; --idx) {
        if (prompt_ids[idx] == end_message_id) {
            ++seen_end;
            if (seen_end == 2) {
                int aligned = ((idx + 1) / kKvBlockSize) * kKvBlockSize;
                if (aligned >= 4 * kKvBlockSize && aligned < prompt_len) {
                    return aligned;
                }
                return 0;
            }
        }
    }
    return 0;
}

inline std::vector<int> plan_prefill_checkpoints(int prompt_len,
                                                 int cacheable_len,
                                                 int start_pos,
                                                 int shared_checkpoint_pos,
                                                 bool has_images,
                                                 int num_snapshots,
                                                 int system_checkpoint_pos = 0) {
    std::vector<int> cps;
    if (num_snapshots <= 0) return cps;
    int cp_end = compute_prefill_checkpoint_end(prompt_len, cacheable_len, start_pos, has_images);
    // Candidates in PRIORITY order. Each checkpoint consumes one snapshot slot, so planning more
    // checkpoints than num_snapshots makes the later saves evict the earlier ones (with 1 snapshot,
    // cp_end used to evict the shared message-turn boundary). Keep at most num_snapshots:
    //   1. shared_checkpoint_pos (message-turn boundary or pending-batch LCP)
    //   2. cp_prev = cp_end - 64 (lands BEFORE a short trailing question, e.g. NIAH follow-ups)
    //   3. system_checkpoint_pos (system + tool-schema boundary shared across concurrent agents)
    //   4. cp_end  (longest reusable prefix for exact repeats / multi-turn continuations)
    //   5. cp_wide = cp_end - 512 (only with >= 4 snapshots)
    // With a single snapshot the shared boundary wins (or system boundary if no shared), else cp_end.
    auto valid_boundary = [&](int pos) {
        return pos > start_pos &&
               pos <= cacheable_len &&
               pos < prompt_len &&
               (pos % kKvBlockSize) == 0;
    };
    std::vector<int> cand;
    if (valid_boundary(shared_checkpoint_pos)) {
        cand.push_back(shared_checkpoint_pos);
    }
    if (cp_end > start_pos) {
        if (num_snapshots >= 2 && cp_end > kKvBlockSize) {
            int cp_prev = cp_end - kKvBlockSize;
            if (cp_prev > start_pos) cand.push_back(cp_prev);
        }
        if (valid_boundary(system_checkpoint_pos)) {
            cand.push_back(system_checkpoint_pos);
        }
        cand.push_back(cp_end);
        if (num_snapshots >= 4 && cp_end > 8 * kKvBlockSize) {
            int cp_wide = cp_end - 8 * kKvBlockSize;
            if (cp_wide > start_pos) cand.push_back(cp_wide);
        }
    } else if (valid_boundary(system_checkpoint_pos)) {
        cand.push_back(system_checkpoint_pos);
    }
    for (int c : cand) {
        if (static_cast<int>(cps.size()) >= num_snapshots) break;
        if (std::find(cps.begin(), cps.end(), c) == cps.end()) cps.push_back(c);
    }
    std::sort(cps.begin(), cps.end());
    return cps;
}

inline int64_t hash_image_virtual_token(uint64_t content_hash, int token_idx_in_image) {
    uint64_t x = content_hash ^ (static_cast<uint64_t>(token_idx_in_image + 1) * 0x9e3779b97f4a7c15ULL);
    x ^= (x >> 33);
    x *= 0xff51afd7ed558ccdULL;
    x ^= (x >> 33);
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= (x >> 33);
    uint64_t low = x & 0x7fffffffffffffffULL;
    if (low == 0) low = 1;
    return -static_cast<int64_t>(low);
}

inline std::vector<int64_t> build_multimodal_cache_keys(
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id,
    const std::vector<int>& img_token_counts,
    const std::vector<uint64_t>& img_hashes) {
    if (img_token_counts.empty() || img_token_counts.size() != img_hashes.size()) {
        return {};
    }
    std::vector<int64_t> keys;
    keys.reserve(prompt_ids.size());
    for (int32_t t : prompt_ids) keys.push_back(static_cast<int64_t>(t));
    size_t img_idx = 0;
    int tok_in_img = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (prompt_ids[i] != image_token_id) continue;
        while (img_idx < img_token_counts.size() && tok_in_img >= img_token_counts[img_idx]) {
            ++img_idx;
            tok_in_img = 0;
        }
        if (img_idx >= img_token_counts.size()) {
            return {};
        }
        keys[i] = hash_image_virtual_token(img_hashes[img_idx], tok_in_img);
        ++tok_in_img;
    }
    return keys;
}

inline bool has_image_tokens_at_or_after(
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id,
    int start_pos) {
    size_t begin = (start_pos > 0) ? static_cast<size_t>(start_pos) : 0;
    for (size_t i = begin; i < prompt_ids.size(); ++i) {
        if (prompt_ids[i] == image_token_id) return true;
    }
    return false;
}

static constexpr int kMaxSlotsCap = 64;

inline int clamp_max_slots(int requested_slots) {
    return std::max(1, std::min(kMaxSlotsCap, requested_slots));
}

inline int compute_num_snapshots(int max_slots) {
    if (max_slots >= 4) {
        return std::min(16, std::max(max_slots, 12));
    }
    return std::max(0, max_slots);
}

// Compute a budget-aware boundary snapshot count for RadixPrefixCache across Metal/CUDA/ROCm
// hybrid models (Qwen4 and Inkling). Scales dynamically from tight-memory boxes up to `max_snaps`
// (default 128) when `one_snap_gib` fits comfortably within `max_budget_fraction` (default 25%)
// of `avail_budget_gib`, preventing snapshot-pool thrashing under concurrent multi-agent load
// without starving paged KV blocks or OOMing tight 16 GB machines.
inline int compute_budgeted_num_snapshots(double avail_budget_gib,
                                          double one_snap_gib,
                                          int min_snaps = 0,
                                          int max_snaps = 128,
                                          double max_budget_fraction = 0.25) {
    if (max_snaps <= 0) return 0;
    const int clamped_min = std::max(0, std::min(min_snaps, max_snaps));
    if (!(avail_budget_gib > 0.0) || !(one_snap_gib > 0.0) || !(max_budget_fraction > 0.0) ||
        !std::isfinite(avail_budget_gib) || !std::isfinite(one_snap_gib) ||
        !std::isfinite(max_budget_fraction)) {
        return clamped_min;
    }
    const double frac = std::min(1.0, max_budget_fraction);
    const double raw = std::floor((avail_budget_gib * frac) / one_snap_gib);
    int budgeted = (raw >= static_cast<double>(max_snaps))
        ? max_snaps
        : std::max(0, static_cast<int>(raw));
    return std::max(clamped_min, budgeted);
}

// Prefix-cache boundary snapshot storage plan. Snapshot ids [0, in_vram) live in VRAM; ids
// [in_vram, total) live in pinned host RAM (copied with cudaMemcpyDefault), so extra boundary
// snapshots cost zero VRAM. Only the single-slot --low-mem path (6-8 GB GPUs) uses a host tier:
// it gets 2 snapshots (cp_prev + cp_end) with snapshot 0 in VRAM exactly as before.
struct SnapshotStoragePlan {
    int total = 0;
    int in_vram = 0;
    int in_host() const { return total - in_vram; }
};

inline SnapshotStoragePlan plan_snapshot_storage(bool low_mem,
                                                 int max_slots,
                                                 bool allow_host_snapshots,
                                                 double avail_budget_gib = 0.0,
                                                 double one_snap_gib = 0.0) {
    SnapshotStoragePlan p;
    if (!low_mem) {
        const int base = compute_num_snapshots(max_slots);
        if (avail_budget_gib > 0.0 && one_snap_gib > 0.0) {
            const int budgeted = compute_budgeted_num_snapshots(avail_budget_gib, one_snap_gib, 0, 128, 0.25);
            const int hard_cap = compute_budgeted_num_snapshots(avail_budget_gib, one_snap_gib, 1, 128, 0.35);
            p.total = p.in_vram = std::min(std::max(base, budgeted), hard_cap);
        } else {
            p.total = p.in_vram = base;
        }
    } else if (max_slots == 1) {
        p.in_vram = 1;
        p.total = allow_host_snapshots ? 2 : 1;
    } else {
        p.total = p.in_vram = std::min(4, std::max(0, max_slots));
    }
    return p;
}

// Base pointer of snapshot `snap_id` in a split VRAM/host snapshot array whose per-snapshot stride
// is `elems_per_snap` elements. Returns nullptr when the id falls in an unallocated tier.
template <typename T>
inline T* split_snapshot_ptr(T* vram_base, T* host_base, int snap_id, int in_vram, size_t elems_per_snap) {
    if (snap_id < 0) return nullptr;
    if (snap_id < in_vram) {
        return vram_base ? vram_base + static_cast<size_t>(snap_id) * elems_per_snap : nullptr;
    }
    return host_base ? host_base + static_cast<size_t>(snap_id - in_vram) * elems_per_snap : nullptr;
}

inline bool use_tensor_core_batch_decode(int batch_size) {
    return batch_size > 8;
}

inline bool can_capture_batch_decode_graph(int batch_size) {
    return batch_size >= 1 && batch_size <= kMaxSlotsCap;
}

inline bool use_worklist_batch_decode_moe(int batch_size, int n_experts, int hidden_size, int inter_size) {
    return use_tensor_core_batch_decode(batch_size) &&
           n_experts <= 128 &&
           (hidden_size % 32) == 0 &&
           (inter_size % 32) == 0;
}

struct RaggedPrefillCandidate {
    size_t active_idx = 0;
    int chunk_tokens = 0;
    bool has_images = false;
    bool sampling = false;
    bool eligible = true;
};

inline std::vector<size_t> plan_ragged_prefill_batch(
    const std::vector<RaggedPrefillCandidate>& cands,
    int max_batch_tokens,
    int sliding_window_size,
    int max_slots)
{
    std::vector<size_t> selected;
    int total_tokens = 0;
    int token_cap = std::min(max_batch_tokens, sliding_window_size);
    for (const auto& c : cands) {
        if (!c.eligible || c.has_images || c.sampling) continue;
        if (c.chunk_tokens <= 0 || c.chunk_tokens > token_cap) continue;
        if (total_tokens + c.chunk_tokens > max_batch_tokens) continue;
        if ((int)selected.size() >= max_slots) break;
        selected.push_back(c.active_idx);
        total_tokens += c.chunk_tokens;
    }
    if (selected.size() < 2) selected.clear();
    return selected;
}

inline int max_heavy_prefill_chunks_per_iter(size_t prefilling_count, size_t decoding_count) {
    if (decoding_count == 0) return 1;
    if (prefilling_count >= 2 && prefilling_count > decoding_count) return 4;
    if (prefilling_count >= 2) return 2;
    return 1;
}

inline int compute_common_prefix_pages(
    const std::vector<std::vector<int32_t>>& slot_blocks,
    const int32_t* slots,
    int B,
    int min_q_pos,
    int rel_extent)
{
    if (B < 2 || !slots || min_q_pos <= rel_extent) return 0;
    int max_safe_pages = (min_q_pos - rel_extent) / kKvBlockSize;
    if (max_safe_pages < 4) return 0;
    int s0 = slots[0];
    if (s0 < 0 || s0 >= (int)slot_blocks.size()) return 0;
    const auto& b0 = slot_blocks[s0];
    int limit = std::min(max_safe_pages, (int)b0.size());
    for (int b = 1; b < B; ++b) {
        int sb = slots[b];
        if (sb < 0 || sb >= (int)slot_blocks.size()) return 0;
        limit = std::min(limit, (int)slot_blocks[sb].size());
    }
    int common = 0;
    for (int p = 0; p < limit; ++p) {
        int32_t blk0 = b0[p];
        if (blk0 < 0) break;
        bool all_match = true;
        for (int b = 1; b < B; ++b) {
            if (slot_blocks[slots[b]][p] != blk0) {
                all_match = false;
                break;
            }
        }
        if (!all_match) break;
        common = p + 1;
    }
    return (common >= 4) ? common : 0;
}

inline bool can_resume_dspark_in_place(
    int slot_start, int slot_written, int cached_tokens, int plen, int df2_swa, int df2_cap) {
    if (cached_tokens == 0) return true;
    if (df2_swa > 0 && (plen - cached_tokens) >= df2_swa) return true;
    if (slot_start < 0 || slot_written < cached_tokens) return false;
    int need_start = (df2_swa > 0) ? std::max(0, cached_tokens - df2_swa) : 0;
    if (slot_start > need_start) return false;
    if (slot_written == cached_tokens) return true;
    if (df2_swa <= 0) return true;
    int eff_cap = std::max(df2_swa, df2_cap);
    return slot_written <= eff_cap || (slot_written - cached_tokens) <= (eff_cap - df2_swa);
}

struct SlotPrefixSelection {
    int slot_id = -1;
    int hit_tokens = 0;
    bool dspark_reusable = false;
};

// Per-slot in-place prefix cache for models with fixed per-slot ring-buffered SWA KV + CSA2 caches
// (e.g. DeepSeek-V4.1 CUDA). Tracks the exact token sequence residing in each slot's KV cache plus
// the high-water mark of physically written positions so ring-buffer wraparound is strictly respected.
class SlotPrefixCache {
    int max_slots_ = 0;
    int kv_ring_cap_ = 0;
    int sliding_window_ = 0;
    int comp_ratio_align_ = 1;
    int dspark_swa_ = 0;
    uint64_t clock_ = 0;
    std::vector<std::vector<int32_t>> tokens_;
    std::vector<int> max_written_;
    std::vector<int> min_valid_swa_;
    std::vector<uint64_t> last_touch_;

public:
    void init(int max_slots, int kv_ring_cap, int sliding_window, int comp_ratio_align, int dspark_swa) {
        max_slots_ = std::max(0, max_slots);
        kv_ring_cap_ = std::max(0, kv_ring_cap);
        sliding_window_ = std::max(0, sliding_window);
        comp_ratio_align_ = std::max(1, comp_ratio_align);
        dspark_swa_ = std::max(0, dspark_swa);
        clock_ = 0;
        tokens_.assign((size_t)max_slots_, {});
        max_written_.assign((size_t)max_slots_, 0);
        min_valid_swa_.assign((size_t)max_slots_, 0);
        last_touch_.assign((size_t)max_slots_, 0);
    }

    bool can_reuse_dspark(int slot_id,
                          const std::vector<int32_t>& prompt,
                          bool want_dspark,
                          bool dspark_valid,
                          int dspark_written) const {
        if (!want_dspark || !dspark_valid || dspark_written <= 0) return false;
        if (slot_id < 0 || slot_id >= max_slots_) return false;
        if (prompt.size() < 2u) return false;
        const auto& cached = tokens_[(size_t)slot_id];
        if (cached.empty()) return false;
        if ((int)cached.size() != dspark_written) return false;
        if ((size_t)dspark_written >= prompt.size()) return false;
        if ((dspark_written % comp_ratio_align_) != 0) return false;
        for (int i = 0; i < dspark_written; ++i) {
            if (cached[(size_t)i] != prompt[(size_t)i]) return false;
        }
        int hit = dspark_written;
        int mw = std::max(max_written_[(size_t)slot_id], (int)cached.size());
        if (sliding_window_ > 0 && kv_ring_cap_ > 0 && mw > kv_ring_cap_) {
            if (kv_ring_cap_ <= sliding_window_ || (mw - hit) > (kv_ring_cap_ - sliding_window_)) {
                return false;
            }
        }
        if (min_valid_swa_[(size_t)slot_id] > 0) {
            int need_earliest = (sliding_window_ > 0) ? std::max(0, hit - sliding_window_) : 0;
            if (need_earliest < min_valid_swa_[(size_t)slot_id]) {
                return false;
            }
        }
        return true;
    }

    int compute_hit(int slot_id,
                    const std::vector<int32_t>& prompt,
                    bool want_dspark,
                    bool dspark_valid = false,
                    int dspark_written = 0,
                    bool* out_dspark_reusable = nullptr) const {
        if (out_dspark_reusable) *out_dspark_reusable = false;
        if (can_reuse_dspark(slot_id, prompt, want_dspark, dspark_valid, dspark_written)) {
            if (out_dspark_reusable) *out_dspark_reusable = true;
            return dspark_written;
        }
        if (slot_id < 0 || slot_id >= max_slots_) return 0;
        if (prompt.size() < 2u) return 0;
        const auto& cached = tokens_[(size_t)slot_id];
        if (cached.empty()) return 0;

        size_t lim = std::min(cached.size(), prompt.size());
        size_t lcp = 0;
        while (lcp < lim && cached[lcp] == prompt[lcp]) ++lcp;
        if (lcp >= prompt.size()) lcp = prompt.size() - 1u;
        if (lcp == 0u) return 0;

        int hit = (int)lcp;
        if (want_dspark && dspark_swa_ > 0) {
            int max_hit_ds = std::max(0, (int)prompt.size() - dspark_swa_);
            if (hit > max_hit_ds) hit = max_hit_ds;
        }
        hit = (hit / comp_ratio_align_) * comp_ratio_align_;
        if (hit <= 0) return 0;

        int mw = std::max(max_written_[(size_t)slot_id], (int)cached.size());
        if (sliding_window_ > 0 && kv_ring_cap_ > 0 && mw > kv_ring_cap_) {
            if (kv_ring_cap_ <= sliding_window_ || (mw - hit) > (kv_ring_cap_ - sliding_window_)) {
                return 0;
            }
        }
        if (min_valid_swa_[(size_t)slot_id] > 0) {
            int need_earliest = (sliding_window_ > 0) ? std::max(0, hit - sliding_window_) : 0;
            if (need_earliest < min_valid_swa_[(size_t)slot_id]) {
                return 0;
            }
        }
        return hit;
    }

    SlotPrefixSelection select_slot(const std::vector<int32_t>& prompt,
                                    const std::vector<bool>& slot_used,
                                    int max_dspark_slots,
                                    bool can_dspark,
                                    const std::vector<bool>* slot_dspark_valid = nullptr,
                                    const std::vector<int>* slot_dspark_written = nullptr) const {
        SlotPrefixSelection best{};
        uint64_t best_touch = 0;
        for (int s = 0; s < max_slots_ && s < (int)slot_used.size(); ++s) {
            if (slot_used[(size_t)s]) continue;
            bool want_ds = (can_dspark && s < max_dspark_slots);
            bool ds_valid = (slot_dspark_valid && s < (int)slot_dspark_valid->size()) ? (*slot_dspark_valid)[(size_t)s] : false;
            int ds_written = (slot_dspark_written && s < (int)slot_dspark_written->size()) ? (*slot_dspark_written)[(size_t)s] : 0;
            bool ds_reuse = false;
            int h = compute_hit(s, prompt, want_ds, ds_valid, ds_written, &ds_reuse);
            if (h > best.hit_tokens ||
                (h > 0 && h == best.hit_tokens &&
                 ((ds_reuse && !best.dspark_reusable) ||
                  (ds_reuse == best.dspark_reusable && last_touch_[(size_t)s] > best_touch)))) {
                best.slot_id = s;
                best.hit_tokens = h;
                best.dspark_reusable = ds_reuse;
                best_touch = last_touch_[(size_t)s];
            }
        }
        if (best.slot_id >= 0) return best;

        // No prefix hit: prefer an empty free slot first so cached long conversations stay intact.
        for (int s = 0; s < max_slots_ && s < (int)slot_used.size(); ++s) {
            if (!slot_used[(size_t)s] && tokens_[(size_t)s].empty()) {
                return {s, 0, false};
            }
        }

        // All free slots have cached tokens: evict the shortest-cached (tie-break by LRU).
        int victim = -1;
        size_t victim_len = std::numeric_limits<size_t>::max();
        uint64_t victim_touch = std::numeric_limits<uint64_t>::max();
        for (int s = 0; s < max_slots_ && s < (int)slot_used.size(); ++s) {
            if (slot_used[(size_t)s]) continue;
            size_t len = tokens_[(size_t)s].size();
            uint64_t ts = last_touch_[(size_t)s];
            if (len < victim_len || (len == victim_len && ts < victim_touch)) {
                victim = s;
                victim_len = len;
                victim_touch = ts;
            }
        }
        return {victim, 0, false};
    }

    int peek_best_hit(const std::vector<int32_t>& prompt,
                      const std::vector<bool>& slot_used,
                      int max_dspark_slots,
                      bool can_dspark,
                      const std::vector<bool>* slot_dspark_valid = nullptr,
                      const std::vector<int>* slot_dspark_written = nullptr) const {
        return select_slot(prompt, slot_used, max_dspark_slots, can_dspark,
                           slot_dspark_valid, slot_dspark_written).hit_tokens;
    }

    void on_admit(int slot_id, int hit_tokens) {
        if (slot_id < 0 || slot_id >= max_slots_) return;
        last_touch_[(size_t)slot_id] = ++clock_;
        if (hit_tokens <= 0) {
            tokens_[(size_t)slot_id].clear();
            max_written_[(size_t)slot_id] = 0;
            min_valid_swa_[(size_t)slot_id] = 0;
        } else {
            if ((int)tokens_[(size_t)slot_id].size() > hit_tokens) {
                tokens_[(size_t)slot_id].resize((size_t)hit_tokens);
            }
        }
    }

    void record_tokens(int slot_id, int start_pos, const int32_t* toks, int count, int written_end = -1) {
        if (slot_id < 0 || slot_id >= max_slots_ || start_pos < 0 || count < 0) return;
        auto& dst = tokens_[(size_t)slot_id];
        if (count > 0 && toks != nullptr) {
            size_t end_pos = (size_t)start_pos + (size_t)count;
            if (dst.size() < end_pos) dst.resize(end_pos, 0);
            for (int i = 0; i < count; ++i) dst[(size_t)start_pos + (size_t)i] = toks[i];
        }
        int w_end = (written_end >= 0) ? written_end : (start_pos + count);
        if (w_end > max_written_[(size_t)slot_id]) max_written_[(size_t)slot_id] = w_end;
        last_touch_[(size_t)slot_id] = ++clock_;
    }

    void touch_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= max_slots_) return;
        last_touch_[(size_t)slot_id] = ++clock_;
    }

    void clear_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= max_slots_) return;
        tokens_[(size_t)slot_id].clear();
        max_written_[(size_t)slot_id] = 0;
        min_valid_swa_[(size_t)slot_id] = 0;
        last_touch_[(size_t)slot_id] = 0;
    }

    size_t slot_len(int slot_id) const {
        if (slot_id < 0 || slot_id >= max_slots_) return 0;
        return tokens_[(size_t)slot_id].size();
    }

    const std::vector<int32_t>& slot_tokens(int slot_id) const {
        static const std::vector<int32_t> kEmpty;
        if (slot_id < 0 || slot_id >= max_slots_) return kEmpty;
        return tokens_[(size_t)slot_id];
    }

    int slot_max_written(int slot_id) const {
        if (slot_id < 0 || slot_id >= max_slots_) return 0;
        return max_written_[(size_t)slot_id];
    }

    int select_evict_slot(const std::vector<bool>& slot_used) const {
        for (int s = 0; s < max_slots_ && s < (int)slot_used.size(); ++s) {
            if (!slot_used[(size_t)s] && tokens_[(size_t)s].empty()) return s;
        }
        int victim = -1;
        size_t victim_len = std::numeric_limits<size_t>::max();
        uint64_t victim_touch = std::numeric_limits<uint64_t>::max();
        for (int s = 0; s < max_slots_ && s < (int)slot_used.size(); ++s) {
            if (slot_used[(size_t)s]) continue;
            size_t len = tokens_[(size_t)s].size();
            uint64_t ts = last_touch_[(size_t)s];
            if (len < victim_len || (len == victim_len && ts < victim_touch)) {
                victim = s;
                victim_len = len;
                victim_touch = ts;
            }
        }
        return victim;
    }

    void set_min_valid_swa(int slot_id, int pos) {
        if (slot_id < 0 || slot_id >= max_slots_ || pos <= 0) return;
        if (pos > min_valid_swa_[(size_t)slot_id]) min_valid_swa_[(size_t)slot_id] = pos;
    }

    int slot_min_valid_swa(int slot_id) const {
        if (slot_id < 0 || slot_id >= max_slots_) return 0;
        return min_valid_swa_[(size_t)slot_id];
    }

    bool slot_swa_complete(int slot_id, int len = -1) const {
        if (slot_id < 0 || slot_id >= max_slots_) return false;
        int mvs = min_valid_swa_[(size_t)slot_id];
        if (mvs <= 0) return true;
        int valid_len = (len >= 0) ? len : (int)tokens_[(size_t)slot_id].size();
        int earliest = (sliding_window_ > 0) ? std::max(0, valid_len - sliding_window_) : 0;
        return earliest >= mvs;
    }

    void restore_slot(int slot_id, const std::vector<int32_t>& toks) {
        if (slot_id < 0 || slot_id >= max_slots_) return;
        tokens_[(size_t)slot_id] = toks;
        max_written_[(size_t)slot_id] = (int)toks.size();
        min_valid_swa_[(size_t)slot_id] =
            (sliding_window_ > 0 && (int)toks.size() > sliding_window_)
            ? ((int)toks.size() - sliding_window_) : 0;
        last_touch_[(size_t)slot_id] = ++clock_;
    }
};

struct ExactDecoderSuffixPlan {
    int chunk_len = 0;
    bool encoder_only = false;
    int suffix_origin = 0;
};

inline int exact_decoder_suffix_min_valid_swa(int suffix_origin, int min_suffix_rows, int sliding_window) {
    if (suffix_origin <= 0) return 0;
    int warmup = (sliding_window > 0 && min_suffix_rows > sliding_window)
                     ? (min_suffix_rows - sliding_window)
                     : std::max(0, min_suffix_rows);
    return suffix_origin + warmup;
}

inline ExactDecoderSuffixPlan plan_exact_decoder_suffix_chunk(
    int p, int chunk, int plen, int next_cp, int min_suffix_rows,
    int current_suffix_origin, bool allow_encoder_only, int block_align = 64) {
    if (current_suffix_origin > p) current_suffix_origin = 0;
    int n = std::min(chunk, plen - p);
    if (next_cp > 0 && p < next_cp && p + n > next_cp) {
        n = next_cp - p;
    }
    if (!allow_encoder_only || min_suffix_rows <= 0 || n <= 0) {
        return {n, false, current_suffix_origin};
    }
    int target = (next_cp > 0 && p < next_cp && next_cp < plen) ? next_cp : plen;
    if (target - p <= chunk) {
        return {n, false, current_suffix_origin};
    }
    int align = std::max(1, block_align);
    int max_enc_end = target - min_suffix_rows;
    int enc_boundary = (max_enc_end > 0) ? ((max_enc_end / align) * align) : 0;
    if (p < enc_boundary) {
        if (p + n <= enc_boundary) {
            return {n, true, p + n};
        }
        int enc_len = enc_boundary - p;
        if (enc_len >= 512 && target - enc_boundary <= chunk) {
            return {enc_len, true, enc_boundary};
        }
    }
    return {n, false, current_suffix_origin};
}

} // namespace ink
