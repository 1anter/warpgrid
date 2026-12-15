#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#ifdef __linux__
#include <cerrno>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#include "expert_eviction.hpp"

namespace ink {

/** One expert read the caller must perform: copy expert `expert` of layer `layer` into pool slot `slot`. */
struct Qwen4ExpertLoad {
    int slot = -1;
    int layer = -1;
    int expert = -1;
};

/**
 * Host bookkeeping for a fixed pool of NVFP4 expert slots shared by every MoE layer. The kernels
 * index experts by slot, so each layer call maps its routed expert ids to slots and reads the
 * missing experts first. Slots handed out by the last acquire stay pinned until the next acquire,
 * because the kernel that reads them is still in flight while the next layer is prefetched.
 */
class Qwen4ExpertSlotPool {
public:
    struct Stats {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t prefetch_issued = 0;
        uint64_t prefetch_hits = 0;
    };

    Qwen4ExpertSlotPool(int num_slots, int num_layers, int num_experts)
        : num_slots_(num_slots), num_layers_(num_layers), num_experts_(num_experts),
          slot_layer_(static_cast<size_t>(num_slots), -1), slot_expert_(static_cast<size_t>(num_slots), -1),
          slot_touch_(static_cast<size_t>(num_slots), 0), slot_rehits_(static_cast<size_t>(num_slots), 0),
          slot_pinned_(static_cast<size_t>(num_slots), 0), slot_prefetched_(static_cast<size_t>(num_slots), 0),
          map_(static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts), -1),
          expert_freq_(static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts), 0) {
        if (num_slots <= 0 || num_layers <= 0 || num_experts <= 0) {
            throw std::runtime_error("Qwen4ExpertSlotPool needs positive slots, layers and experts");
        }
    }

    int num_slots() const { return num_slots_; }

    /** Slot holding expert `expert` of `layer`, or -1 when it is not resident. */
    int slot_of(int layer, int expert) const {
        if (!valid(layer, expert)) return -1;
        return map_[key(layer, expert)];
    }

    /**
     * Releases the previous pins, maps the n routed ids of `layer` to slots in out_slots (an id
     * outside [0, num_experts) maps to -1, which the kernels skip) and pins them. Returns the loads
     * for experts that were not resident; their slots count as resident from now on. Throws when the
     * layer routes to more distinct experts than the pool holds.
     */
    std::vector<Qwen4ExpertLoad> acquire(int layer, const int32_t* ids, int n, int32_t* out_slots,
                                         bool is_prefill = false) {
        for (int s : pinned_) slot_pinned_[static_cast<size_t>(s)] = 0;
        pinned_.clear();
        if (layer < 0 || layer >= num_layers_) throw std::runtime_error("Qwen4ExpertSlotPool: layer out of range");
        std::vector<int> distinct;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            if (!valid(layer, e)) continue;
            bool seen = false;
            for (int d : distinct) seen = seen || d == e;
            if (!seen) distinct.push_back(e);
        }
        if (static_cast<int>(distinct.size()) > num_slots_) {
            throw std::runtime_error("Qwen4ExpertSlotPool: a layer routes to more experts than the pool has slots");
        }
        schedule_.on_layer(layer);
        const uint32_t freq_w = is_prefill ? 1u : 2u;
        for (int e : distinct) {
            uint32_t& f = expert_freq_[key(layer, e)];
            f = (f > UINT32_MAX - freq_w) ? UINT32_MAX : (f + freq_w);
        }
        std::vector<Qwen4ExpertLoad> loads;
        for (int e : distinct) {
            const int s = map_[key(layer, e)];
            if (s < 0) continue;
            ++stats_.hits;
            if (slot_prefetched_[static_cast<size_t>(s)]) {
                ++stats_.prefetch_hits;
                slot_prefetched_[static_cast<size_t>(s)] = 0;
            } else if (!is_prefill) {
                ++slot_rehits_[static_cast<size_t>(s)];
            }
            touch_and_pin(s);
        }
        for (int e : distinct) {
            if (map_[key(layer, e)] >= 0) continue;
            const int s = pick_victim([](int) { return true; });
            if (s < 0) throw std::runtime_error("Qwen4ExpertSlotPool: no unpinned slot left");
            assign(s, layer, e, false);
            if (!is_prefill) {
                // Decode loads age old protected slots periodically so domain switches adapt via LRU.
                age_rehits_after_load(slot_rehits_, decode_loads_since_aging_);
            }
            touch_and_pin(s);
            ++stats_.misses;
            loads.push_back({s, layer, e});
        }
        for (int i = 0; i < n; ++i) out_slots[i] = valid(layer, ids[i]) ? map_[key(layer, ids[i])] : -1;
        return loads;
    }

    /**
     * Reserves slots for up to max_loads predicted experts of `layer` that are not resident, never
     * evicting a pinned slot or another expert predicted in the same call, and returns their loads.
     */
    std::vector<Qwen4ExpertLoad> prefetch(int layer, const int32_t* ids, int n, int max_loads) {
        std::vector<Qwen4ExpertLoad> loads;
        if (layer < 0 || layer >= num_layers_) return loads;
        std::vector<uint8_t> reserved(static_cast<size_t>(num_slots_), 0);
        for (int i = 0; i < n && static_cast<int>(loads.size()) < max_loads; ++i) {
            const int e = ids[i];
            if (!valid(layer, e) || map_[key(layer, e)] >= 0) continue;
            const int s = pick_victim([&](int c) { return reserved[static_cast<size_t>(c)] == 0; });
            if (s < 0) break;
            assign(s, layer, e, true);
            slot_touch_[static_cast<size_t>(s)] = ++clock_;
            reserved[static_cast<size_t>(s)] = 1;
            ++stats_.prefetch_issued;
            loads.push_back({s, layer, e});
        }
        return loads;
    }

    /** Forgets the expert in `slot` after its read failed, so the slot is reused as empty. */
    void invalidate(int slot) {
        if (slot < 0 || slot >= num_slots_) return;
        const size_t s = static_cast<size_t>(slot);
        if (slot_layer_[s] >= 0) map_[key(slot_layer_[s], slot_expert_[s])] = -1;
        slot_layer_[s] = -1;
        slot_expert_[s] = -1;
        slot_rehits_[s] = 0;
        slot_prefetched_[s] = 0;
    }

    const Stats& stats() const { return stats_; }
    const std::vector<uint32_t>& expert_freq() const { return expert_freq_; }
    int num_layers() const { return num_layers_; }
    int num_experts() const { return num_experts_; }

    void seed_freq(int layer, int expert, uint32_t count) {
        if (!valid(layer, expert) || count == 0u) return;
        uint32_t& f = expert_freq_[key(layer, expert)];
        f = (f > UINT32_MAX - count) ? UINT32_MAX : (f + count);
    }

    /**
     * Prewarms up to num_slots_ free slots with persisted hot (layer, expert) pairs at load time.
     * Prewarmed entries enter with slot_rehits_=1 so initial cold prefills do not evict them.
     */
    std::vector<Qwen4ExpertLoad> seed_prewarm(const std::vector<std::pair<int, int>>& pairs) {
        std::vector<Qwen4ExpertLoad> loads;
        loads.reserve(std::min(pairs.size(), static_cast<size_t>(num_slots_)));
        int next_free = 0;
        for (const auto& le : pairs) {
            const int layer = le.first;
            const int expert = le.second;
            if (!valid(layer, expert) || map_[key(layer, expert)] >= 0) continue;
            while (next_free < num_slots_ && slot_layer_[static_cast<size_t>(next_free)] >= 0) {
                ++next_free;
            }
            if (next_free >= num_slots_) break;
            assign(next_free, layer, expert, false);
            slot_touch_[static_cast<size_t>(next_free)] = ++clock_;
            slot_rehits_[static_cast<size_t>(next_free)] = 1u;
            loads.push_back({next_free, layer, expert});
            ++next_free;
        }
        return loads;
    }

    /**
     * Cache-aware decode expert skipping: for each token (K routed experts), drops non-resident
     * experts whose router weight < skip_weight_thresh while keeping all resident experts and at
     * least min_keep total experts per token (highest-weight first), then renormalizes kept weights
     * to preserve the original per-token weight sum. Dropped entries get ids[i] = -1, weights[i] = 0.
     * Returns total number of skipped cache-miss experts.
     */
    int skip_cold_misses(int layer, int T, int K, int32_t* ids, float* weights,
                         float skip_weight_thresh, int min_keep = 4) const {
        if (skip_weight_thresh <= 0.0f || min_keep >= K || T <= 0 || K <= 0) return 0;
        if (min_keep < 1) min_keep = 1;
        int total_skipped = 0;
        std::vector<int> order(static_cast<size_t>(K));
        for (int t = 0; t < T; ++t) {
            int32_t* t_ids = ids + static_cast<size_t>(t) * static_cast<size_t>(K);
            float* t_wts = weights + static_cast<size_t>(t) * static_cast<size_t>(K);
            float orig_sum = 0.0f;
            int valid_cnt = 0;
            for (int k = 0; k < K; ++k) {
                order[static_cast<size_t>(k)] = k;
                if (t_ids[k] >= 0) {
                    orig_sum += t_wts[k];
                    ++valid_cnt;
                }
            }
            if (valid_cnt <= min_keep || orig_sum <= 0.0f) continue;
            // Sort indices ascending by weight so we drop the lowest-weight misses first.
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return t_wts[a] < t_wts[b];
            });
            int kept = valid_cnt;
            int skipped_tok = 0;
            for (int idx : order) {
                if (kept <= min_keep) break;
                const int e = t_ids[idx];
                if (e < 0) continue;
                if (slot_of(layer, e) >= 0) continue; // Resident: zero I/O cost, always keep.
                if (t_wts[idx] < skip_weight_thresh) {
                    t_ids[idx] = -1;
                    t_wts[idx] = 0.0f;
                    --kept;
                    ++skipped_tok;
                }
            }
            if (skipped_tok > 0) {
                float kept_sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    if (t_ids[k] >= 0) kept_sum += t_wts[k];
                }
                if (kept_sum > 0.0f) {
                    const float scale = orig_sum / kept_sum;
                    for (int k = 0; k < K; ++k) {
                        if (t_ids[k] >= 0) t_wts[k] *= scale;
                    }
                }
                total_skipped += skipped_tok;
            }
        }
        return total_skipped;
    }

private:
    bool valid(int layer, int expert) const {
        return layer >= 0 && layer < num_layers_ && expert >= 0 && expert < num_experts_;
    }
    size_t key(int layer, int expert) const {
        return static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) + static_cast<size_t>(expert);
    }

    template <typename Extra>
    int pick_victim(Extra extra) const {
        return select_expert_victim(
            num_slots_, schedule_, [&](int i) { return slot_layer_[static_cast<size_t>(i)]; },
            [&](int i) { return slot_touch_[static_cast<size_t>(i)]; },
            [&](int i) { return slot_rehits_[static_cast<size_t>(i)]; },
            [&](int i) { return slot_pinned_[static_cast<size_t>(i)] == 0 && extra(i); });
    }

    void assign(int slot, int layer, int expert, bool prefetched) {
        invalidate(slot);
        const size_t s = static_cast<size_t>(slot);
        slot_layer_[s] = layer;
        slot_expert_[s] = expert;
        slot_prefetched_[s] = prefetched ? 1 : 0;
        map_[key(layer, expert)] = slot;
    }

    void touch_and_pin(int slot) {
        const size_t s = static_cast<size_t>(slot);
        slot_touch_[s] = ++clock_;
        if (!slot_pinned_[s]) {
            slot_pinned_[s] = 1;
            pinned_.push_back(slot);
        }
    }

    int num_slots_;
    int num_layers_;
    int num_experts_;
    std::vector<int> slot_layer_;
    std::vector<int> slot_expert_;
    std::vector<uint64_t> slot_touch_;
    std::vector<uint32_t> slot_rehits_;
    std::vector<uint8_t> slot_pinned_;
    std::vector<uint8_t> slot_prefetched_;
    std::vector<int> map_;
    std::vector<uint32_t> expert_freq_;
    std::vector<int> pinned_;
    uint64_t clock_ = 0;
    uint64_t decode_loads_since_aging_ = 0;
    LayerScheduleTracker schedule_;
    Stats stats_;
};

/** Expert streaming decision: whether to stream and the pool size in slots. */
struct Qwen4StreamPlan {
    bool stream = false;
    int slots = 0;
};

/** Memory kept free for the CUDA context, activations and the OS when the pool is sized automatically. */
constexpr uint64_t kQwen4StreamReserveBytes = 512ull << 20;

/**
 * Decides whether Qwen4 experts stream from storage. force < 0 never streams, force > 0 always
 * streams, force == 0 streams only when resident_bytes plus every expert plus the reserve exceed
 * avail_bytes. The pool takes what is left of avail_bytes after resident_bytes and the reserve, or
 * pool_gb GiB when pool_gb > 0 and that is smaller; it never exceeds one slot per expert. Throws when
 * the pool cannot hold one full layer (num_experts slots).
 */
inline Qwen4StreamPlan qwen4_plan_expert_stream(uint64_t avail_bytes, uint64_t resident_bytes, uint64_t expert_bytes,
                                                int num_layers, int num_experts, int force, double pool_gb) {
    Qwen4StreamPlan plan;
    if (force < 0 || expert_bytes == 0 || num_layers <= 0 || num_experts <= 0) return plan;
    const uint64_t all_slots = static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(num_experts);
    const uint64_t needed = resident_bytes + expert_bytes * all_slots + kQwen4StreamReserveBytes;
    if (force == 0 && needed <= avail_bytes) return plan;
    uint64_t pool_bytes = 0;
    if (avail_bytes > resident_bytes + kQwen4StreamReserveBytes) {
        pool_bytes = avail_bytes - resident_bytes - kQwen4StreamReserveBytes;
    }
    if (pool_gb > 0.0) {
        pool_bytes = std::min(pool_bytes, static_cast<uint64_t>(pool_gb * static_cast<double>(1ull << 30)));
    }
    const uint64_t slots = std::min<uint64_t>(pool_bytes / expert_bytes, all_slots);
    if (slots < static_cast<uint64_t>(num_experts)) {
        throw std::runtime_error("Qwen4 expert streaming: the pool cannot hold one layer's experts");
    }
    plan.stream = true;
    plan.slots = static_cast<int>(slots);
    return plan;
}

/** Dual-pool expert streaming decision for mixed-precision (e.g. per-layer Q3 + Q2) checkpoints. */
struct Qwen4MixedStreamPlan {
    bool stream = false;
    int primary_slots = 0;   // Q3 (or NVFP4) pool slots
    int secondary_slots = 0; // Q2 pool slots
};

/**
 * Partitions available memory between a primary expert pool (e.g. Q3_G32) and a secondary pool
 * (e.g. Q2_G32) for mixed per-layer MoE checkpoints. Each active pool is guaranteed at least
 * `num_experts` slots (one full layer) and at most `layers * num_experts` slots, targeting equal
 * resident-slot-per-layer coverage across both formats.
 */
inline Qwen4MixedStreamPlan qwen4_plan_mixed_expert_stream(
    uint64_t avail_bytes, uint64_t resident_bytes,
    uint64_t primary_expert_bytes, int primary_layers,
    uint64_t secondary_expert_bytes, int secondary_layers,
    int num_experts, int force, double pool_gb) {
    Qwen4MixedStreamPlan plan;
    if (force < 0 || num_experts <= 0) return plan;
    if (secondary_layers <= 0) {
        auto p = qwen4_plan_expert_stream(avail_bytes, resident_bytes, primary_expert_bytes,
                                          primary_layers, num_experts, force, pool_gb);
        plan.stream = p.stream;
        plan.primary_slots = p.slots;
        return plan;
    }
    if (primary_layers <= 0) {
        auto s = qwen4_plan_expert_stream(avail_bytes, resident_bytes, secondary_expert_bytes,
                                          secondary_layers, num_experts, force, pool_gb);
        plan.stream = s.stream;
        plan.secondary_slots = s.slots;
        return plan;
    }
    if (primary_expert_bytes == 0 || secondary_expert_bytes == 0) return plan;

    const uint64_t all_primary = static_cast<uint64_t>(primary_layers) * static_cast<uint64_t>(num_experts);
    const uint64_t all_secondary = static_cast<uint64_t>(secondary_layers) * static_cast<uint64_t>(num_experts);
    const uint64_t needed = resident_bytes + all_primary * primary_expert_bytes +
                            all_secondary * secondary_expert_bytes + kQwen4StreamReserveBytes;
    if (force == 0 && needed <= avail_bytes) return plan;

    uint64_t pool_bytes = 0;
    if (avail_bytes > resident_bytes + kQwen4StreamReserveBytes) {
        pool_bytes = avail_bytes - resident_bytes - kQwen4StreamReserveBytes;
    }
    if (pool_gb > 0.0) {
        pool_bytes = std::min(pool_bytes, static_cast<uint64_t>(pool_gb * static_cast<double>(1ull << 30)));
    }

    const uint64_t min_p_bytes = static_cast<uint64_t>(num_experts) * primary_expert_bytes;
    const uint64_t min_s_bytes = static_cast<uint64_t>(num_experts) * secondary_expert_bytes;
    if (pool_bytes < min_p_bytes + min_s_bytes) {
        throw std::runtime_error("Qwen4 mixed expert streaming: the pool cannot hold one layer per format");
    }

    // Target equal slots-per-layer coverage across both pools:
    //   p_slots / primary_layers ~= s_slots / secondary_layers
    const double weighted_denom = static_cast<double>(primary_layers) * static_cast<double>(primary_expert_bytes) +
                                  static_cast<double>(secondary_layers) * static_cast<double>(secondary_expert_bytes);
    const double target_per_layer = static_cast<double>(pool_bytes) / weighted_denom;
    uint64_t p_slots = static_cast<uint64_t>(target_per_layer * static_cast<double>(primary_layers));
    p_slots = std::max<uint64_t>(p_slots, static_cast<uint64_t>(num_experts));
    p_slots = std::min<uint64_t>(p_slots, all_primary);
    const uint64_t max_p_for_min_s = (pool_bytes - min_s_bytes) / primary_expert_bytes;
    p_slots = std::min<uint64_t>(p_slots, max_p_for_min_s);

    uint64_t rem_bytes = pool_bytes - p_slots * primary_expert_bytes;
    uint64_t s_slots = std::min<uint64_t>(rem_bytes / secondary_expert_bytes, all_secondary);

    // If secondary hit its full-residency cap, give leftover bytes back to primary.
    if (s_slots == all_secondary && p_slots < all_primary) {
        const uint64_t leftover = pool_bytes - s_slots * secondary_expert_bytes;
        p_slots = std::min<uint64_t>(leftover / primary_expert_bytes, all_primary);
    }

    plan.stream = true;
    plan.primary_slots = static_cast<int>(p_slots);
    plan.secondary_slots = static_cast<int>(s_slots);
    return plan;
}

/**
 * Whether Qwen4 experts stream from storage at load: never with no_hybrid, always with hybrid, and
 * otherwise only on an integrated GPU with tp_size 1 when the checkpoint plus the reserve exceeds the
 * available memory.
 */
inline bool qwen4_should_stream_experts(bool integrated, int tp_size, bool hybrid, bool no_hybrid, uint64_t file_bytes,
                                        uint64_t avail_bytes) {
    if (no_hybrid) return false;
    if (hybrid) return true;
    return integrated && tp_size == 1 && file_bytes + kQwen4StreamReserveBytes > avail_bytes;
}

/** Token history the PLE lookup keeps after a forward of T tokens, as qwen4_ple_update_hist_kernel does. */
#ifndef WARPGRID_QWEN4_PLE_ADVANCE_HIST_DEFINED
#define WARPGRID_QWEN4_PLE_ADVANCE_HIST_DEFINED
inline void qwen4_ple_advance_hist(int64_t hist[2], const int32_t* tokens, int T) noexcept {
    if (!hist) return;
    if (T >= 2 && tokens) {
        hist[0] = static_cast<int64_t>(tokens[T - 2]);
        hist[1] = static_cast<int64_t>(tokens[T - 1]);
    } else if (T == 1 && tokens) {
        hist[0] = hist[1];
        hist[1] = static_cast<int64_t>(tokens[0]);
    }
}
#endif

#ifdef __linux__
/** Reliable full vectored pread handling EINTR and short reads. */
inline void qwen4_preadv_full(int fd, struct iovec* iov, int niov, uint64_t offset, size_t expected) {
    size_t done = 0;
    int idx = 0;
    while (done < expected && idx < niov) {
        ssize_t r = ::preadv(fd, iov + idx, niov - idx, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("qwen4_preadv_full failed: ") + std::strerror(errno));
        }
        if (r == 0) throw std::runtime_error("qwen4_preadv_full: unexpected EOF");
        size_t adv = static_cast<size_t>(r);
        done += adv;
        while (idx < niov && adv > 0) {
            if (adv >= iov[idx].iov_len) {
                adv -= iov[idx].iov_len;
                ++idx;
            } else {
                iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + adv;
                iov[idx].iov_len -= adv;
                adv = 0;
            }
        }
    }
}

/** Reliable full pread into a single buffer handling EINTR and short reads (allows EOF at >= min_expected). */
inline void qwen4_pread_full(int fd, void* dst, size_t len, uint64_t offset, size_t min_expected) {
    size_t done = 0;
    while (done < min_expected) {
        ssize_t r = ::pread(fd, static_cast<uint8_t*>(dst) + done, len - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("qwen4_pread_full failed: ") + std::strerror(errno));
        }
        if (r == 0) {
            if (done >= min_expected) break;
            throw std::runtime_error("qwen4_pread_full: unexpected EOF");
        }
        done += static_cast<size_t>(r);
    }
}

/**
 * Minimal zero-dependency Linux io_uring batch reader (Round 10 + Round 13).
 * Uses raw io_uring syscalls directly from <linux/io_uring.h> so no liburing dependency is needed.
 * Supports:
 *   - IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN (kernel 6.1+, automatic fallback)
 *   - Optional IORING_SETUP_IOPOLL (for O_DIRECT NVMe polling)
 *   - IORING_REGISTER_FILES (IOSQE_FIXED_FILE) to eliminate per-SQE fget/fput
 *   - IORING_REGISTER_BUFFERS (IORING_OP_READ_FIXED) with 4 KiB-aligned bounce buffers (enables O_DIRECT + single-DMA)
 */
class Qwen4IoUringReader {
public:
    struct ReadvReq {
        int fd = -1;
        int reg_file_idx = -1;
        uint64_t offset = 0;
        struct iovec* iov = nullptr;
        int niov = 0;
        size_t expected = 0;
    };

    struct ReadFixedReq {
        int fd = -1;
        int reg_file_idx = -1;
        uint64_t offset = 0;
        void* addr = nullptr;
        uint32_t len = 0;
        uint16_t buf_index = 0;
        size_t min_expected = 0;
    };

    explicit Qwen4IoUringReader(unsigned entries = 256, bool try_coop_taskrun = true, bool try_iopoll = false) {
        struct io_uring_params p{};
        uint32_t base_flags = 0;
#if defined(IORING_SETUP_COOP_TASKRUN)
        // Use COOP_TASKRUN (not SINGLE_ISSUER) because HTTP server loads the model on main thread
        // and runs decode on a dedicated worker thread.
        if (try_coop_taskrun) {
            base_flags = IORING_SETUP_COOP_TASKRUN;
        }
#else
        (void)try_coop_taskrun;
#endif
        if (try_iopoll) {
            p = {};
            p.flags = base_flags | IORING_SETUP_IOPOLL;
            fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
            if (fd_ >= 0) {
                iopoll_ = true;
                defer_taskrun_ = (base_flags != 0);
            } else if (base_flags != 0) {
                p = {};
                p.flags = IORING_SETUP_IOPOLL;
                fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
                if (fd_ >= 0) iopoll_ = true;
            }
        }
        if (fd_ < 0 && base_flags != 0) {
            p = {};
            p.flags = base_flags;
            fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
            if (fd_ >= 0) defer_taskrun_ = true;
        }
        if (fd_ < 0) {
            p = {};
            fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        }
        if (fd_ < 0) return;

        sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
            cq_ring_sz_ = sq_ring_sz_;
        }
        sq_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) { sq_ptr_ = nullptr; close_all(); return; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) { cq_ptr_ = nullptr; close_all(); return; }
        }
        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) { sqes_ = nullptr; close_all(); return; }

        sq_entries_ = p.sq_entries;
        sq_head_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sq_ptr_) + p.sq_off.head);
        sq_tail_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sq_ptr_) + p.sq_off.tail);
        sq_mask_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sq_ptr_) + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sq_ptr_) + p.sq_off.array);

        cq_head_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(cq_ptr_) + p.cq_off.head);
        cq_tail_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(cq_ptr_) + p.cq_off.tail);
        cq_mask_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(cq_ptr_) + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<struct io_uring_cqe*>(static_cast<uint8_t*>(cq_ptr_) + p.cq_off.cqes);
        ok_ = true;
    }

    ~Qwen4IoUringReader() { close_all(); }
    Qwen4IoUringReader(const Qwen4IoUringReader&) = delete;
    Qwen4IoUringReader& operator=(const Qwen4IoUringReader&) = delete;

    bool available() const { return ok_; }
    bool defer_taskrun() const { return defer_taskrun_; }
    bool iopoll() const { return iopoll_; }
    size_t registered_files_count() const { return reg_fds_.size(); }
    bool has_registered_buffers() const { return bufs_registered_; }
    size_t bounce_slots() const { return bounce_ptrs_.size(); }
    size_t bounce_slot_bytes() const { return bounce_slot_bytes_; }
    uint8_t* bounce_ptr(size_t idx) const { return bounce_ptrs_[idx]; }

    /** Register a set of file descriptors for IOSQE_FIXED_FILE (eliminates per-SQE fget/fput). */
    bool register_files(const std::vector<int>& fds) {
        if (!ok_ || fds.empty()) return false;
        if (!reg_fds_.empty()) {
            ::syscall(__NR_io_uring_register, fd_, IORING_UNREGISTER_FILES, nullptr, 0);
            reg_fds_.clear();
        }
        int r = static_cast<int>(::syscall(__NR_io_uring_register, fd_, IORING_REGISTER_FILES,
                                           fds.data(), static_cast<unsigned>(fds.size())));
        if (r < 0) return false;
        reg_fds_ = fds;
        return true;
    }

    /** Look up registered file index for an OS fd (-1 if not registered). */
    int lookup_fixed_fd(int os_fd) const {
        for (size_t i = 0; i < reg_fds_.size(); ++i) {
            if (reg_fds_[i] == os_fd) return static_cast<int>(i);
        }
        return -1;
    }

    /**
     * Allocate num_slots 4 KiB-aligned bounce buffers of slot_bytes each and register them with
     * IORING_REGISTER_BUFFERS for zero-GUP IORING_OP_READ_FIXED (also supports O_DIRECT alignment).
     * Even if kernel registration fails (e.g., RLIMIT_MEMLOCK), bounce buffers remain usable with IORING_OP_READ.
     */
    bool register_bounce_buffers(size_t num_slots, size_t slot_bytes) {
        if (!ok_ || num_slots == 0 || slot_bytes == 0) return false;
        free_bounce_buffers();
        const size_t aligned_bytes = (slot_bytes + 4095u) & ~size_t(4095u);
        bounce_ptrs_.reserve(num_slots);
        std::vector<struct iovec> iovs(num_slots);
        for (size_t i = 0; i < num_slots; ++i) {
            void* ptr = nullptr;
            if (::posix_memalign(&ptr, 4096, aligned_bytes) != 0 || !ptr) {
                free_bounce_buffers();
                return false;
            }
            bounce_ptrs_.push_back(static_cast<uint8_t*>(ptr));
            iovs[i].iov_base = ptr;
            iovs[i].iov_len = aligned_bytes;
        }
        bounce_slot_bytes_ = aligned_bytes;
        int r = static_cast<int>(::syscall(__NR_io_uring_register, fd_, IORING_REGISTER_BUFFERS,
                                           iovs.data(), static_cast<unsigned>(iovs.size())));
        bufs_registered_ = (r == 0);
        return bufs_registered_;
    }

    void readv_batch(ReadvReq* reqs, size_t n) {
        if (!ok_ || n == 0) return;
        const size_t chunk = std::max<size_t>(1, sq_entries_);
        for (size_t base = 0; base < n; base += chunk) {
            const size_t cnt = std::min(chunk, n - base);
            uint32_t tail = *sq_tail_;
            const uint32_t mask = *sq_mask_;
            for (size_t i = 0; i < cnt; ++i) {
                const uint32_t idx = tail & mask;
                struct io_uring_sqe& sqe = sqes_[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = IORING_OP_READV;
                const int rfi = (reqs[base + i].reg_file_idx >= 0)
                                    ? reqs[base + i].reg_file_idx
                                    : lookup_fixed_fd(reqs[base + i].fd);
                if (rfi >= 0) {
                    sqe.flags |= IOSQE_FIXED_FILE;
                    sqe.fd = rfi;
                } else {
                    sqe.fd = reqs[base + i].fd;
                }
                sqe.off = reqs[base + i].offset;
                sqe.addr = reinterpret_cast<uint64_t>(reqs[base + i].iov);
                sqe.len = static_cast<uint32_t>(reqs[base + i].niov);
                sqe.user_data = static_cast<uint64_t>(base + i);
                sq_array_[idx] = idx;
                ++tail;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail_ = tail;

            unsigned submitted = 0;
            unsigned completed = 0;
            auto drain_remaining = [&]() noexcept {
                while (completed < cnt && ok_) {
                    const unsigned to_sub = static_cast<unsigned>(cnt) - submitted;
                    const unsigned min_c = (to_sub > 0) ? 1u : static_cast<unsigned>(cnt - completed);
                    int dr = static_cast<int>(::syscall(__NR_io_uring_enter, fd_, to_sub, min_c,
                                                        IORING_ENTER_GETEVENTS, nullptr, 0));
                    if (dr < 0) {
                        if (errno == EINTR) continue;
                        close_all();
                        return;
                    }
                    submitted += std::min(to_sub, static_cast<unsigned>(dr));
                    uint32_t chead = *cq_head_;
                    const uint32_t ctail = *cq_tail_;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    while (chead != ctail) {
                        ++chead;
                        ++completed;
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                    *cq_head_ = chead;
                }
            };
            try {
                while (completed < cnt) {
                    const unsigned to_submit = static_cast<unsigned>(cnt) - submitted;
                    const unsigned min_complete = (to_submit > 0) ? 1u : static_cast<unsigned>(cnt - completed);
                    int r = static_cast<int>(::syscall(__NR_io_uring_enter, fd_, to_submit, min_complete,
                                                       IORING_ENTER_GETEVENTS, nullptr, 0));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        close_all();
                        throw std::runtime_error(std::string("io_uring_enter failed: ") + std::strerror(errno));
                    }
                    submitted += std::min(to_submit, static_cast<unsigned>(r));
                    uint32_t chead = *cq_head_;
                    const uint32_t ctail = *cq_tail_;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const uint32_t cmask = *cq_mask_;
                    while (chead != ctail) {
                        const struct io_uring_cqe& cqe = cqes_[chead & cmask];
                        const size_t ri = static_cast<size_t>(cqe.user_data);
                        const int32_t res = cqe.res;
                        ++chead;
                        ++completed;
                        std::atomic_thread_fence(std::memory_order_release);
                        *cq_head_ = chead;
                        if (res < 0 || static_cast<size_t>(res) != reqs[ri].expected) {
                            // Fallback to synchronous preadv_full on partial read or transient error.
                            qwen4_preadv_full(reqs[ri].fd, reqs[ri].iov, reqs[ri].niov, reqs[ri].offset, reqs[ri].expected);
                        }
                    }
                }
            } catch (...) {
                drain_remaining();
                throw;
            }
        }
    }

    template <typename Fn>
    void read_fixed_batch_cb(ReadFixedReq* reqs, size_t n, Fn&& on_done) {
        if (!ok_ || n == 0) return;
        const size_t chunk = std::max<size_t>(1, sq_entries_);
        for (size_t base = 0; base < n; base += chunk) {
            const size_t cnt = std::min(chunk, n - base);
            uint32_t tail = *sq_tail_;
            const uint32_t mask = *sq_mask_;
            for (size_t i = 0; i < cnt; ++i) {
                const uint32_t idx = tail & mask;
                struct io_uring_sqe& sqe = sqes_[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                if (bufs_registered_) {
                    sqe.opcode = IORING_OP_READ_FIXED;
                    sqe.buf_index = reqs[base + i].buf_index;
                } else {
                    sqe.opcode = IORING_OP_READ;
                }
                const int rfi = (reqs[base + i].reg_file_idx >= 0)
                                    ? reqs[base + i].reg_file_idx
                                    : lookup_fixed_fd(reqs[base + i].fd);
                if (rfi >= 0) {
                    sqe.flags |= IOSQE_FIXED_FILE;
                    sqe.fd = rfi;
                } else {
                    sqe.fd = reqs[base + i].fd;
                }
                sqe.off = reqs[base + i].offset;
                sqe.addr = reinterpret_cast<uint64_t>(reqs[base + i].addr);
                sqe.len = reqs[base + i].len;
                sqe.user_data = static_cast<uint64_t>(base + i);
                sq_array_[idx] = idx;
                ++tail;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail_ = tail;

            unsigned submitted = 0;
            unsigned completed = 0;
            auto drain_remaining = [&]() noexcept {
                while (completed < cnt && ok_) {
                    const unsigned to_sub = static_cast<unsigned>(cnt) - submitted;
                    const unsigned min_c = (to_sub > 0) ? 1u : static_cast<unsigned>(cnt - completed);
                    int dr = static_cast<int>(::syscall(__NR_io_uring_enter, fd_, to_sub, min_c,
                                                        IORING_ENTER_GETEVENTS, nullptr, 0));
                    if (dr < 0) {
                        if (errno == EINTR) continue;
                        close_all();
                        return;
                    }
                    submitted += std::min(to_sub, static_cast<unsigned>(dr));
                    uint32_t chead = *cq_head_;
                    const uint32_t ctail = *cq_tail_;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    while (chead != ctail) {
                        ++chead;
                        ++completed;
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                    *cq_head_ = chead;
                }
            };
            try {
                while (completed < cnt) {
                    const unsigned to_submit = static_cast<unsigned>(cnt) - submitted;
                    int r = static_cast<int>(::syscall(__NR_io_uring_enter, fd_, to_submit, 1u,
                                                       IORING_ENTER_GETEVENTS, nullptr, 0));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        close_all();
                        throw std::runtime_error(std::string("io_uring_enter(read_fixed) failed: ") + std::strerror(errno));
                    }
                    submitted += std::min(to_submit, static_cast<unsigned>(r));
                    uint32_t chead = *cq_head_;
                    const uint32_t ctail = *cq_tail_;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const uint32_t cmask = *cq_mask_;
                    while (chead != ctail) {
                        const struct io_uring_cqe& cqe = cqes_[chead & cmask];
                        const size_t ri = static_cast<size_t>(cqe.user_data);
                        const int32_t res = cqe.res;
                        ++chead;
                        ++completed;
                        std::atomic_thread_fence(std::memory_order_release);
                        *cq_head_ = chead;
                        if (res < 0 || static_cast<size_t>(res) < reqs[ri].min_expected) {
                            qwen4_pread_full(reqs[ri].fd, reqs[ri].addr, reqs[ri].len, reqs[ri].offset, reqs[ri].min_expected);
                        }
                        on_done(ri);
                    }
                }
            } catch (...) {
                drain_remaining();
                throw;
            }
        }
    }

    void read_fixed_batch(ReadFixedReq* reqs, size_t n) {
        read_fixed_batch_cb(reqs, n, [](size_t) {});
    }

private:
    void free_bounce_buffers() {
        if (bufs_registered_ && fd_ >= 0) {
            ::syscall(__NR_io_uring_register, fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
        }
        bufs_registered_ = false;
        for (uint8_t* p : bounce_ptrs_) std::free(p);
        bounce_ptrs_.clear();
        bounce_slot_bytes_ = 0;
    }

    void close_all() {
        free_bounce_buffers();
        if (!reg_fds_.empty() && fd_ >= 0) {
            ::syscall(__NR_io_uring_register, fd_, IORING_UNREGISTER_FILES, nullptr, 0);
        }
        reg_fds_.clear();
        if (sqes_) ::munmap(sqes_, sqes_sz_);
        if (cq_ptr_ && cq_ptr_ != sq_ptr_) ::munmap(cq_ptr_, cq_ring_sz_);
        if (sq_ptr_) ::munmap(sq_ptr_, sq_ring_sz_);
        if (fd_ >= 0) ::close(fd_);
        sqes_ = nullptr; cq_ptr_ = nullptr; sq_ptr_ = nullptr; fd_ = -1; ok_ = false;
        defer_taskrun_ = false; iopoll_ = false;
    }

    int fd_ = -1;
    bool ok_ = false;
    bool defer_taskrun_ = false;
    bool iopoll_ = false;
    bool bufs_registered_ = false;
    std::vector<int> reg_fds_;
    std::vector<uint8_t*> bounce_ptrs_;
    size_t bounce_slot_bytes_ = 0;
    uint32_t sq_entries_ = 0;
    size_t sq_ring_sz_ = 0;
    size_t cq_ring_sz_ = 0;
    size_t sqes_sz_ = 0;
    void* sq_ptr_ = nullptr;
    void* cq_ptr_ = nullptr;
    struct io_uring_sqe* sqes_ = nullptr;
    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t* sq_mask_ = nullptr;
    uint32_t* sq_array_ = nullptr;
    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t* cq_mask_ = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
};
#endif

}
