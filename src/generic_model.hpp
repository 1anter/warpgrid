#pragma once
// GenericTransformerModel: portable, zero-dependency CPU engine for standard decoder-only transformers
// loaded from a single GGUF file (src/gguf_loader.hpp).
//
// Architecture covered (per layer):
//   x += Wo * Attn(RoPE(norm_q(Wq*n(x) + bq)), RoPE(norm_k(Wk*n(x) + bk)), Wv*n(x) + bv)    (GQA, causal)
//   x += Wdown * (silu(Wgate*n(x)) * Wup*n(x))                                                (SwiGLU)
// with RMSNorm everywhere, optional Q/K bias (Qwen2/2.5, DeepSeek-R1-Distill-Qwen), optional per-head Q/K
// RMSNorm (Qwen3), RoPE in GGML "norm" (llama) or "neox" (qwen) layout, partial rotary, linear / YaRN /
// llama3 (rope_freqs tensor or rope.scaling.type metadata) scaling, NoPE layers (SmolLM3: every
// `rope.no_rope_layer_step`-th layer skips RoPE). Weights stay memory-mapped in their GGUF encoding
// (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K). Integer-quantized weights run an INT8 activation
// GEMM (activations quantized once to Q8_0 blocks, 4-token tiles, AVX-VNNI vpdpbusd when the CPU has it,
// AVX2 otherwise); F32/F16/BF16 weights use the fused fp32 vec_dot kernels. Optional sliding-window
// attention (<arch>.attention.sliding_window).
//
// KV cache, two storage modes per slot:
//  * private pages (standalone use, benches, tests): allocated as positions advance, so a 128K max context
//    costs nothing until used;
//  * shared block pool (OpenAIServer): set_slot_block_table() maps the slot's logical 64-token blocks to
//    physical blocks owned by the server's RadixPrefixCache, so a cached prefix published by one slot is
//    read in place by every later request on any slot (cross-slot prefix cache, cached_tokens > 0). With
//    INT4 KV the 16 F16 sink rows live beside physical block 0 of the sequence and are shared with it.
// Rows are F16 (default), Q8_0 (INT8) or K=Q8_0 / V=Q4_1 (INT4-V).
//
// The public surface mirrors what OpenAIServer<ModelT> (src/server.hpp) and main.cpp expect from
// Qwen4Model; speculative decoding / vision hooks are inert stubs. Every public entry point takes the
// instance mutex, so concurrent callers serialize instead of racing on the scratch buffers and KV.
//
// Vulkan offload (build with -DWARPGRID_VULKAN, i.e. make NO_CUDA=1 VULKAN=1; set use_vulkan before load()):
// the Q/K/V, O, gate/up, down projections and the LM head whose GGUF type the Vulkan kernels read
// natively (F32/Q4_0/Q4_1/Q8_0/Q4_K/Q6_K) are uploaded verbatim while they fit the device budget
// (src/vulkan/vk_gguf_backend.hpp); Q/K/V and gate/up run as one fused batched-GEMM submit each. Every
// other matrix, attention, norms, RoPE and the KV cache stay on this CPU engine.
#include "elastic_decode.hpp"
#include "gguf_loader.hpp"
#include "hw_affinity.hpp"
#include "memory_budget.hpp"
#include "model_family.hpp"
#include "ngram_drafter.hpp"
#include "plugin_loader.hpp"
#include "pp_comm.hpp"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "sampling.hpp"
#include "ssd_prefix_cache.hpp"
#include "telemetry.hpp"
#include "tokenizer.hpp"
#ifdef WARPGRID_VULKAN
#include "vulkan/vk_device_pool.hpp"
#include "vulkan/vk_gguf_backend.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef _WIN32
#include "win32_compat.hpp"
#else
#include <unistd.h>
#endif
#include <vector>

namespace ink {

// ---------------------------------------------------------------------------
// Persistent hybrid-aware thread pool: run(n_tasks, fn(task, thread)) with weighted P+E task stealing
// and Linux tier+NUMA CPU-set pinning (keeps workers strictly inside P-cores and their local NUMA node
// without rigid 1:1 runqueue stalls on shared hosts; calling thread tid=0 is intentionally left unpinned
// so HTTP/server threads are never constrained).
// ---------------------------------------------------------------------------
class CpuThreadPool {
public:
    using Fn = std::function<void(int, int)>;
    explicit CpuThreadPool(int n_threads = 0, bool pin_workers = false) { resize(n_threads, pin_workers); }
    CpuThreadPool(const CpuThreadPool&) = delete;
    CpuThreadPool& operator=(const CpuThreadPool&) = delete;
    ~CpuThreadPool() { stop(); }

    int size() const { return n_threads_; }
    bool pinned() const { return pin_workers_; }

    void resize(int n_threads, bool pin_workers = false) {
        stop();
        const auto& topo = hw::host_cpu_topology();
        if (n_threads <= 0) {
            n_threads = std::max(1, topo.recommended_compute_threads());
        }
        const int max_t = std::max(256, static_cast<int>(topo.cores.size()) * 2);
        n_threads = std::clamp(n_threads, 1, max_t);
        n_threads_ = n_threads;
#if defined(__linux__)
        const int phys_cores = topo.physical_cores();
        pin_workers_ = pin_workers && n_threads_ > 1 && !topo.compute_cpus.empty() &&
                       (phys_cores <= 0 || n_threads_ <= phys_cores);
#else
        (void)pin_workers;
        pin_workers_ = false;
#endif
        worker_cpu_sets_.assign((size_t)n_threads_, {});
        worker_is_ecore_.assign((size_t)n_threads_, 0);
        if (!topo.compute_cpus.empty()) {
            for (int i = 0; i < n_threads_; ++i) {
                const int cid = topo.compute_cpus[(size_t)i % topo.compute_cpus.size()];
                const bool is_e = (topo.tier_of_cpu(cid) == hw::CoreTier::Efficiency);
                worker_is_ecore_[(size_t)i] = is_e ? 1u : 0u;
                const int nid = topo.numa_node_of_cpu(cid);
                if (!is_e) {
                    auto it = topo.numa_p_cpus.find(nid);
                    if (it != topo.numa_p_cpus.end() && !it->second.empty()) {
                        worker_cpu_sets_[(size_t)i] = it->second;
                    }
                } else {
                    auto it = topo.numa_compute_cpus.find(nid);
                    if (it != topo.numa_compute_cpus.end() && !it->second.empty()) {
                        worker_cpu_sets_[(size_t)i] = it->second;
                    }
                }
            }
        }
        // Only spin-wait when thread count fits within distinct physical P-cores (never spin SMT siblings
        // against each other or against tid=0 on the same physical core!).
        const int phys_p = std::max(1, topo.physical_p_cores);
        worker_spin_us_ = (n_threads_ <= phys_p) ? kWorkerSpinWaitUs : 0;
        main_spin_us_ = (n_threads_ <= phys_p) ? kMainSpinWaitUs : 0;
        gen_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        sleeping_workers_.store(0, std::memory_order_relaxed);
        main_sleeping_.store(false, std::memory_order_relaxed);
        quit_.store(false, std::memory_order_relaxed);
        try {
            for (int i = 1; i < n_threads_; ++i) workers_.emplace_back([this, i] { worker(i); });
        } catch (...) {
            stop();
            n_threads_ = 1;
            pin_workers_ = false;
            throw;
        }
    }

    void run(int n_tasks, const Fn& fn) {
        if (n_tasks <= 0) return;
        if (n_threads_ == 1 || n_tasks == 1) {
            for (int t = 0; t < n_tasks; ++t) fn(t, 0);
            return;
        }
        fn_ = &fn;
        n_tasks_ = n_tasks;
        next_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        // seq_cst publish paired with sleeping_workers_ seq_cst check prevents any lost wakeup.
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        drain(fn, n_tasks, 0);
        // Wait for all workers: fast user-space pause spin (~150 us, zero sched_yield syscalls),
        // then cleanly block on done_cv_ if any worker was preempted by the OS scheduler.
        const int want = n_threads_ - 1;
        if (done_workers_.load(std::memory_order_acquire) < want) {
            if (main_spin_us_ > 0) {
                const auto wt0 = std::chrono::steady_clock::now();
                int iter = 0;
                while (done_workers_.load(std::memory_order_acquire) < want) {
                    hw::cpu_pause();
                    if ((++iter & 63) == 0) {
                        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - wt0)
                                            .count();
                        if (us >= main_spin_us_) break;
                    }
                }
            }
            if (done_workers_.load(std::memory_order_acquire) < want) {
                std::unique_lock<std::mutex> lk(done_mu_);
                main_sleeping_.store(true, std::memory_order_seq_cst);
                done_cv_.wait(lk, [&] { return done_workers_.load(std::memory_order_seq_cst) >= want; });
                main_sleeping_.store(false, std::memory_order_release);
            }
        }
        fn_ = nullptr;
    }

private:
    static constexpr int64_t kWorkerSpinWaitUs = 50;  // physical-core-only short spin (zero SMT contention, 0% idle CPU)
    static constexpr int64_t kMainSpinWaitUs = 30;    // short barrier spin before done_cv_
    int n_threads_ = 1;
    bool pin_workers_ = false;
    int64_t worker_spin_us_ = 0;
    int64_t main_spin_us_ = 0;
    std::vector<std::vector<int>> worker_cpu_sets_;
    std::vector<uint8_t> worker_is_ecore_;
    std::vector<std::thread> workers_;
    std::mutex mu_, done_mu_;
    std::condition_variable cv_, done_cv_;
    const Fn* fn_ = nullptr;
    int n_tasks_ = 0;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> done_workers_{0};
    alignas(64) std::atomic<int> next_{0};
    std::atomic<int> sleeping_workers_{0};
    std::atomic<bool> main_sleeping_{false};
    std::atomic<bool> quit_{false};

    void drain(const Fn& fn, int n_tasks, int tid) {
        const bool is_e = (tid >= 0 && (size_t)tid < worker_is_ecore_.size()) ? (worker_is_ecore_[(size_t)tid] != 0) : false;
        const int64_t nt64 = static_cast<int64_t>(n_threads_);
        for (;;) {
            // Guided weighted stealing: P-cores take small chunks (up to 4) when plenty of work remains,
            // tapering to 1 near the tail; E-cores always take 1 task so they never stall P-cores.
            int chunk = 1;
            if (!is_e && static_cast<int64_t>(n_tasks) >= nt64 * 4) {
                const int cur = next_.load(std::memory_order_relaxed);
                const int64_t rem = static_cast<int64_t>(n_tasks) - static_cast<int64_t>(cur);
                if (rem <= 0) break;
                chunk = static_cast<int>(std::clamp<int64_t>(rem / (nt64 * 2), 1, 4));
            }
            const int t0 = next_.fetch_add(chunk, std::memory_order_relaxed);
            if (t0 >= n_tasks) break;
            const int t1 = static_cast<int>(std::min<int64_t>(n_tasks, static_cast<int64_t>(t0) + chunk));
            for (int t = t0; t < t1; ++t) fn(t, tid);
        }
    }

    void worker(int tid) {
        if (pin_workers_ && (size_t)tid < worker_cpu_sets_.size() && !worker_cpu_sets_[(size_t)tid].empty()) {
            hw::pin_current_thread_set(worker_cpu_sets_[(size_t)tid]);
        }
        const int want = n_threads_ - 1;
        uint64_t seen = 0;
        for (;;) {
            // 1) Short user-space spin-wait (only when n_threads <= physical P-cores, zero SMT contention).
            uint64_t cur = gen_.load(std::memory_order_acquire);
            if (worker_spin_us_ > 0 && cur == seen && !quit_.load(std::memory_order_acquire)) {
                const auto spin_t0 = std::chrono::steady_clock::now();
                int iter = 0;
                for (;;) {
                    cur = gen_.load(std::memory_order_acquire);
                    if (cur != seen || quit_.load(std::memory_order_acquire)) break;
                    hw::cpu_pause();
                    if ((++iter & 63) == 0) {
                        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - spin_t0)
                                            .count();
                        if (us >= worker_spin_us_) break;
                    }
                }
            }
            // 2) If still idle after kWorkerSpinWaitUs, drop cleanly into futex sleep (0% CPU between requests).
            if (cur == seen && !quit_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&] {
                    return quit_.load(std::memory_order_seq_cst) || gen_.load(std::memory_order_seq_cst) != seen;
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_release);
                cur = gen_.load(std::memory_order_acquire);
            }
            if (quit_.load(std::memory_order_acquire)) return;
            seen = cur;
            const Fn* fn = fn_;
            const int n = n_tasks_;
            if (fn) drain(*fn, n, tid);
            if (done_workers_.fetch_add(1, std::memory_order_seq_cst) + 1 == want) {
                if (main_sleeping_.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(done_mu_);
                    done_cv_.notify_one();
                }
            }
        }
    }

    void stop() {
        quit_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        for (auto& w : workers_) w.join();
        workers_.clear();
        sleeping_workers_.store(0, std::memory_order_relaxed);
        main_sleeping_.store(false, std::memory_order_relaxed);
    }
};

// ---------------------------------------------------------------------------
// Config / weights
// ---------------------------------------------------------------------------
enum class KvCacheType { F16, Q8, Q4 };

inline const char* kv_cache_type_name(KvCacheType t) {
    return t == KvCacheType::Q8 ? "Q8_0 (INT8)" : t == KvCacheType::Q4 ? "K=Q8_0/V=Q4_1 (INT4-V) + 16 sink tokens F16" : "F16";
}

// Row type of the paged KV. INT4 KV is asymmetric Q4_1 (min + scale): post-RoPE / qkv-bias K rows are
// not zero-centred, and Q4_1 costs 20 B per 32 dims vs 18 B for symmetric Q4_0.
inline uint32_t kv_cache_ggml_type(KvCacheType t) {
    return t == KvCacheType::Q8 ? gguf::GGML_Q8_0 : t == KvCacheType::Q4 ? gguf::GGML_Q4_1 : gguf::GGML_F16;
}

// INT4 KV keeps the first kKvSinkTokens positions (attention sinks: outlier keys that every later query
// attends to) in exact F16, in a small per-slot buffer beside the pages (SealKV-style).
constexpr int kKvSinkTokens = 16;

constexpr int kGenericMaxContext = 131072;

struct GenericConfig {
    std::string arch;
    std::string name;
    ModelFamily family = ModelFamily::Unknown;
    int vocab_size = 0;          // rows of the LM head (stride of logits buffers)
    int unpadded_vocab_size = 0; // == vocab_size (OpenAIServer uses it as the logits stride)
    int n_vocab_tokens = 0;      // tokens known to the tokenizer (<= vocab_size); logits above are masked
    int hidden_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int intermediate_size = 0;
    float rms_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int rope_dim = 0;
    bool rope_neox = false;
    int64_t context_length = 0;
    std::string rope_scaling_type; // "", "none", "linear", "yarn", "llama3"
    float rope_scaling_factor = 1.0f;
    int64_t rope_orig_ctx = 0;
    // Llama-3 ("llama3") frequency-dependent scaling; defaults are Llama 3.1's (read_config fills them).
    float rope_low_freq_factor = 1.0f;
    float rope_high_freq_factor = 4.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_ext_factor = -1.0f; // <0: auto (1 for yarn, 0 otherwise)
    float yarn_attn_factor = 1.0f;
    // NoPE layers: when > 0, layer l skips RoPE on Q/K iff (l + 1) % no_rope_layer_step == 0
    // (SmolLM3: 4 -> layers 3, 7, 11, ...). Read from <arch>.rope.no_rope_layer_step, default 4 for smollm3.
    int no_rope_layer_step = 0;
    bool qkv_bias = false;
    bool qk_norm = false;
    bool tied_embeddings = false;
    // Sliding-window attention (<arch>.attention.sliding_window, e.g. Mistral): a query at position p attends
    // to keys [max(0, p + 1 - window), p]. 0 = full causal attention.
    int sliding_window_size = 0;
    // Routed MoE parameters (Qwen3-MoE, Qwen2-MoE, Mixtral, DeepSeek-V2/V3, ...). expert_count == 0 for dense models.
    int expert_count = 0;
    int expert_used_count = 0;
    int expert_ffn_length = 0;
    int shared_expert_ffn_length = 0;
    int leading_dense_blocks = 0;
    int expert_gating_func = 1; // 1 = softmax (default), 2 = sigmoid
    bool expert_weights_norm = false;
    float expert_weights_scale = 1.0f;
    int expert_group_count = 0;      // DeepSeek-V3 group-limited routing (n_group)
    int expert_group_used_count = 0; // DeepSeek-V3 group-limited routing (topk_group)
    // Multi-head Latent Attention (MLA: DeepSeek-V2 / V2-Lite / V3 / R1). is_mla == true when kv_lora_rank > 0.
    bool is_mla = false;
    int kv_lora_rank = 0;
    int q_lora_rank = 0;        // 0 = direct attn_q.weight (DeepSeek-V2-Lite)
    int qk_nope_head_dim = 0;   // key_length - rope_dim
    int qk_rope_head_dim = 0;   // rope.dimension_count
    int v_head_dim = 0;         // attention.value_length (may differ from key_length in MLA)
    // Fields read by OpenAIServer (inert for this engine)
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;
    bool is_gemma4 = false;
    int head_dim_swa = 0;
    int rope_dim_swa = 0;
    float rope_theta_swa = 10000.0f;
    float embed_scale = 1.0f;
    float attn_scale = 0.0f;
    int shared_kv_layers = 0;
    int ple_dim = 0;
    std::vector<int> layer_kv_heads;
    std::vector<uint8_t> layer_is_swa;
};

struct GgufMatrix {
    uint32_t type = 0;
    const uint8_t* data = nullptr;
    int64_t K = 0;
    int64_t N = 0;
    size_t row_bytes = 0;
    const uint8_t* row(int64_t n) const { return data + (size_t)n * row_bytes; }
};

struct ColdExpertLoc {
    size_t off_gate = 0;
    size_t bytes_gate = 0;
    size_t off_up = 0;
    size_t bytes_up = 0;
    size_t off_down = 0;
    size_t bytes_down = 0;
    uint32_t type_gate = 0;
    uint32_t type_up = 0;
    uint32_t type_down = 0;
    int64_t K_gu = 0;
    int64_t N_gu = 0;
    size_t rb_gu = 0;
    size_t rb_up = 0;
    int64_t K_dn = 0;
    int64_t N_dn = 0;
    size_t rb_dn = 0;
    bool is_cold() const { return bytes_down > 0; }
};

struct GenericColdMoeStats {
    int cold_pct = 0;
    int cache_mb = 0;
    int cold_experts_total = 0;
    int hot_experts_total = 0;
    size_t cold_bytes_spilled = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t pread_bytes = 0;
    uint64_t evictions = 0;
};

class GenericColdMoeCache {
public:
    struct Entry {
        uint64_t key = UINT64_MAX;
        uint64_t last_use = 0;
        std::vector<uint8_t> gu_buf;
        std::vector<uint8_t> dn_buf;
        size_t up_offset = 0;
    };

    void configure(size_t budget_bytes, size_t expert_bytes) {
        slots_.clear();
        key_to_slot_.clear();
        clock_ = 0;
        hits_ = misses_ = pread_bytes_ = evictions_ = 0;
        if (budget_bytes == 0 || expert_bytes == 0) {
            max_slots_ = 0;
            return;
        }
        max_slots_ = std::max<size_t>(1, budget_bytes / expert_bytes);
        slots_.resize(max_slots_);
    }

    bool fetch(const gguf::GgufFile& g, int layer, int expert, const ColdExpertLoc& loc,
               GgufMatrix& out_gate, GgufMatrix& out_up, GgufMatrix& out_down) {
        const uint64_t key = (static_cast<uint64_t>(layer) << 32) | static_cast<uint32_t>(expert);
        if (max_slots_ > 0) {
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                Entry& e = slots_[it->second];
                e.last_use = ++clock_;
                ++hits_;
                bind_views(e, loc, out_gate, out_up, out_down);
                return true;
            }
        }
        ++misses_;
        Entry* target = nullptr;
        if (max_slots_ > 0) {
            size_t victim = 0;
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].key == UINT64_MAX) {
                    victim = i;
                    oldest = 0;
                    break;
                }
                if (slots_[i].last_use < oldest) {
                    oldest = slots_[i].last_use;
                    victim = i;
                }
            }
            if (slots_[victim].key != UINT64_MAX) {
                key_to_slot_.erase(slots_[victim].key);
                ++evictions_;
            }
            target = &slots_[victim];
            target->key = key;
            target->last_use = ++clock_;
            key_to_slot_[key] = victim;
        } else {
            target = &scratch_;
        }
        if (!load_entry(g, loc, *target)) {
            if (max_slots_ > 0 && target->key == key) {
                key_to_slot_.erase(key);
                target->key = UINT64_MAX;
            }
            return false;
        }
        bind_views(*target, loc, out_gate, out_up, out_down);
        return true;
    }

    size_t max_slots() const { return max_slots_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t pread_bytes() const { return pread_bytes_; }
    uint64_t evictions() const { return evictions_; }

private:
    bool load_entry(const gguf::GgufFile& g, const ColdExpertLoc& loc, Entry& e) {
        const bool contiguous_gu = (loc.off_up == loc.off_gate + loc.bytes_gate);
        const size_t gu_total = loc.bytes_gate + loc.bytes_up;
        if (e.gu_buf.size() < gu_total) e.gu_buf.resize(gu_total);
        if (e.dn_buf.size() < loc.bytes_down) e.dn_buf.resize(loc.bytes_down);
        e.up_offset = loc.bytes_gate;
        if (contiguous_gu) {
            if (!g.read_range(loc.off_gate, e.gu_buf.data(), gu_total)) return false;
        } else {
            if (!g.read_range(loc.off_gate, e.gu_buf.data(), loc.bytes_gate)) return false;
            if (!g.read_range(loc.off_up, e.gu_buf.data() + e.up_offset, loc.bytes_up)) return false;
        }
        if (!g.read_range(loc.off_down, e.dn_buf.data(), loc.bytes_down)) return false;
        pread_bytes_ += gu_total + loc.bytes_down;
        return true;
    }

    static void bind_views(const Entry& e, const ColdExpertLoc& loc,
                           GgufMatrix& out_gate, GgufMatrix& out_up, GgufMatrix& out_down) {
        out_gate = GgufMatrix{loc.type_gate, e.gu_buf.data(), loc.K_gu, loc.N_gu, loc.rb_gu};
        out_up = GgufMatrix{loc.type_up, e.gu_buf.data() + e.up_offset, loc.K_gu, loc.N_gu, loc.rb_up};
        out_down = GgufMatrix{loc.type_down, e.dn_buf.data(), loc.K_dn, loc.N_dn, loc.rb_dn};
    }

    size_t max_slots_ = 0;
    std::vector<Entry> slots_;
    Entry scratch_;
    std::unordered_map<uint64_t, size_t> key_to_slot_;
    uint64_t clock_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t pread_bytes_ = 0;
    uint64_t evictions_ = 0;
};

struct GenericLayer {
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm, bq, bk, bv;
    std::vector<float> post_attn_norm, post_ffw_norm, post_ffw_norm_1, pre_ffw_norm_2, post_ffw_norm_2;
    std::vector<float> ffn_gate_inp_s, ffn_down_exps_s;
    float layer_output_scale = 1.0f;
    bool is_swa = false;
    int num_kv_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int sliding_window = 0;
    bool has_v_proj = true;
    bool has_kv = true;
    int kv_source = 0;
    bool v_norm = false;
    GgufMatrix wq, wk, wv, wo, w_gate, w_up, w_down;
    GgufMatrix inp_gate, ple_proj;
    std::vector<float> post_norm;
    GgufMatrix wq_a, wq_b, wkv_a, wkv_b, wk_b, wv_b;
    std::vector<float> q_a_norm, kv_a_norm;
    bool wv_b_transposed = false;
    bool is_moe = false;
    GgufMatrix ffn_gate_inp;
    std::vector<float> ffn_gate_inp_b, ffn_exp_probs_b;
    std::vector<GgufMatrix> exp_gate, exp_up, exp_down;
    std::vector<ColdExpertLoc> cold_locs;
    GgufMatrix sh_gate, sh_up, sh_down, sh_gate_inp;
};

// Llama-3 RoPE frequency scaling (Meta's apply_scaling / HF rope_type "llama3"): high-frequency pairs
// (wavelength < orig_ctx / high_freq_factor) are kept, low-frequency pairs (wavelength > orig_ctx /
// low_freq_factor) are divided by `factor`, and the band in between is interpolated smoothly.
inline double llama3_scaled_inv_freq(double inv_freq, double factor, double low_freq_factor, double high_freq_factor,
                                     double orig_ctx) {
    const double kTwoPi = 2.0 * 3.14159265358979323846;
    const double wavelen = kTwoPi / inv_freq;
    const double high_freq_wavelen = orig_ctx / high_freq_factor;
    const double low_freq_wavelen = orig_ctx / low_freq_factor;
    if (wavelen < high_freq_wavelen) return inv_freq;
    if (wavelen > low_freq_wavelen || high_freq_factor <= low_freq_factor) return inv_freq / factor;
    const double smooth = (orig_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
    return (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq;
}

// RoPE scaling types RopeTable implements. Anything else (longrope, dynamic NTK, su, ...) would silently
// run as unscaled RoPE and produce garbage past the trained context, so load() refuses it.
inline bool rope_scaling_type_supported(const std::string& t) {
    return t.empty() || t == "none" || t == "linear" || t == "yarn" || t == "llama3";
}

// Precomputed RoPE frequencies (YaRN/linear/llama3 folded into an effective inverse frequency per pair).
// inv_freq is kept in double: an fp32-rounded inv_freq drifts by up to ~0.004 rad at position 131071.
struct RopeTable {
    std::vector<double> inv_freq; // [rope_dim / 2]
    float mscale = 1.0f;

    void build(const GenericConfig& c, const std::vector<float>* freq_factors) {
        int half = c.rope_dim / 2;
        inv_freq.assign((size_t)half, 0.0);
        mscale = 1.0f;
        std::string st = c.rope_scaling_type;
        float factor = c.rope_scaling_factor > 0.0f ? c.rope_scaling_factor : 1.0f;
        // rope_freqs.weight already encodes the llama3 per-pair factors (llama.cpp convert): never apply both.
        const bool has_freq_factors = freq_factors && !freq_factors->empty();
        const bool llama3 = st == "llama3" && !has_freq_factors && factor != 1.0f;
        const double llama3_orig_ctx = c.rope_orig_ctx > 0 ? (double)c.rope_orig_ctx : 8192.0;
        bool scaled = (st == "linear" || st == "yarn") && factor != 1.0f;
        float freq_scale = scaled ? 1.0f / factor : 1.0f;
        float ext = c.yarn_ext_factor >= 0.0f ? c.yarn_ext_factor : (st == "yarn" ? 1.0f : 0.0f);
        if (st != "yarn") ext = 0.0f;
        float corr0 = 0.0f, corr1 = 0.0f;
        if (ext != 0.0f) {
            double n_ctx_orig = (double)(c.rope_orig_ctx > 0 ? c.rope_orig_ctx : c.context_length);
            if (n_ctx_orig <= 0) n_ctx_orig = 4096;
            auto corr_dim = [&](double n_rot) {
                return c.rope_dim * std::log(n_ctx_orig / (n_rot * 2.0 * 3.14159265358979323846)) / (2.0 * std::log((double)c.rope_theta));
            };
            corr0 = (float)std::max(0.0, std::floor(corr_dim(c.yarn_beta_fast)));
            corr1 = (float)std::min((double)(c.rope_dim - 1), std::ceil(corr_dim(c.yarn_beta_slow)));
            mscale = c.yarn_attn_factor * (1.0f + 0.1f * std::log(1.0f / freq_scale));
        } else {
            mscale = c.yarn_attn_factor;
        }
        for (int i = 0; i < half; ++i) {
            double base = std::pow((double)c.rope_theta, -2.0 * i / (double)c.rope_dim);
            if (freq_factors && i < (int)freq_factors->size() && (*freq_factors)[i] > 0.0f) base /= (*freq_factors)[i];
            if (llama3) {
                base = llama3_scaled_inv_freq(base, factor, c.rope_low_freq_factor, c.rope_high_freq_factor,
                                              llama3_orig_ctx);
            }
            double eff = base * freq_scale;
            if (ext != 0.0f) {
                double y = ((double)i - corr0) / std::max(0.001, (double)(corr1 - corr0));
                double ramp = (1.0 - std::min(1.0, std::max(0.0, y))) * ext;
                eff = base * (freq_scale * (1.0 - ramp) + ramp);
            }
            inv_freq[(size_t)i] = eff;
        }
    }

    // cs[2*i] = cos, cs[2*i+1] = sin for position p.
    void angles(int64_t p, float* cs) const {
        for (size_t i = 0; i < inv_freq.size(); ++i) {
            double th = (double)p * inv_freq[i];
            cs[2 * i] = (float)std::cos(th) * mscale;
            cs[2 * i + 1] = (float)std::sin(th) * mscale;
        }
    }

    static void apply(float* x, const float* cs, int rope_dim, bool neox) {
        int half = rope_dim / 2;
        if (neox) {
            for (int i = 0; i < half; ++i) {
                float a = x[i], b = x[i + half], c = cs[2 * i], s = cs[2 * i + 1];
                x[i] = a * c - b * s;
                x[i + half] = a * s + b * c;
            }
        } else {
            for (int i = 0; i < half; ++i) {
                float a = x[2 * i], b = x[2 * i + 1], c = cs[2 * i], s = cs[2 * i + 1];
                x[2 * i] = a * c - b * s;
                x[2 * i + 1] = a * s + b * c;
            }
        }
    }
};

inline void rms_norm_row(const float* x, const float* w, float* y, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    float r = (float)(1.0 / std::sqrt(ss / n + eps));
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

inline void rms_norm_no_weight_row(const float* x, float* y, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    float r = (float)(1.0 / std::sqrt(ss / n + eps));
    for (int i = 0; i < n; ++i) y[i] = x[i] * r;
}

inline float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * x * (1.0f + 0.044715f * x * x)));
}

inline bool gguf_arch_uses_neox_rope(const std::string& arch) {
    return arch.rfind("qwen", 0) == 0 || arch == "phi2" || arch == "phi3" ||
           arch == "gemma3" || arch == "gemma4" || arch == "stablelm" || arch == "gptneox" || arch == "olmo2";
}

// llama.cpp hard-codes SmolLM3's NoPE period (n_no_rope_layer_step = 4); other archs rope every layer.
inline int gguf_arch_default_no_rope_layer_step(const std::string& arch) { return arch == "smollm3" ? 4 : 0; }

inline bool layer_uses_rope(int layer, int no_rope_layer_step) {
    return no_rope_layer_step <= 0 || (layer + 1) % no_rope_layer_step != 0;
}

// Pick the .gguf to run inside a checkpoint directory (largest non-mmproj file); "" when none.
inline std::string find_gguf_in_dir(const std::string& dir) {
    std::error_code ec;
    std::string best;
    uintmax_t best_size = 0;
    for (auto it = std::filesystem::directory_iterator(dir, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        std::string p = it->path().string();
        std::string fn = it->path().filename().string();
        if (fn.size() < 5 || fn.compare(fn.size() - 5, 5, ".gguf") != 0) continue;
        if (detail::icontains(fn, "mmproj")) continue;
        uintmax_t sz = it->file_size(ec);
        if (sz > best_size) { best_size = sz; best = p; }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Tokenizer from GGUF metadata + chat template selection for the family
// ---------------------------------------------------------------------------
inline void configure_tokenizer_from_gguf(const gguf::GgufFile& g, const ModelFamilyInfo& fam, Tokenizer& tok,
                                          bool quiet = false) {
    std::string model = g.get_str("tokenizer.ggml.model");
    const auto* tokens = g.get_arr_str("tokenizer.ggml.tokens");
    const auto* merges = g.get_arr_str("tokenizer.ggml.merges");
    if (!tokens || tokens->empty()) throw std::runtime_error("gguf: no tokenizer.ggml.tokens in " + g.path());
    if (!gguf_tokenizer_model_supported(model)) {
        throw std::runtime_error("gguf: tokenizer model '" + model +
                                 "' is not supported (only byte-level BPE 'gpt2' tokenizers: Qwen, Llama-3, DeepSeek)");
    }
    static const std::vector<std::string> kNoMerges;
    tok.load_from_vocab(*tokens, g.get_arr_num("tokenizer.ggml.token_type"), merges ? *merges : kNoMerges, quiet);
    const std::string pre = g.get_str("tokenizer.ggml.pre");
    bool pre_known = true;
    tok.pre_tokenizer = Tokenizer::pre_tokenizer_from_gguf(pre, &pre_known);
    if (!pre_known && !quiet) {
        fprintf(stderr, "[warpgrid] warning: unknown tokenizer.ggml.pre '%s', using the %s pre-tokenizer\n", pre.c_str(),
                Tokenizer::pre_tokenizer_name(tok.pre_tokenizer));
    }
    const std::string& arch = fam.arch;
    if (arch == "gemma4" || (tok.find_special_or_vocab("<|turn>", -1) >= 0 && tok.find_special_or_vocab("<turn|>", -1) >= 0)) {
        tok.set_chat_template(Tokenizer::ChatTemplate::Gemma4);
    } else if (fam.family == ModelFamily::DeepSeekDistill ||
        (fam.family == ModelFamily::DeepSeekV2MLA && fam.deepseek_r1_template)) {
        tok.set_chat_template(Tokenizer::ChatTemplate::DeepSeekR1);
    } else if (tok.find_special_or_vocab("<|im_start|>", -1) >= 0) {
        tok.chatml_think_mode = (arch.rfind("qwen3_7", 0) == 0 || arch.rfind("qwen37", 0) == 0) ? 1 : 0;
        tok.set_chat_template(Tokenizer::ChatTemplate::ChatML);
    } else if (tok.find_special_or_vocab("<|start_header_id|>", -1) >= 0) {
        tok.set_chat_template(Tokenizer::ChatTemplate::Llama3);
    } else if (fam.family == ModelFamily::DeepSeekV2MLA) {
        tok.set_chat_template(Tokenizer::ChatTemplate::DeepSeekR1);
    } else {
        throw std::runtime_error("gguf: cannot pick a chat template for '" + arch + "' (no ChatML/Llama-3/DeepSeek-R1 markers)");
    }
    int64_t eos = g.get_int("tokenizer.ggml.eos_token_id", -1);
    if (eos >= 0 && eos < (int64_t)tokens->size() && eos != tok.eos_id && tok.eos_alt_id < 0) tok.eos_alt_id = (int32_t)eos;
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------
class GenericTransformerModel {
public:
    GenericConfig cfg;
    ModelFamilyInfo family_info;
    gguf::GgufFile gguf;

    // Knobs matching OpenAIServer / main.cpp expectations (same names as Qwen4Model)
    int max_slots = 4;
    int max_seq_len = 32768;
    int max_batch_tokens = 512;
    // Physical KV blocks (kKvBlockSize tokens each) shared by every slot through OpenAIServer's
    // RadixPrefixCache + set_slot_block_table(). load() sizes it for every slot at max_seq_len, capped by
    // kv_pool_max_bytes (never below one slot at max_seq_len); blocks are allocated lazily on first write.
    int num_kv_blocks = 0;
    // Boundary snapshot ids for the server's prefix cache. Attention KV lives entirely in the shared blocks
    // (INT4 sink rows included), so a snapshot carries no extra state: one id per block is always enough.
    int num_snapshots = 0;
    int draft_k = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string dflash2_dir;
    bool profile_stages = false;

    // Engine options (set before load())
    KvCacheType kv_type = KvCacheType::F16;
    int n_threads = 0;            // 0 = topology-aware auto (P-cores on hybrid, NUMA-interleaved)
    int decode_threads = 0;       // > 0: dedicated T==1 decode thread pool; 0 = auto (capped for <=2.5 GiB models)
    bool cpu_pin = true;          // pin CPU pool workers to P-cores / NUMA-interleaved compute CPUs
    bool prewarm_mmap = false;    // opt-in MADV_WILLNEED / PrefetchVirtualMemory at load() to avoid cold paging stall
    int vk_prefill_min_t = 0;     // --vk-prefill-min-t: prefill threshold for Vulkan offload (0 = auto: 16 dGPU, 64 UMA iGPU)
    int32_t think_id_ = -1;
    int32_t think_end_id_ = -1;
    void set_think_tokens(int32_t t_id, int32_t te_id) { think_id_ = t_id; think_end_id_ = te_id; }
    bool ngram_in_thinking(int slot_id = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= (int)ngram_gate_.size()) return false;
        return ngram_gate_[(size_t)slot_id].in_thinking;
    }
    int effective_prefill_min_t() const {
#ifdef WARPGRID_VULKAN
        if (vk_prefill_min_t > 0) return vk_prefill_min_t;
        if (vk_) return vk_->prefill_min_t();
#endif
        return 16;
    }
    int kv_page_tokens = 256;     // KV page granularity (tokens)
    int attn_split_min_len = 512; // split-K attention only for spans longer than this
    bool q8_activations = true;   // INT8 activation GEMM for integer-quantized weights (false: fp32 vec_dot)
    size_t kv_pool_max_bytes = 0; // shared KV block pool cap; 0 = half of physical RAM
    bool quiet = false;
    int prewarm_threads = 2;
    // Vulkan projection offload (needs a -DWARPGRID_VULKAN build; load() throws otherwise).
    bool use_vulkan = false;
    std::string vulkan_device;    // --vulkan-device: index or case-insensitive name/vendor substring; "" = auto
    std::string vulkan_devices;   // --vulkan-devices: multi-GPU spec ("auto", "all", "0,1", "nvidia,intel")
    bool tp_force = false;        // --tp-force: override anti-straggler guard (e.g. mix discrete GPU + UMA iGPU)
    double vulkan_budget_gb = 0;  // > 0: weight budget on the device (or per GPU in multi-GPU); 0 = automatic
    /** Resident Vulkan KV in FP16 even when FP32 would fit. */
    bool vulkan_kv_fp16 = false;
    double ram_budget_gb = 0;     // > 0: host RAM envelope (--ram-budget); 0 = 70% of MemAvailable
    double kv_budget_gb = 0;      // > 0: explicit KV pool cap (--kv-budget-gb)
    // Persistent NVMe prefix cache (--ssd-cache <dir> [--ssd-cache-gb N])
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    // Lossless speculative decoding: either a smaller GGUF draft model (--draft-model) or zero-RAM
    // prompt-lookup N-gram drafting (--spec-ngram). draft_k is clamped to [0, 7].
    std::string draft_model_path;
    bool spec_ngram = false;
    // Optional C99 Accelerator / NPU plugin (--plugin <lib.so|lib.dll> [--plugin-config <str>]).
    std::string plugin_path;
    std::string plugin_config;
    void export_expert_profile(const std::string& path) const {
        if (path.empty() || expert_hit_counts_.empty()) return;
        std::error_code ec;
        std::filesystem::path p(path);
        for (const auto& part : p) {
            if (part == "..") return;
        }
        const std::filesystem::path parent = p.has_parent_path() ? p.parent_path() : std::filesystem::current_path(ec);
        const std::filesystem::path canon_parent = std::filesystem::weakly_canonical(parent, ec);
        if (ec || canon_parent.empty() || !p.has_filename()) return;
        const std::string safe_path = (canon_parent / p.filename()).string();
        FILE* f = nullptr;
#ifdef _WIN32
        const int fd = ::_open(safe_path.c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC, _S_IREAD | _S_IWRITE);
        if (fd >= 0) {
            f = ::_fdopen(fd, "w");
            if (!f) ::_close(fd);
        }
#else
        int flags = O_WRONLY | O_CREAT | O_TRUNC;
#ifdef O_NOFOLLOW
        flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        const int fd = ::open(safe_path.c_str(), flags, 0600);
        if (fd >= 0) {
            if (::fchmod(fd, 0600) == 0) f = ::fdopen(fd, "w");
            if (!f) ::close(fd);
        }
#endif
        if (!f) return;
        for (size_t l = 0; l < expert_hit_counts_.size(); ++l) {
            const auto& row = expert_hit_counts_[l];
            if (row.empty()) continue;
            std::vector<int> ord(row.size());
            for (size_t e = 0; e < row.size(); ++e) ord[e] = (int)e;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return row[(size_t)a] != row[(size_t)b] ? row[(size_t)a] > row[(size_t)b] : a < b;
            });
            fprintf(f, "%zu", l);
            for (int e : ord) fprintf(f, " %d:%llu", e, (unsigned long long)row[(size_t)e]);
            fprintf(f, "\n");
        }
        std::fclose(f);
    }

    int cold_moe_pct = 0;
    int cold_moe_cache_mb = 64;
    std::string hot_experts_path;
    std::string export_expert_profile_path;

    PpConfig pp_cfg;
    std::unique_ptr<PpComm> pp_comm;
    int pp_layer_start = 0;
    int pp_layer_end = -1;
    uint64_t pp_req_seq = 0;
    std::atomic<int>* pp_bound_port_out = nullptr;

    GgufMatrix tok_embd, output;
    GgufMatrix per_layer_tok_embd, per_layer_model_proj;
    std::vector<float> per_layer_proj_norm;
    std::vector<float> output_norm;
    std::vector<GenericLayer> layers;
    RopeTable rope;
    RopeTable rope_swa;

    GenericColdMoeStats cold_moe_stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        GenericColdMoeStats st = cold_moe_stats_;
        st.cache_hits = cold_moe_cache_.hits();
        st.cache_misses = cold_moe_cache_.misses();
        st.pread_bytes = cold_moe_cache_.pread_bytes();
        st.evictions = cold_moe_cache_.evictions();
        return st;
    }

    GenericTransformerModel() = default;
    virtual ~GenericTransformerModel() = default;
    GenericTransformerModel(const GenericTransformerModel&) = delete;
    GenericTransformerModel& operator=(const GenericTransformerModel&) = delete;

    // ---- loading ----
    void load(const std::string& path, int max_seq = 32768, int max_chunk = 512, int n_slots = 4) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto load_t0 = std::chrono::steady_clock::now();
        think_id_ = -1;
        think_end_id_ = -1;
        std::string file = path;
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            file = find_gguf_in_dir(path);
            if (file.empty()) {
                throw std::runtime_error("generic engine: no .gguf file in " + path +
                                         " (safetensors checkpoints of this family must be converted to GGUF first)");
            }
        }
        plugin_.reset();
        plugin_ids_.clear();
        plugin_out_ = -1;
#ifdef WARPGRID_VULKAN
        // Release any zero-copy imported Vulkan host mappings before gguf.open() unmaps the previous file.
        vk_.reset();
        vk_pool_.reset();
#endif
        gguf.open(file);
        const uint64_t avail_at_open = read_host_avail_bytes();
        if (!quiet && avail_at_open > 0 && gguf.file_size() > (avail_at_open * 9ull) / 10ull) {
            fprintf(stderr,
                    "[generic] WARNING: model file (%.2f GiB) exceeds 90%% of MemAvailable (%.2f GiB); "
                    "page-cache thrashing or OOM may occur (consider --kv-int4, smaller --max-seq-len, or a smaller quant)\n",
                    (double)gguf.file_size() / (1024.0 * 1024.0 * 1024.0),
                    (double)avail_at_open / (1024.0 * 1024.0 * 1024.0));
        }
        if (prewarm_mmap && cold_moe_pct <= 0) {
            if (!quiet) {
                fprintf(stderr, "[generic] prewarming mmap weight pages (%.2f GiB)...\n",
                        (double)gguf.file_size() / (1024.0 * 1024.0 * 1024.0));
            }
            gguf.prewarm();
        } else if (cold_moe_pct <= 0 && prewarm_threads > 0 && should_prewarm_file(gguf.file_size(), read_mem_available_bytes(), read_mem_total_bytes())) {
            const auto pw0 = std::chrono::steady_clock::now();
            const size_t pw_bytes = gguf.prewarm_page_cache(prewarm_threads);
            const double pw_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pw0).count();
            if (!quiet) {
                fprintf(stderr, "[generic] page cache prewarmed: %.2f GB in %.2f s (%.0f MB/s, %d threads)\n",
                        (double)pw_bytes / 1e9, pw_s, pw_s > 0.0 ? (double)pw_bytes / 1e6 / pw_s : 0.0, prewarm_threads);
            }
        }
        rope_freq_factors_.clear(); // a reload must not inherit the previous checkpoint's rope_freqs.weight
        family_info = detect_from_gguf(gguf);
        if (!family_info.runnable_generic) {
            throw std::runtime_error("generic engine cannot run '" + family_info.arch + "' (" +
                                     model_family_name(family_info.family) + "): " +
                                     (family_info.note.empty() ? std::string("unsupported architecture") : family_info.note));
        }
        read_config();
        load_weights();
        {
            const auto* tok_arr = gguf.get_arr_str("tokenizer.ggml.tokens");
            if (tok_arr) {
                for (size_t i = 0; i < tok_arr->size(); ++i) {
                    const std::string& s = (*tok_arr)[i];
                    if (s == "<think>") {
                        think_id_ = (int32_t)i;
                    } else if (s == "</think>") {
                        think_end_id_ = (int32_t)i;
                    }
                }
            }
        }
        {
            bool has_qkv_bias = false;
            for (const auto& L : layers) {
                if (!L.bq.empty() || !L.bk.empty() || !L.bv.empty()) {
                    has_qkv_bias = true;
                    break;
                }
            }
            if ((use_vulkan || !vulkan_devices.empty()) && has_qkv_bias && kv_type == KvCacheType::Q4) {
                kv_type = KvCacheType::Q8;
                if (!quiet) {
                    fprintf(stderr, "[generic-vulkan] Detected QKV-bias outlier architecture (%s): auto-upgraded KV cache to Q8 for coherence and SSD cache parity\n",
                            cfg.arch.c_str());
                }
            }
        }
        rope.build(cfg, rope_freq_factors_.empty() ? nullptr : &rope_freq_factors_);
        if (cfg.head_dim_swa > 0) {
            GenericConfig swa_cfg = cfg;
            swa_cfg.head_dim = cfg.head_dim_swa;
            swa_cfg.rope_dim = cfg.rope_dim_swa > 0 ? cfg.rope_dim_swa : cfg.head_dim_swa;
            swa_cfg.rope_theta = cfg.rope_theta_swa;
            rope_swa.build(swa_cfg, nullptr);
        }
        setup_cold_moe();
        // Coordinated single host RAM envelope: unified-memory Vulkan weights and KV pool share it.
        const uint64_t host_env = compute_host_ram_envelope();
        const int req_max_seq = (max_seq <= 0) ? 4096 : std::min(max_seq, kGenericMaxContext);
        init_vulkan(host_env, req_max_seq, std::max(1, n_slots));
        init_plugin(host_env);

        if (max_seq <= 0) max_seq = 4096;
        if (max_seq > kGenericMaxContext) {
            if (!quiet) fprintf(stderr, "[generic] --max-seq-len %d clamped to %d\n", max_seq, kGenericMaxContext);
            max_seq = kGenericMaxContext;
        }
        if (cfg.context_length > 0 && max_seq > cfg.context_length && !quiet) {
            fprintf(stderr, "[generic] warning: max_seq_len %d exceeds the model's trained context %lld%s\n", max_seq,
                    (long long)cfg.context_length, cfg.rope_scaling_type.empty() ? " (no RoPE scaling in GGUF metadata)" : "");
        }
        max_seq_len = max_seq;
        max_batch_tokens = std::max(1, max_chunk);
        max_slots = std::max(1, n_slots);
        if (pp_cfg.enabled()) kv_page_tokens = kKvBlockSize;
        if (kv_page_tokens <= 0) kv_page_tokens = 256;
        kv_heads_eff_ = cfg.is_mla ? 1 : cfg.num_kv_heads;
        kv_dim_eff_ = cfg.is_mla ? (cfg.kv_lora_rank + cfg.qk_rope_head_dim) : cfg.head_dim;
        bool kv_dim_aligned = (kv_dim_eff_ % 32 == 0);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const int ldim = cfg.is_mla ? kv_dim_eff_ : layers[(size_t)l].head_dim;
            if (ldim % 32 != 0) kv_dim_aligned = false;
        }
        if (kv_type != KvCacheType::F16 && !kv_dim_aligned) {
            if (!quiet) fprintf(stderr, "[generic] kv_dim %d is not a multiple of 32: quantized KV disabled, using F16\n", kv_dim_eff_);
            kv_type = KvCacheType::F16;
        }
        k_row_type_ = cfg.is_mla ? kv_cache_ggml_type(kv_type)
                                 : (kv_type == KvCacheType::Q4 ? gguf::GGML_Q8_0 : kv_cache_ggml_type(kv_type));
        v_row_type_ = kv_cache_ggml_type(kv_type);
        k_row_bytes_ = gguf::row_bytes(k_row_type_, kv_dim_eff_);
        v_row_bytes_ = cfg.is_mla ? 0 : gguf::row_bytes(v_row_type_, kv_dim_eff_);
        sink_tokens_ = kv_type == KvCacheType::Q4 ? kKvSinkTokens : 0;
        layer_kv_heads_.resize((size_t)cfg.num_layers);
        layer_kv_dim_.resize((size_t)cfg.num_layers);
        layer_k_row_bytes_.resize((size_t)cfg.num_layers);
        layer_v_row_bytes_.resize((size_t)cfg.num_layers);
        layer_unit_off_.resize((size_t)cfg.num_layers);
        layer_sink_off_.resize((size_t)cfg.num_layers);
        total_tok_bytes_ = 0;
        total_sink_bytes_ = 0;
        const size_t nvecs_sink = cfg.is_mla ? 1 : 2;
        for (int l = 0; l < cfg.num_layers; ++l) {
            const int lkv = cfg.is_mla ? 1 : layers[(size_t)l].num_kv_heads;
            const int ldim = cfg.is_mla ? kv_dim_eff_ : layers[(size_t)l].head_dim;
            const size_t lkb = gguf::row_bytes(k_row_type_, ldim);
            const size_t lvb = cfg.is_mla ? 0 : gguf::row_bytes(v_row_type_, ldim);
            layer_kv_heads_[(size_t)l] = lkv;
            layer_kv_dim_[(size_t)l] = ldim;
            layer_k_row_bytes_[(size_t)l] = lkb;
            layer_v_row_bytes_[(size_t)l] = lvb;
            if (!layers[(size_t)l].has_kv) {
                layer_unit_off_[(size_t)l] = 0;
                layer_sink_off_[(size_t)l] = 0;
                continue;
            }
            layer_unit_off_[(size_t)l] = total_tok_bytes_;
            total_tok_bytes_ += (size_t)lkv * (lkb + lvb);
            layer_sink_off_[(size_t)l] = total_sink_bytes_;
            total_sink_bytes_ += nvecs_sink * (size_t)sink_tokens_ * (size_t)lkv * ((size_t)ldim * 2u);
        }
        slots_.clear();
        slots_.resize((size_t)max_slots);

        // Shared block pool: strictly bounded by the coordinated host memory envelope
        // (subtracting unified-memory Vulkan weights + scratch reserve so iGPUs cannot OOM Linux).
        const int blocks_per_slot = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
        const int64_t full_blocks = (int64_t)max_slots * blocks_per_slot;
        uint64_t vk_host_used = 0;
#ifdef WARPGRID_VULKAN
        if (vk_ && vk_->ready() && vk_->shares_host_ram()) {
            // Only count newly allocated Vulkan buffers (KV, scratch, non-zero-copy matrices);
            // zero-copy UMA weights share the mmap page cache without duplicating RAM.
            vk_host_used = vk_->allocated_bytes() + (256ull << 20);
        } else if (vk_pool_ && vk_pool_->ready() && vk_pool_->uma_resident_bytes() > 0) {
            vk_host_used = vk_pool_->uma_resident_bytes() + (256ull << 20);
        }
#endif
        uint64_t rem = host_env > vk_host_used ? (host_env - vk_host_used) : 0;
        if (kv_budget_gb > 0.0) {
            rem = std::min(rem, static_cast<uint64_t>(kv_budget_gb * 1e9));
        }
        if (kv_pool_max_bytes > 0) {
            rem = std::min<uint64_t>(rem, kv_pool_max_bytes);
        }

        const uint64_t full_all_layers_bytes = total_tok_bytes_ * (uint64_t)max_seq_len * (uint64_t)max_slots;
        swa_ring_mode_ = false;
        swa_ring_cap_ = 0;
        swa_ring_bytes_ = 0;
        layer_swa_ring_off_.assign((size_t)cfg.num_layers, 0);
        if (cfg.is_gemma4 && cfg.sliding_window_size > 0 && max_seq_len > cfg.sliding_window_size * 4 &&
            full_all_layers_bytes > rem) {
            swa_ring_mode_ = true;
            swa_ring_cap_ = cfg.sliding_window_size + std::max(64, max_batch_tokens);
            total_tok_bytes_ = 0;
            total_sink_bytes_ = 0;
            swa_ring_bytes_ = 0;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const int lkv = layer_kv_heads_[(size_t)l];
                const int ldim = layer_kv_dim_[(size_t)l];
                const size_t lkb = layer_k_row_bytes_[(size_t)l];
                const size_t lvb = layer_v_row_bytes_[(size_t)l];
                if (!layers[(size_t)l].has_kv) {
                    layer_swa_ring_off_[(size_t)l] = 0;
                    layer_unit_off_[(size_t)l] = 0;
                    layer_sink_off_[(size_t)l] = 0;
                    continue;
                }
                if (layers[(size_t)l].is_swa) {
                    layer_swa_ring_off_[(size_t)l] = swa_ring_bytes_;
                    swa_ring_bytes_ += (size_t)swa_ring_cap_ * (size_t)lkv * (lkb + lvb);
                    layer_unit_off_[(size_t)l] = 0;
                    layer_sink_off_[(size_t)l] = 0;
                } else {
                    layer_unit_off_[(size_t)l] = total_tok_bytes_;
                    total_tok_bytes_ += (size_t)lkv * (lkb + lvb);
                    layer_sink_off_[(size_t)l] = total_sink_bytes_;
                    total_sink_bytes_ += nvecs_sink * (size_t)sink_tokens_ * (size_t)lkv * ((size_t)ldim * 2u);
                }
            }
            const uint64_t swa_reserve = (uint64_t)max_slots * swa_ring_bytes_;
            rem = rem > swa_reserve ? (rem - swa_reserve) : 0;
            if (!quiet) {
                fprintf(stderr,
                        "[generic] Gemma-4 SWA ring-buffer KV active: SWA=%d tok (%.1f MiB/slot), Global=%d layers (%.1f KB/tok -> %.2f GiB at %d ctx)\n",
                        cfg.sliding_window_size, (double)swa_ring_bytes_ / (1024.0 * 1024.0),
                        cfg.num_layers - (int)std::count_if(layers.begin(), layers.end(), [](const GenericLayer& x) { return x.is_swa; }),
                        (double)total_tok_bytes_ / 1024.0,
                        (double)total_tok_bytes_ * (double)max_seq_len / (1024.0 * 1024.0 * 1024.0),
                        max_seq_len);
            }
        }

        // Lossless speculative decoding: load optional draft model BEFORE finalizing target KV pool so
        // target + draft strictly share the same --ram-budget / --kv-budget-gb / kv_pool_max_bytes envelope.
        draft_model_.reset();
        if (!draft_model_path.empty()) {
            auto dm = std::make_unique<GenericTransformerModel>();
            dm->kv_type = kv_type;
            dm->n_threads = n_threads;
            dm->cpu_pin = cpu_pin;
            dm->q8_activations = q8_activations;
            dm->quiet = true;
            // Partition remaining KV envelope strictly between draft (<= 25%) and target (>= 75%).
            const uint64_t draft_kv_cap = std::max<uint64_t>(rem / 4, 1);
            dm->kv_pool_max_bytes = (size_t)std::min<uint64_t>(draft_kv_cap, (uint64_t)std::numeric_limits<size_t>::max());
            if (ram_budget_gb > 0.0) {
                const double draft_ram_gb = std::max(0.01, (double)rem / 1e9);
                dm->ram_budget_gb = std::min(ram_budget_gb, draft_ram_gb);
            }
            if (kv_budget_gb > 0.0) {
                dm->kv_budget_gb = (double)draft_kv_cap / 1e9;
            }
            dm->load(draft_model_path, max_seq_len, max_batch_tokens, max_slots);
            if (dm->cfg.n_vocab_tokens < cfg.n_vocab_tokens && !quiet) {
                fprintf(stderr, "[generic-spec] warning: draft vocab (%d) < target vocab (%d)\n",
                        dm->cfg.n_vocab_tokens, cfg.n_vocab_tokens);
            }
            const uint64_t draft_reserved = (uint64_t)dm->num_kv_blocks *
                (uint64_t)std::max<size_t>(1, dm->block_bytes() + (dm->sink_tokens_ > 0 ? dm->sink_bytes() : 0));
            rem = rem > draft_reserved ? (rem - draft_reserved) : 0;
            draft_model_ = std::move(dm);
            if (draft_k <= 0) draft_k = 5;
        } else if (spec_ngram) {
            if (draft_k <= 0) draft_k = 5;
        }
        if (draft_k > 7) draft_k = 7;
        if (draft_k < 0) draft_k = 0;

        kv_private_budget_bytes_ = rem;
        const size_t blk_sz = std::max<size_t>(1, block_bytes() + (sink_tokens_ > 0 ? sink_bytes() : 0));
        const int64_t cap_blocks = (int64_t)std::min<uint64_t>(rem / blk_sz, (uint64_t)INT32_MAX);
        if (cap_blocks < 1) {
            throw std::runtime_error("GenericTransformerModel: effective KV memory budget (" +
                                     std::to_string(rem / (1024 * 1024)) + " MiB) cannot fit even one " +
                                     std::to_string(kKvBlockSize) + "-token KV block; raise --ram-budget / --kv-budget-gb");
        }
        bool all_gpu_g4_kv = false;
#ifdef WARPGRID_VULKAN
        all_gpu_g4_kv = (vk_ && vk_->resident_gemma4_layers() == cfg.num_layers);
#endif
        if (all_gpu_g4_kv) {
            kv_private_budget_bytes_ = blk_sz;
        } else if (cap_blocks < blocks_per_slot) {
            const int clamped_seq = (int)std::min<int64_t>((int64_t)max_seq_len, cap_blocks * kKvBlockSize);
            if (!quiet) {
                fprintf(stderr, "[generic] clamping max_seq_len %d -> %d to stay strictly within %.2f GB KV budget\n",
                        max_seq_len, clamped_seq, (double)rem / 1e9);
            }
            max_seq_len = clamped_seq;
        }
        // Align private KV page granularity to kKvBlockSize when the budget is tight so a 256-token
        // private page never exceeds an advertised 64-token-aligned KV budget.
        if (kv_page_tokens > kKvBlockSize) {
            const uint64_t pages_for_seq = (uint64_t)((max_seq_len + kv_page_tokens - 1) / kv_page_tokens);
            const uint64_t min_page_bytes = page_bytes() + (sink_tokens_ > 0 ? sink_bytes() : 0);
            if (rem < min_page_bytes || rem < pages_for_seq * page_bytes() + (sink_tokens_ > 0 ? sink_bytes() : 0)) {
                kv_page_tokens = kKvBlockSize;
            }
        }
        num_kv_blocks = all_gpu_g4_kv ? (int)full_blocks : (int)std::min(full_blocks, cap_blocks);
        num_snapshots = (swa_ring_mode_ || all_gpu_g4_kv) ? 0 : num_kv_blocks;
        pool_blocks_.clear();
        pool_blocks_.resize((size_t)num_kv_blocks);
        pool_sinks_.clear();
        pool_sinks_.resize(sink_tokens_ > 0 ? (size_t)num_kv_blocks : 0);
        if (num_kv_blocks < full_blocks && !quiet) {
            fprintf(stderr, "[generic] KV block pool capped at %d blocks (%.2f GB) < %d slots x %d ctx; "
                            "raise kv_pool_max_bytes for full concurrency at max context\n",
                    num_kv_blocks, (double)num_kv_blocks * (double)block_bytes() / 1e9, max_slots, max_seq_len);
        }

        const auto& topo = hw::host_cpu_topology();
        const int phys_cores = topo.physical_cores();
        const int eff_prefill = (n_threads > 0) ? n_threads : std::max(1, topo.recommended_compute_threads());
        const bool pool_pin = cpu_pin && (phys_cores <= 0 || eff_prefill <= phys_cores);
        pool_.resize(n_threads, pool_pin);
        {
            int eff_dec = pool_.size();
            if (decode_threads > 0) {
                eff_dec = decode_threads;
            } else if (n_threads <= 0 && gguf.file_size() <= (2500ull << 20)) {
                const int phys_p = topo.physical_p_cores;
                const int phys_all = std::max(1, topo.physical_p_cores + topo.physical_e_cores);
                const int target_dec = (phys_p >= 4) ? std::min(8, phys_p) : std::min(8, std::max(4, phys_all));
                eff_dec = std::clamp(target_dec, 1, pool_.size());
            }
            const bool dec_pin = cpu_pin && (phys_cores <= 0 || eff_dec <= phys_cores);
            use_decode_pool_ = (eff_dec != pool_.size()) || (dec_pin != pool_.pinned());
            if (use_decode_pool_) {
                decode_pool_.resize(eff_dec, dec_pin);
            } else {
                decode_pool_.resize(1, false);
            }
        }
        slot_history_.assign((size_t)max_slots, {});
        draft_pos_.assign((size_t)max_slots, 0);
        ngram_gate_.assign((size_t)max_slots, NgramGateState{});

        pp_comm.reset();
        pp_layer_start = 0;
        pp_layer_end = cfg.num_layers - 1;
        pp_slot_history_.clear();
        pp_slot_needs_replay_.clear();
        pp_bytes_per_layer_ = pp_estimate_bytes_per_layer_unlocked();
        if (pp_cfg.enabled()) {
            if (!draft_model_path.empty() || spec_ngram || draft_k > 0) {
                throw std::runtime_error("PP mode does not yet support speculative decoding (--draft-model / --spec-ngram / --draft-k)");
            }
            if (cfg.ple_dim > 0) {
                throw std::runtime_error("PP mode does not yet support Gemma-4 per-layer embeddings (PLE)");
            }
            num_snapshots = 0;
            if (!pp_cfg.auto_layers) {
                if (pp_cfg.layer_start < 0 || pp_cfg.layer_end < pp_cfg.layer_start || pp_cfg.layer_end >= cfg.num_layers) {
                    throw std::runtime_error("Invalid --pp-layers range for GenericTransformerModel");
                }
                if (pp_cfg.role == PpRole::Head && pp_cfg.layer_start != 0) {
                    throw std::runtime_error("PP head stage must start at layer 0");
                }
                if (pp_cfg.role == PpRole::Tail && pp_cfg.layer_end != cfg.num_layers - 1) {
                    throw std::runtime_error("PP tail stage must end at last layer");
                }
            }
            uint64_t q_used = 0, q_total = 0;
            pp_query_mem_unlocked(q_used, q_total);
            if (pp_cfg.total_mem_bytes == 0u) pp_cfg.total_mem_bytes = q_total;
            if (pp_cfg.free_mem_bytes == 0u) {
                pp_cfg.free_mem_bytes = (q_total > q_used) ? (q_total - q_used) : q_total;
            }
            if (pp_cfg.tp_size == 0u) pp_cfg.tp_size = static_cast<uint32_t>(std::max(1, tp_size));
            pp_comm = std::make_unique<PpComm>(pp_cfg);
            PpHandshakeInfo hs{};
            hs.stage_rank = (pp_cfg.role == PpRole::Head) ? 0u : ((pp_cfg.role == PpRole::Worker) ? 1u : 2u);
            hs.world_size = (pp_cfg.role == PpRole::Worker) ? 3u : 2u;
            hs.model_digest_u64 = compute_pp_model_digest(
                cfg.arch, cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size,
                cfg.num_layers, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
            hs.hidden_dim = (uint32_t)cfg.hidden_size;
            hs.num_streams = 1u;
            hs.layer_start = pp_cfg.auto_layers ? 0 : pp_cfg.layer_start;
            hs.layer_end = pp_cfg.auto_layers ? -1 : pp_cfg.layer_end;
            hs.num_hidden_layers = cfg.num_layers;
            hs.vocab_size = (uint32_t)cfg.vocab_size;
            hs.free_mem_bytes = pp_cfg.free_mem_bytes;
            hs.bw_gbps = pp_cfg.bw_gbps;
            hs.flags = pp_encode_handshake_flags(
                pp_detect_local_backend(), pp_cfg.auto_layers, pp_cfg.tp_size, pp_cfg.total_mem_bytes);
            if (pp_cfg.role == PpRole::Head) {
                pp_comm->connect_downstream(hs);
            } else if (pp_cfg.role == PpRole::Worker) {
                const int bound = pp_comm->bind_listener();
                if (pp_bound_port_out) pp_bound_port_out->store(bound, std::memory_order_release);
                pp_comm->connect_downstream(hs);
                pp_comm->accept_upstream(hs);
            } else if (pp_cfg.role == PpRole::Tail) {
                const int bound = pp_comm->bind_listener();
                if (pp_bound_port_out) pp_bound_port_out->store(bound, std::memory_order_release);
                pp_comm->accept_upstream(hs);
            }
            auto apply_range = [&](int ls, int le, uint64_t& mem_used, uint64_t& mem_total) -> bool {
                return pp_apply_layer_range_unlocked(ls, le, pp_cfg.role == PpRole::Tail, mem_used, mem_total);
            };
            if (pp_comm->has_standby_stage()) {
                PpAssignLayersHeader assigned{};
                bool ok = false;
                if (pp_cfg.role == PpRole::Head) {
                    ok = pp_comm->negotiate_auto_layer_assignment(pp_bytes_per_layer_, assigned, apply_range);
                } else {
                    ok = pp_comm->wait_and_apply_layer_assignment(assigned, apply_range);
                }
                if (!ok) {
                    throw std::runtime_error("PP auto layer assignment failed");
                }
                pp_cfg.layer_start = assigned.layer_start;
                pp_cfg.layer_end = assigned.layer_end;
            } else {
                uint64_t mu = 0, mt = 0;
                if (!apply_range(pp_cfg.layer_start, pp_cfg.layer_end, mu, mt)) {
                    throw std::runtime_error("Invalid --pp-layers range for GenericTransformerModel");
                }
                if (mt > 0u) pp_comm->set_local_gpu_mem(mu, mt);
                if (!pp_comm->sync_ready_barrier()) {
                    throw std::runtime_error("PP post-load readiness barrier failed");
                }
            }
            pp_slot_history_.assign((size_t)max_slots, {});
            pp_slot_needs_replay_.assign((size_t)max_slots, false);
        }

        // Persistent NVMe prefix cache (optional --ssd-cache)
        model_sha256_ = compute_model_sha256();
        if (!ssd_cache_dir.empty() && !swa_ring_mode_) {
            uint64_t fp64 = 0;
            for (int i = 0; i < 8; ++i) fp64 = (fp64 << 8) | (uint64_t)model_sha256_[(size_t)i];
            ssd_store_.init(ssd_cache_dir, fp64, ssd_cache_gb);
            if (ssd_store_.enabled() && !quiet) {
                fprintf(stderr, "[generic-ssd] Persistent NVMe prefix cache ON: dir=%s quota=%.1f GB fp=%016llx\n",
                        ssd_cache_dir.c_str(), ssd_cache_gb, (unsigned long long)ssd_store_.model_fingerprint());
            }
        } else {
            if (!ssd_cache_dir.empty() && swa_ring_mode_ && !quiet) {
                fprintf(stderr, "[generic-ssd] Skipping SSD prefix cache in SWA ring mode to preserve sliding-window ring coherence\n");
            }
            ssd_store_ = SsdPrefixCacheStore{};
        }
        load_time_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
        if (!quiet) {
            fprintf(stderr, "[generic] cpu topology: %s | pool=%d threads%s (pin=%s)\n",
                    hw::host_cpu_topology().summary().c_str(), pool_.size(),
                    use_decode_pool_ ? (" (decode=" + std::to_string(decode_pool_.size()) + ")").c_str() : "",
                    pool_.pinned() ? "on" : "off");
            fprintf(stderr,
                    "[generic] %s (%s, arch=%s): D=%d L=%d heads=%d/%d hd=%d ffn=%d vocab=%d rope=%s theta=%.0f%s%s%s%s%s%s\n",
                    cfg.name.c_str(), model_family_name(cfg.family), cfg.arch.c_str(), cfg.hidden_size, cfg.num_layers,
                    cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.intermediate_size, cfg.vocab_size,
                    cfg.rope_neox ? "neox" : "norm", cfg.rope_theta, cfg.qkv_bias ? " +qkv_bias" : "",
                    cfg.qk_norm ? " +qk_norm" : "", cfg.tied_embeddings ? " +tied_head" : "",
                    cfg.no_rope_layer_step > 0 ? (" +nope/" + std::to_string(cfg.no_rope_layer_step)).c_str() : "",
                    cfg.expert_count > 0 ? (" +moe(" + std::to_string(cfg.expert_used_count) + "/" +
                                            std::to_string(cfg.expert_count) + ")").c_str()
                                         : "",
                    cfg.is_mla ? (" +mla(kv_r=" + std::to_string(cfg.kv_lora_rank) + ",q_r=" +
                                  std::to_string(cfg.q_lora_rank) + ",v=" + std::to_string(cfg.v_head_dim) + ")").c_str()
                               : "");
            fprintf(stderr, "[generic] weights %s (%.2f GB mmap), KV %s %.1f KB/token (%.2f GB at %d ctx/slot), %d slots, %d threads\n",
                    weight_types_summary().c_str(), (double)gguf.file_size() / 1e9, kv_cache_type_name(kv_type),
                    kv_bytes_per_token() / 1024.0, kv_bytes_per_token() * (double)max_seq_len / 1e9, max_seq_len,
                    max_slots, pool_.size());
            fprintf(stderr, "[generic] matmul: %s; prefix cache: %d shared KV blocks of %d tokens%s%s\n",
                    q8_activations ? (std::string("INT8-activation GEMM (") + gguf::q8_isa_name(gguf::q8_active_isa()) +
                                      ", 4-token tiles)").c_str()
                                   : "fp32 vec_dot",
                    num_kv_blocks, kKvBlockSize,
                    cfg.sliding_window_size > 0 ? (", sliding window " + std::to_string(cfg.sliding_window_size)).c_str() : "",
                    draft_k > 0 ? (draft_model_ ? (", spec: draft-gguf k=" + std::to_string(draft_k))
                                                : (", spec: ngram-pld k=" + std::to_string(draft_k))).c_str()
                                : "");
        }
    }

    size_t kv_bytes_per_token() const {
        return total_tok_bytes_;
    }
    size_t kv_bytes_allocated() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& s : slots_) {
            for (const auto& p : s.pages) if (p) n += page_bytes();
            if (s.sink) n += sink_bytes();
        }
        for (const auto& b : pool_blocks_) if (b) n += block_bytes();
        for (const auto& b : pool_sinks_) if (b) n += sink_bytes();
        return n;
    }
    int kv_sink_tokens() const { return sink_tokens_; }
    bool slot_uses_block_table(int slot_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return slot_id >= 0 && slot_id < (int)slots_.size() && slots_[(size_t)slot_id].external;
    }

    // Private-page slots drop their pages. A slot mapped onto the shared pool keeps its block table: the
    // blocks belong to the server (some may be cached prefixes other slots read), and the next prefill
    // simply overwrites the slot's private blocks from position 0.
    int dspark_swa_window() const { return 0; }

    void reset_cache(int slot_id = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        reset_cache_unlocked(slot_id);
        if (slot_id >= 0 && slot_id < (int)pp_slot_history_.size()) pp_slot_history_[(size_t)slot_id].clear();
        if (slot_id >= 0 && slot_id < (int)pp_slot_needs_replay_.size()) pp_slot_needs_replay_[(size_t)slot_id] = false;
        if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
            if (!pp_comm->send_reset_slot(slot_id, ++pp_req_seq) && pp_cfg.local_fallback) {
                pp_comm->mark_failed_over();
                pp_layer_start = 0;
                pp_layer_end = cfg.num_layers - 1;
                pp_cfg.layer_start = 0;
                pp_cfg.layer_end = cfg.num_layers - 1;
                for (int s = 0; s < (int)pp_slot_history_.size(); ++s) {
                    if (s != slot_id && !pp_slot_history_[(size_t)s].empty()) pp_slot_needs_replay_[(size_t)s] = true;
                }
            }
        }
    }

    // OpenAIServer: map slot `slot_id`'s logical blocks [0, n) onto physical pool blocks. Blocks shared with
    // other slots (published prefixes) must already hold their KV; they are only read.
    void set_slot_block_table(int slot_id, const int32_t* blocks, int n) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= (int)slots_.size() || n < 0 || (n > 0 && !blocks)) {
            throw std::runtime_error("GenericTransformerModel: bad set_slot_block_table arguments");
        }
        const int max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
        if (n > max_blocks_per_seq) {
            throw std::runtime_error("GenericTransformerModel: block table of " + std::to_string(n) +
                                     " blocks exceeds max_seq_len (" + std::to_string(max_blocks_per_seq) + " blocks)");
        }
        SlotKv& s = slots_[(size_t)slot_id];
        if (n == 0) { // empty table: no pointer arithmetic on a possibly null `blocks`
            if (slot_id == 0) {
                vk_gpu_kv_len_ = 0;
                vk_gpu_kv_synced_len_ = 0;
                vk_gpu_kv_blocks_.clear();
            }
            s.pages.clear();
            s.sink.reset();
            s.external = true;
            s.table.clear();
            return;
        }
        for (int i = 0; i < n; ++i) {
            if (blocks[i] < 0 || blocks[i] >= num_kv_blocks) {
                throw std::runtime_error("GenericTransformerModel: KV block id " + std::to_string(blocks[i]) +
                                         " outside the pool of " + std::to_string(num_kv_blocks));
            }
        }
        // Two logical blocks of one sequence on the same physical block would overwrite each other's KV.
        std::vector<int32_t> sorted(blocks, blocks + n);
        std::sort(sorted.begin(), sorted.end());
        const auto dup = std::adjacent_find(sorted.begin(), sorted.end());
        if (dup != sorted.end()) {
            throw std::runtime_error("GenericTransformerModel: KV block id " + std::to_string(*dup) +
                                     " appears twice in slot " + std::to_string(slot_id) + "'s block table");
        }
        if (slot_id == 0 && vk_gpu_kv_len_ > 0) {
            const int active_blocks = (vk_gpu_kv_len_ + kKvBlockSize - 1) / kKvBlockSize;
            bool prefix_same = ((int)vk_gpu_kv_blocks_.size() >= active_blocks && n >= active_blocks);
            for (int i = 0; prefix_same && i < active_blocks; ++i) {
                if (vk_gpu_kv_blocks_[(size_t)i] != blocks[i]) prefix_same = false;
            }
            if (!prefix_same) {
                vk_gpu_kv_len_ = 0;
                vk_gpu_kv_synced_len_ = 0;
                vk_gpu_kv_blocks_.clear();
            }
        }
        const bool extending_same_seq = s.external && !s.table.empty() && n >= (int)s.table.size() &&
                                      std::equal(s.table.begin(), s.table.end(), blocks);
        s.pages.clear();
        s.sink.reset();
        if (!extending_same_seq) s.swa_ring.reset();
        s.external = true;
        s.table.assign(blocks, blocks + n);
    }
    void save_boundary_snapshot(int /*slot_id*/, int /*snap_id*/) {}
    bool restore_boundary_snapshot(int /*slot_id*/, int /*snap_id*/) {
        std::lock_guard<std::mutex> lk(mu_);
#ifdef WARPGRID_VULKAN
        if (vk_ && vk_->resident_gemma4_active()) return false;
#endif
        if (swa_ring_mode_ && swa_ring_bytes_ > 0) return false;
        return true;
    }

    // Copy of the first n_tokens cached positions of a slot (F16 sink rows + the KV pages that hold them).
    struct KvPrefixSnapshot {
        int n_tokens = 0;
        std::vector<uint8_t> sink;
        std::vector<std::vector<uint8_t>> pages;
        std::vector<uint8_t> swa_ring;
    };
    KvPrefixSnapshot snapshot_prefix(int slot_id, int n_tokens) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= (int)slots_.size()) throw std::runtime_error("GenericTransformerModel: bad slot id");
        const SlotKv& s = slots_[(size_t)slot_id];
        if (s.external) throw std::runtime_error("GenericTransformerModel: snapshot_prefix on a slot mapped to the shared block pool");
        const size_t n_pages = n_tokens > 0 ? (size_t)((n_tokens - 1) / kv_page_tokens) + 1 : 0;
        if (n_tokens < 0 || s.pages.size() < n_pages || (n_tokens > 0 && sink_tokens_ > 0 && !s.sink)) {
            throw std::runtime_error("GenericTransformerModel: snapshot_prefix past the cached positions");
        }
        KvPrefixSnapshot snap;
        snap.n_tokens = n_tokens;
        if (n_tokens > 0 && s.sink) snap.sink.assign(s.sink.get(), s.sink.get() + sink_bytes());
        if (n_tokens > 0 && swa_ring_mode_ && s.swa_ring && swa_ring_bytes_ > 0) {
            snap.swa_ring.assign(s.swa_ring.get(), s.swa_ring.get() + swa_ring_bytes_);
        }
        snap.pages.resize(n_pages);
        for (size_t i = 0; i < n_pages; ++i) {
            if (!s.pages[i]) throw std::runtime_error("GenericTransformerModel: snapshot_prefix over an unallocated page");
            snap.pages[i].assign(s.pages[i].get(), s.pages[i].get() + page_bytes());
        }
        return snap;
    }
    // Replace the slot's cache with a snapshot (the slot becomes a private-page slot again); decoding
    // continues at position snap.n_tokens.
    void restore_prefix(int slot_id, const KvPrefixSnapshot& snap) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= (int)slots_.size()) throw std::runtime_error("GenericTransformerModel: bad slot id");
        if ((!snap.sink.empty() && snap.sink.size() != sink_bytes()) ||
            (!snap.swa_ring.empty() && snap.swa_ring.size() != swa_ring_bytes_) ||
            std::any_of(snap.pages.begin(), snap.pages.end(), [&](const std::vector<uint8_t>& p) { return p.size() != page_bytes(); })) {
            throw std::runtime_error("GenericTransformerModel: snapshot layout does not match this model's KV cache");
        }
        SlotKv& s = slots_[(size_t)slot_id];
        s.external = false;
        s.table.clear();
        reset_cache_unlocked(slot_id);
        if (!snap.sink.empty()) {
            s.sink.reset(new uint8_t[sink_bytes()]);
            std::memcpy(s.sink.get(), snap.sink.data(), sink_bytes());
        }
        if (!snap.swa_ring.empty()) {
            s.swa_ring.reset(new uint8_t[swa_ring_bytes_]);
            std::memcpy(s.swa_ring.get(), snap.swa_ring.data(), swa_ring_bytes_);
        }
        s.pages.resize(snap.pages.size());
        for (size_t i = 0; i < snap.pages.size(); ++i) {
            s.pages[i].reset(new uint8_t[page_bytes()]);
            std::memcpy(s.pages[i].get(), snap.pages[i].data(), page_bytes());
        }
    }

    // Test / debug access to one cached K (kv=0) or V (kv=1) row, through the same store/dequant path as forward.
    void write_kv_row(int slot_id, int layer, int kv, int pos, int head, const float* src) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= (int)slots_.size() || pos < 0 || pos >= max_seq_len) {
            throw std::runtime_error("GenericTransformerModel: write_kv_row out of range");
        }
        ensure_pages(slot_id, pos);
        store_kv_row(src, kv_row(slot_id, layer, kv, pos, head), kv, pos, layer);
    }
    void read_kv_row(int slot_id, int layer, int kv, int pos, int head, float* dst) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= (int)slots_.size() || pos < 0 || !kv_row_present(slot_id, pos)) {
            throw std::runtime_error("GenericTransformerModel: read_kv_row out of range");
        }
        dequant_kv_row(kv_row(slot_id, layer, kv, pos, head), dst, kv, pos, layer);
    }

    bool supports_tail_sampling() const {
        return pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over();
    }

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        return forward_and_greedy_unlocked(h_tokens, T, start_pos, slot_id);
    }

    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        forward_logits_unlocked(h_tokens, T, start_pos, h_logits, slot_id);
    }

    int32_t forward_and_sample(const int32_t* h_tokens, int T, int start_pos,
                               float temp, float top_p, int top_k, float min_p,
                               std::mt19937& rng, int slot_id = 0) {
        PpSamplingParams sp{};
        sp.temp = temp;
        sp.top_p = top_p;
        sp.min_p = min_p;
        sp.top_k = top_k;
        sp.seed = draw_pp_step_seed(rng);
        return forward_and_sample_with_params(h_tokens, T, start_pos, sp, slot_id);
    }

    int32_t forward_and_sample_with_params(const int32_t* h_tokens, int T, int start_pos,
                                           const PpSamplingParams& sp, int slot_id = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        return forward_and_sample_with_params_unlocked(h_tokens, T, start_pos, sp, slot_id);
    }

    // All-position logits [T, vocab] (used by tests / perplexity tooling).
    void forward_all_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (pp_comm && pp_cfg.role == PpRole::Head) {
            pp_replay_slot_if_needed_unlocked(slot_id, start_pos);
        }
        if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
            pp_record_slot_tokens_unlocked(slot_id, start_pos, h_tokens, T);
            h_logits.resize((size_t)T * (size_t)cfg.vocab_size);
            int off = 0;
            while (off < T) {
                const int n = std::min(max_batch_tokens, T - off);
                std::vector<int32_t> slots((size_t)n, slot_id), pos((size_t)n);
                for (int t = 0; t < n; ++t) pos[(size_t)t] = start_pos + off + t;
                forward_core_range(h_tokens + off, nullptr, slots.data(), pos.data(), n, nullptr, 0,
                                   pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
                PpLogitsReturnHeader lh{};
                std::vector<float> chunk_logits;
                const uint32_t flags = kPpActFlagWantLogits | kPpActFlagAllLogits;
                bool ok = pp_comm->send_activations(++pp_req_seq, slot_id, start_pos + off, n, flags, pp_act_buf_.data()) &&
                          pp_comm->recv_logits_return(lh, chunk_logits) &&
                          lh.num_rows == n && lh.vocab_size == (uint32_t)cfg.vocab_size &&
                          chunk_logits.size() == (size_t)n * (size_t)cfg.vocab_size;
                if (!ok) {
                    throw std::runtime_error("PP downstream all-logits handoff failed");
                }
                std::memcpy(h_logits.data() + (size_t)off * (size_t)cfg.vocab_size,
                            chunk_logits.data(), chunk_logits.size() * sizeof(float));
                off += n;
            }
            return;
        }
        const int step = (swa_ring_mode_ && swa_ring_cap_ > cfg.sliding_window_size)
                             ? std::max(1, swa_ring_cap_ - cfg.sliding_window_size)
                             : std::max(1, T);
        h_logits.resize((size_t)T * cfg.vocab_size);
        for (int off = 0; off < T; off += step) {
            const int n = std::min(step, T - off);
            std::vector<int32_t> slots((size_t)n, slot_id), pos((size_t)n);
            std::vector<int> rows((size_t)n);
            for (int t = 0; t < n; ++t) { pos[(size_t)t] = start_pos + off + t; rows[(size_t)t] = t; }
            forward_core(h_tokens + off, slots.data(), pos.data(), n, rows.data(), n);
            std::memcpy(h_logits.data() + (size_t)off * cfg.vocab_size, logits_.data(),
                        (size_t)n * cfg.vocab_size * sizeof(float));
        }
    }

    void forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int32_t* h_out_tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        forward_batch_decode_greedy_unlocked(h_tokens, h_slots, h_positions, B, h_out_tokens);
    }

    virtual void forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                             int B, std::vector<float>& h_logits_flat) {
        std::lock_guard<std::mutex> lk(mu_);
        forward_batch_decode_logits_unlocked(h_tokens, h_slots, h_positions, B, h_logits_flat);
    }

    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr) {
        if (B <= 0) return;
        bool has_extra_bias = false;
        for (int b = 0; b < B; ++b) {
            if (think_trackers && think_trackers[b] && think_trackers[b]->end_message_bias() > 0.0f) {
                has_extra_bias = true;
                break;
            }
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                has_extra_bias = true;
                break;
            }
        }
        if (!has_extra_bias) {
            std::lock_guard<std::mutex> lk(mu_);
            if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
                forward_batch_decode_sampled_pp_unlocked(
                    h_tokens, h_slots, h_positions, B, temps, top_ps, rngs,
                    h_out_tokens, top_ks, min_ps);
                return;
            }
        }
        std::vector<float> logits_flat;
        this->forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, logits_flat);
        std::vector<std::pair<int32_t, float>> dry_pens;
        for (int b = 0; b < B; ++b) {
            const float* row = logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size;
            const uint64_t step_seed = (rngs && rngs[b]) ? draw_pp_step_seed(*rngs[b]) : 0ull;
            std::mt19937 step_rng(static_cast<uint32_t>(step_seed ^ (step_seed >> 32)));
            float tb = 0.0f;
            int32_t btok = -1;
            if (think_trackers && think_trackers[b]) {
                tb = think_trackers[b]->end_message_bias();
                if (tb > 0.0f) btok = think_trackers[b]->end_message_id;
            }
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                dry_trackers[b]->compute_penalties(nullptr, 0, dry_pens);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            const float temp = temps ? temps[b] : 0.0f;
            const float top_p = top_ps ? top_ps[b] : 1.0f;
            const int top_k = top_ks ? top_ks[b] : 0;
            const float min_p = min_ps ? min_ps[b] : 0.0f;
            h_out_tokens[b] = sample_token(
                row, cfg.vocab_size, temp, top_p, step_rng,
                cfg.final_logit_softcapping, btok, tb, top_k, min_p, dp);
        }
    }

    void run_pp_worker_loop(std::atomic<bool>* stop_flag = nullptr) {
        if (!pp_comm || (pp_cfg.role != PpRole::Worker && pp_cfg.role != PpRole::Tail)) return;
        if (!quiet) {
            fprintf(stderr, "[warpgrid-pp] GenericModel %s ready on layers %d-%d\n",
                    pp_role_name(pp_cfg.role), pp_layer_start, pp_layer_end);
        }
        auto handle_downstream_failure = [&](uint64_t failed_req_seq) -> bool {
            PpDownstreamFailedHeader df{};
            if (pp_comm->consume_downstream_failed(df)) {
                return pp_comm->send_downstream_failed(df.req_seq, df.failed_stage_rank, df.surviving_stages);
            }
            pp_comm->close_downstream_on_failure();
            const uint32_t dead_rank = pp_comm->downstream_stage_rank();
            return pp_comm->send_downstream_failed(failed_req_seq, dead_rank, dead_rank);
        };
        const int poll_tmo = stop_flag ? 100 : -1;
        for (;;) {
            if (stop_flag && stop_flag->load(std::memory_order_acquire)) {
                pp_comm->close_all();
                break;
            }
            PpMsgType mt{};
            PpActivationHeader ah{};
            std::vector<uint16_t> act;
            PpResetSlotMsg rst{};
            PpRollbackSlotMsg rb{};
            PpHeartbeatMsg hb{};
            PpBatchActivationMsg batch{};
            PpSamplingParams sp{};
            std::vector<PpAssignLayersHeader> assign_chain;
            if (!pp_comm->recv_next_upstream_message(mt, &ah, &act, &rst, &rb, &hb, &batch, poll_tmo, &sp, &assign_chain)) {
                if (stop_flag && !stop_flag->load(std::memory_order_acquire)) continue;
                break;
            }
            if (mt == PpMsgType::PP_MSG_SHUTDOWN) {
                if (pp_cfg.role == PpRole::Worker) (void)pp_comm->send_shutdown();
                break;
            }
            if (mt == PpMsgType::PP_MSG_ASSIGN_LAYERS) {
                PpAssignLayersHeader assigned{};
                const bool ok = pp_comm->apply_rebalance_assignment(
                    assign_chain, assigned,
                    [&](int ls, int le, bool promoted_to_tail, uint64_t& mu_b, uint64_t& mt_b) -> bool {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (promoted_to_tail) pp_cfg.role = PpRole::Tail;
                        pp_cfg.layer_start = ls;
                        pp_cfg.layer_end = le;
                        if (!pp_apply_layer_range_unlocked(ls, le, pp_cfg.role == PpRole::Tail, mu_b, mt_b)) {
                            return false;
                        }
                        for (int s = 0; s < max_slots; ++s) {
                            reset_cache_unlocked(s);
                        }
                        return true;
                    });
                if (!ok) break;
                if (!quiet) {
                    fprintf(stderr, "[warpgrid-pp] GenericModel rebalanced to %s on layers %d-%d\n",
                            pp_role_name(pp_cfg.role), pp_layer_start, pp_layer_end);
                }
                continue;
            }
            if (mt == PpMsgType::PP_MSG_HEARTBEAT) {
                (void)pp_comm->send_heartbeat_ack(hb.seq);
                continue;
            }
            if (mt == PpMsgType::PP_MSG_RESET_SLOT) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    reset_cache_unlocked(rst.slot_id);
                }
                if (pp_cfg.role == PpRole::Worker) (void)pp_comm->send_reset_slot(rst.slot_id, rst.req_seq);
                continue;
            }
            if (mt == PpMsgType::PP_MSG_ROLLBACK_SLOT) {
                if (pp_cfg.role == PpRole::Worker) {
                    (void)pp_comm->send_rollback_slot(rb.slot_id, rb.new_pos, rb.req_seq);
                }
                continue;
            }
            if (mt == PpMsgType::PP_MSG_ACTIVATIONS) {
                const bool is_tail = (pp_cfg.role == PpRole::Tail);
                const bool want_logits = (ah.flags & kPpActFlagWantLogits) != 0u;
                const bool tail_sample = (ah.flags & kPpActFlagTailSample) != 0u;
                const bool all_logits = (ah.flags & kPpActFlagAllLogits) != 0u;
                const int max_T_cap = std::max(max_batch_tokens, std::max(max_slots, 16));
                if (ah.T <= 0 || ah.T > max_T_cap || ah.num_streams != 1u ||
                    ah.hidden_dim != (uint32_t)cfg.hidden_size ||
                    ah.slot_id < 0 || ah.slot_id >= max_slots ||
                    ah.pos < 0 || ah.pos + ah.T > max_seq_len ||
                    act.size() != (size_t)ah.T * (size_t)cfg.hidden_size) {
                    break;
                }
                std::vector<uint16_t> out_act;
                std::vector<float> out_logits;
                std::vector<int32_t> out_toks;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    std::vector<int32_t> slots((size_t)ah.T, ah.slot_id), pos((size_t)ah.T);
                    for (int t = 0; t < ah.T; ++t) pos[(size_t)t] = ah.pos + t;
                    std::vector<int> rows;
                    if (is_tail) {
                        if (all_logits) {
                            rows.resize((size_t)ah.T);
                            for (int t = 0; t < ah.T; ++t) rows[(size_t)t] = t;
                        } else {
                            rows.push_back(ah.T - 1);
                        }
                    }
                    forward_core_range(
                        nullptr, act.data(), slots.data(), pos.data(), ah.T,
                        rows.empty() ? nullptr : rows.data(), (int)rows.size(),
                        pp_layer_start, pp_layer_end, false, is_tail, is_tail ? nullptr : &out_act);
                    if (is_tail) {
                        const int n_rows = all_logits ? ah.T : 1;
                        if (want_logits) {
                            out_logits.assign(logits_.begin(), logits_.begin() + (size_t)n_rows * (size_t)cfg.vocab_size);
                        } else if (tail_sample) {
                            out_toks.push_back(pp_sample_token(logits_.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping));
                        } else {
                            out_toks.resize((size_t)n_rows);
                            for (int r = 0; r < n_rows; ++r) {
                                out_toks[(size_t)r] = argmax_row(logits_.data() + (size_t)r * (size_t)cfg.vocab_size);
                            }
                        }
                    }
                }
                if (is_tail) {
                    const int n_rows = all_logits ? ah.T : 1;
                    if (want_logits) {
                        if (!pp_comm->send_logits_return(ah.req_seq, ah.slot_id, n_rows, (uint32_t)cfg.vocab_size, out_logits.data())) break;
                    } else if (tail_sample) {
                        if (!pp_comm->send_token_return(ah.req_seq, ah.slot_id, out_toks[0], ah.T)) break;
                    } else {
                        if (!pp_comm->send_token_return(ah.req_seq, ah.slot_id, out_toks[0], ah.T,
                                                        n_rows > 1 ? out_toks.data() : nullptr, n_rows)) break;
                    }
                } else {
                    if (!pp_comm->send_activations(ah.req_seq, ah.slot_id, ah.pos, ah.T, ah.flags, out_act.data(),
                                                   tail_sample ? &sp : nullptr)) {
                        if (!handle_downstream_failure(ah.req_seq)) break;
                        continue;
                    }
                    if (want_logits) {
                        PpLogitsReturnHeader lh{};
                        std::vector<float> h_logits;
                        if (!pp_comm->recv_logits_return(lh, h_logits)) {
                            if (!handle_downstream_failure(ah.req_seq)) break;
                            continue;
                        }
                        if (!pp_comm->send_logits_return(lh.req_seq, lh.slot_id, lh.num_rows, lh.vocab_size, h_logits.data())) break;
                    } else {
                        PpTokenReturnMsg tr{};
                        std::vector<int32_t> extra;
                        if (!pp_comm->recv_token_return(tr, &extra)) {
                            if (!handle_downstream_failure(ah.req_seq)) break;
                            continue;
                        }
                        if (!pp_comm->send_token_return(tr.req_seq, tr.slot_id, tr.token_id, tr.accepted_len,
                                                        extra.empty() ? nullptr : extra.data(), tr.num_tokens)) break;
                    }
                }
            } else if (mt == PpMsgType::PP_MSG_BATCH_ACTIVATIONS) {
                const bool is_tail = (pp_cfg.role == PpRole::Tail);
                const bool want_logits = (batch.hdr.flags & kPpActFlagWantLogits) != 0u;
                const bool tail_sample = (batch.hdr.flags & kPpActFlagTailSample) != 0u;
                const int B = batch.hdr.batch_size;
                bool valid = (B >= 1 && B <= max_slots && B <= kPpMaxBatchSize &&
                              batch.hdr.num_streams == 1u &&
                              batch.hdr.hidden_dim == (uint32_t)cfg.hidden_size &&
                              (int)batch.slot_ids.size() == B &&
                              (int)batch.positions.size() == B &&
                              (!tail_sample || (int)batch.sample_params.size() == B) &&
                              batch.data.size() == (size_t)B * (size_t)cfg.hidden_size);
                for (int b = 0; valid && b < B; ++b) {
                    if (batch.slot_ids[(size_t)b] < 0 || batch.slot_ids[(size_t)b] >= max_slots ||
                        batch.positions[(size_t)b] < 0 || batch.positions[(size_t)b] >= max_seq_len) {
                        valid = false;
                    }
                }
                if (!valid) break;
                std::vector<uint16_t> out_act;
                std::vector<float> out_logits;
                std::vector<int32_t> out_toks;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    std::vector<int> rows;
                    if (is_tail) {
                        rows.resize((size_t)B);
                        for (int b = 0; b < B; ++b) rows[(size_t)b] = b;
                    }
                    forward_core_range(
                        nullptr, batch.data.data(), batch.slot_ids.data(), batch.positions.data(), B,
                        rows.empty() ? nullptr : rows.data(), (int)rows.size(),
                        pp_layer_start, pp_layer_end, false, is_tail, is_tail ? nullptr : &out_act);
                    if (is_tail) {
                        if (want_logits) {
                            out_logits.assign(logits_.begin(), logits_.begin() + (size_t)B * (size_t)cfg.vocab_size);
                        } else if (tail_sample) {
                            out_toks.resize((size_t)B);
                            for (int b = 0; b < B; ++b) {
                                out_toks[(size_t)b] = pp_sample_token(
                                    logits_.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size,
                                    batch.sample_params[(size_t)b], cfg.final_logit_softcapping);
                            }
                        } else {
                            out_toks.resize((size_t)B);
                            for (int b = 0; b < B; ++b) {
                                out_toks[(size_t)b] = argmax_row(logits_.data() + (size_t)b * (size_t)cfg.vocab_size);
                            }
                        }
                    }
                }
                if (is_tail) {
                    if (want_logits) {
                        if (!pp_comm->send_batch_logits_return(batch.hdr.req_seq, B, (uint32_t)cfg.vocab_size, out_logits.data())) break;
                    } else {
                        if (!pp_comm->send_batch_token_return(batch.hdr.req_seq, B, out_toks.data())) break;
                    }
                } else {
                    if (!pp_comm->send_batch_activations(batch.hdr.req_seq, B, batch.slot_ids.data(),
                                                         batch.positions.data(), batch.hdr.flags, out_act.data(),
                                                         tail_sample ? batch.sample_params.data() : nullptr)) {
                        if (!handle_downstream_failure(batch.hdr.req_seq)) break;
                        continue;
                    }
                    if (want_logits) {
                        PpBatchLogitsReturnHeader lh{};
                        std::vector<float> h_logits;
                        if (!pp_comm->recv_batch_logits_return(lh, h_logits)) {
                            if (!handle_downstream_failure(batch.hdr.req_seq)) break;
                            continue;
                        }
                        if (!pp_comm->send_batch_logits_return(lh.req_seq, lh.batch_size, lh.vocab_size, h_logits.data())) break;
                    } else {
                        PpBatchTokenReturnHeader th{};
                        std::vector<int32_t> toks;
                        if (!pp_comm->recv_batch_token_return(th, toks)) {
                            if (!handle_downstream_failure(batch.hdr.req_seq)) break;
                            continue;
                        }
                        if (!pp_comm->send_batch_token_return(th.req_seq, th.batch_size, toks.data())) break;
                    }
                }
            }
        }
    }

    // ---- OpenAIServer compatibility hooks (SSD prefix cache + lossless speculative decoding) ----
    void fill_runtime_profile(RuntimeProfile& p) const {
        std::lock_guard<std::mutex> lk(mu_);
        constexpr double kMiB = 1024.0 * 1024.0;
        const double per_tok = (double)kv_bytes_per_token();
        const double bf16_tok = 2.0 * (double)cfg.num_layers * (double)cfg.num_kv_heads * (double)cfg.head_dim * 2.0;
        p.kv_format = kv_cache_type_name(kv_type);
        p.kv_bytes_per_token = per_tok;
        p.kv_compression_ratio = per_tok > 0.0 ? bf16_tok / per_tok : 0.0;
        p.kv_total_mib = (double)num_kv_blocks * (double)(block_bytes() + (sink_tokens_ > 0 ? sink_bytes() : 0)) / kMiB;
        p.weight_format = weight_types_summary();
        p.model_load_s = load_time_s_;
        p.cpu_threads = pool_.size();
        p.cpu_isa = q8_activations ? gguf::q8_isa_name(gguf::q8_active_isa()) : (WG_GGUF_AVX2 ? "AVX2" : "Scalar");
        p.prefix_snapshots = num_snapshots;
        p.ssd_cache_enabled = ssd_store_.enabled();
        p.ssd_cache_dirs = ssd_store_.enabled() ? ssd_store_.num_stripes() : 0;
#ifdef WARPGRID_VULKAN
        if (vk_ && vk_->ready()) {
            p.gpu_name = vk_->device_name();
            p.vram_total_mib = (double)vk_->device_info().device_local_bytes / kMiB;
        } else if (vk_pool_ && vk_pool_->ready()) {
            p.gpu_name = vk_pool_->plan().summary;
            p.vram_total_mib = (double)vk_pool_->total_vram_bytes() / kMiB;
        }
#endif
    }
    const char* backend_name() const {
#ifdef WARPGRID_VULKAN
        if (vk_pool_) return "vulkan-tp";
        if (vk_) return "vulkan";
#endif
        return "cpu";
    }
    int vulkan_tp_gpus() const {
#ifdef WARPGRID_VULKAN
        return vk_pool_ ? static_cast<int>(vk_pool_->num_tp_gpus()) : (vk_ ? 1 : 0);
#else
        return 0;
#endif
    }
    std::string vulkan_tp_plan_summary() const {
#ifdef WARPGRID_VULKAN
        return vk_pool_ ? vk_pool_->plan().summary : vk_tp_plan_summary_;
#else
        return {};
#endif
    }
    // Matrices resident on the Vulkan device (0 without --vulkan).
    int vulkan_offloaded_matrices() const {
        int n = 0;
        for (const auto& v : vk_ids_) n += (v.q >= 0) + (v.k >= 0) + (v.v >= 0) + (v.o >= 0) + (v.gate >= 0) + (v.up >= 0) + (v.down >= 0);
        return n + (vk_out_ >= 0);
    }
    int prefill_pool_size() const { return pool_.size(); }
    int decode_pool_size() const { return use_decode_pool_ ? decode_pool_.size() : pool_.size(); }
    bool decode_pool_pinned() const { return use_decode_pool_ ? decode_pool_.pinned() : pool_.pinned(); }
    bool plugin_ready() const { return plugin_ && plugin_->ready(); }
    int plugin_offloaded_matrices() const {
        int n = 0;
        for (const auto& v : plugin_ids_) n += (v.q >= 0) + (v.k >= 0) + (v.v >= 0) + (v.o >= 0) + (v.gate >= 0) + (v.up >= 0) + (v.down >= 0);
        return n + (plugin_out_ >= 0);
    }
    int ngram_cooldown_remaining(int slot_id = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= (int)ngram_gate_.size()) return 0;
        return ngram_gate_[(size_t)slot_id].cooldown;
    }
    int vulkan_resident_layers() const {
#ifdef WARPGRID_VULKAN
        return vk_ ? vk_->resident_layers() : 0;
#else
        return 0;
#endif
    }
    bool vulkan_zero_copy_uma() const {
#ifdef WARPGRID_VULKAN
        return vk_ && vk_->zero_copy_uma();
#else
        return false;
#endif
    }
    int vulkan_zero_copy_matrices() const {
#ifdef WARPGRID_VULKAN
        return vk_ ? vk_->zero_copy_matrices() : 0;
#else
        return 0;
#endif
    }
    uint64_t vulkan_zero_copy_bytes() const {
#ifdef WARPGRID_VULKAN
        return vk_ ? vk_->zero_copy_bytes() : 0;
#else
        return 0;
#endif
    }
    uint64_t vulkan_allocated_bytes() const {
#ifdef WARPGRID_VULKAN
        return vk_ ? vk_->allocated_bytes() : 0;
#else
        return 0;
#endif
    }
    bool vulkan_resident_has_head() const {
#ifdef WARPGRID_VULKAN
        return vk_ && vk_->resident_has_head();
#else
        return false;
#endif
    }
    bool vulkan_resident_kv_fp16() const {
#ifdef WARPGRID_VULKAN
        return vk_ && vk_->resident_layers() > 0 && vk_->resident_kv_fp16();
#else
        return false;
#endif
    }
    uint64_t vulkan_resident_submits() const {
#ifdef WARPGRID_VULKAN
        return vk_ ? vk_->resident_submits() : 0;
#else
        return 0;
#endif
    }
    const char* vulkan_resident_kv_fmt_name() const {
#ifdef WARPGRID_VULKAN
        return (vk_ && vk_->resident_layers() > 0) ? warpgrid::vulkan::kv_fmt_name(vk_->resident_kv_fmt()) : "none";
#else
        return "none";
#endif
    }
    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return ssd_store_.enabled(); }
    uint64_t ssd_model_fingerprint() const { return ssd_store_.model_fingerprint(); }
    bool supports_ragged_prefill() const { return false; }
    int max_dspark_slots() const { return draft_k > 0 ? max_slots : 0; }
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::GenericGguf, false, !has_draft_model());
    }
    int effective_batch_draft_k(int batch_size, int requested_k, bool any_stochastic = false) const {
        if (draft_k <= 0) return 0;
        return elastic_batch_draft_k(
            elastic_decode_policy(), batch_size, requested_k, any_stochastic, max_batch_tokens);
    }
    bool has_draft_model() const { return draft_model_ != nullptr; }
    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    void set_common_prefix_pages(int) {}

    // Persist published RadixPrefixCache blocks (plus F16 sink rows for INT4 KV) to NVMe SSD.
    bool export_prefix_to_ssd(int /*slot_id*/, const std::vector<int64_t>& tokens,
                              int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ssd_store_.enabled() || num_blocks <= 0 || snap_id < 0 || snap_id >= num_snapshots) return false;
        if ((int)phys_blocks.size() < num_blocks || (int)tokens.size() < num_blocks * kKvBlockSize) return false;
        const size_t blk_b = block_bytes();
        for (int b = 0; b < num_blocks; ++b) {
            int32_t pb = phys_blocks[(size_t)b];
            if (pb < 0 || pb >= num_kv_blocks || !pool_blocks_[(size_t)pb]) return false;
        }
        if (sink_tokens_ > 0) {
            int32_t pb0 = phys_blocks[0];
            if ((size_t)pb0 >= pool_sinks_.size() || !pool_sinks_[(size_t)pb0]) return false;
        }
        SsdKvPayload payload;
        payload.hdr.num_blocks = (uint32_t)num_blocks;
        payload.hdr.num_global_visits = (uint32_t)cfg.num_layers;
        payload.hdr.num_local_visits = (sink_tokens_ > 0) ? 1u : 0u;
        payload.hdr.kv_dim = (uint32_t)(kv_heads_eff_ * kv_dim_eff_);
        payload.hdr.num_kv_heads = (uint32_t)kv_heads_eff_;
        payload.hdr.hidden_size = (uint32_t)cfg.hidden_size;
        payload.hdr.local_cap = (uint32_t)sink_tokens_;
        payload.hdr.flags = ssd_kv_flags();
        payload.tokens.assign(tokens.begin(), tokens.begin() + (size_t)num_blocks * kKvBlockSize);
        payload.global_kv_raw.resize((size_t)num_blocks * blk_b);
        for (int b = 0; b < num_blocks; ++b) {
            std::memcpy(payload.global_kv_raw.data() + (size_t)b * blk_b,
                        pool_blocks_[(size_t)phys_blocks[(size_t)b]].get(), blk_b);
        }
        // Embed full 256-bit SHA-256 model digest ("G256" + 32 bytes) ahead of optional INT4 sink rows so
        // collisions or mid-file weight edits beyond 64 bits are deterministically rejected on reload.
        const size_t sk_b = sink_tokens_ > 0 ? sink_bytes() : 0;
        payload.local_snap_raw.resize(36 + sk_b);
        std::memcpy(payload.local_snap_raw.data(), "G256", 4);
        std::memcpy(payload.local_snap_raw.data() + 4, model_sha256_.data(), 32);
        if (sink_tokens_ > 0) {
            std::memcpy(payload.local_snap_raw.data() + 36, pool_sinks_[(size_t)phys_blocks[0]].get(), sk_b);
        }
        return ssd_store_.save(std::move(payload));
    }

    // Rehydrate the longest matching prefix from NVMe SSD straight into RadixPrefixCache + pool_blocks_.
    bool import_prefix_from_ssd(const std::vector<int64_t>& prompt_tokens,
                                RadixPrefixCache& pcache, PrefixMatch& out_match) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ssd_store_.enabled() || num_snapshots <= 0) return false;
        SsdKvPayload payload;
        if (!ssd_store_.load_longest_match(prompt_tokens, payload)) return false;

        const int num_blocks = (int)payload.hdr.num_blocks;
        const size_t blk_b = block_bytes();
        const size_t sk_b = sink_tokens_ > 0 ? sink_bytes() : 0;
        if (num_blocks <= 0 ||
            payload.hdr.flags != ssd_kv_flags() ||
            payload.hdr.num_global_visits != (uint32_t)cfg.num_layers ||
            payload.hdr.num_local_visits != ((sink_tokens_ > 0) ? 1u : 0u) ||
            payload.hdr.kv_dim != (uint32_t)(kv_heads_eff_ * kv_dim_eff_) ||
            payload.hdr.num_kv_heads != (uint32_t)kv_heads_eff_ ||
            payload.hdr.hidden_size != (uint32_t)cfg.hidden_size ||
            payload.hdr.local_cap != (uint32_t)sink_tokens_ ||
            payload.global_kv_raw.size() != (size_t)num_blocks * blk_b ||
            payload.local_snap_raw.size() != 36 + sk_b ||
            std::memcmp(payload.local_snap_raw.data(), "G256", 4) != 0 ||
            std::memcmp(payload.local_snap_raw.data() + 4, model_sha256_.data(), 32) != 0) {
            return false;
        }
        std::vector<int32_t> blocks;
        blocks.reserve((size_t)num_blocks);
        for (int b = 0; b < num_blocks; ++b) {
            int32_t blk = pcache.alloc_block();
            if (blk < 0) {
                pcache.release_slot_blocks(blocks);
                return false;
            }
            blocks.push_back(blk);
        }
        int32_t sid = pcache.alloc_snapshot();
        if (sid < 0) {
            pcache.release_slot_blocks(blocks);
            return false;
        }
        for (int b = 0; b < num_blocks; ++b) {
            auto& dst = pool_blocks_[(size_t)blocks[(size_t)b]];
            if (!dst) dst.reset(new uint8_t[blk_b]);
            std::memcpy(dst.get(), payload.global_kv_raw.data() + (size_t)b * blk_b, blk_b);
        }
        if (sink_tokens_ > 0) {
            auto& dst_sk = pool_sinks_[(size_t)blocks[0]];
            if (!dst_sk) dst_sk.reset(new uint8_t[sk_b]);
            std::memcpy(dst_sk.get(), payload.local_snap_raw.data() + 36, sk_b);
        }
        pcache.publish_prefix(payload.tokens, num_blocks, blocks, sid);
        pcache.release_slot_blocks(blocks);
        out_match = pcache.acquire_prefix(prompt_tokens);
        if (!quiet && out_match.hit_tokens > 0) {
            fprintf(stderr, "[generic-ssd] Rehydrated %d cached prefix tokens (%d blocks) from NVMe SSD\n",
                    out_match.hit_tokens, num_blocks);
        }
        return out_match.hit_tokens > 0;
    }

    // ---- Lossless Speculative Decoding (N-gram Prompt Lookup or Draft GGUF Model) ----
    // Seed per-slot token history (e.g. after prefix-cache hit) so N-gram / draft model stay synced.
    void seed_slot_history(int slot_id, const int32_t* tokens, int n) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= (int)slot_history_.size() || n < 0) return;
        slot_history_[(size_t)slot_id].assign(tokens, tokens + n);
        draft_pos_[(size_t)slot_id] = 0;
        if (slot_id < (int)ngram_gate_.size()) {
            ngram_gate_[(size_t)slot_id] = NgramGateState{};
            auto& ng = ngram_gate_[(size_t)slot_id];
            for (int i = 0; i < n; ++i) ngram_gate_track_think(ng, tokens[i], think_id_, think_end_id_);
        }
    }

    void commit_dspark_context(int n_tokens, int start_pos, int slot_id = 0, int /*aux_off*/ = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= (int)slot_history_.size()) return;
        const int end_pos = std::max(0, start_pos + n_tokens);
        if ((int)slot_history_[(size_t)slot_id].size() > end_pos) {
            slot_history_[(size_t)slot_id].resize((size_t)end_pos);
        }
        if (draft_pos_[(size_t)slot_id] > end_pos) draft_pos_[(size_t)slot_id] = end_pos;
        if (slot_id < (int)ngram_gate_.size() && (think_id_ >= 0 || think_end_id_ >= 0)) {
            const auto& h = slot_history_[(size_t)slot_id];
            auto& ng = ngram_gate_[(size_t)slot_id];
            const int s_idx = std::max(0, start_pos);
            for (int i = s_idx; i < end_pos && i < (int)h.size(); ++i) {
                ngram_gate_track_think(ng, h[(size_t)i], think_id_, think_end_id_);
            }
        }
        record_ngram_commit_unlocked(slot_id, n_tokens);
    }

    void commit_dspark_context_batch(const int32_t* counts, const int32_t* starts, const int32_t* slots,
                                     const int32_t* /*aux_offs*/, int B) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int b = 0; b < B; ++b) {
            int sid = slots[b];
            if (sid < 0 || sid >= (int)slot_history_.size()) continue;
            const int end_pos = std::max(0, starts[b] + counts[b]);
            if ((int)slot_history_[(size_t)sid].size() > end_pos) {
                slot_history_[(size_t)sid].resize((size_t)end_pos);
            }
            if (draft_pos_[(size_t)sid] > end_pos) draft_pos_[(size_t)sid] = end_pos;
            if (sid < (int)ngram_gate_.size() && (think_id_ >= 0 || think_end_id_ >= 0)) {
                const auto& h = slot_history_[(size_t)sid];
                auto& ng = ngram_gate_[(size_t)sid];
                const int s_idx = std::max(0, starts[b]);
                for (int i = s_idx; i < end_pos && i < (int)h.size(); ++i) {
                    ngram_gate_track_think(ng, h[(size_t)i], think_id_, think_end_id_);
                }
            }
            record_ngram_commit_unlocked(sid, counts[b]);
        }
    }

    // Returns actual number of speculative draft tokens proposed (0..k). For N-gram PLD, returns 0 on miss so
    // callers can run a single 1-token decode step with zero speculative overhead; draft_tokens() fills all k.
    int try_draft_tokens(int32_t anchor_tok, int pos, int k, int32_t* out_drafts, int slot_id = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        return draft_tokens_unlocked(anchor_tok, pos, k, out_drafts, slot_id, /*allow_gate=*/true);
    }

    void draft_tokens(int32_t anchor_tok, int pos, int k, int32_t* out_drafts, int slot_id = 0,
                      const void* /*sel_params*/ = nullptr, void* /*out_q_dists*/ = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        (void)draft_tokens_unlocked(anchor_tok, pos, k, out_drafts, slot_id, /*allow_gate=*/false);
    }

    void draft_tokens_batch(const int32_t* anchors, const int32_t* positions, const int32_t* slots,
                            int B, int k, int32_t* out_drafts_flat,
                            const void* /*sel_params*/ = nullptr, void* /*out_q_dists*/ = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int b = 0; b < B; ++b) {
            draft_tokens_unlocked(anchors[b], positions[b], k, out_drafts_flat + (size_t)b * k, slots[b], /*allow_gate=*/false);
        }
    }

    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<int32_t> slots((size_t)T, slot_id), pos((size_t)T);
        std::vector<int> rows((size_t)T);
        for (int t = 0; t < T; ++t) { pos[(size_t)t] = start_pos + t; rows[(size_t)t] = t; }
        forward_core(h_tokens, slots.data(), pos.data(), T, rows.data(), T);
        for (int t = 0; t < T; ++t) {
            h_out_tokens[t] = argmax_row(logits_.data() + (size_t)t * cfg.vocab_size);
        }
    }

    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker = nullptr,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr,
        int slot_id = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<int32_t> slots((size_t)T, slot_id), pos((size_t)T);
        std::vector<int> rows((size_t)T);
        for (int t = 0; t < T; ++t) { pos[(size_t)t] = start_pos + t; rows[(size_t)t] = t; }
        forward_core(h_tokens, slots.data(), pos.data(), T, rows.data(), T);
        const float* verify_logits = logits_.data();
        std::vector<float> compact_logits;
        if (cfg.n_vocab_tokens < cfg.vocab_size) {
            compact_logits.resize((size_t)T * (size_t)cfg.n_vocab_tokens);
            for (int t = 0; t < T; ++t) {
                std::memcpy(compact_logits.data() + (size_t)t * (size_t)cfg.n_vocab_tokens,
                            logits_.data() + (size_t)t * (size_t)cfg.vocab_size,
                            (size_t)cfg.n_vocab_tokens * sizeof(float));
            }
            verify_logits = compact_logits.data();
        }
        return speculative_verify_sequence(
            verify_logits, T - 1, cfg.n_vocab_tokens, h_tokens + 1,
            temp, top_p, rng, cfg.final_logit_softcapping,
            draft_dists, think_tracker, top_k, min_p, dry_tracker);
    }

    void forward_batch_verify_greedy(const int32_t* h_tokens_flat, const int32_t* h_slots,
                                     const int32_t* h_positions, int B, int L, int32_t* h_out_flat) {
        std::lock_guard<std::mutex> lk(mu_);
        const int total = B * L;
        std::vector<int32_t> slots((size_t)total), pos((size_t)total);
        std::vector<int> rows((size_t)total);
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < L; ++j) {
                int idx = b * L + j;
                slots[(size_t)idx] = h_slots[b];
                pos[(size_t)idx] = h_positions[b] + j;
                rows[(size_t)idx] = idx;
            }
        }
        forward_core(h_tokens_flat, slots.data(), pos.data(), total, rows.data(), total);
        for (int i = 0; i < total; ++i) {
            h_out_flat[i] = argmax_row(logits_.data() + (size_t)i * cfg.vocab_size);
        }
    }

    void forward_batch_verify_sampled(
        const int32_t* h_tokens_flat, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* thinks, SpecVerifyResult* out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* drys = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        const int total = B * L;
        std::vector<int32_t> slots((size_t)total), pos((size_t)total);
        std::vector<int> rows((size_t)total);
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < L; ++j) {
                int idx = b * L + j;
                slots[(size_t)idx] = h_slots[b];
                pos[(size_t)idx] = h_positions[b] + j;
                rows[(size_t)idx] = idx;
            }
        }
        forward_core(h_tokens_flat, slots.data(), pos.data(), total, rows.data(), total);
        std::vector<float> compact_logits;
        if (cfg.n_vocab_tokens < cfg.vocab_size) {
            compact_logits.resize((size_t)L * (size_t)cfg.n_vocab_tokens);
        }
        for (int b = 0; b < B; ++b) {
            const float* bl = logits_.data() + (size_t)b * L * cfg.vocab_size;
            if (cfg.n_vocab_tokens < cfg.vocab_size) {
                for (int j = 0; j < L; ++j) {
                    std::memcpy(compact_logits.data() + (size_t)j * (size_t)cfg.n_vocab_tokens,
                                bl + (size_t)j * (size_t)cfg.vocab_size,
                                (size_t)cfg.n_vocab_tokens * sizeof(float));
                }
                bl = compact_logits.data();
            }
            out_results[b] = speculative_verify_sequence(
                bl, L - 1, cfg.n_vocab_tokens, h_tokens_flat + (size_t)b * L + 1,
                temps[b], top_ps[b], *rngs[b], cfg.final_logit_softcapping,
                draft_dists ? draft_dists[b] : nullptr,
                thinks ? thinks[b] : nullptr,
                top_ks ? top_ks[b] : 0,
                min_ps ? min_ps[b] : 0.0f,
                drys ? drys[b] : nullptr);
        }
    }

    void rollback_conv_states(int /*emitted*/, int /*slot_id*/ = 0) {}
    void rollback_conv_states_batch(const int32_t* /*lens*/, const int32_t* /*slots*/, int /*B*/) {}
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) { unsupported("forward_ragged_prefill_greedy"); }
    void reset_profile() {
        std::lock_guard<std::mutex> lk(mu_);
        prof_ = StageProfile{};
    }
    void print_profile() const {
        std::lock_guard<std::mutex> lk(mu_);
        double tot = prof_.proj_ms + prof_.attn_ms + prof_.ffn_ms + prof_.head_ms;
        fprintf(stderr, "[generic-profile] steps=%d proj=%.1fms attn=%.1fms ffn=%.1fms head=%.1fms total=%.1fms\n",
                prof_.steps, prof_.proj_ms, prof_.attn_ms, prof_.ffn_ms, prof_.head_ms, tot);
    }
    void shutdown_tp_workers() {}

private:
    struct SlotKv {
        // Private mode: lazily allocated pages of kv_page_tokens positions.
        std::vector<std::unique_ptr<uint8_t[]>> pages;
        std::unique_ptr<uint8_t[]> sink; // F16 rows of positions < sink_tokens_ (INT4 KV only)
        std::unique_ptr<uint8_t[]> swa_ring;
        // Shared mode (set_slot_block_table): logical kKvBlockSize-token block i -> physical pool block table[i].
        bool external = false;
        std::vector<int32_t> table;
    };
    struct StageProfile {
        double proj_ms = 0, attn_ms = 0, ffn_ms = 0, head_ms = 0;
        int steps = 0;
    } prof_;
    double load_time_s_ = 0.0;

    mutable std::mutex mu_; // serializes every public entry point (scratch buffers, KV, thread pool)
    CpuThreadPool pool_{1};
    CpuThreadPool decode_pool_{1};
    bool use_decode_pool_ = false;
    // Vulkan ids of each layer's projections (-1 = CPU); empty / -1 everywhere without --vulkan.
    struct VkLayerIds {
        int q = -1, k = -1, v = -1, o = -1, gate = -1, up = -1, down = -1;
        std::vector<int> exp_gate, exp_up, exp_down;
    };
    std::vector<VkLayerIds> vk_ids_;
    int vk_out_ = -1;
    std::unique_ptr<AcceleratorPlugin> plugin_;
    std::vector<VkLayerIds> plugin_ids_;
    int plugin_out_ = -1;
    std::vector<NgramGateState> ngram_gate_;
    int vk_gpu_kv_len_ = 0;
    int vk_gpu_kv_synced_len_ = 0;
    std::vector<int32_t> vk_gpu_kv_blocks_;
#ifdef WARPGRID_VULKAN
    std::unique_ptr<VkGgufBackend> vk_;
    std::unique_ptr<VkDevicePool> vk_pool_;
    std::string vk_tp_plan_summary_;
#endif
    std::vector<SlotKv> slots_;
    std::vector<std::unique_ptr<uint8_t[]>> pool_blocks_; // [num_kv_blocks] shared blocks, lazily allocated
    std::vector<std::unique_ptr<uint8_t[]>> pool_sinks_;  // INT4: F16 sink rows of a block used as logical block 0
    uint64_t kv_private_budget_bytes_ = 0;                // strict ceiling on lazily allocated private KV pages
    std::array<uint8_t, 32> model_sha256_{};              // full 256-bit SHA-256 model + KV-config digest
    SsdPrefixCacheStore ssd_store_;
    std::unique_ptr<GenericTransformerModel> draft_model_;
    std::vector<std::vector<int32_t>> slot_history_; // per-slot token history for N-gram PLD & draft model sync
    std::vector<int> draft_pos_;                     // draft_model_ KV cursor per slot
    gguf::Q8ActBuffer actq_, actq_tmp_;                   // quantized activations (shared input / per-call)
    uint32_t k_row_type_ = gguf::GGML_F16;
    uint32_t v_row_type_ = gguf::GGML_F16;
    int kv_heads_eff_ = 0; // 1 for MLA (compressed c_KV || k_pe), cfg.num_kv_heads otherwise
    int kv_dim_eff_ = 0;   // kv_lora_rank + qk_rope_head_dim for MLA, cfg.head_dim otherwise
    size_t k_row_bytes_ = 0;
    size_t v_row_bytes_ = 0;
    int sink_tokens_ = 0;
    std::vector<int> layer_kv_heads_;
    std::vector<int> layer_kv_dim_;
    std::vector<size_t> layer_k_row_bytes_;
    std::vector<size_t> layer_v_row_bytes_;
    std::vector<size_t> layer_unit_off_;
    std::vector<size_t> layer_sink_off_;
    size_t total_tok_bytes_ = 0;
    size_t total_sink_bytes_ = 0;
    bool swa_ring_mode_ = false;
    int swa_ring_cap_ = 0;
    size_t swa_ring_bytes_ = 0;
    std::vector<size_t> layer_swa_ring_off_;
    std::vector<float> rope_freq_factors_;
    GenericColdMoeStats cold_moe_stats_;
    GenericColdMoeCache cold_moe_cache_;
    std::vector<std::vector<uint64_t>> expert_hit_counts_;

    std::vector<float> x_, xn_, q_, k_, v_, q_a_, kv_a_, att_, gate_, up_, logits_, cs_, cs_swa_, tmp_d_;
    std::vector<float> ple_, ple_proj_tmp_, ple_g_;
    std::vector<float> part_;                    // split-K partials
    std::vector<std::vector<float>> thr_scores_; // per-thread score buffers
    std::vector<std::vector<float>> thr_vrow_;   // per-thread V row dequant buffer
    std::vector<std::vector<float>> thr_ml_;     // per-thread running max / sum
    uint64_t pp_bytes_per_layer_ = 1;
    std::vector<std::vector<int32_t>> pp_slot_history_;
    std::vector<bool> pp_slot_needs_replay_;
    std::vector<uint16_t> pp_act_buf_;

    static inline uint16_t f32_to_bf16_rn(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(float));
        if ((u & 0x7F800000u) == 0x7F800000u) {
            if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
            return static_cast<uint16_t>(u >> 16);
        }
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    }

    static inline float bf16_to_f32(uint16_t h) {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    }

    uint64_t pp_estimate_bytes_per_layer_unlocked() const {
        const uint64_t nl = static_cast<uint64_t>(std::max(1, cfg.num_layers));
        const uint64_t w_per_layer = gguf.file_size() / nl;
        const uint64_t kv_per_layer =
            (static_cast<uint64_t>(total_tok_bytes_) * static_cast<uint64_t>(max_seq_len) *
             static_cast<uint64_t>(max_slots)) / nl;
        return std::max<uint64_t>(1ull, w_per_layer + kv_per_layer);
    }

    void pp_query_mem_unlocked(uint64_t& used, uint64_t& total) const {
        uint64_t sys_total = 0u;
        uint64_t sys_avail = 0u;
#ifdef _WIN32
        sys_total = ink::win32::total_ram_bytes();
        sys_avail = ink::win32::available_ram_bytes();
#else
        double total_mib = 0.0, avail_mib = 0.0;
        if (read_host_memory_mib(total_mib, avail_mib) && total_mib > 0.0) {
            sys_total = static_cast<uint64_t>(total_mib * 1024.0 * 1024.0);
            sys_avail = static_cast<uint64_t>(std::max(0.0, avail_mib) * 1024.0 * 1024.0);
        } else {
            sys_total = read_mem_total_bytes();
            sys_avail = read_mem_available_bytes();
        }
#endif
        total = pp_cfg.total_mem_bytes > 0u ? pp_cfg.total_mem_bytes : sys_total;
        uint64_t avail = sys_avail;
        if (pp_cfg.total_mem_bytes > 0u && pp_cfg.free_mem_bytes > 0u) {
            avail = std::min(pp_cfg.free_mem_bytes, total);
        } else if (avail > total) {
            avail = total;
        }
        used = (total > avail) ? (total - avail) : 0u;
    }

    bool pp_apply_layer_range_unlocked(int ls, int le, bool need_tail_head, uint64_t& mem_used, uint64_t& mem_total) {
        (void)need_tail_head;
        if (ls < 0 || le < ls || le >= cfg.num_layers) return false;
        if (pp_cfg.enabled()) {
            if (pp_cfg.role == PpRole::Head && ls != 0) return false;
            if (pp_cfg.role == PpRole::Tail && le != cfg.num_layers - 1) return false;
        }
        for (int l = ls; l <= le; ++l) {
            if (!layers[(size_t)l].has_kv && layers[(size_t)l].kv_source < ls) {
                return false;
            }
        }
        pp_layer_start = ls;
        pp_layer_end = le;
        pp_query_mem_unlocked(mem_used, mem_total);
        return true;
    }

    void pp_record_slot_tokens_unlocked(int slot_id, int start_pos, const int32_t* toks, int n) {
        if (!toks || n <= 0 || slot_id < 0 || slot_id >= (int)pp_slot_history_.size()) return;
        const bool track = pp_cfg.local_fallback || (pp_comm && pp_comm->max_world_size() > 2u);
        if (!track) return;
        auto& hist = pp_slot_history_[(size_t)slot_id];
        if (start_pos == 0) hist.clear();
        if ((int)hist.size() > start_pos) hist.resize((size_t)start_pos);
        const int avail = std::max(0, max_seq_len - (int)hist.size());
        const int take = std::min(n, avail);
        if (take > 0) hist.insert(hist.end(), toks, toks + take);
    }

    bool try_pp_rebalance_on_head_unlocked(uint32_t dead_stage_rank) {
        if (!pp_comm || pp_cfg.role != PpRole::Head) return false;
        int new_ls = 0, new_le = -1;
        if (!pp_comm->rebalance_surviving_stages(
                cfg.num_layers, pp_bytes_per_layer_, (int)dead_stage_rank, new_ls, new_le)) {
            return false;
        }
        pp_cfg.layer_start = new_ls;
        pp_cfg.layer_end = new_le;
        uint64_t mu_b = 0, mt_b = 0;
        if (!pp_apply_layer_range_unlocked(new_ls, new_le, pp_comm->is_failed_over(), mu_b, mt_b)) {
            return false;
        }
        if (mt_b > 0u) pp_comm->set_local_gpu_mem(mu_b, mt_b);
        for (int s = 0; s < max_slots; ++s) {
            reset_cache_unlocked(s);
            if (s < (int)pp_slot_history_.size() && !pp_slot_history_[(size_t)s].empty()) {
                pp_slot_needs_replay_[(size_t)s] = true;
            }
        }
        if (!quiet) {
            fprintf(stderr, "[warpgrid-pp] GenericModel head rebalanced to layers %d-%d after stage %u failure\n",
                    pp_layer_start, pp_layer_end, dead_stage_rank);
        }
        return true;
    }

    void pp_replay_slot_if_needed_unlocked(int slot_id, int target_pos) {
        if (!pp_comm || pp_cfg.role != PpRole::Head) return;
        if (slot_id < 0 || slot_id >= (int)pp_slot_needs_replay_.size() || !pp_slot_needs_replay_[(size_t)slot_id]) return;
        pp_slot_needs_replay_[(size_t)slot_id] = false;
        if (target_pos <= 0 || pp_slot_history_[(size_t)slot_id].empty()) return;
        std::vector<int32_t> saved = pp_slot_history_[(size_t)slot_id];
        if ((int)saved.size() > target_pos) saved.resize((size_t)target_pos);
        reset_cache_unlocked(slot_id);
        if (pp_comm->is_failed_over()) {
            int rpos = 0;
            while (rpos < (int)saved.size()) {
                const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                run_sequence(saved.data() + rpos, rn, rpos, slot_id);
                rpos += rn;
            }
        } else {
            (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
            int rpos = 0;
            while (rpos < (int)saved.size()) {
                const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                std::vector<int32_t> slots((size_t)rn, slot_id), pos((size_t)rn);
                for (int t = 0; t < rn; ++t) pos[(size_t)t] = rpos + t;
                forward_core_range(saved.data() + rpos, nullptr, slots.data(), pos.data(), rn, nullptr, 0,
                                   pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
                PpTokenReturnMsg tr{};
                if (!pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, pp_act_buf_.data()) ||
                    !pp_comm->recv_token_return(tr)) {
                    throw std::runtime_error("PP slot KV replay failed after rebalance");
                }
                rpos += rn;
            }
        }
    }

    int32_t pp_replay_slot_pipeline_greedy_unlocked(int slot_id) {
        if (slot_id < 0 || slot_id >= (int)pp_slot_history_.size()) return 0;
        pp_slot_needs_replay_[(size_t)slot_id] = false;
        const auto& saved = pp_slot_history_[(size_t)slot_id];
        reset_cache_unlocked(slot_id);
        (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
        int rpos = 0;
        int32_t tok = 0;
        while (rpos < (int)saved.size()) {
            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
            std::vector<int32_t> slots((size_t)rn, slot_id), pos((size_t)rn);
            for (int t = 0; t < rn; ++t) pos[(size_t)t] = rpos + t;
            forward_core_range(saved.data() + rpos, nullptr, slots.data(), pos.data(), rn, nullptr, 0,
                               pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
            PpTokenReturnMsg tr{};
            if (!pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, pp_act_buf_.data()) ||
                !pp_comm->recv_token_return(tr)) {
                throw std::runtime_error("PP slot greedy replay failed after rebalance");
            }
            tok = tr.token_id;
            rpos += rn;
        }
        return tok;
    }

    void pp_replay_slot_pipeline_logits_unlocked(int slot_id, std::vector<float>& h_logits) {
        if (slot_id < 0 || slot_id >= (int)pp_slot_history_.size()) return;
        pp_slot_needs_replay_[(size_t)slot_id] = false;
        const auto& saved = pp_slot_history_[(size_t)slot_id];
        reset_cache_unlocked(slot_id);
        (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
        int rpos = 0;
        while (rpos < (int)saved.size()) {
            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
            const bool is_last = (rpos + rn >= (int)saved.size());
            std::vector<int32_t> slots((size_t)rn, slot_id), pos((size_t)rn);
            for (int t = 0; t < rn; ++t) pos[(size_t)t] = rpos + t;
            forward_core_range(saved.data() + rpos, nullptr, slots.data(), pos.data(), rn, nullptr, 0,
                               pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
            const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
            bool ok = pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, pp_act_buf_.data());
            if (ok) {
                if (is_last) {
                    PpLogitsReturnHeader lh{};
                    ok = pp_comm->recv_logits_return(lh, h_logits);
                } else {
                    PpTokenReturnMsg tr{};
                    ok = pp_comm->recv_token_return(tr);
                }
            }
            if (!ok) {
                throw std::runtime_error("PP slot logits replay failed after rebalance");
            }
            rpos += rn;
        }
    }

    int32_t pp_replay_slot_pipeline_sampled_unlocked(int slot_id, const PpSamplingParams& sp) {
        if (slot_id < 0 || slot_id >= (int)pp_slot_history_.size()) return 0;
        pp_slot_needs_replay_[(size_t)slot_id] = false;
        const auto& saved = pp_slot_history_[(size_t)slot_id];
        reset_cache_unlocked(slot_id);
        (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
        int rpos = 0;
        int32_t tok = 0;
        while (rpos < (int)saved.size()) {
            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
            const bool is_last = (rpos + rn >= (int)saved.size());
            std::vector<int32_t> slots((size_t)rn, slot_id), pos((size_t)rn);
            for (int t = 0; t < rn; ++t) pos[(size_t)t] = rpos + t;
            forward_core_range(saved.data() + rpos, nullptr, slots.data(), pos.data(), rn, nullptr, 0,
                               pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
            const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
            PpTokenReturnMsg tr{};
            if (!pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, pp_act_buf_.data(), is_last ? &sp : nullptr) ||
                !pp_comm->recv_token_return(tr)) {
                throw std::runtime_error("PP slot sampled replay failed after rebalance");
            }
            tok = tr.token_id;
            rpos += rn;
        }
        return tok;
    }

    void pp_replay_slot_local_unlocked(int slot_id) {
        pp_slot_needs_replay_[(size_t)slot_id] = false;
        const auto& saved = pp_slot_history_[(size_t)slot_id];
        reset_cache_unlocked(slot_id);
        int rpos = 0;
        while (rpos < (int)saved.size()) {
            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
            run_sequence(saved.data() + rpos, rn, rpos, slot_id);
            rpos += rn;
        }
    }

    void pp_mark_head_local_fallback_unlocked(int active_slot, const std::vector<bool>* active_batch_slots = nullptr) {
        pp_comm->mark_failed_over();
        pp_layer_start = 0;
        pp_layer_end = cfg.num_layers - 1;
        pp_cfg.layer_start = 0;
        pp_cfg.layer_end = cfg.num_layers - 1;
        for (int s = 0; s < (int)pp_slot_history_.size(); ++s) {
            const bool is_active = active_batch_slots
                ? (s < (int)active_batch_slots->size() && (*active_batch_slots)[(size_t)s])
                : (s == active_slot);
            pp_slot_needs_replay_[(size_t)s] = (!is_active && !pp_slot_history_[(size_t)s].empty());
        }
    }

    int32_t forward_and_greedy_unlocked(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
        if (pp_comm && pp_cfg.role == PpRole::Head) {
            pp_replay_slot_if_needed_unlocked(slot_id, start_pos);
        }
        if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
            pp_record_slot_tokens_unlocked(slot_id, start_pos, h_tokens, T);
            int off = 0;
            int32_t tok = 0;
            while (off < T) {
                const int n = std::min(max_batch_tokens, T - off);
                const int pos = start_pos + off;
                std::vector<int32_t> slots((size_t)n, slot_id), pvec((size_t)n);
                for (int t = 0; t < n; ++t) pvec[(size_t)t] = pos + t;
                forward_core_range(h_tokens + off, nullptr, slots.data(), pvec.data(), n, nullptr, 0,
                                   pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
                PpTokenReturnMsg tr{};
                if (!pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, 0u, pp_act_buf_.data()) ||
                    !pp_comm->recv_token_return(tr)) {
                    PpDownstreamFailedHeader df{};
                    if (pp_comm->wait_for_downstream_failed(df) && try_pp_rebalance_on_head_unlocked(df.failed_stage_rank)) {
                        if (!pp_comm->is_failed_over()) {
                            return pp_replay_slot_pipeline_greedy_unlocked(slot_id);
                        }
                        pp_replay_slot_local_unlocked(slot_id);
                        return argmax_row(logits_.data());
                    }
                    if (pp_cfg.local_fallback) {
                        const int prev_end = pp_layer_end;
                        pp_mark_head_local_fallback_unlocked(slot_id);
                        if (pos == 0 && prev_end + 1 < cfg.num_layers) {
                            int last = n - 1;
                            forward_core_range(nullptr, pp_act_buf_.data(), slots.data(), pvec.data(), n, &last, 1,
                                               prev_end + 1, cfg.num_layers - 1, false, true, nullptr);
                            tok = argmax_row(logits_.data());
                            off += n;
                            while (off < T) {
                                const int rn = std::min(max_batch_tokens, T - off);
                                run_sequence(h_tokens + off, rn, start_pos + off, slot_id);
                                tok = argmax_row(logits_.data());
                                off += rn;
                            }
                            return tok;
                        }
                        pp_replay_slot_local_unlocked(slot_id);
                        return argmax_row(logits_.data());
                    }
                    throw std::runtime_error("PP downstream activation handoff failed");
                }
                tok = tr.token_id;
                off += n;
            }
            return tok;
        }
        run_sequence(h_tokens, T, start_pos, slot_id);
        return argmax_row(logits_.data());
    }

    void forward_logits_unlocked(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
        if (pp_comm && pp_cfg.role == PpRole::Head) {
            pp_replay_slot_if_needed_unlocked(slot_id, start_pos);
        }
        if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
            pp_record_slot_tokens_unlocked(slot_id, start_pos, h_tokens, T);
            int off = 0;
            while (off < T) {
                const int n = std::min(max_batch_tokens, T - off);
                const int pos = start_pos + off;
                const bool is_last = (off + n >= T);
                std::vector<int32_t> slots((size_t)n, slot_id), pvec((size_t)n);
                for (int t = 0; t < n; ++t) pvec[(size_t)t] = pos + t;
                forward_core_range(h_tokens + off, nullptr, slots.data(), pvec.data(), n, nullptr, 0,
                                   pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
                const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
                bool ok = pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, pp_act_buf_.data());
                if (ok) {
                    if (is_last) {
                        PpLogitsReturnHeader lh{};
                        ok = pp_comm->recv_logits_return(lh, h_logits) &&
                             lh.vocab_size == (uint32_t)cfg.vocab_size &&
                             h_logits.size() == (size_t)cfg.vocab_size;
                    } else {
                        PpTokenReturnMsg tr{};
                        ok = pp_comm->recv_token_return(tr);
                    }
                }
                if (!ok) {
                    PpDownstreamFailedHeader df{};
                    if (pp_comm->wait_for_downstream_failed(df) && try_pp_rebalance_on_head_unlocked(df.failed_stage_rank)) {
                        if (!pp_comm->is_failed_over()) {
                            pp_replay_slot_pipeline_logits_unlocked(slot_id, h_logits);
                            return;
                        }
                        pp_replay_slot_local_unlocked(slot_id);
                        h_logits.assign(logits_.begin(), logits_.begin() + cfg.vocab_size);
                        return;
                    }
                    if (pp_cfg.local_fallback) {
                        const int prev_end = pp_layer_end;
                        pp_mark_head_local_fallback_unlocked(slot_id);
                        if (pos == 0 && prev_end + 1 < cfg.num_layers) {
                            int last = n - 1;
                            forward_core_range(nullptr, pp_act_buf_.data(), slots.data(), pvec.data(), n, &last, 1,
                                               prev_end + 1, cfg.num_layers - 1, false, true, nullptr);
                            off += n;
                            while (off < T) {
                                const int rn = std::min(max_batch_tokens, T - off);
                                run_sequence(h_tokens + off, rn, start_pos + off, slot_id);
                                off += rn;
                            }
                            h_logits.assign(logits_.begin(), logits_.begin() + cfg.vocab_size);
                            return;
                        }
                        pp_replay_slot_local_unlocked(slot_id);
                        h_logits.assign(logits_.begin(), logits_.begin() + cfg.vocab_size);
                        return;
                    }
                    throw std::runtime_error("PP downstream logits handoff failed");
                }
                off += n;
            }
            return;
        }
        run_sequence(h_tokens, T, start_pos, slot_id);
        h_logits.assign(logits_.begin(), logits_.begin() + cfg.vocab_size);
    }

    int32_t forward_and_sample_with_params_unlocked(
        const int32_t* h_tokens, int T, int start_pos, const PpSamplingParams& sp, int slot_id) {
        if (pp_comm && pp_cfg.role == PpRole::Head) {
            pp_replay_slot_if_needed_unlocked(slot_id, start_pos);
        }
        if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
            pp_record_slot_tokens_unlocked(slot_id, start_pos, h_tokens, T);
            int off = 0;
            int32_t tok = 0;
            while (off < T) {
                const int n = std::min(max_batch_tokens, T - off);
                const int pos = start_pos + off;
                const bool is_last = (off + n >= T);
                std::vector<int32_t> slots((size_t)n, slot_id), pvec((size_t)n);
                for (int t = 0; t < n; ++t) pvec[(size_t)t] = pos + t;
                forward_core_range(h_tokens + off, nullptr, slots.data(), pvec.data(), n, nullptr, 0,
                                   pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
                const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
                PpTokenReturnMsg tr{};
                if (!pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, pp_act_buf_.data(), is_last ? &sp : nullptr) ||
                    !pp_comm->recv_token_return(tr)) {
                    PpDownstreamFailedHeader df{};
                    if (pp_comm->wait_for_downstream_failed(df) && try_pp_rebalance_on_head_unlocked(df.failed_stage_rank)) {
                        if (!pp_comm->is_failed_over()) {
                            return pp_replay_slot_pipeline_sampled_unlocked(slot_id, sp);
                        }
                        pp_replay_slot_local_unlocked(slot_id);
                        return pp_sample_token(logits_.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    }
                    if (pp_cfg.local_fallback) {
                        const int prev_end = pp_layer_end;
                        pp_mark_head_local_fallback_unlocked(slot_id);
                        if (pos == 0 && prev_end + 1 < cfg.num_layers) {
                            int last = n - 1;
                            forward_core_range(nullptr, pp_act_buf_.data(), slots.data(), pvec.data(), n, &last, 1,
                                               prev_end + 1, cfg.num_layers - 1, false, true, nullptr);
                            off += n;
                            while (off < T) {
                                const int rn = std::min(max_batch_tokens, T - off);
                                run_sequence(h_tokens + off, rn, start_pos + off, slot_id);
                                off += rn;
                            }
                            return pp_sample_token(logits_.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                        }
                        pp_replay_slot_local_unlocked(slot_id);
                        return pp_sample_token(logits_.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    }
                    throw std::runtime_error("PP downstream tail-sample handoff failed");
                }
                tok = tr.token_id;
                off += n;
            }
            return tok;
        }
        run_sequence(h_tokens, T, start_pos, slot_id);
        return pp_sample_token(logits_.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
    }

    void forward_batch_decode_greedy_unlocked(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens) {
        if (B <= 0) return;
        if (B == 1) {
            h_out_tokens[0] = forward_and_greedy_unlocked(h_tokens, 1, h_positions[0], h_slots[0]);
            return;
        }
        if (pp_comm && pp_cfg.role == PpRole::Head) {
            for (int b = 0; b < B; ++b) pp_replay_slot_if_needed_unlocked(h_slots[b], h_positions[b]);
        }
        if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
            if (B > max_slots || B > kPpMaxBatchSize) {
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = forward_and_greedy_unlocked(h_tokens + b, 1, h_positions[b], h_slots[b]);
                }
                return;
            }
            for (int b = 0; b < B; ++b) pp_record_slot_tokens_unlocked(h_slots[b], h_positions[b], h_tokens + b, 1);
            forward_core_range(h_tokens, nullptr, h_slots, h_positions, B, nullptr, 0,
                               pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
            PpBatchTokenReturnHeader th{};
            std::vector<int32_t> toks;
            bool ok = pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, 0u, pp_act_buf_.data()) &&
                      pp_comm->recv_batch_token_return(th, toks) &&
                      th.batch_size == B && (int)toks.size() == B;
            if (ok) {
                std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
                return;
            }
            PpDownstreamFailedHeader df{};
            if (pp_comm->wait_for_downstream_failed(df) && try_pp_rebalance_on_head_unlocked(df.failed_stage_rank)) {
                if (!pp_comm->is_failed_over()) {
                    for (int b = 0; b < B; ++b) h_out_tokens[b] = pp_replay_slot_pipeline_greedy_unlocked(h_slots[b]);
                    return;
                }
                for (int b = 0; b < B; ++b) {
                    pp_replay_slot_local_unlocked(h_slots[b]);
                    h_out_tokens[b] = argmax_row(logits_.data());
                }
                return;
            }
            if (pp_cfg.local_fallback) {
                const int prev_end = pp_layer_end;
                std::vector<bool> in_batch(pp_slot_history_.size(), false);
                bool all_pos_zero = (prev_end + 1 < cfg.num_layers);
                for (int b = 0; b < B; ++b) {
                    if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[(size_t)h_slots[b]] = true;
                    if (h_positions[b] != 0) all_pos_zero = false;
                }
                pp_mark_head_local_fallback_unlocked(-1, &in_batch);
                if (all_pos_zero) {
                    std::vector<int> rows((size_t)B);
                    for (int b = 0; b < B; ++b) rows[(size_t)b] = b;
                    forward_core_range(nullptr, pp_act_buf_.data(), h_slots, h_positions, B, rows.data(), B,
                                       prev_end + 1, cfg.num_layers - 1, false, true, nullptr);
                    for (int b = 0; b < B; ++b) h_out_tokens[b] = argmax_row(logits_.data() + (size_t)b * cfg.vocab_size);
                    return;
                }
                for (int b = 0; b < B; ++b) {
                    pp_replay_slot_local_unlocked(h_slots[b]);
                    h_out_tokens[b] = argmax_row(logits_.data());
                }
                return;
            }
            throw std::runtime_error("PP downstream batched activation handoff failed");
        }
        run_batch(h_tokens, h_slots, h_positions, B);
        for (int b = 0; b < B; ++b) h_out_tokens[b] = argmax_row(logits_.data() + (size_t)b * cfg.vocab_size);
    }

    void forward_batch_decode_logits_unlocked(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits_flat) {
        if (B <= 0) return;
        if (B == 1) {
            forward_logits_unlocked(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
            return;
        }
        if (pp_comm && pp_cfg.role == PpRole::Head) {
            for (int b = 0; b < B; ++b) pp_replay_slot_if_needed_unlocked(h_slots[b], h_positions[b]);
        }
        if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
            if (B > max_slots || B > kPpMaxBatchSize) {
                h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
                std::vector<float> row;
                for (int b = 0; b < B; ++b) {
                    forward_logits_unlocked(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
                    std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                                row.data(), (size_t)cfg.vocab_size * sizeof(float));
                }
                return;
            }
            for (int b = 0; b < B; ++b) pp_record_slot_tokens_unlocked(h_slots[b], h_positions[b], h_tokens + b, 1);
            forward_core_range(h_tokens, nullptr, h_slots, h_positions, B, nullptr, 0,
                               pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
            PpBatchLogitsReturnHeader lh{};
            bool ok = pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, kPpActFlagWantLogits, pp_act_buf_.data()) &&
                      pp_comm->recv_batch_logits_return(lh, h_logits_flat) &&
                      lh.batch_size == B && lh.vocab_size == (uint32_t)cfg.vocab_size &&
                      h_logits_flat.size() == (size_t)B * (size_t)cfg.vocab_size;
            if (ok) return;
            PpDownstreamFailedHeader df{};
            if (pp_comm->wait_for_downstream_failed(df) && try_pp_rebalance_on_head_unlocked(df.failed_stage_rank)) {
                h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
                if (!pp_comm->is_failed_over()) {
                    std::vector<float> row;
                    for (int b = 0; b < B; ++b) {
                        pp_replay_slot_pipeline_logits_unlocked(h_slots[b], row);
                        std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                                    row.data(), (size_t)cfg.vocab_size * sizeof(float));
                    }
                    return;
                }
                for (int b = 0; b < B; ++b) {
                    pp_replay_slot_local_unlocked(h_slots[b]);
                    std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                                logits_.data(), (size_t)cfg.vocab_size * sizeof(float));
                }
                return;
            }
            if (pp_cfg.local_fallback) {
                const int prev_end = pp_layer_end;
                std::vector<bool> in_batch(pp_slot_history_.size(), false);
                bool all_pos_zero = (prev_end + 1 < cfg.num_layers);
                for (int b = 0; b < B; ++b) {
                    if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[(size_t)h_slots[b]] = true;
                    if (h_positions[b] != 0) all_pos_zero = false;
                }
                pp_mark_head_local_fallback_unlocked(-1, &in_batch);
                h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
                if (all_pos_zero) {
                    std::vector<int> rows((size_t)B);
                    for (int b = 0; b < B; ++b) rows[(size_t)b] = b;
                    forward_core_range(nullptr, pp_act_buf_.data(), h_slots, h_positions, B, rows.data(), B,
                                       prev_end + 1, cfg.num_layers - 1, false, true, nullptr);
                    std::memcpy(h_logits_flat.data(), logits_.data(), h_logits_flat.size() * sizeof(float));
                    return;
                }
                for (int b = 0; b < B; ++b) {
                    pp_replay_slot_local_unlocked(h_slots[b]);
                    std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                                logits_.data(), (size_t)cfg.vocab_size * sizeof(float));
                }
                return;
            }
            throw std::runtime_error("PP downstream batched logits handoff failed");
        }
        run_batch(h_tokens, h_slots, h_positions, B);
        h_logits_flat.assign(logits_.begin(), logits_.begin() + (size_t)B * cfg.vocab_size);
    }

    void forward_batch_decode_sampled_pp_unlocked(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        int32_t* h_out_tokens, const int* top_ks, const float* min_ps) {
        std::vector<PpSamplingParams> sp((size_t)B);
        for (int b = 0; b < B; ++b) {
            sp[(size_t)b].temp = temps ? temps[b] : 0.0f;
            sp[(size_t)b].top_p = top_ps ? top_ps[b] : 1.0f;
            sp[(size_t)b].min_p = min_ps ? min_ps[b] : 0.0f;
            sp[(size_t)b].top_k = top_ks ? top_ks[b] : 0;
            sp[(size_t)b].seed = (rngs && rngs[b]) ? draw_pp_step_seed(*rngs[b]) : 0ull;
        }
        if (B == 1 || B > max_slots || B > kPpMaxBatchSize) {
            for (int b = 0; b < B; ++b) {
                h_out_tokens[b] = forward_and_sample_with_params_unlocked(
                    h_tokens + b, 1, h_positions[b], sp[(size_t)b], h_slots[b]);
            }
            return;
        }
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed_unlocked(h_slots[b], h_positions[b]);
            pp_record_slot_tokens_unlocked(h_slots[b], h_positions[b], h_tokens + b, 1);
        }
        forward_core_range(h_tokens, nullptr, h_slots, h_positions, B, nullptr, 0,
                           pp_layer_start, pp_layer_end, true, false, &pp_act_buf_);
        PpBatchTokenReturnHeader th{};
        std::vector<int32_t> toks;
        bool ok = pp_comm->send_batch_activations(
                      ++pp_req_seq, B, h_slots, h_positions, kPpActFlagTailSample, pp_act_buf_.data(), sp.data()) &&
                  pp_comm->recv_batch_token_return(th, toks) &&
                  th.batch_size == B && (int)toks.size() == B;
        if (ok) {
            std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
            return;
        }
        PpDownstreamFailedHeader df{};
        if (pp_comm->wait_for_downstream_failed(df) && try_pp_rebalance_on_head_unlocked(df.failed_stage_rank)) {
            if (!pp_comm->is_failed_over()) {
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = pp_replay_slot_pipeline_sampled_unlocked(h_slots[b], sp[(size_t)b]);
                }
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_local_unlocked(h_slots[b]);
                h_out_tokens[b] = pp_sample_token(logits_.data(), cfg.vocab_size, sp[(size_t)b], cfg.final_logit_softcapping);
            }
            return;
        }
        if (pp_cfg.local_fallback) {
            const int prev_end = pp_layer_end;
            std::vector<bool> in_batch(pp_slot_history_.size(), false);
            bool all_pos_zero = (prev_end + 1 < cfg.num_layers);
            for (int b = 0; b < B; ++b) {
                if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[(size_t)h_slots[b]] = true;
                if (h_positions[b] != 0) all_pos_zero = false;
            }
            pp_mark_head_local_fallback_unlocked(-1, &in_batch);
            if (all_pos_zero) {
                std::vector<int> rows((size_t)B);
                for (int b = 0; b < B; ++b) rows[(size_t)b] = b;
                forward_core_range(nullptr, pp_act_buf_.data(), h_slots, h_positions, B, rows.data(), B,
                                   prev_end + 1, cfg.num_layers - 1, false, true, nullptr);
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = pp_sample_token(
                        logits_.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size,
                        sp[(size_t)b], cfg.final_logit_softcapping);
                }
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_local_unlocked(h_slots[b]);
                h_out_tokens[b] = pp_sample_token(logits_.data(), cfg.vocab_size, sp[(size_t)b], cfg.final_logit_softcapping);
            }
            return;
        }
        throw std::runtime_error("PP downstream batched tail-sample handoff failed");
    }

    [[noreturn]] static void unsupported(const char* what) {
        throw std::runtime_error(std::string("GenericTransformerModel: ") + what + " is not supported");
    }

    uint32_t ssd_kv_flags() const {
        // Distinct generic-engine flag namespace (bit 8) + MLA bit (bit 9) + exact KvCacheType.
        return (1u << 8) | (cfg.is_mla ? (1u << 9) : 0u) | static_cast<uint32_t>(kv_type);
    }

    std::array<uint8_t, 32> compute_model_sha256() const {
        Sha256Hasher h;
        auto add_str = [&](const std::string& s) {
            uint64_t len = (uint64_t)s.size();
            h.update(&len, sizeof(len));
            if (len) h.update(s.data(), (size_t)len);
        };
        auto add_u64 = [&](uint64_t v) { h.update(&v, sizeof(v)); };
        add_str("warpgrid-generic-gguf-v2");
        add_str(cfg.arch);
        add_str(cfg.name);
        add_u64((uint64_t)cfg.hidden_size);
        add_u64((uint64_t)cfg.num_layers);
        add_u64((uint64_t)cfg.num_heads);
        add_u64((uint64_t)cfg.num_kv_heads);
        add_u64((uint64_t)cfg.head_dim);
        add_u64((uint64_t)cfg.intermediate_size);
        add_u64((uint64_t)cfg.vocab_size);
        add_u64((uint64_t)cfg.rope_dim);
        add_u64((uint64_t)cfg.rope_neox);
        add_u64((uint64_t)cfg.no_rope_layer_step);
        add_u64((uint64_t)cfg.sliding_window_size);
        add_u64((uint64_t)cfg.expert_count);
        add_u64((uint64_t)cfg.expert_used_count);
        add_u64((uint64_t)cfg.expert_group_count);
        add_u64((uint64_t)cfg.expert_group_used_count);
        add_u64((uint64_t)cfg.is_mla);
        add_u64((uint64_t)cfg.kv_lora_rank);
        add_u64((uint64_t)cfg.q_lora_rank);
        add_u64((uint64_t)cfg.qk_nope_head_dim);
        add_u64((uint64_t)cfg.qk_rope_head_dim);
        add_u64((uint64_t)cfg.v_head_dim);
        uint32_t theta_bits = 0;
        std::memcpy(&theta_bits, &cfg.rope_theta, 4);
        add_u64(theta_bits);
        add_str(cfg.rope_scaling_type);
        uint32_t rsf_bits = 0;
        std::memcpy(&rsf_bits, &cfg.rope_scaling_factor, 4);
        add_u64(rsf_bits);
        add_u64((uint64_t)ssd_kv_flags());
        add_u64((uint64_t)k_row_type_);
        add_u64((uint64_t)v_row_type_);
        add_u64((uint64_t)sink_tokens_);
        add_u64((uint64_t)gguf.file_size());
        // Full byte-for-byte hash for checkpoints <= 64 MiB; full tensor metadata + head/tail/128-stride samples
        // across every tensor for multi-GB models so any weight change is caught in <20 ms.
        constexpr size_t kFullHashCap = 64ULL << 20;
        if (gguf.file_size() <= kFullHashCap && gguf.raw_data() != nullptr) {
            h.update(gguf.raw_data(), gguf.file_size());
        } else {
            for (const auto& t : gguf.tensors()) {
                add_str(t.name);
                add_u64((uint64_t)t.type);
                for (int d = 0; d < 4; ++d) add_u64((uint64_t)t.ne[d]);
                add_u64((uint64_t)t.nbytes);
                if (!t.data || t.nbytes == 0) continue;
                if (t.nbytes <= 65536) {
                    h.update(t.data, t.nbytes);
                } else {
                    h.update(t.data, 16384);
                    h.update(t.data + t.nbytes - 16384, 16384);
                    constexpr size_t kSlices = 128, kChunk = 512;
                    const size_t span = t.nbytes - kChunk;
                    for (size_t s = 1; s <= kSlices; ++s) {
                        const size_t off = (span * s) / (kSlices + 1);
                        h.update(t.data + off, kChunk);
                    }
                }
            }
        }
        return h.finalize();
    }

    void record_ngram_commit_unlocked(int slot_id, int n_tokens) {
        if (draft_model_ || !spec_ngram || slot_id < 0 || slot_id >= (int)ngram_gate_.size()) return;
        ngram_gate_record_commit(ngram_gate_[(size_t)slot_id], n_tokens);
    }

    int draft_tokens_unlocked(int32_t anchor_tok, int pos, int k, int32_t* out_drafts, int slot_id, bool allow_gate) {
        if (k <= 0) return 0;
        const int32_t safe_tok = (anchor_tok >= 0 && anchor_tok < cfg.n_vocab_tokens) ? anchor_tok : 0;
        for (int j = 0; j < k; ++j) out_drafts[j] = safe_tok;
        if (slot_id < 0 || slot_id >= (int)slot_history_.size()) return 0;
        auto& hist = slot_history_[(size_t)slot_id];
        if ((int)hist.size() > pos) hist.resize((size_t)pos);

        if (draft_model_) {
            // Sync draft model KV up to `pos` using recorded slot_history_, then generate k draft tokens.
            int& dp = draft_pos_[(size_t)slot_id];
            if (dp > pos) {
                draft_model_->reset_cache(slot_id);
                dp = 0;
            }
            if (dp < pos && (int)hist.size() >= pos) {
                int cur = dp;
                while (cur < pos) {
                    int chunk = std::min(draft_model_->max_batch_tokens, pos - cur);
                    draft_model_->forward_and_greedy(hist.data() + cur, chunk, cur, slot_id);
                    cur += chunk;
                }
                dp = pos;
            }
            int32_t cur_tok = safe_tok;
            int cur_pos = pos;
            int produced = 0;
            for (int j = 0; j < k && cur_pos < draft_model_->max_seq_len; ++j) {
                if (cur_tok >= draft_model_->tok_embd.N) cur_tok = 0;
                int32_t nxt = draft_model_->forward_and_greedy(&cur_tok, 1, cur_pos++, slot_id);
                if (nxt < 0 || nxt >= cfg.n_vocab_tokens) nxt = safe_tok;
                out_drafts[j] = nxt;
                cur_tok = nxt;
                ++produced;
            }
            dp = pos; // will advance on next call once accepted tokens land in slot_history_
            return produced;
        }

        NgramGateState* ng = (allow_gate && spec_ngram && slot_id < (int)ngram_gate_.size())
                                 ? &ngram_gate_[(size_t)slot_id]
                                 : nullptr;
        return ngram_draft(hist, anchor_tok, k, out_drafts, ng, think_id_, think_end_id_);
    }

    // ---- config / weights ----
    void read_config() {
        const auto& g = gguf;
        cfg = GenericConfig{};
        cfg.arch = g.arch();
        cfg.name = family_info.name.empty() ? cfg.arch : family_info.name;
        cfg.family = family_info.family;
        cfg.hidden_size = (int)g.arch_int("embedding_length", 0);
        cfg.num_layers = (int)g.arch_int("block_count", 0);
        cfg.num_heads = (int)g.arch_int("attention.head_count", 0);
        cfg.is_gemma4 = (cfg.arch == "gemma4");
        if (const auto* kva = g.get_arr_num(cfg.arch + ".attention.head_count_kv"); kva && !kva->empty()) {
            cfg.layer_kv_heads.resize(kva->size());
            int max_kv = 0;
            for (size_t i = 0; i < kva->size(); ++i) {
                cfg.layer_kv_heads[i] = (int)(*kva)[i];
                max_kv = std::max(max_kv, cfg.layer_kv_heads[i]);
            }
            cfg.num_kv_heads = max_kv > 0 ? max_kv : cfg.num_heads;
        } else {
            cfg.num_kv_heads = (int)g.arch_int("attention.head_count_kv", cfg.num_heads);
        }
        if (const auto* swp = g.get_arr_num(cfg.arch + ".attention.sliding_window_pattern"); swp && !swp->empty()) {
            cfg.layer_is_swa.resize(swp->size());
            for (size_t i = 0; i < swp->size(); ++i) cfg.layer_is_swa[i] = ((*swp)[i] != 0.0) ? 1u : 0u;
        }
        cfg.intermediate_size = (int)g.arch_int("feed_forward_length", 0);
        cfg.expert_count = (int)g.arch_int("expert_count", 0);
        cfg.expert_used_count = (int)g.arch_int("expert_used_count", 0);
        cfg.expert_ffn_length = (int)g.arch_int("expert_feed_forward_length", cfg.intermediate_size);
        cfg.shared_expert_ffn_length = (int)g.arch_int("expert_shared_feed_forward_length", 0);
        cfg.leading_dense_blocks = (int)g.arch_int("leading_dense_block_count", 0);
        cfg.expert_gating_func = (int)g.arch_int("expert_gating_func", 1);
        const bool default_norm_topk = (cfg.arch == "qwen3_7_moe" || cfg.arch == "qwen37moe" ||
                                        cfg.arch == "mixtral" || cfg.arch == "llama" || cfg.is_gemma4);
        cfg.expert_weights_norm = g.get_bool(cfg.arch + ".expert_weights_norm", default_norm_topk);
        cfg.expert_weights_scale = (float)g.arch_f("expert_weights_scale", 1.0);
        cfg.expert_group_count = (int)g.arch_int("expert_group_count", 0);
        cfg.expert_group_used_count = (int)g.arch_int("expert_group_used_count", 0);
        cfg.final_logit_softcapping = (float)g.arch_f("final_logit_softcapping", 0.0);
        cfg.embed_scale = cfg.is_gemma4 ? std::sqrt((float)cfg.hidden_size) : 1.0f;
        cfg.attn_scale = cfg.is_gemma4 ? 1.0f : 0.0f;
        cfg.head_dim_swa = (int)g.arch_int("attention.key_length_swa", 0);
        cfg.rope_dim_swa = (int)g.arch_int("rope.dimension_count_swa", cfg.head_dim_swa);
        cfg.rope_theta_swa = (float)g.arch_f("rope.freq_base_swa", 10000.0);
        cfg.shared_kv_layers = (int)g.arch_int("attention.shared_kv_layers", 0);
        cfg.ple_dim = (int)g.arch_int("embedding_length_per_layer_input", 0);
        if (cfg.intermediate_size <= 0 && cfg.expert_count > 0) cfg.intermediate_size = cfg.expert_ffn_length;
        if (cfg.hidden_size <= 0 || cfg.num_layers <= 0 || cfg.num_heads <= 0 || cfg.num_kv_heads <= 0 ||
            cfg.intermediate_size <= 0 || cfg.num_heads % cfg.num_kv_heads != 0) {
            throw std::runtime_error("gguf: missing/invalid hyper-parameters for arch '" + cfg.arch + "'");
        }
        if (cfg.expert_count > 0 && (cfg.expert_used_count <= 0 || cfg.expert_used_count > cfg.expert_count ||
                                     cfg.expert_ffn_length <= 0)) {
            throw std::runtime_error("gguf: invalid MoE hyper-parameters (experts=" + std::to_string(cfg.expert_count) +
                                     ", topk=" + std::to_string(cfg.expert_used_count) +
                                     ", ffn=" + std::to_string(cfg.expert_ffn_length) + ")");
        }
        cfg.kv_lora_rank = (int)g.arch_int("attention.kv_lora_rank", 0);
        cfg.q_lora_rank = (int)g.arch_int("attention.q_lora_rank", 0);
        cfg.is_mla = cfg.kv_lora_rank > 0;
        int kdim = (int)g.arch_int("attention.key_length", 0);
        if (kdim <= 0 && cfg.is_mla) kdim = (int)g.arch_int("attention.key_length_mla", 0);
        if (kdim <= 0) kdim = cfg.hidden_size / cfg.num_heads;
        cfg.head_dim = kdim;
        int vdim = (int)g.arch_int("attention.value_length", 0);
        if (vdim <= 0 && cfg.is_mla) vdim = (int)g.arch_int("attention.value_length_mla", 0);
        if (vdim <= 0) vdim = cfg.head_dim;
        cfg.v_head_dim = vdim;
        if (cfg.is_mla) {
            if (cfg.head_dim <= 0 || cfg.v_head_dim <= 0 || cfg.head_dim % 2 != 0 || cfg.kv_lora_rank <= 0) {
                throw std::runtime_error("gguf: unsupported MLA head dims k=" + std::to_string(cfg.head_dim) +
                                         " v=" + std::to_string(cfg.v_head_dim) +
                                         " kv_lora_rank=" + std::to_string(cfg.kv_lora_rank));
            }
        } else if (vdim != cfg.head_dim || cfg.head_dim <= 0 || cfg.head_dim % 2 != 0) {
            throw std::runtime_error("gguf: unsupported head dims k=" + std::to_string(cfg.head_dim) + " v=" + std::to_string(vdim));
        }
        cfg.rms_eps = (float)g.arch_f("attention.layer_norm_rms_epsilon", 1e-6);
        cfg.rope_theta = (float)g.arch_f("rope.freq_base", 10000.0);
        cfg.rope_dim = (int)g.arch_int("rope.dimension_count", cfg.head_dim);
        if (cfg.rope_dim <= 0 || cfg.rope_dim > cfg.head_dim || cfg.rope_dim % 2 != 0) cfg.rope_dim = cfg.head_dim;
        if (cfg.is_mla) {
            cfg.qk_rope_head_dim = cfg.rope_dim;
            cfg.qk_nope_head_dim = cfg.head_dim - cfg.qk_rope_head_dim;
            if (cfg.qk_nope_head_dim <= 0 || cfg.qk_rope_head_dim <= 0) {
                throw std::runtime_error("gguf: invalid MLA dims (key_length=" + std::to_string(cfg.head_dim) +
                                         ", rope_dim=" + std::to_string(cfg.qk_rope_head_dim) + ")");
            }
        }
        cfg.rope_neox = gguf_arch_uses_neox_rope(cfg.arch);
        cfg.no_rope_layer_step = (int)g.arch_int("rope.no_rope_layer_step", gguf_arch_default_no_rope_layer_step(cfg.arch));
        if (cfg.no_rope_layer_step < 0) cfg.no_rope_layer_step = 0;
        cfg.context_length = g.arch_int("context_length", 0);
        cfg.rope_scaling_type = g.get_str(cfg.arch + ".rope.scaling.type");
        if (!rope_scaling_type_supported(cfg.rope_scaling_type)) {
            throw std::runtime_error("gguf: unsupported " + cfg.arch + ".rope.scaling.type '" + cfg.rope_scaling_type +
                                     "' (the generic engine implements none, linear, yarn and llama3)");
        }
        const int64_t sw = g.arch_int("attention.sliding_window", 0);
        cfg.sliding_window_size = (sw > 0 && sw < (int64_t)std::numeric_limits<int>::max()) ? (int)sw : 0;
        const bool llama3_rope = cfg.rope_scaling_type == "llama3";
        cfg.rope_scaling_factor = (float)g.arch_f("rope.scaling.factor", llama3_rope ? 8.0 : 1.0);
        if (cfg.rope_scaling_factor <= 0.0f) cfg.rope_scaling_factor = 1.0f;
        cfg.rope_orig_ctx = g.arch_int("rope.scaling.original_context_length", llama3_rope ? 8192 : 0);
        cfg.rope_low_freq_factor = (float)g.arch_f("rope.scaling.low_freq_factor", 1.0);
        cfg.rope_high_freq_factor = (float)g.arch_f("rope.scaling.high_freq_factor", 4.0);
        if (cfg.rope_low_freq_factor <= 0.0f) cfg.rope_low_freq_factor = 1.0f;
        if (cfg.rope_high_freq_factor <= 0.0f) cfg.rope_high_freq_factor = 4.0f;
        cfg.yarn_beta_fast = (float)g.arch_f("rope.scaling.yarn_beta_fast", 32.0);
        cfg.yarn_beta_slow = (float)g.arch_f("rope.scaling.yarn_beta_slow", 1.0);
        cfg.yarn_ext_factor = (float)g.arch_f("rope.scaling.yarn_ext_factor", -1.0);
        cfg.yarn_attn_factor = (float)g.arch_f("rope.scaling.attn_factor", 1.0);
        if (cfg.yarn_attn_factor <= 0.0f) cfg.yarn_attn_factor = 1.0f;
        if (const auto* toks = g.get_arr_str("tokenizer.ggml.tokens")) cfg.n_vocab_tokens = (int)toks->size();
    }

    GgufMatrix mat(const std::string& name, int64_t K, int64_t N, bool required = true) const {
        const gguf::GgufTensor* t = gguf.tensor(name);
        if (!t) {
            if (required) throw std::runtime_error("gguf: missing tensor " + name);
            return {};
        }
        if (!gguf::type_supported_compute(t->type)) {
            throw std::runtime_error("gguf: tensor " + name + " has type " + gguf::type_traits(t->type).name +
                                     " (supported: F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K)");
        }
        if (t->ne[0] != K || (N > 0 && t->ne[1] != N) || t->ne[2] != 1 || t->ne[3] != 1) {
            throw std::runtime_error("gguf: tensor " + name + " has shape [" + std::to_string(t->ne[0]) + "," +
                                     std::to_string(t->ne[1]) + "], expected [" + std::to_string(K) + "," + std::to_string(N) + "]");
        }
        GgufMatrix m;
        m.type = t->type;
        m.data = t->data;
        m.K = t->ne[0];
        m.N = t->ne[1];
        m.row_bytes = t->row_size();
        return m;
    }

    std::vector<float> vec(const std::string& name, int64_t n, bool required = true) const {
        const gguf::GgufTensor* t = gguf.tensor(name);
        if (!t) {
            if (required) throw std::runtime_error("gguf: missing tensor " + name);
            return {};
        }
        if (t->nelements() != n) {
            throw std::runtime_error("gguf: tensor " + name + " has " + std::to_string(t->nelements()) +
                                     " elements, expected " + std::to_string(n));
        }
        if (!gguf::type_supported_compute(t->type)) throw std::runtime_error("gguf: unsupported type for " + name);
        std::vector<float> out((size_t)n);
        gguf::dequant_row(t->type, t->data, out.data(), n);
        return out;
    }

    // Slice a 3D packed GGUF expert tensor [K, N, E] into E independent 2D GgufMatrix views, or load split
    // per-expert tensors `<prefix>.<e>.weight` as fallback.
    std::vector<GgufMatrix> load_experts_3d(const std::string& packed_name, const std::string& split_prefix,
                                            int64_t K, int64_t N, int E) const {
        std::vector<GgufMatrix> out((size_t)E);
        if (const gguf::GgufTensor* t = gguf.tensor(packed_name)) {
            if (!gguf::type_supported_compute(t->type)) {
                throw std::runtime_error("gguf: tensor " + packed_name + " has unsupported type " +
                                         gguf::type_traits(t->type).name);
            }
            if (t->ne[0] != K || t->ne[1] != N || t->ne[2] != E || t->ne[3] != 1) {
                throw std::runtime_error("gguf: tensor " + packed_name + " has shape [" + std::to_string(t->ne[0]) + "," +
                                         std::to_string(t->ne[1]) + "," + std::to_string(t->ne[2]) + "], expected [" +
                                         std::to_string(K) + "," + std::to_string(N) + "," + std::to_string(E) + "]");
            }
            const size_t rb = t->row_size();
            const size_t exp_bytes = (size_t)N * rb;
            for (int e = 0; e < E; ++e) {
                out[(size_t)e] = GgufMatrix{t->type, t->data + (size_t)e * exp_bytes, K, N, rb};
            }
            return out;
        }
        for (int e = 0; e < E; ++e) {
            out[(size_t)e] = mat(split_prefix + "." + std::to_string(e) + ".weight", K, N);
        }
        return out;
    }

    void load_weights() {
        const int D = cfg.hidden_size, I = cfg.intermediate_size, hd = cfg.head_dim;
        const int qd = cfg.num_heads * hd, kvd = cfg.num_kv_heads * hd;
        const gguf::GgufTensor* te = gguf.tensor("token_embd.weight");
        if (!te) throw std::runtime_error("gguf: missing token_embd.weight");
        tok_embd = mat("token_embd.weight", D, 0);
        output = mat("output.weight", D, 0, false);
        cfg.tied_embeddings = output.data == nullptr;
        if (cfg.tied_embeddings) output = tok_embd;
        cfg.vocab_size = (int)output.N;
        cfg.unpadded_vocab_size = cfg.vocab_size;
        if (cfg.n_vocab_tokens <= 0 || cfg.n_vocab_tokens > cfg.vocab_size) cfg.n_vocab_tokens = cfg.vocab_size;
        if (tok_embd.N < cfg.n_vocab_tokens) throw std::runtime_error("gguf: token_embd has fewer rows than the vocabulary");
        output_norm = vec("output_norm.weight", D);
        if (gguf.tensor("rope_freqs.weight")) rope_freq_factors_ = vec("rope_freqs.weight", cfg.rope_dim / 2);
        per_layer_tok_embd = {};
        per_layer_model_proj = {};
        per_layer_proj_norm.clear();
        if (cfg.ple_dim > 0) {
            const int64_t ple_total = (int64_t)cfg.num_layers * (int64_t)cfg.ple_dim;
            per_layer_tok_embd = mat("per_layer_token_embd.weight", ple_total, 0);
            per_layer_model_proj = mat("per_layer_model_proj.weight", D, ple_total);
            per_layer_proj_norm = vec("per_layer_proj_norm.weight", cfg.ple_dim);
        }

        const int n_kv_layers = (cfg.shared_kv_layers > 0 && cfg.shared_kv_layers < cfg.num_layers)
                                    ? (cfg.num_layers - cfg.shared_kv_layers)
                                    : cfg.num_layers;
        layers.assign((size_t)cfg.num_layers, GenericLayer{});
        for (int l = 0; l < cfg.num_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            GenericLayer& L = layers[(size_t)l];
            L.is_swa = ((size_t)l < cfg.layer_is_swa.size()) ? (cfg.layer_is_swa[(size_t)l] != 0) : (cfg.sliding_window_size > 0);
            L.has_kv = (l < n_kv_layers);
            L.kv_source = l;
            if (!L.has_kv) {
                for (int k = n_kv_layers - 1; k >= 0; --k) {
                    if (layers[(size_t)k].is_swa == L.is_swa) {
                        L.kv_source = k;
                        break;
                    }
                }
            }
            L.num_kv_heads = ((size_t)l < cfg.layer_kv_heads.size() && cfg.layer_kv_heads[(size_t)l] > 0)
                                 ? cfg.layer_kv_heads[(size_t)l]
                                 : cfg.num_kv_heads;
            L.head_dim = (L.is_swa && cfg.head_dim_swa > 0) ? cfg.head_dim_swa : cfg.head_dim;
            L.rope_dim = (L.is_swa && cfg.rope_dim_swa > 0) ? cfg.rope_dim_swa : cfg.rope_dim;
            L.sliding_window = L.is_swa ? cfg.sliding_window_size : 0;
            L.v_norm = cfg.is_gemma4;
            const int l_hd = L.head_dim;
            const int l_qd = cfg.num_heads * l_hd;
            const int l_kvd = L.num_kv_heads * l_hd;
            L.attn_norm = vec(p + "attn_norm.weight", D);
            L.ffn_norm = gguf.tensor(p + "ffn_norm.weight") ? vec(p + "ffn_norm.weight", D)
                                                            : vec(p + "post_attention_norm.weight", D);
            if (cfg.is_gemma4) {
                L.post_attn_norm = vec(p + "post_attention_norm.weight", D, false);
                L.post_ffw_norm = vec(p + "post_ffw_norm.weight", D, false);
                L.post_ffw_norm_1 = vec(p + "post_ffw_norm_1.weight", D, false);
                L.pre_ffw_norm_2 = vec(p + "pre_ffw_norm_2.weight", D, false);
                L.post_ffw_norm_2 = vec(p + "post_ffw_norm_2.weight", D, false);
                auto los = vec(p + "layer_output_scale.weight", 1, false);
                if (!los.empty()) L.layer_output_scale = los[0];
                if (cfg.ple_dim > 0) {
                    L.inp_gate = mat(p + "inp_gate.weight", D, cfg.ple_dim, false);
                    L.ple_proj = mat(p + "proj.weight", cfg.ple_dim, D, false);
                    L.post_norm = vec(p + "post_norm.weight", D, false);
                }
            }
            if (cfg.is_mla) {
                const int d_c = cfg.kv_lora_rank, d_q = cfg.q_lora_rank;
                const int d_nope = cfg.qk_nope_head_dim, d_rope = cfg.qk_rope_head_dim, d_v = cfg.v_head_dim;
                if (d_q > 0) {
                    L.wq_a = mat(p + "attn_q_a.weight", D, d_q);
                    L.q_a_norm = vec(p + "attn_q_a_norm.weight", d_q);
                    L.wq_b = mat(p + "attn_q_b.weight", d_q, qd);
                } else {
                    L.wq = mat(p + "attn_q.weight", D, qd);
                }
                L.bq = vec(p + "attn_q.bias", qd, false);
                L.wkv_a = mat(p + "attn_kv_a_mqa.weight", D, d_c + d_rope);
                L.kv_a_norm = vec(p + "attn_kv_a_norm.weight", d_c);
                if (gguf.tensor(p + "attn_kv_b.weight")) {
                    L.wkv_b = mat(p + "attn_kv_b.weight", d_c, (int64_t)cfg.num_heads * (d_nope + d_v));
                } else {
                    const gguf::GgufTensor* tkb = gguf.tensor(p + "attn_k_b.weight");
                    const gguf::GgufTensor* tvb = gguf.tensor(p + "attn_v_b.weight");
                    if (!tkb || !tvb) {
                        throw std::runtime_error("gguf: MLA layer " + std::to_string(l) +
                                                 " missing attn_kv_b.weight (or attn_k_b.weight + attn_v_b.weight)");
                    }
                    if (!gguf::type_supported_compute(tkb->type) || !gguf::type_supported_compute(tvb->type)) {
                        throw std::runtime_error("gguf: unsupported MLA attn_k_b / attn_v_b tensor type");
                    }
                    const bool kb_2d = (tkb->ne[2] == 1 && tkb->ne[1] == (int64_t)cfg.num_heads * d_nope);
                    const bool kb_3d = (tkb->ne[1] == d_nope && tkb->ne[2] == cfg.num_heads);
                    if (tkb->ne[0] != d_c || (!kb_2d && !kb_3d) || tkb->ne[3] != 1) {
                        throw std::runtime_error("gguf: unexpected shape for " + p + "attn_k_b.weight");
                    }
                    L.wk_b = GgufMatrix{tkb->type, tkb->data, tkb->ne[0], tkb->ne[1] * tkb->ne[2], tkb->row_size()};
                    const bool vb_2d = (tvb->ne[2] == 1 && tvb->ne[1] == (int64_t)cfg.num_heads * d_v);
                    const bool vb_3d = (tvb->ne[1] == d_v && tvb->ne[2] == cfg.num_heads);
                    if (tvb->ne[2] == cfg.num_heads && tvb->ne[0] == d_v && tvb->ne[1] == d_c && tvb->ne[3] == 1) {
                        L.wv_b_transposed = true;
                        L.wv_b = GgufMatrix{tvb->type, tvb->data, tvb->ne[0], tvb->ne[1] * tvb->ne[2], tvb->row_size()};
                    } else if (tvb->ne[0] == d_c && (vb_2d || vb_3d) && tvb->ne[3] == 1) {
                        L.wv_b_transposed = false;
                        L.wv_b = GgufMatrix{tvb->type, tvb->data, tvb->ne[0], tvb->ne[1] * tvb->ne[2], tvb->row_size()};
                    } else {
                        throw std::runtime_error("gguf: unexpected shape for " + p + "attn_v_b.weight");
                    }
                }
                L.wo = mat(p + "attn_output.weight", (int64_t)cfg.num_heads * d_v, D);
            } else {
                L.wq = mat(p + "attn_q.weight", D, l_qd);
                L.wk = L.has_kv ? mat(p + "attn_k.weight", D, l_kvd) : GgufMatrix{};
                L.wv = L.has_kv ? mat(p + "attn_v.weight", D, l_kvd, !cfg.is_gemma4) : GgufMatrix{};
                L.has_v_proj = (L.wv.data != nullptr);
                L.wo = mat(p + "attn_output.weight", l_qd, D);
                L.bq = vec(p + "attn_q.bias", l_qd, false);
                L.bk = L.has_kv ? vec(p + "attn_k.bias", l_kvd, false) : std::vector<float>{};
                L.bv = L.has_kv ? vec(p + "attn_v.bias", l_kvd, false) : std::vector<float>{};
                L.q_norm = vec(p + "attn_q_norm.weight", l_hd, false);
                L.k_norm = L.has_kv ? vec(p + "attn_k_norm.weight", l_hd, false) : std::vector<float>{};
            }
            const bool layer_is_moe = cfg.expert_count > 0 && l >= cfg.leading_dense_blocks &&
                                      gguf.tensor(p + "ffn_gate_inp.weight") != nullptr;
            L.is_moe = layer_is_moe;
            if (layer_is_moe) {
                const int E = cfg.expert_count, Ie = cfg.expert_ffn_length;
                L.ffn_gate_inp = mat(p + "ffn_gate_inp.weight", D, E);
                L.ffn_gate_inp_b = vec(p + "ffn_gate_inp.bias", E, false);
                L.ffn_gate_inp_s = vec(p + "ffn_gate_inp.scale", D, false);
                L.ffn_exp_probs_b = vec(p + "exp_probs_b.bias", E, false);
                L.ffn_down_exps_s = vec(p + "ffn_down_exps.scale", E, false);
                if (const gguf::GgufTensor* gu = gguf.tensor(p + "ffn_gate_up_exps.weight")) {
                    if (!gguf::type_supported_compute(gu->type)) {
                        throw std::runtime_error("gguf: tensor " + p + "ffn_gate_up_exps.weight has unsupported type " +
                                                 gguf::type_traits(gu->type).name);
                    }
                    if (gu->ne[0] != D || gu->ne[1] != (int64_t)Ie * 2 || gu->ne[2] != E || gu->ne[3] != 1) {
                        throw std::runtime_error("gguf: tensor " + p + "ffn_gate_up_exps.weight has unexpected shape");
                    }
                    const size_t rb = gu->row_size();
                    const size_t half_bytes = (size_t)Ie * rb;
                    const size_t exp_bytes = half_bytes * 2u;
                    L.exp_gate.resize((size_t)E);
                    L.exp_up.resize((size_t)E);
                    for (int e = 0; e < E; ++e) {
                        const uint8_t* eb = gu->data + (size_t)e * exp_bytes;
                        L.exp_gate[(size_t)e] = GgufMatrix{gu->type, eb, D, Ie, rb};
                        L.exp_up[(size_t)e] = GgufMatrix{gu->type, eb + half_bytes, D, Ie, rb};
                    }
                } else {
                    L.exp_gate = load_experts_3d(p + "ffn_gate_exps.weight", p + "ffn_gate", D, Ie, E);
                    L.exp_up = load_experts_3d(p + "ffn_up_exps.weight", p + "ffn_up", D, Ie, E);
                }
                L.exp_down = load_experts_3d(p + "ffn_down_exps.weight", p + "ffn_down", Ie, D, E);
                if (cfg.is_gemma4 && gguf.tensor(p + "ffn_gate.weight")) {
                    L.w_gate = mat(p + "ffn_gate.weight", D, I);
                    L.w_up = mat(p + "ffn_up.weight", D, I);
                    L.w_down = mat(p + "ffn_down.weight", I, D);
                } else if (const gguf::GgufTensor* shg = gguf.tensor(p + "ffn_gate_shexp.weight")) {
                    const int64_t Ish = shg->ne[1];
                    L.sh_gate = mat(p + "ffn_gate_shexp.weight", D, Ish);
                    L.sh_up = mat(p + "ffn_up_shexp.weight", D, Ish);
                    L.sh_down = mat(p + "ffn_down_shexp.weight", Ish, D);
                    L.sh_gate_inp = mat(p + "ffn_gate_inp_shexp.weight", D, 1, false);
                }
            } else {
                L.w_gate = mat(p + "ffn_gate.weight", D, I);
                L.w_up = mat(p + "ffn_up.weight", D, I);
                L.w_down = mat(p + "ffn_down.weight", I, D);
            }
            if (l == 0) {
                cfg.qkv_bias = !L.bq.empty();
                cfg.qk_norm = !L.q_norm.empty();
            }
        }
        (void)kvd;
    }

    void setup_cold_moe() {
        cold_moe_stats_ = GenericColdMoeStats{};
        cold_moe_cache_.configure(0, 0);
        if (cfg.expert_count > 0) {
            expert_hit_counts_.assign((size_t)cfg.num_layers, std::vector<uint64_t>((size_t)cfg.expert_count, 0));
        }
        const int pct = std::clamp(cold_moe_pct, 0, 50);
        if (pct <= 0 || cfg.expert_count <= 1 || !gguf.raw_data()) return;
        const int E = cfg.expert_count;
        const int cold_per_layer = std::clamp((E * pct + 50) / 100, 1, E - 1);
        const int hot_per_layer = E - cold_per_layer;
        std::vector<std::vector<int>> ranked((size_t)cfg.num_layers);
        if (!hot_experts_path.empty()) {
            if (FILE* f = std::fopen(hot_experts_path.c_str(), "r")) {
                char line[8192];
                while (std::fgets(line, sizeof(line), f)) {
                    char* p = line;
                    char* end = nullptr;
                    long lidx = std::strtol(p, &end, 10);
                    if (end == p || lidx < 0 || lidx >= cfg.num_layers) continue;
                    p = end;
                    std::vector<int> ord;
                    std::vector<uint8_t> seen((size_t)E, 0);
                    while (*p) {
                        while (*p == ' ' || *p == '\t') ++p;
                        if (*p == '\0' || *p == '\n' || *p == '\r') break;
                        long eid = std::strtol(p, &end, 10);
                        if (end == p) break;
                        p = end;
                        if (*p == ':') {
                            ++p;
                            (void)std::strtoull(p, &end, 10);
                            p = end;
                        }
                        if (eid >= 0 && eid < E && !seen[(size_t)eid]) {
                            seen[(size_t)eid] = 1;
                            ord.push_back((int)eid);
                        }
                    }
                    for (int e = 0; e < E; ++e) if (!seen[(size_t)e]) ord.push_back(e);
                    ranked[(size_t)lidx] = std::move(ord);
                }
                std::fclose(f);
            }
        }
        const uint8_t* base = gguf.raw_data();
        size_t one_expert_bytes = 0;
        cold_moe_stats_.cold_pct = pct;
        cold_moe_stats_.cache_mb = std::max(0, cold_moe_cache_mb);
        for (int l = 0; l < cfg.num_layers; ++l) {
            GenericLayer& L = layers[(size_t)l];
            if (!L.is_moe || (int)L.exp_gate.size() != E) continue;
            L.cold_locs.assign((size_t)E, ColdExpertLoc{});
            cold_moe_stats_.hot_experts_total += hot_per_layer;
            cold_moe_stats_.cold_experts_total += cold_per_layer;
            const bool has_rank = ((int)ranked[(size_t)l].size() == E);
            for (int r = hot_per_layer; r < E; ++r) {
                const int e = has_rank ? ranked[(size_t)l][(size_t)r] : r;
                const GgufMatrix& mg = L.exp_gate[(size_t)e];
                const GgufMatrix& mu = L.exp_up[(size_t)e];
                const GgufMatrix& md = L.exp_down[(size_t)e];
                if (!mg.data || !mu.data || !md.data) continue;
                ColdExpertLoc loc;
                loc.off_gate = static_cast<size_t>(mg.data - base);
                loc.bytes_gate = static_cast<size_t>(mg.N) * mg.row_bytes;
                loc.off_up = static_cast<size_t>(mu.data - base);
                loc.bytes_up = static_cast<size_t>(mu.N) * mu.row_bytes;
                loc.off_down = static_cast<size_t>(md.data - base);
                loc.bytes_down = static_cast<size_t>(md.N) * md.row_bytes;
                loc.type_gate = mg.type;
                loc.type_up = mu.type;
                loc.type_down = md.type;
                loc.K_gu = mg.K;
                loc.N_gu = mg.N;
                loc.rb_gu = mg.row_bytes;
                loc.rb_up = mu.row_bytes;
                loc.K_dn = md.K;
                loc.N_dn = md.N;
                loc.rb_dn = md.row_bytes;
                const size_t ebytes = loc.bytes_gate + loc.bytes_up + loc.bytes_down;
                if (one_expert_bytes == 0) one_expert_bytes = ebytes;
                cold_moe_stats_.cold_bytes_spilled += ebytes;
                gguf.advise_dontneed(loc.off_gate, loc.bytes_gate);
                gguf.advise_dontneed(loc.off_up, loc.bytes_up);
                gguf.advise_dontneed(loc.off_down, loc.bytes_down);
                L.cold_locs[(size_t)e] = loc;
                L.exp_gate[(size_t)e].data = nullptr;
                L.exp_up[(size_t)e].data = nullptr;
                L.exp_down[(size_t)e].data = nullptr;
            }
        }
        const size_t budget_bytes = static_cast<size_t>(std::max(0, cold_moe_cache_mb)) << 20;
        cold_moe_cache_.configure(budget_bytes, one_expert_bytes);
        if (!quiet && cold_moe_stats_.cold_experts_total > 0) {
            fprintf(stderr,
                    "[generic-cold-moe] pct=%d%% spilled=%d/%d experts (%.2f GiB on NVMe/UFS via pread), LRU cache=%d MiB\n",
                    pct, cold_moe_stats_.cold_experts_total,
                    cold_moe_stats_.cold_experts_total + cold_moe_stats_.hot_experts_total,
                    (double)cold_moe_stats_.cold_bytes_spilled / (1024.0 * 1024.0 * 1024.0),
                    cold_moe_stats_.cache_mb);
        }
    }

    std::string weight_types_summary() const {
        int counts[64] = {};
        auto add = [&](const GgufMatrix& m) { if (m.data && m.type < 64) ++counts[m.type]; };
        for (const auto& L : layers) {
            add(L.wq); add(L.wk); add(L.wv); add(L.wo);
            add(L.wq_a); add(L.wq_b); add(L.wkv_a); add(L.wkv_b); add(L.wk_b); add(L.wv_b);
            if (L.is_moe) {
                add(L.ffn_gate_inp);
                if (!L.exp_gate.empty()) { add(L.exp_gate[0]); add(L.exp_up[0]); add(L.exp_down[0]); }
                add(L.sh_gate);
            } else {
                add(L.w_gate); add(L.w_up); add(L.w_down);
            }
        }
        std::string s;
        for (int t = 0; t < 64; ++t) {
            if (!counts[t]) continue;
            if (!s.empty()) s += "+";
            s += gguf::type_traits((uint32_t)t).name;
        }
        return s.empty() ? "?" : s;
    }

    // ---- KV pages / shared blocks (same row layout: [layer][pos in unit][kv head] x {K row, V row}; MLA: 1 latent row) ----
    size_t unit_bytes(int tokens) const {
        return total_tok_bytes_ * (size_t)tokens;
    }
    size_t page_bytes() const { return unit_bytes(kv_page_tokens); }
    size_t block_bytes() const { return unit_bytes(kKvBlockSize); }

    void reset_cache_unlocked(int slot_id) {
        if (slot_id < 0 || slot_id >= (int)slots_.size()) return;
        SlotKv& s = slots_[(size_t)slot_id];
        s.pages.clear();
        s.sink.reset();
        s.swa_ring.reset();
        if (slot_id < (int)slot_history_.size()) slot_history_[(size_t)slot_id].clear();
        if (slot_id < (int)draft_pos_.size()) draft_pos_[(size_t)slot_id] = 0;
        if (slot_id < (int)ngram_gate_.size()) ngram_gate_[(size_t)slot_id] = NgramGateState{};
        if (slot_id == 0) {
            vk_gpu_kv_len_ = 0;
            vk_gpu_kv_synced_len_ = 0;
            vk_gpu_kv_blocks_.clear();
        }
        if (draft_model_) draft_model_->reset_cache(slot_id);
    }

    bool kv_row_present(int slot, int pos) const {
        const SlotKv& s = slots_[(size_t)slot];
        if (s.external) {
            const size_t b = (size_t)(pos / kKvBlockSize);
            if (b >= s.table.size() || !pool_blocks_[(size_t)s.table[b]]) return false;
            return pos >= sink_tokens_ || (!s.table.empty() && pool_sinks_[(size_t)s.table[0]]);
        }
        if (pos < sink_tokens_) return (bool)s.sink;
        const size_t p = (size_t)(pos / kv_page_tokens);
        return p < s.pages.size() && s.pages[p];
    }
    size_t sink_bytes() const { return total_sink_bytes_; }
    uint32_t kv_row_type_at(int kv, int pos, int layer = -1) const {
        if (swa_ring_mode_ && layer >= 0 && (size_t)layer < layers.size() && layers[(size_t)layer].is_swa) {
            return kv == 0 ? k_row_type_ : v_row_type_;
        }
        return pos < sink_tokens_ ? gguf::GGML_F16 : (kv == 0 ? k_row_type_ : v_row_type_);
    }
    uint8_t* kv_row(int slot, int layer, int kv, int pos, int head) const {
        const SlotKv& s = slots_[(size_t)slot];
        const size_t l_nkv = (size_t)layer_kv_heads_[(size_t)layer];
        const size_t l_kb = layer_k_row_bytes_[(size_t)layer];
        const size_t l_vb = layer_v_row_bytes_[(size_t)layer];
        const size_t pair_bytes = l_kb + l_vb;
        if (swa_ring_mode_ && layers[(size_t)layer].is_swa) {
            const size_t rpos = (size_t)(pos % swa_ring_cap_);
            const size_t idx = rpos * l_nkv + (size_t)head;
            return s.swa_ring.get() + layer_swa_ring_off_[(size_t)layer] + idx * pair_bytes + (kv ? l_kb : 0);
        }
        if (pos < sink_tokens_) {
            const size_t kvi = cfg.is_mla ? 0 : (size_t)kv;
            const size_t srb = (size_t)layer_kv_dim_[(size_t)layer] * 2u;
            const size_t idx = (kvi * (size_t)sink_tokens_ + (size_t)pos) * l_nkv + (size_t)head;
            uint8_t* sink = s.external ? pool_sinks_[(size_t)s.table[0]].get() : s.sink.get();
            return sink + layer_sink_off_[(size_t)layer] + idx * srb;
        }
        const int unit = s.external ? kKvBlockSize : kv_page_tokens;
        uint8_t* page = s.external ? pool_blocks_[(size_t)s.table[(size_t)(pos / unit)]].get()
                                   : s.pages[(size_t)(pos / unit)].get();
        const size_t idx = (size_t)(pos % unit) * l_nkv + (size_t)head;
        return page + layer_unit_off_[(size_t)layer] * (size_t)unit + idx * pair_bytes + (kv ? l_kb : 0);
    }
    void ensure_pages(int slot, int last_pos) {
        SlotKv& s = slots_[(size_t)slot];
        if (swa_ring_mode_ && swa_ring_bytes_ > 0 && !s.swa_ring) {
            s.swa_ring.reset(new uint8_t[swa_ring_bytes_]());
        }
        if (s.external) {
            const size_t need = (size_t)(last_pos / kKvBlockSize) + 1;
            if (s.table.size() < need) {
                throw std::runtime_error("GenericTransformerModel: slot " + std::to_string(slot) + " block table covers " +
                                         std::to_string(s.table.size() * kKvBlockSize) + " positions, position " +
                                         std::to_string(last_pos) + " requested");
            }
            for (size_t i = 0; i < need; ++i) {
                auto& b = pool_blocks_[(size_t)s.table[i]];
                if (!b) b.reset(new uint8_t[block_bytes()]());
            }
            if (sink_tokens_ > 0) {
                auto& sk = pool_sinks_[(size_t)s.table[0]];
                if (!sk) sk.reset(new uint8_t[sink_bytes()]());
            }
            return;
        }
        size_t need = (size_t)(last_pos / kv_page_tokens) + 1;
        size_t cur_bytes = 0;
        for (const auto& sl : slots_) {
            for (const auto& p : sl.pages) if (p) cur_bytes += page_bytes();
            if (sl.sink) cur_bytes += sink_bytes();
        }
        size_t add_bytes = 0;
        for (size_t i = 0; i < need; ++i) {
            if (i >= s.pages.size() || !s.pages[i]) add_bytes += page_bytes();
        }
        if (sink_tokens_ > 0 && !s.sink) add_bytes += sink_bytes();
        if (kv_private_budget_bytes_ > 0 && cur_bytes + add_bytes > kv_private_budget_bytes_) {
            throw std::runtime_error("GenericTransformerModel: private KV allocation (" +
                                     std::to_string((cur_bytes + add_bytes) / (1024 * 1024)) +
                                     " MiB) exceeds strict KV budget (" +
                                     std::to_string(kv_private_budget_bytes_ / (1024 * 1024)) + " MiB)");
        }
        if (s.pages.size() < need) s.pages.resize(need);
        for (size_t i = 0; i < need; ++i) {
            if (!s.pages[i]) s.pages[i].reset(new uint8_t[page_bytes()]());
        }
        if (sink_tokens_ > 0 && !s.sink) s.sink.reset(new uint8_t[sink_bytes()]());
    }

    // ---- matmul: y[t*N + n] = dot(W[n], x[t*K]) (+ bias) ----
    bool uses_q8(const GgufMatrix& W) const {
        return q8_activations && W.data && W.K % 32 == 0 && gguf::q8_dot_supported(W.type);
    }

    // Quantize T activation rows once (Q8_0 blocks); reused by every matmul that reads the same input
    // (Q/K/V share x_norm, gate/up share x_norm). T >= kQ8PackMinT: each task quantizes one 8-token panel
    // and packs it for the 4x8 GEMM.
    void quantize_act(const float* x, int T, int64_t K, gguf::Q8ActBuffer& buf) {
        buf.resize(T, K);
        if (T == 1) {
            buf.quantize_rows(x, 0, 1);
            return;
        }
        if (T >= gguf::kQ8PackMinT) {
            pool_.run(buf.panels(), [&](int p, int) {
                buf.quantize_rows(x, p * gguf::kQ8Panel, std::min(T, (p + 1) * gguf::kQ8Panel));
                buf.pack_panel(p);
            });
            buf.mark_packed();
            return;
        }
        pool_.run(T, [&](int t, int) { buf.quantize_rows(x, t, t + 1); });
    }

    // xq: x already quantized (same rows, same K) or nullptr. Integer-quantized weights run the INT8 GEMM:
    // each weight row is decoded once per tile of up to 4 tokens (bit-identical per token to a 1-token tile,
    // so prefill chunking and batched decode never change a token's numbers).
    void matmul(const GgufMatrix& W, const float* x, int T, float* y, const std::vector<float>* bias = nullptr,
                const gguf::Q8ActBuffer* xq = nullptr) {
        const int64_t N = W.N, K = W.K;
        CpuThreadPool& active_pool = (T == 1 && use_decode_pool_) ? decode_pool_ : pool_;
        const int nthr = active_pool.size();
        int64_t chunk = std::max<int64_t>(8, (N + (int64_t)nthr * 4 - 1) / ((int64_t)nthr * 4));
        if (T > 1) chunk = std::min<int64_t>(chunk, 64); // keep the weight tile in L2 across token blocks
        const int n_tasks = (int)((N + chunk - 1) / chunk);
        constexpr int kTokBlock = 16;
        const bool has_bias = bias && !bias->empty();
        if (uses_q8(W)) {
            if (!xq || xq->T() < T || xq->K() != K) {
                quantize_act(x, T, K, actq_tmp_);
                xq = &actq_tmp_;
            }
            const gguf::Q8GemmFn gemm = T >= gguf::kQ8PackMinT ? gguf::q8_gemm_4x8_fn(W.type) : nullptr;
            if (gemm && xq->packed()) {
                // Packed GEMM: 4 weight rows x 8 tokens per kernel call, every output bit-identical to
                // q8_dot_scalar. Tasks own row chunks (multiple of 4, small enough for P/E-core balance);
                // panels run outermost so a chunk's rows stay in L2 across all panels while one 8-token
                // panel streams through L1. A ragged last tile repeats its last row (results not stored).
                const gguf::Q8ActPacked& Pk = *xq->packed();
                const int64_t want = (N + (int64_t)nthr * 8 - 1) / ((int64_t)nthr * 8);
                const int64_t gchunk = std::clamp<int64_t>((want + 3) / 4 * 4, 16, 64);
                const int g_tasks = (int)((N + gchunk - 1) / gchunk);
                const int panels = (T + gguf::kQ8Panel - 1) / gguf::kQ8Panel;
                active_pool.run(g_tasks, [&](int task, int) {
                    const int64_t n0 = (int64_t)task * gchunk, n1 = std::min(N, n0 + gchunk);
                    alignas(32) float out[4 * gguf::kQ8Panel];
                    const uint8_t* rows[4];
                    for (int p = 0; p < panels; ++p) {
                        const gguf::Q8Panel xp = Pk.panel(p);
                        const int t0 = p * gguf::kQ8Panel, nt = std::min(gguf::kQ8Panel, T - t0);
                        for (int64_t n = n0; n < n1; n += 4) {
                            const int nr = (int)std::min<int64_t>(4, n1 - n);
                            for (int i = 0; i < 4; ++i) rows[i] = W.row(n + std::min(i, nr - 1));
                            gemm(rows, xp, K, out);
                            for (int t = 0; t < nt; ++t) {
                                float* yt = y + (size_t)(t0 + t) * N + n;
                                for (int i = 0; i < nr; ++i)
                                    yt[i] = out[i * gguf::kQ8Panel + t] + (has_bias ? (*bias)[(size_t)(n + i)] : 0.0f);
                            }
                        }
                    }
                });
                return;
            }
            gguf::Q8DotFn fns[gguf::kQ8MaxTile + 1] = {nullptr};
            for (int nt = 1; nt <= gguf::kQ8MaxTile; ++nt) fns[nt] = gguf::q8_dot_fn(W.type, nt);
            const gguf::Q8ActBuffer& A = *xq;
            active_pool.run(n_tasks, [&](int task, int) {
                const int64_t n0 = (int64_t)task * chunk, n1 = std::min(N, n0 + chunk);
                gguf::Q8ActRow xs[gguf::kQ8MaxTile];
                float out[gguf::kQ8MaxTile];
                for (int tb = 0; tb < T; tb += kTokBlock) {
                    const int te = std::min(T, tb + kTokBlock);
                    for (int64_t n = n0; n < n1; ++n) {
                        const uint8_t* row = W.row(n);
                        const float b = has_bias ? (*bias)[(size_t)n] : 0.0f;
                        for (int t = tb; t < te; t += gguf::kQ8MaxTile) {
                            const int nt = std::min(gguf::kQ8MaxTile, te - t);
                            for (int i = 0; i < nt; ++i) xs[i] = A.row(t + i);
                            fns[nt](row, xs, K, out);
                            for (int i = 0; i < nt; ++i) y[(size_t)(t + i) * N + n] = out[i] + b;
                        }
                    }
                }
            });
            return;
        }
        active_pool.run(n_tasks, [&](int task, int) {
            const int64_t n0 = (int64_t)task * chunk, n1 = std::min(N, n0 + chunk);
            for (int tb = 0; tb < T; tb += kTokBlock) {
                const int te = std::min(T, tb + kTokBlock);
                for (int64_t n = n0; n < n1; ++n) {
                    const uint8_t* row = W.row(n);
                    const float b = has_bias ? (*bias)[(size_t)n] : 0.0f;
                    for (int t = tb; t < te; ++t)
                        y[(size_t)t * N + n] = gguf::vec_dot(W.type, row, x + (size_t)t * K, K) + b;
                }
            }
        });
    }

    static uint64_t read_host_avail_bytes() {
#ifdef _WIN32
        return ink::win32::available_ram_bytes();
#else
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            uint64_t avail = 0;
            while (std::fgets(line, sizeof(line), f)) {
                unsigned long long kb = 0;
                char unit[16] = {};
                if (std::sscanf(line, "MemAvailable: %llu %15s", &kb, unit) == 2 && std::strcmp(unit, "kB") == 0) {
                    avail = static_cast<uint64_t>(kb) * 1024ull;
                    break;
                }
            }
            std::fclose(f);
            if (avail > 0) return avail;
        }
        const long pages = ::sysconf(_SC_PHYS_PAGES), psz = ::sysconf(_SC_PAGE_SIZE);
        return (pages > 0 && psz > 0) ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(psz) / 2 : 0;
#endif
    }

    uint64_t compute_host_ram_envelope() const {
        if (ram_budget_gb > 0.0) return static_cast<uint64_t>(ram_budget_gb * 1e9);
        const uint64_t avail = read_host_avail_bytes();
        return avail > 0 ? (avail * 7 / 10) : (std::numeric_limits<uint64_t>::max() / 2);
    }

    // ---- Vulkan offload ----
    void init_vulkan(uint64_t host_env, int req_max_seq, int req_slots = 1) {
        vk_ids_.assign(layers.size(), VkLayerIds{});
        vk_out_ = -1;
        vk_gpu_kv_len_ = 0;
#ifdef WARPGRID_VULKAN
        vk_.reset();
        vk_pool_.reset();
        vk_tp_plan_summary_.clear();
        if (!use_vulkan && vulkan_devices.empty()) return;

        std::string single_dev_spec = vulkan_device;
        if (!vulkan_devices.empty()) {
            auto pool = std::make_unique<VkDevicePool>();
            pool->init(vulkan_devices, vulkan_budget_gb, host_env, tp_force,
                       gguf.file_size(), static_cast<uint32_t>(cfg.num_layers),
                       static_cast<uint32_t>(cfg.hidden_size), /*min_tp_gpus=*/2);
            vk_tp_plan_summary_ = pool->plan().summary;
            if (pool->num_tp_gpus() >= 2) {
                auto up_row = [&](const GgufMatrix& m) {
                    return m.data ? pool->upload_row_sharded(m.type, m.data, m.K, m.N) : -1;
                };
                auto up_col = [&](const GgufMatrix& m) {
                    return m.data ? pool->upload_col_sharded(m.type, m.data, m.K, m.N) : -1;
                };
                for (size_t l = 0; l < layers.size(); ++l) {
                    const GenericLayer& L = layers[l];
                    VkLayerIds& id = vk_ids_[l];
                    id.q = up_row(L.wq);
                    id.k = up_row(L.wk);
                    id.v = up_row(L.wv);
                    id.o = up_col(L.wo);
                    id.gate = up_row(L.w_gate);
                    id.up = up_row(L.w_up);
                    id.down = up_col(L.w_down);
                }
                vk_out_ = up_row(output);
                vk_pool_ = std::move(pool);
                if (!quiet) {
                    fprintf(stderr,
                            "[generic-vulkan-tp] %s | offloaded=%d/%d matrices (%.2f GB total, rebar=%s, dmabuf=%s)\n",
                            vk_pool_->plan().summary.c_str(), vulkan_offloaded_matrices(),
                            (int)layers.size() * 7 + 1, (double)vk_pool_->total_resident_bytes() / 1e9,
                            vk_pool_->all_rebar() ? "yes" : "partial/no",
                            vk_pool_->all_dma_buf() ? "yes" : "no");
                }
                return;
            }
            // Anti-straggler (or single-GPU spec) selected 1 GPU: release pool context and run full-resident path.
            if (!pool->plan().tp_entry_indices.empty()) {
                const uint32_t win_idx = pool->probed_topology()[pool->plan().tp_entry_indices[0]].info.index;
                single_dev_spec = std::to_string(win_idx);
                if (!quiet) {
                    fprintf(stderr, "[generic-vulkan-tp] %s -> single-GPU full-resident path on device #%u\n",
                            pool->plan().summary.c_str(), win_idx);
                }
            }
            pool.reset();
        }

        auto vk = std::make_unique<VkGgufBackend>();
        vk->init(single_dev_spec, vulkan_budget_gb, host_env);
        vk->set_weight_source(gguf.path(), gguf.raw_data(), gguf.file_size());
        if (vk_prefill_min_t > 0) vk->set_prefill_min_t(vk_prefill_min_t);

        bool has_qkv_bias = false;
        for (const auto& L : layers) {
            if (!L.bq.empty() || !L.bk.empty() || !L.bv.empty()) {
                has_qkv_bias = true;
                break;
            }
        }
        if (has_qkv_bias && kv_type == KvCacheType::Q4) {
            kv_type = KvCacheType::Q8;
            if (!quiet) {
                fprintf(stderr, "[generic-vulkan] Detected QKV-bias outlier architecture (%s): auto-upgraded KV cache to Q8 for coherence and SSD cache parity\n",
                        cfg.arch.c_str());
            }
        }
        if (vk->can_zero_copy_uma() && gguf.is_open() && gguf.raw_data() && gguf.file_size() > 0 &&
            gguf.enable_private_cow_for_gpu_import()) {
            vk->attach_host_mapping(gguf.raw_data(), gguf.file_size(), /*page_backed_mmap=*/true);
        }
        auto up = [&](const GgufMatrix& m) { return m.data ? vk->upload(m.type, m.data, m.K, m.N) : -1; };
        if (cfg.is_gemma4 && (cfg.expert_count == 128 || cfg.expert_count == 0) && !layers.empty() && req_max_seq > 0 &&
            req_slots == 1 && export_expert_profile_path.empty() && vk->supports_gemma4_resident()) {
            const int D = cfg.hidden_size;
            const int Ie = cfg.expert_ffn_length;
            const float inv_sqrt_d = 1.0f / std::sqrt((float)D);
            int max_hkv = cfg.num_kv_heads, max_hd = cfg.head_dim;
            for (const auto& L : layers) {
                max_hkv = std::max(max_hkv, L.num_kv_heads);
                max_hd = std::max(max_hd, L.head_dim);
            }
            std::vector<VkGgufBackend::Gemma4ResidentLayerDesc> gdescs;
            gdescs.reserve(layers.size());
            uint64_t kv_needed_total = 0;
            for (size_t l = 0; l < layers.size(); ++l) {
                const GenericLayer& L = layers[l];
                const std::string p = "blk." + std::to_string(l) + ".";
                const gguf::GgufTensor* t_gu = nullptr;
                const gguf::GgufTensor* t_dn = nullptr;
                uint64_t gu_bank_bytes = 0, dn_bank_bytes = 0;
                if (L.is_moe) {
                    t_gu = gguf.tensor(p + "ffn_gate_up_exps.weight");
                    t_dn = gguf.tensor(p + "ffn_down_exps.weight");
                    if (!t_gu || !t_dn || (t_gu->type != gguf::GGML_Q4_0 && t_gu->type != gguf::GGML_Q2_K) || t_dn->type != gguf::GGML_Q4_0) break;
                    gu_bank_bytes = 32ull * (uint64_t)(2 * Ie) * t_gu->row_size();
                    dn_bank_bytes = 64ull * (uint64_t)D * t_dn->row_size();
                }
                auto next_pow2_u64 = [](uint64_t v) {
                    uint64_t p = 1;
                    while (p < v) p <<= 1;
                    return p;
                };
                const uint64_t kv_dim_l = (uint64_t)L.num_kv_heads * (uint64_t)L.head_dim;
                const uint64_t kv_slots = (L.is_swa && L.sliding_window > 0)
                    ? next_pow2_u64((uint64_t)L.sliding_window + 64ull)
                    : (uint64_t)req_max_seq;
                const uint64_t kv_bytes_l = L.has_kv
                    ? (2ull * kv_slots * warpgrid::vulkan::kv_token_bytes(warpgrid::vulkan::VkKvFmt::Q4, kv_dim_l))
                    : 0ull;
                uint64_t dense_bytes = 0;
                for (const GgufMatrix* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down, &L.ffn_gate_inp, &L.inp_gate, &L.ple_proj})
                    if (w->data) dense_bytes += (uint64_t)w->N * w->row_bytes;
                const uint64_t layer_total = dense_bytes + 4ull * gu_bank_bytes + 2ull * dn_bank_bytes + kv_bytes_l + (4ull << 20);
                if (vk->remaining_bytes() < layer_total + kv_needed_total) break;

                VkGgufBackend::Gemma4ResidentLayerDesc gd;
                gd.is_moe = L.is_moe;
                gd.has_kv = L.has_kv;
                gd.kv_source = L.kv_source;
                gd.wq = up(L.wq);
                gd.wk = L.has_kv ? up(L.wk) : -1;
                gd.wv = (L.has_kv && L.has_v_proj) ? up(L.wv) : -1;
                gd.wo = up(L.wo);
                gd.wg = up(L.w_gate);
                gd.wu = up(L.w_up);
                gd.wd = up(L.w_down);
                gd.attn_norm = vk->upload_vec(L.attn_norm);
                gd.post_attn_norm = vk->upload_vec(L.post_attn_norm);
                gd.q_norm = vk->upload_vec(L.q_norm);
                gd.k_norm = L.has_kv ? vk->upload_vec(L.k_norm) : -1;
                gd.ffn_norm = vk->upload_vec(L.ffn_norm);
                gd.post_ffn_norm = vk->upload_vec(L.post_ffw_norm);
                if (cfg.ple_dim > 0 && L.inp_gate.data && L.ple_proj.data && !L.post_norm.empty()) {
                    gd.inp_gate = up(L.inp_gate);
                    gd.ple_proj = up(L.ple_proj);
                    gd.post_norm = vk->upload_vec(L.post_norm);
                }
                bool banks_ok = true;
                if (L.is_moe) {
                    gd.wrouter = up(L.ffn_gate_inp);
                    gd.post_ffn_norm_1 = vk->upload_vec(L.post_ffw_norm_1);
                    gd.pre_ffn_norm_2 = vk->upload_vec(L.pre_ffw_norm_2);
                    gd.post_ffn_norm_2 = vk->upload_vec(L.post_ffw_norm_2);
                    std::vector<float> rscale((size_t)D, inv_sqrt_d);
                    if ((int)L.ffn_gate_inp_s.size() == D) {
                        for (int d = 0; d < D; ++d) rscale[(size_t)d] *= L.ffn_gate_inp_s[(size_t)d];
                    }
                    gd.router_scale = vk->upload_vec(rscale);
                    std::vector<float> dscale((size_t)cfg.expert_count, 1.0f);
                    if ((int)L.ffn_down_exps_s.size() == cfg.expert_count) dscale = L.ffn_down_exps_s;
                    gd.down_exps_scale = vk->upload_vec(dscale);
                    const uint8_t* p_gu = t_gu->data;
                    const uint8_t* p_dn = t_dn->data;
                    for (int b = 0; b < 4; ++b) {
                        gd.gu_banks[b] = vk->upload_raw_buf(p_gu + (uint64_t)b * gu_bank_bytes, gu_bank_bytes);
                        if (gd.gu_banks[b] < 0) banks_ok = false;
                    }
                    for (int b = 0; b < 2; ++b) {
                        gd.dn_banks[b] = vk->upload_raw_buf(p_dn + (uint64_t)b * dn_bank_bytes, dn_bank_bytes);
                        if (gd.dn_banks[b] < 0) banks_ok = false;
                    }
                    gd.gu_is_q2_k = (t_gu->type == gguf::GGML_Q2_K);
                }
                gd.num_kv_heads = L.num_kv_heads;
                gd.head_dim = L.head_dim;
                gd.rope_dim = L.rope_dim;
                gd.sliding_window = L.sliding_window;
                gd.is_swa = L.is_swa;
                gd.layer_output_scale = L.layer_output_scale;
                if (!banks_ok || gd.wq < 0 || (L.has_kv && gd.wk < 0) || gd.wo < 0 || gd.wg < 0 || gd.wu < 0 || gd.wd < 0 ||
                    (L.is_moe && gd.wrouter < 0)) break;
                gdescs.push_back(gd);
                kv_needed_total += kv_bytes_l;
            }
            if (!gdescs.empty() && gdescs.size() < layers.size()) {
                size_t cut = gdescs.size();
                for (size_t l = cut; l < layers.size(); ++l) {
                    if (!layers[l].has_kv && layers[l].kv_source >= 0 && (size_t)layers[l].kv_source < cut) {
                        cut = (size_t)layers[l].kv_source;
                    }
                }
                gdescs.resize(cut);
            }
            if (!gdescs.empty()) {
                int out_norm_id = -1;
                if (gdescs.size() == layers.size()) {
                    const uint64_t head_est = output.data ? (uint64_t)output.N * output.row_bytes : 0;
                    if (vk->remaining_bytes() >= head_est + kv_needed_total + (4ull << 20)) {
                        vk_out_ = up(output);
                        if (vk_out_ >= 0) out_norm_id = vk->upload_vec(output_norm);
                    }
                }
                VkGgufBackend::Gemma4ResidentConfig gc;
                gc.hidden_size = cfg.hidden_size;
                gc.intermediate_size = cfg.intermediate_size;
                gc.expert_intermediate = cfg.expert_ffn_length;
                gc.num_heads = cfg.num_heads;
                gc.num_experts = cfg.expert_count;
                gc.num_experts_used = cfg.expert_used_count;
                gc.max_kv_heads = max_hkv;
                gc.max_head_dim = max_hd;
                gc.max_kv_seq = req_max_seq;
                gc.sliding_window = cfg.sliding_window_size > 0 ? cfg.sliding_window_size : 1024;
                gc.vocab_size = cfg.vocab_size;
                gc.num_layers = cfg.num_layers;
                gc.ple_dim = cfg.ple_dim;
                gc.rms_eps = cfg.rms_eps;
                gc.final_logit_softcapping = cfg.final_logit_softcapping;
                const int n_g4 = vk->setup_resident_gemma4(gc, gdescs, rope_swa.inv_freq, rope.inv_freq, out_norm_id, vk_out_);
                if (n_g4 > 0) {
                    vk_ = std::move(vk);
                    if (!quiet) {
                        fprintf(stderr,
                                "[generic-vulkan] Gemma-4 %s resident: %d/%d layers%s (1 submit/token, Q4 KV %dctx, %.2f GiB alloc)\n",
                                cfg.expert_count > 0 ? "MoE" : "Dense",
                                n_g4, (int)layers.size(), vk_->resident_gemma4_has_head() ? "+head" : "",
                                req_max_seq, (double)vk_->allocated_bytes() / (1024.0 * 1024.0 * 1024.0));
                    }
                    return;
                }
            }
        }

        // Layers first (every layer gains), reserving GPU KV room for dense resident layers before spending
        // the last bytes of budget on tail projections so full-layer 1-submit/token residency activates cleanly.
        const uint64_t kvd = (uint64_t)cfg.num_kv_heads * (uint64_t)cfg.head_dim;
        int gpu_kv_seq = 0;
        uint64_t kv_per_layer = 0;
        warpgrid::vulkan::VkKvFmt gpu_kv_fmt = warpgrid::vulkan::VkKvFmt::F32;
        auto layer_weight_bytes = [](const GenericLayer& L) {
            uint64_t b = 0;
            for (const GgufMatrix* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down})
                if (w->data) b += (uint64_t)w->N * w->row_bytes;
            return b;
        };
        size_t chosen_kl = 0;
        if (!cfg.is_mla && !cfg.is_gemma4 && cfg.expert_count == 0 && !layers.empty() && kvd > 0 && req_max_seq > 0 &&
            cfg.head_dim % 4 == 0 && cfg.head_dim <= 256) {
            const bool can_quant = (cfg.head_dim % (int)warpgrid::vulkan::spirv::kKvQuantBlockElems) == 0;
            const std::vector<warpgrid::vulkan::VkKvFmt> candidates = vkb::resident_kv_candidates(
                can_quant, kv_type == KvCacheType::Q4, kv_type == KvCacheType::Q8, vulkan_kv_fp16, kvd % 2 == 0, has_qkv_bias);
            // Measure how many dense layers (+ LM head) fit purely as weights so KV residency prefers keeping
            // all max_w_layers (+ head) resident first, and never cannibalizes > 4 GPU layers into CPU fallback.
            std::vector<uint64_t> prefix_w(layers.size() + 1, 0);
            size_t max_w_layers = 0;
            for (size_t l = 0; l < layers.size(); ++l) {
                const GenericLayer& L = layers[l];
                const uint64_t lw = layer_weight_bytes(L);
                prefix_w[l + 1] = prefix_w[l] + lw;
                if (prefix_w[l + 1] <= vk->remaining_bytes()) max_w_layers = l + 1;
            }
            const uint64_t head_w_est = output.data ? (uint64_t)output.N * output.row_bytes : 0;
            auto try_pick = [&](size_t keep_layers, uint64_t extra_w) -> bool {
                if (keep_layers == 0) return false;
                const uint64_t need_w = prefix_w[keep_layers] + extra_w;
                if (vk->remaining_bytes() <= need_w + (4ull << 20)) return false;
                const uint64_t headroom = vk->remaining_bytes() - need_w - (4ull << 20);
                for (auto cand : candidates) {
                    const uint64_t one_tok_one_buf = warpgrid::vulkan::kv_token_bytes(cand, kvd);
                    const uint64_t kv_cap_budget =
                        vkb::resident_kv_budget(cand, vk->shares_host_ram(), vk->budget_bytes(), headroom, need_w);
                    const uint64_t kv_one_bytes = (uint64_t)req_max_seq * one_tok_one_buf;
                    const uint64_t total_kv_bytes = (uint64_t)keep_layers * 2ull * kv_one_bytes;
                    if (kv_one_bytes <= vk->device_info().max_storage_buffer_range && total_kv_bytes <= kv_cap_budget) {
                        gpu_kv_fmt = cand;
                        gpu_kv_seq = req_max_seq;
                        kv_per_layer = 2ull * kv_one_bytes;
                        return true;
                    }
                }
                return false;
            };
            // Budget partial resident layers: search downward from max_w_layers to prevent the
            // 32/32 -> 0/32 all-or-nothing cliff, prioritizing offloading the LM head when all layers fit.
            bool picked = false;
            for (size_t kl = max_w_layers; kl >= 1; --kl) {
                const uint64_t extra = (kl == layers.size()) ? head_w_est : 0ull;
                if (try_pick(kl, extra)) {
                    picked = true;
                    chosen_kl = kl;
                    break;
                }
            }
            if (!picked) {
                for (size_t kl = max_w_layers; kl >= 1; --kl) {
                    if (try_pick(kl, 0ull)) {
                        picked = true;
                        chosen_kl = kl;
                        break;
                    }
                }
            }
        }
        uint64_t kv_reserved = 0;
        const size_t upload_limit = (chosen_kl > 0) ? chosen_kl : layers.size();
        for (size_t l = 0; l < layers.size(); ++l) {
            if (chosen_kl > 0 && l >= upload_limit && kv_reserved > 0) break;
            const GenericLayer& L = layers[l];
            VkLayerIds& id = vk_ids_[l];
            // Check if keeping KV headroom for already-resident layers + this layer fits.
            const bool want_res = (kv_per_layer > 0 && !L.is_moe && (l == 0 || kv_reserved == l * kv_per_layer));
            const uint64_t layer_w_est = layer_weight_bytes(L);
            if (want_res && vk->remaining_bytes() >= layer_w_est + kv_reserved + kv_per_layer + (1ull << 20)) {
                id.q = up(L.wq); id.k = up(L.wk); id.v = up(L.wv); id.o = up(L.wo);
                id.gate = up(L.w_gate); id.up = up(L.w_up); id.down = up(L.w_down);
                if (id.q >= 0 && id.k >= 0 && id.v >= 0 && id.o >= 0 && id.gate >= 0 && id.up >= 0 && id.down >= 0) {
                    kv_reserved += kv_per_layer;
                }
            } else if (kv_reserved == 0) {
                id.q = up(L.wq); id.k = up(L.wk); id.v = up(L.wv); id.o = up(L.wo);
                id.gate = up(L.w_gate); id.up = up(L.w_up); id.down = up(L.w_down);
            } else {
                // Stop uploading partial tail weights so KV buffers for [0..l-1] fit cleanly inside budget.
                break;
            }
        }
        const uint64_t head_est = output.data ? (uint64_t)output.N * output.row_bytes : 0;
        if (vk->remaining_bytes() >= head_est + kv_reserved + (1ull << 20)) {
            vk_out_ = up(output);
        }
        int vk_moe_experts = 0;
        int vk_moe_total = 0;
        if (cfg.expert_count > 0 && kv_reserved == 0) {
            for (size_t l = 0; l < layers.size(); ++l) {
                const GenericLayer& L = layers[l];
                if (!L.is_moe || L.exp_gate.empty()) continue;
                VkLayerIds& id = vk_ids_[l];
                const int E = (int)L.exp_gate.size();
                id.exp_gate.assign((size_t)E, -1);
                id.exp_up.assign((size_t)E, -1);
                id.exp_down.assign((size_t)E, -1);
                vk_moe_total += E;
                for (int e = 0; e < E; ++e) {
                    if (!L.exp_gate[(size_t)e].data || !L.exp_up[(size_t)e].data || !L.exp_down[(size_t)e].data) continue;
                    const uint64_t eb = (uint64_t)L.exp_gate[(size_t)e].N * L.exp_gate[(size_t)e].row_bytes +
                                        (uint64_t)L.exp_up[(size_t)e].N * L.exp_up[(size_t)e].row_bytes +
                                        (uint64_t)L.exp_down[(size_t)e].N * L.exp_down[(size_t)e].row_bytes;
                    if (vk->remaining_bytes() < eb + (32ull << 20)) break;
                    const int ig = up(L.exp_gate[(size_t)e]);
                    const int iu = up(L.exp_up[(size_t)e]);
                    const int idn = up(L.exp_down[(size_t)e]);
                    if (ig >= 0 && iu >= 0 && idn >= 0) {
                        id.exp_gate[(size_t)e] = ig;
                        id.exp_up[(size_t)e] = iu;
                        id.exp_down[(size_t)e] = idn;
                        ++vk_moe_experts;
                    } else {
                        break;
                    }
                }
            }
            if (!quiet && vk_moe_total > 0) {
                fprintf(stderr, "[generic-vulkan] MoE experts offloaded to GPU: %d/%d (%.2f GiB alloc)\n",
                        vk_moe_experts, vk_moe_total, (double)vk->allocated_bytes() / (1024.0 * 1024.0 * 1024.0));
            }
        }
        // Set up full-layer GPU residency (1 submit/token, zero intermediate CPU round-trips) for dense prefix layers.
        int n_res = 0;
        if (!cfg.is_mla && cfg.expert_count == 0 && !layers.empty() && gpu_kv_seq > 0) {
            std::vector<VkGgufBackend::ResidentLayerDesc> rdescs(layers.size());
            for (size_t l = 0; l < layers.size(); ++l) {
                const GenericLayer& L = layers[l];
                const VkLayerIds& id = vk_ids_[l];
                if (L.is_moe || id.q < 0 || id.k < 0 || id.v < 0 || id.o < 0 || id.gate < 0 || id.up < 0 || id.down < 0)
                    break;
                auto& rd = rdescs[l];
                rd.wq = id.q; rd.wk = id.k; rd.wv = id.v; rd.wo = id.o;
                rd.wg = id.gate; rd.wu = id.up; rd.wd = id.down;
                rd.attn_norm = vk->upload_vec(L.attn_norm);
                rd.ffn_norm = vk->upload_vec(L.ffn_norm);
                if (!L.bq.empty()) rd.bq = vk->upload_vec(L.bq);
                if (!L.bk.empty()) rd.bk = vk->upload_vec(L.bk);
                if (!L.bv.empty()) rd.bv = vk->upload_vec(L.bv);
                if (!L.q_norm.empty()) rd.q_norm = vk->upload_vec(L.q_norm);
                if (!L.k_norm.empty()) rd.k_norm = vk->upload_vec(L.k_norm);
            }
            int out_norm_id = (vk_out_ >= 0) ? vk->upload_vec(output_norm) : -1;
            VkGgufBackend::ResidentConfig rc;
            rc.hidden_size = cfg.hidden_size;
            rc.intermediate_size = cfg.intermediate_size;
            rc.num_heads = cfg.num_heads;
            rc.num_kv_heads = cfg.num_kv_heads;
            rc.head_dim = cfg.head_dim;
            rc.rope_dim = cfg.rope_dim;
            rc.rope_neox = cfg.rope_neox;
            rc.rope_mscale = rope.mscale;
            rc.no_rope_layer_step = cfg.no_rope_layer_step;
            rc.sliding_window = cfg.sliding_window_size;
            rc.rms_eps = cfg.rms_eps;
            rc.vocab_size = cfg.vocab_size;
            rc.max_kv_seq = gpu_kv_seq;
            rc.kv_fmt = gpu_kv_fmt;
            rc.has_qkv_bias = has_qkv_bias;
            n_res = vk->setup_resident(rc, rdescs, rope.inv_freq, out_norm_id, vk_out_);
        }
        vk_ = std::move(vk);
        if (!quiet) {
            fprintf(stderr,
                    "[generic-vulkan] device=%s offloaded=%d/%d matrices (zero_copy=%d), resident=%d/%d layers%s "
                    "(kv=%s %dctx, %.2f GB total: %.2f GB zero-copy + %.2f GB alloc)\n",
                    vk_->device_name().c_str(), vulkan_offloaded_matrices(), (int)layers.size() * 7 + 1,
                    vk_->zero_copy_matrices(), n_res, (int)layers.size(), vk_->resident_has_head() ? "+head" : "",
                    warpgrid::vulkan::kv_fmt_name(vk_->resident_kv_fmt()), vk_->resident_max_seq(),
                    (double)vk_->resident_bytes() / 1e9, (double)vk_->zero_copy_bytes() / 1e9,
                    (double)vk_->allocated_bytes() / 1e9);
        }
#else
        (void)host_env;
        (void)req_max_seq;
        if (use_vulkan || !vulkan_devices.empty()) {
            throw std::runtime_error("this build has no Vulkan backend: rebuild with `make NO_CUDA=1 VULKAN=1` to use --vulkan");
        }
#endif
    }

    // ---- C99 Accelerator / NPU plugin offload ----
    void init_plugin(uint64_t host_env) {
        plugin_ids_.assign(layers.size(), VkLayerIds{});
        plugin_out_ = -1;
        plugin_.reset();
        if (plugin_path.empty()) return;
        auto pl = std::make_unique<AcceleratorPlugin>();
        pl->load(plugin_path, plugin_config, host_env);
        auto up_if = [&](const GgufMatrix& m, int vk_id) -> int {
            if (!m.data || vk_id >= 0) return -1;
            const size_t raw_bytes = (size_t)m.N * (size_t)m.row_bytes;
            return pl->upload_matrix(m.type, m.data, raw_bytes, m.K, m.N);
        };
        for (size_t l = 0; l < layers.size(); ++l) {
            const GenericLayer& L = layers[l];
            const VkLayerIds& vid = vk_ids_[l];
            VkLayerIds& pid = plugin_ids_[l];
            pid.q = up_if(L.wq, vid.q);
            pid.k = up_if(L.wk, vid.k);
            pid.v = up_if(L.wv, vid.v);
            pid.o = up_if(L.wo, vid.o);
            pid.gate = up_if(L.w_gate, vid.gate);
            pid.up = up_if(L.w_up, vid.up);
            pid.down = up_if(L.w_down, vid.down);
        }
        plugin_out_ = up_if(output, vk_out_);
        plugin_ = std::move(pl);
        if (!quiet) {
            fprintf(stderr,
                    "[generic-plugin] loaded '%s' (vendor=%s, caps=0x%x, min_prefill_t=%d) | offloaded=%d/%d matrices\n",
                    plugin_->info().name, plugin_->info().vendor, plugin_->info().caps, plugin_->min_prefill_t(),
                    plugin_offloaded_matrices(), (int)layers.size() * 7 + 1);
        }
    }

    // y = W x for T tokens: on the Vulkan device(s) when W is resident there (vk_id >= 0),
    // else on the optional C99 Accelerator/NPU plugin when enabled for this T, else the CPU matmul.
    void project(const GgufMatrix& W, int vk_id, const float* x, int T, float* y, const std::vector<float>* bias = nullptr,
                 const gguf::Q8ActBuffer* xq = nullptr, int plugin_id = -1) {
#ifdef WARPGRID_VULKAN
        if (vk_pool_ && vk_id >= 0) {
            vk_pool_->matmul(vk_id, x, T, y, bias);
            return;
        }
        if (vk_ && vk_id >= 0) {
            vk_->matmul(vk_id, x, T, y, bias);
            return;
        }
#endif
        (void)vk_id;
        if (plugin_ && plugin_id >= 0 && plugin_->should_offload(T)) {
            if (plugin_->matmul(plugin_id, x, T, y, bias)) return;
        }
        matmul(W, x, T, y, bias, xq);
    }

    // n projections (Q/K/V or gate/up) of the same x: one fused Vulkan submit when all are resident, else
    // per-matrix (CPU ones share one quantized activation buffer).
    void project_group(int n, const GgufMatrix* const* W, const int* vk_id, const float* x, int T, int64_t K,
                       float* const* y, const std::vector<float>* const* bias, const int* plugin_id = nullptr) {
#ifdef WARPGRID_VULKAN
        bool all = vk_ != nullptr;
        for (int i = 0; i < n; ++i) all = all && vk_id[i] >= 0;
        if (all) {
            vk_->matmul_group(vk_id, n, x, T, y, bias);
            return;
        }
#endif
        bool q8 = false;
        for (int i = 0; i < n; ++i) {
            const bool on_plugin = (plugin_ && plugin_id && plugin_id[i] >= 0 && plugin_->should_offload(T));
            q8 = q8 || (vk_id[i] < 0 && !on_plugin && uses_q8(*W[i]));
        }
        if (q8) quantize_act(x, T, K, actq_);
        for (int i = 0; i < n; ++i) {
            project(*W[i], vk_id[i], x, T, y[i], bias[i], q8 ? &actq_ : nullptr, plugin_id ? plugin_id[i] : -1);
        }
    }

    void store_kv_row(const float* src, uint8_t* dst, int kv, int pos, int layer = -1) const {
        const int dim = (layer >= 0 && (size_t)layer < layer_kv_dim_.size()) ? layer_kv_dim_[(size_t)layer] : kv_dim_eff_;
        gguf::quantize_row(kv_row_type_at(kv, pos, layer), src, dst, dim);
    }

    void dequant_kv_row(const uint8_t* src, float* dst, int kv, int pos, int layer = -1) const {
        const int dim = (layer >= 0 && (size_t)layer < layer_kv_dim_.size()) ? layer_kv_dim_[(size_t)layer] : kv_dim_eff_;
        const uint32_t type = kv_row_type_at(kv, pos, layer);
#if WG_GGUF_AVX2 && defined(__F16C__)
        if (type == gguf::GGML_F16) {
            int i = 0;
            for (; i + 8 <= dim; i += 8)
                _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * i))));
            for (; i < dim; ++i) dst[i] = gguf::rd_f16(src + 2 * i);
            return;
        }
#endif
        gguf::dequant_row(type, src, dst, dim);
    }

    void attention(int layer, const int32_t* slots, const int32_t* pos, int T) {
        const GenericLayer& L = layers[(size_t)layer];
        const int Hq = cfg.num_heads, Hkv = L.num_kv_heads, hd = L.head_dim, G = Hq / Hkv;
        const float scale = (cfg.attn_scale > 0.0f) ? cfg.attn_scale : (1.0f / std::sqrt((float)hd));
        CpuThreadPool& active_pool = (T == 1 && use_decode_pool_) ? decode_pool_ : pool_;
        const int nthr = active_pool.size();
        const int window = L.sliding_window;
        auto first_key = [window](int p) { return window > 0 ? std::max(0, p + 1 - window) : 0; };
        int max_len = 0;
        for (int t = 0; t < T; ++t) max_len = std::max(max_len, pos[t] + 1 - first_key(pos[t]));
        int nsplit = 1;
        if (T * Hkv < nthr * 2 && max_len > attn_split_min_len) {
            nsplit = std::min((nthr * 2 + T * Hkv - 1) / (T * Hkv), (max_len + attn_split_min_len - 1) / attn_split_min_len);
            nsplit = std::max(1, nsplit);
        }
        const size_t part_stride = (size_t)G * (hd + 2); // per task: G x (m, l, o[hd])
        const int n_tasks = T * Hkv * nsplit;
        if (nsplit > 1) part_.resize((size_t)n_tasks * part_stride);
        if ((int)thr_scores_.size() < nthr) thr_scores_.resize((size_t)nthr);
        if ((int)thr_vrow_.size() < nthr) thr_vrow_.resize((size_t)nthr);
        if ((int)thr_ml_.size() < nthr) thr_ml_.resize((size_t)nthr);

        active_pool.run(n_tasks, [&](int task, int tid) {
            const int split = task % nsplit;
            const int kvh = (task / nsplit) % Hkv;
            const int t = task / (nsplit * Hkv);
            const int lo = first_key(pos[t]);
            const int len = pos[t] + 1 - lo;
            const int span = (len + nsplit - 1) / nsplit;
            const int s0 = std::min(len, split * span);
            const int j0 = lo + s0, j1 = lo + std::min(len, s0 + span);
            const int n = j1 - j0;
            const int slot = slots[t];
            auto& sc = thr_scores_[(size_t)tid];
            auto& vrow = thr_vrow_[(size_t)tid];
            if (sc.size() < (size_t)G * (size_t)std::max(n, 1)) sc.resize((size_t)G * (size_t)std::max(n, 1));
            if (vrow.size() < (size_t)hd) vrow.resize((size_t)hd);
            const float* qbase = q_.data() + (size_t)t * Hq * hd + (size_t)kvh * G * hd;
            auto& ml = thr_ml_[(size_t)tid];
            if (ml.size() < (size_t)G * 2) ml.resize((size_t)G * 2);
            float* mm = ml.data();
            float* ll = ml.data() + G;
            for (int g = 0; g < G; ++g) mm[g] = -std::numeric_limits<float>::infinity();
            const int kv_layer = L.kv_source;
            for (int j = 0; j < n; ++j) {
                const uint8_t* krow = kv_row(slot, kv_layer, 0, j0 + j, kvh);
                const uint32_t ktype = kv_row_type_at(0, j0 + j, kv_layer);
                for (int g = 0; g < G; ++g) {
                    float s = gguf::vec_dot(ktype, krow, qbase + (size_t)g * hd, hd) * scale;
                    sc[(size_t)g * n + j] = s;
                    mm[g] = std::max(mm[g], s);
                }
            }
            float* out = nullptr;
            float* att_out = att_.data() + (size_t)t * Hq * hd + (size_t)kvh * G * hd;
            float* part = nsplit > 1 ? part_.data() + (size_t)task * part_stride : nullptr;
            for (int g = 0; g < G; ++g) {
                out = part ? part + (size_t)g * (hd + 2) + 2 : att_out + (size_t)g * hd;
                std::fill(out, out + hd, 0.0f);
                double l = 0.0;
                for (int j = 0; j < n; ++j) {
                    float p = std::exp(sc[(size_t)g * n + j] - mm[g]);
                    sc[(size_t)g * n + j] = p;
                    l += p;
                }
                ll[g] = (float)l;
            }
            for (int j = 0; j < n; ++j) {
                dequant_kv_row(kv_row(slot, kv_layer, 1, j0 + j, kvh), vrow.data(), 1, j0 + j, kv_layer);
                for (int g = 0; g < G; ++g) {
                    float p = sc[(size_t)g * n + j];
                    out = part ? part + (size_t)g * (hd + 2) + 2 : att_out + (size_t)g * hd;
                    for (int d = 0; d < hd; ++d) out[d] += p * vrow[(size_t)d];
                }
            }
            for (int g = 0; g < G; ++g) {
                if (part) {
                    part[(size_t)g * (hd + 2)] = mm[g];
                    part[(size_t)g * (hd + 2) + 1] = ll[g];
                } else {
                    float inv = ll[g] > 0.0f ? 1.0f / ll[g] : 0.0f;
                    out = att_out + (size_t)g * hd;
                    for (int d = 0; d < hd; ++d) out[d] *= inv;
                }
            }
        });

        if (nsplit > 1) {
            // Combine split partials: O = sum_i e^{m_i - M} o_i / sum_i e^{m_i - M} l_i
            for (int t = 0; t < T; ++t) {
                for (int kvh = 0; kvh < Hkv; ++kvh) {
                    for (int g = 0; g < G; ++g) {
                        float M = -std::numeric_limits<float>::infinity();
                        for (int s = 0; s < nsplit; ++s) {
                            const float* p = part_.data() + ((size_t)(t * Hkv + kvh) * nsplit + s) * part_stride + (size_t)g * (hd + 2);
                            if (p[1] > 0.0f) M = std::max(M, p[0]);
                        }
                        float* out = att_.data() + (size_t)t * Hq * hd + ((size_t)kvh * G + g) * hd;
                        std::fill(out, out + hd, 0.0f);
                        double L = 0.0;
                        for (int s = 0; s < nsplit; ++s) {
                            const float* p = part_.data() + ((size_t)(t * Hkv + kvh) * nsplit + s) * part_stride + (size_t)g * (hd + 2);
                            if (p[1] <= 0.0f) continue;
                            float w = std::exp(p[0] - M);
                            L += (double)w * p[1];
                            for (int d = 0; d < hd; ++d) out[d] += w * p[2 + d];
                        }
                        float inv = L > 0.0 ? (float)(1.0 / L) : 0.0f;
                        for (int d = 0; d < hd; ++d) out[d] *= inv;
                    }
                }
            }
        }
    }

    // ---- Multi-head Latent Attention (MLA: DeepSeek-V2/V3/R1) ----
    // Decode (T == 1) and fallback path: Weight Absorption in latent space (zero per-position K/V decompression).
    // Absorbs W_UK[h]^T into q_nope[h], scores directly against compressed cache rows [c_KV || k_pe], accumulates
    // o_latent[h] = sum_j p[j] * c_KV[j], and projects ONCE per head through W_UV[h].
    void attention_mla_absorbed(int layer, const int32_t* slots, const int32_t* pos, int T) {
        const GenericLayer& L = layers[(size_t)layer];
        const int Hq = cfg.num_heads;
        const int d_c = cfg.kv_lora_rank;
        const int d_nope = cfg.qk_nope_head_dim;
        const int d_rope = cfg.qk_rope_head_dim;
        const int d_k = cfg.head_dim; // d_nope + d_rope
        const int d_v = cfg.v_head_dim;
        const int d_lat = d_c + d_rope;
        const float scale = 1.0f / std::sqrt((float)d_k);
        const int window = cfg.sliding_window_size;
        auto first_key = [window](int p) { return window > 0 ? std::max(0, p + 1 - window) : 0; };

        const bool combined_kvb = L.wkv_b.data != nullptr;
        const uint32_t uk_type = combined_kvb ? L.wkv_b.type : L.wk_b.type;
        const uint32_t uv_type = combined_kvb ? L.wkv_b.type : L.wv_b.type;
        auto uk_row = [&](int h, int i) -> const uint8_t* {
            return combined_kvb ? L.wkv_b.row((int64_t)h * (d_nope + d_v) + i)
                                : L.wk_b.row((int64_t)h * d_nope + i);
        };
        auto uv_row = [&](int h, int d) -> const uint8_t* {
            return combined_kvb ? L.wkv_b.row((int64_t)h * (d_nope + d_v) + d_nope + d)
                                : L.wv_b.row((int64_t)h * d_v + d);
        };

        CpuThreadPool& active_pool = (T == 1 && use_decode_pool_) ? decode_pool_ : pool_;
        const int nthr = active_pool.size();
        if ((int)thr_scores_.size() < nthr) thr_scores_.resize((size_t)nthr);
        if ((int)thr_vrow_.size() < nthr) thr_vrow_.resize((size_t)nthr);
        if ((int)thr_ml_.size() < nthr) thr_ml_.resize((size_t)nthr);

        active_pool.run(T * Hq, [&](int task, int tid) {
            const int t = task / Hq;
            const int h = task % Hq;
            const int slot = slots[t];
            const int lo = first_key(pos[t]);
            const int n = pos[t] + 1 - lo;
            auto& sc = thr_scores_[(size_t)tid];
            auto& lat_f = thr_vrow_[(size_t)tid];
            if (sc.size() < (size_t)std::max(n, 1)) sc.resize((size_t)std::max(n, 1));
            if (lat_f.size() < (size_t)d_lat) lat_f.resize((size_t)d_lat);

            // 1) Absorb W_UK[h]^T into q_nope[t, h] -> q_abs_full = [W_UK[h]^T * q_nope || q_pe] (dim d_c + d_rope)
            std::vector<float> q_abs_full((size_t)d_lat, 0.0f);
            std::vector<float> wbuf((size_t)std::max(d_c, d_v));
            const float* q_nope = q_.data() + ((size_t)t * Hq + h) * d_k;
            const float* q_pe = q_nope + d_nope;
            for (int i = 0; i < d_nope; ++i) {
                gguf::dequant_row(uk_type, uk_row(h, i), wbuf.data(), d_c);
                const float qv = q_nope[i];
                for (int r = 0; r < d_c; ++r) q_abs_full[(size_t)r] += qv * wbuf[(size_t)r];
            }
            for (int r = 0; r < d_rope; ++r) q_abs_full[(size_t)(d_c + r)] = q_pe[r];

            // 2) Score directly against compressed latent cache rows [c_KV || k_pe]
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < n; ++j) {
                const int jp = lo + j;
                const uint8_t* lptr = kv_row(slot, layer, 0, jp, 0);
                const uint32_t ltype = kv_row_type_at(0, jp);
                float s = gguf::vec_dot(ltype, lptr, q_abs_full.data(), d_lat) * scale;
                sc[(size_t)j] = s;
                mx = std::max(mx, s);
            }

            // 3) Softmax
            double lsum = 0.0;
            for (int j = 0; j < n; ++j) {
                float p = std::exp(sc[(size_t)j] - mx);
                sc[(size_t)j] = p;
                lsum += p;
            }
            const float inv = lsum > 0.0 ? (float)(1.0 / lsum) : 0.0f;
            for (int j = 0; j < n; ++j) sc[(size_t)j] *= inv;

            // 4) Accumulate weighted latent state o_lat[h] = sum_j p[j] * c_KV[j] (dim d_c)
            std::vector<float> o_lat((size_t)d_c, 0.0f);
            for (int j = 0; j < n; ++j) {
                const int jp = lo + j;
                dequant_kv_row(kv_row(slot, layer, 0, jp, 0), lat_f.data(), 0, jp);
                const float p = sc[(size_t)j];
                for (int r = 0; r < d_c; ++r) o_lat[(size_t)r] += p * lat_f[(size_t)r];
            }

            // 5) Project ONCE per head through W_UV[h] -> att_out (dim d_v)
            float* att_out = att_.data() + ((size_t)t * Hq + h) * d_v;
            if (!combined_kvb && L.wv_b_transposed) {
                std::fill(att_out, att_out + d_v, 0.0f);
                for (int r = 0; r < d_c; ++r) {
                    gguf::dequant_row(uv_type, L.wv_b.row((int64_t)h * d_c + r), wbuf.data(), d_v);
                    const float ol = o_lat[(size_t)r];
                    for (int d = 0; d < d_v; ++d) att_out[d] += ol * wbuf[(size_t)d];
                }
            } else {
                for (int d = 0; d < d_v; ++d) {
                    att_out[d] = gguf::vec_dot(uv_type, uv_row(h, d), o_lat.data(), d_c);
                }
            }
        });
    }

    // Prefill path (T > 1, single slot, bounded span): expands cached c_KV through W_KV_B in batched matmul.
    void attention_mla_expanded(int layer, const int32_t* slots, const int32_t* pos, int T) {
        const GenericLayer& L = layers[(size_t)layer];
        const int Hq = cfg.num_heads;
        const int d_c = cfg.kv_lora_rank;
        const int d_nope = cfg.qk_nope_head_dim;
        const int d_rope = cfg.qk_rope_head_dim;
        const int d_k = cfg.head_dim;
        const int d_v = cfg.v_head_dim;
        const int d_lat = d_c + d_rope;
        const float scale = 1.0f / std::sqrt((float)d_k);
        const int window = cfg.sliding_window_size;
        auto first_key = [window](int p) { return window > 0 ? std::max(0, p + 1 - window) : 0; };

        const int slot = slots[0];
        int min_lo = first_key(pos[0]), max_p = pos[0];
        for (int t = 1; t < T; ++t) {
            min_lo = std::min(min_lo, first_key(pos[t]));
            max_p = std::max(max_p, pos[t]);
        }
        const int n_pos = max_p - min_lo + 1;

        std::vector<float> c_kv_all((size_t)n_pos * d_c);
        std::vector<float> k_pe_all((size_t)n_pos * d_rope);
        std::vector<float> lat_tmp((size_t)d_lat);
        for (int p = 0; p < n_pos; ++p) {
            const int jp = min_lo + p;
            dequant_kv_row(kv_row(slot, layer, 0, jp, 0), lat_tmp.data(), 0, jp);
            std::memcpy(c_kv_all.data() + (size_t)p * d_c, lat_tmp.data(), (size_t)d_c * sizeof(float));
            std::memcpy(k_pe_all.data() + (size_t)p * d_rope, lat_tmp.data() + d_c, (size_t)d_rope * sizeof(float));
        }

        const bool combined_kvb = L.wkv_b.data != nullptr;
        std::vector<float> kv_exp, k_exp, v_exp;
        if (combined_kvb) {
            kv_exp.resize((size_t)n_pos * (size_t)Hq * (size_t)(d_nope + d_v));
            matmul(L.wkv_b, c_kv_all.data(), n_pos, kv_exp.data());
        } else {
            k_exp.resize((size_t)n_pos * (size_t)Hq * (size_t)d_nope);
            matmul(L.wk_b, c_kv_all.data(), n_pos, k_exp.data());
            v_exp.resize((size_t)n_pos * (size_t)Hq * (size_t)d_v);
            if (!L.wv_b_transposed) {
                matmul(L.wv_b, c_kv_all.data(), n_pos, v_exp.data());
            } else {
                std::fill(v_exp.begin(), v_exp.end(), 0.0f);
                std::vector<float> wbuf((size_t)d_v);
                for (int h = 0; h < Hq; ++h) {
                    for (int r = 0; r < d_c; ++r) {
                        gguf::dequant_row(L.wv_b.type, L.wv_b.row((int64_t)h * d_c + r), wbuf.data(), d_v);
                        for (int p = 0; p < n_pos; ++p) {
                            const float cv = c_kv_all[(size_t)p * d_c + r];
                            float* dst = v_exp.data() + ((size_t)p * Hq + h) * d_v;
                            for (int d = 0; d < d_v; ++d) dst[d] += cv * wbuf[(size_t)d];
                        }
                    }
                }
            }
        }

        CpuThreadPool& active_pool = (T == 1 && use_decode_pool_) ? decode_pool_ : pool_;
        const int nthr = active_pool.size();
        if ((int)thr_scores_.size() < nthr) thr_scores_.resize((size_t)nthr);

        active_pool.run(T * Hq, [&](int task, int tid) {
            const int t = task / Hq;
            const int h = task % Hq;
            const int lo = first_key(pos[t]);
            const int n = pos[t] + 1 - lo;
            auto& sc = thr_scores_[(size_t)tid];
            if (sc.size() < (size_t)std::max(n, 1)) sc.resize((size_t)std::max(n, 1));

            const float* q_nope = q_.data() + ((size_t)t * Hq + h) * d_k;
            const float* q_pe = q_nope + d_nope;
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < n; ++j) {
                const int p = (lo + j) - min_lo;
                const float* kn = combined_kvb ? (kv_exp.data() + ((size_t)p * Hq + h) * (d_nope + d_v))
                                               : (k_exp.data() + ((size_t)p * Hq + h) * d_nope);
                const float* kp = k_pe_all.data() + (size_t)p * d_rope;
                float s = (gguf::dot_f32(q_nope, kn, d_nope) + gguf::dot_f32(q_pe, kp, d_rope)) * scale;
                sc[(size_t)j] = s;
                mx = std::max(mx, s);
            }
            double lsum = 0.0;
            for (int j = 0; j < n; ++j) {
                float w = std::exp(sc[(size_t)j] - mx);
                sc[(size_t)j] = w;
                lsum += w;
            }
            const float inv = lsum > 0.0 ? (float)(1.0 / lsum) : 0.0f;
            float* att_out = att_.data() + ((size_t)t * Hq + h) * d_v;
            std::fill(att_out, att_out + d_v, 0.0f);
            for (int j = 0; j < n; ++j) {
                const int p = (lo + j) - min_lo;
                const float w = sc[(size_t)j] * inv;
                const float* vp = combined_kvb ? (kv_exp.data() + ((size_t)p * Hq + h) * (d_nope + d_v) + d_nope)
                                               : (v_exp.data() + ((size_t)p * Hq + h) * d_v);
                for (int d = 0; d < d_v; ++d) att_out[d] += w * vp[d];
            }
        });
    }

    void attention_mla(int layer, const int32_t* slots, const int32_t* pos, int T) {
        const int window = cfg.sliding_window_size;
        auto first_key = [window](int p) { return window > 0 ? std::max(0, p + 1 - window) : 0; };
        bool can_expand = (T > 1);
        if (can_expand) {
            const int s0 = slots[0];
            int min_lo = first_key(pos[0]), max_p = pos[0];
            for (int t = 1; t < T; ++t) {
                if (slots[t] != s0) { can_expand = false; break; }
                min_lo = std::min(min_lo, first_key(pos[t]));
                max_p = std::max(max_p, pos[t]);
            }
            const int64_t n_pos = (int64_t)max_p - min_lo + 1;
            const int64_t exp_floats = n_pos * (int64_t)cfg.num_heads * (int64_t)(cfg.qk_nope_head_dim + cfg.v_head_dim);
            if (n_pos <= 0 || exp_floats > (16LL << 20)) can_expand = false;
        }
        if (can_expand) {
            attention_mla_expanded(layer, slots, pos, T);
        } else {
            attention_mla_absorbed(layer, slots, pos, T);
        }
    }

    void forward_moe_ffn(int layer_idx, const GenericLayer& L, int T) {
        const int D = cfg.hidden_size, E = cfg.expert_count, K = cfg.expert_used_count, Ie = cfg.expert_ffn_length;
        const bool gemma4_moe = cfg.is_gemma4;
        std::vector<float> router_logits((size_t)T * E);
        if (gemma4_moe) {
            std::vector<float> router_in((size_t)T * D);
            const float inv_sqrt_d = 1.0f / std::sqrt((float)D);
            for (int t = 0; t < T; ++t) {
                float* rt = router_in.data() + (size_t)t * D;
                rms_norm_no_weight_row(x_.data() + (size_t)t * D, rt, D, cfg.rms_eps);
                if (!L.ffn_gate_inp_s.empty()) {
                    for (int d = 0; d < D; ++d) rt[d] *= inv_sqrt_d * L.ffn_gate_inp_s[(size_t)d];
                } else {
                    for (int d = 0; d < D; ++d) rt[d] *= inv_sqrt_d;
                }
            }
            matmul(L.ffn_gate_inp, router_in.data(), T, router_logits.data());
        } else {
            matmul(L.ffn_gate_inp, xn_.data(), T, router_logits.data(), L.ffn_gate_inp_b.empty() ? nullptr : &L.ffn_gate_inp_b);
        }

        std::vector<std::vector<std::pair<int, float>>> exp_tokens((size_t)E);
        std::vector<float> probs((size_t)E);
        std::vector<int> idx((size_t)E);
        for (int t = 0; t < T; ++t) {
            const float* rl = router_logits.data() + (size_t)t * E;
            if (cfg.expert_gating_func == 2 && !gemma4_moe) {
                for (int e = 0; e < E; ++e) probs[(size_t)e] = 1.0f / (1.0f + std::exp(-rl[e]));
            } else {
                float mx = rl[0];
                for (int e = 1; e < E; ++e) mx = std::max(mx, rl[e]);
                double sum = 0.0;
                for (int e = 0; e < E; ++e) { probs[(size_t)e] = std::exp(rl[e] - mx); sum += probs[(size_t)e]; }
                const float inv = sum > 0.0 ? (float)(1.0 / sum) : 0.0f;
                for (int e = 0; e < E; ++e) probs[(size_t)e] *= inv;
            }
            auto score_of = [&](int e) {
                return L.ffn_exp_probs_b.empty() ? probs[(size_t)e] : (probs[(size_t)e] + L.ffn_exp_probs_b[(size_t)e]);
            };
            const int n_grp = cfg.expert_group_count;
            const int topk_grp = cfg.expert_group_used_count;
            if (n_grp > 1 && topk_grp > 0 && topk_grp < n_grp && E % n_grp == 0) {
                const int eg = E / n_grp;
                std::vector<std::pair<float, int>> gscores((size_t)n_grp);
                for (int g = 0; g < n_grp; ++g) {
                    float s1 = -std::numeric_limits<float>::infinity();
                    float s2 = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j < eg; ++j) {
                        const float sc = score_of(g * eg + j);
                        if (sc > s1) { s2 = s1; s1 = sc; }
                        else if (sc > s2) { s2 = sc; }
                    }
                    gscores[(size_t)g] = {eg >= 2 ? (s1 + s2) : s1, g};
                }
                std::partial_sort(gscores.begin(), gscores.begin() + topk_grp, gscores.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.first != b.first ? a.first > b.first : a.second < b.second;
                                  });
                std::vector<int> cand;
                cand.reserve((size_t)topk_grp * (size_t)eg);
                for (int gi = 0; gi < topk_grp; ++gi) {
                    const int g = gscores[(size_t)gi].second;
                    for (int j = 0; j < eg; ++j) cand.push_back(g * eg + j);
                }
                const int pick = std::min(K, (int)cand.size());
                std::partial_sort(cand.begin(), cand.begin() + pick, cand.end(), [&](int a, int b) {
                    const float sa = score_of(a), sb = score_of(b);
                    return sa != sb ? sa > sb : a < b;
                });
                for (int k = 0; k < pick; ++k) idx[(size_t)k] = cand[(size_t)k];
            } else {
                for (int e = 0; e < E; ++e) idx[(size_t)e] = e;
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                    const float sa = score_of(a), sb = score_of(b);
                    return sa != sb ? sa > sb : a < b;
                });
            }
            double wsum = 0.0;
            for (int k = 0; k < K; ++k) {
                wsum += probs[(size_t)idx[(size_t)k]];
                if ((size_t)layer_idx < expert_hit_counts_.size() &&
                    (size_t)idx[(size_t)k] < expert_hit_counts_[(size_t)layer_idx].size()) {
                    ++expert_hit_counts_[(size_t)layer_idx][(size_t)idx[(size_t)k]];
                }
            }
            const double denom = gemma4_moe ? std::max(wsum, 6.103515625e-5) : wsum;
            const float norm = (cfg.expert_weights_norm && denom > 0.0) ? (float)(1.0 / denom) : 1.0f;
            for (int k = 0; k < K; ++k) {
                int e = idx[(size_t)k];
                float w = probs[(size_t)e] * norm * cfg.expert_weights_scale;
                if (!L.ffn_down_exps_s.empty()) w *= L.ffn_down_exps_s[(size_t)e];
                exp_tokens[(size_t)e].push_back({t, w});
            }
        }

        std::vector<float> moe_in;
        const float* exp_src = xn_.data();
        if (gemma4_moe && !L.pre_ffw_norm_2.empty()) {
            moe_in.resize((size_t)T * D);
            for (int t = 0; t < T; ++t) {
                rms_norm_row(x_.data() + (size_t)t * D, L.pre_ffw_norm_2.data(), moe_in.data() + (size_t)t * D, D, cfg.rms_eps);
            }
            exp_src = moe_in.data();
        }

        std::vector<float> moe_acc;
        if (gemma4_moe) moe_acc.assign((size_t)T * D, 0.0f);

        bool ran_fast_t1 = false;
        bool vk_ran_mlp = false;
        std::vector<float> mlp_out_vk;
#ifdef WARPGRID_VULKAN
        if (vk_ && T == 1 && (size_t)layer_idx < vk_ids_.size()) {
            const VkLayerIds& vid = vk_ids_[(size_t)layer_idx];
            std::vector<int> vk_g, vk_u, vk_d, cpu_e;
            std::vector<float> vk_w, cpu_w;
            for (int e = 0; e < E; ++e) {
                if (exp_tokens[(size_t)e].empty()) continue;
                const float w = exp_tokens[(size_t)e][0].second;
                if ((size_t)e < vid.exp_gate.size() && vid.exp_gate[(size_t)e] >= 0 &&
                    vid.exp_up[(size_t)e] >= 0 && vid.exp_down[(size_t)e] >= 0) {
                    vk_g.push_back(vid.exp_gate[(size_t)e]);
                    vk_u.push_back(vid.exp_up[(size_t)e]);
                    vk_d.push_back(vid.exp_down[(size_t)e]);
                    vk_w.push_back(w);
                } else {
                    cpu_e.push_back(e);
                    cpu_w.push_back(w);
                }
            }
            const bool do_vk_mlp = gemma4_moe && L.w_gate.data && vid.gate >= 0 && vid.up >= 0 && vid.down >= 0;
            if (!vk_g.empty() || do_vk_mlp) {
                if (do_vk_mlp) mlp_out_vk.assign((size_t)D, 0.0f);
                float* acc_base = gemma4_moe ? moe_acc.data() : x_.data();
                std::vector<float> cpu_acc;
                auto run_cpu_overlap = [&]() {
                    if (cpu_e.empty()) return;
                    cpu_acc.assign((size_t)D, 0.0f);
                    std::vector<float> cg((size_t)Ie), cu((size_t)Ie), co((size_t)D);
                    quantize_act(exp_src, 1, D, actq_);
                    for (size_t ci = 0; ci < cpu_e.size(); ++ci) {
                        const int e = cpu_e[ci];
                        GgufMatrix mg = L.exp_gate[(size_t)e];
                        GgufMatrix mu = L.exp_up[(size_t)e];
                        GgufMatrix md = L.exp_down[(size_t)e];
                        if (!mg.data && (size_t)e < L.cold_locs.size() && L.cold_locs[(size_t)e].is_cold()) {
                            if (!cold_moe_cache_.fetch(gguf, layer_idx, e, L.cold_locs[(size_t)e], mg, mu, md)) {
                                throw std::runtime_error("GenericTransformerModel: cold-MoE pread failed for layer " +
                                                         std::to_string(layer_idx) + " expert " + std::to_string(e));
                            }
                        }
                        const bool q8 = uses_q8(mg) || uses_q8(mu);
                        matmul(mg, exp_src, 1, cg.data(), nullptr, q8 ? &actq_ : nullptr);
                        matmul(mu, exp_src, 1, cu.data(), nullptr, q8 ? &actq_ : nullptr);
                        if (gemma4_moe) {
                            for (int i = 0; i < Ie; ++i) cg[(size_t)i] = gelu_tanh_f32(cg[(size_t)i]) * cu[(size_t)i];
                        } else {
                            for (int i = 0; i < Ie; ++i) {
                                float gv = cg[(size_t)i];
                                cg[(size_t)i] = gv / (1.0f + std::exp(-gv)) * cu[(size_t)i];
                            }
                        }
                        matmul(md, cg.data(), 1, co.data());
                        const float w = cpu_w[ci];
                        for (int d = 0; d < D; ++d) cpu_acc[(size_t)d] += w * co[(size_t)d];
                    }
                };
                vk_->moe_fused_t1(
                    exp_src, D, Ie,
                    vk_g.data(), vk_u.data(), vk_d.data(), vk_w.data(), (int)vk_g.size(), gemma4_moe,
                    acc_base,
                    do_vk_mlp ? xn_.data() : nullptr, do_vk_mlp ? cfg.intermediate_size : 0,
                    do_vk_mlp ? vid.gate : -1, do_vk_mlp ? vid.up : -1, do_vk_mlp ? vid.down : -1,
                    do_vk_mlp ? mlp_out_vk.data() : nullptr,
                    run_cpu_overlap);
                if (!cpu_acc.empty()) {
                    for (int d = 0; d < D; ++d) acc_base[d] += cpu_acc[(size_t)d];
                }
                ran_fast_t1 = true;
                vk_ran_mlp = do_vk_mlp;
            }
        }
#endif
        if (!ran_fast_t1 && T == 1) {
            std::vector<int> act_e;
            std::vector<float> act_w;
            act_e.reserve((size_t)K);
            act_w.reserve((size_t)K);
            for (int e = 0; e < E; ++e) {
                if (!exp_tokens[(size_t)e].empty()) {
                    act_e.push_back(e);
                    act_w.push_back(exp_tokens[(size_t)e][0].second);
                }
            }
            const int Ke = (int)act_e.size();
            bool can_parallel_cold = true;
            int n_cold_active = 0;
            for (int k = 0; k < Ke; ++k) {
                const int e = act_e[(size_t)k];
                if (!L.exp_gate[(size_t)e].data) ++n_cold_active;
            }
            if (n_cold_active > 0 && cold_moe_cache_.max_slots() < (size_t)Ke) can_parallel_cold = false;
            if (Ke > 0 && can_parallel_cold) {
                std::vector<GgufMatrix> mgs((size_t)Ke), mus((size_t)Ke), mds((size_t)Ke);
                bool all_q8 = true;
                for (int k = 0; k < Ke; ++k) {
                    const int e = act_e[(size_t)k];
                    mgs[(size_t)k] = L.exp_gate[(size_t)e];
                    mus[(size_t)k] = L.exp_up[(size_t)e];
                    mds[(size_t)k] = L.exp_down[(size_t)e];
                    if (!mgs[(size_t)k].data && (size_t)e < L.cold_locs.size() && L.cold_locs[(size_t)e].is_cold()) {
                        if (!cold_moe_cache_.fetch(gguf, layer_idx, e, L.cold_locs[(size_t)e],
                                                   mgs[(size_t)k], mus[(size_t)k], mds[(size_t)k])) {
                            throw std::runtime_error("GenericTransformerModel: cold-MoE pread failed for layer " +
                                                     std::to_string(layer_idx) + " expert " + std::to_string(e));
                        }
                    }
                    all_q8 = all_q8 && uses_q8(mgs[(size_t)k]) && uses_q8(mus[(size_t)k]) && uses_q8(mds[(size_t)k]);
                }
                if (all_q8) {
                    CpuThreadPool& active_pool = use_decode_pool_ ? decode_pool_ : pool_;
                    const int nthr = active_pool.size();
                    quantize_act(exp_src, 1, D, actq_);
                    const gguf::Q8ActRow xrow = actq_.row(0);
                    std::vector<float> act_all((size_t)Ke * (size_t)Ie);
                    const int rchunk = std::max(16, (Ie + std::max(1, nthr * 2 / Ke) - 1) / std::max(1, nthr * 2 / Ke));
                    const int rchunks_per_exp = (Ie + rchunk - 1) / rchunk;
                    active_pool.run(Ke * rchunks_per_exp, [&](int task, int) {
                        const int k = task / rchunks_per_exp;
                        const int n0 = (task % rchunks_per_exp) * rchunk;
                        const int n1 = std::min(Ie, n0 + rchunk);
                        const GgufMatrix& mg = mgs[(size_t)k];
                        const GgufMatrix& mu = mus[(size_t)k];
                        const gguf::Q8DotFn fn_g = gguf::q8_dot_fn(mg.type, 1);
                        const gguf::Q8DotFn fn_u = gguf::q8_dot_fn(mu.type, 1);
                        float* dst = act_all.data() + (size_t)k * (size_t)Ie;
                        for (int n = n0; n < n1; ++n) {
                            float gv = 0.0f, uv = 0.0f;
                            fn_g(mg.row(n), &xrow, D, &gv);
                            fn_u(mu.row(n), &xrow, D, &uv);
                            dst[n] = gemma4_moe ? (gelu_tanh_f32(gv) * uv) : (gv / (1.0f + std::exp(-gv)) * uv);
                        }
                    });
                    quantize_act(act_all.data(), Ke, Ie, actq_tmp_);
                    float* acc_base = gemma4_moe ? moe_acc.data() : x_.data();
                    const int dchunk = std::max(16, (D + nthr * 4 - 1) / (nthr * 4));
                    const int dtasks = (D + dchunk - 1) / dchunk;
                    active_pool.run(dtasks, [&](int task, int) {
                        const int d0 = task * dchunk;
                        const int d1 = std::min(D, d0 + dchunk);
                        for (int d = d0; d < d1; ++d) {
                            float acc = 0.0f;
                            for (int k = 0; k < Ke; ++k) {
                                const GgufMatrix& md = mds[(size_t)k];
                                const gguf::Q8DotFn fn_d = gguf::q8_dot_fn(md.type, 1);
                                const gguf::Q8ActRow arow = actq_tmp_.row(k);
                                float dv = 0.0f;
                                fn_d(md.row(d), &arow, Ie, &dv);
                                acc += act_w[(size_t)k] * dv;
                            }
                            acc_base[d] += acc;
                        }
                    });
                    ran_fast_t1 = true;
                }
            }
        }

        std::vector<float> ex_in, ex_g, ex_u, ex_out;
        for (int e = 0; !ran_fast_t1 && e < E; ++e) {
            const auto& list = exp_tokens[(size_t)e];
            if (list.empty()) continue;
            const int Te = (int)list.size();
            ex_in.resize((size_t)Te * D);
            ex_g.resize((size_t)Te * Ie);
            ex_u.resize((size_t)Te * Ie);
            ex_out.resize((size_t)Te * D);
            for (int i = 0; i < Te; ++i) {
                std::memcpy(ex_in.data() + (size_t)i * D, exp_src + (size_t)list[(size_t)i].first * D, (size_t)D * 4);
            }
            GgufMatrix mg = L.exp_gate[(size_t)e];
            GgufMatrix mu = L.exp_up[(size_t)e];
            GgufMatrix md = L.exp_down[(size_t)e];
            if (!mg.data && (size_t)e < L.cold_locs.size() && L.cold_locs[(size_t)e].is_cold()) {
                if (!cold_moe_cache_.fetch(gguf, layer_idx, e, L.cold_locs[(size_t)e], mg, mu, md)) {
                    throw std::runtime_error("GenericTransformerModel: cold-MoE pread failed for layer " +
                                             std::to_string(layer_idx) + " expert " + std::to_string(e));
                }
            }
            int vg_id = -1, vu_id = -1, vd_id = -1;
#ifdef WARPGRID_VULKAN
            if (vk_ && Te >= 8 && (size_t)layer_idx < vk_ids_.size()) {
                const VkLayerIds& vid = vk_ids_[(size_t)layer_idx];
                if ((size_t)e < vid.exp_gate.size() && vid.exp_gate[(size_t)e] >= 0 &&
                    vid.exp_up[(size_t)e] >= 0 && vid.exp_down[(size_t)e] >= 0) {
                    vg_id = vid.exp_gate[(size_t)e];
                    vu_id = vid.exp_up[(size_t)e];
                    vd_id = vid.exp_down[(size_t)e];
                }
            }
#endif
            if (vg_id >= 0) {
                const GgufMatrix* W[2] = {&mg, &mu};
                const int ids[2] = {vg_id, vu_id};
                float* ys[2] = {ex_g.data(), ex_u.data()};
                const std::vector<float>* bs[2] = {nullptr, nullptr};
                project_group(2, W, ids, ex_in.data(), Te, D, ys, bs);
            } else {
                const bool q8 = uses_q8(mg) || uses_q8(mu);
                if (q8) quantize_act(ex_in.data(), Te, D, actq_);
                matmul(mg, ex_in.data(), Te, ex_g.data(), nullptr, q8 ? &actq_ : nullptr);
                matmul(mu, ex_in.data(), Te, ex_u.data(), nullptr, q8 ? &actq_ : nullptr);
            }
            if (gemma4_moe) {
                for (size_t i = 0; i < (size_t)Te * Ie; ++i) {
                    ex_g[i] = gelu_tanh_f32(ex_g[i]) * ex_u[i];
                }
            } else {
                for (size_t i = 0; i < (size_t)Te * Ie; ++i) {
                    float gv = ex_g[i];
                    ex_g[i] = gv / (1.0f + std::exp(-gv)) * ex_u[i];
                }
            }
            if (vd_id >= 0) {
                project(md, vd_id, ex_g.data(), Te, ex_out.data());
            } else {
                matmul(md, ex_g.data(), Te, ex_out.data());
            }
            float* acc_base = gemma4_moe ? moe_acc.data() : x_.data();
            for (int i = 0; i < Te; ++i) {
                const int tok_i = list[(size_t)i].first;
                const float w = list[(size_t)i].second;
                float* dst = acc_base + (size_t)tok_i * D;
                const float* src = ex_out.data() + (size_t)i * D;
                for (int d = 0; d < D; ++d) dst[d] += w * src[d];
            }
        }

        if (gemma4_moe) {
            if (!L.post_ffw_norm_2.empty()) {
                for (int t = 0; t < T; ++t) {
                    float* row = moe_acc.data() + (size_t)t * D;
                    rms_norm_row(row, L.post_ffw_norm_2.data(), row, D, cfg.rms_eps);
                }
            }
            std::vector<float> mlp_out((size_t)T * D, 0.0f);
            if (vk_ran_mlp) {
                mlp_out = std::move(mlp_out_vk);
                if (!L.post_ffw_norm_1.empty()) {
                    rms_norm_row(mlp_out.data(), L.post_ffw_norm_1.data(), mlp_out.data(), D, cfg.rms_eps);
                }
            } else if (L.w_gate.data) {
                const int I = cfg.intermediate_size;
                const VkLayerIds& vid = vk_ids_[(size_t)layer_idx];
                const VkLayerIds& pid = plugin_ids_[(size_t)layer_idx];
                const GgufMatrix* W[2] = {&L.w_gate, &L.w_up};
                const int ids[2] = {vid.gate, vid.up};
                const int pids[2] = {pid.gate, pid.up};
                float* ys[2] = {gate_.data(), up_.data()};
                const std::vector<float>* bs[2] = {nullptr, nullptr};
                project_group(2, W, ids, xn_.data(), T, D, ys, bs, pids);
                for (size_t i = 0; i < (size_t)T * I; ++i) {
                    gate_[i] = gelu_tanh_f32(gate_[i]) * up_[i];
                }
                project(L.w_down, vid.down, gate_.data(), T, mlp_out.data(), nullptr, nullptr, pid.down);
                if (!L.post_ffw_norm_1.empty()) {
                    for (int t = 0; t < T; ++t) {
                        float* row = mlp_out.data() + (size_t)t * D;
                        rms_norm_row(row, L.post_ffw_norm_1.data(), row, D, cfg.rms_eps);
                    }
                }
            }
            for (size_t i = 0; i < (size_t)T * D; ++i) moe_acc[i] += mlp_out[i];
            if (!L.post_ffw_norm.empty()) {
                for (int t = 0; t < T; ++t) {
                    float* row = moe_acc.data() + (size_t)t * D;
                    rms_norm_row(row, L.post_ffw_norm.data(), row, D, cfg.rms_eps);
                }
            }
            for (size_t i = 0; i < (size_t)T * D; ++i) x_[i] += moe_acc[i];
            return;
        }

        if (L.sh_gate.data) {
            const int Ish = (int)L.sh_gate.N;
            ex_g.resize((size_t)T * Ish);
            ex_u.resize((size_t)T * Ish);
            ex_out.resize((size_t)T * D);
            const bool q8 = uses_q8(L.sh_gate) || uses_q8(L.sh_up);
            if (q8) quantize_act(xn_.data(), T, D, actq_);
            matmul(L.sh_gate, xn_.data(), T, ex_g.data(), nullptr, q8 ? &actq_ : nullptr);
            matmul(L.sh_up, xn_.data(), T, ex_u.data(), nullptr, q8 ? &actq_ : nullptr);
            for (size_t i = 0; i < (size_t)T * Ish; ++i) {
                float gv = ex_g[i];
                ex_g[i] = gv / (1.0f + std::exp(-gv)) * ex_u[i];
            }
            matmul(L.sh_down, ex_g.data(), T, ex_out.data());
            std::vector<float> sh_scale((size_t)T, 1.0f);
            if (L.sh_gate_inp.data) {
                matmul(L.sh_gate_inp, xn_.data(), T, sh_scale.data());
                for (int t = 0; t < T; ++t) sh_scale[(size_t)t] = 1.0f / (1.0f + std::exp(-sh_scale[(size_t)t]));
            }
            for (int t = 0; t < T; ++t) {
                float* dst = x_.data() + (size_t)t * D;
                const float* src = ex_out.data() + (size_t)t * D;
                const float sc = sh_scale[(size_t)t];
                for (int d = 0; d < D; ++d) dst[d] += sc * src[d];
            }
        }
    }

    void forward_core(const int32_t* toks, const int32_t* slots, const int32_t* pos, int T, const int* logit_rows, int n_logits) {
        forward_core_range(toks, nullptr, slots, pos, T, logit_rows, n_logits, 0, cfg.num_layers - 1, true, true, nullptr);
    }

    void forward_core_range(const int32_t* toks, const uint16_t* hidden_in_bf16,
                            const int32_t* slots, const int32_t* pos, int T,
                            const int* logit_rows, int n_logits,
                            int layer_start, int layer_end, bool do_embed, bool do_head,
                            std::vector<uint16_t>* hidden_out_bf16) {
        if (T <= 0) throw std::runtime_error("GenericTransformerModel: empty forward");
        if (layers.empty()) throw std::runtime_error("GenericTransformerModel: model not loaded");
        if (layer_start < 0 || layer_end < layer_start || layer_end >= cfg.num_layers) {
            throw std::runtime_error("GenericTransformerModel: invalid layer range");
        }
        const int D = cfg.hidden_size, I = cfg.intermediate_size, hd = cfg.head_dim;
        const int Hq = cfg.num_heads, Hkv = cfg.num_kv_heads;
        size_t max_qd = (size_t)Hq * hd, max_kvd = (size_t)Hkv * hd;
        for (const auto& L : layers) {
            max_qd = std::max(max_qd, (size_t)Hq * (size_t)L.head_dim);
            max_kvd = std::max(max_kvd, (size_t)L.num_kv_heads * (size_t)L.head_dim);
        }
        const size_t qd = max_qd, kvd = max_kvd;
        for (int t = 0; t < T; ++t) {
            if (slots[t] < 0 || slots[t] >= (int)slots_.size()) throw std::runtime_error("GenericTransformerModel: bad slot id");
            if (pos[t] < 0 || pos[t] >= max_seq_len) {
                throw std::runtime_error("GenericTransformerModel: position " + std::to_string(pos[t]) +
                                         " exceeds max_seq_len " + std::to_string(max_seq_len));
            }
            if (do_embed && (!toks || toks[t] < 0 || toks[t] >= tok_embd.N)) {
                throw std::runtime_error("GenericTransformerModel: token id out of range");
            }
        }
        bool skip_cpu_pages = false;
#ifdef WARPGRID_VULKAN
        const bool full_model_run = (do_embed && do_head && layer_start == 0 && layer_end == cfg.num_layers - 1);
        bool g4_res_contiguous = false;
        if (full_model_run && vk_ && vk_->resident_gemma4_active()) {
            g4_res_contiguous = (slots[0] == 0 && pos[0] + T <= max_seq_len);
            for (int t = 1; g4_res_contiguous && t < T; ++t) {
                if (slots[t] != 0 || pos[t] != pos[0] + t) g4_res_contiguous = false;
            }
            skip_cpu_pages = (g4_res_contiguous && vk_->resident_gemma4_layers() == cfg.num_layers);
        }
#endif
        for (int t = 0; t < T; ++t) {
            if (!skip_cpu_pages) ensure_pages(slots[t], pos[t]);
            if (do_embed && draft_k > 0 && slots[t] < (int)slot_history_.size()) {
                auto& hist = slot_history_[(size_t)slots[t]];
                if ((int)hist.size() <= pos[t]) hist.resize((size_t)pos[t] + 1, 0);
                hist[(size_t)pos[t]] = toks[t];
            }
        }

        x_.resize((size_t)T * D);
        xn_.resize((size_t)T * D);
        q_.resize((size_t)T * qd);
        if (cfg.is_mla) {
            if (cfg.q_lora_rank > 0) q_a_.resize((size_t)T * (size_t)cfg.q_lora_rank);
            kv_a_.resize((size_t)T * (size_t)(cfg.kv_lora_rank + cfg.qk_rope_head_dim));
            att_.resize((size_t)T * (size_t)Hq * (size_t)cfg.v_head_dim);
        } else {
            k_.resize((size_t)T * kvd);
            v_.resize((size_t)T * kvd);
            att_.resize((size_t)T * qd);
        }
        gate_.resize((size_t)T * I);
        up_.resize((size_t)T * I);
        tmp_d_.resize((size_t)T * D);
        cs_.resize((size_t)T * cfg.rope_dim);
        const int swa_rdim = (cfg.head_dim_swa > 0) ? (cfg.rope_dim_swa > 0 ? cfg.rope_dim_swa : cfg.head_dim_swa) : 0;
        if (swa_rdim > 0) cs_swa_.resize((size_t)T * swa_rdim);

        if (do_embed) {
            for (int t = 0; t < T; ++t) {
                float* xt = x_.data() + (size_t)t * D;
                gguf::dequant_row(tok_embd.type, tok_embd.row(toks[t]), xt, D);
                if (cfg.embed_scale != 1.0f) {
                    for (int d = 0; d < D; ++d) xt[d] *= cfg.embed_scale;
                }
                rope.angles(pos[t], cs_.data() + (size_t)t * cfg.rope_dim);
                if (swa_rdim > 0) rope_swa.angles(pos[t], cs_swa_.data() + (size_t)t * swa_rdim);
            }
        } else {
            if (!hidden_in_bf16) throw std::runtime_error("GenericTransformerModel: missing hidden_in_bf16");
            const size_t total = (size_t)T * (size_t)D;
            for (size_t i = 0; i < total; ++i) x_[i] = bf16_to_f32(hidden_in_bf16[i]);
            for (int t = 0; t < T; ++t) {
                rope.angles(pos[t], cs_.data() + (size_t)t * cfg.rope_dim);
                if (swa_rdim > 0) rope_swa.angles(pos[t], cs_swa_.data() + (size_t)t * swa_rdim);
            }
        }
        if (do_embed && cfg.ple_dim > 0 && per_layer_tok_embd.data && per_layer_model_proj.data) {
            const int P = cfg.ple_dim;
            const size_t ple_tot = (size_t)cfg.num_layers * (size_t)P;
            ple_.resize((size_t)T * ple_tot);
            ple_proj_tmp_.resize((size_t)T * ple_tot);
            ple_g_.resize((size_t)T * (size_t)P);
            const float inv_sqrt2 = 0.7071067811865475244f;
            const float tok_scale = std::sqrt((float)P) * inv_sqrt2;
            const float proj_eps = cfg.rms_eps * (float)D;
            for (int t = 0; t < T; ++t) {
                float* pt = ple_.data() + (size_t)t * ple_tot;
                gguf::dequant_row(per_layer_tok_embd.type, per_layer_tok_embd.row(toks[t]), pt, (int64_t)ple_tot);
                for (size_t i = 0; i < ple_tot; ++i) pt[i] *= tok_scale;
            }
            matmul(per_layer_model_proj, x_.data(), T, ple_proj_tmp_.data());
            for (int t = 0; t < T; ++t) {
                for (int l = 0; l < cfg.num_layers; ++l) {
                    float* pr = ple_proj_tmp_.data() + ((size_t)t * (size_t)cfg.num_layers + (size_t)l) * (size_t)P;
                    float* pt = ple_.data() + ((size_t)t * (size_t)cfg.num_layers + (size_t)l) * (size_t)P;
                    rms_norm_row(pr, per_layer_proj_norm.data(), pr, P, proj_eps);
                    for (int p = 0; p < P; ++p) pt[p] += pr[p] * inv_sqrt2;
                }
            }
        }

        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        int start_layer = layer_start;
#ifdef WARPGRID_VULKAN
        if (full_model_run && vk_ && vk_->resident_gemma4_active() && g4_res_contiguous) {
            const int n_res = vk_->resident_gemma4_layers();
            {
                auto tr0 = clk::now();
                bool want_all_head = (n_res == cfg.num_layers && n_logits == T && T > 1 && T <= 16 && vk_->resident_gemma4_has_head());
                for (int i = 0; want_all_head && i < n_logits; ++i) {
                    if (logit_rows[i] != i) want_all_head = false;
                }
                const bool want_last_head = (!want_all_head && n_res == cfg.num_layers && n_logits == 1 && logit_rows[0] == T - 1 && vk_->resident_gemma4_has_head());
                const bool want_head = want_last_head || want_all_head;
                if (want_head) logits_.resize((size_t)(want_all_head ? T : 1) * (size_t)cfg.vocab_size);
                const bool got_logits = vk_->forward_resident_gemma4(
                    x_.data(), want_head ? nullptr : x_.data(),
                    want_head ? logits_.data() : nullptr, T, pos[0], want_last_head, want_all_head,
                    cfg.ple_dim > 0 ? ple_.data() : nullptr);
                if (profile_stages) prof_.proj_ms += ms(tr0, clk::now());
                if (got_logits) {
                    const int n_out = want_all_head ? T : 1;
                    for (int ri = 0; ri < n_out; ++ri) {
                        for (int vi = cfg.n_vocab_tokens; vi < cfg.vocab_size; ++vi)
                            logits_[(size_t)ri * (size_t)cfg.vocab_size + (size_t)vi] = -std::numeric_limits<float>::infinity();
                    }
                    if (profile_stages) prof_.steps += 1;
                    return;
                }
                start_layer = n_res;
            }
        }
        if (full_model_run && vk_ && vk_->resident_layers() > 0) {
            const int n_res = vk_->resident_layers();
            const bool ext0 = slots_[0].external;
            bool contiguous = (slots[0] == 0 && pos[0] + T <= vk_->resident_max_seq());
            for (int t = 1; contiguous && t < T; ++t) {
                if (slots[t] != 0 || pos[t] != pos[0] + t) contiguous = false;
            }
            bool can_res = contiguous;
            if (can_res) {
                auto tr0 = clk::now();
                if (pos[0] == 0) {
                    vk_gpu_kv_len_ = 0;
                    vk_gpu_kv_synced_len_ = 0;
                    if (ext0) vk_gpu_kv_blocks_ = slots_[0].table;
                    else vk_gpu_kv_blocks_.clear();
                } else {
                    bool prefix_ok = (pos[0] <= vk_gpu_kv_len_);
                    if (ext0 && prefix_ok) {
                        const int pre_blocks = (pos[0] + kKvBlockSize - 1) / kKvBlockSize;
                        prefix_ok = ((int)vk_gpu_kv_blocks_.size() >= pre_blocks &&
                                     (int)slots_[0].table.size() >= pre_blocks);
                        for (int bi = 0; prefix_ok && bi < pre_blocks; ++bi) {
                            if (vk_gpu_kv_blocks_[(size_t)bi] != slots_[0].table[(size_t)bi]) prefix_ok = false;
                        }
                    }
                    if (!prefix_ok) {
                        // RadixPrefixCache / SSD cache hit or CPU-fallback return on slot 0:
                        // hydrate GPU KV [0..pos[0]) once from CPU KV.
                        std::vector<float> hk((size_t)pos[0] * kvd), hv((size_t)pos[0] * kvd);
                        for (int l = 0; l < n_res; ++l) {
                            for (int p = 0; p < pos[0]; ++p) {
                                for (int h = 0; h < Hkv; ++h) {
                                    dequant_kv_row(kv_row(0, l, 0, p, h), hk.data() + (size_t)p * kvd + (size_t)h * hd, 0, p);
                                    dequant_kv_row(kv_row(0, l, 1, p, h), hv.data() + (size_t)p * kvd + (size_t)h * hd, 1, p);
                                }
                            }
                            vk_->upload_kv_range(l, 0, pos[0], hk.data(), hv.data());
                        }
                        vk_gpu_kv_len_ = pos[0];
                        vk_gpu_kv_synced_len_ = pos[0];
                    }
                    if (ext0) vk_gpu_kv_blocks_ = slots_[0].table;
                    else vk_gpu_kv_blocks_.clear();
                }
                const bool want_head = (n_res == cfg.num_layers && n_logits == 1 && logit_rows[0] == T - 1 && vk_->resident_has_head());
                if (want_head) logits_.resize((size_t)cfg.vocab_size);
                const bool got_logits = vk_->forward_resident(
                    x_.data(), want_head ? nullptr : x_.data(),
                    want_head ? logits_.data() : nullptr, T, pos[0], want_head);
                vk_gpu_kv_len_ = pos[0] + T;
                if (ext0) {
                    // Mirror newly completed 64-token blocks back to CPU pool_blocks_ once per block boundary
                    // so RadixPrefixCache sharing and --ssd-cache stay bit-consistent while 63/64 decode steps
                    // run 100% GPU-resident with zero CPU KV copies.
                    const int full_end = (vk_gpu_kv_len_ / kKvBlockSize) * kKvBlockSize;
                    if (full_end > vk_gpu_kv_synced_len_) {
                        const int sync_start = vk_gpu_kv_synced_len_;
                        const int cnt = full_end - sync_start;
                        std::vector<float> hk((size_t)cnt * kvd), hv((size_t)cnt * kvd);
                        for (int l = 0; l < n_res; ++l) {
                            vk_->download_kv_range(l, sync_start, cnt, hk.data(), hv.data());
                            for (int i = 0; i < cnt; ++i) {
                                const int p = sync_start + i;
                                for (int h = 0; h < Hkv; ++h) {
                                    store_kv_row(hk.data() + (size_t)i * kvd + (size_t)h * hd, kv_row(0, l, 0, p, h), 0, p);
                                    store_kv_row(hv.data() + (size_t)i * kvd + (size_t)h * hd, kv_row(0, l, 1, p, h), 1, p);
                                }
                            }
                        }
                        vk_gpu_kv_synced_len_ = full_end;
                    }
                }
                if (profile_stages) prof_.proj_ms += ms(tr0, clk::now());
                if (got_logits) {
                    for (int vi = cfg.n_vocab_tokens; vi < cfg.vocab_size; ++vi)
                        logits_[(size_t)vi] = -std::numeric_limits<float>::infinity();
                    if (profile_stages) prof_.steps += 1;
                    return;
                }
                start_layer = n_res;
            } else {
                // Non-resident fallback (e.g. multi-slot batch or pos beyond resident_max_seq):
                // flush any unmirrored slot-0 GPU KV to CPU before CPU attention reads it, and
                // invalidate the GPU cursor if this batch touches slot 0 so a later resident call
                // re-hydrates cleanly from CPU KV.
                bool touches_slot0 = false;
                for (int t = 0; t < T; ++t) {
                    if (slots[t] == 0) { touches_slot0 = true; break; }
                }
                if (touches_slot0 && vk_gpu_kv_len_ > vk_gpu_kv_synced_len_) {
                    const int sync_start = vk_gpu_kv_synced_len_;
                    const int cnt = vk_gpu_kv_len_ - sync_start;
                    ensure_pages(0, vk_gpu_kv_len_ - 1);
                    std::vector<float> hk((size_t)cnt * kvd), hv((size_t)cnt * kvd);
                    for (int l = 0; l < n_res; ++l) {
                        vk_->download_kv_range(l, sync_start, cnt, hk.data(), hv.data());
                        for (int i = 0; i < cnt; ++i) {
                            const int p = sync_start + i;
                            for (int h = 0; h < Hkv; ++h) {
                                store_kv_row(hk.data() + (size_t)i * kvd + (size_t)h * hd, kv_row(0, l, 0, p, h), 0, p);
                                store_kv_row(hv.data() + (size_t)i * kvd + (size_t)h * hd, kv_row(0, l, 1, p, h), 1, p);
                            }
                        }
                    }
                    vk_gpu_kv_synced_len_ = vk_gpu_kv_len_;
                }
                if (touches_slot0) {
                    vk_gpu_kv_len_ = 0;
                    vk_gpu_kv_synced_len_ = 0;
                    vk_gpu_kv_blocks_.clear();
                }
            }
        }
#endif
        for (int l = start_layer; l <= layer_end; ++l) {
            const GenericLayer& L = layers[(size_t)l];
            const VkLayerIds& vid = vk_ids_[(size_t)l];
            const VkLayerIds& pid = plugin_ids_[(size_t)l];
            auto t0 = clk::now();
            for (int t = 0; t < T; ++t)
                rms_norm_row(x_.data() + (size_t)t * D, L.attn_norm.data(), xn_.data() + (size_t)t * D, D, cfg.rms_eps);
            const bool use_rope = layer_uses_rope(l, cfg.no_rope_layer_step);
            if (cfg.is_mla) {
                const int d_c = cfg.kv_lora_rank, d_q = cfg.q_lora_rank;
                const int d_nope = cfg.qk_nope_head_dim, d_rope = cfg.qk_rope_head_dim;
                const int d_lat = d_c + d_rope;
                const bool q8_xn = uses_q8(L.wkv_a) || (d_q > 0 ? uses_q8(L.wq_a) : uses_q8(L.wq));
                if (q8_xn) quantize_act(xn_.data(), T, D, actq_);
                if (d_q > 0) {
                    matmul(L.wq_a, xn_.data(), T, q_a_.data(), nullptr, q8_xn ? &actq_ : nullptr);
                    for (int t = 0; t < T; ++t)
                        rms_norm_row(q_a_.data() + (size_t)t * d_q, L.q_a_norm.data(), q_a_.data() + (size_t)t * d_q, d_q, cfg.rms_eps);
                    matmul(L.wq_b, q_a_.data(), T, q_.data(), L.bq.empty() ? nullptr : &L.bq);
                } else {
                    project(L.wq, vid.q, xn_.data(), T, q_.data(), L.bq.empty() ? nullptr : &L.bq, q8_xn ? &actq_ : nullptr, pid.q);
                }
                matmul(L.wkv_a, xn_.data(), T, kv_a_.data(), nullptr, q8_xn ? &actq_ : nullptr);
                for (int t = 0; t < T; ++t) {
                    const float* cs = cs_.data() + (size_t)t * cfg.rope_dim;
                    for (int h = 0; h < Hq; ++h) {
                        float* qh = q_.data() + (size_t)t * qd + (size_t)h * hd;
                        if (use_rope) RopeTable::apply(qh + d_nope, cs, d_rope, cfg.rope_neox);
                    }
                    float* lat = kv_a_.data() + (size_t)t * d_lat;
                    rms_norm_row(lat, L.kv_a_norm.data(), lat, d_c, cfg.rms_eps);
                    if (use_rope) RopeTable::apply(lat + d_c, cs, d_rope, cfg.rope_neox);
                    store_kv_row(lat, kv_row(slots[t], l, 0, pos[t], 0), 0, pos[t]);
                }
            } else {
                const int l_hd = L.head_dim;
                const int l_Hkv = L.num_kv_heads;
                const size_t l_qd = (size_t)Hq * l_hd;
                const size_t l_kvd = (size_t)l_Hkv * l_hd;
                const int l_rdim = L.rope_dim;
                const bool use_swa_rope = (L.is_swa && swa_rdim > 0);
                const float* cs_buf = use_swa_rope ? cs_swa_.data() : cs_.data();
                if (!L.has_kv) {
                    project(L.wq, vid.q, xn_.data(), T, q_.data(), L.bq.empty() ? nullptr : &L.bq, nullptr, pid.q);
                } else if (L.has_v_proj) {
                    const GgufMatrix* W[3] = {&L.wq, &L.wk, &L.wv};
                    const int ids[3] = {vid.q, vid.k, vid.v};
                    const int pids[3] = {pid.q, pid.k, pid.v};
                    float* ys[3] = {q_.data(), k_.data(), v_.data()};
                    const std::vector<float>* bs[3] = {&L.bq, &L.bk, &L.bv};
                    project_group(3, W, ids, xn_.data(), T, D, ys, bs, pids);
                } else {
                    const GgufMatrix* W[2] = {&L.wq, &L.wk};
                    const int ids[2] = {vid.q, vid.k};
                    const int pids[2] = {pid.q, pid.k};
                    float* ys[2] = {q_.data(), k_.data()};
                    const std::vector<float>* bs[2] = {&L.bq, &L.bk};
                    project_group(2, W, ids, xn_.data(), T, D, ys, bs, pids);
                    std::memcpy(v_.data(), k_.data(), (size_t)T * l_kvd * sizeof(float));
                }
                for (int t = 0; t < T; ++t) {
                    const float* cs = cs_buf + (size_t)t * l_rdim;
                    for (int h = 0; h < Hq; ++h) {
                        float* qh = q_.data() + (size_t)t * l_qd + (size_t)h * l_hd;
                        if (!L.q_norm.empty()) rms_norm_row(qh, L.q_norm.data(), qh, l_hd, cfg.rms_eps);
                        if (use_rope) RopeTable::apply(qh, cs, l_rdim, cfg.rope_neox);
                    }
                    if (L.has_kv) {
                        for (int h = 0; h < l_Hkv; ++h) {
                            float* kh = k_.data() + (size_t)t * l_kvd + (size_t)h * l_hd;
                            float* vh = v_.data() + (size_t)t * l_kvd + (size_t)h * l_hd;
                            if (!L.k_norm.empty()) rms_norm_row(kh, L.k_norm.data(), kh, l_hd, cfg.rms_eps);
                            if (use_rope) RopeTable::apply(kh, cs, l_rdim, cfg.rope_neox);
                            if (L.v_norm) rms_norm_no_weight_row(vh, vh, l_hd, cfg.rms_eps);
                            store_kv_row(kh, kv_row(slots[t], l, 0, pos[t], h), 0, pos[t], l);
                            store_kv_row(vh, kv_row(slots[t], l, 1, pos[t], h), 1, pos[t], l);
                        }
                    }
                }
            }
            auto t1 = clk::now();
            if (cfg.is_mla) {
                attention_mla(l, slots, pos, T);
            } else {
                attention(l, slots, pos, T);
            }
            auto t2 = clk::now();
            project(L.wo, vid.o, att_.data(), T, tmp_d_.data(), nullptr, nullptr, pid.o);
            if (!L.post_attn_norm.empty()) {
                for (int t = 0; t < T; ++t) {
                    float* row = tmp_d_.data() + (size_t)t * D;
                    rms_norm_row(row, L.post_attn_norm.data(), row, D, cfg.rms_eps);
                }
            }
            for (size_t i = 0; i < (size_t)T * D; ++i) x_[i] += tmp_d_[i];
            for (int t = 0; t < T; ++t)
                rms_norm_row(x_.data() + (size_t)t * D, L.ffn_norm.data(), xn_.data() + (size_t)t * D, D, cfg.rms_eps);
            auto t3 = clk::now();
            if (L.is_moe) {
                forward_moe_ffn(l, L, T);
            } else {
                const GgufMatrix* W[2] = {&L.w_gate, &L.w_up};
                const int ids[2] = {vid.gate, vid.up};
                const int pids[2] = {pid.gate, pid.up};
                float* ys[2] = {gate_.data(), up_.data()};
                const std::vector<float>* bs[2] = {nullptr, nullptr};
                project_group(2, W, ids, xn_.data(), T, D, ys, bs, pids);
                if (cfg.is_gemma4) {
                    for (size_t i = 0; i < (size_t)T * I; ++i) gate_[i] = gelu_tanh_f32(gate_[i]) * up_[i];
                } else {
                    for (size_t i = 0; i < (size_t)T * I; ++i) {
                        float gv = gate_[i];
                        gate_[i] = gv / (1.0f + std::exp(-gv)) * up_[i];
                    }
                }
                project(L.w_down, vid.down, gate_.data(), T, tmp_d_.data(), nullptr, nullptr, pid.down);
                if (!L.post_ffw_norm.empty()) {
                    for (int t = 0; t < T; ++t) {
                        float* row = tmp_d_.data() + (size_t)t * D;
                        rms_norm_row(row, L.post_ffw_norm.data(), row, D, cfg.rms_eps);
                    }
                }
                for (size_t i = 0; i < (size_t)T * D; ++i) x_[i] += tmp_d_[i];
                if (cfg.ple_dim > 0 && L.inp_gate.data && L.ple_proj.data) {
                    const int P = cfg.ple_dim;
                    matmul(L.inp_gate, x_.data(), T, ple_g_.data());
                    for (int t = 0; t < T; ++t) {
                        float* gt = ple_g_.data() + (size_t)t * (size_t)P;
                        const float* pt = ple_.data() + ((size_t)t * (size_t)cfg.num_layers + (size_t)l) * (size_t)P;
                        for (int p = 0; p < P; ++p) gt[p] = gelu_tanh_f32(gt[p]) * pt[p];
                    }
                    matmul(L.ple_proj, ple_g_.data(), T, tmp_d_.data());
                    if (!L.post_norm.empty()) {
                        for (int t = 0; t < T; ++t) {
                            float* row = tmp_d_.data() + (size_t)t * D;
                            rms_norm_row(row, L.post_norm.data(), row, D, cfg.rms_eps);
                        }
                    }
                    for (size_t i = 0; i < (size_t)T * D; ++i) x_[i] += tmp_d_[i];
                }
            }
            if (L.layer_output_scale != 1.0f) {
                const float ls = L.layer_output_scale;
                for (size_t i = 0; i < (size_t)T * D; ++i) x_[i] *= ls;
            }
            auto t4 = clk::now();
            if (profile_stages) {
                prof_.proj_ms += ms(t0, t1) + ms(t2, t3);
                prof_.attn_ms += ms(t1, t2);
                prof_.ffn_ms += ms(t3, t4);
            }
        }

        if (hidden_out_bf16) {
            const size_t total = (size_t)T * (size_t)D;
            hidden_out_bf16->resize(total);
            for (size_t i = 0; i < total; ++i) (*hidden_out_bf16)[i] = f32_to_bf16_rn(x_[i]);
        }
        if (!do_head || n_logits <= 0 || !logit_rows) {
            if (profile_stages) prof_.steps += 1;
            return;
        }

        auto th0 = clk::now();
        std::vector<float> hn((size_t)n_logits * D);
        for (int i = 0; i < n_logits; ++i)
            rms_norm_row(x_.data() + (size_t)logit_rows[i] * D, output_norm.data(), hn.data() + (size_t)i * D, D, cfg.rms_eps);
        logits_.resize((size_t)n_logits * cfg.vocab_size);
        project(output, vk_out_, hn.data(), n_logits, logits_.data(), nullptr, nullptr, plugin_out_);
        for (int i = 0; i < n_logits; ++i) {
            float* lr = logits_.data() + (size_t)i * cfg.vocab_size;
            for (int vi = cfg.n_vocab_tokens; vi < cfg.vocab_size; ++vi) lr[vi] = -std::numeric_limits<float>::infinity();
        }
        if (profile_stages) {
            prof_.head_ms += ms(th0, clk::now());
            prof_.steps += 1;
        }
    }

    void run_sequence(const int32_t* toks, int T, int start_pos, int slot_id) {
        std::vector<int32_t> slots((size_t)T, slot_id), pos((size_t)T);
        for (int t = 0; t < T; ++t) pos[(size_t)t] = start_pos + t;
        int last = T - 1;
        forward_core(toks, slots.data(), pos.data(), T, &last, 1);
    }

    void run_batch(const int32_t* toks, const int32_t* slots, const int32_t* pos, int B) {
        std::vector<int> rows((size_t)B);
        for (int b = 0; b < B; ++b) rows[(size_t)b] = b;
        forward_core(toks, slots, pos, B, rows.data(), B);
    }

    int32_t argmax_row(const float* l) const {
        int best = 0;
        float bv = l[0];
        for (int i = 1; i < cfg.n_vocab_tokens; ++i) {
            if (l[i] > bv) { bv = l[i]; best = i; }
        }
        return best;
    }
};

} // namespace ink
