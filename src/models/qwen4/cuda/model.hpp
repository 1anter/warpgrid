#pragma once
#include "certified_lm_head.hpp"
#include "elastic_decode.hpp"
#include "expert_pool.hpp"
#include "ngram_suffix_drafter.hpp"
#include "models/qwen4/config.hpp"
#include "models/qwen4/hicache_policy.hpp"
#include "models/qwen4/loop_sidecar.hpp"
#include "models/qwen4/cuda/dflash2.hpp"
#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/cuda/kv_fp8_kernels.cuh"
#include "models/qwen4/cuda/tier_manager.hpp"
#include "models/qwen4/qwen4_tier_pool.hpp"
#include "models/inkling/cuda/kernels.cuh"
#include "models/inkling/cuda/vision.hpp"
#include "prefix_cache.hpp"
#include "qwen4_expert_stream.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "ssd_prefix_cache.hpp"
#include "tp_comm.hpp"
#include "vision_preprocess.hpp"
#include <array>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ink {

struct ColdMoeMetrics;

struct RuntimeProfile;

struct Qwen4Nvfp4Weight {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
    float global_scale = 1.0f;
    bool has_custom_gs = false;
    int split_row = 0;         // SPEC-15A.3: >0 for dual-gscale stacked U8 pairs
    float global_scale_2 = 0.0f;
    int N = 0;
    int K = 0;
    bool prequant = false;
};

struct Qwen4Mxfp8Weight {
    uint8_t* fp8 = nullptr;
    uint8_t* sc = nullptr;
    int N = 0;
    int N_pad = 0;
    int K = 0;
};

struct Qwen4HCWeights {
    __nv_bfloat16* hc_norm = nullptr;               // [hc_count * D]
    __nv_bfloat16* input_mix_weight_down = nullptr; // [hc_lowrank, hc_count * D]
    __nv_bfloat16* input_mix_weight_up = nullptr;   // [hc_count * D, hc_lowrank]
    __nv_bfloat16* block_inject_weight = nullptr;   // [hc_count, hc_count * D] (null for final mixer)
    __nv_bfloat16* down_inj_weight = nullptr;       // [hc_lowrank + hc_count, hc_count * D] stacked for 1-pass prefill GEMM
    Qwen4Nvfp4Weight down_fp4;
    Qwen4Nvfp4Weight up_fp4;
    Qwen4Mxfp8Weight down_inj_mxfp8;
};

struct Qwen4PLEWeights {
    bool present = false;
    int ple_index = 0;
    __nv_bfloat16* conv1d_w = nullptr;   // [8192, 4]
    __nv_bfloat16* key_proj = nullptr;   // [8192, 2048]
    __nv_bfloat16* value_proj = nullptr; // [2048, 2048]
    __nv_bfloat16* norm_conv = nullptr;  // [8192]
    __nv_bfloat16* norm_key = nullptr;   // [8192]
    __nv_bfloat16* norm_query = nullptr; // [8192]
    Qwen4Nvfp4Weight key_proj_fp4;
    Qwen4Nvfp4Weight value_proj_fp4;

    int64_t* d_layer_multipliers = nullptr; // [3]
    int64_t* d_head_vocab_sizes = nullptr;  // [16]
    int64_t* d_head_offsets = nullptr;      // [16]
    uint8_t** d_shard_ptrs = nullptr;       // [split_ngram_parts]
    std::vector<uint8_t*> h_shard_ptrs;
    int64_t rows_per_shard = 1250028;
    float ngram_weight_scale = 1.0f;
    std::vector<SafetensorsFile::ResolvedSlice> shard_slices;

    // NVMe / Host-RAM PLE mode (0 VRAM for 19.3 GiB FP8 n-gram shards)
    bool nvme_mode = false;
    int64_t h_layer_multipliers[3] = {0, 0, 0};
    int64_t h_head_vocab_sizes[16] = {};
    int64_t h_head_offsets[16] = {};
    std::vector<std::string> shard_names;
    std::vector<const uint8_t*> shard_mmaps;
    std::vector<int64_t> shard_rows;
    std::array<uint16_t, 256> fp8_to_bf16_lut{};
    std::unique_ptr<ink::Qwen4PleOffload> offload;
};

/** Persistent worker pool for expert/PLE/embed NVMe pread batches (avoids per-layer pthread spawn/join). */
class Qwen4StreamIoPool {
public:
    explicit Qwen4StreamIoPool(int num_threads) {
        const int n = std::max(1, num_threads);
        workers_.reserve(static_cast<size_t>(n - 1));
        for (int i = 1; i < n; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }
    ~Qwen4StreamIoPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }
    Qwen4StreamIoPool(const Qwen4StreamIoPool&) = delete;
    Qwen4StreamIoPool& operator=(const Qwen4StreamIoPool&) = delete;

    void parallel_for(size_t count, const std::function<void(size_t)>& fn) {
        if (count == 0) return;
        if (workers_.empty() || count == 1) {
            for (size_t i = 0; i < count; ++i) fn(i);
            return;
        }
        next_.store(0, std::memory_order_relaxed);
        err_ = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            count_ = count;
            remaining_ = workers_.size();
            ++gen_;
        }
        cv_start_.notify_all();
        run_items();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return remaining_ == 0; });
            fn_ = nullptr;
        }
        if (err_) std::rethrow_exception(err_);
    }

private:
    void run_items() {
        try {
            for (size_t i = next_.fetch_add(1, std::memory_order_relaxed); i < count_;
                 i = next_.fetch_add(1, std::memory_order_relaxed)) {
                (*fn_)(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu_);
            if (!err_) err_ = std::current_exception();
            next_.store(count_, std::memory_order_relaxed);
        }
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen]() { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                if (remaining_ == 0) continue;
            }
            run_items();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (remaining_ > 0 && --remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::mutex err_mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    size_t remaining_ = 0;
    size_t count_ = 0;
    bool stop_ = false;
    const std::function<void(size_t)>* fn_ = nullptr;
    std::atomic<size_t> next_{0};
    std::exception_ptr err_;
};

/**
 * State of the mode in which experts, PLE rows and embedding rows are read from storage on demand:
 * a fixed pool of expert slots (host-mapped on integrated GPUs, device memory plus a pinned staging
 * buffer otherwise), the routed ids and their slot remap, and the pre-gating buffers that predict the
 * next layer's experts.
 */
struct Qwen4ContiguousExpert {
    int fd = -1;
    int fd_direct = -1;
    int reg_file_idx = -1;
    int reg_direct_idx = -1;
    size_t shard_idx = 0;
    uint64_t base_offset = 0;
    size_t total_span = 0;
    uint8_t order[6] = {0, 1, 2, 3, 4, 5};
    uint8_t gap_before[6] = {0, 0, 0, 0, 0, 0};
    bool valid = false;
};

struct Qwen4ExpertPoolBufs {
    std::unique_ptr<Qwen4ExpertSlotPool> pool;
    int slots = 0;
    size_t gate_w_one = 0;
    size_t gate_sc_one = 0;
    size_t down_w_one = 0;
    size_t down_sc_one = 0;
    size_t expert_bytes = 0;
    uint8_t* h_wg = nullptr;
    uint8_t* h_wg_sc = nullptr;
    uint8_t* h_wu = nullptr;
    uint8_t* h_wu_sc = nullptr;
    uint8_t* h_wd = nullptr;
    uint8_t* h_wd_sc = nullptr;
    float* h_gg = nullptr;
    float* h_gu = nullptr;
    float* h_gd = nullptr;
    uint8_t* d_wg = nullptr;
    uint8_t* d_wg_sc = nullptr;
    uint8_t* d_wu = nullptr;
    uint8_t* d_wu_sc = nullptr;
    uint8_t* d_wd = nullptr;
    uint8_t* d_wd_sc = nullptr;
    float* d_gg = nullptr;
    float* d_gu = nullptr;
    float* d_gd = nullptr;
    uint8_t* h_stage = nullptr;
};

struct Qwen4ExpertStream {
    Qwen4ExpertPoolBufs primary; // Q3_G32 or NVFP4 pool
    Qwen4ExpertPoolBufs q2;      // Q2_G32 pool (active for pure Q2 or mixed Q3+Q2)
    std::unique_ptr<Qwen4StreamIoPool> io_pool;
#ifdef __linux__
    std::unique_ptr<Qwen4IoUringReader> io_ring;
#endif
    std::vector<std::array<SafetensorsFile::ResolvedSlice, 6>> expert_slices;
    std::vector<Qwen4ContiguousExpert> expert_contig;
    std::vector<std::array<float, 3>> expert_gs;
    int num_experts = 0;
    bool mapped = false;
    bool prefetch = false;
    bool single_dma = true;
    bool use_io_uring = false;
    bool io_uring_reg_files = true;
    bool io_uring_fixed_buf = false;
    bool io_uring_iopoll = false;
    bool io_uring_defer_taskrun = true;
    int io_threads = 16;
    int stage_experts = 0;
    int32_t* h_ids = nullptr;
    float* h_weights = nullptr;
    int32_t* h_slots = nullptr;
    int32_t* h_spec = nullptr;
    int32_t* d_slots = nullptr;
    int32_t* d_spec = nullptr;
    float* d_spec_w = nullptr;
    __nv_bfloat16* d_spec_logits = nullptr;
    cudaEvent_t spec_ev = nullptr;
    float skip_miss_weight = 0.0f;
    int skip_min_k = 4;
    __nv_bfloat16* h_embed_rows = nullptr;
    uint8_t* h_ple_rows = nullptr;
    uint8_t* d_ple_rows = nullptr;
    SafetensorsFile::ResolvedSlice embed_slice;
    std::vector<std::array<int64_t, 2>> ple_hist;
    std::vector<void*> pinned;
    uint64_t expert_loads = 0;
    uint64_t prefetch_loads = 0;
    uint64_t skipped_misses = 0;
    uint64_t bytes_read = 0;
    double expert_io_ms = 0.0;
    double prefetch_io_ms = 0.0;
    double ple_io_ms = 0.0;
    double embed_io_ms = 0.0;
    uint64_t freq_fingerprint = 0;
    std::string freq_profile_path;
    uint64_t freq_last_saved_ops = 0;
};

struct Qwen4LayerWeights {
    bool is_linear = true;
    int linear_idx = -1; // 0..29
    int full_idx = -1;   // 0..9

    Qwen4HCWeights attn_hc;
    Qwen4HCWeights mlp_hc;
    Qwen4PLEWeights ple;

    // Linear attention (Gated DeltaNet)
    __nv_bfloat16* lin_A_log = nullptr;      // [32]
    __nv_bfloat16* lin_dt_bias = nullptr;    // [32]
    __nv_bfloat16* lin_conv1d_w = nullptr;   // [8192, 4]
    __nv_bfloat16* lin_in_proj_qkv = nullptr;// [8192, 2048]
    __nv_bfloat16* lin_in_proj_z = nullptr;  // [4096, 2048]
    __nv_bfloat16* lin_in_proj_qkvz = nullptr;// [lin_conv_dim_loc + val_dim_loc, 2048] stacked
    __nv_bfloat16* lin_in_proj_a = nullptr;  // [32, 2048]
    __nv_bfloat16* lin_in_proj_b = nullptr;  // [32, 2048]
    __nv_bfloat16* lin_in_proj_ab = nullptr; // [2 * lin_vh_loc, 2048] stacked
    __nv_bfloat16* lin_norm_w = nullptr;     // [128]
    __nv_bfloat16* lin_out_proj = nullptr;   // [2048, 4096]
    Qwen4Nvfp4Weight lin_qkv_fp4;
    Qwen4Nvfp4Weight lin_z_fp4;
    Qwen4Nvfp4Weight lin_qkvz_fp4;
    Qwen4Nvfp4Weight lin_out_fp4;
    Qwen4Mxfp8Weight lin_qkv_mxfp8;
    Qwen4Mxfp8Weight lin_z_mxfp8;
    Qwen4Mxfp8Weight lin_out_mxfp8;

    // Full attention + QSA indexer
    __nv_bfloat16* attn_q_proj = nullptr;    // [8192, 2048]
    __nv_bfloat16* attn_k_proj = nullptr;    // [512, 2048]
    __nv_bfloat16* attn_v_proj = nullptr;    // [512, 2048]
    __nv_bfloat16* attn_o_proj = nullptr;    // [2048, 4096]
    __nv_bfloat16* attn_q_norm = nullptr;    // [256]
    __nv_bfloat16* attn_k_norm = nullptr;    // [256]
    __nv_bfloat16* idx_qk_proj = nullptr;    // [640, 2048]
    __nv_bfloat16* idx_q_norm = nullptr;     // [128]
    __nv_bfloat16* idx_k_norm = nullptr;     // [128]
    Qwen4Nvfp4Weight attn_q_fp4;
    Qwen4Nvfp4Weight attn_k_fp4;
    Qwen4Nvfp4Weight attn_v_fp4;
    Qwen4Nvfp4Weight attn_kv_fp4;
    Qwen4Nvfp4Weight attn_qkvi_fp4;
    Qwen4Nvfp4QuadScale attn_qkvi_qs{};
    Qwen4Nvfp4Weight attn_o_fp4;
    Qwen4Nvfp4Weight idx_qk_fp4;
    Qwen4Mxfp8Weight attn_q_mxfp8;
    Qwen4Mxfp8Weight attn_k_mxfp8;
    Qwen4Mxfp8Weight attn_v_mxfp8;
    Qwen4Mxfp8Weight attn_o_mxfp8;
    Qwen4Mxfp8Weight idx_qk_mxfp8;

    // MoE router + shared expert
    __nv_bfloat16* moe_gate = nullptr;        // [256, 2048]
    __nv_bfloat16* shared_gate_proj = nullptr;// [512, 2048]
    __nv_bfloat16* shared_up_proj = nullptr;  // [512, 2048]
    __nv_bfloat16* shared_gate_up_proj = nullptr; // [2 * sh_inter_loc, 2048] stacked
    __nv_bfloat16* shared_down_proj = nullptr;// [2048, 512]
    __nv_bfloat16* shared_expert_gate = nullptr;// [1, 2048]
    Qwen4Nvfp4Weight shared_gate_fp4;
    Qwen4Nvfp4Weight shared_up_fp4;
    Qwen4Nvfp4Weight shared_gate_up_fp4;
    Qwen4Nvfp4Weight shared_down_fp4;
    Qwen4Mxfp8Weight shared_gate_up_mxfp8;
    Qwen4Mxfp8Weight shared_down_mxfp8;

    // MoE NVFP4 routed experts (packed [E, ...])
    uint8_t* w_gate = nullptr;    // [256, 512, 1024]
    uint8_t* w_gate_sc = nullptr; // [256, 512, 128]
    float*   w_gate_gs = nullptr; // [256]
    uint8_t* w_up = nullptr;      // [256, 512, 1024]
    uint8_t* w_up_sc = nullptr;   // [256, 512, 128]
    float*   w_up_gs = nullptr;   // [256]
    uint8_t* w_down = nullptr;    // [256, 2048, 256]
    uint8_t* w_down_sc = nullptr; // [256, 2048, 32]
    float*   w_down_gs = nullptr; // [256]
};

struct Qwen4SlotState {
    // 30 linear layers
    std::vector<__nv_bfloat16*> lin_conv_state; // [3, 8192]
    std::vector<float*> lin_ssm_state;          // [32, 128, 128]

    // 10 full layers (BF16 or SPEC-18B dynamic FP8 E4M3)
    std::vector<__nv_bfloat16*> k_cache;        // [max_seq_len, 2, 256] (BF16 mode)
    std::vector<__nv_bfloat16*> v_cache;        // [max_seq_len, 2, 256] (BF16 mode)
    std::vector<uint8_t*>       k_cache_fp8;    // [max_seq_len, 2, 256] (FP8 mode)
    std::vector<uint8_t*>       v_cache_fp8;    // [max_seq_len, 2, 256] (FP8 mode)
    std::vector<float*>         k_scale;        // [max_seq_len, 2]      (FP8 mode)
    std::vector<float*>         v_scale;        // [max_seq_len, 2]      (FP8 mode)
    std::vector<__nv_bfloat16*> idx_k_tail;     // [4, 128]
    std::vector<__nv_bfloat16*> idx_comp_k;     // [max_seq_len / 4 + 1, 128]

    // PLE state (for layer 1)
    int64_t* ple_tok_hist = nullptr;            // [2]
    int64_t* ple_tok_hist_pre = nullptr;        // [2] async D2D snapshot before verify
    __nv_bfloat16* ple_conv_state = nullptr;    // [9, 8192]

    // Per-slot speculative verify rollback snapshots (L <= 8, allocated when DFlash2 is loaded)
    std::vector<float*> verify_ssm_snaps;              // [30] each [7, H_loc, 128, 128] FP32 (slot 0 = S_pre in replay mode)
    std::vector<__nv_bfloat16*> verify_conv_snaps;     // [30] each [8, 3, lin_conv_dim] BF16
    std::vector<__nv_bfloat16*> verify_dn_qkv;         // [30] each [8, lin_conv_dim] BF16 (saved for S_pre replay)
    std::vector<__nv_bfloat16*> verify_dn_ab;          // [30] each [8, 2 * H_loc] BF16 (saved for S_pre replay)
    std::vector<__nv_bfloat16*> verify_qsa_tail_snaps; // [10] each [7, 4, 128] BF16
    __nv_bfloat16* verify_ple_conv_snaps = nullptr;    // [8, 9, 8192]
    int64_t h_ple_hist_pre[2] = {0, 0};
    int32_t h_verify_tokens[8] = {};
    int last_verify_L = 0;
    int verify_ssm_snap_cap = 0;
    bool verify_ssm_replay = false;
    __nv_bfloat16* d_vis_embeds = nullptr;
    int32_t* d_vis_pos = nullptr;
    int vis_count = 0;
    int32_t* d_mrope_pos = nullptr;
    int mrope_prompt_len = 0;
    int mrope_delta = 0;
};

struct Qwen4BoundarySnapshot {
    int pos = 0;
    bool df2_valid = false;
    std::vector<__nv_bfloat16*> lin_conv_state;
    std::vector<float*>         lin_ssm_state;
    std::vector<__nv_bfloat16*> idx_k_tail;
    int64_t*                    ple_tok_hist = nullptr;
    __nv_bfloat16*              ple_conv_state = nullptr;
    std::vector<__nv_bfloat16*> df2_k_cache;
    std::vector<__nv_bfloat16*> df2_v_cache;
};

class Qwen4Model {
public:
    Qwen4Config cfg;
    SafetensorsFile st;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    cublasLtMatmulDesc_t mxfp8_desc = nullptr;
    struct Mxfp8Plan {
        cublasLtMatrixLayout_t layoutA = nullptr;
        cublasLtMatrixLayout_t layoutB = nullptr;
        cublasLtMatrixLayout_t layoutD = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };
    std::unordered_map<uint64_t, Mxfp8Plan> mxfp8_plan_cache;
    bool has_blackwell_tc = false;
    int num_sms = 0;
    uint8_t* d_mxfp8_x = nullptr;
    uint8_t* d_mxfp8_sc = nullptr;
    void* d_lt_workspace = nullptr;
    static constexpr size_t kLtWorkspaceBytes = 16 * 1024 * 1024;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    cudaEvent_t fork_ev = nullptr;
    cudaEvent_t join_ev = nullptr;

    // Public knobs matching OpenAIServer / main.cpp expectations
    int max_slots = 4;
    int max_seq_len = 32768;
    int max_batch_tokens = 512;
    int num_kv_blocks = 0; // 0 disables paged prefix cache until wired
    int num_snapshots = 0;
    int draft_k = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    TpNcclComm tp_comm;
    std::vector<bool> peer_owned_layers;
    bool is_peer_owned_layer(int l) const {
        return l >= 0 && static_cast<size_t>(l) < peer_owned_layers.size() &&
               peer_owned_layers[static_cast<size_t>(l)];
    }
    // Per-rank sharded dimensions (equal to full cfg dims when tp_size == 1)
    int lin_kh_loc = 16;
    int lin_vh_loc = 32;
    int lin_conv_dim_loc = 8192;
    int val_dim_loc = 4096;
    int q_heads_loc = 16;
    int kv_heads_loc = 2;
    int q_dim_loc = 4096;
    int kv_dim_loc = 512;
    int sh_inter_loc = 512;
    int e_start_loc = 0;
    int e_count_loc = 256;
    std::string dflash2_dir;
    std::string loop_sidecar_path;
    std::string loop_mode = "auto";
    Qwen4LoopSidecarHost loop_host;
    Qwen4LoopStats loop_stats;
    bool use_cuda_graph = true;
    bool profile_stages = false;
    bool capture_imatrix = false; // SPEC-22: GPU-native FP64 imatrix capture (--dump-imatrix)
    double* d_imatrix_moe = nullptr;  // [num_layers, D] FP64
    double* d_imatrix_attn = nullptr; // [num_layers, D] FP64
    int64_t imatrix_tokens = 0;
    double load_time_s = 0.0; // recorded once by load() for the dashboard runtime profile
    bool fast_fp8 = false;
    bool head_nvfp4 = false;
    bool head_screen = false;
    bool head_screen_offload = false;
    int head_screen_bits = 0; // 0 = auto (6 when low_mem && head_screen_offload && K%64==0, else 8), or explicit 6|8
    bool hybrid_cpu_miss = false;
    bool spec_ngram = false; // SPEC-21: Zero-VRAM CPU N-gram / Suffix speculative decoding
    std::vector<NgramSuffixDrafter> ngram_drafters;
    std::vector<std::vector<int32_t>> h_snap_ngram_toks;
    bool draft_nvfp4 = false;
    bool user_no_graph = false;
    bool prefix_cache_enabled = true;
    bool batch_spec_enabled = true;
    bool low_mem = false;
    bool hybrid_moe = false;
    bool no_hybrid_moe = false;
    bool max_slots_explicit = false;
    bool max_chunk_explicit = false;
    double vram_budget_gb = 0.0;
    double ram_budget_gb = 0.0;
    double hicache_ram_gb = -1.0; // SPEC-23: <0 auto (Tier-2 Host RAM on <=16.5 GiB GPU), 0 off, >0 explicit GiB
    std::string ssd_cache_dir;    // SPEC-23: Tier-3 NVMe prefix cache directory (--ssd-cache)
    double ssd_cache_gb = 8.0;    // SPEC-23: Tier-3 NVMe prefix cache quota (--ssd-cache-gb)
    int cpu_threads = 0;
    bool stream_experts = false;
    /** Pre-gating prefetch of the next layer's experts while streaming; off by default, WARPGRID_Q4_STREAM_PREFETCH=1 turns it on. */
    bool stream_prefetch = false;
    /** Expert reads around the page cache (O_DIRECT) while streaming; WARPGRID_Q4_STREAM_DIRECT_IO=0 reads them buffered. */
    bool stream_direct_io = true;
    Qwen4ExpertStream xstream;
    enum class TcDtype : int { BF16 = 0, FP16 = 1, TF32 = 2, OFF = 3 };
    TcDtype tc_dtype = TcDtype::BF16;
    enum class KvDtype : int { BF16 = 0, FP8 = 1 };
    KvDtype kv_dtype = KvDtype::BF16;
    Qwen4MoeTierPool::MoeTcDtype moe_tc_dtype = Qwen4MoeTierPool::MoeTcDtype::FP16;
    int moe_tc_thresh = 8;

    // Low-mem / 3-Tier Hybrid MoE & Q3_G32 / Q2_G32 runtime state
    bool checkpoint_moe_q3 = false;
    bool checkpoint_moe_q2 = false;
    bool checkpoint_moe_fp8 = false;
    bool checkpoint_moe_mixed_q3_q2 = false;
    int num_q3_layers = 0;
    int num_q2_layers = 0;
    int num_fp8_layers = 0;
    std::vector<uint8_t> layer_moe_fmt;
    bool dense_nvfp4_prequant = false;
    bool any_custom_gs_dense = false;
    bool tiered_moe_q3 = false;
    bool nvme_embed_active = false;
    bool nvme_ple_active = false;
    const uint8_t* embed_mmap_ptr = nullptr;
    uint16_t* h_embed_pinned = nullptr;
    uint16_t* h_ple_pinned = nullptr;
    void* d_dense_dequant_scratch = nullptr;
    size_t dense_dequant_max_elems = 0;
    void* d_dense_act_scratch = nullptr;
    size_t dense_act_max_elems = 0;
    float* d_dense_out_f32 = nullptr;
    size_t dense_out_max_elems = 0;
    std::vector<std::array<int64_t, 2>> h_ple_tok_hist;
    std::vector<std::array<int64_t, 2>> h_ple_tok_hist_pre;
    std::vector<std::array<int64_t, 2>> h_snap_ple_tok_hist;
    std::vector<int32_t> h_active_tokens;
    Qwen4TierManager tier_mgr;
    Qwen4MoeTierPool moe_tier_pool;

    // SPEC-16A / SPEC-20A: Certified LM-Head Screen runtime state (opt-in via --head-screen / --head-screen-offload)
    struct Qwen4HeadScreenState {
        static constexpr int kMaxSurvivors = screen::kDefaultMaxSurvivors;
        static constexpr int kChunkRows = 8192;
        static constexpr int kLowMemChunkRows = 1024;
        bool active = false;
        bool host_offload = false;
        int bits = 8;                        // 6 (Q6_G64) or 8 (Q8_sym_row)
        int chunk_rows = kChunkRows;
        int8_t* d_q = nullptr;               // [V, K] (Q8 mode)
        float* d_scale = nullptr;            // [V] (Q8 mode)
        uint8_t* d_q6 = nullptr;             // [V, K * 3 / 4] row-planar 4+2 packed (Q6_G64 mode)
        uint16_t* d_scale_f16 = nullptr;     // [V, K / 64] IEEE FP16 group scales (Q6_G64 mode)
        float* d_err_l2 = nullptr;           // [V]
        float* d_yhat = nullptr;             // [V]
        float* d_x_norm = nullptr;           // [1]
        int32_t* d_lmax_ord = nullptr;       // [1]
        int32_t* d_survivors = nullptr;      // [kMaxSurvivors]
        int32_t* d_surv_count = nullptr;     // [1]
        int32_t* d_nonfinite = nullptr;      // [1]
        float* d_surv_logits = nullptr;      // [kMaxSurvivors]
        int32_t* d_need_fallback = nullptr;  // [1]
        uint32_t* d_hist = nullptr;          // [256] SPEC-20C top-k lower-bound histogram (1 KiB)
        float* d_thresh_f32 = nullptr;       // [1] SPEC-20C resolved certified threshold
        float* d_lmax_safe_f32 = nullptr;    // [1] SPEC-20C BF16-safe max lower bound
        float* d_pruned_mass_ub = nullptr;   // [1] SPEC-20C tail-mass upper bound
        __nv_bfloat16* d_packed_surv_bf16 = nullptr; // alias of d_chunk_bf16 [0..kMaxSurvivors) (host_offload mode)
        __nv_bfloat16* d_chunk_bf16 = nullptr;       // [chunk_rows, K] (host_offload chunked fallback & quant staging)
        std::vector<uint16_t> h_lm_head_bf16;        // [V, K] exact BF16 in Host RAM (host_offload mode)
        uint16_t* h_packed_surv_pinned = nullptr;    // [kMaxSurvivors, K] pinned H2D staging
        int32_t* h_meta_pinned = nullptr;            // [4 + kMaxSurvivors] pinned D2H staging
        float* h_surv_logits_pinned = nullptr;       // [kMaxSurvivors + 1] pinned D2H logits + pruned_mass_ub
        HeadScreenStats stats{};
    } head_screen_state;

    // Weights
    __nv_bfloat16* embed_w = nullptr;       // [vocab, D]
    __nv_bfloat16* lm_head_w = nullptr;     // [vocab, D] (rank 0)
    Qwen4Nvfp4Weight lm_head_fp4;           // [vocab, D] (rank 0)
    __nv_bfloat16* lm_head_w_loc = nullptr; // [vocab_count_loc, D] (sharded across TP ranks)
    Qwen4Nvfp4Weight lm_head_fp4_loc;       // [vocab_count_loc, D] (sharded across TP ranks)
    int vocab_start_loc = 0;
    int vocab_count_loc = 0;
    float* d_verify_argmax_val = nullptr;   // [8] local max logit values for TP-sharded argmax
    Qwen4HCWeights final_hc;
    std::vector<Qwen4LayerWeights> layers;

    // Per-slot state & CUDA decode/verify graphs
    std::vector<Qwen4SlotState> slots;
    std::vector<Qwen4BoundarySnapshot> snapshots;
    std::vector<__nv_bfloat16*> kv_pool_k;          // [10] each [num_kv_blocks, kKvBlockSize, kv_heads_loc, head_dim]
    std::vector<__nv_bfloat16*> kv_pool_v;          // [10] each [num_kv_blocks, kKvBlockSize, kv_heads_loc, head_dim]
    std::vector<uint8_t*>       kv_pool_k_fp8;      // [10] each [num_kv_blocks, kKvBlockSize, kv_heads_loc, head_dim]
    std::vector<uint8_t*>       kv_pool_v_fp8;      // [10] each [num_kv_blocks, kKvBlockSize, kv_heads_loc, head_dim]
    std::vector<float*>         kv_pool_k_scale;    // [10] each [num_kv_blocks, kKvBlockSize, kv_heads_loc]
    std::vector<float*>         kv_pool_v_scale;    // [10] each [num_kv_blocks, kKvBlockSize, kv_heads_loc]
    std::vector<__nv_bfloat16*> kv_pool_idx_comp_k; // [10] each [num_kv_blocks, kKvBlockSize / 4, indexer_head_dim]
    std::vector<std::vector<int32_t>> slot_block_table;
    std::vector<int> slot_prefilled_pos;
    std::vector<int> slot_saved_blocks;
    std::vector<cudaGraphExec_t> decode_graphs;
    std::vector<cudaGraphExec_t> stream_lin_pre_graphs;
    std::vector<bool> decode_graph_ready;
    struct LoopDecodeGraphs {
        cudaGraphExec_t g0 = nullptr;       // Embed + Prelude + anchor + pre_snap + Pass 0 + syn1
        cudaGraphExec_t g1 = nullptr;       // s_prev + p1_snap + restore pre + Entry[0] + Pass 1 + syn2
        cudaGraphExec_t g2 = nullptr;       // s_prev + restore pre + Entry[1] + Pass 2
        cudaGraphExec_t grestore = nullptr; // restore p1_snap
        cudaGraphExec_t gcoda = nullptr;    // Coda + final HC + lm_head + argmax
        bool ready = false;
    };
    std::vector<LoopDecodeGraphs> decode_loop_graphs;
    struct TieredDecodeGraphs {
        std::vector<cudaGraphExec_t> pre_moe; // [num_layers] dense segment before layer l MoE
        std::vector<cudaGraphExec_t> shared;  // [num_layers] shared expert on aux_stream
        cudaGraphExec_t coda = nullptr;       // final post-MoE + final_hc -> d_mixed
        bool handoff_captured = false;        // SPEC-20B: pre_moe[l] exports zero-sync handoff
        bool ready = false;
    };
    std::vector<TieredDecodeGraphs> tiered_decode_graphs;
    bool use_tiered_graphs = true; // disabled if user_no_graph || tp_size > 1 || loop_host.active()

    struct LoopCoreSnap {
        std::vector<__nv_bfloat16*> lin_conv;
        std::vector<float*> lin_ssm;
        std::vector<__nv_bfloat16*> qsa_tail;
    };
    std::vector<int> loop_core_lin_ids;
    std::vector<int> loop_core_full_ids;
    float* d_loop_entry_norm_s_w = nullptr;
    float* d_loop_entry_norm_a_w = nullptr;
    __nv_bfloat16* d_loop_entry_a = nullptr;
    __nv_bfloat16* d_loop_entry_b = nullptr;
    std::vector<float*> d_loop_entry_gs_tanh;
    std::vector<float*> d_loop_entry_gm_eff;
    std::vector<float*> d_loop_mixer_norm_w;
    std::vector<__nv_bfloat16*> d_loop_mixer_a;
    std::vector<__nv_bfloat16*> d_loop_mixer_b;
    std::vector<std::vector<float*>> d_loop_mixer_g_eff;
    std::vector<std::vector<float*>> d_loop_mixer_dk_eff;
    __nv_bfloat16* d_loop_anchor = nullptr;
    __nv_bfloat16* d_loop_s_prev = nullptr;
    __nv_bfloat16* d_loop_out_adapt = nullptr;
    float* d_loop_cat = nullptr;
    float* d_loop_s_hat = nullptr;
    float* d_loop_mid = nullptr;
    float* d_loop_delta = nullptr;
    float* d_loop_af_rms = nullptr;
    float* d_loop_syndrome = nullptr;
    uint8_t* d_loop_mask1 = nullptr;
    uint8_t* d_loop_mask2 = nullptr;
    std::vector<LoopCoreSnap> loop_pre_snaps;
    std::vector<LoopCoreSnap> loop_p1_snaps;
    std::vector<__nv_bfloat16*> loop_p1_k;
    std::vector<__nv_bfloat16*> loop_p1_v;
    std::vector<__nv_bfloat16*> loop_p1_idx_comp_k;
    std::vector<std::vector<cudaGraphExec_t>> verify_graphs;       // [slot][L=0..8]
    std::vector<std::vector<cudaGraphExec_t>> rollback_graphs;     // [slot][accepted_len=0..7]
    std::vector<std::vector<cudaGraphExec_t>> batch_verify_graphs; // [B=0..max_slots][L=0..8] dense
    std::vector<std::vector<cudaGraphExec_t>> batch_sparse_graphs; // [B=0..max_slots][L=0..8] sparse/mixed QSA

    // Scratch buffers (sized for max_batch_tokens)
    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_argmax = nullptr;
    __nv_bfloat16* d_embed = nullptr;      // [max_T, D]
    __nv_bfloat16* d_hyper = nullptr;      // [max_T, 4*D]
    __nv_bfloat16* d_hyper_norm = nullptr; // [max_T, 4*D]
    __nv_bfloat16* d_hc_down = nullptr;    // [max_T, 256]
    __nv_bfloat16* d_hc_up = nullptr;      // [max_T, 4*D]
    __nv_bfloat16* d_hc_inj = nullptr;     // [max_T, 4]
    __nv_bfloat16* d_mixed = nullptr;      // [max_T, D]
    __nv_bfloat16* d_sub_out = nullptr;    // [max_T, D]

    // PLE scratch
    __nv_bfloat16* d_ple_emb = nullptr;    // [max_T, 2048]
    __nv_bfloat16* d_ple_key = nullptr;    // [max_T, 8192]
    __nv_bfloat16* d_ple_val = nullptr;    // [max_T, 2048]
    __nv_bfloat16* d_ple_qnorm = nullptr;  // [max_T, 8192]
    __nv_bfloat16* d_ple_gv = nullptr;     // [max_T, 8192]
    __nv_bfloat16* d_ple_gv_norm = nullptr;// [max_T, 8192]

    // Linear attn scratch
    __nv_bfloat16* d_lin_qkvz = nullptr;     // [max_T, lin_conv_dim + val_dim]
    __nv_bfloat16* d_lin_qkv = nullptr;      // [max_T, 8192]
    __nv_bfloat16* d_lin_qkv_conv = nullptr; // [max_T, 8192]
    __nv_bfloat16* d_lin_z = nullptr;        // [max_T, 4096]
    __nv_bfloat16* d_lin_ab = nullptr;       // [max_T, 64]
    __nv_bfloat16* d_lin_a = nullptr;        // [max_T, 32]
    __nv_bfloat16* d_lin_b = nullptr;        // [max_T, 32]
    __nv_bfloat16* d_lin_out = nullptr;      // [max_T, 4096]
    // Chunked WY DeltaNet prefill scratch (C=64, D=128, BF16 TC + FP32 state)
    __nv_bfloat16* d_dn_Q = nullptr;         // [lin_vh_loc, max_T, 128] (reused as W)
    __nv_bfloat16* d_dn_K = nullptr;         // [lin_vh_loc, max_T, 128] (reused as U)
    __nv_bfloat16* d_dn_Qs = nullptr;        // [lin_vh_loc, max_T, 128]
    __nv_bfloat16* d_dn_Ks = nullptr;        // [lin_vh_loc, max_T, 128]
    __nv_bfloat16* d_dn_Kbg = nullptr;       // [lin_vh_loc, max_T, 128]
    __nv_bfloat16* d_dn_Vb = nullptr;        // [lin_vh_loc, max_T, 128] (reused as O)
    __nv_bfloat16* d_dn_S_bf16 = nullptr;    // [lin_vh_loc, 128, 128]
    float*         d_dn_A = nullptr;         // [lin_vh_loc, max_chunks, 64, 64]
    float*         d_dn_M = nullptr;         // [lin_vh_loc, max_chunks, 64, 64]
    __nv_bfloat16* d_dn_Twy = nullptr;       // [lin_vh_loc, max_chunks, 64, 64]
    __nv_bfloat16* d_dn_M_bf16 = nullptr;    // [lin_vh_loc, max_chunks, 64, 64]
    float*         d_dn_G = nullptr;         // [lin_vh_loc, max_T]
    float*         d_dn_Glast = nullptr;     // [lin_vh_loc, max_chunks]
    float*         d_dn_beta = nullptr;      // [lin_vh_loc, max_T]

    // Full attn + QSA scratch
    __nv_bfloat16* d_attn_qproj = nullptr; // [max_T, 8192]
    __nv_bfloat16* d_attn_q = nullptr;     // [max_T, 4096]
    __nv_bfloat16* d_attn_gate = nullptr;  // [max_T, 4096]
    __nv_bfloat16* d_attn_k = nullptr;     // [max_T, 512]
    __nv_bfloat16* d_attn_v = nullptr;     // [max_T, 512]
    __nv_bfloat16* d_attn_kv = nullptr;    // [2 * 512] T=1 stacked K+V scratch
    __nv_bfloat16* d_attn_qkvi = nullptr;  // [q_dim*2 + 2*kv_dim + idx_qk_dim] T=1 stacked Q+K+V+IdxQK scratch
    __nv_bfloat16* d_attn_out = nullptr;   // [max_T, 4096]
    __nv_bfloat16* d_idx_qk = nullptr;     // [max_T, 640]
    __nv_bfloat16* d_idx_q = nullptr;      // [max_T, 512]
    float*         d_qsa_scores = nullptr; // [max_T, max_groups]
    int32_t*       d_qsa_sel = nullptr;    // [max_T, group_budget]
    float*         d_attn_part_o = nullptr;  // [8, Hq, 8, 256] Split-K FlashDecoding partial O
    float*         d_attn_part_ml = nullptr; // [8, Hq, 8, 2] Split-K FlashDecoding partial (m, l)

    // MoE scratch
    __nv_bfloat16* d_router_logits = nullptr; // [max_T, 256]
    int32_t*       d_topk_ids = nullptr;      // [max_T, 8]
    float*         d_topk_weights = nullptr;  // [max_T, 8]
    int32_t*       d_moe_exp_counts = nullptr;// [256]
    int32_t*       d_moe_exp_offsets = nullptr;// [257]
    int32_t*       d_moe_exp_cursors = nullptr;// [256]
    int32_t*       d_moe_sorted_tk = nullptr; // [max_T * 8]
    int32_t*       d_moe_tk_to_sorted = nullptr;// [max_T * 8]
    __nv_bfloat16* d_moe_x_sorted = nullptr;  // [max_T * 8, D]
    __nv_bfloat16* d_moe_down_sorted = nullptr;// [max_T * 8, D]
    int32_t*       d_verify_argmax = nullptr; // [8]
    __nv_bfloat16* d_moe_act = nullptr;       // [max_T * 8, 512]
    __nv_bfloat16* d_shared_gate_up = nullptr;// [max_T, 1024]
    __nv_bfloat16* d_shared_gate = nullptr;   // [max_T, 512]
    __nv_bfloat16* d_shared_up = nullptr;     // [max_T, 512]
    __nv_bfloat16* d_shared_out = nullptr;    // [max_T, D]
    __nv_bfloat16* d_shared_glogit = nullptr; // [max_T, 1]

    // LM head logits [max_batch_logits * vocab_size] + GPU sampled verify extraction buffers
    __nv_bfloat16* d_logits = nullptr;
    float*         d_logits_f32 = nullptr;
    std::vector<float> h_verify_logits_f32;
    SampledRowSummary* d_sampled_summaries = nullptr;
    SampledCand*       d_sampled_cands = nullptr;
    SparseDryEntry*    d_dry_entries = nullptr;
    int32_t*           d_dry_offsets = nullptr;
    SampledRowSummary* h_sampled_sums_pin = nullptr;
    SampledCand*       h_sampled_cands_pin = nullptr;

    // DFlash2 drafter + 5 aux tap buffers [5, max_T, D] + batched pointer tables
    Qwen4DFlash2 df2;
    Qwen4VisionCuda vision;
    bool disable_vision = false;
    __nv_bfloat16* d_aux_taps = nullptr;
    int max_batch_logits = 8;
    int32_t* d_batch_pos = nullptr;
    __nv_bfloat16** d_batch_conv_ptrs = nullptr;
    __nv_bfloat16** d_batch_conv_snap_ptrs = nullptr;
    float**         d_batch_ssm_ptrs = nullptr;
    float**         d_batch_ssm_snap_ptrs = nullptr;
    __nv_bfloat16** d_batch_k_ptrs = nullptr;
    __nv_bfloat16** d_batch_v_ptrs = nullptr;
    uint8_t**       d_batch_k_fp8_ptrs = nullptr;
    uint8_t**       d_batch_v_fp8_ptrs = nullptr;
    float**         d_batch_k_scale_ptrs = nullptr;
    float**         d_batch_v_scale_ptrs = nullptr;
    __nv_bfloat16** d_batch_qsa_tail_ptrs = nullptr;
    __nv_bfloat16** d_batch_qsa_comp_ptrs = nullptr;
    __nv_bfloat16** d_batch_qsa_snap_ptrs = nullptr;
    int64_t**       d_batch_ple_hist_ptrs = nullptr;
    __nv_bfloat16** d_batch_ple_conv_ptrs = nullptr;
    __nv_bfloat16** d_batch_ple_snap_ptrs = nullptr;
    // Pre-allocated host staging tables for forward_batch_hidden (zero per-step heap allocs)
    std::vector<int32_t>        last_batch_decode_slots;
    std::vector<__nv_bfloat16*> h_batch_conv_ptrs;
    std::vector<__nv_bfloat16*> h_batch_conv_snap_ptrs;
    std::vector<float*>         h_batch_ssm_ptrs;
    std::vector<float*>         h_batch_ssm_snap_ptrs;
    std::vector<__nv_bfloat16*> h_batch_k_ptrs;
    std::vector<__nv_bfloat16*> h_batch_v_ptrs;
    std::vector<uint8_t*>       h_batch_k_fp8_ptrs;
    std::vector<uint8_t*>       h_batch_v_fp8_ptrs;
    std::vector<float*>         h_batch_k_scale_ptrs;
    std::vector<float*>         h_batch_v_scale_ptrs;
    std::vector<__nv_bfloat16*> h_batch_qsa_tail_ptrs;
    std::vector<__nv_bfloat16*> h_batch_qsa_comp_ptrs;
    std::vector<__nv_bfloat16*> h_batch_qsa_snap_ptrs;
    std::vector<int64_t*>       h_batch_ple_hist_ptrs;
    std::vector<__nv_bfloat16*> h_batch_ple_conv_ptrs;
    std::vector<__nv_bfloat16*> h_batch_ple_snap_ptrs;
    int tap_mode = 1; // 1=d_mixed entering layer l+1 (exact RadixArk DFlash2 tap!)

    // SPEC-23: 3-Tier HiCache (Tier-2 Host RAM + Tier-3 NVMe SSD) runtime state
    bool hicache_host_backed = false;
    bool hicache_host_pinned = false;
    cudaEvent_t hicache_io_ev = nullptr; // fences both D2H save and H2D restore on stream
    SsdPrefixCacheStore ssd_cache;
    uint64_t hicache_saves = 0;
    uint64_t hicache_restores = 0;
    uint64_t hicache_bytes_saved = 0;
    uint64_t hicache_bytes_restored = 0;

    // Owned GPU & host allocations freed in destructor
    std::vector<void*> owned_allocs;
    std::vector<void*> owned_host_allocs;
    std::vector<void*> owned_pageable_host_allocs;

    ~Qwen4Model();

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 4);
    void reset_cache(int slot_id = 0);

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

    // Continuous-batching & OpenAIServer compatibility methods
    void forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int32_t* h_out_tokens);
    void forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    // Optional features (variadic stubs until wired in hill-climbing)
    bool has_vision() const { return vision.loaded; }
    int  vision_patch_size() const { return cfg.vision_patch_size; }
    int  vision_merge_size() const { return cfg.vision_spatial_merge_size; }
    bool ssd_cache_enabled() const { return ssd_cache.enabled(); }
    void fill_cold_moe_metrics(ColdMoeMetrics& cm) const;
    void fill_runtime_profile(RuntimeProfile& p) const; // startup only
    bool supports_ragged_prefill() const { return false; }
    int  max_dspark_slots() const { return (df2.loaded || spec_ngram) ? (batch_spec_enabled ? max_slots : 1) : 0; }
    ElasticDecodePolicy elastic_decode_policy() const {
        auto pol = elastic_policy_for(ElasticModelFamily::Qwen4, df2.loaded, spec_ngram);
        static const int env_max_spec_b = []() {
            const char* env = std::getenv("WARPGRID_Q4_BATCH_SPEC_MAX_B");
            return env ? std::atoi(env) : -1;
        }();
        if (env_max_spec_b >= 0) {
            pol.max_batch_spec_b = env_max_spec_b;
        }
        return pol;
    }
    int  effective_batch_draft_k(int batch_size, int requested_k, bool any_stochastic = false) const {
        return elastic_batch_draft_k(
            elastic_decode_policy(), batch_size, requested_k, any_stochastic, max_batch_tokens);
    }
    void clear_slot_vision(int slot_id);
    void prepare_slot_mrope(int slot_id, const std::vector<PreprocessedImage>& images,
                            const std::vector<int32_t>& prompt_ids, int32_t image_token_id);
    void prepare_slot_vision(int slot_id, const std::vector<PreprocessedImage>& images,
                             const std::vector<int32_t>& prompt_ids, int32_t image_token_id);
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks);
    void set_common_prefix_pages(int) {}
    void save_boundary_snapshot(int slot_id, int snap_id);
    void restore_boundary_snapshot(int slot_id, int snap_id);
    bool export_prefix_to_ssd(int slot_id, const std::vector<int64_t>& tokens,
                              int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id);
    bool import_prefix_from_ssd(const std::vector<int64_t>& prompt_tokens,
                                RadixPrefixCache& pcache, PrefixMatch& out_match);
    int dspark_swa_window() const { return df2.loaded ? df2.window_size : 0; }
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0);
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B);
    int try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0);
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                      const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B, int num_draft, int32_t* h_out_drafts_flat,
                            const DFlash2SelectParams* h_sel_params = nullptr,
                            DraftTokenDist* h_out_q_flat = nullptr);
    void forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id = 0);
    void forward_batch_verify_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int L, int32_t* h_out_tokens);
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int L, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker = nullptr,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr,
        int slot_id = 0);
    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps,
        std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers,
        SpecVerifyResult* h_out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);
    void rollback_conv_states(int accepted_len, int slot_id = 0);
    void rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B);
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    void reset_profile();
    void print_profile();
    void enable_imatrix_capture(bool enable);
    void save_imatrix(const std::string& path) const;
    void reset_loop_stats() { loop_stats.reset(); }
    void print_loop_stats() const { loop_stats.print_summary("warpgrid-qwen4-cuda"); }
    void print_ngram_stats() const;
    Qwen4LoopStats get_loop_stats() const { return loop_stats; }
    void run_tp_worker_loop();
    void shutdown_tp_workers();

    struct StageProfile {
        double hc_ms = 0, ple_ms = 0, lin_proj_ms = 0, deltanet_ms = 0;
        double full_proj_ms = 0, full_attn_ms = 0, moe_ms = 0, shared_ms = 0, head_ms = 0;
        int steps = 0;
    } prof;

private:
    void* gpu_alloc(size_t bytes);
    void* hicache_host_alloc(size_t bytes);
    Qwen4CudaSsdLayout build_ssd_layout() const;
    Qwen4CudaHostPoolView build_host_pool_view(int snap_id) const;
    Qwen4Nvfp4Weight quantize_nvfp4(const __nv_bfloat16* w_bf16, int N, int K, bool force = false);
    Qwen4Mxfp8Weight quantize_mxfp8(const __nv_bfloat16* w_bf16, int N, int K);
    void gemm_mxfp8(int M, const Qwen4Mxfp8Weight& W, const __nv_bfloat16* A, __nv_bfloat16* C,
                    bool reuse_quant_x = false,
                    const uint8_t* ext_x = nullptr, const uint8_t* ext_sc = nullptr);
    void gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C);
    void allreduce_hc_inject_rmsnorm(__nv_bfloat16* sub_out, const __nv_bfloat16* next_norm_w,
                                     __nv_bfloat16* hyper_norm_out, int T,
                                     uint8_t* mxfp8_out = nullptr, uint8_t* mxfp8_sc_out = nullptr,
                                     const __nv_bfloat16* shared_out = nullptr,
                                     const __nv_bfloat16* shared_glogit = nullptr);
    void linear_proj(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B_bf16,
                     const Qwen4Nvfp4Weight& B_fp4, __nv_bfloat16* C,
                     const Qwen4Mxfp8Weight* B_mxfp8 = nullptr, bool reuse_quant_x = false);
    void compute_lm_head_logits(int M, const __nv_bfloat16* A, __nv_bfloat16* C);
    int32_t compute_lm_head_greedy_screened(const __nv_bfloat16* last_h);
    bool compute_lm_head_sampled_screened_dist(
        const __nv_bfloat16* last_h, float temp, float top_p,
        int32_t bias_tok, float bias_val, int top_k, float min_p,
        const std::vector<std::pair<int32_t, float>>* dry_penalties,
        std::vector<std::pair<double, int32_t>>& out_dist);
    bool compute_lm_head_sampled_screened(
        const __nv_bfloat16* last_h, float temp, float top_p, std::mt19937& rng,
        int32_t bias_tok, float bias_val, int top_k, float min_p,
        const std::vector<std::pair<int32_t, float>>* dry_penalties, int32_t& out_tok);
    void ngram_observe(int slot_id, int start_pos, const int32_t* h_tokens, int count);
    void linear_proj_on_stream(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B_bf16,
                               const Qwen4Nvfp4Weight& B_fp4, __nv_bfloat16* C, cudaStream_t s);
    void run_dense_nvfp4_tc_slice(int M, int N, int K, const __nv_bfloat16* A,
                                  const uint8_t* w_fp4, const uint8_t* w_sc, float gs,
                                  __nv_bfloat16* C, int ldc);
    void run_embed_lookup(const int32_t* h_tokens, int T);
    void run_ple_ngram_lookup_single(const Qwen4PLEWeights& ple, const int32_t* h_tokens, int T, int slot_id);
    void run_ple_ngram_lookup_batch(const Qwen4PLEWeights& ple, const int32_t* h_tokens, const int32_t* h_slots, int B, int L);
    void run_moe_layer(int l, int T, cudaStream_t s, bool handoff_pre_exported = false);
    void forward_hidden(const int32_t* h_tokens, int T, int start_pos, int slot_id, bool save_verify_snaps = false);
    void destroy_tiered_decode_graphs(TieredDecodeGraphs& tg);
    void capture_tiered_decode_graphs(int slot_id);
    void forward_hidden_tiered_t1_graphed(int32_t tok, int start_pos, int slot_id);
    void forward_batch_hidden(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                              int B, int L, bool save_verify_snaps = false);
    void forward_batch_hidden_gpu(int B, int L, bool save_verify_snaps, bool all_dense_attn,
                                  const int32_t* h_slots = nullptr, const int32_t* h_positions = nullptr);
    void forward_decode_step_gpu(int slot_id);
    void init_loop_sidecar();
    void run_loop_entry(int T, int p_idx, const __nv_bfloat16* anchor, const __nv_bfloat16* s_prev, __nv_bfloat16* out);
    void run_loop_mixer(int T, int p_idx, int m_idx, __nv_bfloat16* x, const __nv_bfloat16* m_prev);
    void loop_cache_xfer_single(int slot_id, int start_pos, int T, bool is_restore, bool use_p1_snap, bool include_kv);
    void loop_cache_xfer_dpos(int slot_id, bool is_restore, bool use_p1_snap, bool include_kv);
    void loop_cache_xfer_batch(const int32_t* h_slots, const int32_t* h_positions, int B, int L,
                               bool is_restore, bool use_p1_snap, bool include_kv);
    void forward_decode_loop_segment_gpu(int slot_id, int seg_id);
    void forward_verify_step_gpu(int slot_id, int L);
    void forward_batch_decode_step_gpu(int B, bool all_dense_attn = true);
    void forward_batch_decode_step(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B);
    void forward_batch_verify_step_gpu(int B, int L, bool all_dense_attn = true);
    void* pinned_alloc(size_t bytes, bool mapped);
    void release_weight(const void* p);
    void setup_expert_stream();
    void save_xstream_freq_profile();
    void read_experts(Qwen4ExpertPoolBufs& pb, uint8_t fmt, const std::vector<Qwen4ExpertLoad>& loads, bool prefetch);
    void stream_embed(const int32_t* h_tokens, int T);
    void stream_ple(const Qwen4PLEWeights& ple, int slot_id, const int32_t* h_tokens, int T);
    void stream_moe(int layer, int T);

public:
    void set_expert_pool(ExpertPoolClient* pool, int deadline_ms = kExpertPoolDefaultDeadlineMs);
    std::string expert_pool_quant_format() const;
    bool eval_routed_experts(
        int layer_idx, int T, int K,
        const uint16_t* act_bf16, const int32_t* ids, const float* weights,
        uint16_t* out_bf16);

private:
    ExpertPoolClient* expert_pool_ = nullptr;
    int expert_pool_deadline_ms_ = kExpertPoolDefaultDeadlineMs;
    std::mutex expert_pool_eval_mu_;
    std::vector<uint16_t> h_pool_act_in_;
    std::vector<int32_t> h_pool_ids_;
    std::vector<float> h_pool_wts_;
    std::vector<uint16_t> h_pool_out_;
};

} // namespace ink
