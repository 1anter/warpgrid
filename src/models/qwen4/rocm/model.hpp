#pragma once
#include "elastic_decode.hpp"
#include "expert_offload.hpp"
#include "expert_pool.hpp"
#include "models/qwen4/config.hpp"
#include "models/qwen4/rocm/cold_moe_offload.hpp"
#include "prefix_cache.hpp"
#include "csa2_paged_pool.hpp"
#include "ngram_suffix_drafter.hpp"
#include "runtime_profile.hpp"
#include "models/qwen4/hicache_policy.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "vision_preprocess.hpp"
#include "models/inkling/rocm/kernels.hpp"
#include "models/qwen4/rocm/kernels.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <random>
#include <string>
#include <vector>

namespace ink {

struct ColdMoeMetrics;

// The default-context VRAM estimator and the loader must agree on which
// caches exist. Streamed KV snapshots are opt-in and live in host RAM.
struct Qwen4RocmCacheOptions {
    bool stream = false;
    double prefix_gb = 8.0;

    Qwen4RocmCacheOptions() {
        if (const char* s = std::getenv("WARPGRID_Q4_KV_STREAM")) stream = std::atoi(s) != 0;
        const char* pc = std::getenv("WARPGRID_Q4_PREFIX_CACHE");
        if (pc && std::atoi(pc) == 0) {
            prefix_gb = 0;
            return;
        }
        if (stream && !pc) prefix_gb = 0;
        if (const char* gb = std::getenv("WARPGRID_Q4_PREFIX_GB")) {
            char* end = nullptr;
            double cap = std::strtod(gb, &end);
            if (end != gb && !*end && std::isfinite(cap))
                prefix_gb = cap > 0.0 ? std::max(1.0, cap) : 0.0;
        }
    }
};

struct Qwen4Nvfp4Weight {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
    int N = 0;
    int K = 0;
    float global_scale = 1.0f;
};

struct Qwen4Fp8Weight {
    uint8_t* fp8 = nullptr;
    float*   d_scale = nullptr;
    int N = 0;
    int K = 0;
};

struct Qwen4HCWeights {
    __hip_bfloat16* hc_norm = nullptr;               // [hc_count * D]
    __hip_bfloat16* input_mix_weight_down = nullptr; // [hc_lowrank, hc_count * D]
    __hip_bfloat16* input_mix_weight_up = nullptr;   // [hc_count * D, hc_lowrank]
    __hip_bfloat16* block_inject_weight = nullptr;   // [hc_count, hc_count * D] (null for final mixer)
    __hip_bfloat16* down_inj_weight = nullptr;       // [hc_lowrank + hc_count, hc_count * D] stacked for 1-pass prefill GEMM
    __hip_bfloat16* down_inj_swz = nullptr;          // gfx950 wave64 16x16x32 MFMA pre-swizzled down+inj weight
    __hip_bfloat16* up_swz_weight = nullptr;         // gfx950 wave64 16x16x32 MFMA pre-swizzled up weight for fused hc_up_mix
    uint8_t* down_inj_fp8_swz = nullptr;             // gfx950 wave64 16x16x128 FP8 MFMA pre-swizzled down+inj weight
    float*   down_inj_fp8_scale = nullptr;
    uint8_t* up_fp8_swz = nullptr;                   // gfx950 wave64 16x16x128 FP8 MFMA pre-swizzled up weight
    float*   up_fp8_scale = nullptr;
    Qwen4Nvfp4Weight down_fp4;
    Qwen4Nvfp4Weight up_fp4;
};

struct Qwen4PLEWeights {
    bool present = false;
    int ple_index = 0;
    __hip_bfloat16* conv1d_w = nullptr;   // [8192, 4]
    __hip_bfloat16* key_proj = nullptr;   // [8192, 2048]
    __hip_bfloat16* value_proj = nullptr; // [2048, 2048]
    __hip_bfloat16* norm_conv = nullptr;  // [8192]
    __hip_bfloat16* norm_key = nullptr;   // [8192]
    __hip_bfloat16* norm_query = nullptr; // [8192]
    Qwen4Nvfp4Weight key_proj_fp4;
    Qwen4Nvfp4Weight value_proj_fp4;

    int64_t* d_layer_multipliers = nullptr; // [3]
    int64_t* d_head_vocab_sizes = nullptr;  // [16]
    int64_t* d_head_offsets = nullptr;      // [16]
    uint8_t** d_shard_ptrs = nullptr;       // [split_ngram_parts]
    std::vector<uint8_t*> h_shard_ptrs;
    int64_t rows_per_shard = 1250028;
    float ngram_weight_scale = 1.0f;

    // NVMe staging (WARPGRID_Q4_NVME_PLE=1): shards stay on disk; the host locates
    // rows via the bit-exact CPU mirror of qwen4_ple_ngram_lookup_kernel, stages FP8
    // bytes into h_staged, and the GPU dequant kernel reads d_staged. When false the
    // original all-resident path above is used unchanged.
    bool nvme_mode = false;
    std::vector<std::string> shard_names;   // [split_ngram_parts] safetensors tensor names
    std::vector<const uint8_t*> mapped_shards; // borrowed from st, null for pread
    std::vector<int64_t> h_mult;            // [3]  host copies of the i64 records (locate inputs)
    std::vector<int64_t> h_head_vs;         // [16]
    std::vector<int64_t> h_head_off;        // [16]
    std::vector<uint8_t> h_staged;          // host gather buffer, max_batch_tokens*16*128 bytes
    uint8_t* h_staged_pin = nullptr;        // pinned DMA staging buffer (true async H2D)
    uint8_t* d_staged = nullptr;            // device mirror of h_staged (owned_allocs)
    int64_t h_hist[2] = {0, 0};             // dedicated host copy of ple_tok_hist (NOT h_ple_hist_pre:
                                            // that field is the verify-rollback snapshot)
};

struct Qwen4LayerWeights {
    bool is_linear = true;
    int linear_idx = -1; // 0..29
    int full_idx = -1;   // 0..9

    Qwen4HCWeights attn_hc;
    Qwen4HCWeights mlp_hc;
    Qwen4PLEWeights ple;

    // Linear attention (Gated DeltaNet)
    __hip_bfloat16* lin_A_log = nullptr;       // [32]
    __hip_bfloat16* lin_dt_bias = nullptr;     // [32]
    __hip_bfloat16* lin_conv1d_w = nullptr;    // [8192, 4]
    __hip_bfloat16* lin_in_proj_qkv = nullptr; // [8192, 2048]
    __hip_bfloat16* lin_in_proj_z = nullptr;   // [4096, 2048]
    __hip_bfloat16* lin_in_proj_a = nullptr;   // [32, 2048]
    __hip_bfloat16* lin_in_proj_b = nullptr;   // [32, 2048]
    __hip_bfloat16* lin_in_proj_qkvzab = nullptr; // [12352, 2048] stacked for 1-GEMM batched decode/prefill
    __hip_bfloat16* lin_norm_w = nullptr;      // [128]
    __hip_bfloat16* lin_out_proj = nullptr;    // [2048, 4096]
    Qwen4Nvfp4Weight lin_qkv_fp4;
    Qwen4Nvfp4Weight lin_z_fp4;
    Qwen4Nvfp4Weight lin_out_fp4;
    Qwen4Fp8Weight   lin_qkvzab_fp8;
    Qwen4Fp8Weight   lin_out_fp8_w;

    // Full attention + QSA indexer
    __hip_bfloat16* attn_q_proj = nullptr; // [8192, 2048]
    __hip_bfloat16* attn_k_proj = nullptr; // [512, 2048]
    __hip_bfloat16* attn_v_proj = nullptr; // [512, 2048]
    __hip_bfloat16* attn_o_proj = nullptr; // [2048, 4096]
    __hip_bfloat16* attn_q_norm = nullptr; // [256]
    __hip_bfloat16* attn_k_norm = nullptr; // [256]
    __hip_bfloat16* idx_qk_proj = nullptr; // [640, 2048]
    __hip_bfloat16* attn_qkvi_proj = nullptr; // [9856, 2048] stacked for 1-GEMM batched decode/prefill
    __hip_bfloat16* idx_q_norm = nullptr;  // [128]
    __hip_bfloat16* idx_k_norm = nullptr;  // [128]
    Qwen4Nvfp4Weight attn_q_fp4;
    Qwen4Nvfp4Weight attn_k_fp4;
    Qwen4Nvfp4Weight attn_v_fp4;
    Qwen4Nvfp4Weight attn_o_fp4;
    Qwen4Nvfp4Weight idx_qk_fp4;
    Qwen4Fp8Weight   attn_qkvi_fp8;
    Qwen4Fp8Weight   attn_o_fp8_w;

    // MoE router + shared expert
    __hip_bfloat16* moe_gate = nullptr;           // [256, 2048]
    __hip_bfloat16* shared_gate_proj = nullptr;   // [512, 2048]
    __hip_bfloat16* shared_up_proj = nullptr;     // [512, 2048]
    __hip_bfloat16* shared_down_proj = nullptr;   // [2048, 512]
    __hip_bfloat16* shared_down_swz = nullptr;    // gfx950 wave64 16x16x32 MFMA pre-swizzled shared_down_proj
    __hip_bfloat16* shared_expert_gate = nullptr; // [1, 2048]
    __hip_bfloat16* shared_gu_glogit = nullptr;   // [256 + 512 + 512 + 16, 2048] stacked router+shared_gu+glogit for 1-GEMM batched decode
    Qwen4Nvfp4Weight shared_gate_fp4;
    Qwen4Nvfp4Weight shared_up_fp4;
    Qwen4Nvfp4Weight shared_down_fp4;
    Qwen4Fp8Weight   shared_gu_glogit_fp8;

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
    // Optional gfx950 wave64 16x16x32 MFMA pre-swizzled MoE weights (interleaved uint2 gate+up & down!)
    uint8_t* w_gu_swz = nullptr;
    uint8_t* w_gu_sc_swz = nullptr;
    uint8_t* w_down_swz = nullptr;
    uint8_t* w_down_sc_swz = nullptr;

    // Cold-MoE: when moe_cold is true the resident w_gate/w_up/w_down arrays above
    // are NULL and routed experts stream from disk through the shared VRAM pool.
    // Mirrors lw.moe_cold / lw.cold_experts in the Metal backend.
    bool moe_cold = false;
    bool moe_is_fp8 = false;
    std::vector<Qwen4ColdExpertSlices> cold_experts; // [E] disk slices
    int cold_layer_base = 0;  // global expert index base for the RAM tier (layer * E)
};

struct Qwen4Df2LayerRocm {
    __hip_bfloat16* input_ln = nullptr;
    __hip_bfloat16* post_ln = nullptr;
    __hip_bfloat16* q_norm = nullptr;
    __hip_bfloat16* k_norm = nullptr;
    __hip_bfloat16* attn_conv_base = nullptr;
    __hip_bfloat16* attn_conv_proj = nullptr;
    __hip_bfloat16* mlp_conv_base = nullptr;
    __hip_bfloat16* mlp_conv_proj = nullptr;
    __hip_bfloat16* q_proj = nullptr;
    __hip_bfloat16* k_proj = nullptr;
    __hip_bfloat16* v_proj = nullptr;
    __hip_bfloat16* o_proj = nullptr;
    __hip_bfloat16* gate_proj = nullptr;
    __hip_bfloat16* up_proj = nullptr;
    __hip_bfloat16* down_proj = nullptr;
    Qwen4Nvfp4Weight q_fp4, k_fp4, v_fp4, o_fp4, gate_fp4, up_fp4, down_fp4;
};

class Qwen4DFlash2Rocm {
public:
    SafetensorsFile st;
    hipblasHandle_t hipblas = nullptr;
    hipStream_t stream = nullptr;

    const __hip_bfloat16* target_embed_w = nullptr;
    const __hip_bfloat16* target_unembed_w = nullptr;

    int num_layers = 5;
    int hidden_size = 2048;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int inter_size = 6144;
    int block_size = 8;
    int window_size = 2048;
    int kv_cap = 2048;
    int group_size = 16;
    int sel_rank = 256;
    int32_t mask_id = 248077;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;
    int vocab_size = 248320;
    int draft_vocab_size = 65536;
    bool use_nvfp4 = false;
    bool loaded = false;

    std::vector<int> target_layer_ids = {19, 23, 27, 31, 35};

    __hip_bfloat16* df2_fc = nullptr;
    Qwen4Nvfp4Weight df2_fc_fp4;
    __hip_bfloat16* df2_hidden_norm = nullptr;
    __hip_bfloat16* df2_final_norm = nullptr;
    __hip_bfloat16* df2_sel_hproj = nullptr;
    __hip_bfloat16* df2_sel_pred_cb = nullptr;
    __hip_bfloat16* df2_sel_succ_cb = nullptr;
    std::vector<Qwen4Df2LayerRocm> layers;

    int32_t* d_draft_to_target = nullptr;
    __hip_bfloat16* d_pruned_unembed = nullptr;
    Qwen4Nvfp4Weight pruned_unembed_fp4;

    int max_slots = 4;
    std::vector<__hip_bfloat16*> k_cache;
    std::vector<__hip_bfloat16*> v_cache;

    __hip_bfloat16* d_ctx_cat = nullptr;
    __hip_bfloat16* d_ctx_fc = nullptr;
    __hip_bfloat16* d_ctx_norm = nullptr;
    __hip_bfloat16* d_ctx_k = nullptr;
    __hip_bfloat16* d_ctx_v = nullptr;
    __hip_bfloat16* d_res = nullptr;
    __hip_bfloat16* d_x = nullptr;
    __hip_bfloat16* d_xc = nullptr;
    __hip_bfloat16* d_dyn = nullptr;
    __hip_bfloat16* d_q = nullptr;
    __hip_bfloat16* d_k = nullptr;
    __hip_bfloat16* d_v = nullptr;
    __hip_bfloat16* d_attn_out = nullptr;
    __hip_bfloat16* d_proj_out = nullptr;
    __hip_bfloat16* d_mlp_g = nullptr;
    __hip_bfloat16* d_mlp_u = nullptr;
    __hip_bfloat16* d_h_sel = nullptr;
    float*          d_logits_f32 = nullptr;
    float*          d_top_v = nullptr;
    int32_t*        d_top_i = nullptr;
    int32_t*        d_anchor_tok = nullptr;
    int32_t*        d_anchor_pos = nullptr;
    int32_t*        d_draft_tok = nullptr;
    bool            use_hip_graph = true;
    std::vector<std::vector<hipGraphExec_t>> draft_graphs; // [max_slots][9]

    std::vector<void*> allocs;

    ~Qwen4DFlash2Rocm();

    void load(const std::string& df2_dir,
              const __hip_bfloat16* embed_w,
              const __hip_bfloat16* unembed_w,
              int target_vocab_size,
              hipblasHandle_t shared_hipblas,
              hipStream_t shared_stream,
              int max_ctx_chunk,
              int n_slots,
              const std::string& tokenizer_json_path,
              bool fast_nvfp4);

    void store_context_kv(const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0);

private:
    void* gpu_alloc(size_t bytes);
    void* hicache_host_alloc(size_t bytes);
    Qwen4Nvfp4Weight quant_nvfp4(const __hip_bfloat16* w, int N, int K);
    void linear_proj(const __hip_bfloat16* X, const __hip_bfloat16* W_bf16, const Qwen4Nvfp4Weight& W_fp4,
                     __hip_bfloat16* Y, int M, int N, int K);
    void linear_proj_fp32(const __hip_bfloat16* X, const __hip_bfloat16* W_bf16, const Qwen4Nvfp4Weight& W_fp4,
                          float* Y, int M, int N, int K);
};

struct Qwen4SlotState {
    // 30 linear layers
    std::vector<__hip_bfloat16*> lin_conv_state; // [3, 8192]
    std::vector<float*> lin_ssm_state;           // [32, 128, 128]

    // 10 full layers
    std::vector<__hip_bfloat16*> k_cache;    // [max_seq_len, 2, 256]
    std::vector<__hip_bfloat16*> v_cache;    // [max_seq_len, 2, 256]
    std::vector<uint8_t*> k_cache_fp8;
    std::vector<uint8_t*> v_cache_fp8;
    std::vector<float*> k_scale;
    std::vector<float*> v_scale;
    // KV_STREAM (WARPGRID_Q4_KV_STREAM): host-mapped authoritative full-seq KV mirror,
    // per full-layer; VRAM holds only a shared per-layer stage (Qwen4Model::d_{k,v}_stage).
    std::vector<__hip_bfloat16*> k_mirror;
    std::vector<__hip_bfloat16*> v_mirror;
    std::vector<Qwen4MappedKV> mapped_kv; // non-owning device aliases
    std::vector<__hip_bfloat16*> idx_k_tail; // [4, 128]
    std::vector<__hip_bfloat16*> idx_comp_k; // [max_seq_len / 4 + 2, 128]

    // PLE state
    int64_t* ple_tok_hist = nullptr;          // [2]
    __hip_bfloat16* ple_conv_state = nullptr; // [9, 8192]

    // Per-slot speculative verify rollback snapshots (L <= 8, allocated when DFlash2 is loaded)
    // S_pre-only SSM snapshot (1x state/layer) + tiny per-layer (qkv_conv, a, b) replay buffers!
    std::vector<float*> verify_ssm_snaps;
    std::vector<__hip_bfloat16*> verify_lin_qkv_conv;
    std::vector<__hip_bfloat16*> verify_lin_a;
    std::vector<__hip_bfloat16*> verify_lin_b;
    std::vector<__hip_bfloat16*> verify_conv_snaps;
    std::vector<__hip_bfloat16*> verify_qsa_tail_snaps;
    __hip_bfloat16* verify_ple_conv_snaps = nullptr;
    int64_t h_ple_hist_pre[2] = {0, 0};
    int32_t h_verify_tokens[8] = {};
    int last_verify_L = 0;
};

struct Qwen4BoundarySnapshot {
    int pos = 0;
    bool df2_valid = false;
    std::vector<__hip_bfloat16*> lin_conv_state;
    std::vector<float*>          lin_ssm_state;
    std::vector<__hip_bfloat16*> idx_k_tail;
    int64_t*                     ple_tok_hist = nullptr;
    __hip_bfloat16*              ple_conv_state = nullptr;
    std::vector<__hip_bfloat16*> df2_k_cache;
    std::vector<__hip_bfloat16*> df2_v_cache;
};

class Qwen4Model {
public:
    Qwen4Config cfg;
    SafetensorsFile st;
    hipblasHandle_t hipblas = nullptr;
    hipblasLtHandle_t hipblaslt = nullptr;
    void* d_hipblaslt_ws = nullptr;
    size_t hipblaslt_ws_bytes = 0;
    struct LtPlan {
        hipblasLtMatmulDesc_t op = nullptr;
        hipblasLtMatrixLayout_t dB = nullptr, dA = nullptr, dC = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        bool valid = false;
    };
    std::unordered_map<uint64_t, LtPlan> lt_bf16_plans;
    std::unordered_map<uint64_t, LtPlan> lt_fp8_plans;
    hipStream_t stream = nullptr;

    // PLE NVMe staging (WARPGRID_Q4_NVME_PLE=1): set in load() once validated.
    // When true the PLE shards never enter VRAM and forward paths stage rows on the host.
    bool ple_nvme_enabled = false;

    // Cold-MoE expert streaming (WARPGRID_Q4_COLD_MOE=1): shared VRAM pool of
    // routed experts, LRU-managed, fed from disk slices on miss.
    bool cold_moe_active = false;
    bool moe_is_fp8 = false;
    int cold_pool_slots = 0;
    Qwen4ColdExpertLru cold_lru;
    // Pool device buffers, contiguous [S slots] so kernels index e * stride unchanged.
    uint8_t* pool_w_gate = nullptr;    // [S, inter, D/2]
    uint8_t* pool_w_gate_sc = nullptr; // [S, inter, D/16]
    float*   pool_w_gate_gs = nullptr; // [S]
    uint8_t* pool_w_up = nullptr;      // [S, inter, D/2]
    uint8_t* pool_w_up_sc = nullptr;   // [S, inter, D/16]
    float*   pool_w_up_gs = nullptr;   // [S]
    uint8_t* pool_w_down = nullptr;    // [S, D, inter/2]
    uint8_t* pool_w_down_sc = nullptr; // [S, D, inter/16]
    float*   pool_w_down_gs = nullptr; // [S]
    // Host staging layout for one expert.
    Qwen4ColdExpertStageLayout cold_stage_layout{};
    std::vector<int32_t> h_topk;          // [max_batch_tokens * K] router output D2H
    int32_t* d_topk_pool_ids = nullptr;   // [max_batch_tokens * K] slot per token-expert
    // Reusable staging buffers for stage_cold_moe (avoid per-layer allocations).
    std::vector<uint8_t> cold_seen;       // [E] dedupe bitmap
    std::vector<int32_t> cold_unique;     // unique expert ids this call
    std::vector<int> cold_wave_slots;     // slot per unique expert
    std::vector<std::pair<int, int>> cold_misses; // (expert, slot) to load
    std::vector<int32_t> cold_e_to_slot;  // [E] expert -> slot map
    // Optional L2 host tier (WARPGRID_Q4_COLD_RAM_TIER=1): routed experts cached
    // in host RAM (full direct-mapped or --ram-budget bounded LRU) backed by
    // src/expert_offload.hpp so VRAM misses stage from RAM instead of disk pread.
    bool cold_ram_tier = false;
    Qwen4ColdRamTier cold_ram;
    uint8_t* h_cold_ram = nullptr;          // optional mapped backing for cold_ram
    const uint8_t* d_cold_ram = nullptr;    // device alias of the same allocation
    bool expert_gather = false;
    std::vector<int32_t> cold_pool_ids;   // [max_batch_tokens * K] (pageable scratch)
    int32_t* d_h_pool_ids_pinned = nullptr; // host staging for pool IDs
    int32_t* d_mapped_route = nullptr;      // optional device alias, same allocation
    // Pinned async DMA ring + ink::ExpertReadQueue for Cold-MoE expert misses
    // (eliminates pageable ROCm bounce copies and per-miss GPU stream syncs).
    static constexpr int kColdPinRing = 32;
    size_t cold_expert_stage_bytes = 0;     // 64B-aligned slot stride in h_cold_pin_ring
    uint8_t* h_cold_pin_ring = nullptr;     // [kColdPinRing * cold_expert_stage_bytes]
    hipStream_t cold_h2d_stream = nullptr;
    hipEvent_t cold_h2d_done = nullptr;
    hipEvent_t cold_pin_ev[kColdPinRing] = {};
    Qwen4ColdDmaRing<kColdPinRing> cold_dma_ring;
    ExpertReadStats cold_ring_read_stats[kColdPinRing] = {};
    double cold_ring_read_ms[kColdPinRing] = {};
    uint8_t cold_ring_ram_hit[kColdPinRing] = {};
    uint64_t cold_nvme_bytes_read = 0;
    uint64_t cold_ram_misses = 0;
    double vram_budget_gb = 0.0;
    double ram_budget_gb = 0.0;
    double hicache_ram_gb = -1.0;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;

    // Public knobs matching OpenAIServer<Qwen4Model> and main.cpp
    int max_slots = 4;
    int max_seq_len = 32768;
    int max_batch_tokens = 512;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    bool prefix_cache_enabled = true;
    int draft_k = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    std::string dflash2_dir;
    std::string loop_sidecar_path;
    std::string loop_mode = "auto";
    enum class KvDtype { BF16, FP8 };
    KvDtype kv_dtype = KvDtype::BF16;
    bool spec_ngram = false;
    std::vector<NgramSuffixDrafter> ngram_drafters;
    std::vector<bool> slot_last_draft_ngram;
    bool use_cuda_graph = true;
    bool profile_stages = false;
    bool fast_fp8 = false;
    bool batch_spec_enabled = true;

    // Dimensions (single-GPU ROCm)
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

    // Weights
    __hip_bfloat16* embed_w = nullptr;
    __hip_bfloat16* lm_head_w = nullptr;
    Qwen4Nvfp4Weight lm_head_fp4;
    Qwen4Fp8Weight   lm_head_fp8_w;
    uint8_t*         d_act_fp8 = nullptr;
    float*           d_fp8_one = nullptr;
    Qwen4HCWeights final_hc;
    std::vector<Qwen4LayerWeights> layers;

    // Per-slot state & HIP decode/verify graphs
    std::vector<Qwen4SlotState> slots;
    std::vector<Qwen4BoundarySnapshot> snapshots;
    std::vector<__hip_bfloat16*> kv_pool_k;
    std::vector<__hip_bfloat16*> kv_pool_v;
    std::vector<uint8_t*> kv_pool_k_fp8;
    std::vector<uint8_t*> kv_pool_v_fp8;
    std::vector<float*> kv_pool_k_scale;
    std::vector<float*> kv_pool_v_scale;
    std::vector<__hip_bfloat16*> kv_pool_idx_comp_k;
    std::vector<std::vector<int32_t>> slot_block_table;
    std::vector<int> slot_prefilled_pos;
    std::vector<int> slot_saved_blocks;
    std::vector<hipGraphExec_t> decode_graphs;
    std::vector<bool> decode_graph_warmed;
    std::vector<bool> decode_graph_ready;
    std::vector<std::vector<hipGraphExec_t>> verify_graphs;
    std::vector<std::vector<bool>> verify_graph_warmed;
    std::vector<hipGraphExec_t> batch_decode_graphs;
    std::vector<bool> batch_decode_graph_warmed;
    std::vector<int32_t> last_batch_decode_slots;

    // Scratch buffers
    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_argmax = nullptr;
    __hip_bfloat16* d_embed = nullptr;
    __hip_bfloat16* d_hyper = nullptr;
    // Additional in-place hyper states for consecutive prefill chunks.
    // All projections, activations and routing scratch stay chunk-sized.
    __hip_bfloat16* d_prefill_hyper = nullptr;
    int prefill_window = 0;
    __hip_bfloat16* d_hyper_alt = nullptr;
    __hip_bfloat16* d_hyper_norm = nullptr;
    __hip_bfloat16* d_hc_down = nullptr;
    __hip_bfloat16* d_hc_down_inj = nullptr;
    float*          d_hc_down_part = nullptr; // [8, max_batch_tokens, 528] split-K partial buffer for hc_down_silu_inj_mfma
    __hip_bfloat16* d_hc_up = nullptr;
    __hip_bfloat16* d_hc_inj = nullptr;
    __hip_bfloat16* d_hc_inj_alt = nullptr;
    __hip_bfloat16* d_mixed = nullptr;
    __hip_bfloat16* d_sub_out = nullptr;

    // KV_STREAM (WARPGRID_Q4_KV_STREAM): shared per-layer VRAM stage; authoritative
    // full-seq KV lives in host-mapped Qwen4SlotState::{k,v}_mirror. Prefill DMAs the
    // layer's history mirror->stage, writes new tokens into stage, persists stage->mirror.
    bool kv_stream = false;
    bool kv_gather = false;
    hipStream_t kv_copy_stream = nullptr;
    hipEvent_t kv_stage_free = nullptr;
    hipEvent_t kv_stage_ready = nullptr;
    __hip_bfloat16* d_k_stage = nullptr; // [max_seq_len, kv_heads, head_dim]
    __hip_bfloat16* d_v_stage = nullptr;

    // PLE scratch
    __hip_bfloat16* d_ple_emb = nullptr;
    __hip_bfloat16* d_ple_key = nullptr;
    __hip_bfloat16* d_ple_val = nullptr;
    __hip_bfloat16* d_ple_qnorm = nullptr;
    __hip_bfloat16* d_ple_gv = nullptr;
    __hip_bfloat16* d_ple_gv_norm = nullptr;

    // Linear attn scratch
    __hip_bfloat16* d_lin_qkv = nullptr;
    __hip_bfloat16* d_lin_qkvzab = nullptr;
    __hip_bfloat16* d_lin_qkv_conv = nullptr;
    __hip_bfloat16* d_lin_z = nullptr;
    __hip_bfloat16* d_lin_a = nullptr;
    __hip_bfloat16* d_lin_b = nullptr;
    __hip_bfloat16* d_lin_out = nullptr;

    // Chunked DeltaNet prefill scratch (C=64)
    __hip_bfloat16* d_dn_Q = nullptr;
    __hip_bfloat16* d_dn_K = nullptr;
    __hip_bfloat16* d_dn_Qs = nullptr;
    __hip_bfloat16* d_dn_Ks = nullptr;
    __hip_bfloat16* d_dn_Kbg = nullptr;
    __hip_bfloat16* d_dn_Vb = nullptr;
    float*          d_dn_G = nullptr;
    float*          d_dn_Glast = nullptr;
    float*          d_dn_beta = nullptr;
    float*          d_dn_A = nullptr;
    float*          d_dn_M = nullptr;
    __hip_bfloat16* d_dn_Twy = nullptr;
    __hip_bfloat16* d_dn_M_bf16 = nullptr;

    // Full attn + QSA scratch
    __hip_bfloat16* d_attn_qproj = nullptr;
    __hip_bfloat16* d_attn_qkvi = nullptr;
    __hip_bfloat16* d_attn_q = nullptr;
    __hip_bfloat16* d_attn_gate = nullptr;
    __hip_bfloat16* d_attn_k = nullptr;
    __hip_bfloat16* d_attn_v = nullptr;
    __hip_bfloat16* d_attn_out = nullptr;
    __hip_bfloat16* d_idx_qk = nullptr;
    __hip_bfloat16* d_idx_q = nullptr;
    float*          d_qsa_scores = nullptr;
    int32_t*        d_qsa_sel = nullptr;
    float*          d_attn_split = nullptr;
    int             attn_split_cap_ts = 0;

    // MoE scratch
    __hip_bfloat16* d_router_logits = nullptr;
    int32_t*        d_topk_ids = nullptr;
    float*          d_topk_weights = nullptr;
    int32_t*        d_moe_exp_counts = nullptr;
    int32_t*        d_moe_exp_offsets = nullptr;
    int32_t*        d_moe_exp_cursors = nullptr;
    int32_t*        d_moe_sorted_tk = nullptr;
    int32_t*        d_moe_tk_to_sorted = nullptr;
    int32_t*        d_moe_tile_buf = nullptr;
    __hip_bfloat16* d_moe_x_sorted = nullptr;
    __hip_bfloat16* d_moe_down_sorted = nullptr;
    int32_t*        d_verify_argmax = nullptr;
    __hip_bfloat16* d_moe_act = nullptr;
    __hip_bfloat16* d_shared_gate = nullptr;
    __hip_bfloat16* d_shared_up = nullptr;
    __hip_bfloat16* d_shared_out = nullptr;
    __hip_bfloat16* d_shared_glogit = nullptr;

    // LM head logits
    __hip_bfloat16* d_logits = nullptr;
    float*          d_logits_f32 = nullptr;
    std::vector<float> h_verify_logits_f32;

    // DFlash2 drafter + aux taps + batched pointer tables
    Qwen4DFlash2Rocm df2;
    __hip_bfloat16* d_aux_taps = nullptr;
    int max_batch_logits = 8;
    int32_t* d_batch_pos = nullptr;
    int64_t**        d_batch_ple_hist_ptrs = nullptr;
    __hip_bfloat16** d_batch_ple_conv_ptrs = nullptr;
    __hip_bfloat16** d_batch_conv_ptrs = nullptr;
    __hip_bfloat16** d_batch_conv_snap_ptrs = nullptr;
    float**          d_batch_ssm_ptrs = nullptr;
    float**          d_batch_ssm_snap_ptrs = nullptr;
    __hip_bfloat16** d_batch_k_ptrs = nullptr;
    __hip_bfloat16** d_batch_v_ptrs = nullptr;
    uint8_t**        d_batch_k_fp8_ptrs = nullptr;
    uint8_t**        d_batch_v_fp8_ptrs = nullptr;
    float**          d_batch_ks_ptrs = nullptr;
    float**          d_batch_vs_ptrs = nullptr;
    __hip_bfloat16** d_batch_qsa_tail_ptrs = nullptr;
    __hip_bfloat16** d_batch_qsa_comp_ptrs = nullptr;
    __hip_bfloat16** d_batch_qsa_snap_ptrs = nullptr;
    std::vector<int64_t*>        h_batch_ple_hist_ptrs;
    std::vector<__hip_bfloat16*> h_batch_ple_conv_ptrs;
    std::vector<__hip_bfloat16*> h_batch_conv_ptrs;
    std::vector<__hip_bfloat16*> h_batch_conv_snap_ptrs;
    std::vector<float*>          h_batch_ssm_ptrs;
    std::vector<float*>          h_batch_ssm_snap_ptrs;
    std::vector<__hip_bfloat16*> h_batch_k_ptrs;
    std::vector<__hip_bfloat16*> h_batch_v_ptrs;
    std::vector<uint8_t*>        h_batch_k_fp8_ptrs;
    std::vector<uint8_t*>        h_batch_v_fp8_ptrs;
    std::vector<float*>          h_batch_ks_ptrs;
    std::vector<float*>          h_batch_vs_ptrs;
    std::vector<__hip_bfloat16*> h_batch_qsa_tail_ptrs;
    std::vector<__hip_bfloat16*> h_batch_qsa_comp_ptrs;
    std::vector<__hip_bfloat16*> h_batch_qsa_snap_ptrs;

    // GPU stochastic sampling scratch (zero full-vocab D2H!)
    SampledRowSummary* d_sampled_summaries = nullptr;
    SampledCand*       d_sampled_cands = nullptr;
    SparseDryEntry*    d_dry_entries = nullptr;
    int32_t*           d_dry_offsets = nullptr;
    SampledRowSummary* h_sampled_sums_pin = nullptr;
    SampledCand*       h_sampled_cands_pin = nullptr;
    int tap_mode = 1;

    std::vector<void*> owned_allocs;
    std::vector<void*> owned_host_allocs;
    std::vector<void*> owned_pageable_host_allocs;
    bool hicache_host_backed = false;
    bool hicache_host_pinned = false;
    hipEvent_t hicache_io_ev = nullptr;
    SsdPrefixCacheStore ssd_cache;
    double load_time_s = 0.0;
    std::string gpu_name;
    double vram_total_mib = 0.0;
    bool unified_memory = false;
    bool dense_nvfp4_prequant = false;

    ~Qwen4Model();

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 4);
    void reset_cache(int slot_id = 0);
    int prefill_mega_chunk_size() const { return std::max(max_batch_tokens, prefill_window); }

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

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

    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return ssd_cache.enabled(); }
    void fill_cold_moe_metrics(ColdMoeMetrics& cm) const;
    void fill_runtime_profile(RuntimeProfile& p) const;
    bool supports_ragged_prefill() const { return false; }
    int  max_dspark_slots() const { return (df2.loaded || spec_ngram) ? (batch_spec_enabled ? max_slots : 1) : 0; }
    bool ngram_drafter_active() const { return spec_ngram; }
    bool spec_seed_history(int slot_id, const int32_t* h_tokens, int count);
    void ngram_observe(int slot_id, int start_pos, const int32_t* h_tokens, int count);
    int try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0);
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::Qwen4, df2.loaded, spec_ngram);
    }
    int  effective_batch_draft_k(int batch_size, int requested_k, bool any_stochastic = false) const {
        return elastic_batch_draft_k(
            elastic_decode_policy(), batch_size, requested_k, any_stochastic, max_batch_tokens);
    }
    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks);
    void set_common_prefix_pages(int) {}
    void copy_prefix_blocks(int slot_id, int begin, int end, bool restore, hipMemcpyKind kind);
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
    void print_loop_stats() const {}
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}
    void set_expert_pool(ExpertPoolClient* pool, int deadline_ms = kExpertPoolDefaultDeadlineMs);
    std::string expert_pool_quant_format() const;
    bool eval_routed_experts(
        int layer_idx, int T, int K,
        const uint16_t* act_bf16, const int32_t* ids, const float* weights,
        uint16_t* out_bf16);

    struct StageProfile {
        double hc_ms = 0, ple_ms = 0, lin_proj_ms = 0, deltanet_ms = 0;
        double full_proj_ms = 0, full_attn_ms = 0, moe_ms = 0, shared_ms = 0, head_ms = 0;
        int steps = 0;
    } prof;

private:
    void* gpu_alloc(size_t bytes);
    void* hicache_host_alloc(size_t bytes);
    Qwen4Nvfp4Weight quantize_nvfp4(const __hip_bfloat16* w_bf16, int N, int K);
    Qwen4Fp8Weight   quantize_fp8(const __hip_bfloat16* w_bf16, int N, int K);
    void gemm_bf16(int M, int N, int K, const __hip_bfloat16* A, const __hip_bfloat16* B, __hip_bfloat16* C);
    bool gemm_fp8(int M, int N, int K, const uint8_t* A_fp8, const float* d_a_scale,
                  const Qwen4Fp8Weight& B_fp8, __hip_bfloat16* C);
    void linear_proj(int M, int N, int K, const __hip_bfloat16* A, const __hip_bfloat16* B_bf16,
                     const Qwen4Nvfp4Weight& B_fp4, __hip_bfloat16* C);
    // Returns the number of rows in d_mixed after the final chunk.
    int forward_hidden(const int32_t* tokens, int count, int first_pos, int slot_id, bool save_verify_snaps = false);
    // NVMe PLE staging: locate rows on the host from the authoritative device token
    // history, gather FP8 bytes into ple.h_staged, and upload to ple.d_staged.
    // seq_layout: out row for (b, t, h) is ((b*L + t)*16 + h)*128 (batch) or t*16*128 (single).
    void stage_ple_nvme(const Qwen4PLEWeights& ple, const int32_t* h_tokens, int T,
                        const int32_t* h_slot_ids, int n_seqs, int L);
    // Cold-MoE staging for one MoE layer: reads d_topk_ids back to host, runs the
    // LRU, preads missed experts from disk into the pool slots, and uploads the
    // slot-per-token mapping to d_topk_pool_ids. Returns the number of waves used
    // (1 when unique experts fit the pool). Must run OUTSIDE graph capture.
    int stage_cold_moe(const Qwen4LayerWeights& lw, int layer_id, int T,
                       const int32_t* d_topk_ids_in, int32_t* d_topk_pool_ids_out);
    // Upload one staged expert blob into its VRAM pool slot on `h2d_s`; no sync.
    void upload_cold_stage_to_pool(int slot, const uint8_t* stage, hipStream_t h2d_s);
    void forward_batch_hidden(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                              int B, int L, bool save_verify_snaps = false);
    void forward_batch_hidden_gpu(int B, int L, bool save_verify_snaps, bool all_dense_attn,
                                  const int32_t* h_slots = nullptr, const int32_t* h_positions = nullptr,
                                  const int32_t* h_tokens = nullptr);
    void forward_decode_step_gpu(int slot_id);
    void forward_verify_step_gpu(int slot_id, int L);
    void forward_batch_decode_step_gpu(int B);
    void forward_batch_decode_step(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B);
    ExpertPoolClient* expert_pool_ = nullptr;
    int expert_pool_deadline_ms_ = kExpertPoolDefaultDeadlineMs;
    std::mutex expert_pool_eval_mu_;
    std::vector<uint16_t> h_pool_act_in_;
    std::vector<int32_t> h_pool_ids_;
    std::vector<float> h_pool_wts_;
    std::vector<uint16_t> h_pool_out_;
};

} // namespace ink
