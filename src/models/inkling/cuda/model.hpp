#pragma once
#ifdef WARPGRID_METAL
#include "models/inkling/metal/model.hpp"
#elif defined(WARPGRID_ROCM)
#include "models/inkling/rocm/model.hpp"
#else
#include "elastic_decode.hpp"
#include "models/inkling/config.hpp"
#include "models/inkling/cuda/dspark.hpp"
#include "prefix_cache.hpp"
#include "hicache_policy.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "sealkv.cuh"
#include "ssd_prefix_cache.hpp"
#include "tier_manager.hpp"
#include "tp_comm.hpp"
#include "models/inkling/cuda/vision.hpp"
#include "vision_preprocess.hpp"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

struct RuntimeProfile;
struct ColdMoeMetrics;

struct LayerWeights {
    bool is_local = true;
    bool is_loop_core = false;
    bool is_mxfp8 = false;
    bool is_q3 = false;
    bool is_q2 = false;

    // Norms
    __nv_bfloat16* attn_norm = nullptr; // [D] (local) or [3, D] stacked (q, k, v) for global
    __nv_bfloat16* mlp_norm = nullptr;  // [D]

    // Attention projections (BF16 for prefill + per-row FP8 E4M3 for M=1..8 decode/verify!)
    __nv_bfloat16* w_qrgs = nullptr;    // [6552, 2304] stacked [wq(3072), wr(384), gate_attn(3072), sink_proj(24)]
    __nv_bfloat16* w_kv = nullptr;      // [2048, 2304] stacked [wk(1024), wv(1024)]
    uint8_t* w_qrgs_fp8 = nullptr;      // [6552, 2304] FP8 E4M3
    float*   w_qrgs_sc  = nullptr;      // [6552]
    uint8_t* w_kv_fp8   = nullptr;      // [2048, 2304] FP8 E4M3 (wk = +0, wv = +1024*D)
    float*   w_kv_sc    = nullptr;      // [2048]
    uint8_t* wo_fp8     = nullptr;      // [2304, 3072] FP8 E4M3
    float*   wo_sc      = nullptr;      // [2304]
    uint8_t* w_qrgs_mxfp8 = nullptr;
    uint8_t* w_qrgs_mxfp8_sc = nullptr;
    uint8_t* w_kv_mxfp8 = nullptr;
    uint8_t* w_kv_mxfp8_sc = nullptr;
    uint8_t* wo_mxfp8 = nullptr;
    uint8_t* wo_mxfp8_sc = nullptr;
    uint8_t* w_qrgs_fp4 = nullptr;
    uint8_t* w_qrgs_fp4_sc = nullptr;
    uint8_t* w_kv_fp4 = nullptr;
    uint8_t* w_kv_fp4_sc = nullptr;
    uint8_t* wo_fp4 = nullptr;
    uint8_t* wo_fp4_sc = nullptr;
    int qrgs_pad = 0;
    __nv_bfloat16* wq = nullptr;        // [3072, 2304] (aliases w_qrgs)
    __nv_bfloat16* wk = nullptr;        // [1024, 2304] (aliases w_kv)
    __nv_bfloat16* wv = nullptr;        // [1024, 2304] (aliases w_kv + 1024*D)
    __nv_bfloat16* wr = nullptr;        // [384, 2304]  (aliases w_qrgs + 3072*D)
    __nv_bfloat16* wo = nullptr;        // [2304, 3072]
    __nv_bfloat16* gate_attn = nullptr; // [3072, 2304] (aliases w_qrgs + 3456*D)
    __nv_bfloat16* sink_proj = nullptr; // [24, 2304]   (aliases w_qrgs + 6528*D)

    // Attention clips & rel bias
    __nv_bfloat16* q_clip_scale = nullptr;   // [24, 128]
    __nv_bfloat16* rel_clip_scale = nullptr; // [24, 16]
    __nv_bfloat16* rel_proj = nullptr;       // [16, 1024]

    // Short conv weights
    __nv_bfloat16* k_sconv_w = nullptr;      // [1024, 4] (local) or static_w [4, 1024] (global)
    __nv_bfloat16* k_sconv_proj = nullptr;   // [32, 2304] (global only)
    __nv_bfloat16* v_sconv_w = nullptr;      // [1024, 4] (local) or static_w [4, 1024] (global)
    __nv_bfloat16* v_sconv_proj = nullptr;   // [32, 2304] (global only)
    __nv_bfloat16* attn_sconv_w = nullptr;   // [2304, 4]
    __nv_bfloat16* mlp_sconv_w = nullptr;    // [2304, 4]

    // Loop controllers (for core layers 6..17, 4 streams: 0=attn, 1=k, 2=v, 3=mlp)
    __nv_bfloat16* ctrl_down[4] = {};   // [64, 4608]
    __nv_bfloat16* ctrl_gain[4] = {};   // [2304, 64]
    __nv_bfloat16* ctrl_forget[4] = {}; // [2304, 64]

    // MoE router
    __nv_bfloat16* gate_weight = nullptr; // [128, 2304]
    float* gate_bias = nullptr;           // [128]

    // MoE experts (NVFP4, MXFP8, Q3_G64, or Q2_G64)
    uint8_t* w13_weight = nullptr;
    uint8_t* w13_hi = nullptr;       // Q3_G64 high bitplane [E, 2*inter, D/8]
    uint8_t* w13_scale = nullptr;    // NVFP4/MXFP8 scales
    __half*  w13_q_scale = nullptr;  // Q3/Q2 F16 scales [E, 2*inter, D/64]
    __half*  w13_q_min = nullptr;    // Q3/Q2 F16 mins   [E, 2*inter, D/64]
    uint8_t* w13_scale_swiz = nullptr; // Blackwell 128x4 swizzled scales for cuBLASLt NVFP4
    float* w13_amax = nullptr;
    float* w13_denom = nullptr;
    std::vector<float> h_w13_gscale;   // [128] host amax/denom for zero-sync cuBLASLt alpha
    uint8_t* w2_weight = nullptr;
    uint8_t* w2_hi = nullptr;        // Q3_G64 high bitplane [E, D, inter/8]
    uint8_t* w2_scale = nullptr;     // NVFP4/MXFP8 scales
    __half*  w2_q_scale = nullptr;   // Q3/Q2 F16 scales [E, D, inter/64]
    __half*  w2_q_min = nullptr;     // Q3/Q2 F16 mins   [E, D, inter/64]
    uint8_t* w2_scale_swiz = nullptr;
    float* w2_amax = nullptr;
    float* w2_denom = nullptr;
    std::vector<float> h_w2_gscale;    // [128]
};

struct VisitCache {
    bool is_local = true;
    int cap = 0; // 1024 for local, max_seq_len for global
    __nv_bfloat16* k_cache = nullptr;     // [max_slots, cap, 8, 128] (local SWA BF16)
    __nv_bfloat16* v_cache = nullptr;     // [max_slots, cap, 8, 128] (local SWA BF16)
    uint8_t* k_cache_fp8 = nullptr;       // [max_slots, cap, 8, 128] (global FP8 E4M3)
    uint8_t* v_cache_fp8 = nullptr;       // [max_slots, cap, 8, 128] (global FP8 E4M3)
    float* k_scale_fp8 = nullptr;         // [max_slots, cap, 8] per-(pos, head) scale
    float* v_scale_fp8 = nullptr;         // [max_slots, cap, 8]
    SealKvPointers sealkv{};              // global SealKV INT4+BMS (when --kv-int4)
    __nv_bfloat16* k_conv_state = nullptr;    // [3, 1024]
    __nv_bfloat16* v_conv_state = nullptr;    // [3, 1024]
    __nv_bfloat16* attn_conv_state = nullptr; // [3, 2304]
    __nv_bfloat16* mlp_conv_state = nullptr;  // [3, 2304]

    // Speculative verify snapshots [8, 3, C]
    __nv_bfloat16* k_conv_snap = nullptr;
    __nv_bfloat16* v_conv_snap = nullptr;
    __nv_bfloat16* attn_conv_snap = nullptr;
    __nv_bfloat16* mlp_conv_snap = nullptr;

    // Prefix-cache end-of-prefill snapshots per slot (local SWA ring + conv states)
    __nv_bfloat16* local_k_prefill_snap = nullptr;
    __nv_bfloat16* local_v_prefill_snap = nullptr;
    uint8_t* local_k_prefill_snap_fp8 = nullptr;
    uint8_t* local_v_prefill_snap_fp8 = nullptr;
    float* local_k_sc_prefill_snap = nullptr;
    float* local_v_sc_prefill_snap = nullptr;
    __nv_bfloat16* k_conv_prefill_snap = nullptr;
    __nv_bfloat16* v_conv_prefill_snap = nullptr;    // [max_slots, 3, 1024]
    __nv_bfloat16* attn_conv_prefill_snap = nullptr; // [max_slots, 3, 2304]
    __nv_bfloat16* mlp_conv_prefill_snap = nullptr;  // [max_slots, 3, 2304]

    // Pinned host-RAM tier of the same arrays for snapshot ids >= snapshots_in_vram
    // (single-slot --low-mem: snapshot 1 lives here so VRAM stays identical).
    __nv_bfloat16* local_k_prefill_snap_h = nullptr;
    __nv_bfloat16* local_v_prefill_snap_h = nullptr;
    uint8_t* local_k_prefill_snap_fp8_h = nullptr;
    uint8_t* local_v_prefill_snap_fp8_h = nullptr;
    float* local_k_sc_prefill_snap_h = nullptr;
    float* local_v_sc_prefill_snap_h = nullptr;
    __nv_bfloat16* k_conv_prefill_snap_h = nullptr;
    __nv_bfloat16* v_conv_prefill_snap_h = nullptr;
    __nv_bfloat16* attn_conv_prefill_snap_h = nullptr;
    __nv_bfloat16* mlp_conv_prefill_snap_h = nullptr;
};

class Inkling2Model {
public:
    InklingConfig cfg;
    SafetensorsFile st;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    cublasLtMatmulDesc_t fp4_op_desc = nullptr;
    cublasLtMatmulDesc_t dense_mxfp8_desc = nullptr;
    uint8_t* d_dense_x_fp8 = nullptr;
    uint8_t* d_dense_x_sc = nullptr;
    void* d_lt_workspace = nullptr;
    size_t lt_workspace_bytes = 32 * 1024 * 1024;
    struct Fp4Plan {
        cublasLtMatrixLayout_t layoutA = nullptr;
        cublasLtMatrixLayout_t layoutB = nullptr;
        cublasLtMatrixLayout_t layoutD = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };
    std::unordered_map<uint64_t, Fp4Plan> fp4_plan_cache;
    cudaStream_t stream = nullptr;

    // Top-level weights
    __nv_bfloat16* embed_w = nullptr;      // [201024, 2304]
    __nv_bfloat16* embed_norm_w = nullptr; // [2304]
    __nv_bfloat16* final_norm_w = nullptr; // [2304]
    __nv_bfloat16* unembed_w = nullptr;    // [201024, 2304]
    __nv_bfloat16* unembed_w_local = nullptr;
    uint8_t* unembed_fp8 = nullptr;
    float*   unembed_sc  = nullptr;
    uint8_t* unembed_bf16x = nullptr;
    uint8_t* unembed_fp4 = nullptr;
    uint8_t* unembed_fp4_sc = nullptr;
    int vocab_start = 0;
    int vocab_local = 0;

    // AttnRes queries (FP32, pre-scaled by 1/sqrt(D))
    std::vector<float*> attn_queries; // size 23: index i-1 for layer i (1..23)
    std::vector<float*> mlp_queries;  // size 24: index i for layer i (0..23)
    float* output_query = nullptr;    // [2304]
    // Loop cross-pass message queries: [12, 4, 2304] FP32 pre-scaled
    float* message_queries = nullptr;

    std::vector<LayerWeights> layers;
    std::vector<std::pair<int, int>> visits; // (layer_id, pass_idx), length 48
    std::vector<VisitCache> caches;          // length 48

    // Extra GPU allocations owned by model
    std::vector<void*> extra_allocs;
    // Pinned host arena backing the host tier of prefix-cache boundary snapshots (cudaFreeHost).
    void* snap_host_arena = nullptr;

    static constexpr int kMoeStreams = 8;
    cudaStream_t moe_streams[kMoeStreams] = {};
    cudaEvent_t moe_start_ev = nullptr;
    cudaEvent_t moe_done_ev[kMoeStreams] = {};
    cublasHandle_t moe_cublas[kMoeStreams] = {};
    cublasLtMatmulDesc_t moe_fp4_desc[kMoeStreams] = {};
    cublasLtMatmulDesc_t moe_mxfp8_desc[kMoeStreams] = {};
    std::unordered_map<uint64_t, Fp4Plan> mxfp8_plan_cache;
    void* d_moe_lt_ws[kMoeStreams] = {};
    static constexpr size_t moe_lt_ws_bytes = 8 * 1024 * 1024;
    __nv_bfloat16* d_exp_w13_bf16_s[kMoeStreams] = {};
    __nv_bfloat16* d_exp_w2_bf16_s[kMoeStreams] = {};
    __nv_bfloat16* d_exp_x_s[kMoeStreams] = {};
    __nv_bfloat16* d_exp_gu_s[kMoeStreams] = {};
    __nv_bfloat16* d_exp_act_s[kMoeStreams] = {};
    __nv_bfloat16* d_exp_down_s[kMoeStreams] = {};
    uint8_t* d_exp_x_fp4_s[kMoeStreams] = {};
    uint8_t* d_exp_x_scale_s[kMoeStreams] = {};
    uint8_t* d_exp_act_fp4_s[kMoeStreams] = {};
    uint8_t* d_exp_act_scale_s[kMoeStreams] = {};

    // Runtime workspace
    int max_slots = 8;
    int max_seq_len = 32768;
    int max_batch_tokens = 2048;
    int max_blocks_per_seq = 0;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    int snapshots_in_vram = 0;               // ids >= snapshots_in_vram live in pinned host RAM

    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;                // [1] device pos for CUDA graph decode
    int32_t* d_batch_slots = nullptr;        // [max_slots] for batched decode
    int32_t* d_batch_pos = nullptr;          // [max_slots] for batched decode
    __nv_bfloat16** d_conv_dst_ptrs = nullptr;
    const __nv_bfloat16** d_conv_src_ptrs = nullptr;
    int32_t* d_conv_dims = nullptr;
    int conv_rollback_entries = 0;
    int32_t* d_rb_slots = nullptr;
    int32_t* d_rb_emitted = nullptr;
    int32_t* d_block_tables = nullptr;       // [max_slots, max_blocks_per_seq] paged global KV block table
    __nv_bfloat16* d_stack = nullptr;        // [6, max_T, D]
    __nv_bfloat16* d_prelude_part = nullptr; // [max_T, D]
    __nv_bfloat16* d_bank = nullptr;         // [2, max_T, D]
    float* d_prelude_dest = nullptr;         // [max_T, D]
    float* d_messages = nullptr;             // [4, max_T, D]
    float* d_fp32_mix = nullptr;             // [3, max_T, D]
    __nv_bfloat16* d_attn_in = nullptr;      // [3, max_T, D]
    __nv_bfloat16* d_mlp_in = nullptr;       // [max_T, D]
    __nv_bfloat16* d_pair = nullptr;         // [max_T, 2*D]
    __nv_bfloat16* d_ctrl_h = nullptr;       // [max_T, 64]
    float* d_ctrl_gain = nullptr;            // [max_T, D]
    float* d_ctrl_forget = nullptr;          // [max_T, D]
    int32_t* d_tok_slots = nullptr;
    int32_t* d_tok_pos = nullptr;
    int32_t* d_ragged_offsets = nullptr;
    int32_t* d_ragged_last_idx = nullptr;

    __nv_bfloat16* d_qrgs = nullptr;       // [max_T, 6552]
    __nv_bfloat16* d_kv_out = nullptr;     // [max_T, 2048]
    __nv_bfloat16* d_Q = nullptr;          // [max_T, 3072]
    __nv_bfloat16* d_K = nullptr;          // [max_T, 1024]
    __nv_bfloat16* d_V = nullptr;          // [max_T, 1024]
    __nv_bfloat16* d_K_conv = nullptr;     // [max_T, 1024]
    __nv_bfloat16* d_V_conv = nullptr;     // [max_T, 1024]
    __nv_bfloat16* d_dyn_w = nullptr;      // [max_T, 32]
    __nv_bfloat16* d_R = nullptr;          // [max_T, 384]
    __nv_bfloat16* d_rel_logits = nullptr; // [max_T, 24, 1024]
    __nv_bfloat16* d_gate = nullptr;       // [max_T, 3072]
    __nv_bfloat16* d_sinks = nullptr;      // [max_T, 24]
    __nv_bfloat16* d_attn_raw = nullptr;   // [max_T, 3072]
    __nv_bfloat16* d_attn_proj = nullptr;  // [max_T, 2304]
    __nv_bfloat16* d_attn_out = nullptr;   // [max_T, 2304]
    __nv_bfloat16* d_mlp_raw = nullptr;    // [max_T, 2304]
    __nv_bfloat16* d_mlp_out = nullptr;    // [max_T, 2304]
    float* d_split_scratch = nullptr;
    size_t split_scratch_slots = 0;
    int common_prefix_pages = 0;
    int32_t* d_common_prefix_pages = nullptr;

    int32_t* d_topk_ids = nullptr;     // [max_T, 8]
    float* d_topk_weights = nullptr;   // [max_T, 8]
    float* d_router_logits = nullptr;  // [max_T, 128]
    float* d_moe_act = nullptr;        // [max_T * 8 * 1152]
    int32_t* d_moe_uniq = nullptr;     // [1024] GPU scratch for small-T deduplicated MoE

    // Grouped-expert prefill scratch buffers (only used when T > 1)
    __nv_bfloat16* d_exp_w13_bf16 = nullptr; // [2*inter, D] = 10.6 MB
    __nv_bfloat16* d_exp_w2_bf16 = nullptr;  // [D, inter] = 5.3 MB
    __nv_bfloat16* d_exp_x = nullptr;        // [max_T, D]
    __nv_bfloat16* d_exp_gu = nullptr;       // [max_T, 2*inter]
    __nv_bfloat16* d_exp_act = nullptr;      // [max_T, inter]
    __nv_bfloat16* d_exp_down = nullptr;     // [max_T, D]
    uint8_t* d_exp_x_fp4 = nullptr;          // [max_T_pad, D/2]
    uint8_t* d_exp_x_scale = nullptr;        // [max_T_pad128, D/16]
    uint8_t* d_exp_act_fp4 = nullptr;        // [max_T_pad, inter/2]
    uint8_t* d_exp_act_scale = nullptr;      // [max_T_pad128, inter/16]
    float* d_moe_out_fp32 = nullptr;         // [max_T, D]
    int32_t* d_exp_tok_idx = nullptr;        // [max_T * 8]
    float* d_exp_gammas = nullptr;           // [max_T * 8]
    int32_t* d_moe_offsets = nullptr;
    int32_t* d_moe_tiles = nullptr;
    int32_t* d_moe_tile_cnt = nullptr;
    __nv_bfloat16* d_moe_act_bf16 = nullptr;
    int32_t* h_moe_ids = nullptr;
    float* h_moe_wts = nullptr;
    int32_t* h_moe_packed_tok = nullptr;
    float* h_moe_packed_wt = nullptr;
    float* d_logits = nullptr;         // [8 * vocab_size] (supports batched verify up to 8)
    int max_logit_rows = 0;
    int32_t* d_out_token = nullptr;    // [8]
    float* d_out_val = nullptr;
    SampledRowSummary* d_sampled_summaries = nullptr;
    SampledCand* d_sampled_cands = nullptr;
    SparseDryEntry* d_dry_entries = nullptr;
    int32_t* d_dry_offsets = nullptr;
    SampledRowSummary* h_sampled_sums_pin = nullptr;
    SampledCand* h_sampled_cands_pin = nullptr;
    SpecVerifyResult* d_gpu_bv_results = nullptr;

    // DSpark speculative decoding
    DSparkDrafter dspark;
    Inkling2VisionCuda vision;
    __nv_bfloat16* d_slot_vis_embeds[kMaxSlotsCap] = {};
    int32_t* d_slot_vis_pos[kMaxSlotsCap] = {};
    int slot_vis_count[kMaxSlotsCap] = {};
    __nv_bfloat16* d_aux_states = nullptr; // [4, max_T, D]
    __nv_bfloat16* d_last_aux = nullptr;   // [4, 1, D] (last committed token's aux features)
    __nv_bfloat16* d_aux_mega_ = nullptr;  // Transient [4, aux_mega_T_, D] for depth-first mega-batch prefill
    std::vector<__nv_bfloat16> h_aux_mega_; // Host fallback [4, aux_mega_T_, D] if VRAM slab alloc fails with DSpark loaded
    int aux_mega_T_ = 0;
    int draft_k = 0;                       // 0 = disabled, 1..7 = DSpark speculative tokens
    std::string draft_vocab_file;          // optional frequency-ranked pruned draft vocab binary
    std::string dflash2_dir;
    int moe_group_thresh = 64;             // T >= thresh uses grouped cuBLAS prefill MoE (T < 64 stays pure GPU!)
    bool save_conv_snaps = false;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master;
    TpNcclComm tp_comm;
    bool tp_broadcast_guard = false;

    bool use_bf16_gemv = true;
    bool use_cuda_graph = true;
    bool head_nvfp4 = false;
    bool draft_nvfp4 = false;
    bool dense_nvfp4 = false;
    bool moe_nvfp4 = false;
    bool local_kv_fp8 = true;
    bool kv_int4 = false;
    bool has_blackwell_tc = false;
    bool has_fp8_tc = false;
    int gpu_cc_major = 0;
    int gpu_cc_minor = 0;
    bool low_mem = false;
    bool disable_vision = false;
    bool hybrid_moe = false;
    bool integrated_gpu = false;
    bool no_hybrid_moe = false;
    bool max_slots_explicit = false;
    bool max_chunk_explicit = false;
    double vram_budget_gb = 0.0;
    double ram_budget_gb = 0.0;
    double hicache_ram_gb = -1.0;
    int cpu_threads = 0;
    int cpu_moe_max_m = -1;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    MoeTierManager tier_mgr;
    SsdPrefixCacheStore ssd_cache;
    int active_moe_streams = kMoeStreams;
    void* h_embed_mapped = nullptr;          // zero-copy host-mapped embed.weight in --low-mem
    __nv_bfloat16* d_dense_dequant_ws = nullptr; // shared scratch for FP8->BF16 prefill in --low-mem
    double kv_budget_gb = 0.0;
    bool profile_stages = false;
    // Recorded once by load() for the dashboard runtime profile
    double load_time_s = 0.0;
    size_t kv_bytes_total = 0;

    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    bool graph_captured = false;

    cudaGraph_t verify_graphs[9] = {};
    cudaGraphExec_t verify_graph_execs[9] = {};

    cudaGraph_t batch_graphs[kMaxSlotsCap + 1] = {};
    cudaGraphExec_t batch_graph_execs[kMaxSlotsCap + 1] = {};

    cudaGraph_t batch_verify_graphs[kMaxDFlash2Slots + 1][9] = {};
    cudaGraphExec_t batch_verify_graph_execs[kMaxDFlash2Slots + 1][9] = {};
    cudaGraph_t batch_verify_cascade_graphs[kMaxDFlash2Slots + 1][9] = {};
    cudaGraphExec_t batch_verify_cascade_graph_execs[kMaxDFlash2Slots + 1][9] = {};
    uint32_t batch_verify_hits[kMaxDFlash2Slots + 1][9] = {};

    // Per-stage accumulated GPU ms (for profiling with graphs off)
    double prof_attn_res_ctrl_ms = 0.0;
    double prof_dense_proj_ms = 0.0;
    double prof_attn_sconv_ms = 0.0;
    double prof_router_ms = 0.0;
    double prof_moe_nvfp4_ms = 0.0;
    double prof_moe_mxfp8_ms = 0.0;
    double prof_lm_head_ms = 0.0;
    int prof_steps = 0;
    void reset_profile();
    void print_profile() const;

    Inkling2Model() = default;
    ~Inkling2Model();

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 8);
    void reset_cache(int slot_id = 0);
    void save_prefill_snapshot(int slot_id);
    void restore_prefill_snapshot(int slot_id);
    void save_boundary_snapshot(int slot_id, int snap_id);
    void restore_boundary_snapshot(int slot_id, int snap_id);
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks);
    bool ssd_cache_enabled() const { return ssd_cache.enabled(); }
    void fill_runtime_profile(RuntimeProfile& p) const; // startup only
    void fill_cold_moe_metrics(ColdMoeMetrics& cm) const;
    uint64_t compute_model_fingerprint(const std::string& model_dir) const;
    bool export_prefix_to_ssd(int slot_id, const std::vector<int64_t>& tokens,
                              int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id);
    bool import_prefix_from_ssd(const std::vector<int64_t>& prompt_tokens,
                                RadixPrefixCache& pcache, PrefixMatch& out_match);

    // Forward a chunk of tokens for `slot_id` starting at start_pos, returns greedy next token
    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);

    // Parallel batched decode: B active sequences (1 token each), returns greedy next token for all B
    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens);

    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits);

    bool supports_ragged_prefill() const { return tp_size == 1; }
    int prefill_mega_chunk_size() const;
    void set_common_prefix_pages(int pages) { common_prefix_pages = (pages >= 4) ? pages : 0; }

    void forward_ragged_prefill_greedy(
        const int32_t* h_tokens, const int32_t* h_tok_slots, const int32_t* h_tok_pos,
        const int32_t* h_slots, const int32_t* h_offsets,
        int B, int total_T, int32_t* h_out_tokens,
        const float* temps = nullptr, const float* top_ps = nullptr,
        const int* top_ks = nullptr, std::mt19937* const* rngs = nullptr,
        const float* min_ps = nullptr);

    // Speculative verify (slot 0): forward T (<=8) tokens, return greedy next token for ALL T positions
    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens);

    void forward_verify_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits);

    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker = nullptr,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr);

    void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, int32_t* h_out_tokens);

    void forward_batch_verify_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, std::vector<float>& h_logits);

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

    // Roll back conv states for `slot_id` to post-step `accepted_len - 1` (1 <= accepted_len <= L)
    void rollback_conv_states(int accepted_len, int slot_id = 0);
    void rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B);

    // Save aux states of token index `aux_tok_offset + count - 1` into d_last_aux[slot_id]
    // and store context KV for `[aux_tok_offset .. aux_tok_offset + count - 1]` into dspark slot_id
    int dspark_swa_window() const { return !dflash2_dir.empty() ? 2048 : 0; }
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0);
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B);

    void sync_streams();
    void destroy_cuda_graphs();
    void run_tp_worker_loop();
    void shutdown_tp_workers();
    bool has_vision() const { return vision.loaded; }
    void prepare_slot_vision(int slot_id, const std::vector<PreprocessedImage>& images,
                             const std::vector<int32_t>& prompt_ids, int32_t image_token_id);
    void clear_slot_vision(int slot_id);

    int max_dspark_slots() const { return dspark.max_dspark_slots; }
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::Inkling2Mini, !dflash2_dir.empty());
    }
    int effective_batch_draft_k(int batch_size, int requested_k, bool any_stochastic = false) const {
        if (!dspark.loaded || draft_k <= 0) return 0;
        return elastic_batch_draft_k(
            elastic_decode_policy(), batch_size, requested_k, any_stochastic, max_batch_tokens);
    }

    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                      const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr) {
        dspark.draft_tokens(anchor_tok, anchor_pos,
                            d_last_aux + (int64_t)slot_id * 4 * cfg.hidden_size,
                            cfg.hidden_size, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
    }

    void draft_tokens_batch(
        const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
        const int32_t* h_slot_ids, int B, int num_draft,
        int32_t* h_out_drafts,
        const DFlash2SelectParams* h_sel_params = nullptr,
        DraftTokenDist* h_out_q = nullptr) {
        dspark.draft_dflash2_tokens_batch(
            h_anchor_toks, h_anchor_pos, h_slot_ids, B, num_draft,
            h_out_drafts, h_sel_params, h_out_q);
    }

    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

private:
    void free_slot_vision_local(int slot_id);
    void* alloc_gpu(size_t bytes);
    void linear_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N, int K);
    void linear_dense_bf16_or_fp8(const __nv_bfloat16* X, const __nv_bfloat16* W_bf16,
                                  const uint8_t* W_fp8, const float* W_sc,
                                  __nv_bfloat16* Y, int M, int N, int K);
    void linear_unembed_to_fp32(const __nv_bfloat16* X, float* Y_fp32, int M);
    void linear_bf16_to_fp32(const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int K);
    void linear_nvfp4_lt(const uint8_t* X_fp4, const uint8_t* X_scale,
                         const uint8_t* W_fp4, const uint8_t* W_scale,
                         __nv_bfloat16* Y_bf16, int M_pad, int N, int K, float alpha,
                         int stream_idx = -1);
    void linear_mxfp8_lt(const uint8_t* X_fp8, const uint8_t* X_scale,
                         const uint8_t* W_fp8, const uint8_t* W_scale,
                         __nv_bfloat16* Y_bf16, int M_pad, int N, int K, int stream_idx);
    void linear_dense_mxfp8(const __nv_bfloat16* X, const uint8_t* W_fp8, const uint8_t* W_scale,
                            __nv_bfloat16* Y_bf16, int M, int N, int K, bool reuse_quant_x = false);
    void run_controller(const LayerWeights& lw, int s, const float* dest, const float* msg,
                        const __nv_bfloat16* norm_w, __nv_bfloat16* out, int T);
    void run_moe_grouped_prefill(const LayerWeights& lw, const __nv_bfloat16* x, __nv_bfloat16* out, int T);
    void free_aux_mega() noexcept;
    bool forward_depth_first_mega(const int32_t* h_tokens, int mega_T, int start_pos, int slot_id);
    void forward_internal(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_batch_decode_internal(int B);
    void forward_batch_verify_internal(int B, int L, bool use_cascade = false);
    void run_batch_verify_body(int B, int L);
    void tp_reduce_argmax(int M, int32_t* h_out_tokens);
    void tp_gather_logits(int M, const float* d_local_logits, int rows_offset, std::vector<float>& h_logits);
    void tp_collect_sampled_shards(int M, std::vector<SampledRowSummary>& all_sums, std::vector<SampledCand>& all_cands);
    SpecVerifyResult forward_verify_sampled_impl(
        const int32_t* h_tokens, int T, int start_pos,
        const SampledVerifyExtractArgs& args,
        float temp, float top_p, std::mt19937* rng,
        const ThinkingBudgetTracker* think_tracker,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr);
    void forward_batch_verify_sampled_impl(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const SampledVerifyExtractArgs& args,
        const float* temps, const float* top_ps,
        std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers,
        SpecVerifyResult* h_out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);
};

}
#endif
