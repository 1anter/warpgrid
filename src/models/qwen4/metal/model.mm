#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "models/qwen4/metal/model.hpp"
#include "metal/metal_smallbox.hpp"
#include "ngram_drafter.hpp"
#include "telemetry.hpp"
#include "json.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

namespace {

struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; };
struct Q4EmbedParams { uint32_t T; uint32_t D; };
struct Q4EmbedNvfp4Params { uint32_t T; uint32_t D; float gscale; };
struct Q4LinearNvfp4Params { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; float gscale; };
struct Q4ElemParams { uint32_t n; };
struct Q4RmsNormParams { uint32_t total_dim; uint32_t group_size; float eps; };
struct Q4RmsNormGatedParams { uint32_t head_dim; float eps; uint32_t use_sigmoid; };
struct Q4HcSiluScaleParams { uint32_t n; float inv_hc; };
struct Q4HcParams { uint32_t T; uint32_t hc_count; uint32_t D; };
struct Q4PleLookupParams { uint32_t T; int32_t eos_token_id; int64_t rows_per_shard; float weight_scale; };
struct Q4PleDequantParams { uint32_t n; float weight_scale; };
struct Q4PleUpdateHistParams { uint32_t T; };
struct Q4DilatedConvParams { uint32_t T; uint32_t C; uint32_t K; uint32_t dilation; };
struct Q4CausalConvParams { uint32_t T; uint32_t C; uint32_t K; };
struct Q4DeltaRuleParams { uint32_t T; uint32_t num_k_heads; uint32_t num_v_heads; uint32_t head_dim; };
struct Q4DeltaChunkParams { uint32_t T_chunks; uint32_t num_chunks; uint32_t num_k_heads; uint32_t num_v_heads; };
struct Q4AttnQkPrepParams {
    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv;
    uint32_t head_dim; uint32_t rotary_dim; float rope_theta; float eps;
};
struct Q4QsaPrepParams {
    uint32_t T; uint32_t start_pos; uint32_t n_heads; uint32_t head_dim;
    uint32_t rotary_dim; uint32_t compress_ratio; float rope_theta; float eps;
};
struct Q4QsaScoreParams {
    uint32_t T; uint32_t start_pos; uint32_t num_groups_stride;
    uint32_t idx_heads; uint32_t idx_dim; uint32_t compress_ratio;
};
struct Q4QsaTopkParams {
    uint32_t T; uint32_t start_pos; uint32_t num_groups_stride;
    uint32_t compress_ratio; uint32_t group_budget;
};
struct Q4SparseAttnParams {
    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv;
    uint32_t head_dim; uint32_t compress_ratio; uint32_t group_budget; uint32_t use_sparse;
};
struct Q4SparseAttnSplitKParams {
    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv;
    uint32_t head_dim; uint32_t compress_ratio; uint32_t group_budget; uint32_t use_sparse;
    uint32_t split_k;
};
struct Q4MoeRouterParams { uint32_t E; uint32_t K; uint32_t norm_topk_prob; };
struct Q4MoeRouterPruneParams { uint32_t E; uint32_t K; uint32_t norm_topk_prob; uint32_t prune_k; uint32_t prune_limit; };
struct Q4MoeNvfp4Params { uint32_t D; uint32_t inter; uint32_t K; uint32_t e_count; };
struct Q4MoeGroupSortParams { uint32_t T; uint32_t K; uint32_t E; };
struct Q4MoeDownReduceParams { uint32_t T; uint32_t D; uint32_t K; };
struct Q4AddGatedSharedParams { uint32_t T; uint32_t D; };
struct QuantParams { uint32_t N; uint32_t K; };
struct Q4QuantNvfp4Params { uint32_t N; uint32_t K; float gscale; };
struct Q4GatherRowsParams { uint32_t B; uint32_t D; };
struct Q4ArgmaxParams { uint32_t V; uint32_t num_blocks; };
struct Q4HcDownParams { uint32_t N; uint32_t K; float inv_hc; uint32_t T; };
struct Q4HcUpMixParams { uint32_t D; uint32_t hc; uint32_t lowrank; uint32_t T; };
struct Q4HcInjPartParams { uint32_t hc; uint32_t K; uint32_t D; uint32_t split_k; uint32_t T; };
struct Q4HcInjectRmsNormParams { uint32_t hc; uint32_t D; uint32_t split_k; uint32_t T; float eps; };
struct Q4ArgmaxBatchParams { uint32_t L; uint32_t V; };
struct Q4MoeGroupSortActiveParams { uint32_t T; uint32_t K; uint32_t E; uint32_t gu_y; uint32_t dn_y; };
struct Q4ArgmaxBatchSplitParams { uint32_t L; uint32_t V; uint32_t num_blocks; };
struct Q4Df2ConcatParams { uint32_t T; uint32_t D; uint32_t stack_stride; uint32_t n_taps; };
struct Q4Df2RingKvParams { uint32_t T; uint32_t start_pos; uint32_t cap; uint32_t kv_dim; };
struct Df2RmsParams { uint32_t T; uint32_t D; float eps; };
struct Df2QkRopeParams { uint32_t start_pos; uint32_t T; uint32_t n_heads; uint32_t head_dim; float rope_theta; float eps; };
struct Df2ConvParams { uint32_t T; uint32_t D; uint32_t group_size; uint32_t half_idx; };
struct Q4Df2ConvBatchParams { uint32_t B_seq; uint32_t block_len; uint32_t D; uint32_t group_size; uint32_t half_idx; };
struct Q4Df2GatherRmsParams { uint32_t B_seq; uint32_t block_len; uint32_t nd; uint32_t D; float eps; };
struct Df2DraftAttnParams { uint32_t anchor_pos; uint32_t B; uint32_t cap; uint32_t is_local; uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; };
struct Df2TopKSplitParams { uint32_t M; uint32_t V; uint32_t num_splits; };

inline float q4_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct MetalQ4Linear {
    bool is_fp8 = false;
    bool is_nvfp4 = false;
    id<MTLBuffer> w = nil;
    id<MTLBuffer> w_sc = nil;
    size_t w_off = 0;
    size_t w_sc_off = 0;
    float w_gs = 1.0f;
};

struct MetalQ4Df2Layer {
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_ln = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;
    id<MTLBuffer> attn_conv_base = nil;
    MetalQ4Linear attn_conv_proj;
    id<MTLBuffer> mlp_conv_base = nil;
    MetalQ4Linear mlp_conv_proj;
    MetalQ4Linear q_proj;
    MetalQ4Linear k_proj;
    MetalQ4Linear v_proj;
    MetalQ4Linear o_proj;
    MetalQ4Linear gate_proj;
    MetalQ4Linear up_proj;
    MetalQ4Linear down_proj;
};

struct MetalQ4HCWeights {
    id<MTLBuffer> hc_norm = nil;
    MetalQ4Linear input_mix_weight_down;
    MetalQ4Linear input_mix_weight_up;
    MetalQ4Linear block_inject_weight;
};

struct MetalQ4PLEWeights {
    bool present = false;
    int ple_index = 0;
    id<MTLBuffer> conv1d_w = nil;
    MetalQ4Linear key_proj;
    MetalQ4Linear value_proj;
    id<MTLBuffer> norm_conv = nil;
    id<MTLBuffer> norm_key = nil;
    id<MTLBuffer> norm_query = nil;

    id<MTLBuffer> layer_multipliers = nil;
    id<MTLBuffer> head_vocab_sizes = nil;
    id<MTLBuffer> head_offsets = nil;
    id<MTLBuffer> shard_ptrs_buf = nil;
    std::vector<id<MTLBuffer>> shard_bufs;
    std::vector<__unsafe_unretained id<MTLResource>> shard_resources;
    int64_t rows_per_shard = 1250028;
    float ngram_weight_scale = 1.0f;

    // NVMe pread() PLE mode (saves ~19.1 GiB wired GPU RAM)
    bool nvme_mode = false;
    std::vector<int64_t> h_multipliers;
    std::vector<int64_t> h_head_vocab_sizes;
    std::vector<int64_t> h_head_offsets;
    std::vector<SafetensorsFile::ResolvedSlice> shard_slices;
    id<MTLBuffer> staged_fp8 = nil;
};

struct Q4LoopEntryPrepParams {
    uint32_t T;
    uint32_t hc;
    uint32_t H;
    float eps;
    uint32_t mul_ref_rms;
};
struct Q4LoopProjParams {
    uint32_t T;
    uint32_t N;
    uint32_t K;
};
struct Q4LoopCombineParams {
    uint32_t T;
    uint32_t hc;
    uint32_t H;
    float eps;
    uint32_t delta_rms_match;
};
struct Q4LoopSyndromeParams {
    uint32_t T;
    uint32_t hc;
    uint32_t H;
};
struct Q4LoopMaskedCopyParams {
    uint32_t T;
    uint32_t SD;
};

struct MetalQ4LoopCoreSnap {
    std::vector<id<MTLBuffer>> lin_conv;  // [n_core_lin]
    std::vector<id<MTLBuffer>> lin_ssm;   // [n_core_lin]
    std::vector<id<MTLBuffer>> qsa_tail;  // [n_core_full]
};

struct ColdExpertSlices {
    SafetensorsFile::ResolvedSlice w_gate;
    SafetensorsFile::ResolvedSlice w_gate_sc;
    SafetensorsFile::ResolvedSlice w_gate_gs;
    SafetensorsFile::ResolvedSlice w_up;
    SafetensorsFile::ResolvedSlice w_up_sc;
    SafetensorsFile::ResolvedSlice w_up_gs;
    SafetensorsFile::ResolvedSlice w_down;
    SafetensorsFile::ResolvedSlice w_down_sc;
    SafetensorsFile::ResolvedSlice w_down_gs;
};

struct MetalQ4LayerWeights {
    bool is_linear = true;
    int linear_idx = -1;
    int full_idx = -1;

    MetalQ4HCWeights attn_hc;
    MetalQ4HCWeights mlp_hc;
    MetalQ4PLEWeights ple;

    // Linear attention (Gated DeltaNet)
    id<MTLBuffer> lin_A_log = nil;
    id<MTLBuffer> lin_dt_bias = nil;
    id<MTLBuffer> lin_conv1d_w = nil;
    MetalQ4Linear lin_in_proj_qkv;
    MetalQ4Linear lin_in_proj_z;
    MetalQ4Linear lin_in_proj_qkvz; // stacked [qkv; z] for T==1
    MetalQ4Linear lin_in_proj_a;
    MetalQ4Linear lin_in_proj_b;
    MetalQ4Linear lin_in_proj_ab;   // stacked [a; b] for T==1
    id<MTLBuffer> lin_norm_w = nil;
    MetalQ4Linear lin_out_proj;

    // Full attention + QSA indexer
    MetalQ4Linear attn_q_proj;
    MetalQ4Linear attn_k_proj;
    MetalQ4Linear attn_v_proj;
    MetalQ4Linear attn_o_proj;
    id<MTLBuffer> attn_q_norm = nil;
    id<MTLBuffer> attn_k_norm = nil;
    MetalQ4Linear idx_qk_proj;
    MetalQ4Linear attn_qkv_idx_proj; // stacked [q; k; v; idx_qk] for T==1
    id<MTLBuffer> idx_q_norm = nil;
    id<MTLBuffer> idx_k_norm = nil;

    // MoE router + shared expert
    MetalQ4Linear moe_gate;
    MetalQ4Linear shared_gate_proj;
    MetalQ4Linear shared_up_proj;
    MetalQ4Linear shared_down_proj;
    MetalQ4Linear shared_expert_gate;

    // MoE routed experts (NVFP4, Q3_G32_SYM_FP8, or Q2_G32_SYM_FP8, packed [E, ...], or cold-streamed via global LRU pool)
    bool moe_cold = false;
    bool moe_is_q2 = false;
    bool moe_is_q3 = false;
    bool moe_is_fp8 = false;
    std::vector<ColdExpertSlices> cold_experts;
    id<MTLBuffer> w_gate = nil;
    id<MTLBuffer> w_gate_sc = nil;
    id<MTLBuffer> w_gate_gs = nil;
    id<MTLBuffer> w_up = nil;
    id<MTLBuffer> w_up_sc = nil;
    id<MTLBuffer> w_up_gs = nil;
    id<MTLBuffer> w_down = nil;
    id<MTLBuffer> w_down_sc = nil;
    id<MTLBuffer> w_down_gs = nil;
};

struct Q4VisEmbedPosParams { uint32_t gh; uint32_t gw; uint32_t pg; uint32_t D; };
struct Q4VisLnParams { uint32_t S; uint32_t D; float eps; };
struct Q4VisRopeParams { uint32_t S; uint32_t n_heads; uint32_t head_dim; uint32_t gw; float theta; };
struct Q4VisBiasParams { uint32_t S; uint32_t D; uint32_t has_bias; };
struct Q4VisAttnParams { uint32_t S; uint32_t n_heads; uint32_t head_dim; };
struct Q4VisMergeParams { uint32_t gh; uint32_t gw; uint32_t D; };
struct Q4VisScatterParams { uint32_t n_img_toks; int32_t start_pos; uint32_t T; uint32_t D; };
struct Q4AttnQkPrepMRoPEParams {
    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv;
    uint32_t head_dim; uint32_t rotary_dim; float rope_theta; float eps;
    int32_t mrope_prompt_len; int32_t mrope_delta;
};

struct MetalQ4VisionLayerWeights {
    id<MTLBuffer> norm1_w = nil;
    id<MTLBuffer> norm1_b = nil;
    id<MTLBuffer> norm2_w = nil;
    id<MTLBuffer> norm2_b = nil;
    id<MTLBuffer> qkv_w = nil;
    id<MTLBuffer> qkv_b = nil;
    id<MTLBuffer> proj_w = nil;
    id<MTLBuffer> proj_b = nil;
    id<MTLBuffer> fc1_w = nil;
    id<MTLBuffer> fc1_b = nil;
    id<MTLBuffer> fc2_w = nil;
    id<MTLBuffer> fc2_b = nil;
};

struct MetalQ4SlotState {
    std::vector<id<MTLBuffer>> lin_conv_state; // [30] each [3, 8192] BF16
    std::vector<id<MTLBuffer>> lin_ssm_state;  // [30] each [32, 128, 128] FP32
    std::vector<id<MTLBuffer>> k_cache;        // [10] each [max_seq, 2, 256] BF16
    std::vector<id<MTLBuffer>> v_cache;        // [10] each [max_seq, 2, 256] BF16
    std::vector<int> kv_nvme_fd_k;
    std::vector<int> kv_nvme_fd_v;
    std::vector<id<MTLBuffer>> idx_k_tail;     // [10] each [4, 128] BF16
    std::vector<id<MTLBuffer>> idx_comp_k;     // [10] each [max_groups, 128] BF16
    id<MTLBuffer> ple_tok_hist = nil;          // [2] int64
    id<MTLBuffer> ple_conv_state = nil;        // [9, 8192] BF16

    // Speculative verify rollback snapshots (allocated when DFlash2 is loaded or spec_ngram is set)
    std::vector<id<MTLBuffer>> verify_conv_snaps;     // [30] each [8, 3, 8192] BF16
    std::vector<id<MTLBuffer>> verify_ssm_snaps;      // [30] each [8, 32, 128, 128] FP32
    std::vector<id<MTLBuffer>> verify_qsa_tail_snaps; // [10] each [8, 4, 128] BF16
    id<MTLBuffer> verify_ple_conv_snaps = nil;        // [8, 9, 8192] BF16
    int64_t h_ple_hist_pre[2] = {0, 0};
    int32_t h_verify_tokens[kQwen4VerifyMaxTokens] = {};
    int last_verify_L = 0;
    int df2_precommitted_len = 0;
    id<MTLBuffer> b_vis_embeds = nil;
    id<MTLBuffer> b_vis_pos = nil;
    int vis_count = 0;
    id<MTLBuffer> b_mrope_pos = nil;
    int mrope_prompt_len = 0;
    int mrope_delta = 0;
};

struct MetalQ4BoundarySnapshot {
    int pos = 0;
    std::vector<id<MTLBuffer>> lin_conv_state; // [30]
    std::vector<id<MTLBuffer>> lin_ssm_state;  // [30]
    std::vector<id<MTLBuffer>> idx_k_tail;     // [10]
    id<MTLBuffer> ple_tok_hist = nil;
    id<MTLBuffer> ple_conv_state = nil;
    std::vector<id<MTLBuffer>> df2_k_cache;    // [5] when DFlash2 loaded
    std::vector<id<MTLBuffer>> df2_v_cache;    // [5] when DFlash2 loaded
    bool df2_valid = false;
};

} // namespace

struct Qwen4Model::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    // Reused BF16 & FP8 GEMV/GEMM pipelines from kernels.metal
    id<MTLComputePipelineState> pso_bf16_gemv = nil;
    id<MTLComputePipelineState> pso_bf16_gemv_1sg = nil;
    id<MTLComputePipelineState> pso_bf16_small_gemm = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled_f32 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled32x64 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled32x64_f32 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled64 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled128x64 = nil;
    id<MTLComputePipelineState> pso_quant_fp8 = nil;
    id<MTLComputePipelineState> pso_fp8_gemv = nil;
    id<MTLComputePipelineState> pso_fp8_gemv_t1 = nil;
    id<MTLComputePipelineState> pso_fp8_small_gemm = nil;
    id<MTLComputePipelineState> pso_fp8_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_fp8_gemm_mpp64 = nil;

    // Qwen4-specific pipelines from qwen4_kernels.metal
    id<MTLComputePipelineState> pso_embed = nil;
    id<MTLComputePipelineState> pso_embed_nvfp4 = nil;
    id<MTLComputePipelineState> pso_linear_nvfp4 = nil;
    id<MTLComputePipelineState> pso_linear_nvfp4_gemv4 = nil;
    id<MTLComputePipelineState> pso_linear_nvfp4_mpp64 = nil;
    id<MTLComputePipelineState> pso_quant_nvfp4 = nil;
    id<MTLComputePipelineState> pso_gather_rows_bf16 = nil;
    id<MTLComputePipelineState> pso_bf16_add_inplace = nil;
    id<MTLComputePipelineState> pso_bf16_to_f32 = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_rmsnorm_gated = nil;
    id<MTLComputePipelineState> pso_hc_silu_scale = nil;
    id<MTLComputePipelineState> pso_hc_mix = nil;
    id<MTLComputePipelineState> pso_hc_inject = nil;
    id<MTLComputePipelineState> pso_repeat_hc = nil;
    id<MTLComputePipelineState> pso_hc_mean = nil;
    id<MTLComputePipelineState> pso_ple_ngram_lookup = nil;
    id<MTLComputePipelineState> pso_ple_dequant_staged = nil;
    id<MTLComputePipelineState> pso_ple_update_hist = nil;
    id<MTLComputePipelineState> pso_ple_gate = nil;
    id<MTLComputePipelineState> pso_dilated_conv1d_silu_add = nil;
    id<MTLComputePipelineState> pso_causal_conv1d_silu = nil;
    id<MTLComputePipelineState> pso_gated_delta_rule = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_prep = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_ak_mq = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_wy_solve = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_wu = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_recurrence = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_out = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_ak_mq_mpp = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_wu_mpp = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_recurrence_mpp = nil;
    id<MTLComputePipelineState> pso_deltanet_chunk_out_mpp = nil;
    id<MTLComputePipelineState> pso_attn_qk_prep = nil;
    id<MTLComputePipelineState> pso_attn_qk_prep_staged = nil;
    id<MTLComputePipelineState> pso_qsa_q_prep = nil;
    id<MTLComputePipelineState> pso_qsa_k_compress = nil;
    id<MTLComputePipelineState> pso_qsa_k_compress_parallel = nil;
    id<MTLComputePipelineState> pso_qsa_score_groups = nil;
    id<MTLComputePipelineState> pso_qsa_topk_groups = nil;
    id<MTLComputePipelineState> pso_sparse_attn = nil;
    id<MTLComputePipelineState> pso_sparse_attn_prefill_gqa8 = nil;
    id<MTLComputePipelineState> pso_sparse_attn_gathered_gqa8 = nil;
    id<MTLComputePipelineState> pso_flash_attn_dense_tiled = nil;
    id<MTLComputePipelineState> pso_flash_attn_dense_mpp = nil;
    id<MTLComputePipelineState> pso_sparse_attn_splitk = nil;
    id<MTLComputePipelineState> pso_sparse_attn_splitk_reduce = nil;
    id<MTLComputePipelineState> pso_moe_router = nil;
    id<MTLComputePipelineState> pso_moe_router_prefill_prune = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_gate_up = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_down = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_gate_up_2row = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_down_2row = nil;
    id<MTLComputePipelineState> pso_moe_q2_gate_up = nil;
    id<MTLComputePipelineState> pso_moe_q2_down = nil;
    id<MTLComputePipelineState> pso_moe_q3_gate_up = nil;
    id<MTLComputePipelineState> pso_moe_q3_down = nil;
    id<MTLComputePipelineState> pso_moe_q3_gate_up_t1 = nil;
    id<MTLComputePipelineState> pso_moe_q3_down_t1 = nil;
    id<MTLComputePipelineState> pso_moe_group_sort = nil;
    id<MTLComputePipelineState> pso_moe_group_sort_active = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_gate_up_dedup = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_down_dedup = nil;
    id<MTLComputePipelineState> pso_moe_q3_gate_up_dedup = nil;
    id<MTLComputePipelineState> pso_moe_q3_down_dedup = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_gate_up_grouped = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_down_grouped = nil;
    id<MTLComputePipelineState> pso_moe_q2_gate_up_grouped = nil;
    id<MTLComputePipelineState> pso_moe_q2_down_grouped = nil;
    id<MTLComputePipelineState> pso_moe_q3_gate_up_grouped = nil;
    id<MTLComputePipelineState> pso_moe_q3_down_grouped = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_gate_up_mpp64 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_down_mpp64 = nil;
    id<MTLComputePipelineState> pso_moe_q2_gate_up_mpp64 = nil;
    id<MTLComputePipelineState> pso_moe_q2_down_mpp64 = nil;
    id<MTLComputePipelineState> pso_moe_q3_gate_up_mpp64 = nil;
    id<MTLComputePipelineState> pso_moe_q3_down_mpp64 = nil;
    id<MTLComputePipelineState> pso_moe_fp8_gate_up = nil;
    id<MTLComputePipelineState> pso_moe_fp8_down = nil;
    id<MTLComputePipelineState> pso_moe_fp8_gate_up_t1 = nil;
    id<MTLComputePipelineState> pso_moe_fp8_down_t1 = nil;
    id<MTLComputePipelineState> pso_moe_fp8_gate_up_dedup = nil;
    id<MTLComputePipelineState> pso_moe_fp8_down_dedup = nil;
    id<MTLComputePipelineState> pso_moe_fp8_gate_up_grouped = nil;
    id<MTLComputePipelineState> pso_moe_fp8_down_grouped = nil;
    id<MTLComputePipelineState> pso_moe_fp8_gate_up_mpp64 = nil;
    id<MTLComputePipelineState> pso_moe_fp8_down_mpp64 = nil;
    id<MTLComputePipelineState> pso_moe_down_reduce = nil;
    id<MTLComputePipelineState> pso_moe_down_reduce_masked = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_add_gated_shared = nil;
    id<MTLComputePipelineState> pso_argmax_stage1 = nil;
    id<MTLComputePipelineState> pso_argmax_stage2 = nil;
    id<MTLComputePipelineState> pso_hc_down_silu_fp8 = nil;
    id<MTLComputePipelineState> pso_hc_down_silu_bf16 = nil;
    id<MTLComputePipelineState> pso_hc_up_mix_fp8 = nil;
    id<MTLComputePipelineState> pso_hc_up_mix_bf16 = nil;
    id<MTLComputePipelineState> pso_hc_inj_part = nil;
    id<MTLComputePipelineState> pso_hc_inject_from_part = nil;
    id<MTLComputePipelineState> pso_hc_inject_rmsnorm_from_part = nil;
    id<MTLComputePipelineState> pso_hc_down_silu_inj_fp8 = nil;
    id<MTLComputePipelineState> pso_hc_down_silu_inj_bf16 = nil;
    id<MTLComputePipelineState> pso_bf16_gemv_1row_tg = nil;
    id<MTLComputePipelineState> pso_shared_gate_up_swiglu_fp8 = nil;
    id<MTLComputePipelineState> pso_shared_gate_up_swiglu_bf16 = nil;
    id<MTLComputePipelineState> pso_shared_down_add_fp8 = nil;
    id<MTLComputePipelineState> pso_shared_down_add_bf16 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_gate_up_t1 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_down_t1 = nil;
    id<MTLComputePipelineState> pso_dilated_conv1d_silu_add_snaps = nil;
    id<MTLComputePipelineState> pso_causal_conv1d_silu_snaps = nil;
    id<MTLComputePipelineState> pso_gated_delta_rule_snaps = nil;
    id<MTLComputePipelineState> pso_qsa_k_compress_snaps = nil;
    id<MTLComputePipelineState> pso_argmax_batch = nil;
    id<MTLComputePipelineState> pso_argmax_batch_stage1 = nil;
    id<MTLComputePipelineState> pso_argmax_batch_stage2 = nil;
    id<MTLComputePipelineState> pso_df2_concat_taps = nil;
    id<MTLComputePipelineState> pso_bf16_copy = nil;
    id<MTLComputePipelineState> pso_loop_entry_prep = nil;
    id<MTLComputePipelineState> pso_loop_proj = nil;
    id<MTLComputePipelineState> pso_loop_entry_combine = nil;
    id<MTLComputePipelineState> pso_loop_mixer_norm = nil;
    id<MTLComputePipelineState> pso_loop_mixer_combine = nil;
    id<MTLComputePipelineState> pso_loop_hc_syndrome = nil;
    id<MTLComputePipelineState> pso_loop_masked_copy = nil;

    // Adaptive-Loop Sidecar state & GPU buffers
    Qwen4LoopSidecarHost loop_host;
    Qwen4LoopStats loop_stats;
    std::vector<int> loop_core_lin_ids;
    std::vector<int> loop_core_full_ids;
    id<MTLBuffer> b_loop_entry_norm_s_w = nil;
    id<MTLBuffer> b_loop_entry_norm_a_w = nil;
    id<MTLBuffer> b_loop_entry_a = nil;
    id<MTLBuffer> b_loop_entry_b = nil;
    std::vector<id<MTLBuffer>> b_loop_entry_gs_tanh;
    std::vector<id<MTLBuffer>> b_loop_entry_gm_eff;
    std::vector<id<MTLBuffer>> b_loop_mixer_norm_w;
    std::vector<id<MTLBuffer>> b_loop_mixer_a;
    std::vector<id<MTLBuffer>> b_loop_mixer_b;
    std::vector<std::vector<id<MTLBuffer>>> b_loop_mixer_g_eff;
    std::vector<std::vector<id<MTLBuffer>>> b_loop_mixer_dk_eff;
    id<MTLBuffer> b_loop_anchor = nil;
    id<MTLBuffer> b_loop_s_prev = nil;
    id<MTLBuffer> b_loop_out_adapt = nil;
    id<MTLBuffer> b_loop_cat = nil;
    id<MTLBuffer> b_loop_s_hat = nil;
    id<MTLBuffer> b_loop_mid = nil;
    id<MTLBuffer> b_loop_delta = nil;
    id<MTLBuffer> b_loop_af_rms = nil;
    id<MTLBuffer> b_loop_syndrome = nil;
    id<MTLBuffer> b_loop_mask1 = nil;
    id<MTLBuffer> b_loop_mask2 = nil;
    std::vector<MetalQ4LoopCoreSnap> loop_pre_snaps; // [max_slots]
    std::vector<MetalQ4LoopCoreSnap> loop_p1_snaps;  // [max_slots]
    std::vector<id<MTLBuffer>> loop_p1_k;            // [n_core_full] each [max_T, kv_dim] BF16
    std::vector<id<MTLBuffer>> loop_p1_v;            // [n_core_full] each [max_T, kv_dim] BF16
    std::vector<id<MTLBuffer>> loop_p1_idx_comp_k;   // [n_core_full] each [max_T + max_slots, idx_dim] BF16
    id<MTLComputePipelineState> pso_u32_copy = nil;
    id<MTLComputePipelineState> pso_df2_store_ring_kv = nil;
    // Shared kernels from kernels.metal used by DFlash2
    id<MTLComputePipelineState> pso_df2_rmsnorm = nil;
    id<MTLComputePipelineState> pso_df2_add_rmsnorm = nil;
    id<MTLComputePipelineState> pso_df2_qk_rope = nil;
    id<MTLComputePipelineState> pso_df2_conv = nil;
    id<MTLComputePipelineState> pso_df2_conv_batch = nil;
    id<MTLComputePipelineState> pso_df2_gather_draft_rmsnorm = nil;
    id<MTLComputePipelineState> pso_df2_attn = nil;
    id<MTLComputePipelineState> pso_df2_topk16_split = nil;
    id<MTLComputePipelineState> pso_df2_topk16_merge = nil;
    id<MTLComputePipelineState> pso_vis_embed_pos = nil;
    id<MTLComputePipelineState> pso_vis_layernorm = nil;
    id<MTLComputePipelineState> pso_vis_add_bias_rope = nil;
    id<MTLComputePipelineState> pso_vis_add_bias = nil;
    id<MTLComputePipelineState> pso_vis_bidir_attn = nil;
    id<MTLComputePipelineState> pso_vis_bias_residual = nil;
    id<MTLComputePipelineState> pso_vis_bias_gelu = nil;
    id<MTLComputePipelineState> pso_vis_bias_gelu_tanh = nil;
    id<MTLComputePipelineState> pso_vis_spatial_merge = nil;
    id<MTLComputePipelineState> pso_vis_scatter_embeds = nil;
    id<MTLComputePipelineState> pso_attn_qk_prep_mrope = nil;

    bool vision_loaded = false;
    int vis_hidden = 1152;
    int vis_layers = 27;
    int vis_heads = 16;
    int vis_head_dim = 72;
    int vis_inter = 4304;
    int vis_patch = 16;
    int vis_merge = 2;
    int vis_temporal = 2;
    int vis_in_channels = 3;
    int vis_posemb_grid = 48;
    int vis_text_hidden = 2048;
    float vis_ln_eps = 1e-6f;
    float vis_rope_theta = 10000.0f;
    id<MTLBuffer> vis_patch_emb_w = nil;
    id<MTLBuffer> vis_patch_emb_b = nil;
    id<MTLBuffer> vis_pos_emb = nil;
    std::vector<MetalQ4VisionLayerWeights> vis_layer_weights;
    id<MTLBuffer> vis_merger_norm_w = nil;
    id<MTLBuffer> vis_merger_norm_b = nil;
    id<MTLBuffer> vis_merger_fc1_w = nil;
    id<MTLBuffer> vis_merger_fc1_b = nil;
    id<MTLBuffer> vis_merger_fc2_w = nil;
    id<MTLBuffer> vis_merger_fc2_b = nil;

    // Weights
    MetalQ4Linear embed_w;
    SafetensorsFile::ResolvedSlice embed_slice;
    MetalQ4Linear lm_head_w;
    MetalQ4HCWeights final_hc;
    std::vector<MetalQ4LayerWeights> layers;

    // Per-slot state
    std::vector<MetalQ4SlotState> slots;

    // RadixPrefixCache paged KV block pool + boundary snapshots
    std::vector<id<MTLBuffer>> kv_pool_k;          // [n_full] each [num_kv_blocks, kKvBlockSize, Hkv, HD] BF16
    std::vector<id<MTLBuffer>> kv_pool_v;          // [n_full] each [num_kv_blocks, kKvBlockSize, Hkv, HD] BF16
    std::vector<id<MTLBuffer>> kv_pool_idx_comp_k; // [n_full] each [num_kv_blocks, kKvBlockSize/compress_ratio, idx_dim] BF16
    std::vector<MetalQ4BoundarySnapshot> snapshots;
    std::vector<std::vector<int32_t>> slot_block_table;
    std::vector<int> slot_prefilled_pos;
    std::vector<int> slot_saved_blocks;

    // Scratch buffers
    id<MTLBuffer> b_dummy = nil;
    id<MTLBuffer> b_tokens = nil;
    id<MTLBuffer> b_argmax = nil;
    id<MTLBuffer> b_argmax_vals = nil;
    id<MTLBuffer> b_argmax_idxs = nil;
    id<MTLBuffer> b_embed = nil;
    id<MTLBuffer> b_hyper = nil;
    id<MTLBuffer> b_hyper_norm = nil;
    id<MTLBuffer> b_hc_down = nil;
    id<MTLBuffer> b_hc_up = nil;
    id<MTLBuffer> b_hc_inj = nil;
    id<MTLBuffer> b_hc_inj_part = nil;
    id<MTLBuffer> b_mixed = nil;
    id<MTLBuffer> b_sub_out = nil;

    // PLE scratch
    id<MTLBuffer> b_ple_emb = nil;
    id<MTLBuffer> b_ple_key = nil;
    id<MTLBuffer> b_ple_val = nil;
    id<MTLBuffer> b_ple_qnorm = nil;
    id<MTLBuffer> b_ple_gv = nil;
    id<MTLBuffer> b_ple_gv_norm = nil;

    // Linear attn scratch
    id<MTLBuffer> b_lin_qkv = nil;
    id<MTLBuffer> b_lin_qkv_conv = nil;
    id<MTLBuffer> b_lin_z = nil;
    id<MTLBuffer> b_lin_qkvz = nil;
    id<MTLBuffer> b_lin_a = nil;
    id<MTLBuffer> b_lin_b = nil;
    id<MTLBuffer> b_lin_ab = nil;
    id<MTLBuffer> b_lin_out = nil;
    // Chunked WY-form DeltaNet scratch (allocated when max_batch_tokens >= 64)
    uint32_t dn_max_chunks = 0u;
    id<MTLBuffer> b_dn_Q = nil;
    id<MTLBuffer> b_dn_K = nil;
    id<MTLBuffer> b_dn_Qs = nil;
    id<MTLBuffer> b_dn_Ks = nil;
    id<MTLBuffer> b_dn_Kbg = nil;
    id<MTLBuffer> b_dn_Vb = nil;
    id<MTLBuffer> b_dn_A = nil;
    id<MTLBuffer> b_dn_M = nil;
    id<MTLBuffer> b_dn_Twy = nil;
    id<MTLBuffer> b_dn_M_bf16 = nil;
    id<MTLBuffer> b_dn_G = nil;
    id<MTLBuffer> b_dn_beta = nil;
    id<MTLBuffer> b_dn_Glast = nil;
    bool disable_chunk_dn = true;
    bool disable_tiled_qsa = false;

    // Full attn + QSA scratch
    id<MTLBuffer> b_attn_qproj = nil;
    id<MTLBuffer> b_attn_q = nil;
    id<MTLBuffer> b_attn_gate = nil;
    id<MTLBuffer> b_attn_k = nil;
    id<MTLBuffer> b_attn_v = nil;
    id<MTLBuffer> b_attn_out = nil;
    id<MTLBuffer> b_idx_qk = nil;
    id<MTLBuffer> b_attn_qkv_idx = nil;
    id<MTLBuffer> b_idx_q = nil;
    id<MTLBuffer> b_qsa_scores = nil;
    id<MTLBuffer> b_qsa_sel = nil;
    id<MTLBuffer> b_attn_part_o = nil;
    id<MTLBuffer> b_attn_part_ml = nil;

    // MoE scratch
    id<MTLBuffer> b_router_logits = nil;
    id<MTLBuffer> b_topk_ids = nil;
    id<MTLBuffer> b_topk_weights = nil;
    id<MTLBuffer> b_moe_act = nil;
    id<MTLBuffer> b_moe_expert_off = nil;
    id<MTLBuffer> b_moe_expert_cnt = nil;
    id<MTLBuffer> b_moe_sorted_tk = nil;
    id<MTLBuffer> b_moe_down_tmp = nil;
    id<MTLBuffer> b_moe_active_experts = nil;
    id<MTLBuffer> b_moe_indirect_gu = nil;
    id<MTLBuffer> b_moe_indirect_dn = nil;
    id<MTLBuffer> b_shared_gate = nil;
    id<MTLBuffer> b_shared_up = nil;
    id<MTLBuffer> b_shared_out = nil;
    id<MTLBuffer> b_shared_glogit = nil;
    ExpertPoolClient* expert_pool = nullptr;
    int expert_pool_deadline_ms = kExpertPoolDefaultDeadlineMs;
    std::mutex expert_pool_eval_mu;

    // LM head logits
    id<MTLBuffer> b_logits = nil;
    id<MTLBuffer> b_logits_f32 = nil;
    id<MTLBuffer> b_verify_logits = nil;
    id<MTLBuffer> b_verify_logits_f32 = nil;
    id<MTLBuffer> b_verify_argmax = nil;
    id<MTLBuffer> b_verify_argmax_vals = nil;
    id<MTLBuffer> b_verify_argmax_idxs = nil;
    id<MTLBuffer> b_batch_logits = nil;
    id<MTLBuffer> b_batch_logits_f32 = nil;
    id<MTLBuffer> b_batch_argmax = nil;
    id<MTLBuffer> b_batch_argmax_vals = nil;
    id<MTLBuffer> b_batch_argmax_idxs = nil;
    uint32_t batch_decode_cap = 0u;
    uint32_t batch_decode_f32_cap = 0u;

    void ensure_verify_bufs(uint32_t vocab_size, bool need_bf16, bool need_f32) {
        if (need_bf16) {
            if (b_verify_logits == nil) {
                b_verify_logits = alloc_buf(sizeof(uint16_t) * kQwen4VerifyMaxTokens * (size_t)vocab_size);
            }
            if (b_verify_argmax == nil) {
                b_verify_argmax = alloc_buf(sizeof(int32_t) * kQwen4VerifyMaxTokens);
            }
            if (b_verify_argmax_vals == nil) {
                b_verify_argmax_vals = alloc_buf(sizeof(float) * kQwen4VerifyMaxTokens * 64u);
            }
            if (b_verify_argmax_idxs == nil) {
                b_verify_argmax_idxs = alloc_buf(sizeof(int32_t) * kQwen4VerifyMaxTokens * 64u);
            }
        }
        if (need_f32 && b_verify_logits_f32 == nil) {
            b_verify_logits_f32 = alloc_buf(sizeof(float) * kQwen4VerifyMaxTokens * (size_t)vocab_size);
        }
    }

    // Everything forward_verify_* and rollback_conv_states need that no drafter provides.
    void alloc_verify_rollback_state(const Qwen4VerifySnapshotPlan& vp, uint32_t vocab_size) {
        for (auto& sl : slots) {
            const size_t n_lin = sl.lin_conv_state.size();
            const size_t n_full = sl.idx_k_tail.size();
            sl.verify_conv_snaps.resize(n_lin);
            sl.verify_ssm_snaps.resize(n_lin);
            for (size_t li = 0; li < n_lin; ++li) {
                sl.verify_conv_snaps[li] = alloc_buf(vp.conv_snap_bytes);
                sl.verify_ssm_snaps[li]  = alloc_buf(vp.ssm_snap_bytes);
            }
            sl.verify_qsa_tail_snaps.resize(n_full);
            for (size_t fi = 0; fi < n_full; ++fi) {
                sl.verify_qsa_tail_snaps[fi] = alloc_buf(vp.qsa_tail_snap_bytes);
            }
            sl.verify_ple_conv_snaps = alloc_buf(vp.ple_conv_snap_bytes);
        }
        ensure_verify_bufs(vocab_size, true, true);
        verify_snaps_ready = true;
    }

    void ensure_batch_decode_bufs(uint32_t B, uint32_t vocab_size, bool need_f32) {
        if (B > batch_decode_cap) {
            b_batch_logits      = alloc_buf(sizeof(uint16_t) * (size_t)B * (size_t)vocab_size);
            b_batch_argmax      = alloc_buf(sizeof(int32_t) * (size_t)B);
            b_batch_argmax_vals = alloc_buf(sizeof(float) * (size_t)B * 64u);
            b_batch_argmax_idxs = alloc_buf(sizeof(int32_t) * (size_t)B * 64u);
            batch_decode_cap = B;
        }
        if (need_f32 && B > batch_decode_f32_cap) {
            b_batch_logits_f32 = alloc_buf(sizeof(float) * (size_t)B * (size_t)vocab_size);
            batch_decode_f32_cap = B;
        }
    }

    id<MTLBuffer> b_gather_idx = nil;
    id<MTLBuffer> b_gather_hidden = nil;
    uint32_t gather_cap = 0;

    void ensure_ragged_gather_bufs(uint32_t B, uint32_t D) {
        if (B > gather_cap) {
            b_gather_idx = alloc_buf(sizeof(uint32_t) * (size_t)B);
            b_gather_hidden = alloc_buf(sizeof(uint16_t) * (size_t)B * (size_t)D);
            gather_cap = B;
        }
    }

    // DFlash2 speculative drafter state
    bool df2_loaded = false;
    bool verify_snaps_ready = false;
    bool ngram_active = false;
    std::vector<NgramSlotHistory> ngram_hist;

    void ngram_record(int slot_id, const int32_t* tokens, int n, int pos) {
        if (!ngram_active || slot_id < 0 || slot_id >= (int)ngram_hist.size()) return;
        ngram_hist[(size_t)slot_id].record(tokens, n, pos);
    }
    void ngram_reset(int slot_id) {
        if (slot_id < 0 || slot_id >= (int)ngram_hist.size()) return;
        ngram_hist[(size_t)slot_id].reset();
    }
    int df2_num_layers = 5;
    int df2_hidden = 2048;
    int df2_heads = 16;
    int df2_kv_heads = 2;
    int df2_head_dim = 128;
    int df2_inter = 6144;
    int df2_block = 8;
    int df2_window = 2048;
    int df2_kv_cap = 2048;
    int df2_group_size = 16;
    int df2_sel_rank = 256;
    std::vector<float> df2_sel_pv;
    int32_t df2_mask_id = 248077;
    float df2_rope_theta = 10000000.0f;
    float df2_eps = 1e-6f;
    std::vector<int> df2_target_layer_ids = {19, 23, 27, 31, 35};
    int df2_tap_mode = 1; // 1 = next-layer attn_hc pre-mix (matches CUDA/ROCm), 0 = 4-stream hc_mean
    int df2_aux_stride = 0; // = max_batch_tokens
    id<MTLBuffer> b_aux_taps = nil; // [n_taps, max_batch_tokens, D] BF16

    MetalQ4Linear df2_fc;
    id<MTLBuffer> df2_hidden_norm = nil;
    id<MTLBuffer> df2_final_norm = nil;
    MetalQ4Linear df2_sel_hproj;
    id<MTLBuffer> df2_sel_pred_cb = nil;
    id<MTLBuffer> df2_sel_succ_cb = nil;
    std::vector<MetalQ4Df2Layer> df2_layers;
    std::vector<int32_t> df2_hot_map;
    int df2_hot_vocab_size = 0;
    MetalQ4Linear df2_hot_lm_head;
    std::vector<id<MTLBuffer>> df2_k_cache; // [num_layers] each [max_slots, kv_cap, kv_dim]
    std::vector<id<MTLBuffer>> df2_v_cache;
    id<MTLBuffer> df2_ctx_cat = nil;
    id<MTLBuffer> df2_ctx_fc = nil;
    id<MTLBuffer> df2_ctx_norm = nil;
    id<MTLBuffer> df2_ctx_k = nil;
    id<MTLBuffer> df2_ctx_v = nil;
    id<MTLBuffer> df2_tok_ids = nil;
    id<MTLBuffer> df2_res = nil;
    id<MTLBuffer> df2_x = nil;
    id<MTLBuffer> df2_xc = nil;
    id<MTLBuffer> df2_dyn = nil;
    id<MTLBuffer> df2_q = nil;
    id<MTLBuffer> df2_k = nil;
    id<MTLBuffer> df2_v = nil;
    id<MTLBuffer> df2_attn_out = nil;
    id<MTLBuffer> df2_proj_out = nil;
    id<MTLBuffer> df2_mlp_g = nil;
    id<MTLBuffer> df2_mlp_u = nil;
    id<MTLBuffer> df2_h_sel = nil;
    id<MTLBuffer> df2_logits_f32 = nil;
    id<MTLBuffer> df2_top_v = nil;
    id<MTLBuffer> df2_top_i = nil;
    id<MTLBuffer> df2_part_v = nil;
    id<MTLBuffer> df2_part_i = nil;
    uint32_t df2_draft_row_cap = 0;

    void ensure_df2_draft_bufs(uint32_t total_rows, uint32_t draft_v) {
        if (total_rows <= df2_draft_row_cap && df2_tok_ids != nil) return;
        size_t R = (size_t)total_rows;
        size_t D = (size_t)df2_hidden;
        size_t q_dim = (size_t)(df2_heads * df2_head_dim);
        size_t kv_dim = (size_t)(df2_kv_heads * df2_head_dim);
        size_t dyn_dim = (size_t)(4 * (df2_hidden / df2_group_size));
        df2_tok_ids    = alloc_buf(sizeof(int32_t) * R);
        df2_res        = alloc_buf(sizeof(uint16_t) * R * D);
        df2_x          = alloc_buf(sizeof(uint16_t) * R * D);
        df2_xc         = alloc_buf(sizeof(uint16_t) * R * D);
        df2_dyn        = alloc_buf(sizeof(uint16_t) * R * dyn_dim);
        df2_q          = alloc_buf(sizeof(uint16_t) * R * q_dim);
        df2_k          = alloc_buf(sizeof(uint16_t) * R * kv_dim);
        df2_v          = alloc_buf(sizeof(uint16_t) * R * kv_dim);
        df2_attn_out   = alloc_buf(sizeof(uint16_t) * R * q_dim);
        df2_proj_out   = alloc_buf(sizeof(uint16_t) * R * D);
        df2_mlp_g      = alloc_buf(sizeof(uint16_t) * R * (size_t)df2_inter);
        df2_mlp_u      = alloc_buf(sizeof(uint16_t) * R * (size_t)df2_inter);
        df2_h_sel      = alloc_buf(sizeof(uint16_t) * R * (size_t)df2_sel_rank);
        df2_logits_f32 = alloc_buf(sizeof(float) * R * (size_t)draft_v);
        df2_top_v      = alloc_buf(sizeof(float) * R * 16u);
        df2_top_i      = alloc_buf(sizeof(int32_t) * R * 16u);
        df2_part_v     = alloc_buf(sizeof(float) * R * 32u * 16u);
        df2_part_i     = alloc_buf(sizeof(int32_t) * R * 32u * 16u);
        df2_draft_row_cap = total_rows;
    }

    // Low-memory / NVMe PLE / FP8 dense / Cold-MoE LRU pool state
    const SafetensorsFile* st_ptr = nullptr;
    bool gpu_low_mem = false;
    bool fp8_dense_active = false;
    bool head_nvfp4_active = false;
    bool dense_nvfp4_active = false;
    bool nvme_embed_active = false;
    bool nvme_ple_active = false;
    bool kv_nvme_active = false;
    id<MTLBuffer> b_kv_stage_k = nil;
    id<MTLBuffer> b_kv_stage_v = nil;
    id<MTLBuffer> b_kv_gather_k = nil;
    id<MTLBuffer> b_kv_gather_v = nil;
    id<MTLBuffer> b_qsa_sel_local = nil;
    id<MTLBuffer> b_qsa_tail_loc = nil;
    uint32_t kv_gather_groups_cap = 0;
    std::vector<int32_t> kv_g2loc_scratch;
    std::vector<int32_t> kv_uniq_scratch;
    bool cold_moe_active = false;

    void ensure_kv_gather_bufs(uint32_t groups, uint32_t compress_ratio, uint32_t kv_dim) {
        if (groups > kv_gather_groups_cap) {
            size_t bytes = (size_t)groups * (size_t)compress_ratio * (size_t)kv_dim * sizeof(uint16_t);
            b_kv_gather_k = alloc_buf(bytes);
            b_kv_gather_v = alloc_buf(bytes);
            kv_gather_groups_cap = groups;
        }
    }

    static void pwrite_exact_fd(int fd, const void* src, size_t nbytes, off_t off) {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        size_t done = 0;
        while (done < nbytes) {
            ssize_t n = ::pwrite(fd, p + done, nbytes - done, off + static_cast<off_t>(done));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("KV NVMe pwrite failed");
            }
            if (n == 0) throw std::runtime_error("KV NVMe pwrite short write");
            done += static_cast<size_t>(n);
        }
    }

    static void pread_exact_fd(int fd, void* dst, size_t nbytes, off_t off) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            ssize_t n = ::pread(fd, p + done, nbytes - done, off + static_cast<off_t>(done));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("KV NVMe pread failed");
            }
            if (n == 0) {
                memset(p + done, 0, nbytes - done);
                return;
            }
            done += static_cast<size_t>(n);
        }
    }

    void checkpoint_freq_profile() const {
        if (!cold_moe_active || cold_freq_profile_path.empty()) return;
        const uint64_t total_ops = cold_lru.hits() + cold_lru.misses();
        if (total_ops == 0u) return;
        ExpertFreqProfileData data;
        data.model_fingerprint = cold_freq_fingerprint;
        data.num_layers = static_cast<uint32_t>(layers.size());
        data.num_experts = static_cast<uint32_t>(cold_num_experts);
        data.entries = cold_lru.export_freq_profile();
        if (!data.entries.empty()) {
            try { save_expert_freq_profile(cold_freq_profile_path, data); } catch (...) {}
        }
    }

    void maybe_checkpoint_freq_profile() {
        if (!cold_moe_active || cold_freq_profile_path.empty()) return;
        const uint64_t ops = cold_lru.hits() + cold_lru.misses();
        if (ops < cold_freq_last_saved_ops + 4096u) return;
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::seconds>(now - cold_freq_last_save_time).count() < 30) return;
        if (cold_freq_save_inflight->exchange(true, std::memory_order_acq_rel)) return;
        cold_freq_last_saved_ops = ops;
        cold_freq_last_save_time = now;
        ExpertFreqProfileData data;
        data.model_fingerprint = cold_freq_fingerprint;
        data.num_layers = static_cast<uint32_t>(layers.size());
        data.num_experts = static_cast<uint32_t>(cold_num_experts);
        data.entries = cold_lru.export_freq_profile();
        if (data.entries.empty()) {
            cold_freq_save_inflight->store(false, std::memory_order_release);
            return;
        }
        std::string dst_path = cold_freq_profile_path;
        auto inflight = cold_freq_save_inflight;
        auto payload = std::make_shared<ExpertFreqProfileData>(std::move(data));
        dispatch_async(cold_freq_save_queue, ^{
            try { save_expert_freq_profile(dst_path, *payload); } catch (...) {}
            inflight->store(false, std::memory_order_release);
        });
    }

    ~Impl() {
        if (cold_freq_save_queue) {
            dispatch_sync(cold_freq_save_queue, ^{});
        }
        checkpoint_freq_profile();
        for (auto& sl : slots) {
            for (int fd : sl.kv_nvme_fd_k) if (fd >= 0) ::close(fd);
            for (int fd : sl.kv_nvme_fd_v) if (fd >= 0) ::close(fd);
        }
    }
    bool moe_is_q2 = false;
    bool moe_is_q3 = false;
    bool moe_is_fp8 = false;
    double load_time_s = 0.0;
    double vram_total_mib = 0.0;
    std::string weight_format_label;
    int cold_pool_slots = 0;
    bool cold_prefill_context = false;
    size_t gate_w_one = 0;
    size_t gate_sc_one = 0;
    size_t down_w_one = 0;
    size_t down_sc_one = 0;
    MetalColdExpertLru cold_lru;
    mutable std::atomic<uint64_t> cold_nvme_bytes_read{0};
    std::string cold_freq_profile_path;
    uint64_t cold_freq_fingerprint = 0;
    int cold_num_experts = 0;
    uint64_t cold_freq_last_saved_ops = 0;
    std::chrono::steady_clock::time_point cold_freq_last_save_time = std::chrono::steady_clock::now();
    std::shared_ptr<std::atomic<bool>> cold_freq_save_inflight = std::make_shared<std::atomic<bool>>(false);
    dispatch_queue_t cold_freq_save_queue = dispatch_queue_create("com.warpgrid.qwen4.freq_save", DISPATCH_QUEUE_SERIAL);
    id<MTLBuffer> pool_w_gate = nil;
    id<MTLBuffer> pool_w_gate_sc = nil;
    id<MTLBuffer> pool_w_gate_gs = nil;
    id<MTLBuffer> pool_w_up = nil;
    id<MTLBuffer> pool_w_up_sc = nil;
    id<MTLBuffer> pool_w_up_gs = nil;
    id<MTLBuffer> pool_w_down = nil;
    id<MTLBuffer> pool_w_down_sc = nil;
    id<MTLBuffer> pool_w_down_gs = nil;
    id<MTLBuffer> b_topk_pool_ids = nil;
    id<MTLBuffer> b_sub_out_wave = nil;
    uint64_t ple_nvme_reads = 0;
    bool cold_moe_nocache = false;
    bool cold_no_depth_first = false;
    bool cold_mtlio_active = false;
    id<MTLIOCommandQueue> cold_mtlio_queue = nil;
    id<MTLSharedEvent> cold_mtlio_event = nil;
    uint64_t cold_mtlio_seq = 0;
    std::vector<id<MTLIOFileHandle>> cold_mtlio_handles;
    id<MTLIOCommandBuffer> cold_mtlio_last_cb = nil;
    std::shared_ptr<std::atomic<bool>> cold_mtlio_failed = std::make_shared<std::atomic<bool>>(false);
    dispatch_queue_t cold_io_queue = nil;

    // Per-stage profiler counters (active when profile_stages == true)
    bool profile_enabled = false;
    uint64_t prof_steps = 0;
    uint64_t prof_tokens = 0;
    uint64_t prof_cold_misses = 0;
    double prof_ple_nvme_ms = 0.0;
    double prof_attn_hc_gpu_ms = 0.0;
    double prof_cold_lru_ms = 0.0;
    double prof_cold_pread_ms = 0.0;
    double prof_moe_shared_gpu_ms = 0.0;
    double prof_lm_head_gpu_ms = 0.0;

    // Fine-grained resident GPU stage timers (via MTLCommandBuffer GPUStartTime/GPUEndTime)
    enum ProfStage : int {
        kProfEmbed = 0,
        kProfPLE,
        kProfHC,
        kProfLinProj,
        kProfDeltaNet,
        kProfFullProj,
        kProfFullAttn,
        kProfMoE,
        kProfShared,
        kProfLMHead,
        kProfNumStages
    };
    double prof_stage_ms[kProfNumStages] = {};
    std::vector<std::pair<int, id<MTLCommandBuffer>>> prof_pending_cbs;

    void flush_prof_cbs() {
        for (auto& kv : prof_pending_cbs) {
            id<MTLCommandBuffer> c = kv.second;
            double dt = (c.GPUEndTime - c.GPUStartTime) * 1000.0;
            if (dt > 0.0 && dt < 1e6) {
                prof_stage_ms[kv.first] += dt;
            }
        }
        prof_pending_cbs.clear();
    }

    int max_groups = 0;

    id<MTLBuffer> alloc_buf(size_t bytes) {
        size_t sz = std::max<size_t>(16, bytes);
        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!b) {
            throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(sz) + " bytes)");
        }
        return b;
    }

    id<MTLComputePipelineState> make_pso(const char* name, bool optional = false) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            if (optional) return nil;
            throw std::runtime_error(std::string("Missing Metal kernel function: ") + name);
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            if (optional) return nil;
            throw std::runtime_error(std::string("Failed to create Metal PSO for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return pso;
    }

    void init_metal() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("No Metal device found");
        queue = [dev newCommandQueue];
        if (!queue) throw std::runtime_error("Failed to create Metal command queue");

        NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
        dispatch_data_t data = dispatch_data_create(
            kMetalLibBytes, kMetalLibLen, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        lib = [dev newLibraryWithData:data error:&err];
#else
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        bool tried_m4 = false;
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
            tried_m4 = true;
        } else {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
#else
        opts.languageVersion = MTLLanguageVersion3_1;
#endif
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes
                                                 length:kMetalSourceLen
                                               encoding:NSUTF8StringEncoding];
        lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib && tried_m4) {
            err = nil;
            opts.languageVersion = MTLLanguageVersion3_1;
            lib = [dev newLibraryWithSource:src options:opts error:&err];
        }
#endif
        if (!lib) {
            throw std::runtime_error(std::string("Failed to load Metal library: ") +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }

        pso_bf16_gemv = make_pso("bf16_gemv_kernel");
        pso_bf16_gemv_1sg = make_pso("bf16_gemv_1sg_kernel");
        pso_bf16_small_gemm = make_pso("bf16_small_gemm_kernel");
        pso_bf16_gemm_tiled = make_pso("bf16_gemm_tiled_kernel");
        pso_bf16_gemm_tiled_f32 = make_pso("bf16_gemm_tiled_f32_kernel", true);
        pso_bf16_gemm_tiled32x64 = make_pso("bf16_gemm_tiled32x64_kernel", true);
        pso_bf16_gemm_tiled32x64_f32 = make_pso("bf16_gemm_tiled32x64_f32_kernel", true);
        pso_bf16_gemm_tiled64 = make_pso("bf16_gemm_tiled64_kernel");
        pso_bf16_gemm_tiled128x64 = make_pso("bf16_gemm_tiled128x64_kernel", true);
        pso_quant_fp8 = make_pso("quantize_bf16_to_fp8_rowwise_kernel");
        pso_fp8_gemv = make_pso("fp8_gemv_kernel");
        pso_fp8_gemv_t1 = make_pso("fp8_gemv_t1_kernel", true);
        pso_fp8_small_gemm = make_pso("fp8_small_gemm_kernel");
        pso_fp8_gemm_tiled = make_pso("fp8_gemm_tiled_kernel");
        pso_fp8_gemm_mpp64 = make_pso("fp8_gemm_mpp64_kernel", true);

        pso_embed = make_pso("qwen4_embed_kernel");
        pso_embed_nvfp4 = make_pso("qwen4_embed_nvfp4_kernel");
        pso_linear_nvfp4 = make_pso("qwen4_linear_nvfp4_kernel");
        pso_linear_nvfp4_gemv4 = make_pso("qwen4_linear_nvfp4_gemv4_kernel");
        pso_linear_nvfp4_mpp64 = make_pso("qwen4_linear_nvfp4_mpp64_kernel", true);
        pso_quant_nvfp4 = make_pso("qwen4_quant_bf16_to_nvfp4_kernel");
        pso_gather_rows_bf16 = make_pso("qwen4_gather_rows_bf16_kernel");
        pso_bf16_add_inplace = make_pso("qwen4_bf16_add_inplace_kernel");
        pso_bf16_to_f32 = make_pso("qwen4_bf16_to_f32_kernel");
        pso_rmsnorm = make_pso("qwen4_rmsnorm_kernel");
        pso_rmsnorm_gated = make_pso("qwen4_rmsnorm_gated_kernel");
        pso_hc_silu_scale = make_pso("qwen4_hc_silu_scale_kernel");
        pso_hc_mix = make_pso("qwen4_hc_mix_kernel");
        pso_hc_inject = make_pso("qwen4_hc_inject_kernel");
        pso_repeat_hc = make_pso("qwen4_repeat_hc_kernel");
        pso_hc_mean = make_pso("qwen4_hc_mean_kernel");
        pso_ple_ngram_lookup = make_pso("qwen4_ple_ngram_lookup_kernel");
        pso_ple_dequant_staged = make_pso("qwen4_ple_dequant_staged_kernel");
        pso_ple_update_hist = make_pso("qwen4_ple_update_hist_kernel");
        pso_ple_gate = make_pso("qwen4_ple_gate_kernel");
        pso_dilated_conv1d_silu_add = make_pso("qwen4_dilated_conv1d_silu_add_kernel");
        pso_causal_conv1d_silu = make_pso("qwen4_causal_conv1d_silu_kernel");
        pso_gated_delta_rule = make_pso("qwen4_gated_delta_rule_kernel");
        pso_deltanet_chunk_prep = make_pso("qwen4_deltanet_chunk_prep_kernel");
        pso_deltanet_chunk_ak_mq = make_pso("qwen4_deltanet_chunk_ak_mq_kernel");
        pso_deltanet_chunk_wy_solve = make_pso("qwen4_deltanet_chunk_wy_solve_kernel");
        pso_deltanet_chunk_wu = make_pso("qwen4_deltanet_chunk_wu_kernel");
        pso_deltanet_chunk_recurrence = make_pso("qwen4_deltanet_chunk_recurrence_kernel");
        pso_deltanet_chunk_out = make_pso("qwen4_deltanet_chunk_out_kernel");
        pso_deltanet_chunk_ak_mq_mpp = make_pso("qwen4_deltanet_chunk_ak_mq_mpp_kernel", true);
        pso_deltanet_chunk_wu_mpp = make_pso("qwen4_deltanet_chunk_wu_mpp_kernel", true);
        pso_deltanet_chunk_recurrence_mpp = make_pso("qwen4_deltanet_chunk_recurrence_mpp_kernel", true);
        pso_deltanet_chunk_out_mpp = make_pso("qwen4_deltanet_chunk_out_mpp_kernel", true);
        pso_attn_qk_prep = make_pso("qwen4_attn_qk_prep_kernel");
        pso_attn_qk_prep_staged = make_pso("qwen4_attn_qk_prep_staged_kernel");
        pso_qsa_q_prep = make_pso("qwen4_qsa_q_prep_kernel");
        pso_qsa_k_compress = make_pso("qwen4_qsa_k_compress_kernel");
        pso_qsa_k_compress_parallel = make_pso("qwen4_qsa_k_compress_parallel_kernel");
        pso_qsa_score_groups = make_pso("qwen4_qsa_score_groups_kernel");
        pso_qsa_topk_groups = make_pso("qwen4_qsa_topk_groups_kernel");
        pso_sparse_attn = make_pso("qwen4_sparse_attn_kernel");
        pso_sparse_attn_prefill_gqa8 = make_pso("qwen4_sparse_attn_prefill_gqa8_kernel");
        pso_sparse_attn_gathered_gqa8 = make_pso("qwen4_sparse_attn_gathered_gqa8_kernel");
        pso_flash_attn_dense_tiled = make_pso("qwen4_flash_attn_dense_tiled_kernel");
        pso_flash_attn_dense_mpp = make_pso("qwen4_flash_attn_dense_mpp_kernel", true);
        pso_sparse_attn_splitk = make_pso("qwen4_sparse_attn_splitk_kernel");
        pso_sparse_attn_splitk_reduce = make_pso("qwen4_sparse_attn_splitk_reduce_kernel");
        pso_moe_router = make_pso("qwen4_moe_router_kernel");
        pso_moe_router_prefill_prune = make_pso("qwen4_moe_router_prefill_prune_kernel");
        pso_moe_nvfp4_gate_up = make_pso("qwen4_moe_nvfp4_gate_up_kernel");
        pso_moe_nvfp4_down = make_pso("qwen4_moe_nvfp4_down_kernel");
        pso_moe_nvfp4_gate_up_2row = make_pso("qwen4_moe_nvfp4_gate_up_2row_kernel");
        pso_moe_nvfp4_down_2row = make_pso("qwen4_moe_nvfp4_down_2row_kernel");
        pso_moe_q2_gate_up = make_pso("qwen4_moe_q2_gate_up_kernel");
        pso_moe_q2_down = make_pso("qwen4_moe_q2_down_kernel");
        pso_moe_q3_gate_up = make_pso("qwen4_moe_q3_gate_up_kernel");
        pso_moe_q3_down = make_pso("qwen4_moe_q3_down_kernel");
        pso_moe_q3_gate_up_t1 = make_pso("qwen4_moe_q3_gate_up_t1_kernel");
        pso_moe_q3_down_t1 = make_pso("qwen4_moe_q3_down_t1_kernel");
        pso_moe_group_sort = make_pso("qwen4_moe_group_sort_kernel");
        pso_moe_group_sort_active = make_pso("qwen4_moe_group_sort_active_kernel");
        pso_moe_nvfp4_gate_up_dedup = make_pso("qwen4_moe_nvfp4_gate_up_dedup_kernel");
        pso_moe_nvfp4_down_dedup = make_pso("qwen4_moe_nvfp4_down_dedup_kernel");
        pso_moe_q3_gate_up_dedup = make_pso("qwen4_moe_q3_gate_up_dedup_kernel");
        pso_moe_q3_down_dedup = make_pso("qwen4_moe_q3_down_dedup_kernel");
        pso_moe_nvfp4_gate_up_grouped = make_pso("qwen4_moe_nvfp4_gate_up_grouped_kernel");
        pso_moe_nvfp4_down_grouped = make_pso("qwen4_moe_nvfp4_down_grouped_kernel");
        pso_moe_q2_gate_up_grouped = make_pso("qwen4_moe_q2_gate_up_grouped_kernel");
        pso_moe_q2_down_grouped = make_pso("qwen4_moe_q2_down_grouped_kernel");
        pso_moe_q3_gate_up_grouped = make_pso("qwen4_moe_q3_gate_up_grouped_kernel");
        pso_moe_q3_down_grouped = make_pso("qwen4_moe_q3_down_grouped_kernel");
        pso_moe_nvfp4_gate_up_mpp64 = make_pso("qwen4_moe_nvfp4_gate_up_mpp64_kernel", true);
        pso_moe_nvfp4_down_mpp64 = make_pso("qwen4_moe_nvfp4_down_mpp64_kernel", true);
        pso_moe_q2_gate_up_mpp64 = make_pso("qwen4_moe_q2_gate_up_mpp64_kernel", true);
        pso_moe_q2_down_mpp64 = make_pso("qwen4_moe_q2_down_mpp64_kernel", true);
        pso_moe_q3_gate_up_mpp64 = make_pso("qwen4_moe_q3_gate_up_mpp64_kernel", true);
        pso_moe_q3_down_mpp64 = make_pso("qwen4_moe_q3_down_mpp64_kernel", true);
        pso_moe_fp8_gate_up = make_pso("qwen4_moe_fp8_gate_up_kernel");
        pso_moe_fp8_down = make_pso("qwen4_moe_fp8_down_kernel");
        pso_moe_fp8_gate_up_t1 = make_pso("qwen4_moe_fp8_gate_up_t1_kernel");
        pso_moe_fp8_down_t1 = make_pso("qwen4_moe_fp8_down_t1_kernel");
        pso_moe_fp8_gate_up_dedup = make_pso("qwen4_moe_fp8_gate_up_dedup_kernel");
        pso_moe_fp8_down_dedup = make_pso("qwen4_moe_fp8_down_dedup_kernel");
        pso_moe_fp8_gate_up_grouped = make_pso("qwen4_moe_fp8_gate_up_grouped_kernel");
        pso_moe_fp8_down_grouped = make_pso("qwen4_moe_fp8_down_grouped_kernel");
        pso_moe_fp8_gate_up_mpp64 = make_pso("qwen4_moe_fp8_gate_up_mpp64_kernel", true);
        pso_moe_fp8_down_mpp64 = make_pso("qwen4_moe_fp8_down_mpp64_kernel", true);
        pso_moe_down_reduce = make_pso("qwen4_moe_down_reduce_kernel");
        pso_moe_down_reduce_masked = make_pso("qwen4_moe_down_reduce_masked_kernel");
        pso_swiglu = make_pso("qwen4_swiglu_kernel");
        pso_add_gated_shared = make_pso("qwen4_add_gated_shared_kernel");
        pso_argmax_stage1 = make_pso("qwen4_argmax_stage1_kernel");
        pso_argmax_stage2 = make_pso("qwen4_argmax_stage2_kernel");
        pso_hc_down_silu_fp8 = make_pso("qwen4_hc_down_silu_fp8_kernel");
        pso_hc_down_silu_bf16 = make_pso("qwen4_hc_down_silu_bf16_kernel");
        pso_hc_up_mix_fp8 = make_pso("qwen4_hc_up_mix_fp8_kernel");
        pso_hc_up_mix_bf16 = make_pso("qwen4_hc_up_mix_bf16_kernel");
        pso_hc_inj_part = make_pso("qwen4_hc_inj_part_kernel");
        pso_hc_inject_from_part = make_pso("qwen4_hc_inject_from_part_kernel");
        pso_hc_inject_rmsnorm_from_part = make_pso("qwen4_hc_inject_rmsnorm_from_part_kernel");
        pso_hc_down_silu_inj_fp8 = make_pso("qwen4_hc_down_silu_inj_fp8_kernel");
        pso_hc_down_silu_inj_bf16 = make_pso("qwen4_hc_down_silu_inj_bf16_kernel");
        pso_bf16_gemv_1row_tg = make_pso("qwen4_bf16_gemv_1row_tg_kernel");
        pso_shared_gate_up_swiglu_fp8 = make_pso("qwen4_shared_gate_up_swiglu_fp8_kernel");
        pso_shared_gate_up_swiglu_bf16 = make_pso("qwen4_shared_gate_up_swiglu_bf16_kernel");
        pso_shared_down_add_fp8 = make_pso("qwen4_shared_down_add_fp8_kernel");
        pso_shared_down_add_bf16 = make_pso("qwen4_shared_down_add_bf16_kernel");
        pso_moe_nvfp4_gate_up_t1 = make_pso("qwen4_moe_nvfp4_gate_up_t1_kernel");
        pso_moe_nvfp4_down_t1 = make_pso("qwen4_moe_nvfp4_down_t1_kernel");
        pso_dilated_conv1d_silu_add_snaps = make_pso("qwen4_dilated_conv1d_silu_add_snaps_kernel");
        pso_causal_conv1d_silu_snaps = make_pso("qwen4_causal_conv1d_silu_snaps_kernel");
        pso_gated_delta_rule_snaps = make_pso("qwen4_gated_delta_rule_snaps_kernel");
        pso_qsa_k_compress_snaps = make_pso("qwen4_qsa_k_compress_snaps_kernel");
        pso_argmax_batch = make_pso("qwen4_argmax_batch_kernel");
        pso_argmax_batch_stage1 = make_pso("qwen4_argmax_batch_stage1_kernel");
        pso_argmax_batch_stage2 = make_pso("qwen4_argmax_batch_stage2_kernel");
        pso_df2_concat_taps = make_pso("qwen4_df2_concat_taps_kernel");
        pso_bf16_copy = make_pso("qwen4_bf16_copy_kernel");
        pso_loop_entry_prep = make_pso("qwen4_loop_entry_prep_kernel");
        pso_loop_proj = make_pso("qwen4_loop_bf16w_f32io_proj_kernel");
        pso_loop_entry_combine = make_pso("qwen4_loop_entry_combine_kernel");
        pso_loop_mixer_norm = make_pso("qwen4_loop_mixer_norm_kernel");
        pso_loop_mixer_combine = make_pso("qwen4_loop_mixer_combine_kernel");
        pso_loop_hc_syndrome = make_pso("qwen4_loop_hc_syndrome_kernel");
        pso_loop_masked_copy = make_pso("qwen4_loop_masked_copy_kernel");
        pso_u32_copy = make_pso("qwen4_u32_copy_kernel");
        pso_df2_store_ring_kv = make_pso("qwen4_df2_store_ring_kv_kernel");
        if (const char* tm = std::getenv("WARPGRID_Q4_TAP_MODE")) {
            df2_tap_mode = std::atoi(tm);
        }
        pso_df2_rmsnorm = make_pso("rmsnorm_kernel", true);
        pso_df2_add_rmsnorm = make_pso("add_rmsnorm_kernel", true);
        pso_df2_qk_rope = make_pso("qk_norm_rope_kernel", true);
        pso_df2_conv = make_pso("dflash2_grouped_dyn_conv_kernel", true);
        pso_df2_conv_batch = make_pso("qwen4_df2_grouped_dyn_conv_batch_kernel", true);
        pso_df2_gather_draft_rmsnorm = make_pso("qwen4_df2_gather_draft_rows_rmsnorm_kernel", true);
        pso_df2_attn = make_pso("dflash2_block_attn_kernel", true);
        pso_df2_topk16_split = make_pso("dflash2_topk16_split_kernel", true);
        pso_df2_topk16_merge = make_pso("dflash2_topk16_merge_kernel", true);
        pso_vis_embed_pos = make_pso("qwen4_vision_embed_pos_kernel");
        pso_vis_layernorm = make_pso("vision_layernorm_kernel", true);
        pso_vis_add_bias_rope = make_pso("qwen4_vision_add_bias_rope_kernel");
        pso_vis_add_bias = make_pso("vision_add_bias_kernel", true);
        pso_vis_bidir_attn = make_pso("vision_bidir_attn_kernel", true);
        pso_vis_bias_residual = make_pso("qwen4_vision_bias_residual_kernel");
        pso_vis_bias_gelu = make_pso("vision_bias_gelu_kernel", true);
        pso_vis_bias_gelu_tanh = make_pso("qwen4_vision_bias_gelu_tanh_kernel");
        pso_vis_spatial_merge = make_pso("qwen4_vision_spatial_merge_kernel");
        pso_vis_scatter_embeds = make_pso("vision_scatter_embeds_kernel", true);
        pso_attn_qk_prep_mrope = make_pso("qwen4_attn_qk_prep_mrope_kernel");
    }

    void encode_linear_bf16(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> X, size_t x_off,
                            id<MTLBuffer> W, size_t w_off,
                            id<MTLBuffer> Y_bf, size_t y_bf_off,
                            id<MTLBuffer> Y_f32, size_t y_f32_off,
                            uint32_t M, uint32_t N, uint32_t K, bool out_fp32)
    {
        const bool has_32x64 = out_fp32 ? (pso_bf16_gemm_tiled32x64_f32 != nil) : (pso_bf16_gemm_tiled32x64 != nil);
        const bool has_128x64 = (pso_bf16_gemm_tiled128x64 != nil);
        const bool has_f32_tiled = (pso_bf16_gemm_tiled_f32 != nil);
        const bool zero_offs = (x_off == 0u && w_off == 0u && y_bf_off == 0u);
        const auto kind = ink::select_qwen4_bf16_gemm_kernel(
            M, N, K, out_fp32, has_32x64, has_128x64, has_f32_tiled, zero_offs);
        GemvParams gp{M, N, K, out_fp32 ? 1u : 0u};
        switch (kind) {
            case ink::Qwen4Bf16GemmKernel::Tiled128x64: {
                [enc setComputePipelineState:pso_bf16_gemm_tiled128x64];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:Y_bf offset:y_bf_off atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 127u) / 128u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            case ink::Qwen4Bf16GemmKernel::Tiled64: {
                [enc setComputePipelineState:pso_bf16_gemm_tiled64];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:Y_bf offset:y_bf_off atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            case ink::Qwen4Bf16GemmKernel::Tiled32x64Mpp: {
                [enc setComputePipelineState:(out_fp32 ? pso_bf16_gemm_tiled32x64_f32 : pso_bf16_gemm_tiled32x64)];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:(out_fp32 ? Y_f32 : Y_bf) offset:(out_fp32 ? y_f32_off : y_bf_off) atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            case ink::Qwen4Bf16GemmKernel::Tiled32: {
                [enc setComputePipelineState:(out_fp32 ? pso_bf16_gemm_tiled_f32 : pso_bf16_gemm_tiled)];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:(out_fp32 ? Y_f32 : Y_bf) offset:(out_fp32 ? y_f32_off : y_bf_off) atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            case ink::Qwen4Bf16GemmKernel::Gemv1RowTg: {
                Q4HcDownParams dp{N, K, 1.0f, M};
                [enc setComputePipelineState:pso_bf16_gemv_1row_tg];
                [enc setBuffer:X offset:0 atIndex:0];
                [enc setBuffer:W offset:0 atIndex:1];
                [enc setBuffer:Y_bf offset:0 atIndex:2];
                [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            case ink::Qwen4Bf16GemmKernel::SmallGemm: {
                [enc setComputePipelineState:pso_bf16_small_gemm];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:2];
                [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                return;
            }
            case ink::Qwen4Bf16GemmKernel::Gemv1Sg: {
                [enc setComputePipelineState:pso_bf16_gemv_1sg];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:2];
                [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                return;
            }
            case ink::Qwen4Bf16GemmKernel::Gemv:
            default: {
                [enc setComputePipelineState:pso_bf16_gemv];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:2];
                [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
    }

    void encode_linear_fp8(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> X, size_t x_off,
                           id<MTLBuffer> W8, size_t w8_off,
                           id<MTLBuffer> Wsc, size_t wsc_off,
                           id<MTLBuffer> Y_bf, size_t y_bf_off,
                           id<MTLBuffer> Y_f32, size_t y_f32_off,
                           uint32_t M, uint32_t N, uint32_t K, bool out_fp32)
    {
        GemvParams gp{M, N, K, out_fp32 ? 1u : 0u};
        if (M >= 9u && (K & 63u) == 0u && pso_fp8_gemm_mpp64 != nil) {
            [enc setComputePipelineState:pso_fp8_gemm_mpp64];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W8 offset:w8_off atIndex:1];
            [enc setBuffer:Wsc offset:wsc_off atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (M >= 9u && (K & 31u) == 0u) {
            [enc setComputePipelineState:pso_fp8_gemm_tiled];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W8 offset:w8_off atIndex:1];
            [enc setBuffer:Wsc offset:wsc_off atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (M >= 2u && M <= 8u && (K & 3u) == 0u) {
            [enc setComputePipelineState:pso_fp8_small_gemm];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W8 offset:w8_off atIndex:1];
            [enc setBuffer:Wsc offset:wsc_off atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (M == 1u && (K & 3u) == 0u && pso_fp8_gemv_t1 != nil) {
            [enc setComputePipelineState:pso_fp8_gemv_t1];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W8 offset:w8_off atIndex:1];
            [enc setBuffer:Wsc offset:wsc_off atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:pso_fp8_gemv];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:W8 offset:w8_off atIndex:1];
        [enc setBuffer:Wsc offset:wsc_off atIndex:2];
        [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
        [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_linear(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> X, size_t x_off,
                       const MetalQ4Linear& W,
                       id<MTLBuffer> Y_bf, size_t y_bf_off,
                       id<MTLBuffer> Y_f32, size_t y_f32_off,
                       uint32_t M, uint32_t N, uint32_t K, bool out_fp32)
    {
        if (W.is_nvfp4) {
            Q4LinearNvfp4Params p{M, N, K, out_fp32 ? 1u : 0u, W.w_gs};
            if (M >= 4u && pso_linear_nvfp4_mpp64 != nil) {
                [enc setComputePipelineState:pso_linear_nvfp4_mpp64];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W.w offset:W.w_off atIndex:1];
                [enc setBuffer:W.w_sc offset:W.w_sc_off atIndex:2];
                [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
                [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            [enc setComputePipelineState:pso_linear_nvfp4];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W.w offset:W.w_off atIndex:1];
            [enc setBuffer:W.w_sc offset:W.w_sc_off atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (W.is_fp8) {
            encode_linear_fp8(enc, X, x_off, W.w, W.w_off, W.w_sc, W.w_sc_off, Y_bf, y_bf_off, Y_f32, y_f32_off, M, N, K, out_fp32);
            return;
        }
        encode_linear_bf16(enc, X, x_off, W.w, W.w_off, Y_bf, y_bf_off, Y_f32, y_f32_off, M, N, K, out_fp32);
    }

    void encode_rmsnorm(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> out,
                        uint32_t rows, uint32_t total_dim, uint32_t group_size, float eps)
    {
        uint32_t num_groups = total_dim / group_size;
        uint32_t blocks = rows * num_groups;
        uint32_t threads = (group_size >= 256u) ? 256u : 128u;
        Q4RmsNormParams p{total_dim, group_size, eps};
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    bool hc_inj_used_part = false;
    bool hc_next_norm_fused = false;

    void encode_hc_pre(id<MTLComputeCommandEncoder> enc, const Qwen4Config& cfg,
                       const MetalQ4HCWeights& w, uint32_t T, bool compute_inject,
                       bool allow_inj_part = true)
    {
        uint32_t D = (uint32_t)cfg.hidden_size;
        uint32_t hc = (uint32_t)cfg.hc_count;
        uint32_t hc_D = hc * D;
        uint32_t lowrank = (uint32_t)cfg.hc_lowrank;

        if (!hc_next_norm_fused) {
            encode_rmsnorm(enc, b_hyper, w.hc_norm, b_hyper_norm, T, hc_D, D, cfg.rms_norm_eps);
        }
        hc_next_norm_fused = false;

        const bool can_fuse_inj =
            (compute_inject && allow_inj_part && T >= 1u && T <= 8u && hc == 4u && hc_D <= 8192u && (hc_D & 3u) == 0u &&
             !w.block_inject_weight.is_fp8 && !w.block_inject_weight.is_nvfp4);

        hc_inj_used_part = false;
        if (T >= 1u && T <= 8u && lowrank <= 256u && (lowrank & 3u) == 0u && (hc_D & 3u) == 0u &&
            !w.input_mix_weight_down.is_nvfp4 && !w.input_mix_weight_up.is_nvfp4) {
            Q4HcDownParams dp{lowrank, hc_D, 1.0f / float(hc), T};
            if (can_fuse_inj) {
                if (w.input_mix_weight_down.is_fp8) {
                    [enc setComputePipelineState:pso_hc_down_silu_inj_fp8];
                    [enc setBuffer:b_hyper_norm offset:0 atIndex:0];
                    [enc setBuffer:w.input_mix_weight_down.w offset:0 atIndex:1];
                    [enc setBuffer:w.input_mix_weight_down.w_sc offset:0 atIndex:2];
                    [enc setBuffer:w.block_inject_weight.w offset:0 atIndex:3];
                    [enc setBuffer:b_hc_down offset:0 atIndex:4];
                    [enc setBuffer:b_hc_inj_part offset:0 atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                } else {
                    [enc setComputePipelineState:pso_hc_down_silu_inj_bf16];
                    [enc setBuffer:b_hyper_norm offset:0 atIndex:0];
                    [enc setBuffer:w.input_mix_weight_down.w offset:0 atIndex:1];
                    [enc setBuffer:w.block_inject_weight.w offset:0 atIndex:2];
                    [enc setBuffer:b_hc_down offset:0 atIndex:3];
                    [enc setBuffer:b_hc_inj_part offset:0 atIndex:4];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                }
                [enc dispatchThreadgroups:MTLSizeMake(lowrank + 32u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                hc_inj_used_part = true;
            } else {
                if (w.input_mix_weight_down.is_fp8) {
                    [enc setComputePipelineState:pso_hc_down_silu_fp8];
                    [enc setBuffer:b_hyper_norm offset:0 atIndex:0];
                    [enc setBuffer:w.input_mix_weight_down.w offset:0 atIndex:1];
                    [enc setBuffer:w.input_mix_weight_down.w_sc offset:0 atIndex:2];
                    [enc setBuffer:b_hc_down offset:0 atIndex:3];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                } else {
                    [enc setComputePipelineState:pso_hc_down_silu_bf16];
                    [enc setBuffer:b_hyper_norm offset:0 atIndex:0];
                    [enc setBuffer:w.input_mix_weight_down.w offset:0 atIndex:1];
                    [enc setBuffer:b_hc_down offset:0 atIndex:2];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake(lowrank, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            Q4HcUpMixParams up{D, hc, lowrank, T};
            if (w.input_mix_weight_up.is_fp8) {
                [enc setComputePipelineState:pso_hc_up_mix_fp8];
                [enc setBuffer:b_hc_down offset:0 atIndex:0];
                [enc setBuffer:b_hyper_norm offset:0 atIndex:1];
                [enc setBuffer:w.input_mix_weight_up.w offset:0 atIndex:2];
                [enc setBuffer:w.input_mix_weight_up.w_sc offset:0 atIndex:3];
                [enc setBuffer:b_mixed offset:0 atIndex:4];
                [enc setBytes:&up length:sizeof(up) atIndex:5];
            } else {
                [enc setComputePipelineState:pso_hc_up_mix_bf16];
                [enc setBuffer:b_hc_down offset:0 atIndex:0];
                [enc setBuffer:b_hyper_norm offset:0 atIndex:1];
                [enc setBuffer:w.input_mix_weight_up.w offset:0 atIndex:2];
                [enc setBuffer:b_mixed offset:0 atIndex:3];
                [enc setBytes:&up length:sizeof(up) atIndex:4];
            }
            [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_linear(enc, b_hyper_norm, 0, w.input_mix_weight_down, b_hc_down, 0, nil, 0, T, lowrank, hc_D, false);

            {
                uint32_t n = T * lowrank;
                Q4HcSiluScaleParams p{n, 1.0f / float(hc)};
                [enc setComputePipelineState:pso_hc_silu_scale];
                [enc setBuffer:b_hc_down offset:0 atIndex:0];
                [enc setBytes:&p length:sizeof(p) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            encode_linear(enc, b_hc_down, 0, w.input_mix_weight_up, b_hc_up, 0, nil, 0, T, hc_D, lowrank, false);

            {
                uint32_t n = T * D;
                Q4HcParams p{T, hc, D};
                [enc setComputePipelineState:pso_hc_mix];
                [enc setBuffer:b_hyper_norm offset:0 atIndex:0];
                [enc setBuffer:b_hc_up offset:0 atIndex:1];
                [enc setBuffer:b_mixed offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        if (compute_inject && !hc_inj_used_part) {
            if (allow_inj_part && T >= 1u && T <= 8u && hc <= 4u && hc_D <= 8192u && (hc_D & 3u) == 0u &&
                !w.block_inject_weight.is_fp8 && !w.block_inject_weight.is_nvfp4) {
                uint32_t split_k = 32u;
                Q4HcInjPartParams ip{hc, hc_D, D, split_k, T};
                [enc setComputePipelineState:pso_hc_inj_part];
                [enc setBuffer:b_hyper_norm offset:0 atIndex:0];
                [enc setBuffer:w.block_inject_weight.w offset:0 atIndex:1];
                [enc setBuffer:b_hc_inj_part offset:0 atIndex:2];
                [enc setBytes:&ip length:sizeof(ip) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(split_k, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                hc_inj_used_part = true;
            } else {
                encode_linear(enc, b_hyper_norm, 0, w.block_inject_weight, b_hc_inj, 0, nil, 0, T, hc, hc_D, false);
            }
        }
    }

    void encode_hc_inject(id<MTLComputeCommandEncoder> enc, const Qwen4Config& cfg, uint32_t T,
                          id<MTLBuffer> next_hc_norm = nil) {
        uint32_t D = (uint32_t)cfg.hidden_size;
        uint32_t hc = (uint32_t)cfg.hc_count;
        uint32_t n = T * hc * D;
        hc_next_norm_fused = false;
        if (T >= 1u && T <= 8u && hc_inj_used_part) {
            if (next_hc_norm != nil && (D & 3u) == 0u) {
                Q4HcInjectRmsNormParams rp{hc, D, 32u, T, cfg.rms_norm_eps};
                [enc setComputePipelineState:pso_hc_inject_rmsnorm_from_part];
                [enc setBuffer:b_hyper offset:0 atIndex:0];
                [enc setBuffer:b_sub_out offset:0 atIndex:1];
                [enc setBuffer:b_hc_inj_part offset:0 atIndex:2];
                [enc setBuffer:next_hc_norm offset:0 atIndex:3];
                [enc setBuffer:b_hyper_norm offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T * hc, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                hc_next_norm_fused = true;
                return;
            }
            Q4HcInjPartParams ip{hc, hc * D, D, 32u, T};
            [enc setComputePipelineState:pso_hc_inject_from_part];
            [enc setBuffer:b_hyper offset:0 atIndex:0];
            [enc setBuffer:b_sub_out offset:0 atIndex:1];
            [enc setBuffer:b_hc_inj_part offset:0 atIndex:2];
            [enc setBytes:&ip length:sizeof(ip) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        Q4HcParams p{T, hc, D};
        [enc setComputePipelineState:pso_hc_inject];
        [enc setBuffer:b_hyper offset:0 atIndex:0];
        [enc setBuffer:b_sub_out offset:0 atIndex:1];
        [enc setBuffer:b_hc_inj offset:0 atIndex:2];
        [enc setBuffer:b_hyper offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void stage_embed_nvme(const Qwen4Config& cfg, const int32_t* h_tokens, uint32_t T) {
        if (!nvme_embed_active || T == 0u) return;
        const size_t row_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t);
        const int64_t vocab = static_cast<int64_t>(cfg.vocab_size);
        uint8_t* dst = static_cast<uint8_t*>(b_embed.contents);
        auto do_tok = [&](uint32_t t) {
            int32_t tok = h_tokens[t];
            if (tok < 0 || static_cast<int64_t>(tok) >= vocab) {
                std::memset(dst + static_cast<size_t>(t) * row_bytes, 0, row_bytes);
                return;
            }
            SafetensorsFile::pread_resolved(
                embed_slice,
                static_cast<size_t>(tok) * row_bytes,
                dst + static_cast<size_t>(t) * row_bytes,
                row_bytes);
        };
        if (T >= 8u) {
            std::mutex err_mu;
            std::exception_ptr io_err = nullptr;
            std::mutex* err_mu_ptr = &err_mu;
            std::exception_ptr* io_err_ptr = &io_err;
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(static_cast<size_t>(T), q, ^(size_t ti) {
                try {
                    do_tok(static_cast<uint32_t>(ti));
                } catch (...) {
                    std::lock_guard<std::mutex> lk(*err_mu_ptr);
                    if (!*io_err_ptr) *io_err_ptr = std::current_exception();
                }
            });
            if (io_err) std::rethrow_exception(io_err);
        } else {
            for (uint32_t t = 0u; t < T; ++t) do_tok(t);
        }
    }

    void stage_ple_nvme(const Qwen4Config& cfg, const int32_t* h_tokens, uint32_t T, int slot_id) {
        if (!nvme_ple_active || T == 0u) return;
        auto tp0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int64_t* tok_hist = static_cast<const int64_t*>(slots[slot_id].ple_tok_hist.contents);
        for (auto& lw : layers) {
            if (!lw.ple.present || !lw.ple.nvme_mode) continue;
            uint8_t* dst = static_cast<uint8_t*>(lw.ple.staged_fp8.contents);
            const size_t n_shards = lw.ple.shard_slices.size();
            const auto* slices = lw.ple.shard_slices.data();
            auto do_token = [&](uint32_t t) {
                for (uint32_t h = 0u; h < 16u; ++h) {
                    Qwen4PleLocation loc = qwen4_ple_ngram_locate(
                        h_tokens, tok_hist,
                        lw.ple.h_multipliers.data(),
                        lw.ple.h_head_vocab_sizes.data(),
                        lw.ple.h_head_offsets.data(),
                        cfg.eos_token_id, lw.ple.rows_per_shard, t, h);
                    if (loc.shard < 0 || static_cast<size_t>(loc.shard) >= n_shards || loc.local_row < 0) {
                        throw std::runtime_error("NVMe PLE n-gram lookup out of bounds");
                    }
                    SafetensorsFile::pread_resolved(
                        slices[static_cast<size_t>(loc.shard)],
                        static_cast<size_t>(loc.local_row) * 128u,
                        dst + (static_cast<size_t>(t) * 16u + static_cast<size_t>(h)) * 128u,
                        128u);
                }
            };
            if (T >= 8u) {
                std::mutex err_mu;
                std::exception_ptr io_err = nullptr;
                std::mutex* err_mu_ptr = &err_mu;
                std::exception_ptr* io_err_ptr = &io_err;
                dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                dispatch_apply(static_cast<size_t>(T), q, ^(size_t ti) {
                    try {
                        do_token(static_cast<uint32_t>(ti));
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(*err_mu_ptr);
                        if (!*io_err_ptr) *io_err_ptr = std::current_exception();
                    }
                });
                if (io_err) std::rethrow_exception(io_err);
            } else {
                for (uint32_t t = 0u; t < T; ++t) do_token(t);
            }
            ple_nvme_reads += static_cast<uint64_t>(T) * 16u;
        }
        if (profile_enabled) {
            prof_ple_nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
    }

    void stage_ple_nvme_multi(const Qwen4Config& cfg, const int32_t* h_tokens,
                              const int32_t* seg_slots, uint32_t seg_count,
                              const int32_t* seg_offsets) {
        if (!nvme_ple_active || seg_count == 0u) return;
        auto tp0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        uint64_t total_toks = 0u;
        for (uint32_t b = 0u; b < seg_count; ++b) {
            uint32_t slen = seg_offsets ? static_cast<uint32_t>(seg_offsets[b + 1u] - seg_offsets[b]) : 1u;
            total_toks += slen;
        }
        for (auto& lw : layers) {
            if (!lw.ple.present || !lw.ple.nvme_mode) continue;
            uint8_t* dst = static_cast<uint8_t*>(lw.ple.staged_fp8.contents);
            const size_t n_shards = lw.ple.shard_slices.size();
            const auto* slices = lw.ple.shard_slices.data();
            auto do_seg = [&](uint32_t b) {
                uint32_t soff = seg_offsets ? static_cast<uint32_t>(seg_offsets[b]) : b;
                uint32_t slen = seg_offsets ? static_cast<uint32_t>(seg_offsets[b + 1u] - seg_offsets[b]) : 1u;
                const int64_t* tok_hist = static_cast<const int64_t*>(slots[seg_slots[b]].ple_tok_hist.contents);
                const int32_t* tok_b = h_tokens + soff;
                for (uint32_t t = 0u; t < slen; ++t) {
                    for (uint32_t h = 0u; h < 16u; ++h) {
                        Qwen4PleLocation loc = qwen4_ple_ngram_locate(
                            tok_b, tok_hist,
                            lw.ple.h_multipliers.data(),
                            lw.ple.h_head_vocab_sizes.data(),
                            lw.ple.h_head_offsets.data(),
                            cfg.eos_token_id, lw.ple.rows_per_shard, t, h);
                        if (loc.shard < 0 || static_cast<size_t>(loc.shard) >= n_shards || loc.local_row < 0) {
                            throw std::runtime_error("NVMe PLE multi-seg n-gram lookup out of bounds");
                        }
                        SafetensorsFile::pread_resolved(
                            slices[static_cast<size_t>(loc.shard)],
                            static_cast<size_t>(loc.local_row) * 128u,
                            dst + (static_cast<size_t>(soff + t) * 16u + static_cast<size_t>(h)) * 128u,
                            128u);
                    }
                }
            };
            if (seg_count >= 2u) {
                std::mutex err_mu;
                std::exception_ptr io_err = nullptr;
                std::mutex* err_mu_ptr = &err_mu;
                std::exception_ptr* io_err_ptr = &io_err;
                dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                dispatch_apply(static_cast<size_t>(seg_count), q, ^(size_t bi) {
                    try {
                        do_seg(static_cast<uint32_t>(bi));
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(*err_mu_ptr);
                        if (!*io_err_ptr) *io_err_ptr = std::current_exception();
                    }
                });
                if (io_err) std::rethrow_exception(io_err);
            } else {
                do_seg(0u);
            }
            ple_nvme_reads += total_toks * 16u;
        }
        if (profile_enabled) {
            prof_ple_nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
    }

    void load_cold_expert_into_slot(const MetalQ4LayerWeights& lw, int expert_id, int pool_slot) {
        const auto& es = lw.cold_experts[static_cast<size_t>(expert_id)];
        const size_t s = static_cast<size_t>(pool_slot);
        const bool nc = cold_moe_nocache;
        uint8_t* p_wg    = static_cast<uint8_t*>(pool_w_gate.contents);
        uint8_t* p_wg_sc = static_cast<uint8_t*>(pool_w_gate_sc.contents);
        float*   p_wg_gs = static_cast<float*>(pool_w_gate_gs.contents);
        uint8_t* p_wu    = static_cast<uint8_t*>(pool_w_up.contents);
        uint8_t* p_wu_sc = static_cast<uint8_t*>(pool_w_up_sc.contents);
        float*   p_wu_gs = static_cast<float*>(pool_w_up_gs.contents);
        uint8_t* p_wd    = static_cast<uint8_t*>(pool_w_down.contents);
        uint8_t* p_wd_sc = static_cast<uint8_t*>(pool_w_down_sc.contents);
        float*   p_wd_gs = static_cast<float*>(pool_w_down_gs.contents);

        SafetensorsFile::pread_resolved(es.w_gate,    0, p_wg    + s * gate_w_one,  gate_w_one,    nc);
        SafetensorsFile::pread_resolved(es.w_gate_sc, 0, p_wg_sc + s * gate_sc_one, gate_sc_one,   nc);
        if (!lw.moe_is_fp8) SafetensorsFile::pread_resolved(es.w_gate_gs, 0, &p_wg_gs[s], sizeof(float), nc);

        SafetensorsFile::pread_resolved(es.w_up,      0, p_wu    + s * gate_w_one,  gate_w_one,    nc);
        SafetensorsFile::pread_resolved(es.w_up_sc,   0, p_wu_sc + s * gate_sc_one, gate_sc_one,   nc);
        if (!lw.moe_is_fp8) SafetensorsFile::pread_resolved(es.w_up_gs,   0, &p_wu_gs[s], sizeof(float), nc);

        SafetensorsFile::pread_resolved(es.w_down,    0, p_wd    + s * down_w_one,  down_w_one,    nc);
        SafetensorsFile::pread_resolved(es.w_down_sc, 0, p_wd_sc + s * down_sc_one, down_sc_one,   nc);
        if (!lw.moe_is_fp8) SafetensorsFile::pread_resolved(es.w_down_gs, 0, &p_wd_gs[s], sizeof(float), nc);
        const uint64_t gs_b = lw.moe_is_fp8 ? 0ull : static_cast<uint64_t>(sizeof(float));
        const uint64_t bytes =
            2ull * (static_cast<uint64_t>(gate_w_one + gate_sc_one) + gs_b) +
            static_cast<uint64_t>(down_w_one + down_sc_one) + gs_b;
        cold_nvme_bytes_read.fetch_add(bytes, std::memory_order_relaxed);
    }

    void check_cold_mtlio_status() {
        if (!cold_mtlio_active) return;
        if (cold_mtlio_last_cb != nil) {
            if (@available(macOS 14.0, *)) {
                [cold_mtlio_last_cb waitUntilCompleted];
                MTLIOStatus st = cold_mtlio_last_cb.status;
                cold_mtlio_last_cb = nil;
                if (st != MTLIOStatusComplete) {
                    cold_mtlio_failed->store(true, std::memory_order_release);
                }
            }
        }
        if (cold_mtlio_failed->exchange(false, std::memory_order_acq_rel)) {
            throw std::runtime_error("Cold-MoE MTLIOCommandBuffer read failed");
        }
    }

    uint64_t submit_cold_misses_mtlio(const MetalQ4LayerWeights& lw,
                                      const std::vector<std::pair<int, int>>& misses) {
        if (@available(macOS 14.0, *)) {
            check_cold_mtlio_status();
            id<MTLIOCommandBuffer> iocb = [cold_mtlio_queue commandBuffer];
            for (const auto& mp : misses) {
                const auto& es = lw.cold_experts[static_cast<size_t>(mp.first)];
                const size_t s = static_cast<size_t>(mp.second);
                auto load_part = [&](const SafetensorsFile::ResolvedSlice& rs, id<MTLBuffer> dst, size_t dst_off, size_t nbytes) {
                    if (nbytes == 0u) return;
                    [iocb loadBuffer:dst offset:dst_off size:nbytes
                        sourceHandle:cold_mtlio_handles[rs.shard_idx]
                  sourceHandleOffset:static_cast<NSUInteger>(rs.file_offset)];
                    cold_nvme_bytes_read.fetch_add(static_cast<uint64_t>(nbytes), std::memory_order_relaxed);
                };
                load_part(es.w_gate,    pool_w_gate,    s * gate_w_one,  gate_w_one);
                load_part(es.w_gate_sc, pool_w_gate_sc, s * gate_sc_one, gate_sc_one);
                if (!lw.moe_is_fp8) load_part(es.w_gate_gs, pool_w_gate_gs, s * sizeof(float), sizeof(float));
                load_part(es.w_up,      pool_w_up,      s * gate_w_one,  gate_w_one);
                load_part(es.w_up_sc,   pool_w_up_sc,   s * gate_sc_one, gate_sc_one);
                if (!lw.moe_is_fp8) load_part(es.w_up_gs,   pool_w_up_gs,   s * sizeof(float), sizeof(float));
                load_part(es.w_down,    pool_w_down,    s * down_w_one,  down_w_one);
                load_part(es.w_down_sc, pool_w_down_sc, s * down_sc_one, down_sc_one);
                if (!lw.moe_is_fp8) load_part(es.w_down_gs, pool_w_down_gs, s * sizeof(float), sizeof(float));
            }
            uint64_t sig = ++cold_mtlio_seq;
            std::shared_ptr<std::atomic<bool>> failed_ptr = cold_mtlio_failed;
            id<MTLSharedEvent> ev = cold_mtlio_event;
            [iocb addCompletedHandler:^(id<MTLIOCommandBuffer> done) {
                if (done.status != MTLIOStatusComplete) {
                    failed_ptr->store(true, std::memory_order_release);
                    if (ev.signaledValue < sig) {
                        ev.signaledValue = sig;
                    }
                }
            }];
            [iocb signalEvent:cold_mtlio_event value:sig];
            cold_mtlio_last_cb = iocb;
            [iocb commit];
            return sig;
        }
        return 0ull;
    }

    void load_cold_layer_into_slots(const MetalQ4LayerWeights& lw, int slot_base, int num_experts) {
        if (num_experts <= 0) return;
        const int n_workers = std::min(8, num_experts);
        std::mutex err_mu;
        std::exception_ptr io_err = nullptr;
        std::mutex* err_mu_ptr = &err_mu;
        std::exception_ptr* io_err_ptr = &io_err;
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(static_cast<size_t>(n_workers), q, ^(size_t wi) {
            try {
                int e0 = static_cast<int>((wi * static_cast<size_t>(num_experts)) / static_cast<size_t>(n_workers));
                int e1 = static_cast<int>(((wi + 1u) * static_cast<size_t>(num_experts)) / static_cast<size_t>(n_workers));
                for (int e = e0; e < e1; ++e) {
                    load_cold_expert_into_slot(lw, e, slot_base + e);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(*err_mu_ptr);
                if (!*io_err_ptr) *io_err_ptr = std::current_exception();
            }
        });
        if (io_err) std::rethrow_exception(io_err);
    }

    bool cold_depth_first_ready(const Qwen4Config& cfg) const {
        if (!cold_moe_active || cold_no_depth_first || cold_io_queue == nil || df2_loaded || loop_host.active()) return false;
        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
        const uint32_t inter = static_cast<uint32_t>(cfg.moe_intermediate_size);
        const int E = cfg.num_experts;
        if (E <= 0 || E > 256 || cold_pool_slots < E) return false;
        if ((D % 1024u) != 0u || (inter % 512u) != 0u) return false;
        return true;
    }

    void encode_full_attn_kv_nvme(__strong id<MTLCommandBuffer>& cb,
                                  __strong id<MTLComputeCommandEncoder>& enc,
                                  const Qwen4Config& cfg,
                                  const MetalQ4LayerWeights& lw,
                                  MetalQ4SlotState& sl,
                                  id<MTLBuffer> cur_qproj,
                                  id<MTLBuffer> cur_k, size_t cur_k_off,
                                  id<MTLBuffer> cur_v, size_t cur_v_off,
                                  id<MTLBuffer> cur_idx, size_t cur_idx_off,
                                  uint32_t T,
                                  uint32_t start_pos,
                                  bool save_verify_snaps)
    {
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t kv_dim = Hkv * HD;
        const uint32_t idx_heads = (uint32_t)cfg.indexer_n_heads;
        const uint32_t idx_dim = (uint32_t)cfg.indexer_head_dim;
        const uint32_t compress_ratio = (uint32_t)cfg.indexer_compress_ratio;
        const uint32_t budget = (uint32_t)cfg.indexer_budget;
        const uint32_t group_budget = budget / compress_ratio;

        {
            Q4AttnQkPrepParams p{T, start_pos, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps};
            [enc setComputePipelineState:pso_attn_qk_prep_staged];
            [enc setBuffer:cur_qproj offset:0 atIndex:0];
            [enc setBuffer:cur_k offset:cur_k_off atIndex:1];
            [enc setBuffer:cur_v offset:cur_v_off atIndex:2];
            [enc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
            [enc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
            [enc setBuffer:b_attn_q offset:0 atIndex:5];
            [enc setBuffer:b_attn_gate offset:0 atIndex:6];
            [enc setBuffer:b_kv_stage_k offset:0 atIndex:7];
            [enc setBuffer:b_kv_stage_v offset:0 atIndex:8];
            [enc setBytes:&p length:sizeof(p) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(T, Hq + Hkv, 1)
                threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
        }

        const uint32_t max_pos = start_pos + T - 1u;
        const bool use_sparse = (max_pos + 1u) > budget;

        {
            Q4QsaPrepParams p{T, start_pos, idx_heads, idx_dim, (uint32_t)cfg.rotary_dim,
                              compress_ratio, cfg.rope_theta, cfg.rms_norm_eps};
            if (use_sparse) {
                [enc setComputePipelineState:pso_qsa_q_prep];
                [enc setBuffer:cur_idx offset:cur_idx_off atIndex:0];
                [enc setBuffer:lw.idx_q_norm offset:0 atIndex:1];
                [enc setBuffer:b_idx_q offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, idx_heads, 1)
                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
            }
            if (save_verify_snaps && (size_t)lw.full_idx < sl.verify_qsa_tail_snaps.size()) {
                [enc setComputePipelineState:pso_qsa_k_compress_snaps];
                [enc setBuffer:cur_idx offset:cur_idx_off atIndex:0];
                [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                [enc setBuffer:sl.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                [enc setBuffer:sl.verify_qsa_tail_snaps[lw.full_idx] offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
            } else if (T >= compress_ratio && (start_pos % compress_ratio) == 0u && pso_qsa_k_compress_parallel != nil) {
                uint32_t n_complete = T / compress_ratio;
                [enc setComputePipelineState:pso_qsa_k_compress_parallel];
                [enc setBuffer:cur_idx offset:cur_idx_off atIndex:0];
                [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                [enc setBuffer:sl.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_complete + 1u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_qsa_k_compress];
                [enc setBuffer:cur_idx offset:cur_idx_off atIndex:0];
                [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                [enc setBuffer:sl.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
            }
        }

        if (use_sparse) {
            uint32_t cur_max_groups = (max_pos + 1u) / compress_ratio;
            {
                Q4QsaScoreParams p{T, start_pos, cur_max_groups, idx_heads, idx_dim, compress_ratio};
                [enc setComputePipelineState:pso_qsa_score_groups];
                [enc setBuffer:b_idx_q offset:0 atIndex:0];
                [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:1];
                [enc setBuffer:b_qsa_scores offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((cur_max_groups + 127u) / 128u, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
                Q4QsaTopkParams p{T, start_pos, cur_max_groups, compress_ratio, group_budget};
                [enc setComputePipelineState:pso_qsa_topk_groups];
                [enc setBuffer:b_qsa_scores offset:0 atIndex:0];
                [enc setBuffer:b_qsa_sel offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        commit_and_wait(cb);

        const size_t tok_bytes = (size_t)kv_dim * sizeof(uint16_t);
        const size_t grp_bytes = (size_t)compress_ratio * tok_bytes;
        const int fd_k = sl.kv_nvme_fd_k[lw.full_idx];
        const int fd_v = sl.kv_nvme_fd_v[lw.full_idx];
        pwrite_exact_fd(fd_k, b_kv_stage_k.contents, (size_t)T * tok_bytes, static_cast<off_t>((size_t)start_pos * tok_bytes));
        pwrite_exact_fd(fd_v, b_kv_stage_v.contents, (size_t)T * tok_bytes, static_cast<off_t>((size_t)start_pos * tok_bytes));

        if (!use_sparse) {
            uint32_t need_groups = (max_pos + compress_ratio) / compress_ratio;
            ensure_kv_gather_bufs(need_groups, compress_ratio, kv_dim);
            size_t read_bytes = (size_t)(max_pos + 1u) * tok_bytes;
            pread_exact_fd(fd_k, b_kv_gather_k.contents, read_bytes, 0);
            pread_exact_fd(fd_v, b_kv_gather_v.contents, read_bytes, 0);

            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
            if (HD == 256u && compress_ratio == 4u && Hq == Hkv * 8u) {
                if (T <= 8u && (start_pos + T) >= 128u) {
                    uint32_t split_k = (T == 1u) ? 16u : 8u;
                    Q4SparseAttnSplitKParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, 0u, split_k};
                    [enc setComputePipelineState:pso_sparse_attn_splitk];
                    [enc setBuffer:b_attn_q offset:0 atIndex:0];
                    [enc setBuffer:b_kv_gather_k offset:0 atIndex:1];
                    [enc setBuffer:b_kv_gather_v offset:0 atIndex:2];
                    [enc setBuffer:b_qsa_sel offset:0 atIndex:3];
                    [enc setBuffer:b_attn_part_o offset:0 atIndex:4];
                    [enc setBuffer:b_attn_part_ml offset:0 atIndex:5];
                    [enc setBytes:&p length:sizeof(p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(T, Hkv, split_k)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_sparse_attn_splitk_reduce];
                    [enc setBuffer:b_attn_part_o offset:0 atIndex:0];
                    [enc setBuffer:b_attn_part_ml offset:0 atIndex:1];
                    [enc setBuffer:b_attn_gate offset:0 atIndex:2];
                    [enc setBuffer:b_attn_out offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, Hq, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (!disable_tiled_qsa && T >= 32u && pso_flash_attn_dense_mpp != nil) {
                    Q4SparseAttnParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, 0u};
                    [enc setComputePipelineState:pso_flash_attn_dense_mpp];
                    [enc setBuffer:b_attn_q offset:0 atIndex:0];
                    [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                    [enc setBuffer:b_kv_gather_k offset:0 atIndex:2];
                    [enc setBuffer:b_kv_gather_v offset:0 atIndex:3];
                    [enc setBuffer:b_attn_out offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((T + 31u) / 32u, Hq, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    Q4SparseAttnParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, 0u};
                    [enc setComputePipelineState:pso_sparse_attn_prefill_gqa8];
                    [enc setBuffer:b_attn_q offset:0 atIndex:0];
                    [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                    [enc setBuffer:b_kv_gather_k offset:0 atIndex:2];
                    [enc setBuffer:b_kv_gather_v offset:0 atIndex:3];
                    [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                    [enc setBuffer:b_attn_out offset:0 atIndex:5];
                    [enc setBytes:&p length:sizeof(p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(T, Hkv, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                Q4SparseAttnParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, 0u};
                [enc setComputePipelineState:pso_sparse_attn];
                [enc setBuffer:b_attn_q offset:0 atIndex:0];
                [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                [enc setBuffer:b_kv_gather_k offset:0 atIndex:2];
                [enc setBuffer:b_kv_gather_v offset:0 atIndex:3];
                [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                [enc setBuffer:b_attn_out offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T, Hq, 1)
                    threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
            }
            return;
        }

        const int32_t* sel_in = static_cast<const int32_t*>(b_qsa_sel.contents);
        int32_t* sel_out = static_cast<int32_t*>(b_qsa_sel_local.contents);
        uint32_t* tail_out = static_cast<uint32_t*>(b_qsa_tail_loc.contents);
        const uint32_t num_group_slots = (max_pos + 1u) / compress_ratio + 1u;
        if (kv_g2loc_scratch.size() < num_group_slots) {
            kv_g2loc_scratch.assign(num_group_slots, -1);
        }
        kv_uniq_scratch.clear();
        auto mark_group = [&](int32_t g) {
            if (g >= 0 && static_cast<uint32_t>(g) < num_group_slots) {
                if (kv_g2loc_scratch[static_cast<size_t>(g)] == -1) {
                    kv_g2loc_scratch[static_cast<size_t>(g)] = 0;
                    kv_uniq_scratch.push_back(g);
                }
            }
        };
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t pos = start_pos + t;
            const int32_t* row_in = sel_in + (size_t)t * (size_t)group_budget;
            for (uint32_t gi = 0u; gi < group_budget; ++gi) {
                mark_group(row_in[gi]);
            }
            uint32_t cg = (pos + 1u) / compress_ratio;
            uint32_t tail_cnt = (pos + 1u) - cg * compress_ratio;
            if (tail_cnt > 0u) {
                mark_group(static_cast<int32_t>(cg));
            }
        }
        std::sort(kv_uniq_scratch.begin(), kv_uniq_scratch.end());
        const uint32_t n_uniq = static_cast<uint32_t>(kv_uniq_scratch.size());
        for (uint32_t i = 0u; i < n_uniq; ++i) {
            kv_g2loc_scratch[static_cast<size_t>(kv_uniq_scratch[i])] = static_cast<int32_t>(i);
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t pos = start_pos + t;
            const int32_t* row_in = sel_in + (size_t)t * (size_t)group_budget;
            int32_t* row_out = sel_out + (size_t)t * (size_t)group_budget;
            for (uint32_t gi = 0u; gi < group_budget; ++gi) {
                int32_t g = row_in[gi];
                row_out[gi] = (g >= 0 && static_cast<uint32_t>(g) < num_group_slots)
                    ? kv_g2loc_scratch[static_cast<size_t>(g)] : -1;
            }
            uint32_t cg = (pos + 1u) / compress_ratio;
            uint32_t tail_cnt = (pos + 1u) - cg * compress_ratio;
            tail_out[t] = (tail_cnt > 0u) ? static_cast<uint32_t>(kv_g2loc_scratch[static_cast<size_t>(cg)]) : 0u;
        }
        for (uint32_t i = 0u; i < n_uniq; ++i) {
            kv_g2loc_scratch[static_cast<size_t>(kv_uniq_scratch[i])] = -1;
        }

        ensure_kv_gather_bufs(std::max(1u, n_uniq), compress_ratio, kv_dim);
        uint8_t* kg_ptr = static_cast<uint8_t*>(b_kv_gather_k.contents);
        uint8_t* vg_ptr = static_cast<uint8_t*>(b_kv_gather_v.contents);
        const size_t total_toks = (size_t)max_pos + 1u;

        struct KvReadRun {
            uint32_t dst_idx;
            uint32_t first_grp;
            uint32_t count;
        };
        std::vector<KvReadRun> runs;
        runs.reserve(std::min<size_t>(n_uniq, 1024u));
        constexpr uint32_t kMaxRunGroups = 128u;
        for (uint32_t i = 0u; i < n_uniq; ) {
            uint32_t g0 = static_cast<uint32_t>(kv_uniq_scratch[i]);
            uint32_t cnt = 1u;
            while (i + cnt < n_uniq &&
                   cnt < kMaxRunGroups &&
                   static_cast<uint32_t>(kv_uniq_scratch[i + cnt]) == g0 + cnt) {
                ++cnt;
            }
            runs.push_back({i, g0, cnt});
            i += cnt;
        }

        auto read_run = [&](const KvReadRun& run) {
            size_t tok0 = static_cast<size_t>(run.first_grp) * (size_t)compress_ratio;
            size_t max_toks = static_cast<size_t>(run.count) * (size_t)compress_ratio;
            size_t avail_toks = (tok0 < total_toks) ? std::min<size_t>(max_toks, total_toks - tok0) : 0u;
            size_t rb = avail_toks * tok_bytes;
            size_t dst_off = static_cast<size_t>(run.dst_idx) * grp_bytes;
            size_t dst_bytes = static_cast<size_t>(run.count) * grp_bytes;
            off_t foff = static_cast<off_t>(tok0 * tok_bytes);
            if (rb > 0u) {
                pread_exact_fd(fd_k, kg_ptr + dst_off, rb, foff);
                pread_exact_fd(fd_v, vg_ptr + dst_off, rb, foff);
            }
            if (rb < dst_bytes) {
                memset(kg_ptr + dst_off + rb, 0, dst_bytes - rb);
                memset(vg_ptr + dst_off + rb, 0, dst_bytes - rb);
            }
        };

        const size_t n_runs = runs.size();
        if (n_runs == 1u) {
            read_run(runs[0]);
        } else if (n_runs > 1u) {
            const KvReadRun* r_ptr = runs.data();
            std::mutex err_mu;
            std::exception_ptr io_err = nullptr;
            std::mutex* err_mu_ptr = &err_mu;
            std::exception_ptr* io_err_ptr = &io_err;
            const size_t n_workers = std::min<size_t>(8u, n_runs);
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(n_workers, q, ^(size_t wi) {
                try {
                    size_t i0 = (wi * n_runs) / n_workers;
                    size_t i1 = ((wi + 1u) * n_runs) / n_workers;
                    for (size_t i = i0; i < i1; ++i) {
                        read_run(r_ptr[i]);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(*err_mu_ptr);
                    if (!*io_err_ptr) *io_err_ptr = std::current_exception();
                }
            });
            if (io_err) std::rethrow_exception(io_err);
        }

        cb = [queue commandBuffer];
        enc = [cb computeCommandEncoder];
        Q4SparseAttnParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, 1u};
        [enc setComputePipelineState:pso_sparse_attn_gathered_gqa8];
        [enc setBuffer:b_attn_q offset:0 atIndex:0];
        [enc setBuffer:b_attn_gate offset:0 atIndex:1];
        [enc setBuffer:b_kv_gather_k offset:0 atIndex:2];
        [enc setBuffer:b_kv_gather_v offset:0 atIndex:3];
        [enc setBuffer:b_qsa_sel_local offset:0 atIndex:4];
        [enc setBuffer:b_qsa_tail_loc offset:0 atIndex:5];
        [enc setBuffer:b_attn_out offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(T, Hkv, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_deltanet_step(id<MTLComputeCommandEncoder> enc,
                              const MetalQ4LayerWeights& lw,
                              id<MTLBuffer> cur_a, id<MTLBuffer> cur_b, size_t cur_b_off,
                              id<MTLBuffer> ssm_state,
                              uint32_t T, uint32_t lin_kh, uint32_t lin_vh, uint32_t lin_vdim,
                              uint32_t lin_conv_dim, uint32_t val_dim,
                              bool save_verify_snaps, id<MTLBuffer> verify_snaps,
                              uint32_t tok_off = 0u) const
    {
        const size_t qkv_base = (size_t)tok_off * (size_t)lin_conv_dim * sizeof(uint16_t);
        const size_t ab_base  = (size_t)tok_off * (size_t)lin_vh * sizeof(uint16_t);
        const size_t out_base = (size_t)tok_off * (size_t)val_dim * sizeof(uint16_t);
        const uint32_t nc = T / 64u;
        const bool have_mpp_dn = (pso_deltanet_chunk_ak_mq_mpp != nil && pso_deltanet_chunk_wu_mpp != nil &&
                                  pso_deltanet_chunk_recurrence_mpp != nil && pso_deltanet_chunk_out_mpp != nil);
        const bool use_chunk = (!save_verify_snaps && !disable_chunk_dn && have_mpp_dn &&
                                nc >= 1u && nc <= dn_max_chunks && lin_vdim == 128u &&
                                b_dn_Q != nil && pso_deltanet_chunk_prep != nil);
        if (use_chunk) {
            const uint32_t T_chunks = nc * 64u;
            Q4DeltaChunkParams cp{T_chunks, nc, lin_kh, lin_vh};

            [enc setComputePipelineState:pso_deltanet_chunk_prep];
            [enc setBuffer:b_lin_qkv_conv offset:qkv_base atIndex:0];
            [enc setBuffer:cur_a offset:ab_base atIndex:1];
            [enc setBuffer:cur_b offset:cur_b_off + ab_base atIndex:2];
            [enc setBuffer:lw.lin_A_log offset:0 atIndex:3];
            [enc setBuffer:lw.lin_dt_bias offset:0 atIndex:4];
            [enc setBuffer:b_dn_Q offset:0 atIndex:5];
            [enc setBuffer:b_dn_K offset:0 atIndex:6];
            [enc setBuffer:b_dn_Qs offset:0 atIndex:7];
            [enc setBuffer:b_dn_Ks offset:0 atIndex:8];
            [enc setBuffer:b_dn_Kbg offset:0 atIndex:9];
            [enc setBuffer:b_dn_Vb offset:0 atIndex:10];
            [enc setBuffer:b_dn_G offset:0 atIndex:11];
            [enc setBuffer:b_dn_Glast offset:0 atIndex:12];
            [enc setBuffer:b_dn_beta offset:0 atIndex:13];
            [enc setBytes:&cp length:sizeof(cp) atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_deltanet_chunk_ak_mq_mpp];
            [enc setBuffer:b_dn_Q offset:0 atIndex:0];
            [enc setBuffer:b_dn_K offset:0 atIndex:1];
            [enc setBuffer:b_dn_A offset:0 atIndex:2];
            [enc setBuffer:b_dn_M offset:0 atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 2)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_deltanet_chunk_wy_solve];
            [enc setBuffer:b_dn_A offset:0 atIndex:0];
            [enc setBuffer:b_dn_M offset:0 atIndex:1];
            [enc setBuffer:b_dn_Twy offset:0 atIndex:2];
            [enc setBuffer:b_dn_M_bf16 offset:0 atIndex:3];
            [enc setBuffer:b_dn_G offset:0 atIndex:4];
            [enc setBuffer:b_dn_beta offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso_deltanet_chunk_wu_mpp];
            [enc setBuffer:b_dn_Twy offset:0 atIndex:0];
            [enc setBuffer:b_dn_Kbg offset:0 atIndex:1];
            [enc setBuffer:b_dn_Vb offset:0 atIndex:2];
            [enc setBuffer:b_dn_Q offset:0 atIndex:3];
            [enc setBuffer:b_dn_K offset:0 atIndex:4];
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 2)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_deltanet_chunk_recurrence_mpp];
            [enc setBuffer:b_dn_Q offset:0 atIndex:0];
            [enc setBuffer:b_dn_K offset:0 atIndex:1];
            [enc setBuffer:b_dn_Qs offset:0 atIndex:2];
            [enc setBuffer:b_dn_Ks offset:0 atIndex:3];
            [enc setBuffer:b_dn_Glast offset:0 atIndex:4];
            [enc setBuffer:ssm_state offset:0 atIndex:5];
            [enc setBuffer:b_dn_Vb offset:0 atIndex:6];
            [enc setBytes:&cp length:sizeof(cp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(lin_vh, 2, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_deltanet_chunk_out_mpp];
            [enc setBuffer:b_dn_Vb offset:0 atIndex:0];
            [enc setBuffer:b_dn_M_bf16 offset:0 atIndex:1];
            [enc setBuffer:b_dn_K offset:0 atIndex:2];
            [enc setBuffer:b_lin_out offset:out_base atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            const uint32_t rem = T - T_chunks;
            if (rem > 0u) {
                Q4DeltaRuleParams dp{rem, lin_kh, lin_vh, lin_vdim};
                [enc setComputePipelineState:pso_gated_delta_rule];
                [enc setBuffer:b_lin_qkv_conv offset:qkv_base + (size_t)T_chunks * lin_conv_dim * sizeof(uint16_t) atIndex:0];
                [enc setBuffer:cur_a offset:ab_base + (size_t)T_chunks * lin_vh * sizeof(uint16_t) atIndex:1];
                [enc setBuffer:cur_b offset:cur_b_off + ab_base + (size_t)T_chunks * lin_vh * sizeof(uint16_t) atIndex:2];
                [enc setBuffer:lw.lin_A_log offset:0 atIndex:3];
                [enc setBuffer:lw.lin_dt_bias offset:0 atIndex:4];
                [enc setBuffer:ssm_state offset:0 atIndex:5];
                [enc setBuffer:b_lin_out offset:out_base + (size_t)T_chunks * val_dim * sizeof(uint16_t) atIndex:6];
                [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }

        Q4DeltaRuleParams p{T, lin_kh, lin_vh, lin_vdim};
        if (save_verify_snaps && verify_snaps != nil) {
            [enc setComputePipelineState:pso_gated_delta_rule_snaps];
            [enc setBuffer:b_lin_qkv_conv offset:qkv_base atIndex:0];
            [enc setBuffer:cur_a offset:ab_base atIndex:1];
            [enc setBuffer:cur_b offset:cur_b_off + ab_base atIndex:2];
            [enc setBuffer:lw.lin_A_log offset:0 atIndex:3];
            [enc setBuffer:lw.lin_dt_bias offset:0 atIndex:4];
            [enc setBuffer:ssm_state offset:0 atIndex:5];
            [enc setBuffer:b_lin_out offset:out_base atIndex:6];
            [enc setBuffer:verify_snaps offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:8];
        } else {
            [enc setComputePipelineState:pso_gated_delta_rule];
            [enc setBuffer:b_lin_qkv_conv offset:qkv_base atIndex:0];
            [enc setBuffer:cur_a offset:ab_base atIndex:1];
            [enc setBuffer:cur_b offset:cur_b_off + ab_base atIndex:2];
            [enc setBuffer:lw.lin_A_log offset:0 atIndex:3];
            [enc setBuffer:lw.lin_dt_bias offset:0 atIndex:4];
            [enc setBuffer:ssm_state offset:0 atIndex:5];
            [enc setBuffer:b_lin_out offset:out_base atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_copy_bf16(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> src, size_t src_off,
                          id<MTLBuffer> dst, size_t dst_off,
                          uint32_t n_elems) const {
        if (n_elems == 0u) return;
        [enc setComputePipelineState:pso_bf16_copy];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_elems + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }


    void encode_copy_u32(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> src, size_t src_off,
                         id<MTLBuffer> dst, size_t dst_off,
                         uint32_t n_elems) const {
        if (n_elems == 0u) return;
        [enc setComputePipelineState:pso_u32_copy];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_elems + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    template <typename TVal>
    id<MTLBuffer> upload_vec_buf(const std::vector<TVal>& v) {
        size_t bytes = v.size() * sizeof(TVal);
        id<MTLBuffer> b = alloc_buf(bytes);
        if (bytes > 0) std::memcpy(b.contents, v.data(), bytes);
        return b;
    }

    void init_loop_sidecar(const Qwen4Config& cfg, const std::string& path,
                           const std::string& mode_str, int max_T, int n_slots) {
        loop_host.load(path, mode_str, cfg.hc_count, cfg.hidden_size, cfg.num_hidden_layers);
        loop_stats.reset();
        if (!loop_host.loaded) return;
        fprintf(stderr, "[warpgrid-qwen4-metal] Loaded loop sidecar (%s) | mode=%s T=%d adaptive=%d core=L%d..%d tau=(%.6f, %.6f)\n",
                loop_host.ckpt_path.c_str(), qwen4_loop_mode_str(loop_host.mode),
                loop_host.effective_passes, loop_host.adaptive ? 1 : 0,
                loop_host.cfg.core_start, loop_host.cfg.core_end - 1,
                loop_host.cfg.tau_p1, loop_host.cfg.tau_p2);
        if (!loop_host.active()) return;
        if (kv_nvme_active) {
            throw std::runtime_error("Adaptive-Loop sidecar (--loop-sidecar) is not supported with KV NVMe offload");
        }

        b_loop_entry_norm_s_w = upload_vec_buf(loop_host.entry_norm_s_w);
        b_loop_entry_norm_a_w = upload_vec_buf(loop_host.entry_norm_a_w);
        b_loop_entry_a = upload_vec_buf(loop_host.entry_a_bf16);
        b_loop_entry_b = upload_vec_buf(loop_host.entry_b_bf16);

        const int n_extra = (int)loop_host.entry_gs_tanh.size();
        b_loop_entry_gs_tanh.resize(n_extra);
        b_loop_entry_gm_eff.resize(n_extra);
        for (int p = 0; p < n_extra; ++p) {
            b_loop_entry_gs_tanh[p] = upload_vec_buf(loop_host.entry_gs_tanh[p]);
            b_loop_entry_gm_eff[p] = upload_vec_buf(loop_host.entry_gm_eff[p]);
        }

        const size_t M = loop_host.cfg.mixer_layers.size();
        b_loop_mixer_norm_w.resize(M);
        b_loop_mixer_a.resize(M);
        b_loop_mixer_b.resize(M);
        for (size_t m = 0; m < M; ++m) {
            b_loop_mixer_norm_w[m] = upload_vec_buf(loop_host.mixer_norm_w[m]);
            b_loop_mixer_a[m] = upload_vec_buf(loop_host.mixer_a_bf16[m]);
            b_loop_mixer_b[m] = upload_vec_buf(loop_host.mixer_b_bf16[m]);
        }
        b_loop_mixer_g_eff.assign(n_extra, std::vector<id<MTLBuffer>>(M, nil));
        b_loop_mixer_dk_eff.assign(n_extra, std::vector<id<MTLBuffer>>(M, nil));
        for (int p = 0; p < n_extra; ++p) {
            for (size_t m = 0; m < M; ++m) {
                b_loop_mixer_g_eff[p][m] = upload_vec_buf(loop_host.mixer_g_eff[p][m]);
                b_loop_mixer_dk_eff[p][m] = upload_vec_buf(loop_host.mixer_dk_eff[p][m]);
            }
        }

        const size_t SD = (size_t)loop_host.cfg.stream_dim();
        const size_t max_R = (size_t)std::max(loop_host.cfg.entry_rank, loop_host.cfg.mixer_rank);
        const size_t mT = (size_t)std::max(1, max_T);
        b_loop_anchor    = alloc_buf(mT * SD * sizeof(uint16_t));
        b_loop_s_prev    = alloc_buf(mT * SD * sizeof(uint16_t));
        b_loop_out_adapt = alloc_buf(mT * SD * sizeof(uint16_t));
        b_loop_cat       = alloc_buf(mT * 2 * SD * sizeof(float));
        b_loop_s_hat     = alloc_buf(mT * SD * sizeof(float));
        b_loop_mid       = alloc_buf(mT * max_R * sizeof(float));
        b_loop_delta     = alloc_buf(mT * SD * sizeof(float));
        b_loop_af_rms    = alloc_buf(mT * (size_t)cfg.hc_count * sizeof(float));
        b_loop_syndrome  = alloc_buf(mT * sizeof(float));
        b_loop_mask1     = alloc_buf(mT);
        b_loop_mask2     = alloc_buf(mT);

        loop_core_lin_ids.clear();
        loop_core_full_ids.clear();
        for (int l = loop_host.cfg.core_start; l < loop_host.cfg.core_end; ++l) {
            if (layers[l].is_linear) loop_core_lin_ids.push_back(layers[l].linear_idx);
            else loop_core_full_ids.push_back(layers[l].full_idx);
        }

        const size_t lin_conv_dim = (size_t)cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
                                    (size_t)cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        const size_t conv_bytes = (size_t)(cfg.linear_conv_kernel_dim - 1) * lin_conv_dim * sizeof(uint16_t);
        const size_t ssm_bytes  = (size_t)cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * sizeof(float);
        const size_t tail_bytes = (size_t)cfg.indexer_compress_ratio * cfg.indexer_head_dim * sizeof(uint16_t);
        const size_t kv_dim     = (size_t)cfg.num_key_value_heads * cfg.head_dim;

        loop_pre_snaps.resize(n_slots);
        loop_p1_snaps.resize(n_slots);
        for (int s = 0; s < n_slots; ++s) {
            loop_pre_snaps[s].lin_conv.resize(loop_core_lin_ids.size());
            loop_pre_snaps[s].lin_ssm.resize(loop_core_lin_ids.size());
            loop_pre_snaps[s].qsa_tail.resize(loop_core_full_ids.size());
            loop_p1_snaps[s].lin_conv.resize(loop_core_lin_ids.size());
            loop_p1_snaps[s].lin_ssm.resize(loop_core_lin_ids.size());
            loop_p1_snaps[s].qsa_tail.resize(loop_core_full_ids.size());
            for (size_t i = 0; i < loop_core_lin_ids.size(); ++i) {
                loop_pre_snaps[s].lin_conv[i] = alloc_buf(conv_bytes);
                loop_pre_snaps[s].lin_ssm[i]  = alloc_buf(ssm_bytes);
                loop_p1_snaps[s].lin_conv[i]  = alloc_buf(conv_bytes);
                loop_p1_snaps[s].lin_ssm[i]   = alloc_buf(ssm_bytes);
            }
            for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
                loop_pre_snaps[s].qsa_tail[i] = alloc_buf(tail_bytes);
                loop_p1_snaps[s].qsa_tail[i]  = alloc_buf(tail_bytes);
            }
        }
        loop_p1_k.resize(loop_core_full_ids.size());
        loop_p1_v.resize(loop_core_full_ids.size());
        loop_p1_idx_comp_k.resize(loop_core_full_ids.size());
        for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
            loop_p1_k[i] = alloc_buf(mT * kv_dim * sizeof(uint16_t));
            loop_p1_v[i] = alloc_buf(mT * kv_dim * sizeof(uint16_t));
            loop_p1_idx_comp_k[i] = alloc_buf((mT + (size_t)n_slots) * (size_t)cfg.indexer_head_dim * sizeof(uint16_t));
        }
    }

    void encode_loop_entry(id<MTLComputeCommandEncoder> enc, uint32_t T, int p_idx,
                           id<MTLBuffer> b_anchor, id<MTLBuffer> b_s_prev, id<MTLBuffer> b_out) {
        const uint32_t hc = (uint32_t)loop_host.cfg.hc_count;
        const uint32_t H = (uint32_t)loop_host.cfg.hidden_size;
        const uint32_t SD = hc * H;
        const uint32_t R = (uint32_t)loop_host.cfg.entry_rank;
        const uint32_t t_blocks = (T + 7u) / 8u;
        {
            Q4LoopEntryPrepParams p{T, hc, H, loop_host.cfg.rms_eps,
                                    loop_host.cfg.s_hat_mode == "mul_ref_rms" ? 1u : 0u};
            [enc setComputePipelineState:pso_loop_entry_prep];
            [enc setBuffer:b_anchor offset:0 atIndex:0];
            [enc setBuffer:b_s_prev offset:0 atIndex:1];
            [enc setBuffer:b_loop_entry_norm_s_w offset:0 atIndex:2];
            [enc setBuffer:b_loop_entry_norm_a_w offset:0 atIndex:3];
            [enc setBuffer:b_loop_cat offset:0 atIndex:4];
            [enc setBuffer:b_loop_s_hat offset:0 atIndex:5];
            [enc setBuffer:b_loop_af_rms offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, hc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            Q4LoopProjParams p{T, R, 2u * SD};
            [enc setComputePipelineState:pso_loop_proj];
            [enc setBuffer:b_loop_cat offset:0 atIndex:0];
            [enc setBuffer:b_loop_entry_a offset:0 atIndex:1];
            [enc setBuffer:b_loop_mid offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(R, t_blocks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        {
            Q4LoopProjParams p{T, SD, R};
            [enc setComputePipelineState:pso_loop_proj];
            [enc setBuffer:b_loop_mid offset:0 atIndex:0];
            [enc setBuffer:b_loop_entry_b offset:0 atIndex:1];
            [enc setBuffer:b_loop_delta offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(SD, t_blocks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        {
            Q4LoopCombineParams p{T, hc, H, loop_host.cfg.rms_eps, loop_host.cfg.delta_rms_match ? 1u : 0u};
            [enc setComputePipelineState:pso_loop_entry_combine];
            [enc setBuffer:b_anchor offset:0 atIndex:0];
            [enc setBuffer:b_loop_s_hat offset:0 atIndex:1];
            [enc setBuffer:b_loop_delta offset:0 atIndex:2];
            [enc setBuffer:b_loop_af_rms offset:0 atIndex:3];
            [enc setBuffer:b_loop_entry_gs_tanh[p_idx] offset:0 atIndex:4];
            [enc setBuffer:b_loop_entry_gm_eff[p_idx] offset:0 atIndex:5];
            [enc setBuffer:b_out offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, hc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_loop_mixer(id<MTLComputeCommandEncoder> enc, uint32_t T, int p_idx, int m_idx,
                           id<MTLBuffer> b_x, id<MTLBuffer> b_m_prev) {
        const uint32_t hc = (uint32_t)loop_host.cfg.hc_count;
        const uint32_t H = (uint32_t)loop_host.cfg.hidden_size;
        const uint32_t SD = hc * H;
        const uint32_t R = (uint32_t)loop_host.cfg.mixer_rank;
        const uint32_t t_blocks = (T + 7u) / 8u;
        {
            Q4LoopCombineParams p{T, hc, H, loop_host.cfg.rms_eps, 0u};
            [enc setComputePipelineState:pso_loop_mixer_norm];
            [enc setBuffer:b_m_prev offset:0 atIndex:0];
            [enc setBuffer:b_loop_mixer_norm_w[m_idx] offset:0 atIndex:1];
            [enc setBuffer:b_loop_s_hat offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, hc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            Q4LoopProjParams p{T, R, SD};
            [enc setComputePipelineState:pso_loop_proj];
            [enc setBuffer:b_loop_s_hat offset:0 atIndex:0];
            [enc setBuffer:b_loop_mixer_a[m_idx] offset:0 atIndex:1];
            [enc setBuffer:b_loop_mid offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(R, t_blocks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        {
            Q4LoopProjParams p{T, SD, R};
            [enc setComputePipelineState:pso_loop_proj];
            [enc setBuffer:b_loop_mid offset:0 atIndex:0];
            [enc setBuffer:b_loop_mixer_b[m_idx] offset:0 atIndex:1];
            [enc setBuffer:b_loop_delta offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(SD, t_blocks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        {
            Q4LoopCombineParams p{T, hc, H, loop_host.cfg.rms_eps, loop_host.cfg.delta_rms_match ? 1u : 0u};
            [enc setComputePipelineState:pso_loop_mixer_combine];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_loop_delta offset:0 atIndex:1];
            [enc setBuffer:b_loop_mixer_g_eff[p_idx][m_idx] offset:0 atIndex:2];
            [enc setBuffer:b_loop_mixer_dk_eff[p_idx][m_idx] offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, hc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_loop_syndrome(id<MTLComputeCommandEncoder> enc, uint32_t T,
                              id<MTLBuffer> b_h, id<MTLBuffer> b_syn) {
        Q4LoopSyndromeParams p{T, (uint32_t)loop_host.cfg.hc_count, (uint32_t)loop_host.cfg.hidden_size};
        [enc setComputePipelineState:pso_loop_hc_syndrome];
        [enc setBuffer:b_h offset:0 atIndex:0];
        [enc setBuffer:b_syn offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    struct LoopSegDesc {
        int slot_id;
        uint32_t start_pos;
        uint32_t tok_off;
        uint32_t len;
    };

    void encode_loop_cache_xfer(__strong id<MTLCommandBuffer>& cb,
                                __strong id<MTLComputeCommandEncoder>& enc,
                                const Qwen4Config& cfg,
                                bool is_restore,
                                bool use_p1_snap,
                                bool include_kv,
                                const std::vector<LoopSegDesc>& segs) {
        [enc endEncoding];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        auto& snap_vec = use_p1_snap ? loop_p1_snaps : loop_pre_snaps;
        const size_t kv_row_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * sizeof(uint16_t);
        const size_t idx_row_bytes = (size_t)cfg.indexer_head_dim * sizeof(uint16_t);
        const uint32_t cr = (uint32_t)cfg.indexer_compress_ratio;

        for (const auto& sg : segs) {
            auto& sl = slots[sg.slot_id];
            auto& sn = snap_vec[sg.slot_id];
            for (size_t i = 0; i < loop_core_lin_ids.size(); ++i) {
                int li = loop_core_lin_ids[i];
                if (!is_restore) {
                    [blit copyFromBuffer:sl.lin_conv_state[li] sourceOffset:0
                                toBuffer:sn.lin_conv[i] destinationOffset:0 size:sn.lin_conv[i].length];
                    [blit copyFromBuffer:sl.lin_ssm_state[li] sourceOffset:0
                                toBuffer:sn.lin_ssm[i] destinationOffset:0 size:sn.lin_ssm[i].length];
                } else {
                    [blit copyFromBuffer:sn.lin_conv[i] sourceOffset:0
                                toBuffer:sl.lin_conv_state[li] destinationOffset:0 size:sn.lin_conv[i].length];
                    [blit copyFromBuffer:sn.lin_ssm[i] sourceOffset:0
                                toBuffer:sl.lin_ssm_state[li] destinationOffset:0 size:sn.lin_ssm[i].length];
                }
            }
            for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
                int fi = loop_core_full_ids[i];
                if (!is_restore) {
                    [blit copyFromBuffer:sl.idx_k_tail[fi] sourceOffset:0
                                toBuffer:sn.qsa_tail[i] destinationOffset:0 size:sn.qsa_tail[i].length];
                } else {
                    [blit copyFromBuffer:sn.qsa_tail[i] sourceOffset:0
                                toBuffer:sl.idx_k_tail[fi] destinationOffset:0 size:sn.qsa_tail[i].length];
                }
            }
        }

        if (include_kv && !kv_nvme_active) {
            for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
                int fi = loop_core_full_ids[i];
                size_t comp_off_rows = 0;
                for (const auto& sg : segs) {
                    if (sg.len == 0u) continue;
                    auto& sl = slots[sg.slot_id];
                    size_t cache_off = (size_t)sg.start_pos * kv_row_bytes;
                    size_t snap_off  = (size_t)sg.tok_off * kv_row_bytes;
                    size_t kv_bytes  = (size_t)sg.len * kv_row_bytes;
                    uint32_t g0 = sg.start_pos / cr;
                    uint32_t g1 = (sg.start_pos + sg.len - 1u) / cr;
                    size_t comp_rows = (size_t)(g1 - g0 + 1u);
                    if (!is_restore) {
                        [blit copyFromBuffer:sl.k_cache[fi] sourceOffset:cache_off
                                    toBuffer:loop_p1_k[i] destinationOffset:snap_off size:kv_bytes];
                        [blit copyFromBuffer:sl.v_cache[fi] sourceOffset:cache_off
                                    toBuffer:loop_p1_v[i] destinationOffset:snap_off size:kv_bytes];
                        [blit copyFromBuffer:sl.idx_comp_k[fi] sourceOffset:(size_t)g0 * idx_row_bytes
                                    toBuffer:loop_p1_idx_comp_k[i] destinationOffset:comp_off_rows * idx_row_bytes
                                        size:comp_rows * idx_row_bytes];
                    } else {
                        [blit copyFromBuffer:loop_p1_k[i] sourceOffset:snap_off
                                    toBuffer:sl.k_cache[fi] destinationOffset:cache_off size:kv_bytes];
                        [blit copyFromBuffer:loop_p1_v[i] sourceOffset:snap_off
                                    toBuffer:sl.v_cache[fi] destinationOffset:cache_off size:kv_bytes];
                        [blit copyFromBuffer:loop_p1_idx_comp_k[i] sourceOffset:comp_off_rows * idx_row_bytes
                                    toBuffer:sl.idx_comp_k[fi] destinationOffset:(size_t)g0 * idx_row_bytes
                                        size:comp_rows * idx_row_bytes];
                    }
                    comp_off_rows += comp_rows;
                }
            }
        }
        [blit endEncoding];
        enc = [cb computeCommandEncoder];
    }

    void encode_forward_hidden(__strong id<MTLCommandBuffer>& cb,
                               __strong id<MTLComputeCommandEncoder>& enc,
                               const Qwen4Config& cfg,
                               uint32_t T, uint32_t start_pos, int slot_id,
                               bool save_verify_snaps = false,
                               uint32_t aux_tok_offset = 0u,
                               uint32_t prune_k = 0u,
                               uint32_t prune_limit = 0u,
                               const int32_t* seg_slots = nullptr,
                               const int32_t* seg_positions = nullptr,
                               uint32_t num_segs = 0u,
                               const int32_t* seg_offsets = nullptr)
    {
        const uint32_t eff_segs = (num_segs > 0u) ? num_segs : ((seg_slots != nullptr && seg_positions != nullptr) ? T : 0u);
        const bool multi_seg = (eff_segs > 0u && seg_slots != nullptr && seg_positions != nullptr && T > 1u);
        auto seg_off_fn = [&](uint32_t b) -> uint32_t {
            return seg_offsets ? (uint32_t)seg_offsets[b] : b;
        };
        auto seg_len_fn = [&](uint32_t b) -> uint32_t {
            return seg_offsets ? (uint32_t)(seg_offsets[b + 1] - seg_offsets[b]) : 1u;
        };
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t hc = (uint32_t)cfg.hc_count;
        const uint32_t hc_D = hc * D;
        const uint32_t E = (uint32_t)cfg.num_experts;
        const uint32_t K = (uint32_t)cfg.num_experts_per_tok;
        const uint32_t inter = (uint32_t)cfg.moe_intermediate_size;
        const uint32_t sh_inter = (uint32_t)cfg.shared_expert_intermediate_size;
        const uint32_t lin_kh = (uint32_t)cfg.linear_num_key_heads;
        const uint32_t lin_vh = (uint32_t)cfg.linear_num_value_heads;
        const uint32_t lin_kdim = (uint32_t)cfg.linear_key_head_dim;
        const uint32_t lin_vdim = (uint32_t)cfg.linear_value_head_dim;
        const uint32_t lin_conv_dim = lin_kh * lin_kdim * 2u + lin_vh * lin_vdim;
        const uint32_t val_dim = lin_vh * lin_vdim;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t q_dim = Hq * HD;
        const uint32_t kv_dim = Hkv * HD;
        const uint32_t idx_heads = (uint32_t)cfg.indexer_n_heads;
        const uint32_t idx_dim = (uint32_t)cfg.indexer_head_dim;
        const uint32_t idx_qk_dim = (idx_heads + (uint32_t)cfg.indexer_kv_heads) * idx_dim;
        const uint32_t compress_ratio = (uint32_t)cfg.indexer_compress_ratio;
        const uint32_t budget = (uint32_t)cfg.indexer_budget;
        const uint32_t group_budget = budget / compress_ratio;
        auto& sl = slots[slot_id];

        // Embed + repeat across hc_count streams
        if (!nvme_embed_active) {
            uint32_t n = T * D;
            if (embed_w.is_nvfp4) {
                Q4EmbedNvfp4Params p{T, D, embed_w.w_gs};
                [enc setComputePipelineState:pso_embed_nvfp4];
                [enc setBuffer:embed_w.w offset:0 atIndex:0];
                [enc setBuffer:embed_w.w_sc offset:0 atIndex:1];
                [enc setBuffer:b_tokens offset:0 atIndex:2];
                [enc setBuffer:b_embed offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
            } else {
                Q4EmbedParams p{T, D};
                [enc setComputePipelineState:pso_embed];
                [enc setBuffer:embed_w.w offset:0 atIndex:0];
                [enc setBuffer:b_tokens offset:0 atIndex:1];
                [enc setBuffer:b_embed offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
            }
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (sl.vis_count > 0 && sl.b_vis_embeds != nil && sl.b_vis_pos != nil && pso_vis_scatter_embeds != nil) {
            Q4VisScatterParams sp{(uint32_t)sl.vis_count, (int32_t)start_pos, T, D};
            [enc setComputePipelineState:pso_vis_scatter_embeds];
            [enc setBuffer:b_embed offset:0 atIndex:0];
            [enc setBuffer:sl.b_vis_embeds offset:0 atIndex:1];
            [enc setBuffer:sl.b_vis_pos offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(D, (uint32_t)sl.vis_count, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            uint32_t n = T * hc_D;
            Q4HcParams p{T, hc, D};
            [enc setComputePipelineState:pso_repeat_hc];
            [enc setBuffer:b_embed offset:0 atIndex:0];
            [enc setBuffer:b_hyper offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const bool prof = profile_enabled;
        const bool prof_res = prof && !cold_moe_active;
        auto prof_mark = [&](int stage_id) {
            if (!prof_res) return;
            [enc endEncoding];
            [cb commit];
            prof_pending_cbs.push_back({stage_id, cb});
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
        };
        auto t_stage = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof) {
            prof_steps += 1;
            prof_tokens += T;
        }
        prof_mark(kProfEmbed);

        hc_next_norm_fused = false;
        auto run_layer_range = [&](int start_l, int end_l, bool allow_exit_norm_fusion) {
        for (int l = start_l; l < end_l; ++l) {
            const auto& lw = layers[l];

            // 1. Optional PLE N-gram injection (layer 1)
            if (lw.ple.present) {
                if (lw.ple.nvme_mode) {
                    uint32_t n_ple = T * 2048u;
                    Q4PleDequantParams dp{n_ple, lw.ple.ngram_weight_scale};
                    [enc setComputePipelineState:pso_ple_dequant_staged];
                    [enc setBuffer:lw.ple.staged_fp8 offset:0 atIndex:0];
                    [enc setBuffer:b_ple_emb offset:0 atIndex:1];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((n_ple + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (multi_seg) {
                        for (uint32_t b = 0u; b < eff_segs; ++b) {
                            auto& sb = slots[seg_slots[b]];
                            const uint32_t soff = seg_off_fn(b);
                            const uint32_t slen = seg_len_fn(b);
                            Q4PleUpdateHistParams up{slen};
                            [enc setComputePipelineState:pso_ple_update_hist];
                            [enc setBuffer:b_tokens offset:(size_t)soff * sizeof(int32_t) atIndex:0];
                            [enc setBuffer:sb.ple_tok_hist offset:0 atIndex:1];
                            [enc setBytes:&up length:sizeof(up) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        }
                    }
                } else {
                    if (!lw.ple.shard_resources.empty()) {
                        [enc useResources:lw.ple.shard_resources.data()
                                    count:lw.ple.shard_resources.size()
                                    usage:MTLResourceUsageRead];
                    }
                    if (multi_seg) {
                        for (uint32_t b = 0u; b < eff_segs; ++b) {
                            auto& sb = slots[seg_slots[b]];
                            const uint32_t soff = seg_off_fn(b);
                            const uint32_t slen = seg_len_fn(b);
                            Q4PleLookupParams p{slen, cfg.eos_token_id, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale};
                            [enc setComputePipelineState:pso_ple_ngram_lookup];
                            [enc setBuffer:b_tokens offset:(size_t)soff * sizeof(int32_t) atIndex:0];
                            [enc setBuffer:sb.ple_tok_hist offset:0 atIndex:1];
                            [enc setBuffer:lw.ple.layer_multipliers offset:0 atIndex:2];
                            [enc setBuffer:lw.ple.head_vocab_sizes offset:0 atIndex:3];
                            [enc setBuffer:lw.ple.head_offsets offset:0 atIndex:4];
                            [enc setBuffer:lw.ple.shard_ptrs_buf offset:0 atIndex:5];
                            [enc setBuffer:b_ple_emb offset:(size_t)soff * 2048u * sizeof(uint16_t) atIndex:6];
                            [enc setBytes:&p length:sizeof(p) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(slen, 16, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            Q4PleUpdateHistParams up{slen};
                            [enc setComputePipelineState:pso_ple_update_hist];
                            [enc setBuffer:b_tokens offset:(size_t)soff * sizeof(int32_t) atIndex:0];
                            [enc setBuffer:sb.ple_tok_hist offset:0 atIndex:1];
                            [enc setBytes:&up length:sizeof(up) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        }
                    } else {
                        Q4PleLookupParams p{T, cfg.eos_token_id, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale};
                        [enc setComputePipelineState:pso_ple_ngram_lookup];
                        [enc setBuffer:b_tokens offset:0 atIndex:0];
                        [enc setBuffer:sl.ple_tok_hist offset:0 atIndex:1];
                        [enc setBuffer:lw.ple.layer_multipliers offset:0 atIndex:2];
                        [enc setBuffer:lw.ple.head_vocab_sizes offset:0 atIndex:3];
                        [enc setBuffer:lw.ple.head_offsets offset:0 atIndex:4];
                        [enc setBuffer:lw.ple.shard_ptrs_buf offset:0 atIndex:5];
                        [enc setBuffer:b_ple_emb offset:0 atIndex:6];
                        [enc setBytes:&p length:sizeof(p) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 16, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                if (!multi_seg) {
                    Q4PleUpdateHistParams p{T};
                    [enc setComputePipelineState:pso_ple_update_hist];
                    [enc setBuffer:b_tokens offset:0 atIndex:0];
                    [enc setBuffer:sl.ple_tok_hist offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }

                encode_linear(enc, b_ple_emb, 0, lw.ple.key_proj, b_ple_key, 0, nil, 0,
                              T, hc_D, (uint32_t)cfg.ple_embed_dim, false);
                encode_rmsnorm(enc, b_ple_key, lw.ple.norm_key, b_ple_key, T, hc_D, D, cfg.rms_norm_eps);
                encode_linear(enc, b_ple_emb, 0, lw.ple.value_proj, b_ple_val, 0, nil, 0,
                              T, D, (uint32_t)cfg.ple_embed_dim, false);
                encode_rmsnorm(enc, b_hyper, lw.ple.norm_query, b_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps);

                {
                    Q4HcParams p{T, hc, D};
                    [enc setComputePipelineState:pso_ple_gate];
                    [enc setBuffer:b_ple_key offset:0 atIndex:0];
                    [enc setBuffer:b_ple_qnorm offset:0 atIndex:1];
                    [enc setBuffer:b_ple_val offset:0 atIndex:2];
                    [enc setBuffer:b_ple_gv offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T * hc, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encode_rmsnorm(enc, b_ple_gv, lw.ple.norm_conv, b_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps);
                {
                    uint32_t n_hc = T * hc_D;
                    Q4ElemParams p{n_hc};
                    [enc setComputePipelineState:pso_bf16_add_inplace];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:b_ple_gv offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((n_hc + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (multi_seg) {
                    for (uint32_t b = 0u; b < eff_segs; ++b) {
                        auto& sb = slots[seg_slots[b]];
                        const uint32_t soff = seg_off_fn(b);
                        const uint32_t slen = seg_len_fn(b);
                        Q4DilatedConvParams p{slen, hc_D, (uint32_t)cfg.ple_conv_kernel_size, (uint32_t)cfg.ngram_size};
                        size_t off = (size_t)soff * (size_t)hc_D * sizeof(uint16_t);
                        if (save_verify_snaps && sb.verify_ple_conv_snaps != nil) {
                            [enc setComputePipelineState:pso_dilated_conv1d_silu_add_snaps];
                            [enc setBuffer:b_ple_gv_norm offset:off atIndex:0];
                            [enc setBuffer:b_hyper offset:off atIndex:1];
                            [enc setBuffer:lw.ple.conv1d_w offset:0 atIndex:2];
                            [enc setBuffer:sb.ple_conv_state offset:0 atIndex:3];
                            [enc setBuffer:b_hyper offset:off atIndex:4];
                            [enc setBuffer:sb.verify_ple_conv_snaps offset:0 atIndex:5];
                            [enc setBytes:&p length:sizeof(p) atIndex:6];
                        } else {
                            [enc setComputePipelineState:pso_dilated_conv1d_silu_add];
                            [enc setBuffer:b_ple_gv_norm offset:off atIndex:0];
                            [enc setBuffer:b_hyper offset:off atIndex:1];
                            [enc setBuffer:lw.ple.conv1d_w offset:0 atIndex:2];
                            [enc setBuffer:sb.ple_conv_state offset:0 atIndex:3];
                            [enc setBuffer:b_hyper offset:off atIndex:4];
                            [enc setBytes:&p length:sizeof(p) atIndex:5];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake((hc_D + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    Q4DilatedConvParams p{T, hc_D, (uint32_t)cfg.ple_conv_kernel_size, (uint32_t)cfg.ngram_size};
                    if (save_verify_snaps && sl.verify_ple_conv_snaps != nil) {
                        [enc setComputePipelineState:pso_dilated_conv1d_silu_add_snaps];
                        [enc setBuffer:b_ple_gv_norm offset:0 atIndex:0];
                        [enc setBuffer:b_hyper offset:0 atIndex:1];
                        [enc setBuffer:lw.ple.conv1d_w offset:0 atIndex:2];
                        [enc setBuffer:sl.ple_conv_state offset:0 atIndex:3];
                        [enc setBuffer:b_hyper offset:0 atIndex:4];
                        [enc setBuffer:sl.verify_ple_conv_snaps offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                    } else {
                        [enc setComputePipelineState:pso_dilated_conv1d_silu_add];
                        [enc setBuffer:b_ple_gv_norm offset:0 atIndex:0];
                        [enc setBuffer:b_hyper offset:0 atIndex:1];
                        [enc setBuffer:lw.ple.conv1d_w offset:0 atIndex:2];
                        [enc setBuffer:sl.ple_conv_state offset:0 atIndex:3];
                        [enc setBuffer:b_hyper offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((hc_D + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                prof_mark(kProfPLE);
            }

            // 2. Attention HC pre-mix
            encode_hc_pre(enc, cfg, lw.attn_hc, T, true);
            if (df2_loaded && b_aux_taps != nil && df2_tap_mode == 1 && l > 0 &&
                (size_t)aux_tok_offset + (size_t)T <= (size_t)df2_aux_stride) {
                for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                    if (df2_target_layer_ids[ti] == l - 1) {
                        uint32_t n_m = T * D;
                        size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_tok_offset) * (size_t)D * sizeof(uint16_t);
                        [enc setComputePipelineState:pso_bf16_copy];
                        [enc setBuffer:b_mixed offset:0 atIndex:0];
                        [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                        [enc setBytes:&n_m length:sizeof(n_m) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n_m + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        break;
                    }
                }
            }
            prof_mark(kProfHC);

            // 3. Linear Attention (Gated DeltaNet) or Full Attention (QSA)
            if (lw.is_linear) {
                id<MTLBuffer> cur_qkv = b_lin_qkv;
                id<MTLBuffer> cur_z   = b_lin_z;
                size_t cur_z_off = 0;
                id<MTLBuffer> cur_a   = b_lin_a;
                id<MTLBuffer> cur_b   = b_lin_b;
                size_t cur_b_off = 0;
                if (T == 1u && lw.lin_in_proj_qkvz.w != nil) {
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_qkvz, b_lin_qkvz, 0, nil, 0, 1u, lin_conv_dim + val_dim, D, false);
                    cur_qkv = b_lin_qkvz;
                    cur_z = b_lin_qkvz;
                    cur_z_off = (size_t)lin_conv_dim * sizeof(uint16_t);
                } else {
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_qkv, b_lin_qkv, 0, nil, 0, T, lin_conv_dim, D, false);
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_z, b_lin_z, 0, nil, 0, T, val_dim, D, false);
                }
                if (T == 1u && lw.lin_in_proj_ab.w != nil) {
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_ab, b_lin_ab, 0, nil, 0, 1u, lin_vh * 2u, D, false);
                    cur_a = b_lin_ab;
                    cur_b = b_lin_ab;
                    cur_b_off = (size_t)lin_vh * sizeof(uint16_t);
                } else {
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_a, b_lin_a, 0, nil, 0, T, lin_vh, D, false);
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_b, b_lin_b, 0, nil, 0, T, lin_vh, D, false);
                }
                prof_mark(kProfLinProj);

                if (multi_seg) {
                    bool all_short_dn = true;
                    for (uint32_t b = 0u; b < eff_segs; ++b) {
                        if (seg_len_fn(b) >= 64u) {
                            all_short_dn = false;
                            break;
                        }
                    }
                    if (all_short_dn) {
                        [enc endEncoding];
                        id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        for (uint32_t b = 0u; b < eff_segs; ++b) {
                            auto& sb = slots[seg_slots[b]];
                            const uint32_t soff = seg_off_fn(b);
                            const uint32_t slen = seg_len_fn(b);
                            Q4CausalConvParams cp{slen, lin_conv_dim, (uint32_t)cfg.linear_conv_kernel_dim};
                            size_t qkv_off = (size_t)soff * (size_t)lin_conv_dim * sizeof(uint16_t);
                            if (save_verify_snaps && (size_t)lw.linear_idx < sb.verify_conv_snaps.size()) {
                                [cenc setComputePipelineState:pso_causal_conv1d_silu_snaps];
                                [cenc setBuffer:cur_qkv offset:qkv_off atIndex:0];
                                [cenc setBuffer:lw.lin_conv1d_w offset:0 atIndex:1];
                                [cenc setBuffer:sb.lin_conv_state[lw.linear_idx] offset:0 atIndex:2];
                                [cenc setBuffer:b_lin_qkv_conv offset:qkv_off atIndex:3];
                                [cenc setBuffer:sb.verify_conv_snaps[lw.linear_idx] offset:0 atIndex:4];
                                [cenc setBytes:&cp length:sizeof(cp) atIndex:5];
                            } else {
                                [cenc setComputePipelineState:pso_causal_conv1d_silu];
                                [cenc setBuffer:cur_qkv offset:qkv_off atIndex:0];
                                [cenc setBuffer:lw.lin_conv1d_w offset:0 atIndex:1];
                                [cenc setBuffer:sb.lin_conv_state[lw.linear_idx] offset:0 atIndex:2];
                                [cenc setBuffer:b_lin_qkv_conv offset:qkv_off atIndex:3];
                                [cenc setBytes:&cp length:sizeof(cp) atIndex:4];
                            }
                            [cenc dispatchThreadgroups:MTLSizeMake((lin_conv_dim + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [cenc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        for (uint32_t b = 0u; b < eff_segs; ++b) {
                            auto& sb = slots[seg_slots[b]];
                            const uint32_t soff = seg_off_fn(b);
                            const uint32_t slen = seg_len_fn(b);
                            Q4DeltaRuleParams dp{slen, lin_kh, lin_vh, lin_vdim};
                            size_t qkv_off = (size_t)soff * (size_t)lin_conv_dim * sizeof(uint16_t);
                            size_t ab_off = (size_t)soff * (size_t)lin_vh * sizeof(uint16_t);
                            size_t out_off = (size_t)soff * (size_t)val_dim * sizeof(uint16_t);
                            if (save_verify_snaps && (size_t)lw.linear_idx < sb.verify_ssm_snaps.size()) {
                                [cenc setComputePipelineState:pso_gated_delta_rule_snaps];
                                [cenc setBuffer:b_lin_qkv_conv offset:qkv_off atIndex:0];
                                [cenc setBuffer:cur_a offset:ab_off atIndex:1];
                                [cenc setBuffer:cur_b offset:cur_b_off + ab_off atIndex:2];
                                [cenc setBuffer:lw.lin_A_log offset:0 atIndex:3];
                                [cenc setBuffer:lw.lin_dt_bias offset:0 atIndex:4];
                                [cenc setBuffer:sb.lin_ssm_state[lw.linear_idx] offset:0 atIndex:5];
                                [cenc setBuffer:b_lin_out offset:out_off atIndex:6];
                                [cenc setBuffer:sb.verify_ssm_snaps[lw.linear_idx] offset:0 atIndex:7];
                                [cenc setBytes:&dp length:sizeof(dp) atIndex:8];
                            } else {
                                [cenc setComputePipelineState:pso_gated_delta_rule];
                                [cenc setBuffer:b_lin_qkv_conv offset:qkv_off atIndex:0];
                                [cenc setBuffer:cur_a offset:ab_off atIndex:1];
                                [cenc setBuffer:cur_b offset:cur_b_off + ab_off atIndex:2];
                                [cenc setBuffer:lw.lin_A_log offset:0 atIndex:3];
                                [cenc setBuffer:lw.lin_dt_bias offset:0 atIndex:4];
                                [cenc setBuffer:sb.lin_ssm_state[lw.linear_idx] offset:0 atIndex:5];
                                [cenc setBuffer:b_lin_out offset:out_off atIndex:6];
                                [cenc setBytes:&dp length:sizeof(dp) atIndex:7];
                            }
                            [cenc dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [cenc endEncoding];
                        enc = [cb computeCommandEncoder];
                    } else {
                        for (uint32_t b = 0u; b < eff_segs; ++b) {
                            auto& sb = slots[seg_slots[b]];
                            const uint32_t soff = seg_off_fn(b);
                            const uint32_t slen = seg_len_fn(b);
                            Q4CausalConvParams cp{slen, lin_conv_dim, (uint32_t)cfg.linear_conv_kernel_dim};
                            size_t qkv_off = (size_t)soff * (size_t)lin_conv_dim * sizeof(uint16_t);
                            if (save_verify_snaps && (size_t)lw.linear_idx < sb.verify_conv_snaps.size()) {
                                [enc setComputePipelineState:pso_causal_conv1d_silu_snaps];
                                [enc setBuffer:cur_qkv offset:qkv_off atIndex:0];
                                [enc setBuffer:lw.lin_conv1d_w offset:0 atIndex:1];
                                [enc setBuffer:sb.lin_conv_state[lw.linear_idx] offset:0 atIndex:2];
                                [enc setBuffer:b_lin_qkv_conv offset:qkv_off atIndex:3];
                                [enc setBuffer:sb.verify_conv_snaps[lw.linear_idx] offset:0 atIndex:4];
                                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                            } else {
                                [enc setComputePipelineState:pso_causal_conv1d_silu];
                                [enc setBuffer:cur_qkv offset:qkv_off atIndex:0];
                                [enc setBuffer:lw.lin_conv1d_w offset:0 atIndex:1];
                                [enc setBuffer:sb.lin_conv_state[lw.linear_idx] offset:0 atIndex:2];
                                [enc setBuffer:b_lin_qkv_conv offset:qkv_off atIndex:3];
                                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake((lin_conv_dim + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            id<MTLBuffer> vsnaps = (save_verify_snaps && (size_t)lw.linear_idx < sb.verify_ssm_snaps.size())
                                                   ? sb.verify_ssm_snaps[lw.linear_idx] : nil;
                            encode_deltanet_step(enc, lw, cur_a, cur_b, cur_b_off,
                                                 sb.lin_ssm_state[lw.linear_idx],
                                                 slen, lin_kh, lin_vh, lin_vdim, lin_conv_dim, val_dim,
                                                 save_verify_snaps, vsnaps, soff);
                        }
                    }
                } else {
                    {
                        Q4CausalConvParams p{T, lin_conv_dim, (uint32_t)cfg.linear_conv_kernel_dim};
                        if (save_verify_snaps && (size_t)lw.linear_idx < sl.verify_conv_snaps.size()) {
                            [enc setComputePipelineState:pso_causal_conv1d_silu_snaps];
                            [enc setBuffer:cur_qkv offset:0 atIndex:0];
                            [enc setBuffer:lw.lin_conv1d_w offset:0 atIndex:1];
                            [enc setBuffer:sl.lin_conv_state[lw.linear_idx] offset:0 atIndex:2];
                            [enc setBuffer:b_lin_qkv_conv offset:0 atIndex:3];
                            [enc setBuffer:sl.verify_conv_snaps[lw.linear_idx] offset:0 atIndex:4];
                            [enc setBytes:&p length:sizeof(p) atIndex:5];
                        } else {
                            [enc setComputePipelineState:pso_causal_conv1d_silu];
                            [enc setBuffer:cur_qkv offset:0 atIndex:0];
                            [enc setBuffer:lw.lin_conv1d_w offset:0 atIndex:1];
                            [enc setBuffer:sl.lin_conv_state[lw.linear_idx] offset:0 atIndex:2];
                            [enc setBuffer:b_lin_qkv_conv offset:0 atIndex:3];
                            [enc setBytes:&p length:sizeof(p) atIndex:4];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake((lin_conv_dim + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    {
                        id<MTLBuffer> vsnaps = (save_verify_snaps && (size_t)lw.linear_idx < sl.verify_ssm_snaps.size())
                                               ? sl.verify_ssm_snaps[lw.linear_idx] : nil;
                        encode_deltanet_step(enc, lw, cur_a, cur_b, cur_b_off,
                                             sl.lin_ssm_state[lw.linear_idx],
                                             T, lin_kh, lin_vh, lin_vdim, lin_conv_dim, val_dim,
                                             save_verify_snaps, vsnaps);
                    }
                }
                {
                    uint32_t use_sig = (cfg.output_gate_type == "sigmoid") ? 1u : 0u;
                    Q4RmsNormGatedParams p{lin_vdim, cfg.rms_norm_eps, use_sig};
                    [enc setComputePipelineState:pso_rmsnorm_gated];
                    [enc setBuffer:b_lin_out offset:0 atIndex:0];
                    [enc setBuffer:cur_z offset:cur_z_off atIndex:1];
                    [enc setBuffer:lw.lin_norm_w offset:0 atIndex:2];
                    [enc setBuffer:b_lin_out offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T * lin_vh, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                prof_mark(kProfDeltaNet);
                encode_linear(enc, b_lin_out, 0, lw.lin_out_proj, b_sub_out, 0, nil, 0, T, D, val_dim, false);
                prof_mark(kProfLinProj);
            } else {
                id<MTLBuffer> cur_qproj = b_attn_qproj;
                id<MTLBuffer> cur_k     = b_attn_k;
                size_t cur_k_off = 0;
                id<MTLBuffer> cur_v     = b_attn_v;
                size_t cur_v_off = 0;
                id<MTLBuffer> cur_idx   = b_idx_qk;
                size_t cur_idx_off = 0;
                if (T == 1u && lw.attn_qkv_idx_proj.w != nil) {
                    encode_linear(enc, b_mixed, 0, lw.attn_qkv_idx_proj, b_attn_qkv_idx, 0, nil, 0,
                                  1u, q_dim * 2u + kv_dim * 2u + idx_qk_dim, D, false);
                    cur_qproj = b_attn_qkv_idx;
                    cur_k = b_attn_qkv_idx;
                    cur_k_off = (size_t)(q_dim * 2u) * sizeof(uint16_t);
                    cur_v = b_attn_qkv_idx;
                    cur_v_off = (size_t)(q_dim * 2u + kv_dim) * sizeof(uint16_t);
                    cur_idx = b_attn_qkv_idx;
                    cur_idx_off = (size_t)(q_dim * 2u + kv_dim * 2u) * sizeof(uint16_t);
                } else {
                    encode_linear(enc, b_mixed, 0, lw.attn_q_proj, b_attn_qproj, 0, nil, 0, T, q_dim * 2u, D, false);
                    encode_linear(enc, b_mixed, 0, lw.attn_k_proj, b_attn_k, 0, nil, 0, T, kv_dim, D, false);
                    encode_linear(enc, b_mixed, 0, lw.attn_v_proj, b_attn_v, 0, nil, 0, T, kv_dim, D, false);
                    encode_linear(enc, b_mixed, 0, lw.idx_qk_proj, b_idx_qk, 0, nil, 0, T, idx_qk_dim, D, false);
                }
                prof_mark(kProfFullProj);

                if (multi_seg) {
                    bool any_sparse = false;
                    bool any_splitk = false;
                    bool any_mpp_prefill = false;
                    for (uint32_t b = 0u; b < eff_segs; ++b) {
                        const uint32_t pos_b = (uint32_t)seg_positions[b];
                        const uint32_t slen = seg_len_fn(b);
                        if ((pos_b + slen) > budget) any_sparse = true;
                        if (slen <= 8u && (pos_b + slen) >= 128u) any_splitk = true;
                        if (!disable_tiled_qsa && slen >= 32u && pso_flash_attn_dense_mpp != nil) any_mpp_prefill = true;
                    }
                    if (!any_sparse && (!any_splitk || eff_segs >= 8u) && !any_mpp_prefill && HD == 256u && compress_ratio == 4u && Hq == Hkv * 8u) {
                        [enc endEncoding];
                        id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        for (uint32_t b = 0u; b < eff_segs; ++b) {
                            auto& sb = slots[seg_slots[b]];
                            const uint32_t soff = seg_off_fn(b);
                            const uint32_t slen = seg_len_fn(b);
                            const uint32_t pos_b = (uint32_t)seg_positions[b];
                            const size_t qproj_off = (size_t)soff * (size_t)(q_dim * 2u) * sizeof(uint16_t);
                            const size_t kv_off = (size_t)soff * (size_t)kv_dim * sizeof(uint16_t);
                            const size_t q_off = (size_t)soff * (size_t)q_dim * sizeof(uint16_t);
                            const size_t idx_off = (size_t)soff * (size_t)idx_qk_dim * sizeof(uint16_t);
                            if (sb.mrope_prompt_len > 0 && sb.b_mrope_pos != nil && pso_attn_qk_prep_mrope != nil) {
                                Q4AttnQkPrepMRoPEParams mp{slen, pos_b, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, sb.mrope_prompt_len, sb.mrope_delta};
                                [cenc setComputePipelineState:pso_attn_qk_prep_mrope];
                                [cenc setBuffer:cur_qproj offset:qproj_off atIndex:0];
                                [cenc setBuffer:cur_k offset:cur_k_off + kv_off atIndex:1];
                                [cenc setBuffer:cur_v offset:cur_v_off + kv_off atIndex:2];
                                [cenc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
                                [cenc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
                                [cenc setBuffer:b_attn_q offset:q_off atIndex:5];
                                [cenc setBuffer:b_attn_gate offset:q_off atIndex:6];
                                [cenc setBuffer:sb.k_cache[lw.full_idx] offset:0 atIndex:7];
                                [cenc setBuffer:sb.v_cache[lw.full_idx] offset:0 atIndex:8];
                                [cenc setBuffer:sb.b_mrope_pos offset:0 atIndex:9];
                                [cenc setBytes:&mp length:sizeof(mp) atIndex:10];
                            } else {
                                Q4AttnQkPrepParams p{slen, pos_b, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps};
                                [cenc setComputePipelineState:pso_attn_qk_prep];
                                [cenc setBuffer:cur_qproj offset:qproj_off atIndex:0];
                                [cenc setBuffer:cur_k offset:cur_k_off + kv_off atIndex:1];
                                [cenc setBuffer:cur_v offset:cur_v_off + kv_off atIndex:2];
                                [cenc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
                                [cenc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
                                [cenc setBuffer:b_attn_q offset:q_off atIndex:5];
                                [cenc setBuffer:b_attn_gate offset:q_off atIndex:6];
                                [cenc setBuffer:sb.k_cache[lw.full_idx] offset:0 atIndex:7];
                                [cenc setBuffer:sb.v_cache[lw.full_idx] offset:0 atIndex:8];
                                [cenc setBytes:&p length:sizeof(p) atIndex:9];
                            }
                            [cenc dispatchThreadgroups:MTLSizeMake(slen, Hq + Hkv, 1)
                                threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];

                            Q4QsaPrepParams qp{slen, pos_b, idx_heads, idx_dim, (uint32_t)cfg.rotary_dim,
                                               compress_ratio, cfg.rope_theta, cfg.rms_norm_eps};
                            if (save_verify_snaps && (size_t)lw.full_idx < sb.verify_qsa_tail_snaps.size()) {
                                [cenc setComputePipelineState:pso_qsa_k_compress_snaps];
                                [cenc setBuffer:cur_idx offset:cur_idx_off + idx_off atIndex:0];
                                [cenc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                                [cenc setBuffer:sb.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                                [cenc setBuffer:sb.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                                [cenc setBuffer:sb.verify_qsa_tail_snaps[lw.full_idx] offset:0 atIndex:4];
                                [cenc setBytes:&qp length:sizeof(qp) atIndex:5];
                                [cenc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                            } else if (slen >= compress_ratio && (pos_b % compress_ratio) == 0u && pso_qsa_k_compress_parallel != nil) {
                                uint32_t n_complete = slen / compress_ratio;
                                [cenc setComputePipelineState:pso_qsa_k_compress_parallel];
                                [cenc setBuffer:cur_idx offset:cur_idx_off + idx_off atIndex:0];
                                [cenc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                                [cenc setBuffer:sb.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                                [cenc setBuffer:sb.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                                [cenc setBytes:&qp length:sizeof(qp) atIndex:4];
                                [cenc dispatchThreadgroups:MTLSizeMake(n_complete + 1u, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                            } else {
                                [cenc setComputePipelineState:pso_qsa_k_compress];
                                [cenc setBuffer:cur_idx offset:cur_idx_off + idx_off atIndex:0];
                                [cenc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                                [cenc setBuffer:sb.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                                [cenc setBuffer:sb.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                                [cenc setBytes:&qp length:sizeof(qp) atIndex:4];
                                [cenc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                            }
                        }
                        [cenc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        for (uint32_t b = 0u; b < eff_segs; ++b) {
                            auto& sb = slots[seg_slots[b]];
                            const uint32_t soff = seg_off_fn(b);
                            const uint32_t slen = seg_len_fn(b);
                            const uint32_t pos_b = (uint32_t)seg_positions[b];
                            const size_t q_off = (size_t)soff * (size_t)q_dim * sizeof(uint16_t);
                            Q4SparseAttnParams ap{slen, pos_b, Hq, Hkv, HD, compress_ratio, group_budget, 0u};
                            [cenc setComputePipelineState:pso_sparse_attn_prefill_gqa8];
                            [cenc setBuffer:b_attn_q offset:q_off atIndex:0];
                            [cenc setBuffer:b_attn_gate offset:q_off atIndex:1];
                            [cenc setBuffer:sb.k_cache[lw.full_idx] offset:0 atIndex:2];
                            [cenc setBuffer:sb.v_cache[lw.full_idx] offset:0 atIndex:3];
                            [cenc setBuffer:b_qsa_sel offset:0 atIndex:4];
                            [cenc setBuffer:b_attn_out offset:q_off atIndex:5];
                            [cenc setBytes:&ap length:sizeof(ap) atIndex:6];
                            [cenc dispatchThreadgroups:MTLSizeMake(slen, Hkv, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [cenc endEncoding];
                        enc = [cb computeCommandEncoder];
                    } else {
                    for (uint32_t b = 0u; b < eff_segs; ++b) {
                        auto& sb = slots[seg_slots[b]];
                        const uint32_t soff = seg_off_fn(b);
                        const uint32_t slen = seg_len_fn(b);
                        const uint32_t pos_b = (uint32_t)seg_positions[b];
                        const uint32_t max_pos_b = pos_b + slen - 1u;
                        const size_t qproj_off = (size_t)soff * (size_t)(q_dim * 2u) * sizeof(uint16_t);
                        const size_t kv_off = (size_t)soff * (size_t)kv_dim * sizeof(uint16_t);
                        const size_t q_off = (size_t)soff * (size_t)q_dim * sizeof(uint16_t);
                        const size_t idx_off = (size_t)soff * (size_t)idx_qk_dim * sizeof(uint16_t);
                        {
                            if (sb.mrope_prompt_len > 0 && sb.b_mrope_pos != nil && pso_attn_qk_prep_mrope != nil) {
                                Q4AttnQkPrepMRoPEParams mp{slen, pos_b, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, sb.mrope_prompt_len, sb.mrope_delta};
                                [enc setComputePipelineState:pso_attn_qk_prep_mrope];
                                [enc setBuffer:cur_qproj offset:qproj_off atIndex:0];
                                [enc setBuffer:cur_k offset:cur_k_off + kv_off atIndex:1];
                                [enc setBuffer:cur_v offset:cur_v_off + kv_off atIndex:2];
                                [enc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
                                [enc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
                                [enc setBuffer:b_attn_q offset:q_off atIndex:5];
                                [enc setBuffer:b_attn_gate offset:q_off atIndex:6];
                                [enc setBuffer:sb.k_cache[lw.full_idx] offset:0 atIndex:7];
                                [enc setBuffer:sb.v_cache[lw.full_idx] offset:0 atIndex:8];
                                [enc setBuffer:sb.b_mrope_pos offset:0 atIndex:9];
                                [enc setBytes:&mp length:sizeof(mp) atIndex:10];
                            } else {
                                Q4AttnQkPrepParams p{slen, pos_b, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps};
                                [enc setComputePipelineState:pso_attn_qk_prep];
                                [enc setBuffer:cur_qproj offset:qproj_off atIndex:0];
                                [enc setBuffer:cur_k offset:cur_k_off + kv_off atIndex:1];
                                [enc setBuffer:cur_v offset:cur_v_off + kv_off atIndex:2];
                                [enc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
                                [enc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
                                [enc setBuffer:b_attn_q offset:q_off atIndex:5];
                                [enc setBuffer:b_attn_gate offset:q_off atIndex:6];
                                [enc setBuffer:sb.k_cache[lw.full_idx] offset:0 atIndex:7];
                                [enc setBuffer:sb.v_cache[lw.full_idx] offset:0 atIndex:8];
                                [enc setBytes:&p length:sizeof(p) atIndex:9];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake(slen, Hq + Hkv, 1)
                                threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                        }
                        const bool use_sparse_b = (max_pos_b + 1u) > budget;
                        {
                            Q4QsaPrepParams p{slen, pos_b, idx_heads, idx_dim, (uint32_t)cfg.rotary_dim,
                                              compress_ratio, cfg.rope_theta, cfg.rms_norm_eps};
                            if (use_sparse_b) {
                                [enc setComputePipelineState:pso_qsa_q_prep];
                                [enc setBuffer:cur_idx offset:cur_idx_off + idx_off atIndex:0];
                                [enc setBuffer:lw.idx_q_norm offset:0 atIndex:1];
                                [enc setBuffer:b_idx_q offset:0 atIndex:2];
                                [enc setBytes:&p length:sizeof(p) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(slen, idx_heads, 1)
                                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                            }
                            if (save_verify_snaps && (size_t)lw.full_idx < sb.verify_qsa_tail_snaps.size()) {
                                [enc setComputePipelineState:pso_qsa_k_compress_snaps];
                                [enc setBuffer:cur_idx offset:cur_idx_off + idx_off atIndex:0];
                                [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                                [enc setBuffer:sb.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                                [enc setBuffer:sb.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                                [enc setBuffer:sb.verify_qsa_tail_snaps[lw.full_idx] offset:0 atIndex:4];
                                [enc setBytes:&p length:sizeof(p) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                            } else if (slen >= compress_ratio && (pos_b % compress_ratio) == 0u && pso_qsa_k_compress_parallel != nil) {
                                uint32_t n_complete = slen / compress_ratio;
                                [enc setComputePipelineState:pso_qsa_k_compress_parallel];
                                [enc setBuffer:cur_idx offset:cur_idx_off + idx_off atIndex:0];
                                [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                                [enc setBuffer:sb.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                                [enc setBuffer:sb.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                                [enc setBytes:&p length:sizeof(p) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(n_complete + 1u, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                            } else {
                                [enc setComputePipelineState:pso_qsa_k_compress];
                                [enc setBuffer:cur_idx offset:cur_idx_off + idx_off atIndex:0];
                                [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                                [enc setBuffer:sb.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                                [enc setBuffer:sb.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                                [enc setBytes:&p length:sizeof(p) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                            }
                        }
                        if (use_sparse_b) {
                            uint32_t cur_max_groups = (max_pos_b + 1u) / compress_ratio;
                            {
                                Q4QsaScoreParams p{slen, pos_b, cur_max_groups, idx_heads, idx_dim, compress_ratio};
                                [enc setComputePipelineState:pso_qsa_score_groups];
                                [enc setBuffer:b_idx_q offset:0 atIndex:0];
                                [enc setBuffer:sb.idx_comp_k[lw.full_idx] offset:0 atIndex:1];
                                [enc setBuffer:b_qsa_scores offset:0 atIndex:2];
                                [enc setBytes:&p length:sizeof(p) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake((cur_max_groups + 127u) / 128u, slen, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            {
                                Q4QsaTopkParams p{slen, pos_b, cur_max_groups, compress_ratio, group_budget};
                                [enc setComputePipelineState:pso_qsa_topk_groups];
                                [enc setBuffer:b_qsa_scores offset:0 atIndex:0];
                                [enc setBuffer:b_qsa_sel offset:0 atIndex:1];
                                [enc setBytes:&p length:sizeof(p) atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake(slen, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                        }
                        if (HD == 256u && compress_ratio == 4u && Hq == Hkv * 8u) {
                            if (slen <= 8u && (pos_b + slen) >= 128u) {
                                uint32_t split_k = (slen == 1u) ? 16u : 8u;
                                Q4SparseAttnSplitKParams p{slen, pos_b, Hq, Hkv, HD, compress_ratio, group_budget, use_sparse_b ? 1u : 0u, split_k};
                                [enc setComputePipelineState:pso_sparse_attn_splitk];
                                [enc setBuffer:b_attn_q offset:q_off atIndex:0];
                                [enc setBuffer:sb.k_cache[lw.full_idx] offset:0 atIndex:1];
                                [enc setBuffer:sb.v_cache[lw.full_idx] offset:0 atIndex:2];
                                [enc setBuffer:b_qsa_sel offset:0 atIndex:3];
                                [enc setBuffer:b_attn_part_o offset:0 atIndex:4];
                                [enc setBuffer:b_attn_part_ml offset:0 atIndex:5];
                                [enc setBytes:&p length:sizeof(p) atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake(slen, Hkv, split_k)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                                [enc setComputePipelineState:pso_sparse_attn_splitk_reduce];
                                [enc setBuffer:b_attn_part_o offset:0 atIndex:0];
                                [enc setBuffer:b_attn_part_ml offset:0 atIndex:1];
                                [enc setBuffer:b_attn_gate offset:q_off atIndex:2];
                                [enc setBuffer:b_attn_out offset:q_off atIndex:3];
                                [enc setBytes:&p length:sizeof(p) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(slen, Hq, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            } else if (!use_sparse_b && !disable_tiled_qsa && slen >= 32u && pso_flash_attn_dense_mpp != nil) {
                                Q4SparseAttnParams p{slen, pos_b, Hq, Hkv, HD, compress_ratio, group_budget, 0u};
                                [enc setComputePipelineState:pso_flash_attn_dense_mpp];
                                [enc setBuffer:b_attn_q offset:q_off atIndex:0];
                                [enc setBuffer:b_attn_gate offset:q_off atIndex:1];
                                [enc setBuffer:sb.k_cache[lw.full_idx] offset:0 atIndex:2];
                                [enc setBuffer:sb.v_cache[lw.full_idx] offset:0 atIndex:3];
                                [enc setBuffer:b_attn_out offset:q_off atIndex:4];
                                [enc setBytes:&p length:sizeof(p) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake((slen + 31u) / 32u, Hq, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                Q4SparseAttnParams p{slen, pos_b, Hq, Hkv, HD, compress_ratio, group_budget, use_sparse_b ? 1u : 0u};
                                [enc setComputePipelineState:pso_sparse_attn_prefill_gqa8];
                                [enc setBuffer:b_attn_q offset:q_off atIndex:0];
                                [enc setBuffer:b_attn_gate offset:q_off atIndex:1];
                                [enc setBuffer:sb.k_cache[lw.full_idx] offset:0 atIndex:2];
                                [enc setBuffer:sb.v_cache[lw.full_idx] offset:0 atIndex:3];
                                [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                                [enc setBuffer:b_attn_out offset:q_off atIndex:5];
                                [enc setBytes:&p length:sizeof(p) atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake(slen, Hkv, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                        } else {
                            Q4SparseAttnParams p{slen, pos_b, Hq, Hkv, HD, compress_ratio, group_budget, use_sparse_b ? 1u : 0u};
                            [enc setComputePipelineState:pso_sparse_attn];
                            [enc setBuffer:b_attn_q offset:q_off atIndex:0];
                            [enc setBuffer:b_attn_gate offset:q_off atIndex:1];
                            [enc setBuffer:sb.k_cache[lw.full_idx] offset:0 atIndex:2];
                            [enc setBuffer:sb.v_cache[lw.full_idx] offset:0 atIndex:3];
                            [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                            [enc setBuffer:b_attn_out offset:q_off atIndex:5];
                            [enc setBytes:&p length:sizeof(p) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(slen, Hq, 1)
                                threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                        }
                    }
                    }
                } else if (kv_nvme_active) {
                    encode_full_attn_kv_nvme(cb, enc, cfg, lw, sl, cur_qproj,
                                             cur_k, cur_k_off, cur_v, cur_v_off,
                                             cur_idx, cur_idx_off, T, start_pos, save_verify_snaps);
                } else {
                {
                    if (sl.mrope_prompt_len > 0 && sl.b_mrope_pos != nil && pso_attn_qk_prep_mrope != nil) {
                        Q4AttnQkPrepMRoPEParams mp{T, start_pos, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, sl.mrope_prompt_len, sl.mrope_delta};
                        [enc setComputePipelineState:pso_attn_qk_prep_mrope];
                        [enc setBuffer:cur_qproj offset:0 atIndex:0];
                        [enc setBuffer:cur_k offset:cur_k_off atIndex:1];
                        [enc setBuffer:cur_v offset:cur_v_off atIndex:2];
                        [enc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
                        [enc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
                        [enc setBuffer:b_attn_q offset:0 atIndex:5];
                        [enc setBuffer:b_attn_gate offset:0 atIndex:6];
                        [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:7];
                        [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:8];
                        [enc setBuffer:sl.b_mrope_pos offset:0 atIndex:9];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:10];
                    } else {
                        Q4AttnQkPrepParams p{T, start_pos, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps};
                        [enc setComputePipelineState:pso_attn_qk_prep];
                        [enc setBuffer:cur_qproj offset:0 atIndex:0];
                        [enc setBuffer:cur_k offset:cur_k_off atIndex:1];
                        [enc setBuffer:cur_v offset:cur_v_off atIndex:2];
                        [enc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
                        [enc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
                        [enc setBuffer:b_attn_q offset:0 atIndex:5];
                        [enc setBuffer:b_attn_gate offset:0 atIndex:6];
                        [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:7];
                        [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:8];
                        [enc setBytes:&p length:sizeof(p) atIndex:9];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(T, Hq + Hkv, 1)
                        threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                }

                uint32_t max_pos = start_pos + T - 1u;
                bool use_sparse = (max_pos + 1u) > budget;

                {
                    Q4QsaPrepParams p{T, start_pos, idx_heads, idx_dim, (uint32_t)cfg.rotary_dim,
                                      compress_ratio, cfg.rope_theta, cfg.rms_norm_eps};
                    if (use_sparse) {
                        [enc setComputePipelineState:pso_qsa_q_prep];
                        [enc setBuffer:cur_idx offset:cur_idx_off atIndex:0];
                        [enc setBuffer:lw.idx_q_norm offset:0 atIndex:1];
                        [enc setBuffer:b_idx_q offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(T, idx_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                    }
                    if (save_verify_snaps && (size_t)lw.full_idx < sl.verify_qsa_tail_snaps.size()) {
                        [enc setComputePipelineState:pso_qsa_k_compress_snaps];
                        [enc setBuffer:cur_idx offset:cur_idx_off atIndex:0];
                        [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                        [enc setBuffer:sl.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                        [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                        [enc setBuffer:sl.verify_qsa_tail_snaps[lw.full_idx] offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                    } else if (T >= compress_ratio && (start_pos % compress_ratio) == 0u && pso_qsa_k_compress_parallel != nil) {
                        uint32_t n_complete = T / compress_ratio;
                        [enc setComputePipelineState:pso_qsa_k_compress_parallel];
                        [enc setBuffer:cur_idx offset:cur_idx_off atIndex:0];
                        [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                        [enc setBuffer:sl.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                        [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(n_complete + 1u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_qsa_k_compress];
                        [enc setBuffer:cur_idx offset:cur_idx_off atIndex:0];
                        [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                        [enc setBuffer:sl.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                        [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                    }
                }

                if (use_sparse) {
                    uint32_t cur_max_groups = (max_pos + 1u) / compress_ratio;
                    {
                        Q4QsaScoreParams p{T, start_pos, cur_max_groups, idx_heads, idx_dim, compress_ratio};
                        [enc setComputePipelineState:pso_qsa_score_groups];
                        [enc setBuffer:b_idx_q offset:0 atIndex:0];
                        [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:1];
                        [enc setBuffer:b_qsa_scores offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((cur_max_groups + 127u) / 128u, T, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    {
                        Q4QsaTopkParams p{T, start_pos, cur_max_groups, compress_ratio, group_budget};
                        [enc setComputePipelineState:pso_qsa_topk_groups];
                        [enc setBuffer:b_qsa_scores offset:0 atIndex:0];
                        [enc setBuffer:b_qsa_sel offset:0 atIndex:1];
                        [enc setBytes:&p length:sizeof(p) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }

                if (HD == 256u && compress_ratio == 4u && Hq == Hkv * 8u) {
                    if (T <= 8u && (start_pos + T) >= 128u) {
                        uint32_t split_k = (T == 1u) ? 16u : 8u;
                        Q4SparseAttnSplitKParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, use_sparse ? 1u : 0u, split_k};
                        [enc setComputePipelineState:pso_sparse_attn_splitk];
                        [enc setBuffer:b_attn_q offset:0 atIndex:0];
                        [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:1];
                        [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:2];
                        [enc setBuffer:b_qsa_sel offset:0 atIndex:3];
                        [enc setBuffer:b_attn_part_o offset:0 atIndex:4];
                        [enc setBuffer:b_attn_part_ml offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(T, Hkv, split_k)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:pso_sparse_attn_splitk_reduce];
                        [enc setBuffer:b_attn_part_o offset:0 atIndex:0];
                        [enc setBuffer:b_attn_part_ml offset:0 atIndex:1];
                        [enc setBuffer:b_attn_gate offset:0 atIndex:2];
                        [enc setBuffer:b_attn_out offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(T, Hq, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (!use_sparse && !disable_tiled_qsa && T >= 32u && pso_flash_attn_dense_mpp != nil) {
                        Q4SparseAttnParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, 0u};
                        [enc setComputePipelineState:pso_flash_attn_dense_mpp];
                        [enc setBuffer:b_attn_q offset:0 atIndex:0];
                        [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                        [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:2];
                        [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:3];
                        [enc setBuffer:b_attn_out offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((T + 31u) / 32u, Hq, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        Q4SparseAttnParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, use_sparse ? 1u : 0u};
                        [enc setComputePipelineState:pso_sparse_attn_prefill_gqa8];
                        [enc setBuffer:b_attn_q offset:0 atIndex:0];
                        [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                        [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:2];
                        [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:3];
                        [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                        [enc setBuffer:b_attn_out offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(T, Hkv, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    Q4SparseAttnParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, use_sparse ? 1u : 0u};
                    [enc setComputePipelineState:pso_sparse_attn];
                    [enc setBuffer:b_attn_q offset:0 atIndex:0];
                    [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                    [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:2];
                    [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:3];
                    [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                    [enc setBuffer:b_attn_out offset:0 atIndex:5];
                    [enc setBytes:&p length:sizeof(p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(T, Hq, 1)
                        threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                }
                }
                prof_mark(kProfFullAttn);

                encode_linear(enc, b_attn_out, 0, lw.attn_o_proj, b_sub_out, 0, nil, 0, T, D, q_dim, false);
                prof_mark(kProfFullProj);
            }

            // 4. Attention HC inject (fused with MLP HC RMSNorm!)
            encode_hc_inject(enc, cfg, T, lw.mlp_hc.hc_norm);

            // 5. MLP HC pre-mix
            encode_hc_pre(enc, cfg, lw.mlp_hc, T, true);
            prof_mark(kProfHC);

            // 6. Sparse MoE (256 NVFP4 or Q2_G32_SYM_FP8 experts, top-8) + Gated Shared Expert
            encode_linear(enc, b_mixed, 0, lw.moe_gate, b_router_logits, 0, nil, 0, T, E, D, false);
            const bool do_router_prune = (prune_k > 0u && prune_k < K && prune_limit > 0u);
            if (do_router_prune) {
                Q4MoeRouterPruneParams p{E, K, cfg.norm_topk_prob ? 1u : 0u, prune_k, prune_limit};
                [enc setComputePipelineState:pso_moe_router_prefill_prune];
                [enc setBuffer:b_router_logits offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                Q4MoeRouterParams p{E, K, cfg.norm_topk_prob ? 1u : 0u};
                [enc setComputePipelineState:pso_moe_router];
                [enc setBuffer:b_router_logits offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            const bool use_expert_pool = (expert_pool != nullptr && expert_pool->has_peer_for_layer(l));
            const bool use_fused_shared_t1 =
                (!use_expert_pool && T >= 1u && T <= 8u && !lw.moe_cold && sh_inter <= 512u && (sh_inter & 3u) == 0u && (D & 3u) == 0u &&
                 !lw.shared_gate_proj.is_nvfp4 && !lw.shared_up_proj.is_nvfp4 && !lw.shared_down_proj.is_nvfp4 &&
                 !lw.shared_expert_gate.is_fp8 && !lw.shared_expert_gate.is_nvfp4 &&
                 (lw.shared_gate_proj.is_fp8 == lw.shared_up_proj.is_fp8));
            auto encode_shared_expert = [&](id<MTLComputeCommandEncoder> e_sh) {
                if (use_fused_shared_t1) {
                    Q4HcDownParams gp{sh_inter, D, 1.0f, T};
                    if (lw.shared_gate_proj.is_fp8) {
                        [e_sh setComputePipelineState:pso_shared_gate_up_swiglu_fp8];
                        [e_sh setBuffer:b_mixed offset:0 atIndex:0];
                        [e_sh setBuffer:lw.shared_gate_proj.w offset:0 atIndex:1];
                        [e_sh setBuffer:lw.shared_gate_proj.w_sc offset:0 atIndex:2];
                        [e_sh setBuffer:lw.shared_up_proj.w offset:0 atIndex:3];
                        [e_sh setBuffer:lw.shared_up_proj.w_sc offset:0 atIndex:4];
                        [e_sh setBuffer:lw.shared_expert_gate.w offset:0 atIndex:5];
                        [e_sh setBuffer:b_shared_gate offset:0 atIndex:6];
                        [e_sh setBuffer:b_shared_glogit offset:0 atIndex:7];
                        [e_sh setBytes:&gp length:sizeof(gp) atIndex:8];
                    } else {
                        [e_sh setComputePipelineState:pso_shared_gate_up_swiglu_bf16];
                        [e_sh setBuffer:b_mixed offset:0 atIndex:0];
                        [e_sh setBuffer:lw.shared_gate_proj.w offset:0 atIndex:1];
                        [e_sh setBuffer:lw.shared_up_proj.w offset:0 atIndex:2];
                        [e_sh setBuffer:lw.shared_expert_gate.w offset:0 atIndex:3];
                        [e_sh setBuffer:b_shared_gate offset:0 atIndex:4];
                        [e_sh setBuffer:b_shared_glogit offset:0 atIndex:5];
                        [e_sh setBytes:&gp length:sizeof(gp) atIndex:6];
                    }
                    [e_sh dispatchThreadgroups:MTLSizeMake(sh_inter + 1u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    Q4HcDownParams dp{D, sh_inter, 1.0f, T};
                    if (lw.shared_down_proj.is_fp8) {
                        [e_sh setComputePipelineState:pso_shared_down_add_fp8];
                        [e_sh setBuffer:b_shared_gate offset:0 atIndex:0];
                        [e_sh setBuffer:lw.shared_down_proj.w offset:0 atIndex:1];
                        [e_sh setBuffer:lw.shared_down_proj.w_sc offset:0 atIndex:2];
                        [e_sh setBuffer:b_shared_glogit offset:0 atIndex:3];
                        [e_sh setBuffer:b_sub_out offset:0 atIndex:4];
                        [e_sh setBytes:&dp length:sizeof(dp) atIndex:5];
                    } else {
                        [e_sh setComputePipelineState:pso_shared_down_add_bf16];
                        [e_sh setBuffer:b_shared_gate offset:0 atIndex:0];
                        [e_sh setBuffer:lw.shared_down_proj.w offset:0 atIndex:1];
                        [e_sh setBuffer:b_shared_glogit offset:0 atIndex:2];
                        [e_sh setBuffer:b_sub_out offset:0 atIndex:3];
                        [e_sh setBytes:&dp length:sizeof(dp) atIndex:4];
                    }
                    [e_sh dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                encode_linear(e_sh, b_mixed, 0, lw.shared_gate_proj, b_shared_gate, 0, nil, 0, T, sh_inter, D, false);
                encode_linear(e_sh, b_mixed, 0, lw.shared_up_proj, b_shared_up, 0, nil, 0, T, sh_inter, D, false);
                {
                    uint32_t n = T * sh_inter;
                    Q4ElemParams p{n};
                    [e_sh setComputePipelineState:pso_swiglu];
                    [e_sh setBuffer:b_shared_gate offset:0 atIndex:0];
                    [e_sh setBuffer:b_shared_up offset:0 atIndex:1];
                    [e_sh setBuffer:b_shared_gate offset:0 atIndex:2];
                    [e_sh setBytes:&p length:sizeof(p) atIndex:3];
                    [e_sh dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encode_linear(e_sh, b_shared_gate, 0, lw.shared_down_proj, b_shared_out, 0, nil, 0, T, D, sh_inter, false);
                encode_linear(e_sh, b_mixed, 0, lw.shared_expert_gate, b_shared_glogit, 0, nil, 0, T, 1u, D, false);
            };

            const bool moe_is_q = lw.moe_is_q2 || lw.moe_is_q3;
            const bool moe_is_fp8 = lw.moe_is_fp8;
            id<MTLComputePipelineState> pso_moe_gu = moe_is_fp8 ? pso_moe_fp8_gate_up : (lw.moe_is_q3 ? pso_moe_q3_gate_up : (lw.moe_is_q2 ? pso_moe_q2_gate_up : pso_moe_nvfp4_gate_up_2row));
            id<MTLComputePipelineState> pso_moe_dn = moe_is_fp8 ? pso_moe_fp8_down : (lw.moe_is_q3 ? pso_moe_q3_down : (lw.moe_is_q2 ? pso_moe_q2_down : pso_moe_nvfp4_down_2row));
            const uint32_t moe_gu_tiles = (moe_is_q || moe_is_fp8) ? ((inter + 3u) / 4u) : ((inter + 7u) / 8u);
            const uint32_t moe_dn_tiles = (moe_is_q || moe_is_fp8) ? ((D + 3u) / 4u) : ((D + 7u) / 8u);
            bool shared_dispatched = false;
            bool remote_moe_ok = false;
            if (use_expert_pool) {
                [enc endEncoding];
                commit_and_wait(cb);
                uint64_t pool_seq = expert_pool->submit_async(
                    l,
                    static_cast<int>(T),
                    static_cast<int>(K),
                    static_cast<const uint16_t*>(b_mixed.contents),
                    static_cast<const int32_t*>(b_topk_ids.contents),
                    static_cast<const float*>(b_topk_weights.contents));
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                encode_shared_expert(enc);
                [enc endEncoding];
                [cb commit];
                shared_dispatched = true;
                remote_moe_ok = expert_pool->await_or_fallback(
                    pool_seq,
                    static_cast<uint16_t*>(b_sub_out.contents),
                    expert_pool_deadline_ms);
                [cb waitUntilCompleted];
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }
            if (remote_moe_ok) {
                prof_mark(kProfMoE);
            } else if (lw.moe_cold) {
                // Flush router outputs to host, stage missing experts via LRU pool + pread(), then run MoE.
                [enc endEncoding];
                commit_and_wait(cb);
                check_cold_mtlio_status();
                if (prof) {
                    auto now = std::chrono::steady_clock::now();
                    prof_attn_hc_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                    t_stage = now;
                }

                const int32_t* h_topk = static_cast<const int32_t*>(b_topk_ids.contents);
                const uint32_t tk_total = T * K;
                std::vector<uint8_t> seen(E, 0u);
                std::vector<int32_t> unique_experts;
                unique_experts.reserve(std::min<uint32_t>(tk_total, E));
                for (uint32_t i = 0u; i < tk_total; ++i) {
                    int32_t eid = h_topk[i];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < E && !seen[static_cast<size_t>(eid)]) {
                        seen[static_cast<size_t>(eid)] = 1u;
                        unique_experts.push_back(eid);
                    }
                }

                auto load_misses = [&](const std::vector<std::pair<int, int>>& misses) {
                    auto tio0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (prof) prof_cold_misses += misses.size();
                    if (misses.size() == 1u) {
                        load_cold_expert_into_slot(lw, misses[0].first, misses[0].second);
                    } else if (misses.size() > 1u) {
                        const auto* miss_ptr = misses.data();
                        std::mutex err_mu;
                        std::exception_ptr io_err = nullptr;
                        std::mutex* err_mu_ptr = &err_mu;
                        std::exception_ptr* io_err_ptr = &io_err;
                        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                        dispatch_apply(misses.size(), q, ^(size_t mi) {
                            try {
                                load_cold_expert_into_slot(lw, miss_ptr[mi].first, miss_ptr[mi].second);
                            } catch (...) {
                                std::lock_guard<std::mutex> lk(*err_mu_ptr);
                                if (!*io_err_ptr) *io_err_ptr = std::current_exception();
                            }
                        });
                        if (io_err) std::rethrow_exception(io_err);
                    }
                    if (prof) {
                        prof_cold_pread_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();
                    }
                };

                std::vector<int> wave_slots;
                std::vector<std::pair<int, int>> misses;
                std::vector<int32_t> e_to_slot(E, -1);
                int32_t* h_pool_ids = static_cast<int32_t*>(b_topk_pool_ids.contents);
                const size_t wave_cap = static_cast<size_t>(std::max(1, cold_pool_slots));

                bool is_decode_like = !cold_prefill_context && (T <= 8u);
                if (multi_seg) {
                    uint32_t max_slen = 0u;
                    for (uint32_t b = 0u; b < eff_segs; ++b) {
                        max_slen = std::max(max_slen, seg_len_fn(b));
                    }
                    is_decode_like = !cold_prefill_context && (max_slen <= 8u);
                }
                if (!is_decode_like && cold_lru.is_cold_start()) {
                    cold_lru.record_cold_prefill_hits(l, h_topk, static_cast<int>(tk_total));
                } else if (is_decode_like) {
                    if (cold_lru.has_pending_prefill_warmup()) {
                        auto seeded = cold_lru.apply_cold_prefill_warmup(std::min(cold_pool_slots, 32));
                        for (const auto& sp : seeded) {
                            if (sp.first.layer < layers.size() &&
                                sp.first.expert < layers[sp.first.layer].cold_experts.size()) {
                                load_cold_expert_into_slot(layers[sp.first.layer], static_cast<int>(sp.first.expert), sp.second);
                            }
                        }
                    }
                    cold_lru.on_decode_step();
                    maybe_checkpoint_freq_profile();
                }

                if (unique_experts.size() <= wave_cap) {
                    cold_lru.prepare_batch(l, unique_experts.data(), static_cast<int>(unique_experts.size()), wave_slots, misses, is_decode_like);
                    if (prof) {
                        auto now = std::chrono::steady_clock::now();
                        prof_cold_lru_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                    }
                    uint64_t mtlio_wait_val = 0ull;
                    if (!misses.empty() && cold_mtlio_active && misses.size() <= 32u) {
                        auto tio0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (prof) prof_cold_misses += misses.size();
                        mtlio_wait_val = submit_cold_misses_mtlio(lw, misses);
                        if (prof) {
                            prof_cold_pread_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();
                        }
                        id<MTLCommandBuffer> cb_sh = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc_sh = [cb_sh computeCommandEncoder];
                        encode_shared_expert(enc_sh);
                        [enc_sh endEncoding];
                        [cb_sh commit];
                        shared_dispatched = true;
                    } else {
                        if (!misses.empty()) {
                            id<MTLCommandBuffer> cb_sh = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc_sh = [cb_sh computeCommandEncoder];
                            encode_shared_expert(enc_sh);
                            [enc_sh endEncoding];
                            [cb_sh commit];
                            shared_dispatched = true;
                        }
                        load_misses(misses);
                    }
                    if (prof) t_stage = std::chrono::steady_clock::now();
                    for (size_t i = 0; i < unique_experts.size(); ++i) {
                        e_to_slot[static_cast<size_t>(unique_experts[i])] = wave_slots[i];
                    }
                    for (uint32_t i = 0u; i < tk_total; ++i) {
                        int32_t eid = h_topk[i];
                        h_pool_ids[i] = (eid >= 0 && static_cast<uint32_t>(eid) < E) ? e_to_slot[static_cast<size_t>(eid)] : -1;
                    }

                    cb = [queue commandBuffer];
                    if (mtlio_wait_val != 0ull) {
                        [cb encodeWaitForEvent:cold_mtlio_event value:mtlio_wait_val];
                    }
                    enc = [cb computeCommandEncoder];
                    Q4MoeNvfp4Params p{D, inter, K, static_cast<uint32_t>(cold_pool_slots)};
                    [enc setComputePipelineState:pso_moe_gu];
                    [enc setBuffer:b_mixed offset:0 atIndex:0];
                    [enc setBuffer:b_topk_pool_ids offset:0 atIndex:1];
                    [enc setBuffer:pool_w_gate offset:0 atIndex:2];
                    [enc setBuffer:pool_w_gate_sc offset:0 atIndex:3];
                    [enc setBuffer:pool_w_gate_gs offset:0 atIndex:4];
                    [enc setBuffer:pool_w_up offset:0 atIndex:5];
                    [enc setBuffer:pool_w_up_sc offset:0 atIndex:6];
                    [enc setBuffer:pool_w_up_gs offset:0 atIndex:7];
                    [enc setBuffer:b_moe_act offset:0 atIndex:8];
                    [enc setBytes:&p length:sizeof(p) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(T * K, moe_gu_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_dn];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_topk_pool_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:pool_w_down offset:0 atIndex:3];
                    [enc setBuffer:pool_w_down_sc offset:0 atIndex:4];
                    [enc setBuffer:pool_w_down_gs offset:0 atIndex:5];
                    [enc setBuffer:b_sub_out offset:0 atIndex:6];
                    [enc setBytes:&p length:sizeof(p) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, moe_dn_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    // Multi-wave fallback when pool capacity < unique experts in a prefill chunk
                    bool first_wave = true;
                    for (size_t w_off = 0; w_off < unique_experts.size(); w_off += wave_cap) {
                        size_t w_cnt = std::min(wave_cap, unique_experts.size() - w_off);
                        bool last_wave = (w_off + w_cnt >= unique_experts.size());
                        cold_lru.prepare_batch(l, unique_experts.data() + w_off, static_cast<int>(w_cnt), wave_slots, misses, is_decode_like);
                        if (prof) {
                            auto now = std::chrono::steady_clock::now();
                            prof_cold_lru_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                        }
                        uint64_t wave_io_val = 0ull;
                        if (!misses.empty() && cold_mtlio_active && misses.size() <= 32u) {
                            auto tio0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                            if (prof) prof_cold_misses += misses.size();
                            wave_io_val = submit_cold_misses_mtlio(lw, misses);
                            if (prof) {
                                prof_cold_pread_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();
                            }
                        } else {
                            load_misses(misses);
                        }
                        if (prof) t_stage = std::chrono::steady_clock::now();
                        std::fill(e_to_slot.begin(), e_to_slot.end(), -1);
                        for (size_t i = 0; i < w_cnt; ++i) {
                            e_to_slot[static_cast<size_t>(unique_experts[w_off + i])] = wave_slots[i];
                        }
                        for (uint32_t i = 0u; i < tk_total; ++i) {
                            int32_t eid = h_topk[i];
                            h_pool_ids[i] = (eid >= 0 && static_cast<uint32_t>(eid) < E) ? e_to_slot[static_cast<size_t>(eid)] : -1;
                        }

                        cb = [queue commandBuffer];
                        if (wave_io_val != 0ull) {
                            [cb encodeWaitForEvent:cold_mtlio_event value:wave_io_val];
                        }
                        enc = [cb computeCommandEncoder];
                        Q4MoeNvfp4Params p{D, inter, K, static_cast<uint32_t>(cold_pool_slots)};
                        [enc setComputePipelineState:pso_moe_gu];
                        [enc setBuffer:b_mixed offset:0 atIndex:0];
                        [enc setBuffer:b_topk_pool_ids offset:0 atIndex:1];
                        [enc setBuffer:pool_w_gate offset:0 atIndex:2];
                        [enc setBuffer:pool_w_gate_sc offset:0 atIndex:3];
                        [enc setBuffer:pool_w_gate_gs offset:0 atIndex:4];
                        [enc setBuffer:pool_w_up offset:0 atIndex:5];
                        [enc setBuffer:pool_w_up_sc offset:0 atIndex:6];
                        [enc setBuffer:pool_w_up_gs offset:0 atIndex:7];
                        [enc setBuffer:b_moe_act offset:0 atIndex:8];
                        [enc setBytes:&p length:sizeof(p) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(T * K, moe_gu_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        id<MTLBuffer> wave_out = first_wave ? b_sub_out : b_sub_out_wave;
                        [enc setComputePipelineState:pso_moe_dn];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_topk_pool_ids offset:0 atIndex:1];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                        [enc setBuffer:pool_w_down offset:0 atIndex:3];
                        [enc setBuffer:pool_w_down_sc offset:0 atIndex:4];
                        [enc setBuffer:pool_w_down_gs offset:0 atIndex:5];
                        [enc setBuffer:wave_out offset:0 atIndex:6];
                        [enc setBytes:&p length:sizeof(p) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(T, moe_dn_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        if (!first_wave) {
                            uint32_t n_out = T * D;
                            Q4ElemParams ep{n_out};
                            [enc setComputePipelineState:pso_bf16_add_inplace];
                            [enc setBuffer:b_sub_out offset:0 atIndex:0];
                            [enc setBuffer:b_sub_out_wave offset:0 atIndex:1];
                            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((n_out + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        first_wave = false;
                        if (!last_wave) {
                            [enc endEncoding];
                            commit_and_wait(cb);
                            check_cold_mtlio_status();
                            if (prof) {
                                auto now = std::chrono::steady_clock::now();
                                prof_moe_shared_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                                t_stage = now;
                            }
                        }
                    }
                }
            } else if ((T > 64u || (T >= 16u && moe_is_q)) && E <= 256u && (D % 512u) == 0u && (inter % 512u) == 0u &&
                       (!moe_is_q || (D % 1024u) == 0u) && b_moe_down_tmp != nil) {
                Q4MoeGroupSortParams sp{T, K, E};
                [enc setComputePipelineState:pso_moe_group_sort];
                [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                [enc setBuffer:b_moe_expert_off offset:0 atIndex:1];
                [enc setBuffer:b_moe_expert_cnt offset:0 atIndex:2];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                Q4MoeNvfp4Params p{D, inter, K, E};
                const bool use_mpp64 = moe_is_fp8
                    ? (pso_moe_fp8_gate_up_mpp64 != nil && pso_moe_fp8_down_mpp64 != nil && (D % 64u) == 0u && (inter % 64u) == 0u)
                    : (lw.moe_is_q3
                        ? (pso_moe_q3_gate_up_mpp64 != nil && pso_moe_q3_down_mpp64 != nil && (D % 64u) == 0u && (inter % 64u) == 0u)
                        : (lw.moe_is_q2
                            ? (pso_moe_q2_gate_up_mpp64 != nil && pso_moe_q2_down_mpp64 != nil && (D % 64u) == 0u && (inter % 64u) == 0u)
                            : (pso_moe_nvfp4_gate_up_mpp64 != nil && pso_moe_nvfp4_down_mpp64 != nil && (D % 64u) == 0u && (inter % 64u) == 0u)));
                id<MTLComputePipelineState> pso_gu_grp = use_mpp64
                    ? (moe_is_fp8 ? pso_moe_fp8_gate_up_mpp64 : (lw.moe_is_q3 ? pso_moe_q3_gate_up_mpp64 : (lw.moe_is_q2 ? pso_moe_q2_gate_up_mpp64 : pso_moe_nvfp4_gate_up_mpp64)))
                    : (moe_is_fp8 ? pso_moe_fp8_gate_up_grouped : (lw.moe_is_q3 ? pso_moe_q3_gate_up_grouped : (lw.moe_is_q2 ? pso_moe_q2_gate_up_grouped : pso_moe_nvfp4_gate_up_grouped)));
                id<MTLComputePipelineState> pso_dn_grp = use_mpp64
                    ? (moe_is_fp8 ? pso_moe_fp8_down_mpp64 : (lw.moe_is_q3 ? pso_moe_q3_down_mpp64 : (lw.moe_is_q2 ? pso_moe_q2_down_mpp64 : pso_moe_nvfp4_down_mpp64)))
                    : (moe_is_fp8 ? pso_moe_fp8_down_grouped : (lw.moe_is_q3 ? pso_moe_q3_down_grouped : (lw.moe_is_q2 ? pso_moe_q2_down_grouped : pso_moe_nvfp4_down_grouped)));
                uint32_t gu_y = use_mpp64 ? ((inter + 63u) / 64u) : ((moe_is_q || moe_is_fp8) ? ((inter + 3u) / 4u) : ((inter + 7u) / 8u));
                uint32_t dn_y = use_mpp64 ? ((D + 63u) / 64u) : ((moe_is_q || moe_is_fp8) ? ((D + 3u) / 4u) : ((D + 7u) / 8u));

                [enc setComputePipelineState:pso_gu_grp];
                [enc setBuffer:b_mixed offset:0 atIndex:0];
                [enc setBuffer:b_moe_expert_off offset:0 atIndex:1];
                [enc setBuffer:b_moe_expert_cnt offset:0 atIndex:2];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                [enc setBuffer:lw.w_gate offset:0 atIndex:4];
                [enc setBuffer:lw.w_gate_sc offset:0 atIndex:5];
                [enc setBuffer:lw.w_gate_gs offset:0 atIndex:6];
                [enc setBuffer:lw.w_up offset:0 atIndex:7];
                [enc setBuffer:lw.w_up_sc offset:0 atIndex:8];
                [enc setBuffer:lw.w_up_gs offset:0 atIndex:9];
                [enc setBuffer:b_moe_act offset:0 atIndex:10];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(E, gu_y, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_dn_grp];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_moe_expert_off offset:0 atIndex:1];
                [enc setBuffer:b_moe_expert_cnt offset:0 atIndex:2];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                [enc setBuffer:b_topk_weights offset:0 atIndex:4];
                [enc setBuffer:lw.w_down offset:0 atIndex:5];
                [enc setBuffer:lw.w_down_sc offset:0 atIndex:6];
                [enc setBuffer:lw.w_down_gs offset:0 atIndex:7];
                [enc setBuffer:b_moe_down_tmp offset:0 atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(E, dn_y, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                Q4MoeDownReduceParams rp{T, D, K};
                if (do_router_prune) {
                    [enc setComputePipelineState:pso_moe_down_reduce_masked];
                    [enc setBuffer:b_moe_down_tmp offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_sub_out offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                } else {
                    [enc setComputePipelineState:pso_moe_down_reduce];
                    [enc setBuffer:b_moe_down_tmp offset:0 atIndex:0];
                    [enc setBuffer:b_sub_out offset:0 atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                }
                [enc dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                prof_mark(kProfMoE);
            } else if (T >= 2u && T <= 64u && E <= 256u && b_moe_down_tmp != nil &&
                       b_moe_active_experts != nil && pso_moe_group_sort_active != nil &&
                       ((!moe_is_q && !moe_is_fp8 && pso_moe_nvfp4_gate_up_dedup != nil && pso_moe_nvfp4_down_dedup != nil) ||
                        (moe_is_fp8 && pso_moe_fp8_gate_up_dedup != nil && pso_moe_fp8_down_dedup != nil) ||
                        (lw.moe_is_q3 && (D % 1024u) == 0u && inter == 512u &&
                         pso_moe_q3_gate_up_dedup != nil && pso_moe_q3_down_dedup != nil))) {
                uint32_t gu_y = (inter + 3u) / 4u;
                uint32_t dn_y = (D + 15u) / 16u;
                Q4MoeGroupSortActiveParams sp{T, K, E, gu_y, dn_y};
                [enc setComputePipelineState:pso_moe_group_sort_active];
                [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                [enc setBuffer:b_moe_expert_off offset:0 atIndex:1];
                [enc setBuffer:b_moe_expert_cnt offset:0 atIndex:2];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                [enc setBuffer:b_moe_active_experts offset:0 atIndex:4];
                [enc setBuffer:b_moe_indirect_gu offset:0 atIndex:5];
                [enc setBuffer:b_moe_indirect_dn offset:0 atIndex:6];
                [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                Q4MoeNvfp4Params p{D, inter, K, E};
                id<MTLComputePipelineState> pso_gu_dd = moe_is_fp8 ? pso_moe_fp8_gate_up_dedup : (lw.moe_is_q3 ? pso_moe_q3_gate_up_dedup : pso_moe_nvfp4_gate_up_dedup);
                id<MTLComputePipelineState> pso_dn_dd = moe_is_fp8 ? pso_moe_fp8_down_dedup : (lw.moe_is_q3 ? pso_moe_q3_down_dedup : pso_moe_nvfp4_down_dedup);
                [enc setComputePipelineState:pso_gu_dd];
                [enc setBuffer:b_mixed offset:0 atIndex:0];
                [enc setBuffer:b_moe_active_experts offset:0 atIndex:1];
                [enc setBuffer:b_moe_expert_off offset:0 atIndex:2];
                [enc setBuffer:b_moe_expert_cnt offset:0 atIndex:3];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:4];
                [enc setBuffer:lw.w_gate offset:0 atIndex:5];
                [enc setBuffer:lw.w_gate_sc offset:0 atIndex:6];
                [enc setBuffer:lw.w_gate_gs offset:0 atIndex:7];
                [enc setBuffer:lw.w_up offset:0 atIndex:8];
                [enc setBuffer:lw.w_up_sc offset:0 atIndex:9];
                [enc setBuffer:lw.w_up_gs offset:0 atIndex:10];
                [enc setBuffer:b_moe_act offset:0 atIndex:11];
                [enc setBytes:&p length:sizeof(p) atIndex:12];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_gu
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_dn_dd];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_moe_active_experts offset:0 atIndex:1];
                [enc setBuffer:b_moe_expert_off offset:0 atIndex:2];
                [enc setBuffer:b_moe_expert_cnt offset:0 atIndex:3];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:4];
                [enc setBuffer:b_topk_weights offset:0 atIndex:5];
                [enc setBuffer:lw.w_down offset:0 atIndex:6];
                [enc setBuffer:lw.w_down_sc offset:0 atIndex:7];
                [enc setBuffer:lw.w_down_gs offset:0 atIndex:8];
                [enc setBuffer:b_moe_down_tmp offset:0 atIndex:9];
                [enc setBytes:&p length:sizeof(p) atIndex:10];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_dn
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                Q4MoeDownReduceParams rp{T, D, K};
                if (do_router_prune) {
                    [enc setComputePipelineState:pso_moe_down_reduce_masked];
                    [enc setBuffer:b_moe_down_tmp offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_sub_out offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                } else {
                    [enc setComputePipelineState:pso_moe_down_reduce];
                    [enc setBuffer:b_moe_down_tmp offset:0 atIndex:0];
                    [enc setBuffer:b_sub_out offset:0 atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                }
                [enc dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                prof_mark(kProfMoE);
            } else if (T == 1u && moe_is_fp8 && D <= 2048u && inter <= 512u && K <= 8u &&
                       pso_moe_fp8_gate_up_t1 != nil && pso_moe_fp8_down_t1 != nil) {
                Q4MoeNvfp4Params p{D, inter, K, E};
                [enc setComputePipelineState:pso_moe_fp8_gate_up_t1];
                [enc setBuffer:b_mixed offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:lw.w_gate offset:0 atIndex:2];
                [enc setBuffer:lw.w_gate_sc offset:0 atIndex:3];
                [enc setBuffer:lw.w_gate_gs offset:0 atIndex:4];
                [enc setBuffer:lw.w_up offset:0 atIndex:5];
                [enc setBuffer:lw.w_up_sc offset:0 atIndex:6];
                [enc setBuffer:lw.w_up_gs offset:0 atIndex:7];
                [enc setBuffer:b_moe_act offset:0 atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(K, (inter + 7u) / 8u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_fp8_down_t1];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                [enc setBuffer:lw.w_down offset:0 atIndex:3];
                [enc setBuffer:lw.w_down_sc offset:0 atIndex:4];
                [enc setBuffer:lw.w_down_gs offset:0 atIndex:5];
                [enc setBuffer:b_sub_out offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, (D + 7u) / 8u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                prof_mark(kProfMoE);
            } else if (T == 1u && lw.moe_is_q3 && D <= 2048u && inter == 512u && K <= 8u &&
                       pso_moe_q3_gate_up_t1 != nil && pso_moe_q3_down_t1 != nil) {
                Q4MoeNvfp4Params p{D, inter, K, E};
                [enc setComputePipelineState:pso_moe_q3_gate_up_t1];
                [enc setBuffer:b_mixed offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:lw.w_gate offset:0 atIndex:2];
                [enc setBuffer:lw.w_gate_sc offset:0 atIndex:3];
                [enc setBuffer:lw.w_gate_gs offset:0 atIndex:4];
                [enc setBuffer:lw.w_up offset:0 atIndex:5];
                [enc setBuffer:lw.w_up_sc offset:0 atIndex:6];
                [enc setBuffer:lw.w_up_gs offset:0 atIndex:7];
                [enc setBuffer:b_moe_act offset:0 atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(K, (inter + 3u) / 4u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_q3_down_t1];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                [enc setBuffer:lw.w_down offset:0 atIndex:3];
                [enc setBuffer:lw.w_down_sc offset:0 atIndex:4];
                [enc setBuffer:lw.w_down_gs offset:0 atIndex:5];
                [enc setBuffer:b_sub_out offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, (D + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                prof_mark(kProfMoE);
            } else if (T == 1u && !moe_is_q && !moe_is_fp8 && D <= 2048u && inter <= 512u && K <= 8u) {
                Q4MoeNvfp4Params p{D, inter, K, E};
                [enc setComputePipelineState:pso_moe_nvfp4_gate_up_t1];
                [enc setBuffer:b_mixed offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:lw.w_gate offset:0 atIndex:2];
                [enc setBuffer:lw.w_gate_sc offset:0 atIndex:3];
                [enc setBuffer:lw.w_gate_gs offset:0 atIndex:4];
                [enc setBuffer:lw.w_up offset:0 atIndex:5];
                [enc setBuffer:lw.w_up_sc offset:0 atIndex:6];
                [enc setBuffer:lw.w_up_gs offset:0 atIndex:7];
                [enc setBuffer:b_moe_act offset:0 atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(K, (inter + 3u) / 4u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_nvfp4_down_t1];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                [enc setBuffer:lw.w_down offset:0 atIndex:3];
                [enc setBuffer:lw.w_down_sc offset:0 atIndex:4];
                [enc setBuffer:lw.w_down_gs offset:0 atIndex:5];
                [enc setBuffer:b_sub_out offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, (D + 3u) / 4u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                prof_mark(kProfMoE);
            } else {
                Q4MoeNvfp4Params p{D, inter, K, E};
                [enc setComputePipelineState:pso_moe_gu];
                [enc setBuffer:b_mixed offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:lw.w_gate offset:0 atIndex:2];
                [enc setBuffer:lw.w_gate_sc offset:0 atIndex:3];
                [enc setBuffer:lw.w_gate_gs offset:0 atIndex:4];
                [enc setBuffer:lw.w_up offset:0 atIndex:5];
                [enc setBuffer:lw.w_up_sc offset:0 atIndex:6];
                [enc setBuffer:lw.w_up_gs offset:0 atIndex:7];
                [enc setBuffer:b_moe_act offset:0 atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(T * K, moe_gu_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_dn];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                [enc setBuffer:lw.w_down offset:0 atIndex:3];
                [enc setBuffer:lw.w_down_sc offset:0 atIndex:4];
                [enc setBuffer:lw.w_down_gs offset:0 atIndex:5];
                [enc setBuffer:b_sub_out offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, moe_dn_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                prof_mark(kProfMoE);
            }

            // Shared expert (skipped here if already dispatched in parallel with Cold-MoE pread)
            if (!shared_dispatched) {
                encode_shared_expert(enc);
            }
            if (!use_fused_shared_t1) {
                uint32_t n = T * D;
                Q4AddGatedSharedParams p{T, D};
                [enc setComputePipelineState:pso_add_gated_shared];
                [enc setBuffer:b_sub_out offset:0 atIndex:0];
                [enc setBuffer:b_shared_out offset:0 atIndex:1];
                [enc setBuffer:b_shared_glogit offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            prof_mark(kProfShared);

            // 7. MLP HC inject (fused with next layer's Attn HC RMSNorm or final HC RMSNorm!)
            id<MTLBuffer> next_norm = nil;
            if (l + 1 < end_l) {
                if (!layers[l + 1].ple.present) next_norm = layers[l + 1].attn_hc.hc_norm;
            } else if (allow_exit_norm_fusion) {
                if (end_l < cfg.num_hidden_layers) {
                    if (!layers[end_l].ple.present) next_norm = layers[end_l].attn_hc.hc_norm;
                } else {
                    next_norm = final_hc.hc_norm;
                }
            }
            encode_hc_inject(enc, cfg, T, next_norm);
            if (df2_loaded && b_aux_taps != nil && df2_tap_mode != 1 &&
                (size_t)aux_tok_offset + (size_t)T <= (size_t)df2_aux_stride) {
                for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                    if (df2_target_layer_ids[ti] == l) {
                        uint32_t n_m = T * D;
                        Q4HcParams mp{T, hc, D};
                        size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_tok_offset) * (size_t)D * sizeof(uint16_t);
                        [enc setComputePipelineState:pso_hc_mean];
                        [enc setBuffer:b_hyper offset:0 atIndex:0];
                        [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n_m + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        break;
                    }
                }
            }
            prof_mark(kProfHC);
            if (prof && lw.moe_cold) {
                [enc endEncoding];
                commit_and_wait(cb);
                check_cold_mtlio_status();
                auto now = std::chrono::steady_clock::now();
                prof_moe_shared_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                t_stage = now;
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }
        }
        }; // end run_layer_range

        if (!loop_host.active()) {
            run_layer_range(0, cfg.num_hidden_layers, true);
        } else {
            const int cs = loop_host.cfg.core_start;
            const int ce = loop_host.cfg.core_end;
            const int eff_T = loop_host.effective_passes;
            const bool use_adapt = loop_host.adaptive;
            const uint32_t sd_elems = T * hc_D;

            std::vector<LoopSegDesc> active_segs;
            if (multi_seg) {
                active_segs.reserve(eff_segs);
                for (uint32_t b = 0u; b < eff_segs; ++b) {
                    active_segs.push_back({seg_slots[b], (uint32_t)seg_positions[b], seg_off_fn(b), seg_len_fn(b)});
                }
            } else {
                active_segs.push_back({slot_id, start_pos, 0u, T});
            }

            // 1. Prelude L0..cs-1 (materialize clean HC streams)
            run_layer_range(0, cs, false);
            hc_next_norm_fused = false;

            // Copy anchor_h and snapshot pre-Pass-0 core cache
            encode_copy_bf16(enc, b_hyper, 0, b_loop_anchor, 0, sd_elems);
            encode_loop_cache_xfer(cb, enc, cfg, /*is_restore=*/false, /*use_p1_snap=*/false, /*include_kv=*/false, active_segs);

            // 2. Core Pass 0 (cs..ce-1)
            run_layer_range(cs, ce, false);
            hc_next_norm_fused = false;

            std::vector<uint8_t> done1(T, 0u), done2(T, 0u);
            bool run_extra = true;

            if (use_adapt) {
                encode_loop_syndrome(enc, T, b_hyper, b_loop_syndrome);
                [enc endEncoding];
                commit_and_wait(cb);
                const float* syn1 = static_cast<const float*>(b_loop_syndrome.contents);
                bool all_done1 = true;
                for (uint32_t t = 0u; t < T; ++t) {
                    if (syn1[t] <= loop_host.cfg.tau_p1) {
                        done1[t] = 1u;
                    } else {
                        all_done1 = false;
                    }
                }
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                if (all_done1) {
                    for (uint32_t t = 0u; t < T; ++t) loop_stats.record(1);
                    run_extra = false;
                } else {
                    encode_copy_bf16(enc, b_hyper, 0, b_loop_out_adapt, 0, sd_elems);
                }
            }

            if (run_extra) {
                encode_copy_bf16(enc, b_hyper, 0, b_loop_s_prev, 0, sd_elems);
                // Snapshot post-Pass-0 state (commit_p1)
                encode_loop_cache_xfer(cb, enc, cfg, /*is_restore=*/false, /*use_p1_snap=*/true, /*include_kv=*/true, active_segs);

                // Preserve Pass-0 anchor verification snapshots across extra passes
                const bool orig_save_verify = save_verify_snaps;
                save_verify_snaps = false;
                for (int p = 1; p < eff_T; ++p) {
                    const int p_idx = p - 1;
                    encode_loop_cache_xfer(cb, enc, cfg, /*is_restore=*/true, /*use_p1_snap=*/false, /*include_kv=*/false, active_segs);
                    encode_loop_entry(enc, T, p_idx, b_loop_anchor, b_loop_s_prev, b_hyper);
                    hc_next_norm_fused = false;

                    int seg_start = cs;
                    for (size_t mi = 0; mi < loop_host.cfg.mixer_layers.size(); ++mi) {
                        int m_lid = loop_host.cfg.mixer_layers[mi];
                        if (m_lid < cs || m_lid >= ce) continue;
                        if (m_lid > seg_start) {
                            run_layer_range(seg_start, m_lid, false);
                            hc_next_norm_fused = false;
                        }
                        encode_loop_mixer(enc, T, p_idx, (int)mi, b_hyper, b_loop_s_prev);
                        run_layer_range(m_lid, m_lid + 1, false);
                        hc_next_norm_fused = false;
                        seg_start = m_lid + 1;
                    }
                    if (seg_start < ce) {
                        run_layer_range(seg_start, ce, false);
                        hc_next_norm_fused = false;
                    }
                    encode_copy_bf16(enc, b_hyper, 0, b_loop_s_prev, 0, sd_elems);

                    if (use_adapt) {
                        if (p == 1) {
                            encode_loop_syndrome(enc, T, b_hyper, b_loop_syndrome);
                            [enc endEncoding];
                            commit_and_wait(cb);
                            const float* syn2 = static_cast<const float*>(b_loop_syndrome.contents);
                            uint8_t* m1 = static_cast<uint8_t*>(b_loop_mask1.contents);
                            bool all_done12 = true;
                            for (uint32_t t = 0u; t < T; ++t) {
                                if (!done1[t] && syn2[t] <= loop_host.cfg.tau_p2) {
                                    done2[t] = 1u;
                                    m1[t] = 1u;
                                } else {
                                    m1[t] = 0u;
                                }
                                if (!done1[t] && !done2[t]) all_done12 = false;
                            }
                            cb = [queue commandBuffer];
                            enc = [cb computeCommandEncoder];
                            Q4LoopMaskedCopyParams mp{T, hc_D};
                            [enc setComputePipelineState:pso_loop_masked_copy];
                            [enc setBuffer:b_hyper offset:0 atIndex:0];
                            [enc setBuffer:b_loop_mask1 offset:0 atIndex:1];
                            [enc setBuffer:b_loop_out_adapt offset:0 atIndex:2];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((sd_elems + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            if (all_done12) {
                                for (uint32_t t = 0u; t < T; ++t) loop_stats.record(done1[t] ? 1 : 2);
                                break;
                            }
                        } else if (p == 2) {
                            uint8_t* m2 = static_cast<uint8_t*>(b_loop_mask2.contents);
                            for (uint32_t t = 0u; t < T; ++t) {
                                m2[t] = (!done1[t] && !done2[t]) ? 1u : 0u;
                                loop_stats.record(done1[t] ? 1 : (done2[t] ? 2 : 3));
                            }
                            Q4LoopMaskedCopyParams mp{T, hc_D};
                            [enc setComputePipelineState:pso_loop_masked_copy];
                            [enc setBuffer:b_hyper offset:0 atIndex:0];
                            [enc setBuffer:b_loop_mask2 offset:0 atIndex:1];
                            [enc setBuffer:b_loop_out_adapt offset:0 atIndex:2];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((sd_elems + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }

                save_verify_snaps = orig_save_verify;
                if (!use_adapt) {
                    for (uint32_t t = 0u; t < T; ++t) loop_stats.record(eff_T);
                }

                // Commit Pass-1 Anchor state (1.00x cache commit_p1)
                encode_loop_cache_xfer(cb, enc, cfg, /*is_restore=*/true, /*use_p1_snap=*/true, /*include_kv=*/true, active_segs);
                if (use_adapt) {
                    encode_copy_bf16(enc, b_loop_out_adapt, 0, b_hyper, 0, sd_elems);
                }
            }

            // 3. Coda ce..num_hidden_layers-1 (fuse final HC norm)
            hc_next_norm_fused = false;
            run_layer_range(ce, cfg.num_hidden_layers, true);
        }

        // Final HC mixer -> b_mixed [T, D]
        encode_hc_pre(enc, cfg, final_hc, T, false);
        if (df2_loaded && b_aux_taps != nil && df2_tap_mode == 1 &&
            (size_t)aux_tok_offset + (size_t)T <= (size_t)df2_aux_stride) {
            for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                if (df2_target_layer_ids[ti] == cfg.num_hidden_layers - 1) {
                    uint32_t n_m = T * D;
                    size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_tok_offset) * (size_t)D * sizeof(uint16_t);
                    [enc setComputePipelineState:pso_bf16_copy];
                    [enc setBuffer:b_mixed offset:0 atIndex:0];
                    [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                    [enc setBytes:&n_m length:sizeof(n_m) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((n_m + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    break;
                }
            }
        }
        if (prof_res) {
            prof_mark(kProfHC);
        } else if (prof) {
            [enc endEncoding];
            commit_and_wait(cb);
            auto now = std::chrono::steady_clock::now();
            if (!cold_moe_active) {
                prof_attn_hc_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
            } else {
                prof_lm_head_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
            }
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
        }
    }

    void forward_depth_first_mega(const Qwen4Config& cfg,
                                  int micro_chunk,
                                  const int32_t* h_tokens,
                                  uint32_t mega_T,
                                  uint32_t mega_start_pos,
                                  int slot_id,
                                  bool compute_last_output,
                                  bool want_logits_f32,
                                  uint32_t prune_k = 0u,
                                  uint32_t prune_limit = 0u)
    {
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t hc = (uint32_t)cfg.hc_count;
        const uint32_t hc_D = hc * D;
        const uint32_t E = (uint32_t)cfg.num_experts;
        const uint32_t K = (uint32_t)cfg.num_experts_per_tok;
        const uint32_t inter = (uint32_t)cfg.moe_intermediate_size;
        const uint32_t sh_inter = (uint32_t)cfg.shared_expert_intermediate_size;
        const uint32_t lin_kh = (uint32_t)cfg.linear_num_key_heads;
        const uint32_t lin_vh = (uint32_t)cfg.linear_num_value_heads;
        const uint32_t lin_kdim = (uint32_t)cfg.linear_key_head_dim;
        const uint32_t lin_vdim = (uint32_t)cfg.linear_value_head_dim;
        const uint32_t lin_conv_dim = lin_kh * lin_kdim * 2u + lin_vh * lin_vdim;
        const uint32_t val_dim = lin_vh * lin_vdim;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t q_dim = Hq * HD;
        const uint32_t kv_dim = Hkv * HD;
        const uint32_t idx_heads = (uint32_t)cfg.indexer_n_heads;
        const uint32_t idx_dim = (uint32_t)cfg.indexer_head_dim;
        const uint32_t idx_qk_dim = (idx_heads + (uint32_t)cfg.indexer_kv_heads) * idx_dim;
        const uint32_t compress_ratio = (uint32_t)cfg.indexer_compress_ratio;
        const uint32_t budget = (uint32_t)cfg.indexer_budget;
        const uint32_t group_budget = budget / compress_ratio;
        const uint32_t micro = (uint32_t)std::max(1, micro_chunk);
        const uint32_t sub_T_cap = std::min<uint32_t>(mega_T, 1024u);
        auto& sl = slots[slot_id];

        // Transient mega-batch buffers (freed at end of @autoreleasepool — zero decode RAM overhead)
        id<MTLBuffer> b_hyper_mega        = alloc_buf(sizeof(uint16_t) * (size_t)mega_T * hc_D);
        id<MTLBuffer> b_mixed_mega        = alloc_buf(sizeof(uint16_t) * (size_t)mega_T * D);
        id<MTLBuffer> b_hc_inj_mega       = alloc_buf(sizeof(uint16_t) * (size_t)mega_T * hc);
        id<MTLBuffer> b_topk_ids_mega     = alloc_buf(sizeof(int32_t)  * (size_t)mega_T * K);
        id<MTLBuffer> b_topk_weights_mega = alloc_buf(sizeof(float)    * (size_t)mega_T * K);
        id<MTLBuffer> b_moe_act_sub       = alloc_buf(sizeof(uint16_t) * (size_t)sub_T_cap * K * inter);
        id<MTLBuffer> b_moe_down_tmp_sub  = alloc_buf(sizeof(uint16_t) * (size_t)sub_T_cap * K * D);
        id<MTLBuffer> b_moe_sorted_tk_sub = alloc_buf(sizeof(int32_t)  * (size_t)sub_T_cap * K);
        id<MTLBuffer> b_sub_out_sub       = alloc_buf(sizeof(uint16_t) * (size_t)sub_T_cap * D);

        struct ColdStreamState {
            bool active = false;
            int n_bufs = 0;
            int n_ring = 0;
            int E = 0;
            size_t cursor = 0;
            std::vector<int> layer_seq;
            dispatch_group_t grp[2] = {nil, nil};
            id<MTLCommandBuffer> gpu_cb[2] = {nil, nil};
            std::mutex err_mu;
            std::exception_ptr io_err;
            ~ColdStreamState() {
                if (!active) return;
                for (int b = 0; b < n_bufs; ++b) {
                    if (grp[b]) dispatch_group_wait(grp[b], DISPATCH_TIME_FOREVER);
                    if (gpu_cb[b]) [gpu_cb[b] waitUntilCompleted];
                }
            }
        } cold_stream;

        hc_next_norm_fused = false;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (layers[l].moe_cold) cold_stream.layer_seq.push_back(l);
        }
        if (!cold_stream.layer_seq.empty()) {
            cold_stream.active = true;
            cold_stream.E = (int)E;
            cold_stream.n_ring = std::max(1, cold_pool_slots / (int)E);
            cold_stream.n_bufs = (cold_stream.n_ring >= 2) ? 2 : 1;
            for (int b = 0; b < cold_stream.n_bufs; ++b) {
                cold_stream.grp[b] = dispatch_group_create();
            }
            int touched_layers = std::min((int)cold_stream.layer_seq.size(), cold_stream.n_ring);
            cold_lru.invalidate_slot_range(0, touched_layers * cold_stream.E);
        }

        auto schedule_cold_read = [&](size_t k) {
            if (!cold_stream.active || k >= cold_stream.layer_seq.size()) return;
            const int b = (int)(k % (size_t)cold_stream.n_bufs);
            const int layer_id = cold_stream.layer_seq[k];
            const int slot_base = (int)(k % (size_t)cold_stream.n_ring) * cold_stream.E;
            const int E_cnt = cold_stream.E;
            id<MTLCommandBuffer> prev_cb = cold_stream.gpu_cb[b];
            cold_stream.gpu_cb[b] = nil;
            ColdStreamState* cs_ptr = &cold_stream;
            Impl* self_ptr = this;
            dispatch_group_enter(cs_ptr->grp[b]);
            dispatch_async(cold_io_queue, ^{
                try {
                    if (prev_cb) {
                        [prev_cb waitUntilCompleted];
                        if (prev_cb.status != MTLCommandBufferStatusCompleted || prev_cb.error != nil) {
                            throw std::runtime_error(std::string("Metal command buffer failed: ") +
                                                     (prev_cb.error ? prev_cb.error.localizedDescription.UTF8String : "unknown"));
                        }
                    }
                    self_ptr->load_cold_layer_into_slots(self_ptr->layers[layer_id], slot_base, E_cnt);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(cs_ptr->err_mu);
                    if (!cs_ptr->io_err) cs_ptr->io_err = std::current_exception();
                }
                dispatch_group_leave(cs_ptr->grp[b]);
            });
        };

        // Kick off Layer 0 cold-MoE NVMe read immediately so it overlaps with Embedding + Layer 0 Attn
        if (cold_stream.active) {
            schedule_cold_read(0);
        }

        const bool prof = profile_enabled;
        if (prof) {
            prof_steps += 1;
            prof_tokens += mega_T;
        }
        auto t_stage = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // Step 0: Embed + Repeat across hc_count streams -> b_hyper_mega
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t c = 0u; c < mega_T; c += micro) {
            uint32_t m = std::min(micro, mega_T - c);
            if (c > 0u) {
                [enc endEncoding];
                commit_and_wait(cb);
                check_cold_mtlio_status();
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }
            memcpy(b_tokens.contents, h_tokens + c, sizeof(int32_t) * (size_t)m);
            stage_embed_nvme(cfg, h_tokens + c, m);
            if (!nvme_embed_active) {
                uint32_t n = m * D;
                if (embed_w.is_nvfp4) {
                    Q4EmbedNvfp4Params p{m, D, embed_w.w_gs};
                    [enc setComputePipelineState:pso_embed_nvfp4];
                    [enc setBuffer:embed_w.w offset:0 atIndex:0];
                    [enc setBuffer:embed_w.w_sc offset:0 atIndex:1];
                    [enc setBuffer:b_tokens offset:0 atIndex:2];
                    [enc setBuffer:b_embed offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                } else {
                    Q4EmbedParams p{m, D};
                    [enc setComputePipelineState:pso_embed];
                    [enc setBuffer:embed_w.w offset:0 atIndex:0];
                    [enc setBuffer:b_tokens offset:0 atIndex:1];
                    [enc setBuffer:b_embed offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (sl.vis_count > 0 && sl.b_vis_embeds != nil && sl.b_vis_pos != nil && pso_vis_scatter_embeds != nil) {
                Q4VisScatterParams sp{(uint32_t)sl.vis_count, (int32_t)(mega_start_pos + c), m, D};
                [enc setComputePipelineState:pso_vis_scatter_embeds];
                [enc setBuffer:b_embed offset:0 atIndex:0];
                [enc setBuffer:sl.b_vis_embeds offset:0 atIndex:1];
                [enc setBuffer:sl.b_vis_pos offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, (uint32_t)sl.vis_count, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            {
                uint32_t n = m * hc_D;
                Q4HcParams p{m, hc, D};
                size_t dst_off = (size_t)c * (size_t)hc_D * sizeof(uint16_t);
                [enc setComputePipelineState:pso_repeat_hc];
                [enc setBuffer:b_embed offset:0 atIndex:0];
                [enc setBuffer:b_hyper_mega offset:dst_off atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // Layer-by-layer depth-first loop
        hc_next_norm_fused = false;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];

            // Step A: PLE (if layer 1) + Attn HC + DeltaNet/QSA + Attn HC Inject + MLP HC Pre + Router
            for (uint32_t c = 0u; c < mega_T; c += micro) {
                uint32_t m = std::min(micro, mega_T - c);
                uint32_t cur_pos = mega_start_pos + c;
                size_t hyper_off = (size_t)c * (size_t)hc_D * sizeof(uint16_t);
                size_t mixed_off = (size_t)c * (size_t)D * sizeof(uint16_t);
                size_t hcinj_off = (size_t)c * (size_t)hc * sizeof(uint16_t);
                size_t tk_off    = (size_t)c * (size_t)K * sizeof(int32_t);

                if (lw.ple.present) {
                    // Sync before staging b_tokens / sl.ple_tok_hist / lw.ple.staged_fp8 for this micro-chunk
                    [enc endEncoding];
                    commit_and_wait(cb);
                    memcpy(b_tokens.contents, h_tokens + c, sizeof(int32_t) * (size_t)m);
                    stage_ple_nvme(cfg, h_tokens + c, m, slot_id);
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }

                encode_copy_bf16(enc, b_hyper_mega, hyper_off, b_hyper, 0, m * hc_D);

                if (lw.ple.present) {
                    if (lw.ple.nvme_mode) {
                        uint32_t n_ple = m * 2048u;
                        Q4PleDequantParams dp{n_ple, lw.ple.ngram_weight_scale};
                        [enc setComputePipelineState:pso_ple_dequant_staged];
                        [enc setBuffer:lw.ple.staged_fp8 offset:0 atIndex:0];
                        [enc setBuffer:b_ple_emb offset:0 atIndex:1];
                        [enc setBytes:&dp length:sizeof(dp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n_ple + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        if (!lw.ple.shard_resources.empty()) {
                            [enc useResources:lw.ple.shard_resources.data()
                                        count:lw.ple.shard_resources.size()
                                        usage:MTLResourceUsageRead];
                        }
                        Q4PleLookupParams p{m, cfg.eos_token_id, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale};
                        [enc setComputePipelineState:pso_ple_ngram_lookup];
                        [enc setBuffer:b_tokens offset:0 atIndex:0];
                        [enc setBuffer:sl.ple_tok_hist offset:0 atIndex:1];
                        [enc setBuffer:lw.ple.layer_multipliers offset:0 atIndex:2];
                        [enc setBuffer:lw.ple.head_vocab_sizes offset:0 atIndex:3];
                        [enc setBuffer:lw.ple.head_offsets offset:0 atIndex:4];
                        [enc setBuffer:lw.ple.shard_ptrs_buf offset:0 atIndex:5];
                        [enc setBuffer:b_ple_emb offset:0 atIndex:6];
                        [enc setBytes:&p length:sizeof(p) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(m, 16, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    {
                        Q4PleUpdateHistParams p{m};
                        [enc setComputePipelineState:pso_ple_update_hist];
                        [enc setBuffer:b_tokens offset:0 atIndex:0];
                        [enc setBuffer:sl.ple_tok_hist offset:0 atIndex:1];
                        [enc setBytes:&p length:sizeof(p) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    }
                    encode_linear(enc, b_ple_emb, 0, lw.ple.key_proj, b_ple_key, 0, nil, 0,
                                  m, hc_D, (uint32_t)cfg.ple_embed_dim, false);
                    encode_rmsnorm(enc, b_ple_key, lw.ple.norm_key, b_ple_key, m, hc_D, D, cfg.rms_norm_eps);
                    encode_linear(enc, b_ple_emb, 0, lw.ple.value_proj, b_ple_val, 0, nil, 0,
                                  m, D, (uint32_t)cfg.ple_embed_dim, false);
                    encode_rmsnorm(enc, b_hyper, lw.ple.norm_query, b_ple_qnorm, m, hc_D, D, cfg.rms_norm_eps);
                    {
                        Q4HcParams p{m, hc, D};
                        [enc setComputePipelineState:pso_ple_gate];
                        [enc setBuffer:b_ple_key offset:0 atIndex:0];
                        [enc setBuffer:b_ple_qnorm offset:0 atIndex:1];
                        [enc setBuffer:b_ple_val offset:0 atIndex:2];
                        [enc setBuffer:b_ple_gv offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(m * hc, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    encode_rmsnorm(enc, b_ple_gv, lw.ple.norm_conv, b_ple_gv_norm, m, hc_D, D, cfg.rms_norm_eps);
                    {
                        uint32_t n_hc = m * hc_D;
                        Q4ElemParams p{n_hc};
                        [enc setComputePipelineState:pso_bf16_add_inplace];
                        [enc setBuffer:b_hyper offset:0 atIndex:0];
                        [enc setBuffer:b_ple_gv offset:0 atIndex:1];
                        [enc setBytes:&p length:sizeof(p) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n_hc + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    {
                        Q4DilatedConvParams p{m, hc_D, (uint32_t)cfg.ple_conv_kernel_size, (uint32_t)cfg.ngram_size};
                        [enc setComputePipelineState:pso_dilated_conv1d_silu_add];
                        [enc setBuffer:b_ple_gv_norm offset:0 atIndex:0];
                        [enc setBuffer:b_hyper offset:0 atIndex:1];
                        [enc setBuffer:lw.ple.conv1d_w offset:0 atIndex:2];
                        [enc setBuffer:sl.ple_conv_state offset:0 atIndex:3];
                        [enc setBuffer:b_hyper offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((hc_D + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }

                // Attention HC pre-mix
                encode_hc_pre(enc, cfg, lw.attn_hc, m, true);

                // Linear Attention (DeltaNet) or Full Attention (QSA)
                if (lw.is_linear) {
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_qkv, b_lin_qkv, 0, nil, 0, m, lin_conv_dim, D, false);
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_z, b_lin_z, 0, nil, 0, m, val_dim, D, false);
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_a, b_lin_a, 0, nil, 0, m, lin_vh, D, false);
                    encode_linear(enc, b_mixed, 0, lw.lin_in_proj_b, b_lin_b, 0, nil, 0, m, lin_vh, D, false);
                    {
                        Q4CausalConvParams p{m, lin_conv_dim, (uint32_t)cfg.linear_conv_kernel_dim};
                        [enc setComputePipelineState:pso_causal_conv1d_silu];
                        [enc setBuffer:b_lin_qkv offset:0 atIndex:0];
                        [enc setBuffer:lw.lin_conv1d_w offset:0 atIndex:1];
                        [enc setBuffer:sl.lin_conv_state[lw.linear_idx] offset:0 atIndex:2];
                        [enc setBuffer:b_lin_qkv_conv offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((lin_conv_dim + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    encode_deltanet_step(enc, lw, b_lin_a, b_lin_b, 0,
                                         sl.lin_ssm_state[lw.linear_idx],
                                         m, lin_kh, lin_vh, lin_vdim, lin_conv_dim, val_dim,
                                         false, nil);
                    {
                        uint32_t use_sig = (cfg.output_gate_type == "sigmoid") ? 1u : 0u;
                        Q4RmsNormGatedParams p{lin_vdim, cfg.rms_norm_eps, use_sig};
                        [enc setComputePipelineState:pso_rmsnorm_gated];
                        [enc setBuffer:b_lin_out offset:0 atIndex:0];
                        [enc setBuffer:b_lin_z offset:0 atIndex:1];
                        [enc setBuffer:lw.lin_norm_w offset:0 atIndex:2];
                        [enc setBuffer:b_lin_out offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(m * lin_vh, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    encode_linear(enc, b_lin_out, 0, lw.lin_out_proj, b_sub_out, 0, nil, 0, m, D, val_dim, false);
                } else {
                    encode_linear(enc, b_mixed, 0, lw.attn_q_proj, b_attn_qproj, 0, nil, 0, m, q_dim * 2u, D, false);
                    encode_linear(enc, b_mixed, 0, lw.attn_k_proj, b_attn_k, 0, nil, 0, m, kv_dim, D, false);
                    encode_linear(enc, b_mixed, 0, lw.attn_v_proj, b_attn_v, 0, nil, 0, m, kv_dim, D, false);
                    encode_linear(enc, b_mixed, 0, lw.idx_qk_proj, b_idx_qk, 0, nil, 0, m, idx_qk_dim, D, false);
                    if (kv_nvme_active) {
                        encode_full_attn_kv_nvme(cb, enc, cfg, lw, sl, b_attn_qproj,
                                                 b_attn_k, 0, b_attn_v, 0,
                                                 b_idx_qk, 0, m, cur_pos, false);
                    } else {
                    {
                        if (sl.mrope_prompt_len > 0 && sl.b_mrope_pos != nil && pso_attn_qk_prep_mrope != nil) {
                            Q4AttnQkPrepMRoPEParams mp{m, cur_pos, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, sl.mrope_prompt_len, sl.mrope_delta};
                            [enc setComputePipelineState:pso_attn_qk_prep_mrope];
                            [enc setBuffer:b_attn_qproj offset:0 atIndex:0];
                            [enc setBuffer:b_attn_k offset:0 atIndex:1];
                            [enc setBuffer:b_attn_v offset:0 atIndex:2];
                            [enc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
                            [enc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
                            [enc setBuffer:b_attn_q offset:0 atIndex:5];
                            [enc setBuffer:b_attn_gate offset:0 atIndex:6];
                            [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:7];
                            [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:8];
                            [enc setBuffer:sl.b_mrope_pos offset:0 atIndex:9];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:10];
                        } else {
                            Q4AttnQkPrepParams p{m, cur_pos, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps};
                            [enc setComputePipelineState:pso_attn_qk_prep];
                            [enc setBuffer:b_attn_qproj offset:0 atIndex:0];
                            [enc setBuffer:b_attn_k offset:0 atIndex:1];
                            [enc setBuffer:b_attn_v offset:0 atIndex:2];
                            [enc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
                            [enc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
                            [enc setBuffer:b_attn_q offset:0 atIndex:5];
                            [enc setBuffer:b_attn_gate offset:0 atIndex:6];
                            [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:7];
                            [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:8];
                            [enc setBytes:&p length:sizeof(p) atIndex:9];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(m, Hq + Hkv, 1)
                            threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                    }
                    uint32_t max_pos = cur_pos + m - 1u;
                    bool use_sparse = (max_pos + 1u) > budget;
                    {
                        Q4QsaPrepParams p{m, cur_pos, idx_heads, idx_dim, (uint32_t)cfg.rotary_dim,
                                          compress_ratio, cfg.rope_theta, cfg.rms_norm_eps};
                        if (use_sparse) {
                            [enc setComputePipelineState:pso_qsa_q_prep];
                            [enc setBuffer:b_idx_qk offset:0 atIndex:0];
                            [enc setBuffer:lw.idx_q_norm offset:0 atIndex:1];
                            [enc setBuffer:b_idx_q offset:0 atIndex:2];
                            [enc setBytes:&p length:sizeof(p) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(m, idx_heads, 1)
                                threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                        }
                        if (m >= compress_ratio && (cur_pos % compress_ratio) == 0u && pso_qsa_k_compress_parallel != nil) {
                            uint32_t n_complete = m / compress_ratio;
                            [enc setComputePipelineState:pso_qsa_k_compress_parallel];
                            [enc setBuffer:b_idx_qk offset:0 atIndex:0];
                            [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                            [enc setBuffer:sl.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                            [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                            [enc setBytes:&p length:sizeof(p) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(n_complete + 1u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                        } else {
                            [enc setComputePipelineState:pso_qsa_k_compress];
                            [enc setBuffer:b_idx_qk offset:0 atIndex:0];
                            [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                            [enc setBuffer:sl.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                            [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                            [enc setBytes:&p length:sizeof(p) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                        }
                    }
                    if (use_sparse) {
                        uint32_t cur_max_groups = (max_pos + 1u) / compress_ratio;
                        {
                            Q4QsaScoreParams p{m, cur_pos, cur_max_groups, idx_heads, idx_dim, compress_ratio};
                            [enc setComputePipelineState:pso_qsa_score_groups];
                            [enc setBuffer:b_idx_q offset:0 atIndex:0];
                            [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:1];
                            [enc setBuffer:b_qsa_scores offset:0 atIndex:2];
                            [enc setBytes:&p length:sizeof(p) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((cur_max_groups + 127u) / 128u, m, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        {
                            Q4QsaTopkParams p{m, cur_pos, cur_max_groups, compress_ratio, group_budget};
                            [enc setComputePipelineState:pso_qsa_topk_groups];
                            [enc setBuffer:b_qsa_scores offset:0 atIndex:0];
                            [enc setBuffer:b_qsa_sel offset:0 atIndex:1];
                            [enc setBytes:&p length:sizeof(p) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                    if (!use_sparse && !disable_tiled_qsa && m >= 32u && HD == 256u && pso_flash_attn_dense_mpp != nil) {
                        Q4SparseAttnParams p{m, cur_pos, Hq, Hkv, HD, compress_ratio, group_budget, 0u};
                        [enc setComputePipelineState:pso_flash_attn_dense_mpp];
                        [enc setBuffer:b_attn_q offset:0 atIndex:0];
                        [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                        [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:2];
                        [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:3];
                        [enc setBuffer:b_attn_out offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((m + 31u) / 32u, Hq, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (HD == 256u && compress_ratio == 4u && Hq == Hkv * 8u) {
                        Q4SparseAttnParams p{m, cur_pos, Hq, Hkv, HD, compress_ratio, group_budget, use_sparse ? 1u : 0u};
                        [enc setComputePipelineState:pso_sparse_attn_prefill_gqa8];
                        [enc setBuffer:b_attn_q offset:0 atIndex:0];
                        [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                        [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:2];
                        [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:3];
                        [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                        [enc setBuffer:b_attn_out offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(m, Hkv, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        Q4SparseAttnParams p{m, cur_pos, Hq, Hkv, HD, compress_ratio, group_budget, use_sparse ? 1u : 0u};
                        [enc setComputePipelineState:pso_sparse_attn];
                        [enc setBuffer:b_attn_q offset:0 atIndex:0];
                        [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                        [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:2];
                        [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:3];
                        [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                        [enc setBuffer:b_attn_out offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(m, Hq, 1)
                            threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                    }
                    }
                    encode_linear(enc, b_attn_out, 0, lw.attn_o_proj, b_sub_out, 0, nil, 0, m, D, q_dim, false);
                }

                // Attention HC inject -> save updated b_hyper back to b_hyper_mega
                encode_hc_inject(enc, cfg, m);
                encode_copy_bf16(enc, b_hyper, 0, b_hyper_mega, hyper_off, m * hc_D);

                // MLP HC pre-mix -> save b_mixed & b_hc_inj (disable split-K inj_part so m==1 writes b_hc_inj!)
                encode_hc_pre(enc, cfg, lw.mlp_hc, m, true, false);
                encode_copy_bf16(enc, b_mixed, 0, b_mixed_mega, mixed_off, m * D);
                encode_copy_bf16(enc, b_hc_inj, 0, b_hc_inj_mega, hcinj_off, m * hc);

                // MoE Router (with optional dynamic prefill top-K pruning)
                encode_linear(enc, b_mixed, 0, lw.moe_gate, b_router_logits, 0, nil, 0, m, E, D, false);
                uint32_t local_prune_limit = (prune_limit > c) ? std::min<uint32_t>(m, prune_limit - c) : 0u;
                if (prune_k > 0u && prune_k < K && local_prune_limit > 0u) {
                    Q4MoeRouterPruneParams p{E, K, cfg.norm_topk_prob ? 1u : 0u, prune_k, local_prune_limit};
                    [enc setComputePipelineState:pso_moe_router_prefill_prune];
                    [enc setBuffer:b_router_logits offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    Q4MoeRouterParams p{E, K, cfg.norm_topk_prob ? 1u : 0u};
                    [enc setComputePipelineState:pso_moe_router];
                    [enc setBuffer:b_router_logits offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encode_copy_u32(enc, b_topk_ids, 0, b_topk_ids_mega, tk_off, m * K);
                encode_copy_u32(enc, b_topk_weights, 0, b_topk_weights_mega, tk_off, m * K);
            }

            // Step B: Wait for Layer l cold experts in pool (if cold), then run Grouped/MPP64 MoE
            // over all mega_T tokens in sub_T_cap slices (NVMe read ONCE for the entire mega-batch!)
            int stream_buf = -1;
            size_t stream_k = 0;
            size_t slot_base = 0;
            if (lw.moe_cold) {
                stream_k = cold_stream.cursor++;
                stream_buf = (int)(stream_k % (size_t)cold_stream.n_bufs);
                slot_base = (stream_k % (size_t)cold_stream.n_ring) * (size_t)cold_stream.E;
                auto tio0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                dispatch_group_wait(cold_stream.grp[stream_buf], DISPATCH_TIME_FOREVER);
                if (prof) {
                    prof_cold_pread_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();
                    prof_cold_misses += E;
                }
                {
                    std::lock_guard<std::mutex> lk(cold_stream.err_mu);
                    if (cold_stream.io_err) std::rethrow_exception(cold_stream.io_err);
                }
                // Overlap Layer l+1 NVMe read with Layer l GPU MoE + Shared + HC Inject
                if (cold_stream.n_bufs > 1) {
                    schedule_cold_read(stream_k + 1);
                }
            }

            id<MTLBuffer> w_gate_buf    = lw.moe_cold ? pool_w_gate    : lw.w_gate;
            id<MTLBuffer> w_gate_sc_buf = lw.moe_cold ? pool_w_gate_sc : lw.w_gate_sc;
            id<MTLBuffer> w_gate_gs_buf = lw.moe_cold ? pool_w_gate_gs : lw.w_gate_gs;
            id<MTLBuffer> w_up_buf      = lw.moe_cold ? pool_w_up      : lw.w_up;
            id<MTLBuffer> w_up_sc_buf   = lw.moe_cold ? pool_w_up_sc   : lw.w_up_sc;
            id<MTLBuffer> w_up_gs_buf   = lw.moe_cold ? pool_w_up_gs   : lw.w_up_gs;
            id<MTLBuffer> w_down_buf    = lw.moe_cold ? pool_w_down    : lw.w_down;
            id<MTLBuffer> w_down_sc_buf = lw.moe_cold ? pool_w_down_sc : lw.w_down_sc;
            id<MTLBuffer> w_down_gs_buf = lw.moe_cold ? pool_w_down_gs : lw.w_down_gs;

            size_t wg_off    = lw.moe_cold ? (slot_base * gate_w_one)     : 0u;
            size_t wg_sc_off = lw.moe_cold ? (slot_base * gate_sc_one)    : 0u;
            size_t wg_gs_off = lw.moe_cold ? (slot_base * sizeof(float))  : 0u;
            size_t wd_off    = lw.moe_cold ? (slot_base * down_w_one)     : 0u;
            size_t wd_sc_off = lw.moe_cold ? (slot_base * down_sc_one)    : 0u;
            size_t wd_gs_off = lw.moe_cold ? (slot_base * sizeof(float))  : 0u;

            const bool moe_is_q = lw.moe_is_q2 || lw.moe_is_q3;
            const bool moe_is_fp8 = lw.moe_is_fp8;
            const bool use_mpp64 = moe_is_fp8
                ? (pso_moe_fp8_gate_up_mpp64 != nil && pso_moe_fp8_down_mpp64 != nil && (D % 64u) == 0u && (inter % 64u) == 0u)
                : (lw.moe_is_q3
                    ? (pso_moe_q3_gate_up_mpp64 != nil && pso_moe_q3_down_mpp64 != nil && (D % 64u) == 0u && (inter % 64u) == 0u)
                    : (lw.moe_is_q2
                        ? (pso_moe_q2_gate_up_mpp64 != nil && pso_moe_q2_down_mpp64 != nil && (D % 64u) == 0u && (inter % 64u) == 0u)
                        : (pso_moe_nvfp4_gate_up_mpp64 != nil && pso_moe_nvfp4_down_mpp64 != nil && (D % 64u) == 0u && (inter % 64u) == 0u)));
            id<MTLComputePipelineState> pso_gu_grp = use_mpp64
                ? (moe_is_fp8 ? pso_moe_fp8_gate_up_mpp64 : (lw.moe_is_q3 ? pso_moe_q3_gate_up_mpp64 : (lw.moe_is_q2 ? pso_moe_q2_gate_up_mpp64 : pso_moe_nvfp4_gate_up_mpp64)))
                : (moe_is_fp8 ? pso_moe_fp8_gate_up_grouped : (lw.moe_is_q3 ? pso_moe_q3_gate_up_grouped : (lw.moe_is_q2 ? pso_moe_q2_gate_up_grouped : pso_moe_nvfp4_gate_up_grouped)));
            id<MTLComputePipelineState> pso_dn_grp = use_mpp64
                ? (moe_is_fp8 ? pso_moe_fp8_down_mpp64 : (lw.moe_is_q3 ? pso_moe_q3_down_mpp64 : (lw.moe_is_q2 ? pso_moe_q2_down_mpp64 : pso_moe_nvfp4_down_mpp64)))
                : (moe_is_fp8 ? pso_moe_fp8_down_grouped : (lw.moe_is_q3 ? pso_moe_q3_down_grouped : (lw.moe_is_q2 ? pso_moe_q2_down_grouped : pso_moe_nvfp4_down_grouped)));
            const uint32_t gu_y = use_mpp64 ? ((inter + 63u) / 64u) : ((moe_is_q || moe_is_fp8) ? ((inter + 3u) / 4u) : ((inter + 7u) / 8u));
            const uint32_t dn_y = use_mpp64 ? ((D + 63u) / 64u) : ((moe_is_q || moe_is_fp8) ? ((D + 3u) / 4u) : ((D + 7u) / 8u));
            const bool layer_has_prune = (prune_k > 0u && prune_k < K && prune_limit > 0u);

            for (uint32_t s = 0u; s < mega_T; s += sub_T_cap) {
                uint32_t sub_T = std::min(sub_T_cap, mega_T - s);
                size_t sub_mixed_off = (size_t)s * (size_t)D * sizeof(uint16_t);
                size_t sub_tk_off    = (size_t)s * (size_t)K * sizeof(int32_t);

                Q4MoeGroupSortParams sp{sub_T, K, E};
                [enc setComputePipelineState:pso_moe_group_sort];
                [enc setBuffer:b_topk_ids_mega offset:sub_tk_off atIndex:0];
                [enc setBuffer:b_moe_expert_off offset:0 atIndex:1];
                [enc setBuffer:b_moe_expert_cnt offset:0 atIndex:2];
                [enc setBuffer:b_moe_sorted_tk_sub offset:0 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                Q4MoeNvfp4Params mp{D, inter, K, E};
                [enc setComputePipelineState:pso_gu_grp];
                [enc setBuffer:b_mixed_mega offset:sub_mixed_off atIndex:0];
                [enc setBuffer:b_moe_expert_off offset:0 atIndex:1];
                [enc setBuffer:b_moe_expert_cnt offset:0 atIndex:2];
                [enc setBuffer:b_moe_sorted_tk_sub offset:0 atIndex:3];
                [enc setBuffer:w_gate_buf offset:wg_off atIndex:4];
                [enc setBuffer:w_gate_sc_buf offset:wg_sc_off atIndex:5];
                [enc setBuffer:w_gate_gs_buf offset:wg_gs_off atIndex:6];
                [enc setBuffer:w_up_buf offset:wg_off atIndex:7];
                [enc setBuffer:w_up_sc_buf offset:wg_sc_off atIndex:8];
                [enc setBuffer:w_up_gs_buf offset:wg_gs_off atIndex:9];
                [enc setBuffer:b_moe_act_sub offset:0 atIndex:10];
                [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(E, gu_y, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_dn_grp];
                [enc setBuffer:b_moe_act_sub offset:0 atIndex:0];
                [enc setBuffer:b_moe_expert_off offset:0 atIndex:1];
                [enc setBuffer:b_moe_expert_cnt offset:0 atIndex:2];
                [enc setBuffer:b_moe_sorted_tk_sub offset:0 atIndex:3];
                [enc setBuffer:b_topk_weights_mega offset:sub_tk_off atIndex:4];
                [enc setBuffer:w_down_buf offset:wd_off atIndex:5];
                [enc setBuffer:w_down_sc_buf offset:wd_sc_off atIndex:6];
                [enc setBuffer:w_down_gs_buf offset:wd_gs_off atIndex:7];
                [enc setBuffer:b_moe_down_tmp_sub offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(E, dn_y, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                Q4MoeDownReduceParams rp{sub_T, D, K};
                if (layer_has_prune) {
                    [enc setComputePipelineState:pso_moe_down_reduce_masked];
                    [enc setBuffer:b_moe_down_tmp_sub offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids_mega offset:sub_tk_off atIndex:1];
                    [enc setBuffer:b_sub_out_sub offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                } else {
                    [enc setComputePipelineState:pso_moe_down_reduce];
                    [enc setBuffer:b_moe_down_tmp_sub offset:0 atIndex:0];
                    [enc setBuffer:b_sub_out_sub offset:0 atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                }
                [enc dispatchThreadgroups:MTLSizeMake((sub_T * D + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Step C: Shared Expert + Add Gated Shared + MLP HC Inject (in micro-chunks)
                for (uint32_t j = 0u; j < sub_T; j += micro) {
                    uint32_t m = std::min(micro, sub_T - j);
                    size_t m_mixed_off = (size_t)(s + j) * (size_t)D * sizeof(uint16_t);
                    size_t m_sub_off   = (size_t)j * (size_t)D * sizeof(uint16_t);
                    size_t m_hyper_off = (size_t)(s + j) * (size_t)hc_D * sizeof(uint16_t);
                    size_t m_hcinj_off = (size_t)(s + j) * (size_t)hc * sizeof(uint16_t);

                    encode_copy_bf16(enc, b_mixed_mega, m_mixed_off, b_mixed, 0, m * D);
                    encode_copy_bf16(enc, b_sub_out_sub, m_sub_off, b_sub_out, 0, m * D);
                    encode_copy_bf16(enc, b_hyper_mega, m_hyper_off, b_hyper, 0, m * hc_D);
                    encode_copy_bf16(enc, b_hc_inj_mega, m_hcinj_off, b_hc_inj, 0, m * hc);

                    encode_linear(enc, b_mixed, 0, lw.shared_gate_proj, b_shared_gate, 0, nil, 0, m, sh_inter, D, false);
                    encode_linear(enc, b_mixed, 0, lw.shared_up_proj, b_shared_up, 0, nil, 0, m, sh_inter, D, false);
                    {
                        uint32_t n = m * sh_inter;
                        Q4ElemParams p{n};
                        [enc setComputePipelineState:pso_swiglu];
                        [enc setBuffer:b_shared_gate offset:0 atIndex:0];
                        [enc setBuffer:b_shared_up offset:0 atIndex:1];
                        [enc setBuffer:b_shared_gate offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    encode_linear(enc, b_shared_gate, 0, lw.shared_down_proj, b_shared_out, 0, nil, 0, m, D, sh_inter, false);
                    encode_linear(enc, b_mixed, 0, lw.shared_expert_gate, b_shared_glogit, 0, nil, 0, m, 1u, D, false);
                    {
                        uint32_t n = m * D;
                        Q4AddGatedSharedParams p{m, D};
                        [enc setComputePipelineState:pso_add_gated_shared];
                        [enc setBuffer:b_sub_out offset:0 atIndex:0];
                        [enc setBuffer:b_shared_out offset:0 atIndex:1];
                        [enc setBuffer:b_shared_glogit offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    hc_inj_used_part = false;
                    encode_hc_inject(enc, cfg, m);
                    encode_copy_bf16(enc, b_hyper, 0, b_hyper_mega, m_hyper_off, m * hc_D);
                }
            }

            if (lw.moe_cold) {
                [enc endEncoding];
                [cb commit];
                cold_stream.gpu_cb[stream_buf] = cb;
                if (cold_stream.n_bufs == 1) {
                    schedule_cold_read(stream_k + 1);
                }
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }
        }

        // Final HC mixer + LM Head on the last token of the prompt
        if (compute_last_output) {
            size_t last_hyper_off = (size_t)(mega_T - 1u) * (size_t)hc_D * sizeof(uint16_t);
            encode_copy_bf16(enc, b_hyper_mega, last_hyper_off, b_hyper, 0, hc_D);
            encode_hc_pre(enc, cfg, final_hc, 1u, false);
            if (want_logits_f32) {
                encode_linear(enc, b_mixed, 0, lm_head_w, nil, 0, b_logits_f32, 0,
                              1u, (uint32_t)cfg.vocab_size, D, true);
            } else {
                encode_linear(enc, b_mixed, 0, lm_head_w, b_logits, 0, nil, 0,
                              1u, (uint32_t)cfg.vocab_size, D, false);
                Q4ArgmaxParams ap{(uint32_t)cfg.vocab_size, 256u};
                [enc setComputePipelineState:pso_argmax_stage1];
                [enc setBuffer:b_logits offset:0 atIndex:0];
                [enc setBuffer:b_argmax_vals offset:0 atIndex:1];
                [enc setBuffer:b_argmax_idxs offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_argmax_stage2];
                [enc setBuffer:b_argmax_vals offset:0 atIndex:0];
                [enc setBuffer:b_argmax_idxs offset:0 atIndex:1];
                [enc setBuffer:b_argmax offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        commit_and_wait(cb);

        // Drain cold_stream and restore LRU metadata for the last loaded layers
        if (cold_stream.active) {
            for (int b = 0; b < cold_stream.n_bufs; ++b) {
                if (cold_stream.grp[b]) {
                    dispatch_group_wait(cold_stream.grp[b], DISPATCH_TIME_FOREVER);
                }
                if (cold_stream.gpu_cb[b]) {
                    [cold_stream.gpu_cb[b] waitUntilCompleted];
                    if (cold_stream.gpu_cb[b].status != MTLCommandBufferStatusCompleted || cold_stream.gpu_cb[b].error != nil) {
                        throw std::runtime_error(std::string("Metal command buffer failed: ") +
                                                 (cold_stream.gpu_cb[b].error ? cold_stream.gpu_cb[b].error.localizedDescription.UTF8String : "unknown"));
                    }
                    cold_stream.gpu_cb[b] = nil;
                }
            }
            std::lock_guard<std::mutex> lk(cold_stream.err_mu);
            if (cold_stream.io_err) std::rethrow_exception(cold_stream.io_err);
            // Populate LRU metadata for all last n_ring layers still resident in the pool
            // (e.g. 27/40 layers = 6,912 experts hot immediately for decode at zero extra I/O!)
            size_t n_cold = cold_stream.layer_seq.size();
            size_t first_kept = (n_cold > (size_t)cold_stream.n_ring) ? (n_cold - (size_t)cold_stream.n_ring) : 0;
            for (size_t k = first_kept; k < n_cold; ++k) {
                int layer_id = cold_stream.layer_seq[k];
                int s_base = (int)(k % (size_t)cold_stream.n_ring) * cold_stream.E;
                cold_lru.populate_contiguous(layer_id, s_base, cold_stream.E, false);
            }
        }
        if (prof) {
            prof_moe_shared_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stage).count();
        }
    }

    id<MTLCommandBuffer> last_async_cb = nil;

    void commit_async(id<MTLCommandBuffer> cb) {
        [cb commit];
        last_async_cb = cb;
    }

    void sync_async() {
        if (last_async_cb != nil) {
            [last_async_cb waitUntilCompleted];
            last_async_cb = nil;
        }
    }

    void commit_and_wait(id<MTLCommandBuffer> cb) {
        [cb commit];
        [cb waitUntilCompleted];
        last_async_cb = nil;
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            throw std::runtime_error(std::string("Metal command buffer failed: ") +
                                     (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
        }
        check_cold_mtlio_status();
    }
};

Qwen4Model::Qwen4Model() : impl_(std::make_unique<Impl>()) {}
Qwen4Model::~Qwen4Model() = default;

void Qwen4Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        cfg = Qwen4Config::load(model_dir + "/config.json");
        if (const char* qb = std::getenv("WARPGRID_Q4_QSA_BUDGET")) {
            int b = std::atoi(qb);
            if (b >= 256) cfg.indexer_budget = b;
        }
        max_seq_len = max_seq;
        max_slots = std::max(1, n_slots);
        max_batch_tokens = std::max(1, max_chunk);
        num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
        num_snapshots = 0;
        if (!dflash2_dir.empty() && draft_k <= 0) {
            draft_k = 5;
        }
        if (dflash2_dir.empty() && !spec_ngram && draft_k > 0) {
            fprintf(stderr, "[warpgrid-qwen4-metal] Speculative drafting requires --dflash2 <dir> or --spec-ngram; disabling draft_k=%d\n", draft_k);
            draft_k = 0;
        }

        impl_->init_metal();
        st.open(model_dir);
        impl_->st_ptr = &st;

        // Inspect CLI args and environment overrides for low-memory / FP8 dense / NVMe PLE / Cold-MoE
        bool cli_low_mem = low_mem;
        bool cli_fast_fp8 = fast_fp8;
        bool cli_hybrid = hybrid_moe;
        bool cli_no_hybrid = no_hybrid_moe;
        double cli_vram_budget = vram_budget_gb;
        {
            NSArray<NSString*>* args = [[NSProcessInfo processInfo] arguments];
            for (NSUInteger i = 1; i < args.count; ++i) {
                NSString* a = args[i];
                if ([a isEqualToString:@"--low-mem"]) cli_low_mem = true;
                else if ([a isEqualToString:@"--fast-fp8"]) cli_fast_fp8 = true;
                else if ([a isEqualToString:@"--hybrid-moe"]) cli_hybrid = true;
                else if ([a isEqualToString:@"--no-hybrid-moe"]) cli_no_hybrid = true;
                else if ([a isEqualToString:@"--vram-budget"] && i + 1 < args.count) {
                    cli_vram_budget = std::atof(args[++i].UTF8String);
                }
            }
        }
        if (const char* lm = std::getenv("WARPGRID_Q4_LOW_MEM")) {
            if (lm[0] == '1') cli_low_mem = true;
        }
        bool fp8_dense_env_set = false;
        bool fp8_dense_env_val = false;
        if (const char* f8 = std::getenv("WARPGRID_Q4_FP8_DENSE")) {
            if (f8[0] != '\0') {
                fp8_dense_env_set = true;
                fp8_dense_env_val = (std::atoi(f8) != 0);
            }
        }
        bool nvme_ple_env_set = false;
        bool nvme_ple_env_val = false;
        if (const char* np = std::getenv("WARPGRID_Q4_NVME_PLE")) {
            if (np[0] != '\0') {
                nvme_ple_env_set = true;
                nvme_ple_env_val = (std::atoi(np) != 0);
            }
        }
        bool nvme_embed_env_set = false;
        bool nvme_embed_env_val = false;
        if (const char* ne = std::getenv("WARPGRID_Q4_NVME_EMBED")) {
            if (ne[0] != '\0') {
                nvme_embed_env_set = true;
                nvme_embed_env_val = (std::atoi(ne) != 0);
            }
        }
        bool kv_nvme_env_set = false;
        bool kv_nvme_env_val = false;
        if (const char* nk = std::getenv("WARPGRID_Q4_KV_NVME")) {
            if (nk[0] != '\0') {
                kv_nvme_env_set = true;
                kv_nvme_env_val = (std::atoi(nk) != 0);
            }
        }

        const int E = cfg.num_experts;
        const int D = cfg.hidden_size;
        const int inter = cfg.moe_intermediate_size;
        int n_q3_layers = 0, n_q2_layers = 0, n_fp8_layers = 0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            std::string ep0 = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.0.gate_proj";
            if (st.has(ep0 + ".weight_q3")) ++n_q3_layers;
            else if (st.has(ep0 + ".weight_q2")) ++n_q2_layers;
            else if (st.has(ep0 + ".weight_scale_inv")) ++n_fp8_layers;
        }
        const bool checkpoint_moe_q3 = (n_q3_layers > 0);
        const bool checkpoint_moe_q2 = (!checkpoint_moe_q3 && n_q2_layers > 0);
        const bool checkpoint_moe_fp8 = (!checkpoint_moe_q3 && !checkpoint_moe_q2 && n_fp8_layers > 0);
        impl_->moe_is_q3 = checkpoint_moe_q3;
        impl_->moe_is_q2 = checkpoint_moe_q2;
        impl_->moe_is_fp8 = checkpoint_moe_fp8;
        const size_t fp8_d_blk = ((size_t)D + 127u) / 128u;
        const size_t fp8_inter_blk = ((size_t)inter + 127u) / 128u;
        const size_t gate_w_one = checkpoint_moe_fp8 ? ((size_t)inter * (size_t)D)
                                : (checkpoint_moe_q3 ? ((size_t)inter * (3u * (size_t)D / 8u))
                                : (checkpoint_moe_q2 ? ((size_t)inter * ((size_t)D / 4u))
                                                     : ((size_t)inter * ((size_t)D / 2u))));
        const size_t gate_sc_one = checkpoint_moe_fp8
                                 ? (fp8_inter_blk * fp8_d_blk * sizeof(float))
                                 : ((checkpoint_moe_q3 || checkpoint_moe_q2)
                                     ? ((size_t)inter * ((size_t)D / 32u))
                                     : ((size_t)inter * ((size_t)D / 16u)));
        const size_t down_w_one = checkpoint_moe_fp8 ? ((size_t)D * (size_t)inter)
                                : (checkpoint_moe_q3 ? ((size_t)D * (3u * (size_t)inter / 8u))
                                : (checkpoint_moe_q2 ? ((size_t)D * ((size_t)inter / 4u))
                                                     : ((size_t)D * ((size_t)inter / 2u))));
        const size_t down_sc_one = checkpoint_moe_fp8
                                 ? (fp8_d_blk * fp8_inter_blk * sizeof(float))
                                 : ((checkpoint_moe_q3 || checkpoint_moe_q2)
                                     ? ((size_t)D * ((size_t)inter / 32u))
                                     : ((size_t)D * ((size_t)inter / 16u)));
        impl_->gate_w_one = gate_w_one;
        impl_->gate_sc_one = gate_sc_one;
        impl_->down_w_one = down_w_one;
        impl_->down_sc_one = down_sc_one;

        auto is_fp8_quantizable_tensor = [](const std::string& name, const TensorMeta& m) -> bool {
            if (m.dtype != "BF16" || m.shape.size() != 2 || (m.shape[1] & 3) != 0) return false;
            if (name == "lm_head.weight") return true;
            auto ends_with = [&](const char* suf) {
                size_t slen = std::strlen(suf);
                return name.size() >= slen && name.compare(name.size() - slen, slen, suf) == 0;
            };
            return ends_with(".input_mix_weight_down.weight") ||
                   ends_with(".input_mix_weight_up.weight") ||
                   ends_with(".ple.key_proj.weight") ||
                   ends_with(".ple.value_proj.weight") ||
                   ends_with(".linear_attn.in_proj_qkv.weight") ||
                   ends_with(".linear_attn.in_proj_z.weight") ||
                   ends_with(".linear_attn.out_proj.weight") ||
                   ends_with(".self_attn.q_proj.weight") ||
                   ends_with(".self_attn.k_proj.weight") ||
                   ends_with(".self_attn.v_proj.weight") ||
                   ends_with(".self_attn.o_proj.weight") ||
                   ends_with(".self_attn.indexer.index_qk_proj.weight") ||
                   ends_with(".mlp.shared_expert.gate_proj.weight") ||
                   ends_with(".mlp.shared_expert.up_proj.weight") ||
                   ends_with(".mlp.shared_expert.down_proj.weight");
        };

        // Measure checkpoint breakdown for Metal memory planning
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        size_t dense_bytes = 0;
        size_t fp8_quant_saved_bytes = 0;
        size_t embed_bytes = 0;
        size_t ple_table_bytes = 0;
        size_t moe_bytes = 0;
        const bool want_vision = !disable_vision && cfg.has_vision && st.has("model.visual.merger.linear_fc2.weight");
        for (const auto& kv : st.tensors()) {
            const std::string& name = kv.first;
            if (name.rfind("mtp.", 0) == 0) continue;
            if (name.rfind("model.visual.", 0) == 0) {
                if (want_vision) dense_bytes += kv.second.nbytes;
                continue;
            }
            if (name.find(".ple_embedding.ngram_embedding.shard_") != std::string::npos) {
                ple_table_bytes += kv.second.nbytes;
            } else if (name.find(".mlp.experts.") != std::string::npos) {
                moe_bytes += kv.second.nbytes;
            } else {
                dense_bytes += kv.second.nbytes;
                if (name == "model.language_model.embed_tokens.weight" && !cfg.tie_word_embeddings) {
                    embed_bytes += kv.second.nbytes;
                } else if (is_fp8_quantizable_tensor(name, kv.second)) {
                    size_t fp8_b = (kv.second.nbytes / 2u) + static_cast<size_t>(kv.second.shape[0]) * sizeof(float);
                    if (kv.second.nbytes > fp8_b) {
                        fp8_quant_saved_bytes += (kv.second.nbytes - fp8_b);
                    }
                }
            }
        }

        const bool embed_is_bf16 = st.has("model.language_model.embed_tokens.weight") &&
                                   st.info("model.language_model.embed_tokens.weight").dtype == "BF16";
        const bool can_offload_embed = embed_is_bf16 && !cfg.tie_word_embeddings;
        Qwen4MetalMemoryPlanInput pin;
        pin.phys_ram_gib = (double)[[NSProcessInfo processInfo] physicalMemory] / kGiB;
        pin.gpu_ws_gib = (double)impl_->dev.recommendedMaxWorkingSetSize / kGiB;
        pin.dense_gib = (dense_bytes > 0) ? ((double)dense_bytes / kGiB) : 5.30;
        pin.fp8_dense_saved_gib = (double)fp8_quant_saved_bytes / kGiB;
        pin.embed_gib = can_offload_embed ? ((double)embed_bytes / kGiB) : 0.0;
        pin.ple_table_gib = (double)ple_table_bytes / kGiB;
        pin.moe_gib = (double)moe_bytes / kGiB;
        pin.expert_bytes = gate_w_one * 2u + gate_sc_one * 2u + down_w_one + down_sc_one + 3u * sizeof(float);
        pin.num_layers = cfg.num_hidden_layers;
        pin.num_linear_layers = cfg.num_linear_layers();
        pin.num_full_layers = cfg.num_full_layers();
        pin.num_experts_per_layer = E;
        pin.num_kv_heads = cfg.num_key_value_heads;
        pin.head_dim = cfg.head_dim;
        pin.indexer_head_dim = cfg.indexer_head_dim;
        pin.indexer_compress_ratio = cfg.indexer_compress_ratio;
        pin.linear_num_value_heads = cfg.linear_num_value_heads;
        pin.linear_key_head_dim = cfg.linear_key_head_dim;
        pin.linear_value_head_dim = cfg.linear_value_head_dim;
        pin.requested_slots = max_slots;
        pin.requested_seq = max_seq_len;
        pin.requested_chunk = max_batch_tokens;
        pin.low_mem_flag = cli_low_mem;
        pin.fast_fp8_flag = cli_fast_fp8;
        pin.fp8_dense_env_set = fp8_dense_env_set;
        pin.fp8_dense_env_val = fp8_dense_env_val;
        pin.nvme_ple_env_set = nvme_ple_env_set;
        pin.nvme_ple_env_val = nvme_ple_env_val;
        pin.nvme_embed_env_set = nvme_embed_env_set;
        pin.nvme_embed_env_val = nvme_embed_env_val;
        pin.kv_nvme_env_set = kv_nvme_env_set;
        pin.kv_nvme_env_val = kv_nvme_env_val;
        pin.hybrid_flag = cli_hybrid;
        pin.no_hybrid_flag = cli_no_hybrid;
        pin.vram_budget_gb = cli_vram_budget;
        pin.spec_ngram = spec_ngram;
        pin.ple_conv_state_bytes = sizeof(uint16_t) * (size_t)((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size) *
                                   (size_t)cfg.hc_count * (size_t)cfg.hidden_size;

        int orig_slots = max_slots;
        int orig_seq = max_seq_len;
        int orig_chunk = max_batch_tokens;
        const bool df2_pipelines_ready =
            impl_->pso_df2_rmsnorm != nil && impl_->pso_df2_add_rmsnorm != nil &&
            impl_->pso_df2_qk_rope != nil && impl_->pso_df2_conv != nil &&
            impl_->pso_df2_attn != nil && impl_->pso_df2_topk16_split != nil &&
            impl_->pso_df2_topk16_merge != nil;
        Qwen4MetalMemoryPlan mem_plan =
            plan_qwen4_metal_memory_for_drafter(pin, !dflash2_dir.empty() && df2_pipelines_ready);
        if (mem_plan.budget_impossible) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                "Requested --vram-budget %.2f GiB is smaller than minimum Qwen4 Metal requirement %.2f GiB",
                cli_vram_budget, mem_plan.min_required_gib);
            throw std::runtime_error(msg);
        }

        impl_->gpu_low_mem = mem_plan.gpu_low_mem;
        impl_->fp8_dense_active = mem_plan.fp8_dense;
        bool opt_dense_nvfp4 = dense_nvfp4;
        if (const char* ev = std::getenv("WARPGRID_Q4_NVFP4_DENSE"); ev && ev[0] != '\0') {
            opt_dense_nvfp4 = (std::atoi(ev) != 0);
        }
        bool opt_head_nvfp4 = head_nvfp4 || opt_dense_nvfp4;
        if (const char* ev = std::getenv("WARPGRID_Q4_NVFP4_HEAD"); ev && ev[0] != '\0') {
            opt_head_nvfp4 = (std::atoi(ev) != 0);
        }
        impl_->dense_nvfp4_active = opt_dense_nvfp4 && (impl_->pso_quant_nvfp4 != nil);
        impl_->head_nvfp4_active = opt_head_nvfp4 && (impl_->pso_quant_nvfp4 != nil);
        impl_->nvme_embed_active = mem_plan.nvme_embed && can_offload_embed;
        impl_->nvme_ple_active = mem_plan.nvme_ple;
        impl_->kv_nvme_active = mem_plan.kv_nvme &&
                                (cfg.head_dim == 256) && (cfg.indexer_compress_ratio == 4) &&
                                (cfg.num_attention_heads == cfg.num_key_value_heads * 8) &&
                                (impl_->pso_attn_qk_prep_staged != nil) &&
                                (impl_->pso_sparse_attn_gathered_gqa8 != nil);
        impl_->cold_moe_active = mem_plan.enable_cold_moe;
        impl_->cold_pool_slots = mem_plan.cold_pool_slots;
        if (impl_->cold_moe_active) {
            impl_->cold_io_queue = dispatch_queue_create("warpgrid.qwen4.cold_io", DISPATCH_QUEUE_SERIAL);
            bool disable_mtlio = false;
            if (const char* env_nm = std::getenv("WARPGRID_Q4_NO_MTLIO")) {
                disable_mtlio = (std::atoi(env_nm) != 0);
            }
            if (!disable_mtlio) {
                if (@available(macOS 14.0, *)) {
                    NSError* io_err = nil;
                    MTLIOCommandQueueDescriptor* desc = [MTLIOCommandQueueDescriptor new];
                    desc.type = MTLIOCommandQueueTypeConcurrent;
                    desc.priority = MTLIOPriorityHigh;
                    id<MTLIOCommandQueue> ioq = [impl_->dev newIOCommandQueueWithDescriptor:desc error:&io_err];
                    id<MTLSharedEvent> ioev = [impl_->dev newSharedEvent];
                    if (ioq != nil && ioev != nil && st.num_shards() > 0) {
                        std::vector<id<MTLIOFileHandle>> handles(st.num_shards(), nil);
                        bool all_ok = true;
                        for (size_t si = 0; si < st.num_shards(); ++si) {
                            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:st.shard_path(si).c_str()]];
                            handles[si] = [impl_->dev newIOFileHandleWithURL:url error:&io_err];
                            if (handles[si] == nil) {
                                all_ok = false;
                                break;
                            }
                        }
                        if (all_ok) {
                            impl_->cold_mtlio_queue = ioq;
                            impl_->cold_mtlio_event = ioev;
                            impl_->cold_mtlio_handles = std::move(handles);
                            impl_->cold_mtlio_active = true;
                            fprintf(stderr, "[warpgrid-qwen4-metal] Cold-MoE MTLIOCommandQueue enabled (%zu shards)\n",
                                    impl_->cold_mtlio_handles.size());
                        }
                    }
                }
            }
            if (const char* env_nc = std::getenv("WARPGRID_Q4_COLD_MOE_NOCACHE")) {
                impl_->cold_moe_nocache = (std::atoi(env_nc) != 0);
            }
            if (const char* env_ndf = std::getenv("WARPGRID_Q4_NO_DEPTH_FIRST")) {
                impl_->cold_no_depth_first = (std::atoi(env_ndf) != 0);
            }
            if (const char* env_slots = std::getenv("WARPGRID_Q4_COLD_MOE_SLOTS")) {
                int s_ovr = std::atoi(env_slots);
                if (s_ovr >= 16) {
                    int max_e = std::max(16, mem_plan.num_cold_moe_layers * E);
                    impl_->cold_pool_slots = std::min(s_ovr, max_e);
                }
            }
        }

        max_slots = mem_plan.final_slots;
        max_seq_len = mem_plan.final_seq;
        max_batch_tokens = mem_plan.final_chunk;
        if ((!dflash2_dir.empty() || spec_ngram) && max_batch_tokens < (int)kQwen4VerifyMaxTokens) {
            max_batch_tokens = (int)kQwen4VerifyMaxTokens;
        }
        num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);

        fprintf(stderr, "[warpgrid-qwen4-metal] Loading %s on %s (RAM=%.1f GiB, ws=%.2f GiB, dense=%.2f GiB, moe=%.2f GiB [%s], layers=%d: %d linear + %d full, E=%d top-%d, hc=%d, max_seq=%d, slots=%d, low_mem=%d, fp8_dense=%d, nvme_embed=%d, nvme_ple=%d, cold_moe=%d)\n",
                model_dir.c_str(), impl_->dev.name.UTF8String,
                pin.phys_ram_gib, pin.gpu_ws_gib, pin.dense_gib, pin.moe_gib,
                checkpoint_moe_fp8 ? "FP8_B128" : (checkpoint_moe_q3 ? "Q3_G32" : (checkpoint_moe_q2 ? "Q2_G32" : "NVFP4")),
                cfg.num_hidden_layers, cfg.num_linear_layers(), cfg.num_full_layers(),
                cfg.num_experts, cfg.num_experts_per_tok, cfg.hc_count, max_seq_len, max_slots,
                impl_->gpu_low_mem ? 1 : 0, impl_->fp8_dense_active ? 1 : 0,
                impl_->nvme_embed_active ? 1 : 0, impl_->nvme_ple_active ? 1 : 0,
                impl_->cold_moe_active ? 1 : 0);
        if (impl_->cold_moe_active) {
            fprintf(stderr, "[warpgrid-qwen4-metal] Cold-MoE LRU pool: %d/%d layers streamed, pool=%d experts (%.2f GiB), wired budget=%.2f GiB\n",
                    mem_plan.num_cold_moe_layers, cfg.num_hidden_layers,
                    impl_->cold_pool_slots,
                    ((double)impl_->cold_pool_slots * (double)pin.expert_bytes) / kGiB,
                    mem_plan.wired_budget_gib);
        }
        if (max_slots != orig_slots || max_seq_len != orig_seq || max_batch_tokens != orig_chunk) {
            fprintf(stderr, "[warpgrid-qwen4-metal] Memory planner adjusted slots %d->%d, max_seq %d->%d, chunk %d->%d (est KV %.2f GiB <= %.2f GiB)\n",
                    orig_slots, max_slots, orig_seq, max_seq_len, orig_chunk, max_batch_tokens,
                    mem_plan.est_kv_gib, mem_plan.avail_kv_gib);
        }

        auto load_buf = [&](const std::string& name) -> id<MTLBuffer> {
            const auto& info = st.info(name);
            id<MTLBuffer> b = impl_->alloc_buf(info.nbytes);
            if (impl_->gpu_low_mem) {
                st.pread_nocache_slice(name, 0, b.contents, info.nbytes);
            } else {
                st.read_into(name, b.contents, info.nbytes);
            }
            return b;
        };

        // Reusable 64 MiB BF16 staging buffer for streaming GPU BF16->FP8 rowwise quantization
        const size_t kStageBytes = 64u * 1024u * 1024u;
        const bool need_quant_stage = impl_->fp8_dense_active || impl_->head_nvfp4_active || impl_->dense_nvfp4_active;
        id<MTLBuffer> fp8_stage_bf16 = need_quant_stage ? impl_->alloc_buf(kStageBytes) : nil;

        auto load_linear = [&](const std::string& name, bool allow_fp8 = true, bool force_nvfp4 = false) -> MetalQ4Linear {
            MetalQ4Linear lin;
            const auto& info = st.info(name);
            if (info.dtype == "U8" && st.has(name + "_scale") && st.has(name + "_scale_2")) {
                lin.is_nvfp4 = true;
                lin.w = load_buf(name);
                lin.w_sc = load_buf(name + "_scale");
                st.read_into(name + "_scale_2", &lin.w_gs, sizeof(float));
                return lin;
            }
            const bool want_nvfp4 = (force_nvfp4 || (allow_fp8 && impl_->dense_nvfp4_active)) &&
                                    info.dtype == "BF16" && info.shape.size() == 2 &&
                                    (info.shape[1] & 15) == 0 && impl_->pso_quant_nvfp4 != nil;
            if (want_nvfp4) {
                uint32_t N = static_cast<uint32_t>(info.shape[0]);
                uint32_t K = static_cast<uint32_t>(info.shape[1]);
                const float gscale = 1.0f / 64.0f;
                lin.w = impl_->alloc_buf(static_cast<size_t>(N) * static_cast<size_t>(K >> 1u));
                lin.w_sc = impl_->alloc_buf(static_cast<size_t>(N) * static_cast<size_t>(K >> 4u));
                lin.w_gs = gscale;
                lin.is_nvfp4 = true;

                const size_t row_bf16_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
                const uint32_t max_chunk_rows = std::max<uint32_t>(1u, static_cast<uint32_t>(kStageBytes / row_bf16_bytes));
                const uint32_t num_groups = K >> 4u;
                uint32_t row0 = 0u;
                while (row0 < N) {
                    uint32_t rows = std::min<uint32_t>(max_chunk_rows, N - row0);
                    size_t src_off = static_cast<size_t>(row0) * row_bf16_bytes;
                    size_t chunk_bytes = static_cast<size_t>(rows) * row_bf16_bytes;
                    if (impl_->gpu_low_mem) {
                        st.pread_nocache_slice(name, src_off, fp8_stage_bf16.contents, chunk_bytes);
                    } else {
                        st.read_slice(name, src_off, fp8_stage_bf16.contents, chunk_bytes);
                    }
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    Q4QuantNvfp4Params qp{rows, K, gscale};
                    [enc setComputePipelineState:impl_->pso_quant_nvfp4];
                    [enc setBuffer:fp8_stage_bf16 offset:0 atIndex:0];
                    [enc setBuffer:lin.w offset:static_cast<size_t>(row0) * static_cast<size_t>(K >> 1u) atIndex:1];
                    [enc setBuffer:lin.w_sc offset:static_cast<size_t>(row0) * static_cast<size_t>(num_groups) atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((num_groups + 255u) / 256u, rows, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    impl_->commit_and_wait(cb);
                    row0 += rows;
                }
                return lin;
            }
            if (!allow_fp8 || !impl_->fp8_dense_active || info.dtype != "BF16" || info.shape.size() != 2 || (info.shape[1] & 3) != 0) {
                lin.w = load_buf(name);
                return lin;
            }
            uint32_t N = static_cast<uint32_t>(info.shape[0]);
            uint32_t K = static_cast<uint32_t>(info.shape[1]);
            lin.w = impl_->alloc_buf(static_cast<size_t>(N) * static_cast<size_t>(K));
            lin.w_sc = impl_->alloc_buf(static_cast<size_t>(N) * sizeof(float));
            lin.is_fp8 = true;

            const size_t row_bf16_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
            const uint32_t max_chunk_rows = std::max<uint32_t>(1u, static_cast<uint32_t>(kStageBytes / row_bf16_bytes));
            uint32_t row0 = 0u;
            while (row0 < N) {
                uint32_t rows = std::min<uint32_t>(max_chunk_rows, N - row0);
                size_t src_off = static_cast<size_t>(row0) * row_bf16_bytes;
                size_t chunk_bytes = static_cast<size_t>(rows) * row_bf16_bytes;
                if (impl_->gpu_low_mem) {
                    st.pread_nocache_slice(name, src_off, fp8_stage_bf16.contents, chunk_bytes);
                } else {
                    st.read_slice(name, src_off, fp8_stage_bf16.contents, chunk_bytes);
                }
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                QuantParams qp{rows, K};
                [enc setComputePipelineState:impl_->pso_quant_fp8];
                [enc setBuffer:fp8_stage_bf16 offset:0 atIndex:0];
                [enc setBuffer:lin.w offset:static_cast<size_t>(row0) * static_cast<size_t>(K) atIndex:1];
                [enc setBuffer:lin.w_sc offset:static_cast<size_t>(row0) * sizeof(float) atIndex:2];
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                impl_->commit_and_wait(cb);
                row0 += rows;
            }
            return lin;
        };

        auto load_hc = [&](const std::string& prefix, bool with_inject) -> MetalQ4HCWeights {
            MetalQ4HCWeights hc;
            hc.hc_norm = load_buf(prefix + ".hc_norm.weight");
            hc.input_mix_weight_down = load_linear(prefix + ".input_mix_weight_down.weight");
            hc.input_mix_weight_up = load_linear(prefix + ".input_mix_weight_up.weight");
            if (with_inject) {
                hc.block_inject_weight = load_linear(prefix + ".block_inject_weight.weight", false);
            }
            return hc;
        };

        if (impl_->nvme_embed_active) {
            impl_->embed_slice = st.resolve("model.language_model.embed_tokens.weight");
            fprintf(stderr, "[warpgrid-qwen4-metal] NVMe pread() embed_tokens enabled (saved %.2f GiB)\n", pin.embed_gib);
        } else {
            impl_->embed_w = load_linear("model.language_model.embed_tokens.weight", false);
        }
        if (cfg.tie_word_embeddings) {
            impl_->lm_head_w = impl_->embed_w;
        } else {
            impl_->lm_head_w = load_linear("lm_head.weight", true, impl_->head_nvfp4_active);
        }
        impl_->final_hc = load_hc("model.language_model.hyper_connection_mixer", false);

        if (impl_->cold_moe_active && impl_->cold_pool_slots > 0) {
            const size_t S = static_cast<size_t>(impl_->cold_pool_slots);
            impl_->cold_lru.init(impl_->cold_pool_slots);
            impl_->pool_w_gate    = impl_->alloc_buf(S * gate_w_one);
            impl_->pool_w_gate_sc = impl_->alloc_buf(S * gate_sc_one);
            impl_->pool_w_gate_gs = impl_->alloc_buf(S * sizeof(float));
            impl_->pool_w_up      = impl_->alloc_buf(S * gate_w_one);
            impl_->pool_w_up_sc   = impl_->alloc_buf(S * gate_sc_one);
            impl_->pool_w_up_gs   = impl_->alloc_buf(S * sizeof(float));
            impl_->pool_w_down    = impl_->alloc_buf(S * down_w_one);
            impl_->pool_w_down_sc = impl_->alloc_buf(S * down_sc_one);
            impl_->pool_w_down_gs = impl_->alloc_buf(S * sizeof(float));
        }

        int lin_counter = 0;
        int full_counter = 0;
        impl_->layers.resize(cfg.num_hidden_layers);

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            auto& lw = impl_->layers[l];
            std::string lp = "model.language_model.layers." + std::to_string(l);
            lw.is_linear = cfg.is_linear(l);
            if (lw.is_linear) lw.linear_idx = lin_counter++;
            else lw.full_idx = full_counter++;

            lw.attn_hc = load_hc(lp + ".attn_hyper_connection", true);
            lw.mlp_hc = load_hc(lp + ".mlp_hyper_connection", true);

            // PLE (layer 1 when ple_layer_ids = [2])
            int ple_idx = cfg.ple_index_for_layer(l);
            if (ple_idx >= 0) {
                lw.ple.present = true;
                lw.ple.ple_index = ple_idx;
                std::string pp = lp + ".ple";
                lw.ple.conv1d_w = load_buf(pp + ".conv1d.weight");
                lw.ple.key_proj = load_linear(pp + ".key_proj.weight");
                lw.ple.value_proj = load_linear(pp + ".value_proj.weight");
                lw.ple.norm_conv = load_buf(pp + ".norm_conv.weight");
                lw.ple.norm_key = load_buf(pp + ".norm_key.weight");
                lw.ple.norm_query = load_buf(pp + ".norm_query.weight");

                std::string ep = pp + ".ple_embedding";
                if (st.has(ep + ".ngram_embedding.weight_scale")) {
                    const auto& ws_info = st.info(ep + ".ngram_embedding.weight_scale");
                    if (ws_info.dtype == "BF16" && ws_info.nbytes == 2u) {
                        uint16_t raw_bf = 0;
                        st.read_into(ep + ".ngram_embedding.weight_scale", &raw_bf, sizeof(uint16_t));
                        uint32_t bits = static_cast<uint32_t>(raw_bf) << 16;
                        std::memcpy(&lw.ple.ngram_weight_scale, &bits, sizeof(float));
                    } else if (ws_info.dtype == "F16" && ws_info.nbytes == 2u) {
                        uint16_t raw_f16 = 0;
                        st.read_into(ep + ".ngram_embedding.weight_scale", &raw_f16, sizeof(uint16_t));
                        __fp16 h;
                        std::memcpy(&h, &raw_f16, sizeof(uint16_t));
                        lw.ple.ngram_weight_scale = static_cast<float>(h);
                    } else {
                        st.read_into(ep + ".ngram_embedding.weight_scale", &lw.ple.ngram_weight_scale, sizeof(float));
                    }
                }

                if (impl_->nvme_ple_active) {
                    lw.ple.nvme_mode = true;
                    auto load_i64_vec = [&](const std::string& name, size_t min_count) {
                        const auto& info = st.info(name);
                        size_t cnt = info.nbytes / sizeof(int64_t);
                        if (cnt < min_count || (info.nbytes % sizeof(int64_t)) != 0u) {
                            throw std::runtime_error("Invalid PLE metadata tensor: " + name);
                        }
                        std::vector<int64_t> v(cnt);
                        st.read_into(name, v.data(), info.nbytes);
                        return v;
                    };
                    lw.ple.h_multipliers = load_i64_vec(ep + ".layer_multipliers", 3u);
                    lw.ple.h_head_vocab_sizes = load_i64_vec(ep + ".ngram_heads_vocab_sizes", 16u);
                    lw.ple.h_head_offsets = load_i64_vec(ep + ".ngram_heads_offsets", 16u);
                    lw.ple.shard_slices.resize(cfg.split_ngram_parts);
                    for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                        std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                        const auto& m = st.info(sname);
                        if (s == 0) {
                            lw.ple.rows_per_shard = m.shape[0];
                        }
                        lw.ple.shard_slices[s] = st.resolve(sname);
                    }
                    lw.ple.staged_fp8 = impl_->alloc_buf(static_cast<size_t>(max_batch_tokens) * 16u * 128u);
                    fprintf(stderr, "[warpgrid-qwen4-metal] NVMe pread() PLE enabled: %d FP8 shards kept on disk (saved %.2f GiB, scale=%.6f, staging=%.1f KiB)\n",
                            cfg.split_ngram_parts, pin.ple_table_gib, lw.ple.ngram_weight_scale,
                            (double)(static_cast<size_t>(max_batch_tokens) * 2048u) / 1024.0);
                } else {
                    lw.ple.nvme_mode = false;
                    lw.ple.layer_multipliers = load_buf(ep + ".layer_multipliers");
                    lw.ple.head_vocab_sizes = load_buf(ep + ".ngram_heads_vocab_sizes");
                    lw.ple.head_offsets = load_buf(ep + ".ngram_heads_offsets");
                    fprintf(stderr, "[warpgrid-qwen4-metal] Loading %d FP8 PLE n-gram shards (scale=%.6f)...\n",
                            cfg.split_ngram_parts, lw.ple.ngram_weight_scale);
                    lw.ple.shard_bufs.resize(cfg.split_ngram_parts);
                    lw.ple.shard_resources.resize(cfg.split_ngram_parts);
                    lw.ple.shard_ptrs_buf = impl_->alloc_buf(sizeof(uint64_t) * cfg.split_ngram_parts);
                    uint64_t* ptr_tbl = (uint64_t*)lw.ple.shard_ptrs_buf.contents;
                    for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                        std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                        if (s == 0) {
                            const auto& m = st.info(sname);
                            lw.ple.rows_per_shard = m.shape[0];
                        }
                        id<MTLBuffer> sb = load_buf(sname);
                        lw.ple.shard_bufs[s] = sb;
                        lw.ple.shard_resources[s] = sb;
                        ptr_tbl[s] = sb.gpuAddress;
                    }
                }
            }

            auto stack_linears = [&](std::initializer_list<MetalQ4Linear*> parts) -> MetalQ4Linear {
                MetalQ4Linear stacked;
                if (parts.size() == 0) return stacked;
                const MetalQ4Linear* first = *parts.begin();
                bool is_nvfp4 = first->is_nvfp4;
                bool is_fp8 = first->is_fp8;
                float gs = first->w_gs;
                bool has_sc = is_fp8 || is_nvfp4;
                size_t total_w = 0, total_sc = 0;
                for (auto* p : parts) {
                    if (p->is_nvfp4 != is_nvfp4 || p->is_fp8 != is_fp8 || p->w == nil) return stacked;
                    if (is_nvfp4 && p->w_gs != gs) return stacked;
                    if (has_sc && p->w_sc == nil) return stacked;
                    total_w += p->w.length;
                    if (has_sc) total_sc += p->w_sc.length;
                }
                stacked.is_nvfp4 = is_nvfp4;
                stacked.is_fp8 = is_fp8;
                stacked.w_gs = gs;
                stacked.w = impl_->alloc_buf(total_w);
                if (has_sc) stacked.w_sc = impl_->alloc_buf(total_sc);
                size_t w_off = 0, sc_off = 0;
                for (auto* p : parts) {
                    memcpy((uint8_t*)stacked.w.contents + w_off, p->w.contents, p->w.length);
                    size_t w_len = p->w.length;
                    p->w = stacked.w;
                    p->w_off = w_off;
                    w_off += w_len;
                    if (has_sc) {
                        memcpy((uint8_t*)stacked.w_sc.contents + sc_off, p->w_sc.contents, p->w_sc.length);
                        size_t sc_len = p->w_sc.length;
                        p->w_sc = stacked.w_sc;
                        p->w_sc_off = sc_off;
                        sc_off += sc_len;
                    }
                }
                return stacked;
            };

            if (lw.is_linear) {
                std::string ap = lp + ".linear_attn";
                lw.lin_A_log = load_buf(ap + ".A_log");
                lw.lin_dt_bias = load_buf(ap + ".dt_bias");
                lw.lin_conv1d_w = load_buf(ap + ".conv1d.weight");
                lw.lin_in_proj_qkv = load_linear(ap + ".in_proj_qkv.weight");
                lw.lin_in_proj_z = load_linear(ap + ".in_proj_z.weight");
                lw.lin_in_proj_qkvz = stack_linears({&lw.lin_in_proj_qkv, &lw.lin_in_proj_z});
                lw.lin_in_proj_a = load_linear(ap + ".in_proj_a.weight", false);
                lw.lin_in_proj_b = load_linear(ap + ".in_proj_b.weight", false);
                lw.lin_in_proj_ab = stack_linears({&lw.lin_in_proj_a, &lw.lin_in_proj_b});
                lw.lin_norm_w = load_buf(ap + ".norm.weight");
                lw.lin_out_proj = load_linear(ap + ".out_proj.weight");
            } else {
                std::string ap = lp + ".self_attn";
                lw.attn_q_proj = load_linear(ap + ".q_proj.weight");
                lw.attn_k_proj = load_linear(ap + ".k_proj.weight");
                lw.attn_v_proj = load_linear(ap + ".v_proj.weight");
                lw.attn_o_proj = load_linear(ap + ".o_proj.weight");
                lw.attn_q_norm = load_buf(ap + ".q_norm.weight");
                lw.attn_k_norm = load_buf(ap + ".k_norm.weight");
                lw.idx_qk_proj = load_linear(ap + ".indexer.index_qk_proj.weight");
                lw.attn_qkv_idx_proj = stack_linears({&lw.attn_q_proj, &lw.attn_k_proj, &lw.attn_v_proj, &lw.idx_qk_proj});
                lw.idx_q_norm = load_buf(ap + ".indexer.q_layernorm.weight");
                lw.idx_k_norm = load_buf(ap + ".indexer.k_layernorm.weight");
            }

            // MoE router + shared expert
            std::string mp = lp + ".mlp";
            lw.moe_gate = load_linear(mp + ".gate.weight", false);
            lw.shared_gate_proj = load_linear(mp + ".shared_expert.gate_proj.weight");
            lw.shared_up_proj = load_linear(mp + ".shared_expert.up_proj.weight");
            lw.shared_down_proj = load_linear(mp + ".shared_expert.down_proj.weight");
            lw.shared_expert_gate = load_linear(mp + ".shared_expert_gate.weight", false);

            lw.moe_is_q3 = st.has(mp + ".experts.0.gate_proj.weight_q3");
            lw.moe_is_q2 = !lw.moe_is_q3 && st.has(mp + ".experts.0.gate_proj.weight_q2");
            lw.moe_is_fp8 = !lw.moe_is_q3 && !lw.moe_is_q2 && st.has(mp + ".experts.0.gate_proj.weight_scale_inv");
            const size_t l_gate_w = lw.moe_is_fp8 ? ((size_t)inter * (size_t)D)
                                  : (lw.moe_is_q3 ? ((size_t)inter * (3u * (size_t)D / 8u))
                                  : (lw.moe_is_q2 ? ((size_t)inter * ((size_t)D / 4u))
                                                  : ((size_t)inter * ((size_t)D / 2u))));
            const size_t l_gate_sc = lw.moe_is_fp8
                                   ? (fp8_inter_blk * fp8_d_blk * sizeof(float))
                                   : ((lw.moe_is_q3 || lw.moe_is_q2)
                                       ? ((size_t)inter * ((size_t)D / 32u))
                                       : ((size_t)inter * ((size_t)D / 16u)));
            const size_t l_down_w = lw.moe_is_fp8 ? ((size_t)D * (size_t)inter)
                                  : (lw.moe_is_q3 ? ((size_t)D * (3u * (size_t)inter / 8u))
                                  : (lw.moe_is_q2 ? ((size_t)D * ((size_t)inter / 4u))
                                                  : ((size_t)D * ((size_t)inter / 2u))));
            const size_t l_down_sc = lw.moe_is_fp8
                                   ? (fp8_d_blk * fp8_inter_blk * sizeof(float))
                                   : ((lw.moe_is_q3 || lw.moe_is_q2)
                                       ? ((size_t)D * ((size_t)inter / 32u))
                                       : ((size_t)D * ((size_t)inter / 16u)));
            const char* w_suf  = lw.moe_is_q3 ? ".weight_q3"         : (lw.moe_is_q2 ? ".weight_q2"         : ".weight");
            const char* sc_suf = lw.moe_is_fp8 ? ".weight_scale_inv" : (lw.moe_is_q3 ? ".weight_q3_scale"   : (lw.moe_is_q2 ? ".weight_q2_scale"   : ".weight_scale"));
            const char* gs_suf = lw.moe_is_q3 ? ".weight_q3_scale_2" : (lw.moe_is_q2 ? ".weight_q2_scale_2" : ".weight_scale_2");
            if (impl_->cold_moe_active && l >= mem_plan.num_resident_moe_layers) {
                if (l_gate_w != gate_w_one || l_gate_sc != gate_sc_one ||
                    l_down_w != down_w_one || l_down_sc != down_sc_one) {
                    throw std::runtime_error(
                        "Mixed MoE quantization in Cold-MoE layer " + std::to_string(l) +
                        " does not match global Cold-MoE pool format");
                }
                lw.moe_cold = true;
                lw.cold_experts.resize(E);
                const std::string exp_base = mp + ".experts.";
                for (int e = 0; e < E; ++e) {
                    const std::string ep = exp_base + std::to_string(e);
                    auto& es = lw.cold_experts[static_cast<size_t>(e)];
                    es.w_gate    = st.resolve(ep + ".gate_proj" + w_suf);
                    es.w_gate_sc = st.resolve(ep + ".gate_proj" + sc_suf);
                    if (!lw.moe_is_fp8) es.w_gate_gs = st.resolve(ep + ".gate_proj" + gs_suf);
                    es.w_up      = st.resolve(ep + ".up_proj" + w_suf);
                    es.w_up_sc   = st.resolve(ep + ".up_proj" + sc_suf);
                    if (!lw.moe_is_fp8) es.w_up_gs   = st.resolve(ep + ".up_proj" + gs_suf);
                    es.w_down    = st.resolve(ep + ".down_proj" + w_suf);
                    es.w_down_sc = st.resolve(ep + ".down_proj" + sc_suf);
                    if (!lw.moe_is_fp8) es.w_down_gs = st.resolve(ep + ".down_proj" + gs_suf);
                }
            } else {
                lw.moe_cold = false;

                lw.w_gate    = impl_->alloc_buf((size_t)E * l_gate_w);
                lw.w_gate_sc = impl_->alloc_buf((size_t)E * l_gate_sc);
                lw.w_gate_gs = impl_->alloc_buf((size_t)E * sizeof(float));
                lw.w_up      = impl_->alloc_buf((size_t)E * l_gate_w);
                lw.w_up_sc   = impl_->alloc_buf((size_t)E * l_gate_sc);
                lw.w_up_gs   = impl_->alloc_buf((size_t)E * sizeof(float));
                lw.w_down    = impl_->alloc_buf((size_t)E * l_down_w);
                lw.w_down_sc = impl_->alloc_buf((size_t)E * l_down_sc);
                lw.w_down_gs = impl_->alloc_buf((size_t)E * sizeof(float));

                uint8_t* p_wg = (uint8_t*)lw.w_gate.contents;
                uint8_t* p_wg_sc = (uint8_t*)lw.w_gate_sc.contents;
                float*   p_wg_gs = (float*)lw.w_gate_gs.contents;
                uint8_t* p_wu = (uint8_t*)lw.w_up.contents;
                uint8_t* p_wu_sc = (uint8_t*)lw.w_up_sc.contents;
                float*   p_wu_gs = (float*)lw.w_up_gs.contents;
                uint8_t* p_wd = (uint8_t*)lw.w_down.contents;
                uint8_t* p_wd_sc = (uint8_t*)lw.w_down_sc.contents;
                float*   p_wd_gs = (float*)lw.w_down_gs.contents;

                for (int e = 0; e < E; ++e) {
                    std::string ep = mp + ".experts." + std::to_string(e);
                    st.read_into(ep + ".gate_proj" + w_suf,  p_wg    + (size_t)e * l_gate_w,  l_gate_w);
                    st.read_into(ep + ".gate_proj" + sc_suf, p_wg_sc + (size_t)e * l_gate_sc, l_gate_sc);
                    if (lw.moe_is_fp8) p_wg_gs[e] = 1.0f;
                    else st.read_into(ep + ".gate_proj" + gs_suf, &p_wg_gs[e], sizeof(float));

                    st.read_into(ep + ".up_proj" + w_suf,    p_wu    + (size_t)e * l_gate_w,  l_gate_w);
                    st.read_into(ep + ".up_proj" + sc_suf,   p_wu_sc + (size_t)e * l_gate_sc, l_gate_sc);
                    if (lw.moe_is_fp8) p_wu_gs[e] = 1.0f;
                    else st.read_into(ep + ".up_proj" + gs_suf, &p_wu_gs[e], sizeof(float));

                    st.read_into(ep + ".down_proj" + w_suf,  p_wd    + (size_t)e * l_down_w,  l_down_w);
                    st.read_into(ep + ".down_proj" + sc_suf, p_wd_sc + (size_t)e * l_down_sc, l_down_sc);
                    if (lw.moe_is_fp8) p_wd_gs[e] = 1.0f;
                    else st.read_into(ep + ".down_proj" + gs_suf, &p_wd_gs[e], sizeof(float));
                }
            }
        }

        if (impl_->cold_moe_active && impl_->cold_pool_slots > 0 && !expert_freq_profile_disabled()) {
            Sha256Hasher fp_sha;
            uint64_t dims[4] = {
                static_cast<uint64_t>(cfg.num_hidden_layers),
                static_cast<uint64_t>(cfg.num_experts),
                static_cast<uint64_t>(cfg.hidden_size),
                static_cast<uint64_t>(cfg.moe_intermediate_size)
            };
            fp_sha.update(dims, sizeof(dims));
            for (const char* fname : {"config.json", "model.safetensors.index.json"}) {
                std::ifstream cf(model_dir + "/" + fname, std::ios::binary);
                if (cf) {
                    std::string buf((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                    fp_sha.update(buf.data(), buf.size());
                }
            }
            {
                std::vector<std::filesystem::path> shards;
                std::error_code ec;
                for (const auto& ent : std::filesystem::directory_iterator(model_dir, ec)) {
                    if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") {
                        shards.push_back(ent.path());
                    }
                }
                std::sort(shards.begin(), shards.end());
                for (const auto& sp : shards) {
                    uint64_t fsz = static_cast<uint64_t>(std::filesystem::file_size(sp, ec));
                    uint64_t mtime = static_cast<uint64_t>(std::filesystem::last_write_time(sp, ec).time_since_epoch().count());
                    fp_sha.update(&fsz, sizeof(fsz));
                    fp_sha.update(&mtime, sizeof(mtime));
                    std::ifstream sf(sp, std::ios::binary);
                    if (sf) {
                        char sbuf[4096];
                        sf.read(sbuf, sizeof(sbuf));
                        if (sf.gcount() > 0) fp_sha.update(sbuf, static_cast<size_t>(sf.gcount()));
                    }
                }
            }
            impl_->cold_num_experts = cfg.num_experts;
            impl_->cold_freq_fingerprint = fp_sha.finalize_u64();
            impl_->cold_freq_profile_path = default_expert_freq_profile_path(ssd_cache_dir, impl_->cold_freq_fingerprint);
            if (!impl_->cold_freq_profile_path.empty()) {
                ExpertFreqProfileData loaded;
                if (load_expert_freq_profile(impl_->cold_freq_profile_path, impl_->cold_freq_fingerprint,
                                             static_cast<uint32_t>(cfg.num_hidden_layers),
                                             static_cast<uint32_t>(cfg.num_experts), loaded) &&
                    !loaded.entries.empty()) {
                    std::vector<ExpertFreqEntry> cold_entries;
                    cold_entries.reserve(loaded.entries.size());
                    for (const auto& e : loaded.entries) {
                        if (e.layer < impl_->layers.size() &&
                            e.expert < impl_->layers[e.layer].cold_experts.size()) {
                            cold_entries.push_back(e);
                        }
                    }
                    auto prewarmed = impl_->cold_lru.prewarm_from_profile(cold_entries, impl_->cold_pool_slots);
                    for (const auto& pw : prewarmed) {
                        impl_->load_cold_expert_into_slot(
                            impl_->layers[pw.first.layer],
                            static_cast<int>(pw.first.expert),
                            pw.second);
                    }
                }
            }
        }
        if (want_vision && impl_->pso_vis_layernorm != nil && impl_->pso_vis_bidir_attn != nil &&
            impl_->pso_vis_scatter_embeds != nil) {
            impl_->vis_hidden = cfg.vision_hidden_size;
            impl_->vis_layers = cfg.vision_depth;
            impl_->vis_heads = cfg.vision_num_heads;
            impl_->vis_head_dim = cfg.vision_hidden_size / cfg.vision_num_heads;
            impl_->vis_inter = cfg.vision_intermediate_size;
            impl_->vis_patch = cfg.vision_patch_size;
            impl_->vis_merge = cfg.vision_spatial_merge_size;
            impl_->vis_temporal = cfg.vision_temporal_patch_size;
            impl_->vis_in_channels = cfg.vision_in_channels;
            impl_->vis_posemb_grid = static_cast<int>(std::lround(std::sqrt((double)cfg.vision_num_position_embeddings)));
            impl_->vis_text_hidden = cfg.vision_out_hidden_size;
            impl_->vis_ln_eps = cfg.vision_layer_norm_eps;
            impl_->vis_rope_theta = cfg.vision_rope_theta;

            const auto& pe_info = st.info("model.visual.patch_embed.proj.weight");
            std::vector<uint16_t> raw_pe(pe_info.nbytes / sizeof(uint16_t));
            st.read_into("model.visual.patch_embed.proj.weight", raw_pe.data(), pe_info.nbytes);
            auto folded_pe = fold_conv3d_patch_embed_to_hwc_bf16(
                raw_pe.data(), impl_->vis_hidden, impl_->vis_in_channels, impl_->vis_temporal, impl_->vis_patch);
            impl_->vis_patch_emb_w = impl_->alloc_buf(folded_pe.size() * sizeof(uint16_t));
            memcpy(impl_->vis_patch_emb_w.contents, folded_pe.data(), folded_pe.size() * sizeof(uint16_t));

            impl_->vis_patch_emb_b = load_buf("model.visual.patch_embed.proj.bias");
            impl_->vis_pos_emb = load_buf("model.visual.pos_embed.weight");

            impl_->vis_layer_weights.resize(static_cast<size_t>(impl_->vis_layers));
            for (int l = 0; l < impl_->vis_layers; ++l) {
                std::string p = "model.visual.blocks." + std::to_string(l) + ".";
                auto& lw = impl_->vis_layer_weights[static_cast<size_t>(l)];
                lw.norm1_w = load_buf(p + "norm1.weight");
                lw.norm1_b = load_buf(p + "norm1.bias");
                lw.norm2_w = load_buf(p + "norm2.weight");
                lw.norm2_b = load_buf(p + "norm2.bias");
                lw.qkv_w = load_buf(p + "attn.qkv.weight");
                lw.qkv_b = load_buf(p + "attn.qkv.bias");
                lw.proj_w = load_buf(p + "attn.proj.weight");
                lw.proj_b = load_buf(p + "attn.proj.bias");
                lw.fc1_w = load_buf(p + "mlp.linear_fc1.weight");
                lw.fc1_b = load_buf(p + "mlp.linear_fc1.bias");
                lw.fc2_w = load_buf(p + "mlp.linear_fc2.weight");
                lw.fc2_b = load_buf(p + "mlp.linear_fc2.bias");
            }
            impl_->vis_merger_norm_w = load_buf("model.visual.merger.norm.weight");
            impl_->vis_merger_norm_b = load_buf("model.visual.merger.norm.bias");
            impl_->vis_merger_fc1_w = load_buf("model.visual.merger.linear_fc1.weight");
            impl_->vis_merger_fc1_b = load_buf("model.visual.merger.linear_fc1.bias");
            impl_->vis_merger_fc2_w = load_buf("model.visual.merger.linear_fc2.weight");
            impl_->vis_merger_fc2_b = load_buf("model.visual.merger.linear_fc2.bias");
            impl_->vision_loaded = true;
            fprintf(stderr, "[warpgrid-qwen4-metal] Loaded Qwen4 Vision Tower (%d layers, D=%d -> %d, %d heads, patch=%d, BF16)\n",
                    impl_->vis_layers, impl_->vis_hidden, impl_->vis_text_hidden, impl_->vis_heads, impl_->vis_patch);
        } else if (disable_vision && cfg.has_vision) {
            fprintf(stderr, "[warpgrid-qwen4-metal] Vision encoder skipped (--no-vision)\n");
        }

        fp8_stage_bf16 = nil;
        if (impl_->gpu_low_mem) {
            st.advise_dontneed();
        }

        // Allocate per-slot state
        int n_lin = cfg.num_linear_layers();
        int n_full = cfg.num_full_layers();
        int lin_conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
                           cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        int hc_D = cfg.hc_count * D;
        int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        impl_->max_groups = max_seq_len / cfg.indexer_compress_ratio + 2;

        impl_->slots.resize(max_slots);
        impl_->slot_block_table.assign(max_slots, {});
        impl_->slot_prefilled_pos.assign(max_slots, 0);
        impl_->slot_saved_blocks.assign(max_slots, 0);
        for (int s = 0; s < max_slots; ++s) {
            auto& sl = impl_->slots[s];
            sl.lin_conv_state.resize(n_lin);
            sl.lin_ssm_state.resize(n_lin);
            for (int i = 0; i < n_lin; ++i) {
                sl.lin_conv_state[i] = impl_->alloc_buf(sizeof(uint16_t) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim);
                sl.lin_ssm_state[i] = impl_->alloc_buf(sizeof(float) * cfg.linear_num_value_heads *
                                                       cfg.linear_key_head_dim * cfg.linear_value_head_dim);
            }
            sl.k_cache.resize(n_full);
            sl.v_cache.resize(n_full);
            sl.kv_nvme_fd_k.assign(n_full, -1);
            sl.kv_nvme_fd_v.assign(n_full, -1);
            sl.idx_k_tail.resize(n_full);
            sl.idx_comp_k.resize(n_full);
            for (int i = 0; i < n_full; ++i) {
                if (impl_->kv_nvme_active) {
                    auto make_kv_tmp = [&]() -> int {
                        std::string dir = !ssd_cache_dir.empty() ? ssd_cache_dir : "/tmp";
                        size_t comma = dir.find(',');
                        if (comma != std::string::npos) dir = dir.substr(0, comma);
                        std::error_code ec;
                        std::filesystem::create_directories(dir, ec);
                        std::string tmpl = dir + "/wg_q4_kv_XXXXXX";
                        std::vector<char> buf(tmpl.begin(), tmpl.end());
                        buf.push_back('\0');
                        int fd = ::mkstemp(buf.data());
                        if (fd < 0) throw std::runtime_error("Failed to create Qwen4 KV NVMe backing file in " + dir);
                        ::unlink(buf.data());
                        return fd;
                    };
                    sl.kv_nvme_fd_k[i] = make_kv_tmp();
                    sl.kv_nvme_fd_v[i] = make_kv_tmp();
                } else {
                    size_t kv_bytes = sizeof(uint16_t) * (size_t)max_seq_len * cfg.num_key_value_heads * cfg.head_dim;
                    sl.k_cache[i] = impl_->alloc_buf(kv_bytes);
                    sl.v_cache[i] = impl_->alloc_buf(kv_bytes);
                }
                sl.idx_k_tail[i] = impl_->alloc_buf(sizeof(uint16_t) * cfg.indexer_compress_ratio * cfg.indexer_head_dim);
                sl.idx_comp_k[i] = impl_->alloc_buf(sizeof(uint16_t) * (size_t)impl_->max_groups * cfg.indexer_head_dim);
            }
            sl.ple_tok_hist = impl_->alloc_buf(sizeof(int64_t) * std::max(2, cfg.ngram_size - 1));
            sl.ple_conv_state = impl_->alloc_buf(sizeof(uint16_t) * ple_conv_state_len * hc_D);
            reset_cache(s);
        }

        Qwen4VerifySnapshotPlanInput vsin;
        vsin.num_linear_layers = n_lin;
        vsin.num_full_layers = n_full;
        vsin.slots = max_slots;
        if (n_lin > 0) {
            vsin.lin_conv_state_bytes = impl_->slots[0].lin_conv_state[0].length;
            vsin.lin_ssm_state_bytes = impl_->slots[0].lin_ssm_state[0].length;
        }
        if (n_full > 0) vsin.idx_k_tail_bytes = impl_->slots[0].idx_k_tail[0].length;
        vsin.ple_conv_state_bytes = impl_->slots[0].ple_conv_state.length;
        vsin.dflash2_requested = !dflash2_dir.empty();
        vsin.dflash2_pipelines_ready = df2_pipelines_ready;
        vsin.spec_ngram = spec_ngram;
        vsin.cold_moe_active = impl_->cold_moe_active;
        const Qwen4VerifySnapshotPlan verify_plan = plan_qwen4_verify_snapshots(vsin);

        // RadixPrefixCache paged KV block pool + boundary snapshots (budgeted against remaining wired budget)
        if (prefix_cache_enabled) {
            double free_budget_gib = std::max(0.0, mem_plan.wired_budget_gib - mem_plan.est_total_gib);
            size_t conv_bytes = sizeof(uint16_t) * (size_t)(cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
            size_t ssm_bytes = sizeof(float) * (size_t)cfg.linear_num_value_heads *
                               cfg.linear_key_head_dim * cfg.linear_value_head_dim;
            size_t tail_bytes = sizeof(uint16_t) * (size_t)cfg.indexer_compress_ratio * cfg.indexer_head_dim;
            size_t ple_conv_bytes = sizeof(uint16_t) * (size_t)ple_conv_state_len * hc_D;
            size_t ple_hist_bytes = sizeof(int64_t) * (size_t)std::max(2, cfg.ngram_size - 1);
            double one_snap_gib = (double)(n_lin * (conv_bytes + ssm_bytes) +
                                  n_full * tail_bytes + ple_conv_bytes + ple_hist_bytes) / kGiB;
            double prefix_budget_gib = std::max(0.0, free_budget_gib * 0.75);

            int req_snaps = 0;
            bool ssd_forced = false;
            if (!impl_->gpu_low_mem && !impl_->cold_moe_active && free_budget_gib >= 1.0) {
                req_snaps = compute_budgeted_num_snapshots(prefix_budget_gib, one_snap_gib, 0, 128, 0.25);
            } else if (!ssd_cache_dir.empty()) {
                req_snaps = 2;
                ssd_forced = true;
            }
            if (const char* env_sn = std::getenv("WARPGRID_Q4_SNAPSHOTS")) {
                req_snaps = std::max(0, std::atoi(env_sn));
            }
            if (req_snaps > 0 && n_full > 0 && !impl_->kv_nvme_active) {
                size_t blk_kv_elems = (size_t)kKvBlockSize * cfg.num_key_value_heads * cfg.head_dim;
                size_t blk_idx_elems = (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * cfg.indexer_head_dim;
                size_t bytes_per_block = (size_t)n_full * (2u * blk_kv_elems + blk_idx_elems) * sizeof(uint16_t);
                int blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
                int desired_blocks = max_slots * blocks_per_seq;
                double rem_for_pool_gib = std::max(0.0, prefix_budget_gib - (double)req_snaps * one_snap_gib);
                double cap_gb = ssd_forced ? 1.0 : std::min((pin.phys_ram_gib >= 60.0) ? 8.0 : 4.0, rem_for_pool_gib);
                if (const char* pg = std::getenv("WARPGRID_Q4_PREFIX_GB")) {
                    cap_gb = std::max(0.5, std::atof(pg));
                }
                int cap_blocks = (bytes_per_block > 0) ? (int)((cap_gb * kGiB) / (double)bytes_per_block) : 0;
                if (req_snaps > 0 && cap_blocks >= std::min(256, blocks_per_seq)) {
                    num_kv_blocks = std::max(std::min(256, blocks_per_seq), std::min(desired_blocks, cap_blocks));
                    num_snapshots = req_snaps;

                    impl_->kv_pool_k.resize(n_full);
                    impl_->kv_pool_v.resize(n_full);
                    impl_->kv_pool_idx_comp_k.resize(n_full);
                    for (int fi = 0; fi < n_full; ++fi) {
                        impl_->kv_pool_k[fi] = impl_->alloc_buf(sizeof(uint16_t) * (size_t)num_kv_blocks * blk_kv_elems);
                        impl_->kv_pool_v[fi] = impl_->alloc_buf(sizeof(uint16_t) * (size_t)num_kv_blocks * blk_kv_elems);
                        impl_->kv_pool_idx_comp_k[fi] = impl_->alloc_buf(sizeof(uint16_t) * (size_t)num_kv_blocks * blk_idx_elems);
                    }

                    impl_->snapshots.resize(num_snapshots);
                    for (int s = 0; s < num_snapshots; ++s) {
                        auto& sn = impl_->snapshots[s];
                        sn.pos = 0;
                        sn.lin_conv_state.resize(n_lin);
                        sn.lin_ssm_state.resize(n_lin);
                        for (int li = 0; li < n_lin; ++li) {
                            sn.lin_conv_state[li] = impl_->alloc_buf(conv_bytes);
                            sn.lin_ssm_state[li] = impl_->alloc_buf(ssm_bytes);
                        }
                        sn.idx_k_tail.resize(n_full);
                        for (int fi = 0; fi < n_full; ++fi) {
                            sn.idx_k_tail[fi] = impl_->alloc_buf(tail_bytes);
                        }
                        sn.ple_tok_hist = impl_->alloc_buf(ple_hist_bytes);
                        sn.ple_conv_state = impl_->alloc_buf(ple_conv_bytes);
                    }
                    double pool_gb = (double)num_kv_blocks * (double)bytes_per_block / kGiB;
                    double snap_gb = (double)num_snapshots * one_snap_gib;
                    fprintf(stderr, "[warpgrid-qwen4-metal] RadixPrefixCache enabled: %d KV blocks (%.2f GiB) + %d boundary snapshots (%.2f GiB, budget=%.2f GiB)\n",
                            num_kv_blocks, pool_gb, num_snapshots, snap_gb, free_budget_gib);
                }
            }
        }

        // Allocate scratch buffers
        size_t T = (size_t)max_batch_tokens;
        int q_dim = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        int idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
        int grp_budget = std::min(impl_->max_groups, cfg.indexer_budget / cfg.indexer_compress_ratio);
        int val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;

        impl_->b_dummy         = impl_->alloc_buf(64);
        impl_->b_tokens        = impl_->alloc_buf(sizeof(int32_t) * T);
        impl_->b_argmax        = impl_->alloc_buf(sizeof(int32_t));
        impl_->b_argmax_vals   = impl_->alloc_buf(sizeof(float) * 256);
        impl_->b_argmax_idxs   = impl_->alloc_buf(sizeof(int32_t) * 256);
        impl_->b_embed         = impl_->alloc_buf(sizeof(uint16_t) * T * D);
        impl_->b_hyper         = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_hyper_norm    = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_hc_down       = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.hc_lowrank);
        impl_->b_hc_up         = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_hc_inj        = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.hc_count);
        impl_->b_hc_inj_part   = impl_->alloc_buf(sizeof(float) * 32u * 8u * (size_t)cfg.hc_count);
        impl_->b_mixed         = impl_->alloc_buf(sizeof(uint16_t) * T * D);
        impl_->b_sub_out       = impl_->alloc_buf(sizeof(uint16_t) * T * D);

        impl_->b_ple_emb       = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.ple_embed_dim);
        impl_->b_ple_key       = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_ple_val       = impl_->alloc_buf(sizeof(uint16_t) * T * D);
        impl_->b_ple_qnorm     = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_ple_gv        = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_ple_gv_norm   = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);

        impl_->b_lin_qkv       = impl_->alloc_buf(sizeof(uint16_t) * T * lin_conv_dim);
        impl_->b_lin_qkv_conv  = impl_->alloc_buf(sizeof(uint16_t) * T * lin_conv_dim);
        impl_->b_lin_z         = impl_->alloc_buf(sizeof(uint16_t) * T * val_dim);
        impl_->b_lin_qkvz      = impl_->alloc_buf(sizeof(uint16_t) * (size_t)(lin_conv_dim + val_dim));
        impl_->b_lin_a         = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.linear_num_value_heads);
        impl_->b_lin_b         = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.linear_num_value_heads);
        impl_->b_lin_ab        = impl_->alloc_buf(sizeof(uint16_t) * (size_t)(cfg.linear_num_value_heads * 2));
        impl_->b_lin_out       = impl_->alloc_buf(sizeof(uint16_t) * T * val_dim);
        if (const char* ev = std::getenv("WARPGRID_Q4_CHUNK_DN")) {
            impl_->disable_chunk_dn = (std::atoi(ev) == 0);
        }
        if (const char* ev = std::getenv("WARPGRID_Q4_NO_CHUNK_DN")) {
            if (std::atoi(ev) != 0) impl_->disable_chunk_dn = true;
        }
        if (const char* ev = std::getenv("WARPGRID_Q4_NO_TILED_QSA")) {
            impl_->disable_tiled_qsa = (std::atoi(ev) != 0);
        }
        if (T >= 64u && cfg.linear_value_head_dim == 128 && cfg.num_linear_layers() > 0 && !impl_->disable_chunk_dn) {
            uint32_t max_nc = (uint32_t)(T / 64u);
            size_t hb = (size_t)cfg.linear_num_value_heads * (size_t)max_nc;
            impl_->dn_max_chunks = max_nc;
            impl_->b_dn_Q      = impl_->alloc_buf(sizeof(uint16_t) * hb * 64u * 128u);
            impl_->b_dn_K      = impl_->alloc_buf(sizeof(uint16_t) * hb * 64u * 128u);
            impl_->b_dn_Qs     = impl_->alloc_buf(sizeof(uint16_t) * hb * 64u * 128u);
            impl_->b_dn_Ks     = impl_->alloc_buf(sizeof(uint16_t) * hb * 64u * 128u);
            impl_->b_dn_Kbg    = impl_->alloc_buf(sizeof(uint16_t) * hb * 64u * 128u);
            impl_->b_dn_Vb     = impl_->alloc_buf(sizeof(uint16_t) * hb * 64u * 128u);
            impl_->b_dn_A      = impl_->alloc_buf(sizeof(float)    * hb * 64u * 64u);
            impl_->b_dn_M      = impl_->alloc_buf(sizeof(float)    * hb * 64u * 64u);
            impl_->b_dn_Twy    = impl_->alloc_buf(sizeof(uint16_t) * hb * 64u * 64u);
            impl_->b_dn_M_bf16 = impl_->alloc_buf(sizeof(uint16_t) * hb * 64u * 64u);
            impl_->b_dn_G      = impl_->alloc_buf(sizeof(float)    * hb * 64u);
            impl_->b_dn_beta   = impl_->alloc_buf(sizeof(float)    * hb * 64u);
            impl_->b_dn_Glast  = impl_->alloc_buf(sizeof(float)    * hb);
        }

        impl_->b_attn_qproj    = impl_->alloc_buf(sizeof(uint16_t) * T * q_dim * 2);
        impl_->b_attn_q        = impl_->alloc_buf(sizeof(uint16_t) * T * q_dim);
        impl_->b_attn_gate     = impl_->alloc_buf(sizeof(uint16_t) * T * q_dim);
        impl_->b_attn_k        = impl_->alloc_buf(sizeof(uint16_t) * T * kv_dim);
        impl_->b_attn_v        = impl_->alloc_buf(sizeof(uint16_t) * T * kv_dim);
        impl_->b_attn_out      = impl_->alloc_buf(sizeof(uint16_t) * T * q_dim);
        impl_->b_idx_qk        = impl_->alloc_buf(sizeof(uint16_t) * T * idx_qk_dim);
        impl_->b_attn_qkv_idx  = impl_->alloc_buf(sizeof(uint16_t) * (size_t)(q_dim * 2 + kv_dim * 2 + idx_qk_dim));
        impl_->b_idx_q         = impl_->alloc_buf(sizeof(uint16_t) * T * idx_q_dim);
        impl_->b_qsa_scores    = impl_->alloc_buf(sizeof(float) * T * impl_->max_groups);
        impl_->b_qsa_sel       = impl_->alloc_buf(sizeof(int32_t) * T * grp_budget);
        if (impl_->kv_nvme_active) {
            impl_->b_kv_stage_k    = impl_->alloc_buf(sizeof(uint16_t) * T * (size_t)kv_dim);
            impl_->b_kv_stage_v    = impl_->alloc_buf(sizeof(uint16_t) * T * (size_t)kv_dim);
            impl_->b_qsa_sel_local = impl_->alloc_buf(sizeof(int32_t) * T * (size_t)grp_budget);
            impl_->b_qsa_tail_loc  = impl_->alloc_buf(sizeof(uint32_t) * T);
            uint32_t init_g = std::max<uint32_t>(1024u, (uint32_t)((cfg.indexer_budget + (int)T) / cfg.indexer_compress_ratio + 4));
            impl_->ensure_kv_gather_bufs(init_g, (uint32_t)cfg.indexer_compress_ratio, (uint32_t)kv_dim);
            fprintf(stderr, "[warpgrid-qwen4-metal] QSA Sparse KV NVMe offload enabled (max_seq=%d, idx_comp_k=%.2f GiB)\n",
                    max_seq_len,
                    (double)((size_t)max_slots * (size_t)n_full * (size_t)impl_->max_groups * (size_t)cfg.indexer_head_dim * 2u) / kGiB);
        }
        impl_->b_attn_part_o   = impl_->alloc_buf(sizeof(float) * 8u * (size_t)cfg.num_attention_heads * 16u * (size_t)cfg.head_dim);
        impl_->b_attn_part_ml  = impl_->alloc_buf(sizeof(float) * 8u * (size_t)cfg.num_attention_heads * 16u * 2u);

        impl_->b_router_logits = impl_->alloc_buf(sizeof(uint16_t) * T * E);
        impl_->b_topk_ids      = impl_->alloc_buf(sizeof(int32_t) * T * cfg.num_experts_per_tok);
        impl_->b_topk_weights  = impl_->alloc_buf(sizeof(float) * T * cfg.num_experts_per_tok);
        if (impl_->cold_moe_active) {
            impl_->b_topk_pool_ids = impl_->alloc_buf(sizeof(int32_t) * T * cfg.num_experts_per_tok);
            if (impl_->cold_pool_slots < E) {
                impl_->b_sub_out_wave = impl_->alloc_buf(sizeof(uint16_t) * T * D);
            }
        }
        impl_->b_moe_act       = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.num_experts_per_tok * inter);
        impl_->b_moe_expert_off = impl_->alloc_buf(sizeof(uint32_t) * (size_t)(E + 1));
        impl_->b_moe_expert_cnt = impl_->alloc_buf(sizeof(uint32_t) * (size_t)E);
        if (!impl_->cold_moe_active) {
            impl_->b_moe_sorted_tk  = impl_->alloc_buf(sizeof(int32_t) * T * (size_t)cfg.num_experts_per_tok);
            impl_->b_moe_down_tmp   = impl_->alloc_buf(sizeof(uint16_t) * T * (size_t)cfg.num_experts_per_tok * (size_t)D);
            impl_->b_moe_active_experts = impl_->alloc_buf(sizeof(uint32_t) * (size_t)E);
            impl_->b_moe_indirect_gu = impl_->alloc_buf(sizeof(uint32_t) * 3u);
            impl_->b_moe_indirect_dn = impl_->alloc_buf(sizeof(uint32_t) * 3u);
        }
        impl_->b_shared_gate   = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.shared_expert_intermediate_size);
        impl_->b_shared_up     = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.shared_expert_intermediate_size);
        impl_->b_shared_out    = impl_->alloc_buf(sizeof(uint16_t) * T * D);
        impl_->b_shared_glogit = impl_->alloc_buf(sizeof(uint16_t) * T);

        impl_->b_logits        = impl_->alloc_buf(sizeof(uint16_t) * (size_t)cfg.vocab_size);
        impl_->b_logits_f32    = impl_->alloc_buf(sizeof(float) * (size_t)cfg.vocab_size);

        // Optional DFlash2 speculative drafter
        if (verify_plan.dflash2_enabled) {
            std::ifstream cf(dflash2_dir + "/config.json");
            if (!cf) throw std::runtime_error("Cannot open Qwen4 DFlash2 config.json: " + dflash2_dir);
            std::stringstream ss;
            ss << cf.rdbuf();
            auto dcfg = json::parse(ss.str());

            impl_->df2_num_layers = (int)dcfg["num_hidden_layers"].as_int(5);
            impl_->df2_hidden = (int)dcfg["hidden_size"].as_int(cfg.hidden_size);
            impl_->df2_heads = (int)dcfg["num_attention_heads"].as_int(16);
            impl_->df2_kv_heads = (int)dcfg["num_key_value_heads"].as_int(2);
            impl_->df2_head_dim = (int)dcfg["head_dim"].as_int(128);
            impl_->df2_inter = (int)dcfg["intermediate_size"].as_int(6144);
            impl_->df2_window = (int)dcfg["sliding_window"].as_int(2048);
            impl_->df2_kv_cap = impl_->df2_window;
            impl_->df2_rope_theta = (float)dcfg["rope_theta"].as_double(10000000.0);
            impl_->df2_eps = (float)dcfg["rms_norm_eps"].as_double(1e-6);
            if (dcfg.contains("dflash_config") && dcfg["dflash_config"].is_object()) {
                const auto& dc = dcfg["dflash_config"];
                impl_->df2_block = (int)dc["block_size"].as_int(8);
                impl_->df2_group_size = (int)dc["conv_group_size"].as_int(16);
                impl_->df2_sel_rank = (int)dc["selector_rank"].as_int(256);
                if (impl_->df2_sel_rank <= 0) {
                    throw std::runtime_error("DFlash2 config has invalid selector_rank: " + std::to_string(impl_->df2_sel_rank));
                }
                impl_->df2_mask_id = (int32_t)dc["mask_token_id"].as_int(248077);
                if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
                    impl_->df2_target_layer_ids.clear();
                    for (const auto& x : dc["target_layer_ids"].arr) {
                        impl_->df2_target_layer_ids.push_back((int)x.as_int());
                    }
                }
            }

            SafetensorsFile dfst;
            dfst.open(dflash2_dir);
            auto load_df_buf = [&](const std::string& name) -> id<MTLBuffer> {
                const auto& info = dfst.info(name);
                id<MTLBuffer> b = impl_->alloc_buf(info.nbytes);
                dfst.read_into(name, b.contents, info.nbytes);
                return b;
            };
            auto load_df_lin = [&](const std::string& name, bool allow_fp8 = true) -> MetalQ4Linear {
                MetalQ4Linear lin;
                const auto& info = dfst.info(name);
                if (!allow_fp8 || !impl_->fp8_dense_active || info.dtype != "BF16" || info.shape.size() != 2 || (info.shape[1] & 3) != 0) {
                    lin.w = load_df_buf(name);
                    return lin;
                }
                uint32_t N = static_cast<uint32_t>(info.shape[0]);
                uint32_t K = static_cast<uint32_t>(info.shape[1]);
                id<MTLBuffer> raw = load_df_buf(name);
                lin.w = impl_->alloc_buf((size_t)N * (size_t)K);
                lin.w_sc = impl_->alloc_buf((size_t)N * sizeof(float));
                lin.is_fp8 = true;
                id<MTLCommandBuffer> qcb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> qenc = [qcb computeCommandEncoder];
                QuantParams qp{N, K};
                [qenc setComputePipelineState:impl_->pso_quant_fp8];
                [qenc setBuffer:raw offset:0 atIndex:0];
                [qenc setBuffer:lin.w offset:0 atIndex:1];
                [qenc setBuffer:lin.w_sc offset:0 atIndex:2];
                [qenc setBytes:&qp length:sizeof(qp) atIndex:3];
                [qenc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [qenc endEncoding];
                impl_->commit_and_wait(qcb);
                return lin;
            };

            int df_q_dim = impl_->df2_heads * impl_->df2_head_dim;
            int df_kv_dim = impl_->df2_kv_heads * impl_->df2_head_dim;
            int n_taps = (int)impl_->df2_target_layer_ids.size();

            impl_->df2_fc = load_df_lin("fc.weight");
            impl_->df2_hidden_norm = load_df_buf("hidden_norm.weight");
            impl_->df2_final_norm = load_df_buf("norm.weight");
            impl_->df2_sel_hproj = load_df_lin("candidate_selector.hidden_projection.weight", false);
            impl_->df2_sel_pred_cb = load_df_buf("candidate_selector.predecessor_codebook");
            impl_->df2_sel_succ_cb = load_df_buf("candidate_selector.successor_codebook");

            impl_->df2_layers.resize(impl_->df2_num_layers);
            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                std::string p = "layers." + std::to_string(l) + ".";
                auto& dlw = impl_->df2_layers[l];
                dlw.input_ln = load_df_buf(p + "input_layernorm.weight");
                dlw.post_ln = load_df_buf(p + "post_attention_layernorm.weight");
                dlw.q_norm = load_df_buf(p + "self_attn.q_norm.weight");
                dlw.k_norm = load_df_buf(p + "self_attn.k_norm.weight");
                dlw.attn_conv_base = load_df_buf(p + "attention_conv.base_kernel");
                dlw.attn_conv_proj = load_df_lin(p + "attention_conv.kernel_projection.weight", false);
                dlw.mlp_conv_base = load_df_buf(p + "mlp_conv.base_kernel");
                dlw.mlp_conv_proj = load_df_lin(p + "mlp_conv.kernel_projection.weight", false);
                dlw.q_proj = load_df_lin(p + "self_attn.q_proj.weight");
                dlw.k_proj = load_df_lin(p + "self_attn.k_proj.weight");
                dlw.v_proj = load_df_lin(p + "self_attn.v_proj.weight");
                dlw.o_proj = load_df_lin(p + "self_attn.o_proj.weight");
                dlw.gate_proj = load_df_lin(p + "mlp.gate_proj.weight");
                dlw.up_proj = load_df_lin(p + "mlp.up_proj.weight");
                dlw.down_proj = load_df_lin(p + "mlp.down_proj.weight");
            }

            // Build Hot-64K pruned LM head from target lm_head_w (special tokens start at 248044)
            int hot_vocab = 65536;
            if (const char* env_hot = std::getenv("WARPGRID_DFLASH2_HOT_VOCAB"); env_hot && env_hot[0] != '\0') {
                hot_vocab = std::atoi(env_hot);
            }
            if (hot_vocab > 0 && hot_vocab < cfg.vocab_size) {
                int spec_start = std::min(cfg.vocab_size, 248044);
                int n_spec = cfg.vocab_size - spec_start;
                int n_base = std::max(0, hot_vocab - n_spec);
                impl_->df2_hot_map.clear();
                impl_->df2_hot_map.reserve(hot_vocab);
                for (int i = 0; i < n_base; ++i) impl_->df2_hot_map.push_back(i);
                for (int i = spec_start; i < cfg.vocab_size; ++i) impl_->df2_hot_map.push_back(i);
                impl_->df2_hot_vocab_size = (int)impl_->df2_hot_map.size();

                impl_->df2_hot_lm_head.is_nvfp4 = impl_->lm_head_w.is_nvfp4;
                impl_->df2_hot_lm_head.is_fp8 = impl_->lm_head_w.is_fp8;
                impl_->df2_hot_lm_head.w_gs = impl_->lm_head_w.w_gs;
                size_t row_bytes = impl_->lm_head_w.is_nvfp4 ? ((size_t)D >> 1u)
                                 : (impl_->lm_head_w.is_fp8 ? (size_t)D : ((size_t)D * sizeof(uint16_t)));
                impl_->df2_hot_lm_head.w = impl_->alloc_buf((size_t)impl_->df2_hot_vocab_size * row_bytes);
                const uint8_t* src_w = (const uint8_t*)impl_->lm_head_w.w.contents;
                uint8_t* dst_w = (uint8_t*)impl_->df2_hot_lm_head.w.contents;
                if (impl_->lm_head_w.is_nvfp4) {
                    size_t sc_row_bytes = (size_t)D >> 4u;
                    impl_->df2_hot_lm_head.w_sc = impl_->alloc_buf((size_t)impl_->df2_hot_vocab_size * sc_row_bytes);
                    const uint8_t* src_sc = (const uint8_t*)impl_->lm_head_w.w_sc.contents;
                    uint8_t* dst_sc = (uint8_t*)impl_->df2_hot_lm_head.w_sc.contents;
                    for (int i = 0; i < impl_->df2_hot_vocab_size; ++i) {
                        int tid_v = impl_->df2_hot_map[i];
                        memcpy(dst_w + (size_t)i * row_bytes, src_w + (size_t)tid_v * row_bytes, row_bytes);
                        memcpy(dst_sc + (size_t)i * sc_row_bytes, src_sc + (size_t)tid_v * sc_row_bytes, sc_row_bytes);
                    }
                } else if (impl_->lm_head_w.is_fp8) {
                    impl_->df2_hot_lm_head.w_sc = impl_->alloc_buf((size_t)impl_->df2_hot_vocab_size * sizeof(float));
                    const float* src_sc = (const float*)impl_->lm_head_w.w_sc.contents;
                    float* dst_sc = (float*)impl_->df2_hot_lm_head.w_sc.contents;
                    for (int i = 0; i < impl_->df2_hot_vocab_size; ++i) {
                        int tid_v = impl_->df2_hot_map[i];
                        memcpy(dst_w + (size_t)i * row_bytes, src_w + (size_t)tid_v * row_bytes, row_bytes);
                        dst_sc[i] = src_sc[tid_v];
                    }
                } else {
                    for (int i = 0; i < impl_->df2_hot_vocab_size; ++i) {
                        int tid_v = impl_->df2_hot_map[i];
                        memcpy(dst_w + (size_t)i * row_bytes, src_w + (size_t)tid_v * row_bytes, row_bytes);
                    }
                }
            }

            // Allocate DFlash2 per-slot KV caches + snapshot copies
            impl_->df2_k_cache.resize(impl_->df2_num_layers);
            impl_->df2_v_cache.resize(impl_->df2_num_layers);
            size_t df2_slot_kv_bytes = sizeof(uint16_t) * (size_t)impl_->df2_kv_cap * (size_t)df_kv_dim;
            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                impl_->df2_k_cache[l] = impl_->alloc_buf((size_t)max_slots * df2_slot_kv_bytes);
                impl_->df2_v_cache[l] = impl_->alloc_buf((size_t)max_slots * df2_slot_kv_bytes);
                memset(impl_->df2_k_cache[l].contents, 0, impl_->df2_k_cache[l].length);
                memset(impl_->df2_v_cache[l].contents, 0, impl_->df2_v_cache[l].length);
            }
            for (int s = 0; s < num_snapshots; ++s) {
                auto& sn = impl_->snapshots[s];
                sn.df2_k_cache.resize(impl_->df2_num_layers);
                sn.df2_v_cache.resize(impl_->df2_num_layers);
                for (int l = 0; l < impl_->df2_num_layers; ++l) {
                    sn.df2_k_cache[l] = impl_->alloc_buf(df2_slot_kv_bytes);
                    sn.df2_v_cache[l] = impl_->alloc_buf(df2_slot_kv_bytes);
                }
            }

            // Allocate DFlash2 workspace + target aux taps
            impl_->df2_aux_stride = std::max(max_batch_tokens, max_slots * 8);
            size_t aux_T = (size_t)impl_->df2_aux_stride;
            impl_->b_aux_taps = impl_->alloc_buf(sizeof(uint16_t) * (size_t)n_taps * aux_T * (size_t)D);

            impl_->df2_ctx_cat = impl_->alloc_buf(sizeof(uint16_t) * aux_T * (size_t)(n_taps * impl_->df2_hidden));
            impl_->df2_ctx_fc = impl_->alloc_buf(sizeof(uint16_t) * aux_T * (size_t)impl_->df2_hidden);
            impl_->df2_ctx_norm = impl_->alloc_buf(sizeof(uint16_t) * aux_T * (size_t)impl_->df2_hidden);
            impl_->df2_ctx_k = impl_->alloc_buf(sizeof(uint16_t) * aux_T * (size_t)df_kv_dim);
            impl_->df2_ctx_v = impl_->alloc_buf(sizeof(uint16_t) * aux_T * (size_t)df_kv_dim);
            size_t B = (size_t)impl_->df2_block;
            impl_->df2_tok_ids = impl_->alloc_buf(sizeof(int32_t) * B);
            impl_->df2_res = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)impl_->df2_hidden);
            impl_->df2_x = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)impl_->df2_hidden);
            impl_->df2_xc = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)impl_->df2_hidden);
            impl_->df2_dyn = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)(4 * (impl_->df2_hidden / impl_->df2_group_size)));
            impl_->df2_q = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)df_q_dim);
            impl_->df2_k = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)df_kv_dim);
            impl_->df2_v = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)df_kv_dim);
            impl_->df2_attn_out = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)df_q_dim);
            impl_->df2_proj_out = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)impl_->df2_hidden);
            impl_->df2_mlp_g = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)impl_->df2_inter);
            impl_->df2_mlp_u = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)impl_->df2_inter);
            impl_->df2_h_sel = impl_->alloc_buf(sizeof(uint16_t) * B * (size_t)impl_->df2_sel_rank);
            impl_->df2_sel_pv.resize(static_cast<size_t>(impl_->df2_sel_rank));
            int draft_v = (impl_->df2_hot_vocab_size > 0) ? impl_->df2_hot_vocab_size : cfg.vocab_size;
            impl_->df2_logits_f32 = impl_->alloc_buf(sizeof(float) * B * (size_t)draft_v);
            impl_->df2_top_v = impl_->alloc_buf(sizeof(float) * B * 16u);
            impl_->df2_top_i = impl_->alloc_buf(sizeof(int32_t) * B * 16u);
            impl_->df2_part_v = impl_->alloc_buf(sizeof(float) * B * 32u * 16u);
            impl_->df2_part_i = impl_->alloc_buf(sizeof(int32_t) * B * 32u * 16u);
            impl_->df2_draft_row_cap = (uint32_t)B;

            impl_->df2_loaded = true;
            df2.loaded = true;
            if (draft_k > impl_->df2_block - 1) draft_k = impl_->df2_block - 1;
            fprintf(stderr, "[warpgrid-qwen4-metal] Loaded DFlash2 drafter (%d layers, block=%d, draft_k=%d, hot_vocab=%d, fp8=%d)\n",
                    impl_->df2_num_layers, impl_->df2_block, draft_k, draft_v, impl_->fp8_dense_active ? 1 : 0);
        }

        if (verify_plan.allocate) {
            impl_->alloc_verify_rollback_state(verify_plan, (uint32_t)cfg.vocab_size);
            if (spec_ngram) {
                fprintf(stderr, "[warpgrid-qwen4-metal] Verify rollback snapshots: %d slots x %.2f GiB = %.2f GiB (max L=%d, dflash2=%d, cold_moe=%d)\n",
                        max_slots, (double)verify_plan.per_slot_bytes / kGiB,
                        (double)verify_plan.total_bytes / kGiB, (int)kQwen4VerifyMaxTokens,
                        impl_->df2_loaded ? 1 : 0, impl_->cold_moe_active ? 1 : 0);
            }
        }

        const Qwen4SpecDrafterPlan spec_plan = select_qwen4_spec_drafter(
            impl_->df2_loaded, impl_->df2_block, spec_ngram, impl_->verify_snaps_ready, draft_k);
        draft_k = spec_plan.draft_k;
        if (spec_plan.drafter == Qwen4SpecDrafter::Ngram) {
            impl_->ngram_active = true;
            impl_->ngram_hist.assign((size_t)max_slots, NgramSlotHistory{});
            if (!dflash2_dir.empty()) {
                fprintf(stderr, "[warpgrid-qwen4-metal] --dflash2 and --spec-ngram both set: DFlash2 was not loaded (Cold-MoE active or DFlash2 pipelines missing; cold_moe=%d), using the N-gram drafter\n",
                        impl_->cold_moe_active ? 1 : 0);
                dflash2_dir.clear();
            }
            fprintf(stderr, "[warpgrid-qwen4-metal] Speculative drafter: ngram-pld (draft_k=%d, slots=%d)\n", draft_k, max_slots);
        } else if (spec_ngram && spec_plan.drafter == Qwen4SpecDrafter::DFlash2) {
            fprintf(stderr, "[warpgrid-qwen4-metal] --dflash2 and --spec-ngram both set: DFlash2 loaded and drafts (draft_k=%d), --spec-ngram ignored\n", draft_k);
        } else if (spec_ngram) {
            fprintf(stderr, "[warpgrid-qwen4-metal] --spec-ngram: verify rollback state unavailable, speculative drafting disabled\n");
            draft_k = 0;
        }

        const double eff_hicache_ram_gb = resolve_hicache_ram_gb_from_env(hicache_ram_gb);
        if (eff_hicache_ram_gb > 0.0) {
            fprintf(stderr, "[warpgrid-qwen4-metal] HiCache Tier-2 Host RAM bypassed on Apple Silicon UMA (zero-copy unified memory); Tier-3 NVMe SSD (--ssd-cache) remains active\n");
        }
        const bool pool_ready = (num_snapshots > 0 && !impl_->kv_pool_k.empty());
        if (hicache_should_use_tier3_ssd(ssd_cache_dir, pool_ready, tp_size)) {
            Sha256Hasher sha;
            auto mix = [&](uint64_t v) { sha.update(&v, sizeof(v)); };
            auto mix_file = [&](const std::string& path) {
                std::ifstream f(path, std::ios::binary);
                if (!f) return;
                char buf[8192];
                while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
                    sha.update(buf, static_cast<size_t>(f.gcount()));
                }
            };
            const char tag[] = "qwen4-metal-ssd-v1";
            sha.update(tag, sizeof(tag));
            mix(static_cast<uint64_t>(cfg.hidden_size));
            mix(static_cast<uint64_t>(cfg.num_hidden_layers));
            mix(static_cast<uint64_t>(cfg.num_attention_heads));
            mix(static_cast<uint64_t>(cfg.num_key_value_heads));
            mix(static_cast<uint64_t>(cfg.head_dim));
            mix(static_cast<uint64_t>(cfg.indexer_compress_ratio));
            mix(static_cast<uint64_t>(cfg.indexer_head_dim));
            mix(static_cast<uint64_t>(cfg.indexer_budget));
            mix(static_cast<uint64_t>(prefill_topk));
            mix(static_cast<uint64_t>(prefill_exact_tail));
            mix(static_cast<uint64_t>(impl_->fp8_dense_active ? 1 : 0));
            mix(static_cast<uint64_t>(impl_->head_nvfp4_active ? 1 : 0));
            mix(static_cast<uint64_t>(impl_->dense_nvfp4_active ? 1 : 0));
            mix(static_cast<uint64_t>(checkpoint_moe_q3 ? 3 : (checkpoint_moe_q2 ? 2 : 4)));
            mix_file(model_dir + "/config.json");
            mix_file(model_dir + "/tokenizer.json");
            mix_file(model_dir + "/model.safetensors.index.json");
            {
                std::vector<std::filesystem::path> shards;
                std::error_code ec;
                for (const auto& ent : std::filesystem::directory_iterator(model_dir, ec)) {
                    if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") {
                        shards.push_back(ent.path());
                    }
                }
                std::sort(shards.begin(), shards.end());
                for (const auto& sp : shards) {
                    auto fsz = std::filesystem::file_size(sp, ec);
                    auto mtime = std::filesystem::last_write_time(sp, ec).time_since_epoch().count();
                    mix(static_cast<uint64_t>(fsz));
                    mix(static_cast<uint64_t>(mtime));
                    std::ifstream sf(sp, std::ios::binary);
                    if (sf) {
                        char sbuf[4096];
                        sf.read(sbuf, sizeof(sbuf));
                        if (sf.gcount() > 0) sha.update(sbuf, static_cast<size_t>(sf.gcount()));
                        if (fsz > 2 * sizeof(sbuf)) {
                            sf.seekg(static_cast<std::streamoff>(fsz / 2), std::ios::beg);
                            sf.read(sbuf, sizeof(sbuf));
                            if (sf.gcount() > 0) sha.update(sbuf, static_cast<size_t>(sf.gcount()));
                        }
                        if (fsz > sizeof(sbuf)) {
                            sf.seekg(static_cast<std::streamoff>(fsz - sizeof(sbuf)), std::ios::beg);
                            sf.read(sbuf, sizeof(sbuf));
                            if (sf.gcount() > 0) sha.update(sbuf, static_cast<size_t>(sf.gcount()));
                        }
                    }
                }
            }
            uint64_t fp = sha.finalize_u64();
            ssd_cache.init(ssd_cache_dir, fp, ssd_cache_gb);
            if (ssd_cache.enabled()) {
                fprintf(stderr, "[warpgrid-qwen4-metal] NVMe SSD prefix cache enabled: %s (quota=%.1f GiB, BF16+DeltaNet, fp=%016llx)\n",
                        ssd_cache_dir.c_str(), ssd_cache_gb,
                        static_cast<unsigned long long>(ssd_cache.model_fingerprint()));
            }
        }

        impl_->vram_total_mib = pin.phys_ram_gib * 1024.0;
        impl_->weight_format_label = std::string(checkpoint_moe_fp8 ? "FP8_B128" : (checkpoint_moe_q3 ? "Q3_G32" : (checkpoint_moe_q2 ? "Q2_G32" : "NVFP4"))) +
                                     (impl_->dense_nvfp4_active ? "+NVFP4" :
                                     (impl_->fp8_dense_active ? (impl_->head_nvfp4_active ? "+FP8/H4" : "+FP8")
                                                              : (impl_->head_nvfp4_active ? "+BF16/H4" : "+BF16")));
        if (!loop_sidecar_path.empty()) {
            impl_->init_loop_sidecar(cfg, loop_sidecar_path, loop_mode, max_batch_tokens, max_slots);
        }
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        impl_->load_time_s = load_s;
        fprintf(stderr, "[warpgrid-qwen4-metal] Loaded in %.2f s\n", load_s);
    }
}

void Qwen4Model::fill_runtime_profile(RuntimeProfile& p) const {
    constexpr double kMiB = 1024.0 * 1024.0;
    const int n_full = cfg.num_full_layers();
    const double kv_bpt = 2.0 * n_full * cfg.num_key_value_heads * cfg.head_dim * 2.0;
    const double full_40_bpt = 2.0 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 2.0;
    p.kv_format = impl_->kv_nvme_active ? "BF16+QSA-NVMe" : "BF16+QSA";
    p.kv_bytes_per_token = impl_->kv_nvme_active
        ? ((double)n_full * (double)cfg.indexer_head_dim * 2.0 / (double)std::max(1, cfg.indexer_compress_ratio))
        : kv_bpt;
    p.kv_compression_ratio = (p.kv_bytes_per_token > 0.0 && full_40_bpt > 0.0) ? (full_40_bpt / p.kv_bytes_per_token) : 1.0;
    double pool_mib = !impl_->kv_pool_k.empty()
                          ? ((double)num_kv_blocks * (double)kKvBlockSize * kv_bpt / kMiB)
                          : 0.0;
    p.kv_total_mib = p.kv_bytes_per_token * (double)max_slots * (double)max_seq_len / kMiB + pool_mib;
    p.weight_format = impl_->weight_format_label;
    p.model_load_s = impl_->load_time_s;
    if (impl_->dev) {
        p.gpu_name = [impl_->dev.name UTF8String];
    }
    p.vram_total_mib = impl_->vram_total_mib;
    p.unified_memory = true;
    p.low_mem = impl_->gpu_low_mem;
    p.hybrid_moe = impl_->cold_moe_active;
    if (impl_->cold_moe_active) {
        p.vram_expert_slots = impl_->cold_pool_slots;
        p.total_experts = cfg.num_hidden_layers * cfg.num_experts;
    }
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache.enabled();
    p.ssd_cache_dirs = ssd_cache.enabled() ? (int)ssd_cache.dirs().size() : 0;
}

void Qwen4Model::fill_cold_moe_metrics(ColdMoeMetrics& cm) const {
    cm.active = impl_->cold_moe_active;
    if (!impl_->cold_moe_active) return;
    cm.metal_hits = impl_->cold_lru.hits();
    cm.metal_misses = impl_->cold_lru.misses();
    cm.metal_evictions = impl_->cold_lru.evictions();
    cm.lfu_decays = impl_->cold_lru.lfu_decays();
    cm.ghost_hits = impl_->cold_lru.ghost_hits();
    cm.scan_rejections = impl_->cold_lru.scan_rejections();
    cm.nvme_bytes_read = impl_->cold_nvme_bytes_read.load(std::memory_order_relaxed);
}

void Qwen4Model::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)impl_->slots.size()) return;
    impl_->sync_async();
    auto& sl = impl_->slots[slot_id];
    for (auto& b : sl.lin_conv_state) memset(b.contents, 0, b.length);
    for (auto& b : sl.lin_ssm_state)  memset(b.contents, 0, b.length);
    for (auto& b : sl.idx_k_tail)     memset(b.contents, 0, b.length);
    int64_t* hist = (int64_t*)sl.ple_tok_hist.contents;
    hist[0] = (int64_t)cfg.eos_token_id;
    hist[1] = (int64_t)cfg.eos_token_id;
    memset(sl.ple_conv_state.contents, 0, sl.ple_conv_state.length);
    if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
        impl_->slot_prefilled_pos[slot_id] = 0;
        impl_->slot_saved_blocks[slot_id] = 0;
    }
    sl.df2_precommitted_len = 0;
    impl_->ngram_reset(slot_id);
    sl.b_vis_embeds = nil;
    sl.b_vis_pos = nil;
    sl.vis_count = 0;
    sl.b_mrope_pos = nil;
    sl.mrope_prompt_len = 0;
    sl.mrope_delta = 0;
}

void Qwen4Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (blocks && num_blocks > 0) {
        impl_->slot_block_table[slot_id].assign(blocks, blocks + num_blocks);
    } else {
        impl_->slot_block_table[slot_id].clear();
    }
}

void Qwen4Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || impl_->kv_pool_k.empty()) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

    @autoreleasepool {
        auto& sl = impl_->slots[slot_id];
        auto& sn = impl_->snapshots[snap_id];
        const auto& blk_tbl = impl_->slot_block_table[slot_id];
        const int n_lin = (int)sl.lin_conv_state.size();
        const int n_full = (int)sl.k_cache.size();

        int n_blocks = std::min(impl_->slot_prefilled_pos[slot_id] / kKvBlockSize, (int)blk_tbl.size());
        size_t blk_kv_bytes = sizeof(uint16_t) * (size_t)kKvBlockSize * cfg.num_key_value_heads * cfg.head_dim;
        size_t blk_idx_bytes = sizeof(uint16_t) * (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * cfg.indexer_head_dim;

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int b = impl_->slot_saved_blocks[slot_id]; b < n_blocks; ++b) {
            int32_t phys = blk_tbl[b];
            if (phys < 0 || phys >= num_kv_blocks) continue;
            for (int fi = 0; fi < n_full; ++fi) {
                [blit copyFromBuffer:sl.k_cache[fi] sourceOffset:(size_t)b * blk_kv_bytes
                            toBuffer:impl_->kv_pool_k[fi] destinationOffset:(size_t)phys * blk_kv_bytes
                                size:blk_kv_bytes];
                [blit copyFromBuffer:sl.v_cache[fi] sourceOffset:(size_t)b * blk_kv_bytes
                            toBuffer:impl_->kv_pool_v[fi] destinationOffset:(size_t)phys * blk_kv_bytes
                                size:blk_kv_bytes];
                [blit copyFromBuffer:sl.idx_comp_k[fi] sourceOffset:(size_t)b * blk_idx_bytes
                            toBuffer:impl_->kv_pool_idx_comp_k[fi] destinationOffset:(size_t)phys * blk_idx_bytes
                                size:blk_idx_bytes];
            }
        }
        impl_->slot_saved_blocks[slot_id] = n_blocks;
        sn.pos = n_blocks * kKvBlockSize;

        for (int li = 0; li < n_lin; ++li) {
            [blit copyFromBuffer:sl.lin_conv_state[li] sourceOffset:0
                        toBuffer:sn.lin_conv_state[li] destinationOffset:0
                            size:sl.lin_conv_state[li].length];
            [blit copyFromBuffer:sl.lin_ssm_state[li] sourceOffset:0
                        toBuffer:sn.lin_ssm_state[li] destinationOffset:0
                            size:sl.lin_ssm_state[li].length];
        }
        for (int fi = 0; fi < n_full; ++fi) {
            [blit copyFromBuffer:sl.idx_k_tail[fi] sourceOffset:0
                        toBuffer:sn.idx_k_tail[fi] destinationOffset:0
                            size:sl.idx_k_tail[fi].length];
        }
        [blit copyFromBuffer:sl.ple_tok_hist sourceOffset:0
                    toBuffer:sn.ple_tok_hist destinationOffset:0
                        size:sl.ple_tok_hist.length];
        [blit copyFromBuffer:sl.ple_conv_state sourceOffset:0
                    toBuffer:sn.ple_conv_state destinationOffset:0
                        size:sl.ple_conv_state.length];
        if (impl_->df2_loaded && !sn.df2_k_cache.empty()) {
            size_t df2_kv_bytes = sizeof(uint16_t) * (size_t)impl_->df2_kv_cap * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
            size_t slot_off = (size_t)slot_id * df2_kv_bytes;
            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                [blit copyFromBuffer:impl_->df2_k_cache[l] sourceOffset:slot_off
                            toBuffer:sn.df2_k_cache[l] destinationOffset:0
                                size:df2_kv_bytes];
                [blit copyFromBuffer:impl_->df2_v_cache[l] sourceOffset:slot_off
                            toBuffer:sn.df2_v_cache[l] destinationOffset:0
                                size:df2_kv_bytes];
            }
            sn.df2_valid = true;
        } else {
            sn.df2_valid = false;
        }
        [blit endEncoding];
        impl_->commit_and_wait(cb);
    }
}

void Qwen4Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || impl_->kv_pool_k.empty()) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;
    impl_->ngram_reset(slot_id);

    @autoreleasepool {
        auto& sl = impl_->slots[slot_id];
        const auto& sn = impl_->snapshots[snap_id];
        const auto& blk_tbl = impl_->slot_block_table[slot_id];
        const int n_lin = (int)sl.lin_conv_state.size();
        const int n_full = (int)sl.k_cache.size();

        int n_blocks = std::min(sn.pos / kKvBlockSize, (int)blk_tbl.size());
        size_t blk_kv_bytes = sizeof(uint16_t) * (size_t)kKvBlockSize * cfg.num_key_value_heads * cfg.head_dim;
        size_t blk_idx_bytes = sizeof(uint16_t) * (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * cfg.indexer_head_dim;

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int b = 0; b < n_blocks; ++b) {
            int32_t phys = blk_tbl[b];
            if (phys < 0 || phys >= num_kv_blocks) continue;
            for (int fi = 0; fi < n_full; ++fi) {
                [blit copyFromBuffer:impl_->kv_pool_k[fi] sourceOffset:(size_t)phys * blk_kv_bytes
                            toBuffer:sl.k_cache[fi] destinationOffset:(size_t)b * blk_kv_bytes
                                size:blk_kv_bytes];
                [blit copyFromBuffer:impl_->kv_pool_v[fi] sourceOffset:(size_t)phys * blk_kv_bytes
                            toBuffer:sl.v_cache[fi] destinationOffset:(size_t)b * blk_kv_bytes
                                size:blk_kv_bytes];
                [blit copyFromBuffer:impl_->kv_pool_idx_comp_k[fi] sourceOffset:(size_t)phys * blk_idx_bytes
                            toBuffer:sl.idx_comp_k[fi] destinationOffset:(size_t)b * blk_idx_bytes
                                size:blk_idx_bytes];
            }
        }
        impl_->slot_prefilled_pos[slot_id] = n_blocks * kKvBlockSize;
        impl_->slot_saved_blocks[slot_id] = n_blocks;

        for (int li = 0; li < n_lin; ++li) {
            [blit copyFromBuffer:sn.lin_conv_state[li] sourceOffset:0
                        toBuffer:sl.lin_conv_state[li] destinationOffset:0
                            size:sl.lin_conv_state[li].length];
            [blit copyFromBuffer:sn.lin_ssm_state[li] sourceOffset:0
                        toBuffer:sl.lin_ssm_state[li] destinationOffset:0
                            size:sl.lin_ssm_state[li].length];
        }
        for (int fi = 0; fi < n_full; ++fi) {
            [blit copyFromBuffer:sn.idx_k_tail[fi] sourceOffset:0
                        toBuffer:sl.idx_k_tail[fi] destinationOffset:0
                            size:sl.idx_k_tail[fi].length];
        }
        [blit copyFromBuffer:sn.ple_tok_hist sourceOffset:0
                    toBuffer:sl.ple_tok_hist destinationOffset:0
                        size:sl.ple_tok_hist.length];
        [blit copyFromBuffer:sn.ple_conv_state sourceOffset:0
                    toBuffer:sl.ple_conv_state destinationOffset:0
                        size:sl.ple_conv_state.length];
        if (impl_->df2_loaded && sn.df2_valid && !sn.df2_k_cache.empty()) {
            size_t df2_kv_bytes = sizeof(uint16_t) * (size_t)impl_->df2_kv_cap * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
            size_t slot_off = (size_t)slot_id * df2_kv_bytes;
            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                [blit copyFromBuffer:sn.df2_k_cache[l] sourceOffset:0
                            toBuffer:impl_->df2_k_cache[l] destinationOffset:slot_off
                                size:df2_kv_bytes];
                [blit copyFromBuffer:sn.df2_v_cache[l] sourceOffset:0
                            toBuffer:impl_->df2_v_cache[l] destinationOffset:slot_off
                                size:df2_kv_bytes];
            }
        }
        [blit endEncoding];
        impl_->commit_and_wait(cb);
    }
}

bool Qwen4Model::export_prefix_to_ssd(
    int slot_id, const std::vector<int64_t>& tokens,
    int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id)
{
    (void)slot_id;
    if (!ssd_cache.enabled() || num_snapshots <= 0 || impl_->kv_pool_k.empty()) return false;
    int max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    if (num_blocks <= 0 || num_blocks > max_blocks_per_seq ||
        snap_id < 0 || snap_id >= num_snapshots) return false;
    if ((int)phys_blocks.size() < num_blocks || (int)tokens.size() < num_blocks * kKvBlockSize) return false;
    for (int b = 0; b < num_blocks; ++b) {
        if (phys_blocks[b] < 0 || phys_blocks[b] >= num_kv_blocks) return false;
    }

    impl_->sync_async();
    const auto& sn = impl_->snapshots[snap_id];
    if (sn.pos != num_blocks * kKvBlockSize) return false;
    const int n_full = (int)impl_->kv_pool_k.size();
    const int n_lin  = (int)sn.lin_conv_state.size();
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const size_t blk_kv_bytes  = sizeof(uint16_t) * (size_t)kKvBlockSize * (size_t)kv_dim;
    const size_t blk_idx_bytes = sizeof(uint16_t) * (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * (size_t)cfg.indexer_head_dim;
    const size_t per_blk_bytes = 2u * blk_kv_bytes + blk_idx_bytes;

    SsdKvPayload payload;
    payload.hdr.num_blocks        = static_cast<uint32_t>(num_blocks);
    payload.hdr.num_global_visits = static_cast<uint32_t>(n_full);
    payload.hdr.num_local_visits  = static_cast<uint32_t>(n_lin);
    payload.hdr.kv_dim            = static_cast<uint32_t>(kv_dim);
    payload.hdr.num_kv_heads      = static_cast<uint32_t>(cfg.num_key_value_heads);
    payload.hdr.hidden_size       = static_cast<uint32_t>(cfg.hidden_size);
    payload.hdr.local_cap         = static_cast<uint32_t>(cfg.indexer_compress_ratio);
    payload.hdr.flags             = kSsdKvFlagQwen4MetalBf16;
    payload.tokens.assign(tokens.begin(), tokens.begin() + (size_t)num_blocks * kKvBlockSize);

    payload.global_kv_raw.resize((size_t)n_full * (size_t)num_blocks * per_blk_bytes);
    size_t g_off = 0;
    for (int fi = 0; fi < n_full; ++fi) {
        const uint8_t* k_base   = static_cast<const uint8_t*>(impl_->kv_pool_k[fi].contents);
        const uint8_t* v_base   = static_cast<const uint8_t*>(impl_->kv_pool_v[fi].contents);
        const uint8_t* idx_base = static_cast<const uint8_t*>(impl_->kv_pool_idx_comp_k[fi].contents);
        for (int b = 0; b < num_blocks; ++b) {
            size_t phys = static_cast<size_t>(phys_blocks[b]);
            std::memcpy(payload.global_kv_raw.data() + g_off, k_base + phys * blk_kv_bytes, blk_kv_bytes);
            g_off += blk_kv_bytes;
            std::memcpy(payload.global_kv_raw.data() + g_off, v_base + phys * blk_kv_bytes, blk_kv_bytes);
            g_off += blk_kv_bytes;
            std::memcpy(payload.global_kv_raw.data() + g_off, idx_base + phys * blk_idx_bytes, blk_idx_bytes);
            g_off += blk_idx_bytes;
        }
    }

    size_t local_bytes = sizeof(int32_t);
    for (int li = 0; li < n_lin; ++li) {
        local_bytes += sn.lin_conv_state[li].length + sn.lin_ssm_state[li].length;
    }
    for (int fi = 0; fi < n_full; ++fi) {
        local_bytes += sn.idx_k_tail[fi].length;
    }
    local_bytes += sn.ple_tok_hist.length + sn.ple_conv_state.length;

    payload.local_snap_raw.resize(local_bytes);
    size_t l_off = 0;
    int32_t sn_pos = sn.pos;
    std::memcpy(payload.local_snap_raw.data() + l_off, &sn_pos, sizeof(int32_t));
    l_off += sizeof(int32_t);
    for (int li = 0; li < n_lin; ++li) {
        size_t cb = sn.lin_conv_state[li].length;
        size_t sb = sn.lin_ssm_state[li].length;
        std::memcpy(payload.local_snap_raw.data() + l_off, sn.lin_conv_state[li].contents, cb);
        l_off += cb;
        std::memcpy(payload.local_snap_raw.data() + l_off, sn.lin_ssm_state[li].contents, sb);
        l_off += sb;
    }
    for (int fi = 0; fi < n_full; ++fi) {
        size_t tb = sn.idx_k_tail[fi].length;
        std::memcpy(payload.local_snap_raw.data() + l_off, sn.idx_k_tail[fi].contents, tb);
        l_off += tb;
    }
    std::memcpy(payload.local_snap_raw.data() + l_off, sn.ple_tok_hist.contents, sn.ple_tok_hist.length);
    l_off += sn.ple_tok_hist.length;
    std::memcpy(payload.local_snap_raw.data() + l_off, sn.ple_conv_state.contents, sn.ple_conv_state.length);
    l_off += sn.ple_conv_state.length;

    return ssd_cache.save(std::move(payload));
}

bool Qwen4Model::import_prefix_from_ssd(
    const std::vector<int64_t>& prompt_tokens,
    RadixPrefixCache& pcache, PrefixMatch& out_match)
{
    if (!ssd_cache.enabled() || num_snapshots <= 0 || impl_->kv_pool_k.empty()) return false;
    auto t0 = std::chrono::steady_clock::now();
    SsdKvPayload payload;
    if (!ssd_cache.load_longest_match(prompt_tokens, payload)) return false;

    if (payload.hdr.flags != kSsdKvFlagQwen4MetalBf16) return false;
    const int n_full = (int)impl_->kv_pool_k.size();
    const int n_lin  = (int)impl_->snapshots[0].lin_conv_state.size();
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    const int num_blocks = static_cast<int>(payload.hdr.num_blocks);

    if (num_blocks <= 0 || num_blocks > max_blocks_per_seq ||
        static_cast<int>(payload.hdr.num_global_visits) != n_full ||
        static_cast<int>(payload.hdr.num_local_visits) != n_lin ||
        static_cast<int>(payload.hdr.kv_dim) != kv_dim ||
        static_cast<int>(payload.hdr.num_kv_heads) != cfg.num_key_value_heads ||
        static_cast<int>(payload.hdr.hidden_size) != cfg.hidden_size ||
        static_cast<int>(payload.hdr.local_cap) != cfg.indexer_compress_ratio) {
        return false;
    }

    const size_t blk_kv_bytes  = sizeof(uint16_t) * (size_t)kKvBlockSize * (size_t)kv_dim;
    const size_t blk_idx_bytes = sizeof(uint16_t) * (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * (size_t)cfg.indexer_head_dim;
    const size_t expected_global_bytes = (size_t)n_full * (size_t)num_blocks * (2u * blk_kv_bytes + blk_idx_bytes);

    const auto& sn0 = impl_->snapshots[0];
    size_t expected_local_bytes = sizeof(int32_t);
    for (int li = 0; li < n_lin; ++li) {
        expected_local_bytes += sn0.lin_conv_state[li].length + sn0.lin_ssm_state[li].length;
    }
    for (int fi = 0; fi < n_full; ++fi) {
        expected_local_bytes += sn0.idx_k_tail[fi].length;
    }
    expected_local_bytes += sn0.ple_tok_hist.length + sn0.ple_conv_state.length;

    if (payload.global_kv_raw.size() != expected_global_bytes ||
        payload.local_snap_raw.size() != expected_local_bytes) {
        return false;
    }

    int32_t sn_pos = 0;
    std::memcpy(&sn_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    if (sn_pos != num_blocks * kKvBlockSize) return false;

    std::vector<int32_t> blocks;
    blocks.reserve(static_cast<size_t>(num_blocks));
    for (int b = 0; b < num_blocks; ++b) {
        int32_t blk = pcache.alloc_block();
        if (blk < 0) {
            pcache.release_slot_blocks(blocks);
            return false;
        }
        blocks.push_back(blk);
    }
    int32_t sid = pcache.alloc_snapshot();
    if (sid < 0 || sid >= num_snapshots) {
        pcache.release_slot_blocks(blocks);
        return false;
    }

    impl_->sync_async();
    size_t g_off = 0;
    for (int fi = 0; fi < n_full; ++fi) {
        uint8_t* k_base   = static_cast<uint8_t*>(impl_->kv_pool_k[fi].contents);
        uint8_t* v_base   = static_cast<uint8_t*>(impl_->kv_pool_v[fi].contents);
        uint8_t* idx_base = static_cast<uint8_t*>(impl_->kv_pool_idx_comp_k[fi].contents);
        for (int b = 0; b < num_blocks; ++b) {
            size_t phys = static_cast<size_t>(blocks[b]);
            std::memcpy(k_base + phys * blk_kv_bytes, payload.global_kv_raw.data() + g_off, blk_kv_bytes);
            g_off += blk_kv_bytes;
            std::memcpy(v_base + phys * blk_kv_bytes, payload.global_kv_raw.data() + g_off, blk_kv_bytes);
            g_off += blk_kv_bytes;
            std::memcpy(idx_base + phys * blk_idx_bytes, payload.global_kv_raw.data() + g_off, blk_idx_bytes);
            g_off += blk_idx_bytes;
        }
    }

    auto& sn = impl_->snapshots[sid];
    sn.pos = sn_pos;
    sn.df2_valid = false;
    size_t l_off = sizeof(int32_t);
    for (int li = 0; li < n_lin; ++li) {
        size_t cb = sn.lin_conv_state[li].length;
        size_t sb = sn.lin_ssm_state[li].length;
        std::memcpy(sn.lin_conv_state[li].contents, payload.local_snap_raw.data() + l_off, cb);
        l_off += cb;
        std::memcpy(sn.lin_ssm_state[li].contents, payload.local_snap_raw.data() + l_off, sb);
        l_off += sb;
    }
    for (int fi = 0; fi < n_full; ++fi) {
        size_t tb = sn.idx_k_tail[fi].length;
        std::memcpy(sn.idx_k_tail[fi].contents, payload.local_snap_raw.data() + l_off, tb);
        l_off += tb;
    }
    std::memcpy(sn.ple_tok_hist.contents, payload.local_snap_raw.data() + l_off, sn.ple_tok_hist.length);
    l_off += sn.ple_tok_hist.length;
    std::memcpy(sn.ple_conv_state.contents, payload.local_snap_raw.data() + l_off, sn.ple_conv_state.length);
    l_off += sn.ple_conv_state.length;

    pcache.publish_prefix(payload.tokens, num_blocks, blocks, sid);
    pcache.release_slot_blocks(blocks);
    out_match = pcache.acquire_prefix(prompt_tokens);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid-ssd] Rehydrated %d cached prefix tokens (%d blocks) from NVMe SSD in %.1f ms!\n",
            out_match.hit_tokens, num_blocks, ms);
    return out_match.hit_tokens > 0;
}

int32_t Qwen4Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) throw std::runtime_error("forward_and_greedy: T must be > 0");
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_and_greedy: invalid slot_id");
    if (start_pos < 0 || start_pos + T > max_seq_len) throw std::runtime_error("forward_and_greedy: sequence exceeds max_seq_len");
    impl_->ngram_record(slot_id, h_tokens, T, start_pos);

    const int saved_tail_rem = prefill_tail_remaining;
    prefill_tail_remaining = 0;
    const bool explicit_prefill = next_forward_is_prefill;
    next_forward_is_prefill = false;
    const bool allow_prune = (prefill_topk > 0 && prefill_topk < cfg.num_experts_per_tok && (T + saved_tail_rem) >= 32);
    const int exact_tail = std::max(0, prefill_exact_tail);
    const uint32_t eff_prune_k = allow_prune ? (uint32_t)prefill_topk : 0u;

    @autoreleasepool {
        impl_->profile_enabled = profile_stages;
        impl_->slots[slot_id].df2_precommitted_len = 0;
        const int df_min_T = impl_->kv_nvme_active ? 512 : 64;
        const bool use_df = impl_->cold_depth_first_ready(cfg) && T >= df_min_T;
        int off = 0;
        if (use_df) {
            const int mega_cap = std::min(max_seq_len, 4096);
            while (T - off >= df_min_T) {
                int mega_n = std::min(mega_cap, T - off);
                bool is_last = (off + mega_n == T);
                int rem_after = (T - (off + mega_n)) + saved_tail_rem;
                int tail_in_chunk = std::max(0, exact_tail - rem_after);
                uint32_t prune_lim = allow_prune ? (uint32_t)std::max(0, mega_n - tail_in_chunk) : 0u;
                impl_->forward_depth_first_mega(cfg, max_batch_tokens, h_tokens + off,
                                                (uint32_t)mega_n, (uint32_t)(start_pos + off),
                                                slot_id, is_last, false, eff_prune_k, prune_lim);
                off += mega_n;
            }
        }
        const bool prev_cold_prefill_ctx = impl_->cold_prefill_context;
        impl_->cold_prefill_context = explicit_prefill || ((T + saved_tail_rem) > 8);
        struct ColdPrefillCtxGuard {
            bool& flag;
            bool prev;
            ~ColdPrefillCtxGuard() { flag = prev; }
        } cold_prefill_guard{impl_->cold_prefill_context, prev_cold_prefill_ctx};
        while (off < T) {
                int n = std::min(max_batch_tokens, T - off);
                bool is_last = (off + n == T);
                int rem_after = (T - (off + n)) + saved_tail_rem;
                int tail_in_chunk = std::max(0, exact_tail - rem_after);
                uint32_t prune_lim = allow_prune ? (uint32_t)std::max(0, n - tail_in_chunk) : 0u;
                memcpy(impl_->b_tokens.contents, h_tokens + off, sizeof(int32_t) * (size_t)n);
                impl_->stage_embed_nvme(cfg, h_tokens + off, (uint32_t)n);
                impl_->stage_ple_nvme(cfg, h_tokens + off, (uint32_t)n, slot_id);

                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)n, (uint32_t)(start_pos + off),
                                             slot_id, false, 0u, eff_prune_k, prune_lim);

                auto t_lm0 = profile_stages ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (is_last) {
                    size_t last_off = (size_t)(n - 1) * (size_t)cfg.hidden_size * sizeof(uint16_t);
                    impl_->encode_linear(enc, impl_->b_mixed, last_off, impl_->lm_head_w,
                                         impl_->b_logits, 0, nil, 0,
                                         1u, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
                    Q4ArgmaxParams ap{(uint32_t)cfg.vocab_size, 256u};
                    [enc setComputePipelineState:impl_->pso_argmax_stage1];
                    [enc setBuffer:impl_->b_logits offset:0 atIndex:0];
                    [enc setBuffer:impl_->b_argmax_vals offset:0 atIndex:1];
                    [enc setBuffer:impl_->b_argmax_idxs offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:impl_->pso_argmax_stage2];
                    [enc setBuffer:impl_->b_argmax_vals offset:0 atIndex:0];
                    [enc setBuffer:impl_->b_argmax_idxs offset:0 atIndex:1];
                    [enc setBuffer:impl_->b_argmax offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding];
                impl_->commit_and_wait(cb);
                if (profile_stages) {
                    if (!impl_->cold_moe_active) {
                        if (is_last) {
                            double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                            if (dt > 0.0 && dt < 1e6) impl_->prof_stage_ms[Impl::kProfLMHead] += dt;
                        }
                        impl_->flush_prof_cbs();
                    } else if (is_last) {
                        impl_->prof_lm_head_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                    }
                }
                if (!is_last && impl_->df2_loaded) {
                    commit_dspark_context(n, start_pos + off, slot_id, 0);
                    impl_->slots[slot_id].df2_precommitted_len = off + n;
                }
                off += n;
            }
        if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
            impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + T);
        }
        return ((const int32_t*)impl_->b_argmax.contents)[0];
    }
}

void Qwen4Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) throw std::runtime_error("forward_logits: T must be > 0");
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_logits: invalid slot_id");
    if (start_pos < 0 || start_pos + T > max_seq_len) throw std::runtime_error("forward_logits: sequence exceeds max_seq_len");
    impl_->ngram_record(slot_id, h_tokens, T, start_pos);

    const int saved_tail_rem = prefill_tail_remaining;
    prefill_tail_remaining = 0;
    const bool explicit_prefill = next_forward_is_prefill;
    next_forward_is_prefill = false;
    const bool allow_prune = (prefill_topk > 0 && prefill_topk < cfg.num_experts_per_tok && (T + saved_tail_rem) >= 32);
    const int exact_tail = std::max(0, prefill_exact_tail);
    const uint32_t eff_prune_k = allow_prune ? (uint32_t)prefill_topk : 0u;

    @autoreleasepool {
        impl_->profile_enabled = profile_stages;
        impl_->slots[slot_id].df2_precommitted_len = 0;
        const int df_min_T = impl_->kv_nvme_active ? 512 : 64;
        const bool use_df = impl_->cold_depth_first_ready(cfg) && T >= df_min_T;
        int off = 0;
        if (use_df) {
            const int mega_cap = std::min(max_seq_len, 4096);
            while (T - off >= df_min_T) {
                int mega_n = std::min(mega_cap, T - off);
                bool is_last = (off + mega_n == T);
                int rem_after = (T - (off + mega_n)) + saved_tail_rem;
                int tail_in_chunk = std::max(0, exact_tail - rem_after);
                uint32_t prune_lim = allow_prune ? (uint32_t)std::max(0, mega_n - tail_in_chunk) : 0u;
                impl_->forward_depth_first_mega(cfg, max_batch_tokens, h_tokens + off,
                                                (uint32_t)mega_n, (uint32_t)(start_pos + off),
                                                slot_id, is_last, true, eff_prune_k, prune_lim);
                off += mega_n;
            }
        }
        const bool prev_cold_prefill_ctx = impl_->cold_prefill_context;
        impl_->cold_prefill_context = explicit_prefill || ((T + saved_tail_rem) > 8);
        struct ColdPrefillCtxGuard {
            bool& flag;
            bool prev;
            ~ColdPrefillCtxGuard() { flag = prev; }
        } cold_prefill_guard{impl_->cold_prefill_context, prev_cold_prefill_ctx};
        while (off < T) {
                int n = std::min(max_batch_tokens, T - off);
                bool is_last = (off + n == T);
                int rem_after = (T - (off + n)) + saved_tail_rem;
                int tail_in_chunk = std::max(0, exact_tail - rem_after);
                uint32_t prune_lim = allow_prune ? (uint32_t)std::max(0, n - tail_in_chunk) : 0u;
                memcpy(impl_->b_tokens.contents, h_tokens + off, sizeof(int32_t) * (size_t)n);
                impl_->stage_embed_nvme(cfg, h_tokens + off, (uint32_t)n);
                impl_->stage_ple_nvme(cfg, h_tokens + off, (uint32_t)n, slot_id);

                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)n, (uint32_t)(start_pos + off),
                                             slot_id, false, 0u, eff_prune_k, prune_lim);

                auto t_lm0 = profile_stages ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (is_last) {
                    size_t last_off = (size_t)(n - 1) * (size_t)cfg.hidden_size * sizeof(uint16_t);
                    impl_->encode_linear(enc, impl_->b_mixed, last_off, impl_->lm_head_w,
                                         nil, 0, impl_->b_logits_f32, 0,
                                         1u, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
                }
                [enc endEncoding];
                impl_->commit_and_wait(cb);
                if (profile_stages) {
                    if (!impl_->cold_moe_active) {
                        if (is_last) {
                            double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                            if (dt > 0.0 && dt < 1e6) impl_->prof_stage_ms[Impl::kProfLMHead] += dt;
                        }
                        impl_->flush_prof_cbs();
                    } else if (is_last) {
                        impl_->prof_lm_head_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                    }
                }
                if (!is_last && impl_->df2_loaded) {
                    commit_dspark_context(n, start_pos + off, slot_id, 0);
                    impl_->slots[slot_id].df2_precommitted_len = off + n;
                }
                off += n;
            }
        if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
            impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + T);
        }
        h_logits.resize(cfg.vocab_size);
        memcpy(h_logits.data(), impl_->b_logits_f32.contents, sizeof(float) * (size_t)cfg.vocab_size);
    }
}

void Qwen4Model::forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots,
                                             const int32_t* h_positions, int B, int32_t* h_out_tokens) {
    @autoreleasepool {
        if (B <= 0) return;
        impl_->profile_enabled = profile_stages;
        bool has_dup_slot = false;
        for (int i = 0; i < B; ++i) {
            int slot_id = h_slots[i];
            int pos = h_positions[i];
            if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_batch_decode_greedy: invalid slot_id");
            if (pos < 0 || pos + 1 > max_seq_len) throw std::runtime_error("forward_batch_decode_greedy: sequence exceeds max_seq_len");
            for (int j = i + 1; j < B && !has_dup_slot; ++j) {
                if (h_slots[j] == slot_id) has_dup_slot = true;
            }
        }
        for (int i = 0; i < B; ++i) impl_->ngram_record(h_slots[i], h_tokens + i, 1, h_positions[i]);
        const bool can_batch = (B > 1 && !has_dup_slot && !impl_->cold_moe_active && !impl_->kv_nvme_active &&
                                impl_->pso_argmax_batch_stage1 != nil && impl_->pso_argmax_batch_stage2 != nil);
        if (can_batch) {
            const int max_b = std::max(1, std::min(64, max_batch_tokens));
            int off = 0;
            while (off < B) {
                const int chunk = std::min(max_b, B - off);
                if (chunk == 1) {
                    int slot_id = h_slots[off];
                    int pos = h_positions[off];
                    impl_->slots[slot_id].df2_precommitted_len = 0;
                    memcpy(impl_->b_tokens.contents, &h_tokens[off], sizeof(int32_t));
                    impl_->stage_embed_nvme(cfg, &h_tokens[off], 1u);
                    impl_->stage_ple_nvme(cfg, &h_tokens[off], 1u, slot_id);
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl_->encode_forward_hidden(cb, enc, cfg, 1u, (uint32_t)pos, slot_id, false, (uint32_t)off);
                    impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                         impl_->b_logits, 0, nil, 0,
                                         1u, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
                    Q4ArgmaxParams ap{(uint32_t)cfg.vocab_size, 256u};
                    [enc setComputePipelineState:impl_->pso_argmax_stage1];
                    [enc setBuffer:impl_->b_logits offset:0 atIndex:0];
                    [enc setBuffer:impl_->b_argmax_vals offset:0 atIndex:1];
                    [enc setBuffer:impl_->b_argmax_idxs offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:impl_->pso_argmax_stage2];
                    [enc setBuffer:impl_->b_argmax_vals offset:0 atIndex:0];
                    [enc setBuffer:impl_->b_argmax_idxs offset:0 atIndex:1];
                    [enc setBuffer:impl_->b_argmax offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    impl_->commit_and_wait(cb);
                    h_out_tokens[off] = ((const int32_t*)impl_->b_argmax.contents)[0];
                    if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                        impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], pos + 1);
                    }
                    off += 1;
                    continue;
                }
                for (int b = 0; b < chunk; ++b) {
                    impl_->slots[h_slots[off + b]].df2_precommitted_len = 0;
                }
                impl_->ensure_batch_decode_bufs((uint32_t)chunk, (uint32_t)cfg.vocab_size, false);
                memcpy(impl_->b_tokens.contents, h_tokens + off, sizeof(int32_t) * (size_t)chunk);
                impl_->stage_embed_nvme(cfg, h_tokens + off, (uint32_t)chunk);
                impl_->stage_ple_nvme_multi(cfg, h_tokens + off, h_slots + off, (uint32_t)chunk, nullptr);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)chunk, 0u, h_slots[off],
                                             false, (uint32_t)off, 0u, 0u, h_slots + off, h_positions + off);
                impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                     impl_->b_batch_logits, 0, nil, 0,
                                     (uint32_t)chunk, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
                Q4ArgmaxBatchSplitParams ap{(uint32_t)chunk, (uint32_t)cfg.vocab_size, 64u};
                [enc setComputePipelineState:impl_->pso_argmax_batch_stage1];
                [enc setBuffer:impl_->b_batch_logits offset:0 atIndex:0];
                [enc setBuffer:impl_->b_batch_argmax_vals offset:0 atIndex:1];
                [enc setBuffer:impl_->b_batch_argmax_idxs offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64u, (uint32_t)chunk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:impl_->pso_argmax_batch_stage2];
                [enc setBuffer:impl_->b_batch_argmax_vals offset:0 atIndex:0];
                [enc setBuffer:impl_->b_batch_argmax_idxs offset:0 atIndex:1];
                [enc setBuffer:impl_->b_batch_argmax offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                impl_->commit_and_wait(cb);
                memcpy(h_out_tokens + off, impl_->b_batch_argmax.contents, sizeof(int32_t) * (size_t)chunk);
                for (int b = 0; b < chunk; ++b) {
                    int slot_id = h_slots[off + b];
                    int pos = h_positions[off + b];
                    if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                        impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], pos + 1);
                    }
                }
                off += chunk;
            }
            return;
        }
        for (int b = 0; b < B; ++b) {
            int slot_id = h_slots[b];
            int pos = h_positions[b];
            impl_->slots[slot_id].df2_precommitted_len = 0;
            memcpy(impl_->b_tokens.contents, &h_tokens[b], sizeof(int32_t));
            impl_->stage_embed_nvme(cfg, &h_tokens[b], 1u);
            impl_->stage_ple_nvme(cfg, &h_tokens[b], 1u, slot_id);
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_forward_hidden(cb, enc, cfg, 1u, (uint32_t)pos, slot_id, false, (uint32_t)b);
            impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                 impl_->b_logits, 0, nil, 0,
                                 1u, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
            Q4ArgmaxParams ap{(uint32_t)cfg.vocab_size, 256u};
            [enc setComputePipelineState:impl_->pso_argmax_stage1];
            [enc setBuffer:impl_->b_logits offset:0 atIndex:0];
            [enc setBuffer:impl_->b_argmax_vals offset:0 atIndex:1];
            [enc setBuffer:impl_->b_argmax_idxs offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:impl_->pso_argmax_stage2];
            [enc setBuffer:impl_->b_argmax_vals offset:0 atIndex:0];
            [enc setBuffer:impl_->b_argmax_idxs offset:0 atIndex:1];
            [enc setBuffer:impl_->b_argmax offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            impl_->commit_and_wait(cb);
            h_out_tokens[b] = ((const int32_t*)impl_->b_argmax.contents)[0];
            if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], pos + 1);
            }
        }
    }
}

void Qwen4Model::forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots,
                                             const int32_t* h_positions, int B, std::vector<float>& h_logits_flat) {
    h_logits_flat.resize((size_t)std::max(0, B) * (size_t)cfg.vocab_size);
    @autoreleasepool {
        if (B <= 0) return;
        impl_->profile_enabled = profile_stages;
        bool has_dup_slot = false;
        for (int i = 0; i < B; ++i) {
            int slot_id = h_slots[i];
            int pos = h_positions[i];
            if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_batch_decode_logits: invalid slot_id");
            if (pos < 0 || pos + 1 > max_seq_len) throw std::runtime_error("forward_batch_decode_logits: sequence exceeds max_seq_len");
            for (int j = i + 1; j < B && !has_dup_slot; ++j) {
                if (h_slots[j] == slot_id) has_dup_slot = true;
            }
        }
        for (int i = 0; i < B; ++i) impl_->ngram_record(h_slots[i], h_tokens + i, 1, h_positions[i]);
        const bool can_batch = (B > 1 && !has_dup_slot && !impl_->cold_moe_active && !impl_->kv_nvme_active);
        if (can_batch) {
            const int max_b = std::max(1, std::min(64, max_batch_tokens));
            int off = 0;
            while (off < B) {
                const int chunk = std::min(max_b, B - off);
                if (chunk == 1) {
                    int slot_id = h_slots[off];
                    int pos = h_positions[off];
                    impl_->slots[slot_id].df2_precommitted_len = 0;
                    memcpy(impl_->b_tokens.contents, &h_tokens[off], sizeof(int32_t));
                    impl_->stage_embed_nvme(cfg, &h_tokens[off], 1u);
                    impl_->stage_ple_nvme(cfg, &h_tokens[off], 1u, slot_id);
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl_->encode_forward_hidden(cb, enc, cfg, 1u, (uint32_t)pos, slot_id, false, (uint32_t)off);
                    impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                         nil, 0, impl_->b_logits_f32, 0,
                                         1u, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
                    [enc endEncoding];
                    impl_->commit_and_wait(cb);
                    memcpy(h_logits_flat.data() + (size_t)off * (size_t)cfg.vocab_size,
                           impl_->b_logits_f32.contents, sizeof(float) * (size_t)cfg.vocab_size);
                    if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                        impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], pos + 1);
                    }
                    off += 1;
                    continue;
                }
                for (int b = 0; b < chunk; ++b) {
                    impl_->slots[h_slots[off + b]].df2_precommitted_len = 0;
                }
                impl_->ensure_batch_decode_bufs((uint32_t)chunk, (uint32_t)cfg.vocab_size, true);
                memcpy(impl_->b_tokens.contents, h_tokens + off, sizeof(int32_t) * (size_t)chunk);
                impl_->stage_embed_nvme(cfg, h_tokens + off, (uint32_t)chunk);
                impl_->stage_ple_nvme_multi(cfg, h_tokens + off, h_slots + off, (uint32_t)chunk, nullptr);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)chunk, 0u, h_slots[off],
                                             false, (uint32_t)off, 0u, 0u, h_slots + off, h_positions + off);
                impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                     nil, 0, impl_->b_batch_logits_f32, 0,
                                     (uint32_t)chunk, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
                [enc endEncoding];
                impl_->commit_and_wait(cb);
                memcpy(h_logits_flat.data() + (size_t)off * (size_t)cfg.vocab_size,
                       impl_->b_batch_logits_f32.contents, sizeof(float) * (size_t)chunk * (size_t)cfg.vocab_size);
                for (int b = 0; b < chunk; ++b) {
                    int slot_id = h_slots[off + b];
                    int pos = h_positions[off + b];
                    if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                        impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], pos + 1);
                    }
                }
                off += chunk;
            }
            return;
        }
        for (int b = 0; b < B; ++b) {
            int slot_id = h_slots[b];
            int pos = h_positions[b];
            impl_->slots[slot_id].df2_precommitted_len = 0;
            memcpy(impl_->b_tokens.contents, &h_tokens[b], sizeof(int32_t));
            impl_->stage_embed_nvme(cfg, &h_tokens[b], 1u);
            impl_->stage_ple_nvme(cfg, &h_tokens[b], 1u, slot_id);
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_forward_hidden(cb, enc, cfg, 1u, (uint32_t)pos, slot_id, false, (uint32_t)b);
            impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                 nil, 0, impl_->b_logits_f32, 0,
                                 1u, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
            [enc endEncoding];
            impl_->commit_and_wait(cb);
            memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                   impl_->b_logits_f32.contents, sizeof(float) * (size_t)cfg.vocab_size);
            if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], pos + 1);
            }
        }
    }
}

bool Qwen4Model::supports_ragged_prefill() const {
    return !impl_->nvme_embed_active && !impl_->nvme_ple_active && !impl_->cold_moe_active &&
           !impl_->kv_nvme_active &&
           !(prefill_topk > 0 && prefill_topk < cfg.num_experts_per_tok) &&
           impl_->pso_gather_rows_bf16 != nil &&
           impl_->pso_argmax_batch_stage1 != nil && impl_->pso_argmax_batch_stage2 != nil;
}

int  Qwen4Model::max_dspark_slots() const {
    return (impl_->df2_loaded || (impl_->ngram_active && impl_->verify_snaps_ready)) ? max_slots : 0;
}
bool Qwen4Model::spec_verify_ready() const { return impl_->verify_snaps_ready; }
bool Qwen4Model::ngram_drafter_active() const { return impl_->ngram_active; }
bool Qwen4Model::spec_seed_history(int slot_id, const int32_t* tokens, int n) {
    if (!impl_->ngram_active || !impl_->verify_snaps_ready || !tokens || n <= 0) return false;
    if (slot_id < 0 || slot_id >= (int)impl_->ngram_hist.size()) return false;
    impl_->ngram_hist[(size_t)slot_id].seed(tokens, n);
    return true;
}
bool Qwen4Model::nvme_ple_enabled() const { return impl_->nvme_ple_active; }
bool Qwen4Model::cold_moe_enabled() const { return impl_->cold_moe_active; }
int  Qwen4Model::cold_moe_pool_slots() const { return impl_->cold_pool_slots; }
bool Qwen4Model::cold_depth_first_enabled() const { return impl_->cold_depth_first_ready(cfg); }
int  Qwen4Model::prefill_mega_chunk_size() const {
    return impl_->cold_depth_first_ready(cfg) ? std::min(max_seq_len, 4096) : max_batch_tokens;
}

void Qwen4Model::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (impl_->ngram_active) {
        if (slot_id >= 0 && slot_id < (int)impl_->ngram_hist.size()) {
            impl_->ngram_hist[(size_t)slot_id].commit(count, start_pos, think_id, think_end_id);
        }
        return;
    }
    if (!impl_->df2_loaded || !impl_->b_aux_taps || count <= 0) return;
    if (slot_id < 0 || slot_id >= max_slots) return;
    auto& sl = impl_->slots[slot_id];
    if (sl.df2_precommitted_len > 0 && aux_tok_offset == 0 && count > sl.df2_precommitted_len) {
        start_pos += sl.df2_precommitted_len;
        count -= sl.df2_precommitted_len;
        sl.df2_precommitted_len = 0;
    }
    if (aux_tok_offset < 0 || aux_tok_offset >= impl_->df2_aux_stride) return;
    count = std::min(count, impl_->df2_aux_stride - aux_tok_offset);
    if (count > impl_->df2_kv_cap) {
        int skip = count - impl_->df2_kv_cap;
        aux_tok_offset += skip;
        start_pos += skip;
        count = impl_->df2_kv_cap;
    }
    if (count <= 0) return;
    @autoreleasepool {
        uint32_t T = (uint32_t)count;
        uint32_t D = (uint32_t)impl_->df2_hidden;
        uint32_t n_taps = (uint32_t)impl_->df2_target_layer_ids.size();
        uint32_t kv_dim = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        uint32_t stack_stride = (uint32_t)(impl_->df2_aux_stride * (int)D);
        size_t aux_byte_off = (size_t)aux_tok_offset * (size_t)D * sizeof(uint16_t);
        size_t slot_kv_off = (size_t)slot_id * (size_t)impl_->df2_kv_cap * (size_t)kv_dim * sizeof(uint16_t);

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        Q4Df2ConcatParams cp{T, D, stack_stride, n_taps};
        [enc setComputePipelineState:impl_->pso_df2_concat_taps];
        [enc setBuffer:impl_->b_aux_taps offset:aux_byte_off atIndex:0];
        [enc setBuffer:impl_->df2_ctx_cat offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_taps * D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        impl_->encode_linear(enc, impl_->df2_ctx_cat, 0, impl_->df2_fc, impl_->df2_ctx_fc, 0, nil, 0,
                             T, D, n_taps * D, false);

        Df2RmsParams rp{T, D, impl_->df2_eps};
        [enc setComputePipelineState:impl_->pso_df2_rmsnorm];
        [enc setBuffer:impl_->df2_ctx_fc offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_hidden_norm offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_ctx_norm offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int l = 0; l < impl_->df2_num_layers; ++l) {
            const auto& dlw = impl_->df2_layers[l];
            impl_->encode_linear(enc, impl_->df2_ctx_norm, 0, dlw.k_proj, impl_->df2_ctx_k, 0, nil, 0, T, kv_dim, D, false);
            impl_->encode_linear(enc, impl_->df2_ctx_norm, 0, dlw.v_proj, impl_->df2_ctx_v, 0, nil, 0, T, kv_dim, D, false);

            Df2QkRopeParams qrp{(uint32_t)start_pos, T, (uint32_t)impl_->df2_kv_heads,
                                (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->pso_df2_qk_rope];
            [enc setBuffer:impl_->df2_ctx_k offset:0 atIndex:0];
            [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_kv_heads, T, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Q4Df2RingKvParams rkp{T, (uint32_t)start_pos, (uint32_t)impl_->df2_kv_cap, kv_dim};
            uint32_t n_kv = T * kv_dim;
            [enc setComputePipelineState:impl_->pso_df2_store_ring_kv];
            [enc setBuffer:impl_->df2_ctx_k offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_ctx_v offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_k_cache[l] offset:slot_kv_off atIndex:2];
            [enc setBuffer:impl_->df2_v_cache[l] offset:slot_kv_off atIndex:3];
            [enc setBytes:&rkp length:sizeof(rkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n_kv + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        impl_->commit_async(cb);
    }
}

void Qwen4Model::commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                             const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    if (B <= 0) return;
    if (impl_->ngram_active || B == 1) {
        for (int b = 0; b < B; ++b) {
            commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets[b]);
        }
        return;
    }
    if (!impl_->df2_loaded || !impl_->b_aux_taps) return;

    struct CommitItem {
        int count;
        int start_pos;
        int slot_id;
        int aux_off;
    };
    std::vector<CommitItem> items;
    items.reserve((size_t)B);
    std::vector<int32_t> eff_counts;
    eff_counts.reserve((size_t)B);
    for (int b = 0; b < B; ++b) {
        int c = counts[b];
        int sp = start_pos[b];
        int sid = slot_ids[b];
        int aoff = aux_tok_offsets[b];
        if (c <= 0 || sid < 0 || sid >= max_slots) continue;
        auto& sl = impl_->slots[sid];
        if (sl.df2_precommitted_len > 0 && aoff == 0 && c > sl.df2_precommitted_len) {
            sp += sl.df2_precommitted_len;
            c -= sl.df2_precommitted_len;
            sl.df2_precommitted_len = 0;
        }
        if (aoff < 0 || aoff >= impl_->df2_aux_stride) continue;
        c = std::min(c, impl_->df2_aux_stride - aoff);
        if (c > impl_->df2_kv_cap) {
            int skip = c - impl_->df2_kv_cap;
            aoff += skip;
            sp += skip;
            c = impl_->df2_kv_cap;
        }
        if (c <= 0) continue;
        items.push_back({c, sp, sid, aoff});
        eff_counts.push_back(c);
    }
    if (items.empty()) return;
    auto cum_offs = ink::plan_qwen4_df2_commit_offsets(eff_counts.data(), (int)eff_counts.size());
    const int total_T = cum_offs.back();
    if (items.size() == 1u || total_T > impl_->df2_aux_stride) {
        for (const auto& it : items) {
            commit_dspark_context(it.count, it.start_pos, it.slot_id, it.aux_off);
        }
        return;
    }

    @autoreleasepool {
        const uint32_t T = (uint32_t)total_T;
        const uint32_t D = (uint32_t)impl_->df2_hidden;
        const uint32_t n_taps = (uint32_t)impl_->df2_target_layer_ids.size();
        const uint32_t kv_dim = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t stack_stride = (uint32_t)(impl_->df2_aux_stride * (int)D);

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (size_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            const size_t aux_byte_off = (size_t)it.aux_off * (size_t)D * sizeof(uint16_t);
            const size_t cat_byte_off = (size_t)cum_offs[i] * (size_t)(n_taps * D) * sizeof(uint16_t);
            Q4Df2ConcatParams cp{(uint32_t)it.count, D, stack_stride, n_taps};
            [enc setComputePipelineState:impl_->pso_df2_concat_taps];
            [enc setBuffer:impl_->b_aux_taps offset:aux_byte_off atIndex:0];
            [enc setBuffer:impl_->df2_ctx_cat offset:cat_byte_off atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_taps * D, (uint32_t)it.count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        impl_->encode_linear(enc, impl_->df2_ctx_cat, 0, impl_->df2_fc, impl_->df2_ctx_fc, 0, nil, 0,
                             T, D, n_taps * D, false);

        Df2RmsParams rp{T, D, impl_->df2_eps};
        [enc setComputePipelineState:impl_->pso_df2_rmsnorm];
        [enc setBuffer:impl_->df2_ctx_fc offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_hidden_norm offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_ctx_norm offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int l = 0; l < impl_->df2_num_layers; ++l) {
            const auto& dlw = impl_->df2_layers[l];
            impl_->encode_linear(enc, impl_->df2_ctx_norm, 0, dlw.k_proj, impl_->df2_ctx_k, 0, nil, 0, T, kv_dim, D, false);
            impl_->encode_linear(enc, impl_->df2_ctx_norm, 0, dlw.v_proj, impl_->df2_ctx_v, 0, nil, 0, T, kv_dim, D, false);

            for (size_t i = 0; i < items.size(); ++i) {
                const auto& it = items[i];
                const size_t kv_off = (size_t)cum_offs[i] * (size_t)kv_dim * sizeof(uint16_t);
                const size_t slot_kv_off = (size_t)it.slot_id * (size_t)impl_->df2_kv_cap * (size_t)kv_dim * sizeof(uint16_t);
                Df2QkRopeParams qrp{(uint32_t)it.start_pos, (uint32_t)it.count, (uint32_t)impl_->df2_kv_heads,
                                    (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
                [enc setComputePipelineState:impl_->pso_df2_qk_rope];
                [enc setBuffer:impl_->df2_ctx_k offset:kv_off atIndex:0];
                [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
                [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_kv_heads, (uint32_t)it.count, 1)
                    threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

                Q4Df2RingKvParams rkp{(uint32_t)it.count, (uint32_t)it.start_pos, (uint32_t)impl_->df2_kv_cap, kv_dim};
                uint32_t n_kv = (uint32_t)it.count * kv_dim;
                [enc setComputePipelineState:impl_->pso_df2_store_ring_kv];
                [enc setBuffer:impl_->df2_ctx_k offset:kv_off atIndex:0];
                [enc setBuffer:impl_->df2_ctx_v offset:kv_off atIndex:1];
                [enc setBuffer:impl_->df2_k_cache[l] offset:slot_kv_off atIndex:2];
                [enc setBuffer:impl_->df2_v_cache[l] offset:slot_kv_off atIndex:3];
                [enc setBytes:&rkp length:sizeof(rkp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_kv + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
        impl_->commit_async(cb);
    }
}

int Qwen4Model::try_draft_tokens(int32_t anchor_tok, int pos, int k, int32_t* out_drafts, int slot_id) {
    if (!impl_->ngram_active || slot_id < 0 || slot_id >= (int)impl_->ngram_hist.size()) return 0;
    k = std::min(k, (int)kQwen4VerifyMaxTokens - 1);
    return impl_->ngram_hist[(size_t)slot_id].draft(anchor_tok, pos, k, out_drafts, think_id, think_end_id);
}

void Qwen4Model::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                              const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!impl_->df2_loaded || num_draft <= 0) return;
    @autoreleasepool {
        uint32_t B = (uint32_t)std::min(num_draft + 1, impl_->df2_block);
        int nd = (int)B - 1;
        uint32_t D = (uint32_t)impl_->df2_hidden;
        uint32_t q_dim = (uint32_t)(impl_->df2_heads * impl_->df2_head_dim);
        uint32_t kv_dim = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        uint32_t dyn_dim = 4u * (D / (uint32_t)impl_->df2_group_size);
        size_t slot_kv_off = (size_t)slot_id * (size_t)impl_->df2_kv_cap * (size_t)kv_dim * sizeof(uint16_t);

        int32_t* tids = (int32_t*)impl_->df2_tok_ids.contents;
        tids[0] = anchor_tok;
        for (uint32_t i = 1u; i < B; ++i) tids[i] = impl_->df2_mask_id;

        if (impl_->nvme_embed_active) {
            impl_->stage_embed_nvme(cfg, tids, B);
            memcpy(impl_->df2_res.contents, impl_->b_embed.contents, (size_t)B * (size_t)D * sizeof(uint16_t));
        }

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (!impl_->nvme_embed_active) {
            uint32_t n = B * D;
            if (impl_->embed_w.is_nvfp4) {
                Q4EmbedNvfp4Params ep{B, D, impl_->embed_w.w_gs};
                [enc setComputePipelineState:impl_->pso_embed_nvfp4];
                [enc setBuffer:impl_->embed_w.w offset:0 atIndex:0];
                [enc setBuffer:impl_->embed_w.w_sc offset:0 atIndex:1];
                [enc setBuffer:impl_->df2_tok_ids offset:0 atIndex:2];
                [enc setBuffer:impl_->df2_res offset:0 atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            } else {
                Q4EmbedParams ep{B, D};
                [enc setComputePipelineState:impl_->pso_embed];
                [enc setBuffer:impl_->embed_w.w offset:0 atIndex:0];
                [enc setBuffer:impl_->df2_tok_ids offset:0 atIndex:1];
                [enc setBuffer:impl_->df2_res offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            }
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        Df2RmsParams erp{B, D, impl_->df2_eps};
        for (int i = 0; i < impl_->df2_num_layers; ++i) {
            const auto& dlw = impl_->df2_layers[i];

            [enc setComputePipelineState:impl_->pso_df2_rmsnorm];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
            [enc setBuffer:dlw.input_ln offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
            [enc setBytes:&erp length:sizeof(erp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, impl_->df2_x, 0, dlw.attn_conv_proj, impl_->df2_dyn, 0, nil, 0, B, dyn_dim, D, false);
            Df2ConvParams cv0{B, D, (uint32_t)impl_->df2_group_size, 0u};
            [enc setComputePipelineState:impl_->pso_df2_conv];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.q_proj, impl_->df2_q, 0, nil, 0, B, q_dim, D, false);
            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.k_proj, impl_->df2_k, 0, nil, 0, B, kv_dim, D, false);
            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.v_proj, impl_->df2_v, 0, nil, 0, B, kv_dim, D, false);

            Df2QkRopeParams qrp_q{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_heads,
                                  (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->pso_df2_qk_rope];
            [enc setBuffer:impl_->df2_q offset:0 atIndex:0];
            [enc setBuffer:dlw.q_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_q length:sizeof(qrp_q) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Df2QkRopeParams qrp_k{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_kv_heads,
                                  (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->pso_df2_qk_rope];
            [enc setBuffer:impl_->df2_k offset:0 atIndex:0];
            [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_k length:sizeof(qrp_k) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_kv_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Df2DraftAttnParams dap{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_kv_cap, 1u, (uint32_t)impl_->df2_window,
                                   (uint32_t)impl_->df2_heads, (uint32_t)impl_->df2_kv_heads, (uint32_t)impl_->df2_head_dim};
            [enc setComputePipelineState:impl_->pso_df2_attn];
            [enc setBuffer:impl_->df2_q offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_k offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_v offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_k_cache[i] offset:slot_kv_off atIndex:3];
            [enc setBuffer:impl_->df2_v_cache[i] offset:slot_kv_off atIndex:4];
            [enc setBuffer:impl_->df2_attn_out offset:0 atIndex:5];
            [enc setBytes:&dap length:sizeof(dap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_heads, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            impl_->encode_linear(enc, impl_->df2_attn_out, 0, dlw.o_proj, impl_->df2_proj_out, 0, nil, 0, B, D, q_dim, false);

            Df2ConvParams cv1{B, D, (uint32_t)impl_->df2_group_size, 1u};
            [enc setComputePipelineState:impl_->pso_df2_conv];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:(size_t)2u * (size_t)D * sizeof(uint16_t) atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:impl_->pso_df2_add_rmsnorm];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:1];
            [enc setBuffer:dlw.post_ln offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:3];
            [enc setBytes:&erp length:sizeof(erp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, impl_->df2_x, 0, dlw.mlp_conv_proj, impl_->df2_dyn, 0, nil, 0, B, dyn_dim, D, false);
            [enc setComputePipelineState:impl_->pso_df2_conv];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.gate_proj, impl_->df2_mlp_g, 0, nil, 0, B, (uint32_t)impl_->df2_inter, D, false);
            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.up_proj, impl_->df2_mlp_u, 0, nil, 0, B, (uint32_t)impl_->df2_inter, D, false);
            {
                uint32_t n_inter = B * (uint32_t)impl_->df2_inter;
                Q4ElemParams sp{n_inter};
                [enc setComputePipelineState:impl_->pso_swiglu];
                [enc setBuffer:impl_->df2_mlp_g offset:0 atIndex:0];
                [enc setBuffer:impl_->df2_mlp_u offset:0 atIndex:1];
                [enc setBuffer:impl_->df2_mlp_g offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_inter + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            impl_->encode_linear(enc, impl_->df2_mlp_g, 0, dlw.down_proj, impl_->df2_proj_out, 0, nil, 0, B, D, (uint32_t)impl_->df2_inter, false);

            [enc setComputePipelineState:impl_->pso_df2_conv];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:(size_t)2u * (size_t)D * sizeof(uint16_t) atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            {
                uint32_t bd_n = B * D;
                Q4ElemParams ap{bd_n};
                [enc setComputePipelineState:impl_->pso_bf16_add_inplace];
                [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
                [enc setBuffer:impl_->df2_xc offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((bd_n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        Df2RmsParams nrp{(uint32_t)nd, D, impl_->df2_eps};
        [enc setComputePipelineState:impl_->pso_df2_rmsnorm];
        [enc setBuffer:impl_->df2_res offset:(size_t)D * sizeof(uint16_t) atIndex:0];
        [enc setBuffer:impl_->df2_final_norm offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
        [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t draft_v = (impl_->df2_hot_vocab_size > 0) ? (uint32_t)impl_->df2_hot_vocab_size : (uint32_t)cfg.vocab_size;
        const MetalQ4Linear& head_w = (impl_->df2_hot_vocab_size > 0) ? impl_->df2_hot_lm_head : impl_->lm_head_w;
        impl_->encode_linear(enc, impl_->df2_x, 0, head_w, nil, 0, impl_->df2_logits_f32, 0, (uint32_t)nd, draft_v, D, true);
        impl_->encode_linear(enc, impl_->df2_x, 0, impl_->df2_sel_hproj, impl_->df2_h_sel, 0, nil, 0,
                             (uint32_t)nd, (uint32_t)impl_->df2_sel_rank, D, false);

        Df2TopKSplitParams tksp{(uint32_t)nd, draft_v, 32u};
        [enc setComputePipelineState:impl_->pso_df2_topk16_split];
        [enc setBuffer:impl_->df2_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:2];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32u, (uint32_t)nd, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:impl_->pso_df2_topk16_merge];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_top_v offset:0 atIndex:2];
        [enc setBuffer:impl_->df2_top_i offset:0 atIndex:3];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        impl_->commit_and_wait(cb);

        const float* top_v = static_cast<const float*>(impl_->df2_top_v.contents);
        const int32_t* top_i = static_cast<const int32_t*>(impl_->df2_top_i.contents);
        const uint16_t* h_sel = static_cast<const uint16_t*>(impl_->df2_h_sel.contents);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(impl_->df2_sel_pred_cb.contents);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(impl_->df2_sel_succ_cb.contents);

        (void)sel_params;
        const int sel_rank = impl_->df2_sel_rank;
        if (sel_rank <= 0) {
            throw std::runtime_error("draft_tokens: invalid df2_sel_rank");
        }
        if (impl_->df2_sel_pv.size() < static_cast<size_t>(sel_rank)) {
            impl_->df2_sel_pv.resize(static_cast<size_t>(sel_rank));
        }
        float* pv = impl_->df2_sel_pv.data();
        int32_t pred = anchor_tok;
        for (int pos = 0; pos < nd; ++pos) {
            const uint16_t* pr = pred_cb + (size_t)pred * (size_t)sel_rank;
            const uint16_t* hr = h_sel + (size_t)pos * (size_t)sel_rank;
            for (int r = 0; r < sel_rank; ++r) {
                pv[r] = q4_bf16_bits_to_f32(pr[r]) * q4_bf16_bits_to_f32(hr[r]);
            }
            float scs[16];
            float best_s = -1e30f;
            int32_t first_idx = top_i[pos * 16];
            int32_t best_tok = (impl_->df2_hot_vocab_size > 0) ? impl_->df2_hot_map[first_idx] : first_idx;
            for (int k = 0; k < 16; ++k) {
                int32_t raw_id = top_i[pos * 16 + k];
                int32_t cid = (impl_->df2_hot_vocab_size > 0) ? impl_->df2_hot_map[raw_id] : raw_id;
                const uint16_t* sr = succ_cb + (size_t)cid * (size_t)sel_rank;
                float corr = 0.0f;
                for (int r = 0; r < sel_rank; ++r) {
                    corr += pv[r] * q4_bf16_bits_to_f32(sr[r]);
                }
                float sc = top_v[pos * 16 + k] + corr;
                scs[k] = sc;
                if (sc > best_s) {
                    best_s = sc;
                    best_tok = cid;
                }
            }
            h_out_drafts[pos] = best_tok;
            if (h_out_q) {
                h_out_q[pos].count = 1;
                h_out_q[pos].ids[0] = best_tok;
                h_out_q[pos].probs[0] = 1.0f;
                h_out_q[pos].pre_conf = compute_topk_pre_conf(scs, 16, best_s);
            }
            pred = best_tok;
        }
    }
}

void Qwen4Model::draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                                    int B_seq, int num_draft, int32_t* h_out_drafts,
                                    const DFlash2SelectParams* h_sel_params,
                                    DraftTokenDist* h_out_q) {
    if (!impl_->df2_loaded || B_seq <= 0 || num_draft <= 0) return;
    if (B_seq == 1 ||
        impl_->pso_df2_conv_batch == nil || impl_->pso_df2_gather_draft_rmsnorm == nil) {
        for (int b = 0; b < B_seq; ++b) {
            draft_tokens(h_anchors[b], h_pos[b], num_draft, h_out_drafts + b * num_draft, h_slots[b],
                         h_sel_params ? &h_sel_params[b] : nullptr,
                         h_out_q ? (h_out_q + b * num_draft) : nullptr);
        }
        return;
    }
    @autoreleasepool {
        const uint32_t blk = (uint32_t)std::min(num_draft + 1, impl_->df2_block);
        const uint32_t nd = blk - 1u;
        const uint32_t total_rows = (uint32_t)B_seq * blk;
        const uint32_t total_nd = (uint32_t)B_seq * nd;
        const uint32_t D = (uint32_t)impl_->df2_hidden;
        const uint32_t q_dim = (uint32_t)(impl_->df2_heads * impl_->df2_head_dim);
        const uint32_t kv_dim = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t dyn_dim = 4u * (D / (uint32_t)impl_->df2_group_size);
        const uint32_t draft_v = (impl_->df2_hot_vocab_size > 0) ? (uint32_t)impl_->df2_hot_vocab_size : (uint32_t)cfg.vocab_size;

        impl_->ensure_df2_draft_bufs(total_rows, draft_v);

        int32_t* tids = (int32_t*)impl_->df2_tok_ids.contents;
        for (int b = 0; b < B_seq; ++b) {
            tids[(size_t)b * blk] = h_anchors[b];
            for (uint32_t i = 1u; i < blk; ++i) tids[(size_t)b * blk + i] = impl_->df2_mask_id;
        }
        if (impl_->nvme_embed_active) {
            const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
            const int64_t vocab = static_cast<int64_t>(cfg.vocab_size);
            uint8_t* dst = static_cast<uint8_t*>(impl_->df2_res.contents);
            std::vector<uint8_t> mask_row(row_bytes, 0);
            if (impl_->df2_mask_id >= 0 && static_cast<int64_t>(impl_->df2_mask_id) < vocab) {
                SafetensorsFile::pread_resolved(
                    impl_->embed_slice,
                    static_cast<size_t>(impl_->df2_mask_id) * row_bytes,
                    mask_row.data(),
                    row_bytes);
            }
            for (int b = 0; b < B_seq; ++b) {
                uint8_t* slot_dst = dst + (size_t)b * (size_t)blk * row_bytes;
                int32_t anchor = h_anchors[b];
                if (anchor >= 0 && static_cast<int64_t>(anchor) < vocab) {
                    SafetensorsFile::pread_resolved(
                        impl_->embed_slice,
                        static_cast<size_t>(anchor) * row_bytes,
                        slot_dst,
                        row_bytes);
                } else {
                    std::memset(slot_dst, 0, row_bytes);
                }
                for (uint32_t i = 1u; i < blk; ++i) {
                    std::memcpy(slot_dst + (size_t)i * row_bytes, mask_row.data(), row_bytes);
                }
            }
        }

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (!impl_->nvme_embed_active) {
            uint32_t n = total_rows * D;
            if (impl_->embed_w.is_nvfp4) {
                Q4EmbedNvfp4Params ep{total_rows, D, impl_->embed_w.w_gs};
                [enc setComputePipelineState:impl_->pso_embed_nvfp4];
                [enc setBuffer:impl_->embed_w.w offset:0 atIndex:0];
                [enc setBuffer:impl_->embed_w.w_sc offset:0 atIndex:1];
                [enc setBuffer:impl_->df2_tok_ids offset:0 atIndex:2];
                [enc setBuffer:impl_->df2_res offset:0 atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            } else {
                Q4EmbedParams ep{total_rows, D};
                [enc setComputePipelineState:impl_->pso_embed];
                [enc setBuffer:impl_->embed_w.w offset:0 atIndex:0];
                [enc setBuffer:impl_->df2_tok_ids offset:0 atIndex:1];
                [enc setBuffer:impl_->df2_res offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            }
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        Df2RmsParams erp{total_rows, D, impl_->df2_eps};
        Q4Df2ConvBatchParams cv0{(uint32_t)B_seq, blk, D, (uint32_t)impl_->df2_group_size, 0u};
        Q4Df2ConvBatchParams cv1{(uint32_t)B_seq, blk, D, (uint32_t)impl_->df2_group_size, 1u};
        for (int i = 0; i < impl_->df2_num_layers; ++i) {
            const auto& dlw = impl_->df2_layers[i];

            [enc setComputePipelineState:impl_->pso_df2_rmsnorm];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
            [enc setBuffer:dlw.input_ln offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
            [enc setBytes:&erp length:sizeof(erp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(total_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, impl_->df2_x, 0, dlw.attn_conv_proj, impl_->df2_dyn, 0, nil, 0, total_rows, dyn_dim, D, false);
            [enc setComputePipelineState:impl_->pso_df2_conv_batch];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, total_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.q_proj, impl_->df2_q, 0, nil, 0, total_rows, q_dim, D, false);
            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.k_proj, impl_->df2_k, 0, nil, 0, total_rows, kv_dim, D, false);
            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.v_proj, impl_->df2_v, 0, nil, 0, total_rows, kv_dim, D, false);

            [enc endEncoding];
            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int b = 0; b < B_seq; ++b) {
                const size_t q_off = (size_t)b * blk * (size_t)q_dim * sizeof(uint16_t);
                const size_t kv_off = (size_t)b * blk * (size_t)kv_dim * sizeof(uint16_t);
                Df2QkRopeParams qrp_q{(uint32_t)h_pos[b], blk, (uint32_t)impl_->df2_heads,
                                      (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
                [cenc setComputePipelineState:impl_->pso_df2_qk_rope];
                [cenc setBuffer:impl_->df2_q offset:q_off atIndex:0];
                [cenc setBuffer:dlw.q_norm offset:0 atIndex:1];
                [cenc setBytes:&qrp_q length:sizeof(qrp_q) atIndex:2];
                [cenc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_heads, blk, 1)
                    threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

                Df2QkRopeParams qrp_k{(uint32_t)h_pos[b], blk, (uint32_t)impl_->df2_kv_heads,
                                      (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
                [cenc setComputePipelineState:impl_->pso_df2_qk_rope];
                [cenc setBuffer:impl_->df2_k offset:kv_off atIndex:0];
                [cenc setBuffer:dlw.k_norm offset:0 atIndex:1];
                [cenc setBytes:&qrp_k length:sizeof(qrp_k) atIndex:2];
                [cenc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_kv_heads, blk, 1)
                    threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];
            }
            [cenc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            for (int b = 0; b < B_seq; ++b) {
                const size_t q_off = (size_t)b * blk * (size_t)q_dim * sizeof(uint16_t);
                const size_t kv_off = (size_t)b * blk * (size_t)kv_dim * sizeof(uint16_t);
                const size_t slot_kv_off = (size_t)h_slots[b] * (size_t)impl_->df2_kv_cap * (size_t)kv_dim * sizeof(uint16_t);
                Df2DraftAttnParams dap{(uint32_t)h_pos[b], blk, (uint32_t)impl_->df2_kv_cap, 1u, (uint32_t)impl_->df2_window,
                                       (uint32_t)impl_->df2_heads, (uint32_t)impl_->df2_kv_heads, (uint32_t)impl_->df2_head_dim};
                [cenc setComputePipelineState:impl_->pso_df2_attn];
                [cenc setBuffer:impl_->df2_q offset:q_off atIndex:0];
                [cenc setBuffer:impl_->df2_k offset:kv_off atIndex:1];
                [cenc setBuffer:impl_->df2_v offset:kv_off atIndex:2];
                [cenc setBuffer:impl_->df2_k_cache[i] offset:slot_kv_off atIndex:3];
                [cenc setBuffer:impl_->df2_v_cache[i] offset:slot_kv_off atIndex:4];
                [cenc setBuffer:impl_->df2_attn_out offset:q_off atIndex:5];
                [cenc setBytes:&dap length:sizeof(dap) atIndex:6];
                [cenc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_heads, blk, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [cenc endEncoding];
            enc = [cb computeCommandEncoder];

            impl_->encode_linear(enc, impl_->df2_attn_out, 0, dlw.o_proj, impl_->df2_proj_out, 0, nil, 0, total_rows, D, q_dim, false);

            [enc setComputePipelineState:impl_->pso_df2_conv_batch];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:(size_t)2u * (size_t)D * sizeof(uint16_t) atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, total_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:impl_->pso_df2_add_rmsnorm];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:1];
            [enc setBuffer:dlw.post_ln offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:3];
            [enc setBytes:&erp length:sizeof(erp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(total_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, impl_->df2_x, 0, dlw.mlp_conv_proj, impl_->df2_dyn, 0, nil, 0, total_rows, dyn_dim, D, false);
            [enc setComputePipelineState:impl_->pso_df2_conv_batch];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, total_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.gate_proj, impl_->df2_mlp_g, 0, nil, 0, total_rows, (uint32_t)impl_->df2_inter, D, false);
            impl_->encode_linear(enc, impl_->df2_xc, 0, dlw.up_proj, impl_->df2_mlp_u, 0, nil, 0, total_rows, (uint32_t)impl_->df2_inter, D, false);
            {
                uint32_t n_inter = total_rows * (uint32_t)impl_->df2_inter;
                Q4ElemParams sp{n_inter};
                [enc setComputePipelineState:impl_->pso_swiglu];
                [enc setBuffer:impl_->df2_mlp_g offset:0 atIndex:0];
                [enc setBuffer:impl_->df2_mlp_u offset:0 atIndex:1];
                [enc setBuffer:impl_->df2_mlp_g offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_inter + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            impl_->encode_linear(enc, impl_->df2_mlp_g, 0, dlw.down_proj, impl_->df2_proj_out, 0, nil, 0, total_rows, D, (uint32_t)impl_->df2_inter, false);

            [enc setComputePipelineState:impl_->pso_df2_conv_batch];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:(size_t)2u * (size_t)D * sizeof(uint16_t) atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, total_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            {
                uint32_t bd_n = total_rows * D;
                Q4ElemParams ap{bd_n};
                [enc setComputePipelineState:impl_->pso_bf16_add_inplace];
                [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
                [enc setBuffer:impl_->df2_xc offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((bd_n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        Q4Df2GatherRmsParams grp{(uint32_t)B_seq, blk, nd, D, impl_->df2_eps};
        [enc setComputePipelineState:impl_->pso_df2_gather_draft_rmsnorm];
        [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_final_norm offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
        [enc setBytes:&grp length:sizeof(grp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(total_nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const MetalQ4Linear& head_w = (impl_->df2_hot_vocab_size > 0) ? impl_->df2_hot_lm_head : impl_->lm_head_w;
        impl_->encode_linear(enc, impl_->df2_x, 0, head_w, nil, 0, impl_->df2_logits_f32, 0, total_nd, draft_v, D, true);
        impl_->encode_linear(enc, impl_->df2_x, 0, impl_->df2_sel_hproj, impl_->df2_h_sel, 0, nil, 0,
                             total_nd, (uint32_t)impl_->df2_sel_rank, D, false);

        Df2TopKSplitParams tksp{total_nd, draft_v, 32u};
        [enc setComputePipelineState:impl_->pso_df2_topk16_split];
        [enc setBuffer:impl_->df2_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:2];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32u, total_nd, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:impl_->pso_df2_topk16_merge];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_top_v offset:0 atIndex:2];
        [enc setBuffer:impl_->df2_top_i offset:0 atIndex:3];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(total_nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        impl_->commit_and_wait(cb);

        const float* top_v = static_cast<const float*>(impl_->df2_top_v.contents);
        const int32_t* top_i = static_cast<const int32_t*>(impl_->df2_top_i.contents);
        const uint16_t* h_sel = static_cast<const uint16_t*>(impl_->df2_h_sel.contents);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(impl_->df2_sel_pred_cb.contents);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(impl_->df2_sel_succ_cb.contents);

        (void)h_sel_params;
        const int sel_rank = impl_->df2_sel_rank;
        if (sel_rank <= 0) {
            throw std::runtime_error("draft_tokens_batch: invalid df2_sel_rank");
        }
        if (impl_->df2_sel_pv.size() < static_cast<size_t>(sel_rank)) {
            impl_->df2_sel_pv.resize(static_cast<size_t>(sel_rank));
        }
        float* pv = impl_->df2_sel_pv.data();
        for (int b = 0; b < B_seq; ++b) {
            int32_t pred = h_anchors[b];
            for (int pos = 0; pos < (int)nd; ++pos) {
                const int row = b * (int)nd + pos;
                const uint16_t* pr = pred_cb + (size_t)pred * (size_t)sel_rank;
                const uint16_t* hr = h_sel + (size_t)row * (size_t)sel_rank;
                for (int r = 0; r < sel_rank; ++r) {
                    pv[r] = q4_bf16_bits_to_f32(pr[r]) * q4_bf16_bits_to_f32(hr[r]);
                }
                float scs[16];
                float best_s = -1e30f;
                int32_t first_idx = top_i[row * 16];
                int32_t best_tok = (impl_->df2_hot_vocab_size > 0) ? impl_->df2_hot_map[first_idx] : first_idx;
                for (int k = 0; k < 16; ++k) {
                    int32_t raw_id = top_i[row * 16 + k];
                    int32_t cid = (impl_->df2_hot_vocab_size > 0) ? impl_->df2_hot_map[raw_id] : raw_id;
                    const uint16_t* sr = succ_cb + (size_t)cid * (size_t)sel_rank;
                    float corr = 0.0f;
                    for (int r = 0; r < sel_rank; ++r) {
                        corr += pv[r] * q4_bf16_bits_to_f32(sr[r]);
                    }
                    float sc = top_v[row * 16 + k] + corr;
                    scs[k] = sc;
                    if (sc > best_s) {
                        best_s = sc;
                        best_tok = cid;
                    }
                }
                h_out_drafts[b * num_draft + pos] = best_tok;
                if (h_out_q) {
                    h_out_q[b * num_draft + pos].count = 1;
                    h_out_q[b * num_draft + pos].ids[0] = best_tok;
                    h_out_q[b * num_draft + pos].probs[0] = 1.0f;
                    h_out_q[b * num_draft + pos].pre_conf = compute_topk_pre_conf(scs, 16, best_s);
                }
                pred = best_tok;
            }
        }
    }
}

void Qwen4Model::forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (L <= 0 || L > (int)kQwen4VerifyMaxTokens) throw std::runtime_error("forward_verify_greedy: L must be in 1..8");
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_verify_greedy: invalid slot_id");
    if (start_pos < 0 || start_pos + L > max_seq_len) throw std::runtime_error("forward_verify_greedy: sequence exceeds max_seq_len");
    impl_->ngram_record(slot_id, h_tokens, L, start_pos);

    @autoreleasepool {
        impl_->profile_enabled = profile_stages;
        if (impl_->pso_argmax_batch_stage1 == nil || impl_->pso_argmax_batch_stage2 == nil) {
            throw std::runtime_error("forward_verify_greedy: argmax pipeline not initialized");
        }
        impl_->ensure_verify_bufs((uint32_t)cfg.vocab_size, true, false);
        auto& sl = impl_->slots[slot_id];
        memcpy(sl.h_ple_hist_pre, sl.ple_tok_hist.contents, sizeof(sl.h_ple_hist_pre));
        sl.last_verify_L = L;
        for (int i = 0; i < L; ++i) sl.h_verify_tokens[i] = h_tokens[i];

        memcpy(impl_->b_tokens.contents, h_tokens, sizeof(int32_t) * (size_t)L);
        impl_->stage_embed_nvme(cfg, h_tokens, (uint32_t)L);
        impl_->stage_ple_nvme(cfg, h_tokens, (uint32_t)L, slot_id);

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)L, (uint32_t)start_pos, slot_id, true);

        impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                             impl_->b_verify_logits, 0, nil, 0,
                             (uint32_t)L, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
        Q4ArgmaxBatchSplitParams ap{(uint32_t)L, (uint32_t)cfg.vocab_size, 64u};
        [enc setComputePipelineState:impl_->pso_argmax_batch_stage1];
        [enc setBuffer:impl_->b_verify_logits offset:0 atIndex:0];
        [enc setBuffer:impl_->b_verify_argmax_vals offset:0 atIndex:1];
        [enc setBuffer:impl_->b_verify_argmax_idxs offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64u, (uint32_t)L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:impl_->pso_argmax_batch_stage2];
        [enc setBuffer:impl_->b_verify_argmax_vals offset:0 atIndex:0];
        [enc setBuffer:impl_->b_verify_argmax_idxs offset:0 atIndex:1];
        [enc setBuffer:impl_->b_verify_argmax offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)L, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        impl_->commit_and_wait(cb);
        if (profile_stages && !impl_->cold_moe_active) {
            double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            if (dt > 0.0 && dt < 1e6) impl_->prof_stage_ms[Impl::kProfLMHead] += dt;
            impl_->flush_prof_cbs();
        }

        memcpy(h_out_tokens, impl_->b_verify_argmax.contents, sizeof(int32_t) * (size_t)L);
        if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
            impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + L);
        }
    }
}

void Qwen4Model::forward_batch_verify_greedy(const int32_t* h_tokens, const int32_t* h_slots,
                                             const int32_t* h_positions, int B, int L, int32_t* h_out_tokens) {
    if (L <= 0 || L > (int)kQwen4VerifyMaxTokens) throw std::runtime_error("forward_batch_verify_greedy: L must be in 1..8");
    if (B <= 0) return;
    std::vector<int32_t> lens((size_t)B, L);
    forward_batch_verify_greedy_ragged(h_tokens, h_slots, h_positions, lens.data(), B, h_out_tokens);
}

void Qwen4Model::forward_batch_verify_greedy_ragged(const int32_t* h_tokens, const int32_t* h_slots,
                                                    const int32_t* h_positions, const int32_t* h_lens,
                                                    int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    @autoreleasepool {
        impl_->profile_enabled = profile_stages;
        std::vector<int32_t> tok_offs((size_t)B + 1u, 0);
        for (int i = 0; i < B; ++i) {
            int slot_id = h_slots[i];
            int start_pos = h_positions[i];
            int len = h_lens[i];
            if (len <= 0 || len > (int)kQwen4VerifyMaxTokens) throw std::runtime_error("forward_batch_verify_greedy_ragged: L must be in 1..8");
            if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_batch_verify_greedy_ragged: invalid slot_id");
            if (start_pos < 0 || start_pos + len > max_seq_len) throw std::runtime_error("forward_batch_verify_greedy_ragged: sequence exceeds max_seq_len");
            tok_offs[(size_t)i + 1u] = tok_offs[(size_t)i] + len;
        }
        const bool has_dup_slot = ink::qwen4_verify_batch_has_duplicate_slots(h_slots, B);
        for (int i = 0; i < B; ++i) {
            impl_->ngram_record(h_slots[i], h_tokens + tok_offs[(size_t)i], h_lens[i], h_positions[i]);
        }
        const bool can_batch = (B > 1 && !has_dup_slot && !impl_->cold_moe_active && !impl_->kv_nvme_active &&
                                impl_->pso_argmax_batch_stage1 != nil && impl_->pso_argmax_batch_stage2 != nil);
        if (can_batch) {
            auto chunks = ink::plan_qwen4_verify_batch_chunks(h_lens, B, max_batch_tokens, 64);
            for (const auto& ch : chunks) {
                if (ch.seg_count == 1) {
                    impl_->ensure_verify_bufs((uint32_t)cfg.vocab_size, true, false);
                    int idx = ch.seg_start;
                    int slot_id = h_slots[idx];
                    int start_pos = h_positions[idx];
                    int len = h_lens[idx];
                    const int32_t* tok_b = h_tokens + ch.token_offset;
                    auto& sl = impl_->slots[slot_id];
                    sl.df2_precommitted_len = 0;
                    memcpy(sl.h_ple_hist_pre, sl.ple_tok_hist.contents, sizeof(sl.h_ple_hist_pre));
                    sl.last_verify_L = len;
                    for (int i = 0; i < len; ++i) sl.h_verify_tokens[i] = tok_b[i];
                    memcpy(impl_->b_tokens.contents, tok_b, sizeof(int32_t) * (size_t)len);
                    impl_->stage_embed_nvme(cfg, tok_b, (uint32_t)len);
                    impl_->stage_ple_nvme(cfg, tok_b, (uint32_t)len, slot_id);
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)len, (uint32_t)start_pos, slot_id, true, (uint32_t)ch.token_offset);
                    impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                         impl_->b_verify_logits, 0, nil, 0,
                                         (uint32_t)len, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
                    Q4ArgmaxBatchSplitParams ap{(uint32_t)len, (uint32_t)cfg.vocab_size, 64u};
                    [enc setComputePipelineState:impl_->pso_argmax_batch_stage1];
                    [enc setBuffer:impl_->b_verify_logits offset:0 atIndex:0];
                    [enc setBuffer:impl_->b_verify_argmax_vals offset:0 atIndex:1];
                    [enc setBuffer:impl_->b_verify_argmax_idxs offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64u, (uint32_t)len, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:impl_->pso_argmax_batch_stage2];
                    [enc setBuffer:impl_->b_verify_argmax_vals offset:0 atIndex:0];
                    [enc setBuffer:impl_->b_verify_argmax_idxs offset:0 atIndex:1];
                    [enc setBuffer:impl_->b_verify_argmax offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)len, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding];
                    impl_->commit_and_wait(cb);
                    memcpy(h_out_tokens + ch.token_offset, impl_->b_verify_argmax.contents, sizeof(int32_t) * (size_t)len);
                    if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                        impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + len);
                    }
                    continue;
                }
                const uint32_t total_T = (uint32_t)ch.total_tokens;
                for (int b = 0; b < ch.seg_count; ++b) {
                    int idx = ch.seg_start + b;
                    int slot_id = h_slots[idx];
                    int len = h_lens[idx];
                    const int32_t* tok_b = h_tokens + ch.token_offset + ch.local_offsets[(size_t)b];
                    auto& sl = impl_->slots[slot_id];
                    sl.df2_precommitted_len = 0;
                    memcpy(sl.h_ple_hist_pre, sl.ple_tok_hist.contents, sizeof(sl.h_ple_hist_pre));
                    sl.last_verify_L = len;
                    for (int i = 0; i < len; ++i) sl.h_verify_tokens[i] = tok_b[i];
                }
                impl_->ensure_batch_decode_bufs(total_T, (uint32_t)cfg.vocab_size, false);
                memcpy(impl_->b_tokens.contents, h_tokens + ch.token_offset, sizeof(int32_t) * (size_t)total_T);
                impl_->stage_embed_nvme(cfg, h_tokens + ch.token_offset, total_T);
                impl_->stage_ple_nvme_multi(cfg, h_tokens + ch.token_offset,
                                            h_slots + ch.seg_start, (uint32_t)ch.seg_count,
                                            ch.local_offsets.data());
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->encode_forward_hidden(cb, enc, cfg, total_T, 0u, h_slots[ch.seg_start], true, (uint32_t)ch.token_offset,
                                             0u, 0u, h_slots + ch.seg_start, h_positions + ch.seg_start,
                                             (uint32_t)ch.seg_count, ch.local_offsets.data());
                impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                     impl_->b_batch_logits, 0, nil, 0,
                                     total_T, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
                Q4ArgmaxBatchSplitParams ap{total_T, (uint32_t)cfg.vocab_size, 64u};
                [enc setComputePipelineState:impl_->pso_argmax_batch_stage1];
                [enc setBuffer:impl_->b_batch_logits offset:0 atIndex:0];
                [enc setBuffer:impl_->b_batch_argmax_vals offset:0 atIndex:1];
                [enc setBuffer:impl_->b_batch_argmax_idxs offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64u, total_T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:impl_->pso_argmax_batch_stage2];
                [enc setBuffer:impl_->b_batch_argmax_vals offset:0 atIndex:0];
                [enc setBuffer:impl_->b_batch_argmax_idxs offset:0 atIndex:1];
                [enc setBuffer:impl_->b_batch_argmax offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(total_T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                impl_->commit_and_wait(cb);
                memcpy(h_out_tokens + ch.token_offset, impl_->b_batch_argmax.contents, sizeof(int32_t) * (size_t)total_T);
                for (int b = 0; b < ch.seg_count; ++b) {
                    int idx = ch.seg_start + b;
                    int slot_id = h_slots[idx];
                    int start_pos = h_positions[idx];
                    int len = h_lens[idx];
                    if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                        impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + len);
                    }
                }
            }
            return;
        }
        if (impl_->pso_argmax_batch_stage1 == nil || impl_->pso_argmax_batch_stage2 == nil) {
            throw std::runtime_error("forward_batch_verify_greedy_ragged: argmax pipeline not initialized");
        }
        impl_->ensure_verify_bufs((uint32_t)cfg.vocab_size, true, false);
        for (int b = 0; b < B; ++b) {
            int slot_id = h_slots[b];
            int start_pos = h_positions[b];
            int len = h_lens[b];
            int tok_off = tok_offs[(size_t)b];
            const int32_t* tok_b = h_tokens + tok_off;
            auto& sl = impl_->slots[slot_id];
            sl.df2_precommitted_len = 0;
            memcpy(sl.h_ple_hist_pre, sl.ple_tok_hist.contents, sizeof(sl.h_ple_hist_pre));
            sl.last_verify_L = len;
            for (int i = 0; i < len; ++i) sl.h_verify_tokens[i] = tok_b[i];

            memcpy(impl_->b_tokens.contents, tok_b, sizeof(int32_t) * (size_t)len);
            impl_->stage_embed_nvme(cfg, tok_b, (uint32_t)len);
            impl_->stage_ple_nvme(cfg, tok_b, (uint32_t)len, slot_id);

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)len, (uint32_t)start_pos, slot_id, true, (uint32_t)tok_off);

            impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                 impl_->b_verify_logits, 0, nil, 0,
                                 (uint32_t)len, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
            Q4ArgmaxBatchSplitParams ap{(uint32_t)len, (uint32_t)cfg.vocab_size, 64u};
            [enc setComputePipelineState:impl_->pso_argmax_batch_stage1];
            [enc setBuffer:impl_->b_verify_logits offset:0 atIndex:0];
            [enc setBuffer:impl_->b_verify_argmax_vals offset:0 atIndex:1];
            [enc setBuffer:impl_->b_verify_argmax_idxs offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(64u, (uint32_t)len, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:impl_->pso_argmax_batch_stage2];
            [enc setBuffer:impl_->b_verify_argmax_vals offset:0 atIndex:0];
            [enc setBuffer:impl_->b_verify_argmax_idxs offset:0 atIndex:1];
            [enc setBuffer:impl_->b_verify_argmax offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)len, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            impl_->commit_and_wait(cb);

            memcpy(h_out_tokens + tok_off, impl_->b_verify_argmax.contents, sizeof(int32_t) * (size_t)len);
            if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + len);
            }
        }
    }
}

SpecVerifyResult Qwen4Model::forward_verify_sampled(
    const int32_t* h_tokens, int L, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker,
    int slot_id) {
    if (L <= 0 || L > (int)kQwen4VerifyMaxTokens) throw std::runtime_error("forward_verify_sampled: L must be in 1..8");
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_verify_sampled: invalid slot_id");
    if (start_pos < 0 || start_pos + L > max_seq_len) throw std::runtime_error("forward_verify_sampled: sequence exceeds max_seq_len");
    impl_->ngram_record(slot_id, h_tokens, L, start_pos);

    @autoreleasepool {
        impl_->ensure_verify_bufs((uint32_t)cfg.vocab_size, false, true);
        auto& sl = impl_->slots[slot_id];
        memcpy(sl.h_ple_hist_pre, sl.ple_tok_hist.contents, sizeof(sl.h_ple_hist_pre));
        sl.last_verify_L = L;
        for (int i = 0; i < L; ++i) sl.h_verify_tokens[i] = h_tokens[i];

        memcpy(impl_->b_tokens.contents, h_tokens, sizeof(int32_t) * (size_t)L);
        impl_->stage_embed_nvme(cfg, h_tokens, (uint32_t)L);
        impl_->stage_ple_nvme(cfg, h_tokens, (uint32_t)L, slot_id);

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)L, (uint32_t)start_pos, slot_id, true);

        impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                             nil, 0, impl_->b_verify_logits_f32, 0,
                             (uint32_t)L, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
        [enc endEncoding];
        impl_->commit_and_wait(cb);

        if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
            impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + L);
        }
        return speculative_verify_sequence(
            static_cast<const float*>(impl_->b_verify_logits_f32.contents), L - 1, cfg.vocab_size,
            h_tokens + 1, temp, top_p, rng, 0.0f, draft_dists, think_tracker, top_k, min_p, dry_tracker);
    }
}

void Qwen4Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (L <= 0 || L > (int)kQwen4VerifyMaxTokens) throw std::runtime_error("forward_batch_verify_sampled: L must be in 1..8");
    if (B <= 0) return;
    std::vector<int32_t> lens((size_t)B, L);
    forward_batch_verify_sampled_ragged(
        h_tokens, h_slots, h_positions, lens.data(), B,
        temps, top_ps, rngs, think_trackers, results,
        top_ks, draft_dists, min_ps, dry_trackers);
}

void Qwen4Model::forward_batch_verify_sampled_ragged(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    @autoreleasepool {
        impl_->profile_enabled = profile_stages;
        std::vector<int32_t> tok_offs((size_t)B + 1u, 0);
        for (int i = 0; i < B; ++i) {
            int slot_id = h_slots[i];
            int start_pos = h_positions[i];
            int len = h_lens[i];
            if (len <= 0 || len > (int)kQwen4VerifyMaxTokens) throw std::runtime_error("forward_batch_verify_sampled_ragged: L must be in 1..8");
            if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_batch_verify_sampled_ragged: invalid slot_id");
            if (start_pos < 0 || start_pos + len > max_seq_len) throw std::runtime_error("forward_batch_verify_sampled_ragged: sequence exceeds max_seq_len");
            tok_offs[(size_t)i + 1u] = tok_offs[(size_t)i] + len;
        }
        const bool has_dup_slot = ink::qwen4_verify_batch_has_duplicate_slots(h_slots, B);
        for (int i = 0; i < B; ++i) {
            impl_->ngram_record(h_slots[i], h_tokens + tok_offs[(size_t)i], h_lens[i], h_positions[i]);
        }
        const bool can_batch = (B > 1 && !has_dup_slot && !impl_->cold_moe_active && !impl_->kv_nvme_active);
        if (can_batch) {
            auto chunks = ink::plan_qwen4_verify_batch_chunks(h_lens, B, max_batch_tokens, 64);
            for (const auto& ch : chunks) {
                if (ch.seg_count == 1) {
                    impl_->ensure_verify_bufs((uint32_t)cfg.vocab_size, false, true);
                    int idx = ch.seg_start;
                    int slot_id = h_slots[idx];
                    int start_pos = h_positions[idx];
                    int len = h_lens[idx];
                    const int32_t* tok_b = h_tokens + ch.token_offset;
                    auto& sl = impl_->slots[slot_id];
                    sl.df2_precommitted_len = 0;
                    memcpy(sl.h_ple_hist_pre, sl.ple_tok_hist.contents, sizeof(sl.h_ple_hist_pre));
                    sl.last_verify_L = len;
                    for (int i = 0; i < len; ++i) sl.h_verify_tokens[i] = tok_b[i];
                    memcpy(impl_->b_tokens.contents, tok_b, sizeof(int32_t) * (size_t)len);
                    impl_->stage_embed_nvme(cfg, tok_b, (uint32_t)len);
                    impl_->stage_ple_nvme(cfg, tok_b, (uint32_t)len, slot_id);
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)len, (uint32_t)start_pos, slot_id, true, (uint32_t)ch.token_offset);
                    impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                         nil, 0, impl_->b_verify_logits_f32, 0,
                                         (uint32_t)len, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
                    [enc endEncoding];
                    impl_->commit_and_wait(cb);
                    if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                        impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + len);
                    }
                    results[idx] = speculative_verify_sequence(
                        static_cast<const float*>(impl_->b_verify_logits_f32.contents), len - 1, cfg.vocab_size,
                        tok_b + 1, temps[idx], top_ps[idx], *rngs[idx], 0.0f,
                        draft_dists ? draft_dists[idx] : nullptr,
                        think_trackers ? think_trackers[idx] : nullptr,
                        top_ks ? top_ks[idx] : 0,
                        min_ps ? min_ps[idx] : 0.0f,
                        dry_trackers ? dry_trackers[idx] : nullptr);
                    continue;
                }
                const uint32_t total_T = (uint32_t)ch.total_tokens;
                for (int b = 0; b < ch.seg_count; ++b) {
                    int idx = ch.seg_start + b;
                    int slot_id = h_slots[idx];
                    int len = h_lens[idx];
                    const int32_t* tok_b = h_tokens + ch.token_offset + ch.local_offsets[(size_t)b];
                    auto& sl = impl_->slots[slot_id];
                    sl.df2_precommitted_len = 0;
                    memcpy(sl.h_ple_hist_pre, sl.ple_tok_hist.contents, sizeof(sl.h_ple_hist_pre));
                    sl.last_verify_L = len;
                    for (int i = 0; i < len; ++i) sl.h_verify_tokens[i] = tok_b[i];
                }
                impl_->ensure_batch_decode_bufs(total_T, (uint32_t)cfg.vocab_size, true);
                memcpy(impl_->b_tokens.contents, h_tokens + ch.token_offset, sizeof(int32_t) * (size_t)total_T);
                impl_->stage_embed_nvme(cfg, h_tokens + ch.token_offset, total_T);
                impl_->stage_ple_nvme_multi(cfg, h_tokens + ch.token_offset,
                                            h_slots + ch.seg_start, (uint32_t)ch.seg_count,
                                            ch.local_offsets.data());
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->encode_forward_hidden(cb, enc, cfg, total_T, 0u, h_slots[ch.seg_start], true, (uint32_t)ch.token_offset,
                                             0u, 0u, h_slots + ch.seg_start, h_positions + ch.seg_start,
                                             (uint32_t)ch.seg_count, ch.local_offsets.data());
                impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                     nil, 0, impl_->b_batch_logits_f32, 0,
                                     total_T, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
                [enc endEncoding];
                impl_->commit_and_wait(cb);
                const float* all_logits = static_cast<const float*>(impl_->b_batch_logits_f32.contents);
                for (int b = 0; b < ch.seg_count; ++b) {
                    int idx = ch.seg_start + b;
                    int slot_id = h_slots[idx];
                    int start_pos = h_positions[idx];
                    int len = h_lens[idx];
                    if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                        impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + len);
                    }
                }
                const int seg_start = ch.seg_start;
                const int tok_offset = ch.token_offset;
                const int32_t* local_offs = ch.local_offsets.data();
                const int vocab_sz = cfg.vocab_size;
                dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                dispatch_apply((size_t)ch.seg_count, dq, ^(size_t b) {
                    int idx = seg_start + (int)b;
                    int len = h_lens[idx];
                    int local_off = local_offs[b];
                    const int32_t* tok_b = h_tokens + tok_offset + local_off;
                    results[idx] = speculative_verify_sequence(
                        all_logits + (size_t)local_off * (size_t)vocab_sz, len - 1, vocab_sz,
                        tok_b + 1, temps[idx], top_ps[idx], *rngs[idx], 0.0f,
                        draft_dists ? draft_dists[idx] : nullptr,
                        think_trackers ? think_trackers[idx] : nullptr,
                        top_ks ? top_ks[idx] : 0,
                        min_ps ? min_ps[idx] : 0.0f,
                        dry_trackers ? dry_trackers[idx] : nullptr);
                });
            }
            return;
        }
        impl_->ensure_verify_bufs((uint32_t)cfg.vocab_size, false, true);
        for (int b = 0; b < B; ++b) {
            int slot_id = h_slots[b];
            int start_pos = h_positions[b];
            int len = h_lens[b];
            int tok_off = tok_offs[(size_t)b];
            const int32_t* tok_b = h_tokens + tok_off;
            auto& sl = impl_->slots[slot_id];
            sl.df2_precommitted_len = 0;
            memcpy(sl.h_ple_hist_pre, sl.ple_tok_hist.contents, sizeof(sl.h_ple_hist_pre));
            sl.last_verify_L = len;
            for (int i = 0; i < len; ++i) sl.h_verify_tokens[i] = tok_b[i];

            memcpy(impl_->b_tokens.contents, tok_b, sizeof(int32_t) * (size_t)len);
            impl_->stage_embed_nvme(cfg, tok_b, (uint32_t)len);
            impl_->stage_ple_nvme(cfg, tok_b, (uint32_t)len, slot_id);

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)len, (uint32_t)start_pos, slot_id, true, (uint32_t)tok_off);

            impl_->encode_linear(enc, impl_->b_mixed, 0, impl_->lm_head_w,
                                 nil, 0, impl_->b_verify_logits_f32, 0,
                                 (uint32_t)len, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
            [enc endEncoding];
            impl_->commit_and_wait(cb);

            if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], start_pos + len);
            }
            results[b] = speculative_verify_sequence(
                static_cast<const float*>(impl_->b_verify_logits_f32.contents), len - 1, cfg.vocab_size,
                tok_b + 1, temps[b], top_ps[b], *rngs[b], 0.0f,
                draft_dists ? draft_dists[b] : nullptr,
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0,
                min_ps ? min_ps[b] : 0.0f,
                dry_trackers ? dry_trackers[b] : nullptr);
        }
    }
}

void Qwen4Model::forward_ragged_prefill_greedy(
    const int32_t* h_tokens, const int32_t* h_tok_slots, const int32_t* h_tok_pos,
    const int32_t* h_slots, const int32_t* h_offsets,
    int B, int total_T, int32_t* h_out_tokens,
    const float* temps, const float* top_ps,
    const int* top_ks, std::mt19937* const* rngs,
    const float* min_ps) {
    (void)h_tok_slots;
    if (B <= 0) return;
    for (int b = 0; b < B && impl_->ngram_active; ++b) {
        const int off = h_offsets[b];
        const int len = h_offsets[b + 1] - off;
        if (off >= 0 && len > 0 && off + len <= total_T) impl_->ngram_record(h_slots[b], h_tokens + off, len, h_tok_pos[off]);
    }
    bool can_batch = supports_ragged_prefill() && B > 1 && total_T > 0 && total_T <= max_batch_tokens &&
                     h_offsets[0] == 0 && h_offsets[B] == total_T;
    std::vector<int32_t> seg_positions(B, 0);
    std::vector<uint32_t> last_rows(B, 0u);
    if (can_batch) {
        for (int b = 0; b < B; ++b) {
            int off = h_offsets[b];
            int end = h_offsets[b + 1];
            int len = end - off;
            int slot_id = h_slots[b];
            if (len <= 0 || off < 0 || end > total_T || slot_id < 0 || slot_id >= max_slots) {
                can_batch = false;
                break;
            }
            int pos0 = h_tok_pos[off];
            if (pos0 < 0 || pos0 + len > max_seq_len) {
                can_batch = false;
                break;
            }
            for (int t = 1; t < len; ++t) {
                if (h_tok_pos[off + t] != pos0 + t) {
                    can_batch = false;
                    break;
                }
            }
            if (!can_batch) break;
            for (int j = b + 1; j < B; ++j) {
                if (h_slots[j] == slot_id) {
                    can_batch = false;
                    break;
                }
            }
            if (!can_batch) break;
            seg_positions[b] = pos0;
            last_rows[b] = (uint32_t)(end - 1);
        }
    }
    if (!can_batch) {
        for (int b = 0; b < B; ++b) {
            int off = h_offsets[b];
            int len = h_offsets[b + 1] - off;
            if (!temps || temps[b] <= 0.0f) {
                h_out_tokens[b] = forward_and_greedy(h_tokens + off, len, h_tok_pos[off], h_slots[b]);
            } else {
                std::vector<float> logits;
                forward_logits(h_tokens + off, len, h_tok_pos[off], logits, h_slots[b]);
                h_out_tokens[b] = sample_token(
                    logits, temps[b], top_ps ? top_ps[b] : 1.0f, *rngs[b],
                    0.0f, -1, 0.0f, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f);
            }
        }
        return;
    }

    @autoreleasepool {
        impl_->profile_enabled = profile_stages;
        bool any_stoch = false;
        for (int b = 0; b < B; ++b) {
            impl_->slots[h_slots[b]].df2_precommitted_len = 0;
            if (temps && temps[b] > 0.0f) any_stoch = true;
        }
        impl_->ensure_ragged_gather_bufs((uint32_t)B, (uint32_t)cfg.hidden_size);
        impl_->ensure_batch_decode_bufs((uint32_t)B, (uint32_t)cfg.vocab_size, any_stoch);
        memcpy(impl_->b_tokens.contents, h_tokens, sizeof(int32_t) * (size_t)total_T);
        memcpy(impl_->b_gather_idx.contents, last_rows.data(), sizeof(uint32_t) * (size_t)B);

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)total_T, 0u, h_slots[0], false, 0u,
                                     0u, 0u, h_slots, seg_positions.data(), (uint32_t)B, h_offsets);

        Q4GatherRowsParams gp{(uint32_t)B, (uint32_t)cfg.hidden_size};
        [enc setComputePipelineState:impl_->pso_gather_rows_bf16];
        [enc setBuffer:impl_->b_mixed offset:0 atIndex:0];
        [enc setBuffer:impl_->b_gather_idx offset:0 atIndex:1];
        [enc setBuffer:impl_->b_gather_hidden offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake((uint32_t)cfg.hidden_size, (uint32_t)B, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (!any_stoch) {
            impl_->encode_linear(enc, impl_->b_gather_hidden, 0, impl_->lm_head_w,
                                 impl_->b_batch_logits, 0, nil, 0,
                                 (uint32_t)B, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
            Q4ArgmaxBatchSplitParams ap{(uint32_t)B, (uint32_t)cfg.vocab_size, 64u};
            [enc setComputePipelineState:impl_->pso_argmax_batch_stage1];
            [enc setBuffer:impl_->b_batch_logits offset:0 atIndex:0];
            [enc setBuffer:impl_->b_batch_argmax_vals offset:0 atIndex:1];
            [enc setBuffer:impl_->b_batch_argmax_idxs offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(64u, (uint32_t)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:impl_->pso_argmax_batch_stage2];
            [enc setBuffer:impl_->b_batch_argmax_vals offset:0 atIndex:0];
            [enc setBuffer:impl_->b_batch_argmax_idxs offset:0 atIndex:1];
            [enc setBuffer:impl_->b_batch_argmax offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            impl_->commit_and_wait(cb);
            memcpy(h_out_tokens, impl_->b_batch_argmax.contents, sizeof(int32_t) * (size_t)B);
        } else {
            impl_->encode_linear(enc, impl_->b_gather_hidden, 0, impl_->lm_head_w,
                                 nil, 0, impl_->b_batch_logits_f32, 0,
                                 (uint32_t)B, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
            [enc endEncoding];
            impl_->commit_and_wait(cb);
            const float* all_logits = static_cast<const float*>(impl_->b_batch_logits_f32.contents);
            std::vector<float> row_logits((size_t)cfg.vocab_size);
            for (int b = 0; b < B; ++b) {
                const float* row = all_logits + (size_t)b * (size_t)cfg.vocab_size;
                if (!temps || temps[b] <= 0.0f) {
                    int32_t best_id = 0;
                    float best_v = row[0];
                    for (int v = 1; v < cfg.vocab_size; ++v) {
                        if (row[v] > best_v) {
                            best_v = row[v];
                            best_id = v;
                        }
                    }
                    h_out_tokens[b] = best_id;
                } else {
                    memcpy(row_logits.data(), row, sizeof(float) * (size_t)cfg.vocab_size);
                    h_out_tokens[b] = sample_token(
                        row_logits, temps[b], top_ps ? top_ps[b] : 1.0f, *rngs[b],
                        0.0f, -1, 0.0f, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f);
                }
            }
        }
        for (int b = 0; b < B; ++b) {
            int slot_id = h_slots[b];
            int len = h_offsets[b + 1] - h_offsets[b];
            if (slot_id < (int)impl_->slot_prefilled_pos.size()) {
                impl_->slot_prefilled_pos[slot_id] = std::max(impl_->slot_prefilled_pos[slot_id], seg_positions[b] + len);
            }
        }
    }
}

void Qwen4Model::rollback_conv_states(int accepted_len, int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    auto& sl = impl_->slots[slot_id];
    if (accepted_len <= 0 || accepted_len >= sl.last_verify_L) return;
    @autoreleasepool {
        size_t idx = (size_t)(accepted_len - 1);
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (size_t i = 0; i < sl.lin_conv_state.size() && i < sl.verify_conv_snaps.size(); ++i) {
            size_t c_len = sl.lin_conv_state[i].length;
            size_t s_len = sl.lin_ssm_state[i].length;
            [blit copyFromBuffer:sl.verify_conv_snaps[i] sourceOffset:idx * c_len
                        toBuffer:sl.lin_conv_state[i] destinationOffset:0 size:c_len];
            [blit copyFromBuffer:sl.verify_ssm_snaps[i] sourceOffset:idx * s_len
                        toBuffer:sl.lin_ssm_state[i] destinationOffset:0 size:s_len];
        }
        for (size_t i = 0; i < sl.idx_k_tail.size() && i < sl.verify_qsa_tail_snaps.size(); ++i) {
            size_t t_len = sl.idx_k_tail[i].length;
            [blit copyFromBuffer:sl.verify_qsa_tail_snaps[i] sourceOffset:idx * t_len
                        toBuffer:sl.idx_k_tail[i] destinationOffset:0 size:t_len];
        }
        if (sl.verify_ple_conv_snaps != nil) {
            size_t p_len = sl.ple_conv_state.length;
            [blit copyFromBuffer:sl.verify_ple_conv_snaps sourceOffset:idx * p_len
                        toBuffer:sl.ple_conv_state destinationOffset:0 size:p_len];
        }
        int64_t* hist = static_cast<int64_t*>(sl.ple_tok_hist.contents);
        if (accepted_len >= 2) {
            hist[0] = (int64_t)sl.h_verify_tokens[accepted_len - 2];
            hist[1] = (int64_t)sl.h_verify_tokens[accepted_len - 1];
        } else {
            hist[0] = sl.h_ple_hist_pre[1];
            hist[1] = (int64_t)sl.h_verify_tokens[0];
        }
        [blit endEncoding];
        impl_->commit_async(cb);
    }
}

void Qwen4Model::rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B) {
    if (B <= 0) return;
    if (B == 1) {
        rollback_conv_states(h_accepted_lens[0], h_slot_ids[0]);
        return;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        for (int b = 0; b < B; ++b) {
            int slot_id = h_slot_ids[b];
            int accepted_len = h_accepted_lens[b];
            if (slot_id < 0 || slot_id >= max_slots) continue;
            auto& sl = impl_->slots[slot_id];
            if (accepted_len <= 0 || accepted_len >= sl.last_verify_L) continue;
            if (cb == nil) {
                cb = [impl_->queue commandBuffer];
                blit = [cb blitCommandEncoder];
            }
            size_t idx = (size_t)(accepted_len - 1);
            for (size_t i = 0; i < sl.lin_conv_state.size() && i < sl.verify_conv_snaps.size(); ++i) {
                size_t c_len = sl.lin_conv_state[i].length;
                size_t s_len = sl.lin_ssm_state[i].length;
                [blit copyFromBuffer:sl.verify_conv_snaps[i] sourceOffset:idx * c_len
                            toBuffer:sl.lin_conv_state[i] destinationOffset:0 size:c_len];
                [blit copyFromBuffer:sl.verify_ssm_snaps[i] sourceOffset:idx * s_len
                            toBuffer:sl.lin_ssm_state[i] destinationOffset:0 size:s_len];
            }
            for (size_t i = 0; i < sl.idx_k_tail.size() && i < sl.verify_qsa_tail_snaps.size(); ++i) {
                size_t t_len = sl.idx_k_tail[i].length;
                [blit copyFromBuffer:sl.verify_qsa_tail_snaps[i] sourceOffset:idx * t_len
                            toBuffer:sl.idx_k_tail[i] destinationOffset:0 size:t_len];
            }
            if (sl.verify_ple_conv_snaps != nil) {
                size_t p_len = sl.ple_conv_state.length;
                [blit copyFromBuffer:sl.verify_ple_conv_snaps sourceOffset:idx * p_len
                            toBuffer:sl.ple_conv_state destinationOffset:0 size:p_len];
            }
            int64_t* hist = static_cast<int64_t*>(sl.ple_tok_hist.contents);
            if (accepted_len >= 2) {
                hist[0] = (int64_t)sl.h_verify_tokens[accepted_len - 2];
                hist[1] = (int64_t)sl.h_verify_tokens[accepted_len - 1];
            } else {
                hist[0] = sl.h_ple_hist_pre[1];
                hist[1] = (int64_t)sl.h_verify_tokens[0];
            }
        }
        if (blit != nil) {
            [blit endEncoding];
            impl_->commit_async(cb);
        }
    }
}

void Qwen4Model::reset_profile() {
    impl_->ple_nvme_reads = 0;
    impl_->prof_steps = 0;
    impl_->prof_tokens = 0;
    impl_->prof_cold_misses = 0;
    impl_->prof_ple_nvme_ms = 0.0;
    impl_->prof_attn_hc_gpu_ms = 0.0;
    impl_->prof_cold_lru_ms = 0.0;
    impl_->prof_cold_pread_ms = 0.0;
    impl_->prof_moe_shared_gpu_ms = 0.0;
    impl_->prof_lm_head_gpu_ms = 0.0;
    for (int i = 0; i < Impl::kProfNumStages; ++i) impl_->prof_stage_ms[i] = 0.0;
    impl_->prof_pending_cbs.clear();
}

void Qwen4Model::print_profile() {
    if (impl_->nvme_ple_active) {
        fprintf(stderr, "[warpgrid-qwen4-metal] NVMe PLE reads: %llu rows (%.2f MiB)\n",
                (unsigned long long)impl_->ple_nvme_reads,
                (double)(impl_->ple_nvme_reads * 128ull) / (1024.0 * 1024.0));
    }
    if (impl_->cold_moe_active) {
        uint64_t h = impl_->cold_lru.hits();
        uint64_t m = impl_->cold_lru.misses();
        uint64_t tot = h + m;
        double rate = (tot > 0) ? (100.0 * (double)h / (double)tot) : 0.0;
        fprintf(stderr, "[warpgrid-qwen4-metal] Cold-MoE LRU: cap=%d, hits=%llu, misses=%llu (hit_rate=%.1f%%), evictions=%llu\n",
                impl_->cold_pool_slots, (unsigned long long)h, (unsigned long long)m,
                rate, (unsigned long long)impl_->cold_lru.evictions());
    }
    if (impl_->prof_steps > 0) {
        double s = (double)impl_->prof_steps;
        if (!impl_->cold_moe_active) {
            static const char* kNames[Impl::kProfNumStages] = {
                "Embed   ", "PLE     ", "HC      ", "LinProj ", "DeltaNet",
                "FullProj", "FullAttn", "MoE     ", "Shared  ", "LMHead  "
            };
            double tot_ms = 0.0;
            for (int i = 0; i < Impl::kProfNumStages; ++i) tot_ms += impl_->prof_stage_ms[i];
            fprintf(stderr, "[warpgrid-qwen4-metal] Resident GPU stage profile (%llu steps, %llu tok, %.2f ms/step GPU):\n",
                    (unsigned long long)impl_->prof_steps, (unsigned long long)impl_->prof_tokens, tot_ms / s);
            for (int i = 0; i < Impl::kProfNumStages; ++i) {
                fprintf(stderr, "  %s : %7.3f ms/step (%4.1f%%)\n",
                        kNames[i], impl_->prof_stage_ms[i] / s,
                        100.0 * impl_->prof_stage_ms[i] / std::max(1e-6, tot_ms));
            }
            return;
        }
        double tot_ms = impl_->prof_ple_nvme_ms + impl_->prof_attn_hc_gpu_ms +
                        impl_->prof_cold_lru_ms + impl_->prof_cold_pread_ms +
                        impl_->prof_moe_shared_gpu_ms + impl_->prof_lm_head_gpu_ms;
        fprintf(stderr, "[warpgrid-qwen4-metal] Stage profile (%llu steps, %llu tok, %.2f ms/step, misses=%llu):\n"
                        "  ple_nvme   : %6.2f ms/step (%4.1f%%)\n"
                        "  attn+hc+rtr: %6.2f ms/step (%4.1f%%)\n"
                        "  cold_lru   : %6.2f ms/step (%4.1f%%)\n"
                        "  cold_pread : %6.2f ms/step (%4.1f%%)\n"
                        "  moe+shared : %6.2f ms/step (%4.1f%%)\n"
                        "  lm_head    : %6.2f ms/step (%4.1f%%)\n",
                (unsigned long long)impl_->prof_steps, (unsigned long long)impl_->prof_tokens,
                tot_ms / s, (unsigned long long)impl_->prof_cold_misses,
                impl_->prof_ple_nvme_ms / s, 100.0 * impl_->prof_ple_nvme_ms / std::max(1e-6, tot_ms),
                impl_->prof_attn_hc_gpu_ms / s, 100.0 * impl_->prof_attn_hc_gpu_ms / std::max(1e-6, tot_ms),
                impl_->prof_cold_lru_ms / s, 100.0 * impl_->prof_cold_lru_ms / std::max(1e-6, tot_ms),
                impl_->prof_cold_pread_ms / s, 100.0 * impl_->prof_cold_pread_ms / std::max(1e-6, tot_ms),
                impl_->prof_moe_shared_gpu_ms / s, 100.0 * impl_->prof_moe_shared_gpu_ms / std::max(1e-6, tot_ms),
                impl_->prof_lm_head_gpu_ms / s, 100.0 * impl_->prof_lm_head_gpu_ms / std::max(1e-6, tot_ms));
    }
}

void Qwen4Model::reset_loop_stats() { impl_->loop_stats.reset(); }
void Qwen4Model::print_loop_stats() const { impl_->loop_stats.print_summary("warpgrid-qwen4-metal"); }
Qwen4LoopStats Qwen4Model::get_loop_stats() const { return impl_->loop_stats; }
bool Qwen4Model::has_vision() const {
    return impl_->vision_loaded;
}

void Qwen4Model::clear_slot_vision(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)impl_->slots.size()) return;
    auto& sl = impl_->slots[slot_id];
    sl.b_vis_embeds = nil;
    sl.b_vis_pos = nil;
    sl.vis_count = 0;
    sl.b_mrope_pos = nil;
    sl.mrope_prompt_len = 0;
    sl.mrope_delta = 0;
}

void Qwen4Model::prepare_slot_mrope(
    int slot_id,
    const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id)
{
    @autoreleasepool {
        if (slot_id < 0 || slot_id >= (int)impl_->slots.size()) return;
        auto& sl = impl_->slots[slot_id];
        sl.b_mrope_pos = nil;
        sl.mrope_prompt_len = 0;
        sl.mrope_delta = 0;
        if (images.empty()) return;
        auto mrope = build_qwen4_mrope_positions(images, prompt_ids, image_token_id);
        if (mrope.prompt_len > 0) {
            sl.b_mrope_pos = impl_->alloc_buf(mrope.pos_thw.size() * sizeof(int32_t));
            memcpy(sl.b_mrope_pos.contents, mrope.pos_thw.data(), mrope.pos_thw.size() * sizeof(int32_t));
            sl.mrope_prompt_len = mrope.prompt_len;
            sl.mrope_delta = mrope.mrope_delta;
        }
    }
}

void Qwen4Model::prepare_slot_vision(
    int slot_id,
    const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id)
{
    @autoreleasepool {
        if (slot_id < 0 || slot_id >= (int)impl_->slots.size()) {
            throw std::runtime_error("prepare_slot_vision: invalid slot_id");
        }
        clear_slot_vision(slot_id);
        if (images.empty() || !impl_->vision_loaded) return;

        std::vector<int32_t> pos_list;
        for (int32_t p = 0; p < static_cast<int32_t>(prompt_ids.size()); ++p) {
            if (prompt_ids[static_cast<size_t>(p)] == image_token_id) {
                pos_list.push_back(p);
            }
        }
        int total_vis = 0;
        for (const auto& img : images) total_vis += img.num_tokens();
        if (static_cast<int>(pos_list.size()) != total_vis) {
            throw std::runtime_error("prepare_slot_vision: image token count mismatch");
        }
        if (total_vis <= 0) return;

        auto f32_to_bf16 = [](float v) -> uint16_t {
            uint32_t u;
            std::memcpy(&u, &v, 4);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };

        auto& sl = impl_->slots[slot_id];
        uint32_t text_D = (uint32_t)impl_->vis_text_hidden;
        sl.b_vis_embeds = impl_->alloc_buf((size_t)total_vis * text_D * sizeof(uint16_t));
        sl.b_vis_pos = impl_->alloc_buf((size_t)total_vis * sizeof(int32_t));
        memcpy(sl.b_vis_pos.contents, pos_list.data(), (size_t)total_vis * sizeof(int32_t));

        uint32_t D = (uint32_t)impl_->vis_hidden;
        uint32_t I = (uint32_t)impl_->vis_inter;
        uint32_t P = (uint32_t)(impl_->vis_patch * impl_->vis_patch * impl_->vis_in_channels);
        uint32_t H = (uint32_t)impl_->vis_heads;
        uint32_t HD = (uint32_t)impl_->vis_head_dim;
        uint32_t M_D = 4u * D;
        uint32_t offset = 0;

        for (const auto& img : images) {
            uint32_t m_gh = (uint32_t)img.grid_h;
            uint32_t m_gw = (uint32_t)img.grid_w;
            uint32_t gh = m_gh * (uint32_t)impl_->vis_merge;
            uint32_t gw = m_gw * (uint32_t)impl_->vis_merge;
            uint32_t N = gh * gw;
            uint32_t M = m_gh * m_gw;

            id<MTLBuffer> b_patches = impl_->alloc_buf((size_t)N * P * sizeof(uint16_t));
            uint16_t* p_dst = static_cast<uint16_t*>(b_patches.contents);
            for (size_t k = 0; k < (size_t)N * P; ++k) {
                p_dst[k] = f32_to_bf16(img.patches_f32[k]);
            }

            id<MTLBuffer> b_patch_proj = impl_->alloc_buf((size_t)N * D * sizeof(uint16_t));
            id<MTLBuffer> b_x = impl_->alloc_buf((size_t)N * D * sizeof(uint16_t));
            id<MTLBuffer> b_norm = impl_->alloc_buf((size_t)N * D * sizeof(uint16_t));
            id<MTLBuffer> b_q = impl_->alloc_buf((size_t)N * D * sizeof(uint16_t));
            id<MTLBuffer> b_k = impl_->alloc_buf((size_t)N * D * sizeof(uint16_t));
            id<MTLBuffer> b_v = impl_->alloc_buf((size_t)N * D * sizeof(uint16_t));
            id<MTLBuffer> b_attn = impl_->alloc_buf((size_t)N * D * sizeof(uint16_t));
            id<MTLBuffer> b_proj = impl_->alloc_buf((size_t)N * D * sizeof(uint16_t));
            id<MTLBuffer> b_mlp = impl_->alloc_buf((size_t)N * I * sizeof(uint16_t));
            id<MTLBuffer> b_merged = impl_->alloc_buf((size_t)M * M_D * sizeof(uint16_t));
            id<MTLBuffer> b_proj_h = impl_->alloc_buf((size_t)M * M_D * sizeof(uint16_t));

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            impl_->encode_linear_bf16(enc, b_patches, 0, impl_->vis_patch_emb_w, 0,
                                      b_patch_proj, 0, nil, 0, N, D, P, false);

            Q4VisEmbedPosParams ep{gh, gw, (uint32_t)impl_->vis_posemb_grid, D};
            [enc setComputePipelineState:impl_->pso_vis_embed_pos];
            [enc setBuffer:b_patch_proj offset:0 atIndex:0];
            [enc setBuffer:impl_->vis_patch_emb_b offset:0 atIndex:1];
            [enc setBuffer:impl_->vis_pos_emb offset:0 atIndex:2];
            [enc setBuffer:b_x offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Q4VisLnParams lnp{N, D, impl_->vis_ln_eps};
            Q4VisRopeParams rp{N, H, HD, gw, impl_->vis_rope_theta};
            Q4VisBiasParams bp_d{N, D, 1u};
            Q4VisBiasParams bp_i{N, I, 1u};
            Q4VisAttnParams ap{N, H, HD};
            size_t qkv_w_stride = (size_t)D * (size_t)D * sizeof(uint16_t);
            size_t qkv_b_stride = (size_t)D * sizeof(uint16_t);

            for (int l = 0; l < impl_->vis_layers; ++l) {
                const auto& lw = impl_->vis_layer_weights[static_cast<size_t>(l)];

                [enc setComputePipelineState:impl_->pso_vis_layernorm];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:lw.norm1_w offset:0 atIndex:1];
                [enc setBuffer:lw.norm1_b offset:0 atIndex:2];
                [enc setBuffer:b_norm offset:0 atIndex:3];
                [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl_->encode_linear_bf16(enc, b_norm, 0, lw.qkv_w, 0, b_q, 0, nil, 0, N, D, D, false);
                impl_->encode_linear_bf16(enc, b_norm, 0, lw.qkv_w, qkv_w_stride, b_k, 0, nil, 0, N, D, D, false);
                impl_->encode_linear_bf16(enc, b_norm, 0, lw.qkv_w, 2u * qkv_w_stride, b_v, 0, nil, 0, N, D, D, false);

                [enc setComputePipelineState:impl_->pso_vis_add_bias_rope];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:lw.qkv_b offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(H * (HD / 2u), N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:impl_->pso_vis_add_bias_rope];
                [enc setBuffer:b_k offset:0 atIndex:0];
                [enc setBuffer:lw.qkv_b offset:qkv_b_stride atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(H * (HD / 2u), N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:impl_->pso_vis_add_bias];
                [enc setBuffer:b_v offset:0 atIndex:0];
                [enc setBuffer:lw.qkv_b offset:2u * qkv_b_stride atIndex:1];
                [enc setBytes:&bp_d length:sizeof(bp_d) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:impl_->pso_vis_bidir_attn];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2];
                [enc setBuffer:b_attn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                impl_->encode_linear_bf16(enc, b_attn, 0, lw.proj_w, 0, b_proj, 0, nil, 0, N, D, D, false);

                [enc setComputePipelineState:impl_->pso_vis_bias_residual];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:b_proj offset:0 atIndex:1];
                [enc setBuffer:lw.proj_b offset:0 atIndex:2];
                [enc setBytes:&bp_d length:sizeof(bp_d) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:impl_->pso_vis_layernorm];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:lw.norm2_w offset:0 atIndex:1];
                [enc setBuffer:lw.norm2_b offset:0 atIndex:2];
                [enc setBuffer:b_norm offset:0 atIndex:3];
                [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl_->encode_linear_bf16(enc, b_norm, 0, lw.fc1_w, 0, b_mlp, 0, nil, 0, N, I, D, false);

                [enc setComputePipelineState:impl_->pso_vis_bias_gelu_tanh];
                [enc setBuffer:b_mlp offset:0 atIndex:0];
                [enc setBuffer:lw.fc1_b offset:0 atIndex:1];
                [enc setBytes:&bp_i length:sizeof(bp_i) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(I, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl_->encode_linear_bf16(enc, b_mlp, 0, lw.fc2_w, 0, b_proj, 0, nil, 0, N, D, I, false);

                [enc setComputePipelineState:impl_->pso_vis_bias_residual];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:b_proj offset:0 atIndex:1];
                [enc setBuffer:lw.fc2_b offset:0 atIndex:2];
                [enc setBytes:&bp_d length:sizeof(bp_d) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:impl_->pso_vis_layernorm];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:impl_->vis_merger_norm_w offset:0 atIndex:1];
            [enc setBuffer:impl_->vis_merger_norm_b offset:0 atIndex:2];
            [enc setBuffer:b_norm offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Q4VisMergeParams mp{m_gh, m_gw, D};
            [enc setComputePipelineState:impl_->pso_vis_spatial_merge];
            [enc setBuffer:b_norm offset:0 atIndex:0];
            [enc setBuffer:b_merged offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(M_D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear_bf16(enc, b_merged, 0, impl_->vis_merger_fc1_w, 0, b_proj_h, 0, nil, 0, M, M_D, M_D, false);

            Q4VisBiasParams bp_md{M, M_D, 1u};
            [enc setComputePipelineState:impl_->pso_vis_bias_gelu];
            [enc setBuffer:b_proj_h offset:0 atIndex:0];
            [enc setBuffer:impl_->vis_merger_fc1_b offset:0 atIndex:1];
            [enc setBytes:&bp_md length:sizeof(bp_md) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(M_D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            size_t out_off = (size_t)offset * (size_t)text_D * sizeof(uint16_t);
            impl_->encode_linear_bf16(enc, b_proj_h, 0, impl_->vis_merger_fc2_w, 0,
                                      sl.b_vis_embeds, out_off, nil, 0, M, text_D, M_D, false);

            Q4VisBiasParams bp_out{M, text_D, 1u};
            [enc setComputePipelineState:impl_->pso_vis_add_bias];
            [enc setBuffer:sl.b_vis_embeds offset:out_off atIndex:0];
            [enc setBuffer:impl_->vis_merger_fc2_b offset:0 atIndex:1];
            [enc setBytes:&bp_out length:sizeof(bp_out) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(text_D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            impl_->commit_and_wait(cb);
            offset += M;
        }
        sl.vis_count = total_vis;
        auto mrope = build_qwen4_mrope_positions(images, prompt_ids, image_token_id);
        if (mrope.prompt_len > 0) {
            sl.b_mrope_pos = impl_->alloc_buf(mrope.pos_thw.size() * sizeof(int32_t));
            memcpy(sl.b_mrope_pos.contents, mrope.pos_thw.data(), mrope.pos_thw.size() * sizeof(int32_t));
            sl.mrope_prompt_len = mrope.prompt_len;
            sl.mrope_delta = mrope.mrope_delta;
        }
    }
}

void Qwen4Model::set_expert_pool(ExpertPoolClient* pool, int deadline_ms) {
    impl_->expert_pool = pool;
    impl_->expert_pool_deadline_ms = (deadline_ms > 0) ? deadline_ms : kExpertPoolDefaultDeadlineMs;
}

std::string Qwen4Model::expert_pool_quant_format() const {
    if (!impl_ || impl_->layers.empty()) return "nvfp4";
    bool any_fp8 = false;
    bool any_q3 = false;
    bool any_q2 = false;
    for (const auto& lw : impl_->layers) {
        if (lw.moe_is_fp8) any_fp8 = true;
        if (lw.moe_is_q3) any_q3 = true;
        if (lw.moe_is_q2) any_q2 = true;
    }
    if (any_fp8) return "fp8";
    if (any_q3 && any_q2) return "q3_q2";
    if (any_q3) return "q3";
    if (any_q2) return "q2";
    return "nvfp4";
}

bool Qwen4Model::eval_routed_experts(
    int layer_idx, int T, int K,
    const uint16_t* act_bf16, const int32_t* ids, const float* weights,
    uint16_t* out_bf16) {
    if (!impl_ || !act_bf16 || !ids || !weights || !out_bf16) return false;
    if (layer_idx < 0 || layer_idx >= static_cast<int>(impl_->layers.size())) return false;
    if (T <= 0 || T > max_batch_tokens || K <= 0 || K != cfg.num_experts_per_tok) return false;
    const auto& lw = impl_->layers[static_cast<size_t>(layer_idx)];
    if (lw.moe_cold || lw.w_gate == nil || lw.w_up == nil || lw.w_down == nil) return false;
    std::lock_guard<std::mutex> lk(impl_->expert_pool_eval_mu);
    const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
    const uint32_t inter = static_cast<uint32_t>(cfg.moe_intermediate_size);
    const uint32_t E = static_cast<uint32_t>(cfg.num_experts);
    const uint32_t Tu = static_cast<uint32_t>(T);
    const uint32_t Ku = static_cast<uint32_t>(K);
    std::memcpy(impl_->b_mixed.contents, act_bf16, static_cast<size_t>(T) * D * sizeof(uint16_t));
    std::memcpy(impl_->b_topk_ids.contents, ids, static_cast<size_t>(T) * Ku * sizeof(int32_t));
    std::memcpy(impl_->b_topk_weights.contents, weights, static_cast<size_t>(T) * Ku * sizeof(float));
    const bool moe_is_q = lw.moe_is_q2 || lw.moe_is_q3;
    const bool moe_is_fp8 = lw.moe_is_fp8;
    id<MTLComputePipelineState> pso_moe_gu = moe_is_fp8 ? impl_->pso_moe_fp8_gate_up : (lw.moe_is_q3 ? impl_->pso_moe_q3_gate_up : (lw.moe_is_q2 ? impl_->pso_moe_q2_gate_up : impl_->pso_moe_nvfp4_gate_up_2row));
    id<MTLComputePipelineState> pso_moe_dn = moe_is_fp8 ? impl_->pso_moe_fp8_down : (lw.moe_is_q3 ? impl_->pso_moe_q3_down : (lw.moe_is_q2 ? impl_->pso_moe_q2_down : impl_->pso_moe_nvfp4_down_2row));
    const uint32_t moe_gu_tiles = (moe_is_q || moe_is_fp8) ? ((inter + 3u) / 4u) : ((inter + 7u) / 8u);
    const uint32_t moe_dn_tiles = (moe_is_q || moe_is_fp8) ? ((D + 3u) / 4u) : ((D + 7u) / 8u);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Q4MoeNvfp4Params p{D, inter, Ku, E};
        [enc setComputePipelineState:pso_moe_gu];
        [enc setBuffer:impl_->b_mixed offset:0 atIndex:0];
        [enc setBuffer:impl_->b_topk_ids offset:0 atIndex:1];
        [enc setBuffer:lw.w_gate offset:0 atIndex:2];
        [enc setBuffer:lw.w_gate_sc offset:0 atIndex:3];
        [enc setBuffer:lw.w_gate_gs offset:0 atIndex:4];
        [enc setBuffer:lw.w_up offset:0 atIndex:5];
        [enc setBuffer:lw.w_up_sc offset:0 atIndex:6];
        [enc setBuffer:lw.w_up_gs offset:0 atIndex:7];
        [enc setBuffer:impl_->b_moe_act offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(Tu * Ku, moe_gu_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_moe_dn];
        [enc setBuffer:impl_->b_moe_act offset:0 atIndex:0];
        [enc setBuffer:impl_->b_topk_ids offset:0 atIndex:1];
        [enc setBuffer:impl_->b_topk_weights offset:0 atIndex:2];
        [enc setBuffer:lw.w_down offset:0 atIndex:3];
        [enc setBuffer:lw.w_down_sc offset:0 atIndex:4];
        [enc setBuffer:lw.w_down_gs offset:0 atIndex:5];
        [enc setBuffer:impl_->b_sub_out offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Tu, moe_dn_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        impl_->commit_and_wait(cb);
    }
    std::memcpy(out_bf16, impl_->b_sub_out.contents, static_cast<size_t>(T) * D * sizeof(uint16_t));
    return true;
}

} // namespace ink
