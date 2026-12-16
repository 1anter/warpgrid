#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "models/inkling/metal/model.hpp"
#include "metal/metal_smallbox.hpp"
#include "telemetry.hpp"
#include "prefix_cache.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ink {

namespace {

struct RmsParams { uint32_t T; uint32_t D; float eps; };
struct SplitQrgsParams { uint32_t T; uint32_t q_dim; uint32_t r_dim; uint32_t n_heads; };
struct SplitKvParams { uint32_t T; uint32_t kv_dim; };
struct AttnResParams {
    uint32_t num_stack; uint32_t stack_stride; uint32_t has_addend;
    uint32_t has_norm_w; uint32_t T; uint32_t D; float eps;
};
struct CtrlParams { uint32_t T; uint32_t D; uint32_t rank; float eps; };
struct PairRmsCtrlDownParams { uint32_t T; uint32_t D; uint32_t rank; float eps; };
struct SconvStaticParams { uint32_t T; uint32_t C; uint32_t has_snap; };
struct SconvStaticBatchedT1Params { uint32_t n_seq; uint32_t C; uint32_t slots[64]; };
struct SconvDynamicParams { uint32_t T; uint32_t num_kv_heads; uint32_t head_dim; uint32_t has_snap; };
struct SconvKvAttnPrepParams {
    uint32_t start_pos; uint32_t T; uint32_t cache_cap;
    uint32_t n_kv_heads; uint32_t head_dim; uint32_t has_snap;
    float qk_clip; float eps;
};
struct AttnPrepQRParams {
    uint32_t start_pos; uint32_t T; uint32_t is_local; uint32_t n_heads;
    uint32_t head_dim; uint32_t d_rel; float qk_clip; float rel_clip;
    float log_n_floor; float log_alpha;
};
struct AttnPrepKVParams {
    uint32_t start_pos; uint32_t T; uint32_t cache_cap; uint32_t is_local;
    uint32_t n_kv_heads; uint32_t head_dim; float qk_clip; float eps;
};
struct RelMatmulParams { uint32_t M; uint32_t d_rel; uint32_t rel_extent; };
struct AttnParams {
    uint32_t start_pos; uint32_t T; uint32_t cache_cap; uint32_t is_local;
    uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads;
    uint32_t head_dim; uint32_t rel_extent;
};
struct QTransposeParams { uint32_t T; uint32_t n_heads; uint32_t head_dim; };
struct AttnSplitKParams {
    uint32_t start_pos; uint32_t T; uint32_t cache_cap; uint32_t is_local;
    uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads;
    uint32_t head_dim; uint32_t rel_extent; uint32_t num_splits;
};
struct AttnPrepKVInt4SealParams {
    uint32_t start_pos; uint32_t first_sb_tok; uint32_t num_sb;
    uint32_t n_kv_heads; uint32_t head_dim; float qk_clip; float eps;
};
struct AttnBatchSplitKParams {
    uint32_t T; uint32_t cache_cap; uint32_t is_local; uint32_t window_size;
    uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; uint32_t rel_extent;
    uint32_t num_splits; uint32_t n_seq; uint32_t max_blocks_per_seq; uint32_t _pad;
    uint32_t slots[64];
    uint32_t positions[64];
};
struct RouterParams { uint32_t T; uint32_t D; uint32_t E; uint32_t K; float route_scale; };
struct RouterPruneParams { uint32_t T; uint32_t D; uint32_t E; uint32_t K; float route_scale; uint32_t prune_k; uint32_t prune_limit; };
struct MoeParams { uint32_t T; uint32_t D; uint32_t inter; uint32_t K; float gate_cap; float up_cap; };
struct MoeGroupParams { uint32_t total_tk; uint32_t E; };
struct MoeGroupIndirectParams { uint32_t total_tk; uint32_t E; uint32_t w13_x; uint32_t w2_x; };
struct MoeGroupPartParams { uint32_t total_tk; uint32_t E; uint32_t n_parts; };
struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; };
struct QuantParams { uint32_t N; uint32_t K; };
struct ArgmaxParams { uint32_t vocab_size; float softcap; };
struct BatchArgParams { uint32_t M; uint32_t vocab_size; };
struct DflareMixParams { uint32_t aux_stride; uint32_t T; uint32_t D; float eps; };
struct QkRopeParams { uint32_t start_pos; uint32_t T; uint32_t n_heads; uint32_t head_dim; float rope_theta; float eps; };
struct DraftWriteKvParams { uint32_t start_pos; uint32_t T; uint32_t cap; uint32_t is_local; uint32_t kv_dim; };
struct DraftAttnParams {
    uint32_t anchor_pos; uint32_t B; uint32_t cap; uint32_t is_local;
    uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim;
};
struct MarkovInParams { uint32_t rank; uint32_t D; };
struct MarkovArgParams { uint32_t V; uint32_t has_map; };
struct GatherParams { uint32_t M; uint32_t D; };
struct FoldParams { uint32_t V; uint32_t D; uint32_t rank; };
struct Df2ConcatParams { uint32_t T; uint32_t D; uint32_t stack_stride; };
struct Df2ConvParams { uint32_t T; uint32_t D; uint32_t group_size; uint32_t half_idx; };
struct Df2TopKParams { uint32_t M; uint32_t V; };
struct Df2TopKSplitParams { uint32_t M; uint32_t V; uint32_t num_splits; };
struct VisionEmbedPosParams { uint32_t gh; uint32_t gw; uint32_t pg; uint32_t D; };
struct VisionLnParams { uint32_t S; uint32_t D; float eps; };
struct VisionRopeParams { uint32_t S; uint32_t n_heads; uint32_t head_dim; uint32_t gw; float theta; };
struct VisionBiasParams { uint32_t S; uint32_t D; uint32_t has_bias; };
struct VisionAttnParams { uint32_t S; uint32_t n_heads; uint32_t head_dim; };
struct VisionMergeParams { uint32_t gh; uint32_t gw; uint32_t D; };
struct VisionScatterParams { uint32_t n_img_toks; int32_t start_pos; uint32_t T; uint32_t D; };
struct RelMatmulT1Params { uint32_t M; uint32_t d_rel; uint32_t active_extent; uint32_t out_stride; };
struct SconvAddStackParams { uint32_t C; uint32_t add_prev; };
struct Fp8SoftcapParams { uint32_t N; uint32_t K; float softcap; };
struct AttnFusedT1Params {
    uint32_t start_pos; uint32_t cache_cap; uint32_t is_local; uint32_t window_size;
    uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; uint32_t d_rel; uint32_t rel_extent;
    float qk_clip; float rel_clip; float log_n_floor; float log_alpha;
};
struct MoeW2SconvParams { uint32_t D; uint32_t inter; uint32_t K; uint32_t add_prev; };

struct MetalVisionLayerWeights {
    id<MTLBuffer> ln1_w = nil, ln1_b = nil;
    id<MTLBuffer> ln2_w = nil, ln2_b = nil;
    id<MTLBuffer> ls1_g = nil, ls2_g = nil;
    id<MTLBuffer> q_w = nil, q_b = nil;
    id<MTLBuffer> k_w = nil, k_b = nil;
    id<MTLBuffer> v_w = nil, v_b = nil;
    id<MTLBuffer> o_w = nil, o_b = nil;
    id<MTLBuffer> fc1_w = nil, fc1_b = nil;
    id<MTLBuffer> fc2_w = nil, fc2_b = nil;
};

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

struct MetalDraftLayerWeights {
    bool is_local = true;
    id<MTLBuffer> dflare_norm = nil;
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_attn_ln = nil;
    id<MTLBuffer> k_proj_ctx = nil;
    id<MTLBuffer> v_proj_ctx = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;
    id<MTLBuffer> k_norm_ctx = nil;
    id<MTLBuffer> q_fp8 = nil, q_sc = nil;
    id<MTLBuffer> k_fp8 = nil, k_sc = nil;
    id<MTLBuffer> v_fp8 = nil, v_sc = nil;
    id<MTLBuffer> o_fp8 = nil, o_sc = nil;
    id<MTLBuffer> gate_fp8 = nil, gate_sc = nil;
    id<MTLBuffer> up_fp8 = nil, up_sc = nil;
    id<MTLBuffer> down_fp8 = nil, down_sc = nil;
};

struct MetalDFlash2LayerWeights {
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_ln = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;
    id<MTLBuffer> attn_conv_base = nil;
    id<MTLBuffer> attn_conv_proj = nil;
    id<MTLBuffer> mlp_conv_base = nil;
    id<MTLBuffer> mlp_conv_proj = nil;
    id<MTLBuffer> k_proj_bf16 = nil;
    id<MTLBuffer> v_proj_bf16 = nil;
    id<MTLBuffer> q_fp8 = nil, q_sc = nil;
    id<MTLBuffer> k_fp8 = nil, k_sc = nil;
    id<MTLBuffer> v_fp8 = nil, v_sc = nil;
    id<MTLBuffer> o_fp8 = nil, o_sc = nil;
    id<MTLBuffer> g_fp8 = nil, g_sc = nil;
    id<MTLBuffer> u_fp8 = nil, u_sc = nil;
    id<MTLBuffer> d_fp8 = nil, d_sc = nil;
};

struct MetalLayerWeights {
    bool is_local = true;
    bool is_loop_core = false;
    bool is_mxfp8 = false;
    bool is_q2 = false;
    bool is_q3 = false;

    id<MTLBuffer> attn_norm = nil;
    id<MTLBuffer> mlp_norm = nil;
    id<MTLBuffer> w_qrgs = nil;
    id<MTLBuffer> w_kv = nil;
    id<MTLBuffer> wo = nil;
    id<MTLBuffer> w_qrgs_fp8 = nil;
    id<MTLBuffer> w_qrgs_sc = nil;
    id<MTLBuffer> w_kv_fp8 = nil;
    id<MTLBuffer> w_kv_sc = nil;
    id<MTLBuffer> wo_fp8 = nil;
    id<MTLBuffer> wo_sc = nil;

    id<MTLBuffer> q_clip_scale = nil;
    id<MTLBuffer> rel_clip_scale = nil;
    id<MTLBuffer> rel_proj = nil;
    id<MTLBuffer> rel_proj_t = nil;

    id<MTLBuffer> k_sconv_w = nil;
    id<MTLBuffer> k_sconv_proj = nil;
    id<MTLBuffer> v_sconv_w = nil;
    id<MTLBuffer> v_sconv_proj = nil;
    id<MTLBuffer> attn_sconv_w = nil;
    id<MTLBuffer> mlp_sconv_w = nil;

    id<MTLBuffer> ctrl_down[4] = {nil, nil, nil, nil};
    id<MTLBuffer> ctrl_gain[4] = {nil, nil, nil, nil};
    id<MTLBuffer> ctrl_forget[4] = {nil, nil, nil, nil};

    id<MTLBuffer> gate_weight = nil;
    id<MTLBuffer> gate_bias = nil;

    bool is_cold_moe = false;
    std::string moe_prefix;

    id<MTLBuffer> w13_weight = nil;
    id<MTLBuffer> w13_hi = nil;
    id<MTLBuffer> w13_scale = nil;
    id<MTLBuffer> w13_min = nil;
    id<MTLBuffer> w13_amax = nil;
    id<MTLBuffer> w13_denom = nil;
    id<MTLBuffer> w2_weight = nil;
    id<MTLBuffer> w2_hi = nil;
    id<MTLBuffer> w2_scale = nil;
    id<MTLBuffer> w2_min = nil;
    id<MTLBuffer> w2_amax = nil;
    id<MTLBuffer> w2_denom = nil;
};

struct MetalVisitCache {
    bool is_local = true;
    int cap = 0;
    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
    id<MTLBuffer> k_cache_fp8 = nil;
    id<MTLBuffer> v_cache_fp8 = nil;
    id<MTLBuffer> k_scale_fp8 = nil;
    id<MTLBuffer> v_scale_fp8 = nil;
    id<MTLBuffer> k_cache_int4 = nil;
    id<MTLBuffer> v_cache_int4 = nil;
    id<MTLBuffer> k_scale_int4 = nil;
    id<MTLBuffer> v_scale_int4 = nil;
    id<MTLBuffer> k_mu_int4 = nil;
    id<MTLBuffer> v_mu_int4 = nil;
    id<MTLBuffer> k_mu_scale = nil;
    id<MTLBuffer> v_mu_scale = nil;
    id<MTLBuffer> k_conv_state = nil;
    id<MTLBuffer> v_conv_state = nil;
    id<MTLBuffer> attn_conv_state = nil;
    id<MTLBuffer> mlp_conv_state = nil;
    id<MTLBuffer> k_conv_snap = nil;
    id<MTLBuffer> v_conv_snap = nil;
    id<MTLBuffer> attn_conv_snap = nil;
    id<MTLBuffer> mlp_conv_snap = nil;
    id<MTLBuffer> local_k_prefill_snap = nil;
    id<MTLBuffer> local_v_prefill_snap = nil;
    id<MTLBuffer> k_conv_prefill_snap = nil;
    id<MTLBuffer> v_conv_prefill_snap = nil;
    id<MTLBuffer> attn_conv_prefill_snap = nil;
    id<MTLBuffer> mlp_conv_prefill_snap = nil;
};

}

struct Inkling2Model::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    id<MTLComputePipelineState> pso_embed_norm = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_add_bf16 = nil;
    id<MTLComputePipelineState> pso_copy_bf16 = nil;
    id<MTLComputePipelineState> pso_split_qrgs = nil;
    id<MTLComputePipelineState> pso_split_qrgs_vec4 = nil;
    id<MTLComputePipelineState> pso_split_kv = nil;
    id<MTLComputePipelineState> pso_split_kv_vec4 = nil;
    id<MTLComputePipelineState> pso_attn_res = nil;
    id<MTLComputePipelineState> pso_attn_res_nq3 = nil;
    id<MTLComputePipelineState> pso_pair_rms_norm = nil;
    id<MTLComputePipelineState> pso_pair_rms_ctrl_down_t1 = nil;
    id<MTLComputePipelineState> pso_fused_ctrl = nil;
    id<MTLComputePipelineState> pso_ctrl_gf_small_t = nil;
    id<MTLComputePipelineState> pso_ctrl_gf_prefill = nil;
    id<MTLComputePipelineState> pso_ctrl_gf_prefill64 = nil;
    id<MTLComputePipelineState> pso_fp32_rmsnorm = nil;
    id<MTLComputePipelineState> pso_sconv_static = nil;
    id<MTLComputePipelineState> pso_sconv_static_batched_t1 = nil;
    id<MTLComputePipelineState> pso_sconv_static_prefill = nil;
    id<MTLComputePipelineState> pso_sconv_static_prefill_vec4 = nil;
    id<MTLComputePipelineState> pso_sconv_dynamic = nil;
    id<MTLComputePipelineState> pso_sconv_dynamic_prefill = nil;
    id<MTLComputePipelineState> pso_sconv_dynamic_prefill_vec4 = nil;
    id<MTLComputePipelineState> pso_sconv_update_state = nil;
    id<MTLComputePipelineState> pso_sconv_static_kv_attn_prep = nil;
    id<MTLComputePipelineState> pso_attn_prep_qr = nil;
    id<MTLComputePipelineState> pso_attn_prep_qr_transpose_half = nil;
    id<MTLComputePipelineState> pso_attn_prep_kv = nil;
    id<MTLComputePipelineState> pso_attn_prep_kv_fp8 = nil;
    id<MTLComputePipelineState> pso_rel_matmul = nil;
    id<MTLComputePipelineState> pso_rel_matmul_tiled = nil;
    id<MTLComputePipelineState> pso_rel_matmul_tiled128 = nil;
    id<MTLComputePipelineState> pso_q_transpose_half = nil;
    id<MTLComputePipelineState> pso_attention = nil;
    id<MTLComputePipelineState> pso_attention_local_prefill = nil;
    id<MTLComputePipelineState> pso_attention_local_prefill32 = nil;
    id<MTLComputePipelineState> pso_attention_local_prefill64 = nil;
    id<MTLComputePipelineState> pso_attention_local_prefill64_bk64 = nil;
    id<MTLComputePipelineState> pso_attention_fp8 = nil;
    id<MTLComputePipelineState> pso_attention_fp8_splitk = nil;
    id<MTLComputePipelineState> pso_attention_fp8_verify_shared_splitk = nil;
    id<MTLComputePipelineState> pso_attention_local_verify_shared_splitk = nil;
    id<MTLComputePipelineState> pso_attention_fp8_reduce_batched = nil;
    id<MTLComputePipelineState> pso_attention_fp8_verify_mpp_splitk = nil;
    id<MTLComputePipelineState> pso_attention_local_verify_mpp_splitk = nil;
    id<MTLComputePipelineState> pso_fp8_gemm_mpp64 = nil;
    id<MTLComputePipelineState> pso_attn_prep_kv_int4_seal16 = nil;
    id<MTLComputePipelineState> pso_attn_prep_kv_int4_tok = nil;
    id<MTLComputePipelineState> pso_attention_int4_bms_prefill = nil;
    id<MTLComputePipelineState> pso_attention_int4_bms_prefill4 = nil;
    id<MTLComputePipelineState> pso_attention_int4_bms_prefill64_bk64 = nil;
    id<MTLComputePipelineState> pso_attention_int4_bms_verify_shared_splitk = nil;
    id<MTLComputePipelineState> pso_attention_int4_bms_verify_mpp_splitk = nil;
    bool kv_int4 = false;
    id<MTLComputePipelineState> pso_attention_fp8_reduce = nil;
    id<MTLComputePipelineState> pso_attention_fp8_prefill4 = nil;
    id<MTLComputePipelineState> pso_attention_fp8_prefill32 = nil;
    id<MTLComputePipelineState> pso_attention_fp8_prefill64 = nil;
    id<MTLComputePipelineState> pso_attention_fp8_prefill64_bk64 = nil;
    id<MTLComputePipelineState> pso_router_logits = nil;
    id<MTLComputePipelineState> pso_router_logits_mpp = nil;
    id<MTLComputePipelineState> pso_router_topk = nil;
    id<MTLComputePipelineState> pso_router_topk_prune = nil;
    id<MTLComputePipelineState> pso_moe_group = nil;
    id<MTLComputePipelineState> pso_moe_group_hist = nil;
    id<MTLComputePipelineState> pso_moe_group_scan = nil;
    id<MTLComputePipelineState> pso_moe_group_scatter = nil;
    id<MTLComputePipelineState> pso_moe_group_active = nil;
    id<MTLComputePipelineState> pso_moe_group_active_indirect = nil;
    id<MTLComputePipelineState> pso_moe_build_tiles64 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w13 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w2 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w13_grp = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w2_grp = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w13_t64 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w2_t64 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w13_dedup = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w2_dedup = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w13_dedup_act = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w2_dedup_act = nil;
    id<MTLComputePipelineState> pso_moe_reduce_k = nil;
    id<MTLComputePipelineState> pso_moe_reduce_k_vec4 = nil;
    id<MTLComputePipelineState> pso_moe_reduce_k_masked = nil;
    uint32_t cur_prune_k = 0u;
    uint32_t cur_prune_limit = 0u;
    bool cold_prefill_context = false;
    id<MTLComputePipelineState> pso_moe_mxfp8_w13 = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w2 = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w13_grp = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w2_grp = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w13_t64 = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w2_t64 = nil;
    id<MTLComputePipelineState> pso_moe_gather_half = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w13_t64k128 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w2_t64k128 = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w13_t64k128 = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w2_t64k128 = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w13_dedup = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w2_dedup = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w13_dedup_act = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w2_dedup_act = nil;
    id<MTLComputePipelineState> pso_moe_q2_w13 = nil;
    id<MTLComputePipelineState> pso_moe_q2_w2 = nil;
    id<MTLComputePipelineState> pso_moe_q2_w13_dedup = nil;
    id<MTLComputePipelineState> pso_moe_q2_w2_dedup = nil;
    id<MTLComputePipelineState> pso_moe_q3_w13 = nil;
    id<MTLComputePipelineState> pso_moe_q3_w2 = nil;
    id<MTLComputePipelineState> pso_moe_q3_w13_dedup = nil;
    id<MTLComputePipelineState> pso_moe_q3_w2_dedup = nil;
    id<MTLComputePipelineState> pso_moe_q3_w13_grouped = nil;
    id<MTLComputePipelineState> pso_moe_q3_w2_grouped = nil;
    id<MTLComputePipelineState> pso_bf16_gemv = nil;
    id<MTLComputePipelineState> pso_bf16_gemv_1sg = nil;
    id<MTLComputePipelineState> pso_bf16_small_gemm = nil;
    id<MTLComputePipelineState> pso_quant_fp8 = nil;
    id<MTLComputePipelineState> pso_fp8_gemv = nil;
    id<MTLComputePipelineState> pso_fp8_small_gemm = nil;
    id<MTLComputePipelineState> pso_fp8_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled64 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled128x64 = nil;
    id<MTLComputePipelineState> pso_softcap_argmax = nil;
    id<MTLComputePipelineState> pso_batched_argmax = nil;
    id<MTLComputePipelineState> pso_sampled_verify_extract = nil;
    id<MTLComputePipelineState> pso_dflare_mix = nil;
    id<MTLComputePipelineState> pso_qk_rope = nil;
    id<MTLComputePipelineState> pso_draft_write_kv = nil;
    id<MTLComputePipelineState> pso_draft_attn = nil;
    id<MTLComputePipelineState> pso_add_rmsnorm = nil;
    id<MTLComputePipelineState> pso_silu_mul = nil;
    id<MTLComputePipelineState> pso_embed_draft = nil;
    id<MTLComputePipelineState> pso_assemble_markov = nil;
    id<MTLComputePipelineState> pso_markov_gate = nil;
    id<MTLComputePipelineState> pso_markov_argmax = nil;
    id<MTLComputePipelineState> pso_gather_bf16 = nil;
    id<MTLComputePipelineState> pso_fold_unembed = nil;
    id<MTLComputePipelineState> pso_zero_bf16 = nil;
    id<MTLComputePipelineState> pso_df2_concat = nil;
    id<MTLComputePipelineState> pso_df2_conv = nil;
    id<MTLComputePipelineState> pso_df2_attn = nil;
    id<MTLComputePipelineState> pso_df2_topk16 = nil;
    id<MTLComputePipelineState> pso_df2_topk16_split = nil;
    id<MTLComputePipelineState> pso_df2_topk16_merge = nil;
    id<MTLComputePipelineState> pso_vision_embed_pos = nil;
    id<MTLComputePipelineState> pso_vision_layernorm = nil;
    id<MTLComputePipelineState> pso_vision_add_bias_rope = nil;
    id<MTLComputePipelineState> pso_vision_add_bias = nil;
    id<MTLComputePipelineState> pso_vision_bidir_attn = nil;
    id<MTLComputePipelineState> pso_vision_bias_ls_residual = nil;
    id<MTLComputePipelineState> pso_vision_bias_gelu = nil;
    id<MTLComputePipelineState> pso_vision_spatial_merge = nil;
    id<MTLComputePipelineState> pso_vision_scatter_embeds = nil;
    id<MTLComputePipelineState> pso_rel_matmul_t1 = nil;
    id<MTLComputePipelineState> pso_attention_t1 = nil;
    id<MTLComputePipelineState> pso_attention_fp8_t1 = nil;
    id<MTLComputePipelineState> pso_sconv_static_add_stack = nil;
    id<MTLComputePipelineState> pso_fp8_gemv_softcap_argmax_stage1 = nil;
    id<MTLComputePipelineState> pso_argmax_stage2 = nil;
    id<MTLComputePipelineState> pso_attention_t1_fused = nil;
    id<MTLComputePipelineState> pso_attention_fp8_t1_fused = nil;
    id<MTLComputePipelineState> pso_fp8_gemv_sconv_t1 = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_w2_sconv_stack_t1 = nil;
    id<MTLComputePipelineState> pso_moe_mxfp8_w2_sconv_stack_t1 = nil;

    bool vision_loaded = false;
    int vis_hidden = 1024;
    int vis_layers = 23;
    int vis_heads = 16;
    int vis_head_dim = 64;
    int vis_inter = 4096;
    int vis_patch = 20;
    int vis_merge = 2;
    int vis_proj_hidden = 4096;
    int vis_text_hidden = 2304;
    int vis_posemb_grid = 32;
    float vis_ln_eps = 1e-5f;
    float vis_rope_theta = 10000.0f;
    id<MTLBuffer> vis_patch_emb_w = nil;
    id<MTLBuffer> vis_pos_emb = nil;
    id<MTLBuffer> vis_cls_emb = nil;
    id<MTLBuffer> vis_cls_pos_emb = nil;
    id<MTLBuffer> vis_ln_pre_w = nil;
    id<MTLBuffer> vis_ln_pre_b = nil;
    std::vector<MetalVisionLayerWeights> vis_layer_weights;
    id<MTLBuffer> vis_proj_in_w = nil;
    id<MTLBuffer> vis_proj_out_w = nil;
    id<MTLBuffer> b_slot_vis_embeds[kMaxSlotsCap] = {};
    id<MTLBuffer> b_slot_vis_pos[kMaxSlotsCap] = {};
    int slot_vis_count[kMaxSlotsCap] = {};

    id<MTLBuffer> embed_w = nil;
    id<MTLBuffer> embed_norm_w = nil;
    id<MTLBuffer> final_norm_w = nil;
    id<MTLBuffer> unembed_w = nil;
    id<MTLBuffer> unembed_fp8 = nil;
    id<MTLBuffer> unembed_sc = nil;

    std::vector<id<MTLBuffer>> attn_queries;
    std::vector<id<MTLBuffer>> mlp_queries;
    id<MTLBuffer> output_query = nil;
    id<MTLBuffer> message_queries = nil;

    std::vector<MetalLayerWeights> layers;
    std::vector<std::pair<int, int>> visits;
    std::vector<MetalVisitCache> caches;
    int max_blocks_per_seq = 0;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    id<MTLBuffer> b_block_tables = nil;

    id<MTLBuffer> b_dummy = nil;
    id<MTLBuffer> b_tokens = nil;
    id<MTLBuffer> b_stack = nil;
    id<MTLBuffer> b_prelude_part = nil;
    id<MTLBuffer> b_bank = nil;
    id<MTLBuffer> b_prelude_dest = nil;
    id<MTLBuffer> b_messages = nil;
    id<MTLBuffer> b_fp32_mix = nil;
    id<MTLBuffer> b_attn_in = nil;
    id<MTLBuffer> b_mlp_in = nil;
    id<MTLBuffer> b_pair = nil;
    id<MTLBuffer> b_ctrl_h = nil;
    id<MTLBuffer> b_ctrl_tmp = nil;
    id<MTLBuffer> b_qrgs = nil;
    id<MTLBuffer> b_kv_out = nil;
    id<MTLBuffer> b_Q = nil;
    id<MTLBuffer> b_K = nil;
    id<MTLBuffer> b_V = nil;
    id<MTLBuffer> b_K_conv = nil;
    id<MTLBuffer> b_V_conv = nil;
    id<MTLBuffer> b_dyn_w = nil;
    id<MTLBuffer> b_R = nil;
    id<MTLBuffer> b_rel_logits = nil;
    id<MTLBuffer> b_gate = nil;
    id<MTLBuffer> b_sinks = nil;
    id<MTLBuffer> b_attn_raw = nil;
    id<MTLBuffer> b_attn_split_ml = nil;
    id<MTLBuffer> b_attn_split_acc = nil;
    id<MTLBuffer> b_attn_proj = nil;
    id<MTLBuffer> b_attn_out = nil;
    id<MTLBuffer> b_mlp_raw = nil;
    id<MTLBuffer> b_mlp_out = nil;
    id<MTLBuffer> b_topk_ids = nil;
    id<MTLBuffer> b_topk_weights = nil;
    id<MTLBuffer> b_router_logits = nil;
    id<MTLBuffer> b_moe_act = nil;
    id<MTLBuffer> b_moe_offsets = nil;
    id<MTLBuffer> b_moe_sorted_tk = nil;
    id<MTLBuffer> b_moe_tiles = nil;
    id<MTLBuffer> b_moe_tile_count = nil;
    id<MTLBuffer> b_moe_indirect_w13 = nil;
    id<MTLBuffer> b_moe_indirect_w2 = nil;
    id<MTLBuffer> b_moe_part_counts = nil;
    id<MTLBuffer> b_moe_w2_out = nil;
    id<MTLBuffer> b_logits = nil;
    id<MTLBuffer> b_out_token = nil;
    id<MTLBuffer> b_argmax_part_vals = nil;
    id<MTLBuffer> b_argmax_part_ids = nil;
    id<MTLBuffer> b_sampled_summaries = nil;
    id<MTLBuffer> b_sampled_cands = nil;
    id<MTLBuffer> b_dry_entries = nil;
    id<MTLBuffer> b_dry_offsets = nil;
    id<MTLBuffer> b_aux_states = nil;
    id<MTLBuffer> b_last_aux = nil;

    bool ds_loaded = false;
    int dspark_slots = 0;
    int ds_num_layers = 3;
    int ds_hidden = 2304;
    int ds_heads = 24;
    int ds_kv_heads = 8;
    int ds_head_dim = 128;
    int ds_inter = 9216;
    int ds_block = 8;
    int ds_rank = 256;
    int ds_window = 1024;
    float ds_eps = 1e-6f;
    float ds_rope_theta = 1000000.0f;
    int ds_vocab_size = 200058;
    int ds_kv_cap[3] = {0, 0, 0};

    id<MTLBuffer> ds_fuse_alpha = nil;
    id<MTLBuffer> ds_mask_embed = nil;
    id<MTLBuffer> ds_final_norm = nil;
    std::vector<MetalDraftLayerWeights> ds_layers;
    id<MTLBuffer> ds_markov_dflare_norm = nil;
    id<MTLBuffer> ds_markov_w1 = nil;
    id<MTLBuffer> ds_rnn_proj_w = nil;
    id<MTLBuffer> ds_rnn_proj_b = nil;
    id<MTLBuffer> ds_pruned_unembed_fp8 = nil;
    id<MTLBuffer> ds_pruned_unembed_sc = nil;
    id<MTLBuffer> ds_draft_to_target = nil;
    id<MTLBuffer> ds_fold_w_fp8 = nil;
    id<MTLBuffer> ds_fold_w_sc = nil;
    id<MTLBuffer> ds_fold_b = nil;
    id<MTLBuffer> ds_k_cache[3] = {nil, nil, nil};
    id<MTLBuffer> ds_v_cache[3] = {nil, nil, nil};
    id<MTLBuffer> ds_ctx_mix = nil;
    id<MTLBuffer> ds_ctx_k = nil;
    id<MTLBuffer> ds_ctx_v = nil;
    id<MTLBuffer> ds_x = nil;
    id<MTLBuffer> ds_res = nil;
    id<MTLBuffer> ds_q = nil;
    id<MTLBuffer> ds_k = nil;
    id<MTLBuffer> ds_v = nil;
    id<MTLBuffer> ds_attn_out = nil;
    id<MTLBuffer> ds_proj_out = nil;
    id<MTLBuffer> ds_mlp_g = nil;
    id<MTLBuffer> ds_mlp_u = nil;
    id<MTLBuffer> ds_f_rnn = nil;
    id<MTLBuffer> ds_base_logits = nil;
    id<MTLBuffer> ds_rnn_in = nil;
    id<MTLBuffer> ds_rnn_raw = nil;
    id<MTLBuffer> ds_rnn_state = nil;
    id<MTLBuffer> ds_rnn_latent = nil;
    id<MTLBuffer> ds_markov_bias = nil;
    id<MTLBuffer> ds_draft_tok = nil;
    id<MTLBuffer> ds_anchor_tok = nil;

    bool df2_loaded = false;
    int df2_num_layers = 5;
    int df2_hidden = 2304;
    int df2_inter = 6912;
    int df2_heads = 32;
    int df2_kv_heads = 8;
    int df2_head_dim = 128;
    int df2_window = 2048;
    int df2_block = 8;
    int df2_mask_id = 200056;
    int df2_group_size = 16;
    int df2_sel_rank = 256;
    std::vector<float> df2_sel_pv;
    int df2_vocab_unpadded = 200058;
    int df2_hot_vocab_size = 0;
    std::vector<int32_t> df2_hot_map;
    id<MTLBuffer> df2_hot_unembed_fp8 = nil;
    id<MTLBuffer> df2_hot_unembed_sc = nil;
    float df2_rope_theta = 10000.0f;
    float df2_eps = 1e-6f;
    int df2_kv_cap = 2072;
    id<MTLBuffer> df2_fc = nil;
    id<MTLBuffer> df2_hidden_norm = nil;
    id<MTLBuffer> df2_final_norm = nil;
    id<MTLBuffer> df2_sel_hproj = nil;
    id<MTLBuffer> df2_sel_pred_cb = nil;
    id<MTLBuffer> df2_sel_succ_cb = nil;
    std::vector<MetalDFlash2LayerWeights> df2_layers;
    std::vector<id<MTLBuffer>> df2_k_cache;
    std::vector<id<MTLBuffer>> df2_v_cache;
    std::vector<id<MTLBuffer>> df2_k_snap;
    std::vector<id<MTLBuffer>> df2_v_snap;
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
    id<MTLBuffer> df2_top_v = nil;
    id<MTLBuffer> df2_top_i = nil;
    id<MTLBuffer> df2_part_v = nil;
    id<MTLBuffer> df2_part_i = nil;

    double gpu_ws_gib = 0.0;
    uint32_t gpu_max_tg = 256;
    bool gpu_is_apple9 = false;
    bool gpu_low_mem = false;
    const SafetensorsFile* st_ptr = nullptr;
    MetalColdExpertLru cold_lru;
    mutable std::atomic<uint64_t> cold_nvme_bytes_read{0};
    std::string cold_freq_profile_path;
    uint64_t cold_freq_fingerprint = 0;
    int cold_num_experts = 0;
    uint64_t cold_freq_last_saved_ops = 0;
    std::chrono::steady_clock::time_point cold_freq_last_save_time = std::chrono::steady_clock::now();
    std::shared_ptr<std::atomic<bool>> cold_freq_save_inflight = std::make_shared<std::atomic<bool>>(false);
    dispatch_queue_t cold_freq_save_queue = dispatch_queue_create("com.warpgrid.inkling.freq_save", DISPATCH_QUEUE_SERIAL);
    void checkpoint_freq_profile() const {
        if (cold_pool_slots <= 0 || cold_freq_profile_path.empty()) return;
        if ((cold_lru.hits() + cold_lru.misses()) == 0u) return;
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
        if (cold_pool_slots <= 0 || cold_freq_profile_path.empty()) return;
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
    }
    int cold_pool_slots = 0;
    int cold_quant_kind = 0;
    size_t pe_w13_weight = 0;
    size_t pe_w13_hi = 0;
    size_t pe_w13_scale = 0;
    size_t pe_w13_min = 0;
    size_t pe_w13_amax = 0;
    size_t pe_w2_weight = 0;
    size_t pe_w2_hi = 0;
    size_t pe_w2_scale = 0;
    size_t pe_w2_min = 0;
    size_t pe_w2_amax = 0;
    id<MTLBuffer> cold_w13_weight = nil;
    id<MTLBuffer> cold_w13_hi = nil;
    id<MTLBuffer> cold_w13_scale = nil;
    id<MTLBuffer> cold_w13_min = nil;
    id<MTLBuffer> cold_w13_amax = nil;
    id<MTLBuffer> cold_w2_weight = nil;
    id<MTLBuffer> cold_w2_hi = nil;
    id<MTLBuffer> cold_w2_scale = nil;
    id<MTLBuffer> cold_w2_min = nil;
    id<MTLBuffer> cold_w2_amax = nil;
    id<MTLBuffer> b_cold_topk_ids = nil;
    id<MTLBuffer> b_cold_offsets = nil;
    id<MTLBuffer> b_cold_sorted_tk = nil;
    dispatch_queue_t cold_io_queue = nil;
    double prof_attn_res_ctrl_ms = 0.0;
    double prof_dense_proj_ms = 0.0;
    double prof_attn_sconv_ms = 0.0;
    double prof_router_ms = 0.0;
    double prof_moe_nvfp4_ms = 0.0;
    double prof_moe_mxfp8_ms = 0.0;
    double prof_lm_head_ms = 0.0;
    int prof_steps = 0;
    bool capture_imatrix = false;
    std::vector<double> imatrix_sq;
    std::vector<double> imatrix_w2_sq;
    std::vector<int64_t> imatrix_w2_cnt;
    int64_t imatrix_tokens = 0;

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t sz = std::max<size_t>(16, bytes);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!b) {
            throw std::runtime_error("Metal newBufferWithLength failed (" + std::to_string(sz) + " bytes)");
        }
        return b;
    }

    id<MTLBuffer> load_tensor(const SafetensorsFile& st, const std::string& name) {
        const auto& info = st.info(name);
        id<MTLBuffer> b = alloc_shared(info.nbytes);
        st.read_into(name, b.contents, info.nbytes);
        return b;
    }

    id<MTLComputePipelineState> make_pso(const char* name) {
        id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        NSError* err = nil;
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            throw std::runtime_error(std::string("PSO error for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return p;
    }

    id<MTLComputePipelineState> make_pso_optional(const char* name) {
        id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) return nil;
        NSError* err = nil;
        return [device newComputePipelineStateWithFunction:fn error:&err];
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
    }

    void load_cold_expert_into_slot(const MetalLayerWeights& lw, int expert_id, int slot_id) const {
        auto read_exp = [&](const std::string& suffix, id<MTLBuffer> dst_buf, size_t pe_bytes) {
            if (!dst_buf || pe_bytes == 0) return;
            uint8_t* dst = static_cast<uint8_t*>(dst_buf.contents) + static_cast<size_t>(slot_id) * pe_bytes;
            st_ptr->pread_slice(lw.moe_prefix + suffix, static_cast<size_t>(expert_id) * pe_bytes, dst, pe_bytes);
            cold_nvme_bytes_read.fetch_add(static_cast<uint64_t>(pe_bytes), std::memory_order_relaxed);
        };
        if (lw.is_q3) {
            read_exp("w13_q3_lo", cold_w13_weight, pe_w13_weight);
            read_exp("w13_q3_hi", cold_w13_hi, pe_w13_hi);
            read_exp("w13_q3_scale", cold_w13_scale, pe_w13_scale);
            read_exp("w13_q3_min", cold_w13_min, pe_w13_min);
            read_exp("w2_q3_lo", cold_w2_weight, pe_w2_weight);
            read_exp("w2_q3_hi", cold_w2_hi, pe_w2_hi);
            read_exp("w2_q3_scale", cold_w2_scale, pe_w2_scale);
            read_exp("w2_q3_min", cold_w2_min, pe_w2_min);
        } else if (lw.is_q2) {
            read_exp("w13_q2_weight", cold_w13_weight, pe_w13_weight);
            read_exp("w13_q2_scale", cold_w13_scale, pe_w13_scale);
            read_exp("w13_q2_min", cold_w13_min, pe_w13_min);
            read_exp("w2_q2_weight", cold_w2_weight, pe_w2_weight);
            read_exp("w2_q2_scale", cold_w2_scale, pe_w2_scale);
            read_exp("w2_q2_min", cold_w2_min, pe_w2_min);
        } else if (lw.is_mxfp8) {
            read_exp("w13_weight", cold_w13_weight, pe_w13_weight);
            read_exp("w13_weight_scale", cold_w13_scale, pe_w13_scale);
            read_exp("w2_weight", cold_w2_weight, pe_w2_weight);
            read_exp("w2_weight_scale", cold_w2_scale, pe_w2_scale);
        } else {
            read_exp("w13_weight", cold_w13_weight, pe_w13_weight);
            read_exp("w13_weight_scale", cold_w13_scale, pe_w13_scale);
            read_exp("w13_weight_amax", cold_w13_amax, pe_w13_amax);
            read_exp("w2_weight", cold_w2_weight, pe_w2_weight);
            read_exp("w2_weight_scale", cold_w2_scale, pe_w2_scale);
            read_exp("w2_weight_amax", cold_w2_amax, pe_w2_amax);
        }
    }

    void load_cold_layer_into_slots(const MetalLayerWeights& lw, int slot_base, int num_experts) const {
        const size_t E_sz = static_cast<size_t>(num_experts);
        auto read_layer = [&](const std::string& suffix, id<MTLBuffer> dst_buf, size_t pe_bytes) {
            if (!dst_buf || pe_bytes == 0) return;
            uint8_t* dst = static_cast<uint8_t*>(dst_buf.contents) + static_cast<size_t>(slot_base) * pe_bytes;
            st_ptr->pread_nocache_slice(lw.moe_prefix + suffix, 0, dst, E_sz * pe_bytes);
            cold_nvme_bytes_read.fetch_add(static_cast<uint64_t>(E_sz * pe_bytes), std::memory_order_relaxed);
        };
        if (lw.is_q3) {
            read_layer("w13_q3_lo", cold_w13_weight, pe_w13_weight);
            read_layer("w13_q3_hi", cold_w13_hi, pe_w13_hi);
            read_layer("w13_q3_scale", cold_w13_scale, pe_w13_scale);
            read_layer("w13_q3_min", cold_w13_min, pe_w13_min);
            read_layer("w2_q3_lo", cold_w2_weight, pe_w2_weight);
            read_layer("w2_q3_hi", cold_w2_hi, pe_w2_hi);
            read_layer("w2_q3_scale", cold_w2_scale, pe_w2_scale);
            read_layer("w2_q3_min", cold_w2_min, pe_w2_min);
        } else if (lw.is_q2) {
            read_layer("w13_q2_weight", cold_w13_weight, pe_w13_weight);
            read_layer("w13_q2_scale", cold_w13_scale, pe_w13_scale);
            read_layer("w13_q2_min", cold_w13_min, pe_w13_min);
            read_layer("w2_q2_weight", cold_w2_weight, pe_w2_weight);
            read_layer("w2_q2_scale", cold_w2_scale, pe_w2_scale);
            read_layer("w2_q2_min", cold_w2_min, pe_w2_min);
        } else if (lw.is_mxfp8) {
            read_layer("w13_weight", cold_w13_weight, pe_w13_weight);
            read_layer("w13_weight_scale", cold_w13_scale, pe_w13_scale);
            read_layer("w2_weight", cold_w2_weight, pe_w2_weight);
            read_layer("w2_weight_scale", cold_w2_scale, pe_w2_scale);
        } else {
            read_layer("w13_weight", cold_w13_weight, pe_w13_weight);
            read_layer("w13_weight_scale", cold_w13_scale, pe_w13_scale);
            read_layer("w13_weight_amax", cold_w13_amax, pe_w13_amax);
            read_layer("w2_weight", cold_w2_weight, pe_w2_weight);
            read_layer("w2_weight_scale", cold_w2_scale, pe_w2_scale);
            read_layer("w2_weight_amax", cold_w2_amax, pe_w2_amax);
        }
    }

    void encode_moe_reduce(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> w2_out, id<MTLBuffer> out,
                           uint32_t D, const MoeParams& mp) const {
        if (cur_prune_k > 0u && cur_prune_limit > 0u && pso_moe_reduce_k_masked) {
            [enc setComputePipelineState:pso_moe_reduce_k_masked];
            [enc setBuffer:w2_out offset:0 atIndex:0];
            [enc setBuffer:b_topk_ids offset:0 atIndex:1];
            [enc setBuffer:out offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(D, mp.T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if ((D & 3u) == 0u) {
            [enc setComputePipelineState:pso_moe_reduce_k_vec4];
            [enc setBuffer:w2_out offset:0 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D / 4u, mp.T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        } else {
            [enc setComputePipelineState:pso_moe_reduce_k];
            [enc setBuffer:w2_out offset:0 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, mp.T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_cold_moe_streamed(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights& lw,
                                  const InklingConfig& cfg, int slot_base, uint32_t D, const MoeParams& mp) const
    {
        const size_t sb = static_cast<size_t>(slot_base);
        const uint32_t E = static_cast<uint32_t>(cfg.n_routed_experts);
        MoeGroupParams gp{mp.T * mp.K, E};
        [enc setComputePipelineState:pso_moe_group];
        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (lw.is_q3) {
            if (mp.T >= 32u && (D & 63u) == 0u && (mp.inter & 63u) == 0u &&
                pso_moe_q3_w13_grouped && pso_moe_q3_w2_grouped) {
                [enc setComputePipelineState:pso_moe_q3_w13_grouped];
                [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                [enc setBuffer:cold_w13_weight offset:sb * pe_w13_weight atIndex:4];
                [enc setBuffer:cold_w13_hi offset:sb * pe_w13_hi atIndex:5];
                [enc setBuffer:cold_w13_scale offset:sb * pe_w13_scale atIndex:6];
                [enc setBuffer:cold_w13_min offset:sb * pe_w13_min atIndex:7];
                [enc setBuffer:b_moe_act offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 31u) / 32u, E, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_q3_w2_grouped];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                [enc setBuffer:cold_w2_weight offset:sb * pe_w2_weight atIndex:3];
                [enc setBuffer:cold_w2_hi offset:sb * pe_w2_hi atIndex:4];
                [enc setBuffer:cold_w2_scale offset:sb * pe_w2_scale atIndex:5];
                [enc setBuffer:cold_w2_min offset:sb * pe_w2_min atIndex:6];
                [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, E, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_moe_q3_w13_dedup];
                [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                [enc setBuffer:cold_w13_weight offset:sb * pe_w13_weight atIndex:4];
                [enc setBuffer:cold_w13_hi offset:sb * pe_w13_hi atIndex:5];
                [enc setBuffer:cold_w13_scale offset:sb * pe_w13_scale atIndex:6];
                [enc setBuffer:cold_w13_min offset:sb * pe_w13_min atIndex:7];
                [enc setBuffer:b_moe_act offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, E, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_q3_w2_dedup];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                [enc setBuffer:cold_w2_weight offset:sb * pe_w2_weight atIndex:3];
                [enc setBuffer:cold_w2_hi offset:sb * pe_w2_hi atIndex:4];
                [enc setBuffer:cold_w2_scale offset:sb * pe_w2_scale atIndex:5];
                [enc setBuffer:cold_w2_min offset:sb * pe_w2_min atIndex:6];
                [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, E, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (lw.is_q2) {
            [enc setComputePipelineState:pso_moe_q2_w13_dedup];
            [enc setBuffer:b_mlp_in offset:0 atIndex:0];
            [enc setBuffer:b_topk_weights offset:0 atIndex:1];
            [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
            [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
            [enc setBuffer:cold_w13_weight offset:sb * pe_w13_weight atIndex:4];
            [enc setBuffer:cold_w13_scale offset:sb * pe_w13_scale atIndex:5];
            [enc setBuffer:cold_w13_min offset:sb * pe_w13_min atIndex:6];
            [enc setBuffer:b_moe_act offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_moe_q2_w2_dedup];
            [enc setBuffer:b_moe_act offset:0 atIndex:0];
            [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
            [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
            [enc setBuffer:cold_w2_weight offset:sb * pe_w2_weight atIndex:3];
            [enc setBuffer:cold_w2_scale offset:sb * pe_w2_scale atIndex:4];
            [enc setBuffer:cold_w2_min offset:sb * pe_w2_min atIndex:5];
            [enc setBuffer:b_moe_w2_out offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (lw.is_mxfp8) {
            [enc setComputePipelineState:pso_moe_mxfp8_w13_dedup];
            [enc setBuffer:b_mlp_in offset:0 atIndex:0];
            [enc setBuffer:b_topk_weights offset:0 atIndex:1];
            [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
            [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
            [enc setBuffer:cold_w13_weight offset:sb * pe_w13_weight atIndex:4];
            [enc setBuffer:cold_w13_scale offset:sb * pe_w13_scale atIndex:5];
            [enc setBuffer:b_moe_act offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_moe_mxfp8_w2_dedup];
            [enc setBuffer:b_moe_act offset:0 atIndex:0];
            [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
            [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
            [enc setBuffer:cold_w2_weight offset:sb * pe_w2_weight atIndex:3];
            [enc setBuffer:cold_w2_scale offset:sb * pe_w2_scale atIndex:4];
            [enc setBuffer:b_moe_w2_out offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_moe_nvfp4_w13_dedup];
            [enc setBuffer:b_mlp_in offset:0 atIndex:0];
            [enc setBuffer:b_topk_weights offset:0 atIndex:1];
            [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
            [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
            [enc setBuffer:cold_w13_weight offset:sb * pe_w13_weight atIndex:4];
            [enc setBuffer:cold_w13_scale offset:sb * pe_w13_scale atIndex:5];
            [enc setBuffer:cold_w13_amax offset:sb * pe_w13_amax atIndex:6];
            [enc setBuffer:lw.w13_denom offset:0 atIndex:7];
            [enc setBuffer:b_moe_act offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_moe_nvfp4_w2_dedup];
            [enc setBuffer:b_moe_act offset:0 atIndex:0];
            [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
            [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
            [enc setBuffer:cold_w2_weight offset:sb * pe_w2_weight atIndex:3];
            [enc setBuffer:cold_w2_scale offset:sb * pe_w2_scale atIndex:4];
            [enc setBuffer:cold_w2_amax offset:sb * pe_w2_amax atIndex:5];
            [enc setBuffer:lw.w2_denom offset:0 atIndex:6];
            [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        encode_moe_reduce(enc, b_moe_w2_out, b_mlp_raw, D, mp);
    }

    template <typename SyncFn>
    void dispatch_cold_moe(id<MTLCommandBuffer> __strong & cb, id<MTLComputeCommandEncoder> __strong & enc,
                           bool concurrent_t1, int layer_idx, const MetalLayerWeights& lw,
                           const InklingConfig& cfg, int T, uint32_t D, const MoeParams& mp,
                           SyncFn& sync_b, bool is_decode_like)
    {
        [enc endEncoding];
        commit_and_wait(cb);

        const int K = cfg.num_experts_per_tok;
        const int E = cfg.n_routed_experts;
        const int total_tk = T * K;
        const int32_t* h_topk = static_cast<const int32_t*>(b_topk_ids.contents);

        std::vector<int32_t> unique_experts;
        unique_experts.reserve(static_cast<size_t>(std::min(total_tk, E)));
        std::vector<uint8_t> seen(static_cast<size_t>(E), 0);
        for (int tk = 0; tk < total_tk; ++tk) {
            int32_t e = h_topk[tk];
            if (e >= 0 && e < E && !seen[static_cast<size_t>(e)]) {
                seen[static_cast<size_t>(e)] = 1;
                unique_experts.push_back(e);
            }
        }

        const int wave_cap = std::max(1, cold_pool_slots);
        std::vector<int> wave_slots;
        std::vector<std::pair<int, int>> misses;
        std::vector<int> exp_to_slot(static_cast<size_t>(E), -1);

        auto reopen_encoder = [&]() {
            cb = [queue commandBuffer];
            enc = concurrent_t1
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
        };

        if (!is_decode_like && cold_lru.is_cold_start()) {
            cold_lru.record_cold_prefill_hits(layer_idx, h_topk, total_tk);
        } else if (is_decode_like) {
            if (cold_lru.has_pending_prefill_warmup()) {
                auto seeded = cold_lru.apply_cold_prefill_warmup(std::min(cold_pool_slots, 32));
                for (const auto& sp : seeded) {
                    if (sp.first.layer < layers.size() && layers[sp.first.layer].is_cold_moe &&
                        static_cast<int>(sp.first.expert) < E) {
                        load_cold_expert_into_slot(layers[sp.first.layer], static_cast<int>(sp.first.expert), sp.second);
                    }
                }
            }
            cold_lru.on_decode_step();
            maybe_checkpoint_freq_profile();
        }

        for (size_t w_off = 0; w_off < unique_experts.size(); w_off += static_cast<size_t>(wave_cap)) {
            int w_cnt = static_cast<int>(std::min<size_t>(static_cast<size_t>(wave_cap), unique_experts.size() - w_off));
            cold_lru.prepare_batch(layer_idx, unique_experts.data() + w_off, w_cnt, wave_slots, misses, is_decode_like);

            if (misses.size() == 1) {
                load_cold_expert_into_slot(lw, misses[0].first, misses[0].second);
            } else if (misses.size() > 1) {
                const auto* miss_ptr = misses.data();
                dispatch_apply(misses.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
                    load_cold_expert_into_slot(lw, miss_ptr[idx].first, miss_ptr[idx].second);
                });
            }

            std::fill(exp_to_slot.begin(), exp_to_slot.end(), -1);
            int max_slot = 0;
            for (int i = 0; i < w_cnt; ++i) {
                int s = wave_slots[static_cast<size_t>(i)];
                exp_to_slot[static_cast<size_t>(unique_experts[w_off + static_cast<size_t>(i)])] = s;
                if (s > max_slot) max_slot = s;
            }

            reopen_encoder();
            if (T == 1) {
                int32_t* dst_topk = static_cast<int32_t*>(b_cold_topk_ids.contents);
                for (int tk = 0; tk < total_tk; ++tk) {
                    dst_topk[tk] = exp_to_slot[static_cast<size_t>(h_topk[tk])];
                }
                if (lw.is_q3) {
                    [enc setComputePipelineState:pso_moe_q3_w13];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_cold_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:cold_w13_weight offset:0 atIndex:3];
                    [enc setBuffer:cold_w13_hi offset:0 atIndex:4];
                    [enc setBuffer:cold_w13_scale offset:0 atIndex:5];
                    [enc setBuffer:cold_w13_min offset:0 atIndex:6];
                    [enc setBuffer:b_moe_act offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, mp.T * mp.K, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();

                    [enc setComputePipelineState:pso_moe_q3_w2];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_cold_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:cold_w2_weight offset:0 atIndex:2];
                    [enc setBuffer:cold_w2_hi offset:0 atIndex:3];
                    [enc setBuffer:cold_w2_scale offset:0 atIndex:4];
                    [enc setBuffer:cold_w2_min offset:0 atIndex:5];
                    [enc setBuffer:b_mlp_raw offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, mp.T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();
                } else if (lw.is_q2) {
                    [enc setComputePipelineState:pso_moe_q2_w13];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_cold_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:cold_w13_weight offset:0 atIndex:3];
                    [enc setBuffer:cold_w13_scale offset:0 atIndex:4];
                    [enc setBuffer:cold_w13_min offset:0 atIndex:5];
                    [enc setBuffer:b_moe_act offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, mp.T * mp.K, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();

                    [enc setComputePipelineState:pso_moe_q2_w2];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_cold_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:cold_w2_weight offset:0 atIndex:2];
                    [enc setBuffer:cold_w2_scale offset:0 atIndex:3];
                    [enc setBuffer:cold_w2_min offset:0 atIndex:4];
                    [enc setBuffer:b_mlp_raw offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, mp.T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();
                } else if (lw.is_mxfp8) {
                    [enc setComputePipelineState:pso_moe_mxfp8_w13];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_cold_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:cold_w13_weight offset:0 atIndex:3];
                    [enc setBuffer:cold_w13_scale offset:0 atIndex:4];
                    [enc setBuffer:b_moe_act offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, mp.T * mp.K, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();

                    [enc setComputePipelineState:pso_moe_mxfp8_w2];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_cold_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:cold_w2_weight offset:0 atIndex:2];
                    [enc setBuffer:cold_w2_scale offset:0 atIndex:3];
                    [enc setBuffer:b_mlp_raw offset:0 atIndex:4];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, mp.T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();
                } else {
                    [enc setComputePipelineState:pso_moe_nvfp4_w13];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_cold_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:cold_w13_weight offset:0 atIndex:3];
                    [enc setBuffer:cold_w13_scale offset:0 atIndex:4];
                    [enc setBuffer:cold_w13_amax offset:0 atIndex:5];
                    [enc setBuffer:lw.w13_denom offset:0 atIndex:6];
                    [enc setBuffer:b_moe_act offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, mp.T * mp.K, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();

                    [enc setComputePipelineState:pso_moe_nvfp4_w2];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_cold_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:cold_w2_weight offset:0 atIndex:2];
                    [enc setBuffer:cold_w2_scale offset:0 atIndex:3];
                    [enc setBuffer:cold_w2_amax offset:0 atIndex:4];
                    [enc setBuffer:lw.w2_denom offset:0 atIndex:5];
                    [enc setBuffer:b_mlp_raw offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, mp.T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();
                }
                break;
            }

            const uint32_t n_slots_grid = static_cast<uint32_t>(max_slot + 1);
            uint32_t* h_offs = static_cast<uint32_t*>(b_cold_offsets.contents);
            uint32_t* h_sorted = static_cast<uint32_t*>(b_cold_sorted_tk.contents);
            std::vector<uint32_t> counts(n_slots_grid, 0u);
            for (int tk = 0; tk < total_tk; ++tk) {
                int s = exp_to_slot[static_cast<size_t>(h_topk[tk])];
                if (s >= 0) counts[static_cast<size_t>(s)] += 1u;
            }
            uint32_t acc = 0u;
            for (uint32_t s = 0u; s < n_slots_grid; ++s) {
                h_offs[s] = acc;
                acc += counts[s];
                counts[s] = h_offs[s];
            }
            h_offs[n_slots_grid] = acc;
            for (int tk = 0; tk < total_tk; ++tk) {
                int s = exp_to_slot[static_cast<size_t>(h_topk[tk])];
                if (s >= 0) {
                    h_sorted[counts[static_cast<size_t>(s)]++] = static_cast<uint32_t>(tk);
                }
            }

            if (lw.is_q3) {
                [enc setComputePipelineState:pso_moe_q3_w13_dedup];
                [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:b_cold_offsets offset:0 atIndex:2];
                [enc setBuffer:b_cold_sorted_tk offset:0 atIndex:3];
                [enc setBuffer:cold_w13_weight offset:0 atIndex:4];
                [enc setBuffer:cold_w13_hi offset:0 atIndex:5];
                [enc setBuffer:cold_w13_scale offset:0 atIndex:6];
                [enc setBuffer:cold_w13_min offset:0 atIndex:7];
                [enc setBuffer:b_moe_act offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, n_slots_grid, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_q3_w2_dedup];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_cold_offsets offset:0 atIndex:1];
                [enc setBuffer:b_cold_sorted_tk offset:0 atIndex:2];
                [enc setBuffer:cold_w2_weight offset:0 atIndex:3];
                [enc setBuffer:cold_w2_hi offset:0 atIndex:4];
                [enc setBuffer:cold_w2_scale offset:0 atIndex:5];
                [enc setBuffer:cold_w2_min offset:0 atIndex:6];
                [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, n_slots_grid, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (lw.is_q2) {
                [enc setComputePipelineState:pso_moe_q2_w13_dedup];
                [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:b_cold_offsets offset:0 atIndex:2];
                [enc setBuffer:b_cold_sorted_tk offset:0 atIndex:3];
                [enc setBuffer:cold_w13_weight offset:0 atIndex:4];
                [enc setBuffer:cold_w13_scale offset:0 atIndex:5];
                [enc setBuffer:cold_w13_min offset:0 atIndex:6];
                [enc setBuffer:b_moe_act offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, n_slots_grid, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_q2_w2_dedup];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_cold_offsets offset:0 atIndex:1];
                [enc setBuffer:b_cold_sorted_tk offset:0 atIndex:2];
                [enc setBuffer:cold_w2_weight offset:0 atIndex:3];
                [enc setBuffer:cold_w2_scale offset:0 atIndex:4];
                [enc setBuffer:cold_w2_min offset:0 atIndex:5];
                [enc setBuffer:b_moe_w2_out offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, n_slots_grid, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (lw.is_mxfp8) {
                [enc setComputePipelineState:pso_moe_mxfp8_w13_dedup];
                [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:b_cold_offsets offset:0 atIndex:2];
                [enc setBuffer:b_cold_sorted_tk offset:0 atIndex:3];
                [enc setBuffer:cold_w13_weight offset:0 atIndex:4];
                [enc setBuffer:cold_w13_scale offset:0 atIndex:5];
                [enc setBuffer:b_moe_act offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, n_slots_grid, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_mxfp8_w2_dedup];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_cold_offsets offset:0 atIndex:1];
                [enc setBuffer:b_cold_sorted_tk offset:0 atIndex:2];
                [enc setBuffer:cold_w2_weight offset:0 atIndex:3];
                [enc setBuffer:cold_w2_scale offset:0 atIndex:4];
                [enc setBuffer:b_moe_w2_out offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, n_slots_grid, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_moe_nvfp4_w13_dedup];
                [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                [enc setBuffer:b_cold_offsets offset:0 atIndex:2];
                [enc setBuffer:b_cold_sorted_tk offset:0 atIndex:3];
                [enc setBuffer:cold_w13_weight offset:0 atIndex:4];
                [enc setBuffer:cold_w13_scale offset:0 atIndex:5];
                [enc setBuffer:cold_w13_amax offset:0 atIndex:6];
                [enc setBuffer:lw.w13_denom offset:0 atIndex:7];
                [enc setBuffer:b_moe_act offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, n_slots_grid, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_nvfp4_w2_dedup];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_cold_offsets offset:0 atIndex:1];
                [enc setBuffer:b_cold_sorted_tk offset:0 atIndex:2];
                [enc setBuffer:cold_w2_weight offset:0 atIndex:3];
                [enc setBuffer:cold_w2_scale offset:0 atIndex:4];
                [enc setBuffer:cold_w2_amax offset:0 atIndex:5];
                [enc setBuffer:lw.w2_denom offset:0 atIndex:6];
                [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, n_slots_grid, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (w_off + static_cast<size_t>(w_cnt) < unique_experts.size()) {
                [enc endEncoding];
                commit_and_wait(cb);
            }
        }

        if (T >= 2) {
            encode_moe_reduce(enc, b_moe_w2_out, b_mlp_raw, D, mp);
        }
    }

    void encode_linear_bf16(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> X, size_t x_off,
                            id<MTLBuffer> W, size_t w_off,
                            id<MTLBuffer> Y_bf, size_t y_bf_off,
                            id<MTLBuffer> Y_f32, size_t y_f32_off,
                            uint32_t M, uint32_t N, uint32_t K, bool out_fp32)
    {
        if (!out_fp32 && M >= 128u && N >= 64u && (K & 31u) == 0u && pso_bf16_gemm_tiled128x64) {
            GemvParams gp{M, N, K, 0u};
            [enc setComputePipelineState:pso_bf16_gemm_tiled128x64];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:Y_bf offset:y_bf_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (!out_fp32 && M >= 32u && (K & 31u) == 0u) {
            GemvParams gp{M, N, K, 0u};
            [enc setComputePipelineState:pso_bf16_gemm_tiled64];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:Y_bf offset:y_bf_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (!out_fp32 && M >= 16u && (K & 31u) == 0u) {
            GemvParams gp{M, N, K, 0u};
            [enc setComputePipelineState:pso_bf16_gemm_tiled];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:Y_bf offset:y_bf_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        GemvParams gp{M, N, K, out_fp32 ? 1u : 0u};
        if (M >= 2u && M <= 8u && N > 128u && (K & 3u) == 0u) {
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
        if (N <= 128u && (K & 3u) == 0u) {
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
        [enc setComputePipelineState:pso_bf16_gemv];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:W offset:w_off atIndex:1];
        [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:2];
        [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
        if (M >= 2u && M <= 8u) {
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

    void quantize_rowwise_fp8(id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> W_bf16, id<MTLBuffer> W_fp8, id<MTLBuffer> W_sc,
                              uint32_t N, uint32_t K)
    {
        QuantParams qp{N, K};
        [enc setComputePipelineState:pso_quant_fp8];
        [enc setBuffer:W_bf16 offset:0 atIndex:0];
        [enc setBuffer:W_fp8 offset:0 atIndex:1];
        [enc setBuffer:W_sc offset:0 atIndex:2];
        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_attn_res(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> stack, uint32_t num_stack, uint32_t stack_stride,
                         id<MTLBuffer> last, size_t last_off,
                         id<MTLBuffer> addend, size_t add_off,
                         id<MTLBuffer> queries, size_t q_off, uint32_t num_q,
                         id<MTLBuffer> norm_w, size_t nw_off,
                         id<MTLBuffer> out_bf, size_t obf_off,
                         id<MTLBuffer> out_f32, size_t of32_off,
                         uint32_t T, uint32_t D, float eps)
    {
        AttnResParams ap{num_stack, stack_stride, addend ? 1u : 0u, norm_w ? 1u : 0u, T, D, eps};
        if (num_q == 3u && T >= 32u && (D & 3u) == 0u && (D >> 2) <= 768u && (num_stack + 1u) <= 16u && pso_attn_res_nq3) {
            [enc setComputePipelineState:pso_attn_res_nq3];
            [enc setBuffer:stack offset:0 atIndex:0];
            [enc setBuffer:last offset:last_off atIndex:1];
            [enc setBuffer:(addend ? addend : b_dummy) offset:add_off atIndex:2];
            [enc setBuffer:queries offset:q_off atIndex:3];
            [enc setBuffer:(norm_w ? norm_w : b_dummy) offset:nw_off atIndex:4];
            [enc setBuffer:(out_bf ? out_bf : b_dummy) offset:obf_off atIndex:5];
            [enc setBuffer:(out_f32 ? out_f32 : b_dummy) offset:of32_off atIndex:6];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        [enc setComputePipelineState:pso_attn_res];
        [enc setBuffer:stack offset:0 atIndex:0];
        [enc setBuffer:last offset:last_off atIndex:1];
        [enc setBuffer:(addend ? addend : b_dummy) offset:add_off atIndex:2];
        [enc setBuffer:queries offset:q_off atIndex:3];
        [enc setBuffer:(norm_w ? norm_w : b_dummy) offset:nw_off atIndex:4];
        [enc setBuffer:(out_bf ? out_bf : b_dummy) offset:obf_off atIndex:5];
        [enc setBuffer:(out_f32 ? out_f32 : b_dummy) offset:of32_off atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(num_q, T, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_controller(id<MTLComputeCommandEncoder> enc,
                           const MetalLayerWeights& lw, int s,
                           id<MTLBuffer> dest, size_t dest_off,
                           id<MTLBuffer> msg, size_t msg_off,
                           id<MTLBuffer> norm_w, size_t nw_off,
                           id<MTLBuffer> out, size_t out_off,
                           uint32_t T, uint32_t D, uint32_t rank, float eps,
                           bool concurrent_barriers = false)
    {
        auto sync_b = [&]() {
            if (concurrent_barriers) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        if (T == 1u && (D & 3u) == 0u) {
            PairRmsCtrlDownParams prp{T, D, rank, 1e-6f};
            [enc setComputePipelineState:pso_pair_rms_ctrl_down_t1];
            [enc setBuffer:dest offset:dest_off atIndex:0];
            [enc setBuffer:msg offset:msg_off atIndex:1];
            [enc setBuffer:lw.ctrl_down[s] offset:0 atIndex:2];
            [enc setBuffer:b_ctrl_h offset:0 atIndex:3];
            [enc setBytes:&prp length:sizeof(prp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rank, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            RmsParams rp{T, D, 1e-6f};
            [enc setComputePipelineState:pso_pair_rms_norm];
            [enc setBuffer:dest offset:dest_off atIndex:0];
            [enc setBuffer:msg offset:msg_off atIndex:1];
            [enc setBuffer:b_pair offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            sync_b();

            encode_linear_bf16(enc, b_pair, 0, lw.ctrl_down[s], 0, b_ctrl_h, 0, nil, 0, T, rank, 2u * D, false);
        }
        sync_b();

        CtrlParams cp{T, D, rank, eps};
        if (T <= 8u && rank == 64u) {
            [enc setComputePipelineState:pso_ctrl_gf_small_t];
            [enc setBuffer:b_ctrl_h offset:0 atIndex:0];
            [enc setBuffer:lw.ctrl_gain[s] offset:0 atIndex:1];
            [enc setBuffer:lw.ctrl_forget[s] offset:0 atIndex:2];
            [enc setBuffer:dest offset:dest_off atIndex:3];
            [enc setBuffer:msg offset:msg_off atIndex:4];
            [enc setBuffer:b_ctrl_tmp offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            sync_b();

            RmsParams nrp{T, D, eps};
            [enc setComputePipelineState:pso_fp32_rmsnorm];
            [enc setBuffer:b_ctrl_tmp offset:0 atIndex:0];
            [enc setBuffer:norm_w offset:nw_off atIndex:1];
            [enc setBuffer:out offset:out_off atIndex:2];
            [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (T >= 16u && rank == 64u) {
            if (T >= 64u && pso_ctrl_gf_prefill64) {
                [enc setComputePipelineState:pso_ctrl_gf_prefill64];
                [enc setBuffer:b_ctrl_h offset:0 atIndex:0];
                [enc setBuffer:lw.ctrl_gain[s] offset:0 atIndex:1];
                [enc setBuffer:lw.ctrl_forget[s] offset:0 atIndex:2];
                [enc setBuffer:dest offset:dest_off atIndex:3];
                [enc setBuffer:msg offset:msg_off atIndex:4];
                [enc setBuffer:b_ctrl_tmp offset:0 atIndex:5];
                [enc setBytes:&cp length:sizeof(cp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, (T + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_ctrl_gf_prefill];
                [enc setBuffer:b_ctrl_h offset:0 atIndex:0];
                [enc setBuffer:lw.ctrl_gain[s] offset:0 atIndex:1];
                [enc setBuffer:lw.ctrl_forget[s] offset:0 atIndex:2];
                [enc setBuffer:dest offset:dest_off atIndex:3];
                [enc setBuffer:msg offset:msg_off atIndex:4];
                [enc setBuffer:b_ctrl_tmp offset:0 atIndex:5];
                [enc setBytes:&cp length:sizeof(cp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, (T + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            RmsParams nrp{T, D, eps};
            [enc setComputePipelineState:pso_fp32_rmsnorm];
            [enc setBuffer:b_ctrl_tmp offset:0 atIndex:0];
            [enc setBuffer:norm_w offset:nw_off atIndex:1];
            [enc setBuffer:out offset:out_off atIndex:2];
            [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_fused_ctrl];
            [enc setBuffer:b_ctrl_h offset:0 atIndex:0];
            [enc setBuffer:lw.ctrl_gain[s] offset:0 atIndex:1];
            [enc setBuffer:lw.ctrl_forget[s] offset:0 atIndex:2];
            [enc setBuffer:dest offset:dest_off atIndex:3];
            [enc setBuffer:msg offset:msg_off atIndex:4];
            [enc setBuffer:norm_w offset:nw_off atIndex:5];
            [enc setBuffer:out offset:out_off atIndex:6];
            [enc setBytes:&cp length:sizeof(cp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void forward_internal(const InklingConfig& cfg, int max_batch_tokens,
                          const int32_t* h_tokens, int T, int start_pos, int slot_id, bool do_argmax,
                          bool profile_stages, bool save_conv_snaps, int aux_tok_offset = 0,
                          const int32_t* batch_slots = nullptr, const int32_t* batch_positions = nullptr,
                          int batch_L = 1, const SampledVerifyExtractArgs* sampled_args = nullptr,
                          bool has_sparse_dry = false)
    {
        bool batched_seq = (batch_slots != nullptr && batch_positions != nullptr);
        if (T <= 0 || T > max_batch_tokens || (batched_seq && (batch_L <= 0 || (T % batch_L) != 0))) {
            throw std::runtime_error("Invalid T for Metal forward_internal");
        }
        memcpy(b_tokens.contents, h_tokens, (size_t)T * sizeof(int32_t));

        uint32_t D = (uint32_t)cfg.hidden_size;
        uint32_t stack_stride = (uint32_t)max_batch_tokens * D;
        size_t stack_stride_bytes = (size_t)stack_stride * 2;
        uint32_t q_dim = (uint32_t)(cfg.num_attention_heads * cfg.head_dim);
        uint32_t kv_dim = (uint32_t)(cfg.num_key_value_heads * cfg.head_dim);
        uint32_t r_dim = (uint32_t)(cfg.num_attention_heads * cfg.d_rel);
        uint32_t qrgs_dim = 2u * q_dim + r_dim + (uint32_t)cfg.num_attention_heads;

        bool concurrent_t1 = (T == 1 && !batched_seq && !profile_stages && !capture_imatrix && !save_conv_snaps);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = concurrent_t1
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cb computeCommandEncoder];
        auto sync_b = [&]() {
            if (concurrent_t1) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        };

        auto flush_stage = [&](double& acc) {
            if (!profile_stages) return;
            [enc endEncoding];
            commit_and_wait(cb);
            acc += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
        };

        RmsParams erp{(uint32_t)T, D, cfg.rms_norm_eps};
        [enc setComputePipelineState:pso_embed_norm];
        [enc setBuffer:b_tokens offset:0 atIndex:0];
        [enc setBuffer:embed_w offset:0 atIndex:1];
        [enc setBuffer:embed_norm_w offset:0 atIndex:2];
        [enc setBuffer:b_stack offset:0 atIndex:3];
        [enc setBytes:&erp length:sizeof(erp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        sync_b();

        if (!batched_seq && slot_id >= 0 && slot_id < kMaxSlotsCap && slot_vis_count[slot_id] > 0) {
            VisionScatterParams vsp{
                (uint32_t)slot_vis_count[slot_id],
                (int32_t)start_pos,
                (uint32_t)T,
                D
            };
            [enc setComputePipelineState:pso_vision_scatter_embeds];
            [enc setBuffer:b_stack offset:0 atIndex:0];
            [enc setBuffer:b_slot_vis_embeds[slot_id] offset:0 atIndex:1];
            [enc setBuffer:b_slot_vis_pos[slot_id] offset:0 atIndex:2];
            [enc setBytes:&vsp length:sizeof(vsp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(D, (uint32_t)slot_vis_count[slot_id], 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            sync_b();
        }

        auto blit_copy = [&](id<MTLBuffer> src, size_t src_off, id<MTLBuffer> dst, size_t dst_off, size_t nbytes) {
            uint32_t n_elem = (uint32_t)(nbytes / 2);
            [enc setComputePipelineState:pso_copy_bf16];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBuffer:dst offset:dst_off atIndex:1];
            [enc setBytes:&n_elem length:sizeof(n_elem) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_elem, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        int num_blocks = 0;
        int prelude_blocks = 0;
        bool have_prelude_dest = false;

        struct ColdStreamState {
            bool active = false;
            int n_bufs = 0;
            int E = 0;
            size_t cursor = 0;
            std::vector<int> layer_seq;
            dispatch_group_t grp[2] = {nil, nil};
            id<MTLCommandBuffer> gpu_cb[2] = {nil, nil};
            int loaded_layer[2] = {-1, -1};
            std::mutex err_mu;
            std::exception_ptr io_err;
            ~ColdStreamState() {
                if (!active) return;
                for (int b = 0; b < n_bufs; ++b) {
                    if (grp[b]) dispatch_group_wait(grp[b], DISPATCH_TIME_FOREVER);
                }
            }
        } cold_stream;

        const bool cold_is_decode_like = (!cold_prefill_context && (batched_seq ? (batch_L <= 8) : (T <= 8))) || save_conv_snaps;

        if (!cold_is_decode_like && T >= 64 && cold_pool_slots >= cfg.n_routed_experts &&
            !profile_stages && !capture_imatrix && cold_io_queue != nil) {
            for (const auto& vis : visits) {
                if (layers[static_cast<size_t>(vis.first)].is_cold_moe) {
                    cold_stream.layer_seq.push_back(vis.first);
                }
            }
            if (!cold_stream.layer_seq.empty() &&
                cold_stream.layer_seq.size() * static_cast<size_t>(cfg.n_routed_experts) > static_cast<size_t>(cold_pool_slots)) {
                cold_stream.active = true;
                cold_stream.E = cfg.n_routed_experts;
                cold_stream.n_bufs = (cold_pool_slots >= 2 * cfg.n_routed_experts) ? 2 : 1;
                for (int b = 0; b < cold_stream.n_bufs; ++b) {
                    cold_stream.grp[b] = dispatch_group_create();
                }
                cold_lru.invalidate_slot_range(0, cold_stream.n_bufs * cold_stream.E);
            }
        }

        auto schedule_cold_read = [&](size_t k) {
            if (!cold_stream.active || k >= cold_stream.layer_seq.size()) return;
            const int b = static_cast<int>(k % static_cast<size_t>(cold_stream.n_bufs));
            const int layer_id = cold_stream.layer_seq[k];
            const int slot_base = b * cold_stream.E;
            const int E_cnt = cold_stream.E;
            id<MTLCommandBuffer> prev_cb = cold_stream.gpu_cb[b];
            cold_stream.gpu_cb[b] = nil;
            cold_stream.loaded_layer[b] = layer_id;
            ColdStreamState* cs_ptr = &cold_stream;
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
                    load_cold_layer_into_slots(layers[static_cast<size_t>(layer_id)], slot_base, E_cnt);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(cs_ptr->err_mu);
                    if (!cs_ptr->io_err) cs_ptr->io_err = std::current_exception();
                }
                dispatch_group_leave(cs_ptr->grp[b]);
            });
        };

        if (cold_stream.active) {
            schedule_cold_read(0);
        }

        for (size_t v = 0; v < visits.size(); ++v) {
            int i = visits[v].first;
            int pass_idx = visits[v].second;
            bool looped = (pass_idx > 0);
            const auto& lw = layers[i];
            auto& vc = caches[v];

            if (i == cfg.loop_core_start && !looped) {
                prelude_blocks = num_blocks;
                blit_copy(b_stack, (size_t)num_blocks * stack_stride_bytes, b_prelude_part, 0, (size_t)T * D * 2);
                have_prelude_dest = false;
            } else if (i == cfg.loop_core_start && looped) {
                blit_copy(b_stack, (size_t)(prelude_blocks + 1) * stack_stride_bytes, b_bank, 0, (size_t)T * D * 2);
                blit_copy(b_stack, (size_t)(prelude_blocks + 2) * stack_stride_bytes, b_bank, stack_stride_bytes, (size_t)T * D * 2);
                num_blocks = prelude_blocks;
                blit_copy(b_prelude_part, 0, b_stack, (size_t)num_blocks * stack_stride_bytes, (size_t)T * D * 2);
                sync_b();
                if (!have_prelude_dest) {
                    encode_attn_res(enc, b_stack, (uint32_t)num_blocks, stack_stride,
                                    b_prelude_part, 0, nil, 0,
                                    attn_queries[i - 1], 0, 1,
                                    nil, 0, nil, 0, b_prelude_dest, 0,
                                    (uint32_t)T, D, cfg.rms_norm_eps);
                    have_prelude_dest = true;
                }
            }

            size_t partial_off = (size_t)num_blocks * stack_stride_bytes;
            if (ds_loaded || df2_loaded) {
                int aux_slot = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
                if (aux_slot >= 0) {
                    blit_copy(b_stack, partial_off, b_aux_states,
                              (size_t)aux_slot * stack_stride_bytes + (size_t)aux_tok_offset * D * 2,
                              (size_t)T * D * 2);
                }
            }
            size_t q_in_off = 0, k_in_off = 0, v_in_off = 0;

            if (looped) {
                size_t mq_off = (size_t)(i - cfg.loop_core_start) * 4 * D * sizeof(float);
                encode_attn_res(enc, b_bank, 1, stack_stride,
                                b_bank, stack_stride_bytes, nil, 0,
                                message_queries, mq_off, 4,
                                nil, 0, nil, 0, b_messages, 0,
                                (uint32_t)T, D, cfg.rms_norm_eps);

                id<MTLBuffer> dest_q_buf = b_prelude_dest;
                size_t dest_q_off = 0, dest_k_off = 0, dest_v_off = 0;
                if (i != cfg.loop_core_start) {
                    uint32_t nq = lw.is_local ? 1u : 3u;
                    encode_attn_res(enc, b_stack, (uint32_t)num_blocks, stack_stride,
                                    b_stack, partial_off, nil, 0,
                                    attn_queries[i - 1], 0, nq,
                                    nil, 0, nil, 0, b_fp32_mix, 0,
                                    (uint32_t)T, D, cfg.rms_norm_eps);
                    dest_q_buf = b_fp32_mix;
                    dest_q_off = 0;
                    dest_k_off = lw.is_local ? 0 : (size_t)T * D * sizeof(float);
                    dest_v_off = lw.is_local ? 0 : (size_t)2 * T * D * sizeof(float);
                }
                sync_b();
                size_t nw_k_off = lw.is_local ? 0 : (size_t)D * 2;
                size_t nw_v_off = lw.is_local ? 0 : (size_t)2 * D * 2;
                size_t msg_stride = (size_t)T * D * sizeof(float);
                size_t in_stride = (size_t)T * D * 2;

                if (concurrent_t1 && (D & 3u) == 0u && cfg.loop_gate_rank == 64) {
                    uint32_t rank = (uint32_t)cfg.loop_gate_rank;
                    size_t dest_offs[3] = {dest_q_off, dest_k_off, dest_v_off};
                    size_t nw_offs[3] = {0, nw_k_off, nw_v_off};
                    PairRmsCtrlDownParams prp{1u, D, rank, 1e-6f};
                    [enc setComputePipelineState:pso_pair_rms_ctrl_down_t1];
                    for (int s = 0; s < 3; ++s) {
                        [enc setBuffer:dest_q_buf offset:dest_offs[s] atIndex:0];
                        [enc setBuffer:b_messages offset:(size_t)s * msg_stride atIndex:1];
                        [enc setBuffer:lw.ctrl_down[s] offset:0 atIndex:2];
                        [enc setBuffer:b_ctrl_h offset:(size_t)s * rank * 2 atIndex:3];
                        [enc setBytes:&prp length:sizeof(prp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(rank, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    sync_b();

                    CtrlParams cp{1u, D, rank, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_ctrl_gf_small_t];
                    for (int s = 0; s < 3; ++s) {
                        [enc setBuffer:b_ctrl_h offset:(size_t)s * rank * 2 atIndex:0];
                        [enc setBuffer:lw.ctrl_gain[s] offset:0 atIndex:1];
                        [enc setBuffer:lw.ctrl_forget[s] offset:0 atIndex:2];
                        [enc setBuffer:dest_q_buf offset:dest_offs[s] atIndex:3];
                        [enc setBuffer:b_messages offset:(size_t)s * msg_stride atIndex:4];
                        [enc setBuffer:b_ctrl_tmp offset:(size_t)s * D * sizeof(float) atIndex:5];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    sync_b();

                    RmsParams nrp{1u, D, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_fp32_rmsnorm];
                    for (int s = 0; s < 3; ++s) {
                        [enc setBuffer:b_ctrl_tmp offset:(size_t)s * D * sizeof(float) atIndex:0];
                        [enc setBuffer:lw.attn_norm offset:nw_offs[s] atIndex:1];
                        [enc setBuffer:b_attn_in offset:(size_t)s * in_stride atIndex:2];
                        [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    sync_b();
                } else {
                    encode_controller(enc, lw, 0, dest_q_buf, dest_q_off, b_messages, 0 * msg_stride,
                                      lw.attn_norm, 0, b_attn_in, 0 * in_stride, (uint32_t)T, D, (uint32_t)cfg.loop_gate_rank, cfg.rms_norm_eps, concurrent_t1);
                    sync_b();
                    encode_controller(enc, lw, 1, dest_q_buf, dest_k_off, b_messages, 1 * msg_stride,
                                      lw.attn_norm, nw_k_off, b_attn_in, 1 * in_stride, (uint32_t)T, D, (uint32_t)cfg.loop_gate_rank, cfg.rms_norm_eps, concurrent_t1);
                    sync_b();
                    encode_controller(enc, lw, 2, dest_q_buf, dest_v_off, b_messages, 2 * msg_stride,
                                      lw.attn_norm, nw_v_off, b_attn_in, 2 * in_stride, (uint32_t)T, D, (uint32_t)cfg.loop_gate_rank, cfg.rms_norm_eps, concurrent_t1);
                    sync_b();
                }
                q_in_off = 0;
                k_in_off = 1 * in_stride;
                v_in_off = 2 * in_stride;
            } else if (i == 0) {
                RmsParams rp{(uint32_t)T, D, cfg.rms_norm_eps};
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBuffer:b_stack offset:partial_off atIndex:0];
                [enc setBuffer:lw.attn_norm offset:0 atIndex:1];
                [enc setBuffer:b_attn_in offset:0 atIndex:2];
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                sync_b();
                q_in_off = k_in_off = v_in_off = 0;
            } else {
                uint32_t nq = lw.is_local ? 1u : 3u;
                encode_attn_res(enc, b_stack, (uint32_t)num_blocks, stack_stride,
                                b_stack, partial_off, nil, 0,
                                attn_queries[i - 1], 0, nq,
                                lw.attn_norm, 0, b_attn_in, 0, nil, 0,
                                (uint32_t)T, D, cfg.rms_norm_eps);
                sync_b();
                q_in_off = 0;
                k_in_off = lw.is_local ? 0 : (size_t)T * D * 2;
                v_in_off = lw.is_local ? 0 : (size_t)2 * T * D * 2;
            }
            flush_stage(prof_attn_res_ctrl_ms);

            if (T <= 8 || save_conv_snaps || !lw.w_qrgs) {
                if (T >= 9 && (D & 63u) == 0u && pso_fp8_gemm_mpp64 != nil) {
                    encode_linear_fp8(enc, b_attn_in, q_in_off, lw.w_qrgs_fp8, 0, lw.w_qrgs_sc, 0,
                                      b_qrgs, 0, nil, 0, (uint32_t)T, qrgs_dim, D, false);
                } else {
                    for (int off = 0; off < T; off += 8) {
                        uint32_t ch = (uint32_t)std::min(8, T - off);
                        encode_linear_fp8(enc, b_attn_in, q_in_off + (size_t)off * D * 2, lw.w_qrgs_fp8, 0, lw.w_qrgs_sc, 0,
                                          b_qrgs, (size_t)off * qrgs_dim * 2, nil, 0, ch, qrgs_dim, D, false);
                    }
                }
            } else {
                encode_linear_bf16(enc, b_attn_in, q_in_off, lw.w_qrgs, 0, b_qrgs, 0, nil, 0, (uint32_t)T, qrgs_dim, D, false);
            }
            bool direct_t1_split = (T == 1 && !batched_seq);
            id<MTLBuffer> q_buf = direct_t1_split ? b_qrgs : b_Q;
            size_t q_base_off = 0;
            id<MTLBuffer> r_buf = direct_t1_split ? b_qrgs : b_R;
            size_t r_base_off = direct_t1_split ? ((size_t)q_dim * 2) : 0;
            id<MTLBuffer> gate_buf = direct_t1_split ? b_qrgs : b_gate;
            size_t gate_base_off = direct_t1_split ? ((size_t)(q_dim + r_dim) * 2) : 0;
            id<MTLBuffer> sink_buf = direct_t1_split ? b_qrgs : b_sinks;
            size_t sink_base_off = direct_t1_split ? ((size_t)(2u * q_dim + r_dim) * 2) : 0;
            if (!direct_t1_split) {
                SplitQrgsParams sqp{(uint32_t)T, q_dim, r_dim, (uint32_t)cfg.num_attention_heads};
                if ((q_dim & 3u) == 0u && (r_dim & 3u) == 0u && ((uint32_t)cfg.num_attention_heads & 3u) == 0u) {
                    [enc setComputePipelineState:pso_split_qrgs_vec4];
                    [enc setBuffer:b_qrgs offset:0 atIndex:0];
                    [enc setBuffer:b_Q offset:0 atIndex:1];
                    [enc setBuffer:b_R offset:0 atIndex:2];
                    [enc setBuffer:b_gate offset:0 atIndex:3];
                    [enc setBuffer:b_sinks offset:0 atIndex:4];
                    [enc setBytes:&sqp length:sizeof(sqp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(qrgs_dim / 4u, (uint32_t)T, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                } else {
                    [enc setComputePipelineState:pso_split_qrgs];
                    [enc setBuffer:b_qrgs offset:0 atIndex:0];
                    [enc setBuffer:b_Q offset:0 atIndex:1];
                    [enc setBuffer:b_R offset:0 atIndex:2];
                    [enc setBuffer:b_gate offset:0 atIndex:3];
                    [enc setBuffer:b_sinks offset:0 atIndex:4];
                    [enc setBytes:&sqp length:sizeof(sqp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(qrgs_dim, (uint32_t)T, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            id<MTLBuffer> k_buf = b_K;
            size_t k_base_off = 0;
            id<MTLBuffer> v_buf = b_V;
            size_t v_base_off = 0;
            if (k_in_off == v_in_off) {
                if (T <= 8 || save_conv_snaps || !lw.w_kv) {
                    if (T >= 9 && (D & 63u) == 0u && pso_fp8_gemm_mpp64 != nil) {
                        encode_linear_fp8(enc, b_attn_in, k_in_off, lw.w_kv_fp8, 0, lw.w_kv_sc, 0,
                                          b_kv_out, 0, nil, 0, (uint32_t)T, 2u * kv_dim, D, false);
                    } else {
                        for (int off = 0; off < T; off += 8) {
                            uint32_t ch = (uint32_t)std::min(8, T - off);
                            encode_linear_fp8(enc, b_attn_in, k_in_off + (size_t)off * D * 2, lw.w_kv_fp8, 0, lw.w_kv_sc, 0,
                                              b_kv_out, (size_t)off * 2u * kv_dim * 2, nil, 0, ch, 2u * kv_dim, D, false);
                        }
                    }
                } else {
                    encode_linear_bf16(enc, b_attn_in, k_in_off, lw.w_kv, 0, b_kv_out, 0, nil, 0, (uint32_t)T, 2u * kv_dim, D, false);
                }
                if (direct_t1_split) {
                    k_buf = b_kv_out;
                    k_base_off = 0;
                    v_buf = b_kv_out;
                    v_base_off = (size_t)kv_dim * 2;
                } else {
                    SplitKvParams skp{(uint32_t)T, kv_dim};
                    if ((kv_dim & 3u) == 0u) {
                        [enc setComputePipelineState:pso_split_kv_vec4];
                        [enc setBuffer:b_kv_out offset:0 atIndex:0];
                        [enc setBuffer:b_K offset:0 atIndex:1];
                        [enc setBuffer:b_V offset:0 atIndex:2];
                        [enc setBytes:&skp length:sizeof(skp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake((2u * kv_dim) / 4u, (uint32_t)T, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    } else {
                        [enc setComputePipelineState:pso_split_kv];
                        [enc setBuffer:b_kv_out offset:0 atIndex:0];
                        [enc setBuffer:b_K offset:0 atIndex:1];
                        [enc setBuffer:b_V offset:0 atIndex:2];
                        [enc setBytes:&skp length:sizeof(skp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(2u * kv_dim, (uint32_t)T, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            } else {
                if (T <= 8 || save_conv_snaps || !lw.w_kv) {
                    if (T >= 9 && (D & 63u) == 0u && pso_fp8_gemm_mpp64 != nil) {
                        encode_linear_fp8(enc, b_attn_in, k_in_off, lw.w_kv_fp8, 0, lw.w_kv_sc, 0,
                                          b_K, 0, nil, 0, (uint32_t)T, kv_dim, D, false);
                        encode_linear_fp8(enc, b_attn_in, v_in_off, lw.w_kv_fp8, (size_t)kv_dim * D, lw.w_kv_sc, (size_t)kv_dim * sizeof(float),
                                          b_V, 0, nil, 0, (uint32_t)T, kv_dim, D, false);
                    } else {
                        for (int off = 0; off < T; off += 8) {
                            uint32_t ch = (uint32_t)std::min(8, T - off);
                            encode_linear_fp8(enc, b_attn_in, k_in_off + (size_t)off * D * 2, lw.w_kv_fp8, 0, lw.w_kv_sc, 0,
                                              b_K, (size_t)off * kv_dim * 2, nil, 0, ch, kv_dim, D, false);
                            encode_linear_fp8(enc, b_attn_in, v_in_off + (size_t)off * D * 2, lw.w_kv_fp8, (size_t)kv_dim * D, lw.w_kv_sc, (size_t)kv_dim * sizeof(float),
                                              b_V, (size_t)off * kv_dim * 2, nil, 0, ch, kv_dim, D, false);
                        }
                    }
                } else {
                    encode_linear_bf16(enc, b_attn_in, k_in_off, lw.w_kv, 0, b_K, 0, nil, 0, (uint32_t)T, kv_dim, D, false);
                    encode_linear_bf16(enc, b_attn_in, v_in_off, lw.w_kv, (size_t)kv_dim * D * 2, b_V, 0, nil, 0, (uint32_t)T, kv_dim, D, false);
                }
            }
            flush_stage(prof_dense_proj_ms);

            uint32_t snap_flag = save_conv_snaps ? 1u : 0u;
            int n_seq = batched_seq ? (T / batch_L) : 1;
            int t_seq = batched_seq ? batch_L : T;
            uint32_t dyn_dim = (uint32_t)cfg.num_key_value_heads * 4u;

            bool fused_local_kv_prep = (lw.is_local && vc.is_local && t_seq <= 8 && cfg.head_dim == 128);
            if (!lw.is_local) {
                encode_linear_bf16(enc, b_attn_in, k_in_off, lw.k_sconv_proj, 0, b_dyn_w, 0, nil, 0, (uint32_t)T, dyn_dim, D, false);
                if (concurrent_t1) {
                    encode_linear_bf16(enc, b_attn_in, v_in_off, lw.v_sconv_proj, 0, b_dyn_w, (size_t)dyn_dim * 2, nil, 0, (uint32_t)T, dyn_dim, D, false);
                }
            }
            sync_b();
            for (int b = 0; b < n_seq; ++b) {
                int s_id = batched_seq ? batch_slots[b] : slot_id;
                int pos_b = batched_seq ? batch_positions[b] : start_pos;
                size_t k_cs_off = (size_t)s_id * 3 * kv_dim * 2;
                size_t k_snap_off = (size_t)s_id * 8 * 3 * kv_dim * 2;
                size_t tok_kv_off = (size_t)b * (size_t)t_seq * kv_dim * 2;
                size_t tok_dyn_off = (size_t)b * (size_t)t_seq * dyn_dim * 2;
                if (fused_local_kv_prep) {
                    size_t kv_slot_off = (size_t)s_id * (size_t)vc.cap * kv_dim * 2;
                    SconvKvAttnPrepParams skp{
                        (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap,
                        (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim, snap_flag,
                        cfg.qk_l2_clip_threshold, cfg.rms_norm_eps
                    };
                    [enc setComputePipelineState:pso_sconv_static_kv_attn_prep];
                    [enc setBuffer:k_buf offset:k_base_off + tok_kv_off atIndex:0];
                    [enc setBuffer:v_buf offset:v_base_off + tok_kv_off atIndex:1];
                    [enc setBuffer:lw.k_sconv_w offset:0 atIndex:2];
                    [enc setBuffer:lw.v_sconv_w offset:0 atIndex:3];
                    [enc setBuffer:vc.k_conv_state offset:k_cs_off atIndex:4];
                    [enc setBuffer:vc.v_conv_state offset:k_cs_off atIndex:5];
                    [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:6];
                    [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:7];
                    [enc setBuffer:(save_conv_snaps ? vc.k_conv_snap : b_dummy) offset:(save_conv_snaps ? k_snap_off : 0) atIndex:8];
                    [enc setBuffer:(save_conv_snaps ? vc.v_conv_snap : b_dummy) offset:(save_conv_snaps ? k_snap_off : 0) atIndex:9];
                    [enc setBytes:&skp length:sizeof(skp) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((uint32_t)cfg.head_dim, 1, 1)];
                } else if (lw.is_local) {
                    SconvStaticParams sp{(uint32_t)t_seq, kv_dim, snap_flag};
                    if (t_seq >= 16 && !save_conv_snaps) {
                        if ((kv_dim & 3u) == 0u) {
                            uint32_t tg_t = ((uint32_t)t_seq + 15u) / 16u;
                            [enc setComputePipelineState:pso_sconv_static_prefill_vec4];
                            [enc setBuffer:b_K offset:tok_kv_off atIndex:0];
                            [enc setBuffer:lw.k_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:vc.k_conv_state offset:k_cs_off atIndex:2];
                            [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(kv_dim / 4u, tg_t, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                            [enc setBuffer:b_V offset:tok_kv_off atIndex:0];
                            [enc setBuffer:lw.v_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:vc.v_conv_state offset:k_cs_off atIndex:2];
                            [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(kv_dim / 4u, tg_t, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        } else {
                            [enc setComputePipelineState:pso_sconv_static_prefill];
                            [enc setBuffer:b_K offset:tok_kv_off atIndex:0];
                            [enc setBuffer:lw.k_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:vc.k_conv_state offset:k_cs_off atIndex:2];
                            [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(kv_dim, (uint32_t)t_seq, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                            [enc setBuffer:b_V offset:tok_kv_off atIndex:0];
                            [enc setBuffer:lw.v_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:vc.v_conv_state offset:k_cs_off atIndex:2];
                            [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(kv_dim, (uint32_t)t_seq, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }

                        [enc setComputePipelineState:pso_sconv_update_state];
                        [enc setBuffer:b_K offset:tok_kv_off atIndex:0];
                        [enc setBuffer:vc.k_conv_state offset:k_cs_off atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setBuffer:b_V offset:tok_kv_off atIndex:0];
                        [enc setBuffer:vc.v_conv_state offset:k_cs_off atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_sconv_static];
                        [enc setBuffer:k_buf offset:k_base_off + tok_kv_off atIndex:0];
                        [enc setBuffer:lw.k_sconv_w offset:0 atIndex:1];
                        [enc setBuffer:vc.k_conv_state offset:k_cs_off atIndex:2];
                        [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:3];
                        [enc setBuffer:(save_conv_snaps ? vc.k_conv_snap : b_dummy) offset:(save_conv_snaps ? k_snap_off : 0) atIndex:4];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setBuffer:v_buf offset:v_base_off + tok_kv_off atIndex:0];
                        [enc setBuffer:lw.v_sconv_w offset:0 atIndex:1];
                        [enc setBuffer:vc.v_conv_state offset:k_cs_off atIndex:2];
                        [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:3];
                        [enc setBuffer:(save_conv_snaps ? vc.v_conv_snap : b_dummy) offset:(save_conv_snaps ? k_snap_off : 0) atIndex:4];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    SconvDynamicParams dp{(uint32_t)t_seq, (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim, snap_flag};
                    if (t_seq >= 16 && !save_conv_snaps) {
                        if ((kv_dim & 3u) == 0u && ((uint32_t)cfg.head_dim & 3u) == 0u) {
                            uint32_t tg_t = ((uint32_t)t_seq + 15u) / 16u;
                            [enc setComputePipelineState:pso_sconv_dynamic_prefill_vec4];
                            [enc setBuffer:b_K offset:tok_kv_off atIndex:0];
                            [enc setBuffer:lw.k_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:b_dyn_w offset:tok_dyn_off atIndex:2];
                            [enc setBuffer:vc.k_conv_state offset:k_cs_off atIndex:3];
                            [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:4];
                            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                            [enc dispatchThreads:MTLSizeMake(kv_dim / 4u, tg_t, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        } else {
                            [enc setComputePipelineState:pso_sconv_dynamic_prefill];
                            [enc setBuffer:b_K offset:tok_kv_off atIndex:0];
                            [enc setBuffer:lw.k_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:b_dyn_w offset:tok_dyn_off atIndex:2];
                            [enc setBuffer:vc.k_conv_state offset:k_cs_off atIndex:3];
                            [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:4];
                            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                            [enc dispatchThreads:MTLSizeMake(kv_dim, (uint32_t)t_seq, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }

                        SconvStaticParams usp{(uint32_t)t_seq, kv_dim, 0u};
                        [enc setComputePipelineState:pso_sconv_update_state];
                        [enc setBuffer:b_K offset:tok_kv_off atIndex:0];
                        [enc setBuffer:vc.k_conv_state offset:k_cs_off atIndex:1];
                        [enc setBytes:&usp length:sizeof(usp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_sconv_dynamic];
                        [enc setBuffer:k_buf offset:k_base_off + tok_kv_off atIndex:0];
                        [enc setBuffer:lw.k_sconv_w offset:0 atIndex:1];
                        [enc setBuffer:b_dyn_w offset:tok_dyn_off atIndex:2];
                        [enc setBuffer:vc.k_conv_state offset:k_cs_off atIndex:3];
                        [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:4];
                        [enc setBuffer:(save_conv_snaps ? vc.k_conv_snap : b_dummy) offset:(save_conv_snaps ? k_snap_off : 0) atIndex:5];
                        [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                        [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }
            if (!lw.is_local) {
                if (!concurrent_t1) {
                    encode_linear_bf16(enc, b_attn_in, v_in_off, lw.v_sconv_proj, 0, b_dyn_w, 0, nil, 0, (uint32_t)T, dyn_dim, D, false);
                }
                size_t v_dyn_base = concurrent_t1 ? ((size_t)dyn_dim * 2) : 0;
                for (int b = 0; b < n_seq; ++b) {
                    int s_id = batched_seq ? batch_slots[b] : slot_id;
                    size_t k_cs_off = (size_t)s_id * 3 * kv_dim * 2;
                    size_t k_snap_off = (size_t)s_id * 8 * 3 * kv_dim * 2;
                    size_t tok_kv_off = (size_t)b * (size_t)t_seq * kv_dim * 2;
                    size_t tok_dyn_off = v_dyn_base + (size_t)b * (size_t)t_seq * dyn_dim * 2;
                    SconvDynamicParams dp{(uint32_t)t_seq, (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim, snap_flag};
                    if (t_seq >= 16 && !save_conv_snaps) {
                        if ((kv_dim & 3u) == 0u && ((uint32_t)cfg.head_dim & 3u) == 0u) {
                            uint32_t tg_t = ((uint32_t)t_seq + 15u) / 16u;
                            [enc setComputePipelineState:pso_sconv_dynamic_prefill_vec4];
                            [enc setBuffer:b_V offset:tok_kv_off atIndex:0];
                            [enc setBuffer:lw.v_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:b_dyn_w offset:tok_dyn_off atIndex:2];
                            [enc setBuffer:vc.v_conv_state offset:k_cs_off atIndex:3];
                            [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:4];
                            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                            [enc dispatchThreads:MTLSizeMake(kv_dim / 4u, tg_t, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        } else {
                            [enc setComputePipelineState:pso_sconv_dynamic_prefill];
                            [enc setBuffer:b_V offset:tok_kv_off atIndex:0];
                            [enc setBuffer:lw.v_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:b_dyn_w offset:tok_dyn_off atIndex:2];
                            [enc setBuffer:vc.v_conv_state offset:k_cs_off atIndex:3];
                            [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:4];
                            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                            [enc dispatchThreads:MTLSizeMake(kv_dim, (uint32_t)t_seq, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }

                        SconvStaticParams usp{(uint32_t)t_seq, kv_dim, 0u};
                        [enc setComputePipelineState:pso_sconv_update_state];
                        [enc setBuffer:b_V offset:tok_kv_off atIndex:0];
                        [enc setBuffer:vc.v_conv_state offset:k_cs_off atIndex:1];
                        [enc setBytes:&usp length:sizeof(usp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_sconv_dynamic];
                        [enc setBuffer:v_buf offset:v_base_off + tok_kv_off atIndex:0];
                        [enc setBuffer:lw.v_sconv_w offset:0 atIndex:1];
                        [enc setBuffer:b_dyn_w offset:tok_dyn_off atIndex:2];
                        [enc setBuffer:vc.v_conv_state offset:k_cs_off atIndex:3];
                        [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:4];
                        [enc setBuffer:(save_conv_snaps ? vc.v_conv_snap : b_dummy) offset:(save_conv_snaps ? k_snap_off : 0) atIndex:5];
                        [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                        [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }

            bool use_fused_attn_t1 = (direct_t1_split && !save_conv_snaps && cfg.head_dim == 128 && cfg.d_rel == 16 &&
                                      lw.rel_proj_t != nil && pso_attention_t1_fused != nil && pso_attention_fp8_t1_fused != nil &&
                                      (start_pos + 1) < 512 && !(kv_int4 && !vc.is_local));
            bool use_fused_qr_transpose = (!use_fused_attn_t1 && !batched_seq && n_seq == 1 && t_seq >= 64 &&
                                           cfg.head_dim == 128 && pso_attn_prep_qr_transpose_half != nil &&
                                           (size_t)t_seq * q_dim * 2 <= b_moe_w2_out.length &&
                                           (vc.is_local ? (pso_attention_local_prefill64_bk64 != nil)
                                                        : (kv_int4 ? (pso_attention_int4_bms_prefill64_bk64 != nil)
                                                                   : (pso_attention_fp8_prefill64_bk64 != nil))));

            for (int b = 0; b < n_seq; ++b) {
                int s_id = batched_seq ? batch_slots[b] : slot_id;
                int pos_b = batched_seq ? batch_positions[b] : start_pos;
                size_t kv_slot_off = (size_t)s_id * (size_t)vc.cap * kv_dim * (vc.is_local ? 2 : 1);
                size_t tok_q_off = (size_t)b * (size_t)t_seq * q_dim * 2;
                size_t tok_r_off = (size_t)b * (size_t)t_seq * r_dim * 2;
                size_t tok_kv_off = (size_t)b * (size_t)t_seq * kv_dim * 2;

                if (!use_fused_attn_t1) {
                    AttnPrepQRParams qrp{
                        (uint32_t)pos_b, (uint32_t)t_seq, lw.is_local ? 1u : 0u,
                        (uint32_t)cfg.num_attention_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.d_rel,
                        cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                        cfg.log_scaling_n_floor, cfg.log_scaling_alpha
                    };
                    if (use_fused_qr_transpose) {
                        [enc setComputePipelineState:pso_attn_prep_qr_transpose_half];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:r_buf offset:r_base_off + tok_r_off atIndex:1];
                        [enc setBuffer:lw.q_clip_scale offset:0 atIndex:2];
                        [enc setBuffer:lw.rel_clip_scale offset:0 atIndex:3];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:4];
                        [enc setBytes:&qrp length:sizeof(qrp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 3) / 4), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_attn_prep_qr];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:r_buf offset:r_base_off + tok_r_off atIndex:1];
                        [enc setBuffer:lw.q_clip_scale offset:0 atIndex:2];
                        [enc setBuffer:lw.rel_clip_scale offset:0 atIndex:3];
                        [enc setBytes:&qrp length:sizeof(qrp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)t_seq, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
                sync_b();

                if (!fused_local_kv_prep) {
                    AttnPrepKVParams kvp{
                        (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, lw.is_local ? 1u : 0u,
                        (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim,
                        cfg.qk_l2_clip_threshold, cfg.rms_norm_eps
                    };
                    if (vc.is_local) {
                        [enc setComputePipelineState:pso_attn_prep_kv];
                        [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:0];
                        [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:1];
                        [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:2];
                        [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:3];
                        [enc setBytes:&kvp length:sizeof(kvp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, (uint32_t)t_seq, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (kv_int4) {
                        size_t bt_off = (size_t)s_id * (size_t)max_blocks_per_seq * sizeof(int32_t);
                        int first_aligned_pos = (pos_b + 15) & ~15;
                        int end_pos = pos_b + t_seq;
                        int first_sb_tok = first_aligned_pos - pos_b;
                        int num_sb = (end_pos >= first_aligned_pos) ? ((end_pos - first_aligned_pos) / 16) : 0;
                        int lead_n = std::min(t_seq, first_sb_tok);
                        if (lead_n > 0) {
                            AttnPrepKVParams lkvp = kvp;
                            lkvp.T = (uint32_t)lead_n;
                            [enc setComputePipelineState:pso_attn_prep_kv_int4_tok];
                            [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:0];
                            [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:1];
                            [enc setBuffer:vc.k_cache_int4 offset:0 atIndex:2];
                            [enc setBuffer:vc.v_cache_int4 offset:0 atIndex:3];
                            [enc setBuffer:vc.k_scale_int4 offset:0 atIndex:4];
                            [enc setBuffer:vc.v_scale_int4 offset:0 atIndex:5];
                            [enc setBuffer:vc.k_mu_int4 offset:0 atIndex:6];
                            [enc setBuffer:vc.v_mu_int4 offset:0 atIndex:7];
                            [enc setBuffer:vc.k_mu_scale offset:0 atIndex:8];
                            [enc setBuffer:vc.v_mu_scale offset:0 atIndex:9];
                            [enc setBytes:&lkvp length:sizeof(lkvp) atIndex:10];
                            [enc setBuffer:b_block_tables offset:bt_off atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, (uint32_t)lead_n, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                        if (num_sb > 0) {
                            AttnPrepKVInt4SealParams sp{
                                (uint32_t)pos_b, (uint32_t)first_sb_tok, (uint32_t)num_sb,
                                (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim,
                                cfg.qk_l2_clip_threshold, cfg.rms_norm_eps
                            };
                            [enc setComputePipelineState:pso_attn_prep_kv_int4_seal16];
                            [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:0];
                            [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:1];
                            [enc setBuffer:vc.k_cache_int4 offset:0 atIndex:2];
                            [enc setBuffer:vc.v_cache_int4 offset:0 atIndex:3];
                            [enc setBuffer:vc.k_scale_int4 offset:0 atIndex:4];
                            [enc setBuffer:vc.v_scale_int4 offset:0 atIndex:5];
                            [enc setBuffer:vc.k_mu_int4 offset:0 atIndex:6];
                            [enc setBuffer:vc.v_mu_int4 offset:0 atIndex:7];
                            [enc setBuffer:vc.k_mu_scale offset:0 atIndex:8];
                            [enc setBuffer:vc.v_mu_scale offset:0 atIndex:9];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:10];
                            [enc setBuffer:b_block_tables offset:bt_off atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, (uint32_t)num_sb, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        int tail_start = first_sb_tok + num_sb * 16;
                        int tail_n = t_seq - tail_start;
                        if (tail_n > 0) {
                            AttnPrepKVParams tkvp = kvp;
                            tkvp.start_pos = (uint32_t)(pos_b + tail_start);
                            tkvp.T = (uint32_t)tail_n;
                            size_t tail_off = tok_kv_off + (size_t)tail_start * kv_dim * 2;
                            [enc setComputePipelineState:pso_attn_prep_kv_int4_tok];
                            [enc setBuffer:b_K_conv offset:tail_off atIndex:0];
                            [enc setBuffer:b_V_conv offset:tail_off atIndex:1];
                            [enc setBuffer:vc.k_cache_int4 offset:0 atIndex:2];
                            [enc setBuffer:vc.v_cache_int4 offset:0 atIndex:3];
                            [enc setBuffer:vc.k_scale_int4 offset:0 atIndex:4];
                            [enc setBuffer:vc.v_scale_int4 offset:0 atIndex:5];
                            [enc setBuffer:vc.k_mu_int4 offset:0 atIndex:6];
                            [enc setBuffer:vc.v_mu_int4 offset:0 atIndex:7];
                            [enc setBuffer:vc.k_mu_scale offset:0 atIndex:8];
                            [enc setBuffer:vc.v_mu_scale offset:0 atIndex:9];
                            [enc setBytes:&tkvp length:sizeof(tkvp) atIndex:10];
                            [enc setBuffer:b_block_tables offset:bt_off atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, (uint32_t)tail_n, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                    } else {
                        size_t bt_off = (size_t)s_id * (size_t)max_blocks_per_seq * sizeof(int32_t);
                        [enc setComputePipelineState:pso_attn_prep_kv_fp8];
                        [enc setBuffer:b_K_conv offset:tok_kv_off atIndex:0];
                        [enc setBuffer:b_V_conv offset:tok_kv_off atIndex:1];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:2];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:3];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:4];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:5];
                        [enc setBytes:&kvp length:sizeof(kvp) atIndex:6];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, (uint32_t)t_seq, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
            }

            if (!use_fused_attn_t1) {
                RelMatmulParams rmp{(uint32_t)(T * cfg.num_attention_heads), (uint32_t)cfg.d_rel, (uint32_t)cfg.rel_extent};
                if (direct_t1_split && pso_rel_matmul_t1) {
                    uint32_t active_ext = std::min((uint32_t)cfg.rel_extent, (uint32_t)(start_pos + 1));
                    RelMatmulT1Params rtp{rmp.M, rmp.d_rel, active_ext, (uint32_t)cfg.rel_extent};
                    [enc setComputePipelineState:pso_rel_matmul_t1];
                    [enc setBuffer:r_buf offset:r_base_off atIndex:0];
                    [enc setBuffer:lw.rel_proj offset:0 atIndex:1];
                    [enc setBuffer:b_rel_logits offset:0 atIndex:2];
                    [enc setBytes:&rtp length:sizeof(rtp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(active_ext, rtp.M, 1)
                        threadsPerThreadgroup:MTLSizeMake(std::min(64u, active_ext), 4, 1)];
                } else if (rmp.M >= 128u && pso_rel_matmul_tiled128) {
                    [enc setComputePipelineState:pso_rel_matmul_tiled128];
                    [enc setBuffer:r_buf offset:r_base_off atIndex:0];
                    [enc setBuffer:lw.rel_proj offset:0 atIndex:1];
                    [enc setBuffer:b_rel_logits offset:0 atIndex:2];
                    [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)cfg.rel_extent + 63u) / 64u, (rmp.M + 127u) / 128u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (rmp.M >= 32u && (pso_attention_local_prefill32 || cfg.d_rel == 32)) {
                    [enc setComputePipelineState:pso_rel_matmul_tiled];
                    [enc setBuffer:r_buf offset:r_base_off atIndex:0];
                    [enc setBuffer:lw.rel_proj offset:0 atIndex:1];
                    [enc setBuffer:b_rel_logits offset:0 atIndex:2];
                    [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
                    uint32_t tile_r = pso_attention_local_prefill32 ? 64u : 32u;
                    [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)cfg.rel_extent + tile_r - 1u) / tile_r, (rmp.M + tile_r - 1u) / tile_r, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_rel_matmul];
                    [enc setBuffer:r_buf offset:r_base_off atIndex:0];
                    [enc setBuffer:lw.rel_proj offset:0 atIndex:1];
                    [enc setBuffer:b_rel_logits offset:0 atIndex:2];
                    [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((uint32_t)cfg.rel_extent, rmp.M, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }
                sync_b();
            } else if (!fused_local_kv_prep) {
                sync_b();
            }

            bool did_batched_mpp_attn = false;
            if (!use_fused_attn_t1 && n_seq >= 1 && n_seq <= (t_seq == 1 ? 64 : 8) &&
                ((t_seq == 1 && n_seq >= 2) || (kv_int4 && !vc.is_local ? (t_seq >= 1 && t_seq <= 8) : (t_seq >= 2 && t_seq <= 8))) &&
                cfg.head_dim == 128 && (cfg.num_attention_heads % cfg.num_key_value_heads) == 0 &&
                (t_seq * (cfg.num_attention_heads / cfg.num_key_value_heads)) <= 32 &&
                pso_attention_fp8_reduce_batched != nil &&
                (vc.is_local ? (pso_attention_local_verify_mpp_splitk != nil)
                             : (kv_int4 ? (pso_attention_int4_bms_verify_mpp_splitk != nil)
                                        : (pso_attention_fp8_verify_mpp_splitk != nil && (n_seq > 1 || (start_pos + t_seq) >= 512))))) {
                uint32_t max_k_span = 0u;
                AttnBatchSplitKParams bskp{};
                bskp.T = (uint32_t)t_seq;
                bskp.cache_cap = (uint32_t)vc.cap;
                bskp.is_local = vc.is_local ? 1u : 0u;
                bskp.window_size = (uint32_t)cfg.sliding_window_size;
                bskp.n_heads = (uint32_t)cfg.num_attention_heads;
                bskp.n_kv_heads = (uint32_t)cfg.num_key_value_heads;
                bskp.head_dim = (uint32_t)cfg.head_dim;
                bskp.rel_extent = (uint32_t)cfg.rel_extent;
                bskp.n_seq = (uint32_t)n_seq;
                bskp.max_blocks_per_seq = (uint32_t)max_blocks_per_seq;
                for (int b = 0; b < n_seq; ++b) {
                    int s_id = batched_seq ? batch_slots[b] : slot_id;
                    int pos_b = batched_seq ? batch_positions[b] : start_pos;
                    bskp.slots[b] = (uint32_t)s_id;
                    bskp.positions[b] = (uint32_t)pos_b;
                    uint32_t span = vc.is_local
                        ? ((uint32_t)(pos_b + t_seq) - ((pos_b + 1 > cfg.sliding_window_size) ? (uint32_t)(pos_b + 1 - cfg.sliding_window_size) : 0u))
                        : (uint32_t)(pos_b + t_seq);
                    if (span > max_k_span) max_k_span = span;
                }
                uint32_t max_sp = (t_seq == 1 && n_seq > 8)
                    ? std::max(1u, std::min(32u, 2048u / (uint32_t)n_seq))
                    : ((n_seq == 1) ? 64u : 32u);
                uint32_t num_splits = vc.is_local
                    ? std::min(std::min(16u, max_sp), std::max(1u, (max_k_span + 127u) / 128u))
                    : std::min(max_sp, std::max((n_seq == 1 ? (max_k_span >= 512u ? 8u : 1u) : (n_seq >= 16 ? 1u : 4u)), max_k_span / 256u));
                bskp.num_splits = num_splits;

                if (vc.is_local) {
                    [enc setComputePipelineState:pso_attention_local_verify_mpp_splitk];
                    [enc setBuffer:q_buf offset:q_base_off atIndex:0];
                    [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                    [enc setBuffer:vc.v_cache offset:0 atIndex:2];
                    [enc setBuffer:b_rel_logits offset:0 atIndex:3];
                    [enc setBuffer:b_attn_split_ml offset:0 atIndex:4];
                    [enc setBuffer:b_attn_split_acc offset:0 atIndex:5];
                    [enc setBytes:&bskp length:sizeof(bskp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, num_splits, (uint32_t)n_seq)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (kv_int4) {
                    [enc setComputePipelineState:pso_attention_int4_bms_verify_mpp_splitk];
                    [enc setBuffer:q_buf offset:q_base_off atIndex:0];
                    [enc setBuffer:vc.k_cache_int4 offset:0 atIndex:1];
                    [enc setBuffer:vc.v_cache_int4 offset:0 atIndex:2];
                    [enc setBuffer:vc.k_scale_int4 offset:0 atIndex:3];
                    [enc setBuffer:vc.v_scale_int4 offset:0 atIndex:4];
                    [enc setBuffer:vc.k_mu_int4 offset:0 atIndex:5];
                    [enc setBuffer:vc.v_mu_int4 offset:0 atIndex:6];
                    [enc setBuffer:vc.k_mu_scale offset:0 atIndex:7];
                    [enc setBuffer:vc.v_mu_scale offset:0 atIndex:8];
                    [enc setBuffer:b_rel_logits offset:0 atIndex:9];
                    [enc setBuffer:b_attn_split_ml offset:0 atIndex:10];
                    [enc setBuffer:b_attn_split_acc offset:0 atIndex:11];
                    [enc setBytes:&bskp length:sizeof(bskp) atIndex:12];
                    [enc setBuffer:b_block_tables offset:0 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, num_splits, (uint32_t)n_seq)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_attention_fp8_verify_mpp_splitk];
                    [enc setBuffer:q_buf offset:q_base_off atIndex:0];
                    [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:1];
                    [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:2];
                    [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:3];
                    [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:4];
                    [enc setBuffer:b_rel_logits offset:0 atIndex:5];
                    [enc setBuffer:b_attn_split_ml offset:0 atIndex:6];
                    [enc setBuffer:b_attn_split_acc offset:0 atIndex:7];
                    [enc setBytes:&bskp length:sizeof(bskp) atIndex:8];
                    [enc setBuffer:b_block_tables offset:0 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, num_splits, (uint32_t)n_seq)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                sync_b();

                [enc setComputePipelineState:pso_attention_fp8_reduce_batched];
                [enc setBuffer:b_attn_split_ml offset:0 atIndex:0];
                [enc setBuffer:b_attn_split_acc offset:0 atIndex:1];
                [enc setBuffer:gate_buf offset:gate_base_off atIndex:2];
                [enc setBuffer:sink_buf offset:sink_base_off atIndex:3];
                [enc setBuffer:b_attn_raw offset:0 atIndex:4];
                [enc setBytes:&bskp length:sizeof(bskp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)t_seq, (uint32_t)n_seq)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                did_batched_mpp_attn = true;
            }

            for (int b = 0; !did_batched_mpp_attn && b < n_seq; ++b) {
                int s_id = batched_seq ? batch_slots[b] : slot_id;
                int pos_b = batched_seq ? batch_positions[b] : start_pos;
                size_t kv_slot_off = (size_t)s_id * (size_t)vc.cap * kv_dim * (vc.is_local ? 2 : 1);
                size_t tok_q_off = (size_t)b * (size_t)t_seq * q_dim * 2;
                size_t tok_rel_off = (size_t)b * (size_t)t_seq * (size_t)cfg.num_attention_heads * (size_t)cfg.rel_extent * 2;
                size_t tok_sink_off = (size_t)b * (size_t)t_seq * (size_t)cfg.num_attention_heads * 2;

                if (vc.is_local) {
                    AttnParams ap{
                        (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, 1u,
                        (uint32_t)cfg.sliding_window_size, (uint32_t)cfg.num_attention_heads,
                        (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.rel_extent
                    };
                    if (t_seq >= 64 && pso_attention_local_prefill64_bk64 && pso_q_transpose_half &&
                        (size_t)t_seq * q_dim * 2 <= b_moe_w2_out.length && (cfg.head_dim == 128)) {
                        if (!use_fused_qr_transpose) {
                            QTransposeParams qtp{(uint32_t)t_seq, (uint32_t)cfg.num_attention_heads, (uint32_t)cfg.head_dim};
                            [enc setComputePipelineState:pso_q_transpose_half];
                            [enc setBuffer:b_Q offset:tok_q_off atIndex:0];
                            [enc setBuffer:b_moe_w2_out offset:0 atIndex:1];
                            [enc setBytes:&qtp length:sizeof(qtp) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake((uint32_t)(cfg.head_dim / 4), (uint32_t)cfg.num_attention_heads, (uint32_t)t_seq)
                                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        }

                        [enc setComputePipelineState:pso_attention_local_prefill64_bk64];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:0];
                        [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:1];
                        [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:2];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:3];
                        [enc setBuffer:b_gate offset:tok_q_off atIndex:4];
                        [enc setBuffer:b_sinks offset:tok_sink_off atIndex:5];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 63) / 64), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (t_seq >= 64 && pso_attention_local_prefill64) {
                        [enc setComputePipelineState:pso_attention_local_prefill64];
                        [enc setBuffer:b_Q offset:tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:1];
                        [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:2];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:3];
                        [enc setBuffer:b_gate offset:tok_q_off atIndex:4];
                        [enc setBuffer:b_sinks offset:tok_sink_off atIndex:5];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 63) / 64), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (t_seq >= 32 && pso_attention_local_prefill32) {
                        [enc setComputePipelineState:pso_attention_local_prefill32];
                        [enc setBuffer:b_Q offset:tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:1];
                        [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:2];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:3];
                        [enc setBuffer:b_gate offset:tok_q_off atIndex:4];
                        [enc setBuffer:b_sinks offset:tok_sink_off atIndex:5];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 31) / 32), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (t_seq >= 16) {
                        [enc setComputePipelineState:pso_attention_local_prefill];
                        [enc setBuffer:b_Q offset:tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:1];
                        [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:2];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:3];
                        [enc setBuffer:b_gate offset:tok_q_off atIndex:4];
                        [enc setBuffer:b_sinks offset:tok_sink_off atIndex:5];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 15) / 16), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (use_fused_attn_t1) {
                        AttnFusedT1Params fp{
                            (uint32_t)pos_b, (uint32_t)vc.cap, 1u, (uint32_t)cfg.sliding_window_size,
                            (uint32_t)cfg.num_attention_heads, (uint32_t)cfg.num_key_value_heads,
                            (uint32_t)cfg.head_dim, (uint32_t)cfg.d_rel, (uint32_t)cfg.rel_extent,
                            cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                            cfg.log_scaling_n_floor, cfg.log_scaling_alpha
                        };
                        [enc setComputePipelineState:pso_attention_t1_fused];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:r_buf offset:r_base_off atIndex:1];
                        [enc setBuffer:lw.q_clip_scale offset:0 atIndex:2];
                        [enc setBuffer:lw.rel_clip_scale offset:0 atIndex:3];
                        [enc setBuffer:lw.rel_proj_t offset:0 atIndex:4];
                        [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:5];
                        [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:6];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:7];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:8];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:9];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (t_seq == 1 && cfg.head_dim == 128 && pso_attention_t1) {
                        [enc setComputePipelineState:pso_attention_t1];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:1];
                        [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:2];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:3];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:4];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:5];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if ((t_seq >= 2 || pos_b >= 512) && t_seq <= 8 && cfg.head_dim == 128 &&
                               (cfg.num_attention_heads % cfg.num_key_value_heads) == 0 &&
                               (cfg.num_attention_heads / cfg.num_key_value_heads) <= 4 &&
                               pso_attention_local_verify_shared_splitk != nil) {
                        uint32_t k_start_min = (pos_b + 1 > cfg.sliding_window_size) ? (uint32_t)(pos_b + 1 - cfg.sliding_window_size) : 0u;
                        uint32_t total_k = (uint32_t)(pos_b + t_seq) - k_start_min;
                        uint32_t num_splits = std::min(16u, std::max(1u, (total_k + 127u) / 128u));
                        AttnSplitKParams skp{
                            (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, 1u,
                            (uint32_t)cfg.sliding_window_size, (uint32_t)cfg.num_attention_heads,
                            (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim,
                            (uint32_t)cfg.rel_extent, num_splits
                        };
                        [enc setComputePipelineState:pso_attention_local_verify_shared_splitk];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:1];
                        [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:2];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:3];
                        [enc setBuffer:b_attn_split_ml offset:0 atIndex:4];
                        [enc setBuffer:b_attn_split_acc offset:0 atIndex:5];
                        [enc setBytes:&skp length:sizeof(skp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, num_splits, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        sync_b();

                        [enc setComputePipelineState:pso_attention_fp8_reduce];
                        [enc setBuffer:b_attn_split_ml offset:0 atIndex:0];
                        [enc setBuffer:b_attn_split_acc offset:0 atIndex:1];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:2];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:3];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:4];
                        [enc setBytes:&skp length:sizeof(skp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)t_seq, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_attention];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache offset:kv_slot_off atIndex:1];
                        [enc setBuffer:vc.v_cache offset:kv_slot_off atIndex:2];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:3];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:4];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:5];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)t_seq, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                } else if (kv_int4) {
                    size_t bt_off = (size_t)s_id * (size_t)max_blocks_per_seq * sizeof(int32_t);
                    if (t_seq <= 8) {
                        uint32_t k_end = (uint32_t)(pos_b + t_seq);
                        uint32_t num_splits = std::min(64u, std::max(k_end >= 512u ? 8u : 1u, k_end / 256u));
                        AttnSplitKParams skp{
                            (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, 0u,
                            (uint32_t)cfg.sliding_window_size, (uint32_t)cfg.num_attention_heads,
                            (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim,
                            (uint32_t)cfg.rel_extent, num_splits
                        };
                        [enc setComputePipelineState:pso_attention_int4_bms_verify_shared_splitk];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_int4 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_int4 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_int4 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_int4 offset:0 atIndex:4];
                        [enc setBuffer:vc.k_mu_int4 offset:0 atIndex:5];
                        [enc setBuffer:vc.v_mu_int4 offset:0 atIndex:6];
                        [enc setBuffer:vc.k_mu_scale offset:0 atIndex:7];
                        [enc setBuffer:vc.v_mu_scale offset:0 atIndex:8];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:9];
                        [enc setBuffer:b_attn_split_ml offset:0 atIndex:10];
                        [enc setBuffer:b_attn_split_acc offset:0 atIndex:11];
                        [enc setBytes:&skp length:sizeof(skp) atIndex:12];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:13];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, num_splits, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        sync_b();

                        [enc setComputePipelineState:pso_attention_fp8_reduce];
                        [enc setBuffer:b_attn_split_ml offset:0 atIndex:0];
                        [enc setBuffer:b_attn_split_acc offset:0 atIndex:1];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:2];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:3];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:4];
                        [enc setBytes:&skp length:sizeof(skp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)t_seq, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (t_seq >= 64 && pso_attention_int4_bms_prefill64_bk64 && pso_q_transpose_half &&
                               (size_t)t_seq * q_dim * 2 <= b_moe_w2_out.length && cfg.head_dim == 128) {
                        if (!use_fused_qr_transpose) {
                            QTransposeParams qtp{(uint32_t)t_seq, (uint32_t)cfg.num_attention_heads, (uint32_t)cfg.head_dim};
                            [enc setComputePipelineState:pso_q_transpose_half];
                            [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                            [enc setBuffer:b_moe_w2_out offset:0 atIndex:1];
                            [enc setBytes:&qtp length:sizeof(qtp) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake((uint32_t)(cfg.head_dim / 4), (uint32_t)cfg.num_attention_heads, (uint32_t)t_seq)
                                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            sync_b();
                        }
                        AttnParams ap{
                            (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, 0u,
                            (uint32_t)cfg.sliding_window_size, (uint32_t)cfg.num_attention_heads,
                            (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.rel_extent
                        };
                        [enc setComputePipelineState:pso_attention_int4_bms_prefill64_bk64];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:0];
                        [enc setBuffer:vc.k_cache_int4 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_int4 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_int4 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_int4 offset:0 atIndex:4];
                        [enc setBuffer:vc.k_mu_int4 offset:0 atIndex:5];
                        [enc setBuffer:vc.v_mu_int4 offset:0 atIndex:6];
                        [enc setBuffer:vc.k_mu_scale offset:0 atIndex:7];
                        [enc setBuffer:vc.v_mu_scale offset:0 atIndex:8];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:9];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:10];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:11];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:12];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:13];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:14];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 63) / 64), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (t_seq >= 16 && pso_attention_int4_bms_prefill4 && cfg.head_dim == 128) {
                        AttnParams ap{
                            (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, 0u,
                            (uint32_t)cfg.sliding_window_size, (uint32_t)cfg.num_attention_heads,
                            (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.rel_extent
                        };
                        [enc setComputePipelineState:pso_attention_int4_bms_prefill4];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_int4 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_int4 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_int4 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_int4 offset:0 atIndex:4];
                        [enc setBuffer:vc.k_mu_int4 offset:0 atIndex:5];
                        [enc setBuffer:vc.v_mu_int4 offset:0 atIndex:6];
                        [enc setBuffer:vc.k_mu_scale offset:0 atIndex:7];
                        [enc setBuffer:vc.v_mu_scale offset:0 atIndex:8];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:9];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:10];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:11];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:12];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:13];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:14];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 15) / 16), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        AttnParams ap{
                            (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, 0u,
                            (uint32_t)cfg.sliding_window_size, (uint32_t)cfg.num_attention_heads,
                            (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.rel_extent
                        };
                        [enc setComputePipelineState:pso_attention_int4_bms_prefill];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_int4 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_int4 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_int4 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_int4 offset:0 atIndex:4];
                        [enc setBuffer:vc.k_mu_int4 offset:0 atIndex:5];
                        [enc setBuffer:vc.v_mu_int4 offset:0 atIndex:6];
                        [enc setBuffer:vc.k_mu_scale offset:0 atIndex:7];
                        [enc setBuffer:vc.v_mu_scale offset:0 atIndex:8];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:9];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:10];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:11];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:12];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:13];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:14];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, (uint32_t)((t_seq + 7) / 8), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else if (t_seq <= 8 && (pos_b + t_seq) >= 512) {
                    size_t bt_off = (size_t)s_id * (size_t)max_blocks_per_seq * sizeof(int32_t);
                    uint32_t k_end = (uint32_t)(pos_b + t_seq);
                    bool use_shared_fp8 = (cfg.head_dim == 128 &&
                                           (cfg.num_attention_heads % cfg.num_key_value_heads) == 0 &&
                                           (cfg.num_attention_heads / cfg.num_key_value_heads) <= 4 &&
                                           pso_attention_fp8_verify_shared_splitk != nil);
                    uint32_t num_splits = use_shared_fp8
                        ? std::min(64u, std::max(8u, k_end / 256u))
                        : std::min(64u, std::max(4u, k_end / 512u));
                    AttnSplitKParams skp{
                        (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, 0u,
                        (uint32_t)cfg.sliding_window_size, (uint32_t)cfg.num_attention_heads,
                        (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim,
                        (uint32_t)cfg.rel_extent, num_splits
                    };
                    if (use_shared_fp8) {
                        [enc setComputePipelineState:pso_attention_fp8_verify_shared_splitk];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:4];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:5];
                        [enc setBuffer:b_attn_split_ml offset:0 atIndex:6];
                        [enc setBuffer:b_attn_split_acc offset:0 atIndex:7];
                        [enc setBytes:&skp length:sizeof(skp) atIndex:8];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_key_value_heads, num_splits, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_attention_fp8_splitk];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:4];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:5];
                        [enc setBuffer:b_attn_split_ml offset:0 atIndex:6];
                        [enc setBuffer:b_attn_split_acc offset:0 atIndex:7];
                        [enc setBytes:&skp length:sizeof(skp) atIndex:8];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)t_seq, num_splits)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    sync_b();

                    [enc setComputePipelineState:pso_attention_fp8_reduce];
                    [enc setBuffer:b_attn_split_ml offset:0 atIndex:0];
                    [enc setBuffer:b_attn_split_acc offset:0 atIndex:1];
                    [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:2];
                    [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:3];
                    [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:4];
                    [enc setBytes:&skp length:sizeof(skp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)t_seq, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if (t_seq >= 16) {
                    size_t bt_off = (size_t)s_id * (size_t)max_blocks_per_seq * sizeof(int32_t);
                    AttnParams ap{
                        (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, 0u,
                        (uint32_t)cfg.sliding_window_size, (uint32_t)cfg.num_attention_heads,
                        (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.rel_extent
                    };
                    if (t_seq >= 64 && pso_attention_fp8_prefill64_bk64 && pso_q_transpose_half &&
                        (size_t)t_seq * q_dim * 2 <= b_moe_w2_out.length && (cfg.head_dim == 128)) {
                        if (!use_fused_qr_transpose) {
                            QTransposeParams qtp{(uint32_t)t_seq, (uint32_t)cfg.num_attention_heads, (uint32_t)cfg.head_dim};
                            [enc setComputePipelineState:pso_q_transpose_half];
                            [enc setBuffer:b_Q offset:tok_q_off atIndex:0];
                            [enc setBuffer:b_moe_w2_out offset:0 atIndex:1];
                            [enc setBytes:&qtp length:sizeof(qtp) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake((uint32_t)(cfg.head_dim / 4), (uint32_t)cfg.num_attention_heads, (uint32_t)t_seq)
                                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        }

                        [enc setComputePipelineState:pso_attention_fp8_prefill64_bk64];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:0];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:4];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:5];
                        [enc setBuffer:b_gate offset:tok_q_off atIndex:6];
                        [enc setBuffer:b_sinks offset:tok_sink_off atIndex:7];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:8];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 63) / 64), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (t_seq >= 64 && pso_attention_fp8_prefill64) {
                        [enc setComputePipelineState:pso_attention_fp8_prefill64];
                        [enc setBuffer:b_Q offset:tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:4];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:5];
                        [enc setBuffer:b_gate offset:tok_q_off atIndex:6];
                        [enc setBuffer:b_sinks offset:tok_sink_off atIndex:7];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:8];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 63) / 64), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (t_seq >= 32 && pso_attention_fp8_prefill32) {
                        [enc setComputePipelineState:pso_attention_fp8_prefill32];
                        [enc setBuffer:b_Q offset:tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:4];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:5];
                        [enc setBuffer:b_gate offset:tok_q_off atIndex:6];
                        [enc setBuffer:b_sinks offset:tok_sink_off atIndex:7];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:8];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 31) / 32), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_attention_fp8_prefill4];
                        [enc setBuffer:b_Q offset:tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:4];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:5];
                        [enc setBuffer:b_gate offset:tok_q_off atIndex:6];
                        [enc setBuffer:b_sinks offset:tok_sink_off atIndex:7];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:8];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)((t_seq + 15) / 16), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    size_t bt_off = (size_t)s_id * (size_t)max_blocks_per_seq * sizeof(int32_t);
                    AttnParams ap{
                        (uint32_t)pos_b, (uint32_t)t_seq, (uint32_t)vc.cap, 0u,
                        (uint32_t)cfg.sliding_window_size, (uint32_t)cfg.num_attention_heads,
                        (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.rel_extent
                    };
                    if (use_fused_attn_t1) {
                        AttnFusedT1Params fp{
                            (uint32_t)pos_b, (uint32_t)vc.cap, 0u, (uint32_t)cfg.sliding_window_size,
                            (uint32_t)cfg.num_attention_heads, (uint32_t)cfg.num_key_value_heads,
                            (uint32_t)cfg.head_dim, (uint32_t)cfg.d_rel, (uint32_t)cfg.rel_extent,
                            cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                            cfg.log_scaling_n_floor, cfg.log_scaling_alpha
                        };
                        [enc setComputePipelineState:pso_attention_fp8_t1_fused];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:r_buf offset:r_base_off atIndex:1];
                        [enc setBuffer:lw.q_clip_scale offset:0 atIndex:2];
                        [enc setBuffer:lw.rel_clip_scale offset:0 atIndex:3];
                        [enc setBuffer:lw.rel_proj_t offset:0 atIndex:4];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:5];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:6];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:7];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:8];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:9];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:10];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:11];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:12];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:13];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (t_seq == 1 && cfg.head_dim == 128 && pso_attention_fp8_t1) {
                        [enc setComputePipelineState:pso_attention_fp8_t1];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:4];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:5];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:6];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:7];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:8];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_attention_fp8];
                        [enc setBuffer:q_buf offset:q_base_off + tok_q_off atIndex:0];
                        [enc setBuffer:vc.k_cache_fp8 offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache_fp8 offset:0 atIndex:2];
                        [enc setBuffer:vc.k_scale_fp8 offset:0 atIndex:3];
                        [enc setBuffer:vc.v_scale_fp8 offset:0 atIndex:4];
                        [enc setBuffer:b_rel_logits offset:tok_rel_off atIndex:5];
                        [enc setBuffer:gate_buf offset:gate_base_off + tok_q_off atIndex:6];
                        [enc setBuffer:sink_buf offset:sink_base_off + tok_sink_off atIndex:7];
                        [enc setBuffer:b_attn_raw offset:tok_q_off atIndex:8];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        [enc setBuffer:b_block_tables offset:bt_off atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.num_attention_heads, (uint32_t)t_seq, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
            }
            sync_b();
            flush_stage(prof_attn_sconv_ms);

            bool fused_wo_sconv = (direct_t1_split && !save_conv_snaps && pso_fp8_gemv_sconv_t1 != nil && (q_dim & 3u) == 0u);
            if (fused_wo_sconv) {
                size_t d_cs_off = (size_t)slot_id * 3 * D * 2;
                GemvParams gp{1u, D, q_dim, 0u};
                [enc setComputePipelineState:pso_fp8_gemv_sconv_t1];
                [enc setBuffer:b_attn_raw offset:0 atIndex:0];
                [enc setBuffer:lw.wo_fp8 offset:0 atIndex:1];
                [enc setBuffer:lw.wo_sc offset:0 atIndex:2];
                [enc setBuffer:lw.attn_sconv_w offset:0 atIndex:3];
                [enc setBuffer:vc.attn_conv_state offset:d_cs_off atIndex:4];
                [enc setBuffer:b_attn_out offset:0 atIndex:5];
                [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                sync_b();
                flush_stage(prof_dense_proj_ms);
            } else {
                if (T <= 8 || save_conv_snaps || !lw.wo) {
                    if (T >= 9 && (q_dim & 63u) == 0u && pso_fp8_gemm_mpp64 != nil) {
                        encode_linear_fp8(enc, b_attn_raw, 0, lw.wo_fp8, 0, lw.wo_sc, 0,
                                          b_attn_proj, 0, nil, 0, (uint32_t)T, D, q_dim, false);
                    } else {
                        for (int off = 0; off < T; off += 8) {
                            uint32_t ch = (uint32_t)std::min(8, T - off);
                            encode_linear_fp8(enc, b_attn_raw, (size_t)off * q_dim * 2, lw.wo_fp8, 0, lw.wo_sc, 0,
                                              b_attn_proj, (size_t)off * D * 2, nil, 0, ch, D, q_dim, false);
                        }
                    }
                } else {
                    encode_linear_bf16(enc, b_attn_raw, 0, lw.wo, 0, b_attn_proj, 0, nil, 0, (uint32_t)T, D, q_dim, false);
                }
                sync_b();
                flush_stage(prof_dense_proj_ms);

                if (batched_seq && n_seq >= 2 && n_seq <= 64 && t_seq == 1 && !save_conv_snaps && pso_sconv_static_batched_t1 != nil) {
                    SconvStaticBatchedT1Params bp{};
                    bp.n_seq = (uint32_t)n_seq;
                    bp.C = D;
                    for (int b = 0; b < n_seq; ++b) bp.slots[b] = (uint32_t)batch_slots[b];
                    [enc setComputePipelineState:pso_sconv_static_batched_t1];
                    [enc setBuffer:b_attn_proj offset:0 atIndex:0];
                    [enc setBuffer:lw.attn_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:vc.attn_conv_state offset:0 atIndex:2];
                    [enc setBuffer:b_attn_out offset:0 atIndex:3];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(D, (uint32_t)n_seq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                for (int b = 0; b < n_seq; ++b) {
                    int s_id = batched_seq ? batch_slots[b] : slot_id;
                    size_t d_cs_off = (size_t)s_id * 3 * D * 2;
                    size_t d_snap_off = (size_t)s_id * 8 * 3 * D * 2;
                    size_t tok_d_off = (size_t)b * (size_t)t_seq * D * 2;
                    SconvStaticParams sp{(uint32_t)t_seq, D, snap_flag};
                    if (t_seq >= 16 && !save_conv_snaps) {
                        if ((D & 3u) == 0u) {
                            uint32_t tg_t = ((uint32_t)t_seq + 15u) / 16u;
                            [enc setComputePipelineState:pso_sconv_static_prefill_vec4];
                            [enc setBuffer:b_attn_proj offset:tok_d_off atIndex:0];
                            [enc setBuffer:lw.attn_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:vc.attn_conv_state offset:d_cs_off atIndex:2];
                            [enc setBuffer:b_attn_out offset:tok_d_off atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(D / 4u, tg_t, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        } else {
                            [enc setComputePipelineState:pso_sconv_static_prefill];
                            [enc setBuffer:b_attn_proj offset:tok_d_off atIndex:0];
                            [enc setBuffer:lw.attn_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:vc.attn_conv_state offset:d_cs_off atIndex:2];
                            [enc setBuffer:b_attn_out offset:tok_d_off atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(D, (uint32_t)t_seq, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }

                        [enc setComputePipelineState:pso_sconv_update_state];
                        [enc setBuffer:b_attn_proj offset:tok_d_off atIndex:0];
                        [enc setBuffer:vc.attn_conv_state offset:d_cs_off atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_sconv_static];
                        [enc setBuffer:b_attn_proj offset:tok_d_off atIndex:0];
                        [enc setBuffer:lw.attn_sconv_w offset:0 atIndex:1];
                        [enc setBuffer:vc.attn_conv_state offset:d_cs_off atIndex:2];
                        [enc setBuffer:b_attn_out offset:tok_d_off atIndex:3];
                        [enc setBuffer:(save_conv_snaps ? vc.attn_conv_snap : b_dummy) offset:(save_conv_snaps ? d_snap_off : 0) atIndex:4];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                sync_b();
                }
                flush_stage(prof_attn_sconv_ms);
            }

            bool first = (i % cfg.n_layers_per_attn_res_block == 0);
            uint32_t mlp_n_stack = (uint32_t)(num_blocks + (first ? 1 : 0));
            id<MTLBuffer> mlp_last = first ? b_attn_out : b_stack;
            size_t mlp_last_off = first ? 0 : partial_off;
            id<MTLBuffer> mlp_add = first ? nil : b_attn_out;

            if (looped) {
                encode_attn_res(enc, b_stack, mlp_n_stack, stack_stride,
                                mlp_last, mlp_last_off, mlp_add, 0,
                                mlp_queries[i], 0, 1,
                                nil, 0, nil, 0, b_fp32_mix, 0,
                                (uint32_t)T, D, cfg.rms_norm_eps);
                sync_b();
                encode_controller(enc, lw, 3, b_fp32_mix, 0, b_messages, (size_t)3 * T * D * sizeof(float),
                                  lw.mlp_norm, 0, b_mlp_in, 0, (uint32_t)T, D, (uint32_t)cfg.loop_gate_rank, cfg.rms_norm_eps, concurrent_t1);
                sync_b();
            } else {
                encode_attn_res(enc, b_stack, mlp_n_stack, stack_stride,
                                mlp_last, mlp_last_off, mlp_add, 0,
                                mlp_queries[i], 0, 1,
                                lw.mlp_norm, 0, b_mlp_in, 0, nil, 0,
                                (uint32_t)T, D, cfg.rms_norm_eps);
                sync_b();
            }
            flush_stage(prof_attn_res_ctrl_ms);
            if (capture_imatrix) {
                [enc endEncoding];
                commit_and_wait(cb);
                const uint16_t* mp_ptr = static_cast<const uint16_t*>(b_mlp_in.contents);
                double* acc = imatrix_sq.data() + (size_t)i * D;
                for (int t = 0; t < T; ++t) {
                    const uint16_t* row = mp_ptr + (size_t)t * D;
                    for (uint32_t d = 0; d < D; ++d) {
                        double val = (double)bf16_bits_to_f32(row[d]);
                        acc[d] += val * val;
                    }
                }
                if (v == 0) imatrix_tokens += T;
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }

            {
                RouterParams rp{(uint32_t)T, D, (uint32_t)cfg.n_routed_experts, (uint32_t)cfg.num_experts_per_tok, cfg.route_scale};
                if (T >= 32 && pso_router_logits_mpp) {
                    [enc setComputePipelineState:pso_router_logits_mpp];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:lw.gate_weight offset:0 atIndex:1];
                    [enc setBuffer:b_router_logits offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((rp.E + 63u) / 64u, ((uint32_t)T + 63u) / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_router_logits];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:lw.gate_weight offset:0 atIndex:1];
                    [enc setBuffer:b_router_logits offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(rp.E, (uint32_t)T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                sync_b();

                if (cur_prune_k > 0u && cur_prune_k < rp.K && cur_prune_limit > 0u && pso_router_topk_prune) {
                    RouterPruneParams rpp{rp.T, rp.D, rp.E, rp.K, rp.route_scale, cur_prune_k, cur_prune_limit};
                    [enc setComputePipelineState:pso_router_topk_prune];
                    [enc setBuffer:b_router_logits offset:0 atIndex:0];
                    [enc setBuffer:lw.gate_bias offset:0 atIndex:1];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:2];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:3];
                    [enc setBytes:&rpp length:sizeof(rpp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_router_topk];
                    [enc setBuffer:b_router_logits offset:0 atIndex:0];
                    [enc setBuffer:lw.gate_bias offset:0 atIndex:1];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:2];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:3];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                sync_b();
            }
            flush_stage(prof_router_ms);

            bool fused_moe_w2_sconv = false;
            {
                MoeParams mp{(uint32_t)T, D, (uint32_t)cfg.intermediate_size, (uint32_t)cfg.num_experts_per_tok,
                             cfg.mlp_gate_softcap, cfg.mlp_up_softcap};
                if (lw.is_cold_moe) {
                    if (cold_stream.active) {
                        size_t k = cold_stream.cursor++;
                        int b = static_cast<int>(k % static_cast<size_t>(cold_stream.n_bufs));
                        [enc endEncoding];
                        [cb commit];
                        dispatch_group_wait(cold_stream.grp[b], DISPATCH_TIME_FOREVER);
                        {
                            std::lock_guard<std::mutex> lk(cold_stream.err_mu);
                            if (cold_stream.io_err) std::rethrow_exception(cold_stream.io_err);
                        }
                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                        encode_cold_moe_streamed(enc, lw, cfg, b * cold_stream.E, D, mp);
                        [enc endEncoding];
                        [cb commit];
                        cold_stream.gpu_cb[b] = cb;
                        schedule_cold_read(k + 1);
                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                    } else {
                        dispatch_cold_moe(cb, enc, concurrent_t1, i, lw, cfg, T, D, mp, sync_b, cold_is_decode_like);
                    }
                    flush_stage(prof_moe_nvfp4_ms);
                } else if (lw.is_q3 && T >= 2) {
                    MoeGroupParams gp{(uint32_t)(T * cfg.num_experts_per_tok), (uint32_t)cfg.n_routed_experts};
                    [enc setComputePipelineState:pso_moe_group];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    if (T >= 32 && (D & 63u) == 0u && (mp.inter & 63u) == 0u &&
                        pso_moe_q3_w13_grouped && pso_moe_q3_w2_grouped) {
                        [enc setComputePipelineState:pso_moe_q3_w13_grouped];
                        [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                        [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                        [enc setBuffer:lw.w13_hi offset:0 atIndex:5];
                        [enc setBuffer:lw.w13_scale offset:0 atIndex:6];
                        [enc setBuffer:lw.w13_min offset:0 atIndex:7];
                        [enc setBuffer:b_moe_act offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 31u) / 32u, (uint32_t)cfg.n_routed_experts, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_q3_w2_grouped];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_hi offset:0 atIndex:4];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:5];
                        [enc setBuffer:lw.w2_min offset:0 atIndex:6];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, (uint32_t)cfg.n_routed_experts, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_moe_q3_w13_dedup];
                        [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                        [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                        [enc setBuffer:lw.w13_hi offset:0 atIndex:5];
                        [enc setBuffer:lw.w13_scale offset:0 atIndex:6];
                        [enc setBuffer:lw.w13_min offset:0 atIndex:7];
                        [enc setBuffer:b_moe_act offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, (uint32_t)cfg.n_routed_experts, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_q3_w2_dedup];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_hi offset:0 atIndex:4];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:5];
                        [enc setBuffer:lw.w2_min offset:0 atIndex:6];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, (uint32_t)cfg.n_routed_experts, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    encode_moe_reduce(enc, b_moe_w2_out, b_mlp_raw, D, mp);
                    flush_stage(prof_moe_nvfp4_ms);
                } else if (lw.is_q3) {
                    [enc setComputePipelineState:pso_moe_q3_w13];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:lw.w13_weight offset:0 atIndex:3];
                    [enc setBuffer:lw.w13_hi offset:0 atIndex:4];
                    [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                    [enc setBuffer:lw.w13_min offset:0 atIndex:6];
                    [enc setBuffer:b_moe_act offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, mp.T * mp.K, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();

                    [enc setComputePipelineState:pso_moe_q3_w2];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:lw.w2_weight offset:0 atIndex:2];
                    [enc setBuffer:lw.w2_hi offset:0 atIndex:3];
                    [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                    [enc setBuffer:lw.w2_min offset:0 atIndex:5];
                    [enc setBuffer:b_mlp_raw offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, mp.T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();
                    flush_stage(prof_moe_nvfp4_ms);
                } else if (lw.is_q2 && T >= 2) {
                    MoeGroupParams gp{(uint32_t)(T * cfg.num_experts_per_tok), (uint32_t)cfg.n_routed_experts};
                    [enc setComputePipelineState:pso_moe_group];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_q2_w13_dedup];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                    [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                    [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                    [enc setBuffer:lw.w13_min offset:0 atIndex:6];
                    [enc setBuffer:b_moe_act offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, (uint32_t)cfg.n_routed_experts, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_q2_w2_dedup];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                    [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                    [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                    [enc setBuffer:lw.w2_min offset:0 atIndex:5];
                    [enc setBuffer:b_moe_w2_out offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, (uint32_t)cfg.n_routed_experts, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    encode_moe_reduce(enc, b_moe_w2_out, b_mlp_raw, D, mp);
                    flush_stage(prof_moe_nvfp4_ms);
                } else if (lw.is_q2) {
                    [enc setComputePipelineState:pso_moe_q2_w13];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:lw.w13_weight offset:0 atIndex:3];
                    [enc setBuffer:lw.w13_scale offset:0 atIndex:4];
                    [enc setBuffer:lw.w13_min offset:0 atIndex:5];
                    [enc setBuffer:b_moe_act offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, mp.T * mp.K, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();

                    [enc setComputePipelineState:pso_moe_q2_w2];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:lw.w2_weight offset:0 atIndex:2];
                    [enc setBuffer:lw.w2_scale offset:0 atIndex:3];
                    [enc setBuffer:lw.w2_min offset:0 atIndex:4];
                    [enc setBuffer:b_mlp_raw offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, mp.T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();
                    flush_stage(prof_moe_nvfp4_ms);
                } else if (lw.is_mxfp8 && T >= 96) {
                    MoeGroupParams gp{(uint32_t)(T * cfg.num_experts_per_tok), (uint32_t)cfg.n_routed_experts};
                    if (gp.total_tk >= 1024u && gp.E <= 128u) {
                        MoeGroupPartParams pp{gp.total_tk, gp.E, 32u};
                        [enc setComputePipelineState:pso_moe_group_hist];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:b_moe_part_counts offset:0 atIndex:1];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_group_scan];
                        [enc setBuffer:b_moe_part_counts offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_group_scatter];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:b_moe_part_counts offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_moe_group];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    if (T >= 32 && !capture_imatrix && pso_moe_mxfp8_w13_t64k128 && pso_moe_mxfp8_w2_t64k128 && pso_moe_gather_half && pso_moe_build_tiles64 && (D & 127u) == 0u && (mp.inter & 127u) == 0u) {
                        uint32_t max_tiles = (gp.total_tk + 63u) / 64u + gp.E;
                        [enc setComputePipelineState:pso_moe_build_tiles64];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:0];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:1];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                        [enc setComputePipelineState:pso_moe_gather_half];
                        [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:1];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(D / 4u, gp.total_tk, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                        [enc setComputePipelineState:pso_moe_mxfp8_w13_t64k128];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:0];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                        [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                        [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                        [enc setBuffer:b_moe_act offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:8];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 31u) / 32u, max_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_mxfp8_w2_t64k128];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:5];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:7];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, max_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (T >= 32 && !capture_imatrix && pso_moe_mxfp8_w13_t64 && pso_moe_mxfp8_w2_t64 && pso_moe_build_tiles64) {
                        uint32_t max_tiles = (gp.total_tk + 63u) / 64u + gp.E;
                        [enc setComputePipelineState:pso_moe_build_tiles64];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:0];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:1];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                        [enc setComputePipelineState:pso_moe_mxfp8_w13_t64];
                        [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                        [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                        [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                        [enc setBuffer:b_moe_act offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:8];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 31u) / 32u, max_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_mxfp8_w2_t64];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:5];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:7];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, max_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_moe_mxfp8_w13_grp];
                        [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                        [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                        [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                        [enc setBuffer:b_moe_act offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 31u) / 32u, (uint32_t)cfg.n_routed_experts, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_mxfp8_w2_grp];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:5];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, (uint32_t)cfg.n_routed_experts, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    encode_moe_reduce(enc, b_moe_w2_out, b_mlp_raw, D, mp);
                    flush_stage(prof_moe_mxfp8_ms);
                } else if (lw.is_mxfp8 && T >= 2) {
                    MoeGroupIndirectParams gip{
                        (uint32_t)(T * cfg.num_experts_per_tok), (uint32_t)cfg.n_routed_experts,
                        (mp.inter + 3u) / 4u, (D + 7u) / 8u
                    };
                    [enc setComputePipelineState:pso_moe_group_active_indirect];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                    [enc setBuffer:b_moe_tiles offset:0 atIndex:3];
                    [enc setBuffer:b_moe_tile_count offset:0 atIndex:4];
                    [enc setBuffer:b_moe_indirect_w13 offset:0 atIndex:5];
                    [enc setBuffer:b_moe_indirect_w2 offset:0 atIndex:6];
                    [enc setBytes:&gip length:sizeof(gip) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_mxfp8_w13_dedup_act];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                    [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                    [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                    [enc setBuffer:b_moe_act offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc setBuffer:b_moe_tiles offset:0 atIndex:8];
                    [enc setBuffer:b_moe_tile_count offset:0 atIndex:9];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w13
                                           indirectBufferOffset:0
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_mxfp8_w2_dedup_act];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                    [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                    [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                    [enc setBuffer:b_moe_w2_out offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc setBuffer:b_moe_tiles offset:0 atIndex:7];
                    [enc setBuffer:b_moe_tile_count offset:0 atIndex:8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w2
                                           indirectBufferOffset:0
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    encode_moe_reduce(enc, b_moe_w2_out, b_mlp_raw, D, mp);
                    flush_stage(prof_moe_mxfp8_ms);
                } else if (lw.is_mxfp8) {
                    [enc setComputePipelineState:pso_moe_mxfp8_w13];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:lw.w13_weight offset:0 atIndex:3];
                    [enc setBuffer:lw.w13_scale offset:0 atIndex:4];
                    [enc setBuffer:b_moe_act offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, mp.T * mp.K, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();

                    if (direct_t1_split && !save_conv_snaps && !capture_imatrix && pso_moe_mxfp8_w2_sconv_stack_t1) {
                        size_t d_cs_off = (size_t)slot_id * 3 * D * 2;
                        size_t dst_stack_off = partial_off;
                        uint32_t add_prev = 1u;
                        if (first) {
                            num_blocks += 1;
                            dst_stack_off = (size_t)num_blocks * stack_stride_bytes;
                            add_prev = 0u;
                        }
                        MoeW2SconvParams wsp{D, mp.inter, mp.K, add_prev};
                        [enc setComputePipelineState:pso_moe_mxfp8_w2_sconv_stack_t1];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:3];
                        [enc setBuffer:lw.mlp_sconv_w offset:0 atIndex:4];
                        [enc setBuffer:vc.mlp_conv_state offset:d_cs_off atIndex:5];
                        [enc setBuffer:b_attn_out offset:0 atIndex:6];
                        [enc setBuffer:b_stack offset:dst_stack_off atIndex:7];
                        [enc setBytes:&wsp length:sizeof(wsp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        fused_moe_w2_sconv = true;
                    } else {
                        [enc setComputePipelineState:pso_moe_mxfp8_w2];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:3];
                        [enc setBuffer:b_mlp_raw offset:0 atIndex:4];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, mp.T, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    sync_b();
                    flush_stage(prof_moe_mxfp8_ms);
                } else if (T >= 96) {
                    MoeGroupParams gp{(uint32_t)(T * cfg.num_experts_per_tok), (uint32_t)cfg.n_routed_experts};
                    if (gp.total_tk >= 1024u && gp.E <= 128u) {
                        MoeGroupPartParams pp{gp.total_tk, gp.E, 32u};
                        [enc setComputePipelineState:pso_moe_group_hist];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:b_moe_part_counts offset:0 atIndex:1];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_group_scan];
                        [enc setBuffer:b_moe_part_counts offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_group_scatter];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:b_moe_part_counts offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_moe_group];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    if (T >= 32 && !capture_imatrix && pso_moe_nvfp4_w13_t64k128 && pso_moe_nvfp4_w2_t64k128 && pso_moe_gather_half && pso_moe_build_tiles64 && (D & 127u) == 0u && (mp.inter & 127u) == 0u) {
                        uint32_t max_tiles = (gp.total_tk + 63u) / 64u + gp.E;
                        [enc setComputePipelineState:pso_moe_build_tiles64];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:0];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:1];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                        [enc setComputePipelineState:pso_moe_gather_half];
                        [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:1];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(D / 4u, gp.total_tk, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                        [enc setComputePipelineState:pso_moe_nvfp4_w13_t64k128];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:0];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                        [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                        [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                        [enc setBuffer:lw.w13_amax offset:0 atIndex:6];
                        [enc setBuffer:lw.w13_denom offset:0 atIndex:7];
                        [enc setBuffer:b_moe_act offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:10];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 31u) / 32u, max_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_nvfp4_w2_t64k128];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                        [enc setBuffer:lw.w2_amax offset:0 atIndex:5];
                        [enc setBuffer:lw.w2_denom offset:0 atIndex:6];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:9];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, max_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (T >= 32 && !capture_imatrix && pso_moe_nvfp4_w13_t64 && pso_moe_nvfp4_w2_t64 && pso_moe_build_tiles64) {
                        uint32_t max_tiles = (gp.total_tk + 63u) / 64u + gp.E;
                        [enc setComputePipelineState:pso_moe_build_tiles64];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:0];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:1];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                        [enc setComputePipelineState:pso_moe_nvfp4_w13_t64];
                        [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                        [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                        [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                        [enc setBuffer:lw.w13_amax offset:0 atIndex:6];
                        [enc setBuffer:lw.w13_denom offset:0 atIndex:7];
                        [enc setBuffer:b_moe_act offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:10];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 31u) / 32u, max_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_nvfp4_w2_t64];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                        [enc setBuffer:lw.w2_amax offset:0 atIndex:5];
                        [enc setBuffer:lw.w2_denom offset:0 atIndex:6];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        [enc setBuffer:b_moe_tiles offset:0 atIndex:9];
                        [enc setBuffer:b_moe_tile_count offset:0 atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, max_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_moe_nvfp4_w13_grp];
                        [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                        [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                        [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                        [enc setBuffer:lw.w13_amax offset:0 atIndex:6];
                        [enc setBuffer:lw.w13_denom offset:0 atIndex:7];
                        [enc setBuffer:b_moe_act offset:0 atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 31u) / 32u, (uint32_t)cfg.n_routed_experts, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_nvfp4_w2_grp];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                        [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                        [enc setBuffer:lw.w2_amax offset:0 atIndex:5];
                        [enc setBuffer:lw.w2_denom offset:0 atIndex:6];
                        [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, (uint32_t)cfg.n_routed_experts, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    encode_moe_reduce(enc, b_moe_w2_out, b_mlp_raw, D, mp);
                    flush_stage(prof_moe_nvfp4_ms);
                } else if (T >= 2) {
                    MoeGroupIndirectParams gip{
                        (uint32_t)(T * cfg.num_experts_per_tok), (uint32_t)cfg.n_routed_experts,
                        (mp.inter + 3u) / 4u, (D + 7u) / 8u
                    };
                    [enc setComputePipelineState:pso_moe_group_active_indirect];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                    [enc setBuffer:b_moe_tiles offset:0 atIndex:3];
                    [enc setBuffer:b_moe_tile_count offset:0 atIndex:4];
                    [enc setBuffer:b_moe_indirect_w13 offset:0 atIndex:5];
                    [enc setBuffer:b_moe_indirect_w2 offset:0 atIndex:6];
                    [enc setBytes:&gip length:sizeof(gip) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_nvfp4_w13_dedup_act];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:1];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:2];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:3];
                    [enc setBuffer:lw.w13_weight offset:0 atIndex:4];
                    [enc setBuffer:lw.w13_scale offset:0 atIndex:5];
                    [enc setBuffer:lw.w13_amax offset:0 atIndex:6];
                    [enc setBuffer:lw.w13_denom offset:0 atIndex:7];
                    [enc setBuffer:b_moe_act offset:0 atIndex:8];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                    [enc setBuffer:b_moe_tiles offset:0 atIndex:10];
                    [enc setBuffer:b_moe_tile_count offset:0 atIndex:11];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w13
                                           indirectBufferOffset:0
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_nvfp4_w2_dedup_act];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_moe_offsets offset:0 atIndex:1];
                    [enc setBuffer:b_moe_sorted_tk offset:0 atIndex:2];
                    [enc setBuffer:lw.w2_weight offset:0 atIndex:3];
                    [enc setBuffer:lw.w2_scale offset:0 atIndex:4];
                    [enc setBuffer:lw.w2_amax offset:0 atIndex:5];
                    [enc setBuffer:lw.w2_denom offset:0 atIndex:6];
                    [enc setBuffer:b_moe_w2_out offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc setBuffer:b_moe_tiles offset:0 atIndex:9];
                    [enc setBuffer:b_moe_tile_count offset:0 atIndex:10];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w2
                                           indirectBufferOffset:0
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    encode_moe_reduce(enc, b_moe_w2_out, b_mlp_raw, D, mp);
                    flush_stage(prof_moe_nvfp4_ms);
                } else {
                    [enc setComputePipelineState:pso_moe_nvfp4_w13];
                    [enc setBuffer:b_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:lw.w13_weight offset:0 atIndex:3];
                    [enc setBuffer:lw.w13_scale offset:0 atIndex:4];
                    [enc setBuffer:lw.w13_amax offset:0 atIndex:5];
                    [enc setBuffer:lw.w13_denom offset:0 atIndex:6];
                    [enc setBuffer:b_moe_act offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, mp.T * mp.K, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    sync_b();

                    if (direct_t1_split && !save_conv_snaps && !capture_imatrix && pso_moe_nvfp4_w2_sconv_stack_t1) {
                        size_t d_cs_off = (size_t)slot_id * 3 * D * 2;
                        size_t dst_stack_off = partial_off;
                        uint32_t add_prev = 1u;
                        if (first) {
                            num_blocks += 1;
                            dst_stack_off = (size_t)num_blocks * stack_stride_bytes;
                            add_prev = 0u;
                        }
                        MoeW2SconvParams wsp{D, mp.inter, mp.K, add_prev};
                        [enc setComputePipelineState:pso_moe_nvfp4_w2_sconv_stack_t1];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_amax offset:0 atIndex:4];
                        [enc setBuffer:lw.w2_denom offset:0 atIndex:5];
                        [enc setBuffer:lw.mlp_sconv_w offset:0 atIndex:6];
                        [enc setBuffer:vc.mlp_conv_state offset:d_cs_off atIndex:7];
                        [enc setBuffer:b_attn_out offset:0 atIndex:8];
                        [enc setBuffer:b_stack offset:dst_stack_off atIndex:9];
                        [enc setBytes:&wsp length:sizeof(wsp) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        fused_moe_w2_sconv = true;
                    } else {
                        [enc setComputePipelineState:pso_moe_nvfp4_w2];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                        [enc setBuffer:lw.w2_weight offset:0 atIndex:2];
                        [enc setBuffer:lw.w2_scale offset:0 atIndex:3];
                        [enc setBuffer:lw.w2_amax offset:0 atIndex:4];
                        [enc setBuffer:lw.w2_denom offset:0 atIndex:5];
                        [enc setBuffer:b_mlp_raw offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, mp.T, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    sync_b();
                    flush_stage(prof_moe_nvfp4_ms);
                }
            }
            if (capture_imatrix) {
                [enc endEncoding];
                commit_and_wait(cb);
                const int32_t* tids = static_cast<const int32_t*>(b_topk_ids.contents);
                const float* acts = static_cast<const float*>(b_moe_act.contents);
                int total_tk = T * cfg.num_experts_per_tok;
                int inter = cfg.intermediate_size;
                int E = cfg.n_routed_experts;
                for (int tk = 0; tk < total_tk; ++tk) {
                    int e = tids[tk];
                    if (e < 0 || e >= E) continue;
                    imatrix_w2_cnt[(size_t)i * E + e] += 1;
                    double* acc = imatrix_w2_sq.data() + ((size_t)i * E + e) * inter;
                    const float* row = acts + (size_t)tk * inter;
                    for (int j = 0; j < inter; ++j) {
                        double val = (double)row[j];
                        acc[j] += val * val;
                    }
                }
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }

            if (fused_moe_w2_sconv) {
            } else if (T == 1 && !batched_seq && !save_conv_snaps && pso_sconv_static_add_stack) {
                size_t d_cs_off = (size_t)slot_id * 3 * D * 2;
                size_t dst_stack_off = partial_off;
                uint32_t add_prev = 1u;
                if (first) {
                    num_blocks += 1;
                    dst_stack_off = (size_t)num_blocks * stack_stride_bytes;
                    add_prev = 0u;
                }
                SconvAddStackParams sap{D, add_prev};
                [enc setComputePipelineState:pso_sconv_static_add_stack];
                [enc setBuffer:b_mlp_raw offset:0 atIndex:0];
                [enc setBuffer:lw.mlp_sconv_w offset:0 atIndex:1];
                [enc setBuffer:vc.mlp_conv_state offset:d_cs_off atIndex:2];
                [enc setBuffer:b_attn_out offset:0 atIndex:3];
                [enc setBuffer:b_stack offset:dst_stack_off atIndex:4];
                [enc setBytes:&sap length:sizeof(sap) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                sync_b();
            } else {
                if (batched_seq && n_seq >= 2 && n_seq <= 64 && t_seq == 1 && !save_conv_snaps && pso_sconv_static_batched_t1 != nil) {
                    SconvStaticBatchedT1Params bp{};
                    bp.n_seq = (uint32_t)n_seq;
                    bp.C = D;
                    for (int b = 0; b < n_seq; ++b) bp.slots[b] = (uint32_t)batch_slots[b];
                    [enc setComputePipelineState:pso_sconv_static_batched_t1];
                    [enc setBuffer:b_mlp_raw offset:0 atIndex:0];
                    [enc setBuffer:lw.mlp_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:vc.mlp_conv_state offset:0 atIndex:2];
                    [enc setBuffer:b_mlp_out offset:0 atIndex:3];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(D, (uint32_t)n_seq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                for (int b = 0; b < n_seq; ++b) {
                    int s_id = batched_seq ? batch_slots[b] : slot_id;
                    size_t d_cs_off = (size_t)s_id * 3 * D * 2;
                    size_t d_snap_off = (size_t)s_id * 8 * 3 * D * 2;
                    size_t tok_d_off = (size_t)b * (size_t)t_seq * D * 2;
                    SconvStaticParams sp{(uint32_t)t_seq, D, snap_flag};
                    if (t_seq >= 16 && !save_conv_snaps) {
                        if ((D & 3u) == 0u) {
                            uint32_t tg_t = ((uint32_t)t_seq + 15u) / 16u;
                            [enc setComputePipelineState:pso_sconv_static_prefill_vec4];
                            [enc setBuffer:b_mlp_raw offset:tok_d_off atIndex:0];
                            [enc setBuffer:lw.mlp_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:vc.mlp_conv_state offset:d_cs_off atIndex:2];
                            [enc setBuffer:b_mlp_out offset:tok_d_off atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(D / 4u, tg_t, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        } else {
                            [enc setComputePipelineState:pso_sconv_static_prefill];
                            [enc setBuffer:b_mlp_raw offset:tok_d_off atIndex:0];
                            [enc setBuffer:lw.mlp_sconv_w offset:0 atIndex:1];
                            [enc setBuffer:vc.mlp_conv_state offset:d_cs_off atIndex:2];
                            [enc setBuffer:b_mlp_out offset:tok_d_off atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(D, (uint32_t)t_seq, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }

                        [enc setComputePipelineState:pso_sconv_update_state];
                        [enc setBuffer:b_mlp_raw offset:tok_d_off atIndex:0];
                        [enc setBuffer:vc.mlp_conv_state offset:d_cs_off atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_sconv_static];
                        [enc setBuffer:b_mlp_raw offset:tok_d_off atIndex:0];
                        [enc setBuffer:lw.mlp_sconv_w offset:0 atIndex:1];
                        [enc setBuffer:vc.mlp_conv_state offset:d_cs_off atIndex:2];
                        [enc setBuffer:b_mlp_out offset:tok_d_off atIndex:3];
                        [enc setBuffer:(save_conv_snaps ? vc.mlp_conv_snap : b_dummy) offset:(save_conv_snaps ? d_snap_off : 0) atIndex:4];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                }

                uint32_t td_n = (uint32_t)T * D;
                [enc setComputePipelineState:pso_add_bf16];
                if (first) {
                    num_blocks += 1;
                    size_t new_off = (size_t)num_blocks * stack_stride_bytes;
                    [enc setBuffer:b_attn_out offset:0 atIndex:0];
                    [enc setBuffer:b_mlp_out offset:0 atIndex:1];
                    [enc setBuffer:b_stack offset:new_off atIndex:2];
                    [enc setBytes:&td_n length:sizeof(td_n) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(td_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setBuffer:b_stack offset:partial_off atIndex:0];
                    [enc setBuffer:b_attn_out offset:0 atIndex:1];
                    [enc setBuffer:b_attn_proj offset:0 atIndex:2];
                    [enc setBytes:&td_n length:sizeof(td_n) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(td_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setBuffer:b_attn_proj offset:0 atIndex:0];
                    [enc setBuffer:b_mlp_out offset:0 atIndex:1];
                    [enc setBuffer:b_stack offset:partial_off atIndex:2];
                    [enc setBytes:&td_n length:sizeof(td_n) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(td_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }

        size_t final_off = (size_t)num_blocks * stack_stride_bytes;
        encode_attn_res(enc, b_stack, (uint32_t)num_blocks, stack_stride,
                        b_stack, final_off, nil, 0,
                        output_query, 0, 1,
                        final_norm_w, 0, b_mlp_in, 0, nil, 0,
                        (uint32_t)T, D, cfg.rms_norm_eps);
        sync_b();
        if (ds_loaded || df2_loaded) {
            blit_copy(b_mlp_in, 0, b_aux_states,
                      (size_t)3 * stack_stride_bytes + (size_t)aux_tok_offset * D * 2,
                      (size_t)T * D * 2);
        }
        flush_stage(prof_attn_res_ctrl_ms);

        if (save_conv_snaps || batched_seq) {
            for (int off = 0; off < T; off += 8) {
                uint32_t chunk = (uint32_t)std::min(8, T - off);
                encode_linear_fp8(enc, b_mlp_in, (size_t)off * D * 2, unembed_fp8, 0, unembed_sc, 0, nil, 0, b_logits, 0,
                                  chunk, (uint32_t)cfg.unpadded_vocab_size, D, true);
                if (sampled_args != nullptr) {
                    struct SampledVerifyMetalParams {
                        uint32_t M;
                        uint32_t vocab_local;
                        uint32_t vocab_offset;
                        uint32_t vocab_full;
                        float softcap;
                        uint32_t row_base;
                        uint32_t pad0;
                        uint32_t pad1;
                        float inv_temps[64];
                        float top_ps[64];
                        int32_t top_ks[64];
                        int32_t bias_toks[64];
                        float bias_vals[64];
                    };
                    SampledVerifyMetalParams svp{};
                    svp.M = chunk;
                    svp.vocab_local = (uint32_t)cfg.unpadded_vocab_size;
                    svp.vocab_offset = 0u;
                    svp.vocab_full = (uint32_t)cfg.unpadded_vocab_size;
                    svp.softcap = cfg.final_logit_softcapping;
                    svp.row_base = (uint32_t)off;
                    svp.pad0 = has_sparse_dry ? 1u : 0u;
                    memcpy(svp.inv_temps, sampled_args->inv_temps, sizeof(svp.inv_temps));
                    memcpy(svp.top_ps, sampled_args->top_ps, sizeof(svp.top_ps));
                    memcpy(svp.top_ks, sampled_args->top_ks, sizeof(svp.top_ks));
                    memcpy(svp.bias_toks, sampled_args->bias_toks, sizeof(svp.bias_toks));
                    memcpy(svp.bias_vals, sampled_args->bias_vals, sizeof(svp.bias_vals));
                    [enc setComputePipelineState:pso_sampled_verify_extract];
                    [enc setBuffer:b_logits offset:0 atIndex:0];
                    [enc setBuffer:b_sampled_summaries offset:0 atIndex:1];
                    [enc setBuffer:b_sampled_cands offset:0 atIndex:2];
                    [enc setBytes:&svp length:sizeof(svp) atIndex:3];
                    [enc setBuffer:b_dry_entries offset:0 atIndex:4];
                    [enc setBuffer:b_dry_offsets offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    BatchArgParams bap{chunk, (uint32_t)cfg.unpadded_vocab_size};
                    [enc setComputePipelineState:pso_batched_argmax];
                    [enc setBuffer:b_logits offset:0 atIndex:0];
                    [enc setBuffer:b_out_token offset:(size_t)off * sizeof(int32_t) atIndex:1];
                    [enc setBytes:&bap length:sizeof(bap) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        } else {
            size_t last_tok_off = (size_t)(T - 1) * D * 2;
            if (do_argmax && (D & 7u) == 0u && pso_fp8_gemv_softcap_argmax_stage1 && pso_argmax_stage2) {
                uint32_t V = (uint32_t)cfg.unpadded_vocab_size;
                uint32_t n_groups = (V + 7u) / 8u;
                Fp8SoftcapParams fsp{V, D, cfg.final_logit_softcapping};
                [enc setComputePipelineState:pso_fp8_gemv_softcap_argmax_stage1];
                [enc setBuffer:b_mlp_in offset:last_tok_off atIndex:0];
                [enc setBuffer:unembed_fp8 offset:0 atIndex:1];
                [enc setBuffer:unembed_sc offset:0 atIndex:2];
                [enc setBuffer:b_logits offset:0 atIndex:3];
                [enc setBuffer:b_argmax_part_vals offset:0 atIndex:4];
                [enc setBuffer:b_argmax_part_ids offset:0 atIndex:5];
                [enc setBytes:&fsp length:sizeof(fsp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                sync_b();

                [enc setComputePipelineState:pso_argmax_stage2];
                [enc setBuffer:b_argmax_part_vals offset:0 atIndex:0];
                [enc setBuffer:b_argmax_part_ids offset:0 atIndex:1];
                [enc setBuffer:b_out_token offset:0 atIndex:2];
                [enc setBytes:&n_groups length:sizeof(n_groups) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_linear_fp8(enc, b_mlp_in, last_tok_off, unembed_fp8, 0, unembed_sc, 0, nil, 0, b_logits, 0,
                                  1u, (uint32_t)cfg.unpadded_vocab_size, D, true);
                sync_b();

                if (do_argmax) {
                    ArgmaxParams amp{(uint32_t)cfg.unpadded_vocab_size, cfg.final_logit_softcapping};
                    [enc setComputePipelineState:pso_softcap_argmax];
                    [enc setBuffer:b_logits offset:0 atIndex:0];
                    [enc setBuffer:b_out_token offset:0 atIndex:1];
                    [enc setBytes:&amp length:sizeof(amp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }

        [enc endEncoding];
        commit_and_wait(cb);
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
                }
                if (cold_stream.loaded_layer[b] >= 0) {
                    cold_lru.populate_contiguous(cold_stream.loaded_layer[b], b * cold_stream.E, cold_stream.E, false);
                }
            }
            {
                std::lock_guard<std::mutex> lk(cold_stream.err_mu);
                if (cold_stream.io_err) std::rethrow_exception(cold_stream.io_err);
            }
        }
        if (profile_stages) {
            prof_lm_head_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            prof_steps += 1;
        }
    }

    void load_dspark(const std::string& model_dir, const InklingConfig& cfg,
                     int max_seq, int max_ctx_chunk, const std::string& draft_vocab_file, int n_ds_slots)
    {
        auto t0 = std::chrono::steady_clock::now();
        dspark_slots = n_ds_slots;
        SafetensorsFile dst;
        dst.open(model_dir + "/mtp.safetensors");

        {
            std::vector<uint8_t> raw;
            dst.load_to_host("fuse_weight", raw);
            const uint16_t* fw = reinterpret_cast<const uint16_t*>(raw.data());
            ds_fuse_alpha = alloc_shared(16 * sizeof(float));
            float* fa = static_cast<float*>(ds_fuse_alpha.contents);
            for (int r = 0; r < 4; ++r) {
                float m = -1e30f;
                for (int c = 0; c < 4; ++c) m = std::max(m, bf16_bits_to_f32(fw[r * 4 + c]));
                float s = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    fa[r * 4 + c] = std::exp(bf16_bits_to_f32(fw[r * 4 + c]) - m);
                    s += fa[r * 4 + c];
                }
                for (int c = 0; c < 4; ++c) fa[r * 4 + c] /= s;
            }
        }

        ds_mask_embed = load_tensor(dst, "mask_embed");
        ds_final_norm = load_tensor(dst, "norm.weight");

        id<MTLCommandBuffer> qcb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> qenc = [qcb computeCommandEncoder];

        auto load_and_quant = [&](const std::string& name, id<MTLBuffer> __strong& dst_fp8, id<MTLBuffer> __strong& dst_sc, uint32_t N, uint32_t K) {
            id<MTLBuffer> tmp = load_tensor(dst, name);
            dst_fp8 = alloc_shared((size_t)N * K);
            dst_sc = alloc_shared((size_t)N * sizeof(float));
            quantize_rowwise_fp8(qenc, tmp, dst_fp8, dst_sc, N, K);
        };

        uint32_t q_dim = (uint32_t)(ds_heads * ds_head_dim);
        uint32_t kv_dim = (uint32_t)(ds_kv_heads * ds_head_dim);
        ds_layers.resize(ds_num_layers);
        for (int i = 0; i < ds_num_layers; ++i) {
            auto& lw = ds_layers[i];
            lw.is_local = (i == 0 || i == 2);
            std::string p = "layers." + std::to_string(i) + ".";
            lw.dflare_norm = load_tensor(dst, p + "dflare_norm.weight");
            lw.input_ln = load_tensor(dst, p + "input_layernorm.weight");
            lw.post_attn_ln = load_tensor(dst, p + "post_attention_layernorm.weight");
            lw.k_proj_ctx = load_tensor(dst, p + "self_attn.k_proj_ctx.weight");
            lw.v_proj_ctx = load_tensor(dst, p + "self_attn.v_proj_ctx.weight");
            lw.q_norm = load_tensor(dst, p + "self_attn.q_norm.weight");
            lw.k_norm = load_tensor(dst, p + "self_attn.k_norm.weight");
            lw.k_norm_ctx = load_tensor(dst, p + "self_attn.k_norm_ctx.weight");
            load_and_quant(p + "self_attn.q_proj.weight", lw.q_fp8, lw.q_sc, q_dim, (uint32_t)ds_hidden);
            load_and_quant(p + "self_attn.k_proj.weight", lw.k_fp8, lw.k_sc, kv_dim, (uint32_t)ds_hidden);
            load_and_quant(p + "self_attn.v_proj.weight", lw.v_fp8, lw.v_sc, kv_dim, (uint32_t)ds_hidden);
            load_and_quant(p + "self_attn.o_proj.weight", lw.o_fp8, lw.o_sc, (uint32_t)ds_hidden, q_dim);
            load_and_quant(p + "mlp.gate_proj.weight", lw.gate_fp8, lw.gate_sc, (uint32_t)ds_inter, (uint32_t)ds_hidden);
            load_and_quant(p + "mlp.up_proj.weight", lw.up_fp8, lw.up_sc, (uint32_t)ds_inter, (uint32_t)ds_hidden);
            load_and_quant(p + "mlp.down_proj.weight", lw.down_fp8, lw.down_sc, (uint32_t)ds_hidden, (uint32_t)ds_inter);
        }

        ds_markov_dflare_norm = load_tensor(dst, "markov_head.dflare_norm.weight");
        ds_markov_w1 = load_tensor(dst, "markov_head.markov_w1.weight");
        ds_rnn_proj_w = load_tensor(dst, "markov_head.rnn_proj.weight");
        {
            std::vector<uint8_t> raw;
            dst.load_to_host("markov_head.rnn_proj.bias", raw);
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(raw.data());
            ds_rnn_proj_b = alloc_shared((size_t)3 * ds_rank * sizeof(float));
            float* fb = static_cast<float*>(ds_rnn_proj_b.contents);
            for (int i = 0; i < 3 * ds_rank; ++i) fb[i] = bf16_bits_to_f32(bp[i]);
        }

        id<MTLBuffer> draft_unembed_src = unembed_w;
        if (!draft_vocab_file.empty()) {
            std::ifstream vf(draft_vocab_file, std::ios::binary | std::ios::ate);
            if (!vf) throw std::runtime_error("Cannot open draft vocab file: " + draft_vocab_file);
            size_t nbytes = (size_t)vf.tellg();
            vf.seekg(0);
            ds_vocab_size = (int)(nbytes / sizeof(int32_t));
            ds_draft_to_target = alloc_shared(nbytes);
            vf.read(static_cast<char*>(ds_draft_to_target.contents), (std::streamsize)nbytes);
            id<MTLBuffer> pruned = alloc_shared((size_t)ds_vocab_size * ds_hidden * 2);
            GatherParams gp{(uint32_t)ds_vocab_size, (uint32_t)ds_hidden};
            [qenc setComputePipelineState:pso_gather_bf16];
            [qenc setBuffer:unembed_w offset:0 atIndex:0];
            [qenc setBuffer:ds_draft_to_target offset:0 atIndex:1];
            [qenc setBuffer:pruned offset:0 atIndex:2];
            [qenc setBytes:&gp length:sizeof(gp) atIndex:3];
            [qenc dispatchThreads:MTLSizeMake((uint32_t)ds_hidden, (uint32_t)ds_vocab_size, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            draft_unembed_src = pruned;
        } else {
            ds_vocab_size = cfg.unpadded_vocab_size;
            ds_draft_to_target = nil;
        }

        id<MTLBuffer> ho_w = load_tensor(dst, "markov_head.hidden_out.weight");
        id<MTLBuffer> ho_b = load_tensor(dst, "markov_head.hidden_out.bias");
        id<MTLBuffer> fold_w_bf16 = alloc_shared((size_t)ds_vocab_size * ds_rank * 2);
        ds_fold_b = alloc_shared((size_t)ds_vocab_size * sizeof(float));

        FoldParams fp{(uint32_t)ds_vocab_size, (uint32_t)ds_hidden, (uint32_t)ds_rank};
        [qenc setComputePipelineState:pso_fold_unembed];
        [qenc setBuffer:draft_unembed_src offset:0 atIndex:0];
        [qenc setBuffer:ho_w offset:0 atIndex:1];
        [qenc setBuffer:fold_w_bf16 offset:0 atIndex:2];
        [qenc setBytes:&fp length:sizeof(fp) atIndex:3];
        [qenc dispatchThreads:MTLSizeMake((uint32_t)ds_rank, (uint32_t)ds_vocab_size, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        encode_linear_bf16(qenc, ho_b, 0, draft_unembed_src, 0, nil, 0, ds_fold_b, 0,
                           1u, (uint32_t)ds_vocab_size, (uint32_t)ds_hidden, true);

        ds_pruned_unembed_fp8 = alloc_shared((size_t)ds_vocab_size * ds_hidden);
        ds_pruned_unembed_sc = alloc_shared((size_t)ds_vocab_size * sizeof(float));
        quantize_rowwise_fp8(qenc, draft_unembed_src, ds_pruned_unembed_fp8, ds_pruned_unembed_sc,
                             (uint32_t)ds_vocab_size, (uint32_t)ds_hidden);

        ds_fold_w_fp8 = alloc_shared((size_t)ds_vocab_size * ds_rank);
        ds_fold_w_sc = alloc_shared((size_t)ds_vocab_size * sizeof(float));
        quantize_rowwise_fp8(qenc, fold_w_bf16, ds_fold_w_fp8, ds_fold_w_sc,
                             (uint32_t)ds_vocab_size, (uint32_t)ds_rank);

        [qenc endEncoding];
        commit_and_wait(qcb);

        for (int i = 0; i < ds_num_layers; ++i) {
            ds_kv_cap[i] = ds_layers[i].is_local ? (ds_window + ds_block + 16) : (max_seq + ds_block + 16);
            size_t sz = (size_t)dspark_slots * (size_t)ds_kv_cap[i] * kv_dim * 2;
            ds_k_cache[i] = alloc_shared(sz);
            ds_v_cache[i] = alloc_shared(sz);
        }

        ds_ctx_mix = alloc_shared((size_t)max_ctx_chunk * ds_hidden * 2);
        ds_ctx_k = alloc_shared((size_t)max_ctx_chunk * kv_dim * 2);
        ds_ctx_v = alloc_shared((size_t)max_ctx_chunk * kv_dim * 2);
        ds_x = alloc_shared((size_t)ds_block * ds_hidden * 2);
        ds_res = alloc_shared((size_t)ds_block * ds_hidden * 2);
        ds_q = alloc_shared((size_t)ds_block * q_dim * 2);
        ds_k = alloc_shared((size_t)ds_block * kv_dim * 2);
        ds_v = alloc_shared((size_t)ds_block * kv_dim * 2);
        ds_attn_out = alloc_shared((size_t)ds_block * q_dim * 2);
        ds_proj_out = alloc_shared((size_t)ds_block * ds_hidden * 2);
        ds_mlp_g = alloc_shared((size_t)ds_block * ds_inter * 2);
        ds_mlp_u = alloc_shared((size_t)ds_block * ds_inter * 2);
        ds_f_rnn = alloc_shared((size_t)ds_hidden * 2);
        ds_base_logits = alloc_shared((size_t)(ds_block - 1) * ds_vocab_size * 2);
        ds_rnn_in = alloc_shared((size_t)(2 * ds_rank + 2 * ds_hidden) * 2);
        ds_rnn_raw = alloc_shared((size_t)3 * ds_rank * sizeof(float));
        ds_rnn_state = alloc_shared((size_t)ds_rank * 2);
        ds_rnn_latent = alloc_shared((size_t)ds_rank * 2);
        ds_markov_bias = alloc_shared((size_t)ds_vocab_size * sizeof(float));
        ds_draft_tok = alloc_shared(8 * sizeof(int32_t));
        ds_anchor_tok = alloc_shared(sizeof(int32_t));

        ds_loaded = true;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[warpgrid-metal] Loaded DSpark drafter (FP8 W8A16, draft_vocab=%d, slots=%d) in %.2f s\n",
                ds_vocab_size, dspark_slots, sec);
    }

    void store_dspark_context_kv(size_t aux_off_bytes, uint32_t aux_stride, int T, int start_pos, int slot_id) {
        uint32_t kv_dim = (uint32_t)(ds_kv_heads * ds_head_dim);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < ds_num_layers; ++i) {
            const auto& lw = ds_layers[i];
            size_t slot_off = (size_t)slot_id * (size_t)ds_kv_cap[i] * kv_dim * 2;
            DflareMixParams dmp{aux_stride, (uint32_t)T, (uint32_t)ds_hidden, ds_eps};
            [enc setComputePipelineState:pso_dflare_mix];
            [enc setBuffer:b_aux_states offset:aux_off_bytes atIndex:0];
            [enc setBuffer:ds_fuse_alpha offset:(size_t)i * 4 * sizeof(float) atIndex:1];
            [enc setBuffer:lw.dflare_norm offset:0 atIndex:2];
            [enc setBuffer:ds_ctx_mix offset:0 atIndex:3];
            [enc setBytes:&dmp length:sizeof(dmp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_bf16(enc, ds_ctx_mix, 0, lw.k_proj_ctx, 0, ds_ctx_k, 0, nil, 0, (uint32_t)T, kv_dim, (uint32_t)ds_hidden, false);
            encode_linear_bf16(enc, ds_ctx_mix, 0, lw.v_proj_ctx, 0, ds_ctx_v, 0, nil, 0, (uint32_t)T, kv_dim, (uint32_t)ds_hidden, false);

            QkRopeParams qrp{(uint32_t)start_pos, (uint32_t)T, (uint32_t)ds_kv_heads, (uint32_t)ds_head_dim, ds_rope_theta, ds_eps};
            [enc setComputePipelineState:pso_qk_rope];
            [enc setBuffer:ds_ctx_k offset:0 atIndex:0];
            [enc setBuffer:lw.k_norm_ctx offset:0 atIndex:1];
            [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)ds_kv_heads, (uint32_t)T, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(ds_head_dim / 2), 1, 1)];

            DraftWriteKvParams wkp{(uint32_t)start_pos, (uint32_t)T, (uint32_t)ds_kv_cap[i], lw.is_local ? 1u : 0u, kv_dim};
            [enc setComputePipelineState:pso_draft_write_kv];
            [enc setBuffer:ds_ctx_k offset:0 atIndex:0];
            [enc setBuffer:ds_ctx_v offset:0 atIndex:1];
            [enc setBuffer:ds_k_cache[i] offset:slot_off atIndex:2];
            [enc setBuffer:ds_v_cache[i] offset:slot_off atIndex:3];
            [enc setBytes:&wkp length:sizeof(wkp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(kv_dim, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        commit_async(cb);
    }

    void run_dspark_draft(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
        static_cast<int32_t*>(ds_anchor_tok.contents)[0] = anchor_tok;
        uint32_t B = (uint32_t)ds_block;
        uint32_t D = (uint32_t)ds_hidden;
        uint32_t q_dim = (uint32_t)(ds_heads * ds_head_dim);
        uint32_t kv_dim = (uint32_t)(ds_kv_heads * ds_head_dim);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        RmsParams erp{B, D, ds_eps};
        [enc setComputePipelineState:pso_embed_draft];
        [enc setBuffer:ds_anchor_tok offset:0 atIndex:0];
        [enc setBuffer:embed_w offset:0 atIndex:1];
        [enc setBuffer:embed_norm_w offset:0 atIndex:2];
        [enc setBuffer:ds_mask_embed offset:0 atIndex:3];
        [enc setBuffer:ds_res offset:0 atIndex:4];
        [enc setBytes:&erp length:sizeof(erp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int i = 0; i < ds_num_layers; ++i) {
            const auto& lw = ds_layers[i];
            size_t slot_off = (size_t)slot_id * (size_t)ds_kv_cap[i] * kv_dim * 2;
            if (i == 0) {
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBuffer:ds_res offset:0 atIndex:0];
                [enc setBuffer:lw.input_ln offset:0 atIndex:1];
                [enc setBuffer:ds_x offset:0 atIndex:2];
                [enc setBytes:&erp length:sizeof(erp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_add_rmsnorm];
                [enc setBuffer:ds_proj_out offset:0 atIndex:0];
                [enc setBuffer:ds_res offset:0 atIndex:1];
                [enc setBuffer:lw.input_ln offset:0 atIndex:2];
                [enc setBuffer:ds_x offset:0 atIndex:3];
                [enc setBytes:&erp length:sizeof(erp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            encode_linear_fp8(enc, ds_x, 0, lw.q_fp8, 0, lw.q_sc, 0, ds_q, 0, nil, 0, B, q_dim, D, false);
            encode_linear_fp8(enc, ds_x, 0, lw.k_fp8, 0, lw.k_sc, 0, ds_k, 0, nil, 0, B, kv_dim, D, false);
            encode_linear_fp8(enc, ds_x, 0, lw.v_fp8, 0, lw.v_sc, 0, ds_v, 0, nil, 0, B, kv_dim, D, false);

            QkRopeParams qrp_q{(uint32_t)anchor_pos, B, (uint32_t)ds_heads, (uint32_t)ds_head_dim, ds_rope_theta, ds_eps};
            [enc setComputePipelineState:pso_qk_rope];
            [enc setBuffer:ds_q offset:0 atIndex:0];
            [enc setBuffer:lw.q_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_q length:sizeof(qrp_q) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)ds_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(ds_head_dim / 2), 1, 1)];

            QkRopeParams qrp_k{(uint32_t)anchor_pos, B, (uint32_t)ds_kv_heads, (uint32_t)ds_head_dim, ds_rope_theta, ds_eps};
            [enc setBuffer:ds_k offset:0 atIndex:0];
            [enc setBuffer:lw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_k length:sizeof(qrp_k) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)ds_kv_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(ds_head_dim / 2), 1, 1)];

            DraftWriteKvParams wkp{(uint32_t)anchor_pos, B, (uint32_t)ds_kv_cap[i], lw.is_local ? 1u : 0u, kv_dim};
            [enc setComputePipelineState:pso_draft_write_kv];
            [enc setBuffer:ds_k offset:0 atIndex:0];
            [enc setBuffer:ds_v offset:0 atIndex:1];
            [enc setBuffer:ds_k_cache[i] offset:slot_off atIndex:2];
            [enc setBuffer:ds_v_cache[i] offset:slot_off atIndex:3];
            [enc setBytes:&wkp length:sizeof(wkp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(kv_dim, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            DraftAttnParams dap{(uint32_t)anchor_pos, B, (uint32_t)ds_kv_cap[i], lw.is_local ? 1u : 0u,
                                (uint32_t)ds_window, (uint32_t)ds_heads, (uint32_t)ds_kv_heads, (uint32_t)ds_head_dim};
            [enc setComputePipelineState:pso_draft_attn];
            [enc setBuffer:ds_q offset:0 atIndex:0];
            [enc setBuffer:ds_k_cache[i] offset:slot_off atIndex:1];
            [enc setBuffer:ds_v_cache[i] offset:slot_off atIndex:2];
            [enc setBuffer:ds_attn_out offset:0 atIndex:3];
            [enc setBytes:&dap length:sizeof(dap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)ds_heads, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            encode_linear_fp8(enc, ds_attn_out, 0, lw.o_fp8, 0, lw.o_sc, 0, ds_proj_out, 0, nil, 0, B, D, q_dim, false);

            [enc setComputePipelineState:pso_add_rmsnorm];
            [enc setBuffer:ds_proj_out offset:0 atIndex:0];
            [enc setBuffer:ds_res offset:0 atIndex:1];
            [enc setBuffer:lw.post_attn_ln offset:0 atIndex:2];
            [enc setBuffer:ds_x offset:0 atIndex:3];
            [enc setBytes:&erp length:sizeof(erp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_fp8(enc, ds_x, 0, lw.gate_fp8, 0, lw.gate_sc, 0, ds_mlp_g, 0, nil, 0, B, (uint32_t)ds_inter, D, false);
            encode_linear_fp8(enc, ds_x, 0, lw.up_fp8, 0, lw.up_sc, 0, ds_mlp_u, 0, nil, 0, B, (uint32_t)ds_inter, D, false);

            uint32_t silu_n = B * (uint32_t)ds_inter;
            [enc setComputePipelineState:pso_silu_mul];
            [enc setBuffer:ds_mlp_g offset:0 atIndex:0];
            [enc setBuffer:ds_mlp_u offset:0 atIndex:1];
            [enc setBytes:&silu_n length:sizeof(silu_n) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(silu_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_fp8(enc, ds_mlp_g, 0, lw.down_fp8, 0, lw.down_sc, 0, ds_proj_out, 0, nil, 0, B, D, (uint32_t)ds_inter, false);
        }

        [enc setComputePipelineState:pso_add_rmsnorm];
        [enc setBuffer:ds_proj_out offset:0 atIndex:0];
        [enc setBuffer:ds_res offset:0 atIndex:1];
        [enc setBuffer:ds_final_norm offset:0 atIndex:2];
        [enc setBuffer:ds_x offset:0 atIndex:3];
        [enc setBytes:&erp length:sizeof(erp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_linear_fp8(enc, ds_x, (size_t)D * 2, ds_pruned_unembed_fp8, 0, ds_pruned_unembed_sc, 0,
                          ds_base_logits, 0, nil, 0, (uint32_t)num_draft, (uint32_t)ds_vocab_size, D, false);

        DflareMixParams fmp{D, 1u, D, ds_eps};
        [enc setComputePipelineState:pso_dflare_mix];
        [enc setBuffer:b_last_aux offset:(size_t)slot_id * 4 * D * 2 atIndex:0];
        [enc setBuffer:ds_fuse_alpha offset:(size_t)3 * 4 * sizeof(float) atIndex:1];
        [enc setBuffer:ds_markov_dflare_norm offset:0 atIndex:2];
        [enc setBuffer:ds_f_rnn offset:0 atIndex:3];
        [enc setBytes:&fmp length:sizeof(fmp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t z_rank = (uint32_t)ds_rank;
        [enc setComputePipelineState:pso_zero_bf16];
        [enc setBuffer:ds_rnn_state offset:0 atIndex:0];
        [enc setBytes:&z_rank length:sizeof(z_rank) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(z_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t rnn_in_dim = (uint32_t)(2 * ds_rank + 2 * ds_hidden);
        MarkovInParams mip{(uint32_t)ds_rank, D};
        MarkovArgParams map{(uint32_t)ds_vocab_size, ds_draft_to_target ? 1u : 0u};

        for (int s = 0; s < num_draft; ++s) {
            id<MTLBuffer> prev_buf = (s == 0) ? ds_anchor_tok : ds_draft_tok;
            size_t prev_off = (s == 0) ? 0 : (size_t)(s - 1) * sizeof(int32_t);
            [enc setComputePipelineState:pso_assemble_markov];
            [enc setBuffer:ds_rnn_state offset:0 atIndex:0];
            [enc setBuffer:ds_markov_w1 offset:0 atIndex:1];
            [enc setBuffer:prev_buf offset:prev_off atIndex:2];
            [enc setBuffer:ds_x offset:(size_t)(s + 1) * D * 2 atIndex:3];
            [enc setBuffer:ds_f_rnn offset:0 atIndex:4];
            [enc setBuffer:ds_rnn_in offset:0 atIndex:5];
            [enc setBytes:&mip length:sizeof(mip) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(rnn_in_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_bf16(enc, ds_rnn_in, 0, ds_rnn_proj_w, 0, nil, 0, ds_rnn_raw, 0,
                               1u, (uint32_t)(3 * ds_rank), rnn_in_dim, true);

            [enc setComputePipelineState:pso_markov_gate];
            [enc setBuffer:ds_rnn_raw offset:0 atIndex:0];
            [enc setBuffer:ds_rnn_proj_b offset:0 atIndex:1];
            [enc setBuffer:ds_rnn_state offset:0 atIndex:2];
            [enc setBuffer:ds_rnn_latent offset:0 atIndex:3];
            [enc setBytes:&z_rank length:sizeof(z_rank) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(z_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_fp8(enc, ds_rnn_latent, 0, ds_fold_w_fp8, 0, ds_fold_w_sc, 0, nil, 0, ds_markov_bias, 0,
                              1u, (uint32_t)ds_vocab_size, (uint32_t)ds_rank, true);

            [enc setComputePipelineState:pso_markov_argmax];
            [enc setBuffer:ds_base_logits offset:(size_t)s * (size_t)ds_vocab_size * 2 atIndex:0];
            [enc setBuffer:ds_fold_b offset:0 atIndex:1];
            [enc setBuffer:ds_markov_bias offset:0 atIndex:2];
            [enc setBuffer:(ds_draft_to_target ? ds_draft_to_target : b_dummy) offset:0 atIndex:3];
            [enc setBuffer:ds_draft_tok offset:(size_t)s * sizeof(int32_t) atIndex:4];
            [enc setBytes:&map length:sizeof(map) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        commit_and_wait(cb);
        memcpy(h_out_drafts, ds_draft_tok.contents, (size_t)num_draft * sizeof(int32_t));
    }

    static bool is_ascii_bpe_token_metal(const std::string& s) {
        if (s.empty()) return false;
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c >= 33 && c <= 126) {
                ++i;
            } else if (c == 0xC4 && i + 1 < s.size()) {
                unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
                if (c1 == 0xA0 || c1 == 0x8A || c1 == 0x89 || c1 == 0x8D) {
                    i += 2;
                } else {
                    return false;
                }
            } else {
                return false;
            }
        }
        return true;
    }

    static bool is_pure_digits_token_metal(const std::string& s) {
        if (s.empty()) return false;
        for (unsigned char c : s) {
            if (c < '0' || c > '9') return false;
        }
        return true;
    }

    static std::string parse_json_token_str_metal(const std::string& content, size_t& p) {
        size_t n = content.size();
        std::string tok;
        tok.reserve(32);
        while (p < n && content[p] != '"') {
            if (content[p] == '\\' && p + 1 < n) {
                char esc = content[p + 1];
                if (esc == 'u' && p + 6 <= n) {
                    unsigned int cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = content[p + 2 + k];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned int)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned int)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned int)(h - 'A' + 10);
                    }
                    if (cp == 0x0120) { tok.push_back((char)0xC4); tok.push_back((char)0xA0); }
                    else if (cp == 0x010A) { tok.push_back((char)0xC4); tok.push_back((char)0x8A); }
                    else if (cp == 0x0109) { tok.push_back((char)0xC4); tok.push_back((char)0x89); }
                    else if (cp == 0x010D) { tok.push_back((char)0xC4); tok.push_back((char)0x8D); }
                    else if (cp >= 33 && cp <= 126) { tok.push_back((char)cp); }
                    else { tok.push_back((char)0xFF); }
                    p += 6;
                    continue;
                }
                tok.push_back(esc);
                p += 2;
                continue;
            }
            tok.push_back(content[p++]);
        }
        if (p < n && content[p] == '"') ++p;
        return tok;
    }

    static std::vector<int32_t> build_hot_draft_vocab_map_metal(
        int vocab_size, int hot_size, const std::string& tokenizer_json_path, int special_start = 199998)
    {
        if (hot_size <= 0 || hot_size >= vocab_size || tokenizer_json_path.empty()) return {};
        int n_special = (vocab_size > special_start) ? (vocab_size - special_start) : 0;
        if (n_special >= hot_size) n_special = 0;

        std::ifstream tf(tokenizer_json_path, std::ios::binary);
        if (!tf) return {};
        std::string content((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        std::unordered_map<std::string, int> use_cnt;
        size_t mpos = content.find("\"merges\"");
        if (mpos != std::string::npos) {
            size_t arr = content.find('[', mpos + 8);
            if (arr != std::string::npos) {
                use_cnt.reserve(262144);
                size_t p = arr + 1;
                size_t n = content.size();
                int depth = 1;
                while (p < n && depth > 0) {
                    char ch = content[p];
                    if (ch == '[') { ++depth; ++p; }
                    else if (ch == ']') { --depth; ++p; }
                    else if (ch == '"') {
                        ++p;
                        std::string s = parse_json_token_str_metal(content, p);
                        size_t sp = s.find(' ');
                        if (sp != std::string::npos && depth == 1) {
                            use_cnt[s.substr(0, sp)]++;
                            use_cnt[s.substr(sp + 1)]++;
                        } else {
                            use_cnt[std::move(s)]++;
                        }
                    } else {
                        ++p;
                    }
                }
            }
        }
        size_t vpos = content.find("\"vocab\"");
        if (vpos == std::string::npos) return {};
        size_t brace = content.find('{', vpos + 7);
        if (brace == std::string::npos) return {};

        std::vector<std::tuple<int, int, int, int32_t>> scored;
        scored.reserve((size_t)vocab_size);
        for (int tid = special_start; tid < special_start + n_special; ++tid) {
            scored.emplace_back(0, 0, 0, tid);
        }
        size_t p = brace + 1;
        size_t n = content.size();
        while (p < n) {
            while (p < n && (content[p] == ' ' || content[p] == '\n' || content[p] == '\r' || content[p] == '\t' || content[p] == ',')) ++p;
            if (p >= n || content[p] == '}') break;
            if (content[p] != '"') { ++p; continue; }
            ++p;
            std::string tok = parse_json_token_str_metal(content, p);
            while (p < n && content[p] != ':') ++p;
            if (p < n && content[p] == ':') ++p;
            while (p < n && (content[p] == ' ' || content[p] == '\t')) ++p;
            int32_t tid = 0;
            bool has_num = false;
            while (p < n && content[p] >= '0' && content[p] <= '9') {
                tid = tid * 10 + (content[p++] - '0');
                has_num = true;
            }
            if (!has_num || tid < 0 || tid >= special_start) continue;
            auto it = use_cnt.find(tok);
            int uc = (it != use_cnt.end()) ? it->second : 0;
            if (tid < 10000) {
                scored.emplace_back(1, 0, 0, tid);
            } else if (is_pure_digits_token_metal(tok)) {
                scored.emplace_back(2, (int)tok.size(), 0, tid);
            } else if (tid >= 149860 && is_ascii_bpe_token_metal(tok)) {
                scored.emplace_back(3, 0, 0, tid);
            } else if (is_ascii_bpe_token_metal(tok)) {
                scored.emplace_back(4, -uc, (int)tok.size(), tid);
            } else {
                scored.emplace_back(5, -uc, 0, tid);
            }
        }
        if ((int)scored.size() < hot_size) return {};
        std::nth_element(scored.begin(), scored.begin() + hot_size, scored.end());
        scored.resize((size_t)hot_size);
        std::vector<int32_t> h_map;
        h_map.reserve((size_t)hot_size);
        for (const auto& e : scored) h_map.push_back(std::get<3>(e));
        std::sort(h_map.begin(), h_map.end());
        return h_map;
    }

    void load_dflash2(const std::string& df2_dir, const InklingConfig& cfg,
                      int max_ctx_chunk, int n_ds_slots, const std::string& tokenizer_json_path)
    {
        auto t0 = std::chrono::steady_clock::now();
        dspark_slots = n_ds_slots;
        df2_vocab_unpadded = cfg.unpadded_vocab_size;
        df2_hidden = cfg.hidden_size;
        SafetensorsFile dfst;
        dfst.open(df2_dir + "/model.safetensors");

        df2_fc = load_tensor(dfst, "fc.weight");
        df2_hidden_norm = load_tensor(dfst, "hidden_norm.weight");
        df2_final_norm = load_tensor(dfst, "norm.weight");
        df2_sel_hproj = load_tensor(dfst, "candidate_selector.hidden_projection.weight");
        df2_sel_pred_cb = load_tensor(dfst, "candidate_selector.predecessor_codebook");
        df2_sel_succ_cb = load_tensor(dfst, "candidate_selector.successor_codebook");

        int q_dim = df2_heads * df2_head_dim;
        int kv_dim = df2_kv_heads * df2_head_dim;
        df2_layers.resize(df2_num_layers);

        id<MTLCommandBuffer> qcb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> qenc = [qcb computeCommandEncoder];
        auto load_q_fp8 = [&](const std::string& name, uint32_t N, uint32_t K,
                              id<MTLBuffer> __strong& fp8, id<MTLBuffer> __strong& sc) {
            id<MTLBuffer> raw = load_tensor(dfst, name);
            fp8 = alloc_shared((size_t)N * K);
            sc = alloc_shared((size_t)N * sizeof(float));
            quantize_rowwise_fp8(qenc, raw, fp8, sc, N, K);
        };

        for (int i = 0; i < df2_num_layers; ++i) {
            auto& lw = df2_layers[i];
            std::string p = "layers." + std::to_string(i) + ".";
            lw.input_ln = load_tensor(dfst, p + "input_layernorm.weight");
            lw.post_ln = load_tensor(dfst, p + "post_attention_layernorm.weight");
            lw.q_norm = load_tensor(dfst, p + "self_attn.q_norm.weight");
            lw.k_norm = load_tensor(dfst, p + "self_attn.k_norm.weight");
            lw.attn_conv_base = load_tensor(dfst, p + "attention_conv.base_kernel");
            lw.attn_conv_proj = load_tensor(dfst, p + "attention_conv.kernel_projection.weight");
            lw.mlp_conv_base = load_tensor(dfst, p + "mlp_conv.base_kernel");
            lw.mlp_conv_proj = load_tensor(dfst, p + "mlp_conv.kernel_projection.weight");
            lw.k_proj_bf16 = load_tensor(dfst, p + "self_attn.k_proj.weight");
            lw.v_proj_bf16 = load_tensor(dfst, p + "self_attn.v_proj.weight");

            load_q_fp8(p + "self_attn.q_proj.weight", (uint32_t)q_dim, (uint32_t)df2_hidden, lw.q_fp8, lw.q_sc);
            lw.k_fp8 = alloc_shared((size_t)kv_dim * df2_hidden);
            lw.k_sc = alloc_shared((size_t)kv_dim * sizeof(float));
            quantize_rowwise_fp8(qenc, lw.k_proj_bf16, lw.k_fp8, lw.k_sc, (uint32_t)kv_dim, (uint32_t)df2_hidden);
            lw.v_fp8 = alloc_shared((size_t)kv_dim * df2_hidden);
            lw.v_sc = alloc_shared((size_t)kv_dim * sizeof(float));
            quantize_rowwise_fp8(qenc, lw.v_proj_bf16, lw.v_fp8, lw.v_sc, (uint32_t)kv_dim, (uint32_t)df2_hidden);
            load_q_fp8(p + "self_attn.o_proj.weight", (uint32_t)df2_hidden, (uint32_t)q_dim, lw.o_fp8, lw.o_sc);
            load_q_fp8(p + "mlp.gate_proj.weight", (uint32_t)df2_inter, (uint32_t)df2_hidden, lw.g_fp8, lw.g_sc);
            load_q_fp8(p + "mlp.up_proj.weight", (uint32_t)df2_inter, (uint32_t)df2_hidden, lw.u_fp8, lw.u_sc);
            load_q_fp8(p + "mlp.down_proj.weight", (uint32_t)df2_hidden, (uint32_t)df2_inter, lw.d_fp8, lw.d_sc);
        }
        [qenc endEncoding];
        commit_and_wait(qcb);

        df2_kv_cap = df2_window + df2_block + 16;
        df2_k_cache.resize(df2_num_layers);
        df2_v_cache.resize(df2_num_layers);
        if (num_snapshots > 0) {
            df2_k_snap.resize(df2_num_layers);
            df2_v_snap.resize(df2_num_layers);
        }
        for (int i = 0; i < df2_num_layers; ++i) {
            size_t sz = (size_t)dspark_slots * (size_t)df2_kv_cap * kv_dim * 2;
            df2_k_cache[i] = alloc_shared(sz);
            df2_v_cache[i] = alloc_shared(sz);
            if (num_snapshots > 0) {
                size_t snap_sz = (size_t)num_snapshots * (size_t)df2_kv_cap * kv_dim * 2;
                df2_k_snap[i] = alloc_shared(snap_sz);
                df2_v_snap[i] = alloc_shared(snap_sz);
            }
        }

        df2_ctx_cat = alloc_shared((size_t)max_ctx_chunk * 4 * df2_hidden * 2);
        df2_ctx_fc = alloc_shared((size_t)max_ctx_chunk * df2_hidden * 2);
        df2_ctx_norm = alloc_shared((size_t)max_ctx_chunk * df2_hidden * 2);
        df2_ctx_k = alloc_shared((size_t)max_ctx_chunk * kv_dim * 2);
        df2_ctx_v = alloc_shared((size_t)max_ctx_chunk * kv_dim * 2);
        df2_tok_ids = alloc_shared((size_t)df2_block * sizeof(int32_t));
        df2_res = alloc_shared((size_t)df2_block * df2_hidden * 2);
        df2_x = alloc_shared((size_t)df2_block * df2_hidden * 2);
        df2_xc = alloc_shared((size_t)df2_block * df2_hidden * 2);
        df2_dyn = alloc_shared((size_t)df2_block * 4 * (df2_hidden / df2_group_size) * 2);
        df2_q = alloc_shared((size_t)df2_block * q_dim * 2);
        df2_k = alloc_shared((size_t)df2_block * kv_dim * 2);
        df2_v = alloc_shared((size_t)df2_block * kv_dim * 2);
        df2_attn_out = alloc_shared((size_t)df2_block * q_dim * 2);
        df2_proj_out = alloc_shared((size_t)df2_block * df2_hidden * 2);
        df2_mlp_g = alloc_shared((size_t)df2_block * df2_inter * 2);
        df2_mlp_u = alloc_shared((size_t)df2_block * df2_inter * 2);
        if (df2_sel_rank <= 0) {
            throw std::runtime_error("DFlash2 invalid df2_sel_rank");
        }
        df2_h_sel = alloc_shared((size_t)df2_block * (size_t)df2_sel_rank * 2);
        df2_sel_pv.resize(static_cast<size_t>(df2_sel_rank));
        df2_top_v = alloc_shared((size_t)df2_block * 16 * sizeof(float));
        df2_top_i = alloc_shared((size_t)df2_block * 16 * sizeof(int32_t));
        df2_part_v = alloc_shared((size_t)df2_block * 32 * 16 * sizeof(float));
        df2_part_i = alloc_shared((size_t)df2_block * 32 * 16 * sizeof(int32_t));

        int hot_vocab = 65536;
        if (const char* env_hot = std::getenv("WARPGRID_DFLASH2_HOT_VOCAB"); env_hot && env_hot[0] != '\0') {
            hot_vocab = std::atoi(env_hot);
        }
        df2_hot_map = build_hot_draft_vocab_map_metal(df2_vocab_unpadded, hot_vocab, tokenizer_json_path);
        df2_hot_vocab_size = (int)df2_hot_map.size();
        if (df2_hot_vocab_size > 0 && unembed_fp8 != nil && unembed_sc != nil) {
            df2_hot_unembed_fp8 = alloc_shared((size_t)df2_hot_vocab_size * (size_t)df2_hidden);
            df2_hot_unembed_sc = alloc_shared((size_t)df2_hot_vocab_size * sizeof(float));
            const uint8_t* src_u8 = static_cast<const uint8_t*>(unembed_fp8.contents);
            const float* src_sc = static_cast<const float*>(unembed_sc.contents);
            uint8_t* dst_u8 = static_cast<uint8_t*>(df2_hot_unembed_fp8.contents);
            float* dst_sc = static_cast<float*>(df2_hot_unembed_sc.contents);
            for (int r = 0; r < df2_hot_vocab_size; ++r) {
                int32_t tid = df2_hot_map[r];
                memcpy(dst_u8 + (size_t)r * (size_t)df2_hidden, src_u8 + (size_t)tid * (size_t)df2_hidden, (size_t)df2_hidden);
                dst_sc[r] = src_sc[tid];
            }
        } else {
            df2_hot_map.clear();
            df2_hot_vocab_size = 0;
        }

        df2_loaded = true;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[warpgrid-metal] Loaded DFlash2 drafter (%d layers, W8A16 FP8, block=%d, SWA=%d, draft_vocab=%d, slots=%d) in %.2f s\n",
                df2_num_layers, df2_block, df2_window, df2_hot_vocab_size > 0 ? df2_hot_vocab_size : df2_vocab_unpadded, dspark_slots, sec);
    }

    void store_dflash2_context_kv(size_t aux_off_bytes, uint32_t aux_stride, int T, int start_pos, int slot_id) {
        uint32_t D = (uint32_t)df2_hidden;
        if (T > df2_window) {
            int skip = T - df2_window;
            aux_off_bytes += (size_t)skip * D * 2;
            start_pos += skip;
            T = df2_window;
        }
        uint32_t kv_dim = (uint32_t)(df2_kv_heads * df2_head_dim);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        Df2ConcatParams cp{(uint32_t)T, D, aux_stride};
        [enc setComputePipelineState:pso_df2_concat];
        [enc setBuffer:b_aux_states offset:aux_off_bytes atIndex:0];
        [enc setBuffer:df2_ctx_cat offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(4u * D, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_linear_bf16(enc, df2_ctx_cat, 0, df2_fc, 0, df2_ctx_fc, 0, nil, 0, (uint32_t)T, D, 4u * D, false);

        RmsParams rp{(uint32_t)T, D, df2_eps};
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:df2_ctx_fc offset:0 atIndex:0];
        [enc setBuffer:df2_hidden_norm offset:0 atIndex:1];
        [enc setBuffer:df2_ctx_norm offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int i = 0; i < df2_num_layers; ++i) {
            const auto& lw = df2_layers[i];
            size_t slot_off = (size_t)slot_id * (size_t)df2_kv_cap * kv_dim * 2;
            if (T <= 8) {
                encode_linear_fp8(enc, df2_ctx_norm, 0, lw.k_fp8, 0, lw.k_sc, 0, df2_ctx_k, 0, nil, 0, (uint32_t)T, kv_dim, D, false);
                encode_linear_fp8(enc, df2_ctx_norm, 0, lw.v_fp8, 0, lw.v_sc, 0, df2_ctx_v, 0, nil, 0, (uint32_t)T, kv_dim, D, false);
            } else {
                encode_linear_bf16(enc, df2_ctx_norm, 0, lw.k_proj_bf16, 0, df2_ctx_k, 0, nil, 0, (uint32_t)T, kv_dim, D, false);
                encode_linear_bf16(enc, df2_ctx_norm, 0, lw.v_proj_bf16, 0, df2_ctx_v, 0, nil, 0, (uint32_t)T, kv_dim, D, false);
            }

            QkRopeParams qrp{(uint32_t)start_pos, (uint32_t)T, (uint32_t)df2_kv_heads, (uint32_t)df2_head_dim, df2_rope_theta, df2_eps};
            [enc setComputePipelineState:pso_qk_rope];
            [enc setBuffer:df2_ctx_k offset:0 atIndex:0];
            [enc setBuffer:lw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)df2_kv_heads, (uint32_t)T, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(df2_head_dim / 2), 1, 1)];

            DraftWriteKvParams wkp{(uint32_t)start_pos, (uint32_t)T, (uint32_t)df2_kv_cap, 1u, kv_dim};
            [enc setComputePipelineState:pso_draft_write_kv];
            [enc setBuffer:df2_ctx_k offset:0 atIndex:0];
            [enc setBuffer:df2_ctx_v offset:0 atIndex:1];
            [enc setBuffer:df2_k_cache[i] offset:slot_off atIndex:2];
            [enc setBuffer:df2_v_cache[i] offset:slot_off atIndex:3];
            [enc setBytes:&wkp length:sizeof(wkp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(kv_dim, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        commit_async(cb);
    }

    void run_dflash2_draft(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                           DraftTokenDist* h_out_q = nullptr) {
        int nd = std::max(1, std::min(df2_block - 1, num_draft));
        uint32_t B = (uint32_t)(nd + 1);
        uint32_t D = (uint32_t)df2_hidden;
        uint32_t q_dim = (uint32_t)(df2_heads * df2_head_dim);
        uint32_t kv_dim = (uint32_t)(df2_kv_heads * df2_head_dim);
        uint32_t dyn_dim = 4u * (D / (uint32_t)df2_group_size);

        int32_t* tids = static_cast<int32_t*>(df2_tok_ids.contents);
        tids[0] = anchor_tok;
        for (uint32_t i = 1; i < B; ++i) tids[i] = df2_mask_id;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        RmsParams erp{B, D, df2_eps};
        [enc setComputePipelineState:pso_embed_norm];
        [enc setBuffer:df2_tok_ids offset:0 atIndex:0];
        [enc setBuffer:embed_w offset:0 atIndex:1];
        [enc setBuffer:embed_norm_w offset:0 atIndex:2];
        [enc setBuffer:df2_res offset:0 atIndex:3];
        [enc setBytes:&erp length:sizeof(erp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int i = 0; i < df2_num_layers; ++i) {
            const auto& lw = df2_layers[i];
            size_t slot_off = (size_t)slot_id * (size_t)df2_kv_cap * kv_dim * 2;

            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:df2_res offset:0 atIndex:0];
            [enc setBuffer:lw.input_ln offset:0 atIndex:1];
            [enc setBuffer:df2_x offset:0 atIndex:2];
            [enc setBytes:&erp length:sizeof(erp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_bf16(enc, df2_x, 0, lw.attn_conv_proj, 0, df2_dyn, 0, nil, 0, B, dyn_dim, D, false);
            Df2ConvParams cv0{B, D, (uint32_t)df2_group_size, 0u};
            [enc setComputePipelineState:pso_df2_conv];
            [enc setBuffer:df2_x offset:0 atIndex:0];
            [enc setBuffer:lw.attn_conv_base offset:0 atIndex:1];
            [enc setBuffer:df2_dyn offset:0 atIndex:2];
            [enc setBuffer:df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_fp8(enc, df2_xc, 0, lw.q_fp8, 0, lw.q_sc, 0, df2_q, 0, nil, 0, B, q_dim, D, false);
            encode_linear_fp8(enc, df2_xc, 0, lw.k_fp8, 0, lw.k_sc, 0, df2_k, 0, nil, 0, B, kv_dim, D, false);
            encode_linear_fp8(enc, df2_xc, 0, lw.v_fp8, 0, lw.v_sc, 0, df2_v, 0, nil, 0, B, kv_dim, D, false);

            QkRopeParams qrp_q{(uint32_t)anchor_pos, B, (uint32_t)df2_heads, (uint32_t)df2_head_dim, df2_rope_theta, df2_eps};
            [enc setComputePipelineState:pso_qk_rope];
            [enc setBuffer:df2_q offset:0 atIndex:0];
            [enc setBuffer:lw.q_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_q length:sizeof(qrp_q) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)df2_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(df2_head_dim / 2), 1, 1)];

            QkRopeParams qrp_k{(uint32_t)anchor_pos, B, (uint32_t)df2_kv_heads, (uint32_t)df2_head_dim, df2_rope_theta, df2_eps};
            [enc setComputePipelineState:pso_qk_rope];
            [enc setBuffer:df2_k offset:0 atIndex:0];
            [enc setBuffer:lw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_k length:sizeof(qrp_k) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)df2_kv_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(df2_head_dim / 2), 1, 1)];

            DraftAttnParams dap{(uint32_t)anchor_pos, B, (uint32_t)df2_kv_cap, 1u, (uint32_t)df2_window,
                                (uint32_t)df2_heads, (uint32_t)df2_kv_heads, (uint32_t)df2_head_dim};
            [enc setComputePipelineState:pso_df2_attn];
            [enc setBuffer:df2_q offset:0 atIndex:0];
            [enc setBuffer:df2_k offset:0 atIndex:1];
            [enc setBuffer:df2_v offset:0 atIndex:2];
            [enc setBuffer:df2_k_cache[i] offset:slot_off atIndex:3];
            [enc setBuffer:df2_v_cache[i] offset:slot_off atIndex:4];
            [enc setBuffer:df2_attn_out offset:0 atIndex:5];
            [enc setBytes:&dap length:sizeof(dap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)df2_heads, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            encode_linear_fp8(enc, df2_attn_out, 0, lw.o_fp8, 0, lw.o_sc, 0, df2_proj_out, 0, nil, 0, B, D, q_dim, false);

            Df2ConvParams cv1{B, D, (uint32_t)df2_group_size, 1u};
            [enc setComputePipelineState:pso_df2_conv];
            [enc setBuffer:df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:lw.attn_conv_base offset:(size_t)2 * D * 2 atIndex:1];
            [enc setBuffer:df2_dyn offset:0 atIndex:2];
            [enc setBuffer:df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_add_rmsnorm];
            [enc setBuffer:df2_xc offset:0 atIndex:0];
            [enc setBuffer:df2_res offset:0 atIndex:1];
            [enc setBuffer:lw.post_ln offset:0 atIndex:2];
            [enc setBuffer:df2_x offset:0 atIndex:3];
            [enc setBytes:&erp length:sizeof(erp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_bf16(enc, df2_x, 0, lw.mlp_conv_proj, 0, df2_dyn, 0, nil, 0, B, dyn_dim, D, false);
            [enc setComputePipelineState:pso_df2_conv];
            [enc setBuffer:df2_x offset:0 atIndex:0];
            [enc setBuffer:lw.mlp_conv_base offset:0 atIndex:1];
            [enc setBuffer:df2_dyn offset:0 atIndex:2];
            [enc setBuffer:df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_fp8(enc, df2_xc, 0, lw.g_fp8, 0, lw.g_sc, 0, df2_mlp_g, 0, nil, 0, B, (uint32_t)df2_inter, D, false);
            encode_linear_fp8(enc, df2_xc, 0, lw.u_fp8, 0, lw.u_sc, 0, df2_mlp_u, 0, nil, 0, B, (uint32_t)df2_inter, D, false);

            uint32_t n_inter = B * (uint32_t)df2_inter;
            [enc setComputePipelineState:pso_silu_mul];
            [enc setBuffer:df2_mlp_g offset:0 atIndex:0];
            [enc setBuffer:df2_mlp_u offset:0 atIndex:1];
            [enc setBytes:&n_inter length:sizeof(n_inter) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_inter, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear_fp8(enc, df2_mlp_g, 0, lw.d_fp8, 0, lw.d_sc, 0, df2_proj_out, 0, nil, 0, B, D, (uint32_t)df2_inter, false);

            [enc setComputePipelineState:pso_df2_conv];
            [enc setBuffer:df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:lw.mlp_conv_base offset:(size_t)2 * D * 2 atIndex:1];
            [enc setBuffer:df2_dyn offset:0 atIndex:2];
            [enc setBuffer:df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t bd_n = B * D;
            [enc setComputePipelineState:pso_add_bf16];
            [enc setBuffer:df2_res offset:0 atIndex:0];
            [enc setBuffer:df2_xc offset:0 atIndex:1];
            [enc setBuffer:df2_res offset:0 atIndex:2];
            [enc setBytes:&bd_n length:sizeof(bd_n) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(bd_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        RmsParams nrp{(uint32_t)nd, D, df2_eps};
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:df2_res offset:(size_t)D * 2 atIndex:0];
        [enc setBuffer:df2_final_norm offset:0 atIndex:1];
        [enc setBuffer:df2_x offset:0 atIndex:2];
        [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t draft_v = (df2_hot_vocab_size > 0) ? (uint32_t)df2_hot_vocab_size : (uint32_t)df2_vocab_unpadded;
        id<MTLBuffer> head_fp8 = (df2_hot_vocab_size > 0) ? df2_hot_unembed_fp8 : unembed_fp8;
        id<MTLBuffer> head_sc = (df2_hot_vocab_size > 0) ? df2_hot_unembed_sc : unembed_sc;
        encode_linear_fp8(enc, df2_x, 0, head_fp8, 0, head_sc, 0, nil, 0, b_logits, 0,
                          (uint32_t)nd, draft_v, D, true);
        encode_linear_bf16(enc, df2_x, 0, df2_sel_hproj, 0, df2_h_sel, 0, nil, 0,
                           (uint32_t)nd, (uint32_t)df2_sel_rank, D, false);

        Df2TopKSplitParams tksp{(uint32_t)nd, draft_v, 32u};
        [enc setComputePipelineState:pso_df2_topk16_split];
        [enc setBuffer:b_logits offset:0 atIndex:0];
        [enc setBuffer:df2_part_v offset:0 atIndex:1];
        [enc setBuffer:df2_part_i offset:0 atIndex:2];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32u, (uint32_t)nd, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_df2_topk16_merge];
        [enc setBuffer:df2_part_v offset:0 atIndex:0];
        [enc setBuffer:df2_part_i offset:0 atIndex:1];
        [enc setBuffer:df2_top_v offset:0 atIndex:2];
        [enc setBuffer:df2_top_i offset:0 atIndex:3];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        commit_and_wait(cb);

        const float* top_v = static_cast<const float*>(df2_top_v.contents);
        const int32_t* top_i = static_cast<const int32_t*>(df2_top_i.contents);
        const uint16_t* h_sel = static_cast<const uint16_t*>(df2_h_sel.contents);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(df2_sel_pred_cb.contents);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(df2_sel_succ_cb.contents);

        if (df2_sel_rank <= 0) {
            throw std::runtime_error("draft_tokens: invalid df2_sel_rank");
        }
        if (df2_sel_pv.size() < static_cast<size_t>(df2_sel_rank)) {
            df2_sel_pv.resize(static_cast<size_t>(df2_sel_rank));
        }
        float* pv = df2_sel_pv.data();
        int32_t pred = anchor_tok;
        for (int pos = 0; pos < nd; ++pos) {
            const uint16_t* pr = pred_cb + (size_t)pred * (size_t)df2_sel_rank;
            const uint16_t* hr = h_sel + (size_t)pos * (size_t)df2_sel_rank;
            for (int r = 0; r < df2_sel_rank; ++r) {
                pv[r] = bf16_bits_to_f32(pr[r]) * bf16_bits_to_f32(hr[r]);
            }
            float scs[16];
            float best_s = -1e30f;
            int32_t first_idx = top_i[pos * 16];
            int32_t best_tok = (df2_hot_vocab_size > 0) ? df2_hot_map[first_idx] : first_idx;
            for (int k = 0; k < 16; ++k) {
                int32_t raw_id = top_i[pos * 16 + k];
                int32_t cid = (df2_hot_vocab_size > 0) ? df2_hot_map[raw_id] : raw_id;
                const uint16_t* sr = succ_cb + (size_t)cid * (size_t)df2_sel_rank;
                float corr = 0.0f;
                for (int r = 0; r < df2_sel_rank; ++r) {
                    corr += pv[r] * bf16_bits_to_f32(sr[r]);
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
};

Inkling2Model::Inkling2Model() : impl_(std::make_unique<Impl>()) {}
Inkling2Model::~Inkling2Model() = default;

void Inkling2Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        max_seq_len = max_seq;
        max_slots = clamp_max_slots(n_slots);
        if (low_mem && !max_slots_explicit && max_slots > 1) {
            max_slots = 1;
        }
        if (low_mem && !max_chunk_explicit && max_chunk > 256) {
            max_chunk = 256;
        }
        max_batch_tokens = std::max(max_chunk, max_slots);

        cfg = InklingConfig::load(model_dir + "/config.json");
        st.open_dir(model_dir);
        impl_->st_ptr = &st;

        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) throw std::runtime_error("No Apple Metal device available");
        impl_->gpu_ws_gib = (double)impl_->device.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0);
        impl_->gpu_max_tg = (uint32_t)impl_->device.maxThreadsPerThreadgroup.width;
        impl_->gpu_is_apple9 = [impl_->device supportsFamily:MTLGPUFamilyApple9];
        impl_->gpu_low_mem = low_mem || (impl_->gpu_ws_gib <= 24.0);
        impl_->queue = [impl_->device newCommandQueue];

        std::vector<int> layer_qkind(static_cast<size_t>(cfg.num_hidden_layers), 4);
        std::vector<size_t> layer_moe_bytes(static_cast<size_t>(cfg.num_hidden_layers), 0);
        std::vector<int> outer_layer_ids;
        size_t outer_bytes_by_qk[9] = {};
        size_t outer_moe_bytes = 0;
        size_t core_moe_bytes = 0;
        size_t vision_bytes = 0;
        for (const auto& kv : st.tensors()) {
            if (kv.first.rfind("model.visual.", 0) == 0) {
                vision_bytes += kv.second.nbytes;
            }
        }
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string ep = "model.llm.layers." + std::to_string(i) + ".mlp.experts.";
            size_t b = 0;
            int qk = 4;
            if (st.has(ep + "w13_q3_lo")) {
                qk = 3;
                b = st.info(ep + "w13_q3_lo").nbytes + st.info(ep + "w13_q3_hi").nbytes +
                    st.info(ep + "w13_q3_scale").nbytes + st.info(ep + "w13_q3_min").nbytes +
                    st.info(ep + "w2_q3_lo").nbytes + st.info(ep + "w2_q3_hi").nbytes +
                    st.info(ep + "w2_q3_scale").nbytes + st.info(ep + "w2_q3_min").nbytes;
            } else if (st.has(ep + "w13_q2_weight")) {
                qk = 2;
                b = st.info(ep + "w13_q2_weight").nbytes + st.info(ep + "w13_q2_scale").nbytes +
                    st.info(ep + "w13_q2_min").nbytes + st.info(ep + "w2_q2_weight").nbytes +
                    st.info(ep + "w2_q2_scale").nbytes + st.info(ep + "w2_q2_min").nbytes;
            } else {
                bool is_mx = (st.info(ep + "w13_weight").dtype == "F8_E4M3");
                qk = is_mx ? 8 : 4;
                b = st.info(ep + "w13_weight").nbytes + st.info(ep + "w13_weight_scale").nbytes +
                    st.info(ep + "w2_weight").nbytes + st.info(ep + "w2_weight_scale").nbytes;
                if (!is_mx) {
                    b += st.info(ep + "w13_weight_amax").nbytes + st.info(ep + "w2_weight_amax").nbytes;
                }
            }
            layer_qkind[static_cast<size_t>(i)] = qk;
            layer_moe_bytes[static_cast<size_t>(i)] = b;
            if (cfg.is_loop_core(i)) {
                core_moe_bytes += b;
            } else {
                outer_bytes_by_qk[qk] += b;
            }
        }
        int dominant_outer_qkind = 0;
        size_t best_qk_bytes = 0;
        for (int qk : {3, 2, 4, 8}) {
            if (outer_bytes_by_qk[qk] > best_qk_bytes) {
                best_qk_bytes = outer_bytes_by_qk[qk];
                dominant_outer_qkind = qk;
            }
        }
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            if (!cfg.is_loop_core(i) && layer_qkind[static_cast<size_t>(i)] == dominant_outer_qkind) {
                outer_layer_ids.push_back(i);
                outer_moe_bytes += layer_moe_bytes[static_cast<size_t>(i)];
            }
        }

        MetalMemoryPlan mem_plan;
        std::vector<bool> cold_layer_mask(static_cast<size_t>(cfg.num_hidden_layers), false);
        {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            int n_global_visits = 0;
            int n_local_visits = 0;
            for (int i = 0; i < cfg.loop_core_start; ++i) (cfg.is_local(i) ? n_local_visits : n_global_visits)++;
            for (int p = 0; p < cfg.loop_num_passes; ++p)
                for (int i = cfg.loop_core_start; i < cfg.loop_core_end; ++i) (cfg.is_local(i) ? n_local_visits : n_global_visits)++;
            for (int i = cfg.loop_core_end; i < cfg.num_hidden_layers; ++i) (cfg.is_local(i) ? n_local_visits : n_global_visits)++;

            MetalMemoryPlanInput pin;
            pin.phys_ram_gib = (double)[[NSProcessInfo processInfo] physicalMemory] / kGiB;
            pin.gpu_ws_gib = impl_->gpu_ws_gib;
            size_t total_st_bytes = st.total_file_bytes();
            pin.file_gib = (total_st_bytes > 0) ? ((double)total_st_bytes / kGiB) : 18.0;
            pin.outer_moe_gib = (double)outer_moe_bytes / kGiB;
            pin.core_moe_gib = (double)core_moe_bytes / kGiB;
            pin.vision_gib = (double)vision_bytes / kGiB;
            pin.n_outer_layers = static_cast<int>(outer_layer_ids.size());
            pin.n_experts_per_layer = cfg.n_routed_experts;
            if (!outer_layer_ids.empty() && cfg.n_routed_experts > 0) {
                pin.expert_bytes = layer_moe_bytes[static_cast<size_t>(outer_layer_ids[0])] / static_cast<size_t>(cfg.n_routed_experts);
            }
            pin.n_global_visits = n_global_visits;
            pin.n_local_visits = n_local_visits;
            pin.kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            pin.num_kv_heads = cfg.num_key_value_heads;
            pin.sliding_window_size = cfg.sliding_window_size;
            pin.max_batch_tokens = max_batch_tokens;
            pin.has_dflash2 = !dflash2_dir.empty();
            pin.has_dspark = (draft_k > 0);
            pin.has_vision = cfg.has_vision && st.has("model.visual.proj_out.weight");
            pin.disable_vision = disable_vision;
            pin.requested_slots = max_slots;
            pin.requested_seq = max_seq_len;
            pin.low_mem_flag = low_mem;
            pin.hybrid_flag = hybrid_moe;
            pin.no_hybrid_flag = no_hybrid_moe;
            pin.vram_budget_gb = vram_budget_gb;
            pin.ssd_cache_enabled = !ssd_cache_dir.empty();
            pin.kv_int4 = kv_int4;

            int orig_slots = max_slots;
            int orig_seq = max_seq_len;
            mem_plan = plan_metal_memory(pin);
            if (mem_plan.budget_impossible) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                    "Requested --vram-budget %.2f GiB is smaller than minimum resident Metal requirement %.2f GiB",
                    vram_budget_gb, mem_plan.min_required_gib);
                throw std::runtime_error(msg);
            }
            impl_->gpu_low_mem = mem_plan.gpu_low_mem;
            max_slots = mem_plan.final_slots;
            max_seq_len = mem_plan.final_seq;

            if (mem_plan.enable_cold_moe && mem_plan.num_cold_outer_layers > 0 && !outer_layer_ids.empty()) {
                int to_offload = std::min(mem_plan.num_cold_outer_layers, static_cast<int>(outer_layer_ids.size()));
                int start_idx = static_cast<int>(outer_layer_ids.size()) - to_offload;
                for (int k = start_idx; k < static_cast<int>(outer_layer_ids.size()); ++k) {
                    cold_layer_mask[static_cast<size_t>(outer_layer_ids[static_cast<size_t>(k)])] = true;
                }
            }

            fprintf(stderr, "[warpgrid-metal] GPU shape: %s (ws=%.2f GiB, max_tg=%u, apple9=%d, low_mem=%d, hybrid=%d)\n",
                    impl_->device.name.UTF8String, impl_->gpu_ws_gib, impl_->gpu_max_tg,
                    impl_->gpu_is_apple9 ? 1 : 0, impl_->gpu_low_mem ? 1 : 0,
                    mem_plan.enable_cold_moe ? 1 : 0);
            if (mem_plan.enable_cold_moe) {
                fprintf(stderr, "[warpgrid-metal] Hybrid Cold-MoE enabled: %d/%zu outer layers tiered to NVMe/RAM, LRU pool=%d experts (%.2f GiB), wired budget=%.2f GiB\n",
                        mem_plan.num_cold_outer_layers, outer_layer_ids.size(),
                        mem_plan.cold_pool_slots,
                        ((double)mem_plan.cold_pool_slots * (double)pin.expert_bytes) / kGiB,
                        mem_plan.wired_budget_gib);
            }
            if (max_slots != orig_slots || max_seq_len != orig_seq) {
                fprintf(stderr, "[warpgrid-metal] Memory budget clamped slots %d->%d, max_seq %d->%d (est KV %.2f GiB <= %.2f GiB)\n",
                        orig_slots, max_slots, orig_seq, max_seq_len,
                        mem_plan.est_kv_gib, mem_plan.avail_kv_gib);
            }
        }

        NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
        dispatch_data_t data = dispatch_data_create(
            kMetalLibBytes, kMetalLibLen, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        impl_->library = [impl_->device newLibraryWithData:data error:&err];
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
        impl_->library = [impl_->device newLibraryWithSource:src options:opts error:&err];
        if (!impl_->library && tried_m4) {
            err = nil;
            opts.languageVersion = MTLLanguageVersion3_1;
            impl_->library = [impl_->device newLibraryWithSource:src options:opts error:&err];
        }
#endif
        if (!impl_->library) {
            throw std::runtime_error(std::string("Failed to load Metal shader library: ") +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }

        impl_->pso_embed_norm = impl_->make_pso("embed_norm_kernel");
        impl_->pso_rmsnorm = impl_->make_pso("rmsnorm_kernel");
        impl_->pso_add_bf16 = impl_->make_pso("add_bf16_kernel");
        impl_->pso_copy_bf16 = impl_->make_pso("copy_bf16_kernel");
        impl_->pso_split_qrgs = impl_->make_pso("split_qrgs_kernel");
        impl_->pso_split_qrgs_vec4 = impl_->make_pso("split_qrgs_vec4_kernel");
        impl_->pso_split_kv = impl_->make_pso("split_kv_kernel");
        impl_->pso_split_kv_vec4 = impl_->make_pso("split_kv_vec4_kernel");
        impl_->pso_attn_res = impl_->make_pso("attn_res_kernel");
        impl_->pso_attn_res_nq3 = impl_->make_pso("attn_res_nq3_kernel");
        impl_->pso_pair_rms_norm = impl_->make_pso("pair_rms_norm_kernel");
        impl_->pso_pair_rms_ctrl_down_t1 = impl_->make_pso("pair_rms_ctrl_down_t1_kernel");
        impl_->pso_fused_ctrl = impl_->make_pso("fused_ctrl_blend_rmsnorm_kernel");
        impl_->pso_ctrl_gf_small_t = impl_->make_pso("ctrl_gf_blend_small_t_kernel");
        impl_->pso_ctrl_gf_prefill = impl_->make_pso("ctrl_gf_blend_prefill_kernel");
        impl_->pso_ctrl_gf_prefill64 = impl_->make_pso_optional("ctrl_gf_blend_prefill64_kernel");
        impl_->pso_fp32_rmsnorm = impl_->make_pso("fp32_rmsnorm_to_bf16_kernel");
        impl_->pso_sconv_static = impl_->make_pso("sconv_static_kernel");
        impl_->pso_sconv_static_batched_t1 = impl_->make_pso("sconv_static_batched_t1_kernel");
        impl_->pso_sconv_static_prefill = impl_->make_pso("sconv_static_prefill_kernel");
        impl_->pso_sconv_static_prefill_vec4 = impl_->make_pso("sconv_static_prefill_vec4_kernel");
        impl_->pso_sconv_dynamic = impl_->make_pso("sconv_dynamic_kernel");
        impl_->pso_sconv_dynamic_prefill = impl_->make_pso("sconv_dynamic_prefill_kernel");
        impl_->pso_sconv_dynamic_prefill_vec4 = impl_->make_pso("sconv_dynamic_prefill_vec4_kernel");
        impl_->pso_sconv_update_state = impl_->make_pso("sconv_update_state_kernel");
        impl_->pso_sconv_static_kv_attn_prep = impl_->make_pso("sconv_static_kv_attn_prep_kernel");
        impl_->pso_attn_prep_qr = impl_->make_pso("attn_prep_q_r_kernel");
        impl_->pso_attn_prep_qr_transpose_half = impl_->make_pso("attn_prep_q_r_transpose_half_kernel");
        impl_->pso_attn_prep_kv = impl_->make_pso("attn_prep_kv_kernel");
        impl_->pso_attn_prep_kv_fp8 = impl_->make_pso("attn_prep_kv_fp8_kernel");
        impl_->pso_rel_matmul = impl_->make_pso("rel_logits_matmul_kernel");
        impl_->pso_rel_matmul_tiled = impl_->make_pso("rel_logits_matmul_tiled_kernel");
        impl_->pso_rel_matmul_tiled128 = impl_->make_pso_optional("rel_logits_matmul_tiled128x64_kernel");
        impl_->pso_q_transpose_half = impl_->make_pso_optional("q_transpose_half_kernel");
        impl_->pso_attention = impl_->make_pso("attention_kernel");
        impl_->pso_attention_local_prefill = impl_->make_pso("attention_local_prefill_kernel");
        impl_->pso_attention_local_prefill32 = impl_->make_pso_optional("attention_local_prefill32_kernel");
        impl_->pso_attention_local_prefill64 = impl_->make_pso_optional("attention_local_prefill64_kernel");
        impl_->pso_attention_local_prefill64_bk64 = impl_->make_pso_optional("attention_local_prefill64_bk64_kernel");
        impl_->pso_attention_fp8 = impl_->make_pso("attention_fp8_kernel");
        impl_->pso_attention_fp8_splitk = impl_->make_pso("attention_fp8_splitk_kernel");
        impl_->pso_attention_fp8_verify_shared_splitk = impl_->make_pso("attention_fp8_verify_shared_splitk_kernel");
        impl_->pso_attention_local_verify_shared_splitk = impl_->make_pso("attention_local_verify_shared_splitk_kernel");
        impl_->pso_attention_fp8_reduce_batched = impl_->make_pso("attention_fp8_reduce_batched_kernel");
        impl_->pso_attention_fp8_verify_mpp_splitk = impl_->make_pso_optional("attention_fp8_verify_mpp_splitk_kernel");
        impl_->pso_attention_local_verify_mpp_splitk = impl_->make_pso_optional("attention_local_verify_mpp_splitk_kernel");
        impl_->pso_fp8_gemm_mpp64 = impl_->make_pso_optional("fp8_gemm_mpp64_kernel");
        impl_->pso_attn_prep_kv_int4_seal16 = impl_->make_pso("attn_prep_kv_int4_seal16_kernel");
        impl_->pso_attn_prep_kv_int4_tok = impl_->make_pso("attn_prep_kv_int4_tok_kernel");
        impl_->pso_attention_int4_bms_prefill = impl_->make_pso("attention_int4_bms_prefill_kernel");
        impl_->pso_attention_int4_bms_prefill4 = impl_->make_pso("attention_int4_bms_prefill4_kernel");
        impl_->pso_attention_int4_bms_prefill64_bk64 = impl_->make_pso_optional("attention_int4_bms_prefill64_bk64_kernel");
        impl_->pso_attention_int4_bms_verify_shared_splitk = impl_->make_pso("attention_int4_bms_verify_shared_splitk_kernel");
        impl_->pso_attention_int4_bms_verify_mpp_splitk = impl_->make_pso_optional("attention_int4_bms_verify_mpp_splitk_kernel");
        impl_->kv_int4 = kv_int4;
        impl_->pso_attention_fp8_reduce = impl_->make_pso("attention_fp8_reduce_kernel");
        impl_->pso_attention_fp8_prefill4 = impl_->make_pso("attention_fp8_prefill4_kernel");
        impl_->pso_attention_fp8_prefill32 = impl_->make_pso_optional("attention_fp8_prefill32_kernel");
        impl_->pso_attention_fp8_prefill64 = impl_->make_pso_optional("attention_fp8_prefill64_kernel");
        impl_->pso_attention_fp8_prefill64_bk64 = impl_->make_pso_optional("attention_fp8_prefill64_bk64_kernel");
        impl_->pso_router_logits = impl_->make_pso("moe_router_logits_kernel");
        impl_->pso_router_logits_mpp = impl_->make_pso_optional("moe_router_logits_mpp_kernel");
        impl_->pso_router_topk = impl_->make_pso("moe_router_topk_kernel");
        impl_->pso_router_topk_prune = impl_->make_pso("moe_router_topk_prune_kernel");
        impl_->pso_moe_group = impl_->make_pso("moe_group_tokens_kernel");
        impl_->pso_moe_group_hist = impl_->make_pso("moe_group_hist_kernel");
        impl_->pso_moe_group_scan = impl_->make_pso("moe_group_scan_kernel");
        impl_->pso_moe_group_scatter = impl_->make_pso("moe_group_scatter_kernel");
        impl_->pso_moe_group_active = impl_->make_pso("moe_group_tokens_active_kernel");
        impl_->pso_moe_group_active_indirect = impl_->make_pso("moe_group_tokens_active_indirect_kernel");
        impl_->pso_moe_build_tiles64 = impl_->make_pso_optional("moe_build_tiles64_kernel");
        impl_->pso_moe_nvfp4_w13 = impl_->make_pso("moe_nvfp4_w13_kernel");
        impl_->pso_moe_nvfp4_w2 = impl_->make_pso("moe_nvfp4_w2_kernel");
        impl_->pso_moe_nvfp4_w13_grp = impl_->make_pso("moe_nvfp4_w13_grouped_kernel");
        impl_->pso_moe_nvfp4_w2_grp = impl_->make_pso("moe_nvfp4_w2_grouped_kernel");
        impl_->pso_moe_nvfp4_w13_t64 = impl_->make_pso_optional("moe_nvfp4_w13_tiled64_kernel");
        impl_->pso_moe_nvfp4_w2_t64 = impl_->make_pso_optional("moe_nvfp4_w2_tiled64_kernel");
        impl_->pso_moe_nvfp4_w13_dedup = impl_->make_pso("moe_nvfp4_w13_dedup_kernel");
        impl_->pso_moe_nvfp4_w2_dedup = impl_->make_pso("moe_nvfp4_w2_dedup_kernel");
        impl_->pso_moe_nvfp4_w13_dedup_act = impl_->make_pso("moe_nvfp4_w13_dedup_active_kernel");
        impl_->pso_moe_nvfp4_w2_dedup_act = impl_->make_pso("moe_nvfp4_w2_dedup_active_kernel");
        impl_->pso_moe_reduce_k = impl_->make_pso("moe_reduce_k_kernel");
        impl_->pso_moe_reduce_k_vec4 = impl_->make_pso("moe_reduce_k_vec4_kernel");
        impl_->pso_moe_reduce_k_masked = impl_->make_pso("moe_reduce_k_masked_kernel");
        impl_->pso_moe_mxfp8_w13 = impl_->make_pso("moe_mxfp8_w13_kernel");
        impl_->pso_moe_mxfp8_w2 = impl_->make_pso("moe_mxfp8_w2_kernel");
        impl_->pso_moe_mxfp8_w13_grp = impl_->make_pso("moe_mxfp8_w13_grouped_kernel");
        impl_->pso_moe_mxfp8_w2_grp = impl_->make_pso("moe_mxfp8_w2_grouped_kernel");
        impl_->pso_moe_mxfp8_w13_t64 = impl_->make_pso_optional("moe_mxfp8_w13_tiled64_kernel");
        impl_->pso_moe_mxfp8_w2_t64 = impl_->make_pso_optional("moe_mxfp8_w2_tiled64_kernel");
        impl_->pso_moe_gather_half = impl_->make_pso_optional("moe_gather_half_kernel");
        impl_->pso_moe_nvfp4_w13_t64k128 = impl_->make_pso_optional("moe_nvfp4_w13_t64k128_kernel");
        impl_->pso_moe_nvfp4_w2_t64k128 = impl_->make_pso_optional("moe_nvfp4_w2_t64k128_kernel");
        impl_->pso_moe_mxfp8_w13_t64k128 = impl_->make_pso_optional("moe_mxfp8_w13_t64k128_kernel");
        impl_->pso_moe_mxfp8_w2_t64k128 = impl_->make_pso_optional("moe_mxfp8_w2_t64k128_kernel");
        impl_->pso_moe_mxfp8_w13_dedup = impl_->make_pso("moe_mxfp8_w13_dedup_kernel");
        impl_->pso_moe_mxfp8_w2_dedup = impl_->make_pso("moe_mxfp8_w2_dedup_kernel");
        impl_->pso_moe_mxfp8_w13_dedup_act = impl_->make_pso("moe_mxfp8_w13_dedup_active_kernel");
        impl_->pso_moe_mxfp8_w2_dedup_act = impl_->make_pso("moe_mxfp8_w2_dedup_active_kernel");
        impl_->pso_bf16_gemv = impl_->make_pso("bf16_gemv_kernel");
        impl_->pso_bf16_gemv_1sg = impl_->make_pso("bf16_gemv_1sg_kernel");
        impl_->pso_bf16_small_gemm = impl_->make_pso("bf16_small_gemm_kernel");
        impl_->pso_quant_fp8 = impl_->make_pso("quantize_bf16_to_fp8_rowwise_kernel");
        impl_->pso_fp8_gemv = impl_->make_pso("fp8_gemv_kernel");
        impl_->pso_fp8_small_gemm = impl_->make_pso("fp8_small_gemm_kernel");
        impl_->pso_fp8_gemm_tiled = impl_->make_pso("fp8_gemm_tiled_kernel");
        impl_->pso_bf16_gemm_tiled = impl_->make_pso("bf16_gemm_tiled_kernel");
        impl_->pso_bf16_gemm_tiled64 = impl_->make_pso("bf16_gemm_tiled64_kernel");
        impl_->pso_bf16_gemm_tiled128x64 = impl_->make_pso_optional("bf16_gemm_tiled128x64_kernel");
        impl_->pso_softcap_argmax = impl_->make_pso("softcap_argmax_kernel");
        impl_->pso_batched_argmax = impl_->make_pso("batched_argmax_kernel");
        impl_->pso_sampled_verify_extract = impl_->make_pso("sampled_verify_extract_kernel");
        impl_->pso_dflare_mix = impl_->make_pso("dflare_mix_rmsnorm_kernel");
        impl_->pso_qk_rope = impl_->make_pso("qk_norm_rope_kernel");
        impl_->pso_draft_write_kv = impl_->make_pso("draft_write_kv_kernel");
        impl_->pso_draft_attn = impl_->make_pso("draft_block_attn_kernel");
        impl_->pso_add_rmsnorm = impl_->make_pso("add_rmsnorm_kernel");
        impl_->pso_silu_mul = impl_->make_pso("silu_mul_kernel");
        impl_->pso_embed_draft = impl_->make_pso("embed_draft_block_kernel");
        impl_->pso_assemble_markov = impl_->make_pso("assemble_markov_in_dev_kernel");
        impl_->pso_markov_gate = impl_->make_pso("markov_gate_kernel");
        impl_->pso_markov_argmax = impl_->make_pso("markov_argmax_kernel");
        impl_->pso_gather_bf16 = impl_->make_pso("gather_bf16_rows_kernel");
        impl_->pso_fold_unembed = impl_->make_pso("fold_unembed_ho_kernel");
        impl_->pso_zero_bf16 = impl_->make_pso("zero_bf16_kernel");
        impl_->pso_df2_concat = impl_->make_pso("dflash2_concat_taps_kernel");
        impl_->pso_df2_conv = impl_->make_pso("dflash2_grouped_dyn_conv_kernel");
        impl_->pso_df2_attn = impl_->make_pso("dflash2_block_attn_kernel");
        impl_->pso_df2_topk16 = impl_->make_pso("dflash2_topk16_kernel");
        impl_->pso_df2_topk16_split = impl_->make_pso("dflash2_topk16_split_kernel");
        impl_->pso_df2_topk16_merge = impl_->make_pso("dflash2_topk16_merge_kernel");
        impl_->pso_moe_q2_w13 = impl_->make_pso("moe_q2_w13_kernel");
        impl_->pso_moe_q2_w2 = impl_->make_pso("moe_q2_w2_kernel");
        impl_->pso_moe_q2_w13_dedup = impl_->make_pso("moe_q2_w13_dedup_kernel");
        impl_->pso_moe_q2_w2_dedup = impl_->make_pso("moe_q2_w2_dedup_kernel");
        impl_->pso_moe_q3_w13 = impl_->make_pso("moe_q3_w13_kernel");
        impl_->pso_moe_q3_w2 = impl_->make_pso("moe_q3_w2_kernel");
        impl_->pso_moe_q3_w13_dedup = impl_->make_pso("moe_q3_w13_dedup_kernel");
        impl_->pso_moe_q3_w2_dedup = impl_->make_pso("moe_q3_w2_dedup_kernel");
        impl_->pso_moe_q3_w13_grouped = impl_->make_pso_optional("moe_q3_w13_grouped_kernel");
        impl_->pso_moe_q3_w2_grouped = impl_->make_pso_optional("moe_q3_w2_grouped_kernel");
        impl_->pso_vision_embed_pos = impl_->make_pso("vision_embed_pos_kernel");
        impl_->pso_vision_layernorm = impl_->make_pso("vision_layernorm_kernel");
        impl_->pso_vision_add_bias_rope = impl_->make_pso("vision_add_bias_rope_kernel");
        impl_->pso_vision_add_bias = impl_->make_pso("vision_add_bias_kernel");
        impl_->pso_vision_bidir_attn = impl_->make_pso("vision_bidir_attn_kernel");
        impl_->pso_vision_bias_ls_residual = impl_->make_pso("vision_bias_ls_residual_kernel");
        impl_->pso_vision_bias_gelu = impl_->make_pso("vision_bias_gelu_kernel");
        impl_->pso_vision_spatial_merge = impl_->make_pso("vision_spatial_merge_kernel");
        impl_->pso_vision_scatter_embeds = impl_->make_pso("vision_scatter_embeds_kernel");
        impl_->pso_rel_matmul_t1 = impl_->make_pso("rel_logits_matmul_t1_kernel");
        impl_->pso_attention_t1 = impl_->make_pso("attention_t1_kernel");
        impl_->pso_attention_fp8_t1 = impl_->make_pso("attention_fp8_t1_kernel");
        impl_->pso_sconv_static_add_stack = impl_->make_pso("sconv_static_add_stack_kernel");
        impl_->pso_fp8_gemv_softcap_argmax_stage1 = impl_->make_pso("fp8_gemv_softcap_argmax_stage1_kernel");
        impl_->pso_argmax_stage2 = impl_->make_pso("argmax_stage2_kernel");
        impl_->pso_attention_t1_fused = impl_->make_pso("attention_t1_fused_kernel");
        impl_->pso_attention_fp8_t1_fused = impl_->make_pso("attention_fp8_t1_fused_kernel");
        impl_->pso_fp8_gemv_sconv_t1 = impl_->make_pso("fp8_gemv_sconv_t1_kernel");
        impl_->pso_moe_nvfp4_w2_sconv_stack_t1 = impl_->make_pso("moe_nvfp4_w2_sconv_stack_t1_kernel");
        impl_->pso_moe_mxfp8_w2_sconv_stack_t1 = impl_->make_pso("moe_mxfp8_w2_sconv_stack_t1_kernel");

        impl_->b_dummy = impl_->alloc_shared(64);
        impl_->embed_w = impl_->load_tensor(st, "model.llm.embed.weight");
        impl_->embed_norm_w = impl_->load_tensor(st, "model.llm.embed_norm.weight");
        impl_->final_norm_w = impl_->load_tensor(st, "model.llm.norm.weight");
        impl_->unembed_w = impl_->load_tensor(st, "model.llm.unembed.weight");
        impl_->unembed_fp8 = impl_->alloc_shared((size_t)cfg.unpadded_vocab_size * cfg.hidden_size);
        impl_->unembed_sc = impl_->alloc_shared((size_t)cfg.unpadded_vocab_size * sizeof(float));

        float inv_sqrt_d = 1.0f / std::sqrt((float)cfg.hidden_size);
        auto load_scaled_query = [&](const std::string& name) -> id<MTLBuffer> {
            const auto& info = st.info(name);
            id<MTLBuffer> b = impl_->alloc_shared(info.nbytes);
            st.read_into(name, b.contents, info.nbytes);
            float* fp = static_cast<float*>(b.contents);
            size_t n = info.nbytes / sizeof(float);
            for (size_t k = 0; k < n; ++k) fp[k] *= inv_sqrt_d;
            return b;
        };

        impl_->attn_queries.resize(cfg.num_hidden_layers - 1);
        for (int i = 0; i < cfg.num_hidden_layers - 1; ++i) {
            impl_->attn_queries[i] = load_scaled_query("model.llm.attn_res.attn_queries." + std::to_string(i));
        }
        impl_->mlp_queries.resize(cfg.num_hidden_layers);
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            impl_->mlp_queries[i] = load_scaled_query("model.llm.attn_res.mlp_queries." + std::to_string(i));
        }
        impl_->output_query = load_scaled_query("model.llm.attn_res.output_query");

        {
            int n_core = cfg.loop_core_end - cfg.loop_core_start;
            int D = cfg.hidden_size;
            std::vector<uint8_t> q_raw, kv_raw;
            st.load_to_host("model.llm.middle_cycle_cross_pass_queries", q_raw);
            st.load_to_host("model.llm.middle_cycle_cross_pass_kv_queries", kv_raw);
            const float* q_f = reinterpret_cast<const float*>(q_raw.data());
            const float* kv_f = reinterpret_cast<const float*>(kv_raw.data());
            impl_->message_queries = impl_->alloc_shared((size_t)n_core * 4 * D * sizeof(float));
            float* dst_all = static_cast<float*>(impl_->message_queries.contents);
            for (int c = 0; c < n_core; ++c) {
                const float* q_attn = q_f + (c * 2 + 0) * D;
                const float* q_mlp = q_f + (c * 2 + 1) * D;
                const float* q_k = kv_f + (c * 2 + 0) * D;
                const float* q_v = kv_f + (c * 2 + 1) * D;
                float* dst = dst_all + (size_t)c * 4 * D;
                for (int d = 0; d < D; ++d) {
                    dst[0 * D + d] = q_attn[d] * inv_sqrt_d;
                    dst[1 * D + d] = q_k[d] * inv_sqrt_d;
                    dst[2 * D + d] = q_v[d] * inv_sqrt_d;
                    dst[3 * D + d] = q_mlp[d] * inv_sqrt_d;
                }
            }
        }

        int D = cfg.hidden_size;
        int q_dim = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        int r_dim = cfg.num_attention_heads * cfg.d_rel;
        int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;

        impl_->layers.resize(cfg.num_hidden_layers);
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            auto& lw = impl_->layers[i];
            std::string p = "model.llm.layers." + std::to_string(i) + ".";
            lw.is_local = cfg.is_local(i);
            lw.is_loop_core = cfg.is_loop_core(i);

            if (lw.is_local) {
                lw.attn_norm = impl_->load_tensor(st, p + "attn_norm.weight");
            } else {
                lw.attn_norm = impl_->alloc_shared((size_t)3 * D * 2);
                uint8_t* base = static_cast<uint8_t*>(lw.attn_norm.contents);
                const char* nnames[3] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
                for (int j = 0; j < 3; ++j) {
                    st.read_into(p + nnames[j], base + (size_t)j * D * 2, (size_t)D * 2);
                }
            }
            lw.mlp_norm = impl_->load_tensor(st, p + "mlp_norm.weight");

            lw.w_qrgs = impl_->alloc_shared((size_t)qrgs_dim * D * 2);
            uint8_t* qbase = static_cast<uint8_t*>(lw.w_qrgs.contents);
            st.read_into(p + "attn.wq_du.weight", qbase, (size_t)q_dim * D * 2);
            st.read_into(p + "attn.wr_du.weight", qbase + (size_t)q_dim * D * 2, (size_t)r_dim * D * 2);
            st.read_into(p + "attn.gate_attn.weight", qbase + (size_t)(q_dim + r_dim) * D * 2, (size_t)q_dim * D * 2);
            st.read_into(p + "attn.attn_sink_proj.weight", qbase + (size_t)(2 * q_dim + r_dim) * D * 2, (size_t)cfg.num_attention_heads * D * 2);

            lw.w_kv = impl_->alloc_shared((size_t)2 * kv_dim * D * 2);
            uint8_t* kvbase = static_cast<uint8_t*>(lw.w_kv.contents);
            st.read_into(p + "attn.wk_dv.weight", kvbase, (size_t)kv_dim * D * 2);
            st.read_into(p + "attn.wv_dv.weight", kvbase + (size_t)kv_dim * D * 2, (size_t)kv_dim * D * 2);

            lw.wo = impl_->load_tensor(st, p + "attn.wo_ud.weight");
            lw.w_qrgs_fp8 = impl_->alloc_shared((size_t)qrgs_dim * D);
            lw.w_qrgs_sc = impl_->alloc_shared((size_t)qrgs_dim * sizeof(float));
            lw.w_kv_fp8 = impl_->alloc_shared((size_t)2 * kv_dim * D);
            lw.w_kv_sc = impl_->alloc_shared((size_t)2 * kv_dim * sizeof(float));
            lw.wo_fp8 = impl_->alloc_shared((size_t)D * q_dim);
            lw.wo_sc = impl_->alloc_shared((size_t)D * sizeof(float));
            lw.q_clip_scale = impl_->load_tensor(st, p + "attn.q_l2_clip.scale");
            lw.rel_clip_scale = impl_->load_tensor(st, p + "attn.rel_l2_clip.scale");
            lw.rel_proj = impl_->load_tensor(st, p + "attn.rel_logits_proj.proj");
            lw.rel_proj_t = impl_->alloc_shared((size_t)cfg.rel_extent * cfg.d_rel * 2);
            {
                const uint16_t* src_rp = static_cast<const uint16_t*>(lw.rel_proj.contents);
                uint16_t* dst_rp = static_cast<uint16_t*>(lw.rel_proj_t.contents);
                for (int r = 0; r < cfg.d_rel; ++r) {
                    for (int c = 0; c < cfg.rel_extent; ++c) {
                        dst_rp[(size_t)c * cfg.d_rel + r] = src_rp[(size_t)r * cfg.rel_extent + c];
                    }
                }
            }

            if (lw.is_local) {
                lw.k_sconv_w = impl_->load_tensor(st, p + "attn.k_sconv.weight");
                lw.v_sconv_w = impl_->load_tensor(st, p + "attn.v_sconv.weight");
            } else {
                lw.k_sconv_w = impl_->load_tensor(st, p + "attn.k_sconv.static_w");
                lw.k_sconv_proj = impl_->load_tensor(st, p + "attn.k_sconv.weight_proj");
                lw.v_sconv_w = impl_->load_tensor(st, p + "attn.v_sconv.static_w");
                lw.v_sconv_proj = impl_->load_tensor(st, p + "attn.v_sconv.weight_proj");
            }
            lw.attn_sconv_w = impl_->load_tensor(st, p + "attn_sconv.weight");
            lw.mlp_sconv_w = impl_->load_tensor(st, p + "mlp_sconv.weight");

            if (lw.is_loop_core) {
                const char* snames[4] = {"attn", "k", "v", "mlp"};
                for (int s = 0; s < 4; ++s) {
                    std::string cp = p + "controllers." + snames[s] + ".";
                    lw.ctrl_down[s] = impl_->load_tensor(st, cp + "down_weight");
                    lw.ctrl_gain[s] = impl_->load_tensor(st, cp + "gain_weight");
                    lw.ctrl_forget[s] = impl_->load_tensor(st, cp + "forget_weight");
                }
            }

            lw.gate_weight = impl_->load_tensor(st, p + "mlp.gate.weight");
            lw.gate_bias = impl_->load_tensor(st, p + "mlp.gate.bias");

            lw.is_q3 = st.has(p + "mlp.experts.w13_q3_lo");
            lw.is_q2 = !lw.is_q3 && st.has(p + "mlp.experts.w13_q2_weight");
            if (!lw.is_q3 && !lw.is_q2) {
                lw.is_mxfp8 = (st.info(p + "mlp.experts.w13_weight").dtype == "F8_E4M3");
            }
            lw.is_cold_moe = cold_layer_mask[static_cast<size_t>(i)];
            if (lw.is_cold_moe) {
                lw.moe_prefix = p + "mlp.experts.";
                if (!lw.is_q3 && !lw.is_q2 && !lw.is_mxfp8) {
                    lw.w13_denom = impl_->load_tensor(st, p + "mlp.experts.w13_weight_outer_scale_denominator");
                    lw.w2_denom = impl_->load_tensor(st, p + "mlp.experts.w2_weight_outer_scale_denominator");
                }
            } else if (lw.is_q3) {
                lw.w13_weight = impl_->load_tensor(st, p + "mlp.experts.w13_q3_lo");
                lw.w13_hi = impl_->load_tensor(st, p + "mlp.experts.w13_q3_hi");
                lw.w13_scale = impl_->load_tensor(st, p + "mlp.experts.w13_q3_scale");
                lw.w13_min = impl_->load_tensor(st, p + "mlp.experts.w13_q3_min");
                lw.w2_weight = impl_->load_tensor(st, p + "mlp.experts.w2_q3_lo");
                lw.w2_hi = impl_->load_tensor(st, p + "mlp.experts.w2_q3_hi");
                lw.w2_scale = impl_->load_tensor(st, p + "mlp.experts.w2_q3_scale");
                lw.w2_min = impl_->load_tensor(st, p + "mlp.experts.w2_q3_min");
            } else if (lw.is_q2) {
                lw.w13_weight = impl_->load_tensor(st, p + "mlp.experts.w13_q2_weight");
                lw.w13_scale = impl_->load_tensor(st, p + "mlp.experts.w13_q2_scale");
                lw.w13_min = impl_->load_tensor(st, p + "mlp.experts.w13_q2_min");
                lw.w2_weight = impl_->load_tensor(st, p + "mlp.experts.w2_q2_weight");
                lw.w2_scale = impl_->load_tensor(st, p + "mlp.experts.w2_q2_scale");
                lw.w2_min = impl_->load_tensor(st, p + "mlp.experts.w2_q2_min");
            } else {
                lw.w13_weight = impl_->load_tensor(st, p + "mlp.experts.w13_weight");
                lw.w13_scale = impl_->load_tensor(st, p + "mlp.experts.w13_weight_scale");
                lw.w2_weight = impl_->load_tensor(st, p + "mlp.experts.w2_weight");
                lw.w2_scale = impl_->load_tensor(st, p + "mlp.experts.w2_weight_scale");
                if (!lw.is_mxfp8) {
                    lw.w13_amax = impl_->load_tensor(st, p + "mlp.experts.w13_weight_amax");
                    lw.w13_denom = impl_->load_tensor(st, p + "mlp.experts.w13_weight_outer_scale_denominator");
                    lw.w2_amax = impl_->load_tensor(st, p + "mlp.experts.w2_weight_amax");
                    lw.w2_denom = impl_->load_tensor(st, p + "mlp.experts.w2_weight_outer_scale_denominator");
                }
            }
        }

        if (mem_plan.enable_cold_moe && mem_plan.cold_pool_slots > 0) {
            int first_cold = -1;
            for (int i = 0; i < cfg.num_hidden_layers; ++i) {
                if (impl_->layers[static_cast<size_t>(i)].is_cold_moe) {
                    first_cold = i;
                    break;
                }
            }
            if (first_cold >= 0) {
                const auto& clw = impl_->layers[static_cast<size_t>(first_cold)];
                const size_t E_sz = static_cast<size_t>(cfg.n_routed_experts);
                const size_t S_sz = static_cast<size_t>(mem_plan.cold_pool_slots);
                impl_->cold_pool_slots = mem_plan.cold_pool_slots;
                impl_->cold_lru.init(mem_plan.cold_pool_slots);
                impl_->cold_quant_kind = clw.is_q3 ? 3 : (clw.is_q2 ? 2 : (clw.is_mxfp8 ? 8 : 4));

                auto alloc_pool = [&](const std::string& suffix, size_t& pe_out) -> id<MTLBuffer> {
                    pe_out = st.info(clw.moe_prefix + suffix).nbytes / E_sz;
                    return impl_->alloc_shared(S_sz * pe_out);
                };
                if (clw.is_q3) {
                    impl_->cold_w13_weight = alloc_pool("w13_q3_lo", impl_->pe_w13_weight);
                    impl_->cold_w13_hi = alloc_pool("w13_q3_hi", impl_->pe_w13_hi);
                    impl_->cold_w13_scale = alloc_pool("w13_q3_scale", impl_->pe_w13_scale);
                    impl_->cold_w13_min = alloc_pool("w13_q3_min", impl_->pe_w13_min);
                    impl_->cold_w2_weight = alloc_pool("w2_q3_lo", impl_->pe_w2_weight);
                    impl_->cold_w2_hi = alloc_pool("w2_q3_hi", impl_->pe_w2_hi);
                    impl_->cold_w2_scale = alloc_pool("w2_q3_scale", impl_->pe_w2_scale);
                    impl_->cold_w2_min = alloc_pool("w2_q3_min", impl_->pe_w2_min);
                } else if (clw.is_q2) {
                    impl_->cold_w13_weight = alloc_pool("w13_q2_weight", impl_->pe_w13_weight);
                    impl_->cold_w13_scale = alloc_pool("w13_q2_scale", impl_->pe_w13_scale);
                    impl_->cold_w13_min = alloc_pool("w13_q2_min", impl_->pe_w13_min);
                    impl_->cold_w2_weight = alloc_pool("w2_q2_weight", impl_->pe_w2_weight);
                    impl_->cold_w2_scale = alloc_pool("w2_q2_scale", impl_->pe_w2_scale);
                    impl_->cold_w2_min = alloc_pool("w2_q2_min", impl_->pe_w2_min);
                } else if (clw.is_mxfp8) {
                    impl_->cold_w13_weight = alloc_pool("w13_weight", impl_->pe_w13_weight);
                    impl_->cold_w13_scale = alloc_pool("w13_weight_scale", impl_->pe_w13_scale);
                    impl_->cold_w2_weight = alloc_pool("w2_weight", impl_->pe_w2_weight);
                    impl_->cold_w2_scale = alloc_pool("w2_weight_scale", impl_->pe_w2_scale);
                } else {
                    impl_->cold_w13_weight = alloc_pool("w13_weight", impl_->pe_w13_weight);
                    impl_->cold_w13_scale = alloc_pool("w13_weight_scale", impl_->pe_w13_scale);
                    impl_->cold_w13_amax = alloc_pool("w13_weight_amax", impl_->pe_w13_amax);
                    impl_->cold_w2_weight = alloc_pool("w2_weight", impl_->pe_w2_weight);
                    impl_->cold_w2_scale = alloc_pool("w2_weight_scale", impl_->pe_w2_scale);
                    impl_->cold_w2_amax = alloc_pool("w2_weight_amax", impl_->pe_w2_amax);
                }
                impl_->b_cold_topk_ids = impl_->alloc_shared(static_cast<size_t>(max_batch_tokens) * cfg.num_experts_per_tok * sizeof(int32_t));
                impl_->b_cold_offsets = impl_->alloc_shared((S_sz + 1u) * sizeof(uint32_t));
                impl_->b_cold_sorted_tk = impl_->alloc_shared(static_cast<size_t>(max_batch_tokens) * cfg.num_experts_per_tok * sizeof(uint32_t));
                impl_->cold_io_queue = dispatch_queue_create("com.warpgrid.cold_io", DISPATCH_QUEUE_SERIAL);
                impl_->cold_num_experts = cfg.n_routed_experts;
                if (!expert_freq_profile_disabled()) {
                    impl_->cold_freq_fingerprint = compute_model_fingerprint(model_dir);
                    impl_->cold_freq_profile_path = default_expert_freq_profile_path(ssd_cache_dir, impl_->cold_freq_fingerprint);
                    if (!impl_->cold_freq_profile_path.empty()) {
                        ExpertFreqProfileData loaded;
                        if (load_expert_freq_profile(impl_->cold_freq_profile_path, impl_->cold_freq_fingerprint,
                                                     static_cast<uint32_t>(cfg.num_hidden_layers),
                                                     static_cast<uint32_t>(cfg.n_routed_experts), loaded) &&
                            !loaded.entries.empty()) {
                            std::vector<ExpertFreqEntry> cold_entries;
                            cold_entries.reserve(loaded.entries.size());
                            for (const auto& e : loaded.entries) {
                                if (e.layer < impl_->layers.size() && impl_->layers[e.layer].is_cold_moe &&
                                    static_cast<int>(e.expert) < cfg.n_routed_experts) {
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
            }
        }

        impl_->visits.clear();
        for (int i = 0; i < cfg.loop_core_start; ++i) impl_->visits.push_back({i, 0});
        for (int p = 0; p < cfg.loop_num_passes; ++p)
            for (int i = cfg.loop_core_start; i < cfg.loop_core_end; ++i) impl_->visits.push_back({i, p});
        for (int i = cfg.loop_core_end; i < cfg.num_hidden_layers; ++i) impl_->visits.push_back({i, 0});

        max_blocks_per_seq = (max_seq_len + 63) / 64;
        num_kv_blocks = max_slots * max_blocks_per_seq;
        num_snapshots = mem_plan.final_snapshots;
        impl_->max_blocks_per_seq = max_blocks_per_seq;
        impl_->num_kv_blocks = num_kv_blocks;
        impl_->num_snapshots = num_snapshots;
        impl_->b_block_tables = impl_->alloc_shared((size_t)max_slots * (size_t)max_blocks_per_seq * sizeof(int32_t));
        {
            int32_t* bt = static_cast<int32_t*>(impl_->b_block_tables.contents);
            for (int s = 0; s < max_slots; ++s) {
                for (int b = 0; b < max_blocks_per_seq; ++b) {
                    bt[(size_t)s * max_blocks_per_seq + b] = s * max_blocks_per_seq + b;
                }
            }
        }

        impl_->caches.resize(impl_->visits.size());
        size_t kv_bytes_total = 0;
        for (size_t v = 0; v < impl_->visits.size(); ++v) {
            int lid = impl_->visits[v].first;
            auto& vc = impl_->caches[v];
            vc.is_local = cfg.is_local(lid);
            vc.cap = vc.is_local ? (cfg.sliding_window_size + max_batch_tokens) : (max_blocks_per_seq * 64);
            if (vc.is_local) {
                size_t kv_sz = (size_t)max_slots * (size_t)vc.cap * kv_dim * 2;
                vc.k_cache = impl_->alloc_shared(kv_sz);
                vc.v_cache = impl_->alloc_shared(kv_sz);
                kv_bytes_total += 2 * kv_sz;
            } else if (kv_int4) {
                size_t total_pos = (size_t)num_kv_blocks * 64;
                size_t total_sb = (size_t)num_kv_blocks * 4;
                size_t kv_i4_sz = total_pos * (kv_dim / 2);
                size_t sc_i4_sz = total_pos * (size_t)cfg.num_key_value_heads * sizeof(uint16_t);
                size_t mu_i4_sz = total_sb * (kv_dim / 2);
                size_t mu_sc_sz = total_sb * (size_t)cfg.num_key_value_heads * sizeof(uint16_t);
                vc.k_cache_int4 = impl_->alloc_shared(kv_i4_sz);
                vc.v_cache_int4 = impl_->alloc_shared(kv_i4_sz);
                vc.k_scale_int4 = impl_->alloc_shared(sc_i4_sz);
                vc.v_scale_int4 = impl_->alloc_shared(sc_i4_sz);
                vc.k_mu_int4 = impl_->alloc_shared(mu_i4_sz);
                vc.v_mu_int4 = impl_->alloc_shared(mu_i4_sz);
                vc.k_mu_scale = impl_->alloc_shared(mu_sc_sz);
                vc.v_mu_scale = impl_->alloc_shared(mu_sc_sz);
                kv_bytes_total += 2 * (kv_i4_sz + sc_i4_sz + mu_i4_sz + mu_sc_sz);
            } else {
                size_t total_pos = (size_t)num_kv_blocks * 64;
                size_t kv_fp8_sz = total_pos * kv_dim;
                size_t sc_sz = total_pos * (size_t)cfg.num_key_value_heads * sizeof(float);
                vc.k_cache_fp8 = impl_->alloc_shared(kv_fp8_sz);
                vc.v_cache_fp8 = impl_->alloc_shared(kv_fp8_sz);
                vc.k_scale_fp8 = impl_->alloc_shared(sc_sz);
                vc.v_scale_fp8 = impl_->alloc_shared(sc_sz);
                kv_bytes_total += 2 * kv_fp8_sz + 2 * sc_sz;
            }

            vc.k_conv_state = impl_->alloc_shared((size_t)max_slots * 3 * kv_dim * 2);
            vc.v_conv_state = impl_->alloc_shared((size_t)max_slots * 3 * kv_dim * 2);
            vc.attn_conv_state = impl_->alloc_shared((size_t)max_slots * 3 * D * 2);
            vc.mlp_conv_state = impl_->alloc_shared((size_t)max_slots * 3 * D * 2);

            int n_ds = std::min(4, max_slots);
            vc.k_conv_snap = impl_->alloc_shared((size_t)n_ds * 8 * 3 * kv_dim * 2);
            vc.v_conv_snap = impl_->alloc_shared((size_t)n_ds * 8 * 3 * kv_dim * 2);
            vc.attn_conv_snap = impl_->alloc_shared((size_t)n_ds * 8 * 3 * D * 2);
            vc.mlp_conv_snap = impl_->alloc_shared((size_t)n_ds * 8 * 3 * D * 2);

            if (num_snapshots > 0) {
                if (vc.is_local) {
                    size_t kv_sz = (size_t)num_snapshots * (size_t)vc.cap * kv_dim * 2;
                    vc.local_k_prefill_snap = impl_->alloc_shared(kv_sz);
                    vc.local_v_prefill_snap = impl_->alloc_shared(kv_sz);
                    kv_bytes_total += 2 * kv_sz;
                }
                vc.k_conv_prefill_snap = impl_->alloc_shared((size_t)num_snapshots * 3 * kv_dim * 2);
                vc.v_conv_prefill_snap = impl_->alloc_shared((size_t)num_snapshots * 3 * kv_dim * 2);
                vc.attn_conv_prefill_snap = impl_->alloc_shared((size_t)num_snapshots * 3 * D * 2);
                vc.mlp_conv_prefill_snap = impl_->alloc_shared((size_t)num_snapshots * 3 * D * 2);
            }
        }

        int T = max_batch_tokens;
        impl_->b_tokens = impl_->alloc_shared((size_t)T * sizeof(int32_t));
        impl_->b_stack = impl_->alloc_shared((size_t)6 * T * D * 2);
        impl_->b_prelude_part = impl_->alloc_shared((size_t)T * D * 2);
        impl_->b_bank = impl_->alloc_shared((size_t)2 * T * D * 2);
        impl_->b_prelude_dest = impl_->alloc_shared((size_t)T * D * sizeof(float));
        impl_->b_messages = impl_->alloc_shared((size_t)4 * T * D * sizeof(float));
        impl_->b_fp32_mix = impl_->alloc_shared((size_t)3 * T * D * sizeof(float));
        impl_->b_attn_in = impl_->alloc_shared((size_t)3 * T * D * 2);
        impl_->b_mlp_in = impl_->alloc_shared((size_t)T * D * 2);
        impl_->b_pair = impl_->alloc_shared((size_t)T * 2 * D * 2);
        impl_->b_ctrl_h = impl_->alloc_shared((size_t)std::max(3, T) * cfg.loop_gate_rank * 2);
        impl_->b_ctrl_tmp = impl_->alloc_shared((size_t)std::max(8, T) * D * sizeof(float));
        impl_->b_qrgs = impl_->alloc_shared((size_t)T * qrgs_dim * 2);
        impl_->b_kv_out = impl_->alloc_shared((size_t)T * 2 * kv_dim * 2);
        impl_->b_Q = impl_->alloc_shared((size_t)T * q_dim * 2);
        impl_->b_K = impl_->alloc_shared((size_t)T * kv_dim * 2);
        impl_->b_V = impl_->alloc_shared((size_t)T * kv_dim * 2);
        impl_->b_K_conv = impl_->alloc_shared((size_t)T * kv_dim * 2);
        impl_->b_V_conv = impl_->alloc_shared((size_t)T * kv_dim * 2);
        impl_->b_dyn_w = impl_->alloc_shared((size_t)std::max(2, T) * cfg.num_key_value_heads * 4 * 2);
        impl_->b_R = impl_->alloc_shared((size_t)T * r_dim * 2);
        impl_->b_rel_logits = impl_->alloc_shared((size_t)T * cfg.num_attention_heads * cfg.rel_extent * 2);
        impl_->b_gate = impl_->alloc_shared((size_t)T * q_dim * 2);
        impl_->b_sinks = impl_->alloc_shared((size_t)T * cfg.num_attention_heads * 2);
        impl_->b_attn_raw = impl_->alloc_shared((size_t)T * q_dim * 2);
        size_t attn_split_slots = std::max((size_t)8 * 64, (size_t)std::min(8, max_slots) * 8 * 32);
        impl_->b_attn_split_ml = impl_->alloc_shared(attn_split_slots * cfg.num_attention_heads * 2 * sizeof(float));
        impl_->b_attn_split_acc = impl_->alloc_shared(attn_split_slots * cfg.num_attention_heads * cfg.head_dim * sizeof(float));
        impl_->b_attn_proj = impl_->alloc_shared((size_t)T * D * 2);
        impl_->b_attn_out = impl_->alloc_shared((size_t)T * D * 2);
        impl_->b_mlp_raw = impl_->alloc_shared((size_t)T * D * 2);
        impl_->b_mlp_out = impl_->alloc_shared((size_t)T * D * 2);
        impl_->b_topk_ids = impl_->alloc_shared((size_t)T * cfg.num_experts_per_tok * sizeof(int32_t));
        impl_->b_topk_weights = impl_->alloc_shared((size_t)T * cfg.num_experts_per_tok * sizeof(float));
        impl_->b_router_logits = impl_->alloc_shared((size_t)T * cfg.n_routed_experts * sizeof(float));
        impl_->b_moe_act = impl_->alloc_shared((size_t)T * cfg.num_experts_per_tok * cfg.intermediate_size * sizeof(float));
        impl_->b_moe_offsets = impl_->alloc_shared((size_t)(cfg.n_routed_experts + 1) * sizeof(uint32_t));
        impl_->b_moe_sorted_tk = impl_->alloc_shared((size_t)T * cfg.num_experts_per_tok * sizeof(uint32_t));
        size_t max_moe_tiles = ((size_t)T * cfg.num_experts_per_tok + 63u) / 64u + (size_t)cfg.n_routed_experts;
        impl_->b_moe_tiles = impl_->alloc_shared(max_moe_tiles * 2 * sizeof(uint32_t));
        impl_->b_moe_tile_count = impl_->alloc_shared(sizeof(uint32_t));
        impl_->b_moe_indirect_w13 = impl_->alloc_shared(sizeof(uint32_t) * 3u);
        impl_->b_moe_indirect_w2 = impl_->alloc_shared(sizeof(uint32_t) * 3u);
        impl_->b_moe_part_counts = impl_->alloc_shared((size_t)32 * cfg.n_routed_experts * sizeof(uint32_t));
        impl_->b_moe_w2_out = impl_->alloc_shared((size_t)T * cfg.num_experts_per_tok * D * 2);
        impl_->b_logits = impl_->alloc_shared((size_t)8 * cfg.vocab_size * sizeof(float));
        impl_->b_out_token = impl_->alloc_shared(64 * sizeof(int32_t));
        size_t argmax_groups = ((size_t)cfg.vocab_size + 7u) / 8u;
        impl_->b_argmax_part_vals = impl_->alloc_shared(argmax_groups * sizeof(float));
        impl_->b_argmax_part_ids = impl_->alloc_shared(argmax_groups * sizeof(int32_t));
        impl_->b_sampled_summaries = impl_->alloc_shared((size_t)kSampledVerifyMaxRows * sizeof(SampledRowSummary));
        impl_->b_sampled_cands = impl_->alloc_shared((size_t)kSampledVerifyMaxRows * kSampledVerifyMaxCand * sizeof(SampledCand));
        impl_->b_dry_entries = impl_->alloc_shared((size_t)kMaxGpuDryTotal * sizeof(SparseDryEntry));
        impl_->b_dry_offsets = impl_->alloc_shared((size_t)(kSampledVerifyMaxRows + 1) * sizeof(int32_t));
        impl_->b_aux_states = impl_->alloc_shared((size_t)4 * T * D * 2);
        int n_ds_slots = std::min(4, max_slots);
        impl_->b_last_aux = impl_->alloc_shared((size_t)n_ds_slots * 4 * D * 2);

        {
            id<MTLCommandBuffer> qcb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> qenc = [qcb computeCommandEncoder];
            impl_->quantize_rowwise_fp8(qenc, impl_->unembed_w, impl_->unembed_fp8, impl_->unembed_sc,
                                        (uint32_t)cfg.unpadded_vocab_size, (uint32_t)D);
            for (int i = 0; i < cfg.num_hidden_layers; ++i) {
                auto& lw = impl_->layers[i];
                impl_->quantize_rowwise_fp8(qenc, lw.w_qrgs, lw.w_qrgs_fp8, lw.w_qrgs_sc, (uint32_t)qrgs_dim, (uint32_t)D);
                impl_->quantize_rowwise_fp8(qenc, lw.w_kv, lw.w_kv_fp8, lw.w_kv_sc, (uint32_t)(2 * kv_dim), (uint32_t)D);
                impl_->quantize_rowwise_fp8(qenc, lw.wo, lw.wo_fp8, lw.wo_sc, (uint32_t)D, (uint32_t)q_dim);
            }
            [qenc endEncoding];
            id<MTLBlitCommandEncoder> blit = [qcb blitCommandEncoder];
            id<MTLBuffer> prewire[] = {
                impl_->b_stack, impl_->b_prelude_part, impl_->b_bank, impl_->b_prelude_dest,
                impl_->b_messages, impl_->b_fp32_mix, impl_->b_attn_in, impl_->b_mlp_in,
                impl_->b_pair, impl_->b_ctrl_h, impl_->b_ctrl_tmp, impl_->b_qrgs,
                impl_->b_kv_out, impl_->b_Q, impl_->b_K, impl_->b_V, impl_->b_K_conv,
                impl_->b_V_conv, impl_->b_dyn_w, impl_->b_R, impl_->b_rel_logits,
                impl_->b_gate, impl_->b_sinks, impl_->b_attn_raw, impl_->b_attn_proj,
                impl_->b_attn_out, impl_->b_mlp_raw, impl_->b_mlp_out, impl_->b_moe_act,
                impl_->b_moe_w2_out, impl_->b_aux_states
            };
            for (id<MTLBuffer> buf : prewire) {
                if (buf && buf.length > 0) {
                    [blit fillBuffer:buf range:NSMakeRange(0, buf.length) value:0];
                }
            }
            [blit endEncoding];
            impl_->commit_and_wait(qcb);
            if (impl_->gpu_low_mem || impl_->device.recommendedMaxWorkingSetSize < (24ULL << 30)) {
                for (int i = 0; i < cfg.num_hidden_layers; ++i) {
                    impl_->layers[i].w_qrgs = nil;
                    impl_->layers[i].w_kv = nil;
                    impl_->layers[i].wo = nil;
                }
            }
        }

        for (int s = 0; s < max_slots; ++s) reset_cache(s);

        if (!disable_vision && cfg.has_vision && st.has("model.visual.proj_out.weight")) {
            impl_->vis_hidden = cfg.vision_hidden_size;
            impl_->vis_layers = cfg.vision_num_hidden_layers;
            impl_->vis_heads = cfg.vision_num_attention_heads;
            impl_->vis_head_dim = cfg.vision_hidden_size / cfg.vision_num_attention_heads;
            impl_->vis_inter = cfg.vision_intermediate_size;
            impl_->vis_patch = cfg.vision_native_patch_size;
            impl_->vis_merge = cfg.vision_adapter_merge_size;
            impl_->vis_proj_hidden = cfg.vision_projection_hidden_dim;
            impl_->vis_text_hidden = cfg.hidden_size;
            impl_->vis_posemb_grid = cfg.vision_posemb_grid_size;
            impl_->vis_ln_eps = cfg.vision_layer_norm_eps;
            impl_->vis_rope_theta = cfg.vision_rope_theta;

            impl_->vis_patch_emb_w = impl_->load_tensor(st, "model.visual.backbone.embeddings.patch_embedding.weight");
            impl_->vis_pos_emb = impl_->load_tensor(st, "model.visual.backbone.embeddings.position_embedding");
            impl_->vis_cls_emb = impl_->load_tensor(st, "model.visual.backbone.embeddings.class_embedding");
            impl_->vis_cls_pos_emb = impl_->load_tensor(st, "model.visual.backbone.embeddings.cls_position_embedding");
            impl_->vis_ln_pre_w = impl_->load_tensor(st, "model.visual.backbone.ln_pre.weight");
            impl_->vis_ln_pre_b = impl_->load_tensor(st, "model.visual.backbone.ln_pre.bias");

            impl_->vis_layer_weights.resize(static_cast<size_t>(impl_->vis_layers));
            for (int i = 0; i < impl_->vis_layers; ++i) {
                std::string p = "model.visual.backbone.layers." + std::to_string(i) + ".";
                auto& lw = impl_->vis_layer_weights[static_cast<size_t>(i)];
                lw.ln1_w = impl_->load_tensor(st, p + "ln_1.weight");
                lw.ln1_b = impl_->load_tensor(st, p + "ln_1.bias");
                lw.ln2_w = impl_->load_tensor(st, p + "ln_2.weight");
                lw.ln2_b = impl_->load_tensor(st, p + "ln_2.bias");
                lw.ls1_g = impl_->load_tensor(st, p + "ls_1.gamma");
                lw.ls2_g = impl_->load_tensor(st, p + "ls_2.gamma");
                lw.q_w = impl_->load_tensor(st, p + "self_attn.q_proj.weight");
                lw.q_b = impl_->load_tensor(st, p + "self_attn.q_proj.bias");
                lw.k_w = impl_->load_tensor(st, p + "self_attn.k_proj.weight");
                lw.k_b = impl_->load_tensor(st, p + "self_attn.k_proj.bias");
                lw.v_w = impl_->load_tensor(st, p + "self_attn.v_proj.weight");
                lw.v_b = impl_->load_tensor(st, p + "self_attn.v_proj.bias");
                lw.o_w = impl_->load_tensor(st, p + "self_attn.out_proj.weight");
                lw.o_b = impl_->load_tensor(st, p + "self_attn.out_proj.bias");
                lw.fc1_w = impl_->load_tensor(st, p + "mlp.c_fc.weight");
                lw.fc1_b = impl_->load_tensor(st, p + "mlp.c_fc.bias");
                lw.fc2_w = impl_->load_tensor(st, p + "mlp.c_proj.weight");
                lw.fc2_b = impl_->load_tensor(st, p + "mlp.c_proj.bias");
            }
            impl_->vis_proj_in_w = impl_->load_tensor(st, "model.visual.proj_in.weight");
            impl_->vis_proj_out_w = impl_->load_tensor(st, "model.visual.proj_out.weight");
            impl_->vision_loaded = true;
            fprintf(stderr, "[warpgrid-metal] Loaded Inkling2 Vision Tower (%d layers, D=%d -> %d, BF16)\n",
                    impl_->vis_layers, impl_->vis_hidden, impl_->vis_text_hidden);
        }

        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        fprintf(stderr, "[warpgrid-metal] Loaded Inkling-2-Mini on %s in %.2f s (KV: %.2f GiB%s, %d slots x max_seq=%d)\n",
                impl_->device.name.UTF8String, sec,
                kv_bytes_total / (1024.0 * 1024.0 * 1024.0),
                kv_int4 ? " INT4+BMS" : "", max_slots, max_seq_len);

        if (!dflash2_dir.empty()) {
            if (draft_k <= 0) draft_k = 7;
            impl_->load_dflash2(dflash2_dir, cfg, max_batch_tokens, n_ds_slots, model_dir + "/tokenizer.json");
            if (draft_k > impl_->df2_block - 1) draft_k = std::max(1, impl_->df2_block - 1);
        } else if (draft_k > 0) {
            impl_->load_dspark(model_dir, cfg, max_seq_len, max_batch_tokens, draft_vocab_file, n_ds_slots);
        }
        impl_->unembed_w = nil;
        st.advise_dontneed();

        const double eff_hicache_ram_gb = resolve_hicache_ram_gb_from_env(hicache_ram_gb, nullptr);
        if (eff_hicache_ram_gb > 0.0) {
            fprintf(stderr, "[warpgrid-metal] HiCache Tier-2 Host RAM bypassed on Apple Silicon UMA (zero-copy unified memory); Tier-3 NVMe SSD (--ssd-cache) remains active\n");
        }
        if (hicache_should_use_tier3_ssd(ssd_cache_dir, num_snapshots > 0, tp_size)) {
            const uint64_t ssd_fp = (impl_->cold_freq_fingerprint != 0u)
                ? impl_->cold_freq_fingerprint
                : compute_model_fingerprint(model_dir);
            ssd_cache.init(ssd_cache_dir, ssd_fp, ssd_cache_gb);
            if (ssd_cache.enabled()) {
                fprintf(stderr, "[warpgrid-ssd] Persistent NVMe prefix cache enabled: %s (quota=%.1f GiB, kv=%s, fp=%016llx)\n",
                        ssd_cache_dir.c_str(), ssd_cache_gb, kv_int4 ? "INT4+BMS" : "FP8",
                        static_cast<unsigned long long>(ssd_cache.model_fingerprint()));
            }
        }
    }
}

void Inkling2Model::fill_cold_moe_metrics(ColdMoeMetrics& cm) const {
    cm.active = (impl_->cold_pool_slots > 0);
    if (!cm.active) return;
    cm.metal_hits = impl_->cold_lru.hits();
    cm.metal_misses = impl_->cold_lru.misses();
    cm.metal_evictions = impl_->cold_lru.evictions();
    cm.lfu_decays = impl_->cold_lru.lfu_decays();
    cm.ghost_hits = impl_->cold_lru.ghost_hits();
    cm.scan_rejections = impl_->cold_lru.scan_rejections();
    cm.nvme_bytes_read = impl_->cold_nvme_bytes_read.load(std::memory_order_relaxed);
}

uint64_t Inkling2Model::compute_model_fingerprint(const std::string& model_dir) const {
    Sha256Hasher sha;
    auto mix = [&](uint64_t v) { sha.update(&v, sizeof(v)); };
    auto mix_f = [&](float v) { sha.update(&v, sizeof(v)); };
    auto mix_file = [&](const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            mix(0u);
            return;
        }
        mix(1u);
        char buf[65536];
        while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
            sha.update(buf, static_cast<size_t>(f.gcount()));
        }
    };

    mix_file(model_dir + "/config.json");
    mix_file(model_dir + "/model.safetensors.index.json");
    mix_file(model_dir + "/tokenizer.json");

    mix(static_cast<uint64_t>(kv_int4 ? 2u : 0u));
    uint64_t dense_fp8_only = (impl_->gpu_low_mem || (!impl_->layers.empty() && impl_->layers[0].w_qrgs == nil)) ? 1u : 0u;
    mix(dense_fp8_only);
    mix(static_cast<uint64_t>(dense_nvfp4 ? 1 : 0));
    mix(static_cast<uint64_t>(tp_size));
    mix(static_cast<uint64_t>(cfg.num_key_value_heads));
    mix(static_cast<uint64_t>(cfg.head_dim));
    mix(static_cast<uint64_t>(cfg.hidden_size));
    mix(static_cast<uint64_t>(cfg.num_experts_per_tok));
    mix(static_cast<uint64_t>(cfg.loop_gate_rank));
    mix_f(cfg.qk_l2_clip_threshold);
    mix_f(cfg.rel_l2_clip_threshold);
    mix_f(cfg.route_scale);
    mix_f(cfg.mlp_gate_softcap);
    mix_f(cfg.mlp_up_softcap);
    mix_f(cfg.final_logit_softcapping);
    mix(static_cast<uint64_t>(st.total_file_bytes()));
    for (const auto& lw : impl_->layers) {
        uint64_t qk = lw.is_q3 ? 3 : (lw.is_q2 ? 2 : (lw.is_mxfp8 ? 8 : 4));
        mix(qk);
    }

    const auto& all_tensors = st.tensors();
    std::vector<std::string> sorted_names;
    sorted_names.reserve(all_tensors.size());
    for (const auto& kv : all_tensors) sorted_names.push_back(kv.first);
    std::sort(sorted_names.begin(), sorted_names.end());
    mix(static_cast<uint64_t>(sorted_names.size()));

    std::vector<uint8_t> sample_buf;
    constexpr size_t kFullTensorThresh = 65536u;
    constexpr size_t kWindowBytes = 4096u;
    constexpr int kNumWindows = 16;
    for (const std::string& tname : sorted_names) {
        const auto& ti = all_tensors.at(tname);
        sha.update(tname.data(), tname.size());
        mix(0xFFu);
        sha.update(ti.dtype.data(), ti.dtype.size());
        mix(static_cast<uint64_t>(ti.shape.size()));
        for (int64_t dim : ti.shape) mix(static_cast<uint64_t>(dim));
        mix(static_cast<uint64_t>(ti.nbytes));
        if (ti.nbytes == 0) continue;

        if (ti.nbytes <= kFullTensorThresh) {
            sample_buf.resize(ti.nbytes);
            st.pread_slice(tname, 0, sample_buf.data(), ti.nbytes);
            sha.update(sample_buf.data(), ti.nbytes);
        } else {
            const size_t max_off = ti.nbytes - kWindowBytes;
            sample_buf.resize(kWindowBytes);
            for (int w = 0; w < kNumWindows; ++w) {
                const size_t off = (max_off * static_cast<size_t>(w)) / static_cast<size_t>(kNumWindows - 1);
                st.pread_slice(tname, off, sample_buf.data(), kWindowBytes);
                sha.update(sample_buf.data(), kWindowBytes);
            }
        }
    }
    return sha.finalize_u64();
}

bool Inkling2Model::export_prefix_to_ssd(
    int slot_id, const std::vector<int64_t>& tokens,
    int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id)
{
    if (!ssd_cache.enabled() || num_blocks <= 0 || num_blocks > max_blocks_per_seq ||
        snap_id < 0 || snap_id >= num_snapshots) return false;
    if ((int)phys_blocks.size() < num_blocks || (int)tokens.size() < num_blocks * kKvBlockSize) return false;
    for (int b = 0; b < num_blocks; ++b) {
        if (phys_blocks[b] < 0 || phys_blocks[b] >= num_kv_blocks) return false;
    }
    (void)slot_id;

    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    uint32_t n_global = 0, n_local = 0, local_cap = 0;
    for (const auto& vc : impl_->caches) {
        if (vc.is_local) {
            ++n_local;
            local_cap = static_cast<uint32_t>(vc.cap);
        } else {
            ++n_global;
        }
    }

    SsdKvPayload payload;
    payload.hdr.num_blocks = static_cast<uint32_t>(num_blocks);
    payload.hdr.num_global_visits = n_global;
    payload.hdr.num_local_visits = n_local;
    payload.hdr.kv_dim = static_cast<uint32_t>(kv_dim);
    payload.hdr.num_kv_heads = static_cast<uint32_t>(cfg.num_key_value_heads);
    payload.hdr.hidden_size = static_cast<uint32_t>(D);
    payload.hdr.local_cap = local_cap;
    payload.hdr.flags = kv_int4 ? kSsdKvFlagGlobalInt4Bms : 0u;
    payload.tokens.assign(tokens.begin(), tokens.begin() + static_cast<size_t>(num_blocks) * kKvBlockSize);

    if (kv_int4) {
        const size_t blk_i4_bytes = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(kv_dim / 2);
        const size_t blk_sc4_bytes = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(cfg.num_key_value_heads) * 2u;
        const size_t blk_mu_bytes = static_cast<size_t>(kKvBlockSize / 16) * static_cast<size_t>(kv_dim / 2);
        const size_t blk_musc_bytes = static_cast<size_t>(kKvBlockSize / 16) * static_cast<size_t>(cfg.num_key_value_heads) * 2u;
        const size_t per_blk_total = 2u * (blk_i4_bytes + blk_sc4_bytes + blk_mu_bytes + blk_musc_bytes);
        payload.global_kv_raw.resize(static_cast<size_t>(n_global) * static_cast<size_t>(num_blocks) * per_blk_total);

        size_t g_off = 0;
        for (const auto& vc : impl_->caches) {
            if (vc.is_local) continue;
            const uint8_t* k_base = static_cast<const uint8_t*>(vc.k_cache_int4.contents);
            const uint8_t* v_base = static_cast<const uint8_t*>(vc.v_cache_int4.contents);
            const uint8_t* ks_base = static_cast<const uint8_t*>(vc.k_scale_int4.contents);
            const uint8_t* vs_base = static_cast<const uint8_t*>(vc.v_scale_int4.contents);
            const uint8_t* km_base = static_cast<const uint8_t*>(vc.k_mu_int4.contents);
            const uint8_t* vm_base = static_cast<const uint8_t*>(vc.v_mu_int4.contents);
            const uint8_t* kms_base = static_cast<const uint8_t*>(vc.k_mu_scale.contents);
            const uint8_t* vms_base = static_cast<const uint8_t*>(vc.v_mu_scale.contents);
            for (int b = 0; b < num_blocks; ++b) {
                size_t blk_idx = static_cast<size_t>(phys_blocks[b]);
                std::memcpy(payload.global_kv_raw.data() + g_off, k_base + blk_idx * blk_i4_bytes, blk_i4_bytes);
                g_off += blk_i4_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, v_base + blk_idx * blk_i4_bytes, blk_i4_bytes);
                g_off += blk_i4_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, ks_base + blk_idx * blk_sc4_bytes, blk_sc4_bytes);
                g_off += blk_sc4_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, vs_base + blk_idx * blk_sc4_bytes, blk_sc4_bytes);
                g_off += blk_sc4_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, km_base + blk_idx * blk_mu_bytes, blk_mu_bytes);
                g_off += blk_mu_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, vm_base + blk_idx * blk_mu_bytes, blk_mu_bytes);
                g_off += blk_mu_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, kms_base + blk_idx * blk_musc_bytes, blk_musc_bytes);
                g_off += blk_musc_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, vms_base + blk_idx * blk_musc_bytes, blk_musc_bytes);
                g_off += blk_musc_bytes;
            }
        }
    } else {
        const size_t blk_kv_bytes = static_cast<size_t>(kKvBlockSize) * kv_dim * sizeof(uint8_t);
        const size_t blk_sc_bytes = static_cast<size_t>(kKvBlockSize) * cfg.num_key_value_heads * sizeof(float);
        const size_t per_blk_total = 2 * blk_kv_bytes + 2 * blk_sc_bytes;
        payload.global_kv_raw.resize(static_cast<size_t>(n_global) * num_blocks * per_blk_total);

        size_t g_off = 0;
        for (const auto& vc : impl_->caches) {
            if (vc.is_local) continue;
            const uint8_t* k_base = static_cast<const uint8_t*>(vc.k_cache_fp8.contents);
            const uint8_t* v_base = static_cast<const uint8_t*>(vc.v_cache_fp8.contents);
            const uint8_t* ks_base = static_cast<const uint8_t*>(vc.k_scale_fp8.contents);
            const uint8_t* vs_base = static_cast<const uint8_t*>(vc.v_scale_fp8.contents);
            for (int b = 0; b < num_blocks; ++b) {
                size_t pos_off = static_cast<size_t>(phys_blocks[b]) * kKvBlockSize;
                std::memcpy(payload.global_kv_raw.data() + g_off, k_base + pos_off * kv_dim, blk_kv_bytes);
                g_off += blk_kv_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, v_base + pos_off * kv_dim, blk_kv_bytes);
                g_off += blk_kv_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, ks_base + pos_off * cfg.num_key_value_heads * sizeof(float), blk_sc_bytes);
                g_off += blk_sc_bytes;
                std::memcpy(payload.global_kv_raw.data() + g_off, vs_base + pos_off * cfg.num_key_value_heads * sizeof(float), blk_sc_bytes);
                g_off += blk_sc_bytes;
            }
        }
    }

    const size_t conv_kv_bytes = static_cast<size_t>(3) * kv_dim * 2;
    const size_t conv_d_bytes = static_cast<size_t>(3) * D * 2;
    size_t snap_bytes = 0;
    for (const auto& vc : impl_->caches) {
        if (vc.is_local) {
            snap_bytes += 2 * static_cast<size_t>(vc.cap) * kv_dim * 2;
        }
        snap_bytes += 2 * conv_kv_bytes + 2 * conv_d_bytes;
    }
    payload.local_snap_raw.resize(snap_bytes);

    size_t l_off = 0;
    for (const auto& vc : impl_->caches) {
        if (vc.is_local) {
            size_t one_kv = static_cast<size_t>(vc.cap) * kv_dim * 2;
            size_t so = static_cast<size_t>(snap_id) * one_kv;
            std::memcpy(payload.local_snap_raw.data() + l_off,
                        static_cast<const uint8_t*>(vc.local_k_prefill_snap.contents) + so, one_kv);
            l_off += one_kv;
            std::memcpy(payload.local_snap_raw.data() + l_off,
                        static_cast<const uint8_t*>(vc.local_v_prefill_snap.contents) + so, one_kv);
            l_off += one_kv;
        }
        size_t ko = static_cast<size_t>(snap_id) * conv_kv_bytes;
        size_t doff = static_cast<size_t>(snap_id) * conv_d_bytes;
        std::memcpy(payload.local_snap_raw.data() + l_off,
                    static_cast<const uint8_t*>(vc.k_conv_prefill_snap.contents) + ko, conv_kv_bytes);
        l_off += conv_kv_bytes;
        std::memcpy(payload.local_snap_raw.data() + l_off,
                    static_cast<const uint8_t*>(vc.v_conv_prefill_snap.contents) + ko, conv_kv_bytes);
        l_off += conv_kv_bytes;
        std::memcpy(payload.local_snap_raw.data() + l_off,
                    static_cast<const uint8_t*>(vc.attn_conv_prefill_snap.contents) + doff, conv_d_bytes);
        l_off += conv_d_bytes;
        std::memcpy(payload.local_snap_raw.data() + l_off,
                    static_cast<const uint8_t*>(vc.mlp_conv_prefill_snap.contents) + doff, conv_d_bytes);
        l_off += conv_d_bytes;
    }

    return ssd_cache.save(std::move(payload));
}

bool Inkling2Model::import_prefix_from_ssd(
    const std::vector<int64_t>& prompt_tokens,
    RadixPrefixCache& pcache, PrefixMatch& out_match)
{
    if (!ssd_cache.enabled() || num_snapshots <= 0) return false;
    auto t0 = std::chrono::steady_clock::now();
    SsdKvPayload payload;
    if (!ssd_cache.load_longest_match(prompt_tokens, payload)) return false;

    if ((payload.hdr.flags & kSsdKvFlagLocalFp8) != 0u) return false;
    bool payload_i4 = (payload.hdr.flags & kSsdKvFlagGlobalInt4Bms) != 0u;
    if (payload_i4 != kv_int4) return false;

    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    int num_blocks = static_cast<int>(payload.hdr.num_blocks);
    if (num_blocks <= 0 || num_blocks > max_blocks_per_seq ||
        static_cast<int>(payload.hdr.kv_dim) != kv_dim ||
        static_cast<int>(payload.hdr.num_kv_heads) != cfg.num_key_value_heads ||
        static_cast<int>(payload.hdr.hidden_size) != D) return false;

    uint32_t expected_global = 0, expected_local = 0, local_cap = 0;
    const size_t blk_kv_bytes = static_cast<size_t>(kKvBlockSize) * kv_dim * sizeof(uint8_t);
    const size_t blk_sc_bytes = static_cast<size_t>(kKvBlockSize) * cfg.num_key_value_heads * sizeof(float);
    const size_t blk_i4_bytes = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(kv_dim / 2);
    const size_t blk_sc4_bytes = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(cfg.num_key_value_heads) * 2u;
    const size_t blk_mu_bytes = static_cast<size_t>(kKvBlockSize / 16) * static_cast<size_t>(kv_dim / 2);
    const size_t blk_musc_bytes = static_cast<size_t>(kKvBlockSize / 16) * static_cast<size_t>(cfg.num_key_value_heads) * 2u;
    const size_t per_blk_global = kv_int4
        ? (2u * (blk_i4_bytes + blk_sc4_bytes + blk_mu_bytes + blk_musc_bytes))
        : (2u * blk_kv_bytes + 2u * blk_sc_bytes);
    const size_t conv_kv_bytes = static_cast<size_t>(3) * kv_dim * 2;
    const size_t conv_d_bytes = static_cast<size_t>(3) * D * 2;
    size_t expected_local_bytes = 0;
    for (const auto& vc : impl_->caches) {
        if (vc.is_local) {
            ++expected_local;
            local_cap = static_cast<uint32_t>(vc.cap);
            expected_local_bytes += 2 * static_cast<size_t>(vc.cap) * kv_dim * 2;
        } else {
            ++expected_global;
        }
        expected_local_bytes += 2 * conv_kv_bytes + 2 * conv_d_bytes;
    }
    const size_t expected_global_bytes =
        static_cast<size_t>(expected_global) * static_cast<size_t>(num_blocks) * per_blk_global;
    if (payload.hdr.local_cap != local_cap ||
        payload.hdr.num_global_visits != expected_global ||
        payload.hdr.num_local_visits != expected_local ||
        payload.global_kv_raw.size() != expected_global_bytes ||
        payload.local_snap_raw.size() != expected_local_bytes) {
        return false;
    }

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
    if (sid < 0) {
        pcache.release_slot_blocks(blocks);
        return false;
    }

    size_t g_off = 0;
    if (kv_int4) {
        for (auto& vc : impl_->caches) {
            if (vc.is_local) continue;
            uint8_t* k_base = static_cast<uint8_t*>(vc.k_cache_int4.contents);
            uint8_t* v_base = static_cast<uint8_t*>(vc.v_cache_int4.contents);
            uint8_t* ks_base = static_cast<uint8_t*>(vc.k_scale_int4.contents);
            uint8_t* vs_base = static_cast<uint8_t*>(vc.v_scale_int4.contents);
            uint8_t* km_base = static_cast<uint8_t*>(vc.k_mu_int4.contents);
            uint8_t* vm_base = static_cast<uint8_t*>(vc.v_mu_int4.contents);
            uint8_t* kms_base = static_cast<uint8_t*>(vc.k_mu_scale.contents);
            uint8_t* vms_base = static_cast<uint8_t*>(vc.v_mu_scale.contents);
            for (int b = 0; b < num_blocks; ++b) {
                size_t blk_idx = static_cast<size_t>(blocks[b]);
                std::memcpy(k_base + blk_idx * blk_i4_bytes, payload.global_kv_raw.data() + g_off, blk_i4_bytes);
                g_off += blk_i4_bytes;
                std::memcpy(v_base + blk_idx * blk_i4_bytes, payload.global_kv_raw.data() + g_off, blk_i4_bytes);
                g_off += blk_i4_bytes;
                std::memcpy(ks_base + blk_idx * blk_sc4_bytes, payload.global_kv_raw.data() + g_off, blk_sc4_bytes);
                g_off += blk_sc4_bytes;
                std::memcpy(vs_base + blk_idx * blk_sc4_bytes, payload.global_kv_raw.data() + g_off, blk_sc4_bytes);
                g_off += blk_sc4_bytes;
                std::memcpy(km_base + blk_idx * blk_mu_bytes, payload.global_kv_raw.data() + g_off, blk_mu_bytes);
                g_off += blk_mu_bytes;
                std::memcpy(vm_base + blk_idx * blk_mu_bytes, payload.global_kv_raw.data() + g_off, blk_mu_bytes);
                g_off += blk_mu_bytes;
                std::memcpy(kms_base + blk_idx * blk_musc_bytes, payload.global_kv_raw.data() + g_off, blk_musc_bytes);
                g_off += blk_musc_bytes;
                std::memcpy(vms_base + blk_idx * blk_musc_bytes, payload.global_kv_raw.data() + g_off, blk_musc_bytes);
                g_off += blk_musc_bytes;
            }
        }
    } else {
        for (auto& vc : impl_->caches) {
            if (vc.is_local) continue;
            uint8_t* k_base = static_cast<uint8_t*>(vc.k_cache_fp8.contents);
            uint8_t* v_base = static_cast<uint8_t*>(vc.v_cache_fp8.contents);
            uint8_t* ks_base = static_cast<uint8_t*>(vc.k_scale_fp8.contents);
            uint8_t* vs_base = static_cast<uint8_t*>(vc.v_scale_fp8.contents);
            for (int b = 0; b < num_blocks; ++b) {
                size_t pos_off = static_cast<size_t>(blocks[b]) * kKvBlockSize;
                std::memcpy(k_base + pos_off * kv_dim, payload.global_kv_raw.data() + g_off, blk_kv_bytes);
                g_off += blk_kv_bytes;
                std::memcpy(v_base + pos_off * kv_dim, payload.global_kv_raw.data() + g_off, blk_kv_bytes);
                g_off += blk_kv_bytes;
                std::memcpy(ks_base + pos_off * cfg.num_key_value_heads * sizeof(float), payload.global_kv_raw.data() + g_off, blk_sc_bytes);
                g_off += blk_sc_bytes;
                std::memcpy(vs_base + pos_off * cfg.num_key_value_heads * sizeof(float), payload.global_kv_raw.data() + g_off, blk_sc_bytes);
                g_off += blk_sc_bytes;
            }
        }
    }

    size_t l_off = 0;
    for (auto& vc : impl_->caches) {
        if (vc.is_local) {
            size_t one_kv = static_cast<size_t>(vc.cap) * kv_dim * 2;
            size_t so = static_cast<size_t>(sid) * one_kv;
            std::memcpy(static_cast<uint8_t*>(vc.local_k_prefill_snap.contents) + so,
                        payload.local_snap_raw.data() + l_off, one_kv);
            l_off += one_kv;
            std::memcpy(static_cast<uint8_t*>(vc.local_v_prefill_snap.contents) + so,
                        payload.local_snap_raw.data() + l_off, one_kv);
            l_off += one_kv;
        }
        size_t ko = static_cast<size_t>(sid) * conv_kv_bytes;
        size_t doff = static_cast<size_t>(sid) * conv_d_bytes;
        std::memcpy(static_cast<uint8_t*>(vc.k_conv_prefill_snap.contents) + ko,
                    payload.local_snap_raw.data() + l_off, conv_kv_bytes);
        l_off += conv_kv_bytes;
        std::memcpy(static_cast<uint8_t*>(vc.v_conv_prefill_snap.contents) + ko,
                    payload.local_snap_raw.data() + l_off, conv_kv_bytes);
        l_off += conv_kv_bytes;
        std::memcpy(static_cast<uint8_t*>(vc.attn_conv_prefill_snap.contents) + doff,
                    payload.local_snap_raw.data() + l_off, conv_d_bytes);
        l_off += conv_d_bytes;
        std::memcpy(static_cast<uint8_t*>(vc.mlp_conv_prefill_snap.contents) + doff,
                    payload.local_snap_raw.data() + l_off, conv_d_bytes);
        l_off += conv_d_bytes;
    }

    pcache.publish_prefix(payload.tokens, num_blocks, blocks, sid);
    pcache.release_slot_blocks(blocks);
    out_match = pcache.acquire_prefix(prompt_tokens);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid-ssd] Rehydrated %d cached prefix tokens (%d blocks) from NVMe SSD in %.1f ms!\n",
            out_match.hit_tokens, num_blocks, ms);
    return out_match.hit_tokens > 0;
}

void Inkling2Model::reset_cache(int slot_id) {
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    for (auto& vc : impl_->caches) {
        memset(static_cast<uint8_t*>(vc.k_conv_state.contents) + (size_t)slot_id * 3 * kv_dim * 2, 0, (size_t)3 * kv_dim * 2);
        memset(static_cast<uint8_t*>(vc.v_conv_state.contents) + (size_t)slot_id * 3 * kv_dim * 2, 0, (size_t)3 * kv_dim * 2);
        memset(static_cast<uint8_t*>(vc.attn_conv_state.contents) + (size_t)slot_id * 3 * D * 2, 0, (size_t)3 * D * 2);
        memset(static_cast<uint8_t*>(vc.mlp_conv_state.contents) + (size_t)slot_id * 3 * D * 2, 0, (size_t)3 * D * 2);
    }
}

void Inkling2Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (snap_id < 0 || snap_id >= num_snapshots) return;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    for (auto& vc : impl_->caches) {
        if (vc.is_local) {
            size_t one_kv = (size_t)vc.cap * kv_dim * 2;
            size_t src_off = (size_t)slot_id * one_kv;
            size_t dst_off = (size_t)snap_id * one_kv;
            memcpy(static_cast<uint8_t*>(vc.local_k_prefill_snap.contents) + dst_off,
                   static_cast<uint8_t*>(vc.k_cache.contents) + src_off, one_kv);
            memcpy(static_cast<uint8_t*>(vc.local_v_prefill_snap.contents) + dst_off,
                   static_cast<uint8_t*>(vc.v_cache.contents) + src_off, one_kv);
        }
        size_t k_sz = (size_t)3 * kv_dim * 2;
        size_t d_sz = (size_t)3 * D * 2;
        memcpy(static_cast<uint8_t*>(vc.k_conv_prefill_snap.contents) + (size_t)snap_id * k_sz,
               static_cast<uint8_t*>(vc.k_conv_state.contents) + (size_t)slot_id * k_sz, k_sz);
        memcpy(static_cast<uint8_t*>(vc.v_conv_prefill_snap.contents) + (size_t)snap_id * k_sz,
               static_cast<uint8_t*>(vc.v_conv_state.contents) + (size_t)slot_id * k_sz, k_sz);
        memcpy(static_cast<uint8_t*>(vc.attn_conv_prefill_snap.contents) + (size_t)snap_id * d_sz,
               static_cast<uint8_t*>(vc.attn_conv_state.contents) + (size_t)slot_id * d_sz, d_sz);
        memcpy(static_cast<uint8_t*>(vc.mlp_conv_prefill_snap.contents) + (size_t)snap_id * d_sz,
               static_cast<uint8_t*>(vc.mlp_conv_state.contents) + (size_t)slot_id * d_sz, d_sz);
    }
    if (impl_->df2_loaded && !impl_->df2_k_snap.empty() && slot_id >= 0 && slot_id < impl_->dspark_slots) {
        impl_->sync_async();
        size_t df2_kv_dim = (size_t)impl_->df2_kv_heads * (size_t)impl_->df2_head_dim;
        size_t one_df2 = (size_t)impl_->df2_kv_cap * df2_kv_dim * 2;
        size_t src_off = (size_t)slot_id * one_df2;
        size_t dst_off = (size_t)snap_id * one_df2;
        for (int i = 0; i < impl_->df2_num_layers; ++i) {
            memcpy(static_cast<uint8_t*>(impl_->df2_k_snap[i].contents) + dst_off,
                   static_cast<uint8_t*>(impl_->df2_k_cache[i].contents) + src_off, one_df2);
            memcpy(static_cast<uint8_t*>(impl_->df2_v_snap[i].contents) + dst_off,
                   static_cast<uint8_t*>(impl_->df2_v_cache[i].contents) + src_off, one_df2);
        }
    }
}

void Inkling2Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (snap_id < 0 || snap_id >= num_snapshots) return;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    for (auto& vc : impl_->caches) {
        if (vc.is_local) {
            size_t one_kv = (size_t)vc.cap * kv_dim * 2;
            size_t src_off = (size_t)snap_id * one_kv;
            size_t dst_off = (size_t)slot_id * one_kv;
            memcpy(static_cast<uint8_t*>(vc.k_cache.contents) + dst_off,
                   static_cast<uint8_t*>(vc.local_k_prefill_snap.contents) + src_off, one_kv);
            memcpy(static_cast<uint8_t*>(vc.v_cache.contents) + dst_off,
                   static_cast<uint8_t*>(vc.local_v_prefill_snap.contents) + src_off, one_kv);
        }
        size_t k_sz = (size_t)3 * kv_dim * 2;
        size_t d_sz = (size_t)3 * D * 2;
        memcpy(static_cast<uint8_t*>(vc.k_conv_state.contents) + (size_t)slot_id * k_sz,
               static_cast<uint8_t*>(vc.k_conv_prefill_snap.contents) + (size_t)snap_id * k_sz, k_sz);
        memcpy(static_cast<uint8_t*>(vc.v_conv_state.contents) + (size_t)slot_id * k_sz,
               static_cast<uint8_t*>(vc.v_conv_prefill_snap.contents) + (size_t)snap_id * k_sz, k_sz);
        memcpy(static_cast<uint8_t*>(vc.attn_conv_state.contents) + (size_t)slot_id * d_sz,
               static_cast<uint8_t*>(vc.attn_conv_prefill_snap.contents) + (size_t)snap_id * d_sz, d_sz);
        memcpy(static_cast<uint8_t*>(vc.mlp_conv_state.contents) + (size_t)slot_id * d_sz,
               static_cast<uint8_t*>(vc.mlp_conv_prefill_snap.contents) + (size_t)snap_id * d_sz, d_sz);
    }
    if (impl_->df2_loaded && !impl_->df2_k_snap.empty() && slot_id >= 0 && slot_id < impl_->dspark_slots) {
        impl_->sync_async();
        size_t df2_kv_dim = (size_t)impl_->df2_kv_heads * (size_t)impl_->df2_head_dim;
        size_t one_df2 = (size_t)impl_->df2_kv_cap * df2_kv_dim * 2;
        size_t src_off = (size_t)snap_id * one_df2;
        size_t dst_off = (size_t)slot_id * one_df2;
        for (int i = 0; i < impl_->df2_num_layers; ++i) {
            memcpy(static_cast<uint8_t*>(impl_->df2_k_cache[i].contents) + dst_off,
                   static_cast<uint8_t*>(impl_->df2_k_snap[i].contents) + src_off, one_df2);
            memcpy(static_cast<uint8_t*>(impl_->df2_v_cache[i].contents) + dst_off,
                   static_cast<uint8_t*>(impl_->df2_v_snap[i].contents) + src_off, one_df2);
        }
    }
}

void Inkling2Model::save_prefill_snapshot(int slot_id) {
    save_boundary_snapshot(slot_id, slot_id);
}

void Inkling2Model::restore_prefill_snapshot(int slot_id) {
    restore_boundary_snapshot(slot_id, slot_id);
}

void Inkling2Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= max_slots || num_blocks <= 0) return;
    int n = std::min(num_blocks, max_blocks_per_seq);
    int32_t* dst = static_cast<int32_t*>(impl_->b_block_tables.contents) + (size_t)slot_id * max_blocks_per_seq;
    memcpy(dst, blocks, (size_t)n * sizeof(int32_t));
}

int32_t Inkling2Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    const int saved_tail_rem = prefill_tail_remaining;
    prefill_tail_remaining = 0;
    const bool explicit_prefill = next_forward_is_prefill;
    next_forward_is_prefill = false;
    const bool allow_prune = (prefill_topk > 0 && prefill_topk < cfg.num_experts_per_tok && (T + saved_tail_rem) >= 32);
    const int exact_tail = std::max(0, prefill_exact_tail);
    const int tail_in_chunk = std::max(0, exact_tail - saved_tail_rem);
    struct PruneGuard {
        uint32_t& pk; uint32_t& pl; bool& pf; bool prev_pf;
        ~PruneGuard() { pk = 0u; pl = 0u; pf = prev_pf; }
    } prune_guard{impl_->cur_prune_k, impl_->cur_prune_limit, impl_->cold_prefill_context, impl_->cold_prefill_context};
    impl_->cold_prefill_context = explicit_prefill || ((T + saved_tail_rem) > 8);
    if (allow_prune) {
        impl_->cur_prune_k = (uint32_t)prefill_topk;
        impl_->cur_prune_limit = (uint32_t)std::max(0, T - tail_in_chunk);
    }
    @autoreleasepool {
        impl_->forward_internal(cfg, max_batch_tokens, h_tokens, T, start_pos, slot_id, true, profile_stages, false);
        return static_cast<const int32_t*>(impl_->b_out_token.contents)[0];
    }
}

void Inkling2Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens)
{
    @autoreleasepool {
        if (B <= 0) return;
        if (B == 1) {
            h_out_tokens[0] = forward_and_greedy(&h_tokens[0], 1, h_positions[0], h_slots[0]);
            return;
        }
        int off = 0;
        int max_b = std::max(1, std::min(max_slots, max_batch_tokens));
        while (off < B) {
            int chunk = std::min(max_b, B - off);
            if (chunk == 1) {
                h_out_tokens[off] = forward_and_greedy(&h_tokens[off], 1, h_positions[off], h_slots[off]);
            } else {
                impl_->forward_internal(cfg, max_batch_tokens, h_tokens + off, chunk, 0, 0, true,
                                        profile_stages, false, 0, h_slots + off, h_positions + off);
                memcpy(h_out_tokens + off, impl_->b_out_token.contents, (size_t)chunk * sizeof(int32_t));
            }
            off += chunk;
        }
    }
}

void Inkling2Model::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits)
{
    @autoreleasepool {
        const size_t V = (size_t)cfg.unpadded_vocab_size;
        h_logits.resize((size_t)std::max(0, B) * V);
        if (B <= 0) return;
        if (B == 1) {
            impl_->forward_internal(cfg, max_batch_tokens, &h_tokens[0], 1, h_positions[0], h_slots[0], false, profile_stages, false);
            memcpy(h_logits.data(), impl_->b_logits.contents, V * sizeof(float));
            return;
        }
        int off = 0;
        int max_b = std::max(1, std::min(8, std::min(max_slots, max_batch_tokens)));
        while (off < B) {
            int chunk = std::min(max_b, B - off);
            if (chunk == 1) {
                impl_->forward_internal(cfg, max_batch_tokens, &h_tokens[off], 1, h_positions[off], h_slots[off],
                                        false, profile_stages, false, off);
            } else {
                impl_->forward_internal(cfg, max_batch_tokens, h_tokens + off, chunk, 0, 0, true,
                                        profile_stages, false, off, h_slots + off, h_positions + off);
            }
            memcpy(h_logits.data() + (size_t)off * V, impl_->b_logits.contents, (size_t)chunk * V * sizeof(float));
            off += chunk;
        }
    }
}

void Inkling2Model::forward_ragged_prefill_greedy(
    const int32_t* h_tokens, const int32_t* h_tok_slots, const int32_t* h_tok_pos,
    const int32_t* h_slots, const int32_t* h_offsets,
    int B, int total_T, int32_t* h_out_tokens,
    const float* temps, const float* top_ps,
    const int* top_ks, std::mt19937* const* rngs,
    const float* min_ps)
{
    (void)h_tok_slots;
    (void)total_T;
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
}

void Inkling2Model::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    @autoreleasepool {
        impl_->forward_internal(cfg, max_batch_tokens, h_tokens, T, start_pos, 0, true, profile_stages, true);
        memcpy(h_out_tokens, impl_->b_out_token.contents, (size_t)T * sizeof(int32_t));
    }
}

static void extract_metal_verify_logits(
    Inkling2Model::Impl* impl, const InklingConfig& cfg, int T, std::vector<float>& h_logits)
{
    const size_t V = (size_t)cfg.unpadded_vocab_size;
    h_logits.resize((size_t)T * V);
    if (T <= 8) {
        memcpy(h_logits.data(), impl->b_logits.contents, (size_t)T * V * sizeof(float));
        return;
    }
    const uint32_t D = (uint32_t)cfg.hidden_size;
    for (int off = 0; off < T; off += 8) {
        uint32_t chunk = (uint32_t)std::min(8, T - off);
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl->encode_linear_fp8(enc, impl->b_mlp_in, (size_t)off * D * 2, impl->unembed_fp8, 0,
                                impl->unembed_sc, 0, nil, 0, impl->b_logits, 0,
                                chunk, (uint32_t)cfg.unpadded_vocab_size, D, true);
        [enc endEncoding];
        impl->commit_and_wait(cb);
        memcpy(h_logits.data() + (size_t)off * V, impl->b_logits.contents, (size_t)chunk * V * sizeof(float));
    }
}

void Inkling2Model::forward_verify_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits) {
    @autoreleasepool {
        impl_->forward_internal(cfg, max_batch_tokens, h_tokens, T, start_pos, 0, true, profile_stages, true);
        extract_metal_verify_logits(impl_.get(), cfg, T, h_logits);
    }
}

SpecVerifyResult Inkling2Model::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker)
{
    @autoreleasepool {
        if (T <= 0 || T > 8) {
            std::vector<float> h_logits;
            forward_verify_logits(h_tokens, T, start_pos, h_logits);
            return speculative_verify_sequence(
                h_logits.data(), T - 1, cfg.unpadded_vocab_size,
                h_tokens + 1, temp, top_p, rng, cfg.final_logit_softcapping,
                draft_dists, think_tracker, top_k, min_p, dry_tracker);
        }
        int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
        std::vector<SparseDryEntry> h_dry_entries;
        const bool dry_packed = pack_sparse_dry_block(
            dry_tracker, h_tokens + 1, T - 1, 0, h_dry_offsets, h_dry_entries);
        const bool force_cpu = (min_p > 0.0f) || !dry_packed;
        const bool has_dry = !h_dry_entries.empty();
        if (has_dry) {
            memcpy(impl_->b_dry_entries.contents, h_dry_entries.data(), h_dry_entries.size() * sizeof(SparseDryEntry));
            memcpy(impl_->b_dry_offsets.contents, h_dry_offsets, (size_t)(T + 1) * sizeof(int32_t));
        }
        SampledVerifyExtractArgs args{};
        fill_verify_row_args(args, 0, T - 1, h_tokens + 1, temp, top_p, think_tracker, top_k);
        impl_->forward_internal(cfg, max_batch_tokens, h_tokens, T, start_pos, 0, true, profile_stages, true,
                                0, nullptr, nullptr, 1, &args, has_dry);
        const auto* sums = static_cast<const SampledRowSummary*>(impl_->b_sampled_summaries.contents);
        const auto* cands = static_cast<const SampledCand*>(impl_->b_sampled_cands.contents);
        SpecVerifyResult res{};
        if (!force_cpu && speculative_verify_from_shards(
                sums, cands, 1, T, 0, T - 1,
                cfg.unpadded_vocab_size, h_tokens + 1, temp, top_p, rng, res, top_k, draft_dists)) {
            return res;
        }
        std::vector<float> h_logits;
        extract_metal_verify_logits(impl_.get(), cfg, T, h_logits);
        return speculative_verify_sequence(
            h_logits.data(), T - 1, cfg.unpadded_vocab_size,
            h_tokens + 1, temp, top_p, rng, cfg.final_logit_softcapping,
            draft_dists, think_tracker, top_k, min_p, dry_tracker);
    }
}

void Inkling2Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens)
{
    @autoreleasepool {
        int T = B * L;
        impl_->forward_internal(cfg, max_batch_tokens, h_tokens, T, 0, 0, true, profile_stages, true, 0, h_slots, h_positions, L);
        memcpy(h_out_tokens, impl_->b_out_token.contents, (size_t)T * sizeof(int32_t));
    }
}

void Inkling2Model::forward_batch_verify_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, std::vector<float>& h_logits)
{
    @autoreleasepool {
        int T = B * L;
        impl_->forward_internal(cfg, max_batch_tokens, h_tokens, T, 0, 0, true, profile_stages, true, 0, h_slots, h_positions, L);
        extract_metal_verify_logits(impl_.get(), cfg, T, h_logits);
    }
}

void Inkling2Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers)
{
    @autoreleasepool {
        int T = B * L;
        if (T <= 0 || T > kSampledVerifyMaxRows) {
            std::vector<float> h_logits;
            forward_batch_verify_logits(h_tokens, h_slots, h_positions, B, L, h_logits);
            const size_t V = (size_t)cfg.unpadded_vocab_size;
            for (int b = B - 1; b >= 0; --b) {
                int tk = top_ks ? top_ks[b] : 0;
                float mp = min_ps ? min_ps[b] : 0.0f;
                const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
                const std::vector<std::vector<std::pair<double, int32_t>>>* qd = draft_dists ? draft_dists[b] : nullptr;
                const float* seq_logits = h_logits.data() + (size_t)b * (size_t)L * V;
                h_out_results[b] = speculative_verify_sequence(
                    seq_logits, L - 1, cfg.unpadded_vocab_size,
                    h_tokens + b * L + 1, temps[b], top_ps[b], *rngs[b],
                    cfg.final_logit_softcapping, qd, think_trackers ? think_trackers[b] : nullptr, tk, mp, dt);
            }
            return;
        }
        SampledVerifyExtractArgs args{};
        int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
        std::vector<SparseDryEntry> h_dry_entries;
        std::vector<uint8_t> seq_dry_ok((size_t)B, 1);
        for (int b = 0; b < B; ++b) {
            fill_verify_row_args(
                args, b * L, L - 1, h_tokens + b * L + 1,
                temps[b], top_ps[b], think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0);
            const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
            if (!pack_sparse_dry_block(dt, h_tokens + b * L + 1, L - 1, b * L, h_dry_offsets, h_dry_entries)) {
                seq_dry_ok[(size_t)b] = 0;
            }
        }
        const bool has_dry = !h_dry_entries.empty();
        if (has_dry) {
            memcpy(impl_->b_dry_entries.contents, h_dry_entries.data(), h_dry_entries.size() * sizeof(SparseDryEntry));
            memcpy(impl_->b_dry_offsets.contents, h_dry_offsets, (size_t)(T + 1) * sizeof(int32_t));
        }
        impl_->forward_internal(cfg, max_batch_tokens, h_tokens, T, 0, 0, true, profile_stages, true,
                                0, h_slots, h_positions, L, &args, has_dry);
        const auto* sums = static_cast<const SampledRowSummary*>(impl_->b_sampled_summaries.contents);
        const auto* cands = static_cast<const SampledCand*>(impl_->b_sampled_cands.contents);
        std::vector<std::mt19937> saved_rngs((size_t)B);
        for (int b = 0; b < B; ++b) saved_rngs[(size_t)b] = *rngs[b];
        std::vector<uint8_t> seq_ok((size_t)B, 0);
        bool all_ok = true;
        for (int b = B - 1; b >= 0; --b) {
            float mp = min_ps ? min_ps[b] : 0.0f;
            bool force_cpu = (mp > 0.0f) || !seq_dry_ok[(size_t)b];
            if (force_cpu) {
                all_ok = false;
                continue;
            }
            int tk = top_ks ? top_ks[b] : 0;
            const std::vector<std::vector<std::pair<double, int32_t>>>* qd = draft_dists ? draft_dists[b] : nullptr;
            if (speculative_verify_from_shards(
                    sums, cands, 1, T, b * L, L - 1,
                    cfg.unpadded_vocab_size, h_tokens + b * L + 1,
                    temps[b], top_ps[b], *rngs[b], h_out_results[b], tk, qd)) {
                seq_ok[(size_t)b] = 1;
            } else {
                all_ok = false;
            }
        }
        if (all_ok) return;
        std::vector<float> h_logits;
        extract_metal_verify_logits(impl_.get(), cfg, T, h_logits);
        const size_t V = (size_t)cfg.unpadded_vocab_size;
        for (int b = B - 1; b >= 0; --b) {
            if (seq_ok[(size_t)b]) continue;
            *rngs[b] = saved_rngs[(size_t)b];
            int tk = top_ks ? top_ks[b] : 0;
            float mp = min_ps ? min_ps[b] : 0.0f;
            const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
            const std::vector<std::vector<std::pair<double, int32_t>>>* qd = draft_dists ? draft_dists[b] : nullptr;
            const float* seq_logits = h_logits.data() + (size_t)b * (size_t)L * V;
            h_out_results[b] = speculative_verify_sequence(
                seq_logits, L - 1, cfg.unpadded_vocab_size,
                h_tokens + b * L + 1, temps[b], top_ps[b], *rngs[b],
                cfg.final_logit_softcapping, qd, think_trackers ? think_trackers[b] : nullptr, tk, mp, dt);
        }
    }
}

void Inkling2Model::rollback_conv_states(int accepted_len, int slot_id) {
    int idx = accepted_len - 1;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    size_t k_sz = (size_t)3 * kv_dim * 2;
    size_t d_sz = (size_t)3 * D * 2;
    size_t k_dst = (size_t)slot_id * k_sz;
    size_t d_dst = (size_t)slot_id * d_sz;
    size_t k_src = ((size_t)slot_id * 8 + (size_t)idx) * k_sz;
    size_t d_src = ((size_t)slot_id * 8 + (size_t)idx) * d_sz;
    for (auto& vc : impl_->caches) {
        memcpy(static_cast<uint8_t*>(vc.k_conv_state.contents) + k_dst,
               static_cast<uint8_t*>(vc.k_conv_snap.contents) + k_src, k_sz);
        memcpy(static_cast<uint8_t*>(vc.v_conv_state.contents) + k_dst,
               static_cast<uint8_t*>(vc.v_conv_snap.contents) + k_src, k_sz);
        memcpy(static_cast<uint8_t*>(vc.attn_conv_state.contents) + d_dst,
               static_cast<uint8_t*>(vc.attn_conv_snap.contents) + d_src, d_sz);
        memcpy(static_cast<uint8_t*>(vc.mlp_conv_state.contents) + d_dst,
               static_cast<uint8_t*>(vc.mlp_conv_snap.contents) + d_src, d_sz);
    }
}

void Inkling2Model::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if ((!impl_->ds_loaded && !impl_->df2_loaded) || count <= 0 || slot_id >= impl_->dspark_slots) return;
    @autoreleasepool {
        int D = cfg.hidden_size;
        uint32_t stack_stride = (uint32_t)(max_batch_tokens * D);
        if (impl_->df2_loaded) {
            impl_->store_dflash2_context_kv((size_t)aux_tok_offset * D * 2, stack_stride, count, start_pos, slot_id);
        } else {
            impl_->store_dspark_context_kv((size_t)aux_tok_offset * D * 2, stack_stride, count, start_pos, slot_id);
        }
        uint8_t* dst_aux = static_cast<uint8_t*>(impl_->b_last_aux.contents) + (size_t)slot_id * 4 * D * 2;
        const uint8_t* src_base = static_cast<const uint8_t*>(impl_->b_aux_states.contents);
        size_t last_off = (size_t)(aux_tok_offset + count - 1) * D * 2;
        for (int tap = 0; tap < 4; ++tap) {
            memcpy(dst_aux + (size_t)tap * D * 2,
                   src_base + (size_t)tap * (size_t)stack_stride * 2 + last_off,
                   (size_t)D * 2);
        }
    }
}

int Inkling2Model::max_dspark_slots() const {
    return impl_->dspark_slots;
}

void Inkling2Model::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                                 const DFlash2SelectParams*, DraftTokenDist* h_out_q) {
    @autoreleasepool {
        if (impl_->df2_loaded) {
            impl_->run_dflash2_draft(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, h_out_q);
        } else {
            impl_->run_dspark_draft(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
            if (h_out_q) {
                for (int i = 0; i < num_draft; ++i) {
                    h_out_q[i].count = 1;
                    h_out_q[i].probs[0] = 1.0f;
                    h_out_q[i].ids[0] = h_out_drafts[i];
                    h_out_q[i].pre_conf = 1.0f;
                }
            }
        }
    }
}

void Inkling2Model::draft_tokens_batch(
    const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
    const int32_t* h_slot_ids, int B, int num_draft,
    int32_t* h_out_drafts,
    const DFlash2SelectParams* h_sel_params,
    DraftTokenDist* h_out_q)
{
    for (int b = 0; b < B; ++b) {
        draft_tokens(
            h_anchor_toks[b], h_anchor_pos[b], num_draft,
            h_out_drafts + (size_t)b * num_draft, h_slot_ids[b],
            h_sel_params ? (h_sel_params + b) : nullptr,
            h_out_q ? (h_out_q + (size_t)b * num_draft) : nullptr);
    }
}

void Inkling2Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    const int saved_tail_rem = prefill_tail_remaining;
    prefill_tail_remaining = 0;
    const bool explicit_prefill = next_forward_is_prefill;
    next_forward_is_prefill = false;
    const bool allow_prune = (prefill_topk > 0 && prefill_topk < cfg.num_experts_per_tok && (T + saved_tail_rem) >= 32);
    const int exact_tail = std::max(0, prefill_exact_tail);
    const int tail_in_chunk = std::max(0, exact_tail - saved_tail_rem);
    struct PruneGuard {
        uint32_t& pk; uint32_t& pl; bool& pf; bool prev_pf;
        ~PruneGuard() { pk = 0u; pl = 0u; pf = prev_pf; }
    } prune_guard{impl_->cur_prune_k, impl_->cur_prune_limit, impl_->cold_prefill_context, impl_->cold_prefill_context};
    impl_->cold_prefill_context = explicit_prefill || ((T + saved_tail_rem) > 8);
    if (allow_prune) {
        impl_->cur_prune_k = (uint32_t)prefill_topk;
        impl_->cur_prune_limit = (uint32_t)std::max(0, T - tail_in_chunk);
    }
    @autoreleasepool {
        impl_->forward_internal(cfg, max_batch_tokens, h_tokens, T, start_pos, slot_id, true, profile_stages, false);
        h_logits.resize(cfg.unpadded_vocab_size);
        memcpy(h_logits.data(), impl_->b_logits.contents, (size_t)cfg.unpadded_vocab_size * sizeof(float));
    }
}

void Inkling2Model::reset_profile() {
    impl_->prof_attn_res_ctrl_ms = 0.0;
    impl_->prof_dense_proj_ms = 0.0;
    impl_->prof_attn_sconv_ms = 0.0;
    impl_->prof_router_ms = 0.0;
    impl_->prof_moe_nvfp4_ms = 0.0;
    impl_->prof_moe_mxfp8_ms = 0.0;
    impl_->prof_lm_head_ms = 0.0;
    impl_->prof_steps = 0;
}

void Inkling2Model::enable_imatrix_capture(bool enable) {
    impl_->capture_imatrix = enable;
    if (enable) {
        impl_->imatrix_sq.assign((size_t)cfg.num_hidden_layers * (size_t)cfg.hidden_size, 0.0);
        impl_->imatrix_w2_sq.assign((size_t)cfg.num_hidden_layers * (size_t)cfg.n_routed_experts * (size_t)cfg.intermediate_size, 0.0);
        impl_->imatrix_w2_cnt.assign((size_t)cfg.num_hidden_layers * (size_t)cfg.n_routed_experts, 0);
        impl_->imatrix_tokens = 0;
    }
}

void Inkling2Model::save_imatrix(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open imatrix output: " + path);
    double denom = (double)std::max<int64_t>(1, impl_->imatrix_tokens);
    std::vector<float> out(impl_->imatrix_sq.size());
    for (size_t idx = 0; idx < out.size(); ++idx) {
        out[idx] = (float)(impl_->imatrix_sq[idx] / denom);
    }
    f.write(reinterpret_cast<const char*>(out.data()), (std::streamsize)(out.size() * sizeof(float)));

    std::string w2_path = path + ".w2";
    std::ofstream f2(w2_path, std::ios::binary);
    if (!f2) throw std::runtime_error("Cannot open w2 imatrix output: " + w2_path);
    int E = cfg.n_routed_experts;
    int inter = cfg.intermediate_size;
    std::vector<float> out2(impl_->imatrix_w2_sq.size(), 1.0f);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        for (int e = 0; e < E; ++e) {
            int64_t cnt = impl_->imatrix_w2_cnt[(size_t)l * E + e];
            if (cnt <= 0) continue;
            size_t base = ((size_t)l * E + e) * inter;
            for (int j = 0; j < inter; ++j) {
                out2[base + j] = (float)(impl_->imatrix_w2_sq[base + j] / (double)cnt);
            }
        }
    }
    f2.write(reinterpret_cast<const char*>(out2.data()), (std::streamsize)(out2.size() * sizeof(float)));
    fprintf(stderr, "[warpgrid-metal] Saved imatrix (%zu w13 + %zu w2 floats, %lld tokens) -> %s\n",
            out.size(), out2.size(), (long long)impl_->imatrix_tokens, path.c_str());
}

void Inkling2Model::print_profile() const {
    if (impl_->prof_steps == 0) return;
    double n = (double)impl_->prof_steps;
    double tot = (impl_->prof_attn_res_ctrl_ms + impl_->prof_dense_proj_ms + impl_->prof_attn_sconv_ms +
                  impl_->prof_router_ms + impl_->prof_moe_nvfp4_ms + impl_->prof_moe_mxfp8_ms + impl_->prof_lm_head_ms) / n;
    fprintf(stderr, "\n=== METAL STAGE PROFILE (avg over %d steps, gpu_total=%.2f ms/tok) ===\n", impl_->prof_steps, tot);
    auto row = [&](const char* name, double ms) {
        fprintf(stderr, "  %-22s: %6.2f ms (%5.1f%%)\n", name, ms / n, 100.0 * (ms / n) / tot);
    };
    row("AttnRes + LoopCtrl", impl_->prof_attn_res_ctrl_ms);
    row("Dense FP8 Projs",    impl_->prof_dense_proj_ms);
    row("Attention + SConv",  impl_->prof_attn_sconv_ms);
    row("MoE Router",         impl_->prof_router_ms);
    row("MoE NVFP4 (44x)",    impl_->prof_moe_nvfp4_ms);
    row("MoE MXFP8 (4x)",     impl_->prof_moe_mxfp8_ms);
    row("LM Head + Sample",   impl_->prof_lm_head_ms);
}

bool Inkling2Model::has_vision() const {
    return impl_->vision_loaded;
}

void Inkling2Model::clear_slot_vision(int slot_id) {
    if (slot_id < 0 || slot_id >= kMaxSlotsCap) return;
    impl_->b_slot_vis_embeds[slot_id] = nil;
    impl_->b_slot_vis_pos[slot_id] = nil;
    impl_->slot_vis_count[slot_id] = 0;
}

void Inkling2Model::prepare_slot_vision(
    int slot_id,
    const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id)
{
    @autoreleasepool {
        if (slot_id < 0 || slot_id >= kMaxSlotsCap) {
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

        uint32_t text_D = (uint32_t)impl_->vis_text_hidden;
        impl_->b_slot_vis_embeds[slot_id] = impl_->alloc_shared((size_t)total_vis * text_D * 2);
        impl_->b_slot_vis_pos[slot_id] = impl_->alloc_shared((size_t)total_vis * sizeof(int32_t));
        memcpy(impl_->b_slot_vis_pos[slot_id].contents, pos_list.data(), (size_t)total_vis * sizeof(int32_t));

        uint32_t D = (uint32_t)impl_->vis_hidden;
        uint32_t I = (uint32_t)impl_->vis_inter;
        uint32_t P = (uint32_t)(impl_->vis_patch * impl_->vis_patch * 3);
        uint32_t H = (uint32_t)impl_->vis_heads;
        uint32_t HD = (uint32_t)impl_->vis_head_dim;
        uint32_t PH = (uint32_t)impl_->vis_proj_hidden;
        uint32_t offset = 0;

        for (const auto& img : images) {
            uint32_t m_gh = (uint32_t)img.grid_h;
            uint32_t m_gw = (uint32_t)img.grid_w;
            uint32_t gh = m_gh * 2u;
            uint32_t gw = m_gw * 2u;
            uint32_t N = gh * gw;
            uint32_t S = 1u + N;
            uint32_t M = m_gh * m_gw;

            id<MTLBuffer> b_patches = impl_->alloc_shared((size_t)N * P * 2);
            uint16_t* p_dst = static_cast<uint16_t*>(b_patches.contents);
            for (size_t k = 0; k < (size_t)N * P; ++k) {
                p_dst[k] = f32_to_bf16_bits(img.patches_f32[k]);
            }

            id<MTLBuffer> b_patch_proj = impl_->alloc_shared((size_t)N * D * 2);
            id<MTLBuffer> b_x = impl_->alloc_shared((size_t)S * D * 2);
            id<MTLBuffer> b_norm = impl_->alloc_shared((size_t)S * D * 2);
            id<MTLBuffer> b_q = impl_->alloc_shared((size_t)S * D * 2);
            id<MTLBuffer> b_k = impl_->alloc_shared((size_t)S * D * 2);
            id<MTLBuffer> b_v = impl_->alloc_shared((size_t)S * D * 2);
            id<MTLBuffer> b_attn = impl_->alloc_shared((size_t)S * D * 2);
            id<MTLBuffer> b_proj = impl_->alloc_shared((size_t)S * D * 2);
            id<MTLBuffer> b_mlp = impl_->alloc_shared((size_t)S * I * 2);
            id<MTLBuffer> b_merged = impl_->alloc_shared((size_t)M * 4u * D * 2);
            id<MTLBuffer> b_proj_h = impl_->alloc_shared((size_t)M * PH * 2);

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            impl_->encode_linear_bf16(enc, b_patches, 0, impl_->vis_patch_emb_w, 0,
                                      b_patch_proj, 0, nil, 0, N, D, P, false);

            VisionEmbedPosParams ep{gh, gw, (uint32_t)impl_->vis_posemb_grid, D};
            [enc setComputePipelineState:impl_->pso_vision_embed_pos];
            [enc setBuffer:b_patch_proj offset:0 atIndex:0];
            [enc setBuffer:impl_->vis_pos_emb offset:0 atIndex:1];
            [enc setBuffer:impl_->vis_cls_emb offset:0 atIndex:2];
            [enc setBuffer:impl_->vis_cls_pos_emb offset:0 atIndex:3];
            [enc setBuffer:b_x offset:0 atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            VisionLnParams lnp{S, D, impl_->vis_ln_eps};
            [enc setComputePipelineState:impl_->pso_vision_layernorm];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:impl_->vis_ln_pre_w offset:0 atIndex:1];
            [enc setBuffer:impl_->vis_ln_pre_b offset:0 atIndex:2];
            [enc setBuffer:b_x offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            VisionRopeParams rp{S, H, HD, gw, impl_->vis_rope_theta};
            VisionBiasParams bp_d{S, D, 1u};
            VisionBiasParams bp_i{S, I, 1u};
            VisionAttnParams ap{S, H, HD};

            for (int l = 0; l < impl_->vis_layers; ++l) {
                const auto& lw = impl_->vis_layer_weights[static_cast<size_t>(l)];

                [enc setComputePipelineState:impl_->pso_vision_layernorm];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:lw.ln1_w offset:0 atIndex:1];
                [enc setBuffer:lw.ln1_b offset:0 atIndex:2];
                [enc setBuffer:b_norm offset:0 atIndex:3];
                [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl_->encode_linear_bf16(enc, b_norm, 0, lw.q_w, 0, b_q, 0, nil, 0, S, D, D, false);
                impl_->encode_linear_bf16(enc, b_norm, 0, lw.k_w, 0, b_k, 0, nil, 0, S, D, D, false);
                impl_->encode_linear_bf16(enc, b_norm, 0, lw.v_w, 0, b_v, 0, nil, 0, S, D, D, false);

                [enc setComputePipelineState:impl_->pso_vision_add_bias_rope];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:lw.q_b offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(H * (HD / 2u), S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:impl_->pso_vision_add_bias_rope];
                [enc setBuffer:b_k offset:0 atIndex:0];
                [enc setBuffer:lw.k_b offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(H * (HD / 2u), S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:impl_->pso_vision_add_bias];
                [enc setBuffer:b_v offset:0 atIndex:0];
                [enc setBuffer:lw.v_b offset:0 atIndex:1];
                [enc setBytes:&bp_d length:sizeof(bp_d) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(D, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:impl_->pso_vision_bidir_attn];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2];
                [enc setBuffer:b_attn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                impl_->encode_linear_bf16(enc, b_attn, 0, lw.o_w, 0, b_proj, 0, nil, 0, S, D, D, false);

                [enc setComputePipelineState:impl_->pso_vision_bias_ls_residual];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:b_proj offset:0 atIndex:1];
                [enc setBuffer:lw.o_b offset:0 atIndex:2];
                [enc setBuffer:lw.ls1_g offset:0 atIndex:3];
                [enc setBytes:&bp_d length:sizeof(bp_d) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:impl_->pso_vision_layernorm];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:lw.ln2_w offset:0 atIndex:1];
                [enc setBuffer:lw.ln2_b offset:0 atIndex:2];
                [enc setBuffer:b_norm offset:0 atIndex:3];
                [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl_->encode_linear_bf16(enc, b_norm, 0, lw.fc1_w, 0, b_mlp, 0, nil, 0, S, I, D, false);

                [enc setComputePipelineState:impl_->pso_vision_bias_gelu];
                [enc setBuffer:b_mlp offset:0 atIndex:0];
                [enc setBuffer:lw.fc1_b offset:0 atIndex:1];
                [enc setBytes:&bp_i length:sizeof(bp_i) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(I, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl_->encode_linear_bf16(enc, b_mlp, 0, lw.fc2_w, 0, b_proj, 0, nil, 0, S, D, I, false);

                [enc setComputePipelineState:impl_->pso_vision_bias_ls_residual];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:b_proj offset:0 atIndex:1];
                [enc setBuffer:lw.fc2_b offset:0 atIndex:2];
                [enc setBuffer:lw.ls2_g offset:0 atIndex:3];
                [enc setBytes:&bp_d length:sizeof(bp_d) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            VisionMergeParams mp{m_gh, m_gw, D};
            [enc setComputePipelineState:impl_->pso_vision_spatial_merge];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_merged offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(4u * D, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear_bf16(enc, b_merged, 0, impl_->vis_proj_in_w, 0, b_proj_h, 0, nil, 0, M, PH, 4u * D, false);

            VisionBiasParams bp_ph{M, PH, 0u};
            [enc setComputePipelineState:impl_->pso_vision_bias_gelu];
            [enc setBuffer:b_proj_h offset:0 atIndex:0];
            [enc setBuffer:impl_->b_dummy offset:0 atIndex:1];
            [enc setBytes:&bp_ph length:sizeof(bp_ph) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(PH, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear_bf16(enc, b_proj_h, 0, impl_->vis_proj_out_w, 0,
                                      impl_->b_slot_vis_embeds[slot_id], (size_t)offset * text_D * 2,
                                      nil, 0, M, text_D, PH, false);

            [enc endEncoding];
            impl_->commit_and_wait(cb);
            offset += M;
        }
        impl_->slot_vis_count[slot_id] = total_vis;
    }
}

void Inkling2Model::fill_runtime_profile(RuntimeProfile& p) const {
    if (impl_->device) {
        p.gpu_name = [impl_->device.name UTF8String];
        p.vram_total_mib = static_cast<double>(impl_->device.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0);
    }
    p.unified_memory = true;
    p.low_mem = impl_->gpu_low_mem;
    p.hybrid_moe = impl_->cold_pool_slots > 0;
    p.kv_format = kv_int4 ? "INT4+BMS" : "FP8";
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache.enabled();
    p.ssd_cache_dirs = ssd_cache.enabled() ? static_cast<int>(ssd_cache.dirs().size()) : 0;
}

}
