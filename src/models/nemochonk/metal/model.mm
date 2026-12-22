#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "models/nemochonk/metal/model.hpp"
#include "models/nemochonk/mtp_shortlist.hpp"
#include "exl3_format.hpp"
#include "exl3_math.hpp"
#include "prefix_cache.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ink {

namespace {

static constexpr size_t kNcIndexerRowBytes = 132u;
static constexpr size_t kNcKvRowBytes = 528u;

struct NcEmbedBroadcastParams { uint32_t T; uint32_t D; uint32_t R; };
struct NcWideReadParams { uint32_t T; uint32_t D; uint32_t R; float eps; };
struct NcWideRead2Params { uint32_t T; uint32_t D; uint32_t R; float eps; };
struct NcWideWriteParams { uint32_t T; uint32_t D; uint32_t R; uint32_t has_extra; float max_forget; };
struct NcLinearParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; uint32_t use_f32_scale; float clamp_relu2_scale; };
struct NcGdpQkvgConvParams { uint32_t T; uint32_t q_dim; uint32_t k_dim; uint32_t v_dim; uint32_t g_dim; uint32_t K; uint32_t save_ckpts; uint32_t is_batch; uint32_t slot_stride; };
struct NcSplitQkvParams { uint32_t T; uint32_t q_dim; uint32_t k_dim; uint32_t v_dim; };
struct NcGdpRecParams { uint32_t T; uint32_t n_heads; uint32_t d_k; uint32_t d_v; uint32_t num_h; uint32_t has_lb; float lb; uint32_t save_ckpts; uint32_t is_batch; uint32_t slot_stride; };
struct NcGdpGatedNormParams { uint32_t T; uint32_t n_heads; uint32_t d_v; float eps; };
struct NcRmsNormParams { uint32_t T; uint32_t D; float eps; };
struct NcLayerNormParams { uint32_t T; uint32_t D; float eps; };
struct NcIdxQParams { uint32_t T; uint32_t n_heads; uint32_t head_dim; float w_scale; float amax_floor; };
struct NcIdxKParams { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t head_dim; uint32_t slot_stride; float eps; float amax_floor; };
struct NcIdxScoreParams { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t n_heads; uint32_t head_dim; uint32_t topk; uint32_t max_seq; uint32_t slot_stride; };
struct NcIdxTopkParams { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t topk; uint32_t max_seq; };
struct NcKvWriteParams { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t head_dim; uint32_t slot_stride; float amax_floor; };
struct NcSparseMqaParams { uint32_t T; uint32_t n_heads; uint32_t head_dim; uint32_t topk; uint32_t is_batch; uint32_t slot_stride; float scale; };
struct NcSparseMqaSplitParams { uint32_t T; uint32_t n_heads; uint32_t head_dim; uint32_t topk; uint32_t is_batch; uint32_t slot_stride; float scale; uint32_t num_splits; };
struct NcRouterParams { uint32_t T; uint32_t E; uint32_t K; float routed_scale; uint32_t has_bias; uint32_t bias_on_logits; };
struct NcMoeW1Params { uint32_t T; uint32_t K; uint32_t I; uint32_t D_lat; float clamp_scale; };
struct NcMoeW2Params { uint32_t T; uint32_t K; uint32_t D_lat; uint32_t I; };
struct NcMoeGroupSortParams { uint32_t T; uint32_t K; uint32_t E; };
struct NcMoeGroupedW1Params { uint32_t T; uint32_t K; uint32_t E; uint32_t I; uint32_t D_lat; float clamp_scale; };
struct NcMoeGroupedW2Params { uint32_t T; uint32_t K; uint32_t E; uint32_t D_lat; uint32_t I; };
struct NcArgmaxParams { uint32_t T; uint32_t V; };
struct NcEmbedRowsParams { uint32_t T; uint32_t D; };
struct NcConcatParams { uint32_t T; uint32_t D; };
struct NcResAddParams { uint32_t n_elems; uint32_t has_b; };
struct NcDf2EmbedParams { uint32_t T; uint32_t D; uint32_t vocab_size; };
struct NcDf2ConcatParams { uint32_t T; uint32_t D; uint32_t stack_stride; uint32_t n_taps; };
struct NcDf2QkRopeParams { uint32_t start_pos; uint32_t T; uint32_t n_heads; uint32_t head_dim; float rope_theta; float eps; uint32_t use_rope; };
struct NcDf2RingKvParams { uint32_t T; uint32_t start_pos; uint32_t cap; uint32_t kv_dim; };
struct NcDf2ConvParams { uint32_t T; uint32_t D; uint32_t group_size; uint32_t kernel_size; uint32_t half_idx; };
struct NcDf2BlockAttnParams { uint32_t anchor_pos; uint32_t B; uint32_t cap; uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; };
struct NcDf2BlockAttnSplitParams { uint32_t anchor_pos; uint32_t B; uint32_t cap; uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; uint32_t num_splits; };
struct NcDf2TopKParams { uint32_t M; uint32_t V; uint32_t K; uint32_t num_splits; };
struct NcDf2SelectPathParams {
    int32_t anchor_tok;
    uint32_t nd;
    uint32_t rank;
    uint32_t cand_k;
    uint32_t has_selector;
    uint32_t write_q;
    float inv_temp;
    float top_p;
    int32_t top_k;
    float min_p;
    float softcap;
    float u[16];
};
struct NcPackQkvgParams { uint32_t T; uint32_t q_dim; uint32_t k_dim; uint32_t v_dim; uint32_t g_dim; };
struct NcGdpQkvgConvRaggedParams {
    uint32_t B;
    uint32_t q_dim;
    uint32_t k_dim;
    uint32_t v_dim;
    uint32_t g_dim;
    uint32_t K;
    uint32_t save_ckpts;
    uint32_t slot_stride;
    uint32_t ckpt_slot_stride;
    uint32_t ckpt_width;
};
struct NcGdpRecRaggedParams {
    uint32_t B;
    uint32_t n_heads;
    uint32_t d_k;
    uint32_t d_v;
    uint32_t num_h;
    uint32_t has_lb;
    float lb;
    uint32_t save_ckpts;
    uint32_t slot_stride;
    uint32_t ckpt_slot_stride;
    uint32_t ckpt_width;
};
struct NcMtpTapRingPushParams { uint32_t B; uint32_t D; uint32_t has_3tap; uint32_t ring_cap; };
struct NcMtpTapRingExtractParams { uint32_t N; uint32_t D; uint32_t ring_start; uint32_t has_3tap; };
struct NcMtpAcceptParams { uint32_t T; uint32_t next_B; uint32_t D; };
struct NcGdpRollbackParams { uint32_t T; uint32_t conv_elems; uint32_t ssm_elems; };
struct Exl3HadamardParams { uint32_t M; uint32_t K; };
struct Exl3HadamardPostBf16Params { uint32_t M; uint32_t K; float clamp_scale; };
struct Exl3GemvParams { uint32_t M; uint32_t N; uint32_t K; };
struct Exl3LinearBf16Params { uint32_t M; uint32_t N; uint32_t K; float clamp_scale; };
struct Exl3MoeParams {
    uint32_t T;
    uint32_t top_k;
    uint32_t N;
    uint32_t K;
    uint32_t e_start;
    uint32_t e_count;
    uint32_t stride_words;
    float clamp_val;
};

struct Exl3SplitKParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t split_k;
    float clamp_scale;
};

struct Exl3MoeSplitKParams {
    uint32_t T;
    uint32_t top_k;
    uint32_t N;
    uint32_t K;
    uint32_t e_start;
    uint32_t e_count;
    uint32_t stride_words;
    uint32_t split_k;
    float clamp_val;
};

struct Exl3MoeGroupedParams {
    uint32_t T;
    uint32_t top_k;
    uint32_t E;
    uint32_t N;
    uint32_t K;
    uint32_t stride_words;
    float clamp_val;
};

struct Exl3PsoSet {
    id<MTLComputePipelineState> gemv = nil;
    id<MTLComputePipelineState> gemv_bf16 = nil;
    id<MTLComputePipelineState> gemv_splitk_m1 = nil;
    id<MTLComputePipelineState> gemv_splitk = nil;
    id<MTLComputePipelineState> gemm = nil;
    id<MTLComputePipelineState> moe_w1 = nil;
    id<MTLComputePipelineState> moe_w2 = nil;
    id<MTLComputePipelineState> moe_w2_splitk = nil;
    id<MTLComputePipelineState> moe_w1_grp_sm = nil;
    id<MTLComputePipelineState> moe_w2_grp_sm = nil;
    id<MTLComputePipelineState> moe_w1_grp = nil;
    id<MTLComputePipelineState> moe_w2_grp = nil;
};

inline std::string find_block_tensor(
    const SafetensorsFile& st,
    int mixer_sublayer,
    int ffn_sublayer,
    const std::string& suffix) {
    std::string k1 = "layers." + std::to_string(mixer_sublayer) + "." + suffix;
    if (st.has(k1)) return k1;
    if (ffn_sublayer >= 0) {
        std::string k2 = "layers." + std::to_string(ffn_sublayer) + "." + suffix;
        if (st.has(k2)) return k2;
    }
    return "";
}

inline std::string require_block_tensor(
    const SafetensorsFile& st,
    int mixer_sublayer,
    int ffn_sublayer,
    const std::string& suffix) {
    std::string k = find_block_tensor(st, mixer_sublayer, ffn_sublayer, suffix);
    if (k.empty()) {
        throw std::runtime_error("NemoChonk missing tensor: layers.{" + std::to_string(mixer_sublayer) + "," +
                                 std::to_string(ffn_sublayer) + "}." + suffix);
    }
    return k;
}

inline float bf16_bits_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void nc_pread_exact(int fd, void* dst, size_t nbytes, int64_t offset) {
    uint8_t* out = reinterpret_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < nbytes) {
        size_t chunk = std::min<size_t>(nbytes - got, size_t(128u) << 20);
        ssize_t r = ::pread(fd, out + got, chunk, static_cast<off_t>(offset + static_cast<int64_t>(got)));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) throw std::runtime_error("NemoChonk Metal Cold-MoE pread failed");
        got += static_cast<size_t>(r);
    }
}

inline void st_read_nocache(const SafetensorsFile& st, const std::string& name, void* dst, size_t nbytes) {
    auto rs = st.resolve(name);
    if (rs.nbytes != nbytes) {
        throw std::runtime_error("Tensor size mismatch for " + name + ": expected " + std::to_string(nbytes) + ", got " + std::to_string(rs.nbytes));
    }
    nc_pread_exact(rs.fd_nocache, dst, nbytes, rs.file_offset);
}

struct MetalLinearWeight {
    id<MTLBuffer> bf16 = nil;
    id<MTLBuffer> fp8 = nil;
    id<MTLBuffer> scale_f32 = nil;
    id<MTLBuffer> scale_u8 = nil;
    id<MTLBuffer> nvfp4 = nil;
    id<MTLBuffer> nvfp4_scale = nil;
    id<MTLBuffer> exl3_trellis = nil;
    id<MTLBuffer> exl3_suh = nil;
    id<MTLBuffer> exl3_svh = nil;
    uint32_t exl3_bits_x2 = 0;
    int rows = 0;
    int cols = 0;
    bool is_mxfp8() const { return fp8 != nil && (scale_f32 != nil || scale_u8 != nil); }
    bool is_nvfp4() const { return nvfp4 != nil && nvfp4_scale != nil; }
    bool is_exl3() const { return exl3_trellis != nil && exl3_bits_x2 > 0u; }
};

struct ColdSliceLoc {
    size_t shard_idx = 0;
    int64_t file_offset = 0;
    size_t nbytes = 0;
};

struct ColdExpertLoc {
    ColdSliceLoc w1;
    ColdSliceLoc w1s;
    ColdSliceLoc w2;
    ColdSliceLoc w2s;
    ColdSliceLoc w1_suh;
    ColdSliceLoc w1_svh;
    ColdSliceLoc w2_suh;
    ColdSliceLoc w2_svh;
    uint8_t w1_bits_x2 = 0u;
    uint8_t w2_bits_x2 = 0u;
    uint32_t inter_dim = 0u;
};

struct MetalColdCache {
    std::vector<int32_t> slot_expert;
    std::vector<uint64_t> slot_stamp;
    std::vector<ColdExpertLoc> cold_locs;
    uint64_t tick = 0;
};

struct MetalBlockWeights {
    NemoChonkBlockSpec spec;

    id<MTLBuffer> attn_read_logit = nil;
    id<MTLBuffer> attn_write_logit = nil;
    id<MTLBuffer> attn_ret_logit = nil;
    id<MTLBuffer> attn_norm = nil;

    MetalLinearWeight qkvg;
    MetalLinearWeight db;
    MetalLinearWeight qkv;
    MetalLinearWeight wq;
    MetalLinearWeight wk;
    MetalLinearWeight wv;
    MetalLinearWeight wo_gate;
    MetalLinearWeight wo;
    id<MTLBuffer> qkv_conv1d = nil;
    id<MTLBuffer> A_log = nil;
    id<MTLBuffer> dt_bias = nil;
    id<MTLBuffer> o_norm = nil;

    id<MTLBuffer> idx_q_norm_w = nil;
    id<MTLBuffer> idx_q_norm_b = nil;
    MetalLinearWeight idx_wq_b;
    MetalLinearWeight idx_wk;
    MetalLinearWeight idx_weights_proj;
    id<MTLBuffer> idx_k_norm_w = nil;
    id<MTLBuffer> idx_k_norm_b = nil;

    id<MTLBuffer> ffn_read_logit = nil;
    id<MTLBuffer> ffn_write_logit = nil;
    id<MTLBuffer> ffn_ret_logit = nil;
    id<MTLBuffer> ffn_norm = nil;

    MetalLinearWeight dense_w1;
    MetalLinearWeight dense_w2;

    id<MTLBuffer> sc_read_logit = nil;
    id<MTLBuffer> sc_norm = nil;
    id<MTLBuffer> gate_w = nil;
    id<MTLBuffer> router_biases = nil;
    MetalLinearWeight down_proj;
    id<MTLBuffer> routed_norm = nil;
    MetalLinearWeight up_proj;
    MetalLinearWeight shared_w1;
    MetalLinearWeight shared_w2;
    id<MTLBuffer> exp_w1 = nil;
    id<MTLBuffer> exp_w1_scale = nil;
    id<MTLBuffer> exp_w2 = nil;
    id<MTLBuffer> exp_w2_scale = nil;
    id<MTLBuffer> exp_w1_trellis = nil;
    id<MTLBuffer> exp_w1_suh = nil;
    id<MTLBuffer> exp_w1_svh = nil;
    uint32_t exp_w1_bits_x2 = 0;
    uint32_t exp_w1_stride_words = 0;
    id<MTLBuffer> exp_w2_trellis = nil;
    id<MTLBuffer> exp_w2_suh = nil;
    id<MTLBuffer> exp_w2_svh = nil;
    uint32_t exp_w2_bits_x2 = 0;
    uint32_t exp_w2_stride_words = 0;
    id<MTLBuffer> exp_w1_bits_buf = nil;
    id<MTLBuffer> exp_w1_off_buf = nil;
    id<MTLBuffer> exp_w2_bits_buf = nil;
    id<MTLBuffer> exp_w2_off_buf = nil;
    id<MTLBuffer> exp_inter_buf = nil;
    id<MTLBuffer> exp_inter_off_buf = nil;
    uint32_t exp_max_inter = 0;
    bool exp_w1_mixed = false;
    bool exp_w2_mixed = false;
    bool exp_var_inter = false;
    bool has_exl3_experts() const { return exp_w1_trellis != nil && (exp_w1_bits_x2 > 0u || exp_w1_mixed || exp_var_inter); }
    NemoChonkColdMoePlan cold_plan;
    MetalColdCache cold_cache;
};

struct NcQ4LinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

struct NcEagle3TapParams {
    uint32_t T;
    uint32_t D;
    uint32_t tap_slot;
    float eps;
};

struct NcEagle3HcatParams {
    uint32_t T;
    uint32_t D;
    float eps;
};

struct NcMapIdsParams {
    uint32_t count;
};

struct MetalMtpDraftHead {
    int rows = 0;
    int cols = 0;
    bool is_identity = true;
    id<MTLBuffer> row_to_vocab = nil;
    id<MTLBuffer> q4_w = nil;
    id<MTLBuffer> q4_sc = nil;
    MetalLinearWeight exl3_hot;
};

struct MetalMtpWeights {
    bool loaded = false;
    bool has_3tap = false;
    int num_experts = 0;
    id<MTLBuffer> norm_e = nil;
    id<MTLBuffer> norm_h = nil;
    id<MTLBuffer> norm_out = nil;
    MetalLinearWeight mtp_linear;
    MetalLinearWeight fc_3tap;
    MetalBlockWeights layer;
    MetalMtpDraftHead draft_head;
};

struct MetalSlotFlags {
    bool verify_pending = false;
    bool last_draft_skipped_mtp = false;
    bool mtp_context_valid = true;
    MtpTapRingState mtp_ring;
    bool chain_draft_valid = false;
    int32_t chain_draft_anchor = 0;
    int32_t chain_draft_pos = -1;
    int chain_draft_k = 0;
    int32_t chain_drafts[16] = {};
};

struct MetalDf2Layer {
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_ln = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;
    id<MTLBuffer> attn_conv_base = nil;
    MetalLinearWeight attn_conv_proj;
    id<MTLBuffer> mlp_conv_base = nil;
    MetalLinearWeight mlp_conv_proj;
    MetalLinearWeight q_proj;
    MetalLinearWeight k_proj;
    MetalLinearWeight v_proj;
    MetalLinearWeight o_proj;
    MetalLinearWeight gate_proj;
    MetalLinearWeight up_proj;
    MetalLinearWeight down_proj;
};

}

struct NemoChonkModel::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    id<MTLComputePipelineState> p_embed_broadcast = nil;
    id<MTLComputePipelineState> p_wide_read = nil;
    id<MTLComputePipelineState> p_wide_read_raw = nil;
    id<MTLComputePipelineState> p_wide_read2 = nil;
    id<MTLComputePipelineState> p_wide_write = nil;
    id<MTLComputePipelineState> p_bf16_small_t = nil;
    id<MTLComputePipelineState> p_bf16_gemm = nil;
    id<MTLComputePipelineState> p_fp8_small_t = nil;
    id<MTLComputePipelineState> p_fp8_gemm = nil;
    id<MTLComputePipelineState> p_gdp_qkvg_conv = nil;
    id<MTLComputePipelineState> p_gdp_qkvg_conv_ragged = nil;
    id<MTLComputePipelineState> p_split_qkv = nil;
    id<MTLComputePipelineState> p_gdp_rec = nil;
    id<MTLComputePipelineState> p_gdp_rec_ragged = nil;
    id<MTLComputePipelineState> p_gdp_gnorm = nil;
    id<MTLComputePipelineState> p_rmsnorm = nil;
    id<MTLComputePipelineState> p_layernorm = nil;
    id<MTLComputePipelineState> p_idx_q = nil;
    id<MTLComputePipelineState> p_idx_k = nil;
    id<MTLComputePipelineState> p_idx_score = nil;
    id<MTLComputePipelineState> p_idx_topk = nil;
    id<MTLComputePipelineState> p_kv_write = nil;
    id<MTLComputePipelineState> p_sparse_mqa = nil;
    id<MTLComputePipelineState> p_router = nil;
    id<MTLComputePipelineState> p_moe_w1 = nil;
    id<MTLComputePipelineState> p_moe_w2 = nil;
    id<MTLComputePipelineState> p_moe_sort = nil;
    id<MTLComputePipelineState> p_moe_w1_grp = nil;
    id<MTLComputePipelineState> p_moe_w2_grp = nil;
    id<MTLComputePipelineState> p_moe_w1_grp_sm = nil;
    id<MTLComputePipelineState> p_moe_w2_grp_sm = nil;
    id<MTLComputePipelineState> p_moe_reduce = nil;
    id<MTLComputePipelineState> p_argmax = nil;
    id<MTLComputePipelineState> p_embed_rows = nil;
    id<MTLComputePipelineState> p_concat_2d = nil;
    id<MTLComputePipelineState> p_res_add = nil;
    id<MTLComputePipelineState> p_df2_embed = nil;
    id<MTLComputePipelineState> p_df2_concat = nil;
    id<MTLComputePipelineState> p_df2_add_rmsnorm = nil;
    id<MTLComputePipelineState> p_df2_qk_rope = nil;
    id<MTLComputePipelineState> p_df2_store_kv = nil;
    id<MTLComputePipelineState> p_df2_conv = nil;
    id<MTLComputePipelineState> p_df2_attn = nil;
    id<MTLComputePipelineState> p_df2_attn_sk = nil;
    id<MTLComputePipelineState> p_df2_attn_red = nil;
    id<MTLComputePipelineState> p_sparse_mqa_sk = nil;
    id<MTLComputePipelineState> p_sparse_mqa_red = nil;
    id<MTLComputePipelineState> p_df2_swiglu = nil;
    id<MTLComputePipelineState> p_df2_topk_split = nil;
    id<MTLComputePipelineState> p_df2_topk_merge = nil;
    id<MTLComputePipelineState> p_df2_select_path = nil;
    id<MTLComputePipelineState> p_pack_qkvg = nil;
    id<MTLComputePipelineState> p_nvfp4_linear = nil;
    id<MTLComputePipelineState> p_q4_linear = nil;
    id<MTLComputePipelineState> p_e3_pack_tap = nil;
    id<MTLComputePipelineState> p_e3_build_hcat = nil;
    id<MTLComputePipelineState> p_mtp_ring_push = nil;
    id<MTLComputePipelineState> p_mtp_ring_extract = nil;
    id<MTLComputePipelineState> p_map_ids = nil;
    id<MTLComputePipelineState> p_mtp_accept = nil;
    id<MTLComputePipelineState> p_gdp_rollback = nil;
    id<MTLComputePipelineState> p_exl3_pre_bf16 = nil;
    id<MTLComputePipelineState> p_exl3_post_f32 = nil;
    id<MTLComputePipelineState> p_exl3_post_bf16 = nil;
    id<MTLComputePipelineState> p_exl3_post_sk_f32 = nil;
    id<MTLComputePipelineState> p_exl3_post_sk_bf16 = nil;
    id<MTLComputePipelineState> p_exl3_moe_pre_bf16 = nil;
    id<MTLComputePipelineState> p_exl3_moe_w1_mixed = nil;
    id<MTLComputePipelineState> p_exl3_moe_w2_mixed = nil;
    id<MTLComputePipelineState> p_exl3_moe_w2_sk_mixed = nil;
    id<MTLComputePipelineState> p_exl3_moe_w2_post_red = nil;
    id<MTLComputePipelineState> p_exl3_moe_w1_grp_sm_mixed = nil;
    id<MTLComputePipelineState> p_exl3_moe_w2_grp_sm_mixed = nil;
    id<MTLComputePipelineState> p_exl3_moe_w1_grp_mixed = nil;
    id<MTLComputePipelineState> p_exl3_moe_w2_grp_mixed = nil;
    id<MTLComputePipelineState> p_exl3_moe_slot_pre = nil;
    id<MTLComputePipelineState> p_exl3_moe_slot_pre_var = nil;
    id<MTLComputePipelineState> p_exl3_moe_w1_var = nil;
    id<MTLComputePipelineState> p_exl3_moe_w2_var = nil;
    id<MTLComputePipelineState> p_exl3_moe_w2_sk_var = nil;
    id<MTLComputePipelineState> p_exl3_moe_w1_grp_sm_var = nil;
    id<MTLComputePipelineState> p_exl3_moe_w2_grp_sm_var = nil;
    id<MTLComputePipelineState> p_exl3_moe_w1_grp_var = nil;
    id<MTLComputePipelineState> p_exl3_moe_w2_grp_var = nil;
    id<MTLComputePipelineState> p_exl3_moe_down_bf16 = nil;
    std::unordered_map<uint32_t, Exl3PsoSet> exl3_psos;
    bool has_exl3_weights = false;
    id<MTLBuffer> b_exl3_xh = nil;
    id<MTLBuffer> b_exl3_yh = nil;
    id<MTLBuffer> b_exl3_moe_inter = nil;

    id<MTLBuffer> dummy_buf = nil;
    id<MTLBuffer> tok_embeddings = nil;
    id<MTLBuffer> final_read_logit = nil;
    id<MTLBuffer> final_norm = nil;
    MetalLinearWeight lm_head;
    std::vector<MetalBlockWeights> blocks;
    MetalMtpWeights mtp;

    std::vector<id<MTLBuffer>> gdp_qkv_conv;
    std::vector<id<MTLBuffer>> gdp_ssm;
    std::vector<id<MTLBuffer>> ckpt_qkv_conv;
    std::vector<id<MTLBuffer>> ckpt_ssm;
    std::vector<id<MTLBuffer>> dsa_idx_k_cache;
    std::vector<id<MTLBuffer>> dsa_kv_cache;
    id<MTLBuffer> mtp_idx_k_cache = nil;
    id<MTLBuffer> mtp_kv_cache = nil;
    id<MTLBuffer> mtp_last_hidden = nil;
    id<MTLBuffer> mtp_tap_ring = nil;
    id<MTLBuffer> d_mtp_ring_widx = nil;
    id<MTLBuffer> d_ragged_slots = nil;
    id<MTLBuffer> d_ragged_offsets = nil;
    id<MTLBuffer> d_ragged_lens = nil;

    struct MetalBoundarySnapshot {
        int pos = 0;
        bool df2_valid = false;
        bool mtp_valid = false;
        std::vector<id<MTLBuffer>> gdp_qkv_conv;
        std::vector<id<MTLBuffer>> gdp_ssm;
        id<MTLBuffer> mtp_last_hidden = nil;
    };

    std::vector<id<MTLBuffer>> kv_pool_dsa_idx_k;
    std::vector<id<MTLBuffer>> kv_pool_dsa_kv;
    id<MTLBuffer> kv_pool_mtp_idx_k = nil;
    id<MTLBuffer> kv_pool_mtp_kv = nil;
    std::vector<id<MTLBuffer>> kv_pool_df2_k;
    std::vector<id<MTLBuffer>> kv_pool_df2_v;
    std::vector<MetalBoundarySnapshot> snapshots;
    std::vector<std::vector<int32_t>> slot_block_table;
    std::vector<int> slot_prefilled_pos;
    std::vector<int> slot_saved_blocks;

    std::vector<MetalSlotFlags> slot_flags;
    std::vector<NgramSuffixDrafter> ngram_drafters;

    id<MTLBuffer> d_tok_ids = nil;
    id<MTLBuffer> d_batch_slots = nil;
    id<MTLBuffer> d_batch_pos = nil;
    id<MTLBuffer> d_argmax = nil;
    id<MTLBuffer> d_streams = nil;
    id<MTLBuffer> d_norm = nil;
    id<MTLBuffer> d_sc_norm = nil;
    id<MTLBuffer> d_mixer_out = nil;
    id<MTLBuffer> d_ffn_out = nil;
    id<MTLBuffer> d_shared_out = nil;
    id<MTLBuffer> d_qkvg = nil;
    id<MTLBuffer> d_db = nil;
    id<MTLBuffer> d_q = nil;
    id<MTLBuffer> d_k = nil;
    id<MTLBuffer> d_v = nil;
    id<MTLBuffer> d_q_conv = nil;
    id<MTLBuffer> d_k_conv = nil;
    id<MTLBuffer> d_v_conv = nil;
    id<MTLBuffer> d_gate = nil;
    id<MTLBuffer> d_decay = nil;
    id<MTLBuffer> d_beta = nil;
    id<MTLBuffer> d_attn_out = nil;
    id<MTLBuffer> d_mqa_part_o = nil;
    id<MTLBuffer> d_mqa_part_ml = nil;
    id<MTLBuffer> d_attn_normed = nil;
    id<MTLBuffer> d_idx_qin = nil;
    id<MTLBuffer> d_idx_q = nil;
    id<MTLBuffer> d_idx_k = nil;
    id<MTLBuffer> d_idx_w = nil;
    id<MTLBuffer> d_idx_q_fp8 = nil;
    id<MTLBuffer> d_idx_w_scaled = nil;
    id<MTLBuffer> d_idx_scores = nil;
    id<MTLBuffer> d_topk_indices = nil;
    id<MTLBuffer> d_dense_inter = nil;
    id<MTLBuffer> d_router_logits = nil;
    id<MTLBuffer> d_moe_ids = nil;
    id<MTLBuffer> d_moe_slot_ids = nil;
    id<MTLBuffer> d_moe_wts = nil;
    id<MTLBuffer> d_h_lat = nil;
    id<MTLBuffer> d_moe_inter = nil;
    id<MTLBuffer> d_moe_pair_out = nil;
    id<MTLBuffer> d_moe_exp_offsets = nil;
    id<MTLBuffer> d_moe_sorted_pairs = nil;
    id<MTLBuffer> d_moe_active_exps = nil;
    id<MTLBuffer> d_moe_active_count = nil;
    id<MTLBuffer> d_y_lat = nil;
    id<MTLBuffer> d_y_lat_normed = nil;
    id<MTLBuffer> d_logits = nil;
    id<MTLBuffer> d_verify_h = nil;
    id<MTLBuffer> d_mtp_e = nil;
    id<MTLBuffer> d_mtp_h = nil;
    id<MTLBuffer> d_mtp_eh = nil;
    id<MTLBuffer> d_mtp_res = nil;
    id<MTLBuffer> d_e3_taps = nil;
    id<MTLBuffer> d_e3_hcat = nil;
    id<MTLBuffer> d_e3_delta = nil;
    id<MTLBuffer> d_mtp_tok = nil;
    id<MTLBuffer> d_chain_verify_pos = nil;
    id<MTLBuffer> d_chain_acc = nil;
    id<MTLBuffer> d_chain_emitted = nil;
    id<MTLBuffer> d_chain_next_anchor = nil;
    id<MTLBuffer> d_chain_mtp_pos = nil;

    ExpertPoolClient* expert_pool = nullptr;
    int expert_pool_deadline_ms = kExpertPoolDefaultDeadlineMs;
    std::mutex expert_pool_eval_mu;

    bool df2_loaded = false;
    NemoChonkDFlash2Config df2_cfg;
    int df2_hot_vocab = 65536;
    int df2_aux_stride = 0;
    int df2_max_ctx_cap = 256;
    std::vector<int> df2_layer_kv_cap;
    std::vector<int> df2_precommitted_len;
    std::vector<int> df2_committed_start;
    std::vector<int> df2_committed_end;
    std::vector<float> df2_sel_pv;
    MetalLinearWeight df2_fc;
    MetalLinearWeight df2_sel_hproj;
    MetalLinearWeight df2_hot_lm_head;
    id<MTLBuffer> df2_hidden_norm = nil;
    id<MTLBuffer> df2_final_norm = nil;
    id<MTLBuffer> df2_sel_pred_cb = nil;
    id<MTLBuffer> df2_sel_succ_cb = nil;
    std::vector<MetalDf2Layer> df2_layers;
    std::vector<id<MTLBuffer>> df2_k_cache;
    std::vector<id<MTLBuffer>> df2_v_cache;
    id<MTLBuffer> b_aux_taps = nil;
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
    id<MTLBuffer> df2_attn_part_o = nil;
    id<MTLBuffer> df2_attn_part_ml = nil;
    id<MTLBuffer> df2_proj_out = nil;
    id<MTLBuffer> df2_mlp_g = nil;
    id<MTLBuffer> df2_mlp_u = nil;
    id<MTLBuffer> df2_logits_f32 = nil;
    id<MTLBuffer> df2_h_sel = nil;
    id<MTLBuffer> df2_part_v = nil;
    id<MTLBuffer> df2_part_i = nil;
    id<MTLBuffer> df2_top_v = nil;
    id<MTLBuffer> df2_top_i = nil;
    id<MTLBuffer> df2_out_drafts = nil;
    id<MTLBuffer> df2_out_q = nil;
    std::vector<id<MTLCommandBuffer>> pending_async_cbs;
    NemoChonkDf2PendingRollbacks df2_pending_rollbacks;

    size_t qkv_conv_slot_bytes = 0;
    size_t ssm_slot_bytes = 0;
    size_t idx_cache_slot_bytes = 0;
    size_t kv_cache_slot_bytes = 0;
    size_t total_alloc_bytes = 0;
    size_t pinned_alloc_bytes = 0;
    int verify_cp_width = 0;
    NemoChonkColdMoePlan cold_plan;
    std::vector<int> cold_fds;
    std::vector<id<MTLBuffer>> all_bufs;
    id residency_set = nil;
    uint64_t* cold_hits_ptr = nullptr;
    uint64_t* cold_misses_ptr = nullptr;

    ~Impl() {
        wait_async(false);
        if (@available(macOS 15.0, *)) {
            if (residency_set) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set;
                if (queue) [queue removeResidencySet:rset];
                [rset endResidency];
                residency_set = nil;
            }
        }
        for (int fd : cold_fds) {
            if (fd >= 0) ::close(fd);
        }
        cold_fds.clear();
    }

    id<MTLBuffer> alloc_buf(size_t bytes, bool pin_resident = true) {
        size_t sz = std::max<size_t>(bytes, 16u);
        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("NemoChonk Metal allocation failed for " + std::to_string(sz) + " bytes");
        total_alloc_bytes += sz;
        if (pin_resident) {
            pinned_alloc_bytes += sz;
            all_bufs.push_back(b);
        }
        return b;
    }

    void commit_residency_set() {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = (NSUInteger)all_bufs.size();
            NSError* rerr = nil;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset) {
                for (id<MTLBuffer> b : all_bufs) {
                    [rset addAllocation:b];
                }
                [rset requestResidency];
                [rset commit];
                [queue addResidencySet:rset];
                residency_set = rset;
            }
        }
    }

    id<MTLComputePipelineState> load_pso(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing NemoChonk Metal kernel: ") + name);
        NSError* err = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            throw std::runtime_error(std::string("PSO error (") + name + "): " + (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return p;
    }

    id<MTLComputePipelineState> load_pso_const_u32(const char* name, uint32_t val) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
        if (!fn) {
            throw std::runtime_error(std::string("Missing EXL3 Metal kernel: ") + name +
                                     " (bits_x2=" + std::to_string(val) + "): " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            throw std::runtime_error(std::string("EXL3 PSO error (") + name + "): " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return p;
    }

    const Exl3PsoSet& ensure_exl3_pso(uint32_t bits_x2) {
        auto it = exl3_psos.find(bits_x2);
        if (it != exl3_psos.end()) return it->second;
        if (!exl3_is_supported_bits_x2(bits_x2)) {
            throw std::runtime_error("Unsupported NemoChonk Metal EXL3 bits_x2=" + std::to_string(bits_x2));
        }
        Exl3PsoSet ps;
        ps.gemv = load_pso_const_u32("exl3_gemv_from_xh_f16", bits_x2);
        ps.gemv_bf16 = load_pso_const_u32("exl3_gemv_from_xh_f16_to_bf16", bits_x2);
        ps.gemv_splitk_m1 = load_pso_const_u32("exl3_gemv_splitk_m1_from_xh_f16", bits_x2);
        ps.gemv_splitk = load_pso_const_u32("exl3_gemv_splitk_from_xh_f16", bits_x2);
        ps.gemm = load_pso_const_u32("exl3_gemm_from_xh_f16", bits_x2);
        ps.moe_w1 = load_pso_const_u32("exl3_moe_gemv_from_xh_f16_clamped_relu2", bits_x2);
        ps.moe_w2 = load_pso_const_u32("exl3_moe_gemv_from_xh_f16", bits_x2);
        ps.moe_w2_splitk = load_pso_const_u32("exl3_moe_gemv_splitk_from_xh_f16", bits_x2);
        ps.moe_w1_grp_sm = load_pso_const_u32("exl3_moe_w1_grouped_small", bits_x2);
        ps.moe_w2_grp_sm = load_pso_const_u32("exl3_moe_w2_grouped_small", bits_x2);
        ps.moe_w1_grp = load_pso_const_u32("exl3_moe_w1_grouped", bits_x2);
        ps.moe_w2_grp = load_pso_const_u32("exl3_moe_w2_grouped", bits_x2);
        return exl3_psos.emplace(bits_x2, ps).first->second;
    }

    void init_metal() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("No Metal device available");
        queue = [dev newCommandQueue];
        NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
        dispatch_data_t data = dispatch_data_create(
            kMetalLibBytes, kMetalLibLen, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        lib = [dev newLibraryWithData:data error:&err];
#else
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_1;
        NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes
                                                 length:kMetalSourceLen
                                               encoding:NSUTF8StringEncoding];
        lib = [dev newLibraryWithSource:src options:opts error:&err];
#endif
        if (!lib) {
            throw std::runtime_error(std::string("Metal library load failed: ") + (err ? err.localizedDescription.UTF8String : "unknown"));
        }

        p_embed_broadcast = load_pso("nc_embed_broadcast");
        p_wide_read = load_pso("nc_wide_residual_read_rmsnorm");
        p_wide_read_raw = load_pso("nc_wide_residual_read");
        p_wide_read2 = load_pso("nc_wide_residual_read2_rmsnorm");
        p_wide_write = load_pso("nc_wide_residual_write");
        p_bf16_small_t = load_pso("nc_bf16_linear_small_t");
        p_bf16_gemm = load_pso("nc_bf16_gemm_mpp64");
        p_fp8_small_t = load_pso("nc_mxfp8_linear_small_t");
        p_fp8_gemm = load_pso("nc_mxfp8_gemm_mpp64");
        p_gdp_qkvg_conv = load_pso("nc_gdp_qkvg_conv_split");
        p_gdp_qkvg_conv_ragged = load_pso("nc_gdp_qkvg_conv_split_ragged_batch");
        p_split_qkv = load_pso("nc_split_qkv");
        p_gdp_rec = load_pso("nc_gdp_recurrence");
        p_gdp_rec_ragged = load_pso("nc_gdp_recurrence_ragged_batch");
        p_gdp_gnorm = load_pso("nc_gdp_gated_rmsnorm");
        p_rmsnorm = load_pso("nc_rmsnorm_bf16");
        p_layernorm = load_pso("nc_layernorm_bf16");
        p_idx_q = load_pso("nc_indexer_q_quant_scale");
        p_idx_k = load_pso("nc_indexer_k_norm_cache_write");
        p_idx_score = load_pso("nc_indexer_score");
        p_idx_topk = load_pso("nc_indexer_select_topk");
        p_kv_write = load_pso("nc_kv_fp8_cache_write");
        p_sparse_mqa = load_pso("nc_sparse_mqa_attn");
        p_sparse_mqa_sk = load_pso("nc_sparse_mqa_attn_splitk");
        p_sparse_mqa_red = load_pso("nc_sparse_mqa_attn_reduce");
        p_router = load_pso("nc_moe_router_topk");
        p_moe_w1 = load_pso("nc_mxfp4_expert_w1_clamped_relu2");
        p_moe_w2 = load_pso("nc_mxfp4_expert_w2_accum");
        p_moe_sort = load_pso("nc_moe_group_sort");
        p_moe_w1_grp = load_pso("nc_mxfp4_expert_w1_grouped");
        p_moe_w2_grp = load_pso("nc_mxfp4_expert_w2_grouped");
        p_moe_w1_grp_sm = load_pso("nc_mxfp4_expert_w1_grouped_small");
        p_moe_w2_grp_sm = load_pso("nc_mxfp4_expert_w2_grouped_small");
        p_moe_reduce = load_pso("nc_moe_reduce_pairs");
        p_argmax = load_pso("nc_argmax_f32_batch");
        p_embed_rows = load_pso("nc_embed_rows");
        p_concat_2d = load_pso("nc_concat_2d_bf16");
        p_res_add = load_pso("nc_residual_add_bf16");
        p_df2_embed = load_pso("nc_df2_embed_lookup");
        p_df2_concat = load_pso("nc_df2_concat_taps");
        p_df2_add_rmsnorm = load_pso("nc_df2_add_rmsnorm");
        p_df2_qk_rope = load_pso("nc_df2_qk_norm_rope");
        p_df2_store_kv = load_pso("nc_df2_store_ring_kv");
        p_df2_conv = load_pso("nc_df2_grouped_dyn_conv");
        p_df2_attn = load_pso("nc_df2_block_attn");
        p_df2_attn_sk = load_pso("nc_df2_block_attn_splitk");
        p_df2_attn_red = load_pso("nc_df2_block_attn_reduce");
        p_df2_swiglu = load_pso("nc_df2_swiglu");
        p_df2_topk_split = load_pso("nc_df2_topk_split");
        p_df2_topk_merge = load_pso("nc_df2_topk_merge");
        p_df2_select_path = load_pso("nc_df2_select_path");
        p_pack_qkvg = load_pso("nc_pack_qkvg");
        p_nvfp4_linear = load_pso("nc_nvfp4_linear_tiled");
        p_q4_linear = load_pso("nc_q4_linear_f32");
        p_e3_pack_tap = load_pso("nc_eagle3_pack_tap_unit_rmsnorm_bf16");
        p_e3_build_hcat = load_pso("nc_eagle3_build_hcat_bf16");
        p_mtp_ring_push = load_pso("nc_mtp_tap_ring_push_batch");
        p_mtp_ring_extract = load_pso("nc_mtp_tap_ring_extract_h");
        p_map_ids = load_pso("nc_map_ids_i32");
        p_mtp_accept = load_pso("nc_mtp_greedy_accept_and_setup");
        p_gdp_rollback = load_pso("nc_gdp_rollback_from_device");
        p_exl3_pre_bf16 = load_pso("exl3_hadamard128_pre_bf16_to_f16");
        p_exl3_post_f32 = load_pso("exl3_hadamard128_post_f32");
        p_exl3_post_bf16 = load_pso("exl3_hadamard128_post_f32_to_bf16");
        p_exl3_post_sk_f32 = load_pso("exl3_hadamard128_post_splitk_f32");
        p_exl3_post_sk_bf16 = load_pso("exl3_hadamard128_post_splitk_f32_to_bf16");
        p_exl3_moe_pre_bf16 = load_pso("exl3_moe_hadamard128_pre_bf16_to_f16");
        p_exl3_moe_w1_mixed = load_pso("exl3_moe_gemv_from_xh_f16_clamped_relu2_mixed");
        p_exl3_moe_w2_mixed = load_pso("exl3_moe_gemv_from_xh_f16_mixed");
        p_exl3_moe_w2_sk_mixed = load_pso("exl3_moe_gemv_splitk_from_xh_f16_mixed");
        p_exl3_moe_w2_post_red = load_pso("exl3_moe_w2_post_splitk_reduce_bf16");
        p_exl3_moe_w1_grp_sm_mixed = load_pso("exl3_moe_w1_grouped_small_mixed");
        p_exl3_moe_w2_grp_sm_mixed = load_pso("exl3_moe_w2_grouped_small_mixed");
        p_exl3_moe_w1_grp_mixed = load_pso("exl3_moe_w1_grouped_mixed");
        p_exl3_moe_w2_grp_mixed = load_pso("exl3_moe_w2_grouped_mixed");
        p_exl3_moe_slot_pre = load_pso("exl3_moe_slot_hadamard128_pre_f32_to_f16");
        p_exl3_moe_slot_pre_var = load_pso("exl3_moe_slot_hadamard128_pre_f32_to_f16_var");
        p_exl3_moe_w1_var = load_pso("exl3_moe_gemv_from_xh_f16_clamped_relu2_var");
        p_exl3_moe_w2_var = load_pso("exl3_moe_gemv_from_xh_f16_var");
        p_exl3_moe_w2_sk_var = load_pso("exl3_moe_gemv_splitk_from_xh_f16_var");
        p_exl3_moe_w1_grp_sm_var = load_pso("exl3_moe_w1_grouped_small_var");
        p_exl3_moe_w2_grp_sm_var = load_pso("exl3_moe_w2_grouped_small_var");
        p_exl3_moe_w1_grp_var = load_pso("exl3_moe_w1_grouped_var");
        p_exl3_moe_w2_grp_var = load_pso("exl3_moe_w2_grouped_var");
        p_exl3_moe_down_bf16 = load_pso("exl3_moe_down_reduce_to_bf16");
        dummy_buf = alloc_buf(64);
    }

    void read_f32_into(const SafetensorsFile& st, const std::string& name, float* dst, size_t count) {
        const auto& ti = st.info(name);
        if (ti.dtype == "F32") {
            st_read_nocache(st, name, dst, count * sizeof(float));
        } else if (ti.dtype == "BF16") {
            std::vector<uint16_t> raw(count);
            st_read_nocache(st, name, raw.data(), count * sizeof(uint16_t));
            for (size_t i = 0; i < count; ++i) dst[i] = bf16_bits_to_f32(raw[i]);
        } else if (ti.dtype == "F16") {
            std::vector<uint16_t> raw(count);
            st_read_nocache(st, name, raw.data(), count * sizeof(uint16_t));
            for (size_t i = 0; i < count; ++i) dst[i] = nemochonk_f16_bits_to_f32(raw[i]);
        } else {
            throw std::runtime_error("Unsupported dtype for f32 read (" + name + "): " + ti.dtype);
        }
    }

    id<MTLBuffer> upload_f32(const SafetensorsFile& st, const std::string& name) {
        const auto& ti = st.info(name);
        size_t total = 1;
        for (int64_t d : ti.shape) total *= (size_t)d;
        id<MTLBuffer> buf = alloc_buf(total * sizeof(float));
        read_f32_into(st, name, reinterpret_cast<float*>(buf.contents), total);
        return buf;
    }

    void read_bf16_into(const SafetensorsFile& st, const std::string& name, uint16_t* dst, size_t count) {
        const auto& ti = st.info(name);
        if (ti.dtype == "BF16") {
            st_read_nocache(st, name, dst, count * sizeof(uint16_t));
        } else if (ti.dtype == "F16") {
            std::vector<uint16_t> raw(count);
            st_read_nocache(st, name, raw.data(), count * sizeof(uint16_t));
            for (size_t i = 0; i < count; ++i) {
                dst[i] = nemochonk_f32_to_bf16_bits(nemochonk_f16_bits_to_f32(raw[i]));
            }
        } else if (ti.dtype == "F32") {
            std::vector<float> src(count);
            st_read_nocache(st, name, src.data(), count * sizeof(float));
            for (size_t i = 0; i < count; ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &src[i], 4);
                uint32_t lsb = (u >> 16) & 1u;
                dst[i] = (uint16_t)((u + 0x7FFFu + lsb) >> 16);
            }
        } else {
            throw std::runtime_error("Unsupported dtype for bf16 upload (" + name + "): " + ti.dtype);
        }
    }

    id<MTLBuffer> upload_bf16(const SafetensorsFile& st, const std::string& name) {
        const auto& ti = st.info(name);
        size_t total = 1;
        for (int64_t d : ti.shape) total *= (size_t)d;
        id<MTLBuffer> buf = alloc_buf(total * sizeof(uint16_t));
        read_bf16_into(st, name, reinterpret_cast<uint16_t*>(buf.contents), total);
        return buf;
    }

    id<MTLBuffer> upload_concat_bf16(const SafetensorsFile& st, const std::vector<std::string>& names) {
        size_t total = 0;
        std::vector<size_t> counts;
        counts.reserve(names.size());
        for (const auto& nm : names) {
            const auto& ti = st.info(nm);
            size_t c = 1;
            for (int64_t d : ti.shape) c *= (size_t)d;
            counts.push_back(c);
            total += c;
        }
        id<MTLBuffer> buf = alloc_buf(total * sizeof(uint16_t));
        uint16_t* dst = reinterpret_cast<uint16_t*>(buf.contents);
        size_t off = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            read_bf16_into(st, names[i], dst + off, counts[i]);
            off += counts[i];
        }
        return buf;
    }

    MetalLinearWeight upload_linear(
        const SafetensorsFile& st,
        const std::string& base_name,
        int rows,
        int cols,
        bool fast_fp8,
        bool allow_fast_fp8 = true,
        bool want_nvfp4 = false) {
        MetalLinearWeight w;
        w.rows = rows;
        w.cols = cols;
        if (st.has(base_name + ".trellis")) {
            if (st.has(base_name + ".mcg")) {
                throw std::runtime_error("Unsupported EXL3 mcg codebook (mul1 required): " + base_name);
            }
            const auto& mt = st.info(base_name + ".trellis");
            if (mt.shape.size() != 3) {
                throw std::runtime_error("Expected 3D EXL3 trellis: " + base_name);
            }
            uint32_t bits_x2 = exl3_bits_x2_from_trellis_dim2(mt.shape[2], base_name);
            ensure_exl3_pso(bits_x2);
            size_t t_bytes = exl3_matrix_trellis_bytes((uint32_t)rows, (uint32_t)cols, bits_x2);
            w.exl3_bits_x2 = bits_x2;
            w.exl3_trellis = alloc_buf(t_bytes);
            w.exl3_suh = alloc_buf((size_t)cols * sizeof(uint16_t));
            w.exl3_svh = alloc_buf((size_t)rows * sizeof(uint16_t));
            st_read_nocache(st, base_name + ".trellis", w.exl3_trellis.contents, t_bytes);
            st_read_nocache(st, base_name + ".suh", w.exl3_suh.contents, (size_t)cols * sizeof(uint16_t));
            st_read_nocache(st, base_name + ".svh", w.exl3_svh.contents, (size_t)rows * sizeof(uint16_t));
            has_exl3_weights = true;
            return w;
        }
        std::string w_name = base_name + ".weight";
        const auto& ti = st.info(w_name);
        if (ti.dtype == "F8_E4M3") {
            size_t n = (size_t)rows * (size_t)cols;
            std::string s_name = st.has(base_name + ".weight_scale")
                ? (base_name + ".weight_scale")
                : (base_name + ".qscale_weight");
            const auto& si = st.info(s_name);
            size_t sn = (size_t)rows * (size_t)(cols / 32);
            if (want_nvfp4 && (cols % 32 == 0) && rows >= 128) {
                std::vector<uint8_t> fp8_host(n);
                st_read_nocache(st, w_name, fp8_host.data(), n);
                std::vector<uint16_t> bf16_host(n);
                if (si.dtype == "U8") {
                    std::vector<uint8_t> su8(sn);
                    st_read_nocache(st, s_name, su8.data(), sn);
                    nemochonk_dequant_mxfp8_to_bf16(fp8_host.data(), su8.data(), nullptr, bf16_host.data(), rows, cols);
                } else {
                    std::vector<float> sf32(sn);
                    read_f32_into(st, s_name, sf32.data(), sn);
                    nemochonk_dequant_mxfp8_to_bf16(fp8_host.data(), nullptr, sf32.data(), bf16_host.data(), rows, cols);
                }
                w.nvfp4 = alloc_buf((size_t)rows * (size_t)(cols / 2));
                w.nvfp4_scale = alloc_buf((size_t)rows * (size_t)(cols / 16));
                nemochonk_quantize_bf16_to_nvfp4_block16(
                    bf16_host.data(),
                    reinterpret_cast<uint8_t*>(w.nvfp4.contents),
                    reinterpret_cast<uint8_t*>(w.nvfp4_scale.contents),
                    rows, cols);
            } else {
                w.fp8 = alloc_buf(n);
                st_read_nocache(st, w_name, w.fp8.contents, n);
                if (si.dtype == "U8") {
                    w.scale_u8 = alloc_buf(sn);
                    st_read_nocache(st, s_name, w.scale_u8.contents, sn);
                } else {
                    w.scale_f32 = upload_f32(st, s_name);
                }
            }
        } else if (want_nvfp4 && (cols % 16 == 0) && rows >= 128) {
            size_t n = (size_t)rows * (size_t)cols;
            std::vector<uint16_t> bf16_host(n);
            read_bf16_into(st, w_name, bf16_host.data(), n);
            w.nvfp4 = alloc_buf((size_t)rows * (size_t)(cols / 2));
            w.nvfp4_scale = alloc_buf((size_t)rows * (size_t)(cols / 16));
            nemochonk_quantize_bf16_to_nvfp4_block16(
                bf16_host.data(),
                reinterpret_cast<uint8_t*>(w.nvfp4.contents),
                reinterpret_cast<uint8_t*>(w.nvfp4_scale.contents),
                rows, cols);
        } else if (allow_fast_fp8 && fast_fp8 && (cols % 32 == 0) && rows >= 128) {
            size_t n = (size_t)rows * (size_t)cols;
            std::vector<uint16_t> bf16_host(n);
            read_bf16_into(st, w_name, bf16_host.data(), n);
            w.fp8 = alloc_buf(n);
            w.scale_u8 = alloc_buf((size_t)rows * (size_t)(cols / 32));
            nemochonk_quantize_bf16_to_mxfp8_block32(
                bf16_host.data(),
                reinterpret_cast<uint8_t*>(w.fp8.contents),
                reinterpret_cast<uint8_t*>(w.scale_u8.contents),
                rows, cols);
        } else {
            w.bf16 = upload_bf16(st, w_name);
        }
        return w;
    }

    MetalLinearWeight upload_concat_linear(
        const SafetensorsFile& st,
        const std::vector<std::pair<std::string, int>>& parts,
        int cols,
        bool fast_fp8,
        bool allow_fast_fp8 = true) {
        int total_rows = 0;
        bool all_fp8 = true;
        bool all_su8 = true;
        for (const auto& pt : parts) {
            if (st.has(pt.first + ".trellis")) {
                return MetalLinearWeight{};
            }
            total_rows += pt.second;
            const auto& ti = st.info(pt.first + ".weight");
            if (ti.dtype != "F8_E4M3") all_fp8 = false;
            else {
                std::string sn = st.has(pt.first + ".weight_scale") ? (pt.first + ".weight_scale") : (pt.first + ".qscale_weight");
                if (st.info(sn).dtype != "U8") all_su8 = false;
            }
        }
        MetalLinearWeight w;
        w.rows = total_rows;
        w.cols = cols;
        if (all_fp8) {
            size_t n = (size_t)total_rows * (size_t)cols;
            size_t s_cols = (size_t)(cols / 32);
            w.fp8 = alloc_buf(n);
            uint8_t* dst = reinterpret_cast<uint8_t*>(w.fp8.contents);
            if (all_su8) w.scale_u8 = alloc_buf((size_t)total_rows * s_cols);
            else w.scale_f32 = alloc_buf((size_t)total_rows * s_cols * sizeof(float));
            size_t r_off = 0;
            for (const auto& pt : parts) {
                size_t pn = (size_t)pt.second * (size_t)cols;
                st_read_nocache(st, pt.first + ".weight", dst + r_off * (size_t)cols, pn);
                std::string sn = st.has(pt.first + ".weight_scale") ? (pt.first + ".weight_scale") : (pt.first + ".qscale_weight");
                size_t psn = (size_t)pt.second * s_cols;
                if (all_su8) {
                    st_read_nocache(st, sn, reinterpret_cast<uint8_t*>(w.scale_u8.contents) + r_off * s_cols, psn);
                } else {
                    const auto& si = st.info(sn);
                    float* sdst = reinterpret_cast<float*>(w.scale_f32.contents) + r_off * s_cols;
                    if (si.dtype == "F32") st_read_nocache(st, sn, sdst, psn * sizeof(float));
                    else {
                        std::vector<uint16_t> raw(psn);
                        st_read_nocache(st, sn, raw.data(), psn * sizeof(uint16_t));
                        for (size_t i = 0; i < psn; ++i) sdst[i] = bf16_bits_to_f32(raw[i]);
                    }
                }
                r_off += (size_t)pt.second;
            }
            return w;
        }
        size_t n = (size_t)total_rows * (size_t)cols;
        if (allow_fast_fp8 && fast_fp8 && (cols % 32 == 0) && total_rows >= 128) {
            std::vector<uint16_t> bf16_host(n);
            size_t r_off = 0;
            for (const auto& pt : parts) {
                read_bf16_into(st, pt.first + ".weight", bf16_host.data() + r_off * (size_t)cols, (size_t)pt.second * (size_t)cols);
                r_off += (size_t)pt.second;
            }
            w.fp8 = alloc_buf(n);
            w.scale_u8 = alloc_buf((size_t)total_rows * (size_t)(cols / 32));
            nemochonk_quantize_bf16_to_mxfp8_block32(
                bf16_host.data(),
                reinterpret_cast<uint8_t*>(w.fp8.contents),
                reinterpret_cast<uint8_t*>(w.scale_u8.contents),
                total_rows, cols);
        } else {
            w.bf16 = alloc_buf(n * sizeof(uint16_t));
            uint16_t* dst = reinterpret_cast<uint16_t*>(w.bf16.contents);
            size_t r_off = 0;
            for (const auto& pt : parts) {
                read_bf16_into(st, pt.first + ".weight", dst + r_off * (size_t)cols, (size_t)pt.second * (size_t)cols);
                r_off += (size_t)pt.second;
            }
        }
        return w;
    }

    void encode_linear(
        id<MTLComputeCommandEncoder> enc,
        int T,
        id<MTLBuffer> x, size_t x_off,
        const MetalLinearWeight& W,
        id<MTLBuffer> y, size_t y_off,
        bool out_fp32,
        float clamp_relu2_scale = 0.0f) {
        NcLinearParams lp{
            (uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols,
            out_fp32 ? 1u : 0u, (W.scale_f32 != nil) ? 1u : 0u,
            clamp_relu2_scale
        };
        id<MTLBuffer> y_bf = out_fp32 ? dummy_buf : y;
        size_t y_bf_off = out_fp32 ? 0u : y_off;
        id<MTLBuffer> y_f32 = out_fp32 ? y : dummy_buf;
        size_t y_f32_off = out_fp32 ? y_off : 0u;

        if (W.is_exl3()) {
            const auto& ps = ensure_exl3_pso(W.exl3_bits_x2);
            Exl3HadamardParams hp{(uint32_t)T, (uint32_t)W.cols};
            [enc setComputePipelineState:p_exl3_pre_bf16];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:W.exl3_suh offset:0 atIndex:1];
            [enc setBuffer:b_exl3_xh offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)W.cols / 128u, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (T == 1 && W.rows >= 65536) {
                if (out_fp32) {
                    Exl3GemvParams gp{(uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols};
                    [enc setComputePipelineState:ps.gemv];
                    [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                    [enc setBuffer:W.exl3_trellis offset:0 atIndex:1];
                    [enc setBuffer:W.exl3_svh offset:0 atIndex:2];
                    [enc setBuffer:y offset:y_off atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)W.rows + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    Exl3LinearBf16Params lp_e{(uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols, clamp_relu2_scale};
                    [enc setComputePipelineState:ps.gemv_bf16];
                    [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                    [enc setBuffer:W.exl3_trellis offset:0 atIndex:1];
                    [enc setBuffer:W.exl3_svh offset:0 atIndex:2];
                    [enc setBuffer:y offset:y_off atIndex:3];
                    [enc setBytes:&lp_e length:sizeof(lp_e) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)W.rows + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (T <= 8) {
                const uint32_t tiles_n = (uint32_t)W.rows >> 4u;
                const uint32_t tiles_k = (uint32_t)W.cols >> 4u;
                const uint32_t n_tgs = (tiles_n + 3u) / 4u;
                uint32_t sk = 1u;
                if (W.rows < 65536 && tiles_k >= 16u && n_tgs < 512u) {
                    sk = std::min<uint32_t>(16u, (512u + n_tgs - 1u) / std::max<uint32_t>(1u, n_tgs));
                    sk = std::min<uint32_t>(sk, tiles_k);
                }
                const size_t max_yh_floats = b_exl3_yh.length / sizeof(float);
                while (sk > 1u && (size_t)sk * (size_t)T * (size_t)W.rows > max_yh_floats) {
                    sk >>= 1u;
                }
                Exl3SplitKParams sp{(uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols, sk, clamp_relu2_scale};
                [enc setComputePipelineState:(T == 1 ? ps.gemv_splitk_m1 : ps.gemv_splitk)];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [enc setBuffer:W.exl3_trellis offset:0 atIndex:1];
                [enc setBuffer:b_exl3_yh offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(out_fp32 ? p_exl3_post_sk_f32 : p_exl3_post_sk_bf16)];
                [enc setBuffer:b_exl3_yh offset:0 atIndex:0];
                [enc setBuffer:W.exl3_svh offset:0 atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)W.rows + 127u) / 128u, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                Exl3GemvParams gp{(uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols};
                [enc setComputePipelineState:ps.gemm];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [enc setBuffer:W.exl3_trellis offset:0 atIndex:1];
                [enc setBuffer:b_exl3_yh offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)W.rows + 63u) / 64u, ((uint32_t)T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (out_fp32) {
                    Exl3HadamardParams pp{(uint32_t)T, (uint32_t)W.rows};
                    [enc setComputePipelineState:p_exl3_post_f32];
                    [enc setBuffer:b_exl3_yh offset:0 atIndex:0];
                    [enc setBuffer:W.exl3_svh offset:0 atIndex:1];
                    [enc setBuffer:y offset:y_off atIndex:2];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)W.rows / 128u, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    Exl3HadamardPostBf16Params pp{(uint32_t)T, (uint32_t)W.rows, clamp_relu2_scale};
                    [enc setComputePipelineState:p_exl3_post_bf16];
                    [enc setBuffer:b_exl3_yh offset:0 atIndex:0];
                    [enc setBuffer:W.exl3_svh offset:0 atIndex:1];
                    [enc setBuffer:y offset:y_off atIndex:2];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)W.rows / 128u, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
            return;
        }

        if (W.is_nvfp4()) {
            [enc setComputePipelineState:p_nvfp4_linear];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:W.nvfp4 offset:0 atIndex:1];
            [enc setBuffer:W.nvfp4_scale offset:0 atIndex:2];
            [enc setBuffer:y_bf offset:y_bf_off atIndex:3];
            [enc setBuffer:y_f32 offset:y_f32_off atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((W.rows + 3) / 4, (T + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        if (W.is_mxfp8()) {
            id<MTLBuffer> sf32 = (W.scale_f32 != nil) ? W.scale_f32 : dummy_buf;
            id<MTLBuffer> su8 = (W.scale_u8 != nil) ? W.scale_u8 : dummy_buf;
            if (T <= 4) {
                [enc setComputePipelineState:p_fp8_small_t];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.fp8 offset:0 atIndex:1];
                [enc setBuffer:sf32 offset:0 atIndex:2];
                [enc setBuffer:su8 offset:0 atIndex:3];
                [enc setBuffer:y_bf offset:y_bf_off atIndex:4];
                [enc setBuffer:y_f32 offset:y_f32_off atIndex:5];
                [enc setBytes:&lp length:sizeof(lp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((W.rows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_fp8_gemm];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.fp8 offset:0 atIndex:1];
                [enc setBuffer:sf32 offset:0 atIndex:2];
                [enc setBuffer:su8 offset:0 atIndex:3];
                [enc setBuffer:y_bf offset:y_bf_off atIndex:4];
                [enc setBuffer:y_f32 offset:y_f32_off atIndex:5];
                [enc setBytes:&lp length:sizeof(lp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((W.rows + 63) / 64, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }

        if (T <= 4) {
            [enc setComputePipelineState:p_bf16_small_t];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:W.bf16 offset:0 atIndex:1];
            [enc setBuffer:y_bf offset:y_bf_off atIndex:2];
            [enc setBuffer:y_f32 offset:y_f32_off atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.rows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_bf16_gemm];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:W.bf16 offset:0 atIndex:1];
            [enc setBuffer:y_bf offset:y_bf_off atIndex:2];
            [enc setBuffer:y_f32 offset:y_f32_off atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.rows + 63) / 64, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_linear_bf16_f32(
        id<MTLComputeCommandEncoder> enc,
        int T,
        id<MTLBuffer> x, size_t x_off,
        id<MTLBuffer> W,
        id<MTLBuffer> y, size_t y_off,
        int N, int K) {
        MetalLinearWeight lw;
        lw.bf16 = W;
        lw.rows = N;
        lw.cols = K;
        encode_linear(enc, T, x, x_off, lw, y, y_off, true);
    }

    void encode_wide_read_raw(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams, size_t s_off,
        id<MTLBuffer> r_logit,
        id<MTLBuffer> out, size_t out_off,
        int T, int D, int R) {
        NcWideReadParams rp{(uint32_t)T, (uint32_t)D, (uint32_t)R, 0.0f};
        [enc setComputePipelineState:p_wide_read_raw];
        [enc setBuffer:streams offset:s_off atIndex:0];
        [enc setBuffer:r_logit offset:0 atIndex:1];
        [enc setBuffer:out offset:out_off atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_wide_read(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams, size_t s_off,
        id<MTLBuffer> r_logit, id<MTLBuffer> norm_w,
        id<MTLBuffer> out, size_t out_off,
        int T, int D, int R, float eps) {
        NcWideReadParams rp{(uint32_t)T, (uint32_t)D, (uint32_t)R, eps};
        [enc setComputePipelineState:p_wide_read];
        [enc setBuffer:streams offset:s_off atIndex:0];
        [enc setBuffer:r_logit offset:0 atIndex:1];
        [enc setBuffer:norm_w offset:0 atIndex:2];
        [enc setBuffer:out offset:out_off atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_wide_read2(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams,
        id<MTLBuffer> rl0, id<MTLBuffer> nw0, id<MTLBuffer> out0,
        id<MTLBuffer> rl1, id<MTLBuffer> nw1, id<MTLBuffer> out1,
        int T, int D, int R, float eps) {
        NcWideRead2Params rp{(uint32_t)T, (uint32_t)D, (uint32_t)R, eps};
        [enc setComputePipelineState:p_wide_read2];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:rl0 offset:0 atIndex:1];
        [enc setBuffer:nw0 offset:0 atIndex:2];
        [enc setBuffer:out0 offset:0 atIndex:3];
        [enc setBuffer:rl1 offset:0 atIndex:4];
        [enc setBuffer:nw1 offset:0 atIndex:5];
        [enc setBuffer:out1 offset:0 atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_wide_write(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams,
        id<MTLBuffer> upd, id<MTLBuffer> ext,
        id<MTLBuffer> w_logit, id<MTLBuffer> ret_logit,
        int T, int D, int R, float max_forget) {
        NcWideWriteParams wp{(uint32_t)T, (uint32_t)D, (uint32_t)R, ext != nil ? 1u : 0u, max_forget};
        [enc setComputePipelineState:p_wide_write];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:upd offset:0 atIndex:1];
        [enc setBuffer:(ext != nil ? ext : dummy_buf) offset:0 atIndex:2];
        [enc setBuffer:w_logit offset:0 atIndex:3];
        [enc setBuffer:ret_logit offset:0 atIndex:4];
        [enc setBytes:&wp length:sizeof(wp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_rmsnorm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, size_t x_off,
        id<MTLBuffer> w,
        id<MTLBuffer> y, size_t y_off,
        int T, int D, float eps) {
        NcRmsNormParams rp{(uint32_t)T, (uint32_t)D, eps};
        [enc setComputePipelineState:p_rmsnorm];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_argmax(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> logits, id<MTLBuffer> out_ids, size_t out_off, int T, int V) {
        NcArgmaxParams ap{(uint32_t)T, (uint32_t)V};
        [enc setComputePipelineState:p_argmax];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:out_ids offset:out_off atIndex:1];
        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void load_cold_misses_parallel(
        MetalBlockWeights& bw,
        const std::vector<std::pair<int, int>>& miss_loads) {
        if (miss_loads.empty()) return;
        const auto& cp = bw.cold_plan;
        const auto& locs = bw.cold_cache.cold_locs;
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string err_msg;

        const bool is_exl3 = bw.has_exl3_experts();
        uint8_t* p_w1 = is_exl3 ? reinterpret_cast<uint8_t*>(bw.exp_w1_trellis.contents)
                                : reinterpret_cast<uint8_t*>(bw.exp_w1.contents);
        uint8_t* p_w1s = is_exl3 ? nullptr : reinterpret_cast<uint8_t*>(bw.exp_w1_scale.contents);
        uint8_t* p_w2 = is_exl3 ? reinterpret_cast<uint8_t*>(bw.exp_w2_trellis.contents)
                                : reinterpret_cast<uint8_t*>(bw.exp_w2.contents);
        uint8_t* p_w2s = is_exl3 ? nullptr : reinterpret_cast<uint8_t*>(bw.exp_w2_scale.contents);
        uint8_t* p_w1_suh = is_exl3 ? reinterpret_cast<uint8_t*>(bw.exp_w1_suh.contents) : nullptr;
        uint8_t* p_w1_svh = is_exl3 ? reinterpret_cast<uint8_t*>(bw.exp_w1_svh.contents) : nullptr;
        uint8_t* p_w2_suh = is_exl3 ? reinterpret_cast<uint8_t*>(bw.exp_w2_suh.contents) : nullptr;
        uint8_t* p_w2_svh = is_exl3 ? reinterpret_cast<uint8_t*>(bw.exp_w2_svh.contents) : nullptr;
        uint8_t* p_w1_bx2 = (is_exl3 && bw.exp_w1_mixed) ? reinterpret_cast<uint8_t*>(bw.exp_w1_bits_buf.contents) : nullptr;
        const uint64_t* p_w1_off = (is_exl3 && bw.exp_w1_mixed) ? reinterpret_cast<const uint64_t*>(bw.exp_w1_off_buf.contents) : nullptr;
        uint8_t* p_w2_bx2 = (is_exl3 && bw.exp_w2_mixed) ? reinterpret_cast<uint8_t*>(bw.exp_w2_bits_buf.contents) : nullptr;
        const uint64_t* p_w2_off = (is_exl3 && bw.exp_w2_mixed) ? reinterpret_cast<const uint64_t*>(bw.exp_w2_off_buf.contents) : nullptr;
        uint32_t* p_inter = (is_exl3 && bw.exp_var_inter) ? reinterpret_cast<uint32_t*>(bw.exp_inter_buf.contents) : nullptr;
        const uint64_t* p_inter_off = (is_exl3 && bw.exp_var_inter) ? reinterpret_cast<const uint64_t*>(bw.exp_inter_off_buf.contents) : nullptr;

        auto load_one = [&](size_t idx) {
            if (failed.load(std::memory_order_relaxed)) return;
            int dst_slot = miss_loads[idx].first;
            int cold_idx = miss_loads[idx].second;
            const auto& loc = locs[(size_t)cold_idx];
            try {
                if (is_exl3) {
                    const size_t w1_dst_off = bw.exp_w1_mixed
                        ? (size_t)p_w1_off[(size_t)dst_slot]
                        : (size_t)dst_slot * (size_t)bw.exp_w1_stride_words * sizeof(uint32_t);
                    const size_t w2_dst_off = bw.exp_w2_mixed
                        ? (size_t)p_w2_off[(size_t)dst_slot]
                        : (size_t)dst_slot * (size_t)bw.exp_w2_stride_words * sizeof(uint32_t);
                    const size_t inter_dst_b = bw.exp_var_inter
                        ? (size_t)p_inter_off[(size_t)dst_slot] * sizeof(uint16_t)
                        : (size_t)dst_slot * (size_t)bw.exp_max_inter * sizeof(uint16_t);
                    nc_pread_exact(cold_fds[loc.w1.shard_idx], p_w1 + w1_dst_off, loc.w1.nbytes, loc.w1.file_offset);
                    nc_pread_exact(cold_fds[loc.w1_suh.shard_idx], p_w1_suh + (size_t)dst_slot * cp.w1_suh_bytes, cp.w1_suh_bytes, loc.w1_suh.file_offset);
                    nc_pread_exact(cold_fds[loc.w1_svh.shard_idx], p_w1_svh + inter_dst_b, loc.w1_svh.nbytes, loc.w1_svh.file_offset);
                    nc_pread_exact(cold_fds[loc.w2.shard_idx], p_w2 + w2_dst_off, loc.w2.nbytes, loc.w2.file_offset);
                    nc_pread_exact(cold_fds[loc.w2_suh.shard_idx], p_w2_suh + inter_dst_b, loc.w2_suh.nbytes, loc.w2_suh.file_offset);
                    nc_pread_exact(cold_fds[loc.w2_svh.shard_idx], p_w2_svh + (size_t)dst_slot * cp.w2_svh_bytes, cp.w2_svh_bytes, loc.w2_svh.file_offset);
                    if (p_w1_bx2) p_w1_bx2[(size_t)dst_slot] = loc.w1_bits_x2;
                    if (p_w2_bx2) p_w2_bx2[(size_t)dst_slot] = loc.w2_bits_x2;
                    if (p_inter) p_inter[(size_t)dst_slot] = loc.inter_dim;
                } else {
                    nc_pread_exact(cold_fds[loc.w1.shard_idx], p_w1 + (size_t)dst_slot * cp.w1_bytes, cp.w1_bytes, loc.w1.file_offset);
                    nc_pread_exact(cold_fds[loc.w1s.shard_idx], p_w1s + (size_t)dst_slot * cp.w1s_bytes, cp.w1s_bytes, loc.w1s.file_offset);
                    nc_pread_exact(cold_fds[loc.w2.shard_idx], p_w2 + (size_t)dst_slot * cp.w2_bytes, cp.w2_bytes, loc.w2.file_offset);
                    nc_pread_exact(cold_fds[loc.w2s.shard_idx], p_w2s + (size_t)dst_slot * cp.w2s_bytes, cp.w2s_bytes, loc.w2s.file_offset);
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!failed.exchange(true)) err_msg = e.what();
            }
        };

        if (miss_loads.size() == 1u) {
            load_one(0u);
        } else {
            dispatch_apply(miss_loads.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
                load_one(idx);
            });
        }
        if (failed.load()) {
            throw std::runtime_error("NemoChonk Metal Cold-MoE NVMe read failed: " + err_msg);
        }
    }

    bool resolve_cold_slots(MetalBlockWeights& bw, int tok_offset, int T_sub, int K) {
        const auto& cp = bw.cold_plan;
        const int n = T_sub * K;
        const int base = tok_offset * K;
        const int32_t* h_ids = reinterpret_cast<const int32_t*>(d_moe_ids.contents) + base;
        int32_t* h_slots = reinterpret_cast<int32_t*>(d_moe_slot_ids.contents) + base;

        if (T_sub > 1) {
            std::vector<int32_t> uniq;
            uniq.reserve((size_t)cp.n_dyn_slots);
            for (int i = 0; i < n; ++i) {
                int32_t e = h_ids[i];
                if (e < cp.n_hot || e >= cp.e_count) continue;
                int32_t ci = e - cp.n_hot;
                bool seen = false;
                for (int32_t u : uniq) {
                    if (u == ci) { seen = true; break; }
                }
                if (!seen) {
                    if ((int)uniq.size() >= cp.n_dyn_slots) return false;
                    uniq.push_back(ci);
                }
            }
        }

        auto& cc = bw.cold_cache;
        std::vector<uint8_t> locked((size_t)cp.n_dyn_slots, 0u);
        for (int i = 0; i < n; ++i) {
            int32_t e = h_ids[i];
            if (e < cp.n_hot || e >= cp.e_count) continue;
            int32_t ci = e - cp.n_hot;
            for (int s = 0; s < cp.n_dyn_slots; ++s) {
                if (cc.slot_expert[(size_t)s] == ci) {
                    locked[(size_t)s] = 1u;
                    break;
                }
            }
        }

        std::vector<std::pair<int, int>> miss_loads;
        for (int i = 0; i < n; ++i) {
            int32_t e = h_ids[i];
            if (e < 0 || e >= cp.e_count) {
                h_slots[i] = -1;
                continue;
            }
            if (e < cp.n_hot) {
                h_slots[i] = e;
                if (cold_hits_ptr) ++(*cold_hits_ptr);
                continue;
            }
            int32_t ci = e - cp.n_hot;
            int hit = -1;
            for (int s = 0; s < cp.n_dyn_slots; ++s) {
                if (cc.slot_expert[(size_t)s] == ci) {
                    hit = s;
                    break;
                }
            }
            if (hit < 0) {
                if (cold_misses_ptr) ++(*cold_misses_ptr);
                int victim = -1;
                for (int s = 0; s < cp.n_dyn_slots; ++s) {
                    if (locked[(size_t)s]) continue;
                    if (victim < 0 || cc.slot_stamp[(size_t)s] < cc.slot_stamp[(size_t)victim]) {
                        victim = s;
                    }
                }
                if (victim < 0) victim = 0;
                miss_loads.push_back({cp.n_hot + victim, ci});
                cc.slot_expert[(size_t)victim] = ci;
                hit = victim;
            } else {
                if (cold_hits_ptr) ++(*cold_hits_ptr);
            }
            locked[(size_t)hit] = 1u;
            cc.slot_stamp[(size_t)hit] = ++cc.tick;
            h_slots[i] = cp.n_hot + hit;
        }

        load_cold_misses_parallel(bw, miss_loads);
        return true;
    }

    void run_cold_moe_prefill(
        const NemoChonkConfig& cfg,
        MetalBlockWeights& bw,
        int T) {
        const auto& cp = bw.cold_plan;
        const int K = cfg.moe.num_experts_per_tok;
        const int I = cfg.moe.expert_hidden_dim;
        const int D_lat = cfg.moe.expert_latent_dim;
        const int vram_slots = cp.n_hot + cp.n_dyn_slots;
        const size_t n = (size_t)T * (size_t)K;

        const int32_t* h_ids = reinterpret_cast<const int32_t*>(d_moe_ids.contents);
        int32_t* d_slots = reinterpret_cast<int32_t*>(d_moe_slot_ids.contents);
        std::memset(d_moe_pair_out.contents, 0, n * (size_t)D_lat * sizeof(float));

        std::vector<int32_t> uniq_cold;
        std::vector<uint8_t> seen_cold((size_t)cp.n_cold, 0u);
        bool has_hot = false;
        for (size_t i = 0; i < n; ++i) {
            int32_t e = h_ids[i];
            if (e >= 0 && e < cp.n_hot) {
                d_slots[i] = e;
                has_hot = true;
                if (cold_hits_ptr) ++(*cold_hits_ptr);
            } else {
                d_slots[i] = -1;
                if (e >= cp.n_hot && e < cp.e_count) {
                    int32_t ci = e - cp.n_hot;
                    if (!seen_cold[(size_t)ci]) {
                        seen_cold[(size_t)ci] = 1u;
                        uniq_cold.push_back(ci);
                    }
                }
            }
        }

        auto run_grouped_wave = [&]() {
            id<MTLCommandBuffer> wcb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> wenc = [wcb computeCommandEncoder];

            if (bw.has_exl3_experts()) {
                const int I_use = bw.exp_max_inter > 0u ? (int)bw.exp_max_inter : I;
                Exl3MoeParams mp1{
                    (uint32_t)T, (uint32_t)K, (uint32_t)I_use, (uint32_t)D_lat,
                    0u, (uint32_t)vram_slots, bw.exp_w1_stride_words, cfg.clamped_relu2_scale
                };
                [wenc setComputePipelineState:p_exl3_moe_pre_bf16];
                [wenc setBuffer:d_h_lat offset:0 atIndex:0];
                [wenc setBuffer:bw.exp_w1_suh offset:0 atIndex:1];
                [wenc setBuffer:d_moe_slot_ids offset:0 atIndex:2];
                [wenc setBuffer:b_exl3_xh offset:0 atIndex:3];
                [wenc setBytes:&mp1 length:sizeof(mp1) atIndex:4];
                [wenc dispatchThreadgroups:MTLSizeMake((uint32_t)D_lat / 128u, (uint32_t)(T * K), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [wenc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_w1_var : (bw.exp_w1_mixed ? p_exl3_moe_w1_mixed : ensure_exl3_pso(bw.exp_w1_bits_x2).moe_w1))];
                [wenc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [wenc setBuffer:bw.exp_w1_trellis offset:0 atIndex:1];
                [wenc setBuffer:bw.exp_w1_svh offset:0 atIndex:2];
                [wenc setBuffer:d_moe_slot_ids offset:0 atIndex:3];
                [wenc setBuffer:b_exl3_moe_inter offset:0 atIndex:4];
                [wenc setBytes:&mp1 length:sizeof(mp1) atIndex:5];
                if (bw.exp_w1_mixed) {
                    [wenc setBuffer:bw.exp_w1_bits_buf offset:0 atIndex:6];
                    [wenc setBuffer:bw.exp_w1_off_buf offset:0 atIndex:7];
                }
                if (bw.exp_var_inter) {
                    [wenc setBuffer:bw.exp_inter_buf offset:0 atIndex:8];
                    [wenc setBuffer:bw.exp_inter_off_buf offset:0 atIndex:9];
                }
                [wenc dispatchThreadgroups:MTLSizeMake(((uint32_t)I_use + 127u) / 128u, (uint32_t)(T * K), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                Exl3MoeParams mp2{
                    (uint32_t)T, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I_use,
                    0u, (uint32_t)vram_slots, bw.exp_w2_stride_words, 0.0f
                };
                [wenc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_slot_pre_var : p_exl3_moe_slot_pre)];
                [wenc setBuffer:b_exl3_moe_inter offset:0 atIndex:0];
                [wenc setBuffer:bw.exp_w2_suh offset:0 atIndex:1];
                [wenc setBuffer:d_moe_slot_ids offset:0 atIndex:2];
                [wenc setBuffer:b_exl3_xh offset:0 atIndex:3];
                [wenc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                if (bw.exp_var_inter) {
                    [wenc setBuffer:bw.exp_inter_buf offset:0 atIndex:5];
                    [wenc setBuffer:bw.exp_inter_off_buf offset:0 atIndex:6];
                }
                [wenc dispatchThreadgroups:MTLSizeMake((uint32_t)I_use / 128u, (uint32_t)(T * K), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [wenc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_w2_var : (bw.exp_w2_mixed ? p_exl3_moe_w2_mixed : ensure_exl3_pso(bw.exp_w2_bits_x2).moe_w2))];
                [wenc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [wenc setBuffer:bw.exp_w2_trellis offset:0 atIndex:1];
                [wenc setBuffer:bw.exp_w2_svh offset:0 atIndex:2];
                [wenc setBuffer:d_moe_slot_ids offset:0 atIndex:3];
                [wenc setBuffer:d_moe_pair_out offset:0 atIndex:4];
                [wenc setBytes:&mp2 length:sizeof(mp2) atIndex:5];
                if (bw.exp_w2_mixed) {
                    [wenc setBuffer:bw.exp_w2_bits_buf offset:0 atIndex:6];
                    [wenc setBuffer:bw.exp_w2_off_buf offset:0 atIndex:7];
                }
                if (bw.exp_var_inter) {
                    [wenc setBuffer:bw.exp_inter_buf offset:0 atIndex:8];
                }
                [wenc dispatchThreadgroups:MTLSizeMake(((uint32_t)D_lat + 127u) / 128u, (uint32_t)(T * K), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [wenc endEncoding];
                commit_and_wait(wcb);
                return;
            }

            NcMoeGroupSortParams sp{(uint32_t)T, (uint32_t)K, (uint32_t)vram_slots};
            [wenc setComputePipelineState:p_moe_sort];
            [wenc setBuffer:d_moe_slot_ids offset:0 atIndex:0];
            [wenc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
            [wenc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
            [wenc setBuffer:d_moe_active_exps offset:0 atIndex:3];
            [wenc setBuffer:d_moe_active_count offset:0 atIndex:4];
            [wenc setBytes:&sp length:sizeof(sp) atIndex:5];
            [wenc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            NcMoeGroupedW1Params w1p{(uint32_t)T, (uint32_t)K, (uint32_t)vram_slots, (uint32_t)I, (uint32_t)D_lat, cfg.clamped_relu2_scale};
            [wenc setComputePipelineState:p_moe_w1_grp];
            [wenc setBuffer:d_h_lat offset:0 atIndex:0];
            [wenc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
            [wenc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
            [wenc setBuffer:d_moe_active_exps offset:0 atIndex:3];
            [wenc setBuffer:d_moe_active_count offset:0 atIndex:4];
            [wenc setBuffer:bw.exp_w1 offset:0 atIndex:5];
            [wenc setBuffer:bw.exp_w1_scale offset:0 atIndex:6];
            [wenc setBuffer:d_moe_inter offset:0 atIndex:7];
            [wenc setBytes:&w1p length:sizeof(w1p) atIndex:8];
            [wenc dispatchThreadgroups:MTLSizeMake((I + 63) / 64, vram_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            NcMoeGroupedW2Params w2p{(uint32_t)T, (uint32_t)K, (uint32_t)vram_slots, (uint32_t)D_lat, (uint32_t)I};
            [wenc setComputePipelineState:p_moe_w2_grp];
            [wenc setBuffer:d_moe_inter offset:0 atIndex:0];
            [wenc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
            [wenc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
            [wenc setBuffer:d_moe_active_exps offset:0 atIndex:3];
            [wenc setBuffer:d_moe_active_count offset:0 atIndex:4];
            [wenc setBuffer:d_moe_wts offset:0 atIndex:5];
            [wenc setBuffer:bw.exp_w2 offset:0 atIndex:6];
            [wenc setBuffer:bw.exp_w2_scale offset:0 atIndex:7];
            [wenc setBuffer:d_moe_pair_out offset:0 atIndex:8];
            [wenc setBytes:&w2p length:sizeof(w2p) atIndex:9];
            [wenc dispatchThreadgroups:MTLSizeMake((D_lat + 63) / 64, vram_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [wenc endEncoding];
            commit_and_wait(wcb);
        };

        if (has_hot) {
            run_grouped_wave();
        }

        auto& cc = bw.cold_cache;
        std::vector<uint8_t> is_cached((size_t)cp.n_cold, 0u);
        for (int s = 0; s < cp.n_dyn_slots; ++s) {
            int32_t ci = cc.slot_expert[(size_t)s];
            if (ci >= 0 && ci < cp.n_cold) is_cached[(size_t)ci] = 1u;
        }
        std::stable_partition(uniq_cold.begin(), uniq_cold.end(), [&](int32_t ci) {
            return is_cached[(size_t)ci] != 0u;
        });

        std::vector<int32_t> cold_to_slot((size_t)cp.n_cold, -1);
        const int wave_cap = std::max(1, cp.n_dyn_slots);
        for (size_t w0 = 0; w0 < uniq_cold.size(); w0 += (size_t)wave_cap) {
            size_t w1 = std::min(uniq_cold.size(), w0 + (size_t)wave_cap);
            std::vector<uint8_t> locked((size_t)cp.n_dyn_slots, 0u);
            for (size_t wi = w0; wi < w1; ++wi) {
                int32_t ci = uniq_cold[wi];
                for (int s = 0; s < cp.n_dyn_slots; ++s) {
                    if (cc.slot_expert[(size_t)s] == ci) {
                        locked[(size_t)s] = 1u;
                        break;
                    }
                }
            }
            std::vector<std::pair<int, int>> miss_loads;
            std::fill(cold_to_slot.begin(), cold_to_slot.end(), -1);
            for (size_t wi = w0; wi < w1; ++wi) {
                int32_t ci = uniq_cold[wi];
                int hit = -1;
                for (int s = 0; s < cp.n_dyn_slots; ++s) {
                    if (cc.slot_expert[(size_t)s] == ci) {
                        hit = s;
                        break;
                    }
                }
                if (hit < 0) {
                    if (cold_misses_ptr) ++(*cold_misses_ptr);
                    int victim = -1;
                    for (int s = 0; s < cp.n_dyn_slots; ++s) {
                        if (locked[(size_t)s]) continue;
                        if (victim < 0 || cc.slot_stamp[(size_t)s] < cc.slot_stamp[(size_t)victim]) {
                            victim = s;
                        }
                    }
                    if (victim < 0) victim = 0;
                    miss_loads.push_back({cp.n_hot + victim, ci});
                    cc.slot_expert[(size_t)victim] = ci;
                    hit = victim;
                } else {
                    if (cold_hits_ptr) ++(*cold_hits_ptr);
                }
                locked[(size_t)hit] = 1u;
                cc.slot_stamp[(size_t)hit] = ++cc.tick;
                cold_to_slot[(size_t)ci] = cp.n_hot + hit;
            }
            load_cold_misses_parallel(bw, miss_loads);
            for (size_t i = 0; i < n; ++i) {
                int32_t e = h_ids[i];
                if (e >= cp.n_hot && e < cp.e_count) {
                    int32_t ci = e - cp.n_hot;
                    d_slots[i] = cold_to_slot[(size_t)ci];
                } else {
                    d_slots[i] = -1;
                }
            }
            run_grouped_wave();
        }
    }

    void encode_moe_router_and_down(
        id<MTLComputeCommandEncoder> enc,
        const NemoChonkConfig& cfg,
        MetalBlockWeights& bw,
        id<MTLBuffer> moe_in,
        int T,
        int E) {
        const int K = cfg.moe.num_experts_per_tok;
        encode_linear_bf16_f32(enc, T, moe_in, 0, bw.gate_w, d_router_logits, 0, E, cfg.dim);
        NcRouterParams rtp{
            (uint32_t)T, (uint32_t)E, (uint32_t)K, cfg.moe.routed_scale,
            bw.router_biases != nil ? 1u : 0u,
            cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit ? 1u : 0u
        };
        [enc setComputePipelineState:p_router];
        [enc setBuffer:d_router_logits offset:0 atIndex:0];
        [enc setBuffer:(bw.router_biases != nil ? bw.router_biases : dummy_buf) offset:0 atIndex:1];
        [enc setBuffer:d_moe_ids offset:0 atIndex:2];
        [enc setBuffer:d_moe_wts offset:0 atIndex:3];
        [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_linear(enc, T, moe_in, 0, bw.down_proj, d_h_lat, 0, false);
    }

    void run_moe_routed(
        __strong id<MTLCommandBuffer>& cb,
        __strong id<MTLComputeCommandEncoder>& enc,
        const NemoChonkConfig& cfg,
        MetalBlockWeights& bw,
        id<MTLBuffer> moe_in,
        int T,
        int e_count_override = -1,
        bool skip_router_and_down = false,
        bool skip_routed_norm_and_up = false) {
        const int E = (e_count_override > 0) ? e_count_override : cfg.moe.num_experts;
        const int K = cfg.moe.num_experts_per_tok;
        const int I = cfg.moe.expert_hidden_dim;
        const int D_lat = cfg.moe.expert_latent_dim;

        if (!skip_router_and_down) {
            encode_moe_router_and_down(enc, cfg, bw, moe_in, T, E);
        }

        const bool use_cold = (bw.cold_plan.n_cold > 0) && (bw.spec.moe_idx < cfg.num_moe_blocks);
        if (use_cold) {
            [enc endEncoding];
            commit_and_wait(cb);
            if (T > 4) {
                run_cold_moe_prefill(cfg, bw, T);
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                if (bw.has_exl3_experts()) {
                    Exl3MoeParams mp2{
                        (uint32_t)T, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I,
                        0u, (uint32_t)E, bw.exp_w2_stride_words, 0.0f
                    };
                    [enc setComputePipelineState:p_exl3_moe_down_bf16];
                    [enc setBuffer:d_moe_pair_out offset:0 atIndex:0];
                    [enc setBuffer:d_moe_ids offset:0 atIndex:1];
                    [enc setBuffer:d_moe_wts offset:0 atIndex:2];
                    [enc setBuffer:d_y_lat offset:0 atIndex:3];
                    [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake((uint32_t)D_lat, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>((uint32_t)D_lat, 256u), 1, 1)];
                } else {
                    NcMoeW2Params rp2{(uint32_t)T, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I};
                    [enc setComputePipelineState:p_moe_reduce];
                    [enc setBuffer:d_moe_pair_out offset:0 atIndex:0];
                    [enc setBuffer:d_y_lat offset:0 atIndex:1];
                    [enc setBytes:&rp2 length:sizeof(rp2) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((D_lat + 255) / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                const int vram_slots = bw.cold_plan.n_hot + bw.cold_plan.n_dyn_slots;
                int t0 = 0;
                while (t0 < T) {
                    int t_sub = std::min(4, T - t0);
                    if (!resolve_cold_slots(bw, t0, t_sub, K)) {
                        t_sub = 1;
                        resolve_cold_slots(bw, t0, 1, K);
                    }
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];

                    if (bw.has_exl3_experts()) {
                        const int I_use = bw.exp_max_inter > 0u ? (int)bw.exp_max_inter : I;
                        Exl3MoeParams mp1{
                            (uint32_t)t_sub, (uint32_t)K, (uint32_t)I_use, (uint32_t)D_lat,
                            0u, (uint32_t)vram_slots, bw.exp_w1_stride_words, cfg.clamped_relu2_scale
                        };
                        [enc setComputePipelineState:p_exl3_moe_pre_bf16];
                        [enc setBuffer:d_h_lat offset:(size_t)t0 * (size_t)D_lat * 2u atIndex:0];
                        [enc setBuffer:bw.exp_w1_suh offset:0 atIndex:1];
                        [enc setBuffer:d_moe_slot_ids offset:(size_t)t0 * (size_t)K * 4u atIndex:2];
                        [enc setBuffer:b_exl3_xh offset:0 atIndex:3];
                        [enc setBytes:&mp1 length:sizeof(mp1) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)D_lat / 128u, (uint32_t)(t_sub * K), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_w1_var : (bw.exp_w1_mixed ? p_exl3_moe_w1_mixed : ensure_exl3_pso(bw.exp_w1_bits_x2).moe_w1))];
                        [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                        [enc setBuffer:bw.exp_w1_trellis offset:0 atIndex:1];
                        [enc setBuffer:bw.exp_w1_svh offset:0 atIndex:2];
                        [enc setBuffer:d_moe_slot_ids offset:(size_t)t0 * (size_t)K * 4u atIndex:3];
                        [enc setBuffer:b_exl3_moe_inter offset:0 atIndex:4];
                        [enc setBytes:&mp1 length:sizeof(mp1) atIndex:5];
                        if (bw.exp_w1_mixed) {
                            [enc setBuffer:bw.exp_w1_bits_buf offset:0 atIndex:6];
                            [enc setBuffer:bw.exp_w1_off_buf offset:0 atIndex:7];
                        }
                        if (bw.exp_var_inter) {
                            [enc setBuffer:bw.exp_inter_buf offset:0 atIndex:8];
                            [enc setBuffer:bw.exp_inter_off_buf offset:0 atIndex:9];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)I_use + 127u) / 128u, (uint32_t)(t_sub * K), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        Exl3MoeParams mp2{
                            (uint32_t)t_sub, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I_use,
                            0u, (uint32_t)vram_slots, bw.exp_w2_stride_words, 0.0f
                        };
                        [enc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_slot_pre_var : p_exl3_moe_slot_pre)];
                        [enc setBuffer:b_exl3_moe_inter offset:0 atIndex:0];
                        [enc setBuffer:bw.exp_w2_suh offset:0 atIndex:1];
                        [enc setBuffer:d_moe_slot_ids offset:(size_t)t0 * (size_t)K * 4u atIndex:2];
                        [enc setBuffer:b_exl3_xh offset:0 atIndex:3];
                        [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                        if (bw.exp_var_inter) {
                            [enc setBuffer:bw.exp_inter_buf offset:0 atIndex:5];
                            [enc setBuffer:bw.exp_inter_off_buf offset:0 atIndex:6];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)I_use / 128u, (uint32_t)(t_sub * K), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_w2_var : (bw.exp_w2_mixed ? p_exl3_moe_w2_mixed : ensure_exl3_pso(bw.exp_w2_bits_x2).moe_w2))];
                        [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                        [enc setBuffer:bw.exp_w2_trellis offset:0 atIndex:1];
                        [enc setBuffer:bw.exp_w2_svh offset:0 atIndex:2];
                        [enc setBuffer:d_moe_slot_ids offset:(size_t)t0 * (size_t)K * 4u atIndex:3];
                        [enc setBuffer:d_moe_pair_out offset:0 atIndex:4];
                        [enc setBytes:&mp2 length:sizeof(mp2) atIndex:5];
                        if (bw.exp_w2_mixed) {
                            [enc setBuffer:bw.exp_w2_bits_buf offset:0 atIndex:6];
                            [enc setBuffer:bw.exp_w2_off_buf offset:0 atIndex:7];
                        }
                        if (bw.exp_var_inter) {
                            [enc setBuffer:bw.exp_inter_buf offset:0 atIndex:8];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)D_lat + 127u) / 128u, (uint32_t)(t_sub * K), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:p_exl3_moe_down_bf16];
                        [enc setBuffer:d_moe_pair_out offset:0 atIndex:0];
                        [enc setBuffer:d_moe_slot_ids offset:(size_t)t0 * (size_t)K * 4u atIndex:1];
                        [enc setBuffer:d_moe_wts offset:(size_t)t0 * (size_t)K * 4u atIndex:2];
                        [enc setBuffer:d_y_lat offset:(size_t)t0 * (size_t)D_lat * 2u atIndex:3];
                        [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake((uint32_t)D_lat, (uint32_t)t_sub, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>((uint32_t)D_lat, 256u), 1, 1)];
                    } else {
                        NcMoeW1Params w1p{(uint32_t)t_sub, (uint32_t)K, (uint32_t)I, (uint32_t)D_lat, cfg.clamped_relu2_scale};
                        [enc setComputePipelineState:p_moe_w1];
                        [enc setBuffer:d_h_lat offset:(size_t)t0 * (size_t)D_lat * 2u atIndex:0];
                        [enc setBuffer:d_moe_slot_ids offset:(size_t)t0 * (size_t)K * 4u atIndex:1];
                        [enc setBuffer:bw.exp_w1 offset:0 atIndex:2];
                        [enc setBuffer:bw.exp_w1_scale offset:0 atIndex:3];
                        [enc setBuffer:d_moe_inter offset:0 atIndex:4];
                        [enc setBytes:&w1p length:sizeof(w1p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((I + 15) / 16, K, t_sub) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        NcMoeW2Params w2p{(uint32_t)t_sub, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I};
                        [enc setComputePipelineState:p_moe_w2];
                        [enc setBuffer:d_moe_inter offset:0 atIndex:0];
                        [enc setBuffer:d_moe_slot_ids offset:(size_t)t0 * (size_t)K * 4u atIndex:1];
                        [enc setBuffer:d_moe_wts offset:(size_t)t0 * (size_t)K * 4u atIndex:2];
                        [enc setBuffer:bw.exp_w2 offset:0 atIndex:3];
                        [enc setBuffer:bw.exp_w2_scale offset:0 atIndex:4];
                        [enc setBuffer:d_y_lat offset:(size_t)t0 * (size_t)D_lat * 2u atIndex:5];
                        [enc setBytes:&w2p length:sizeof(w2p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(D_lat, t_sub, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    t0 += t_sub;
                    if (t0 < T) {
                        [enc endEncoding];
                        commit_and_wait(cb);
                    }
                }
            }
        } else if (bw.has_exl3_experts()) {
            const int I_use = bw.exp_max_inter > 0u ? (int)bw.exp_max_inter : I;
            Exl3MoeParams mp1{
                (uint32_t)T, (uint32_t)K, (uint32_t)I_use, (uint32_t)D_lat,
                0u, (uint32_t)E, bw.exp_w1_stride_words, cfg.clamped_relu2_scale
            };
            [enc setComputePipelineState:p_exl3_moe_pre_bf16];
            [enc setBuffer:d_h_lat offset:0 atIndex:0];
            [enc setBuffer:bw.exp_w1_suh offset:0 atIndex:1];
            [enc setBuffer:d_moe_ids offset:0 atIndex:2];
            [enc setBuffer:b_exl3_xh offset:0 atIndex:3];
            [enc setBytes:&mp1 length:sizeof(mp1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)D_lat / 128u, (uint32_t)(T * K), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (T == 1) {
                [enc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_w1_var : (bw.exp_w1_mixed ? p_exl3_moe_w1_mixed : ensure_exl3_pso(bw.exp_w1_bits_x2).moe_w1))];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [enc setBuffer:bw.exp_w1_trellis offset:0 atIndex:1];
                [enc setBuffer:bw.exp_w1_svh offset:0 atIndex:2];
                [enc setBuffer:d_moe_ids offset:0 atIndex:3];
                [enc setBuffer:b_exl3_moe_inter offset:0 atIndex:4];
                [enc setBytes:&mp1 length:sizeof(mp1) atIndex:5];
                if (bw.exp_w1_mixed) {
                    [enc setBuffer:bw.exp_w1_bits_buf offset:0 atIndex:6];
                    [enc setBuffer:bw.exp_w1_off_buf offset:0 atIndex:7];
                }
                if (bw.exp_var_inter) {
                    [enc setBuffer:bw.exp_inter_buf offset:0 atIndex:8];
                    [enc setBuffer:bw.exp_inter_off_buf offset:0 atIndex:9];
                }
                [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)I_use + 127u) / 128u, (uint32_t)(T * K), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                Exl3MoeParams mp2{
                    (uint32_t)T, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I_use,
                    0u, (uint32_t)E, bw.exp_w2_stride_words, 0.0f
                };
                [enc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_slot_pre_var : p_exl3_moe_slot_pre)];
                [enc setBuffer:b_exl3_moe_inter offset:0 atIndex:0];
                [enc setBuffer:bw.exp_w2_suh offset:0 atIndex:1];
                [enc setBuffer:d_moe_ids offset:0 atIndex:2];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:3];
                [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                if (bw.exp_var_inter) {
                    [enc setBuffer:bw.exp_inter_buf offset:0 atIndex:5];
                    [enc setBuffer:bw.exp_inter_off_buf offset:0 atIndex:6];
                }
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)I_use / 128u, (uint32_t)(T * K), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                const uint32_t sk2 = std::min<uint32_t>(8u, std::max<uint32_t>(1u, (uint32_t)I_use / 64u));
                Exl3MoeSplitKParams msk2{
                    (uint32_t)T, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I_use,
                    0u, (uint32_t)E, bw.exp_w2_stride_words, sk2, 0.0f
                };
                [enc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_w2_sk_var : (bw.exp_w2_mixed ? p_exl3_moe_w2_sk_mixed : ensure_exl3_pso(bw.exp_w2_bits_x2).moe_w2_splitk))];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [enc setBuffer:bw.exp_w2_trellis offset:0 atIndex:1];
                [enc setBuffer:d_moe_ids offset:0 atIndex:2];
                [enc setBuffer:b_exl3_yh offset:0 atIndex:3];
                [enc setBytes:&msk2 length:sizeof(msk2) atIndex:4];
                if (bw.exp_w2_mixed) {
                    [enc setBuffer:bw.exp_w2_bits_buf offset:0 atIndex:5];
                    [enc setBuffer:bw.exp_w2_off_buf offset:0 atIndex:6];
                }
                if (bw.exp_var_inter) {
                    [enc setBuffer:bw.exp_inter_buf offset:0 atIndex:7];
                }
                [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)D_lat / 16u + 3u) / 4u, (uint32_t)(T * K), sk2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_exl3_moe_w2_post_red];
                [enc setBuffer:b_exl3_yh offset:0 atIndex:0];
                [enc setBuffer:bw.exp_w2_svh offset:0 atIndex:1];
                [enc setBuffer:d_moe_ids offset:0 atIndex:2];
                [enc setBuffer:d_moe_wts offset:0 atIndex:3];
                [enc setBuffer:d_y_lat offset:0 atIndex:4];
                [enc setBytes:&msk2 length:sizeof(msk2) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)D_lat / 128u, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                const int max_act = std::min(E, T * K);
                NcMoeGroupSortParams sp{(uint32_t)T, (uint32_t)K, (uint32_t)E};
                [enc setComputePipelineState:p_moe_sort];
                [enc setBuffer:d_moe_ids offset:0 atIndex:0];
                [enc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
                [enc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
                [enc setBuffer:d_moe_active_exps offset:0 atIndex:3];
                [enc setBuffer:d_moe_active_count offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const bool use_large = (T >= 16);
                Exl3MoeGroupedParams gp1{
                    (uint32_t)T, (uint32_t)K, (uint32_t)E, (uint32_t)I_use, (uint32_t)D_lat,
                    bw.exp_w1_stride_words, cfg.clamped_relu2_scale
                };
                id<MTLComputePipelineState> pw1 = bw.exp_var_inter
                    ? (use_large ? p_exl3_moe_w1_grp_var : p_exl3_moe_w1_grp_sm_var)
                    : (bw.exp_w1_mixed
                        ? (use_large ? p_exl3_moe_w1_grp_mixed : p_exl3_moe_w1_grp_sm_mixed)
                        : (use_large ? ensure_exl3_pso(bw.exp_w1_bits_x2).moe_w1_grp : ensure_exl3_pso(bw.exp_w1_bits_x2).moe_w1_grp_sm));
                [enc setComputePipelineState:pw1];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [enc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
                [enc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
                [enc setBuffer:d_moe_active_exps offset:0 atIndex:3];
                [enc setBuffer:d_moe_active_count offset:0 atIndex:4];
                [enc setBuffer:bw.exp_w1_trellis offset:0 atIndex:5];
                [enc setBuffer:bw.exp_w1_svh offset:0 atIndex:6];
                [enc setBuffer:b_exl3_moe_inter offset:0 atIndex:7];
                [enc setBytes:&gp1 length:sizeof(gp1) atIndex:8];
                if (bw.exp_w1_mixed) {
                    [enc setBuffer:bw.exp_w1_bits_buf offset:0 atIndex:9];
                    [enc setBuffer:bw.exp_w1_off_buf offset:0 atIndex:10];
                }
                if (bw.exp_var_inter) {
                    [enc setBuffer:bw.exp_inter_buf offset:0 atIndex:11];
                    [enc setBuffer:bw.exp_inter_off_buf offset:0 atIndex:12];
                }
                [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)I_use + 127u) / 128u, (uint32_t)max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                Exl3MoeParams mp2{
                    (uint32_t)T, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I_use,
                    0u, (uint32_t)E, bw.exp_w2_stride_words, 0.0f
                };
                [enc setComputePipelineState:(bw.exp_var_inter ? p_exl3_moe_slot_pre_var : p_exl3_moe_slot_pre)];
                [enc setBuffer:b_exl3_moe_inter offset:0 atIndex:0];
                [enc setBuffer:bw.exp_w2_suh offset:0 atIndex:1];
                [enc setBuffer:d_moe_ids offset:0 atIndex:2];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:3];
                [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                if (bw.exp_var_inter) {
                    [enc setBuffer:bw.exp_inter_buf offset:0 atIndex:5];
                    [enc setBuffer:bw.exp_inter_off_buf offset:0 atIndex:6];
                }
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)I_use / 128u, (uint32_t)(T * K), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                Exl3MoeGroupedParams gp2{
                    (uint32_t)T, (uint32_t)K, (uint32_t)E, (uint32_t)D_lat, (uint32_t)I_use,
                    bw.exp_w2_stride_words, 0.0f
                };
                id<MTLComputePipelineState> pw2 = bw.exp_var_inter
                    ? (use_large ? p_exl3_moe_w2_grp_var : p_exl3_moe_w2_grp_sm_var)
                    : (bw.exp_w2_mixed
                        ? (use_large ? p_exl3_moe_w2_grp_mixed : p_exl3_moe_w2_grp_sm_mixed)
                        : (use_large ? ensure_exl3_pso(bw.exp_w2_bits_x2).moe_w2_grp : ensure_exl3_pso(bw.exp_w2_bits_x2).moe_w2_grp_sm));
                [enc setComputePipelineState:pw2];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [enc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
                [enc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
                [enc setBuffer:d_moe_active_exps offset:0 atIndex:3];
                [enc setBuffer:d_moe_active_count offset:0 atIndex:4];
                [enc setBuffer:bw.exp_w2_trellis offset:0 atIndex:5];
                [enc setBuffer:bw.exp_w2_svh offset:0 atIndex:6];
                [enc setBuffer:d_moe_pair_out offset:0 atIndex:7];
                [enc setBytes:&gp2 length:sizeof(gp2) atIndex:8];
                if (bw.exp_w2_mixed) {
                    [enc setBuffer:bw.exp_w2_bits_buf offset:0 atIndex:9];
                    [enc setBuffer:bw.exp_w2_off_buf offset:0 atIndex:10];
                }
                if (bw.exp_var_inter) {
                    [enc setBuffer:bw.exp_inter_buf offset:0 atIndex:11];
                }
                [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)D_lat + 127u) / 128u, (uint32_t)max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_exl3_moe_down_bf16];
                [enc setBuffer:d_moe_pair_out offset:0 atIndex:0];
                [enc setBuffer:d_moe_ids offset:0 atIndex:1];
                [enc setBuffer:d_moe_wts offset:0 atIndex:2];
                [enc setBuffer:d_y_lat offset:0 atIndex:3];
                [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                [enc dispatchThreads:MTLSizeMake((uint32_t)D_lat, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>((uint32_t)D_lat, 256u), 1, 1)];
            }
        } else if (T >= 16) {
            const int max_act = std::min(E, T * K);
            NcMoeGroupSortParams sp{(uint32_t)T, (uint32_t)K, (uint32_t)E};
            [enc setComputePipelineState:p_moe_sort];
            [enc setBuffer:d_moe_ids offset:0 atIndex:0];
            [enc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
            [enc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
            [enc setBuffer:d_moe_active_exps offset:0 atIndex:3];
            [enc setBuffer:d_moe_active_count offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            NcMoeGroupedW1Params w1p{(uint32_t)T, (uint32_t)K, (uint32_t)E, (uint32_t)I, (uint32_t)D_lat, cfg.clamped_relu2_scale};
            [enc setComputePipelineState:p_moe_w1_grp];
            [enc setBuffer:d_h_lat offset:0 atIndex:0];
            [enc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
            [enc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
            [enc setBuffer:d_moe_active_exps offset:0 atIndex:3];
            [enc setBuffer:d_moe_active_count offset:0 atIndex:4];
            [enc setBuffer:bw.exp_w1 offset:0 atIndex:5];
            [enc setBuffer:bw.exp_w1_scale offset:0 atIndex:6];
            [enc setBuffer:d_moe_inter offset:0 atIndex:7];
            [enc setBytes:&w1p length:sizeof(w1p) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((I + 63) / 64, max_act, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            NcMoeGroupedW2Params w2p{(uint32_t)T, (uint32_t)K, (uint32_t)E, (uint32_t)D_lat, (uint32_t)I};
            [enc setComputePipelineState:p_moe_w2_grp];
            [enc setBuffer:d_moe_inter offset:0 atIndex:0];
            [enc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
            [enc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
            [enc setBuffer:d_moe_active_exps offset:0 atIndex:3];
            [enc setBuffer:d_moe_active_count offset:0 atIndex:4];
            [enc setBuffer:d_moe_wts offset:0 atIndex:5];
            [enc setBuffer:bw.exp_w2 offset:0 atIndex:6];
            [enc setBuffer:bw.exp_w2_scale offset:0 atIndex:7];
            [enc setBuffer:d_moe_pair_out offset:0 atIndex:8];
            [enc setBytes:&w2p length:sizeof(w2p) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((D_lat + 63) / 64, max_act, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            NcMoeW2Params rp2{(uint32_t)T, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I};
            [enc setComputePipelineState:p_moe_reduce];
            [enc setBuffer:d_moe_pair_out offset:0 atIndex:0];
            [enc setBuffer:d_y_lat offset:0 atIndex:1];
            [enc setBytes:&rp2 length:sizeof(rp2) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((D_lat + 255) / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (T >= 2) {
            const int max_act = std::min(E, T * K);
            NcMoeGroupSortParams sp{(uint32_t)T, (uint32_t)K, (uint32_t)E};
            [enc setComputePipelineState:p_moe_sort];
            [enc setBuffer:d_moe_ids offset:0 atIndex:0];
            [enc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
            [enc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
            [enc setBuffer:d_moe_active_exps offset:0 atIndex:3];
            [enc setBuffer:d_moe_active_count offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            NcMoeGroupedW1Params w1p{(uint32_t)T, (uint32_t)K, (uint32_t)E, (uint32_t)I, (uint32_t)D_lat, cfg.clamped_relu2_scale};
            [enc setComputePipelineState:p_moe_w1_grp_sm];
            [enc setBuffer:d_h_lat offset:0 atIndex:0];
            [enc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
            [enc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
            [enc setBuffer:d_moe_active_exps offset:0 atIndex:3];
            [enc setBuffer:d_moe_active_count offset:0 atIndex:4];
            [enc setBuffer:bw.exp_w1 offset:0 atIndex:5];
            [enc setBuffer:bw.exp_w1_scale offset:0 atIndex:6];
            [enc setBuffer:d_moe_inter offset:0 atIndex:7];
            [enc setBytes:&w1p length:sizeof(w1p) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((I + 15) / 16, max_act, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            NcMoeGroupedW2Params w2p{(uint32_t)T, (uint32_t)K, (uint32_t)E, (uint32_t)D_lat, (uint32_t)I};
            [enc setComputePipelineState:p_moe_w2_grp_sm];
            [enc setBuffer:d_moe_inter offset:0 atIndex:0];
            [enc setBuffer:d_moe_exp_offsets offset:0 atIndex:1];
            [enc setBuffer:d_moe_sorted_pairs offset:0 atIndex:2];
            [enc setBuffer:d_moe_active_exps offset:0 atIndex:3];
            [enc setBuffer:d_moe_active_count offset:0 atIndex:4];
            [enc setBuffer:d_moe_wts offset:0 atIndex:5];
            [enc setBuffer:bw.exp_w2 offset:0 atIndex:6];
            [enc setBuffer:bw.exp_w2_scale offset:0 atIndex:7];
            [enc setBuffer:d_moe_pair_out offset:0 atIndex:8];
            [enc setBytes:&w2p length:sizeof(w2p) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((D_lat + 15) / 16, max_act, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            NcMoeW2Params rp2{(uint32_t)T, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I};
            [enc setComputePipelineState:p_moe_reduce];
            [enc setBuffer:d_moe_pair_out offset:0 atIndex:0];
            [enc setBuffer:d_y_lat offset:0 atIndex:1];
            [enc setBytes:&rp2 length:sizeof(rp2) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((D_lat + 255) / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            NcMoeW1Params w1p{(uint32_t)T, (uint32_t)K, (uint32_t)I, (uint32_t)D_lat, cfg.clamped_relu2_scale};
            [enc setComputePipelineState:p_moe_w1];
            [enc setBuffer:d_h_lat offset:0 atIndex:0];
            [enc setBuffer:d_moe_ids offset:0 atIndex:1];
            [enc setBuffer:bw.exp_w1 offset:0 atIndex:2];
            [enc setBuffer:bw.exp_w1_scale offset:0 atIndex:3];
            [enc setBuffer:d_moe_inter offset:0 atIndex:4];
            [enc setBytes:&w1p length:sizeof(w1p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((I + 15) / 16, K, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            NcMoeW2Params w2p{(uint32_t)T, (uint32_t)K, (uint32_t)D_lat, (uint32_t)I};
            [enc setComputePipelineState:p_moe_w2];
            [enc setBuffer:d_moe_inter offset:0 atIndex:0];
            [enc setBuffer:d_moe_ids offset:0 atIndex:1];
            [enc setBuffer:d_moe_wts offset:0 atIndex:2];
            [enc setBuffer:bw.exp_w2 offset:0 atIndex:3];
            [enc setBuffer:bw.exp_w2_scale offset:0 atIndex:4];
            [enc setBuffer:d_y_lat offset:0 atIndex:5];
            [enc setBytes:&w2p length:sizeof(w2p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D_lat, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (!skip_routed_norm_and_up) {
            encode_rmsnorm(enc, d_y_lat, 0, bw.routed_norm, d_y_lat_normed, 0, T, D_lat, cfg.norm_eps);
            encode_linear(enc, T, d_y_lat_normed, 0, bw.up_proj, d_ffn_out, 0, false);
        }
    }

    void encode_dsa_mixer(
        id<MTLComputeCommandEncoder> enc,
        const NemoChonkConfig& cfg,
        const MetalBlockWeights& bw,
        id<MTLBuffer> idx_k_cache, size_t idx_off,
        id<MTLBuffer> kv_cache, size_t kv_off,
        int T, int start_pos, int max_seq_len, int max_pos_for_score,
        bool is_batch,
        int idx_n_heads, int idx_head_dim, int idx_topk, float idx_norm_eps,
        id<MTLBuffer> d_pos_buf = nil, size_t d_pos_off = 0u) {
        const uint32_t use_dpos = (!is_batch && d_pos_buf != nil) ? 1u : 0u;
        id<MTLBuffer> pos_buf = is_batch ? d_batch_pos : (use_dpos ? d_pos_buf : dummy_buf);
        size_t pos_off = is_batch ? 0u : (use_dpos ? d_pos_off : 0u);
        if (bw.spec.dsa_sharing == NemoChonkDsaSharing::Full) {
            NcLayerNormParams lnp{(uint32_t)T, (uint32_t)cfg.dim, idx_norm_eps};
            [enc setComputePipelineState:p_layernorm];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:bw.idx_q_norm_w offset:0 atIndex:1];
            [enc setBuffer:bw.idx_q_norm_b offset:0 atIndex:2];
            [enc setBuffer:d_idx_qin offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear(enc, T, d_idx_qin, 0, bw.idx_wq_b, d_idx_q, 0, false);
            encode_linear(enc, T, d_norm, 0, bw.idx_wk, d_idx_k, 0, false);
            encode_linear(enc, T, d_norm, 0, bw.idx_weights_proj, d_idx_w, 0, false);

            float w_scale = 1.0f / std::sqrt((float)idx_head_dim * (float)idx_n_heads);
            NcIdxQParams iqp{(uint32_t)T, (uint32_t)idx_n_heads, (uint32_t)idx_head_dim, w_scale, 1e-10f};
            [enc setComputePipelineState:p_idx_q];
            [enc setBuffer:d_idx_q offset:0 atIndex:0];
            [enc setBuffer:d_idx_w offset:0 atIndex:1];
            [enc setBuffer:d_idx_q_fp8 offset:0 atIndex:2];
            [enc setBuffer:d_idx_w_scaled offset:0 atIndex:3];
            [enc setBytes:&iqp length:sizeof(iqp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, idx_n_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            NcIdxKParams ikp{
                (uint32_t)T, (uint32_t)start_pos, use_dpos, is_batch ? 1u : 0u,
                (uint32_t)idx_head_dim, (uint32_t)idx_cache_slot_bytes, idx_norm_eps, 1e-10f
            };
            [enc setComputePipelineState:p_idx_k];
            [enc setBuffer:d_idx_k offset:0 atIndex:0];
            [enc setBuffer:bw.idx_k_norm_w offset:0 atIndex:1];
            [enc setBuffer:bw.idx_k_norm_b offset:0 atIndex:2];
            [enc setBuffer:idx_k_cache offset:idx_off atIndex:3];
            [enc setBuffer:pos_buf offset:pos_off atIndex:4];
            [enc setBuffer:(is_batch ? d_batch_slots : dummy_buf) offset:0 atIndex:5];
            [enc setBytes:&ikp length:sizeof(ikp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (max_pos_for_score > idx_topk) {
                NcIdxScoreParams scp{
                    (uint32_t)T, (uint32_t)start_pos, use_dpos, is_batch ? 1u : 0u,
                    (uint32_t)idx_n_heads, (uint32_t)idx_head_dim, (uint32_t)idx_topk,
                    (uint32_t)max_seq_len, (uint32_t)idx_cache_slot_bytes
                };
                [enc setComputePipelineState:p_idx_score];
                [enc setBuffer:d_idx_q_fp8 offset:0 atIndex:0];
                [enc setBuffer:d_idx_w_scaled offset:0 atIndex:1];
                [enc setBuffer:idx_k_cache offset:idx_off atIndex:2];
                [enc setBuffer:d_idx_scores offset:0 atIndex:3];
                [enc setBuffer:pos_buf offset:pos_off atIndex:4];
                [enc setBuffer:(is_batch ? d_batch_slots : dummy_buf) offset:0 atIndex:5];
                [enc setBytes:&scp length:sizeof(scp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((max_pos_for_score + 127) / 128, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            NcIdxTopkParams tkp{
                (uint32_t)T, (uint32_t)start_pos, use_dpos, is_batch ? 1u : 0u,
                (uint32_t)idx_topk, (uint32_t)max_seq_len
            };
            [enc setComputePipelineState:p_idx_topk];
            [enc setBuffer:d_idx_scores offset:0 atIndex:0];
            [enc setBuffer:d_topk_indices offset:0 atIndex:1];
            [enc setBuffer:pos_buf offset:pos_off atIndex:2];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        id<MTLBuffer> q_buf = d_qkvg;
        size_t q_off = 0;
        id<MTLBuffer> k_buf = d_qkvg;
        size_t k_off = (size_t)q_dim * 2u;
        id<MTLBuffer> v_buf = d_qkvg;
        size_t v_off = (size_t)(q_dim + kv_dim) * 2u;
        if (bw.qkv.rows > 0) {
            encode_linear(enc, T, d_norm, 0, bw.qkv, d_qkvg, 0, false);
            if (T > 1) {
                int total = q_dim + 2 * kv_dim;
                NcSplitQkvParams sp{(uint32_t)T, (uint32_t)q_dim, (uint32_t)kv_dim, (uint32_t)kv_dim};
                [enc setComputePipelineState:p_split_qkv];
                [enc setBuffer:d_qkvg offset:0 atIndex:0];
                [enc setBuffer:d_q offset:0 atIndex:1];
                [enc setBuffer:d_k offset:0 atIndex:2];
                [enc setBuffer:d_v offset:0 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((total + 255) / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                q_buf = d_q; q_off = 0;
                k_buf = d_k; k_off = 0;
                v_buf = d_v; v_off = 0;
            }
        } else {
            encode_linear(enc, T, d_norm, 0, bw.wq, d_q, 0, false);
            encode_linear(enc, T, d_norm, 0, bw.wk, d_k, 0, false);
            encode_linear(enc, T, d_norm, 0, bw.wv, d_v, 0, false);
            q_buf = d_q; q_off = 0;
            k_buf = d_k; k_off = 0;
            v_buf = d_v; v_off = 0;
        }

        NcKvWriteParams kvp{
            (uint32_t)T, (uint32_t)start_pos, use_dpos, is_batch ? 1u : 0u,
            (uint32_t)cfg.head_dim, (uint32_t)kv_cache_slot_bytes, 0.0f
        };
        [enc setComputePipelineState:p_kv_write];
        [enc setBuffer:k_buf offset:k_off atIndex:0];
        [enc setBuffer:v_buf offset:v_off atIndex:1];
        [enc setBuffer:kv_cache offset:kv_off atIndex:2];
        [enc setBuffer:pos_buf offset:pos_off atIndex:3];
        [enc setBuffer:(is_batch ? d_batch_slots : dummy_buf) offset:0 atIndex:4];
        [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
        if (T <= kMaxVerifyT && idx_topk >= 512 && cfg.head_dim == 256 &&
            p_sparse_mqa_sk != nil && p_sparse_mqa_red != nil && d_mqa_part_o != nil && d_mqa_part_ml != nil) {
            const uint32_t mqa_splits = 8u;
            NcSparseMqaSplitParams atp{
                (uint32_t)T, (uint32_t)cfg.n_heads, (uint32_t)cfg.head_dim, (uint32_t)idx_topk,
                is_batch ? 1u : 0u, (uint32_t)kv_cache_slot_bytes, attn_scale, mqa_splits
            };
            [enc setComputePipelineState:p_sparse_mqa_sk];
            [enc setBuffer:q_buf offset:q_off atIndex:0];
            [enc setBuffer:kv_cache offset:kv_off atIndex:1];
            [enc setBuffer:d_topk_indices offset:0 atIndex:2];
            [enc setBuffer:d_mqa_part_o offset:0 atIndex:3];
            [enc setBuffer:d_mqa_part_ml offset:0 atIndex:4];
            [enc setBuffer:(is_batch ? d_batch_slots : dummy_buf) offset:0 atIndex:5];
            [enc setBytes:&atp length:sizeof(atp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(mqa_splits, (uint32_t)T, ((uint32_t)cfg.n_heads + 15u) / 16u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_sparse_mqa_red];
            [enc setBuffer:d_mqa_part_o offset:0 atIndex:0];
            [enc setBuffer:d_mqa_part_ml offset:0 atIndex:1];
            [enc setBuffer:d_attn_out offset:0 atIndex:2];
            [enc setBytes:&atp length:sizeof(atp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)cfg.n_heads, (uint32_t)T, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            NcSparseMqaParams atp{
                (uint32_t)T, (uint32_t)cfg.n_heads, (uint32_t)cfg.head_dim, (uint32_t)idx_topk,
                is_batch ? 1u : 0u, (uint32_t)kv_cache_slot_bytes, attn_scale
            };
            [enc setComputePipelineState:p_sparse_mqa];
            [enc setBuffer:q_buf offset:q_off atIndex:0];
            [enc setBuffer:kv_cache offset:kv_off atIndex:1];
            [enc setBuffer:d_topk_indices offset:0 atIndex:2];
            [enc setBuffer:d_attn_out offset:0 atIndex:3];
            [enc setBuffer:(is_batch ? d_batch_slots : dummy_buf) offset:0 atIndex:4];
            [enc setBytes:&atp length:sizeof(atp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        encode_linear(enc, T, d_attn_out, 0, bw.wo, d_mixer_out, 0, false);
    }

    void encode_mtp_kv_commit(
        id<MTLComputeCommandEncoder> enc,
        const NemoChonkConfig& cfg,
        int T, int mtp_pos,
        id<MTLBuffer> tok_buf, size_t tok_off,
        id<MTLBuffer> prev_h_buf, size_t prev_h_off,
        int slot_id,
        id<MTLBuffer> d_pos_buf = nil, size_t d_pos_off = 0u) {
        if (!mtp.loaded || T <= 0) return;
        const int D = cfg.dim;
        const float eps = cfg.norm_eps;
        auto& ml = mtp.layer;
        const uint32_t use_dpos = (d_pos_buf != nil) ? 1u : 0u;
        id<MTLBuffer> pos_buf = use_dpos ? d_pos_buf : dummy_buf;
        size_t pos_off = use_dpos ? d_pos_off : 0u;

        NcEmbedRowsParams erp{(uint32_t)T, (uint32_t)D};
        [enc setComputePipelineState:p_embed_rows];
        [enc setBuffer:tok_buf offset:tok_off atIndex:0];
        [enc setBuffer:tok_embeddings offset:0 atIndex:1];
        [enc setBuffer:d_mtp_e offset:0 atIndex:2];
        [enc setBytes:&erp length:sizeof(erp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_rmsnorm(enc, d_mtp_e, 0, mtp.norm_e, d_sc_norm, 0, T, D, eps);
        encode_rmsnorm(enc, prev_h_buf, prev_h_off, mtp.norm_h, d_norm, 0, T, D, eps);

        NcConcatParams cp{(uint32_t)T, (uint32_t)D};
        [enc setComputePipelineState:p_concat_2d];
        [enc setBuffer:d_sc_norm offset:0 atIndex:0];
        [enc setBuffer:d_norm offset:0 atIndex:1];
        [enc setBuffer:d_mtp_eh offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_linear(enc, T, d_mtp_eh, 0, mtp.mtp_linear, d_mtp_res, 0, false);
        encode_rmsnorm(enc, d_mtp_res, 0, ml.attn_norm, d_norm, 0, T, D, eps);

        encode_linear(enc, T, d_norm, 0, ml.idx_wk, d_idx_k, 0, false);
        NcIdxKParams ikp{
            (uint32_t)T, (uint32_t)mtp_pos, use_dpos, 0u,
            (uint32_t)cfg.mtp.dsa_head_dim, (uint32_t)idx_cache_slot_bytes, cfg.mtp.dsa_norm_eps, 1e-10f
        };
        [enc setComputePipelineState:p_idx_k];
        [enc setBuffer:d_idx_k offset:0 atIndex:0];
        [enc setBuffer:ml.idx_k_norm_w offset:0 atIndex:1];
        [enc setBuffer:ml.idx_k_norm_b offset:0 atIndex:2];
        [enc setBuffer:mtp_idx_k_cache offset:(size_t)slot_id * idx_cache_slot_bytes atIndex:3];
        [enc setBuffer:pos_buf offset:pos_off atIndex:4];
        [enc setBuffer:dummy_buf offset:0 atIndex:5];
        [enc setBytes:&ikp length:sizeof(ikp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        id<MTLBuffer> k_buf = d_k;
        size_t k_off = 0u;
        id<MTLBuffer> v_buf = d_v;
        size_t v_off = 0u;
        if (ml.qkv.rows > 0) {
            encode_linear(enc, T, d_norm, 0, ml.qkv, d_qkvg, 0, false);
            if (T > 1) {
                int total = q_dim + 2 * kv_dim;
                NcSplitQkvParams sp{(uint32_t)T, (uint32_t)q_dim, (uint32_t)kv_dim, (uint32_t)kv_dim};
                [enc setComputePipelineState:p_split_qkv];
                [enc setBuffer:d_qkvg offset:0 atIndex:0];
                [enc setBuffer:d_q offset:0 atIndex:1];
                [enc setBuffer:d_k offset:0 atIndex:2];
                [enc setBuffer:d_v offset:0 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((total + 255) / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                k_buf = d_qkvg; k_off = (size_t)q_dim * 2u;
                v_buf = d_qkvg; v_off = (size_t)(q_dim + kv_dim) * 2u;
            }
        } else {
            encode_linear(enc, T, d_norm, 0, ml.wk, d_k, 0, false);
            encode_linear(enc, T, d_norm, 0, ml.wv, d_v, 0, false);
        }

        NcKvWriteParams kvp{
            (uint32_t)T, (uint32_t)mtp_pos, use_dpos, 0u,
            (uint32_t)cfg.head_dim, (uint32_t)kv_cache_slot_bytes, 0.0f
        };
        [enc setComputePipelineState:p_kv_write];
        [enc setBuffer:k_buf offset:k_off atIndex:0];
        [enc setBuffer:v_buf offset:v_off atIndex:1];
        [enc setBuffer:mtp_kv_cache offset:(size_t)slot_id * kv_cache_slot_bytes atIndex:2];
        [enc setBuffer:pos_buf offset:pos_off atIndex:3];
        [enc setBuffer:dummy_buf offset:0 atIndex:4];
        [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void encode_mtp_step(
        __strong id<MTLCommandBuffer>& cb,
        __strong id<MTLComputeCommandEncoder>& enc,
        const NemoChonkConfig& cfg,
        int max_seq_len,
        int T, int mtp_pos,
        id<MTLBuffer> tok_buf, size_t tok_off,
        id<MTLBuffer> prev_h_buf, size_t prev_h_off,
        id<MTLBuffer> out_h_buf, size_t out_h_off,
        id<MTLBuffer> out_tok_buf, size_t out_tok_off,
        int slot_id,
        id<MTLBuffer> d_pos_buf = nil, size_t d_pos_off = 0u,
        int max_pos_override = -1) {
        if (!mtp.loaded || T <= 0) return;
        const int D = cfg.dim;
        const float eps = cfg.norm_eps;
        auto& ml = mtp.layer;

        NcEmbedRowsParams erp{(uint32_t)T, (uint32_t)D};
        [enc setComputePipelineState:p_embed_rows];
        [enc setBuffer:tok_buf offset:tok_off atIndex:0];
        [enc setBuffer:tok_embeddings offset:0 atIndex:1];
        [enc setBuffer:d_mtp_e offset:0 atIndex:2];
        [enc setBytes:&erp length:sizeof(erp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_rmsnorm(enc, d_mtp_e, 0, mtp.norm_e, d_sc_norm, 0, T, D, eps);
        encode_rmsnorm(enc, prev_h_buf, prev_h_off, mtp.norm_h, d_norm, 0, T, D, eps);

        NcConcatParams cp{(uint32_t)T, (uint32_t)D};
        [enc setComputePipelineState:p_concat_2d];
        [enc setBuffer:d_sc_norm offset:0 atIndex:0];
        [enc setBuffer:d_norm offset:0 atIndex:1];
        [enc setBuffer:d_mtp_eh offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_linear(enc, T, d_mtp_eh, 0, mtp.mtp_linear, d_mtp_res, 0, false);

        encode_rmsnorm(enc, d_mtp_res, 0, ml.attn_norm, d_norm, 0, T, D, eps);
        if (ml.sc_norm != nil) {
            encode_rmsnorm(enc, d_mtp_res, 0, ml.sc_norm, d_sc_norm, 0, T, D, eps);
        }

        const int score_max_pos = (max_pos_override > 0) ? max_pos_override : (mtp_pos + T);
        encode_dsa_mixer(
            enc, cfg, ml,
            mtp_idx_k_cache, (size_t)slot_id * idx_cache_slot_bytes,
            mtp_kv_cache, (size_t)slot_id * kv_cache_slot_bytes,
            T, mtp_pos, max_seq_len, score_max_pos, false,
            cfg.mtp.dsa_n_heads, cfg.mtp.dsa_head_dim, cfg.mtp.dsa_topk, cfg.mtp.dsa_norm_eps,
            d_pos_buf, d_pos_off);

        NcResAddParams rap{(uint32_t)(T * D), 0u};
        [enc setComputePipelineState:p_res_add];
        [enc setBuffer:d_mtp_res offset:0 atIndex:0];
        [enc setBuffer:d_mixer_out offset:0 atIndex:1];
        [enc setBuffer:dummy_buf offset:0 atIndex:2];
        [enc setBytes:&rap length:sizeof(rap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((T * D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_rmsnorm(enc, d_mtp_res, 0, ml.ffn_norm, d_norm, 0, T, D, eps);
        encode_linear(enc, T, d_norm, 0, ml.shared_w1, d_dense_inter, 0, false, cfg.clamped_relu2_scale);
        encode_linear(enc, T, d_dense_inter, 0, ml.shared_w2, d_shared_out, 0, false);

        id<MTLBuffer> moe_in = (ml.sc_norm != nil) ? d_sc_norm : d_norm;
        run_moe_routed(cb, enc, cfg, ml, moe_in, T, mtp.num_experts);

        NcResAddParams rap2{(uint32_t)(T * D), 1u};
        [enc setComputePipelineState:p_res_add];
        [enc setBuffer:d_mtp_res offset:0 atIndex:0];
        [enc setBuffer:d_ffn_out offset:0 atIndex:1];
        [enc setBuffer:d_shared_out offset:0 atIndex:2];
        [enc setBytes:&rap2 length:sizeof(rap2) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((T * D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (out_h_buf != nil) {
            encode_rmsnorm(enc, d_mtp_res, 0, mtp.norm_out, out_h_buf, out_h_off, T, D, eps);
        }
        if (out_tok_buf != nil && out_h_buf != nil) {
            encode_mtp_draft_lm_head(enc, cfg, out_h_buf, out_h_off, out_tok_buf, out_tok_off);
        }
    }

    void encode_mtp_draft_lm_head(
        id<MTLComputeCommandEncoder> enc,
        const NemoChonkConfig& cfg,
        id<MTLBuffer> h_buf, size_t h_off,
        id<MTLBuffer> out_tok_buf, size_t out_tok_off) {
        const auto& dh = mtp.draft_head;
        if (dh.rows > 0) {
            if (dh.q4_w != nil) {
                NcQ4LinearParams qp{1u, (uint32_t)dh.rows, (uint32_t)dh.cols};
                [enc setComputePipelineState:p_q4_linear];
                [enc setBuffer:h_buf offset:h_off atIndex:0];
                [enc setBuffer:dh.q4_w offset:0 atIndex:1];
                [enc setBuffer:dh.q4_sc offset:0 atIndex:2];
                [enc setBuffer:d_logits offset:0 atIndex:3];
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)dh.rows + 3u) / 4u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                encode_linear(enc, 1, h_buf, h_off, dh.exl3_hot, d_logits, 0, true);
            }
            encode_argmax(enc, d_logits, out_tok_buf, out_tok_off, 1, dh.rows);
            if (!dh.is_identity && dh.row_to_vocab != nil) {
                NcMapIdsParams mp{1u};
                [enc setComputePipelineState:p_map_ids];
                [enc setBuffer:out_tok_buf offset:out_tok_off atIndex:0];
                [enc setBuffer:dh.row_to_vocab offset:0 atIndex:1];
                [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
            }
            return;
        }
        encode_linear(enc, 1, h_buf, h_off, lm_head, d_logits, 0, true);
        encode_argmax(enc, d_logits, out_tok_buf, out_tok_off, 1, cfg.vocab_size);
    }

    void encode_eagle3_pack_tap(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> src_buf,
        int T, int D, int tap_slot, float eps) {
        NcEagle3TapParams tp{(uint32_t)T, (uint32_t)D, (uint32_t)tap_slot, eps};
        [enc setComputePipelineState:p_e3_pack_tap];
        [enc setBuffer:src_buf offset:0 atIndex:0];
        [enc setBuffer:d_e3_taps offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    void encode_eagle3_fuse_in_place(
        id<MTLComputeCommandEncoder> enc,
        const NemoChonkConfig& cfg,
        int T,
        id<MTLBuffer> h_buf,
        size_t h_off,
        id<MTLBuffer> taps_buf = nil,
        size_t taps_off = 0u) {
        const int D = cfg.dim;
        NcEagle3HcatParams hp{(uint32_t)T, (uint32_t)D, cfg.norm_eps};
        [enc setComputePipelineState:p_e3_build_hcat];
        [enc setBuffer:(taps_buf != nil ? taps_buf : d_e3_taps) offset:taps_off atIndex:0];
        [enc setBuffer:h_buf offset:h_off atIndex:1];
        [enc setBuffer:d_e3_hcat offset:0 atIndex:2];
        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        encode_linear(enc, T, d_e3_hcat, 0, mtp.fc_3tap, d_e3_delta, 0, false);

        NcResAddParams rap{(uint32_t)(T * D), 0u};
        [enc setComputePipelineState:p_res_add];
        [enc setBuffer:h_buf offset:h_off atIndex:0];
        [enc setBuffer:d_e3_delta offset:0 atIndex:1];
        [enc setBuffer:dummy_buf offset:0 atIndex:2];
        [enc setBytes:&rap length:sizeof(rap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)((T * D + 255) / 256), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    void encode_mtp_tap_ring_push(
        id<MTLComputeCommandEncoder> enc,
        int B,
        int D,
        id<MTLBuffer> h_buf,
        size_t h_off) {
        if (B <= 0 || mtp_tap_ring == nil || d_mtp_ring_widx == nil) return;
        NcMtpTapRingPushParams pp{(uint32_t)B, (uint32_t)D, mtp.has_3tap ? 1u : 0u, (uint32_t)kMtpTapRingCap};
        [enc setComputePipelineState:p_mtp_ring_push];
        [enc setBuffer:(mtp.has_3tap && d_e3_taps != nil ? d_e3_taps : dummy_buf) offset:0 atIndex:0];
        [enc setBuffer:h_buf offset:h_off atIndex:1];
        [enc setBuffer:mtp_tap_ring offset:0 atIndex:2];
        [enc setBuffer:d_batch_slots offset:0 atIndex:3];
        [enc setBuffer:d_mtp_ring_widx offset:0 atIndex:4];
        [enc setBytes:&pp length:sizeof(pp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)B, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    void flush_mtp_tap_ring(const NemoChonkConfig& cfg, int slot_id) {
        if (!mtp.loaded || df2_loaded || slot_id < 0 || slot_id >= (int)slot_flags.size()) return;
        auto& sf = slot_flags[(size_t)slot_id];
        if (sf.mtp_ring.empty() || mtp_tap_ring == nil) return;
        if (!sf.mtp_context_valid) {
            sf.mtp_ring.reset();
            return;
        }
        MtpTapRingFlushSegment segs[kMtpTapRingCap];
        const int n_seg = sf.mtp_ring.plan_flush(segs, kMtpTapRingCap);
        if (n_seg <= 0) {
            sf.mtp_ring.reset();
            return;
        }
        int32_t expected_pos = (sf.mtp_ring.last_committed_pos >= 0)
            ? (sf.mtp_ring.last_committed_pos + 1)
            : segs[0].first_pos;
        for (int s = 0; s < n_seg; ++s) {
            if (segs[s].len <= 0 || segs[s].first_pos != expected_pos) {
                sf.mtp_ring.reset();
                sf.mtp_context_valid = false;
                return;
            }
            expected_pos += segs[s].len;
        }

        const int D = cfg.dim;
        const size_t ring_taps = mtp.has_3tap ? 3u : 1u;
        const size_t slot_ring_off = (size_t)slot_id * (size_t)kMtpTapRingCap * ring_taps * (size_t)D * 2u;
        const size_t slot_h_off = (size_t)slot_id * (size_t)D * 2u;

        int32_t* tok_dst = reinterpret_cast<int32_t*>(d_tok_ids.contents);
        size_t tok_byte_offs[kMtpTapRingCap];
        int tok_cursor = 0;
        for (int s = 0; s < n_seg; ++s) {
            tok_byte_offs[s] = (size_t)tok_cursor * sizeof(int32_t);
            std::memcpy(tok_dst + tok_cursor, sf.mtp_ring.tokens + segs[s].ring_start, (size_t)segs[s].len * sizeof(int32_t));
            tok_cursor += segs[s].len;
        }

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        for (int s = 0; s < n_seg; ++s) {
            const auto& seg = segs[s];
            const int N = seg.len;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            NcMtpTapRingExtractParams ep{(uint32_t)N, (uint32_t)D, (uint32_t)seg.ring_start, mtp.has_3tap ? 1u : 0u};
            [enc setComputePipelineState:p_mtp_ring_extract];
            [enc setBuffer:mtp_tap_ring offset:slot_ring_off atIndex:0];
            [enc setBuffer:d_mtp_h offset:0 atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)N, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            if (mtp.has_3tap) {
                encode_eagle3_fuse_in_place(
                    enc, cfg, N, d_mtp_h, 0u,
                    mtp_tap_ring, slot_ring_off + (size_t)seg.ring_start * 3u * (size_t)D * 2u);
            }
            [enc endEncoding];

            if (seg.first_pos > 0) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:mtp_last_hidden
                        sourceOffset:slot_h_off
                            toBuffer:d_mixer_out
                   destinationOffset:0u
                                size:(size_t)D * 2u];
                if (N > 1) {
                    [blit copyFromBuffer:d_mtp_h
                            sourceOffset:0u
                                toBuffer:d_mixer_out
                       destinationOffset:(size_t)D * 2u
                                    size:(size_t)(N - 1) * (size_t)D * 2u];
                }
                [blit endEncoding];

                id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
                encode_mtp_kv_commit(enc2, cfg, N, seg.first_pos - 1, d_tok_ids, tok_byte_offs[s], d_mixer_out, 0u, slot_id);
                [enc2 endEncoding];
            } else if (N > 1) {
                id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
                encode_mtp_kv_commit(enc2, cfg, N - 1, 0, d_tok_ids, tok_byte_offs[s] + sizeof(int32_t), d_mtp_h, 0u, slot_id);
                [enc2 endEncoding];
            }

            id<MTLBlitCommandEncoder> blit2 = [cb blitCommandEncoder];
            [blit2 copyFromBuffer:d_mtp_h
                     sourceOffset:(size_t)(N - 1) * (size_t)D * 2u
                         toBuffer:mtp_last_hidden
                destinationOffset:slot_h_off
                             size:(size_t)D * 2u];
            [blit2 endEncoding];
        }
        commit_and_wait(cb);
        sf.mtp_ring.mark_flushed();
    }

    void encode_gdp_mixer(
        id<MTLComputeCommandEncoder> enc,
        const NemoChonkConfig& cfg,
        const MetalBlockWeights& bw,
        int T, int slot_id,
        bool is_batch, bool save_ckpts) {
        const int g = bw.spec.gdp_idx;
        const int q_dim = cfg.gdp.q_dim();
        const int k_dim = cfg.gdp.k_dim();
        const int v_dim = cfg.gdp.v_dim();
        const int g_dim = cfg.gdp.out_dim();
        const int total_qkvg = q_dim + k_dim + v_dim + g_dim;
        const int dec_dim = cfg.gdp.n_v_heads;
        const int beta_dim = cfg.gdp.n_v_heads * cfg.gdp.num_householder;

        if (bw.qkvg.rows > 0) {
            encode_linear(enc, T, d_norm, 0, bw.qkvg, d_qkvg, 0, false);
        } else if (T == 1) {
            encode_linear(enc, 1, d_norm, 0, bw.wq, d_qkvg, 0, false);
            encode_linear(enc, 1, d_norm, 0, bw.wk, d_qkvg, (size_t)q_dim * 2u, false);
            encode_linear(enc, 1, d_norm, 0, bw.wv, d_qkvg, (size_t)(q_dim + k_dim) * 2u, false);
            encode_linear(enc, 1, d_norm, 0, bw.wo_gate, d_qkvg, (size_t)(q_dim + k_dim + v_dim) * 2u, false);
        } else {
            encode_linear(enc, T, d_norm, 0, bw.wq, d_q, 0, false);
            encode_linear(enc, T, d_norm, 0, bw.wk, d_k, 0, false);
            encode_linear(enc, T, d_norm, 0, bw.wv, d_v, 0, false);
            encode_linear(enc, T, d_norm, 0, bw.wo_gate, d_gate, 0, false);
            NcPackQkvgParams pqp{(uint32_t)T, (uint32_t)q_dim, (uint32_t)k_dim, (uint32_t)v_dim, (uint32_t)g_dim};
            [enc setComputePipelineState:p_pack_qkvg];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:d_k offset:0 atIndex:1];
            [enc setBuffer:d_v offset:0 atIndex:2];
            [enc setBuffer:d_gate offset:0 atIndex:3];
            [enc setBuffer:d_qkvg offset:0 atIndex:4];
            [enc setBytes:&pqp length:sizeof(pqp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake((uint32_t)total_qkvg, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_linear(enc, T, d_norm, 0, bw.db, d_db, 0, false);

        size_t conv_off = is_batch ? 0u : ((size_t)slot_id * qkv_conv_slot_bytes);
        const int ck_w = (verify_cp_width > 0) ? verify_cp_width : kMaxVerifyT;
        size_t conv_ck_off = save_ckpts ? ((size_t)slot_id * (size_t)ck_w * qkv_conv_slot_bytes) : 0u;
        NcGdpQkvgConvParams cp{
            (uint32_t)T, (uint32_t)q_dim, (uint32_t)k_dim, (uint32_t)v_dim, (uint32_t)g_dim,
            (uint32_t)cfg.gdp.conv_kernel_size, save_ckpts ? 1u : 0u,
            is_batch ? 1u : 0u, is_batch ? (uint32_t)(qkv_conv_slot_bytes / 2u) : 0u
        };
        [enc setComputePipelineState:p_gdp_qkvg_conv];
        [enc setBuffer:d_qkvg offset:0 atIndex:0];
        [enc setBuffer:bw.qkv_conv1d offset:0 atIndex:1];
        [enc setBuffer:gdp_qkv_conv[(size_t)g] offset:conv_off atIndex:2];
        [enc setBuffer:d_q_conv offset:0 atIndex:3];
        [enc setBuffer:d_k_conv offset:0 atIndex:4];
        [enc setBuffer:d_v_conv offset:0 atIndex:5];
        [enc setBuffer:d_gate offset:0 atIndex:6];
        [enc setBuffer:(save_ckpts ? ckpt_qkv_conv[(size_t)g] : dummy_buf) offset:conv_ck_off atIndex:7];
        [enc setBuffer:(is_batch ? d_batch_slots : dummy_buf) offset:0 atIndex:8];
        [enc setBytes:&cp length:sizeof(cp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((total_qkvg + 255) / 256, is_batch ? T : 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        id<MTLBuffer> dec_buf = d_db;
        size_t dec_off = 0;
        id<MTLBuffer> beta_buf = d_db;
        size_t beta_off = (size_t)dec_dim * 2u;
        if (T > 1) {
            NcSplitQkvParams sp{(uint32_t)T, (uint32_t)dec_dim, (uint32_t)beta_dim, 0u};
            [enc setComputePipelineState:p_split_qkv];
            [enc setBuffer:d_db offset:0 atIndex:0];
            [enc setBuffer:d_decay offset:0 atIndex:1];
            [enc setBuffer:d_beta offset:0 atIndex:2];
            [enc setBuffer:dummy_buf offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((dec_dim + beta_dim + 255) / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            dec_buf = d_decay; dec_off = 0;
            beta_buf = d_beta; beta_off = 0;
        }

        size_t s_off = is_batch ? 0u : ((size_t)slot_id * ssm_slot_bytes);
        size_t s_ck_off = save_ckpts ? ((size_t)slot_id * (size_t)ck_w * ssm_slot_bytes) : 0u;
        NcGdpRecParams rp{
            (uint32_t)T, (uint32_t)cfg.gdp.n_v_heads, (uint32_t)cfg.gdp.qk_head_dim,
            (uint32_t)cfg.gdp.v_head_dim, (uint32_t)cfg.gdp.num_householder,
            cfg.gdp.has_decay_lower_bound ? 1u : 0u, cfg.gdp.decay_lower_bound,
            save_ckpts ? 1u : 0u, is_batch ? 1u : 0u,
            is_batch ? (uint32_t)(ssm_slot_bytes / 4u) : 0u
        };
        [enc setComputePipelineState:p_gdp_rec];
        [enc setBuffer:d_q_conv offset:0 atIndex:0];
        [enc setBuffer:d_k_conv offset:0 atIndex:1];
        [enc setBuffer:d_v_conv offset:0 atIndex:2];
        [enc setBuffer:dec_buf offset:dec_off atIndex:3];
        [enc setBuffer:beta_buf offset:beta_off atIndex:4];
        [enc setBuffer:bw.A_log offset:0 atIndex:5];
        [enc setBuffer:bw.dt_bias offset:0 atIndex:6];
        [enc setBuffer:gdp_ssm[(size_t)g] offset:s_off atIndex:7];
        [enc setBuffer:d_attn_out offset:0 atIndex:8];
        [enc setBuffer:(save_ckpts ? ckpt_ssm[(size_t)g] : dummy_buf) offset:s_ck_off atIndex:9];
        [enc setBuffer:(is_batch ? d_batch_slots : dummy_buf) offset:0 atIndex:10];
        [enc setBytes:&rp length:sizeof(rp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.gdp.n_v_heads, is_batch ? T : 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        NcGdpGatedNormParams gnp{(uint32_t)T, (uint32_t)cfg.gdp.n_v_heads, (uint32_t)cfg.gdp.v_head_dim, cfg.norm_eps};
        [enc setComputePipelineState:p_gdp_gnorm];
        [enc setBuffer:d_attn_out offset:0 atIndex:0];
        [enc setBuffer:d_gate offset:0 atIndex:1];
        [enc setBuffer:bw.o_norm offset:0 atIndex:2];
        [enc setBuffer:d_attn_normed offset:0 atIndex:3];
        [enc setBytes:&gnp length:sizeof(gnp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.gdp.n_v_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        encode_linear(enc, T, d_attn_normed, 0, bw.wo, d_mixer_out, 0, false);
    }

    void encode_gdp_mixer_ragged(
        id<MTLComputeCommandEncoder> enc,
        const NemoChonkConfig& cfg,
        const MetalBlockWeights& bw,
        int B, int total_rows,
        bool save_ckpts) {
        const int g = bw.spec.gdp_idx;
        const int q_dim = cfg.gdp.q_dim();
        const int k_dim = cfg.gdp.k_dim();
        const int v_dim = cfg.gdp.v_dim();
        const int g_dim = cfg.gdp.out_dim();
        const int total_qkvg = q_dim + k_dim + v_dim + g_dim;
        const int dec_dim = cfg.gdp.n_v_heads;
        const int beta_dim = cfg.gdp.n_v_heads * cfg.gdp.num_householder;

        if (bw.qkvg.rows > 0) {
            encode_linear(enc, total_rows, d_norm, 0, bw.qkvg, d_qkvg, 0, false);
        } else if (total_rows == 1) {
            encode_linear(enc, 1, d_norm, 0, bw.wq, d_qkvg, 0, false);
            encode_linear(enc, 1, d_norm, 0, bw.wk, d_qkvg, (size_t)q_dim * 2u, false);
            encode_linear(enc, 1, d_norm, 0, bw.wv, d_qkvg, (size_t)(q_dim + k_dim) * 2u, false);
            encode_linear(enc, 1, d_norm, 0, bw.wo_gate, d_qkvg, (size_t)(q_dim + k_dim + v_dim) * 2u, false);
        } else {
            encode_linear(enc, total_rows, d_norm, 0, bw.wq, d_q, 0, false);
            encode_linear(enc, total_rows, d_norm, 0, bw.wk, d_k, 0, false);
            encode_linear(enc, total_rows, d_norm, 0, bw.wv, d_v, 0, false);
            encode_linear(enc, total_rows, d_norm, 0, bw.wo_gate, d_gate, 0, false);
            NcPackQkvgParams pqp{(uint32_t)total_rows, (uint32_t)q_dim, (uint32_t)k_dim, (uint32_t)v_dim, (uint32_t)g_dim};
            [enc setComputePipelineState:p_pack_qkvg];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:d_k offset:0 atIndex:1];
            [enc setBuffer:d_v offset:0 atIndex:2];
            [enc setBuffer:d_gate offset:0 atIndex:3];
            [enc setBuffer:d_qkvg offset:0 atIndex:4];
            [enc setBytes:&pqp length:sizeof(pqp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake((uint32_t)total_qkvg, (uint32_t)total_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_linear(enc, total_rows, d_norm, 0, bw.db, d_db, 0, false);

        const int ck_w = (verify_cp_width > 0) ? verify_cp_width : kMaxVerifyT;
        const uint32_t conv_slot_elems = (uint32_t)(qkv_conv_slot_bytes / 2u);
        NcGdpQkvgConvRaggedParams cp{
            (uint32_t)B, (uint32_t)q_dim, (uint32_t)k_dim, (uint32_t)v_dim, (uint32_t)g_dim,
            (uint32_t)cfg.gdp.conv_kernel_size, save_ckpts ? 1u : 0u,
            conv_slot_elems, (uint32_t)ck_w * conv_slot_elems, (uint32_t)ck_w
        };
        [enc setComputePipelineState:p_gdp_qkvg_conv_ragged];
        [enc setBuffer:d_qkvg offset:0 atIndex:0];
        [enc setBuffer:bw.qkv_conv1d offset:0 atIndex:1];
        [enc setBuffer:gdp_qkv_conv[(size_t)g] offset:0 atIndex:2];
        [enc setBuffer:d_q_conv offset:0 atIndex:3];
        [enc setBuffer:d_k_conv offset:0 atIndex:4];
        [enc setBuffer:d_v_conv offset:0 atIndex:5];
        [enc setBuffer:d_gate offset:0 atIndex:6];
        [enc setBuffer:(save_ckpts && (size_t)g < ckpt_qkv_conv.size() ? ckpt_qkv_conv[(size_t)g] : dummy_buf) offset:0 atIndex:7];
        [enc setBuffer:d_ragged_slots offset:0 atIndex:8];
        [enc setBuffer:d_ragged_offsets offset:0 atIndex:9];
        [enc setBuffer:d_ragged_lens offset:0 atIndex:10];
        [enc setBytes:&cp length:sizeof(cp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((total_qkvg + 255) / 256, (uint32_t)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        id<MTLBuffer> dec_buf = d_db;
        size_t dec_off = 0;
        id<MTLBuffer> beta_buf = d_db;
        size_t beta_off = (size_t)dec_dim * 2u;
        if (total_rows > 1) {
            NcSplitQkvParams sp{(uint32_t)total_rows, (uint32_t)dec_dim, (uint32_t)beta_dim, 0u};
            [enc setComputePipelineState:p_split_qkv];
            [enc setBuffer:d_db offset:0 atIndex:0];
            [enc setBuffer:d_decay offset:0 atIndex:1];
            [enc setBuffer:d_beta offset:0 atIndex:2];
            [enc setBuffer:dummy_buf offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((dec_dim + beta_dim + 255) / 256, (uint32_t)total_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            dec_buf = d_decay; dec_off = 0;
            beta_buf = d_beta; beta_off = 0;
        }

        const uint32_t ssm_slot_elems = (uint32_t)(ssm_slot_bytes / 4u);
        NcGdpRecRaggedParams rp{
            (uint32_t)B, (uint32_t)cfg.gdp.n_v_heads, (uint32_t)cfg.gdp.qk_head_dim,
            (uint32_t)cfg.gdp.v_head_dim, (uint32_t)cfg.gdp.num_householder,
            cfg.gdp.has_decay_lower_bound ? 1u : 0u, cfg.gdp.decay_lower_bound,
            save_ckpts ? 1u : 0u, ssm_slot_elems,
            (uint32_t)ck_w * ssm_slot_elems, (uint32_t)ck_w
        };
        [enc setComputePipelineState:p_gdp_rec_ragged];
        [enc setBuffer:d_q_conv offset:0 atIndex:0];
        [enc setBuffer:d_k_conv offset:0 atIndex:1];
        [enc setBuffer:d_v_conv offset:0 atIndex:2];
        [enc setBuffer:dec_buf offset:dec_off atIndex:3];
        [enc setBuffer:beta_buf offset:beta_off atIndex:4];
        [enc setBuffer:bw.A_log offset:0 atIndex:5];
        [enc setBuffer:bw.dt_bias offset:0 atIndex:6];
        [enc setBuffer:gdp_ssm[(size_t)g] offset:0 atIndex:7];
        [enc setBuffer:d_attn_out offset:0 atIndex:8];
        [enc setBuffer:(save_ckpts && (size_t)g < ckpt_ssm.size() ? ckpt_ssm[(size_t)g] : dummy_buf) offset:0 atIndex:9];
        [enc setBuffer:d_ragged_slots offset:0 atIndex:10];
        [enc setBuffer:d_ragged_offsets offset:0 atIndex:11];
        [enc setBuffer:d_ragged_lens offset:0 atIndex:12];
        [enc setBytes:&rp length:sizeof(rp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.gdp.n_v_heads, (uint32_t)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        NcGdpGatedNormParams gnp{(uint32_t)total_rows, (uint32_t)cfg.gdp.n_v_heads, (uint32_t)cfg.gdp.v_head_dim, cfg.norm_eps};
        [enc setComputePipelineState:p_gdp_gnorm];
        [enc setBuffer:d_attn_out offset:0 atIndex:0];
        [enc setBuffer:d_gate offset:0 atIndex:1];
        [enc setBuffer:bw.o_norm offset:0 atIndex:2];
        [enc setBuffer:d_attn_normed offset:0 atIndex:3];
        [enc setBytes:&gnp length:sizeof(gnp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.gdp.n_v_heads, (uint32_t)total_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        encode_linear(enc, total_rows, d_attn_normed, 0, bw.wo, d_mixer_out, 0, false);
    }

    void encode_forward_chunk(
        __strong id<MTLCommandBuffer>& cb,
        const NemoChonkConfig& cfg,
        int max_seq_len,
        bool spec_enabled,
        int T, int start_pos, int slot_id,
        bool compute_logits, bool need_full_logits,
        bool save_verify_ckpts, bool all_t_logits,
        __strong id<MTLComputeCommandEncoder>* keep_enc_out = nullptr,
        bool defer_mtp_to_ring = false) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const int D = cfg.dim;
        const int R = cfg.num_residuals;
        const float eps = cfg.norm_eps;

        NcEmbedBroadcastParams ebp{(uint32_t)T, (uint32_t)D, (uint32_t)R};
        [enc setComputePipelineState:p_embed_broadcast];
        [enc setBuffer:d_tok_ids offset:0 atIndex:0];
        [enc setBuffer:tok_embeddings offset:0 atIndex:1];
        [enc setBuffer:d_streams offset:0 atIndex:2];
        [enc setBytes:&ebp length:sizeof(ebp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (size_t b = 0; b < blocks.size(); ++b) {
            auto& bw = blocks[b];
            uint64_t pool_seq = 0u;
            if (bw.spec.ffn == NemoChonkFfnType::MoE) {
                encode_wide_read2(enc, d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, bw.sc_read_logit, bw.sc_norm, d_sc_norm, T, D, R, eps);
                if (expert_pool != nullptr && expert_pool->has_peer_for_layer((int)b, T)) {
                    encode_moe_router_and_down(enc, cfg, bw, d_sc_norm, T, cfg.moe.num_experts);
                    [enc endEncoding];
                    commit_and_wait(cb);
                    pool_seq = expert_pool->submit_async(
                        (int)b, T, cfg.moe.num_experts_per_tok,
                        reinterpret_cast<const uint16_t*>(d_h_lat.contents),
                        reinterpret_cast<const int32_t*>(d_moe_ids.contents),
                        reinterpret_cast<const float*>(d_moe_wts.contents));
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }
            } else {
                encode_wide_read(enc, d_streams, 0, bw.attn_read_logit, bw.attn_norm, d_norm, 0, T, D, R, eps);
            }
            if (mtp.has_3tap && d_e3_taps != nil) {
                if ((int)b == kNemoChonkEagle3TapBlock0) {
                    encode_eagle3_pack_tap(enc, d_norm, T, D, 0, eps);
                } else if ((int)b == kNemoChonkEagle3TapBlock1) {
                    encode_eagle3_pack_tap(enc, d_norm, T, D, 1, eps);
                }
            }

            if (bw.spec.mixer == NemoChonkMixerType::GDP) {
                encode_gdp_mixer(enc, cfg, bw, T, slot_id, false, save_verify_ckpts && spec_enabled);
            } else {
                int d_idx = bw.spec.dsa_idx;
                int ix = bw.spec.dsa_indexer_idx;
                encode_dsa_mixer(
                    enc, cfg, bw,
                    (ix >= 0) ? dsa_idx_k_cache[(size_t)ix] : dummy_buf,
                    (ix >= 0) ? ((size_t)slot_id * idx_cache_slot_bytes) : 0u,
                    dsa_kv_cache[(size_t)d_idx], (size_t)slot_id * kv_cache_slot_bytes,
                    T, start_pos, max_seq_len, start_pos + T, false,
                    cfg.dsa.n_heads, cfg.dsa.head_dim, cfg.dsa.topk, cfg.dsa.norm_eps);
            }

            encode_wide_write(enc, d_streams, d_mixer_out, nil, bw.attn_write_logit, bw.attn_ret_logit, T, D, R, cfg.max_forget);

            if (bw.spec.ffn == NemoChonkFfnType::Dense) {
                encode_wide_read(enc, d_streams, 0, bw.ffn_read_logit, bw.ffn_norm, d_norm, 0, T, D, R, eps);
                encode_linear(enc, T, d_norm, 0, bw.dense_w1, d_dense_inter, 0, false, cfg.clamped_relu2_scale);
                encode_linear(enc, T, d_dense_inter, 0, bw.dense_w2, d_ffn_out, 0, false);
                encode_wide_write(enc, d_streams, d_ffn_out, nil, bw.ffn_write_logit, bw.ffn_ret_logit, T, D, R, cfg.max_forget);
            } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
                encode_wide_read(enc, d_streams, 0, bw.ffn_read_logit, bw.ffn_norm, d_norm, 0, T, D, R, eps);
                encode_linear(enc, T, d_norm, 0, bw.shared_w1, d_dense_inter, 0, false, cfg.clamped_relu2_scale);
                encode_linear(enc, T, d_dense_inter, 0, bw.shared_w2, d_shared_out, 0, false);
                if (pool_seq != 0u) {
                    [enc endEncoding];
                    [cb commit];
                    bool remote_ok = expert_pool->await_or_fallback(
                        pool_seq,
                        reinterpret_cast<uint16_t*>(d_y_lat.contents),
                        expert_pool_deadline_ms);
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    if (remote_ok) {
                        encode_rmsnorm(enc, d_y_lat, 0, bw.routed_norm, d_y_lat_normed, 0, T, cfg.moe.expert_latent_dim, cfg.norm_eps);
                        encode_linear(enc, T, d_y_lat_normed, 0, bw.up_proj, d_ffn_out, 0, false);
                    } else {
                        run_moe_routed(cb, enc, cfg, bw, d_sc_norm, T, -1, true, false);
                    }
                } else {
                    run_moe_routed(cb, enc, cfg, bw, d_sc_norm, T);
                }
                encode_wide_write(enc, d_streams, d_ffn_out, d_shared_out, bw.ffn_write_logit, bw.ffn_ret_logit, T, D, R, cfg.max_forget);
            }
            if (df2_loaded && b_aux_taps != nil) {
                int tap_slot = df2_cfg.tap_slot_for_block((int)b);
                if (tap_slot >= 0) {
                    size_t tap_off = (size_t)tap_slot * (size_t)df2_aux_stride * (size_t)D * 2u;
                    encode_wide_read_raw(enc, d_streams, 0, final_read_logit, b_aux_taps, tap_off, T, D, R);
                }
            }
        }

        if (all_t_logits && spec_enabled) {
            encode_wide_read(enc, d_streams, 0, final_read_logit, final_norm, d_verify_h, 0, T, D, R, eps);
            encode_linear(enc, T, d_verify_h, 0, lm_head, d_logits, 0, true);
            if (!need_full_logits) {
                encode_argmax(enc, d_logits, d_argmax, 0, T, cfg.vocab_size);
            }
            if (mtp.has_3tap && d_e3_taps != nil) {
                encode_eagle3_fuse_in_place(enc, cfg, T, d_verify_h, 0);
            }
            if (keep_enc_out != nullptr) {
                *keep_enc_out = enc;
            } else {
                [enc endEncoding];
            }
            return;
        }

        if (mtp.loaded && !save_verify_ckpts && !defer_mtp_to_ring) {
            encode_wide_read(enc, d_streams, 0, final_read_logit, final_norm, d_mtp_h, 0, T, D, R, eps);
            if (compute_logits) {
                encode_linear(enc, 1, d_mtp_h, (size_t)(T - 1) * (size_t)D * 2u, lm_head, d_logits, 0, true);
                if (!need_full_logits) {
                    encode_argmax(enc, d_logits, d_argmax, 0, 1, cfg.vocab_size);
                }
            }
            if (mtp.has_3tap && d_e3_taps != nil) {
                encode_eagle3_fuse_in_place(enc, cfg, T, d_mtp_h, 0);
            }
            if (start_pos > 0) {
                encode_mtp_kv_commit(enc, cfg, 1, start_pos - 1, d_tok_ids, 0,
                                     mtp_last_hidden, (size_t)slot_id * (size_t)D * 2u, slot_id);
            }
            if (T > 1) {
                encode_mtp_kv_commit(enc, cfg, T - 1, start_pos, d_tok_ids, sizeof(int32_t),
                                     d_mtp_h, 0, slot_id);
            }
            [enc endEncoding];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:d_mtp_h
                    sourceOffset:(size_t)(T - 1) * (size_t)D * 2u
                        toBuffer:mtp_last_hidden
               destinationOffset:(size_t)slot_id * (size_t)D * 2u
                            size:(size_t)D * 2u];
            [blit endEncoding];
            return;
        }

        if (compute_logits) {
            size_t last_off = (size_t)(T - 1) * (size_t)R * (size_t)D * 2u;
            encode_wide_read(enc, d_streams, last_off, final_read_logit, final_norm, d_norm, 0, 1, D, R, eps);
            encode_linear(enc, 1, d_norm, 0, lm_head, d_logits, 0, true);
            if (!need_full_logits) {
                encode_argmax(enc, d_logits, d_argmax, 0, 1, cfg.vocab_size);
            }
            if (defer_mtp_to_ring && T == 1) {
                encode_mtp_tap_ring_push(enc, 1, D, d_norm, 0u);
            }
        }
        [enc endEncoding];
    }

    void encode_batch_decode_step(
        __strong id<MTLCommandBuffer>& cb,
        const NemoChonkConfig& cfg,
        int max_seq_len,
        int B, int max_pos_in_batch,
        bool need_full_logits,
        bool record_mtp_ring = false) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const int D = cfg.dim;
        const int R = cfg.num_residuals;
        const float eps = cfg.norm_eps;

        NcEmbedBroadcastParams ebp{(uint32_t)B, (uint32_t)D, (uint32_t)R};
        [enc setComputePipelineState:p_embed_broadcast];
        [enc setBuffer:d_tok_ids offset:0 atIndex:0];
        [enc setBuffer:tok_embeddings offset:0 atIndex:1];
        [enc setBuffer:d_streams offset:0 atIndex:2];
        [enc setBytes:&ebp length:sizeof(ebp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (size_t b = 0; b < blocks.size(); ++b) {
            auto& bw = blocks[b];
            uint64_t pool_seq = 0u;
            if (bw.spec.ffn == NemoChonkFfnType::MoE) {
                encode_wide_read2(enc, d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, bw.sc_read_logit, bw.sc_norm, d_sc_norm, B, D, R, eps);
                if (expert_pool != nullptr && expert_pool->has_peer_for_layer((int)b, B)) {
                    encode_moe_router_and_down(enc, cfg, bw, d_sc_norm, B, cfg.moe.num_experts);
                    [enc endEncoding];
                    commit_and_wait(cb);
                    pool_seq = expert_pool->submit_async(
                        (int)b, B, cfg.moe.num_experts_per_tok,
                        reinterpret_cast<const uint16_t*>(d_h_lat.contents),
                        reinterpret_cast<const int32_t*>(d_moe_ids.contents),
                        reinterpret_cast<const float*>(d_moe_wts.contents));
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }
            } else {
                encode_wide_read(enc, d_streams, 0, bw.attn_read_logit, bw.attn_norm, d_norm, 0, B, D, R, eps);
            }
            if (record_mtp_ring && mtp.has_3tap && d_e3_taps != nil) {
                if ((int)b == kNemoChonkEagle3TapBlock0) {
                    encode_eagle3_pack_tap(enc, d_norm, B, D, 0, eps);
                } else if ((int)b == kNemoChonkEagle3TapBlock1) {
                    encode_eagle3_pack_tap(enc, d_norm, B, D, 1, eps);
                }
            }

            if (bw.spec.mixer == NemoChonkMixerType::GDP) {
                encode_gdp_mixer(enc, cfg, bw, B, 0, true, false);
            } else {
                int d_idx = bw.spec.dsa_idx;
                int ix = bw.spec.dsa_indexer_idx;
                encode_dsa_mixer(
                    enc, cfg, bw,
                    (ix >= 0) ? dsa_idx_k_cache[(size_t)ix] : dummy_buf, 0u,
                    dsa_kv_cache[(size_t)d_idx], 0u,
                    B, 0, max_seq_len, max_pos_in_batch + 1, true,
                    cfg.dsa.n_heads, cfg.dsa.head_dim, cfg.dsa.topk, cfg.dsa.norm_eps);
            }

            encode_wide_write(enc, d_streams, d_mixer_out, nil, bw.attn_write_logit, bw.attn_ret_logit, B, D, R, cfg.max_forget);

            if (bw.spec.ffn == NemoChonkFfnType::Dense) {
                encode_wide_read(enc, d_streams, 0, bw.ffn_read_logit, bw.ffn_norm, d_norm, 0, B, D, R, eps);
                encode_linear(enc, B, d_norm, 0, bw.dense_w1, d_dense_inter, 0, false, cfg.clamped_relu2_scale);
                encode_linear(enc, B, d_dense_inter, 0, bw.dense_w2, d_ffn_out, 0, false);
                encode_wide_write(enc, d_streams, d_ffn_out, nil, bw.ffn_write_logit, bw.ffn_ret_logit, B, D, R, cfg.max_forget);
            } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
                encode_wide_read(enc, d_streams, 0, bw.ffn_read_logit, bw.ffn_norm, d_norm, 0, B, D, R, eps);
                encode_linear(enc, B, d_norm, 0, bw.shared_w1, d_dense_inter, 0, false, cfg.clamped_relu2_scale);
                encode_linear(enc, B, d_dense_inter, 0, bw.shared_w2, d_shared_out, 0, false);
                if (pool_seq != 0u) {
                    [enc endEncoding];
                    [cb commit];
                    bool remote_ok = expert_pool->await_or_fallback(
                        pool_seq,
                        reinterpret_cast<uint16_t*>(d_y_lat.contents),
                        expert_pool_deadline_ms);
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    if (remote_ok) {
                        encode_rmsnorm(enc, d_y_lat, 0, bw.routed_norm, d_y_lat_normed, 0, B, cfg.moe.expert_latent_dim, cfg.norm_eps);
                        encode_linear(enc, B, d_y_lat_normed, 0, bw.up_proj, d_ffn_out, 0, false);
                    } else {
                        run_moe_routed(cb, enc, cfg, bw, d_sc_norm, B, -1, true, false);
                    }
                } else {
                    run_moe_routed(cb, enc, cfg, bw, d_sc_norm, B);
                }
                encode_wide_write(enc, d_streams, d_ffn_out, d_shared_out, bw.ffn_write_logit, bw.ffn_ret_logit, B, D, R, cfg.max_forget);
            }
            if (df2_loaded && b_aux_taps != nil) {
                int tap_slot = df2_cfg.tap_slot_for_block((int)b);
                if (tap_slot >= 0) {
                    size_t tap_off = (size_t)tap_slot * (size_t)df2_aux_stride * (size_t)D * 2u;
                    encode_wide_read_raw(enc, d_streams, 0, final_read_logit, b_aux_taps, tap_off, B, D, R);
                }
            }
        }

        encode_wide_read(enc, d_streams, 0, final_read_logit, final_norm, d_norm, 0, B, D, R, eps);
        encode_linear(enc, B, d_norm, 0, lm_head, d_logits, 0, true);
        if (!need_full_logits) {
            encode_argmax(enc, d_logits, d_argmax, 0, B, cfg.vocab_size);
        }
        if (record_mtp_ring) {
            encode_mtp_tap_ring_push(enc, B, D, d_norm, 0u);
        }
        [enc endEncoding];
    }

    void encode_batch_verify_ragged_step(
        __strong id<MTLCommandBuffer>& cb,
        const NemoChonkConfig& cfg,
        int max_seq_len,
        int B, int total_rows, int max_pos_in_batch,
        bool need_full_logits) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const int D = cfg.dim;
        const int R = cfg.num_residuals;
        const float eps = cfg.norm_eps;

        NcEmbedBroadcastParams ebp{(uint32_t)total_rows, (uint32_t)D, (uint32_t)R};
        [enc setComputePipelineState:p_embed_broadcast];
        [enc setBuffer:d_tok_ids offset:0 atIndex:0];
        [enc setBuffer:tok_embeddings offset:0 atIndex:1];
        [enc setBuffer:d_streams offset:0 atIndex:2];
        [enc setBytes:&ebp length:sizeof(ebp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)total_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (size_t b = 0; b < blocks.size(); ++b) {
            auto& bw = blocks[b];
            uint64_t pool_seq = 0u;
            if (bw.spec.ffn == NemoChonkFfnType::MoE) {
                encode_wide_read2(enc, d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, bw.sc_read_logit, bw.sc_norm, d_sc_norm, total_rows, D, R, eps);
                if (expert_pool != nullptr && expert_pool->has_peer_for_layer((int)b)) {
                    encode_moe_router_and_down(enc, cfg, bw, d_sc_norm, total_rows, cfg.moe.num_experts);
                    [enc endEncoding];
                    commit_and_wait(cb);
                    pool_seq = expert_pool->submit_async(
                        (int)b, total_rows, cfg.moe.num_experts_per_tok,
                        reinterpret_cast<const uint16_t*>(d_h_lat.contents),
                        reinterpret_cast<const int32_t*>(d_moe_ids.contents),
                        reinterpret_cast<const float*>(d_moe_wts.contents));
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }
            } else {
                encode_wide_read(enc, d_streams, 0, bw.attn_read_logit, bw.attn_norm, d_norm, 0, total_rows, D, R, eps);
            }
            if (mtp.has_3tap && d_e3_taps != nil) {
                if ((int)b == kNemoChonkEagle3TapBlock0) {
                    encode_eagle3_pack_tap(enc, d_norm, total_rows, D, 0, eps);
                } else if ((int)b == kNemoChonkEagle3TapBlock1) {
                    encode_eagle3_pack_tap(enc, d_norm, total_rows, D, 1, eps);
                }
            }

            if (bw.spec.mixer == NemoChonkMixerType::GDP) {
                encode_gdp_mixer_ragged(enc, cfg, bw, B, total_rows, true);
            } else {
                int d_idx = bw.spec.dsa_idx;
                int ix = bw.spec.dsa_indexer_idx;
                encode_dsa_mixer(
                    enc, cfg, bw,
                    (ix >= 0) ? dsa_idx_k_cache[(size_t)ix] : dummy_buf, 0u,
                    dsa_kv_cache[(size_t)d_idx], 0u,
                    total_rows, 0, max_seq_len, max_pos_in_batch + 1, true,
                    cfg.dsa.n_heads, cfg.dsa.head_dim, cfg.dsa.topk, cfg.dsa.norm_eps);
            }

            encode_wide_write(enc, d_streams, d_mixer_out, nil, bw.attn_write_logit, bw.attn_ret_logit, total_rows, D, R, cfg.max_forget);

            if (bw.spec.ffn == NemoChonkFfnType::Dense) {
                encode_wide_read(enc, d_streams, 0, bw.ffn_read_logit, bw.ffn_norm, d_norm, 0, total_rows, D, R, eps);
                encode_linear(enc, total_rows, d_norm, 0, bw.dense_w1, d_dense_inter, 0, false, cfg.clamped_relu2_scale);
                encode_linear(enc, total_rows, d_dense_inter, 0, bw.dense_w2, d_ffn_out, 0, false);
                encode_wide_write(enc, d_streams, d_ffn_out, nil, bw.ffn_write_logit, bw.ffn_ret_logit, total_rows, D, R, cfg.max_forget);
            } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
                encode_wide_read(enc, d_streams, 0, bw.ffn_read_logit, bw.ffn_norm, d_norm, 0, total_rows, D, R, eps);
                encode_linear(enc, total_rows, d_norm, 0, bw.shared_w1, d_dense_inter, 0, false, cfg.clamped_relu2_scale);
                encode_linear(enc, total_rows, d_dense_inter, 0, bw.shared_w2, d_shared_out, 0, false);
                if (pool_seq != 0u) {
                    [enc endEncoding];
                    [cb commit];
                    bool remote_ok = expert_pool->await_or_fallback(
                        pool_seq,
                        reinterpret_cast<uint16_t*>(d_y_lat.contents),
                        expert_pool_deadline_ms);
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    if (remote_ok) {
                        encode_rmsnorm(enc, d_y_lat, 0, bw.routed_norm, d_y_lat_normed, 0, total_rows, cfg.moe.expert_latent_dim, cfg.norm_eps);
                        encode_linear(enc, total_rows, d_y_lat_normed, 0, bw.up_proj, d_ffn_out, 0, false);
                    } else {
                        run_moe_routed(cb, enc, cfg, bw, d_sc_norm, total_rows, -1, true, false);
                    }
                } else {
                    run_moe_routed(cb, enc, cfg, bw, d_sc_norm, total_rows);
                }
                encode_wide_write(enc, d_streams, d_ffn_out, d_shared_out, bw.ffn_write_logit, bw.ffn_ret_logit, total_rows, D, R, cfg.max_forget);
            }
        }

        encode_wide_read(enc, d_streams, 0, final_read_logit, final_norm, d_verify_h, 0, total_rows, D, R, eps);
        encode_linear(enc, total_rows, d_verify_h, 0, lm_head, d_logits, 0, true);
        if (!need_full_logits) {
            encode_argmax(enc, d_logits, d_argmax, 0, total_rows, cfg.vocab_size);
        }
        if (mtp.has_3tap && d_e3_taps != nil) {
            encode_eagle3_fuse_in_place(enc, cfg, total_rows, d_verify_h, 0);
        }
        [enc endEncoding];
    }

    void check_cb_error(id<MTLCommandBuffer> cb) {
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown Metal error";
            throw std::runtime_error("NemoChonk Metal command buffer failed: " + msg);
        }
    }

    void commit_async(id<MTLCommandBuffer> cb) {
        [cb commit];
        pending_async_cbs.push_back(cb);
    }

    void wait_async(bool check_errors = true) {
        if (pending_async_cbs.empty()) return;
        std::vector<id<MTLCommandBuffer>> cbs;
        cbs.swap(pending_async_cbs);
        [cbs.back() waitUntilCompleted];
        if (check_errors) {
            for (id<MTLCommandBuffer> cb : cbs) {
                [cb waitUntilCompleted];
                check_cb_error(cb);
            }
        }
    }

    void commit_and_wait(id<MTLCommandBuffer> cb) {
        std::vector<id<MTLCommandBuffer>> prevs;
        prevs.swap(pending_async_cbs);
        [cb commit];
        [cb waitUntilCompleted];
        for (id<MTLCommandBuffer> prev : prevs) {
            [prev waitUntilCompleted];
            check_cb_error(prev);
        }
        check_cb_error(cb);
    }

    void encode_gdp_rollback_blit(id<MTLCommandBuffer> cb, const NemoChonkConfig& cfg, int accepted_len, int slot_id) {
        if (verify_cp_width <= 0 || accepted_len <= 0 || accepted_len > verify_cp_width || cfg.num_gdp_blocks <= 0) return;
        const size_t ckpt_idx = (size_t)(accepted_len - 1);
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
            size_t c_src = ((size_t)slot_id * (size_t)verify_cp_width + ckpt_idx) * qkv_conv_slot_bytes;
            size_t s_src = ((size_t)slot_id * (size_t)verify_cp_width + ckpt_idx) * ssm_slot_bytes;
            [blit copyFromBuffer:ckpt_qkv_conv[(size_t)g] sourceOffset:c_src toBuffer:gdp_qkv_conv[(size_t)g] destinationOffset:(size_t)slot_id * qkv_conv_slot_bytes size:qkv_conv_slot_bytes];
            [blit copyFromBuffer:ckpt_ssm[(size_t)g] sourceOffset:s_src toBuffer:gdp_ssm[(size_t)g] destinationOffset:(size_t)slot_id * ssm_slot_bytes size:ssm_slot_bytes];
        }
        [blit endEncoding];
    }

    void flush_pending_rollbacks(const NemoChonkConfig& cfg) {
        if (!df2_pending_rollbacks.any()) return;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        bool any_encoded = false;
        for (int s = 0; s < df2_pending_rollbacks.size(); ++s) {
            int rb_len = df2_pending_rollbacks.take(s);
            if (rb_len <= 0 || rb_len > verify_cp_width || cfg.num_gdp_blocks <= 0) continue;
            const size_t ckpt_idx = (size_t)(rb_len - 1);
            for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
                size_t c_src = ((size_t)s * (size_t)verify_cp_width + ckpt_idx) * qkv_conv_slot_bytes;
                size_t s_src = ((size_t)s * (size_t)verify_cp_width + ckpt_idx) * ssm_slot_bytes;
                [blit copyFromBuffer:ckpt_qkv_conv[(size_t)g] sourceOffset:c_src toBuffer:gdp_qkv_conv[(size_t)g] destinationOffset:(size_t)s * qkv_conv_slot_bytes size:qkv_conv_slot_bytes];
                [blit copyFromBuffer:ckpt_ssm[(size_t)g] sourceOffset:s_src toBuffer:gdp_ssm[(size_t)g] destinationOffset:(size_t)s * ssm_slot_bytes size:ssm_slot_bytes];
            }
            any_encoded = true;
        }
        [blit endEncoding];
        if (any_encoded) commit_async(cb);
    }
};

NemoChonkModel::NemoChonkModel() : impl(std::make_unique<Impl>()) {}
NemoChonkModel::~NemoChonkModel() = default;

void NemoChonkModel::load(const std::string& model_path, int max_seq, int chunk, int n_slots) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        cfg = NemoChonkConfig::load_from_dir(model_path);
        max_seq_len = max_seq;
        max_chunk = chunk;
        max_batch_tokens = chunk;
        max_slots = std::max(1, n_slots);
        max_blocks_per_seq = (max_seq_len + 15) / 16;
        num_kv_blocks = max_blocks_per_seq * max_slots;

        impl->init_metal();
        impl->cold_hits_ptr = &cold_hits;
        impl->cold_misses_ptr = &cold_misses;
        cold_hits = 0;
        cold_misses = 0;

        SafetensorsFile st;
        st.open(model_path);

        const int D = cfg.dim;
        const bool is_hf = st.has("model.language_model.layers.0.attention_norm.weight");

        auto resolve_block_linear_base = [&](const SafetensorsFile& s, int ms, int fs, const std::string& base_sfx) -> std::string {
            std::string kw = find_block_tensor(s, ms, fs, base_sfx + ".weight");
            if (!kw.empty()) return kw.substr(0, kw.size() - std::strlen(".weight"));
            std::string kt = find_block_tensor(s, ms, fs, base_sfx + ".trellis");
            if (!kt.empty()) return kt.substr(0, kt.size() - std::strlen(".trellis"));
            return {};
        };

        if (st.has("model.language_model.embed_tokens.trellis")) {
            const auto& et = st.info("model.language_model.embed_tokens.trellis");
            const auto& es = st.info("model.language_model.embed_tokens.signs");
            if (et.shape.size() != 2 || es.shape.size() != 2) {
                throw std::runtime_error("Expected 2D EXL3 embed_tokens trellis and signs");
            }
            const size_t n_rows = (size_t)et.shape[0];
            const size_t row_words = (size_t)et.shape[1];
            const size_t signs_elems = (size_t)es.shape[0] * (size_t)es.shape[1];
            std::vector<uint16_t> h_trellis(n_rows * row_words);
            std::vector<uint16_t> h_signs(signs_elems);
            st_read_nocache(st, "model.language_model.embed_tokens.trellis", h_trellis.data(), h_trellis.size() * sizeof(uint16_t));
            st_read_nocache(st, "model.language_model.embed_tokens.signs", h_signs.data(), h_signs.size() * sizeof(uint16_t));
            impl->tok_embeddings = impl->alloc_buf(n_rows * (size_t)D * sizeof(uint16_t));
            exl3_decode_embedding_rows_bf16(
                h_trellis.data(), h_signs.data(), n_rows, (size_t)D, row_words,
                reinterpret_cast<uint16_t*>(impl->tok_embeddings.contents));
            impl->has_exl3_weights = true;
        } else {
            std::string emb_name = st.has("tok_embeddings.weight")
                ? "tok_embeddings.weight"
                : (st.has("mm_embeddings.tok_embeddings.weight")
                    ? "mm_embeddings.tok_embeddings.weight"
                    : "model.language_model.embed_tokens.weight");
            impl->tok_embeddings = impl->upload_bf16(st, emb_name);
        }

        std::string readout_name = is_hf
            ? "model.language_model.wide_residual_readout.read_logit"
            : "wide_residual_readout.read_logit";
        std::string final_norm_name = is_hf
            ? "model.language_model.norm.weight"
            : "norm.weight";
        std::string lm_head_base = (st.has("output.weight") || st.has("output.trellis"))
            ? "output"
            : "lm_head";
        impl->final_read_logit = impl->upload_f32(st, readout_name);
        impl->final_norm = impl->upload_bf16(st, final_norm_name);
        impl->lm_head = impl->upload_linear(
            st, lm_head_base, cfg.vocab_size, D, fast_fp8,
            nemochonk_should_quantize_lm_head(fast_fp8, cfg.vocab_size, D));
        lm_head.is_fp8 = impl->lm_head.is_mxfp8();
        lm_head.rows = impl->lm_head.rows;
        lm_head.cols = impl->lm_head.cols;

        const size_t w1_bytes = (size_t)cfg.moe.expert_hidden_dim * (size_t)(cfg.moe.expert_latent_dim / 2);
        const size_t w1s_bytes = (size_t)cfg.moe.expert_hidden_dim * (size_t)(cfg.moe.expert_latent_dim / 32);
        const size_t w2_bytes = (size_t)cfg.moe.expert_latent_dim * (size_t)(cfg.moe.expert_hidden_dim / 2);
        const size_t w2s_bytes = (size_t)cfg.moe.expert_latent_dim * (size_t)(cfg.moe.expert_hidden_dim / 32);
        const int E = cfg.moe.num_experts;

        impl->blocks.resize(cfg.blocks.size());
        for (size_t b = 0; b < cfg.blocks.size(); ++b) {
            auto& bw = impl->blocks[b];
            bw.spec = cfg.blocks[b];
            int ms = bw.spec.mixer_sublayer;
            int fs = bw.spec.ffn_sublayer;
            std::string hf_lp = "model.language_model.layers." + std::to_string(b);
            if (expert_bank_layer_start >= 0) continue;

            if (is_hf) {
                bw.attn_read_logit = impl->upload_f32(st, hf_lp + ".attention_connection.reader.read_logit");
                bw.attn_write_logit = impl->upload_f32(st, hf_lp + ".attention_connection.writer.write_logit");
                bw.attn_ret_logit = impl->upload_f32(st, hf_lp + ".attention_connection.writer.retention_logit");
                bw.attn_norm = impl->upload_bf16(st, hf_lp + ".attention_norm.weight");
            } else {
                bw.attn_read_logit = impl->upload_f32(st, require_block_tensor(st, ms, fs, "attention_connection.reader.read_logit"));
                bw.attn_write_logit = impl->upload_f32(st, require_block_tensor(st, ms, fs, "attention_connection.writer.write_logit"));
                bw.attn_ret_logit = impl->upload_f32(st, require_block_tensor(st, ms, fs, "attention_connection.writer.discount.retention_logit"));
                bw.attn_norm = impl->upload_bf16(st, require_block_tensor(st, ms, fs, "attention_norm.weight"));
            }

            std::string attn_prefix = is_hf ? (hf_lp + ".mixer") : ("layers." + std::to_string(ms) + ".attention");
            std::string wq_nm = is_hf ? (attn_prefix + ".q_proj") : (attn_prefix + ".wq");
            std::string wk_nm = is_hf ? (attn_prefix + ".k_proj") : (attn_prefix + ".wk");
            std::string wv_nm = is_hf ? (attn_prefix + ".v_proj") : (attn_prefix + ".wv");
            std::string wo_nm = is_hf ? (attn_prefix + ".o_proj") : (attn_prefix + ".wo");
            std::string wog_nm = is_hf ? (attn_prefix + ".o_gate_proj") : (attn_prefix + ".wo_gate");
            std::string wdec_nm = is_hf ? (attn_prefix + ".decay_proj") : (attn_prefix + ".w_decay");
            std::string wbet_nm = is_hf ? (attn_prefix + ".beta_proj") : (attn_prefix + ".w_beta");

            if (bw.spec.mixer == NemoChonkMixerType::GDP) {
                bw.qkvg = impl->upload_concat_linear(st, {
                    {wq_nm, cfg.gdp.q_dim()},
                    {wk_nm, cfg.gdp.k_dim()},
                    {wv_nm, cfg.gdp.v_dim()},
                    {wog_nm, cfg.gdp.out_dim()}
                }, D, fast_fp8, true);
                if (bw.qkvg.rows == 0) {
                    bw.wq = impl->upload_linear(st, wq_nm, cfg.gdp.q_dim(), D, fast_fp8, true);
                    bw.wk = impl->upload_linear(st, wk_nm, cfg.gdp.k_dim(), D, fast_fp8, true);
                    bw.wv = impl->upload_linear(st, wv_nm, cfg.gdp.v_dim(), D, fast_fp8, true);
                    bw.wo_gate = impl->upload_linear(st, wog_nm, cfg.gdp.out_dim(), D, fast_fp8, true);
                }
                bw.db = impl->upload_concat_linear(st, {
                    {wdec_nm, cfg.gdp.n_v_heads},
                    {wbet_nm, cfg.gdp.n_v_heads * cfg.gdp.num_householder}
                }, D, fast_fp8, false);
                bw.wo = impl->upload_linear(st, wo_nm, D, cfg.gdp.out_dim(), fast_fp8);
                if (st.has(attn_prefix + ".conv1d.weight")) {
                    bw.qkv_conv1d = impl->upload_bf16(st, attn_prefix + ".conv1d.weight");
                } else {
                    bw.qkv_conv1d = impl->upload_concat_bf16(st, {
                        attn_prefix + ".q_conv1d.weight",
                        attn_prefix + ".k_conv1d.weight",
                        attn_prefix + ".v_conv1d.weight"
                    });
                }
                bw.A_log = impl->upload_f32(st, is_hf ? (attn_prefix + ".A_log") : (attn_prefix + ".decay.A_log"));
                bw.dt_bias = impl->upload_f32(st, is_hf ? (attn_prefix + ".dt_bias") : (attn_prefix + ".decay.dt_bias"));
                bw.o_norm = impl->upload_bf16(st, attn_prefix + ".o_norm.weight");
            } else {
                bw.qkv = impl->upload_concat_linear(st, {
                    {wq_nm, cfg.n_heads * cfg.head_dim},
                    {wk_nm, cfg.n_kv_heads * cfg.head_dim},
                    {wv_nm, cfg.n_kv_heads * cfg.head_dim}
                }, D, fast_fp8, true);
                if (bw.qkv.rows == 0) {
                    bw.wq = impl->upload_linear(st, wq_nm, cfg.n_heads * cfg.head_dim, D, fast_fp8, true);
                    bw.wk = impl->upload_linear(st, wk_nm, cfg.n_kv_heads * cfg.head_dim, D, fast_fp8, true);
                    bw.wv = impl->upload_linear(st, wv_nm, cfg.n_kv_heads * cfg.head_dim, D, fast_fp8, true);
                }
                bw.wo = impl->upload_linear(st, wo_nm, D, cfg.n_heads * cfg.head_dim, fast_fp8);
                if (bw.spec.dsa_sharing == NemoChonkDsaSharing::Full) {
                    std::string ip = is_hf ? (attn_prefix + ".indexer_") : (attn_prefix + ".indexer.");
                    bw.idx_q_norm_w = impl->upload_bf16(st, ip + "q_input_norm.weight");
                    bw.idx_q_norm_b = impl->upload_bf16(st, ip + "q_input_norm.bias");
                    bw.idx_wq_b = impl->upload_linear(st, ip + "wq_b", cfg.dsa.n_heads * cfg.dsa.head_dim, D, fast_fp8);
                    bw.idx_wk = impl->upload_linear(st, ip + "wk", cfg.dsa.head_dim, D, fast_fp8, false);
                    bw.idx_weights_proj = impl->upload_linear(st, ip + "weights_proj", cfg.dsa.n_heads, D, fast_fp8, false);
                    bw.idx_k_norm_w = impl->upload_bf16(st, ip + "k_norm.weight");
                    bw.idx_k_norm_b = impl->upload_bf16(st, ip + "k_norm.bias");
                }
            }

            if (bw.spec.ffn != NemoChonkFfnType::None) {
                if (is_hf) {
                    bw.ffn_read_logit = impl->upload_f32(st, hf_lp + ".ffn_connection.reader.read_logit");
                    bw.ffn_write_logit = impl->upload_f32(st, hf_lp + ".ffn_connection.writer.write_logit");
                    bw.ffn_ret_logit = impl->upload_f32(st, hf_lp + ".ffn_connection.writer.retention_logit");
                    bw.ffn_norm = impl->upload_bf16(st, hf_lp + ".ffn_norm.weight");
                } else {
                    bw.ffn_read_logit = impl->upload_f32(st, require_block_tensor(st, ms, fs, "ffn_connection.reader.read_logit"));
                    bw.ffn_write_logit = impl->upload_f32(st, require_block_tensor(st, ms, fs, "ffn_connection.writer.write_logit"));
                    bw.ffn_ret_logit = impl->upload_f32(st, require_block_tensor(st, ms, fs, "ffn_connection.writer.discount.retention_logit"));
                    bw.ffn_norm = impl->upload_bf16(st, require_block_tensor(st, ms, fs, "ffn_norm.weight"));
                }
            }

            if (bw.spec.ffn == NemoChonkFfnType::Dense) {
                if (is_hf) {
                    bw.dense_w1 = impl->upload_linear(st, hf_lp + ".ffn.w1", cfg.hidden_dim, D, fast_fp8);
                    bw.dense_w2 = impl->upload_linear(st, hf_lp + ".ffn.w2", D, cfg.hidden_dim, fast_fp8);
                } else {
                    std::string w1_base = resolve_block_linear_base(st, ms, fs, "ffn.ffn.w1");
                    if (w1_base.empty()) w1_base = resolve_block_linear_base(st, ms, fs, "feed_forward.w1");
                    if (w1_base.empty()) throw std::runtime_error("Missing dense FFN w1 for block " + std::to_string(b));
                    std::string ffn_base = w1_base.substr(0, w1_base.size() - std::strlen(".w1"));
                    bw.dense_w1 = impl->upload_linear(st, ffn_base + ".w1", cfg.hidden_dim, D, fast_fp8);
                    bw.dense_w2 = impl->upload_linear(st, ffn_base + ".w2", D, cfg.hidden_dim, fast_fp8);
                }
            } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
                if (is_hf) {
                    std::string fp = hf_lp + ".ffn";
                    bw.sc_read_logit = impl->upload_f32(st, fp + ".shortcut_moe_reader.read_logit");
                    bw.sc_norm = impl->upload_bf16(st, fp + ".shortcut_moe_pre_norm.weight");
                    bw.gate_w = impl->upload_bf16(st, fp + ".gate.weight");
                    if (st.has(fp + ".router_biases")) bw.router_biases = impl->upload_f32(st, fp + ".router_biases");
                    bw.down_proj = impl->upload_linear(st, fp + ".routed_expert_down_proj", cfg.moe.expert_latent_dim, D, fast_fp8);
                    bw.routed_norm = impl->upload_bf16(st, fp + ".routed_expert_norm.weight");
                    bw.up_proj = impl->upload_linear(st, fp + ".routed_expert_up_proj", D, cfg.moe.expert_latent_dim, fast_fp8);
                    bw.shared_w1 = impl->upload_linear(st, fp + ".shared_w1", cfg.moe.expert_hidden_dim, D, fast_fp8);
                    bw.shared_w2 = impl->upload_linear(st, fp + ".shared_w2", D, cfg.moe.expert_hidden_dim, fast_fp8);
                } else {
                    std::string sc_r = find_block_tensor(st, ms, fs, "shortcut_moe_reader.read_logit");
                    if (sc_r.empty()) sc_r = require_block_tensor(st, ms, fs, "shortcut_moe_connection.reader.read_logit");
                    bw.sc_read_logit = impl->upload_f32(st, sc_r);
                    bw.sc_norm = impl->upload_bf16(st, require_block_tensor(st, ms, fs, "shortcut_moe_pre_norm.weight"));
                    bw.gate_w = impl->upload_bf16(st, require_block_tensor(st, ms, fs, "gate.weight"));
                    std::string rb = find_block_tensor(st, ms, fs, "router_biases");
                    if (!rb.empty()) bw.router_biases = impl->upload_f32(st, rb);

                    std::string dp = resolve_block_linear_base(st, ms, fs, "routed_expert_down_proj");
                    if (dp.empty()) throw std::runtime_error("Missing routed_expert_down_proj for block " + std::to_string(b));
                    bw.down_proj = impl->upload_linear(st, dp, cfg.moe.expert_latent_dim, D, fast_fp8);
                    bw.routed_norm = impl->upload_bf16(st, require_block_tensor(st, ms, fs, "routed_expert_norm.weight"));
                    std::string up = resolve_block_linear_base(st, ms, fs, "routed_expert_up_proj");
                    if (up.empty()) throw std::runtime_error("Missing routed_expert_up_proj for block " + std::to_string(b));
                    bw.up_proj = impl->upload_linear(st, up, D, cfg.moe.expert_latent_dim, fast_fp8);

                    std::string sw1 = resolve_block_linear_base(st, ms, fs, "shared_experts.w1");
                    std::string sw2 = resolve_block_linear_base(st, ms, fs, "shared_experts.w2");
                    if (sw1.empty() || sw2.empty()) throw std::runtime_error("Missing shared_experts for block " + std::to_string(b));
                    bw.shared_w1 = impl->upload_linear(st, sw1, cfg.moe.expert_hidden_dim, D, fast_fp8);
                    bw.shared_w2 = impl->upload_linear(st, sw2, D, cfg.moe.expert_hidden_dim, fast_fp8);
                }
            }
        }

        const bool has_dflash2_dir = !dflash2_dir.empty() && NemoChonkDFlash2Config::is_dflash2_dir(dflash2_dir);
        if (has_dflash2_dir) {
            impl->df2_cfg = NemoChonkDFlash2Config::load_from_dir(dflash2_dir);
            if (impl->df2_cfg.hidden_size != D) {
                throw std::runtime_error("NemoChonk DFlash2 hidden_size mismatch: expected " + std::to_string(D) +
                                         ", got " + std::to_string(impl->df2_cfg.hidden_size));
            }
            int req_hot = 65536;
            if (const char* ev = std::getenv("WARPGRID_DF2_HOT_VOCAB"); ev) {
                req_hot = std::atoi(ev);
            }
            impl->df2_hot_vocab = nemochonk_dflash2_hot_vocab_size(cfg.vocab_size, req_hot);

            SafetensorsFile df2_st;
            df2_st.open(dflash2_dir);
            const auto& dc = impl->df2_cfg;
            const int n_taps = (int)dc.target_layer_ids.size();
            const int q_dim = dc.num_heads * dc.head_dim;
            const int kv_dim = dc.num_kv_heads * dc.head_dim;
            const int dyn_dim = dc.dyn_conv_dim();

            auto load_df2_lin = [&](const std::string& prefix, int rows, int cols) {
                MetalLinearWeight w;
                w.rows = rows;
                w.cols = cols;
                w.bf16 = impl->upload_bf16(df2_st, prefix + ".weight");
                return w;
            };

            impl->df2_fc = load_df2_lin("fc", D, n_taps * D);
            impl->df2_hidden_norm = impl->upload_bf16(df2_st, "hidden_norm.weight");
            impl->df2_final_norm = impl->upload_bf16(df2_st, "norm.weight");
            impl->df2_sel_hproj = load_df2_lin("candidate_selector.hidden_projection", dc.selector_rank, D);
            impl->df2_sel_pred_cb = impl->upload_bf16(df2_st, "candidate_selector.predecessor_codebook");
            impl->df2_sel_succ_cb = impl->upload_bf16(df2_st, "candidate_selector.successor_codebook");
            if (impl->lm_head.is_exl3() && impl->df2_hot_vocab < cfg.vocab_size) {
                const uint32_t bx2 = impl->lm_head.exl3_bits_x2;
                const size_t tile_bytes = (size_t)exl3_tile_bytes(bx2);
                const size_t tk_cnt = (size_t)(D / 16);
                const size_t full_row_b = (size_t)(cfg.vocab_size / 16) * tile_bytes;
                const size_t hot_row_b = (size_t)(impl->df2_hot_vocab / 16) * tile_bytes;
                impl->df2_hot_lm_head = MetalLinearWeight{};
                impl->df2_hot_lm_head.rows = impl->df2_hot_vocab;
                impl->df2_hot_lm_head.cols = D;
                impl->df2_hot_lm_head.exl3_bits_x2 = bx2;
                impl->df2_hot_lm_head.exl3_suh = impl->lm_head.exl3_suh;
                impl->df2_hot_lm_head.exl3_svh = impl->alloc_buf((size_t)impl->df2_hot_vocab * sizeof(uint16_t));
                std::memcpy(impl->df2_hot_lm_head.exl3_svh.contents, impl->lm_head.exl3_svh.contents, (size_t)impl->df2_hot_vocab * sizeof(uint16_t));
                impl->df2_hot_lm_head.exl3_trellis = impl->alloc_buf(tk_cnt * hot_row_b);
                const uint8_t* src_t = reinterpret_cast<const uint8_t*>(impl->lm_head.exl3_trellis.contents);
                uint8_t* dst_t = reinterpret_cast<uint8_t*>(impl->df2_hot_lm_head.exl3_trellis.contents);
                for (size_t tk = 0; tk < tk_cnt; ++tk) {
                    std::memcpy(dst_t + tk * hot_row_b, src_t + tk * full_row_b, hot_row_b);
                }
            } else {
                impl->df2_hot_lm_head = impl->lm_head;
                impl->df2_hot_lm_head.rows = impl->df2_hot_vocab;
            }

            impl->df2_layers.resize((size_t)dc.num_layers);
            for (int l = 0; l < dc.num_layers; ++l) {
                auto& lw = impl->df2_layers[(size_t)l];
                const std::string p = "layers." + std::to_string(l) + ".";
                lw.input_ln = impl->upload_bf16(df2_st, p + "input_layernorm.weight");
                lw.post_ln = impl->upload_bf16(df2_st, p + "post_attention_layernorm.weight");
                lw.q_norm = impl->upload_bf16(df2_st, p + "self_attn.q_norm.weight");
                lw.k_norm = impl->upload_bf16(df2_st, p + "self_attn.k_norm.weight");
                lw.attn_conv_base = impl->upload_bf16(df2_st, p + "attention_conv.base_kernel");
                lw.attn_conv_proj = load_df2_lin(p + "attention_conv.kernel_projection", dyn_dim, D);
                lw.mlp_conv_base = impl->upload_bf16(df2_st, p + "mlp_conv.base_kernel");
                lw.mlp_conv_proj = load_df2_lin(p + "mlp_conv.kernel_projection", dyn_dim, D);
                lw.q_proj = load_df2_lin(p + "self_attn.q_proj", q_dim, D);
                lw.k_proj = load_df2_lin(p + "self_attn.k_proj", kv_dim, D);
                lw.v_proj = load_df2_lin(p + "self_attn.v_proj", kv_dim, D);
                lw.o_proj = load_df2_lin(p + "self_attn.o_proj", D, q_dim);
                lw.gate_proj = load_df2_lin(p + "mlp.gate_proj", dc.intermediate_size, D);
                lw.up_proj = load_df2_lin(p + "mlp.up_proj", dc.intermediate_size, D);
                lw.down_proj = load_df2_lin(p + "mlp.down_proj", D, dc.intermediate_size);
            }

            impl->df2_layer_kv_cap.resize((size_t)dc.num_layers);
            impl->df2_k_cache.resize((size_t)dc.num_layers);
            impl->df2_v_cache.resize((size_t)dc.num_layers);
            int max_layer_cap = 0;
            for (int l = 0; l < dc.num_layers; ++l) {
                const bool is_swa = dc.layer_window(l) > 0;
                const int cap = nemochonk_dflash2_kv_cap(is_swa, dc.sliding_window, max_seq_len);
                impl->df2_layer_kv_cap[(size_t)l] = cap;
                max_layer_cap = std::max(max_layer_cap, cap);
                const size_t bytes = (size_t)max_slots * (size_t)cap * (size_t)kv_dim * 2u;
                impl->df2_k_cache[(size_t)l] = impl->alloc_buf(bytes);
                impl->df2_v_cache[(size_t)l] = impl->alloc_buf(bytes);
            }

            const int Tmax_df2 = std::max(max_chunk, std::max(kMaxVerifyT, max_slots));
            impl->df2_aux_stride = Tmax_df2;
            impl->b_aux_taps = impl->alloc_buf((size_t)n_taps * (size_t)Tmax_df2 * (size_t)D * 2u);
            impl->df2_max_ctx_cap = std::max(64, std::min(max_chunk, 256));
            impl->df2_ctx_cat = impl->alloc_buf((size_t)impl->df2_max_ctx_cap * (size_t)n_taps * (size_t)D * 2u);
            impl->df2_ctx_fc = impl->alloc_buf((size_t)impl->df2_max_ctx_cap * (size_t)D * 2u);
            impl->df2_ctx_norm = impl->alloc_buf((size_t)impl->df2_max_ctx_cap * (size_t)D * 2u);
            impl->df2_ctx_k = impl->alloc_buf((size_t)impl->df2_max_ctx_cap * (size_t)kv_dim * 2u);
            impl->df2_ctx_v = impl->alloc_buf((size_t)impl->df2_max_ctx_cap * (size_t)kv_dim * 2u);

            const int blk = dc.block_size;
            impl->df2_tok_ids = impl->alloc_buf((size_t)blk * sizeof(int32_t));
            impl->df2_res = impl->alloc_buf((size_t)blk * (size_t)D * 2u);
            impl->df2_x = impl->alloc_buf((size_t)blk * (size_t)D * 2u);
            impl->df2_xc = impl->alloc_buf((size_t)blk * (size_t)D * 2u);
            impl->df2_dyn = impl->alloc_buf((size_t)blk * (size_t)dyn_dim * 2u);
            impl->df2_q = impl->alloc_buf((size_t)blk * (size_t)q_dim * 2u);
            impl->df2_k = impl->alloc_buf((size_t)blk * (size_t)kv_dim * 2u);
            impl->df2_v = impl->alloc_buf((size_t)blk * (size_t)kv_dim * 2u);
            impl->df2_attn_out = impl->alloc_buf((size_t)blk * (size_t)q_dim * 2u);
            impl->df2_attn_part_o = impl->alloc_buf(32u * (size_t)blk * (size_t)q_dim * sizeof(float));
            impl->df2_attn_part_ml = impl->alloc_buf(32u * (size_t)blk * (size_t)dc.num_heads * 2u * sizeof(float));
            impl->df2_proj_out = impl->alloc_buf((size_t)blk * (size_t)D * 2u);
            impl->df2_mlp_g = impl->alloc_buf((size_t)blk * (size_t)dc.intermediate_size * 2u);
            impl->df2_mlp_u = impl->alloc_buf((size_t)blk * (size_t)dc.intermediate_size * 2u);
            impl->df2_logits_f32 = impl->alloc_buf((size_t)blk * (size_t)impl->df2_hot_vocab * sizeof(float));
            impl->df2_h_sel = impl->alloc_buf((size_t)blk * (size_t)dc.selector_rank * 2u);
            impl->df2_part_v = impl->alloc_buf((size_t)blk * 32u * (size_t)dc.selector_top_k * sizeof(float));
            impl->df2_part_i = impl->alloc_buf((size_t)blk * 32u * (size_t)dc.selector_top_k * sizeof(int32_t));
            impl->df2_top_v = impl->alloc_buf((size_t)blk * (size_t)dc.selector_top_k * sizeof(float));
            impl->df2_top_i = impl->alloc_buf((size_t)blk * (size_t)dc.selector_top_k * sizeof(int32_t));
            impl->df2_out_drafts = impl->alloc_buf((size_t)blk * sizeof(int32_t));
            impl->df2_out_q = impl->alloc_buf((size_t)blk * sizeof(DraftTokenDist));
            impl->df2_pending_rollbacks.reset(max_slots);
            impl->df2_precommitted_len.assign((size_t)max_slots, 0);
            impl->df2_committed_start.assign((size_t)max_slots, -1);
            impl->df2_committed_end.assign((size_t)max_slots, 0);

            impl->df2_loaded = true;
            df2.loaded = true;
            df2.block_size = dc.block_size;
            df2.swa_window = nemochonk_dflash2_server_swa_window(dc);
            df2.kv_cap = max_layer_cap;
            draft_k = (draft_k > 0) ? std::min(draft_k, std::min(dc.block_size - 1, kMaxVerifyT - 1))
                                    : std::min(3, std::min(dc.block_size - 1, kMaxVerifyT - 1));
            fprintf(stderr,
                    "[warpgrid] NemoChonk DFlash2 Metal loaded (%d layers, block=%d, mask=%d, conv_k=%d, top_k=%d, hot_vocab=%d, swa_srv=%d)\n",
                    dc.num_layers, dc.block_size, dc.mask_token_id, dc.conv_kernel_size, dc.selector_top_k,
                    impl->df2_hot_vocab, df2.swa_window);
        }

        SafetensorsFile ext_mtp_st;
        const bool has_ext_mtp = !df2.loaded && !dflash2_dir.empty() && !has_dflash2_dir;
        if (has_ext_mtp) {
            ext_mtp_st.open(dflash2_dir);
        }
        const SafetensorsFile& mst = has_ext_mtp ? ext_mtp_st : st;
        const bool mtp_is_hf = mst.has("mtp.fc.weight") || mst.has("mtp.fc.trellis");
        const bool has_mtp_weights = mtp_is_hf || mst.has("mtp_linear.weight") || mst.has("mtp_linear.trellis");

        if (!df2.loaded && (cfg.mtp.enabled || has_ext_mtp) && draft_k > 0 && has_mtp_weights) {
            NemoChonkEagle3Overlay e3_ov;
            if (!eagle3_path.empty()) {
                e3_ov.open(eagle3_path);
                fprintf(stderr, "[warpgrid] NemoChonk EAGLE3 overlay: %s\n", eagle3_path.c_str());
            }
            auto upload_mtp_bf16 = [&](const std::string& ov_key, const std::string& base_key) {
                std::string k;
                const SafetensorsFile* src = e3_ov.resolve_tensor(mst, ov_key, base_key, k);
                return impl->upload_bf16(*src, k);
            };
            auto upload_mtp_lin = [&](const std::string& ov_base, const std::string& base_name,
                                      int rows, int cols, bool allow_fp8, bool want_nv4) {
                std::string b;
                const SafetensorsFile* src = e3_ov.resolve_linear(mst, ov_base, base_name, b);
                return impl->upload_linear(*src, b, rows, cols, fast_fp8, allow_fp8, want_nv4);
            };

            impl->mtp.loaded = true;
            mtp.loaded = true;
            draft_k = std::min(draft_k, kMaxVerifyT - 1);
            impl->mtp.norm_e = upload_mtp_bf16("mtp_norm_e.weight", mtp_is_hf ? "mtp.pre_fc_norm_embedding.weight" : "mtp_norm_e.weight");
            impl->mtp.norm_h = upload_mtp_bf16("mtp_norm_h.weight", mtp_is_hf ? "mtp.pre_fc_norm_hidden.weight" : "mtp_norm_h.weight");
            impl->mtp.norm_out = upload_mtp_bf16("mtp_norm.weight", mtp_is_hf ? "mtp.norm.weight" : "mtp_norm.weight");
            impl->mtp.mtp_linear = upload_mtp_lin("mtp_linear", mtp_is_hf ? "mtp.fc" : "mtp_linear", D, 2 * D, true, draft_nvfp4);

            const SafetensorsFile* tap_st = nullptr;
            if (e3_ov.has_3tap(mst, tap_st)) {
                NemoChonkEagle3Overlay::validate_3tap_shape(*tap_st, D);
                impl->mtp.fc_3tap = impl->upload_linear(*tap_st, "mtp_fc_3tap", D, 3 * D, fast_fp8, true, draft_nvfp4);
                impl->mtp.has_3tap = true;
                mtp.has_3tap = true;
                fprintf(stderr, "[warpgrid] NemoChonk EAGLE3 3-Tap loaded: mtp_fc_3tap [%d x %d] (blocks {%d, %d, final})\n",
                        D, 3 * D, kNemoChonkEagle3TapBlock0, kNemoChonkEagle3TapBlock1);
            }

            auto& ml = impl->mtp.layer;
            ml.spec.mixer = NemoChonkMixerType::DSA;
            ml.spec.dsa_sharing = NemoChonkDsaSharing::Full;
            ml.spec.ffn = NemoChonkFfnType::MoE;
            ml.spec.moe_idx = cfg.num_moe_blocks;

            std::string mp = mtp_is_hf ? "mtp.layers.0" : "mtp_layers.0";
            ml.attn_norm = upload_mtp_bf16("mtp_layers.0.attention_norm.weight", mp + ".attention_norm.weight");
            std::string ap = mtp_is_hf ? (mp + ".mixer") : (mp + ".attention");
            std::string mq = mtp_is_hf ? (ap + ".q_proj") : (ap + ".wq");
            std::string mk = mtp_is_hf ? (ap + ".k_proj") : (ap + ".wk");
            std::string mv = mtp_is_hf ? (ap + ".v_proj") : (ap + ".wv");
            std::string mo = mtp_is_hf ? (ap + ".o_proj") : (ap + ".wo");
            ml.wq = upload_mtp_lin("mtp_layers.0.attention.wq", mq, cfg.n_heads * cfg.head_dim, D, true, draft_nvfp4);
            ml.wk = upload_mtp_lin("mtp_layers.0.attention.wk", mk, cfg.n_kv_heads * cfg.head_dim, D, true, draft_nvfp4);
            ml.wv = upload_mtp_lin("mtp_layers.0.attention.wv", mv, cfg.n_kv_heads * cfg.head_dim, D, true, draft_nvfp4);
            ml.wo = upload_mtp_lin("mtp_layers.0.attention.wo", mo, D, cfg.n_heads * cfg.head_dim, true, draft_nvfp4);

            std::string ip = mtp_is_hf ? (ap + ".indexer_") : (ap + ".indexer.");
            ml.idx_q_norm_w = upload_mtp_bf16("mtp_layers.0.attention.indexer.q_input_norm.weight", ip + "q_input_norm.weight");
            ml.idx_q_norm_b = upload_mtp_bf16("mtp_layers.0.attention.indexer.q_input_norm.bias", ip + "q_input_norm.bias");
            ml.idx_wq_b = upload_mtp_lin("mtp_layers.0.attention.indexer.wq_b", ip + "wq_b", cfg.mtp.dsa_n_heads * cfg.mtp.dsa_head_dim, D, true, false);
            ml.idx_wk = upload_mtp_lin("mtp_layers.0.attention.indexer.wk", ip + "wk", cfg.mtp.dsa_head_dim, D, false, false);
            ml.idx_weights_proj = upload_mtp_lin("mtp_layers.0.attention.indexer.weights_proj", ip + "weights_proj", cfg.mtp.dsa_n_heads, D, false, false);
            ml.idx_k_norm_w = upload_mtp_bf16("mtp_layers.0.attention.indexer.k_norm.weight", ip + "k_norm.weight");
            ml.idx_k_norm_b = upload_mtp_bf16("mtp_layers.0.attention.indexer.k_norm.bias", ip + "k_norm.bias");

            ml.ffn_norm = upload_mtp_bf16("mtp_layers.0.ffn_norm.weight", mp + ".ffn_norm.weight");
            std::string mfp = mtp_is_hf ? (mp + ".ffn") : mp;
            if ((e3_ov.active() && e3_ov.st.has("mtp_layers.0.shortcut_moe_pre_norm.weight")) ||
                mst.has(mfp + ".shortcut_moe_pre_norm.weight")) {
                ml.sc_norm = upload_mtp_bf16("mtp_layers.0.shortcut_moe_pre_norm.weight", mfp + ".shortcut_moe_pre_norm.weight");
            }
            const std::string mtp_gate_name = mfp + ".gate.weight";
            std::string gate_chosen_key;
            const SafetensorsFile* gate_src = e3_ov.resolve_tensor(mst, "mtp_layers.0.gate.weight", mtp_gate_name, gate_chosen_key);
            int mtp_nexp = E;
            if (gate_src->has(gate_chosen_key)) {
                const auto& gi = gate_src->info(gate_chosen_key);
                if (!gi.shape.empty() && gi.shape[0] > 0) {
                    mtp_nexp = (int)gi.shape[0];
                }
            }
            const auto mtp_ep = nemochonk_mtp_expert_plan(mtp_nexp, E, 1, 0);
            impl->mtp.num_experts = mtp_ep.num_experts;
            mtp.num_experts = mtp_ep.num_experts;

            ml.gate_w = impl->upload_bf16(*gate_src, gate_chosen_key);
            if (mst.has(mfp + ".router_biases")) ml.router_biases = impl->upload_f32(mst, mfp + ".router_biases");
            ml.down_proj = upload_mtp_lin("mtp_layers.0.routed_expert_down_proj", mfp + ".routed_expert_down_proj", cfg.moe.expert_latent_dim, D, true, draft_nvfp4);
            ml.routed_norm = upload_mtp_bf16("mtp_layers.0.routed_expert_norm.weight", mfp + ".routed_expert_norm.weight");
            ml.up_proj = upload_mtp_lin("mtp_layers.0.routed_expert_up_proj", mfp + ".routed_expert_up_proj", D, cfg.moe.expert_latent_dim, true, draft_nvfp4);
            ml.shared_w1 = upload_mtp_lin("mtp_layers.0.shared_experts.w1", mtp_is_hf ? (mfp + ".shared_w1") : (mfp + ".shared_experts.w1"), cfg.moe.expert_hidden_dim, D, true, draft_nvfp4);
            ml.shared_w2 = upload_mtp_lin("mtp_layers.0.shared_experts.w2", mtp_is_hf ? (mfp + ".shared_w2") : (mfp + ".shared_experts.w2"), D, cfg.moe.expert_hidden_dim, true, draft_nvfp4);

            const int dv = nemochonk_resolve_mtp_draft_vocab(cfg.vocab_size, mtp_draft_vocab);
            if (dv > 0) {
                auto ids = nemochonk_build_mtp_shortlist_ids(cfg.vocab_size, dv);
                auto& dh = impl->mtp.draft_head;
                dh.rows = dv;
                dh.cols = D;
                dh.is_identity = nemochonk_is_identity_shortlist(ids);
                if (!dh.is_identity) {
                    dh.row_to_vocab = impl->alloc_buf((size_t)dv * sizeof(int32_t));
                    std::memcpy(dh.row_to_vocab.contents, ids.data(), (size_t)dv * sizeof(int32_t));
                }
                if (impl->lm_head.is_exl3() && dh.is_identity) {
                    const uint32_t bx2 = impl->lm_head.exl3_bits_x2;
                    const size_t tile_bytes = (size_t)exl3_tile_bytes(bx2);
                    const size_t tk_cnt = (size_t)(D / 16);
                    const size_t full_row_b = (size_t)(cfg.vocab_size / 16) * tile_bytes;
                    const size_t hot_row_b = (size_t)(dv / 16) * tile_bytes;
                    dh.exl3_hot = MetalLinearWeight{};
                    dh.exl3_hot.rows = dv;
                    dh.exl3_hot.cols = D;
                    dh.exl3_hot.exl3_bits_x2 = bx2;
                    dh.exl3_hot.exl3_suh = impl->lm_head.exl3_suh;
                    dh.exl3_hot.exl3_svh = impl->alloc_buf((size_t)dv * sizeof(uint16_t));
                    std::memcpy(dh.exl3_hot.exl3_svh.contents, impl->lm_head.exl3_svh.contents, (size_t)dv * sizeof(uint16_t));
                    dh.exl3_hot.exl3_trellis = impl->alloc_buf(tk_cnt * hot_row_b);
                    const uint8_t* src_t = reinterpret_cast<const uint8_t*>(impl->lm_head.exl3_trellis.contents);
                    uint8_t* dst_t = reinterpret_cast<uint8_t*>(dh.exl3_hot.exl3_trellis.contents);
                    for (size_t tk = 0; tk < tk_cnt; ++tk) {
                        std::memcpy(dst_t + tk * hot_row_b, src_t + tk * full_row_b, hot_row_b);
                    }
                    mtp.draft_vocab = dv;
                    fprintf(stderr, "[warpgrid] NemoChonk MTP draft shortlist LM head: %d / %d rows (EXL3, %.1f MB)\n",
                            dv, cfg.vocab_size, static_cast<double>(tk_cnt * hot_row_b) / (1024.0 * 1024.0));
                } else if (st.has(lm_head_base + ".weight")) {
                    std::vector<uint8_t> h_q4;
                    std::vector<uint16_t> h_sc;
                    if (nemochonk_build_q4_draft_head_host(st, lm_head_base, D, ids, dh.is_identity, h_q4, h_sc)) {
                        const size_t q4_bytes = h_q4.size();
                        const size_t sc_bytes = h_sc.size() * sizeof(uint16_t);
                        dh.q4_w = impl->alloc_buf(q4_bytes);
                        dh.q4_sc = impl->alloc_buf(sc_bytes);
                        std::memcpy(dh.q4_w.contents, h_q4.data(), q4_bytes);
                        std::memcpy(dh.q4_sc.contents, h_sc.data(), sc_bytes);
                        mtp.draft_vocab = dv;
                        fprintf(stderr, "[warpgrid] NemoChonk MTP draft shortlist LM head: %d / %d rows (Q4_0, %.1f MB)\n",
                                dv, cfg.vocab_size, static_cast<double>(q4_bytes + sc_bytes) / (1024.0 * 1024.0));
                    } else {
                        dh = MetalMtpDraftHead{};
                    }
                } else {
                    dh = MetalMtpDraftHead{};
                }
            }
        }

        if (!df2.loaded && !mtp.loaded) {
            if (spec_ngram) draft_k = (draft_k > 0) ? std::min(draft_k, kMaxVerifyT - 1) : (kMaxVerifyT - 1);
            else draft_k = 0;
        }
        const bool spec_enabled = df2.loaded || mtp.loaded || spec_ngram;
        if (spec_ngram) {
            impl->ngram_drafters.resize((size_t)max_slots);
            for (auto& nd : impl->ngram_drafters) nd.set_vocab_size(cfg.vocab_size);
        }

        const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
        impl->qkv_conv_slot_bytes = (size_t)cfg.gdp.conv_dim() * (size_t)conv_state_len * 2u;
        impl->ssm_slot_bytes = (size_t)cfg.gdp.n_v_heads * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * 4u;
        impl->idx_cache_slot_bytes = (size_t)max_seq_len * kNcIndexerRowBytes;
        impl->kv_cache_slot_bytes = (size_t)max_seq_len * kNcKvRowBytes;

        impl->verify_cp_width = nemochonk_metal_verify_cp_width(spec_enabled, draft_k, kMaxVerifyT);
        impl->gdp_qkv_conv.resize((size_t)cfg.num_gdp_blocks);
        impl->gdp_ssm.resize((size_t)cfg.num_gdp_blocks);
        if (spec_enabled && impl->verify_cp_width > 0) {
            impl->ckpt_qkv_conv.resize((size_t)cfg.num_gdp_blocks);
            impl->ckpt_ssm.resize((size_t)cfg.num_gdp_blocks);
        }
        for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
            impl->gdp_qkv_conv[(size_t)g] = impl->alloc_buf((size_t)max_slots * impl->qkv_conv_slot_bytes);
            impl->gdp_ssm[(size_t)g] = impl->alloc_buf((size_t)max_slots * impl->ssm_slot_bytes);
            if (spec_enabled && impl->verify_cp_width > 0) {
                impl->ckpt_qkv_conv[(size_t)g] = impl->alloc_buf((size_t)max_slots * (size_t)impl->verify_cp_width * impl->qkv_conv_slot_bytes);
                impl->ckpt_ssm[(size_t)g] = impl->alloc_buf((size_t)max_slots * (size_t)impl->verify_cp_width * impl->ssm_slot_bytes);
            }
        }
        impl->dsa_idx_k_cache.resize((size_t)cfg.num_dsa_indexers);
        for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
            impl->dsa_idx_k_cache[(size_t)ix] = impl->alloc_buf((size_t)max_slots * impl->idx_cache_slot_bytes);
        }
        impl->dsa_kv_cache.resize((size_t)cfg.num_dsa_blocks);
        for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
            impl->dsa_kv_cache[(size_t)d] = impl->alloc_buf((size_t)max_slots * impl->kv_cache_slot_bytes);
        }
        max_packed_verify_rows = supports_mtp_tap_ring()
            ? std::min(kMaxPackedVerifyRows, std::max(kMaxVerifyT, max_slots * (kElasticMaxDraftK + 1)))
            : kMaxVerifyT;
        if (mtp.loaded) {
            impl->mtp_idx_k_cache = impl->alloc_buf((size_t)max_slots * impl->idx_cache_slot_bytes);
            impl->mtp_kv_cache = impl->alloc_buf((size_t)max_slots * impl->kv_cache_slot_bytes);
            impl->mtp_last_hidden = impl->alloc_buf((size_t)max_slots * (size_t)D * 2u);
            if (supports_mtp_tap_ring()) {
                impl->mtp_tap_ring = impl->alloc_buf(mtp_tap_ring_bytes(max_slots, D, mtp.has_3tap));
                impl->d_mtp_ring_widx = impl->alloc_buf((size_t)max_slots * sizeof(int32_t));
                impl->d_ragged_slots = impl->alloc_buf((size_t)max_slots * sizeof(int32_t));
                impl->d_ragged_offsets = impl->alloc_buf((size_t)max_slots * sizeof(int32_t));
                impl->d_ragged_lens = impl->alloc_buf((size_t)max_slots * sizeof(int32_t));
            }
        }
        impl->slot_flags.resize((size_t)max_slots);
        impl->slot_block_table.assign((size_t)max_slots, {});
        impl->slot_prefilled_pos.assign((size_t)max_slots, 0);
        impl->slot_saved_blocks.assign((size_t)max_slots, 0);
        max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
        num_kv_blocks = max_slots * max_blocks_per_seq;
        num_snapshots = 0;
        for (int s = 0; s < max_slots; ++s) reset_cache(s);

        const int elastic_min_t = supports_mtp_tap_ring()
            ? std::max(kMtpTapRingCap, max_packed_verify_rows)
            : 0;
        const int Tmax = std::max({max_chunk, kMaxVerifyT, max_slots, elastic_min_t});
        const int batch_row_cap = std::max(max_slots, max_packed_verify_rows);
        impl->d_tok_ids = impl->alloc_buf((size_t)Tmax * sizeof(int32_t));
        impl->d_batch_slots = impl->alloc_buf((size_t)batch_row_cap * sizeof(int32_t));
        impl->d_batch_pos = impl->alloc_buf((size_t)batch_row_cap * sizeof(int32_t));
        impl->d_argmax = impl->alloc_buf((size_t)batch_row_cap * sizeof(int32_t));
        impl->d_streams = impl->alloc_buf((size_t)Tmax * (size_t)cfg.num_residuals * (size_t)D * 2u);
        impl->d_norm = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);
        impl->d_sc_norm = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);
        impl->d_mixer_out = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);
        impl->d_ffn_out = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);
        impl->d_shared_out = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);

        int max_qkvg = std::max(cfg.gdp.conv_dim() + cfg.gdp.out_dim(), (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim);
        impl->d_qkvg = impl->alloc_buf((size_t)Tmax * (size_t)max_qkvg * 2u);
        impl->d_db = impl->alloc_buf((size_t)Tmax * (size_t)(cfg.gdp.n_v_heads * (1 + cfg.gdp.num_householder)) * 2u);
        const int max_q_dim = std::max(cfg.n_heads * cfg.head_dim, cfg.gdp.q_dim());
        const int max_k_dim = std::max(cfg.n_kv_heads * cfg.head_dim, cfg.gdp.k_dim());
        const int max_v_dim = std::max(cfg.n_kv_heads * cfg.head_dim, cfg.gdp.v_dim());
        impl->d_q = impl->alloc_buf((size_t)Tmax * (size_t)max_q_dim * 2u);
        impl->d_k = impl->alloc_buf((size_t)Tmax * (size_t)max_k_dim * 2u);
        impl->d_v = impl->alloc_buf((size_t)Tmax * (size_t)max_v_dim * 2u);
        impl->d_q_conv = impl->alloc_buf((size_t)Tmax * (size_t)cfg.gdp.q_dim() * 2u);
        impl->d_k_conv = impl->alloc_buf((size_t)Tmax * (size_t)cfg.gdp.k_dim() * 2u);
        impl->d_v_conv = impl->alloc_buf((size_t)Tmax * (size_t)cfg.gdp.v_dim() * 2u);
        impl->d_gate = impl->alloc_buf((size_t)Tmax * (size_t)cfg.gdp.out_dim() * 2u);
        impl->d_decay = impl->alloc_buf((size_t)Tmax * (size_t)cfg.gdp.n_v_heads * 2u);
        impl->d_beta = impl->alloc_buf((size_t)Tmax * (size_t)cfg.gdp.n_v_heads * (size_t)cfg.gdp.num_householder * 2u);
        impl->d_attn_out = impl->alloc_buf((size_t)Tmax * (size_t)std::max(cfg.gdp.out_dim(), cfg.n_heads * cfg.head_dim) * 2u);
        impl->d_mqa_part_o = impl->alloc_buf(8u * (size_t)kMaxVerifyT * (size_t)cfg.n_heads * (size_t)cfg.head_dim * sizeof(float));
        impl->d_mqa_part_ml = impl->alloc_buf(8u * (size_t)kMaxVerifyT * (size_t)cfg.n_heads * 2u * sizeof(float));
        impl->d_attn_normed = impl->alloc_buf((size_t)Tmax * (size_t)cfg.gdp.out_dim() * 2u);

        int max_idx_h = mtp.loaded ? std::max(cfg.dsa.n_heads, cfg.mtp.dsa_n_heads) : cfg.dsa.n_heads;
        int max_idx_d = mtp.loaded ? std::max(cfg.dsa.head_dim, cfg.mtp.dsa_head_dim) : cfg.dsa.head_dim;
        int max_idx_topk = mtp.loaded ? std::max(cfg.dsa.topk, cfg.mtp.dsa_topk) : cfg.dsa.topk;
        impl->d_idx_qin = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);
        impl->d_idx_q = impl->alloc_buf((size_t)Tmax * (size_t)max_idx_h * (size_t)max_idx_d * 2u);
        impl->d_idx_k = impl->alloc_buf((size_t)Tmax * (size_t)max_idx_d * 2u);
        impl->d_idx_w = impl->alloc_buf((size_t)Tmax * (size_t)max_idx_h * 2u);
        impl->d_idx_q_fp8 = impl->alloc_buf((size_t)Tmax * (size_t)max_idx_h * (size_t)max_idx_d);
        impl->d_idx_w_scaled = impl->alloc_buf((size_t)Tmax * (size_t)max_idx_h * 4u);
        impl->d_idx_scores = impl->alloc_buf((size_t)Tmax * (size_t)max_seq_len * 4u);
        impl->d_topk_indices = impl->alloc_buf((size_t)Tmax * (size_t)max_idx_topk * 4u);

        const int max_router_E = mtp.loaded ? std::max(E, impl->mtp.num_experts) : E;
        int max_inter = std::max(cfg.hidden_dim, cfg.moe.expert_hidden_dim);
        impl->d_dense_inter = impl->alloc_buf((size_t)Tmax * (size_t)max_inter * 2u);
        impl->d_router_logits = impl->alloc_buf((size_t)Tmax * (size_t)max_router_E * 4u);
        impl->d_moe_ids = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * 4u);
        impl->d_moe_slot_ids = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * 4u);
        impl->d_moe_wts = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * 4u);
        impl->d_h_lat = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.expert_latent_dim * 2u);
        impl->d_moe_inter = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * (size_t)cfg.moe.expert_hidden_dim * 2u);
        impl->d_moe_pair_out = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * (size_t)cfg.moe.expert_latent_dim * 4u);
        impl->d_moe_exp_offsets = impl->alloc_buf((size_t)(max_router_E + 1) * 4u);
        impl->d_moe_sorted_pairs = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * 4u);
        impl->d_moe_active_exps = impl->alloc_buf((size_t)max_router_E * 4u);
        impl->d_moe_active_count = impl->alloc_buf(16u);
        impl->d_y_lat = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.expert_latent_dim * 2u);
        impl->d_y_lat_normed = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.expert_latent_dim * 2u);

        int logits_rows = std::max(max_slots, spec_enabled ? max_packed_verify_rows : 1);
        impl->d_logits = impl->alloc_buf((size_t)logits_rows * (size_t)cfg.vocab_size * 4u);
        if (spec_enabled) {
            impl->d_verify_h = impl->alloc_buf((size_t)max_packed_verify_rows * (size_t)D * 2u);
        }
        if (mtp.loaded) {
            impl->d_mtp_e = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);
            impl->d_mtp_h = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);
            impl->d_mtp_eh = impl->alloc_buf((size_t)Tmax * 2u * (size_t)D * 2u);
            impl->d_mtp_res = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);
            if (mtp.has_3tap) {
                impl->d_e3_taps = impl->alloc_buf((size_t)Tmax * 3u * (size_t)D * 2u);
                impl->d_e3_hcat = impl->alloc_buf((size_t)Tmax * 3u * (size_t)D * 2u);
                impl->d_e3_delta = impl->alloc_buf((size_t)Tmax * (size_t)D * 2u);
            }
            impl->d_mtp_tok = impl->alloc_buf((size_t)kMaxVerifyT * 4u);
            impl->d_chain_verify_pos = impl->alloc_buf(sizeof(int32_t));
            impl->d_chain_acc = impl->alloc_buf(sizeof(int32_t));
            impl->d_chain_emitted = impl->alloc_buf(sizeof(int32_t));
            impl->d_chain_next_anchor = impl->alloc_buf(sizeof(int32_t));
            impl->d_chain_mtp_pos = impl->alloc_buf((size_t)kMaxVerifyT * sizeof(int32_t));
        }

        auto first_exp_tname = [&](const char* sfx) -> std::string {
            for (size_t b = 0; b < impl->blocks.size(); ++b) {
                const auto& sp = impl->blocks[b].spec;
                if (sp.ffn != NemoChonkFfnType::MoE) continue;
                if (is_hf) {
                    return "model.language_model.layers." + std::to_string(b) + ".ffn.experts.0." + sfx;
                }
                return find_block_tensor(st, sp.mixer_sublayer, sp.ffn_sublayer, std::string("experts.0.") + sfx);
            }
            return {};
        };
        std::string sample_w1_tr = first_exp_tname("w1.trellis");
        const bool routed_is_exl3 = !sample_w1_tr.empty() && st.has(sample_w1_tr);
        uint32_t max_w1_bx2 = 0u, max_w2_bx2 = 0u;
        uint32_t max_exl3_inter = 0u;
        size_t exact_full_exp_b = 0u;
        size_t mtp_resident_exp_b = 0u;
        size_t dyn_slot_all_layers_b_scanned = 0u;
        std::vector<size_t> per_exp_across_layers((size_t)E, 0u);
        size_t peer_fallback_reserve_b = 0u;
        if (routed_is_exl3) {
            auto scan_layer = [&](const SafetensorsFile& src_st, int n_exp_layer, bool track_per_exp, size_t& accum_bytes, auto&& tname_fn) {
                size_t layer_max_w1_b = 0u, layer_max_w2_b = 0u;
                uint32_t layer_max_inter = 0u;
                for (int e = 0; e < n_exp_layer; ++e) {
                    const std::string k1 = tname_fn(e, "w1.trellis");
                    const std::string k2 = tname_fn(e, "w2.trellis");
                    const std::string k1_svh = tname_fn(e, "w1.svh");
                    const std::string k2_suh = tname_fn(e, "w2.suh");
                    const auto& i1 = src_st.info(k1);
                    const auto& i2 = src_st.info(k2);
                    const uint32_t b1 = exl3_bits_x2_from_trellis_dim2(i1.shape[2], k1);
                    const uint32_t b2 = exl3_bits_x2_from_trellis_dim2(i2.shape[2], k2);
                    const uint32_t Ie = exl3_validate_expert_hidden_dim(
                        i1.shape, i2.shape, src_st.info(k1_svh).shape, src_st.info(k2_suh).shape,
                        (uint32_t)cfg.moe.expert_latent_dim, k1);
                    if (b1 > max_w1_bx2) max_w1_bx2 = b1;
                    if (b2 > max_w2_bx2) max_w2_bx2 = b2;
                    if (Ie > max_exl3_inter) max_exl3_inter = Ie;
                    if (Ie > layer_max_inter) layer_max_inter = Ie;
                    const size_t w1_b = exl3_matrix_trellis_bytes(Ie, (uint32_t)cfg.moe.expert_latent_dim, b1);
                    const size_t w2_b = exl3_matrix_trellis_bytes((uint32_t)cfg.moe.expert_latent_dim, Ie, b2);
                    if (w1_b > layer_max_w1_b) layer_max_w1_b = w1_b;
                    if (w2_b > layer_max_w2_b) layer_max_w2_b = w2_b;
                    const size_t suh_svh_b = ((size_t)cfg.moe.expert_latent_dim + (size_t)Ie) * 2u * sizeof(uint16_t);
                    const size_t eb = w1_b + w2_b + suh_svh_b;
                    if (track_per_exp && e < E) per_exp_across_layers[(size_t)e] += eb;
                    accum_bytes += eb;
                }
                if (track_per_exp) {
                    dyn_slot_all_layers_b_scanned +=
                        layer_max_w1_b + layer_max_w2_b +
                        ((size_t)cfg.moe.expert_latent_dim + (size_t)layer_max_inter) * 2u * sizeof(uint16_t);
                }
            };
            const int k_min_scan = std::max(16, cfg.moe.num_experts_per_tok);
            for (size_t b = 0; b < cfg.blocks.size(); ++b) {
                const auto& sp = cfg.blocks[b];
                if (sp.ffn != NemoChonkFfnType::MoE) continue;
                if (expert_bank_layer_start >= 0 && ((int)b < expert_bank_layer_start || (int)b > expert_bank_layer_end)) continue;
                const bool peer_cold_blk =
                    (expert_bank_layer_start < 0) &&
                    (nemochonk_effective_layer_cold_moe_pct((int)b, cold_moe_pct, peer_owned_layers, auto_peer_cold_moe) == 100);
                if (peer_cold_blk) {
                    size_t blk_dummy = 0u;
                    const size_t before_dyn = dyn_slot_all_layers_b_scanned;
                    scan_layer(st, E, false, blk_dummy, [&](int e, const char* sfx) -> std::string {
                        if (is_hf) {
                            return "model.language_model.layers." + std::to_string(b) + ".ffn.experts." + std::to_string(e) + "." + sfx;
                        }
                        return find_block_tensor(st, sp.mixer_sublayer, sp.ffn_sublayer, "experts." + std::to_string(e) + "." + sfx);
                    });
                    (void)before_dyn;
                    const size_t avg_eb = (E > 0) ? (blk_dummy / (size_t)E) : 0u;
                    peer_fallback_reserve_b += (size_t)std::min(E, k_min_scan) * avg_eb;
                    continue;
                }
                scan_layer(st, E, true, exact_full_exp_b, [&](int e, const char* sfx) -> std::string {
                    if (is_hf) {
                        return "model.language_model.layers." + std::to_string(b) + ".ffn.experts." + std::to_string(e) + "." + sfx;
                    }
                    return find_block_tensor(st, sp.mixer_sublayer, sp.ffn_sublayer, "experts." + std::to_string(e) + "." + sfx);
                });
            }
            if (mtp.loaded) {
                const SafetensorsFile& mst = has_ext_mtp ? ext_mtp_st : st;
                const std::string mtp_pfx = mst.has("model.mtp.layers.0.ffn.experts.0.w1.trellis")
                    ? "model.mtp.layers.0.ffn.experts."
                    : (mst.has("mtp.layers.0.ffn.experts.0.w1.trellis")
                        ? "mtp.layers.0.ffn.experts."
                        : "mtp_layers.0.experts.");
                if (mst.has(mtp_pfx + "0.w1.trellis")) {
                    scan_layer(mst, impl->mtp.num_experts, false, mtp_resident_exp_b, [&](int e, const char* sfx) -> std::string {
                        return mtp_pfx + std::to_string(e) + "." + sfx;
                    });
                } else {
                    mtp_resident_exp_b = (size_t)impl->mtp.num_experts * (w1_bytes + w1s_bytes + w2_bytes + w2s_bytes);
                }
            }
            impl->has_exl3_weights = true;
        } else if (mtp.loaded) {
            mtp_resident_exp_b = (size_t)impl->mtp.num_experts * (w1_bytes + w1s_bytes + w2_bytes + w2s_bytes);
        }

        if (impl->has_exl3_weights) {
            const int exl3_inter_cap = std::max(cfg.moe.expert_hidden_dim, (int)max_exl3_inter);
            const size_t max_lin_k = (size_t)std::max({
                2 * D, cfg.hidden_dim, exl3_inter_cap,
                cfg.gdp.q_dim(), cfg.gdp.k_dim(), cfg.gdp.v_dim(),
                cfg.n_heads * cfg.head_dim
            });
            const size_t max_lin_n = (size_t)std::max({
                cfg.hidden_dim, exl3_inter_cap,
                cfg.gdp.q_dim(), cfg.gdp.k_dim(), cfg.gdp.v_dim(),
                cfg.n_heads * cfg.head_dim
            });
            const size_t xh_elems = std::max(
                (size_t)Tmax * max_lin_k,
                (size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * (size_t)std::max(cfg.moe.expert_latent_dim, exl3_inter_cap));
            const size_t yh_elems = std::max({
                (size_t)Tmax * max_lin_n,
                (size_t)logits_rows * (size_t)cfg.vocab_size,
                (size_t)16u * 8u * max_lin_n,
                (size_t)8u * (size_t)cfg.moe.num_experts_per_tok * (size_t)cfg.moe.expert_latent_dim
            });
            impl->b_exl3_xh = impl->alloc_buf(xh_elems * sizeof(uint16_t));
            impl->b_exl3_yh = impl->alloc_buf(yh_elems * sizeof(float));
            impl->b_exl3_moe_inter = impl->alloc_buf((size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * (size_t)exl3_inter_cap * sizeof(float));
        }

        const size_t rec_ws = (size_t)[impl->dev recommendedMaxWorkingSetSize];
        const size_t safe_budget = (rec_ws > 0u) ? (size_t)((double)rec_ws * 0.80) : (86ull * 1024ull * 1024ull * 1024ull);
        int num_target_moe_layers = 0;
        int num_peer_cold_moe_layers = 0;
        for (size_t b = 0; b < cfg.blocks.size(); ++b) {
            if (cfg.blocks[b].ffn != NemoChonkFfnType::MoE) continue;
            if (expert_bank_layer_start >= 0) {
                if ((int)b >= expert_bank_layer_start && (int)b <= expert_bank_layer_end) {
                    ++num_target_moe_layers;
                }
            } else if (nemochonk_effective_layer_cold_moe_pct((int)b, cold_moe_pct, peer_owned_layers, auto_peer_cold_moe) == 100 &&
                       !peer_owned_layers.empty()) {
                ++num_peer_cold_moe_layers;
            } else {
                ++num_target_moe_layers;
            }
        }
        if (num_target_moe_layers <= 0) num_target_moe_layers = 1;
        const size_t mxfp4_peer_fallback_b = routed_is_exl3
            ? 0u
            : ((size_t)num_peer_cold_moe_layers * (size_t)std::min(E, std::max(16, cfg.moe.num_experts_per_tok)) * (w1_bytes + w1s_bytes + w2_bytes + w2s_bytes));
        const size_t fixed_with_mtp_bytes = impl->total_alloc_bytes + mtp_resident_exp_b + mxfp4_peer_fallback_b + peer_fallback_reserve_b;
        if (routed_is_exl3) {
            std::vector<size_t> prefix_exp_b((size_t)E + 1u, 0u);
            for (int e = 0; e < E; ++e) {
                prefix_exp_b[(size_t)e + 1u] = prefix_exp_b[(size_t)e] + per_exp_across_layers[(size_t)e];
            }
            const int plan_inter = (max_exl3_inter > 0u) ? (int)max_exl3_inter : cfg.moe.expert_hidden_dim;
            const int k_min = std::max(16, cfg.moe.num_experts_per_tok);
            const size_t max_exp_b = NemoChonkColdMoePlan::make_exl3(
                E, 0, plan_inter, cfg.moe.expert_latent_dim, max_w1_bx2, max_w2_bx2, k_min).raw_expert_bytes;
            const size_t dyn_slot_all_layers_b = (dyn_slot_all_layers_b_scanned > 0u)
                ? dyn_slot_all_layers_b_scanned
                : ((size_t)num_target_moe_layers * max_exp_b);
            const size_t avail = (safe_budget > fixed_with_mtp_bytes) ? (safe_budget - fixed_with_mtp_bytes) : 0u;
            if (cold_moe_pct <= 0 && exact_full_exp_b <= avail) {
                impl->cold_plan = NemoChonkColdMoePlan::make_exl3(
                    E, 0, plan_inter, cfg.moe.expert_latent_dim, max_w1_bx2, max_w2_bx2, k_min);
            } else {
                const size_t min_dyn_b = (size_t)std::min(E, k_min) * dyn_slot_all_layers_b;
                if (avail < min_dyn_b) {
                    double fixed_gb = (double)fixed_with_mtp_bytes / (1024.0 * 1024.0 * 1024.0);
                    double min_exp_gb = (double)min_dyn_b / (1024.0 * 1024.0 * 1024.0);
                    double bud_gb = (double)safe_budget / (1024.0 * 1024.0 * 1024.0);
                    throw std::runtime_error(
                        "NemoChonk Metal Cold-MoE budget exceeded: fixed=" + std::to_string(fixed_gb) +
                        " GB + min_expert_cache=" + std::to_string(min_exp_gb) +
                        " GB > safe_budget=" + std::to_string(bud_gb) +
                        " GB (try --fast-fp8 or a smaller --max-seq)");
                }
                int max_hot = 0;
                const size_t hot_budget = avail - min_dyn_b;
                for (int h = 1; h <= E; ++h) {
                    if (prefix_exp_b[(size_t)h] <= hot_budget) max_hot = h;
                    else break;
                }
                int req_pct = std::clamp(cold_moe_pct, 0, 100);
                int req_cold = (req_pct > 0) ? ((E * req_pct) / 100) : 0;
                int req_hot = E - req_cold;
                int eff_pct = req_pct;
                if (req_pct <= 0 || req_hot > max_hot) {
                    int target_cold = std::max(1, E - max_hot);
                    eff_pct = std::clamp((target_cold * 100 + E - 1) / E, 1, 100);
                }
                auto base_p = NemoChonkColdMoePlan::make_exl3(
                    E, eff_pct, plan_inter, cfg.moe.expert_latent_dim, max_w1_bx2, max_w2_bx2, k_min);
                const size_t hot_b = prefix_exp_b[(size_t)base_p.n_hot];
                int dyn_fit = (avail > hot_b && dyn_slot_all_layers_b > 0u)
                    ? (int)((avail - hot_b) / dyn_slot_all_layers_b)
                    : k_min;
                dyn_fit = std::clamp(dyn_fit, k_min, std::max(k_min, base_p.n_cold));
                impl->cold_plan = NemoChonkColdMoePlan::make_exl3(
                    E, eff_pct, plan_inter, cfg.moe.expert_latent_dim, max_w1_bx2, max_w2_bx2, dyn_fit);
            }
        } else {
            const size_t raw_exp_bytes = w1_bytes + w1s_bytes + w2_bytes + w2s_bytes;
            const NemoChonkMetalColdBudget cold_budget = nemochonk_plan_metal_cold_moe(
                cold_moe_pct, E, num_target_moe_layers, cfg.moe.num_experts_per_tok,
                raw_exp_bytes, fixed_with_mtp_bytes, safe_budget);
            if (!cold_budget.fits) {
                double fixed_gb = (double)fixed_with_mtp_bytes / (1024.0 * 1024.0 * 1024.0);
                double min_exp_gb = (double)((size_t)cold_budget.dyn_slots * (size_t)num_target_moe_layers * raw_exp_bytes) / (1024.0 * 1024.0 * 1024.0);
                double bud_gb = (double)safe_budget / (1024.0 * 1024.0 * 1024.0);
                throw std::runtime_error(
                    "NemoChonk Metal Cold-MoE budget exceeded: fixed=" + std::to_string(fixed_gb) +
                    " GB + min_expert_cache=" + std::to_string(min_exp_gb) +
                    " GB > safe_budget=" + std::to_string(bud_gb) +
                    " GB (try --fast-fp8 or a smaller --max-seq)");
            }
            impl->cold_plan = NemoChonkColdMoePlan::make(
                E, cold_budget.cold_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                cold_budget.dyn_slots);
        }

        bool any_peer_cold = false;
        for (size_t b = 0; b < impl->blocks.size(); ++b) {
            if (impl->blocks[b].spec.ffn != NemoChonkFfnType::MoE) continue;
            if (nemochonk_effective_layer_cold_moe_pct((int)b, cold_moe_pct, peer_owned_layers, auto_peer_cold_moe) > 0) {
                any_peer_cold = true;
                break;
            }
        }
        std::vector<std::string> cold_shard_paths;
        size_t mtp_shard_offset = 0;
        if (impl->cold_plan.n_cold > 0 || any_peer_cold) {
            cold_shard_paths.reserve(st.num_shards() + (has_ext_mtp ? ext_mtp_st.num_shards() : 0));
            for (size_t si = 0; si < st.num_shards(); ++si) {
                cold_shard_paths.push_back(st.shard_path(si));
            }
            if (has_ext_mtp) {
                mtp_shard_offset = cold_shard_paths.size();
                for (size_t si = 0; si < ext_mtp_st.num_shards(); ++si) {
                    cold_shard_paths.push_back(ext_mtp_st.shard_path(si));
                }
            }
        }

        auto resolve_cold_slice = [&](const SafetensorsFile& src_st, size_t shard_offset, const std::string& tname, size_t expected_bytes) -> ColdSliceLoc {
            auto rs = src_st.resolve(tname);
            if (rs.nbytes != expected_bytes) {
                throw std::runtime_error("Cold-MoE tensor size mismatch for " + tname + ": expected " + std::to_string(expected_bytes) + ", got " + std::to_string(rs.nbytes));
            }
            return ColdSliceLoc{rs.shard_idx + shard_offset, rs.file_offset, rs.nbytes};
        };

        auto load_routed_experts = [&](const SafetensorsFile& src_st, size_t shard_offset, MetalBlockWeights& target, int n_exp_layer, const NemoChonkColdMoePlan& blk_cp, auto&& tname_fn) {
            target.cold_plan = blk_cp;
            const auto& cp = target.cold_plan;
            const int n_hot = cp.n_hot;
            const int n_cold = cp.n_cold;
            const int n_dyn = cp.n_dyn_slots;
            const int vram_slots = n_hot + n_dyn;
            const std::string probe_t = tname_fn(0, "w1.trellis");
            if (!probe_t.empty() && src_st.has(probe_t)) {
                std::vector<uint8_t> all_w1_bx2((size_t)n_exp_layer, 0u);
                std::vector<uint8_t> all_w2_bx2((size_t)n_exp_layer, 0u);
                std::vector<uint32_t> all_inter((size_t)n_exp_layer, 0u);
                for (int e = 0; e < n_exp_layer; ++e) {
                    const std::string k1 = tname_fn(e, "w1.trellis");
                    const std::string k2 = tname_fn(e, "w2.trellis");
                    const std::string k1_svh = tname_fn(e, "w1.svh");
                    const std::string k2_suh = tname_fn(e, "w2.suh");
                    const auto& i1 = src_st.info(k1);
                    const auto& i2 = src_st.info(k2);
                    all_w1_bx2[(size_t)e] = (uint8_t)exl3_bits_x2_from_trellis_dim2(i1.shape[2], k1);
                    all_w2_bx2[(size_t)e] = (uint8_t)exl3_bits_x2_from_trellis_dim2(i2.shape[2], k2);
                    all_inter[(size_t)e] = exl3_validate_expert_hidden_dim(
                        i1.shape, i2.shape, src_st.info(k1_svh).shape, src_st.info(k2_suh).shape,
                        (uint32_t)cfg.moe.expert_latent_dim, k1);
                }
                const auto all_w1_layout = exl3_build_variable_expert_layout(
                    (uint32_t)cfg.moe.expert_latent_dim, true, all_w1_bx2, all_inter);
                const auto all_w2_layout = exl3_build_variable_expert_layout(
                    (uint32_t)cfg.moe.expert_latent_dim, false, all_w2_bx2, all_inter);
                std::vector<uint8_t> hot_w1_bx2(all_w1_bx2.begin(), all_w1_bx2.begin() + n_hot);
                std::vector<uint8_t> hot_w2_bx2(all_w2_bx2.begin(), all_w2_bx2.begin() + n_hot);
                std::vector<uint32_t> hot_inter(all_inter.begin(), all_inter.begin() + n_hot);
                const auto hot_w1_layout = exl3_build_variable_expert_layout(
                    (uint32_t)cfg.moe.expert_latent_dim, true, hot_w1_bx2, hot_inter);
                const auto hot_w2_layout = exl3_build_variable_expert_layout(
                    (uint32_t)cfg.moe.expert_latent_dim, false, hot_w2_bx2, hot_inter);

                if (all_w1_layout.is_uniform) impl->ensure_exl3_pso(all_w1_layout.uniform_bits_x2);
                if (all_w2_layout.is_uniform) impl->ensure_exl3_pso(all_w2_layout.uniform_bits_x2);

                const size_t l_w1_suh_b = (size_t)cfg.moe.expert_latent_dim * sizeof(uint16_t);
                const size_t l_w2_svh_b = (size_t)cfg.moe.expert_latent_dim * sizeof(uint16_t);

                target.exp_max_inter = all_w1_layout.max_inter;
                target.exp_var_inter = !all_w1_layout.is_uniform_inter;
                target.exp_w1_mixed = !all_w1_layout.is_uniform;
                target.exp_w2_mixed = !all_w2_layout.is_uniform;
                target.exp_w1_bits_x2 = all_w1_layout.is_uniform ? all_w1_layout.uniform_bits_x2 : 0u;
                target.exp_w1_stride_words = (uint32_t)(all_w1_layout.uniform_stride_bytes / sizeof(uint32_t));
                target.exp_w2_bits_x2 = all_w2_layout.is_uniform ? all_w2_layout.uniform_bits_x2 : 0u;
                target.exp_w2_stride_words = (uint32_t)(all_w2_layout.uniform_stride_bytes / sizeof(uint32_t));

                const size_t dyn_w1_stride = all_w1_layout.max_stride_bytes;
                const size_t dyn_w2_stride = all_w2_layout.max_stride_bytes;
                const size_t total_w1_bytes = (size_t)hot_w1_layout.total_bytes + (size_t)n_dyn * dyn_w1_stride;
                const size_t total_w2_bytes = (size_t)hot_w2_layout.total_bytes + (size_t)n_dyn * dyn_w2_stride;
                const size_t total_inter_elems = (size_t)hot_w1_layout.total_inter_elems + (size_t)n_dyn * (size_t)all_w1_layout.max_inter;

                target.exp_w1_trellis = impl->alloc_buf(total_w1_bytes);
                target.exp_w1_suh = impl->alloc_buf((size_t)vram_slots * l_w1_suh_b);
                target.exp_w1_svh = impl->alloc_buf(total_inter_elems * sizeof(uint16_t));
                target.exp_w2_trellis = impl->alloc_buf(total_w2_bytes);
                target.exp_w2_suh = impl->alloc_buf(total_inter_elems * sizeof(uint16_t));
                target.exp_w2_svh = impl->alloc_buf((size_t)vram_slots * l_w2_svh_b);

                if (target.exp_w1_mixed) {
                    target.exp_w1_bits_buf = impl->alloc_buf((size_t)vram_slots);
                    target.exp_w1_off_buf = impl->alloc_buf((size_t)vram_slots * sizeof(uint64_t));
                    uint8_t* pb = reinterpret_cast<uint8_t*>(target.exp_w1_bits_buf.contents);
                    uint64_t* po = reinterpret_cast<uint64_t*>(target.exp_w1_off_buf.contents);
                    for (int e = 0; e < n_hot; ++e) {
                        pb[e] = all_w1_bx2[(size_t)e];
                        po[e] = hot_w1_layout.offsets[(size_t)e];
                    }
                    for (int s = 0; s < n_dyn; ++s) {
                        pb[n_hot + s] = (uint8_t)all_w1_layout.max_bits_x2;
                        po[n_hot + s] = hot_w1_layout.total_bytes + (uint64_t)s * (uint64_t)dyn_w1_stride;
                    }
                }
                if (target.exp_w2_mixed) {
                    target.exp_w2_bits_buf = impl->alloc_buf((size_t)vram_slots);
                    target.exp_w2_off_buf = impl->alloc_buf((size_t)vram_slots * sizeof(uint64_t));
                    uint8_t* pb = reinterpret_cast<uint8_t*>(target.exp_w2_bits_buf.contents);
                    uint64_t* po = reinterpret_cast<uint64_t*>(target.exp_w2_off_buf.contents);
                    for (int e = 0; e < n_hot; ++e) {
                        pb[e] = all_w2_bx2[(size_t)e];
                        po[e] = hot_w2_layout.offsets[(size_t)e];
                    }
                    for (int s = 0; s < n_dyn; ++s) {
                        pb[n_hot + s] = (uint8_t)all_w2_layout.max_bits_x2;
                        po[n_hot + s] = hot_w2_layout.total_bytes + (uint64_t)s * (uint64_t)dyn_w2_stride;
                    }
                }
                if (target.exp_var_inter) {
                    target.exp_inter_buf = impl->alloc_buf((size_t)vram_slots * sizeof(uint32_t));
                    target.exp_inter_off_buf = impl->alloc_buf((size_t)vram_slots * sizeof(uint64_t));
                    uint32_t* pi = reinterpret_cast<uint32_t*>(target.exp_inter_buf.contents);
                    uint64_t* pio = reinterpret_cast<uint64_t*>(target.exp_inter_off_buf.contents);
                    for (int e = 0; e < n_hot; ++e) {
                        pi[e] = all_inter[(size_t)e];
                        pio[e] = hot_w1_layout.inter_offsets[(size_t)e];
                    }
                    for (int s = 0; s < n_dyn; ++s) {
                        pi[n_hot + s] = all_w1_layout.max_inter;
                        pio[n_hot + s] = hot_w1_layout.total_inter_elems + (uint64_t)s * (uint64_t)all_w1_layout.max_inter;
                    }
                }

                uint8_t* p_w1 = reinterpret_cast<uint8_t*>(target.exp_w1_trellis.contents);
                uint8_t* p_w1_suh = reinterpret_cast<uint8_t*>(target.exp_w1_suh.contents);
                uint8_t* p_w1_svh = reinterpret_cast<uint8_t*>(target.exp_w1_svh.contents);
                uint8_t* p_w2 = reinterpret_cast<uint8_t*>(target.exp_w2_trellis.contents);
                uint8_t* p_w2_suh = reinterpret_cast<uint8_t*>(target.exp_w2_suh.contents);
                uint8_t* p_w2_svh = reinterpret_cast<uint8_t*>(target.exp_w2_svh.contents);
                for (int e = 0; e < n_hot; ++e) {
                    const uint32_t Ie = all_inter[(size_t)e];
                    const size_t w1_b = exl3_matrix_trellis_bytes(Ie, (uint32_t)cfg.moe.expert_latent_dim, all_w1_bx2[(size_t)e]);
                    const size_t w2_b = exl3_matrix_trellis_bytes((uint32_t)cfg.moe.expert_latent_dim, Ie, all_w2_bx2[(size_t)e]);
                    const size_t inter_b = (size_t)Ie * sizeof(uint16_t);
                    const size_t inter_off_b = (size_t)hot_w1_layout.inter_offsets[(size_t)e] * sizeof(uint16_t);
                    st_read_nocache(src_st, tname_fn(e, "w1.trellis"), p_w1 + (size_t)hot_w1_layout.offsets[(size_t)e], w1_b);
                    st_read_nocache(src_st, tname_fn(e, "w1.suh"), p_w1_suh + (size_t)e * l_w1_suh_b, l_w1_suh_b);
                    st_read_nocache(src_st, tname_fn(e, "w1.svh"), p_w1_svh + inter_off_b, inter_b);
                    st_read_nocache(src_st, tname_fn(e, "w2.trellis"), p_w2 + (size_t)hot_w2_layout.offsets[(size_t)e], w2_b);
                    st_read_nocache(src_st, tname_fn(e, "w2.suh"), p_w2_suh + inter_off_b, inter_b);
                    st_read_nocache(src_st, tname_fn(e, "w2.svh"), p_w2_svh + (size_t)e * l_w2_svh_b, l_w2_svh_b);
                }
                if (n_cold > 0) {
                    target.cold_cache.slot_expert.assign((size_t)n_dyn, -1);
                    target.cold_cache.slot_stamp.assign((size_t)n_dyn, 0u);
                    target.cold_cache.cold_locs.resize((size_t)n_cold);
                    target.cold_cache.tick = 0u;
                    for (int c = 0; c < n_cold; ++c) {
                        int e = n_hot + c;
                        const uint32_t Ie = all_inter[(size_t)e];
                        const size_t w1_b = exl3_matrix_trellis_bytes(Ie, (uint32_t)cfg.moe.expert_latent_dim, all_w1_bx2[(size_t)e]);
                        const size_t w2_b = exl3_matrix_trellis_bytes((uint32_t)cfg.moe.expert_latent_dim, Ie, all_w2_bx2[(size_t)e]);
                        const size_t inter_b = (size_t)Ie * sizeof(uint16_t);
                        auto& loc = target.cold_cache.cold_locs[(size_t)c];
                        loc.w1 = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w1.trellis"), w1_b);
                        loc.w1_suh = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w1.suh"), l_w1_suh_b);
                        loc.w1_svh = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w1.svh"), inter_b);
                        loc.w2 = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w2.trellis"), w2_b);
                        loc.w2_suh = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w2.suh"), inter_b);
                        loc.w2_svh = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w2.svh"), l_w2_svh_b);
                        loc.w1_bits_x2 = all_w1_bx2[(size_t)e];
                        loc.w2_bits_x2 = all_w2_bx2[(size_t)e];
                        loc.inter_dim = Ie;
                    }
                }
                return;
            }
            const size_t mx_w1_bytes = (size_t)cfg.moe.expert_hidden_dim * (size_t)(cfg.moe.expert_latent_dim / 2);
            const size_t mx_w1s_bytes = (size_t)cfg.moe.expert_hidden_dim * (size_t)(cfg.moe.expert_latent_dim / 32);
            const size_t mx_w2_bytes = (size_t)cfg.moe.expert_latent_dim * (size_t)(cfg.moe.expert_hidden_dim / 2);
            const size_t mx_w2s_bytes = (size_t)cfg.moe.expert_latent_dim * (size_t)(cfg.moe.expert_hidden_dim / 32);
            target.exp_w1 = impl->alloc_buf((size_t)vram_slots * mx_w1_bytes);
            target.exp_w1_scale = impl->alloc_buf((size_t)vram_slots * mx_w1s_bytes);
            target.exp_w2 = impl->alloc_buf((size_t)vram_slots * mx_w2_bytes);
            target.exp_w2_scale = impl->alloc_buf((size_t)vram_slots * mx_w2s_bytes);
            uint8_t* p_w1 = reinterpret_cast<uint8_t*>(target.exp_w1.contents);
            uint8_t* p_w1s = reinterpret_cast<uint8_t*>(target.exp_w1_scale.contents);
            uint8_t* p_w2 = reinterpret_cast<uint8_t*>(target.exp_w2.contents);
            uint8_t* p_w2s = reinterpret_cast<uint8_t*>(target.exp_w2_scale.contents);
            const std::string w1_0 = tname_fn(0, "w1.weight");
            const std::string w1_dtype = src_st.info(w1_0).dtype;
            if (w1_dtype == "BF16" || w1_dtype == "F16" || w1_dtype == "F32") {
                if (n_cold > 0) {
                    throw std::runtime_error("Cold-MoE offload is not supported for on-the-fly quantized BF16/F16/F32 routed experts");
                }
                const size_t w1_elems = (size_t)cfg.moe.expert_hidden_dim * (size_t)cfg.moe.expert_latent_dim;
                const size_t w2_elems = (size_t)cfg.moe.expert_latent_dim * (size_t)cfg.moe.expert_hidden_dim;
                std::vector<uint16_t> tmp1(w1_elems);
                std::vector<uint16_t> tmp2(w2_elems);
                for (int e = 0; e < n_hot; ++e) {
                    impl->read_bf16_into(src_st, tname_fn(e, "w1.weight"), tmp1.data(), w1_elems);
                    nemochonk_quantize_bf16_to_mxfp4_block32(
                        tmp1.data(), p_w1 + (size_t)e * mx_w1_bytes, p_w1s + (size_t)e * mx_w1s_bytes,
                        cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim);
                    impl->read_bf16_into(src_st, tname_fn(e, "w2.weight"), tmp2.data(), w2_elems);
                    nemochonk_quantize_bf16_to_mxfp4_block32(
                        tmp2.data(), p_w2 + (size_t)e * mx_w2_bytes, p_w2s + (size_t)e * mx_w2s_bytes,
                        cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim);
                }
                return;
            }
            if (w1_dtype == "F8_E4M3") {
                if (n_cold > 0) {
                    throw std::runtime_error("Cold-MoE offload is not supported for on-the-fly quantized FP8 routed experts");
                }
                const size_t w1_elems = (size_t)cfg.moe.expert_hidden_dim * (size_t)cfg.moe.expert_latent_dim;
                const size_t w2_elems = (size_t)cfg.moe.expert_latent_dim * (size_t)cfg.moe.expert_hidden_dim;
                std::vector<uint8_t> fp8_1(w1_elems), fp8_2(w2_elems);
                std::vector<uint16_t> bf1(w1_elems), bf2(w2_elems);
                const bool s_is_u8 = src_st.info(tname_fn(0, "w1.weight_scale")).dtype == "U8";
                std::vector<uint8_t> su8_1(s_is_u8 ? mx_w1s_bytes : 0u), su8_2(s_is_u8 ? mx_w2s_bytes : 0u);
                std::vector<float> sf32_1(s_is_u8 ? 0u : mx_w1s_bytes), sf32_2(s_is_u8 ? 0u : mx_w2s_bytes);
                for (int e = 0; e < n_hot; ++e) {
                    st_read_nocache(src_st, tname_fn(e, "w1.weight"), fp8_1.data(), w1_elems);
                    if (s_is_u8) {
                        st_read_nocache(src_st, tname_fn(e, "w1.weight_scale"), su8_1.data(), mx_w1s_bytes);
                        nemochonk_dequant_mxfp8_to_bf16(fp8_1.data(), su8_1.data(), nullptr, bf1.data(), cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim);
                    } else {
                        impl->read_f32_into(src_st, tname_fn(e, "w1.weight_scale"), sf32_1.data(), mx_w1s_bytes);
                        nemochonk_dequant_mxfp8_to_bf16(fp8_1.data(), nullptr, sf32_1.data(), bf1.data(), cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim);
                    }
                    nemochonk_quantize_bf16_to_mxfp4_block32(
                        bf1.data(), p_w1 + (size_t)e * mx_w1_bytes, p_w1s + (size_t)e * mx_w1s_bytes,
                        cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim);

                    st_read_nocache(src_st, tname_fn(e, "w2.weight"), fp8_2.data(), w2_elems);
                    if (s_is_u8) {
                        st_read_nocache(src_st, tname_fn(e, "w2.weight_scale"), su8_2.data(), mx_w2s_bytes);
                        nemochonk_dequant_mxfp8_to_bf16(fp8_2.data(), su8_2.data(), nullptr, bf2.data(), cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim);
                    } else {
                        impl->read_f32_into(src_st, tname_fn(e, "w2.weight_scale"), sf32_2.data(), mx_w2s_bytes);
                        nemochonk_dequant_mxfp8_to_bf16(fp8_2.data(), nullptr, sf32_2.data(), bf2.data(), cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim);
                    }
                    nemochonk_quantize_bf16_to_mxfp4_block32(
                        bf2.data(), p_w2 + (size_t)e * mx_w2_bytes, p_w2s + (size_t)e * mx_w2s_bytes,
                        cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim);
                }
                return;
            }
            for (int e = 0; e < n_hot; ++e) {
                st_read_nocache(src_st, tname_fn(e, "w1.weight"), p_w1 + (size_t)e * mx_w1_bytes, mx_w1_bytes);
                st_read_nocache(src_st, tname_fn(e, "w1.weight_scale"), p_w1s + (size_t)e * mx_w1s_bytes, mx_w1s_bytes);
                st_read_nocache(src_st, tname_fn(e, "w2.weight"), p_w2 + (size_t)e * mx_w2_bytes, mx_w2_bytes);
                st_read_nocache(src_st, tname_fn(e, "w2.weight_scale"), p_w2s + (size_t)e * mx_w2s_bytes, mx_w2s_bytes);
            }
            if (n_cold > 0) {
                target.cold_cache.slot_expert.assign((size_t)n_dyn, -1);
                target.cold_cache.slot_stamp.assign((size_t)n_dyn, 0u);
                target.cold_cache.cold_locs.resize((size_t)n_cold);
                target.cold_cache.tick = 0u;
                for (int c = 0; c < n_cold; ++c) {
                    int e = n_hot + c;
                    auto& loc = target.cold_cache.cold_locs[(size_t)c];
                    loc.w1 = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w1.weight"), mx_w1_bytes);
                    loc.w1s = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w1.weight_scale"), mx_w1s_bytes);
                    loc.w2 = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w2.weight"), mx_w2_bytes);
                    loc.w2s = resolve_cold_slice(src_st, shard_offset, tname_fn(e, "w2.weight_scale"), mx_w2s_bytes);
                }
            }
        };

        bool any_peer_owned_mask = false;
        for (bool v : peer_owned_layers) {
            if (v) { any_peer_owned_mask = true; break; }
        }
        for (size_t b = 0; b < impl->blocks.size(); ++b) {
            auto& bw = impl->blocks[b];
            if (bw.spec.ffn != NemoChonkFfnType::MoE) continue;
            if (expert_bank_layer_start >= 0 && ((int)b < expert_bank_layer_start || (int)b > expert_bank_layer_end)) continue;
            NemoChonkColdMoePlan blk_cp = impl->cold_plan;
            if (expert_bank_layer_start < 0 && any_peer_owned_mask) {
                const int bp = nemochonk_effective_layer_cold_moe_pct((int)b, cold_moe_pct, peer_owned_layers, auto_peer_cold_moe);
                if (impl->cold_plan.is_exl3) {
                    blk_cp = impl->cold_plan;
                    blk_cp.cold_pct = bp;
                    blk_cp.n_cold = (bp > 0) ? ((E * bp) / 100) : 0;
                    blk_cp.n_hot = E - blk_cp.n_cold;
                    int k_min = std::max(16, cfg.moe.num_experts_per_tok);
                    blk_cp.n_dyn_slots = (blk_cp.n_cold > 0) ? std::min(blk_cp.n_cold, k_min) : 0;
                } else {
                    blk_cp = NemoChonkColdMoePlan::make(E, bp, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, cfg.moe.num_experts_per_tok);
                }
            }
            int ms = bw.spec.mixer_sublayer;
            int fs = bw.spec.ffn_sublayer;
            if (is_hf) {
                std::string pfx = "model.language_model.layers." + std::to_string(b) + ".ffn.experts.";
                load_routed_experts(st, 0u, bw, E, blk_cp, [&](int e, const char* sfx) {
                    return pfx + std::to_string(e) + "." + sfx;
                });
            } else {
                load_routed_experts(st, 0u, bw, E, blk_cp, [&](int e, const char* sfx) {
                    return find_block_tensor(st, ms, fs, "experts." + std::to_string(e) + "." + sfx);
                });
            }
        }
        if (mtp.loaded) {
            std::string mp = mtp_is_hf ? "mtp.layers.0.ffn" : "mtp_layers.0";
            NemoChonkColdMoePlan mtp_cp = NemoChonkColdMoePlan::make(
                impl->mtp.num_experts, 0, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, cfg.moe.num_experts_per_tok);
            load_routed_experts(mst, mtp_shard_offset, impl->mtp.layer, impl->mtp.num_experts, mtp_cp, [&](int e, const char* sfx) {
                return mp + ".experts." + std::to_string(e) + "." + sfx;
            });
        }
        if (has_ext_mtp) ext_mtp_st.close_all();
        st.close_all();
        if (!cold_shard_paths.empty()) {
            impl->cold_fds.assign(cold_shard_paths.size(), -1);
            for (size_t si = 0; si < cold_shard_paths.size(); ++si) {
                int fd = ::open(cold_shard_paths[si].c_str(), O_RDONLY);
                if (fd < 0) throw std::runtime_error("Failed to open shard for Cold-MoE: " + cold_shard_paths[si]);
#ifdef F_NOCACHE
                (void)::fcntl(fd, F_NOCACHE, 1);
#endif
                impl->cold_fds[si] = fd;
            }
        }
        {
            size_t df2_kv_row_bytes = 0u;
            if (impl->df2_loaded) {
                const size_t df2_kv_dim = (size_t)(impl->df2_cfg.num_kv_heads * impl->df2_cfg.head_dim);
                df2_kv_row_bytes = (size_t)impl->df2_cfg.num_layers * 2u * df2_kv_dim * 2u;
            }
            const size_t free_budget_bytes = (safe_budget > impl->total_alloc_bytes)
                ? (safe_budget - impl->total_alloc_bytes) : 0u;
            int env_snaps = prefix_cache_enabled ? -1 : 0;
            if (prefix_cache_enabled) {
                if (const char* ev = std::getenv("WARPGRID_NC_SNAPSHOTS"); ev) {
                    env_snaps = std::max(0, std::atoi(ev));
                }
            }
            double env_prefix_gb = -1.0;
            if (const char* ev = std::getenv("WARPGRID_NC_PREFIX_GB"); ev) {
                env_prefix_gb = std::atof(ev);
            }
            const NemoChonkMetalPrefixCachePlan pc_plan = nemochonk_plan_metal_prefix_cache(
                cfg, max_seq_len, max_slots, kKvBlockSize, kNcIndexerRowBytes, kNcKvRowBytes,
                mtp.loaded, 0u, free_budget_bytes, impl->cold_plan.n_cold > 0,
                env_snaps, env_prefix_gb, df2_kv_row_bytes);
            if (pc_plan.num_snapshots > 0 && pc_plan.num_kv_blocks > 0) {
                num_kv_blocks = pc_plan.num_kv_blocks;
                num_snapshots = pc_plan.num_snapshots;
                const size_t blk_idx_bytes = (size_t)kKvBlockSize * kNcIndexerRowBytes;
                const size_t blk_kv_bytes = (size_t)kKvBlockSize * kNcKvRowBytes;
                impl->kv_pool_dsa_idx_k.resize((size_t)cfg.num_dsa_indexers);
                for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
                    impl->kv_pool_dsa_idx_k[(size_t)ix] = impl->alloc_buf((size_t)num_kv_blocks * blk_idx_bytes, false);
                }
                impl->kv_pool_dsa_kv.resize((size_t)cfg.num_dsa_blocks);
                for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
                    impl->kv_pool_dsa_kv[(size_t)d] = impl->alloc_buf((size_t)num_kv_blocks * blk_kv_bytes, false);
                }
                if (mtp.loaded) {
                    impl->kv_pool_mtp_idx_k = impl->alloc_buf((size_t)num_kv_blocks * blk_idx_bytes, false);
                    impl->kv_pool_mtp_kv = impl->alloc_buf((size_t)num_kv_blocks * blk_kv_bytes, false);
                }
                if (impl->df2_loaded) {
                    const size_t df2_kv_dim = (size_t)(impl->df2_cfg.num_kv_heads * impl->df2_cfg.head_dim);
                    const size_t blk_df2_bytes = (size_t)kKvBlockSize * df2_kv_dim * 2u;
                    impl->kv_pool_df2_k.resize((size_t)impl->df2_cfg.num_layers);
                    impl->kv_pool_df2_v.resize((size_t)impl->df2_cfg.num_layers);
                    for (int l = 0; l < impl->df2_cfg.num_layers; ++l) {
                        impl->kv_pool_df2_k[(size_t)l] = impl->alloc_buf((size_t)num_kv_blocks * blk_df2_bytes, false);
                        impl->kv_pool_df2_v[(size_t)l] = impl->alloc_buf((size_t)num_kv_blocks * blk_df2_bytes, false);
                    }
                }
                impl->snapshots.resize((size_t)num_snapshots);
                for (int s = 0; s < num_snapshots; ++s) {
                    auto& sn = impl->snapshots[(size_t)s];
                    sn.pos = 0;
                    sn.df2_valid = false;
                    sn.mtp_valid = false;
                    sn.gdp_qkv_conv.resize((size_t)cfg.num_gdp_blocks);
                    sn.gdp_ssm.resize((size_t)cfg.num_gdp_blocks);
                    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
                        sn.gdp_qkv_conv[(size_t)g] = impl->alloc_buf(impl->qkv_conv_slot_bytes, false);
                        sn.gdp_ssm[(size_t)g] = impl->alloc_buf(impl->ssm_slot_bytes, false);
                    }
                    if (mtp.loaded) {
                        sn.mtp_last_hidden = impl->alloc_buf((size_t)D * 2u, false);
                    }
                }
                constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
                fprintf(stderr, "[nemochonk-metal] RadixPrefixCache enabled: %d KV blocks (%.2f GiB) + %d boundary snapshots (%.2f GiB, df2=%d)\n",
                        num_kv_blocks, (double)num_kv_blocks * (double)pc_plan.bytes_per_kv_block / kGiB,
                        num_snapshots, (double)num_snapshots * (double)pc_plan.one_snap_bytes / kGiB,
                        pc_plan.include_dspark ? 1 : 0);
            }
        }
        impl->commit_residency_set();

        auto t1 = std::chrono::steady_clock::now();
        model_load_s = std::chrono::duration<double>(t1 - t0).count();
        fprintf(stderr, "[nemochonk-metal] Loaded %zu blocks (%d GDP, %d DSA, %d MoE [hot=%d cold=%d dyn=%d], %d Dense, mtp=%d, ngram=%d, fast_fp8=%d, lm_fp8=%d) in %.2f s | Metal alloc=%.2f GB (wired=%.2f GB, budget=%.2f GB) | max_seq=%d slots=%d\n",
                impl->blocks.size(), cfg.num_gdp_blocks, cfg.num_dsa_blocks, cfg.num_moe_blocks,
                impl->cold_plan.n_hot, impl->cold_plan.n_cold, impl->cold_plan.n_dyn_slots,
                cfg.num_dense_ffn_blocks,
                mtp.loaded ? 1 : 0, spec_ngram ? 1 : 0, fast_fp8 ? 1 : 0, lm_head.is_mxfp8() ? 1 : 0,
                model_load_s, (double)impl->total_alloc_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)impl->pinned_alloc_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)safe_budget / (1024.0 * 1024.0 * 1024.0), max_seq_len, max_slots);
    }
}

void NemoChonkModel::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    impl->df2_pending_rollbacks.clear_slot(slot_id);
    impl->wait_async();
    if (slot_id == 0) {
        cold_hits = 0;
        cold_misses = 0;
    }
    auto& sf = impl->slot_flags[(size_t)slot_id];
    sf.verify_pending = false;
    sf.last_draft_skipped_mtp = false;
    sf.mtp_context_valid = true;
    sf.mtp_ring.reset();
    sf.chain_draft_valid = false;
    if (slot_id < (int)impl->ngram_drafters.size()) {
        impl->ngram_drafters[(size_t)slot_id].reset();
    }
    if (impl->df2_loaded && slot_id < (int)impl->df2_precommitted_len.size()) {
        impl->df2_precommitted_len[(size_t)slot_id] = 0;
        impl->df2_committed_start[(size_t)slot_id] = -1;
        impl->df2_committed_end[(size_t)slot_id] = 0;
        const int kv_dim = impl->df2_cfg.num_kv_heads * impl->df2_cfg.head_dim;
        for (int l = 0; l < impl->df2_cfg.num_layers; ++l) {
            const size_t slot_bytes = (size_t)impl->df2_layer_kv_cap[(size_t)l] * (size_t)kv_dim * 2u;
            std::memset(reinterpret_cast<uint8_t*>(impl->df2_k_cache[(size_t)l].contents) + (size_t)slot_id * slot_bytes, 0, slot_bytes);
            std::memset(reinterpret_cast<uint8_t*>(impl->df2_v_cache[(size_t)l].contents) + (size_t)slot_id * slot_bytes, 0, slot_bytes);
        }
    }
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        std::memset(reinterpret_cast<uint8_t*>(impl->gdp_qkv_conv[(size_t)g].contents) + (size_t)slot_id * impl->qkv_conv_slot_bytes, 0, impl->qkv_conv_slot_bytes);
        std::memset(reinterpret_cast<uint8_t*>(impl->gdp_ssm[(size_t)g].contents) + (size_t)slot_id * impl->ssm_slot_bytes, 0, impl->ssm_slot_bytes);
    }
    if (slot_id < (int)impl->slot_prefilled_pos.size()) impl->slot_prefilled_pos[(size_t)slot_id] = 0;
    if (slot_id < (int)impl->slot_saved_blocks.size()) impl->slot_saved_blocks[(size_t)slot_id] = 0;
}

void NemoChonkModel::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (blocks && num_blocks > 0) {
        impl->slot_block_table[(size_t)slot_id].assign(blocks, blocks + num_blocks);
    } else {
        impl->slot_block_table[(size_t)slot_id].clear();
    }
}

void NemoChonkModel::save_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || num_kv_blocks <= 0 || impl->snapshots.empty()) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

    @autoreleasepool {
        impl->flush_pending_rollbacks(cfg);
        impl->wait_async();
        if (supports_mtp_tap_ring() && !impl->slot_flags[(size_t)slot_id].mtp_ring.empty()) {
            impl->flush_mtp_tap_ring(cfg, slot_id);
        }
        auto& sn = impl->snapshots[(size_t)snap_id];
        const auto& blk_tbl = impl->slot_block_table[(size_t)slot_id];
        const int n_blocks = std::min(impl->slot_prefilled_pos[(size_t)slot_id] / kKvBlockSize, (int)blk_tbl.size());
        const int b_start = std::min(impl->slot_saved_blocks[(size_t)slot_id], n_blocks);
        const size_t blk_idx_bytes = (size_t)kKvBlockSize * kNcIndexerRowBytes;
        const size_t blk_kv_bytes = (size_t)kKvBlockSize * kNcKvRowBytes;
        const size_t slot_idx_base = (size_t)slot_id * impl->idx_cache_slot_bytes;
        const size_t slot_kv_base = (size_t)slot_id * impl->kv_cache_slot_bytes;

        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        const auto runs = nemochonk_coalesce_block_runs(blk_tbl.data(), b_start, n_blocks, num_kv_blocks);
        for (const auto& run : runs) {
            const size_t idx_bytes = (size_t)run.count * blk_idx_bytes;
            const size_t kv_bytes = (size_t)run.count * blk_kv_bytes;
            for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
                [blit copyFromBuffer:impl->dsa_idx_k_cache[(size_t)ix]
                        sourceOffset:slot_idx_base + (size_t)run.logical_start * blk_idx_bytes
                            toBuffer:impl->kv_pool_dsa_idx_k[(size_t)ix]
                   destinationOffset:(size_t)run.phys_start * blk_idx_bytes
                                size:idx_bytes];
            }
            for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
                [blit copyFromBuffer:impl->dsa_kv_cache[(size_t)d]
                        sourceOffset:slot_kv_base + (size_t)run.logical_start * blk_kv_bytes
                            toBuffer:impl->kv_pool_dsa_kv[(size_t)d]
                   destinationOffset:(size_t)run.phys_start * blk_kv_bytes
                                size:kv_bytes];
            }
            if (mtp.loaded && impl->kv_pool_mtp_idx_k != nil && impl->kv_pool_mtp_kv != nil) {
                [blit copyFromBuffer:impl->mtp_idx_k_cache
                        sourceOffset:slot_idx_base + (size_t)run.logical_start * blk_idx_bytes
                            toBuffer:impl->kv_pool_mtp_idx_k
                   destinationOffset:(size_t)run.phys_start * blk_idx_bytes
                                size:idx_bytes];
                [blit copyFromBuffer:impl->mtp_kv_cache
                        sourceOffset:slot_kv_base + (size_t)run.logical_start * blk_kv_bytes
                            toBuffer:impl->kv_pool_mtp_kv
                   destinationOffset:(size_t)run.phys_start * blk_kv_bytes
                                size:kv_bytes];
            }
        }
        impl->slot_saved_blocks[(size_t)slot_id] = n_blocks;
        sn.pos = n_blocks * kKvBlockSize;

        const size_t conv_off = (size_t)slot_id * impl->qkv_conv_slot_bytes;
        const size_t ssm_off = (size_t)slot_id * impl->ssm_slot_bytes;
        for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
            [blit copyFromBuffer:impl->gdp_qkv_conv[(size_t)g]
                    sourceOffset:conv_off
                        toBuffer:sn.gdp_qkv_conv[(size_t)g]
               destinationOffset:0
                            size:impl->qkv_conv_slot_bytes];
            [blit copyFromBuffer:impl->gdp_ssm[(size_t)g]
                    sourceOffset:ssm_off
                        toBuffer:sn.gdp_ssm[(size_t)g]
               destinationOffset:0
                            size:impl->ssm_slot_bytes];
        }
        if (mtp.loaded && sn.mtp_last_hidden != nil) {
            const size_t h_bytes = (size_t)cfg.dim * 2u;
            [blit copyFromBuffer:impl->mtp_last_hidden
                    sourceOffset:(size_t)slot_id * h_bytes
                        toBuffer:sn.mtp_last_hidden
               destinationOffset:0
                            size:h_bytes];
            sn.mtp_valid = impl->slot_flags[(size_t)slot_id].mtp_context_valid;
        } else {
            sn.mtp_valid = false;
        }
        const int c_start = (impl->df2_loaded && slot_id < (int)impl->df2_committed_start.size())
            ? impl->df2_committed_start[(size_t)slot_id] : -1;
        const int c_end = (impl->df2_loaded && slot_id < (int)impl->df2_committed_end.size())
            ? impl->df2_committed_end[(size_t)slot_id] : 0;
        if (impl->df2_loaded && !impl->kv_pool_df2_k.empty() && c_start >= 0 && c_end >= sn.pos) {
            const size_t df2_row_bytes = (size_t)(impl->df2_cfg.num_kv_heads * impl->df2_cfg.head_dim) * 2u;
            for (int l = 0; l < impl->df2_cfg.num_layers; ++l) {
                const int l_cap = impl->df2_layer_kv_cap[(size_t)l];
                const size_t slot_off = (size_t)slot_id * (size_t)l_cap * df2_row_bytes;
                const auto spans = nemochonk_plan_df2_ring_block_copies(
                    blk_tbl.data(), b_start, n_blocks, n_blocks, kKvBlockSize,
                    l_cap, impl->df2_cfg.layer_window(l), num_kv_blocks, false, c_start, c_end);
                for (const auto& sp : spans) {
                    const size_t copy_bytes = (size_t)sp.count * df2_row_bytes;
                    [blit copyFromBuffer:impl->df2_k_cache[(size_t)l]
                            sourceOffset:slot_off + (size_t)sp.ring_tok * df2_row_bytes
                                toBuffer:impl->kv_pool_df2_k[(size_t)l]
                       destinationOffset:(size_t)sp.pool_tok * df2_row_bytes
                                    size:copy_bytes];
                    [blit copyFromBuffer:impl->df2_v_cache[(size_t)l]
                            sourceOffset:slot_off + (size_t)sp.ring_tok * df2_row_bytes
                                toBuffer:impl->kv_pool_df2_v[(size_t)l]
                       destinationOffset:(size_t)sp.pool_tok * df2_row_bytes
                                    size:copy_bytes];
                }
            }
            sn.df2_valid = true;
        } else {
            sn.df2_valid = false;
        }
        [blit endEncoding];
        impl->commit_and_wait(cb);
    }
}

void NemoChonkModel::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || num_kv_blocks <= 0 || impl->snapshots.empty()) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

    impl->df2_pending_rollbacks.clear_slot(slot_id);
    impl->wait_async();
    auto& sf = impl->slot_flags[(size_t)slot_id];
    sf.verify_pending = false;
    sf.last_draft_skipped_mtp = false;
    sf.chain_draft_valid = false;
    if (slot_id < (int)impl->ngram_drafters.size()) {
        impl->ngram_drafters[(size_t)slot_id].reset();
    }
    if (impl->df2_loaded && slot_id < (int)impl->df2_precommitted_len.size()) {
        impl->df2_precommitted_len[(size_t)slot_id] = 0;
        impl->df2_committed_start[(size_t)slot_id] = -1;
        impl->df2_committed_end[(size_t)slot_id] = 0;
    }

    @autoreleasepool {
        const auto& sn = impl->snapshots[(size_t)snap_id];
        const auto& blk_tbl = impl->slot_block_table[(size_t)slot_id];
        const int n_blocks = std::min(sn.pos / kKvBlockSize, (int)blk_tbl.size());
        const size_t blk_idx_bytes = (size_t)kKvBlockSize * kNcIndexerRowBytes;
        const size_t blk_kv_bytes = (size_t)kKvBlockSize * kNcKvRowBytes;
        const size_t slot_idx_base = (size_t)slot_id * impl->idx_cache_slot_bytes;
        const size_t slot_kv_base = (size_t)slot_id * impl->kv_cache_slot_bytes;

        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        const auto runs = nemochonk_coalesce_block_runs(blk_tbl.data(), 0, n_blocks, num_kv_blocks);
        for (const auto& run : runs) {
            const size_t idx_bytes = (size_t)run.count * blk_idx_bytes;
            const size_t kv_bytes = (size_t)run.count * blk_kv_bytes;
            for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
                [blit copyFromBuffer:impl->kv_pool_dsa_idx_k[(size_t)ix]
                        sourceOffset:(size_t)run.phys_start * blk_idx_bytes
                            toBuffer:impl->dsa_idx_k_cache[(size_t)ix]
                   destinationOffset:slot_idx_base + (size_t)run.logical_start * blk_idx_bytes
                                size:idx_bytes];
            }
            for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
                [blit copyFromBuffer:impl->kv_pool_dsa_kv[(size_t)d]
                        sourceOffset:(size_t)run.phys_start * blk_kv_bytes
                            toBuffer:impl->dsa_kv_cache[(size_t)d]
                   destinationOffset:slot_kv_base + (size_t)run.logical_start * blk_kv_bytes
                                size:kv_bytes];
            }
            if (mtp.loaded && impl->kv_pool_mtp_idx_k != nil && impl->kv_pool_mtp_kv != nil) {
                [blit copyFromBuffer:impl->kv_pool_mtp_idx_k
                        sourceOffset:(size_t)run.phys_start * blk_idx_bytes
                            toBuffer:impl->mtp_idx_k_cache
                   destinationOffset:slot_idx_base + (size_t)run.logical_start * blk_idx_bytes
                                size:idx_bytes];
                [blit copyFromBuffer:impl->kv_pool_mtp_kv
                        sourceOffset:(size_t)run.phys_start * blk_kv_bytes
                            toBuffer:impl->mtp_kv_cache
                   destinationOffset:slot_kv_base + (size_t)run.logical_start * blk_kv_bytes
                                size:kv_bytes];
            }
        }
        impl->slot_prefilled_pos[(size_t)slot_id] = n_blocks * kKvBlockSize;
        impl->slot_saved_blocks[(size_t)slot_id] = n_blocks;

        const size_t conv_off = (size_t)slot_id * impl->qkv_conv_slot_bytes;
        const size_t ssm_off = (size_t)slot_id * impl->ssm_slot_bytes;
        for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
            [blit copyFromBuffer:sn.gdp_qkv_conv[(size_t)g]
                    sourceOffset:0
                        toBuffer:impl->gdp_qkv_conv[(size_t)g]
               destinationOffset:conv_off
                            size:impl->qkv_conv_slot_bytes];
            [blit copyFromBuffer:sn.gdp_ssm[(size_t)g]
                    sourceOffset:0
                        toBuffer:impl->gdp_ssm[(size_t)g]
               destinationOffset:ssm_off
                            size:impl->ssm_slot_bytes];
        }
        if (mtp.loaded && sn.mtp_valid && sn.mtp_last_hidden != nil) {
            const size_t h_bytes = (size_t)cfg.dim * 2u;
            [blit copyFromBuffer:sn.mtp_last_hidden
                    sourceOffset:0
                        toBuffer:impl->mtp_last_hidden
               destinationOffset:(size_t)slot_id * h_bytes
                            size:h_bytes];
            sf.mtp_context_valid = true;
            sf.mtp_ring.reset();
            sf.mtp_ring.last_committed_pos = n_blocks * kKvBlockSize - 1;
        } else {
            sf.mtp_context_valid = false;
            sf.mtp_ring.reset();
        }
        if (impl->df2_loaded && sn.df2_valid && !impl->kv_pool_df2_k.empty()) {
            const size_t df2_row_bytes = (size_t)(impl->df2_cfg.num_kv_heads * impl->df2_cfg.head_dim) * 2u;
            for (int l = 0; l < impl->df2_cfg.num_layers; ++l) {
                const int l_cap = impl->df2_layer_kv_cap[(size_t)l];
                const size_t slot_off = (size_t)slot_id * (size_t)l_cap * df2_row_bytes;
                const auto spans = nemochonk_plan_df2_ring_block_copies(
                    blk_tbl.data(), 0, n_blocks, n_blocks, kKvBlockSize,
                    l_cap, impl->df2_cfg.layer_window(l), num_kv_blocks, true);
                for (const auto& sp : spans) {
                    const size_t copy_bytes = (size_t)sp.count * df2_row_bytes;
                    [blit copyFromBuffer:impl->kv_pool_df2_k[(size_t)l]
                            sourceOffset:(size_t)sp.pool_tok * df2_row_bytes
                                toBuffer:impl->df2_k_cache[(size_t)l]
                       destinationOffset:slot_off + (size_t)sp.ring_tok * df2_row_bytes
                                    size:copy_bytes];
                    [blit copyFromBuffer:impl->kv_pool_df2_v[(size_t)l]
                            sourceOffset:(size_t)sp.pool_tok * df2_row_bytes
                                toBuffer:impl->df2_v_cache[(size_t)l]
                       destinationOffset:slot_off + (size_t)sp.ring_tok * df2_row_bytes
                                    size:copy_bytes];
                }
            }
            if (slot_id < (int)impl->df2_committed_start.size()) {
                const int swa = dspark_swa_window();
                impl->df2_committed_start[(size_t)slot_id] = (swa > 0) ? std::max(0, sn.pos - swa) : 0;
                impl->df2_committed_end[(size_t)slot_id] = sn.pos;
            }
        } else if (impl->df2_loaded && slot_id < (int)impl->df2_committed_start.size()) {
            impl->df2_committed_start[(size_t)slot_id] = -1;
            impl->df2_committed_end[(size_t)slot_id] = 0;
        }
        [blit endEncoding];
        impl->commit_and_wait(cb);
    }
}

void NemoChonkModel::spec_seed_history(int slot_id, const std::vector<int32_t>& toks) {
    if (spec_ngram && slot_id >= 0 && slot_id < (int)impl->ngram_drafters.size()) {
        impl->ngram_drafters[(size_t)slot_id].restore_history(toks);
    }
}

bool NemoChonkModel::spec_seed_history(int slot_id, const int32_t* tokens, int n) {
    if (df2.loaded || slot_id < 0 || slot_id >= max_slots) return false;
    bool seeded = false;
    if (spec_ngram && tokens && n > 0 && slot_id < (int)impl->ngram_drafters.size()) {
        std::vector<int32_t> hist(tokens, tokens + n);
        impl->ngram_drafters[(size_t)slot_id].restore_history(hist);
        seeded = true;
    }
    if (mtp.loaded && slot_id < (int)impl->slot_flags.size() && impl->slot_flags[(size_t)slot_id].mtp_context_valid) {
        seeded = true;
    }
    return seeded;
}

int32_t NemoChonkModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    if (slot_id >= 0 && slot_id < (int)impl->slot_flags.size()) {
        impl->slot_flags[(size_t)slot_id].chain_draft_valid = false;
    }
    @autoreleasepool {
        impl->flush_pending_rollbacks(cfg);
        if (spec_ngram && slot_id >= 0 && slot_id < (int)impl->ngram_drafters.size()) {
            impl->ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, T);
        }
        const bool spec_enabled = df2.loaded || mtp.loaded || spec_ngram;
        if (impl->df2_loaded && slot_id >= 0 && slot_id < (int)impl->df2_precommitted_len.size()) {
            impl->df2_precommitted_len[(size_t)slot_id] = 0;
        }
        bool defer_ring = false;
        const bool valid_slot = (slot_id >= 0 && slot_id < (int)impl->slot_flags.size());
        if (valid_slot && supports_mtp_tap_ring()) {
            auto& sf = impl->slot_flags[(size_t)slot_id];
            if (T == 1 && start_pos > 0 && sf.mtp_context_valid) {
                if (!sf.mtp_ring.is_continuous_at(start_pos)) {
                    sf.mtp_ring.reset();
                    sf.mtp_context_valid = false;
                } else {
                    if (sf.mtp_ring.needs_flush_before_push()) {
                        impl->flush_mtp_tap_ring(cfg, slot_id);
                    }
                    if (sf.mtp_context_valid) {
                        int widx = sf.mtp_ring.push_slot(h_tokens[0], start_pos);
                        if (widx >= 0) {
                            reinterpret_cast<int32_t*>(impl->d_batch_slots.contents)[0] = slot_id;
                            reinterpret_cast<int32_t*>(impl->d_mtp_ring_widx.contents)[0] = widx;
                            defer_ring = true;
                        }
                    }
                }
            } else {
                if (start_pos == 0) {
                    sf.mtp_ring.reset();
                    sf.mtp_context_valid = true;
                } else if (!sf.mtp_ring.empty()) {
                    impl->flush_mtp_tap_ring(cfg, slot_id);
                }
                if (start_pos > 0 && sf.mtp_context_valid && !sf.mtp_ring.is_continuous_at(start_pos)) {
                    sf.mtp_ring.reset();
                    sf.mtp_context_valid = false;
                }
            }
        }
        int offset = 0;
        while (offset < T) {
            int chunk = std::min(max_chunk, T - offset);
            bool is_last = (offset + chunk == T);
            std::memcpy(impl->d_tok_ids.contents, h_tokens + offset, (size_t)chunk * sizeof(int32_t));
            id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
            impl->encode_forward_chunk(cb, cfg, max_seq_len, spec_enabled, chunk, start_pos + offset, slot_id, is_last, false, false, false, nullptr, defer_ring);
            impl->commit_and_wait(cb);
            if (impl->df2_loaded && !is_last) {
                commit_dspark_context(chunk, start_pos + offset, slot_id, 0);
                impl->df2_precommitted_len[(size_t)slot_id] += chunk;
            }
            offset += chunk;
        }
        if (valid_slot && mtp.loaded && !defer_ring && impl->slot_flags[(size_t)slot_id].mtp_context_valid) {
            impl->slot_flags[(size_t)slot_id].mtp_ring.last_committed_pos = start_pos + T - 1;
        }
        if (slot_id >= 0 && slot_id < (int)impl->slot_prefilled_pos.size()) {
            impl->slot_prefilled_pos[(size_t)slot_id] = start_pos + T;
            if (start_pos < impl->slot_saved_blocks[(size_t)slot_id] * kKvBlockSize) {
                impl->slot_saved_blocks[(size_t)slot_id] = start_pos / kKvBlockSize;
            }
        }
        return reinterpret_cast<const int32_t*>(impl->d_argmax.contents)[0];
    }
}

void NemoChonkModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) return;
    if (slot_id >= 0 && slot_id < (int)impl->slot_flags.size()) {
        impl->slot_flags[(size_t)slot_id].chain_draft_valid = false;
    }
    @autoreleasepool {
        impl->flush_pending_rollbacks(cfg);
        if (spec_ngram && slot_id >= 0 && slot_id < (int)impl->ngram_drafters.size()) {
            impl->ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, T);
        }
        const bool spec_enabled = df2.loaded || mtp.loaded || spec_ngram;
        if (impl->df2_loaded && slot_id >= 0 && slot_id < (int)impl->df2_precommitted_len.size()) {
            impl->df2_precommitted_len[(size_t)slot_id] = 0;
        }
        bool defer_ring = false;
        const bool valid_slot = (slot_id >= 0 && slot_id < (int)impl->slot_flags.size());
        if (valid_slot && supports_mtp_tap_ring()) {
            auto& sf = impl->slot_flags[(size_t)slot_id];
            if (T == 1 && start_pos > 0 && sf.mtp_context_valid) {
                if (!sf.mtp_ring.is_continuous_at(start_pos)) {
                    sf.mtp_ring.reset();
                    sf.mtp_context_valid = false;
                } else {
                    if (sf.mtp_ring.needs_flush_before_push()) {
                        impl->flush_mtp_tap_ring(cfg, slot_id);
                    }
                    if (sf.mtp_context_valid) {
                        int widx = sf.mtp_ring.push_slot(h_tokens[0], start_pos);
                        if (widx >= 0) {
                            reinterpret_cast<int32_t*>(impl->d_batch_slots.contents)[0] = slot_id;
                            reinterpret_cast<int32_t*>(impl->d_mtp_ring_widx.contents)[0] = widx;
                            defer_ring = true;
                        }
                    }
                }
            } else {
                if (start_pos == 0) {
                    sf.mtp_ring.reset();
                    sf.mtp_context_valid = true;
                } else if (!sf.mtp_ring.empty()) {
                    impl->flush_mtp_tap_ring(cfg, slot_id);
                }
                if (start_pos > 0 && sf.mtp_context_valid && !sf.mtp_ring.is_continuous_at(start_pos)) {
                    sf.mtp_ring.reset();
                    sf.mtp_context_valid = false;
                }
            }
        }
        int offset = 0;
        while (offset < T) {
            int chunk = std::min(max_chunk, T - offset);
            bool is_last = (offset + chunk == T);
            std::memcpy(impl->d_tok_ids.contents, h_tokens + offset, (size_t)chunk * sizeof(int32_t));
            id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
            impl->encode_forward_chunk(cb, cfg, max_seq_len, spec_enabled, chunk, start_pos + offset, slot_id, is_last, true, false, false, nullptr, defer_ring);
            impl->commit_and_wait(cb);
            if (impl->df2_loaded && !is_last) {
                commit_dspark_context(chunk, start_pos + offset, slot_id, 0);
                impl->df2_precommitted_len[(size_t)slot_id] += chunk;
            }
            offset += chunk;
        }
        if (valid_slot && mtp.loaded && !defer_ring && impl->slot_flags[(size_t)slot_id].mtp_context_valid) {
            impl->slot_flags[(size_t)slot_id].mtp_ring.last_committed_pos = start_pos + T - 1;
        }
        if (slot_id >= 0 && slot_id < (int)impl->slot_prefilled_pos.size()) {
            impl->slot_prefilled_pos[(size_t)slot_id] = start_pos + T;
            if (start_pos < impl->slot_saved_blocks[(size_t)slot_id] * kKvBlockSize) {
                impl->slot_saved_blocks[(size_t)slot_id] = start_pos / kKvBlockSize;
            }
        }
        h_logits.resize((size_t)cfg.vocab_size);
        std::memcpy(h_logits.data(), impl->d_logits.contents, (size_t)cfg.vocab_size * sizeof(float));
    }
}

void NemoChonkModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, h_positions[0], h_slots[0]);
        return;
    }
    @autoreleasepool {
        impl->flush_pending_rollbacks(cfg);
        int max_pos = 0;
        std::vector<int32_t> h_ring_widx((size_t)B, -1);
        bool any_ring_push = false;
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < (int)impl->slot_flags.size()) {
                auto& sf = impl->slot_flags[(size_t)sid];
                if (supports_mtp_tap_ring()) {
                    if (sf.mtp_context_valid) {
                        if (!sf.mtp_ring.is_continuous_at(h_positions[b])) {
                            sf.mtp_ring.reset();
                            sf.mtp_context_valid = false;
                        } else {
                            if (sf.mtp_ring.needs_flush_before_push()) {
                                impl->flush_mtp_tap_ring(cfg, sid);
                            }
                            if (sf.mtp_context_valid) {
                                h_ring_widx[(size_t)b] = sf.mtp_ring.push_slot(h_tokens[b], h_positions[b]);
                                if (h_ring_widx[(size_t)b] >= 0) any_ring_push = true;
                            }
                        }
                    }
                } else {
                    sf.mtp_context_valid = false;
                }
                sf.chain_draft_valid = false;
            }
            if (spec_ngram && sid >= 0 && sid < (int)impl->ngram_drafters.size()) {
                impl->ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + b, 1);
            }
            if (h_positions[b] > max_pos) max_pos = h_positions[b];
        }
        std::memcpy(impl->d_tok_ids.contents, h_tokens, (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_batch_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_batch_pos.contents, h_positions, (size_t)B * sizeof(int32_t));
        if (any_ring_push && impl->d_mtp_ring_widx != nil) {
            std::memcpy(impl->d_mtp_ring_widx.contents, h_ring_widx.data(), (size_t)B * sizeof(int32_t));
        }
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        impl->encode_batch_decode_step(cb, cfg, max_seq_len, B, max_pos, false, any_ring_push);
        impl->commit_and_wait(cb);
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < (int)impl->slot_prefilled_pos.size()) {
                impl->slot_prefilled_pos[(size_t)sid] = h_positions[b] + 1;
            }
        }
        std::memcpy(h_out_tokens, impl->d_argmax.contents, (size_t)B * sizeof(int32_t));
    }
}

void NemoChonkModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    if (B == 1) {
        forward_logits(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    @autoreleasepool {
        impl->flush_pending_rollbacks(cfg);
        int max_pos = 0;
        std::vector<int32_t> h_ring_widx((size_t)B, -1);
        bool any_ring_push = false;
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < (int)impl->slot_flags.size()) {
                auto& sf = impl->slot_flags[(size_t)sid];
                if (supports_mtp_tap_ring()) {
                    if (sf.mtp_context_valid) {
                        if (!sf.mtp_ring.is_continuous_at(h_positions[b])) {
                            sf.mtp_ring.reset();
                            sf.mtp_context_valid = false;
                        } else {
                            if (sf.mtp_ring.needs_flush_before_push()) {
                                impl->flush_mtp_tap_ring(cfg, sid);
                            }
                            if (sf.mtp_context_valid) {
                                h_ring_widx[(size_t)b] = sf.mtp_ring.push_slot(h_tokens[b], h_positions[b]);
                                if (h_ring_widx[(size_t)b] >= 0) any_ring_push = true;
                            }
                        }
                    }
                } else {
                    sf.mtp_context_valid = false;
                }
                sf.chain_draft_valid = false;
            }
            if (spec_ngram && sid >= 0 && sid < (int)impl->ngram_drafters.size()) {
                impl->ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + b, 1);
            }
            if (h_positions[b] > max_pos) max_pos = h_positions[b];
        }
        std::memcpy(impl->d_tok_ids.contents, h_tokens, (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_batch_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_batch_pos.contents, h_positions, (size_t)B * sizeof(int32_t));
        if (any_ring_push && impl->d_mtp_ring_widx != nil) {
            std::memcpy(impl->d_mtp_ring_widx.contents, h_ring_widx.data(), (size_t)B * sizeof(int32_t));
        }
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        impl->encode_batch_decode_step(cb, cfg, max_seq_len, B, max_pos, true, any_ring_push);
        impl->commit_and_wait(cb);
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < (int)impl->slot_prefilled_pos.size()) {
                impl->slot_prefilled_pos[(size_t)sid] = h_positions[b] + 1;
            }
        }
        h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
        std::memcpy(h_logits_flat.data(), impl->d_logits.contents, (size_t)B * (size_t)cfg.vocab_size * sizeof(float));
    }
}

void NemoChonkModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps, const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    bool all_greedy = true;
    for (int b = 0; b < B; ++b) {
        float t = temps ? temps[b] : 0.0f;
        bool has_budget = think_trackers && think_trackers[b] && think_trackers[b]->budget > 0;
        bool has_dry = dry_trackers && dry_trackers[b] && dry_trackers[b]->enabled();
        if (t > 0.0f || has_budget || has_dry) {
            all_greedy = false;
            break;
        }
    }
    if (all_greedy) {
        forward_batch_decode_greedy(h_tokens, h_slots, h_positions, B, h_out_tokens);
        return;
    }
    std::vector<float> flat_logits;
    forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, flat_logits);
    std::vector<float> row((size_t)cfg.vocab_size);
    for (int b = 0; b < B; ++b) {
        float t = temps ? temps[b] : 0.0f;
        float p = top_ps ? top_ps[b] : 1.0f;
        int k = top_ks ? top_ks[b] : 0;
        float mp = min_ps ? min_ps[b] : 0.0f;
        int32_t bias_tok = -1;
        float bias_val = 0.0f;
        if (think_trackers && think_trackers[b]) {
            bias_tok = think_trackers[b]->end_message_id;
            bias_val = think_trackers[b]->end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> dry_pen;
        const std::vector<std::pair<int32_t, float>>* dry_ptr = nullptr;
        if (dry_trackers && dry_trackers[b] && dry_trackers[b]->enabled()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, dry_pen);
            if (!dry_pen.empty()) dry_ptr = &dry_pen;
        }
        std::memcpy(row.data(), flat_logits.data() + (size_t)b * (size_t)cfg.vocab_size, (size_t)cfg.vocab_size * sizeof(float));
        h_out_tokens[b] = sample_token(row, t, p, *rngs[b], 0.0f, bias_tok, bias_val, k, mp, dry_ptr);
    }
}

int NemoChonkModel::try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    const int max_k = (impl->verify_cp_width > 1) ? (impl->verify_cp_width - 1) : (kMaxVerifyT - 1);
    if (impl->df2_loaded) {
        if (!h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
        int nd = std::min(num_draft, std::min(impl->df2_cfg.block_size - 1, max_k));
        draft_tokens(anchor_tok, anchor_pos, nd, h_out_drafts, slot_id, nullptr, nullptr);
        return nd;
    }
    if ((!mtp.loaded && !spec_ngram) || num_draft <= 0) return 0;
    @autoreleasepool {
        int k = std::min(num_draft, max_k);
        auto& sf = impl->slot_flags[(size_t)slot_id];
        if (supports_mtp_tap_ring() && sf.mtp_context_valid) {
            if (!sf.mtp_ring.empty()) {
                impl->flush_mtp_tap_ring(cfg, slot_id);
            }
            if (sf.mtp_context_valid && !sf.mtp_ring.is_continuous_at(anchor_pos)) {
                sf.mtp_ring.reset();
                sf.mtp_context_valid = false;
            }
        }
        bool use_mtp = mtp.loaded && sf.mtp_context_valid;
        int ngram_hits = 0;
        if (spec_ngram && slot_id >= 0 && slot_id < (int)impl->ngram_drafters.size()) {
            ngram_hits = impl->ngram_drafters[(size_t)slot_id].try_draft(anchor_tok, anchor_pos, k, h_out_drafts, true);
        }
        NemoChonkHybridDraftPlan plan = nemochonk_hybrid_draft_plan(k, ngram_hits, use_mtp);
        if (plan.total_drafts == 0) {
            sf.last_draft_skipped_mtp = true;
            return 0;
        }
        if (plan.run_mtp == 0) {
            sf.last_draft_skipped_mtp = true;
            return plan.total_drafts;
        }
        sf.last_draft_skipped_mtp = false;

        int32_t* tok_ptr = reinterpret_cast<int32_t*>(impl->d_tok_ids.contents);
        tok_ptr[0] = anchor_tok;
        for (int i = 0; i < plan.use_ngram; ++i) tok_ptr[i + 1] = h_out_drafts[i];
        int n_prefix = 1 + plan.use_ngram;
        int total_steps = std::min((n_prefix - 1) + plan.run_mtp, kMaxVerifyT - 1);
        size_t slot_h_off = (size_t)slot_id * (size_t)cfg.dim * 2u;

        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < n_prefix - 1; ++i) {
            id<MTLBuffer> prev_h = (i == 0) ? impl->mtp_last_hidden : impl->d_mtp_h;
            size_t prev_off = (i == 0) ? slot_h_off : 0u;
            int mpos = std::max(0, anchor_pos - 1 + i);
            impl->encode_mtp_step(cb, enc, cfg, max_seq_len, 1, mpos,
                                  impl->d_tok_ids, (size_t)i * sizeof(int32_t),
                                  prev_h, prev_off, impl->d_mtp_h, 0, nil, 0, slot_id);
        }
        int produced = 0;
        for (int i = n_prefix - 1; i < total_steps; ++i) {
            id<MTLBuffer> in_tok = (i == n_prefix - 1) ? impl->d_tok_ids : impl->d_mtp_tok;
            size_t in_off = (i == n_prefix - 1) ? ((size_t)i * sizeof(int32_t)) : ((size_t)(produced - 1) * sizeof(int32_t));
            id<MTLBuffer> prev_h = (i == 0) ? impl->mtp_last_hidden : impl->d_mtp_h;
            size_t prev_off = (i == 0) ? slot_h_off : 0u;
            int mpos = std::max(0, anchor_pos - 1 + i);
            impl->encode_mtp_step(cb, enc, cfg, max_seq_len, 1, mpos,
                                  in_tok, in_off, prev_h, prev_off,
                                  impl->d_mtp_h, 0, impl->d_mtp_tok, (size_t)produced * sizeof(int32_t), slot_id);
            ++produced;
        }
        [enc endEncoding];
        impl->commit_and_wait(cb);
        if (produced > 0) {
            std::memcpy(h_out_drafts + plan.use_ngram, impl->d_mtp_tok.contents, (size_t)produced * sizeof(int32_t));
        }
        return plan.total_drafts;
    }
}

void NemoChonkModel::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                                  const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!impl->df2_loaded) {
        draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
        if (h_out_q) {
            for (int i = 0; i < num_draft; ++i) {
                h_out_q[i].count = 1;
                h_out_q[i].probs[0] = 1.0f;
                h_out_q[i].ids[0] = h_out_drafts[i];
                h_out_q[i].pre_conf = 0.8f;
            }
        }
        return;
    }
    if (!h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    @autoreleasepool {
        const auto& dc = impl->df2_cfg;
        const uint32_t B = (uint32_t)std::min(num_draft + 1, std::min(dc.block_size, kMaxVerifyT));
        const int nd = (int)B - 1;
        if (nd <= 0) return;
        const uint32_t D = (uint32_t)dc.hidden_size;
        const uint32_t I = (uint32_t)dc.intermediate_size;
        const uint32_t K_conv = (uint32_t)dc.conv_kernel_size;
        const uint32_t kv_dim = (uint32_t)(dc.num_kv_heads * dc.head_dim);
        const uint32_t top_k = (uint32_t)dc.selector_top_k;

        int32_t* tids = reinterpret_cast<int32_t*>(impl->df2_tok_ids.contents);
        tids[0] = anchor_tok;
        for (uint32_t i = 1u; i < B; ++i) tids[i] = dc.mask_token_id;

        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        NcDf2EmbedParams ep{B, D, (uint32_t)cfg.vocab_size};
        [enc setComputePipelineState:impl->p_df2_embed];
        [enc setBuffer:impl->df2_tok_ids offset:0 atIndex:0];
        [enc setBuffer:impl->tok_embeddings offset:0 atIndex:1];
        [enc setBuffer:impl->df2_res offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        NcRmsNormParams erp{B, D, dc.rms_norm_eps};
        for (int l = 0; l < dc.num_layers; ++l) {
            const auto& dlw = impl->df2_layers[(size_t)l];
            const uint32_t use_rope = dc.layer_uses_rope(l) ? 1u : 0u;
            const uint32_t l_cap = (uint32_t)impl->df2_layer_kv_cap[(size_t)l];
            const uint32_t l_win = (uint32_t)dc.layer_window(l);
            const size_t slot_kv_off = (size_t)slot_id * (size_t)l_cap * (size_t)kv_dim * 2u;

            if (l == 0) {
                impl->encode_rmsnorm(enc, impl->df2_res, 0, dlw.input_ln, impl->df2_x, 0, (int)B, (int)D, dc.rms_norm_eps);
            }

            impl->encode_linear(enc, (int)B, impl->df2_x, 0, dlw.attn_conv_proj, impl->df2_dyn, 0, false);
            NcDf2ConvParams cv0{B, D, (uint32_t)dc.conv_group_size, K_conv, 0u};
            [enc setComputePipelineState:impl->p_df2_conv];
            [enc setBuffer:impl->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl->encode_linear(enc, (int)B, impl->df2_xc, 0, dlw.q_proj, impl->df2_q, 0, false);
            impl->encode_linear(enc, (int)B, impl->df2_xc, 0, dlw.k_proj, impl->df2_k, 0, false);
            impl->encode_linear(enc, (int)B, impl->df2_xc, 0, dlw.v_proj, impl->df2_v, 0, false);

            NcDf2QkRopeParams qrp_q{(uint32_t)anchor_pos, B, (uint32_t)dc.num_heads,
                                    (uint32_t)dc.head_dim, dc.rope_theta, dc.rms_norm_eps, use_rope};
            [enc setComputePipelineState:impl->p_df2_qk_rope];
            [enc setBuffer:impl->df2_q offset:0 atIndex:0];
            [enc setBuffer:dlw.q_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_q length:sizeof(qrp_q) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)dc.num_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)dc.head_dim, 1, 1)];

            NcDf2QkRopeParams qrp_k{(uint32_t)anchor_pos, B, (uint32_t)dc.num_kv_heads,
                                    (uint32_t)dc.head_dim, dc.rope_theta, dc.rms_norm_eps, use_rope};
            [enc setComputePipelineState:impl->p_df2_qk_rope];
            [enc setBuffer:impl->df2_k offset:0 atIndex:0];
            [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_k length:sizeof(qrp_k) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)dc.num_kv_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)dc.head_dim, 1, 1)];

            const uint32_t ctx_len = (l_win > 0u) ? std::min((uint32_t)anchor_pos, l_win) : std::min((uint32_t)anchor_pos, l_cap);
            const uint32_t num_splits = (ctx_len >= 512u && dc.head_dim == 128 &&
                                         impl->p_df2_attn_sk != nil && impl->p_df2_attn_red != nil &&
                                         impl->df2_attn_part_o != nil && impl->df2_attn_part_ml != nil)
                ? std::min<uint32_t>(32u, (ctx_len + 255u) / 256u)
                : 1u;
            if (num_splits > 1u) {
                NcDf2BlockAttnSplitParams dap{(uint32_t)anchor_pos, B, l_cap, l_win,
                                              (uint32_t)dc.num_heads, (uint32_t)dc.num_kv_heads, (uint32_t)dc.head_dim, num_splits};
                [enc setComputePipelineState:impl->p_df2_attn_sk];
                [enc setBuffer:impl->df2_q offset:0 atIndex:0];
                [enc setBuffer:impl->df2_k_cache[(size_t)l] offset:slot_kv_off atIndex:1];
                [enc setBuffer:impl->df2_v_cache[(size_t)l] offset:slot_kv_off atIndex:2];
                [enc setBuffer:impl->df2_attn_part_o offset:0 atIndex:3];
                [enc setBuffer:impl->df2_attn_part_ml offset:0 atIndex:4];
                [enc setBytes:&dap length:sizeof(dap) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)dc.num_kv_heads, num_splits, (B + 3u) / 4u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:impl->p_df2_attn_red];
                [enc setBuffer:impl->df2_q offset:0 atIndex:0];
                [enc setBuffer:impl->df2_k offset:0 atIndex:1];
                [enc setBuffer:impl->df2_v offset:0 atIndex:2];
                [enc setBuffer:impl->df2_attn_part_o offset:0 atIndex:3];
                [enc setBuffer:impl->df2_attn_part_ml offset:0 atIndex:4];
                [enc setBuffer:impl->df2_attn_out offset:0 atIndex:5];
                [enc setBytes:&dap length:sizeof(dap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)dc.num_heads, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                NcDf2BlockAttnParams dap{(uint32_t)anchor_pos, B, l_cap, l_win,
                                         (uint32_t)dc.num_heads, (uint32_t)dc.num_kv_heads, (uint32_t)dc.head_dim};
                [enc setComputePipelineState:impl->p_df2_attn];
                [enc setBuffer:impl->df2_q offset:0 atIndex:0];
                [enc setBuffer:impl->df2_k offset:0 atIndex:1];
                [enc setBuffer:impl->df2_v offset:0 atIndex:2];
                [enc setBuffer:impl->df2_k_cache[(size_t)l] offset:slot_kv_off atIndex:3];
                [enc setBuffer:impl->df2_v_cache[(size_t)l] offset:slot_kv_off atIndex:4];
                [enc setBuffer:impl->df2_attn_out offset:0 atIndex:5];
                [enc setBytes:&dap length:sizeof(dap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)dc.num_heads, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            impl->encode_linear(enc, (int)B, impl->df2_attn_out, 0, dlw.o_proj, impl->df2_proj_out, 0, false);

            NcDf2ConvParams cv1{B, D, (uint32_t)dc.conv_group_size, K_conv, 1u};
            [enc setComputePipelineState:impl->p_df2_conv];
            [enc setBuffer:impl->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:(size_t)K_conv * (size_t)D * 2u atIndex:1];
            [enc setBuffer:impl->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:impl->p_df2_add_rmsnorm];
            [enc setBuffer:impl->df2_res offset:0 atIndex:0];
            [enc setBuffer:impl->df2_xc offset:0 atIndex:1];
            [enc setBuffer:dlw.post_ln offset:0 atIndex:2];
            [enc setBuffer:impl->df2_x offset:0 atIndex:3];
            [enc setBytes:&erp length:sizeof(erp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl->encode_linear(enc, (int)B, impl->df2_x, 0, dlw.mlp_conv_proj, impl->df2_dyn, 0, false);
            [enc setComputePipelineState:impl->p_df2_conv];
            [enc setBuffer:impl->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl->encode_linear(enc, (int)B, impl->df2_xc, 0, dlw.gate_proj, impl->df2_mlp_g, 0, false);
            impl->encode_linear(enc, (int)B, impl->df2_xc, 0, dlw.up_proj, impl->df2_mlp_u, 0, false);
            {
                uint32_t n_sw = B * I;
                [enc setComputePipelineState:impl->p_df2_swiglu];
                [enc setBuffer:impl->df2_mlp_g offset:0 atIndex:0];
                [enc setBuffer:impl->df2_mlp_u offset:0 atIndex:1];
                [enc setBuffer:impl->df2_mlp_g offset:0 atIndex:2];
                [enc setBytes:&n_sw length:sizeof(n_sw) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(n_sw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            impl->encode_linear(enc, (int)B, impl->df2_mlp_g, 0, dlw.down_proj, impl->df2_proj_out, 0, false);

            [enc setComputePipelineState:impl->p_df2_conv];
            [enc setBuffer:impl->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:(size_t)K_conv * (size_t)D * 2u atIndex:1];
            [enc setBuffer:impl->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (l + 1 < dc.num_layers) {
                [enc setComputePipelineState:impl->p_df2_add_rmsnorm];
                [enc setBuffer:impl->df2_res offset:0 atIndex:0];
                [enc setBuffer:impl->df2_xc offset:0 atIndex:1];
                [enc setBuffer:impl->df2_layers[(size_t)(l + 1)].input_ln offset:0 atIndex:2];
                [enc setBuffer:impl->df2_x offset:0 atIndex:3];
                [enc setBytes:&erp length:sizeof(erp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                NcRmsNormParams nrp{(uint32_t)nd, D, dc.rms_norm_eps};
                [enc setComputePipelineState:impl->p_df2_add_rmsnorm];
                [enc setBuffer:impl->df2_res offset:(size_t)D * 2u atIndex:0];
                [enc setBuffer:impl->df2_xc offset:(size_t)D * 2u atIndex:1];
                [enc setBuffer:impl->df2_final_norm offset:0 atIndex:2];
                [enc setBuffer:impl->df2_x offset:0 atIndex:3];
                [enc setBytes:&nrp length:sizeof(nrp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        impl->encode_linear(enc, nd, impl->df2_x, 0, impl->df2_hot_lm_head, impl->df2_logits_f32, 0, true);
        impl->encode_linear(enc, nd, impl->df2_x, 0, impl->df2_sel_hproj, impl->df2_h_sel, 0, false);

        NcDf2TopKParams tkp{(uint32_t)nd, (uint32_t)impl->df2_hot_vocab, top_k, 32u};
        [enc setComputePipelineState:impl->p_df2_topk_split];
        [enc setBuffer:impl->df2_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:impl->df2_part_v offset:0 atIndex:1];
        [enc setBuffer:impl->df2_part_i offset:0 atIndex:2];
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32u, (uint32_t)nd, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:impl->p_df2_topk_merge];
        [enc setBuffer:impl->df2_part_v offset:0 atIndex:0];
        [enc setBuffer:impl->df2_part_i offset:0 atIndex:1];
        [enc setBuffer:impl->df2_top_v offset:0 atIndex:2];
        [enc setBuffer:impl->df2_top_i offset:0 atIndex:3];
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const bool use_gpu_sel = impl->p_df2_select_path != nil &&
                                 impl->df2_out_drafts != nil &&
                                 impl->df2_out_q != nil &&
                                 nemochonk_df2_can_gpu_select_path(nd, dc.selector_rank, dc.selector_top_k, sel_params);
        if (use_gpu_sel) {
            const bool has_sel = (dc.selector_rank > 0 && impl->df2_h_sel != nil &&
                                  impl->df2_sel_pred_cb != nil && impl->df2_sel_succ_cb != nil);
            NcDf2SelectPathParams sp{};
            sp.anchor_tok = anchor_tok;
            sp.nd = (uint32_t)nd;
            sp.rank = has_sel ? (uint32_t)dc.selector_rank : 0u;
            sp.cand_k = (uint32_t)dc.selector_top_k;
            sp.has_selector = has_sel ? 1u : 0u;
            sp.write_q = h_out_q ? 1u : 0u;
            sp.inv_temp = sel_params ? sel_params->inv_temp : 0.0f;
            sp.top_p = sel_params ? sel_params->top_p : 1.0f;
            sp.top_k = sel_params ? sel_params->top_k : 0;
            sp.min_p = sel_params ? sel_params->min_p : 0.0f;
            sp.softcap = sel_params ? sel_params->softcap : 0.0f;
            if (sel_params) {
                for (int i = 0; i < 16; ++i) sp.u[i] = sel_params->u[i];
            } else {
                for (int i = 0; i < 16; ++i) sp.u[i] = 0.5f;
            }
            [enc setComputePipelineState:impl->p_df2_select_path];
            [enc setBuffer:impl->df2_top_v offset:0 atIndex:0];
            [enc setBuffer:impl->df2_top_i offset:0 atIndex:1];
            [enc setBuffer:(has_sel ? impl->df2_h_sel : impl->df2_top_v) offset:0 atIndex:2];
            [enc setBuffer:(has_sel ? impl->df2_sel_pred_cb : impl->df2_top_v) offset:0 atIndex:3];
            [enc setBuffer:(has_sel ? impl->df2_sel_succ_cb : impl->df2_top_v) offset:0 atIndex:4];
            [enc setBuffer:impl->df2_out_drafts offset:0 atIndex:5];
            [enc setBuffer:impl->df2_out_q offset:0 atIndex:6];
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        impl->commit_and_wait(cb);

        if (use_gpu_sel) {
            std::memcpy(h_out_drafts, impl->df2_out_drafts.contents, (size_t)nd * sizeof(int32_t));
            if (h_out_q) {
                std::memcpy(h_out_q, impl->df2_out_q.contents, (size_t)nd * sizeof(DraftTokenDist));
            }
        } else {
            const float* top_v = reinterpret_cast<const float*>(impl->df2_top_v.contents);
            const int32_t* top_i = reinterpret_cast<const int32_t*>(impl->df2_top_i.contents);
            const uint16_t* h_sel = reinterpret_cast<const uint16_t*>(impl->df2_h_sel.contents);
            const uint16_t* pred_cb = reinterpret_cast<const uint16_t*>(impl->df2_sel_pred_cb.contents);
            const uint16_t* succ_cb = reinterpret_cast<const uint16_t*>(impl->df2_sel_succ_cb.contents);

            dflash2_select_path_host(
                anchor_tok, top_v, top_i, h_sel, pred_cb, succ_cb,
                nd, dc.selector_rank, dc.selector_top_k, h_out_drafts, h_out_q, &impl->df2_sel_pv, sel_params);
        }
        for (int pos = nd; pos < num_draft; ++pos) {
            h_out_drafts[pos] = anchor_tok;
            if (h_out_q) {
                h_out_q[pos].count = 1;
                h_out_q[pos].ids[0] = anchor_tok;
                h_out_q[pos].probs[0] = 1.0f;
                h_out_q[pos].pre_conf = 0.0f;
            }
        }
    }
}

void NemoChonkModel::forward_verify_greedy_slot(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    @autoreleasepool {
        impl->flush_pending_rollbacks(cfg);
        const int max_v = (impl->verify_cp_width > 0) ? impl->verify_cp_width : kMaxVerifyT;
        int Tv = std::min(T, max_v);
        auto& sf = impl->slot_flags[(size_t)slot_id];
        if (supports_mtp_tap_ring() && sf.mtp_context_valid) {
            if (!sf.mtp_ring.empty()) {
                impl->flush_mtp_tap_ring(cfg, slot_id);
            }
            if (sf.mtp_context_valid && !sf.mtp_ring.is_continuous_at(start_pos)) {
                sf.mtp_ring.reset();
                sf.mtp_context_valid = false;
            }
        }
        sf.verify_pending = true;
        sf.chain_draft_valid = false;
        if (spec_ngram && slot_id >= 0 && slot_id < (int)impl->ngram_drafters.size()) {
            impl->ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, Tv);
        }
        std::memcpy(impl->d_tok_ids.contents, h_tokens, (size_t)Tv * sizeof(int32_t));
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        impl->encode_forward_chunk(cb, cfg, max_seq_len, df2.loaded || mtp.loaded || spec_ngram, Tv, start_pos, slot_id, true, false, true, true);
        impl->commit_and_wait(cb);
        std::memcpy(h_out_tokens, impl->d_argmax.contents, (size_t)Tv * sizeof(int32_t));
    }
}

SpecVerifyResult NemoChonkModel::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p,
    std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
    int top_k, const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists,
    float min_p, const DryRepetitionTracker* dry_tracker, int slot_id) {
    @autoreleasepool {
        impl->flush_pending_rollbacks(cfg);
        const int max_v = (impl->verify_cp_width > 0) ? impl->verify_cp_width : kMaxVerifyT;
        int Tv = std::min(T, max_v);
        auto& sf = impl->slot_flags[(size_t)slot_id];
        if (supports_mtp_tap_ring() && sf.mtp_context_valid) {
            if (!sf.mtp_ring.empty()) {
                impl->flush_mtp_tap_ring(cfg, slot_id);
            }
            if (sf.mtp_context_valid && !sf.mtp_ring.is_continuous_at(start_pos)) {
                sf.mtp_ring.reset();
                sf.mtp_context_valid = false;
            }
        }
        sf.verify_pending = true;
        sf.chain_draft_valid = false;
        if (spec_ngram && slot_id >= 0 && slot_id < (int)impl->ngram_drafters.size()) {
            impl->ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, Tv);
        }
        std::memcpy(impl->d_tok_ids.contents, h_tokens, (size_t)Tv * sizeof(int32_t));
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        impl->encode_forward_chunk(cb, cfg, max_seq_len, df2.loaded || mtp.loaded || spec_ngram, Tv, start_pos, slot_id, true, true, true, true);
        impl->commit_and_wait(cb);
        return speculative_verify_sequence(
            reinterpret_cast<const float*>(impl->d_logits.contents),
            Tv - 1, cfg.vocab_size, h_tokens + 1,
            temperature, top_p, rng, 0.0f, q_dists, think_tracker, top_k, min_p, dry_tracker);
    }
}

void NemoChonkModel::forward_batch_verify_ragged_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    int total_rows = 0;
    for (int b = 0; b < B; ++b) total_rows += h_lens[b];
    if (total_rows <= 0) return;
    if (!supports_heterogeneous_batch_verify() || B > max_slots || total_rows > max_packed_verify_rows ||
        impl->d_ragged_slots == nil || impl->d_ragged_offsets == nil || impl->d_ragged_lens == nil) {
        int off = 0;
        for (int b = 0; b < B; ++b) {
            forward_verify_greedy_slot(h_tokens + off, h_lens[b], h_positions[b], h_out_tokens + off, h_slots[b]);
            if (B > 1 && h_slots[b] >= 0 && h_slots[b] < (int)impl->slot_flags.size()) {
                auto& sf = impl->slot_flags[(size_t)h_slots[b]];
                sf.verify_pending = false;
                sf.mtp_context_valid = false;
                sf.mtp_ring.reset();
            }
            off += h_lens[b];
        }
        return;
    }

    @autoreleasepool {
        impl->flush_pending_rollbacks(cfg);
        std::vector<int32_t> h_offsets((size_t)B);
        std::vector<int32_t> h_row_slots((size_t)total_rows);
        std::vector<int32_t> h_row_pos((size_t)total_rows);
        int off = 0;
        int max_pos = 0;
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int L = h_lens[b];
            h_offsets[(size_t)b] = off;
            if (sid >= 0 && sid < (int)impl->slot_flags.size()) {
                auto& sf = impl->slot_flags[(size_t)sid];
                if (sf.mtp_context_valid) {
                    if (!sf.mtp_ring.empty()) {
                        impl->flush_mtp_tap_ring(cfg, sid);
                    }
                    if (sf.mtp_context_valid && !sf.mtp_ring.is_continuous_at(h_positions[b])) {
                        sf.mtp_ring.reset();
                        sf.mtp_context_valid = false;
                    }
                }
                sf.verify_pending = true;
                sf.chain_draft_valid = false;
                if (L == 1) sf.last_draft_skipped_mtp = true;
            }
            if (spec_ngram && sid >= 0 && sid < (int)impl->ngram_drafters.size()) {
                impl->ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + off, L);
            }
            for (int t = 0; t < L; ++t) {
                h_row_slots[(size_t)(off + t)] = sid;
                h_row_pos[(size_t)(off + t)] = h_positions[b] + t;
                if (h_positions[b] + t > max_pos) max_pos = h_positions[b] + t;
            }
            off += L;
        }

        std::memcpy(impl->d_tok_ids.contents, h_tokens, (size_t)total_rows * sizeof(int32_t));
        std::memcpy(impl->d_ragged_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_ragged_offsets.contents, h_offsets.data(), (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_ragged_lens.contents, h_lens, (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_batch_slots.contents, h_row_slots.data(), (size_t)total_rows * sizeof(int32_t));
        std::memcpy(impl->d_batch_pos.contents, h_row_pos.data(), (size_t)total_rows * sizeof(int32_t));

        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        impl->encode_batch_verify_ragged_step(cb, cfg, max_seq_len, B, total_rows, max_pos, false);
        impl->commit_and_wait(cb);
        if (h_out_tokens) {
            std::memcpy(h_out_tokens, impl->d_argmax.contents, (size_t)total_rows * sizeof(int32_t));
        }
    }
}

void NemoChonkModel::forward_batch_verify_ragged_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    int total_rows = 0;
    for (int b = 0; b < B; ++b) total_rows += h_lens[b];
    if (total_rows <= 0) return;
    h_logits_flat.resize((size_t)total_rows * (size_t)cfg.vocab_size);
    if (!supports_heterogeneous_batch_verify() || B > max_slots || total_rows > max_packed_verify_rows ||
        impl->d_ragged_slots == nil || impl->d_ragged_offsets == nil || impl->d_ragged_lens == nil) {
        int off = 0;
        for (int b = 0; b < B; ++b) {
            @autoreleasepool {
                impl->flush_pending_rollbacks(cfg);
                const int max_v = (impl->verify_cp_width > 0) ? impl->verify_cp_width : kMaxVerifyT;
                int Tv = std::min(h_lens[b], max_v);
                const int sid = h_slots[b];
                if (sid >= 0 && sid < (int)impl->slot_flags.size()) {
                    auto& sf = impl->slot_flags[(size_t)sid];
                    if (supports_mtp_tap_ring() && !sf.mtp_ring.empty()) {
                        impl->flush_mtp_tap_ring(cfg, sid);
                    }
                    sf.verify_pending = true;
                    sf.chain_draft_valid = false;
                }
                std::memcpy(impl->d_tok_ids.contents, h_tokens + off, (size_t)Tv * sizeof(int32_t));
                id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                impl->encode_forward_chunk(cb, cfg, max_seq_len, df2.loaded || mtp.loaded || spec_ngram, Tv, h_positions[b], sid, true, true, true, true);
                impl->commit_and_wait(cb);
                std::memcpy(h_logits_flat.data() + (size_t)off * (size_t)cfg.vocab_size, impl->d_logits.contents, (size_t)Tv * (size_t)cfg.vocab_size * sizeof(float));
                if (B > 1 && sid >= 0 && sid < (int)impl->slot_flags.size()) {
                    auto& sf = impl->slot_flags[(size_t)sid];
                    sf.verify_pending = false;
                    sf.mtp_context_valid = false;
                    sf.mtp_ring.reset();
                }
            }
            off += h_lens[b];
        }
        return;
    }

    @autoreleasepool {
        impl->flush_pending_rollbacks(cfg);
        std::vector<int32_t> h_offsets((size_t)B);
        std::vector<int32_t> h_row_slots((size_t)total_rows);
        std::vector<int32_t> h_row_pos((size_t)total_rows);
        int off = 0;
        int max_pos = 0;
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int L = h_lens[b];
            h_offsets[(size_t)b] = off;
            if (sid >= 0 && sid < (int)impl->slot_flags.size()) {
                auto& sf = impl->slot_flags[(size_t)sid];
                if (sf.mtp_context_valid) {
                    if (!sf.mtp_ring.empty()) {
                        impl->flush_mtp_tap_ring(cfg, sid);
                    }
                    if (sf.mtp_context_valid && !sf.mtp_ring.is_continuous_at(h_positions[b])) {
                        sf.mtp_ring.reset();
                        sf.mtp_context_valid = false;
                    }
                }
                sf.verify_pending = true;
                sf.chain_draft_valid = false;
                if (L == 1) sf.last_draft_skipped_mtp = true;
            }
            if (spec_ngram && sid >= 0 && sid < (int)impl->ngram_drafters.size()) {
                impl->ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + off, L);
            }
            for (int t = 0; t < L; ++t) {
                h_row_slots[(size_t)(off + t)] = sid;
                h_row_pos[(size_t)(off + t)] = h_positions[b] + t;
                if (h_positions[b] + t > max_pos) max_pos = h_positions[b] + t;
            }
            off += L;
        }

        std::memcpy(impl->d_tok_ids.contents, h_tokens, (size_t)total_rows * sizeof(int32_t));
        std::memcpy(impl->d_ragged_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_ragged_offsets.contents, h_offsets.data(), (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_ragged_lens.contents, h_lens, (size_t)B * sizeof(int32_t));
        std::memcpy(impl->d_batch_slots.contents, h_row_slots.data(), (size_t)total_rows * sizeof(int32_t));
        std::memcpy(impl->d_batch_pos.contents, h_row_pos.data(), (size_t)total_rows * sizeof(int32_t));

        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        impl->encode_batch_verify_ragged_step(cb, cfg, max_seq_len, B, total_rows, max_pos, true);
        impl->commit_and_wait(cb);
        std::memcpy(h_logits_flat.data(), impl->d_logits.contents, (size_t)total_rows * (size_t)cfg.vocab_size * sizeof(float));
    }
}

void NemoChonkModel::rollback_conv_states_batch(const int32_t* h_lens, const int32_t* h_slots, int B) {
    if (B <= 0 || !h_lens || !h_slots) return;
    if (B == 1 || impl->df2_loaded) {
        for (int b = 0; b < B; ++b) {
            rollback_conv_states(h_lens[b], h_slots[b]);
        }
        return;
    }
    const int ck_w = impl->verify_cp_width;
    if ((!mtp.loaded && !spec_ngram) || ck_w <= 0 || cfg.num_gdp_blocks <= 0) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        bool any = false;
        for (int b = 0; b < B; ++b) {
            int accepted_len = h_lens[b];
            int slot_id = h_slots[b];
            if (slot_id < 0 || slot_id >= max_slots || accepted_len <= 0 || accepted_len > ck_w) continue;
            impl->encode_gdp_rollback_blit(cb, cfg, accepted_len, slot_id);
            any = true;
        }
        if (any) impl->commit_and_wait(cb);
    }
}

void NemoChonkModel::rollback_conv_states(int accepted_len, int slot_id) {
    const int ck_w = impl->verify_cp_width;
    if ((!df2.loaded && !mtp.loaded && !spec_ngram) || ck_w <= 0 || accepted_len <= 0 || accepted_len > ck_w) return;
    if (impl->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
        impl->df2_pending_rollbacks.defer(slot_id, accepted_len, ck_w);
        return;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        impl->encode_gdp_rollback_blit(cb, cfg, accepted_len, slot_id);
        impl->commit_and_wait(cb);
    }
}

void NemoChonkModel::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (impl->df2_loaded) {
        const int rb_len = (slot_id >= 0 && slot_id < max_slots) ? impl->df2_pending_rollbacks.take(slot_id) : 0;
        auto flush_only_rb = [&]() {
            if (rb_len > 0) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                    impl->encode_gdp_rollback_blit(cb, cfg, rb_len, slot_id);
                    impl->commit_async(cb);
                }
            }
        };
        if (slot_id < 0 || slot_id >= max_slots || count <= 0 || !impl->b_aux_taps) {
            flush_only_rb();
            return;
        }
        auto& sf = impl->slot_flags[(size_t)slot_id];
        sf.verify_pending = false;
        sf.last_draft_skipped_mtp = false;
        if (spec_ngram && slot_id < (int)impl->ngram_drafters.size()) {
            impl->ngram_drafters[(size_t)slot_id].on_commit(start_pos, count);
        }
        int& pre = impl->df2_precommitted_len[(size_t)slot_id];
        if (pre > 0 && aux_tok_offset == 0 && count > pre) {
            start_pos += pre;
            count -= pre;
            pre = 0;
        }
        if (aux_tok_offset < 0 || aux_tok_offset >= impl->df2_aux_stride) {
            flush_only_rb();
            return;
        }
        count = std::min(count, impl->df2_aux_stride - aux_tok_offset);
        if (count <= 0) {
            flush_only_rb();
            return;
        }
        if (slot_id < (int)impl->df2_committed_start.size()) {
            nemochonk_df2_record_commit(
                impl->df2_committed_start[(size_t)slot_id],
                impl->df2_committed_end[(size_t)slot_id],
                start_pos, count);
        }

        @autoreleasepool {
            const auto& dc = impl->df2_cfg;
            const uint32_t D = (uint32_t)dc.hidden_size;
            const uint32_t n_taps = (uint32_t)dc.target_layer_ids.size();
            const uint32_t kv_dim = (uint32_t)(dc.num_kv_heads * dc.head_dim);
            const uint32_t stack_stride = (uint32_t)(impl->df2_aux_stride * (int)D);
            const int chunk_cap = std::max(1, impl->df2_max_ctx_cap);

            id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
            if (rb_len > 0) {
                impl->encode_gdp_rollback_blit(cb, cfg, rb_len, slot_id);
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (int off = 0; off < count; off += chunk_cap) {
                const uint32_t cur_T = (uint32_t)std::min(count - off, chunk_cap);
                const uint32_t cur_start = (uint32_t)(start_pos + off);
                const size_t aux_byte_off = (size_t)(aux_tok_offset + off) * (size_t)D * 2u;

                NcDf2ConcatParams cp{cur_T, D, stack_stride, n_taps};
                [enc setComputePipelineState:impl->p_df2_concat];
                [enc setBuffer:impl->b_aux_taps offset:aux_byte_off atIndex:0];
                [enc setBuffer:impl->df2_ctx_cat offset:0 atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n_taps * D, cur_T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                impl->encode_linear(enc, (int)cur_T, impl->df2_ctx_cat, 0, impl->df2_fc, impl->df2_ctx_fc, 0, false);
                impl->encode_rmsnorm(enc, impl->df2_ctx_fc, 0, impl->df2_hidden_norm, impl->df2_ctx_norm, 0, (int)cur_T, (int)D, dc.rms_norm_eps);

                for (int l = 0; l < dc.num_layers; ++l) {
                    const auto& dlw = impl->df2_layers[(size_t)l];
                    const uint32_t use_rope = dc.layer_uses_rope(l) ? 1u : 0u;
                    const uint32_t l_cap = (uint32_t)impl->df2_layer_kv_cap[(size_t)l];
                    const size_t slot_kv_off = (size_t)slot_id * (size_t)l_cap * (size_t)kv_dim * 2u;

                    impl->encode_linear(enc, (int)cur_T, impl->df2_ctx_norm, 0, dlw.k_proj, impl->df2_ctx_k, 0, false);
                    impl->encode_linear(enc, (int)cur_T, impl->df2_ctx_norm, 0, dlw.v_proj, impl->df2_ctx_v, 0, false);

                    NcDf2QkRopeParams qrp{cur_start, cur_T, (uint32_t)dc.num_kv_heads,
                                          (uint32_t)dc.head_dim, dc.rope_theta, dc.rms_norm_eps, use_rope};
                    [enc setComputePipelineState:impl->p_df2_qk_rope];
                    [enc setBuffer:impl->df2_ctx_k offset:0 atIndex:0];
                    [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
                    [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)dc.num_kv_heads, cur_T, 1)
                        threadsPerThreadgroup:MTLSizeMake((uint32_t)dc.head_dim, 1, 1)];

                    NcDf2RingKvParams rkp{cur_T, cur_start, l_cap, kv_dim};
                    const uint32_t n_kv = cur_T * kv_dim;
                    [enc setComputePipelineState:impl->p_df2_store_kv];
                    [enc setBuffer:impl->df2_ctx_k offset:0 atIndex:0];
                    [enc setBuffer:impl->df2_ctx_v offset:0 atIndex:1];
                    [enc setBuffer:impl->df2_k_cache[(size_t)l] offset:slot_kv_off atIndex:2];
                    [enc setBuffer:impl->df2_v_cache[(size_t)l] offset:slot_kv_off atIndex:3];
                    [enc setBytes:&rkp length:sizeof(rkp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            [enc endEncoding];
            impl->commit_async(cb);
        }
        return;
    }
    if ((!mtp.loaded && !spec_ngram) || count < 1 || count > max_packed_verify_rows) return;
    auto& sf = impl->slot_flags[(size_t)slot_id];
    if (!sf.verify_pending) return;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)impl->ngram_drafters.size()) {
        impl->ngram_drafters[(size_t)slot_id].on_commit(start_pos, count);
    }
    if (!mtp.loaded || !sf.mtp_context_valid) {
        sf.verify_pending = false;
        sf.last_draft_skipped_mtp = false;
        return;
    }
    @autoreleasepool {
        bool skip_flag = sf.last_draft_skipped_mtp;
        sf.verify_pending = false;
        sf.last_draft_skipped_mtp = false;
        const int D = cfg.dim;
        const int row_off = (aux_tok_offset >= 0 && aux_tok_offset + count <= max_packed_verify_rows) ? aux_tok_offset : 0;
        const size_t tok_byte_off = (size_t)row_off * sizeof(int32_t);
        const size_t vh_byte_off = (size_t)row_off * (size_t)D * 2u;
        int acc = count - 1;
        size_t slot_h_off = (size_t)slot_id * (size_t)D * 2u;
        if ((skip_flag && start_pos > 0) || acc > 0) {
            id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (skip_flag && start_pos > 0) {
                impl->encode_mtp_kv_commit(enc, cfg, 1, start_pos - 1,
                                           impl->d_tok_ids, tok_byte_off, impl->mtp_last_hidden, slot_h_off, slot_id);
            }
            if (acc > 0) {
                impl->encode_mtp_kv_commit(enc, cfg, acc, start_pos,
                                           impl->d_tok_ids, tok_byte_off + sizeof(int32_t), impl->d_verify_h, vh_byte_off, slot_id);
            }
            [enc endEncoding];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:impl->d_verify_h
                    sourceOffset:vh_byte_off + (size_t)acc * (size_t)D * 2u
                        toBuffer:impl->mtp_last_hidden
               destinationOffset:slot_h_off
                            size:(size_t)D * 2u];
            [blit endEncoding];
            impl->commit_and_wait(cb);
        } else {
            std::memcpy(
                reinterpret_cast<uint8_t*>(impl->mtp_last_hidden.contents) + slot_h_off,
                reinterpret_cast<const uint8_t*>(impl->d_verify_h.contents) + vh_byte_off + (size_t)acc * (size_t)D * 2u,
                (size_t)D * 2u);
        }
        sf.mtp_ring.last_committed_pos = start_pos + count - 1;
    }
}

void NemoChonkModel::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    if (B <= 0) return;
    if (!impl->df2_loaded || B == 1 || !impl->b_aux_taps) {
        for (int b = 0; b < B; ++b) {
            commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets ? aux_tok_offsets[b] : 0);
        }
        return;
    }

    struct BatchItem {
        int slot_id;
        int start_pos;
        int count;
        int aux_off;
        int row_off;
    };
    std::vector<BatchItem> items;
    items.reserve((size_t)B);
    int total_T = 0;
    for (int b = 0; b < B; ++b) {
        const int sid = slot_ids[b];
        int c = counts[b];
        int sp = start_pos[b];
        int aoff = aux_tok_offsets ? aux_tok_offsets[b] : 0;
        if (sid < 0 || sid >= max_slots || c <= 0) continue;
        auto& sf = impl->slot_flags[(size_t)sid];
        sf.verify_pending = false;
        sf.last_draft_skipped_mtp = false;
        if (spec_ngram && sid < (int)impl->ngram_drafters.size()) {
            impl->ngram_drafters[(size_t)sid].on_commit(sp, c);
        }
        int& pre = impl->df2_precommitted_len[(size_t)sid];
        if (pre > 0 && aoff == 0 && c > pre) {
            sp += pre;
            c -= pre;
            pre = 0;
        }
        if (aoff < 0 || aoff >= impl->df2_aux_stride) continue;
        c = std::min(c, impl->df2_aux_stride - aoff);
        if (c <= 0) continue;
        items.push_back(BatchItem{sid, sp, c, aoff, total_T});
        total_T += c;
    }
    if (items.empty()) return;
    if (items.size() == 1u || total_T > impl->df2_max_ctx_cap) {
        for (const auto& it : items) {
            commit_dspark_context(it.count, it.start_pos, it.slot_id, it.aux_off);
        }
        return;
    }
    for (const auto& it : items) {
        if (it.slot_id < (int)impl->df2_committed_start.size()) {
            nemochonk_df2_record_commit(
                impl->df2_committed_start[(size_t)it.slot_id],
                impl->df2_committed_end[(size_t)it.slot_id],
                it.start_pos, it.count);
        }
    }

    @autoreleasepool {
        const auto& dc = impl->df2_cfg;
        const uint32_t D = (uint32_t)dc.hidden_size;
        const uint32_t n_taps = (uint32_t)dc.target_layer_ids.size();
        const uint32_t kv_dim = (uint32_t)(dc.num_kv_heads * dc.head_dim);
        const uint32_t stack_stride = (uint32_t)(impl->df2_aux_stride * (int)D);

        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        if (impl->df2_pending_rollbacks.any()) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (const auto& it : items) {
                int rb_len = impl->df2_pending_rollbacks.take(it.slot_id);
                if (rb_len <= 0 || rb_len > impl->verify_cp_width || cfg.num_gdp_blocks <= 0) continue;
                const size_t ckpt_idx = (size_t)(rb_len - 1);
                for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
                    size_t c_src = ((size_t)it.slot_id * (size_t)impl->verify_cp_width + ckpt_idx) * impl->qkv_conv_slot_bytes;
                    size_t s_src = ((size_t)it.slot_id * (size_t)impl->verify_cp_width + ckpt_idx) * impl->ssm_slot_bytes;
                    [blit copyFromBuffer:impl->ckpt_qkv_conv[(size_t)g] sourceOffset:c_src toBuffer:impl->gdp_qkv_conv[(size_t)g] destinationOffset:(size_t)it.slot_id * impl->qkv_conv_slot_bytes size:impl->qkv_conv_slot_bytes];
                    [blit copyFromBuffer:impl->ckpt_ssm[(size_t)g] sourceOffset:s_src toBuffer:impl->gdp_ssm[(size_t)g] destinationOffset:(size_t)it.slot_id * impl->ssm_slot_bytes size:impl->ssm_slot_bytes];
                }
            }
            [blit endEncoding];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (const auto& it : items) {
            const size_t aux_byte_off = (size_t)it.aux_off * (size_t)D * 2u;
            const size_t cat_byte_off = (size_t)it.row_off * (size_t)n_taps * (size_t)D * 2u;
            NcDf2ConcatParams cp{(uint32_t)it.count, D, stack_stride, n_taps};
            [enc setComputePipelineState:impl->p_df2_concat];
            [enc setBuffer:impl->b_aux_taps offset:aux_byte_off atIndex:0];
            [enc setBuffer:impl->df2_ctx_cat offset:cat_byte_off atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_taps * D, (uint32_t)it.count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        impl->encode_linear(enc, total_T, impl->df2_ctx_cat, 0, impl->df2_fc, impl->df2_ctx_fc, 0, false);
        impl->encode_rmsnorm(enc, impl->df2_ctx_fc, 0, impl->df2_hidden_norm, impl->df2_ctx_norm, 0, total_T, (int)D, dc.rms_norm_eps);

        for (int l = 0; l < dc.num_layers; ++l) {
            const auto& dlw = impl->df2_layers[(size_t)l];
            const uint32_t use_rope = dc.layer_uses_rope(l) ? 1u : 0u;
            const uint32_t l_cap = (uint32_t)impl->df2_layer_kv_cap[(size_t)l];

            impl->encode_linear(enc, total_T, impl->df2_ctx_norm, 0, dlw.k_proj, impl->df2_ctx_k, 0, false);
            impl->encode_linear(enc, total_T, impl->df2_ctx_norm, 0, dlw.v_proj, impl->df2_ctx_v, 0, false);

            for (const auto& it : items) {
                const size_t kv_row_off = (size_t)it.row_off * (size_t)kv_dim * 2u;
                const size_t slot_kv_off = (size_t)it.slot_id * (size_t)l_cap * (size_t)kv_dim * 2u;

                NcDf2QkRopeParams qrp{(uint32_t)it.start_pos, (uint32_t)it.count, (uint32_t)dc.num_kv_heads,
                                      (uint32_t)dc.head_dim, dc.rope_theta, dc.rms_norm_eps, use_rope};
                [enc setComputePipelineState:impl->p_df2_qk_rope];
                [enc setBuffer:impl->df2_ctx_k offset:kv_row_off atIndex:0];
                [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
                [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)dc.num_kv_heads, (uint32_t)it.count, 1)
                    threadsPerThreadgroup:MTLSizeMake((uint32_t)dc.head_dim, 1, 1)];

                NcDf2RingKvParams rkp{(uint32_t)it.count, (uint32_t)it.start_pos, l_cap, kv_dim};
                const uint32_t n_kv = (uint32_t)it.count * kv_dim;
                [enc setComputePipelineState:impl->p_df2_store_kv];
                [enc setBuffer:impl->df2_ctx_k offset:kv_row_off atIndex:0];
                [enc setBuffer:impl->df2_ctx_v offset:kv_row_off atIndex:1];
                [enc setBuffer:impl->df2_k_cache[(size_t)l] offset:slot_kv_off atIndex:2];
                [enc setBuffer:impl->df2_v_cache[(size_t)l] offset:slot_kv_off atIndex:3];
                [enc setBytes:&rkp length:sizeof(rkp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        impl->commit_async(cb);
    }
}

bool NemoChonkModel::forward_verify_commit_draft(
    const int32_t* h_verify_in, int T, int start_pos, int next_B,
    int32_t* h_verify_out, int32_t* h_next_drafts, float* h_next_probs, int slot_id) {
    (void)h_next_probs;
    if (!mtp.loaded || df2.loaded || spec_ngram || impl->cold_plan.n_cold > 0) return false;
    if (!h_verify_in || !h_verify_out || slot_id < 0 || slot_id >= max_slots) return false;
    const int ck_w = impl->verify_cp_width;
    if (ck_w <= 0 || T < 2 || T > ck_w) return false;
    auto& sf = impl->slot_flags[(size_t)slot_id];
    if (!sf.mtp_context_valid || sf.last_draft_skipped_mtp) return false;
    if (supports_mtp_tap_ring()) {
        if (!sf.mtp_ring.empty()) {
            impl->flush_mtp_tap_ring(cfg, slot_id);
        }
        if (!sf.mtp_context_valid || !sf.mtp_ring.is_continuous_at(start_pos)) {
            sf.mtp_ring.reset();
            sf.mtp_context_valid = false;
            return false;
        }
    }
    if (start_pos < 0 || start_pos + T > max_seq_len) return false;
    const int safe_next_b = nemochonk_mtp_chain_next_b(start_pos, T, std::min(next_B, kMaxVerifyT - 1), max_seq_len);
    if (next_B > 0 && safe_next_b < next_B) return false;
    if (safe_next_b > 0 && !h_next_drafts) return false;

    @autoreleasepool {
        sf.verify_pending = false;
        sf.last_draft_skipped_mtp = false;
        sf.chain_draft_valid = false;
        std::memcpy(impl->d_tok_ids.contents, h_verify_in, (size_t)T * sizeof(int32_t));
        reinterpret_cast<int32_t*>(impl->d_chain_verify_pos.contents)[0] = start_pos;

        const int D = cfg.dim;
        const size_t slot_h_off = (size_t)slot_id * (size_t)D * 2u;
        const int k = T - 1;

        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = nil;
        impl->encode_forward_chunk(cb, cfg, max_seq_len, true, T, start_pos, slot_id, true, false, true, true, &enc);

        NcMtpAcceptParams ap{(uint32_t)T, (uint32_t)safe_next_b, (uint32_t)D};
        [enc setComputePipelineState:impl->p_mtp_accept];
        [enc setBuffer:impl->d_tok_ids offset:0 atIndex:0];
        [enc setBuffer:impl->d_argmax offset:0 atIndex:1];
        [enc setBuffer:impl->d_chain_verify_pos offset:0 atIndex:2];
        [enc setBuffer:impl->d_verify_h offset:0 atIndex:3];
        [enc setBuffer:impl->d_chain_acc offset:0 atIndex:4];
        [enc setBuffer:impl->d_chain_emitted offset:0 atIndex:5];
        [enc setBuffer:impl->d_chain_next_anchor offset:0 atIndex:6];
        [enc setBuffer:impl->d_chain_mtp_pos offset:0 atIndex:7];
        [enc setBuffer:impl->mtp_last_hidden offset:slot_h_off atIndex:8];
        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (cfg.num_gdp_blocks > 0) {
            const uint32_t conv_elems = (uint32_t)(impl->qkv_conv_slot_bytes / 2u);
            const uint32_t ssm_elems = (uint32_t)(impl->ssm_slot_bytes / 4u);
            const uint32_t max_rb_elems = std::max(conv_elems, ssm_elems);
            NcGdpRollbackParams rbp{(uint32_t)T, conv_elems, ssm_elems};
            [enc setComputePipelineState:impl->p_gdp_rollback];
            [enc setBuffer:impl->d_chain_acc offset:0 atIndex:0];
            [enc setBytes:&rbp length:sizeof(rbp) atIndex:5];
            const size_t c_live_off = (size_t)slot_id * impl->qkv_conv_slot_bytes;
            const size_t c_ckpt_off = (size_t)slot_id * (size_t)ck_w * impl->qkv_conv_slot_bytes;
            const size_t s_live_off = (size_t)slot_id * impl->ssm_slot_bytes;
            const size_t s_ckpt_off = (size_t)slot_id * (size_t)ck_w * impl->ssm_slot_bytes;
            for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
                [enc setBuffer:impl->gdp_qkv_conv[(size_t)g] offset:c_live_off atIndex:1];
                [enc setBuffer:impl->ckpt_qkv_conv[(size_t)g] offset:c_ckpt_off atIndex:2];
                [enc setBuffer:impl->gdp_ssm[(size_t)g] offset:s_live_off atIndex:3];
                [enc setBuffer:impl->ckpt_ssm[(size_t)g] offset:s_ckpt_off atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((max_rb_elems + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        if (k > 0) {
            impl->encode_mtp_kv_commit(enc, cfg, k, start_pos, impl->d_tok_ids, sizeof(int32_t), impl->d_verify_h, 0u, slot_id);
        }

        for (int i = 0; i < safe_next_b; ++i) {
            id<MTLBuffer> in_tok_buf = (i == 0) ? impl->d_chain_next_anchor : impl->d_mtp_tok;
            size_t in_tok_off = (i == 0) ? 0u : ((size_t)(i - 1) * sizeof(int32_t));
            id<MTLBuffer> prev_h_buf = (i == 0) ? impl->mtp_last_hidden : impl->d_mtp_h;
            size_t prev_h_off = (i == 0) ? slot_h_off : 0u;
            impl->encode_mtp_step(
                cb, enc, cfg, max_seq_len, 1, 0,
                in_tok_buf, in_tok_off,
                prev_h_buf, prev_h_off,
                impl->d_mtp_h, 0u,
                impl->d_mtp_tok, (size_t)i * sizeof(int32_t),
                slot_id, impl->d_chain_mtp_pos, (size_t)i * sizeof(int32_t),
                start_pos + T + i);
        }

        [enc endEncoding];
        impl->commit_and_wait(cb);

        std::memcpy(h_verify_out, impl->d_argmax.contents, (size_t)T * sizeof(int32_t));
        if (safe_next_b > 0) {
            std::memcpy(h_next_drafts, impl->d_mtp_tok.contents, (size_t)safe_next_b * sizeof(int32_t));
        }
        int emitted = reinterpret_cast<const int32_t*>(impl->d_chain_emitted.contents)[0];
        if (emitted > 0) {
            sf.mtp_ring.last_committed_pos = start_pos + emitted - 1;
        }
        return true;
    }
}

int NemoChonkModel::forward_spec_step_greedy(int32_t anchor_tok, int anchor_pos, int k_draft, int32_t* h_out_tokens, int slot_id) {
    if ((!df2.loaded && !mtp.loaded && !spec_ngram) || k_draft <= 0) {
        h_out_tokens[0] = forward_and_greedy(&anchor_tok, 1, anchor_pos, slot_id);
        return 1;
    }
    const int max_k = (impl->verify_cp_width > 1) ? (impl->verify_cp_width - 1) : (kMaxVerifyT - 1);
    int k = std::min(k_draft, max_k);
    int32_t drafts[kMaxVerifyT];
    auto& sf = impl->slot_flags[(size_t)slot_id];
    int n_draft = 0;
    if (mtp.loaded && !df2.loaded && !spec_ngram && sf.chain_draft_valid &&
        sf.chain_draft_anchor == anchor_tok && sf.chain_draft_pos == anchor_pos && sf.chain_draft_k >= k) {
        for (int i = 0; i < k; ++i) drafts[i] = sf.chain_drafts[i];
        n_draft = k;
        sf.chain_draft_valid = false;
    } else {
        sf.chain_draft_valid = false;
        n_draft = try_draft_tokens(anchor_tok, anchor_pos, k, drafts, slot_id);
    }
    if (n_draft <= 0) {
        h_out_tokens[0] = forward_and_greedy(&anchor_tok, 1, anchor_pos, slot_id);
        return 1;
    }
    int32_t verify_in[kMaxVerifyT];
    int32_t verify_out[kMaxVerifyT];
    verify_in[0] = anchor_tok;
    for (int i = 0; i < n_draft; ++i) verify_in[i + 1] = drafts[i];

    if (mtp.loaded && !df2.loaded && !spec_ngram && impl->cold_plan.n_cold == 0) {
        const int next_b = nemochonk_mtp_chain_next_b(anchor_pos, n_draft + 1, k, max_seq_len);
        int32_t next_drafts[kMaxVerifyT];
        if (forward_verify_commit_draft(verify_in, n_draft + 1, anchor_pos, next_b, verify_out, next_drafts, nullptr, slot_id)) {
            int accepted = nemochonk_verify_accept_count(drafts, verify_out, n_draft);
            for (int i = 0; i < accepted; ++i) h_out_tokens[i] = drafts[i];
            h_out_tokens[accepted] = verify_out[accepted];
            int emitted = accepted + 1;
            if (next_b > 0) {
                sf.chain_draft_valid = true;
                sf.chain_draft_anchor = verify_out[accepted];
                sf.chain_draft_pos = anchor_pos + emitted;
                sf.chain_draft_k = next_b;
                for (int i = 0; i < next_b; ++i) sf.chain_drafts[i] = next_drafts[i];
            }
            return emitted;
        }
    }

    forward_verify_greedy_slot(verify_in, n_draft + 1, anchor_pos, verify_out, slot_id);

    int accepted = nemochonk_verify_accept_count(drafts, verify_out, n_draft);
    for (int i = 0; i < accepted; ++i) h_out_tokens[i] = drafts[i];
    h_out_tokens[accepted] = verify_out[accepted];

    int emitted = accepted + 1;
    if (emitted < n_draft + 1) {
        rollback_conv_states(emitted, slot_id);
    }
    commit_dspark_context(emitted, anchor_pos, slot_id, 0);
    return emitted;
}

void NemoChonkModel::set_expert_pool(ExpertPoolClient* pool, int deadline_ms) {
    impl->expert_pool = pool;
    impl->expert_pool_deadline_ms = (deadline_ms > 0) ? deadline_ms : kExpertPoolDefaultDeadlineMs;
}

std::string NemoChonkModel::expert_pool_quant_format() const {
    for (const auto& bw : impl->blocks) {
        if (bw.spec.ffn != NemoChonkFfnType::MoE) continue;
        if (bw.has_exl3_experts()) return "exl3";
        if (bw.exp_w1 != nil) return "mxfp4";
    }
    return "mxfp4";
}

bool NemoChonkModel::eval_routed_experts(
    int block_idx, int T, int K,
    const uint16_t* h_lat_bf16, const int32_t* h_ids, const float* h_wts,
    uint16_t* h_out_bf16) {
    if (tp_size > 1) return false;
    if (!h_lat_bf16 || !h_ids || !h_wts || !h_out_bf16) return false;
    if (block_idx < 0 || static_cast<size_t>(block_idx) >= impl->blocks.size()) return false;
    if (T <= 0 || T > max_chunk || K != cfg.moe.num_experts_per_tok) return false;
    auto& bw = impl->blocks[(size_t)block_idx];
    if (bw.spec.ffn != NemoChonkFfnType::MoE) return false;
    if (!bw.has_exl3_experts() && bw.exp_w1 == nil) return false;

    std::lock_guard<std::mutex> lk(impl->expert_pool_eval_mu);
    const size_t lat_elems = (size_t)T * (size_t)cfg.moe.expert_latent_dim;
    const size_t route_elems = (size_t)T * (size_t)K;
    @autoreleasepool {
        std::memcpy(impl->d_h_lat.contents, h_lat_bf16, lat_elems * sizeof(uint16_t));
        std::memcpy(impl->d_moe_ids.contents, h_ids, route_elems * sizeof(int32_t));
        std::memcpy(impl->d_moe_wts.contents, h_wts, route_elems * sizeof(float));
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl->run_moe_routed(cb, enc, cfg, bw, impl->d_sc_norm, T, -1, true, true);
        [enc endEncoding];
        impl->commit_and_wait(cb);
        std::memcpy(h_out_bf16, impl->d_y_lat.contents, lat_elems * sizeof(uint16_t));
    }
    return true;
}

}
