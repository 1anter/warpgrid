#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "dflash2/config.hpp"
#include "models/muse_glimmer/metal/model.hpp"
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
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ink {

namespace {

inline float mg_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; };
struct Q4ElemParams { uint32_t n; };
struct Q4Df2ConcatParams { uint32_t T; uint32_t D; uint32_t stack_stride; uint32_t n_taps; };
struct Q4Df2RingKvParams { uint32_t T; uint32_t start_pos; uint32_t cap; uint32_t kv_dim; };
struct Df2RmsParams { uint32_t T; uint32_t D; float eps; };
struct Df2QkRopeParams { uint32_t start_pos; uint32_t T; uint32_t n_heads; uint32_t head_dim; float rope_theta; float eps; };
struct Df2ConvParams { uint32_t T; uint32_t D; uint32_t group_size; uint32_t half_idx; };
struct Df2DraftAttnParams {
    uint32_t anchor_pos; uint32_t B; uint32_t cap; uint32_t is_local;
    uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim;
};
struct Df2TopKSplitParams { uint32_t M; uint32_t V; uint32_t num_splits; };

struct MgEmbedParams {
    uint32_t T;
    uint32_t D;
    uint32_t vocab_size;
    float gscale;
    float eps;
};

struct MgRmsNormParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    uint32_t centered;
    uint32_t has_weight;
};

struct MgPostNormResParams {
    uint32_t rows;
    uint32_t D;
    float post_eps;
    float next_eps;
    uint32_t next_centered;
};

struct MgNvfp4GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    float gscale;
};

struct MgNvfp4QkvgParams {
    uint32_t M;
    uint32_t K;
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t Ng;
    float gsq;
    float gsk;
    float gsv;
    float gsg;
};

struct MgNvfp4GateUpParams {
    uint32_t M;
    uint32_t inter;
    uint32_t K;
    float gsg;
    float gsu;
};

struct MgSwigluParams {
    uint32_t n;
};

struct MgQkRopeParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_stride;
    float rope_theta;
    float eps;
    float qk_scale;
};

struct MgAttnParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint64_t slot_stride;
};

struct MgAttnSplitKParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint64_t slot_stride;
    uint32_t num_splits;
};

struct MgLmHeadParams {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    float gscale;
    float out_mult;
    float softcap;
};

struct MgArgmaxParams {
    uint32_t B;
    uint32_t V;
};

struct MetalNvfp4Weight {
    id<MTLBuffer> fp4 = nil;
    id<MTLBuffer> sc = nil;
    uint32_t N = 0;
    uint32_t K = 0;
    float gscale = 1.0f;
};

struct MetalLayerWeights {
    bool is_sliding = true;
    float rope_theta = 500000.0f;
    uint32_t kv_cap = 2048;
    uint64_t slot_stride = 0;

    id<MTLBuffer> input_layernorm = nil;
    id<MTLBuffer> post_attention_layernorm = nil;
    id<MTLBuffer> pre_feedforward_layernorm = nil;
    id<MTLBuffer> post_feedforward_layernorm = nil;

    MetalNvfp4Weight q_proj;
    MetalNvfp4Weight k_proj;
    MetalNvfp4Weight v_proj;
    MetalNvfp4Weight gate_proj;
    MetalNvfp4Weight o_proj;

    MetalNvfp4Weight mlp_gate_proj;
    MetalNvfp4Weight mlp_up_proj;
    MetalNvfp4Weight mlp_down_proj;

    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
};

struct MetalDf2Layer {
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_ln = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;
    id<MTLBuffer> attn_conv_base = nil;
    id<MTLBuffer> attn_conv_proj = nil;
    id<MTLBuffer> mlp_conv_base = nil;
    id<MTLBuffer> mlp_conv_proj = nil;
    MetalNvfp4Weight q_proj;
    MetalNvfp4Weight k_proj;
    MetalNvfp4Weight v_proj;
    MetalNvfp4Weight o_proj;
    MetalNvfp4Weight gate_proj;
    MetalNvfp4Weight up_proj;
    MetalNvfp4Weight down_proj;
};

}

struct MuseGlimmerModel::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    id<MTLComputePipelineState> p_embed = nil;
    id<MTLComputePipelineState> p_rms = nil;
    id<MTLComputePipelineState> p_post_res = nil;
    id<MTLComputePipelineState> p_post_pre = nil;
    id<MTLComputePipelineState> p_gemv1 = nil;
    id<MTLComputePipelineState> p_gemvm[9] = {};
    id<MTLComputePipelineState> p_qkvg1 = nil;
    id<MTLComputePipelineState> p_qkvgm[9] = {};
    id<MTLComputePipelineState> p_gu1 = nil;
    id<MTLComputePipelineState> p_gum[9] = {};
    id<MTLComputePipelineState> p_dequant_bf16 = nil;
    id<MTLComputePipelineState> p_bf16_gemm128 = nil;
    id<MTLComputePipelineState> p_gemm = nil;
    id<MTLComputePipelineState> p_gemm16 = nil;
    id<MTLComputePipelineState> p_gemm16_splitk = nil;
    id<MTLComputePipelineState> p_splitk4_reduce = nil;
    id<MTLComputePipelineState> p_qkvg16 = nil;
    id<MTLComputePipelineState> p_gate_up16 = nil;
    id<MTLComputePipelineState> p_gemm32 = nil;
    id<MTLComputePipelineState> p_copy_bf16 = nil;
    id<MTLComputePipelineState> p_swiglu = nil;
    id<MTLComputePipelineState> p_qk = nil;
    id<MTLComputePipelineState> p_qk_b = nil;
    id<MTLComputePipelineState> p_attn_d = nil;
    id<MTLComputePipelineState> p_attn_d_sk = nil;
    id<MTLComputePipelineState> p_attn_d_sk_red = nil;
    id<MTLComputePipelineState> p_attn_b = nil;
    id<MTLComputePipelineState> p_attn_p = nil;
    id<MTLComputePipelineState> p_lm1 = nil;
    id<MTLComputePipelineState> p_lmm[9] = {};
    id<MTLComputePipelineState> p_lm_mpp32 = nil;
    id<MTLComputePipelineState> p_argmax = nil;

    id<MTLComputePipelineState> p_bf16_gemv = nil;
    id<MTLComputePipelineState> p_bf16_gemm32 = nil;
    id<MTLComputePipelineState> p_bf16_add_inplace = nil;
    id<MTLComputePipelineState> p_df2_concat_taps = nil;
    id<MTLComputePipelineState> p_df2_store_ring_kv = nil;
    id<MTLComputePipelineState> p_df2_rmsnorm = nil;
    id<MTLComputePipelineState> p_df2_add_rmsnorm = nil;
    id<MTLComputePipelineState> p_df2_qk_rope = nil;
    id<MTLComputePipelineState> p_df2_conv = nil;
    id<MTLComputePipelineState> p_df2_attn = nil;
    id<MTLComputePipelineState> p_df2_topk16_split = nil;
    id<MTLComputePipelineState> p_df2_topk16_merge = nil;

    MetalNvfp4Weight embed_tokens;
    MetalNvfp4Weight lm_head;
    id<MTLBuffer> final_norm = nil;
    std::vector<MetalLayerWeights> layers;

    id<MTLBuffer> d_tokens = nil;
    id<MTLBuffer> d_out_ids = nil;
    id<MTLBuffer> d_w_deq = nil;
    size_t d_w_deq_cap = 0;
    id<MTLBuffer> d_splitk_buf = nil;
    size_t d_splitk_cap = 0;
    id<MTLBuffer> d_slots = nil;
    id<MTLBuffer> d_positions = nil;
    id<MTLBuffer> d_hidden = nil;
    id<MTLBuffer> d_norm = nil;
    id<MTLBuffer> d_q = nil;
    id<MTLBuffer> d_k = nil;
    id<MTLBuffer> d_v = nil;
    id<MTLBuffer> d_gate = nil;
    id<MTLBuffer> d_attn_out = nil;
    id<MTLBuffer> d_attn_sk_m = nil;
    id<MTLBuffer> d_attn_sk_l = nil;
    id<MTLBuffer> d_attn_sk_o = nil;
    static constexpr uint32_t kAttnMaxSplits = 16u;
    id<MTLBuffer> d_sub_out = nil;
    id<MTLBuffer> d_mlp_gate = nil;
    id<MTLBuffer> d_mlp_up = nil;
    id<MTLBuffer> d_mlp_act = nil;
    id<MTLBuffer> d_logits_f32 = nil;

    std::vector<std::vector<int32_t>> slot_ngram_hist;
    std::vector<NgramGateState> slot_ngram_gate;
    std::vector<size_t> slot_ngram_pre_verify_len;

    bool df2_loaded = false;
    int df2_num_layers = 5;
    int df2_hidden = 6656;
    int df2_heads = 32;
    int df2_kv_heads = 8;
    int df2_head_dim = 128;
    int df2_inter = 19968;
    int df2_block = 16;
    int df2_window = 2048;
    int df2_kv_cap = 2048;
    int df2_group_size = 16;
    int df2_sel_rank = 256;
    int32_t df2_mask_id = 201818;
    float df2_rope_theta = 500000.0f;
    float df2_eps = 1e-5f;
    int df2_aux_stride = 0;
    std::vector<int> df2_target_layer_ids = {1, 13, 25, 37, 49};
    std::vector<int> df2_precommitted_len;
    std::vector<float> df2_sel_pv;

    MetalNvfp4Weight df2_fc;
    id<MTLBuffer> df2_hidden_norm = nil;
    id<MTLBuffer> df2_final_norm = nil;
    id<MTLBuffer> df2_sel_hproj = nil;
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
    id<MTLBuffer> df2_proj_out = nil;
    id<MTLBuffer> df2_mlp_g = nil;
    id<MTLBuffer> df2_mlp_u = nil;
    id<MTLBuffer> df2_logits_f32 = nil;
    id<MTLBuffer> df2_h_sel = nil;
    id<MTLBuffer> df2_part_v = nil;
    id<MTLBuffer> df2_part_i = nil;
    id<MTLBuffer> df2_top_v = nil;
    id<MTLBuffer> df2_top_i = nil;

    struct StageProfile {
        double embed_ms = 0.0;
        double norm_ms = 0.0;
        double qkvg_ms = 0.0;
        double attn_ms = 0.0;
        double oproj_ms = 0.0;
        double mlp_gu_ms = 0.0;
        double mlp_dn_ms = 0.0;
        double lm_head_ms = 0.0;
        int steps = 0;
    } prof;

    std::string gpu_name;
    double vram_total_mib = 0.0;
    double model_load_s = 0.0;
    float logit_softcap = 20.0f;
    size_t kv_bytes_total = 0;
    size_t weight_bytes_total = 0;

    id<MTLComputePipelineState> make_pso(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            throw std::runtime_error(std::string("Metal PSO failed for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return pso;
    }

    id<MTLComputePipelineState> make_pso_optional(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) return nil;
        NSError* err = nil;
        return [dev newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> make_pso_u32(const char* name, uint32_t c0) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&c0 type:MTLDataTypeUInt atIndex:0];
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]
                                       constantValues:cv
                                                error:&err];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            throw std::runtime_error(std::string("Metal PSO failed for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return pso;
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(16, bytes)
                                           options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("Metal shared buffer allocation failed (" + std::to_string(bytes) + " B)");
        return b;
    }

    id<MTLBuffer> alloc_private(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(16, bytes)
                                           options:MTLResourceStorageModePrivate];
        if (!b) throw std::runtime_error("Metal private buffer allocation failed (" + std::to_string(bytes) + " B)");
        return b;
    }

    id<MTLBuffer> load_bf16(SafetensorsFile& st, const std::string& name) {
        const auto& info = st.info(name);
        if (info.dtype != "BF16") {
            throw std::runtime_error("Expected BF16 tensor for " + name + ", got " + info.dtype);
        }
        id<MTLBuffer> buf = alloc_shared(info.nbytes);
        st.read_into(name, buf.contents, info.nbytes);
        weight_bytes_total += info.nbytes;
        return buf;
    }

    MetalNvfp4Weight load_nvfp4(SafetensorsFile& st, const std::string& prefix, uint32_t N, uint32_t K) {
        const std::string w_name = prefix + ".weight";
        const std::string sc_name = prefix + ".weight_scale";
        const std::string gs_name = prefix + ".weight_scale_2";
        if (!st.has(w_name) || !st.has(sc_name) || !st.has(gs_name)) {
            throw std::runtime_error("Missing NVFP4 tensor components for " + prefix);
        }
        const auto& wi = st.info(w_name);
        const auto& sci = st.info(sc_name);
        const auto& gsi = st.info(gs_name);
        if (wi.dtype != "U8") {
            throw std::runtime_error("Expected U8 NVFP4 weight for " + w_name + ", got " + wi.dtype);
        }
        MetalNvfp4Weight w;
        w.N = N;
        w.K = K;
        w.fp4 = alloc_shared(wi.nbytes);
        st.read_into(w_name, w.fp4.contents, wi.nbytes);
        w.sc = alloc_shared(sci.nbytes);
        st.read_into(sc_name, w.sc.contents, sci.nbytes);

        if (gsi.dtype == "F32") {
            st.read_into(gs_name, &w.gscale, sizeof(float));
        } else if (gsi.dtype == "BF16") {
            uint16_t u16 = 0;
            st.read_into(gs_name, &u16, sizeof(uint16_t));
            uint32_t bits = (uint32_t)u16 << 16;
            std::memcpy(&w.gscale, &bits, sizeof(float));
        } else {
            throw std::runtime_error("Unsupported weight_scale_2 dtype " + gsi.dtype + " for " + gs_name);
        }
        weight_bytes_total += wi.nbytes + sci.nbytes;
        return w;
    }

    void encode_linear(id<MTLComputeCommandEncoder> enc, uint32_t M,
                       id<MTLBuffer> A, const MetalNvfp4Weight& W, id<MTLBuffer> C) {
        MgNvfp4GemvParams gp{M, W.N, W.K, W.gscale};
        if (M == 1u) {
            [enc setComputePipelineState:p_gemv1];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 4u) {
            [enc setComputePipelineState:p_gemvm[M]];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 15u) / 16u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 32u && p_gemm16 != nil) {
            if (W.K >= 16384u && W.N <= 8192u && p_gemm16_splitk != nil && p_splitk4_reduce != nil) {
                const size_t need = 4u * (size_t)M * (size_t)W.N * sizeof(float);
                if (need > d_splitk_cap) {
                    d_splitk_buf = alloc_private(need);
                    d_splitk_cap = need;
                }
                [enc setComputePipelineState:p_gemm16_splitk];
                [enc setBuffer:A offset:0 atIndex:0];
                [enc setBuffer:W.fp4 offset:0 atIndex:1];
                [enc setBuffer:W.sc offset:0 atIndex:2];
                [enc setBuffer:d_splitk_buf offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((W.N + 31u) / 32u, (M + 15u) / 16u, 4u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                MgSwigluParams rp{M * W.N};
                uint32_t n4 = (M * W.N + 3u) / 4u;
                [enc setComputePipelineState:p_splitk4_reduce];
                [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
                [enc setBuffer:C offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:p_gemm16];
                [enc setBuffer:A offset:0 atIndex:0];
                [enc setBuffer:W.fp4 offset:0 atIndex:1];
                [enc setBuffer:W.sc offset:0 atIndex:2];
                [enc setBuffer:C offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((W.N + 31u) / 32u, (M + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (M < 96u) {
            [enc setComputePipelineState:p_gemm32];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M >= 256u && p_dequant_bf16 != nil && p_bf16_gemm128 != nil) {
            const size_t need = (size_t)W.N * (size_t)W.K * 2u;
            if (need > d_w_deq_cap) {
                d_w_deq = alloc_private(need);
                d_w_deq_cap = need;
            }
            const uint32_t nblks = W.N * (W.K >> 4u);
            [enc setComputePipelineState:p_dequant_bf16];
            [enc setBuffer:W.fp4 offset:0 atIndex:0];
            [enc setBuffer:W.sc offset:0 atIndex:1];
            [enc setBuffer:d_w_deq offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((nblks + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_bf16_gemm128];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:d_w_deq offset:0 atIndex:1];
            [enc setBuffer:C offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_gemm];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_qkvg_buf(id<MTLComputeCommandEncoder> enc, uint32_t M,
                         id<MTLBuffer> x_buf,
                         const MetalNvfp4Weight& wq, id<MTLBuffer> yq,
                         const MetalNvfp4Weight& wk, id<MTLBuffer> yk,
                         const MetalNvfp4Weight& wv, id<MTLBuffer> yv,
                         const MetalNvfp4Weight* wg, id<MTLBuffer> yg) {
        const uint32_t D = wq.K;
        const uint32_t Nq = wq.N;
        const uint32_t Nk = wk.N;
        const uint32_t Nv = wv.N;
        const uint32_t Ng = wg ? wg->N : 0u;
        const uint32_t total_N = Nq + Nk + Nv + Ng;
        id<MTLBuffer> g_fp4 = wg ? wg->fp4 : wq.fp4;
        id<MTLBuffer> g_sc = wg ? wg->sc : wq.sc;
        id<MTLBuffer> g_y = wg ? yg : yq;
        const float gsg = wg ? wg->gscale : 1.0f;
        if (M <= 4u) {
            MgNvfp4QkvgParams qp{
                M, D, Nq, Nk, Nv, Ng,
                wq.gscale, wk.gscale, wv.gscale, gsg
            };
            [enc setComputePipelineState:(M == 1u ? p_qkvg1 : p_qkvgm[M])];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wq.fp4 offset:0 atIndex:1];
            [enc setBuffer:wq.sc offset:0 atIndex:2];
            [enc setBuffer:yq offset:0 atIndex:3];
            [enc setBuffer:wk.fp4 offset:0 atIndex:4];
            [enc setBuffer:wk.sc offset:0 atIndex:5];
            [enc setBuffer:yk offset:0 atIndex:6];
            [enc setBuffer:wv.fp4 offset:0 atIndex:7];
            [enc setBuffer:wv.sc offset:0 atIndex:8];
            [enc setBuffer:yv offset:0 atIndex:9];
            [enc setBuffer:g_fp4 offset:0 atIndex:10];
            [enc setBuffer:g_sc offset:0 atIndex:11];
            [enc setBuffer:g_y offset:0 atIndex:12];
            [enc setBytes:&qp length:sizeof(qp) atIndex:13];
            uint32_t tg_x = (M == 1u) ? ((total_N + 7u) / 8u) : ((total_N + 15u) / 16u);
            [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 32u && p_qkvg16 != nil) {
            MgNvfp4QkvgParams qp{
                M, D, Nq, Nk, Nv, Ng,
                wq.gscale, wk.gscale, wv.gscale, gsg
            };
            [enc setComputePipelineState:p_qkvg16];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wq.fp4 offset:0 atIndex:1];
            [enc setBuffer:wq.sc offset:0 atIndex:2];
            [enc setBuffer:wk.fp4 offset:0 atIndex:3];
            [enc setBuffer:wk.sc offset:0 atIndex:4];
            [enc setBuffer:wv.fp4 offset:0 atIndex:5];
            [enc setBuffer:wv.sc offset:0 atIndex:6];
            [enc setBuffer:g_fp4 offset:0 atIndex:7];
            [enc setBuffer:g_sc offset:0 atIndex:8];
            [enc setBuffer:yq offset:0 atIndex:9];
            [enc setBuffer:yk offset:0 atIndex:10];
            [enc setBuffer:yv offset:0 atIndex:11];
            [enc setBuffer:g_y offset:0 atIndex:12];
            [enc setBytes:&qp length:sizeof(qp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake((total_N + 31u) / 32u, (M + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_linear(enc, M, x_buf, wq, yq);
            encode_linear(enc, M, x_buf, wk, yk);
            encode_linear(enc, M, x_buf, wv, yv);
            if (wg) encode_linear(enc, M, x_buf, *wg, yg);
        }
    }

    void encode_qkvg(id<MTLComputeCommandEncoder> enc, uint32_t M,
                     const MetalLayerWeights& lw, uint32_t, uint32_t, uint32_t) {
        encode_qkvg_buf(enc, M, d_norm, lw.q_proj, d_q, lw.k_proj, d_k,
                        lw.v_proj, d_v, &lw.gate_proj, d_gate);
    }

    void encode_gate_up_buf(id<MTLComputeCommandEncoder> enc, uint32_t M,
                            id<MTLBuffer> x_buf,
                            const MetalNvfp4Weight& wg, const MetalNvfp4Weight& wu,
                            id<MTLBuffer> out_buf, id<MTLBuffer> tmp_g, id<MTLBuffer> tmp_u) {
        const uint32_t I = wg.N;
        const uint32_t D = wg.K;
        if (M <= 4u) {
            MgNvfp4GateUpParams gup{M, I, D, wg.gscale, wu.gscale};
            [enc setComputePipelineState:(M == 1u ? p_gu1 : p_gum[M])];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wg.fp4 offset:0 atIndex:1];
            [enc setBuffer:wg.sc offset:0 atIndex:2];
            [enc setBuffer:wu.fp4 offset:0 atIndex:3];
            [enc setBuffer:wu.sc offset:0 atIndex:4];
            [enc setBuffer:out_buf offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 32u && p_gate_up16 != nil) {
            MgNvfp4GateUpParams gup{M, I, D, wg.gscale, wu.gscale};
            [enc setComputePipelineState:p_gate_up16];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wg.fp4 offset:0 atIndex:1];
            [enc setBuffer:wg.sc offset:0 atIndex:2];
            [enc setBuffer:wu.fp4 offset:0 atIndex:3];
            [enc setBuffer:wu.sc offset:0 atIndex:4];
            [enc setBuffer:out_buf offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, (M + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_linear(enc, M, x_buf, wg, tmp_g);
            encode_linear(enc, M, x_buf, wu, tmp_u);
            MgSwigluParams sp{M * I};
            [enc setComputePipelineState:p_swiglu];
            [enc setBuffer:tmp_g offset:0 atIndex:0];
            [enc setBuffer:tmp_u offset:0 atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            uint32_t n4 = (M * I + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_gate_up(id<MTLComputeCommandEncoder> enc, uint32_t M,
                        const MetalLayerWeights& lw, uint32_t, uint32_t) {
        encode_gate_up_buf(enc, M, d_norm, lw.mlp_gate_proj, lw.mlp_up_proj,
                           d_mlp_act, d_mlp_gate, d_mlp_up);
    }

    void encode_bf16_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X,
                            id<MTLBuffer> W, id<MTLBuffer> Y, uint32_t M, uint32_t N, uint32_t K) {
        GemvParams gp{M, N, K, 0u};
        if (M >= 2u && p_bf16_gemm32 != nil) {
            [enc setComputePipelineState:p_bf16_gemm32];
            [enc setBuffer:X offset:0 atIndex:0];
            [enc setBuffer:W offset:0 atIndex:1];
            [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_bf16_gemv];
            [enc setBuffer:X offset:0 atIndex:0];
            [enc setBuffer:W offset:0 atIndex:1];
            [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBuffer:Y offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_lm_head_buf(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_buf, id<MTLBuffer> logits_buf,
                            uint32_t n_logits, const MuseGlimmerConfig& cfg,
                            float out_mult_override = -1.0f, float softcap_override = -1.0f) {
        const uint32_t V = (uint32_t)cfg.vocab_size;
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const float om = (out_mult_override >= 0.0f) ? out_mult_override : cfg.output_multiplier;
        const float sc = (softcap_override >= 0.0f) ? softcap_override : logit_softcap;
        if (n_logits >= 5u) {
            MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, om, sc};
            [enc setComputePipelineState:p_lm_mpp32];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
            [enc setBuffer:lm_head.sc offset:0 atIndex:2];
            [enc setBuffer:logits_buf offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((V + 63u) / 64u, (n_logits + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, om, sc};
        [enc setComputePipelineState:(n_logits == 1u ? p_lm1 : p_lmm[n_logits])];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
        [enc setBuffer:lm_head.sc offset:0 atIndex:2];
        [enc setBuffer:logits_buf offset:0 atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((V + 15u) / 16u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_lm_head(id<MTLComputeCommandEncoder> enc, uint32_t n_logits,
                        const MuseGlimmerConfig& cfg) {
        encode_lm_head_buf(enc, d_norm, d_logits_f32, n_logits, cfg);
    }

    void encode_argmax(id<MTLComputeCommandEncoder> enc, uint32_t B, uint32_t V) {
        MgArgmaxParams ap{B, V};
        [enc setComputePipelineState:p_argmax];
        [enc setBuffer:d_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:d_out_ids offset:0 atIndex:1];
        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_single_slot_attn(id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
                                 const MetalLayerWeights& lw, uint32_t T, uint32_t start_pos,
                                 uint32_t slot_id, uint32_t Hq, uint32_t Hkv, uint32_t HD) {
        const uint32_t sw = lw.is_sliding ? (uint32_t)cfg.sliding_window : 0u;
        MgAttnParams attnp{T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, lw.slot_stride};
        if (T >= 16u && HD == 128u) {
            [enc setComputePipelineState:p_attn_p];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:d_gate offset:0 atIndex:1];
            [enc setBuffer:lw.k_cache offset:0 atIndex:2];
            [enc setBuffer:lw.v_cache offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&attnp length:sizeof(attnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, (T + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        const uint32_t max_pos = start_pos + T - 1u;
        const uint32_t eff_k_len = (sw > 0u) ? std::min<uint32_t>(max_pos + 1u, sw) : (max_pos + 1u);
        if (eff_k_len >= 1024u && HD == 128u && p_attn_d_sk != nil && p_attn_d_sk_red != nil) {
            uint32_t n_splits = std::min<uint32_t>(kAttnMaxSplits, std::max<uint32_t>(2u, (eff_k_len + 511u) / 512u));
            MgAttnSplitKParams skp{T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, lw.slot_stride, n_splits};
            [enc setComputePipelineState:p_attn_d_sk];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:lw.k_cache offset:0 atIndex:1];
            [enc setBuffer:lw.v_cache offset:0 atIndex:2];
            [enc setBuffer:d_attn_sk_m offset:0 atIndex:3];
            [enc setBuffer:d_attn_sk_l offset:0 atIndex:4];
            [enc setBuffer:d_attn_sk_o offset:0 atIndex:5];
            [enc setBytes:&skp length:sizeof(skp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, T, n_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_attn_d_sk_red];
            [enc setBuffer:d_gate offset:0 atIndex:0];
            [enc setBuffer:d_attn_sk_m offset:0 atIndex:1];
            [enc setBuffer:d_attn_sk_l offset:0 atIndex:2];
            [enc setBuffer:d_attn_sk_o offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&skp length:sizeof(skp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        [enc setComputePipelineState:p_attn_d];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_gate offset:0 atIndex:1];
        [enc setBuffer:lw.k_cache offset:0 atIndex:2];
        [enc setBuffer:lw.v_cache offset:0 atIndex:3];
        [enc setBuffer:d_attn_out offset:0 atIndex:4];
        [enc setBytes:&attnp length:sizeof(attnp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void run_forward_single_slot(const MuseGlimmerConfig& cfg, uint32_t T, uint32_t start_pos,
                                 uint32_t slot_id, bool all_logits, bool do_argmax, bool do_prof,
                                 uint32_t aux_row_offset = 0u,
                                 int layer_begin = 0, int layer_end = -1,
                                 bool run_embed = true, bool run_lm_head = true) {
        const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1) : layer_end;
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t I = (uint32_t)cfg.intermediate_size;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t Qdim = Hq * HD;
        const uint32_t KVdim = Hkv * HD;
        const uint32_t V = (uint32_t)cfg.vocab_size;

        if (!do_prof) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                if (run_embed) {
                    MgEmbedParams ep{T, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
                    [enc setComputePipelineState:p_embed];
                    [enc setBuffer:d_tokens offset:0 atIndex:0];
                    [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
                    [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
                    [enc setBuffer:d_hidden offset:0 atIndex:3];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                MgRmsNormParams rp0{T, D, cfg.rms_norm_eps, 1u, 1u};
                [enc setComputePipelineState:p_rms];
                [enc setBuffer:d_hidden offset:0 atIndex:0];
                [enc setBuffer:layers[(size_t)layer_begin].input_layernorm offset:0 atIndex:1];
                [enc setBuffer:d_norm offset:0 atIndex:2];
                [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                for (int l = layer_begin; l <= eff_end; ++l) {
                    const auto& lw = layers[(size_t)l];
                    encode_qkvg(enc, T, lw, Qdim, KVdim, D);

                    MgQkRopeParams qkp{
                        T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.slot_stride,
                        lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
                    };
                    [enc setComputePipelineState:p_qk];
                    [enc setBuffer:d_q offset:0 atIndex:0];
                    [enc setBuffer:d_k offset:0 atIndex:1];
                    [enc setBuffer:d_v offset:0 atIndex:2];
                    [enc setBuffer:lw.k_cache offset:0 atIndex:3];
                    [enc setBuffer:lw.v_cache offset:0 atIndex:4];
                    [enc setBytes:&qkp length:sizeof(qkp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    encode_single_slot_attn(enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD);

                    encode_linear(enc, T, d_attn_out, lw.o_proj, d_sub_out);

                    MgPostNormResParams pnp1{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_attention_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:lw.pre_feedforward_layernorm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp1 length:sizeof(pnp1) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    encode_gate_up(enc, T, lw, I, D);
                    encode_linear(enc, T, d_mlp_act, lw.mlp_down_proj, d_sub_out);

                    if (l < eff_end) {
                        MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                        [enc setComputePipelineState:p_post_pre];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBuffer:layers[(size_t)(l + 1)].input_layernorm offset:0 atIndex:3];
                        [enc setBuffer:d_norm offset:0 atIndex:4];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    } else if (!run_lm_head) {
                        MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                        [enc setComputePipelineState:p_post_res];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (all_logits) {
                        MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                        [enc setComputePipelineState:p_post_pre];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBuffer:final_norm offset:0 atIndex:3];
                        [enc setBuffer:d_norm offset:0 atIndex:4];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    } else {
                        MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                        [enc setComputePipelineState:p_post_res];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        MgRmsNormParams rpf{1u, D, cfg.rms_norm_eps, 0u, 1u};
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:d_hidden offset:(size_t)(T - 1u) * (size_t)D * 2u atIndex:0];
                        [enc setBuffer:final_norm offset:0 atIndex:1];
                        [enc setBuffer:d_norm offset:0 atIndex:2];
                        [enc setBytes:&rpf length:sizeof(rpf) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    if (df2_loaded && b_aux_taps != nil) {
                        for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                            if (df2_target_layer_ids[ti] - 1 == l) {
                                MgSwigluParams cp{T * D};
                                uint32_t n4 = (T * D + 3u) / 4u;
                                size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_row_offset) * (size_t)D * 2u;
                                [enc setComputePipelineState:p_copy_bf16];
                                [enc setBuffer:d_hidden offset:0 atIndex:0];
                                [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                        }
                    }
                }

                if (run_lm_head) {
                    const uint32_t n_logits = all_logits ? T : 1u;
                    encode_lm_head(enc, n_logits, cfg);
                    if (do_argmax) {
                        encode_argmax(enc, n_logits, V);
                    }
                }

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error(std::string("Metal command buffer failed: ") +
                                             (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
                }
            }
            return;
        }

        auto run_timed = [&](double& acc, auto&& fn) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.GPUEndTime > cb.GPUStartTime) {
                    acc += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                }
            }
        };

        run_timed(prof.embed_ms, [&](id<MTLComputeCommandEncoder> enc) {
            MgEmbedParams ep{T, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
            [enc setComputePipelineState:p_embed];
            [enc setBuffer:d_tokens offset:0 atIndex:0];
            [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
            [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
            [enc setBuffer:d_hidden offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
            MgRmsNormParams rp0{T, D, cfg.rms_norm_eps, 1u, 1u};
            [enc setComputePipelineState:p_rms];
            [enc setBuffer:d_hidden offset:0 atIndex:0];
            [enc setBuffer:layers[0].input_layernorm offset:0 atIndex:1];
            [enc setBuffer:d_norm offset:0 atIndex:2];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[(size_t)l];
            run_timed(prof.qkvg_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_qkvg(enc, T, lw, Qdim, KVdim, D);
            });
            run_timed(prof.attn_ms, [&](id<MTLComputeCommandEncoder> enc) {
                MgQkRopeParams qkp{
                    T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.slot_stride,
                    lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
                };
                [enc setComputePipelineState:p_qk];
                [enc setBuffer:d_q offset:0 atIndex:0];
                [enc setBuffer:d_k offset:0 atIndex:1];
                [enc setBuffer:d_v offset:0 atIndex:2];
                [enc setBuffer:lw.k_cache offset:0 atIndex:3];
                [enc setBuffer:lw.v_cache offset:0 atIndex:4];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                encode_single_slot_attn(enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD);
            });
            run_timed(prof.oproj_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_linear(enc, T, d_attn_out, lw.o_proj, d_sub_out);
            });
            run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
                MgPostNormResParams pnp1{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                [enc setComputePipelineState:p_post_pre];
                [enc setBuffer:d_sub_out offset:0 atIndex:0];
                [enc setBuffer:lw.post_attention_layernorm offset:0 atIndex:1];
                [enc setBuffer:d_hidden offset:0 atIndex:2];
                [enc setBuffer:lw.pre_feedforward_layernorm offset:0 atIndex:3];
                [enc setBuffer:d_norm offset:0 atIndex:4];
                [enc setBytes:&pnp1 length:sizeof(pnp1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            });
            run_timed(prof.mlp_gu_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_gate_up(enc, T, lw, I, D);
            });
            run_timed(prof.mlp_dn_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_linear(enc, T, d_mlp_act, lw.mlp_down_proj, d_sub_out);
            });
            run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
                if (l + 1 < cfg.num_hidden_layers) {
                    MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:layers[(size_t)(l + 1)].input_layernorm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else if (all_logits) {
                    MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:final_norm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else {
                    MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_res];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    MgRmsNormParams rpf{1u, D, cfg.rms_norm_eps, 0u, 1u};
                    [enc setComputePipelineState:p_rms];
                    [enc setBuffer:d_hidden offset:(size_t)(T - 1u) * (size_t)D * 2u atIndex:0];
                    [enc setBuffer:final_norm offset:0 atIndex:1];
                    [enc setBuffer:d_norm offset:0 atIndex:2];
                    [enc setBytes:&rpf length:sizeof(rpf) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (df2_loaded && b_aux_taps != nil) {
                    for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                        if (df2_target_layer_ids[ti] - 1 == l) {
                            MgSwigluParams cp{T * D};
                            uint32_t n4 = (T * D + 3u) / 4u;
                            size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_row_offset) * (size_t)D * 2u;
                            [enc setComputePipelineState:p_copy_bf16];
                            [enc setBuffer:d_hidden offset:0 atIndex:0];
                            [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }
            });
        }

        const uint32_t n_logits = all_logits ? T : 1u;
        run_timed(prof.lm_head_ms, [&](id<MTLComputeCommandEncoder> enc) {
            encode_lm_head(enc, n_logits, cfg);
            if (do_argmax) encode_argmax(enc, n_logits, V);
        });
        ++prof.steps;
    }

    void run_forward_batch_decode(const MuseGlimmerConfig& cfg, uint32_t B, bool do_argmax,
                                  int layer_begin = 0, int layer_end = -1,
                                  bool run_embed = true, bool run_lm_head = true) {
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t I = (uint32_t)cfg.intermediate_size;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t Qdim = Hq * HD;
        const uint32_t KVdim = Hkv * HD;
        const uint32_t V = (uint32_t)cfg.vocab_size;
        const int eff_begin = std::max(0, layer_begin);
        const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1)
                                            : std::min(layer_end, cfg.num_hidden_layers - 1);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            if (run_embed) {
                MgEmbedParams ep{B, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
                [enc setComputePipelineState:p_embed];
                [enc setBuffer:d_tokens offset:0 atIndex:0];
                [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
                [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
                [enc setBuffer:d_hidden offset:0 atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (eff_begin <= eff_end) {
                MgRmsNormParams rp0{B, D, cfg.rms_norm_eps, 1u, 1u};
                [enc setComputePipelineState:p_rms];
                [enc setBuffer:d_hidden offset:0 atIndex:0];
                [enc setBuffer:layers[(size_t)eff_begin].input_layernorm offset:0 atIndex:1];
                [enc setBuffer:d_norm offset:0 atIndex:2];
                [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            for (int l = eff_begin; l <= eff_end; ++l) {
                const auto& lw = layers[(size_t)l];
                encode_qkvg(enc, B, lw, Qdim, KVdim, D);

                MgQkRopeParams qkp{
                    B, 0u, Hq, Hkv, HD, lw.kv_cap, 0u, lw.slot_stride,
                    lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
                };
                [enc setComputePipelineState:p_qk_b];
                [enc setBuffer:d_q offset:0 atIndex:0];
                [enc setBuffer:d_k offset:0 atIndex:1];
                [enc setBuffer:d_v offset:0 atIndex:2];
                [enc setBuffer:lw.k_cache offset:0 atIndex:3];
                [enc setBuffer:lw.v_cache offset:0 atIndex:4];
                [enc setBuffer:d_slots offset:0 atIndex:5];
                [enc setBuffer:d_positions offset:0 atIndex:6];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                MgAttnParams attnp{
                    B, 0u, Hq, Hkv, HD, lw.kv_cap,
                    lw.is_sliding ? (uint32_t)cfg.sliding_window : 0u,
                    0u, lw.slot_stride
                };
                [enc setComputePipelineState:p_attn_b];
                [enc setBuffer:d_q offset:0 atIndex:0];
                [enc setBuffer:d_gate offset:0 atIndex:1];
                [enc setBuffer:lw.k_cache offset:0 atIndex:2];
                [enc setBuffer:lw.v_cache offset:0 atIndex:3];
                [enc setBuffer:d_attn_out offset:0 atIndex:4];
                [enc setBuffer:d_slots offset:0 atIndex:5];
                [enc setBuffer:d_positions offset:0 atIndex:6];
                [enc setBytes:&attnp length:sizeof(attnp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                encode_linear(enc, B, d_attn_out, lw.o_proj, d_sub_out);

                MgPostNormResParams pnp1{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                [enc setComputePipelineState:p_post_pre];
                [enc setBuffer:d_sub_out offset:0 atIndex:0];
                [enc setBuffer:lw.post_attention_layernorm offset:0 atIndex:1];
                [enc setBuffer:d_hidden offset:0 atIndex:2];
                [enc setBuffer:lw.pre_feedforward_layernorm offset:0 atIndex:3];
                [enc setBuffer:d_norm offset:0 atIndex:4];
                [enc setBytes:&pnp1 length:sizeof(pnp1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                encode_gate_up(enc, B, lw, I, D);
                encode_linear(enc, B, d_mlp_act, lw.mlp_down_proj, d_sub_out);

                if (l < eff_end) {
                    MgPostNormResParams pnp2{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:layers[(size_t)(l + 1)].input_layernorm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else if (!run_lm_head) {
                    MgPostNormResParams pnp2{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_res];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    MgPostNormResParams pnp2{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:final_norm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }

                if (df2_loaded && b_aux_taps != nil) {
                    for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                        if (df2_target_layer_ids[ti] - 1 == l) {
                            MgSwigluParams cp{B * D};
                            uint32_t n4 = (B * D + 3u) / 4u;
                            size_t tap_off = ti * (size_t)df2_aux_stride * (size_t)D * 2u;
                            [enc setComputePipelineState:p_copy_bf16];
                            [enc setBuffer:d_hidden offset:0 atIndex:0];
                            [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }
            }

            if (run_lm_head) {
                encode_lm_head(enc, B, cfg);
                if (do_argmax) encode_argmax(enc, B, V);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(std::string("Metal batch decode failed: ") +
                                         (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
            }
        }
    }
};

MuseGlimmerModel::MuseGlimmerModel() : impl_(std::make_unique<Impl>()) {}
MuseGlimmerModel::~MuseGlimmerModel() = default;

void MuseGlimmerModel::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = MuseGlimmerConfig::load(model_dir + "/config.json");
    impl_->logit_softcap = cfg.final_logit_softcapping;
    cfg.final_logit_softcapping = 0.0f;
    max_seq_len = std::min(max_seq, cfg.max_position_embeddings);
    max_batch_tokens = std::max(1, max_chunk);
    max_slots = std::max(1, n_slots);
    num_snapshots = 0;
    num_kv_blocks = std::max(1, ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize) * max_slots);

    impl_->dev = MTLCreateSystemDefaultDevice();
    if (!impl_->dev) throw std::runtime_error("No Metal device available");
    impl_->queue = [impl_->dev newCommandQueue];
    impl_->gpu_name = impl_->dev.name.UTF8String;
    impl_->vram_total_mib = (double)[impl_->dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0);

    NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
    dispatch_data_t data = dispatch_data_create(
        kMetalLibBytes, kMetalLibLen, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    impl_->lib = [impl_->dev newLibraryWithData:data error:&err];
#else
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes
                                             length:kMetalSourceLen
                                           encoding:NSUTF8StringEncoding];
    impl_->lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
#endif
    if (!impl_->lib) {
        throw std::runtime_error(std::string("Metal library load failed: ") +
                                 (err ? err.localizedDescription.UTF8String : "unknown"));
    }

    impl_->p_embed = impl_->make_pso("mg_embed_norm_nvfp4");
    impl_->p_rms = impl_->make_pso("mg_rmsnorm");
    impl_->p_post_res = impl_->make_pso("mg_centered_rmsnorm_residual_add");
    impl_->p_post_pre = impl_->make_pso("mg_post_norm_res_pre_norm");
    impl_->p_gemv1 = impl_->make_pso("mg_nvfp4_gemv_t1");
    impl_->p_qkvg1 = impl_->make_pso("mg_nvfp4_gemv_qkvg_t1");
    impl_->p_gu1 = impl_->make_pso("mg_nvfp4_gate_up_swiglu_t1_2r");
    impl_->p_lm1 = impl_->make_pso("mg_nvfp4_lm_head_softcap_t1");
    for (uint32_t m = 2u; m <= 4u; ++m) {
        impl_->p_gemvm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_m4_h4", m);
        impl_->p_qkvgm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_qkvg_m4_h4", m);
        impl_->p_gum[m] = impl_->make_pso_u32("mg_nvfp4_gate_up_swiglu_m4_h4", m);
        impl_->p_lmm[m] = impl_->make_pso_u32("mg_nvfp4_lm_head_m4_h4", m);
    }
    for (uint32_t m = 5u; m <= 8u; ++m) {
        impl_->p_gemvm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_multi_m", m);
        impl_->p_qkvgm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_qkvg_multi_m", m);
        impl_->p_gum[m] = impl_->make_pso_u32("mg_nvfp4_gate_up_swiglu_multi_m", m);
        impl_->p_lmm[m] = impl_->make_pso_u32("mg_nvfp4_lm_head_softcap_multi_m", m);
    }
    impl_->p_dequant_bf16 = impl_->make_pso_optional("mg_dequant_nvfp4_bf16");
    impl_->p_bf16_gemm128 = impl_->make_pso_optional("mg_bf16_gemm_mpp128x64");
    impl_->p_gemm = impl_->make_pso("mg_nvfp4_gemm_mpp");
    impl_->p_gemm16 = impl_->make_pso_optional("mg_nvfp4_gemm_mpp16");
    impl_->p_gemm16_splitk = impl_->make_pso_optional("mg_nvfp4_gemm_mpp16_splitk");
    impl_->p_splitk4_reduce = impl_->make_pso_optional("mg_splitk4_reduce_bf16");
    impl_->p_qkvg16 = impl_->make_pso_optional("mg_nvfp4_qkvg_mpp16");
    impl_->p_gate_up16 = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_mpp16");
    impl_->p_gemm32 = impl_->make_pso("mg_nvfp4_gemm_mpp32");
    impl_->p_copy_bf16 = impl_->make_pso("mg_copy_bf16");
    impl_->p_swiglu = impl_->make_pso("mg_swiglu");
    impl_->p_qk = impl_->make_pso("mg_qk_norm_rope_kv_write");
    impl_->p_qk_b = impl_->make_pso("mg_qk_norm_rope_kv_write_batch");
    impl_->p_attn_d = impl_->make_pso("mg_attn_gated_decode");
    impl_->p_attn_d_sk = impl_->make_pso("mg_attn_gated_decode_splitk");
    impl_->p_attn_d_sk_red = impl_->make_pso("mg_attn_gated_splitk_reduce");
    impl_->p_attn_b = impl_->make_pso("mg_attn_gated_batch");
    impl_->p_attn_p = impl_->make_pso("mg_attn_gated_prefill");
    impl_->p_lm_mpp32 = impl_->make_pso("mg_nvfp4_lm_head_mpp32");
    impl_->p_argmax = impl_->make_pso("mg_argmax_f32");

    st.open(model_dir);
    const std::string lm_prefix = st.has("model.language_model.embed_tokens.weight")
                                      ? "model.language_model"
                                      : "model";

    const uint32_t D = (uint32_t)cfg.hidden_size;
    const uint32_t I = (uint32_t)cfg.intermediate_size;
    const uint32_t Qdim = (uint32_t)(cfg.num_attention_heads * cfg.head_dim);
    const uint32_t KVdim = (uint32_t)(cfg.num_key_value_heads * cfg.head_dim);

    if (tp_size > 1) {
        throw std::runtime_error("--tp-size > 1 is not supported on Metal");
    }
    pp_layer_start = 0;
    pp_layer_end = cfg.num_hidden_layers - 1;
    lm_prefix_ = lm_prefix;
    sliding_kv_cap_ = cfg.sliding_kv_cap_for(max_seq_len, max_batch_tokens);
    const int sliding_kv_cap = sliding_kv_cap_;
    inplace_max_trunc_ = cfg.inplace_max_truncate_for(max_seq_len, max_batch_tokens);
    {
        const uint64_t w_elems = 3ull * (uint64_t)Qdim * (uint64_t)D +
                                 2ull * (uint64_t)KVdim * (uint64_t)D +
                                 3ull * (uint64_t)I * (uint64_t)D;
        const uint64_t w_bytes = (w_elems * 9ull) / 16ull;
        const uint64_t avg_kv_cap = (uint64_t)(
            (uint64_t)cfg.num_sliding_layers() * (uint64_t)sliding_kv_cap +
            (uint64_t)cfg.num_full_layers() * (uint64_t)max_seq_len) /
            (uint64_t)std::max(1, cfg.num_hidden_layers);
        const uint64_t kv_per_layer = 4ull * (uint64_t)max_slots * avg_kv_cap * (uint64_t)KVdim;
        pp_bytes_per_layer_ = std::max<uint64_t>(1ull, w_bytes + kv_per_layer);
    }

    auto load_weights_for_range = [&](int ls, int le, uint64_t& mem_used, uint64_t& mem_total) -> bool {
        return load_pp_layer_range(ls, le, pp_cfg.role == PpRole::Tail, mem_used, mem_total);
    };

    if (pp_cfg.enabled()) {
        if (!dflash2_dir.empty() || spec_ngram || draft_k > 0) {
            throw std::runtime_error("PP mode does not yet support speculative decoding (--dflash2 / --spec-ngram / --draft-k)");
        }
        if (!pp_cfg.auto_layers) {
            if (pp_cfg.layer_start < 0 || pp_cfg.layer_end < pp_cfg.layer_start || pp_cfg.layer_end >= cfg.num_hidden_layers) {
                throw std::runtime_error("Invalid --pp-layers range for MuseGlimmer");
            }
            if (pp_cfg.role == PpRole::Head && pp_cfg.layer_start != 0) {
                throw std::runtime_error("PP head stage must start at layer 0");
            }
            if (pp_cfg.role == PpRole::Tail && pp_cfg.layer_end != cfg.num_hidden_layers - 1) {
                throw std::runtime_error("PP tail stage must end at last layer");
            }
        }
        const uint64_t tot_mem = (uint64_t)[impl_->dev recommendedMaxWorkingSetSize];
        const uint64_t cur_alloc = (uint64_t)[impl_->dev currentAllocatedSize];
        const uint64_t raw_free = (tot_mem > cur_alloc) ? (tot_mem - cur_alloc) : tot_mem;
        const size_t est_max_L = (size_t)std::max(max_slots, 16);
        const size_t est_max_T = (size_t)std::max(max_batch_tokens, std::max(max_slots, 16));
        const bool est_load_all = (pp_cfg.role == PpRole::Head && pp_cfg.local_fallback);
        const uint64_t embed_b = (pp_cfg.role == PpRole::Head)
            ? (((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) : 0ull;
        const uint64_t lm_b = (pp_cfg.role == PpRole::Tail || pp_cfg.role == PpRole::Worker || est_load_all)
            ? ((((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) + (uint64_t)D * 2ull) : 0ull;
        const uint64_t act_b = (uint64_t)est_max_T *
            (uint64_t)(3u * D + 3u * Qdim + 2u * KVdim + 3u * I) * 2ull;
        const uint64_t log_b = (uint64_t)est_max_L * (uint64_t)cfg.vocab_size * sizeof(float);
        const uint64_t fixed_reserve = embed_b + lm_b + act_b + log_b;
        pp_cfg.total_mem_bytes = tot_mem;
        pp_cfg.free_mem_bytes = (raw_free > fixed_reserve) ? (raw_free - fixed_reserve) : 0ull;
        pp_cfg.tp_size = 1u;
        pp_comm = std::make_unique<PpComm>(pp_cfg);
        PpHandshakeInfo hs{};
        hs.stage_rank = (pp_cfg.role == PpRole::Head) ? 0u : ((pp_cfg.role == PpRole::Worker) ? 1u : 2u);
        hs.world_size = (pp_cfg.role == PpRole::Worker) ? 3u : 2u;
        hs.model_digest_u64 = compute_pp_model_digest(
            "muse_glimmer", cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        hs.hidden_dim = (uint32_t)cfg.hidden_size;
        hs.num_streams = 1u;
        hs.layer_start = pp_cfg.auto_layers ? 0 : pp_cfg.layer_start;
        hs.layer_end = pp_cfg.auto_layers ? -1 : pp_cfg.layer_end;
        hs.num_hidden_layers = cfg.num_hidden_layers;
        hs.vocab_size = (uint32_t)cfg.vocab_size;
        hs.free_mem_bytes = pp_cfg.free_mem_bytes;
        hs.bw_gbps = pp_cfg.bw_gbps;
        hs.flags = pp_encode_handshake_flags(PpBackendId::Metal, pp_cfg.auto_layers, 1u, tot_mem);
        if (pp_cfg.role == PpRole::Head) {
            pp_comm->connect_downstream(hs);
        } else if (pp_cfg.role == PpRole::Worker) {
            (void)pp_comm->bind_listener();
            pp_comm->connect_downstream(hs);
            pp_comm->accept_upstream(hs);
        } else if (pp_cfg.role == PpRole::Tail) {
            (void)pp_comm->bind_listener();
            pp_comm->accept_upstream(hs);
        }
        if (pp_comm->has_standby_stage()) {
            const uint64_t bytes_per_layer = pp_bytes_per_layer_;
            PpAssignLayersHeader assigned{};
            bool ok = false;
            if (pp_cfg.role == PpRole::Head) {
                ok = pp_comm->negotiate_auto_layer_assignment(bytes_per_layer, assigned, load_weights_for_range);
            } else {
                ok = pp_comm->wait_and_apply_layer_assignment(assigned, load_weights_for_range);
            }
            if (!ok) {
                throw std::runtime_error("PP auto layer assignment failed");
            }
            pp_cfg.layer_start = assigned.layer_start;
            pp_cfg.layer_end = assigned.layer_end;
        } else {
            uint64_t mu = 0, mt = 0;
            if (!load_weights_for_range(pp_cfg.layer_start, pp_cfg.layer_end, mu, mt)) {
                throw std::runtime_error("Invalid --pp-layers range for MuseGlimmer");
            }
            if (mt > 0u) pp_comm->set_local_gpu_mem(mu, mt);
            if (!pp_comm->sync_ready_barrier()) {
                throw std::runtime_error("PP post-load readiness barrier failed");
            }
        }
        pp_slot_history.assign((size_t)max_slots, {});
        pp_slot_needs_replay.assign((size_t)max_slots, false);
    } else {
        uint64_t mu = 0, mt = 0;
        (void)load_weights_for_range(0, cfg.num_hidden_layers - 1, mu, mt);
    }

    const size_t max_T = (size_t)std::max(max_batch_tokens, std::max(max_slots, 16));
    const size_t max_L = (size_t)std::max(max_slots, 16);
    impl_->d_tokens = impl_->alloc_shared(max_T * sizeof(int32_t));
    impl_->d_out_ids = impl_->alloc_shared(max_L * sizeof(int32_t));
    impl_->d_slots = impl_->alloc_shared((size_t)max_slots * sizeof(int32_t));
    impl_->d_positions = impl_->alloc_shared((size_t)max_slots * sizeof(int32_t));

    impl_->d_hidden = pp_cfg.enabled()
                          ? impl_->alloc_shared(max_T * (size_t)D * 2u)
                          : impl_->alloc_private(max_T * (size_t)D * 2u);
    impl_->d_norm = impl_->alloc_private(max_T * (size_t)D * 2u);
    impl_->d_q = impl_->alloc_private(max_T * (size_t)Qdim * 2u);
    impl_->d_k = impl_->alloc_private(max_T * (size_t)KVdim * 2u);
    impl_->d_v = impl_->alloc_private(max_T * (size_t)KVdim * 2u);
    impl_->d_gate = impl_->alloc_private(max_T * (size_t)Qdim * 2u);
    impl_->d_attn_out = impl_->alloc_private(max_T * (size_t)Qdim * 2u);
    const size_t sk_slots = (size_t)16u * (size_t)cfg.num_attention_heads * (size_t)Impl::kAttnMaxSplits;
    impl_->d_attn_sk_m = impl_->alloc_private(sk_slots * sizeof(float));
    impl_->d_attn_sk_l = impl_->alloc_private(sk_slots * sizeof(float));
    impl_->d_attn_sk_o = impl_->alloc_private(sk_slots * (size_t)cfg.head_dim * sizeof(float));
    impl_->d_sub_out = impl_->alloc_private(max_T * (size_t)D * 2u);
    impl_->d_mlp_gate = impl_->alloc_private(max_T * (size_t)I * 2u);
    impl_->d_mlp_up = impl_->alloc_private(max_T * (size_t)I * 2u);
    impl_->d_mlp_act = impl_->alloc_private(max_T * (size_t)I * 2u);
    impl_->d_logits_f32 = impl_->alloc_shared(max_L * (size_t)cfg.vocab_size * sizeof(float));

    impl_->slot_ngram_hist.assign((size_t)max_slots, {});
    impl_->slot_ngram_gate.assign((size_t)max_slots, {});
    impl_->slot_ngram_pre_verify_len.assign((size_t)max_slots, 0);
    impl_->df2_precommitted_len.assign((size_t)max_slots, 0);

    if (!dflash2_dir.empty()) {
        std::ifstream cf(dflash2_dir + "/config.json");
        if (!cf) throw std::runtime_error("Cannot open DFlash2 config.json: " + dflash2_dir + "/config.json");
        std::stringstream ss;
        ss << cf.rdbuf();
        auto jc = json::parse(ss.str());
        impl_->df2_num_layers = jc["num_hidden_layers"].as_int(5);
        impl_->df2_hidden = jc["hidden_size"].as_int(cfg.hidden_size);
        impl_->df2_heads = jc["num_attention_heads"].as_int(32);
        impl_->df2_kv_heads = jc["num_key_value_heads"].as_int(8);
        impl_->df2_head_dim = jc["head_dim"].as_int(128);
        impl_->df2_inter = jc["intermediate_size"].as_int(cfg.intermediate_size);
        impl_->df2_eps = (float)jc["rms_norm_eps"].as_double(1e-5);
        impl_->df2_window = jc["sliding_window"].as_int(2048);
        impl_->df2_kv_cap = MuseGlimmerConfig::dflash2_kv_cap_for(impl_->df2_window);
        if (jc.contains("rope_parameters") && jc["rope_parameters"].is_object()) {
            impl_->df2_rope_theta = (float)jc["rope_parameters"]["rope_theta"].as_double(500000.0);
        } else if (jc.contains("rope_theta")) {
            impl_->df2_rope_theta = (float)jc["rope_theta"].as_double(500000.0);
        }
        if (jc.contains("dflash_config") && jc["dflash_config"].is_object()) {
            const auto& dc = jc["dflash_config"];
            impl_->df2_block = dc["block_size"].as_int(16);
            impl_->df2_mask_id = dc["mask_token_id"].as_int(201818);
            impl_->df2_group_size = dc["conv_group_size"].as_int(16);
            impl_->df2_sel_rank = dc["selector_rank"].as_int(256);
            if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
                impl_->df2_target_layer_ids.clear();
                for (const auto& x : dc["target_layer_ids"].arr) {
                    impl_->df2_target_layer_ids.push_back((int)x.as_int());
                }
            }
        }

        impl_->p_bf16_gemv = impl_->make_pso("bf16_gemv_kernel");
        impl_->p_bf16_gemm32 = impl_->make_pso("bf16_gemm_tiled32x64_kernel");
        impl_->p_bf16_add_inplace = impl_->make_pso("qwen4_bf16_add_inplace_kernel");
        impl_->p_df2_concat_taps = impl_->make_pso("qwen4_df2_concat_taps_kernel");
        impl_->p_df2_store_ring_kv = impl_->make_pso("qwen4_df2_store_ring_kv_kernel");
        impl_->p_df2_rmsnorm = impl_->make_pso("rmsnorm_kernel");
        impl_->p_df2_add_rmsnorm = impl_->make_pso("mg_df2_add_rmsnorm");
        impl_->p_df2_qk_rope = impl_->make_pso("qk_norm_rope_kernel");
        impl_->p_df2_conv = impl_->make_pso("dflash2_grouped_dyn_conv_kernel");
        impl_->p_df2_attn = impl_->make_pso("dflash2_block_attn_kernel");
        impl_->p_df2_topk16_split = impl_->make_pso("dflash2_topk16_split_kernel");
        impl_->p_df2_topk16_merge = impl_->make_pso("dflash2_topk16_merge_kernel");

        SafetensorsFile df2_st;
        df2_st.open(dflash2_dir);
        const uint32_t dD = (uint32_t)impl_->df2_hidden;
        const uint32_t dI = (uint32_t)impl_->df2_inter;
        const uint32_t dQ = (uint32_t)(impl_->df2_heads * impl_->df2_head_dim);
        const uint32_t dKV = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t n_taps = (uint32_t)impl_->df2_target_layer_ids.size();

        impl_->df2_fc = impl_->load_nvfp4(df2_st, "fc", dD, n_taps * dD);
        impl_->df2_hidden_norm = impl_->load_bf16(df2_st, "hidden_norm.weight");
        impl_->df2_final_norm = impl_->load_bf16(df2_st, "norm.weight");
        impl_->df2_sel_hproj = impl_->load_bf16(df2_st, "candidate_selector.hidden_projection.weight");
        impl_->df2_sel_pred_cb = impl_->load_bf16(df2_st, "candidate_selector.predecessor_codebook");
        impl_->df2_sel_succ_cb = impl_->load_bf16(df2_st, "candidate_selector.successor_codebook");

        impl_->df2_layers.resize((size_t)impl_->df2_num_layers);
        impl_->df2_k_cache.resize((size_t)impl_->df2_num_layers);
        impl_->df2_v_cache.resize((size_t)impl_->df2_num_layers);
        for (int l = 0; l < impl_->df2_num_layers; ++l) {
            auto& dl = impl_->df2_layers[(size_t)l];
            const std::string lp = "layers." + std::to_string(l);
            dl.input_ln = impl_->load_bf16(df2_st, lp + ".input_layernorm.weight");
            dl.post_ln = impl_->load_bf16(df2_st, lp + ".post_attention_layernorm.weight");
            dl.q_norm = impl_->load_bf16(df2_st, lp + ".self_attn.q_norm.weight");
            dl.k_norm = impl_->load_bf16(df2_st, lp + ".self_attn.k_norm.weight");
            dl.attn_conv_base = impl_->load_bf16(df2_st, lp + ".attention_conv.base_kernel");
            dl.attn_conv_proj = impl_->load_bf16(df2_st, lp + ".attention_conv.kernel_projection.weight");
            dl.mlp_conv_base = impl_->load_bf16(df2_st, lp + ".mlp_conv.base_kernel");
            dl.mlp_conv_proj = impl_->load_bf16(df2_st, lp + ".mlp_conv.kernel_projection.weight");
            dl.q_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.q_proj", dQ, dD);
            dl.k_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.k_proj", dKV, dD);
            dl.v_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.v_proj", dKV, dD);
            dl.o_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.o_proj", dD, dQ);
            dl.gate_proj = impl_->load_nvfp4(df2_st, lp + ".mlp.gate_proj", dI, dD);
            dl.up_proj = impl_->load_nvfp4(df2_st, lp + ".mlp.up_proj", dI, dD);
            dl.down_proj = impl_->load_nvfp4(df2_st, lp + ".mlp.down_proj", dD, dI);

            const size_t dkv_bytes = (size_t)max_slots * (size_t)impl_->df2_kv_cap * (size_t)dKV * 2u;
            impl_->df2_k_cache[(size_t)l] = impl_->alloc_private(dkv_bytes);
            impl_->df2_v_cache[(size_t)l] = impl_->alloc_private(dkv_bytes);
            impl_->kv_bytes_total += dkv_bytes * 2u;
        }

        const size_t aux_T = std::max(max_T, (size_t)max_slots * (size_t)std::max(impl_->df2_block, 16));
        impl_->df2_aux_stride = (int)aux_T;
        impl_->b_aux_taps = impl_->alloc_private((size_t)n_taps * aux_T * (size_t)dD * 2u);
        impl_->df2_ctx_cat = impl_->alloc_private(max_T * (size_t)n_taps * (size_t)dD * 2u);
        impl_->df2_ctx_fc = impl_->alloc_private(max_T * (size_t)dD * 2u);
        impl_->df2_ctx_norm = impl_->alloc_private(max_T * (size_t)dD * 2u);
        impl_->df2_ctx_k = impl_->alloc_private(max_T * (size_t)dKV * 2u);
        impl_->df2_ctx_v = impl_->alloc_private(max_T * (size_t)dKV * 2u);

        const size_t max_B = (size_t)std::max(impl_->df2_block, 16);
        const uint32_t dyn_dim = 4u * (dD / (uint32_t)impl_->df2_group_size);
        impl_->df2_tok_ids = impl_->alloc_shared(max_B * sizeof(int32_t));
        impl_->df2_res = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_x = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_xc = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_dyn = impl_->alloc_private(max_B * (size_t)dyn_dim * 2u);
        impl_->df2_q = impl_->alloc_private(max_B * (size_t)dQ * 2u);
        impl_->df2_k = impl_->alloc_private(max_B * (size_t)dKV * 2u);
        impl_->df2_v = impl_->alloc_private(max_B * (size_t)dKV * 2u);
        impl_->df2_attn_out = impl_->alloc_private(max_B * (size_t)dQ * 2u);
        impl_->df2_proj_out = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_mlp_g = impl_->alloc_private(max_B * (size_t)dI * 2u);
        impl_->df2_mlp_u = impl_->alloc_private(max_B * (size_t)dI * 2u);
        impl_->df2_logits_f32 = impl_->alloc_private(max_B * (size_t)cfg.vocab_size * sizeof(float));
        impl_->df2_h_sel = impl_->alloc_shared(max_B * (size_t)impl_->df2_sel_rank * 2u);
        impl_->df2_part_v = impl_->alloc_private(max_B * 32u * 16u * sizeof(float));
        impl_->df2_part_i = impl_->alloc_private(max_B * 32u * 16u * sizeof(int32_t));
        impl_->df2_top_v = impl_->alloc_shared(max_B * 16u * sizeof(float));
        impl_->df2_top_i = impl_->alloc_shared(max_B * 16u * sizeof(int32_t));

        impl_->df2_loaded = true;
        df2.loaded = true;
        df2.block_size = impl_->df2_block;
        df2.window = impl_->df2_window;
        df2.kv_cap = impl_->df2_kv_cap;
        if (draft_k <= 0) draft_k = std::max(1, impl_->df2_block - 1);
        fprintf(stderr,
                "[warpgrid] MuseGlimmer DFlash2 loaded: %d layers, block=%d, mask=%d, taps=%u, window=%d, draft_k=%d\n",
                impl_->df2_num_layers, impl_->df2_block, impl_->df2_mask_id, n_taps, impl_->df2_window, draft_k);
    }

    impl_->model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[warpgrid] MuseGlimmer Metal 4.0 loaded on %s: %d layers (%d sliding/%d full), D=%u, I=%u, "
            "weights=%.2f GiB, KV=%.2f GiB (%d slots, max_seq=%d), load=%.2fs\n",
            impl_->gpu_name.c_str(), cfg.num_hidden_layers, cfg.num_sliding_layers(), cfg.num_full_layers(),
            D, I, (double)impl_->weight_bytes_total / (1024.0 * 1024.0 * 1024.0),
            (double)impl_->kv_bytes_total / (1024.0 * 1024.0 * 1024.0),
            max_slots, max_seq_len, impl_->model_load_s);
}

size_t MuseGlimmerModel::kv_bytes_allocated() const {
    return impl_->kv_bytes_total;
}

void MuseGlimmerModel::fill_runtime_profile(RuntimeProfile& p) const {
    p.kv_format = "BF16";
    p.kv_compression_ratio = 1.0;
    p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)cfg.num_key_value_heads *
                           (double)cfg.head_dim * 2.0 * 2.0;
    p.kv_total_mib = (double)impl_->kv_bytes_total / (1024.0 * 1024.0);
    p.weight_format = "NVFP4";
    p.model_load_s = impl_->model_load_s;
    p.gpu_name = impl_->gpu_name;
    p.vram_total_mib = impl_->vram_total_mib;
    p.unified_memory = true;
    p.prefix_snapshots = num_snapshots;
}

void MuseGlimmerModel::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    impl_->slot_ngram_hist[(size_t)slot_id].clear();
    impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    if (slot_id < (int)pp_slot_history.size()) pp_slot_history[(size_t)slot_id].clear();
    if (slot_id < (int)pp_slot_needs_replay.size()) pp_slot_needs_replay[(size_t)slot_id] = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (const auto& lw : impl_->layers) {
            if (lw.k_cache == nil || lw.v_cache == nil) continue;
            const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
            const size_t off = (size_t)slot_id * slot_bytes;
            [bl fillBuffer:lw.k_cache range:NSMakeRange(off, slot_bytes) value:0];
            [bl fillBuffer:lw.v_cache range:NSMakeRange(off, slot_bytes) value:0];
        }
        if (impl_->df2_loaded) {
            const size_t dkv_bytes = (size_t)impl_->df2_kv_cap * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim) * 2u;
            const size_t doff = (size_t)slot_id * dkv_bytes;
            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                [bl fillBuffer:impl_->df2_k_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
                [bl fillBuffer:impl_->df2_v_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        if (!pp_comm->send_reset_slot(slot_id, ++pp_req_seq) && pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
            }
        }
    }
}

bool MuseGlimmerModel::load_pp_layer_range(
    int ls, int le, bool need_tail_head, uint64_t& mem_used, uint64_t& mem_total) {
    pp_layer_start = ls;
    pp_layer_end = le;
    if (pp_layer_start < 0 || pp_layer_end < pp_layer_start || pp_layer_end >= cfg.num_hidden_layers) {
        return false;
    }
    if (pp_cfg.enabled()) {
        if (pp_cfg.role == PpRole::Head && pp_layer_start != 0) return false;
        if (pp_cfg.role == PpRole::Tail && pp_layer_end != cfg.num_hidden_layers - 1) return false;
    }
    const uint32_t D = (uint32_t)cfg.hidden_size;
    const uint32_t I = (uint32_t)cfg.intermediate_size;
    const uint32_t Qdim = (uint32_t)(cfg.num_attention_heads * cfg.head_dim);
    const uint32_t KVdim = (uint32_t)(cfg.num_key_value_heads * cfg.head_dim);

    const bool load_all_local = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head && pp_cfg.local_fallback);
    const bool need_embed = (!pp_cfg.enabled()) || (pp_cfg.role == PpRole::Head);
    const bool need_lm_head = (!pp_cfg.enabled()) || (pp_cfg.role == PpRole::Tail) || load_all_local || need_tail_head;
    const int load_start = (!pp_cfg.enabled() || load_all_local) ? 0 : pp_layer_start;
    const int load_end = (!pp_cfg.enabled() || load_all_local) ? (cfg.num_hidden_layers - 1) : pp_layer_end;

    if (need_embed && impl_->embed_tokens.fp4 == nil) {
        impl_->embed_tokens = impl_->load_nvfp4(st, lm_prefix_ + ".embed_tokens", (uint32_t)cfg.vocab_size, D);
    }
    if (need_lm_head && impl_->lm_head.fp4 == nil) {
        impl_->lm_head = impl_->load_nvfp4(st, "lm_head", (uint32_t)cfg.vocab_size, D);
        impl_->final_norm = impl_->load_bf16(st, lm_prefix_ + ".norm.weight");
    }

    if ((int)impl_->layers.size() < cfg.num_hidden_layers) {
        impl_->layers.resize((size_t)cfg.num_hidden_layers);
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (l >= load_start && l <= load_end) continue;
        auto& lw = impl_->layers[(size_t)l];
        if (lw.k_cache != nil || lw.v_cache != nil) {
            const size_t kv_bytes = (size_t)max_slots * (size_t)lw.slot_stride * 2u;
            if (impl_->kv_bytes_total >= kv_bytes * 2u) {
                impl_->kv_bytes_total -= kv_bytes * 2u;
            } else {
                impl_->kv_bytes_total = 0;
            }
            lw.k_cache = nil;
            lw.v_cache = nil;
        }
        lw.input_layernorm = nil;
        lw.post_attention_layernorm = nil;
        lw.pre_feedforward_layernorm = nil;
        lw.post_feedforward_layernorm = nil;
        lw.q_proj = {};
        lw.k_proj = {};
        lw.v_proj = {};
        lw.gate_proj = {};
        lw.o_proj = {};
        lw.mlp_gate_proj = {};
        lw.mlp_up_proj = {};
        lw.mlp_down_proj = {};
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = impl_->layers[(size_t)l];
        lw.is_sliding = cfg.is_sliding(l);
        lw.rope_theta = cfg.rope_theta_for_layer(l);
        lw.kv_cap = lw.is_sliding ? (uint32_t)sliding_kv_cap_ : (uint32_t)max_seq_len;
        lw.slot_stride = (uint64_t)lw.kv_cap * (uint64_t)KVdim;
        if (l < load_start || l > load_end) continue;
        if (lw.input_layernorm != nil) continue;

        const std::string lp = lm_prefix_ + ".layers." + std::to_string(l);
        lw.input_layernorm = impl_->load_bf16(st, lp + ".input_layernorm.weight");
        lw.post_attention_layernorm = impl_->load_bf16(st, lp + ".post_attention_layernorm.weight");
        lw.pre_feedforward_layernorm = impl_->load_bf16(st, lp + ".pre_feedforward_layernorm.weight");
        lw.post_feedforward_layernorm = impl_->load_bf16(st, lp + ".post_feedforward_layernorm.weight");

        lw.q_proj = impl_->load_nvfp4(st, lp + ".self_attn.q_proj", Qdim, D);
        lw.k_proj = impl_->load_nvfp4(st, lp + ".self_attn.k_proj", KVdim, D);
        lw.v_proj = impl_->load_nvfp4(st, lp + ".self_attn.v_proj", KVdim, D);
        lw.gate_proj = impl_->load_nvfp4(st, lp + ".self_attn.gate_proj", Qdim, D);
        lw.o_proj = impl_->load_nvfp4(st, lp + ".self_attn.o_proj", D, Qdim);

        lw.mlp_gate_proj = impl_->load_nvfp4(st, lp + ".mlp.gate_proj", I, D);
        lw.mlp_up_proj = impl_->load_nvfp4(st, lp + ".mlp.up_proj", I, D);
        lw.mlp_down_proj = impl_->load_nvfp4(st, lp + ".mlp.down_proj", D, I);

        const size_t kv_bytes = (size_t)max_slots * (size_t)lw.slot_stride * 2u;
        lw.k_cache = impl_->alloc_private(kv_bytes);
        lw.v_cache = impl_->alloc_private(kv_bytes);
        impl_->kv_bytes_total += kv_bytes * 2u;
    }
    mem_used = (uint64_t)[impl_->dev currentAllocatedSize];
    mem_total = (uint64_t)[impl_->dev recommendedMaxWorkingSetSize];
    return true;
}

void MuseGlimmerModel::reset_cache_kv_only(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (const auto& lw : impl_->layers) {
            if (lw.k_cache == nil || lw.v_cache == nil) continue;
            const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
            const size_t off = (size_t)slot_id * slot_bytes;
            [bl fillBuffer:lw.k_cache range:NSMakeRange(off, slot_bytes) value:0];
            [bl fillBuffer:lw.v_cache range:NSMakeRange(off, slot_bytes) value:0];
        }
        if (impl_->df2_loaded) {
            const size_t dkv_bytes = (size_t)impl_->df2_kv_cap * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim) * 2u;
            const size_t doff = (size_t)slot_id * dkv_bytes;
            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                [bl fillBuffer:impl_->df2_k_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
                [bl fillBuffer:impl_->df2_v_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void MuseGlimmerModel::pp_record_slot_tokens(int slot_id, int start_pos, const int32_t* toks, int n) {
    if (!toks || n <= 0 || slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return;
    const bool track = pp_cfg.local_fallback || (pp_comm && pp_comm->max_world_size() > 2u);
    if (!track) return;
    auto& hist = pp_slot_history[(size_t)slot_id];
    if (start_pos == 0) hist.clear();
    if ((int)hist.size() > start_pos) hist.resize((size_t)start_pos);
    const int avail = std::max(0, max_seq_len - (int)hist.size());
    const int take = std::min(n, avail);
    if (take > 0) hist.insert(hist.end(), toks, toks + take);
}

bool MuseGlimmerModel::try_pp_rebalance_on_head(uint32_t dead_stage_rank, bool truncate_beyond_dead) {
    if (!pp_comm || pp_cfg.role != PpRole::Head) return false;
    int new_ls = 0, new_le = -1;
    if (!pp_comm->rebalance_surviving_stages(
            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_stage_rank,
            new_ls, new_le, truncate_beyond_dead)) {
        return false;
    }
    pp_cfg.layer_start = new_ls;
    pp_cfg.layer_end = new_le;
    uint64_t mu = 0, mt = 0;
    if (!load_pp_layer_range(new_ls, new_le, pp_comm->is_failed_over(), mu, mt)) {
        return false;
    }
    if (mt > 0u) pp_comm->set_local_gpu_mem(mu, mt);
    for (int s = 0; s < max_slots; ++s) {
        reset_cache_kv_only(s);
        if (s < (int)pp_slot_history.size() && !pp_slot_history[(size_t)s].empty()) {
            pp_slot_needs_replay[(size_t)s] = true;
        }
    }
    fprintf(stderr, "[warpgrid-pp] MuseGlimmer Metal head rebalanced to layers %d-%d after stage %u failure\n",
            pp_layer_start, pp_layer_end, dead_stage_rank);
    return true;
}

bool MuseGlimmerModel::pp_fallback_head_after_replay_failure(int active_slot_id) {
    int new_ls = 0, new_le = cfg.num_hidden_layers - 1;
    if (!pp_comm || !pp_comm->try_local_fallback_after_replay_failure(cfg.num_hidden_layers, new_ls, new_le)) {
        return false;
    }
    pp_layer_start = new_ls;
    pp_layer_end = new_le;
    pp_cfg.layer_start = new_ls;
    pp_cfg.layer_end = new_le;
    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
        if (s != active_slot_id && !pp_slot_history[(size_t)s].empty()) {
            pp_slot_needs_replay[(size_t)s] = true;
        }
    }
    fprintf(stderr, "[warpgrid-pp] downstream peer failed during post-rebalance replay; switching head to local fallback\n");
    return true;
}

void MuseGlimmerModel::pp_replay_slot_if_needed(int slot_id, int target_pos) {
    if (!pp_comm || pp_cfg.role != PpRole::Head) return;
    if (slot_id < 0 || slot_id >= (int)pp_slot_needs_replay.size() || !pp_slot_needs_replay[(size_t)slot_id]) return;
    pp_slot_needs_replay[(size_t)slot_id] = false;
    if (target_pos <= 0 || pp_slot_history[(size_t)slot_id].empty()) return;
    std::vector<int32_t> saved = pp_slot_history[(size_t)slot_id];
    if ((int)saved.size() > target_pos) saved.resize((size_t)target_pos);
    auto replay_local_kv = [&]() {
        reset_cache_kv_only(slot_id);
        int lpos = 0;
        while (lpos < (int)saved.size()) {
            const int ln = std::min(max_batch_tokens, (int)saved.size() - lpos);
            std::memcpy(impl_->d_tokens.contents, saved.data() + lpos, (size_t)ln * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ln, (uint32_t)lpos, (uint32_t)slot_id,
                                           false, false, false);
            lpos += ln;
        }
    };
    if (pp_comm->is_failed_over()) {
        replay_local_kv();
        return;
    }
    reset_cache_kv_only(slot_id);
    (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                       false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        PpTokenReturnMsg tr{};
        if (!pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, act_ptr) ||
            !pp_comm->recv_token_return(tr)) {
            if (pp_fallback_head_after_replay_failure(slot_id)) {
                replay_local_kv();
                return;
            }
            throw std::runtime_error("PP slot KV replay failed after rebalance");
        }
        rpos += rn;
    }
}

int32_t MuseGlimmerModel::pp_replay_slot_pipeline_greedy(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return 0;
    pp_slot_needs_replay[(size_t)slot_id] = false;
    const auto& saved = pp_slot_history[(size_t)slot_id];
    auto replay_local_greedy = [&]() -> int32_t {
        reset_cache_kv_only(slot_id);
        int lpos = 0;
        while (lpos < (int)saved.size()) {
            const int ln = std::min(max_batch_tokens, (int)saved.size() - lpos);
            const bool llast = (lpos + ln >= (int)saved.size());
            std::memcpy(impl_->d_tokens.contents, saved.data() + lpos, (size_t)ln * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ln, (uint32_t)lpos, (uint32_t)slot_id,
                                           false, llast, false);
            lpos += ln;
        }
        return saved.empty() ? 0 : reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
    };
    if (!pp_comm || pp_comm->is_failed_over()) {
        return replay_local_greedy();
    }
    reset_cache_kv_only(slot_id);
    (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    int32_t tok = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                       false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        PpTokenReturnMsg tr{};
        if (!pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, act_ptr) ||
            !pp_comm->recv_token_return(tr)) {
            if (pp_fallback_head_after_replay_failure(slot_id)) {
                return replay_local_greedy();
            }
            throw std::runtime_error("PP slot greedy replay failed after rebalance");
        }
        tok = tr.token_id;
        rpos += rn;
    }
    return tok;
}

void MuseGlimmerModel::pp_replay_slot_pipeline_logits(int slot_id, std::vector<float>& h_logits) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return;
    pp_slot_needs_replay[(size_t)slot_id] = false;
    const auto& saved = pp_slot_history[(size_t)slot_id];
    auto replay_local_logits = [&]() {
        reset_cache_kv_only(slot_id);
        int lpos = 0;
        while (lpos < (int)saved.size()) {
            const int ln = std::min(max_batch_tokens, (int)saved.size() - lpos);
            std::memcpy(impl_->d_tokens.contents, saved.data() + lpos, (size_t)ln * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ln, (uint32_t)lpos, (uint32_t)slot_id,
                                           false, false, false);
            lpos += ln;
        }
        h_logits.resize((size_t)cfg.vocab_size);
        std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
    };
    if (!pp_comm || pp_comm->is_failed_over()) {
        replay_local_logits();
        return;
    }
    reset_cache_kv_only(slot_id);
    (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        const bool is_last = (rpos + rn >= (int)saved.size());
        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                       false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
        bool ok = pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, act_ptr);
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
            if (pp_fallback_head_after_replay_failure(slot_id)) {
                replay_local_logits();
                return;
            }
            throw std::runtime_error("PP slot logits replay failed after rebalance");
        }
        rpos += rn;
    }
}

int32_t MuseGlimmerModel::pp_replay_slot_pipeline_sampled(int slot_id, const PpSamplingParams& sp) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return 0;
    pp_slot_needs_replay[(size_t)slot_id] = false;
    const auto& saved = pp_slot_history[(size_t)slot_id];
    auto replay_local_sampled = [&]() -> int32_t {
        reset_cache_kv_only(slot_id);
        int lpos = 0;
        while (lpos < (int)saved.size()) {
            const int ln = std::min(max_batch_tokens, (int)saved.size() - lpos);
            std::memcpy(impl_->d_tokens.contents, saved.data() + lpos, (size_t)ln * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ln, (uint32_t)lpos, (uint32_t)slot_id,
                                           false, false, false);
            lpos += ln;
        }
        if (saved.empty()) return 0;
        const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
        return pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
    };
    if (!pp_comm || pp_comm->is_failed_over()) {
        return replay_local_sampled();
    }
    reset_cache_kv_only(slot_id);
    (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    int32_t tok = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        const bool is_last = (rpos + rn >= (int)saved.size());
        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                       false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
        PpTokenReturnMsg tr{};
        if (!pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, act_ptr, is_last ? &sp : nullptr) ||
            !pp_comm->recv_token_return(tr)) {
            if (pp_fallback_head_after_replay_failure(slot_id)) {
                return replay_local_sampled();
            }
            throw std::runtime_error("PP slot sampled replay failed after rebalance");
        }
        tok = tr.token_id;
        rpos += rn;
    }
    return tok;
}

int32_t MuseGlimmerModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    pp_replay_slot_if_needed(slot_id, start_pos);
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        int pos = start_pos;
        int offset = 0;
        int32_t tok = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                           false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
            const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
            PpTokenReturnMsg tr{};
            if (!pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, 0u, act_ptr) ||
                !pp_comm->recv_token_return(tr)) {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
                    if (!pp_comm->is_failed_over()) {
                        tok = pp_replay_slot_pipeline_greedy(slot_id);
                        pos += n;
                        offset += n;
                        if (pp_comm->is_failed_over()) {
                            while (offset < T) {
                                const int rn = std::min(max_batch_tokens, T - offset);
                                const bool rlast = (offset + rn >= T);
                                std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                                impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                               false, rlast, false);
                                pos += rn;
                                offset += rn;
                                if (rlast) {
                                    tok = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
                                }
                            }
                            return tok;
                        }
                        continue;
                    }
                    pp_slot_needs_replay[(size_t)slot_id] = false;
                    const auto& saved = pp_slot_history[(size_t)slot_id];
                    int rpos = 0;
                    while (rpos < (int)saved.size()) {
                        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                        const bool rlast = (rpos + rn >= (int)saved.size()) && (offset + n >= T);
                        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                       false, rlast, false);
                        rpos += rn;
                    }
                    pos += n;
                    offset += n;
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        const bool rlast = (offset + rn >= T);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, rlast, false);
                        pos += rn;
                        offset += rn;
                    }
                    return reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
                }
                if (pp_cfg.local_fallback) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    pp_comm->mark_failed_over();
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
                    }
                    if (pos == 0 && pp_layer_end + 1 < cfg.num_hidden_layers) {
                        const bool is_last = (offset + n >= T);
                        impl_->run_forward_single_slot(cfg, (uint32_t)n, 0u, (uint32_t)slot_id,
                                                       false, is_last, false, 0u,
                                                       pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                        pos += n;
                        offset += n;
                    } else {
                        std::vector<int32_t> saved = pp_slot_history[(size_t)slot_id];
                        reset_cache(slot_id);
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            const bool rlast = (rpos + rn >= (int)saved.size()) && (offset + n >= T);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                           false, rlast, false);
                            rpos += rn;
                        }
                        pos += n;
                        offset += n;
                    }
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        const bool rlast = (offset + rn >= T);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, rlast, false);
                        pos += rn;
                        offset += rn;
                    }
                    return reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
                }
                throw std::runtime_error("PP downstream activation handoff failed");
            }
            tok = tr.token_id;
            pos += n;
            offset += n;
        }
        return tok;
    }
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            impl_->slot_ngram_hist[(size_t)slot_id].clear();
            impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
        }
        auto& hist = impl_->slot_ngram_hist[(size_t)slot_id];
        hist.insert(hist.end(), h_tokens, h_tokens + T);
    }
    if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
        impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    }
    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        const bool is_last = (offset + n >= T);
        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                       false, is_last, profile_stages);
        if (impl_->df2_loaded && !is_last && slot_id >= 0 && slot_id < max_slots) {
            commit_dspark_context(n, pos, slot_id, 0);
            impl_->df2_precommitted_len[(size_t)slot_id] += n;
        }
        pos += n;
        offset += n;
    }
    return reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
}

void MuseGlimmerModel::forward_logits(
    const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) return;
    pp_replay_slot_if_needed(slot_id, start_pos);
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        int pos = start_pos;
        int offset = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                           false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
            const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
            const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
            bool ok = pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, act_ptr);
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
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
                    if (!pp_comm->is_failed_over()) {
                        if (is_last) {
                            pp_replay_slot_pipeline_logits(slot_id, h_logits);
                            return;
                        }
                        (void)pp_replay_slot_pipeline_greedy(slot_id);
                        pos += n;
                        offset += n;
                        if (pp_comm->is_failed_over()) {
                            while (offset < T) {
                                const int rn = std::min(max_batch_tokens, T - offset);
                                std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                                impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                               false, false, false);
                                pos += rn;
                                offset += rn;
                            }
                            h_logits.resize((size_t)cfg.vocab_size);
                            std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
                            return;
                        }
                        continue;
                    }
                    pp_slot_needs_replay[(size_t)slot_id] = false;
                    const auto& saved = pp_slot_history[(size_t)slot_id];
                    int rpos = 0;
                    while (rpos < (int)saved.size()) {
                        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                       false, false, false);
                        rpos += rn;
                    }
                    pos += n;
                    offset += n;
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    h_logits.resize((size_t)cfg.vocab_size);
                    std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
                    return;
                }
                if (pp_cfg.local_fallback) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    pp_comm->mark_failed_over();
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
                    }
                    if (pos == 0 && pp_layer_end + 1 < cfg.num_hidden_layers) {
                        impl_->run_forward_single_slot(cfg, (uint32_t)n, 0u, (uint32_t)slot_id,
                                                       false, false, false, 0u,
                                                       pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                        pos += n;
                        offset += n;
                    } else {
                        std::vector<int32_t> saved = pp_slot_history[(size_t)slot_id];
                        reset_cache(slot_id);
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                           false, false, false);
                            rpos += rn;
                        }
                        pos += n;
                        offset += n;
                    }
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    h_logits.resize((size_t)cfg.vocab_size);
                    std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
                    return;
                }
                throw std::runtime_error("PP downstream logits handoff failed");
            }
            pos += n;
            offset += n;
        }
        return;
    }
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            impl_->slot_ngram_hist[(size_t)slot_id].clear();
            impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
        }
        auto& hist = impl_->slot_ngram_hist[(size_t)slot_id];
        hist.insert(hist.end(), h_tokens, h_tokens + T);
    }
    if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
        impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    }
    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        const bool is_last = (offset + n >= T);
        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                       false, false, profile_stages);
        if (impl_->df2_loaded && !is_last && slot_id >= 0 && slot_id < max_slots) {
            commit_dspark_context(n, pos, slot_id, 0);
            impl_->df2_precommitted_len[(size_t)slot_id] += n;
        }
        pos += n;
        offset += n;
    }
    h_logits.resize((size_t)cfg.vocab_size);
    std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
}

int32_t MuseGlimmerModel::forward_and_sample(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, int top_k, float min_p,
    std::mt19937& rng, int slot_id) {
    PpSamplingParams sp{};
    sp.temp = temp;
    sp.top_p = top_p;
    sp.min_p = min_p;
    sp.top_k = top_k;
    sp.seed = draw_pp_step_seed(rng);
    return forward_and_sample_with_params(h_tokens, T, start_pos, sp, slot_id);
}

int32_t MuseGlimmerModel::forward_and_sample_with_params(
    const int32_t* h_tokens, int T, int start_pos,
    const PpSamplingParams& sp, int slot_id) {
    if (T <= 0) return 0;
    pp_replay_slot_if_needed(slot_id, start_pos);
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        int pos = start_pos;
        int offset = 0;
        int32_t tok = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                           false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
            const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
            const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
            PpTokenReturnMsg tr{};
            bool ok = pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, act_ptr, is_last ? &sp : nullptr) &&
                      pp_comm->recv_token_return(tr);
            if (!ok) {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
                    if (!pp_comm->is_failed_over()) {
                        if (is_last) {
                            return pp_replay_slot_pipeline_sampled(slot_id, sp);
                        }
                        (void)pp_replay_slot_pipeline_greedy(slot_id);
                        pos += n;
                        offset += n;
                        if (pp_comm->is_failed_over()) {
                            while (offset < T) {
                                const int rn = std::min(max_batch_tokens, T - offset);
                                std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                                impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                               false, false, false);
                                pos += rn;
                                offset += rn;
                            }
                            const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                            return pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
                        }
                        continue;
                    }
                    pp_slot_needs_replay[(size_t)slot_id] = false;
                    const auto& saved = pp_slot_history[(size_t)slot_id];
                    int rpos = 0;
                    while (rpos < (int)saved.size()) {
                        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                       false, false, false);
                        rpos += rn;
                    }
                    pos += n;
                    offset += n;
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    return pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
                }
                if (pp_cfg.local_fallback) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    pp_comm->mark_failed_over();
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
                    }
                    if (pos == 0 && pp_layer_end + 1 < cfg.num_hidden_layers) {
                        impl_->run_forward_single_slot(cfg, (uint32_t)n, 0u, (uint32_t)slot_id,
                                                       false, false, false, 0u,
                                                       pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                        pos += n;
                        offset += n;
                    } else {
                        std::vector<int32_t> saved = pp_slot_history[(size_t)slot_id];
                        reset_cache(slot_id);
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                           false, false, false);
                            rpos += rn;
                        }
                        pos += n;
                        offset += n;
                    }
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    return pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
                }
                throw std::runtime_error("PP downstream tail-sample handoff failed");
            }
            tok = tr.token_id;
            pos += n;
            offset += n;
        }
        return tok;
    }
    std::vector<float> logits;
    forward_logits(h_tokens, T, start_pos, logits, slot_id);
    return pp_sample_token(logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
}

void MuseGlimmerModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, h_positions[0], h_slots[0]);
        return;
    }
    if (pp_comm && pp_cfg.role == PpRole::Head) {
        const bool was_failed_over = pp_comm->is_failed_over();
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        if (!was_failed_over && pp_comm->is_failed_over()) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        if (B > max_slots || B > kPpMaxBatchSize) {
            for (int b = 0; b < B; ++b) {
                h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
            }
            return;
        }
        for (int b = 0; b < B; ++b) {
            pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
        }
        std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
        std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
        std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
        impl_->run_forward_batch_decode(cfg, (uint32_t)B, false, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        PpBatchTokenReturnHeader th{};
        std::vector<int32_t> toks;
        bool ok = pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, 0u, act_ptr) &&
                  pp_comm->recv_batch_token_return(th, toks) &&
                  th.batch_size == B && (int)toks.size() == B;
        if (ok) {
            std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
            return;
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
            if (!pp_comm->is_failed_over()) {
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = pp_replay_slot_pipeline_greedy(h_slots[b]);
                }
                return;
            }
            for (int b = 0; b < B; ++b) {
                const int sid = h_slots[b];
                pp_slot_needs_replay[(size_t)sid] = false;
                const auto& saved = pp_slot_history[(size_t)sid];
                int rpos = 0;
                while (rpos < (int)saved.size()) {
                    const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                    const bool rlast = (rpos + rn >= (int)saved.size());
                    std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                    impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid,
                                                   false, rlast, false);
                    rpos += rn;
                }
                h_out_tokens[b] = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
            }
            return;
        }
        if (pp_cfg.local_fallback) {
            fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
            pp_comm->mark_failed_over();
            std::vector<bool> in_batch(pp_slot_history.size(), false);
            bool all_pos_zero = (pp_layer_end + 1 < cfg.num_hidden_layers);
            for (int b = 0; b < B; ++b) {
                if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[(size_t)h_slots[b]] = true;
                if (h_positions[b] != 0) all_pos_zero = false;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                pp_slot_needs_replay[(size_t)s] = (!in_batch[(size_t)s] && !pp_slot_history[(size_t)s].empty());
            }
            if (all_pos_zero) {
                impl_->run_forward_batch_decode(cfg, (uint32_t)B, true,
                                                pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                std::memcpy(h_out_tokens, impl_->d_out_ids.contents, (size_t)B * sizeof(int32_t));
                return;
            }
            for (int b = 0; b < B; ++b) {
                const int sid = h_slots[b];
                std::vector<int32_t> saved = pp_slot_history[(size_t)sid];
                reset_cache(sid);
                int rpos = 0;
                while (rpos < (int)saved.size()) {
                    const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                    const bool rlast = (rpos + rn >= (int)saved.size());
                    std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                    impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid,
                                                   false, rlast, false);
                    rpos += rn;
                }
                h_out_tokens[b] = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
            }
            return;
        }
        throw std::runtime_error("PP downstream batched activation handoff failed");
    }
    if (spec_ngram) {
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < max_slots) {
                if (h_positions[b] == 0) {
                    impl_->slot_ngram_hist[(size_t)sid].clear();
                    impl_->slot_ngram_gate[(size_t)sid] = NgramGateState{};
                }
                impl_->slot_ngram_hist[(size_t)sid].push_back(h_tokens[b]);
            }
        }
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
    impl_->run_forward_batch_decode(cfg, (uint32_t)B, true);
    std::memcpy(h_out_tokens, impl_->d_out_ids.contents, (size_t)B * sizeof(int32_t));
}

void MuseGlimmerModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    if (B == 1) {
        forward_logits(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    if (pp_comm && pp_cfg.role == PpRole::Head) {
        const bool was_failed_over = pp_comm->is_failed_over();
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        if (!was_failed_over && pp_comm->is_failed_over()) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        if (B > max_slots || B > kPpMaxBatchSize) {
            h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            std::vector<float> row;
            for (int b = 0; b < B; ++b) {
                forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
                std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                            row.data(), (size_t)cfg.vocab_size * sizeof(float));
            }
            return;
        }
        for (int b = 0; b < B; ++b) {
            pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
        }
        std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
        std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
        std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
        impl_->run_forward_batch_decode(cfg, (uint32_t)B, false, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        PpBatchLogitsReturnHeader lh{};
        bool ok = pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, kPpActFlagWantLogits, act_ptr) &&
                  pp_comm->recv_batch_logits_return(lh, h_logits_flat) &&
                  lh.batch_size == B && lh.vocab_size == (uint32_t)cfg.vocab_size &&
                  h_logits_flat.size() == (size_t)B * (size_t)cfg.vocab_size;
        if (ok) return;
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
            h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            if (!pp_comm->is_failed_over()) {
                std::vector<float> row;
                for (int b = 0; b < B; ++b) {
                    pp_replay_slot_pipeline_logits(h_slots[b], row);
                    std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                                row.data(), (size_t)cfg.vocab_size * sizeof(float));
                }
                return;
            }
            for (int b = 0; b < B; ++b) {
                const int sid = h_slots[b];
                pp_slot_needs_replay[(size_t)sid] = false;
                const auto& saved = pp_slot_history[(size_t)sid];
                int rpos = 0;
                while (rpos < (int)saved.size()) {
                    const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                    std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                    impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid, false, false, false);
                    rpos += rn;
                }
                std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                            impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
            }
            return;
        }
        if (pp_cfg.local_fallback) {
            fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
            pp_comm->mark_failed_over();
            std::vector<bool> in_batch(pp_slot_history.size(), false);
            bool all_pos_zero = (pp_layer_end + 1 < cfg.num_hidden_layers);
            for (int b = 0; b < B; ++b) {
                if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[(size_t)h_slots[b]] = true;
                if (h_positions[b] != 0) all_pos_zero = false;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                pp_slot_needs_replay[(size_t)s] = (!in_batch[(size_t)s] && !pp_slot_history[(size_t)s].empty());
            }
            h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            if (all_pos_zero) {
                impl_->run_forward_batch_decode(cfg, (uint32_t)B, false,
                                                pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                std::memcpy(h_logits_flat.data(), impl_->d_logits_f32.contents, h_logits_flat.size() * sizeof(float));
                return;
            }
            for (int b = 0; b < B; ++b) {
                const int sid = h_slots[b];
                std::vector<int32_t> saved = pp_slot_history[(size_t)sid];
                reset_cache(sid);
                int rpos = 0;
                while (rpos < (int)saved.size()) {
                    const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                    std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                    impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid, false, false, false);
                    rpos += rn;
                }
                std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                            impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
            }
            return;
        }
        throw std::runtime_error("PP downstream batched logits handoff failed");
    }
    if (spec_ngram) {
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < max_slots) {
                if (h_positions[b] == 0) {
                    impl_->slot_ngram_hist[(size_t)sid].clear();
                    impl_->slot_ngram_gate[(size_t)sid] = NgramGateState{};
                }
                impl_->slot_ngram_hist[(size_t)sid].push_back(h_tokens[b]);
            }
        }
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
    impl_->run_forward_batch_decode(cfg, (uint32_t)B, false);
    h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
    std::memcpy(h_logits_flat.data(), impl_->d_logits_f32.contents, h_logits_flat.size() * sizeof(float));
}

void MuseGlimmerModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        bool can_tail_sample = true;
        for (int b = 0; b < B; ++b) {
            if (think_trackers && think_trackers[b] && think_trackers[b]->end_message_bias() > 0.0f) {
                can_tail_sample = false;
                break;
            }
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                can_tail_sample = false;
                break;
            }
        }
        if (can_tail_sample) {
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
                    h_out_tokens[b] = forward_and_sample_with_params(
                        h_tokens + b, 1, h_positions[b], sp[(size_t)b], h_slots[b]);
                }
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
            if (pp_comm->is_failed_over()) {
                for (int b = 0; b < B; ++b) {
                    pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
                }
            }
            if (!pp_comm->is_failed_over()) {
                for (int b = 0; b < B; ++b) {
                    pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
                }
                std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
                std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
                std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
                impl_->run_forward_batch_decode(cfg, (uint32_t)B, false, pp_layer_start, pp_layer_end, true, false);
                const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
                PpBatchTokenReturnHeader th{};
                std::vector<int32_t> toks;
                bool ok = pp_comm->send_batch_activations(
                              ++pp_req_seq, B, h_slots, h_positions, kPpActFlagTailSample, act_ptr, sp.data()) &&
                          pp_comm->recv_batch_token_return(th, toks) &&
                          th.batch_size == B && (int)toks.size() == B;
                if (ok) {
                    std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
                    return;
                }
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
                    if (!pp_comm->is_failed_over()) {
                        for (int b = 0; b < B; ++b) {
                            h_out_tokens[b] = pp_replay_slot_pipeline_sampled(h_slots[b], sp[(size_t)b]);
                        }
                        return;
                    }
                    for (int b = 0; b < B; ++b) {
                        const int sid = h_slots[b];
                        pp_slot_needs_replay[(size_t)sid] = false;
                        const auto& saved = pp_slot_history[(size_t)sid];
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid, false, false, false);
                            rpos += rn;
                        }
                        const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                        h_out_tokens[b] = pp_sample_token(lp, cfg.vocab_size, sp[(size_t)b], cfg.final_logit_softcapping);
                    }
                    return;
                }
                if (pp_cfg.local_fallback) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
                    pp_comm->mark_failed_over();
                    std::vector<bool> in_batch(pp_slot_history.size(), false);
                    bool all_pos_zero = (pp_layer_end + 1 < cfg.num_hidden_layers);
                    for (int b = 0; b < B; ++b) {
                        if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[(size_t)h_slots[b]] = true;
                        if (h_positions[b] != 0) all_pos_zero = false;
                    }
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        pp_slot_needs_replay[(size_t)s] = (!in_batch[(size_t)s] && !pp_slot_history[(size_t)s].empty());
                    }
                    if (all_pos_zero) {
                        impl_->run_forward_batch_decode(cfg, (uint32_t)B, false,
                                                        pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                        const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                        for (int b = 0; b < B; ++b) {
                            h_out_tokens[b] = pp_sample_token(
                                lp + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size, sp[(size_t)b], cfg.final_logit_softcapping);
                        }
                        return;
                    }
                    for (int b = 0; b < B; ++b) {
                        const int sid = h_slots[b];
                        std::vector<int32_t> saved = pp_slot_history[(size_t)sid];
                        reset_cache(sid);
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid, false, false, false);
                            rpos += rn;
                        }
                        const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                        h_out_tokens[b] = pp_sample_token(lp, cfg.vocab_size, sp[(size_t)b], cfg.final_logit_softcapping);
                    }
                    return;
                }
                throw std::runtime_error("PP downstream batched tail-sample handoff failed");
            }
        }
    }
    std::vector<float> logits_flat;
    forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, logits_flat);
    std::vector<std::pair<int32_t, float>> dry_pens;
    for (int b = 0; b < B; ++b) {
        const float* row = logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size;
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
        h_out_tokens[b] = sample_token(
            row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b],
            0.0f, btok, tb, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f, dp);
    }
}

void MuseGlimmerModel::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (!impl_->df2_loaded || !impl_->b_aux_taps || count <= 0) return;
    if (slot_id < 0 || slot_id >= max_slots) return;
    int& pre = impl_->df2_precommitted_len[(size_t)slot_id];
    if (pre > 0 && aux_tok_offset == 0 && count > pre) {
        start_pos += pre;
        count -= pre;
        pre = 0;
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
        const uint32_t T = (uint32_t)count;
        const uint32_t D = (uint32_t)impl_->df2_hidden;
        const uint32_t n_taps = (uint32_t)impl_->df2_target_layer_ids.size();
        const uint32_t kv_dim = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t stack_stride = (uint32_t)(impl_->df2_aux_stride * (int)D);
        const size_t aux_byte_off = (size_t)aux_tok_offset * (size_t)D * 2u;
        const size_t slot_kv_off = (size_t)slot_id * (size_t)impl_->df2_kv_cap * (size_t)kv_dim * 2u;

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        Q4Df2ConcatParams cp{T, D, stack_stride, n_taps};
        [enc setComputePipelineState:impl_->p_df2_concat_taps];
        [enc setBuffer:impl_->b_aux_taps offset:aux_byte_off atIndex:0];
        [enc setBuffer:impl_->df2_ctx_cat offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_taps * D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        impl_->encode_linear(enc, T, impl_->df2_ctx_cat, impl_->df2_fc, impl_->df2_ctx_fc);

        Df2RmsParams rp{T, D, impl_->df2_eps};
        [enc setComputePipelineState:impl_->p_df2_rmsnorm];
        [enc setBuffer:impl_->df2_ctx_fc offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_hidden_norm offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_ctx_norm offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int l = 0; l < impl_->df2_num_layers; ++l) {
            const auto& dlw = impl_->df2_layers[(size_t)l];
            impl_->encode_linear(enc, T, impl_->df2_ctx_norm, dlw.k_proj, impl_->df2_ctx_k);
            impl_->encode_linear(enc, T, impl_->df2_ctx_norm, dlw.v_proj, impl_->df2_ctx_v);

            Df2QkRopeParams qrp{(uint32_t)start_pos, T, (uint32_t)impl_->df2_kv_heads,
                                (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->p_df2_qk_rope];
            [enc setBuffer:impl_->df2_ctx_k offset:0 atIndex:0];
            [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_kv_heads, T, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Q4Df2RingKvParams rkp{T, (uint32_t)start_pos, (uint32_t)impl_->df2_kv_cap, kv_dim};
            uint32_t n_kv = T * kv_dim;
            [enc setComputePipelineState:impl_->p_df2_store_ring_kv];
            [enc setBuffer:impl_->df2_ctx_k offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_ctx_v offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_k_cache[(size_t)l] offset:slot_kv_off atIndex:2];
            [enc setBuffer:impl_->df2_v_cache[(size_t)l] offset:slot_kv_off atIndex:3];
            [enc setBytes:&rkp length:sizeof(rkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n_kv + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void MuseGlimmerModel::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    for (int b = 0; b < B; ++b) {
        commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets ? aux_tok_offsets[b] : 0);
    }
}

bool MuseGlimmerModel::spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset) {
    if (slot_id < 0 || slot_id >= max_slots) return false;
    auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
    if (reset) {
        h.clear();
        impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    }
    if (toks && n > 0) {
        h.insert(h.end(), toks, toks + n);
    }
    return !impl_->df2_loaded && spec_ngram && draft_k > 0;
}

int MuseGlimmerModel::try_draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    if (impl_->df2_loaded) {
        if (!h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
        const int nd = std::min(num_draft, std::max(1, impl_->df2_block - 1));
        draft_tokens(anchor_tok, anchor_pos, nd, h_out_drafts, slot_id);
        return nd;
    }
    (void)anchor_pos;
    if (!spec_ngram || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    const int capped = std::min(num_draft, 7);
    auto& ng = impl_->slot_ngram_gate[(size_t)slot_id];
    const int budget = std::min(ngram_gate_budget(ng, anchor_tok, capped, -1, -1), 7);
    if (budget <= 0) return 0;
    const auto& hist = impl_->slot_ngram_hist[(size_t)slot_id];
    const int avail = ngram_lookup(hist, anchor_tok, budget, capped, h_out_drafts);
    ng.last_drafted = avail;
    return avail;
}

void MuseGlimmerModel::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!impl_->df2_loaded) {
        (void)try_draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
        return;
    }
    if (!h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    @autoreleasepool {
        const uint32_t B = (uint32_t)std::min(num_draft + 1, impl_->df2_block);
        const int nd = (int)B - 1;
        const uint32_t D = (uint32_t)impl_->df2_hidden;
        const uint32_t kv_dim = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t dyn_dim = 4u * (D / (uint32_t)impl_->df2_group_size);
        const size_t slot_kv_off = (size_t)slot_id * (size_t)impl_->df2_kv_cap * (size_t)kv_dim * 2u;

        int32_t* tids = reinterpret_cast<int32_t*>(impl_->df2_tok_ids.contents);
        tids[0] = anchor_tok;
        for (uint32_t i = 1u; i < B; ++i) tids[i] = impl_->df2_mask_id;

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        MgEmbedParams ep{B, D, (uint32_t)cfg.vocab_size, impl_->embed_tokens.gscale, -1.0f};
        [enc setComputePipelineState:impl_->p_embed];
        [enc setBuffer:impl_->df2_tok_ids offset:0 atIndex:0];
        [enc setBuffer:impl_->embed_tokens.fp4 offset:0 atIndex:1];
        [enc setBuffer:impl_->embed_tokens.sc offset:0 atIndex:2];
        [enc setBuffer:impl_->df2_res offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        Df2RmsParams erp{B, D, impl_->df2_eps};
        for (int i = 0; i < impl_->df2_num_layers; ++i) {
            const auto& dlw = impl_->df2_layers[(size_t)i];

            [enc setComputePipelineState:impl_->p_df2_rmsnorm];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
            [enc setBuffer:dlw.input_ln offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
            [enc setBytes:&erp length:sizeof(erp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_bf16_linear(enc, impl_->df2_x, dlw.attn_conv_proj, impl_->df2_dyn, B, dyn_dim, D);
            Df2ConvParams cv0{B, D, (uint32_t)impl_->df2_group_size, 0u};
            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_qkvg_buf(enc, B, impl_->df2_xc,
                                   dlw.q_proj, impl_->df2_q,
                                   dlw.k_proj, impl_->df2_k,
                                   dlw.v_proj, impl_->df2_v,
                                   nullptr, nil);

            Df2QkRopeParams qrp_q{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_heads,
                                  (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->p_df2_qk_rope];
            [enc setBuffer:impl_->df2_q offset:0 atIndex:0];
            [enc setBuffer:dlw.q_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_q length:sizeof(qrp_q) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Df2QkRopeParams qrp_k{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_kv_heads,
                                  (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->p_df2_qk_rope];
            [enc setBuffer:impl_->df2_k offset:0 atIndex:0];
            [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_k length:sizeof(qrp_k) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_kv_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Df2DraftAttnParams dap{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_kv_cap, 1u,
                                   (uint32_t)impl_->df2_window, (uint32_t)impl_->df2_heads,
                                   (uint32_t)impl_->df2_kv_heads, (uint32_t)impl_->df2_head_dim};
            [enc setComputePipelineState:impl_->p_df2_attn];
            [enc setBuffer:impl_->df2_q offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_k offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_v offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_k_cache[(size_t)i] offset:slot_kv_off atIndex:3];
            [enc setBuffer:impl_->df2_v_cache[(size_t)i] offset:slot_kv_off atIndex:4];
            [enc setBuffer:impl_->df2_attn_out offset:0 atIndex:5];
            [enc setBytes:&dap length:sizeof(dap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            impl_->encode_linear(enc, B, impl_->df2_attn_out, dlw.o_proj, impl_->df2_proj_out);

            Df2ConvParams cv1{B, D, (uint32_t)impl_->df2_group_size, 1u};
            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:impl_->p_df2_add_rmsnorm];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:1];
            [enc setBuffer:dlw.post_ln offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:3];
            [enc setBytes:&erp length:sizeof(erp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_bf16_linear(enc, impl_->df2_x, dlw.mlp_conv_proj, impl_->df2_dyn, B, dyn_dim, D);
            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_gate_up_buf(enc, B, impl_->df2_xc,
                                      dlw.gate_proj, dlw.up_proj,
                                      impl_->df2_mlp_g, impl_->df2_mlp_g, impl_->df2_mlp_u);
            impl_->encode_linear(enc, B, impl_->df2_mlp_g, dlw.down_proj, impl_->df2_proj_out);

            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Q4ElemParams ap{B * D};
            [enc setComputePipelineState:impl_->p_bf16_add_inplace];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:1];
            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((B * D + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        Df2RmsParams nrp{(uint32_t)nd, D, impl_->df2_eps};
        [enc setComputePipelineState:impl_->p_df2_rmsnorm];
        [enc setBuffer:impl_->df2_res offset:(size_t)D * 2u atIndex:0];
        [enc setBuffer:impl_->df2_final_norm offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
        [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        impl_->encode_lm_head_buf(enc, impl_->df2_x, impl_->df2_logits_f32, (uint32_t)nd, cfg, 1.0f, 0.0f);
        impl_->encode_bf16_linear(enc, impl_->df2_x, impl_->df2_sel_hproj, impl_->df2_h_sel,
                                  (uint32_t)nd, (uint32_t)impl_->df2_sel_rank, D);

        Df2TopKSplitParams tksp{(uint32_t)nd, (uint32_t)cfg.vocab_size, 32u};
        [enc setComputePipelineState:impl_->p_df2_topk16_split];
        [enc setBuffer:impl_->df2_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:2];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32u, (uint32_t)nd, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:impl_->p_df2_topk16_merge];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_top_v offset:0 atIndex:2];
        [enc setBuffer:impl_->df2_top_i offset:0 atIndex:3];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const float* top_v = reinterpret_cast<const float*>(impl_->df2_top_v.contents);
        const int32_t* top_i = reinterpret_cast<const int32_t*>(impl_->df2_top_i.contents);
        const uint16_t* h_sel = reinterpret_cast<const uint16_t*>(impl_->df2_h_sel.contents);
        const uint16_t* pred_cb = reinterpret_cast<const uint16_t*>(impl_->df2_sel_pred_cb.contents);
        const uint16_t* succ_cb = reinterpret_cast<const uint16_t*>(impl_->df2_sel_succ_cb.contents);

        (void)sel_params;
        dflash2_select_path_host(
            anchor_tok, top_v, top_i, h_sel, pred_cb, succ_cb,
            nd, impl_->df2_sel_rank, 16, h_out_drafts, h_out_q, &impl_->df2_sel_pv);
    }
}

void MuseGlimmerModel::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
    int B_seq, int num_draft, int32_t* h_out_drafts,
    const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q) {
    for (int b = 0; b < B_seq; ++b) {
        draft_tokens(h_anchors[b], h_pos[b], num_draft,
                     h_out_drafts + (size_t)b * (size_t)num_draft, h_slots[b],
                     h_sel_params ? &h_sel_params[b] : nullptr,
                     h_out_q ? (h_out_q + (size_t)b * (size_t)num_draft) : nullptr);
    }
}

void MuseGlimmerModel::forward_verify_greedy(
    const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (L <= 0 || !h_tokens || !h_out_tokens) return;
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        impl_->slot_ngram_pre_verify_len[(size_t)slot_id] = impl_->slot_ngram_hist[(size_t)slot_id].size();
        auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
        h.insert(h.end(), h_tokens, h_tokens + L);
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)L * sizeof(int32_t));
    impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)start_pos, (uint32_t)slot_id,
                                   true, true, profile_stages);
    std::memcpy(h_out_tokens, impl_->d_out_ids.contents, (size_t)L * sizeof(int32_t));
}

void MuseGlimmerModel::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    if (B <= 0 || L <= 0 || !h_tokens || !h_out_tokens) return;
    for (int b = 0; b < B; ++b) {
        const int sid = h_slots[b];
        const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
        if (spec_ngram && sid >= 0 && sid < max_slots) {
            impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
            auto& h = impl_->slot_ngram_hist[(size_t)sid];
            h.insert(h.end(), seq_toks, seq_toks + L);
        }
        std::memcpy(impl_->d_tokens.contents, seq_toks, (size_t)L * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)h_positions[b], (uint32_t)sid,
                                       true, true, profile_stages, (uint32_t)(b * L));
        std::memcpy(h_out_tokens + (size_t)b * (size_t)L, impl_->d_out_ids.contents, (size_t)L * sizeof(int32_t));
    }
}

void MuseGlimmerModel::rollback_conv_states(int accepted_len, int slot_id) {
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over() &&
        slot_id >= 0 && slot_id < (int)pp_slot_history.size()) {
        const int new_pos = (int)pp_slot_history[(size_t)slot_id].size();
        if (!pp_comm->send_rollback_slot(slot_id, new_pos, ++pp_req_seq) && pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
        }
    }
    if (!spec_ngram || slot_id < 0 || slot_id >= max_slots) return;
    const int committed = std::max(0, accepted_len);
    const size_t keep = impl_->slot_ngram_pre_verify_len[(size_t)slot_id] + (size_t)committed;
    auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
    if (h.size() > keep) h.resize(keep);
    auto& ng = impl_->slot_ngram_gate[(size_t)slot_id];
    if (ng.last_drafted > 0) ngram_gate_record_commit(ng, committed);
}

SpecVerifyResult MuseGlimmerModel::forward_verify_sampled(
    const int32_t* h_tokens, int L, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker,
    int slot_id) {
    (void)draft_dists;
    SpecVerifyResult res{};
    if (L <= 0 || !h_tokens) return res;
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        impl_->slot_ngram_pre_verify_len[(size_t)slot_id] = impl_->slot_ngram_hist[(size_t)slot_id].size();
        auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
        h.insert(h.end(), h_tokens, h_tokens + L);
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)L * sizeof(int32_t));
    impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)start_pos, (uint32_t)slot_id,
                                   true, false, profile_stages);
    const float* logits_ptr = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);

    ThinkingBudgetTracker local_think = think_tracker ? *think_tracker : ThinkingBudgetTracker{};
    const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
    const bool use_dry = (dry_tracker && dry_tracker->enabled());
    std::vector<std::pair<int32_t, float>> dry_pens;

    auto sample_row = [&](int row_idx) -> int32_t {
        const float* row = logits_ptr + (size_t)row_idx * (size_t)cfg.vocab_size;
        const float tb = use_think_bias ? local_think.end_message_bias() : 0.0f;
        const int32_t btok = (tb > 0.0f) ? local_think.end_message_id : -1;
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (use_dry) {
            dry_tracker->compute_penalties(h_tokens + 1, row_idx, dry_pens);
            if (!dry_pens.empty()) dp = &dry_pens;
        }
        return sample_token(row, cfg.vocab_size, temp, top_p, rng, 0.0f, btok, tb, top_k, min_p, dp);
    };

    int accepted = 0;
    for (int i = 0; i < L - 1; ++i) {
        const int32_t sampled = sample_row(i);
        if (sampled == h_tokens[i + 1]) {
            ++accepted;
            if (use_think_bias) local_think.on_token(h_tokens[i + 1]);
        } else {
            res.accepted = accepted;
            res.next_token = sampled;
            return res;
        }
    }
    res.accepted = L - 1;
    res.next_token = sample_row(L - 1);
    return res;
}

void MuseGlimmerModel::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    (void)draft_dists;
    if (B <= 0 || L <= 0 || !h_tokens || !h_out_results) return;
    for (int b = 0; b < B; ++b) {
        const int sid = h_slots[b];
        const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
        SpecVerifyResult res{};
        if (spec_ngram && sid >= 0 && sid < max_slots) {
            impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
            auto& h = impl_->slot_ngram_hist[(size_t)sid];
            h.insert(h.end(), seq_toks, seq_toks + L);
        }
        std::memcpy(impl_->d_tokens.contents, seq_toks, (size_t)L * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)h_positions[b], (uint32_t)sid,
                                       true, false, profile_stages, (uint32_t)(b * L));
        const float* logits_ptr = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
        ThinkingBudgetTracker local_think = (think_trackers && think_trackers[b]) ? *think_trackers[b] : ThinkingBudgetTracker{};
        const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
        const DryRepetitionTracker* dry_t = dry_trackers ? dry_trackers[b] : nullptr;
        const bool use_dry = (dry_t && dry_t->enabled());
        std::vector<std::pair<int32_t, float>> dry_pens;
        const int tk = top_ks ? top_ks[b] : 0;
        const float mp = min_ps ? min_ps[b] : 0.0f;
        auto sample_row = [&](int row_idx) -> int32_t {
            const float* row = logits_ptr + (size_t)row_idx * (size_t)cfg.vocab_size;
            const float tb = use_think_bias ? local_think.end_message_bias() : 0.0f;
            const int32_t btok = (tb > 0.0f) ? local_think.end_message_id : -1;
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (use_dry) {
                dry_t->compute_penalties(seq_toks + 1, row_idx, dry_pens);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            return sample_token(row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b], 0.0f, btok, tb, tk, mp, dp);
        };
        int accepted = 0;
        bool mismatched = false;
        for (int i = 0; i < L - 1; ++i) {
            const int32_t sampled = sample_row(i);
            if (sampled == seq_toks[i + 1]) {
                ++accepted;
                if (use_think_bias) local_think.on_token(seq_toks[i + 1]);
            } else {
                res.accepted = accepted;
                res.next_token = sampled;
                mismatched = true;
                break;
            }
        }
        if (!mismatched) {
            res.accepted = L - 1;
            res.next_token = sample_row(L - 1);
        }
        h_out_results[b] = res;
    }
}

void MuseGlimmerModel::run_pp_worker_loop() {
    if (!pp_comm || (pp_cfg.role != PpRole::Worker && pp_cfg.role != PpRole::Tail)) return;
    fprintf(stderr, "[warpgrid-pp] MuseGlimmer Metal %s ready on layers %d-%d\n",
            pp_role_name(pp_cfg.role), pp_layer_start, pp_layer_end);
    auto reconnect_upstream = [&]() -> bool {
        fprintf(stderr, "[warpgrid-pp] upstream connection lost on %s; waiting for bypassed upstream reconnection...\n",
                pp_role_name(pp_cfg.role));
        if (!pp_comm->accept_upstream_reconnection()) return false;
        fprintf(stderr, "[warpgrid-pp] accepted bypassed upstream reconnection on %s\n",
                pp_role_name(pp_cfg.role));
        return true;
    };
    auto handle_downstream_failure = [&](uint64_t failed_req_seq) -> bool {
        PpDownstreamFailedHeader df{};
        if (pp_comm->consume_downstream_failed(df)) {
            return pp_comm->send_downstream_failed(df.req_seq, df.failed_stage_rank, df.surviving_stages);
        }
        const uint32_t dead_rank = pp_comm->downstream_stage_rank();
        if (pp_comm->bypass_direct_downstream_on_failure()) {
            const uint32_t surviving = pp_comm->local_info().stage_rank + pp_comm->active_stage_count();
            return pp_comm->send_downstream_failed(failed_req_seq, dead_rank, surviving);
        }
        return pp_comm->send_downstream_failed(failed_req_seq, dead_rank, dead_rank);
    };
    for (;;) {
        PpMsgType mt{};
        PpActivationHeader ah{};
        std::vector<uint16_t> act;
        PpResetSlotMsg rst{};
        PpRollbackSlotMsg rb{};
        PpHeartbeatMsg hb{};
        PpBatchActivationMsg batch{};
        PpSamplingParams sp{};
        std::vector<PpAssignLayersHeader> assign_chain;
        if (!pp_comm->recv_next_upstream_message(mt, &ah, &act, &rst, &rb, &hb, &batch, -1, &sp, &assign_chain)) {
            if (!reconnect_upstream()) break;
            continue;
        }
        if (mt == PpMsgType::PP_MSG_SHUTDOWN) {
            if (pp_cfg.role == PpRole::Worker) (void)pp_comm->send_shutdown();
            break;
        }
        if (mt == PpMsgType::PP_MSG_ASSIGN_LAYERS) {
            PpAssignLayersHeader assigned{};
            const bool ok = pp_comm->apply_rebalance_assignment(
                assign_chain, assigned,
                [&](int ls, int le, bool promoted_to_tail, uint64_t& mu, uint64_t& mt_bytes) -> bool {
                    if (promoted_to_tail) pp_cfg.role = PpRole::Tail;
                    pp_cfg.layer_start = ls;
                    pp_cfg.layer_end = le;
                    if (!load_pp_layer_range(ls, le, pp_cfg.role == PpRole::Tail, mu, mt_bytes)) {
                        return false;
                    }
                    for (int s = 0; s < max_slots; ++s) {
                        reset_cache_kv_only(s);
                    }
                    return true;
                });
            if (!ok) break;
            fprintf(stderr, "[warpgrid-pp] MuseGlimmer Metal rebalanced to %s on layers %d-%d\n",
                    pp_role_name(pp_cfg.role), pp_layer_start, pp_layer_end);
            continue;
        }
        if (mt == PpMsgType::PP_MSG_HEARTBEAT) {
            (void)pp_comm->send_heartbeat_ack(hb.seq);
            continue;
        }
        if (mt == PpMsgType::PP_MSG_RESET_SLOT) {
            reset_cache(rst.slot_id);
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
            const int max_L = std::max(max_slots, 16);
            const int max_T_cap = std::max(max_batch_tokens, max_L);
            if (ah.T <= 0 || ah.T > max_T_cap || ah.num_streams != 1u ||
                ah.hidden_dim != (uint32_t)cfg.hidden_size ||
                ah.slot_id < 0 || ah.slot_id >= max_slots ||
                ah.pos < 0 || ah.pos + ah.T > max_seq_len ||
                (is_tail && all_logits && ah.T > max_L) ||
                act.size() != (size_t)ah.T * (size_t)cfg.hidden_size) {
                fprintf(stderr, "[warpgrid-pp] invalid activation shape/slot (T=%d pos=%d slot=%d)\n",
                        ah.T, ah.pos, ah.slot_id);
                break;
            }
            std::memcpy(impl_->d_hidden.contents, act.data(), act.size() * sizeof(uint16_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ah.T, (uint32_t)ah.pos, (uint32_t)ah.slot_id,
                                           all_logits, is_tail && !want_logits && !tail_sample, false, 0u,
                                           pp_layer_start, pp_layer_end, false, is_tail);
            if (is_tail) {
                const int n_rows = all_logits ? ah.T : 1;
                bool sent_ok = false;
                if (want_logits) {
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    sent_ok = pp_comm->send_logits_return(ah.req_seq, ah.slot_id, n_rows, (uint32_t)cfg.vocab_size, lp);
                } else if (tail_sample) {
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    const int32_t tok = pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    sent_ok = pp_comm->send_token_return(ah.req_seq, ah.slot_id, tok, ah.T);
                } else {
                    const auto* tp = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents);
                    sent_ok = pp_comm->send_token_return(ah.req_seq, ah.slot_id, tp[0], ah.T,
                                                         n_rows > 1 ? tp : nullptr, n_rows);
                }
                if (!sent_ok) {
                    if (!reconnect_upstream()) break;
                    continue;
                }
            } else {
                const auto* out_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
                if (!pp_comm->send_activations(ah.req_seq, ah.slot_id, ah.pos, ah.T, ah.flags, out_ptr,
                                               tail_sample ? &sp : nullptr)) {
                    if (!handle_downstream_failure(ah.req_seq) && !reconnect_upstream()) break;
                    continue;
                }
                if (want_logits) {
                    PpLogitsReturnHeader lh{};
                    std::vector<float> h_logits;
                    if (!pp_comm->recv_logits_return(lh, h_logits)) {
                        if (!handle_downstream_failure(ah.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    if (!pp_comm->send_logits_return(lh.req_seq, lh.slot_id, lh.num_rows, lh.vocab_size, h_logits.data())) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                } else {
                    PpTokenReturnMsg tr{};
                    std::vector<int32_t> extra;
                    if (!pp_comm->recv_token_return(tr, &extra)) {
                        if (!handle_downstream_failure(ah.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    if (!pp_comm->send_token_return(tr.req_seq, tr.slot_id, tr.token_id, tr.accepted_len,
                                                    extra.empty() ? nullptr : extra.data(), tr.num_tokens)) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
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
            if (valid) {
                for (int b = 0; b < B; ++b) {
                    if (batch.slot_ids[(size_t)b] < 0 || batch.slot_ids[(size_t)b] >= max_slots ||
                        batch.positions[(size_t)b] < 0 || batch.positions[(size_t)b] >= max_seq_len) {
                        valid = false;
                        break;
                    }
                }
            }
            if (!valid) {
                fprintf(stderr, "[warpgrid-pp] invalid batch activation shape/slot (B=%d)\n", B);
                break;
            }
            std::memcpy(impl_->d_hidden.contents, batch.data.data(), batch.data.size() * sizeof(uint16_t));
            std::memcpy(impl_->d_slots.contents, batch.slot_ids.data(), (size_t)B * sizeof(int32_t));
            std::memcpy(impl_->d_positions.contents, batch.positions.data(), (size_t)B * sizeof(int32_t));
            impl_->run_forward_batch_decode(cfg, (uint32_t)B, is_tail && !want_logits && !tail_sample,
                                            pp_layer_start, pp_layer_end, false, is_tail);
            if (is_tail) {
                bool sent_ok = false;
                if (want_logits) {
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    sent_ok = pp_comm->send_batch_logits_return(batch.hdr.req_seq, B, (uint32_t)cfg.vocab_size, lp);
                } else if (tail_sample) {
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    std::vector<int32_t> toks((size_t)B);
                    for (int b = 0; b < B; ++b) {
                        toks[(size_t)b] = pp_sample_token(
                            lp + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size,
                            batch.sample_params[(size_t)b], cfg.final_logit_softcapping);
                    }
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, toks.data());
                } else {
                    const auto* tp = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents);
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, tp);
                }
                if (!sent_ok) {
                    if (!reconnect_upstream()) break;
                    continue;
                }
            } else {
                const auto* out_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
                if (!pp_comm->send_batch_activations(batch.hdr.req_seq, B, batch.slot_ids.data(),
                                                     batch.positions.data(), batch.hdr.flags, out_ptr,
                                                     tail_sample ? batch.sample_params.data() : nullptr)) {
                    if (!handle_downstream_failure(batch.hdr.req_seq) && !reconnect_upstream()) break;
                    continue;
                }
                if (want_logits) {
                    PpBatchLogitsReturnHeader lh{};
                    std::vector<float> h_logits;
                    if (!pp_comm->recv_batch_logits_return(lh, h_logits)) {
                        if (!handle_downstream_failure(batch.hdr.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    if (!pp_comm->send_batch_logits_return(lh.req_seq, lh.batch_size, lh.vocab_size, h_logits.data())) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                } else {
                    PpBatchTokenReturnHeader th{};
                    std::vector<int32_t> toks;
                    if (!pp_comm->recv_batch_token_return(th, toks)) {
                        if (!handle_downstream_failure(batch.hdr.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    if (!pp_comm->send_batch_token_return(th.req_seq, th.batch_size, toks.data())) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                }
            }
        }
    }
}

void MuseGlimmerModel::reset_profile() {
    impl_->prof = Impl::StageProfile{};
}

void MuseGlimmerModel::print_profile() {
    const auto& prof = impl_->prof;
    if (prof.steps <= 0) return;
    const double n = (double)prof.steps;
    const double tot = prof.embed_ms + prof.norm_ms + prof.qkvg_ms + prof.attn_ms +
                       prof.oproj_ms + prof.mlp_gu_ms + prof.mlp_dn_ms + prof.lm_head_ms;
    printf("[profile] MuseGlimmer Metal 4.0 (%d steps, avg %.2f ms/step):\n"
           "  embed=%.2f ms (%.1f%%)  norm=%.2f ms (%.1f%%)  qkvg=%.2f ms (%.1f%%)  attn=%.2f ms (%.1f%%)\n"
           "  oproj=%.2f ms (%.1f%%)  mlp_gu=%.2f ms (%.1f%%)  mlp_dn=%.2f ms (%.1f%%)  lm_head=%.2f ms (%.1f%%)\n",
           prof.steps, tot / n,
           prof.embed_ms / n, 100.0 * prof.embed_ms / std::max(tot, 1e-9),
           prof.norm_ms / n, 100.0 * prof.norm_ms / std::max(tot, 1e-9),
           prof.qkvg_ms / n, 100.0 * prof.qkvg_ms / std::max(tot, 1e-9),
           prof.attn_ms / n, 100.0 * prof.attn_ms / std::max(tot, 1e-9),
           prof.oproj_ms / n, 100.0 * prof.oproj_ms / std::max(tot, 1e-9),
           prof.mlp_gu_ms / n, 100.0 * prof.mlp_gu_ms / std::max(tot, 1e-9),
           prof.mlp_dn_ms / n, 100.0 * prof.mlp_dn_ms / std::max(tot, 1e-9),
           prof.lm_head_ms / n, 100.0 * prof.lm_head_ms / std::max(tot, 1e-9));
}

}
