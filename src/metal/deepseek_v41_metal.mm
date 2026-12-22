#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "metal/deepseek_v41_metal.hpp"
#include "ds_slot_state_format.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "telemetry.hpp"
#include "json.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ink {

namespace {

struct Exl3HadamardParams { uint32_t M; uint32_t K; };
struct Exl3GemvParams { uint32_t M; uint32_t N; uint32_t K; };
struct Exl3GroupedParams { uint32_t M; uint32_t groups; uint32_t N; uint32_t K; uint32_t group_stride_words; };
struct Exl3MoeParams {
    uint32_t T; uint32_t top_k; uint32_t N; uint32_t K;
    uint32_t e_start; uint32_t e_count; uint32_t stride_words; float clamp_val;
};
struct DsEmbedParams { uint32_t T; uint32_t D; uint32_t vocab_size; };
struct DsRmsNormParams { uint32_t T; uint32_t D; uint32_t has_weight; float eps; };
struct DsHcExpandParams { uint32_t T; uint32_t D; uint32_t hc; };
struct DsHcMixParams { uint32_t T; uint32_t hc; uint32_t sinkhorn_iters; uint32_t has_inv_rms; float eps; };
struct DsEngramParams { uint32_t T; uint32_t D; uint32_t hc; float eps; };
struct DsRopeParams {
    uint32_t T; uint32_t start_pos; uint32_t n_heads; uint32_t head_dim;
    uint32_t n_nope; uint32_t n_rot; uint32_t inverse; float freq_base;
};
struct DsKvWriteParams {
    uint32_t T; uint32_t start_pos; uint32_t kv_ring_cap; uint32_t head_dim;
    uint32_t n_nope; uint32_t n_rot; float freq_base; float eps;
};
struct DsKvRingWriteF32Params {
    uint32_t T; uint32_t start_pos; uint32_t ring_cap; uint32_t head_dim;
};
struct DsCompReduceParams {
    uint32_t n_blocks; uint32_t ratio; uint32_t head_dim;
    uint32_t start_raw_pos; uint32_t raw_cap; float eps;
};
struct DsCompScatterParams {
    uint32_t n_blocks; uint32_t start_comp; uint32_t ratio;
    uint32_t head_dim; uint32_t idx_dim; uint32_t n_rot; float freq_base;
};
struct DsIndexerParams {
    uint32_t T; uint32_t start_pos; uint32_t n_comp; uint32_t max_comp;
    uint32_t n_idx_head; uint32_t idx_dim; uint32_t ratio; uint32_t top_k; float iw_scale;
};
struct DsMqaAttnParams {
    uint32_t T; uint32_t start_pos; uint32_t n_heads; uint32_t head_dim;
    uint32_t sliding_window; uint32_t n_comp_sel; uint32_t kv_ring_cap;
    uint32_t swa_min_pos; uint32_t use_comp; float scale;
};
struct DsRouterParams {
    uint32_t T; uint32_t E; uint32_t top_k; uint32_t has_bias;
    float route_scale; float router_top_p; uint32_t router_min_k;
};
struct DsSwigluParams { uint32_t n; float clamp_val; };
struct DsDenseGemvParams { uint32_t M; uint32_t N; uint32_t K; };
struct DsArgmaxParams { uint32_t V; };

inline uint16_t ds_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline void ds_st_to_f32(const std::string& dtype, const uint8_t* raw, float* dst, size_t n) {
    if (dtype == "F32") {
        std::memcpy(dst, raw, n * sizeof(float));
        return;
    }
    if (dtype == "BF16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) dst[i] = ggml_bf16_to_fp32(p[i]);
        return;
    }
    if (dtype == "F16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) dst[i] = ggml_fp16_to_fp32(p[i]);
        return;
    }
    throw std::runtime_error("Unsupported safetensors dtype for DeepSeek-V4.1 Metal: " + dtype);
}

struct MetalWeightBuf {
    id<MTLBuffer> buf = nil;
    id<MTLBuffer> suh = nil;
    id<MTLBuffer> svh = nil;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t bits_x2 = 0;
    uint32_t groups = 0;
    uint32_t group_stride_words = 0;
    uint32_t e_start = 0;
    uint32_t e_count = 0;

    bool is_exl3() const noexcept { return bits_x2 > 0u; }
    bool valid() const noexcept { return buf != nil; }
};

struct MetalLayerWeights {
    id<MTLBuffer> attn_norm = nil;
    id<MTLBuffer> attn_sinks = nil;
    id<MTLBuffer> attn_q_a_norm = nil;
    id<MTLBuffer> attn_kv_norm = nil;
    MetalWeightBuf wq_a;
    MetalWeightBuf wq_b;
    MetalWeightBuf wkv;
    MetalWeightBuf wo_a;
    MetalWeightBuf wo_b;

    MetalWeightBuf hc_attn_fn;
    id<MTLBuffer> hc_attn_base = nil;
    id<MTLBuffer> hc_attn_scale = nil;
    MetalWeightBuf hc_ffn_fn;
    id<MTLBuffer> hc_ffn_base = nil;
    id<MTLBuffer> hc_ffn_scale = nil;

    MetalWeightBuf comp_wkv;
    MetalWeightBuf comp_wgate;
    id<MTLBuffer> comp_norm = nil;
    MetalWeightBuf idx_k;
    id<MTLBuffer> idx_k_norm = nil;
    MetalWeightBuf idx_q_b;
    MetalWeightBuf idx_proj;

    MetalWeightBuf engram_kv;
    id<MTLBuffer> engram_gate = nil;

    id<MTLBuffer> ffn_norm = nil;
    MetalWeightBuf router;
    id<MTLBuffer> router_bias = nil;
    MetalWeightBuf ffn_gate_exps;
    MetalWeightBuf ffn_up_exps;
    MetalWeightBuf ffn_down_exps;
    MetalWeightBuf ffn_gate_shexp;
    MetalWeightBuf ffn_up_shexp;
    MetalWeightBuf ffn_down_shexp;
};

struct MetalKvLayerCache {
    id<MTLBuffer> kv_cache = nil;
    id<MTLBuffer> comp_raw_kv = nil;
    id<MTLBuffer> comp_raw_score = nil;
    id<MTLBuffer> comp_kv = nil;
    id<MTLBuffer> comp_ik = nil;
    id<MTLBuffer> topk_sel = nil;
    uint32_t max_comp = 0;
};

struct ColdExpertLruSlot {
    uint64_t key = 0;
    id<MTLBuffer> gate_t = nil;
    id<MTLBuffer> gate_suh = nil;
    id<MTLBuffer> gate_svh = nil;
    id<MTLBuffer> up_t = nil;
    id<MTLBuffer> up_suh = nil;
    id<MTLBuffer> up_svh = nil;
    id<MTLBuffer> down_t = nil;
    id<MTLBuffer> down_suh = nil;
    id<MTLBuffer> down_svh = nil;
    uint32_t gate_bits_x2 = 0;
    uint32_t up_bits_x2 = 0;
    uint32_t down_bits_x2 = 0;
};

struct Exl3PsoSet {
    id<MTLComputePipelineState> gemv = nil;
    id<MTLComputePipelineState> gemm = nil;
    id<MTLComputePipelineState> grouped_gemv = nil;
    id<MTLComputePipelineState> moe_gemv = nil;
};

struct MetalDsparkState {
    bool loaded = false;
    MetalWeightBuf main_proj;
    id<MTLBuffer> norm_w = nil;
    std::vector<std::vector<float>> slot_last_hidden;
};

}

struct DeepSeekV41Model::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    id<MTLComputePipelineState> p_exl3_pre = nil;
    id<MTLComputePipelineState> p_exl3_post = nil;
    id<MTLComputePipelineState> p_exl3_grp_pre = nil;
    id<MTLComputePipelineState> p_exl3_moe_pre = nil;
    id<MTLComputePipelineState> p_exl3_moe_slot_pre = nil;
    id<MTLComputePipelineState> p_exl3_moe_down_reduce = nil;
    std::unordered_map<uint32_t, Exl3PsoSet> exl3_psos;

    id<MTLComputePipelineState> p_embed = nil;
    id<MTLComputePipelineState> p_rmsnorm = nil;
    id<MTLComputePipelineState> p_rmsnorm_inv = nil;
    id<MTLComputePipelineState> p_mhc_expand = nil;
    id<MTLComputePipelineState> p_stream0 = nil;
    id<MTLComputePipelineState> p_hc_mean = nil;
    id<MTLComputePipelineState> p_hc_mix = nil;
    id<MTLComputePipelineState> p_hc_pre = nil;
    id<MTLComputePipelineState> p_hc_post = nil;
    id<MTLComputePipelineState> p_engram_apply = nil;
    id<MTLComputePipelineState> p_rope = nil;
    id<MTLComputePipelineState> p_kv_write = nil;
    id<MTLComputePipelineState> p_kv_write_f32_ring = nil;
    id<MTLComputePipelineState> p_comp_reduce = nil;
    id<MTLComputePipelineState> p_comp_scatter = nil;
    id<MTLComputePipelineState> p_indexer = nil;
    id<MTLComputePipelineState> p_mqa = nil;
    id<MTLComputePipelineState> p_router = nil;
    id<MTLComputePipelineState> p_swiglu = nil;
    id<MTLComputePipelineState> p_dense_gemv = nil;
    id<MTLComputePipelineState> p_dense_xbf16 = nil;
    id<MTLComputePipelineState> p_argmax = nil;

    id<MTLBuffer> embed_tokens = nil;
    id<MTLBuffer> output_norm = nil;
    MetalWeightBuf lm_head;
    std::vector<MetalLayerWeights> layers;

    std::vector<std::vector<MetalKvLayerCache>> slot_kv;
    std::vector<std::vector<int32_t>> slot_tok_history;
    std::vector<int> slot_pos;
    uint32_t kv_ring_cap = 2048;
    uint32_t comp_raw_cap = 64;
    size_t b_toks_cap = 0;
    int last_kv_src_layer = -1;
    bool has_engram = false;
    bool prefill_encoder_only = false;
    int prefill_suffix_origin = 0;
    uint64_t model_fingerprint = 0;
    std::string model_dir;

    id<MTLBuffer> b_toks = nil;
    id<MTLBuffer> b_hidden = nil;
    id<MTLBuffer> b_norm = nil;
    id<MTLBuffer> b_streams_a = nil;
    id<MTLBuffer> b_streams_b = nil;
    id<MTLBuffer> b_inv_rms = nil;
    id<MTLBuffer> b_hc_raw = nil;
    id<MTLBuffer> b_hc_pre_attn = nil;
    id<MTLBuffer> b_hc_pre_ffn = nil;
    id<MTLBuffer> b_hc_post = nil;
    id<MTLBuffer> b_hc_comb = nil;
    id<MTLBuffer> b_qr = nil;
    id<MTLBuffer> b_qr_norm = nil;
    id<MTLBuffer> b_q = nil;
    id<MTLBuffer> b_kv = nil;
    id<MTLBuffer> b_attn_out = nil;
    id<MTLBuffer> b_oa = nil;
    id<MTLBuffer> b_sub_out = nil;
    id<MTLBuffer> b_exl3_xh = nil;
    id<MTLBuffer> b_exl3_yh = nil;
    id<MTLBuffer> b_router_logits = nil;
    id<MTLBuffer> b_topk_ids = nil;
    id<MTLBuffer> b_topk_w = nil;
    id<MTLBuffer> b_ffn_gate = nil;
    id<MTLBuffer> b_ffn_up = nil;
    id<MTLBuffer> b_ffn_act = nil;
    id<MTLBuffer> b_moe_down_tmp = nil;
    id<MTLBuffer> b_comp_tmp_kv = nil;
    id<MTLBuffer> b_comp_tmp_score = nil;
    id<MTLBuffer> b_comp_new_kv = nil;
    id<MTLBuffer> b_idx_k_tmp = nil;
    id<MTLBuffer> b_comp_new_ik = nil;
    id<MTLBuffer> b_idx_q = nil;
    id<MTLBuffer> b_idx_w = nil;
    id<MTLBuffer> b_idx_scores = nil;
    id<MTLBuffer> b_engram_rows = nil;
    id<MTLBuffer> b_engram_kv = nil;
    id<MTLBuffer> b_logits = nil;
    id<MTLBuffer> b_last_hidden = nil;
    id<MTLBuffer> b_last_norm = nil;
    id<MTLBuffer> b_argmax_out = nil;
    id<MTLBuffer> b_dummy = nil;
    id<MTLBuffer> b_cold_in = nil;
    id<MTLBuffer> b_cold_g = nil;
    id<MTLBuffer> b_cold_u = nil;
    id<MTLBuffer> b_cold_a = nil;
    id<MTLBuffer> b_cold_d = nil;

    DsColdMoePlan cold_plan;
    DsColdMoeStoreReader cold_reader;
    size_t cold_lru_cap = 512;
    ExpertPoolClient* expert_pool = nullptr;
    int expert_pool_deadline_ms = kExpertPoolDefaultDeadlineMs;
    std::mutex expert_pool_eval_mu;
    std::vector<uint16_t> h_pool_act_in;
    std::vector<uint16_t> h_pool_out;

    static inline uint16_t f32_to_bf16_rn(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    }

    static inline float bf16_to_f32(uint16_t h) {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    std::list<ColdExpertLruSlot> cold_lru;
    std::unordered_map<uint64_t, std::list<ColdExpertLruSlot>::iterator> cold_lru_map;
    uint64_t cold_hits = 0;
    uint64_t cold_misses = 0;
    uint64_t cold_nvme_bytes = 0;

    MetalDsparkState dspark;

    id<MTLBuffer> alloc_buf(size_t nbytes, const void* init_data = nullptr) {
        size_t sz = std::max<size_t>(16u, nbytes);
        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(sz) + " bytes)");
        if (init_data && nbytes > 0) std::memcpy(b.contents, init_data, nbytes);
        else std::memset(b.contents, 0, sz);
        return b;
    }

    id<MTLComputePipelineState> make_pso(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        NSError* err = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            throw std::runtime_error(std::string("Metal PSO failed for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return p;
    }

    id<MTLComputePipelineState> make_pso_const_u32(const char* name, uint32_t const0) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&const0 type:MTLDataTypeUInt atIndex:0];
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
        if (!fn) {
            throw std::runtime_error(std::string("Missing Metal kernel ") + name + " (const0=" + std::to_string(const0) + ")");
        }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            throw std::runtime_error(std::string("Metal PSO failed for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return p;
    }

    const Exl3PsoSet& ensure_exl3_pso(uint32_t bits_x2) {
        auto it = exl3_psos.find(bits_x2);
        if (it != exl3_psos.end()) return it->second;
        if (!exl3_is_supported_bits_x2(bits_x2)) {
            throw std::runtime_error("Unsupported EXL3 bits_x2=" + std::to_string(bits_x2));
        }
        Exl3PsoSet ps;
        ps.gemv = make_pso_const_u32("exl3_gemv_from_xh_f16", bits_x2);
        ps.gemm = make_pso_const_u32("exl3_gemm_from_xh_f16", bits_x2);
        ps.grouped_gemv = make_pso_const_u32("exl3_grouped_gemv_from_xh_f16", bits_x2);
        ps.moe_gemv = make_pso_const_u32("exl3_moe_gemv_from_xh_f16", bits_x2);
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
            throw std::runtime_error(std::string("Metal library init failed: ") +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }

        p_exl3_pre = make_pso("exl3_hadamard128_pre_f32_to_f16");
        p_exl3_post = make_pso("exl3_hadamard128_post_f32");
        p_exl3_grp_pre = make_pso("exl3_grouped_hadamard128_pre_f32_to_f16");
        p_exl3_moe_pre = make_pso("exl3_moe_hadamard128_pre_f32_to_f16");
        p_exl3_moe_slot_pre = make_pso("exl3_moe_slot_hadamard128_pre_f32_to_f16");
        p_exl3_moe_down_reduce = make_pso("exl3_moe_down_reduce_accum");

        p_embed = make_pso("ds_embed_bf16_to_f32");
        p_rmsnorm = make_pso("ds_rmsnorm_f32");
        p_rmsnorm_inv = make_pso("ds_rmsnorm_inv_bf16");
        p_mhc_expand = make_pso("ds_mhc_expand_bf16");
        p_stream0 = make_pso("ds_bf16_stream0_to_f32");
        p_hc_mean = make_pso("ds_hc_mean_to_f32");
        p_hc_mix = make_pso("ds_hc_mixes");
        p_hc_pre = make_pso("ds_hc_pre_bf16");
        p_hc_post = make_pso("ds_hc_post_bf16");
        p_engram_apply = make_pso("ds_engram_apply_bf16");
        p_rope = make_pso("ds_rope_partial_f32");
        p_kv_write = make_pso("ds_kv_norm_rope_write_f16");
        p_kv_write_f32_ring = make_pso("ds_kv_write_f32_ring");
        p_comp_reduce = make_pso("ds_comp_group_reduce");
        p_comp_scatter = make_pso("ds_comp_scatter_rope_f16");
        p_indexer = make_pso("ds_indexer_score_topk");
        p_mqa = make_pso("ds_mqa_sink_comp_attn");
        p_router = make_pso("ds_router_sqrtsoftplus_topk");
        p_swiglu = make_pso("ds_swiglu_f32");
        p_dense_gemv = make_pso("ds_dense_bf16_gemv");
        p_dense_xbf16 = make_pso("ds_dense_bf16_xbf16_gemv");
        p_argmax = make_pso("ds_argmax_f32");
        b_dummy = alloc_buf(64);
    }

    id<MTLBuffer> load_st_f32(const ShardedSafetensors& st, const std::string& name) {
        const auto& m = st.info(name);
        size_t n = 1;
        for (int64_t d : m.shape) n *= (size_t)d;
        std::vector<uint8_t> raw(m.nbytes);
        st.read_into(name, raw.data(), raw.size());
        std::vector<float> tmp(n);
        ds_st_to_f32(m.dtype, raw.data(), tmp.data(), n);
        return alloc_buf(n * sizeof(float), tmp.data());
    }

    id<MTLBuffer> load_st_engram_gate(const ShardedSafetensors& st, const std::string& k_name, const std::string& q_name) {
        const auto& mk = st.info(k_name);
        const auto& mq = st.info(q_name);
        size_t n = 1;
        for (int64_t d : mk.shape) n *= (size_t)d;
        std::vector<uint8_t> rk(mk.nbytes), rq(mq.nbytes);
        st.read_into(k_name, rk.data(), rk.size());
        st.read_into(q_name, rq.data(), rq.size());
        std::vector<float> fk(n), fq(n), prod(n);
        ds_st_to_f32(mk.dtype, rk.data(), fk.data(), n);
        ds_st_to_f32(mq.dtype, rq.data(), fq.data(), n);
        for (size_t i = 0; i < n; ++i) prod[i] = fk[i] * fq[i];
        return alloc_buf(n * sizeof(float), prod.data());
    }

    MetalWeightBuf load_st_dense(const ShardedSafetensors& st, const std::string& name) {
        const auto& m = st.info(name);
        if (m.shape.size() != 2) throw std::runtime_error("Expected 2D dense tensor: " + name);
        uint32_t rows = (uint32_t)m.shape[0];
        uint32_t cols = (uint32_t)m.shape[1];
        size_t total = (size_t)rows * (size_t)cols;
        std::vector<uint16_t> bf16(total);
        if (m.dtype == "BF16") {
            st.read_into(name, bf16.data(), total * sizeof(uint16_t));
        } else {
            std::vector<uint8_t> raw(m.nbytes);
            st.read_into(name, raw.data(), raw.size());
            std::vector<float> f32(total);
            ds_st_to_f32(m.dtype, raw.data(), f32.data(), total);
            for (size_t i = 0; i < total; ++i) bf16[i] = ds_f32_to_bf16(f32[i]);
        }
        MetalWeightBuf wb;
        wb.buf = alloc_buf(total * sizeof(uint16_t), bf16.data());
        wb.rows = rows;
        wb.cols = cols;
        return wb;
    }

    MetalWeightBuf load_st_exl3(const ShardedSafetensors& st, const std::string& prefix) {
        const auto& mt = st.info(prefix + ".trellis");
        if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + prefix);
        uint32_t N = (uint32_t)(mt.shape[1] * 16);
        uint32_t K = (uint32_t)(mt.shape[0] * 16);
        uint32_t bits_x2 = exl3_bits_x2_from_trellis_dim2(mt.shape[2], prefix);
        ensure_exl3_pso(bits_x2);

        size_t t_bytes = exl3_matrix_trellis_bytes(N, K, bits_x2);
        std::vector<uint8_t> h_t(t_bytes);
        st.read_into(prefix + ".trellis", h_t.data(), t_bytes);
        std::vector<uint16_t> h_suh(K), h_svh(N);
        st.read_into(prefix + ".suh", h_suh.data(), (size_t)K * sizeof(uint16_t));
        st.read_into(prefix + ".svh", h_svh.data(), (size_t)N * sizeof(uint16_t));

        MetalWeightBuf wb;
        wb.buf = alloc_buf(t_bytes, h_t.data());
        wb.suh = alloc_buf((size_t)K * sizeof(uint16_t), h_suh.data());
        wb.svh = alloc_buf((size_t)N * sizeof(uint16_t), h_svh.data());
        wb.rows = N;
        wb.cols = K;
        wb.bits_x2 = bits_x2;
        return wb;
    }

    MetalWeightBuf load_st_exl3_or_dense(const ShardedSafetensors& st, const std::string& prefix) {
        if (st.has(prefix + ".trellis")) return load_st_exl3(st, prefix);
        return load_st_dense(st, prefix + ".weight");
    }

    MetalWeightBuf load_st_exl3_groups(const ShardedSafetensors& st,
                                       const std::string& pfx, const std::string& sfx,
                                       const std::vector<uint32_t>& ids) {
        if (ids.empty()) return MetalWeightBuf{};
        std::string p0 = pfx + std::to_string(ids[0]) + sfx;
        const auto& mt0 = st.info(p0 + ".trellis");
        if (mt0.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 group trellis: " + p0);
        uint32_t N = (uint32_t)(mt0.shape[1] * 16);
        uint32_t K = (uint32_t)(mt0.shape[0] * 16);
        uint32_t bits_x2 = exl3_bits_x2_from_trellis_dim2(mt0.shape[2], p0);
        ensure_exl3_pso(bits_x2);

        size_t one_t_bytes = exl3_matrix_trellis_bytes(N, K, bits_x2);
        uint32_t G = (uint32_t)ids.size();
        id<MTLBuffer> b_t = alloc_buf((size_t)G * one_t_bytes);
        id<MTLBuffer> b_suh = alloc_buf((size_t)G * (size_t)K * sizeof(uint16_t));
        id<MTLBuffer> b_svh = alloc_buf((size_t)G * (size_t)N * sizeof(uint16_t));
        uint8_t* dst_t = static_cast<uint8_t*>(b_t.contents);
        uint16_t* dst_suh = static_cast<uint16_t*>(b_suh.contents);
        uint16_t* dst_svh = static_cast<uint16_t*>(b_svh.contents);

        for (uint32_t g = 0; g < G; ++g) {
            std::string pg = pfx + std::to_string(ids[g]) + sfx;
            st.read_into(pg + ".trellis", dst_t + (size_t)g * one_t_bytes, one_t_bytes);
            st.read_into(pg + ".suh", dst_suh + (size_t)g * K, (size_t)K * sizeof(uint16_t));
            st.read_into(pg + ".svh", dst_svh + (size_t)g * N, (size_t)N * sizeof(uint16_t));
        }

        MetalWeightBuf wb;
        wb.buf = b_t;
        wb.suh = b_suh;
        wb.svh = b_svh;
        wb.rows = N;
        wb.cols = K;
        wb.bits_x2 = bits_x2;
        wb.groups = G;
        wb.group_stride_words = (uint32_t)(one_t_bytes / sizeof(uint32_t));
        wb.e_start = 0;
        wb.e_count = G;
        return wb;
    }

    void encode_linear_full(id<MTLComputeCommandEncoder> enc, const MetalWeightBuf& w,
                            size_t w_off, size_t suh_off, size_t svh_off,
                            id<MTLBuffer> x, size_t x_off, id<MTLBuffer> y, size_t y_off, uint32_t M) {
        if (w.is_exl3()) {
            const auto& ps = ensure_exl3_pso(w.bits_x2);
            Exl3HadamardParams hp{M, w.cols};
            [enc setComputePipelineState:p_exl3_pre];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:w.suh offset:suh_off atIndex:1];
            [enc setBuffer:b_exl3_xh offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(w.cols / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            Exl3GemvParams gp{M, w.rows, w.cols};
            if (M < 16u) {
                [enc setComputePipelineState:ps.gemv];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [enc setBuffer:w.buf offset:w_off atIndex:1];
                [enc setBuffer:w.svh offset:svh_off atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.rows + 127u) / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:ps.gemm];
                [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
                [enc setBuffer:w.buf offset:w_off atIndex:1];
                [enc setBuffer:b_exl3_yh offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                Exl3HadamardParams hpost{M, w.rows};
                [enc setComputePipelineState:p_exl3_post];
                [enc setBuffer:b_exl3_yh offset:0 atIndex:0];
                [enc setBuffer:w.svh offset:svh_off atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2];
                [enc setBytes:&hpost length:sizeof(hpost) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(w.rows / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        } else {
            DsDenseGemvParams gp{M, w.rows, w.cols};
            [enc setComputePipelineState:p_dense_gemv];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:w.buf offset:w_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_linear_off(id<MTLComputeCommandEncoder> enc, const MetalWeightBuf& w,
                           id<MTLBuffer> x, size_t x_off, id<MTLBuffer> y, size_t y_off, uint32_t M) {
        encode_linear_full(enc, w, 0, 0, 0, x, x_off, y, y_off, M);
    }

    void encode_linear(id<MTLComputeCommandEncoder> enc, const MetalWeightBuf& w,
                       id<MTLBuffer> x, id<MTLBuffer> y, uint32_t M) {
        encode_linear_full(enc, w, 0, 0, 0, x, 0, y, 0, M);
    }

    void encode_grouped_linear(id<MTLComputeCommandEncoder> enc, const MetalWeightBuf& w,
                               id<MTLBuffer> x, id<MTLBuffer> y, uint32_t M) {
        const auto& ps = ensure_exl3_pso(w.bits_x2);
        Exl3GroupedParams gp{M, w.groups, w.rows, w.cols, w.group_stride_words};
        [enc setComputePipelineState:p_exl3_grp_pre];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w.suh offset:0 atIndex:1];
        [enc setBuffer:b_exl3_xh offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(w.cols / 128u, M * w.groups, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ps.grouped_gemv];
        [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
        [enc setBuffer:w.buf offset:0 atIndex:1];
        [enc setBuffer:w.svh offset:0 atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + 127u) / 128u, M * w.groups, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
                        id<MTLBuffer> y, uint32_t T, uint32_t D, float eps) {
        DsRmsNormParams rp{T, D, w != nil ? 1u : 0u, eps};
        [enc setComputePipelineState:p_rmsnorm];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:(w != nil ? w : b_dummy) offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(D >= 1024u ? 256 : 32, 1, 1)];
    }

    void encode_hc_mixes(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> streams,
                         const MetalWeightBuf& hc_fn, id<MTLBuffer> hc_scale, id<MTLBuffer> hc_base,
                         id<MTLBuffer> out_pre,
                         uint32_t T, uint32_t D, uint32_t hc, uint32_t sinkhorn_iters,
                         float rms_eps, float hc_eps) {
        DsRmsNormParams rp{T, hc * D, 0u, rms_eps};
        [enc setComputePipelineState:p_rmsnorm_inv];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:b_inv_rms offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        DsDenseGemvParams gp{T, hc_fn.rows, hc_fn.cols};
        [enc setComputePipelineState:p_dense_xbf16];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:hc_fn.buf offset:0 atIndex:1];
        [enc setBuffer:b_hc_raw offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((hc_fn.rows + 3u) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        DsHcMixParams mp{T, hc, sinkhorn_iters, 1u, hc_eps};
        [enc setComputePipelineState:p_hc_mix];
        [enc setBuffer:b_hc_raw offset:0 atIndex:0];
        [enc setBuffer:hc_scale offset:0 atIndex:1];
        [enc setBuffer:hc_base offset:0 atIndex:2];
        [enc setBuffer:b_inv_rms offset:0 atIndex:3];
        [enc setBuffer:out_pre offset:0 atIndex:4];
        [enc setBuffer:b_hc_post offset:0 atIndex:5];
        [enc setBuffer:b_hc_comb offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void encode_hot_moe_experts(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights& lw,
                                uint32_t T, uint32_t D, uint32_t top_k, float clamp_exp) {
        const auto& ps_g = ensure_exl3_pso(lw.ffn_gate_exps.bits_x2);
        const auto& ps_u = ensure_exl3_pso(lw.ffn_up_exps.bits_x2);
        const auto& ps_d = ensure_exl3_pso(lw.ffn_down_exps.bits_x2);

        Exl3MoeParams mp_g{T, top_k, lw.ffn_gate_exps.rows, lw.ffn_gate_exps.cols,
                           0u, lw.ffn_gate_exps.e_count, lw.ffn_gate_exps.group_stride_words, clamp_exp};
        [enc setComputePipelineState:p_exl3_moe_pre];
        [enc setBuffer:b_norm offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_gate_exps.suh offset:0 atIndex:1];
        [enc setBuffer:b_topk_ids offset:0 atIndex:2];
        [enc setBuffer:b_exl3_xh offset:0 atIndex:3];
        [enc setBytes:&mp_g length:sizeof(mp_g) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(mp_g.K / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ps_g.moe_gemv];
        [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_gate_exps.buf offset:0 atIndex:1];
        [enc setBuffer:lw.ffn_gate_exps.svh offset:0 atIndex:2];
        [enc setBuffer:b_topk_ids offset:0 atIndex:3];
        [enc setBuffer:b_ffn_gate offset:0 atIndex:4];
        [enc setBytes:&mp_g length:sizeof(mp_g) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((mp_g.N + 127u) / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        Exl3MoeParams mp_u{T, top_k, lw.ffn_up_exps.rows, lw.ffn_up_exps.cols,
                           0u, lw.ffn_up_exps.e_count, lw.ffn_up_exps.group_stride_words, clamp_exp};
        [enc setComputePipelineState:p_exl3_moe_pre];
        [enc setBuffer:b_norm offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_up_exps.suh offset:0 atIndex:1];
        [enc setBuffer:b_topk_ids offset:0 atIndex:2];
        [enc setBuffer:b_exl3_xh offset:0 atIndex:3];
        [enc setBytes:&mp_u length:sizeof(mp_u) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(mp_u.K / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ps_u.moe_gemv];
        [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_up_exps.buf offset:0 atIndex:1];
        [enc setBuffer:lw.ffn_up_exps.svh offset:0 atIndex:2];
        [enc setBuffer:b_topk_ids offset:0 atIndex:3];
        [enc setBuffer:b_ffn_up offset:0 atIndex:4];
        [enc setBytes:&mp_u length:sizeof(mp_u) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((mp_u.N + 127u) / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        DsSwigluParams sw_exp{T * top_k * lw.ffn_gate_exps.rows, clamp_exp};
        [enc setComputePipelineState:p_swiglu];
        [enc setBuffer:b_ffn_gate offset:0 atIndex:0];
        [enc setBuffer:b_ffn_up offset:0 atIndex:1];
        [enc setBuffer:b_ffn_act offset:0 atIndex:2];
        [enc setBytes:&sw_exp length:sizeof(sw_exp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(sw_exp.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        Exl3MoeParams mp_d{T, top_k, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                           0u, lw.ffn_down_exps.e_count, lw.ffn_down_exps.group_stride_words, 0.0f};
        [enc setComputePipelineState:p_exl3_moe_slot_pre];
        [enc setBuffer:b_ffn_act offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_down_exps.suh offset:0 atIndex:1];
        [enc setBuffer:b_topk_ids offset:0 atIndex:2];
        [enc setBuffer:b_exl3_xh offset:0 atIndex:3];
        [enc setBytes:&mp_d length:sizeof(mp_d) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(mp_d.K / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ps_d.moe_gemv];
        [enc setBuffer:b_exl3_xh offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_down_exps.buf offset:0 atIndex:1];
        [enc setBuffer:lw.ffn_down_exps.svh offset:0 atIndex:2];
        [enc setBuffer:b_topk_ids offset:0 atIndex:3];
        [enc setBuffer:b_moe_down_tmp offset:0 atIndex:4];
        [enc setBytes:&mp_d length:sizeof(mp_d) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((mp_d.N + 127u) / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_exl3_moe_down_reduce];
        [enc setBuffer:b_moe_down_tmp offset:0 atIndex:0];
        [enc setBuffer:b_topk_ids offset:0 atIndex:1];
        [enc setBuffer:b_topk_w offset:0 atIndex:2];
        [enc setBuffer:b_sub_out offset:0 atIndex:3];
        [enc setBytes:&mp_d length:sizeof(mp_d) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    const ColdExpertLruSlot* get_or_load_cold_expert(uint32_t layer, uint32_t orig_eid) {
        uint64_t key = ((uint64_t)layer << 32) | (uint64_t)orig_eid;
        auto it = cold_lru_map.find(key);
        if (it != cold_lru_map.end()) {
            ++cold_hits;
            cold_lru.splice(cold_lru.begin(), cold_lru, it->second);
            return &(*it->second);
        }
        const DsColdMoeRecord* rec = cold_reader.find_record(layer, orig_eid);
        if (!rec) return nullptr;
        std::vector<uint8_t> payload(rec->total_bytes);
        DsColdMoeRecord out_rec{};
        std::string err;
        if (!cold_reader.read_expert(layer, orig_eid, payload.data(), payload.size(), out_rec, err)) {
            throw std::runtime_error("Cold-MoE NVMe read failed: " + err);
        }
        ++cold_misses;
        cold_nvme_bytes += rec->total_bytes;

        ColdExpertLruSlot slot;
        if (cold_lru.size() >= cold_lru_cap) {
            cold_lru_map.erase(cold_lru.back().key);
            slot = std::move(cold_lru.back());
            cold_lru.pop_back();
        }
        auto copy_or_alloc = [&](__strong id<MTLBuffer>& dst, const uint8_t* src, size_t nbytes) {
            if (dst == nil || dst.length < nbytes) {
                dst = alloc_buf(nbytes, src);
            } else if (nbytes > 0) {
                std::memcpy(dst.contents, src, nbytes);
            }
        };
        slot.key = key;
        slot.gate_bits_x2 = rec->gate_bits;
        slot.up_bits_x2 = rec->up_bits;
        slot.down_bits_x2 = rec->down_bits;
        size_t off = 0;
        copy_or_alloc(slot.gate_t, payload.data() + off, rec->gate_t_bytes); off += rec->gate_t_bytes;
        copy_or_alloc(slot.gate_suh, payload.data() + off, rec->suh_gate_bytes); off += rec->suh_gate_bytes;
        copy_or_alloc(slot.gate_svh, payload.data() + off, rec->svh_gate_bytes); off += rec->svh_gate_bytes;
        copy_or_alloc(slot.up_t, payload.data() + off, rec->up_t_bytes); off += rec->up_t_bytes;
        copy_or_alloc(slot.up_suh, payload.data() + off, rec->suh_up_bytes); off += rec->suh_up_bytes;
        copy_or_alloc(slot.up_svh, payload.data() + off, rec->svh_up_bytes); off += rec->svh_up_bytes;
        copy_or_alloc(slot.down_t, payload.data() + off, rec->down_t_bytes); off += rec->down_t_bytes;
        copy_or_alloc(slot.down_suh, payload.data() + off, rec->suh_down_bytes); off += rec->suh_down_bytes;
        copy_or_alloc(slot.down_svh, payload.data() + off, rec->svh_down_bytes);
        cold_lru.push_front(std::move(slot));
        cold_lru_map[key] = cold_lru.begin();
        return &cold_lru.front();
    }

    bool run_forward_internal(DeepSeekV41Model& self, const int32_t* h_tokens, int T, int start_pos,
                              int slot_id, bool compute_logits, bool logits_all_rows = false) {
        const bool enc_only = prefill_encoder_only;
        prefill_encoder_only = false;
        prefill_suffix_origin = 0;
        if (T <= 0) return enc_only;
        if ((size_t)T > b_toks_cap) {
            throw std::invalid_argument("DeepSeek-V4.1 Metal batch size " + std::to_string(T) +
                                        " exceeds allocated capacity " + std::to_string(b_toks_cap));
        }
        if (slot_id < 0 || (size_t)slot_id >= slot_kv.size()) {
            throw std::invalid_argument("DeepSeek-V4.1 Metal invalid slot_id " + std::to_string(slot_id));
        }
        const auto& cfg = self.cfg;
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t hc = (uint32_t)cfg.hc_mult;
        const uint32_t top_k = (uint32_t)cfg.num_experts_per_tok;
        const uint32_t n_heads = (uint32_t)cfg.num_attention_heads;
        const uint32_t head_dim = (uint32_t)cfg.head_dim;
        const uint32_t n_rot = (uint32_t)cfg.n_rot;
        const uint32_t n_nope = (head_dim > n_rot) ? (head_dim - n_rot) : 0u;

        auto& hist = slot_tok_history[(size_t)slot_id];
        if ((int)hist.size() < start_pos + T) hist.resize((size_t)(start_pos + T), 0);
        for (int t = 0; t < T; ++t) hist[(size_t)(start_pos + t)] = h_tokens[t];
        slot_pos[(size_t)slot_id] = start_pos + T;

        std::memcpy(b_toks.contents, h_tokens, (size_t)T * sizeof(int32_t));

        int enc_limit = std::min(cfg.num_hidden_layers, std::max(cfg.encoder_layers, last_kv_src_layer + 1));
        int l_end = enc_only ? enc_limit : cfg.num_hidden_layers;
        size_t ple_dim = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        DsEmbedParams ep{(uint32_t)T, D, (uint32_t)cfg.vocab_size};
        [enc setComputePipelineState:p_embed];
        [enc setBuffer:embed_tokens offset:0 atIndex:0];
        [enc setBuffer:b_toks offset:0 atIndex:1];
        [enc setBuffer:b_hidden offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        DsHcExpandParams hexp{(uint32_t)T, D, hc};
        [enc setComputePipelineState:p_mhc_expand];
        [enc setBuffer:b_hidden offset:0 atIndex:0];
        [enc setBuffer:b_streams_a offset:0 atIndex:1];
        [enc setBytes:&hexp length:sizeof(hexp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        id<MTLBuffer> sa = b_streams_a;
        id<MTLBuffer> sb = b_streams_b;

        for (int l = 0; l < l_end; ++l) {
            const auto& lw = layers[(size_t)l];
            auto& kv = slot_kv[(size_t)slot_id][(size_t)l];

            int e_idx = cfg.engram_index(l);
            if (e_idx >= 0 && has_engram && ple_dim > 0) {
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                std::vector<uint64_t> row_ids((size_t)T * (size_t)cfg.ple_n_heads);
                std::vector<int32_t> tmp_rows((size_t)cfg.ple_n_heads);
                for (int t = 0; t < T; ++t) {
                    cfg.engram_hash_token(e_idx, hist, start_pos + t, tmp_rows.data());
                    for (int h = 0; h < cfg.ple_n_heads; ++h) {
                        row_ids[(size_t)t * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)tmp_rows[(size_t)h];
                    }
                }
                self.engram.lookup_layer_rows_parallel(l, row_ids.data(), row_ids.size(),
                                                       static_cast<float*>(b_engram_rows.contents),
                                                       (size_t)cfg.ple_head_dim);

                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                encode_linear(enc, lw.engram_kv, b_engram_rows, b_engram_kv, (uint32_t)T);
                DsEngramParams egp{(uint32_t)T, D, hc, cfg.rms_norm_eps};
                [enc setComputePipelineState:p_engram_apply];
                [enc setBuffer:sa offset:0 atIndex:0];
                [enc setBuffer:b_engram_kv offset:0 atIndex:1];
                [enc setBuffer:lw.engram_gate offset:0 atIndex:2];
                [enc setBytes:&egp length:sizeof(egp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(hc, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            encode_hc_mixes(enc, sa, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, b_hc_pre_attn,
                            (uint32_t)T, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps);

            if (l > 0) {
                [enc setComputePipelineState:p_hc_pre];
                [enc setBuffer:sa offset:0 atIndex:0];
                [enc setBuffer:b_hc_pre_ffn offset:0 atIndex:1];
                [enc setBuffer:b_hidden offset:0 atIndex:2];
                [enc setBytes:&hexp length:sizeof(hexp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (e_idx >= 0 && has_engram) {
                [enc setComputePipelineState:p_stream0];
                [enc setBuffer:sa offset:0 atIndex:0];
                [enc setBuffer:b_hidden offset:0 atIndex:1];
                [enc setBytes:&hexp length:sizeof(hexp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(D, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            encode_rmsnorm(enc, b_hidden, lw.attn_norm, b_norm, (uint32_t)T, D, cfg.rms_norm_eps);
            encode_linear(enc, lw.wq_a, b_norm, b_qr, (uint32_t)T);
            encode_linear(enc, lw.wkv, b_norm, b_kv, (uint32_t)T);
            encode_rmsnorm(enc, b_qr, lw.attn_q_a_norm, b_qr_norm, (uint32_t)T, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps);
            encode_linear(enc, lw.wq_b, b_qr_norm, b_q, (uint32_t)T);

            int ratio = cfg.compress_ratio_for(l);
            float freq_base_l = (ratio != 0) ? cfg.compress_rope_freq_base : cfg.rope_freq_base;

            if (n_rot >= 2u) {
                DsRopeParams rp{(uint32_t)T, (uint32_t)start_pos, n_heads, head_dim, n_nope, n_rot, 0u, freq_base_l};
                [enc setComputePipelineState:p_rope];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBytes:&rp length:sizeof(rp) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(n_rot >> 1u, n_heads, (uint32_t)T) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            DsKvWriteParams kwp{(uint32_t)T, (uint32_t)start_pos, kv_ring_cap, head_dim, n_nope, n_rot, freq_base_l, cfg.rms_norm_eps};
            [enc setComputePipelineState:p_kv_write];
            [enc setBuffer:b_kv offset:0 atIndex:0];
            [enc setBuffer:lw.attn_kv_norm offset:0 atIndex:1];
            [enc setBuffer:kv.kv_cache offset:0 atIndex:2];
            [enc setBytes:&kwp length:sizeof(kwp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                encode_linear(enc, lw.comp_wkv, b_norm, b_comp_tmp_kv, (uint32_t)T);
                DsKvRingWriteF32Params rwp{(uint32_t)T, (uint32_t)start_pos, comp_raw_cap, head_dim};
                [enc setComputePipelineState:p_kv_write_f32_ring];
                [enc setBuffer:b_comp_tmp_kv offset:0 atIndex:0];
                [enc setBuffer:kv.comp_raw_kv offset:0 atIndex:1];
                [enc setBytes:&rwp length:sizeof(rwp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(head_dim, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                if (ratio > 1 && lw.comp_wgate.valid()) {
                    encode_linear(enc, lw.comp_wgate, b_norm, b_comp_tmp_score, (uint32_t)T);
                    [enc setComputePipelineState:p_kv_write_f32_ring];
                    [enc setBuffer:b_comp_tmp_score offset:0 atIndex:0];
                    [enc setBuffer:kv.comp_raw_score offset:0 atIndex:1];
                    [enc setBytes:&rwp length:sizeof(rwp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(head_dim, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                uint32_t prev_comp = (uint32_t)start_pos / (uint32_t)ratio;
                uint32_t new_comp = (uint32_t)(start_pos + T) / (uint32_t)ratio;
                if (new_comp > prev_comp) {
                    uint32_t n_blk = new_comp - prev_comp;
                    DsCompReduceParams crp{n_blk, (uint32_t)ratio, head_dim, prev_comp * (uint32_t)ratio, comp_raw_cap, cfg.rms_norm_eps};
                    [enc setComputePipelineState:p_comp_reduce];
                    [enc setBuffer:kv.comp_raw_kv offset:0 atIndex:0];
                    [enc setBuffer:(kv.comp_raw_score != nil ? kv.comp_raw_score : b_dummy) offset:0 atIndex:1];
                    [enc setBuffer:lw.comp_norm offset:0 atIndex:2];
                    [enc setBuffer:b_comp_new_kv offset:0 atIndex:3];
                    [enc setBytes:&crp length:sizeof(crp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    encode_linear(enc, lw.idx_k, b_comp_new_kv, b_idx_k_tmp, n_blk);
                    encode_rmsnorm(enc, b_idx_k_tmp, lw.idx_k_norm, b_comp_new_ik, n_blk, (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps);

                    DsCompScatterParams csp{n_blk, prev_comp, (uint32_t)ratio, head_dim, (uint32_t)cfg.index_head_dim, n_rot, freq_base_l};
                    [enc setComputePipelineState:p_comp_scatter];
                    [enc setBuffer:b_comp_new_kv offset:0 atIndex:0];
                    [enc setBuffer:b_comp_new_ik offset:0 atIndex:1];
                    [enc setBuffer:kv.comp_kv offset:0 atIndex:2];
                    [enc setBuffer:kv.comp_ik offset:0 atIndex:3];
                    [enc setBytes:&csp length:sizeof(csp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }

            uint32_t topk_cap = (uint32_t)std::max(1, cfg.index_topk);
            if (ratio > 0 && cfg.topk_src[(size_t)l] == l) {
                int src_kv_l = cfg.kv_src[(size_t)l];
                auto& src_kv = slot_kv[(size_t)slot_id][(size_t)src_kv_l];
                uint32_t n_comp_avail = (uint32_t)(start_pos + T) / (uint32_t)ratio;
                if (n_comp_avail > topk_cap) {
                    encode_linear(enc, lw.idx_q_b, b_qr_norm, b_idx_q, (uint32_t)T);
                    if (n_rot >= 2u) {
                        uint32_t iq_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                        DsRopeParams irp{(uint32_t)T, (uint32_t)start_pos, (uint32_t)cfg.index_head_count,
                                         (uint32_t)cfg.index_head_dim, iq_nope, n_rot, 0u, freq_base_l};
                        [enc setComputePipelineState:p_rope];
                        [enc setBuffer:b_idx_q offset:0 atIndex:0];
                        [enc setBytes:&irp length:sizeof(irp) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(n_rot >> 1u, (uint32_t)cfg.index_head_count, (uint32_t)T) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    encode_linear(enc, lw.idx_proj, b_norm, b_idx_w, (uint32_t)T);
                }
                DsIndexerParams ixp{(uint32_t)T, (uint32_t)start_pos, n_comp_avail, src_kv.max_comp,
                                    (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                                    (uint32_t)ratio, topk_cap,
                                    1.0f / std::sqrt((float)(cfg.index_head_dim * cfg.index_head_count))};
                [enc setComputePipelineState:p_indexer];
                [enc setBuffer:b_idx_q offset:0 atIndex:0];
                [enc setBuffer:src_kv.comp_ik offset:0 atIndex:1];
                [enc setBuffer:b_idx_w offset:0 atIndex:2];
                [enc setBuffer:b_idx_scores offset:0 atIndex:3];
                [enc setBuffer:kv.topk_sel offset:0 atIndex:4];
                [enc setBytes:&ixp length:sizeof(ixp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            bool use_comp = (ratio > 0 && cfg.kv_src[(size_t)l] >= 0 && cfg.topk_src[(size_t)l] >= 0);
            DsMqaAttnParams ap{(uint32_t)T, (uint32_t)start_pos, n_heads, head_dim,
                               (uint32_t)cfg.sliding_window, use_comp ? topk_cap : 0u,
                               kv_ring_cap, 0u, use_comp ? 1u : 0u,
                               1.0f / std::sqrt((float)head_dim)};
            [enc setComputePipelineState:p_mqa];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:kv.kv_cache offset:0 atIndex:1];
            [enc setBuffer:(use_comp ? slot_kv[(size_t)slot_id][(size_t)cfg.kv_src[(size_t)l]].comp_kv : b_dummy) offset:0 atIndex:2];
            [enc setBuffer:(use_comp ? slot_kv[(size_t)slot_id][(size_t)cfg.topk_src[(size_t)l]].topk_sel : b_dummy) offset:0 atIndex:3];
            [enc setBuffer:lw.attn_sinks offset:0 atIndex:4];
            [enc setBuffer:b_attn_out offset:0 atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (n_rot >= 2u) {
                DsRopeParams irp{(uint32_t)T, (uint32_t)start_pos, n_heads, head_dim, n_nope, n_rot, 1u, freq_base_l};
                [enc setComputePipelineState:p_rope];
                [enc setBuffer:b_attn_out offset:0 atIndex:0];
                [enc setBytes:&irp length:sizeof(irp) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(n_rot >> 1u, n_heads, (uint32_t)T) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            encode_grouped_linear(enc, lw.wo_a, b_attn_out, b_oa, (uint32_t)T);
            encode_linear(enc, lw.wo_b, b_oa, b_sub_out, (uint32_t)T);

            [enc setComputePipelineState:p_hc_post];
            [enc setBuffer:b_sub_out offset:0 atIndex:0];
            [enc setBuffer:sa offset:0 atIndex:1];
            [enc setBuffer:b_hc_post offset:0 atIndex:2];
            [enc setBuffer:b_hc_comb offset:0 atIndex:3];
            [enc setBuffer:sb offset:0 atIndex:4];
            [enc setBytes:&hexp length:sizeof(hexp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            std::swap(sa, sb);

            encode_hc_mixes(enc, sa, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, b_hc_pre_ffn,
                            (uint32_t)T, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps);

            [enc setComputePipelineState:p_hc_pre];
            [enc setBuffer:sa offset:0 atIndex:0];
            [enc setBuffer:b_hc_pre_attn offset:0 atIndex:1];
            [enc setBuffer:b_hidden offset:0 atIndex:2];
            [enc setBytes:&hexp length:sizeof(hexp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(D, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            encode_rmsnorm(enc, b_hidden, lw.ffn_norm, b_norm, (uint32_t)T, D, cfg.rms_norm_eps);

            const bool use_expert_pool = (expert_pool != nullptr && expert_pool->has_peer_for_layer(l));
            bool remote_moe_ok = false;
            if (use_expert_pool) {
                encode_linear(enc, lw.router, b_norm, b_router_logits, (uint32_t)T);
                DsRouterParams rtp{(uint32_t)T, (uint32_t)cfg.n_routed_experts, top_k,
                                   lw.router_bias != nil ? 1u : 0u, cfg.route_scale,
                                   self.router_top_p, (uint32_t)std::max(0, self.router_min_k)};
                [enc setComputePipelineState:p_router];
                [enc setBuffer:b_router_logits offset:0 atIndex:0];
                [enc setBuffer:(lw.router_bias != nil ? lw.router_bias : b_dummy) offset:0 atIndex:1];
                [enc setBuffer:b_topk_ids offset:0 atIndex:2];
                [enc setBuffer:b_topk_w offset:0 atIndex:3];
                [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
                h_pool_act_in.resize(act_elems);
                h_pool_out.resize(act_elems);
                const float* norm_p = static_cast<const float*>(b_norm.contents);
                for (size_t i = 0; i < act_elems; ++i) {
                    h_pool_act_in[i] = f32_to_bf16_rn(norm_p[i]);
                }
                uint64_t pool_seq = expert_pool->submit_async(
                    l, T, static_cast<int>(top_k),
                    h_pool_act_in.data(),
                    static_cast<const int32_t*>(b_topk_ids.contents),
                    static_cast<const float*>(b_topk_w.contents));

                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                encode_linear(enc, lw.ffn_gate_shexp, b_norm, b_ffn_gate, (uint32_t)T);
                encode_linear(enc, lw.ffn_up_shexp, b_norm, b_ffn_up, (uint32_t)T);
                DsSwigluParams sw_sh{(uint32_t)T * lw.ffn_gate_shexp.rows, cfg.swiglu_clamp_shexp};
                [enc setComputePipelineState:p_swiglu];
                [enc setBuffer:b_ffn_gate offset:0 atIndex:0];
                [enc setBuffer:b_ffn_up offset:0 atIndex:1];
                [enc setBuffer:b_ffn_act offset:0 atIndex:2];
                [enc setBytes:&sw_sh length:sizeof(sw_sh) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(sw_sh.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_linear(enc, lw.ffn_down_shexp, b_ffn_act, b_sub_out, (uint32_t)T);
                [enc endEncoding];
                [cb commit];

                remote_moe_ok = expert_pool->await_or_fallback(pool_seq, h_pool_out.data(), expert_pool_deadline_ms);
                [cb waitUntilCompleted];
                if (remote_moe_ok) {
                    float* sub_p = static_cast<float*>(b_sub_out.contents);
                    for (size_t i = 0; i < act_elems; ++i) {
                        sub_p[i] += bf16_to_f32(h_pool_out[i]);
                    }
                }
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
            } else {
                encode_linear(enc, lw.ffn_gate_shexp, b_norm, b_ffn_gate, (uint32_t)T);
                encode_linear(enc, lw.ffn_up_shexp, b_norm, b_ffn_up, (uint32_t)T);
                DsSwigluParams sw_sh{(uint32_t)T * lw.ffn_gate_shexp.rows, cfg.swiglu_clamp_shexp};
                [enc setComputePipelineState:p_swiglu];
                [enc setBuffer:b_ffn_gate offset:0 atIndex:0];
                [enc setBuffer:b_ffn_up offset:0 atIndex:1];
                [enc setBuffer:b_ffn_act offset:0 atIndex:2];
                [enc setBytes:&sw_sh length:sizeof(sw_sh) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(sw_sh.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_linear(enc, lw.ffn_down_shexp, b_ffn_act, b_sub_out, (uint32_t)T);

                encode_linear(enc, lw.router, b_norm, b_router_logits, (uint32_t)T);
                DsRouterParams rtp{(uint32_t)T, (uint32_t)cfg.n_routed_experts, top_k,
                                   lw.router_bias != nil ? 1u : 0u, cfg.route_scale,
                                   self.router_top_p, (uint32_t)std::max(0, self.router_min_k)};
                [enc setComputePipelineState:p_router];
                [enc setBuffer:b_router_logits offset:0 atIndex:0];
                [enc setBuffer:(lw.router_bias != nil ? lw.router_bias : b_dummy) offset:0 atIndex:1];
                [enc setBuffer:b_topk_ids offset:0 atIndex:2];
                [enc setBuffer:b_topk_w offset:0 atIndex:3];
                [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            if (remote_moe_ok) {
            } else if (!cold_plan.active()) {
                if (T < 16) {
                    encode_hot_moe_experts(enc, lw, (uint32_t)T, D, top_k, cfg.swiglu_clamp_exp);
                } else {
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const int32_t* ids_p = static_cast<const int32_t*>(b_topk_ids.contents);
                    const float* w_p = static_cast<const float*>(b_topk_w.contents);
                    const float* norm_p = static_cast<const float*>(b_norm.contents);
                    std::unordered_map<int32_t, std::vector<int>> hot_by_e;
                    for (int s = 0; s < T * (int)top_k; ++s) {
                        int32_t eid = ids_p[s];
                        if (eid >= 0 && eid < (int32_t)lw.ffn_gate_exps.e_count) hot_by_e[eid].push_back(s);
                    }
                    struct HotGrp { uint32_t le; uint32_t row_off; std::vector<int> slots; };
                    std::vector<HotGrp> hgrps;
                    hgrps.reserve(hot_by_e.size());
                    float* cin_p = static_cast<float*>(b_cold_in.contents);
                    uint32_t total_rows = 0;
                    for (auto& kv_h : hot_by_e) {
                        HotGrp hg{(uint32_t)kv_h.first, total_rows, std::move(kv_h.second)};
                        for (int s : hg.slots) {
                            std::memcpy(cin_p + (size_t)total_rows * D, norm_p + (size_t)(s / (int)top_k) * D, D * sizeof(float));
                            ++total_rows;
                        }
                        hgrps.push_back(std::move(hg));
                    }
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    if (total_rows > 0u) {
                        uint32_t inter_u = lw.ffn_gate_exps.rows;
                        size_t g_wstride = (size_t)lw.ffn_gate_exps.group_stride_words * sizeof(uint32_t);
                        size_t u_wstride = (size_t)lw.ffn_up_exps.group_stride_words * sizeof(uint32_t);
                        size_t d_wstride = (size_t)lw.ffn_down_exps.group_stride_words * sizeof(uint32_t);
                        for (const auto& hg : hgrps) {
                            uint32_t m_e = (uint32_t)hg.slots.size();
                            size_t d_off = (size_t)hg.row_off * D * sizeof(float);
                            encode_linear_full(enc, lw.ffn_gate_exps, (size_t)hg.le * g_wstride,
                                               (size_t)hg.le * D * sizeof(uint16_t), (size_t)hg.le * inter_u * sizeof(uint16_t),
                                               b_cold_in, d_off, b_cold_g, 0, m_e);
                            encode_linear_full(enc, lw.ffn_up_exps, (size_t)hg.le * u_wstride,
                                               (size_t)hg.le * D * sizeof(uint16_t), (size_t)hg.le * inter_u * sizeof(uint16_t),
                                               b_cold_in, d_off, b_cold_u, 0, m_e);
                            DsSwigluParams sw_e{m_e * inter_u, cfg.swiglu_clamp_exp};
                            [enc setComputePipelineState:p_swiglu];
                            [enc setBuffer:b_cold_g offset:0 atIndex:0];
                            [enc setBuffer:b_cold_u offset:0 atIndex:1];
                            [enc setBuffer:b_cold_a offset:0 atIndex:2];
                            [enc setBytes:&sw_e length:sizeof(sw_e) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(sw_e.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            encode_linear_full(enc, lw.ffn_down_exps, (size_t)hg.le * d_wstride,
                                               (size_t)hg.le * inter_u * sizeof(uint16_t), (size_t)hg.le * D * sizeof(uint16_t),
                                               b_cold_a, 0, b_cold_d, d_off, m_e);
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        float* sub_p = static_cast<float*>(b_sub_out.contents);
                        const float* cd_p = static_cast<const float*>(b_cold_d.contents);
                        for (const auto& hg : hgrps) {
                            for (size_t j = 0; j < hg.slots.size(); ++j) {
                                int s = hg.slots[j];
                                float rw = w_p[s];
                                const float* dp = cd_p + (size_t)(hg.row_off + (uint32_t)j) * D;
                                float* out_row = sub_p + (size_t)(s / (int)top_k) * D;
                                for (uint32_t d = 0; d < D; ++d) out_row[d] += rw * dp[d];
                            }
                        }
                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                    }
                }
            } else {
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                const auto& lp = cold_plan.layers[(size_t)l];
                int32_t* ids_p = static_cast<int32_t*>(b_topk_ids.contents);
                const float* w_p = static_cast<const float*>(b_topk_w.contents);
                std::vector<int32_t> orig_ids((size_t)T * top_k);
                std::vector<int32_t> hot_ids((size_t)T * top_k, -1);
                std::vector<std::pair<int, int32_t>> cold_slots;
                std::unordered_map<int32_t, std::vector<int>> hot_by_e;
                for (int s = 0; s < T * (int)top_k; ++s) {
                    int32_t eid = ids_p[s];
                    orig_ids[(size_t)s] = eid;
                    if (eid >= 0 && eid < (int32_t)lp.n_experts) {
                        int32_t hid = lp.expert_to_hot[(size_t)eid];
                        if (hid >= 0) {
                            hot_ids[(size_t)s] = hid;
                            if (T >= 16) hot_by_e[hid].push_back(s);
                        } else {
                            cold_slots.push_back({s, eid});
                        }
                    }
                }
                std::memcpy(ids_p, hot_ids.data(), hot_ids.size() * sizeof(int32_t));

                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                if (T < 16) {
                    encode_hot_moe_experts(enc, lw, (uint32_t)T, D, top_k, cfg.swiglu_clamp_exp);
                } else if (!hot_by_e.empty()) {
                    struct HotGrp { uint32_t le; uint32_t row_off; std::vector<int> slots; };
                    std::vector<HotGrp> hgrps;
                    hgrps.reserve(hot_by_e.size());
                    const float* norm_p = static_cast<const float*>(b_norm.contents);
                    float* cin_p = static_cast<float*>(b_cold_in.contents);
                    uint32_t total_rows = 0;
                    for (auto& kv_h : hot_by_e) {
                        HotGrp hg{(uint32_t)kv_h.first, total_rows, std::move(kv_h.second)};
                        for (int s : hg.slots) {
                            std::memcpy(cin_p + (size_t)total_rows * D, norm_p + (size_t)(s / (int)top_k) * D, D * sizeof(float));
                            ++total_rows;
                        }
                        hgrps.push_back(std::move(hg));
                    }
                    uint32_t inter_u = lw.ffn_gate_exps.rows;
                    size_t g_wstride = (size_t)lw.ffn_gate_exps.group_stride_words * sizeof(uint32_t);
                    size_t u_wstride = (size_t)lw.ffn_up_exps.group_stride_words * sizeof(uint32_t);
                    size_t d_wstride = (size_t)lw.ffn_down_exps.group_stride_words * sizeof(uint32_t);
                    for (const auto& hg : hgrps) {
                        uint32_t m_e = (uint32_t)hg.slots.size();
                        size_t d_off = (size_t)hg.row_off * D * sizeof(float);
                        encode_linear_full(enc, lw.ffn_gate_exps, (size_t)hg.le * g_wstride,
                                           (size_t)hg.le * D * sizeof(uint16_t), (size_t)hg.le * inter_u * sizeof(uint16_t),
                                           b_cold_in, d_off, b_cold_g, 0, m_e);
                        encode_linear_full(enc, lw.ffn_up_exps, (size_t)hg.le * u_wstride,
                                           (size_t)hg.le * D * sizeof(uint16_t), (size_t)hg.le * inter_u * sizeof(uint16_t),
                                           b_cold_in, d_off, b_cold_u, 0, m_e);
                        DsSwigluParams sw_e{m_e * inter_u, cfg.swiglu_clamp_exp};
                        [enc setComputePipelineState:p_swiglu];
                        [enc setBuffer:b_cold_g offset:0 atIndex:0];
                        [enc setBuffer:b_cold_u offset:0 atIndex:1];
                        [enc setBuffer:b_cold_a offset:0 atIndex:2];
                        [enc setBytes:&sw_e length:sizeof(sw_e) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(sw_e.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        encode_linear_full(enc, lw.ffn_down_exps, (size_t)hg.le * d_wstride,
                                           (size_t)hg.le * inter_u * sizeof(uint16_t), (size_t)hg.le * D * sizeof(uint16_t),
                                           b_cold_a, 0, b_cold_d, d_off, m_e);
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    float* sub_p = static_cast<float*>(b_sub_out.contents);
                    const float* cd_p = static_cast<const float*>(b_cold_d.contents);
                    for (const auto& hg : hgrps) {
                        for (size_t j = 0; j < hg.slots.size(); ++j) {
                            int s = hg.slots[j];
                            float rw = w_p[s];
                            const float* dp = cd_p + (size_t)(hg.row_off + (uint32_t)j) * D;
                            float* out_row = sub_p + (size_t)(s / (int)top_k) * D;
                            for (uint32_t d = 0; d < D; ++d) out_row[d] += rw * dp[d];
                        }
                    }
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }

                if (!cold_slots.empty()) {
                    std::unordered_map<int32_t, std::vector<int>> by_expert;
                    for (const auto& cs : cold_slots) {
                        by_expert[cs.second].push_back(cs.first);
                    }
                    std::vector<std::pair<int32_t, std::vector<int>>> expert_list;
                    expert_list.reserve(by_expert.size());
                    for (auto& kv_e : by_expert) {
                        expert_list.emplace_back(kv_e.first, std::move(kv_e.second));
                    }
                    const size_t batch_cap = std::max<size_t>(1u, cold_lru_cap);
                    const float* norm_p = static_cast<const float*>(b_norm.contents);
                    float* cold_in_p = static_cast<float*>(b_cold_in.contents);
                    uint32_t inter_u = (uint32_t)cfg.expert_intermediate_size;
                    for (size_t b0 = 0; b0 < expert_list.size(); b0 += batch_cap) {
                        size_t b1 = std::min(expert_list.size(), b0 + batch_cap);
                        std::vector<int32_t> miss_eids;
                        for (size_t bi = b0; bi < b1; ++bi) {
                            uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint64_t)(uint32_t)expert_list[bi].first;
                            auto it = cold_lru_map.find(key);
                            if (it == cold_lru_map.end()) {
                                miss_eids.push_back(expert_list[bi].first);
                            } else {
                                if (miss_eids.size() >= 4u || (b1 - b0) >= 4u) {
                                    cold_lru.splice(cold_lru.begin(), cold_lru, it->second);
                                }
                            }
                        }
                        bool did_prefetch = (miss_eids.size() >= 4u);
                        if (did_prefetch) {
                            for (size_t bi = b0; bi < b1; ++bi) {
                                uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint64_t)(uint32_t)expert_list[bi].first;
                                if (cold_lru_map.find(key) != cold_lru_map.end()) ++cold_hits;
                            }
                            std::vector<std::vector<uint8_t>> prefetched(miss_eids.size());
                            std::vector<DsColdMoeRecord> recs(miss_eids.size());
                            std::vector<uint8_t> read_ok(miss_eids.size(), 0u);
                            std::vector<std::string> read_err(miss_eids.size());
                            size_t n_thr = std::min<size_t>(8u, miss_eids.size());
                            std::vector<std::thread> workers;
                            workers.reserve(n_thr);
                            for (size_t wi = 0; wi < n_thr; ++wi) {
                                workers.emplace_back([&, wi]() {
                                    for (size_t idx = wi; idx < miss_eids.size(); idx += n_thr) {
                                        uint32_t eid = (uint32_t)miss_eids[idx];
                                        const DsColdMoeRecord* rec = cold_reader.find_record((uint32_t)l, eid);
                                        if (!rec) {
                                            read_err[idx] = "missing cold expert record";
                                            continue;
                                        }
                                        prefetched[idx].resize(rec->total_bytes);
                                        if (cold_reader.read_expert((uint32_t)l, eid, prefetched[idx].data(), prefetched[idx].size(), recs[idx], read_err[idx])) {
                                            read_ok[idx] = 1u;
                                        }
                                    }
                                });
                            }
                            for (auto& th : workers) th.join();
                            for (size_t idx = 0; idx < miss_eids.size(); ++idx) {
                                if (!read_ok[idx]) {
                                    throw std::runtime_error("Cold-MoE parallel read failed: " + read_err[idx]);
                                }
                                uint32_t eid = (uint32_t)miss_eids[idx];
                                uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint64_t)eid;
                                const auto& rec = recs[idx];
                                ++cold_misses;
                                cold_nvme_bytes += rec.total_bytes;
                                ColdExpertLruSlot slot;
                                if (cold_lru.size() >= cold_lru_cap) {
                                    cold_lru_map.erase(cold_lru.back().key);
                                    slot = std::move(cold_lru.back());
                                    cold_lru.pop_back();
                                }
                                auto copy_or_alloc = [&](__strong id<MTLBuffer>& dst, const uint8_t* src, size_t nbytes) {
                                    if (dst == nil || dst.length < nbytes) dst = alloc_buf(nbytes, src);
                                    else if (nbytes > 0) std::memcpy(dst.contents, src, nbytes);
                                };
                                slot.key = key;
                                slot.gate_bits_x2 = rec.gate_bits;
                                slot.up_bits_x2 = rec.up_bits;
                                slot.down_bits_x2 = rec.down_bits;
                                size_t off = 0;
                                const uint8_t* pdata = prefetched[idx].data();
                                copy_or_alloc(slot.gate_t, pdata + off, rec.gate_t_bytes); off += rec.gate_t_bytes;
                                copy_or_alloc(slot.gate_suh, pdata + off, rec.suh_gate_bytes); off += rec.suh_gate_bytes;
                                copy_or_alloc(slot.gate_svh, pdata + off, rec.svh_gate_bytes); off += rec.svh_gate_bytes;
                                copy_or_alloc(slot.up_t, pdata + off, rec.up_t_bytes); off += rec.up_t_bytes;
                                copy_or_alloc(slot.up_suh, pdata + off, rec.suh_up_bytes); off += rec.suh_up_bytes;
                                copy_or_alloc(slot.up_svh, pdata + off, rec.svh_up_bytes); off += rec.svh_up_bytes;
                                copy_or_alloc(slot.down_t, pdata + off, rec.down_t_bytes); off += rec.down_t_bytes;
                                copy_or_alloc(slot.down_suh, pdata + off, rec.suh_down_bytes); off += rec.suh_down_bytes;
                                copy_or_alloc(slot.down_svh, pdata + off, rec.svh_down_bytes);
                                cold_lru.push_front(std::move(slot));
                                cold_lru_map[key] = cold_lru.begin();
                            }
                        }
                        struct ColdGroup {
                            const ColdExpertLruSlot* ce;
                            uint32_t row_off;
                            const std::vector<int>* slots;
                        };
                        std::vector<ColdGroup> groups;
                        groups.reserve(b1 - b0);
                        uint32_t total_rows = 0;
                        for (size_t bi = b0; bi < b1; ++bi) {
                            const ColdExpertLruSlot* ce = nullptr;
                            if (did_prefetch) {
                                uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint64_t)(uint32_t)expert_list[bi].first;
                                auto it = cold_lru_map.find(key);
                                if (it != cold_lru_map.end()) ce = &(*it->second);
                            } else {
                                ce = get_or_load_cold_expert((uint32_t)l, (uint32_t)expert_list[bi].first);
                            }
                            if (!ce) continue;
                            ColdGroup grp{ce, total_rows, &expert_list[bi].second};
                            for (int s : *grp.slots) {
                                int t_idx = s / (int)top_k;
                                std::memcpy(cold_in_p + (size_t)total_rows * D, norm_p + (size_t)t_idx * D, D * sizeof(float));
                                ++total_rows;
                            }
                            groups.push_back(grp);
                        }
                        if (total_rows > 0u) {
                            for (const auto& grp : groups) {
                                uint32_t m_e = (uint32_t)grp.slots->size();
                                size_t d_off = (size_t)grp.row_off * D * sizeof(float);
                                MetalWeightBuf wg{grp.ce->gate_t, grp.ce->gate_suh, grp.ce->gate_svh, inter_u, D, grp.ce->gate_bits_x2};
                                MetalWeightBuf wu{grp.ce->up_t, grp.ce->up_suh, grp.ce->up_svh, inter_u, D, grp.ce->up_bits_x2};
                                MetalWeightBuf wd{grp.ce->down_t, grp.ce->down_suh, grp.ce->down_svh, D, inter_u, grp.ce->down_bits_x2};
                                encode_linear_off(enc, wg, b_cold_in, d_off, b_cold_g, 0, m_e);
                                encode_linear_off(enc, wu, b_cold_in, d_off, b_cold_u, 0, m_e);
                                DsSwigluParams sw_e{m_e * inter_u, cfg.swiglu_clamp_exp};
                                [enc setComputePipelineState:p_swiglu];
                                [enc setBuffer:b_cold_g offset:0 atIndex:0];
                                [enc setBuffer:b_cold_u offset:0 atIndex:1];
                                [enc setBuffer:b_cold_a offset:0 atIndex:2];
                                [enc setBytes:&sw_e length:sizeof(sw_e) atIndex:3];
                                [enc dispatchThreads:MTLSizeMake(sw_e.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                encode_linear_off(enc, wd, b_cold_a, 0, b_cold_d, d_off, m_e);
                            }
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            float* sub_p = static_cast<float*>(b_sub_out.contents);
                            const float* cold_d_p = static_cast<const float*>(b_cold_d.contents);
                            for (const auto& grp : groups) {
                                for (size_t j = 0; j < grp.slots->size(); ++j) {
                                    int s = (*grp.slots)[j];
                                    int t_idx = s / (int)top_k;
                                    float rw = w_p[s];
                                    const float* dp = cold_d_p + (size_t)(grp.row_off + (uint32_t)j) * D;
                                    float* out_row = sub_p + (size_t)t_idx * D;
                                    for (uint32_t d = 0; d < D; ++d) out_row[d] += rw * dp[d];
                                }
                            }
                            cb = [queue commandBuffer];
                            enc = [cb computeCommandEncoder];
                        }
                    }
                }
            }

            [enc setComputePipelineState:p_hc_post];
            [enc setBuffer:b_sub_out offset:0 atIndex:0];
            [enc setBuffer:sa offset:0 atIndex:1];
            [enc setBuffer:b_hc_post offset:0 atIndex:2];
            [enc setBuffer:b_hc_comb offset:0 atIndex:3];
            [enc setBuffer:sb offset:0 atIndex:4];
            [enc setBytes:&hexp length:sizeof(hexp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            std::swap(sa, sb);
        }

        if (compute_logits && !enc_only) {
            [enc setComputePipelineState:p_hc_pre];
            [enc setBuffer:sa offset:0 atIndex:0];
            [enc setBuffer:b_hc_pre_ffn offset:0 atIndex:1];
            [enc setBuffer:b_hidden offset:0 atIndex:2];
            [enc setBytes:&hexp length:sizeof(hexp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(D, (uint32_t)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            if (logits_all_rows || T == 1) {
                encode_rmsnorm(enc, b_hidden, output_norm, b_norm, (uint32_t)T, D, cfg.rms_norm_eps);
                encode_linear(enc, lm_head, b_norm, b_logits, (uint32_t)T);
            } else {
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                std::memcpy(b_last_hidden.contents,
                            static_cast<const float*>(b_hidden.contents) + (size_t)(T - 1) * D,
                            D * sizeof(float));
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                encode_rmsnorm(enc, b_last_hidden, output_norm, b_last_norm, 1u, D, cfg.rms_norm_eps);
                encode_linear(enc, lm_head, b_last_norm, b_logits, 1u);
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            throw std::runtime_error("DeepSeek-V4.1 Metal forward failed");
        }

        if (dspark.loaded && !enc_only && (size_t)slot_id < dspark.slot_last_hidden.size()) {
            const float* hp = static_cast<const float*>(b_hidden.contents) + (size_t)(T - 1) * D;
            dspark.slot_last_hidden[(size_t)slot_id].assign(hp, hp + D);
        }
        return enc_only;
    }
};

DeepSeekV41Model::DeepSeekV41Model() : impl_(std::make_unique<Impl>()) {}
DeepSeekV41Model::~DeepSeekV41Model() = default;

void DeepSeekV41Model::load(const std::string& model_path, int max_seq, int max_chunk, int n_slots) {
    max_seq_len = max_seq;
    max_batch_tokens = max_chunk;
    max_slots = std::max(1, n_slots);
    max_blocks_per_seq = (max_seq_len + 15) / 16 + 1;
    num_kv_blocks = max_slots * max_blocks_per_seq + 16;
    impl_->model_dir = model_path;
    impl_->init_metal();

    std::ifstream cf(model_path + "/config.json");
    if (!cf) throw std::runtime_error("Failed to open DeepSeek-V4.1 config.json in " + model_path);
    std::string cfg_text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    cfg = DeepSeekConfig::from_hf_json(json::parse(cfg_text));
    uint64_t fp = ds_cold_moe_fnv1a(cfg_text.data(), cfg_text.size());
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path idx_p = fs::path(model_path) / "model.safetensors.index.json";
        if (fs::is_regular_file(idx_p, ec)) {
            std::ifstream idx_f(idx_p);
            std::string idx_text((std::istreambuf_iterator<char>(idx_f)), std::istreambuf_iterator<char>());
            fp = ds_cold_moe_fnv1a(idx_text.data(), idx_text.size(), fp);
        }
        struct ShardSig {
            std::string name;
            uint64_t sz;
            uint64_t mtime;
        };
        std::vector<ShardSig> shard_sig;
        for (const auto& ent : fs::directory_iterator(model_path, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            auto fn = ent.path().filename().string();
            if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                uint64_t sz = (uint64_t)ent.file_size(ec);
                auto mt = ent.last_write_time(ec);
                uint64_t mtime = ec ? 0ull : (uint64_t)mt.time_since_epoch().count();
                shard_sig.push_back({fn, sz, mtime});
            }
        }
        std::sort(shard_sig.begin(), shard_sig.end(), [](const ShardSig& a, const ShardSig& b) {
            return a.name < b.name;
        });
        for (const auto& s : shard_sig) {
            fp = ds_cold_moe_fnv1a(s.name.data(), s.name.size(), fp);
            fp = ds_cold_moe_fnv1a(&s.sz, sizeof(s.sz), fp);
            fp = ds_cold_moe_fnv1a(&s.mtime, sizeof(s.mtime), fp);
        }
    }

    ShardedSafetensors st;
    st.open_dir(model_path);

    const std::string engram_src = engram_path.empty() ? model_path : engram_path;
    fp = ds_cold_moe_fnv1a(engram_src.data(), engram_src.size(), fp);
    {
        std::error_code ec;
        bool meta_ok = false;
        if (std::filesystem::is_directory(engram_src, ec)) {
            meta_ok = cfg.load_engram_meta_from_dir(engram_src, model_path);
            if (meta_ok) {
                engram.open(engram_src, 8192);
                impl_->has_engram = engram.is_open();
            }
        } else if (std::filesystem::is_regular_file(engram_src, ec)) {
            engram.open(engram_src, 8192);
            meta_ok = engram.is_open() && cfg.load_engram_meta_from_gguf(engram.gguf());
            impl_->has_engram = meta_ok;
        }
    }
    const uint8_t engram_flag = impl_->has_engram ? 1u : 0u;
    fp = ds_cold_moe_fnv1a(&engram_flag, sizeof(engram_flag), fp);
    if (impl_->has_engram && !cfg.ple_layers.empty()) {
        fp = ds_cold_moe_fnv1a(cfg.ple_layers.data(), cfg.ple_layers.size() * sizeof(int), fp);
    }
    fp = ds_cold_moe_fnv1a(&router_top_p, sizeof(router_top_p), fp);
    fp = ds_cold_moe_fnv1a(&router_min_k, sizeof(router_min_k), fp);
    impl_->model_fingerprint = fp;

    impl_->last_kv_src_layer = -1;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.compress_ratio_for(l) > 0 && cfg.kv_src[(size_t)l] == l) {
            impl_->last_kv_src_layer = std::max(impl_->last_kv_src_layer, l);
        }
    }

    const std::string emb_name = st.has("embed.weight") ? "embed.weight" : "embed_tokens.weight";
    auto emb_wb = impl_->load_st_dense(st, emb_name);
    impl_->embed_tokens = emb_wb.buf;
    impl_->output_norm = impl_->load_st_f32(st, "norm.weight");
    impl_->lm_head = impl_->load_st_exl3_or_dense(st, "head");

    if (cold_moe.enabled()) {
        std::vector<uint64_t> counts;
        std::string err;
        if (!cold_moe.hot_experts_path.empty()) {
            load_ds_expert_profile(cold_moe.hot_experts_path, cfg.num_hidden_layers, cfg.n_routed_experts, counts, err);
        }
        impl_->cold_plan = DsColdMoePlan::build(
            cfg.num_hidden_layers, (uint32_t)cfg.n_routed_experts, cold_moe.cold_pct, false,
            counts.empty() ? nullptr : &counts);
        if (cold_moe.cache_mb > 0) {
            size_t est_exp_bytes = 3ull * (size_t)cfg.hidden_size * (size_t)cfg.expert_intermediate_size + 65536ull;
            size_t budget_bytes = (size_t)cold_moe.cache_mb * 1024ull * 1024ull;
            impl_->cold_lru_cap = std::max<size_t>(1u, budget_bytes / std::max<size_t>(1u, est_exp_bytes));
        }
    }

    DsColdMoeStoreWriter cold_writer;
    std::string cold_path;
    bool cold_need_write = false;
    if (impl_->cold_plan.active()) {
        std::string dir = ds_cold_moe_resolve_dir(cold_moe, rank_cache_dir);
        cold_path = ds_cold_moe_file_path(dir, 0u, impl_->cold_plan.fingerprint);
        std::string verr;
        if (impl_->cold_reader.open_and_validate(cold_path, 1u, 0u, impl_->cold_plan, impl_->model_fingerprint, verr)) {
            fprintf(stderr, "[warpgrid-ds-metal] Reusing validated Cold-MoE NVMe store: %s (%zu records)\n",
                    cold_path.c_str(), impl_->cold_reader.num_records());
        } else {
            cold_need_write = true;
            std::string err;
            uint64_t max_rec = 0;
            for (const auto& lp : impl_->cold_plan.layers) max_rec += lp.n_cold;
            if (!cold_writer.begin(cold_path, 1u, 0u, impl_->cold_plan, impl_->model_fingerprint, max_rec, err)) {
                throw std::runtime_error("Cold-MoE NVMe writer begin failed: " + err);
            }
        }
    }

    impl_->layers.resize((size_t)cfg.num_hidden_layers);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = impl_->layers[(size_t)l];
        std::string p = "layers." + std::to_string(l) + ".";
        int ratio = cfg.compress_ratio_for(l);

        lw.attn_norm = impl_->load_st_f32(st, p + "attn_norm.weight");
        lw.attn_sinks = impl_->load_st_f32(st, p + "attn.attn_sink");
        lw.wq_a = impl_->load_st_exl3_or_dense(st, p + "attn.wq_a");
        lw.attn_q_a_norm = impl_->load_st_f32(st, p + "attn.q_norm.weight");
        lw.wq_b = impl_->load_st_exl3_or_dense(st, p + "attn.wq_b");
        lw.wkv = impl_->load_st_exl3_or_dense(st, p + "attn.wkv");
        lw.attn_kv_norm = impl_->load_st_f32(st, p + "attn.kv_norm.weight");

        std::vector<uint32_t> o_ids((size_t)std::max(1, cfg.o_group_count));
        for (uint32_t g = 0; g < (uint32_t)o_ids.size(); ++g) o_ids[g] = g;
        lw.wo_a = impl_->load_st_exl3_groups(st, p + "attn.wo_a.slice.", "", o_ids);
        lw.wo_b = impl_->load_st_exl3_or_dense(st, p + "attn.wo_b");

        lw.hc_attn_fn = impl_->load_st_dense(st, p + "hc_attn_fn");
        lw.hc_attn_base = impl_->load_st_f32(st, p + "hc_attn_base");
        lw.hc_attn_scale = impl_->load_st_f32(st, p + "hc_attn_scale");
        lw.hc_ffn_fn = impl_->load_st_dense(st, p + "hc_ffn_fn");
        lw.hc_ffn_base = impl_->load_st_f32(st, p + "hc_ffn_base");
        lw.hc_ffn_scale = impl_->load_st_f32(st, p + "hc_ffn_scale");

        if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
            lw.comp_wkv = impl_->load_st_exl3_or_dense(st, p + "attn.compressor.wkv");
            lw.comp_norm = impl_->load_st_f32(st, p + "attn.compressor.norm.weight");
            if (ratio > 1) lw.comp_wgate = impl_->load_st_exl3_or_dense(st, p + "attn.compressor.wgate");
            lw.idx_k = impl_->load_st_exl3_or_dense(st, p + "attn.indexer.wk");
            lw.idx_k_norm = impl_->load_st_f32(st, p + "attn.indexer.k_norm.weight");
        }
        if (ratio > 0 && cfg.topk_src[(size_t)l] == l) {
            lw.idx_q_b = impl_->load_st_exl3_or_dense(st, p + "attn.indexer.wq_b");
            lw.idx_proj = impl_->load_st_dense(st, p + "attn.indexer.weights_proj.weight");
        }
        if (cfg.engram_index(l) >= 0 && impl_->has_engram) {
            lw.engram_kv = impl_->load_st_exl3_or_dense(st, p + "engram.wkv");
            lw.engram_gate = impl_->load_st_engram_gate(st, p + "engram.k_weight", p + "engram.q_weight");
        }

        lw.ffn_norm = impl_->load_st_f32(st, p + "ffn_norm.weight");
        lw.router = impl_->load_st_dense(st, p + "ffn.gate.weight");
        lw.router_bias = impl_->load_st_f32(st, p + "ffn.gate.bias");
        lw.ffn_gate_shexp = impl_->load_st_exl3_or_dense(st, p + "ffn.shared_experts.w1");
        lw.ffn_up_shexp = impl_->load_st_exl3_or_dense(st, p + "ffn.shared_experts.w3");
        lw.ffn_down_shexp = impl_->load_st_exl3_or_dense(st, p + "ffn.shared_experts.w2");

        if (impl_->cold_plan.active()) {
            const auto& lp = impl_->cold_plan.layers[(size_t)l];
            lw.ffn_gate_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w1", lp.hot_orig);
            lw.ffn_up_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w3", lp.hot_orig);
            lw.ffn_down_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w2", lp.hot_orig);

            if (cold_need_write) {
                for (uint32_t eid : lp.cold_orig) {
                std::string pg = p + "ffn.experts." + std::to_string(eid);
                auto read_one = [&](const std::string& sub, std::vector<uint8_t>& t,
                                    std::vector<uint8_t>& suh, std::vector<uint8_t>& svh,
                                    uint32_t& rows, uint32_t& cols, uint32_t& bx2) {
                    const auto& mt = st.info(sub + ".trellis");
                    rows = (uint32_t)(mt.shape[1] * 16);
                    cols = (uint32_t)(mt.shape[0] * 16);
                    bx2 = exl3_bits_x2_from_trellis_dim2(mt.shape[2], sub);
                    t.resize(exl3_matrix_trellis_bytes(rows, cols, bx2));
                    st.read_into(sub + ".trellis", t.data(), t.size());
                    suh.resize((size_t)cols * sizeof(uint16_t));
                    st.read_into(sub + ".suh", suh.data(), suh.size());
                    svh.resize((size_t)rows * sizeof(uint16_t));
                    st.read_into(sub + ".svh", svh.data(), svh.size());
                };
                std::vector<uint8_t> gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv;
                uint32_t gr = 0, gc = 0, gbx2 = 0, ur = 0, uc = 0, ubx2 = 0, dr = 0, dc = 0, dbx2 = 0;
                read_one(pg + ".w1", gt, gsu, gsv, gr, gc, gbx2);
                read_one(pg + ".w3", ut, usu, usv, ur, uc, ubx2);
                read_one(pg + ".w2", dt, dsu, dsv, dr, dc, dbx2);
                DsColdMoeRecord rec;
                rec.layer = (uint32_t)l;
                rec.orig_expert_id = eid;
                rec.gate_bits = gbx2;
                rec.up_bits = ubx2;
                rec.down_bits = dbx2;
                rec.gate_rows = gr;
                rec.gate_cols = gc;
                rec.down_rows = dr;
                rec.down_cols = dc;
                rec.gate_t_bytes = (uint32_t)gt.size();
                rec.suh_gate_bytes = (uint32_t)gsu.size();
                rec.svh_gate_bytes = (uint32_t)gsv.size();
                rec.up_t_bytes = (uint32_t)ut.size();
                rec.suh_up_bytes = (uint32_t)usu.size();
                rec.svh_up_bytes = (uint32_t)usv.size();
                rec.down_t_bytes = (uint32_t)dt.size();
                rec.suh_down_bytes = (uint32_t)dsu.size();
                rec.svh_down_bytes = (uint32_t)dsv.size();
                std::vector<uint8_t> packed;
                packed.reserve((size_t)rec.expected_total_bytes());
                auto push = [&](const std::vector<uint8_t>& v) { packed.insert(packed.end(), v.begin(), v.end()); };
                push(gt); push(gsu); push(gsv);
                push(ut); push(usu); push(usv);
                push(dt); push(dsu); push(dsv);
                std::string err;
                    if (!cold_writer.append_expert(rec, packed.data(), err)) {
                        throw std::runtime_error("Cold-MoE append failed: " + err);
                    }
                }
            }
        } else {
            std::vector<uint32_t> all_ids((size_t)cfg.n_routed_experts);
            for (uint32_t e = 0; e < (uint32_t)cfg.n_routed_experts; ++e) all_ids[e] = e;
            lw.ffn_gate_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w1", all_ids);
            lw.ffn_up_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w3", all_ids);
            lw.ffn_down_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w2", all_ids);
        }
        st.evict_all_pages();
        if (((l + 1) % 10 == 0) || (l + 1 == cfg.num_hidden_layers)) {
            fprintf(stderr, "[warpgrid-ds-metal] loaded layer %d/%d (experts=%d, hot=%u)\n",
                    l + 1, cfg.num_hidden_layers, cfg.n_routed_experts, lw.ffn_gate_exps.e_count);
        }
    }

    if (impl_->cold_plan.active() && cold_need_write) {
        std::string err;
        uint64_t cold_bytes = 0;
        if (!cold_writer.finalize(err, &cold_bytes)) {
            throw std::runtime_error("Cold-MoE finalize failed: " + err);
        }
        if (!impl_->cold_reader.open_and_validate(cold_path, 1u, 0u, impl_->cold_plan, impl_->model_fingerprint, err)) {
            throw std::runtime_error("Cold-MoE validate failed: " + err);
        }
        fprintf(stderr, "[warpgrid-ds-metal] wrote %.2f GiB Cold-MoE NVMe store to %s (%zu records)\n",
                (double)cold_bytes / (1024.0 * 1024.0 * 1024.0), cold_path.c_str(), impl_->cold_reader.num_records());
    }

    if (draft_k > 0 && st.has("mtp.0.main_proj.trellis")) {
        impl_->dspark.main_proj = impl_->load_st_exl3(st, "mtp.0.main_proj");
        if (st.has("mtp.0.main_norm.weight")) impl_->dspark.norm_w = impl_->load_st_f32(st, "mtp.0.main_norm.weight");
        else if (st.has("mtp.0.norm.weight")) impl_->dspark.norm_w = impl_->load_st_f32(st, "mtp.0.norm.weight");
        impl_->dspark.slot_last_hidden.assign((size_t)max_slots, {});
        impl_->dspark.loaded = true;
    }

    size_t T_cap = (size_t)std::max(max_batch_tokens, 64);
    impl_->b_toks_cap = T_cap;
    impl_->kv_ring_cap = (uint32_t)(T_cap + (size_t)std::max(cfg.sliding_window, 128) + 64u);
    impl_->comp_raw_cap = (uint32_t)(T_cap + 64u);
    impl_->slot_kv.resize((size_t)max_slots);
    impl_->slot_tok_history.resize((size_t)max_slots);
    impl_->slot_pos.assign((size_t)max_slots, 0);
    for (int s = 0; s < max_slots; ++s) {
        impl_->slot_kv[(size_t)s].resize((size_t)cfg.num_hidden_layers);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            auto& kv = impl_->slot_kv[(size_t)s][(size_t)l];
            kv.kv_cache = impl_->alloc_buf((size_t)impl_->kv_ring_cap * (size_t)cfg.head_dim * sizeof(uint16_t));
            int ratio = cfg.compress_ratio_for(l);
            if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                kv.max_comp = (uint32_t)(max_seq_len / ratio + 16);
                kv.comp_raw_kv = impl_->alloc_buf((size_t)impl_->comp_raw_cap * (size_t)cfg.head_dim * sizeof(float));
                if (ratio > 1) {
                    kv.comp_raw_score = impl_->alloc_buf((size_t)impl_->comp_raw_cap * (size_t)cfg.head_dim * sizeof(float));
                }
                kv.comp_kv = impl_->alloc_buf((size_t)kv.max_comp * (size_t)cfg.head_dim * sizeof(uint16_t));
                kv.comp_ik = impl_->alloc_buf((size_t)kv.max_comp * (size_t)cfg.index_head_dim * sizeof(uint16_t));
            }
            if (ratio > 0 && cfg.topk_src[(size_t)l] == l) {
                kv.topk_sel = impl_->alloc_buf(T_cap * (size_t)std::max(1, cfg.index_topk) * sizeof(int32_t));
            }
        }
    }

    size_t D = (size_t)cfg.hidden_size;
    size_t hc = (size_t)cfg.hc_mult;
    size_t top_k = (size_t)cfg.num_experts_per_tok;
    size_t inter = (size_t)std::max(cfg.expert_intermediate_size, cfg.ffn_intermediate_size);
    size_t q_dim = (size_t)cfg.num_attention_heads * (size_t)cfg.head_dim;
    size_t max_xh = std::max({T_cap * D, T_cap * top_k * std::max(D, inter), T_cap * q_dim});

    impl_->b_toks = impl_->alloc_buf(T_cap * sizeof(int32_t));
    impl_->b_hidden = impl_->alloc_buf(T_cap * D * sizeof(float));
    impl_->b_norm = impl_->alloc_buf(T_cap * D * sizeof(float));
    impl_->b_streams_a = impl_->alloc_buf(T_cap * hc * D * sizeof(uint16_t));
    impl_->b_streams_b = impl_->alloc_buf(T_cap * hc * D * sizeof(uint16_t));
    impl_->b_inv_rms = impl_->alloc_buf(T_cap * sizeof(float));
    impl_->b_hc_raw = impl_->alloc_buf(T_cap * (2 + hc) * hc * sizeof(float));
    impl_->b_hc_pre_attn = impl_->alloc_buf(T_cap * hc * sizeof(float));
    impl_->b_hc_pre_ffn = impl_->alloc_buf(T_cap * hc * sizeof(float));
    impl_->b_hc_post = impl_->alloc_buf(T_cap * hc * sizeof(float));
    impl_->b_hc_comb = impl_->alloc_buf(T_cap * hc * hc * sizeof(float));
    impl_->b_qr = impl_->alloc_buf(T_cap * (size_t)cfg.q_lora_rank * sizeof(float));
    impl_->b_qr_norm = impl_->alloc_buf(T_cap * (size_t)cfg.q_lora_rank * sizeof(float));
    impl_->b_q = impl_->alloc_buf(T_cap * q_dim * sizeof(float));
    impl_->b_kv = impl_->alloc_buf(T_cap * (size_t)cfg.head_dim * sizeof(float));
    impl_->b_attn_out = impl_->alloc_buf(T_cap * q_dim * sizeof(float));
    impl_->b_oa = impl_->alloc_buf(T_cap * (size_t)std::max(1, cfg.o_group_count) * (size_t)cfg.o_lora_rank * sizeof(float));
    impl_->b_sub_out = impl_->alloc_buf(T_cap * D * sizeof(float));
    impl_->b_exl3_xh = impl_->alloc_buf(max_xh * sizeof(uint16_t));
    impl_->b_exl3_yh = impl_->alloc_buf(std::max((size_t)32u * (size_t)cfg.vocab_size, max_xh) * sizeof(float));
    impl_->b_router_logits = impl_->alloc_buf(T_cap * (size_t)cfg.n_routed_experts * sizeof(float));
    impl_->b_topk_ids = impl_->alloc_buf(T_cap * top_k * sizeof(int32_t));
    impl_->b_topk_w = impl_->alloc_buf(T_cap * top_k * sizeof(float));
    impl_->b_ffn_gate = impl_->alloc_buf(T_cap * top_k * inter * sizeof(float));
    impl_->b_ffn_up = impl_->alloc_buf(T_cap * top_k * inter * sizeof(float));
    impl_->b_ffn_act = impl_->alloc_buf(T_cap * top_k * inter * sizeof(float));
    impl_->b_moe_down_tmp = impl_->alloc_buf(T_cap * top_k * D * sizeof(float));
    impl_->b_comp_tmp_kv = impl_->alloc_buf(T_cap * (size_t)cfg.head_dim * sizeof(float));
    impl_->b_comp_tmp_score = impl_->alloc_buf(T_cap * (size_t)cfg.head_dim * sizeof(float));
    impl_->b_comp_new_kv = impl_->alloc_buf(T_cap * (size_t)cfg.head_dim * sizeof(float));
    impl_->b_idx_k_tmp = impl_->alloc_buf(T_cap * (size_t)cfg.index_head_dim * sizeof(float));
    impl_->b_comp_new_ik = impl_->alloc_buf(T_cap * (size_t)cfg.index_head_dim * sizeof(float));
    impl_->b_idx_q = impl_->alloc_buf(T_cap * (size_t)cfg.index_head_count * (size_t)cfg.index_head_dim * sizeof(float));
    impl_->b_idx_w = impl_->alloc_buf(T_cap * (size_t)cfg.index_head_count * sizeof(float));
    impl_->b_idx_scores = impl_->alloc_buf(T_cap * (size_t)(max_seq_len + 16) * sizeof(float));
    size_t ple_dim = (size_t)std::max(1, cfg.ple_n_heads * cfg.ple_head_dim);
    impl_->b_engram_rows = impl_->alloc_buf(T_cap * ple_dim * sizeof(float));
    impl_->b_engram_kv = impl_->alloc_buf(T_cap * (hc + 1) * D * sizeof(float));
    impl_->b_logits = impl_->alloc_buf((size_t)32u * (size_t)cfg.vocab_size * sizeof(float));
    impl_->b_last_hidden = impl_->alloc_buf(D * sizeof(float));
    impl_->b_last_norm = impl_->alloc_buf(D * sizeof(float));
    impl_->b_argmax_out = impl_->alloc_buf(sizeof(int32_t));
    impl_->b_cold_in = impl_->alloc_buf(T_cap * top_k * D * sizeof(float));
    impl_->b_cold_g = impl_->alloc_buf(T_cap * (size_t)cfg.expert_intermediate_size * sizeof(float));
    impl_->b_cold_u = impl_->alloc_buf(T_cap * (size_t)cfg.expert_intermediate_size * sizeof(float));
    impl_->b_cold_a = impl_->alloc_buf(T_cap * (size_t)cfg.expert_intermediate_size * sizeof(float));
    impl_->b_cold_d = impl_->alloc_buf(T_cap * top_k * D * sizeof(float));
}

void DeepSeekV41Model::run_tp_worker() {}
void DeepSeekV41Model::load_tokenizer(Tokenizer& tok) const {
    tok.load(impl_->model_dir + "/tokenizer.json");
    tok.configure_deepseek_format();
}

void DeepSeekV41Model::reset_cache(int slot_id) {
    if (slot_id < 0 || (size_t)slot_id >= impl_->slot_kv.size()) return;
    impl_->slot_tok_history[(size_t)slot_id].clear();
    impl_->slot_pos[(size_t)slot_id] = 0;
    for (auto& kv : impl_->slot_kv[(size_t)slot_id]) {
        if (kv.kv_cache != nil) std::memset(kv.kv_cache.contents, 0, kv.kv_cache.length);
        if (kv.comp_raw_kv != nil) std::memset(kv.comp_raw_kv.contents, 0, kv.comp_raw_kv.length);
        if (kv.comp_raw_score != nil) std::memset(kv.comp_raw_score.contents, 0, kv.comp_raw_score.length);
        if (kv.comp_kv != nil) std::memset(kv.comp_kv.contents, 0, kv.comp_kv.length);
        if (kv.comp_ik != nil) std::memset(kv.comp_ik.contents, 0, kv.comp_ik.length);
    }
    reset_dspark_cache(slot_id);
}

void DeepSeekV41Model::set_slot_block_table(int, const int32_t*, int) {}
void DeepSeekV41Model::save_boundary_snapshot(int, int) {}
void DeepSeekV41Model::restore_boundary_snapshot(int, int) {}

void DeepSeekV41Model::reset_dspark_cache(int slot_id) {
    if (slot_id >= 0 && (size_t)slot_id < impl_->dspark.slot_last_hidden.size()) {
        impl_->dspark.slot_last_hidden[(size_t)slot_id].clear();
    }
}

ModelBackend::SlotPrefixCacheInfo DeepSeekV41Model::slot_prefix_cache_info() const {
    SlotPrefixCacheInfo info;
    info.enabled = true;
    info.kv_ring_cap = (int)impl_->kv_ring_cap;
    info.sliding_window = cfg.sliding_window;
    int max_ratio = 1;
    for (int r : cfg.compress_ratios) max_ratio = std::max(max_ratio, r);
    info.comp_ratio_align = max_ratio;
    return info;
}

bool DeepSeekV41Model::supports_slot_state_spill() const { return true; }

uint64_t DeepSeekV41Model::slot_state_fingerprint() const {
    return impl_->model_fingerprint ^ ((uint64_t)cfg.n_routed_experts << 17) ^ 0x4D4554414C3431ULL;
}

void DeepSeekV41Model::fill_cold_moe_metrics(ColdMoeMetrics& cm) const {
    cm.available = true;
    cm.active = impl_->cold_plan.active();
    cm.metal_hits = impl_->cold_hits;
    cm.metal_misses = impl_->cold_misses;
    cm.nvme_bytes_read = impl_->cold_nvme_bytes;
}

void DeepSeekV41Model::fill_cache_storage_metrics(CacheStorageMetrics&) const {}

RuntimeProfile DeepSeekV41Model::runtime_profile() const {
    RuntimeProfile rp;
    rp.gpu_name = impl_->dev ? impl_->dev.name.UTF8String : "Apple Metal";
    rp.weight_format = "EXL3";
    rp.kv_format = "FP16";
    rp.unified_memory = true;
    rp.total_experts = cfg.n_routed_experts;
    return rp;
}

bool DeepSeekV41Model::export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) {
    if (slot_id < 0 || (size_t)slot_id >= impl_->slot_kv.size() || valid_len < 0) return false;
    out.clear();
    auto append = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    uint32_t magic = 0x57474D54u;
    uint32_t n_layers = (uint32_t)impl_->slot_kv[(size_t)slot_id].size();
    uint32_t vlen = (uint32_t)valid_len;
    append(&magic, sizeof(magic));
    append(&n_layers, sizeof(n_layers));
    append(&vlen, sizeof(vlen));
    const auto& hist = impl_->slot_tok_history[(size_t)slot_id];
    uint32_t hlen = (uint32_t)std::min<size_t>(hist.size(), (size_t)valid_len);
    append(&hlen, sizeof(hlen));
    if (hlen > 0) append(hist.data(), (size_t)hlen * sizeof(int32_t));
    for (uint32_t l = 0; l < n_layers; ++l) {
        const auto& kv = impl_->slot_kv[(size_t)slot_id][l];
        uint32_t kv_bytes = (uint32_t)kv.kv_cache.length;
        append(&kv_bytes, sizeof(kv_bytes));
        append(kv.kv_cache.contents, kv_bytes);
        uint32_t rkv_bytes = kv.comp_raw_kv != nil ? (uint32_t)kv.comp_raw_kv.length : 0u;
        append(&rkv_bytes, sizeof(rkv_bytes));
        if (rkv_bytes > 0) append(kv.comp_raw_kv.contents, rkv_bytes);
        uint32_t rsc_bytes = kv.comp_raw_score != nil ? (uint32_t)kv.comp_raw_score.length : 0u;
        append(&rsc_bytes, sizeof(rsc_bytes));
        if (rsc_bytes > 0) append(kv.comp_raw_score.contents, rsc_bytes);
        uint32_t c_bytes = kv.comp_kv != nil ? (uint32_t)kv.comp_kv.length : 0u;
        append(&c_bytes, sizeof(c_bytes));
        if (c_bytes > 0) append(kv.comp_kv.contents, c_bytes);
        uint32_t ik_bytes = kv.comp_ik != nil ? (uint32_t)kv.comp_ik.length : 0u;
        append(&ik_bytes, sizeof(ik_bytes));
        if (ik_bytes > 0) append(kv.comp_ik.contents, ik_bytes);
    }
    return true;
}

bool DeepSeekV41Model::import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) {
    if (slot_id < 0 || (size_t)slot_id >= impl_->slot_kv.size()) return false;
    size_t pos = 0;
    auto read = [&](void* dst, size_t n) -> bool {
        if (pos + n > in.size()) return false;
        std::memcpy(dst, in.data() + pos, n);
        pos += n;
        return true;
    };
    uint32_t magic = 0, n_layers = 0, vlen = 0, hlen = 0;
    if (!read(&magic, sizeof(magic)) || magic != 0x57474D54u) return false;
    if (!read(&n_layers, sizeof(n_layers)) || n_layers != (uint32_t)impl_->slot_kv[(size_t)slot_id].size()) return false;
    if (!read(&vlen, sizeof(vlen)) || (int)vlen != valid_len) return false;
    if (!read(&hlen, sizeof(hlen))) return false;
    auto& hist = impl_->slot_tok_history[(size_t)slot_id];
    hist.resize(hlen);
    if (hlen > 0 && !read(hist.data(), (size_t)hlen * sizeof(int32_t))) return false;
    impl_->slot_pos[(size_t)slot_id] = valid_len;
    for (uint32_t l = 0; l < n_layers; ++l) {
        auto& kv = impl_->slot_kv[(size_t)slot_id][l];
        uint32_t kv_bytes = 0, rkv_bytes = 0, rsc_bytes = 0, c_bytes = 0, ik_bytes = 0;
        if (!read(&kv_bytes, sizeof(kv_bytes)) || kv_bytes != (uint32_t)kv.kv_cache.length) return false;
        if (!read(kv.kv_cache.contents, kv_bytes)) return false;
        if (!read(&rkv_bytes, sizeof(rkv_bytes))) return false;
        if (rkv_bytes > 0) {
            if (kv.comp_raw_kv == nil || rkv_bytes != (uint32_t)kv.comp_raw_kv.length) return false;
            if (!read(kv.comp_raw_kv.contents, rkv_bytes)) return false;
        }
        if (!read(&rsc_bytes, sizeof(rsc_bytes))) return false;
        if (rsc_bytes > 0) {
            if (kv.comp_raw_score == nil || rsc_bytes != (uint32_t)kv.comp_raw_score.length) return false;
            if (!read(kv.comp_raw_score.contents, rsc_bytes)) return false;
        }
        if (!read(&c_bytes, sizeof(c_bytes))) return false;
        if (c_bytes > 0) {
            if (kv.comp_kv == nil || c_bytes != (uint32_t)kv.comp_kv.length) return false;
            if (!read(kv.comp_kv.contents, c_bytes)) return false;
        }
        if (!read(&ik_bytes, sizeof(ik_bytes))) return false;
        if (ik_bytes > 0) {
            if (kv.comp_ik == nil || ik_bytes != (uint32_t)kv.comp_ik.length) return false;
            if (!read(kv.comp_ik.contents, ik_bytes)) return false;
        }
    }
    return true;
}

void DeepSeekV41Model::forward_logits(const int32_t* h_tokens, int T, int start_pos,
                                      std::vector<float>& h_logits, int slot_id) {
    int cap = (int)impl_->b_toks_cap;
    int off = 0;
    while (off < T) {
        int chunk = std::min(cap, T - off);
        bool is_last = (off + chunk == T);
        impl_->run_forward_internal(*this, h_tokens + off, chunk, start_pos + off, slot_id, is_last, false);
        off += chunk;
    }
    h_logits.resize((size_t)cfg.vocab_size);
    const float* last_row = static_cast<const float*>(impl_->b_logits.contents);
    std::memcpy(h_logits.data(), last_row, (size_t)cfg.vocab_size * sizeof(float));
}

int32_t DeepSeekV41Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    int cap = (int)impl_->b_toks_cap;
    int off = 0;
    bool was_enc_only = false;
    while (off < T) {
        int chunk = std::min(cap, T - off);
        bool is_last = (off + chunk == T);
        was_enc_only = impl_->run_forward_internal(*this, h_tokens + off, chunk, start_pos + off, slot_id, is_last, false);
        off += chunk;
    }
    if (was_enc_only || T <= 0) return 0;
    const float* last_row = static_cast<const float*>(impl_->b_logits.contents);
    int32_t best = 0;
    float bv = last_row[0];
    for (int i = 1; i < cfg.vocab_size; ++i) {
        if (last_row[i] > bv) { bv = last_row[i]; best = i; }
    }
    return best;
}

int DeepSeekV41Model::exact_decoder_suffix_min_rows() const {
    int first_dec = std::max(cfg.encoder_layers, impl_->last_kv_src_layer + 1);
    int skipped = std::max(0, cfg.num_hidden_layers - first_dec);
    if (skipped <= 0) return 0;
    return cfg.sliding_window + skipped * std::max(0, cfg.sliding_window - 1);
}

void DeepSeekV41Model::set_prefill_decoder_suffix(bool encoder_only, int suffix_origin) {
    impl_->prefill_encoder_only = encoder_only;
    impl_->prefill_suffix_origin = suffix_origin;
}

void DeepSeekV41Model::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    impl_->run_forward_internal(*this, h_tokens, T, start_pos, 0, true, true);
    const float* lp = static_cast<const float*>(impl_->b_logits.contents);
    for (int t = 0; t < T; ++t) {
        const float* row = lp + (size_t)t * (size_t)cfg.vocab_size;
        int32_t best = 0;
        float bv = row[0];
        for (int i = 1; i < cfg.vocab_size; ++i) {
            if (row[i] > bv) { bv = row[i]; best = i; }
        }
        h_out_tokens[t] = best;
    }
}

void DeepSeekV41Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        impl_->run_forward_internal(*this, h_tokens + (size_t)b * L, L, h_positions[b], h_slots[b], true, true);
        const float* lp = static_cast<const float*>(impl_->b_logits.contents);
        for (int t = 0; t < L; ++t) {
            const float* row = lp + (size_t)t * (size_t)cfg.vocab_size;
            int32_t best = 0;
            float bv = row[0];
            for (int i = 1; i < cfg.vocab_size; ++i) {
                if (row[i] > bv) { bv = row[i]; best = i; }
            }
            h_out_tokens[(size_t)b * L + t] = best;
        }
    }
}

void DeepSeekV41Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(&h_tokens[b], 1, h_positions[b], h_slots[b]);
    }
}

bool DeepSeekV41Model::forward_batch_prefill_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int n_reqs, int32_t* h_out_tokens) {
    int off = 0;
    for (int r = 0; r < n_reqs; ++r) {
        h_out_tokens[r] = forward_and_greedy(h_tokens + off, h_lens[r], h_positions[r], h_slots[r]);
        off += h_lens[r];
    }
    return true;
}

void DeepSeekV41Model::commit_dspark_context(int, int, int, int) {}

void DeepSeekV41Model::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft,
                                    int32_t* h_out_drafts, int slot_id) {
    if (!impl_->dspark.loaded || num_draft <= 0) {
        for (int i = 0; i < num_draft; ++i) h_out_drafts[i] = anchor_tok;
        return;
    }
    int32_t cur = anchor_tok;
    for (int i = 0; i < num_draft; ++i) {
        cur = forward_and_greedy(&cur, 1, anchor_pos + i, slot_id);
        h_out_drafts[i] = cur;
    }
}

int DeepSeekV41Model::draft_tokens_adaptive(int32_t anchor_tok, int anchor_pos, int max_draft,
                                            int32_t* h_out_drafts, int slot_id) {
    if (!impl_->dspark.loaded || max_draft <= 0) return 0;
    draft_tokens(anchor_tok, anchor_pos, max_draft, h_out_drafts, slot_id);
    return max_draft;
}

SpecVerifyResult DeepSeekV41Model::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const std::vector<std::vector<std::pair<double, int32_t>>>*,
    int slot_id, int top_k) {
    SpecVerifyResult res;
    impl_->run_forward_internal(*this, h_tokens, T, start_pos, slot_id, true, true);
    const float* lp = static_cast<const float*>(impl_->b_logits.contents);
    std::vector<float> row((size_t)cfg.vocab_size);
    int acc = 0;
    int32_t next_tok = 0;
    for (int t = 0; t < T; ++t) {
        std::memcpy(row.data(), lp + (size_t)t * (size_t)cfg.vocab_size, (size_t)cfg.vocab_size * sizeof(float));
        int32_t tok = (temp <= 0.0f)
            ? (int32_t)(std::max_element(row.begin(), row.end()) - row.begin())
            : sample_token(row.data(), cfg.vocab_size, temp, top_p, rng, 0.0f, -1, 0.0f, top_k);
        next_tok = tok;
        if (t + 1 < T && tok == h_tokens[t + 1]) {
            ++acc;
        } else {
            break;
        }
    }
    res.accepted = acc;
    res.next_token = next_tok;
    return res;
}

void DeepSeekV41Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    SpecVerifyResult* h_out_results, const int* top_ks) {
    for (int b = 0; b < B; ++b) {
        h_out_results[b] = forward_verify_sampled(
            h_tokens + (size_t)b * L, L, h_positions[b], temps[b], top_ps[b], *rngs[b],
            draft_dists ? draft_dists[b] : nullptr, h_slots[b], top_ks ? top_ks[b] : 0);
    }
}

void DeepSeekV41Model::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, const float* temps, const float* top_ps, std::mt19937* const* rngs,
    int32_t* h_out_tokens, const int* top_ks) {
    std::vector<float> logits;
    for (int b = 0; b < B; ++b) {
        forward_logits(&h_tokens[b], 1, h_positions[b], logits, h_slots[b]);
        int k = top_ks ? top_ks[b] : 0;
        h_out_tokens[b] = (temps[b] <= 0.0f)
            ? (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin())
            : sample_token(logits.data(), cfg.vocab_size, temps[b], top_ps[b], *rngs[b], 0.0f, -1, 0.0f, k);
    }
}

int DeepSeekV41Model::max_dspark_slots() const { return max_slots; }
void DeepSeekV41Model::reset_profile() {}
void DeepSeekV41Model::print_profile() const {}

void DeepSeekV41Model::set_expert_pool(ExpertPoolClient* pool, int deadline_ms) {
    impl_->expert_pool = pool;
    impl_->expert_pool_deadline_ms = (deadline_ms > 0) ? deadline_ms : kExpertPoolDefaultDeadlineMs;
}

std::string DeepSeekV41Model::expert_pool_quant_format() const {
    return "exl3";
}

bool DeepSeekV41Model::eval_routed_experts(
    int layer_idx, int T, int K,
    const uint16_t* act_bf16, const int32_t* ids, const float* weights,
    uint16_t* out_bf16) {
    if (!impl_ || !act_bf16 || !ids || !weights || !out_bf16) return false;
    if (layer_idx < 0 || layer_idx >= static_cast<int>(impl_->layers.size())) return false;
    if (T <= 0 || T > max_batch_tokens || K <= 0 || K != cfg.num_experts_per_tok) return false;
    if (impl_->cold_plan.active()) return false;
    std::lock_guard<std::mutex> lk(impl_->expert_pool_eval_mu);
    const auto& lw = impl_->layers[static_cast<size_t>(layer_idx)];
    const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
    const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
    float* norm_p = static_cast<float*>(impl_->b_norm.contents);
    for (size_t i = 0; i < act_elems; ++i) {
        norm_p[i] = Impl::bf16_to_f32(act_bf16[i]);
    }
    std::memset(impl_->b_sub_out.contents, 0, act_elems * sizeof(float));
    std::memcpy(impl_->b_topk_ids.contents, ids, static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(int32_t));
    std::memcpy(impl_->b_topk_w.contents, weights, static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(float));
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl_->encode_hot_moe_experts(enc, lw, static_cast<uint32_t>(T), D, static_cast<uint32_t>(K), cfg.swiglu_clamp_exp);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    const float* sub_p = static_cast<const float*>(impl_->b_sub_out.contents);
    for (size_t i = 0; i < act_elems; ++i) {
        out_bf16[i] = Impl::f32_to_bf16_rn(sub_p[i]);
    }
    return true;
}

}
