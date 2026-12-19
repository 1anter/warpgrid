#include "models/muse_glimmer/rocm/dflash2.hpp"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ink {

#define MGDF_CHECK_HIP(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        throw std::runtime_error(std::string("MuseGlimmerDF2 HIP error: ") + hipGetErrorString(_e)); \
    } \
} while (0)

#define MGDF_CHECK_HIPBLAS(call) do { \
    hipblasStatus_t _s = (call); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("MuseGlimmerDF2 hipBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

namespace {

std::vector<int32_t> mgdf_build_hot_vocab_map(int vocab_size, int hot_size, int special_start) {
    const int n_hot = std::min(hot_size, vocab_size);
    std::vector<int32_t> ids;
    ids.reserve(n_hot);
    const int sp_lo = std::max(0, std::min(special_start, vocab_size));
    const int n_sp = vocab_size - sp_lo;
    const int n_base = std::max(0, std::min(sp_lo, n_hot - n_sp));
    for (int i = 0; i < n_base; ++i) ids.push_back(i);
    for (int i = sp_lo; i < vocab_size && (int)ids.size() < n_hot; ++i) ids.push_back(i);
    return ids;
}

__device__ __forceinline__ float mgdf_warp_sum(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    return v;
}

__device__ __forceinline__ float mgdf_block_sum(float v, float* smem) {
    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;
    const int nw = blockDim.x / warpSize;
    v = mgdf_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = 0.0f;
    if (wid == 0) {
        tot = (lane < nw) ? smem[lane] : 0.0f;
        tot = mgdf_warp_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float2 mgdf_bf16x2_to_f32x2(uint32_t u) {
    const float a = __uint_as_float((u & 0xFFFFu) << 16);
    const float b = __uint_as_float(u & 0xFFFF0000u);
    return make_float2(a, b);
}

__device__ __forceinline__ uint32_t mgdf_f32x2_to_bf16x2(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16) & 1u);
    ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__global__ void mgdf_fill_block_tokens_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    int32_t mask_id,
    int32_t* __restrict__ out_tokens,
    int B) {
    const int i = threadIdx.x;
    if (i < B) {
        out_tokens[i] = (i == 0) ? *d_anchor_tok : mask_id;
    }
}

__global__ void mgdf_concat_taps_kernel(
    const __hip_bfloat16* __restrict__ taps,
    int stride,
    __hip_bfloat16* __restrict__ out,
    int T,
    int D,
    int n_taps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (idx >= n_taps * D || t >= T) return;
    const int tap = idx / D;
    const int d = idx % D;
    out[(size_t)t * (size_t)(n_taps * D) + (size_t)idx] =
        taps[((size_t)tap * (size_t)stride + (size_t)t) * (size_t)D + (size_t)d];
}

__global__ void mgdf_rmsnorm_1centered_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int D,
    float eps) {
    const int row = blockIdx.x;
    const int D8 = D >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)row * (size_t)D);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* y4 = reinterpret_cast<uint4*>(out + (size_t)row * (size_t)D);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 xv = x4[i];
        const float2 f0 = mgdf_bf16x2_to_f32x2(xv.x);
        const float2 f1 = mgdf_bf16x2_to_f32x2(xv.y);
        const float2 f2 = mgdf_bf16x2_to_f32x2(xv.z);
        const float2 f3 = mgdf_bf16x2_to_f32x2(xv.w);
        ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, ss));
        ss = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss));
        ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, ss));
        ss = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss));
    }
    __shared__ float smem[32];
    const float inv = rsqrtf(mgdf_block_sum(ss, smem) / (float)D + eps);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 xv = x4[i];
        const uint4 wv = w4[i];
        const float2 x0 = mgdf_bf16x2_to_f32x2(xv.x);
        const float2 x1 = mgdf_bf16x2_to_f32x2(xv.y);
        const float2 x2 = mgdf_bf16x2_to_f32x2(xv.z);
        const float2 x3 = mgdf_bf16x2_to_f32x2(xv.w);
        const float2 w0 = mgdf_bf16x2_to_f32x2(wv.x);
        const float2 w1 = mgdf_bf16x2_to_f32x2(wv.y);
        const float2 w2 = mgdf_bf16x2_to_f32x2(wv.z);
        const float2 w3 = mgdf_bf16x2_to_f32x2(wv.w);
        y4[i] = make_uint4(
            mgdf_f32x2_to_bf16x2(x0.x * inv * w0.x, x0.y * inv * w0.y),
            mgdf_f32x2_to_bf16x2(x1.x * inv * w1.x, x1.y * inv * w1.y),
            mgdf_f32x2_to_bf16x2(x2.x * inv * w2.x, x2.y * inv * w2.y),
            mgdf_f32x2_to_bf16x2(x3.x * inv * w3.x, x3.y * inv * w3.y));
    }
}

__global__ void mgdf_add_rmsnorm_1centered_kernel(
    __hip_bfloat16* __restrict__ res,
    const __hip_bfloat16* __restrict__ add_src,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int D,
    float eps) {
    const int row = blockIdx.x;
    const int D8 = D >> 3;
    uint4* r4 = reinterpret_cast<uint4*>(res + (size_t)row * (size_t)D);
    const uint4* a4 = reinterpret_cast<const uint4*>(add_src + (size_t)row * (size_t)D);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* y4 = reinterpret_cast<uint4*>(out + (size_t)row * (size_t)D);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 rv = r4[i];
        const uint4 av = a4[i];
        const float2 r0 = mgdf_bf16x2_to_f32x2(rv.x);
        const float2 r1 = mgdf_bf16x2_to_f32x2(rv.y);
        const float2 r2 = mgdf_bf16x2_to_f32x2(rv.z);
        const float2 r3 = mgdf_bf16x2_to_f32x2(rv.w);
        const float2 a0 = mgdf_bf16x2_to_f32x2(av.x);
        const float2 a1 = mgdf_bf16x2_to_f32x2(av.y);
        const float2 a2 = mgdf_bf16x2_to_f32x2(av.z);
        const float2 a3 = mgdf_bf16x2_to_f32x2(av.w);
        const float s0x = r0.x + a0.x, s0y = r0.y + a0.y;
        const float s1x = r1.x + a1.x, s1y = r1.y + a1.y;
        const float s2x = r2.x + a2.x, s2y = r2.y + a2.y;
        const float s3x = r3.x + a3.x, s3y = r3.y + a3.y;
        r4[i] = make_uint4(
            mgdf_f32x2_to_bf16x2(s0x, s0y),
            mgdf_f32x2_to_bf16x2(s1x, s1y),
            mgdf_f32x2_to_bf16x2(s2x, s2y),
            mgdf_f32x2_to_bf16x2(s3x, s3y));
        ss = fmaf(s0x, s0x, fmaf(s0y, s0y, ss));
        ss = fmaf(s1x, s1x, fmaf(s1y, s1y, ss));
        ss = fmaf(s2x, s2x, fmaf(s2y, s2y, ss));
        ss = fmaf(s3x, s3x, fmaf(s3y, s3y, ss));
    }
    __shared__ float smem[32];
    const float inv = rsqrtf(mgdf_block_sum(ss, smem) / (float)D + eps);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 rv = r4[i];
        const uint4 wv = w4[i];
        const float2 x0 = mgdf_bf16x2_to_f32x2(rv.x);
        const float2 x1 = mgdf_bf16x2_to_f32x2(rv.y);
        const float2 x2 = mgdf_bf16x2_to_f32x2(rv.z);
        const float2 x3 = mgdf_bf16x2_to_f32x2(rv.w);
        const float2 w0 = mgdf_bf16x2_to_f32x2(wv.x);
        const float2 w1 = mgdf_bf16x2_to_f32x2(wv.y);
        const float2 w2 = mgdf_bf16x2_to_f32x2(wv.z);
        const float2 w3 = mgdf_bf16x2_to_f32x2(wv.w);
        y4[i] = make_uint4(
            mgdf_f32x2_to_bf16x2(x0.x * inv * w0.x, x0.y * inv * w0.y),
            mgdf_f32x2_to_bf16x2(x1.x * inv * w1.x, x1.y * inv * w1.y),
            mgdf_f32x2_to_bf16x2(x2.x * inv * w2.x, x2.y * inv * w2.y),
            mgdf_f32x2_to_bf16x2(x3.x * inv * w3.x, x3.y * inv * w3.y));
    }
}

__global__ void mgdf_head_norm_rope_kernel(
    __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    int T,
    int H,
    int HD,
    int start_pos,
    const int32_t* __restrict__ d_start_pos,
    float theta,
    float eps) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= T || h >= H || d >= HD) return;
    const int sp = d_start_pos ? *d_start_pos : start_pos;
    __hip_bfloat16* row = x + ((size_t)t * (size_t)H + (size_t)h) * (size_t)HD;
    __shared__ float smem[32];
    __shared__ float buf[128];

    const float v = __bfloat162float(row[d]);
    const float inv = rsqrtf(mgdf_block_sum(v * v, smem) / (float)HD + eps);
    buf[d] = v * inv * __bfloat162float(w[d]);
    __syncthreads();

    const int half = HD >> 1;
    if (d < half) {
        const float freq = powf(theta, -2.0f * (float)d / (float)HD);
        const float ang = (float)(sp + t) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = buf[d];
        const float x1 = buf[d + half];
        row[d] = __float2bfloat16(x0 * c - x1 * s);
        row[d + half] = __float2bfloat16(x1 * c + x0 * s);
    }
}

__global__ void mgdf_store_ring_kv_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    int T,
    int start_pos,
    int cap,
    int kv_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kv_dim) return;
    const int t = idx / kv_dim;
    const int d = idx % kv_dim;
    const int pos = (start_pos + t) % cap;
    k_cache[(size_t)pos * (size_t)kv_dim + (size_t)d] = k_in[idx];
    v_cache[(size_t)pos * (size_t)kv_dim + (size_t)d] = v_in[idx];
}

__global__ void mgdf_gather_rows_u8_kernel(
    const uint8_t* __restrict__ src,
    const int32_t* __restrict__ ids,
    uint8_t* __restrict__ dst,
    int M,
    int row_bytes) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)M * (size_t)row_bytes;
    if (idx >= total) return;
    const size_t row = idx / (size_t)row_bytes;
    const size_t col = idx % (size_t)row_bytes;
    dst[idx] = src[(size_t)ids[row] * (size_t)row_bytes + col];
}

}

MuseGlimmerDFlash2Rocm::~MuseGlimmerDFlash2Rocm() {
    for (auto& arr : draft_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    draft_graphs.clear();
    for (void* p : allocs) {
        if (p) (void)hipFree(p);
    }
    allocs.clear();
}

void* MuseGlimmerDFlash2Rocm::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    MGDF_CHECK_HIP(hipMalloc(&p, std::max<size_t>(bytes, 16u)));
    allocs.push_back(p);
    return p;
}

__hip_bfloat16* MuseGlimmerDFlash2Rocm::load_bf16(const std::string& name) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16") {
        throw std::runtime_error("MuseGlimmerDFlash2Rocm: expected BF16 for " + name + ", got " + info.dtype);
    }
    std::vector<uint8_t> buf(info.nbytes);
    st.read_into(name, buf.data(), buf.size());
    auto* ptr = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(buf.size()));
    MGDF_CHECK_HIP(hipMemcpy(ptr, buf.data(), buf.size(), hipMemcpyHostToDevice));
    return ptr;
}

MuseGlimmerDf2Nvfp4Rocm MuseGlimmerDFlash2Rocm::load_nvfp4(const std::string& prefix, int N, int K) {
    const std::string w_name = prefix + ".weight";
    const std::string sc_name = prefix + ".weight_scale";
    const std::string gs_name = prefix + ".weight_scale_2";
    const auto& wi = st.info(w_name);
    const auto& sci = st.info(sc_name);
    const auto& gsi = st.info(gs_name);
    MuseGlimmerDf2Nvfp4Rocm w;
    w.N = N;
    w.K = K;

    std::vector<uint8_t> hw(wi.nbytes);
    st.read_into(w_name, hw.data(), hw.size());
    w.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(hw.size()));
    MGDF_CHECK_HIP(hipMemcpy(w.fp4, hw.data(), hw.size(), hipMemcpyHostToDevice));

    std::vector<uint8_t> hsc(sci.nbytes);
    st.read_into(sc_name, hsc.data(), hsc.size());
    w.sc = reinterpret_cast<uint8_t*>(gpu_alloc(hsc.size()));
    MGDF_CHECK_HIP(hipMemcpy(w.sc, hsc.data(), hsc.size(), hipMemcpyHostToDevice));

    if (gsi.dtype == "F32") {
        st.read_into(gs_name, &w.global_scale, sizeof(float));
    } else if (gsi.dtype == "BF16") {
        uint16_t u16 = 0;
        st.read_into(gs_name, &u16, sizeof(uint16_t));
        uint32_t bits = (uint32_t)u16 << 16;
        std::memcpy(&w.global_scale, &bits, sizeof(float));
    } else {
        throw std::runtime_error("MuseGlimmerDFlash2Rocm: unsupported weight_scale_2 dtype " + gsi.dtype);
    }
    return w;
}

void MuseGlimmerDFlash2Rocm::nvfp4_linear(
    const __hip_bfloat16* X, const MuseGlimmerDf2Nvfp4Rocm& W, __hip_bfloat16* Y, int M) {
    if (M <= 8) {
        launch_mg_nvfp4_gemv(X, W.fp4, W.sc, W.global_scale, Y, M, W.N, W.K, stream);
        return;
    }
    launch_mg_dequant_nvfp4_to_bf16(W.fp4, W.sc, 1.0f, d_dequant_scratch, W.N, W.K, stream);
    const float alpha = W.global_scale;
    const float beta = 0.0f;
    MGDF_CHECK_HIPBLAS(hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        W.N, M, W.K,
        &alpha,
        d_dequant_scratch, HIP_R_16BF, W.K,
        X, HIP_R_16BF, W.K,
        &beta,
        Y, HIP_R_16BF, W.N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

void MuseGlimmerDFlash2Rocm::bf16_linear(
    const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y, int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    MGDF_CHECK_HIPBLAS(hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        W, HIP_R_16BF, K,
        X, HIP_R_16BF, K,
        &beta,
        Y, HIP_R_16BF, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

void MuseGlimmerDFlash2Rocm::load(
    const std::string& df2_dir,
    const uint8_t* embed_fp4,
    const uint8_t* embed_sc,
    float embed_gscale,
    const uint8_t* lm_head_fp4,
    const uint8_t* lm_head_sc,
    float lm_head_gscale,
    int target_vocab_size,
    float output_mult,
    float logit_softcap,
    float target_eps,
    hipblasHandle_t shared_hipblas,
    hipStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots) {
    target_embed_fp4 = embed_fp4;
    target_embed_sc = embed_sc;
    target_embed_gscale = embed_gscale;
    target_rms_eps = target_eps;
    target_output_mult = output_mult;
    target_logit_softcap = logit_softcap;
    vocab_size = target_vocab_size;
    hipblas = shared_hipblas;
    stream = shared_stream;
    max_slots = std::max(1, n_slots);

    std::ifstream cf(df2_dir + "/config.json");
    if (!cf) throw std::runtime_error("Cannot open MuseGlimmer DFlash2 config.json: " + df2_dir);
    std::stringstream ss;
    ss << cf.rdbuf();
    auto cfg = json::parse(ss.str());

    num_layers = cfg["num_hidden_layers"].as_int(5);
    hidden_size = cfg["hidden_size"].as_int(6656);
    num_heads = cfg["num_attention_heads"].as_int(32);
    num_kv_heads = cfg["num_key_value_heads"].as_int(8);
    head_dim = cfg["head_dim"].as_int(128);
    inter_size = cfg["intermediate_size"].as_int(19968);
    window_size = cfg["sliding_window"].as_int(2048);
    kv_cap = window_size + 8192;
    rms_norm_eps = (float)cfg["rms_norm_eps"].as_double(1e-5);
    if (cfg.contains("rope_parameters") && cfg["rope_parameters"].is_object()) {
        rope_theta = (float)cfg["rope_parameters"]["rope_theta"].as_double(500000.0);
    } else {
        rope_theta = (float)cfg["rope_theta"].as_double(500000.0);
    }
    if (cfg.contains("dflash_config") && cfg["dflash_config"].is_object()) {
        const auto& dc = cfg["dflash_config"];
        block_size = std::min(16, std::max(2, dc["block_size"].as_int(16)));
        group_size = dc["conv_group_size"].as_int(16);
        sel_rank = dc["selector_rank"].as_int(256);
        mask_id = dc["mask_token_id"].as_int(201818);
        if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
            target_layer_ids.clear();
            for (const auto& x : dc["target_layer_ids"].arr) {
                target_layer_ids.push_back(x.as_int());
            }
        }
    }

    st.open(df2_dir);
    const int n_taps = (int)target_layer_ids.size();
    const int D = hidden_size;
    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int dyn_dim = 4 * (D / group_size);

    df2_fc = load_nvfp4("fc", D, n_taps * D);
    df2_hidden_norm = load_bf16("hidden_norm.weight");
    df2_final_norm = load_bf16("norm.weight");
    df2_sel_hproj = load_bf16("candidate_selector.hidden_projection.weight");
    df2_sel_pred_cb = load_bf16("candidate_selector.predecessor_codebook");
    df2_sel_succ_cb = load_bf16("candidate_selector.successor_codebook");

    layers.resize(num_layers);
    for (int l = 0; l < num_layers; ++l) {
        auto& lw = layers[l];
        const std::string p = "layers." + std::to_string(l) + ".";
        lw.input_ln = load_bf16(p + "input_layernorm.weight");
        lw.post_ln = load_bf16(p + "post_attention_layernorm.weight");
        lw.q_norm = load_bf16(p + "self_attn.q_norm.weight");
        lw.k_norm = load_bf16(p + "self_attn.k_norm.weight");
        lw.attn_conv_base = load_bf16(p + "attention_conv.base_kernel");
        lw.attn_conv_proj = load_bf16(p + "attention_conv.kernel_projection.weight");
        lw.mlp_conv_base = load_bf16(p + "mlp_conv.base_kernel");
        lw.mlp_conv_proj = load_bf16(p + "mlp_conv.kernel_projection.weight");
        lw.q_proj = load_nvfp4(p + "self_attn.q_proj", q_dim, D);
        lw.k_proj = load_nvfp4(p + "self_attn.k_proj", kv_dim, D);
        lw.v_proj = load_nvfp4(p + "self_attn.v_proj", kv_dim, D);
        lw.o_proj = load_nvfp4(p + "self_attn.o_proj", D, q_dim);
        lw.gate_proj = load_nvfp4(p + "mlp.gate_proj", inter_size, D);
        lw.up_proj = load_nvfp4(p + "mlp.up_proj", inter_size, D);
        lw.down_proj = load_nvfp4(p + "mlp.down_proj", D, inter_size);
    }

    auto hot_map = mgdf_build_hot_vocab_map(vocab_size, 65536, 200000);
    draft_vocab_size = (int)hot_map.size();
    d_draft_to_target = reinterpret_cast<int32_t*>(gpu_alloc((size_t)draft_vocab_size * sizeof(int32_t)));
    MGDF_CHECK_HIP(hipMemcpy(d_draft_to_target, hot_map.data(), (size_t)draft_vocab_size * sizeof(int32_t), hipMemcpyHostToDevice));

    const int fp4_row = D / 2;
    const int sc_row = D / 16;
    const size_t fp4_bytes = (size_t)draft_vocab_size * (size_t)fp4_row;
    const size_t sc_bytes = (size_t)draft_vocab_size * (size_t)sc_row;
    pruned_lm_head.N = draft_vocab_size;
    pruned_lm_head.K = D;
    pruned_lm_head.global_scale = lm_head_gscale;
    pruned_lm_head.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(fp4_bytes));
    pruned_lm_head.sc = reinterpret_cast<uint8_t*>(gpu_alloc(sc_bytes));
    hipLaunchKernelGGL(
        mgdf_gather_rows_u8_kernel, dim3((unsigned)((fp4_bytes + 255) / 256)), dim3(256), 0, stream,
        lm_head_fp4, d_draft_to_target, pruned_lm_head.fp4, draft_vocab_size, fp4_row);
    hipLaunchKernelGGL(
        mgdf_gather_rows_u8_kernel, dim3((unsigned)((sc_bytes + 255) / 256)), dim3(256), 0, stream,
        lm_head_sc, d_draft_to_target, pruned_lm_head.sc, draft_vocab_size, sc_row);

    k_cache.resize(num_layers);
    v_cache.resize(num_layers);
    for (int l = 0; l < num_layers; ++l) {
        const size_t bytes = sizeof(__hip_bfloat16) * (size_t)max_slots * (size_t)kv_cap * (size_t)kv_dim;
        k_cache[l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(bytes));
        v_cache[l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(bytes));
        MGDF_CHECK_HIP(hipMemsetAsync(k_cache[l], 0, bytes, stream));
        MGDF_CHECK_HIP(hipMemsetAsync(v_cache[l], 0, bytes, stream));
    }

    max_ctx_cap = std::max(64, std::min(max_ctx_chunk, 256));
    d_ctx_cat = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)n_taps * (size_t)D));
    d_ctx_fc = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)D));
    d_ctx_norm = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)D));
    d_ctx_k = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)kv_dim));
    d_ctx_v = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)kv_dim));

    const size_t max_w_elems = std::max((size_t)D * (size_t)(n_taps * D), (size_t)inter_size * (size_t)D);
    d_dequant_scratch = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * max_w_elems));

    d_df2_tokens = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)block_size));
    d_res = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)D));
    d_x = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)D));
    d_xc = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)D));
    d_dyn = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)dyn_dim));
    d_q = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)q_dim));
    d_k = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)kv_dim));
    d_v = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)kv_dim));
    d_attn_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)q_dim));
    d_proj_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)D));
    d_mlp_act = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)inter_size));
    d_mlp_up = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)inter_size));
    d_h_sel = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)sel_rank));
    d_logits_f32 = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)block_size * (size_t)draft_vocab_size));
    d_top_v = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)block_size * 16u));
    d_top_i = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)block_size * 16u));
    d_anchor_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_slots));
    d_anchor_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_slots));
    d_draft_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_slots * (size_t)block_size));
    d_sel_params = reinterpret_cast<DFlash2SelectParams*>(gpu_alloc(sizeof(DFlash2SelectParams) * (size_t)max_slots));
    d_q_out = reinterpret_cast<DraftTokenDist*>(gpu_alloc(sizeof(DraftTokenDist) * (size_t)max_slots * (size_t)block_size));

    draft_graphs.assign(max_slots, {});
    if (const char* ev = std::getenv("WARPGRID_DISABLE_HIP_GRAPH"); ev && std::atoi(ev) != 0) {
        use_hip_graph = false;
    }

    MGDF_CHECK_HIP(hipStreamSynchronize(stream));
    loaded = true;
    fprintf(stderr,
            "[warpgrid] MuseGlimmer DFlash2 ROCm loaded (%d layers, block=%d, mask=%d, hot_vocab=%d, nvfp4=1)\n",
            num_layers, block_size, mask_id, draft_vocab_size);
}

void MuseGlimmerDFlash2Rocm::reset_slot(int slot_id) {
    if (!loaded || slot_id < 0 || slot_id >= max_slots) return;
    const int kv_dim = num_kv_heads * head_dim;
    const size_t bytes = sizeof(__hip_bfloat16) * (size_t)kv_cap * (size_t)kv_dim;
    for (int l = 0; l < num_layers; ++l) {
        MGDF_CHECK_HIP(hipMemsetAsync(k_cache[l] + (size_t)slot_id * (size_t)kv_cap * (size_t)kv_dim, 0, bytes, stream));
        MGDF_CHECK_HIP(hipMemsetAsync(v_cache[l] + (size_t)slot_id * (size_t)kv_cap * (size_t)kv_dim, 0, bytes, stream));
    }
}

void MuseGlimmerDFlash2Rocm::store_context_kv(
    const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    if (!loaded || T <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    const int n_taps = (int)target_layer_ids.size();
    const int D = hidden_size;
    const int kv_dim = num_kv_heads * head_dim;
    const int chunk_cap = std::max(1, max_ctx_cap);
    for (int off = 0; off < T; off += chunk_cap) {
        const int cur_T = std::min(T - off, chunk_cap);
        const __hip_bfloat16* cur_taps = aux_taps + (size_t)off * (size_t)D;
        const int cur_start = start_pos + off;
        hipLaunchKernelGGL(
            mgdf_concat_taps_kernel, dim3((n_taps * D + 255) / 256, cur_T), dim3(256), 0, stream,
            cur_taps, aux_stride, d_ctx_cat, cur_T, D, n_taps);
        nvfp4_linear(d_ctx_cat, df2_fc, d_ctx_fc, cur_T);
        hipLaunchKernelGGL(
            mgdf_rmsnorm_1centered_kernel, dim3(cur_T), dim3(256), 0, stream,
            d_ctx_fc, df2_hidden_norm, d_ctx_norm, D, rms_norm_eps);

        for (int l = 0; l < num_layers; ++l) {
            const auto& lw = layers[l];
            nvfp4_linear(d_ctx_norm, lw.k_proj, d_ctx_k, cur_T);
            nvfp4_linear(d_ctx_norm, lw.v_proj, d_ctx_v, cur_T);
            hipLaunchKernelGGL(
                mgdf_head_norm_rope_kernel, dim3(cur_T, num_kv_heads), dim3(head_dim), 0, stream,
                d_ctx_k, lw.k_norm, cur_T, num_kv_heads, head_dim, cur_start, nullptr, rope_theta, rms_norm_eps);
            __hip_bfloat16* kc = k_cache[l] + (size_t)slot_id * (size_t)kv_cap * (size_t)kv_dim;
            __hip_bfloat16* vc = v_cache[l] + (size_t)slot_id * (size_t)kv_cap * (size_t)kv_dim;
            const int n = cur_T * kv_dim;
            hipLaunchKernelGGL(
                mgdf_store_ring_kv_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
                d_ctx_k, d_ctx_v, kc, vc, cur_T, cur_start, kv_cap, kv_dim);
        }
    }
}

int MuseGlimmerDFlash2Rocm::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!loaded || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    const int B = std::min(num_draft + 1, block_size);
    const int nd = B - 1;
    if (nd <= 0) return 0;

    const int D = hidden_size;
    const int kv_dim = num_kv_heads * head_dim;
    const int dyn_dim = 4 * (D / group_size);

    DFlash2SelectParams sp{};
    if (sel_params) {
        sp = *sel_params;
        if (sp.softcap <= 0.0f) sp.softcap = target_logit_softcap;
    } else {
        sp.inv_temp = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.softcap = target_logit_softcap;
    }
    if (target_output_mult > 0.0f && target_output_mult != 1.0f) {
        sp.inv_temp *= target_output_mult;
        sp.softcap /= target_output_mult;
    }

    int32_t* d_at = d_anchor_tok + slot_id;
    int32_t* d_ap = d_anchor_pos + slot_id;
    int32_t* d_dt = d_draft_tok + (size_t)slot_id * (size_t)block_size;
    DFlash2SelectParams* d_sp = d_sel_params + slot_id;
    DraftTokenDist* d_qo = d_q_out + (size_t)slot_id * (size_t)block_size;

    MGDF_CHECK_HIP(hipMemcpyAsync(d_at, &anchor_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream));
    MGDF_CHECK_HIP(hipMemcpyAsync(d_ap, &anchor_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
    MGDF_CHECK_HIP(hipMemcpyAsync(d_sp, &sp, sizeof(DFlash2SelectParams), hipMemcpyHostToDevice, stream));

    auto run_draft_gpu = [&]() {
        hipLaunchKernelGGL(
            mgdf_fill_block_tokens_kernel, dim3(1), dim3(32), 0, stream,
            d_at, mask_id, d_df2_tokens, B);
        launch_mg_embed_norm_nvfp4(
            d_df2_tokens, target_embed_fp4, target_embed_sc, target_embed_gscale,
            d_res, B, D, vocab_size, target_rms_eps, stream);

        for (int l = 0; l < num_layers; ++l) {
            const auto& lw = layers[l];
            if (l == 0) {
                hipLaunchKernelGGL(
                    mgdf_rmsnorm_1centered_kernel, dim3(B), dim3(256), 0, stream,
                    d_res, lw.input_ln, d_x, D, rms_norm_eps);
            }
            bf16_linear(d_x, lw.attn_conv_proj, d_dyn, B, dyn_dim, D);
            launch_dflash2_grouped_dyn_conv(d_x, lw.attn_conv_base, d_dyn, d_xc, B, D, group_size, 0, stream);

            nvfp4_linear(d_xc, lw.q_proj, d_q, B);
            nvfp4_linear(d_xc, lw.k_proj, d_k, B);
            nvfp4_linear(d_xc, lw.v_proj, d_v, B);

            hipLaunchKernelGGL(
                mgdf_head_norm_rope_kernel, dim3(B, num_heads), dim3(head_dim), 0, stream,
                d_q, lw.q_norm, B, num_heads, head_dim, 0, d_ap, rope_theta, rms_norm_eps);
            hipLaunchKernelGGL(
                mgdf_head_norm_rope_kernel, dim3(B, num_kv_heads), dim3(head_dim), 0, stream,
                d_k, lw.k_norm, B, num_kv_heads, head_dim, 0, d_ap, rope_theta, rms_norm_eps);

            const __hip_bfloat16* kc = k_cache[l] + (size_t)slot_id * (size_t)kv_cap * (size_t)kv_dim;
            const __hip_bfloat16* vc = v_cache[l] + (size_t)slot_id * (size_t)kv_cap * (size_t)kv_dim;
            launch_dflash2_block_attn(
                d_q, d_k, d_v, kc, vc, d_attn_out,
                0, B, kv_cap, window_size,
                num_heads, num_kv_heads, head_dim, stream, d_ap);

            nvfp4_linear(d_attn_out, lw.o_proj, d_proj_out, B);
            launch_dflash2_grouped_dyn_conv(d_proj_out, lw.attn_conv_base + 2 * D, d_dyn, d_xc, B, D, group_size, 1, stream);
            hipLaunchKernelGGL(
                mgdf_add_rmsnorm_1centered_kernel, dim3(B), dim3(256), 0, stream,
                d_res, d_xc, lw.post_ln, d_x, D, rms_norm_eps);

            bf16_linear(d_x, lw.mlp_conv_proj, d_dyn, B, dyn_dim, D);
            launch_dflash2_grouped_dyn_conv(d_x, lw.mlp_conv_base, d_dyn, d_xc, B, D, group_size, 0, stream);

            if (B <= 8) {
                launch_mg_nvfp4_gate_up_swiglu(
                    d_xc,
                    lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale,
                    lw.up_proj.fp4, lw.up_proj.sc, lw.up_proj.global_scale,
                    d_mlp_act, B, inter_size, D, stream);
            } else {
                nvfp4_linear(d_xc, lw.gate_proj, d_mlp_act, B);
                nvfp4_linear(d_xc, lw.up_proj, d_mlp_up, B);
                launch_mg_swiglu(d_mlp_act, d_mlp_up, d_mlp_act, B * inter_size, stream);
            }
            nvfp4_linear(d_mlp_act, lw.down_proj, d_proj_out, B);
            launch_dflash2_grouped_dyn_conv(d_proj_out, lw.mlp_conv_base + 2 * D, d_dyn, d_xc, B, D, group_size, 1, stream);

            if (l + 1 < num_layers) {
                hipLaunchKernelGGL(
                    mgdf_add_rmsnorm_1centered_kernel, dim3(B), dim3(256), 0, stream,
                    d_res, d_xc, layers[l + 1].input_ln, d_x, D, rms_norm_eps);
            } else {
                hipLaunchKernelGGL(
                    mgdf_add_rmsnorm_1centered_kernel, dim3(nd), dim3(256), 0, stream,
                    d_res + D, d_xc + D, df2_final_norm, d_x, D, rms_norm_eps);
            }
        }

        launch_mg_nvfp4_lm_head_softcap(
            d_x, pruned_lm_head.fp4, pruned_lm_head.sc, pruned_lm_head.global_scale,
            1.0f, 0.0f,
            d_logits_f32, nd, draft_vocab_size, D, stream);
        launch_dflash2_topk16(d_logits_f32, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, stream);

        bf16_linear(d_x, df2_sel_hproj, d_h_sel, nd, sel_rank, D);
        launch_dflash2_select_path(
            d_at, d_top_v, d_top_i, d_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
            d_dt, nd, sel_rank, stream, d_sp, d_qo);
    };

    if (use_hip_graph && B >= 2 && B <= 16) {
        if (!draft_graphs[slot_id][B]) {
            hipGraph_t graph = nullptr;
            MGDF_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
            run_draft_gpu();
            MGDF_CHECK_HIP(hipStreamEndCapture(stream, &graph));
            MGDF_CHECK_HIP(hipGraphInstantiate(&draft_graphs[slot_id][B], graph, nullptr, nullptr, 0));
            MGDF_CHECK_HIP(hipGraphDestroy(graph));
        }
        MGDF_CHECK_HIP(hipGraphLaunch(draft_graphs[slot_id][B], stream));
    } else {
        run_draft_gpu();
    }

    MGDF_CHECK_HIP(hipMemcpyAsync(h_out_drafts, d_dt, sizeof(int32_t) * (size_t)nd, hipMemcpyDeviceToHost, stream));
    if (h_out_q) {
        MGDF_CHECK_HIP(hipMemcpyAsync(h_out_q, d_qo, sizeof(DraftTokenDist) * (size_t)nd, hipMemcpyDeviceToHost, stream));
    }
    MGDF_CHECK_HIP(hipStreamSynchronize(stream));
    return nd;
}

}
