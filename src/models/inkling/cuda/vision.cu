#include "models/inkling/cuda/vision.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#define CHECK_CUDA_V(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA vision error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    throw std::runtime_error("CUDA vision error"); } } while(0)

#define CHECK_CUBLAS_V(x) do { cublasStatus_t _s = (x); if (_s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS vision error %s:%d: %d\n", __FILE__, __LINE__, (int)_s); \
    throw std::runtime_error("cuBLAS vision error"); } } while(0)

namespace ink {

__global__ void vision_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}

__global__ void vision_embed_pos_kernel(
    const __nv_bfloat16* __restrict__ patch_out,
    const __nv_bfloat16* __restrict__ pos_emb,
    const __nv_bfloat16* __restrict__ cls_emb,
    const __nv_bfloat16* __restrict__ cls_pos_emb,
    __nv_bfloat16* __restrict__ hidden,
    int hp, int wp, int D, int grid_size)
{
    int row = blockIdx.x;
    int S = hp * wp + 1;
    if (row >= S) return;
    if (row == 0) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(cls_emb[d]) + __bfloat162float(cls_pos_emb[d]);
            hidden[d] = __float2bfloat16(v);
        }
        return;
    }
    int pidx = row - 1;
    int py = pidx / wp;
    int px = pidx - py * wp;

    float cy = (static_cast<float>(grid_size) * (static_cast<float>(py) + 0.5f)) / static_cast<float>(hp) - 0.5f;
    float cx = (static_cast<float>(grid_size) * (static_cast<float>(px) + 0.5f)) / static_cast<float>(wp) - 0.5f;
    cy = fmaxf(0.0f, fminf(cy, static_cast<float>(grid_size - 1)));
    cx = fmaxf(0.0f, fminf(cx, static_cast<float>(grid_size - 1)));
    int y0 = static_cast<int>(floorf(cy));
    int x0 = static_cast<int>(floorf(cx));
    int y1 = min(y0 + 1, grid_size - 1);
    int x1 = min(x0 + 1, grid_size - 1);
    float wy1 = cy - static_cast<float>(y0);
    float wx1 = cx - static_cast<float>(x0);
    float wy0 = 1.0f - wy1;
    float wx0 = 1.0f - wx1;

    const __nv_bfloat16* p00 = pos_emb + (int64_t)(y0 * grid_size + x0) * D;
    const __nv_bfloat16* p01 = pos_emb + (int64_t)(y0 * grid_size + x1) * D;
    const __nv_bfloat16* p10 = pos_emb + (int64_t)(y1 * grid_size + x0) * D;
    const __nv_bfloat16* p11 = pos_emb + (int64_t)(y1 * grid_size + x1) * D;
    const __nv_bfloat16* src = patch_out + (int64_t)pidx * D;
    __nv_bfloat16* dst = hidden + (int64_t)row * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float pe = wy0 * (wx0 * __bfloat162float(p00[d]) + wx1 * __bfloat162float(p01[d]))
                 + wy1 * (wx0 * __bfloat162float(p10[d]) + wx1 * __bfloat162float(p11[d]));
        float v = __bfloat162float(src[d]) + __bfloat162float(__float2bfloat16(pe));
        dst[d] = __float2bfloat16(v);
    }
}

__global__ void vision_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int S, int D, float eps)
{
    int s = blockIdx.x;
    if (s >= S) return;
    const __nv_bfloat16* xr = x + (int64_t)s * D;
    __nv_bfloat16* yr = out + (int64_t)s * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += __bfloat162float(xr[d]);
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) sm[0] = v / static_cast<float>(D);
    }
    __syncthreads();
    float mean = sm[0];
    __syncthreads();

    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float df = __bfloat162float(xr[d]) - mean;
        var += df * df;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffff, var, off);
    if (lane == 0) sm[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float rstd = sm[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (__bfloat162float(xr[d]) - mean) * rstd * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        yr[d] = __float2bfloat16(v);
    }
}

__global__ void vision_add_bias_rope_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ qb,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    int S, int wp, int n_heads, int head_dim, float rope_theta)
{
    int s = blockIdx.y;
    int h = blockIdx.x;
    int pair = threadIdx.x;
    int half = head_dim >> 1;
    if (s >= S || h >= n_heads || pair >= half) return;

    int D = n_heads * head_dim;
    int c0 = h * head_dim + 2 * pair;
    int c1 = c0 + 1;
    int64_t idx0 = (int64_t)s * D + c0;
    int64_t idx1 = (int64_t)s * D + c1;

    float q0 = __bfloat162float(Q[idx0]) + __bfloat162float(qb[c0]);
    float q1 = __bfloat162float(Q[idx1]) + __bfloat162float(qb[c1]);
    float k0 = __bfloat162float(K[idx0]) + __bfloat162float(kb[c0]);
    float k1 = __bfloat162float(K[idx1]) + __bfloat162float(kb[c1]);
    float v0 = __bfloat162float(V[idx0]) + __bfloat162float(vb[c0]);
    float v1 = __bfloat162float(V[idx1]) + __bfloat162float(vb[c1]);

    V[idx0] = __float2bfloat16(v0);
    V[idx1] = __float2bfloat16(v1);

    float cos_v = 1.0f, sin_v = 0.0f;
    if (s > 0) {
        int pidx = s - 1;
        int py = pidx / wp;
        int px = pidx - py * wp;
        int quarter = head_dim >> 2;
        bool is_h = (pair >= quarter);
        int f_idx = is_h ? (pair - quarter) : pair;
        float pos = is_h ? static_cast<float>(py + 1) : static_cast<float>(px + 1);
        float inv_f = powf(rope_theta, -static_cast<float>(2 * f_idx) / static_cast<float>(head_dim >> 1));
        float ang = pos * inv_f;
        cos_v = cosf(ang);
        sin_v = sinf(ang);
    }

    Q[idx0] = __float2bfloat16(q0 * cos_v - q1 * sin_v);
    Q[idx1] = __float2bfloat16(q1 * cos_v + q0 * sin_v);
    K[idx0] = __float2bfloat16(k0 * cos_v - k1 * sin_v);
    K[idx1] = __float2bfloat16(k1 * cos_v + k0 * sin_v);
}

__global__ void vision_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ out,
    int S, int n_heads, int head_dim)
{
    int h = blockIdx.x;
    int qi = blockIdx.y;
    int d = threadIdx.x;
    if (h >= n_heads || qi >= S) return;

    int D = n_heads * head_dim;
    float qv = (d < head_dim) ? __bfloat162float(Q[(int64_t)qi * D + h * head_dim + d]) : 0.0f;
    float scale = rsqrtf(static_cast<float>(head_dim));
    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc = 0.0f;

    __shared__ float sm_w[4];
    int lane = d & 31;
    int wid = d >> 5;
    int n_warps = (head_dim + 31) >> 5;

    for (int ki = 0; ki < S; ++ki) {
        float kv = (d < head_dim) ? __bfloat162float(K[(int64_t)ki * D + h * head_dim + d]) : 0.0f;
        float prod = qv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if (lane == 0) sm_w[wid] = prod;
        __syncthreads();
        float dot_sum = 0.0f;
        for (int w = 0; w < n_warps; ++w) dot_sum += sm_w[w];
        float dot = dot_sum * scale;
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        float vv = (d < head_dim) ? __bfloat162float(V[(int64_t)ki * D + h * head_dim + d]) : 0.0f;
        acc = acc * alpha + p * vv;
        l_val = l_val * alpha + p;
        m_val = m_new;
        __syncthreads();
    }
    if (d < head_dim) {
        out[(int64_t)qi * D + h * head_dim + d] = __float2bfloat16(acc / l_val);
    }
}

__global__ void vision_bias_ls_residual_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ gamma,
    int S, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)S * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    float pv = __bfloat162float(proj[idx]) + __bfloat162float(bias[d]);
    float v = __bfloat162float(hidden[idx]) + __bfloat162float(gamma[d]) * pv;
    hidden[idx] = __float2bfloat16(v);
}

__global__ void vision_bias_gelu_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int S, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)S * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    float v = __bfloat162float(x[idx]) + (bias ? __bfloat162float(bias[d]) : 0.0f);
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    x[idx] = __float2bfloat16(g);
}

__global__ void vision_spatial_merge_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ merged,
    int gh, int gw, int D, int cls_offset)
{
    int mt = blockIdx.x;
    int total_m = gh * gw;
    if (mt >= total_m) return;
    int mh = mt / gw;
    int mw = mt - mh * gw;
    int wp = gw * 2;
    for (int sub = 0; sub < 4; ++sub) {
        int dy = sub >> 1;
        int dx = sub & 1;
        int src_row = cls_offset + (mh * 2 + dy) * wp + (mw * 2 + dx);
        const __nv_bfloat16* src = hidden + (int64_t)src_row * D;
        __nv_bfloat16* dst = merged + (int64_t)mt * (4 * D) + (int64_t)sub * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
    }
}

__global__ void vision_scatter_embeds_kernel(
    __nv_bfloat16* __restrict__ stack,
    const __nv_bfloat16* __restrict__ img_embeds,
    const int32_t* __restrict__ img_positions,
    int n_img_toks, int start_pos, int T, int D)
{
    int k = blockIdx.x;
    if (k >= n_img_toks) return;
    int pos = img_positions[k];
    if (pos < start_pos || pos >= start_pos + T) return;
    int t = pos - start_pos;
    const __nv_bfloat16* src = img_embeds + (int64_t)k * D;
    __nv_bfloat16* dst = stack + (int64_t)t * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

void launch_vision_layernorm(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
    __nv_bfloat16* out, int S, int D, float eps, cudaStream_t stream)
{
    int threads = (D >= 256) ? 256 : 64;
    vision_layernorm_kernel<<<S, threads, 0, stream>>>(x, w, b, out, S, D, eps);
}

void launch_vision_bidir_attn(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* out, int S, int n_heads, int head_dim, cudaStream_t stream)
{
    int threads = ((head_dim + 31) / 32) * 32;
    vision_bidir_attn_kernel<<<dim3(n_heads, S), threads, 0, stream>>>(Q, K, V, out, S, n_heads, head_dim);
}

void launch_vision_spatial_merge(
    const __nv_bfloat16* hidden, __nv_bfloat16* merged,
    int gh, int gw, int D, cudaStream_t stream, int cls_offset)
{
    vision_spatial_merge_kernel<<<gh * gw, 256, 0, stream>>>(hidden, merged, gh, gw, D, cls_offset);
}

void launch_vision_scatter_embeds(
    __nv_bfloat16* stack, const __nv_bfloat16* img_embeds,
    const int32_t* img_positions, int n_img_toks,
    int start_pos, int T, int D, cudaStream_t stream)
{
    if (n_img_toks <= 0) return;
    vision_scatter_embeds_kernel<<<n_img_toks, 256, 0, stream>>>(
        stack, img_embeds, img_positions, n_img_toks, start_pos, T, D);
}

Inkling2VisionCuda::~Inkling2VisionCuda() {
    for (void* p : allocs) cudaFree(p);
}

bool Inkling2VisionCuda::try_load(SafetensorsFile& st, const InklingConfig& cfg, std::vector<uint8_t>& scratch) {
    if (!cfg.has_vision || !st.has("model.visual.proj_out.weight")) {
        loaded = false;
        return false;
    }
    hidden_size = cfg.vision_hidden_size;
    num_layers = cfg.vision_num_hidden_layers;
    num_heads = cfg.vision_num_attention_heads;
    head_dim = hidden_size / num_heads;
    inter_size = cfg.vision_intermediate_size;
    patch_size = cfg.vision_native_patch_size;
    merge_size = cfg.vision_adapter_merge_size;
    proj_hidden = cfg.vision_projection_hidden_dim;
    text_hidden = cfg.hidden_size;
    posemb_grid = cfg.vision_posemb_grid_size;
    ln_eps = cfg.vision_layer_norm_eps;
    rope_theta = cfg.vision_rope_theta;

    auto ld = [&](const std::string& name) -> __nv_bfloat16* {
        void* p = st.load_to_gpu(name, scratch);
        allocs.push_back(p);
        return reinterpret_cast<__nv_bfloat16*>(p);
    };

    patch_emb_w = ld("model.visual.backbone.embeddings.patch_embedding.weight");
    pos_emb = ld("model.visual.backbone.embeddings.position_embedding");
    cls_emb = ld("model.visual.backbone.embeddings.class_embedding");
    cls_pos_emb = ld("model.visual.backbone.embeddings.cls_position_embedding");
    ln_pre_w = ld("model.visual.backbone.ln_pre.weight");
    ln_pre_b = ld("model.visual.backbone.ln_pre.bias");

    layers.resize(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        std::string p = "model.visual.backbone.layers." + std::to_string(i) + ".";
        auto& l = layers[i];
        l.ln1_w = ld(p + "ln_1.weight");
        l.ln1_b = ld(p + "ln_1.bias");
        l.ln2_w = ld(p + "ln_2.weight");
        l.ln2_b = ld(p + "ln_2.bias");
        l.ls1_g = ld(p + "ls_1.gamma");
        l.ls2_g = ld(p + "ls_2.gamma");
        l.q_w = ld(p + "self_attn.q_proj.weight");
        l.q_b = ld(p + "self_attn.q_proj.bias");
        l.k_w = ld(p + "self_attn.k_proj.weight");
        l.k_b = ld(p + "self_attn.k_proj.bias");
        l.v_w = ld(p + "self_attn.v_proj.weight");
        l.v_b = ld(p + "self_attn.v_proj.bias");
        l.o_w = ld(p + "self_attn.out_proj.weight");
        l.o_b = ld(p + "self_attn.out_proj.bias");
        l.fc1_w = ld(p + "mlp.c_fc.weight");
        l.fc1_b = ld(p + "mlp.c_fc.bias");
        l.fc2_w = ld(p + "mlp.c_proj.weight");
        l.fc2_b = ld(p + "mlp.c_proj.bias");
    }
    proj_in_w = ld("model.visual.proj_in.weight");
    proj_out_w = ld("model.visual.proj_out.weight");
    loaded = true;
    fprintf(stderr, "[warpgrid] Loaded Inkling2 Vision Tower (%d layers, d=%d, %d heads, 607 MiB BF16)\n",
            num_layers, hidden_size, num_heads);
    return true;
}

void Inkling2VisionCuda::encode_image(
    const PreprocessedImage& img,
    __nv_bfloat16* d_out_embeds,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (!loaded) throw std::runtime_error("Vision encoder not loaded");
    int gh = img.grid_h;
    int gw = img.grid_w;
    int hp = gh * merge_size;
    int wp = gw * merge_size;
    int np = hp * wp;
    int S = np + 1;
    int M_tok = gh * gw;
    int feat = patch_size * patch_size * 3;
    int D = hidden_size;

    float* d_patches_f32 = nullptr;
    __nv_bfloat16 *d_patches = nullptr, *d_patch_out = nullptr, *d_hidden = nullptr, *d_norm = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_proj = nullptr, *d_mlp = nullptr;
    __nv_bfloat16 *d_merged = nullptr, *d_proj_h = nullptr;

    CHECK_CUDA_V(cudaMalloc(&d_patches_f32, img.patches_f32.size() * sizeof(float)));
    CHECK_CUDA_V(cudaMalloc(&d_patches, (size_t)np * feat * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_patch_out, (size_t)np * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_hidden, (size_t)S * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_norm, (size_t)S * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_q, (size_t)S * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_k, (size_t)S * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_v, (size_t)S * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_attn, (size_t)S * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_proj, (size_t)S * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_mlp, (size_t)S * inter_size * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_merged, (size_t)M_tok * (4 * D) * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_proj_h, (size_t)M_tok * proj_hidden * sizeof(__nv_bfloat16)));

    auto gemm = [&](const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N, int K) {
        float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS_V(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            W, CUDA_R_16BF, K,
            X, CUDA_R_16BF, K, &beta,
            Y, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };

    CHECK_CUDA_V(cudaMemcpyAsync(d_patches_f32, img.patches_f32.data(),
                                 img.patches_f32.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    vision_f32_to_bf16_kernel<<<(img.patches_f32.size() + 255) / 256, 256, 0, stream>>>(
        d_patches_f32, d_patches, img.patches_f32.size());

    gemm(d_patches, patch_emb_w, d_patch_out, np, D, feat);
    vision_embed_pos_kernel<<<S, 256, 0, stream>>>(
        d_patch_out, pos_emb, cls_emb, cls_pos_emb, d_hidden, hp, wp, D, posemb_grid);
    launch_vision_layernorm(d_hidden, ln_pre_w, ln_pre_b, d_hidden, S, D, ln_eps, stream);

    for (int i = 0; i < num_layers; ++i) {
        const auto& l = layers[i];
        launch_vision_layernorm(d_hidden, l.ln1_w, l.ln1_b, d_norm, S, D, ln_eps, stream);
        gemm(d_norm, l.q_w, d_q, S, D, D);
        gemm(d_norm, l.k_w, d_k, S, D, D);
        gemm(d_norm, l.v_w, d_v, S, D, D);
        vision_add_bias_rope_kernel<<<dim3(num_heads, S), head_dim >> 1, 0, stream>>>(
            d_q, d_k, d_v, l.q_b, l.k_b, l.v_b, S, wp, num_heads, head_dim, rope_theta);
        launch_vision_bidir_attn(d_q, d_k, d_v, d_attn, S, num_heads, head_dim, stream);
        gemm(d_attn, l.o_w, d_proj, S, D, D);
        vision_bias_ls_residual_kernel<<<((size_t)S * D + 255) / 256, 256, 0, stream>>>(
            d_hidden, d_proj, l.o_b, l.ls1_g, S, D);

        launch_vision_layernorm(d_hidden, l.ln2_w, l.ln2_b, d_norm, S, D, ln_eps, stream);
        gemm(d_norm, l.fc1_w, d_mlp, S, inter_size, D);
        vision_bias_gelu_kernel<<<((size_t)S * inter_size + 255) / 256, 256, 0, stream>>>(
            d_mlp, l.fc1_b, S, inter_size);
        gemm(d_mlp, l.fc2_w, d_proj, S, D, inter_size);
        vision_bias_ls_residual_kernel<<<((size_t)S * D + 255) / 256, 256, 0, stream>>>(
            d_hidden, d_proj, l.fc2_b, l.ls2_g, S, D);
    }

    launch_vision_spatial_merge(d_hidden, d_merged, gh, gw, D, stream);
    gemm(d_merged, proj_in_w, d_proj_h, M_tok, proj_hidden, 4 * D);
    vision_bias_gelu_kernel<<<((size_t)M_tok * proj_hidden + 255) / 256, 256, 0, stream>>>(
        d_proj_h, nullptr, M_tok, proj_hidden);
    gemm(d_proj_h, proj_out_w, d_out_embeds, M_tok, text_hidden, proj_hidden);

    CHECK_CUDA_V(cudaStreamSynchronize(stream));
    cudaFree(d_patches_f32); cudaFree(d_patches); cudaFree(d_patch_out);
    cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_attn); cudaFree(d_proj); cudaFree(d_mlp); cudaFree(d_merged); cudaFree(d_proj_h);
}

__global__ void qwen4_vision_embed_pos_kernel(
    const __nv_bfloat16* __restrict__ patch_out,
    const __nv_bfloat16* __restrict__ patch_bias,
    const __nv_bfloat16* __restrict__ pos_emb,
    __nv_bfloat16* __restrict__ hidden,
    int hp, int wp, int D, int grid_size)
{
    int row = blockIdx.x;
    int N = hp * wp;
    if (row >= N) return;
    int py = row / wp;
    int px = row - py * wp;

    float cy = (hp > 1) ? (static_cast<float>(py) * static_cast<float>(grid_size - 1) / static_cast<float>(hp - 1)) : 0.0f;
    float cx = (wp > 1) ? (static_cast<float>(px) * static_cast<float>(grid_size - 1) / static_cast<float>(wp - 1)) : 0.0f;
    int y0 = static_cast<int>(floorf(cy));
    int x0 = static_cast<int>(floorf(cx));
    int y1 = min(y0 + 1, grid_size - 1);
    int x1 = min(x0 + 1, grid_size - 1);
    float wy1 = cy - static_cast<float>(y0);
    float wx1 = cx - static_cast<float>(x0);
    float wy0 = 1.0f - wy1;
    float wx0 = 1.0f - wx1;

    const __nv_bfloat16* p00 = pos_emb + (int64_t)(y0 * grid_size + x0) * D;
    const __nv_bfloat16* p01 = pos_emb + (int64_t)(y0 * grid_size + x1) * D;
    const __nv_bfloat16* p10 = pos_emb + (int64_t)(y1 * grid_size + x0) * D;
    const __nv_bfloat16* p11 = pos_emb + (int64_t)(y1 * grid_size + x1) * D;
    const __nv_bfloat16* src = patch_out + (int64_t)row * D;
    __nv_bfloat16* dst = hidden + (int64_t)row * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float pe = wy0 * (wx0 * __bfloat162float(p00[d]) + wx1 * __bfloat162float(p01[d]))
                 + wy1 * (wx0 * __bfloat162float(p10[d]) + wx1 * __bfloat162float(p11[d]));
        float v = __bfloat162float(src[d]) + __bfloat162float(patch_bias[d]) + pe;
        dst[d] = __float2bfloat16(v);
    }
}

__global__ void qwen4_vision_add_bias_rope_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ qb,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    int S, int wp, int n_heads, int head_dim, float rope_theta)
{
    int s = blockIdx.y;
    int h = blockIdx.x;
    int pair = threadIdx.x;
    int half = head_dim >> 1;
    if (s >= S || h >= n_heads || pair >= half) return;

    int D = n_heads * head_dim;
    int c0 = h * head_dim + pair;
    int c1 = c0 + half;
    int64_t idx0 = (int64_t)s * D + c0;
    int64_t idx1 = (int64_t)s * D + c1;

    float q0 = __bfloat162float(Q[idx0]) + __bfloat162float(qb[c0]);
    float q1 = __bfloat162float(Q[idx1]) + __bfloat162float(qb[c1]);
    float k0 = __bfloat162float(K[idx0]) + __bfloat162float(kb[c0]);
    float k1 = __bfloat162float(K[idx1]) + __bfloat162float(kb[c1]);
    float v0 = __bfloat162float(V[idx0]) + __bfloat162float(vb[c0]);
    float v1 = __bfloat162float(V[idx1]) + __bfloat162float(vb[c1]);

    V[idx0] = __float2bfloat16(v0);
    V[idx1] = __float2bfloat16(v1);

    int py = s / wp;
    int px = s - py * wp;
    int quarter = head_dim >> 2;
    bool is_w = (pair >= quarter);
    int f_idx = is_w ? (pair - quarter) : pair;
    float pos = is_w ? static_cast<float>(px) : static_cast<float>(py);
    float inv_f = powf(rope_theta, -static_cast<float>(2 * f_idx) / static_cast<float>(half));
    float ang = pos * inv_f;
    float cos_v = cosf(ang);
    float sin_v = sinf(ang);

    Q[idx0] = __float2bfloat16(q0 * cos_v - q1 * sin_v);
    Q[idx1] = __float2bfloat16(q1 * cos_v + q0 * sin_v);
    K[idx0] = __float2bfloat16(k0 * cos_v - k1 * sin_v);
    K[idx1] = __float2bfloat16(k1 * cos_v + k0 * sin_v);
}

__global__ void qwen4_vision_bias_residual_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ bias,
    int S, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)S * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    float v = __bfloat162float(hidden[idx]) + __bfloat162float(proj[idx]) + __bfloat162float(bias[d]);
    hidden[idx] = __float2bfloat16(v);
}

__global__ void qwen4_vision_bias_gelu_tanh_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int S, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)S * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    float v = __bfloat162float(x[idx]) + (bias ? __bfloat162float(bias[d]) : 0.0f);
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    float g = 0.5f * v * (1.0f + tanhf(inner));
    x[idx] = __float2bfloat16(g);
}

__global__ void qwen4_vision_add_bias_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int S, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)S * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[d]));
}

Qwen4VisionCuda::~Qwen4VisionCuda() {
    for (void* p : allocs) cudaFree(p);
}

bool Qwen4VisionCuda::try_load(SafetensorsFile& st, const Qwen4Config& cfg, std::vector<uint8_t>& scratch) {
    if (!cfg.has_vision || !st.has("model.visual.merger.linear_fc2.weight")) {
        loaded = false;
        return false;
    }
    hidden_size = cfg.vision_hidden_size;
    num_layers = cfg.vision_depth;
    num_heads = cfg.vision_num_heads;
    head_dim = hidden_size / num_heads;
    inter_size = cfg.vision_intermediate_size;
    patch_size = cfg.vision_patch_size;
    merge_size = cfg.vision_spatial_merge_size;
    temporal_patch_size = cfg.vision_temporal_patch_size;
    in_channels = cfg.vision_in_channels;
    text_hidden = cfg.vision_out_hidden_size;
    posemb_grid = static_cast<int>(std::lround(std::sqrt((double)cfg.vision_num_position_embeddings)));
    ln_eps = cfg.vision_layer_norm_eps;
    rope_theta = cfg.vision_rope_theta;

    auto ld = [&](const std::string& name) -> __nv_bfloat16* {
        void* p = st.load_to_gpu(name, scratch);
        allocs.push_back(p);
        return reinterpret_cast<__nv_bfloat16*>(p);
    };

    const auto& pe_info = st.info("model.visual.patch_embed.proj.weight");
    std::vector<uint16_t> raw_pe(pe_info.nbytes / sizeof(uint16_t));
    st.read_into("model.visual.patch_embed.proj.weight", raw_pe.data(), pe_info.nbytes);
    auto folded_pe = fold_conv3d_patch_embed_to_hwc_bf16(
        raw_pe.data(), hidden_size, in_channels, temporal_patch_size, patch_size);
    void* d_pe = nullptr;
    CHECK_CUDA_V(cudaMalloc(&d_pe, folded_pe.size() * sizeof(uint16_t)));
    CHECK_CUDA_V(cudaMemcpy(d_pe, folded_pe.data(), folded_pe.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    allocs.push_back(d_pe);
    patch_emb_w = reinterpret_cast<__nv_bfloat16*>(d_pe);

    patch_emb_b = ld("model.visual.patch_embed.proj.bias");
    pos_emb = ld("model.visual.pos_embed.weight");

    layers.resize(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        std::string p = "model.visual.blocks." + std::to_string(i) + ".";
        auto& l = layers[i];
        l.norm1_w = ld(p + "norm1.weight");
        l.norm1_b = ld(p + "norm1.bias");
        l.norm2_w = ld(p + "norm2.weight");
        l.norm2_b = ld(p + "norm2.bias");
        l.qkv_w = ld(p + "attn.qkv.weight");
        l.qkv_b = ld(p + "attn.qkv.bias");
        l.proj_w = ld(p + "attn.proj.weight");
        l.proj_b = ld(p + "attn.proj.bias");
        l.fc1_w = ld(p + "mlp.linear_fc1.weight");
        l.fc1_b = ld(p + "mlp.linear_fc1.bias");
        l.fc2_w = ld(p + "mlp.linear_fc2.weight");
        l.fc2_b = ld(p + "mlp.linear_fc2.bias");
    }
    merger_norm_w = ld("model.visual.merger.norm.weight");
    merger_norm_b = ld("model.visual.merger.norm.bias");
    merger_fc1_w = ld("model.visual.merger.linear_fc1.weight");
    merger_fc1_b = ld("model.visual.merger.linear_fc1.bias");
    merger_fc2_w = ld("model.visual.merger.linear_fc2.weight");
    merger_fc2_b = ld("model.visual.merger.linear_fc2.bias");
    loaded = true;
    fprintf(stderr, "[warpgrid-qwen4] Loaded Qwen4 Vision Tower (%d layers, D=%d -> %d, %d heads, patch=%d, BF16)\n",
            num_layers, hidden_size, text_hidden, num_heads, patch_size);
    return true;
}

void Qwen4VisionCuda::encode_image(
    const PreprocessedImage& img,
    __nv_bfloat16* d_out_embeds,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (!loaded) throw std::runtime_error("Qwen4 vision encoder not loaded");
    int gh = img.grid_h;
    int gw = img.grid_w;
    int hp = gh * merge_size;
    int wp = gw * merge_size;
    int N = hp * wp;
    int M_tok = gh * gw;
    int feat = patch_size * patch_size * in_channels;
    int D = hidden_size;
    int M_D = 4 * D;

    float* d_patches_f32 = nullptr;
    __nv_bfloat16 *d_patches = nullptr, *d_patch_out = nullptr, *d_hidden = nullptr, *d_norm = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_proj = nullptr, *d_mlp = nullptr;
    __nv_bfloat16 *d_merged = nullptr, *d_proj_h = nullptr;

    CHECK_CUDA_V(cudaMalloc(&d_patches_f32, img.patches_f32.size() * sizeof(float)));
    CHECK_CUDA_V(cudaMalloc(&d_patches, (size_t)N * feat * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_patch_out, (size_t)N * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_hidden, (size_t)N * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_norm, (size_t)N * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_q, (size_t)N * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_k, (size_t)N * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_v, (size_t)N * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_attn, (size_t)N * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_proj, (size_t)N * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_mlp, (size_t)N * inter_size * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_merged, (size_t)M_tok * M_D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_V(cudaMalloc(&d_proj_h, (size_t)M_tok * M_D * sizeof(__nv_bfloat16)));

    auto gemm = [&](const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N_out, int K) {
        float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS_V(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_out, M, K, &alpha,
            W, CUDA_R_16BF, K,
            X, CUDA_R_16BF, K, &beta,
            Y, CUDA_R_16BF, N_out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };

    CHECK_CUDA_V(cudaMemcpyAsync(d_patches_f32, img.patches_f32.data(),
                                 img.patches_f32.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    vision_f32_to_bf16_kernel<<<(img.patches_f32.size() + 255) / 256, 256, 0, stream>>>(
        d_patches_f32, d_patches, img.patches_f32.size());

    gemm(d_patches, patch_emb_w, d_patch_out, N, D, feat);
    qwen4_vision_embed_pos_kernel<<<N, 256, 0, stream>>>(
        d_patch_out, patch_emb_b, pos_emb, d_hidden, hp, wp, D, posemb_grid);

    size_t qkv_w_stride = (size_t)D * (size_t)D;
    for (int i = 0; i < num_layers; ++i) {
        const auto& l = layers[i];
        launch_vision_layernorm(d_hidden, l.norm1_w, l.norm1_b, d_norm, N, D, ln_eps, stream);
        gemm(d_norm, l.qkv_w, d_q, N, D, D);
        gemm(d_norm, l.qkv_w + qkv_w_stride, d_k, N, D, D);
        gemm(d_norm, l.qkv_w + 2 * qkv_w_stride, d_v, N, D, D);
        qwen4_vision_add_bias_rope_kernel<<<dim3(num_heads, N), head_dim >> 1, 0, stream>>>(
            d_q, d_k, d_v, l.qkv_b, l.qkv_b + D, l.qkv_b + 2 * D, N, wp, num_heads, head_dim, rope_theta);
        launch_vision_bidir_attn(d_q, d_k, d_v, d_attn, N, num_heads, head_dim, stream);
        gemm(d_attn, l.proj_w, d_proj, N, D, D);
        qwen4_vision_bias_residual_kernel<<<((size_t)N * D + 255) / 256, 256, 0, stream>>>(
            d_hidden, d_proj, l.proj_b, N, D);

        launch_vision_layernorm(d_hidden, l.norm2_w, l.norm2_b, d_norm, N, D, ln_eps, stream);
        gemm(d_norm, l.fc1_w, d_mlp, N, inter_size, D);
        qwen4_vision_bias_gelu_tanh_kernel<<<((size_t)N * inter_size + 255) / 256, 256, 0, stream>>>(
            d_mlp, l.fc1_b, N, inter_size);
        gemm(d_mlp, l.fc2_w, d_proj, N, D, inter_size);
        qwen4_vision_bias_residual_kernel<<<((size_t)N * D + 255) / 256, 256, 0, stream>>>(
            d_hidden, d_proj, l.fc2_b, N, D);
    }

    launch_vision_layernorm(d_hidden, merger_norm_w, merger_norm_b, d_norm, N, D, ln_eps, stream);
    launch_vision_spatial_merge(d_norm, d_merged, gh, gw, D, stream, 0);
    gemm(d_merged, merger_fc1_w, d_proj_h, M_tok, M_D, M_D);
    vision_bias_gelu_kernel<<<((size_t)M_tok * M_D + 255) / 256, 256, 0, stream>>>(
        d_proj_h, merger_fc1_b, M_tok, M_D);
    gemm(d_proj_h, merger_fc2_w, d_out_embeds, M_tok, text_hidden, M_D);
    qwen4_vision_add_bias_kernel<<<((size_t)M_tok * text_hidden + 255) / 256, 256, 0, stream>>>(
        d_out_embeds, merger_fc2_b, M_tok, text_hidden);

    CHECK_CUDA_V(cudaStreamSynchronize(stream));
    cudaFree(d_patches_f32); cudaFree(d_patches); cudaFree(d_patch_out);
    cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_attn); cudaFree(d_proj); cudaFree(d_mlp); cudaFree(d_merged); cudaFree(d_proj_h);
}

}
