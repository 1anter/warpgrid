#include "models/ergo/cuda/dspark.hpp"
#include "json.hpp"
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ink {

#define ERGODS_CUDA_CHECK(call)                                                                      \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            throw std::runtime_error(std::string("ErgoDSpark CUDA error at ") + __FILE__ + ":" +     \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(_e));      \
        }                                                                                            \
    } while (0)

__device__ __forceinline__ float ergods_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFF, v, off);
    return v;
}

__global__ static void ergods_rmsnorm_1centered_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int D, float eps) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* yr = out + (size_t)row * D;
    __shared__ float smem[32];
    float ss = 0.0f;
    int D8 = D >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 xv = x4[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(xb[j]);
            ss += f.x * f.x + f.y * f.y;
        }
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    ss = ergods_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    float tot = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = ergods_warp_sum(tot);
    if (threadIdx.x == 0) smem[0] = tot;
    __syncthreads();
    float inv = rsqrtf(smem[0] / (float)D + eps);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* y4 = reinterpret_cast<uint4*>(yr);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 yv;
        __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            yb[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        y4[i] = yv;
    }
}

__global__ static void ergods_add_rmsnorm_1centered_kernel(
    __nv_bfloat16* __restrict__ res, const __nv_bfloat16* __restrict__ add_src,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, int D, float eps) {
    int row = blockIdx.x;
    __nv_bfloat16* rr = res + (size_t)row * D;
    const __nv_bfloat16* ar = add_src + (size_t)row * D;
    __nv_bfloat16* yr = out + (size_t)row * D;
    __shared__ float smem[32];
    int D8 = D >> 3;
    uint4* r4 = reinterpret_cast<uint4*>(rr);
    const uint4* a4 = reinterpret_cast<const uint4*>(ar);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* y4 = reinterpret_cast<uint4*>(yr);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 rv = r4[i];
        uint4 av = a4[i];
        __nv_bfloat162* rb = reinterpret_cast<__nv_bfloat162*>(&rv);
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 rf = __bfloat1622float2(rb[j]);
            float2 af = __bfloat1622float2(ab[j]);
            float x0 = rf.x + af.x, x1 = rf.y + af.y;
            rb[j] = __floats2bfloat162_rn(x0, x1);
            ss += x0 * x0 + x1 * x1;
        }
        r4[i] = rv;
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    ss = ergods_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    float tot = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = ergods_warp_sum(tot);
    if (threadIdx.x == 0) smem[0] = tot;
    __syncthreads();
    float inv = rsqrtf(smem[0] / (float)D + eps);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 rv = r4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 yv;
        __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(rb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            yb[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        y4[i] = yv;
    }
}

__global__ static void ergods_concat_taps_kernel(
    const __nv_bfloat16* __restrict__ taps, int stride,
    __nv_bfloat16* __restrict__ out, int T, int D, int n_taps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (idx >= n_taps * D || t >= T) return;
    int tap = idx / D;
    int d = idx % D;
    out[(size_t)t * (n_taps * D) + idx] = taps[((size_t)tap * stride + t) * D + d];
}

__global__ static void ergods_embed_block_kernel(
    const int32_t* __restrict__ d_anchor_tok, int32_t mask_id,
    const __nv_bfloat16* __restrict__ embed_w, __nv_bfloat16* __restrict__ out, int B, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int b = idx / D;
    int d = idx % D;
    int32_t tok = (b == 0) ? *d_anchor_tok : mask_id;
    out[idx] = embed_w[(size_t)tok * D + d];
}

__global__ static void ergods_head_norm_rope_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    int T, int H, int HD, int start_pos, const int32_t* __restrict__ d_start_pos,
    float theta, float eps, bool interleaved) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int sp = d_start_pos ? *d_start_pos : start_pos;
    __nv_bfloat16* row = x + ((size_t)t * H + h) * HD;
    __shared__ float smem[32];
    __shared__ float buf[128];

    float v = __bfloat162float(row[d]);
    float ss = ergods_warp_sum(v * v);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    float tot = (d < 4) ? smem[d] : 0.0f;
    if (wid == 0) tot = ergods_warp_sum(tot);
    if (d == 0) smem[0] = tot;
    __syncthreads();
    float inv = rsqrtf(smem[0] / (float)HD + eps);
    buf[d] = v * inv * __bfloat162float(w[d]);
    __syncthreads();

    int half = HD / 2;
    if (d < half) {
        float freq = powf(theta, -2.0f * (float)d / (float)HD);
        float ang = (float)(sp + t) * freq;
        float c = cosf(ang), s = sinf(ang);
        if (interleaved) {
            int j0 = d * 2, j1 = j0 + 1;
            float x0 = buf[j0], x1 = buf[j1];
            row[j0] = __float2bfloat16(x0 * c - x1 * s);
            row[j1] = __float2bfloat16(x1 * c + x0 * s);
        } else {
            float x0 = buf[d], x1 = buf[d + half];
            row[d] = __float2bfloat16(x0 * c - x1 * s);
            row[d + half] = __float2bfloat16(x1 * c + x0 * s);
        }
    }
}

__global__ static void ergods_store_ring_kv_kernel(
    const __nv_bfloat16* __restrict__ k_in, const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache, __nv_bfloat16* __restrict__ v_cache,
    int T, int start_pos, int cap, int kv_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kv_dim) return;
    int t = idx / kv_dim;
    int d = idx % kv_dim;
    int pos = (start_pos + t) % cap;
    k_cache[(size_t)pos * kv_dim + d] = k_in[idx];
    v_cache[(size_t)pos * kv_dim + d] = v_in[idx];
}

__global__ static void ergods_gather_fp8_rows_kernel(
    const uint8_t* __restrict__ w_fp8, const float* __restrict__ w_scale,
    const int32_t* __restrict__ ids, __nv_bfloat16* __restrict__ dst, int M, int D) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * D;
    if (idx >= total) return;
    int row = (int)(idx / D);
    int d = (int)(idx % D);
    int32_t src_row = ids[row];
    __nv_fp8_e4m3 q;
    q.__x = w_fp8[(size_t)src_row * D + d];
    dst[idx] = __float2bfloat16((float)q * w_scale[src_row]);
}

__global__ static void ergods_gather_bf16_rows_kernel(
    const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ dst, int M, int D) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * D;
    if (idx >= total) return;
    int row = (int)(idx / D);
    int d = (int)(idx % D);
    dst[idx] = src[(size_t)ids[row] * D + d];
}

__global__ static void ergods_fill_bf16_kernel(__nv_bfloat16* dst, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(val);
}

__global__ static void ergods_copy_markov_row_kernel(
    const __nv_bfloat16* __restrict__ w1, const int32_t* __restrict__ d_tok,
    __nv_bfloat16* __restrict__ out, int rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rank) {
        int32_t tok = *d_tok;
        out[i] = w1[(size_t)tok * rank + i];
    }
}

__global__ static void ergods_add_bias_argmax_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ draft_to_target,
    int V,
    int32_t* __restrict__ out_tok,
    DraftTokenDist* __restrict__ out_q) {
    __shared__ float sm_val[32];
    __shared__ int32_t sm_idx[32];
    __shared__ float sm_gmax;
    float best_v = -1e38f;
    int32_t best_i = V;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(logits[i]) + (bias ? __bfloat162float(bias[i]) : 0.0f);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFF, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFF, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sm_val[wid] = best_v; sm_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < nw) ? sm_val[lane] : -1e38f;
        best_i = (lane < nw) ? sm_idx[lane] : V;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFF, best_v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFF, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            int32_t clamped = (best_i >= 0 && best_i < V) ? best_i : 0;
            int32_t tgt = draft_to_target ? draft_to_target[clamped] : clamped;
            *out_tok = tgt;
            sm_gmax = best_v;
        }
    }
    __syncthreads();
    if (out_q) {
        float gmax = sm_gmax;
        float lsum = 0.0f;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            float v = __bfloat162float(logits[i]) + (bias ? __bfloat162float(bias[i]) : 0.0f);
            float d = v - gmax;
            if (d > -20.0f) lsum += expf(d);
        }
        lsum = ergods_warp_sum(lsum);
        if (lane == 0) sm_val[wid] = lsum;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < nw) ? sm_val[lane] : 0.0f;
            tot = ergods_warp_sum(tot);
            if (lane == 0) {
                float p1 = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
                out_q->count = 1;
                out_q->ids[0] = *out_tok;
                out_q->probs[0] = p1;
                out_q->pre_conf = p1;
            }
        }
    }
}

ErgoDSpark::~ErgoDSpark() {
    for (void* p : allocs) {
        if (p) cudaFree(p);
    }
    allocs.clear();
}

void* ErgoDSpark::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    ERGODS_CUDA_CHECK(cudaMalloc(&p, bytes));
    allocs.push_back(p);
    return p;
}

ErgoDsNvfp4 ErgoDSpark::quant_nvfp4(const __nv_bfloat16* w, int N, int K) {
    ErgoDsNvfp4 q;
    if (!use_nvfp4 || !w || (K % 16) != 0) return q;
    q.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 2)));
    q.sc = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 16)));
    launch_quantize_bf16_to_nvfp4(w, q.fp4, q.sc, N, K, stream);
    return q;
}

void ErgoDSpark::linear_proj(
    const __nv_bfloat16* X, const __nv_bfloat16* W_bf16, const ErgoDsNvfp4& W_fp4,
    __nv_bfloat16* Y, int M, int N, int K) {
    if (use_nvfp4 && W_fp4.fp4 && M <= 8) {
        launch_nvfp4_w4a16_gemm(X, W_fp4.fp4, W_fp4.sc, Y, nullptr, M, N, K, stream);
    } else {
        float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K, &alpha, W_bf16, CUDA_R_16BF, K, X, CUDA_R_16BF, K,
                     &beta, Y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

void ErgoDSpark::load(
    const std::string& dspark_dir,
    const __nv_bfloat16* embed_w,
    const uint8_t* lm_head_fp8,
    const float* lm_head_scale,
    const __nv_bfloat16* lm_head_bf16,
    int target_vocab_size,
    cublasHandle_t shared_cublas,
    cudaStream_t shared_stream,
    int max_seq_len,
    int max_ctx_chunk,
    int n_slots,
    const std::string& tokenizer_json_path,
    bool fast_nvfp4,
    std::function<void(const std::vector<int32_t>&, const int32_t*, __nv_bfloat16*)> gather_unembed_fn) {
    target_embed_w = embed_w;
    vocab_size = target_vocab_size;
    cublas = shared_cublas;
    stream = shared_stream;
    max_slots = std::max(1, n_slots);
    use_nvfp4 = false;
    if (const char* ev = std::getenv("WARPGRID_ERGO_DRAFT_NVFP4"); ev && ev[0] == '1') {
        use_nvfp4 = fast_nvfp4;
    }

    std::ifstream cf(dspark_dir + "/config.json");
    if (!cf) throw std::runtime_error("Cannot open Ergo-dspark config.json: " + dspark_dir);
    std::stringstream ss;
    ss << cf.rdbuf();
    auto cfg = json::parse(ss.str());

    num_layers = cfg["num_hidden_layers"].as_int(5);
    hidden_size = cfg["hidden_size"].as_int(8192);
    num_heads = cfg["num_attention_heads"].as_int(64);
    num_kv_heads = cfg["num_key_value_heads"].as_int(8);
    head_dim = cfg["head_dim"].as_int(128);
    inter_size = cfg["intermediate_size"].as_int(16384);
    block_size = cfg["block_size"].as_int(8);
    window_size = cfg["sliding_window"].as_int(32768);
    kv_cap = std::min(window_size, std::max(512, max_seq_len));
    rope_theta = (float)cfg["rope_theta"].as_double(1000000.0);
    rms_norm_eps = (float)cfg["rms_norm_eps"].as_double(1e-12);
    markov_rank = cfg["markov_rank"].as_int(256);
    if (cfg.contains("dflash_config") && cfg["dflash_config"].is_object()) {
        const auto& dc = cfg["dflash_config"];
        mask_id = dc["mask_token_id"].as_int(4);
        markov_rank = dc["markov_rank"].as_int(markov_rank);
        if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
            target_layer_ids.clear();
            for (const auto& x : dc["target_layer_ids"].arr) target_layer_ids.push_back(x.as_int());
        }
    }

    st.open(dspark_dir);
    std::vector<uint8_t> scratch;
    auto load_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
        void* p = st.load_to_gpu(name, scratch);
        return reinterpret_cast<__nv_bfloat16*>(p);
    };

    int n_taps = (int)target_layer_ids.size();
    ds_fc = load_bf16("fc.weight");
    ds_fc_fp4 = quant_nvfp4(ds_fc, hidden_size, n_taps * hidden_size);
    ds_hidden_norm = load_bf16("hidden_norm.weight");
    ds_final_norm = load_bf16("norm.weight");
    ds_markov_w1 = load_bf16("markov_head.markov_w1.weight");
    ds_markov_w2 = load_bf16("markov_head.markov_w2.weight");

    d_h_sel_ones = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)block_size * markov_rank));
    {
        float mk_scale = 1.0f;
        markov_enabled = true;
        if (const char* ev = std::getenv("WARPGRID_ERGO_NO_MARKOV"); ev && ev[0] == '1') {
            mk_scale = 0.0f;
            markov_enabled = false;
        }
        int n = block_size * markov_rank;
        ergods_fill_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(d_h_sel_ones, mk_scale, n);
    }

    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    layers.resize(num_layers);
    for (int l = 0; l < num_layers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = layers[l];
        lw.input_ln = load_bf16(p + "input_layernorm.weight");
        lw.post_ln = load_bf16(p + "post_attention_layernorm.weight");
        lw.q_norm = load_bf16(p + "self_attn.q_norm.weight");
        lw.k_norm = load_bf16(p + "self_attn.k_norm.weight");

        auto load_and_quant = [&](const std::string& tname, int N, int K, ErgoDsNvfp4& out_fp4, bool keep_bf16) -> __nv_bfloat16* {
            if (use_nvfp4 && !keep_bf16) {
                size_t nb = (size_t)N * (size_t)K * sizeof(__nv_bfloat16);
                if (scratch.size() < nb) scratch.resize(nb);
                st.read_into(tname, scratch.data(), nb);
                __nv_bfloat16* tmp = nullptr;
                ERGODS_CUDA_CHECK(cudaMalloc(&tmp, nb));
                ERGODS_CUDA_CHECK(cudaMemcpyAsync(tmp, scratch.data(), nb, cudaMemcpyHostToDevice, stream));
                out_fp4 = quant_nvfp4(tmp, N, K);
                ERGODS_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaFree(tmp);
                return nullptr;
            }
            __nv_bfloat16* w = load_bf16(tname);
            out_fp4 = quant_nvfp4(w, N, K);
            return w;
        };

        lw.q_proj = load_and_quant(p + "self_attn.q_proj.weight", q_dim, hidden_size, lw.q_fp4, false);
        lw.k_proj = load_and_quant(p + "self_attn.k_proj.weight", kv_dim, hidden_size, lw.k_fp4, true);
        lw.v_proj = load_and_quant(p + "self_attn.v_proj.weight", kv_dim, hidden_size, lw.v_fp4, true);
        lw.o_proj = load_and_quant(p + "self_attn.o_proj.weight", hidden_size, q_dim, lw.o_fp4, false);
        lw.gate_proj = load_and_quant(p + "mlp.gate_proj.weight", inter_size, hidden_size, lw.gate_fp4, false);
        lw.up_proj = load_and_quant(p + "mlp.up_proj.weight", inter_size, hidden_size, lw.up_fp4, false);
        if (use_nvfp4 && lw.gate_fp4.fp4 && lw.up_fp4.fp4) {
            size_t fp4_half = (size_t)inter_size * (hidden_size / 2);
            size_t sc_half = (size_t)inter_size * (hidden_size / 16);
            lw.gate_up_fp4.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(fp4_half * 2));
            lw.gate_up_fp4.sc = reinterpret_cast<uint8_t*>(gpu_alloc(sc_half * 2));
            ERGODS_CUDA_CHECK(cudaMemcpyAsync(lw.gate_up_fp4.fp4, lw.gate_fp4.fp4, fp4_half, cudaMemcpyDeviceToDevice, stream));
            ERGODS_CUDA_CHECK(cudaMemcpyAsync(lw.gate_up_fp4.fp4 + fp4_half, lw.up_fp4.fp4, fp4_half, cudaMemcpyDeviceToDevice, stream));
            ERGODS_CUDA_CHECK(cudaMemcpyAsync(lw.gate_up_fp4.sc, lw.gate_fp4.sc, sc_half, cudaMemcpyDeviceToDevice, stream));
            ERGODS_CUDA_CHECK(cudaMemcpyAsync(lw.gate_up_fp4.sc + sc_half, lw.up_fp4.sc, sc_half, cudaMemcpyDeviceToDevice, stream));
        }
        lw.down_proj = load_and_quant(p + "mlp.down_proj.weight", hidden_size, inter_size, lw.down_fp4, false);
    }

    int hot_v = 65536;
    if (const char* ev = std::getenv("WARPGRID_ERGO_DRAFT_VOCAB"); ev && ev[0] != '\0') {
        hot_v = std::max(16384, std::min(vocab_size, std::atoi(ev)));
    }
    auto hot_map = build_hot_draft_vocab_map(vocab_size, hot_v, tokenizer_json_path, vocab_size - 256);
    if (hot_map.empty()) {
        hot_map.resize(vocab_size);
        for (int i = 0; i < vocab_size; ++i) hot_map[i] = i;
    }
    draft_vocab_size = (int)hot_map.size();
    d_draft_to_target = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * draft_vocab_size));
    ERGODS_CUDA_CHECK(cudaMemcpy(d_draft_to_target, hot_map.data(), sizeof(int32_t) * draft_vocab_size, cudaMemcpyHostToDevice));

    __nv_bfloat16* tmp_unembed = nullptr;
    ERGODS_CUDA_CHECK(cudaMalloc(&tmp_unembed, sizeof(__nv_bfloat16) * (size_t)draft_vocab_size * hidden_size));
    {
        int64_t n = (int64_t)draft_vocab_size * hidden_size;
        int blocks = (int)((n + 255) / 256);
        if (gather_unembed_fn) {
            gather_unembed_fn(hot_map, d_draft_to_target, tmp_unembed);
        } else if (lm_head_fp8 && lm_head_scale) {
            ergods_gather_fp8_rows_kernel<<<blocks, 256, 0, stream>>>(
                lm_head_fp8, lm_head_scale, d_draft_to_target, tmp_unembed, draft_vocab_size, hidden_size);
        } else {
            ergods_gather_bf16_rows_kernel<<<blocks, 256, 0, stream>>>(
                lm_head_bf16, d_draft_to_target, tmp_unembed, draft_vocab_size, hidden_size);
        }
        if (use_nvfp4) {
            pruned_unembed_fp4 = quant_nvfp4(tmp_unembed, draft_vocab_size, hidden_size);
            ERGODS_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaFree(tmp_unembed);
            d_pruned_unembed = nullptr;
        } else {
            d_pruned_unembed = tmp_unembed;
            allocs.push_back(d_pruned_unembed);
        }
    }

    k_cache.resize(num_layers);
    v_cache.resize(num_layers);
    for (int l = 0; l < num_layers; ++l) {
        size_t bytes = sizeof(__nv_bfloat16) * (size_t)max_slots * kv_cap * kv_dim;
        k_cache[l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
        v_cache[l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
    }

    size_t mc = (size_t)std::max(max_ctx_chunk, 64);
    max_ctx_cap = (int)mc;
    d_ctx_cat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * n_taps * hidden_size));
    d_ctx_fc = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * hidden_size));
    d_ctx_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * hidden_size));
    d_ctx_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * kv_dim));
    d_ctx_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * kv_dim));

    d_res = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * hidden_size));
    d_x = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * hidden_size));
    d_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * q_dim));
    d_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * kv_dim));
    d_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * kv_dim));
    d_attn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * q_dim));
    d_proj_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * hidden_size));
    d_mlp_g = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * inter_size));
    d_mlp_u = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * inter_size));
    d_mlp_gu = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * 2 * inter_size));
    d_logits_bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * draft_vocab_size));
    d_top_v = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * block_size * 16));
    d_top_i = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * block_size * 16));
    d_anchor_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_slots));
    d_anchor_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_slots));
    d_draft_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_slots * block_size));
    d_sel_params = reinterpret_cast<DFlash2SelectParams*>(gpu_alloc(sizeof(DFlash2SelectParams) * max_slots));
    d_q_out = reinterpret_cast<DraftTokenDist*>(gpu_alloc(sizeof(DraftTokenDist) * max_slots * block_size));
    d_markov_bias = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)draft_vocab_size));
    d_markov_prev = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)markov_rank));
    if (draft_vocab_size == vocab_size) {
        d_markov_w2_pruned = ds_markov_w2;
    } else {
        d_markov_w2_pruned = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)draft_vocab_size * markov_rank));
        int64_t n = (int64_t)draft_vocab_size * markov_rank;
        ergods_gather_bf16_rows_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
            ds_markov_w2, d_draft_to_target, d_markov_w2_pruned, draft_vocab_size, markov_rank);
    }

    ERGODS_CUDA_CHECK(cudaStreamSynchronize(stream));
    loaded = true;
    std::fprintf(stderr, "[warpgrid-ergo] Loaded Ergo-dspark drafter (%d layers, D=%d, block=%d, hot_vocab=%d, nvfp4=%d, kv_cap=%d)\n",
                 num_layers, hidden_size, block_size, draft_vocab_size, (int)use_nvfp4, kv_cap);
}

void ErgoDSpark::store_context_kv(const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    if (!loaded || T <= 0) return;
    int n_taps = (int)target_layer_ids.size();
    int kv_dim = num_kv_heads * head_dim;
    int off = 0;
    while (off < T) {
        int cur_T = std::min(max_ctx_cap, T - off);
        ergods_concat_taps_kernel<<<dim3((n_taps * hidden_size + 255) / 256, cur_T), 256, 0, stream>>>(
            aux_taps + (size_t)off * hidden_size, aux_stride, d_ctx_cat, cur_T, hidden_size, n_taps);
        linear_proj(d_ctx_cat, ds_fc, ds_fc_fp4, d_ctx_fc, cur_T, hidden_size, n_taps * hidden_size);
        ergods_rmsnorm_1centered_kernel<<<cur_T, 256, 0, stream>>>(d_ctx_fc, ds_hidden_norm, d_ctx_norm, hidden_size, rms_norm_eps);

        for (int l = 0; l < num_layers; ++l) {
            const auto& lw = layers[l];
            linear_proj(d_ctx_norm, lw.k_proj, lw.k_fp4, d_ctx_k, cur_T, kv_dim, hidden_size);
            linear_proj(d_ctx_norm, lw.v_proj, lw.v_fp4, d_ctx_v, cur_T, kv_dim, hidden_size);
            static const bool inter_rope = []() {
                const char* ev = std::getenv("WARPGRID_ERGO_DRAFT_INTERLEAVED_ROPE");
                return ev && ev[0] == '1';
            }();
            ergods_head_norm_rope_kernel<<<dim3(cur_T, num_kv_heads), head_dim, 0, stream>>>(
                d_ctx_k, lw.k_norm, cur_T, num_kv_heads, head_dim, start_pos + off, nullptr, rope_theta, rms_norm_eps, inter_rope);
            __nv_bfloat16* kc = k_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
            __nv_bfloat16* vc = v_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
            int n = cur_T * kv_dim;
            ergods_store_ring_kv_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                d_ctx_k, d_ctx_v, kc, vc, cur_T, start_pos + off, kv_cap, kv_dim);
        }
        off += cur_T;
    }
}

void ErgoDSpark::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts,
    int slot_id, const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!loaded || num_draft <= 0) return;
    int nd = std::min(num_draft, block_size);
    if (nd <= 0) return;
    int B = nd; // DSpark sample_from_anchor=true: rows [0..nd-1] = [anchor, mask, ...] predict drafts[0..nd-1]
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    DFlash2SelectParams sp{};
    if (sel_params) {
        sp = *sel_params;
    } else {
        sp.inv_temp = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.softcap = 0.0f;
    }

    int32_t* d_at = d_anchor_tok + slot_id;
    int32_t* d_ap = d_anchor_pos + slot_id;
    int32_t* d_dt = d_draft_tok + (size_t)slot_id * block_size;
    DFlash2SelectParams* d_sp = d_sel_params + slot_id;
    DraftTokenDist* d_qo = d_q_out + (size_t)slot_id * block_size;

    ERGODS_CUDA_CHECK(cudaMemcpyAsync(d_at, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    ERGODS_CUDA_CHECK(cudaMemcpyAsync(d_ap, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    ERGODS_CUDA_CHECK(cudaMemcpyAsync(d_sp, &sp, sizeof(DFlash2SelectParams), cudaMemcpyHostToDevice, stream));

    {
        int n = B * hidden_size;
        ergods_embed_block_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            d_at, mask_id, target_embed_w, d_res, B, hidden_size);
    }

    for (int l = 0; l < num_layers; ++l) {
        const auto& lw = layers[l];
        if (l == 0) {
            ergods_rmsnorm_1centered_kernel<<<B, 256, 0, stream>>>(d_res, lw.input_ln, d_x, hidden_size, rms_norm_eps);
        }
        linear_proj(d_x, lw.q_proj, lw.q_fp4, d_q, B, q_dim, hidden_size);
        linear_proj(d_x, lw.k_proj, lw.k_fp4, d_k, B, kv_dim, hidden_size);
        linear_proj(d_x, lw.v_proj, lw.v_fp4, d_v, B, kv_dim, hidden_size);

        static const bool inter_rope = []() {
            const char* ev = std::getenv("WARPGRID_ERGO_DRAFT_INTERLEAVED_ROPE");
            return ev && ev[0] == '1';
        }();
        ergods_head_norm_rope_kernel<<<dim3(B, num_heads), head_dim, 0, stream>>>(
            d_q, lw.q_norm, B, num_heads, head_dim, 0, d_ap, rope_theta, rms_norm_eps, inter_rope);
        ergods_head_norm_rope_kernel<<<dim3(B, num_kv_heads), head_dim, 0, stream>>>(
            d_k, lw.k_norm, B, num_kv_heads, head_dim, 0, d_ap, rope_theta, rms_norm_eps, inter_rope);

        const __nv_bfloat16* kc = k_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
        const __nv_bfloat16* vc = v_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
        launch_dflash2_block_attn(
            d_q, d_k, d_v, kc, vc, d_attn_out,
            0, d_ap, B, kv_cap, window_size,
            num_heads, num_kv_heads, head_dim, stream);

        linear_proj(d_attn_out, lw.o_proj, lw.o_fp4, d_proj_out, B, hidden_size, q_dim);
        ergods_add_rmsnorm_1centered_kernel<<<B, 256, 0, stream>>>(d_res, d_proj_out, lw.post_ln, d_x, hidden_size, rms_norm_eps);

        if (use_nvfp4 && lw.gate_up_fp4.fp4 && B <= 8) {
            linear_proj(d_x, lw.gate_proj, lw.gate_up_fp4, d_mlp_gu, B, 2 * inter_size, hidden_size);
            launch_qwen4_swiglu_stacked(d_mlp_gu, d_mlp_g, B, inter_size, stream);
        } else {
            linear_proj(d_x, lw.gate_proj, lw.gate_fp4, d_mlp_g, B, inter_size, hidden_size);
            linear_proj(d_x, lw.up_proj, lw.up_fp4, d_mlp_u, B, inter_size, hidden_size);
            launch_qwen4_swiglu(d_mlp_g, d_mlp_u, d_mlp_g, B * inter_size, stream);
        }
        linear_proj(d_mlp_g, lw.down_proj, lw.down_fp4, d_proj_out, B, hidden_size, inter_size);

        if (l + 1 < num_layers) {
            ergods_add_rmsnorm_1centered_kernel<<<B, 256, 0, stream>>>(d_res, d_proj_out, layers[l + 1].input_ln, d_x, hidden_size, rms_norm_eps);
        } else {
            ergods_add_rmsnorm_1centered_kernel<<<nd, 256, 0, stream>>>(
                d_res, d_proj_out, ds_final_norm, d_x, hidden_size, rms_norm_eps);
        }
    }

    linear_proj(d_x, d_pruned_unembed, pruned_unembed_fp4, d_logits_bf16, nd, draft_vocab_size, hidden_size);
    const bool use_full_vocab_greedy = (sp.inv_temp == 0.0f && sp.softcap == 0.0f && sp.top_k == 0);
    if (use_full_vocab_greedy) {
        const float alpha = 1.0f, beta = 0.0f;
        for (int pos = 0; pos < nd; ++pos) {
            const int32_t* prev_tok_ptr = (pos == 0) ? d_at : (d_dt + pos - 1);
            const __nv_bfloat16* bias_ptr = nullptr;
            if (markov_enabled && ds_markov_w1 && d_markov_w2_pruned) {
                ergods_copy_markov_row_kernel<<<(markov_rank + 255) / 256, 256, 0, stream>>>(
                    ds_markov_w1, prev_tok_ptr, d_markov_prev, markov_rank);
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             draft_vocab_size, 1, markov_rank, &alpha,
                             d_markov_w2_pruned, CUDA_R_16BF, markov_rank,
                             d_markov_prev, CUDA_R_16BF, markov_rank, &beta,
                             d_markov_bias, CUDA_R_16BF, draft_vocab_size,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                bias_ptr = d_markov_bias;
            }
            ergods_add_bias_argmax_kernel<<<1, 512, 0, stream>>>(
                d_logits_bf16 + (size_t)pos * draft_vocab_size,
                bias_ptr,
                d_draft_to_target,
                draft_vocab_size,
                d_dt + pos,
                h_out_q ? (d_qo + pos) : nullptr);
        }
    } else {
        launch_dflash2_topk16_bf16(d_logits_bf16, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, stream);
        static const bool swap_mk = []() {
            const char* ev = std::getenv("WARPGRID_ERGO_SWAP_MARKOV");
            return ev && ev[0] == '1';
        }();
        launch_dflash2_select_path(
            d_at, d_top_v, d_top_i, d_h_sel_ones,
            swap_mk ? ds_markov_w2 : ds_markov_w1,
            swap_mk ? ds_markov_w1 : ds_markov_w2,
            d_dt, nd, markov_rank, stream, d_sp, d_qo);
    }

    ERGODS_CUDA_CHECK(cudaMemcpyAsync(h_out_drafts, d_dt, sizeof(int32_t) * nd, cudaMemcpyDeviceToHost, stream));
    if (h_out_q) {
        ERGODS_CUDA_CHECK(cudaMemcpyAsync(h_out_q, d_qo, sizeof(DraftTokenDist) * nd, cudaMemcpyDeviceToHost, stream));
    }
    ERGODS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace ink
