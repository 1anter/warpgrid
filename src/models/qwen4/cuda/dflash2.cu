#include "models/qwen4/cuda/dflash2.hpp"
#include "json.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ink {

#define Q4DF_CUDA_CHECK(call)                                                                        \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            throw std::runtime_error(std::string("Qwen4DF2 CUDA error at ") + __FILE__ + ":" +       \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(_e));      \
        }                                                                                            \
    } while (0)

__device__ __forceinline__ float q4df_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFF, v, off);
    return v;
}

__global__ static void q4df_rmsnorm_1centered_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int D, float eps) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* yr = out + (size_t)row * D;
    __shared__ float smem[32];
    float ss = 0.0f;
    if ((D & 7) == 0) {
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
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            float v = __bfloat162float(xr[i]);
            ss += v * v;
        }
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    ss = q4df_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    float tot = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = q4df_warp_sum(tot);
    if (threadIdx.x == 0) smem[0] = tot;
    __syncthreads();
    float inv = rsqrtf(smem[0] / (float)D + eps);
    if ((D & 7) == 0) {
        int D8 = D >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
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
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * __bfloat162float(w[i]));
        }
    }
}

__global__ static void q4df_concat_5taps_kernel(
    const __nv_bfloat16* __restrict__ taps, int stride,
    __nv_bfloat16* __restrict__ out, int T, int D, int n_taps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (idx >= n_taps * D || t >= T) return;
    int tap = idx / D;
    int d = idx % D;
    out[(size_t)t * (n_taps * D) + idx] = taps[((size_t)tap * stride + t) * D + d];
}

__global__ static void q4df_concat_5taps_batch_kernel(
    const __nv_bfloat16* __restrict__ taps, int stride,
    const int32_t* __restrict__ aux_idx,
    __nv_bfloat16* __restrict__ out, int T, int D, int n_taps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (idx >= n_taps * D || t >= T) return;
    int tap = idx / D;
    int d = idx % D;
    int src_t = aux_idx[t];
    out[(size_t)t * (n_taps * D) + idx] = taps[((size_t)tap * stride + src_t) * D + d];
}

__global__ static void q4df_embed_block_kernel(
    const int32_t* __restrict__ d_anchor_tok, int32_t mask_id,
    const __nv_bfloat16* __restrict__ embed_w, __nv_bfloat16* __restrict__ out, int B, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int b = idx / D;
    int d = idx % D;
    int32_t tok = (b == 0) ? *d_anchor_tok : mask_id;
    out[idx] = embed_w[(size_t)tok * D + d];
}

__global__ static void q4df_embed_pair_kernel(
    const __nv_bfloat16* __restrict__ anchor_emb,
    const __nv_bfloat16* __restrict__ mask_emb,
    __nv_bfloat16* __restrict__ out, int B, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int b = idx / D;
    int d = idx % D;
    out[idx] = (b == 0) ? anchor_emb[d] : mask_emb[d];
}

__global__ static void q4df_head_norm_rope_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    int T, int H, int HD, int start_pos, const int32_t* __restrict__ d_start_pos, float theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 128 threads = HD
    int sp = d_start_pos ? *d_start_pos : start_pos;
    __nv_bfloat16* row = x + ((size_t)t * H + h) * HD;
    __shared__ float smem[32];
    __shared__ float buf[128];

    float v = __bfloat162float(row[d]);
    float ss = q4df_warp_sum(v * v);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    float tot = (d < 4) ? smem[d] : 0.0f;
    if (wid == 0) tot = q4df_warp_sum(tot);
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
        float x0 = buf[d], x1 = buf[d + half];
        row[d] = __float2bfloat16(x0 * c - x1 * s);
        row[d + half] = __float2bfloat16(x1 * c + x0 * s);
    }
}

__global__ static void q4df_store_ring_kv_kernel(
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

__global__ static void q4df_head_norm_rope_batch_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    int T, int H, int HD, const int32_t* __restrict__ d_pos_arr, float theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = d_pos_arr[t];
    __nv_bfloat16* row = x + ((size_t)t * H + h) * HD;
    __shared__ float smem[32];
    __shared__ float buf[128];

    float v = __bfloat162float(row[d]);
    float ss = q4df_warp_sum(v * v);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    float tot = (d < 4) ? smem[d] : 0.0f;
    if (wid == 0) tot = q4df_warp_sum(tot);
    if (d == 0) smem[0] = tot;
    __syncthreads();
    float inv = rsqrtf(smem[0] / (float)HD + eps);
    buf[d] = v * inv * __bfloat162float(w[d]);
    __syncthreads();

    int half = HD / 2;
    if (d < half) {
        float freq = powf(theta, -2.0f * (float)d / (float)HD);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = buf[d], x1 = buf[d + half];
        row[d] = __float2bfloat16(x0 * c - x1 * s);
        row[d + half] = __float2bfloat16(x1 * c + x0 * s);
    }
}

__global__ static void q4df_store_ring_kv_batch_kernel(
    const __nv_bfloat16* __restrict__ k_in, const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache_base, __nv_bfloat16* __restrict__ v_cache_base,
    const int32_t* __restrict__ d_pos_arr, const int32_t* __restrict__ d_slot_arr,
    int T, int cap, int kv_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kv_dim) return;
    int t = idx / kv_dim;
    int d = idx % kv_dim;
    int slot = d_slot_arr[t];
    int pos = d_pos_arr[t] % cap;
    size_t dst = ((size_t)slot * cap + pos) * kv_dim + d;
    k_cache_base[dst] = k_in[idx];
    v_cache_base[dst] = v_in[idx];
}

// Fused residual add (dst += src) + 1-centered RMSNorm -> out (eliminates 10 kernel launches + 10 DRAM round-trips!)
__global__ static void q4df_add_rmsnorm_1centered_kernel(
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
    ss = q4df_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    float tot = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = q4df_warp_sum(tot);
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

__global__ static void q4df_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ dst, int M, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int row = idx / D;
    int d = idx % D;
    dst[idx] = src[(size_t)ids[row] * D + d];
}

__global__ static void q4df_gather_rows_u8_kernel(
    const uint8_t* __restrict__ src, const int32_t* __restrict__ ids,
    uint8_t* __restrict__ dst, int M, int row_bytes) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * (size_t)row_bytes;
    if (idx >= total) return;
    size_t row = idx / (size_t)row_bytes;
    size_t col = idx % (size_t)row_bytes;
    dst[idx] = src[(size_t)ids[row] * (size_t)row_bytes + col];
}

Qwen4DFlash2::~Qwen4DFlash2() {
    for (auto& arr : draft_graphs) {
        for (auto& g : arr) {
            if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        }
    }
    draft_graphs.clear();
    for (void* p : allocs) {
        if (p) cudaFree(p);
    }
    allocs.clear();
    if (h_anchor_embed_pin) {
        cudaFreeHost(h_anchor_embed_pin);
        h_anchor_embed_pin = nullptr;
    }
}

void* Qwen4DFlash2::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    Q4DF_CUDA_CHECK(cudaMalloc(&p, bytes));
    allocs.push_back(p);
    return p;
}

Qwen4Df2Nvfp4 Qwen4DFlash2::quant_nvfp4(const __nv_bfloat16* w, int N, int K) {
    Qwen4Df2Nvfp4 q;
    if (!use_nvfp4 || !w || (K % 16) != 0) return q;
    q.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 2)));
    q.sc  = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 16)));
    launch_quantize_bf16_to_nvfp4(w, q.fp4, q.sc, N, K, stream);
    return q;
}

void Qwen4DFlash2::linear_proj(
    const __nv_bfloat16* X, const __nv_bfloat16* W_bf16, const Qwen4Df2Nvfp4& W_fp4,
    __nv_bfloat16* Y, int M, int N, int K) {
    if (use_nvfp4 && W_fp4.fp4 && (M <= 8 || W_bf16 == nullptr)) {
        static int has_sm120 = -1;
        if (has_sm120 < 0) {
            int dev = 0, maj = 0, sms = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            has_sm120 = (maj >= 10 && sms >= 128) ? 1 : 0;
            if (has_sm120) init_qwen4_w4a4_scratch();
        }
        for (int off = 0; off < M; off += 8) {
            int cur_m = std::min(8, M - off);
            const __nv_bfloat16* cur_x = X + (size_t)off * K;
            __nv_bfloat16* cur_y = Y + (size_t)off * N;
            if (has_sm120 && cur_m >= 7 && (K % 128) == 0 && (N % 32) == 0 && K <= 8192) {
                launch_qwen4_nvfp4_w4a4_small_gemm(cur_x, W_fp4.fp4, W_fp4.sc, cur_y, cur_m, N, K, stream);
            } else {
                launch_nvfp4_w4a16_gemm(cur_x, W_fp4.fp4, W_fp4.sc, cur_y, nullptr, cur_m, N, K, stream);
            }
        }
    } else {
        float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K, &alpha, W_bf16, CUDA_R_16BF, K, X, CUDA_R_16BF, K,
                     &beta, Y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

void Qwen4DFlash2::load(
    const std::string& df2_dir,
    const __nv_bfloat16* embed_w,
    const __nv_bfloat16* unembed_w,
    int target_vocab_size,
    cublasHandle_t shared_cublas,
    cudaStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots,
    const std::string& tokenizer_json_path,
    bool fast_nvfp4,
    const uint16_t* host_embed_bf16,
    const uint16_t* host_unembed_bf16,
    bool low_mem_diet,
    const uint8_t* lm_head_fp4_src,
    const uint8_t* lm_head_sc_src,
    float lm_head_gscale,
    std::function<void(int32_t, __nv_bfloat16*)> embed_row_fn,
    bool free_bf16_after_nvfp4) {
    target_embed_w = embed_w;
    target_unembed_w = unembed_w;
    host_embed_w = host_embed_bf16;
    stream_embed_row_fn = std::move(embed_row_fn);
    pruned_unembed_gscale = 1.0f / 128.0f;
    pruned_unembed_custom_gscale = false;
    if (free_bf16_after_nvfp4) low_mem_diet = true;
    vocab_size = target_vocab_size;
    cublas = shared_cublas;
    stream = shared_stream;
    max_slots = std::max(1, n_slots);
    use_nvfp4 = fast_nvfp4;

    std::ifstream cf(df2_dir + "/config.json");
    if (!cf) throw std::runtime_error("Cannot open Qwen4 DFlash2 config.json: " + df2_dir);
    std::stringstream ss;
    ss << cf.rdbuf();
    auto cfg = json::parse(ss.str());

    num_layers = cfg["num_hidden_layers"].as_int(5);
    hidden_size = cfg["hidden_size"].as_int(2048);
    num_heads = cfg["num_attention_heads"].as_int(16);
    num_kv_heads = cfg["num_key_value_heads"].as_int(2);
    head_dim = cfg["head_dim"].as_int(128);
    inter_size = cfg["intermediate_size"].as_int(6144);
    window_size = cfg["sliding_window"].as_int(2048);
    kv_cap = window_size;
    rope_theta = (float)cfg["rope_theta"].as_double(10000000.0);
    rms_norm_eps = (float)cfg["rms_norm_eps"].as_double(1e-6);
    if (cfg.contains("dflash_config") && cfg["dflash_config"].is_object()) {
        const auto& dc = cfg["dflash_config"];
        block_size = dc["block_size"].as_int(8);
        group_size = dc["conv_group_size"].as_int(16);
        sel_rank = dc["selector_rank"].as_int(256);
        mask_id = dc["mask_token_id"].as_int(248077);
        if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
            target_layer_ids.clear();
            for (const auto& x : dc["target_layer_ids"].arr) target_layer_ids.push_back(x.as_int());
        }
    }

    st.open(df2_dir);
    std::vector<uint8_t> scratch;
    // Note: st.load_to_gpu() owns the returned GPU allocation in st.gpu_allocs_ (freed by st.close_all()).
    auto load_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
        void* p = st.load_to_gpu(name, scratch);
        return reinterpret_cast<__nv_bfloat16*>(p);
    };
    // RAII temporary GPU upload not registered in st.gpu_allocs_, for quantize-and-free weights.
    struct TempGpuBuf {
        void* ptr = nullptr;
        ~TempGpuBuf() { if (ptr) cudaFree(ptr); }
    };
    auto load_bf16_tmp = [&](const std::string& name) -> TempGpuBuf {
        const auto& m = st.info(name);
        TempGpuBuf buf;
        if (m.nbytes > 0) {
            if (scratch.size() < m.nbytes) scratch.resize(m.nbytes);
            st.read_slice(name, 0, scratch.data(), m.nbytes);
            Q4DF_CUDA_CHECK(cudaMalloc(&buf.ptr, m.nbytes));
            Q4DF_CUDA_CHECK(cudaMemcpy(buf.ptr, scratch.data(), m.nbytes, cudaMemcpyHostToDevice));
        }
        return buf;
    };
    // SPEC-17B: When use_nvfp4 is true for M<=8-only projections, quantize BF16 -> NVFP4 and
    // immediately free the temporary BF16 copy (~750 MiB VRAM saved on 6 GiB GPUs).
    auto load_m8_proj = [&](const std::string& name, int N, int K, __nv_bfloat16*& bf16_out, Qwen4Df2Nvfp4& fp4_out) {
        if (use_nvfp4 && (K % 16) == 0) {
            TempGpuBuf tmp = load_bf16_tmp(name);
            fp4_out = quant_nvfp4(reinterpret_cast<const __nv_bfloat16*>(tmp.ptr), N, K);
            Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
            bf16_out = nullptr;
        } else {
            bf16_out = load_bf16(name);
            fp4_out = quant_nvfp4(bf16_out, N, K);
        }
    };

    int n_taps = (int)target_layer_ids.size();
    if (low_mem_diet && use_nvfp4 && ((n_taps * hidden_size) % 16) == 0) {
        // SPEC-19A: Free 40 MiB BF16 fc.weight on low-mem GPUs (linear_proj tiles M>8 via NVFP4)
        load_m8_proj("fc.weight", hidden_size, n_taps * hidden_size, df2_fc, df2_fc_fp4);
    } else {
        df2_fc = load_bf16("fc.weight");
        df2_fc_fp4 = quant_nvfp4(df2_fc, hidden_size, n_taps * hidden_size);
    }
    df2_hidden_norm = load_bf16("hidden_norm.weight");
    df2_final_norm = load_bf16("norm.weight");
    load_m8_proj("candidate_selector.hidden_projection.weight", sel_rank, hidden_size, df2_sel_hproj, df2_sel_hproj_fp4);
    df2_sel_pred_cb = load_bf16("candidate_selector.predecessor_codebook");
    df2_sel_succ_cb = load_bf16("candidate_selector.successor_codebook");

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
        lw.attn_conv_base = load_bf16(p + "attention_conv.base_kernel");
        lw.mlp_conv_base = load_bf16(p + "mlp_conv.base_kernel");
        int dyn_out = 2 * 2 * (hidden_size / group_size);
        load_m8_proj(p + "attention_conv.kernel_projection.weight", dyn_out, hidden_size, lw.attn_conv_proj, lw.attn_conv_proj_fp4);
        load_m8_proj(p + "mlp_conv.kernel_projection.weight", dyn_out, hidden_size, lw.mlp_conv_proj, lw.mlp_conv_proj_fp4);

        // k_proj and v_proj: free 10 MiB BF16 in low-mem NVFP4 diet (linear_proj tiles M>8 via NVFP4)
        if (low_mem_diet && use_nvfp4 && (hidden_size % 16) == 0) {
            load_m8_proj(p + "self_attn.k_proj.weight", kv_dim, hidden_size, lw.k_proj, lw.k_fp4);
            load_m8_proj(p + "self_attn.v_proj.weight", kv_dim, hidden_size, lw.v_proj, lw.v_fp4);
        } else {
            lw.k_proj = load_bf16(p + "self_attn.k_proj.weight");
            lw.v_proj = load_bf16(p + "self_attn.v_proj.weight");
            lw.k_fp4 = quant_nvfp4(lw.k_proj, kv_dim, hidden_size);
            lw.v_fp4 = quant_nvfp4(lw.v_proj, kv_dim, hidden_size);
        }

        load_m8_proj(p + "self_attn.q_proj.weight", q_dim, hidden_size, lw.q_proj, lw.q_fp4);
        load_m8_proj(p + "self_attn.o_proj.weight", hidden_size, q_dim, lw.o_proj, lw.o_fp4);

        if (use_nvfp4 && (hidden_size % 16) == 0) {
            // Quantize gate and up directly into stacked gate_up_fp4 without retaining duplicate BF16 or separate fp4
            size_t fp4_half = (size_t)inter_size * (hidden_size / 2);
            size_t sc_half  = (size_t)inter_size * (hidden_size / 16);
            lw.gate_up_fp4.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(fp4_half * 2));
            lw.gate_up_fp4.sc  = reinterpret_cast<uint8_t*>(gpu_alloc(sc_half * 2));
            {
                TempGpuBuf tmp_g = load_bf16_tmp(p + "mlp.gate_proj.weight");
                launch_quantize_bf16_to_nvfp4(reinterpret_cast<const __nv_bfloat16*>(tmp_g.ptr),
                                              lw.gate_up_fp4.fp4, lw.gate_up_fp4.sc, inter_size, hidden_size, stream);
                Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            {
                TempGpuBuf tmp_u = load_bf16_tmp(p + "mlp.up_proj.weight");
                launch_quantize_bf16_to_nvfp4(reinterpret_cast<const __nv_bfloat16*>(tmp_u.ptr),
                                              lw.gate_up_fp4.fp4 + fp4_half, lw.gate_up_fp4.sc + sc_half,
                                              inter_size, hidden_size, stream);
                Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            lw.gate_proj = nullptr;
            lw.up_proj = nullptr;
        } else {
            lw.gate_proj = load_bf16(p + "mlp.gate_proj.weight");
            lw.up_proj = load_bf16(p + "mlp.up_proj.weight");
            lw.gate_fp4 = quant_nvfp4(lw.gate_proj, inter_size, hidden_size);
            lw.up_fp4 = quant_nvfp4(lw.up_proj, inter_size, hidden_size);
        }
        load_m8_proj(p + "mlp.down_proj.weight", hidden_size, inter_size, lw.down_proj, lw.down_fp4);
    }

    // Build Hot-64K draft LM head (special tokens start at 248044 in Qwen4)
    auto hot_map = build_hot_draft_vocab_map(vocab_size, 65536, tokenizer_json_path, 248044);
    draft_vocab_size = (int)hot_map.size();
    d_draft_to_target = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * draft_vocab_size));
    Q4DF_CUDA_CHECK(cudaMemcpy(d_draft_to_target, hot_map.data(), sizeof(int32_t) * draft_vocab_size, cudaMemcpyHostToDevice));
    if (target_unembed_w || host_unembed_bf16) {
        __nv_bfloat16* tmp_pruned = nullptr;
        const size_t pruned_bytes = sizeof(__nv_bfloat16) * (size_t)draft_vocab_size * hidden_size;
        if (use_nvfp4 && (hidden_size % 16) == 0) {
            Q4DF_CUDA_CHECK(cudaMalloc(&tmp_pruned, pruned_bytes));
        } else {
            d_pruned_unembed = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(pruned_bytes));
            tmp_pruned = d_pruned_unembed;
        }
        if (target_unembed_w) {
            int n = draft_vocab_size * hidden_size;
            q4df_gather_rows_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                target_unembed_w, d_draft_to_target, tmp_pruned, draft_vocab_size, hidden_size);
        } else {
            std::vector<uint16_t> h_pruned((size_t)draft_vocab_size * hidden_size);
            for (int r = 0; r < draft_vocab_size; ++r) {
                int32_t tid = hot_map[r];
                if (tid < 0 || tid >= vocab_size) tid = 0;
                std::memcpy(h_pruned.data() + (size_t)r * hidden_size,
                            host_unembed_bf16 + (size_t)tid * hidden_size,
                            sizeof(uint16_t) * (size_t)hidden_size);
            }
            Q4DF_CUDA_CHECK(cudaMemcpy(tmp_pruned, h_pruned.data(), pruned_bytes, cudaMemcpyHostToDevice));
        }
        pruned_unembed_fp4 = quant_nvfp4(tmp_pruned, draft_vocab_size, hidden_size);
        if (use_nvfp4 && (hidden_size % 16) == 0) {
            Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaFree(tmp_pruned);
            d_pruned_unembed = nullptr;
        }
    } else if (lm_head_fp4_src && lm_head_sc_src) {
        int fp4_row = hidden_size / 2;
        int sc_row  = hidden_size / 16;
        size_t fp4_bytes = (size_t)draft_vocab_size * (size_t)fp4_row;
        size_t sc_bytes  = (size_t)draft_vocab_size * (size_t)sc_row;
        pruned_unembed_fp4.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(fp4_bytes));
        pruned_unembed_fp4.sc  = reinterpret_cast<uint8_t*>(gpu_alloc(sc_bytes));
        q4df_gather_rows_u8_kernel<<<(unsigned)((fp4_bytes + 255) / 256), 256, 0, stream>>>(
            lm_head_fp4_src, d_draft_to_target, pruned_unembed_fp4.fp4, draft_vocab_size, fp4_row);
        q4df_gather_rows_u8_kernel<<<(unsigned)((sc_bytes + 255) / 256), 256, 0, stream>>>(
            lm_head_sc_src, d_draft_to_target, pruned_unembed_fp4.sc, draft_vocab_size, sc_row);
        pruned_unembed_gscale = lm_head_gscale;
        pruned_unembed_custom_gscale = true;
    } else {
        throw std::runtime_error("Qwen4DFlash2::load: requires target_unembed_w (VRAM), host_unembed_bf16 (Host), or NVFP4 lm_head_fp4_src");
    }

    // SPEC-17B / UMA streaming: Host-mmap or streamed embed_tokens lookup support (zero 970 MiB embed_w VRAM, CUDA-Graph-safe)
    if (!target_embed_w) {
        if (!host_embed_w && !stream_embed_row_fn) {
            throw std::runtime_error("Qwen4DFlash2::load: requires target_embed_w (VRAM), host_embed_bf16 (Host), or stream_embed_row_fn");
        }
        const size_t row_bytes = sizeof(__nv_bfloat16) * (size_t)hidden_size;
        const size_t slots_bytes = row_bytes * (size_t)std::max(1, max_slots);
        d_anchor_embed = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(slots_bytes));
        d_mask_embed   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(row_bytes));
        int32_t mid = (mask_id >= 0 && mask_id < vocab_size) ? mask_id : 0;
        if (host_embed_w) {
            Q4DF_CUDA_CHECK(cudaMallocHost(&h_anchor_embed_pin, slots_bytes));
            Q4DF_CUDA_CHECK(cudaMemcpy(d_mask_embed, host_embed_w + (size_t)mid * hidden_size, row_bytes, cudaMemcpyHostToDevice));
        } else {
            stream_embed_row_fn(mid, d_mask_embed);
        }
    }

    // Allocate per-slot KV caches
    k_cache.resize(num_layers);
    v_cache.resize(num_layers);
    for (int l = 0; l < num_layers; ++l) {
        size_t bytes = sizeof(__nv_bfloat16) * (size_t)max_slots * kv_cap * kv_dim;
        k_cache[l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
        v_cache[l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
    }

    // Allocate workspace (SPEC-19A: cap context scratch to 64 tokens in low-mem diet; store_context_kv chunks T)
    size_t mc = (low_mem_diet && use_nvfp4)
        ? (size_t)std::max(64, std::min(max_ctx_chunk, 64))
        : (size_t)std::max(max_ctx_chunk, 64);
    max_ctx_cap = (int)mc;
    d_ctx_cat  = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * n_taps * hidden_size));
    d_ctx_fc   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * hidden_size));
    d_ctx_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * hidden_size));
    d_ctx_k    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * kv_dim));
    d_ctx_v    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * mc * kv_dim));
    d_ctx_aux_idx = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * mc));
    d_ctx_pos     = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * mc));
    d_ctx_slot    = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * mc));
    h_ctx_aux_idx.resize(mc);
    h_ctx_pos.resize(mc);
    h_ctx_slot.resize(mc);

    d_res      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * hidden_size));
    d_x        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * hidden_size));
    d_xc       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * hidden_size));
    d_dyn      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * 512));
    d_q        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * q_dim));
    d_k        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * kv_dim));
    d_v        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * kv_dim));
    d_attn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * q_dim));
    d_proj_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * hidden_size));
    d_mlp_g    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * inter_size));
    d_mlp_u    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * inter_size));
    d_mlp_gu   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * 2 * inter_size));
    d_h_sel    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * sel_rank));
    d_logits_bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * block_size * draft_vocab_size));
    d_top_v    = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * block_size * 16));
    d_top_i    = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * block_size * 16));
    d_anchor_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_slots));
    d_anchor_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_slots));
    d_draft_tok  = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_slots * block_size));
    d_sel_params = reinterpret_cast<DFlash2SelectParams*>(gpu_alloc(sizeof(DFlash2SelectParams) * max_slots));
    d_q_out      = reinterpret_cast<DraftTokenDist*>(gpu_alloc(sizeof(DraftTokenDist) * max_slots * block_size));
    draft_graphs.assign(max_slots, {});

    Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
    loaded = true;
    fprintf(stderr, "[warpgrid-qwen4] Loaded DFlash2 drafter (%d layers, block=%d, hot_vocab=%d, nvfp4=%d)\n",
            num_layers, block_size, draft_vocab_size, (int)use_nvfp4);
}

void Qwen4DFlash2::store_context_kv(const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    if (!loaded || T <= 0) return;
    int n_taps = (int)target_layer_ids.size();
    int kv_dim = num_kv_heads * head_dim;
    const int chunk_cap = std::max(1, max_ctx_cap);
    for (int off = 0; off < T; off += chunk_cap) {
        int cur_T = std::min(T - off, chunk_cap);
        const __nv_bfloat16* cur_taps = aux_taps + (size_t)off * hidden_size;
        int cur_start = start_pos + off;
        q4df_concat_5taps_kernel<<<dim3((n_taps * hidden_size + 255) / 256, cur_T), 256, 0, stream>>>(
            cur_taps, aux_stride, d_ctx_cat, cur_T, hidden_size, n_taps);
        linear_proj(d_ctx_cat, df2_fc, df2_fc_fp4, d_ctx_fc, cur_T, hidden_size, n_taps * hidden_size);
        q4df_rmsnorm_1centered_kernel<<<cur_T, 256, 0, stream>>>(d_ctx_fc, df2_hidden_norm, d_ctx_norm, hidden_size, rms_norm_eps);

        for (int l = 0; l < num_layers; ++l) {
            const auto& lw = layers[l];
            linear_proj(d_ctx_norm, lw.k_proj, lw.k_fp4, d_ctx_k, cur_T, kv_dim, hidden_size);
            linear_proj(d_ctx_norm, lw.v_proj, lw.v_fp4, d_ctx_v, cur_T, kv_dim, hidden_size);
            q4df_head_norm_rope_kernel<<<dim3(cur_T, num_kv_heads), head_dim, 0, stream>>>(
                d_ctx_k, lw.k_norm, cur_T, num_kv_heads, head_dim, cur_start, nullptr, rope_theta, rms_norm_eps);
            __nv_bfloat16* kc = k_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
            __nv_bfloat16* vc = v_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
            int n = cur_T * kv_dim;
            q4df_store_ring_kv_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                d_ctx_k, d_ctx_v, kc, vc, cur_T, cur_start, kv_cap, kv_dim);
        }
    }
}

void Qwen4DFlash2::store_context_kv_batch(
    const __nv_bfloat16* aux_taps, int aux_stride,
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    if (!loaded || B <= 0) return;
    if (B == 1) {
        if (counts[0] > 0) {
            store_context_kv(aux_taps + (size_t)aux_tok_offsets[0] * hidden_size, aux_stride,
                             counts[0], start_pos[0], slot_ids[0]);
        }
        return;
    }
    int total = 0;
    for (int b = 0; b < B; ++b) {
        if (counts[b] > 0) total += counts[b];
    }
    if (total <= 0) return;
    if (total > max_ctx_cap) {
        for (int b = 0; b < B; ++b) {
            if (counts[b] > 0) {
                store_context_kv(aux_taps + (size_t)aux_tok_offsets[b] * hidden_size, aux_stride,
                                 counts[b], start_pos[b], slot_ids[b]);
            }
        }
        return;
    }
    int idx = 0;
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < counts[b]; ++j) {
            h_ctx_aux_idx[idx] = aux_tok_offsets[b] + j;
            h_ctx_pos[idx]     = start_pos[b] + j;
            h_ctx_slot[idx]    = slot_ids[b];
            ++idx;
        }
    }
    Q4DF_CUDA_CHECK(cudaMemcpyAsync(d_ctx_aux_idx, h_ctx_aux_idx.data(), sizeof(int32_t) * total, cudaMemcpyHostToDevice, stream));
    Q4DF_CUDA_CHECK(cudaMemcpyAsync(d_ctx_pos,     h_ctx_pos.data(),     sizeof(int32_t) * total, cudaMemcpyHostToDevice, stream));
    Q4DF_CUDA_CHECK(cudaMemcpyAsync(d_ctx_slot,    h_ctx_slot.data(),    sizeof(int32_t) * total, cudaMemcpyHostToDevice, stream));

    int n_taps = (int)target_layer_ids.size();
    int kv_dim = num_kv_heads * head_dim;
    q4df_concat_5taps_batch_kernel<<<dim3((n_taps * hidden_size + 255) / 256, total), 256, 0, stream>>>(
        aux_taps, aux_stride, d_ctx_aux_idx, d_ctx_cat, total, hidden_size, n_taps);
    linear_proj(d_ctx_cat, df2_fc, df2_fc_fp4, d_ctx_fc, total, hidden_size, n_taps * hidden_size);
    q4df_rmsnorm_1centered_kernel<<<total, 256, 0, stream>>>(d_ctx_fc, df2_hidden_norm, d_ctx_norm, hidden_size, rms_norm_eps);

    int n_kv = total * kv_dim;
    for (int l = 0; l < num_layers; ++l) {
        const auto& lw = layers[l];
        linear_proj(d_ctx_norm, lw.k_proj, lw.k_fp4, d_ctx_k, total, kv_dim, hidden_size);
        linear_proj(d_ctx_norm, lw.v_proj, lw.v_fp4, d_ctx_v, total, kv_dim, hidden_size);
        q4df_head_norm_rope_batch_kernel<<<dim3(total, num_kv_heads), head_dim, 0, stream>>>(
            d_ctx_k, lw.k_norm, total, num_kv_heads, head_dim, d_ctx_pos, rope_theta, rms_norm_eps);
        q4df_store_ring_kv_batch_kernel<<<(n_kv + 255) / 256, 256, 0, stream>>>(
            d_ctx_k, d_ctx_v, k_cache[l], v_cache[l], d_ctx_pos, d_ctx_slot, total, kv_cap, kv_dim);
    }
}

void Qwen4DFlash2::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                                const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    draft_tokens_batch(&anchor_tok, &anchor_pos, &slot_id, 1, num_draft, h_out_drafts, sel_params, h_out_q);
}

void Qwen4DFlash2::draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                                      int B_seq, int num_draft, int32_t* h_out_drafts_flat,
                                      const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q_flat) {
    if (B_seq <= 0) return;
    int B = std::min(num_draft + 1, block_size);
    int nd = B - 1;
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    for (int bi = 0; bi < B_seq; ++bi) {
        int slot_id = h_slots[bi];
        int32_t anchor_tok = h_anchors[bi];
        int32_t anchor_pos = h_pos[bi];
        DFlash2SelectParams sp{};
        if (h_sel_params) {
            sp = h_sel_params[bi];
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

        Q4DF_CUDA_CHECK(cudaMemcpyAsync(d_at, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4DF_CUDA_CHECK(cudaMemcpyAsync(d_ap, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4DF_CUDA_CHECK(cudaMemcpyAsync(d_sp, &sp, sizeof(DFlash2SelectParams), cudaMemcpyHostToDevice, stream));
        __nv_bfloat16* d_ae = d_anchor_embed ? (d_anchor_embed + (size_t)slot_id * hidden_size) : nullptr;
        if (!target_embed_w && host_embed_w) {
            int32_t aid = (anchor_tok >= 0 && anchor_tok < vocab_size) ? anchor_tok : 0;
            const size_t row_bytes = sizeof(__nv_bfloat16) * (size_t)hidden_size;
            uint16_t* h_ae = h_anchor_embed_pin + (size_t)slot_id * hidden_size;
            std::memcpy(h_ae, host_embed_w + (size_t)aid * hidden_size, row_bytes);
            Q4DF_CUDA_CHECK(cudaMemcpyAsync(d_ae, h_ae, row_bytes, cudaMemcpyHostToDevice, stream));
        } else if (!target_embed_w && stream_embed_row_fn) {
            stream_embed_row_fn(anchor_tok, d_ae);
        }

        auto run_draft_gpu = [&]() {
            {
                int n = B * hidden_size;
                if (target_embed_w) {
                    q4df_embed_block_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                        d_at, mask_id, target_embed_w, d_res, B, hidden_size);
                } else {
                    q4df_embed_pair_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                        d_ae, d_mask_embed, d_res, B, hidden_size);
                }
            }

            for (int l = 0; l < num_layers; ++l) {
                const auto& lw = layers[l];
                if (l == 0) {
                    q4df_rmsnorm_1centered_kernel<<<B, 256, 0, stream>>>(d_res, lw.input_ln, d_x, hidden_size, rms_norm_eps);
                }
                {
                    int dyn_out = 2 * 2 * (hidden_size / group_size);
                    linear_proj(d_x, lw.attn_conv_proj, lw.attn_conv_proj_fp4, d_dyn, B, dyn_out, hidden_size);
                    launch_dflash2_grouped_dyn_conv(d_x, lw.attn_conv_base, d_dyn, d_xc, B, hidden_size, group_size, 0, stream);
                }
                linear_proj(d_xc, lw.q_proj, lw.q_fp4, d_q, B, q_dim, hidden_size);
                linear_proj(d_xc, lw.k_proj, lw.k_fp4, d_k, B, kv_dim, hidden_size);
                linear_proj(d_xc, lw.v_proj, lw.v_fp4, d_v, B, kv_dim, hidden_size);

                q4df_head_norm_rope_kernel<<<dim3(B, num_heads), head_dim, 0, stream>>>(
                    d_q, lw.q_norm, B, num_heads, head_dim, 0, d_ap, rope_theta, rms_norm_eps);
                q4df_head_norm_rope_kernel<<<dim3(B, num_kv_heads), head_dim, 0, stream>>>(
                    d_k, lw.k_norm, B, num_kv_heads, head_dim, 0, d_ap, rope_theta, rms_norm_eps);

                const __nv_bfloat16* kc = k_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
                const __nv_bfloat16* vc = v_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
                launch_dflash2_block_attn(
                    d_q, d_k, d_v, kc, vc, d_attn_out,
                    0, d_ap, B, kv_cap, window_size,
                    num_heads, num_kv_heads, head_dim, stream);

                linear_proj(d_attn_out, lw.o_proj, lw.o_fp4, d_proj_out, B, hidden_size, q_dim);
                launch_dflash2_grouped_dyn_conv(d_proj_out, lw.attn_conv_base + 2 * hidden_size, d_dyn, d_xc, B, hidden_size, group_size, 1, stream);
                q4df_add_rmsnorm_1centered_kernel<<<B, 256, 0, stream>>>(d_res, d_xc, lw.post_ln, d_x, hidden_size, rms_norm_eps);
                {
                    int dyn_out = 2 * 2 * (hidden_size / group_size);
                    linear_proj(d_x, lw.mlp_conv_proj, lw.mlp_conv_proj_fp4, d_dyn, B, dyn_out, hidden_size);
                    launch_dflash2_grouped_dyn_conv(d_x, lw.mlp_conv_base, d_dyn, d_xc, B, hidden_size, group_size, 0, stream);
                }
                if (use_nvfp4 && lw.gate_up_fp4.fp4 && B <= 8) {
                    linear_proj(d_xc, lw.gate_proj, lw.gate_up_fp4, d_mlp_gu, B, 2 * inter_size, hidden_size);
                    launch_qwen4_swiglu_stacked(d_mlp_gu, d_mlp_g, B, inter_size, stream);
                } else {
                    linear_proj(d_xc, lw.gate_proj, lw.gate_fp4, d_mlp_g, B, inter_size, hidden_size);
                    linear_proj(d_xc, lw.up_proj, lw.up_fp4, d_mlp_u, B, inter_size, hidden_size);
                    launch_qwen4_swiglu(d_mlp_g, d_mlp_u, d_mlp_g, B * inter_size, stream);
                }
                linear_proj(d_mlp_g, lw.down_proj, lw.down_fp4, d_proj_out, B, hidden_size, inter_size);
                launch_dflash2_grouped_dyn_conv(d_proj_out, lw.mlp_conv_base + 2 * hidden_size, d_dyn, d_xc, B, hidden_size, group_size, 1, stream);
                if (l + 1 < num_layers) {
                    q4df_add_rmsnorm_1centered_kernel<<<B, 256, 0, stream>>>(d_res, d_xc, layers[l + 1].input_ln, d_x, hidden_size, rms_norm_eps);
                } else {
                    q4df_add_rmsnorm_1centered_kernel<<<nd, 256, 0, stream>>>(
                        d_res + hidden_size, d_xc + hidden_size, df2_final_norm, d_x, hidden_size, rms_norm_eps);
                }
            }

            if (pruned_unembed_custom_gscale) {
                launch_qwen4_nvfp4_w4a16_scaled(
                    d_x, pruned_unembed_fp4.fp4, pruned_unembed_fp4.sc, pruned_unembed_gscale,
                    d_logits_bf16, nd, draft_vocab_size, hidden_size, stream);
            } else {
                linear_proj(d_x, d_pruned_unembed, pruned_unembed_fp4, d_logits_bf16, nd, draft_vocab_size, hidden_size);
            }
            launch_dflash2_topk16_bf16(d_logits_bf16, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, stream);

            linear_proj(d_x, df2_sel_hproj, df2_sel_hproj_fp4, d_h_sel, nd, sel_rank, hidden_size);
            launch_dflash2_select_path(
                d_at, d_top_v, d_top_i, d_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
                d_dt, nd, sel_rank, stream, d_sp, d_qo);
        };

        if (use_cuda_graph && slot_id >= 0 && slot_id < (int)draft_graphs.size() && B >= 2 && B <= 8) {
            if (!draft_graphs[slot_id][B]) {
                cudaGraph_t graph = nullptr;
                Q4DF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                run_draft_gpu();
                Q4DF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                Q4DF_CUDA_CHECK(cudaGraphInstantiate(&draft_graphs[slot_id][B], graph, nullptr, nullptr, 0));
                cudaGraphDestroy(graph);
            }
            Q4DF_CUDA_CHECK(cudaGraphLaunch(draft_graphs[slot_id][B], stream));
        } else {
            run_draft_gpu();
        }

        Q4DF_CUDA_CHECK(cudaMemcpyAsync(
            h_out_drafts_flat + (size_t)bi * num_draft, d_dt, sizeof(int32_t) * nd, cudaMemcpyDeviceToHost, stream));
        if (h_out_q_flat) {
            Q4DF_CUDA_CHECK(cudaMemcpyAsync(
                h_out_q_flat + (size_t)bi * num_draft, d_qo, sizeof(DraftTokenDist) * nd, cudaMemcpyDeviceToHost, stream));
        }
    }
    Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace ink
