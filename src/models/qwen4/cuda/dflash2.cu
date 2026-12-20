#include "models/qwen4/cuda/dflash2.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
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

Qwen4DFlash2::~Qwen4DFlash2() {
    if (h_anchor_embed_pin) {
        cudaFreeHost(h_anchor_embed_pin);
        h_anchor_embed_pin = nullptr;
    }
}

Qwen4Df2Nvfp4 Qwen4DFlash2::quant_nvfp4(const __nv_bfloat16* w, int N, int K) {
    Qwen4Df2Nvfp4 q;
    if (!use_nvfp4 || !w || (K % 16) != 0) return q;
    q.fp4 = reinterpret_cast<uint8_t*>(engine.gpu_alloc((size_t)N * (size_t)(K / 2)));
    q.sc = reinterpret_cast<uint8_t*>(engine.gpu_alloc((size_t)N * (size_t)(K / 16)));
    launch_quantize_bf16_to_nvfp4(w, q.fp4, q.sc, N, K, stream);
    return q;
}

void Qwen4DFlash2::linear_proj(
    const __nv_bfloat16* X, const __nv_bfloat16* W_bf16, const Qwen4Df2Nvfp4& W_fp4,
    __nv_bfloat16* Y, int M, int N, int K, cudaStream_t st) {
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
            const __nv_bfloat16* cur_x = X + (size_t)off * (size_t)K;
            __nv_bfloat16* cur_y = Y + (size_t)off * (size_t)N;
            if (has_sm120 && cur_m >= 7 && (K % 128) == 0 && (N % 32) == 0 && K <= 8192) {
                launch_qwen4_nvfp4_w4a4_small_gemm(cur_x, W_fp4.fp4, W_fp4.sc, cur_y, cur_m, N, K, st);
            } else {
                launch_nvfp4_w4a16_gemm(cur_x, W_fp4.fp4, W_fp4.sc, cur_y, nullptr, cur_m, N, K, st);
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

    auto pre_cfg = DFlash2Config::load_from_dir(df2_dir, DFlash2Config::qwen4_defaults());

    DFlash2CudaLoadOptions opts;
    opts.df2_dir = df2_dir;
    opts.defaults = DFlash2Config::qwen4_defaults();
    opts.target_vocab_size = target_vocab_size;
    opts.override_kv_cap = pre_cfg.sliding_window;
    opts.cublas = shared_cublas;
    opts.stream = shared_stream;
    opts.max_ctx_chunk = max_ctx_chunk;
    opts.ctx_cap_limit = (low_mem_diet && use_nvfp4) ? 64 : std::max(max_ctx_chunk, 64);
    opts.n_slots = n_slots;
    opts.use_bf16_default_weights = false;
    opts.allocate_default_mlp_scratch = true;
    opts.allocate_batch_ctx_buffers = true;
    opts.use_tensor_op_cublas = true;
    opts.max_graph_block = 8;

    DFlash2CudaTargetHooks hooks;
    hooks.load_weights = [this, low_mem_diet](SafetensorsFile& st, const DFlash2Config& c) {
        std::vector<uint8_t> scratch;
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
        auto load_m8_proj = [&](const std::string& name, int N, int K, __nv_bfloat16*& bf16_out, Qwen4Df2Nvfp4& fp4_out) {
            if (use_nvfp4 && (K % 16) == 0) {
                TempGpuBuf tmp = load_bf16_tmp(name);
                fp4_out = quant_nvfp4(reinterpret_cast<const __nv_bfloat16*>(tmp.ptr), N, K);
                Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
                bf16_out = nullptr;
            } else {
                bf16_out = engine.load_bf16(name);
                fp4_out = quant_nvfp4(bf16_out, N, K);
            }
        };

        const int n_taps = (int)c.target_layer_ids.size();
        const int D = c.hidden_size;
        const int q_dim = c.num_heads * c.head_dim;
        const int kv_dim = c.num_kv_heads * c.head_dim;
        const int I = c.intermediate_size;
        if (low_mem_diet && use_nvfp4 && ((n_taps * D) % 16) == 0) {
            load_m8_proj("fc.weight", D, n_taps * D, df2_fc, df2_fc_fp4);
        } else {
            df2_fc = engine.load_bf16("fc.weight");
            df2_fc_fp4 = quant_nvfp4(df2_fc, D, n_taps * D);
        }
        if (c.has_candidate_selector) {
            load_m8_proj("candidate_selector.hidden_projection.weight", c.selector_rank, D, df2_sel_hproj, df2_sel_hproj_fp4);
        }

        layers.resize((size_t)c.num_layers);
        for (int l = 0; l < c.num_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& lw = layers[(size_t)l];
            if (c.has_dynamic_conv) {
                const int dyn_out = c.dyn_conv_dim();
                load_m8_proj(p + "attention_conv.kernel_projection.weight", dyn_out, D, lw.attn_conv_proj, lw.attn_conv_proj_fp4);
                load_m8_proj(p + "mlp_conv.kernel_projection.weight", dyn_out, D, lw.mlp_conv_proj, lw.mlp_conv_proj_fp4);
            }
            if (low_mem_diet && use_nvfp4 && (D % 16) == 0) {
                load_m8_proj(p + "self_attn.k_proj.weight", kv_dim, D, lw.k_proj, lw.k_fp4);
                load_m8_proj(p + "self_attn.v_proj.weight", kv_dim, D, lw.v_proj, lw.v_fp4);
            } else {
                lw.k_proj = engine.load_bf16(p + "self_attn.k_proj.weight");
                lw.v_proj = engine.load_bf16(p + "self_attn.v_proj.weight");
                lw.k_fp4 = quant_nvfp4(lw.k_proj, kv_dim, D);
                lw.v_fp4 = quant_nvfp4(lw.v_proj, kv_dim, D);
            }
            load_m8_proj(p + "self_attn.q_proj.weight", q_dim, D, lw.q_proj, lw.q_fp4);
            load_m8_proj(p + "self_attn.o_proj.weight", D, q_dim, lw.o_proj, lw.o_fp4);

            if (use_nvfp4 && (D % 16) == 0) {
                const size_t fp4_half = (size_t)I * (size_t)(D / 2);
                const size_t sc_half = (size_t)I * (size_t)(D / 16);
                lw.gate_up_fp4.fp4 = reinterpret_cast<uint8_t*>(engine.gpu_alloc(fp4_half * 2));
                lw.gate_up_fp4.sc = reinterpret_cast<uint8_t*>(engine.gpu_alloc(sc_half * 2));
                {
                    TempGpuBuf tmp_g = load_bf16_tmp(p + "mlp.gate_proj.weight");
                    launch_quantize_bf16_to_nvfp4(reinterpret_cast<const __nv_bfloat16*>(tmp_g.ptr),
                                                  lw.gate_up_fp4.fp4, lw.gate_up_fp4.sc, I, D, stream);
                    Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                {
                    TempGpuBuf tmp_u = load_bf16_tmp(p + "mlp.up_proj.weight");
                    launch_quantize_bf16_to_nvfp4(reinterpret_cast<const __nv_bfloat16*>(tmp_u.ptr),
                                                  lw.gate_up_fp4.fp4 + fp4_half, lw.gate_up_fp4.sc + sc_half, I, D, stream);
                    Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                lw.gate_proj = nullptr;
                lw.up_proj = nullptr;
            } else {
                lw.gate_proj = engine.load_bf16(p + "mlp.gate_proj.weight");
                lw.up_proj = engine.load_bf16(p + "mlp.up_proj.weight");
                lw.gate_fp4 = quant_nvfp4(lw.gate_proj, I, D);
                lw.up_fp4 = quant_nvfp4(lw.up_proj, I, D);
            }
            load_m8_proj(p + "mlp.down_proj.weight", D, I, lw.down_proj, lw.down_fp4);
        }
    };

    hooks.prepare_anchor = [this](int32_t anchor_tok, int slot_id, cudaStream_t st) {
        if (target_embed_w) return;
        __nv_bfloat16* d_ae = d_anchor_embed + (size_t)slot_id * (size_t)hidden_size;
        if (host_embed_w) {
            int32_t aid = (anchor_tok >= 0 && anchor_tok < vocab_size) ? anchor_tok : 0;
            const size_t row_bytes = sizeof(__nv_bfloat16) * (size_t)hidden_size;
            uint16_t* h_ae = h_anchor_embed_pin + (size_t)slot_id * (size_t)hidden_size;
            std::memcpy(h_ae, host_embed_w + (size_t)aid * (size_t)hidden_size, row_bytes);
            Q4DF_CUDA_CHECK(cudaMemcpyAsync(d_ae, h_ae, row_bytes, cudaMemcpyHostToDevice, st));
        } else if (stream_embed_row_fn) {
            stream_embed_row_fn(anchor_tok, d_ae);
        }
    };
    hooks.embed_block = [this](const int32_t* d_at, int32_t mid, __nv_bfloat16* d_res, int B, int slot_id, cudaStream_t st) {
        if (target_embed_w) {
            dflash2_cuda::launch_fill_block_tokens(d_at, mid, engine.d_df2_tokens, B, st);
            dflash2_cuda::launch_embed_lookup(engine.d_df2_tokens, target_embed_w, d_res, B, hidden_size, vocab_size, st);
        } else {
            __nv_bfloat16* d_ae = d_anchor_embed + (size_t)slot_id * (size_t)hidden_size;
            dflash2_cuda::launch_embed_pair(d_ae, d_mask_embed, d_res, B, hidden_size, st);
        }
    };
    hooks.fc_proj = [this](const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) {
        linear_proj(X, df2_fc, df2_fc_fp4, Y, M, hidden_size, (int)target_layer_ids.size() * hidden_size, st);
    };
    hooks.attn_conv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) {
        const auto& lw = layers[(size_t)l];
        linear_proj(X, lw.attn_conv_proj, lw.attn_conv_proj_fp4, Y, M, engine.cfg.dyn_conv_dim(), hidden_size, st);
    };
    hooks.mlp_conv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) {
        const auto& lw = layers[(size_t)l];
        linear_proj(X, lw.mlp_conv_proj, lw.mlp_conv_proj_fp4, Y, M, engine.cfg.dyn_conv_dim(), hidden_size, st);
    };
    hooks.qkv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V, int M, cudaStream_t st) {
        const auto& lw = layers[(size_t)l];
        const int q_dim = num_heads * head_dim;
        const int kv_dim = num_kv_heads * head_dim;
        linear_proj(X, lw.q_proj, lw.q_fp4, Q, M, q_dim, hidden_size, st);
        linear_proj(X, lw.k_proj, lw.k_fp4, K, M, kv_dim, hidden_size, st);
        linear_proj(X, lw.v_proj, lw.v_fp4, V, M, kv_dim, hidden_size, st);
    };
    hooks.kv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* K, __nv_bfloat16* V, int M, cudaStream_t st) {
        const auto& lw = layers[(size_t)l];
        const int kv_dim = num_kv_heads * head_dim;
        linear_proj(X, lw.k_proj, lw.k_fp4, K, M, kv_dim, hidden_size, st);
        linear_proj(X, lw.v_proj, lw.v_fp4, V, M, kv_dim, hidden_size, st);
    };
    hooks.o_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) {
        const auto& lw = layers[(size_t)l];
        linear_proj(X, lw.o_proj, lw.o_fp4, Y, M, hidden_size, num_heads * head_dim, st);
    };
    hooks.mlp_forward = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int B, cudaStream_t st) {
        const auto& lw = layers[(size_t)l];
        if (use_nvfp4 && lw.gate_up_fp4.fp4 && (B <= 8 || lw.gate_proj == nullptr)) {
            linear_proj(X, lw.gate_proj, lw.gate_up_fp4, d_mlp_gu, B, 2 * inter_size, hidden_size, st);
            launch_qwen4_swiglu_stacked(d_mlp_gu, engine.d_mlp_g, B, inter_size, st);
        } else {
            linear_proj(X, lw.gate_proj, lw.gate_fp4, engine.d_mlp_g, B, inter_size, hidden_size, st);
            linear_proj(X, lw.up_proj, lw.up_fp4, engine.d_mlp_u, B, inter_size, hidden_size, st);
            launch_qwen4_swiglu(engine.d_mlp_g, engine.d_mlp_u, engine.d_mlp_g, B * inter_size, st);
        }
        linear_proj(engine.d_mlp_g, lw.down_proj, lw.down_fp4, Y, B, hidden_size, inter_size, st);
    };
    hooks.block_attn = [this](int, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                              const __nv_bfloat16* kc, const __nv_bfloat16* vc, __nv_bfloat16* out,
                              const int32_t* d_ap, int B, int cap, int win, cudaStream_t st) {
        if (win > 0) {
            launch_dflash2_block_attn(
                Q, K, V, kc, vc, out, 0, d_ap, B, cap, win,
                num_heads, num_kv_heads, head_dim, st);
        } else {
            dflash2_cuda::launch_block_attn(
                Q, K, V, kc, vc, out, d_ap, B, cap, 0,
                num_heads, num_kv_heads, head_dim, st);
        }
    };
    hooks.lm_head_and_topk = [this](const __nv_bfloat16* d_x, int nd, float* d_top_v, int32_t* d_top_i, cudaStream_t st) {
        if (pruned_unembed_custom_gscale) {
            launch_qwen4_nvfp4_w4a16_scaled(
                d_x, pruned_unembed_fp4.fp4, pruned_unembed_fp4.sc, pruned_unembed_gscale,
                d_logits_bf16, nd, draft_vocab_size, hidden_size, st);
        } else {
            linear_proj(d_x, d_pruned_unembed, pruned_unembed_fp4, d_logits_bf16, nd, draft_vocab_size, hidden_size, st);
        }
        if (engine.cfg.selector_top_k == 16) {
            launch_dflash2_topk16_bf16(d_logits_bf16, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, st);
        } else {
            dflash2_cuda::launch_topk_bf16(d_logits_bf16, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, engine.cfg.selector_top_k, st);
        }
    };
    hooks.sel_hproj = [this](const __nv_bfloat16* d_x, __nv_bfloat16* d_h_sel, int nd, cudaStream_t st) {
        linear_proj(d_x, df2_sel_hproj, df2_sel_hproj_fp4, d_h_sel, nd, sel_rank, hidden_size, st);
    };
    hooks.select_path = [](const int32_t* d_at, const float* d_top_v, const int32_t* d_top_i,
                           const __nv_bfloat16* d_h_sel, const __nv_bfloat16* d_pred_cb, const __nv_bfloat16* d_succ_cb,
                           int32_t* d_dt, const DFlash2SelectParams* d_sp, DraftTokenDist* d_qo,
                           int nd, int sr, int tk, cudaStream_t st) {
        if (sr > 0 && tk == 16) {
            launch_dflash2_select_path(d_at, d_top_v, d_top_i, d_h_sel, d_pred_cb, d_succ_cb, d_dt, nd, sr, st, d_sp, d_qo);
        } else {
            dflash2_cuda::launch_select_path(d_at, d_top_v, d_top_i, d_h_sel, d_pred_cb, d_succ_cb, d_dt, d_qo, nd, sr, tk, st);
        }
    };

    engine.use_cuda_graph = use_cuda_graph;
    engine.load(opts, std::move(hooks));

    num_layers = engine.cfg.num_layers;
    hidden_size = engine.cfg.hidden_size;
    num_heads = engine.cfg.num_heads;
    num_kv_heads = engine.cfg.num_kv_heads;
    head_dim = engine.cfg.head_dim;
    inter_size = engine.cfg.intermediate_size;
    block_size = engine.cfg.block_size;
    window_size = engine.cfg.sliding_window;
    kv_cap = engine.max_kv_cap;
    group_size = engine.cfg.conv_group_size;
    sel_rank = engine.cfg.selector_rank;
    mask_id = engine.cfg.mask_token_id;
    rope_theta = engine.cfg.rope_theta;
    rms_norm_eps = engine.cfg.rms_norm_eps;
    target_layer_ids = engine.cfg.target_layer_ids;
    k_cache = engine.k_cache;
    v_cache = engine.v_cache;
    use_cuda_graph = engine.use_cuda_graph;

    auto hot_map = build_hot_draft_vocab_map(vocab_size, 65536, tokenizer_json_path, 248044);
    draft_vocab_size = (int)hot_map.size();
    d_draft_to_target = reinterpret_cast<int32_t*>(engine.gpu_alloc(sizeof(int32_t) * (size_t)draft_vocab_size));
    Q4DF_CUDA_CHECK(cudaMemcpy(d_draft_to_target, hot_map.data(), sizeof(int32_t) * (size_t)draft_vocab_size, cudaMemcpyHostToDevice));
    if (target_unembed_w || host_unembed_bf16) {
        __nv_bfloat16* tmp_pruned = nullptr;
        const size_t pruned_bytes = sizeof(__nv_bfloat16) * (size_t)draft_vocab_size * (size_t)hidden_size;
        if (use_nvfp4 && (hidden_size % 16) == 0) {
            Q4DF_CUDA_CHECK(cudaMalloc(&tmp_pruned, pruned_bytes));
        } else {
            d_pruned_unembed = reinterpret_cast<__nv_bfloat16*>(engine.gpu_alloc(pruned_bytes));
            tmp_pruned = d_pruned_unembed;
        }
        if (target_unembed_w) {
            dflash2_cuda::launch_gather_rows_bf16(target_unembed_w, d_draft_to_target, tmp_pruned, draft_vocab_size, hidden_size, stream);
        } else {
            std::vector<uint16_t> h_pruned((size_t)draft_vocab_size * (size_t)hidden_size);
            for (int r = 0; r < draft_vocab_size; ++r) {
                int32_t tid = hot_map[(size_t)r];
                if (tid < 0 || tid >= vocab_size) tid = 0;
                std::memcpy(h_pruned.data() + (size_t)r * (size_t)hidden_size,
                            host_unembed_bf16 + (size_t)tid * (size_t)hidden_size,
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
        const int fp4_row = hidden_size / 2;
        const int sc_row = hidden_size / 16;
        const size_t fp4_bytes = (size_t)draft_vocab_size * (size_t)fp4_row;
        const size_t sc_bytes = (size_t)draft_vocab_size * (size_t)sc_row;
        pruned_unembed_fp4.fp4 = reinterpret_cast<uint8_t*>(engine.gpu_alloc(fp4_bytes));
        pruned_unembed_fp4.sc = reinterpret_cast<uint8_t*>(engine.gpu_alloc(sc_bytes));
        dflash2_cuda::launch_gather_rows_u8(lm_head_fp4_src, d_draft_to_target, pruned_unembed_fp4.fp4, draft_vocab_size, fp4_row, stream);
        dflash2_cuda::launch_gather_rows_u8(lm_head_sc_src, d_draft_to_target, pruned_unembed_fp4.sc, draft_vocab_size, sc_row, stream);
        pruned_unembed_gscale = lm_head_gscale;
        pruned_unembed_custom_gscale = true;
    } else {
        throw std::runtime_error("Qwen4DFlash2::load: requires target_unembed_w (VRAM), host_unembed_bf16 (Host), or NVFP4 lm_head_fp4_src");
    }

    if (!target_embed_w) {
        if (!host_embed_w && !stream_embed_row_fn) {
            throw std::runtime_error("Qwen4DFlash2::load: requires target_embed_w (VRAM), host_embed_bf16 (Host), or stream_embed_row_fn");
        }
        const size_t row_bytes = sizeof(__nv_bfloat16) * (size_t)hidden_size;
        const size_t slots_bytes = row_bytes * (size_t)std::max(1, max_slots);
        d_anchor_embed = reinterpret_cast<__nv_bfloat16*>(engine.gpu_alloc(slots_bytes));
        d_mask_embed = reinterpret_cast<__nv_bfloat16*>(engine.gpu_alloc(row_bytes));
        int32_t mid = (mask_id >= 0 && mask_id < vocab_size) ? mask_id : 0;
        if (host_embed_w) {
            Q4DF_CUDA_CHECK(cudaMallocHost(&h_anchor_embed_pin, slots_bytes));
            Q4DF_CUDA_CHECK(cudaMemcpy(d_mask_embed, host_embed_w + (size_t)mid * (size_t)hidden_size, row_bytes, cudaMemcpyHostToDevice));
        } else {
            stream_embed_row_fn(mid, d_mask_embed);
        }
    }

    d_mlp_gu = reinterpret_cast<__nv_bfloat16*>(engine.gpu_alloc(sizeof(__nv_bfloat16) * (size_t)block_size * 2u * (size_t)inter_size));
    d_logits_bf16 = reinterpret_cast<__nv_bfloat16*>(engine.gpu_alloc(sizeof(__nv_bfloat16) * (size_t)block_size * (size_t)draft_vocab_size));

    Q4DF_CUDA_CHECK(cudaStreamSynchronize(stream));
    loaded = true;
    fprintf(stderr, "[warpgrid-qwen4] Loaded DFlash2 drafter (%d layers, block=%d, hot_vocab=%d, nvfp4=%d)\n",
            num_layers, block_size, draft_vocab_size, (int)use_nvfp4);
}

void Qwen4DFlash2::store_context_kv(const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    engine.store_context_kv(aux_taps, aux_stride, T, start_pos, slot_id);
}

void Qwen4DFlash2::store_context_kv_batch(
    const __nv_bfloat16* aux_taps, int aux_stride,
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    engine.store_context_kv_batch(aux_taps, aux_stride, counts, start_pos, slot_ids, aux_tok_offsets, B);
}

void Qwen4DFlash2::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                                const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    engine.use_cuda_graph = use_cuda_graph;
    engine.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
}

void Qwen4DFlash2::draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                                      int B_seq, int num_draft, int32_t* h_out_drafts_flat,
                                      const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q_flat) {
    engine.use_cuda_graph = use_cuda_graph;
    engine.draft_tokens_batch(h_anchors, h_pos, h_slots, B_seq, num_draft, h_out_drafts_flat, h_sel_params, h_out_q_flat);
}

}
