#include "models/nemochonk/cuda/dflash2.cuh"
#include "cuda/kernels_exl3.cuh"
#include "models/inkling/cuda/kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink {

NemoChonkDf2Nvfp4 NemoChonkDFlash2Cuda::quant_nvfp4(const __nv_bfloat16* w, int N, int K) {
    NemoChonkDf2Nvfp4 q;
    if (!use_nvfp4 || !w || N <= 0 || K <= 0 || (K % 16) != 0) return q;
    q.fp4 = reinterpret_cast<uint8_t*>(engine.gpu_alloc((size_t)N * (size_t)(K / 2)));
    q.sc = reinterpret_cast<uint8_t*>(engine.gpu_alloc((size_t)N * (size_t)(K / 16)));
    launch_quantize_bf16_to_nvfp4(w, q.fp4, q.sc, N, K, stream);
    return q;
}

void NemoChonkDFlash2Cuda::linear_proj(
    const __nv_bfloat16* X, const __nv_bfloat16* W_bf16, const NemoChonkDf2Nvfp4& W_fp4,
    __nv_bfloat16* Y, int M, int N, int K, cudaStream_t st) {
    if (use_nvfp4 && W_fp4.fp4 && (M <= 8 || W_bf16 == nullptr)) {
        for (int off = 0; off < M; off += 8) {
            const int cur_m = std::min(8, M - off);
            const __nv_bfloat16* cur_x = X + (size_t)off * (size_t)K;
            __nv_bfloat16* cur_y = Y + (size_t)off * (size_t)N;
            launch_nvfp4_w4a16_gemm(cur_x, W_fp4.fp4, W_fp4.sc, cur_y, nullptr, cur_m, N, K, st);
        }
        return;
    }
    if (!W_bf16) {
        throw std::runtime_error("NemoChonk DFlash2: missing BF16 weight pointer for linear_proj");
    }
    engine.bf16_linear(X, W_bf16, Y, M, N, K);
}

void NemoChonkDFlash2Cuda::lm_head_f32(const __nv_bfloat16* X, float* Y, int M, cudaStream_t st) {
    const int D = cfg.hidden_size;
    if (target_lm_exl3_trellis) {
        cuda_exl3::launch_exl3_gemv_from_bf16(
            reinterpret_cast<const uint16_t*>(X), target_lm_exl3_trellis, target_lm_exl3_suh, target_lm_exl3_svh,
            d_exl3_xh, Y, (uint32_t)M, (uint32_t)hot_vocab, (uint32_t)D, (uint32_t)target_lm_exl3_bits, st,
            target_lm_exl3_n_major);
        return;
    }
    if (target_lm_fp8 && (target_lm_scale_f32 || target_lm_scale_u8)) {
        launch_nemochonk_mxfp8_linear_f32(
            X, target_lm_fp8, target_lm_scale_f32, target_lm_scale_u8,
            Y, M, hot_vocab, D, st);
        return;
    }
    if (!target_lm_bf16) {
        throw std::runtime_error("NemoChonk DFlash2: target lm_head has no supported weight pointer");
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t s = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        hot_vocab, M, D,
        &alpha,
        target_lm_bf16, CUDA_R_16BF, D,
        X, CUDA_R_16BF, D,
        &beta,
        Y, CUDA_R_32F, hot_vocab,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("NemoChonkDF2 cuBLAS error: " + std::to_string((int)s));
    }
}

void NemoChonkDFlash2Cuda::load(
    const std::string& df2_dir,
    const __nv_bfloat16* embed_bf16,
    const __nv_bfloat16* lm_bf16,
    const uint8_t* lm_fp8,
    const float* lm_scale_f32,
    const uint8_t* lm_scale_u8,
    int vocab_size,
    int vocab_local,
    int target_dim,
    int max_seq_len,
    cublasHandle_t shared_cublas,
    cudaStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots,
    const uint8_t* lm_exl3_trellis,
    const uint16_t* lm_exl3_suh,
    const uint16_t* lm_exl3_svh,
    int lm_exl3_bits,
    bool lm_exl3_n_major,
    int in_tp_size,
    int in_tp_rank,
    int vocab_start,
    bool draft_nvfp4,
    std::function<void(__nv_bfloat16*, size_t, cudaStream_t)> allreduce_bf16_fn,
    std::function<void(const float*, float*, size_t, cudaStream_t)> in_allgather_f32_fn) {
    target_lm_bf16 = lm_bf16;
    target_lm_fp8 = lm_fp8;
    target_lm_scale_f32 = lm_scale_f32;
    target_lm_scale_u8 = lm_scale_u8;
    target_lm_exl3_trellis = lm_exl3_trellis;
    target_lm_exl3_suh = lm_exl3_suh;
    target_lm_exl3_svh = lm_exl3_svh;
    target_lm_exl3_bits = lm_exl3_bits;
    target_lm_exl3_n_major = lm_exl3_n_major;
    target_vocab_size = vocab_size;
    target_vocab_local = (vocab_local > 0) ? vocab_local : vocab_size;
    target_vocab_start = std::max(0, vocab_start);
    tp_size = std::max(1, in_tp_size);
    tp_rank = std::clamp(in_tp_rank, 0, tp_size - 1);
    use_nvfp4 = draft_nvfp4;
    allgather_f32_fn = std::move(in_allgather_f32_fn);
    cublas = shared_cublas;
    stream = shared_stream;
    max_slots = std::max(1, n_slots);

    const bool has_exl3_lm = (target_lm_exl3_trellis != nullptr && target_lm_exl3_suh != nullptr &&
                              target_lm_exl3_svh != nullptr && target_lm_exl3_bits > 0);
    const bool has_fp8_lm = (target_lm_fp8 != nullptr && (target_lm_scale_f32 != nullptr || target_lm_scale_u8 != nullptr));
    if (!has_exl3_lm && !has_fp8_lm && target_lm_bf16 == nullptr) {
        throw std::runtime_error("NemoChonk DFlash2: target lm_head has no BF16, MXFP8, or EXL3 weight");
    }
    if (tp_size > 1 && (!allreduce_bf16_fn || !allgather_f32_fn)) {
        throw std::runtime_error("NemoChonk DFlash2: tp_size > 1 requires allreduce_bf16 and allgather_f32 callbacks");
    }

    if (tp_size > 1) {
        hot_vocab = target_vocab_local;
    } else {
        int req_hot = 65536;
        if (const char* ev = std::getenv("WARPGRID_DF2_HOT_VOCAB"); ev) {
            req_hot = std::atoi(ev);
        }
        hot_vocab = nemochonk_dflash2_tp_hot_vocab_size(vocab_size, vocab_local, req_hot);
        if (has_exl3_lm) {
            if (target_lm_exl3_n_major && hot_vocab >= 16) {
                hot_vocab = (hot_vocab / 16) * 16;
            } else {
                hot_vocab = target_vocab_local;
            }
        }
    }

    DFlash2CudaLoadOptions opts;
    opts.df2_dir = df2_dir;
    opts.defaults = DFlash2Config::nemochonk_defaults();
    opts.expected_hidden_size = target_dim;
    opts.target_vocab_size = vocab_size;
    opts.max_seq_len = max_seq_len;
    opts.cublas = shared_cublas;
    opts.stream = shared_stream;
    opts.max_ctx_chunk = max_ctx_chunk;
    opts.ctx_cap_limit = 256;
    opts.n_slots = n_slots;
    opts.use_bf16_default_weights = !use_nvfp4;
    opts.use_tensor_op_cublas = true;
    opts.target_embed_bf16 = embed_bf16;
    opts.max_graph_block = 16;
    opts.tp_size = tp_size;
    opts.tp_rank = tp_rank;

    DFlash2CudaTargetHooks hooks;
    if (tp_size > 1) {
        hooks.allreduce_bf16 = std::move(allreduce_bf16_fn);
    }

    if (use_nvfp4) {
        hooks.load_weights = [this](SafetensorsFile& st, const DFlash2Config& c) {
            struct TempGpuBuf {
                void* ptr = nullptr;
                ~TempGpuBuf() { if (ptr) cudaFree(ptr); }
            };
            std::vector<uint8_t> scratch;
            auto quant_from_host = [&](const uint8_t* host_bytes, size_t nbytes, int N, int K,
                                       __nv_bfloat16*& bf16_out, NemoChonkDf2Nvfp4& fp4_out) {
                if ((K % 16) == 0) {
                    TempGpuBuf tmp;
                    if (cudaMalloc(&tmp.ptr, nbytes) != cudaSuccess) {
                        throw std::runtime_error("NemoChonk DFlash2 NVFP4: cudaMalloc failed");
                    }
                    if (cudaMemcpy(tmp.ptr, host_bytes, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        throw std::runtime_error("NemoChonk DFlash2 NVFP4: cudaMemcpy failed");
                    }
                    fp4_out = quant_nvfp4(reinterpret_cast<const __nv_bfloat16*>(tmp.ptr), N, K);
                    if (cudaStreamSynchronize(stream) != cudaSuccess) {
                        throw std::runtime_error("NemoChonk DFlash2 NVFP4: cudaStreamSynchronize failed");
                    }
                    bf16_out = nullptr;
                } else {
                    bf16_out = reinterpret_cast<__nv_bfloat16*>(engine.gpu_alloc(nbytes));
                    if (cudaMemcpy(bf16_out, host_bytes, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        throw std::runtime_error("NemoChonk DFlash2 BF16 fallback: cudaMemcpy failed");
                    }
                }
            };
            auto load_rows_q = [&](const std::string& name, int row_start, int row_count, int cols,
                                   __nv_bfloat16*& bf16_out, NemoChonkDf2Nvfp4& fp4_out) {
                const auto& info = st.info(name);
                if (info.dtype != "BF16") {
                    throw std::runtime_error("NemoChonk DFlash2: expected BF16 for " + name + ", got " + info.dtype);
                }
                const size_t row_bytes = (size_t)cols * sizeof(__nv_bfloat16);
                const size_t byte_off = (size_t)row_start * row_bytes;
                const size_t byte_len = (size_t)row_count * row_bytes;
                if (byte_off + byte_len > info.nbytes) {
                    throw std::runtime_error("NemoChonk DFlash2: row slice out of bounds for " + name);
                }
                if (scratch.size() < byte_len) scratch.resize(byte_len);
                st.read_slice(name, byte_off, scratch.data(), byte_len);
                quant_from_host(scratch.data(), byte_len, row_count, cols, bf16_out, fp4_out);
            };
            auto load_cols_q = [&](const std::string& name, int rows, int full_cols, int col_start, int col_count,
                                   __nv_bfloat16*& bf16_out, NemoChonkDf2Nvfp4& fp4_out) {
                const auto& info = st.info(name);
                if (info.dtype != "BF16") {
                    throw std::runtime_error("NemoChonk DFlash2: expected BF16 for " + name + ", got " + info.dtype);
                }
                if (col_start == 0 && col_count == full_cols) {
                    if (scratch.size() < info.nbytes) scratch.resize(info.nbytes);
                    st.read_into(name, scratch.data(), info.nbytes);
                    quant_from_host(scratch.data(), info.nbytes, rows, col_count, bf16_out, fp4_out);
                    return;
                }
                const size_t full_row_bytes = (size_t)full_cols * sizeof(__nv_bfloat16);
                const size_t local_row_bytes = (size_t)col_count * sizeof(__nv_bfloat16);
                const size_t col_byte_off = (size_t)col_start * sizeof(__nv_bfloat16);
                if ((size_t)rows * full_row_bytes > info.nbytes || col_start + col_count > full_cols) {
                    throw std::runtime_error("NemoChonk DFlash2: col slice out of bounds for " + name);
                }
                std::vector<uint8_t> full(info.nbytes);
                st.read_into(name, full.data(), full.size());
                const size_t local_bytes = (size_t)rows * local_row_bytes;
                if (scratch.size() < local_bytes) scratch.resize(local_bytes);
                for (int r = 0; r < rows; ++r) {
                    std::memcpy(
                        scratch.data() + (size_t)r * local_row_bytes,
                        full.data() + (size_t)r * full_row_bytes + col_byte_off,
                        local_row_bytes);
                }
                quant_from_host(scratch.data(), local_bytes, rows, col_count, bf16_out, fp4_out);
            };

            const auto& tp = engine.tp_plan;
            const int D = c.hidden_size;
            const int n_taps = (int)c.target_layer_ids.size();
            const int q_dim_full = c.num_heads * c.head_dim;

            load_rows_q("fc.weight", 0, D, n_taps * D, df2_fc_bf16, df2_fc_fp4);
            if (c.has_candidate_selector) {
                df2_sel_hproj = engine.load_bf16("candidate_selector.hidden_projection.weight");
            }

            nvfp4_layers.resize((size_t)c.num_layers);
            for (int l = 0; l < c.num_layers; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                auto& lw = nvfp4_layers[(size_t)l];
                if (c.has_dynamic_conv) {
                    lw.attn_conv_proj = engine.load_bf16(p + "attention_conv.kernel_projection.weight");
                    lw.mlp_conv_proj = engine.load_bf16(p + "mlp_conv.kernel_projection.weight");
                }
                load_rows_q(p + "self_attn.q_proj.weight", tp.q_dim_start, tp.q_dim_local, D, lw.q_bf16, lw.q_fp4);
                load_rows_q(p + "self_attn.k_proj.weight", tp.kv_dim_start, tp.kv_dim_local, D, lw.k_bf16, lw.k_fp4);
                load_rows_q(p + "self_attn.v_proj.weight", tp.kv_dim_start, tp.kv_dim_local, D, lw.v_bf16, lw.v_fp4);
                load_cols_q(p + "self_attn.o_proj.weight", D, q_dim_full, tp.q_dim_start, tp.q_dim_local, lw.o_bf16, lw.o_fp4);
                load_rows_q(p + "mlp.gate_proj.weight", tp.inter_start, tp.inter_local, D, lw.gate_bf16, lw.gate_fp4);
                load_rows_q(p + "mlp.up_proj.weight", tp.inter_start, tp.inter_local, D, lw.up_bf16, lw.up_fp4);
                load_cols_q(p + "mlp.down_proj.weight", D, c.intermediate_size, tp.inter_start, tp.inter_local, lw.down_bf16, lw.down_fp4);
            }
        };

        hooks.fc_proj = [this](const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) {
            linear_proj(X, df2_fc_bf16, df2_fc_fp4, Y, M, cfg.hidden_size,
                        (int)cfg.target_layer_ids.size() * cfg.hidden_size, st);
        };
        hooks.attn_conv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t) {
            engine.bf16_linear(X, nvfp4_layers[(size_t)l].attn_conv_proj, Y, M, cfg.dyn_conv_dim(), cfg.hidden_size);
        };
        hooks.mlp_conv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t) {
            engine.bf16_linear(X, nvfp4_layers[(size_t)l].mlp_conv_proj, Y, M, cfg.dyn_conv_dim(), cfg.hidden_size);
        };
        hooks.qkv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
                                int M, cudaStream_t st) {
            const auto& lw = nvfp4_layers[(size_t)l];
            const auto& tp = engine.tp_plan;
            linear_proj(X, lw.q_bf16, lw.q_fp4, Q, M, tp.q_dim_local, cfg.hidden_size, st);
            linear_proj(X, lw.k_bf16, lw.k_fp4, K, M, tp.kv_dim_local, cfg.hidden_size, st);
            linear_proj(X, lw.v_bf16, lw.v_fp4, V, M, tp.kv_dim_local, cfg.hidden_size, st);
        };
        hooks.kv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* K, __nv_bfloat16* V, int M, cudaStream_t st) {
            const auto& lw = nvfp4_layers[(size_t)l];
            const auto& tp = engine.tp_plan;
            linear_proj(X, lw.k_bf16, lw.k_fp4, K, M, tp.kv_dim_local, cfg.hidden_size, st);
            linear_proj(X, lw.v_bf16, lw.v_fp4, V, M, tp.kv_dim_local, cfg.hidden_size, st);
        };
        hooks.o_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) {
            const auto& lw = nvfp4_layers[(size_t)l];
            linear_proj(X, lw.o_bf16, lw.o_fp4, Y, M, cfg.hidden_size, engine.tp_plan.q_dim_local, st);
        };
        hooks.mlp_forward = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) {
            const auto& lw = nvfp4_layers[(size_t)l];
            const int inter_local = engine.tp_plan.inter_local;
            linear_proj(X, lw.gate_bf16, lw.gate_fp4, engine.d_mlp_g, M, inter_local, cfg.hidden_size, st);
            linear_proj(X, lw.up_bf16, lw.up_fp4, engine.d_mlp_u, M, inter_local, cfg.hidden_size, st);
            dflash2_cuda::launch_swiglu_inplace(engine.d_mlp_g, engine.d_mlp_u, M * inter_local, st);
            linear_proj(engine.d_mlp_g, lw.down_bf16, lw.down_fp4, Y, M, cfg.hidden_size, inter_local, st);
        };
        hooks.sel_hproj = [this](const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t) {
            engine.bf16_linear(X, df2_sel_hproj, Y, M, cfg.selector_rank, cfg.hidden_size);
        };
    }

    hooks.lm_head_and_topk = [this](const __nv_bfloat16* d_x, int nd, float* d_top_v, int32_t* d_top_i, cudaStream_t st) {
        lm_head_f32(d_x, d_logits_f32, nd, st);
        if (tp_size > 1) {
            const int K = cfg.selector_top_k;
            dflash2_cuda::launch_topk_f32(
                d_logits_f32, d_local_top_v, d_local_top_i, nullptr, nd, hot_vocab, K, st, target_vocab_start);
            dflash2_cuda::launch_pack_topk_f32(d_local_top_v, d_local_top_i, d_topk_send_f32, nd * K, st);
            allgather_f32_fn(d_topk_send_f32, d_topk_all_f32, (size_t)2u * (size_t)nd * (size_t)K, st);
            dflash2_cuda::launch_merge_topk_f32(d_topk_all_f32, d_top_v, d_top_i, nd, K, tp_size, st);
        } else {
            dflash2_cuda::launch_topk_f32(d_logits_f32, d_top_v, d_top_i, nullptr, nd, hot_vocab, cfg.selector_top_k, st, 0);
        }
    };

    hooks.select_path = [](const int32_t* d_at, const float* d_tv, const int32_t* d_ti,
                           const __nv_bfloat16* d_hs, const __nv_bfloat16* d_pcb, const __nv_bfloat16* d_scb,
                           int32_t* d_dt, const DFlash2SelectParams* d_sp, DraftTokenDist* d_qo,
                           int nd, int sel_rank, int top_k, cudaStream_t st) {
        dflash2_cuda::launch_select_path(d_at, d_tv, d_ti, d_hs, d_pcb, d_scb, d_dt, d_qo, nd, sel_rank, top_k, st, d_sp);
    };

    engine.use_cuda_graph = use_cuda_graph;
    engine.load(opts, std::move(hooks));
    cfg = engine.cfg;
    swa_window = engine.swa_window;
    max_kv_cap = engine.max_kv_cap;
    use_cuda_graph = engine.use_cuda_graph;

    d_logits_f32 = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * (size_t)cfg.block_size * (size_t)hot_vocab));
    if (has_exl3_lm) {
        d_exl3_xh = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * (size_t)cfg.block_size * (size_t)cfg.hidden_size));
    }
    if (tp_size > 1) {
        const size_t topk_elems = (size_t)cfg.block_size * (size_t)std::max(16, cfg.selector_top_k);
        d_local_top_v = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * topk_elems));
        d_local_top_i = reinterpret_cast<int32_t*>(engine.gpu_alloc(sizeof(int32_t) * topk_elems));
        d_topk_send_f32 = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * 2u * topk_elems));
        d_topk_all_f32 = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * 2u * topk_elems * (size_t)tp_size));
    }

    loaded = true;
    fprintf(stderr,
            "[warpgrid] NemoChonk DFlash2 CUDA loaded (rank=%d/%d, nvfp4=%d, %d layers, D=%d, I=%d/%d, H=%d/%d, block=%d, mask=%d, conv_k=%d, top_k=%d, hot_vocab=%d, swa_srv=%d)\n",
            tp_rank, tp_size, use_nvfp4 ? 1 : 0, cfg.num_layers, cfg.hidden_size,
            engine.tp_plan.inter_local, cfg.intermediate_size,
            engine.tp_plan.n_q_heads_local, engine.tp_plan.n_kv_heads_local,
            cfg.block_size, cfg.mask_token_id, cfg.conv_kernel_size, cfg.selector_top_k, hot_vocab, swa_window);
}

void NemoChonkDFlash2Cuda::reset_slot(int slot_id) {
    engine.reset_slot(slot_id);
}

void NemoChonkDFlash2Cuda::store_context_kv(
    const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    engine.store_context_kv(aux_taps, aux_stride, T, start_pos, slot_id);
}

int NemoChonkDFlash2Cuda::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    engine.use_cuda_graph = use_cuda_graph;
    return engine.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
}

int NemoChonkDFlash2Cuda::draft_tree(
    int32_t anchor_tok, int anchor_pos, int num_draft, int tree_size,
    DFlash2TreeResult* h_out_tree, int slot_id,
    const DFlash2SelectParams* sel_params) {
    engine.use_cuda_graph = use_cuda_graph;
    return engine.draft_tree(anchor_tok, anchor_pos, num_draft, tree_size, h_out_tree, slot_id, sel_params);
}

}
