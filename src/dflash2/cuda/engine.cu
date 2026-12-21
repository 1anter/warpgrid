#include "dflash2/cuda/engine.cuh"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace ink {

#define DF2_CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("DFlash2 CUDA error: ") + cudaGetErrorString(_e)); \
    } \
} while (0)

#define DF2_CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("DFlash2 cuBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

DFlash2CudaEngine::~DFlash2CudaEngine() {
    for (auto& arr : draft_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    draft_graphs.clear();
    for (auto& arr : draft_tree_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    draft_tree_graphs.clear();
    for (void* p : allocs) {
        if (p) (void)cudaFree(p);
    }
    allocs.clear();
}

void* DFlash2CudaEngine::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    DF2_CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 16u)));
    allocs.push_back(p);
    return p;
}

__nv_bfloat16* DFlash2CudaEngine::load_bf16(const std::string& name) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16") {
        throw std::runtime_error("DFlash2CudaEngine: expected BF16 for " + name + ", got " + info.dtype);
    }
    std::vector<uint8_t> buf(info.nbytes);
    st.read_into(name, buf.data(), buf.size());
    auto* ptr = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(buf.size()));
    DF2_CHECK_CUDA(cudaMemcpy(ptr, buf.data(), buf.size(), cudaMemcpyHostToDevice));
    return ptr;
}

__nv_bfloat16* DFlash2CudaEngine::load_bf16_rows(
    const std::string& name, int row_start, int row_count, int cols) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16") {
        throw std::runtime_error("DFlash2CudaEngine: expected BF16 for " + name + ", got " + info.dtype);
    }
    const size_t row_bytes = (size_t)cols * sizeof(__nv_bfloat16);
    const size_t byte_off = (size_t)row_start * row_bytes;
    const size_t byte_len = (size_t)row_count * row_bytes;
    if (byte_off + byte_len > info.nbytes) {
        throw std::runtime_error("DFlash2CudaEngine: row slice out of bounds for " + name);
    }
    std::vector<uint8_t> buf(byte_len);
    st.read_slice(name, byte_off, buf.data(), byte_len);
    auto* ptr = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(byte_len));
    DF2_CHECK_CUDA(cudaMemcpy(ptr, buf.data(), byte_len, cudaMemcpyHostToDevice));
    return ptr;
}

__nv_bfloat16* DFlash2CudaEngine::load_bf16_cols(
    const std::string& name, int rows, int full_cols, int col_start, int col_count) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16") {
        throw std::runtime_error("DFlash2CudaEngine: expected BF16 for " + name + ", got " + info.dtype);
    }
    const size_t full_row_bytes = (size_t)full_cols * sizeof(__nv_bfloat16);
    const size_t local_row_bytes = (size_t)col_count * sizeof(__nv_bfloat16);
    const size_t col_byte_off = (size_t)col_start * sizeof(__nv_bfloat16);
    if ((size_t)rows * full_row_bytes > info.nbytes || col_start + col_count > full_cols) {
        throw std::runtime_error("DFlash2CudaEngine: col slice out of bounds for " + name);
    }
    std::vector<uint8_t> full(info.nbytes);
    st.read_into(name, full.data(), full.size());
    std::vector<uint8_t> local((size_t)rows * local_row_bytes);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(
            local.data() + (size_t)r * local_row_bytes,
            full.data() + (size_t)r * full_row_bytes + col_byte_off,
            local_row_bytes);
    }
    auto* ptr = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(local.size()));
    DF2_CHECK_CUDA(cudaMemcpy(ptr, local.data(), local.size(), cudaMemcpyHostToDevice));
    return ptr;
}

void DFlash2CudaEngine::bf16_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasGemmAlgo_t algo = use_tensor_op_cublas ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
    DF2_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, algo));
}

void DFlash2CudaEngine::load(const DFlash2CudaLoadOptions& opts, DFlash2CudaTargetHooks target_hooks) {
    hooks = std::move(target_hooks);
    cublas = opts.cublas;
    stream = opts.stream;
    default_embed_bf16 = opts.target_embed_bf16;
    default_lm_bf16 = opts.target_lm_bf16;
    target_vocab_size = opts.target_vocab_size;
    default_hot_vocab = dflash2_hot_vocab_size(opts.target_vocab_size, opts.default_hot_vocab);
    max_slots = std::max(1, opts.n_slots);
    max_graph_block = std::clamp(opts.max_graph_block, 2, 16);
    use_tensor_op_cublas = opts.use_tensor_op_cublas;

    cfg = DFlash2Config::load_from_dir(opts.df2_dir, opts.defaults);
    if (opts.expected_hidden_size > 0 && cfg.hidden_size != opts.expected_hidden_size) {
        throw std::runtime_error("DFlash2 hidden_size mismatch: expected " + std::to_string(opts.expected_hidden_size) +
                                 ", got " + std::to_string(cfg.hidden_size));
    }
    if (cfg.head_dim > 256) {
        throw std::runtime_error("DFlash2 unsupported head_dim > 256: " + std::to_string(cfg.head_dim));
    }
    if (cfg.selector_rank > 1024) {
        throw std::runtime_error("DFlash2 unsupported selector_rank > 1024: " + std::to_string(cfg.selector_rank));
    }

    st.open(opts.df2_dir);
    if (cfg.has_dynamic_conv && !st.has("layers.0.attention_conv.base_kernel")) {
        cfg.has_dynamic_conv = false;
        cfg.conv_kernel_size = 0;
    }
    if (cfg.has_candidate_selector && !st.has("candidate_selector.predecessor_codebook")) {
        cfg.has_candidate_selector = false;
        cfg.selector_rank = 0;
    }

    tp_plan = DFlash2TpPlan::make(cfg, opts.tp_size, opts.tp_rank);
    if (tp_plan.tp_size > 1 && !hooks.allreduce_bf16) {
        throw std::runtime_error("DFlash2CudaEngine: tp_size > 1 requires hooks.allreduce_bf16");
    }

    const int n_taps = (int)cfg.target_layer_ids.size();
    const int D = cfg.hidden_size;
    const int q_dim_full = cfg.num_heads * cfg.head_dim;
    const int q_dim = tp_plan.q_dim_local;
    const int kv_dim = tp_plan.kv_dim_local;
    const int inter_local = tp_plan.inter_local;
    const int dyn_dim = cfg.dyn_conv_dim();

    df2_hidden_norm = load_bf16("hidden_norm.weight");
    df2_final_norm = load_bf16("norm.weight");
    if (cfg.has_candidate_selector) {
        df2_sel_pred_cb = load_bf16("candidate_selector.predecessor_codebook");
        df2_sel_succ_cb = load_bf16("candidate_selector.successor_codebook");
        if (opts.use_bf16_default_weights) {
            df2_sel_hproj = load_bf16("candidate_selector.hidden_projection.weight");
        }
    }
    if (opts.use_bf16_default_weights) {
        df2_fc = load_bf16("fc.weight");
    }

    layers.resize((size_t)cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto& lw = layers[(size_t)l];
        const std::string p = "layers." + std::to_string(l) + ".";
        lw.input_ln = load_bf16(p + "input_layernorm.weight");
        lw.post_ln = load_bf16(p + "post_attention_layernorm.weight");
        lw.q_norm = load_bf16(p + "self_attn.q_norm.weight");
        lw.k_norm = load_bf16(p + "self_attn.k_norm.weight");
        if (cfg.has_dynamic_conv) {
            lw.attn_conv_base = load_bf16(p + "attention_conv.base_kernel");
            lw.mlp_conv_base = load_bf16(p + "mlp_conv.base_kernel");
            if (opts.use_bf16_default_weights) {
                lw.attn_conv_proj = load_bf16(p + "attention_conv.kernel_projection.weight");
                lw.mlp_conv_proj = load_bf16(p + "mlp_conv.kernel_projection.weight");
            }
        }
        if (opts.use_bf16_default_weights) {
            if (tp_plan.tp_size == 1) {
                lw.q_proj = load_bf16(p + "self_attn.q_proj.weight");
                lw.k_proj = load_bf16(p + "self_attn.k_proj.weight");
                lw.v_proj = load_bf16(p + "self_attn.v_proj.weight");
                lw.o_proj = load_bf16(p + "self_attn.o_proj.weight");
                lw.gate_proj = load_bf16(p + "mlp.gate_proj.weight");
                lw.up_proj = load_bf16(p + "mlp.up_proj.weight");
                lw.down_proj = load_bf16(p + "mlp.down_proj.weight");
            } else {
                lw.q_proj = load_bf16_rows(p + "self_attn.q_proj.weight", tp_plan.q_dim_start, q_dim, D);
                lw.k_proj = load_bf16_rows(p + "self_attn.k_proj.weight", tp_plan.kv_dim_start, kv_dim, D);
                lw.v_proj = load_bf16_rows(p + "self_attn.v_proj.weight", tp_plan.kv_dim_start, kv_dim, D);
                lw.o_proj = load_bf16_cols(p + "self_attn.o_proj.weight", D, q_dim_full, tp_plan.q_dim_start, q_dim);
                lw.gate_proj = load_bf16_rows(p + "mlp.gate_proj.weight", tp_plan.inter_start, inter_local, D);
                lw.up_proj = load_bf16_rows(p + "mlp.up_proj.weight", tp_plan.inter_start, inter_local, D);
                lw.down_proj = load_bf16_cols(p + "mlp.down_proj.weight", D, cfg.intermediate_size, tp_plan.inter_start, inter_local);
            }
        }
    }

    if (hooks.load_weights) {
        hooks.load_weights(st, cfg);
    }

    layer_kv_cap.resize((size_t)cfg.num_layers);
    k_cache.resize((size_t)cfg.num_layers);
    v_cache.resize((size_t)cfg.num_layers);
    max_kv_cap = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const bool is_swa = cfg.layer_window(l) > 0;
        const int cap = (opts.override_kv_cap > 0)
            ? opts.override_kv_cap
            : dflash2_kv_cap(is_swa, cfg.sliding_window, opts.max_seq_len);
        layer_kv_cap[(size_t)l] = cap;
        max_kv_cap = std::max(max_kv_cap, cap);
        const size_t bytes = sizeof(__nv_bfloat16) * (size_t)max_slots * (size_t)cap * (size_t)kv_dim;
        k_cache[(size_t)l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
        v_cache[(size_t)l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
        DF2_CHECK_CUDA(cudaMemsetAsync(k_cache[(size_t)l], 0, bytes, stream));
        DF2_CHECK_CUDA(cudaMemsetAsync(v_cache[(size_t)l], 0, bytes, stream));
    }

    max_ctx_cap = std::max(64, std::min(opts.max_ctx_chunk, std::max(64, opts.ctx_cap_limit)));
    d_ctx_cat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)n_taps * (size_t)D));
    d_ctx_fc = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)D));
    d_ctx_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)D));
    d_ctx_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)kv_dim));
    d_ctx_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)kv_dim));
    if (opts.allocate_batch_ctx_buffers) {
        d_ctx_aux_idx = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_ctx_cap));
        d_ctx_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_ctx_cap));
        d_ctx_slot = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_ctx_cap));
        h_ctx_aux_idx.resize((size_t)max_ctx_cap);
        h_ctx_pos.resize((size_t)max_ctx_cap);
        h_ctx_slot.resize((size_t)max_ctx_cap);
    }

    const int blk = cfg.block_size;
    d_df2_tokens = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)blk));
    d_res = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)D));
    d_x = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)D));
    d_xc = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)D));
    if (dyn_dim > 0) {
        d_dyn = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)dyn_dim));
    }
    d_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)q_dim));
    d_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)kv_dim));
    d_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)kv_dim));
    d_attn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)q_dim));
    d_attn_part_o = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * 16u * (size_t)blk * (size_t)q_dim));
    d_attn_part_ml = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * 16u * (size_t)blk * (size_t)tp_plan.n_q_heads_local * 2u));
    d_proj_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)D));
    if (opts.allocate_default_mlp_scratch) {
        d_mlp_g = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)inter_local));
        d_mlp_u = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)inter_local));
    }
    if (cfg.has_candidate_selector) {
        d_h_sel = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)cfg.selector_rank));
    }
    if (!hooks.lm_head_and_topk && default_lm_bf16) {
        d_default_logits_f32 = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)blk * (size_t)default_hot_vocab));
    }
    const int top_k_alloc = std::max(16, cfg.selector_top_k);
    d_top_v = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)blk * (size_t)top_k_alloc));
    d_top_i = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)blk * (size_t)top_k_alloc));
    d_anchor_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_slots));
    d_anchor_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_slots));
    d_draft_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_slots * (size_t)blk));
    d_sel_params = reinterpret_cast<DFlash2SelectParams*>(gpu_alloc(sizeof(DFlash2SelectParams) * (size_t)max_slots));
    d_q_out = reinterpret_cast<DraftTokenDist*>(gpu_alloc(sizeof(DraftTokenDist) * (size_t)max_slots * (size_t)blk));
    d_tree_out = reinterpret_cast<DFlash2TreeResult*>(gpu_alloc(sizeof(DFlash2TreeResult) * (size_t)max_slots));

    draft_graphs.assign((size_t)max_slots, {});
    draft_tree_graphs.assign((size_t)max_slots, {});
    if (const char* ev = std::getenv("WARPGRID_DISABLE_CUDA_GRAPH"); ev && std::atoi(ev) != 0) {
        use_cuda_graph = false;
    }
    swa_window = dflash2_server_swa_window(cfg);
    DF2_CHECK_CUDA(cudaStreamSynchronize(stream));
    loaded = true;
}

void DFlash2CudaEngine::reset_slot(int slot_id) {
    if (!loaded || slot_id < 0 || slot_id >= max_slots) return;
    const int kv_dim = tp_plan.kv_dim_local;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const int cap = layer_kv_cap[(size_t)l];
        const size_t bytes = sizeof(__nv_bfloat16) * (size_t)cap * (size_t)kv_dim;
        DF2_CHECK_CUDA(cudaMemsetAsync(k_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim, 0, bytes, stream));
        DF2_CHECK_CUDA(cudaMemsetAsync(v_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim, 0, bytes, stream));
    }
}

void DFlash2CudaEngine::store_context_kv(
    const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    if (!loaded || T <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    const int n_taps = (int)cfg.target_layer_ids.size();
    const int D = cfg.hidden_size;
    const int kv_dim = tp_plan.kv_dim_local;
    const int chunk_cap = std::max(1, max_ctx_cap);
    for (int off = 0; off < T; off += chunk_cap) {
        const int cur_T = std::min(T - off, chunk_cap);
        const __nv_bfloat16* cur_taps = aux_taps + (size_t)off * (size_t)D;
        const int cur_start = start_pos + off;
        dflash2_cuda::launch_concat_taps(cur_taps, aux_stride, d_ctx_cat, cur_T, D, n_taps, stream);
        if (hooks.fc_proj) {
            hooks.fc_proj(d_ctx_cat, d_ctx_fc, cur_T, stream);
        } else {
            bf16_linear(d_ctx_cat, df2_fc, d_ctx_fc, cur_T, D, n_taps * D);
        }
        dflash2_cuda::launch_rmsnorm(d_ctx_fc, df2_hidden_norm, d_ctx_norm, cur_T, D, cfg.rms_norm_eps, stream);

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers[(size_t)l];
            const int cap = layer_kv_cap[(size_t)l];
            const int use_rope = cfg.layer_uses_rope(l) ? 1 : 0;
            if (hooks.kv_proj) {
                hooks.kv_proj(l, d_ctx_norm, d_ctx_k, d_ctx_v, cur_T, stream);
            } else {
                bf16_linear(d_ctx_norm, lw.k_proj, d_ctx_k, cur_T, kv_dim, D);
                bf16_linear(d_ctx_norm, lw.v_proj, d_ctx_v, cur_T, kv_dim, D);
            }
            dflash2_cuda::launch_head_norm_rope(
                d_ctx_k, lw.k_norm, cur_T, tp_plan.n_kv_heads_local, cfg.head_dim, cur_start, nullptr,
                cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);
            __nv_bfloat16* kc = k_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            __nv_bfloat16* vc = v_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            dflash2_cuda::launch_store_ring_kv(d_ctx_k, d_ctx_v, kc, vc, cur_T, cur_start, cap, kv_dim, stream);
        }
    }
}

void DFlash2CudaEngine::store_context_kv_batch(
    const __nv_bfloat16* aux_taps, int aux_stride,
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    if (!loaded || B <= 0) return;
    const int D = cfg.hidden_size;
    if (B == 1) {
        if (counts[0] > 0) {
            store_context_kv(aux_taps + (size_t)aux_tok_offsets[0] * (size_t)D, aux_stride,
                             counts[0], start_pos[0], slot_ids[0]);
        }
        return;
    }
    int total = 0;
    for (int b = 0; b < B; ++b) {
        if (counts[b] > 0) total += counts[b];
    }
    if (total <= 0) return;
    if (!d_ctx_aux_idx || total > max_ctx_cap) {
        for (int b = 0; b < B; ++b) {
            if (counts[b] > 0) {
                store_context_kv(aux_taps + (size_t)aux_tok_offsets[b] * (size_t)D, aux_stride,
                                 counts[b], start_pos[b], slot_ids[b]);
            }
        }
        return;
    }
    int idx = 0;
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < counts[b]; ++j) {
            h_ctx_aux_idx[(size_t)idx] = aux_tok_offsets[b] + j;
            h_ctx_pos[(size_t)idx] = start_pos[b] + j;
            h_ctx_slot[(size_t)idx] = slot_ids[b];
            ++idx;
        }
    }
    DF2_CHECK_CUDA(cudaMemcpyAsync(d_ctx_aux_idx, h_ctx_aux_idx.data(), sizeof(int32_t) * (size_t)total, cudaMemcpyHostToDevice, stream));
    DF2_CHECK_CUDA(cudaMemcpyAsync(d_ctx_pos, h_ctx_pos.data(), sizeof(int32_t) * (size_t)total, cudaMemcpyHostToDevice, stream));
    DF2_CHECK_CUDA(cudaMemcpyAsync(d_ctx_slot, h_ctx_slot.data(), sizeof(int32_t) * (size_t)total, cudaMemcpyHostToDevice, stream));

    const int n_taps = (int)cfg.target_layer_ids.size();
    const int kv_dim = tp_plan.kv_dim_local;
    dflash2_cuda::launch_concat_taps_batch(aux_taps, aux_stride, d_ctx_aux_idx, d_ctx_cat, total, D, n_taps, stream);
    if (hooks.fc_proj) {
        hooks.fc_proj(d_ctx_cat, d_ctx_fc, total, stream);
    } else {
        bf16_linear(d_ctx_cat, df2_fc, d_ctx_fc, total, D, n_taps * D);
    }
    dflash2_cuda::launch_rmsnorm(d_ctx_fc, df2_hidden_norm, d_ctx_norm, total, D, cfg.rms_norm_eps, stream);

    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = layers[(size_t)l];
        const int cap = layer_kv_cap[(size_t)l];
        const int use_rope = cfg.layer_uses_rope(l) ? 1 : 0;
        if (hooks.kv_proj) {
            hooks.kv_proj(l, d_ctx_norm, d_ctx_k, d_ctx_v, total, stream);
        } else {
            bf16_linear(d_ctx_norm, lw.k_proj, d_ctx_k, total, kv_dim, D);
            bf16_linear(d_ctx_norm, lw.v_proj, d_ctx_v, total, kv_dim, D);
        }
        dflash2_cuda::launch_head_norm_rope_batch(
            d_ctx_k, lw.k_norm, total, tp_plan.n_kv_heads_local, cfg.head_dim, d_ctx_pos,
            cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);
        dflash2_cuda::launch_store_ring_kv_batch(
            d_ctx_k, d_ctx_v, k_cache[(size_t)l], v_cache[(size_t)l], d_ctx_pos, d_ctx_slot,
            total, cap, kv_dim, stream);
    }
}

int DFlash2CudaEngine::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!loaded || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    const int B = std::min(num_draft + 1, cfg.block_size);
    const int nd = B - 1;
    if (nd <= 0) return 0;
    draft_tokens_batch(&anchor_tok, &anchor_pos, &slot_id, 1, num_draft, h_out_drafts, sel_params, h_out_q);
    return nd;
}

void DFlash2CudaEngine::run_draft_backbone(int B, int nd, int slot_id, const int32_t* d_at, const int32_t* d_ap) {
    const int D = cfg.hidden_size;
    const int q_dim = tp_plan.q_dim_local;
    const int kv_dim = tp_plan.kv_dim_local;
    const int inter_local = tp_plan.inter_local;
    const int n_q_heads_local = tp_plan.n_q_heads_local;
    const int n_kv_heads_local = tp_plan.n_kv_heads_local;
    const int dyn_dim = cfg.dyn_conv_dim();
    const int K_conv = cfg.conv_kernel_size;

    if (hooks.embed_block) {
        hooks.embed_block(d_at, cfg.mask_token_id, d_res, B, slot_id, stream);
    } else {
        dflash2_cuda::launch_fill_block_tokens(d_at, cfg.mask_token_id, d_df2_tokens, B, stream);
        dflash2_cuda::launch_embed_lookup(d_df2_tokens, default_embed_bf16, d_res, B, D, target_vocab_size, stream);
    }

    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = layers[(size_t)l];
        const int cap = layer_kv_cap[(size_t)l];
        const int win = cfg.layer_window(l);
        const int use_rope = cfg.layer_uses_rope(l) ? 1 : 0;

        if (l == 0) {
            dflash2_cuda::launch_rmsnorm(d_res, lw.input_ln, d_x, B, D, cfg.rms_norm_eps, stream);
        }

        const __nv_bfloat16* attn_in = d_x;
        if (cfg.has_dynamic_conv) {
            if (hooks.attn_conv_proj) {
                hooks.attn_conv_proj(l, d_x, d_dyn, B, stream);
            } else {
                bf16_linear(d_x, lw.attn_conv_proj, d_dyn, B, dyn_dim, D);
            }
            dflash2_cuda::launch_grouped_dyn_conv(
                d_x, lw.attn_conv_base, d_dyn, d_xc, B, D, cfg.conv_group_size, K_conv, 0, stream);
            attn_in = d_xc;
        }

        if (hooks.qkv_proj) {
            hooks.qkv_proj(l, attn_in, d_q, d_k, d_v, B, stream);
        } else {
            bf16_linear(attn_in, lw.q_proj, d_q, B, q_dim, D);
            bf16_linear(attn_in, lw.k_proj, d_k, B, kv_dim, D);
            bf16_linear(attn_in, lw.v_proj, d_v, B, kv_dim, D);
        }

        dflash2_cuda::launch_head_norm_rope(
            d_q, lw.q_norm, B, n_q_heads_local, cfg.head_dim, 0, d_ap, cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);
        dflash2_cuda::launch_head_norm_rope(
            d_k, lw.k_norm, B, n_kv_heads_local, cfg.head_dim, 0, d_ap, cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);

        const __nv_bfloat16* kc = k_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
        const __nv_bfloat16* vc = v_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
        if (hooks.block_attn) {
            hooks.block_attn(l, d_q, d_k, d_v, kc, vc, d_attn_out, d_ap, B, cap, win, stream);
        } else {
            const int n_splits = dflash2_cuda::select_block_attn_splits(cap, win, cfg.head_dim);
            if (n_splits > 1 && d_attn_part_o && d_attn_part_ml) {
                dflash2_cuda::launch_block_attn_splitk(
                    d_q, d_k, d_v, kc, vc, d_attn_part_o, d_attn_part_ml, d_attn_out, d_ap, B, cap, win,
                    n_q_heads_local, n_kv_heads_local, cfg.head_dim, n_splits, stream);
            } else {
                dflash2_cuda::launch_block_attn(
                    d_q, d_k, d_v, kc, vc, d_attn_out, d_ap, B, cap, win,
                    n_q_heads_local, n_kv_heads_local, cfg.head_dim, stream);
            }
        }

        if (hooks.o_proj) {
            hooks.o_proj(l, d_attn_out, d_proj_out, B, stream);
        } else {
            bf16_linear(d_attn_out, lw.o_proj, d_proj_out, B, D, q_dim);
        }
        if (hooks.allreduce_bf16) {
            hooks.allreduce_bf16(d_proj_out, (size_t)B * (size_t)D, stream);
        }

        const __nv_bfloat16* attn_res_add = d_proj_out;
        if (cfg.has_dynamic_conv) {
            dflash2_cuda::launch_grouped_dyn_conv(
                d_proj_out, lw.attn_conv_base + (size_t)K_conv * (size_t)D, d_dyn, d_xc,
                B, D, cfg.conv_group_size, K_conv, 1, stream);
            attn_res_add = d_xc;
        }
        dflash2_cuda::launch_add_rmsnorm(d_res, attn_res_add, lw.post_ln, d_x, B, D, cfg.rms_norm_eps, stream);

        const __nv_bfloat16* mlp_in = d_x;
        if (cfg.has_dynamic_conv) {
            if (hooks.mlp_conv_proj) {
                hooks.mlp_conv_proj(l, d_x, d_dyn, B, stream);
            } else {
                bf16_linear(d_x, lw.mlp_conv_proj, d_dyn, B, dyn_dim, D);
            }
            dflash2_cuda::launch_grouped_dyn_conv(
                d_x, lw.mlp_conv_base, d_dyn, d_xc, B, D, cfg.conv_group_size, K_conv, 0, stream);
            mlp_in = d_xc;
        }

        if (hooks.mlp_forward) {
            hooks.mlp_forward(l, mlp_in, d_proj_out, B, stream);
        } else {
            bf16_linear(mlp_in, lw.gate_proj, d_mlp_g, B, inter_local, D);
            bf16_linear(mlp_in, lw.up_proj, d_mlp_u, B, inter_local, D);
            dflash2_cuda::launch_swiglu_inplace(d_mlp_g, d_mlp_u, B * inter_local, stream);
            bf16_linear(d_mlp_g, lw.down_proj, d_proj_out, B, D, inter_local);
        }
        if (hooks.allreduce_bf16) {
            hooks.allreduce_bf16(d_proj_out, (size_t)B * (size_t)D, stream);
        }

        const __nv_bfloat16* mlp_res_add = d_proj_out;
        if (cfg.has_dynamic_conv) {
            dflash2_cuda::launch_grouped_dyn_conv(
                d_proj_out, lw.mlp_conv_base + (size_t)K_conv * (size_t)D, d_dyn, d_xc,
                B, D, cfg.conv_group_size, K_conv, 1, stream);
            mlp_res_add = d_xc;
        }

        if (l + 1 < cfg.num_layers) {
            dflash2_cuda::launch_add_rmsnorm(d_res, mlp_res_add, layers[(size_t)(l + 1)].input_ln, d_x, B, D, cfg.rms_norm_eps, stream);
        } else {
            dflash2_cuda::launch_add_rmsnorm(d_res + D, mlp_res_add + D, df2_final_norm, d_x, nd, D, cfg.rms_norm_eps, stream);
        }
    }

    if (hooks.lm_head_and_topk) {
        hooks.lm_head_and_topk(d_x, nd, d_top_v, d_top_i, stream);
    } else {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        DF2_CHECK_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            default_hot_vocab, nd, D,
            &alpha,
            default_lm_bf16, CUDA_R_16BF, D,
            d_x, CUDA_R_16BF, D,
            &beta,
            d_default_logits_f32, CUDA_R_32F, default_hot_vocab,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        dflash2_cuda::launch_topk_f32(
            d_default_logits_f32, d_top_v, d_top_i, nullptr, nd, default_hot_vocab, cfg.selector_top_k, stream);
    }

    if (cfg.has_candidate_selector) {
        if (hooks.sel_hproj) {
            hooks.sel_hproj(d_x, d_h_sel, nd, stream);
        } else {
            bf16_linear(d_x, df2_sel_hproj, d_h_sel, nd, cfg.selector_rank, D);
        }
    }
}

void DFlash2CudaEngine::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
    int B_seq, int num_draft, int32_t* h_out_drafts_flat,
    const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q_flat) {
    if (!loaded || B_seq <= 0 || !h_out_drafts_flat || num_draft <= 0) return;
    const int B = std::min(num_draft + 1, cfg.block_size);
    const int nd = B - 1;
    if (nd <= 0) return;

    for (int bi = 0; bi < B_seq; ++bi) {
        const int slot_id = h_slots[bi];
        if (slot_id < 0 || slot_id >= max_slots) continue;
        const int32_t anchor_tok = h_anchors[bi];
        const int32_t anchor_pos = h_pos[bi];
        const DFlash2SelectParams* user_sp = h_sel_params ? (h_sel_params + bi) : nullptr;
        DFlash2SelectParams sp{};
        if (hooks.resolve_select_params) {
            sp = hooks.resolve_select_params(user_sp);
        } else if (user_sp) {
            sp = *user_sp;
        } else {
            sp.inv_temp = 0.0f;
            sp.top_p = 1.0f;
            sp.top_k = 0;
            sp.softcap = 0.0f;
        }

        int32_t* d_at = d_anchor_tok + slot_id;
        int32_t* d_ap = d_anchor_pos + slot_id;
        int32_t* d_dt = d_draft_tok + (size_t)slot_id * (size_t)cfg.block_size;
        DFlash2SelectParams* d_sp = d_sel_params + slot_id;
        DraftTokenDist* d_qo = d_q_out + (size_t)slot_id * (size_t)cfg.block_size;

        DF2_CHECK_CUDA(cudaMemcpyAsync(d_at, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        DF2_CHECK_CUDA(cudaMemcpyAsync(d_ap, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        DF2_CHECK_CUDA(cudaMemcpyAsync(d_sp, &sp, sizeof(DFlash2SelectParams), cudaMemcpyHostToDevice, stream));
        if (hooks.prepare_anchor) {
            hooks.prepare_anchor(anchor_tok, slot_id, stream);
        }

        auto run_draft_gpu = [&]() {
            run_draft_backbone(B, nd, slot_id, d_at, d_ap);
            if (hooks.select_path) {
                hooks.select_path(
                    d_at, d_top_v, d_top_i, d_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
                    d_dt, d_sp, d_qo, nd, cfg.has_candidate_selector ? cfg.selector_rank : 0, cfg.selector_top_k, stream);
            } else {
                dflash2_cuda::launch_select_path(
                    d_at, d_top_v, d_top_i, d_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
                    d_dt, d_qo, nd, cfg.has_candidate_selector ? cfg.selector_rank : 0, cfg.selector_top_k, stream, d_sp);
            }
        };

        if (use_cuda_graph && slot_id >= 0 && slot_id < (int)draft_graphs.size() && B >= 2 && B <= max_graph_block) {
            if (!draft_graphs[(size_t)slot_id][B]) {
                cudaGraph_t graph = nullptr;
                DF2_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                run_draft_gpu();
                DF2_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                DF2_CHECK_CUDA(cudaGraphInstantiate(&draft_graphs[(size_t)slot_id][B], graph, nullptr, nullptr, 0));
                DF2_CHECK_CUDA(cudaGraphDestroy(graph));
            }
            DF2_CHECK_CUDA(cudaGraphLaunch(draft_graphs[(size_t)slot_id][B], stream));
        } else {
            run_draft_gpu();
        }

        DF2_CHECK_CUDA(cudaMemcpyAsync(
            h_out_drafts_flat + (size_t)bi * (size_t)num_draft, d_dt, sizeof(int32_t) * (size_t)nd, cudaMemcpyDeviceToHost, stream));
        if (h_out_q_flat) {
            DF2_CHECK_CUDA(cudaMemcpyAsync(
                h_out_q_flat + (size_t)bi * (size_t)num_draft, d_qo, sizeof(DraftTokenDist) * (size_t)nd, cudaMemcpyDeviceToHost, stream));
        }
    }
    DF2_CHECK_CUDA(cudaStreamSynchronize(stream));
}

int DFlash2CudaEngine::draft_tree(
    int32_t anchor_tok, int anchor_pos, int num_draft, int tree_size,
    DFlash2TreeResult* h_out_tree, int slot_id,
    const DFlash2SelectParams* sel_params) {
    if (!loaded || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    const int B = std::min(num_draft + 1, cfg.block_size);
    const int nd = B - 1;
    const int T_cap = std::clamp(tree_size, 1, kMaxDf2TreeNodes);
    if (nd <= 0) return 0;

    DFlash2SelectParams sp{};
    if (hooks.resolve_select_params) {
        sp = hooks.resolve_select_params(sel_params);
    } else if (sel_params) {
        sp = *sel_params;
    } else {
        sp.inv_temp = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.softcap = 0.0f;
    }

    int32_t* d_at = d_anchor_tok + slot_id;
    int32_t* d_ap = d_anchor_pos + slot_id;
    DFlash2SelectParams* d_sp = d_sel_params + slot_id;
    DFlash2TreeResult* d_to = d_tree_out + slot_id;

    DF2_CHECK_CUDA(cudaMemcpyAsync(d_at, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    DF2_CHECK_CUDA(cudaMemcpyAsync(d_ap, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    DF2_CHECK_CUDA(cudaMemcpyAsync(d_sp, &sp, sizeof(DFlash2SelectParams), cudaMemcpyHostToDevice, stream));
    if (hooks.prepare_anchor) {
        hooks.prepare_anchor(anchor_tok, slot_id, stream);
    }

    auto run_tree_gpu = [&]() {
        run_draft_backbone(B, nd, slot_id, d_at, d_ap);
        dflash2_cuda::launch_select_tree(
            d_at, d_top_v, d_top_i, d_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
            d_to, nd, T_cap, cfg.has_candidate_selector ? cfg.selector_rank : 0, cfg.selector_top_k, stream, d_sp);
    };

    const int graph_key = (B - 1) * kMaxDf2TreeNodes + (T_cap - 1);
    if (use_cuda_graph && slot_id >= 0 && slot_id < (int)draft_tree_graphs.size() &&
        B >= 2 && B <= max_graph_block && graph_key >= 0 && graph_key < 256) {
        if (!draft_tree_graphs[(size_t)slot_id][(size_t)graph_key]) {
            cudaGraph_t graph = nullptr;
            DF2_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_tree_gpu();
            DF2_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            DF2_CHECK_CUDA(cudaGraphInstantiate(&draft_tree_graphs[(size_t)slot_id][(size_t)graph_key], graph, nullptr, nullptr, 0));
            DF2_CHECK_CUDA(cudaGraphDestroy(graph));
        }
        DF2_CHECK_CUDA(cudaGraphLaunch(draft_tree_graphs[(size_t)slot_id][(size_t)graph_key], stream));
    } else {
        run_tree_gpu();
    }

    if (h_out_tree) {
        DF2_CHECK_CUDA(cudaMemcpyAsync(h_out_tree, d_to, sizeof(DFlash2TreeResult), cudaMemcpyDeviceToHost, stream));
    }
    DF2_CHECK_CUDA(cudaStreamSynchronize(stream));
    return h_out_tree ? h_out_tree->num_nodes : T_cap;
}

}
