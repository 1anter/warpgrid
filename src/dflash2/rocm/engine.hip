#include "dflash2/rocm/engine.hpp"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace ink {

#define DF2_CHECK_HIP(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        throw std::runtime_error(std::string("DFlash2 HIP error: ") + hipGetErrorString(_e)); \
    } \
} while (0)

#define DF2_CHECK_HIPBLAS(call) do { \
    hipblasStatus_t _s = (call); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("DFlash2 hipBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

DFlash2RocmEngine::~DFlash2RocmEngine() {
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

void* DFlash2RocmEngine::gpu_alloc(size_t bytes) {
    const size_t alloc_b = std::max<size_t>(bytes, 16u);
    void* p = nullptr;
    int dev = 0;
    int integrated = 0;
    const bool is_integrated =
        (hipGetDevice(&dev) == hipSuccess &&
         hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess &&
         integrated != 0);
    if (is_integrated) {
        size_t free_b = 0u, total_b = 0u;
        constexpr size_t kUmaVramReserveBytes = 1ull << 30;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
            (free_b < alloc_b || (free_b - alloc_b) < kUmaVramReserveBytes)) {
            if (hipMallocManaged(&p, alloc_b) == hipSuccess) {
                allocs.push_back(p);
                return p;
            }
            p = nullptr;
        }
    }
    hipError_t err = hipMalloc(&p, alloc_b);
    if (err != hipSuccess && is_integrated) {
        err = hipMallocManaged(&p, alloc_b);
    }
    DF2_CHECK_HIP(err);
    allocs.push_back(p);
    return p;
}

__hip_bfloat16* DFlash2RocmEngine::load_bf16(const std::string& name) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16") {
        throw std::runtime_error("DFlash2RocmEngine: expected BF16 for " + name + ", got " + info.dtype);
    }
    std::vector<uint8_t> buf(info.nbytes);
    st.read_into(name, buf.data(), buf.size());
    auto* ptr = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(buf.size()));
    DF2_CHECK_HIP(hipMemcpy(ptr, buf.data(), buf.size(), hipMemcpyHostToDevice));
    return ptr;
}

void DFlash2RocmEngine::bf16_linear(
    const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y, int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    DF2_CHECK_HIPBLAS(hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        W, HIP_R_16BF, K,
        X, HIP_R_16BF, K,
        &beta,
        Y, HIP_R_16BF, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

void DFlash2RocmEngine::load(const DFlash2RocmLoadOptions& opts, DFlash2RocmTargetHooks target_hooks) {
    hooks = std::move(target_hooks);
    hipblas = opts.hipblas;
    stream = opts.stream;
    default_embed_bf16 = opts.target_embed_bf16;
    default_lm_bf16 = opts.target_lm_bf16;
    target_vocab_size = opts.target_vocab_size;
    default_hot_vocab = dflash2_hot_vocab_size(opts.target_vocab_size, opts.default_hot_vocab);
    max_slots = std::max(1, opts.n_slots);
    max_graph_block = std::clamp(opts.max_graph_block, 2, 16);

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

    const int n_taps = (int)cfg.target_layer_ids.size();
    const int D = cfg.hidden_size;
    const int q_dim = cfg.num_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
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
            lw.q_proj = load_bf16(p + "self_attn.q_proj.weight");
            lw.k_proj = load_bf16(p + "self_attn.k_proj.weight");
            lw.v_proj = load_bf16(p + "self_attn.v_proj.weight");
            lw.o_proj = load_bf16(p + "self_attn.o_proj.weight");
            lw.gate_proj = load_bf16(p + "mlp.gate_proj.weight");
            lw.up_proj = load_bf16(p + "mlp.up_proj.weight");
            lw.down_proj = load_bf16(p + "mlp.down_proj.weight");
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
        const size_t bytes = sizeof(__hip_bfloat16) * (size_t)max_slots * (size_t)cap * (size_t)kv_dim;
        k_cache[(size_t)l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(bytes));
        v_cache[(size_t)l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(bytes));
        DF2_CHECK_HIP(hipMemsetAsync(k_cache[(size_t)l], 0, bytes, stream));
        DF2_CHECK_HIP(hipMemsetAsync(v_cache[(size_t)l], 0, bytes, stream));
    }

    max_ctx_cap = std::max(64, std::min(opts.max_ctx_chunk, std::max(64, opts.ctx_cap_limit)));
    d_ctx_cat = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)n_taps * (size_t)D));
    d_ctx_fc = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)D));
    d_ctx_norm = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)D));
    d_ctx_k = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)kv_dim));
    d_ctx_v = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_ctx_cap * (size_t)kv_dim));

    const int blk = cfg.block_size;
    d_df2_tokens = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)blk));
    d_res = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)D));
    d_x = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)D));
    d_xc = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)D));
    if (dyn_dim > 0) {
        d_dyn = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)dyn_dim));
    }
    d_q = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)q_dim));
    d_k = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)kv_dim));
    d_v = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)kv_dim));
    d_attn_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)q_dim));
    d_attn_part_o = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * 16u * (size_t)blk * (size_t)q_dim));
    d_attn_part_ml = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * 16u * (size_t)blk * (size_t)cfg.num_heads * 2u));
    d_proj_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)D));
    if (opts.allocate_default_mlp_scratch) {
        d_mlp_g = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)cfg.intermediate_size));
        d_mlp_u = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)cfg.intermediate_size));
    }
    if (cfg.has_candidate_selector) {
        d_h_sel = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)blk * (size_t)cfg.selector_rank));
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

    draft_graphs.assign((size_t)max_slots, {});
    if (const char* ev = std::getenv("WARPGRID_DISABLE_HIP_GRAPH"); ev && std::atoi(ev) != 0) {
        use_hip_graph = false;
    }
    swa_window = dflash2_server_swa_window(cfg);
    DF2_CHECK_HIP(hipStreamSynchronize(stream));
    loaded = true;
}

void DFlash2RocmEngine::invalidate_draft_graphs() {
    for (auto& slot_graphs : draft_graphs) {
        for (auto& ge : slot_graphs) {
            if (ge) {
                (void)hipGraphExecDestroy(ge);
                ge = nullptr;
            }
        }
    }
}

void DFlash2RocmEngine::reset_slot(int slot_id) {
    if (!loaded || slot_id < 0 || slot_id >= max_slots) return;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const int cap = layer_kv_cap[(size_t)l];
        const size_t bytes = sizeof(__hip_bfloat16) * (size_t)cap * (size_t)kv_dim;
        DF2_CHECK_HIP(hipMemsetAsync(k_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim, 0, bytes, stream));
        DF2_CHECK_HIP(hipMemsetAsync(v_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim, 0, bytes, stream));
    }
}

void DFlash2RocmEngine::store_context_kv(
    const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    if (!loaded || T <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    const int n_taps = (int)cfg.target_layer_ids.size();
    const int D = cfg.hidden_size;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int chunk_cap = std::max(1, max_ctx_cap);
    for (int off = 0; off < T; off += chunk_cap) {
        const int cur_T = std::min(T - off, chunk_cap);
        const __hip_bfloat16* cur_taps = aux_taps + (size_t)off * (size_t)D;
        const int cur_start = start_pos + off;
        dflash2_rocm::launch_concat_taps(cur_taps, aux_stride, d_ctx_cat, cur_T, D, n_taps, stream);
        if (hooks.fc_proj) {
            hooks.fc_proj(d_ctx_cat, d_ctx_fc, cur_T, stream);
        } else {
            bf16_linear(d_ctx_cat, df2_fc, d_ctx_fc, cur_T, D, n_taps * D);
        }
        dflash2_rocm::launch_rmsnorm(d_ctx_fc, df2_hidden_norm, d_ctx_norm, cur_T, D, cfg.rms_norm_eps, stream);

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
            dflash2_rocm::launch_head_norm_rope(
                d_ctx_k, lw.k_norm, cur_T, cfg.num_kv_heads, cfg.head_dim, cur_start, nullptr,
                cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);
            __hip_bfloat16* kc = k_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            __hip_bfloat16* vc = v_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            dflash2_rocm::launch_store_ring_kv(d_ctx_k, d_ctx_v, kc, vc, cur_T, cur_start, cap, kv_dim, stream);
        }
    }
}

int DFlash2RocmEngine::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!loaded || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    const int B = std::min(num_draft + 1, cfg.block_size);
    const int nd = B - 1;
    if (nd <= 0) return 0;

    const int D = cfg.hidden_size;
    const int q_dim = cfg.num_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int dyn_dim = cfg.dyn_conv_dim();
    const int K_conv = cfg.conv_kernel_size;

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
    int32_t* d_dt = d_draft_tok + (size_t)slot_id * (size_t)cfg.block_size;
    DFlash2SelectParams* d_sp = d_sel_params + slot_id;
    DraftTokenDist* d_qo = d_q_out + (size_t)slot_id * (size_t)cfg.block_size;

    DF2_CHECK_HIP(hipMemcpyAsync(d_at, &anchor_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream));
    DF2_CHECK_HIP(hipMemcpyAsync(d_ap, &anchor_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
    DF2_CHECK_HIP(hipMemcpyAsync(d_sp, &sp, sizeof(DFlash2SelectParams), hipMemcpyHostToDevice, stream));

    auto run_draft_gpu = [&]() {
        if (hooks.embed_block) {
            hooks.embed_block(d_at, cfg.mask_token_id, d_res, B, slot_id, stream);
        } else {
            dflash2_rocm::launch_fill_block_tokens(d_at, cfg.mask_token_id, d_df2_tokens, B, stream);
            dflash2_rocm::launch_embed_lookup(d_df2_tokens, default_embed_bf16, d_res, B, D, target_vocab_size, stream);
        }

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers[(size_t)l];
            const int cap = layer_kv_cap[(size_t)l];
            const int win = cfg.layer_window(l);
            const int use_rope = cfg.layer_uses_rope(l) ? 1 : 0;

            if (l == 0) {
                dflash2_rocm::launch_rmsnorm(d_res, lw.input_ln, d_x, B, D, cfg.rms_norm_eps, stream);
            }

            const __hip_bfloat16* attn_in = d_x;
            if (cfg.has_dynamic_conv) {
                if (hooks.attn_conv_proj) {
                    hooks.attn_conv_proj(l, d_x, d_dyn, B, stream);
                } else {
                    bf16_linear(d_x, lw.attn_conv_proj, d_dyn, B, dyn_dim, D);
                }
                dflash2_rocm::launch_grouped_dyn_conv(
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

            dflash2_rocm::launch_head_norm_rope(
                d_q, lw.q_norm, B, cfg.num_heads, cfg.head_dim, 0, d_ap, cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);
            dflash2_rocm::launch_head_norm_rope(
                d_k, lw.k_norm, B, cfg.num_kv_heads, cfg.head_dim, 0, d_ap, cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);

            const __hip_bfloat16* kc = k_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            const __hip_bfloat16* vc = v_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            if (hooks.block_attn) {
                hooks.block_attn(l, d_q, d_k, d_v, kc, vc, d_attn_out, d_ap, B, cap, win, stream);
            } else {
                const int n_splits = dflash2_rocm::select_block_attn_splits(cap, win, cfg.head_dim);
                if (n_splits > 1 && d_attn_part_o && d_attn_part_ml) {
                    dflash2_rocm::launch_block_attn_splitk(
                        d_q, d_k, d_v, kc, vc, d_attn_part_o, d_attn_part_ml, d_attn_out, d_ap, B, cap, win,
                        cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, n_splits, stream);
                } else {
                    dflash2_rocm::launch_block_attn(
                        d_q, d_k, d_v, kc, vc, d_attn_out, d_ap, B, cap, win,
                        cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, stream);
                }
            }

            if (hooks.o_proj) {
                hooks.o_proj(l, d_attn_out, d_proj_out, B, stream);
            } else {
                bf16_linear(d_attn_out, lw.o_proj, d_proj_out, B, D, q_dim);
            }

            const __hip_bfloat16* attn_res_add = d_proj_out;
            if (cfg.has_dynamic_conv) {
                dflash2_rocm::launch_grouped_dyn_conv(
                    d_proj_out, lw.attn_conv_base + (size_t)K_conv * (size_t)D, d_dyn, d_xc,
                    B, D, cfg.conv_group_size, K_conv, 1, stream);
                attn_res_add = d_xc;
            }
            dflash2_rocm::launch_add_rmsnorm(d_res, attn_res_add, lw.post_ln, d_x, B, D, cfg.rms_norm_eps, stream);

            const __hip_bfloat16* mlp_in = d_x;
            if (cfg.has_dynamic_conv) {
                if (hooks.mlp_conv_proj) {
                    hooks.mlp_conv_proj(l, d_x, d_dyn, B, stream);
                } else {
                    bf16_linear(d_x, lw.mlp_conv_proj, d_dyn, B, dyn_dim, D);
                }
                dflash2_rocm::launch_grouped_dyn_conv(
                    d_x, lw.mlp_conv_base, d_dyn, d_xc, B, D, cfg.conv_group_size, K_conv, 0, stream);
                mlp_in = d_xc;
            }

            if (hooks.mlp_forward) {
                hooks.mlp_forward(l, mlp_in, d_proj_out, B, stream);
            } else {
                bf16_linear(mlp_in, lw.gate_proj, d_mlp_g, B, cfg.intermediate_size, D);
                bf16_linear(mlp_in, lw.up_proj, d_mlp_u, B, cfg.intermediate_size, D);
                dflash2_rocm::launch_swiglu_inplace(d_mlp_g, d_mlp_u, B * cfg.intermediate_size, stream);
                bf16_linear(d_mlp_g, lw.down_proj, d_proj_out, B, D, cfg.intermediate_size);
            }

            const __hip_bfloat16* mlp_res_add = d_proj_out;
            if (cfg.has_dynamic_conv) {
                dflash2_rocm::launch_grouped_dyn_conv(
                    d_proj_out, lw.mlp_conv_base + (size_t)K_conv * (size_t)D, d_dyn, d_xc,
                    B, D, cfg.conv_group_size, K_conv, 1, stream);
                mlp_res_add = d_xc;
            }

            if (l + 1 < cfg.num_layers) {
                dflash2_rocm::launch_add_rmsnorm(d_res, mlp_res_add, layers[(size_t)(l + 1)].input_ln, d_x, B, D, cfg.rms_norm_eps, stream);
            } else {
                dflash2_rocm::launch_add_rmsnorm(d_res + D, mlp_res_add + D, df2_final_norm, d_x, nd, D, cfg.rms_norm_eps, stream);
            }
        }

        if (hooks.lm_head_and_topk) {
            hooks.lm_head_and_topk(d_x, nd, d_top_v, d_top_i, stream);
        } else {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            DF2_CHECK_HIPBLAS(hipblasGemmEx(
                hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                default_hot_vocab, nd, D,
                &alpha,
                default_lm_bf16, HIP_R_16BF, D,
                d_x, HIP_R_16BF, D,
                &beta,
                d_default_logits_f32, HIP_R_32F, default_hot_vocab,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            dflash2_rocm::launch_topk_f32(
                d_default_logits_f32, d_top_v, d_top_i, nullptr, nd, default_hot_vocab, cfg.selector_top_k, stream);
        }

        if (cfg.has_candidate_selector) {
            if (hooks.sel_hproj) {
                hooks.sel_hproj(d_x, d_h_sel, nd, stream);
            } else {
                bf16_linear(d_x, df2_sel_hproj, d_h_sel, nd, cfg.selector_rank, D);
            }
        }

        if (hooks.select_path) {
            hooks.select_path(
                d_at, d_top_v, d_top_i, d_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
                d_dt, d_sp, d_qo, nd, cfg.has_candidate_selector ? cfg.selector_rank : 0, cfg.selector_top_k, stream);
        } else {
            dflash2_rocm::launch_select_path(
                d_at, d_top_v, d_top_i, d_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
                d_dt, d_qo, nd, cfg.has_candidate_selector ? cfg.selector_rank : 0, cfg.selector_top_k, stream, d_sp);
        }
    };

    if (use_hip_graph && slot_id >= 0 && slot_id < (int)draft_graphs.size() && B >= 2 && B <= max_graph_block) {
        if (!draft_graphs[(size_t)slot_id][B]) {
            hipGraph_t graph = nullptr;
            DF2_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
            run_draft_gpu();
            DF2_CHECK_HIP(hipStreamEndCapture(stream, &graph));
            DF2_CHECK_HIP(hipGraphInstantiate(&draft_graphs[(size_t)slot_id][B], graph, nullptr, nullptr, 0));
            DF2_CHECK_HIP(hipGraphDestroy(graph));
        }
        DF2_CHECK_HIP(hipGraphLaunch(draft_graphs[(size_t)slot_id][B], stream));
    } else {
        run_draft_gpu();
    }

    DF2_CHECK_HIP(hipMemcpyAsync(h_out_drafts, d_dt, sizeof(int32_t) * (size_t)nd, hipMemcpyDeviceToHost, stream));
    if (h_out_q) {
        DF2_CHECK_HIP(hipMemcpyAsync(h_out_q, d_qo, sizeof(DraftTokenDist) * (size_t)nd, hipMemcpyDeviceToHost, stream));
    }
    DF2_CHECK_HIP(hipStreamSynchronize(stream));
    return nd;
}

}
