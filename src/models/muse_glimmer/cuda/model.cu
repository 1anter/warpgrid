#include "models/muse_glimmer/cuda/model.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink {

#define MG_CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e)); \
    } \
} while (0)

#define MG_CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("cuBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

MuseGlimmerModel::~MuseGlimmerModel() {
    shutdown_tp_workers();
    destroy_graphs();
    for (auto& kv : fp4_lt_plans) {
        if (kv.second.layoutA) (void)cublasLtMatrixLayoutDestroy(kv.second.layoutA);
        if (kv.second.layoutB) (void)cublasLtMatrixLayoutDestroy(kv.second.layoutB);
        if (kv.second.layoutD) (void)cublasLtMatrixLayoutDestroy(kv.second.layoutD);
    }
    fp4_lt_plans.clear();
    if (fp4_lt_desc) {
        (void)cublasLtMatmulDescDestroy(fp4_lt_desc);
        fp4_lt_desc = nullptr;
    }
    if (cublas_lt) {
        (void)cublasLtDestroy(cublas_lt);
        cublas_lt = nullptr;
    }
    for (void* p : owned_allocs) {
        if (p) (void)cudaFree(p);
    }
    owned_allocs.clear();
    if (cublas) {
        (void)cublasDestroy(cublas);
        cublas = nullptr;
    }
    if (stream) {
        (void)cudaStreamDestroy(stream);
        stream = nullptr;
    }
}

void MuseGlimmerModel::destroy_graphs() {
    for (auto& g : decode_graphs) {
        if (g) {
            (void)cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    decode_graphs.clear();
    for (auto& g : batch_decode_graphs) {
        if (g) {
            (void)cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    batch_decode_graphs.clear();
    for (auto& arr : verify_greedy_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    verify_greedy_graphs.clear();
    for (auto& arr : verify_logits_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    verify_logits_graphs.clear();
}

void* MuseGlimmerModel::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    MG_CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
    owned_allocs.push_back(p);
    return p;
}

void MuseGlimmerModel::gpu_free(void* ptr) {
    if (!ptr) return;
    auto it = std::find(owned_allocs.begin(), owned_allocs.end(), ptr);
    if (it != owned_allocs.end()) {
        *it = owned_allocs.back();
        owned_allocs.pop_back();
    }
    (void)cudaFree(ptr);
}

void MuseGlimmerModel::release_nvfp4_weight(MuseGlimmerNvfp4Weight& w) {
    gpu_free(w.fp4);
    gpu_free(w.sc);
    gpu_free(w.sc_swiz);
    w = MuseGlimmerNvfp4Weight{};
}

__nv_bfloat16* MuseGlimmerModel::load_bf16_tensor(const std::string& name) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16") {
        throw std::runtime_error("Expected BF16 tensor for " + name + ", got " + info.dtype);
    }
    std::vector<uint8_t> h_buf(info.nbytes);
    st.read_into(name, h_buf.data(), h_buf.size());
    auto* d_ptr = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(h_buf.size()));
    MG_CHECK_CUDA(cudaMemcpy(d_ptr, h_buf.data(), h_buf.size(), cudaMemcpyHostToDevice));
    weight_bytes_total_ += h_buf.size();
    return d_ptr;
}

MuseGlimmerNvfp4Weight MuseGlimmerModel::load_nvfp4_tensor(const std::string& prefix, int N, int K, bool need_swiz) {
    return load_nvfp4_tensor_sharded(prefix, N, K, 0, N, 0, K, need_swiz);
}

MuseGlimmerNvfp4Weight MuseGlimmerModel::load_nvfp4_tensor_sharded(
    const std::string& prefix, int full_N, int full_K,
    int row_start, int local_N, int col_start, int local_K, bool need_swiz) {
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
    if ((col_start & 15) != 0 || (local_K & 15) != 0) {
        throw std::runtime_error("NVFP4 sharded K must be 16-aligned for " + prefix);
    }
    MuseGlimmerNvfp4Weight w;
    w.N = local_N;
    w.K = local_K;

    std::vector<uint8_t> h_w_full(wi.nbytes);
    st.read_into(w_name, h_w_full.data(), h_w_full.size());
    std::vector<uint8_t> h_sc_full(sci.nbytes);
    st.read_into(sc_name, h_sc_full.data(), h_sc_full.size());

    const size_t full_w_row = static_cast<size_t>(full_K) >> 1;
    const size_t full_sc_row = static_cast<size_t>(full_K) >> 4;
    const size_t loc_w_row = static_cast<size_t>(local_K) >> 1;
    const size_t loc_sc_row = static_cast<size_t>(local_K) >> 4;
    const size_t col_w_off = static_cast<size_t>(col_start) >> 1;
    const size_t col_sc_off = static_cast<size_t>(col_start) >> 4;

    const uint8_t* w_src = h_w_full.data();
    const uint8_t* sc_src = h_sc_full.data();
    size_t w_bytes = h_w_full.size();
    size_t sc_bytes = h_sc_full.size();
    std::vector<uint8_t> h_w_shard;
    std::vector<uint8_t> h_sc_shard;
    if (row_start != 0 || local_N != full_N || col_start != 0 || local_K != full_K) {
        w_bytes = static_cast<size_t>(local_N) * loc_w_row;
        sc_bytes = static_cast<size_t>(local_N) * loc_sc_row;
        if (col_start == 0 && local_K == full_K) {
            w_src = h_w_full.data() + static_cast<size_t>(row_start) * full_w_row;
            sc_src = h_sc_full.data() + static_cast<size_t>(row_start) * full_sc_row;
        } else {
            h_w_shard.resize(w_bytes);
            h_sc_shard.resize(sc_bytes);
            for (int r = 0; r < local_N; ++r) {
                const size_t sr = static_cast<size_t>(row_start + r);
                std::memcpy(h_w_shard.data() + static_cast<size_t>(r) * loc_w_row,
                            h_w_full.data() + sr * full_w_row + col_w_off, loc_w_row);
                std::memcpy(h_sc_shard.data() + static_cast<size_t>(r) * loc_sc_row,
                            h_sc_full.data() + sr * full_sc_row + col_sc_off, loc_sc_row);
            }
            w_src = h_w_shard.data();
            sc_src = h_sc_shard.data();
        }
    }

    w.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(w_bytes));
    MG_CHECK_CUDA(cudaMemcpy(w.fp4, w_src, w_bytes, cudaMemcpyHostToDevice));

    w.sc = reinterpret_cast<uint8_t*>(gpu_alloc(sc_bytes));
    MG_CHECK_CUDA(cudaMemcpy(w.sc, sc_src, sc_bytes, cudaMemcpyHostToDevice));

    if (need_swiz && use_nvfp4_tc_prefill && (local_N % 128) == 0 && (local_K % 64) == 0) {
        w.sc_swiz = reinterpret_cast<uint8_t*>(gpu_alloc(sc_bytes));
        launch_mg_swizzle_nvfp4_scales(w.sc, w.sc_swiz, local_N, local_K >> 4, stream);
    }

    if (gsi.dtype == "F32") {
        st.read_into(gs_name, &w.global_scale, sizeof(float));
    } else if (gsi.dtype == "BF16") {
        uint16_t u16 = 0;
        st.read_into(gs_name, &u16, sizeof(uint16_t));
        uint32_t bits = (uint32_t)u16 << 16;
        std::memcpy(&w.global_scale, &bits, sizeof(float));
    } else {
        throw std::runtime_error("Unsupported weight_scale_2 dtype " + gsi.dtype + " for " + gs_name);
    }
    weight_bytes_total_ += w_bytes + sc_bytes;
    return w;
}

void MuseGlimmerModel::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = MuseGlimmerConfig::load(model_dir + "/config.json");
    logit_softcap_ = cfg.final_logit_softcapping;
    cfg.final_logit_softcapping = 0.0f;
    max_seq_len = std::min(max_seq, cfg.max_position_embeddings);
    max_batch_tokens = std::max(1, max_chunk);
    max_slots = std::max(1, n_slots);
    num_snapshots = 0;
    num_kv_blocks = std::max(1, ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize) * max_slots);

    int dev = 0;
    MG_CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    MG_CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    gpu_name_ = prop.name;
    vram_total_mib_ = (double)prop.totalGlobalMem / (1024.0 * 1024.0);
    unified_memory_ = (prop.integrated != 0);
    has_blackwell_tc = (prop.major >= 10);
    use_nvfp4_tc_prefill = has_blackwell_tc;
    use_nvfp4_tc_attn = has_blackwell_tc;
    if (const char* ev = std::getenv("WARPGRID_MG_NVFP4_TC_PREFILL"); ev) {
        use_nvfp4_tc_prefill = has_blackwell_tc && (std::atoi(ev) != 0);
    }
    if (const char* ev = std::getenv("WARPGRID_MG_NVFP4_TC_ATTN"); ev) {
        use_nvfp4_tc_attn = use_nvfp4_tc_prefill && (std::atoi(ev) != 0);
    } else {
        use_nvfp4_tc_attn = use_nvfp4_tc_prefill;
    }

    MG_CHECK_CUDA(cudaStreamCreate(&stream));
    MG_CHECK_CUBLAS(cublasCreate(&cublas));
    MG_CHECK_CUBLAS(cublasSetStream(cublas, stream));
    if (use_nvfp4_tc_prefill) {
        MG_CHECK_CUBLAS(cublasLtCreate(&cublas_lt));
        MG_CHECK_CUBLAS(cublasLtMatmulDescCreate(&fp4_lt_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_lt_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_lt_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_lt_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_lt_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
        d_lt_workspace = gpu_alloc(kLtWorkspaceBytes);
    }

    st.open(model_dir);

    const std::string lm_prefix = st.has("model.language_model.embed_tokens.weight")
                                      ? "model.language_model"
                                      : "model";

    if (tp_size < 1) throw std::runtime_error("tp_size must be >= 1");
    if (tp_rank < 0 || tp_rank >= tp_size) throw std::runtime_error("tp_rank out of range");
    if (cfg.num_attention_heads % tp_size != 0) {
        throw std::runtime_error("MuseGlimmer num_attention_heads not divisible by tp_size");
    }
    if (cfg.intermediate_size % tp_size != 0 || ((cfg.intermediate_size / tp_size) & 15) != 0) {
        throw std::runtime_error("MuseGlimmer intermediate_size must be divisible by tp_size with 16-aligned shard");
    }
    tp_q_heads_ = cfg.num_attention_heads / tp_size;
    tp_q_head_start_ = tp_rank * tp_q_heads_;
    if (cfg.num_key_value_heads >= tp_size && (cfg.num_key_value_heads % tp_size) == 0) {
        tp_kv_heads_ = cfg.num_key_value_heads / tp_size;
        tp_kv_head_start_ = tp_rank * tp_kv_heads_;
    } else if (tp_size % cfg.num_key_value_heads == 0) {
        tp_kv_heads_ = 1;
        tp_kv_head_start_ = (tp_rank * cfg.num_key_value_heads) / tp_size;
    } else {
        tp_kv_heads_ = cfg.num_key_value_heads;
        tp_kv_head_start_ = 0;
    }
    tp_inter_local_ = cfg.intermediate_size / tp_size;
    tp_inter_start_ = tp_rank * tp_inter_local_;
    if (tp_size > 1) {
        if (!dflash2_dir.empty() || spec_ngram || draft_k > 0) {
            throw std::runtime_error("MuseGlimmer TP > 1 does not yet support speculative decoding (--dflash2 / --spec-ngram / --draft-k)");
        }
        use_cuda_graph = false;
        tp_comm.init(tp_size, tp_rank, tp_master);
    }

    const int D = cfg.hidden_size;
    const int full_I = cfg.intermediate_size;
    const int full_Qdim = cfg.num_attention_heads * cfg.head_dim;
    const int full_KVdim = cfg.num_key_value_heads * cfg.head_dim;
    const int I = tp_inter_local_;
    const int Qdim = tp_q_heads_ * cfg.head_dim;
    const int KVdim = tp_kv_heads_ * cfg.head_dim;

    const int swa_slack = 8192;
    const int sliding_kv_cap = std::min(max_seq_len, cfg.sliding_window + std::max(max_batch_tokens, swa_slack));
    inplace_max_trunc_ = (sliding_kv_cap >= max_seq_len) ? max_seq_len : std::max(0, sliding_kv_cap - cfg.sliding_window);

    pp_layer_start = 0;
    pp_layer_end = cfg.num_hidden_layers - 1;
    tp_failed_over_ = false;
    lm_prefix_ = lm_prefix;
    sliding_kv_cap_ = sliding_kv_cap;
    {
        const uint64_t w_elems = 3ull * (uint64_t)full_Qdim * (uint64_t)D +
                                 2ull * (uint64_t)full_KVdim * (uint64_t)D +
                                 3ull * (uint64_t)full_I * (uint64_t)D;
        const uint64_t w_bytes = (w_elems * 9ull) / 16ull;
        const uint64_t avg_kv_cap = (uint64_t)(
            (uint64_t)cfg.num_sliding_layers() * (uint64_t)sliding_kv_cap +
            (uint64_t)cfg.num_full_layers() * (uint64_t)max_seq_len) /
            (uint64_t)std::max(1, cfg.num_hidden_layers);
        const uint64_t kv_per_layer = 4ull * (uint64_t)max_slots * avg_kv_cap * (uint64_t)full_KVdim;
        pp_bytes_per_layer_ = std::max<uint64_t>(1ull, w_bytes + kv_per_layer);
    }

    auto load_local_layers = [&](int ls, int le, uint64_t& out_used, uint64_t& out_total) -> bool {
        return load_pp_layer_range(ls, le, pp_cfg.role == PpRole::Tail, out_used, out_total);
    };

    auto load_stage_with_tp = [&](int ls, int le, uint64_t& agg_used, uint64_t& agg_total) -> bool {
        if (tp_size > 1 && tp_rank == 0) {
            int32_t rng[2] = {ls, le};
            tp_comm.ctrl.broadcast_bytes(rng, sizeof(rng));
        }
        uint64_t my_used = 0, my_total = 0;
        bool ok = load_local_layers(ls, le, my_used, my_total);
        agg_used = my_used;
        agg_total = my_total;
        if (tp_size > 1 && tp_rank == 0) {
            for (int r = 1; r < tp_size; ++r) {
                uint64_t peer_mem[2] = {0, 0};
                tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), peer_mem, sizeof(peer_mem));
                agg_used += peer_mem[0];
                agg_total += peer_mem[1];
            }
        }
        return ok;
    };

    if (pp_cfg.enabled()) {
        if (!dflash2_dir.empty() || spec_ngram || draft_k > 0) {
            throw std::runtime_error("PP mode does not yet support speculative decoding (--dflash2 / --spec-ngram / --draft-k)");
        }
        use_cuda_graph = false;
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

        size_t local_free_b = 0, local_total_b = 0;
        (void)cudaMemGetInfo(&local_free_b, &local_total_b);
        const int est_max_L = std::max(max_slots, 16);
        const int est_max_T = ((std::max(max_batch_tokens, est_max_L) + 15) / 16) * 16;
        const bool est_load_all = (pp_cfg.role == PpRole::Head && pp_cfg.local_fallback);
        const uint64_t embed_b = (pp_cfg.role == PpRole::Head)
            ? (((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) : 0ull;
        const uint64_t lm_b = (pp_cfg.role == PpRole::Tail || pp_cfg.role == PpRole::Worker || est_load_all)
            ? ((((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) + (uint64_t)D * 2ull) : 0ull;
        const uint64_t act_b = (uint64_t)est_max_T *
            (uint64_t)(3 * D + 3 * Qdim + 2 * KVdim + 3 * I) * sizeof(__nv_bfloat16);
        const uint64_t deq_b = (uint64_t)std::max(I, D) * (uint64_t)std::max(I, D) * sizeof(__nv_bfloat16);
        const uint64_t log_b = (uint64_t)est_max_L * (uint64_t)cfg.vocab_size * sizeof(float);
        const uint64_t fixed_reserve = embed_b + lm_b + act_b + deq_b + log_b;
        const uint64_t usable_free_b = (local_free_b > fixed_reserve)
            ? (static_cast<uint64_t>(local_free_b) - fixed_reserve) : 0ull;
        struct RankCapWire {
            uint64_t free_b;
            uint64_t total_b;
            double bw_gbps;
        };
        if (tp_size > 1 && tp_rank > 0) {
            RankCapWire mine{usable_free_b, static_cast<uint64_t>(local_total_b),
                             static_cast<double>(pp_cfg.bw_gbps)};
            tp_comm.ctrl.send_to_master(&mine, sizeof(mine));
            int32_t rng[2] = {0, -1};
            tp_comm.ctrl.recv_bytes(rng, sizeof(rng));
            uint64_t my_used = 0, my_total = 0;
            if (!load_local_layers(rng[0], rng[1], my_used, my_total)) {
                throw std::runtime_error("Invalid assigned PP layer range on TP worker");
            }
            uint64_t my_mem[2] = {my_used, my_total};
            tp_comm.ctrl.send_to_master(my_mem, sizeof(my_mem));
            pp_cfg.layer_start = rng[0];
            pp_cfg.layer_end = rng[1];
        } else {
            std::vector<PpNodeCapacity> rank_caps;
            rank_caps.push_back({usable_free_b, static_cast<double>(pp_cfg.bw_gbps)});
            uint64_t agg_total_b = static_cast<uint64_t>(local_total_b);
            for (int r = 1; r < tp_size; ++r) {
                RankCapWire peer{};
                tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), &peer, sizeof(peer));
                rank_caps.push_back({peer.free_b, peer.bw_gbps});
                agg_total_b += peer.total_b;
            }
            const PpNodeCapacity stage_cap = aggregate_tp_stage_capacity(rank_caps);
            pp_cfg.free_mem_bytes = stage_cap.free_mem_bytes;
            pp_cfg.total_mem_bytes = agg_total_b;
            pp_cfg.bw_gbps = static_cast<float>(stage_cap.bw_gbps);
            pp_cfg.tp_size = stage_cap.tp_size;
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
            hs.flags = pp_encode_handshake_flags(
                PpBackendId::Cuda, pp_cfg.auto_layers, pp_cfg.tp_size, pp_cfg.total_mem_bytes);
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
                    ok = pp_comm->negotiate_auto_layer_assignment(bytes_per_layer, assigned, load_stage_with_tp);
                } else {
                    ok = pp_comm->wait_and_apply_layer_assignment(assigned, load_stage_with_tp);
                }
                if (!ok) {
                    throw std::runtime_error("PP auto layer assignment failed");
                }
                pp_cfg.layer_start = assigned.layer_start;
                pp_cfg.layer_end = assigned.layer_end;
            } else {
                uint64_t mu = 0, mt = 0;
                if (!load_stage_with_tp(pp_cfg.layer_start, pp_cfg.layer_end, mu, mt)) {
                    throw std::runtime_error("Invalid --pp-layers range for MuseGlimmer");
                }
                if (mt > 0u) pp_comm->set_local_gpu_mem(mu, mt);
                if (!pp_comm->sync_ready_barrier()) {
                    throw std::runtime_error("PP post-load readiness barrier failed");
                }
            }
        }
        pp_slot_history.assign(max_slots, {});
        pp_slot_needs_replay.assign(max_slots, false);
    } else {
        uint64_t mu = 0, mt = 0;
        (void)load_local_layers(0, cfg.num_hidden_layers - 1, mu, mt);
    }

    const int max_L = std::max(max_slots, 16);
    const int max_T = ((std::max(max_batch_tokens, max_L) + 15) / 16) * 16;
    aux_stride = max_T;
    d_tokens = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_T * sizeof(int32_t)));
    d_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_out_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_L * sizeof(int32_t)));
    d_hidden = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)D * sizeof(__nv_bfloat16)));
    d_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)D * sizeof(__nv_bfloat16)));
    d_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)Qdim * sizeof(__nv_bfloat16)));
    d_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)KVdim * sizeof(__nv_bfloat16)));
    d_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)KVdim * sizeof(__nv_bfloat16)));
    d_gate = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)Qdim * sizeof(__nv_bfloat16)));
    d_attn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)Qdim * sizeof(__nv_bfloat16)));
    d_sub_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)D * sizeof(__nv_bfloat16)));
    d_mlp_gate = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)I * sizeof(__nv_bfloat16)));
    d_mlp_up = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)I * sizeof(__nv_bfloat16)));
    d_mlp_act = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)I * sizeof(__nv_bfloat16)));

    const size_t max_w_elems = (size_t)std::max(I, D) * (size_t)std::max(I, D);
    d_dequant_scratch = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(max_w_elems * sizeof(__nv_bfloat16)));
    if (use_nvfp4_tc_prefill) {
        const int max_T_s = ((max_T + 127) / 128) * 128;
        const int max_K = std::max(I, std::max(D, Qdim));
        d_act_fp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_T * (size_t)(max_K >> 1)));
        d_act_sc_swiz = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_T_s * (size_t)(max_K >> 4)));
    }
    d_logits_f32 = reinterpret_cast<float*>(gpu_alloc((size_t)max_L * (size_t)cfg.vocab_size * sizeof(float)));

    d_batch_positions = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_slots * sizeof(int32_t)));
    d_batch_k_ptrs = reinterpret_cast<__nv_bfloat16**>(
        gpu_alloc((size_t)cfg.num_hidden_layers * (size_t)max_slots * sizeof(__nv_bfloat16*)));
    d_batch_v_ptrs = reinterpret_cast<__nv_bfloat16**>(
        gpu_alloc((size_t)cfg.num_hidden_layers * (size_t)max_slots * sizeof(__nv_bfloat16*)));
    h_batch_k_ptrs.resize((size_t)cfg.num_hidden_layers * (size_t)max_slots);
    h_batch_v_ptrs.resize((size_t)cfg.num_hidden_layers * (size_t)max_slots);

    decode_graphs.assign(max_slots, nullptr);
    batch_decode_graphs.assign(max_slots + 1, nullptr);
    verify_greedy_graphs.assign(max_slots, {});
    verify_logits_graphs.assign(max_slots, {});
    slot_ngram_hist.assign(max_slots, {});
    slot_ngram_gate.assign(max_slots, {});
    slot_ngram_pre_verify_len.assign(max_slots, 0);
    if (const char* ev = std::getenv("WARPGRID_DISABLE_CUDA_GRAPH"); ev && std::atoi(ev) != 0) {
        use_cuda_graph = false;
    }

    if (!dflash2_dir.empty()) {
        df2.load(
            dflash2_dir,
            embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
            lm_head.fp4, lm_head.sc, lm_head.global_scale,
            cfg.vocab_size, cfg.output_multiplier, logit_softcap_, cfg.rms_norm_eps,
            cublas, stream, max_batch_tokens, max_slots, model_dir + "/tokenizer.json");
        df2.use_cuda_graph = use_cuda_graph;
        const int n_taps = (int)df2.target_layer_ids.size();
        d_aux_taps = reinterpret_cast<__nv_bfloat16*>(
            gpu_alloc(sizeof(__nv_bfloat16) * (size_t)n_taps * (size_t)aux_stride * (size_t)D));
        draft_k = muse_glimmer_default_draft_k(draft_k, df2.block_size);
    }

    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    if (pp_cfg.enabled()) {
        pp_act_buf.resize((size_t)max_T * (size_t)D);
    }
    model_load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[warpgrid] MuseGlimmer CUDA loaded on %s: %d layers (%d sliding/%d full), D=%d, I=%d, "
            "weights=%.2f GiB, KV=%.2f GiB (%d slots, max_seq=%d), load=%.2fs, cuda_graph=%s, nvfp4_tc=%s\n",
            gpu_name_.c_str(), cfg.num_hidden_layers, cfg.num_sliding_layers(), cfg.num_full_layers(),
            D, I, (double)weight_bytes_total_ / (1024.0 * 1024.0 * 1024.0),
            (double)kv_bytes_total_ / (1024.0 * 1024.0 * 1024.0),
            max_slots, max_seq_len, model_load_s_, use_cuda_graph ? "ON" : "OFF",
            use_nvfp4_tc_prefill ? (use_nvfp4_tc_attn ? "ALL" : "MLP") : "OFF");
}

void MuseGlimmerModel::fill_runtime_profile(RuntimeProfile& p) const {
    p.kv_format = "BF16";
    p.kv_compression_ratio = 1.0;
    p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)cfg.num_key_value_heads *
                           (double)cfg.head_dim * 2.0 * 2.0;
    p.kv_total_mib = (double)kv_bytes_total_ / (1024.0 * 1024.0);
    p.weight_format = "NVFP4";
    p.model_load_s = model_load_s_;
    p.gpu_name = gpu_name_;
    p.vram_total_mib = vram_total_mib_;
    p.unified_memory = unified_memory_;
    p.prefix_snapshots = num_snapshots;
}

bool MuseGlimmerModel::load_pp_layer_range(
    int ls, int le, bool need_tail_head, uint64_t& out_used, uint64_t& out_total) {
    pp_layer_start = ls;
    pp_layer_end = le;
    if (pp_layer_start < 0 || pp_layer_end < pp_layer_start || pp_layer_end >= cfg.num_hidden_layers) {
        return false;
    }
    if (pp_cfg.enabled()) {
        if (pp_cfg.role == PpRole::Head && pp_layer_start != 0) return false;
        if (pp_cfg.role == PpRole::Tail && pp_layer_end != cfg.num_hidden_layers - 1) return false;
    }
    const int D = cfg.hidden_size;
    const int full_I = cfg.intermediate_size;
    const int full_Qdim = cfg.num_attention_heads * cfg.head_dim;
    const int full_KVdim = cfg.num_key_value_heads * cfg.head_dim;
    const int I = tp_inter_local_ > 0 ? tp_inter_local_ : full_I;
    const int Qdim = (tp_q_heads_ > 0 ? tp_q_heads_ : cfg.num_attention_heads) * cfg.head_dim;
    const int KVdim = (tp_kv_heads_ > 0 ? tp_kv_heads_ : cfg.num_key_value_heads) * cfg.head_dim;

    const bool load_all_local = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head && pp_cfg.local_fallback);
    const bool need_embed = (!pp_cfg.enabled()) || (pp_cfg.role == PpRole::Head);
    const bool need_lm_head = (!pp_cfg.enabled()) || (pp_cfg.role == PpRole::Tail) || load_all_local || need_tail_head;
    const int load_start = (!pp_cfg.enabled() || load_all_local) ? 0 : pp_layer_start;
    const int load_end = (!pp_cfg.enabled() || load_all_local) ? (cfg.num_hidden_layers - 1) : pp_layer_end;

    if (need_embed && !embed_tokens.fp4) {
        embed_tokens = load_nvfp4_tensor(lm_prefix_ + ".embed_tokens", cfg.vocab_size, cfg.hidden_size);
    }
    if (need_lm_head && !lm_head.fp4) {
        lm_head = load_nvfp4_tensor("lm_head", cfg.vocab_size, cfg.hidden_size);
        final_norm = load_bf16_tensor(lm_prefix_ + ".norm.weight");
    }

    if ((int)layers.size() < cfg.num_hidden_layers) {
        layers.resize(cfg.num_hidden_layers);
    }
    if ((int)slots.size() < max_slots) {
        slots.resize(max_slots);
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (l >= load_start && l <= load_end) continue;
        auto& lw = layers[l];
        if (lw.input_layernorm) {
            gpu_free(lw.input_layernorm);
            gpu_free(lw.post_attention_layernorm);
            gpu_free(lw.pre_feedforward_layernorm);
            gpu_free(lw.post_feedforward_layernorm);
            lw.input_layernorm = nullptr;
            lw.post_attention_layernorm = nullptr;
            lw.pre_feedforward_layernorm = nullptr;
            lw.post_feedforward_layernorm = nullptr;
            release_nvfp4_weight(lw.q_proj);
            release_nvfp4_weight(lw.k_proj);
            release_nvfp4_weight(lw.v_proj);
            release_nvfp4_weight(lw.gate_proj);
            release_nvfp4_weight(lw.o_proj);
            release_nvfp4_weight(lw.mlp_gate_proj);
            release_nvfp4_weight(lw.mlp_up_proj);
            release_nvfp4_weight(lw.mlp_down_proj);
        }
        for (int s = 0; s < max_slots; ++s) {
            if (l < (int)slots[s].k_caches.size() && (slots[s].k_caches[l] || slots[s].v_caches[l])) {
                const size_t bytes = (size_t)lw.kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
                gpu_free(slots[s].k_caches[l]);
                gpu_free(slots[s].v_caches[l]);
                slots[s].k_caches[l] = nullptr;
                slots[s].v_caches[l] = nullptr;
                if (kv_bytes_total_ >= bytes * 2u) kv_bytes_total_ -= bytes * 2u;
                else kv_bytes_total_ = 0;
            }
        }
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[l];
        lw.is_sliding = cfg.is_sliding(l);
        lw.rope_theta = cfg.rope_theta_for_layer(l);
        lw.kv_cap = lw.is_sliding ? sliding_kv_cap_ : max_seq_len;
        if (l < load_start || l > load_end) continue;
        if (lw.input_layernorm) continue;

        const std::string lp = lm_prefix_ + ".layers." + std::to_string(l);
        lw.input_layernorm = load_bf16_tensor(lp + ".input_layernorm.weight");
        lw.post_attention_layernorm = load_bf16_tensor(lp + ".post_attention_layernorm.weight");
        lw.pre_feedforward_layernorm = load_bf16_tensor(lp + ".pre_feedforward_layernorm.weight");
        lw.post_feedforward_layernorm = load_bf16_tensor(lp + ".post_feedforward_layernorm.weight");

        lw.q_proj = load_nvfp4_tensor_sharded(
            lp + ".self_attn.q_proj", full_Qdim, D, tp_q_head_start_ * cfg.head_dim, Qdim, 0, D, use_nvfp4_tc_attn);
        lw.k_proj = load_nvfp4_tensor_sharded(
            lp + ".self_attn.k_proj", full_KVdim, D, tp_kv_head_start_ * cfg.head_dim, KVdim, 0, D, use_nvfp4_tc_attn);
        lw.v_proj = load_nvfp4_tensor_sharded(
            lp + ".self_attn.v_proj", full_KVdim, D, tp_kv_head_start_ * cfg.head_dim, KVdim, 0, D, use_nvfp4_tc_attn);
        lw.gate_proj = load_nvfp4_tensor_sharded(
            lp + ".self_attn.gate_proj", full_Qdim, D, tp_q_head_start_ * cfg.head_dim, Qdim, 0, D, use_nvfp4_tc_attn);
        lw.o_proj = load_nvfp4_tensor_sharded(
            lp + ".self_attn.o_proj", D, full_Qdim, 0, D, tp_q_head_start_ * cfg.head_dim, Qdim, use_nvfp4_tc_attn);

        lw.mlp_gate_proj = load_nvfp4_tensor_sharded(
            lp + ".mlp.gate_proj", full_I, D, tp_inter_start_, I, 0, D, use_nvfp4_tc_prefill);
        lw.mlp_up_proj = load_nvfp4_tensor_sharded(
            lp + ".mlp.up_proj", full_I, D, tp_inter_start_, I, 0, D, use_nvfp4_tc_prefill);
        lw.mlp_down_proj = load_nvfp4_tensor_sharded(
            lp + ".mlp.down_proj", D, full_I, 0, D, tp_inter_start_, I, use_nvfp4_tc_prefill);
    }

    if ((int)slots.size() < max_slots) {
        slots.resize(max_slots);
    }
    for (int s = 0; s < max_slots; ++s) {
        if ((int)slots[s].k_caches.size() < cfg.num_hidden_layers) {
            slots[s].k_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].v_caches.resize(cfg.num_hidden_layers, nullptr);
        }
        for (int l = load_start; l <= load_end; ++l) {
            if (slots[s].k_caches[l] && slots[s].v_caches[l]) continue;
            const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
            slots[s].k_caches[l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
            slots[s].v_caches[l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[s].k_caches[l], 0, bytes, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[s].v_caches[l], 0, bytes, stream));
            kv_bytes_total_ += bytes * 2u;
        }
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    size_t fb = 0, tb = 0;
    (void)cudaMemGetInfo(&fb, &tb);
    out_used = (tb > fb) ? (uint64_t)(tb - fb) : 0ull;
    out_total = (uint64_t)tb;
    return true;
}

void MuseGlimmerModel::reset_cache_kv_only(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    const int KVdim = (tp_kv_heads_ > 0 ? tp_kv_heads_ : cfg.num_key_value_heads) * cfg.head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!slots[slot_id].k_caches[l] || !slots[slot_id].v_caches[l]) continue;
        const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_caches[l], 0, bytes, stream));
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_caches[l], 0, bytes, stream));
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::pp_record_slot_tokens(int slot_id, int start_pos, const int32_t* toks, int n) {
    if (!toks || n <= 0 || slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return;
    const bool track = pp_cfg.local_fallback || (tp_rank > 0) || (pp_comm && pp_comm->max_world_size() > 2u);
    if (!track) return;
    auto& hist = pp_slot_history[slot_id];
    if (start_pos == 0) hist.clear();
    if ((int)hist.size() > start_pos) hist.resize((size_t)start_pos);
    const int avail = std::max(0, max_seq_len - (int)hist.size());
    const int take = std::min(n, avail);
    if (take > 0) hist.insert(hist.end(), toks, toks + take);
}

void MuseGlimmerModel::pp_apply_rebalanced_range(int new_ls, int new_le, bool promoted_to_tail) {
    if (promoted_to_tail) pp_cfg.role = PpRole::Tail;
    pp_cfg.layer_start = new_ls;
    pp_cfg.layer_end = new_le;
    uint64_t mu = 0, mt = 0;
    if (!load_pp_layer_range(new_ls, new_le, promoted_to_tail || pp_cfg.role == PpRole::Tail, mu, mt)) {
        throw std::runtime_error("PP dynamic layer reload failed");
    }
    if (mt > 0u && pp_comm) pp_comm->set_local_gpu_mem(mu, mt);
    for (int s = 0; s < max_slots; ++s) {
        reset_cache_kv_only(s);
        if (s < (int)pp_slot_history.size() && !pp_slot_history[s].empty()) {
            pp_slot_needs_replay[s] = true;
        }
    }
}

void MuseGlimmerModel::pp_enter_local_fallback_after_replay_failure(int active_slot_id) {
    int new_ls = 0, new_le = cfg.num_hidden_layers - 1;
    if (tp_rank == 0) {
        if (pp_comm) {
            (void)pp_comm->try_local_fallback_after_replay_failure(cfg.num_hidden_layers, new_ls, new_le);
        }
        fprintf(stderr, "[warpgrid-pp] downstream peer failed during post-rebalance replay; switching head to local fallback\n");
    } else {
        tp_failed_over_ = true;
    }
    pp_layer_start = new_ls;
    pp_layer_end = new_le;
    pp_cfg.layer_start = new_ls;
    pp_cfg.layer_end = new_le;
    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
        if (s != active_slot_id && !pp_slot_history[s].empty()) {
            pp_slot_needs_replay[s] = true;
        }
    }
}

void MuseGlimmerModel::pp_replay_slot_if_needed(int slot_id, int target_pos) {
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    if (!is_pp_head || slot_id < 0 || slot_id >= (int)pp_slot_needs_replay.size() || !pp_slot_needs_replay[slot_id]) {
        return;
    }
    pp_slot_needs_replay[slot_id] = false;
    if (target_pos <= 0 || pp_slot_history[slot_id].empty()) return;
    if ((int)pp_slot_history[slot_id].size() > target_pos) {
        pp_slot_history[slot_id].resize((size_t)target_pos);
    }
    const bool is_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_failed_over) {
        pp_local_failover_replay(nullptr, 0, target_pos, slot_id, false, true);
        return;
    }
    reset_cache_kv_only(slot_id);
    if (tp_rank == 0 && pp_comm) (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    const auto& saved = pp_slot_history[slot_id];
    int rpos = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            PpTokenReturnMsg tr{};
            if (!pp_comm || !pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, pp_act_buf.data()) ||
                !pp_comm->recv_token_return(tr)) {
                status = (pp_comm && pp_comm->local_fallback_enabled()) ? 1u : 2u;
            }
            if (tp_size > 1) tp_comm.ctrl.broadcast_bytes(&status, sizeof(status));
        } else {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&status, sizeof(status));
        }
        if (status == 1u) {
            pp_enter_local_fallback_after_replay_failure(slot_id);
            pp_local_failover_replay(nullptr, 0, target_pos, slot_id, false, true);
            return;
        }
        if (status != 0u) {
            throw std::runtime_error("PP slot KV replay failed after rebalance");
        }
        rpos += rn;
    }
}

int32_t MuseGlimmerModel::pp_replay_slot_pipeline_greedy(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return 0;
    pp_slot_needs_replay[slot_id] = false;
    const auto& saved = pp_slot_history[slot_id];
    auto replay_local_greedy = [&]() -> int32_t {
        pp_local_failover_replay(nullptr, 0, (int)saved.size(), slot_id, false, true);
        if (saved.empty()) return 0;
        int32_t ltok = 0;
        launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
        MG_CHECK_CUDA(cudaMemcpyAsync(&ltok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        return ltok;
    };
    const bool already_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (already_failed_over) {
        return replay_local_greedy();
    }
    reset_cache_kv_only(slot_id);
    if (tp_rank == 0 && pp_comm) (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    int32_t tok = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            PpTokenReturnMsg tr{};
            if (!pp_comm || !pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, pp_act_buf.data()) ||
                !pp_comm->recv_token_return(tr)) {
                status = (pp_comm && pp_comm->local_fallback_enabled()) ? 1u : 2u;
            } else {
                tok = tr.token_id;
            }
            if (tp_size > 1) {
                tp_comm.ctrl.broadcast_bytes(&status, sizeof(status));
                if (status == 0u) tp_comm.ctrl.broadcast_bytes(&tok, sizeof(tok));
            }
        } else {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&status, sizeof(status));
            if (status == 0u) tp_comm.ctrl.recv_bytes(&tok, sizeof(tok));
        }
        if (status == 1u) {
            pp_enter_local_fallback_after_replay_failure(slot_id);
            return replay_local_greedy();
        }
        if (status != 0u) {
            throw std::runtime_error("PP slot greedy replay failed after rebalance");
        }
        rpos += rn;
    }
    return tok;
}

void MuseGlimmerModel::pp_replay_slot_pipeline_logits(int slot_id, std::vector<float>& h_logits) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return;
    pp_slot_needs_replay[slot_id] = false;
    const auto& saved = pp_slot_history[slot_id];
    auto replay_local_logits = [&]() {
        pp_local_failover_replay(nullptr, 0, (int)saved.size(), slot_id, false, true);
        if (tp_rank == 0) {
            h_logits.resize(cfg.vocab_size);
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    };
    const bool already_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (already_failed_over) {
        replay_local_logits();
        return;
    }
    reset_cache_kv_only(slot_id);
    if (tp_rank == 0 && pp_comm) (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        const bool is_last = (rpos + rn >= (int)saved.size());
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
            bool ok = pp_comm && pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, pp_act_buf.data());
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
                status = (pp_comm && pp_comm->local_fallback_enabled()) ? 1u : 2u;
            }
            if (tp_size > 1) tp_comm.ctrl.broadcast_bytes(&status, sizeof(status));
        } else {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&status, sizeof(status));
        }
        if (status == 1u) {
            pp_enter_local_fallback_after_replay_failure(slot_id);
            replay_local_logits();
            return;
        }
        if (status != 0u) {
            throw std::runtime_error("PP slot logits replay failed after rebalance");
        }
        rpos += rn;
    }
}

int32_t MuseGlimmerModel::pp_replay_slot_pipeline_sampled(int slot_id, const PpSamplingParams& sp) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return 0;
    pp_slot_needs_replay[slot_id] = false;
    const auto& saved = pp_slot_history[slot_id];
    auto replay_local_sampled = [&]() -> int32_t {
        pp_local_failover_replay(nullptr, 0, (int)saved.size(), slot_id, false, true);
        if (saved.empty()) return 0;
        if (tp_rank == 0) {
            std::vector<float> h_logits((size_t)cfg.vocab_size);
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            return pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
        }
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        return 0;
    };
    const bool already_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (already_failed_over) {
        return replay_local_sampled();
    }
    reset_cache_kv_only(slot_id);
    if (tp_rank == 0 && pp_comm) (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    int32_t tok = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        const bool is_last = (rpos + rn >= (int)saved.size());
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
            PpTokenReturnMsg tr{};
            if (!pp_comm ||
                !pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, pp_act_buf.data(), is_last ? &sp : nullptr) ||
                !pp_comm->recv_token_return(tr)) {
                status = (pp_comm && pp_comm->local_fallback_enabled()) ? 1u : 2u;
            } else {
                tok = tr.token_id;
            }
            if (tp_size > 1) {
                tp_comm.ctrl.broadcast_bytes(&status, sizeof(status));
                if (status == 0u) tp_comm.ctrl.broadcast_bytes(&tok, sizeof(tok));
            }
        } else {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&status, sizeof(status));
            if (status == 0u) tp_comm.ctrl.recv_bytes(&tok, sizeof(tok));
        }
        if (status == 1u) {
            pp_enter_local_fallback_after_replay_failure(slot_id);
            return replay_local_sampled();
        }
        if (status != 0u) {
            throw std::runtime_error("PP slot sampled replay failed after rebalance");
        }
        rpos += rn;
    }
    return tok;
}

void MuseGlimmerModel::reset_cache_local(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    const int KVdim = (tp_kv_heads_ > 0 ? tp_kv_heads_ : cfg.num_key_value_heads) * cfg.head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!slots[slot_id].k_caches[l] || !slots[slot_id].v_caches[l]) continue;
        const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_caches[l], 0, bytes, stream));
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_caches[l], 0, bytes, stream));
    }
    slot_ngram_hist[slot_id].clear();
    slot_ngram_gate[slot_id] = NgramGateState{};
    slot_ngram_pre_verify_len[slot_id] = 0;
    if (slot_id < (int)pp_slot_history.size()) pp_slot_history[slot_id].clear();
    if (slot_id < (int)pp_slot_needs_replay.size()) pp_slot_needs_replay[slot_id] = false;
    df2.reset_slot(slot_id);
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ResetCache;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
    }
    reset_cache_local(slot_id);
    if (pp_cfg.enabled() && pp_cfg.role == PpRole::Head) {
        uint8_t fo = 0u;
        if (tp_rank == 0) {
            if (pp_comm && !pp_comm->is_failed_over()) {
                if (!pp_comm->send_reset_slot(slot_id, ++pp_req_seq) && pp_cfg.local_fallback) {
                    pp_comm->mark_failed_over();
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                    }
                }
            }
            fo = (pp_comm && pp_comm->is_failed_over()) ? 1u : 0u;
            if (tp_size > 1) tp_comm.ctrl.broadcast_bytes(&fo, sizeof(fo));
        } else if (tp_size > 1) {
            tp_comm.ctrl.recv_bytes(&fo, sizeof(fo));
            if (fo != 0u && !tp_failed_over_) {
                tp_failed_over_ = true;
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
            }
        }
    }
}

void MuseGlimmerModel::linear_proj_nvfp4_lt(
    int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C, bool reuse_quant_x) {
    const int M_pad = ((M + 15) / 16) * 16;
    const int M_s_pad = ((M_pad + 127) / 128) * 128;
    if (!reuse_quant_x) {
        launch_mg_quant_bf16_to_nvfp4_swiz(A, d_act_fp4, d_act_sc_swiz, M, M_pad, M_s_pad, W.K, stream);
    }
    MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        fp4_lt_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W.sc_swiz, sizeof(W.sc_swiz)));
    MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        fp4_lt_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_act_sc_swiz, sizeof(d_act_sc_swiz)));

    const uint64_t key = ((uint64_t)M_pad << 32) | ((uint64_t)W.N << 16) | (uint64_t)W.K;
    auto it = fp4_lt_plans.find(key);
    if (it == fp4_lt_plans.end()) {
        Fp4LtPlan plan;
        MG_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutA, CUDA_R_4F_E2M1, W.K, W.N, W.K));
        MG_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutB, CUDA_R_4F_E2M1, W.K, M_pad, W.K));
        MG_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutD, CUDA_R_16BF, W.N, M_pad, W.N));
        cublasLtMatmulPreference_t pref = nullptr;
        MG_CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws_bytes = kLtWorkspaceBytes;
        MG_CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        MG_CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(
            cublas_lt, fp4_lt_desc, plan.layoutA, plan.layoutB, plan.layoutD, plan.layoutD,
            pref, 1, &heur, &returned));
        (void)cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            (void)cublasLtMatrixLayoutDestroy(plan.layoutA);
            (void)cublasLtMatrixLayoutDestroy(plan.layoutB);
            (void)cublasLtMatrixLayoutDestroy(plan.layoutD);
            throw std::runtime_error("cuBLASLt MuseGlimmer NVFP4: no heuristic found");
        }
        plan.algo = heur.algo;
        it = fp4_lt_plans.emplace(key, plan).first;
    }

    const Fp4LtPlan& plan = it->second;
    const float alpha = W.global_scale;
    const float beta = 0.0f;
    MG_CHECK_CUBLAS(cublasLtMatmul(
        cublas_lt, fp4_lt_desc, &alpha,
        W.fp4, plan.layoutA, d_act_fp4, plan.layoutB,
        &beta, C, plan.layoutD, C, plan.layoutD,
        &plan.algo, d_lt_workspace, kLtWorkspaceBytes, stream));
}

void MuseGlimmerModel::linear_proj(
    int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C) {
    if (M <= 1 || (M <= 16 && (W.K & 127) != 0)) {
        launch_mg_nvfp4_gemv(A, W.fp4, W.sc, W.global_scale, C, M, W.N, W.K, stream);
        return;
    }
    if (M <= 16) {
        launch_mg_nvfp4_bf16_tc_gemm(A, W.fp4, W.sc, W.global_scale, C, M, W.N, W.K, stream);
        return;
    }
    launch_mg_dequant_nvfp4_to_bf16(W.fp4, W.sc, 1.0f, d_dequant_scratch, W.N, W.K, stream);
    const float alpha = W.global_scale;
    const float beta = 0.0f;
    MG_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        W.N, M, W.K,
        &alpha,
        d_dequant_scratch, CUDA_R_16BF, W.K,
        A, CUDA_R_16BF, W.K,
        &beta,
        C, CUDA_R_16BF, W.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void MuseGlimmerModel::forward_tokens_gpu(
    int T, int start_pos, int slot_id, bool graph_t1, bool all_logits,
    int layer_begin, int layer_end, bool run_embed, bool run_lm_head, int aux_tok_offset) {
    const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1) : layer_end;
    const int D = cfg.hidden_size;
    const int I = (tp_inter_local_ > 0) ? tp_inter_local_ : cfg.intermediate_size;
    const int Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int HD = cfg.head_dim;
    const int Qdim = Hq * HD;
    const int KVdim = Hkv * HD;
    const int32_t* pos_ptr = graph_t1 ? d_pos : nullptr;
    const bool do_prof = profile_stages && !graph_t1;

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (do_prof) {
        MG_CHECK_CUDA(cudaEventCreate(&ev0));
        MG_CHECK_CUDA(cudaEventCreate(&ev1));
    }
    auto timed = [&](double& acc_ms, auto&& fn) {
        if (!do_prof) {
            fn();
            return;
        }
        MG_CHECK_CUDA(cudaEventRecord(ev0, stream));
        fn();
        MG_CHECK_CUDA(cudaEventRecord(ev1, stream));
        MG_CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        MG_CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        acc_ms += (double)ms;
    };

    if (run_embed) {
        timed(prof.embed_ms, [&]() {
            launch_mg_embed_norm_nvfp4(
                d_tokens, embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
                d_hidden, T, D, cfg.vocab_size, cfg.rms_norm_eps, stream);
        });
    }

    timed(prof.norm_ms, [&]() {
        launch_mg_rmsnorm(d_hidden, layers[layer_begin].input_layernorm, d_norm, T, D, cfg.rms_norm_eps, true, stream);
    });

    for (int l = layer_begin; l <= eff_end; ++l) {
        const auto& lw = layers[l];

        timed(prof.qkvg_ms, [&]() {
            if (T <= 16) {
                launch_mg_nvfp4_gemv_qkvg(
                    d_norm,
                    lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale, Qdim, d_q,
                    lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, KVdim, d_k,
                    lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, KVdim, d_v,
                    lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale, Qdim, d_gate,
                    T, D, stream);
            } else if (T >= 256 && !all_logits && use_nvfp4_tc_attn && lw.q_proj.sc_swiz &&
                       lw.k_proj.sc_swiz && lw.v_proj.sc_swiz && lw.gate_proj.sc_swiz) {
                linear_proj_nvfp4_lt(T, d_norm, lw.q_proj, d_q, false);
                linear_proj_nvfp4_lt(T, d_norm, lw.k_proj, d_k, true);
                linear_proj_nvfp4_lt(T, d_norm, lw.v_proj, d_v, true);
                linear_proj_nvfp4_lt(T, d_norm, lw.gate_proj, d_gate, true);
            } else {
                linear_proj(T, d_norm, lw.q_proj, d_q);
                linear_proj(T, d_norm, lw.k_proj, d_k);
                linear_proj(T, d_norm, lw.v_proj, d_v);
                linear_proj(T, d_norm, lw.gate_proj, d_gate);
            }
        });

        timed(prof.attn_ms, [&]() {
            launch_mg_qk_norm_rope_kv_write(
                d_q, d_k, d_v, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta,
                cfg.rms_norm_eps, cfg.qk_scale_factor, stream);

            launch_mg_attn_gated(
                d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                d_attn_out, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                lw.is_sliding ? cfg.sliding_window : 0, stream);
        });

        timed(prof.oproj_ms, [&]() {
            if (T >= 256 && !all_logits && use_nvfp4_tc_attn && lw.o_proj.sc_swiz) {
                linear_proj_nvfp4_lt(T, d_attn_out, lw.o_proj, d_sub_out, false);
            } else {
                linear_proj(T, d_attn_out, lw.o_proj, d_sub_out);
            }
            if (tp_size > 1) {
                tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(d_sub_out), (size_t)T * (size_t)D, stream);
            }
        });

        timed(prof.norm_ms, [&]() {
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_attention_layernorm, d_hidden,
                lw.pre_feedforward_layernorm, d_norm,
                T, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);
        });

        const bool use_mlp_nvfp4 = (T >= 256 && !all_logits && use_nvfp4_tc_prefill &&
                                    lw.mlp_gate_proj.sc_swiz && lw.mlp_up_proj.sc_swiz && lw.mlp_down_proj.sc_swiz);
        timed(prof.mlp_gu_ms, [&]() {
            if (T <= 16 && !use_mlp_nvfp4) {
                launch_mg_nvfp4_gate_up_swiglu(
                    d_norm,
                    lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
                    lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
                    d_mlp_act, T, I, D, stream);
            } else if (use_mlp_nvfp4) {
                linear_proj_nvfp4_lt(T, d_norm, lw.mlp_gate_proj, d_mlp_gate, false);
                linear_proj_nvfp4_lt(T, d_norm, lw.mlp_up_proj, d_mlp_up, true);
                const int M_pad = ((T + 15) / 16) * 16;
                const int M_s_pad = ((M_pad + 127) / 128) * 128;
                launch_mg_swiglu_quant_nvfp4_swiz(d_mlp_gate, d_mlp_up, d_act_fp4, d_act_sc_swiz, T, M_pad, M_s_pad, I, stream);
            } else {
                linear_proj(T, d_norm, lw.mlp_gate_proj, d_mlp_gate);
                linear_proj(T, d_norm, lw.mlp_up_proj, d_mlp_up);
                launch_mg_swiglu(d_mlp_gate, d_mlp_up, d_mlp_act, T * I, stream);
            }
        });

        timed(prof.mlp_dn_ms, [&]() {
            if (use_mlp_nvfp4) {
                linear_proj_nvfp4_lt(T, nullptr, lw.mlp_down_proj, d_sub_out, true);
            } else {
                linear_proj(T, d_mlp_act, lw.mlp_down_proj, d_sub_out);
            }
            if (tp_size > 1) {
                tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(d_sub_out), (size_t)T * (size_t)D, stream);
            }
        });

        timed(prof.norm_ms, [&]() {
            if (l < eff_end) {
                launch_mg_post_norm_res_pre_norm(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                    layers[l + 1].input_layernorm, d_norm,
                    T, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);
            } else if (!run_lm_head) {
                launch_mg_centered_rmsnorm_residual_add(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden, T, D, cfg.post_norm_eps, stream);
            } else if (all_logits) {
                launch_mg_post_norm_res_pre_norm(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                    final_norm, d_norm,
                    T, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream);
            } else if (T == 1) {
                launch_mg_post_norm_res_pre_norm(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                    final_norm, d_norm,
                    1, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream);
            } else {
                launch_mg_centered_rmsnorm_residual_add(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden, T, D, cfg.post_norm_eps, stream);
                const __nv_bfloat16* last_h = d_hidden + (size_t)(T - 1) * (size_t)D;
                launch_mg_rmsnorm(last_h, final_norm, d_norm, 1, D, cfg.rms_norm_eps, false, stream);
            }
        });

        if (df2.loaded && d_aux_taps) {
            const size_t aux_off = (size_t)std::max(0, aux_tok_offset);
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (muse_glimmer_dflash2_tap_layer_idx(df2.target_layer_ids[ti]) == l) {
                    __nv_bfloat16* dst = d_aux_taps + (ti * (size_t)aux_stride + aux_off) * (size_t)D;
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        dst, d_hidden, sizeof(__nv_bfloat16) * (size_t)T * (size_t)D,
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    if (run_lm_head) {
        timed(prof.lm_head_ms, [&]() {
            const int M_logits = all_logits ? T : 1;
            launch_mg_nvfp4_lm_head_softcap(
                d_norm, lm_head.fp4, lm_head.sc, lm_head.global_scale,
                cfg.output_multiplier, logit_softcap_,
                d_logits_f32, M_logits, cfg.vocab_size, D, stream);
        });
    }

    if (do_prof) {
        prof.steps++;
        MG_CHECK_CUDA(cudaEventDestroy(ev0));
        MG_CHECK_CUDA(cudaEventDestroy(ev1));
    }
}

void MuseGlimmerModel::pp_local_failover_replay(
    const int32_t* h_tokens, int T, int start_pos, int slot_id, bool all_logits, bool force_full_replay) {
    if (!force_full_replay && start_pos == 0 && pp_layer_end + 1 < cfg.num_hidden_layers) {
        forward_tokens_gpu(T, 0, slot_id, false, all_logits, pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
        return;
    }
    const int KVdim = (tp_kv_heads_ > 0 ? tp_kv_heads_ : cfg.num_key_value_heads) * cfg.head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!slots[slot_id].k_caches[l] || !slots[slot_id].v_caches[l]) continue;
        const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_caches[l], 0, bytes, stream));
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_caches[l], 0, bytes, stream));
    }
    const auto& hist = pp_slot_history[slot_id];
    int pos = 0;
    while (pos < (int)hist.size()) {
        const int n = std::min(max_batch_tokens, (int)hist.size() - pos);
        const bool is_last = (pos + n >= (int)hist.size());
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, hist.data() + pos, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(n, pos, slot_id, false, is_last && all_logits);
        pos += n;
    }
    (void)h_tokens;
    (void)T;
}

int32_t MuseGlimmerModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardGreedy;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)T * sizeof(int32_t));
    }
    return forward_and_greedy_impl(h_tokens, T, start_pos, slot_id);
}

int32_t MuseGlimmerModel::forward_and_greedy_impl(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    pp_replay_slot_if_needed(slot_id, start_pos);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
        int pos = start_pos;
        int offset = 0;
        int32_t tok = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
            uint8_t pp_status = 0u;
            int32_t rebal_rng[2] = {0, -1};
            if (tp_rank == 0) {
                const size_t elems = (size_t)n * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                PpTokenReturnMsg tr{};
                if (!pp_comm || !pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, 0u, pp_act_buf.data()) ||
                    !pp_comm->recv_token_return(tr)) {
                    PpDownstreamFailedHeader df{};
                    const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                    const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                    const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                    if (pp_comm && pp_comm->rebalance_surviving_stages(
                            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                            rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                        pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                    } else {
                        pp_status = pp_cfg.local_fallback ? 1u : 2u;
                    }
                } else {
                    tok = tr.token_id;
                }
                if (tp_size > 1) {
                    tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                    if (pp_status == 0u) tp_comm.ctrl.broadcast_bytes(&tok, sizeof(tok));
                    else if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
                }
            } else {
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 0u) tp_comm.ctrl.recv_bytes(&tok, sizeof(tok));
                else if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
            }
            if (pp_status == 3u) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
                tok = pp_replay_slot_pipeline_greedy(slot_id);
                pos += n;
                offset += n;
                const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
                if (now_failed_over) {
                    if (offset < T) {
                        while (offset < T) {
                            const int rn = std::min(max_batch_tokens, T - offset);
                            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                            forward_tokens_gpu(rn, pos, slot_id, false, false);
                            pos += rn;
                            offset += rn;
                        }
                        launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
                        MG_CHECK_CUDA(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    }
                    return tok;
                }
                continue;
            }
            if (pp_status == 1u) {
                if (tp_rank == 0) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    if (pp_comm) pp_comm->mark_failed_over();
                } else {
                    tp_failed_over_ = true;
                }
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
                pp_local_failover_replay(h_tokens + offset, n, pos, slot_id, false);
                pos += n;
                offset += n;
                while (offset < T) {
                    const int rn = std::min(max_batch_tokens, T - offset);
                    MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    forward_tokens_gpu(rn, pos, slot_id, false, false);
                    pos += rn;
                    offset += rn;
                }
                launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
                MG_CHECK_CUDA(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                return tok;
            }
            if (pp_status != 0u) {
                throw std::runtime_error("PP downstream activation handoff failed");
            }
            pos += n;
            offset += n;
        }
        return tok;
    }
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            slot_ngram_hist[slot_id].clear();
            slot_ngram_gate[slot_id] = NgramGateState{};
        }
        slot_ngram_hist[slot_id].insert(slot_ngram_hist[slot_id].end(), h_tokens, h_tokens + T);
    }
    if (T == 1 && use_cuda_graph && !profile_stages && slot_id >= 0 && slot_id < max_slots) {
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!decode_graphs[slot_id]) {
            cudaGraph_t graph = nullptr;
            MG_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            forward_tokens_gpu(1, start_pos, slot_id, true);
            launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
            MG_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            MG_CHECK_CUDA(cudaGraphInstantiate(&decode_graphs[slot_id], graph, nullptr, nullptr, 0));
            MG_CHECK_CUDA(cudaGraphDestroy(graph));
        }
        MG_CHECK_CUDA(cudaGraphLaunch(decode_graphs[slot_id], stream));
        int32_t tok = 0;
        MG_CHECK_CUDA(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        return tok;
    }

    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(n, pos, slot_id, false);
        pos += n;
        offset += n;
    }
    launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
    int32_t tok = 0;
    MG_CHECK_CUDA(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    return tok;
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
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardSampled;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)T * sizeof(int32_t));
    }
    return forward_and_sample_impl(h_tokens, T, start_pos, sp, slot_id);
}

int32_t MuseGlimmerModel::forward_and_sample_impl(
    const int32_t* h_tokens, int T, int start_pos, const PpSamplingParams& sp, int slot_id) {
    if (T <= 0) return 0;
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    pp_replay_slot_if_needed(slot_id, start_pos);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
        int pos = start_pos;
        int offset = 0;
        int32_t tok = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
            uint8_t pp_status = 0u;
            int32_t rebal_rng[2] = {0, -1};
            if (tp_rank == 0) {
                const size_t elems = (size_t)n * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
                PpTokenReturnMsg tr{};
                if (!pp_comm ||
                    !pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, pp_act_buf.data(), is_last ? &sp : nullptr) ||
                    !pp_comm->recv_token_return(tr)) {
                    PpDownstreamFailedHeader df{};
                    const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                    const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                    const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                    if (pp_comm && pp_comm->rebalance_surviving_stages(
                            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                            rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                        pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                    } else {
                        pp_status = pp_cfg.local_fallback ? 1u : 2u;
                    }
                } else {
                    tok = tr.token_id;
                }
                if (tp_size > 1) {
                    tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                    if (pp_status == 0u) tp_comm.ctrl.broadcast_bytes(&tok, sizeof(tok));
                    else if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
                }
            } else {
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 0u) tp_comm.ctrl.recv_bytes(&tok, sizeof(tok));
                else if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
            }
            if (pp_status == 3u) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
                if (is_last) {
                    return pp_replay_slot_pipeline_sampled(slot_id, sp);
                }
                (void)pp_replay_slot_pipeline_greedy(slot_id);
                pos += n;
                offset += n;
                const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
                if (now_failed_over) {
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        forward_tokens_gpu(rn, pos, slot_id, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    if (tp_rank == 0) {
                        std::vector<float> h_logits((size_t)cfg.vocab_size);
                        MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                        return pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    }
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    return 0;
                }
                continue;
            }
            if (pp_status == 1u) {
                if (tp_rank == 0) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    if (pp_comm) pp_comm->mark_failed_over();
                } else {
                    tp_failed_over_ = true;
                }
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
                pp_local_failover_replay(h_tokens + offset, n, pos, slot_id, false);
                pos += n;
                offset += n;
                while (offset < T) {
                    const int rn = std::min(max_batch_tokens, T - offset);
                    MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    forward_tokens_gpu(rn, pos, slot_id, false, false);
                    pos += rn;
                    offset += rn;
                }
                if (tp_rank == 0) {
                    std::vector<float> h_logits((size_t)cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    return pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                return 0;
            }
            if (pp_status != 0u) {
                throw std::runtime_error("PP downstream tail-sample handoff failed");
            }
            pos += n;
            offset += n;
        }
        return tok;
    }
    std::vector<float> logits;
    forward_logits_impl(h_tokens, T, start_pos, logits, slot_id);
    if (tp_rank == 0 && !logits.empty()) {
        return pp_sample_token(logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
    }
    return 0;
}

void MuseGlimmerModel::forward_logits(
    const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) return;
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardLogits;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)T * sizeof(int32_t));
    }
    forward_logits_impl(h_tokens, T, start_pos, h_logits, slot_id);
}

void MuseGlimmerModel::forward_logits_impl(
    const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) return;
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    pp_replay_slot_if_needed(slot_id, start_pos);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
        int pos = start_pos;
        int offset = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
            uint8_t pp_status = 0u;
            int32_t rebal_rng[2] = {0, -1};
            if (tp_rank == 0) {
                const size_t elems = (size_t)n * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
                bool ok = pp_comm && pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, pp_act_buf.data());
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
                    const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                    const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                    const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                    if (pp_comm && pp_comm->rebalance_surviving_stages(
                            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                            rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                        pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                    } else {
                        pp_status = pp_cfg.local_fallback ? 1u : 2u;
                    }
                }
                if (tp_size > 1) {
                    tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                    if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
                }
            } else {
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
            }
            if (pp_status == 3u) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
                if (is_last) {
                    pp_replay_slot_pipeline_logits(slot_id, h_logits);
                    return;
                }
                (void)pp_replay_slot_pipeline_greedy(slot_id);
                pos += n;
                offset += n;
                const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
                if (now_failed_over) {
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        forward_tokens_gpu(rn, pos, slot_id, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    if (tp_rank == 0) {
                        h_logits.resize(cfg.vocab_size);
                        MG_CHECK_CUDA(cudaMemcpyAsync(
                            h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    }
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    return;
                }
                continue;
            }
            if (pp_status == 1u) {
                if (tp_rank == 0) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    if (pp_comm) pp_comm->mark_failed_over();
                } else {
                    tp_failed_over_ = true;
                }
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
                pp_local_failover_replay(h_tokens + offset, n, pos, slot_id, false);
                pos += n;
                offset += n;
                while (offset < T) {
                    const int rn = std::min(max_batch_tokens, T - offset);
                    MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    forward_tokens_gpu(rn, pos, slot_id, false, false);
                    pos += rn;
                    offset += rn;
                }
                if (tp_rank == 0) {
                    h_logits.resize(cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                return;
            }
            if (pp_status != 0u) {
                throw std::runtime_error("PP downstream logits handoff failed");
            }
            pos += n;
            offset += n;
        }
        return;
    }
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            slot_ngram_hist[slot_id].clear();
            slot_ngram_gate[slot_id] = NgramGateState{};
        }
        slot_ngram_hist[slot_id].insert(slot_ngram_hist[slot_id].end(), h_tokens, h_tokens + T);
    }
    if (T == 1 && use_cuda_graph && !profile_stages && slot_id >= 0 && slot_id < max_slots) {
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!decode_graphs[slot_id]) {
            cudaGraph_t graph = nullptr;
            MG_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            forward_tokens_gpu(1, start_pos, slot_id, true);
            launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
            MG_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            MG_CHECK_CUDA(cudaGraphInstantiate(&decode_graphs[slot_id], graph, nullptr, nullptr, 0));
            MG_CHECK_CUDA(cudaGraphDestroy(graph));
        }
        MG_CHECK_CUDA(cudaGraphLaunch(decode_graphs[slot_id], stream));
        h_logits.resize(cfg.vocab_size);
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        return;
    }

    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(n, pos, slot_id, false);
        pos += n;
        offset += n;
    }
    h_logits.resize(cfg.vocab_size);
    MG_CHECK_CUDA(cudaMemcpyAsync(
        h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::forward_batch_decode_kernels_gpu(
    int B, int layer_begin, int layer_end, bool run_embed, bool run_lm_head) {
    const int D = cfg.hidden_size;
    const int I = (tp_inter_local_ > 0) ? tp_inter_local_ : cfg.intermediate_size;
    const int Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int HD = cfg.head_dim;
    const int Qdim = Hq * HD;
    const int KVdim = Hkv * HD;
    const int eff_begin = std::max(0, layer_begin);
    const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1)
                                        : std::min(layer_end, cfg.num_hidden_layers - 1);

    if (run_embed) {
        launch_mg_embed_norm_nvfp4(
            d_tokens, embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
            d_hidden, B, D, cfg.vocab_size, cfg.rms_norm_eps, stream);
    }

    if (eff_begin <= eff_end) {
        launch_mg_rmsnorm(d_hidden, layers[eff_begin].input_layernorm, d_norm, B, D, cfg.rms_norm_eps, true, stream);
    }

    for (int l = eff_begin; l <= eff_end; ++l) {
        const auto& lw = layers[l];
        __nv_bfloat16** k_ptrs_l = d_batch_k_ptrs + (size_t)l * (size_t)B;
        __nv_bfloat16** v_ptrs_l = d_batch_v_ptrs + (size_t)l * (size_t)B;

        launch_mg_nvfp4_gemv_qkvg(
            d_norm,
            lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale, Qdim, d_q,
            lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, KVdim, d_k,
            lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, KVdim, d_v,
            lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale, Qdim, d_gate,
            B, D, stream);

        launch_mg_qk_norm_rope_kv_write_batch(
            d_q, d_k, d_v, k_ptrs_l, v_ptrs_l, d_batch_positions,
            B, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);

        launch_mg_attn_gated_batch(
            d_q, d_gate, k_ptrs_l, v_ptrs_l, d_attn_out, d_batch_positions,
            B, Hq, Hkv, HD, lw.kv_cap, lw.is_sliding ? cfg.sliding_window : 0, stream);

        linear_proj(B, d_attn_out, lw.o_proj, d_sub_out);
        if (tp_size > 1) {
            tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(d_sub_out), (size_t)B * (size_t)D, stream);
        }
        launch_mg_post_norm_res_pre_norm(
            d_sub_out, lw.post_attention_layernorm, d_hidden,
            lw.pre_feedforward_layernorm, d_norm,
            B, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);

        launch_mg_nvfp4_gate_up_swiglu(
            d_norm,
            lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
            lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
            d_mlp_act, B, I, D, stream);
        linear_proj(B, d_mlp_act, lw.mlp_down_proj, d_sub_out);
        if (tp_size > 1) {
            tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(d_sub_out), (size_t)B * (size_t)D, stream);
        }
        if (l < eff_end) {
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                layers[l + 1].input_layernorm, d_norm,
                B, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);
        } else if (!run_lm_head) {
            launch_mg_centered_rmsnorm_residual_add(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden, B, D, cfg.post_norm_eps, stream);
        } else {
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                final_norm, d_norm,
                B, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream);
        }
        if (df2.loaded && d_aux_taps) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (muse_glimmer_dflash2_tap_layer_idx(df2.target_layer_ids[ti]) == l) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)aux_stride * (size_t)D;
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        dst, d_hidden, sizeof(__nv_bfloat16) * (size_t)B * (size_t)D,
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    if (run_lm_head) {
        launch_mg_nvfp4_lm_head_softcap(
            d_norm, lm_head.fp4, lm_head.sc, lm_head.global_scale,
            cfg.output_multiplier, logit_softcap_,
            d_logits_f32, B, cfg.vocab_size, D, stream);
    }
}

void MuseGlimmerModel::forward_batch_decode_gpu(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, bool do_argmax, int layer_begin, int layer_end, bool run_embed, bool run_lm_head) {
    const int eff_begin = std::max(0, layer_begin);
    const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1)
                                        : std::min(layer_end, cfg.num_hidden_layers - 1);
    const bool full_local = run_embed && run_lm_head &&
                            eff_begin == 0 && eff_end == cfg.num_hidden_layers - 1;
    if (run_embed && spec_ngram && h_tokens) {
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            if (sid >= 0 && sid < max_slots) {
                if (h_positions[b] == 0) {
                    slot_ngram_hist[sid].clear();
                    slot_ngram_gate[sid] = NgramGateState{};
                }
                slot_ngram_hist[sid].push_back(h_tokens[b]);
            }
        }
    }
    if (run_embed && h_tokens) {
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    MG_CHECK_CUDA(cudaMemcpyAsync(d_batch_positions, h_positions, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    if (eff_begin <= eff_end) {
        for (int l = eff_begin; l <= eff_end; ++l) {
            for (int b = 0; b < B; ++b) {
                h_batch_k_ptrs[(size_t)l * (size_t)B + (size_t)b] = slots[h_slots[b]].k_caches[l];
                h_batch_v_ptrs[(size_t)l * (size_t)B + (size_t)b] = slots[h_slots[b]].v_caches[l];
            }
        }
        const size_t ptr_off = (size_t)eff_begin * (size_t)B;
        const size_t ptr_bytes = (size_t)(eff_end - eff_begin + 1) * (size_t)B * sizeof(__nv_bfloat16*);
        MG_CHECK_CUDA(cudaMemcpyAsync(d_batch_k_ptrs + ptr_off, h_batch_k_ptrs.data() + ptr_off, ptr_bytes, cudaMemcpyHostToDevice, stream));
        MG_CHECK_CUDA(cudaMemcpyAsync(d_batch_v_ptrs + ptr_off, h_batch_v_ptrs.data() + ptr_off, ptr_bytes, cudaMemcpyHostToDevice, stream));
    }

    if (full_local && use_cuda_graph && B >= 2 && B <= max_slots && !profile_stages) {
        if (!batch_decode_graphs[B]) {
            cudaGraph_t graph = nullptr;
            MG_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            forward_batch_decode_kernels_gpu(B);
            launch_mg_argmax_f32(d_logits_f32, B, cfg.vocab_size, d_out_ids, stream);
            MG_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            MG_CHECK_CUDA(cudaGraphInstantiate(&batch_decode_graphs[B], graph, nullptr, nullptr, 0));
            MG_CHECK_CUDA(cudaGraphDestroy(graph));
        }
        MG_CHECK_CUDA(cudaGraphLaunch(batch_decode_graphs[B], stream));
        return;
    }

    forward_batch_decode_kernels_gpu(B, eff_begin, eff_end, run_embed, run_lm_head);
    if (run_lm_head && do_argmax) {
        launch_mg_argmax_f32(d_logits_f32, B, cfg.vocab_size, d_out_ids, stream);
    }
}

void MuseGlimmerModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, h_positions[0], h_slots[0]);
        return;
    }
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over && (B > max_slots || B > kPpMaxBatchSize)) {
        for (int b = 0; b < B; ++b) {
            h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
        }
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardBatchDecodeGreedy;
        cmd.T = B;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)B * sizeof(int32_t));
        tp_comm.ctrl.broadcast_bytes(h_slots, (size_t)B * sizeof(int32_t));
        tp_comm.ctrl.broadcast_bytes(h_positions, (size_t)B * sizeof(int32_t));
    }
    forward_batch_decode_greedy_impl(h_tokens, h_slots, h_positions, B, h_out_tokens);
}

void MuseGlimmerModel::forward_batch_decode_greedy_impl(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    if (is_pp_head) {
        const bool was_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        if (!was_failed_over && now_failed_over) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
        for (int b = 0; b < B; ++b) {
            pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
        }
        forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t pp_status = 0u;
        int32_t rebal_rng[2] = {0, -1};
        if (tp_rank == 0) {
            const size_t elems = (size_t)B * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            PpBatchTokenReturnHeader th{};
            std::vector<int32_t> toks;
            bool ok = pp_comm &&
                      pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, 0u, pp_act_buf.data()) &&
                      pp_comm->recv_batch_token_return(th, toks) &&
                      th.batch_size == B && (int)toks.size() == B;
            if (ok && h_out_tokens) {
                std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
            } else if (!ok) {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (pp_comm && pp_comm->rebalance_surviving_stages(
                        cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                        rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                    pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                } else {
                    pp_status = pp_cfg.local_fallback ? 1u : 2u;
                }
            }
            if (tp_size > 1) {
                tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
            }
        } else {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
            if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
        }
        if (pp_status == 0u) return;
        if (pp_status == 3u) {
            pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
            for (int b = 0; b < B; ++b) {
                const int32_t t = pp_replay_slot_pipeline_greedy(h_slots[b]);
                if (h_out_tokens) h_out_tokens[b] = t;
            }
            return;
        }
        if (pp_status == 1u) {
            if (tp_rank == 0) {
                fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
                if (pp_comm) pp_comm->mark_failed_over();
            } else {
                tp_failed_over_ = true;
            }
            std::vector<bool> in_batch(pp_slot_history.size(), false);
            bool all_pos_zero = (pp_layer_end + 1 < cfg.num_hidden_layers);
            for (int b = 0; b < B; ++b) {
                if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[h_slots[b]] = true;
                if (h_positions[b] != 0) all_pos_zero = false;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                pp_slot_needs_replay[s] = (!in_batch[s] && !pp_slot_history[s].empty());
            }
            if (all_pos_zero) {
                forward_batch_decode_gpu(nullptr, h_slots, h_positions, B, true,
                                         pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                if (h_out_tokens) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_out_tokens, d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_local_failover_replay(h_tokens + b, 1, h_positions[b], h_slots[b], false, true);
                launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
                if (h_out_tokens) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_out_tokens + b, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                }
            }
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            return;
        }
        throw std::runtime_error("PP downstream batched activation handoff failed");
    }
    forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, true);
    if (h_out_tokens) {
        MG_CHECK_CUDA(cudaMemcpyAsync(h_out_tokens, d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    if (B == 1) {
        forward_logits(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over && (B > max_slots || B > kPpMaxBatchSize)) {
        h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
        std::vector<float> row;
        for (int b = 0; b < B; ++b) {
            forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
            std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                        row.data(), (size_t)cfg.vocab_size * sizeof(float));
        }
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardBatchDecodeLogits;
        cmd.T = B;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)B * sizeof(int32_t));
        tp_comm.ctrl.broadcast_bytes(h_slots, (size_t)B * sizeof(int32_t));
        tp_comm.ctrl.broadcast_bytes(h_positions, (size_t)B * sizeof(int32_t));
    }
    forward_batch_decode_logits_impl(h_tokens, h_slots, h_positions, B, h_logits_flat);
}

void MuseGlimmerModel::forward_batch_decode_logits_impl(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    if (is_pp_head) {
        const bool was_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        if (!was_failed_over && now_failed_over) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
        for (int b = 0; b < B; ++b) {
            pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
        }
        forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t pp_status = 0u;
        int32_t rebal_rng[2] = {0, -1};
        if (tp_rank == 0) {
            const size_t elems = (size_t)B * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            PpBatchLogitsReturnHeader lh{};
            bool ok = pp_comm &&
                      pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, kPpActFlagWantLogits, pp_act_buf.data()) &&
                      pp_comm->recv_batch_logits_return(lh, h_logits_flat) &&
                      lh.batch_size == B && lh.vocab_size == (uint32_t)cfg.vocab_size &&
                      h_logits_flat.size() == (size_t)B * (size_t)cfg.vocab_size;
            if (!ok) {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (pp_comm && pp_comm->rebalance_surviving_stages(
                        cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                        rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                    pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                } else {
                    pp_status = pp_cfg.local_fallback ? 1u : 2u;
                }
            }
            if (tp_size > 1) {
                tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
            }
        } else {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
            if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
        }
        if (pp_status == 0u) return;
        if (pp_status == 3u) {
            pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
            if (tp_rank == 0) h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            std::vector<float> row;
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_pipeline_logits(h_slots[b], row);
                if (tp_rank == 0) {
                    std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                                row.data(), (size_t)cfg.vocab_size * sizeof(float));
                }
            }
            return;
        }
        if (pp_status == 1u) {
            if (tp_rank == 0) {
                fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
                if (pp_comm) pp_comm->mark_failed_over();
            } else {
                tp_failed_over_ = true;
            }
            std::vector<bool> in_batch(pp_slot_history.size(), false);
            bool all_pos_zero = (pp_layer_end + 1 < cfg.num_hidden_layers);
            for (int b = 0; b < B; ++b) {
                if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[h_slots[b]] = true;
                if (h_positions[b] != 0) all_pos_zero = false;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                pp_slot_needs_replay[s] = (!in_batch[s] && !pp_slot_history[s].empty());
            }
            if (tp_rank == 0) h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            if (all_pos_zero) {
                forward_batch_decode_gpu(nullptr, h_slots, h_positions, B, false,
                                         pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                if (tp_rank == 0) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        h_logits_flat.data(), d_logits_f32, h_logits_flat.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_local_failover_replay(h_tokens + b, 1, h_positions[b], h_slots[b], false, true);
                if (tp_rank == 0) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                        d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
            }
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            return;
        }
        throw std::runtime_error("PP downstream batched logits handoff failed");
    }
    forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false);
    if (tp_rank == 0) {
        h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_logits_flat.data(), d_logits_f32, h_logits_flat.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::commit_dspark_context(int accepted_len, int start_pos, int slot_id, int aux_tok_offset) {
    if (df2.loaded && d_aux_taps && accepted_len > 0) {
        const __nv_bfloat16* src = d_aux_taps + (size_t)std::max(0, aux_tok_offset) * (size_t)cfg.hidden_size;
        df2.store_context_kv(src, aux_stride, accepted_len, start_pos, slot_id);
    }
}

bool MuseGlimmerModel::spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset) {
    if (slot_id < 0 || slot_id >= max_slots) return false;
    auto& h = slot_ngram_hist[slot_id];
    if (reset) {
        h.clear();
        slot_ngram_gate[slot_id] = NgramGateState{};
    }
    if (toks && n > 0) {
        h.insert(h.end(), toks, toks + n);
    }
    return !df2.loaded && spec_ngram && draft_k > 0;
}

int MuseGlimmerModel::try_draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    if (df2.loaded) {
        return df2.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, nullptr, nullptr);
    }
    (void)anchor_pos;
    if (!spec_ngram || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    const int capped = std::min(num_draft, 7);
    auto& ng = slot_ngram_gate[slot_id];
    const int budget = std::min(ngram_gate_budget(ng, anchor_tok, capped, -1, -1), 7);
    if (budget <= 0) return 0;
    const auto& hist = slot_ngram_hist[slot_id];
    const int avail = ngram_lookup(hist, anchor_tok, budget, capped, h_out_drafts);
    ng.last_drafted = avail;
    return avail;
}

void MuseGlimmerModel::forward_verify_greedy(
    const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id, int aux_tok_offset) {
    if (L <= 0 || !h_tokens || !h_out_tokens) return;
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        slot_ngram_pre_verify_len[slot_id] = slot_ngram_hist[slot_id].size();
        slot_ngram_hist[slot_id].insert(slot_ngram_hist[slot_id].end(), h_tokens, h_tokens + L);
    }
    MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)L * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (aux_tok_offset == 0 && use_cuda_graph && !profile_stages && L >= 2 && L <= 16 && slot_id >= 0 && slot_id < max_slots) {
        MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!verify_greedy_graphs[slot_id][L]) {
            cudaGraph_t graph = nullptr;
            MG_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_tokens_gpu(L, start_pos, slot_id, true, true);
            launch_mg_argmax_f32(d_logits_f32, L, cfg.vocab_size, d_out_ids, stream);
            MG_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            MG_CHECK_CUDA(cudaGraphInstantiate(&verify_greedy_graphs[slot_id][L], graph, nullptr, nullptr, 0));
            MG_CHECK_CUDA(cudaGraphDestroy(graph));
        }
        MG_CHECK_CUDA(cudaGraphLaunch(verify_greedy_graphs[slot_id][L], stream));
    } else {
        forward_tokens_gpu(L, start_pos, slot_id, false, true, 0, -1, true, true, aux_tok_offset);
        launch_mg_argmax_f32(d_logits_f32, L, cfg.vocab_size, d_out_ids, stream);
    }
    MG_CHECK_CUDA(cudaMemcpyAsync(h_out_tokens, d_out_ids, (size_t)L * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::rollback_conv_states(int accepted_len, int slot_id) {
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over() &&
        slot_id >= 0 && slot_id < (int)pp_slot_history.size()) {
        const int new_pos = (int)pp_slot_history[slot_id].size();
        if (!pp_comm->send_rollback_slot(slot_id, new_pos, ++pp_req_seq) && pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
        }
    }
    if (!spec_ngram || slot_id < 0 || slot_id >= max_slots) return;
    const int committed = std::max(0, accepted_len);
    const size_t keep = slot_ngram_pre_verify_len[slot_id] + (size_t)committed;
    if (slot_ngram_hist[slot_id].size() > keep) {
        slot_ngram_hist[slot_id].resize(keep);
    }
    auto& ng = slot_ngram_gate[slot_id];
    if (ng.last_drafted > 0) {
        ngram_gate_record_commit(ng, committed);
    }
}

SpecVerifyResult MuseGlimmerModel::forward_verify_sampled(
    const int32_t* h_tokens, int L, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker,
    int slot_id,
    int aux_tok_offset) {
    SpecVerifyResult res{};
    if (L <= 0 || !h_tokens) return res;
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        slot_ngram_pre_verify_len[slot_id] = slot_ngram_hist[slot_id].size();
        slot_ngram_hist[slot_id].insert(slot_ngram_hist[slot_id].end(), h_tokens, h_tokens + L);
    }
    MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)L * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (aux_tok_offset == 0 && use_cuda_graph && !profile_stages && L >= 2 && L <= 16 && slot_id >= 0 && slot_id < max_slots) {
        MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!verify_logits_graphs[slot_id][L]) {
            cudaGraph_t graph = nullptr;
            MG_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_tokens_gpu(L, start_pos, slot_id, true, true);
            MG_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            MG_CHECK_CUDA(cudaGraphInstantiate(&verify_logits_graphs[slot_id][L], graph, nullptr, nullptr, 0));
            MG_CHECK_CUDA(cudaGraphDestroy(graph));
        }
        MG_CHECK_CUDA(cudaGraphLaunch(verify_logits_graphs[slot_id][L], stream));
    } else {
        forward_tokens_gpu(L, start_pos, slot_id, false, true, 0, -1, true, true, aux_tok_offset);
    }
    std::vector<float> h_logits((size_t)L * (size_t)cfg.vocab_size);
    MG_CHECK_CUDA(cudaMemcpyAsync(
        h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    return speculative_verify_sequence(
        h_logits.data(), L - 1, cfg.vocab_size, h_tokens + 1,
        temp, top_p, rng, 0.0f, draft_dists,
        think_tracker, top_k, min_p, dry_tracker);
}

void MuseGlimmerModel::forward_batch_decode_tail_sampled_impl(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, const PpSamplingParams* sp, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
    }
    const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (now_failed_over) {
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false);
        if (tp_rank == 0 && h_out_tokens && sp) {
            std::vector<float> h_logits((size_t)B * (size_t)cfg.vocab_size);
            MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int b = 0; b < B; ++b) {
                h_out_tokens[b] = pp_sample_token(
                    h_logits.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size, sp[b], cfg.final_logit_softcapping);
            }
        } else {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        }
        return;
    }
    for (int b = 0; b < B; ++b) {
        pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
    }
    forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false, pp_layer_start, pp_layer_end, true, false);
    uint8_t pp_status = 0u;
    int32_t rebal_rng[2] = {0, -1};
    if (tp_rank == 0) {
        const size_t elems = (size_t)B * (size_t)cfg.hidden_size;
        if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
        MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        PpBatchTokenReturnHeader th{};
        std::vector<int32_t> toks;
        bool ok = pp_comm && sp &&
                  pp_comm->send_batch_activations(
                      ++pp_req_seq, B, h_slots, h_positions, kPpActFlagTailSample, pp_act_buf.data(), sp) &&
                  pp_comm->recv_batch_token_return(th, toks) &&
                  th.batch_size == B && (int)toks.size() == B;
        if (ok && h_out_tokens) {
            std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
        } else if (!ok) {
            PpDownstreamFailedHeader df{};
            const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
            const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
            const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
            if (pp_comm && pp_comm->rebalance_surviving_stages(
                    cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                    rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                pp_status = pp_comm->is_failed_over() ? 1u : 3u;
            } else {
                pp_status = pp_cfg.local_fallback ? 1u : 2u;
            }
        }
        if (tp_size > 1) {
            tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
            if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
        }
    } else {
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
        if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
    }
    if (pp_status == 0u) return;
    if (pp_status == 3u) {
        pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
        PpSamplingParams dummy_sp{};
        for (int b = 0; b < B; ++b) {
            const int32_t t = pp_replay_slot_pipeline_sampled(h_slots[b], sp ? sp[b] : dummy_sp);
            if (h_out_tokens) h_out_tokens[b] = t;
        }
        return;
    }
    if (pp_status == 1u) {
        if (tp_rank == 0) {
            fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
            if (pp_comm) pp_comm->mark_failed_over();
        } else {
            tp_failed_over_ = true;
        }
        std::vector<bool> in_batch(pp_slot_history.size(), false);
        bool all_pos_zero = (pp_layer_end + 1 < cfg.num_hidden_layers);
        for (int b = 0; b < B; ++b) {
            if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[h_slots[b]] = true;
            if (h_positions[b] != 0) all_pos_zero = false;
        }
        for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
            pp_slot_needs_replay[s] = (!in_batch[s] && !pp_slot_history[s].empty());
        }
        if (all_pos_zero) {
            forward_batch_decode_gpu(nullptr, h_slots, h_positions, B, false,
                                     pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
            if (tp_rank == 0 && h_out_tokens && sp) {
                std::vector<float> h_logits((size_t)B * (size_t)cfg.vocab_size);
                MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = pp_sample_token(
                        h_logits.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size, sp[b], cfg.final_logit_softcapping);
                }
            } else {
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            }
            return;
        }
        std::vector<float> row_logits((size_t)cfg.vocab_size);
        for (int b = 0; b < B; ++b) {
            pp_local_failover_replay(nullptr, 0, h_positions[b] + 1, h_slots[b], false);
            if (tp_rank == 0 && h_out_tokens && sp) {
                MG_CHECK_CUDA(cudaMemcpyAsync(row_logits.data(), d_logits_f32, row_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                h_out_tokens[b] = pp_sample_token(row_logits.data(), cfg.vocab_size, sp[b], cfg.final_logit_softcapping);
            } else {
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            }
        }
        return;
    }
    throw std::runtime_error("PP downstream batched tail-sample handoff failed");
}

void MuseGlimmerModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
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
            if (tp_size > 1 && tp_rank == 0) {
                MgTpCmd cmd{};
                cmd.op = MgTpOp::ForwardBatchDecodeSampled;
                cmd.T = B;
                tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
                tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(h_slots, (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(h_positions, (size_t)B * sizeof(int32_t));
            }
            forward_batch_decode_tail_sampled_impl(h_tokens, h_slots, h_positions, B, sp.data(), h_out_tokens);
            return;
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

void MuseGlimmerModel::run_pp_worker_loop() {
    if (!pp_comm || (pp_cfg.role != PpRole::Worker && pp_cfg.role != PpRole::Tail)) return;
    fprintf(stderr, "[warpgrid-pp] MuseGlimmer CUDA %s ready on layers %d-%d\n",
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
                    if (tp_size > 1 && tp_rank == 0) {
                        MgTpCmd cmd{};
                        cmd.op = MgTpOp::PpRebalance;
                        cmd.start_pos = ls;
                        cmd.slot_id = le;
                        cmd.flags = promoted_to_tail ? 1u : 0u;
                        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
                    }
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
            fprintf(stderr, "[warpgrid-pp] MuseGlimmer CUDA rebalanced to %s on layers %d-%d\n",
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
            const int max_T_cap = ((std::max(max_batch_tokens, max_L) + 15) / 16) * 16;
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
            if (tp_size > 1 && tp_rank == 0) {
                MgTpCmd cmd{};
                cmd.op = MgTpOp::PpForwardAct;
                cmd.T = ah.T;
                cmd.start_pos = ah.pos;
                cmd.slot_id = ah.slot_id;
                cmd.flags = ah.flags;
                tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
                tp_comm.ctrl.broadcast_bytes(act.data(), act.size() * sizeof(uint16_t));
            }
            MG_CHECK_CUDA(cudaMemcpyAsync(d_hidden, act.data(), act.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(ah.T, ah.pos, ah.slot_id, false, all_logits, pp_layer_start, pp_layer_end, false, is_tail);
            if (is_tail) {
                const int n_rows = all_logits ? ah.T : 1;
                bool sent_ok = false;
                if (want_logits) {
                    std::vector<float> h_logits((size_t)n_rows * (size_t)cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    sent_ok = pp_comm->send_logits_return(ah.req_seq, ah.slot_id, n_rows, (uint32_t)cfg.vocab_size, h_logits.data());
                } else if (tail_sample) {
                    std::vector<float> h_logits((size_t)cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    const int32_t tok = pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    sent_ok = pp_comm->send_token_return(ah.req_seq, ah.slot_id, tok, ah.T);
                } else {
                    launch_mg_argmax_f32(d_logits_f32, n_rows, cfg.vocab_size, d_out_ids, stream);
                    std::vector<int32_t> toks((size_t)n_rows);
                    MG_CHECK_CUDA(cudaMemcpyAsync(toks.data(), d_out_ids, toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    sent_ok = pp_comm->send_token_return(ah.req_seq, ah.slot_id, toks[0], ah.T,
                                                         n_rows > 1 ? toks.data() : nullptr, n_rows);
                }
                if (!sent_ok) {
                    if (!reconnect_upstream()) break;
                    continue;
                }
            } else {
                const size_t elems = (size_t)ah.T * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                if (!pp_comm->send_activations(ah.req_seq, ah.slot_id, ah.pos, ah.T, ah.flags, pp_act_buf.data(),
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
            if (tp_size > 1 && tp_rank == 0) {
                MgTpCmd cmd{};
                cmd.op = MgTpOp::PpForwardBatchAct;
                cmd.T = B;
                cmd.flags = batch.hdr.flags;
                tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
                tp_comm.ctrl.broadcast_bytes(batch.slot_ids.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(batch.positions.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(batch.data.data(), batch.data.size() * sizeof(uint16_t));
            }
            MG_CHECK_CUDA(cudaMemcpyAsync(d_hidden, batch.data.data(), batch.data.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            forward_batch_decode_gpu(nullptr, batch.slot_ids.data(), batch.positions.data(), B,
                                     is_tail && !want_logits && !tail_sample, pp_layer_start, pp_layer_end, false, is_tail);
            if (is_tail) {
                bool sent_ok = false;
                if (want_logits) {
                    std::vector<float> h_logits((size_t)B * (size_t)cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    sent_ok = pp_comm->send_batch_logits_return(batch.hdr.req_seq, B, (uint32_t)cfg.vocab_size, h_logits.data());
                } else if (tail_sample) {
                    std::vector<float> h_logits((size_t)B * (size_t)cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    std::vector<int32_t> toks((size_t)B);
                    for (int b = 0; b < B; ++b) {
                        toks[(size_t)b] = pp_sample_token(
                            h_logits.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size,
                            batch.sample_params[(size_t)b], cfg.final_logit_softcapping);
                    }
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, toks.data());
                } else {
                    std::vector<int32_t> toks((size_t)B);
                    MG_CHECK_CUDA(cudaMemcpyAsync(toks.data(), d_out_ids, toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, toks.data());
                }
                if (!sent_ok) {
                    if (!reconnect_upstream()) break;
                    continue;
                }
            } else {
                const size_t elems = (size_t)B * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                if (!pp_comm->send_batch_activations(batch.hdr.req_seq, B, batch.slot_ids.data(),
                                                     batch.positions.data(), batch.hdr.flags, pp_act_buf.data(),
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

void MuseGlimmerModel::shutdown_tp_workers() {
    if (tp_size <= 1 || tp_workers_shutdown_) return;
    tp_workers_shutdown_ = true;
    if (tp_rank == 0) {
        try {
            MgTpCmd cmd{};
            cmd.op = MgTpOp::Shutdown;
            tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        } catch (...) {
        }
    }
    tp_comm.shutdown();
}

void MuseGlimmerModel::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    fprintf(stderr, "[warpgrid-tp] MuseGlimmer CUDA TP worker rank %d/%d ready (layers %d-%d)\n",
            tp_rank, tp_size, pp_layer_start, pp_layer_end);
    std::vector<int32_t> tok_buf;
    std::vector<int32_t> slot_buf;
    std::vector<int32_t> pos_buf;
    std::vector<uint16_t> act_buf;
    std::vector<float> dummy_logits;
    for (;;) {
        MgTpCmd cmd{};
        try {
            tp_comm.ctrl.recv_bytes(&cmd, sizeof(cmd));
        } catch (...) {
            break;
        }
        if (cmd.op == MgTpOp::Shutdown) break;
        if (cmd.op == MgTpOp::ResetCache) {
            reset_cache(cmd.slot_id);
        } else if (cmd.op == MgTpOp::ForwardGreedy) {
            tok_buf.resize(static_cast<size_t>(std::max(0, cmd.T)));
            if (!tok_buf.empty()) tp_comm.ctrl.recv_bytes(tok_buf.data(), tok_buf.size() * sizeof(int32_t));
            (void)forward_and_greedy_impl(tok_buf.data(), cmd.T, cmd.start_pos, cmd.slot_id);
        } else if (cmd.op == MgTpOp::ForwardLogits) {
            tok_buf.resize(static_cast<size_t>(std::max(0, cmd.T)));
            if (!tok_buf.empty()) tp_comm.ctrl.recv_bytes(tok_buf.data(), tok_buf.size() * sizeof(int32_t));
            forward_logits_impl(tok_buf.data(), cmd.T, cmd.start_pos, dummy_logits, cmd.slot_id);
        } else if (cmd.op == MgTpOp::ForwardSampled) {
            tok_buf.resize(static_cast<size_t>(std::max(0, cmd.T)));
            if (!tok_buf.empty()) tp_comm.ctrl.recv_bytes(tok_buf.data(), tok_buf.size() * sizeof(int32_t));
            PpSamplingParams dummy_sp{};
            (void)forward_and_sample_impl(tok_buf.data(), cmd.T, cmd.start_pos, dummy_sp, cmd.slot_id);
        } else if (cmd.op == MgTpOp::ForwardBatchDecodeGreedy || cmd.op == MgTpOp::ForwardBatchDecodeLogits ||
                   cmd.op == MgTpOp::ForwardBatchDecodeSampled) {
            const int B = std::max(0, cmd.T);
            tok_buf.resize(static_cast<size_t>(B));
            slot_buf.resize(static_cast<size_t>(B));
            pos_buf.resize(static_cast<size_t>(B));
            if (B > 0) {
                tp_comm.ctrl.recv_bytes(tok_buf.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(slot_buf.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(pos_buf.data(), (size_t)B * sizeof(int32_t));
                if (cmd.op == MgTpOp::ForwardBatchDecodeGreedy) {
                    forward_batch_decode_greedy_impl(tok_buf.data(), slot_buf.data(), pos_buf.data(), B, nullptr);
                } else if (cmd.op == MgTpOp::ForwardBatchDecodeSampled) {
                    forward_batch_decode_tail_sampled_impl(tok_buf.data(), slot_buf.data(), pos_buf.data(), B, nullptr, nullptr);
                } else {
                    forward_batch_decode_logits_impl(tok_buf.data(), slot_buf.data(), pos_buf.data(), B, dummy_logits);
                }
            }
        } else if (cmd.op == MgTpOp::PpForwardAct) {
            const bool is_tail = (pp_cfg.role == PpRole::Tail);
            const bool all_logits = (cmd.flags & kPpActFlagAllLogits) != 0u;
            const size_t elems = static_cast<size_t>(std::max(0, cmd.T)) * static_cast<size_t>(cfg.hidden_size);
            act_buf.resize(elems);
            if (elems > 0) tp_comm.ctrl.recv_bytes(act_buf.data(), elems * sizeof(uint16_t));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_hidden, act_buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(cmd.T, cmd.start_pos, cmd.slot_id, false, all_logits,
                               pp_layer_start, pp_layer_end, false, is_tail);
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        } else if (cmd.op == MgTpOp::PpForwardBatchAct) {
            const bool is_tail = (pp_cfg.role == PpRole::Tail);
            const bool want_logits = (cmd.flags & kPpActFlagWantLogits) != 0u;
            const bool tail_sample = (cmd.flags & kPpActFlagTailSample) != 0u;
            const int B = std::max(0, cmd.T);
            slot_buf.resize(static_cast<size_t>(B));
            pos_buf.resize(static_cast<size_t>(B));
            const size_t elems = static_cast<size_t>(B) * static_cast<size_t>(cfg.hidden_size);
            act_buf.resize(elems);
            if (B > 0) {
                tp_comm.ctrl.recv_bytes(slot_buf.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(pos_buf.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(act_buf.data(), elems * sizeof(uint16_t));
                MG_CHECK_CUDA(cudaMemcpyAsync(d_hidden, act_buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                forward_batch_decode_gpu(nullptr, slot_buf.data(), pos_buf.data(), B,
                                         is_tail && !want_logits && !tail_sample, pp_layer_start, pp_layer_end, false, is_tail);
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            }
        } else if (cmd.op == MgTpOp::PpRebalance) {
            pp_apply_rebalanced_range(cmd.start_pos, cmd.slot_id, (cmd.flags & 1u) != 0u);
        }
    }
    shutdown_tp_workers();
}

void MuseGlimmerModel::reset_profile() {
    prof = StageProfile{};
}

void MuseGlimmerModel::print_profile() {
    if (prof.steps <= 0) return;
    const double n = (double)prof.steps;
    const double total = (prof.embed_ms + prof.norm_ms + prof.qkvg_ms + prof.attn_ms +
                          prof.oproj_ms + prof.mlp_gu_ms + prof.mlp_dn_ms + prof.lm_head_ms) / n;
    fprintf(stderr,
            "[warpgrid-prof] MuseGlimmer CUDA (%d steps, avg %.2f ms/step = %.2f tok/s):\n"
            "  embed=%.2f ms  norm=%.2f ms  qkvg=%.2f ms  attn=%.2f ms\n"
            "  o_proj=%.2f ms  mlp_gu=%.2f ms  mlp_dn=%.2f ms  lm_head=%.2f ms\n",
            prof.steps, total, total > 0.0 ? (1000.0 / total) : 0.0,
            prof.embed_ms / n, prof.norm_ms / n, prof.qkvg_ms / n, prof.attn_ms / n,
            prof.oproj_ms / n, prof.mlp_gu_ms / n, prof.mlp_dn_ms / n, prof.lm_head_ms / n);
}

}
