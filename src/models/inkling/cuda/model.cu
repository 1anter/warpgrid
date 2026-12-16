#include "bf16x.hpp"
#include "models/inkling/cuda/model.hpp"
#include "runtime_profile.hpp"
#include "memory_budget.hpp"
#include "telemetry.hpp"
#include "models/inkling/cuda/kernels.cuh"
#include "models/inkling/cuda/quant_q3_q2.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <chrono>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    throw std::runtime_error(cudaGetErrorString(e)); } } while(0)

#define CHECK_CUBLAS(x) do { cublasStatus_t _cs = (x); if (_cs != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)_cs); \
    throw std::runtime_error("cuBLAS error"); } } while(0)

namespace ink {

void Inkling2Model::sync_streams() {
    if (stream) cudaStreamSynchronize(stream);
    for (int s = 0; s < kMoeStreams; ++s) {
        if (moe_streams[s]) cudaStreamSynchronize(moe_streams[s]);
    }
}

void Inkling2Model::destroy_cuda_graphs() {
    for (int b = 0; b <= kMaxSlotsCap; ++b) {
        if (batch_graph_execs[b]) { cudaGraphExecDestroy(batch_graph_execs[b]); batch_graph_execs[b] = nullptr; }
        if (batch_graphs[b]) { cudaGraphDestroy(batch_graphs[b]); batch_graphs[b] = nullptr; }
    }
    for (int b = 0; b <= kMaxDFlash2Slots; ++b) {
        for (int l = 0; l <= 8; ++l) {
            if (batch_verify_graph_execs[b][l]) { cudaGraphExecDestroy(batch_verify_graph_execs[b][l]); batch_verify_graph_execs[b][l] = nullptr; }
            if (batch_verify_graphs[b][l]) { cudaGraphDestroy(batch_verify_graphs[b][l]); batch_verify_graphs[b][l] = nullptr; }
            if (batch_verify_cascade_graph_execs[b][l]) { cudaGraphExecDestroy(batch_verify_cascade_graph_execs[b][l]); batch_verify_cascade_graph_execs[b][l] = nullptr; }
            if (batch_verify_cascade_graphs[b][l]) { cudaGraphDestroy(batch_verify_cascade_graphs[b][l]); batch_verify_cascade_graphs[b][l] = nullptr; }
        }
    }
    for (int t = 0; t <= 8; ++t) {
        if (verify_graph_execs[t]) { cudaGraphExecDestroy(verify_graph_execs[t]); verify_graph_execs[t] = nullptr; }
        if (verify_graphs[t]) { cudaGraphDestroy(verify_graphs[t]); verify_graphs[t] = nullptr; }
    }
    if (decode_graph_exec) { cudaGraphExecDestroy(decode_graph_exec); decode_graph_exec = nullptr; }
    if (decode_graph) { cudaGraphDestroy(decode_graph); decode_graph = nullptr; }
}

Inkling2Model::~Inkling2Model() {
    sync_streams();
    destroy_cuda_graphs();
    tp_comm.shutdown();
    if (h_sampled_sums_pin) cudaFreeHost(h_sampled_sums_pin);
    if (h_sampled_cands_pin) cudaFreeHost(h_sampled_cands_pin);
    for (auto& kv : fp4_plan_cache) {
        if (kv.second.layoutA) cublasLtMatrixLayoutDestroy(kv.second.layoutA);
        if (kv.second.layoutB) cublasLtMatrixLayoutDestroy(kv.second.layoutB);
        if (kv.second.layoutD) cublasLtMatrixLayoutDestroy(kv.second.layoutD);
    }
    for (auto& kv : mxfp8_plan_cache) {
        if (kv.second.layoutA) cublasLtMatrixLayoutDestroy(kv.second.layoutA);
        if (kv.second.layoutB) cublasLtMatrixLayoutDestroy(kv.second.layoutB);
        if (kv.second.layoutD) cublasLtMatrixLayoutDestroy(kv.second.layoutD);
    }
    if (fp4_op_desc) cublasLtMatmulDescDestroy(fp4_op_desc);
    if (dense_mxfp8_desc) cublasLtMatmulDescDestroy(dense_mxfp8_desc);
    if (moe_start_ev) cudaEventDestroy(moe_start_ev);
    for (int s = 0; s < kMoeStreams; ++s) {
        if (moe_done_ev[s]) cudaEventDestroy(moe_done_ev[s]);
        if (moe_fp4_desc[s]) cublasLtMatmulDescDestroy(moe_fp4_desc[s]);
        if (moe_mxfp8_desc[s]) cublasLtMatmulDescDestroy(moe_mxfp8_desc[s]);
        if (moe_cublas[s]) cublasDestroy(moe_cublas[s]);
        if (moe_streams[s]) cudaStreamDestroy(moe_streams[s]);
    }
    if (h_moe_ids) cudaFreeHost(h_moe_ids);
    if (h_moe_wts) cudaFreeHost(h_moe_wts);
    if (h_moe_packed_tok) cudaFreeHost(h_moe_packed_tok);
    if (h_moe_packed_wt) cudaFreeHost(h_moe_packed_wt);
    if (h_embed_mapped) cudaFreeHost(h_embed_mapped);
    for (int s = 0; s < kMaxSlotsCap; ++s) free_slot_vision_local(s);
    free_aux_mega();
    for (void* p : extra_allocs) cudaFree(p);
    if (snap_host_arena) cudaFreeHost(snap_host_arena);
    if (cublas_lt) cublasLtDestroy(cublas_lt);
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
}

void* Inkling2Model::alloc_gpu(size_t bytes) {
    void* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, bytes));
    extra_allocs.push_back(p);
    return p;
}

void Inkling2Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    max_seq_len = max_seq;
    max_slots = clamp_max_slots(n_slots);
    max_batch_tokens = std::max(max_chunk, max_slots);

    cfg = InklingConfig::load(model_dir + "/config.json");
    TpShardPlan tp = TpShardPlan::make(cfg, tp_size, tp_rank);
    if (tp_size > 1) {
        tp_comm.init(tp_size, tp_rank, tp_master);
        if (!tp_comm.has_gpu_rdma()) {
            use_cuda_graph = false;
        }
    }
    st.open_dir(model_dir);

    int cuda_dev = 0;
    CHECK_CUDA(cudaGetDevice(&cuda_dev));
    CHECK_CUDA(cudaDeviceGetAttribute(&gpu_cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev));
    CHECK_CUDA(cudaDeviceGetAttribute(&gpu_cc_minor, cudaDevAttrComputeCapabilityMinor, cuda_dev));
    has_blackwell_tc = (gpu_cc_major >= 10);
    has_fp8_tc = (gpu_cc_major > 8) || (gpu_cc_major == 8 && gpu_cc_minor >= 9);
    int integrated_attr = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&integrated_attr, cudaDevAttrIntegrated, cuda_dev));
    integrated_gpu = (integrated_attr != 0);
    {
        size_t init_free = 0, init_total = 0;
        if (cudaMemGetInfo(&init_free, &init_total) == cudaSuccess && init_total > 0) {
            if (init_total <= (16ULL << 30) && !low_mem) {
                fprintf(stderr, "[warpgrid] GPU VRAM %.2f GiB <= 16 GiB; auto-enabling --low-mem mode\n",
                        (double)init_total / (1024.0 * 1024.0 * 1024.0));
                low_mem = true;
            }
            if (!hybrid_moe && !no_hybrid_moe && tp_size == 1) {
                size_t est_moe_bytes = 0;
                for (int i = 0; i < cfg.num_hidden_layers; ++i) {
                    std::string ep = "model.llm.layers." + std::to_string(i) + ".mlp.experts.";
                    if (st.has(ep + "w13_q3_lo")) {
                        est_moe_bytes += st.info(ep + "w13_q3_lo").nbytes + st.info(ep + "w13_q3_hi").nbytes
                                       + st.info(ep + "w13_q3_scale").nbytes + st.info(ep + "w13_q3_min").nbytes
                                       + st.info(ep + "w2_q3_lo").nbytes + st.info(ep + "w2_q3_hi").nbytes
                                       + st.info(ep + "w2_q3_scale").nbytes + st.info(ep + "w2_q3_min").nbytes;
                    } else if (st.has(ep + "w13_q2_weight")) {
                        est_moe_bytes += st.info(ep + "w13_q2_weight").nbytes
                                       + st.info(ep + "w13_q2_scale").nbytes + st.info(ep + "w13_q2_min").nbytes
                                       + st.info(ep + "w2_q2_weight").nbytes
                                       + st.info(ep + "w2_q2_scale").nbytes + st.info(ep + "w2_q2_min").nbytes;
                    } else if (st.has(ep + "w13_weight")) {
                        est_moe_bytes += st.info(ep + "w13_weight").nbytes + st.info(ep + "w13_weight_scale").nbytes
                                       + st.info(ep + "w2_weight").nbytes + st.info(ep + "w2_weight_scale").nbytes;
                    }
                }
                ink::ExpertPoolInputs mem_in;
                mem_in.integrated = integrated_gpu;
                mem_in.total_bytes = init_total;
                mem_in.free_bytes = init_free;
                mem_in.mem_available_bytes = integrated_gpu ? ink::read_mem_available_bytes() : 0;
                if (ink::should_enable_hybrid(est_moe_bytes, mem_in)) {
                    fprintf(stderr, "[warpgrid] Model MoE weights (%.2f GiB) exceed 72%% of %s (%.2f GiB); auto-enabling --hybrid 3-tier mode\n",
                            (double)est_moe_bytes / (1024.0 * 1024.0 * 1024.0),
                            integrated_gpu ? "available unified memory" : "free VRAM",
                            (double)ink::device_headroom_bytes(mem_in) / (1024.0 * 1024.0 * 1024.0));
                    hybrid_moe = true;
                }
            }
        }
    }
    if (hybrid_moe) {
        if (tp_size > 1) {
            throw std::runtime_error("--hybrid 3-tier MoE currently requires --tp-size 1");
        }
        low_mem = true;
        use_cuda_graph = false;
        size_t f_now = 0, t_now = 0;
        if (cudaMemGetInfo(&f_now, &t_now) == cudaSuccess && t_now <= (12ULL << 30)) {
            int safe_slots = (t_now <= (8ULL << 30)) ? 1 : 2;
            if (!max_slots_explicit && max_slots > safe_slots) {
                fprintf(stderr, "[warpgrid-tier] Small GPU (%.1f GiB VRAM): clamping default --max-slots %d -> %d (pass --max-slots to override)\n",
                        (double)t_now / (1024.0 * 1024.0 * 1024.0), max_slots, safe_slots);
                max_slots = safe_slots;
            }
            if (!max_chunk_explicit && t_now <= (8ULL << 30) && max_batch_tokens > 256) {
                fprintf(stderr, "[warpgrid-tier] Small GPU (%.1f GiB VRAM): clamping default --max-chunk %d -> 256 (pass --max-chunk to override)\n",
                        (double)t_now / (1024.0 * 1024.0 * 1024.0), max_batch_tokens);
                max_batch_tokens = 256;
            }
        }
    }
    active_moe_streams = hybrid_moe ? 1 : (low_mem ? 2 : kMoeStreams);
    if (!has_blackwell_tc) {
        if (head_nvfp4 || draft_nvfp4 || dense_nvfp4 || moe_nvfp4) {
            fprintf(stderr, "[warpgrid] GPU sm_%d%d lacks Blackwell FP4/MXFP8 Tensor Cores; disabling NVFP4 fast paths\n",
                    gpu_cc_major, gpu_cc_minor);
        }
        head_nvfp4 = false;
        draft_nvfp4 = false;
        dense_nvfp4 = false;
        moe_nvfp4 = false;
    }

    CHECK_CUDA(cudaStreamCreate(&stream));
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUBLAS(cublasSetStream(cublas, stream));
    if (has_blackwell_tc) {
        CHECK_CUBLAS(cublasLtCreate(&cublas_lt));
        CHECK_CUBLAS(cublasLtMatmulDescCreate(&fp4_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        {
            cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
            cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
        }
        CHECK_CUBLAS(cublasLtMatmulDescCreate(&dense_mxfp8_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        {
            cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
            cublasLtMatmulMatrixScale_t sm8 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(dense_mxfp8_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(dense_mxfp8_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(dense_mxfp8_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm8, sizeof(sm8)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(dense_mxfp8_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm8, sizeof(sm8)));
        }
        d_lt_workspace = alloc_gpu(lt_workspace_bytes);
    }
    CHECK_CUDA(cudaEventCreateWithFlags(&moe_start_ev, cudaEventDisableTiming));
    for (int s = 0; s < kMoeStreams; ++s) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&moe_streams[s], cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&moe_done_ev[s], cudaEventDisableTiming));
        CHECK_CUBLAS(cublasCreate(&moe_cublas[s]));
        CHECK_CUBLAS(cublasSetStream(moe_cublas[s], moe_streams[s]));
        if (has_blackwell_tc) {
            CHECK_CUBLAS(cublasLtMatmulDescCreate(&moe_fp4_desc[s], CUBLAS_COMPUTE_32F, CUDA_R_32F));
            cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
            cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(moe_fp4_desc[s], CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(moe_fp4_desc[s], CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(moe_fp4_desc[s], CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(moe_fp4_desc[s], CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
            CHECK_CUBLAS(cublasLtMatmulDescCreate(&moe_mxfp8_desc[s], CUBLAS_COMPUTE_32F, CUDA_R_32F));
            cublasLtMatmulMatrixScale_t sm8 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(moe_mxfp8_desc[s], CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(moe_mxfp8_desc[s], CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(moe_mxfp8_desc[s], CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm8, sizeof(sm8)));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(moe_mxfp8_desc[s], CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm8, sizeof(sm8)));
            d_moe_lt_ws[s] = alloc_gpu(moe_lt_ws_bytes);
        }
    }

    std::vector<uint8_t> scratch;
    if (!low_mem) scratch.reserve(512 * 1024 * 1024);

    // Top-level weights
    if (low_mem) {
        const auto& em = st.info("model.llm.embed.weight");
        CHECK_CUDA(cudaHostAlloc(&h_embed_mapped, em.nbytes, cudaHostAllocMapped));
        st.read_into("model.llm.embed.weight", h_embed_mapped, em.nbytes);
        void* d_embed_alias = nullptr;
        CHECK_CUDA(cudaHostGetDevicePointer(&d_embed_alias, h_embed_mapped, 0));
        embed_w = static_cast<__nv_bfloat16*>(d_embed_alias);
    } else {
        embed_w = (__nv_bfloat16*)st.load_to_gpu("model.llm.embed.weight", scratch);
    }
    embed_norm_w = (__nv_bfloat16*)st.load_to_gpu("model.llm.embed_norm.weight", scratch);
    final_norm_w = (__nv_bfloat16*)st.load_to_gpu("model.llm.norm.weight", scratch);
    int v_total = cfg.unpadded_vocab_size;
    int v_per_rank = (v_total + tp_size - 1) / tp_size;
    vocab_start = tp_rank * v_per_rank;
    vocab_local = std::max(0, std::min(v_total - vocab_start, v_per_rank));
    unembed_fp8 = (uint8_t*)alloc_gpu((size_t)vocab_local * cfg.hidden_size);
    unembed_sc  = (float*)alloc_gpu((size_t)vocab_local * sizeof(float));
    if (low_mem) {
        // Quantize unembed in 16K-row chunks (~72 MiB temporary VRAM) and keep only FP8 in VRAM.
        const int chunk_rows = 16384;
        const size_t row_bytes = (size_t)cfg.hidden_size * sizeof(__nv_bfloat16);
        __nv_bfloat16* d_tmp_u = nullptr;
        CHECK_CUDA(cudaMalloc(&d_tmp_u, (size_t)chunk_rows * row_bytes));
        std::vector<uint8_t> h_chunk((size_t)chunk_rows * row_bytes);
        for (int r0 = 0; r0 < vocab_local; r0 += chunk_rows) {
            int nr = std::min(chunk_rows, vocab_local - r0);
            size_t src_off = (size_t)(vocab_start + r0) * row_bytes;
            st.read_slice("model.llm.unembed.weight", src_off, h_chunk.data(), (size_t)nr * row_bytes);
            CHECK_CUDA(cudaMemcpy(d_tmp_u, h_chunk.data(), (size_t)nr * row_bytes, cudaMemcpyHostToDevice));
            launch_quantize_bf16_to_fp8_rowwise(
                d_tmp_u, unembed_fp8 + (size_t)r0 * cfg.hidden_size, unembed_sc + r0,
                nr, cfg.hidden_size, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }
        cudaFree(d_tmp_u);
        unembed_w = nullptr;
        unembed_w_local = nullptr;
    } else {
        unembed_w = (__nv_bfloat16*)st.load_to_gpu("model.llm.unembed.weight", scratch);
        unembed_w_local = unembed_w + (size_t)vocab_start * cfg.hidden_size;
        launch_quantize_bf16_to_fp8_rowwise(unembed_w_local, unembed_fp8, unembed_sc, vocab_local, cfg.hidden_size, stream);
        static const bool use_bf16x_head = !(getenv("WARPGRID_HEAD_BF16X") != nullptr && atoi(getenv("WARPGRID_HEAD_BF16X")) == 0);
        if (use_bf16x_head && vocab_local > 0 && (cfg.hidden_size % 32) == 0) {
            const uint8_t* h_unembed_raw = st.tensor_ptr("model.llm.unembed.weight");
            if (h_unembed_raw == nullptr) {
                st.load_to_host("model.llm.unembed.weight", scratch);
                h_unembed_raw = scratch.data();
            }
            const uint16_t* h_unembed_local =
                reinterpret_cast<const uint16_t*>(h_unembed_raw) + static_cast<size_t>(vocab_start) * static_cast<size_t>(cfg.hidden_size);
            Bf16xBuffer encoded = bf16x_encode_host(h_unembed_local, vocab_local, cfg.hidden_size);
            unembed_bf16x = (uint8_t*)alloc_gpu(encoded.data.size());
            CHECK_CUDA(cudaMemcpy(unembed_bf16x, encoded.data.data(), encoded.data.size(), cudaMemcpyHostToDevice));
        }
        if (head_nvfp4 && vocab_local > 0 && (cfg.hidden_size % 32) == 0) {
            unembed_fp4 = (uint8_t*)alloc_gpu((size_t)vocab_local * (size_t)(cfg.hidden_size >> 1));
            unembed_fp4_sc = (uint8_t*)alloc_gpu((size_t)vocab_local * (size_t)(cfg.hidden_size >> 4));
            launch_quantize_bf16_to_nvfp4(unembed_w_local, unembed_fp4, unembed_fp4_sc, vocab_local, cfg.hidden_size, stream);
        }
    }
    if (head_nvfp4 || dense_nvfp4 || draft_nvfp4) {
        init_nvfp4_w4a4_scratch();
    }

    // Pre-scale AttnRes queries by 1/sqrt(D)
    float inv_sqrt_d = 1.0f / std::sqrt((float)cfg.hidden_size);
    auto load_scaled_query = [&](const std::string& name) -> float* {
        std::vector<uint8_t> raw;
        st.load_to_host(name, raw);
        size_t n = raw.size() / sizeof(float);
        float* fp = reinterpret_cast<float*>(raw.data());
        for (size_t i = 0; i < n; ++i) fp[i] *= inv_sqrt_d;
        float* d_p = (float*)alloc_gpu(raw.size());
        CHECK_CUDA(cudaMemcpy(d_p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        return d_p;
    };

    attn_queries.resize(cfg.num_hidden_layers - 1);
    for (int i = 0; i < cfg.num_hidden_layers - 1; ++i) {
        attn_queries[i] = load_scaled_query("model.llm.attn_res.attn_queries." + std::to_string(i));
    }
    mlp_queries.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        mlp_queries[i] = load_scaled_query("model.llm.attn_res.mlp_queries." + std::to_string(i));
    }
    output_query = load_scaled_query("model.llm.attn_res.output_query");

    // Loop cross-pass message queries: stack [attn, k, v, mlp] per core layer, scaled by 1/sqrt(D)
    {
        int n_core = cfg.loop_core_end - cfg.loop_core_start;
        int D = cfg.hidden_size;
        std::vector<uint8_t> q_raw, kv_raw;
        st.load_to_host("model.llm.middle_cycle_cross_pass_queries", q_raw);
        st.load_to_host("model.llm.middle_cycle_cross_pass_kv_queries", kv_raw);
        const float* q_f = reinterpret_cast<const float*>(q_raw.data());
        const float* kv_f = reinterpret_cast<const float*>(kv_raw.data());
        std::vector<float> stacked((size_t)n_core * 4 * D);
        for (int c = 0; c < n_core; ++c) {
            const float* q_attn = q_f + (c * 2 + 0) * D;
            const float* q_mlp  = q_f + (c * 2 + 1) * D;
            const float* q_k    = kv_f + (c * 2 + 0) * D;
            const float* q_v    = kv_f + (c * 2 + 1) * D;
            float* dst = stacked.data() + (size_t)c * 4 * D;
            for (int d = 0; d < D; ++d) {
                dst[0 * D + d] = q_attn[d] * inv_sqrt_d;
                dst[1 * D + d] = q_k[d] * inv_sqrt_d;
                dst[2 * D + d] = q_v[d] * inv_sqrt_d;
                dst[3 * D + d] = q_mlp[d] * inv_sqrt_d;
            }
        }
        message_queries = (float*)alloc_gpu(stacked.size() * sizeof(float));
        CHECK_CUDA(cudaMemcpy(message_queries, stacked.data(), stacked.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Allocate shared BF16 scratch matrix in --low-mem mode (reused for load-time FP8 quant & prefill dequant)
    if (low_mem) {
        int D_ws = cfg.hidden_size;
        int q_dim_ws = tp.q_heads * cfg.head_dim;
        int r_dim_ws = tp.q_heads * cfg.d_rel;
        int kv_dim_ws = tp.kv_heads * cfg.head_dim;
        int qrgs_dim_ws = 2 * q_dim_ws + r_dim_ws + tp.q_heads;
        size_t max_elems = std::max<size_t>(
            (size_t)qrgs_dim_ws * D_ws,
            std::max<size_t>((size_t)2 * kv_dim_ws * D_ws, (size_t)D_ws * q_dim_ws));
        d_dense_dequant_ws = (__nv_bfloat16*)alloc_gpu(max_elems * sizeof(__nv_bfloat16));
    }

    // Load 24 layers
    layers.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        auto& lw = layers[i];
        std::string p = "model.llm.layers." + std::to_string(i) + ".";
        lw.is_local = cfg.is_local(i);
        lw.is_loop_core = cfg.is_loop_core(i);

        if (lw.is_local) {
            lw.attn_norm = (__nv_bfloat16*)st.load_to_gpu(p + "attn_norm.weight", scratch);
        } else {
            // Stack q_input_norm, k_input_norm, v_input_norm into contiguous [3, D]
            int D = cfg.hidden_size;
            lw.attn_norm = (__nv_bfloat16*)alloc_gpu(3 * D * sizeof(__nv_bfloat16));
            const char* nnames[3] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
            for (int j = 0; j < 3; ++j) {
                std::vector<uint8_t> raw;
                st.load_to_host(p + nnames[j], raw);
                CHECK_CUDA(cudaMemcpy(lw.attn_norm + j * D, raw.data(), raw.size(), cudaMemcpyHostToDevice));
            }
        }
        lw.mlp_norm = (__nv_bfloat16*)st.load_to_gpu(p + "mlp_norm.weight", scratch);

        {
            int D = cfg.hidden_size;
            int full_q_dim = cfg.num_attention_heads * cfg.head_dim;
            int q_dim = tp.q_heads * cfg.head_dim;
            int r_dim = tp.q_heads * cfg.d_rel;
            int kv_dim = tp.kv_heads * cfg.head_dim;
            int qrgs_dim = 2 * q_dim + r_dim + tp.q_heads;
            auto copy_rows = [&](const std::string& name, __nv_bfloat16* dst, int row_start, int row_count, int cols) {
                size_t row_bytes = (size_t)cols * sizeof(__nv_bfloat16);
                const uint8_t* mapped = st.tensor_ptr(name);
                if (mapped != nullptr) {
                    CHECK_CUDA(cudaMemcpy(dst, mapped + (size_t)row_start * row_bytes,
                                          (size_t)row_count * row_bytes, cudaMemcpyHostToDevice));
                } else {
                    std::vector<uint8_t> raw;
                    st.load_to_host(name, raw);
                    CHECK_CUDA(cudaMemcpy(dst, raw.data() + (size_t)row_start * row_bytes,
                                          (size_t)row_count * row_bytes, cudaMemcpyHostToDevice));
                }
            };

            lw.w_qrgs_fp8 = (uint8_t*)alloc_gpu((size_t)qrgs_dim * D);
            lw.w_qrgs_sc  = (float*)alloc_gpu((size_t)qrgs_dim * sizeof(float));
            lw.w_kv_fp8   = (uint8_t*)alloc_gpu((size_t)2 * kv_dim * D);
            lw.w_kv_sc    = (float*)alloc_gpu((size_t)2 * kv_dim * sizeof(float));
            lw.wo_fp8     = (uint8_t*)alloc_gpu((size_t)D * q_dim);
            lw.wo_sc      = (float*)alloc_gpu((size_t)D * sizeof(float));

            if (low_mem) {
                // Load BF16 into shared scratch, quantize to FP8, and do not keep BF16 copies in VRAM.
                __nv_bfloat16* tmp_qrgs = d_dense_dequant_ws;
                copy_rows(p + "attn.wq_du.weight", tmp_qrgs, tp.q_head_start * cfg.head_dim, q_dim, D);
                copy_rows(p + "attn.wr_du.weight", tmp_qrgs + (int64_t)q_dim * D, tp.q_head_start * cfg.d_rel, r_dim, D);
                copy_rows(p + "attn.gate_attn.weight", tmp_qrgs + (int64_t)(q_dim + r_dim) * D, tp.q_head_start * cfg.head_dim, q_dim, D);
                copy_rows(p + "attn.attn_sink_proj.weight", tmp_qrgs + (int64_t)(2 * q_dim + r_dim) * D, tp.q_head_start, tp.q_heads, D);
                launch_quantize_bf16_to_fp8_rowwise(tmp_qrgs, lw.w_qrgs_fp8, lw.w_qrgs_sc, qrgs_dim, D, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));

                __nv_bfloat16* tmp_kv = d_dense_dequant_ws;
                copy_rows(p + "attn.wk_dv.weight", tmp_kv, tp.kv_head_start * cfg.head_dim, kv_dim, D);
                copy_rows(p + "attn.wv_dv.weight", tmp_kv + (int64_t)kv_dim * D, tp.kv_head_start * cfg.head_dim, kv_dim, D);
                launch_quantize_bf16_to_fp8_rowwise(tmp_kv, lw.w_kv_fp8, lw.w_kv_sc, 2 * kv_dim, D, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));

                __nv_bfloat16* tmp_wo = d_dense_dequant_ws;
                if (tp_size == 1) {
                    copy_rows(p + "attn.wo_ud.weight", tmp_wo, 0, D, q_dim);
                } else {
                    std::vector<uint8_t> raw;
                    st.load_to_host(p + "attn.wo_ud.weight", raw);
                    std::vector<uint8_t> sharded((size_t)D * q_dim * sizeof(__nv_bfloat16));
                    size_t src_stride = (size_t)full_q_dim * sizeof(__nv_bfloat16);
                    size_t dst_stride = (size_t)q_dim * sizeof(__nv_bfloat16);
                    size_t col_off = (size_t)tp.q_head_start * cfg.head_dim * sizeof(__nv_bfloat16);
                    for (int d = 0; d < D; ++d) {
                        memcpy(sharded.data() + (size_t)d * dst_stride,
                               raw.data() + (size_t)d * src_stride + col_off, dst_stride);
                    }
                    CHECK_CUDA(cudaMemcpy(tmp_wo, sharded.data(), sharded.size(), cudaMemcpyHostToDevice));
                }
                launch_quantize_bf16_to_fp8_rowwise(tmp_wo, lw.wo_fp8, lw.wo_sc, D, q_dim, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                lw.qrgs_pad = ((qrgs_dim + 127) / 128) * 128;
            } else {
                lw.w_qrgs = (__nv_bfloat16*)alloc_gpu((size_t)qrgs_dim * D * sizeof(__nv_bfloat16));
                lw.wq        = lw.w_qrgs;
                lw.wr        = lw.w_qrgs + (int64_t)q_dim * D;
                lw.gate_attn = lw.w_qrgs + (int64_t)(q_dim + r_dim) * D;
                lw.sink_proj = lw.w_qrgs + (int64_t)(2 * q_dim + r_dim) * D;
                copy_rows(p + "attn.wq_du.weight", lw.wq, tp.q_head_start * cfg.head_dim, q_dim, D);
                copy_rows(p + "attn.wr_du.weight", lw.wr, tp.q_head_start * cfg.d_rel, r_dim, D);
                copy_rows(p + "attn.gate_attn.weight", lw.gate_attn, tp.q_head_start * cfg.head_dim, q_dim, D);
                copy_rows(p + "attn.attn_sink_proj.weight", lw.sink_proj, tp.q_head_start, tp.q_heads, D);

                lw.w_kv = (__nv_bfloat16*)alloc_gpu((size_t)2 * kv_dim * D * sizeof(__nv_bfloat16));
                lw.wk = lw.w_kv;
                lw.wv = lw.w_kv + (int64_t)kv_dim * D;
                copy_rows(p + "attn.wk_dv.weight", lw.wk, tp.kv_head_start * cfg.head_dim, kv_dim, D);
                copy_rows(p + "attn.wv_dv.weight", lw.wv, tp.kv_head_start * cfg.head_dim, kv_dim, D);

                launch_quantize_bf16_to_fp8_rowwise(lw.w_qrgs, lw.w_qrgs_fp8, lw.w_qrgs_sc, qrgs_dim, D, stream);
                launch_quantize_bf16_to_fp8_rowwise(lw.w_kv, lw.w_kv_fp8, lw.w_kv_sc, 2 * kv_dim, D, stream);

                if (tp_size == 1) {
                    lw.wo = (__nv_bfloat16*)st.load_to_gpu(p + "attn.wo_ud.weight", scratch);
                } else {
                    std::vector<uint8_t> raw;
                    st.load_to_host(p + "attn.wo_ud.weight", raw);
                    std::vector<uint8_t> sharded((size_t)D * q_dim * sizeof(__nv_bfloat16));
                    size_t src_stride = (size_t)full_q_dim * sizeof(__nv_bfloat16);
                    size_t dst_stride = (size_t)q_dim * sizeof(__nv_bfloat16);
                    size_t col_off = (size_t)tp.q_head_start * cfg.head_dim * sizeof(__nv_bfloat16);
                    for (int d = 0; d < D; ++d) {
                        memcpy(sharded.data() + (size_t)d * dst_stride,
                               raw.data() + (size_t)d * src_stride + col_off, dst_stride);
                    }
                    lw.wo = (__nv_bfloat16*)alloc_gpu(sharded.size());
                    CHECK_CUDA(cudaMemcpy(lw.wo, sharded.data(), sharded.size(), cudaMemcpyHostToDevice));
                }
                launch_quantize_bf16_to_fp8_rowwise(lw.wo, lw.wo_fp8, lw.wo_sc, D, q_dim, stream);

                if (dense_nvfp4 && (D % 32) == 0 && (q_dim % 32) == 0) {
                    lw.w_qrgs_fp4 = (uint8_t*)alloc_gpu((size_t)qrgs_dim * (D / 2));
                    lw.w_qrgs_fp4_sc = (uint8_t*)alloc_gpu((size_t)qrgs_dim * (D / 16));
                    launch_quantize_bf16_to_nvfp4(lw.w_qrgs, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, qrgs_dim, D, stream);
                    lw.w_kv_fp4 = (uint8_t*)alloc_gpu((size_t)(2 * kv_dim) * (D / 2));
                    lw.w_kv_fp4_sc = (uint8_t*)alloc_gpu((size_t)(2 * kv_dim) * (D / 16));
                    launch_quantize_bf16_to_nvfp4(lw.w_kv, lw.w_kv_fp4, lw.w_kv_fp4_sc, 2 * kv_dim, D, stream);
                    lw.wo_fp4 = (uint8_t*)alloc_gpu((size_t)D * (q_dim / 2));
                    lw.wo_fp4_sc = (uint8_t*)alloc_gpu((size_t)D * (q_dim / 16));
                    launch_quantize_bf16_to_nvfp4(lw.wo, lw.wo_fp4, lw.wo_fp4_sc, D, q_dim, stream);
                }

                lw.qrgs_pad = ((qrgs_dim + 127) / 128) * 128;
                if (has_blackwell_tc && (D % 128) == 0 && (kv_dim % 128) == 0 && (q_dim % 128) == 0) {
                    lw.w_qrgs_mxfp8 = (uint8_t*)alloc_gpu((size_t)lw.qrgs_pad * D);
                    lw.w_qrgs_mxfp8_sc = (uint8_t*)alloc_gpu((size_t)lw.qrgs_pad * (D / 32));
                    launch_quantize_bf16_to_mxfp8(lw.w_qrgs, lw.w_qrgs_mxfp8, lw.w_qrgs_mxfp8_sc, qrgs_dim, lw.qrgs_pad, D, stream);
                    lw.w_kv_mxfp8 = (uint8_t*)alloc_gpu((size_t)(2 * kv_dim) * D);
                    lw.w_kv_mxfp8_sc = (uint8_t*)alloc_gpu((size_t)(2 * kv_dim) * (D / 32));
                    launch_quantize_bf16_to_mxfp8(lw.w_kv, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, 2 * kv_dim, 2 * kv_dim, D, stream);
                    lw.wo_mxfp8 = (uint8_t*)alloc_gpu((size_t)D * q_dim);
                    lw.wo_mxfp8_sc = (uint8_t*)alloc_gpu((size_t)D * (q_dim / 32));
                    launch_quantize_bf16_to_mxfp8(lw.wo, lw.wo_mxfp8, lw.wo_mxfp8_sc, D, D, q_dim, stream);
                }
            }
        }

        if (tp_size == 1) {
            lw.q_clip_scale = (__nv_bfloat16*)st.load_to_gpu(p + "attn.q_l2_clip.scale", scratch);
            lw.rel_clip_scale = (__nv_bfloat16*)st.load_to_gpu(p + "attn.rel_l2_clip.scale", scratch);
        } else {
            auto load_head_slice = [&](const std::string& name, int per_head_elems) -> __nv_bfloat16* {
                std::vector<uint8_t> raw;
                st.load_to_host(name, raw);
                size_t head_bytes = (size_t)per_head_elems * sizeof(__nv_bfloat16);
                size_t dst_bytes = (size_t)tp.q_heads * head_bytes;
                __nv_bfloat16* d_p = (__nv_bfloat16*)alloc_gpu(dst_bytes);
                CHECK_CUDA(cudaMemcpy(d_p, raw.data() + (size_t)tp.q_head_start * head_bytes,
                                      dst_bytes, cudaMemcpyHostToDevice));
                return d_p;
            };
            lw.q_clip_scale = load_head_slice(p + "attn.q_l2_clip.scale", cfg.head_dim);
            lw.rel_clip_scale = load_head_slice(p + "attn.rel_l2_clip.scale", cfg.d_rel);
        }
        lw.rel_proj = (__nv_bfloat16*)st.load_to_gpu(p + "attn.rel_logits_proj.proj", scratch);

        if (lw.is_local) {
            if (tp_size == 1) {
                lw.k_sconv_w = (__nv_bfloat16*)st.load_to_gpu(p + "attn.k_sconv.weight", scratch);
                lw.v_sconv_w = (__nv_bfloat16*)st.load_to_gpu(p + "attn.v_sconv.weight", scratch);
            } else {
                auto load_local_sconv = [&](const std::string& name) -> __nv_bfloat16* {
                    std::vector<uint8_t> raw;
                    st.load_to_host(name, raw);
                    size_t row_bytes = 4 * sizeof(__nv_bfloat16);
                    size_t off = (size_t)tp.kv_head_start * cfg.head_dim * row_bytes;
                    size_t len = (size_t)tp.kv_heads * cfg.head_dim * row_bytes;
                    __nv_bfloat16* d_p = (__nv_bfloat16*)alloc_gpu(len);
                    CHECK_CUDA(cudaMemcpy(d_p, raw.data() + off, len, cudaMemcpyHostToDevice));
                    return d_p;
                };
                lw.k_sconv_w = load_local_sconv(p + "attn.k_sconv.weight");
                lw.v_sconv_w = load_local_sconv(p + "attn.v_sconv.weight");
            }
        } else {
            if (tp_size == 1) {
                lw.k_sconv_w = (__nv_bfloat16*)st.load_to_gpu(p + "attn.k_sconv.static_w", scratch);
                lw.k_sconv_proj = (__nv_bfloat16*)st.load_to_gpu(p + "attn.k_sconv.weight_proj", scratch);
                lw.v_sconv_w = (__nv_bfloat16*)st.load_to_gpu(p + "attn.v_sconv.static_w", scratch);
                lw.v_sconv_proj = (__nv_bfloat16*)st.load_to_gpu(p + "attn.v_sconv.weight_proj", scratch);
            } else {
                int full_kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                int kv_dim_loc = tp.kv_heads * cfg.head_dim;
                auto load_dyn_static = [&](const std::string& name) -> __nv_bfloat16* {
                    std::vector<uint8_t> raw;
                    st.load_to_host(name, raw);
                    std::vector<uint8_t> sh((size_t)4 * kv_dim_loc * sizeof(__nv_bfloat16));
                    size_t src_s = (size_t)full_kv_dim * sizeof(__nv_bfloat16);
                    size_t dst_s = (size_t)kv_dim_loc * sizeof(__nv_bfloat16);
                    size_t off = (size_t)tp.kv_head_start * cfg.head_dim * sizeof(__nv_bfloat16);
                    for (int tap = 0; tap < 4; ++tap) {
                        memcpy(sh.data() + (size_t)tap * dst_s, raw.data() + (size_t)tap * src_s + off, dst_s);
                    }
                    __nv_bfloat16* d_p = (__nv_bfloat16*)alloc_gpu(sh.size());
                    CHECK_CUDA(cudaMemcpy(d_p, sh.data(), sh.size(), cudaMemcpyHostToDevice));
                    return d_p;
                };
                auto load_dyn_proj = [&](const std::string& name) -> __nv_bfloat16* {
                    std::vector<uint8_t> raw;
                    st.load_to_host(name, raw);
                    size_t row_bytes = (size_t)cfg.hidden_size * sizeof(__nv_bfloat16);
                    size_t off = (size_t)tp.kv_head_start * 4 * row_bytes;
                    size_t len = (size_t)tp.kv_heads * 4 * row_bytes;
                    __nv_bfloat16* d_p = (__nv_bfloat16*)alloc_gpu(len);
                    CHECK_CUDA(cudaMemcpy(d_p, raw.data() + off, len, cudaMemcpyHostToDevice));
                    return d_p;
                };
                lw.k_sconv_w = load_dyn_static(p + "attn.k_sconv.static_w");
                lw.k_sconv_proj = load_dyn_proj(p + "attn.k_sconv.weight_proj");
                lw.v_sconv_w = load_dyn_static(p + "attn.v_sconv.static_w");
                lw.v_sconv_proj = load_dyn_proj(p + "attn.v_sconv.weight_proj");
            }
        }
        lw.attn_sconv_w = (__nv_bfloat16*)st.load_to_gpu(p + "attn_sconv.weight", scratch);
        lw.mlp_sconv_w = (__nv_bfloat16*)st.load_to_gpu(p + "mlp_sconv.weight", scratch);

        if (lw.is_loop_core) {
            const char* snames[4] = {"attn", "k", "v", "mlp"};
            for (int s = 0; s < 4; ++s) {
                std::string cp = p + "controllers." + snames[s] + ".";
                lw.ctrl_down[s] = (__nv_bfloat16*)st.load_to_gpu(cp + "down_weight", scratch);
                lw.ctrl_gain[s] = (__nv_bfloat16*)st.load_to_gpu(cp + "gain_weight", scratch);
                lw.ctrl_forget[s] = (__nv_bfloat16*)st.load_to_gpu(cp + "forget_weight", scratch);
            }
        }

        lw.gate_weight = (__nv_bfloat16*)st.load_to_gpu(p + "mlp.gate.weight", scratch);
        lw.gate_bias = (float*)st.load_to_gpu(p + "mlp.gate.bias", scratch);

        lw.is_q3 = st.has(p + "mlp.experts.w13_q3_lo");
        lw.is_q2 = !lw.is_q3 && st.has(p + "mlp.experts.w13_q2_weight");
        if (hybrid_moe) {
            if (!lw.is_q3 && !lw.is_q2) {
                lw.is_mxfp8 = (st.info(p + "mlp.experts.w13_weight").dtype == "F8_E4M3");
            }
            continue;
        }
        if (lw.is_q3 || lw.is_q2) {
            int E = cfg.n_routed_experts;
            int D = cfg.hidden_size;
            int full_inter = cfg.intermediate_size;
            int loc_inter = tp.inter_local;
            auto load_w13_q_sharded = [&](const std::string& name, size_t row_bytes) -> void* {
                if (tp_size == 1) return st.load_to_gpu(name, scratch);
                st.load_to_host(name, scratch);
                size_t src_exp = (size_t)(2 * full_inter) * row_bytes;
                size_t dst_exp = (size_t)(2 * loc_inter) * row_bytes;
                size_t row_off = (size_t)(2 * tp.inter_start) * row_bytes;
                std::vector<uint8_t> sh((size_t)E * dst_exp);
                for (int e = 0; e < E; ++e) {
                    memcpy(sh.data() + (size_t)e * dst_exp,
                           scratch.data() + (size_t)e * src_exp + row_off, dst_exp);
                }
                void* d_p = alloc_gpu(sh.size());
                CHECK_CUDA(cudaMemcpy(d_p, sh.data(), sh.size(), cudaMemcpyHostToDevice));
                return d_p;
            };
            auto load_w2_q_sharded = [&](const std::string& name, int elem_div, size_t elem_bytes) -> void* {
                if (tp_size == 1) return st.load_to_gpu(name, scratch);
                st.load_to_host(name, scratch);
                size_t src_row = (size_t)(full_inter / elem_div) * elem_bytes;
                size_t dst_row = (size_t)(loc_inter / elem_div) * elem_bytes;
                size_t col_off = (size_t)(tp.inter_start / elem_div) * elem_bytes;
                std::vector<uint8_t> sh((size_t)E * D * dst_row);
                for (int e = 0; e < E; ++e) {
                    const uint8_t* s_e = scratch.data() + (size_t)e * D * src_row;
                    uint8_t* d_e = sh.data() + (size_t)e * D * dst_row;
                    for (int d = 0; d < D; ++d) {
                        memcpy(d_e + (size_t)d * dst_row, s_e + (size_t)d * src_row + col_off, dst_row);
                    }
                }
                void* d_p = alloc_gpu(sh.size());
                CHECK_CUDA(cudaMemcpy(d_p, sh.data(), sh.size(), cudaMemcpyHostToDevice));
                return d_p;
            };
            if (lw.is_q3) {
                lw.w13_weight  = (uint8_t*)load_w13_q_sharded(p + "mlp.experts.w13_q3_lo", (size_t)(D / 4));
                lw.w13_hi      = (uint8_t*)load_w13_q_sharded(p + "mlp.experts.w13_q3_hi", (size_t)(D / 8));
                lw.w13_q_scale = (__half*)load_w13_q_sharded(p + "mlp.experts.w13_q3_scale", (size_t)(D / 64) * sizeof(__half));
                lw.w13_q_min   = (__half*)load_w13_q_sharded(p + "mlp.experts.w13_q3_min", (size_t)(D / 64) * sizeof(__half));
                lw.w2_weight   = (uint8_t*)load_w2_q_sharded(p + "mlp.experts.w2_q3_lo", 4, 1);
                lw.w2_hi       = (uint8_t*)load_w2_q_sharded(p + "mlp.experts.w2_q3_hi", 8, 1);
                lw.w2_q_scale  = (__half*)load_w2_q_sharded(p + "mlp.experts.w2_q3_scale", 64, sizeof(__half));
                lw.w2_q_min    = (__half*)load_w2_q_sharded(p + "mlp.experts.w2_q3_min", 64, sizeof(__half));
            } else {
                lw.w13_weight  = (uint8_t*)load_w13_q_sharded(p + "mlp.experts.w13_q2_weight", (size_t)(D / 4));
                lw.w13_q_scale = (__half*)load_w13_q_sharded(p + "mlp.experts.w13_q2_scale", (size_t)(D / 64) * sizeof(__half));
                lw.w13_q_min   = (__half*)load_w13_q_sharded(p + "mlp.experts.w13_q2_min", (size_t)(D / 64) * sizeof(__half));
                lw.w2_weight   = (uint8_t*)load_w2_q_sharded(p + "mlp.experts.w2_q2_weight", 4, 1);
                lw.w2_q_scale  = (__half*)load_w2_q_sharded(p + "mlp.experts.w2_q2_scale", 64, sizeof(__half));
                lw.w2_q_min    = (__half*)load_w2_q_sharded(p + "mlp.experts.w2_q2_min", 64, sizeof(__half));
            }
            continue;
        }

        lw.is_mxfp8 = (st.info(p + "mlp.experts.w13_weight").dtype == "F8_E4M3");
        bool convert_mxfp8 = lw.is_mxfp8 && moe_nvfp4 &&
                             ((2 * tp.inter_local) % 128 == 0) && (cfg.hidden_size % 128 == 0) &&
                             ((cfg.hidden_size / 16) % 4 == 0) && ((tp.inter_local / 16) % 4 == 0);
        uint8_t* tmp_mxfp8_w13 = nullptr;
        uint8_t* tmp_mxfp8_s13 = nullptr;
        uint8_t* tmp_mxfp8_w2 = nullptr;
        uint8_t* tmp_mxfp8_s2 = nullptr;
        if (tp_size == 1) {
            if (convert_mxfp8) {
                auto load_tmp_gpu = [&](const std::string& name) -> uint8_t* {
                    st.load_to_host(name, scratch);
                    uint8_t* d_p = nullptr;
                    CHECK_CUDA(cudaMalloc(&d_p, scratch.size()));
                    CHECK_CUDA(cudaMemcpy(d_p, scratch.data(), scratch.size(), cudaMemcpyHostToDevice));
                    return d_p;
                };
                tmp_mxfp8_w13 = load_tmp_gpu(p + "mlp.experts.w13_weight");
                tmp_mxfp8_s13 = load_tmp_gpu(p + "mlp.experts.w13_weight_scale");
                tmp_mxfp8_w2  = load_tmp_gpu(p + "mlp.experts.w2_weight");
                tmp_mxfp8_s2  = load_tmp_gpu(p + "mlp.experts.w2_weight_scale");
            } else {
                lw.w13_weight = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w13_weight", scratch);
                lw.w13_scale  = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w13_weight_scale", scratch);
                lw.w2_weight  = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w2_weight", scratch);
                lw.w2_scale   = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w2_weight_scale", scratch);
            }
        } else {
            int E = cfg.n_routed_experts;
            int D = cfg.hidden_size;
            int full_inter = cfg.intermediate_size;
            int loc_inter = tp.inter_local;
            auto load_w13_sharded = [&](const std::string& name, size_t row_bytes, bool temp_alloc) -> uint8_t* {
                st.load_to_host(name, scratch);
                size_t src_exp = (size_t)(2 * full_inter) * row_bytes;
                size_t dst_exp = (size_t)(2 * loc_inter) * row_bytes;
                size_t row_off = (size_t)(2 * tp.inter_start) * row_bytes;
                std::vector<uint8_t> sh((size_t)E * dst_exp);
                for (int e = 0; e < E; ++e) {
                    memcpy(sh.data() + (size_t)e * dst_exp,
                           scratch.data() + (size_t)e * src_exp + row_off, dst_exp);
                }
                uint8_t* d_p = nullptr;
                if (temp_alloc) CHECK_CUDA(cudaMalloc(&d_p, sh.size()));
                else d_p = (uint8_t*)alloc_gpu(sh.size());
                CHECK_CUDA(cudaMemcpy(d_p, sh.data(), sh.size(), cudaMemcpyHostToDevice));
                return d_p;
            };
            auto load_w2_sharded = [&](const std::string& name, int div, bool temp_alloc) -> uint8_t* {
                st.load_to_host(name, scratch);
                size_t src_row = (size_t)(full_inter / div);
                size_t dst_row = (size_t)(loc_inter / div);
                size_t col_off = (size_t)(tp.inter_start / div);
                std::vector<uint8_t> sh((size_t)E * D * dst_row);
                for (int e = 0; e < E; ++e) {
                    const uint8_t* s_e = scratch.data() + (size_t)e * D * src_row;
                    uint8_t* d_e = sh.data() + (size_t)e * D * dst_row;
                    for (int d = 0; d < D; ++d) {
                        memcpy(d_e + (size_t)d * dst_row, s_e + (size_t)d * src_row + col_off, dst_row);
                    }
                }
                uint8_t* d_p = nullptr;
                if (temp_alloc) CHECK_CUDA(cudaMalloc(&d_p, sh.size()));
                else d_p = (uint8_t*)alloc_gpu(sh.size());
                CHECK_CUDA(cudaMemcpy(d_p, sh.data(), sh.size(), cudaMemcpyHostToDevice));
                return d_p;
            };
            if (convert_mxfp8) {
                tmp_mxfp8_w13 = load_w13_sharded(p + "mlp.experts.w13_weight", (size_t)D, true);
                tmp_mxfp8_s13 = load_w13_sharded(p + "mlp.experts.w13_weight_scale", (size_t)(D / 32), true);
                tmp_mxfp8_w2  = load_w2_sharded(p + "mlp.experts.w2_weight", 1, true);
                tmp_mxfp8_s2  = load_w2_sharded(p + "mlp.experts.w2_weight_scale", 32, true);
            } else if (lw.is_mxfp8) {
                lw.w13_weight = load_w13_sharded(p + "mlp.experts.w13_weight", (size_t)D, false);
                lw.w13_scale  = load_w13_sharded(p + "mlp.experts.w13_weight_scale", (size_t)(D / 32), false);
                lw.w2_weight  = load_w2_sharded(p + "mlp.experts.w2_weight", 1, false);
                lw.w2_scale   = load_w2_sharded(p + "mlp.experts.w2_weight_scale", 32, false);
            } else {
                lw.w13_weight = load_w13_sharded(p + "mlp.experts.w13_weight", (size_t)(D / 2), false);
                lw.w13_scale  = load_w13_sharded(p + "mlp.experts.w13_weight_scale", (size_t)(D / 16), false);
                lw.w2_weight  = load_w2_sharded(p + "mlp.experts.w2_weight", 2, false);
                lw.w2_scale   = load_w2_sharded(p + "mlp.experts.w2_weight_scale", 16, false);
            }
        }
        if (!lw.is_mxfp8) {
            lw.w13_amax  = (float*)st.load_to_gpu(p + "mlp.experts.w13_weight_amax", scratch);
            lw.w13_denom = (float*)st.load_to_gpu(p + "mlp.experts.w13_weight_outer_scale_denominator", scratch);
            lw.w2_amax   = (float*)st.load_to_gpu(p + "mlp.experts.w2_weight_amax", scratch);
            lw.w2_denom  = (float*)st.load_to_gpu(p + "mlp.experts.w2_weight_outer_scale_denominator", scratch);

            int E = cfg.n_routed_experts;
            int D = cfg.hidden_size;
            int inter = tp.inter_local;
            if (has_blackwell_tc) {
                size_t s13_bytes = (size_t)E * (2 * inter) * (D / 16);
                size_t s2_bytes  = (size_t)E * D * (inter / 16);
                lw.w13_scale_swiz = (uint8_t*)alloc_gpu(s13_bytes);
                lw.w2_scale_swiz  = (uint8_t*)alloc_gpu(s2_bytes);
                launch_swizzle_nvfp4_scales(lw.w13_scale, lw.w13_scale_swiz, E, 2 * inter, D / 16, stream);
                launch_swizzle_nvfp4_scales(lw.w2_scale,  lw.w2_scale_swiz,  E, D, inter / 16, stream);
            }

            std::vector<float> h_a13(E), h_a2(E);
            float h_d13 = 1.0f, h_d2 = 1.0f;
            CHECK_CUDA(cudaMemcpy(h_a13.data(), lw.w13_amax, E * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&h_d13, lw.w13_denom, sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_a2.data(), lw.w2_amax, E * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&h_d2, lw.w2_denom, sizeof(float), cudaMemcpyDeviceToHost));
            lw.h_w13_gscale.resize(E);
            lw.h_w2_gscale.resize(E);
            for (int e = 0; e < E; ++e) {
                lw.h_w13_gscale[e] = h_a13[e] / h_d13;
                lw.h_w2_gscale[e]  = h_a2[e]  / h_d2;
            }
        } else if (convert_mxfp8) {
            int E = cfg.n_routed_experts;
            int D = cfg.hidden_size;
            int inter = tp.inter_local;
            uint8_t* w13_fp4 = (uint8_t*)alloc_gpu((size_t)E * (2 * inter) * (D / 2));
            uint8_t* s13_fp4 = (uint8_t*)alloc_gpu((size_t)E * (2 * inter) * (D / 16));
            uint8_t* w2_fp4  = (uint8_t*)alloc_gpu((size_t)E * D * (inter / 2));
            uint8_t* s2_fp4  = (uint8_t*)alloc_gpu((size_t)E * D * (inter / 16));
            __nv_bfloat16* tmp_bf16 = nullptr;
            CHECK_CUDA(cudaMalloc(&tmp_bf16, (size_t)(2 * inter) * D * sizeof(__nv_bfloat16)));
            for (int e = 0; e < E; ++e) {
                launch_dequant_mxfp8_matrix(tmp_mxfp8_w13, tmp_mxfp8_s13, e, tmp_bf16, 2 * inter, D, stream);
                launch_quantize_bf16_to_nvfp4(
                    tmp_bf16,
                    w13_fp4 + (size_t)e * (2 * inter) * (D / 2),
                    s13_fp4 + (size_t)e * (2 * inter) * (D / 16),
                    2 * inter, D, stream);
                launch_dequant_mxfp8_matrix(tmp_mxfp8_w2, tmp_mxfp8_s2, e, tmp_bf16, D, inter, stream);
                launch_quantize_bf16_to_nvfp4(
                    tmp_bf16,
                    w2_fp4 + (size_t)e * D * (inter / 2),
                    s2_fp4 + (size_t)e * D * (inter / 16),
                    D, inter, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            cudaFree(tmp_bf16);
            cudaFree(tmp_mxfp8_w13);
            cudaFree(tmp_mxfp8_s13);
            cudaFree(tmp_mxfp8_w2);
            cudaFree(tmp_mxfp8_s2);
            lw.w13_weight = w13_fp4;
            lw.w13_scale = s13_fp4;
            lw.w2_weight = w2_fp4;
            lw.w2_scale = s2_fp4;
            std::vector<float> h_ones(E, 1.0f);
            float h_denom = 128.0f;
            lw.w13_amax = (float*)alloc_gpu((size_t)E * sizeof(float));
            lw.w13_denom = (float*)alloc_gpu(sizeof(float));
            lw.w2_amax = (float*)alloc_gpu((size_t)E * sizeof(float));
            lw.w2_denom = (float*)alloc_gpu(sizeof(float));
            CHECK_CUDA(cudaMemcpy(lw.w13_amax, h_ones.data(), (size_t)E * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(lw.w13_denom, &h_denom, sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(lw.w2_amax, h_ones.data(), (size_t)E * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(lw.w2_denom, &h_denom, sizeof(float), cudaMemcpyHostToDevice));
            if (has_blackwell_tc) {
                size_t s13_bytes = (size_t)E * (2 * inter) * (D / 16);
                size_t s2_bytes  = (size_t)E * D * (inter / 16);
                lw.w13_scale_swiz = (uint8_t*)alloc_gpu(s13_bytes);
                lw.w2_scale_swiz  = (uint8_t*)alloc_gpu(s2_bytes);
                launch_swizzle_nvfp4_scales(lw.w13_scale, lw.w13_scale_swiz, E, 2 * inter, D / 16, stream);
                launch_swizzle_nvfp4_scales(lw.w2_scale,  lw.w2_scale_swiz,  E, D, inter / 16, stream);
            }
            lw.h_w13_gscale.assign(E, 1.0f / 128.0f);
            lw.h_w2_gscale.assign(E, 1.0f / 128.0f);
            lw.is_mxfp8 = false;
        } else {
            int E = cfg.n_routed_experts;
            int D = cfg.hidden_size;
            int inter = tp.inter_local;
            if (has_blackwell_tc && ((2 * inter) % 128 == 0) && (D % 128 == 0) && ((D / 32) % 4 == 0) && ((inter / 32) % 4 == 0)) {
                size_t s13_bytes = (size_t)E * (2 * inter) * (D / 32);
                size_t s2_bytes  = (size_t)E * D * (inter / 32);
                lw.w13_scale_swiz = (uint8_t*)alloc_gpu(s13_bytes);
                lw.w2_scale_swiz  = (uint8_t*)alloc_gpu(s2_bytes);
                launch_swizzle_nvfp4_scales(lw.w13_scale, lw.w13_scale_swiz, E, 2 * inter, D / 32, stream);
                launch_swizzle_nvfp4_scales(lw.w2_scale,  lw.w2_scale_swiz,  E, D, inter / 32, stream);
            }
        }
    }

    bool has_q3_or_q2 = false;
    for (const auto& lw : layers) {
        if (lw.is_q3 || lw.is_q2) {
            has_q3_or_q2 = true;
            break;
        }
    }
    if (has_q3_or_q2 && use_cuda_graph) {
        fprintf(stderr, "[warpgrid] Q3/Q2 MoE checkpoint detected; disabling CUDA graph capture for batched MoE compatibility\n");
        use_cuda_graph = false;
    }

    if (tp_size > 1) {
        cfg.num_attention_heads = tp.q_heads;
        cfg.num_key_value_heads = tp.kv_heads;
        cfg.intermediate_size = tp.inter_local;
    }

    // Build visits schedule (48 visits)
    visits.clear();
    for (int i = 0; i < cfg.loop_core_start; ++i) visits.push_back({i, 0});
    for (int p = 0; p < cfg.loop_num_passes; ++p)
        for (int i = cfg.loop_core_start; i < cfg.loop_core_end; ++i) visits.push_back({i, p});
    for (int i = cfg.loop_core_end; i < cfg.num_hidden_layers; ++i) visits.push_back({i, 0});

    if (kv_int4 && cfg.head_dim != 128) {
        fprintf(stderr, "[warpgrid] Note: --kv-int4 (SealKV INT4+BMS) requires head_dim=128 (got %d); falling back to FP8 global KV\n",
                cfg.head_dim);
        kv_int4 = false;
    }

    max_blocks_per_seq = (max_seq_len + 63) / 64;
    const size_t kSnapHostAlign = 256;
    auto snap_host_round = [&](size_t b) { return (b + kSnapHostAlign - 1) & ~(kSnapHostAlign - 1); };
    bool allow_host_snaps = true;
    if (const char* env_hs = std::getenv("WARPGRID_HOST_SNAPSHOTS")) allow_host_snaps = (env_hs[0] != '0');
    if (tp_size > 1) allow_host_snaps = false;
    const double eff_hicache_ram_gb = resolve_hicache_ram_gb_from_env(hicache_ram_gb, nullptr);
    const double hicache_headroom_gb = resolve_hicache_headroom_gb_from_env(nullptr);
    if (eff_hicache_ram_gb == 0.0) allow_host_snaps = false;
    if (integrated_gpu && eff_hicache_ram_gb > 0.0) {
        fprintf(stderr, "[warpgrid] HiCache Tier-2 Host RAM bypassed on UMA GPU (zero-copy unified memory)\n");
    }
    SnapshotStoragePlan sp{};
    {
        double avail_snap_gib = 0.0;
        double one_snap_gib = 0.0;
        if (!low_mem) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            const size_t kvd = (size_t)cfg.num_key_value_heads * cfg.head_dim;
            const size_t local_cap = (size_t)(cfg.sliding_window_size + max_batch_tokens);
            const int n_ds_est = !dflash2_dir.empty() ? std::min(kMaxDFlash2Slots, max_slots) : std::min(4, max_slots);
            size_t snap_bytes = 0;
            size_t mandatory_kv_bytes = 0;
            int n_global_est = 0;
            for (size_t v = 0; v < visits.size(); ++v) {
                if (cfg.is_local(visits[v].first)) {
                    size_t per_slot_local = local_kv_fp8
                        ? (2 * local_cap * kvd + 2 * local_cap * cfg.num_key_value_heads * sizeof(float))
                        : (2 * local_cap * kvd * sizeof(__nv_bfloat16));
                    snap_bytes += per_slot_local;
                    mandatory_kv_bytes += (size_t)max_slots * per_slot_local;
                } else {
                    ++n_global_est;
                }
                size_t per_slot_conv = 2 * 3 * kvd * sizeof(__nv_bfloat16) + 2 * 3 * cfg.hidden_size * sizeof(__nv_bfloat16);
                snap_bytes += per_slot_conv;
                mandatory_kv_bytes += (size_t)(max_slots + n_ds_est * 8) * per_slot_conv;
            }
            if (!dflash2_dir.empty()) {
                snap_bytes += 5u * 2072u * 2u * kvd * sizeof(__nv_bfloat16);
            }
            size_t global_blk_bytes = (size_t)n_global_est *
                global_kv_block_bytes(cfg.num_key_value_heads, cfg.head_dim, kv_int4);
            size_t mandatory_global_blocks = (kv_budget_gb <= 0.0 && max_slots <= 8)
                ? ((size_t)max_slots * (size_t)max_blocks_per_seq)
                : (size_t)max_blocks_per_seq;
            mandatory_kv_bytes += mandatory_global_blocks * global_blk_bytes;
            one_snap_gib = (double)snap_bytes / kGiB;
            double mandatory_kv_gib = (double)mandatory_kv_bytes / kGiB;
            size_t snap_free = 0, snap_total = 0;
            if (cudaMemGetInfo(&snap_free, &snap_total) == cudaSuccess) {
                double free_gib = (double)snap_free / kGiB;
                double headroom_gib = (kv_budget_gb > 0.0)
                    ? std::max(0.0, std::min(kv_budget_gb, free_gib - 2.0) - mandatory_kv_gib)
                    : std::max(0.0, free_gib - mandatory_kv_gib - 2.0);
                avail_snap_gib = headroom_gib * 0.75;
            }
        }
        sp = plan_snapshot_storage(low_mem, max_slots, allow_host_snaps && !integrated_gpu, avail_snap_gib, one_snap_gib);
        if (tp_size > 1) {
            int32_t agreed_snaps = static_cast<int32_t>(sp.total);
            tp_comm.ctrl.sync_startup_int_min(tp_size, tp_rank, static_cast<int32_t>(sp.total), agreed_snaps);
            sp.total = std::max(0, static_cast<int>(agreed_snaps));
            sp.in_vram = std::min(sp.in_vram, sp.total);
        }
    }
    snapshots_in_vram = sp.in_vram;
    num_snapshots = snapshots_in_vram;

    caches.resize(visits.size());
    kv_bytes_total = 0;
    size_t fixed_kv_bytes = 0;
    int num_global_visits = 0;
    int n_ds = !dflash2_dir.empty() ? std::min(kMaxDFlash2Slots, max_slots) : std::min(4, max_slots);
    for (size_t v = 0; v < visits.size(); ++v) {
        int lid = visits[v].first;
        auto& vc = caches[v];
        vc.is_local = cfg.is_local(lid);
        vc.cap = vc.is_local ? (cfg.sliding_window_size + max_batch_tokens) : (max_blocks_per_seq * 64);
        if (vc.is_local) {
            if (local_kv_fp8) {
                size_t total_pos = (size_t)max_slots * vc.cap;
                size_t kv_fp8_sz = total_pos * cfg.num_key_value_heads * cfg.head_dim * sizeof(uint8_t);
                size_t sc_sz = total_pos * cfg.num_key_value_heads * sizeof(float);
                vc.k_cache_fp8 = (uint8_t*)alloc_gpu(kv_fp8_sz);
                vc.v_cache_fp8 = (uint8_t*)alloc_gpu(kv_fp8_sz);
                vc.k_scale_fp8 = (float*)alloc_gpu(sc_sz);
                vc.v_scale_fp8 = (float*)alloc_gpu(sc_sz);
                kv_bytes_total += 2 * kv_fp8_sz + 2 * sc_sz;
                fixed_kv_bytes += 2 * kv_fp8_sz + 2 * sc_sz;
            } else {
                size_t kv_sz = (size_t)max_slots * vc.cap * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
                vc.k_cache = (__nv_bfloat16*)alloc_gpu(kv_sz);
                vc.v_cache = (__nv_bfloat16*)alloc_gpu(kv_sz);
                kv_bytes_total += 2 * kv_sz;
                fixed_kv_bytes += 2 * kv_sz;
            }
        } else {
            ++num_global_visits;
        }

        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        vc.k_conv_state = (__nv_bfloat16*)alloc_gpu((size_t)max_slots * 3 * kv_dim * sizeof(__nv_bfloat16));
        vc.v_conv_state = (__nv_bfloat16*)alloc_gpu((size_t)max_slots * 3 * kv_dim * sizeof(__nv_bfloat16));
        vc.attn_conv_state = (__nv_bfloat16*)alloc_gpu((size_t)max_slots * 3 * cfg.hidden_size * sizeof(__nv_bfloat16));
        vc.mlp_conv_state = (__nv_bfloat16*)alloc_gpu((size_t)max_slots * 3 * cfg.hidden_size * sizeof(__nv_bfloat16));

        vc.k_conv_snap = (__nv_bfloat16*)alloc_gpu((size_t)n_ds * 8 * 3 * kv_dim * sizeof(__nv_bfloat16));
        vc.v_conv_snap = (__nv_bfloat16*)alloc_gpu((size_t)n_ds * 8 * 3 * kv_dim * sizeof(__nv_bfloat16));
        vc.attn_conv_snap = (__nv_bfloat16*)alloc_gpu((size_t)n_ds * 8 * 3 * cfg.hidden_size * sizeof(__nv_bfloat16));
        vc.mlp_conv_snap = (__nv_bfloat16*)alloc_gpu((size_t)n_ds * 8 * 3 * cfg.hidden_size * sizeof(__nv_bfloat16));

        if (vc.is_local) {
            if (local_kv_fp8) {
                size_t snap_pos = (size_t)snapshots_in_vram * vc.cap;
                size_t kv_fp8_sz = snap_pos * cfg.num_key_value_heads * cfg.head_dim * sizeof(uint8_t);
                size_t sc_sz = snap_pos * cfg.num_key_value_heads * sizeof(float);
                vc.local_k_prefill_snap_fp8 = (uint8_t*)alloc_gpu(kv_fp8_sz);
                vc.local_v_prefill_snap_fp8 = (uint8_t*)alloc_gpu(kv_fp8_sz);
                vc.local_k_sc_prefill_snap = (float*)alloc_gpu(sc_sz);
                vc.local_v_sc_prefill_snap = (float*)alloc_gpu(sc_sz);
                kv_bytes_total += 2 * kv_fp8_sz + 2 * sc_sz;
                fixed_kv_bytes += 2 * kv_fp8_sz + 2 * sc_sz;
            } else {
                size_t kv_sz = (size_t)snapshots_in_vram * vc.cap * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
                vc.local_k_prefill_snap = (__nv_bfloat16*)alloc_gpu(kv_sz);
                vc.local_v_prefill_snap = (__nv_bfloat16*)alloc_gpu(kv_sz);
                kv_bytes_total += 2 * kv_sz;
                fixed_kv_bytes += 2 * kv_sz;
            }
        }
        vc.k_conv_prefill_snap = (__nv_bfloat16*)alloc_gpu((size_t)snapshots_in_vram * 3 * kv_dim * sizeof(__nv_bfloat16));
        vc.v_conv_prefill_snap = (__nv_bfloat16*)alloc_gpu((size_t)snapshots_in_vram * 3 * kv_dim * sizeof(__nv_bfloat16));
        vc.attn_conv_prefill_snap = (__nv_bfloat16*)alloc_gpu((size_t)snapshots_in_vram * 3 * cfg.hidden_size * sizeof(__nv_bfloat16));
        vc.mlp_conv_prefill_snap = (__nv_bfloat16*)alloc_gpu((size_t)snapshots_in_vram * 3 * cfg.hidden_size * sizeof(__nv_bfloat16));
    }

    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    double eff_kv_budget_gb = kv_budget_gb;
    if (hybrid_moe && eff_kv_budget_gb <= 0.0) {
        size_t bytes_per_block = (size_t)num_global_visits *
            global_kv_block_bytes(cfg.num_key_value_heads, cfg.head_dim, kv_int4);
        size_t exact_global_bytes = (size_t)max_slots * (size_t)max_blocks_per_seq * bytes_per_block;
        size_t cap_global_bytes = std::max(
            (size_t)max_blocks_per_seq * bytes_per_block,
            static_cast<size_t>((double)free_mem * 0.35));
        size_t target_global = std::min(exact_global_bytes, cap_global_bytes);
        eff_kv_budget_gb = (double)(fixed_kv_bytes + target_global) / (1024.0 * 1024.0 * 1024.0);
    }
    num_kv_blocks = compute_paged_kv_blocks(
        max_slots, max_seq_len, num_global_visits, cfg.num_key_value_heads, cfg.head_dim,
        eff_kv_budget_gb, fixed_kv_bytes, free_mem + fixed_kv_bytes, kv_int4);
    for (size_t v = 0; v < visits.size(); ++v) {
        auto& vc = caches[v];
        if (vc.is_local) continue;
        size_t total_pos = (size_t)num_kv_blocks * 64;
        if (kv_int4) {
            // SealKV INT4+BMS: packed nibbles + FP16 per-(token, head) scales, plus a
            // 16-token sub-block mean (4 sub-blocks per 64-token page).
            size_t kv_dim_g = (size_t)cfg.num_key_value_heads * cfg.head_dim;
            size_t total_sb = (size_t)num_kv_blocks * 4;
            size_t i4_sz = total_pos * kv_dim_g / 2;
            size_t sc_sz = total_pos * cfg.num_key_value_heads * sizeof(__half);
            size_t mu_sz = total_sb * kv_dim_g / 2;
            size_t musc_sz = total_sb * cfg.num_key_value_heads * sizeof(__half);
            vc.sealkv.k_cache = (uint8_t*)alloc_gpu(i4_sz);
            vc.sealkv.v_cache = (uint8_t*)alloc_gpu(i4_sz);
            vc.sealkv.k_scale = (__half*)alloc_gpu(sc_sz);
            vc.sealkv.v_scale = (__half*)alloc_gpu(sc_sz);
            vc.sealkv.k_mu = (uint8_t*)alloc_gpu(mu_sz);
            vc.sealkv.v_mu = (uint8_t*)alloc_gpu(mu_sz);
            vc.sealkv.k_mu_scale = (__half*)alloc_gpu(musc_sz);
            vc.sealkv.v_mu_scale = (__half*)alloc_gpu(musc_sz);
            kv_bytes_total += 2 * (i4_sz + sc_sz + mu_sz + musc_sz);
            continue;
        }
        size_t kv_fp8_sz = total_pos * cfg.num_key_value_heads * cfg.head_dim * sizeof(uint8_t);
        size_t sc_sz = total_pos * cfg.num_key_value_heads * sizeof(float);
        vc.k_cache_fp8 = (uint8_t*)alloc_gpu(kv_fp8_sz);
        vc.v_cache_fp8 = (uint8_t*)alloc_gpu(kv_fp8_sz);
        vc.k_scale_fp8 = (float*)alloc_gpu(sc_sz);
        vc.v_scale_fp8 = (float*)alloc_gpu(sc_sz);
        kv_bytes_total += 2 * kv_fp8_sz + 2 * sc_sz;
    }

    {
        int kv_dim_rb = cfg.num_key_value_heads * cfg.head_dim;
        int D_rb = cfg.hidden_size;
        conv_rollback_entries = (int)caches.size() * 4;
        std::vector<__nv_bfloat16*> h_dst((size_t)conv_rollback_entries);
        std::vector<const __nv_bfloat16*> h_src((size_t)conv_rollback_entries);
        std::vector<int32_t> h_dims((size_t)conv_rollback_entries);
        for (size_t v = 0; v < caches.size(); ++v) {
            h_dst[v * 4 + 0] = caches[v].k_conv_state;
            h_src[v * 4 + 0] = caches[v].k_conv_snap;
            h_dims[v * 4 + 0] = kv_dim_rb;
            h_dst[v * 4 + 1] = caches[v].v_conv_state;
            h_src[v * 4 + 1] = caches[v].v_conv_snap;
            h_dims[v * 4 + 1] = kv_dim_rb;
            h_dst[v * 4 + 2] = caches[v].attn_conv_state;
            h_src[v * 4 + 2] = caches[v].attn_conv_snap;
            h_dims[v * 4 + 2] = D_rb;
            h_dst[v * 4 + 3] = caches[v].mlp_conv_state;
            h_src[v * 4 + 3] = caches[v].mlp_conv_snap;
            h_dims[v * 4 + 3] = D_rb;
        }
        d_conv_dst_ptrs = (__nv_bfloat16**)alloc_gpu((size_t)conv_rollback_entries * sizeof(__nv_bfloat16*));
        d_conv_src_ptrs = (const __nv_bfloat16**)alloc_gpu((size_t)conv_rollback_entries * sizeof(const __nv_bfloat16*));
        d_conv_dims = (int32_t*)alloc_gpu((size_t)conv_rollback_entries * sizeof(int32_t));
        d_rb_slots = (int32_t*)alloc_gpu((size_t)max_slots * sizeof(int32_t));
        d_rb_emitted = (int32_t*)alloc_gpu((size_t)max_slots * sizeof(int32_t));
        CHECK_CUDA(cudaMemcpy(d_conv_dst_ptrs, h_dst.data(), (size_t)conv_rollback_entries * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_conv_src_ptrs, h_src.data(), (size_t)conv_rollback_entries * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_conv_dims, h_dims.data(), (size_t)conv_rollback_entries * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    // Allocate workspace buffers
    int T = max_batch_tokens;
    int D = cfg.hidden_size;
    int q_dim = cfg.num_attention_heads * cfg.head_dim;    // 3072
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;   // 1024
    int r_dim = cfg.num_attention_heads * cfg.d_rel;       // 384

    d_tokens = (int32_t*)alloc_gpu(T * sizeof(int32_t));
    d_pos = (int32_t*)alloc_gpu(sizeof(int32_t));
    d_batch_slots = (int32_t*)alloc_gpu(max_slots * sizeof(int32_t));
    d_batch_pos = (int32_t*)alloc_gpu(max_slots * sizeof(int32_t));
    d_block_tables = (int32_t*)alloc_gpu((size_t)max_slots * max_blocks_per_seq * sizeof(int32_t));
    {
        std::vector<int32_t> init_bt((size_t)max_slots * max_blocks_per_seq);
        for (int s = 0; s < max_slots; ++s) {
            for (int b = 0; b < max_blocks_per_seq; ++b) {
                int64_t idx = (int64_t)s * max_blocks_per_seq + b;
                init_bt[(size_t)s * max_blocks_per_seq + b] = (int32_t)(idx % std::max(1, num_kv_blocks));
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_block_tables, init_bt.data(),
                                   init_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    d_stack = (__nv_bfloat16*)alloc_gpu((size_t)6 * T * D * sizeof(__nv_bfloat16));
    d_prelude_part = (__nv_bfloat16*)alloc_gpu((size_t)T * D * sizeof(__nv_bfloat16));
    d_bank = (__nv_bfloat16*)alloc_gpu((size_t)2 * T * D * sizeof(__nv_bfloat16));
    d_prelude_dest = (float*)alloc_gpu((size_t)T * D * sizeof(float));
    d_messages = (float*)alloc_gpu((size_t)4 * T * D * sizeof(float));
    d_fp32_mix = (float*)alloc_gpu((size_t)3 * T * D * sizeof(float));
    d_attn_in = (__nv_bfloat16*)alloc_gpu((size_t)3 * T * D * sizeof(__nv_bfloat16));
    d_mlp_in = (__nv_bfloat16*)alloc_gpu((size_t)T * D * sizeof(__nv_bfloat16));
    d_pair = (__nv_bfloat16*)alloc_gpu((size_t)T * 2 * D * sizeof(__nv_bfloat16));
    size_t ctrl_qkv_t = std::max((size_t)T, (size_t)24);
    d_ctrl_h = (__nv_bfloat16*)alloc_gpu(3 * ctrl_qkv_t * cfg.loop_gate_rank * sizeof(__nv_bfloat16));
    d_ctrl_gain = (float*)alloc_gpu(ctrl_qkv_t * D * sizeof(float));
    d_ctrl_forget = (float*)alloc_gpu((size_t)T * D * sizeof(float));
    d_tok_slots = (int32_t*)alloc_gpu((size_t)T * sizeof(int32_t));
    d_tok_pos = (int32_t*)alloc_gpu((size_t)T * sizeof(int32_t));
    d_ragged_offsets = (int32_t*)alloc_gpu((size_t)(max_slots + 1) * sizeof(int32_t));
    d_ragged_last_idx = (int32_t*)alloc_gpu((size_t)max_slots * sizeof(int32_t));

    int T_pad16 = ((T + 15) / 16) * 16;
    int T_pad128 = ((T + 127) / 128) * 128;
    int qrgs_dim_alloc = 2 * q_dim + r_dim + cfg.num_attention_heads;
    int qrgs_pad_alloc = ((qrgs_dim_alloc + 127) / 128) * 128;
    int max_dense_k = std::max(D, q_dim);
    d_dense_x_fp8 = (uint8_t*)alloc_gpu((size_t)T_pad16 * max_dense_k);
    d_dense_x_sc = (uint8_t*)alloc_gpu((size_t)T_pad128 * (max_dense_k / 32));
    d_qrgs = (__nv_bfloat16*)alloc_gpu((size_t)T_pad16 * qrgs_pad_alloc * sizeof(__nv_bfloat16));
    d_kv_out = (__nv_bfloat16*)alloc_gpu((size_t)T_pad16 * 2 * kv_dim * sizeof(__nv_bfloat16));
    d_Q = (__nv_bfloat16*)alloc_gpu((size_t)T * q_dim * sizeof(__nv_bfloat16));
    d_K = (__nv_bfloat16*)alloc_gpu((size_t)T_pad16 * kv_dim * sizeof(__nv_bfloat16));
    d_V = (__nv_bfloat16*)alloc_gpu((size_t)T_pad16 * kv_dim * sizeof(__nv_bfloat16));
    d_K_conv = (__nv_bfloat16*)alloc_gpu((size_t)T * kv_dim * sizeof(__nv_bfloat16));
    d_V_conv = (__nv_bfloat16*)alloc_gpu((size_t)T * kv_dim * sizeof(__nv_bfloat16));
    d_dyn_w = (__nv_bfloat16*)alloc_gpu((size_t)T * cfg.num_key_value_heads * 4 * sizeof(__nv_bfloat16));
    d_R = (__nv_bfloat16*)alloc_gpu((size_t)T * r_dim * sizeof(__nv_bfloat16));
    d_rel_logits = (__nv_bfloat16*)alloc_gpu((size_t)T * cfg.num_attention_heads * cfg.rel_extent * sizeof(__nv_bfloat16));
    d_gate = (__nv_bfloat16*)alloc_gpu((size_t)T * q_dim * sizeof(__nv_bfloat16));
    d_sinks = (__nv_bfloat16*)alloc_gpu((size_t)T * cfg.num_attention_heads * sizeof(__nv_bfloat16));
    d_attn_raw = (__nv_bfloat16*)alloc_gpu((size_t)T * q_dim * sizeof(__nv_bfloat16));
    d_attn_proj = (__nv_bfloat16*)alloc_gpu((size_t)T_pad16 * D * sizeof(__nv_bfloat16));
    d_attn_out = (__nv_bfloat16*)alloc_gpu((size_t)T * D * sizeof(__nv_bfloat16));
    d_mlp_raw = (__nv_bfloat16*)alloc_gpu((size_t)T * D * sizeof(__nv_bfloat16));
    d_mlp_out = (__nv_bfloat16*)alloc_gpu((size_t)T * D * sizeof(__nv_bfloat16));
    int env_global_splits = (getenv("WARPGRID_GLOBAL_SPLITS") != nullptr) ? atoi(getenv("WARPGRID_GLOBAL_SPLITS")) : 0;
    size_t min_global_splits = (size_t)std::max(32, env_global_splits);
    size_t split_slots = low_mem
        ? std::max((size_t)std::max(16, max_slots * 8) * 16, (size_t)16 * min_global_splits)
        : std::max((size_t)std::max(kSampledVerifyMaxRows, max_slots) * 16, (size_t)16 * min_global_splits);
    split_scratch_slots = split_slots;
    d_split_scratch = (float*)alloc_gpu(split_slots * cfg.num_attention_heads * (cfg.head_dim + 2) * sizeof(float));
    d_common_prefix_pages = (int32_t*)alloc_gpu(sizeof(int32_t));
    CHECK_CUDA(cudaMemset(d_common_prefix_pages, 0, sizeof(int32_t)));

    d_topk_ids = (int32_t*)alloc_gpu((size_t)T * cfg.num_experts_per_tok * sizeof(int32_t));
    d_topk_weights = (float*)alloc_gpu((size_t)T * cfg.num_experts_per_tok * sizeof(float));
    d_router_logits = (float*)alloc_gpu((size_t)T * cfg.n_routed_experts * sizeof(float));
    int moe_act_t_alloc = std::min(T, std::max(std::max(16, moe_group_thresh), max_slots * 8));
    d_moe_act = (float*)alloc_gpu((size_t)moe_act_t_alloc * cfg.num_experts_per_tok * cfg.intermediate_size * sizeof(float));
    d_moe_uniq = (int32_t*)alloc_gpu((size_t)(1 + 128 * 18) * sizeof(int32_t));

    d_exp_w13_bf16 = (__nv_bfloat16*)alloc_gpu((size_t)2 * cfg.intermediate_size * D * sizeof(__nv_bfloat16));
    d_exp_w2_bf16 = (__nv_bfloat16*)alloc_gpu((size_t)D * cfg.intermediate_size * sizeof(__nv_bfloat16));
    d_exp_x = (__nv_bfloat16*)alloc_gpu((size_t)T * D * sizeof(__nv_bfloat16));
    d_exp_gu = (__nv_bfloat16*)alloc_gpu((size_t)(T + 16) * 2 * cfg.intermediate_size * sizeof(__nv_bfloat16));
    d_exp_act = (__nv_bfloat16*)alloc_gpu((size_t)T * cfg.intermediate_size * sizeof(__nv_bfloat16));
    d_exp_down = (__nv_bfloat16*)alloc_gpu((size_t)(T + 16) * D * sizeof(__nv_bfloat16));
    if (has_blackwell_tc) {
        d_exp_x_fp4 = (uint8_t*)alloc_gpu((size_t)(T + 16) * D);
        d_exp_x_scale = (uint8_t*)alloc_gpu((size_t)T_pad128 * (D / 16));
        d_exp_act_fp4 = (uint8_t*)alloc_gpu((size_t)(T + 16) * cfg.intermediate_size);
        d_exp_act_scale = (uint8_t*)alloc_gpu((size_t)T_pad128 * (cfg.intermediate_size / 16));
    }
    for (int s = 0; s < active_moe_streams; ++s) {
        d_exp_w13_bf16_s[s] = (s == 0) ? d_exp_w13_bf16 : (__nv_bfloat16*)alloc_gpu((size_t)2 * cfg.intermediate_size * D * sizeof(__nv_bfloat16));
        d_exp_w2_bf16_s[s]  = (s == 0) ? d_exp_w2_bf16  : (__nv_bfloat16*)alloc_gpu((size_t)D * cfg.intermediate_size * sizeof(__nv_bfloat16));
        d_exp_x_s[s]        = (s == 0) ? d_exp_x        : (__nv_bfloat16*)alloc_gpu((size_t)T * D * sizeof(__nv_bfloat16));
        d_exp_gu_s[s]       = (s == 0) ? d_exp_gu       : (__nv_bfloat16*)alloc_gpu((size_t)(T + 16) * 2 * cfg.intermediate_size * sizeof(__nv_bfloat16));
        d_exp_act_s[s]      = (s == 0) ? d_exp_act      : (__nv_bfloat16*)alloc_gpu((size_t)T * cfg.intermediate_size * sizeof(__nv_bfloat16));
        d_exp_down_s[s]     = (s == 0) ? d_exp_down     : (__nv_bfloat16*)alloc_gpu((size_t)(T + 16) * D * sizeof(__nv_bfloat16));
        if (has_blackwell_tc) {
            d_exp_x_fp4_s[s]    = (s == 0) ? d_exp_x_fp4    : (uint8_t*)alloc_gpu((size_t)(T + 16) * D);
            d_exp_x_scale_s[s]  = (s == 0) ? d_exp_x_scale  : (uint8_t*)alloc_gpu((size_t)T_pad128 * (D / 16));
            d_exp_act_fp4_s[s]  = (s == 0) ? d_exp_act_fp4  : (uint8_t*)alloc_gpu((size_t)(T + 16) * cfg.intermediate_size);
            d_exp_act_scale_s[s]= (s == 0) ? d_exp_act_scale: (uint8_t*)alloc_gpu((size_t)T_pad128 * (cfg.intermediate_size / 16));
        }
    }
    d_moe_out_fp32 = (float*)alloc_gpu((size_t)T * D * sizeof(float));
    d_exp_tok_idx = (int32_t*)alloc_gpu((size_t)T * cfg.num_experts_per_tok * sizeof(int32_t));
    d_exp_gammas = (float*)alloc_gpu((size_t)T * cfg.num_experts_per_tok * sizeof(float));
    d_moe_offsets = (int32_t*)alloc_gpu((size_t)(cfg.n_routed_experts + 1) * sizeof(int32_t));
    int max_moe_tiles = (T * cfg.num_experts_per_tok + 15) / 16 + cfg.n_routed_experts;
    d_moe_tiles = (int32_t*)alloc_gpu((size_t)max_moe_tiles * 2 * sizeof(int32_t));
    d_moe_tile_cnt = (int32_t*)alloc_gpu(sizeof(int32_t));
    d_moe_act_bf16 = (__nv_bfloat16*)alloc_gpu((size_t)T * cfg.num_experts_per_tok * cfg.intermediate_size * sizeof(__nv_bfloat16));
    CHECK_CUDA(cudaHostAlloc(&h_moe_ids, (size_t)T * cfg.num_experts_per_tok * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&h_moe_wts, (size_t)T * cfg.num_experts_per_tok * sizeof(float), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&h_moe_packed_tok, (size_t)T * cfg.num_experts_per_tok * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&h_moe_packed_wt, (size_t)T * cfg.num_experts_per_tok * sizeof(float), cudaHostAllocDefault));
    max_logit_rows = low_mem
        ? std::min(kSampledVerifyMaxRows, std::max(16, max_slots * 8))
        : std::max(kSampledVerifyMaxRows, max_slots);
    const int max_out_rows = std::max(kSampledVerifyMaxRows, max_slots);
    d_logits = (float*)alloc_gpu((size_t)max_logit_rows * (size_t)std::max(vocab_local, 1) * sizeof(float));
    d_out_token = (int32_t*)alloc_gpu((size_t)max_out_rows * sizeof(int32_t));
    d_out_val = (float*)alloc_gpu((size_t)max_out_rows * sizeof(float));
    d_sampled_summaries = (SampledRowSummary*)alloc_gpu((size_t)kSampledVerifyMaxRows * sizeof(SampledRowSummary));
    d_sampled_cands = (SampledCand*)alloc_gpu((size_t)kSampledVerifyMaxRows * kSampledVerifyMaxCand * sizeof(SampledCand));
    d_dry_entries = (SparseDryEntry*)alloc_gpu((size_t)kMaxGpuDryTotal * sizeof(SparseDryEntry));
    d_dry_offsets = (int32_t*)alloc_gpu((size_t)(kSampledVerifyMaxRows + 1) * sizeof(int32_t));
    CHECK_CUDA(cudaHostAlloc(&h_sampled_sums_pin, (size_t)kSampledVerifyMaxRows * sizeof(SampledRowSummary), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&h_sampled_cands_pin, (size_t)kSampledVerifyMaxRows * kSampledVerifyMaxCand * sizeof(SampledCand), cudaHostAllocDefault));
    d_gpu_bv_results = (SpecVerifyResult*)alloc_gpu((size_t)kMaxDFlash2Slots * sizeof(SpecVerifyResult));
    d_aux_states = (__nv_bfloat16*)alloc_gpu((size_t)4 * T * D * sizeof(__nv_bfloat16));
    int n_ds_slots = !dflash2_dir.empty() ? std::min(kMaxDFlash2Slots, max_slots) : std::min(4, max_slots);
    d_last_aux = (__nv_bfloat16*)alloc_gpu((size_t)n_ds_slots * 4 * D * sizeof(__nv_bfloat16));

    for (int s = 0; s < max_slots; ++s) reset_cache(s);
    if (T >= 16 && !layers.empty() && layers[0].w_qrgs_mxfp8 != nullptr) {
        CHECK_CUDA(cudaMemsetAsync(d_attn_in, 0, (size_t)T * D * sizeof(__nv_bfloat16), stream));
        CHECK_CUDA(cudaMemsetAsync(d_attn_raw, 0, (size_t)T * q_dim * sizeof(__nv_bfloat16), stream));
        int warm_ms[5] = {16, 32, 48, 64, T};
        for (int wm : warm_ms) {
            if (wm > T) continue;
            linear_dense_mxfp8(d_attn_in, layers[0].w_qrgs_mxfp8, layers[0].w_qrgs_mxfp8_sc, d_qrgs, wm, layers[0].qrgs_pad, D, false);
            linear_dense_mxfp8(d_attn_in, layers[0].w_kv_mxfp8, layers[0].w_kv_mxfp8_sc, d_kv_out, wm, 2 * kv_dim, D, true);
            linear_dense_mxfp8(d_attn_in, layers[0].w_kv_mxfp8, layers[0].w_kv_mxfp8_sc, d_K, wm, kv_dim, D, true);
            linear_dense_mxfp8(d_attn_raw, layers[0].wo_mxfp8, layers[0].wo_mxfp8_sc, d_attn_proj, wm, D, q_dim, false);
        }
        linear_bf16_to_fp32(d_attn_in, layers[0].gate_weight, d_router_logits, T, cfg.n_routed_experts, D);
        for (const auto& lw : layers) {
            if (!lw.is_local && lw.k_sconv_proj != nullptr) {
                linear_bf16(d_attn_in, lw.k_sconv_proj, d_dyn_w, T, cfg.num_key_value_heads * 4, D);
                break;
            }
        }
    }
    if (!disable_vision) {
        std::vector<uint8_t> vis_scratch;
        vision.try_load(st, cfg, vis_scratch);
    } else {
        fprintf(stderr, "[warpgrid] Vision encoder skipped (--no-vision)\n");
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    fprintf(stderr, "[warpgrid] Loaded Inkling-2-Mini in %.2f s (KV cache: %.2f GiB, %d global blocks for %d slots x max_seq=%d, kv=%s, head=%s)\n",
            sec, kv_bytes_total / (1024.0 * 1024.0 * 1024.0), num_kv_blocks, max_slots, max_seq_len,
            kv_int4 ? "SealKV-INT4" : "FP8",
            unembed_fp4 ? "NVFP4" : (unembed_bf16x ? "BF16x+FP8" : "FP8+BF16"));

    if (!dflash2_dir.empty() && tp_rank == 0) {
        if (draft_k <= 0) draft_k = 6;
        dspark.use_nvfp4 = draft_nvfp4;
        dspark.load_dflash2(dflash2_dir, embed_w, embed_norm_w, unembed_w, cublas, stream,
                            max_batch_tokens, draft_vocab_file, n_ds_slots,
                            model_dir + "/tokenizer.json", &st, low_mem);
        if (tp_size == 1 && unembed_bf16x != nullptr) {
            dspark.target_unembed_bf16x = unembed_bf16x;
        }
        dspark.alloc_df2_snapshots(snapshots_in_vram, snapshots_in_vram);
    } else if (draft_k > 0 && tp_rank == 0) {
        if (low_mem && unembed_w == nullptr) {
            fprintf(stderr, "[warpgrid] Legacy DSpark drafter requires full BF16 unembed; use --dflash2 in --low-mem mode\n");
            draft_k = 0;
        } else {
            dspark.load(model_dir, embed_w, embed_norm_w, unembed_w, cublas, stream,
                        max_seq_len, max_batch_tokens, draft_vocab_file, n_ds_slots);
        }
    }

    uint64_t cached_model_fp = 0;
    bool have_model_fp = false;
    auto get_model_fp = [&]() -> uint64_t {
        if (!have_model_fp) {
            cached_model_fp = compute_model_fingerprint(model_dir);
            have_model_fp = true;
        }
        return cached_model_fp;
    };

    if (hybrid_moe) {
        tier_mgr.register_layers(
            &st, cfg.num_hidden_layers, cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_experts_per_tok, max_batch_tokens, cfg.mlp_gate_softcap, cfg.mlp_up_softcap,
            cfg.loop_core_start, cfg.loop_core_end, cfg.loop_num_passes);
        tier_mgr.set_act_f32_cap_rows(moe_act_t_alloc * cfg.num_experts_per_tok);
        if (integrated_gpu) {
            tier_mgr.set_integrated_memory(true);
            tier_mgr.set_host_mem_available_bytes(ink::read_mem_available_bytes());
        }
        if (!expert_freq_profile_disabled()) {
            const uint64_t tier_fp = get_model_fp();
            tier_mgr.set_freq_profile(default_expert_freq_profile_path(ssd_cache_dir, tier_fp), tier_fp);
        }
        tier_mgr.finalize_allocations(vram_budget_gb, ram_budget_gb, cpu_threads, cpu_moe_max_m, stream);
    }

    if (allow_host_snaps && !integrated_gpu) {
        num_snapshots = sp.total;
        const size_t kvd = (size_t)cfg.num_key_value_heads * cfg.head_dim;
        size_t per_snap_bytes = 0;
        for (size_t v = 0; v < visits.size(); ++v) {
            if (cfg.is_local(visits[v].first)) {
                size_t pos = (size_t)(cfg.sliding_window_size + max_batch_tokens);
                if (local_kv_fp8) {
                    per_snap_bytes += 2 * snap_host_round(pos * kvd);
                    per_snap_bytes += 2 * snap_host_round(pos * cfg.num_key_value_heads * sizeof(float));
                } else {
                    per_snap_bytes += 2 * snap_host_round(pos * kvd * sizeof(__nv_bfloat16));
                }
            }
            per_snap_bytes += 2 * snap_host_round(3 * kvd * sizeof(__nv_bfloat16));
            per_snap_bytes += 2 * snap_host_round(3 * (size_t)cfg.hidden_size * sizeof(__nv_bfloat16));
        }
        if (!dflash2_dir.empty() && tp_rank == 0 && dspark.df2_mode) {
            const size_t df2_kvd = (size_t)dspark.df2_kv_heads * (size_t)dspark.df2_head_dim;
            const size_t df2_one_kv = (size_t)dspark.df2_kv_cap * df2_kvd * (dspark.df2_kv_fp8 ? 1u : sizeof(__nv_bfloat16));
            const size_t df2_one_sc = dspark.df2_kv_fp8 ? ((size_t)dspark.df2_kv_cap * (size_t)dspark.df2_kv_heads * sizeof(float)) : 0u;
            per_snap_bytes += (size_t)dspark.df2_num_layers * (2 * snap_host_round(df2_one_kv) + 2 * snap_host_round(df2_one_sc));
        }
        size_t hc_free = 0, hc_total = 0;
        cudaMemGetInfo(&hc_free, &hc_total);
        const double vram_total_gib = (double)hc_total / (1024.0 * 1024.0 * 1024.0);
        const size_t bytes_per_blk = (size_t)std::max(1, num_global_visits) *
            global_kv_block_bytes(cfg.num_key_value_heads, cfg.head_dim, kv_int4);
        bool mem_ok = false;
        HiCacheBudgetRequest hc_req{};
        hc_req.low_mem = low_mem;
        hc_req.unified_memory = integrated_gpu;
        hc_req.snapshots_only_host = true;
        hc_req.vram_total_gib = vram_total_gib;
        hc_req.host_mem_avail_gib = read_host_mem_available_gib(&mem_ok);
        hc_req.host_mem_known = mem_ok;
        hc_req.requested_ram_gb = eff_hicache_ram_gb;
        hc_req.os_headroom_gb = hicache_headroom_gb;
        hc_req.max_slots = max_slots;
        hc_req.max_seq_len = max_seq_len;
        hc_req.bytes_per_block = bytes_per_blk;
        hc_req.bytes_per_snapshot = per_snap_bytes;
        HiCachePlan hc_plan = compute_hicache_plan(hc_req);
        if (hc_plan.enabled && hc_plan.host_backed) {
            const int target_total = snapshots_in_vram + hc_plan.num_snapshots;
            if (target_total > num_snapshots) num_snapshots = target_total;
        } else if (eff_hicache_ram_gb > 0.0) {
            num_snapshots = snapshots_in_vram;
            fprintf(stderr, "[warpgrid] HiCache Tier-2 skipped: %s\n", hc_plan.reason.c_str());
        } else if (!mem_ok && low_mem && vram_total_gib <= 16.5) {
            num_snapshots = snapshots_in_vram;
        }

        const int host_snaps = num_snapshots - snapshots_in_vram;
        if (host_snaps > 0) {
            size_t host_bytes = 0;
            for (size_t v = 0; v < visits.size(); ++v) {
                if (cfg.is_local(visits[v].first)) {
                    size_t pos = (size_t)host_snaps * (size_t)(cfg.sliding_window_size + max_batch_tokens);
                    if (local_kv_fp8) {
                        host_bytes += 2 * snap_host_round(pos * kvd);
                        host_bytes += 2 * snap_host_round(pos * cfg.num_key_value_heads * sizeof(float));
                    } else {
                        host_bytes += 2 * snap_host_round(pos * kvd * sizeof(__nv_bfloat16));
                    }
                }
                host_bytes += 2 * snap_host_round((size_t)host_snaps * 3 * kvd * sizeof(__nv_bfloat16));
                host_bytes += 2 * snap_host_round((size_t)host_snaps * 3 * cfg.hidden_size * sizeof(__nv_bfloat16));
            }
            if (cudaHostAlloc(&snap_host_arena, host_bytes, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError();
                snap_host_arena = nullptr;
                fprintf(stderr, "[warpgrid] Note: could not pin %.1f MiB host RAM for prefix snapshot %d; keeping %d snapshot(s)\n",
                        (double)host_bytes / (1024.0 * 1024.0), snapshots_in_vram, snapshots_in_vram);
                num_snapshots = snapshots_in_vram;
            } else {
                fprintf(stderr, "[warpgrid] Prefix snapshots: %d (VRAM=%d, pinned host=%d, %.1f MiB host RAM, +0 VRAM)\n",
                        num_snapshots, snapshots_in_vram, host_snaps, (double)host_bytes / (1024.0 * 1024.0));
                size_t snap_host_off = 0;
                auto carve_snap_host = [&](size_t bytes) -> void* {
                    void* p = static_cast<uint8_t*>(snap_host_arena) + snap_host_off;
                    snap_host_off += snap_host_round(bytes);
                    return p;
                };
                for (size_t v = 0; v < visits.size(); ++v) {
                    auto& vc = caches[v];
                    if (vc.is_local) {
                        if (local_kv_fp8) {
                            size_t h_pos = (size_t)host_snaps * vc.cap;
                            size_t h_kv = h_pos * cfg.num_key_value_heads * cfg.head_dim * sizeof(uint8_t);
                            size_t h_sc = h_pos * cfg.num_key_value_heads * sizeof(float);
                            vc.local_k_prefill_snap_fp8_h = (uint8_t*)carve_snap_host(h_kv);
                            vc.local_v_prefill_snap_fp8_h = (uint8_t*)carve_snap_host(h_kv);
                            vc.local_k_sc_prefill_snap_h = (float*)carve_snap_host(h_sc);
                            vc.local_v_sc_prefill_snap_h = (float*)carve_snap_host(h_sc);
                        } else {
                            size_t h_kv = (size_t)host_snaps * vc.cap * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
                            vc.local_k_prefill_snap_h = (__nv_bfloat16*)carve_snap_host(h_kv);
                            vc.local_v_prefill_snap_h = (__nv_bfloat16*)carve_snap_host(h_kv);
                        }
                    }
                    vc.k_conv_prefill_snap_h = (__nv_bfloat16*)carve_snap_host((size_t)host_snaps * 3 * kv_dim * sizeof(__nv_bfloat16));
                    vc.v_conv_prefill_snap_h = (__nv_bfloat16*)carve_snap_host((size_t)host_snaps * 3 * kv_dim * sizeof(__nv_bfloat16));
                    vc.attn_conv_prefill_snap_h = (__nv_bfloat16*)carve_snap_host((size_t)host_snaps * 3 * cfg.hidden_size * sizeof(__nv_bfloat16));
                    vc.mlp_conv_prefill_snap_h = (__nv_bfloat16*)carve_snap_host((size_t)host_snaps * 3 * cfg.hidden_size * sizeof(__nv_bfloat16));
                }
            }
        }
    }

    if (!dflash2_dir.empty() && tp_rank == 0 && num_snapshots > snapshots_in_vram) {
        dspark.alloc_df2_snapshots(num_snapshots, snapshots_in_vram);
        if (dspark.df2_num_snapshots > 0 && dspark.df2_num_snapshots < num_snapshots) {
            fprintf(stderr, "[warpgrid] Note: DFlash2 host snapshot tier unavailable; prefix snapshots %d -> %d\n",
                    num_snapshots, dspark.df2_num_snapshots);
            num_snapshots = dspark.df2_num_snapshots;
            snapshots_in_vram = std::min(snapshots_in_vram, num_snapshots);
            if (num_snapshots <= snapshots_in_vram && snap_host_arena != nullptr) {
                for (auto& vc : caches) {
                    vc.local_k_prefill_snap_fp8_h = vc.local_v_prefill_snap_fp8_h = nullptr;
                    vc.local_k_sc_prefill_snap_h = vc.local_v_sc_prefill_snap_h = nullptr;
                    vc.local_k_prefill_snap_h = vc.local_v_prefill_snap_h = nullptr;
                    vc.k_conv_prefill_snap_h = vc.v_conv_prefill_snap_h = nullptr;
                    vc.attn_conv_prefill_snap_h = vc.mlp_conv_prefill_snap_h = nullptr;
                }
                cudaFreeHost(snap_host_arena);
                snap_host_arena = nullptr;
            }
        }
    }

    if (!ssd_cache_dir.empty()) {
        if (tp_size > 1) {
            throw std::runtime_error("--ssd-cache is currently only supported with --tp-size 1");
        }
        ssd_cache.init(ssd_cache_dir, get_model_fp(), ssd_cache_gb);
        if (ssd_cache.enabled()) {
            fprintf(stderr, "[warpgrid-ssd] Persistent RadixPrefixCache enabled at %s (cap=%.1f GiB, fp=%016llx)\n",
                    ssd_cache_dir.c_str(), ssd_cache_gb,
                    static_cast<unsigned long long>(ssd_cache.model_fingerprint()));
        }
    }
    load_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void Inkling2Model::fill_runtime_profile(RuntimeProfile& p) const {
    constexpr double kMiB = 1024.0 * 1024.0;
    // The paged global KV (the part that grows with context) is always FP8 E4M3 + one FP32 scale per
    // head and token; local sliding-window visits are FP8 with --local-kv-fp8 (default), else BF16.
    int n_global = 0;
    for (const auto& vc : caches) n_global += vc.is_local ? 0 : 1;
    const double kvh = (double)cfg.num_key_value_heads, hd = (double)cfg.head_dim;
    const double fp8_tok = 2.0 * kvh * (hd + (double)sizeof(float));
    const double bf16_tok = 2.0 * kvh * hd * (double)sizeof(__nv_bfloat16);
    p.kv_format = local_kv_fp8 ? "FP8" : "FP8 (global) + BF16 (SWA)";
    p.kv_bytes_per_token = (double)n_global * fp8_tok;
    p.kv_compression_ratio = fp8_tok > 0.0 ? bf16_tok / fp8_tok : 0.0;
    p.kv_total_mib = (double)kv_bytes_total / kMiB;

    std::string wf;
    for (const auto& lw : layers) {
        const char* f = lw.is_q3 ? "Q3_G64" : (lw.is_q2 ? "Q2_G64" : (lw.is_mxfp8 ? "MXFP8" : "NVFP4"));
        if (wf.find(f) == std::string::npos) wf += (wf.empty() ? "" : "+") + std::string(f);
    }
    p.weight_format = wf;
    p.model_load_s = load_time_s;

    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        p.gpu_name = prop.name;
        p.vram_total_mib = (double)prop.totalGlobalMem / kMiB;
    }
    p.low_mem = low_mem;
    p.hybrid_moe = hybrid_moe;
    p.unified_memory = integrated_gpu;
    if (tier_mgr.active()) {
        p.vram_expert_slots = tier_mgr.vram_pool_slots();
        p.total_experts = tier_mgr.total_experts();
        p.cpu_pcie_threshold = tier_mgr.cpu_pcie_threshold();
        p.parallel_cpu_split = tier_mgr.auto_cpu_pcie_split();
        p.cpu_threads = tier_mgr.cpu_threads();
        if (tier_mgr.cal_cpu_m4_ms() > 0.0) { // only when the startup microbenchmark actually ran
            p.cal_h2d_ms = tier_mgr.cal_h2d_ms();
            p.cal_cpu_m1_ms = tier_mgr.cal_cpu_m1_ms();
            p.cal_cpu_m4_ms = tier_mgr.cal_cpu_m4_ms();
        }
    }
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache.enabled();
    p.ssd_cache_dirs = ssd_cache.enabled() ? 1 : 0;
}

void Inkling2Model::fill_cold_moe_metrics(ColdMoeMetrics& cm) const {
    cm.active = tier_mgr.active();
    if (!cm.active) return;
    const auto& s = tier_mgr.stats();
    cm.set_tier_stats(s);
    cm.ghost_hits = s.ghost_hits;
    cm.scan_rejections = s.scan_rejections;
}

uint64_t Inkling2Model::compute_model_fingerprint(const std::string& model_dir) const {
    Sha256Hasher sha;
    auto mix = [&](uint64_t v) { sha.update(&v, sizeof(v)); };
    auto mix_f = [&](float v) { sha.update(&v, sizeof(v)); };
    auto mix_file = [&](const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            mix(0u);
            return;
        }
        mix(1u);
        char buf[65536];
        while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
            sha.update(buf, static_cast<size_t>(f.gcount()));
        }
    };

    // 1. Full config.json, safetensors index, and tokenizer.json bytes (covers all model & KV-affecting hyperparameters).
    mix_file(model_dir + "/config.json");
    mix_file(model_dir + "/model.safetensors.index.json");
    mix_file(model_dir + "/tokenizer.json");

    // 2. Runtime KV/layout settings that affect serialized cache compatibility.
    mix((uint64_t)(local_kv_fp8 ? 1 : 0));
    mix((uint64_t)(dense_nvfp4 ? 1 : 0));
    mix((uint64_t)tp_size);
    mix((uint64_t)cfg.num_key_value_heads);
    mix((uint64_t)cfg.head_dim);
    mix((uint64_t)cfg.hidden_size);
    mix((uint64_t)cfg.num_experts_per_tok);
    mix((uint64_t)cfg.loop_gate_rank);
    mix_f(cfg.qk_l2_clip_threshold);
    mix_f(cfg.rel_l2_clip_threshold);
    mix_f(cfg.route_scale);
    mix_f(cfg.mlp_gate_softcap);
    mix_f(cfg.mlp_up_softcap);
    mix_f(cfg.final_logit_softcapping);
    mix((uint64_t)st.total_file_bytes());
    for (const auto& lw : layers) {
        uint64_t qk = lw.is_q3 ? 3 : (lw.is_q2 ? 2 : (lw.is_mxfp8 ? 8 : 4));
        mix(qk);
    }

    // 3. Deterministic SHA-256 across every tensor's metadata + full content for all small tensors (<= 64 KiB,
    //    covering all norms, routers, gates, biases, sconv weights, and small scales) and 16 evenly spaced 4 KiB
    //    windows across every large tensor (> 64 KiB) in every layer.
    const auto& all_tensors = st.tensors();
    std::vector<std::string> sorted_names;
    sorted_names.reserve(all_tensors.size());
    for (const auto& kv : all_tensors) sorted_names.push_back(kv.first);
    std::sort(sorted_names.begin(), sorted_names.end());
    mix((uint64_t)sorted_names.size());

    std::vector<uint8_t> sample_buf;
    constexpr size_t kFullTensorThresh = 65536u;
    constexpr size_t kWindowBytes = 4096u;
    constexpr int kNumWindows = 16;
    for (const std::string& tname : sorted_names) {
        const auto& ti = all_tensors.at(tname);
        sha.update(tname.data(), tname.size());
        mix(0xFFu);
        sha.update(ti.dtype.data(), ti.dtype.size());
        mix((uint64_t)ti.shape.size());
        for (int64_t dim : ti.shape) mix((uint64_t)dim);
        mix((uint64_t)ti.nbytes);
        if (ti.nbytes == 0) continue;

        const uint8_t* ptr = st.tensor_ptr(tname);
        if (ti.nbytes <= kFullTensorThresh) {
            if (ptr != nullptr) {
                sha.update(ptr, ti.nbytes);
            } else {
                sample_buf.resize(ti.nbytes);
                st.read_slice(tname, 0, sample_buf.data(), ti.nbytes);
                sha.update(sample_buf.data(), ti.nbytes);
            }
        } else {
            const size_t max_off = ti.nbytes - kWindowBytes;
            for (int w = 0; w < kNumWindows; ++w) {
                const size_t off = (max_off * static_cast<size_t>(w)) / static_cast<size_t>(kNumWindows - 1);
                if (ptr != nullptr) {
                    sha.update(ptr + off, kWindowBytes);
                } else {
                    sample_buf.resize(kWindowBytes);
                    st.read_slice(tname, off, sample_buf.data(), kWindowBytes);
                    sha.update(sample_buf.data(), kWindowBytes);
                }
            }
        }
    }
    return sha.finalize_u64();
}

bool Inkling2Model::export_prefix_to_ssd(
    int slot_id, const std::vector<int64_t>& tokens,
    int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id)
{
    if (!ssd_cache.enabled() || num_blocks <= 0 || snap_id < 0 || snap_id >= num_snapshots) return false;
    if ((int)phys_blocks.size() < num_blocks || (int)tokens.size() < num_blocks * kKvBlockSize) return false;
    (void)slot_id;

    CHECK_CUDA(cudaStreamSynchronize(stream));
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    uint32_t n_global = 0, n_local = 0, local_cap = 0;
    for (const auto& vc : caches) {
        if (vc.is_local) { ++n_local; local_cap = (uint32_t)vc.cap; }
        else ++n_global;
    }

    SsdKvPayload payload;
    payload.hdr.num_blocks = (uint32_t)num_blocks;
    payload.hdr.num_global_visits = n_global;
    payload.hdr.num_local_visits = n_local;
    payload.hdr.kv_dim = (uint32_t)kv_dim;
    payload.hdr.num_kv_heads = (uint32_t)cfg.num_key_value_heads;
    payload.hdr.hidden_size = (uint32_t)D;
    payload.hdr.local_cap = local_cap;
    const bool use_local_fp8 = local_kv_fp8;
    const bool use_int4 = kv_int4;
    uint32_t flags = 0u;
    if (use_local_fp8) flags |= kSsdKvFlagLocalFp8;
    if (use_int4) flags |= kSsdKvFlagGlobalInt4Bms;
    payload.hdr.flags = flags;
    payload.tokens.assign(tokens.begin(), tokens.begin() + (size_t)num_blocks * kKvBlockSize);

    const size_t blk_kv_bytes = (size_t)kKvBlockSize * kv_dim * sizeof(uint8_t);
    const size_t blk_sc_bytes = (size_t)kKvBlockSize * cfg.num_key_value_heads * sizeof(float);
    // SealKV INT4+BMS per-block layout (byte-identical to the Metal backend):
    //   k_i4, v_i4, k_sc, v_sc, k_mu, v_mu, k_mu_sc, v_mu_sc
    const size_t blk_i4_bytes = (size_t)kKvBlockSize * (size_t)(kv_dim / 2);
    const size_t blk_sc4_bytes = (size_t)kKvBlockSize * (size_t)cfg.num_key_value_heads * sizeof(__half);
    const size_t blk_mu_bytes = (size_t)(kKvBlockSize / 16) * (size_t)(kv_dim / 2);
    const size_t blk_musc_bytes = (size_t)(kKvBlockSize / 16) * (size_t)cfg.num_key_value_heads * sizeof(__half);
    const size_t per_blk_total = use_int4
        ? 2 * (blk_i4_bytes + blk_sc4_bytes + blk_mu_bytes + blk_musc_bytes)
        : 2 * blk_kv_bytes + 2 * blk_sc_bytes;
    payload.global_kv_raw.resize((size_t)n_global * num_blocks * per_blk_total);

    size_t g_off = 0;
    for (const auto& vc : caches) {
        if (vc.is_local) continue;
        if (use_int4) {
            const SealKvPointers& sk = vc.sealkv;
            if (!sk.active()) return false;
            auto d2h = [&](const void* base, size_t blk_bytes, size_t blk_idx) {
                CHECK_CUDA(cudaMemcpy(payload.global_kv_raw.data() + g_off,
                                      static_cast<const uint8_t*>(base) + blk_idx * blk_bytes,
                                      blk_bytes, cudaMemcpyDeviceToHost));
                g_off += blk_bytes;
            };
            for (int b = 0; b < num_blocks; ++b) {
                size_t pb = (size_t)phys_blocks[b];
                d2h(sk.k_cache, blk_i4_bytes, pb);
                d2h(sk.v_cache, blk_i4_bytes, pb);
                d2h(sk.k_scale, blk_sc4_bytes, pb);
                d2h(sk.v_scale, blk_sc4_bytes, pb);
                d2h(sk.k_mu, blk_mu_bytes, pb);
                d2h(sk.v_mu, blk_mu_bytes, pb);
                d2h(sk.k_mu_scale, blk_musc_bytes, pb);
                d2h(sk.v_mu_scale, blk_musc_bytes, pb);
            }
            continue;
        }
        for (int b = 0; b < num_blocks; ++b) {
            int32_t pb = phys_blocks[b];
            size_t pos_off = (size_t)pb * kKvBlockSize;
            CHECK_CUDA(cudaMemcpy(payload.global_kv_raw.data() + g_off, vc.k_cache_fp8 + pos_off * kv_dim, blk_kv_bytes, cudaMemcpyDeviceToHost));
            g_off += blk_kv_bytes;
            CHECK_CUDA(cudaMemcpy(payload.global_kv_raw.data() + g_off, vc.v_cache_fp8 + pos_off * kv_dim, blk_kv_bytes, cudaMemcpyDeviceToHost));
            g_off += blk_kv_bytes;
            CHECK_CUDA(cudaMemcpy(payload.global_kv_raw.data() + g_off, vc.k_scale_fp8 + pos_off * cfg.num_key_value_heads, blk_sc_bytes, cudaMemcpyDeviceToHost));
            g_off += blk_sc_bytes;
            CHECK_CUDA(cudaMemcpy(payload.global_kv_raw.data() + g_off, vc.v_scale_fp8 + pos_off * cfg.num_key_value_heads, blk_sc_bytes, cudaMemcpyDeviceToHost));
            g_off += blk_sc_bytes;
        }
    }

    const size_t conv_kv_bytes = (size_t)3 * kv_dim * sizeof(__nv_bfloat16);
    const size_t conv_d_bytes = (size_t)3 * D * sizeof(__nv_bfloat16);
    size_t snap_bytes = 0;
    for (const auto& vc : caches) {
        if (vc.is_local) {
            if (vc.local_k_prefill_snap_fp8 != nullptr) {
                snap_bytes += 2 * (size_t)vc.cap * kv_dim * sizeof(uint8_t)
                            + 2 * (size_t)vc.cap * cfg.num_key_value_heads * sizeof(float);
            } else {
                snap_bytes += 2 * (size_t)vc.cap * kv_dim * sizeof(__nv_bfloat16);
            }
        }
        snap_bytes += 2 * conv_kv_bytes + 2 * conv_d_bytes;
    }
    payload.local_snap_raw.resize(snap_bytes);
    size_t l_off = 0;
    const int nkv = cfg.num_key_value_heads;
    auto d2h_snap = [&](const void* src, size_t bytes) {
        // cudaMemcpyDefault: the snapshot may live in VRAM or in the pinned host tier.
        CHECK_CUDA(cudaMemcpy(payload.local_snap_raw.data() + l_off, src, bytes, cudaMemcpyDefault));
        l_off += bytes;
    };
    for (const auto& vc : caches) {
        if (vc.is_local) {
            const size_t kv_elems = (size_t)vc.cap * kv_dim;
            const size_t sc_elems = (size_t)vc.cap * nkv;
            if (vc.local_k_prefill_snap_fp8 != nullptr) {
                d2h_snap(split_snapshot_ptr(vc.local_k_prefill_snap_fp8, vc.local_k_prefill_snap_fp8_h, snap_id, snapshots_in_vram, kv_elems), kv_elems * sizeof(uint8_t));
                d2h_snap(split_snapshot_ptr(vc.local_v_prefill_snap_fp8, vc.local_v_prefill_snap_fp8_h, snap_id, snapshots_in_vram, kv_elems), kv_elems * sizeof(uint8_t));
                d2h_snap(split_snapshot_ptr(vc.local_k_sc_prefill_snap, vc.local_k_sc_prefill_snap_h, snap_id, snapshots_in_vram, sc_elems), sc_elems * sizeof(float));
                d2h_snap(split_snapshot_ptr(vc.local_v_sc_prefill_snap, vc.local_v_sc_prefill_snap_h, snap_id, snapshots_in_vram, sc_elems), sc_elems * sizeof(float));
            } else {
                d2h_snap(split_snapshot_ptr(vc.local_k_prefill_snap, vc.local_k_prefill_snap_h, snap_id, snapshots_in_vram, kv_elems), kv_elems * sizeof(__nv_bfloat16));
                d2h_snap(split_snapshot_ptr(vc.local_v_prefill_snap, vc.local_v_prefill_snap_h, snap_id, snapshots_in_vram, kv_elems), kv_elems * sizeof(__nv_bfloat16));
            }
        }
        d2h_snap(split_snapshot_ptr(vc.k_conv_prefill_snap, vc.k_conv_prefill_snap_h, snap_id, snapshots_in_vram, (size_t)3 * kv_dim), conv_kv_bytes);
        d2h_snap(split_snapshot_ptr(vc.v_conv_prefill_snap, vc.v_conv_prefill_snap_h, snap_id, snapshots_in_vram, (size_t)3 * kv_dim), conv_kv_bytes);
        d2h_snap(split_snapshot_ptr(vc.attn_conv_prefill_snap, vc.attn_conv_prefill_snap_h, snap_id, snapshots_in_vram, (size_t)3 * D), conv_d_bytes);
        d2h_snap(split_snapshot_ptr(vc.mlp_conv_prefill_snap, vc.mlp_conv_prefill_snap_h, snap_id, snapshots_in_vram, (size_t)3 * D), conv_d_bytes);
    }

    return ssd_cache.save(std::move(payload));
}

bool Inkling2Model::import_prefix_from_ssd(
    const std::vector<int64_t>& prompt_tokens,
    RadixPrefixCache& pcache, PrefixMatch& out_match)
{
    if (!ssd_cache.enabled() || num_snapshots <= 0) return false;
    SsdKvPayload payload;
    if (!ssd_cache.load_longest_match(prompt_tokens, payload)) return false;

    const bool want_local_fp8 = local_kv_fp8;
    const bool got_local_fp8 = (payload.hdr.flags & kSsdKvFlagLocalFp8) != 0;
    if (want_local_fp8 != got_local_fp8) return false;
    const bool want_int4 = kv_int4;
    const bool got_int4 = (payload.hdr.flags & kSsdKvFlagGlobalInt4Bms) != 0;
    if (want_int4 != got_int4) return false;
    if ((payload.hdr.flags & ~(kSsdKvFlagLocalFp8 | kSsdKvFlagGlobalInt4Bms)) != 0u) return false;

    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    int num_blocks = (int)payload.hdr.num_blocks;
    if (num_blocks <= 0 || (int)payload.hdr.kv_dim != kv_dim ||
        (int)payload.hdr.num_kv_heads != cfg.num_key_value_heads ||
        (int)payload.hdr.hidden_size != D) return false;
    uint32_t expected_global = 0, expected_local = 0, local_cap = 0;
    const size_t blk_kv_bytes = (size_t)kKvBlockSize * kv_dim * sizeof(uint8_t);
    const size_t blk_sc_bytes = (size_t)kKvBlockSize * cfg.num_key_value_heads * sizeof(float);
    const size_t blk_i4_bytes = (size_t)kKvBlockSize * (size_t)(kv_dim / 2);
    const size_t blk_sc4_bytes = (size_t)kKvBlockSize * (size_t)cfg.num_key_value_heads * sizeof(__half);
    const size_t blk_mu_bytes = (size_t)(kKvBlockSize / 16) * (size_t)(kv_dim / 2);
    const size_t blk_musc_bytes = (size_t)(kKvBlockSize / 16) * (size_t)cfg.num_key_value_heads * sizeof(__half);
    const size_t per_blk_global = want_int4
        ? 2 * (blk_i4_bytes + blk_sc4_bytes + blk_mu_bytes + blk_musc_bytes)
        : 2 * blk_kv_bytes + 2 * blk_sc_bytes;
    const size_t conv_kv_bytes = (size_t)3 * kv_dim * sizeof(__nv_bfloat16);
    const size_t conv_d_bytes = (size_t)3 * D * sizeof(__nv_bfloat16);
    size_t expected_local_bytes = 0;
    for (const auto& vc : caches) {
        if (vc.is_local) {
            ++expected_local;
            local_cap = (uint32_t)vc.cap;
            if (vc.local_k_prefill_snap_fp8 != nullptr) {
                expected_local_bytes += 2 * (size_t)vc.cap * kv_dim * sizeof(uint8_t)
                                      + 2 * (size_t)vc.cap * cfg.num_key_value_heads * sizeof(float);
            } else {
                expected_local_bytes += 2 * (size_t)vc.cap * kv_dim * sizeof(__nv_bfloat16);
            }
        } else {
            ++expected_global;
            if (want_int4 && !vc.sealkv.active()) return false;
        }
        expected_local_bytes += 2 * conv_kv_bytes + 2 * conv_d_bytes;
    }
    const size_t expected_global_bytes =
        (size_t)expected_global * (size_t)num_blocks * per_blk_global;
    if (payload.hdr.local_cap != local_cap ||
        payload.hdr.num_global_visits != expected_global ||
        payload.hdr.num_local_visits != expected_local ||
        payload.global_kv_raw.size() != expected_global_bytes ||
        payload.local_snap_raw.size() != expected_local_bytes) {
        return false;
    }

    std::vector<int32_t> blocks;
    blocks.reserve((size_t)num_blocks);
    for (int b = 0; b < num_blocks; ++b) {
        int32_t blk = pcache.alloc_block();
        if (blk < 0) {
            pcache.release_slot_blocks(blocks);
            return false;
        }
        blocks.push_back(blk);
    }
    int32_t sid = pcache.alloc_snapshot();
    if (sid < 0) {
        pcache.release_slot_blocks(blocks);
        return false;
    }

    size_t g_off = 0;
    for (auto& vc : caches) {
        if (vc.is_local) continue;
        if (want_int4) {
            const SealKvPointers& sk = vc.sealkv;
            auto h2d = [&](void* base, size_t blk_bytes, size_t blk_idx) {
                CHECK_CUDA(cudaMemcpyAsync(static_cast<uint8_t*>(base) + blk_idx * blk_bytes,
                                           payload.global_kv_raw.data() + g_off,
                                           blk_bytes, cudaMemcpyHostToDevice, stream));
                g_off += blk_bytes;
            };
            for (int b = 0; b < num_blocks; ++b) {
                size_t pb = (size_t)blocks[b];
                h2d(sk.k_cache, blk_i4_bytes, pb);
                h2d(sk.v_cache, blk_i4_bytes, pb);
                h2d(sk.k_scale, blk_sc4_bytes, pb);
                h2d(sk.v_scale, blk_sc4_bytes, pb);
                h2d(sk.k_mu, blk_mu_bytes, pb);
                h2d(sk.v_mu, blk_mu_bytes, pb);
                h2d(sk.k_mu_scale, blk_musc_bytes, pb);
                h2d(sk.v_mu_scale, blk_musc_bytes, pb);
            }
            continue;
        }
        for (int b = 0; b < num_blocks; ++b) {
            int32_t pb = blocks[b];
            size_t pos_off = (size_t)pb * kKvBlockSize;
            CHECK_CUDA(cudaMemcpyAsync(vc.k_cache_fp8 + pos_off * kv_dim, payload.global_kv_raw.data() + g_off, blk_kv_bytes, cudaMemcpyHostToDevice, stream));
            g_off += blk_kv_bytes;
            CHECK_CUDA(cudaMemcpyAsync(vc.v_cache_fp8 + pos_off * kv_dim, payload.global_kv_raw.data() + g_off, blk_kv_bytes, cudaMemcpyHostToDevice, stream));
            g_off += blk_kv_bytes;
            CHECK_CUDA(cudaMemcpyAsync(vc.k_scale_fp8 + pos_off * cfg.num_key_value_heads, payload.global_kv_raw.data() + g_off, blk_sc_bytes, cudaMemcpyHostToDevice, stream));
            g_off += blk_sc_bytes;
            CHECK_CUDA(cudaMemcpyAsync(vc.v_scale_fp8 + pos_off * cfg.num_key_value_heads, payload.global_kv_raw.data() + g_off, blk_sc_bytes, cudaMemcpyHostToDevice, stream));
            g_off += blk_sc_bytes;
        }
    }

    size_t l_off = 0;
    const int nkv = cfg.num_key_value_heads;
    auto h2d_snap = [&](void* dst, size_t bytes) {
        // cudaMemcpyDefault: the snapshot may live in VRAM or in the pinned host tier.
        CHECK_CUDA(cudaMemcpyAsync(dst, payload.local_snap_raw.data() + l_off, bytes, cudaMemcpyDefault, stream));
        l_off += bytes;
    };
    for (auto& vc : caches) {
        if (vc.is_local) {
            const size_t kv_elems = (size_t)vc.cap * kv_dim;
            const size_t sc_elems = (size_t)vc.cap * nkv;
            if (vc.local_k_prefill_snap_fp8 != nullptr) {
                h2d_snap(split_snapshot_ptr(vc.local_k_prefill_snap_fp8, vc.local_k_prefill_snap_fp8_h, sid, snapshots_in_vram, kv_elems), kv_elems * sizeof(uint8_t));
                h2d_snap(split_snapshot_ptr(vc.local_v_prefill_snap_fp8, vc.local_v_prefill_snap_fp8_h, sid, snapshots_in_vram, kv_elems), kv_elems * sizeof(uint8_t));
                h2d_snap(split_snapshot_ptr(vc.local_k_sc_prefill_snap, vc.local_k_sc_prefill_snap_h, sid, snapshots_in_vram, sc_elems), sc_elems * sizeof(float));
                h2d_snap(split_snapshot_ptr(vc.local_v_sc_prefill_snap, vc.local_v_sc_prefill_snap_h, sid, snapshots_in_vram, sc_elems), sc_elems * sizeof(float));
            } else {
                h2d_snap(split_snapshot_ptr(vc.local_k_prefill_snap, vc.local_k_prefill_snap_h, sid, snapshots_in_vram, kv_elems), kv_elems * sizeof(__nv_bfloat16));
                h2d_snap(split_snapshot_ptr(vc.local_v_prefill_snap, vc.local_v_prefill_snap_h, sid, snapshots_in_vram, kv_elems), kv_elems * sizeof(__nv_bfloat16));
            }
        }
        h2d_snap(split_snapshot_ptr(vc.k_conv_prefill_snap, vc.k_conv_prefill_snap_h, sid, snapshots_in_vram, (size_t)3 * kv_dim), conv_kv_bytes);
        h2d_snap(split_snapshot_ptr(vc.v_conv_prefill_snap, vc.v_conv_prefill_snap_h, sid, snapshots_in_vram, (size_t)3 * kv_dim), conv_kv_bytes);
        h2d_snap(split_snapshot_ptr(vc.attn_conv_prefill_snap, vc.attn_conv_prefill_snap_h, sid, snapshots_in_vram, (size_t)3 * D), conv_d_bytes);
        h2d_snap(split_snapshot_ptr(vc.mlp_conv_prefill_snap, vc.mlp_conv_prefill_snap_h, sid, snapshots_in_vram, (size_t)3 * D), conv_d_bytes);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    pcache.publish_prefix(payload.tokens, num_blocks, blocks, sid);
    pcache.release_slot_blocks(blocks);
    out_match = pcache.acquire_prefix(prompt_tokens);
    fprintf(stderr, "[warpgrid-ssd] Rehydrated %d cached prefix tokens (%d blocks) from NVMe SSD!\n",
            out_match.hit_tokens, num_blocks);
    return out_match.hit_tokens > 0;
}

void Inkling2Model::reset_cache(int slot_id) {
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ResetCache;
        c.slot_id = slot_id;
        tp_comm.ctrl.broadcast_cmd(c, {}, {}, {});
    }
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (auto& vc : caches) {
        CHECK_CUDA(cudaMemsetAsync(vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim, 0, 3 * kv_dim * sizeof(__nv_bfloat16), stream));
        CHECK_CUDA(cudaMemsetAsync(vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim, 0, 3 * kv_dim * sizeof(__nv_bfloat16), stream));
        CHECK_CUDA(cudaMemsetAsync(vc.attn_conv_state + (int64_t)slot_id * 3 * cfg.hidden_size, 0, 3 * cfg.hidden_size * sizeof(__nv_bfloat16), stream));
        CHECK_CUDA(cudaMemsetAsync(vc.mlp_conv_state + (int64_t)slot_id * 3 * cfg.hidden_size, 0, 3 * cfg.hidden_size * sizeof(__nv_bfloat16), stream));
    }
}

void Inkling2Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (snap_id < 0 || snap_id >= num_snapshots) return;
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::SaveSnapshot;
        c.slot_id = slot_id;
        c.extra = snap_id;
        tp_comm.ctrl.broadcast_cmd(c, {}, {}, {});
    }
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    const int nkv = cfg.num_key_value_heads;
    // cudaMemcpyDefault: snapshot ids >= snapshots_in_vram live in pinned host RAM (async DMA on `stream`).
    auto cp = [&](void* dst, const void* src, size_t bytes) {
        CHECK_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream));
    };
    for (auto& vc : caches) {
        if (vc.is_local) {
            const size_t kv_elems = (size_t)vc.cap * kv_dim;
            const size_t sc_elems = (size_t)vc.cap * nkv;
            if (vc.k_cache_fp8) {
                cp(split_snapshot_ptr(vc.local_k_prefill_snap_fp8, vc.local_k_prefill_snap_fp8_h, snap_id, snapshots_in_vram, kv_elems), vc.k_cache_fp8 + (int64_t)slot_id * kv_elems, kv_elems * sizeof(uint8_t));
                cp(split_snapshot_ptr(vc.local_v_prefill_snap_fp8, vc.local_v_prefill_snap_fp8_h, snap_id, snapshots_in_vram, kv_elems), vc.v_cache_fp8 + (int64_t)slot_id * kv_elems, kv_elems * sizeof(uint8_t));
                cp(split_snapshot_ptr(vc.local_k_sc_prefill_snap, vc.local_k_sc_prefill_snap_h, snap_id, snapshots_in_vram, sc_elems), vc.k_scale_fp8 + (int64_t)slot_id * sc_elems, sc_elems * sizeof(float));
                cp(split_snapshot_ptr(vc.local_v_sc_prefill_snap, vc.local_v_sc_prefill_snap_h, snap_id, snapshots_in_vram, sc_elems), vc.v_scale_fp8 + (int64_t)slot_id * sc_elems, sc_elems * sizeof(float));
            } else {
                cp(split_snapshot_ptr(vc.local_k_prefill_snap, vc.local_k_prefill_snap_h, snap_id, snapshots_in_vram, kv_elems), vc.k_cache + (int64_t)slot_id * kv_elems, kv_elems * sizeof(__nv_bfloat16));
                cp(split_snapshot_ptr(vc.local_v_prefill_snap, vc.local_v_prefill_snap_h, snap_id, snapshots_in_vram, kv_elems), vc.v_cache + (int64_t)slot_id * kv_elems, kv_elems * sizeof(__nv_bfloat16));
            }
        }
        const size_t ck = (size_t)3 * kv_dim;
        const size_t cd = (size_t)3 * D;
        cp(split_snapshot_ptr(vc.k_conv_prefill_snap, vc.k_conv_prefill_snap_h, snap_id, snapshots_in_vram, ck), vc.k_conv_state + (int64_t)slot_id * ck, ck * sizeof(__nv_bfloat16));
        cp(split_snapshot_ptr(vc.v_conv_prefill_snap, vc.v_conv_prefill_snap_h, snap_id, snapshots_in_vram, ck), vc.v_conv_state + (int64_t)slot_id * ck, ck * sizeof(__nv_bfloat16));
        cp(split_snapshot_ptr(vc.attn_conv_prefill_snap, vc.attn_conv_prefill_snap_h, snap_id, snapshots_in_vram, cd), vc.attn_conv_state + (int64_t)slot_id * cd, cd * sizeof(__nv_bfloat16));
        cp(split_snapshot_ptr(vc.mlp_conv_prefill_snap, vc.mlp_conv_prefill_snap_h, snap_id, snapshots_in_vram, cd), vc.mlp_conv_state + (int64_t)slot_id * cd, cd * sizeof(__nv_bfloat16));
    }
    dspark.save_df2_snapshot(slot_id, snap_id, stream);
}

void Inkling2Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (snap_id < 0 || snap_id >= num_snapshots) return;
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::RestoreSnapshot;
        c.slot_id = slot_id;
        c.extra = snap_id;
        tp_comm.ctrl.broadcast_cmd(c, {}, {}, {});
    }
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int D = cfg.hidden_size;
    const int nkv = cfg.num_key_value_heads;
    // cudaMemcpyDefault: snapshot ids >= snapshots_in_vram live in pinned host RAM (async DMA on `stream`).
    auto cp = [&](void* dst, const void* src, size_t bytes) {
        CHECK_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream));
    };
    for (auto& vc : caches) {
        if (vc.is_local) {
            const size_t kv_elems = (size_t)vc.cap * kv_dim;
            const size_t sc_elems = (size_t)vc.cap * nkv;
            if (vc.k_cache_fp8) {
                cp(vc.k_cache_fp8 + (int64_t)slot_id * kv_elems, split_snapshot_ptr(vc.local_k_prefill_snap_fp8, vc.local_k_prefill_snap_fp8_h, snap_id, snapshots_in_vram, kv_elems), kv_elems * sizeof(uint8_t));
                cp(vc.v_cache_fp8 + (int64_t)slot_id * kv_elems, split_snapshot_ptr(vc.local_v_prefill_snap_fp8, vc.local_v_prefill_snap_fp8_h, snap_id, snapshots_in_vram, kv_elems), kv_elems * sizeof(uint8_t));
                cp(vc.k_scale_fp8 + (int64_t)slot_id * sc_elems, split_snapshot_ptr(vc.local_k_sc_prefill_snap, vc.local_k_sc_prefill_snap_h, snap_id, snapshots_in_vram, sc_elems), sc_elems * sizeof(float));
                cp(vc.v_scale_fp8 + (int64_t)slot_id * sc_elems, split_snapshot_ptr(vc.local_v_sc_prefill_snap, vc.local_v_sc_prefill_snap_h, snap_id, snapshots_in_vram, sc_elems), sc_elems * sizeof(float));
            } else {
                cp(vc.k_cache + (int64_t)slot_id * kv_elems, split_snapshot_ptr(vc.local_k_prefill_snap, vc.local_k_prefill_snap_h, snap_id, snapshots_in_vram, kv_elems), kv_elems * sizeof(__nv_bfloat16));
                cp(vc.v_cache + (int64_t)slot_id * kv_elems, split_snapshot_ptr(vc.local_v_prefill_snap, vc.local_v_prefill_snap_h, snap_id, snapshots_in_vram, kv_elems), kv_elems * sizeof(__nv_bfloat16));
            }
        }
        const size_t ck = (size_t)3 * kv_dim;
        const size_t cd = (size_t)3 * D;
        cp(vc.k_conv_state + (int64_t)slot_id * ck, split_snapshot_ptr(vc.k_conv_prefill_snap, vc.k_conv_prefill_snap_h, snap_id, snapshots_in_vram, ck), ck * sizeof(__nv_bfloat16));
        cp(vc.v_conv_state + (int64_t)slot_id * ck, split_snapshot_ptr(vc.v_conv_prefill_snap, vc.v_conv_prefill_snap_h, snap_id, snapshots_in_vram, ck), ck * sizeof(__nv_bfloat16));
        cp(vc.attn_conv_state + (int64_t)slot_id * cd, split_snapshot_ptr(vc.attn_conv_prefill_snap, vc.attn_conv_prefill_snap_h, snap_id, snapshots_in_vram, cd), cd * sizeof(__nv_bfloat16));
        cp(vc.mlp_conv_state + (int64_t)slot_id * cd, split_snapshot_ptr(vc.mlp_conv_prefill_snap, vc.mlp_conv_prefill_snap_h, snap_id, snapshots_in_vram, cd), cd * sizeof(__nv_bfloat16));
    }
    dspark.restore_df2_snapshot(slot_id, snap_id, stream);
}

void Inkling2Model::save_prefill_snapshot(int slot_id) {
    save_boundary_snapshot(slot_id, slot_id);
}

void Inkling2Model::restore_prefill_snapshot(int slot_id) {
    restore_boundary_snapshot(slot_id, slot_id);
}

void Inkling2Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= max_slots || num_blocks <= 0) return;
    int n = std::min(num_blocks, max_blocks_per_seq);
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::SetBlockTable;
        c.slot_id = slot_id;
        c.T = n;
        tp_comm.ctrl.broadcast_cmd(c, std::vector<int32_t>(blocks, blocks + n), {}, {});
    }
    CHECK_CUDA(cudaMemcpyAsync(d_block_tables + (int64_t)slot_id * max_blocks_per_seq,
                               blocks, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

void Inkling2Model::linear_bf16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N, int K)
{
    if (use_bf16_gemv && (K & 7) == 0) {
        if (M == 1) {
            launch_bf16_gemv(X, W, Y, nullptr, N, K, stream);
            return;
        }
        if (M >= 2 && M <= 8) {
            if (M == 8 && N <= 128) {
                // cuBLAS is 2x faster than small_gemm for N=64, M=8 (0.0083ms vs 0.0164ms)
            } else {
                launch_bf16_small_gemm(X, W, Y, nullptr, M, N, K, stream);
                return;
            }
        }
    }
    // Row-major Y[M, N] = X[M, K] @ W[N, K]^T
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Model::linear_dense_bf16_or_fp8(
    const __nv_bfloat16* X, const __nv_bfloat16* W_bf16,
    const uint8_t* W_fp8, const float* W_sc,
    __nv_bfloat16* Y, int M, int N, int K)
{
    if (W_bf16 != nullptr) {
        linear_bf16(X, W_bf16, Y, M, N, K);
        return;
    }
    launch_dequant_fp8_rowwise_to_bf16(W_fp8, W_sc, d_dense_dequant_ws, N, K, stream);
    linear_bf16(X, d_dense_dequant_ws, Y, M, N, K);
}

void Inkling2Model::linear_unembed_to_fp32(const __nv_bfloat16* X, float* Y_fp32, int M) {
    int D = cfg.hidden_size;
    if (unembed_w_local != nullptr) {
        linear_bf16_to_fp32(X, unembed_w_local, Y_fp32, M, vocab_local, D);
        return;
    }
    for (int off = 0; off < M; off += 8) {
        int ch = std::min(8, M - off);
        launch_fp8_small_gemm(X + (int64_t)off * D, unembed_fp8, unembed_sc, nullptr,
                              Y_fp32 + (int64_t)off * vocab_local, ch, vocab_local, D, stream);
    }
}

void Inkling2Model::linear_bf16_to_fp32(
    const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int K)
{
    if (use_bf16_gemv && (K & 7) == 0) {
        if (M == 1) {
            launch_bf16_gemv(X, W, nullptr, Y, N, K, stream);
            return;
        }
        if (M >= 2 && M <= 8) {
            launch_bf16_small_gemm(X, W, nullptr, Y, M, N, K, stream);
            return;
        }
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Model::run_controller(
    const LayerWeights& lw, int s, const float* dest, const float* msg,
    const __nv_bfloat16* norm_w, __nv_bfloat16* out, int T)
{
    int D = cfg.hidden_size;
    int r = cfg.loop_gate_rank;
    if (T <= 8 && (D & 3) == 0) {
        launch_controller_single_small_t(
            dest, msg, lw.ctrl_down[s], lw.ctrl_gain[s], lw.ctrl_forget[s],
            norm_w, d_ctrl_h, d_ctrl_gain, out, T, D, r, cfg.rms_norm_eps, stream);
    } else if (T > 8 && r == 64 && (D & 15) == 0 && (D >> 3) <= 12 * 32) {
        launch_ctrl_pair_rms_down_tc(dest, msg, lw.ctrl_down[s], d_ctrl_h, T, D, r, 1e-6f, stream);
        launch_ctrl_up_blend_rmsnorm_tc(d_ctrl_h, lw.ctrl_gain[s], lw.ctrl_forget[s],
                                        dest, msg, norm_w, out, T, D, r, cfg.rms_norm_eps, stream);
    } else {
        launch_pair_rms_norm(dest, msg, d_pair, T, D, 1e-6f, stream);
        linear_bf16(d_pair, lw.ctrl_down[s], d_ctrl_h, T, r, 2 * D);
        if (T > 8) {
            linear_bf16_to_fp32(d_ctrl_h, lw.ctrl_gain[s], d_ctrl_gain, T, D, r);
            linear_bf16_to_fp32(d_ctrl_h, lw.ctrl_forget[s], d_ctrl_forget, T, D, r);
            launch_ctrl_blend_rmsnorm(d_ctrl_gain, d_ctrl_forget, dest, msg, norm_w, out, T, D, cfg.rms_norm_eps, stream);
        } else {
            launch_fused_ctrl_blend_rmsnorm(d_ctrl_h, lw.ctrl_gain[s], lw.ctrl_forget[s],
                                            dest, msg, norm_w, out, T, D, r, cfg.rms_norm_eps, stream, d_ctrl_gain);
        }
    }
}

void Inkling2Model::linear_nvfp4_lt(
    const uint8_t* X_fp4, const uint8_t* X_scale,
    const uint8_t* W_fp4, const uint8_t* W_scale,
    __nv_bfloat16* Y_bf16, int M_pad, int N, int K, float alpha, int stream_idx)
{
    cublasLtMatmulDesc_t desc = (stream_idx >= 0) ? moe_fp4_desc[stream_idx] : fp4_op_desc;
    cudaStream_t st_exec = (stream_idx >= 0) ? moe_streams[stream_idx] : stream;
    void* ws = (stream_idx >= 0) ? d_moe_lt_ws[stream_idx] : d_lt_workspace;
    size_t ws_bytes = (stream_idx >= 0) ? moe_lt_ws_bytes : lt_workspace_bytes;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_scale, sizeof(W_scale)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &X_scale, sizeof(X_scale)));

    uint64_t key = ((uint64_t)M_pad << 32) | ((uint64_t)N << 16) | (uint64_t)K;
    auto it = fp4_plan_cache.find(key);
    if (it == fp4_plan_cache.end()) {
        Fp4Plan plan;
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutA, CUDA_R_4F_E2M1, K, N, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutB, CUDA_R_4F_E2M1, K, M_pad, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutD, CUDA_R_16BF, N, M_pad, N));
        cublasLtMatmulPreference_t pref;
        CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
        CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &moe_lt_ws_bytes, sizeof(moe_lt_ws_bytes)));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(cublas_lt, desc, plan.layoutA, plan.layoutB, plan.layoutD, plan.layoutD, pref, 1, &heur, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.layoutA);
            cublasLtMatrixLayoutDestroy(plan.layoutB);
            cublasLtMatrixLayoutDestroy(plan.layoutD);
            throw std::runtime_error("cuBLASLt NVFP4: no heuristic found");
        }
        plan.algo = heur.algo;
        it = fp4_plan_cache.emplace(key, plan).first;
    }

    const Fp4Plan& plan = it->second;
    float beta = 0.0f;
    CHECK_CUBLAS(cublasLtMatmul(
        cublas_lt, desc, &alpha,
        W_fp4, plan.layoutA, X_fp4, plan.layoutB,
        &beta, Y_bf16, plan.layoutD, Y_bf16, plan.layoutD,
        &plan.algo, ws, ws_bytes, st_exec));
}

void Inkling2Model::linear_mxfp8_lt(
    const uint8_t* X_fp8, const uint8_t* X_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    __nv_bfloat16* Y_bf16, int M_pad, int N, int K, int stream_idx)
{
    cublasLtMatmulDesc_t desc = moe_mxfp8_desc[stream_idx];
    cudaStream_t st_exec = moe_streams[stream_idx];
    void* ws = d_moe_lt_ws[stream_idx];
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_scale, sizeof(W_scale)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &X_scale, sizeof(X_scale)));

    uint64_t key = ((uint64_t)M_pad << 32) | ((uint64_t)N << 16) | (uint64_t)K;
    auto it = mxfp8_plan_cache.find(key);
    if (it == mxfp8_plan_cache.end()) {
        Fp4Plan plan;
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutA, CUDA_R_8F_E4M3, K, N, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutB, CUDA_R_8F_E4M3, K, M_pad, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutD, CUDA_R_16BF, N, M_pad, N));
        cublasLtMatmulPreference_t pref;
        CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
        CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &moe_lt_ws_bytes, sizeof(moe_lt_ws_bytes)));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(cublas_lt, desc, plan.layoutA, plan.layoutB, plan.layoutD, plan.layoutD, pref, 1, &heur, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.layoutA);
            cublasLtMatrixLayoutDestroy(plan.layoutB);
            cublasLtMatrixLayoutDestroy(plan.layoutD);
            throw std::runtime_error("cuBLASLt MXFP8: no heuristic found");
        }
        plan.algo = heur.algo;
        it = mxfp8_plan_cache.emplace(key, plan).first;
    }

    const Fp4Plan& plan = it->second;
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasLtMatmul(
        cublas_lt, desc, &alpha,
        W_fp8, plan.layoutA, X_fp8, plan.layoutB,
        &beta, Y_bf16, plan.layoutD, Y_bf16, plan.layoutD,
        &plan.algo, ws, moe_lt_ws_bytes, st_exec));
}

void Inkling2Model::linear_dense_mxfp8(
    const __nv_bfloat16* X, const uint8_t* W_fp8, const uint8_t* W_scale,
    __nv_bfloat16* Y_bf16, int M, int N, int K, bool reuse_quant_x)
{
    int M_pad = ((M + 15) / 16) * 16;
    if (!reuse_quant_x) {
        launch_quantize_bf16_to_mxfp8(X, d_dense_x_fp8, d_dense_x_sc, M, M_pad, K, stream);
    }
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(dense_mxfp8_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_scale, sizeof(W_scale)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(dense_mxfp8_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_dense_x_sc, sizeof(d_dense_x_sc)));

    uint64_t key = ((uint64_t)M_pad << 32) | ((uint64_t)N << 16) | (uint64_t)K;
    auto it = mxfp8_plan_cache.find(key);
    if (it == mxfp8_plan_cache.end()) {
        Fp4Plan plan;
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutA, CUDA_R_8F_E4M3, K, N, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutB, CUDA_R_8F_E4M3, K, M_pad, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutD, CUDA_R_16BF, N, M_pad, N));
        cublasLtMatmulPreference_t pref;
        CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
        CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_workspace_bytes, sizeof(lt_workspace_bytes)));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(cublas_lt, dense_mxfp8_desc, plan.layoutA, plan.layoutB, plan.layoutD, plan.layoutD, pref, 1, &heur, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.layoutA);
            cublasLtMatrixLayoutDestroy(plan.layoutB);
            cublasLtMatrixLayoutDestroy(plan.layoutD);
            throw std::runtime_error("cuBLASLt dense MXFP8: no heuristic found");
        }
        plan.algo = heur.algo;
        it = mxfp8_plan_cache.emplace(key, plan).first;
    }

    const Fp4Plan& plan = it->second;
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasLtMatmul(
        cublas_lt, dense_mxfp8_desc, &alpha,
        W_fp8, plan.layoutA, d_dense_x_fp8, plan.layoutB,
        &beta, Y_bf16, plan.layoutD, Y_bf16, plan.layoutD,
        &plan.algo, d_lt_workspace, lt_workspace_bytes, stream));
}

void Inkling2Model::run_moe_grouped_prefill(
    const LayerWeights& lw, const __nv_bfloat16* x, __nv_bfloat16* out, int T)
{
    int D = cfg.hidden_size;
    int inter = cfg.intermediate_size;
    int E = cfg.n_routed_experts;
    int K = cfg.num_experts_per_tok;

    static const bool disable_fused_tc = (getenv("WARPGRID_MOE_NO_FUSED_TC") != nullptr && atoi(getenv("WARPGRID_MOE_NO_FUSED_TC")) != 0);
    static const int bm16_min_t = (getenv("WARPGRID_MOE_BM16_MIN_T") != nullptr) ? atoi(getenv("WARPGRID_MOE_BM16_MIN_T")) : 16;
    if (has_blackwell_tc && !lw.is_q3 && !lw.is_q2 && !disable_fused_tc && T >= bm16_min_t && E <= 128 && (D % 128) == 0 && (inter % 64) == 0) {
        uint8_t* act_q = reinterpret_cast<uint8_t*>(d_moe_act_bf16);
        uint8_t* act_sc = act_q + (size_t)T * K * inter;
        if (lw.is_mxfp8) {
            launch_moe_fused_tc_mxfp8(
                x, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale,
                lw.w2_weight, lw.w2_scale,
                d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                d_exp_x_fp4, d_exp_x_scale, act_q, act_sc, d_moe_out_fp32, out,
                T, D, inter, E, K, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else {
            launch_moe_fused_tc_nvfp4(
                x, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                d_exp_x_fp4, d_exp_x_scale, act_q, act_sc, d_moe_out_fp32, out,
                T, D, inter, E, K, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        }
        return;
    }

    static const bool force_worklist = (getenv("WARPGRID_MOE_WORKLIST") != nullptr && atoi(getenv("WARPGRID_MOE_WORKLIST")) != 0);
    bool use_worklist = !lw.is_q3 && !lw.is_q2 && (force_worklist || (!lw.is_mxfp8 && T <= 64) || lw.is_mxfp8);
    if (use_worklist && E <= 128 && (D % 32) == 0 && (inter % 32) == 0) {
        if (lw.is_mxfp8) {
            launch_moe_worklist_mxfp8(
                x, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale,
                lw.w2_weight, lw.w2_scale,
                d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                d_moe_act_bf16, d_moe_out_fp32, out,
                T, D, inter, E, K, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else {
            launch_moe_worklist_nvfp4(
                x, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                d_moe_act_bf16, d_moe_out_fp32, out,
                T, D, inter, E, K, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        }
        return;
    }

    size_t tk = (size_t)T * K;
    CHECK_CUDA(cudaMemcpyAsync(h_moe_ids, d_topk_ids, tk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_moe_wts, d_topk_weights, tk * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemsetAsync(d_moe_out_fp32, 0, (size_t)T * D * sizeof(float), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    int counts[128] = {};
    int offsets[129] = {};
    int cur[128] = {};
    for (size_t i = 0; i < tk; ++i) counts[h_moe_ids[i]]++;
    for (int e = 0; e < E; ++e) {
        offsets[e + 1] = offsets[e] + counts[e];
        cur[e] = offsets[e];
    }
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = h_moe_ids[t * K + k];
            int p = cur[e]++;
            h_moe_packed_tok[p] = t;
            h_moe_packed_wt[p] = h_moe_wts[t * K + k];
        }
    }
    CHECK_CUDA(cudaMemcpyAsync(d_exp_tok_idx, h_moe_packed_tok, tk * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_exp_gammas, h_moe_packed_wt, tk * sizeof(float), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaEventRecord(moe_start_ev, stream));
    for (int s = 0; s < active_moe_streams; ++s) {
        CHECK_CUDA(cudaStreamWaitEvent(moe_streams[s], moe_start_ev, 0));
    }

    int active_idx = 0;
    for (int e = 0; e < E; ++e) {
        int M = counts[e];
        if (M == 0) continue;
        int s = active_idx++ % active_moe_streams;
        cudaStream_t st_e = moe_streams[s];
        int off = offsets[e];
        const int32_t* idx_e = d_exp_tok_idx + off;
        const float* wt_e = d_exp_gammas + off;

        if (has_blackwell_tc && !lw.is_q3 && !lw.is_q2 && !lw.is_mxfp8 && M >= 16) {
            int M_pad = ((M + 15) / 16) * 16;
            const uint8_t* w13_e = lw.w13_weight + (size_t)e * (2 * inter) * (D / 2);
            const uint8_t* s13_e = lw.w13_scale_swiz + (size_t)e * (2 * inter) * (D / 16);
            const uint8_t* w2_e  = lw.w2_weight  + (size_t)e * D * (inter / 2);
            const uint8_t* s2_e  = lw.w2_scale_swiz  + (size_t)e * D * (inter / 16);

            launch_gather_quant_nvfp4(x, idx_e, d_exp_x_fp4_s[s], d_exp_x_scale_s[s], M, M_pad, D, st_e);
            linear_nvfp4_lt(d_exp_x_fp4_s[s], d_exp_x_scale_s[s], w13_e, s13_e, d_exp_gu_s[s], M_pad, 2 * inter, D, lw.h_w13_gscale[e], s);
            launch_swiglu_softcap_quant_nvfp4(d_exp_gu_s[s], wt_e, d_exp_act_fp4_s[s], d_exp_act_scale_s[s], M, M_pad, inter,
                                              cfg.mlp_gate_softcap, cfg.mlp_up_softcap, st_e);
            linear_nvfp4_lt(d_exp_act_fp4_s[s], d_exp_act_scale_s[s], w2_e, s2_e, d_exp_down_s[s], M_pad, D, inter, lw.h_w2_gscale[e], s);
            launch_scatter_add_bf16_to_fp32(d_exp_down_s[s], idx_e, d_moe_out_fp32, M, D, st_e);
            continue;
        }
        if (has_blackwell_tc && !lw.is_q3 && !lw.is_q2 && lw.is_mxfp8 && lw.w13_scale_swiz && lw.w2_scale_swiz && M >= 16) {
            int M_pad = ((M + 15) / 16) * 16;
            const uint8_t* w13_e = lw.w13_weight + (size_t)e * (2 * inter) * D;
            const uint8_t* s13_e = lw.w13_scale_swiz + (size_t)e * (2 * inter) * (D / 32);
            const uint8_t* w2_e  = lw.w2_weight  + (size_t)e * D * inter;
            const uint8_t* s2_e  = lw.w2_scale_swiz  + (size_t)e * D * (inter / 32);

            launch_gather_quant_mxfp8(x, idx_e, d_exp_x_fp4_s[s], d_exp_x_scale_s[s], M, M_pad, D, st_e);
            linear_mxfp8_lt(d_exp_x_fp4_s[s], d_exp_x_scale_s[s], w13_e, s13_e, d_exp_gu_s[s], M_pad, 2 * inter, D, s);
            launch_swiglu_softcap_quant_mxfp8(d_exp_gu_s[s], wt_e, d_exp_act_fp4_s[s], d_exp_act_scale_s[s], M, M_pad, inter,
                                              cfg.mlp_gate_softcap, cfg.mlp_up_softcap, st_e);
            linear_mxfp8_lt(d_exp_act_fp4_s[s], d_exp_act_scale_s[s], w2_e, s2_e, d_exp_down_s[s], M_pad, D, inter, s);
            launch_scatter_add_bf16_to_fp32(d_exp_down_s[s], idx_e, d_moe_out_fp32, M, D, st_e);
            continue;
        }

        launch_gather_bf16(x, idx_e, d_exp_x_s[s], M, D, st_e);
        if (lw.is_q3) {
            launch_dequant_q3_matrix(lw.w13_weight, lw.w13_hi, lw.w13_q_scale, lw.w13_q_min, e,
                                     d_exp_w13_bf16_s[s], 2 * inter, D, st_e);
        } else if (lw.is_q2) {
            launch_dequant_q2_matrix(lw.w13_weight, lw.w13_q_scale, lw.w13_q_min, e,
                                     d_exp_w13_bf16_s[s], 2 * inter, D, st_e);
        } else if (lw.is_mxfp8) {
            launch_dequant_mxfp8_matrix(lw.w13_weight, lw.w13_scale, e, d_exp_w13_bf16_s[s], 2 * inter, D, st_e);
        } else {
            launch_dequant_nvfp4_matrix(lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom, e,
                                        d_exp_w13_bf16_s[s], 2 * inter, D, st_e);
        }
        {
            float alpha = 1.0f, beta = 0.0f;
            CHECK_CUBLAS(cublasGemmEx(
                moe_cublas[s], CUBLAS_OP_T, CUBLAS_OP_N,
                2 * inter, M, D, &alpha,
                d_exp_w13_bf16_s[s], CUDA_R_16BF, D,
                d_exp_x_s[s], CUDA_R_16BF, D, &beta,
                d_exp_gu_s[s], CUDA_R_16BF, 2 * inter,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        launch_swiglu_softcap_bf16(d_exp_gu_s[s], wt_e, d_exp_act_s[s], M, inter,
                                   cfg.mlp_gate_softcap, cfg.mlp_up_softcap, st_e);
        if (lw.is_q3) {
            launch_dequant_q3_matrix(lw.w2_weight, lw.w2_hi, lw.w2_q_scale, lw.w2_q_min, e,
                                     d_exp_w2_bf16_s[s], D, inter, st_e);
        } else if (lw.is_q2) {
            launch_dequant_q2_matrix(lw.w2_weight, lw.w2_q_scale, lw.w2_q_min, e,
                                     d_exp_w2_bf16_s[s], D, inter, st_e);
        } else if (lw.is_mxfp8) {
            launch_dequant_mxfp8_matrix(lw.w2_weight, lw.w2_scale, e, d_exp_w2_bf16_s[s], D, inter, st_e);
        } else {
            launch_dequant_nvfp4_matrix(lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom, e,
                                        d_exp_w2_bf16_s[s], D, inter, st_e);
        }
        {
            float alpha = 1.0f, beta = 0.0f;
            CHECK_CUBLAS(cublasGemmEx(
                moe_cublas[s], CUBLAS_OP_T, CUBLAS_OP_N,
                D, M, inter, &alpha,
                d_exp_w2_bf16_s[s], CUDA_R_16BF, inter,
                d_exp_act_s[s], CUDA_R_16BF, inter, &beta,
                d_exp_down_s[s], CUDA_R_16BF, D,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        launch_scatter_add_bf16_to_fp32(d_exp_down_s[s], idx_e, d_moe_out_fp32, M, D, st_e);
    }
    for (int s = 0; s < active_moe_streams; ++s) {
        CHECK_CUDA(cudaEventRecord(moe_done_ev[s], moe_streams[s]));
        CHECK_CUDA(cudaStreamWaitEvent(stream, moe_done_ev[s], 0));
    }
    launch_fp32_to_bf16(d_moe_out_fp32, out, T * D, stream);
}

void Inkling2Model::reset_profile() {
    prof_attn_res_ctrl_ms = prof_dense_proj_ms = prof_attn_sconv_ms = 0.0;
    prof_router_ms = prof_moe_nvfp4_ms = prof_moe_mxfp8_ms = prof_lm_head_ms = 0.0;
    prof_steps = 0;
}

void Inkling2Model::print_profile() const {
    if (prof_steps == 0) return;
    double n = (double)prof_steps;
    double tot = (prof_attn_res_ctrl_ms + prof_dense_proj_ms + prof_attn_sconv_ms +
                  prof_router_ms + prof_moe_nvfp4_ms + prof_moe_mxfp8_ms + prof_lm_head_ms) / n;
    fprintf(stderr, "\n=== STAGE PROFILE (avg over %d steps, total=%.2f ms/tok) ===\n", prof_steps, tot);
    auto row = [&](const char* name, double ms) {
        fprintf(stderr, "  %-22s: %6.2f ms (%5.1f%%)\n", name, ms / n, 100.0 * (ms / n) / tot);
    };
    row("AttnRes + LoopCtrl", prof_attn_res_ctrl_ms);
    row("Dense BF16 Projs",   prof_dense_proj_ms);
    row("Attention + SConv",  prof_attn_sconv_ms);
    row("MoE Router",         prof_router_ms);
    row("MoE NVFP4 (44x)",    prof_moe_nvfp4_ms);
    row("MoE MXFP8 (4x)",     prof_moe_mxfp8_ms);
    row("LM Head + Sample",   prof_lm_head_ms);
    if (tier_mgr.active()) {
        const auto& s = tier_mgr.stats();
        double hit_pct = s.total_expert_calls ? (100.0 * (double)s.vram_hits / (double)s.total_expert_calls) : 0.0;
        fprintf(stderr, "  Hybrid MoE TierMgr    : calls=%llu vram_hits=%llu (%.1f%%) cpu=%llu pcie=%llu promo=%llu ram_miss=%llu prefetch=%llu/%llu (slots=%d, cpu_max_m=%d)\n",
                (unsigned long long)s.total_expert_calls, (unsigned long long)s.vram_hits, hit_pct,
                (unsigned long long)s.cpu_executions, (unsigned long long)s.pcie_streams,
                (unsigned long long)s.vram_promotions, (unsigned long long)s.ram_lru_misses,
                (unsigned long long)s.prefetch_hits, (unsigned long long)s.prefetch_issued,
                tier_mgr.num_vram_slots(), tier_mgr.cpu_pcie_threshold());
    }
}

static bool cuda_depth_first_disabled() {
    const char* env = std::getenv("WARPGRID_CUDA_NO_DEPTH_FIRST");
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

static size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

void Inkling2Model::free_aux_mega() noexcept {
    if (d_aux_mega_) {
        cudaFree(d_aux_mega_);
        d_aux_mega_ = nullptr;
    }
    h_aux_mega_.clear();
    h_aux_mega_.shrink_to_fit();
    aux_mega_T_ = 0;
}

int Inkling2Model::prefill_mega_chunk_size() const {
    if (!tier_mgr.active() || tp_size > 1 || cuda_depth_first_disabled()) {
        return max_batch_tokens;
    }
    const int D = cfg.hidden_size;
    const int K = cfg.num_experts_per_tok;
    const int num_stack_blocks = std::max(
        6, (cfg.num_hidden_layers + cfg.n_layers_per_attn_res_block - 1) / cfg.n_layers_per_attn_res_block + 2);
    // Transient per-token VRAM footprint for depth-first mega-batch prefill:
    // stack[num_stack_blocks] + prelude_part[1] + bank[2] + attn_out[1] + mlp_in/raw[1] (BF16)
    // + prelude_dest[1] + moe_out_fp32[1] (FP32) + 4*K routing/packing arrays (4B)
    // + optional aux[4] (BF16) when DSpark/DFlash2 is loaded.
    const size_t bytes_per_tok =
        (size_t)(num_stack_blocks + 5) * (size_t)D * sizeof(__nv_bfloat16) +
        (size_t)2 * (size_t)D * sizeof(float) +
        (size_t)4 * (size_t)K * sizeof(int32_t) +
        (dspark.loaded ? (size_t)4 * (size_t)D * sizeof(__nv_bfloat16) : 0u);
    if (bytes_per_tok == 0) return max_batch_tokens;

    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) {
        cudaGetLastError();
        return max_batch_tokens;
    }
    constexpr size_t kMinFreeReserve = 128ULL * 1024ULL * 1024ULL;
    constexpr size_t kMaxTransientBudget = 256ULL * 1024ULL * 1024ULL;
    if (free_mem <= kMinFreeReserve) return max_batch_tokens;
    const size_t avail_headroom = free_mem - kMinFreeReserve;
    const size_t budget = std::min(kMaxTransientBudget, avail_headroom);
    const int fit_T = static_cast<int>(std::min<size_t>(budget / bytes_per_tok, 4096u));
    const int micro = std::max(1, max_batch_tokens);
    int mega = (fit_T / micro) * micro;
    mega = std::min(mega, max_seq_len);
    return std::max(micro, mega);
}

bool Inkling2Model::forward_depth_first_mega(const int32_t* h_tokens, int mega_T, int start_pos, int slot_id) {
    if (h_tokens == nullptr || mega_T <= max_batch_tokens || !tier_mgr.active() || tp_size > 1) {
        return false;
    }

    const int D = cfg.hidden_size;
    const int K = cfg.num_experts_per_tok;
    const int micro = max_batch_tokens;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int r_dim = cfg.num_attention_heads * cfg.d_rel;
    const int num_stack_blocks = std::max(
        6, (cfg.num_hidden_layers + cfg.n_layers_per_attn_res_block - 1) / cfg.n_layers_per_attn_res_block + 2);
    const int mega_stride = mega_T * D;

    // Allocate one contiguous transient VRAM slab for mega-batch activations (freed before return -> 0 decode VRAM overhead).
    size_t off_stack        = 0;
    size_t sz_stack         = align_up_256((size_t)num_stack_blocks * (size_t)mega_stride * sizeof(__nv_bfloat16));
    size_t off_prelude_part = off_stack + sz_stack;
    size_t sz_prelude_part  = align_up_256((size_t)mega_stride * sizeof(__nv_bfloat16));
    size_t off_bank         = off_prelude_part + sz_prelude_part;
    size_t sz_bank          = align_up_256((size_t)2 * (size_t)mega_stride * sizeof(__nv_bfloat16));
    size_t off_prelude_dest = off_bank + sz_bank;
    size_t sz_prelude_dest  = align_up_256((size_t)mega_stride * sizeof(float));
    size_t off_attn_out     = off_prelude_dest + sz_prelude_dest;
    size_t sz_attn_out      = align_up_256((size_t)mega_stride * sizeof(__nv_bfloat16));
    size_t off_mlp_in       = off_attn_out + sz_attn_out;
    size_t sz_mlp_in        = align_up_256((size_t)mega_stride * sizeof(__nv_bfloat16));
    size_t off_moe_out_fp32 = off_mlp_in + sz_mlp_in;
    size_t sz_moe_out_fp32  = align_up_256((size_t)mega_stride * sizeof(float));
    size_t off_topk_ids     = off_moe_out_fp32 + sz_moe_out_fp32;
    size_t sz_topk_ids      = align_up_256((size_t)mega_T * (size_t)K * sizeof(int32_t));
    size_t off_topk_wts     = off_topk_ids + sz_topk_ids;
    size_t sz_topk_wts      = align_up_256((size_t)mega_T * (size_t)K * sizeof(float));
    size_t off_exp_tok_idx  = off_topk_wts + sz_topk_wts;
    size_t sz_exp_tok_idx   = align_up_256((size_t)mega_T * (size_t)K * sizeof(int32_t));
    size_t off_exp_gammas   = off_exp_tok_idx + sz_exp_tok_idx;
    size_t sz_exp_gammas    = align_up_256((size_t)mega_T * (size_t)K * sizeof(float));
    size_t total_slab_bytes = off_exp_gammas + sz_exp_gammas;

    struct MegaSlabGuard {
        uint8_t* ptr = nullptr;
        ~MegaSlabGuard() { if (ptr) cudaFree(ptr); }
    } slab;

    if (cudaMalloc(reinterpret_cast<void**>(&slab.ptr), total_slab_bytes) != cudaSuccess) {
        cudaGetLastError();
        slab.ptr = nullptr;
        return false;
    }

    free_aux_mega();
    if (dspark.loaded) {
        size_t aux_bytes = (size_t)4 * (size_t)mega_stride * sizeof(__nv_bfloat16);
        if (cudaMalloc(reinterpret_cast<void**>(&d_aux_mega_), aux_bytes) != cudaSuccess) {
            cudaGetLastError();
            d_aux_mega_ = nullptr;
            return false;
        }
        aux_mega_T_ = mega_T;
    }

    auto* d_stack_mega        = reinterpret_cast<__nv_bfloat16*>(slab.ptr + off_stack);
    auto* d_prelude_part_mega = reinterpret_cast<__nv_bfloat16*>(slab.ptr + off_prelude_part);
    auto* d_bank_mega         = reinterpret_cast<__nv_bfloat16*>(slab.ptr + off_bank);
    auto* d_prelude_dest_mega = reinterpret_cast<float*>(slab.ptr + off_prelude_dest);
    auto* d_attn_out_mega     = reinterpret_cast<__nv_bfloat16*>(slab.ptr + off_attn_out);
    auto* d_mlp_in_mega       = reinterpret_cast<__nv_bfloat16*>(slab.ptr + off_mlp_in);
    // d_mlp_raw_mega aliases d_mlp_in_mega: execute_layer_moe writes d_out only in its final kernel after all reads.
    auto* d_mlp_raw_mega      = d_mlp_in_mega;
    auto* d_moe_out_fp32_mega = reinterpret_cast<float*>(slab.ptr + off_moe_out_fp32);
    auto* d_topk_ids_mega     = reinterpret_cast<int32_t*>(slab.ptr + off_topk_ids);
    auto* d_topk_wts_mega     = reinterpret_cast<float*>(slab.ptr + off_topk_wts);
    auto* d_exp_tok_idx_mega  = reinterpret_cast<int32_t*>(slab.ptr + off_exp_tok_idx);
    auto* d_exp_gammas_mega   = reinterpret_cast<float*>(slab.ptr + off_exp_gammas);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (profile_stages) {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
    }
    auto mark_start = [&]() { if (profile_stages) cudaEventRecord(ev0, stream); };
    auto mark_end = [&](double& acc) {
        if (profile_stages) {
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            acc += ms;
        }
    };

    // Step 0: Embed + Vision scatter across micro-chunks -> d_stack_mega[0, 0..mega_T, D]
    for (int c = 0; c < mega_T; c += micro) {
        int m = std::min(micro, mega_T - c);
        CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + c, (size_t)m * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        __nv_bfloat16* dst = d_stack_mega + (int64_t)c * D;
        launch_embed_norm(d_tokens, embed_w, embed_norm_w, dst, m, D, cfg.rms_norm_eps, stream);
        if (slot_id >= 0 && slot_id < kMaxSlotsCap && slot_vis_count[slot_id] > 0) {
            launch_vision_scatter_embeds(
                dst, d_slot_vis_embeds[slot_id], d_slot_vis_pos[slot_id],
                slot_vis_count[slot_id], start_pos + c, m, D, stream);
        }
    }

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool have_prelude_dest = false;
    __nv_bfloat16* d_messages_bf16 = reinterpret_cast<__nv_bfloat16*>(d_messages);
    __nv_bfloat16* d_fp32_mix_bf16 = reinterpret_cast<__nv_bfloat16*>(d_fp32_mix);

    // Exact logical pass/layer order: prelude (0..loop_core_start-1), loop passes (0..loop_num_passes-1 over
    // loop_core_start..loop_core_end-1), coda (loop_core_end..num_layers-1).
    for (size_t v = 0; v < visits.size(); ++v) {
        const int i = visits[v].first;
        const int pass_idx = visits[v].second;
        const bool looped = (pass_idx > 0);
        const auto& lw = layers[i];
        auto& vc = caches[v];

        // Loop pass boundaries (exact parity with forward_internal across all mega_T tokens)
        if (i == cfg.loop_core_start && !looped) {
            prelude_blocks = num_blocks;
            CHECK_CUDA(cudaMemcpyAsync(
                d_prelude_part_mega, d_stack_mega + (int64_t)num_blocks * mega_stride,
                (size_t)mega_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            have_prelude_dest = false;
        } else if (i == cfg.loop_core_start && looped) {
            CHECK_CUDA(cudaMemcpyAsync(
                d_bank_mega, d_stack_mega + (int64_t)(prelude_blocks + 1) * mega_stride,
                (size_t)mega_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(
                d_bank_mega + mega_stride, d_stack_mega + (int64_t)(prelude_blocks + 2) * mega_stride,
                (size_t)mega_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            num_blocks = prelude_blocks;
            CHECK_CUDA(cudaMemcpyAsync(
                d_stack_mega + (int64_t)num_blocks * mega_stride, d_prelude_part_mega,
                (size_t)mega_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            if (!have_prelude_dest) {
                for (int c = 0; c < mega_T; c += micro) {
                    int m = std::min(micro, mega_T - c);
                    bool use_bf16_ctrl_m = (m >= 16 && cfg.loop_gate_rank == 64 && (D & 15) == 0 &&
                                            (size_t)16 * D * sizeof(__nv_bfloat16) <= 96 * 1024);
                    float* p_dest_f32 = d_prelude_dest_mega + (int64_t)c * D;
                    __nv_bfloat16* p_dest_bf16 = reinterpret_cast<__nv_bfloat16*>(p_dest_f32);
                    launch_attn_res(
                        d_stack_mega + (int64_t)c * D, num_blocks, mega_stride,
                        d_prelude_part_mega + (int64_t)c * D, nullptr,
                        attn_queries[i - 1], 1, nullptr,
                        use_bf16_ctrl_m ? p_dest_bf16 : nullptr,
                        use_bf16_ctrl_m ? nullptr : p_dest_f32,
                        m, D, cfg.rms_norm_eps, stream);
                }
                have_prelude_dest = true;
            }
        }

        // Capture DSpark/DFlash2 auxiliary target hidden states at visits {5, 23, 41}
        if (dspark.loaded && d_aux_mega_ != nullptr) {
            int aux_slot = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
            if (aux_slot >= 0) {
                CHECK_CUDA(cudaMemcpyAsync(
                    d_aux_mega_ + (int64_t)aux_slot * mega_stride,
                    d_stack_mega + (int64_t)num_blocks * mega_stride,
                    (size_t)mega_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            }
        }

        int64_t kv_slot_off = (int64_t)slot_id * vc.cap * kv_dim;
        __nv_bfloat16* slot_k_cache = vc.k_cache ? (vc.k_cache + kv_slot_off) : nullptr;
        __nv_bfloat16* slot_v_cache = vc.v_cache ? (vc.v_cache + kv_slot_off) : nullptr;
        int64_t sc_slot_off = (int64_t)slot_id * vc.cap * cfg.num_key_value_heads;
        uint8_t* slot_k_fp8 = (vc.k_cache_fp8 && lw.is_local) ? (vc.k_cache_fp8 + kv_slot_off) : vc.k_cache_fp8;
        uint8_t* slot_v_fp8 = (vc.v_cache_fp8 && lw.is_local) ? (vc.v_cache_fp8 + kv_slot_off) : vc.v_cache_fp8;
        float* slot_k_sc = (vc.k_scale_fp8 && lw.is_local) ? (vc.k_scale_fp8 + sc_slot_off) : vc.k_scale_fp8;
        float* slot_v_sc = (vc.v_scale_fp8 && lw.is_local) ? (vc.v_scale_fp8 + sc_slot_off) : vc.v_scale_fp8;
        const int32_t* slot_bt = (!lw.is_local) ? (d_block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
        __nv_bfloat16* slot_k_cs = vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim;
        __nv_bfloat16* slot_v_cs = vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim;
        __nv_bfloat16* slot_attn_cs = vc.attn_conv_state + (int64_t)slot_id * 3 * D;
        __nv_bfloat16* slot_mlp_cs = vc.mlp_conv_state + (int64_t)slot_id * 3 * D;
        const bool first = (i % cfg.n_layers_per_attn_res_block == 0);
        const int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;
        const bool use_sealkv = !lw.is_local && vc.sealkv.active();
        static const bool disable_inline_verify_rel =
            (getenv("WARPGRID_NO_INLINE_VERIFY_REL") != nullptr && atoi(getenv("WARPGRID_NO_INLINE_VERIFY_REL")) != 0);

        // Step A: Per-micro-chunk Attention + MLP AttnRes + MoE Router (preserves exact causal SConv & KV order)
        for (int c = 0; c < mega_T; c += micro) {
            const int m = std::min(micro, mega_T - c);
            const int cur_pos = start_pos + c;
            const bool use_bf16_ctrl = (m >= 16 && cfg.loop_gate_rank == 64 && (D & 15) == 0 &&
                                        (size_t)16 * D * sizeof(__nv_bfloat16) <= 96 * 1024);
            __nv_bfloat16* stack_c = d_stack_mega + (int64_t)c * D;
            __nv_bfloat16* partial_c = stack_c + (int64_t)num_blocks * mega_stride;
            __nv_bfloat16* bank_c = d_bank_mega + (int64_t)c * D;
            float* prelude_dest_f32_c = d_prelude_dest_mega + (int64_t)c * D;
            __nv_bfloat16* prelude_dest_bf16_c = reinterpret_cast<__nv_bfloat16*>(prelude_dest_f32_c);
            __nv_bfloat16* attn_out_c = d_attn_out_mega + (int64_t)c * D;
            __nv_bfloat16* mlp_in_c = d_mlp_in_mega + (int64_t)c * D;
            int32_t* topk_ids_c = d_topk_ids_mega + (int64_t)c * K;
            float* topk_wts_c = d_topk_wts_mega + (int64_t)c * K;

            // 1. Attention inputs (q_in, k_in, v_in)
            mark_start();
            const __nv_bfloat16* q_in = nullptr;
            const __nv_bfloat16* k_in = nullptr;
            const __nv_bfloat16* v_in = nullptr;
            bool qkv_already_projected = false;

            if (looped) {
                const float* mq = message_queries + (int64_t)(i - cfg.loop_core_start) * 4 * D;
                const __nv_bfloat16* nw_q = lw.attn_norm;
                const __nv_bfloat16* nw_k = lw.is_local ? lw.attn_norm : (lw.attn_norm + D);
                const __nv_bfloat16* nw_v = lw.is_local ? lw.attn_norm : (lw.attn_norm + 2 * D);
                if (use_bf16_ctrl) {
                    launch_attn_res(
                        bank_c, 1, mega_stride,
                        bank_c + mega_stride, nullptr,
                        mq, 4, nullptr,
                        d_messages_bf16, nullptr, m, D, cfg.rms_norm_eps, stream);
                    const __nv_bfloat16* dest_q_b = nullptr;
                    const __nv_bfloat16* dest_k_b = nullptr;
                    const __nv_bfloat16* dest_v_b = nullptr;
                    if (i == cfg.loop_core_start) {
                        dest_q_b = dest_k_b = dest_v_b = prelude_dest_bf16_c;
                    } else {
                        int nq = lw.is_local ? 1 : 3;
                        launch_attn_res(
                            stack_c, num_blocks, mega_stride,
                            partial_c, nullptr,
                            attn_queries[i - 1], nq, nullptr,
                            d_fp32_mix_bf16, nullptr, m, D, cfg.rms_norm_eps, stream);
                        dest_q_b = d_fp32_mix_bf16;
                        dest_k_b = lw.is_local ? d_fp32_mix_bf16 : (d_fp32_mix_bf16 + (int64_t)m * D);
                        dest_v_b = lw.is_local ? d_fp32_mix_bf16 : (d_fp32_mix_bf16 + (int64_t)2 * m * D);
                    }
                    const __nv_bfloat16* dests_b[3] = {dest_q_b, dest_k_b, dest_v_b};
                    const __nv_bfloat16* nws_b[3] = {nw_q, nw_k, nw_v};
                    if (lw.w_qrgs_mxfp8 != nullptr && (D & 31) == 0) {
                        for (int s = 0; s < 3; ++s) {
                            __nv_bfloat16* bf16_dst = d_attn_in + (int64_t)s * m * D;
                            launch_ctrl_pair_rms_down_tc_bf16(dests_b[s], d_messages_bf16 + (int64_t)s * m * D, lw.ctrl_down[s], d_ctrl_h, m, D, cfg.loop_gate_rank, 1e-6f, stream);
                            launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h, lw.ctrl_gain[s], lw.ctrl_forget[s], dests_b[s], d_messages_bf16 + (int64_t)s * m * D, nws_b[s], bf16_dst, m, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream, d_dense_x_fp8, d_dense_x_sc);
                            if (s == 0) {
                                linear_dense_mxfp8(nullptr, lw.w_qrgs_mxfp8, lw.w_qrgs_mxfp8_sc, d_qrgs, m, lw.qrgs_pad, D, true);
                            } else if (s == 1) {
                                linear_dense_mxfp8(nullptr, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_K, m, kv_dim, D, true);
                            } else {
                                linear_dense_mxfp8(nullptr, lw.w_kv_mxfp8 + (size_t)kv_dim * D, lw.w_kv_mxfp8_sc + (size_t)kv_dim * (D / 32), d_V, m, kv_dim, D, true);
                            }
                        }
                        qkv_already_projected = true;
                    } else {
                        int64_t ch_stride = (int64_t)m * cfg.loop_gate_rank;
                        launch_ctrl_pair_rms_down_qkv_tc_bf16(
                            dests_b[0], dests_b[1], dests_b[2],
                            d_messages_bf16 + (int64_t)0 * m * D,
                            d_messages_bf16 + (int64_t)1 * m * D,
                            d_messages_bf16 + (int64_t)2 * m * D,
                            lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                            d_ctrl_h + 0 * ch_stride, d_ctrl_h + 1 * ch_stride, d_ctrl_h + 2 * ch_stride,
                            m, D, cfg.loop_gate_rank, 1e-6f, stream);
                        for (int s = 0; s < 3; ++s) {
                            launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h + (int64_t)s * ch_stride, lw.ctrl_gain[s], lw.ctrl_forget[s], dests_b[s], d_messages_bf16 + (int64_t)s * m * D, nws_b[s], d_attn_in + (int64_t)s * m * D, m, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
                        }
                    }
                } else {
                    launch_attn_res(
                        bank_c, 1, mega_stride,
                        bank_c + mega_stride, nullptr,
                        mq, 4, nullptr,
                        nullptr, d_messages, m, D, cfg.rms_norm_eps, stream);
                    const float* dest_q = nullptr;
                    const float* dest_k = nullptr;
                    const float* dest_v = nullptr;
                    if (i == cfg.loop_core_start) {
                        dest_q = dest_k = dest_v = prelude_dest_f32_c;
                    } else {
                        int nq = lw.is_local ? 1 : 3;
                        launch_attn_res(
                            stack_c, num_blocks, mega_stride,
                            partial_c, nullptr,
                            attn_queries[i - 1], nq, nullptr,
                            nullptr, d_fp32_mix, m, D, cfg.rms_norm_eps, stream);
                        dest_q = d_fp32_mix;
                        dest_k = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)m * D);
                        dest_v = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)2 * m * D);
                    }
                    if (m <= 8 && cfg.loop_gate_rank == 64 && (D & 3) == 0) {
                        launch_controller_qkv_small_t(
                            dest_q, dest_k, dest_v, d_messages,
                            lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                            lw.ctrl_gain[0], lw.ctrl_gain[1], lw.ctrl_gain[2],
                            lw.ctrl_forget[0], lw.ctrl_forget[1], lw.ctrl_forget[2],
                            nw_q, nw_k, nw_v,
                            d_ctrl_h, d_ctrl_gain, d_attn_in,
                            m, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
                    } else {
                        run_controller(lw, 0, dest_q, d_messages + (int64_t)0 * m * D, nw_q, d_attn_in + (int64_t)0 * m * D, m);
                        run_controller(lw, 1, dest_k, d_messages + (int64_t)1 * m * D, nw_k, d_attn_in + (int64_t)1 * m * D, m);
                        run_controller(lw, 2, dest_v, d_messages + (int64_t)2 * m * D, nw_v, d_attn_in + (int64_t)2 * m * D, m);
                    }
                }
                q_in = d_attn_in + (int64_t)0 * m * D;
                k_in = d_attn_in + (int64_t)1 * m * D;
                v_in = d_attn_in + (int64_t)2 * m * D;
            } else if (i == 0) {
                launch_rmsnorm(partial_c, lw.attn_norm, d_attn_in, m, D, cfg.rms_norm_eps, stream);
                q_in = k_in = v_in = d_attn_in;
            } else {
                int nq = lw.is_local ? 1 : 3;
                launch_attn_res(
                    stack_c, num_blocks, mega_stride,
                    partial_c, nullptr,
                    attn_queries[i - 1], nq, lw.attn_norm,
                    d_attn_in, nullptr, m, D, cfg.rms_norm_eps, stream);
                q_in = d_attn_in;
                k_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)m * D);
                v_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)2 * m * D);
            }
            mark_end(prof_attn_res_ctrl_ms);

            // 2. Attention Q/R/Gate/Sink + K/V projections
            mark_start();
            __nv_bfloat16* q_buf = d_Q;
            __nv_bfloat16* r_buf = d_R;
            __nv_bfloat16* gate_buf = d_gate;
            __nv_bfloat16* sinks_buf = d_sinks;
            __nv_bfloat16* k_buf = d_K;
            __nv_bfloat16* v_buf = d_V;
            int qrgs_stride = 0;
            bool inline_rel = (!use_sealkv && m >= 16 && cfg.head_dim == 128 &&
                               cfg.num_attention_heads == cfg.num_key_value_heads * 3 &&
                               cfg.d_rel == 16);
            if (m <= 8) {
                if (lw.w_qrgs_fp4) {
                    launch_nvfp4_w4a16_gemm(q_in, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, nullptr, m, qrgs_dim, D, stream);
                } else {
                    launch_fp8_small_gemm(q_in, lw.w_qrgs_fp8, lw.w_qrgs_sc, d_qrgs, nullptr, m, qrgs_dim, D, stream);
                }
                if (m == 1) {
                    q_buf = d_qrgs;
                    r_buf = d_qrgs + q_dim;
                    gate_buf = d_qrgs + q_dim + r_dim;
                    sinks_buf = d_qrgs + 2 * q_dim + r_dim;
                } else {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, m, q_dim, r_dim, cfg.num_attention_heads, stream);
                }
                if (k_in == v_in) {
                    if (lw.w_kv_fp4) {
                        launch_nvfp4_w4a16_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_kv_out, nullptr, m, 2 * kv_dim, D, stream);
                    } else {
                        launch_fp8_small_gemm(k_in, lw.w_kv_fp8, lw.w_kv_sc, d_kv_out, nullptr, m, 2 * kv_dim, D, stream);
                    }
                    if (m == 1) {
                        k_buf = d_kv_out;
                        v_buf = d_kv_out + kv_dim;
                    } else {
                        launch_split_kv(d_kv_out, d_K, d_V, m, kv_dim, stream);
                    }
                } else if (lw.w_kv_fp4) {
                    launch_nvfp4_w4a16_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_K, nullptr, m, kv_dim, D, stream);
                    launch_nvfp4_w4a16_gemm(v_in, lw.w_kv_fp4 + (int64_t)kv_dim * (D / 2), lw.w_kv_fp4_sc + (int64_t)kv_dim * (D / 16), d_V, nullptr, m, kv_dim, D, stream);
                } else {
                    launch_fp8_small_gemm(k_in, lw.w_kv_fp8, lw.w_kv_sc, d_K, nullptr, m, kv_dim, D, stream);
                    launch_fp8_small_gemm(v_in, lw.w_kv_fp8 + (int64_t)kv_dim * D, lw.w_kv_sc + kv_dim, d_V, nullptr, m, kv_dim, D, stream);
                }
            } else if (qkv_already_projected) {
                if (inline_rel) {
                    q_buf = d_qrgs;
                    r_buf = d_qrgs + q_dim;
                    gate_buf = d_qrgs + q_dim + r_dim;
                    sinks_buf = d_qrgs + 2 * q_dim + r_dim;
                    qrgs_stride = lw.qrgs_pad;
                } else {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, m, q_dim, r_dim, cfg.num_attention_heads, stream, lw.qrgs_pad);
                }
            } else if (m >= 8 && lw.w_qrgs_mxfp8 != nullptr) {
                linear_dense_mxfp8(q_in, lw.w_qrgs_mxfp8, lw.w_qrgs_mxfp8_sc, d_qrgs, m, lw.qrgs_pad, D, false);
                if (inline_rel) {
                    q_buf = d_qrgs;
                    r_buf = d_qrgs + q_dim;
                    gate_buf = d_qrgs + q_dim + r_dim;
                    sinks_buf = d_qrgs + 2 * q_dim + r_dim;
                    qrgs_stride = lw.qrgs_pad;
                } else {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, m, q_dim, r_dim, cfg.num_attention_heads, stream, lw.qrgs_pad);
                }
                if (k_in == v_in) {
                    linear_dense_mxfp8(k_in, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_kv_out, m, 2 * kv_dim, D, k_in == q_in);
                    launch_split_kv(d_kv_out, d_K, d_V, m, kv_dim, stream);
                } else {
                    linear_dense_mxfp8(k_in, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_K, m, kv_dim, D, k_in == q_in);
                    linear_dense_mxfp8(v_in, lw.w_kv_mxfp8 + (size_t)kv_dim * D, lw.w_kv_mxfp8_sc + (size_t)kv_dim * (D / 32), d_V, m, kv_dim, D, false);
                }
            } else {
                linear_dense_bf16_or_fp8(q_in, lw.w_qrgs, lw.w_qrgs_fp8, lw.w_qrgs_sc, d_qrgs, m, qrgs_dim, D);
                launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, m, q_dim, r_dim, cfg.num_attention_heads, stream);
                if (k_in == v_in) {
                    linear_dense_bf16_or_fp8(k_in, lw.w_kv, lw.w_kv_fp8, lw.w_kv_sc, d_kv_out, m, 2 * kv_dim, D);
                    launch_split_kv(d_kv_out, d_K, d_V, m, kv_dim, stream);
                } else {
                    linear_dense_bf16_or_fp8(k_in, lw.wk, lw.w_kv_fp8, lw.w_kv_sc, d_K, m, kv_dim, D);
                    linear_dense_bf16_or_fp8(v_in, lw.wv, lw.w_kv_fp8 + (int64_t)kv_dim * D, lw.w_kv_sc + kv_dim, d_V, m, kv_dim, D);
                }
            }
            mark_end(prof_dense_proj_ms);

            // 3-5. K/V SConv + Attn prep + Attention
            mark_start();
            if (lw.is_local && m <= 8 && cfg.head_dim == 128) {
                launch_sconv_static_kv_attn_prep(
                    q_buf, k_buf, lw.k_sconv_w, slot_k_cs,
                    v_buf, lw.v_sconv_w, slot_v_cs,
                    r_buf, lw.q_clip_scale, lw.rel_clip_scale,
                    slot_k_cache, slot_v_cache,
                    cur_pos, nullptr, m, vc.cap,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                    cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps, stream,
                    nullptr, nullptr,
                    slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc);
            } else {
                if (lw.is_local) {
                    launch_sconv_static_kv(k_buf, lw.k_sconv_w, slot_k_cs, d_K_conv,
                                           v_buf, lw.v_sconv_w, slot_v_cs, d_V_conv,
                                           m, kv_dim, stream, nullptr, nullptr);
                } else {
                    int dyn_dim = cfg.num_key_value_heads * 4;
                    linear_bf16(k_in, lw.k_sconv_proj, d_dyn_w, m, dyn_dim, D);
                    launch_sconv_dynamic(k_buf, lw.k_sconv_w, d_dyn_w, slot_k_cs, d_K_conv,
                                         m, cfg.num_key_value_heads, cfg.head_dim, stream, nullptr);
                    linear_bf16(v_in, lw.v_sconv_proj, d_dyn_w, m, dyn_dim, D);
                    launch_sconv_dynamic(v_buf, lw.v_sconv_w, d_dyn_w, slot_v_cs, d_V_conv,
                                         m, cfg.num_key_value_heads, cfg.head_dim, stream, nullptr);
                }
                if (use_sealkv) {
                    launch_attn_prep_sealkv(
                        q_buf, d_K_conv, d_V_conv, r_buf,
                        lw.q_clip_scale, lw.rel_clip_scale, vc.sealkv,
                        cur_pos, nullptr, m,
                        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                        cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                        cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps,
                        slot_bt, qrgs_stride, stream);
                } else {
                    launch_attn_prep(
                        q_buf, d_K_conv, d_V_conv, r_buf,
                        lw.q_clip_scale, lw.rel_clip_scale,
                        slot_k_cache, slot_v_cache,
                        cur_pos, nullptr, m, vc.cap, lw.is_local,
                        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                        cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                        cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                        slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt, qrgs_stride);
                }
            }

            bool inline_rel_verify = (!use_sealkv && has_fp8_tc && !disable_inline_verify_rel && m >= 1 && m <= 10 &&
                                      cfg.head_dim == 128 &&
                                      cfg.num_attention_heads == cfg.num_key_value_heads * 3 &&
                                      cfg.d_rel == 16 && cfg.rel_extent > 0 &&
                                      slot_k_fp8 != nullptr && slot_v_fp8 != nullptr &&
                                      d_split_scratch != nullptr && qrgs_stride == 0 &&
                                      (lw.is_local || slot_bt != nullptr));
            bool inline_rel_attn = inline_rel || inline_rel_verify;
            if (!inline_rel_attn) {
                if (m * cfg.num_attention_heads <= 256 && cfg.d_rel <= 32) {
                    launch_rel_proj_small_t(r_buf, lw.rel_proj, d_rel_logits, m * cfg.num_attention_heads, cfg.d_rel, cfg.rel_extent, stream);
                } else {
                    float alpha = 1.0f, beta = 0.0f;
                    CHECK_CUBLAS(cublasGemmEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        cfg.rel_extent, m * cfg.num_attention_heads, cfg.d_rel,
                        &alpha,
                        lw.rel_proj, CUDA_R_16BF, cfg.rel_extent,
                        r_buf, CUDA_R_16BF, cfg.d_rel,
                        &beta,
                        d_rel_logits, CUDA_R_16BF, cfg.rel_extent,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                }
            }

            bool fused_attn_mxfp8 = (!use_sealkv && m >= 16 && lw.wo_mxfp8 != nullptr &&
                                     cfg.head_dim == 128 && cfg.num_attention_heads == cfg.num_key_value_heads * 3);
            if (use_sealkv) {
                launch_attention_sealkv(
                    q_buf, vc.sealkv, d_rel_logits, gate_buf, sinks_buf, d_attn_raw, d_split_scratch,
                    cur_pos, nullptr, m,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent,
                    slot_bt, qrgs_stride, stream);
            } else {
                launch_attention(
                    q_buf, slot_k_cache, slot_v_cache, inline_rel_attn ? nullptr : d_rel_logits, gate_buf, sinks_buf,
                    fused_attn_mxfp8 ? nullptr : d_attn_raw,
                    d_split_scratch, cur_pos, nullptr, m, vc.cap, lw.is_local, cfg.sliding_window_size,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                    slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt,
                    inline_rel_attn ? r_buf : nullptr, inline_rel_attn ? lw.rel_proj : nullptr, qrgs_stride,
                    fused_attn_mxfp8 ? d_dense_x_fp8 : nullptr, fused_attn_mxfp8 ? d_dense_x_sc : nullptr);
            }
            mark_end(prof_attn_sconv_ms);

            // 6. Wo projection + post-attn SConv -> attn_out_c
            mark_start();
            bool fused_wo_sconv = (m == 1 && !lw.wo_fp4 && D <= 4096 && (q_dim & 15) == 0);
            if (fused_wo_sconv) {
                launch_fp8_small_gemm(d_attn_raw, lw.wo_fp8, lw.wo_sc, attn_out_c, nullptr, 1, D, q_dim, stream,
                                      lw.attn_sconv_w, slot_attn_cs);
            } else if (m <= 8 && lw.wo_fp4) {
                launch_nvfp4_w4a16_gemm(d_attn_raw, lw.wo_fp4, lw.wo_fp4_sc, d_attn_proj, nullptr, m, D, q_dim, stream);
            } else if (m <= 8) {
                launch_fp8_small_gemm(d_attn_raw, lw.wo_fp8, lw.wo_sc, d_attn_proj, nullptr, m, D, q_dim, stream);
            } else if (m >= 8 && lw.wo_mxfp8 != nullptr) {
                linear_dense_mxfp8(d_attn_raw, lw.wo_mxfp8, lw.wo_mxfp8_sc, d_attn_proj, m, D, q_dim, fused_attn_mxfp8);
            } else {
                linear_dense_bf16_or_fp8(d_attn_raw, lw.wo, lw.wo_fp8, lw.wo_sc, d_attn_proj, m, D, q_dim);
            }
            mark_end(prof_dense_proj_ms);

            if (!fused_wo_sconv) {
                mark_start();
                launch_sconv_static(d_attn_proj, lw.attn_sconv_w, slot_attn_cs, attn_out_c, m, D, stream, nullptr);
                mark_end(prof_attn_sconv_ms);
            }

            // 7. MLP input AttnRes (+ loop controller if looped) -> mlp_in_c
            mark_start();
            int mlp_n_stack = num_blocks + (first ? 1 : 0);
            const __nv_bfloat16* mlp_last = first ? attn_out_c : partial_c;
            const __nv_bfloat16* mlp_add = first ? nullptr : attn_out_c;

            if (looped) {
                if (use_bf16_ctrl) {
                    launch_attn_res(
                        stack_c, mlp_n_stack, mega_stride,
                        mlp_last, mlp_add,
                        mlp_queries[i], 1, nullptr,
                        d_fp32_mix_bf16, nullptr, m, D, cfg.rms_norm_eps, stream);
                    launch_ctrl_pair_rms_down_tc_bf16(d_fp32_mix_bf16, d_messages_bf16 + (int64_t)3 * m * D, lw.ctrl_down[3], d_ctrl_h, m, D, cfg.loop_gate_rank, 1e-6f, stream);
                    launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h, lw.ctrl_gain[3], lw.ctrl_forget[3], d_fp32_mix_bf16, d_messages_bf16 + (int64_t)3 * m * D, lw.mlp_norm, mlp_in_c, m, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
                } else {
                    launch_attn_res(
                        stack_c, mlp_n_stack, mega_stride,
                        mlp_last, mlp_add,
                        mlp_queries[i], 1, nullptr,
                        nullptr, d_fp32_mix, m, D, cfg.rms_norm_eps, stream);
                    run_controller(lw, 3, d_fp32_mix, d_messages + (int64_t)3 * m * D, lw.mlp_norm, mlp_in_c, m);
                }
            } else {
                launch_attn_res(
                    stack_c, mlp_n_stack, mega_stride,
                    mlp_last, mlp_add,
                    mlp_queries[i], 1, lw.mlp_norm,
                    mlp_in_c, nullptr, m, D, cfg.rms_norm_eps, stream);
            }
            mark_end(prof_attn_res_ctrl_ms);

            // 8a. MoE Router -> topk_ids_c, topk_wts_c
            mark_start();
            if (m >= 16) {
                linear_bf16_to_fp32(mlp_in_c, lw.gate_weight, d_router_logits, m, cfg.n_routed_experts, D);
                launch_moe_router_topk(
                    d_router_logits, lw.gate_bias, topk_ids_c, topk_wts_c,
                    m, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
            } else {
                launch_moe_router(
                    mlp_in_c, lw.gate_weight, lw.gate_bias,
                    d_router_logits, topk_ids_c, topk_wts_c,
                    m, D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
            }
            mark_end(prof_router_ms);
        }

        // Step B: Depth-First 3-Tier MoE ONCE for all mega_T tokens of layer i!
        // Fetches each cold expert ONCE from RAM/NVMe over PCIe instead of ceil(mega_T / micro) times.
        mark_start();
        tier_mgr.execute_layer_moe(
            i, d_mlp_in_mega, d_topk_ids_mega, d_topk_wts_mega,
            d_exp_tok_idx_mega, d_exp_gammas_mega, d_moe_act, d_moe_out_fp32_mega, d_mlp_raw_mega,
            d_exp_w13_bf16, d_exp_w2_bf16, d_exp_x, d_exp_gu, d_exp_act, d_exp_down,
            mega_T, cublas, stream);
        mark_end(prof_moe_nvfp4_ms);

        // Step C: Post-MLP SConv + AttnRes stack update across all mega_T tokens in one launch!
        mark_start();
        if (first) {
            num_blocks += 1;
            __nv_bfloat16* new_part = d_stack_mega + (int64_t)num_blocks * mega_stride;
            launch_sconv_static(d_mlp_raw_mega, lw.mlp_sconv_w, slot_mlp_cs, new_part, mega_T, D, stream,
                                nullptr, d_attn_out_mega, nullptr);
        } else {
            __nv_bfloat16* partial_all = d_stack_mega + (int64_t)num_blocks * mega_stride;
            launch_sconv_static(d_mlp_raw_mega, lw.mlp_sconv_w, slot_mlp_cs, partial_all, mega_T, D, stream,
                                nullptr, partial_all, d_attn_out_mega);
        }
        mark_end(prof_attn_sconv_ms);
    }

    // Final AttnRes + norm + LM Head on last token (plus full aux capture when DSpark/DFlash2 is loaded)
    mark_start();
    const __nv_bfloat16* last_h = nullptr;
    if (dspark.loaded && d_aux_mega_ != nullptr) {
        for (int c = 0; c < mega_T; c += micro) {
            int m = std::min(micro, mega_T - c);
            __nv_bfloat16* stack_c = d_stack_mega + (int64_t)c * D;
            __nv_bfloat16* final_part_c = stack_c + (int64_t)num_blocks * mega_stride;
            __nv_bfloat16* aux_out_c = d_aux_mega_ + (int64_t)3 * mega_stride + (int64_t)c * D;
            launch_attn_res(
                stack_c, num_blocks, mega_stride,
                final_part_c, nullptr,
                output_query, 1, final_norm_w,
                aux_out_c, nullptr, m, D, cfg.rms_norm_eps, stream);
        }
        last_h = d_aux_mega_ + (int64_t)3 * mega_stride + (int64_t)(mega_T - 1) * D;
    } else {
        int c_last = ((mega_T - 1) / micro) * micro;
        int m_last = mega_T - c_last;
        __nv_bfloat16* stack_c = d_stack_mega + (int64_t)c_last * D;
        __nv_bfloat16* final_part_c = stack_c + (int64_t)num_blocks * mega_stride;
        launch_attn_res(
            stack_c, num_blocks, mega_stride,
            final_part_c, nullptr,
            output_query, 1, final_norm_w,
            d_mlp_in, nullptr, m_last, D, cfg.rms_norm_eps, stream);
        last_h = d_mlp_in + (int64_t)(m_last - 1) * D;
    }

    if (unembed_fp4) {
        launch_nvfp4_w4a16_gemm(last_h, unembed_fp4, unembed_fp4_sc, nullptr, d_logits, 1, vocab_local, D, stream);
    } else {
        launch_fp8_small_gemm(last_h, unembed_fp8, unembed_sc, nullptr, d_logits, 1, vocab_local, D, stream);
    }
    mark_end(prof_lm_head_ms);

    if (profile_stages) {
        prof_steps += 1;
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

    // Synchronize before releasing transient slab so all kernels referencing slab pointers have completed.
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return true;
}

void Inkling2Model::forward_internal(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (h_tokens != nullptr && (d_aux_mega_ != nullptr || !h_aux_mega_.empty())) {
        free_aux_mega();
    }
    if (T > max_batch_tokens) {
        if (h_tokens != nullptr && !save_conv_snaps && tier_mgr.active() && tp_size == 1 && !cuda_depth_first_disabled()) {
            if (forward_depth_first_mega(h_tokens, T, start_pos, slot_id)) {
                return;
            }
        }
        if (h_tokens != nullptr && !save_conv_snaps) {
            const int D = cfg.hidden_size;
            const int stack_stride = max_batch_tokens * D;
            std::vector<__nv_bfloat16> saved_aux;
            if (dspark.loaded) {
                saved_aux.resize((size_t)4 * (size_t)T * (size_t)D);
            }
            for (int c = 0; c < T; c += max_batch_tokens) {
                int m = std::min(max_batch_tokens, T - c);
                forward_internal(h_tokens + c, m, start_pos + c, slot_id);
                if (dspark.loaded) {
                    for (int tap = 0; tap < 4; ++tap) {
                        CHECK_CUDA(cudaMemcpyAsync(
                            saved_aux.data() + ((size_t)tap * (size_t)T + (size_t)c) * (size_t)D,
                            d_aux_states + (int64_t)tap * stack_stride,
                            (size_t)m * (size_t)D * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToHost, stream));
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                }
            }
            if (dspark.loaded) {
                h_aux_mega_ = std::move(saved_aux);
                aux_mega_T_ = T;
            }
            return;
        }
        throw std::runtime_error("T exceeds max_batch_tokens");
    }
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (profile_stages) {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
    }
    auto mark_start = [&]() { if (profile_stages) cudaEventRecord(ev0, stream); };
    auto mark_end = [&](double& acc) {
        if (profile_stages) {
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            acc += ms;
        }
    };

    if (h_tokens != nullptr) {
        CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    const int32_t* dev_pos = (h_tokens == nullptr) ? d_pos : nullptr;

    int D = cfg.hidden_size;
    int stack_stride = max_batch_tokens * D;
    int q_dim = cfg.num_attention_heads * cfg.head_dim;  // 3072
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim; // 1024
    int r_dim = cfg.num_attention_heads * cfg.d_rel;     // 384

    // stack[0] = embed_norm(embed(tokens))
    launch_embed_norm(d_tokens, embed_w, embed_norm_w, d_stack, T, D, cfg.rms_norm_eps, stream);
    if (slot_id >= 0 && slot_id < kMaxSlotsCap && slot_vis_count[slot_id] > 0 && dev_pos == nullptr) {
        launch_vision_scatter_embeds(
            d_stack, d_slot_vis_embeds[slot_id], d_slot_vis_pos[slot_id],
            slot_vis_count[slot_id], start_pos, T, D, stream);
    }

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool have_prelude_dest = false;
    bool use_bf16_ctrl = (T >= 16 && cfg.loop_gate_rank == 64 && (D & 15) == 0 && (size_t)16 * D * sizeof(__nv_bfloat16) <= 96 * 1024);
    int n_core = cfg.loop_core_end - cfg.loop_core_start;
    bool precompute_loop_msgs = (T == 1 && !use_bf16_ctrl && n_core > 0 && max_batch_tokens >= n_core);
    __nv_bfloat16* d_prelude_dest_bf16 = reinterpret_cast<__nv_bfloat16*>(d_prelude_dest);
    __nv_bfloat16* d_messages_bf16 = reinterpret_cast<__nv_bfloat16*>(d_messages);
    __nv_bfloat16* d_fp32_mix_bf16 = reinterpret_cast<__nv_bfloat16*>(d_fp32_mix);

    for (size_t v = 0; v < visits.size(); ++v) {
        int i = visits[v].first;
        int pass_idx = visits[v].second;
        bool looped = (pass_idx > 0);
        const auto& lw = layers[i];
        auto& vc = caches[v];

        // Loop pass boundaries
        if (i == cfg.loop_core_start && !looped) {
            prelude_blocks = num_blocks;
            CHECK_CUDA(cudaMemcpyAsync(
                d_prelude_part, d_stack + (int64_t)num_blocks * stack_stride,
                (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            have_prelude_dest = false;
        } else if (i == cfg.loop_core_start && looped) {
            // bank[0] = stack[prelude_blocks + 1], bank[1] = stack[prelude_blocks + 2]
            CHECK_CUDA(cudaMemcpyAsync(
                d_bank, d_stack + (int64_t)(prelude_blocks + 1) * stack_stride,
                (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(
                d_bank + stack_stride, d_stack + (int64_t)(prelude_blocks + 2) * stack_stride,
                (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            num_blocks = prelude_blocks;
            CHECK_CUDA(cudaMemcpyAsync(
                d_stack + (int64_t)num_blocks * stack_stride, d_prelude_part,
                (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            if (!have_prelude_dest) {
                launch_attn_res(
                    d_stack, num_blocks, stack_stride,
                    d_prelude_part, nullptr,
                    attn_queries[i - 1], 1, nullptr,
                    use_bf16_ctrl ? d_prelude_dest_bf16 : nullptr,
                    use_bf16_ctrl ? nullptr : d_prelude_dest,
                    T, D, cfg.rms_norm_eps, stream);
                have_prelude_dest = true;
            }
            if (precompute_loop_msgs) {
                launch_attn_res(
                    d_bank, 1, stack_stride,
                    d_bank + stack_stride, nullptr,
                    message_queries, 4 * n_core, nullptr,
                    nullptr, d_messages, 1, D, cfg.rms_norm_eps, stream);
            }
        }

        __nv_bfloat16* partial = d_stack + (int64_t)num_blocks * stack_stride;

        // Capture DSpark auxiliary target hidden states at visits {5, 23, 41}
        if (dspark.loaded) {
            int aux_slot = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
            if (aux_slot >= 0) {
                CHECK_CUDA(cudaMemcpyAsync(
                    d_aux_states + (int64_t)aux_slot * stack_stride, partial,
                    (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            }
        }

        // 1. Attention inputs (q_in, k_in, v_in)
        mark_start();
        const __nv_bfloat16* q_in = nullptr;
        const __nv_bfloat16* k_in = nullptr;
        const __nv_bfloat16* v_in = nullptr;
        bool qkv_already_projected = false;

        if (looped) {
            const float* mq = message_queries + (int64_t)(i - cfg.loop_core_start) * 4 * D;
            const __nv_bfloat16* nw_q = lw.attn_norm;
            const __nv_bfloat16* nw_k = lw.is_local ? lw.attn_norm : (lw.attn_norm + D);
            const __nv_bfloat16* nw_v = lw.is_local ? lw.attn_norm : (lw.attn_norm + 2 * D);
            if (use_bf16_ctrl) {
                launch_attn_res(
                    d_bank, 1, stack_stride,
                    d_bank + stack_stride, nullptr,
                    mq, 4, nullptr,
                    d_messages_bf16, nullptr, T, D, cfg.rms_norm_eps, stream);
                const __nv_bfloat16* dest_q_b = nullptr;
                const __nv_bfloat16* dest_k_b = nullptr;
                const __nv_bfloat16* dest_v_b = nullptr;
                if (i == cfg.loop_core_start) {
                    dest_q_b = dest_k_b = dest_v_b = d_prelude_dest_bf16;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride,
                        partial, nullptr,
                        attn_queries[i - 1], nq, nullptr,
                        d_fp32_mix_bf16, nullptr, T, D, cfg.rms_norm_eps, stream);
                    dest_q_b = d_fp32_mix_bf16;
                    dest_k_b = lw.is_local ? d_fp32_mix_bf16 : (d_fp32_mix_bf16 + (int64_t)T * D);
                    dest_v_b = lw.is_local ? d_fp32_mix_bf16 : (d_fp32_mix_bf16 + (int64_t)2 * T * D);
                }
                const __nv_bfloat16* dests_b[3] = {dest_q_b, dest_k_b, dest_v_b};
                const __nv_bfloat16* nws_b[3] = {nw_q, nw_k, nw_v};
                if (lw.w_qrgs_mxfp8 != nullptr && (D & 31) == 0) {
                    for (int s = 0; s < 3; ++s) {
                        __nv_bfloat16* bf16_dst = d_attn_in + (int64_t)s * T * D;
                        launch_ctrl_pair_rms_down_tc_bf16(dests_b[s], d_messages_bf16 + (int64_t)s * T * D, lw.ctrl_down[s], d_ctrl_h, T, D, cfg.loop_gate_rank, 1e-6f, stream);
                        launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h, lw.ctrl_gain[s], lw.ctrl_forget[s], dests_b[s], d_messages_bf16 + (int64_t)s * T * D, nws_b[s], bf16_dst, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream, d_dense_x_fp8, d_dense_x_sc);
                        if (s == 0) {
                            linear_dense_mxfp8(nullptr, lw.w_qrgs_mxfp8, lw.w_qrgs_mxfp8_sc, d_qrgs, T, lw.qrgs_pad, D, true);
                        } else if (s == 1) {
                            linear_dense_mxfp8(nullptr, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_K, T, kv_dim, D, true);
                        } else {
                            linear_dense_mxfp8(nullptr, lw.w_kv_mxfp8 + (size_t)kv_dim * D, lw.w_kv_mxfp8_sc + (size_t)kv_dim * (D / 32), d_V, T, kv_dim, D, true);
                        }
                    }
                    qkv_already_projected = true;
                } else {
                    int64_t ch_stride = (int64_t)T * cfg.loop_gate_rank;
                    launch_ctrl_pair_rms_down_qkv_tc_bf16(
                        dests_b[0], dests_b[1], dests_b[2],
                        d_messages_bf16 + (int64_t)0 * T * D,
                        d_messages_bf16 + (int64_t)1 * T * D,
                        d_messages_bf16 + (int64_t)2 * T * D,
                        lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                        d_ctrl_h + 0 * ch_stride, d_ctrl_h + 1 * ch_stride, d_ctrl_h + 2 * ch_stride,
                        T, D, cfg.loop_gate_rank, 1e-6f, stream);
                    for (int s = 0; s < 3; ++s) {
                        launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h + (int64_t)s * ch_stride, lw.ctrl_gain[s], lw.ctrl_forget[s], dests_b[s], d_messages_bf16 + (int64_t)s * T * D, nws_b[s], d_attn_in + (int64_t)s * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
                    }
                }
            } else {
                const float* msg_layer = precompute_loop_msgs
                    ? (d_messages + (int64_t)(i - cfg.loop_core_start) * 4 * D)
                    : d_messages;
                if (!precompute_loop_msgs) {
                    launch_attn_res(
                        d_bank, 1, stack_stride,
                        d_bank + stack_stride, nullptr,
                        mq, 4, nullptr,
                        nullptr, d_messages, T, D, cfg.rms_norm_eps, stream);
                }

                const float* dest_q = nullptr;
                const float* dest_k = nullptr;
                const float* dest_v = nullptr;
                if (i == cfg.loop_core_start) {
                    dest_q = dest_k = dest_v = d_prelude_dest;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride,
                        partial, nullptr,
                        attn_queries[i - 1], nq, nullptr,
                        nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream);
                    dest_q = d_fp32_mix;
                    dest_k = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)T * D);
                    dest_v = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)2 * T * D);
                }

                if (T <= 8 && cfg.loop_gate_rank == 64 && (D & 3) == 0) {
                    launch_controller_qkv_small_t(
                        dest_q, dest_k, dest_v, msg_layer,
                        lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                        lw.ctrl_gain[0], lw.ctrl_gain[1], lw.ctrl_gain[2],
                        lw.ctrl_forget[0], lw.ctrl_forget[1], lw.ctrl_forget[2],
                        nw_q, nw_k, nw_v,
                        d_ctrl_h, d_ctrl_gain, d_attn_in,
                        T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
                } else {
                    run_controller(lw, 0, dest_q, msg_layer + (int64_t)0 * T * D, nw_q, d_attn_in + (int64_t)0 * T * D, T);
                    run_controller(lw, 1, dest_k, msg_layer + (int64_t)1 * T * D, nw_k, d_attn_in + (int64_t)1 * T * D, T);
                    run_controller(lw, 2, dest_v, msg_layer + (int64_t)2 * T * D, nw_v, d_attn_in + (int64_t)2 * T * D, T);
                }
            }
            q_in = d_attn_in + (int64_t)0 * T * D;
            k_in = d_attn_in + (int64_t)1 * T * D;
            v_in = d_attn_in + (int64_t)2 * T * D;
        } else if (i == 0) {
            launch_rmsnorm(partial, lw.attn_norm, d_attn_in, T, D, cfg.rms_norm_eps, stream);
            q_in = k_in = v_in = d_attn_in;
        } else {
            int nq = lw.is_local ? 1 : 3;
            launch_attn_res(
                d_stack, num_blocks, stack_stride,
                partial, nullptr,
                attn_queries[i - 1], nq, lw.attn_norm,
                d_attn_in, nullptr, T, D, cfg.rms_norm_eps, stream);
            q_in = d_attn_in;
            k_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)T * D);
            v_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)2 * T * D);
        }
        mark_end(prof_attn_res_ctrl_ms);

        // 2. Fused Attention Q/R/Gate/Sink + K/V projections (FP8 W8A16 for T<=8, BF16 Tensor Core for prefill)
        mark_start();
        int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;
        __nv_bfloat16* q_buf = d_Q;
        __nv_bfloat16* r_buf = d_R;
        __nv_bfloat16* gate_buf = d_gate;
        __nv_bfloat16* sinks_buf = d_sinks;
        __nv_bfloat16* k_buf = d_K;
        __nv_bfloat16* v_buf = d_V;
        int qrgs_stride = 0;
        // SealKV INT4+BMS global visits use their own prep/attention kernels, which
        // consume materialized rel_logits and write BF16 attention output.
        const bool use_sealkv = !lw.is_local && vc.sealkv.active();
        bool inline_rel = (!use_sealkv && T >= 16 && cfg.head_dim == 128 &&
                           cfg.num_attention_heads == cfg.num_key_value_heads * 3 &&
                           cfg.d_rel == 16);
        if (T == 1 && (D & 15) == 0 && ((lw.w_qrgs_fp4 && lw.w_kv_fp4) || (!lw.w_qrgs_fp4 && !lw.w_kv_fp4))) {
            if (lw.w_qrgs_fp4) {
                launch_nvfp4_qkv_gemv_t1(
                    q_in, k_in, v_in,
                    lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, lw.w_kv_fp4, lw.w_kv_fp4_sc,
                    d_qrgs, d_K, d_V, qrgs_dim, kv_dim, D, stream);
            } else {
                launch_fp8_qkv_gemv_t1(
                    q_in, k_in, v_in,
                    lw.w_qrgs_fp8, lw.w_qrgs_sc, lw.w_kv_fp8, lw.w_kv_sc,
                    d_qrgs, d_K, d_V, qrgs_dim, kv_dim, D, stream);
            }
            q_buf = d_qrgs;
            r_buf = d_qrgs + q_dim;
            gate_buf = d_qrgs + q_dim + r_dim;
            sinks_buf = d_qrgs + 2 * q_dim + r_dim;
            k_buf = d_K;
            v_buf = d_V;
        } else if (T <= 8) {
            if (lw.w_qrgs_fp4) {
                launch_nvfp4_w4a16_gemm(q_in, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, nullptr, T, qrgs_dim, D, stream);
            } else {
                launch_fp8_small_gemm(q_in, lw.w_qrgs_fp8, lw.w_qrgs_sc, d_qrgs, nullptr, T, qrgs_dim, D, stream);
            }
            if (T == 1) {
                q_buf = d_qrgs;
                r_buf = d_qrgs + q_dim;
                gate_buf = d_qrgs + q_dim + r_dim;
                sinks_buf = d_qrgs + 2 * q_dim + r_dim;
            } else {
                launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
            }
            if (k_in == v_in) {
                if (lw.w_kv_fp4) {
                    launch_nvfp4_w4a16_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_kv_out, nullptr, T, 2 * kv_dim, D, stream);
                } else {
                    launch_fp8_small_gemm(k_in, lw.w_kv_fp8, lw.w_kv_sc, d_kv_out, nullptr, T, 2 * kv_dim, D, stream);
                }
                if (T == 1) {
                    k_buf = d_kv_out;
                    v_buf = d_kv_out + kv_dim;
                } else {
                    launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
                }
            } else if (lw.w_kv_fp4) {
                launch_nvfp4_w4a16_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_K, nullptr, T, kv_dim, D, stream);
                launch_nvfp4_w4a16_gemm(v_in, lw.w_kv_fp4 + (int64_t)kv_dim * (D / 2), lw.w_kv_fp4_sc + (int64_t)kv_dim * (D / 16), d_V, nullptr, T, kv_dim, D, stream);
            } else {
                launch_fp8_small_gemm(k_in, lw.w_kv_fp8, lw.w_kv_sc, d_K, nullptr, T, kv_dim, D, stream);
                launch_fp8_small_gemm(v_in, lw.w_kv_fp8 + (int64_t)kv_dim * D, lw.w_kv_sc + kv_dim, d_V, nullptr, T, kv_dim, D, stream);
            }
        } else if (qkv_already_projected) {
            if (inline_rel) {
                q_buf = d_qrgs;
                r_buf = d_qrgs + q_dim;
                gate_buf = d_qrgs + q_dim + r_dim;
                sinks_buf = d_qrgs + 2 * q_dim + r_dim;
                qrgs_stride = lw.qrgs_pad;
            } else {
                launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream, lw.qrgs_pad);
            }
        } else if (T >= 8 && lw.w_qrgs_mxfp8 != nullptr) {
            linear_dense_mxfp8(q_in, lw.w_qrgs_mxfp8, lw.w_qrgs_mxfp8_sc, d_qrgs, T, lw.qrgs_pad, D, false);
            if (inline_rel) {
                q_buf = d_qrgs;
                r_buf = d_qrgs + q_dim;
                gate_buf = d_qrgs + q_dim + r_dim;
                sinks_buf = d_qrgs + 2 * q_dim + r_dim;
                qrgs_stride = lw.qrgs_pad;
            } else {
                launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream, lw.qrgs_pad);
            }
            if (k_in == v_in) {
                linear_dense_mxfp8(k_in, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_kv_out, T, 2 * kv_dim, D, k_in == q_in);
                launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
            } else {
                linear_dense_mxfp8(k_in, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_K, T, kv_dim, D, k_in == q_in);
                linear_dense_mxfp8(v_in, lw.w_kv_mxfp8 + (size_t)kv_dim * D, lw.w_kv_mxfp8_sc + (size_t)kv_dim * (D / 32), d_V, T, kv_dim, D, false);
            }
        } else {
            linear_dense_bf16_or_fp8(q_in, lw.w_qrgs, lw.w_qrgs_fp8, lw.w_qrgs_sc, d_qrgs, T, qrgs_dim, D);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
            if (k_in == v_in) {
                linear_dense_bf16_or_fp8(k_in, lw.w_kv, lw.w_kv_fp8, lw.w_kv_sc, d_kv_out, T, 2 * kv_dim, D);
                launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
            } else {
                linear_dense_bf16_or_fp8(k_in, lw.wk, lw.w_kv_fp8, lw.w_kv_sc, d_K, T, kv_dim, D);
                linear_dense_bf16_or_fp8(v_in, lw.wv, lw.w_kv_fp8 + (int64_t)kv_dim * D, lw.w_kv_sc + kv_dim, d_V, T, kv_dim, D);
            }
        }
        mark_end(prof_dense_proj_ms);

        mark_start();
        int64_t kv_slot_off = (int64_t)slot_id * vc.cap * kv_dim;
        __nv_bfloat16* slot_k_cache = vc.k_cache ? (vc.k_cache + kv_slot_off) : nullptr;
        __nv_bfloat16* slot_v_cache = vc.v_cache ? (vc.v_cache + kv_slot_off) : nullptr;
        int64_t sc_slot_off = (int64_t)slot_id * vc.cap * cfg.num_key_value_heads;
        uint8_t* slot_k_fp8 = (vc.k_cache_fp8 && lw.is_local) ? (vc.k_cache_fp8 + kv_slot_off) : vc.k_cache_fp8;
        uint8_t* slot_v_fp8 = (vc.v_cache_fp8 && lw.is_local) ? (vc.v_cache_fp8 + kv_slot_off) : vc.v_cache_fp8;
        float* slot_k_sc = (vc.k_scale_fp8 && lw.is_local) ? (vc.k_scale_fp8 + sc_slot_off) : vc.k_scale_fp8;
        float* slot_v_sc = (vc.v_scale_fp8 && lw.is_local) ? (vc.v_scale_fp8 + sc_slot_off) : vc.v_scale_fp8;
        const int32_t* slot_bt = (!lw.is_local) ? (d_block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
        __nv_bfloat16* slot_k_cs = vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim;
        __nv_bfloat16* slot_v_cs = vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim;
        __nv_bfloat16* slot_attn_cs = vc.attn_conv_state + (int64_t)slot_id * 3 * D;
        __nv_bfloat16* slot_mlp_cs = vc.mlp_conv_state + (int64_t)slot_id * 3 * D;

        __nv_bfloat16* k_snap = save_conv_snaps ? vc.k_conv_snap : nullptr;
        __nv_bfloat16* v_snap = save_conv_snaps ? vc.v_conv_snap : nullptr;
        if (lw.is_local && T <= 8 && cfg.head_dim == 128) {
            launch_sconv_static_kv_attn_prep(
                q_buf, k_buf, lw.k_sconv_w, slot_k_cs,
                v_buf, lw.v_sconv_w, slot_v_cs,
                r_buf, lw.q_clip_scale, lw.rel_clip_scale,
                slot_k_cache, slot_v_cache,
                start_pos, dev_pos, T, vc.cap,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps, stream,
                k_snap, v_snap,
                slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc);
        } else if (!lw.is_local && T == 1 && !save_conv_snaps && !use_sealkv && cfg.head_dim == 128 && (D & 7) == 0) {
            launch_sconv_dynamic_kv_attn_prep_t1(
                q_buf, k_in, lw.k_sconv_proj, k_buf, lw.k_sconv_w, slot_k_cs,
                v_in, lw.v_sconv_proj, v_buf, lw.v_sconv_w, slot_v_cs,
                r_buf, lw.q_clip_scale, lw.rel_clip_scale,
                slot_k_cache, slot_v_cache,
                start_pos, dev_pos, D,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt);
        } else {
            if (lw.is_local) {
                launch_sconv_static_kv(k_buf, lw.k_sconv_w, slot_k_cs, d_K_conv,
                                       v_buf, lw.v_sconv_w, slot_v_cs, d_V_conv,
                                       T, kv_dim, stream, k_snap, v_snap);
            } else {
                int dyn_dim = cfg.num_key_value_heads * 4;
                linear_bf16(k_in, lw.k_sconv_proj, d_dyn_w, T, dyn_dim, D);
                launch_sconv_dynamic(k_buf, lw.k_sconv_w, d_dyn_w, slot_k_cs, d_K_conv,
                                     T, cfg.num_key_value_heads, cfg.head_dim, stream, k_snap);
                linear_bf16(v_in, lw.v_sconv_proj, d_dyn_w, T, dyn_dim, D);
                launch_sconv_dynamic(v_buf, lw.v_sconv_w, d_dyn_w, slot_v_cs, d_V_conv,
                                     T, cfg.num_key_value_heads, cfg.head_dim, stream, v_snap);
            }

            if (use_sealkv) {
                launch_attn_prep_sealkv(
                    q_buf, d_K_conv, d_V_conv, r_buf,
                    lw.q_clip_scale, lw.rel_clip_scale, vc.sealkv,
                    start_pos, dev_pos, T,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                    cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                    cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps,
                    slot_bt, qrgs_stride, stream);
            } else {
                launch_attn_prep(
                    q_buf, d_K_conv, d_V_conv, r_buf,
                    lw.q_clip_scale, lw.rel_clip_scale,
                    slot_k_cache, slot_v_cache,
                    start_pos, dev_pos, T, vc.cap, lw.is_local,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                    cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                    cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                    slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt, qrgs_stride);
            }
        }

        static const bool disable_inline_verify_rel =
            (getenv("WARPGRID_NO_INLINE_VERIFY_REL") != nullptr && atoi(getenv("WARPGRID_NO_INLINE_VERIFY_REL")) != 0);
        bool inline_rel_verify = (!use_sealkv && has_fp8_tc && !disable_inline_verify_rel && T >= 1 && T <= 10 &&
                                  cfg.head_dim == 128 &&
                                  cfg.num_attention_heads == cfg.num_key_value_heads * 3 &&
                                  cfg.d_rel == 16 && cfg.rel_extent > 0 &&
                                  slot_k_fp8 != nullptr && slot_v_fp8 != nullptr &&
                                  d_split_scratch != nullptr && qrgs_stride == 0 &&
                                  (lw.is_local || slot_bt != nullptr));
        bool inline_rel_attn = inline_rel || inline_rel_verify;
        if (!inline_rel_attn) {
            if (T * cfg.num_attention_heads <= 256 && cfg.d_rel <= 32) {
                launch_rel_proj_small_t(r_buf, lw.rel_proj, d_rel_logits, T * cfg.num_attention_heads, cfg.d_rel, cfg.rel_extent, stream);
            } else {
                float alpha = 1.0f, beta = 0.0f;
                CHECK_CUBLAS(cublasGemmEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    cfg.rel_extent, T * cfg.num_attention_heads, cfg.d_rel,
                    &alpha,
                    lw.rel_proj, CUDA_R_16BF, cfg.rel_extent,
                    r_buf, CUDA_R_16BF, cfg.d_rel,
                    &beta,
                    d_rel_logits, CUDA_R_16BF, cfg.rel_extent,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
        }

        bool fused_attn_mxfp8 = (!use_sealkv && T >= 16 && lw.wo_mxfp8 != nullptr &&
                                 cfg.head_dim == 128 && cfg.num_attention_heads == cfg.num_key_value_heads * 3);
        if (use_sealkv) {
            launch_attention_sealkv(
                q_buf, vc.sealkv, d_rel_logits, gate_buf, sinks_buf, d_attn_raw, d_split_scratch,
                start_pos, dev_pos, T,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent,
                slot_bt, qrgs_stride, stream);
        } else {
            launch_attention(
                q_buf, slot_k_cache, slot_v_cache, inline_rel_attn ? nullptr : d_rel_logits, gate_buf, sinks_buf,
                fused_attn_mxfp8 ? nullptr : d_attn_raw,
                d_split_scratch, start_pos, dev_pos, T, vc.cap, lw.is_local, cfg.sliding_window_size,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt,
                inline_rel_attn ? r_buf : nullptr, inline_rel_attn ? lw.rel_proj : nullptr, qrgs_stride,
                fused_attn_mxfp8 ? d_dense_x_fp8 : nullptr, fused_attn_mxfp8 ? d_dense_x_sc : nullptr);
        }
        mark_end(prof_attn_sconv_ms);

        mark_start();
        bool fused_wo_sconv = (T == 1 && tp_size == 1 && !save_conv_snaps && D <= 4096 && (q_dim & 15) == 0);
        if (fused_wo_sconv) {
            if (lw.wo_fp4) {
                launch_nvfp4_w4a16_gemm(d_attn_raw, lw.wo_fp4, lw.wo_fp4_sc, d_attn_out, nullptr, 1, D, q_dim, stream,
                                        lw.attn_sconv_w, slot_attn_cs);
            } else {
                launch_fp8_small_gemm(d_attn_raw, lw.wo_fp8, lw.wo_sc, d_attn_out, nullptr, 1, D, q_dim, stream,
                                      lw.attn_sconv_w, slot_attn_cs);
            }
        } else if (T <= 8 && lw.wo_fp4) {
            launch_nvfp4_w4a16_gemm(d_attn_raw, lw.wo_fp4, lw.wo_fp4_sc, d_attn_proj, nullptr, T, D, q_dim, stream);
        } else if (T <= 8) {
            launch_fp8_small_gemm(d_attn_raw, lw.wo_fp8, lw.wo_sc, d_attn_proj, nullptr, T, D, q_dim, stream);
        } else if (T >= 8 && lw.wo_mxfp8 != nullptr) {
            linear_dense_mxfp8(d_attn_raw, lw.wo_mxfp8, lw.wo_mxfp8_sc, d_attn_proj, T, D, q_dim, fused_attn_mxfp8);
        } else {
            linear_dense_bf16_or_fp8(d_attn_raw, lw.wo, lw.wo_fp8, lw.wo_sc, d_attn_proj, T, D, q_dim);
        }
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_attn_proj, (size_t)T * D, stream);
        mark_end(prof_dense_proj_ms);

        if (!fused_wo_sconv) {
            mark_start();
            launch_sconv_static(d_attn_proj, lw.attn_sconv_w, slot_attn_cs, d_attn_out, T, D, stream,
                                save_conv_snaps ? vc.attn_conv_snap : nullptr);
            mark_end(prof_attn_sconv_ms);
        }

        // 7. MLP input AttnRes (+ loop controller if looped)
        mark_start();
        bool first = (i % cfg.n_layers_per_attn_res_block == 0);
        int mlp_n_stack = num_blocks + (first ? 1 : 0);
        const __nv_bfloat16* mlp_last = first ? d_attn_out : partial;
        const __nv_bfloat16* mlp_add = first ? nullptr : d_attn_out;

        if (looped) {
            if (use_bf16_ctrl) {
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride,
                    mlp_last, mlp_add,
                    mlp_queries[i], 1, nullptr,
                    d_fp32_mix_bf16, nullptr, T, D, cfg.rms_norm_eps, stream);
                launch_ctrl_pair_rms_down_tc_bf16(d_fp32_mix_bf16, d_messages_bf16 + (int64_t)3 * T * D, lw.ctrl_down[3], d_ctrl_h, T, D, cfg.loop_gate_rank, 1e-6f, stream);
                launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h, lw.ctrl_gain[3], lw.ctrl_forget[3], d_fp32_mix_bf16, d_messages_bf16 + (int64_t)3 * T * D, lw.mlp_norm, d_mlp_in, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
            } else {
                const float* msg_mlp = precompute_loop_msgs
                    ? (d_messages + (int64_t)(i - cfg.loop_core_start) * 4 * D + (int64_t)3 * D)
                    : (d_messages + (int64_t)3 * T * D);
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride,
                    mlp_last, mlp_add,
                    mlp_queries[i], 1, nullptr,
                    nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream);
                run_controller(lw, 3, d_fp32_mix, msg_mlp, lw.mlp_norm, d_mlp_in, T);
            }
        } else {
            launch_attn_res(
                d_stack, mlp_n_stack, stack_stride,
                mlp_last, mlp_add,
                mlp_queries[i], 1, lw.mlp_norm,
                d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);
        }
        mark_end(prof_attn_res_ctrl_ms);

        // 8. MoE router + experts + post-mlp sconv
        mark_start();
        if (T >= 16) {
            linear_bf16_to_fp32(d_mlp_in, lw.gate_weight, d_router_logits, T, cfg.n_routed_experts, D);
            launch_moe_router_topk(
                d_router_logits, lw.gate_bias, d_topk_ids, d_topk_weights,
                T, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
        } else {
            launch_moe_router(
                d_mlp_in, lw.gate_weight, lw.gate_bias,
                d_router_logits, d_topk_ids, d_topk_weights,
                T, D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
        }
        mark_end(prof_router_ms);

        mark_start();
        bool fused_mlp_sconv = false;
        static const bool use_tc_t8 = (getenv("WARPGRID_MOE_TC_T8") != nullptr && atoi(getenv("WARPGRID_MOE_TC_T8")) != 0);
        if (tier_mgr.active()) {
            tier_mgr.execute_layer_moe(
                i, d_mlp_in, d_topk_ids, d_topk_weights,
                d_exp_tok_idx, d_exp_gammas, d_moe_act, d_moe_out_fp32, d_mlp_raw,
                d_exp_w13_bf16, d_exp_w2_bf16, d_exp_x, d_exp_gu, d_exp_act, d_exp_down,
                T, cublas, stream);
            mark_end(prof_moe_nvfp4_ms);
        } else if (T >= moe_group_thresh || (use_tc_t8 && T >= 8 && !lw.is_mxfp8 && !lw.is_q3 && !lw.is_q2)) {
            run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, T);
            mark_end(lw.is_mxfp8 ? prof_moe_mxfp8_ms : prof_moe_nvfp4_ms);
        } else if (lw.is_q3) {
            launch_moe_q3(
                d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_hi, lw.w13_q_scale, lw.w13_q_min,
                lw.w2_weight, lw.w2_hi, lw.w2_q_scale, lw.w2_q_min,
                d_moe_act, d_mlp_raw,
                T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            mark_end(prof_moe_nvfp4_ms);
        } else if (lw.is_q2) {
            launch_moe_q2(
                d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_q_scale, lw.w13_q_min,
                lw.w2_weight, lw.w2_q_scale, lw.w2_q_min,
                d_moe_act, d_mlp_raw,
                T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            mark_end(prof_moe_nvfp4_ms);
        } else if (T >= 2 && T <= 8) {
            if (lw.is_mxfp8) {
                launch_moe_small_batch_mxfp8(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                    d_moe_uniq, d_moe_act, d_mlp_raw,
                    T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                mark_end(prof_moe_mxfp8_ms);
            } else {
                launch_moe_small_batch_nvfp4(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                    lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                    d_moe_uniq, d_moe_act, d_mlp_raw,
                    T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                mark_end(prof_moe_nvfp4_ms);
            }
        } else if (lw.is_mxfp8) {
            launch_moe_mxfp8(
                d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                d_moe_act, d_mlp_raw,
                T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            mark_end(prof_moe_mxfp8_ms);
        } else {
            fused_mlp_sconv = (T == 1 && tp_size == 1 && !save_conv_snaps && cfg.num_experts_per_tok == 8);
            __nv_bfloat16* moe_dst = d_mlp_raw;
            const __nv_bfloat16* res_a = nullptr;
            const __nv_bfloat16* res_b = nullptr;
            if (fused_mlp_sconv) {
                if (first) {
                    num_blocks += 1;
                    moe_dst = d_stack + (int64_t)num_blocks * stack_stride;
                    res_a = d_attn_out;
                } else {
                    moe_dst = partial;
                    res_a = partial;
                    res_b = d_attn_out;
                }
            }
            launch_moe_nvfp4(
                d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                d_moe_act, moe_dst,
                T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream,
                fused_mlp_sconv ? lw.mlp_sconv_w : nullptr,
                fused_mlp_sconv ? slot_mlp_cs : nullptr,
                res_a, res_b);
            mark_end(prof_moe_nvfp4_ms);
        }
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_mlp_raw, (size_t)T * D, stream);
        if (!fused_mlp_sconv) {
            mark_start();
            if (first) {
                num_blocks += 1;
                __nv_bfloat16* new_part = d_stack + (int64_t)num_blocks * stack_stride;
                launch_sconv_static(d_mlp_raw, lw.mlp_sconv_w, slot_mlp_cs, new_part, T, D, stream,
                                    save_conv_snaps ? vc.mlp_conv_snap : nullptr, d_attn_out, nullptr);
            } else {
                launch_sconv_static(d_mlp_raw, lw.mlp_sconv_w, slot_mlp_cs, partial, T, D, stream,
                                    save_conv_snaps ? vc.mlp_conv_snap : nullptr, partial, d_attn_out);
            }
            mark_end(prof_attn_sconv_ms);
        }
    }

    // Final AttnRes + norm -> d_mlp_in[T, D]
    mark_start();
    __nv_bfloat16* final_part = d_stack + (int64_t)num_blocks * stack_stride;
    launch_attn_res(
        d_stack, num_blocks, stack_stride,
        final_part, nullptr,
        output_query, 1, final_norm_w,
        d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);

    if (dspark.loaded) {
        // Visit 48 aux feature = final norm output (d_mlp_in)
        CHECK_CUDA(cudaMemcpyAsync(
            d_aux_states + (int64_t)3 * stack_stride, d_mlp_in,
            (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }

    if (!save_conv_snaps) {
        const __nv_bfloat16* last_h = d_mlp_in + (int64_t)(T - 1) * D;
        if (unembed_fp4) {
            launch_nvfp4_w4a16_gemm(last_h, unembed_fp4, unembed_fp4_sc, nullptr, d_logits, 1, vocab_local, D, stream);
        } else {
            launch_fp8_small_gemm(last_h, unembed_fp8, unembed_sc, nullptr, d_logits, 1, vocab_local, D, stream);
        }
    } else if (unembed_fp4) {
        launch_nvfp4_w4a16_gemm(d_mlp_in, unembed_fp4, unembed_fp4_sc, nullptr, d_logits, T, vocab_local, D, stream);
    } else if (T <= 8) {
        launch_fp8_small_gemm(d_mlp_in, unembed_fp8, unembed_sc, nullptr, d_logits, T, vocab_local, D, stream);
    } else {
        linear_unembed_to_fp32(d_mlp_in, d_logits, T);
    }
    mark_end(prof_lm_head_ms);

    if (profile_stages) {
        prof_steps += 1;
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
}

void Inkling2Model::tp_reduce_argmax(int M, int32_t* h_out_tokens) {
    if (tp_size <= 1) {
        CHECK_CUDA(cudaMemcpyAsync(h_out_tokens, d_out_token, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return;
    }
    std::vector<float> h_vals((size_t)M);
    CHECK_CUDA(cudaMemcpyAsync(h_out_tokens, d_out_token, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_vals.data(), d_out_val, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    tp_comm.check_health();
    struct ArgmaxPair { float val; int32_t id; };
    std::vector<ArgmaxPair> pairs((size_t)M);
    for (int m = 0; m < M; ++m) pairs[(size_t)m] = {h_vals[(size_t)m], h_out_tokens[m]};
    if (tp_rank > 0) {
        tp_comm.ctrl.send_to_master(pairs.data(), pairs.size() * sizeof(ArgmaxPair));
        return;
    }
    std::vector<ArgmaxPair> rpairs((size_t)M);
    for (int w = 0; w < tp_size - 1; ++w) {
        tp_comm.ctrl.recv_from_worker(w, rpairs.data(), rpairs.size() * sizeof(ArgmaxPair));
        for (int m = 0; m < M; ++m) {
            if (rpairs[(size_t)m].val > pairs[(size_t)m].val ||
                (rpairs[(size_t)m].val == pairs[(size_t)m].val && rpairs[(size_t)m].id < pairs[(size_t)m].id)) {
                pairs[(size_t)m] = rpairs[(size_t)m];
            }
        }
    }
    for (int m = 0; m < M; ++m) h_out_tokens[m] = pairs[(size_t)m].id;
}

void Inkling2Model::tp_gather_logits(int M, const float* d_local_logits, int rows_offset, std::vector<float>& h_logits) {
    const size_t V = (size_t)cfg.unpadded_vocab_size;
    if (tp_size <= 1) {
        CHECK_CUDA(cudaMemcpyAsync(h_logits.data() + (size_t)rows_offset * V, d_local_logits,
                                   (size_t)M * V * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return;
    }
    std::vector<float> local_buf((size_t)M * (size_t)vocab_local);
    CHECK_CUDA(cudaMemcpyAsync(local_buf.data(), d_local_logits,
                               local_buf.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    tp_comm.check_health();
    if (tp_rank > 0) {
        tp_comm.ctrl.send_to_master(local_buf.data(), local_buf.size() * sizeof(float));
        return;
    }
    for (int m = 0; m < M; ++m) {
        std::memcpy(h_logits.data() + (size_t)(rows_offset + m) * V + (size_t)vocab_start,
                    local_buf.data() + (size_t)m * (size_t)vocab_local,
                    (size_t)vocab_local * sizeof(float));
    }
    int v_per_rank = (cfg.unpadded_vocab_size + tp_size - 1) / tp_size;
    std::vector<float> rbuf;
    for (int w = 0; w < tp_size - 1; ++w) {
        int r = w + 1;
        int r_start = r * v_per_rank;
        int r_len = std::max(0, std::min(cfg.unpadded_vocab_size - r_start, v_per_rank));
        rbuf.resize((size_t)M * (size_t)r_len);
        tp_comm.ctrl.recv_from_worker(w, rbuf.data(), rbuf.size() * sizeof(float));
        for (int m = 0; m < M; ++m) {
            std::memcpy(h_logits.data() + (size_t)(rows_offset + m) * V + (size_t)r_start,
                        rbuf.data() + (size_t)m * (size_t)r_len,
                        (size_t)r_len * sizeof(float));
        }
    }
}

void Inkling2Model::tp_collect_sampled_shards(
    int M, std::vector<SampledRowSummary>& all_sums, std::vector<SampledCand>& all_cands)
{
    SampledRowSummary* local_sums_ptr = h_sampled_sums_pin;
    SampledCand* local_cands_ptr = h_sampled_cands_pin;
    CHECK_CUDA(cudaMemcpyAsync(
        local_sums_ptr, d_sampled_summaries,
        (size_t)M * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(
        local_cands_ptr, d_sampled_cands,
        (size_t)M * kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    tp_comm.check_health();

    if (tp_size <= 1) {
        all_sums.assign(local_sums_ptr, local_sums_ptr + (size_t)M);
        all_cands.assign(local_cands_ptr, local_cands_ptr + (size_t)M * kSampledVerifyMaxCand);
        return;
    }

    if (tp_rank > 0) {
        size_t total_cnt = 0;
        for (int m = 0; m < M; ++m) {
            if (local_sums_ptr[m].count > 0 && local_sums_ptr[m].count <= kSampledVerifyMaxCand) {
                total_cnt += (size_t)local_sums_ptr[m].count;
            }
        }
        size_t sums_bytes = (size_t)M * sizeof(SampledRowSummary);
        size_t cands_bytes = total_cnt * sizeof(SampledCand);
        std::vector<uint8_t> wire(sums_bytes + cands_bytes);
        std::memcpy(wire.data(), local_sums_ptr, sums_bytes);
        if (total_cnt > 0) {
            uint8_t* dst = wire.data() + sums_bytes;
            for (int m = 0; m < M; ++m) {
                int cnt = local_sums_ptr[m].count;
                if (cnt > 0 && cnt <= kSampledVerifyMaxCand) {
                    const SampledCand* src = local_cands_ptr + (size_t)m * kSampledVerifyMaxCand;
                    std::memcpy(dst, src, (size_t)cnt * sizeof(SampledCand));
                    dst += (size_t)cnt * sizeof(SampledCand);
                }
            }
        }
        tp_comm.ctrl.send_to_master(wire.data(), wire.size());
        return;
    }

    all_sums.resize((size_t)tp_size * (size_t)M);
    all_cands.resize((size_t)tp_size * (size_t)M * kSampledVerifyMaxCand);
    std::memcpy(all_sums.data(), local_sums_ptr, (size_t)M * sizeof(SampledRowSummary));
    std::memcpy(all_cands.data(), local_cands_ptr, (size_t)M * kSampledVerifyMaxCand * sizeof(SampledCand));

    std::vector<SampledCand> packed;
    for (int w = 0; w < tp_size - 1; ++w) {
        int s = w + 1;
        SampledRowSummary* dst_sums = all_sums.data() + (size_t)s * (size_t)M;
        tp_comm.ctrl.recv_from_worker(w, dst_sums, (size_t)M * sizeof(SampledRowSummary));
        size_t total_cnt = 0;
        for (int m = 0; m < M; ++m) {
            if (dst_sums[m].count > 0 && dst_sums[m].count <= kSampledVerifyMaxCand) {
                total_cnt += (size_t)dst_sums[m].count;
            }
        }
        if (total_cnt > 0) {
            packed.resize(total_cnt);
            tp_comm.ctrl.recv_from_worker(w, packed.data(), total_cnt * sizeof(SampledCand));
            size_t off = 0;
            for (int m = 0; m < M; ++m) {
                int cnt = dst_sums[m].count;
                if (cnt > 0 && cnt <= kSampledVerifyMaxCand) {
                    SampledCand* dst = all_cands.data() + ((size_t)s * (size_t)M + (size_t)m) * kSampledVerifyMaxCand;
                    std::memcpy(dst, packed.data() + off, (size_t)cnt * sizeof(SampledCand));
                    off += (size_t)cnt;
                }
            }
        }
    }
}

int32_t Inkling2Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardGreedy;
        c.T = T;
        c.start_pos = start_pos;
        c.slot_id = slot_id;
        tp_comm.ctrl.broadcast_cmd(c, std::vector<int32_t>(h_tokens, h_tokens + T), {}, {});
    }
    if (T == 1 && slot_id == 0 && use_cuda_graph && !profile_stages && tp_comm.can_capture_graph(1, cfg.hidden_size)) {
        CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!graph_captured) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_internal(nullptr, 1, 0, 0);
            launch_batched_argmax_val(d_logits, d_out_token, d_out_val, 1, vocab_local, vocab_start, cfg.final_logit_softcapping, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &decode_graph));
            CHECK_CUDA(cudaGraphInstantiate(&decode_graph_exec, decode_graph, nullptr, nullptr, 0));
            graph_captured = true;
            fprintf(stderr, "[warpgrid] Captured T=1 decode CUDA graph!\n");
        }
        CHECK_CUDA(cudaGraphLaunch(decode_graph_exec, stream));
        tp_comm.check_health();
        int32_t next_tok = 0;
        tp_reduce_argmax(1, &next_tok);
        return next_tok;
    }
    forward_internal(h_tokens, T, start_pos, slot_id);
    launch_batched_argmax_val(d_logits, d_out_token, d_out_val, 1, vocab_local, vocab_start, cfg.final_logit_softcapping, stream);
    int32_t next_tok = 0;
    tp_reduce_argmax(1, &next_tok);
    return next_tok;
}

void Inkling2Model::forward_batch_decode_internal(int B) {
    int D = cfg.hidden_size;
    int stack_stride = max_batch_tokens * D;
    int q_dim = cfg.num_attention_heads * cfg.head_dim;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int r_dim = cfg.num_attention_heads * cfg.d_rel;

    launch_embed_norm(d_tokens, embed_w, embed_norm_w, d_stack, B, D, cfg.rms_norm_eps, stream);

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool have_prelude_dest = false;
    bool use_bf16_ctrl = (B > 8 && cfg.loop_gate_rank == 64 && (D & 63) == 0);
    __nv_bfloat16* d_messages_bf16 = reinterpret_cast<__nv_bfloat16*>(d_messages);
    __nv_bfloat16* d_fp32_mix_bf16 = reinterpret_cast<__nv_bfloat16*>(d_fp32_mix);
    __nv_bfloat16* d_prelude_dest_bf16 = reinterpret_cast<__nv_bfloat16*>(d_prelude_dest);

    for (size_t v = 0; v < visits.size(); ++v) {
        int i = visits[v].first;
        int pass_idx = visits[v].second;
        bool looped = (pass_idx > 0);
        const auto& lw = layers[i];
        auto& vc = caches[v];

        if (i == cfg.loop_core_start && !looped) {
            prelude_blocks = num_blocks;
            CHECK_CUDA(cudaMemcpyAsync(d_prelude_part, d_stack + (int64_t)num_blocks * stack_stride,
                (size_t)B * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            have_prelude_dest = false;
        } else if (i == cfg.loop_core_start && looped) {
            CHECK_CUDA(cudaMemcpyAsync(d_bank, d_stack + (int64_t)(prelude_blocks + 1) * stack_stride,
                (size_t)B * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_bank + stack_stride, d_stack + (int64_t)(prelude_blocks + 2) * stack_stride,
                (size_t)B * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            num_blocks = prelude_blocks;
            CHECK_CUDA(cudaMemcpyAsync(d_stack + (int64_t)num_blocks * stack_stride, d_prelude_part,
                (size_t)B * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            if (!have_prelude_dest) {
                if (use_bf16_ctrl) {
                    launch_attn_res(d_stack, num_blocks, stack_stride, d_prelude_part, nullptr,
                        attn_queries[i - 1], 1, nullptr, d_prelude_dest_bf16, nullptr, B, D, cfg.rms_norm_eps, stream);
                } else {
                    launch_attn_res(d_stack, num_blocks, stack_stride, d_prelude_part, nullptr,
                        attn_queries[i - 1], 1, nullptr, nullptr, d_prelude_dest, B, D, cfg.rms_norm_eps, stream);
                }
                have_prelude_dest = true;
            }
        }

        __nv_bfloat16* partial = d_stack + (int64_t)num_blocks * stack_stride;
        if (dspark.loaded) {
            int aux_tap = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
            if (aux_tap >= 0) {
                CHECK_CUDA(cudaMemcpyAsync(
                    d_aux_states + (int64_t)aux_tap * stack_stride, partial,
                    (size_t)B * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            }
        }
        const __nv_bfloat16 *q_in, *k_in, *v_in;
        if (looped) {
            const float* mq = message_queries + (int64_t)(i - cfg.loop_core_start) * 4 * D;
            const __nv_bfloat16* nw_q = lw.attn_norm;
            const __nv_bfloat16* nw_k = lw.is_local ? lw.attn_norm : (lw.attn_norm + D);
            const __nv_bfloat16* nw_v = lw.is_local ? lw.attn_norm : (lw.attn_norm + 2 * D);
            if (use_bf16_ctrl) {
                launch_attn_res(d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                    mq, 4, nullptr, d_messages_bf16, nullptr, B, D, cfg.rms_norm_eps, stream);
                const __nv_bfloat16 *dest_q_b, *dest_k_b, *dest_v_b;
                if (i == cfg.loop_core_start) {
                    dest_q_b = dest_k_b = dest_v_b = d_prelude_dest_bf16;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    launch_attn_res(d_stack, num_blocks, stack_stride, partial, nullptr,
                        attn_queries[i - 1], nq, nullptr, d_fp32_mix_bf16, nullptr, B, D, cfg.rms_norm_eps, stream);
                    dest_q_b = d_fp32_mix_bf16;
                    dest_k_b = lw.is_local ? d_fp32_mix_bf16 : (d_fp32_mix_bf16 + (int64_t)B * D);
                    dest_v_b = lw.is_local ? d_fp32_mix_bf16 : (d_fp32_mix_bf16 + (int64_t)2 * B * D);
                }
                const __nv_bfloat16* dests_b[3] = {dest_q_b, dest_k_b, dest_v_b};
                const __nv_bfloat16* nws_b[3] = {nw_q, nw_k, nw_v};
                int64_t ch_stride = (int64_t)B * cfg.loop_gate_rank;
                launch_ctrl_pair_rms_down_qkv_tc_bf16(
                    dests_b[0], dests_b[1], dests_b[2],
                    d_messages_bf16 + (int64_t)0 * B * D,
                    d_messages_bf16 + (int64_t)1 * B * D,
                    d_messages_bf16 + (int64_t)2 * B * D,
                    lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                    d_ctrl_h + 0 * ch_stride, d_ctrl_h + 1 * ch_stride, d_ctrl_h + 2 * ch_stride,
                    B, D, cfg.loop_gate_rank, 1e-6f, stream);
                for (int s = 0; s < 3; ++s) {
                    launch_ctrl_up_blend_rmsnorm_tc_bf16(
                        d_ctrl_h + (int64_t)s * ch_stride, lw.ctrl_gain[s], lw.ctrl_forget[s],
                        dests_b[s], d_messages_bf16 + (int64_t)s * B * D, nws_b[s],
                        d_attn_in + (int64_t)s * B * D, B, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
                }
            } else {
                launch_attn_res(d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                    mq, 4, nullptr, nullptr, d_messages, B, D, cfg.rms_norm_eps, stream);
                const float *dest_q, *dest_k, *dest_v;
                if (i == cfg.loop_core_start) {
                    dest_q = dest_k = dest_v = d_prelude_dest;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    launch_attn_res(d_stack, num_blocks, stack_stride, partial, nullptr,
                        attn_queries[i - 1], nq, nullptr, nullptr, d_fp32_mix, B, D, cfg.rms_norm_eps, stream);
                    dest_q = d_fp32_mix;
                    dest_k = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)B * D);
                    dest_v = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)2 * B * D);
                }
                if (B <= 8 && cfg.loop_gate_rank == 64 && (D & 3) == 0) {
                    launch_controller_qkv_small_t(
                        dest_q, dest_k, dest_v, d_messages,
                        lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                        lw.ctrl_gain[0], lw.ctrl_gain[1], lw.ctrl_gain[2],
                        lw.ctrl_forget[0], lw.ctrl_forget[1], lw.ctrl_forget[2],
                        nw_q, nw_k, nw_v,
                        d_ctrl_h, d_ctrl_gain, d_attn_in,
                        B, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
                } else {
                    run_controller(lw, 0, dest_q, d_messages + (int64_t)0 * B * D, nw_q, d_attn_in + (int64_t)0 * B * D, B);
                    run_controller(lw, 1, dest_k, d_messages + (int64_t)1 * B * D, nw_k, d_attn_in + (int64_t)1 * B * D, B);
                    run_controller(lw, 2, dest_v, d_messages + (int64_t)2 * B * D, nw_v, d_attn_in + (int64_t)2 * B * D, B);
                }
            }
            q_in = d_attn_in; k_in = d_attn_in + (int64_t)B * D; v_in = d_attn_in + (int64_t)2 * B * D;
        } else if (i == 0) {
            launch_rmsnorm(partial, lw.attn_norm, d_attn_in, B, D, cfg.rms_norm_eps, stream);
            q_in = k_in = v_in = d_attn_in;
        } else {
            int nq = lw.is_local ? 1 : 3;
            launch_attn_res(d_stack, num_blocks, stack_stride, partial, nullptr,
                attn_queries[i - 1], nq, lw.attn_norm, d_attn_in, nullptr, B, D, cfg.rms_norm_eps, stream);
            q_in = d_attn_in;
            k_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)B * D);
            v_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)2 * B * D);
        }

        int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;
        bool use_tc = use_tensor_core_batch_decode(B);
        bool use_fp4_tc_dense = (use_tc && B >= 32 && lw.w_qrgs_fp4 != nullptr && has_blackwell_tc && (D % 128) == 0);
        if (use_fp4_tc_dense) {
            launch_nvfp4_w4a4_gemm(q_in, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, nullptr, B, qrgs_dim, D, stream);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, B, q_dim, r_dim, cfg.num_attention_heads, stream);
        } else if (use_tc) {
            linear_dense_bf16_or_fp8(q_in, lw.w_qrgs, lw.w_qrgs_fp8, lw.w_qrgs_sc, d_qrgs, B, qrgs_dim, D);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, B, q_dim, r_dim, cfg.num_attention_heads, stream);
        } else if (lw.w_qrgs_fp4) {
            launch_nvfp4_w4a16_gemm(q_in, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, nullptr, B, qrgs_dim, D, stream);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, B, q_dim, r_dim, cfg.num_attention_heads, stream);
        } else {
            launch_fp8_small_gemm(q_in, lw.w_qrgs_fp8, lw.w_qrgs_sc, d_qrgs, nullptr, B, qrgs_dim, D, stream);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, B, q_dim, r_dim, cfg.num_attention_heads, stream);
        }
        if (k_in == v_in) {
            if (use_fp4_tc_dense && lw.w_kv_fp4 != nullptr) {
                launch_nvfp4_w4a4_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_kv_out, nullptr, B, 2 * kv_dim, D, stream);
            } else if (use_tc) {
                linear_dense_bf16_or_fp8(k_in, lw.w_kv, lw.w_kv_fp8, lw.w_kv_sc, d_kv_out, B, 2 * kv_dim, D);
            } else if (lw.w_kv_fp4) {
                launch_nvfp4_w4a16_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_kv_out, nullptr, B, 2 * kv_dim, D, stream);
            } else {
                launch_fp8_small_gemm(k_in, lw.w_kv_fp8, lw.w_kv_sc, d_kv_out, nullptr, B, 2 * kv_dim, D, stream);
            }
            launch_split_kv(d_kv_out, d_K, d_V, B, kv_dim, stream);
        } else if (use_fp4_tc_dense && lw.w_kv_fp4 != nullptr) {
            launch_nvfp4_w4a4_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_K, nullptr, B, kv_dim, D, stream);
            launch_nvfp4_w4a4_gemm(v_in, lw.w_kv_fp4 + (int64_t)kv_dim * (D / 2), lw.w_kv_fp4_sc + (int64_t)kv_dim * (D / 16), d_V, nullptr, B, kv_dim, D, stream);
        } else if (use_tc) {
            linear_dense_bf16_or_fp8(k_in, lw.wk, lw.w_kv_fp8, lw.w_kv_sc, d_K, B, kv_dim, D);
            linear_dense_bf16_or_fp8(v_in, lw.wv, lw.w_kv_fp8 + (int64_t)kv_dim * D, lw.w_kv_sc + kv_dim, d_V, B, kv_dim, D);
        } else if (lw.w_kv_fp4) {
            launch_nvfp4_w4a16_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_K, nullptr, B, kv_dim, D, stream);
            launch_nvfp4_w4a16_gemm(v_in, lw.w_kv_fp4 + (int64_t)kv_dim * (D / 2), lw.w_kv_fp4_sc + (int64_t)kv_dim * (D / 16), d_V, nullptr, B, kv_dim, D, stream);
        } else {
            launch_fp8_small_gemm(k_in, lw.w_kv_fp8, lw.w_kv_sc, d_K, nullptr, B, kv_dim, D, stream);
            launch_fp8_small_gemm(v_in, lw.w_kv_fp8 + (int64_t)kv_dim * D, lw.w_kv_sc + kv_dim, d_V, nullptr, B, kv_dim, D, stream);
        }

        if (lw.is_local) {
            launch_sconv_static_kv_batched(d_K, lw.k_sconv_w, vc.k_conv_state, d_K_conv,
                                           d_V, lw.v_sconv_w, vc.v_conv_state, d_V_conv,
                                           d_batch_slots, B, kv_dim, stream);
        } else {
            int dyn_dim = cfg.num_key_value_heads * 4;
            linear_bf16(k_in, lw.k_sconv_proj, d_dyn_w, B, dyn_dim, D);
            launch_sconv_dynamic_batched(d_K, lw.k_sconv_w, d_dyn_w, vc.k_conv_state, d_batch_slots, d_K_conv,
                                         B, cfg.num_key_value_heads, cfg.head_dim, stream);
            linear_bf16(v_in, lw.v_sconv_proj, d_dyn_w, B, dyn_dim, D);
            launch_sconv_dynamic_batched(d_V, lw.v_sconv_w, d_dyn_w, vc.v_conv_state, d_batch_slots, d_V_conv,
                                         B, cfg.num_key_value_heads, cfg.head_dim, stream);
        }

        const bool use_sealkv = !lw.is_local && vc.sealkv.active();
        if (use_sealkv) {
            launch_attn_prep_sealkv_batched(
                d_Q, d_K_conv, d_V_conv, d_R, lw.q_clip_scale, lw.rel_clip_scale, vc.sealkv,
                d_batch_slots, d_batch_pos, B,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps,
                d_block_tables, max_blocks_per_seq, stream);
        } else {
            launch_attn_prep_batched(
                d_Q, d_K_conv, d_V_conv, d_R, lw.q_clip_scale, lw.rel_clip_scale,
                vc.k_cache, vc.v_cache, d_batch_slots, d_batch_pos,
                B, vc.cap, lw.is_local, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                d_block_tables, max_blocks_per_seq);
        }

        if (B * cfg.num_attention_heads <= 256 && cfg.d_rel <= 32) {
            launch_rel_proj_small_t(d_R, lw.rel_proj, d_rel_logits, B * cfg.num_attention_heads, cfg.d_rel, cfg.rel_extent, stream);
        } else {
            float alpha = 1.0f, beta = 0.0f;
            CHECK_CUBLAS(cublasGemmEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                cfg.rel_extent, B * cfg.num_attention_heads, cfg.d_rel,
                &alpha, lw.rel_proj, CUDA_R_16BF, cfg.rel_extent,
                d_R, CUDA_R_16BF, cfg.d_rel, &beta,
                d_rel_logits, CUDA_R_16BF, cfg.rel_extent, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }

        if (use_sealkv) {
            launch_attention_sealkv_batched(
                d_Q, vc.sealkv, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                d_batch_slots, d_batch_pos, B,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent,
                d_block_tables, max_blocks_per_seq, stream);
        } else {
            launch_attention_batched(
                d_Q, vc.k_cache, vc.v_cache, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                d_batch_slots, d_batch_pos, B, vc.cap, lw.is_local, cfg.sliding_window_size,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                d_block_tables, max_blocks_per_seq,
                d_split_scratch, split_scratch_slots);
        }
        if (use_fp4_tc_dense && lw.wo_fp4 != nullptr && (q_dim % 128) == 0) {
            launch_nvfp4_w4a4_gemm(d_attn_raw, lw.wo_fp4, lw.wo_fp4_sc, d_attn_proj, nullptr, B, D, q_dim, stream);
        } else if (use_tc) {
            linear_dense_bf16_or_fp8(d_attn_raw, lw.wo, lw.wo_fp8, lw.wo_sc, d_attn_proj, B, D, q_dim);
        } else if (lw.wo_fp4) {
            launch_nvfp4_w4a16_gemm(d_attn_raw, lw.wo_fp4, lw.wo_fp4_sc, d_attn_proj, nullptr, B, D, q_dim, stream);
        } else {
            launch_fp8_small_gemm(d_attn_raw, lw.wo_fp8, lw.wo_sc, d_attn_proj, nullptr, B, D, q_dim, stream);
        }
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_attn_proj, (size_t)B * D, stream);
        launch_sconv_static_batched(d_attn_proj, lw.attn_sconv_w, vc.attn_conv_state, d_batch_slots, d_attn_out, B, D, stream);

        bool first = (i % cfg.n_layers_per_attn_res_block == 0);
        int mlp_n_stack = num_blocks + (first ? 1 : 0);
        const __nv_bfloat16* mlp_last = first ? d_attn_out : partial;
        const __nv_bfloat16* mlp_add = first ? nullptr : d_attn_out;
        if (looped) {
            if (use_bf16_ctrl) {
                launch_attn_res(d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                    mlp_queries[i], 1, nullptr, d_fp32_mix_bf16, nullptr, B, D, cfg.rms_norm_eps, stream);
                launch_ctrl_pair_rms_down_tc_bf16(d_fp32_mix_bf16, d_messages_bf16 + (int64_t)3 * B * D,
                    lw.ctrl_down[3], d_ctrl_h, B, D, cfg.loop_gate_rank, 1e-6f, stream);
                launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h, lw.ctrl_gain[3], lw.ctrl_forget[3],
                    d_fp32_mix_bf16, d_messages_bf16 + (int64_t)3 * B * D, lw.mlp_norm,
                    d_mlp_in, B, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
            } else {
                launch_attn_res(d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                    mlp_queries[i], 1, nullptr, nullptr, d_fp32_mix, B, D, cfg.rms_norm_eps, stream);
                run_controller(lw, 3, d_fp32_mix, d_messages + (int64_t)3 * B * D, lw.mlp_norm, d_mlp_in, B);
            }
        } else {
            launch_attn_res(d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                mlp_queries[i], 1, lw.mlp_norm, d_mlp_in, nullptr, B, D, cfg.rms_norm_eps, stream);
        }

        launch_moe_router(d_mlp_in, lw.gate_weight, lw.gate_bias, d_router_logits, d_topk_ids, d_topk_weights,
                          B, D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
        if (tier_mgr.active()) {
            tier_mgr.execute_layer_moe(
                i, d_mlp_in, d_topk_ids, d_topk_weights,
                d_exp_tok_idx, d_exp_gammas, d_moe_act, d_moe_out_fp32, d_mlp_raw,
                d_exp_w13_bf16, d_exp_w2_bf16, d_exp_x, d_exp_gu, d_exp_act, d_exp_down,
                B, cublas, stream);
        } else if (lw.is_q3) {
            if (use_tc) run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, B);
            else launch_moe_q3(d_mlp_in, d_topk_ids, d_topk_weights,
                               lw.w13_weight, lw.w13_hi, lw.w13_q_scale, lw.w13_q_min,
                               lw.w2_weight, lw.w2_hi, lw.w2_q_scale, lw.w2_q_min,
                               d_moe_act, d_mlp_raw, B, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                               cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else if (lw.is_q2) {
            if (use_tc) run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, B);
            else launch_moe_q2(d_mlp_in, d_topk_ids, d_topk_weights,
                               lw.w13_weight, lw.w13_q_scale, lw.w13_q_min,
                               lw.w2_weight, lw.w2_q_scale, lw.w2_q_min,
                               d_moe_act, d_mlp_raw, B, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                               cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else if (B == 1) {
            if (lw.is_mxfp8) {
                launch_moe_mxfp8(d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                    d_moe_act, d_mlp_raw, 1, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            } else {
                launch_moe_nvfp4(d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                    lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                    d_moe_act, d_mlp_raw, 1, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            }
        } else if (use_tc || (B >= 8 && has_blackwell_tc && cfg.n_routed_experts <= 128 && (D % 128) == 0 && (cfg.intermediate_size % 64) == 0)) {
            static const bool disable_batch_fused_tc = (getenv("WARPGRID_MOE_NO_FUSED_TC") != nullptr && atoi(getenv("WARPGRID_MOE_NO_FUSED_TC")) != 0);
            if (!disable_batch_fused_tc && has_blackwell_tc && cfg.n_routed_experts <= 128 && (D % 128) == 0 && (cfg.intermediate_size % 64) == 0) {
                uint8_t* act_q = reinterpret_cast<uint8_t*>(d_moe_act_bf16);
                uint8_t* act_sc = act_q + (size_t)B * cfg.num_experts_per_tok * cfg.intermediate_size;
                if (lw.is_mxfp8) {
                    launch_moe_fused_tc_mxfp8(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                        d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                        d_exp_x_fp4, d_exp_x_scale, act_q, act_sc, d_moe_out_fp32, d_mlp_raw,
                        B, D, cfg.intermediate_size, cfg.n_routed_experts, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                } else {
                    launch_moe_fused_tc_nvfp4(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                        lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                        d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                        d_exp_x_fp4, d_exp_x_scale, act_q, act_sc, d_moe_out_fp32, d_mlp_raw,
                        B, D, cfg.intermediate_size, cfg.n_routed_experts, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                }
            } else if (!use_tc) {
                if (lw.is_mxfp8) {
                    launch_moe_small_batch_mxfp8(d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                        d_moe_uniq, d_moe_act, d_mlp_raw, B, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                } else {
                    launch_moe_small_batch_nvfp4(d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                        lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                        d_moe_uniq, d_moe_act, d_mlp_raw, B, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                }
            } else if (use_worklist_batch_decode_moe(B, cfg.n_routed_experts, D, cfg.intermediate_size)) {
                if (lw.is_mxfp8) {
                    launch_moe_worklist_mxfp8(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_weight, lw.w13_scale,
                        lw.w2_weight, lw.w2_scale,
                        d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                        d_moe_act_bf16, d_moe_out_fp32, d_mlp_raw,
                        B, D, cfg.intermediate_size, cfg.n_routed_experts, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                } else {
                    launch_moe_worklist_nvfp4(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                        lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                        d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                        d_moe_act_bf16, d_moe_out_fp32, d_mlp_raw,
                        B, D, cfg.intermediate_size, cfg.n_routed_experts, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                }
            } else {
                run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, B);
            }
        } else if (lw.is_mxfp8) {
            launch_moe_small_batch_mxfp8(d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                d_moe_uniq, d_moe_act, d_mlp_raw, B, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else {
            launch_moe_small_batch_nvfp4(d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                d_moe_uniq, d_moe_act, d_mlp_raw, B, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        }
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_mlp_raw, (size_t)B * D, stream);
        launch_sconv_static_batched(d_mlp_raw, lw.mlp_sconv_w, vc.mlp_conv_state, d_batch_slots, d_mlp_out, B, D, stream);

        if (first) {
            num_blocks += 1;
            launch_add_bf16(d_attn_out, d_mlp_out, d_stack + (int64_t)num_blocks * stack_stride, B * D, stream);
        } else {
            launch_add_bf16(partial, d_attn_out, d_attn_proj, B * D, stream);
            launch_add_bf16(d_attn_proj, d_mlp_out, partial, B * D, stream);
        }
    }

    launch_attn_res(d_stack, num_blocks, stack_stride, d_stack + (int64_t)num_blocks * stack_stride, nullptr,
        output_query, 1, final_norm_w, d_mlp_in, nullptr, B, D, cfg.rms_norm_eps, stream);
    if (dspark.loaded) {
        CHECK_CUDA(cudaMemcpyAsync(
            d_aux_states + (int64_t)3 * stack_stride, d_mlp_in,
            (size_t)B * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    if (unembed_fp4) {
        if (B >= 32 && has_blackwell_tc && (D % 128) == 0) {
            launch_nvfp4_w4a4_gemm(d_mlp_in, unembed_fp4, unembed_fp4_sc, nullptr, d_logits, B, vocab_local, D, stream);
        } else {
            launch_nvfp4_w4a16_gemm(d_mlp_in, unembed_fp4, unembed_fp4_sc, nullptr, d_logits, B, vocab_local, D, stream);
        }
    } else if (use_tensor_core_batch_decode(B)) {
        linear_unembed_to_fp32(d_mlp_in, d_logits, B);
    } else {
        launch_fp8_small_gemm(d_mlp_in, unembed_fp8, unembed_sc, nullptr, d_logits, B, vocab_local, D, stream);
    }
    launch_batched_argmax_val(d_logits, d_out_token, d_out_val, B, vocab_local, vocab_start, 0.0f, stream);
}

void Inkling2Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens)
{
    if (B == 1 && tp_size == 1 && (!use_cuda_graph || h_slots[0] == 0)) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, h_positions[0], h_slots[0]);
        return;
    }
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardBatchDecode;
        c.B = B;
        c.extra = 0;
        tp_comm.ctrl.broadcast_cmd(c,
            std::vector<int32_t>(h_tokens, h_tokens + B),
            std::vector<int32_t>(h_slots, h_slots + B),
            std::vector<int32_t>(h_positions, h_positions + B));
    }
    CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_slots, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_pos, h_positions, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    bool can_graph = use_cuda_graph && can_capture_batch_decode_graph(B) &&
                     tp_comm.can_capture_graph(B, cfg.hidden_size) &&
        (!use_tensor_core_batch_decode(B) ||
         use_worklist_batch_decode_moe(B, cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size));
    if (can_graph) {
        if (!batch_graph_execs[B]) {
            if (B >= 32 && !layers.empty() && layers[0].w_qrgs_fp4 != nullptr && has_blackwell_tc) {
                launch_nvfp4_w4a4_gemm(d_attn_in, layers[0].w_qrgs_fp4, layers[0].w_qrgs_fp4_sc, d_qrgs, nullptr, B, 2 * cfg.num_attention_heads * cfg.head_dim + cfg.num_attention_heads * cfg.d_rel + cfg.num_attention_heads, cfg.hidden_size, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_batch_decode_internal(B);
            CHECK_CUDA(cudaStreamEndCapture(stream, &batch_graphs[B]));
            CHECK_CUDA(cudaGraphInstantiate(&batch_graph_execs[B], batch_graphs[B], nullptr, nullptr, 0));
            fprintf(stderr, "[warpgrid] Captured B=%d parallel decode CUDA graph!\n", B);
        }
        CHECK_CUDA(cudaGraphLaunch(batch_graph_execs[B], stream));
        tp_comm.check_health();
    } else {
        forward_batch_decode_internal(B);
    }
    tp_reduce_argmax(B, h_out_tokens);
}

void Inkling2Model::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits)
{
    if (B == 1 && tp_size == 1 && !use_cuda_graph) {
        forward_internal(h_tokens, 1, h_positions[0], h_slots[0]);
        const size_t V = (size_t)cfg.unpadded_vocab_size;
        h_logits.resize(V);
        tp_gather_logits(1, d_logits, 0, h_logits);
        return;
    }
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardBatchDecode;
        c.B = B;
        c.extra = 1;
        tp_comm.ctrl.broadcast_cmd(c,
            std::vector<int32_t>(h_tokens, h_tokens + B),
            std::vector<int32_t>(h_slots, h_slots + B),
            std::vector<int32_t>(h_positions, h_positions + B));
    }
    CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_slots, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_pos, h_positions, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    bool can_graph = use_cuda_graph && can_capture_batch_decode_graph(B) &&
                     tp_comm.can_capture_graph(B, cfg.hidden_size) &&
        (!use_tensor_core_batch_decode(B) ||
         use_worklist_batch_decode_moe(B, cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size));
    if (can_graph) {
        if (!batch_graph_execs[B]) {
            if (B >= 32 && !layers.empty() && layers[0].w_qrgs_fp4 != nullptr && has_blackwell_tc) {
                launch_nvfp4_w4a4_gemm(d_attn_in, layers[0].w_qrgs_fp4, layers[0].w_qrgs_fp4_sc, d_qrgs, nullptr, B, 2 * cfg.num_attention_heads * cfg.head_dim + cfg.num_attention_heads * cfg.d_rel + cfg.num_attention_heads, cfg.hidden_size, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_batch_decode_internal(B);
            CHECK_CUDA(cudaStreamEndCapture(stream, &batch_graphs[B]));
            CHECK_CUDA(cudaGraphInstantiate(&batch_graph_execs[B], batch_graphs[B], nullptr, nullptr, 0));
            fprintf(stderr, "[warpgrid] Captured B=%d parallel decode CUDA graph!\n", B);
        }
        CHECK_CUDA(cudaGraphLaunch(batch_graph_execs[B], stream));
        tp_comm.check_health();
    } else {
        forward_batch_decode_internal(B);
    }
    const size_t V = (size_t)cfg.unpadded_vocab_size;
    if (tp_rank == 0) h_logits.resize((size_t)B * V);
    tp_gather_logits(B, d_logits, 0, h_logits);
}

void Inkling2Model::forward_ragged_prefill_greedy(
    const int32_t* h_tokens, const int32_t* h_tok_slots, const int32_t* h_tok_pos,
    const int32_t* h_slots, const int32_t* h_offsets,
    int B, int total_T, int32_t* h_out_tokens,
    const float* temps, const float* top_ps,
    const int* top_ks, std::mt19937* const* rngs,
    const float* min_ps)
{
    if (B <= 0 || total_T <= 0) return;
    if (B == 1 && !temps) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, total_T, h_tok_pos[0], h_slots[0]);
        return;
    }
    int D = cfg.hidden_size;
    int stack_stride = max_batch_tokens * D;
    int q_dim = cfg.num_attention_heads * cfg.head_dim;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int r_dim = cfg.num_attention_heads * cfg.d_rel;

    std::vector<int32_t> h_last_idx(B);
    for (int b = 0; b < B; ++b) h_last_idx[b] = h_offsets[b + 1] - 1;

    CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)total_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_tok_slots, h_tok_slots, (size_t)total_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_tok_pos, h_tok_pos, (size_t)total_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_slots, h_slots, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_ragged_offsets, h_offsets, (size_t)(B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_ragged_last_idx, h_last_idx.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    launch_embed_norm(d_tokens, embed_w, embed_norm_w, d_stack, total_T, D, cfg.rms_norm_eps, stream);

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool have_prelude_dest = false;

    for (size_t v = 0; v < visits.size(); ++v) {
        int i = visits[v].first;
        int pass_idx = visits[v].second;
        bool looped = (pass_idx > 0);
        const auto& lw = layers[i];
        auto& vc = caches[v];

        if (i == cfg.loop_core_start && !looped) {
            prelude_blocks = num_blocks;
            CHECK_CUDA(cudaMemcpyAsync(
                d_prelude_part, d_stack + (int64_t)num_blocks * stack_stride,
                (size_t)total_T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            have_prelude_dest = false;
        } else if (i == cfg.loop_core_start && looped) {
            CHECK_CUDA(cudaMemcpyAsync(
                d_bank, d_stack + (int64_t)(prelude_blocks + 1) * stack_stride,
                (size_t)total_T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(
                d_bank + stack_stride, d_stack + (int64_t)(prelude_blocks + 2) * stack_stride,
                (size_t)total_T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            num_blocks = prelude_blocks;
            CHECK_CUDA(cudaMemcpyAsync(
                d_stack + (int64_t)num_blocks * stack_stride, d_prelude_part,
                (size_t)total_T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            if (!have_prelude_dest) {
                launch_attn_res(
                    d_stack, num_blocks, stack_stride,
                    d_prelude_part, nullptr,
                    attn_queries[i - 1], 1, nullptr,
                    nullptr, d_prelude_dest, total_T, D, cfg.rms_norm_eps, stream);
                have_prelude_dest = true;
            }
        }

        __nv_bfloat16* partial = d_stack + (int64_t)num_blocks * stack_stride;
        if (dspark.loaded) {
            int aux_slot = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
            if (aux_slot >= 0) {
                CHECK_CUDA(cudaMemcpyAsync(
                    d_aux_states + (int64_t)aux_slot * stack_stride, partial,
                    (size_t)total_T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            }
        }

        const __nv_bfloat16* q_in = nullptr;
        const __nv_bfloat16* k_in = nullptr;
        const __nv_bfloat16* v_in = nullptr;

        if (looped) {
            const float* mq = message_queries + (int64_t)(i - cfg.loop_core_start) * 4 * D;
            launch_attn_res(
                d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                mq, 4, nullptr, nullptr, d_messages, total_T, D, cfg.rms_norm_eps, stream);
            const float* dest_q = nullptr;
            const float* dest_k = nullptr;
            const float* dest_v = nullptr;
            if (i == cfg.loop_core_start) {
                dest_q = dest_k = dest_v = d_prelude_dest;
            } else {
                int nq = lw.is_local ? 1 : 3;
                launch_attn_res(
                    d_stack, num_blocks, stack_stride, partial, nullptr,
                    attn_queries[i - 1], nq, nullptr, nullptr, d_fp32_mix, total_T, D, cfg.rms_norm_eps, stream);
                dest_q = d_fp32_mix;
                dest_k = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)total_T * D);
                dest_v = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)2 * total_T * D);
            }
            const __nv_bfloat16* nw_q = lw.attn_norm;
            const __nv_bfloat16* nw_k = lw.is_local ? lw.attn_norm : (lw.attn_norm + D);
            const __nv_bfloat16* nw_v = lw.is_local ? lw.attn_norm : (lw.attn_norm + 2 * D);
            if (total_T <= 8 && cfg.loop_gate_rank == 64 && (D & 3) == 0) {
                launch_controller_qkv_small_t(
                    dest_q, dest_k, dest_v, d_messages,
                    lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                    lw.ctrl_gain[0], lw.ctrl_gain[1], lw.ctrl_gain[2],
                    lw.ctrl_forget[0], lw.ctrl_forget[1], lw.ctrl_forget[2],
                    nw_q, nw_k, nw_v,
                    d_ctrl_h, d_ctrl_gain, d_attn_in,
                    total_T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
            } else {
                run_controller(lw, 0, dest_q, d_messages + (int64_t)0 * total_T * D, nw_q, d_attn_in + (int64_t)0 * total_T * D, total_T);
                run_controller(lw, 1, dest_k, d_messages + (int64_t)1 * total_T * D, nw_k, d_attn_in + (int64_t)1 * total_T * D, total_T);
                run_controller(lw, 2, dest_v, d_messages + (int64_t)2 * total_T * D, nw_v, d_attn_in + (int64_t)2 * total_T * D, total_T);
            }
            q_in = d_attn_in;
            k_in = d_attn_in + (int64_t)total_T * D;
            v_in = d_attn_in + (int64_t)2 * total_T * D;
        } else if (i == 0) {
            launch_rmsnorm(partial, lw.attn_norm, d_attn_in, total_T, D, cfg.rms_norm_eps, stream);
            q_in = k_in = v_in = d_attn_in;
        } else {
            int nq = lw.is_local ? 1 : 3;
            launch_attn_res(
                d_stack, num_blocks, stack_stride, partial, nullptr,
                attn_queries[i - 1], nq, lw.attn_norm, d_attn_in, nullptr, total_T, D, cfg.rms_norm_eps, stream);
            q_in = d_attn_in;
            k_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)total_T * D);
            v_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)2 * total_T * D);
        }

        int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;
        if (total_T <= 8) {
            launch_fp8_small_gemm(q_in, lw.w_qrgs_fp8, lw.w_qrgs_sc, d_qrgs, nullptr, total_T, qrgs_dim, D, stream);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, total_T, q_dim, r_dim, cfg.num_attention_heads, stream);
            if (k_in == v_in) {
                launch_fp8_small_gemm(k_in, lw.w_kv_fp8, lw.w_kv_sc, d_kv_out, nullptr, total_T, 2 * kv_dim, D, stream);
                launch_split_kv(d_kv_out, d_K, d_V, total_T, kv_dim, stream);
            } else {
                launch_fp8_small_gemm(k_in, lw.w_kv_fp8, lw.w_kv_sc, d_K, nullptr, total_T, kv_dim, D, stream);
                launch_fp8_small_gemm(v_in, lw.w_kv_fp8 + (int64_t)kv_dim * D, lw.w_kv_sc + kv_dim, d_V, nullptr, total_T, kv_dim, D, stream);
            }
        } else if (lw.w_qrgs_mxfp8 != nullptr) {
            linear_dense_mxfp8(q_in, lw.w_qrgs_mxfp8, lw.w_qrgs_mxfp8_sc, d_qrgs, total_T, lw.qrgs_pad, D, false);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, total_T, q_dim, r_dim, cfg.num_attention_heads, stream, lw.qrgs_pad);
            if (k_in == v_in) {
                linear_dense_mxfp8(k_in, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_kv_out, total_T, 2 * kv_dim, D, k_in == q_in);
                launch_split_kv(d_kv_out, d_K, d_V, total_T, kv_dim, stream);
            } else {
                linear_dense_mxfp8(k_in, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_K, total_T, kv_dim, D, k_in == q_in);
                linear_dense_mxfp8(v_in, lw.w_kv_mxfp8 + (size_t)kv_dim * D, lw.w_kv_mxfp8_sc + (size_t)kv_dim * (D / 32), d_V, total_T, kv_dim, D, false);
            }
        } else {
            linear_dense_bf16_or_fp8(q_in, lw.w_qrgs, lw.w_qrgs_fp8, lw.w_qrgs_sc, d_qrgs, total_T, qrgs_dim, D);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, total_T, q_dim, r_dim, cfg.num_attention_heads, stream);
            if (k_in == v_in) {
                linear_dense_bf16_or_fp8(k_in, lw.w_kv, lw.w_kv_fp8, lw.w_kv_sc, d_kv_out, total_T, 2 * kv_dim, D);
                launch_split_kv(d_kv_out, d_K, d_V, total_T, kv_dim, stream);
            } else {
                linear_dense_bf16_or_fp8(k_in, lw.wk, lw.w_kv_fp8, lw.w_kv_sc, d_K, total_T, kv_dim, D);
                linear_dense_bf16_or_fp8(v_in, lw.wv, lw.w_kv_fp8 + (int64_t)kv_dim * D, lw.w_kv_sc + kv_dim, d_V, total_T, kv_dim, D);
            }
        }

        if (lw.is_local) {
            launch_sconv_static_ragged(d_K, lw.k_sconv_w, vc.k_conv_state, d_batch_slots, d_ragged_offsets, d_K_conv, B, kv_dim, stream);
            launch_sconv_static_ragged(d_V, lw.v_sconv_w, vc.v_conv_state, d_batch_slots, d_ragged_offsets, d_V_conv, B, kv_dim, stream);
        } else {
            int dyn_dim = cfg.num_key_value_heads * 4;
            linear_bf16(k_in, lw.k_sconv_proj, d_dyn_w, total_T, dyn_dim, D);
            launch_sconv_dynamic_ragged(d_K, lw.k_sconv_w, d_dyn_w, vc.k_conv_state, d_batch_slots, d_ragged_offsets, d_K_conv,
                                        B, cfg.num_key_value_heads, cfg.head_dim, stream);
            linear_bf16(v_in, lw.v_sconv_proj, d_dyn_w, total_T, dyn_dim, D);
            launch_sconv_dynamic_ragged(d_V, lw.v_sconv_w, d_dyn_w, vc.v_conv_state, d_batch_slots, d_ragged_offsets, d_V_conv,
                                        B, cfg.num_key_value_heads, cfg.head_dim, stream);
        }

        const bool use_sealkv = !lw.is_local && vc.sealkv.active();
        if (use_sealkv) {
            launch_attn_prep_sealkv_batched(
                d_Q, d_K_conv, d_V_conv, d_R, lw.q_clip_scale, lw.rel_clip_scale, vc.sealkv,
                d_tok_slots, d_tok_pos, total_T,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps,
                d_block_tables, max_blocks_per_seq, stream);
        } else {
            launch_attn_prep_batched(
                d_Q, d_K_conv, d_V_conv, d_R, lw.q_clip_scale, lw.rel_clip_scale,
                vc.k_cache, vc.v_cache, d_tok_slots, d_tok_pos,
                total_T, vc.cap, lw.is_local, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                d_block_tables, max_blocks_per_seq);
        }

        if (total_T * cfg.num_attention_heads <= 256 && cfg.d_rel <= 32) {
            launch_rel_proj_small_t(d_R, lw.rel_proj, d_rel_logits, total_T * cfg.num_attention_heads, cfg.d_rel, cfg.rel_extent, stream);
        } else {
            float alpha = 1.0f, beta = 0.0f;
            CHECK_CUBLAS(cublasGemmEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                cfg.rel_extent, total_T * cfg.num_attention_heads, cfg.d_rel,
                &alpha, lw.rel_proj, CUDA_R_16BF, cfg.rel_extent,
                d_R, CUDA_R_16BF, cfg.d_rel, &beta,
                d_rel_logits, CUDA_R_16BF, cfg.rel_extent, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }

        if (use_sealkv) {
            launch_attention_sealkv_batched(
                d_Q, vc.sealkv, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                d_tok_slots, d_tok_pos, total_T,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent,
                d_block_tables, max_blocks_per_seq, stream);
        } else {
            bool use_per_seq_fa2 = (B >= 2 && B <= 16);
            if (use_per_seq_fa2) {
                for (int b = 0; b < B; ++b) {
                    if (h_offsets[b + 1] - h_offsets[b] < 64) { use_per_seq_fa2 = false; break; }
                }
            }
            if (use_per_seq_fa2) {
                for (int b = 0; b < B; ++b) {
                    int off_b = h_offsets[b];
                    int len_b = h_offsets[b + 1] - off_b;
                    int slot_b = h_slots[b];
                    int pos_b = h_tok_pos[off_b];
                    int64_t kv_slot_off = (int64_t)slot_b * vc.cap * kv_dim;
                    int64_t sc_slot_off = (int64_t)slot_b * vc.cap * cfg.num_key_value_heads;
                    const __nv_bfloat16* s_kc = vc.k_cache ? (vc.k_cache + kv_slot_off) : nullptr;
                    const __nv_bfloat16* s_vc = vc.v_cache ? (vc.v_cache + kv_slot_off) : nullptr;
                    const uint8_t* s_kfp8 = (vc.k_cache_fp8 && lw.is_local) ? (vc.k_cache_fp8 + kv_slot_off) : vc.k_cache_fp8;
                    const uint8_t* s_vfp8 = (vc.v_cache_fp8 && lw.is_local) ? (vc.v_cache_fp8 + kv_slot_off) : vc.v_cache_fp8;
                    const float* s_ksc = (vc.k_scale_fp8 && lw.is_local) ? (vc.k_scale_fp8 + sc_slot_off) : vc.k_scale_fp8;
                    const float* s_vsc = (vc.v_scale_fp8 && lw.is_local) ? (vc.v_scale_fp8 + sc_slot_off) : vc.v_scale_fp8;
                    const int32_t* s_bt = (!lw.is_local && d_block_tables) ? (d_block_tables + (int64_t)slot_b * max_blocks_per_seq) : nullptr;
                    launch_attention(
                        d_Q + (int64_t)off_b * q_dim,
                        s_kc, s_vc,
                        d_rel_logits + (int64_t)off_b * cfg.num_attention_heads * cfg.rel_extent,
                        d_gate + (int64_t)off_b * q_dim,
                        d_sinks + (int64_t)off_b * cfg.num_attention_heads,
                        d_attn_raw + (int64_t)off_b * q_dim,
                        d_split_scratch, pos_b, nullptr, len_b, vc.cap, lw.is_local, cfg.sliding_window_size,
                        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                        s_kfp8, s_vfp8, s_ksc, s_vsc, s_bt);
                }
            } else {
                launch_attention_batched(
                    d_Q, vc.k_cache, vc.v_cache, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                    d_tok_slots, d_tok_pos, total_T, vc.cap, lw.is_local, cfg.sliding_window_size,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                    vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                    d_block_tables, max_blocks_per_seq,
                    d_split_scratch, split_scratch_slots,
                    (tp_size == 1 && B >= 2) ? common_prefix_pages : 0);
            }
        }

        if (total_T <= 8) launch_fp8_small_gemm(d_attn_raw, lw.wo_fp8, lw.wo_sc, d_attn_proj, nullptr, total_T, D, q_dim, stream);
        else if (lw.wo_mxfp8 != nullptr) linear_dense_mxfp8(d_attn_raw, lw.wo_mxfp8, lw.wo_mxfp8_sc, d_attn_proj, total_T, D, q_dim, false);
        else linear_dense_bf16_or_fp8(d_attn_raw, lw.wo, lw.wo_fp8, lw.wo_sc, d_attn_proj, total_T, D, q_dim);

        launch_sconv_static_ragged(d_attn_proj, lw.attn_sconv_w, vc.attn_conv_state, d_batch_slots, d_ragged_offsets, d_attn_out, B, D, stream);

        bool first = (i % cfg.n_layers_per_attn_res_block == 0);
        int mlp_n_stack = num_blocks + (first ? 1 : 0);
        const __nv_bfloat16* mlp_last = first ? d_attn_out : partial;
        const __nv_bfloat16* mlp_add = first ? nullptr : d_attn_out;
        if (looped) {
            launch_attn_res(
                d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                mlp_queries[i], 1, nullptr, nullptr, d_fp32_mix, total_T, D, cfg.rms_norm_eps, stream);
            run_controller(lw, 3, d_fp32_mix, d_messages + (int64_t)3 * total_T * D, lw.mlp_norm, d_mlp_in, total_T);
        } else {
            launch_attn_res(
                d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                mlp_queries[i], 1, lw.mlp_norm, d_mlp_in, nullptr, total_T, D, cfg.rms_norm_eps, stream);
        }

        if (total_T >= 16) {
            linear_bf16_to_fp32(d_mlp_in, lw.gate_weight, d_router_logits, total_T, cfg.n_routed_experts, D);
            launch_moe_router_topk(
                d_router_logits, lw.gate_bias, d_topk_ids, d_topk_weights,
                total_T, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
        } else {
            launch_moe_router(
                d_mlp_in, lw.gate_weight, lw.gate_bias, d_router_logits, d_topk_ids, d_topk_weights,
                total_T, D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
        }

        if (tier_mgr.active()) {
            tier_mgr.execute_layer_moe(
                i, d_mlp_in, d_topk_ids, d_topk_weights,
                d_exp_tok_idx, d_exp_gammas, d_moe_act, d_moe_out_fp32, d_mlp_raw,
                d_exp_w13_bf16, d_exp_w2_bf16, d_exp_x, d_exp_gu, d_exp_act, d_exp_down,
                total_T, cublas, stream);
        } else if (total_T >= moe_group_thresh) {
            run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, total_T);
        } else if (lw.is_q3) {
            launch_moe_q3(d_mlp_in, d_topk_ids, d_topk_weights,
                          lw.w13_weight, lw.w13_hi, lw.w13_q_scale, lw.w13_q_min,
                          lw.w2_weight, lw.w2_hi, lw.w2_q_scale, lw.w2_q_min,
                          d_moe_act, d_mlp_raw, total_T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                          cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else if (lw.is_q2) {
            launch_moe_q2(d_mlp_in, d_topk_ids, d_topk_weights,
                          lw.w13_weight, lw.w13_q_scale, lw.w13_q_min,
                          lw.w2_weight, lw.w2_q_scale, lw.w2_q_min,
                          d_moe_act, d_mlp_raw, total_T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                          cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else if (use_worklist_batch_decode_moe(total_T, cfg.n_routed_experts, D, cfg.intermediate_size)) {
            if (lw.is_mxfp8) {
                launch_moe_worklist_mxfp8(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                    d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                    d_moe_act_bf16, d_moe_out_fp32, d_mlp_raw,
                    total_T, D, cfg.intermediate_size, cfg.n_routed_experts, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            } else {
                launch_moe_worklist_nvfp4(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                    lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                    d_moe_offsets, d_exp_tok_idx, d_exp_gammas, d_moe_tiles, d_moe_tile_cnt,
                    d_moe_act_bf16, d_moe_out_fp32, d_mlp_raw,
                    total_T, D, cfg.intermediate_size, cfg.n_routed_experts, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            }
        } else if (lw.is_mxfp8) {
            launch_moe_small_batch_mxfp8(
                d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                d_moe_uniq, d_moe_act, d_mlp_raw,
                total_T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else {
            launch_moe_small_batch_nvfp4(
                d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                d_moe_uniq, d_moe_act, d_mlp_raw,
                total_T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        }

        launch_sconv_static_ragged(d_mlp_raw, lw.mlp_sconv_w, vc.mlp_conv_state, d_batch_slots, d_ragged_offsets, d_mlp_out, B, D, stream);

        if (first) {
            num_blocks += 1;
            launch_add_bf16(d_attn_out, d_mlp_out, d_stack + (int64_t)num_blocks * stack_stride, total_T * D, stream);
        } else {
            launch_add_bf16(partial, d_attn_out, d_attn_proj, total_T * D, stream);
            launch_add_bf16(d_attn_proj, d_mlp_out, partial, total_T * D, stream);
        }
    }

    launch_attn_res(
        d_stack, num_blocks, stack_stride, d_stack + (int64_t)num_blocks * stack_stride, nullptr,
        output_query, 1, final_norm_w, d_mlp_in, nullptr, total_T, D, cfg.rms_norm_eps, stream);
    if (dspark.loaded) {
        CHECK_CUDA(cudaMemcpyAsync(
            d_aux_states + (int64_t)3 * stack_stride, d_mlp_in,
            (size_t)total_T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    launch_gather_rows_bf16(d_mlp_in, d_ragged_last_idx, d_attn_proj, B, D, stream);
    if (unembed_fp4) {
        launch_nvfp4_w4a16_gemm(d_attn_proj, unembed_fp4, unembed_fp4_sc, nullptr, d_logits, B, vocab_local, D, stream);
    } else if (use_tensor_core_batch_decode(B)) {
        linear_unembed_to_fp32(d_attn_proj, d_logits, B);
    } else {
        launch_fp8_small_gemm(d_attn_proj, unembed_fp8, unembed_sc, nullptr, d_logits, B, vocab_local, D, stream);
    }
    if (!temps) {
        launch_batched_argmax_val(d_logits, d_out_token, d_out_val, B, vocab_local, vocab_start, 0.0f, stream);
        tp_reduce_argmax(B, h_out_tokens);
        return;
    }
    SampledVerifyExtractArgs sargs{};
    for (int b = 0; b < B && b < kSampledVerifyMaxRows; ++b) {
        sargs.inv_temps[b] = (temps[b] > 0.0f) ? (1.0f / temps[b]) : 0.0f;
        sargs.top_ps[b] = top_ps ? top_ps[b] : 1.0f;
        sargs.top_ks[b] = top_ks ? top_ks[b] : 0;
        sargs.bias_toks[b] = -1;
        sargs.bias_vals[b] = 0.0f;
    }
    launch_sampled_verify_extract(
        d_logits, d_sampled_summaries, d_sampled_cands,
        B, 0, vocab_local, vocab_start, cfg.unpadded_vocab_size,
        cfg.final_logit_softcapping, sargs, stream);
    std::vector<SampledRowSummary> all_sums;
    std::vector<SampledCand> all_cands;
    tp_collect_sampled_shards(B, all_sums, all_cands);
    std::vector<float> fallback_logits;
    for (int b = 0; b < B; ++b) {
        const SampledCand* rc[1] = {all_cands.data() + (size_t)b * kSampledVerifyMaxCand};
        std::vector<std::pair<double, int32_t>> dist;
        int tk = top_ks ? top_ks[b] : 0;
        float tp = top_ps ? top_ps[b] : 1.0f;
        float mp = min_ps ? min_ps[b] : 0.0f;
        if (mp <= 0.0f && build_filtered_distribution_from_shards(
                &all_sums[(size_t)b], rc, 1, cfg.unpadded_vocab_size, temps[b], tp, dist, tk)) {
            h_out_tokens[b] = sample_from_distribution(dist, *rngs[b]);
        } else {
            if (fallback_logits.empty()) {
                fallback_logits.resize((size_t)B * (size_t)cfg.unpadded_vocab_size);
                tp_gather_logits(B, d_logits, 0, fallback_logits);
            }
            h_out_tokens[b] = sample_token(
                fallback_logits.data() + (size_t)b * (size_t)cfg.unpadded_vocab_size,
                cfg.unpadded_vocab_size, temps[b], tp, *rngs[b],
                cfg.final_logit_softcapping, -1, 0.0f, tk, mp);
        }
    }
}

void Inkling2Model::forward_verify_greedy(
    const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens)
{
    if (T > max_logit_rows) {
        throw std::runtime_error("forward_verify_greedy: T=" + std::to_string(T) +
                                 " exceeds max_logit_rows=" + std::to_string(max_logit_rows));
    }
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardVerifyGreedy;
        c.T = T;
        c.start_pos = start_pos;
        c.extra = 0;
        tp_comm.ctrl.broadcast_cmd(c, std::vector<int32_t>(h_tokens, h_tokens + T), {}, {});
    }
    if (use_cuda_graph && !profile_stages && T >= 2 && T <= 8 && tp_comm.can_capture_graph(T, cfg.hidden_size)) {
        CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!verify_graph_execs[T]) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            save_conv_snaps = true;
            forward_internal(nullptr, T, 0);
            save_conv_snaps = false;
            launch_batched_argmax_val(d_logits, d_out_token, d_out_val, T, vocab_local, vocab_start, 0.0f, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &verify_graphs[T]));
            CHECK_CUDA(cudaGraphInstantiate(&verify_graph_execs[T], verify_graphs[T], nullptr, nullptr, 0));
            fprintf(stderr, "[warpgrid] Captured T=%d verify CUDA graph!\n", T);
        }
        CHECK_CUDA(cudaGraphLaunch(verify_graph_execs[T], stream));
        tp_comm.check_health();
        tp_reduce_argmax(T, h_out_tokens);
        return;
    }
    save_conv_snaps = true;
    forward_internal(h_tokens, T, start_pos);
    save_conv_snaps = false;
    launch_batched_argmax_val(d_logits, d_out_token, d_out_val, T, vocab_local, vocab_start, 0.0f, stream);
    tp_reduce_argmax(T, h_out_tokens);
}

void Inkling2Model::forward_verify_logits(
    const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits)
{
    if (T > max_logit_rows) {
        throw std::runtime_error("forward_verify_logits: T=" + std::to_string(T) +
                                 " exceeds max_logit_rows=" + std::to_string(max_logit_rows));
    }
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardVerifyGreedy;
        c.T = T;
        c.start_pos = start_pos;
        c.extra = 1;
        tp_comm.ctrl.broadcast_cmd(c, std::vector<int32_t>(h_tokens, h_tokens + T), {}, {});
    }
    const size_t V = (size_t)cfg.unpadded_vocab_size;
    if (tp_rank == 0) h_logits.resize((size_t)T * V);
    if (use_cuda_graph && !profile_stages && T >= 2 && T <= 8 && tp_comm.can_capture_graph(T, cfg.hidden_size)) {
        CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!verify_graph_execs[T]) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            save_conv_snaps = true;
            forward_internal(nullptr, T, 0);
            save_conv_snaps = false;
            launch_batched_argmax_val(d_logits, d_out_token, d_out_val, T, vocab_local, vocab_start, 0.0f, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &verify_graphs[T]));
            CHECK_CUDA(cudaGraphInstantiate(&verify_graph_execs[T], verify_graphs[T], nullptr, nullptr, 0));
            fprintf(stderr, "[warpgrid] Captured T=%d verify CUDA graph!\n", T);
        }
        CHECK_CUDA(cudaGraphLaunch(verify_graph_execs[T], stream));
        tp_comm.check_health();
        tp_gather_logits(T, d_logits, 0, h_logits);
        return;
    }
    save_conv_snaps = true;
    forward_internal(h_tokens, T, start_pos);
    save_conv_snaps = false;
    tp_gather_logits(T, d_logits, 0, h_logits);
}

SpecVerifyResult Inkling2Model::forward_verify_sampled_impl(
    const int32_t* h_tokens, int T, int start_pos,
    const SampledVerifyExtractArgs& args,
    float temp, float top_p, std::mt19937* rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker)
{
    if (T > max_logit_rows) {
        throw std::runtime_error("forward_verify_sampled: T=" + std::to_string(T) +
                                 " exceeds max_logit_rows=" + std::to_string(max_logit_rows));
    }
    int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
    std::vector<SparseDryEntry> h_dry_entries;
    const bool dry_packed = (tp_rank == 0)
        ? pack_sparse_dry_block(dry_tracker, h_tokens + 1, T - 1, 0, h_dry_offsets, h_dry_entries)
        : true;
    if (tp_size > 1) {
        int32_t dry_cnt = (tp_rank == 0) ? (int32_t)h_dry_entries.size() : 0;
        if (tp_rank == 0) {
            tp_comm.ctrl.broadcast_bytes(&dry_cnt, sizeof(dry_cnt));
            if (dry_cnt > 0) {
                tp_comm.ctrl.broadcast_bytes(h_dry_offsets, (size_t)(T + 1) * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(h_dry_entries.data(), (size_t)dry_cnt * sizeof(SparseDryEntry));
            }
        } else {
            tp_comm.ctrl.recv_bytes(&dry_cnt, sizeof(dry_cnt));
            if (dry_cnt > 0) {
                h_dry_entries.resize((size_t)dry_cnt);
                tp_comm.ctrl.recv_bytes(h_dry_offsets, (size_t)(T + 1) * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(h_dry_entries.data(), (size_t)dry_cnt * sizeof(SparseDryEntry));
            }
        }
    }
    const bool force_cpu = (min_p > 0.0f) || !dry_packed;
    const SparseDryEntry* dry_ent_ptr = nullptr;
    const int32_t* dry_off_ptr = nullptr;
    if (!h_dry_entries.empty()) {
        CHECK_CUDA(cudaMemcpyAsync(
            d_dry_entries, h_dry_entries.data(),
            h_dry_entries.size() * sizeof(SparseDryEntry),
            cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            d_dry_offsets, h_dry_offsets,
            (size_t)(T + 1) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
        dry_ent_ptr = d_dry_entries;
        dry_off_ptr = d_dry_offsets;
    }
    if (use_cuda_graph && !profile_stages && T >= 2 && T <= 8 && tp_comm.can_capture_graph(T, cfg.hidden_size)) {
        CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!verify_graph_execs[T]) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            save_conv_snaps = true;
            forward_internal(nullptr, T, 0);
            save_conv_snaps = false;
            launch_batched_argmax_val(d_logits, d_out_token, d_out_val, T, vocab_local, vocab_start, 0.0f, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &verify_graphs[T]));
            CHECK_CUDA(cudaGraphInstantiate(&verify_graph_execs[T], verify_graphs[T], nullptr, nullptr, 0));
            fprintf(stderr, "[warpgrid] Captured T=%d verify CUDA graph!\n", T);
        }
        CHECK_CUDA(cudaGraphLaunch(verify_graph_execs[T], stream));
        tp_comm.check_health();
    } else {
        save_conv_snaps = true;
        forward_internal(h_tokens, T, start_pos);
        save_conv_snaps = false;
    }

    launch_sampled_verify_extract(
        d_logits, d_sampled_summaries, d_sampled_cands,
        T, 0, vocab_local, vocab_start, cfg.unpadded_vocab_size,
        cfg.final_logit_softcapping, args, stream, dry_ent_ptr, dry_off_ptr);

    if (!force_cpu && tp_size == 1 && draft_dists != nullptr && rng != nullptr &&
        dspark.loaded && dspark.df2_mode && dspark.d_df2_q_out != nullptr &&
        dspark.last_df2_q_stride >= T - 1 && temp > 0.0f && top_k >= 0 && top_k <= 64 && T >= 2 && T <= 8) {
        GpuBlockVerifyParams bv{};
        bv.temps[0] = temp;
        bv.top_ps[0] = top_p;
        bv.top_ks[0] = top_k;
        uint64_t hi = static_cast<uint64_t>((*rng)());
        uint64_t lo = static_cast<uint64_t>((*rng)());
        bv.seeds[0] = (hi << 32) | lo;
        bv.draft_stride = dspark.last_df2_q_stride;
        bv.vocab_size = cfg.unpadded_vocab_size;
        launch_gpu_block_verify(
            d_sampled_summaries, d_sampled_cands, dspark.d_df2_q_out, d_tokens,
            d_gpu_bv_results, 1, T, bv, stream);
        SpecVerifyResult gpu_res{};
        CHECK_CUDA(cudaMemcpyAsync(&gpu_res, d_gpu_bv_results, sizeof(SpecVerifyResult), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (gpu_res.accepted >= 0) {
            return gpu_res;
        }
    }

    std::vector<SampledRowSummary> all_sums;
    std::vector<SampledCand> all_cands;
    tp_collect_sampled_shards(T, all_sums, all_cands);

    if (tp_rank > 0) {
        uint8_t need_fallback = 0;
        tp_comm.ctrl.recv_bytes(&need_fallback, 1);
        if (need_fallback) {
            std::vector<float> dummy;
            tp_gather_logits(T, d_logits, 0, dummy);
        }
        return SpecVerifyResult{};
    }

    SpecVerifyResult res{};
    bool ok = !force_cpu && speculative_verify_from_shards(
        all_sums.data(), all_cands.data(), tp_size, T, 0, T - 1,
        cfg.unpadded_vocab_size, h_tokens + 1, temp, top_p, *rng, res, top_k, draft_dists);
    uint8_t need_fallback = ok ? 0 : 1;
    if (tp_size > 1) {
        tp_comm.ctrl.broadcast_bytes(&need_fallback, 1);
    }
    if (!need_fallback) return res;

    std::vector<float> h_logits((size_t)T * (size_t)cfg.unpadded_vocab_size);
    tp_gather_logits(T, d_logits, 0, h_logits);
    return speculative_verify_sequence(
        h_logits.data(), T - 1, cfg.unpadded_vocab_size,
        h_tokens + 1, temp, top_p, *rng, cfg.final_logit_softcapping,
        draft_dists, think_tracker, top_k, min_p, dry_tracker);
}

SpecVerifyResult Inkling2Model::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker)
{
    if (T <= 0 || T > 8) {
        std::vector<float> h_logits;
        forward_verify_logits(h_tokens, T, start_pos, h_logits);
        if (tp_rank > 0) return SpecVerifyResult{};
        return speculative_verify_sequence(
            h_logits.data(), T - 1, cfg.unpadded_vocab_size,
            h_tokens + 1, temp, top_p, rng, cfg.final_logit_softcapping,
            draft_dists, think_tracker, top_k, min_p, dry_tracker);
    }
    SampledVerifyExtractArgs args{};
    fill_verify_row_args(args, 0, T - 1, h_tokens + 1, temp, top_p, think_tracker, top_k);
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardVerifySampled;
        c.T = T;
        c.start_pos = start_pos;
        tp_comm.ctrl.broadcast_cmd(c, std::vector<int32_t>(h_tokens, h_tokens + T), {}, {}, &args, sizeof(args));
    }
    return forward_verify_sampled_impl(
        h_tokens, T, start_pos, args, temp, top_p, &rng, think_tracker, top_k, draft_dists,
        min_p, dry_tracker);
}

void Inkling2Model::forward_batch_verify_internal(int B, int L, bool use_cascade) {
    int T = B * L;
    int D = cfg.hidden_size;
    int stack_stride = max_batch_tokens * D;
    int q_dim = cfg.num_attention_heads * cfg.head_dim;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int r_dim = cfg.num_attention_heads * cfg.d_rel;

    launch_embed_norm(d_tokens, embed_w, embed_norm_w, d_stack, T, D, cfg.rms_norm_eps, stream);

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool have_prelude_dest = false;
    bool use_bf16_ctrl = (T >= 16 && cfg.loop_gate_rank == 64 && (D & 15) == 0 && (size_t)16 * D * sizeof(__nv_bfloat16) <= 96 * 1024);
    __nv_bfloat16* d_prelude_dest_bf16 = reinterpret_cast<__nv_bfloat16*>(d_prelude_dest);
    __nv_bfloat16* d_messages_bf16 = reinterpret_cast<__nv_bfloat16*>(d_messages);
    __nv_bfloat16* d_fp32_mix_bf16 = reinterpret_cast<__nv_bfloat16*>(d_fp32_mix);

    for (size_t v = 0; v < visits.size(); ++v) {
        int i = visits[v].first;
        int pass_idx = visits[v].second;
        bool looped = (pass_idx > 0);
        const auto& lw = layers[i];
        auto& vc = caches[v];

        if (i == cfg.loop_core_start && !looped) {
            prelude_blocks = num_blocks;
            CHECK_CUDA(cudaMemcpyAsync(d_prelude_part, d_stack + (int64_t)num_blocks * stack_stride,
                (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            have_prelude_dest = false;
        } else if (i == cfg.loop_core_start && looped) {
            CHECK_CUDA(cudaMemcpyAsync(d_bank, d_stack + (int64_t)(prelude_blocks + 1) * stack_stride,
                (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_bank + stack_stride, d_stack + (int64_t)(prelude_blocks + 2) * stack_stride,
                (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            num_blocks = prelude_blocks;
            CHECK_CUDA(cudaMemcpyAsync(d_stack + (int64_t)num_blocks * stack_stride, d_prelude_part,
                (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            if (!have_prelude_dest) {
                launch_attn_res(d_stack, num_blocks, stack_stride, d_prelude_part, nullptr,
                    attn_queries[i - 1], 1, nullptr,
                    use_bf16_ctrl ? d_prelude_dest_bf16 : nullptr,
                    use_bf16_ctrl ? nullptr : d_prelude_dest, T, D, cfg.rms_norm_eps, stream);
                have_prelude_dest = true;
            }
        }

        __nv_bfloat16* partial = d_stack + (int64_t)num_blocks * stack_stride;

        if (dspark.loaded) {
            int aux_tap = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
            if (aux_tap >= 0) {
                CHECK_CUDA(cudaMemcpyAsync(
                    d_aux_states + (int64_t)aux_tap * stack_stride, partial,
                    (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            }
        }

        const __nv_bfloat16 *q_in, *k_in, *v_in;
        bool qkv_already_projected = false;
        if (looped) {
            const float* mq = message_queries + (int64_t)(i - cfg.loop_core_start) * 4 * D;
            const __nv_bfloat16* nw_q = lw.attn_norm;
            const __nv_bfloat16* nw_k = lw.is_local ? lw.attn_norm : (lw.attn_norm + D);
            const __nv_bfloat16* nw_v = lw.is_local ? lw.attn_norm : (lw.attn_norm + 2 * D);
            if (use_bf16_ctrl) {
                launch_attn_res(d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                    mq, 4, nullptr, d_messages_bf16, nullptr, T, D, cfg.rms_norm_eps, stream);
                const __nv_bfloat16 *dest_q_b, *dest_k_b, *dest_v_b;
                if (i == cfg.loop_core_start) {
                    dest_q_b = dest_k_b = dest_v_b = d_prelude_dest_bf16;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    launch_attn_res(d_stack, num_blocks, stack_stride, partial, nullptr,
                        attn_queries[i - 1], nq, nullptr, d_fp32_mix_bf16, nullptr, T, D, cfg.rms_norm_eps, stream);
                    dest_q_b = d_fp32_mix_bf16;
                    dest_k_b = lw.is_local ? d_fp32_mix_bf16 : (d_fp32_mix_bf16 + (int64_t)T * D);
                    dest_v_b = lw.is_local ? d_fp32_mix_bf16 : (d_fp32_mix_bf16 + (int64_t)2 * T * D);
                }
                const __nv_bfloat16* dests_b[3] = {dest_q_b, dest_k_b, dest_v_b};
                const __nv_bfloat16* nws_b[3] = {nw_q, nw_k, nw_v};
                static const bool disable_batch_dense_fp4 = (getenv("WARPGRID_BATCH_DENSE_NO_FP4") != nullptr && atoi(getenv("WARPGRID_BATCH_DENSE_NO_FP4")) != 0);
                if (!(!disable_batch_dense_fp4 && T >= 32 && lw.w_qrgs_fp4 != nullptr) && lw.w_qrgs_mxfp8 != nullptr && (D & 31) == 0) {
                    for (int s = 0; s < 3; ++s) {
                        __nv_bfloat16* bf16_dst = d_attn_in + (int64_t)s * T * D;
                        launch_ctrl_pair_rms_down_tc_bf16(dests_b[s], d_messages_bf16 + (int64_t)s * T * D, lw.ctrl_down[s], d_ctrl_h, T, D, cfg.loop_gate_rank, 1e-6f, stream);
                        launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h, lw.ctrl_gain[s], lw.ctrl_forget[s], dests_b[s], d_messages_bf16 + (int64_t)s * T * D, nws_b[s], bf16_dst, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream, d_dense_x_fp8, d_dense_x_sc);
                        if (s == 0) {
                            linear_dense_mxfp8(nullptr, lw.w_qrgs_mxfp8, lw.w_qrgs_mxfp8_sc, d_qrgs, T, lw.qrgs_pad, D, true);
                        } else if (s == 1) {
                            linear_dense_mxfp8(nullptr, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_K, T, kv_dim, D, true);
                        } else {
                            linear_dense_mxfp8(nullptr, lw.w_kv_mxfp8 + (size_t)kv_dim * D, lw.w_kv_mxfp8_sc + (size_t)kv_dim * (D / 32), d_V, T, kv_dim, D, true);
                        }
                    }
                    qkv_already_projected = true;
                } else {
                    int64_t ch_stride = (int64_t)T * cfg.loop_gate_rank;
                    launch_ctrl_pair_rms_down_qkv_tc_bf16(
                        dests_b[0], dests_b[1], dests_b[2],
                        d_messages_bf16 + (int64_t)0 * T * D,
                        d_messages_bf16 + (int64_t)1 * T * D,
                        d_messages_bf16 + (int64_t)2 * T * D,
                        lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                        d_ctrl_h + 0 * ch_stride, d_ctrl_h + 1 * ch_stride, d_ctrl_h + 2 * ch_stride,
                        T, D, cfg.loop_gate_rank, 1e-6f, stream);
                    for (int s = 0; s < 3; ++s) {
                        launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h + (int64_t)s * ch_stride, lw.ctrl_gain[s], lw.ctrl_forget[s], dests_b[s], d_messages_bf16 + (int64_t)s * T * D, nws_b[s], d_attn_in + (int64_t)s * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
                    }
                }
            } else {
                launch_attn_res(d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                    mq, 4, nullptr, nullptr, d_messages, T, D, cfg.rms_norm_eps, stream);
                const float *dest_q, *dest_k, *dest_v;
                if (i == cfg.loop_core_start) {
                    dest_q = dest_k = dest_v = d_prelude_dest;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    launch_attn_res(d_stack, num_blocks, stack_stride, partial, nullptr,
                        attn_queries[i - 1], nq, nullptr, nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream);
                    dest_q = d_fp32_mix;
                    dest_k = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)T * D);
                    dest_v = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)2 * T * D);
                }
                if (T <= 8 && cfg.loop_gate_rank == 64 && (D & 3) == 0) {
                    launch_controller_qkv_small_t(
                        dest_q, dest_k, dest_v, d_messages,
                        lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                        lw.ctrl_gain[0], lw.ctrl_gain[1], lw.ctrl_gain[2],
                        lw.ctrl_forget[0], lw.ctrl_forget[1], lw.ctrl_forget[2],
                        nw_q, nw_k, nw_v,
                        d_ctrl_h, d_ctrl_gain, d_attn_in,
                        T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
                } else {
                    run_controller(lw, 0, dest_q, d_messages + (int64_t)0 * T * D, nw_q, d_attn_in + (int64_t)0 * T * D, T);
                    run_controller(lw, 1, dest_k, d_messages + (int64_t)1 * T * D, nw_k, d_attn_in + (int64_t)1 * T * D, T);
                    run_controller(lw, 2, dest_v, d_messages + (int64_t)2 * T * D, nw_v, d_attn_in + (int64_t)2 * T * D, T);
                }
            }
            q_in = d_attn_in; k_in = d_attn_in + (int64_t)T * D; v_in = d_attn_in + (int64_t)2 * T * D;
        } else if (i == 0) {
            launch_rmsnorm(partial, lw.attn_norm, d_attn_in, T, D, cfg.rms_norm_eps, stream);
            q_in = k_in = v_in = d_attn_in;
        } else {
            int nq = lw.is_local ? 1 : 3;
            launch_attn_res(d_stack, num_blocks, stack_stride, partial, nullptr,
                attn_queries[i - 1], nq, lw.attn_norm, d_attn_in, nullptr, T, D, cfg.rms_norm_eps, stream);
            q_in = d_attn_in;
            k_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)T * D);
            v_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)2 * T * D);
        }

        int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;
        static const bool disable_batch_dense_fp4 = (getenv("WARPGRID_BATCH_DENSE_NO_FP4") != nullptr && atoi(getenv("WARPGRID_BATCH_DENSE_NO_FP4")) != 0);
        if (qkv_already_projected) {
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream, lw.qrgs_pad);
        } else if (!disable_batch_dense_fp4 && T >= 32 && lw.w_qrgs_fp4 != nullptr) {
            launch_nvfp4_w4a4_gemm(q_in, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, nullptr, T, qrgs_dim, D, stream);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
            if (k_in == v_in) {
                launch_nvfp4_w4a4_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_kv_out, nullptr, T, 2 * kv_dim, D, stream);
                launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
            } else {
                launch_nvfp4_w4a4_gemm(k_in, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_K, nullptr, T, kv_dim, D, stream);
                launch_nvfp4_w4a4_gemm(v_in, lw.w_kv_fp4 + (int64_t)kv_dim * (D / 2), lw.w_kv_fp4_sc + (int64_t)kv_dim * (D / 16), d_V, nullptr, T, kv_dim, D, stream);
            }
        } else if (T >= 8 && lw.w_qrgs_mxfp8 != nullptr) {
            linear_dense_mxfp8(q_in, lw.w_qrgs_mxfp8, lw.w_qrgs_mxfp8_sc, d_qrgs, T, lw.qrgs_pad, D, false);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream, lw.qrgs_pad);
            if (k_in == v_in) {
                linear_dense_mxfp8(k_in, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_kv_out, T, 2 * kv_dim, D, k_in == q_in);
                launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
            } else {
                linear_dense_mxfp8(k_in, lw.w_kv_mxfp8, lw.w_kv_mxfp8_sc, d_K, T, kv_dim, D, k_in == q_in);
                linear_dense_mxfp8(v_in, lw.w_kv_mxfp8 + (size_t)kv_dim * D, lw.w_kv_mxfp8_sc + (size_t)kv_dim * (D / 32), d_V, T, kv_dim, D, false);
            }
        } else {
            for (int off = 0; off < T; off += 8) {
                int ch = std::min(8, T - off);
                if (lw.w_qrgs_fp4) {
                    launch_nvfp4_w4a16_gemm(q_in + (int64_t)off * D, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc,
                                            d_qrgs + (int64_t)off * qrgs_dim, nullptr, ch, qrgs_dim, D, stream);
                } else {
                    launch_fp8_small_gemm(q_in + (int64_t)off * D, lw.w_qrgs_fp8, lw.w_qrgs_sc,
                                          d_qrgs + (int64_t)off * qrgs_dim, nullptr, ch, qrgs_dim, D, stream);
                }
            }
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
            if (k_in == v_in) {
                for (int off = 0; off < T; off += 8) {
                    int ch = std::min(8, T - off);
                    if (lw.w_kv_fp4) {
                        launch_nvfp4_w4a16_gemm(k_in + (int64_t)off * D, lw.w_kv_fp4, lw.w_kv_fp4_sc,
                                                d_kv_out + (int64_t)off * 2 * kv_dim, nullptr, ch, 2 * kv_dim, D, stream);
                    } else {
                        launch_fp8_small_gemm(k_in + (int64_t)off * D, lw.w_kv_fp8, lw.w_kv_sc,
                                              d_kv_out + (int64_t)off * 2 * kv_dim, nullptr, ch, 2 * kv_dim, D, stream);
                    }
                }
                launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
            } else {
                for (int off = 0; off < T; off += 8) {
                    int ch = std::min(8, T - off);
                    if (lw.w_kv_fp4) {
                        launch_nvfp4_w4a16_gemm(k_in + (int64_t)off * D, lw.w_kv_fp4, lw.w_kv_fp4_sc,
                                                d_K + (int64_t)off * kv_dim, nullptr, ch, kv_dim, D, stream);
                        launch_nvfp4_w4a16_gemm(v_in + (int64_t)off * D, lw.w_kv_fp4 + (int64_t)kv_dim * (D / 2), lw.w_kv_fp4_sc + (int64_t)kv_dim * (D / 16),
                                                d_V + (int64_t)off * kv_dim, nullptr, ch, kv_dim, D, stream);
                    } else {
                        launch_fp8_small_gemm(k_in + (int64_t)off * D, lw.w_kv_fp8, lw.w_kv_sc,
                                              d_K + (int64_t)off * kv_dim, nullptr, ch, kv_dim, D, stream);
                        launch_fp8_small_gemm(v_in + (int64_t)off * D, lw.w_kv_fp8 + (int64_t)kv_dim * D, lw.w_kv_sc + kv_dim,
                                              d_V + (int64_t)off * kv_dim, nullptr, ch, kv_dim, D, stream);
                    }
                }
            }
        }

        if (lw.is_local) {
            launch_sconv_static_batch_verify(d_K, lw.k_sconv_w, vc.k_conv_state, vc.k_conv_snap, d_batch_slots, d_K_conv, B, L, kv_dim, stream);
            launch_sconv_static_batch_verify(d_V, lw.v_sconv_w, vc.v_conv_state, vc.v_conv_snap, d_batch_slots, d_V_conv, B, L, kv_dim, stream);
        } else {
            int dyn_dim = cfg.num_key_value_heads * 4;
            linear_bf16(k_in, lw.k_sconv_proj, d_dyn_w, T, dyn_dim, D);
            launch_sconv_dynamic_batch_verify(d_K, lw.k_sconv_w, d_dyn_w, vc.k_conv_state, vc.k_conv_snap, d_batch_slots, d_K_conv,
                                              B, L, cfg.num_key_value_heads, cfg.head_dim, stream);
            linear_bf16(v_in, lw.v_sconv_proj, d_dyn_w, T, dyn_dim, D);
            launch_sconv_dynamic_batch_verify(d_V, lw.v_sconv_w, d_dyn_w, vc.v_conv_state, vc.v_conv_snap, d_batch_slots, d_V_conv,
                                              B, L, cfg.num_key_value_heads, cfg.head_dim, stream);
        }

        const bool use_sealkv = !lw.is_local && vc.sealkv.active();
        if (use_sealkv) {
            launch_attn_prep_sealkv_batch_verify(
                d_Q, d_K_conv, d_V_conv, d_R, lw.q_clip_scale, lw.rel_clip_scale, vc.sealkv,
                d_batch_slots, d_batch_pos, B, L,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps,
                d_block_tables, max_blocks_per_seq, stream);
        } else {
            launch_attn_prep_batch_verify(
                d_Q, d_K_conv, d_V_conv, d_R, lw.q_clip_scale, lw.rel_clip_scale,
                vc.k_cache, vc.v_cache, d_batch_slots, d_batch_pos,
                B, L, vc.cap, lw.is_local, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                d_block_tables, max_blocks_per_seq);
        }

        static const bool disable_batch_fp8_tc =
            (getenv("WARPGRID_BATCH_ATTN_NO_TC") != nullptr && atoi(getenv("WARPGRID_BATCH_ATTN_NO_TC")) != 0);
        static const bool disable_inline_batch_rel =
            (getenv("WARPGRID_NO_INLINE_VERIFY_REL") != nullptr && atoi(getenv("WARPGRID_NO_INLINE_VERIFY_REL")) != 0);
        bool inline_rel_batch = (!use_sealkv && has_fp8_tc && !disable_batch_fp8_tc && !disable_inline_batch_rel &&
                                 cfg.head_dim == 128 &&
                                 cfg.num_attention_heads == cfg.num_key_value_heads * 3 &&
                                 cfg.d_rel == 16 && cfg.rel_extent > 0 &&
                                 T <= kSampledVerifyMaxRows && L <= 8 &&
                                 d_split_scratch != nullptr &&
                                 vc.k_cache_fp8 != nullptr && vc.v_cache_fp8 != nullptr &&
                                 (lw.is_local || d_block_tables != nullptr));
        if (!inline_rel_batch) {
            if (T * cfg.num_attention_heads <= 256 && cfg.d_rel <= 32) {
                launch_rel_proj_small_t(d_R, lw.rel_proj, d_rel_logits, T * cfg.num_attention_heads, cfg.d_rel, cfg.rel_extent, stream);
            } else {
                float alpha = 1.0f, beta = 0.0f;
                CHECK_CUBLAS(cublasGemmEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    cfg.rel_extent, T * cfg.num_attention_heads, cfg.d_rel,
                    &alpha, lw.rel_proj, CUDA_R_16BF, cfg.rel_extent,
                    d_R, CUDA_R_16BF, cfg.d_rel, &beta,
                    d_rel_logits, CUDA_R_16BF, cfg.rel_extent, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
        }

        if (use_sealkv) {
            launch_attention_sealkv_batch_verify(
                d_Q, vc.sealkv, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                d_batch_slots, d_batch_pos, B, L,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent,
                d_block_tables, max_blocks_per_seq, stream);
        } else {
            launch_attention_batch_verify(
                d_Q, vc.k_cache, vc.v_cache, inline_rel_batch ? nullptr : d_rel_logits, d_gate, d_sinks, d_attn_raw,
                d_batch_slots, d_batch_pos, B, L, vc.cap, lw.is_local, cfg.sliding_window_size,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8, d_split_scratch,
                d_block_tables, max_blocks_per_seq,
                inline_rel_batch ? d_R : nullptr, inline_rel_batch ? lw.rel_proj : nullptr,
                use_cascade ? d_common_prefix_pages : nullptr, use_cascade, split_scratch_slots);
        }
        if (!disable_batch_dense_fp4 && T >= 32 && lw.wo_fp4 != nullptr) {
            launch_nvfp4_w4a4_gemm(d_attn_raw, lw.wo_fp4, lw.wo_fp4_sc, d_attn_proj, nullptr, T, D, q_dim, stream);
        } else if (T >= 16 && lw.wo_mxfp8 != nullptr) {
            linear_dense_mxfp8(d_attn_raw, lw.wo_mxfp8, lw.wo_mxfp8_sc, d_attn_proj, T, D, q_dim, false);
        } else {
            for (int off = 0; off < T; off += 8) {
                int ch = std::min(8, T - off);
                if (lw.wo_fp4) {
                    launch_nvfp4_w4a16_gemm(d_attn_raw + (int64_t)off * q_dim, lw.wo_fp4, lw.wo_fp4_sc,
                                            d_attn_proj + (int64_t)off * D, nullptr, ch, D, q_dim, stream);
                } else {
                    launch_fp8_small_gemm(d_attn_raw + (int64_t)off * q_dim, lw.wo_fp8, lw.wo_sc,
                                          d_attn_proj + (int64_t)off * D, nullptr, ch, D, q_dim, stream);
                }
            }
        }
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_attn_proj, (size_t)T * D, stream);
        launch_sconv_static_batch_verify(d_attn_proj, lw.attn_sconv_w, vc.attn_conv_state, vc.attn_conv_snap, d_batch_slots, d_attn_out, B, L, D, stream);

        bool first = (i % cfg.n_layers_per_attn_res_block == 0);
        int mlp_n_stack = num_blocks + (first ? 1 : 0);
        const __nv_bfloat16* mlp_last = first ? d_attn_out : partial;
        const __nv_bfloat16* mlp_add = first ? nullptr : d_attn_out;
        if (looped) {
            if (use_bf16_ctrl) {
                launch_attn_res(d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                    mlp_queries[i], 1, nullptr, d_fp32_mix_bf16, nullptr, T, D, cfg.rms_norm_eps, stream);
                launch_ctrl_pair_rms_down_tc_bf16(d_fp32_mix_bf16, d_messages_bf16 + (int64_t)3 * T * D, lw.ctrl_down[3], d_ctrl_h, T, D, cfg.loop_gate_rank, 1e-6f, stream);
                launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ctrl_h, lw.ctrl_gain[3], lw.ctrl_forget[3], d_fp32_mix_bf16, d_messages_bf16 + (int64_t)3 * T * D, lw.mlp_norm, d_mlp_in, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream);
            } else {
                launch_attn_res(d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                    mlp_queries[i], 1, nullptr, nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream);
                run_controller(lw, 3, d_fp32_mix, d_messages + (int64_t)3 * T * D, lw.mlp_norm, d_mlp_in, T);
            }
        } else {
            launch_attn_res(d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                mlp_queries[i], 1, lw.mlp_norm, d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);
        }

        if (T >= 16) {
            linear_bf16_to_fp32(d_mlp_in, lw.gate_weight, d_router_logits, T, cfg.n_routed_experts, D);
            launch_moe_router_topk(d_router_logits, lw.gate_bias, d_topk_ids, d_topk_weights,
                                   T, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
        } else {
            launch_moe_router(d_mlp_in, lw.gate_weight, lw.gate_bias, d_router_logits, d_topk_ids, d_topk_weights,
                              T, D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
        }
        if (tier_mgr.active()) {
            tier_mgr.execute_layer_moe(
                i, d_mlp_in, d_topk_ids, d_topk_weights,
                d_exp_tok_idx, d_exp_gammas, d_moe_act, d_moe_out_fp32, d_mlp_raw,
                d_exp_w13_bf16, d_exp_w2_bf16, d_exp_x, d_exp_gu, d_exp_act, d_exp_down,
                T, cublas, stream);
        } else if (T > 16) {
            run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, T);
        } else if (lw.is_q3) {
            launch_moe_q3(d_mlp_in, d_topk_ids, d_topk_weights,
                          lw.w13_weight, lw.w13_hi, lw.w13_q_scale, lw.w13_q_min,
                          lw.w2_weight, lw.w2_hi, lw.w2_q_scale, lw.w2_q_min,
                          d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                          cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else if (lw.is_q2) {
            launch_moe_q2(d_mlp_in, d_topk_ids, d_topk_weights,
                          lw.w13_weight, lw.w13_q_scale, lw.w13_q_min,
                          lw.w2_weight, lw.w2_q_scale, lw.w2_q_min,
                          d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                          cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else if (lw.is_mxfp8) {
            launch_moe_small_batch_mxfp8(d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                d_moe_uniq, d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else {
            launch_moe_small_batch_nvfp4(d_mlp_in, d_topk_ids, d_topk_weights,
                lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                d_moe_uniq, d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        }
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_mlp_raw, (size_t)T * D, stream);
        launch_sconv_static_batch_verify(d_mlp_raw, lw.mlp_sconv_w, vc.mlp_conv_state, vc.mlp_conv_snap, d_batch_slots, d_mlp_out, B, L, D, stream);

        if (first) {
            num_blocks += 1;
            launch_add_bf16(d_attn_out, d_mlp_out, d_stack + (int64_t)num_blocks * stack_stride, T * D, stream);
        } else {
            launch_add_bf16(partial, d_attn_out, d_attn_proj, T * D, stream);
            launch_add_bf16(d_attn_proj, d_mlp_out, partial, T * D, stream);
        }
    }

    launch_attn_res(d_stack, num_blocks, stack_stride, d_stack + (int64_t)num_blocks * stack_stride, nullptr,
        output_query, 1, final_norm_w, d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);
    if (dspark.loaded) {
        CHECK_CUDA(cudaMemcpyAsync(
            d_aux_states + (int64_t)3 * stack_stride, d_mlp_in,
            (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
}

void Inkling2Model::run_batch_verify_body(int B, int L) {
    int T = B * L;
    bool use_cascade = (tp_size == 1 && B >= 2 && common_prefix_pages >= 4 && d_common_prefix_pages != nullptr);
    if (use_cascade) {
        CHECK_CUDA(cudaMemcpyAsync(d_common_prefix_pages, &common_prefix_pages, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    const bool hot_batch = (B == 1 || B == 2 || B == 4 || B == 8 || B == 16 || B == 24 || B == max_slots);
    cudaGraph_t& g = use_cascade ? batch_verify_cascade_graphs[B][L] : batch_verify_graphs[B][L];
    cudaGraphExec_t& gx = use_cascade ? batch_verify_cascade_graph_execs[B][L] : batch_verify_graph_execs[B][L];
    const bool allow_graph = use_cuda_graph && B >= 1 && B <= kMaxDFlash2Slots && L >= 2 && L <= 8 &&
        T <= kSampledVerifyMaxRows && tp_comm.can_capture_graph(T, cfg.hidden_size) &&
        (gx != nullptr || hot_batch || ++batch_verify_hits[B][L] >= 2);
    if (allow_graph) {
        if (!gx) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_batch_verify_internal(B, L, use_cascade);
            CHECK_CUDA(cudaStreamEndCapture(stream, &g));
            CHECK_CUDA(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            fprintf(stderr, "[warpgrid] Captured B=%d L=%d (T=%d)%s batched verify CUDA graph!\n",
                    B, L, T, use_cascade ? " cascade" : "");
        }
        CHECK_CUDA(cudaGraphLaunch(gx, stream));
        tp_comm.check_health();
    } else {
        forward_batch_verify_internal(B, L, use_cascade);
    }
}

void Inkling2Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens)
{
    int T = B * L;
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardBatchVerify;
        c.B = B;
        c.L = L;
        c.extra = 0;
        tp_comm.ctrl.broadcast_cmd(c,
            std::vector<int32_t>(h_tokens, h_tokens + T),
            std::vector<int32_t>(h_slots, h_slots + B),
            std::vector<int32_t>(h_positions, h_positions + B));
    }
    CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_slots, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_pos, h_positions, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    run_batch_verify_body(B, L);
    const int D = cfg.hidden_size;
    if (unembed_fp4 && T <= max_logit_rows) {
        launch_nvfp4_w4a4_gemm(d_mlp_in, unembed_fp4, unembed_fp4_sc, nullptr, d_logits, T, vocab_local, D, stream);
        launch_batched_argmax_val(d_logits, d_out_token, d_out_val, T, vocab_local, vocab_start, 0.0f, stream);
    } else if (T >= 16 && T <= max_logit_rows) {
        if (unembed_bf16x) {
            launch_bf16x_lm_head(d_mlp_in, unembed_bf16x, d_logits, T, vocab_local, D, 0.0f, stream);
        } else {
            linear_unembed_to_fp32(d_mlp_in, d_logits, T);
        }
        launch_batched_argmax_val(d_logits, d_out_token, d_out_val, T, vocab_local, vocab_start, 0.0f, stream);
    } else {
        for (int off = 0; off < T; off += 8) {
            int chunk = std::min(8, T - off);
            launch_fp8_small_gemm(d_mlp_in + (int64_t)off * D, unembed_fp8, unembed_sc, nullptr, d_logits,
                                  chunk, vocab_local, D, stream);
            launch_batched_argmax_val(d_logits, d_out_token + off, d_out_val + off, chunk, vocab_local, vocab_start, 0.0f, stream);
        }
    }
    tp_reduce_argmax(T, h_out_tokens);
}

void Inkling2Model::forward_batch_verify_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, std::vector<float>& h_logits)
{
    int T = B * L;
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardBatchVerify;
        c.B = B;
        c.L = L;
        c.extra = 1;
        tp_comm.ctrl.broadcast_cmd(c,
            std::vector<int32_t>(h_tokens, h_tokens + T),
            std::vector<int32_t>(h_slots, h_slots + B),
            std::vector<int32_t>(h_positions, h_positions + B));
    }
    CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_slots, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_pos, h_positions, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    run_batch_verify_body(B, L);

    const size_t V = (size_t)cfg.unpadded_vocab_size;
    if (tp_rank == 0) h_logits.resize((size_t)T * V);
    const int D = cfg.hidden_size;
    if (unembed_fp4 && T <= max_logit_rows) {
        launch_nvfp4_w4a16_gemm(d_mlp_in, unembed_fp4, unembed_fp4_sc, nullptr, d_logits, T, vocab_local, D, stream);
        tp_gather_logits(T, d_logits, 0, h_logits);
    } else if (T >= 16 && T <= max_logit_rows) {
        if (unembed_bf16x) {
            launch_bf16x_lm_head(d_mlp_in, unembed_bf16x, d_logits, T, vocab_local, D, 0.0f, stream);
        } else {
            linear_unembed_to_fp32(d_mlp_in, d_logits, T);
        }
        tp_gather_logits(T, d_logits, 0, h_logits);
    } else {
        for (int off = 0; off < T; off += 8) {
            int chunk = std::min(8, T - off);
            launch_fp8_small_gemm(d_mlp_in + (int64_t)off * D, unembed_fp8, unembed_sc, nullptr, d_logits,
                                  chunk, vocab_local, D, stream);
            tp_gather_logits(chunk, d_logits, off, h_logits);
        }
    }
}

void Inkling2Model::forward_batch_verify_sampled_impl(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const SampledVerifyExtractArgs& args,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers)
{
    int T = B * L;
    CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_slots, h_slots, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_batch_pos, h_positions, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    run_batch_verify_body(B, L);

    const int D = cfg.hidden_size;
    bool seq_force_cpu[kMaxDFlash2Slots] = {};
    bool any_force_cpu = false;
    int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
    std::vector<SparseDryEntry> h_dry_entries;
    if (tp_rank == 0) {
        for (int b = 0; b < B && b < kMaxDFlash2Slots; ++b) {
            float mp = min_ps ? min_ps[b] : 0.0f;
            const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
            bool dry_ok = pack_sparse_dry_block(
                dt, h_tokens + b * L + 1, L - 1, b * L, h_dry_offsets, h_dry_entries);
            seq_force_cpu[b] = (mp > 0.0f) || !dry_ok;
            if (seq_force_cpu[b]) any_force_cpu = true;
        }
    }
    if (tp_size > 1) {
        int32_t dry_cnt = (tp_rank == 0) ? (int32_t)h_dry_entries.size() : 0;
        if (tp_rank == 0) {
            tp_comm.ctrl.broadcast_bytes(&dry_cnt, sizeof(dry_cnt));
            if (dry_cnt > 0) {
                tp_comm.ctrl.broadcast_bytes(h_dry_offsets, (size_t)(T + 1) * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(h_dry_entries.data(), (size_t)dry_cnt * sizeof(SparseDryEntry));
            }
        } else {
            tp_comm.ctrl.recv_bytes(&dry_cnt, sizeof(dry_cnt));
            if (dry_cnt > 0) {
                h_dry_entries.resize((size_t)dry_cnt);
                tp_comm.ctrl.recv_bytes(h_dry_offsets, (size_t)(T + 1) * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(h_dry_entries.data(), (size_t)dry_cnt * sizeof(SparseDryEntry));
            }
        }
    }
    const SparseDryEntry* dry_ent_ptr = nullptr;
    const int32_t* dry_off_ptr = nullptr;
    if (!h_dry_entries.empty()) {
        CHECK_CUDA(cudaMemcpyAsync(
            d_dry_entries, h_dry_entries.data(),
            h_dry_entries.size() * sizeof(SparseDryEntry),
            cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            d_dry_offsets, h_dry_offsets,
            (size_t)(T + 1) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
        dry_ent_ptr = d_dry_entries;
        dry_off_ptr = d_dry_offsets;
    }
    const bool use_full_head =
        (unembed_fp4 != nullptr && T <= max_logit_rows) ||
        (unembed_bf16x != nullptr && T >= 9 && T <= max_logit_rows) ||
        (T >= 16 && T <= max_logit_rows);
    const bool use_bf16_logits = use_full_head && tp_size == 1 && !any_force_cpu &&
        ((unembed_fp4 != nullptr && T >= 32) || (unembed_fp4 == nullptr && unembed_w_local != nullptr && T > 64));
    if (use_full_head) {
        if (use_bf16_logits) {
            __nv_bfloat16* d_logits_bf16 = reinterpret_cast<__nv_bfloat16*>(d_logits);
            if (unembed_fp4 != nullptr) {
                launch_nvfp4_w4a4_gemm(d_mlp_in, unembed_fp4, unembed_fp4_sc, d_logits_bf16, nullptr, T, vocab_local, D, stream);
            } else {
                linear_bf16(d_mlp_in, unembed_w_local, d_logits_bf16, T, vocab_local, D);
            }
            launch_sampled_verify_extract_bf16(
                d_logits_bf16, d_sampled_summaries, d_sampled_cands,
                T, 0, vocab_local, vocab_start, cfg.unpadded_vocab_size,
                cfg.final_logit_softcapping, args, stream, dry_ent_ptr, dry_off_ptr);
        } else {
            if (unembed_fp4) {
                launch_nvfp4_w4a4_gemm(d_mlp_in, unembed_fp4, unembed_fp4_sc, nullptr, d_logits, T, vocab_local, D, stream);
            } else if (unembed_bf16x && T <= 64) {
                launch_bf16x_lm_head(d_mlp_in, unembed_bf16x, d_logits, T, vocab_local, D, 0.0f, stream);
            } else {
                linear_unembed_to_fp32(d_mlp_in, d_logits, T);
            }
            launch_sampled_verify_extract(
                d_logits, d_sampled_summaries, d_sampled_cands,
                T, 0, vocab_local, vocab_start, cfg.unpadded_vocab_size,
                cfg.final_logit_softcapping, args, stream, dry_ent_ptr, dry_off_ptr);
        }
    } else {
        for (int off = 0; off < T; off += 8) {
            int chunk = std::min(8, T - off);
            launch_fp8_small_gemm(d_mlp_in + (int64_t)off * D, unembed_fp8, unembed_sc, nullptr, d_logits,
                                  chunk, vocab_local, D, stream);
            launch_sampled_verify_extract(
                d_logits, d_sampled_summaries, d_sampled_cands,
                chunk, off, vocab_local, vocab_start, cfg.unpadded_vocab_size,
                cfg.final_logit_softcapping, args, stream, dry_ent_ptr, dry_off_ptr);
        }
    }

    bool seq_ok[kMaxDFlash2Slots] = {};
    if (tp_size == 1 && draft_dists != nullptr &&
        dspark.loaded && dspark.df2_mode && dspark.d_df2_q_out != nullptr &&
        dspark.last_df2_q_stride >= L - 1 && B >= 1 && B <= kMaxDFlash2Slots && L >= 2 && L <= 8) {
        bool any_gpu_eligible = false;
        GpuBlockVerifyParams bv{};
        bv.draft_stride = dspark.last_df2_q_stride;
        bv.vocab_size = cfg.unpadded_vocab_size;
        for (int b = 0; b < B; ++b) {
            int tk = top_ks ? top_ks[b] : 0;
            if (!seq_force_cpu[b] && draft_dists[b] != nullptr && rngs[b] != nullptr &&
                temps[b] > 0.0f && tk >= 0 && tk <= 64 &&
                !(think_trackers && think_trackers[b] && think_trackers[b]->may_trigger_within(L))) {
                bv.temps[b] = temps[b];
                bv.top_ps[b] = top_ps[b];
                bv.top_ks[b] = tk;
                uint64_t hi = static_cast<uint64_t>((*rngs[b])());
                uint64_t lo = static_cast<uint64_t>((*rngs[b])());
                bv.seeds[b] = (hi << 32) | lo;
                any_gpu_eligible = true;
            } else {
                bv.temps[b] = 0.0f;
                bv.top_ps[b] = 1.0f;
                bv.top_ks[b] = -1;
                bv.seeds[b] = 0;
            }
        }
        if (any_gpu_eligible) {
            launch_gpu_block_verify(
                d_sampled_summaries, d_sampled_cands, dspark.d_df2_q_out, d_tokens,
                d_gpu_bv_results, B, L, bv, stream);
            SpecVerifyResult gpu_res[kMaxDFlash2Slots];
            CHECK_CUDA(cudaMemcpyAsync(gpu_res, d_gpu_bv_results, (size_t)B * sizeof(SpecVerifyResult), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            bool all_gpu_ok = true;
            for (int b = 0; b < B; ++b) {
                if (gpu_res[b].accepted >= 0) {
                    h_out_results[b] = gpu_res[b];
                    seq_ok[b] = true;
                } else {
                    all_gpu_ok = false;
                }
            }
            if (all_gpu_ok) return;
        }
    }

    std::vector<SampledRowSummary> all_sums;
    std::vector<SampledCand> all_cands;
    tp_collect_sampled_shards(T, all_sums, all_cands);

    if (tp_rank > 0) {
        uint8_t need_fallback = 0;
        tp_comm.ctrl.recv_bytes(&need_fallback, 1);
        if (need_fallback) {
            std::vector<float> dummy;
            if (use_full_head) {
                tp_gather_logits(T, d_logits, 0, dummy);
            } else {
                for (int off = 0; off < T; off += 8) {
                    int chunk = std::min(8, T - off);
                    launch_fp8_small_gemm(d_mlp_in + (int64_t)off * D, unembed_fp8, unembed_sc, nullptr, d_logits,
                                          chunk, vocab_local, D, stream);
                    tp_gather_logits(chunk, d_logits, off, dummy);
                }
            }
        }
        return;
    }

    std::vector<std::mt19937> saved_rngs((size_t)B);
    for (int b = 0; b < B; ++b) saved_rngs[(size_t)b] = *rngs[b];
    bool all_ok = true;
    for (int b = B - 1; b >= 0; --b) {
        if (seq_ok[b]) continue;
        if (b < kMaxDFlash2Slots && seq_force_cpu[b]) {
            all_ok = false;
            continue;
        }
        int tk = top_ks ? top_ks[b] : 0;
        const std::vector<std::vector<std::pair<double, int32_t>>>* qd = draft_dists ? draft_dists[b] : nullptr;
        if (speculative_verify_from_shards(
                all_sums.data(), all_cands.data(), tp_size, T, b * L, L - 1,
                cfg.unpadded_vocab_size, h_tokens + b * L + 1,
                temps[b], top_ps[b], *rngs[b], h_out_results[b], tk, qd)) {
            seq_ok[b] = true;
        } else {
            all_ok = false;
        }
    }
    uint8_t need_fallback = all_ok ? 0 : 1;
    if (tp_size > 1) {
        tp_comm.ctrl.broadcast_bytes(&need_fallback, 1);
    }
    if (!need_fallback) return;

    const size_t V = (size_t)cfg.unpadded_vocab_size;
    if (tp_size == 1 && use_full_head) {
        std::vector<float> seq_logits((size_t)L * V);
        std::vector<__nv_bfloat16> seq_logits_bf16;
        if (use_bf16_logits) seq_logits_bf16.resize((size_t)L * V);
        for (int b = B - 1; b >= 0; --b) {
            if (seq_ok[b]) continue;
            *rngs[b] = saved_rngs[(size_t)b];
            if (use_bf16_logits) {
                const __nv_bfloat16* d_logits_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_logits);
                CHECK_CUDA(cudaMemcpyAsync(
                    seq_logits_bf16.data(),
                    d_logits_bf16 + (size_t)b * (size_t)L * V,
                    (size_t)L * V * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                for (size_t idx = 0; idx < seq_logits.size(); ++idx) {
                    seq_logits[idx] = __bfloat162float(seq_logits_bf16[idx]);
                }
            } else {
                CHECK_CUDA(cudaMemcpyAsync(
                    seq_logits.data(),
                    d_logits + (size_t)b * (size_t)L * V,
                    (size_t)L * V * sizeof(float),
                    cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
            }
            int tk = top_ks ? top_ks[b] : 0;
            float mp = min_ps ? min_ps[b] : 0.0f;
            const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
            const std::vector<std::vector<std::pair<double, int32_t>>>* qd = draft_dists ? draft_dists[b] : nullptr;
            h_out_results[b] = speculative_verify_sequence(
                seq_logits.data(), L - 1, cfg.unpadded_vocab_size,
                h_tokens + b * L + 1, temps[b], top_ps[b], *rngs[b],
                cfg.final_logit_softcapping, qd, think_trackers ? think_trackers[b] : nullptr, tk, mp, dt);
        }
        return;
    }

    std::vector<float> h_logits((size_t)T * V);
    if (use_full_head) {
        tp_gather_logits(T, d_logits, 0, h_logits);
    } else {
        for (int off = 0; off < T; off += 8) {
            int chunk = std::min(8, T - off);
            launch_fp8_small_gemm(d_mlp_in + (int64_t)off * D, unembed_fp8, unembed_sc, nullptr, d_logits,
                                  chunk, vocab_local, D, stream);
            tp_gather_logits(chunk, d_logits, off, h_logits);
        }
    }
    for (int b = B - 1; b >= 0; --b) {
        if (seq_ok[b]) continue;
        *rngs[b] = saved_rngs[(size_t)b];
        int tk = top_ks ? top_ks[b] : 0;
        float mp = min_ps ? min_ps[b] : 0.0f;
        const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
        const std::vector<std::vector<std::pair<double, int32_t>>>* qd = draft_dists ? draft_dists[b] : nullptr;
        const float* seq_logits = h_logits.data() + (size_t)b * (size_t)L * V;
        h_out_results[b] = speculative_verify_sequence(
            seq_logits, L - 1, cfg.unpadded_vocab_size,
            h_tokens + b * L + 1, temps[b], top_ps[b], *rngs[b],
            cfg.final_logit_softcapping, qd, think_trackers ? think_trackers[b] : nullptr, tk, mp, dt);
    }
}

void Inkling2Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers)
{
    int T = B * L;
    if (T <= 0 || T > kSampledVerifyMaxRows) {
        std::vector<float> h_logits;
        forward_batch_verify_logits(h_tokens, h_slots, h_positions, B, L, h_logits);
        if (tp_rank > 0) return;
        const size_t V = (size_t)cfg.unpadded_vocab_size;
        for (int b = B - 1; b >= 0; --b) {
            int tk = top_ks ? top_ks[b] : 0;
            float mp = min_ps ? min_ps[b] : 0.0f;
            const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
            const std::vector<std::vector<std::pair<double, int32_t>>>* qd = draft_dists ? draft_dists[b] : nullptr;
            const float* seq_logits = h_logits.data() + (size_t)b * (size_t)L * V;
            h_out_results[b] = speculative_verify_sequence(
                seq_logits, L - 1, cfg.unpadded_vocab_size,
                h_tokens + b * L + 1, temps[b], top_ps[b], *rngs[b],
                cfg.final_logit_softcapping, qd, think_trackers ? think_trackers[b] : nullptr, tk, mp, dt);
        }
        return;
    }
    SampledVerifyExtractArgs args{};
    for (int b = 0; b < B; ++b) {
        fill_verify_row_args(
            args, b * L, L - 1, h_tokens + b * L + 1,
            temps[b], top_ps[b], think_trackers ? think_trackers[b] : nullptr,
            top_ks ? top_ks[b] : 0);
    }
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardBatchVerifySampled;
        c.B = B;
        c.L = L;
        tp_comm.ctrl.broadcast_cmd(c,
            std::vector<int32_t>(h_tokens, h_tokens + T),
            std::vector<int32_t>(h_slots, h_slots + B),
            std::vector<int32_t>(h_positions, h_positions + B),
            &args, sizeof(args));
    }
    forward_batch_verify_sampled_impl(
        h_tokens, h_slots, h_positions, B, L, args,
        temps, top_ps, rngs, think_trackers, h_out_results, top_ks, draft_dists,
        min_ps, dry_trackers);
}

void Inkling2Model::rollback_conv_states(int accepted_len, int slot_id) {
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::RollbackConv;
        c.T = accepted_len;
        c.slot_id = slot_id;
        tp_comm.ctrl.broadcast_cmd(c, {}, {}, {});
    }
    int32_t h_s = slot_id;
    int32_t h_e = accepted_len;
    CHECK_CUDA(cudaMemcpyAsync(d_rb_slots, &h_s, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_rb_emitted, &h_e, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_rollback_conv_states_batch(
        d_conv_dst_ptrs, d_conv_src_ptrs, d_conv_dims, conv_rollback_entries,
        d_rb_slots, d_rb_emitted, 1, cfg.hidden_size, stream);
}

void Inkling2Model::rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B) {
    if (B <= 0) return;
    if (tp_size > 1) {
        for (int b = 0; b < B; ++b) {
            rollback_conv_states(h_accepted_lens[b], h_slot_ids[b]);
        }
        return;
    }
    CHECK_CUDA(cudaMemcpyAsync(d_rb_slots, h_slot_ids, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_rb_emitted, h_accepted_lens, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_rollback_conv_states_batch(
        d_conv_dst_ptrs, d_conv_src_ptrs, d_conv_dims, conv_rollback_entries,
        d_rb_slots, d_rb_emitted, B, cfg.hidden_size, stream);
}

void Inkling2Model::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (!dspark.loaded || count <= 0 || slot_id >= dspark.max_dspark_slots) return;
    int D = cfg.hidden_size;
    if (d_aux_mega_ != nullptr && aux_mega_T_ > 0) {
        int mega_stride = aux_mega_T_ * D;
        for (int off = 0; off < count; off += max_batch_tokens) {
            int ch = std::min(max_batch_tokens, count - off);
            dspark.store_context_kv(d_aux_mega_ + (int64_t)(aux_tok_offset + off) * D, mega_stride, ch, start_pos + off, slot_id);
        }
        __nv_bfloat16* dst_aux = d_last_aux + (int64_t)slot_id * 4 * D;
        for (int tap = 0; tap < 4; ++tap) {
            CHECK_CUDA(cudaMemcpyAsync(
                dst_aux + (int64_t)tap * D,
                d_aux_mega_ + (int64_t)tap * mega_stride + (int64_t)(aux_tok_offset + count - 1) * D,
                D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        free_aux_mega();
        return;
    }
    if (!h_aux_mega_.empty() && aux_mega_T_ > 0) {
        int stack_stride = max_batch_tokens * D;
        int mega_stride = aux_mega_T_ * D;
        for (int off = 0; off < count; off += max_batch_tokens) {
            int ch = std::min(max_batch_tokens, count - off);
            for (int tap = 0; tap < 4; ++tap) {
                CHECK_CUDA(cudaMemcpyAsync(
                    d_aux_states + (int64_t)tap * stack_stride,
                    h_aux_mega_.data() + (size_t)tap * (size_t)mega_stride + (size_t)(aux_tok_offset + off) * (size_t)D,
                    (size_t)ch * (size_t)D * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, stream));
            }
            dspark.store_context_kv(d_aux_states, stack_stride, ch, start_pos + off, slot_id);
            if (off + ch == count) {
                __nv_bfloat16* dst_aux = d_last_aux + (int64_t)slot_id * 4 * D;
                for (int tap = 0; tap < 4; ++tap) {
                    CHECK_CUDA(cudaMemcpyAsync(
                        dst_aux + (int64_t)tap * D,
                        d_aux_states + (int64_t)tap * stack_stride + (int64_t)(ch - 1) * D,
                        D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        free_aux_mega();
        return;
    }
    int stack_stride = max_batch_tokens * D;
    dspark.store_context_kv(d_aux_states + (int64_t)aux_tok_offset * D, stack_stride, count, start_pos, slot_id);
    __nv_bfloat16* dst_aux = d_last_aux + (int64_t)slot_id * 4 * D;
    for (int tap = 0; tap < 4; ++tap) {
        CHECK_CUDA(cudaMemcpyAsync(
            dst_aux + (int64_t)tap * D,
            d_aux_states + (int64_t)tap * stack_stride + (int64_t)(aux_tok_offset + count - 1) * D,
            D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
}

void Inkling2Model::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B)
{
    if (!dspark.loaded || B <= 0) return;
    if (!dspark.df2_mode || B == 1) {
        for (int b = 0; b < B; ++b) {
            commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets[b]);
        }
        return;
    }
    int D = cfg.hidden_size;
    int stack_stride = max_batch_tokens * D;
    dspark.store_dflash2_context_kv_batch(d_aux_states, stack_stride, counts, start_pos, slot_ids, aux_tok_offsets, B);
}

void Inkling2Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ForwardLogits;
        c.T = T;
        c.start_pos = start_pos;
        c.slot_id = slot_id;
        tp_comm.ctrl.broadcast_cmd(c, std::vector<int32_t>(h_tokens, h_tokens + T), {}, {});
    }
    forward_internal(h_tokens, T, start_pos, slot_id);
    launch_batched_argmax_val(d_logits, d_out_token, d_out_val, 1, vocab_local, vocab_start, cfg.final_logit_softcapping, stream);
    if (tp_rank == 0) h_logits.resize(cfg.unpadded_vocab_size);
    tp_gather_logits(1, d_logits, 0, h_logits);
}

void Inkling2Model::free_slot_vision_local(int slot_id) {
    if (slot_id < 0 || slot_id >= kMaxSlotsCap) return;
    if (d_slot_vis_embeds[slot_id]) {
        cudaFree(d_slot_vis_embeds[slot_id]);
        d_slot_vis_embeds[slot_id] = nullptr;
    }
    if (d_slot_vis_pos[slot_id]) {
        cudaFree(d_slot_vis_pos[slot_id]);
        d_slot_vis_pos[slot_id] = nullptr;
    }
    slot_vis_count[slot_id] = 0;
}

void Inkling2Model::clear_slot_vision(int slot_id) {
    if (slot_id < 0 || slot_id >= kMaxSlotsCap) return;
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::ClearSlotVision;
        c.slot_id = slot_id;
        tp_comm.ctrl.broadcast_cmd(c, {}, {}, {});
    }
    if (d_slot_vis_embeds[slot_id] || d_slot_vis_pos[slot_id]) {
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    free_slot_vision_local(slot_id);
}

void Inkling2Model::prepare_slot_vision(
    int slot_id,
    const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id)
{
    if (slot_id < 0 || slot_id >= kMaxSlotsCap) throw std::runtime_error("prepare_slot_vision: invalid slot_id");
    if (tp_size > 1 && tp_rank == 0 && !tp_broadcast_guard) {
        TpStepCmd c{};
        c.op = TpOp::PrepareSlotVision;
        c.slot_id = slot_id;
        c.T = static_cast<int32_t>(images.size());
        c.extra = image_token_id;
        tp_comm.ctrl.broadcast_cmd(c, prompt_ids, {}, {});
        for (const auto& img : images) {
            int32_t hdr[3] = {
                img.grid_h, img.grid_w,
                static_cast<int32_t>(img.patches_f32.size())
            };
            tp_comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
            if (hdr[2] > 0) {
                tp_comm.ctrl.broadcast_bytes(
                    img.patches_f32.data(), static_cast<size_t>(hdr[2]) * sizeof(float));
            }
        }
    }
    if (d_slot_vis_embeds[slot_id] || d_slot_vis_pos[slot_id]) {
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    free_slot_vision_local(slot_id);
    if (images.empty() || !vision.loaded) return;

    std::vector<int32_t> pos_list;
    for (int32_t p = 0; p < static_cast<int32_t>(prompt_ids.size()); ++p) {
        if (prompt_ids[static_cast<size_t>(p)] == image_token_id) {
            pos_list.push_back(p);
        }
    }
    int total_vis = 0;
    for (const auto& img : images) total_vis += img.num_tokens();
    if (static_cast<int>(pos_list.size()) != total_vis) {
        throw std::runtime_error("prepare_slot_vision: image token count mismatch");
    }
    if (total_vis <= 0) return;

    int D = cfg.hidden_size;
    CHECK_CUDA(cudaMalloc(&d_slot_vis_embeds[slot_id], (size_t)total_vis * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_slot_vis_pos[slot_id], (size_t)total_vis * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(
        d_slot_vis_pos[slot_id], pos_list.data(),
        (size_t)total_vis * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    int offset = 0;
    for (const auto& img : images) {
        vision.encode_image(
            img, d_slot_vis_embeds[slot_id] + (int64_t)offset * D, cublas, stream);
        offset += img.num_tokens();
    }
    slot_vis_count[slot_id] = total_vis;
}

void Inkling2Model::shutdown_tp_workers() {
    if (tp_size > 1 && tp_rank == 0) {
        bool peer_gone = false;
        TpStepCmd c{};
        c.op = TpOp::Shutdown;
        try {
            tp_comm.ctrl.broadcast_cmd(c, {}, {}, {});
        } catch (...) {
            peer_gone = true;
        }
        sync_streams();
        destroy_cuda_graphs();
        if (peer_gone) {
            tp_comm.abort();
        } else {
            tp_comm.shutdown();
        }
    }
}

void Inkling2Model::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    tp_broadcast_guard = true;
    std::vector<int32_t> toks, slots, pos, out_buf(64);
    std::vector<float> logits;
    fprintf(stderr, "[warpgrid-tp] Worker rank %d entering step loop...\n", tp_rank);
    while (true) {
        TpStepCmd cmd{};
        tp_comm.ctrl.recv_cmd(cmd, toks, slots, pos);
        switch (cmd.op) {
            case TpOp::Shutdown:
                sync_streams();
                destroy_cuda_graphs();
                tp_comm.shutdown();
                return;
            case TpOp::ResetCache:
                reset_cache(cmd.slot_id);
                break;
            case TpOp::SetBlockTable:
                set_slot_block_table(cmd.slot_id, toks.data(), cmd.T);
                break;
            case TpOp::SaveSnapshot:
                save_boundary_snapshot(cmd.slot_id, cmd.extra);
                break;
            case TpOp::RestoreSnapshot:
                restore_boundary_snapshot(cmd.slot_id, cmd.extra);
                break;
            case TpOp::ForwardGreedy:
                (void)forward_and_greedy(toks.data(), cmd.T, cmd.start_pos, cmd.slot_id);
                break;
            case TpOp::ForwardLogits:
                forward_logits(toks.data(), cmd.T, cmd.start_pos, logits, cmd.slot_id);
                break;
            case TpOp::ForwardVerifyGreedy:
                if (cmd.extra) forward_verify_logits(toks.data(), cmd.T, cmd.start_pos, logits);
                else forward_verify_greedy(toks.data(), cmd.T, cmd.start_pos, out_buf.data());
                break;
            case TpOp::ForwardBatchDecode:
                if (cmd.extra) forward_batch_decode_logits(toks.data(), slots.data(), pos.data(), cmd.B, logits);
                else forward_batch_decode_greedy(toks.data(), slots.data(), pos.data(), cmd.B, out_buf.data());
                break;
            case TpOp::ForwardBatchVerify:
                if (cmd.extra) forward_batch_verify_logits(toks.data(), slots.data(), pos.data(), cmd.B, cmd.L, logits);
                else forward_batch_verify_greedy(toks.data(), slots.data(), pos.data(), cmd.B, cmd.L, out_buf.data());
                break;
            case TpOp::ForwardVerifySampled: {
                SampledVerifyExtractArgs sargs{};
                tp_comm.ctrl.recv_bytes(&sargs, sizeof(sargs));
                (void)forward_verify_sampled_impl(toks.data(), cmd.T, cmd.start_pos, sargs, 0.0f, 1.0f, nullptr, nullptr);
                break;
            }
            case TpOp::ForwardBatchVerifySampled: {
                SampledVerifyExtractArgs sargs{};
                tp_comm.ctrl.recv_bytes(&sargs, sizeof(sargs));
                forward_batch_verify_sampled_impl(
                    toks.data(), slots.data(), pos.data(), cmd.B, cmd.L, sargs,
                    nullptr, nullptr, nullptr, nullptr, nullptr);
                break;
            }
            case TpOp::RollbackConv:
                rollback_conv_states(cmd.T, cmd.slot_id);
                break;
            case TpOp::CommitDspark:
                commit_dspark_context(cmd.T, cmd.start_pos, cmd.slot_id, cmd.extra);
                break;
            case TpOp::PrepareSlotVision: {
                std::vector<PreprocessedImage> imgs(static_cast<size_t>(std::max(0, cmd.T)));
                for (int i = 0; i < cmd.T; ++i) {
                    int32_t hdr[3] = {};
                    tp_comm.ctrl.recv_bytes(hdr, sizeof(hdr));
                    imgs[static_cast<size_t>(i)].grid_h = hdr[0];
                    imgs[static_cast<size_t>(i)].grid_w = hdr[1];
                    imgs[static_cast<size_t>(i)].patches_f32.resize(static_cast<size_t>(std::max(0, hdr[2])));
                    if (hdr[2] > 0) {
                        tp_comm.ctrl.recv_bytes(
                            imgs[static_cast<size_t>(i)].patches_f32.data(),
                            static_cast<size_t>(hdr[2]) * sizeof(float));
                    }
                }
                prepare_slot_vision(cmd.slot_id, imgs, toks, cmd.extra);
                break;
            }
            case TpOp::ClearSlotVision:
                clear_slot_vision(cmd.slot_id);
                break;
        }
    }
}

} // namespace ink
