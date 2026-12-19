#include "models/nemochonk/cuda/model.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

namespace ink {

namespace {

inline void nc_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("NemoChonk CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

inline void nc_cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("NemoChonk cuBLAS error (") + what + "): " + std::to_string((int)st));
    }
}

inline std::string find_block_tensor(
    const SafetensorsFile& st,
    int mixer_sublayer,
    int ffn_sublayer,
    const std::string& suffix) {
    std::string k1 = "layers." + std::to_string(mixer_sublayer) + "." + suffix;
    if (st.has(k1)) return k1;
    if (ffn_sublayer >= 0) {
        std::string k2 = "layers." + std::to_string(ffn_sublayer) + "." + suffix;
        if (st.has(k2)) return k2;
    }
    return "";
}

inline std::string require_block_tensor(
    const SafetensorsFile& st,
    int mixer_sublayer,
    int ffn_sublayer,
    const std::string& suffix) {
    std::string k = find_block_tensor(st, mixer_sublayer, ffn_sublayer, suffix);
    if (k.empty()) {
        throw std::runtime_error("NemoChonk missing tensor: layers.{" + std::to_string(mixer_sublayer) + "," +
                                 std::to_string(ffn_sublayer) + "}." + suffix);
    }
    return k;
}

inline float bf16_bits_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void pwrite_all(int fd, const void* buf, size_t n, off_t off) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::pwrite(fd, p + done, n - done, off + (off_t)done);
        if (w <= 0) throw std::runtime_error("NemoChonk Cold-MoE pwrite failed");
        done += (size_t)w;
    }
}

inline void pread_all(int fd, void* buf, size_t n, off_t off) {
    uint8_t* p = reinterpret_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, off + (off_t)done);
        if (r <= 0) throw std::runtime_error("NemoChonk Cold-MoE pread failed");
        done += (size_t)r;
    }
}

}

NemoChonkModel::~NemoChonkModel() {
    if (cold_fd >= 0) {
        ::close(cold_fd);
        cold_fd = -1;
        if (!cold_file_path.empty()) ::unlink(cold_file_path.c_str());
    }
    for (auto& sl : slots) {
        if (sl.decode_graph_exec) cudaGraphExecDestroy(sl.decode_graph_exec);
        if (sl.decode_graph) cudaGraphDestroy(sl.decode_graph);
        for (int i = 0; i < 5; ++i) {
            if (sl.verify_graph_execs[i]) cudaGraphExecDestroy(sl.verify_graph_execs[i]);
            if (sl.verify_graphs[i]) cudaGraphDestroy(sl.verify_graphs[i]);
        }
        for (int i = 0; i < 4; ++i) {
            if (sl.mtp_draft_graph_execs[i]) cudaGraphExecDestroy(sl.mtp_draft_graph_execs[i]);
            if (sl.mtp_draft_graphs[i]) cudaGraphDestroy(sl.mtp_draft_graphs[i]);
        }
    }
    for (auto& ge : batch_graph_execs) {
        if (ge) cudaGraphExecDestroy(ge);
    }
    for (auto& g : batch_graphs) {
        if (g) cudaGraphDestroy(g);
    }
    for (void* p : owned_allocs) {
        if (p) cudaFree(p);
    }
    owned_allocs.clear();
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
    if (tp_size > 1) tp_comm.shutdown();
}

void* NemoChonkModel::gpu_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    nc_cuda_check(cudaMalloc(&p, bytes), "cudaMalloc");
    owned_allocs.push_back(p);
    return p;
}

float* NemoChonkModel::upload_f32_from_tensor(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count) {
    const auto& ti = st.info(name);
    size_t total = 1;
    for (int64_t d : ti.shape) total *= (size_t)d;
    size_t start = (size_t)row_start;
    size_t count = (row_count < 0) ? (total - start) : (size_t)row_count;
    std::vector<float> host(count);
    if (ti.dtype == "F32") {
        std::vector<float> full(total);
        st.read_into(name, full.data(), total * sizeof(float));
        std::memcpy(host.data(), full.data() + start, count * sizeof(float));
    } else if (ti.dtype == "BF16") {
        std::vector<uint16_t> raw(total);
        st.read_into(name, raw.data(), total * sizeof(uint16_t));
        for (size_t i = 0; i < count; ++i) host[i] = bf16_bits_to_f32(raw[start + i]);
    } else {
        throw std::runtime_error("Unsupported dtype for f32 upload (" + name + "): " + ti.dtype);
    }
    float* d = reinterpret_cast<float*>(gpu_alloc(count * sizeof(float)));
    nc_cuda_check(cudaMemcpy(d, host.data(), count * sizeof(float), cudaMemcpyHostToDevice), "upload_f32");
    return d;
}

__nv_bfloat16* NemoChonkModel::upload_bf16_from_tensor(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count,
    int row_cols) {
    const auto& ti = st.info(name);
    size_t total = 1;
    for (int64_t d : ti.shape) total *= (size_t)d;
    size_t stride = (row_cols > 0) ? (size_t)row_cols : 1u;
    size_t elem_start = (size_t)row_start * stride;
    size_t elem_count = (row_count < 0) ? (total - elem_start) : ((size_t)row_count * stride);

    if (ti.dtype == "BF16") {
        std::vector<uint16_t> host(elem_count);
        if (elem_start == 0 && elem_count == total) {
            st.read_into(name, host.data(), elem_count * sizeof(uint16_t));
        } else {
            st.read_slice(name, elem_start * sizeof(uint16_t), host.data(), elem_count * sizeof(uint16_t));
        }
        __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(elem_count * sizeof(__nv_bfloat16)));
        nc_cuda_check(cudaMemcpy(d, host.data(), elem_count * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_bf16");
        return d;
    }
    if (ti.dtype == "F32") {
        std::vector<float> src(elem_count);
        if (elem_start == 0 && elem_count == total) {
            st.read_into(name, src.data(), elem_count * sizeof(float));
        } else {
            st.read_slice(name, elem_start * sizeof(float), src.data(), elem_count * sizeof(float));
        }
        std::vector<uint16_t> host(elem_count);
        for (size_t i = 0; i < elem_count; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &src[i], 4);
            uint32_t lsb = (u >> 16) & 1u;
            host[i] = (uint16_t)((u + 0x7FFFu + lsb) >> 16);
        }
        __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(elem_count * sizeof(__nv_bfloat16)));
        nc_cuda_check(cudaMemcpy(d, host.data(), elem_count * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_bf16_from_f32");
        return d;
    }
    throw std::runtime_error("Unsupported dtype for bf16 upload (" + name + "): " + ti.dtype);
}

NemoChonkLinearWeight NemoChonkModel::upload_linear_rows(
    const SafetensorsFile& st,
    const std::string& base_name,
    int total_rows,
    int cols,
    int row_start,
    int local_rows,
    bool allow_fast_fp8) {
    (void)total_rows;
    NemoChonkLinearWeight w;
    w.rows = local_rows;
    w.cols = cols;
    std::string w_name = base_name + ".weight";
    const auto& ti = st.info(w_name);
    if (ti.dtype == "F8_E4M3") {
        size_t n = (size_t)local_rows * (size_t)cols;
        std::vector<uint8_t> host(n);
        st.read_slice(w_name, (size_t)row_start * (size_t)cols, host.data(), n);
        w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(n));
        nc_cuda_check(cudaMemcpy(w.fp8, host.data(), n, cudaMemcpyHostToDevice), "upload_fp8_rows");
        std::string s_name = st.has(base_name + ".weight_scale")
            ? (base_name + ".weight_scale")
            : (base_name + ".qscale_weight");
        const auto& si = st.info(s_name);
        size_t s_cols = (size_t)(cols / 32);
        size_t sn = (size_t)local_rows * s_cols;
        if (si.dtype == "U8") {
            std::vector<uint8_t> shost(sn);
            st.read_slice(s_name, (size_t)row_start * s_cols, shost.data(), sn);
            w.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(sn));
            nc_cuda_check(cudaMemcpy(w.scale_u8, shost.data(), sn, cudaMemcpyHostToDevice), "upload_fp8_su8_rows");
        } else {
            w.scale_f32 = upload_f32_from_tensor(st, s_name, row_start * (int)s_cols, (int)sn);
        }
    } else if (allow_fast_fp8 && fast_fp8 && (cols % 32 == 0) && local_rows >= 128) {
        size_t elem_start = (size_t)row_start * (size_t)cols;
        size_t elem_count = (size_t)local_rows * (size_t)cols;
        std::vector<uint16_t> bf16_host(elem_count);
        if (ti.dtype == "BF16") {
            st.read_slice(w_name, elem_start * sizeof(uint16_t), bf16_host.data(), elem_count * sizeof(uint16_t));
        } else if (ti.dtype == "F32") {
            std::vector<float> fraw(elem_count);
            st.read_slice(w_name, elem_start * sizeof(float), fraw.data(), elem_count * sizeof(float));
            for (size_t i = 0; i < elem_count; ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &fraw[i], 4);
                uint32_t lsb = (u >> 16) & 1u;
                bf16_host[i] = (uint16_t)((u + 0x7FFFu + lsb) >> 16);
            }
        } else {
            throw std::runtime_error("Unsupported dtype for fast_fp8 upload (" + w_name + "): " + ti.dtype);
        }
        std::vector<uint8_t> q_fp8((size_t)local_rows * (size_t)cols);
        std::vector<uint8_t> q_scale_u8((size_t)local_rows * (size_t)(cols / 32));
        nemochonk_quantize_bf16_to_mxfp8_block32(bf16_host.data(), q_fp8.data(), q_scale_u8.data(), local_rows, cols);
        w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(q_fp8.size()));
        w.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(q_scale_u8.size()));
        nc_cuda_check(cudaMemcpy(w.fp8, q_fp8.data(), q_fp8.size(), cudaMemcpyHostToDevice), "upload_fast_fp8_rows");
        nc_cuda_check(cudaMemcpy(w.scale_u8, q_scale_u8.data(), q_scale_u8.size(), cudaMemcpyHostToDevice), "upload_fast_fp8_su8_rows");
    } else {
        w.bf16 = upload_bf16_from_tensor(st, w_name, row_start, local_rows, cols);
    }
    return w;
}

NemoChonkLinearWeight NemoChonkModel::upload_linear_cols(
    const SafetensorsFile& st,
    const std::string& base_name,
    int rows,
    int total_cols,
    int col_start,
    int local_cols,
    bool allow_fast_fp8) {
    if (col_start == 0 && local_cols == total_cols) {
        return upload_linear_rows(st, base_name, rows, total_cols, 0, rows, allow_fast_fp8);
    }
    NemoChonkLinearWeight w;
    w.rows = rows;
    w.cols = local_cols;
    std::string w_name = base_name + ".weight";
    const auto& ti = st.info(w_name);
    if (ti.dtype == "F8_E4M3") {
        std::vector<uint8_t> full((size_t)rows * (size_t)total_cols);
        st.read_into(w_name, full.data(), full.size());
        std::vector<uint8_t> sliced((size_t)rows * (size_t)local_cols);
        for (int r = 0; r < rows; ++r) {
            std::memcpy(sliced.data() + (size_t)r * local_cols,
                        full.data() + (size_t)r * total_cols + col_start, (size_t)local_cols);
        }
        w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(sliced.size()));
        nc_cuda_check(cudaMemcpy(w.fp8, sliced.data(), sliced.size(), cudaMemcpyHostToDevice), "upload_fp8_cols");
        std::string s_name = st.has(base_name + ".weight_scale")
            ? (base_name + ".weight_scale")
            : (base_name + ".qscale_weight");
        const auto& si = st.info(s_name);
        int tot_sb = total_cols / 32;
        int loc_sb = local_cols / 32;
        int sb_start = col_start / 32;
        if (si.dtype == "U8") {
            std::vector<uint8_t> sfull((size_t)rows * (size_t)tot_sb);
            st.read_into(s_name, sfull.data(), sfull.size());
            std::vector<uint8_t> ssliced((size_t)rows * (size_t)loc_sb);
            for (int r = 0; r < rows; ++r) {
                std::memcpy(ssliced.data() + (size_t)r * loc_sb,
                            sfull.data() + (size_t)r * tot_sb + sb_start, (size_t)loc_sb);
            }
            w.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(ssliced.size()));
            nc_cuda_check(cudaMemcpy(w.scale_u8, ssliced.data(), ssliced.size(), cudaMemcpyHostToDevice), "upload_fp8_su8_cols");
        } else {
            std::vector<float> sfull((size_t)rows * (size_t)tot_sb);
            if (si.dtype == "BF16") {
                std::vector<uint16_t> sraw((size_t)rows * (size_t)tot_sb);
                st.read_into(s_name, sraw.data(), sraw.size() * sizeof(uint16_t));
                for (size_t i = 0; i < sraw.size(); ++i) sfull[i] = bf16_bits_to_f32(sraw[i]);
            } else {
                st.read_into(s_name, sfull.data(), sfull.size() * sizeof(float));
            }
            std::vector<float> ssliced((size_t)rows * (size_t)loc_sb);
            for (int r = 0; r < rows; ++r) {
                std::memcpy(ssliced.data() + (size_t)r * loc_sb,
                            sfull.data() + (size_t)r * tot_sb + sb_start, (size_t)loc_sb * sizeof(float));
            }
            w.scale_f32 = reinterpret_cast<float*>(gpu_alloc(ssliced.size() * sizeof(float)));
            nc_cuda_check(cudaMemcpy(w.scale_f32, ssliced.data(), ssliced.size() * sizeof(float), cudaMemcpyHostToDevice), "upload_fp8_sf32_cols");
        }
    } else {
        std::vector<uint16_t> full((size_t)rows * (size_t)total_cols);
        if (ti.dtype == "F32") {
            std::vector<float> fraw((size_t)rows * (size_t)total_cols);
            st.read_into(w_name, fraw.data(), fraw.size() * sizeof(float));
            for (size_t i = 0; i < fraw.size(); ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &fraw[i], 4);
                uint32_t lsb = (u >> 16) & 1u;
                full[i] = (uint16_t)((u + 0x7FFFu + lsb) >> 16);
            }
        } else {
            st.read_into(w_name, full.data(), full.size() * sizeof(uint16_t));
        }
        std::vector<uint16_t> sliced((size_t)rows * (size_t)local_cols);
        for (int r = 0; r < rows; ++r) {
            std::memcpy(sliced.data() + (size_t)r * local_cols,
                        full.data() + (size_t)r * total_cols + col_start,
                        (size_t)local_cols * sizeof(uint16_t));
        }
        if (allow_fast_fp8 && fast_fp8 && (local_cols % 32 == 0) && rows >= 128) {
            std::vector<uint8_t> q_fp8((size_t)rows * (size_t)local_cols);
            std::vector<uint8_t> q_scale_u8((size_t)rows * (size_t)(local_cols / 32));
            nemochonk_quantize_bf16_to_mxfp8_block32(sliced.data(), q_fp8.data(), q_scale_u8.data(), rows, local_cols);
            w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(q_fp8.size()));
            w.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(q_scale_u8.size()));
            nc_cuda_check(cudaMemcpy(w.fp8, q_fp8.data(), q_fp8.size(), cudaMemcpyHostToDevice), "upload_fast_fp8_cols");
            nc_cuda_check(cudaMemcpy(w.scale_u8, q_scale_u8.data(), q_scale_u8.size(), cudaMemcpyHostToDevice), "upload_fast_fp8_su8_cols");
        } else {
            w.bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sliced.size() * sizeof(__nv_bfloat16)));
            nc_cuda_check(cudaMemcpy(w.bf16, sliced.data(), sliced.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_bf16_cols");
        }
    }
    return w;
}

void NemoChonkModel::load(const std::string& model_path, int max_seq, int chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = NemoChonkConfig::load_from_dir(model_path);
    tp_plan = NemoChonkTpPlan::make(cfg, tp_size, tp_rank);
    cold_plan = NemoChonkColdMoePlan::make(tp_plan.e_count, cold_moe_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim);
    if (cold_plan.n_cold > 0) use_cuda_graph = false;

    max_seq_len = max_seq;
    max_chunk = chunk;
    max_batch_tokens = chunk;
    max_slots = std::max(1, n_slots);
    max_blocks_per_seq = (max_seq_len + 15) / 16;
    num_kv_blocks = max_blocks_per_seq * max_slots;

    if (tp_size > 1) {
        tp_comm.init(tp_size, tp_rank, tp_master);
    }

    nc_cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
    nc_cublas_check(cublasCreate(&cublas), "cublasCreate");
    nc_cublas_check(cublasSetStream(cublas, stream), "cublasSetStream");

    if (cold_plan.n_cold > 0) {
        static std::atomic<uint64_t> cold_inst_seq{0};
        uint64_t seq = cold_inst_seq.fetch_add(1, std::memory_order_relaxed);
        std::string dir = moe_nvme_dir.empty() ? "/tmp/wg-nemochonk-cold-moe" : moe_nvme_dir;
        std::filesystem::create_directories(dir);
        cold_file_path = dir + "/nemochonk_cold_r" + std::to_string(tp_rank) +
                         "_p" + std::to_string((long)::getpid()) + "_" + std::to_string(seq) + ".bin";
        cold_fd = ::open(cold_file_path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (cold_fd < 0) throw std::runtime_error("Cannot open Cold-MoE spill file: " + cold_file_path);
        cold_stage_buf.resize(cold_plan.aligned_expert_bytes, 0);
    }

    SafetensorsFile st;
    st.open(model_path);

    std::string emb_name = st.has("tok_embeddings.weight")
        ? "tok_embeddings.weight"
        : "mm_embeddings.tok_embeddings.weight";
    d_tok_embeddings = upload_bf16_from_tensor(st, emb_name);
    d_final_read_logit = upload_f32_from_tensor(st, "wide_residual_readout.read_logit");
    d_final_norm = upload_bf16_from_tensor(st, "norm.weight");
    lm_head = upload_linear_rows(
        st, "output", cfg.vocab_size, cfg.dim, tp_plan.vocab_start, tp_plan.vocab_local,
        nemochonk_should_quantize_lm_head(fast_fp8, tp_plan.vocab_local, cfg.dim));

    blocks.resize(cfg.blocks.size());
    const int D = cfg.dim;
    const int q_dim_loc = tp_plan.gdp_h_local * cfg.gdp.qk_head_dim;
    const int k_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const int v_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim;
    const int out_dim_loc = tp_plan.gdp_h_local * cfg.gdp.v_head_dim;
    const int q_row_start = tp_plan.gdp_h_start * cfg.gdp.qk_head_dim;
    const int k_row_start = tp_plan.gdp_h_start * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const int v_row_start = tp_plan.gdp_h_start * cfg.gdp.num_householder * cfg.gdp.v_head_dim;
    const int out_row_start = tp_plan.gdp_h_start * cfg.gdp.v_head_dim;

    const int dsa_q_dim_loc = tp_plan.dsa_h_local * cfg.head_dim;
    const int dsa_q_row_start = tp_plan.dsa_h_start * cfg.head_dim;
    const int dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;

    for (size_t b = 0; b < cfg.blocks.size(); ++b) {
        auto& bw = blocks[b];
        bw.spec = cfg.blocks[b];
        int ms = bw.spec.mixer_sublayer;
        int fs = bw.spec.ffn_sublayer;

        bw.attn_read_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "attention_connection.reader.read_logit"));
        bw.attn_write_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "attention_connection.writer.write_logit"));
        bw.attn_ret_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "attention_connection.writer.discount.retention_logit"));
        bw.attn_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "attention_norm.weight"));

        std::string attn_prefix = "layers." + std::to_string(ms) + ".attention";
        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            bw.wq = upload_linear_rows(st, attn_prefix + ".wq", cfg.gdp.q_dim(), D, q_row_start, q_dim_loc);
            bw.wk = upload_linear_rows(st, attn_prefix + ".wk", cfg.gdp.k_dim(), D, k_row_start, k_dim_loc);
            bw.wv = upload_linear_rows(st, attn_prefix + ".wv", cfg.gdp.v_dim(), D, v_row_start, v_dim_loc);
            bw.wo_gate = upload_linear_rows(st, attn_prefix + ".wo_gate", cfg.gdp.out_dim(), D, out_row_start, out_dim_loc);
            bw.wo = upload_linear_cols(st, attn_prefix + ".wo", D, cfg.gdp.out_dim(), out_row_start, out_dim_loc);
            bw.w_decay = upload_linear_rows(st, attn_prefix + ".w_decay", cfg.gdp.n_v_heads, D, tp_plan.gdp_h_start, tp_plan.gdp_h_local, false);
            bw.w_beta = upload_linear_rows(
                st, attn_prefix + ".w_beta", cfg.gdp.n_v_heads * cfg.gdp.num_householder, D,
                tp_plan.gdp_h_start * cfg.gdp.num_householder, tp_plan.gdp_h_local * cfg.gdp.num_householder, false);
            bw.q_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".q_conv1d.weight", q_row_start, q_dim_loc, cfg.gdp.conv_kernel_size);
            bw.k_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".k_conv1d.weight", k_row_start, k_dim_loc, cfg.gdp.conv_kernel_size);
            bw.v_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".v_conv1d.weight", v_row_start, v_dim_loc, cfg.gdp.conv_kernel_size);
            bw.A_log = upload_f32_from_tensor(st, attn_prefix + ".decay.A_log", tp_plan.gdp_h_start, tp_plan.gdp_h_local);
            bw.dt_bias = upload_f32_from_tensor(st, attn_prefix + ".decay.dt_bias", tp_plan.gdp_h_start, tp_plan.gdp_h_local);
            bw.o_norm = upload_bf16_from_tensor(st, attn_prefix + ".o_norm.weight", out_row_start, out_dim_loc, 1);
        } else {
            bw.wq = upload_linear_rows(st, attn_prefix + ".wq", cfg.n_heads * cfg.head_dim, D, dsa_q_row_start, dsa_q_dim_loc);
            bw.wk = upload_linear_rows(st, attn_prefix + ".wk", dsa_kv_dim, D, 0, dsa_kv_dim);
            bw.wv = upload_linear_rows(st, attn_prefix + ".wv", dsa_kv_dim, D, 0, dsa_kv_dim);
            bw.wo = upload_linear_cols(st, attn_prefix + ".wo", D, cfg.n_heads * cfg.head_dim, dsa_q_row_start, dsa_q_dim_loc);
            if (bw.spec.dsa_sharing == NemoChonkDsaSharing::Full) {
                std::string ip = attn_prefix + ".indexer";
                bw.idx_q_norm_w = upload_bf16_from_tensor(st, ip + ".q_input_norm.weight");
                bw.idx_q_norm_b = upload_bf16_from_tensor(st, ip + ".q_input_norm.bias");
                bw.idx_wq_b = upload_linear_rows(st, ip + ".wq_b", cfg.dsa.n_heads * cfg.dsa.head_dim, D, 0, cfg.dsa.n_heads * cfg.dsa.head_dim);
                bw.idx_wk = upload_linear_rows(st, ip + ".wk", cfg.dsa.head_dim, D, 0, cfg.dsa.head_dim, false);
                bw.idx_weights_proj = upload_linear_rows(st, ip + ".weights_proj", cfg.dsa.n_heads, D, 0, cfg.dsa.n_heads, false);
                bw.idx_k_norm_w = upload_bf16_from_tensor(st, ip + ".k_norm.weight");
                bw.idx_k_norm_b = upload_bf16_from_tensor(st, ip + ".k_norm.bias");
            }
        }

        if (bw.spec.ffn != NemoChonkFfnType::None) {
            bw.ffn_read_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "ffn_connection.reader.read_logit"));
            bw.ffn_write_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "ffn_connection.writer.write_logit"));
            bw.ffn_ret_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "ffn_connection.writer.discount.retention_logit"));
            bw.ffn_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "ffn_norm.weight"));
        }

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            std::string w1_full = find_block_tensor(st, ms, fs, "ffn.ffn.w1.weight");
            std::string ffn_base = !w1_full.empty()
                ? w1_full.substr(0, w1_full.size() - std::strlen(".w1.weight"))
                : require_block_tensor(st, ms, fs, "feed_forward.w1.weight").substr(0, require_block_tensor(st, ms, fs, "feed_forward.w1.weight").size() - std::strlen(".w1.weight"));
            bw.dense_w1 = upload_linear_rows(st, ffn_base + ".w1", cfg.hidden_dim, D, tp_plan.dense_i_start, tp_plan.dense_i_local);
            bw.dense_w2 = upload_linear_cols(st, ffn_base + ".w2", D, cfg.hidden_dim, tp_plan.dense_i_start, tp_plan.dense_i_local);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            std::string sc_r = find_block_tensor(st, ms, fs, "shortcut_moe_reader.read_logit");
            if (sc_r.empty()) sc_r = require_block_tensor(st, ms, fs, "shortcut_moe_connection.reader.read_logit");
            bw.sc_read_logit = upload_f32_from_tensor(st, sc_r);
            bw.sc_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "shortcut_moe_pre_norm.weight"));
            bw.gate_w = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "gate.weight"));
            std::string rb = find_block_tensor(st, ms, fs, "router_biases");
            if (!rb.empty()) bw.router_biases = upload_f32_from_tensor(st, rb);

            std::string dp = require_block_tensor(st, ms, fs, "routed_expert_down_proj.weight");
            bw.down_proj = upload_linear_rows(st, dp.substr(0, dp.size() - std::strlen(".weight")), cfg.moe.expert_latent_dim, D, 0, cfg.moe.expert_latent_dim);
            bw.routed_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "routed_expert_norm.weight"));
            std::string up = require_block_tensor(st, ms, fs, "routed_expert_up_proj.weight");
            bw.up_proj = upload_linear_rows(st, up.substr(0, up.size() - std::strlen(".weight")), D, cfg.moe.expert_latent_dim, 0, D);

            std::string sw1 = require_block_tensor(st, ms, fs, "shared_experts.w1.weight");
            std::string sw2 = require_block_tensor(st, ms, fs, "shared_experts.w2.weight");
            bw.shared_w1 = upload_linear_rows(
                st, sw1.substr(0, sw1.size() - std::strlen(".weight")),
                cfg.moe.expert_hidden_dim, D, tp_plan.shared_i_start, tp_plan.shared_i_local);
            bw.shared_w2 = upload_linear_cols(
                st, sw2.substr(0, sw2.size() - std::strlen(".weight")),
                D, cfg.moe.expert_hidden_dim, tp_plan.shared_i_start, tp_plan.shared_i_local);

            const int vram_slots = cold_plan.n_hot + cold_plan.n_dyn_slots;
            bw.exp_w1 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * cold_plan.w1_bytes));
            bw.exp_w1_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * cold_plan.w1s_bytes));
            bw.exp_w2 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * cold_plan.w2_bytes));
            bw.exp_w2_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * cold_plan.w2s_bytes));

            if (cold_plan.n_dyn_slots > 0) {
                bw.cold_cache.slot_expert.assign((size_t)cold_plan.n_dyn_slots, -1);
                bw.cold_cache.slot_stamp.assign((size_t)cold_plan.n_dyn_slots, 0u);
            }

            std::vector<uint8_t> h_w1((size_t)cold_plan.n_hot * cold_plan.w1_bytes);
            std::vector<uint8_t> h_w1s((size_t)cold_plan.n_hot * cold_plan.w1s_bytes);
            std::vector<uint8_t> h_w2((size_t)cold_plan.n_hot * cold_plan.w2_bytes);
            std::vector<uint8_t> h_w2s((size_t)cold_plan.n_hot * cold_plan.w2s_bytes);

            for (int le = 0; le < cold_plan.n_hot; ++le) {
                int ge = tp_plan.e_start + le;
                std::string ep = "experts." + std::to_string(ge) + ".";
                st.read_into(require_block_tensor(st, ms, fs, ep + "w1.weight"),
                             h_w1.data() + (size_t)le * cold_plan.w1_bytes, cold_plan.w1_bytes);
                st.read_into(require_block_tensor(st, ms, fs, ep + "w1.weight_scale"),
                             h_w1s.data() + (size_t)le * cold_plan.w1s_bytes, cold_plan.w1s_bytes);
                st.read_into(require_block_tensor(st, ms, fs, ep + "w2.weight"),
                             h_w2.data() + (size_t)le * cold_plan.w2_bytes, cold_plan.w2_bytes);
                st.read_into(require_block_tensor(st, ms, fs, ep + "w2.weight_scale"),
                             h_w2s.data() + (size_t)le * cold_plan.w2s_bytes, cold_plan.w2s_bytes);
            }
            nc_cuda_check(cudaMemcpy(bw.exp_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice), "exp_w1");
            nc_cuda_check(cudaMemcpy(bw.exp_w1_scale, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice), "exp_w1s");
            nc_cuda_check(cudaMemcpy(bw.exp_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice), "exp_w2");
            nc_cuda_check(cudaMemcpy(bw.exp_w2_scale, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice), "exp_w2s");

            for (int c = 0; c < cold_plan.n_cold; ++c) {
                int le = cold_plan.n_hot + c;
                int ge = tp_plan.e_start + le;
                std::string ep = "experts." + std::to_string(ge) + ".";
                st.read_into(require_block_tensor(st, ms, fs, ep + "w1.weight"),
                             cold_stage_buf.data() + cold_plan.off_w1, cold_plan.w1_bytes);
                st.read_into(require_block_tensor(st, ms, fs, ep + "w1.weight_scale"),
                             cold_stage_buf.data() + cold_plan.off_w1s, cold_plan.w1s_bytes);
                st.read_into(require_block_tensor(st, ms, fs, ep + "w2.weight"),
                             cold_stage_buf.data() + cold_plan.off_w2, cold_plan.w2_bytes);
                st.read_into(require_block_tensor(st, ms, fs, ep + "w2.weight_scale"),
                             cold_stage_buf.data() + cold_plan.off_w2s, cold_plan.w2s_bytes);
                off_t file_off = (off_t)(((size_t)bw.spec.moe_idx * (size_t)cold_plan.n_cold + (size_t)c) * cold_plan.aligned_expert_bytes);
                pwrite_all(cold_fd, cold_stage_buf.data(), cold_plan.aligned_expert_bytes, file_off);
            }
        }
    }

    if (cfg.mtp.enabled && draft_k > 0 && st.has("mtp_linear.weight")) {
        mtp.loaded = true;
        draft_k = std::min(draft_k, kMaxVerifyT - 1);
        mtp.norm_e = upload_bf16_from_tensor(st, "mtp_norm_e.weight");
        mtp.norm_h = upload_bf16_from_tensor(st, "mtp_norm_h.weight");
        mtp.norm_out = upload_bf16_from_tensor(st, "mtp_norm.weight");
        mtp.mtp_linear = upload_linear_rows(st, "mtp_linear", D, 2 * D, 0, D);

        auto& ml = mtp.layer;
        ml.spec.mixer = NemoChonkMixerType::DSA;
        ml.spec.dsa_sharing = NemoChonkDsaSharing::Full;
        ml.spec.ffn = NemoChonkFfnType::MoE;
        ml.spec.moe_idx = cfg.num_moe_blocks;

        std::string mp = "mtp_layers.0";
        ml.attn_norm = upload_bf16_from_tensor(st, mp + ".attention_norm.weight");
        std::string ap = mp + ".attention";
        ml.wq = upload_linear_rows(st, ap + ".wq", cfg.n_heads * cfg.head_dim, D, dsa_q_row_start, dsa_q_dim_loc);
        ml.wk = upload_linear_rows(st, ap + ".wk", dsa_kv_dim, D, 0, dsa_kv_dim);
        ml.wv = upload_linear_rows(st, ap + ".wv", dsa_kv_dim, D, 0, dsa_kv_dim);
        ml.wo = upload_linear_cols(st, ap + ".wo", D, cfg.n_heads * cfg.head_dim, dsa_q_row_start, dsa_q_dim_loc);

        std::string ip = ap + ".indexer";
        ml.idx_q_norm_w = upload_bf16_from_tensor(st, ip + ".q_input_norm.weight");
        ml.idx_q_norm_b = upload_bf16_from_tensor(st, ip + ".q_input_norm.bias");
        ml.idx_wq_b = upload_linear_rows(st, ip + ".wq_b", cfg.mtp.dsa_n_heads * cfg.mtp.dsa_head_dim, D, 0, cfg.mtp.dsa_n_heads * cfg.mtp.dsa_head_dim);
        ml.idx_wk = upload_linear_rows(st, ip + ".wk", cfg.mtp.dsa_head_dim, D, 0, cfg.mtp.dsa_head_dim, false);
        ml.idx_weights_proj = upload_linear_rows(st, ip + ".weights_proj", cfg.mtp.dsa_n_heads, D, 0, cfg.mtp.dsa_n_heads, false);
        ml.idx_k_norm_w = upload_bf16_from_tensor(st, ip + ".k_norm.weight");
        ml.idx_k_norm_b = upload_bf16_from_tensor(st, ip + ".k_norm.bias");

        ml.ffn_norm = upload_bf16_from_tensor(st, mp + ".ffn_norm.weight");
        ml.sc_norm = upload_bf16_from_tensor(st, mp + ".shortcut_moe_pre_norm.weight");
        ml.gate_w = upload_bf16_from_tensor(st, mp + ".gate.weight");
        if (st.has(mp + ".router_biases")) {
            ml.router_biases = upload_f32_from_tensor(st, mp + ".router_biases");
        }
        ml.down_proj = upload_linear_rows(st, mp + ".routed_expert_down_proj", cfg.moe.expert_latent_dim, D, 0, cfg.moe.expert_latent_dim);
        ml.routed_norm = upload_bf16_from_tensor(st, mp + ".routed_expert_norm.weight");
        ml.up_proj = upload_linear_rows(st, mp + ".routed_expert_up_proj", D, cfg.moe.expert_latent_dim, 0, D);
        ml.shared_w1 = upload_linear_rows(st, mp + ".shared_experts.w1", cfg.moe.expert_hidden_dim, D, tp_plan.shared_i_start, tp_plan.shared_i_local);
        ml.shared_w2 = upload_linear_cols(st, mp + ".shared_experts.w2", D, cfg.moe.expert_hidden_dim, tp_plan.shared_i_start, tp_plan.shared_i_local);

        const int vram_slots = cold_plan.n_hot + cold_plan.n_dyn_slots;
        ml.exp_w1 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * cold_plan.w1_bytes));
        ml.exp_w1_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * cold_plan.w1s_bytes));
        ml.exp_w2 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * cold_plan.w2_bytes));
        ml.exp_w2_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * cold_plan.w2s_bytes));
        if (cold_plan.n_dyn_slots > 0) {
            ml.cold_cache.slot_expert.assign((size_t)cold_plan.n_dyn_slots, -1);
            ml.cold_cache.slot_stamp.assign((size_t)cold_plan.n_dyn_slots, 0u);
        }
        std::vector<uint8_t> h_w1((size_t)cold_plan.n_hot * cold_plan.w1_bytes);
        std::vector<uint8_t> h_w1s((size_t)cold_plan.n_hot * cold_plan.w1s_bytes);
        std::vector<uint8_t> h_w2((size_t)cold_plan.n_hot * cold_plan.w2_bytes);
        std::vector<uint8_t> h_w2s((size_t)cold_plan.n_hot * cold_plan.w2s_bytes);
        for (int le = 0; le < cold_plan.n_hot; ++le) {
            int ge = tp_plan.e_start + le;
            std::string ep = mp + ".experts." + std::to_string(ge) + ".";
            st.read_into(ep + "w1.weight", h_w1.data() + (size_t)le * cold_plan.w1_bytes, cold_plan.w1_bytes);
            st.read_into(ep + "w1.weight_scale", h_w1s.data() + (size_t)le * cold_plan.w1s_bytes, cold_plan.w1s_bytes);
            st.read_into(ep + "w2.weight", h_w2.data() + (size_t)le * cold_plan.w2_bytes, cold_plan.w2_bytes);
            st.read_into(ep + "w2.weight_scale", h_w2s.data() + (size_t)le * cold_plan.w2s_bytes, cold_plan.w2s_bytes);
        }
        nc_cuda_check(cudaMemcpy(ml.exp_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice), "mtp_exp_w1");
        nc_cuda_check(cudaMemcpy(ml.exp_w1_scale, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice), "mtp_exp_w1s");
        nc_cuda_check(cudaMemcpy(ml.exp_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice), "mtp_exp_w2");
        nc_cuda_check(cudaMemcpy(ml.exp_w2_scale, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice), "mtp_exp_w2s");
        for (int c = 0; c < cold_plan.n_cold; ++c) {
            int le = cold_plan.n_hot + c;
            int ge = tp_plan.e_start + le;
            std::string ep = mp + ".experts." + std::to_string(ge) + ".";
            st.read_into(ep + "w1.weight", cold_stage_buf.data() + cold_plan.off_w1, cold_plan.w1_bytes);
            st.read_into(ep + "w1.weight_scale", cold_stage_buf.data() + cold_plan.off_w1s, cold_plan.w1s_bytes);
            st.read_into(ep + "w2.weight", cold_stage_buf.data() + cold_plan.off_w2, cold_plan.w2_bytes);
            st.read_into(ep + "w2.weight_scale", cold_stage_buf.data() + cold_plan.off_w2s, cold_plan.w2s_bytes);
            off_t file_off = (off_t)(((size_t)ml.spec.moe_idx * (size_t)cold_plan.n_cold + (size_t)c) * cold_plan.aligned_expert_bytes);
            pwrite_all(cold_fd, cold_stage_buf.data(), cold_plan.aligned_expert_bytes, file_off);
        }
    }

    if (!mtp.loaded) {
        if (spec_ngram) {
            draft_k = (draft_k > 0) ? std::min(draft_k, kMaxVerifyT - 1) : (kMaxVerifyT - 1);
        } else {
            draft_k = 0;
        }
    }
    const bool spec_enabled = mtp.loaded || spec_ngram;
    if (spec_ngram) {
        ngram_drafters.resize((size_t)max_slots);
        for (auto& nd : ngram_drafters) {
            nd.set_vocab_size(cfg.vocab_size);
        }
    }

    slots.resize((size_t)max_slots);
    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    for (int s = 0; s < max_slots; ++s) {
        auto& sl = slots[(size_t)s];
        sl.gdp_q_conv.resize((size_t)cfg.num_gdp_blocks, nullptr);
        sl.gdp_k_conv.resize((size_t)cfg.num_gdp_blocks, nullptr);
        sl.gdp_v_conv.resize((size_t)cfg.num_gdp_blocks, nullptr);
        sl.gdp_ssm.resize((size_t)cfg.num_gdp_blocks, nullptr);
        if (spec_enabled) {
            sl.ckpt_q_conv.resize((size_t)cfg.num_gdp_blocks, nullptr);
            sl.ckpt_k_conv.resize((size_t)cfg.num_gdp_blocks, nullptr);
            sl.ckpt_v_conv.resize((size_t)cfg.num_gdp_blocks, nullptr);
            sl.ckpt_ssm.resize((size_t)cfg.num_gdp_blocks, nullptr);
        }
        for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
            size_t qb = (size_t)q_dim_loc * conv_state_len * sizeof(__nv_bfloat16);
            size_t kb = (size_t)k_dim_loc * conv_state_len * sizeof(__nv_bfloat16);
            size_t vb = (size_t)v_dim_loc * conv_state_len * sizeof(__nv_bfloat16);
            size_t sb = (size_t)tp_plan.gdp_h_local * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float);
            sl.gdp_q_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(qb));
            sl.gdp_k_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(kb));
            sl.gdp_v_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(vb));
            sl.gdp_ssm[(size_t)g] = reinterpret_cast<float*>(gpu_alloc(sb));
            if (spec_enabled) {
                sl.ckpt_q_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)kMaxVerifyT * qb));
                sl.ckpt_k_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)kMaxVerifyT * kb));
                sl.ckpt_v_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)kMaxVerifyT * vb));
                sl.ckpt_ssm[(size_t)g] = reinterpret_cast<float*>(gpu_alloc((size_t)kMaxVerifyT * sb));
            }
        }
        sl.dsa_idx_k_cache.resize((size_t)cfg.num_dsa_indexers, nullptr);
        for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
            sl.dsa_idx_k_cache[(size_t)ix] = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_seq_len * kNemoChonkIndexerRowBytes));
        }
        sl.dsa_kv_cache.resize((size_t)cfg.num_dsa_blocks, nullptr);
        for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
            sl.dsa_kv_cache[(size_t)d] = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_seq_len * kNemoChonkKvRowBytes));
        }
        if (mtp.loaded) {
            sl.mtp_idx_k_cache = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_seq_len * kNemoChonkIndexerRowBytes));
            sl.mtp_kv_cache = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_seq_len * kNemoChonkKvRowBytes));
            sl.mtp_last_hidden = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)D * sizeof(__nv_bfloat16)));
        }
        execute_reset_cache_local(s);
    }

    d_gdp_q_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
    d_gdp_k_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
    d_gdp_v_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
    d_gdp_ssm_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        std::vector<__nv_bfloat16*> hq((size_t)max_slots), hk((size_t)max_slots), hv((size_t)max_slots);
        std::vector<float*> hs((size_t)max_slots);
        for (int s = 0; s < max_slots; ++s) {
            hq[(size_t)s] = slots[(size_t)s].gdp_q_conv[(size_t)g];
            hk[(size_t)s] = slots[(size_t)s].gdp_k_conv[(size_t)g];
            hv[(size_t)s] = slots[(size_t)s].gdp_v_conv[(size_t)g];
            hs[(size_t)s] = slots[(size_t)s].gdp_ssm[(size_t)g];
        }
        d_gdp_q_conv_ptrs[(size_t)g] = reinterpret_cast<__nv_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__nv_bfloat16*)));
        d_gdp_k_conv_ptrs[(size_t)g] = reinterpret_cast<__nv_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__nv_bfloat16*)));
        d_gdp_v_conv_ptrs[(size_t)g] = reinterpret_cast<__nv_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__nv_bfloat16*)));
        d_gdp_ssm_ptrs[(size_t)g] = reinterpret_cast<float**>(gpu_alloc((size_t)max_slots * sizeof(float*)));
        nc_cuda_check(cudaMemcpy(d_gdp_q_conv_ptrs[(size_t)g], hq.data(), (size_t)max_slots * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "ptr_q");
        nc_cuda_check(cudaMemcpy(d_gdp_k_conv_ptrs[(size_t)g], hk.data(), (size_t)max_slots * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "ptr_k");
        nc_cuda_check(cudaMemcpy(d_gdp_v_conv_ptrs[(size_t)g], hv.data(), (size_t)max_slots * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "ptr_v");
        nc_cuda_check(cudaMemcpy(d_gdp_ssm_ptrs[(size_t)g], hs.data(), (size_t)max_slots * sizeof(float*), cudaMemcpyHostToDevice), "ptr_s");
    }
    d_dsa_idx_k_ptrs.resize((size_t)cfg.num_dsa_indexers, nullptr);
    for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
        std::vector<uint8_t*> hp((size_t)max_slots);
        for (int s = 0; s < max_slots; ++s) hp[(size_t)s] = slots[(size_t)s].dsa_idx_k_cache[(size_t)ix];
        d_dsa_idx_k_ptrs[(size_t)ix] = reinterpret_cast<uint8_t**>(gpu_alloc((size_t)max_slots * sizeof(uint8_t*)));
        nc_cuda_check(cudaMemcpy(d_dsa_idx_k_ptrs[(size_t)ix], hp.data(), (size_t)max_slots * sizeof(uint8_t*), cudaMemcpyHostToDevice), "ptr_idx");
    }
    d_dsa_kv_ptrs.resize((size_t)cfg.num_dsa_blocks, nullptr);
    for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
        std::vector<uint8_t*> hp((size_t)max_slots);
        for (int s = 0; s < max_slots; ++s) hp[(size_t)s] = slots[(size_t)s].dsa_kv_cache[(size_t)d];
        d_dsa_kv_ptrs[(size_t)d] = reinterpret_cast<uint8_t**>(gpu_alloc((size_t)max_slots * sizeof(uint8_t*)));
        nc_cuda_check(cudaMemcpy(d_dsa_kv_ptrs[(size_t)d], hp.data(), (size_t)max_slots * sizeof(uint8_t*), cudaMemcpyHostToDevice), "ptr_kv");
    }
    batch_graphs.assign((size_t)(max_slots + 1), nullptr);
    batch_graph_execs.assign((size_t)(max_slots + 1), nullptr);
    batch_graph_captured.assign((size_t)(max_slots + 1), false);

    const int Tmax = std::max(max_chunk, std::max(kMaxVerifyT, max_slots));
    d_tok_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * sizeof(int32_t)));
    d_decode_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_verify_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_mtp_pos = reinterpret_cast<int32_t*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(int32_t)));
    d_batch_slots = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_slots * sizeof(int32_t)));
    d_batch_pos = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_slots * sizeof(int32_t)));
    d_batch_argmax = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_slots * sizeof(int32_t)));
    d_batch_local_pairs = reinterpret_cast<float*>(gpu_alloc((size_t)max_slots * 2 * sizeof(float)));
    d_batch_all_pairs = reinterpret_cast<float*>(gpu_alloc((size_t)std::max(1, tp_size) * (size_t)max_slots * 2 * sizeof(float)));
    d_argmax = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_local_argmax_pair = reinterpret_cast<float*>(gpu_alloc(2 * sizeof(float)));
    d_all_argmax_pairs = reinterpret_cast<float*>(gpu_alloc((size_t)std::max(1, tp_size) * 2 * sizeof(float)));
    d_streams = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.num_residuals * D * sizeof(__nv_bfloat16)));
    d_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_sc_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_mixer_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_ffn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_shared_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));

    int max_q = std::max(q_dim_loc, dsa_q_dim_loc);
    int max_k = std::max(k_dim_loc, dsa_kv_dim);
    int max_v = std::max(v_dim_loc, dsa_kv_dim);
    d_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_q * sizeof(__nv_bfloat16)));
    d_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_k * sizeof(__nv_bfloat16)));
    d_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_v * sizeof(__nv_bfloat16)));
    d_q_conv = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * q_dim_loc * sizeof(__nv_bfloat16)));
    d_k_conv = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * k_dim_loc * sizeof(__nv_bfloat16)));
    d_v_conv = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * v_dim_loc * sizeof(__nv_bfloat16)));
    d_gate = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * out_dim_loc * sizeof(__nv_bfloat16)));
    d_decay = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * tp_plan.gdp_h_local * sizeof(__nv_bfloat16)));
    d_beta = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * tp_plan.gdp_h_local * cfg.gdp.num_householder * sizeof(__nv_bfloat16)));
    d_attn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * std::max(out_dim_loc, dsa_q_dim_loc) * sizeof(__nv_bfloat16)));
    d_attn_normed = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * out_dim_loc * sizeof(__nv_bfloat16)));

    int max_idx_h = mtp.loaded ? std::max(cfg.dsa.n_heads, cfg.mtp.dsa_n_heads) : cfg.dsa.n_heads;
    int max_idx_d = mtp.loaded ? std::max(cfg.dsa.head_dim, cfg.mtp.dsa_head_dim) : cfg.dsa.head_dim;
    int max_idx_topk = mtp.loaded ? std::max(cfg.dsa.topk, cfg.mtp.dsa_topk) : cfg.dsa.topk;
    d_idx_qin = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_idx_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_idx_h * max_idx_d * sizeof(__nv_bfloat16)));
    d_idx_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_idx_d * sizeof(__nv_bfloat16)));
    d_idx_w = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_idx_h * sizeof(__nv_bfloat16)));
    d_idx_q_fp8 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)Tmax * max_idx_h * max_idx_d));
    d_idx_w_scaled = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * max_idx_h * sizeof(float)));
    d_idx_scores = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * (size_t)max_seq_len * sizeof(float)));
    d_topk_indices = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * (size_t)max_idx_topk * sizeof(int32_t)));

    int max_inter = std::max(tp_plan.dense_i_local, tp_plan.shared_i_local);
    d_dense_inter = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_inter * sizeof(__nv_bfloat16)));
    d_router_logits = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts * sizeof(float)));
    d_moe_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    d_moe_slot_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    d_moe_wts = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(float)));
    d_h_lat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__nv_bfloat16)));
    d_moe_inter = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(
        (size_t)Tmax * cfg.moe.num_experts_per_tok * cfg.moe.expert_hidden_dim * sizeof(__nv_bfloat16)));
    d_y_lat_f32 = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(float)));
    d_y_lat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__nv_bfloat16)));
    d_y_lat_normed = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__nv_bfloat16)));
    const int logits_rows = std::max(max_slots, spec_enabled ? kMaxVerifyT : 1);
    d_logits_local = reinterpret_cast<float*>(gpu_alloc((size_t)logits_rows * (size_t)tp_plan.vocab_local * sizeof(float)));
    d_logits = (tp_size > 1)
        ? reinterpret_cast<float*>(gpu_alloc((size_t)cfg.vocab_size * sizeof(float)))
        : d_logits_local;
    if (spec_enabled) {
        d_verify_h = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)kMaxVerifyT * (size_t)D * sizeof(__nv_bfloat16)));
        d_verify_argmax = reinterpret_cast<int32_t*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(int32_t)));
        d_verify_local_pairs = reinterpret_cast<float*>(gpu_alloc((size_t)kMaxVerifyT * 2 * sizeof(float)));
        d_verify_all_pairs = reinterpret_cast<float*>(gpu_alloc((size_t)std::max(1, tp_size) * (size_t)kMaxVerifyT * 2 * sizeof(float)));
    }
    if (mtp.loaded) {
        d_mtp_e = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_h = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_eh = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * 2 * (size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_res = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_tok = reinterpret_cast<int32_t*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(int32_t)));
    }

    size_t max_lin_elems = (size_t)D * (size_t)std::max({
        tp_plan.dense_i_local, tp_plan.shared_i_local, k_dim_loc, dsa_q_dim_loc, 2 * D});
    if (fast_fp8) {
        fp8_dequant_cap_elems = max_lin_elems;
        d_fp8_dequant_bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(fp8_dequant_cap_elems * sizeof(__nv_bfloat16)));
    }

    auto t1 = std::chrono::steady_clock::now();
    model_load_s = std::chrono::duration<double>(t1 - t0).count();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr, "[nemochonk] rank=%d/%d Loaded %zu blocks (%d GDP, %d DSA, %d MoE [hot=%d cold=%d], %d Dense, mtp=%d, ngram=%d, fast_fp8=%d, lm_fp8=%d) in %.2f s | VRAM used=%.2f GB, free=%.2f GB\n",
            tp_rank, tp_size, blocks.size(), cfg.num_gdp_blocks, cfg.num_dsa_blocks, cfg.num_moe_blocks,
            cold_plan.n_hot, cold_plan.n_cold, cfg.num_dense_ffn_blocks,
            mtp.loaded ? 1 : 0, spec_ngram ? 1 : 0, fast_fp8 ? 1 : 0, lm_head.is_mxfp8() ? 1 : 0,
            model_load_s, (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
            (double)free_b / (1024.0 * 1024.0 * 1024.0));
}

void NemoChonkModel::bcast_tp_cmd(const DsTpStepCmd& cmd, const int32_t* tokens, int n_toks) {
    if (tp_size <= 1 || tp_rank != 0) return;
    tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
    if (n_toks > 0 && tokens) {
        tp_comm.ctrl.broadcast_bytes(tokens, (size_t)n_toks * sizeof(int32_t));
    }
}

void NemoChonkModel::shutdown_tp_workers() {
    if (tp_size <= 1 || tp_rank != 0) return;
    DsTpStepCmd cmd{};
    cmd.op = DsTpOp::Shutdown;
    try {
        bcast_tp_cmd(cmd);
    } catch (...) {
    }
}

void NemoChonkModel::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    std::vector<int32_t> tok_buf;
    while (true) {
        DsTpStepCmd cmd{};
        try {
            tp_comm.ctrl.recv_bytes(&cmd, sizeof(cmd));
        } catch (...) {
            break;
        }
        if (cmd.op == DsTpOp::Shutdown) break;
        if (cmd.n_toks > 0) {
            tok_buf.resize((size_t)cmd.n_toks);
            tp_comm.ctrl.recv_bytes(tok_buf.data(), (size_t)cmd.n_toks * sizeof(int32_t));
        }
        if (cmd.op == DsTpOp::ResetCache) {
            execute_reset_cache_local(cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardGreedy) {
            execute_forward_greedy_local(tok_buf.data(), cmd.T, cmd.start_pos, cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardLogits) {
            execute_forward_logits_local(tok_buf.data(), cmd.T, cmd.start_pos, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardBatchDecode) {
            int B = cmd.T;
            const int32_t* bt = tok_buf.data();
            const int32_t* bs = tok_buf.data() + B;
            const int32_t* bp = tok_buf.data() + 2 * B;
            if (cmd.start_pos == 0) {
                execute_batch_decode_greedy_local(bt, bs, bp, B, nullptr);
            } else {
                execute_batch_decode_logits_local(bt, bs, bp, B, nullptr);
            }
        } else if (cmd.op == DsTpOp::DsparkDraft) {
            execute_draft_local(tok_buf.data(), cmd.n_toks, cmd.start_pos, cmd.T, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardVerify) {
            execute_verify_local(tok_buf.data(), cmd.T, cmd.start_pos, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::SampledExtract) {
            execute_verify_logits_local(tok_buf.data(), cmd.T, cmd.start_pos, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::CompactTreeKv) {
            execute_rollback_local(cmd.T, cmd.slot_id);
        } else if (cmd.op == DsTpOp::DsparkCommit) {
            if (mtp.loaded && cmd.T >= 1 && cmd.T <= kMaxVerifyT) {
                auto& sl = slots[(size_t)cmd.slot_id];
                if (sl.verify_pending) {
                    sl.verify_pending = false;
                    bool skipped_mtp = (cmd.n_toks > 0 && tok_buf[0] != 0);
                    const int D = cfg.dim;
                    int acc = cmd.T - 1;
                    if (skipped_mtp && cmd.start_pos > 0) {
                        run_mtp_step(1, cmd.start_pos - 1, d_tok_ids, sl.mtp_last_hidden, d_mtp_h, nullptr, cmd.slot_id);
                    }
                    if (acc > 0) {
                        run_mtp_step(acc, cmd.start_pos, d_tok_ids + 1, d_verify_h, d_mtp_h, nullptr, cmd.slot_id);
                    }
                    nc_cuda_check(cudaMemcpyAsync(
                        sl.mtp_last_hidden,
                        d_verify_h + (size_t)acc * (size_t)D,
                        (size_t)D * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream), "mtp_commit_h_w");
                }
            }
        }
    }
}

void NemoChonkModel::execute_reset_cache_local(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)slots.size()) return;
    auto& sl = slots[(size_t)slot_id];
    sl.verify_pending = false;
    sl.last_draft_skipped_mtp = false;
    sl.mtp_context_valid = true;
    if (slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].reset();
    }
    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const size_t q_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.qk_head_dim) * conv_state_len * sizeof(__nv_bfloat16);
    const size_t k_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim) * conv_state_len * sizeof(__nv_bfloat16);
    const size_t v_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim) * conv_state_len * sizeof(__nv_bfloat16);
    const size_t ssm_bytes = (size_t)tp_plan.gdp_h_local * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        nc_cuda_check(cudaMemsetAsync(sl.gdp_q_conv[(size_t)g], 0, q_bytes, stream), "memset_q_conv");
        nc_cuda_check(cudaMemsetAsync(sl.gdp_k_conv[(size_t)g], 0, k_bytes, stream), "memset_k_conv");
        nc_cuda_check(cudaMemsetAsync(sl.gdp_v_conv[(size_t)g], 0, v_bytes, stream), "memset_v_conv");
        nc_cuda_check(cudaMemsetAsync(sl.gdp_ssm[(size_t)g], 0, ssm_bytes, stream), "memset_ssm");
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "reset_cache_sync");
}

void NemoChonkModel::reset_cache(int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ResetCache;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd);
    }
    execute_reset_cache_local(slot_id);
}

void NemoChonkModel::resolve_cold_slots(NemoChonkBlockWeights& bw, int tok_offset, int T_sub) {
    const int K = cfg.moe.num_experts_per_tok;
    const int n = T_sub * K;
    const int base = tok_offset * K;
    std::vector<int32_t> h_ids((size_t)n);
    std::vector<int32_t> h_slots((size_t)n, -1);
    nc_cuda_check(cudaMemcpyAsync(h_ids.data(), d_moe_ids + base, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "cold_copy_ids");
    nc_cuda_check(cudaStreamSynchronize(stream), "cold_sync_ids");

    auto& cc = bw.cold_cache;
    for (int i = 0; i < n; ++i) {
        int32_t ge = h_ids[(size_t)i];
        if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) {
            h_slots[(size_t)i] = -1;
            continue;
        }
        int32_t le = ge - tp_plan.e_start;
        if (le < cold_plan.n_hot) {
            h_slots[(size_t)i] = le;
            continue;
        }
        int32_t cold_idx = le - cold_plan.n_hot;
        int hit = -1;
        for (int s = 0; s < cold_plan.n_dyn_slots; ++s) {
            if (cc.slot_expert[(size_t)s] == cold_idx) {
                hit = s;
                break;
            }
        }
        if (hit < 0) {
            int victim = 0;
            for (int s = 1; s < cold_plan.n_dyn_slots; ++s) {
                if (cc.slot_stamp[(size_t)s] < cc.slot_stamp[(size_t)victim]) victim = s;
            }
            off_t file_off = (off_t)(((size_t)bw.spec.moe_idx * (size_t)cold_plan.n_cold + (size_t)cold_idx) * cold_plan.aligned_expert_bytes);
            pread_all(cold_fd, cold_stage_buf.data(), cold_plan.aligned_expert_bytes, file_off);
            int dst_slot = cold_plan.n_hot + victim;
            nc_cuda_check(cudaMemcpyAsync(
                bw.exp_w1 + (size_t)dst_slot * cold_plan.w1_bytes,
                cold_stage_buf.data() + cold_plan.off_w1, cold_plan.w1_bytes, cudaMemcpyHostToDevice, stream), "cold_w1");
            nc_cuda_check(cudaMemcpyAsync(
                bw.exp_w1_scale + (size_t)dst_slot * cold_plan.w1s_bytes,
                cold_stage_buf.data() + cold_plan.off_w1s, cold_plan.w1s_bytes, cudaMemcpyHostToDevice, stream), "cold_w1s");
            nc_cuda_check(cudaMemcpyAsync(
                bw.exp_w2 + (size_t)dst_slot * cold_plan.w2_bytes,
                cold_stage_buf.data() + cold_plan.off_w2, cold_plan.w2_bytes, cudaMemcpyHostToDevice, stream), "cold_w2");
            nc_cuda_check(cudaMemcpyAsync(
                bw.exp_w2_scale + (size_t)dst_slot * cold_plan.w2s_bytes,
                cold_stage_buf.data() + cold_plan.off_w2s, cold_plan.w2s_bytes, cudaMemcpyHostToDevice, stream), "cold_w2s");
            cc.slot_expert[(size_t)victim] = cold_idx;
            hit = victim;
        }
        cc.slot_stamp[(size_t)hit] = ++cc.tick;
        h_slots[(size_t)i] = cold_plan.n_hot + hit;
    }
    nc_cuda_check(cudaMemcpyAsync(d_moe_slot_ids + base, h_slots.data(), (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "cold_push_slots");
}

void NemoChonkModel::allreduce_bf16(__nv_bfloat16* dev_buf, size_t count) {
    if (tp_size <= 1 || count == 0) return;
    tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(dev_buf), count, stream);
}

void NemoChonkModel::linear_proj(int T, const __nv_bfloat16* x, const NemoChonkLinearWeight& W, __nv_bfloat16* y) {
    if (W.is_mxfp8()) {
        if (T > 8 && d_fp8_dequant_bf16 && (size_t)W.rows * (size_t)W.cols <= fp8_dequant_cap_elems && (W.cols & 31) == 0) {
            launch_nemochonk_mxfp8_dequant_bf16(W.fp8, W.scale_f32, W.scale_u8, d_fp8_dequant_bf16, W.rows, W.cols, stream);
            float alpha = 1.0f;
            float beta = 0.0f;
            nc_cublas_check(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    W.rows,
                    T,
                    W.cols,
                    &alpha,
                    d_fp8_dequant_bf16,
                    CUDA_R_16BF,
                    W.cols,
                    x,
                    CUDA_R_16BF,
                    W.cols,
                    &beta,
                    y,
                    CUDA_R_16BF,
                    W.rows,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "linear_proj_fp8_gemm");
            return;
        }
        launch_nemochonk_mxfp8_linear(x, W.fp8, W.scale_f32, W.scale_u8, y, T, W.rows, W.cols, stream);
        return;
    }
    if (T == 1) {
        launch_nemochonk_bf16_gemv(x, W.bf16, y, W.rows, W.cols, stream);
        return;
    }
    float alpha = 1.0f;
    float beta = 0.0f;
    nc_cublas_check(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            W.rows,
            T,
            W.cols,
            &alpha,
            W.bf16,
            CUDA_R_16BF,
            W.cols,
            x,
            CUDA_R_16BF,
            W.cols,
            &beta,
            y,
            CUDA_R_16BF,
            W.rows,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "linear_proj_gemm");
}

void NemoChonkModel::linear_bf16_to_f32(int T, const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int N, int K) {
    if (T == 1) {
        launch_nemochonk_bf16_gemv_f32(x, W, y, N, K, stream);
        return;
    }
    float alpha = 1.0f;
    float beta = 0.0f;
    nc_cublas_check(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N,
            T,
            K,
            &alpha,
            W,
            CUDA_R_16BF,
            K,
            x,
            CUDA_R_16BF,
            K,
            &beta,
            y,
            CUDA_R_32F,
            N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "linear_bf16_to_f32_gemm");
}

void NemoChonkModel::lm_head_proj(int T, const __nv_bfloat16* x, float* y) {
    if (lm_head.is_mxfp8()) {
        launch_nemochonk_mxfp8_linear_f32(x, lm_head.fp8, lm_head.scale_f32, lm_head.scale_u8, y, T, lm_head.rows, lm_head.cols, stream);
        return;
    }
    linear_bf16_to_f32(T, x, lm_head.bf16, y, lm_head.rows, lm_head.cols);
}

void NemoChonkModel::run_forward_chunk(
    int T,
    int start_pos,
    const int32_t* d_pos_ptr,
    int slot_id,
    bool compute_logits,
    bool need_full_logits,
    bool save_verify_ckpts,
    bool all_t_logits) {
    auto& sl = slots[(size_t)slot_id];
    const int D = cfg.dim;
    const int R = cfg.num_residuals;
    const float eps = cfg.norm_eps;
    const int q_dim_loc = tp_plan.gdp_h_local * cfg.gdp.qk_head_dim;
    const int k_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const int v_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim;

    launch_nemochonk_embed_broadcast(d_tok_ids, d_tok_embeddings, d_streams, T, D, R, stream);

    for (size_t b = 0; b < blocks.size(); ++b) {
        auto& bw = blocks[b];
        launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, T, D, R, eps, stream);
        if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.sc_read_logit, bw.sc_norm, d_sc_norm, T, D, R, eps, stream);
        }

        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            int g = bw.spec.gdp_idx;
            linear_proj(T, d_norm, bw.wq, d_q);
            linear_proj(T, d_norm, bw.wk, d_k);
            linear_proj(T, d_norm, bw.wv, d_v);
            linear_proj(T, d_norm, bw.wo_gate, d_gate);
            linear_proj(T, d_norm, bw.w_decay, d_decay);
            linear_proj(T, d_norm, bw.w_beta, d_beta);

            bool has_ckpts = save_verify_ckpts && (mtp.loaded || spec_ngram);
            __nv_bfloat16* qc = has_ckpts ? sl.ckpt_q_conv[(size_t)g] : nullptr;
            __nv_bfloat16* kc = has_ckpts ? sl.ckpt_k_conv[(size_t)g] : nullptr;
            __nv_bfloat16* vc = has_ckpts ? sl.ckpt_v_conv[(size_t)g] : nullptr;
            float* sc = has_ckpts ? sl.ckpt_ssm[(size_t)g] : nullptr;

            launch_nemochonk_gdp_conv1d_silu(d_q, bw.q_conv1d, sl.gdp_q_conv[(size_t)g], d_q_conv, T, q_dim_loc, cfg.gdp.conv_kernel_size, stream, qc);
            launch_nemochonk_gdp_conv1d_silu(d_k, bw.k_conv1d, sl.gdp_k_conv[(size_t)g], d_k_conv, T, k_dim_loc, cfg.gdp.conv_kernel_size, stream, kc);
            launch_nemochonk_gdp_conv1d_silu(d_v, bw.v_conv1d, sl.gdp_v_conv[(size_t)g], d_v_conv, T, v_dim_loc, cfg.gdp.conv_kernel_size, stream, vc);

            launch_nemochonk_gdp_recurrence(
                d_q_conv, d_k_conv, d_v_conv, d_decay, d_beta,
                bw.A_log, bw.dt_bias, sl.gdp_ssm[(size_t)g], d_attn_out,
                T, tp_plan.gdp_h_local, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                cfg.gdp.num_householder, cfg.gdp.has_decay_lower_bound, cfg.gdp.decay_lower_bound, stream, sc);

            launch_nemochonk_gdp_gated_rmsnorm(
                d_attn_out, d_gate, bw.o_norm, d_attn_normed,
                T, tp_plan.gdp_h_local, cfg.gdp.v_head_dim, eps, stream);

            linear_proj(T, d_attn_normed, bw.wo, d_mixer_out);
            allreduce_bf16(d_mixer_out, (size_t)T * (size_t)D);
        } else {
            int d_idx = bw.spec.dsa_idx;
            if (bw.spec.dsa_sharing == NemoChonkDsaSharing::Full) {
                int ix = bw.spec.dsa_indexer_idx;
                launch_nemochonk_layernorm_bf16(d_norm, bw.idx_q_norm_w, bw.idx_q_norm_b, d_idx_qin, T, D, cfg.dsa.norm_eps, stream);
                linear_proj(T, d_idx_qin, bw.idx_wq_b, d_idx_q);
                linear_proj(T, d_norm, bw.idx_wk, d_idx_k);
                linear_proj(T, d_norm, bw.idx_weights_proj, d_idx_w);

                float w_scale = 1.0f / std::sqrt((float)cfg.dsa.head_dim * (float)cfg.dsa.n_heads);
                launch_nemochonk_indexer_q_quant_scale(
                    d_idx_q, d_idx_w, d_idx_q_fp8, d_idx_w_scaled,
                    T, cfg.dsa.n_heads, cfg.dsa.head_dim, w_scale, 1e-10f, stream);
                launch_nemochonk_indexer_k_norm_cache_write(
                    d_idx_k, bw.idx_k_norm_w, bw.idx_k_norm_b, sl.dsa_idx_k_cache[(size_t)ix],
                    T, start_pos, d_pos_ptr, cfg.dsa.head_dim, cfg.dsa.norm_eps, 1e-10f, stream);
                launch_nemochonk_indexer_score_topk(
                    d_idx_q_fp8, d_idx_w_scaled, sl.dsa_idx_k_cache[(size_t)ix],
                    d_idx_scores, d_topk_indices,
                    T, start_pos, d_pos_ptr, cfg.dsa.n_heads, cfg.dsa.head_dim, cfg.dsa.topk, max_seq_len, stream);
            }

            linear_proj(T, d_norm, bw.wq, d_q);
            linear_proj(T, d_norm, bw.wk, d_k);
            linear_proj(T, d_norm, bw.wv, d_v);

            launch_nemochonk_kv_fp8_cache_write(
                d_k, d_v, sl.dsa_kv_cache[(size_t)d_idx], T, start_pos, d_pos_ptr, cfg.head_dim, 0.0f, stream);

            float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
            launch_nemochonk_sparse_mqa_attn(
                d_q, sl.dsa_kv_cache[(size_t)d_idx], d_topk_indices, d_attn_out,
                T, tp_plan.dsa_h_local, cfg.head_dim, cfg.dsa.topk, attn_scale, stream);

            linear_proj(T, d_attn_out, bw.wo, d_mixer_out);
            allreduce_bf16(d_mixer_out, (size_t)T * (size_t)D);
        }

        launch_nemochonk_wide_residual_write(
            d_streams, d_mixer_out, nullptr, bw.attn_write_logit, bw.attn_ret_logit,
            T, D, R, cfg.max_forget, stream);

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, T, D, R, eps, stream);
            linear_proj(T, d_norm, bw.dense_w1, d_dense_inter);
            launch_nemochonk_clamped_relu2_bf16(d_dense_inter, T * tp_plan.dense_i_local, cfg.clamped_relu2_scale, stream);
            linear_proj(T, d_dense_inter, bw.dense_w2, d_ffn_out);
            allreduce_bf16(d_ffn_out, (size_t)T * (size_t)D);
            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, nullptr, bw.ffn_write_logit, bw.ffn_ret_logit,
                T, D, R, cfg.max_forget, stream);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, T, D, R, eps, stream);

            linear_proj(T, d_norm, bw.shared_w1, d_dense_inter);
            launch_nemochonk_clamped_relu2_bf16(d_dense_inter, T * tp_plan.shared_i_local, cfg.clamped_relu2_scale, stream);
            linear_proj(T, d_dense_inter, bw.shared_w2, d_shared_out);
            allreduce_bf16(d_shared_out, (size_t)T * (size_t)D);

            linear_bf16_to_f32(T, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
            launch_nemochonk_moe_router_topk(
                d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                T, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
            linear_proj(T, d_sc_norm, bw.down_proj, d_h_lat);
            if (cold_plan.n_cold > 0) {
                const int K_exp = cfg.moe.num_experts_per_tok;
                for (int t0 = 0; t0 < T; ++t0) {
                    resolve_cold_slots(bw, t0, 1);
                    launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                        d_h_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                        d_moe_slot_ids + (size_t)t0 * K_exp,
                        bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                        1, K_exp, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                        cfg.clamped_relu2_scale, stream);
                    launch_nemochonk_mxfp4_expert_w2_accum(
                        d_moe_inter,
                        d_moe_slot_ids + (size_t)t0 * K_exp,
                        d_moe_wts + (size_t)t0 * K_exp,
                        bw.exp_w2, bw.exp_w2_scale,
                        d_y_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                        1, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                        stream, d_y_lat_f32);
                }
            } else {
                launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                    d_h_lat, d_moe_slot_ids, bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    T, cfg.moe.num_experts_per_tok, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_accum(
                    d_moe_inter, d_moe_slot_ids, d_moe_wts, bw.exp_w2, bw.exp_w2_scale, d_y_lat,
                    T, cfg.moe.num_experts_per_tok, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                    stream, d_y_lat_f32);
            }
            allreduce_bf16(d_y_lat, (size_t)T * (size_t)cfg.moe.expert_latent_dim);
            launch_nemochonk_rmsnorm_bf16(
                d_y_lat, bw.routed_norm, d_y_lat_normed, T, cfg.moe.expert_latent_dim, eps, stream);
            linear_proj(T, d_y_lat_normed, bw.up_proj, d_ffn_out);

            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, d_shared_out, bw.ffn_write_logit, bw.ffn_ret_logit,
                T, D, R, cfg.max_forget, stream);
        }
    }

    if (all_t_logits && (mtp.loaded || spec_ngram)) {
        launch_nemochonk_wide_residual_read_rmsnorm(d_streams, d_final_read_logit, d_final_norm, d_verify_h, T, D, R, eps, stream);
        lm_head_proj(T, d_verify_h, d_logits_local);
        if (!need_full_logits) {
            if (tp_size > 1) {
                launch_nemochonk_argmax_f32_local_batch(d_logits_local, d_verify_local_pairs, T, tp_plan.vocab_local, tp_plan.vocab_start, stream);
                tp_comm.allgather_f32(d_verify_local_pairs, d_verify_all_pairs, (size_t)T * 2, stream);
                launch_nemochonk_argmax_pair_reduce_batch(d_verify_all_pairs, d_verify_argmax, T, tp_size, stream);
            } else {
                launch_nemochonk_argmax_f32_batch(d_logits_local, d_verify_argmax, T, cfg.vocab_size, stream);
            }
        }
        return;
    }

    if (mtp.loaded && !save_verify_ckpts && (T > 1 || d_pos_ptr == nullptr)) {
        launch_nemochonk_wide_residual_read_rmsnorm(d_streams, d_final_read_logit, d_final_norm, d_mtp_h, T, D, R, eps, stream);
        if (start_pos > 0) {
            run_mtp_step(1, start_pos - 1, d_tok_ids, sl.mtp_last_hidden, d_mtp_res, nullptr, slot_id);
        }
        if (T > 1) {
            run_mtp_step(T - 1, start_pos, d_tok_ids + 1, d_mtp_h, d_mtp_res, nullptr, slot_id);
        }
        nc_cuda_check(cudaMemcpyAsync(
            sl.mtp_last_hidden,
            d_mtp_h + (size_t)(T - 1) * (size_t)D,
            (size_t)D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream), "mtp_save_last_h");
        if (compute_logits) {
            lm_head_proj(1, sl.mtp_last_hidden, d_logits_local);
            if (tp_size > 1) {
                if (need_full_logits) {
                    tp_comm.allgather_f32(d_logits_local, d_logits, (size_t)tp_plan.vocab_local, stream);
                } else {
                    launch_nemochonk_argmax_f32_local(d_logits_local, d_local_argmax_pair, tp_plan.vocab_local, tp_plan.vocab_start, stream);
                    tp_comm.allgather_f32(d_local_argmax_pair, d_all_argmax_pairs, 2, stream);
                    launch_nemochonk_argmax_pair_reduce(d_all_argmax_pairs, d_argmax, tp_size, stream);
                }
            } else {
                launch_nemochonk_argmax_f32(d_logits_local, d_argmax, cfg.vocab_size, stream);
            }
        }
        return;
    }

    if (compute_logits) {
        const __nv_bfloat16* last_stream = d_streams + (int64_t)(T - 1) * R * D;
        launch_nemochonk_wide_residual_read_rmsnorm(last_stream, d_final_read_logit, d_final_norm, d_norm, 1, D, R, eps, stream);
        if (mtp.loaded) {
            nc_cuda_check(cudaMemcpyAsync(sl.mtp_last_hidden, d_norm, (size_t)D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "mtp_save_h1");
        }
        lm_head_proj(1, d_norm, d_logits_local);
        if (tp_size > 1) {
            if (need_full_logits) {
                tp_comm.allgather_f32(d_logits_local, d_logits, (size_t)tp_plan.vocab_local, stream);
            } else {
                launch_nemochonk_argmax_f32_local(d_logits_local, d_local_argmax_pair, tp_plan.vocab_local, tp_plan.vocab_start, stream);
                tp_comm.allgather_f32(d_local_argmax_pair, d_all_argmax_pairs, 2, stream);
                launch_nemochonk_argmax_pair_reduce(d_all_argmax_pairs, d_argmax, tp_size, stream);
            }
        } else {
            launch_nemochonk_argmax_f32(d_logits_local, d_argmax, cfg.vocab_size, stream);
        }
    }
}

void NemoChonkModel::run_mtp_step(
    int T,
    int mtp_pos,
    const int32_t* d_toks,
    const __nv_bfloat16* d_prev_h,
    __nv_bfloat16* d_out_h,
    int32_t* d_out_tok,
    int slot_id,
    const int32_t* d_mtp_pos_ptr) {
    if (!mtp.loaded || T <= 0) return;
    auto& sl = slots[(size_t)slot_id];
    auto& ml = mtp.layer;
    const int D = cfg.dim;
    const float eps = cfg.norm_eps;

    launch_nemochonk_embed_rows(d_toks, d_tok_embeddings, d_mtp_e, T, D, stream);
    launch_nemochonk_rmsnorm_bf16(d_mtp_e, mtp.norm_e, d_sc_norm, T, D, eps, stream);
    launch_nemochonk_rmsnorm_bf16(d_prev_h, mtp.norm_h, d_norm, T, D, eps, stream);
    launch_nemochonk_concat_2d_bf16(d_sc_norm, d_norm, d_mtp_eh, T, D, stream);
    linear_proj(T, d_mtp_eh, mtp.mtp_linear, d_mtp_res);

    launch_nemochonk_rmsnorm_bf16(d_mtp_res, ml.attn_norm, d_norm, T, D, eps, stream);
    launch_nemochonk_rmsnorm_bf16(d_mtp_res, ml.sc_norm, d_sc_norm, T, D, eps, stream);

    launch_nemochonk_layernorm_bf16(d_norm, ml.idx_q_norm_w, ml.idx_q_norm_b, d_idx_qin, T, D, cfg.mtp.dsa_norm_eps, stream);
    linear_proj(T, d_idx_qin, ml.idx_wq_b, d_idx_q);
    linear_proj(T, d_norm, ml.idx_wk, d_idx_k);
    linear_proj(T, d_norm, ml.idx_weights_proj, d_idx_w);

    float w_scale = 1.0f / std::sqrt((float)cfg.mtp.dsa_head_dim * (float)cfg.mtp.dsa_n_heads);
    launch_nemochonk_indexer_q_quant_scale(
        d_idx_q, d_idx_w, d_idx_q_fp8, d_idx_w_scaled,
        T, cfg.mtp.dsa_n_heads, cfg.mtp.dsa_head_dim, w_scale, 1e-10f, stream);
    launch_nemochonk_indexer_k_norm_cache_write(
        d_idx_k, ml.idx_k_norm_w, ml.idx_k_norm_b, sl.mtp_idx_k_cache,
        T, mtp_pos, d_mtp_pos_ptr, cfg.mtp.dsa_head_dim, cfg.mtp.dsa_norm_eps, 1e-10f, stream);
    launch_nemochonk_indexer_score_topk(
        d_idx_q_fp8, d_idx_w_scaled, sl.mtp_idx_k_cache,
        d_idx_scores, d_topk_indices,
        T, mtp_pos, d_mtp_pos_ptr, cfg.mtp.dsa_n_heads, cfg.mtp.dsa_head_dim, cfg.mtp.dsa_topk, max_seq_len, stream);

    linear_proj(T, d_norm, ml.wq, d_q);
    linear_proj(T, d_norm, ml.wk, d_k);
    linear_proj(T, d_norm, ml.wv, d_v);

    launch_nemochonk_kv_fp8_cache_write(
        d_k, d_v, sl.mtp_kv_cache, T, mtp_pos, d_mtp_pos_ptr, cfg.head_dim, 0.0f, stream);

    float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
    launch_nemochonk_sparse_mqa_attn(
        d_q, sl.mtp_kv_cache, d_topk_indices, d_attn_out,
        T, tp_plan.dsa_h_local, cfg.head_dim, cfg.mtp.dsa_topk, attn_scale, stream);

    linear_proj(T, d_attn_out, ml.wo, d_mixer_out);
    allreduce_bf16(d_mixer_out, (size_t)T * (size_t)D);
    launch_nemochonk_residual_add_bf16(d_mtp_res, d_mixer_out, nullptr, T * D, stream);

    launch_nemochonk_rmsnorm_bf16(d_mtp_res, ml.ffn_norm, d_norm, T, D, eps, stream);
    linear_proj(T, d_norm, ml.shared_w1, d_dense_inter);
    launch_nemochonk_clamped_relu2_bf16(d_dense_inter, T * tp_plan.shared_i_local, cfg.clamped_relu2_scale, stream);
    linear_proj(T, d_dense_inter, ml.shared_w2, d_shared_out);
    allreduce_bf16(d_shared_out, (size_t)T * (size_t)D);

    linear_bf16_to_f32(T, d_sc_norm, ml.gate_w, d_router_logits, cfg.moe.num_experts, D);
    launch_nemochonk_moe_router_topk(
        d_router_logits, ml.router_biases, d_moe_ids, d_moe_wts,
        T, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
        cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
        d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
    linear_proj(T, d_sc_norm, ml.down_proj, d_h_lat);
    if (cold_plan.n_cold > 0) {
        const int K_exp = cfg.moe.num_experts_per_tok;
        for (int t0 = 0; t0 < T; ++t0) {
            resolve_cold_slots(ml, t0, 1);
            launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                d_h_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                d_moe_slot_ids + (size_t)t0 * K_exp,
                ml.exp_w1, ml.exp_w1_scale, d_moe_inter,
                1, K_exp, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                cfg.clamped_relu2_scale, stream);
            launch_nemochonk_mxfp4_expert_w2_accum(
                d_moe_inter,
                d_moe_slot_ids + (size_t)t0 * K_exp,
                d_moe_wts + (size_t)t0 * K_exp,
                ml.exp_w2, ml.exp_w2_scale,
                d_y_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                1, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                stream, d_y_lat_f32);
        }
    } else {
        launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
            d_h_lat, d_moe_slot_ids, ml.exp_w1, ml.exp_w1_scale, d_moe_inter,
            T, cfg.moe.num_experts_per_tok, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
            cfg.clamped_relu2_scale, stream);
        launch_nemochonk_mxfp4_expert_w2_accum(
            d_moe_inter, d_moe_slot_ids, d_moe_wts, ml.exp_w2, ml.exp_w2_scale, d_y_lat,
            T, cfg.moe.num_experts_per_tok, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
            stream, d_y_lat_f32);
    }
    allreduce_bf16(d_y_lat, (size_t)T * (size_t)cfg.moe.expert_latent_dim);
    launch_nemochonk_rmsnorm_bf16(
        d_y_lat, ml.routed_norm, d_y_lat_normed, T, cfg.moe.expert_latent_dim, eps, stream);
    linear_proj(T, d_y_lat_normed, ml.up_proj, d_ffn_out);

    launch_nemochonk_residual_add_bf16(d_mtp_res, d_ffn_out, d_shared_out, T * D, stream);
    if (d_out_h && d_out_h != d_mtp_res) {
        launch_nemochonk_rmsnorm_bf16(d_mtp_res, mtp.norm_out, d_out_h, T, D, eps, stream);
    }
    if (d_out_tok && d_out_h) {
        lm_head_proj(1, d_out_h, d_logits_local);
        if (tp_size > 1) {
            launch_nemochonk_argmax_f32_local(d_logits_local, d_local_argmax_pair, tp_plan.vocab_local, tp_plan.vocab_start, stream);
            tp_comm.allgather_f32(d_local_argmax_pair, d_all_argmax_pairs, 2, stream);
            launch_nemochonk_argmax_pair_reduce(d_all_argmax_pairs, d_out_tok, tp_size, stream);
        } else {
            launch_nemochonk_argmax_f32(d_logits_local, d_out_tok, cfg.vocab_size, stream);
        }
    }
}

void NemoChonkModel::execute_draft_local(
    const int32_t* h_prefix,
    int n_prefix,
    int anchor_pos,
    int num_mtp,
    int32_t* h_out_drafts,
    int slot_id) {
    if (!mtp.loaded || n_prefix <= 0 || num_mtp <= 0) return;
    int total_steps = std::min((n_prefix - 1) + num_mtp, kMaxVerifyT - 1);
    auto& sl = slots[(size_t)slot_id];
    if (use_cuda_graph && cold_plan.n_cold == 0 && n_prefix == 1 && total_steps >= 1 && total_steps < kMaxVerifyT) {
        int32_t h_pos[kMaxVerifyT];
        for (int i = 0; i < total_steps; ++i) h_pos[i] = std::max(0, anchor_pos - 1 + i);
        nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_prefix, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtp_g_tok");
        nc_cuda_check(cudaMemcpyAsync(d_mtp_pos, h_pos, (size_t)total_steps * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtp_g_pos");
        if (!sl.mtp_draft_graph_captured[total_steps]) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "mtp_g_begin");
            for (int i = 0; i < total_steps; ++i) {
                const int32_t* in_tok = (i == 0) ? d_tok_ids : (d_mtp_tok + (i - 1));
                const __nv_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
                run_mtp_step(1, 0, in_tok, prev_h, d_mtp_h, d_mtp_tok + i, slot_id, d_mtp_pos + i);
            }
            nc_cuda_check(cudaStreamEndCapture(stream, &sl.mtp_draft_graphs[total_steps]), "mtp_g_end");
            nc_cuda_check(cudaGraphInstantiate(&sl.mtp_draft_graph_execs[total_steps], sl.mtp_draft_graphs[total_steps], nullptr, nullptr, 0), "mtp_g_inst");
            sl.mtp_draft_graph_captured[total_steps] = true;
        }
        nc_cuda_check(cudaGraphLaunch(sl.mtp_draft_graph_execs[total_steps], stream), "mtp_g_launch");
        if (h_out_drafts) {
            nc_cuda_check(cudaMemcpyAsync(h_out_drafts, d_mtp_tok, (size_t)total_steps * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "mtp_g_out");
            nc_cuda_check(cudaStreamSynchronize(stream), "mtp_g_sync");
        }
        return;
    }
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_prefix, (size_t)n_prefix * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtp_copy_prefix");
    for (int i = 0; i < n_prefix - 1; ++i) {
        const __nv_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
        int mtp_pos = std::max(0, anchor_pos - 1 + i);
        run_mtp_step(1, mtp_pos, d_tok_ids + i, prev_h, d_mtp_h, nullptr, slot_id);
    }
    int produced = 0;
    for (int i = n_prefix - 1; i < total_steps; ++i) {
        const int32_t* in_tok = (i == n_prefix - 1) ? (d_tok_ids + i) : (d_mtp_tok + (produced - 1));
        const __nv_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
        int mtp_pos = std::max(0, anchor_pos - 1 + i);
        run_mtp_step(1, mtp_pos, in_tok, prev_h, d_mtp_h, d_mtp_tok + produced, slot_id);
        ++produced;
    }
    if (h_out_drafts && produced > 0) {
        nc_cuda_check(cudaMemcpyAsync(h_out_drafts, d_mtp_tok, (size_t)produced * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "mtp_copy_drafts");
        nc_cuda_check(cudaStreamSynchronize(stream), "mtp_draft_sync");
    }
}

void NemoChonkModel::execute_verify_local(
    const int32_t* h_tokens,
    int T,
    int start_pos,
    int32_t* h_out_tokens,
    int slot_id) {
    int Tv = std::min(T, kMaxVerifyT);
    auto& sl = slots[(size_t)slot_id];
    sl.verify_pending = true;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, Tv);
    }
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)Tv * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtp_verify_toks");
    if (use_cuda_graph && cold_plan.n_cold == 0 && Tv >= 2 && Tv <= kMaxVerifyT) {
        int32_t pos_val = start_pos;
        nc_cuda_check(cudaMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ver_g_pos");
        if (!sl.verify_graph_captured[Tv]) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "ver_g_begin");
            run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, false, true, true);
            nc_cuda_check(cudaStreamEndCapture(stream, &sl.verify_graphs[Tv]), "ver_g_end");
            nc_cuda_check(cudaGraphInstantiate(&sl.verify_graph_execs[Tv], sl.verify_graphs[Tv], nullptr, nullptr, 0), "ver_g_inst");
            sl.verify_graph_captured[Tv] = true;
        }
        nc_cuda_check(cudaGraphLaunch(sl.verify_graph_execs[Tv], stream), "ver_g_launch");
    } else {
        run_forward_chunk(Tv, start_pos, nullptr, slot_id, true, false, true, true);
    }
    if (h_out_tokens) {
        nc_cuda_check(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, (size_t)Tv * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "mtp_verify_out");
        nc_cuda_check(cudaStreamSynchronize(stream), "mtp_verify_sync");
    }
}

void NemoChonkModel::execute_verify_logits_local(
    const int32_t* h_tokens,
    int T,
    int start_pos,
    std::vector<float>* h_logits_flat,
    int slot_id) {
    int Tv = std::min(T, kMaxVerifyT);
    slots[(size_t)slot_id].verify_pending = true;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, Tv);
    }
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)Tv * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtp_vlogits_toks");
    run_forward_chunk(Tv, start_pos, nullptr, slot_id, true, true, true, true);
    if (h_logits_flat) {
        h_logits_flat->resize((size_t)Tv * (size_t)cfg.vocab_size);
    }
    if (tp_size > 1) {
        for (int t = 0; t < Tv; ++t) {
            tp_comm.allgather_f32(
                d_logits_local + (size_t)t * (size_t)tp_plan.vocab_local,
                d_logits,
                (size_t)tp_plan.vocab_local,
                stream);
            if (h_logits_flat) {
                nc_cuda_check(cudaMemcpyAsync(
                    h_logits_flat->data() + (size_t)t * (size_t)cfg.vocab_size,
                    d_logits,
                    (size_t)cfg.vocab_size * sizeof(float),
                    cudaMemcpyDeviceToHost, stream), "mtp_vlogits_copy_tp");
            }
        }
    } else if (h_logits_flat) {
        nc_cuda_check(cudaMemcpyAsync(
            h_logits_flat->data(),
            d_logits_local,
            (size_t)Tv * (size_t)cfg.vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, stream), "mtp_vlogits_copy");
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "mtp_vlogits_sync");
}

SpecVerifyResult NemoChonkModel::forward_verify_sampled(
    const int32_t* h_tokens,
    int T,
    int start_pos,
    float temperature,
    float top_p,
    std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker,
    int slot_id) {
    int Tv = std::min(T, kMaxVerifyT);
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::SampledExtract;
        cmd.T = Tv;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = Tv;
        bcast_tp_cmd(cmd, h_tokens, Tv);
    }
    std::vector<float> flat_logits;
    execute_verify_logits_local(h_tokens, Tv, start_pos, &flat_logits, slot_id);
    return speculative_verify_sequence(
        flat_logits.data(),
        Tv - 1,
        cfg.vocab_size,
        h_tokens + 1,
        temperature,
        top_p,
        rng,
        0.0f,
        q_dists,
        think_tracker,
        top_k,
        min_p,
        dry_tracker);
}

void NemoChonkModel::execute_rollback_local(int accepted_len, int slot_id) {
    if ((!mtp.loaded && !spec_ngram) || accepted_len <= 0 || accepted_len > kMaxVerifyT) return;
    auto& sl = slots[(size_t)slot_id];
    const int ckpt_idx = accepted_len - 1;
    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const size_t q_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.qk_head_dim) * conv_state_len * sizeof(__nv_bfloat16);
    const size_t k_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim) * conv_state_len * sizeof(__nv_bfloat16);
    const size_t v_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim) * conv_state_len * sizeof(__nv_bfloat16);
    const size_t ssm_bytes = (size_t)tp_plan.gdp_h_local * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        nc_cuda_check(cudaMemcpyAsync(
            sl.gdp_q_conv[(size_t)g],
            reinterpret_cast<const uint8_t*>(sl.ckpt_q_conv[(size_t)g]) + (size_t)ckpt_idx * q_bytes,
            q_bytes, cudaMemcpyDeviceToDevice, stream), "rb_q_conv");
        nc_cuda_check(cudaMemcpyAsync(
            sl.gdp_k_conv[(size_t)g],
            reinterpret_cast<const uint8_t*>(sl.ckpt_k_conv[(size_t)g]) + (size_t)ckpt_idx * k_bytes,
            k_bytes, cudaMemcpyDeviceToDevice, stream), "rb_k_conv");
        nc_cuda_check(cudaMemcpyAsync(
            sl.gdp_v_conv[(size_t)g],
            reinterpret_cast<const uint8_t*>(sl.ckpt_v_conv[(size_t)g]) + (size_t)ckpt_idx * v_bytes,
            v_bytes, cudaMemcpyDeviceToDevice, stream), "rb_v_conv");
        nc_cuda_check(cudaMemcpyAsync(
            sl.gdp_ssm[(size_t)g],
            reinterpret_cast<const uint8_t*>(sl.ckpt_ssm[(size_t)g]) + (size_t)ckpt_idx * ssm_bytes,
            ssm_bytes, cudaMemcpyDeviceToDevice, stream), "rb_ssm");
    }
}

int NemoChonkModel::try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    if ((!mtp.loaded && !spec_ngram) || num_draft <= 0) return 0;
    int k = std::min(num_draft, kMaxVerifyT - 1);
    auto& sl = slots[(size_t)slot_id];
    bool use_mtp = mtp.loaded && sl.mtp_context_valid;
    int ngram_hits = 0;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_hits = ngram_drafters[(size_t)slot_id].try_draft(anchor_tok, anchor_pos, k, h_out_drafts, true);
    }
    NemoChonkHybridDraftPlan plan = nemochonk_hybrid_draft_plan(k, ngram_hits, use_mtp);
    if (plan.total_drafts == 0) {
        sl.last_draft_skipped_mtp = true;
        return 0;
    }
    if (plan.run_mtp == 0) {
        sl.last_draft_skipped_mtp = true;
        return plan.total_drafts;
    }
    sl.last_draft_skipped_mtp = false;
    int32_t prefix[kMaxVerifyT];
    prefix[0] = anchor_tok;
    for (int i = 0; i < plan.use_ngram; ++i) prefix[i + 1] = h_out_drafts[i];
    int n_prefix = 1 + plan.use_ngram;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkDraft;
        cmd.T = plan.run_mtp;
        cmd.start_pos = anchor_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = n_prefix;
        bcast_tp_cmd(cmd, prefix, n_prefix);
    }
    execute_draft_local(prefix, n_prefix, anchor_pos, plan.run_mtp, h_out_drafts + plan.use_ngram, slot_id);
    return plan.total_drafts;
}

void NemoChonkModel::forward_verify_greedy_slot(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    int Tv = std::min(T, kMaxVerifyT);
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardVerify;
        cmd.T = Tv;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = Tv;
        bcast_tp_cmd(cmd, h_tokens, Tv);
    }
    execute_verify_local(h_tokens, Tv, start_pos, h_out_tokens, slot_id);
}

void NemoChonkModel::rollback_conv_states(int accepted_len, int slot_id) {
    if (!mtp.loaded && !spec_ngram) return;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::CompactTreeKv;
        cmd.T = accepted_len;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd);
    }
    execute_rollback_local(accepted_len, slot_id);
}

void NemoChonkModel::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    (void)aux_tok_offset;
    if ((!mtp.loaded && !spec_ngram) || count < 1 || count > kMaxVerifyT) return;
    auto& sl = slots[(size_t)slot_id];
    if (!sl.verify_pending) return;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].on_commit(start_pos, count);
    }
    if (!mtp.loaded || !sl.mtp_context_valid) {
        sl.verify_pending = false;
        sl.last_draft_skipped_mtp = false;
        return;
    }
    int32_t skip_flag = sl.last_draft_skipped_mtp ? 1 : 0;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkCommit;
        cmd.T = count;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = 1;
        bcast_tp_cmd(cmd, &skip_flag, 1);
    }
    sl.verify_pending = false;
    sl.last_draft_skipped_mtp = false;
    const int D = cfg.dim;
    int acc = count - 1;
    if (skip_flag && start_pos > 0) {
        run_mtp_step(1, start_pos - 1, d_tok_ids, sl.mtp_last_hidden, d_mtp_h, nullptr, slot_id);
    }
    if (acc > 0) {
        run_mtp_step(acc, start_pos, d_tok_ids + 1, d_verify_h, d_mtp_h, nullptr, slot_id);
    }
    nc_cuda_check(cudaMemcpyAsync(
        sl.mtp_last_hidden,
        d_verify_h + (size_t)acc * (size_t)D,
        (size_t)D * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream), "mtp_commit_h");
}

int NemoChonkModel::forward_spec_step_greedy(int32_t anchor_tok, int anchor_pos, int k_draft, int32_t* h_out_tokens, int slot_id) {
    if ((!mtp.loaded && !spec_ngram) || k_draft <= 0) {
        h_out_tokens[0] = forward_and_greedy(&anchor_tok, 1, anchor_pos, slot_id);
        return 1;
    }
    int k = std::min(k_draft, kMaxVerifyT - 1);
    int32_t drafts[kMaxVerifyT];
    int n_draft = try_draft_tokens(anchor_tok, anchor_pos, k, drafts, slot_id);
    if (n_draft <= 0) {
        h_out_tokens[0] = forward_and_greedy(&anchor_tok, 1, anchor_pos, slot_id);
        return 1;
    }

    int32_t verify_in[kMaxVerifyT];
    int32_t verify_out[kMaxVerifyT];
    verify_in[0] = anchor_tok;
    for (int i = 0; i < n_draft; ++i) verify_in[i + 1] = drafts[i];
    forward_verify_greedy_slot(verify_in, n_draft + 1, anchor_pos, verify_out, slot_id);

    int accepted = nemochonk_verify_accept_count(drafts, verify_out, n_draft);
    for (int i = 0; i < accepted; ++i) h_out_tokens[i] = drafts[i];
    h_out_tokens[accepted] = verify_out[accepted];

    int emitted = accepted + 1;
    if (emitted < n_draft + 1) {
        rollback_conv_states(emitted, slot_id);
    }
    commit_dspark_context(emitted, anchor_pos, slot_id, 0);
    return emitted;
}

int32_t NemoChonkModel::execute_forward_greedy_local(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    auto& sl = slots[(size_t)slot_id];
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, T);
    }

    if (T == 1 && use_cuda_graph && !mtp.loaded) {
        nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_tok_1");
        int32_t pos_val = start_pos;
        nc_cuda_check(cudaMemcpyAsync(d_decode_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_pos_1");
        if (!sl.decode_graph_captured) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin_capture");
            run_forward_chunk(1, 0, d_decode_pos, slot_id, true, false);
            nc_cuda_check(cudaStreamEndCapture(stream, &sl.decode_graph), "end_capture");
            nc_cuda_check(cudaGraphInstantiate(&sl.decode_graph_exec, sl.decode_graph, nullptr, nullptr, 0), "graph_inst");
            sl.decode_graph_captured = true;
        }
        nc_cuda_check(cudaGraphLaunch(sl.decode_graph_exec, stream), "graph_launch");
        int32_t out_tok = 0;
        nc_cuda_check(cudaMemcpyAsync(&out_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "copy_argmax");
        nc_cuda_check(cudaStreamSynchronize(stream), "decode_sync");
        return out_tok;
    }

    int offset = 0;
    while (offset < T) {
        int chunk = std::min(max_chunk, T - offset);
        bool is_last = (offset + chunk == T);
        nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens + offset, (size_t)chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_toks");
        run_forward_chunk(chunk, start_pos + offset, nullptr, slot_id, is_last, false);
        offset += chunk;
    }
    int32_t out_tok = 0;
    nc_cuda_check(cudaMemcpyAsync(&out_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "copy_argmax");
    nc_cuda_check(cudaStreamSynchronize(stream), "prefill_sync");
    return out_tok;
}

int32_t NemoChonkModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardGreedy;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = T;
        bcast_tp_cmd(cmd, h_tokens, T);
    }
    return execute_forward_greedy_local(h_tokens, T, start_pos, slot_id);
}

void NemoChonkModel::execute_forward_logits_local(const int32_t* h_tokens, int T, int start_pos, std::vector<float>* h_logits, int slot_id) {
    if (T <= 0) return;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, T);
    }
    int offset = 0;
    while (offset < T) {
        int chunk = std::min(max_chunk, T - offset);
        bool is_last = (offset + chunk == T);
        nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens + offset, (size_t)chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_toks");
        run_forward_chunk(chunk, start_pos + offset, nullptr, slot_id, is_last, true);
        offset += chunk;
    }
    if (h_logits) {
        h_logits->resize((size_t)cfg.vocab_size);
        nc_cuda_check(cudaMemcpyAsync(h_logits->data(), d_logits, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy_logits");
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "logits_sync");
}

void NemoChonkModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardLogits;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = T;
        bcast_tp_cmd(cmd, h_tokens, T);
    }
    execute_forward_logits_local(h_tokens, T, start_pos, &h_logits, slot_id);
}

void NemoChonkModel::run_batch_decode_step(int B, bool need_full_logits) {
    const int D = cfg.dim;
    const int R = cfg.num_residuals;
    const float eps = cfg.norm_eps;
    const int q_dim_loc = tp_plan.gdp_h_local * cfg.gdp.qk_head_dim;
    const int k_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const int v_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim;

    launch_nemochonk_embed_broadcast(d_tok_ids, d_tok_embeddings, d_streams, B, D, R, stream);

    for (size_t b = 0; b < blocks.size(); ++b) {
        auto& bw = blocks[b];
        launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, B, D, R, eps, stream);
        if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.sc_read_logit, bw.sc_norm, d_sc_norm, B, D, R, eps, stream);
        }

        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            int g = bw.spec.gdp_idx;
            linear_proj(B, d_norm, bw.wq, d_q);
            linear_proj(B, d_norm, bw.wk, d_k);
            linear_proj(B, d_norm, bw.wv, d_v);
            linear_proj(B, d_norm, bw.wo_gate, d_gate);
            linear_proj(B, d_norm, bw.w_decay, d_decay);
            linear_proj(B, d_norm, bw.w_beta, d_beta);

            launch_nemochonk_gdp_conv1d_silu_batch(d_q, bw.q_conv1d, d_gdp_q_conv_ptrs[(size_t)g], d_batch_slots, d_q_conv, B, q_dim_loc, cfg.gdp.conv_kernel_size, stream);
            launch_nemochonk_gdp_conv1d_silu_batch(d_k, bw.k_conv1d, d_gdp_k_conv_ptrs[(size_t)g], d_batch_slots, d_k_conv, B, k_dim_loc, cfg.gdp.conv_kernel_size, stream);
            launch_nemochonk_gdp_conv1d_silu_batch(d_v, bw.v_conv1d, d_gdp_v_conv_ptrs[(size_t)g], d_batch_slots, d_v_conv, B, v_dim_loc, cfg.gdp.conv_kernel_size, stream);

            launch_nemochonk_gdp_recurrence_batch(
                d_q_conv, d_k_conv, d_v_conv, d_decay, d_beta,
                bw.A_log, bw.dt_bias, d_gdp_ssm_ptrs[(size_t)g], d_batch_slots, d_attn_out,
                B, tp_plan.gdp_h_local, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                cfg.gdp.num_householder, cfg.gdp.has_decay_lower_bound, cfg.gdp.decay_lower_bound, stream);

            launch_nemochonk_gdp_gated_rmsnorm(
                d_attn_out, d_gate, bw.o_norm, d_attn_normed,
                B, tp_plan.gdp_h_local, cfg.gdp.v_head_dim, eps, stream);

            linear_proj(B, d_attn_normed, bw.wo, d_mixer_out);
            allreduce_bf16(d_mixer_out, (size_t)B * (size_t)D);
        } else {
            int d_idx = bw.spec.dsa_idx;
            if (bw.spec.dsa_sharing == NemoChonkDsaSharing::Full) {
                int ix = bw.spec.dsa_indexer_idx;
                launch_nemochonk_layernorm_bf16(d_norm, bw.idx_q_norm_w, bw.idx_q_norm_b, d_idx_qin, B, D, cfg.dsa.norm_eps, stream);
                linear_proj(B, d_idx_qin, bw.idx_wq_b, d_idx_q);
                linear_proj(B, d_norm, bw.idx_wk, d_idx_k);
                linear_proj(B, d_norm, bw.idx_weights_proj, d_idx_w);

                float w_scale = 1.0f / std::sqrt((float)cfg.dsa.head_dim * (float)cfg.dsa.n_heads);
                launch_nemochonk_indexer_q_quant_scale(
                    d_idx_q, d_idx_w, d_idx_q_fp8, d_idx_w_scaled,
                    B, cfg.dsa.n_heads, cfg.dsa.head_dim, w_scale, 1e-10f, stream);
                launch_nemochonk_indexer_k_norm_cache_write(
                    d_idx_k, bw.idx_k_norm_w, bw.idx_k_norm_b, nullptr,
                    B, 0, d_batch_pos, cfg.dsa.head_dim, cfg.dsa.norm_eps, 1e-10f, stream,
                    d_dsa_idx_k_ptrs[(size_t)ix], d_batch_slots);
                launch_nemochonk_indexer_score_topk(
                    d_idx_q_fp8, d_idx_w_scaled, nullptr,
                    d_idx_scores, d_topk_indices,
                    B, 0, d_batch_pos, cfg.dsa.n_heads, cfg.dsa.head_dim, cfg.dsa.topk, max_seq_len, stream,
                    d_dsa_idx_k_ptrs[(size_t)ix], d_batch_slots);
            }

            linear_proj(B, d_norm, bw.wq, d_q);
            linear_proj(B, d_norm, bw.wk, d_k);
            linear_proj(B, d_norm, bw.wv, d_v);

            launch_nemochonk_kv_fp8_cache_write(
                d_k, d_v, nullptr, B, 0, d_batch_pos, cfg.head_dim, 0.0f, stream,
                d_dsa_kv_ptrs[(size_t)d_idx], d_batch_slots);

            float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
            launch_nemochonk_sparse_mqa_attn(
                d_q, nullptr, d_topk_indices, d_attn_out,
                B, tp_plan.dsa_h_local, cfg.head_dim, cfg.dsa.topk, attn_scale, stream,
                d_dsa_kv_ptrs[(size_t)d_idx], d_batch_slots);

            linear_proj(B, d_attn_out, bw.wo, d_mixer_out);
            allreduce_bf16(d_mixer_out, (size_t)B * (size_t)D);
        }

        launch_nemochonk_wide_residual_write(
            d_streams, d_mixer_out, nullptr, bw.attn_write_logit, bw.attn_ret_logit,
            B, D, R, cfg.max_forget, stream);

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, B, D, R, eps, stream);
            linear_proj(B, d_norm, bw.dense_w1, d_dense_inter);
            launch_nemochonk_clamped_relu2_bf16(d_dense_inter, B * tp_plan.dense_i_local, cfg.clamped_relu2_scale, stream);
            linear_proj(B, d_dense_inter, bw.dense_w2, d_ffn_out);
            allreduce_bf16(d_ffn_out, (size_t)B * (size_t)D);
            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, nullptr, bw.ffn_write_logit, bw.ffn_ret_logit,
                B, D, R, cfg.max_forget, stream);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, B, D, R, eps, stream);

            linear_proj(B, d_norm, bw.shared_w1, d_dense_inter);
            launch_nemochonk_clamped_relu2_bf16(d_dense_inter, B * tp_plan.shared_i_local, cfg.clamped_relu2_scale, stream);
            linear_proj(B, d_dense_inter, bw.shared_w2, d_shared_out);
            allreduce_bf16(d_shared_out, (size_t)B * (size_t)D);

            linear_bf16_to_f32(B, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
            launch_nemochonk_moe_router_topk(
                d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                B, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
            linear_proj(B, d_sc_norm, bw.down_proj, d_h_lat);
            if (cold_plan.n_cold > 0) {
                const int K_exp = cfg.moe.num_experts_per_tok;
                for (int t0 = 0; t0 < B; ++t0) {
                    resolve_cold_slots(bw, t0, 1);
                    launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                        d_h_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                        d_moe_slot_ids + (size_t)t0 * K_exp,
                        bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                        1, K_exp, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                        cfg.clamped_relu2_scale, stream);
                    launch_nemochonk_mxfp4_expert_w2_accum(
                        d_moe_inter,
                        d_moe_slot_ids + (size_t)t0 * K_exp,
                        d_moe_wts + (size_t)t0 * K_exp,
                        bw.exp_w2, bw.exp_w2_scale,
                        d_y_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                        1, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                        stream, d_y_lat_f32);
                }
            } else {
                launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                    d_h_lat, d_moe_slot_ids, bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    B, cfg.moe.num_experts_per_tok, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_accum(
                    d_moe_inter, d_moe_slot_ids, d_moe_wts, bw.exp_w2, bw.exp_w2_scale, d_y_lat,
                    B, cfg.moe.num_experts_per_tok, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                    stream, d_y_lat_f32);
            }
            allreduce_bf16(d_y_lat, (size_t)B * (size_t)cfg.moe.expert_latent_dim);
            launch_nemochonk_rmsnorm_bf16(
                d_y_lat, bw.routed_norm, d_y_lat_normed, B, cfg.moe.expert_latent_dim, eps, stream);
            linear_proj(B, d_y_lat_normed, bw.up_proj, d_ffn_out);

            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, d_shared_out, bw.ffn_write_logit, bw.ffn_ret_logit,
                B, D, R, cfg.max_forget, stream);
        }
    }

    launch_nemochonk_wide_residual_read_rmsnorm(d_streams, d_final_read_logit, d_final_norm, d_norm, B, D, R, eps, stream);
    lm_head_proj(B, d_norm, d_logits_local);
    if (!need_full_logits) {
        if (tp_size > 1) {
            launch_nemochonk_argmax_f32_local_batch(d_logits_local, d_batch_local_pairs, B, tp_plan.vocab_local, tp_plan.vocab_start, stream);
            tp_comm.allgather_f32(d_batch_local_pairs, d_batch_all_pairs, (size_t)B * 2, stream);
            launch_nemochonk_argmax_pair_reduce_batch(d_batch_all_pairs, d_batch_argmax, B, tp_size, stream);
        } else {
            launch_nemochonk_argmax_f32_batch(d_logits_local, d_batch_argmax, B, cfg.vocab_size, stream);
        }
    }
}

void NemoChonkModel::execute_batch_decode_greedy_local(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    int B,
    int32_t* h_out_tokens) {
    if (B <= 0) return;
    for (int b = 0; b < B; ++b) {
        int sid = h_slots[b];
        if (sid >= 0 && sid < (int)slots.size()) {
            slots[(size_t)sid].mtp_context_valid = false;
        }
        if (spec_ngram && sid >= 0 && sid < (int)ngram_drafters.size()) {
            ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + b, 1);
        }
    }
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "bdec_tok");
    nc_cuda_check(cudaMemcpyAsync(d_batch_slots, h_slots, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "bdec_slots");
    nc_cuda_check(cudaMemcpyAsync(d_batch_pos, h_positions, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "bdec_pos");

    if (nemochonk_batch_graph_eligible(B, max_slots, use_cuda_graph, cold_plan.n_cold > 0, false)) {
        if (!batch_graph_captured[(size_t)B]) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "bgraph_begin");
            run_batch_decode_step(B, false);
            nc_cuda_check(cudaStreamEndCapture(stream, &batch_graphs[(size_t)B]), "bgraph_end");
            nc_cuda_check(cudaGraphInstantiate(&batch_graph_execs[(size_t)B], batch_graphs[(size_t)B], nullptr, nullptr, 0), "bgraph_inst");
            batch_graph_captured[(size_t)B] = true;
        }
        nc_cuda_check(cudaGraphLaunch(batch_graph_execs[(size_t)B], stream), "bgraph_launch");
    } else {
        run_batch_decode_step(B, false);
    }

    if (h_out_tokens) {
        nc_cuda_check(cudaMemcpyAsync(h_out_tokens, d_batch_argmax, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "bdec_out");
        nc_cuda_check(cudaStreamSynchronize(stream), "bdec_sync");
    }
}

void NemoChonkModel::execute_batch_decode_logits_local(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    int B,
    std::vector<float>* h_logits_flat) {
    if (B <= 0) return;
    for (int b = 0; b < B; ++b) {
        int sid = h_slots[b];
        if (sid >= 0 && sid < (int)slots.size()) {
            slots[(size_t)sid].mtp_context_valid = false;
        }
        if (spec_ngram && sid >= 0 && sid < (int)ngram_drafters.size()) {
            ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + b, 1);
        }
    }
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "blog_tok");
    nc_cuda_check(cudaMemcpyAsync(d_batch_slots, h_slots, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "blog_slots");
    nc_cuda_check(cudaMemcpyAsync(d_batch_pos, h_positions, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "blog_pos");
    run_batch_decode_step(B, true);

    if (h_logits_flat) {
        h_logits_flat->resize((size_t)B * (size_t)cfg.vocab_size);
    }
    if (tp_size > 1) {
        for (int b = 0; b < B; ++b) {
            tp_comm.allgather_f32(
                d_logits_local + (size_t)b * (size_t)tp_plan.vocab_local,
                d_logits,
                (size_t)tp_plan.vocab_local,
                stream);
            if (h_logits_flat) {
                nc_cuda_check(cudaMemcpyAsync(
                    h_logits_flat->data() + (size_t)b * (size_t)cfg.vocab_size,
                    d_logits,
                    (size_t)cfg.vocab_size * sizeof(float),
                    cudaMemcpyDeviceToHost, stream), "blog_copy_tp");
            }
        }
    } else if (h_logits_flat) {
        nc_cuda_check(cudaMemcpyAsync(
            h_logits_flat->data(),
            d_logits_local,
            (size_t)B * (size_t)cfg.vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, stream), "blog_copy");
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "blog_sync");
}

void NemoChonkModel::forward_batch_decode_greedy(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    int B,
    int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, h_positions[0], h_slots[0]);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        std::vector<int32_t> pack((size_t)3 * (size_t)B);
        std::memcpy(pack.data(), h_tokens, (size_t)B * sizeof(int32_t));
        std::memcpy(pack.data() + B, h_slots, (size_t)B * sizeof(int32_t));
        std::memcpy(pack.data() + 2 * B, h_positions, (size_t)B * sizeof(int32_t));
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardBatchDecode;
        cmd.T = B;
        cmd.start_pos = 0;
        cmd.n_toks = 3 * B;
        bcast_tp_cmd(cmd, pack.data(), 3 * B);
    }
    execute_batch_decode_greedy_local(h_tokens, h_slots, h_positions, B, h_out_tokens);
}

void NemoChonkModel::forward_batch_decode_logits(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    int B,
    std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    if (B == 1) {
        forward_logits(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        std::vector<int32_t> pack((size_t)3 * (size_t)B);
        std::memcpy(pack.data(), h_tokens, (size_t)B * sizeof(int32_t));
        std::memcpy(pack.data() + B, h_slots, (size_t)B * sizeof(int32_t));
        std::memcpy(pack.data() + 2 * B, h_positions, (size_t)B * sizeof(int32_t));
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardBatchDecode;
        cmd.T = B;
        cmd.start_pos = 1;
        cmd.n_toks = 3 * B;
        bcast_tp_cmd(cmd, pack.data(), 3 * B);
    }
    execute_batch_decode_logits_local(h_tokens, h_slots, h_positions, B, &h_logits_flat);
}

void NemoChonkModel::forward_batch_decode_sampled(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    int B,
    const float* temps,
    const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    int32_t* h_out_tokens,
    const int* top_ks,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    bool all_greedy = true;
    for (int b = 0; b < B; ++b) {
        float t = temps ? temps[b] : 0.0f;
        bool has_budget = think_trackers && think_trackers[b] && think_trackers[b]->budget > 0;
        bool has_dry = dry_trackers && dry_trackers[b] && dry_trackers[b]->enabled();
        if (t > 0.0f || has_budget || has_dry) {
            all_greedy = false;
            break;
        }
    }
    if (all_greedy) {
        forward_batch_decode_greedy(h_tokens, h_slots, h_positions, B, h_out_tokens);
        return;
    }
    std::vector<float> flat_logits;
    forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, flat_logits);
    std::vector<float> row((size_t)cfg.vocab_size);
    for (int b = 0; b < B; ++b) {
        float t = temps ? temps[b] : 0.0f;
        float p = top_ps ? top_ps[b] : 1.0f;
        int k = top_ks ? top_ks[b] : 0;
        float mp = min_ps ? min_ps[b] : 0.0f;
        int32_t bias_tok = -1;
        float bias_val = 0.0f;
        if (think_trackers && think_trackers[b]) {
            bias_tok = think_trackers[b]->end_message_id;
            bias_val = think_trackers[b]->end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> dry_pen;
        const std::vector<std::pair<int32_t, float>>* dry_ptr = nullptr;
        if (dry_trackers && dry_trackers[b] && dry_trackers[b]->enabled()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, dry_pen);
            if (!dry_pen.empty()) dry_ptr = &dry_pen;
        }
        std::memcpy(row.data(), flat_logits.data() + (size_t)b * (size_t)cfg.vocab_size, (size_t)cfg.vocab_size * sizeof(float));
        h_out_tokens[b] = sample_token(row, t, p, *rngs[b], 0.0f, bias_tok, bias_val, k, mp, dry_ptr);
    }
}

}
