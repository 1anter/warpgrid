#include "models/nemochonk/cuda/model.hpp"
#include "models/nemochonk/mtp_shortlist.hpp"
#include "models/inkling/cuda/kernels.cuh"
#include "dflash2/cuda/kernels.cuh"
#include "exl3_format.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <functional>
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

inline std::string find_block_linear_base(
    const SafetensorsFile& st,
    int mixer_sublayer,
    int ffn_sublayer,
    const std::string& base_suffix) {
    std::string kw = find_block_tensor(st, mixer_sublayer, ffn_sublayer, base_suffix + ".weight");
    if (!kw.empty()) return kw.substr(0, kw.size() - std::strlen(".weight"));
    std::string kt = find_block_tensor(st, mixer_sublayer, ffn_sublayer, base_suffix + ".trellis");
    if (!kt.empty()) return kt.substr(0, kt.size() - std::strlen(".trellis"));
    return "";
}

inline std::string require_block_linear_base(
    const SafetensorsFile& st,
    int mixer_sublayer,
    int ffn_sublayer,
    const std::string& base_suffix) {
    std::string b = find_block_linear_base(st, mixer_sublayer, ffn_sublayer, base_suffix);
    if (b.empty()) {
        throw std::runtime_error("NemoChonk missing linear tensor: layers.{" + std::to_string(mixer_sublayer) + "," +
                                 std::to_string(ffn_sublayer) + "}." + base_suffix + ".{weight,trellis}");
    }
    return b;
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
    if (rank_cache_w) { fclose(rank_cache_w); rank_cache_w = nullptr; }
    if (rank_cache_r) { fclose(rank_cache_r); rank_cache_r = nullptr; }
#ifdef WARPGRID_USE_IO_URING
    if (cold_ring_ready) { io_uring_queue_exit(&cold_ring); cold_ring_ready = false; }
#endif
    if (h_cold_stage_pinned) { cudaFreeHost(h_cold_stage_pinned); h_cold_stage_pinned = nullptr; }
    if (h_cold_ids_pinned) { cudaFreeHost(h_cold_ids_pinned); h_cold_ids_pinned = nullptr; }
    if (h_cold_slots_pinned) { cudaFreeHost(h_cold_slots_pinned); h_cold_slots_pinned = nullptr; }
    if (h_verify_logits_pinned) { cudaFreeHost(h_verify_logits_pinned); h_verify_logits_pinned = nullptr; }
    for (auto& sl : slots) {
        if (sl.decode_graph_exec) cudaGraphExecDestroy(sl.decode_graph_exec);
        if (sl.decode_graph) cudaGraphDestroy(sl.decode_graph);
        if (sl.decode_logits_graph_exec) cudaGraphExecDestroy(sl.decode_logits_graph_exec);
        if (sl.decode_logits_graph) cudaGraphDestroy(sl.decode_logits_graph);
        for (int i = 0; i <= kMaxVerifyT; ++i) {
            if (sl.verify_graph_execs[i]) cudaGraphExecDestroy(sl.verify_graph_execs[i]);
            if (sl.verify_graphs[i]) cudaGraphDestroy(sl.verify_graphs[i]);
            if (sl.verify_logits_graph_execs[i]) cudaGraphExecDestroy(sl.verify_logits_graph_execs[i]);
            if (sl.verify_logits_graphs[i]) cudaGraphDestroy(sl.verify_logits_graphs[i]);
            if (sl.tree_verify_graph_execs[i]) cudaGraphExecDestroy(sl.tree_verify_graph_execs[i]);
            if (sl.tree_verify_graphs[i]) cudaGraphDestroy(sl.tree_verify_graphs[i]);
            if (sl.tree_verify_logits_graph_execs[i]) cudaGraphExecDestroy(sl.tree_verify_logits_graph_execs[i]);
            if (sl.tree_verify_logits_graphs[i]) cudaGraphDestroy(sl.tree_verify_logits_graphs[i]);
        }
        for (int i = 0; i < kMaxVerifyT; ++i) {
            if (sl.mtp_draft_graph_execs[i]) cudaGraphExecDestroy(sl.mtp_draft_graph_execs[i]);
            if (sl.mtp_draft_graphs[i]) cudaGraphDestroy(sl.mtp_draft_graphs[i]);
            if (sl.mtp_sampled_draft_graph_execs[i]) cudaGraphExecDestroy(sl.mtp_sampled_draft_graph_execs[i]);
            if (sl.mtp_sampled_draft_graphs[i]) cudaGraphDestroy(sl.mtp_sampled_draft_graphs[i]);
        }
        for (int i = 0; i <= kMaxMtpTreeNodes; ++i) {
            if (sl.mtp_tree_draft_graph_execs[i]) cudaGraphExecDestroy(sl.mtp_tree_draft_graph_execs[i]);
            if (sl.mtp_tree_draft_graphs[i]) cudaGraphDestroy(sl.mtp_tree_draft_graphs[i]);
        }
        for (int t = 0; t <= kMaxVerifyT; ++t) {
            for (int b = 0; b < kMaxVerifyT; ++b) {
                if (sl.mtp_chain_graph_execs[t][b]) cudaGraphExecDestroy(sl.mtp_chain_graph_execs[t][b]);
                if (sl.mtp_chain_graphs[t][b]) cudaGraphDestroy(sl.mtp_chain_graphs[t][b]);
            }
        }
    }
    for (auto& ge : batch_graph_execs) {
        if (ge) cudaGraphExecDestroy(ge);
    }
    for (auto& g : batch_graphs) {
        if (g) cudaGraphDestroy(g);
    }
    if (has_exl3_weights) {
        cuda_exl3::clear_exl3_fp8_dense_scale_cache();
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

void NemoChonkModel::send_peer_blob(const void* data, size_t bytes) {
    uint64_t sz = (uint64_t)bytes;
    tp_comm.ctrl.broadcast_bytes(&sz, sizeof(sz));
    if (bytes > 0) tp_comm.ctrl.broadcast_bytes(data, bytes);
}

void NemoChonkModel::recv_peer_blob(void* data, size_t bytes) {
    uint64_t sz = 0;
    tp_comm.ctrl.recv_bytes(&sz, sizeof(sz));
    if (sz != (uint64_t)bytes) {
        throw std::runtime_error("NemoChonk peer stream size mismatch");
    }
    if (bytes > 0) tp_comm.ctrl.recv_bytes(data, bytes);
}

void NemoChonkModel::cache_write_blob(const void* data, size_t bytes) {
    if (!rank_cache_w) return;
    uint64_t sz = (uint64_t)bytes;
    if (fwrite(&sz, sizeof(sz), 1, rank_cache_w) != 1 ||
        (bytes > 0 && fwrite(data, 1, bytes, rank_cache_w) != bytes)) {
        throw std::runtime_error("NemoChonk rank-cache write failed");
    }
}

void NemoChonkModel::cache_read_blob(void* data, size_t bytes) {
    uint64_t sz = 0;
    if (fread(&sz, sizeof(sz), 1, rank_cache_r) != 1 || sz != (uint64_t)bytes ||
        (bytes > 0 && fread(data, 1, bytes, rank_cache_r) != bytes)) {
        throw std::runtime_error("NemoChonk rank-cache read failed");
    }
}

float* NemoChonkModel::upload_f32_from_tensor(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count,
    int peer_row_start,
    int peer_row_count) {
    if (rank_cache_r || recv_from_peer) {
        uint64_t count = 0;
        if (rank_cache_r) {
            if (fread(&count, sizeof(count), 1, rank_cache_r) != 1) throw std::runtime_error("rank-cache f32 header");
        } else {
            tp_comm.ctrl.recv_bytes(&count, sizeof(count));
        }
        std::vector<float> host((size_t)count);
        if (rank_cache_r) {
            cache_read_blob(host.data(), (size_t)count * sizeof(float));
        } else {
            recv_peer_blob(host.data(), (size_t)count * sizeof(float));
            if (rank_cache_w) {
                fwrite(&count, sizeof(count), 1, rank_cache_w);
                cache_write_blob(host.data(), (size_t)count * sizeof(float));
            }
        }
        float* d = reinterpret_cast<float*>(gpu_alloc((size_t)count * sizeof(float)));
        nc_cuda_check(cudaMemcpy(d, host.data(), (size_t)count * sizeof(float), cudaMemcpyHostToDevice), "upload_f32_rx");
        return d;
    }
    const auto& ti = st.info(name);
    size_t total = 1;
    for (int64_t d : ti.shape) total *= (size_t)d;
    auto read_slice_f32 = [&](int rs, int rc) {
        size_t start = (size_t)rs;
        size_t cnt = (rc < 0) ? (total - start) : (size_t)rc;
        std::vector<float> out(cnt);
        if (ti.dtype == "F32") {
            std::vector<float> full(total);
            st.read_into(name, full.data(), total * sizeof(float));
            std::memcpy(out.data(), full.data() + start, cnt * sizeof(float));
        } else if (ti.dtype == "BF16") {
            std::vector<uint16_t> raw(total);
            st.read_into(name, raw.data(), total * sizeof(uint16_t));
            for (size_t i = 0; i < cnt; ++i) out[i] = bf16_bits_to_f32(raw[start + i]);
        } else if (ti.dtype == "F16") {
            std::vector<uint16_t> raw(total);
            st.read_into(name, raw.data(), total * sizeof(uint16_t));
            for (size_t i = 0; i < cnt; ++i) out[i] = nemochonk_f16_bits_to_f32(raw[start + i]);
        } else {
            throw std::runtime_error("Unsupported dtype for f32 upload (" + name + "): " + ti.dtype);
        }
        return out;
    };
    std::vector<float> host = read_slice_f32(row_start, row_count);
    uint64_t count = (uint64_t)host.size();
    if (rank_cache_w) {
        fwrite(&count, sizeof(count), 1, rank_cache_w);
        cache_write_blob(host.data(), host.size() * sizeof(float));
    }
    if (stream_to_peer) {
        if (peer_row_start < 0) {
            tp_comm.ctrl.broadcast_bytes(&count, sizeof(count));
            send_peer_blob(host.data(), host.size() * sizeof(float));
        } else {
            std::vector<float> ph = read_slice_f32(peer_row_start, peer_row_count);
            uint64_t pcnt = (uint64_t)ph.size();
            tp_comm.ctrl.broadcast_bytes(&pcnt, sizeof(pcnt));
            send_peer_blob(ph.data(), ph.size() * sizeof(float));
        }
    }
    float* d = reinterpret_cast<float*>(gpu_alloc(host.size() * sizeof(float)));
    nc_cuda_check(cudaMemcpy(d, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), "upload_f32");
    return d;
}

__nv_bfloat16* NemoChonkModel::upload_bf16_from_tensor(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count,
    int row_cols,
    int peer_row_start,
    int peer_row_count) {
    if (rank_cache_r || recv_from_peer) {
        uint64_t count = 0;
        if (rank_cache_r) {
            if (fread(&count, sizeof(count), 1, rank_cache_r) != 1) throw std::runtime_error("rank-cache bf16 header");
        } else {
            tp_comm.ctrl.recv_bytes(&count, sizeof(count));
        }
        std::vector<uint16_t> host((size_t)count);
        if (rank_cache_r) {
            cache_read_blob(host.data(), (size_t)count * sizeof(uint16_t));
        } else {
            recv_peer_blob(host.data(), (size_t)count * sizeof(uint16_t));
            if (rank_cache_w) {
                fwrite(&count, sizeof(count), 1, rank_cache_w);
                cache_write_blob(host.data(), (size_t)count * sizeof(uint16_t));
            }
        }
        __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)count * sizeof(__nv_bfloat16)));
        nc_cuda_check(cudaMemcpy(d, host.data(), (size_t)count * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_bf16_rx");
        return d;
    }
    const auto& ti = st.info(name);
    size_t total = 1;
    for (int64_t d : ti.shape) total *= (size_t)d;
    size_t stride = (row_cols > 0) ? (size_t)row_cols : 1u;
    auto read_slice_bf16 = [&](int rs, int rc) {
        size_t elem_start = (size_t)rs * stride;
        size_t elem_count = (rc < 0) ? (total - elem_start) : ((size_t)rc * stride);
        std::vector<uint16_t> host(elem_count);
        if (ti.dtype == "BF16") {
            if (elem_start == 0 && elem_count == total) {
                st.read_into(name, host.data(), elem_count * sizeof(uint16_t));
            } else {
                st.read_slice(name, elem_start * sizeof(uint16_t), host.data(), elem_count * sizeof(uint16_t));
            }
        } else if (ti.dtype == "F16") {
            std::vector<uint16_t> raw(elem_count);
            if (elem_start == 0 && elem_count == total) {
                st.read_into(name, raw.data(), elem_count * sizeof(uint16_t));
            } else {
                st.read_slice(name, elem_start * sizeof(uint16_t), raw.data(), elem_count * sizeof(uint16_t));
            }
            for (size_t i = 0; i < elem_count; ++i) {
                host[i] = nemochonk_f32_to_bf16_bits(nemochonk_f16_bits_to_f32(raw[i]));
            }
        } else if (ti.dtype == "F32") {
            std::vector<float> src(elem_count);
            if (elem_start == 0 && elem_count == total) {
                st.read_into(name, src.data(), elem_count * sizeof(float));
            } else {
                st.read_slice(name, elem_start * sizeof(float), src.data(), elem_count * sizeof(float));
            }
            for (size_t i = 0; i < elem_count; ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &src[i], 4);
                uint32_t lsb = (u >> 16) & 1u;
                host[i] = (uint16_t)((u + 0x7FFFu + lsb) >> 16);
            }
        } else {
            throw std::runtime_error("Unsupported dtype for bf16 upload (" + name + "): " + ti.dtype);
        }
        return host;
    };
    std::vector<uint16_t> host = read_slice_bf16(row_start, row_count);
    uint64_t count = (uint64_t)host.size();
    if (rank_cache_w) {
        fwrite(&count, sizeof(count), 1, rank_cache_w);
        cache_write_blob(host.data(), host.size() * sizeof(uint16_t));
    }
    if (stream_to_peer) {
        if (peer_row_start < 0) {
            tp_comm.ctrl.broadcast_bytes(&count, sizeof(count));
            send_peer_blob(host.data(), host.size() * sizeof(uint16_t));
        } else {
            std::vector<uint16_t> ph = read_slice_bf16(peer_row_start, peer_row_count);
            uint64_t pcnt = (uint64_t)ph.size();
            tp_comm.ctrl.broadcast_bytes(&pcnt, sizeof(pcnt));
            send_peer_blob(ph.data(), ph.size() * sizeof(uint16_t));
        }
    }
    __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(host.size() * sizeof(__nv_bfloat16)));
    nc_cuda_check(cudaMemcpy(d, host.data(), host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_bf16");
    return d;
}

NemoChonkLinearWeight NemoChonkModel::upload_linear_rows(
    const SafetensorsFile& st,
    const std::string& base_name,
    int total_rows,
    int cols,
    int row_start,
    int local_rows,
    bool allow_fast_fp8,
    int peer_row_start,
    int peer_local_rows) {
    (void)total_rows;
    NemoChonkLinearWeight w;
    w.rows = local_rows;
    w.cols = cols;
    if (rank_cache_r || recv_from_peer) {
        uint8_t kind = 0;
        if (rank_cache_r) {
            if (fread(&kind, 1, 1, rank_cache_r) != 1) throw std::runtime_error("rank-cache lin kind");
        } else {
            tp_comm.ctrl.recv_bytes(&kind, 1);
            if (rank_cache_w) fwrite(&kind, 1, 1, rank_cache_w);
        }
        size_t n = (size_t)local_rows * (size_t)cols;
        size_t sn = (size_t)local_rows * (size_t)(cols / 32);
        if (kind == 0) {
            std::vector<uint16_t> host(n);
            if (rank_cache_r) cache_read_blob(host.data(), n * sizeof(uint16_t));
            else { recv_peer_blob(host.data(), n * sizeof(uint16_t)); cache_write_blob(host.data(), n * sizeof(uint16_t)); }
            w.bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(n * sizeof(__nv_bfloat16)));
            nc_cuda_check(cudaMemcpy(w.bf16, host.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "lin_rx_bf16");
        } else if (kind == 1) {
            std::vector<uint8_t> q(n), s(sn);
            if (rank_cache_r) { cache_read_blob(q.data(), n); cache_read_blob(s.data(), sn); }
            else { recv_peer_blob(q.data(), n); recv_peer_blob(s.data(), sn); cache_write_blob(q.data(), n); cache_write_blob(s.data(), sn); }
            w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(n));
            w.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(sn));
            nc_cuda_check(cudaMemcpy(w.fp8, q.data(), n, cudaMemcpyHostToDevice), "lin_rx_fp8");
            nc_cuda_check(cudaMemcpy(w.scale_u8, s.data(), sn, cudaMemcpyHostToDevice), "lin_rx_su8");
        } else if (kind == 2) {
            std::vector<uint8_t> q(n);
            std::vector<float> s(sn);
            if (rank_cache_r) { cache_read_blob(q.data(), n); cache_read_blob(s.data(), sn * sizeof(float)); }
            else { recv_peer_blob(q.data(), n); recv_peer_blob(s.data(), sn * sizeof(float)); cache_write_blob(q.data(), n); cache_write_blob(s.data(), sn * sizeof(float)); }
            w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(n));
            w.scale_f32 = reinterpret_cast<float*>(gpu_alloc(sn * sizeof(float)));
            nc_cuda_check(cudaMemcpy(w.fp8, q.data(), n, cudaMemcpyHostToDevice), "lin_rx_fp8_f");
            nc_cuda_check(cudaMemcpy(w.scale_f32, s.data(), sn * sizeof(float), cudaMemcpyHostToDevice), "lin_rx_sf32");
        } else if (kind == 3) {
            uint32_t bits = 0;
            if (rank_cache_r) {
                if (fread(&bits, sizeof(bits), 1, rank_cache_r) != 1) throw std::runtime_error("rank-cache lin exl3 bits");
            } else {
                tp_comm.ctrl.recv_bytes(&bits, sizeof(bits));
                if (rank_cache_w) fwrite(&bits, sizeof(bits), 1, rank_cache_w);
            }
            size_t t_bytes = nemochonk_exl3_trellis_bytes_x2(local_rows, cols, bits);
            std::vector<uint8_t> tr(t_bytes);
            std::vector<uint16_t> suh((size_t)cols), svh((size_t)local_rows);
            if (rank_cache_r) {
                cache_read_blob(tr.data(), tr.size());
                cache_read_blob(suh.data(), suh.size() * sizeof(uint16_t));
                cache_read_blob(svh.data(), svh.size() * sizeof(uint16_t));
            } else {
                recv_peer_blob(tr.data(), tr.size());
                recv_peer_blob(suh.data(), suh.size() * sizeof(uint16_t));
                recv_peer_blob(svh.data(), svh.size() * sizeof(uint16_t));
                cache_write_blob(tr.data(), tr.size());
                cache_write_blob(suh.data(), suh.size() * sizeof(uint16_t));
                cache_write_blob(svh.data(), svh.size() * sizeof(uint16_t));
            }
            w.exl3_bits = bits;
            w.exl3_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(tr.size()));
            w.exl3_suh = reinterpret_cast<uint16_t*>(gpu_alloc(suh.size() * sizeof(uint16_t)));
            w.exl3_svh = reinterpret_cast<uint16_t*>(gpu_alloc(svh.size() * sizeof(uint16_t)));
            nc_cuda_check(cudaMemcpy(w.exl3_trellis, tr.data(), tr.size(), cudaMemcpyHostToDevice), "lin_rx_exl3_t");
            nc_cuda_check(cudaMemcpy(w.exl3_suh, suh.data(), suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "lin_rx_exl3_suh");
            nc_cuda_check(cudaMemcpy(w.exl3_svh, svh.data(), svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "lin_rx_exl3_svh");
            has_exl3_weights = true;
        } else {
            throw std::runtime_error("Unknown linear cache kind");
        }
        return w;
    }

    if (st.has(base_name + ".trellis")) {
        const auto& mt = st.info(base_name + ".trellis");
        if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + base_name);
        int full_K = (int)(mt.shape[0] * 16);
        int full_N = (int)(mt.shape[1] * 16);
        uint32_t bits = exl3_bits_x2_from_trellis_dim2(mt.shape[2], base_name + ".trellis");
        if (full_K != cols || full_N != total_rows) {
            throw std::runtime_error("NemoChonk EXL3 shape mismatch for " + base_name);
        }
        std::vector<uint8_t> full_t(mt.nbytes);
        st.read_into(base_name + ".trellis", full_t.data(), full_t.size());
        std::vector<uint16_t> suh((size_t)cols), full_svh((size_t)full_N);
        st.read_into(base_name + ".suh", suh.data(), suh.size() * sizeof(uint16_t));
        st.read_into(base_name + ".svh", full_svh.data(), full_svh.size() * sizeof(uint16_t));

        std::vector<uint8_t> loc_t;
        nemochonk_exl3_slice_trellis_rows_x2(full_t.data(), full_N, cols, bits, row_start, local_rows, loc_t);
        std::vector<uint16_t> loc_svh(full_svh.begin() + row_start, full_svh.begin() + row_start + local_rows);

        uint8_t kind = 3;
        if (rank_cache_w) {
            fwrite(&kind, 1, 1, rank_cache_w);
            fwrite(&bits, sizeof(bits), 1, rank_cache_w);
            cache_write_blob(loc_t.data(), loc_t.size());
            cache_write_blob(suh.data(), suh.size() * sizeof(uint16_t));
            cache_write_blob(loc_svh.data(), loc_svh.size() * sizeof(uint16_t));
        }
        if (stream_to_peer) {
            tp_comm.ctrl.broadcast_bytes(&kind, 1);
            tp_comm.ctrl.broadcast_bytes(&bits, sizeof(bits));
            if (peer_row_start < 0) {
                send_peer_blob(loc_t.data(), loc_t.size());
                send_peer_blob(suh.data(), suh.size() * sizeof(uint16_t));
                send_peer_blob(loc_svh.data(), loc_svh.size() * sizeof(uint16_t));
            } else {
                std::vector<uint8_t> pt;
                nemochonk_exl3_slice_trellis_rows_x2(full_t.data(), full_N, cols, bits, peer_row_start, peer_local_rows, pt);
                std::vector<uint16_t> psvh(full_svh.begin() + peer_row_start, full_svh.begin() + peer_row_start + peer_local_rows);
                send_peer_blob(pt.data(), pt.size());
                send_peer_blob(suh.data(), suh.size() * sizeof(uint16_t));
                send_peer_blob(psvh.data(), psvh.size() * sizeof(uint16_t));
            }
        }
        w.exl3_bits = bits;
        w.exl3_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(loc_t.size()));
        w.exl3_suh = reinterpret_cast<uint16_t*>(gpu_alloc(suh.size() * sizeof(uint16_t)));
        w.exl3_svh = reinterpret_cast<uint16_t*>(gpu_alloc(loc_svh.size() * sizeof(uint16_t)));
        nc_cuda_check(cudaMemcpy(w.exl3_trellis, loc_t.data(), loc_t.size(), cudaMemcpyHostToDevice), "upload_lin_exl3_t");
        nc_cuda_check(cudaMemcpy(w.exl3_suh, suh.data(), suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload_lin_exl3_suh");
        nc_cuda_check(cudaMemcpy(w.exl3_svh, loc_svh.data(), loc_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload_lin_exl3_svh");
        has_exl3_weights = true;
        return w;
    }

    std::string w_name = base_name + ".weight";
    const auto& ti = st.info(w_name);
    auto build_slice = [&](int rs, int lr, uint8_t& kind, std::vector<uint16_t>& bf16_out, std::vector<uint8_t>& fp8_out, std::vector<uint8_t>& su8_out, std::vector<float>& sf32_out) {
        size_t n = (size_t)lr * (size_t)cols;
        size_t s_cols = (size_t)(cols / 32);
        size_t sn = (size_t)lr * s_cols;
        if (ti.dtype == "F8_E4M3") {
            fp8_out.resize(n);
            st.read_slice(w_name, (size_t)rs * (size_t)cols, fp8_out.data(), n);
            std::string s_name = st.has(base_name + ".weight_scale") ? (base_name + ".weight_scale") : (base_name + ".qscale_weight");
            const auto& si = st.info(s_name);
            if (si.dtype == "U8") {
                kind = 1;
                su8_out.resize(sn);
                st.read_slice(s_name, (size_t)rs * s_cols, su8_out.data(), sn);
            } else {
                kind = 2;
                sf32_out.resize(sn);
                if (si.dtype == "F32") {
                    st.read_slice(s_name, (size_t)rs * s_cols * sizeof(float), sf32_out.data(), sn * sizeof(float));
                } else {
                    std::vector<uint16_t> sraw(sn);
                    st.read_slice(s_name, (size_t)rs * s_cols * sizeof(uint16_t), sraw.data(), sn * sizeof(uint16_t));
                    for (size_t i = 0; i < sn; ++i) sf32_out[i] = bf16_bits_to_f32(sraw[i]);
                }
            }
        } else {
            std::vector<uint16_t> b(n);
            if (ti.dtype == "BF16") {
                st.read_slice(w_name, (size_t)rs * (size_t)cols * sizeof(uint16_t), b.data(), n * sizeof(uint16_t));
            } else if (ti.dtype == "F16") {
                std::vector<uint16_t> hraw(n);
                st.read_slice(w_name, (size_t)rs * (size_t)cols * sizeof(uint16_t), hraw.data(), n * sizeof(uint16_t));
                for (size_t i = 0; i < n; ++i) {
                    b[i] = nemochonk_f32_to_bf16_bits(nemochonk_f16_bits_to_f32(hraw[i]));
                }
            } else if (ti.dtype == "F32") {
                std::vector<float> fraw(n);
                st.read_slice(w_name, (size_t)rs * (size_t)cols * sizeof(float), fraw.data(), n * sizeof(float));
                for (size_t i = 0; i < n; ++i) {
                    uint32_t u = 0;
                    std::memcpy(&u, &fraw[i], 4);
                    b[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                }
            } else {
                throw std::runtime_error("Unsupported dtype for linear upload (" + w_name + "): " + ti.dtype);
            }
            if (allow_fast_fp8 && fast_fp8 && (cols % 32 == 0) && lr >= 128) {
                kind = 1;
                fp8_out.resize(n);
                su8_out.resize(sn);
                nemochonk_quantize_bf16_to_mxfp8_block32(b.data(), fp8_out.data(), su8_out.data(), lr, cols);
            } else {
                kind = 0;
                bf16_out = std::move(b);
            }
        }
    };

    uint8_t kind = 0;
    std::vector<uint16_t> bf16_h;
    std::vector<uint8_t> fp8_h, su8_h;
    std::vector<float> sf32_h;
    build_slice(row_start, local_rows, kind, bf16_h, fp8_h, su8_h, sf32_h);

    if (rank_cache_w) {
        fwrite(&kind, 1, 1, rank_cache_w);
        if (kind == 0) cache_write_blob(bf16_h.data(), bf16_h.size() * sizeof(uint16_t));
        else if (kind == 1) { cache_write_blob(fp8_h.data(), fp8_h.size()); cache_write_blob(su8_h.data(), su8_h.size()); }
        else { cache_write_blob(fp8_h.data(), fp8_h.size()); cache_write_blob(sf32_h.data(), sf32_h.size() * sizeof(float)); }
    }
    if (stream_to_peer) {
        if (peer_row_start < 0) {
            tp_comm.ctrl.broadcast_bytes(&kind, 1);
            if (kind == 0) send_peer_blob(bf16_h.data(), bf16_h.size() * sizeof(uint16_t));
            else if (kind == 1) { send_peer_blob(fp8_h.data(), fp8_h.size()); send_peer_blob(su8_h.data(), su8_h.size()); }
            else { send_peer_blob(fp8_h.data(), fp8_h.size()); send_peer_blob(sf32_h.data(), sf32_h.size() * sizeof(float)); }
        } else {
            uint8_t pkind = 0;
            std::vector<uint16_t> pbf16;
            std::vector<uint8_t> pfp8, psu8;
            std::vector<float> psf32;
            build_slice(peer_row_start, peer_local_rows, pkind, pbf16, pfp8, psu8, psf32);
            tp_comm.ctrl.broadcast_bytes(&pkind, 1);
            if (pkind == 0) send_peer_blob(pbf16.data(), pbf16.size() * sizeof(uint16_t));
            else if (pkind == 1) { send_peer_blob(pfp8.data(), pfp8.size()); send_peer_blob(psu8.data(), psu8.size()); }
            else { send_peer_blob(pfp8.data(), pfp8.size()); send_peer_blob(psf32.data(), psf32.size() * sizeof(float)); }
        }
    }

    if (kind == 0) {
        w.bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bf16_h.size() * sizeof(__nv_bfloat16)));
        nc_cuda_check(cudaMemcpy(w.bf16, bf16_h.data(), bf16_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_lin_bf16");
    } else if (kind == 1) {
        w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(fp8_h.size()));
        w.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(su8_h.size()));
        nc_cuda_check(cudaMemcpy(w.fp8, fp8_h.data(), fp8_h.size(), cudaMemcpyHostToDevice), "upload_lin_fp8");
        nc_cuda_check(cudaMemcpy(w.scale_u8, su8_h.data(), su8_h.size(), cudaMemcpyHostToDevice), "upload_lin_su8");
    } else {
        w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(fp8_h.size()));
        w.scale_f32 = reinterpret_cast<float*>(gpu_alloc(sf32_h.size() * sizeof(float)));
        nc_cuda_check(cudaMemcpy(w.fp8, fp8_h.data(), fp8_h.size(), cudaMemcpyHostToDevice), "upload_lin_fp8_f");
        nc_cuda_check(cudaMemcpy(w.scale_f32, sf32_h.data(), sf32_h.size() * sizeof(float), cudaMemcpyHostToDevice), "upload_lin_sf32");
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
    bool allow_fast_fp8,
    int peer_col_start,
    int peer_local_cols) {
    if (col_start == 0 && local_cols == total_cols && peer_col_start < 0) {
        return upload_linear_rows(st, base_name, rows, total_cols, 0, rows, allow_fast_fp8);
    }
    NemoChonkLinearWeight w;
    w.rows = rows;
    w.cols = local_cols;
    if (rank_cache_r || recv_from_peer) {
        uint8_t kind = 0;
        if (rank_cache_r) {
            if (fread(&kind, 1, 1, rank_cache_r) != 1) throw std::runtime_error("rank-cache col kind");
        } else {
            tp_comm.ctrl.recv_bytes(&kind, 1);
            if (rank_cache_w) fwrite(&kind, 1, 1, rank_cache_w);
        }
        size_t n = (size_t)rows * (size_t)local_cols;
        size_t sn = (size_t)rows * (size_t)(local_cols / 32);
        if (kind == 0) {
            std::vector<uint16_t> host(n);
            if (rank_cache_r) cache_read_blob(host.data(), n * sizeof(uint16_t));
            else { recv_peer_blob(host.data(), n * sizeof(uint16_t)); cache_write_blob(host.data(), n * sizeof(uint16_t)); }
            w.bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(n * sizeof(__nv_bfloat16)));
            nc_cuda_check(cudaMemcpy(w.bf16, host.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "col_rx_bf16");
        } else if (kind == 1) {
            std::vector<uint8_t> q(n), s(sn);
            if (rank_cache_r) { cache_read_blob(q.data(), n); cache_read_blob(s.data(), sn); }
            else { recv_peer_blob(q.data(), n); recv_peer_blob(s.data(), sn); cache_write_blob(q.data(), n); cache_write_blob(s.data(), sn); }
            w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(n));
            w.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(sn));
            nc_cuda_check(cudaMemcpy(w.fp8, q.data(), n, cudaMemcpyHostToDevice), "col_rx_fp8");
            nc_cuda_check(cudaMemcpy(w.scale_u8, s.data(), sn, cudaMemcpyHostToDevice), "col_rx_su8");
        } else if (kind == 2) {
            std::vector<uint8_t> q(n);
            std::vector<float> s(sn);
            if (rank_cache_r) { cache_read_blob(q.data(), n); cache_read_blob(s.data(), sn * sizeof(float)); }
            else { recv_peer_blob(q.data(), n); recv_peer_blob(s.data(), sn * sizeof(float)); cache_write_blob(q.data(), n); cache_write_blob(s.data(), sn * sizeof(float)); }
            w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(n));
            w.scale_f32 = reinterpret_cast<float*>(gpu_alloc(sn * sizeof(float)));
            nc_cuda_check(cudaMemcpy(w.fp8, q.data(), n, cudaMemcpyHostToDevice), "col_rx_fp8_f");
            nc_cuda_check(cudaMemcpy(w.scale_f32, s.data(), sn * sizeof(float), cudaMemcpyHostToDevice), "col_rx_sf32");
        } else if (kind == 3) {
            uint32_t bits = 0;
            if (rank_cache_r) {
                if (fread(&bits, sizeof(bits), 1, rank_cache_r) != 1) throw std::runtime_error("rank-cache col exl3 bits");
            } else {
                tp_comm.ctrl.recv_bytes(&bits, sizeof(bits));
                if (rank_cache_w) fwrite(&bits, sizeof(bits), 1, rank_cache_w);
            }
            size_t t_bytes = nemochonk_exl3_trellis_bytes_x2(rows, local_cols, bits);
            std::vector<uint8_t> tr(t_bytes);
            std::vector<uint16_t> suh((size_t)local_cols), svh((size_t)rows);
            if (rank_cache_r) {
                cache_read_blob(tr.data(), tr.size());
                cache_read_blob(suh.data(), suh.size() * sizeof(uint16_t));
                cache_read_blob(svh.data(), svh.size() * sizeof(uint16_t));
            } else {
                recv_peer_blob(tr.data(), tr.size());
                recv_peer_blob(suh.data(), suh.size() * sizeof(uint16_t));
                recv_peer_blob(svh.data(), svh.size() * sizeof(uint16_t));
                cache_write_blob(tr.data(), tr.size());
                cache_write_blob(suh.data(), suh.size() * sizeof(uint16_t));
                cache_write_blob(svh.data(), svh.size() * sizeof(uint16_t));
            }
            w.exl3_bits = bits;
            w.exl3_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(tr.size()));
            w.exl3_suh = reinterpret_cast<uint16_t*>(gpu_alloc(suh.size() * sizeof(uint16_t)));
            w.exl3_svh = reinterpret_cast<uint16_t*>(gpu_alloc(svh.size() * sizeof(uint16_t)));
            nc_cuda_check(cudaMemcpy(w.exl3_trellis, tr.data(), tr.size(), cudaMemcpyHostToDevice), "col_rx_exl3_t");
            nc_cuda_check(cudaMemcpy(w.exl3_suh, suh.data(), suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "col_rx_exl3_suh");
            nc_cuda_check(cudaMemcpy(w.exl3_svh, svh.data(), svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "col_rx_exl3_svh");
            has_exl3_weights = true;
        } else {
            throw std::runtime_error("Unknown col linear cache kind");
        }
        return w;
    }

    if (st.has(base_name + ".trellis")) {
        const auto& mt = st.info(base_name + ".trellis");
        if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + base_name);
        int full_K = (int)(mt.shape[0] * 16);
        int full_N = (int)(mt.shape[1] * 16);
        uint32_t bits = exl3_bits_x2_from_trellis_dim2(mt.shape[2], base_name + ".trellis");
        if (full_K != total_cols || full_N != rows) {
            throw std::runtime_error("NemoChonk EXL3 col shape mismatch for " + base_name);
        }
        std::vector<uint8_t> full_t(mt.nbytes);
        st.read_into(base_name + ".trellis", full_t.data(), full_t.size());
        std::vector<uint16_t> full_suh((size_t)full_K), svh((size_t)rows);
        st.read_into(base_name + ".suh", full_suh.data(), full_suh.size() * sizeof(uint16_t));
        st.read_into(base_name + ".svh", svh.data(), svh.size() * sizeof(uint16_t));

        std::vector<uint8_t> loc_t;
        nemochonk_exl3_slice_trellis_cols_x2(full_t.data(), rows, full_K, bits, col_start, local_cols, loc_t);
        std::vector<uint16_t> loc_suh(full_suh.begin() + col_start, full_suh.begin() + col_start + local_cols);

        uint8_t kind = 3;
        if (rank_cache_w) {
            fwrite(&kind, 1, 1, rank_cache_w);
            fwrite(&bits, sizeof(bits), 1, rank_cache_w);
            cache_write_blob(loc_t.data(), loc_t.size());
            cache_write_blob(loc_suh.data(), loc_suh.size() * sizeof(uint16_t));
            cache_write_blob(svh.data(), svh.size() * sizeof(uint16_t));
        }
        if (stream_to_peer) {
            int pcs = (peer_col_start >= 0) ? peer_col_start : col_start;
            int plc = (peer_local_cols > 0) ? peer_local_cols : local_cols;
            std::vector<uint8_t> pt;
            nemochonk_exl3_slice_trellis_cols_x2(full_t.data(), rows, full_K, bits, pcs, plc, pt);
            std::vector<uint16_t> psuh(full_suh.begin() + pcs, full_suh.begin() + pcs + plc);
            tp_comm.ctrl.broadcast_bytes(&kind, 1);
            tp_comm.ctrl.broadcast_bytes(&bits, sizeof(bits));
            send_peer_blob(pt.data(), pt.size());
            send_peer_blob(psuh.data(), psuh.size() * sizeof(uint16_t));
            send_peer_blob(svh.data(), svh.size() * sizeof(uint16_t));
        }
        w.exl3_bits = bits;
        w.exl3_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(loc_t.size()));
        w.exl3_suh = reinterpret_cast<uint16_t*>(gpu_alloc(loc_suh.size() * sizeof(uint16_t)));
        w.exl3_svh = reinterpret_cast<uint16_t*>(gpu_alloc(svh.size() * sizeof(uint16_t)));
        nc_cuda_check(cudaMemcpy(w.exl3_trellis, loc_t.data(), loc_t.size(), cudaMemcpyHostToDevice), "upload_col_exl3_t");
        nc_cuda_check(cudaMemcpy(w.exl3_suh, loc_suh.data(), loc_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload_col_exl3_suh");
        nc_cuda_check(cudaMemcpy(w.exl3_svh, svh.data(), svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload_col_exl3_svh");
        has_exl3_weights = true;
        return w;
    }

    std::string w_name = base_name + ".weight";
    const auto& ti = st.info(w_name);
    std::vector<uint16_t> full_bf16;
    if (ti.dtype != "F8_E4M3") {
        full_bf16.resize((size_t)rows * (size_t)total_cols);
        if (ti.dtype == "F32") {
            std::vector<float> fraw((size_t)rows * (size_t)total_cols);
            st.read_into(w_name, fraw.data(), fraw.size() * sizeof(float));
            for (size_t i = 0; i < fraw.size(); ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &fraw[i], 4);
                full_bf16[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
        } else if (ti.dtype == "F16") {
            std::vector<uint16_t> hraw((size_t)rows * (size_t)total_cols);
            st.read_into(w_name, hraw.data(), hraw.size() * sizeof(uint16_t));
            for (size_t i = 0; i < hraw.size(); ++i) {
                full_bf16[i] = nemochonk_f32_to_bf16_bits(nemochonk_f16_bits_to_f32(hraw[i]));
            }
        } else {
            st.read_into(w_name, full_bf16.data(), full_bf16.size() * sizeof(uint16_t));
        }
    }

    auto build_col_slice = [&](int cs, int lc, uint8_t& kind, std::vector<uint16_t>& bf16_out, std::vector<uint8_t>& fp8_out, std::vector<uint8_t>& su8_out, std::vector<float>& sf32_out) {
        if (ti.dtype == "F8_E4M3") {
            std::vector<uint8_t> full((size_t)rows * (size_t)total_cols);
            st.read_into(w_name, full.data(), full.size());
            fp8_out.resize((size_t)rows * (size_t)lc);
            for (int r = 0; r < rows; ++r) {
                std::memcpy(fp8_out.data() + (size_t)r * lc, full.data() + (size_t)r * total_cols + cs, (size_t)lc);
            }
            std::string s_name = st.has(base_name + ".weight_scale") ? (base_name + ".weight_scale") : (base_name + ".qscale_weight");
            const auto& si = st.info(s_name);
            int tot_sb = total_cols / 32, loc_sb = lc / 32, sb_start = cs / 32;
            if (si.dtype == "U8") {
                kind = 1;
                std::vector<uint8_t> sfull((size_t)rows * (size_t)tot_sb);
                st.read_into(s_name, sfull.data(), sfull.size());
                su8_out.resize((size_t)rows * (size_t)loc_sb);
                for (int r = 0; r < rows; ++r) {
                    std::memcpy(su8_out.data() + (size_t)r * loc_sb, sfull.data() + (size_t)r * tot_sb + sb_start, (size_t)loc_sb);
                }
            } else {
                kind = 2;
                std::vector<float> sfull((size_t)rows * (size_t)tot_sb);
                if (si.dtype == "BF16") {
                    std::vector<uint16_t> sraw(sfull.size());
                    st.read_into(s_name, sraw.data(), sraw.size() * sizeof(uint16_t));
                    for (size_t i = 0; i < sraw.size(); ++i) sfull[i] = bf16_bits_to_f32(sraw[i]);
                } else {
                    st.read_into(s_name, sfull.data(), sfull.size() * sizeof(float));
                }
                sf32_out.resize((size_t)rows * (size_t)loc_sb);
                for (int r = 0; r < rows; ++r) {
                    std::memcpy(sf32_out.data() + (size_t)r * loc_sb, sfull.data() + (size_t)r * tot_sb + sb_start, (size_t)loc_sb * sizeof(float));
                }
            }
        } else {
            std::vector<uint16_t> sliced((size_t)rows * (size_t)lc);
            for (int r = 0; r < rows; ++r) {
                std::memcpy(sliced.data() + (size_t)r * lc, full_bf16.data() + (size_t)r * total_cols + cs, (size_t)lc * sizeof(uint16_t));
            }
            if (allow_fast_fp8 && fast_fp8 && (lc % 32 == 0) && rows >= 128) {
                kind = 1;
                fp8_out.resize((size_t)rows * (size_t)lc);
                su8_out.resize((size_t)rows * (size_t)(lc / 32));
                nemochonk_quantize_bf16_to_mxfp8_block32(sliced.data(), fp8_out.data(), su8_out.data(), rows, lc);
            } else {
                kind = 0;
                bf16_out = std::move(sliced);
            }
        }
    };

    uint8_t kind = 0;
    std::vector<uint16_t> bf16_h;
    std::vector<uint8_t> fp8_h, su8_h;
    std::vector<float> sf32_h;
    build_col_slice(col_start, local_cols, kind, bf16_h, fp8_h, su8_h, sf32_h);

    if (rank_cache_w) {
        fwrite(&kind, 1, 1, rank_cache_w);
        if (kind == 0) cache_write_blob(bf16_h.data(), bf16_h.size() * sizeof(uint16_t));
        else if (kind == 1) { cache_write_blob(fp8_h.data(), fp8_h.size()); cache_write_blob(su8_h.data(), su8_h.size()); }
        else { cache_write_blob(fp8_h.data(), fp8_h.size()); cache_write_blob(sf32_h.data(), sf32_h.size() * sizeof(float)); }
    }
    if (stream_to_peer) {
        int pcs = (peer_col_start >= 0) ? peer_col_start : col_start;
        int plc = (peer_local_cols > 0) ? peer_local_cols : local_cols;
        uint8_t pkind = 0;
        std::vector<uint16_t> pbf16;
        std::vector<uint8_t> pfp8, psu8;
        std::vector<float> psf32;
        build_col_slice(pcs, plc, pkind, pbf16, pfp8, psu8, psf32);
        tp_comm.ctrl.broadcast_bytes(&pkind, 1);
        if (pkind == 0) send_peer_blob(pbf16.data(), pbf16.size() * sizeof(uint16_t));
        else if (pkind == 1) { send_peer_blob(pfp8.data(), pfp8.size()); send_peer_blob(psu8.data(), psu8.size()); }
        else { send_peer_blob(pfp8.data(), pfp8.size()); send_peer_blob(psf32.data(), psf32.size() * sizeof(float)); }
    }

    if (kind == 0) {
        w.bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bf16_h.size() * sizeof(__nv_bfloat16)));
        nc_cuda_check(cudaMemcpy(w.bf16, bf16_h.data(), bf16_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_col_bf16");
    } else if (kind == 1) {
        w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(fp8_h.size()));
        w.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(su8_h.size()));
        nc_cuda_check(cudaMemcpy(w.fp8, fp8_h.data(), fp8_h.size(), cudaMemcpyHostToDevice), "upload_col_fp8");
        nc_cuda_check(cudaMemcpy(w.scale_u8, su8_h.data(), su8_h.size(), cudaMemcpyHostToDevice), "upload_col_su8");
    } else {
        w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(fp8_h.size()));
        w.scale_f32 = reinterpret_cast<float*>(gpu_alloc(sf32_h.size() * sizeof(float)));
        nc_cuda_check(cudaMemcpy(w.fp8, fp8_h.data(), fp8_h.size(), cudaMemcpyHostToDevice), "upload_col_fp8_f");
        nc_cuda_check(cudaMemcpy(w.scale_f32, sf32_h.data(), sf32_h.size() * sizeof(float), cudaMemcpyHostToDevice), "upload_col_sf32");
    }
    return w;
}

void NemoChonkModel::load(const std::string& model_path, int max_seq, int chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = NemoChonkConfig::load_from_dir(model_path);
    tp_plan = NemoChonkTpPlan::make(cfg, tp_size, tp_rank);
    NemoChonkTpPlan tp_plan_r1 = (tp_size > 1) ? NemoChonkTpPlan::make(cfg, tp_size, 1) : tp_plan;

    max_seq_len = max_seq;
    max_chunk = std::max(1, chunk);
    max_batch_tokens = max_chunk;
    max_slots = std::max(1, n_slots);
    max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    num_kv_blocks = max_blocks_per_seq * max_slots;
    num_snapshots = 0;

    if (tp_size > 1) {
        tp_comm.init(tp_size, tp_rank, tp_master);
        reap_profile_enabled = (tp_comm.ctrl.allreduce_or_u8(reap_profile_enabled ? 1u : 0u, tp_rank) != 0u);
        uint32_t mask_len = (tp_rank == 0) ? static_cast<uint32_t>(peer_owned_layers.size()) : 0u;
        uint8_t auto_flag = (tp_rank == 0 && auto_peer_cold_moe) ? 1u : 0u;
        if (tp_rank == 0) {
            tp_comm.ctrl.broadcast_bytes(&mask_len, sizeof(mask_len));
            tp_comm.ctrl.broadcast_bytes(&auto_flag, 1);
            if (mask_len > 0u) {
                std::vector<uint8_t> mb(mask_len, 0u);
                for (uint32_t i = 0; i < mask_len; ++i) mb[i] = peer_owned_layers[i] ? 1u : 0u;
                tp_comm.ctrl.broadcast_bytes(mb.data(), mb.size());
            }
        } else {
            tp_comm.ctrl.recv_bytes(&mask_len, sizeof(mask_len));
            tp_comm.ctrl.recv_bytes(&auto_flag, 1);
            auto_peer_cold_moe = (auto_flag != 0u);
            peer_owned_layers.assign(mask_len, false);
            if (mask_len > 0u) {
                std::vector<uint8_t> mb(mask_len, 0u);
                tp_comm.ctrl.recv_bytes(mb.data(), mb.size());
                for (uint32_t i = 0; i < mask_len; ++i) peer_owned_layers[i] = (mb[i] != 0u);
            }
        }
    }

    bool any_peer_owned = false;
    for (bool v : peer_owned_layers) {
        if (v) {
            any_peer_owned = true;
            break;
        }
    }
    int max_cold_pct = (expert_bank_layer_start >= 0) ? std::clamp(cold_moe_pct, 0, 100) : 0;
    if (expert_bank_layer_start < 0) {
        for (size_t b = 0; b < cfg.blocks.size(); ++b) {
            if (cfg.blocks[b].ffn != NemoChonkFfnType::MoE) continue;
            int bp = nemochonk_effective_layer_cold_moe_pct((int)b, cold_moe_pct, peer_owned_layers, auto_peer_cold_moe);
            if (bp > max_cold_pct) max_cold_pct = bp;
        }
    }
    cold_plan = NemoChonkColdMoePlan::make(
        tp_plan.e_count, max_cold_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
        cfg.moe.num_experts_per_tok);
    if (cold_plan.n_cold > 0 || any_peer_owned || reap_profile_enabled) {
        use_cuda_graph = false;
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
        size_t cold_ids_cap = (size_t)std::max(4, kMaxVerifyT) * (size_t)cfg.moe.num_experts_per_tok;
        size_t stage_slots = (size_t)std::max(1, cold_plan.n_dyn_slots);
        nc_cuda_check(cudaMallocHost(&h_cold_stage_pinned, stage_slots * cold_plan.aligned_expert_bytes), "cold_stage_pinned");
        nc_cuda_check(cudaMallocHost(&h_cold_ids_pinned, cold_ids_cap * sizeof(int32_t)), "cold_ids_pinned");
        nc_cuda_check(cudaMallocHost(&h_cold_slots_pinned, cold_ids_cap * sizeof(int32_t)), "cold_slots_pinned");
#ifdef WARPGRID_USE_IO_URING
        if (io_uring_queue_init(64, &cold_ring, 0) == 0) {
            cold_ring_ready = true;
        }
#endif
    }

    static constexpr uint64_t kCacheMagic = 0x4E43484B52433037ULL;
    auto fnv1a_mix = [](uint64_t h, const void* data, size_t len) -> uint64_t {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            h ^= (uint64_t)p[i];
            h *= 1099511628211ULL;
        }
        return h;
    };
    uint64_t model_fp = 14695981039346656037ULL;
    {
        for (const char* cfg_file : {"/params.json", "/config.json"}) {
            std::string pfile = model_path + cfg_file;
            if (FILE* pf = std::fopen(pfile.c_str(), "rb")) {
                char buf[4096];
                size_t nr = 0;
                while ((nr = std::fread(buf, 1, sizeof(buf), pf)) > 0) {
                    model_fp = fnv1a_mix(model_fp, buf, nr);
                }
                std::fclose(pf);
            }
        }
    }
    bool has_local_shards = false;
    std::vector<std::string> shard_names;
    {
        std::error_code ec;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(model_path, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string rel = entry.path().lexically_relative(model_path).generic_string();
            if (rel.size() >= 12 && rel.compare(rel.size() - 12, 12, ".safetensors") == 0) {
                has_local_shards = true;
                shard_names.push_back(rel);
            } else if (rel == "consolidated.safetensors.index.json" || rel == "model.safetensors.index.json") {
                shard_names.push_back(rel);
            }
        }
        std::sort(shard_names.begin(), shard_names.end());
        for (const auto& fn : shard_names) {
            std::filesystem::path fp = std::filesystem::path(model_path) / fn;
            uint64_t fsz = (uint64_t)std::filesystem::file_size(fp, ec);
            auto mt = std::filesystem::last_write_time(fp, ec).time_since_epoch().count();
            int64_t mti = (int64_t)mt;
            model_fp = fnv1a_mix(model_fp, fn.data(), fn.size());
            model_fp = fnv1a_mix(model_fp, &fsz, sizeof(fsz));
            model_fp = fnv1a_mix(model_fp, &mti, sizeof(mti));
        }
        if (!mtp_model_dir.empty()) {
            model_fp = fnv1a_mix(model_fp, mtp_model_dir.data(), mtp_model_dir.size());
            std::vector<std::string> mtp_shards;
            for (const auto& entry : std::filesystem::recursive_directory_iterator(mtp_model_dir, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                std::string rel = entry.path().lexically_relative(mtp_model_dir).generic_string();
                if ((rel.size() >= 12 && rel.compare(rel.size() - 12, 12, ".safetensors") == 0) ||
                    rel == "consolidated.safetensors.index.json" || rel == "model.safetensors.index.json") {
                    mtp_shards.push_back(rel);
                }
            }
            std::sort(mtp_shards.begin(), mtp_shards.end());
            for (const auto& fn : mtp_shards) {
                std::filesystem::path fp = std::filesystem::path(mtp_model_dir) / fn;
                uint64_t fsz = (uint64_t)std::filesystem::file_size(fp, ec);
                auto mt = std::filesystem::last_write_time(fp, ec).time_since_epoch().count();
                int64_t mti = (int64_t)mt;
                model_fp = fnv1a_mix(model_fp, fn.data(), fn.size());
                model_fp = fnv1a_mix(model_fp, &fsz, sizeof(fsz));
                model_fp = fnv1a_mix(model_fp, &mti, sizeof(mti));
            }
        }
    }
    if (tp_size == 2) {
        uint64_t peer_fp = 0;
        tp_comm.ctrl.exchange_peer(&model_fp, &peer_fp, sizeof(uint64_t), tp_rank);
        if (tp_rank != 0 && !has_local_shards) {
            model_fp = peer_fp;
        }
    }
    uint64_t cfg_words[8] = {
        (uint64_t)cfg.dim, (uint64_t)cfg.blocks.size(), (uint64_t)cfg.vocab_size,
        (uint64_t)cfg.moe.num_experts, (uint64_t)cfg.moe.num_experts_per_tok,
        (uint64_t)tp_rank, (uint64_t)tp_size,
        ((uint64_t)(fast_fp8 ? 1 : 0) << 16) ^ ((uint64_t)cold_moe_pct << 4) ^ (uint64_t)(draft_k > 0 ? 1 : 0) ^ (2ull << 24)
    };
    uint64_t cache_cfg_hash = fnv1a_mix(model_fp, cfg_words, sizeof(cfg_words));
    if (!eagle3_path.empty()) {
        cache_cfg_hash = fnv1a_mix(cache_cfg_hash, eagle3_path.data(), eagle3_path.size());
        std::error_code ec;
        auto sz = std::filesystem::file_size(eagle3_path, ec);
        if (!ec) cache_cfg_hash = fnv1a_mix(cache_cfg_hash, &sz, sizeof(sz));
        auto mt = std::filesystem::last_write_time(eagle3_path, ec);
        if (!ec) {
            auto ns = mt.time_since_epoch().count();
            cache_cfg_hash = fnv1a_mix(cache_cfg_hash, &ns, sizeof(ns));
        }
    }
    char hash_hex[20];
    std::snprintf(hash_hex, sizeof(hash_hex), "%016llx", (unsigned long long)cache_cfg_hash);
    std::string cache_path;
    std::string cache_tmp_path;
    if (!rank_cache_dir.empty() && expert_bank_layer_start < 0 && !any_peer_owned) {
        std::filesystem::create_directories(rank_cache_dir);
        cache_path = rank_cache_dir + "/rank" + std::to_string(tp_rank) +
                     "_" + std::string(hash_hex) + ".wgrc";
        cache_tmp_path = cache_path + ".tmp." + std::to_string((long)::getpid());
        rank_cache_r = std::fopen(cache_path.c_str(), "rb");
        if (rank_cache_r) {
            uint64_t hdr[2] = {0, 0};
            if (std::fread(hdr, sizeof(uint64_t), 2, rank_cache_r) != 2 ||
                hdr[0] != kCacheMagic || hdr[1] != cache_cfg_hash) {
                std::fclose(rank_cache_r);
                rank_cache_r = nullptr;
            }
        }
    }

    stream_to_peer = false;
    recv_from_peer = false;
    if (tp_size == 2) {
        uint8_t local_need = (tp_rank != 0 && !rank_cache_r && !has_local_shards) ? 1 : 0;
        uint8_t peer_need = 0;
        tp_comm.ctrl.exchange_peer(&local_need, &peer_need, 1, tp_rank);
        if (tp_rank == 0 && peer_need != 0) {
            stream_to_peer = true;
            if (rank_cache_r) {
                std::fclose(rank_cache_r);
                rank_cache_r = nullptr;
            }
        } else if (tp_rank != 0 && local_need != 0) {
            recv_from_peer = true;
        }
    }

    if (!rank_cache_r && !cache_tmp_path.empty()) {
        int rc_fd = ::open(cache_tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (rc_fd >= 0) {
            rank_cache_w = ::fdopen(rc_fd, "wb");
            if (!rank_cache_w) {
                ::close(rc_fd);
                ::unlink(cache_tmp_path.c_str());
            } else {
                uint64_t hdr[2] = {kCacheMagic, cache_cfg_hash};
                std::fwrite(hdr, sizeof(uint64_t), 2, rank_cache_w);
            }
        }
    }

    const bool use_st = (!rank_cache_r && !recv_from_peer);
    SafetensorsFile st;
    if (use_st) {
        st.open(model_path);
    }

    const auto st_has = [&](const std::string& k) { return st.has(k); };
    const NemoChonkKeyResolver kr = use_st ? NemoChonkKeyResolver::detect(st_has) : NemoChonkKeyResolver{};
    const std::string exl3_emb_base = use_st ? kr.embed_exl3_base(st_has) : std::string();
    if (!exl3_emb_base.empty()) {
        const auto& et = st.info(exl3_emb_base + ".trellis");
        const auto& es = st.info(exl3_emb_base + ".signs");
        if (et.shape.size() != 2 || es.shape.size() != 2 ||
            et.shape[0] <= 0 || et.shape[1] <= 0 || es.shape[0] <= 0 || es.shape[1] <= 0) {
            throw std::runtime_error("Expected 2D EXL3 embed_tokens trellis and signs");
        }
        const size_t n_rows = (size_t)et.shape[0];
        const size_t row_words = (size_t)et.shape[1];
        const size_t signs_elems = (size_t)es.shape[0] * (size_t)es.shape[1];
        const size_t min_signs = (((size_t)cfg.dim + 255u) / 256u) * 256u;
        if (signs_elems < min_signs ||
            et.nbytes != n_rows * row_words * sizeof(uint16_t) ||
            es.nbytes != signs_elems * sizeof(uint16_t)) {
            throw std::runtime_error("Invalid EXL3 embed_tokens trellis/signs shape or byte size");
        }
        std::vector<uint16_t> h_trellis(n_rows * row_words);
        std::vector<uint16_t> h_signs(signs_elems);
        st.read_into(exl3_emb_base + ".trellis", h_trellis.data(), h_trellis.size() * sizeof(uint16_t));
        st.read_into(exl3_emb_base + ".signs", h_signs.data(), h_signs.size() * sizeof(uint16_t));
        std::vector<uint16_t> h_emb(n_rows * (size_t)cfg.dim);
        exl3_decode_embedding_rows_bf16(h_trellis.data(), h_signs.data(), n_rows, (size_t)cfg.dim, row_words, h_emb.data());
        const uint64_t count = (uint64_t)h_emb.size();
        if (rank_cache_w) {
            fwrite(&count, sizeof(count), 1, rank_cache_w);
            cache_write_blob(h_emb.data(), h_emb.size() * sizeof(uint16_t));
        }
        if (stream_to_peer) {
            tp_comm.ctrl.broadcast_bytes(&count, sizeof(count));
            send_peer_blob(h_emb.data(), h_emb.size() * sizeof(uint16_t));
        }
        d_tok_embeddings = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(h_emb.size() * sizeof(__nv_bfloat16)));
        nc_cuda_check(cudaMemcpy(d_tok_embeddings, h_emb.data(), h_emb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_exl3_embed");
        has_exl3_weights = true;
    } else {
        std::string emb_name = use_st ? kr.embed_weight(st_has) : std::string();
        d_tok_embeddings = upload_bf16_from_tensor(st, emb_name);
    }
    d_final_read_logit = upload_f32_from_tensor(st, use_st ? kr.final_read_logit() : std::string());
    d_final_norm = upload_bf16_from_tensor(st, use_st ? kr.final_norm() : std::string());
    const std::string lm_head_base = use_st ? kr.lm_head_base(st_has) : std::string("output");
    lm_head = upload_linear_rows(
        st, lm_head_base, cfg.vocab_size, cfg.dim, tp_plan.vocab_start, tp_plan.vocab_local,
        nemochonk_should_quantize_lm_head(fast_fp8, tp_plan.vocab_local, cfg.dim),
        tp_plan_r1.vocab_start, tp_plan_r1.vocab_local);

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

    const int q_dim_r1 = tp_plan_r1.gdp_h_local * cfg.gdp.qk_head_dim;
    const int k_dim_r1 = tp_plan_r1.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const int v_dim_r1 = tp_plan_r1.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim;
    const int out_dim_r1 = tp_plan_r1.gdp_h_local * cfg.gdp.v_head_dim;
    const int q_row_start_r1 = tp_plan_r1.gdp_h_start * cfg.gdp.qk_head_dim;
    const int k_row_start_r1 = tp_plan_r1.gdp_h_start * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const int v_row_start_r1 = tp_plan_r1.gdp_h_start * cfg.gdp.num_householder * cfg.gdp.v_head_dim;
    const int out_row_start_r1 = tp_plan_r1.gdp_h_start * cfg.gdp.v_head_dim;

    const int dsa_q_dim_loc = tp_plan.dsa_h_local * cfg.head_dim;
    const int dsa_q_row_start = tp_plan.dsa_h_start * cfg.head_dim;
    const int dsa_q_dim_r1 = tp_plan_r1.dsa_h_local * cfg.head_dim;
    const int dsa_q_row_start_r1 = tp_plan_r1.dsa_h_start * cfg.head_dim;
    const int dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;

    auto sync_flag = [&](uint8_t local_val) -> uint8_t {
        uint8_t flag = local_val;
        if (use_st) {
            if (stream_to_peer) tp_comm.ctrl.broadcast_bytes(&flag, 1);
        } else if (recv_from_peer) {
            tp_comm.ctrl.recv_bytes(&flag, 1);
        } else if (rank_cache_r) {
            if (std::fread(&flag, 1, 1, rank_cache_r) != 1) throw std::runtime_error("rank_cache_r EOF");
        }
        if (rank_cache_w) std::fwrite(&flag, 1, 1, rank_cache_w);
        return flag;
    };

    const uint64_t exl3_kv_reserve_bytes =
        (1024ULL * 1024ULL * 1024ULL) +
        (uint64_t)std::max(1, max_slots) * (uint64_t)std::max(1, max_seq_len) *
            ((uint64_t)std::max(0, cfg.num_dsa_indexers) * (uint64_t)kNemoChonkIndexerRowBytes +
             (uint64_t)std::max(0, cfg.num_dsa_blocks) * (uint64_t)kNemoChonkKvRowBytes);
    bool exl3_skip_peer_owned = false;
    int exl3_skipped_peer_blocks = 0;
    uint64_t exl3_skipped_peer_bytes = 0;

    size_t next_cold_file_off = 0;
    auto load_routed_experts = [&](const SafetensorsFile& src_st,
                                   NemoChonkBlockWeights& target,
                                   const std::function<std::string(int, const char*)>& tname,
                                   int e_start_loc,
                                   int e_count_loc,
                                   int e_start_peer,
                                   int e_count_peer,
                                   const NemoChonkColdMoePlan& layer_cold,
                                   bool is_peer_owned = false,
                                   uint64_t remaining_moe_blocks = 1) {
        const bool is_exl3_exp = sync_flag((use_st && src_st.has(tname(e_start_loc, "w1.trellis"))) ? 1 : 0) != 0;
        if (is_exl3_exp) {
            const int D_lat = cfg.moe.expert_latent_dim;
            const size_t ec = (size_t)e_count_loc;
            std::vector<uint8_t> h_w1_bx2(ec, 0u), h_w2_bx2(ec, 0u);
            std::vector<uint32_t> h_inter(ec, 0u);
            auto read_exl3_meta = [&]() {
                for (int le = 0; le < e_count_loc; ++le) {
                    const int ge = e_start_loc + le;
                    const std::string w1_name = tname(ge, "w1.trellis");
                    const std::string w2_name = tname(ge, "w2.trellis");
                    const std::string w1_svh_name = tname(ge, "w1.svh");
                    const std::string w2_suh_name = tname(ge, "w2.suh");
                    const auto& m1 = src_st.info(w1_name);
                    const auto& m2 = src_st.info(w2_name);
                    if (m1.shape.size() != 3 || m2.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 expert trellis");
                    h_w1_bx2[(size_t)le] = (uint8_t)exl3_bits_x2_from_trellis_dim2(m1.shape[2], w1_name);
                    h_w2_bx2[(size_t)le] = (uint8_t)exl3_bits_x2_from_trellis_dim2(m2.shape[2], w2_name);
                    h_inter[(size_t)le] = exl3_validate_expert_hidden_dim(
                        m1.shape, m2.shape, src_st.info(w1_svh_name).shape, src_st.info(w2_suh_name).shape,
                        (uint32_t)D_lat, w1_name);
                }
            };

            bool metadata_loaded = false;
            Exl3MixedExpertLayout w1_layout{};
            Exl3MixedExpertLayout w2_layout{};
            if (expert_bank_layer_start < 0 && is_peer_owned) {
                uint64_t this_block_exl3_bytes = 0;
                bool local_skip = false;
                if (use_st) {
                    read_exl3_meta();
                    w1_layout = exl3_build_variable_expert_layout((uint32_t)D_lat, true, h_w1_bx2, h_inter);
                    w2_layout = exl3_build_variable_expert_layout((uint32_t)D_lat, false, h_w2_bx2, h_inter);
                    metadata_loaded = true;
                    const bool any_mixed_est = !w1_layout.is_uniform || !w2_layout.is_uniform;
                    this_block_exl3_bytes =
                        (uint64_t)w1_layout.total_bytes +
                        (uint64_t)w2_layout.total_bytes +
                        (ec * (uint64_t)D_lat * 2ULL +
                         (uint64_t)w1_layout.total_inter_elems +
                         (uint64_t)w2_layout.total_inter_elems) * sizeof(uint16_t) +
                        (any_mixed_est ? (ec * (1ULL + sizeof(uint64_t)) * 2ULL) : 0ULL) +
                        (!w1_layout.is_uniform_inter ? (ec * (sizeof(uint32_t) + sizeof(uint64_t))) : 0ULL);
                    if (!exl3_skip_peer_owned) {
                        size_t free_vram = 0;
                        size_t total_vram = 0;
                        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
                            const uint64_t rem_blocks = std::max<uint64_t>(1ULL, remaining_moe_blocks);
                            const uint64_t est_rem =
                                (this_block_exl3_bytes > UINT64_MAX / rem_blocks)
                                    ? UINT64_MAX
                                    : (this_block_exl3_bytes * rem_blocks);
                            if (should_skip_primary_exl3_layer(true, (uint64_t)free_vram, est_rem, exl3_kv_reserve_bytes)) {
                                exl3_skip_peer_owned = true;
                            }
                        }
                    }
                    local_skip = exl3_skip_peer_owned;
                }
                uint8_t skip_flag = local_skip ? 1u : 0u;
                if (tp_size > 1) {
                    if (tp_rank == 0) {
                        tp_comm.ctrl.broadcast_bytes(&skip_flag, 1);
                    } else {
                        tp_comm.ctrl.recv_bytes(&skip_flag, 1);
                    }
                }
                if (skip_flag != 0u) {
                    target.cold_plan = NemoChonkColdMoePlan{};
                    has_exl3_weights = true;
                    ++exl3_skipped_peer_blocks;
                    exl3_skipped_peer_bytes += this_block_exl3_bytes;
                    if (rank_cache_w) {
                        std::fclose(rank_cache_w);
                        rank_cache_w = nullptr;
                        if (!cache_tmp_path.empty()) {
                            std::error_code ec_rm;
                            std::filesystem::remove(cache_tmp_path, ec_rm);
                        }
                    }
                    return;
                }
            }

            if (layer_cold.n_cold > 0 && cold_moe_pct > 0) {
                throw std::runtime_error("NemoChonk EXL3 routed experts are resident and do not support --cold-moe-pct > 0");
            }
            target.cold_plan = NemoChonkColdMoePlan{};
            if (!metadata_loaded) {
                if (rank_cache_r) {
                    cache_read_blob(h_w1_bx2.data(), ec);
                    cache_read_blob(h_w2_bx2.data(), ec);
                    cache_read_blob(h_inter.data(), ec * sizeof(uint32_t));
                } else if (recv_from_peer) {
                    recv_peer_blob(h_w1_bx2.data(), ec);
                    recv_peer_blob(h_w2_bx2.data(), ec);
                    recv_peer_blob(h_inter.data(), ec * sizeof(uint32_t));
                } else {
                    read_exl3_meta();
                }
                w1_layout = exl3_build_variable_expert_layout((uint32_t)D_lat, true, h_w1_bx2, h_inter);
                w2_layout = exl3_build_variable_expert_layout((uint32_t)D_lat, false, h_w2_bx2, h_inter);
            }
            if (rank_cache_w) {
                cache_write_blob(h_w1_bx2.data(), ec);
                cache_write_blob(h_w2_bx2.data(), ec);
                cache_write_blob(h_inter.data(), ec * sizeof(uint32_t));
            }
            if (w1_layout.total_bytes == 0u || w2_layout.total_bytes == 0u) {
                throw std::runtime_error("Invalid EXL3 expert trellis dimensions");
            }

            const bool any_mixed = !w1_layout.is_uniform || !w2_layout.is_uniform;
            target.exp_max_inter = w1_layout.max_inter;
            target.exp_var_inter = !w1_layout.is_uniform_inter;
            target.exp_w1_mixed = any_mixed;
            target.exp_w2_mixed = any_mixed;
            target.exp_w1_bits = w1_layout.is_uniform ? w1_layout.uniform_bits_x2 : 0u;
            target.exp_w1_stride_bytes = w1_layout.uniform_stride_bytes;
            target.exp_w2_bits = w2_layout.is_uniform ? w2_layout.uniform_bits_x2 : 0u;
            target.exp_w2_stride_bytes = w2_layout.uniform_stride_bytes;

            std::vector<uint8_t> h_w1_t((size_t)w1_layout.total_bytes), h_w2_t((size_t)w2_layout.total_bytes);
            std::vector<uint16_t> h_w1_suh(ec * (size_t)D_lat), h_w1_svh((size_t)w1_layout.total_inter_elems);
            std::vector<uint16_t> h_w2_suh((size_t)w2_layout.total_inter_elems), h_w2_svh(ec * (size_t)D_lat);

            if (rank_cache_r) {
                cache_read_blob(h_w1_t.data(), h_w1_t.size());
                cache_read_blob(h_w1_suh.data(), h_w1_suh.size() * sizeof(uint16_t));
                cache_read_blob(h_w1_svh.data(), h_w1_svh.size() * sizeof(uint16_t));
                cache_read_blob(h_w2_t.data(), h_w2_t.size());
                cache_read_blob(h_w2_suh.data(), h_w2_suh.size() * sizeof(uint16_t));
                cache_read_blob(h_w2_svh.data(), h_w2_svh.size() * sizeof(uint16_t));
            } else if (recv_from_peer) {
                recv_peer_blob(h_w1_t.data(), h_w1_t.size());
                recv_peer_blob(h_w1_suh.data(), h_w1_suh.size() * sizeof(uint16_t));
                recv_peer_blob(h_w1_svh.data(), h_w1_svh.size() * sizeof(uint16_t));
                recv_peer_blob(h_w2_t.data(), h_w2_t.size());
                recv_peer_blob(h_w2_suh.data(), h_w2_suh.size() * sizeof(uint16_t));
                recv_peer_blob(h_w2_svh.data(), h_w2_svh.size() * sizeof(uint16_t));
            } else {
                for (int le = 0; le < e_count_loc; ++le) {
                    int ge = e_start_loc + le;
                    const uint32_t Ie = h_inter[(size_t)le];
                    const size_t w1_b = nemochonk_exl3_trellis_bytes_x2((int)Ie, D_lat, h_w1_bx2[(size_t)le]);
                    const size_t w2_b = nemochonk_exl3_trellis_bytes_x2(D_lat, (int)Ie, h_w2_bx2[(size_t)le]);
                    const size_t ioff = (size_t)w1_layout.inter_offsets[(size_t)le];
                    src_st.read_into(tname(ge, "w1.trellis"), h_w1_t.data() + (size_t)w1_layout.offsets[(size_t)le], w1_b);
                    src_st.read_into(tname(ge, "w1.suh"), h_w1_suh.data() + (size_t)le * (size_t)D_lat, (size_t)D_lat * sizeof(uint16_t));
                    src_st.read_into(tname(ge, "w1.svh"), h_w1_svh.data() + ioff, (size_t)Ie * sizeof(uint16_t));
                    src_st.read_into(tname(ge, "w2.trellis"), h_w2_t.data() + (size_t)w2_layout.offsets[(size_t)le], w2_b);
                    src_st.read_into(tname(ge, "w2.suh"), h_w2_suh.data() + ioff, (size_t)Ie * sizeof(uint16_t));
                    src_st.read_into(tname(ge, "w2.svh"), h_w2_svh.data() + (size_t)le * (size_t)D_lat, (size_t)D_lat * sizeof(uint16_t));
                }
            }
            if (rank_cache_w) {
                cache_write_blob(h_w1_t.data(), h_w1_t.size());
                cache_write_blob(h_w1_suh.data(), h_w1_suh.size() * sizeof(uint16_t));
                cache_write_blob(h_w1_svh.data(), h_w1_svh.size() * sizeof(uint16_t));
                cache_write_blob(h_w2_t.data(), h_w2_t.size());
                cache_write_blob(h_w2_suh.data(), h_w2_suh.size() * sizeof(uint16_t));
                cache_write_blob(h_w2_svh.data(), h_w2_svh.size() * sizeof(uint16_t));
            }
            target.exp_w1_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(h_w1_t.size()));
            target.exp_w1_suh = reinterpret_cast<uint16_t*>(gpu_alloc(h_w1_suh.size() * sizeof(uint16_t)));
            target.exp_w1_svh = reinterpret_cast<uint16_t*>(gpu_alloc(h_w1_svh.size() * sizeof(uint16_t)));
            target.exp_w2_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(h_w2_t.size()));
            target.exp_w2_suh = reinterpret_cast<uint16_t*>(gpu_alloc(h_w2_suh.size() * sizeof(uint16_t)));
            target.exp_w2_svh = reinterpret_cast<uint16_t*>(gpu_alloc(h_w2_svh.size() * sizeof(uint16_t)));
            nc_cuda_check(cudaMemcpy(target.exp_w1_trellis, h_w1_t.data(), h_w1_t.size(), cudaMemcpyHostToDevice), "exp_exl3_w1_t");
            nc_cuda_check(cudaMemcpy(target.exp_w1_suh, h_w1_suh.data(), h_w1_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_exl3_w1_suh");
            nc_cuda_check(cudaMemcpy(target.exp_w1_svh, h_w1_svh.data(), h_w1_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_exl3_w1_svh");
            nc_cuda_check(cudaMemcpy(target.exp_w2_trellis, h_w2_t.data(), h_w2_t.size(), cudaMemcpyHostToDevice), "exp_exl3_w2_t");
            nc_cuda_check(cudaMemcpy(target.exp_w2_suh, h_w2_suh.data(), h_w2_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_exl3_w2_suh");
            nc_cuda_check(cudaMemcpy(target.exp_w2_svh, h_w2_svh.data(), h_w2_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_exl3_w2_svh");

            if (target.exp_w1_mixed) {
                target.d_exp_w1_bits_x2 = reinterpret_cast<uint8_t*>(gpu_alloc(ec));
                target.d_exp_w1_offsets = reinterpret_cast<uint64_t*>(gpu_alloc(ec * sizeof(uint64_t)));
                nc_cuda_check(cudaMemcpy(target.d_exp_w1_bits_x2, h_w1_bx2.data(), ec, cudaMemcpyHostToDevice), "exp_exl3_w1_bx2");
                nc_cuda_check(cudaMemcpy(target.d_exp_w1_offsets, w1_layout.offsets.data(), ec * sizeof(uint64_t), cudaMemcpyHostToDevice), "exp_exl3_w1_off");
            }
            if (target.exp_w2_mixed) {
                target.d_exp_w2_bits_x2 = reinterpret_cast<uint8_t*>(gpu_alloc(ec));
                target.d_exp_w2_offsets = reinterpret_cast<uint64_t*>(gpu_alloc(ec * sizeof(uint64_t)));
                nc_cuda_check(cudaMemcpy(target.d_exp_w2_bits_x2, h_w2_bx2.data(), ec, cudaMemcpyHostToDevice), "exp_exl3_w2_bx2");
                nc_cuda_check(cudaMemcpy(target.d_exp_w2_offsets, w2_layout.offsets.data(), ec * sizeof(uint64_t), cudaMemcpyHostToDevice), "exp_exl3_w2_off");
            }
            if (target.exp_var_inter) {
                target.d_exp_inter = reinterpret_cast<uint32_t*>(gpu_alloc(ec * sizeof(uint32_t)));
                target.d_exp_inter_offsets = reinterpret_cast<uint64_t*>(gpu_alloc(ec * sizeof(uint64_t)));
                nc_cuda_check(cudaMemcpy(target.d_exp_inter, h_inter.data(), ec * sizeof(uint32_t), cudaMemcpyHostToDevice), "exp_exl3_inter");
                nc_cuda_check(cudaMemcpy(target.d_exp_inter_offsets, w1_layout.inter_offsets.data(), ec * sizeof(uint64_t), cudaMemcpyHostToDevice), "exp_exl3_ioff");
            }

            if (stream_to_peer) {
                const size_t pec = (size_t)e_count_peer;
                std::vector<uint8_t> p_w1_bx2(pec, 0u), p_w2_bx2(pec, 0u);
                std::vector<uint32_t> p_inter(pec, 0u);
                for (int le = 0; le < e_count_peer; ++le) {
                    const int ge = e_start_peer + le;
                    const std::string w1_name = tname(ge, "w1.trellis");
                    const std::string w2_name = tname(ge, "w2.trellis");
                    const std::string w1_svh_name = tname(ge, "w1.svh");
                    const std::string w2_suh_name = tname(ge, "w2.suh");
                    const auto& pm1 = src_st.info(w1_name);
                    const auto& pm2 = src_st.info(w2_name);
                    p_w1_bx2[(size_t)le] = (uint8_t)exl3_bits_x2_from_trellis_dim2(pm1.shape[2], w1_name);
                    p_w2_bx2[(size_t)le] = (uint8_t)exl3_bits_x2_from_trellis_dim2(pm2.shape[2], w2_name);
                    p_inter[(size_t)le] = exl3_validate_expert_hidden_dim(
                        pm1.shape, pm2.shape, src_st.info(w1_svh_name).shape, src_st.info(w2_suh_name).shape,
                        (uint32_t)D_lat, w1_name);
                }
                const auto pw1_layout = exl3_build_variable_expert_layout((uint32_t)D_lat, true, p_w1_bx2, p_inter);
                const auto pw2_layout = exl3_build_variable_expert_layout((uint32_t)D_lat, false, p_w2_bx2, p_inter);
                std::vector<uint8_t> p_w1_t((size_t)pw1_layout.total_bytes), p_w2_t((size_t)pw2_layout.total_bytes);
                std::vector<uint16_t> p_w1_suh(pec * (size_t)D_lat), p_w1_svh((size_t)pw1_layout.total_inter_elems);
                std::vector<uint16_t> p_w2_suh((size_t)pw2_layout.total_inter_elems), p_w2_svh(pec * (size_t)D_lat);
                for (int le = 0; le < e_count_peer; ++le) {
                    int ge = e_start_peer + le;
                    const uint32_t Ie = p_inter[(size_t)le];
                    const size_t w1_b = nemochonk_exl3_trellis_bytes_x2((int)Ie, D_lat, p_w1_bx2[(size_t)le]);
                    const size_t w2_b = nemochonk_exl3_trellis_bytes_x2(D_lat, (int)Ie, p_w2_bx2[(size_t)le]);
                    const size_t ioff = (size_t)pw1_layout.inter_offsets[(size_t)le];
                    src_st.read_into(tname(ge, "w1.trellis"), p_w1_t.data() + (size_t)pw1_layout.offsets[(size_t)le], w1_b);
                    src_st.read_into(tname(ge, "w1.suh"), p_w1_suh.data() + (size_t)le * (size_t)D_lat, (size_t)D_lat * sizeof(uint16_t));
                    src_st.read_into(tname(ge, "w1.svh"), p_w1_svh.data() + ioff, (size_t)Ie * sizeof(uint16_t));
                    src_st.read_into(tname(ge, "w2.trellis"), p_w2_t.data() + (size_t)pw2_layout.offsets[(size_t)le], w2_b);
                    src_st.read_into(tname(ge, "w2.suh"), p_w2_suh.data() + ioff, (size_t)Ie * sizeof(uint16_t));
                    src_st.read_into(tname(ge, "w2.svh"), p_w2_svh.data() + (size_t)le * (size_t)D_lat, (size_t)D_lat * sizeof(uint16_t));
                }
                send_peer_blob(p_w1_bx2.data(), pec);
                send_peer_blob(p_w2_bx2.data(), pec);
                send_peer_blob(p_inter.data(), pec * sizeof(uint32_t));
                send_peer_blob(p_w1_t.data(), p_w1_t.size());
                send_peer_blob(p_w1_suh.data(), p_w1_suh.size() * sizeof(uint16_t));
                send_peer_blob(p_w1_svh.data(), p_w1_svh.size() * sizeof(uint16_t));
                send_peer_blob(p_w2_t.data(), p_w2_t.size());
                send_peer_blob(p_w2_suh.data(), p_w2_suh.size() * sizeof(uint16_t));
                send_peer_blob(p_w2_svh.data(), p_w2_svh.size() * sizeof(uint16_t));
            }
            has_exl3_weights = true;
            return;
        }
        target.cold_plan = layer_cold;
        target.cold_file_base_offset = next_cold_file_off;
        if (layer_cold.n_cold > 0) {
            next_cold_file_off += (size_t)layer_cold.n_cold * layer_cold.aligned_expert_bytes;
        }
        const int vram_slots = layer_cold.n_hot + layer_cold.n_dyn_slots;
        target.exp_w1 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * layer_cold.w1_bytes));
        target.exp_w1_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * layer_cold.w1s_bytes));
        target.exp_w2 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * layer_cold.w2_bytes));
        target.exp_w2_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * layer_cold.w2s_bytes));

        if (layer_cold.n_dyn_slots > 0) {
            target.cold_cache.slot_expert.assign((size_t)layer_cold.n_dyn_slots, -1);
            target.cold_cache.slot_stamp.assign((size_t)layer_cold.n_dyn_slots, 0u);
        }

        std::vector<uint8_t> h_w1((size_t)layer_cold.n_hot * layer_cold.w1_bytes);
        std::vector<uint8_t> h_w1s((size_t)layer_cold.n_hot * layer_cold.w1s_bytes);
        std::vector<uint8_t> h_w2((size_t)layer_cold.n_hot * layer_cold.w2_bytes);
        std::vector<uint8_t> h_w2s((size_t)layer_cold.n_hot * layer_cold.w2s_bytes);

        if (rank_cache_r) {
            cache_read_blob(h_w1.data(), h_w1.size());
            cache_read_blob(h_w1s.data(), h_w1s.size());
            cache_read_blob(h_w2.data(), h_w2.size());
            cache_read_blob(h_w2s.data(), h_w2s.size());
        } else if (recv_from_peer) {
            recv_peer_blob(h_w1.data(), h_w1.size());
            recv_peer_blob(h_w1s.data(), h_w1s.size());
            recv_peer_blob(h_w2.data(), h_w2.size());
            recv_peer_blob(h_w2s.data(), h_w2s.size());
        } else {
            for (int le = 0; le < layer_cold.n_hot; ++le) {
                int ge = e_start_loc + le;
                src_st.read_into(tname(ge, "w1.weight"), h_w1.data() + (size_t)le * layer_cold.w1_bytes, layer_cold.w1_bytes);
                src_st.read_into(tname(ge, "w1.weight_scale"), h_w1s.data() + (size_t)le * layer_cold.w1s_bytes, layer_cold.w1s_bytes);
                src_st.read_into(tname(ge, "w2.weight"), h_w2.data() + (size_t)le * layer_cold.w2_bytes, layer_cold.w2_bytes);
                src_st.read_into(tname(ge, "w2.weight_scale"), h_w2s.data() + (size_t)le * layer_cold.w2s_bytes, layer_cold.w2s_bytes);
            }
        }
        if (rank_cache_w) {
            cache_write_blob(h_w1.data(), h_w1.size());
            cache_write_blob(h_w1s.data(), h_w1s.size());
            cache_write_blob(h_w2.data(), h_w2.size());
            cache_write_blob(h_w2s.data(), h_w2s.size());
        }
        nc_cuda_check(cudaMemcpy(target.exp_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice), "exp_w1");
        nc_cuda_check(cudaMemcpy(target.exp_w1_scale, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice), "exp_w1s");
        nc_cuda_check(cudaMemcpy(target.exp_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice), "exp_w2");
        nc_cuda_check(cudaMemcpy(target.exp_w2_scale, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice), "exp_w2s");

        const int peer_cold_pct = layer_cold.cold_pct;
        if (stream_to_peer) {
            NemoChonkColdMoePlan p_cold = NemoChonkColdMoePlan::make(
                e_count_peer, peer_cold_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                cfg.moe.num_experts_per_tok);
            std::vector<uint8_t> p_w1((size_t)p_cold.n_hot * p_cold.w1_bytes);
            std::vector<uint8_t> p_w1s((size_t)p_cold.n_hot * p_cold.w1s_bytes);
            std::vector<uint8_t> p_w2((size_t)p_cold.n_hot * p_cold.w2_bytes);
            std::vector<uint8_t> p_w2s((size_t)p_cold.n_hot * p_cold.w2s_bytes);
            for (int le = 0; le < p_cold.n_hot; ++le) {
                int ge = e_start_peer + le;
                src_st.read_into(tname(ge, "w1.weight"), p_w1.data() + (size_t)le * p_cold.w1_bytes, p_cold.w1_bytes);
                src_st.read_into(tname(ge, "w1.weight_scale"), p_w1s.data() + (size_t)le * p_cold.w1s_bytes, p_cold.w1s_bytes);
                src_st.read_into(tname(ge, "w2.weight"), p_w2.data() + (size_t)le * p_cold.w2_bytes, p_cold.w2_bytes);
                src_st.read_into(tname(ge, "w2.weight_scale"), p_w2s.data() + (size_t)le * p_cold.w2s_bytes, p_cold.w2s_bytes);
            }
            send_peer_blob(p_w1.data(), p_w1.size());
            send_peer_blob(p_w1s.data(), p_w1s.size());
            send_peer_blob(p_w2.data(), p_w2.size());
            send_peer_blob(p_w2s.data(), p_w2s.size());
        }

        for (int c = 0; c < layer_cold.n_cold; ++c) {
            if (rank_cache_r) {
                cache_read_blob(cold_stage_buf.data(), layer_cold.aligned_expert_bytes);
            } else if (recv_from_peer) {
                recv_peer_blob(cold_stage_buf.data(), layer_cold.aligned_expert_bytes);
            } else {
                int le = layer_cold.n_hot + c;
                int ge = e_start_loc + le;
                src_st.read_into(tname(ge, "w1.weight"), cold_stage_buf.data() + layer_cold.off_w1, layer_cold.w1_bytes);
                src_st.read_into(tname(ge, "w1.weight_scale"), cold_stage_buf.data() + layer_cold.off_w1s, layer_cold.w1s_bytes);
                src_st.read_into(tname(ge, "w2.weight"), cold_stage_buf.data() + layer_cold.off_w2, layer_cold.w2_bytes);
                src_st.read_into(tname(ge, "w2.weight_scale"), cold_stage_buf.data() + layer_cold.off_w2s, layer_cold.w2s_bytes);
            }
            if (rank_cache_w) {
                cache_write_blob(cold_stage_buf.data(), layer_cold.aligned_expert_bytes);
            }
            off_t file_off = (off_t)(target.cold_file_base_offset + (size_t)c * layer_cold.aligned_expert_bytes);
            pwrite_all(cold_fd, cold_stage_buf.data(), layer_cold.aligned_expert_bytes, file_off);
        }

        if (stream_to_peer && layer_cold.n_cold > 0) {
            NemoChonkColdMoePlan p_cold = NemoChonkColdMoePlan::make(
                e_count_peer, peer_cold_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                cfg.moe.num_experts_per_tok);
            std::vector<uint8_t> p_stage(p_cold.aligned_expert_bytes, 0);
            for (int c = 0; c < p_cold.n_cold; ++c) {
                int le = p_cold.n_hot + c;
                int ge = e_start_peer + le;
                src_st.read_into(tname(ge, "w1.weight"), p_stage.data() + p_cold.off_w1, p_cold.w1_bytes);
                src_st.read_into(tname(ge, "w1.weight_scale"), p_stage.data() + p_cold.off_w1s, p_cold.w1s_bytes);
                src_st.read_into(tname(ge, "w2.weight"), p_stage.data() + p_cold.off_w2, p_cold.w2_bytes);
                src_st.read_into(tname(ge, "w2.weight_scale"), p_stage.data() + p_cold.off_w2s, p_cold.w2s_bytes);
                send_peer_blob(p_stage.data(), p_cold.aligned_expert_bytes);
            }
        }
    };

    for (size_t b = 0; b < cfg.blocks.size(); ++b) {
        auto& bw = blocks[b];
        bw.spec = cfg.blocks[b];
        int ms = bw.spec.mixer_sublayer;
        int fs = bw.spec.ffn_sublayer;
        const std::string hf_lp = kr.is_hf ? kr.hf_layer_prefix(b) : std::string();
        if (expert_bank_layer_start >= 0) {
            if ((int)b >= expert_bank_layer_start && (int)b <= expert_bank_layer_end &&
                bw.spec.ffn == NemoChonkFfnType::MoE) {
                if (kr.is_hf) {
                    std::string epfx = hf_lp + ".ffn.experts.";
                    load_routed_experts(st, bw, [&](int ge, const char* sfx) {
                        return epfx + std::to_string(ge) + "." + sfx;
                    }, tp_plan.e_start, tp_plan.e_count, tp_plan_r1.e_start, tp_plan_r1.e_count, cold_plan);
                } else {
                    load_routed_experts(st, bw, [&](int ge, const char* sfx) {
                        return find_block_tensor(st, ms, fs, "experts." + std::to_string(ge) + "." + sfx);
                    }, tp_plan.e_start, tp_plan.e_count, tp_plan_r1.e_start, tp_plan_r1.e_count, cold_plan);
                }
            }
            continue;
        }

        auto req_t = [&](const std::string& suffix) -> std::string {
            return use_st ? require_block_tensor(st, ms, fs, suffix) : std::string();
        };

        if (kr.is_hf) {
            bw.attn_read_logit = upload_f32_from_tensor(st, hf_lp + ".attention_connection.reader.read_logit");
            bw.attn_write_logit = upload_f32_from_tensor(st, hf_lp + ".attention_connection.writer.write_logit");
            bw.attn_ret_logit = upload_f32_from_tensor(st, hf_lp + ".attention_connection.writer.retention_logit");
            bw.attn_norm = upload_bf16_from_tensor(st, hf_lp + ".attention_norm.weight");
        } else {
            bw.attn_read_logit = upload_f32_from_tensor(st, req_t("attention_connection.reader.read_logit"));
            bw.attn_write_logit = upload_f32_from_tensor(st, req_t("attention_connection.writer.write_logit"));
            bw.attn_ret_logit = upload_f32_from_tensor(st, req_t("attention_connection.writer.discount.retention_logit"));
            bw.attn_norm = upload_bf16_from_tensor(st, req_t("attention_norm.weight"));
        }

        const std::string attn_prefix = kr.attn_prefix(b, ms);
        const std::string wq_nm = kr.wq(attn_prefix);
        const std::string wk_nm = kr.wk(attn_prefix);
        const std::string wv_nm = kr.wv(attn_prefix);
        const std::string wo_nm = kr.wo(attn_prefix);
        const std::string wog_nm = kr.wo_gate(attn_prefix);
        const std::string wdec_nm = kr.w_decay(attn_prefix);
        const std::string wbet_nm = kr.w_beta(attn_prefix);
        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            bw.wq = upload_linear_rows(st, wq_nm, cfg.gdp.q_dim(), D, q_row_start, q_dim_loc, true, q_row_start_r1, q_dim_r1);
            bw.wk = upload_linear_rows(st, wk_nm, cfg.gdp.k_dim(), D, k_row_start, k_dim_loc, true, k_row_start_r1, k_dim_r1);
            bw.wv = upload_linear_rows(st, wv_nm, cfg.gdp.v_dim(), D, v_row_start, v_dim_loc, true, v_row_start_r1, v_dim_r1);
            bw.wo_gate = upload_linear_rows(st, wog_nm, cfg.gdp.out_dim(), D, out_row_start, out_dim_loc, true, out_row_start_r1, out_dim_r1);
            bw.wo = upload_linear_cols(st, wo_nm, D, cfg.gdp.out_dim(), out_row_start, out_dim_loc, true, out_row_start_r1, out_dim_r1);
            bw.w_decay = upload_linear_rows(st, wdec_nm, cfg.gdp.n_v_heads, D, tp_plan.gdp_h_start, tp_plan.gdp_h_local, false, tp_plan_r1.gdp_h_start, tp_plan_r1.gdp_h_local);
            bw.w_beta = upload_linear_rows(
                st, wbet_nm, cfg.gdp.n_v_heads * cfg.gdp.num_householder, D,
                tp_plan.gdp_h_start * cfg.gdp.num_householder, tp_plan.gdp_h_local * cfg.gdp.num_householder, false,
                tp_plan_r1.gdp_h_start * cfg.gdp.num_householder, tp_plan_r1.gdp_h_local * cfg.gdp.num_householder);
            if (use_st && st.has(attn_prefix + ".conv1d.weight")) {
                const std::string c1d = attn_prefix + ".conv1d.weight";
                const int k_off = cfg.gdp.q_dim();
                const int v_off = cfg.gdp.q_dim() + cfg.gdp.k_dim();
                bw.q_conv1d = upload_bf16_from_tensor(st, c1d, q_row_start, q_dim_loc, cfg.gdp.conv_kernel_size, q_row_start_r1, q_dim_r1);
                bw.k_conv1d = upload_bf16_from_tensor(st, c1d, k_off + k_row_start, k_dim_loc, cfg.gdp.conv_kernel_size, k_off + k_row_start_r1, k_dim_r1);
                bw.v_conv1d = upload_bf16_from_tensor(st, c1d, v_off + v_row_start, v_dim_loc, cfg.gdp.conv_kernel_size, v_off + v_row_start_r1, v_dim_r1);
            } else {
                bw.q_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".q_conv1d.weight", q_row_start, q_dim_loc, cfg.gdp.conv_kernel_size, q_row_start_r1, q_dim_r1);
                bw.k_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".k_conv1d.weight", k_row_start, k_dim_loc, cfg.gdp.conv_kernel_size, k_row_start_r1, k_dim_r1);
                bw.v_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".v_conv1d.weight", v_row_start, v_dim_loc, cfg.gdp.conv_kernel_size, v_row_start_r1, v_dim_r1);
            }
            bw.A_log = upload_f32_from_tensor(st, kr.a_log(attn_prefix), tp_plan.gdp_h_start, tp_plan.gdp_h_local, tp_plan_r1.gdp_h_start, tp_plan_r1.gdp_h_local);
            bw.dt_bias = upload_f32_from_tensor(st, kr.dt_bias(attn_prefix), tp_plan.gdp_h_start, tp_plan.gdp_h_local, tp_plan_r1.gdp_h_start, tp_plan_r1.gdp_h_local);
            bw.o_norm = upload_bf16_from_tensor(st, attn_prefix + ".o_norm.weight", out_row_start, out_dim_loc, 1, out_row_start_r1, out_dim_r1);
        } else {
            bw.wq = upload_linear_rows(st, wq_nm, cfg.n_heads * cfg.head_dim, D, dsa_q_row_start, dsa_q_dim_loc, true, dsa_q_row_start_r1, dsa_q_dim_r1);
            bw.wk = upload_linear_rows(st, wk_nm, dsa_kv_dim, D, 0, dsa_kv_dim);
            bw.wv = upload_linear_rows(st, wv_nm, dsa_kv_dim, D, 0, dsa_kv_dim);
            bw.wo = upload_linear_cols(st, wo_nm, D, cfg.n_heads * cfg.head_dim, dsa_q_row_start, dsa_q_dim_loc, true, dsa_q_row_start_r1, dsa_q_dim_r1);
            if (bw.spec.dsa_sharing == NemoChonkDsaSharing::Full) {
                std::string ip = kr.indexer_prefix(attn_prefix);
                bw.idx_q_norm_w = upload_bf16_from_tensor(st, ip + "q_input_norm.weight");
                bw.idx_q_norm_b = upload_bf16_from_tensor(st, ip + "q_input_norm.bias");
                bw.idx_wq_b = upload_linear_rows(st, ip + "wq_b", cfg.dsa.n_heads * cfg.dsa.head_dim, D, 0, cfg.dsa.n_heads * cfg.dsa.head_dim);
                bw.idx_wk = upload_linear_rows(st, ip + "wk", cfg.dsa.head_dim, D, 0, cfg.dsa.head_dim, false);
                bw.idx_weights_proj = upload_linear_rows(st, ip + "weights_proj", cfg.dsa.n_heads, D, 0, cfg.dsa.n_heads, false);
                bw.idx_k_norm_w = upload_bf16_from_tensor(st, ip + "k_norm.weight");
                bw.idx_k_norm_b = upload_bf16_from_tensor(st, ip + "k_norm.bias");
            }
        }

        if (bw.spec.ffn != NemoChonkFfnType::None) {
            if (kr.is_hf) {
                bw.ffn_read_logit = upload_f32_from_tensor(st, hf_lp + ".ffn_connection.reader.read_logit");
                bw.ffn_write_logit = upload_f32_from_tensor(st, hf_lp + ".ffn_connection.writer.write_logit");
                bw.ffn_ret_logit = upload_f32_from_tensor(st, hf_lp + ".ffn_connection.writer.retention_logit");
                bw.ffn_norm = upload_bf16_from_tensor(st, hf_lp + ".ffn_norm.weight");
            } else {
                bw.ffn_read_logit = upload_f32_from_tensor(st, req_t("ffn_connection.reader.read_logit"));
                bw.ffn_write_logit = upload_f32_from_tensor(st, req_t("ffn_connection.writer.write_logit"));
                bw.ffn_ret_logit = upload_f32_from_tensor(st, req_t("ffn_connection.writer.discount.retention_logit"));
                bw.ffn_norm = upload_bf16_from_tensor(st, req_t("ffn_norm.weight"));
            }
        }

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            std::string ffn_base;
            if (use_st) {
                if (kr.is_hf) {
                    ffn_base = hf_lp + ".ffn";
                } else {
                    std::string w1_base = find_block_linear_base(st, ms, fs, "ffn.ffn.w1");
                    if (w1_base.empty()) w1_base = require_block_linear_base(st, ms, fs, "feed_forward.w1");
                    ffn_base = w1_base.substr(0, w1_base.size() - std::strlen(".w1"));
                }
            }
            bw.dense_w1 = upload_linear_rows(st, ffn_base + ".w1", cfg.hidden_dim, D, tp_plan.dense_i_start, tp_plan.dense_i_local, true, tp_plan_r1.dense_i_start, tp_plan_r1.dense_i_local);
            bw.dense_w2 = upload_linear_cols(st, ffn_base + ".w2", D, cfg.hidden_dim, tp_plan.dense_i_start, tp_plan.dense_i_local, true, tp_plan_r1.dense_i_start, tp_plan_r1.dense_i_local);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            const bool blk_peer_owned = is_peer_owned_layer((int)b);
            const uint64_t blk_rem_moe = (uint64_t)std::max(1, cfg.num_moe_blocks - bw.spec.moe_idx);
            const int blk_cold_pct = nemochonk_effective_layer_cold_moe_pct(
                (int)b, cold_moe_pct, peer_owned_layers, auto_peer_cold_moe);
            const NemoChonkColdMoePlan blk_cold = NemoChonkColdMoePlan::make(
                tp_plan.e_count, blk_cold_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                cfg.moe.num_experts_per_tok);
            if (kr.is_hf) {
                std::string fp = hf_lp + ".ffn";
                bw.sc_read_logit = upload_f32_from_tensor(st, fp + ".shortcut_moe_reader.read_logit");
                bw.sc_norm = upload_bf16_from_tensor(st, fp + ".shortcut_moe_pre_norm.weight");
                bw.gate_w = upload_bf16_from_tensor(st, fp + ".gate.weight");
                if (sync_flag((use_st && st.has(fp + ".router_biases")) ? 1 : 0)) {
                    bw.router_biases = upload_f32_from_tensor(st, fp + ".router_biases");
                }
                bw.down_proj = upload_linear_rows(st, fp + ".routed_expert_down_proj", cfg.moe.expert_latent_dim, D, 0, cfg.moe.expert_latent_dim);
                bw.routed_norm = upload_bf16_from_tensor(st, fp + ".routed_expert_norm.weight");
                bw.up_proj = upload_linear_rows(st, fp + ".routed_expert_up_proj", D, cfg.moe.expert_latent_dim, 0, D);
                bw.shared_w1 = upload_linear_rows(
                    st, fp + ".shared_w1", cfg.moe.expert_hidden_dim, D, tp_plan.shared_i_start, tp_plan.shared_i_local,
                    true, tp_plan_r1.shared_i_start, tp_plan_r1.shared_i_local);
                bw.shared_w2 = upload_linear_cols(
                    st, fp + ".shared_w2", D, cfg.moe.expert_hidden_dim, tp_plan.shared_i_start, tp_plan.shared_i_local,
                    true, tp_plan_r1.shared_i_start, tp_plan_r1.shared_i_local);
                std::string epfx = fp + ".experts.";
                load_routed_experts(st, bw, [&](int ge, const char* sfx) {
                    return epfx + std::to_string(ge) + "." + sfx;
                }, tp_plan.e_start, tp_plan.e_count, tp_plan_r1.e_start, tp_plan_r1.e_count, blk_cold, blk_peer_owned, blk_rem_moe);
            } else {
                std::string sc_r;
                if (use_st) {
                    sc_r = find_block_tensor(st, ms, fs, "shortcut_moe_reader.read_logit");
                    if (sc_r.empty()) sc_r = require_block_tensor(st, ms, fs, "shortcut_moe_connection.reader.read_logit");
                }
                bw.sc_read_logit = upload_f32_from_tensor(st, sc_r);
                bw.sc_norm = upload_bf16_from_tensor(st, req_t("shortcut_moe_pre_norm.weight"));
                bw.gate_w = upload_bf16_from_tensor(st, req_t("gate.weight"));
                std::string rb = use_st ? find_block_tensor(st, ms, fs, "router_biases") : std::string();
                if (sync_flag(rb.empty() ? 0 : 1)) {
                    bw.router_biases = upload_f32_from_tensor(st, rb);
                }

                std::string dp_base = use_st ? require_block_linear_base(st, ms, fs, "routed_expert_down_proj") : std::string();
                bw.down_proj = upload_linear_rows(st, dp_base, cfg.moe.expert_latent_dim, D, 0, cfg.moe.expert_latent_dim);
                bw.routed_norm = upload_bf16_from_tensor(st, req_t("routed_expert_norm.weight"));
                std::string up_base = use_st ? require_block_linear_base(st, ms, fs, "routed_expert_up_proj") : std::string();
                bw.up_proj = upload_linear_rows(st, up_base, D, cfg.moe.expert_latent_dim, 0, D);

                std::string sw1_base = use_st ? require_block_linear_base(st, ms, fs, "shared_experts.w1") : std::string();
                std::string sw2_base = use_st ? require_block_linear_base(st, ms, fs, "shared_experts.w2") : std::string();
                bw.shared_w1 = upload_linear_rows(
                    st, sw1_base, cfg.moe.expert_hidden_dim, D, tp_plan.shared_i_start, tp_plan.shared_i_local,
                    true, tp_plan_r1.shared_i_start, tp_plan_r1.shared_i_local);
                bw.shared_w2 = upload_linear_cols(
                    st, sw2_base, D, cfg.moe.expert_hidden_dim, tp_plan.shared_i_start, tp_plan.shared_i_local,
                    true, tp_plan_r1.shared_i_start, tp_plan_r1.shared_i_local);

                load_routed_experts(st, bw, [&](int ge, const char* sfx) {
                    return find_block_tensor(st, ms, fs, "experts." + std::to_string(ge) + "." + sfx);
                }, tp_plan.e_start, tp_plan.e_count, tp_plan_r1.e_start, tp_plan_r1.e_count, blk_cold, blk_peer_owned, blk_rem_moe);
            }
        }
    }
    has_skipped_peer_exl3_layers = (exl3_skipped_peer_blocks > 0);
    if (exl3_skipped_peer_blocks > 0) {
        std::fprintf(
            stderr,
            "[nemochonk] ExpertPool EXL3: skipped VRAM allocation for %d peer-owned MoE blocks (saving %.2f GiB)\n",
            exl3_skipped_peer_blocks,
            static_cast<double>(exl3_skipped_peer_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    uint8_t want_df2_k = 0;
    if (!dflash2_dir.empty()) {
        df2.use_cuda_graph = use_cuda_graph;
        df2.load(
            dflash2_dir,
            d_tok_embeddings,
            lm_head.bf16,
            lm_head.fp8,
            lm_head.scale_f32,
            lm_head.scale_u8,
            cfg.vocab_size,
            tp_plan.vocab_local,
            D,
            max_seq_len,
            cublas,
            stream,
            max_chunk,
            max_slots,
            lm_head.exl3_trellis,
            lm_head.exl3_suh,
            lm_head.exl3_svh,
            lm_head.exl3_bits,
            lm_head.exl3_n_major,
            tp_size,
            tp_rank,
            tp_plan.vocab_start,
            draft_nvfp4,
            (tp_size > 1) ? std::function<void(__nv_bfloat16*, size_t, cudaStream_t)>(
                [this](__nv_bfloat16* buf, size_t count, cudaStream_t) { allreduce_bf16(buf, count); }) : nullptr,
            (tp_size > 1) ? std::function<void(const float*, float*, size_t, cudaStream_t)>(
                [this](const float* send_buf, float* recv_buf, size_t count, cudaStream_t st) {
                    tp_comm.allgather_f32(send_buf, recv_buf, count, st);
                }) : nullptr);
        draft_k = (draft_k > 0) ? std::min(draft_k, std::min(df2.cfg.block_size - 1, kMaxVerifyT - 1))
                                : std::min(3, std::min(df2.cfg.block_size - 1, kMaxVerifyT - 1));
        want_df2_k = (uint8_t)std::max(1, draft_k);
    }
    uint8_t synced_df2_k = want_df2_k;
    if (nemochonk_dflash2_needs_tp_ctrl_sync(tp_size)) {
        if (tp_rank == 0) tp_comm.ctrl.broadcast_bytes(&synced_df2_k, 1);
        else tp_comm.ctrl.recv_bytes(&synced_df2_k, 1);
    }
    if (tp_size > 1 && (synced_df2_k != 0) != df2.loaded) {
        throw std::runtime_error("NemoChonk TP DFlash2 mismatch: all TP ranks must pass --dflash2 <dir>");
    }
    df2_cluster_enabled = (synced_df2_k != 0);
    if (df2_cluster_enabled) {
        draft_k = (int)synced_df2_k;
    }

    SafetensorsFile mtp_st;
    bool use_ext_mtp_st = false;
    if (!df2_cluster_enabled && use_st && draft_k > 0 && !NemoChonkKeyResolver::has_mtp_weights(st_has) && !mtp_model_dir.empty()) {
        mtp_st.open(mtp_model_dir);
        const auto mtp_st_has = [&](const std::string& k) { return mtp_st.has(k); };
        if (NemoChonkKeyResolver::has_mtp_weights(mtp_st_has)) {
            use_ext_mtp_st = true;
            if (!cfg.mtp.enabled) {
                cfg.mtp.enabled = true;
                cfg.mtp.dsa_topk = cfg.dsa.topk;
                cfg.mtp.dsa_n_heads = cfg.dsa.n_heads;
                cfg.mtp.dsa_head_dim = cfg.dsa.head_dim;
                cfg.mtp.dsa_norm_eps = cfg.dsa.norm_eps;
            }
        }
    }
    const SafetensorsFile& mst = use_ext_mtp_st ? mtp_st : st;
    const auto mst_has = [&](const std::string& k) { return mst.has(k); };
    const bool mtp_is_hf = use_st && NemoChonkKeyResolver::mtp_is_hf(mst_has);
    uint8_t want_mtp = (!df2_cluster_enabled && use_st && cfg.mtp.enabled && draft_k > 0 && NemoChonkKeyResolver::has_mtp_weights(mst_has)) ? 1 : 0;
    if (sync_flag(want_mtp)) {
        if (!cfg.mtp.enabled) {
            cfg.mtp.enabled = true;
            cfg.mtp.dsa_topk = cfg.dsa.topk;
            cfg.mtp.dsa_n_heads = cfg.dsa.n_heads;
            cfg.mtp.dsa_head_dim = cfg.dsa.head_dim;
            cfg.mtp.dsa_norm_eps = cfg.dsa.norm_eps;
        }
        mtp.loaded = true;
        draft_k = std::min(draft_k, kMaxVerifyT - 1);
        NemoChonkEagle3Overlay e3_ov;
        if (use_st && !eagle3_path.empty()) {
            e3_ov.open(eagle3_path);
            fprintf(stderr, "[warpgrid] NemoChonk CUDA EAGLE3 overlay: %s\n", eagle3_path.c_str());
        }
        auto up_mtp_bf16 = [&](const std::string& ov_key, const std::string& base_key) {
            if (!use_st) return upload_bf16_from_tensor(mst, base_key);
            std::string k;
            const SafetensorsFile* src = e3_ov.resolve_tensor(mst, ov_key, base_key, k);
            return upload_bf16_from_tensor(*src, k);
        };
        auto up_mtp_rows = [&](const std::string& ov_base, const std::string& base_name,
                               int rows, int cols, int rs, int rc, bool allow_fp8 = true, int rs1 = -1, int rc1 = -1) {
            if (!use_st) return upload_linear_rows(mst, base_name, rows, cols, rs, rc, allow_fp8, rs1, rc1);
            std::string b;
            const SafetensorsFile* src = e3_ov.resolve_linear(mst, ov_base, base_name, b);
            return upload_linear_rows(*src, b, rows, cols, rs, rc, allow_fp8, rs1, rc1);
        };
        auto up_mtp_cols = [&](const std::string& ov_base, const std::string& base_name,
                               int rows, int cols, int cs, int cc, bool allow_fp8 = true, int cs1 = -1, int cc1 = -1) {
            if (!use_st) return upload_linear_cols(mst, base_name, rows, cols, cs, cc, allow_fp8, cs1, cc1);
            std::string b;
            const SafetensorsFile* src = e3_ov.resolve_linear(mst, ov_base, base_name, b);
            return upload_linear_cols(*src, b, rows, cols, cs, cc, allow_fp8, cs1, cc1);
        };

        mtp.norm_e = up_mtp_bf16("mtp_norm_e.weight", mtp_is_hf ? "mtp.pre_fc_norm_embedding.weight" : "mtp_norm_e.weight");
        mtp.norm_h = up_mtp_bf16("mtp_norm_h.weight", mtp_is_hf ? "mtp.pre_fc_norm_hidden.weight" : "mtp_norm_h.weight");
        mtp.norm_out = up_mtp_bf16("mtp_norm.weight", mtp_is_hf ? "mtp.norm.weight" : "mtp_norm.weight");
        mtp.mtp_linear = up_mtp_rows("mtp_linear", mtp_is_hf ? "mtp.fc" : "mtp_linear", D, 2 * D, 0, D);

        const SafetensorsFile* tap_st = nullptr;
        uint8_t want_3tap = (use_st && e3_ov.has_3tap(mst, tap_st)) ? 1 : 0;
        if (sync_flag(want_3tap)) {
            if (use_st) {
                NemoChonkEagle3Overlay::validate_3tap_shape(*tap_st, D);
            }
            mtp.fc_3tap = upload_linear_rows(use_st ? *tap_st : mst, "mtp_fc_3tap", D, 3 * D, 0, D);
            mtp.has_3tap = true;
            if (tp_rank == 0) {
                fprintf(stderr, "[warpgrid] NemoChonk CUDA EAGLE3 3-Tap loaded: mtp_fc_3tap [%d x %d] (blocks {%d, %d, final})\n",
                        D, 3 * D, kNemoChonkEagle3TapBlock0, kNemoChonkEagle3TapBlock1);
            }
        }

        auto& ml = mtp.layer;
        ml.spec.mixer = NemoChonkMixerType::DSA;
        ml.spec.dsa_sharing = NemoChonkDsaSharing::Full;
        ml.spec.ffn = NemoChonkFfnType::MoE;
        ml.spec.moe_idx = cfg.num_moe_blocks;

        std::string mp = mtp_is_hf ? "mtp.layers.0" : "mtp_layers.0";
        ml.attn_norm = up_mtp_bf16("mtp_layers.0.attention_norm.weight", mp + ".attention_norm.weight");
        std::string ap = mtp_is_hf ? (mp + ".mixer") : (mp + ".attention");
        ml.wq = up_mtp_rows("mtp_layers.0.attention.wq", mtp_is_hf ? (ap + ".q_proj") : (ap + ".wq"), cfg.n_heads * cfg.head_dim, D, dsa_q_row_start, dsa_q_dim_loc, true, dsa_q_row_start_r1, dsa_q_dim_r1);
        ml.wk = up_mtp_rows("mtp_layers.0.attention.wk", mtp_is_hf ? (ap + ".k_proj") : (ap + ".wk"), dsa_kv_dim, D, 0, dsa_kv_dim);
        ml.wv = up_mtp_rows("mtp_layers.0.attention.wv", mtp_is_hf ? (ap + ".v_proj") : (ap + ".wv"), dsa_kv_dim, D, 0, dsa_kv_dim);
        ml.wo = up_mtp_cols("mtp_layers.0.attention.wo", mtp_is_hf ? (ap + ".o_proj") : (ap + ".wo"), D, cfg.n_heads * cfg.head_dim, dsa_q_row_start, dsa_q_dim_loc, true, dsa_q_row_start_r1, dsa_q_dim_r1);

        std::string ip = mtp_is_hf ? (ap + ".indexer_") : (ap + ".indexer.");
        ml.idx_q_norm_w = up_mtp_bf16("mtp_layers.0.attention.indexer.q_input_norm.weight", ip + "q_input_norm.weight");
        ml.idx_q_norm_b = up_mtp_bf16("mtp_layers.0.attention.indexer.q_input_norm.bias", ip + "q_input_norm.bias");
        ml.idx_wq_b = up_mtp_rows("mtp_layers.0.attention.indexer.wq_b", ip + "wq_b", cfg.mtp.dsa_n_heads * cfg.mtp.dsa_head_dim, D, 0, cfg.mtp.dsa_n_heads * cfg.mtp.dsa_head_dim);
        ml.idx_wk = up_mtp_rows("mtp_layers.0.attention.indexer.wk", ip + "wk", cfg.mtp.dsa_head_dim, D, 0, cfg.mtp.dsa_head_dim, false);
        ml.idx_weights_proj = up_mtp_rows("mtp_layers.0.attention.indexer.weights_proj", ip + "weights_proj", cfg.mtp.dsa_n_heads, D, 0, cfg.mtp.dsa_n_heads, false);
        ml.idx_k_norm_w = up_mtp_bf16("mtp_layers.0.attention.indexer.k_norm.weight", ip + "k_norm.weight");
        ml.idx_k_norm_b = up_mtp_bf16("mtp_layers.0.attention.indexer.k_norm.bias", ip + "k_norm.bias");

        ml.ffn_norm = up_mtp_bf16("mtp_layers.0.ffn_norm.weight", mp + ".ffn_norm.weight");
        std::string mfp = mtp_is_hf ? (mp + ".ffn") : mp;
        if (sync_flag((use_st && ((e3_ov.active() && e3_ov.st.has("mtp_layers.0.shortcut_moe_pre_norm.weight")) || mst.has(mfp + ".shortcut_moe_pre_norm.weight"))) ? 1 : 0)) {
            ml.sc_norm = up_mtp_bf16("mtp_layers.0.shortcut_moe_pre_norm.weight", mfp + ".shortcut_moe_pre_norm.weight");
        }
        ml.gate_w = up_mtp_bf16("mtp_layers.0.gate.weight", mfp + ".gate.weight");
        if (sync_flag((use_st && mst.has(mfp + ".router_biases")) ? 1 : 0)) {
            ml.router_biases = upload_f32_from_tensor(mst, mfp + ".router_biases");
        }
        ml.down_proj = up_mtp_rows("mtp_layers.0.routed_expert_down_proj", mfp + ".routed_expert_down_proj", cfg.moe.expert_latent_dim, D, 0, cfg.moe.expert_latent_dim);
        ml.routed_norm = up_mtp_bf16("mtp_layers.0.routed_expert_norm.weight", mfp + ".routed_expert_norm.weight");
        ml.up_proj = up_mtp_rows("mtp_layers.0.routed_expert_up_proj", mfp + ".routed_expert_up_proj", D, cfg.moe.expert_latent_dim, 0, D);
        ml.shared_w1 = up_mtp_rows("mtp_layers.0.shared_experts.w1", mtp_is_hf ? (mfp + ".shared_w1") : (mfp + ".shared_experts.w1"), cfg.moe.expert_hidden_dim, D, tp_plan.shared_i_start, tp_plan.shared_i_local, true, tp_plan_r1.shared_i_start, tp_plan_r1.shared_i_local);
        ml.shared_w2 = up_mtp_cols("mtp_layers.0.shared_experts.w2", mtp_is_hf ? (mfp + ".shared_w2") : (mfp + ".shared_experts.w2"), D, cfg.moe.expert_hidden_dim, tp_plan.shared_i_start, tp_plan.shared_i_local, true, tp_plan_r1.shared_i_start, tp_plan_r1.shared_i_local);

        int32_t mtp_nexp = cfg.moe.num_experts;
        if (use_st) {
            std::string gate_key;
            const SafetensorsFile* gate_src = e3_ov.resolve_tensor(mst, "mtp_layers.0.gate.weight", mfp + ".gate.weight", gate_key);
            const auto& gm = gate_src->info(gate_key);
            if (!gm.shape.empty() && gm.shape[0] > 0) mtp_nexp = (int32_t)gm.shape[0];
            if (stream_to_peer) send_peer_blob(&mtp_nexp, sizeof(mtp_nexp));
        } else if (recv_from_peer) {
            recv_peer_blob(&mtp_nexp, sizeof(mtp_nexp));
        } else if (rank_cache_r) {
            cache_read_blob(&mtp_nexp, sizeof(mtp_nexp));
        }
        if (rank_cache_w) cache_write_blob(&mtp_nexp, sizeof(mtp_nexp));

        const auto mtp_ep = nemochonk_mtp_expert_plan(mtp_nexp, cfg.moe.num_experts, tp_size, tp_rank);
        const auto mtp_ep_r1 = nemochonk_mtp_expert_plan(mtp_nexp, cfg.moe.num_experts, tp_size, (tp_size > 1) ? 1 : 0);
        mtp.num_experts = mtp_ep.num_experts;
        mtp.e_start = mtp_ep.e_start;
        mtp.e_count = mtp_ep.e_count;
        const NemoChonkColdMoePlan mtp_cold_plan = NemoChonkColdMoePlan::make(
            mtp.e_count, 0, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, cfg.moe.num_experts_per_tok);

        load_routed_experts(mst, ml, [&](int ge, const char* sfx) {
            return mfp + ".experts." + std::to_string(ge) + "." + sfx;
        }, mtp.e_start, mtp.e_count, mtp_ep_r1.e_start, mtp_ep_r1.e_count, mtp_cold_plan);

        if (draft_nvfp4) {
            maybe_quantize_mtp_nvfp4(mtp.mtp_linear);
            if (mtp.has_3tap) maybe_quantize_mtp_nvfp4(mtp.fc_3tap);
            maybe_quantize_mtp_nvfp4(ml.wq);
            maybe_quantize_mtp_nvfp4(ml.wo);
            maybe_quantize_mtp_nvfp4(ml.shared_w1);
            maybe_quantize_mtp_nvfp4(ml.shared_w2);
            maybe_quantize_mtp_nvfp4(ml.down_proj);
            maybe_quantize_mtp_nvfp4(ml.up_proj);
            nc_cuda_check(cudaStreamSynchronize(stream), "mtp_nvfp4_sync");
        }

        if (tp_size == 1 && use_st) {
            const int dv = nemochonk_resolve_mtp_draft_vocab(cfg.vocab_size, mtp_draft_vocab);
            if (dv > 0) {
                auto ids = nemochonk_build_mtp_shortlist_ids(cfg.vocab_size, dv);
                auto& dh = mtp.draft_head;
                dh.rows = dv;
                dh.cols = D;
                dh.is_identity = nemochonk_is_identity_shortlist(ids);
                if (!dh.is_identity) {
                    dh.d_row_to_vocab = reinterpret_cast<int32_t*>(gpu_alloc((size_t)dv * sizeof(int32_t)));
                    nc_cuda_check(cudaMemcpy(dh.d_row_to_vocab, ids.data(), (size_t)dv * sizeof(int32_t), cudaMemcpyHostToDevice), "mtp_dh_ids");
                }
                const std::string lm_base = (st.has("output.weight") || st.has("output.trellis")) ? "output" : "lm_head";
                if (lm_head.is_exl3() && dh.is_identity) {
                    const uint32_t bx2 = lm_head.exl3_bits;
                    const size_t tile_bytes = (size_t)exl3_tile_bytes(bx2);
                    const size_t tk_cnt = (size_t)(D / 16);
                    const size_t hot_n_tiles = (size_t)(dv / 16);
                    const size_t full_n_tiles = (size_t)(cfg.vocab_size / 16);
                    dh.exl3_hot = NemoChonkLinearWeight{};
                    dh.exl3_hot.rows = dv;
                    dh.exl3_hot.cols = D;
                    dh.exl3_hot.exl3_bits = bx2;
                    dh.exl3_hot.exl3_n_major = lm_head.exl3_n_major;
                    dh.exl3_hot.exl3_suh = lm_head.exl3_suh;
                    dh.exl3_hot.exl3_svh = reinterpret_cast<uint16_t*>(gpu_alloc((size_t)dv * sizeof(uint16_t)));
                    nc_cuda_check(cudaMemcpy(dh.exl3_hot.exl3_svh, lm_head.exl3_svh, (size_t)dv * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "mtp_dh_svh");
                    const size_t hot_bytes = tk_cnt * hot_n_tiles * tile_bytes;
                    dh.exl3_hot.exl3_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(hot_bytes));
                    if (lm_head.exl3_n_major) {
                        nc_cuda_check(cudaMemcpy(dh.exl3_hot.exl3_trellis, lm_head.exl3_trellis, hot_bytes, cudaMemcpyDeviceToDevice), "mtp_dh_tnm");
                    } else {
                        const size_t hot_row_b = hot_n_tiles * tile_bytes;
                        const size_t full_row_b = full_n_tiles * tile_bytes;
                        nc_cuda_check(cudaMemcpy2D(
                            dh.exl3_hot.exl3_trellis, hot_row_b,
                            lm_head.exl3_trellis, full_row_b,
                            hot_row_b, tk_cnt, cudaMemcpyDeviceToDevice), "mtp_dh_t2d");
                    }
                    fprintf(stderr, "[warpgrid] NemoChonk CUDA MTP draft shortlist LM head: %d / %d rows (EXL3, %.1f MB)\n",
                            dv, cfg.vocab_size, static_cast<double>(hot_bytes) / (1024.0 * 1024.0));
                } else if (st.has(lm_base + ".weight")) {
                    std::vector<uint8_t> h_q4;
                    std::vector<uint16_t> h_sc;
                    if (nemochonk_build_q4_draft_head_host(st, lm_base, D, ids, dh.is_identity, h_q4, h_sc)) {
                        const size_t q4_bytes = h_q4.size();
                        const size_t sc_bytes = h_sc.size() * sizeof(uint16_t);
                        dh.d_q4_w = reinterpret_cast<uint8_t*>(gpu_alloc(q4_bytes));
                        dh.d_q4_sc = reinterpret_cast<uint16_t*>(gpu_alloc(sc_bytes));
                        nc_cuda_check(cudaMemcpy(dh.d_q4_w, h_q4.data(), q4_bytes, cudaMemcpyHostToDevice), "mtp_dh_q4");
                        nc_cuda_check(cudaMemcpy(dh.d_q4_sc, h_sc.data(), sc_bytes, cudaMemcpyHostToDevice), "mtp_dh_sc");
                        fprintf(stderr, "[warpgrid] NemoChonk CUDA MTP draft shortlist LM head: %d / %d rows (Q4_0, %.1f MB)\n",
                                dv, cfg.vocab_size, static_cast<double>(q4_bytes + sc_bytes) / (1024.0 * 1024.0));
                    } else {
                        dh = NemoChonkMtpDraftHead{};
                    }
                } else {
                    dh = NemoChonkMtpDraftHead{};
                }
            }
        }
    }

    if (rank_cache_w) {
        bool ok = (std::ferror(rank_cache_w) == 0) && (std::fflush(rank_cache_w) == 0);
        if (std::fclose(rank_cache_w) != 0) ok = false;
        rank_cache_w = nullptr;
        std::error_code ec;
        if (ok) {
            std::filesystem::rename(cache_tmp_path, cache_path, ec);
        } else {
            std::filesystem::remove(cache_tmp_path, ec);
        }
    }
    if (rank_cache_r) {
        std::fclose(rank_cache_r);
        rank_cache_r = nullptr;
    }
    stream_to_peer = false;
    recv_from_peer = false;

    if (!df2_cluster_enabled && !mtp.loaded) {
        if (spec_ngram) {
            draft_k = (draft_k > 0) ? std::min(draft_k, kMaxVerifyT - 1) : (kMaxVerifyT - 1);
        } else {
            draft_k = 0;
        }
    }
    const bool spec_enabled = df2_cluster_enabled || mtp.loaded || spec_ngram;
    const int df2_tree_cp_need = (dflash2_tree && df2_cluster_enabled) ? std::clamp(dflash2_tree_size, 1, kMaxVerifyT) : 0;
    const int mtp_tree_cp_need = (mtp_tree && mtp.loaded && !df2_cluster_enabled) ? std::clamp(mtp_tree_size, 2, kMaxMtpTreeNodes) : 0;
    const int tree_cp_need = std::max(df2_tree_cp_need, mtp_tree_cp_need);
    verify_cp_width = spec_enabled ? std::min(kMaxVerifyT, std::max(std::max(1, draft_k) + 1, tree_cp_need)) : 0;
    if (tp_size > 1) {
        int32_t synced_cp[5] = {
            verify_cp_width,
            dflash2_tree ? 1 : 0,
            dflash2_tree_size,
            mtp_tree ? 1 : 0,
            mtp_tree_size
        };
        if (tp_rank == 0) {
            tp_comm.ctrl.broadcast_bytes(synced_cp, sizeof(synced_cp));
        } else {
            tp_comm.ctrl.recv_bytes(synced_cp, sizeof(synced_cp));
            verify_cp_width = std::clamp(static_cast<int>(synced_cp[0]), 0, kMaxVerifyT);
            dflash2_tree = (synced_cp[1] != 0);
            dflash2_tree_size = std::clamp(static_cast<int>(synced_cp[2]), 2, kMaxDf2TreeNodes);
            mtp_tree = (synced_cp[3] != 0);
            mtp_tree_size = std::clamp(static_cast<int>(synced_cp[4]), 2, kMaxMtpTreeNodes);
        }
    }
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
            if (spec_enabled && verify_cp_width > 0) {
                sl.ckpt_q_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)verify_cp_width * qb));
                sl.ckpt_k_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)verify_cp_width * kb));
                sl.ckpt_v_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)verify_cp_width * vb));
                sl.ckpt_ssm[(size_t)g] = reinterpret_cast<float*>(gpu_alloc((size_t)verify_cp_width * sb));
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
            if (!df2.loaded && tp_size == 1) {
                const size_t ring_taps = mtp.has_3tap ? 3u : 1u;
                sl.mtp_tap_ring = reinterpret_cast<__nv_bfloat16*>(
                    gpu_alloc((size_t)kMtpTapRingCap * ring_taps * (size_t)D * sizeof(__nv_bfloat16)));
            }
        }
        if (spec_enabled && verify_cp_width > 0 && cfg.num_gdp_blocks > 0) {
            const size_t ptr_b = (size_t)cfg.num_gdp_blocks * sizeof(__nv_bfloat16*);
            const size_t fptr_b = (size_t)cfg.num_gdp_blocks * sizeof(float*);
            sl.d_gdp_q_arr = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_gdp_k_arr = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_gdp_v_arr = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_gdp_ssm_arr = reinterpret_cast<float**>(gpu_alloc(fptr_b));
            sl.d_ckpt_q_arr = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_ckpt_k_arr = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_ckpt_v_arr = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_ckpt_ssm_arr = reinterpret_cast<float**>(gpu_alloc(fptr_b));
            nc_cuda_check(cudaMemcpy(sl.d_gdp_q_arr, sl.gdp_q_conv.data(), ptr_b, cudaMemcpyHostToDevice), "sl_gdp_q_arr");
            nc_cuda_check(cudaMemcpy(sl.d_gdp_k_arr, sl.gdp_k_conv.data(), ptr_b, cudaMemcpyHostToDevice), "sl_gdp_k_arr");
            nc_cuda_check(cudaMemcpy(sl.d_gdp_v_arr, sl.gdp_v_conv.data(), ptr_b, cudaMemcpyHostToDevice), "sl_gdp_v_arr");
            nc_cuda_check(cudaMemcpy(sl.d_gdp_ssm_arr, sl.gdp_ssm.data(), fptr_b, cudaMemcpyHostToDevice), "sl_gdp_s_arr");
            nc_cuda_check(cudaMemcpy(sl.d_ckpt_q_arr, sl.ckpt_q_conv.data(), ptr_b, cudaMemcpyHostToDevice), "sl_ckpt_q_arr");
            nc_cuda_check(cudaMemcpy(sl.d_ckpt_k_arr, sl.ckpt_k_conv.data(), ptr_b, cudaMemcpyHostToDevice), "sl_ckpt_k_arr");
            nc_cuda_check(cudaMemcpy(sl.d_ckpt_v_arr, sl.ckpt_v_conv.data(), ptr_b, cudaMemcpyHostToDevice), "sl_ckpt_v_arr");
            nc_cuda_check(cudaMemcpy(sl.d_ckpt_ssm_arr, sl.ckpt_ssm.data(), fptr_b, cudaMemcpyHostToDevice), "sl_ckpt_s_arr");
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
    if (spec_enabled && verify_cp_width > 0 && cfg.num_gdp_blocks > 0) {
        d_ckpt_q_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
        d_ckpt_k_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
        d_ckpt_v_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
        d_ckpt_ssm_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
        for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
            std::vector<__nv_bfloat16*> hq((size_t)max_slots), hk((size_t)max_slots), hv((size_t)max_slots);
            std::vector<float*> hs((size_t)max_slots);
            for (int s = 0; s < max_slots; ++s) {
                hq[(size_t)s] = slots[(size_t)s].ckpt_q_conv[(size_t)g];
                hk[(size_t)s] = slots[(size_t)s].ckpt_k_conv[(size_t)g];
                hv[(size_t)s] = slots[(size_t)s].ckpt_v_conv[(size_t)g];
                hs[(size_t)s] = slots[(size_t)s].ckpt_ssm[(size_t)g];
            }
            d_ckpt_q_conv_ptrs[(size_t)g] = reinterpret_cast<__nv_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__nv_bfloat16*)));
            d_ckpt_k_conv_ptrs[(size_t)g] = reinterpret_cast<__nv_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__nv_bfloat16*)));
            d_ckpt_v_conv_ptrs[(size_t)g] = reinterpret_cast<__nv_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__nv_bfloat16*)));
            d_ckpt_ssm_ptrs[(size_t)g] = reinterpret_cast<float**>(gpu_alloc((size_t)max_slots * sizeof(float*)));
            nc_cuda_check(cudaMemcpy(d_ckpt_q_conv_ptrs[(size_t)g], hq.data(), (size_t)max_slots * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "cptr_q");
            nc_cuda_check(cudaMemcpy(d_ckpt_k_conv_ptrs[(size_t)g], hk.data(), (size_t)max_slots * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "cptr_k");
            nc_cuda_check(cudaMemcpy(d_ckpt_v_conv_ptrs[(size_t)g], hv.data(), (size_t)max_slots * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "cptr_v");
            nc_cuda_check(cudaMemcpy(d_ckpt_ssm_ptrs[(size_t)g], hs.data(), (size_t)max_slots * sizeof(float*), cudaMemcpyHostToDevice), "cptr_s");
        }
    }
    max_packed_verify_rows = (mtp.loaded && !df2.loaded && tp_size == 1)
        ? std::min(kMaxPackedVerifyRows, std::max(kMaxVerifyT, max_slots * (kElasticMaxDraftK + 1)))
        : kMaxVerifyT;
    if (mtp.loaded && !df2.loaded && tp_size == 1) {
        std::vector<__nv_bfloat16*> hring((size_t)max_slots, nullptr);
        for (int s = 0; s < max_slots; ++s) hring[(size_t)s] = slots[(size_t)s].mtp_tap_ring;
        d_mtp_tap_ring_ptrs = reinterpret_cast<__nv_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__nv_bfloat16*)));
        nc_cuda_check(cudaMemcpy(d_mtp_tap_ring_ptrs, hring.data(), (size_t)max_slots * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "ptr_mtp_ring");
        d_mtp_ring_widx = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_slots * sizeof(int32_t)));
        d_ragged_slots = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_slots * sizeof(int32_t)));
        d_ragged_offsets = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_slots * sizeof(int32_t)));
        d_ragged_lens = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_slots * sizeof(int32_t)));
        d_packed_row_slots = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_packed_verify_rows * sizeof(int32_t)));
        d_packed_row_pos = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_packed_verify_rows * sizeof(int32_t)));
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

    const int elastic_min_t = supports_mtp_tap_ring()
        ? std::max(kMtpTapRingCap, max_packed_verify_rows)
        : 0;
    const int Tmax = std::max({max_chunk, kMaxVerifyT, max_slots, elastic_min_t});
    d_tok_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * sizeof(int32_t)));
    d_decode_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_verify_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_tree_parent = reinterpret_cast<int32_t*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(int32_t)));
    d_tree_ancestor_mask = reinterpret_cast<uint32_t*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(uint32_t)));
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
    if (cfg.head_dim == 256 && (tp_plan.dsa_h_local & 7) == 0 && tp_plan.dsa_h_local > 0) {
        d_dsa_splitk_out = reinterpret_cast<float*>(gpu_alloc(
            (size_t)kDsaSplitkMaxT * (size_t)tp_plan.dsa_h_local * (size_t)kDsaSplitkN * 256u * sizeof(float)));
        d_dsa_splitk_ml = reinterpret_cast<float*>(gpu_alloc(
            (size_t)kDsaSplitkMaxT * (size_t)tp_plan.dsa_h_local * (size_t)kDsaSplitkN * 2u * sizeof(float)));
    }

    int max_inter = std::max(tp_plan.dense_i_local, tp_plan.shared_i_local);
    d_dense_inter = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_inter * sizeof(__nv_bfloat16)));
    const int router_logits_w = std::max(cfg.moe.num_experts, mtp.loaded ? mtp.num_experts : 0);
    d_router_logits = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * (size_t)router_logits_w * sizeof(float)));
    d_moe_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    d_moe_slot_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    const int max_vram_slots = std::max(1, std::max(tp_plan.e_count, std::max(cold_plan.n_hot + cold_plan.n_dyn_slots, mtp.loaded ? mtp.e_count : 0)));
    d_moe_grp_num_active = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_moe_grp_slots = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_vram_slots * sizeof(int32_t)));
    d_moe_grp_offsets = reinterpret_cast<int32_t*>(gpu_alloc((size_t)(max_vram_slots + 1) * sizeof(int32_t)));
    d_moe_grp_toks = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    d_moe_grp_ks = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    d_moe_wts = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(float)));
    d_h_lat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__nv_bfloat16)));
    int max_moe_inter = cfg.moe.expert_hidden_dim;
    for (const auto& bw : blocks) {
        max_moe_inter = std::max(max_moe_inter, (int)bw.exp_max_inter);
    }
    if (mtp.loaded) {
        max_moe_inter = std::max(max_moe_inter, (int)mtp.layer.exp_max_inter);
    }
    d_moe_inter = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(
        (size_t)Tmax * cfg.moe.num_experts_per_tok * max_moe_inter * sizeof(__nv_bfloat16)));
    d_y_lat_f32 = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(float)));
    d_y_lat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__nv_bfloat16)));
    d_y_lat_normed = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__nv_bfloat16)));
    if (reap_profile_enabled && cfg.num_moe_blocks > 0 && cfg.moe.num_experts > 0) {
        reap_layer_block_idx.assign((size_t)cfg.num_moe_blocks, -1);
        for (const auto& spec : cfg.blocks) {
            if (spec.ffn == NemoChonkFfnType::MoE && spec.moe_idx >= 0 && spec.moe_idx < cfg.num_moe_blocks) {
                reap_layer_block_idx[(size_t)spec.moe_idx] = spec.block_idx;
            }
        }
        const size_t reap_n = (size_t)cfg.num_moe_blocks * (size_t)cfg.moe.num_experts;
        d_reap_hits = reinterpret_cast<unsigned long long*>(gpu_alloc(reap_n * sizeof(unsigned long long)));
        d_reap_mass_sum = reinterpret_cast<double*>(gpu_alloc(reap_n * sizeof(double)));
        d_reap_saliency_sum = reinterpret_cast<double*>(gpu_alloc(reap_n * sizeof(double)));
        nc_cuda_check(cudaMemsetAsync(d_reap_hits, 0, reap_n * sizeof(unsigned long long), stream), "reap_zero_hits");
        nc_cuda_check(cudaMemsetAsync(d_reap_mass_sum, 0, reap_n * sizeof(double), stream), "reap_zero_mass");
        nc_cuda_check(cudaMemsetAsync(d_reap_saliency_sum, 0, reap_n * sizeof(double), stream), "reap_zero_sal");
        const size_t reap_slots = (size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok;
        d_reap_expert_out = reinterpret_cast<float*>(gpu_alloc(reap_slots * (size_t)cfg.moe.expert_latent_dim * sizeof(float)));
        d_reap_ones = reinterpret_cast<float*>(gpu_alloc(reap_slots * sizeof(float)));
        std::vector<float> h_ones(reap_slots, 1.0f);
        nc_cuda_check(cudaMemcpy(d_reap_ones, h_ones.data(), reap_slots * sizeof(float), cudaMemcpyHostToDevice), "reap_ones");
    }
    const int logits_rows = std::max(max_slots, spec_enabled ? max_packed_verify_rows : 1);
    d_logits_local = reinterpret_cast<float*>(gpu_alloc((size_t)logits_rows * (size_t)tp_plan.vocab_local * sizeof(float)));
    d_logits = (tp_size > 1)
        ? reinterpret_cast<float*>(gpu_alloc((size_t)cfg.vocab_size * sizeof(float)))
        : d_logits_local;
    if (spec_enabled) {
        d_verify_h = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_packed_verify_rows * (size_t)D * sizeof(__nv_bfloat16)));
        d_verify_argmax = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_packed_verify_rows * sizeof(int32_t)));
        d_verify_local_pairs = reinterpret_cast<float*>(gpu_alloc((size_t)max_packed_verify_rows * 2 * sizeof(float)));
        d_verify_all_pairs = reinterpret_cast<float*>(gpu_alloc((size_t)std::max(1, tp_size) * (size_t)max_packed_verify_rows * 2 * sizeof(float)));
        if (tp_rank == 0) {
            nc_cuda_check(cudaMallocHost(&h_verify_logits_pinned, (size_t)max_packed_verify_rows * (size_t)cfg.vocab_size * sizeof(float)), "verify_logits_pinned");
        }
    }
    if (df2.loaded) {
        df2_aux_stride = Tmax;
        d_aux_taps = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(
            (size_t)df2.cfg.target_layer_ids.size() * (size_t)df2_aux_stride * (size_t)D * sizeof(__nv_bfloat16)));
        df2_precommitted_len.assign((size_t)max_slots, 0);
        df2_committed_start.assign((size_t)max_slots, -1);
        df2_committed_end.assign((size_t)max_slots, 0);
    }
    if (mtp.loaded) {
        d_mtp_e = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_h = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_eh = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * 2 * (size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_res = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__nv_bfloat16)));
        if (mtp.has_3tap) {
            d_e3_taps = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * 3u * (size_t)D * sizeof(__nv_bfloat16)));
            d_e3_hcat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * 3u * (size_t)D * sizeof(__nv_bfloat16)));
            d_e3_delta = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__nv_bfloat16)));
        }
        d_mtp_tok = reinterpret_cast<int32_t*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(int32_t)));
        d_chain_acc = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_chain_emitted = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_chain_next_anchor = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_chain_mtp_pos = reinterpret_cast<int32_t*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(int32_t)));
        d_mtp_tree_h0 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_tree_h1 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(2u * (size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_tree_h2 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_step1_h = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(2u * (size_t)D * sizeof(__nv_bfloat16)));
        d_mtp_step1_toks = reinterpret_cast<int32_t*>(gpu_alloc(2u * sizeof(int32_t)));
        d_mtp_step2_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_mtp_step1_amask = reinterpret_cast<uint32_t*>(gpu_alloc(2u * sizeof(uint32_t)));
        const uint32_t h_s1_amask[2] = {1u, 2u};
        nc_cuda_check(cudaMemcpy(d_mtp_step1_amask, h_s1_amask, sizeof(h_s1_amask), cudaMemcpyHostToDevice), "mtp_s1_amask");
        d_mtp_top_vals = reinterpret_cast<float*>(gpu_alloc(2u * 16u * sizeof(float)));
        d_mtp_top_ids = reinterpret_cast<int32_t*>(gpu_alloc(2u * 16u * sizeof(int32_t)));
        d_mtp_top_packed = reinterpret_cast<float*>(gpu_alloc(2u * 32u * sizeof(float)));
        d_mtp_top_all = reinterpret_cast<float*>(gpu_alloc((size_t)std::max(1, tp_size) * 2u * 32u * sizeof(float)));
        d_mtp_tree_out = reinterpret_cast<DFlash2TreeResult*>(gpu_alloc(sizeof(DFlash2TreeResult)));
        d_mtp_sel_params = reinterpret_cast<DFlash2SelectParams*>(gpu_alloc(sizeof(DFlash2SelectParams)));
        d_mtp_q_out = reinterpret_cast<DraftTokenDist*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(DraftTokenDist)));
    }

    size_t max_lin_elems = (size_t)D * (size_t)std::max({
        tp_plan.dense_i_local, tp_plan.shared_i_local, k_dim_loc, dsa_q_dim_loc, 2 * D});
    if (fast_fp8) {
        fp8_dequant_cap_elems = max_lin_elems;
        d_fp8_dequant_bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(fp8_dequant_cap_elems * sizeof(__nv_bfloat16)));
    }
    if (has_exl3_weights) {
        size_t max_k_dense = (size_t)std::max({
            D, tp_plan.dense_i_local, tp_plan.shared_i_local, out_dim_loc, dsa_q_dim_loc, 2 * D, cfg.moe.expert_latent_dim});
        size_t max_xh_dense = (size_t)Tmax * max_k_dense;
        size_t max_xh_moe = (size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * (size_t)cfg.moe.expert_latent_dim;
        d_exl3_xh = reinterpret_cast<float*>(gpu_alloc(std::max(max_xh_dense, max_xh_moe) * sizeof(float)));
        size_t max_n_dense = (size_t)std::max({
            D, q_dim_loc, k_dim_loc, v_dim_loc, out_dim_loc, dsa_q_dim_loc, dsa_kv_dim,
            tp_plan.dense_i_local, tp_plan.shared_i_local, cfg.moe.expert_latent_dim,
            max_idx_h * max_idx_d});
        d_exl3_y_f32 = reinterpret_cast<float*>(gpu_alloc(32u * max_n_dense * sizeof(float)));
        size_t max_slots_moe = (size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok;
        size_t ec = (size_t)std::max(1, tp_plan.e_count);
        size_t max_tiles = (max_slots_moe >> 6) + std::min(max_slots_moe, ec) + 1u;
        size_t moe_meta = 1u + ec + (ec + 1u) + max_slots_moe + 1u + 2u * max_tiles;
        cuda_exl3::preallocate_exl3_scratch(8u * 32u * max_n_dense, moe_meta, stream);
    }

    {
        size_t pc_free_b = 0, pc_total_b = 0;
        cudaMemGetInfo(&pc_free_b, &pc_total_b);
        // Unified-memory preflight (DGX Spark GB10 & friends): cudaMemGetInfo "free" on
        // Linux is ~MemFree, which treats the loader's just-touched weight-file pages
        // (~150 GiB of page cache) as unavailable even though prefix-pool allocation can
        // evict those reclaimable pages. When the device total matches system RAM
        // (unified memory), plan from /proc/meminfo MemAvailable instead. Override:
        // WARPGRID_NC_PLAN_MEM_AVAIL=0/1 to force cuda-free / mem-available.
        auto nc_meminfo_kb = [](const char* key) -> long long {
            std::FILE* f = std::fopen("/proc/meminfo", "r");
            if (!f) return -1;
            char line[256];
            long long v = -1;
            const size_t klen = std::strlen(key);
            while (std::fgets(line, sizeof(line), f)) {
                if (std::strncmp(line, key, klen) == 0) { std::sscanf(line + klen, "%lld", &v); break; }
            }
            std::fclose(f);
            return v;
        };
        const long long nc_mem_avail_kb = nc_meminfo_kb("MemAvailable:");
        const long long nc_mem_total_kb = nc_meminfo_kb("MemTotal:");
        bool nc_unified_mem = false;
        if (nc_mem_total_kb > 0 && pc_total_b > 0) {
            long long nc_dt = nc_mem_total_kb * 1024 - (long long)pc_total_b;
            if (nc_dt < 0) nc_dt = -nc_dt;
            nc_unified_mem = nc_dt <= (long long)pc_total_b / 10;
        }
        const char* nc_env_ma = std::getenv("WARPGRID_NC_PLAN_MEM_AVAIL");
        const bool nc_use_mem_avail =
            nc_mem_avail_kb > 0 && (nc_env_ma ? std::atoi(nc_env_ma) != 0 : nc_unified_mem);
        size_t plan_free_b = nc_use_mem_avail ? (size_t)nc_mem_avail_kb * 1024ull : pc_free_b;
        if (prefix_cache_enabled && tp_rank == 0) {
            fprintf(stderr,
                    "[nemochonk] pool-plan memory: cuda_free=%.2f GiB mem_available=%.2f GiB "
                    "unified=%d using=%s\n",
                    (double)pc_free_b / (1024.0 * 1024.0 * 1024.0),
                    nc_mem_avail_kb > 0 ? (double)nc_mem_avail_kb / 1048576.0 : -1.0,
                    (int)nc_unified_mem, nc_use_mem_avail ? "mem_available" : "cuda_free");
        }
        if (tp_size > 1) {
            uint64_t local_free_u64 = (uint64_t)plan_free_b;
            if (tp_rank == 0) {
                for (int r = 1; r < tp_size; ++r) {
                    uint64_t peer_free_u64 = local_free_u64;
                    tp_comm.ctrl.recv_from_peer((size_t)(r - 1), &peer_free_u64, sizeof(uint64_t));
                    plan_free_b = std::min(plan_free_b, (size_t)peer_free_u64);
                }
            } else {
                tp_comm.ctrl.send_to_master(&local_free_u64, sizeof(uint64_t));
            }
        }
        size_t df2_kv_row_bytes = 0u;
        if (df2.loaded) {
            const size_t df2_kv_dim = (size_t)df2.engine.tp_plan.kv_dim_local;
            df2_kv_row_bytes = (size_t)df2.cfg.num_layers * 2u * df2_kv_dim * sizeof(__nv_bfloat16);
        }
        int env_snaps = -1;
        if (const char* ev = std::getenv("WARPGRID_NC_SNAPSHOTS"); ev) {
            env_snaps = std::max(0, std::atoi(ev));
        }
        double env_prefix_gb = -1.0;
        if (const char* ev = std::getenv("WARPGRID_NC_PREFIX_GB"); ev) {
            env_prefix_gb = std::atof(ev);
        }
        NemoChonkCudaPrefixCachePlan pc_plan = nemochonk_plan_cuda_prefix_cache(
            cfg, tp_plan, max_seq_len, max_slots, kKvBlockSize,
            kNemoChonkIndexerRowBytes, kNemoChonkKvRowBytes,
            mtp.loaded, 0u, plan_free_b,
            !prefix_cache_enabled, env_snaps, env_prefix_gb, df2_kv_row_bytes);
        if (tp_size > 1) {
            int32_t synced_pc[3] = {
                pc_plan.num_kv_blocks,
                pc_plan.num_snapshots,
                pc_plan.include_dspark ? 1 : 0,
            };
            if (tp_rank == 0) {
                tp_comm.ctrl.broadcast_bytes(synced_pc, sizeof(synced_pc));
            } else {
                tp_comm.ctrl.recv_bytes(synced_pc, sizeof(synced_pc));
                pc_plan.num_kv_blocks = std::max(0, (int)synced_pc[0]);
                pc_plan.num_snapshots = std::max(0, (int)synced_pc[1]);
                pc_plan.include_dspark = (synced_pc[2] != 0);
            }
        }
        if (pc_plan.num_snapshots > 0 && pc_plan.num_kv_blocks > 0) {
            num_kv_blocks = pc_plan.num_kv_blocks;
            num_snapshots = pc_plan.num_snapshots;
            const size_t blk_idx_bytes = (size_t)kKvBlockSize * (size_t)kNemoChonkIndexerRowBytes;
            const size_t blk_kv_bytes = (size_t)kKvBlockSize * (size_t)kNemoChonkKvRowBytes;
            kv_pool_dsa_idx_k.resize((size_t)cfg.num_dsa_indexers, nullptr);
            for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
                kv_pool_dsa_idx_k[(size_t)ix] = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)num_kv_blocks * blk_idx_bytes));
            }
            kv_pool_dsa_kv.resize((size_t)cfg.num_dsa_blocks, nullptr);
            for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
                kv_pool_dsa_kv[(size_t)d] = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)num_kv_blocks * blk_kv_bytes));
            }
            if (mtp.loaded) {
                kv_pool_mtp_idx_k = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)num_kv_blocks * blk_idx_bytes));
                kv_pool_mtp_kv = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)num_kv_blocks * blk_kv_bytes));
            }
            if (df2.loaded) {
                const size_t df2_kv_dim = (size_t)df2.engine.tp_plan.kv_dim_local;
                const size_t blk_df2_bytes = (size_t)kKvBlockSize * df2_kv_dim * sizeof(__nv_bfloat16);
                kv_pool_df2_k.resize((size_t)df2.cfg.num_layers, nullptr);
                kv_pool_df2_v.resize((size_t)df2.cfg.num_layers, nullptr);
                for (int l = 0; l < df2.cfg.num_layers; ++l) {
                    kv_pool_df2_k[(size_t)l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)num_kv_blocks * blk_df2_bytes));
                    kv_pool_df2_v[(size_t)l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)num_kv_blocks * blk_df2_bytes));
                }
            }
            const size_t q_snap_b = (size_t)q_dim_loc * (size_t)conv_state_len * sizeof(__nv_bfloat16);
            const size_t k_snap_b = (size_t)k_dim_loc * (size_t)conv_state_len * sizeof(__nv_bfloat16);
            const size_t v_snap_b = (size_t)v_dim_loc * (size_t)conv_state_len * sizeof(__nv_bfloat16);
            const size_t ssm_snap_b = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * sizeof(float);
            snapshots.resize((size_t)num_snapshots);
            for (int s = 0; s < num_snapshots; ++s) {
                auto& sn = snapshots[(size_t)s];
                sn.pos = 0;
                sn.df2_valid = false;
                sn.mtp_valid = false;
                sn.gdp_q_conv.resize((size_t)cfg.num_gdp_blocks, nullptr);
                sn.gdp_k_conv.resize((size_t)cfg.num_gdp_blocks, nullptr);
                sn.gdp_v_conv.resize((size_t)cfg.num_gdp_blocks, nullptr);
                sn.gdp_ssm.resize((size_t)cfg.num_gdp_blocks, nullptr);
                for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
                    sn.gdp_q_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(q_snap_b));
                    sn.gdp_k_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(k_snap_b));
                    sn.gdp_v_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(v_snap_b));
                    sn.gdp_ssm[(size_t)g] = reinterpret_cast<float*>(gpu_alloc(ssm_snap_b));
                }
                if (mtp.loaded) {
                    sn.mtp_last_hidden = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)D * sizeof(__nv_bfloat16)));
                }
            }
            if (tp_rank == 0) {
                constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
                fprintf(stderr, "[nemochonk] RadixPrefixCache enabled: %d KV blocks (%.2f GiB) + %d boundary snapshots (%.2f GiB, df2=%d, tp=%d)\n",
                        num_kv_blocks, (double)num_kv_blocks * (double)pc_plan.bytes_per_kv_block / kGiB,
                        num_snapshots, (double)num_snapshots * (double)pc_plan.one_snap_bytes / kGiB,
                        pc_plan.include_dspark ? 1 : 0, tp_size);
            }
        } else if (tp_rank == 0) {
            if (!prefix_cache_enabled) {
                fprintf(stderr, "[nemochonk] RadixPrefixCache disabled (--no-prefix-cache)\n");
            } else {
                constexpr double kGiB2 = 1024.0 * 1024.0 * 1024.0;
                const size_t nc_min_blocks = (size_t)((max_seq + kKvBlockSize - 1) / kKvBlockSize);
                if (env_snaps == 0) {
                    fprintf(stderr, "[nemochonk] RadixPrefixCache DISABLED (WARPGRID_NC_SNAPSHOTS=0)\n");
                } else {
                    fprintf(stderr,
                            "[nemochonk] RadixPrefixCache DISABLED: pool does not fit -- plan_free=%.2f GiB, "
                            "min_pool=%.2f GiB (one %d-token sequence), bytes_per_block=%zu; raise available "
                            "memory or reduce --max-seq-len\n",
                            (double)plan_free_b / kGiB2,
                            (double)nc_min_blocks * (double)pc_plan.bytes_per_kv_block / kGiB2,
                            max_seq, pc_plan.bytes_per_kv_block);
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    model_load_s = std::chrono::duration<double>(t1 - t0).count();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr, "[nemochonk] rank=%d/%d Loaded %zu blocks (%d GDP, %d DSA, %d MoE [hot=%d cold=%d], %d Dense, df2=%d, mtp=%d, ngram=%d, fast_fp8=%d, lm_fp8=%d, exl3=%d) in %.2f s | VRAM used=%.2f GB, free=%.2f GB\n",
            tp_rank, tp_size, blocks.size(), cfg.num_gdp_blocks, cfg.num_dsa_blocks, cfg.num_moe_blocks,
            cold_plan.n_hot, cold_plan.n_cold, cfg.num_dense_ffn_blocks,
            df2.loaded ? 1 : 0, mtp.loaded ? 1 : 0, spec_ngram ? 1 : 0, fast_fp8 ? 1 : 0, lm_head.is_mxfp8() ? 1 : 0,
            has_exl3_weights ? 1 : 0,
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
            if (df2.loaded) {
                DFlash2SelectParams sp{};
                const DFlash2SelectParams* sp_ptr = nullptr;
                if (cmd.encoder_only != 0) {
                    tp_comm.ctrl.recv_bytes(&sp, sizeof(DFlash2SelectParams));
                    sp_ptr = &sp;
                }
                int32_t dummy_drafts[kMaxVerifyT];
                const int32_t anchor = (cmd.n_toks > 0) ? tok_buf[0] : 0;
                df2.draft_tokens(anchor, cmd.start_pos, cmd.T, dummy_drafts, cmd.slot_id, sp_ptr, nullptr);
                check_rdma_ok();
            } else if (cmd.encoder_only != 0) {
                DFlash2SelectParams sp{};
                tp_comm.ctrl.recv_bytes(&sp, sizeof(DFlash2SelectParams));
                const int32_t anchor = (cmd.n_toks > 0) ? tok_buf[0] : 0;
                execute_draft_sampled_local(anchor, cmd.start_pos, cmd.T, sp, nullptr, nullptr, cmd.slot_id);
            } else {
                execute_draft_local(tok_buf.data(), cmd.n_toks, cmd.start_pos, cmd.T, nullptr, cmd.slot_id);
            }
        } else if (cmd.op == DsTpOp::ForwardVerify) {
            execute_verify_local(tok_buf.data(), cmd.T, cmd.start_pos, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardVerifyCommitDraft) {
            execute_verify_commit_draft_local(tok_buf.data(), cmd.T, cmd.start_pos, cmd.suffix_origin, nullptr, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::SampledExtract) {
            execute_verify_logits_local(tok_buf.data(), cmd.T, cmd.start_pos, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::CompactTreeKv) {
            execute_rollback_local(cmd.T, cmd.slot_id);
        } else if (cmd.op == DsTpOp::DsparkDraftTree) {
            if (df2.loaded) {
                DFlash2SelectParams sp{};
                const DFlash2SelectParams* sp_ptr = nullptr;
                if (cmd.encoder_only != 0) {
                    tp_comm.ctrl.recv_bytes(&sp, sizeof(DFlash2SelectParams));
                    sp_ptr = &sp;
                }
                const int32_t anchor = (cmd.n_toks > 0) ? tok_buf[0] : 0;
                df2.draft_tree(anchor, cmd.start_pos, cmd.T, cmd.suffix_origin, nullptr, cmd.slot_id, sp_ptr);
                check_rdma_ok();
            } else if (mtp.loaded) {
                DFlash2SelectParams sp{};
                const DFlash2SelectParams* sp_ptr = nullptr;
                if (cmd.encoder_only != 0) {
                    tp_comm.ctrl.recv_bytes(&sp, sizeof(DFlash2SelectParams));
                    sp_ptr = &sp;
                }
                const int32_t anchor = (cmd.n_toks > 0) ? tok_buf[0] : 0;
                execute_draft_mtp_tree_local(anchor, cmd.start_pos, cmd.suffix_origin, sp_ptr, nullptr, cmd.slot_id);
            }
        } else if (cmd.op == DsTpOp::ForwardVerifyTree) {
            const int Tv = cmd.T;
            if (Tv > 0 && cmd.n_toks >= 3 * Tv) {
                const int32_t* t_toks = tok_buf.data();
                const int32_t* t_par = tok_buf.data() + Tv;
                const uint32_t* t_amask = reinterpret_cast<const uint32_t*>(tok_buf.data() + 2 * Tv);
                if (cmd.encoder_only == 0) {
                    execute_verify_tree_local(t_toks, t_par, t_amask, Tv, cmd.start_pos, nullptr, cmd.slot_id);
                } else {
                    execute_verify_tree_logits_local(t_toks, t_par, t_amask, Tv, cmd.start_pos, nullptr, cmd.slot_id);
                }
            }
        } else if (cmd.op == DsTpOp::CommitTreePath) {
            execute_tree_commit_local(tok_buf.data(), cmd.T, cmd.start_pos, cmd.slot_id);
        } else if (cmd.op == DsTpOp::DumpReapProfile) {
            ReapProfileBuffer local;
            copy_local_reap_profile(local, cmd.encoder_only != 0);
            const size_t n = local.total_entries();
            if (n > 0) {
                tp_comm.ctrl.send_to_master(local.hits.data(), n * sizeof(uint64_t));
                tp_comm.ctrl.send_to_master(local.mass_sum.data(), n * sizeof(double));
                tp_comm.ctrl.send_to_master(local.reap_sum.data(), n * sizeof(double));
            }
        } else if (cmd.op == DsTpOp::SetSlotBlockTable) {
            execute_set_slot_block_table_local(cmd.slot_id, cmd.n_toks > 0 ? tok_buf.data() : nullptr, cmd.n_toks);
        } else if (cmd.op == DsTpOp::SaveBoundarySnapshot) {
            execute_save_boundary_snapshot_local(cmd.slot_id, cmd.T);
        } else if (cmd.op == DsTpOp::RestoreBoundarySnapshot) {
            execute_restore_boundary_snapshot_local(cmd.slot_id, cmd.T);
        } else if (cmd.op == DsTpOp::DsparkCommit) {
            if (df2.loaded) {
                const int aux_off = (cmd.n_toks > 0) ? tok_buf[0] : 0;
                execute_df2_commit_local(cmd.T, cmd.start_pos, cmd.slot_id, aux_off);
            } else if (mtp.loaded && cmd.T >= 1 && cmd.T <= kMaxVerifyT) {
                auto& sl = slots[(size_t)cmd.slot_id];
                if (sl.verify_pending) {
                    sl.verify_pending = false;
                    bool skipped_mtp = (cmd.n_toks > 0 && tok_buf[0] != 0);
                    const int D = cfg.dim;
                    int acc = cmd.T - 1;
                    if (skipped_mtp && cmd.start_pos > 0) {
                        run_mtp_kv_commit(1, cmd.start_pos - 1, d_tok_ids, sl.mtp_last_hidden, cmd.slot_id);
                    }
                    if (acc > 0) {
                        run_mtp_kv_commit(acc, cmd.start_pos, d_tok_ids + 1, d_verify_h, cmd.slot_id);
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
    if (slot_id == 0) {
        cold_hits = 0;
        cold_misses = 0;
    }
    auto& sl = slots[(size_t)slot_id];
    sl.verify_pending = false;
    sl.last_draft_skipped_mtp = false;
    sl.mtp_context_valid = true;
    sl.mtp_ring.reset();
    sl.chain_draft_valid = false;
    if (slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].reset();
    }
    if (df2.loaded) {
        df2.reset_slot(slot_id);
        if (slot_id < (int)df2_precommitted_len.size()) df2_precommitted_len[(size_t)slot_id] = 0;
        if (slot_id < (int)df2_committed_start.size()) {
            df2_committed_start[(size_t)slot_id] = -1;
            df2_committed_end[(size_t)slot_id] = 0;
        }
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
    sl.prefilled_pos = 0;
    sl.saved_blocks = 0;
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

void NemoChonkModel::execute_set_slot_block_table_local(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= (int)slots.size()) return;
    auto& sl = slots[(size_t)slot_id];
    if (blocks && num_blocks > 0) {
        sl.block_table.assign(blocks, blocks + num_blocks);
    } else {
        sl.block_table.clear();
    }
}

void NemoChonkModel::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (num_snapshots <= 0 || num_kv_blocks <= 0) return;
    if (slot_id < 0 || slot_id >= (int)slots.size()) return;
    const int n_blks = (blocks && num_blocks > 0) ? num_blocks : 0;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::SetSlotBlockTable;
        cmd.slot_id = slot_id;
        cmd.n_toks = n_blks;
        bcast_tp_cmd(cmd, n_blks > 0 ? blocks : nullptr, n_blks);
    }
    execute_set_slot_block_table_local(slot_id, n_blks > 0 ? blocks : nullptr, n_blks);
}

void NemoChonkModel::execute_save_boundary_snapshot_local(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || num_kv_blocks <= 0 || snapshots.empty()) return;
    if (slot_id < 0 || slot_id >= (int)slots.size() || snap_id < 0 || snap_id >= num_snapshots) return;

    auto& sl = slots[(size_t)slot_id];
    auto& sn = snapshots[(size_t)snap_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    const int max_seq_blocks = max_seq_len / kKvBlockSize;
    const int n_blocks = std::min({sl.prefilled_pos / kKvBlockSize, (int)sl.block_table.size(), max_seq_blocks});
    const int b_start = std::min(sl.saved_blocks, n_blocks);
    const size_t blk_idx_bytes = (size_t)kKvBlockSize * (size_t)kNemoChonkIndexerRowBytes;
    const size_t blk_kv_bytes = (size_t)kKvBlockSize * (size_t)kNemoChonkKvRowBytes;

    const auto runs = nemochonk_coalesce_block_runs(sl.block_table.data(), b_start, n_blocks, num_kv_blocks);
    for (const auto& run : runs) {
        const size_t idx_bytes = (size_t)run.count * blk_idx_bytes;
        const size_t kv_bytes = (size_t)run.count * blk_kv_bytes;
        for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
            nc_cuda_check(cudaMemcpyAsync(
                kv_pool_dsa_idx_k[(size_t)ix] + (size_t)run.phys_start * blk_idx_bytes,
                sl.dsa_idx_k_cache[(size_t)ix] + (size_t)run.logical_start * blk_idx_bytes,
                idx_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_idx");
        }
        for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
            nc_cuda_check(cudaMemcpyAsync(
                kv_pool_dsa_kv[(size_t)d] + (size_t)run.phys_start * blk_kv_bytes,
                sl.dsa_kv_cache[(size_t)d] + (size_t)run.logical_start * blk_kv_bytes,
                kv_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_kv");
        }
    }
    if (mtp.loaded && kv_pool_mtp_idx_k && kv_pool_mtp_kv && n_blocks > 0) {
        const int mtp_b_start = std::max(0, b_start - 1);
        const auto mtp_runs = nemochonk_coalesce_block_runs(sl.block_table.data(), mtp_b_start, n_blocks, num_kv_blocks);
        for (const auto& run : mtp_runs) {
            const size_t idx_bytes = (size_t)run.count * blk_idx_bytes;
            const size_t kv_bytes = (size_t)run.count * blk_kv_bytes;
            nc_cuda_check(cudaMemcpyAsync(
                kv_pool_mtp_idx_k + (size_t)run.phys_start * blk_idx_bytes,
                sl.mtp_idx_k_cache + (size_t)run.logical_start * blk_idx_bytes,
                idx_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_mtp_idx");
            nc_cuda_check(cudaMemcpyAsync(
                kv_pool_mtp_kv + (size_t)run.phys_start * blk_kv_bytes,
                sl.mtp_kv_cache + (size_t)run.logical_start * blk_kv_bytes,
                kv_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_mtp_kv");
        }
    }
    sl.saved_blocks = n_blocks;
    sn.pos = n_blocks * kKvBlockSize;

    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const size_t q_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.qk_head_dim) * (size_t)conv_state_len * sizeof(__nv_bfloat16);
    const size_t k_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim) * (size_t)conv_state_len * sizeof(__nv_bfloat16);
    const size_t v_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim) * (size_t)conv_state_len * sizeof(__nv_bfloat16);
    const size_t ssm_bytes = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * sizeof(float);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        nc_cuda_check(cudaMemcpyAsync(sn.gdp_q_conv[(size_t)g], sl.gdp_q_conv[(size_t)g], q_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_q");
        nc_cuda_check(cudaMemcpyAsync(sn.gdp_k_conv[(size_t)g], sl.gdp_k_conv[(size_t)g], k_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_k");
        nc_cuda_check(cudaMemcpyAsync(sn.gdp_v_conv[(size_t)g], sl.gdp_v_conv[(size_t)g], v_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_v");
        nc_cuda_check(cudaMemcpyAsync(sn.gdp_ssm[(size_t)g], sl.gdp_ssm[(size_t)g], ssm_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_ssm");
    }
    if (mtp.loaded && sn.mtp_last_hidden && sl.mtp_last_hidden) {
        nc_cuda_check(cudaMemcpyAsync(
            sn.mtp_last_hidden, sl.mtp_last_hidden,
            (size_t)cfg.dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "pc_save_mtp_h");
        sn.mtp_valid = sl.mtp_context_valid;
    } else {
        sn.mtp_valid = false;
    }
    const int c_start = (df2.loaded && slot_id < (int)df2_committed_start.size())
        ? df2_committed_start[(size_t)slot_id] : -1;
    const int c_end = (df2.loaded && slot_id < (int)df2_committed_end.size())
        ? df2_committed_end[(size_t)slot_id] : 0;
    if (df2.loaded && !kv_pool_df2_k.empty() && c_start >= 0 && c_end >= sn.pos) {
        const size_t df2_kv_dim = (size_t)df2.engine.tp_plan.kv_dim_local;
        for (int l = 0; l < df2.cfg.num_layers; ++l) {
            const int l_cap = df2.engine.layer_kv_cap[(size_t)l];
            const size_t slot_off = (size_t)slot_id * (size_t)l_cap * df2_kv_dim;
            const auto spans = nemochonk_plan_df2_ring_block_copies(
                sl.block_table.data(), b_start, n_blocks, n_blocks, kKvBlockSize,
                l_cap, df2.cfg.layer_window(l), num_kv_blocks, false, c_start, c_end);
            for (const auto& sp : spans) {
                const size_t copy_bytes = (size_t)sp.count * df2_kv_dim * sizeof(__nv_bfloat16);
                nc_cuda_check(cudaMemcpyAsync(
                    kv_pool_df2_k[(size_t)l] + (size_t)sp.pool_tok * df2_kv_dim,
                    df2.engine.k_cache[(size_t)l] + slot_off + (size_t)sp.ring_tok * df2_kv_dim,
                    copy_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_df2_k");
                nc_cuda_check(cudaMemcpyAsync(
                    kv_pool_df2_v[(size_t)l] + (size_t)sp.pool_tok * df2_kv_dim,
                    df2.engine.v_cache[(size_t)l] + slot_off + (size_t)sp.ring_tok * df2_kv_dim,
                    copy_bytes, cudaMemcpyDeviceToDevice, stream), "pc_save_df2_v");
            }
        }
        sn.df2_valid = true;
    } else {
        sn.df2_valid = false;
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "pc_save_sync");
}

void NemoChonkModel::save_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || num_kv_blocks <= 0 || snapshots.empty()) return;
    if (slot_id < 0 || slot_id >= (int)slots.size() || snap_id < 0 || snap_id >= num_snapshots) return;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::SaveBoundarySnapshot;
        cmd.slot_id = slot_id;
        cmd.T = snap_id;
        bcast_tp_cmd(cmd);
    }
    execute_save_boundary_snapshot_local(slot_id, snap_id);
}

void NemoChonkModel::execute_restore_boundary_snapshot_local(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || num_kv_blocks <= 0 || snapshots.empty()) return;
    if (slot_id < 0 || slot_id >= (int)slots.size() || snap_id < 0 || snap_id >= num_snapshots) return;

    auto& sl = slots[(size_t)slot_id];
    sl.verify_pending = false;
    sl.last_draft_skipped_mtp = false;
    sl.chain_draft_valid = false;
    if (slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].reset();
    }
    if (df2.loaded && slot_id < (int)df2_precommitted_len.size()) {
        df2_precommitted_len[(size_t)slot_id] = 0;
    }

    const auto& sn = snapshots[(size_t)snap_id];
    const int max_seq_blocks = max_seq_len / kKvBlockSize;
    const int n_blocks = std::min({sn.pos / kKvBlockSize, (int)sl.block_table.size(), max_seq_blocks});
    const size_t blk_idx_bytes = (size_t)kKvBlockSize * (size_t)kNemoChonkIndexerRowBytes;
    const size_t blk_kv_bytes = (size_t)kKvBlockSize * (size_t)kNemoChonkKvRowBytes;

    const auto runs = nemochonk_coalesce_block_runs(sl.block_table.data(), 0, n_blocks, num_kv_blocks);
    for (const auto& run : runs) {
        const size_t idx_bytes = (size_t)run.count * blk_idx_bytes;
        const size_t kv_bytes = (size_t)run.count * blk_kv_bytes;
        for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
            nc_cuda_check(cudaMemcpyAsync(
                sl.dsa_idx_k_cache[(size_t)ix] + (size_t)run.logical_start * blk_idx_bytes,
                kv_pool_dsa_idx_k[(size_t)ix] + (size_t)run.phys_start * blk_idx_bytes,
                idx_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_idx");
        }
        for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
            nc_cuda_check(cudaMemcpyAsync(
                sl.dsa_kv_cache[(size_t)d] + (size_t)run.logical_start * blk_kv_bytes,
                kv_pool_dsa_kv[(size_t)d] + (size_t)run.phys_start * blk_kv_bytes,
                kv_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_kv");
        }
        if (mtp.loaded && kv_pool_mtp_idx_k && kv_pool_mtp_kv) {
            nc_cuda_check(cudaMemcpyAsync(
                sl.mtp_idx_k_cache + (size_t)run.logical_start * blk_idx_bytes,
                kv_pool_mtp_idx_k + (size_t)run.phys_start * blk_idx_bytes,
                idx_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_mtp_idx");
            nc_cuda_check(cudaMemcpyAsync(
                sl.mtp_kv_cache + (size_t)run.logical_start * blk_kv_bytes,
                kv_pool_mtp_kv + (size_t)run.phys_start * blk_kv_bytes,
                kv_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_mtp_kv");
        }
    }
    sl.prefilled_pos = n_blocks * kKvBlockSize;
    sl.saved_blocks = n_blocks;

    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const size_t q_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.qk_head_dim) * (size_t)conv_state_len * sizeof(__nv_bfloat16);
    const size_t k_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim) * (size_t)conv_state_len * sizeof(__nv_bfloat16);
    const size_t v_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim) * (size_t)conv_state_len * sizeof(__nv_bfloat16);
    const size_t ssm_bytes = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * sizeof(float);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        nc_cuda_check(cudaMemcpyAsync(sl.gdp_q_conv[(size_t)g], sn.gdp_q_conv[(size_t)g], q_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_q");
        nc_cuda_check(cudaMemcpyAsync(sl.gdp_k_conv[(size_t)g], sn.gdp_k_conv[(size_t)g], k_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_k");
        nc_cuda_check(cudaMemcpyAsync(sl.gdp_v_conv[(size_t)g], sn.gdp_v_conv[(size_t)g], v_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_v");
        nc_cuda_check(cudaMemcpyAsync(sl.gdp_ssm[(size_t)g], sn.gdp_ssm[(size_t)g], ssm_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_ssm");
    }
    if (mtp.loaded && sn.mtp_valid && sn.mtp_last_hidden && sl.mtp_last_hidden) {
        nc_cuda_check(cudaMemcpyAsync(
            sl.mtp_last_hidden, sn.mtp_last_hidden,
            (size_t)cfg.dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "pc_rest_mtp_h");
        sl.mtp_context_valid = true;
        sl.mtp_ring.reset();
    } else {
        sl.mtp_context_valid = false;
        sl.mtp_ring.reset();
    }
    if (df2.loaded && sn.df2_valid && !kv_pool_df2_k.empty()) {
        const size_t df2_kv_dim = (size_t)df2.engine.tp_plan.kv_dim_local;
        for (int l = 0; l < df2.cfg.num_layers; ++l) {
            const int l_cap = df2.engine.layer_kv_cap[(size_t)l];
            const size_t slot_off = (size_t)slot_id * (size_t)l_cap * df2_kv_dim;
            const auto spans = nemochonk_plan_df2_ring_block_copies(
                sl.block_table.data(), 0, n_blocks, n_blocks, kKvBlockSize,
                l_cap, df2.cfg.layer_window(l), num_kv_blocks, true);
            for (const auto& sp : spans) {
                const size_t copy_bytes = (size_t)sp.count * df2_kv_dim * sizeof(__nv_bfloat16);
                nc_cuda_check(cudaMemcpyAsync(
                    df2.engine.k_cache[(size_t)l] + slot_off + (size_t)sp.ring_tok * df2_kv_dim,
                    kv_pool_df2_k[(size_t)l] + (size_t)sp.pool_tok * df2_kv_dim,
                    copy_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_df2_k");
                nc_cuda_check(cudaMemcpyAsync(
                    df2.engine.v_cache[(size_t)l] + slot_off + (size_t)sp.ring_tok * df2_kv_dim,
                    kv_pool_df2_v[(size_t)l] + (size_t)sp.pool_tok * df2_kv_dim,
                    copy_bytes, cudaMemcpyDeviceToDevice, stream), "pc_rest_df2_v");
            }
        }
        if (slot_id < (int)df2_committed_start.size()) {
            const int swa = dspark_swa_window();
            df2_committed_start[(size_t)slot_id] = (swa > 0) ? std::max(0, sn.pos - swa) : 0;
            df2_committed_end[(size_t)slot_id] = sn.pos;
        }
    } else if (df2.loaded && slot_id < (int)df2_committed_start.size()) {
        df2_committed_start[(size_t)slot_id] = -1;
        df2_committed_end[(size_t)slot_id] = 0;
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "pc_rest_sync");
}

void NemoChonkModel::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || num_kv_blocks <= 0 || snapshots.empty()) return;
    if (slot_id < 0 || slot_id >= (int)slots.size() || snap_id < 0 || snap_id >= num_snapshots) return;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::RestoreBoundarySnapshot;
        cmd.slot_id = slot_id;
        cmd.T = snap_id;
        bcast_tp_cmd(cmd);
    }
    execute_restore_boundary_snapshot_local(slot_id, snap_id);
}

void NemoChonkModel::read_cold_experts_parallel(const std::vector<std::pair<off_t, uint8_t*>>& reqs) {
    if (reqs.empty()) return;
#ifdef WARPGRID_USE_IO_URING
    if (cold_ring_ready && reqs.size() > 1) {
        const size_t n = reqs.size();
        size_t queued = 0;
        size_t in_flight = 0;
        for (size_t i = 0; i < n; ++i) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&cold_ring);
            if (!sqe) {
                int rc = io_uring_submit(&cold_ring);
                if (rc > 0) {
                    in_flight += (size_t)rc;
                    queued = (queued > (size_t)rc) ? (queued - (size_t)rc) : 0;
                } else {
                    break;
                }
                sqe = io_uring_get_sqe(&cold_ring);
                if (!sqe) break;
            }
            io_uring_prep_read(sqe, cold_fd, reqs[i].second, (unsigned)cold_plan.aligned_expert_bytes, (uint64_t)reqs[i].first);
            io_uring_sqe_set_data64(sqe, (uint64_t)i);
            ++queued;
        }
        if (queued > 0) {
            int rc = io_uring_submit(&cold_ring);
            if (rc > 0) in_flight += (size_t)rc;
        }
        std::vector<uint8_t> completed(n, 0);
        size_t done = 0;
        while (done < in_flight) {
            struct io_uring_cqe* cqe = nullptr;
            int rc = io_uring_wait_cqe(&cold_ring, &cqe);
            if (rc == -EINTR) continue;
            if (rc < 0) break;
            size_t idx = (size_t)io_uring_cqe_get_data64(cqe);
            int res = cqe->res;
            io_uring_cqe_seen(&cold_ring, cqe);
            if (idx < n && res == (int)cold_plan.aligned_expert_bytes) {
                completed[idx] = 1;
            }
            ++done;
        }
        for (size_t i = 0; i < n; ++i) {
            if (!completed[i]) {
                pread_all(cold_fd, reqs[i].second, cold_plan.aligned_expert_bytes, reqs[i].first);
            }
        }
        return;
    }
#endif
    for (const auto& r : reqs) {
        pread_all(cold_fd, r.second, cold_plan.aligned_expert_bytes, r.first);
    }
}

bool NemoChonkModel::resolve_cold_slots(NemoChonkBlockWeights& bw, int tok_offset, int T_sub) {
    const auto& cp = bw.cold_plan;
    const int K = cfg.moe.num_experts_per_tok;
    const int n = T_sub * K;
    const int base = tok_offset * K;
    int32_t* h_ids = h_cold_ids_pinned;
    int32_t* h_slots = h_cold_slots_pinned;
    nc_cuda_check(cudaMemcpyAsync(h_ids, d_moe_ids + base, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "cold_copy_ids");
    nc_cuda_check(cudaStreamSynchronize(stream), "cold_sync_ids");

    if (T_sub > 1) {
        std::vector<int32_t> uniq;
        uniq.reserve((size_t)cp.n_dyn_slots);
        for (int i = 0; i < n; ++i) {
            int32_t ge = h_ids[i];
            if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) continue;
            int32_t le = ge - tp_plan.e_start;
            if (le < cp.n_hot) continue;
            int32_t cold_idx = le - cp.n_hot;
            bool seen = false;
            for (int32_t u : uniq) {
                if (u == cold_idx) { seen = true; break; }
            }
            if (!seen) {
                if ((int)uniq.size() >= cp.n_dyn_slots) return false;
                uniq.push_back(cold_idx);
            }
        }
    }

    auto& cc = bw.cold_cache;
    std::vector<uint8_t> locked((size_t)cp.n_dyn_slots, 0);
    for (int i = 0; i < n; ++i) {
        int32_t ge = h_ids[i];
        if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) continue;
        int32_t le = ge - tp_plan.e_start;
        if (le < cp.n_hot) continue;
        int32_t cold_idx = le - cp.n_hot;
        for (int s = 0; s < cp.n_dyn_slots; ++s) {
            if (cc.slot_expert[(size_t)s] == cold_idx) {
                locked[s] = true;
                break;
            }
        }
    }

    struct MissLoad {
        int dst_slot;
        uint8_t* stage_ptr;
    };
    std::vector<std::pair<off_t, uint8_t*>> io_reqs;
    std::vector<MissLoad> miss_loads;

    for (int i = 0; i < n; ++i) {
        int32_t ge = h_ids[i];
        if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) {
            h_slots[i] = -1;
            continue;
        }
        int32_t le = ge - tp_plan.e_start;
        if (le < cp.n_hot) {
            h_slots[i] = le;
            ++cold_hits;
            continue;
        }
        int32_t cold_idx = le - cp.n_hot;
        int hit = -1;
        for (int s = 0; s < cp.n_dyn_slots; ++s) {
            if (cc.slot_expert[(size_t)s] == cold_idx) {
                hit = s;
                break;
            }
        }
        if (hit < 0) {
            ++cold_misses;
            int victim = -1;
            for (int s = 0; s < cp.n_dyn_slots; ++s) {
                if (locked[s]) continue;
                if (victim < 0 || cc.slot_stamp[(size_t)s] < cc.slot_stamp[(size_t)victim]) {
                    victim = s;
                }
            }
            if (victim < 0) victim = 0;
            uint8_t* stage_ptr = h_cold_stage_pinned + (size_t)miss_loads.size() * cp.aligned_expert_bytes;
            off_t file_off = (off_t)(bw.cold_file_base_offset + (size_t)cold_idx * cp.aligned_expert_bytes);
            io_reqs.push_back({file_off, stage_ptr});
            miss_loads.push_back({cp.n_hot + victim, stage_ptr});
            cc.slot_expert[(size_t)victim] = cold_idx;
            hit = victim;
        } else {
            ++cold_hits;
        }
        locked[hit] = true;
        cc.slot_stamp[(size_t)hit] = ++cc.tick;
        h_slots[i] = cp.n_hot + hit;
    }

    if (!io_reqs.empty()) {
        read_cold_experts_parallel(io_reqs);
        for (const auto& ml : miss_loads) {
            nc_cuda_check(cudaMemcpyAsync(
                bw.exp_w1 + (size_t)ml.dst_slot * cp.w1_bytes,
                ml.stage_ptr + cp.off_w1, cp.w1_bytes, cudaMemcpyHostToDevice, stream), "cold_w1");
            nc_cuda_check(cudaMemcpyAsync(
                bw.exp_w1_scale + (size_t)ml.dst_slot * cp.w1s_bytes,
                ml.stage_ptr + cp.off_w1s, cp.w1s_bytes, cudaMemcpyHostToDevice, stream), "cold_w1s");
            nc_cuda_check(cudaMemcpyAsync(
                bw.exp_w2 + (size_t)ml.dst_slot * cp.w2_bytes,
                ml.stage_ptr + cp.off_w2, cp.w2_bytes, cudaMemcpyHostToDevice, stream), "cold_w2");
            nc_cuda_check(cudaMemcpyAsync(
                bw.exp_w2_scale + (size_t)ml.dst_slot * cp.w2s_bytes,
                ml.stage_ptr + cp.off_w2s, cp.w2s_bytes, cudaMemcpyHostToDevice, stream), "cold_w2s");
        }
    }
    nc_cuda_check(cudaMemcpyAsync(d_moe_slot_ids + base, h_slots, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "cold_push_slots");
    return true;
}

void NemoChonkModel::run_cold_moe_prefill(NemoChonkBlockWeights& bw, int T) {
    const auto& cp = bw.cold_plan;
    const int K_exp = cfg.moe.num_experts_per_tok;
    const size_t n = (size_t)T * (size_t)K_exp;
    std::vector<int32_t> h_ids(n);
    std::vector<int32_t> h_slots(n, -1);
    nc_cuda_check(cudaMemcpyAsync(h_ids.data(), d_moe_ids, n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "cold_pf_ids");
    nc_cuda_check(cudaStreamSynchronize(stream), "cold_pf_sync");

    std::vector<int32_t> uniq_cold;
    std::vector<uint8_t> seen_cold((size_t)cp.n_cold, 0);
    for (size_t i = 0; i < n; ++i) {
        int32_t ge = h_ids[i];
        if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) continue;
        int32_t le = ge - tp_plan.e_start;
        if (le < cp.n_hot) {
            h_slots[i] = le;
            ++cold_hits;
        } else {
            int32_t ci = le - cp.n_hot;
            if (ci >= 0 && ci < cp.n_cold && !seen_cold[(size_t)ci]) {
                seen_cold[(size_t)ci] = 1;
                uniq_cold.push_back(ci);
            }
        }
    }

    const int total_vram_slots = cp.n_hot + cp.n_dyn_slots;
    auto launch_grouped_from_slots = [&](const std::vector<int32_t>& slot_map, bool accumulate) {
        std::vector<int32_t> counts((size_t)total_vram_slots, 0);
        for (size_t i = 0; i < n; ++i) {
            int32_t s = slot_map[i];
            if (s >= 0 && s < total_vram_slots) ++counts[(size_t)s];
        }
        std::vector<int32_t> grp_slots;
        std::vector<int32_t> grp_offsets;
        std::vector<int32_t> slot_to_grp((size_t)total_vram_slots, -1);
        grp_offsets.push_back(0);
        int total_m = 0;
        for (int s = 0; s < total_vram_slots; ++s) {
            if (counts[(size_t)s] > 0) {
                slot_to_grp[(size_t)s] = (int32_t)grp_slots.size();
                grp_slots.push_back(s);
                total_m += counts[(size_t)s];
                grp_offsets.push_back(total_m);
            }
        }
        const int num_active = (int)grp_slots.size();
        if (num_active == 0) {
            if (!accumulate) {
                nc_cuda_check(cudaMemsetAsync(d_y_lat_f32, 0, (size_t)T * (size_t)cfg.moe.expert_latent_dim * sizeof(float), stream), "cold_pf_zero");
                launch_nemochonk_f32_to_bf16(d_y_lat_f32, d_y_lat, T * cfg.moe.expert_latent_dim, stream);
            }
            return;
        }
        std::vector<int32_t> cursor = grp_offsets;
        std::vector<int32_t> grp_toks((size_t)total_m);
        std::vector<int32_t> grp_ks((size_t)total_m);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K_exp; ++k) {
                int32_t s = slot_map[(size_t)t * (size_t)K_exp + (size_t)k];
                if (s >= 0 && s < total_vram_slots) {
                    int g = slot_to_grp[(size_t)s];
                    int pos = cursor[(size_t)g]++;
                    grp_toks[(size_t)pos] = t;
                    grp_ks[(size_t)pos] = k;
                }
            }
        }
        nc_cuda_check(cudaMemcpyAsync(d_moe_grp_slots, grp_slots.data(), (size_t)num_active * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "grp_slots");
        nc_cuda_check(cudaMemcpyAsync(d_moe_grp_offsets, grp_offsets.data(), (size_t)(num_active + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "grp_offs");
        nc_cuda_check(cudaMemcpyAsync(d_moe_grp_toks, grp_toks.data(), (size_t)total_m * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "grp_toks");
        nc_cuda_check(cudaMemcpyAsync(d_moe_grp_ks, grp_ks.data(), (size_t)total_m * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "grp_ks");
        launch_nemochonk_mxfp4_expert_grouped(
            d_h_lat, d_moe_grp_slots, d_moe_grp_offsets, d_moe_grp_toks, d_moe_grp_ks, d_moe_wts,
            bw.exp_w1, bw.exp_w1_scale, bw.exp_w2, bw.exp_w2_scale,
            d_moe_inter, d_y_lat_f32, d_y_lat,
            T, K_exp, num_active, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
            cfg.clamped_relu2_scale, accumulate, stream);
    };

    launch_grouped_from_slots(h_slots, false);

    auto& cc = bw.cold_cache;
    std::vector<int32_t> cold_to_slot((size_t)cp.n_cold, -1);
    const int wave_cap = std::max(1, cp.n_dyn_slots);
    for (size_t w0 = 0; w0 < uniq_cold.size(); w0 += (size_t)wave_cap) {
        size_t w1 = std::min(uniq_cold.size(), w0 + (size_t)wave_cap);
        if (w0 > 0) {
            nc_cuda_check(cudaStreamSynchronize(stream), "cold_pf_wave_sync");
        }
        std::vector<uint8_t> locked((size_t)cp.n_dyn_slots, 0);
        for (size_t wi = w0; wi < w1; ++wi) {
            int32_t ci = uniq_cold[wi];
            for (int s = 0; s < cp.n_dyn_slots; ++s) {
                if (cc.slot_expert[(size_t)s] == ci) {
                    locked[s] = true;
                    break;
                }
            }
        }
        struct MissLoad {
            int dst_slot;
            uint8_t* stage_ptr;
        };
        std::vector<std::pair<off_t, uint8_t*>> io_reqs;
        std::vector<MissLoad> miss_loads;
        std::fill(cold_to_slot.begin(), cold_to_slot.end(), -1);

        for (size_t wi = w0; wi < w1; ++wi) {
            int32_t ci = uniq_cold[wi];
            int hit = -1;
            for (int s = 0; s < cp.n_dyn_slots; ++s) {
                if (cc.slot_expert[(size_t)s] == ci) {
                    hit = s;
                    break;
                }
            }
            if (hit < 0) {
                ++cold_misses;
                int victim = -1;
                for (int s = 0; s < cp.n_dyn_slots; ++s) {
                    if (locked[s]) continue;
                    if (victim < 0 || cc.slot_stamp[(size_t)s] < cc.slot_stamp[(size_t)victim]) victim = s;
                }
                if (victim < 0) victim = 0;
                uint8_t* stage_ptr = h_cold_stage_pinned + (size_t)miss_loads.size() * cp.aligned_expert_bytes;
                off_t file_off = (off_t)(bw.cold_file_base_offset + (size_t)ci * cp.aligned_expert_bytes);
                io_reqs.push_back({file_off, stage_ptr});
                miss_loads.push_back({cp.n_hot + victim, stage_ptr});
                cc.slot_expert[(size_t)victim] = ci;
                hit = victim;
            } else {
                ++cold_hits;
            }
            locked[hit] = true;
            cc.slot_stamp[(size_t)hit] = ++cc.tick;
            cold_to_slot[(size_t)ci] = cp.n_hot + hit;
        }

        if (!io_reqs.empty()) {
            read_cold_experts_parallel(io_reqs);
            for (const auto& ml : miss_loads) {
                nc_cuda_check(cudaMemcpyAsync(
                    bw.exp_w1 + (size_t)ml.dst_slot * cp.w1_bytes,
                    ml.stage_ptr + cp.off_w1, cp.w1_bytes, cudaMemcpyHostToDevice, stream), "cold_pf_w1");
                nc_cuda_check(cudaMemcpyAsync(
                    bw.exp_w1_scale + (size_t)ml.dst_slot * cp.w1s_bytes,
                    ml.stage_ptr + cp.off_w1s, cp.w1s_bytes, cudaMemcpyHostToDevice, stream), "cold_pf_w1s");
                nc_cuda_check(cudaMemcpyAsync(
                    bw.exp_w2 + (size_t)ml.dst_slot * cp.w2_bytes,
                    ml.stage_ptr + cp.off_w2, cp.w2_bytes, cudaMemcpyHostToDevice, stream), "cold_pf_w2");
                nc_cuda_check(cudaMemcpyAsync(
                    bw.exp_w2_scale + (size_t)ml.dst_slot * cp.w2s_bytes,
                    ml.stage_ptr + cp.off_w2s, cp.w2s_bytes, cudaMemcpyHostToDevice, stream), "cold_pf_w2s");
            }
        }

        std::fill(h_slots.begin(), h_slots.end(), -1);
        for (size_t i = 0; i < n; ++i) {
            int32_t ge = h_ids[i];
            if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) continue;
            int32_t le = ge - tp_plan.e_start;
            if (le >= cp.n_hot) {
                int32_t ci = le - cp.n_hot;
                if (ci >= 0 && ci < cp.n_cold && cold_to_slot[(size_t)ci] >= 0) {
                    h_slots[i] = cold_to_slot[(size_t)ci];
                }
            }
        }
        launch_grouped_from_slots(h_slots, true);
    }
}

void NemoChonkModel::copy_local_reap_profile(ReapProfileBuffer& out, bool reset) {
    static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "uint64_t size mismatch");
    out.init(reap_layer_block_idx, cfg.moe.num_experts);
    const size_t n = out.total_entries();
    if (!reap_profile_enabled || d_reap_hits == nullptr || n == 0) return;
    nc_cuda_check(cudaStreamSynchronize(stream), "reap_dump_sync");
    nc_cuda_check(cudaMemcpy(out.hits.data(), d_reap_hits, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "reap_d2h_hits");
    nc_cuda_check(cudaMemcpy(out.mass_sum.data(), d_reap_mass_sum, n * sizeof(double), cudaMemcpyDeviceToHost), "reap_d2h_mass");
    nc_cuda_check(cudaMemcpy(out.reap_sum.data(), d_reap_saliency_sum, n * sizeof(double), cudaMemcpyDeviceToHost), "reap_d2h_sal");
    if (reset) {
        nc_cuda_check(cudaMemsetAsync(d_reap_hits, 0, n * sizeof(unsigned long long), stream), "reap_reset_hits");
        nc_cuda_check(cudaMemsetAsync(d_reap_mass_sum, 0, n * sizeof(double), stream), "reap_reset_mass");
        nc_cuda_check(cudaMemsetAsync(d_reap_saliency_sum, 0, n * sizeof(double), stream), "reap_reset_sal");
        nc_cuda_check(cudaStreamSynchronize(stream), "reap_reset_sync");
    }
}

std::string NemoChonkModel::dump_reap_profile_tsv(bool reset) {
    if (!reap_profile_enabled || d_reap_hits == nullptr) return {};
    ReapProfileBuffer total;
    copy_local_reap_profile(total, reset);
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DumpReapProfile;
        cmd.encoder_only = reset ? 1 : 0;
        bcast_tp_cmd(cmd);
        const size_t n = total.total_entries();
        ReapProfileBuffer peer;
        peer.init(reap_layer_block_idx, cfg.moe.num_experts);
        for (size_t p = 0; p < tp_comm.ctrl.peer_count(); ++p) {
            if (n > 0) {
                tp_comm.ctrl.recv_from_peer(p, peer.hits.data(), n * sizeof(uint64_t));
                tp_comm.ctrl.recv_from_peer(p, peer.mass_sum.data(), n * sizeof(double));
                tp_comm.ctrl.recv_from_peer(p, peer.reap_sum.data(), n * sizeof(double));
            }
            total.merge_from(peer);
        }
    }
    return total.format_tsv();
}

void NemoChonkModel::maybe_quantize_mtp_nvfp4(NemoChonkLinearWeight& W) {
    if (!draft_nvfp4 || !W.bf16 || W.is_exl3() || W.is_mxfp8() || W.rows <= 0 || W.cols <= 0 || (W.cols % 16) != 0) return;
    W.nvfp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)W.rows * (size_t)(W.cols / 2)));
    W.nvfp4_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)W.rows * (size_t)(W.cols / 16)));
    launch_quantize_bf16_to_nvfp4(W.bf16, W.nvfp4, W.nvfp4_scale, W.rows, W.cols, stream);
}

void NemoChonkModel::run_moe_routed_experts(
    NemoChonkBlockWeights& bw,
    int T,
    bool allow_prefill_cold,
    bool record_reap,
    int e_start_override,
    int e_count_override) {
    const int e_start_use = (e_start_override >= 0) ? e_start_override : tp_plan.e_start;
    const int e_count_use = (e_count_override >= 0) ? e_count_override : tp_plan.e_count;
    const bool do_reap = reap_profile_enabled && record_reap && d_reap_hits != nullptr &&
                         bw.spec.moe_idx >= 0 && bw.spec.moe_idx < cfg.num_moe_blocks;
    if (bw.has_exl3_experts()) {
        const uint32_t I_use = bw.exp_max_inter > 0u ? bw.exp_max_inter : (uint32_t)cfg.moe.expert_hidden_dim;
        cuda_exl3::launch_exl3_moe_w1_clamped_relu2(
            reinterpret_cast<const uint16_t*>(d_h_lat),
            bw.exp_w1_trellis, bw.exp_w1_suh, bw.exp_w1_svh,
            bw.exp_w1_bits, bw.exp_w1_stride_bytes,
            d_moe_ids,
            d_exl3_xh, reinterpret_cast<uint16_t*>(d_moe_inter),
            bw.exp_w2_suh,
            (uint32_t)T, (uint32_t)cfg.moe.num_experts_per_tok,
            I_use, (uint32_t)cfg.moe.expert_latent_dim,
            (uint32_t)e_start_use, (uint32_t)e_count_use,
            cfg.clamped_relu2_scale, stream,
            bw.d_exp_w1_bits_x2, bw.d_exp_w1_offsets,
            bw.d_exp_inter, bw.d_exp_inter_offsets);
        if (do_reap) {
            const size_t out_bytes = (size_t)T * (size_t)cfg.moe.num_experts_per_tok *
                                     (size_t)cfg.moe.expert_latent_dim * sizeof(float);
            nc_cuda_check(cudaMemsetAsync(d_reap_expert_out, 0, out_bytes, stream), "exl3_reap_zero_out");
            cuda_exl3::launch_exl3_moe_down_accum(
                reinterpret_cast<const float*>(d_moe_inter),
                bw.exp_w2_trellis, bw.exp_w2_suh, bw.exp_w2_svh,
                bw.exp_w2_bits, bw.exp_w2_stride_bytes,
                d_moe_ids, d_reap_ones,
                d_exl3_xh, d_reap_expert_out,
                (uint32_t)T, (uint32_t)cfg.moe.num_experts_per_tok,
                (uint32_t)cfg.moe.expert_latent_dim, I_use,
                (uint32_t)e_start_use, (uint32_t)e_count_use,
                stream, true, true, nullptr, nullptr, true,
                bw.d_exp_w2_bits_x2, bw.d_exp_w2_offsets,
                bw.d_exp_inter, bw.d_exp_inter_offsets);
            launch_nemochonk_reap_accum_and_reduce(
                d_reap_expert_out, d_moe_ids, d_moe_wts, d_y_lat,
                d_reap_hits, d_reap_mass_sum, d_reap_saliency_sum,
                bw.spec.moe_idx, cfg.moe.num_experts,
                T, cfg.moe.num_experts_per_tok, cfg.moe.expert_latent_dim,
                e_start_use, e_count_use, stream);
            return;
        }
        nc_cuda_check(cudaMemsetAsync(d_y_lat_f32, 0, (size_t)T * (size_t)cfg.moe.expert_latent_dim * sizeof(float), stream), "exl3_moe_zero_ylat");
        cuda_exl3::launch_exl3_moe_down_accum(
            reinterpret_cast<const float*>(d_moe_inter),
            bw.exp_w2_trellis, bw.exp_w2_suh, bw.exp_w2_svh,
            bw.exp_w2_bits, bw.exp_w2_stride_bytes,
            d_moe_ids, d_moe_wts,
            d_exl3_xh, d_y_lat_f32,
            (uint32_t)T, (uint32_t)cfg.moe.num_experts_per_tok,
            (uint32_t)cfg.moe.expert_latent_dim, I_use,
            (uint32_t)e_start_use, (uint32_t)e_count_use,
            stream, true, true, nullptr, nullptr, false,
            bw.d_exp_w2_bits_x2, bw.d_exp_w2_offsets,
            bw.d_exp_inter, bw.d_exp_inter_offsets);
        launch_nemochonk_f32_to_bf16(d_y_lat_f32, d_y_lat, T * cfg.moe.expert_latent_dim, stream);
        return;
    }
    if (bw.exp_w1 == nullptr) {
        throw std::runtime_error(
            "NemoChonk MoE block " + std::to_string(bw.spec.block_idx) +
            " has no local routed expert weights (peer-owned EXL3 layer skipped) and remote Expert Pool peer failed or is unavailable");
    }
    const bool use_cold = (bw.cold_plan.n_cold > 0) && (bw.spec.moe_idx < cfg.num_moe_blocks);
    if (use_cold) {
        if (!do_reap && allow_prefill_cold && T > 4) {
            run_cold_moe_prefill(bw, T);
        } else {
            const int K_exp = cfg.moe.num_experts_per_tok;
            int t0 = 0;
            while (t0 < T) {
                int t_sub = std::min(4, T - t0);
                if (!resolve_cold_slots(bw, t0, t_sub)) {
                    t_sub = 1;
                    resolve_cold_slots(bw, t0, 1);
                }
                launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                    d_h_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                    d_moe_slot_ids + (size_t)t0 * K_exp,
                    bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    t_sub, K_exp, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                if (do_reap) {
                    const size_t out_bytes = (size_t)t_sub * (size_t)K_exp *
                                             (size_t)cfg.moe.expert_latent_dim * sizeof(float);
                    nc_cuda_check(cudaMemsetAsync(d_reap_expert_out, 0, out_bytes, stream), "mxfp4_cold_reap_zero_out");
                    launch_nemochonk_mxfp4_expert_w2_per_slot(
                        d_moe_inter,
                        d_moe_slot_ids + (size_t)t0 * K_exp,
                        bw.exp_w2, bw.exp_w2_scale,
                        d_reap_expert_out,
                        t_sub, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                        stream);
                    launch_nemochonk_reap_accum_and_reduce(
                        d_reap_expert_out,
                        d_moe_ids + (size_t)t0 * K_exp,
                        d_moe_wts + (size_t)t0 * K_exp,
                        d_y_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                        d_reap_hits, d_reap_mass_sum, d_reap_saliency_sum,
                        bw.spec.moe_idx, cfg.moe.num_experts,
                        t_sub, K_exp, cfg.moe.expert_latent_dim,
                        tp_plan.e_start, tp_plan.e_count, stream);
                } else {
                    launch_nemochonk_mxfp4_expert_w2_accum(
                        d_moe_inter,
                        d_moe_slot_ids + (size_t)t0 * K_exp,
                        d_moe_wts + (size_t)t0 * K_exp,
                        bw.exp_w2, bw.exp_w2_scale,
                        d_y_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                        t_sub, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                        stream, d_y_lat_f32);
                }
                t0 += t_sub;
            }
        }
    } else {
        // Gate resident MXFP4 GPU grouping on T >= 16: at T <= 8 (e.g. c=1 MTP k=3 or c=4 decode
        // with 128 experts, topk=6), >90% of active routes are singletons and the extra grouping
        // kernel + 16 KB dynamic smem lowers occupancy, whereas T >= 16 amortizes weight loads.
        if (T >= 16 && !do_reap && e_count_use > 0 && e_count_use <= 1024) {
            const int K_exp = cfg.moe.num_experts_per_tok;
            const int max_active = std::min(T * K_exp, e_count_use);
            launch_nemochonk_moe_group_slots_gpu(
                d_moe_slot_ids, d_moe_grp_num_active,
                d_moe_grp_slots, d_moe_grp_offsets, d_moe_grp_toks, d_moe_grp_ks,
                T, K_exp, e_count_use, stream);
            launch_nemochonk_mxfp4_expert_grouped(
                d_h_lat, d_moe_grp_slots, d_moe_grp_offsets, d_moe_grp_toks, d_moe_grp_ks, d_moe_wts,
                bw.exp_w1, bw.exp_w1_scale, bw.exp_w2, bw.exp_w2_scale,
                d_moe_inter, d_y_lat_f32, d_y_lat,
                T, K_exp, max_active, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                cfg.clamped_relu2_scale, false, stream, d_moe_grp_num_active);
            return;
        }
        launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
            d_h_lat, d_moe_slot_ids, bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
            T, cfg.moe.num_experts_per_tok, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
            cfg.clamped_relu2_scale, stream);
        if (do_reap) {
            const size_t out_bytes = (size_t)T * (size_t)cfg.moe.num_experts_per_tok *
                                     (size_t)cfg.moe.expert_latent_dim * sizeof(float);
            nc_cuda_check(cudaMemsetAsync(d_reap_expert_out, 0, out_bytes, stream), "mxfp4_reap_zero_out");
            launch_nemochonk_mxfp4_expert_w2_per_slot(
                d_moe_inter, d_moe_slot_ids, bw.exp_w2, bw.exp_w2_scale,
                d_reap_expert_out,
                T, cfg.moe.num_experts_per_tok, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                stream);
            launch_nemochonk_reap_accum_and_reduce(
                d_reap_expert_out, d_moe_ids, d_moe_wts, d_y_lat,
                d_reap_hits, d_reap_mass_sum, d_reap_saliency_sum,
                bw.spec.moe_idx, cfg.moe.num_experts,
                T, cfg.moe.num_experts_per_tok, cfg.moe.expert_latent_dim,
                tp_plan.e_start, tp_plan.e_count, stream);
        } else {
            launch_nemochonk_mxfp4_expert_w2_accum(
                d_moe_inter, d_moe_slot_ids, d_moe_wts, bw.exp_w2, bw.exp_w2_scale, d_y_lat,
                T, cfg.moe.num_experts_per_tok, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                stream, d_y_lat_f32);
        }
    }
}

void NemoChonkModel::check_rdma_ok() const {
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size > 1 && tp_comm.rdma.active()) {
        if (tp_comm.rdma.faulted()) {
            throw std::runtime_error("NemoChonk Direct ibverbs RDMA AllReduce transport fault");
        }
        uint32_t ab = 0u;
        nc_cuda_check(cudaMemcpy(&ab, tp_comm.rdma.ctrl_abort_dev(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "rdma_abort_chk");
        if (ab != 0u) {
            throw std::runtime_error("NemoChonk Direct ibverbs RDMA AllReduce aborted/timed out");
        }
    }
#endif
}

void NemoChonkModel::allreduce_bf16(__nv_bfloat16* dev_buf, size_t count) {
    if (tp_size <= 1 || count == 0) return;
#ifdef WARPGRID_USE_IBVERBS
    if (tp_comm.rdma.active() && count <= (size_t)tp_comm.rdma.max_elems()) {
        if (tp_comm.rdma.faulted()) {
            throw std::runtime_error("NemoChonk Direct ibverbs RDMA AllReduce transport fault");
        }
        uint16_t* p = reinterpret_cast<uint16_t*>(dev_buf);
        launch_nemochonk_rdma_send_bf16_signal(
            p, tp_comm.rdma.send_dev(), (uint32_t)count,
            DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
            tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_elems_dev(), tp_comm.rdma.ctrl_doorbell_dev(), stream);
        launch_nemochonk_rdma_wait_add_bf16(
            tp_comm.rdma.send_dev(), tp_comm.rdma.recv_dev(), p, (uint32_t)count,
            DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
            tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_done_dev(), tp_comm.rdma.ctrl_abort_dev(), stream);
        return;
    }
#endif
    tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(dev_buf), count, stream);
}

void NemoChonkModel::linear_proj(int T, const __nv_bfloat16* x, const NemoChonkLinearWeight& W, __nv_bfloat16* y) {
    if (W.is_nvfp4() && (T <= 8 || W.bf16 == nullptr)) {
        for (int off = 0; off < T; off += 8) {
            const int cur_m = std::min(8, T - off);
            launch_nvfp4_w4a16_gemm(
                x + (size_t)off * (size_t)W.cols,
                W.nvfp4, W.nvfp4_scale,
                y + (size_t)off * (size_t)W.rows,
                nullptr, cur_m, W.rows, W.cols, stream);
        }
        return;
    }
    if (W.is_exl3()) {
        if (T >= 32) {
            uint16_t* xh_f16 = reinterpret_cast<uint16_t*>(d_exl3_xh);
            cuda_exl3::launch_hadamard128_pre_bf16_to_f16(
                reinterpret_cast<const uint16_t*>(x), W.exl3_suh, xh_f16, (uint32_t)T, (uint32_t)W.cols, stream);
            cuda_exl3::launch_exl3_prefill_dense_f16_to_bf16(
                xh_f16, W.exl3_trellis, W.exl3_svh, reinterpret_cast<uint16_t*>(y),
                (uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols, W.exl3_bits, stream, false, W.exl3_n_major);
            return;
        }
        cuda_exl3::launch_exl3_gemv_from_bf16(
            reinterpret_cast<const uint16_t*>(x), W.exl3_trellis, W.exl3_suh, W.exl3_svh,
            d_exl3_xh, d_exl3_y_f32, (uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols, W.exl3_bits, stream, W.exl3_n_major);
        launch_nemochonk_f32_to_bf16(d_exl3_y_f32, y, T * W.rows, stream);
        return;
    }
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
    if (lm_head.is_exl3()) {
        if (T >= 32) {
            uint16_t* xh_f16 = reinterpret_cast<uint16_t*>(d_exl3_xh);
            cuda_exl3::launch_hadamard128_pre_bf16_to_f16(
                reinterpret_cast<const uint16_t*>(x), lm_head.exl3_suh, xh_f16, (uint32_t)T, (uint32_t)lm_head.cols, stream);
            cuda_exl3::launch_exl3_prefill_dense_f16_to_f32(
                xh_f16, lm_head.exl3_trellis, lm_head.exl3_svh, y,
                (uint32_t)T, (uint32_t)lm_head.rows, (uint32_t)lm_head.cols, lm_head.exl3_bits, stream, false);
            return;
        }
        cuda_exl3::launch_exl3_gemv_from_bf16(
            reinterpret_cast<const uint16_t*>(x), lm_head.exl3_trellis, lm_head.exl3_suh, lm_head.exl3_svh,
            d_exl3_xh, y, (uint32_t)T, (uint32_t)lm_head.rows, (uint32_t)lm_head.cols, lm_head.exl3_bits, stream, lm_head.exl3_n_major);
        return;
    }
    if (lm_head.is_mxfp8()) {
        launch_nemochonk_mxfp8_linear_f32(x, lm_head.fp8, lm_head.scale_f32, lm_head.scale_u8, y, T, lm_head.rows, lm_head.cols, stream);
        return;
    }
    linear_bf16_to_f32(T, x, lm_head.bf16, y, lm_head.rows, lm_head.cols);
}

void NemoChonkModel::mtp_draft_lm_head_proj(int T, const __nv_bfloat16* x, float* y) {
    const auto& dh = mtp.draft_head;
    if (dh.rows > 0) {
        if (dh.d_q4_w != nullptr) {
            launch_nemochonk_q4_linear_f32(x, dh.d_q4_w, dh.d_q4_sc, y, T, dh.rows, dh.cols, stream);
            return;
        }
        if (dh.exl3_hot.is_exl3()) {
            if (T >= 32) {
                uint16_t* xh_f16 = reinterpret_cast<uint16_t*>(d_exl3_xh);
                cuda_exl3::launch_hadamard128_pre_bf16_to_f16(
                    reinterpret_cast<const uint16_t*>(x), dh.exl3_hot.exl3_suh, xh_f16, (uint32_t)T, (uint32_t)dh.exl3_hot.cols, stream);
                cuda_exl3::launch_exl3_prefill_dense_f16_to_f32(
                    xh_f16, dh.exl3_hot.exl3_trellis, dh.exl3_hot.exl3_svh, y,
                    (uint32_t)T, (uint32_t)dh.exl3_hot.rows, (uint32_t)dh.exl3_hot.cols, dh.exl3_hot.exl3_bits, stream, false);
                return;
            }
            cuda_exl3::launch_exl3_gemv_from_bf16(
                reinterpret_cast<const uint16_t*>(x), dh.exl3_hot.exl3_trellis, dh.exl3_hot.exl3_suh, dh.exl3_hot.exl3_svh,
                d_exl3_xh, y, (uint32_t)T, (uint32_t)dh.exl3_hot.rows, (uint32_t)dh.exl3_hot.cols, dh.exl3_hot.exl3_bits, stream, dh.exl3_hot.exl3_n_major);
            return;
        }
    }
    lm_head_proj(T, x, y);
}

void NemoChonkModel::run_mtp_draft_argmax(const __nv_bfloat16* x, int32_t* d_out_tok) {
    const auto& dh = mtp.draft_head;
    if (dh.rows > 0) {
        mtp_draft_lm_head_proj(1, x, d_logits_local);
        launch_nemochonk_argmax_f32(d_logits_local, d_out_tok, dh.rows, stream);
        if (!dh.is_identity && dh.d_row_to_vocab != nullptr) {
            launch_nemochonk_map_ids_i32(d_out_tok, dh.d_row_to_vocab, 1, stream);
        }
        return;
    }
    lm_head_proj(1, x, d_logits_local);
    if (tp_size > 1) {
        launch_nemochonk_argmax_f32_local(d_logits_local, d_local_argmax_pair, tp_plan.vocab_local, tp_plan.vocab_start, stream);
        tp_comm.allgather_f32(d_local_argmax_pair, d_all_argmax_pairs, 2, stream);
        launch_nemochonk_argmax_pair_reduce(d_all_argmax_pairs, d_out_tok, tp_size, stream);
    } else {
        launch_nemochonk_argmax_f32(d_logits_local, d_out_tok, cfg.vocab_size, stream);
    }
}

void NemoChonkModel::run_eagle3_fuse_in_place(int T, __nv_bfloat16* d_h, const __nv_bfloat16* taps_base) {
    if (!mtp.has_3tap || d_e3_taps == nullptr || T <= 0) return;
    const __nv_bfloat16* src_taps = (taps_base != nullptr) ? taps_base : d_e3_taps;
    launch_nemochonk_eagle3_build_hcat_bf16(src_taps, d_h, d_e3_hcat, T, cfg.dim, cfg.norm_eps, stream);
    linear_proj(T, d_e3_hcat, mtp.fc_3tap, d_e3_delta);
    launch_nemochonk_residual_add_bf16(d_h, d_e3_delta, nullptr, T * cfg.dim, stream);
}

void NemoChonkModel::run_forward_chunk(
    int T,
    int start_pos,
    const int32_t* d_pos_ptr,
    int slot_id,
    bool compute_logits,
    bool need_full_logits,
    bool save_verify_ckpts,
    bool all_t_logits,
    const int32_t* d_tree_parent_ptr,
    const uint32_t* d_tree_ancestor_mask_ptr) {
    auto& sl = slots[(size_t)slot_id];
    const int D = cfg.dim;
    const int R = cfg.num_residuals;
    const float eps = cfg.norm_eps;
    const int q_dim_loc = tp_plan.gdp_h_local * cfg.gdp.qk_head_dim;
    const int k_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const int v_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim;

    launch_nemochonk_embed_broadcast(d_tok_ids, d_tok_embeddings, d_streams, T, D, R, stream);

    struct PoolChunkReq {
        uint64_t seq = 0u;
        int offset = 0;
        int count = 0;
    };
    for (size_t b = 0; b < blocks.size(); ++b) {
        auto& bw = blocks[b];
        std::vector<PoolChunkReq> pool_chunks;
        bool pool_early_routed = false;
        launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, T, D, R, eps, stream);
        if (mtp.has_3tap && d_e3_taps != nullptr) {
            if ((int)b == kNemoChonkEagle3TapBlock0) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, T, D, 0, eps, stream);
            } else if ((int)b == kNemoChonkEagle3TapBlock1) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, T, D, 1, eps, stream);
            }
        }
        if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.sc_read_logit, bw.sc_norm, d_sc_norm, T, D, R, eps, stream);
            const int peer_max_t = (expert_pool_ != nullptr && tp_rank == 0) ? expert_pool_->max_tokens_for_layer((int)b) : 0;
            if (peer_max_t > 0) {
                const int K_exp = cfg.moe.num_experts_per_tok;
                const int D_lat = cfg.moe.expert_latent_dim;
                linear_bf16_to_f32(T, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
                launch_nemochonk_moe_router_topk(
                    d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                    T, cfg.moe.num_experts, K_exp, cfg.moe.routed_scale,
                    cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                    d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
                linear_proj(T, d_sc_norm, bw.down_proj, d_h_lat);
                h_pool_lat_in_.resize((size_t)T * (size_t)D_lat);
                h_pool_ids_.resize((size_t)T * (size_t)K_exp);
                h_pool_wts_.resize((size_t)T * (size_t)K_exp);
                nc_cuda_check(cudaMemcpyAsync(h_pool_lat_in_.data(), d_h_lat, h_pool_lat_in_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "pool_lat_d2h");
                nc_cuda_check(cudaMemcpyAsync(h_pool_ids_.data(), d_moe_ids, h_pool_ids_.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "pool_ids_d2h");
                nc_cuda_check(cudaMemcpyAsync(h_pool_wts_.data(), d_moe_wts, h_pool_wts_.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "pool_wts_d2h");
                nc_cuda_check(cudaStreamSynchronize(stream), "pool_sync_d2h");
                bool all_submitted = true;
                for (int off = 0; off < T; off += peer_max_t) {
                    const int sub_t = std::min(peer_max_t, T - off);
                    const uint64_t seq = expert_pool_->submit_async(
                        (int)b, sub_t, K_exp,
                        h_pool_lat_in_.data() + (size_t)off * (size_t)D_lat,
                        h_pool_ids_.data() + (size_t)off * (size_t)K_exp,
                        h_pool_wts_.data() + (size_t)off * (size_t)K_exp);
                    if (seq == 0u) {
                        all_submitted = false;
                        break;
                    }
                    pool_chunks.push_back({seq, off, sub_t});
                }
                if (!all_submitted) {
                    h_pool_lat_out_.resize((size_t)T * (size_t)D_lat);
                    for (const auto& ch : pool_chunks) {
                        expert_pool_->await_or_fallback(ch.seq, h_pool_lat_out_.data() + (size_t)ch.offset * (size_t)D_lat, 1);
                    }
                    pool_chunks.clear();
                }
                pool_early_routed = true;
            }
        }

        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            int g = bw.spec.gdp_idx;
            linear_proj(T, d_norm, bw.wq, d_q);
            linear_proj(T, d_norm, bw.wk, d_k);
            linear_proj(T, d_norm, bw.wv, d_v);
            linear_proj(T, d_norm, bw.wo_gate, d_gate);
            linear_proj(T, d_norm, bw.w_decay, d_decay);
            linear_proj(T, d_norm, bw.w_beta, d_beta);

            bool has_ckpts = save_verify_ckpts && (df2_cluster_enabled || mtp.loaded || spec_ngram);
            __nv_bfloat16* qc = has_ckpts ? sl.ckpt_q_conv[(size_t)g] : nullptr;
            __nv_bfloat16* kc = has_ckpts ? sl.ckpt_k_conv[(size_t)g] : nullptr;
            __nv_bfloat16* vc = has_ckpts ? sl.ckpt_v_conv[(size_t)g] : nullptr;
            float* sc = has_ckpts ? sl.ckpt_ssm[(size_t)g] : nullptr;

            if (d_tree_parent_ptr != nullptr && has_ckpts) {
                launch_nemochonk_gdp_conv1d_silu_tree(d_q, bw.q_conv1d, sl.gdp_q_conv[(size_t)g], d_q_conv, d_tree_parent_ptr, T, q_dim_loc, cfg.gdp.conv_kernel_size, stream, qc);
                launch_nemochonk_gdp_conv1d_silu_tree(d_k, bw.k_conv1d, sl.gdp_k_conv[(size_t)g], d_k_conv, d_tree_parent_ptr, T, k_dim_loc, cfg.gdp.conv_kernel_size, stream, kc);
                launch_nemochonk_gdp_conv1d_silu_tree(d_v, bw.v_conv1d, sl.gdp_v_conv[(size_t)g], d_v_conv, d_tree_parent_ptr, T, v_dim_loc, cfg.gdp.conv_kernel_size, stream, vc);

                launch_nemochonk_gdp_recurrence_tree(
                    d_q_conv, d_k_conv, d_v_conv, d_decay, d_beta,
                    bw.A_log, bw.dt_bias, sl.gdp_ssm[(size_t)g], d_attn_out, d_tree_parent_ptr,
                    T, tp_plan.gdp_h_local, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                    cfg.gdp.num_householder, cfg.gdp.has_decay_lower_bound, cfg.gdp.decay_lower_bound, stream, sc);
            } else {
                launch_nemochonk_gdp_conv1d_silu(d_q, bw.q_conv1d, sl.gdp_q_conv[(size_t)g], d_q_conv, T, q_dim_loc, cfg.gdp.conv_kernel_size, stream, qc);
                launch_nemochonk_gdp_conv1d_silu(d_k, bw.k_conv1d, sl.gdp_k_conv[(size_t)g], d_k_conv, T, k_dim_loc, cfg.gdp.conv_kernel_size, stream, kc);
                launch_nemochonk_gdp_conv1d_silu(d_v, bw.v_conv1d, sl.gdp_v_conv[(size_t)g], d_v_conv, T, v_dim_loc, cfg.gdp.conv_kernel_size, stream, vc);

                launch_nemochonk_gdp_recurrence(
                    d_q_conv, d_k_conv, d_v_conv, d_decay, d_beta,
                    bw.A_log, bw.dt_bias, sl.gdp_ssm[(size_t)g], d_attn_out,
                    T, tp_plan.gdp_h_local, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                    cfg.gdp.num_householder, cfg.gdp.has_decay_lower_bound, cfg.gdp.decay_lower_bound, stream, sc);
            }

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
                    T, start_pos, d_pos_ptr, cfg.dsa.n_heads, cfg.dsa.head_dim, cfg.dsa.topk, max_seq_len, stream,
                    nullptr, nullptr, d_tree_ancestor_mask_ptr);
            }

            linear_proj(T, d_norm, bw.wq, d_q);
            linear_proj(T, d_norm, bw.wk, d_k);
            linear_proj(T, d_norm, bw.wv, d_v);

            launch_nemochonk_kv_fp8_cache_write(
                d_k, d_v, sl.dsa_kv_cache[(size_t)d_idx], T, start_pos, d_pos_ptr, cfg.head_dim, 0.0f, stream);

            float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
            size_t dense_mqa_elems = (size_t)T * (size_t)tp_plan.dsa_h_local * (size_t)T;
            size_t idx_scores_bytes = (size_t)max_chunk * (size_t)max_seq_len * sizeof(float);
            if (d_tree_ancestor_mask_ptr == nullptr && start_pos == 0 && d_pos_ptr == nullptr && T >= 32 && T <= cfg.dsa.topk &&
                dense_mqa_elems * (sizeof(float) + sizeof(__nv_bfloat16)) <= idx_scores_bytes) {
                float* s_f32 = d_idx_scores;
                __nv_bfloat16* p_bf16 = reinterpret_cast<__nv_bfloat16*>(s_f32 + dense_mqa_elems);
                float alpha = 1.0f, beta = 0.0f;
                nc_cublas_check(
                    cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        T, T * tp_plan.dsa_h_local, cfg.head_dim,
                        &alpha,
                        d_k, CUDA_R_16BF, cfg.head_dim,
                        d_q, CUDA_R_16BF, cfg.head_dim,
                        &beta,
                        s_f32, CUDA_R_32F, T,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "dsa_dense_qk");
                launch_nemochonk_causal_softmax_f32_to_bf16(
                    s_f32, p_bf16, T, tp_plan.dsa_h_local, attn_scale, stream);
                nc_cublas_check(
                    cublasGemmEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        cfg.head_dim, T * tp_plan.dsa_h_local, T,
                        &alpha,
                        d_v, CUDA_R_16BF, cfg.head_dim,
                        p_bf16, CUDA_R_16BF, T,
                        &beta,
                        d_attn_out, CUDA_R_16BF, cfg.head_dim,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "dsa_dense_pv");
            } else {
                launch_nemochonk_sparse_mqa_attn(
                    d_q, sl.dsa_kv_cache[(size_t)d_idx], d_topk_indices, d_attn_out,
                    T, tp_plan.dsa_h_local, cfg.head_dim, cfg.dsa.topk, attn_scale, stream,
                    nullptr, nullptr, d_dsa_splitk_out, d_dsa_splitk_ml, kDsaSplitkMaxT);
            }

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

            bool used_remote_pool = false;
            const bool tp_pool_sync = (tp_size > 1) && is_peer_owned_layer((int)b);
            auto await_pool_chunks = [&]() -> bool {
                if (pool_chunks.empty()) return false;
                const int D_lat = cfg.moe.expert_latent_dim;
                h_pool_lat_out_.resize((size_t)T * (size_t)D_lat);
                bool all_ok = true;
                for (const auto& ch : pool_chunks) {
                    if (!expert_pool_->await_or_fallback(
                            ch.seq,
                            h_pool_lat_out_.data() + (size_t)ch.offset * (size_t)D_lat,
                            expert_pool_deadline_ms_)) {
                        all_ok = false;
                    }
                }
                if (all_ok) {
                    nc_cuda_check(cudaMemcpyAsync(
                        d_y_lat, h_pool_lat_out_.data(),
                        h_pool_lat_out_.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, stream), "pool_y_h2d");
                }
                return all_ok;
            };
            if (tp_size == 1) {
                if (await_pool_chunks()) {
                    used_remote_pool = true;
                }
            } else if (tp_pool_sync) {
                uint8_t remote_ok = 0u;
                if (tp_rank == 0) {
                    if (await_pool_chunks()) {
                        remote_ok = 1u;
                    }
                    tp_comm.ctrl.broadcast_bytes(&remote_ok, 1);
                } else {
                    tp_comm.ctrl.recv_bytes(&remote_ok, 1);
                }
                if (remote_ok != 0u) {
                    tp_comm.broadcast_u8(
                        d_y_lat,
                        (size_t)T * (size_t)cfg.moe.expert_latent_dim * sizeof(uint16_t),
                        0,
                        stream);
                    used_remote_pool = true;
                }
            }
            if (!used_remote_pool) {
                if (!pool_early_routed) {
                    linear_bf16_to_f32(T, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
                    launch_nemochonk_moe_router_topk(
                        d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                        T, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                        cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                        d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
                    linear_proj(T, d_sc_norm, bw.down_proj, d_h_lat);
                }
                run_moe_routed_experts(bw, T, true);
                allreduce_bf16(d_y_lat, (size_t)T * (size_t)cfg.moe.expert_latent_dim);
            }
            launch_nemochonk_rmsnorm_bf16(
                d_y_lat, bw.routed_norm, d_y_lat_normed, T, cfg.moe.expert_latent_dim, eps, stream);
            linear_proj(T, d_y_lat_normed, bw.up_proj, d_ffn_out);

            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, d_shared_out, bw.ffn_write_logit, bw.ffn_ret_logit,
                T, D, R, cfg.max_forget, stream);
        }
        if (df2.loaded && d_aux_taps) {
            int tap_slot = df2.cfg.tap_slot_for_block((int)b);
            if (tap_slot >= 0) {
                launch_nemochonk_wide_residual_read(
                    d_streams, d_final_read_logit,
                    d_aux_taps + (size_t)tap_slot * (size_t)df2_aux_stride * (size_t)D,
                    T, D, R, stream);
            }
        }
    }

    if (all_t_logits && (df2_cluster_enabled || mtp.loaded || spec_ngram)) {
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
        if (mtp.has_3tap) {
            run_eagle3_fuse_in_place(T, d_verify_h);
        }
        return;
    }

    if (mtp.loaded && !save_verify_ckpts && (T > 1 || d_pos_ptr == nullptr)) {
        launch_nemochonk_wide_residual_read_rmsnorm(d_streams, d_final_read_logit, d_final_norm, d_mtp_h, T, D, R, eps, stream);
        if (compute_logits) {
            lm_head_proj(1, d_mtp_h + (size_t)(T - 1) * (size_t)D, d_logits_local);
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
        if (mtp.has_3tap) {
            run_eagle3_fuse_in_place(T, d_mtp_h);
        }
        if (start_pos > 0) {
            run_mtp_kv_commit(1, start_pos - 1, d_tok_ids, sl.mtp_last_hidden, slot_id);
        }
        if (T > 1) {
            run_mtp_kv_commit(T - 1, start_pos, d_tok_ids + 1, d_mtp_h, slot_id);
        }
        nc_cuda_check(cudaMemcpyAsync(
            sl.mtp_last_hidden,
            d_mtp_h + (size_t)(T - 1) * (size_t)D,
            (size_t)D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream), "mtp_save_last_h");
        return;
    }

    if (compute_logits) {
        const __nv_bfloat16* last_stream = d_streams + (int64_t)(T - 1) * R * D;
        launch_nemochonk_wide_residual_read_rmsnorm(last_stream, d_final_read_logit, d_final_norm, d_norm, 1, D, R, eps, stream);
        lm_head_proj(1, d_norm, d_logits_local);
        if (mtp.loaded && d_pos_ptr == nullptr) {
            if (mtp.has_3tap && d_e3_taps != nullptr) {
                run_eagle3_fuse_in_place(1, d_norm, d_e3_taps + (size_t)(T - 1) * 3u * (size_t)D);
            }
            nc_cuda_check(cudaMemcpyAsync(sl.mtp_last_hidden, d_norm, (size_t)D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "mtp_save_h1");
        }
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

void NemoChonkModel::flush_mtp_tap_ring(int slot_id) {
    if (!supports_mtp_tap_ring() || slot_id < 0 || slot_id >= max_slots) return;
    auto& sl = slots[(size_t)slot_id];
    if (sl.mtp_ring.empty() || !sl.mtp_tap_ring) return;
    const int D = cfg.dim;
    MtpTapRingFlushSegment segs[kMtpTapRingCap];
    const int n_seg = sl.mtp_ring.plan_flush(segs, kMtpTapRingCap);
    for (int s = 0; s < n_seg; ++s) {
        const auto& seg = segs[s];
        const int N = seg.len;
        if (N <= 0) continue;
        nc_cuda_check(cudaMemcpyAsync(
            d_tok_ids,
            sl.mtp_ring.tokens + seg.ring_start,
            (size_t)N * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream), "mtp_ring_toks");
        launch_nemochonk_mtp_tap_ring_extract_h(
            sl.mtp_tap_ring, d_mtp_h, seg.ring_start, N, D, mtp.has_3tap, stream);
        if (mtp.has_3tap) {
            run_eagle3_fuse_in_place(
                N, d_mtp_h, sl.mtp_tap_ring + (size_t)seg.ring_start * 3u * (size_t)D);
        }
        if (seg.first_pos > 0) {
            nc_cuda_check(cudaMemcpyAsync(
                d_mixer_out, sl.mtp_last_hidden,
                (size_t)D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream), "mtp_ring_prev0");
            if (N > 1) {
                nc_cuda_check(cudaMemcpyAsync(
                    d_mixer_out + (size_t)D, d_mtp_h,
                    (size_t)(N - 1) * (size_t)D * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream), "mtp_ring_prevN");
            }
            run_mtp_kv_commit(N, seg.first_pos - 1, d_tok_ids, d_mixer_out, slot_id);
        } else if (N > 1) {
            run_mtp_kv_commit(N - 1, 0, d_tok_ids + 1, d_mtp_h, slot_id);
        }
        nc_cuda_check(cudaMemcpyAsync(
            sl.mtp_last_hidden,
            d_mtp_h + (size_t)(N - 1) * (size_t)D,
            (size_t)D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream), "mtp_ring_last_h");
    }
    sl.mtp_ring.mark_flushed();
}

void NemoChonkModel::record_mtp_tap_ring_batch(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    int B) {
    if (!supports_mtp_tap_ring() || B <= 0 || !d_mtp_tap_ring_ptrs || !d_mtp_ring_widx) return;
    std::vector<int32_t> h_widx((size_t)B, -1);
    bool any_push = false;
    for (int b = 0; b < B; ++b) {
        const int sid = h_slots[b];
        if (sid >= 0 && sid < max_slots) {
            auto& sl = slots[(size_t)sid];
            if (sl.mtp_context_valid && sl.mtp_tap_ring) {
                h_widx[(size_t)b] = sl.mtp_ring.push_slot(h_tokens[b], h_positions[b]);
                if (h_widx[(size_t)b] >= 0) any_push = true;
            }
        }
    }
    if (!any_push) return;
    nc_cuda_check(cudaMemcpyAsync(
        d_mtp_ring_widx, h_widx.data(),
        (size_t)B * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream), "mtp_ring_widx");
    launch_nemochonk_mtp_tap_ring_push_batch(
        d_e3_taps, d_norm, d_mtp_tap_ring_ptrs, d_batch_slots, d_mtp_ring_widx,
        B, cfg.dim, mtp.has_3tap, stream);
}

void NemoChonkModel::run_mtp_kv_commit(
    int T,
    int mtp_pos,
    const int32_t* d_toks,
    const __nv_bfloat16* d_prev_h,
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
    linear_proj(T, d_norm, ml.idx_wk, d_idx_k);
    launch_nemochonk_indexer_k_norm_cache_write(
        d_idx_k, ml.idx_k_norm_w, ml.idx_k_norm_b, sl.mtp_idx_k_cache,
        T, mtp_pos, d_mtp_pos_ptr, cfg.mtp.dsa_head_dim, cfg.mtp.dsa_norm_eps, 1e-10f, stream);

    linear_proj(T, d_norm, ml.wk, d_k);
    linear_proj(T, d_norm, ml.wv, d_v);
    launch_nemochonk_kv_fp8_cache_write(
        d_k, d_v, sl.mtp_kv_cache, T, mtp_pos, d_mtp_pos_ptr, cfg.head_dim, 0.0f, stream);
}

void NemoChonkModel::run_mtp_step(
    int T,
    int mtp_pos,
    const int32_t* d_toks,
    const __nv_bfloat16* d_prev_h,
    __nv_bfloat16* d_out_h,
    int32_t* d_out_tok,
    int slot_id,
    const int32_t* d_mtp_pos_ptr,
    const uint32_t* d_tree_ancestor_mask_ptr) {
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
    if (ml.sc_norm) {
        launch_nemochonk_rmsnorm_bf16(d_mtp_res, ml.sc_norm, d_sc_norm, T, D, eps, stream);
    }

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
        T, mtp_pos, d_mtp_pos_ptr, cfg.mtp.dsa_n_heads, cfg.mtp.dsa_head_dim, cfg.mtp.dsa_topk, max_seq_len, stream,
        nullptr, nullptr, d_tree_ancestor_mask_ptr);

    linear_proj(T, d_norm, ml.wq, d_q);
    linear_proj(T, d_norm, ml.wk, d_k);
    linear_proj(T, d_norm, ml.wv, d_v);

    launch_nemochonk_kv_fp8_cache_write(
        d_k, d_v, sl.mtp_kv_cache, T, mtp_pos, d_mtp_pos_ptr, cfg.head_dim, 0.0f, stream);

    float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
    launch_nemochonk_sparse_mqa_attn(
        d_q, sl.mtp_kv_cache, d_topk_indices, d_attn_out,
        T, tp_plan.dsa_h_local, cfg.head_dim, cfg.mtp.dsa_topk, attn_scale, stream,
        nullptr, nullptr, d_dsa_splitk_out, d_dsa_splitk_ml, kDsaSplitkMaxT);

    linear_proj(T, d_attn_out, ml.wo, d_mixer_out);
    allreduce_bf16(d_mixer_out, (size_t)T * (size_t)D);
    launch_nemochonk_residual_add_bf16(d_mtp_res, d_mixer_out, nullptr, T * D, stream);

    launch_nemochonk_rmsnorm_bf16(d_mtp_res, ml.ffn_norm, d_norm, T, D, eps, stream);
    linear_proj(T, d_norm, ml.shared_w1, d_dense_inter);
    launch_nemochonk_clamped_relu2_bf16(d_dense_inter, T * tp_plan.shared_i_local, cfg.clamped_relu2_scale, stream);
    linear_proj(T, d_dense_inter, ml.shared_w2, d_shared_out);
    allreduce_bf16(d_shared_out, (size_t)T * (size_t)D);

    const __nv_bfloat16* moe_in = ml.sc_norm ? d_sc_norm : d_norm;
    linear_bf16_to_f32(T, moe_in, ml.gate_w, d_router_logits, mtp.num_experts, D);
    launch_nemochonk_moe_router_topk(
        d_router_logits, ml.router_biases, d_moe_ids, d_moe_wts,
        T, mtp.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
        cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
        d_moe_slot_ids, mtp.e_start, mtp.e_count);
    linear_proj(T, moe_in, ml.down_proj, d_h_lat);
    run_moe_routed_experts(ml, T, true, false, mtp.e_start, mtp.e_count);
    allreduce_bf16(d_y_lat, (size_t)T * (size_t)cfg.moe.expert_latent_dim);
    launch_nemochonk_rmsnorm_bf16(
        d_y_lat, ml.routed_norm, d_y_lat_normed, T, cfg.moe.expert_latent_dim, eps, stream);
    linear_proj(T, d_y_lat_normed, ml.up_proj, d_ffn_out);

    launch_nemochonk_residual_add_bf16(d_mtp_res, d_ffn_out, d_shared_out, T * D, stream);
    if (d_out_h && d_out_h != d_mtp_res) {
        launch_nemochonk_rmsnorm_bf16(d_mtp_res, mtp.norm_out, d_out_h, T, D, eps, stream);
    }
    if (d_out_tok && d_out_h) {
        run_mtp_draft_argmax(d_out_h, d_out_tok);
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
            check_rdma_ok();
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
        check_rdma_ok();
    }
}

void NemoChonkModel::run_mtp_topk16(int M) {
    constexpr int kTopK = 16;
    const auto& dh = mtp.draft_head;
    if (dh.rows > 0) {
        dflash2_cuda::launch_topk_f32(
            d_logits_local, d_mtp_top_vals, d_mtp_top_ids, nullptr,
            M, dh.rows, kTopK, stream, 0);
        if (!dh.is_identity && dh.d_row_to_vocab != nullptr) {
            launch_nemochonk_map_ids_i32(d_mtp_top_ids, dh.d_row_to_vocab, M * kTopK, stream);
        }
        return;
    }
    dflash2_cuda::launch_topk_f32(
        d_logits_local, d_mtp_top_vals, d_mtp_top_ids, nullptr,
        M, tp_plan.vocab_local, kTopK, stream, tp_plan.vocab_start);
    if (tp_size > 1) {
        dflash2_cuda::launch_pack_topk_f32(d_mtp_top_vals, d_mtp_top_ids, d_mtp_top_packed, M * kTopK, stream);
        tp_comm.allgather_f32(d_mtp_top_packed, d_mtp_top_all, (size_t)M * kTopK * 2, stream);
        dflash2_cuda::launch_merge_topk_f32(d_mtp_top_all, d_mtp_top_vals, d_mtp_top_ids, M, kTopK, tp_size, stream);
    }
}

void NemoChonkModel::execute_draft_sampled_local(
    int32_t anchor_tok,
    int anchor_pos,
    int num_mtp,
    const DFlash2SelectParams& sel_params,
    int32_t* h_out_drafts,
    DraftTokenDist* h_out_q,
    int slot_id) {
    if (!mtp.loaded || num_mtp <= 0) return;
    const int total_steps = std::min(num_mtp, kMaxVerifyT - 1);
    auto& sl = slots[(size_t)slot_id];
    sl.last_draft_skipped_mtp = false;

    int32_t h_pos[kMaxVerifyT];
    for (int i = 0; i < total_steps; ++i) h_pos[i] = std::max(0, anchor_pos - 1 + i);
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtps_tok");
    nc_cuda_check(cudaMemcpyAsync(d_mtp_pos, h_pos, (size_t)total_steps * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtps_pos");
    nc_cuda_check(cudaMemcpyAsync(d_mtp_sel_params, &sel_params, sizeof(DFlash2SelectParams), cudaMemcpyHostToDevice, stream), "mtps_sel");

    if (use_cuda_graph && cold_plan.n_cold == 0 && total_steps >= 1 && total_steps < kMaxVerifyT) {
        if (!sl.mtp_sampled_draft_graph_captured[total_steps]) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "mtps_g_begin");
            for (int i = 0; i < total_steps; ++i) {
                const int32_t* in_tok = (i == 0) ? d_tok_ids : (d_mtp_tok + (i - 1));
                const __nv_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
                run_mtp_step(1, 0, in_tok, prev_h, d_mtp_h, nullptr, slot_id, d_mtp_pos + i);
                mtp_draft_lm_head_proj(1, d_mtp_h, d_logits_local);
                run_mtp_topk16(1);
                launch_nemochonk_mtp_sample_step(
                    d_mtp_top_vals, d_mtp_top_ids, d_mtp_tok + i, d_mtp_q_out + i,
                    d_mtp_sel_params, i, 16, stream);
            }
            nc_cuda_check(cudaStreamEndCapture(stream, &sl.mtp_sampled_draft_graphs[total_steps]), "mtps_g_end");
            nc_cuda_check(cudaGraphInstantiate(&sl.mtp_sampled_draft_graph_execs[total_steps], sl.mtp_sampled_draft_graphs[total_steps], nullptr, nullptr, 0), "mtps_g_inst");
            sl.mtp_sampled_draft_graph_captured[total_steps] = true;
        }
        nc_cuda_check(cudaGraphLaunch(sl.mtp_sampled_draft_graph_execs[total_steps], stream), "mtps_g_launch");
    } else {
        for (int i = 0; i < total_steps; ++i) {
            const int32_t* in_tok = (i == 0) ? d_tok_ids : (d_mtp_tok + (i - 1));
            const __nv_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
            run_mtp_step(1, h_pos[i], in_tok, prev_h, d_mtp_h, nullptr, slot_id);
            mtp_draft_lm_head_proj(1, d_mtp_h, d_logits_local);
            run_mtp_topk16(1);
            launch_nemochonk_mtp_sample_step(
                d_mtp_top_vals, d_mtp_top_ids, d_mtp_tok + i, d_mtp_q_out + i,
                d_mtp_sel_params, i, 16, stream);
        }
    }
    if (h_out_drafts) {
        nc_cuda_check(cudaMemcpyAsync(h_out_drafts, d_mtp_tok, (size_t)total_steps * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "mtps_out_d");
        if (h_out_q) {
            nc_cuda_check(cudaMemcpyAsync(h_out_q, d_mtp_q_out, (size_t)total_steps * sizeof(DraftTokenDist), cudaMemcpyDeviceToHost, stream), "mtps_out_q");
        }
        nc_cuda_check(cudaStreamSynchronize(stream), "mtps_sync");
        check_rdma_ok();
    }
}

void NemoChonkModel::execute_draft_mtp_tree_local(
    int32_t anchor_tok,
    int anchor_pos,
    int tree_size,
    const DFlash2SelectParams* sel_params,
    DFlash2TreeResult* h_out_tree,
    int slot_id) {
    if (!mtp.loaded || tree_size < 2 || tree_size > kMaxMtpTreeNodes) return;
    auto& sl = slots[(size_t)slot_id];
    sl.last_draft_skipped_mtp = false;

    const int sz = std::clamp(tree_size, 2, kMaxMtpTreeNodes);
    const auto topo = nemochonk_mtp_tree_topology(sz);
    const int base0 = std::max(0, anchor_pos - 1);
    int32_t h_pos[3] = {base0, base0 + 1, base0 + 2};
    DFlash2SelectParams sp{};
    if (sel_params) {
        sp = *sel_params;
    } else {
        sp.inv_temp = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.min_p = 0.0f;
        sp.keyed_seed = 0ULL;
    }
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtpt_tok");
    nc_cuda_check(cudaMemcpyAsync(d_mtp_pos, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice, stream), "mtpt_pos");
    nc_cuda_check(cudaMemcpyAsync(d_mtp_sel_params, &sp, sizeof(DFlash2SelectParams), cudaMemcpyHostToDevice, stream), "mtpt_sel");

    auto run_body = [&](bool use_dev_pos) {
        run_mtp_step(1, base0, d_tok_ids, sl.mtp_last_hidden, d_mtp_tree_h0, nullptr, slot_id, use_dev_pos ? (d_mtp_pos + 0) : nullptr);
        mtp_draft_lm_head_proj(1, d_mtp_tree_h0, d_logits_local);
        run_mtp_topk16(1);
        launch_nemochonk_mtp_tree_select_step0(
            d_tok_ids, d_mtp_top_vals, d_mtp_top_ids, d_mtp_tree_h0,
            d_mtp_step1_toks, d_mtp_step1_h, d_mtp_tree_out, d_mtp_sel_params,
            sz, 16, cfg.dim, stream);
        if (topo.step1_batch > 0) {
            const uint32_t* s1_mask = (topo.step1_batch == 2) ? d_mtp_step1_amask : nullptr;
            run_mtp_step(
                topo.step1_batch, base0 + 1, d_mtp_step1_toks, d_mtp_step1_h,
                d_mtp_tree_h1, nullptr, slot_id, use_dev_pos ? (d_mtp_pos + 1) : nullptr, s1_mask);
            mtp_draft_lm_head_proj(topo.step1_batch, d_mtp_tree_h1, d_logits_local);
            run_mtp_topk16(topo.step1_batch);
            launch_nemochonk_mtp_tree_select_step1(
                d_mtp_top_vals, d_mtp_top_ids, d_mtp_step2_tok, d_mtp_tree_out,
                d_mtp_sel_params, sz, 16, stream);
        }
        if (sz >= 6) {
            run_mtp_step(
                1, base0 + 2, d_mtp_step2_tok, d_mtp_tree_h1,
                d_mtp_tree_h2, nullptr, slot_id, use_dev_pos ? (d_mtp_pos + 2) : nullptr);
            mtp_draft_lm_head_proj(1, d_mtp_tree_h2, d_logits_local);
            run_mtp_topk16(1);
            launch_nemochonk_mtp_tree_select_step2(
                d_mtp_top_vals, d_mtp_top_ids, d_mtp_tree_out,
                d_mtp_sel_params, sz, 16, stream);
        }
    };

    if (use_cuda_graph && cold_plan.n_cold == 0) {
        if (!sl.mtp_tree_draft_graph_captured[sz]) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "mtpt_g_begin");
            run_body(true);
            nc_cuda_check(cudaStreamEndCapture(stream, &sl.mtp_tree_draft_graphs[sz]), "mtpt_g_end");
            nc_cuda_check(cudaGraphInstantiate(&sl.mtp_tree_draft_graph_execs[sz], sl.mtp_tree_draft_graphs[sz], nullptr, nullptr, 0), "mtpt_g_inst");
            sl.mtp_tree_draft_graph_captured[sz] = true;
        }
        nc_cuda_check(cudaGraphLaunch(sl.mtp_tree_draft_graph_execs[sz], stream), "mtpt_g_launch");
    } else {
        run_body(false);
    }

    if (h_out_tree) {
        nc_cuda_check(cudaMemcpyAsync(h_out_tree, d_mtp_tree_out, sizeof(DFlash2TreeResult), cudaMemcpyDeviceToHost, stream), "mtpt_out");
        nc_cuda_check(cudaStreamSynchronize(stream), "mtpt_sync");
        check_rdma_ok();
    }
}

int NemoChonkModel::draft_mtp_sampled_tokens(
    int32_t anchor_tok,
    int anchor_pos,
    int num_draft,
    const DFlash2SelectParams& sel_params,
    int32_t* h_out_drafts,
    DraftTokenDist* h_out_q,
    int slot_id) {
    const int max_k = std::max(0, verify_cp_width - 1);
    if (!mtp.loaded || df2.loaded || num_draft <= 0 || max_k <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    auto& sl = slots[(size_t)slot_id];
    if (!sl.mtp_context_valid) return 0;
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    const int k = std::min(num_draft, max_k);
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkDraft;
        cmd.T = k;
        cmd.start_pos = anchor_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = 1;
        cmd.encoder_only = 1;
        bcast_tp_cmd(cmd, &anchor_tok, 1);
        tp_comm.ctrl.broadcast_bytes(&sel_params, sizeof(DFlash2SelectParams));
    }
    execute_draft_sampled_local(anchor_tok, anchor_pos, k, sel_params, h_out_drafts, h_out_q, slot_id);
    return k;
}

int NemoChonkModel::draft_mtp_tree(
    int32_t anchor_tok,
    int anchor_pos,
    int tree_size,
    DFlash2TreeResult* h_out_tree,
    int slot_id,
    const DFlash2SelectParams* sel_params) {
    if (!mtp.loaded || df2.loaded || !h_out_tree || slot_id < 0 || slot_id >= max_slots) return 0;
    auto& sl = slots[(size_t)slot_id];
    if (!sl.mtp_context_valid) return 0;
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    const int max_tree = std::min(verify_cp_width > 0 ? verify_cp_width : kMaxMtpTreeNodes, kMaxMtpTreeNodes);
    const int sz = std::clamp(tree_size, 2, max_tree);
    if (!nemochonk_mtp_tree_can_draft(anchor_pos, sz, max_seq_len)) return 0;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkDraftTree;
        cmd.T = sz;
        cmd.start_pos = anchor_pos;
        cmd.slot_id = slot_id;
        cmd.suffix_origin = sz;
        cmd.n_toks = 1;
        cmd.encoder_only = (sel_params != nullptr) ? 1 : 0;
        bcast_tp_cmd(cmd, &anchor_tok, 1);
        if (sel_params != nullptr) {
            tp_comm.ctrl.broadcast_bytes(sel_params, sizeof(DFlash2SelectParams));
        }
    }
    execute_draft_mtp_tree_local(anchor_tok, anchor_pos, sz, sel_params, h_out_tree, slot_id);
    return sz;
}

void NemoChonkModel::execute_verify_local(
    const int32_t* h_tokens,
    int T,
    int start_pos,
    int32_t* h_out_tokens,
    int slot_id) {
    const int max_tv = (verify_cp_width > 0) ? verify_cp_width : 1;
    int Tv = std::min(T, max_tv);
    auto& sl = slots[(size_t)slot_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    sl.verify_pending = true;
    sl.chain_draft_valid = false;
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
        check_rdma_ok();
    }
}

void NemoChonkModel::execute_verify_logits_local(
    const int32_t* h_tokens,
    int T,
    int start_pos,
    float* h_logits_out,
    int slot_id) {
    const int max_tv = (verify_cp_width > 0) ? verify_cp_width : 1;
    int Tv = std::min(T, max_tv);
    auto& sl = slots[(size_t)slot_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    sl.verify_pending = true;
    sl.chain_draft_valid = false;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, Tv);
    }
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)Tv * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtp_vlogits_toks");
    if (use_cuda_graph && cold_plan.n_cold == 0 && Tv >= 2 && Tv <= kMaxVerifyT) {
        int32_t pos_val = start_pos;
        nc_cuda_check(cudaMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "vlg_g_pos");
        if (!sl.verify_logits_graph_captured[Tv]) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "vlg_g_begin");
            run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, true, true, true);
            nc_cuda_check(cudaStreamEndCapture(stream, &sl.verify_logits_graphs[Tv]), "vlg_g_end");
            nc_cuda_check(cudaGraphInstantiate(&sl.verify_logits_graph_execs[Tv], sl.verify_logits_graphs[Tv], nullptr, nullptr, 0), "vlg_g_inst");
            sl.verify_logits_graph_captured[Tv] = true;
        }
        nc_cuda_check(cudaGraphLaunch(sl.verify_logits_graph_execs[Tv], stream), "vlg_g_launch");
    } else {
        run_forward_chunk(Tv, start_pos, nullptr, slot_id, true, true, true, true);
    }
    if (tp_size > 1) {
        for (int t = 0; t < Tv; ++t) {
            tp_comm.allgather_f32(
                d_logits_local + (size_t)t * (size_t)tp_plan.vocab_local,
                d_logits,
                (size_t)tp_plan.vocab_local,
                stream);
            if (h_logits_out) {
                nc_cuda_check(cudaMemcpyAsync(
                    h_logits_out + (size_t)t * (size_t)cfg.vocab_size,
                    d_logits,
                    (size_t)cfg.vocab_size * sizeof(float),
                    cudaMemcpyDeviceToHost, stream), "mtp_vlogits_copy_tp");
            }
        }
    } else if (h_logits_out) {
        nc_cuda_check(cudaMemcpyAsync(
            h_logits_out,
            d_logits_local,
            (size_t)Tv * (size_t)cfg.vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, stream), "mtp_vlogits_copy");
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "mtp_vlogits_sync");
    check_rdma_ok();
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
    const int max_tv = (verify_cp_width > 0) ? verify_cp_width : 1;
    int Tv = std::min(T, max_tv);
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::SampledExtract;
        cmd.T = Tv;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = Tv;
        bcast_tp_cmd(cmd, h_tokens, Tv);
    }
    std::vector<float> fallback_logits;
    float* logits_ptr = h_verify_logits_pinned;
    if (!logits_ptr) {
        fallback_logits.resize((size_t)Tv * (size_t)cfg.vocab_size);
        logits_ptr = fallback_logits.data();
    }
    execute_verify_logits_local(h_tokens, Tv, start_pos, logits_ptr, slot_id);
    return speculative_verify_sequence(
        logits_ptr,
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

void NemoChonkModel::execute_verify_commit_draft_local(
    const int32_t* h_verify_in,
    int T,
    int start_pos,
    int next_B,
    int32_t* h_verify_out,
    int32_t* h_next_drafts,
    int slot_id) {
    auto& sl = slots[(size_t)slot_id];
    sl.verify_pending = false;
    sl.last_draft_skipped_mtp = false;
    sl.chain_draft_valid = false;

    const int D = cfg.dim;
    const int k = T - 1;
    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const int q_elems = tp_plan.gdp_h_local * cfg.gdp.qk_head_dim * conv_state_len;
    const int k_elems = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim * conv_state_len;
    const int v_elems = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim * conv_state_len;
    const int ssm_elems = tp_plan.gdp_h_local * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;

    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_verify_in, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtpc_toks");
    int32_t pos_val = start_pos;
    nc_cuda_check(cudaMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "mtpc_pos");

    if (!sl.mtp_chain_graph_captured[T][next_B]) {
        nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "mtpc_g_begin");
        run_forward_chunk(T, 0, d_verify_pos, slot_id, true, false, true, true);
        launch_nemochonk_mtp_greedy_accept_and_setup(
            d_tok_ids, d_verify_argmax, d_verify_pos, d_verify_h,
            d_chain_acc, d_chain_emitted, d_chain_next_anchor, d_chain_mtp_pos,
            sl.mtp_last_hidden, T, next_B, D, stream);
        if (cfg.num_gdp_blocks > 0) {
            launch_nemochonk_gdp_rollback_from_device(
                d_chain_acc, T, cfg.num_gdp_blocks,
                sl.d_gdp_q_arr, sl.d_ckpt_q_arr, q_elems,
                sl.d_gdp_k_arr, sl.d_ckpt_k_arr, k_elems,
                sl.d_gdp_v_arr, sl.d_ckpt_v_arr, v_elems,
                sl.d_gdp_ssm_arr, sl.d_ckpt_ssm_arr, ssm_elems, stream);
        }
        if (k > 0) {
            run_mtp_kv_commit(k, 0, d_tok_ids + 1, d_verify_h, slot_id, d_verify_pos);
        }
        for (int i = 0; i < next_B; ++i) {
            const int32_t* in_tok = (i == 0) ? d_chain_next_anchor : (d_mtp_tok + (i - 1));
            const __nv_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
            run_mtp_step(1, 0, in_tok, prev_h, d_mtp_h, d_mtp_tok + i, slot_id, d_chain_mtp_pos + i);
        }
        nc_cuda_check(cudaStreamEndCapture(stream, &sl.mtp_chain_graphs[T][next_B]), "mtpc_g_end");
        nc_cuda_check(cudaGraphInstantiate(&sl.mtp_chain_graph_execs[T][next_B], sl.mtp_chain_graphs[T][next_B], nullptr, nullptr, 0), "mtpc_g_inst");
        sl.mtp_chain_graph_captured[T][next_B] = true;
    }
    nc_cuda_check(cudaGraphLaunch(sl.mtp_chain_graph_execs[T][next_B], stream), "mtpc_g_launch");

    if (h_verify_out) {
        nc_cuda_check(cudaMemcpyAsync(h_verify_out, d_verify_argmax, (size_t)T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "mtpc_out_v");
        if (next_B > 0 && h_next_drafts) {
            nc_cuda_check(cudaMemcpyAsync(h_next_drafts, d_mtp_tok, (size_t)next_B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "mtpc_out_d");
        }
        nc_cuda_check(cudaStreamSynchronize(stream), "mtpc_sync");
        check_rdma_ok();
    }
}

bool NemoChonkModel::forward_verify_commit_draft(
    const int32_t* h_verify_in,
    int T,
    int start_pos,
    int next_B,
    int32_t* h_verify_out,
    int32_t* h_next_drafts,
    float* h_next_probs,
    int slot_id) {
    (void)h_next_probs;
    if (!mtp.loaded || df2.loaded || spec_ngram || !use_cuda_graph || cold_plan.n_cold > 0) return false;
    if (!h_verify_in || !h_verify_out || slot_id < 0 || slot_id >= max_slots) return false;
    const int max_tv = (verify_cp_width > 0) ? verify_cp_width : 1;
    if (T < 2 || T > max_tv || T > kMaxVerifyT) return false;
    auto& sl = slots[(size_t)slot_id];
    if (!sl.mtp_context_valid || sl.last_draft_skipped_mtp) return false;
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    if (start_pos < 0 || start_pos + T > max_seq_len) return false;
    const int safe_next_b = nemochonk_mtp_chain_next_b(start_pos, T, std::min(next_B, kMaxVerifyT - 1), max_seq_len);
    if (next_B > 0 && safe_next_b < next_B) return false;
    if (safe_next_b > 0 && !h_next_drafts) return false;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardVerifyCommitDraft;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.suffix_origin = safe_next_b;
        cmd.n_toks = T;
        bcast_tp_cmd(cmd, h_verify_in, T);
    }
    execute_verify_commit_draft_local(h_verify_in, T, start_pos, safe_next_b, h_verify_out, h_next_drafts, slot_id);
    return true;
}

void NemoChonkModel::execute_rollback_local(int accepted_len, int slot_id) {
    if ((!df2_cluster_enabled && !mtp.loaded && !spec_ngram) || accepted_len <= 0 || accepted_len > verify_cp_width) return;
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
    const int max_k = std::max(0, verify_cp_width - 1);
    if (df2.loaded) {
        if (!h_out_drafts || num_draft <= 0 || max_k <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
        int nd = std::min(num_draft, std::min(df2.cfg.block_size - 1, max_k));
        if (tp_size > 1 && tp_rank == 0) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::DsparkDraft;
            cmd.T = nd;
            cmd.start_pos = anchor_pos;
            cmd.slot_id = slot_id;
            cmd.n_toks = 1;
            cmd.encoder_only = 0;
            bcast_tp_cmd(cmd, &anchor_tok, 1);
        }
        int got = df2.draft_tokens(anchor_tok, anchor_pos, nd, h_out_drafts, slot_id, nullptr, nullptr);
        check_rdma_ok();
        return got;
    }
    if ((!mtp.loaded && !spec_ngram) || num_draft <= 0 || max_k <= 0) return 0;
    int k = std::min(num_draft, max_k);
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
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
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

void NemoChonkModel::draft_tokens(int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id,
                                  const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    const int max_k = std::max(0, verify_cp_width - 1);
    if (df2.loaded) {
        int nd = std::min(k, std::min(df2.cfg.block_size - 1, max_k));
        if (nd > 0 && tp_size > 1 && tp_rank == 0) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::DsparkDraft;
            cmd.T = nd;
            cmd.start_pos = anchor_pos;
            cmd.slot_id = slot_id;
            cmd.n_toks = 1;
            cmd.encoder_only = (sel_params != nullptr) ? 1 : 0;
            bcast_tp_cmd(cmd, &anchor_tok, 1);
            if (sel_params != nullptr) {
                tp_comm.ctrl.broadcast_bytes(sel_params, sizeof(DFlash2SelectParams));
            }
        }
        int got = (nd > 0) ? df2.draft_tokens(anchor_tok, anchor_pos, nd, h_out_drafts, slot_id, sel_params, h_out_q) : 0;
        if (nd > 0) check_rdma_ok();
        for (int i = got; i < k; ++i) {
            h_out_drafts[i] = anchor_tok;
            if (h_out_q) {
                h_out_q[i].count = 1;
                h_out_q[i].ids[0] = anchor_tok;
                h_out_q[i].probs[0] = 1.0f;
                h_out_q[i].pre_conf = 0.0f;
            }
        }
        return;
    }
    draft_tokens(anchor_tok, anchor_pos, k, h_out_drafts, slot_id);
    if (h_out_q) {
        for (int i = 0; i < k; ++i) {
            h_out_q[i].count = 1;
            h_out_q[i].probs[0] = 1.0f;
            h_out_q[i].ids[0] = h_out_drafts[i];
            h_out_q[i].pre_conf = 0.8f;
        }
    }
}

void NemoChonkModel::forward_verify_greedy_slot(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    const int max_tv = (verify_cp_width > 0) ? verify_cp_width : 1;
    int Tv = std::min(T, max_tv);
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
    if (!df2_cluster_enabled && !mtp.loaded && !spec_ngram) return;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::CompactTreeKv;
        cmd.T = accepted_len;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd);
    }
    execute_rollback_local(accepted_len, slot_id);
}

void NemoChonkModel::execute_df2_commit_local(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (!df2.loaded || slot_id < 0 || slot_id >= max_slots || count <= 0 || !d_aux_taps) return;
    auto& sl = slots[(size_t)slot_id];
    sl.verify_pending = false;
    sl.last_draft_skipped_mtp = false;
    if (spec_ngram && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].on_commit(start_pos, count);
    }
    int& pre = df2_precommitted_len[(size_t)slot_id];
    if (pre > 0 && aux_tok_offset == 0 && count > pre) {
        start_pos += pre;
        count -= pre;
        pre = 0;
    }
    if (aux_tok_offset < 0 || aux_tok_offset >= df2_aux_stride) return;
    count = std::min(count, df2_aux_stride - aux_tok_offset);
    if (count <= 0) return;
    if (slot_id < (int)df2_committed_start.size()) {
        nemochonk_df2_record_commit(
            df2_committed_start[(size_t)slot_id],
            df2_committed_end[(size_t)slot_id],
            start_pos, count);
    }
    df2.store_context_kv(d_aux_taps + (size_t)aux_tok_offset * (size_t)cfg.dim, df2_aux_stride, count, start_pos, slot_id);
}

void NemoChonkModel::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (df2.loaded) {
        if (slot_id < 0 || slot_id >= max_slots || count <= 0 || !d_aux_taps) return;
        if (tp_size > 1 && tp_rank == 0) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::DsparkCommit;
            cmd.T = count;
            cmd.start_pos = start_pos;
            cmd.slot_id = slot_id;
            cmd.n_toks = 1;
            int32_t aux_off = aux_tok_offset;
            bcast_tp_cmd(cmd, &aux_off, 1);
        }
        execute_df2_commit_local(count, start_pos, slot_id, aux_tok_offset);
        return;
    }
    if ((!mtp.loaded && !spec_ngram) || count < 1 || count > max_packed_verify_rows) return;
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
    const int row_off = (aux_tok_offset >= 0 && aux_tok_offset + count <= max_packed_verify_rows) ? aux_tok_offset : 0;
    const int32_t* slot_toks = d_tok_ids + row_off;
    const __nv_bfloat16* slot_vh = d_verify_h + (size_t)row_off * (size_t)D;
    int acc = count - 1;
    if (skip_flag && start_pos > 0) {
        run_mtp_kv_commit(1, start_pos - 1, slot_toks, sl.mtp_last_hidden, slot_id);
    }
    if (acc > 0) {
        run_mtp_kv_commit(acc, start_pos, slot_toks + 1, slot_vh, slot_id);
    }
    nc_cuda_check(cudaMemcpyAsync(
        sl.mtp_last_hidden,
        slot_vh + (size_t)acc * (size_t)D,
        (size_t)D * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream), "mtp_commit_h");
}

void NemoChonkModel::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    for (int b = 0; b < B; ++b) {
        commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets ? aux_tok_offsets[b] : 0);
    }
}

void NemoChonkModel::execute_verify_tree_local(
    const int32_t* h_tokens,
    const int32_t* h_parent,
    const uint32_t* h_amask,
    int T,
    int start_pos,
    int32_t* h_out_argmax,
    int slot_id) {
    const int max_tv = (verify_cp_width > 0) ? verify_cp_width : 1;
    int Tv = std::min(T, max_tv);
    auto& sl = slots[(size_t)slot_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    sl.verify_pending = true;
    sl.chain_draft_valid = false;
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)Tv * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "tree_ver_toks");
    nc_cuda_check(cudaMemcpyAsync(d_tree_parent, h_parent, (size_t)Tv * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "tree_ver_par");
    nc_cuda_check(cudaMemcpyAsync(d_tree_ancestor_mask, h_amask, (size_t)Tv * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "tree_ver_amask");
    if (use_cuda_graph && cold_plan.n_cold == 0 && Tv >= 2 && Tv <= kMaxVerifyT) {
        int32_t pos_val = start_pos;
        nc_cuda_check(cudaMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "tree_ver_g_pos");
        if (!sl.tree_verify_graph_captured[Tv]) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "tree_ver_g_begin");
            run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, false, true, true, d_tree_parent, d_tree_ancestor_mask);
            nc_cuda_check(cudaStreamEndCapture(stream, &sl.tree_verify_graphs[Tv]), "tree_ver_g_end");
            nc_cuda_check(cudaGraphInstantiate(&sl.tree_verify_graph_execs[Tv], sl.tree_verify_graphs[Tv], nullptr, nullptr, 0), "tree_ver_g_inst");
            sl.tree_verify_graph_captured[Tv] = true;
        }
        nc_cuda_check(cudaGraphLaunch(sl.tree_verify_graph_execs[Tv], stream), "tree_ver_g_launch");
    } else {
        run_forward_chunk(Tv, start_pos, nullptr, slot_id, true, false, true, true, d_tree_parent, d_tree_ancestor_mask);
    }
    if (h_out_argmax) {
        nc_cuda_check(cudaMemcpyAsync(h_out_argmax, d_verify_argmax, (size_t)Tv * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "tree_ver_out");
        nc_cuda_check(cudaStreamSynchronize(stream), "tree_ver_sync");
        check_rdma_ok();
    }
}

void NemoChonkModel::execute_verify_tree_logits_local(
    const int32_t* h_tokens,
    const int32_t* h_parent,
    const uint32_t* h_amask,
    int T,
    int start_pos,
    float* h_logits_out,
    int slot_id) {
    const int max_tv = (verify_cp_width > 0) ? verify_cp_width : 1;
    int Tv = std::min(T, max_tv);
    auto& sl = slots[(size_t)slot_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    sl.verify_pending = true;
    sl.chain_draft_valid = false;
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)Tv * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "tree_vlg_toks");
    nc_cuda_check(cudaMemcpyAsync(d_tree_parent, h_parent, (size_t)Tv * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "tree_vlg_par");
    nc_cuda_check(cudaMemcpyAsync(d_tree_ancestor_mask, h_amask, (size_t)Tv * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "tree_vlg_amask");
    if (use_cuda_graph && cold_plan.n_cold == 0 && Tv >= 2 && Tv <= kMaxVerifyT) {
        int32_t pos_val = start_pos;
        nc_cuda_check(cudaMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "tree_vlg_g_pos");
        if (!sl.tree_verify_logits_graph_captured[Tv]) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "tree_vlg_g_begin");
            run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, true, true, true, d_tree_parent, d_tree_ancestor_mask);
            nc_cuda_check(cudaStreamEndCapture(stream, &sl.tree_verify_logits_graphs[Tv]), "tree_vlg_g_end");
            nc_cuda_check(cudaGraphInstantiate(&sl.tree_verify_logits_graph_execs[Tv], sl.tree_verify_logits_graphs[Tv], nullptr, nullptr, 0), "tree_vlg_g_inst");
            sl.tree_verify_logits_graph_captured[Tv] = true;
        }
        nc_cuda_check(cudaGraphLaunch(sl.tree_verify_logits_graph_execs[Tv], stream), "tree_vlg_g_launch");
    } else {
        run_forward_chunk(Tv, start_pos, nullptr, slot_id, true, true, true, true, d_tree_parent, d_tree_ancestor_mask);
    }
    if (tp_size > 1) {
        for (int t = 0; t < Tv; ++t) {
            tp_comm.allgather_f32(
                d_logits_local + (size_t)t * (size_t)tp_plan.vocab_local,
                d_logits,
                (size_t)tp_plan.vocab_local,
                stream);
            if (h_logits_out) {
                nc_cuda_check(cudaMemcpyAsync(
                    h_logits_out + (size_t)t * (size_t)cfg.vocab_size,
                    d_logits,
                    (size_t)cfg.vocab_size * sizeof(float),
                    cudaMemcpyDeviceToHost, stream), "tree_vlg_copy_tp");
            }
        }
    } else if (h_logits_out) {
        nc_cuda_check(cudaMemcpyAsync(
            h_logits_out,
            d_logits_local,
            (size_t)Tv * (size_t)cfg.vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, stream), "tree_vlg_copy");
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "tree_vlg_sync");
    check_rdma_ok();
}

void NemoChonkModel::execute_tree_commit_local(const int32_t* path_nodes, int emitted, int anchor_pos, int slot_id) {
    if (!path_nodes || emitted <= 0 || emitted > verify_cp_width || slot_id < 0 || slot_id >= max_slots) return;
    auto& sl = slots[(size_t)slot_id];
    const int last_node = path_nodes[emitted - 1];
    if (last_node < 0 || last_node >= verify_cp_width) return;
    execute_rollback_local(last_node + 1, slot_id);

    for (int k = 1; k < emitted; ++k) {
        const int src_node = path_nodes[k];
        if (src_node == k) continue;
        const size_t dst_pos = (size_t)(anchor_pos + k);
        const size_t src_pos = (size_t)(anchor_pos + src_node);
        for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
            nc_cuda_check(cudaMemcpyAsync(
                sl.dsa_idx_k_cache[(size_t)ix] + dst_pos * kNemoChonkIndexerRowBytes,
                sl.dsa_idx_k_cache[(size_t)ix] + src_pos * kNemoChonkIndexerRowBytes,
                kNemoChonkIndexerRowBytes, cudaMemcpyDeviceToDevice, stream), "tree_compact_idx_k");
        }
        for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
            nc_cuda_check(cudaMemcpyAsync(
                sl.dsa_kv_cache[(size_t)d] + dst_pos * kNemoChonkKvRowBytes,
                sl.dsa_kv_cache[(size_t)d] + src_pos * kNemoChonkKvRowBytes,
                kNemoChonkKvRowBytes, cudaMemcpyDeviceToDevice, stream), "tree_compact_kv");
        }
    }

    if (df2.loaded && d_aux_taps) {
        const int n_taps = (int)df2.cfg.target_layer_ids.size();
        const size_t row_bytes = (size_t)cfg.dim * sizeof(__nv_bfloat16);
        for (int k = 1; k < emitted; ++k) {
            const int src_node = path_nodes[k];
            if (src_node == k) continue;
            for (int tap = 0; tap < n_taps; ++tap) {
                __nv_bfloat16* tap_base = d_aux_taps + (size_t)tap * (size_t)df2_aux_stride * (size_t)cfg.dim;
                nc_cuda_check(cudaMemcpyAsync(
                    tap_base + (size_t)k * (size_t)cfg.dim,
                    tap_base + (size_t)src_node * (size_t)cfg.dim,
                    row_bytes, cudaMemcpyDeviceToDevice, stream), "tree_compact_taps");
            }
        }
        execute_df2_commit_local(emitted, anchor_pos, slot_id, 0);
    } else if (mtp.loaded && sl.verify_pending) {
        sl.verify_pending = false;
        sl.last_draft_skipped_mtp = false;
        const int D = cfg.dim;
        int32_t tok_src[kMaxDf2TreeNodes] = {};
        int32_t h_src[kMaxDf2TreeNodes] = {};
        int32_t last_h_node = 0;
        const int acc = nemochonk_mtp_tree_commit_plan(
            path_nodes, emitted, anchor_pos, nullptr, tok_src, h_src, last_h_node);
        nc_cuda_check(cudaMemcpyAsync(
            sl.mtp_last_hidden,
            d_verify_h + (size_t)last_h_node * (size_t)D,
            (size_t)D * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream), "mtp_tree_commit_last_h");
        if (acc > 0) {
            for (int j = 0; j < acc; ++j) {
                if (tok_src[j] != j + 1) {
                    nc_cuda_check(cudaMemcpyAsync(
                        d_tok_ids + (j + 1),
                        d_tok_ids + tok_src[j],
                        sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, stream), "mtp_tree_compact_tok");
                }
                if (j > 0 && h_src[j] != j) {
                    nc_cuda_check(cudaMemcpyAsync(
                        d_verify_h + (size_t)j * (size_t)D,
                        d_verify_h + (size_t)h_src[j] * (size_t)D,
                        (size_t)D * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream), "mtp_tree_compact_h");
                }
            }
            run_mtp_kv_commit(acc, anchor_pos, d_tok_ids + 1, d_verify_h, slot_id);
        }
    }
}

int NemoChonkModel::draft_dflash2_tree(
    int32_t anchor_tok, int anchor_pos, int num_draft, int tree_size,
    DFlash2TreeResult* h_out_tree, int slot_id,
    const DFlash2SelectParams* sel_params) {
    if (!df2.loaded || !h_out_tree || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    const int nd = std::min(num_draft, df2.cfg.block_size - 1);
    const int max_tree = std::min(verify_cp_width > 0 ? verify_cp_width : kMaxDf2TreeNodes, kMaxDf2TreeNodes);
    const int t_sz = std::clamp(tree_size, 1, max_tree);
    if (nd <= 0) return 0;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkDraftTree;
        cmd.T = nd;
        cmd.start_pos = anchor_pos;
        cmd.slot_id = slot_id;
        cmd.suffix_origin = t_sz;
        cmd.n_toks = 1;
        cmd.encoder_only = (sel_params != nullptr) ? 1 : 0;
        bcast_tp_cmd(cmd, &anchor_tok, 1);
        if (sel_params != nullptr) {
            tp_comm.ctrl.broadcast_bytes(sel_params, sizeof(DFlash2SelectParams));
        }
    }
    int got = df2.draft_tree(anchor_tok, anchor_pos, nd, t_sz, h_out_tree, slot_id, sel_params);
    check_rdma_ok();
    return got;
}

void NemoChonkModel::forward_verify_tree_greedy(
    const DFlash2TreeResult& tree, int start_pos, int32_t* h_out_argmax, int slot_id) {
    const int max_tv = (verify_cp_width > 0) ? verify_cp_width : 1;
    const int Tv = std::min(tree.num_nodes, max_tv);
    if (Tv <= 0) return;
    if (tp_size > 1 && tp_rank == 0) {
        int32_t packed[3 * kMaxDf2TreeNodes];
        for (int i = 0; i < Tv; ++i) {
            packed[i] = tree.token_id[i];
            packed[Tv + i] = tree.parent[i];
            packed[2 * Tv + i] = static_cast<int32_t>(tree.ancestor_mask[i]);
        }
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardVerifyTree;
        cmd.T = Tv;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = 3 * Tv;
        cmd.encoder_only = 0;
        bcast_tp_cmd(cmd, packed, 3 * Tv);
    }
    execute_verify_tree_local(tree.token_id, tree.parent, tree.ancestor_mask, Tv, start_pos, h_out_argmax, slot_id);
}

SpecTreeVerifyResult NemoChonkModel::forward_verify_tree_sampled(
    const DFlash2TreeResult& tree, int start_pos, float temperature, float top_p,
    std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
    int top_k, float min_p, const DryRepetitionTracker* dry_tracker, int slot_id) {
    const int max_tv = (verify_cp_width > 0) ? verify_cp_width : 1;
    const int Tv = std::min(tree.num_nodes, max_tv);
    if (Tv <= 0) return {};
    if (tp_size > 1 && tp_rank == 0) {
        int32_t packed[3 * kMaxDf2TreeNodes];
        for (int i = 0; i < Tv; ++i) {
            packed[i] = tree.token_id[i];
            packed[Tv + i] = tree.parent[i];
            packed[2 * Tv + i] = static_cast<int32_t>(tree.ancestor_mask[i]);
        }
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardVerifyTree;
        cmd.T = Tv;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = 3 * Tv;
        cmd.encoder_only = 1;
        bcast_tp_cmd(cmd, packed, 3 * Tv);
    }
    std::vector<float> fallback_logits;
    float* logits_ptr = h_verify_logits_pinned;
    if (!logits_ptr) {
        fallback_logits.resize((size_t)Tv * (size_t)cfg.vocab_size);
        logits_ptr = fallback_logits.data();
    }
    execute_verify_tree_logits_local(tree.token_id, tree.parent, tree.ancestor_mask, Tv, start_pos, logits_ptr, slot_id);
    DFlash2TreeResult clamped = tree;
    clamped.num_nodes = Tv;
    return speculative_verify_tree_sampled(
        clamped, logits_ptr, cfg.vocab_size, temperature, top_p, rng,
        0.0f, think_tracker, top_k, min_p, dry_tracker);
}

void NemoChonkModel::commit_dflash2_tree_path(const int32_t* path_nodes, int emitted, int anchor_pos, int slot_id) {
    if (!path_nodes || emitted <= 0) return;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::CommitTreePath;
        cmd.T = emitted;
        cmd.start_pos = anchor_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = emitted;
        bcast_tp_cmd(cmd, path_nodes, emitted);
    }
    execute_tree_commit_local(path_nodes, emitted, anchor_pos, slot_id);
}

int NemoChonkModel::forward_spec_step_greedy(int32_t anchor_tok, int anchor_pos, int k_draft, int32_t* h_out_tokens, int slot_id) {
    if (supports_mtp_tree() && k_draft > 0) {
        const int ctx_rem = std::max(0, max_seq_len - anchor_pos);
        const int t_sz = std::min(std::clamp(mtp_tree_size, 2, kMaxMtpTreeNodes), ctx_rem);
        if (nemochonk_mtp_tree_can_draft(anchor_pos, t_sz, max_seq_len)) {
            DFlash2TreeResult tree{};
            const int n_nodes = draft_mtp_tree(anchor_tok, anchor_pos, t_sz, &tree, slot_id, nullptr);
            if (n_nodes >= 2) {
                int32_t verify_argmax[kMaxDf2TreeNodes] = {};
                forward_verify_tree_greedy(tree, anchor_pos, verify_argmax, slot_id);
                auto vr = speculative_verify_tree_greedy(tree, verify_argmax);
                for (int i = 0; i < vr.accepted; ++i) h_out_tokens[i] = vr.accepted_tokens[i];
                h_out_tokens[vr.accepted] = vr.next_token;
                const int emitted = vr.accepted + 1;
                commit_mtp_tree_path(vr.path_nodes, emitted, anchor_pos, slot_id);
                return emitted;
            }
        }
    }
    if (supports_dflash2_tree() && k_draft > 0) {
        const int ctx_rem = std::max(0, max_seq_len - anchor_pos);
        const int t_sz = std::min(std::clamp(dflash2_tree_size, 2, kMaxDf2TreeNodes), ctx_rem);
        if (t_sz >= 2) {
            DFlash2TreeResult tree{};
            const int n_nodes = draft_dflash2_tree(anchor_tok, anchor_pos, k_draft, t_sz, &tree, slot_id, nullptr);
            if (n_nodes >= 2) {
                int32_t verify_argmax[kMaxDf2TreeNodes] = {};
                forward_verify_tree_greedy(tree, anchor_pos, verify_argmax, slot_id);
                auto vr = speculative_verify_tree_greedy(tree, verify_argmax);
                for (int i = 0; i < vr.accepted; ++i) h_out_tokens[i] = vr.accepted_tokens[i];
                h_out_tokens[vr.accepted] = vr.next_token;
                const int emitted = vr.accepted + 1;
                commit_dflash2_tree_path(vr.path_nodes, emitted, anchor_pos, slot_id);
                return emitted;
            }
        }
    }
    if ((!df2.loaded && !mtp.loaded && !spec_ngram) || k_draft <= 0) {
        h_out_tokens[0] = forward_and_greedy(&anchor_tok, 1, anchor_pos, slot_id);
        return 1;
    }
    const int max_k = std::max(0, verify_cp_width - 1);
    int k = std::min(k_draft, max_k);
    int32_t drafts[kMaxVerifyT];
    auto& sl = slots[(size_t)slot_id];
    int n_draft = 0;
    bool used_cached_chain = false;
    if (mtp.loaded && !df2.loaded && !spec_ngram && sl.chain_draft_valid &&
        sl.chain_draft_anchor == anchor_tok && sl.chain_draft_pos == anchor_pos &&
        sl.chain_draft_k >= k && k > 0) {
        for (int i = 0; i < k; ++i) drafts[i] = sl.chain_drafts[i];
        n_draft = k;
        used_cached_chain = true;
    } else {
        n_draft = try_draft_tokens(anchor_tok, anchor_pos, k, drafts, slot_id);
    }
    if (n_draft <= 0) {
        sl.chain_draft_valid = false;
        h_out_tokens[0] = forward_and_greedy(&anchor_tok, 1, anchor_pos, slot_id);
        return 1;
    }

    int32_t verify_in[kMaxVerifyT];
    int32_t verify_out[kMaxVerifyT];
    verify_in[0] = anchor_tok;
    for (int i = 0; i < n_draft; ++i) verify_in[i + 1] = drafts[i];

    if (mtp.loaded && !df2.loaded && !spec_ngram) {
        int next_b = nemochonk_mtp_chain_next_b(anchor_pos, n_draft + 1, n_draft, max_seq_len);
        int32_t next_drafts[kMaxVerifyT] = {};
        if (forward_verify_commit_draft(verify_in, n_draft + 1, anchor_pos, next_b, verify_out, next_drafts, nullptr, slot_id)) {
            int accepted = nemochonk_verify_accept_count(drafts, verify_out, n_draft);
            for (int i = 0; i < accepted; ++i) h_out_tokens[i] = drafts[i];
            h_out_tokens[accepted] = verify_out[accepted];
            int emitted = accepted + 1;
            if (next_b > 0) {
                sl.chain_draft_valid = true;
                sl.chain_draft_anchor = verify_out[accepted];
                sl.chain_draft_pos = anchor_pos + emitted;
                sl.chain_draft_k = next_b;
                for (int i = 0; i < next_b; ++i) sl.chain_drafts[i] = next_drafts[i];
            }
            return emitted;
        }
        if (used_cached_chain) {
            n_draft = try_draft_tokens(anchor_tok, anchor_pos, k, drafts, slot_id);
            for (int i = 0; i < n_draft; ++i) verify_in[i + 1] = drafts[i];
        }
    }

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
    sl.chain_draft_valid = false;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, T);
    }

    if (T == 1 && use_cuda_graph && (!mtp.loaded || supports_mtp_tap_ring()) && cold_plan.n_cold == 0) {
        if (supports_mtp_tap_ring() && sl.mtp_context_valid && sl.mtp_ring.needs_flush_before_push()) {
            flush_mtp_tap_ring(slot_id);
        }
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
        if (supports_mtp_tap_ring() && sl.mtp_context_valid) {
            int32_t sid_val = slot_id;
            nc_cuda_check(cudaMemcpyAsync(d_batch_slots, &sid_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ring_sid_1");
            record_mtp_tap_ring_batch(h_tokens, &sid_val, &pos_val, 1);
        }
        int32_t out_tok = 0;
        nc_cuda_check(cudaMemcpyAsync(&out_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "copy_argmax");
        nc_cuda_check(cudaStreamSynchronize(stream), "decode_sync");
        check_rdma_ok();
        sl.prefilled_pos = start_pos + 1;
        if (start_pos < sl.saved_blocks * kKvBlockSize) {
            sl.saved_blocks = start_pos / kKvBlockSize;
        }
        return out_tok;
    }

    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }

    if (df2.loaded && slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
        df2_precommitted_len[(size_t)slot_id] = 0;
    }
    int offset = 0;
    while (offset < T) {
        int chunk = std::min(max_chunk, T - offset);
        bool is_last = (offset + chunk == T);
        nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens + offset, (size_t)chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_toks");
        run_forward_chunk(chunk, start_pos + offset, nullptr, slot_id, is_last, false);
        if (df2.loaded && !is_last) {
            execute_df2_commit_local(chunk, start_pos + offset, slot_id, 0);
            df2_precommitted_len[(size_t)slot_id] += chunk;
        }
        offset += chunk;
    }
    int32_t out_tok = 0;
    nc_cuda_check(cudaMemcpyAsync(&out_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "copy_argmax");
    nc_cuda_check(cudaStreamSynchronize(stream), "prefill_sync");
    check_rdma_ok();
    sl.prefilled_pos = start_pos + T;
    if (start_pos < sl.saved_blocks * kKvBlockSize) {
        sl.saved_blocks = start_pos / kKvBlockSize;
    }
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
    const bool valid_slot = (slot_id >= 0 && slot_id < (int)slots.size());
    if (valid_slot) {
        slots[(size_t)slot_id].chain_draft_valid = false;
    }
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, T);
    }
    if (df2.loaded && slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
        df2_precommitted_len[(size_t)slot_id] = 0;
    }
    if (T == 1 && valid_slot && use_cuda_graph && (!mtp.loaded || supports_mtp_tap_ring()) && cold_plan.n_cold == 0) {
        auto& sl = slots[(size_t)slot_id];
        if (supports_mtp_tap_ring() && sl.mtp_context_valid && sl.mtp_ring.needs_flush_before_push()) {
            flush_mtp_tap_ring(slot_id);
        }
        nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_tok_1l");
        int32_t pos_val = start_pos;
        nc_cuda_check(cudaMemcpyAsync(d_decode_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_pos_1l");
        if (!sl.decode_logits_graph_captured) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin_capture_l");
            run_forward_chunk(1, 0, d_decode_pos, slot_id, true, true);
            nc_cuda_check(cudaStreamEndCapture(stream, &sl.decode_logits_graph), "end_capture_l");
            nc_cuda_check(cudaGraphInstantiate(&sl.decode_logits_graph_exec, sl.decode_logits_graph, nullptr, nullptr, 0), "graph_inst_l");
            sl.decode_logits_graph_captured = true;
        }
        nc_cuda_check(cudaGraphLaunch(sl.decode_logits_graph_exec, stream), "graph_launch_l");
        if (supports_mtp_tap_ring() && sl.mtp_context_valid) {
            int32_t sid_val = slot_id;
            nc_cuda_check(cudaMemcpyAsync(d_batch_slots, &sid_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ring_sid_1l");
            record_mtp_tap_ring_batch(h_tokens, &sid_val, &pos_val, 1);
        }
        if (h_logits) {
            h_logits->resize((size_t)cfg.vocab_size);
            if (h_verify_logits_pinned) {
                nc_cuda_check(cudaMemcpyAsync(h_verify_logits_pinned, d_logits, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy_logits_p");
                nc_cuda_check(cudaStreamSynchronize(stream), "logits_sync_l");
                std::memcpy(h_logits->data(), h_verify_logits_pinned, (size_t)cfg.vocab_size * sizeof(float));
            } else {
                nc_cuda_check(cudaMemcpyAsync(h_logits->data(), d_logits, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy_logits_l");
                nc_cuda_check(cudaStreamSynchronize(stream), "logits_sync_l");
            }
        } else {
            nc_cuda_check(cudaStreamSynchronize(stream), "logits_sync_l");
        }
        check_rdma_ok();
        sl.prefilled_pos = start_pos + 1;
        if (start_pos < sl.saved_blocks * kKvBlockSize) {
            sl.saved_blocks = start_pos / kKvBlockSize;
        }
        return;
    }
    if (valid_slot && supports_mtp_tap_ring() && !slots[(size_t)slot_id].mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    int offset = 0;
    while (offset < T) {
        int chunk = std::min(max_chunk, T - offset);
        bool is_last = (offset + chunk == T);
        nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens + offset, (size_t)chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_toks");
        run_forward_chunk(chunk, start_pos + offset, nullptr, slot_id, is_last, true);
        if (df2.loaded && !is_last) {
            execute_df2_commit_local(chunk, start_pos + offset, slot_id, 0);
            df2_precommitted_len[(size_t)slot_id] += chunk;
        }
        offset += chunk;
    }
    if (h_logits) {
        h_logits->resize((size_t)cfg.vocab_size);
        nc_cuda_check(cudaMemcpyAsync(h_logits->data(), d_logits, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy_logits");
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "logits_sync");
    check_rdma_ok();
    if (slot_id >= 0 && slot_id < (int)slots.size()) {
        auto& sl = slots[(size_t)slot_id];
        sl.prefilled_pos = start_pos + T;
        if (start_pos < sl.saved_blocks * kKvBlockSize) {
            sl.saved_blocks = start_pos / kKvBlockSize;
        }
    }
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

    struct PoolBatchChunkReq {
        uint64_t seq = 0u;
        int offset = 0;
        int count = 0;
    };
    for (size_t b = 0; b < blocks.size(); ++b) {
        auto& bw = blocks[b];
        std::vector<PoolBatchChunkReq> pool_chunks;
        bool pool_early_routed = false;
        launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, B, D, R, eps, stream);
        if (mtp.has_3tap && d_e3_taps != nullptr) {
            if ((int)b == kNemoChonkEagle3TapBlock0) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, B, D, 0, eps, stream);
            } else if ((int)b == kNemoChonkEagle3TapBlock1) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, B, D, 1, eps, stream);
            }
        }
        if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.sc_read_logit, bw.sc_norm, d_sc_norm, B, D, R, eps, stream);
            const int peer_max_t = (expert_pool_ != nullptr && tp_rank == 0) ? expert_pool_->max_tokens_for_layer((int)b) : 0;
            if (peer_max_t > 0) {
                const int K_exp = cfg.moe.num_experts_per_tok;
                const int D_lat = cfg.moe.expert_latent_dim;
                linear_bf16_to_f32(B, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
                launch_nemochonk_moe_router_topk(
                    d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                    B, cfg.moe.num_experts, K_exp, cfg.moe.routed_scale,
                    cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                    d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
                linear_proj(B, d_sc_norm, bw.down_proj, d_h_lat);
                h_pool_lat_in_.resize((size_t)B * (size_t)D_lat);
                h_pool_ids_.resize((size_t)B * (size_t)K_exp);
                h_pool_wts_.resize((size_t)B * (size_t)K_exp);
                nc_cuda_check(cudaMemcpyAsync(h_pool_lat_in_.data(), d_h_lat, h_pool_lat_in_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "pool_b_lat_d2h");
                nc_cuda_check(cudaMemcpyAsync(h_pool_ids_.data(), d_moe_ids, h_pool_ids_.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "pool_b_ids_d2h");
                nc_cuda_check(cudaMemcpyAsync(h_pool_wts_.data(), d_moe_wts, h_pool_wts_.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "pool_b_wts_d2h");
                nc_cuda_check(cudaStreamSynchronize(stream), "pool_b_sync_d2h");
                bool all_submitted = true;
                for (int off = 0; off < B; off += peer_max_t) {
                    const int sub_b = std::min(peer_max_t, B - off);
                    const uint64_t seq = expert_pool_->submit_async(
                        (int)b, sub_b, K_exp,
                        h_pool_lat_in_.data() + (size_t)off * (size_t)D_lat,
                        h_pool_ids_.data() + (size_t)off * (size_t)K_exp,
                        h_pool_wts_.data() + (size_t)off * (size_t)K_exp);
                    if (seq == 0u) {
                        all_submitted = false;
                        break;
                    }
                    pool_chunks.push_back({seq, off, sub_b});
                }
                if (!all_submitted) {
                    h_pool_lat_out_.resize((size_t)B * (size_t)D_lat);
                    for (const auto& ch : pool_chunks) {
                        expert_pool_->await_or_fallback(ch.seq, h_pool_lat_out_.data() + (size_t)ch.offset * (size_t)D_lat, 1);
                    }
                    pool_chunks.clear();
                }
                pool_early_routed = true;
            }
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
                d_dsa_kv_ptrs[(size_t)d_idx], d_batch_slots,
                d_dsa_splitk_out, d_dsa_splitk_ml, kDsaSplitkMaxT);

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

            bool used_remote_pool = false;
            const bool tp_pool_sync = (tp_size > 1) && is_peer_owned_layer((int)b);
            auto await_batch_pool_chunks = [&]() -> bool {
                if (pool_chunks.empty()) return false;
                const int D_lat = cfg.moe.expert_latent_dim;
                h_pool_lat_out_.resize((size_t)B * (size_t)D_lat);
                bool all_ok = true;
                for (const auto& ch : pool_chunks) {
                    if (!expert_pool_->await_or_fallback(
                            ch.seq,
                            h_pool_lat_out_.data() + (size_t)ch.offset * (size_t)D_lat,
                            expert_pool_deadline_ms_)) {
                        all_ok = false;
                    }
                }
                if (all_ok) {
                    nc_cuda_check(cudaMemcpyAsync(
                        d_y_lat, h_pool_lat_out_.data(),
                        h_pool_lat_out_.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, stream), "pool_b_y_h2d");
                }
                return all_ok;
            };
            if (tp_size == 1) {
                if (await_batch_pool_chunks()) {
                    used_remote_pool = true;
                }
            } else if (tp_pool_sync) {
                uint8_t remote_ok = 0u;
                if (tp_rank == 0) {
                    if (await_batch_pool_chunks()) {
                        remote_ok = 1u;
                    }
                    tp_comm.ctrl.broadcast_bytes(&remote_ok, 1);
                } else {
                    tp_comm.ctrl.recv_bytes(&remote_ok, 1);
                }
                if (remote_ok != 0u) {
                    tp_comm.broadcast_u8(
                        d_y_lat,
                        (size_t)B * (size_t)cfg.moe.expert_latent_dim * sizeof(uint16_t),
                        0,
                        stream);
                    used_remote_pool = true;
                }
            }
            if (!used_remote_pool) {
                if (!pool_early_routed) {
                    linear_bf16_to_f32(B, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
                    launch_nemochonk_moe_router_topk(
                        d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                        B, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                        cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                        d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
                    linear_proj(B, d_sc_norm, bw.down_proj, d_h_lat);
                }
                run_moe_routed_experts(bw, B, false);
                allreduce_bf16(d_y_lat, (size_t)B * (size_t)cfg.moe.expert_latent_dim);
            }
            launch_nemochonk_rmsnorm_bf16(
                d_y_lat, bw.routed_norm, d_y_lat_normed, B, cfg.moe.expert_latent_dim, eps, stream);
            linear_proj(B, d_y_lat_normed, bw.up_proj, d_ffn_out);

            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, d_shared_out, bw.ffn_write_logit, bw.ffn_ret_logit,
                B, D, R, cfg.max_forget, stream);
        }
        if (df2.loaded && d_aux_taps) {
            int tap_slot = df2.cfg.tap_slot_for_block((int)b);
            if (tap_slot >= 0) {
                launch_nemochonk_wide_residual_read(
                    d_streams, d_final_read_logit,
                    d_aux_taps + (size_t)tap_slot * (size_t)df2_aux_stride * (size_t)D,
                    B, D, R, stream);
            }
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
            if (supports_mtp_tap_ring()) {
                if (slots[(size_t)sid].mtp_context_valid && slots[(size_t)sid].mtp_ring.needs_flush_before_push()) {
                    flush_mtp_tap_ring(sid);
                }
            } else {
                slots[(size_t)sid].mtp_context_valid = false;
            }
            slots[(size_t)sid].chain_draft_valid = false;
            slots[(size_t)sid].prefilled_pos = h_positions[b] + 1;
            if (h_positions[b] < slots[(size_t)sid].saved_blocks * kKvBlockSize) {
                slots[(size_t)sid].saved_blocks = h_positions[b] / kKvBlockSize;
            }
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
    if (supports_mtp_tap_ring()) {
        record_mtp_tap_ring_batch(h_tokens, h_slots, h_positions, B);
    }

    if (h_out_tokens) {
        nc_cuda_check(cudaMemcpyAsync(h_out_tokens, d_batch_argmax, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "bdec_out");
        nc_cuda_check(cudaStreamSynchronize(stream), "bdec_sync");
        check_rdma_ok();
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
            if (supports_mtp_tap_ring()) {
                if (slots[(size_t)sid].mtp_context_valid && slots[(size_t)sid].mtp_ring.needs_flush_before_push()) {
                    flush_mtp_tap_ring(sid);
                }
            } else {
                slots[(size_t)sid].mtp_context_valid = false;
            }
            slots[(size_t)sid].chain_draft_valid = false;
            slots[(size_t)sid].prefilled_pos = h_positions[b] + 1;
            if (h_positions[b] < slots[(size_t)sid].saved_blocks * kKvBlockSize) {
                slots[(size_t)sid].saved_blocks = h_positions[b] / kKvBlockSize;
            }
        }
        if (spec_ngram && sid >= 0 && sid < (int)ngram_drafters.size()) {
            ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + b, 1);
        }
    }
    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "blog_tok");
    nc_cuda_check(cudaMemcpyAsync(d_batch_slots, h_slots, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "blog_slots");
    nc_cuda_check(cudaMemcpyAsync(d_batch_pos, h_positions, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "blog_pos");
    run_batch_decode_step(B, true);
    if (supports_mtp_tap_ring()) {
        record_mtp_tap_ring_batch(h_tokens, h_slots, h_positions, B);
    }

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
    check_rdma_ok();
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

void NemoChonkModel::run_batch_verify_ragged_step(int B, int total_rows, bool need_full_logits) {
    const int D = cfg.dim;
    const int R = cfg.num_residuals;
    const float eps = cfg.norm_eps;
    const int q_dim_loc = tp_plan.gdp_h_local * cfg.gdp.qk_head_dim;
    const int k_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const int v_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim;

    launch_nemochonk_embed_broadcast(d_tok_ids, d_tok_embeddings, d_streams, total_rows, D, R, stream);

    for (size_t b = 0; b < blocks.size(); ++b) {
        auto& bw = blocks[b];
        launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, total_rows, D, R, eps, stream);
        if (mtp.has_3tap && d_e3_taps != nullptr) {
            if ((int)b == kNemoChonkEagle3TapBlock0) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, total_rows, D, 0, eps, stream);
            } else if ((int)b == kNemoChonkEagle3TapBlock1) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, total_rows, D, 1, eps, stream);
            }
        }
        if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.sc_read_logit, bw.sc_norm, d_sc_norm, total_rows, D, R, eps, stream);
        }

        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            int g = bw.spec.gdp_idx;
            linear_proj(total_rows, d_norm, bw.wq, d_q);
            linear_proj(total_rows, d_norm, bw.wk, d_k);
            linear_proj(total_rows, d_norm, bw.wv, d_v);
            linear_proj(total_rows, d_norm, bw.wo_gate, d_gate);
            linear_proj(total_rows, d_norm, bw.w_decay, d_decay);
            linear_proj(total_rows, d_norm, bw.w_beta, d_beta);

            __nv_bfloat16* const* cq = (g < (int)d_ckpt_q_conv_ptrs.size()) ? d_ckpt_q_conv_ptrs[(size_t)g] : nullptr;
            __nv_bfloat16* const* ck = (g < (int)d_ckpt_k_conv_ptrs.size()) ? d_ckpt_k_conv_ptrs[(size_t)g] : nullptr;
            __nv_bfloat16* const* cv = (g < (int)d_ckpt_v_conv_ptrs.size()) ? d_ckpt_v_conv_ptrs[(size_t)g] : nullptr;
            float* const* cs = (g < (int)d_ckpt_ssm_ptrs.size()) ? d_ckpt_ssm_ptrs[(size_t)g] : nullptr;

            launch_nemochonk_gdp_conv1d_silu_ragged_batch(
                d_q, bw.q_conv1d, d_gdp_q_conv_ptrs[(size_t)g], cq,
                d_ragged_slots, d_ragged_offsets, d_ragged_lens, d_q_conv, B, q_dim_loc, cfg.gdp.conv_kernel_size, stream);
            launch_nemochonk_gdp_conv1d_silu_ragged_batch(
                d_k, bw.k_conv1d, d_gdp_k_conv_ptrs[(size_t)g], ck,
                d_ragged_slots, d_ragged_offsets, d_ragged_lens, d_k_conv, B, k_dim_loc, cfg.gdp.conv_kernel_size, stream);
            launch_nemochonk_gdp_conv1d_silu_ragged_batch(
                d_v, bw.v_conv1d, d_gdp_v_conv_ptrs[(size_t)g], cv,
                d_ragged_slots, d_ragged_offsets, d_ragged_lens, d_v_conv, B, v_dim_loc, cfg.gdp.conv_kernel_size, stream);

            launch_nemochonk_gdp_recurrence_ragged_batch(
                d_q_conv, d_k_conv, d_v_conv, d_decay, d_beta,
                bw.A_log, bw.dt_bias, d_gdp_ssm_ptrs[(size_t)g], cs,
                d_ragged_slots, d_ragged_offsets, d_ragged_lens, d_attn_out,
                B, tp_plan.gdp_h_local, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                cfg.gdp.num_householder, cfg.gdp.has_decay_lower_bound, cfg.gdp.decay_lower_bound, stream);

            launch_nemochonk_gdp_gated_rmsnorm(
                d_attn_out, d_gate, bw.o_norm, d_attn_normed,
                total_rows, tp_plan.gdp_h_local, cfg.gdp.v_head_dim, eps, stream);

            linear_proj(total_rows, d_attn_normed, bw.wo, d_mixer_out);
            allreduce_bf16(d_mixer_out, (size_t)total_rows * (size_t)D);
        } else {
            int d_idx = bw.spec.dsa_idx;
            if (bw.spec.dsa_sharing == NemoChonkDsaSharing::Full) {
                int ix = bw.spec.dsa_indexer_idx;
                launch_nemochonk_layernorm_bf16(d_norm, bw.idx_q_norm_w, bw.idx_q_norm_b, d_idx_qin, total_rows, D, cfg.dsa.norm_eps, stream);
                linear_proj(total_rows, d_idx_qin, bw.idx_wq_b, d_idx_q);
                linear_proj(total_rows, d_norm, bw.idx_wk, d_idx_k);
                linear_proj(total_rows, d_norm, bw.idx_weights_proj, d_idx_w);

                float w_scale = 1.0f / std::sqrt((float)cfg.dsa.head_dim * (float)cfg.dsa.n_heads);
                launch_nemochonk_indexer_q_quant_scale(
                    d_idx_q, d_idx_w, d_idx_q_fp8, d_idx_w_scaled,
                    total_rows, cfg.dsa.n_heads, cfg.dsa.head_dim, w_scale, 1e-10f, stream);
                launch_nemochonk_indexer_k_norm_cache_write(
                    d_idx_k, bw.idx_k_norm_w, bw.idx_k_norm_b, nullptr,
                    total_rows, 0, d_packed_row_pos, cfg.dsa.head_dim, cfg.dsa.norm_eps, 1e-10f, stream,
                    d_dsa_idx_k_ptrs[(size_t)ix], d_packed_row_slots);
                launch_nemochonk_indexer_score_topk(
                    d_idx_q_fp8, d_idx_w_scaled, nullptr,
                    d_idx_scores, d_topk_indices,
                    total_rows, 0, d_packed_row_pos, cfg.dsa.n_heads, cfg.dsa.head_dim, cfg.dsa.topk, max_seq_len, stream,
                    d_dsa_idx_k_ptrs[(size_t)ix], d_packed_row_slots);
            }

            linear_proj(total_rows, d_norm, bw.wq, d_q);
            linear_proj(total_rows, d_norm, bw.wk, d_k);
            linear_proj(total_rows, d_norm, bw.wv, d_v);

            launch_nemochonk_kv_fp8_cache_write(
                d_k, d_v, nullptr, total_rows, 0, d_packed_row_pos, cfg.head_dim, 0.0f, stream,
                d_dsa_kv_ptrs[(size_t)d_idx], d_packed_row_slots);

            float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
            launch_nemochonk_sparse_mqa_attn(
                d_q, nullptr, d_topk_indices, d_attn_out,
                total_rows, tp_plan.dsa_h_local, cfg.head_dim, cfg.dsa.topk, attn_scale, stream,
                d_dsa_kv_ptrs[(size_t)d_idx], d_packed_row_slots,
                d_dsa_splitk_out, d_dsa_splitk_ml, kDsaSplitkMaxT);

            linear_proj(total_rows, d_attn_out, bw.wo, d_mixer_out);
            allreduce_bf16(d_mixer_out, (size_t)total_rows * (size_t)D);
        }

        launch_nemochonk_wide_residual_write(
            d_streams, d_mixer_out, nullptr, bw.attn_write_logit, bw.attn_ret_logit,
            total_rows, D, R, cfg.max_forget, stream);

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, total_rows, D, R, eps, stream);
            linear_proj(total_rows, d_norm, bw.dense_w1, d_dense_inter);
            launch_nemochonk_clamped_relu2_bf16(d_dense_inter, total_rows * tp_plan.dense_i_local, cfg.clamped_relu2_scale, stream);
            linear_proj(total_rows, d_dense_inter, bw.dense_w2, d_ffn_out);
            allreduce_bf16(d_ffn_out, (size_t)total_rows * (size_t)D);
            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, nullptr, bw.ffn_write_logit, bw.ffn_ret_logit,
                total_rows, D, R, cfg.max_forget, stream);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, total_rows, D, R, eps, stream);

            linear_proj(total_rows, d_norm, bw.shared_w1, d_dense_inter);
            launch_nemochonk_clamped_relu2_bf16(d_dense_inter, total_rows * tp_plan.shared_i_local, cfg.clamped_relu2_scale, stream);
            linear_proj(total_rows, d_dense_inter, bw.shared_w2, d_shared_out);
            allreduce_bf16(d_shared_out, (size_t)total_rows * (size_t)D);

            linear_bf16_to_f32(total_rows, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
            launch_nemochonk_moe_router_topk(
                d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                total_rows, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
            linear_proj(total_rows, d_sc_norm, bw.down_proj, d_h_lat);
            run_moe_routed_experts(bw, total_rows, false);
            allreduce_bf16(d_y_lat, (size_t)total_rows * (size_t)cfg.moe.expert_latent_dim);
            launch_nemochonk_rmsnorm_bf16(
                d_y_lat, bw.routed_norm, d_y_lat_normed, total_rows, cfg.moe.expert_latent_dim, eps, stream);
            linear_proj(total_rows, d_y_lat_normed, bw.up_proj, d_ffn_out);

            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, d_shared_out, bw.ffn_write_logit, bw.ffn_ret_logit,
                total_rows, D, R, cfg.max_forget, stream);
        }
    }

    launch_nemochonk_wide_residual_read_rmsnorm(d_streams, d_final_read_logit, d_final_norm, d_verify_h, total_rows, D, R, eps, stream);
    lm_head_proj(total_rows, d_verify_h, d_logits_local);
    if (!need_full_logits) {
        launch_nemochonk_argmax_f32_batch(d_logits_local, d_verify_argmax, total_rows, cfg.vocab_size, stream);
    }
    if (mtp.has_3tap) {
        run_eagle3_fuse_in_place(total_rows, d_verify_h);
    }
}

void NemoChonkModel::forward_batch_verify_ragged_greedy(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    const int32_t* h_lens,
    int B,
    int32_t* h_out_tokens) {
    if (B <= 0) return;
    int total_rows = 0;
    for (int b = 0; b < B; ++b) total_rows += h_lens[b];
    if (total_rows <= 0) return;
    if (!supports_heterogeneous_batch_verify() || B > max_slots || total_rows > max_packed_verify_rows ||
        !d_ragged_slots || !d_ragged_offsets || !d_ragged_lens || !d_packed_row_slots || !d_packed_row_pos) {
        int off = 0;
        for (int b = 0; b < B; ++b) {
            forward_verify_greedy_slot(h_tokens + off, h_lens[b], h_positions[b], h_out_tokens + off, h_slots[b]);
            off += h_lens[b];
        }
        return;
    }

    std::vector<int32_t> h_offsets((size_t)B);
    std::vector<int32_t> h_row_slots((size_t)total_rows);
    std::vector<int32_t> h_row_pos((size_t)total_rows);
    int off = 0;
    for (int b = 0; b < B; ++b) {
        const int sid = h_slots[b];
        const int L = h_lens[b];
        h_offsets[(size_t)b] = off;
        if (sid >= 0 && sid < (int)slots.size()) {
            auto& sl = slots[(size_t)sid];
            if (!sl.mtp_ring.empty()) {
                flush_mtp_tap_ring(sid);
            }
            sl.verify_pending = true;
            sl.chain_draft_valid = false;
            if (L == 1) sl.last_draft_skipped_mtp = true;
        }
        if (spec_ngram && sid >= 0 && sid < (int)ngram_drafters.size()) {
            ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + off, L);
        }
        for (int t = 0; t < L; ++t) {
            h_row_slots[(size_t)(off + t)] = sid;
            h_row_pos[(size_t)(off + t)] = h_positions[b] + t;
        }
        off += L;
    }

    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rver_toks");
    nc_cuda_check(cudaMemcpyAsync(d_ragged_slots, h_slots, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rver_slots");
    nc_cuda_check(cudaMemcpyAsync(d_ragged_offsets, h_offsets.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rver_offs");
    nc_cuda_check(cudaMemcpyAsync(d_ragged_lens, h_lens, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rver_lens");
    nc_cuda_check(cudaMemcpyAsync(d_packed_row_slots, h_row_slots.data(), (size_t)total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rver_rslots");
    nc_cuda_check(cudaMemcpyAsync(d_packed_row_pos, h_row_pos.data(), (size_t)total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rver_rpos");

    run_batch_verify_ragged_step(B, total_rows, false);

    if (h_out_tokens) {
        nc_cuda_check(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, (size_t)total_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "rver_out");
        nc_cuda_check(cudaStreamSynchronize(stream), "rver_sync");
        check_rdma_ok();
    }
}

void NemoChonkModel::forward_batch_verify_ragged_logits(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    const int32_t* h_lens,
    int B,
    std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    int total_rows = 0;
    for (int b = 0; b < B; ++b) total_rows += h_lens[b];
    if (total_rows <= 0) return;
    h_logits_flat.resize((size_t)total_rows * (size_t)cfg.vocab_size);
    if (!supports_heterogeneous_batch_verify() || B > max_slots || total_rows > max_packed_verify_rows ||
        !d_ragged_slots || !d_ragged_offsets || !d_ragged_lens || !d_packed_row_slots || !d_packed_row_pos) {
        int off = 0;
        for (int b = 0; b < B; ++b) {
            execute_verify_logits_local(
                h_tokens + off, h_lens[b], h_positions[b],
                h_logits_flat.data() + (size_t)off * (size_t)cfg.vocab_size,
                h_slots[b]);
            off += h_lens[b];
        }
        return;
    }

    std::vector<int32_t> h_offsets((size_t)B);
    std::vector<int32_t> h_row_slots((size_t)total_rows);
    std::vector<int32_t> h_row_pos((size_t)total_rows);
    int off = 0;
    for (int b = 0; b < B; ++b) {
        const int sid = h_slots[b];
        const int L = h_lens[b];
        h_offsets[(size_t)b] = off;
        if (sid >= 0 && sid < (int)slots.size()) {
            auto& sl = slots[(size_t)sid];
            if (!sl.mtp_ring.empty()) {
                flush_mtp_tap_ring(sid);
            }
            sl.verify_pending = true;
            sl.chain_draft_valid = false;
            if (L == 1) sl.last_draft_skipped_mtp = true;
        }
        if (spec_ngram && sid >= 0 && sid < (int)ngram_drafters.size()) {
            ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + off, L);
        }
        for (int t = 0; t < L; ++t) {
            h_row_slots[(size_t)(off + t)] = sid;
            h_row_pos[(size_t)(off + t)] = h_positions[b] + t;
        }
        off += L;
    }

    nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, (size_t)total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rvlg_toks");
    nc_cuda_check(cudaMemcpyAsync(d_ragged_slots, h_slots, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rvlg_slots");
    nc_cuda_check(cudaMemcpyAsync(d_ragged_offsets, h_offsets.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rvlg_offs");
    nc_cuda_check(cudaMemcpyAsync(d_ragged_lens, h_lens, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rvlg_lens");
    nc_cuda_check(cudaMemcpyAsync(d_packed_row_slots, h_row_slots.data(), (size_t)total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rvlg_rslots");
    nc_cuda_check(cudaMemcpyAsync(d_packed_row_pos, h_row_pos.data(), (size_t)total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rvlg_rpos");

    run_batch_verify_ragged_step(B, total_rows, true);

    nc_cuda_check(cudaMemcpyAsync(
        h_logits_flat.data(), d_logits_local,
        (size_t)total_rows * (size_t)cfg.vocab_size * sizeof(float),
        cudaMemcpyDeviceToHost, stream), "rvlg_copy");
    nc_cuda_check(cudaStreamSynchronize(stream), "rvlg_sync");
    check_rdma_ok();
}

void NemoChonkModel::set_expert_pool(ExpertPoolClient* pool, int deadline_ms) {
    expert_pool_ = pool;
    expert_pool_deadline_ms_ = (deadline_ms > 0) ? deadline_ms : kExpertPoolDefaultDeadlineMs;
    if (expert_pool_ != nullptr) {
        use_cuda_graph = false;
    }
}

std::string NemoChonkModel::expert_pool_quant_format() const {
    for (const auto& bw : blocks) {
        if (bw.spec.ffn != NemoChonkFfnType::MoE) continue;
        if (bw.has_exl3_experts()) return "exl3";
        if (bw.exp_w1 != nullptr) return "mxfp4";
    }
    return has_exl3_weights ? "exl3" : "mxfp4";
}

bool NemoChonkModel::eval_routed_experts(
    int block_idx, int T, int K,
    const uint16_t* h_lat_bf16, const int32_t* h_ids, const float* h_wts,
    uint16_t* h_out_bf16) {
    if (tp_size > 1) return false;
    if (!h_lat_bf16 || !h_ids || !h_wts || !h_out_bf16) return false;
    if (block_idx < 0 || static_cast<size_t>(block_idx) >= blocks.size()) return false;
    if (T <= 0 || T > max_chunk || K != cfg.moe.num_experts_per_tok) return false;
    auto& bw = blocks[(size_t)block_idx];
    if (bw.spec.ffn != NemoChonkFfnType::MoE) return false;
    if (!bw.has_exl3_experts() && bw.exp_w1 == nullptr) return false;

    std::lock_guard<std::mutex> lk(expert_pool_eval_mu_);
    const size_t lat_elems = (size_t)T * (size_t)cfg.moe.expert_latent_dim;
    const size_t route_elems = (size_t)T * (size_t)K;
    nc_cuda_check(cudaMemcpyAsync(d_h_lat, h_lat_bf16, lat_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "pool_srv_lat_h2d");
    nc_cuda_check(cudaMemcpyAsync(d_moe_ids, h_ids, route_elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pool_srv_ids_h2d");
    nc_cuda_check(cudaMemcpyAsync(d_moe_slot_ids, h_ids, route_elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pool_srv_sids_h2d");
    nc_cuda_check(cudaMemcpyAsync(d_moe_wts, h_wts, route_elems * sizeof(float), cudaMemcpyHostToDevice, stream), "pool_srv_wts_h2d");
    run_moe_routed_experts(bw, T, true, false);
    nc_cuda_check(cudaMemcpyAsync(h_out_bf16, d_y_lat, lat_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "pool_srv_out_d2h");
    nc_cuda_check(cudaStreamSynchronize(stream), "pool_srv_sync");
    return true;
}

}
