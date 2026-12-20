#include "telemetry.hpp"
#include "async_io.hpp"
#include "models/ergo/cuda/model.hpp"
#include "cuda/kernels_exl3.cuh"
#include <cuda_fp8.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>

namespace ink {

ErgoModel::~ErgoModel() {
    bool peer_gone = false;
    if (tp_size > 1 && tp_rank == 0) {
        try {
            TpStepCmd cmd{};
            cmd.op = TpOp::Shutdown;
            tp_comm.ctrl.broadcast_cmd(cmd, {}, {}, {});
        } catch (...) {
            peer_gone = true;
        }
    }
    if (stream) cudaStreamSynchronize(stream);
    cuda_exl3::clear_exl3_fp8_dense_scale_cache();
    if (peer_gone) {
        tp_comm.abort();
    } else {
        tp_comm.shutdown();
    }
    if (!hot_log_path.empty() && !hot_profile.empty()) {
        hot_profile.save_json(hot_log_path);
    }
    cpu_pool.destroy();
    tier_pool.destroy();
    for (int pi = 0; pi < kMaxPeerGpus; ++pi) {
        auto& pg = peer_gpus[pi];
        if (!pg.active) continue;
        cudaSetDevice(pg.dev);
        if (pg.cublas) { cublasDestroy(pg.cublas); pg.cublas = nullptr; }
        if (pg.stream) { cudaStreamDestroy(pg.stream); pg.stream = nullptr; }
        if (pg.dma_stream) { cudaStreamDestroy(pg.dma_stream); pg.dma_stream = nullptr; }
        if (pg.ev_done) { cudaEventDestroy(pg.ev_done); pg.ev_done = nullptr; }
        if (pg.d_norm) { cudaFree(pg.d_norm); pg.d_norm = nullptr; }
        if (pg.d_norm_h64) { cudaFree(pg.d_norm_h64); pg.d_norm_h64 = nullptr; }
        if (pg.d_inter) { cudaFree(pg.d_inter); pg.d_inter = nullptr; }
        if (pg.d_out) { cudaFree(pg.d_out); pg.d_out = nullptr; }
        if (pg.d_exl3_xh) { cudaFree(pg.d_exl3_xh); pg.d_exl3_xh = nullptr; }
        if (pg.d_expert_w_bf16) { cudaFree(pg.d_expert_w_bf16); pg.d_expert_w_bf16 = nullptr; }
        if (pg.d_prefill_exp_x) { cudaFree(pg.d_prefill_exp_x); pg.d_prefill_exp_x = nullptr; }
        if (pg.d_prefill_exp_inter) { cudaFree(pg.d_prefill_exp_inter); pg.d_prefill_exp_inter = nullptr; }
        if (pg.d_prefill_exp_out) { cudaFree(pg.d_prefill_exp_out); pg.d_prefill_exp_out = nullptr; }
        if (pg.d_moe_accum) { cudaFree(pg.d_moe_accum); pg.d_moe_accum = nullptr; }
        if (pg.d_expert_norm) { cudaFree(pg.d_expert_norm); pg.d_expert_norm = nullptr; }
        for (float* p : pg.d_layer_expert_norm) {
            if (p) cudaFree(p);
        }
        pg.d_layer_expert_norm.clear();
        if (pg.d_prefill_row_ids) { cudaFree(pg.d_prefill_row_ids); pg.d_prefill_row_ids = nullptr; }
        if (pg.d_prefill_row_wts) { cudaFree(pg.d_prefill_row_wts); pg.d_prefill_row_wts = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (pg.d_stage[s]) { cudaFree(pg.d_stage[s]); pg.d_stage[s] = nullptr; }
            if (pg.ev_dma[s]) { cudaEventDestroy(pg.ev_dma[s]); pg.ev_dma[s] = nullptr; }
            if (pg.ev_comp[s]) { cudaEventDestroy(pg.ev_comp[s]); pg.ev_comp[s] = nullptr; }
        }
        if (pg.h_out_pinned) { cudaFreeHost(pg.h_out_pinned); pg.h_out_pinned = nullptr; }
        pg.active = false;
    }
    cudaSetDevice(0);
    if (ev_norm_ready_g0) { cudaEventDestroy(ev_norm_ready_g0); ev_norm_ready_g0 = nullptr; }
    num_peer_gpus = 0;
    if (h_prefill_row_ids_pinned) {
        cudaFreeHost(h_prefill_row_ids_pinned);
        h_prefill_row_ids_pinned = nullptr;
    }
    if (h_prefill_row_wts_pinned) {
        cudaFreeHost(h_prefill_row_wts_pinned);
        h_prefill_row_wts_pinned = nullptr;
    }
    if (h_norm_bf16_pinned) {
        cudaFreeHost(h_norm_bf16_pinned);
        h_norm_bf16_pinned = nullptr;
    }
    if (h_cpu_out_pinned) {
        cudaFreeHost(h_cpu_out_pinned);
        h_cpu_out_pinned = nullptr;
    }
    if (!h_topk_ids.empty()) cudaHostUnregister(h_topk_ids.data());
    if (!h_topk_wts.empty()) cudaHostUnregister(h_topk_wts.data());
    if (hicache_io_ev) {
        cudaEventDestroy(hicache_io_ev);
        hicache_io_ev = nullptr;
    }
    for (size_t i = 0; i < hicache_host_allocs.size(); ++i) {
        if (!hicache_host_allocs[i]) continue;
        if (i < hicache_host_is_pinned.size() && hicache_host_is_pinned[i]) {
            cudaFreeHost(hicache_host_allocs[i]);
        } else {
            std::free(hicache_host_allocs[i]);
        }
    }
    hicache_host_allocs.clear();
    hicache_host_is_pinned.clear();
    for (void* p : owned_allocs) {
        if (p) cudaFree(p);
    }
    owned_allocs.clear();
    if (cublas) {
        cublasDestroy(cublas);
        cublas = nullptr;
    }
    if (stream) {
        cudaStreamDestroy(stream);
        stream = nullptr;
    }
}

void* ErgoModel::gpu_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("ErgoModel cudaMalloc failed (") +
                                 std::to_string(bytes) + " B): " + cudaGetErrorString(err));
    }
    owned_allocs.push_back(p);
    return p;
}

float* ErgoModel::upload_f32(const SafetensorsFile& st, const std::string& name) {
    const auto& meta = st.info(name);
    std::vector<uint8_t> buf(meta.nbytes);
    st.read_into(name, buf.data(), buf.size());
    float* d = static_cast<float*>(gpu_alloc(meta.nbytes));
    cudaMemcpy(d, buf.data(), meta.nbytes, cudaMemcpyHostToDevice);
    return d;
}

float* ErgoModel::upload_f32_rows(const SafetensorsFile& st, const std::string& name,
                                  int row_start, int local_rows, int row_elems) {
    const size_t byte_off = (size_t)row_start * (size_t)row_elems * sizeof(float);
    const size_t byte_len = (size_t)local_rows * (size_t)row_elems * sizeof(float);
    std::vector<uint8_t> buf(byte_len);
    st.read_slice(name, byte_off, buf.data(), byte_len);
    float* d = static_cast<float*>(gpu_alloc(byte_len));
    cudaMemcpy(d, buf.data(), byte_len, cudaMemcpyHostToDevice);
    return d;
}

__nv_bfloat16* ErgoModel::upload_bf16(const SafetensorsFile& st, const std::string& name) {
    const auto& meta = st.info(name);
    std::vector<uint8_t> buf(meta.nbytes);
    st.read_into(name, buf.data(), buf.size());
    if (meta.dtype == "F32") {
        size_t n = meta.nbytes / sizeof(float);
        const float* src = reinterpret_cast<const float*>(buf.data());
        std::vector<__nv_bfloat16> bf(n);
        for (size_t i = 0; i < n; ++i) {
            bf[i] = __float2bfloat16(src[i]);
        }
        __nv_bfloat16* d = static_cast<__nv_bfloat16*>(gpu_alloc(n * sizeof(__nv_bfloat16)));
        cudaMemcpy(d, bf.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        return d;
    }
    __nv_bfloat16* d = static_cast<__nv_bfloat16*>(gpu_alloc(meta.nbytes));
    cudaMemcpy(d, buf.data(), meta.nbytes, cudaMemcpyHostToDevice);
    return d;
}

static bool is_transposed_bf16_shared_proj(const std::string& name, const TensorMeta& meta, int logical_cols) {
    const bool is_shared =
        (name.size() >= 14 && name.compare(name.size() - 14, 14, "shared_up_proj") == 0) ||
        (name.size() >= 16 && name.compare(name.size() - 16, 16, "shared_down_proj") == 0);
    if (!is_shared || meta.shape.size() != 2) return false;
    // Raw Amazon-FMR/Ergo stores BF16 shared_up_proj / shared_down_proj as [in, out] = [logical_cols, logical_rows].
    return static_cast<int>(meta.shape[0]) == logical_cols &&
           static_cast<int>(meta.shape[1]) != logical_cols;
}

static bool has_exl3_triple(const SafetensorsFile& st, const std::string& prefix) {
    return st.has(prefix + ".trellis") && st.has(prefix + ".suh") && st.has(prefix + ".svh");
}

std::string ErgoModel::resolve_exl3_prefix(const SafetensorsFile& st, const std::string& name) {
    std::string base = name;
    if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
        base.resize(base.size() - 7);
    }
    if (has_exl3_triple(st, base)) return base;
    if (has_exl3_triple(st, "model." + base)) return "model." + base;
    if (base == "output") {
        if (has_exl3_triple(st, "lm_head")) return "lm_head";
        if (has_exl3_triple(st, "model.lm_head")) return "model.lm_head";
    }
    return {};
}

std::string ErgoModel::resolve_exl3_expert_prefix(const SafetensorsFile& st, int layer_idx, int expert_idx) {
    const std::string p1 = "model.layers." + std::to_string(layer_idx) +
                           ".mlp.experts." + std::to_string(expert_idx) + ".";
    if (has_exl3_triple(st, p1 + "up_proj") && has_exl3_triple(st, p1 + "down_proj")) {
        return p1;
    }
    const std::string p2 = "layers." + std::to_string(layer_idx) +
                           ".feed_forward.experts." + std::to_string(expert_idx) + ".";
    if (has_exl3_triple(st, p2 + "up_proj") && has_exl3_triple(st, p2 + "down_proj")) {
        return p2;
    }
    return {};
}

static uint16_t validate_exl3_triple(const SafetensorsFile& st, const std::string& prefix,
                                     int expected_rows, int expected_cols) {
    if (expected_rows <= 0 || expected_cols <= 0 ||
        (expected_rows & 127) != 0 || (expected_cols & 127) != 0) {
        throw std::runtime_error("EXL3 projection dimensions must be positive multiples of 128 for " + prefix +
                                 " (got N=" + std::to_string(expected_rows) +
                                 ", K=" + std::to_string(expected_cols) + ")");
    }
    if (st.has(prefix + ".mcg") || st.has(prefix + ".q4nx") ||
        st.has(prefix + ".r4nx") || st.has(prefix + ".3inst")) {
        throw std::runtime_error("Unsupported EXL3 codebook marker for " + prefix +
                                 " (only 'mul1' is supported)");
    }
    const auto& mt = st.info(prefix + ".trellis");
    if (mt.dtype != "I16") {
        throw std::runtime_error("Expected I16 EXL3 trellis dtype for " + prefix + ", got " + mt.dtype);
    }
    if (mt.shape.size() != 3) {
        throw std::runtime_error("Expected 3D EXL3 trellis for " + prefix);
    }
    const int k_in = (int)(mt.shape[0] * 16);
    const int n_out = (int)(mt.shape[1] * 16);
    const uint16_t bpb = (uint16_t)mt.shape[2];
    if (k_in != expected_cols || n_out != expected_rows) {
        throw std::runtime_error("EXL3 trellis shape mismatch for " + prefix +
                                 ": got [K=" + std::to_string(k_in) + ", N=" + std::to_string(n_out) +
                                 "], expected [K=" + std::to_string(expected_cols) +
                                 ", N=" + std::to_string(expected_rows) + "]");
    }
    if (!ErgoExl3Spec::is_valid_bpb(bpb)) {
        throw std::runtime_error("Unsupported EXL3 trellis bpb=" + std::to_string(bpb) + " for " + prefix);
    }
    const size_t want_t_bytes = ErgoExl3Spec::trellis_bytes(expected_rows, expected_cols, bpb);
    if (mt.nbytes != want_t_bytes) {
        throw std::runtime_error("EXL3 trellis byte size mismatch for " + prefix +
                                 ": expected " + std::to_string(want_t_bytes) +
                                 ", got " + std::to_string(mt.nbytes));
    }
    const auto& m_suh = st.info(prefix + ".suh");
    if (m_suh.dtype != "F16" || m_suh.nbytes != (size_t)expected_cols * sizeof(uint16_t)) {
        throw std::runtime_error("Invalid EXL3 suh tensor for " + prefix +
                                 " (expected F16[" + std::to_string(expected_cols) + "], got " +
                                 m_suh.dtype + " " + std::to_string(m_suh.nbytes) + " bytes)");
    }
    const auto& m_svh = st.info(prefix + ".svh");
    if (m_svh.dtype != "F16" || m_svh.nbytes != (size_t)expected_rows * sizeof(uint16_t)) {
        throw std::runtime_error("Invalid EXL3 svh tensor for " + prefix +
                                 " (expected F16[" + std::to_string(expected_rows) + "], got " +
                                 m_svh.dtype + " " + std::to_string(m_svh.nbytes) + " bytes)");
    }
    return bpb;
}

static void pread_exact_slice(int fd, uint64_t offset, uint8_t* dst, size_t len) {
    size_t done = 0;
    while (done < len) {
#ifdef _WIN32
        const auto n = win32::pread_fd(fd, dst + done, len - done, static_cast<int64_t>(offset + done));
#else
        const ssize_t n = ::pread(fd, dst + done, len - done, static_cast<off_t>(offset + done));
#endif
        if (n > 0) {
            done += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) {
            throw std::runtime_error("Incomplete EXL3 expert read");
        }
        const int err = errno;
        if (err == EINTR) continue;
        throw std::system_error(err, std::generic_category(), "EXL3 expert pread failed");
    }
}

static void read_exl3_expert_blob(const SafetensorsFile& st, const std::string& ep,
                                  const ErgoExpertLayout& layout, uint8_t* dst) {
    struct SliceSpec {
        const char* suffix;
        size_t dest_off;
        size_t len;
    };
    const SliceSpec specs[6] = {
        {"up_proj.trellis",   layout.off_up_a,    layout.len_up_a},
        {"up_proj.suh",       layout.off_up_sc,   layout.len_up_sc},
        {"up_proj.svh",       layout.off_up_b,    layout.len_up_b},
        {"down_proj.trellis", layout.off_down_a,  layout.len_down_a},
        {"down_proj.suh",     layout.off_down_sc, layout.len_down_sc},
        {"down_proj.svh",     layout.off_down_b,  layout.len_down_b},
    };

    struct ResolvedPart {
        SafetensorsFile::ResolvedSlice rs;
        size_t dest_off = 0;
        size_t len = 0;
        bool use_direct = false;
        uint64_t io_off = 0;
        size_t io_len = 0;
        size_t bounce_off = 0;
        size_t rel = 0;
        bool direct_into_dst = false;
        size_t chunk_begin = 0;
        size_t chunk_end = 0;
    };

    std::array<ResolvedPart, 6> parts{};
    size_t total_bounce = 0;
    bool any_large = false;
    for (size_t i = 0; i < 6; ++i) {
        auto& p = parts[i];
        p.dest_off = specs[i].dest_off;
        p.len = specs[i].len;
        if (p.len == 0) continue;
        if (!dst || p.dest_off > layout.total_bytes || p.len > layout.total_bytes - p.dest_off) {
            throw std::out_of_range("EXL3 expert destination out of bounds");
        }
        p.rs = st.resolve(ep + specs[i].suffix);
        if (p.rs.file_offset < 0 || p.len > p.rs.nbytes) {
            throw std::out_of_range("EXL3 expert tensor slice out of bounds");
        }
        if (p.len >= 512u * 1024u) any_large = true;
#ifdef __linux__
        static const bool allow_odirect = []() {
            const char* ev = std::getenv("WARPGRID_ERGO_ODIRECT");
            return !(ev && ev[0] == '0');
        }();
        if (allow_odirect && p.rs.fd_direct >= 0) {
            constexpr uint64_t kAlign = 4096ULL;
            const uint64_t foff = static_cast<uint64_t>(p.rs.file_offset);
            const uint64_t aoff = foff & ~(kAlign - 1ULL);
            const size_t rel = static_cast<size_t>(foff - aoff);
            const size_t alen = static_cast<size_t>((rel + p.len + kAlign - 1ULL) & ~(kAlign - 1ULL));
            p.use_direct = true;
            p.io_off = aoff;
            p.io_len = alen;
            p.rel = rel;
            const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst + p.dest_off);
            if (rel == 0 && alen == p.len && (dst_addr & (kAlign - 1ULL)) == 0) {
                p.direct_into_dst = true;
            } else {
                p.direct_into_dst = false;
                p.bounce_off = total_bounce;
                total_bounce += alen;
            }
            continue;
        }
#endif
        p.use_direct = false;
        p.io_off = static_cast<uint64_t>(p.rs.file_offset);
        p.io_len = p.len;
        p.direct_into_dst = true;
    }

#ifdef __linux__
    if (any_large) {
        struct ErgoIoCtx {
            AsyncBlockReader reader{64u, true};
            AlignedPinnedBuffer bounce;
            std::vector<ExpertFileRange> ranges;
            std::vector<int64_t> results;
        };
        thread_local ErgoIoCtx ctx;
        if (ctx.reader.has_io_uring()) {
            if (total_bounce > ctx.bounce.capacity()) {
                ctx.bounce.allocate(total_bounce, /*pin_if_cuda=*/false);
            }
            uint8_t* bounce_base = static_cast<uint8_t*>(ctx.bounce.data());
            ctx.ranges.clear();
            constexpr size_t kChunkBytes = 512u * 1024u;
            for (size_t i = 0; i < 6; ++i) {
                auto& p = parts[i];
                if (p.len == 0) continue;
                p.chunk_begin = ctx.ranges.size();
                uint8_t* io_dst = p.direct_into_dst ? (dst + p.dest_off) : (bounce_base + p.bounce_off);
                const int io_fd = p.use_direct ? p.rs.fd_direct : p.rs.fd;
                const int fb_fd = p.use_direct ? p.rs.fd : -1;
                size_t pos = 0;
                while (pos < p.io_len) {
                    const size_t n = std::min(kChunkBytes, p.io_len - pos);
                    ctx.ranges.push_back(ExpertFileRange{io_fd, p.io_off + pos, io_dst + pos, n, 0, -1, fb_fd});
                    pos += n;
                }
                p.chunk_end = ctx.ranges.size();
            }
            ctx.results.assign(ctx.ranges.size(), -ENOSYS);
            const bool ran = ctx.reader.submit_expert_ranges(
                ctx.ranges.data(), ctx.ranges.size(), ctx.results.data());
            if (ran) {
                for (size_t i = 0; i < 6; ++i) {
                    const auto& p = parts[i];
                    if (p.len == 0) continue;
                    bool ok = true;
                    size_t got_total = 0;
                    for (size_t k = p.chunk_begin; k < p.chunk_end; ++k) {
                        const int64_t res = ctx.results[k];
                        const auto& r = ctx.ranges[k];
                        if (res <= 0 || static_cast<size_t>(res) > r.size) {
                            ok = false;
                            break;
                        }
                        got_total += static_cast<size_t>(res);
                        if (static_cast<size_t>(res) < r.size) {
                            // Short read (e.g. EOF on O_DIRECT aligned tail): only OK if it covers the requested bytes.
                            if (k + 1 != p.chunk_end || got_total < p.rel + p.len) {
                                ok = false;
                            }
                            break;
                        }
                    }
                    if (!ok || got_total < p.rel + p.len) {
                        pread_exact_slice(p.rs.fd, static_cast<uint64_t>(p.rs.file_offset),
                                          dst + p.dest_off, p.len);
                    } else if (!p.direct_into_dst) {
                        std::memcpy(dst + p.dest_off, bounce_base + p.bounce_off + p.rel, p.len);
                    }
                }
                return;
            }
        }
    }
#endif

    for (size_t i = 0; i < 6; ++i) {
        const auto& p = parts[i];
        if (p.len == 0) continue;
        pread_exact_slice(p.rs.fd, static_cast<uint64_t>(p.rs.file_offset), dst + p.dest_off, p.len);
    }
}

ErgoLinearWeight ErgoModel::upload_linear(const SafetensorsFile& st, const std::string& name, int rows, int cols, bool need_gemm_scratch) {
    ErgoLinearWeight w{};
    w.rows = rows;
    w.cols = cols;
    const std::string exl3_p = resolve_exl3_prefix(st, name);
    if (!exl3_p.empty()) {
        const uint16_t bpb = validate_exl3_triple(st, exl3_p, rows, cols);
        const auto& mt = st.info(exl3_p + ".trellis");
        std::vector<uint8_t> tbuf(mt.nbytes);
        st.read_into(exl3_p + ".trellis", tbuf.data(), tbuf.size());
        w.exl3_trellis = static_cast<uint8_t*>(gpu_alloc(tbuf.size()));
        cudaMemcpy(w.exl3_trellis, tbuf.data(), tbuf.size(), cudaMemcpyHostToDevice);

        std::vector<uint16_t> suh((size_t)cols), svh((size_t)rows);
        st.read_into(exl3_p + ".suh", suh.data(), suh.size() * sizeof(uint16_t));
        st.read_into(exl3_p + ".svh", svh.data(), svh.size() * sizeof(uint16_t));
        w.exl3_suh = static_cast<uint16_t*>(gpu_alloc(suh.size() * sizeof(uint16_t)));
        w.exl3_svh = static_cast<uint16_t*>(gpu_alloc(svh.size() * sizeof(uint16_t)));
        cudaMemcpy(w.exl3_suh, suh.data(), suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(w.exl3_svh, svh.data(), svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        w.exl3_bpb = bpb;
        has_exl3_weights = true;
        has_exl3_dense = true;
        if (need_gemm_scratch && (!ErgoExl3Spec::is_integer_bpb(bpb) || bpb == 16u || bpb == 112u)) {
            fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)w.rows * (size_t)w.cols);
        }
        return w;
    }
    const std::string fp8_name = name + "_fp8";
    std::string sc_name = name + "_scale";
    if (!st.has(sc_name) && st.has(name + "_fp8_scale")) sc_name = name + "_fp8_scale";
    if (st.has(fp8_name) && st.has(sc_name)) {
        const auto& m_fp8 = st.info(fp8_name);
        std::vector<uint8_t> buf(m_fp8.nbytes);
        st.read_into(fp8_name, buf.data(), buf.size());
        w.fp8 = static_cast<uint8_t*>(gpu_alloc(m_fp8.nbytes));
        cudaMemcpy(w.fp8, buf.data(), m_fp8.nbytes, cudaMemcpyHostToDevice);
        w.scale = upload_f32(st, sc_name);
        if (need_gemm_scratch) {
            fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)rows * (size_t)cols);
        }
        return w;
    }
    const auto& meta = st.info(name);
    if (is_transposed_bf16_shared_proj(name, meta, cols) && static_cast<int>(meta.shape[1]) == rows) {
        std::vector<uint8_t> buf(meta.nbytes);
        st.read_into(name, buf.data(), buf.size());
        std::vector<__nv_bfloat16> dst((size_t)rows * (size_t)cols);
        if (meta.dtype == "F32") {
            const float* src = reinterpret_cast<const float*>(buf.data());
            for (int c = 0; c < cols; ++c) {
                for (int r = 0; r < rows; ++r) {
                    dst[(size_t)r * (size_t)cols + (size_t)c] = __float2bfloat16(src[(size_t)c * (size_t)rows + (size_t)r]);
                }
            }
        } else {
            const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(buf.data());
            for (int c = 0; c < cols; ++c) {
                for (int r = 0; r < rows; ++r) {
                    dst[(size_t)r * (size_t)cols + (size_t)c] = src[(size_t)c * (size_t)rows + (size_t)r];
                }
            }
        }
        w.bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(dst.size() * sizeof(__nv_bfloat16)));
        cudaMemcpy(w.bf16, dst.data(), dst.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        return w;
    }
    w.bf16 = upload_bf16(st, name);
    return w;
}

ErgoLinearWeight ErgoModel::upload_linear_rows(const SafetensorsFile& st, const std::string& name,
                                               int row_start, int local_rows, int cols, bool need_gemm_scratch,
                                               int total_rows) {
    if (tp_size <= 1) {
        return upload_linear(st, name, local_rows, cols, need_gemm_scratch);
    }
    ErgoLinearWeight w{};
    w.rows = local_rows;
    w.cols = cols;
    const std::string exl3_p = resolve_exl3_prefix(st, name);
    if (!exl3_p.empty()) {
        if ((row_start & 127) != 0 || (local_rows & 127) != 0) {
            throw std::runtime_error("EXL3 row sharding requires 128-aligned rows for " + exl3_p);
        }
        const int full_rows = (total_rows > 0) ? total_rows : (local_rows * tp_size);
        if (row_start < 0 || local_rows <= 0 || row_start + local_rows > full_rows) {
            throw std::runtime_error("EXL3 row shard out of bounds for " + exl3_p);
        }
        const uint16_t bpb = validate_exl3_triple(st, exl3_p, full_rows, cols);
        const size_t tk_cnt = (size_t)(cols / 16);
        const size_t full_tn = (size_t)(full_rows / 16);
        const size_t local_tn = (size_t)(local_rows / 16);
        const size_t tile_bytes = (size_t)bpb * sizeof(uint16_t);
        const size_t full_row_bytes = full_tn * tile_bytes;
        const size_t local_row_bytes = local_tn * tile_bytes;
        const size_t col_off_bytes = (size_t)(row_start / 16) * tile_bytes;
        std::vector<uint8_t> local_t(tk_cnt * local_row_bytes);
        const auto rs_t = st.resolve(exl3_p + ".trellis");
        for (size_t tk = 0; tk < tk_cnt; ++tk) {
            SafetensorsFile::pread_resolved(
                rs_t, tk * full_row_bytes + col_off_bytes,
                local_t.data() + tk * local_row_bytes, local_row_bytes);
        }
        w.exl3_trellis = static_cast<uint8_t*>(gpu_alloc(local_t.size()));
        cudaMemcpy(w.exl3_trellis, local_t.data(), local_t.size(), cudaMemcpyHostToDevice);

        std::vector<uint16_t> suh((size_t)cols), svh((size_t)local_rows);
        st.read_into(exl3_p + ".suh", suh.data(), suh.size() * sizeof(uint16_t));
        st.read_slice(exl3_p + ".svh", (size_t)row_start * sizeof(uint16_t),
                      svh.data(), svh.size() * sizeof(uint16_t));
        w.exl3_suh = static_cast<uint16_t*>(gpu_alloc(suh.size() * sizeof(uint16_t)));
        w.exl3_svh = static_cast<uint16_t*>(gpu_alloc(svh.size() * sizeof(uint16_t)));
        cudaMemcpy(w.exl3_suh, suh.data(), suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(w.exl3_svh, svh.data(), svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        w.exl3_bpb = bpb;
        has_exl3_weights = true;
        has_exl3_dense = true;
        if (need_gemm_scratch && (!ErgoExl3Spec::is_integer_bpb(bpb) || bpb == 16u || bpb == 112u)) {
            fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)w.rows * (size_t)w.cols);
        }
        return w;
    }
    const std::string fp8_name = name + "_fp8";
    std::string sc_name = name + "_scale";
    if (!st.has(sc_name) && st.has(name + "_fp8_scale")) sc_name = name + "_fp8_scale";
    if (st.has(fp8_name) && st.has(sc_name)) {
        const size_t w_off = (size_t)row_start * (size_t)cols;
        const size_t w_len = (size_t)local_rows * (size_t)cols;
        std::vector<uint8_t> buf(w_len);
        st.read_slice(fp8_name, w_off, buf.data(), w_len);
        w.fp8 = static_cast<uint8_t*>(gpu_alloc(w_len));
        cudaMemcpy(w.fp8, buf.data(), w_len, cudaMemcpyHostToDevice);
        w.scale = upload_f32_rows(st, sc_name, row_start, local_rows, 1);
        if (need_gemm_scratch) {
            fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)local_rows * (size_t)cols);
        }
        return w;
    }
    const auto& meta = st.info(name);
    const size_t n = (size_t)local_rows * (size_t)cols;
    if (is_transposed_bf16_shared_proj(name, meta, cols)) {
        // Stored as [cols, total_rows]; extract columns [row_start, row_start + local_rows) and transpose to [local_rows, cols].
        const int total_rows = static_cast<int>(meta.shape[1]);
        std::vector<uint8_t> full(meta.nbytes);
        st.read_into(name, full.data(), full.size());
        std::vector<__nv_bfloat16> dst(n);
        if (meta.dtype == "F32") {
            const float* src = reinterpret_cast<const float*>(full.data());
            for (int c = 0; c < cols; ++c) {
                const float* srow = src + (size_t)c * (size_t)total_rows + (size_t)row_start;
                for (int r = 0; r < local_rows; ++r) {
                    dst[(size_t)r * (size_t)cols + (size_t)c] = __float2bfloat16(srow[r]);
                }
            }
        } else {
            const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(full.data());
            for (int c = 0; c < cols; ++c) {
                const __nv_bfloat16* srow = src + (size_t)c * (size_t)total_rows + (size_t)row_start;
                for (int r = 0; r < local_rows; ++r) {
                    dst[(size_t)r * (size_t)cols + (size_t)c] = srow[r];
                }
            }
        }
        w.bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(dst.size() * sizeof(__nv_bfloat16)));
        cudaMemcpy(w.bf16, dst.data(), dst.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        return w;
    }
    if (meta.dtype == "F32") {
        std::vector<float> fbuf(n);
        st.read_slice(name, (size_t)row_start * (size_t)cols * sizeof(float), fbuf.data(), n * sizeof(float));
        std::vector<__nv_bfloat16> bf(n);
        for (size_t i = 0; i < n; ++i) bf[i] = __float2bfloat16(fbuf[i]);
        w.bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(n * sizeof(__nv_bfloat16)));
        cudaMemcpy(w.bf16, bf.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    } else {
        std::vector<uint8_t> buf(n * sizeof(__nv_bfloat16));
        st.read_slice(name, (size_t)row_start * (size_t)cols * sizeof(__nv_bfloat16), buf.data(), buf.size());
        w.bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(buf.size()));
        cudaMemcpy(w.bf16, buf.data(), buf.size(), cudaMemcpyHostToDevice);
    }
    return w;
}

ErgoLinearWeight ErgoModel::upload_linear_cols(const SafetensorsFile& st, const std::string& name,
                                               int rows, int total_cols, int col_start, int local_cols,
                                               bool need_gemm_scratch) {
    if (col_start == 0 && local_cols == total_cols) {
        return upload_linear(st, name, rows, total_cols, need_gemm_scratch);
    }
    ErgoLinearWeight w{};
    w.rows = rows;
    w.cols = local_cols;
    const std::string exl3_p = resolve_exl3_prefix(st, name);
    if (!exl3_p.empty()) {
        if ((col_start & 127) != 0 || (local_cols & 127) != 0) {
            throw std::runtime_error("EXL3 col sharding requires 128-aligned cols for " + exl3_p);
        }
        const uint16_t bpb = validate_exl3_triple(st, exl3_p, rows, total_cols);
        const size_t full_tn = (size_t)(rows / 16);
        const size_t tile_bytes = (size_t)bpb * sizeof(uint16_t);
        const size_t off_bytes = (size_t)(col_start / 16) * full_tn * tile_bytes;
        const size_t local_bytes = (size_t)(local_cols / 16) * full_tn * tile_bytes;
        std::vector<uint8_t> local_t(local_bytes);
        st.read_slice(exl3_p + ".trellis", off_bytes, local_t.data(), local_t.size());
        w.exl3_trellis = static_cast<uint8_t*>(gpu_alloc(local_t.size()));
        cudaMemcpy(w.exl3_trellis, local_t.data(), local_t.size(), cudaMemcpyHostToDevice);

        std::vector<uint16_t> suh((size_t)local_cols), svh((size_t)rows);
        st.read_slice(exl3_p + ".suh", (size_t)col_start * sizeof(uint16_t),
                      suh.data(), suh.size() * sizeof(uint16_t));
        st.read_into(exl3_p + ".svh", svh.data(), svh.size() * sizeof(uint16_t));
        w.exl3_suh = static_cast<uint16_t*>(gpu_alloc(suh.size() * sizeof(uint16_t)));
        w.exl3_svh = static_cast<uint16_t*>(gpu_alloc(svh.size() * sizeof(uint16_t)));
        cudaMemcpy(w.exl3_suh, suh.data(), suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(w.exl3_svh, svh.data(), svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        w.exl3_bpb = bpb;
        has_exl3_weights = true;
        has_exl3_dense = true;
        if (need_gemm_scratch && (!ErgoExl3Spec::is_integer_bpb(bpb) || bpb == 16u || bpb == 112u)) {
            fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)w.rows * (size_t)w.cols);
        }
        return w;
    }
    const std::string fp8_name = name + "_fp8";
    std::string sc_name = name + "_scale";
    if (!st.has(sc_name) && st.has(name + "_fp8_scale")) sc_name = name + "_fp8_scale";
    if (st.has(fp8_name) && st.has(sc_name)) {
        const auto& m_fp8 = st.info(fp8_name);
        std::vector<uint8_t> full(m_fp8.nbytes);
        st.read_into(fp8_name, full.data(), full.size());
        std::vector<uint8_t> sliced((size_t)rows * (size_t)local_cols);
        for (int r = 0; r < rows; ++r) {
            std::memcpy(sliced.data() + (size_t)r * (size_t)local_cols,
                        full.data() + (size_t)r * (size_t)total_cols + (size_t)col_start,
                        (size_t)local_cols);
        }
        w.fp8 = static_cast<uint8_t*>(gpu_alloc(sliced.size()));
        cudaMemcpy(w.fp8, sliced.data(), sliced.size(), cudaMemcpyHostToDevice);
        w.scale = upload_f32(st, sc_name);
        if (need_gemm_scratch) {
            fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)rows * (size_t)local_cols);
        }
        return w;
    }
    const auto& meta = st.info(name);
    std::vector<uint8_t> full(meta.nbytes);
    st.read_into(name, full.data(), full.size());
    std::vector<__nv_bfloat16> sliced((size_t)rows * (size_t)local_cols);
    if (is_transposed_bf16_shared_proj(name, meta, total_cols) && static_cast<int>(meta.shape[1]) == rows) {
        // Stored as [total_cols, rows]; extract rows [col_start, col_start + local_cols) and transpose to [rows, local_cols].
        if (meta.dtype == "F32") {
            const float* src = reinterpret_cast<const float*>(full.data());
            for (int c = 0; c < local_cols; ++c) {
                const float* srow = src + (size_t)(col_start + c) * (size_t)rows;
                for (int r = 0; r < rows; ++r) {
                    sliced[(size_t)r * (size_t)local_cols + (size_t)c] = __float2bfloat16(srow[r]);
                }
            }
        } else {
            const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(full.data());
            for (int c = 0; c < local_cols; ++c) {
                const __nv_bfloat16* srow = src + (size_t)(col_start + c) * (size_t)rows;
                for (int r = 0; r < rows; ++r) {
                    sliced[(size_t)r * (size_t)local_cols + (size_t)c] = srow[r];
                }
            }
        }
    } else if (meta.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(full.data());
        for (int r = 0; r < rows; ++r) {
            const float* srow = src + (size_t)r * (size_t)total_cols + (size_t)col_start;
            __nv_bfloat16* drow = sliced.data() + (size_t)r * (size_t)local_cols;
            for (int c = 0; c < local_cols; ++c) drow[c] = __float2bfloat16(srow[c]);
        }
    } else {
        const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(full.data());
        for (int r = 0; r < rows; ++r) {
            std::memcpy(sliced.data() + (size_t)r * (size_t)local_cols,
                        src + (size_t)r * (size_t)total_cols + (size_t)col_start,
                        (size_t)local_cols * sizeof(__nv_bfloat16));
        }
    }
    w.bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(sliced.size() * sizeof(__nv_bfloat16)));
    cudaMemcpy(w.bf16, sliced.data(), sliced.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    return w;
}

ErgoLinearWeight ErgoModel::upload_linear_qkv(const SafetensorsFile& st, const std::string& name,
                                              int q_start_row, int q_local_rows, int q_total_rows,
                                              int kv_start_row, int kv_local_rows, int kv_total_rows,
                                              int cols, bool need_gemm_scratch) {
    const int local_rows = q_local_rows + 2 * kv_local_rows;
    if (q_start_row == 0 && q_local_rows == q_total_rows &&
        kv_start_row == 0 && kv_local_rows == kv_total_rows) {
        return upload_linear(st, name, local_rows, cols, need_gemm_scratch);
    }
    ErgoLinearWeight w{};
    w.rows = local_rows;
    w.cols = cols;
    const int k_base = q_total_rows + kv_start_row;
    const int v_base = q_total_rows + kv_total_rows + kv_start_row;

    const std::string exl3_p = resolve_exl3_prefix(st, name);
    if (!exl3_p.empty()) {
        if ((q_start_row & 127) != 0 || (q_local_rows & 127) != 0 ||
            (kv_start_row & 127) != 0 || (kv_local_rows & 127) != 0 ||
            (q_total_rows & 127) != 0 || (kv_total_rows & 127) != 0) {
            throw std::runtime_error("EXL3 QKV sharding requires 128-aligned Q/K/V dims for " + exl3_p);
        }
        const int full_rows = q_total_rows + 2 * kv_total_rows;
        const uint16_t bpb = validate_exl3_triple(st, exl3_p, full_rows, cols);
        const size_t tk_cnt = (size_t)(cols / 16);
        const size_t tile_bytes = (size_t)bpb * sizeof(uint16_t);
        const size_t full_row_bytes = (size_t)(full_rows / 16) * tile_bytes;
        const size_t q_row_bytes = (size_t)(q_local_rows / 16) * tile_bytes;
        const size_t kv_row_bytes = (size_t)(kv_local_rows / 16) * tile_bytes;
        const size_t local_row_bytes = q_row_bytes + 2u * kv_row_bytes;
        const size_t q_off = (size_t)(q_start_row / 16) * tile_bytes;
        const size_t k_off = (size_t)(k_base / 16) * tile_bytes;
        const size_t v_off = (size_t)(v_base / 16) * tile_bytes;
        std::vector<uint8_t> local_t(tk_cnt * local_row_bytes);
        const auto rs_t = st.resolve(exl3_p + ".trellis");
        for (size_t tk = 0; tk < tk_cnt; ++tk) {
            uint8_t* dst = local_t.data() + tk * local_row_bytes;
            const size_t src_row = tk * full_row_bytes;
            SafetensorsFile::pread_resolved(rs_t, src_row + q_off, dst, q_row_bytes);
            SafetensorsFile::pread_resolved(rs_t, src_row + k_off, dst + q_row_bytes, kv_row_bytes);
            SafetensorsFile::pread_resolved(rs_t, src_row + v_off, dst + q_row_bytes + kv_row_bytes, kv_row_bytes);
        }
        w.exl3_trellis = static_cast<uint8_t*>(gpu_alloc(local_t.size()));
        cudaMemcpy(w.exl3_trellis, local_t.data(), local_t.size(), cudaMemcpyHostToDevice);

        std::vector<uint16_t> suh((size_t)cols), svh((size_t)local_rows);
        st.read_into(exl3_p + ".suh", suh.data(), suh.size() * sizeof(uint16_t));
        st.read_slice(exl3_p + ".svh", (size_t)q_start_row * sizeof(uint16_t),
                      svh.data(), (size_t)q_local_rows * sizeof(uint16_t));
        st.read_slice(exl3_p + ".svh", (size_t)k_base * sizeof(uint16_t),
                      svh.data() + q_local_rows, (size_t)kv_local_rows * sizeof(uint16_t));
        st.read_slice(exl3_p + ".svh", (size_t)v_base * sizeof(uint16_t),
                      svh.data() + q_local_rows + kv_local_rows, (size_t)kv_local_rows * sizeof(uint16_t));
        w.exl3_suh = static_cast<uint16_t*>(gpu_alloc(suh.size() * sizeof(uint16_t)));
        w.exl3_svh = static_cast<uint16_t*>(gpu_alloc(svh.size() * sizeof(uint16_t)));
        cudaMemcpy(w.exl3_suh, suh.data(), suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(w.exl3_svh, svh.data(), svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        w.exl3_bpb = bpb;
        has_exl3_weights = true;
        has_exl3_dense = true;
        if (need_gemm_scratch && (!ErgoExl3Spec::is_integer_bpb(bpb) || bpb == 16u || bpb == 112u)) {
            fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)w.rows * (size_t)w.cols);
        }
        return w;
    }

    const std::string fp8_name = name + "_fp8";
    std::string sc_name = name + "_scale";
    if (!st.has(sc_name) && st.has(name + "_fp8_scale")) sc_name = name + "_fp8_scale";
    if (st.has(fp8_name) && st.has(sc_name)) {
        std::vector<uint8_t> buf((size_t)local_rows * (size_t)cols);
        const size_t q_bytes = (size_t)q_local_rows * (size_t)cols;
        const size_t kv_bytes = (size_t)kv_local_rows * (size_t)cols;
        st.read_slice(fp8_name, (size_t)q_start_row * (size_t)cols, buf.data(), q_bytes);
        st.read_slice(fp8_name, (size_t)k_base * (size_t)cols, buf.data() + q_bytes, kv_bytes);
        st.read_slice(fp8_name, (size_t)v_base * (size_t)cols, buf.data() + q_bytes + kv_bytes, kv_bytes);
        w.fp8 = static_cast<uint8_t*>(gpu_alloc(buf.size()));
        cudaMemcpy(w.fp8, buf.data(), buf.size(), cudaMemcpyHostToDevice);

        std::vector<float> sc((size_t)local_rows);
        st.read_slice(sc_name, (size_t)q_start_row * sizeof(float), sc.data(), (size_t)q_local_rows * sizeof(float));
        st.read_slice(sc_name, (size_t)k_base * sizeof(float), sc.data() + q_local_rows, (size_t)kv_local_rows * sizeof(float));
        st.read_slice(sc_name, (size_t)v_base * sizeof(float), sc.data() + q_local_rows + kv_local_rows, (size_t)kv_local_rows * sizeof(float));
        w.scale = static_cast<float*>(gpu_alloc(sc.size() * sizeof(float)));
        cudaMemcpy(w.scale, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (need_gemm_scratch) {
            fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)local_rows * (size_t)cols);
        }
        return w;
    }

    const auto& meta = st.info(name);
    const size_t q_elems = (size_t)q_local_rows * (size_t)cols;
    const size_t kv_elems = (size_t)kv_local_rows * (size_t)cols;
    const size_t tot_elems = q_elems + 2u * kv_elems;
    if (meta.dtype == "F32") {
        std::vector<float> fbuf(tot_elems);
        st.read_slice(name, (size_t)q_start_row * (size_t)cols * sizeof(float), fbuf.data(), q_elems * sizeof(float));
        st.read_slice(name, (size_t)k_base * (size_t)cols * sizeof(float), fbuf.data() + q_elems, kv_elems * sizeof(float));
        st.read_slice(name, (size_t)v_base * (size_t)cols * sizeof(float), fbuf.data() + q_elems + kv_elems, kv_elems * sizeof(float));
        std::vector<__nv_bfloat16> bf(tot_elems);
        for (size_t i = 0; i < tot_elems; ++i) bf[i] = __float2bfloat16(fbuf[i]);
        w.bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(tot_elems * sizeof(__nv_bfloat16)));
        cudaMemcpy(w.bf16, bf.data(), tot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    } else {
        std::vector<__nv_bfloat16> bf(tot_elems);
        st.read_slice(name, (size_t)q_start_row * (size_t)cols * sizeof(__nv_bfloat16), bf.data(), q_elems * sizeof(__nv_bfloat16));
        st.read_slice(name, (size_t)k_base * (size_t)cols * sizeof(__nv_bfloat16), bf.data() + q_elems, kv_elems * sizeof(__nv_bfloat16));
        st.read_slice(name, (size_t)v_base * (size_t)cols * sizeof(__nv_bfloat16), bf.data() + q_elems + kv_elems, kv_elems * sizeof(__nv_bfloat16));
        w.bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(tot_elems * sizeof(__nv_bfloat16)));
        cudaMemcpy(w.bf16, bf.data(), tot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    }
    return w;
}

void ErgoModel::bcast_tp_cmd(const TpStepCmd& cmd,
                             const std::vector<int32_t>& toks,
                             const std::vector<int32_t>& slot_ids,
                             const std::vector<int32_t>& pos) {
    if (tp_size <= 1 || tp_rank != 0) return;
    tp_comm.ctrl.broadcast_cmd(cmd, toks, slot_ids, pos);
}

void ErgoModel::gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void ErgoModel::gemm_bf16_to_f32_nt(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, float* C) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmEx(
        cublas,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void ErgoModel::linear_proj(int M, const __nv_bfloat16* A, const ErgoLinearWeight& W, __nv_bfloat16* C) {
    if (W.is_exl3()) {
        if (ErgoExl3Spec::is_integer_bpb(W.exl3_bpb) || ErgoExl3Spec::is_half_bpb(W.exl3_bpb)) {
            const uint32_t bits_x2 = (uint32_t)(W.exl3_bpb >> 3);
            const bool cuda_exl3_ok = (bits_x2 >= 2u && bits_x2 <= 16u);
            if (cuda_exl3_ok) {
                if (M == 1) {
                    ergo_bf16_to_f32(A, d_exl3_x_f32, W.cols, stream);
                    cuda_exl3::launch_exl3_gemv(
                        d_exl3_x_f32, W.exl3_trellis, W.exl3_suh, W.exl3_svh,
                        d_exl3_xh, d_exl3_y_f32, 1u, (uint32_t)W.rows, (uint32_t)W.cols, bits_x2, stream);
                    ergo_f32_to_bf16(d_exl3_y_f32, C, W.rows, stream);
                    return;
                }
                if (M < 32) {
                    cuda_exl3::launch_hadamard128_pre_bf16_to_f16(
                        reinterpret_cast<const uint16_t*>(A), W.exl3_suh,
                        reinterpret_cast<uint16_t*>(d_exl3_xh), (uint32_t)M, (uint32_t)W.cols, stream);
                    cuda_exl3::launch_exl3_gemv_from_xh_f16(
                        reinterpret_cast<const uint16_t*>(d_exl3_xh), W.exl3_trellis, W.exl3_svh,
                        d_exl3_y_f32, (uint32_t)M, (uint32_t)W.rows, (uint32_t)W.cols, bits_x2, stream);
                    ergo_f32_to_bf16(d_exl3_y_f32, C, (int64_t)M * W.rows, stream);
                    return;
                }
                cuda_exl3::launch_hadamard128_pre_bf16_to_f16(
                    reinterpret_cast<const uint16_t*>(A), W.exl3_suh,
                    reinterpret_cast<uint16_t*>(d_exl3_xh), (uint32_t)M, (uint32_t)W.cols, stream);
                cuda_exl3::launch_exl3_prefill_dense_f16_to_bf16(
                    reinterpret_cast<const uint16_t*>(d_exl3_xh), W.exl3_trellis, W.exl3_svh,
                    reinterpret_cast<uint16_t*>(C), (uint32_t)M, (uint32_t)W.rows, (uint32_t)W.cols, bits_x2, stream);
                return;
            }
        }
        if (M >= 8 && (size_t)W.rows * (size_t)W.cols <= fp8_scratch_elems) {
            __nv_bfloat16* xh_bf16 = reinterpret_cast<__nv_bfloat16*>(d_exl3_xh);
            ergo_exl3_hadamard128_pre_bf16_to_bf16(A, W.exl3_suh, xh_bf16, M, W.cols, stream);
            ergo_exl3_dequant_inner_bf16(W.exl3_trellis, W.exl3_bpb, W.rows, W.cols, d_fp8_dequant_scratch, stream);
            gemm_bf16(M, W.rows, W.cols, xh_bf16, d_fp8_dequant_scratch, C);
            ergo_exl3_hadamard128_post_svh_bf16(C, W.exl3_svh, M, W.rows, false, stream);
            return;
        }
        ergo_exl3_gemv_bf16_in(
            A, W.exl3_trellis, W.exl3_suh, W.exl3_svh,
            d_exl3_xh, nullptr, C, M, W.rows, W.cols, W.exl3_bpb, false, stream);
        return;
    }
    if (W.is_fp8()) {
        if (M == 1) {
            ergo_fp8_rowwise_gemv(A, W.fp8, W.scale, C, W.rows, W.cols, stream);
            return;
        }
        if (M <= 8) {
            ergo_fp8_rowwise_gemm_small(A, W.fp8, W.scale, C, M, W.rows, W.cols, stream);
            return;
        }
        ergo_fp8_rowwise_dequant_bf16(W.fp8, W.scale, d_fp8_dequant_scratch, W.rows, W.cols, stream);
        gemm_bf16(M, W.rows, W.cols, A, d_fp8_dequant_scratch, C);
        return;
    }
    gemm_bf16(M, W.rows, W.cols, A, W.bf16, C);
}

void ErgoModel::run_exl3_expert_single(
    const __nv_bfloat16* x_bf16, const uint8_t* blob, const ErgoExpertLayout& layout,
    float* xh_buf, float* inter_out, float* out_f32, cudaStream_t st_exec)
{
    const uint8_t* up_trellis = blob + layout.off_up_a;
    const uint16_t* up_suh = reinterpret_cast<const uint16_t*>(blob + layout.off_up_sc);
    const uint16_t* up_svh = reinterpret_cast<const uint16_t*>(blob + layout.off_up_b);
    const uint8_t* dn_trellis = blob + layout.off_down_a;
    const uint16_t* dn_suh = reinterpret_cast<const uint16_t*>(blob + layout.off_down_sc);
    const uint16_t* dn_svh = reinterpret_cast<const uint16_t*>(blob + layout.off_down_b);

    if (ergo_exl3_expert_fused_mma(
            x_bf16, nullptr,
            up_trellis, up_suh, up_svh, layout.up_bpb,
            dn_trellis, dn_suh, dn_svh, layout.down_bpb,
            xh_buf, out_f32, 1, layout.moe_inter, layout.hidden_size, st_exec)) {
        return;
    }
    ergo_exl3_gemv_bf16_in(
        x_bf16, up_trellis, up_suh, up_svh,
        xh_buf, inter_out, nullptr, 1, layout.moe_inter, layout.hidden_size,
        layout.up_bpb, true, st_exec);
    ergo_exl3_gemv_f32_in(
        inter_out, dn_trellis, dn_suh, dn_svh,
        xh_buf, out_f32, 1, layout.hidden_size, layout.moe_inter,
        layout.down_bpb, false, st_exec);
}

void ErgoModel::run_exl3_expert_batch_small(
    const __nv_bfloat16* x_table, ErgoBatchRows rows, int x_stride,
    const uint8_t* blob, const ErgoExpertLayout& layout,
    float* xh_buf, float* inter_out, float* out_f32, cudaStream_t st_exec)
{
    for (int m = 0; m < rows.m; ++m) {
        run_exl3_expert_single(
            x_table + (int64_t)rows.idx[m] * x_stride, blob, layout, xh_buf,
            inter_out + (int64_t)m * layout.moe_inter,
            out_f32 + (int64_t)m * layout.hidden_size, st_exec);
    }
}

void ErgoModel::load(const std::string& model_dir, int max_seq, int chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = ErgoConfig::load(model_dir + "/config.json");
    if (cfg.warpgrid_smart_quant && cfg.smart_quant_version < 2 &&
        (cfg.hot_expert_quant != ErgoExpertQuant::MXFP4 || cfg.cold_expert_quant != ErgoExpertQuant::MXFP4)) {
        throw std::runtime_error(
            "Ergo smart-quant checkpoint format_version=" + std::to_string(cfg.smart_quant_version) +
            " is incompatible with exact-zero Q3/Q2 kernels (requires format_version >= 2)");
    }
    max_seq_len = std::min(max_seq, cfg.max_position_embeddings);
    max_chunk = std::max(max_verify_t, chunk);
    max_batch_tokens = max_chunk;
    max_slots = std::max(1, n_slots);
    num_kv_blocks = max_slots * ((max_seq_len + 63) / 64 + 2);
    num_snapshots = 0;

    if (const char* ev = std::getenv("WARPGRID_ERGO_COLD_TOP_P"); ev && ev[0] != '\0') {
        float v = std::strtof(ev, nullptr);
        if (v > 0.0f && v <= 1.0f) router_cold_top_p = v;
    }
    if (const char* ev = std::getenv("WARPGRID_ERGO_COLD_DROP_WT"); ev && ev[0] != '\0') {
        float v = std::strtof(ev, nullptr);
        if (v >= 0.0f && v < 1.0f) router_cold_drop_wt = v;
    }

    tp_plan = ErgoTpPlan::make(cfg, tp_size, tp_rank);
    if (tp_size > 1) {
        tp_comm.init(tp_size, tp_rank, tp_master);
        ergo_tp_validate_config_agreement(
            tp_comm.ctrl, tp_size, tp_rank,
            ErgoTpLaunchConfig::make(cfg, tp_size, max_seq_len, max_chunk, max_slots));
        struct ErgoRouterPruneBcast {
            float top_p;
            int32_t min_k;
            float cold_top_p;
            float cold_drop_wt;
        } rpb{router_top_p, (int32_t)router_min_k, router_cold_top_p, router_cold_drop_wt};
        if (tp_rank == 0) {
            tp_comm.ctrl.broadcast_bytes(&rpb, sizeof(rpb));
        } else {
            tp_comm.ctrl.recv_bytes(&rpb, sizeof(rpb));
            router_top_p = rpb.top_p;
            router_min_k = (int)rpb.min_k;
            router_cold_top_p = rpb.cold_top_p;
            router_cold_drop_wt = rpb.cold_drop_wt;
        }
        std::fprintf(stderr,
            "[warpgrid-ergo-tp] Rank %d/%d | Q=%d/%d KV=%d/%d | DenseI=%d SharedI=%d | Experts=[%d,%d) (%d/%d) | Vocab=[%d,%d)\n",
            tp_rank, tp_size,
            tp_plan.q_heads_local, cfg.num_attention_heads,
            tp_plan.kv_heads_local, cfg.num_key_value_heads,
            tp_plan.dense_inter_local, tp_plan.shared_inter_local,
            tp_plan.expert_start, tp_plan.expert_end, tp_plan.experts_local, cfg.num_experts,
            tp_plan.vocab_start, tp_plan.vocab_start + tp_plan.vocab_local);
        std::fflush(stderr);
    }

    if (tp_rank == 0 && (router_top_p < 1.0f || router_cold_top_p < 1.0f || router_cold_drop_wt > 0.0f)) {
        const int eff_min_k = (router_min_k > 0) ? std::min(router_min_k, cfg.num_experts_per_tok) : 1;
        std::fprintf(stderr,
            "[warpgrid-ergo] Router pruning: top_p=%.3f min_k=%d/%d cold_top_p=%.3f cold_drop_wt=%.3f\n",
            router_top_p, eff_min_k, cfg.num_experts_per_tok, router_cold_top_p, router_cold_drop_wt);
        std::fflush(stderr);
    }

    cudaStreamCreate(&stream);
    cublasCreate(&cublas);
    cublasSetStream(cublas, stream);

    st_backing.open_dir(model_dir);
    auto& st = st_backing;

    const int D = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int QKV_loc = tp_plan.qkv_dim_local;
    const int Q_total = cfg.num_attention_heads * cfg.head_dim;
    const int KV_total = cfg.num_key_value_heads * cfg.head_dim;

    d_tok_embeddings = upload_bf16(st, "tok_embeddings.weight");
    d_final_norm = upload_f32(st, "norm.weight");
    lm_head = upload_linear_rows(st, "output.weight", tp_plan.vocab_start, tp_plan.vocab_local, D, false, V);

    layers.resize(cfg.num_hidden_layers);
    int moe_idx = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[l];
        lw.is_dense = cfg.is_dense_layer(l);
        lw.is_global_attn = cfg.is_global_attention(l);
        const std::string p = "layers." + std::to_string(l) + ".";

        lw.attn_norm = upload_f32(st, p + "attention_norm.weight");
        lw.post_attn_norm = upload_f32(st, p + "post_attention_norm.weight");
        lw.post_attn_res_scale = upload_f32(st, p + "post_attention_residual.scale");
        lw.ffn_norm = upload_f32(st, p + "ffn_norm.weight");
        lw.post_ffn_norm = upload_f32(st, p + "post_ffn_norm.weight");
        lw.post_ffn_res_scale = upload_f32(st, p + "post_ffn_residual.scale");

        lw.q_norm = upload_f32(st, p + "attention.q_norm.weight");
        lw.k_norm = upload_f32(st, p + "attention.k_norm.weight");
        const std::string wqkv_name = p + "attention.wqkv.weight";
        const bool has_fused_wqkv =
            !resolve_exl3_prefix(st, wqkv_name).empty() ||
            st.has(wqkv_name + "_fp8") ||
            st.has(wqkv_name);
        if (has_fused_wqkv) {
            lw.wqkv = upload_linear_qkv(
                st, wqkv_name,
                tp_plan.q_head_start * cfg.head_dim, tp_plan.q_dim_local, Q_total,
                tp_plan.kv_head_start * cfg.head_dim, tp_plan.kv_dim_local, KV_total, D);
            lw.wo = upload_linear_cols(
                st, p + "attention.wo.weight",
                D, Q_total, tp_plan.q_head_start * cfg.head_dim, tp_plan.q_dim_local);
        } else {
            const std::string ap = st.has("model." + p + "self_attn.q_proj.trellis")
                ? ("model." + p + "self_attn.")
                : (p + "attention.");
            lw.wq = upload_linear_rows(
                st, ap + "q_proj.weight",
                tp_plan.q_head_start * cfg.head_dim, tp_plan.q_dim_local, D, true, Q_total);
            lw.wk = upload_linear_rows(
                st, ap + "k_proj.weight",
                tp_plan.kv_head_start * cfg.head_dim, tp_plan.kv_dim_local, D, true, KV_total);
            lw.wv = upload_linear_rows(
                st, ap + "v_proj.weight",
                tp_plan.kv_head_start * cfg.head_dim, tp_plan.kv_dim_local, D, true, KV_total);
            const std::string wo_name = (!resolve_exl3_prefix(st, ap + "o_proj.weight").empty() ||
                                         st.has(ap + "o_proj.weight") || st.has(ap + "o_proj.weight_fp8"))
                ? (ap + "o_proj.weight")
                : (p + "attention.wo.weight");
            lw.wo = upload_linear_cols(
                st, wo_name,
                D, Q_total, tp_plan.q_head_start * cfg.head_dim, tp_plan.q_dim_local);
        }

        if (lw.is_dense) {
            lw.dense_up = upload_linear_rows(
                st, p + "feed_forward.up.weight",
                tp_plan.dense_inter_start, tp_plan.dense_inter_local, D, true, cfg.first_dense_intermediate_size);
            lw.dense_down = upload_linear_cols(
                st, p + "feed_forward.down.weight",
                D, cfg.first_dense_intermediate_size,
                tp_plan.dense_inter_start, tp_plan.dense_inter_local);
        } else {
            lw.moe_layer_idx = moe_idx++;
            lw.gate_kernel = upload_bf16(st, p + "feed_forward.gate_kernel");
            lw.router_bias = upload_f32(st, p + "feed_forward.router_bias");
            lw.shared_up = upload_linear_rows(
                st, p + "feed_forward.shared_up_proj",
                tp_plan.shared_inter_start, tp_plan.shared_inter_local, D, true, cfg.shared_intermediate_size);
            lw.shared_down = upload_linear_cols(
                st, p + "feed_forward.shared_down_proj",
                D, cfg.shared_intermediate_size,
                tp_plan.shared_inter_start, tp_plan.shared_inter_local);
            lw.shared_out_norm = upload_f32(st, p + "feed_forward.shared_expert_output_norm.scale");
            lw.expert_out_norm = upload_f32_rows(
                st, p + "feed_forward.expert_output_norm.scale",
                tp_plan.expert_start, tp_plan.experts_local, D);
        }
    }

    fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)cfg.moe_intermediate_size * (size_t)D);
    d_fp8_dequant_scratch = static_cast<__nv_bfloat16*>(gpu_alloc(fp8_scratch_elems * sizeof(__nv_bfloat16)));

    if (const char* ev = std::getenv("WARPGRID_ERGO_KV_FP8"); ev && ev[0] == '0') {
        kv_fp8_global = false;
    }
    slots.resize(max_slots);
    slot_block_tables.assign(max_slots, {});
    slot_pos.assign(max_slots, 0);
    slot_synced_blocks.assign(max_slots, 0);
    global_layer_ids.clear();
    local_layer_ids.clear();
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_global_attention(l)) global_layer_ids.push_back(l);
        else local_layer_ids.push_back(l);
    }
    const int kv_dim = tp_plan.kv_dim_local;
    for (int s = 0; s < max_slots; ++s) {
        slots[s].k_cache.resize(cfg.num_hidden_layers, nullptr);
        slots[s].v_cache.resize(cfg.num_hidden_layers, nullptr);
        slots[s].k_cache_fp8.resize(cfg.num_hidden_layers, nullptr);
        slots[s].v_cache_fp8.resize(cfg.num_hidden_layers, nullptr);
        slots[s].kv_capacity.resize(cfg.num_hidden_layers, 0);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            int cap = cfg.is_global_attention(l)
                ? max_seq_len
                : std::min(max_seq_len, cfg.local_attention_window + max_chunk);
            slots[s].kv_capacity[l] = cap;
            if (ErgoKvPolicy::use_fp8_for_layer(cfg, l, kv_fp8_global)) {
                size_t kv_bytes = (size_t)cap * (size_t)kv_dim * sizeof(uint8_t);
                slots[s].k_cache_fp8[l] = static_cast<uint8_t*>(gpu_alloc(kv_bytes));
                slots[s].v_cache_fp8[l] = static_cast<uint8_t*>(gpu_alloc(kv_bytes));
                cudaMemsetAsync(slots[s].k_cache_fp8[l], 0, kv_bytes, stream);
                cudaMemsetAsync(slots[s].v_cache_fp8[l], 0, kv_bytes, stream);
            } else {
                size_t kv_bytes = (size_t)cap * (size_t)kv_dim * sizeof(__nv_bfloat16);
                slots[s].k_cache[l] = static_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
                slots[s].v_cache[l] = static_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
                cudaMemsetAsync(slots[s].k_cache[l], 0, kv_bytes, stream);
                cudaMemsetAsync(slots[s].v_cache[l], 0, kv_bytes, stream);
            }
        }
    }

    d_tok_ids = static_cast<int32_t*>(gpu_alloc((size_t)max_chunk * sizeof(int32_t)));
    d_hidden = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * D * sizeof(__nv_bfloat16)));
    d_norm = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * D * sizeof(__nv_bfloat16)));
    d_norm_h64 = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * D * sizeof(__nv_bfloat16)));
    d_qkv = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * QKV_loc * sizeof(__nv_bfloat16)));
    d_attn_out = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * std::max(D, tp_plan.q_dim_local) * sizeof(__nv_bfloat16)));
    d_attn_split = static_cast<float*>(gpu_alloc((size_t)tp_plan.q_heads_local * 8 * (2 + cfg.head_dim) * sizeof(float)));
    d_proj_out = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * std::max(D, tp_plan.kv_dim_local) * sizeof(__nv_bfloat16)));
    d_ffn_inter = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * tp_plan.dense_inter_local * sizeof(__nv_bfloat16)));
    d_shared_inter = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * tp_plan.shared_inter_local * sizeof(__nv_bfloat16)));

    d_router_logits = static_cast<float*>(gpu_alloc((size_t)max_chunk * cfg.num_experts * sizeof(float)));
    d_topk_ids = static_cast<int32_t*>(gpu_alloc((size_t)max_chunk * cfg.num_experts_per_tok * sizeof(int32_t)));
    d_topk_wts = static_cast<float*>(gpu_alloc((size_t)max_chunk * cfg.num_experts_per_tok * sizeof(float)));
    h_topk_ids.resize((size_t)max_chunk * cfg.num_experts_per_tok);
    h_topk_wts.resize((size_t)max_chunk * cfg.num_experts_per_tok);
    cudaHostRegister(h_topk_ids.data(), h_topk_ids.size() * sizeof(int32_t), cudaHostRegisterDefault);
    cudaHostRegister(h_topk_wts.data(), h_topk_wts.size() * sizeof(float), cudaHostRegisterDefault);

    d_expert_inter = static_cast<float*>(gpu_alloc((size_t)max_verify_t * cfg.moe_intermediate_size * sizeof(float)));
    d_expert_out = static_cast<float*>(gpu_alloc((size_t)max_verify_t * D * sizeof(float)));
    d_cpu_out = static_cast<float*>(gpu_alloc((size_t)D * max_batch_cpu_out * sizeof(float)));
    d_moe_accum = static_cast<float*>(gpu_alloc((size_t)max_chunk * D * sizeof(float)));
    d_prefill_exp_x = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * D * sizeof(__nv_bfloat16)));
    d_prefill_exp_inter = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * cfg.moe_intermediate_size * sizeof(__nv_bfloat16)));
    d_prefill_exp_out = static_cast<float*>(gpu_alloc((size_t)max_chunk * D * sizeof(float)));
    d_prefill_row_ids = static_cast<int32_t*>(gpu_alloc((size_t)max_chunk * cfg.num_experts_per_tok * sizeof(int32_t)));
    d_prefill_row_wts = static_cast<float*>(gpu_alloc((size_t)max_chunk * cfg.num_experts_per_tok * sizeof(float)));
    auto checked_host_alloc = [](auto** ptr, size_t bytes, const char* what) {
        cudaError_t err = cudaHostAlloc(ptr, bytes, cudaHostAllocDefault);
        if (err != cudaSuccess || *ptr == nullptr) {
            throw std::runtime_error(std::string("ErgoModel pinned host alloc failed for ") + what +
                                     " (" + std::to_string(bytes) + " bytes): " + cudaGetErrorString(err));
        }
    };
    checked_host_alloc(&h_prefill_row_ids_pinned, (size_t)max_chunk * cfg.num_experts_per_tok * sizeof(int32_t), "prefill_row_ids");
    checked_host_alloc(&h_prefill_row_wts_pinned, (size_t)max_chunk * cfg.num_experts_per_tok * sizeof(float), "prefill_row_wts");
    d_logits = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)V * sizeof(__nv_bfloat16)));
    d_argmax_out = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_verify_logits = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_verify_t * V * sizeof(__nv_bfloat16)));
    d_verify_argmax = static_cast<int32_t*>(gpu_alloc((size_t)max_verify_t * sizeof(int32_t)));
    if (tp_size > 1) {
        d_logits_local = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)tp_plan.vocab_local * sizeof(__nv_bfloat16)));
        d_verify_logits_local = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_verify_t * tp_plan.vocab_local * sizeof(__nv_bfloat16)));
    }

    checked_host_alloc(&h_norm_bf16_pinned, (size_t)max_verify_t * D * sizeof(__nv_bfloat16), "norm_bf16");
    h_norm_f32.resize((size_t)max_verify_t * D);
    h_cpu_inter.resize((size_t)max_verify_t * cfg.moe_intermediate_size);
    checked_host_alloc(&h_cpu_out_pinned, (size_t)D * max_batch_cpu_out * sizeof(float), "cpu_out");

    if (!dflash2_dir.empty()) {
        if (tp_size > 1 && tp_rank != 0) {
            std::fprintf(stderr, "[warpgrid-ergo-tp] Rank %d: skipping DSpark load (Rank 0 owns speculative drafting)\n", tp_rank);
            std::fflush(stderr);
        } else {
            std::function<void(const std::vector<int32_t>&, const int32_t*, __nv_bfloat16*)> gather_unembed_fn;
            if (lm_head.is_exl3()) {
                gather_unembed_fn = [this, &st, V, D](const std::vector<int32_t>& hot_map,
                                                      const int32_t* d_hot_map,
                                                      __nv_bfloat16* d_out) {
                    const std::string exl3_p = resolve_exl3_prefix(st, "output.weight");
                    if (exl3_p.empty()) {
                        throw std::runtime_error("EXL3 output.weight prefix missing while building DSpark unembed");
                    }
                    const uint16_t bpb = validate_exl3_triple(st, exl3_p, V, D);
                    const int draft_vocab = static_cast<int>(hot_map.size());
                    const size_t tk_cnt = static_cast<size_t>(D / 16);
                    const size_t full_tn = static_cast<size_t>(V / 16);
                    const size_t tile_bytes = static_cast<size_t>(bpb) * sizeof(uint16_t);
                    const size_t full_row_bytes = full_tn * tile_bytes;

                    std::vector<uint16_t> h_suh((size_t)D), h_svh((size_t)V);
                    st.read_into(exl3_p + ".suh", h_suh.data(), h_suh.size() * sizeof(uint16_t));
                    st.read_into(exl3_p + ".svh", h_svh.data(), h_svh.size() * sizeof(uint16_t));
                    uint16_t* d_suh = nullptr;
                    uint16_t* d_svh = nullptr;
                    if (cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t)) != cudaSuccess ||
                        cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t)) != cudaSuccess) {
                        if (d_suh) cudaFree(d_suh);
                        if (d_svh) cudaFree(d_svh);
                        throw std::runtime_error("cudaMalloc failed for EXL3 DSpark suh/svh");
                    }
                    cudaMemcpyAsync(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);
                    cudaMemcpyAsync(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);

                    constexpr int kChunkRows = 4096;
                    const size_t max_chunk_tn = static_cast<size_t>(kChunkRows / 16);
                    const size_t max_chunk_trellis_bytes = tk_cnt * max_chunk_tn * tile_bytes;
                    uint8_t* d_trellis_chunk = nullptr;
                    __nv_bfloat16* d_w_chunk = nullptr;
                    __nv_bfloat16* d_w_chunk_t = nullptr;
                    auto cleanup = [&]() {
                        if (d_trellis_chunk) cudaFree(d_trellis_chunk);
                        if (d_w_chunk) cudaFree(d_w_chunk);
                        if (d_w_chunk_t) cudaFree(d_w_chunk_t);
                        if (d_suh) cudaFree(d_suh);
                        if (d_svh) cudaFree(d_svh);
                    };
                    if (cudaMalloc(&d_trellis_chunk, max_chunk_trellis_bytes) != cudaSuccess ||
                        cudaMalloc(&d_w_chunk, (size_t)kChunkRows * (size_t)D * sizeof(__nv_bfloat16)) != cudaSuccess ||
                        cudaMalloc(&d_w_chunk_t, (size_t)kChunkRows * (size_t)D * sizeof(__nv_bfloat16)) != cudaSuccess) {
                        cleanup();
                        throw std::runtime_error("cudaMalloc failed for EXL3 DSpark unembed dequant scratch");
                    }
                    try {
                        std::vector<uint8_t> h_trellis_chunk(max_chunk_trellis_bytes);
                        const auto rs_t = st.resolve(exl3_p + ".trellis");
                        for (int r0 = 0; r0 < V; r0 += kChunkRows) {
                            const int cur_c = std::min(kChunkRows, V - r0);
                            const size_t local_tn = static_cast<size_t>(cur_c / 16);
                            const size_t local_row_bytes = local_tn * tile_bytes;
                            const size_t col_off_bytes = static_cast<size_t>(r0 / 16) * tile_bytes;
                            const size_t cur_bytes = tk_cnt * local_row_bytes;
                            for (size_t tk = 0; tk < tk_cnt; ++tk) {
                                SafetensorsFile::pread_resolved(
                                    rs_t, tk * full_row_bytes + col_off_bytes,
                                    h_trellis_chunk.data() + tk * local_row_bytes, local_row_bytes);
                            }
                            cudaMemcpyAsync(d_trellis_chunk, h_trellis_chunk.data(), cur_bytes, cudaMemcpyHostToDevice, stream);
                            ergo_exl3_dequant_inner_bf16(d_trellis_chunk, bpb, cur_c, D, d_w_chunk, stream);
                            ergo_exl3_hadamard128_post_svh_bf16(d_w_chunk, d_suh, cur_c, D, false, stream);
                            ergo_transpose_bf16(d_w_chunk, d_w_chunk_t, cur_c, D, stream);
                            ergo_exl3_hadamard128_post_svh_bf16(d_w_chunk_t, d_svh + r0, D, cur_c, false, stream);
                            ergo_transpose_bf16(d_w_chunk_t, d_w_chunk, D, cur_c, stream);
                            ergo_gather_chunk_rows_bf16(d_w_chunk, d_hot_map, draft_vocab, r0, cur_c, d_out, D, stream);
                            cudaStreamSynchronize(stream);
                        }
                    } catch (...) {
                        cleanup();
                        throw;
                    }
                    cleanup();
                };
            } else if (tp_size > 1) {
                gather_unembed_fn = [this, &st, V, D](const std::vector<int32_t>& hot_map,
                                                      const int32_t* /*d_hot_map*/,
                                                      __nv_bfloat16* d_out) {
                    const std::string fp8_name = "output.weight_fp8";
                    std::string sc_name = "output.weight_scale";
                    if (!st.has(sc_name) && st.has("output.weight_fp8_scale")) sc_name = "output.weight_fp8_scale";
                    std::vector<__nv_bfloat16> h_unembed(hot_map.size() * (size_t)D);
                    if (st.has(fp8_name) && st.has(sc_name)) {
                        std::vector<float> scales((size_t)V);
                        st.read_into(sc_name, scales.data(), scales.size() * sizeof(float));
                        const auto rs = st.resolve(fp8_name);
                        std::vector<uint8_t> row_fp8((size_t)D);
                        for (size_t i = 0; i < hot_map.size(); ++i) {
                            const int32_t r = hot_map[i];
                            SafetensorsFile::pread_resolved(rs, (size_t)r * (size_t)D, row_fp8.data(), (size_t)D);
                            const float sc = scales[(size_t)r];
                            __nv_bfloat16* dst_row = h_unembed.data() + i * (size_t)D;
                            for (int d = 0; d < D; ++d) {
                                __nv_fp8_e4m3 q;
                                q.__x = row_fp8[(size_t)d];
                                dst_row[d] = __float2bfloat16(static_cast<float>(q) * sc);
                            }
                        }
                    } else {
                        const auto& meta = st.info("output.weight");
                        const auto rs = st.resolve("output.weight");
                        if (meta.dtype == "F32") {
                            std::vector<float> row_f32((size_t)D);
                            const size_t row_bytes = (size_t)D * sizeof(float);
                            for (size_t i = 0; i < hot_map.size(); ++i) {
                                SafetensorsFile::pread_resolved(rs, (size_t)hot_map[i] * row_bytes, row_f32.data(), row_bytes);
                                __nv_bfloat16* dst_row = h_unembed.data() + i * (size_t)D;
                                for (int d = 0; d < D; ++d) dst_row[d] = __float2bfloat16(row_f32[(size_t)d]);
                            }
                        } else if (meta.dtype == "BF16") {
                            const size_t row_bytes = (size_t)D * sizeof(__nv_bfloat16);
                            for (size_t i = 0; i < hot_map.size(); ++i) {
                                SafetensorsFile::pread_resolved(
                                    rs, (size_t)hot_map[i] * row_bytes, h_unembed.data() + i * (size_t)D, row_bytes);
                            }
                        } else {
                            throw std::runtime_error("Unsupported output.weight dtype for TP DSpark unembed: " + meta.dtype);
                        }
                    }
                    cudaMemcpyAsync(d_out, h_unembed.data(), h_unembed.size() * sizeof(__nv_bfloat16),
                                    cudaMemcpyHostToDevice, stream);
                    cudaStreamSynchronize(stream);
                };
            }

            dspark.load(
                dflash2_dir, d_tok_embeddings,
                lm_head.fp8, lm_head.scale, lm_head.bf16,
                V, cublas, stream, max_seq_len, std::min(max_chunk, 1024), 1,
                model_dir + "/tokenizer.json", true, gather_unembed_fn);
            int max_dk = std::max(1, std::min(max_verify_t - 1, dspark.block_size - 1));
            draft_k = max_dk;
            if (const char* ev = std::getenv("WARPGRID_ERGO_DRAFT_K"); ev && ev[0] != '\0') {
                draft_k = std::max(1, std::min(max_dk, std::atoi(ev)));
            }
            aux_tap_stride = max_chunk;
            d_aux_taps = static_cast<__nv_bfloat16*>(gpu_alloc(
                (size_t)dspark.target_layer_ids.size() * (size_t)aux_tap_stride * (size_t)D * sizeof(__nv_bfloat16)));
        }
    }

    int first_moe_layer = -1;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!layers[l].is_dense) {
            first_moe_layer = l;
            break;
        }
    }
    auto has_any_exl3_expert_tensor = [&](int layer_idx, int expert_idx) -> bool {
        const std::string p1 = "model.layers." + std::to_string(layer_idx) +
                               ".mlp.experts." + std::to_string(expert_idx) + ".";
        const std::string p2 = "layers." + std::to_string(layer_idx) +
                               ".feed_forward.experts." + std::to_string(expert_idx) + ".";
        const char* suffixes[] = {
            "up_proj.trellis", "up_proj.suh", "up_proj.svh",
            "down_proj.trellis", "down_proj.suh", "down_proj.svh",
        };
        for (const char* suf : suffixes) {
            if (st.has(p1 + suf) || st.has(p2 + suf)) return true;
        }
        return false;
    };
    auto has_any_non_exl3_expert_tensor = [&](int layer_idx) -> bool {
        const std::string lstr = std::to_string(layer_idx);
        if (st.has("layers." + lstr + ".feed_forward.experts_packed") ||
            st.has("model.layers." + lstr + ".mlp.experts_packed")) {
            return true;
        }
        const std::string estr = std::to_string(tp_plan.expert_start);
        return st.has("layers." + lstr + ".feed_forward.experts." + estr + ".w1.blocks") ||
               st.has("model.layers." + lstr + ".mlp.experts." + estr + ".up_proj.blocks") ||
               st.has("layers." + lstr + ".feed_forward.experts." + estr + ".w1.weight") ||
               st.has("model.layers." + lstr + ".mlp.experts." + estr + ".up_proj.weight");
    };
    if (first_moe_layer >= 0 &&
        (has_any_exl3_expert_tensor(first_moe_layer, tp_plan.expert_start) ||
         (cfg.is_exl3() && !has_any_non_exl3_expert_tensor(first_moe_layer)))) {
        has_exl3_experts = true;
        has_exl3_weights = true;
    }

    if (has_exl3_weights) {
        if (cfg.exl3_codebook != "mul1") {
            throw std::runtime_error("Unsupported EXL3 codebook '" + cfg.exl3_codebook +
                                     "' (only 'mul1' is supported)");
        }
        if (has_exl3_dense) {
            const size_t max_k = (size_t)std::max({
                D,
                tp_plan.q_dim_local,
                tp_plan.dense_inter_local,
                tp_plan.shared_inter_local,
                cfg.moe_intermediate_size});
            d_exl3_xh = static_cast<float*>(gpu_alloc((size_t)max_chunk * max_k * sizeof(float)));
            d_exl3_x_f32 = static_cast<float*>(gpu_alloc(max_k * sizeof(float)));
            const size_t max_y_elems = std::max<size_t>(
                (size_t)max_verify_t * (size_t)tp_plan.vocab_local,
                (size_t)32u * (size_t)std::max({tp_plan.qkv_dim_local, tp_plan.dense_inter_local, tp_plan.shared_inter_local, D}));
            d_exl3_y_f32 = static_cast<float*>(gpu_alloc(max_y_elems * sizeof(float)));
        } else {
            d_exl3_xh = static_cast<float*>(gpu_alloc((size_t)max_verify_t * (size_t)std::max(D, cfg.moe_intermediate_size) * sizeof(float)));
        }
    }

    int cpu_drain_en = (tp_size > 1 || has_exl3_experts) ? 0 : 1;
    if (const char* ev = std::getenv("WARPGRID_ERGO_CPU_DRAIN"); ev && ev[0] == '0') {
        cpu_drain_en = 0;
    }
    cpu_drain_max_experts = cpu_drain_en ? 4 : 0;
    if (const char* ev = std::getenv("WARPGRID_ERGO_CPU_EXPERTS"); ev && ev[0] != '\0') {
        cpu_drain_max_experts = std::max(0, std::min(cfg.num_experts_per_tok, std::atoi(ev)));
    }
    if (has_exl3_experts) {
        cpu_drain_max_experts = 0;
    }
    if (cpu_drain_max_experts > 0) {
        int hw = (int)std::thread::hardware_concurrency();
        int nt = std::max(1, std::min(32, hw > 4 ? hw - 4 : hw));
        if (const char* ev = std::getenv("WARPGRID_ERGO_CPU_THREADS"); ev && ev[0] != '\0') {
            nt = std::max(1, std::atoi(ev));
        }
        cpu_pool.init(nt);
    }

    cudaDeviceProp dev_prop0{};
    const bool is_unified_mem = (cudaGetDeviceProperties(&dev_prop0, 0) == cudaSuccess && dev_prop0.integrated != 0);
    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    size_t effective_free = vram_free;
    if (is_unified_mem && vram_expert_budget_bytes == 0) {
        const size_t mem_avail = read_linux_mem_available_bytes();
        if (mem_avail > effective_free) {
            effective_free = mem_avail;
        }
    }
    const size_t auto_reserve = is_unified_mem ? ((size_t)6144u << 20) : ((size_t)2560u << 20);
    size_t auto_budget = (effective_free > auto_reserve) ? (effective_free - auto_reserve) : (effective_free / 2u);
    size_t pool_budget = (vram_expert_budget_bytes > 0) ? vram_expert_budget_bytes : auto_budget;

    size_t phys_ram_bytes = 0;
    long pages = ::sysconf(_SC_PHYS_PAGES);
    long psize = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) phys_ram_bytes = (size_t)pages * (size_t)psize;
    // On unified-memory GPUs (e.g. DGX Spark GB10), VRAM and host RAM share one physical pool,
    // so experts that do not fit in tier_pool VRAM spill directly to NVMe instead of double-allocating RAM.
    size_t pinned_ram_budget = is_unified_mem
        ? 0u
        : ((phys_ram_bytes > ((size_t)40u << 30))
            ? (phys_ram_bytes - ((size_t)40u << 30))
            : (phys_ram_bytes * 3u / 4u));
    if (const char* ev = std::getenv("WARPGRID_ERGO_PINNED_GB"); ev && ev[0] != '\0') {
        double gb = std::atof(ev);
        if (gb >= 0.0) pinned_ram_budget = (size_t)(gb * 1024.0 * 1024.0 * 1024.0);
    }
    size_t pinned_ram_used = 0;
    int ram_experts_count = 0;

    const auto mxfp4_layout = ErgoExpertLayout::make(ErgoExpertQuant::MXFP4, D, cfg.moe_intermediate_size);
    size_t max_blob_bytes = cfg.warpgrid_smart_quant
        ? std::max(ErgoExpertLayout::make(cfg.hot_expert_quant, D, cfg.moe_intermediate_size).total_bytes,
                   ErgoExpertLayout::make(cfg.cold_expert_quant, D, cfg.moe_intermediate_size).total_bytes)
        : mxfp4_layout.total_bytes;

    size_t exact_local_expert_bytes = 0;
    std::vector<size_t> layer_local_expert_bytes((size_t)cfg.num_moe_layers(), 0u);
    std::vector<uint16_t> exl3_up_bpb_map;
    std::vector<uint16_t> exl3_dn_bpb_map;
    if (has_exl3_experts) {
        max_blob_bytes = 0;
        const size_t total_exp_slots = (size_t)cfg.num_moe_layers() * (size_t)cfg.num_experts;
        exl3_up_bpb_map.assign(total_exp_slots, 0u);
        exl3_dn_bpb_map.assign(total_exp_slots, 0u);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (layers[l].is_dense) continue;
            const int ml = layers[l].moe_layer_idx;
            size_t l_bytes = 0;
            for (int e = tp_plan.expert_start; e < tp_plan.expert_end; ++e) {
                const std::string ep = resolve_exl3_expert_prefix(st, l, e);
                if (ep.empty()) {
                    throw std::runtime_error("Missing EXL3 expert tensors for layer " + std::to_string(l) +
                                             " expert " + std::to_string(e));
                }
                const uint16_t up_bpb = validate_exl3_triple(
                    st, ep + "up_proj", cfg.moe_intermediate_size, D);
                const uint16_t dn_bpb = validate_exl3_triple(
                    st, ep + "down_proj", D, cfg.moe_intermediate_size);
                const size_t flat = (size_t)ml * (size_t)cfg.num_experts + (size_t)e;
                exl3_up_bpb_map[flat] = up_bpb;
                exl3_dn_bpb_map[flat] = dn_bpb;
                const size_t blob_b = ErgoExpertLayout::make_exl3(D, cfg.moe_intermediate_size, up_bpb, dn_bpb).total_bytes;
                max_blob_bytes = std::max(max_blob_bytes, blob_b);
                l_bytes += ErgoExpertLayout::align64(blob_b);
            }
            layer_local_expert_bytes[(size_t)ml] = l_bytes;
            exact_local_expert_bytes += l_bytes;
        }
    } else {
        std::vector<uint8_t> scan_qmap((size_t)cfg.num_experts);
        std::vector<int64_t> scan_offsets((size_t)cfg.num_experts + 1u);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (layers[l].is_dense) continue;
            const int ml = layers[l].moe_layer_idx;
            const std::string p = "layers." + std::to_string(l) + ".feed_forward.";
            size_t l_bytes = 0;
            if (st.has(p + "experts_packed") && st.has(p + "expert_quant_map") && st.has(p + "expert_offsets")) {
                const size_t qmap_nbytes = st.info(p + "expert_quant_map").nbytes;
                const size_t off_nbytes = st.info(p + "expert_offsets").nbytes;
                const size_t packed_nbytes = st.info(p + "experts_packed").nbytes;
                if (qmap_nbytes != scan_qmap.size()) {
                    throw std::runtime_error(p + "expert_quant_map byte size mismatch: expected " +
                                             std::to_string(scan_qmap.size()) + ", got " + std::to_string(qmap_nbytes));
                }
                if (off_nbytes != scan_offsets.size() * sizeof(int64_t)) {
                    throw std::runtime_error(p + "expert_offsets byte size mismatch: expected " +
                                             std::to_string(scan_offsets.size() * sizeof(int64_t)) + ", got " +
                                             std::to_string(off_nbytes));
                }
                st.read_into(p + "expert_quant_map", scan_qmap.data(), qmap_nbytes);
                st.read_into(p + "expert_offsets", scan_offsets.data(), off_nbytes);
                ergo_validate_packed_experts(
                    cfg.num_experts, scan_qmap.data(), scan_qmap.size(),
                    scan_offsets.data(), scan_offsets.size(), packed_nbytes,
                    D, cfg.moe_intermediate_size, ErgoExpertLayout::align64(max_blob_bytes), p);
                for (int e = tp_plan.expert_start; e < tp_plan.expert_end; ++e) {
                    l_bytes += ErgoExpertLayout::align64((size_t)(scan_offsets[e + 1] - scan_offsets[e]));
                }
            } else {
                l_bytes = (size_t)tp_plan.experts_local * mxfp4_layout.total_bytes;
            }
            layer_local_expert_bytes[(size_t)ml] = l_bytes;
            if (tp_size > 1) {
                exact_local_expert_bytes += l_bytes;
            }
        }
    }
    const int local_experts_total = (tp_size > 1) ? (cfg.num_moe_layers() * tp_plan.experts_local) : 0;
    const int effective_experts = (local_experts_total > 0)
        ? local_experts_total
        : (cfg.num_moe_layers() * cfg.num_experts);
    int dyn_slots = compute_ergo_default_dyn_slots(
        pool_budget, max_blob_bytes, exact_local_expert_bytes, effective_experts, pinned_ram_budget);
    if (const char* ev = std::getenv("WARPGRID_ERGO_DYN_SLOTS"); ev && ev[0] != '\0') {
        dyn_slots = std::max(0, std::atoi(ev));
    }
    bool nvme_uva_zc = is_unified_mem;
    if (const char* ev = std::getenv("WARPGRID_ERGO_NVME_ZEROCOPY"); ev && ev[0] == '0') {
        nvme_uva_zc = false;
    }
    tier_pool.init(cfg.num_moe_layers(), cfg.num_experts, D, cfg.moe_intermediate_size,
                   pool_budget, max_blob_bytes, use_uva_zerocopy, dyn_slots,
                   local_experts_total, exact_local_expert_bytes, nvme_uva_zc);
    const bool all_local_fit_vram =
        (exact_local_expert_bytes > 0 &&
         tier_pool.remaining_pinned_vram_bytes() >= exact_local_expert_bytes);

    int req_gpus = 1;
    if (tp_size == 1) {
        if (const char* ev = std::getenv("WARPGRID_ERGO_NUM_GPUS"); ev && ev[0] != '\0') {
            req_gpus = std::max(1, std::atoi(ev));
        }
    }
    int dev_cnt = 0;
    if (req_gpus >= 2 && cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt >= 2) {
        int use_gpus = std::min(std::min(req_gpus, dev_cnt), kMaxPeerGpus + 1);
        cudaEventCreateWithFlags(&ev_norm_ready_g0, cudaEventDisableTiming);
        size_t stage_bytes_peer = std::max(max_blob_bytes, ErgoExpertLayout::make(ErgoExpertQuant::MXFP4, D, cfg.moe_intermediate_size).total_bytes);
        for (int dev = 1; dev < use_gpus; ++dev) {
            int can0d = 0, cand0 = 0;
            cudaDeviceCanAccessPeer(&can0d, 0, dev);
            cudaDeviceCanAccessPeer(&cand0, dev, 0);
            if (can0d) cudaDeviceEnablePeerAccess(dev, 0);
            cudaSetDevice(dev);
            if (cand0) cudaDeviceEnablePeerAccess(0, 0);
            size_t fd = 0, td = 0;
            cudaMemGetInfo(&fd, &td);
            size_t gd_budget = (fd > ((size_t)3072u << 20)) ? (fd - ((size_t)3072u << 20)) : (fd / 2u);
            auto& pg = peer_gpus[num_peer_gpus];
            pg.dev = dev;
            cudaMalloc(&pg.d_norm, (size_t)max_chunk * D * sizeof(__nv_bfloat16));
            cudaMalloc(&pg.d_norm_h64, (size_t)max_chunk * D * sizeof(__nv_bfloat16));
            cudaMalloc(&pg.d_inter, (size_t)max_verify_t * cfg.moe_intermediate_size * sizeof(float));
            cudaMalloc(&pg.d_out, (size_t)D * max_batch_g1_out * sizeof(float));
            if (has_exl3_experts) {
                cudaMalloc(&pg.d_exl3_xh, (size_t)max_verify_t * (size_t)std::max(D, cfg.moe_intermediate_size) * sizeof(float));
            }
            cudaMalloc(&pg.d_expert_w_bf16, (size_t)cfg.moe_intermediate_size * D * sizeof(__nv_bfloat16));
            cudaMalloc(&pg.d_prefill_exp_x, (size_t)max_chunk * D * sizeof(__nv_bfloat16));
            cudaMalloc(&pg.d_prefill_exp_inter, (size_t)max_chunk * cfg.moe_intermediate_size * sizeof(__nv_bfloat16));
            cudaMalloc(&pg.d_prefill_exp_out, (size_t)max_chunk * D * sizeof(float));
            cudaMalloc(&pg.d_moe_accum, (size_t)max_chunk * D * sizeof(float));
            cudaMalloc(&pg.d_expert_norm, (size_t)cfg.num_experts * D * sizeof(float));
            pg.d_layer_expert_norm.assign((size_t)cfg.num_moe_layers(), nullptr);
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                if (layers[l].is_dense) continue;
                int ml = layers[l].moe_layer_idx;
                size_t nb = (size_t)cfg.num_experts * D * sizeof(float);
                cudaMalloc(&pg.d_layer_expert_norm[ml], nb);
                cudaMemcpyPeer(pg.d_layer_expert_norm[ml], dev, layers[l].expert_out_norm, 0, nb);
            }
            cudaMemGetInfo(&fd, &td);
            gd_budget = (fd > ((size_t)3072u << 20)) ? (fd - ((size_t)3072u << 20)) : (fd / 2u);
            cudaMalloc(&pg.d_prefill_row_ids, (size_t)max_chunk * cfg.num_experts_per_tok * sizeof(int32_t));
            cudaMalloc(&pg.d_prefill_row_wts, (size_t)max_chunk * cfg.num_experts_per_tok * sizeof(float));
            for (int s = 0; s < 2; ++s) {
                cudaMalloc(&pg.d_stage[s], stage_bytes_peer);
                cudaEventCreateWithFlags(&pg.ev_dma[s], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&pg.ev_comp[s], cudaEventDisableTiming);
            }
            cudaStreamCreateWithFlags(&pg.stream, cudaStreamNonBlocking);
            cudaStreamCreateWithFlags(&pg.dma_stream, cudaStreamNonBlocking);
            cublasCreate(&pg.cublas);
            cublasSetStream(pg.cublas, pg.stream);
            cudaEventCreateWithFlags(&pg.ev_done, cudaEventDisableTiming);
            cudaHostAlloc(&pg.h_out_pinned, (size_t)D * max_batch_g1_out * sizeof(float), cudaHostAllocDefault);
            cudaSetDevice(0);
            pg.d_out_on_0 = static_cast<float*>(gpu_alloc((size_t)D * max_batch_g1_out * sizeof(float)));
            pg.d_prefill_accum_on_0 = static_cast<float*>(gpu_alloc((size_t)max_chunk * D * sizeof(float)));
            if (tier_pool.init_peer_gpu(dev, gd_budget)) {
                pg.active = true;
                ++num_peer_gpus;
            } else {
                break;
            }
        }
    }
    tier_pool.set_nvme_reader([this](const std::string& tname, size_t off, uint8_t* dst, size_t len) {
        ExpertReadBatch<1> batch(dst, len);
        batch.tensor(st_backing, tname, off, 0, len);
        batch.execute();
    });
    tier_pool.set_exl3_nvme_reader([this, D](const std::string& ep, uint16_t up_bpb, uint16_t dn_bpb, uint8_t* dst, size_t len) {
        const auto layout = ErgoExpertLayout::make_exl3(D, cfg.moe_intermediate_size, up_bpb, dn_bpb);
        if (len < layout.total_bytes) {
            throw std::runtime_error("EXL3 NVMe staging buffer too small for " + ep);
        }
        read_exl3_expert_blob(st_backing, ep, layout, dst);
    });

    ErgoHotExpertProfile loaded_hot;
    bool has_loaded_hot = false;
    {
        std::string map_path;
        if (const char* ev = std::getenv("WARPGRID_ERGO_HOT_MAP"); ev && ev[0] != '\0') {
            map_path = ev;
        } else {
            map_path = model_dir + "/hot_experts.json";
        }
        if (ErgoHotExpertProfile::load_json(map_path, loaded_hot) &&
            loaded_hot.num_moe_layers == cfg.num_moe_layers() &&
            loaded_hot.num_experts == cfg.num_experts) {
            has_loaded_hot = true;
            std::fprintf(stderr, "[warpgrid-ergo] Loaded hot-expert VRAM profile from %s\n", map_path.c_str());
        }
        if (const char* ev = std::getenv("WARPGRID_ERGO_HOT_LOG"); ev && ev[0] != '\0') {
            hot_log_path = ev;
            hot_profile.reset(cfg.num_moe_layers(), cfg.num_experts);
            std::fprintf(stderr, "[warpgrid-ergo] Logging MoE routing histogram to %s\n", hot_log_path.c_str());
        }
    }

    std::vector<uint8_t> tmp_expert(max_blob_bytes);
    std::vector<float> h_router_bias(cfg.num_experts, 0.0f);
    std::vector<uint32_t> h_exl3_bpb_weights(has_exl3_experts ? (size_t)cfg.num_experts : 0u, 0u);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (layers[l].is_dense) continue;
        const int ml = layers[l].moe_layer_idx;
        const std::string p = "layers." + std::to_string(l) + ".feed_forward.";
        const float* rb_ptr = nullptr;
        if (st.has(p + "router_bias")) {
            st.read_into(p + "router_bias", h_router_bias.data(), h_router_bias.size() * sizeof(float));
            rb_ptr = h_router_bias.data();
        }
        const uint32_t* bpb_ptr = nullptr;
        if (has_exl3_experts) {
            std::fill(h_exl3_bpb_weights.begin(), h_exl3_bpb_weights.end(), 0u);
            for (int e = tp_plan.expert_start; e < tp_plan.expert_end; ++e) {
                const size_t flat = (size_t)ml * (size_t)cfg.num_experts + (size_t)e;
                h_exl3_bpb_weights[(size_t)e] =
                    static_cast<uint32_t>(exl3_up_bpb_map[flat]) + static_cast<uint32_t>(exl3_dn_bpb_map[flat]);
            }
            bpb_ptr = h_exl3_bpb_weights.data();
        }
        auto vram_order = ErgoHotExpertProfile::select_vram_order(
            ml, cfg.num_experts, has_loaded_hot ? &loaded_hot : nullptr, rb_ptr, bpb_ptr);
        if (has_exl3_experts) {
            std::vector<size_t> exp_lens((size_t)cfg.num_experts, 0u);
            for (int e = tp_plan.expert_start; e < tp_plan.expert_end; ++e) {
                const size_t flat = (size_t)ml * (size_t)cfg.num_experts + (size_t)e;
                exp_lens[(size_t)e] = ErgoExpertLayout::make_exl3(
                    D, cfg.moe_intermediate_size, exl3_up_bpb_map[flat], exl3_dn_bpb_map[flat]).total_bytes;
            }

            std::vector<bool> to_vram(cfg.num_experts, false);
            std::vector<int> to_peer_dev(cfg.num_experts, 0);
            size_t rem_vram_bytes = tier_pool.remaining_pinned_vram_bytes();
            size_t rem_needed_bytes = 0;
            for (int ml2 = ml; ml2 < cfg.num_moe_layers(); ++ml2) {
                rem_needed_bytes += layer_local_expert_bytes[(size_t)ml2];
            }
            size_t per_layer_vram_bytes = compute_ergo_per_layer_vram_budget(
                rem_vram_bytes, layer_local_expert_bytes[(size_t)ml], rem_needed_bytes,
                cfg.num_moe_layers() - ml, all_local_fit_vram);
            size_t vram_bytes_chosen = 0;

            if (num_peer_gpus == 0) {
                for (int e : vram_order) {
                    if (!tp_plan.owns_expert(e)) continue;
                    size_t aligned = ErgoExpertLayout::align64(exp_lens[(size_t)e]);
                    if (vram_bytes_chosen + aligned <= per_layer_vram_bytes) {
                        to_vram[e] = true;
                        vram_bytes_chosen += aligned;
                    }
                }
            } else {
                size_t peer_cap[kMaxPeerGpus] = {};
                size_t peer_used[kMaxPeerGpus] = {};
                for (int pi = 0; pi < num_peer_gpus; ++pi) {
                    size_t rem_gd = tier_pool.remaining_peer_vram_bytes(peer_gpus[pi].dev);
                    peer_cap[pi] = (rem_needed_bytes > 0)
                        ? std::min(layer_local_expert_bytes[(size_t)ml],
                                   std::min(rem_gd,
                                            (size_t)(((__uint128_t)rem_gd * (__uint128_t)layer_local_expert_bytes[(size_t)ml]) /
                                                     (__uint128_t)rem_needed_bytes)))
                        : (rem_gd / (size_t)std::max(1, cfg.num_moe_layers() - ml));
                }
                std::vector<int> stripe;
                stripe.reserve((size_t)num_peer_gpus * 3 + 2);
                for (int r = 0; r < 3; ++r) {
                    for (int pi = 0; pi < num_peer_gpus; ++pi) stripe.push_back(pi + 1);
                    if (r < 2) stripe.push_back(0);
                }
                size_t rr = (size_t)ml % stripe.size();
                for (int e : vram_order) {
                    if (!tp_plan.owns_expert(e)) continue;
                    size_t aligned = ErgoExpertLayout::align64(exp_lens[(size_t)e]);
                    for (size_t attempt = 0; attempt < stripe.size(); ++attempt) {
                        int target = stripe[(rr + attempt) % stripe.size()];
                        if (target == 0) {
                            if (vram_bytes_chosen + aligned <= per_layer_vram_bytes) {
                                to_vram[e] = true;
                                vram_bytes_chosen += aligned;
                                rr = (rr + attempt + 1) % stripe.size();
                                break;
                            }
                        } else {
                            int pi = target - 1;
                            if (peer_used[pi] + aligned <= peer_cap[pi]) {
                                to_peer_dev[e] = peer_gpus[pi].dev;
                                peer_used[pi] += aligned;
                                rr = (rr + attempt + 1) % stripe.size();
                                break;
                            }
                        }
                    }
                }
            }

            std::vector<bool> to_ram(cfg.num_experts, false);
            size_t ram_bytes = 0;
            for (int e = tp_plan.expert_start; e < tp_plan.expert_end; ++e) {
                if (to_vram[e] || to_peer_dev[e] != 0) continue;
                size_t len = exp_lens[(size_t)e];
                if (pinned_ram_used + ram_bytes + len <= pinned_ram_budget) {
                    to_ram[e] = true;
                    ram_bytes += len;
                }
            }
            uint8_t* h_pin = tier_pool.alloc_layer_pinned_buffer(ram_bytes);
            pinned_ram_used += ram_bytes;

            struct Exl3RamReadTask {
                std::string ep;
                ErgoExpertLayout layout;
                uint8_t* dst;
            };
            std::vector<Exl3RamReadTask> ram_tasks;
            ram_tasks.reserve((size_t)tp_plan.experts_local);
            size_t ram_cur = 0;
            for (int e = tp_plan.expert_start; e < tp_plan.expert_end; ++e) {
                const size_t flat = (size_t)ml * (size_t)cfg.num_experts + (size_t)e;
                const uint16_t up_bpb = exl3_up_bpb_map[flat];
                const uint16_t dn_bpb = exl3_dn_bpb_map[flat];
                const auto layout = ErgoExpertLayout::make_exl3(D, cfg.moe_intermediate_size, up_bpb, dn_bpb);
                const std::string ep = resolve_exl3_expert_prefix(st, l, e);
                if (to_vram[e]) {
                    if (tmp_expert.size() < layout.total_bytes) tmp_expert.resize(layout.total_bytes);
                    read_exl3_expert_blob(st, ep, layout, tmp_expert.data());
                    if (!tier_pool.register_vram_pinned_expert(ml, e, ErgoExpertQuant::EXL3, tmp_expert.data(),
                                                               layout.total_bytes, stream, up_bpb, dn_bpb)) {
                        throw std::runtime_error("ErgoModel: EXL3 VRAM expert registration failed at layer " +
                                                 std::to_string(l) + " expert " + std::to_string(e) +
                                                 " (blob=" + std::to_string(layout.total_bytes) + " bytes)");
                    }
                    cudaStreamSynchronize(stream);
                } else if (to_peer_dev[e] > 0) {
                    int dev = to_peer_dev[e];
                    auto& pg = peer_gpus[dev - 1];
                    if (tmp_expert.size() < layout.total_bytes) tmp_expert.resize(layout.total_bytes);
                    read_exl3_expert_blob(st, ep, layout, tmp_expert.data());
                    if (!tier_pool.register_vram_pinned_expert_peer(dev, ml, e, ErgoExpertQuant::EXL3, tmp_expert.data(),
                                                                    layout.total_bytes, pg.stream, up_bpb, dn_bpb)) {
                        throw std::runtime_error("ErgoModel: peer GPU " + std::to_string(dev) +
                                                 " EXL3 VRAM expert registration failed at layer " +
                                                 std::to_string(l) + " expert " + std::to_string(e));
                    }
                    cudaSetDevice(dev);
                    cudaStreamSynchronize(pg.stream);
                    cudaSetDevice(0);
                } else if (to_ram[e]) {
                    ram_tasks.push_back(Exl3RamReadTask{ep, layout, h_pin + ram_cur});
                    tier_pool.register_ram_expert(ml, e, ErgoExpertQuant::EXL3, h_pin + ram_cur,
                                                  layout.total_bytes, up_bpb, dn_bpb);
                    ram_cur += layout.total_bytes;
                    ++ram_experts_count;
                } else {
                    tier_pool.register_nvme_expert(ml, e, ErgoExpertQuant::EXL3, ep, 0u,
                                                   layout.total_bytes, up_bpb, dn_bpb);
                }
            }
            if (!ram_tasks.empty()) {
                ErgoParallelTaskRunner::run(ram_tasks.size(), 8, [&](size_t idx) {
                    const auto& rt = ram_tasks[idx];
                    read_exl3_expert_blob(st, rt.ep, rt.layout, rt.dst);
                });
            }
        } else if (st.has(p + "experts_packed") && st.has(p + "expert_quant_map") && st.has(p + "expert_offsets")) {
            std::vector<uint8_t> qmap(cfg.num_experts);
            std::vector<int64_t> offsets(cfg.num_experts + 1);
            st.read_into(p + "expert_quant_map", qmap.data(), qmap.size());
            st.read_into(p + "expert_offsets", offsets.data(), offsets.size() * sizeof(int64_t));

            std::vector<bool> to_vram(cfg.num_experts, false);
            std::vector<int> to_peer_dev(cfg.num_experts, 0);
            size_t rem_vram_bytes = tier_pool.remaining_pinned_vram_bytes();
            size_t rem_needed_bytes = 0;
            for (int ml2 = ml; ml2 < cfg.num_moe_layers(); ++ml2) {
                rem_needed_bytes += layer_local_expert_bytes[(size_t)ml2];
            }
            size_t per_layer_vram_bytes = compute_ergo_per_layer_vram_budget(
                rem_vram_bytes, layer_local_expert_bytes[(size_t)ml], rem_needed_bytes,
                cfg.num_moe_layers() - ml, all_local_fit_vram);
            size_t vram_bytes_chosen = 0;

            if (num_peer_gpus == 0) {
                for (int e : vram_order) {
                    if (!tp_plan.owns_expert(e)) continue;
                    if (static_cast<ErgoExpertQuant>(qmap[e]) == cfg.hot_expert_quant) {
                        size_t aligned = ErgoExpertLayout::align64((size_t)(offsets[e + 1] - offsets[e]));
                        if (vram_bytes_chosen + aligned <= per_layer_vram_bytes) {
                            to_vram[e] = true;
                            vram_bytes_chosen += aligned;
                        }
                    }
                }
                for (int e : vram_order) {
                    if (!tp_plan.owns_expert(e)) continue;
                    if (!to_vram[e]) {
                        size_t aligned = ErgoExpertLayout::align64((size_t)(offsets[e + 1] - offsets[e]));
                        if (vram_bytes_chosen + aligned <= per_layer_vram_bytes) {
                            to_vram[e] = true;
                            vram_bytes_chosen += aligned;
                        }
                    }
                }
            } else {
                size_t peer_cap[kMaxPeerGpus] = {};
                size_t peer_used[kMaxPeerGpus] = {};
                for (int pi = 0; pi < num_peer_gpus; ++pi) {
                    size_t rem_gd = tier_pool.remaining_peer_vram_bytes(peer_gpus[pi].dev);
                    peer_cap[pi] = (rem_needed_bytes > 0)
                        ? std::min(layer_local_expert_bytes[(size_t)ml],
                                   std::min(rem_gd,
                                            (size_t)(((__uint128_t)rem_gd * (__uint128_t)layer_local_expert_bytes[(size_t)ml]) /
                                                     (__uint128_t)rem_needed_bytes)))
                        : (rem_gd / (size_t)std::max(1, cfg.num_moe_layers() - ml));
                }
                std::vector<int> stripe;
                stripe.reserve((size_t)num_peer_gpus * 3 + 2);
                for (int r = 0; r < 3; ++r) {
                    for (int pi = 0; pi < num_peer_gpus; ++pi) stripe.push_back(pi + 1);
                    if (r < 2) stripe.push_back(0);
                }
                size_t rr = (size_t)ml % stripe.size();
                auto try_place = [&](int e) {
                    size_t aligned = ErgoExpertLayout::align64((size_t)(offsets[e + 1] - offsets[e]));
                    for (size_t attempt = 0; attempt < stripe.size(); ++attempt) {
                        int target = stripe[(rr + attempt) % stripe.size()];
                        if (target == 0) {
                            if (vram_bytes_chosen + aligned <= per_layer_vram_bytes) {
                                to_vram[e] = true;
                                vram_bytes_chosen += aligned;
                                rr = (rr + attempt + 1) % stripe.size();
                                return true;
                            }
                        } else {
                            int pi = target - 1;
                            if (peer_used[pi] + aligned <= peer_cap[pi]) {
                                to_peer_dev[e] = peer_gpus[pi].dev;
                                peer_used[pi] += aligned;
                                rr = (rr + attempt + 1) % stripe.size();
                                return true;
                            }
                        }
                    }
                    return false;
                };
                for (int e : vram_order) {
                    if (static_cast<ErgoExpertQuant>(qmap[e]) == cfg.hot_expert_quant) {
                        try_place(e);
                    }
                }
                for (int e : vram_order) {
                    if (!to_vram[e] && to_peer_dev[e] == 0) {
                        try_place(e);
                    }
                }
            }

            std::vector<bool> to_ram(cfg.num_experts, false);
            size_t ram_bytes = 0;
            for (int e = 0; e < cfg.num_experts; ++e) {
                if (!tp_plan.owns_expert(e)) continue;
                if (to_vram[e] || to_peer_dev[e] != 0) continue;
                size_t len = (size_t)(offsets[e + 1] - offsets[e]);
                if (pinned_ram_used + ram_bytes + len <= pinned_ram_budget) {
                    to_ram[e] = true;
                    ram_bytes += len;
                }
            }
            uint8_t* h_pin = tier_pool.alloc_layer_pinned_buffer(ram_bytes);
            pinned_ram_used += ram_bytes;
            const auto rs_packed = st.resolve(p + "experts_packed");
            struct RamReadTask {
                int e;
                size_t off;
                size_t len;
                uint8_t* dst;
            };
            std::vector<RamReadTask> ram_tasks;
            ram_tasks.reserve(cfg.num_experts);
            size_t ram_cur = 0;
            for (int e = 0; e < cfg.num_experts; ++e) {
                if (!tp_plan.owns_expert(e)) continue;
                size_t off = (size_t)offsets[e];
                size_t len = (size_t)(offsets[e + 1] - offsets[e]);
                ErgoExpertQuant q = static_cast<ErgoExpertQuant>(qmap[e]);
                if (ergo_expert_is_hadamard(q)) has_hadamard_experts = true;
                if (to_vram[e]) {
                    if (tmp_expert.size() < len) tmp_expert.resize(len);
                    SafetensorsFile::pread_resolved(rs_packed, off, tmp_expert.data(), len);
                    if (!tier_pool.register_vram_pinned_expert(ml, e, q, tmp_expert.data(), len, stream)) {
                        throw std::runtime_error("ErgoModel: VRAM expert registration failed at layer " +
                                                 std::to_string(l) + " expert " + std::to_string(e) +
                                                 " (blob=" + std::to_string(len) + " bytes)");
                    }
                    cudaStreamSynchronize(stream);
                } else if (to_peer_dev[e] > 0) {
                    int dev = to_peer_dev[e];
                    auto& pg = peer_gpus[dev - 1];
                    if (tmp_expert.size() < len) tmp_expert.resize(len);
                    SafetensorsFile::pread_resolved(rs_packed, off, tmp_expert.data(), len);
                    if (!tier_pool.register_vram_pinned_expert_peer(dev, ml, e, q, tmp_expert.data(), len, pg.stream)) {
                        throw std::runtime_error("ErgoModel: peer GPU " + std::to_string(dev) +
                                                 " VRAM expert registration failed at layer " +
                                                 std::to_string(l) + " expert " + std::to_string(e));
                    }
                    cudaSetDevice(dev);
                    cudaStreamSynchronize(pg.stream);
                    cudaSetDevice(0);
                } else if (to_ram[e]) {
                    ram_tasks.push_back(RamReadTask{e, off, len, h_pin + ram_cur});
                    tier_pool.register_ram_expert(ml, e, q, h_pin + ram_cur, len);
                    ram_cur += len;
                    ++ram_experts_count;
                } else {
                    tier_pool.register_nvme_expert(ml, e, q, p + "experts_packed", off, len);
                }
            }
            if (!ram_tasks.empty()) {
                ErgoParallelTaskRunner::run(ram_tasks.size(), 8, [&](size_t idx) {
                    const auto& rt = ram_tasks[idx];
                    SafetensorsFile::pread_resolved(rs_packed, rt.off, rt.dst, rt.len);
                });
            }
#ifdef __linux__
            if (rs_packed.fd >= 0) {
                ::posix_fadvise(rs_packed.fd, rs_packed.file_offset, (off_t)rs_packed.nbytes, POSIX_FADV_DONTNEED);
            }
#endif
        } else {
            int rem_slots = tier_pool.remaining_pinned_vram_slots();
            int vram_n = std::min(tp_plan.experts_local, std::max(0, rem_slots / std::max(1, cfg.num_moe_layers() - ml)));
            size_t ram_bytes = (size_t)(tp_plan.experts_local - vram_n) * mxfp4_layout.total_bytes;
            uint8_t* h_pin = tier_pool.alloc_layer_pinned_buffer(ram_bytes);
            size_t ram_cur = 0;
            for (int e = tp_plan.expert_start; e < tp_plan.expert_end; ++e) {
                const int le = e - tp_plan.expert_start;
                uint8_t* dst = (le < vram_n) ? tmp_expert.data() : (h_pin + ram_cur);
                st.read_slice(p + "up_proj", (size_t)e * mxfp4_layout.len_up_a, dst + mxfp4_layout.off_up_a, mxfp4_layout.len_up_a);
                st.read_slice(p + "up_proj_scale", (size_t)e * mxfp4_layout.len_up_sc, dst + mxfp4_layout.off_up_sc, mxfp4_layout.len_up_sc);
                st.read_slice(p + "down_proj", (size_t)e * mxfp4_layout.len_down_a, dst + mxfp4_layout.off_down_a, mxfp4_layout.len_down_a);
                st.read_slice(p + "down_proj_scale", (size_t)e * mxfp4_layout.len_down_sc, dst + mxfp4_layout.off_down_sc, mxfp4_layout.len_down_sc);
                if (le < vram_n) {
                    if (!tier_pool.register_vram_pinned_expert(ml, e, ErgoExpertQuant::MXFP4, dst, mxfp4_layout.total_bytes, stream)) {
                        throw std::runtime_error("ErgoModel: MXFP4 VRAM expert registration failed at layer " +
                                                 std::to_string(l) + " expert " + std::to_string(e));
                    }
                    cudaStreamSynchronize(stream);
                } else {
                    tier_pool.register_ram_expert(ml, e, ErgoExpertQuant::MXFP4, dst, mxfp4_layout.total_bytes);
                    ram_cur += mxfp4_layout.total_bytes;
                }
            }
        }
    }

    cudaStreamSynchronize(stream);
    st_backing.evict_pages();
    if (tier_pool.num_nvme_experts() > 0) {
        const char* od_ev = std::getenv("WARPGRID_ERGO_ODIRECT");
        if (!od_ev || od_ev[0] != '0') {
            st_backing.enable_all_shards_direct_io();
        }
    }
    if (tp_size > 1) {
        tp_comm.ctrl.sync_startup_bool_or(tp_size, tp_rank, tier_pool.num_nvme_experts() > 0, tp_any_nvme);
        const char* sync_ev = std::getenv("WARPGRID_ERGO_SYNC_EVERY_LAYER");
        const bool local_need_sync = (!tp_comm.has_gpu_rdma()) || (sync_ev && sync_ev[0] == '1');
        tp_comm.ctrl.sync_startup_bool_or(tp_size, tp_rank, local_need_sync, tp_decode_layer_sync);
    }
    init_hicache_and_ssd(model_dir, is_unified_mem);
    model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[warpgrid-ergo] Loaded in %.2fs | GPU0_VRAM=%d (dyn=%d) | PeerGPUs=%d(VRAM=%d) | DDR5_pinned=%d (%.1f GiB / %.1f GiB cap) | NVMe_overflow=%d | cpu_thr=%d cpu_exp=%d\n",
        model_load_s, tier_pool.num_pinned_vram_slots(),
        tier_pool.num_vram_slots() - tier_pool.max_pinned_vram_slots(),
        num_peer_gpus, tier_pool.total_peer_vram_experts(),
        ram_experts_count, (double)pinned_ram_used / (1024.0 * 1024.0 * 1024.0),
        (double)pinned_ram_budget / (1024.0 * 1024.0 * 1024.0),
        tier_pool.num_nvme_experts(),
        cpu_pool.num_threads(), cpu_drain_max_experts);
    std::fflush(stderr);
}

void ErgoModel::reset_cache(int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ResetCache;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd);
    }
    if (slot_id < 0 || slot_id >= max_slots) return;
    slot_pos[slot_id] = 0;
    slot_synced_blocks[slot_id] = 0;
    const int kv_dim = tp_plan.kv_dim_local;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (slots[slot_id].k_cache_fp8[l]) {
            size_t kv_bytes = (size_t)slots[slot_id].kv_capacity[l] * (size_t)kv_dim * sizeof(uint8_t);
            cudaMemsetAsync(slots[slot_id].k_cache_fp8[l], 0, kv_bytes, stream);
            cudaMemsetAsync(slots[slot_id].v_cache_fp8[l], 0, kv_bytes, stream);
        } else if (slots[slot_id].k_cache[l]) {
            size_t kv_bytes = (size_t)slots[slot_id].kv_capacity[l] * (size_t)kv_dim * sizeof(__nv_bfloat16);
            cudaMemsetAsync(slots[slot_id].k_cache[l], 0, kv_bytes, stream);
            cudaMemsetAsync(slots[slot_id].v_cache[l], 0, kv_bytes, stream);
        }
    }
    cudaStreamSynchronize(stream);
}

void ErgoModel::forward_hidden(const int32_t* h_tokens, int T, int start_pos, int slot_id, bool all_logits,
                               const int32_t* batch_slots, const int32_t* batch_positions, int aux_write_offset) {
    const int D = cfg.hidden_size;
    const int K = cfg.num_experts_per_tok;
    const int QKV_loc = tp_plan.qkv_dim_local;
    const int Q_dim_loc = tp_plan.q_dim_local;

    static const int prof_limit = []() {
        const char* ev = std::getenv("WARPGRID_ERGO_PROFILE");
        if (!ev || ev[0] == '\0' || ev[0] == '0') return 0;
        int v = std::atoi(ev);
        return v > 1 ? v : 1000000;
    }();
    static const bool gpu1_ram_dma = []() {
        const char* ev = std::getenv("WARPGRID_ERGO_GPU1_RAM_DMA");
        return !(ev && ev[0] == '0');
    }();
    static int prof_tok_count = 0;
    const bool do_prof = (prof_limit > 0 && prof_tok_count < prof_limit);
    double prof_attn_ms = 0.0, prof_wqkv_ms = 0.0, prof_kv_ms = 0.0, prof_wo_ms = 0.0;
    double prof_shared_ms = 0.0, prof_moe_ms = 0.0, prof_shmlp_ms = 0.0, prof_g0exp_ms = 0.0, prof_pwait_ms = 0.0;
    double prof_vram_comp_ms = 0.0, prof_nvme_wait_ms = 0.0, prof_nvme_comp_ms = 0.0, prof_tcp_sync_ms = 0.0, prof_ar_ms = 0.0;
    double prof_cpu_ms = 0.0, prof_lm_ms = 0.0;
    int prof_vram0 = 0, prof_vram1 = 0, prof_dma0 = 0, prof_dma1 = 0, prof_cpu = 0, prof_nvme = 0;
    int prof_vram_m = 0, prof_nvme_m = 0;
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_fwd0 = do_prof ? now_ms() : 0.0;

    int offset = 0;
    while (offset < T) {
        int cur_T = std::min(max_chunk, T - offset);
        int cur_pos = start_pos + offset;

        cudaMemcpyAsync(d_tok_ids, h_tokens + offset, (size_t)cur_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        ergo_embed_lookup(d_tok_embeddings, d_tok_ids, d_hidden, cur_T, D, stream);
        static const bool dbg_layers = []() {
            const char* ev = std::getenv("WARPGRID_ERGO_DEBUG");
            return ev && ev[0] == '1';
        }();
        auto dump_rms = [&](const char* tag) {
            if (!dbg_layers || offset != 0) return;
            cudaStreamSynchronize(stream);
            std::vector<__nv_bfloat16> h(D);
            cudaMemcpy(h.data(), d_hidden + (int64_t)(cur_T - 1) * D, (size_t)D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            double ss = 0.0, mx = 0.0;
            int nans = 0;
            for (int i = 0; i < D; ++i) {
                float v = __bfloat162float(h[i]);
                if (std::isnan(v) || std::isinf(v)) ++nans;
                else { ss += (double)v * v; if (std::fabs(v) > mx) mx = std::fabs(v); }
            }
            std::fprintf(stderr, "[ergo-dbg T=%d %s] rms=%.4f max=%.4f nan=%d first3=(%.3f,%.3f,%.3f)\n",
                         cur_T, tag, std::sqrt(ss / D), mx, nans,
                         __bfloat162float(h[0]), __bfloat162float(h[1]), __bfloat162float(h[2]));
            std::fflush(stderr);
        };
        if (dbg_layers && offset == 0) {
            std::fprintf(stderr, "[ergo-dbg tokens T=%d]:", cur_T);
            for (int i = 0; i < std::min(cur_T, 24); ++i) std::fprintf(stderr, " %d", h_tokens[i]);
            std::fprintf(stderr, "\n");
            dump_rms("embed");
        }

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];
            double t_attn0 = do_prof ? now_ms() : 0.0;

            ergo_rmsnorm_f32w(d_hidden, lw.attn_norm, d_norm, cur_T, D, cfg.rms_norm_eps, stream);
            if (lw.wqkv.rows > 0) {
                linear_proj(cur_T, d_norm, lw.wqkv, d_qkv);
            } else {
                const int q_dim = tp_plan.q_dim_local;
                const int kv_dim = tp_plan.kv_dim_local;
                if (cur_T == 1) {
                    linear_proj(1, d_norm, lw.wq, d_qkv);
                    linear_proj(1, d_norm, lw.wk, d_qkv + q_dim);
                    linear_proj(1, d_norm, lw.wv, d_qkv + q_dim + kv_dim);
                } else {
                    linear_proj(cur_T, d_norm, lw.wq, d_attn_out);
                    linear_proj(cur_T, d_norm, lw.wk, d_proj_out);
                    const size_t dst_pitch = (size_t)QKV_loc * sizeof(__nv_bfloat16);
                    const size_t q_wbytes = (size_t)q_dim * sizeof(__nv_bfloat16);
                    const size_t kv_wbytes = (size_t)kv_dim * sizeof(__nv_bfloat16);
                    cudaMemcpy2DAsync(d_qkv, dst_pitch, d_attn_out, q_wbytes, q_wbytes, (size_t)cur_T,
                                      cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpy2DAsync(d_qkv + q_dim, dst_pitch, d_proj_out, kv_wbytes, kv_wbytes, (size_t)cur_T,
                                      cudaMemcpyDeviceToDevice, stream);
                    linear_proj(cur_T, d_norm, lw.wv, d_proj_out);
                    cudaMemcpy2DAsync(d_qkv + q_dim + kv_dim, dst_pitch, d_proj_out, kv_wbytes, kv_wbytes, (size_t)cur_T,
                                      cudaMemcpyDeviceToDevice, stream);
                }
            }
            double t_kv0 = 0.0;
            if (do_prof) { cudaStreamSynchronize(stream); t_kv0 = now_ms(); prof_wqkv_ms += t_kv0 - t_attn0; }
            int win = lw.is_global_attn ? 0 : cfg.local_attention_window;
            const bool use_fp8_kv = ErgoKvPolicy::use_fp8_for_layer(cfg, l, kv_fp8_global);
            if (batch_slots && batch_positions) {
                for (int b = 0; b < cur_T; ++b) {
                    const int sb = batch_slots[offset + b];
                    const int pb = batch_positions[offset + b];
                    __nv_bfloat16* qkv_b = d_qkv + (int64_t)b * QKV_loc;
                    __nv_bfloat16* att_b = d_attn_out + (int64_t)b * Q_dim_loc;
                    ergo_qk_norm_rope(
                        qkv_b, lw.q_norm, lw.k_norm, 1, pb,
                        tp_plan.q_heads_local, tp_plan.kv_heads_local, cfg.head_dim,
                        cfg.uses_rope(l), cfg.rope_theta, cfg.rms_norm_eps, stream);
                    if (use_fp8_kv) {
                        ergo_kv_write_and_attn_fp8(
                            qkv_b, slots[sb].k_cache_fp8[l], slots[sb].v_cache_fp8[l], att_b,
                            1, pb, slots[sb].kv_capacity[l],
                            tp_plan.q_heads_local, tp_plan.kv_heads_local, cfg.head_dim,
                            win, cfg.attention_scale(l), stream, d_attn_split);
                    } else {
                        ergo_kv_write_and_attn(
                            qkv_b, slots[sb].k_cache[l], slots[sb].v_cache[l], att_b,
                            1, pb, slots[sb].kv_capacity[l],
                            tp_plan.q_heads_local, tp_plan.kv_heads_local, cfg.head_dim,
                            win, cfg.attention_scale(l), stream, d_attn_split);
                    }
                }
            } else {
                ergo_qk_norm_rope(
                    d_qkv, lw.q_norm, lw.k_norm, cur_T, cur_pos,
                    tp_plan.q_heads_local, tp_plan.kv_heads_local, cfg.head_dim,
                    cfg.uses_rope(l), cfg.rope_theta, cfg.rms_norm_eps, stream);
                if (use_fp8_kv) {
                    ergo_kv_write_and_attn_fp8(
                        d_qkv, slots[slot_id].k_cache_fp8[l], slots[slot_id].v_cache_fp8[l], d_attn_out,
                        cur_T, cur_pos, slots[slot_id].kv_capacity[l],
                        tp_plan.q_heads_local, tp_plan.kv_heads_local, cfg.head_dim,
                        win, cfg.attention_scale(l), stream, d_attn_split);
                } else {
                    ergo_kv_write_and_attn(
                        d_qkv, slots[slot_id].k_cache[l], slots[slot_id].v_cache[l], d_attn_out,
                        cur_T, cur_pos, slots[slot_id].kv_capacity[l],
                        tp_plan.q_heads_local, tp_plan.kv_heads_local, cfg.head_dim,
                        win, cfg.attention_scale(l), stream, d_attn_split);
                }
            }

            double t_wo0 = 0.0;
            if (do_prof) { cudaStreamSynchronize(stream); t_wo0 = now_ms(); prof_kv_ms += t_wo0 - t_kv0; }
            linear_proj(cur_T, d_attn_out, lw.wo, d_proj_out);
            if (tp_size > 1) {
                tp_comm.allreduce_bf16_sum(d_proj_out, (size_t)cur_T * D, stream);
            }
            ergo_post_norm_res_add_next_norm(
                d_hidden, d_proj_out, lw.post_attn_norm, lw.post_attn_res_scale,
                lw.ffn_norm, d_norm, cur_T, D, cfg.rms_norm_eps, stream);
            if (do_prof) {
                cudaStreamSynchronize(stream);
                double t_aend = now_ms();
                prof_wo_ms += t_aend - t_wo0;
                prof_attn_ms += t_aend - t_attn0;
            }

            if (lw.is_dense) {
                linear_proj(cur_T, d_norm, lw.dense_up, d_ffn_inter);
                ergo_relu2_inplace(d_ffn_inter, (int64_t)cur_T * tp_plan.dense_inter_local, stream);
                linear_proj(cur_T, d_ffn_inter, lw.dense_down, d_proj_out);
                if (tp_size > 1) {
                    tp_comm.allreduce_bf16_sum(d_proj_out, (size_t)cur_T * D, stream);
                }
            } else {
                double t_sh0 = do_prof ? now_ms() : 0.0;
                if (cur_T == 1 && cfg.num_experts <= 256) {
                    ergo_bf16_gemv_f32_col(d_norm, lw.gate_kernel, d_router_logits, cfg.num_experts, D, stream);
                } else {
                    gemm_bf16_to_f32_nt(cur_T, cfg.num_experts, D, d_norm, lw.gate_kernel, d_router_logits);
                }
                const bool apply_router_prune = (cur_T <= max_verify_t);
                ergo_router_sigmoid_topk(
                    d_router_logits, lw.router_bias, d_topk_ids, d_topk_wts,
                    cur_T, cfg.num_experts, K, cfg.moe_routed_scaling_factor, stream,
                    apply_router_prune ? router_top_p : 1.0f,
                    apply_router_prune ? router_min_k : 0);

                const bool defer_shared_for_nvme_overlap =
                    (cur_T > 1 && cur_T <= max_verify_t && num_peer_gpus == 0 && cpu_drain_max_experts == 0);
                if (cur_T != 1 && !defer_shared_for_nvme_overlap) {
                    linear_proj(cur_T, d_norm, lw.shared_up, d_shared_inter);
                    ergo_relu2_inplace(d_shared_inter, (int64_t)cur_T * tp_plan.shared_inter_local, stream);
                    linear_proj(cur_T, d_shared_inter, lw.shared_down, d_attn_out);
                    if (tp_size > 1) {
                        tp_comm.allreduce_bf16_sum(d_attn_out, (size_t)cur_T * D, stream);
                    }
                }

                cudaMemcpyAsync(h_topk_ids.data(), d_topk_ids, (size_t)cur_T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(h_topk_wts.data(), d_topk_wts, (size_t)cur_T * K * sizeof(float), cudaMemcpyDeviceToHost, stream);
                if (cur_T <= max_verify_t && (cpu_drain_max_experts > 0 || (cur_T > 1 && num_peer_gpus > 0))) {
                    cudaMemcpyAsync(h_norm_bf16_pinned, d_norm, (size_t)cur_T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream);
                }
                cudaStreamSynchronize(stream);
                if (!hot_log_path.empty()) {
                    hot_profile.record(lw.moe_layer_idx, h_topk_ids.data(), cur_T * K);
                    if (lw.moe_layer_idx + 1 == cfg.num_moe_layers()) {
                        hot_log_tokens += (uint64_t)cur_T;
                        if ((hot_log_tokens % 64ULL) == 0ULL) {
                            hot_profile.save_json(hot_log_path);
                        }
                    }
                }
                if (apply_router_prune && (router_cold_top_p < 1.0f || router_cold_drop_wt > 0.0f)) {
                    for (int t = 0; t < cur_T; ++t) {
                        ergo_prune_cold_tail_experts(
                            h_topk_ids.data() + t * K,
                            h_topk_wts.data() + t * K,
                            K, router_cold_top_p, router_cold_drop_wt, router_min_k,
                            [&](int eid) {
                                return tp_plan.owns_expert(eid) &&
                                       tier_pool.is_nvme_expert(lw.moe_layer_idx, eid);
                            });
                    }
                }
                if (do_prof) prof_shared_ms += now_ms() - t_sh0;

                double t_moe0 = do_prof ? now_ms() : 0.0;
                if (has_hadamard_experts) {
                    ergo_hadamard64_rows_bf16(d_norm, d_norm_h64, cur_T, D, stream);
                }
                if (cur_T == 1) {
                    struct ExpertJob {
                        int eid;
                        float wt;
                        const uint8_t* ptr;
                        ErgoExpertQuant q;
                        bool is_vram;
                    };
                    ExpertJob gpu0_jobs[16];
                    ExpertJob peer_jobs[kMaxPeerGpus][16];
                    int n_peer_jobs[kMaxPeerGpus] = {};
                    ExpertJob cpu_jobs[16];
                    int n_gpu0 = 0;
                    int n_cpu = 0;
                    int n_ram_total = 0;
                    for (int k = 0; k < K; ++k) {
                        if (h_topk_ids[k] < 0 || !tp_plan.owns_expert(h_topk_ids[k])) continue;
                        const uint8_t* tmp_ptr = nullptr;
                        ErgoExpertQuant tmp_q = ErgoExpertQuant::MXFP4;
                        if (tier_pool.is_ram_only_expert(lw.moe_layer_idx, h_topk_ids[k], tmp_ptr, tmp_q)) {
                            ++n_ram_total;
                        }
                    }
                    int dyn_cpu_cap = std::min(cpu_drain_max_experts, (n_ram_total * 4 + 3) / 7);
                    int ram_dma_rr = l;
                    for (int k = 0; k < K; ++k) {
                        int eid = h_topk_ids[k];
                        if (eid < 0 || !tp_plan.owns_expert(eid)) continue;
                        float wt = h_topk_wts[k];
                        int pdev = 0;
                        const uint8_t* ptr = nullptr;
                        ErgoExpertQuant eq = ErgoExpertQuant::MXFP4;
                        if (num_peer_gpus > 0 && tier_pool.is_peer_vram_expert(lw.moe_layer_idx, eid, pdev, ptr, eq) &&
                            pdev >= 1 && pdev <= num_peer_gpus) {
                            int pi = pdev - 1;
                            peer_jobs[pi][n_peer_jobs[pi]++] = ExpertJob{eid, wt, ptr, eq, true};
                            if (do_prof) ++prof_vram1;
                        } else if (n_cpu < dyn_cpu_cap &&
                                   tier_pool.is_ram_only_expert(lw.moe_layer_idx, eid, ptr, eq) &&
                                   eq != ErgoExpertQuant::EXL3) {
                            cpu_jobs[n_cpu++] = ExpertJob{eid, wt, ptr, eq, false};
                            if (do_prof) ++prof_cpu;
                        } else if (num_peer_gpus > 0 && gpu1_ram_dma &&
                                   tier_pool.is_ram_only_expert(lw.moe_layer_idx, eid, ptr, eq) &&
                                   ((ram_dma_rr++) % (num_peer_gpus + 1)) != 0) {
                            int pi = (ram_dma_rr - 1) % num_peer_gpus;
                            peer_jobs[pi][n_peer_jobs[pi]++] = ExpertJob{eid, wt, ptr, eq, false};
                            if (do_prof) ++prof_dma1;
                        } else {
                            bool g0_vram = tier_pool.is_vram_resident(lw.moe_layer_idx, eid);
                            gpu0_jobs[n_gpu0++] = ExpertJob{eid, wt, nullptr, ErgoExpertQuant::MXFP4, g0_vram};
                            if (do_prof) {
                                if (g0_vram) ++prof_vram0;
                                else if (tier_pool.is_nvme_expert(lw.moe_layer_idx, eid)) ++prof_nvme;
                                else ++prof_dma0;
                            }
                        }
                    }

                    std::stable_sort(gpu0_jobs, gpu0_jobs + n_gpu0, [&](const ExpertJob& a, const ExpertJob& b) {
                        int ra = ErgoGpu0Schedule::tier_rank(a.is_vram, tier_pool.is_nvme_expert(lw.moe_layer_idx, a.eid));
                        int rb = ErgoGpu0Schedule::tier_rank(b.is_vram, tier_pool.is_nvme_expert(lw.moe_layer_idx, b.eid));
                        return ra < rb;
                    });

                    std::exception_ptr moe_local_err;
                    int first_ram = n_gpu0;
                    int first_nvme = n_gpu0;
                    constexpr int kDecodeNvmeAhead = 8;
                    for (int i = 0; i < n_gpu0; ++i) {
                        if (!gpu0_jobs[i].is_vram && !tier_pool.is_nvme_expert(lw.moe_layer_idx, gpu0_jobs[i].eid)) {
                            if (first_ram == n_gpu0) first_ram = i;
                        } else if (tier_pool.is_nvme_expert(lw.moe_layer_idx, gpu0_jobs[i].eid)) {
                            if (first_nvme == n_gpu0) first_nvme = i;
                            if (i - first_nvme < kDecodeNvmeAhead && !moe_local_err) {
                                try {
                                    tier_pool.prefetch_nvme_slot(lw.moe_layer_idx, gpu0_jobs[i].eid, i);
                                } catch (...) {
                                    moe_local_err = std::current_exception();
                                }
                            }
                        }
                    }
                    if (first_ram < first_nvme) {
                        tier_pool.prefetch_expert(lw.moe_layer_idx, gpu0_jobs[first_ram].eid, first_ram);
                    }

                    for (int pi = 0; pi < num_peer_gpus; ++pi) {
                        if (n_peer_jobs[pi] <= 0) continue;
                        std::stable_sort(peer_jobs[pi], peer_jobs[pi] + n_peer_jobs[pi],
                                         [](const ExpertJob& a, const ExpertJob& b) { return a.is_vram > b.is_vram; });
                        int first_pram = n_peer_jobs[pi];
                        for (int g = 0; g < n_peer_jobs[pi]; ++g) {
                            if (!peer_jobs[pi][g].is_vram) { first_pram = g; break; }
                        }
                        tier_pool.record_peer_execution(static_cast<uint64_t>(first_pram),
                                                        static_cast<uint64_t>(n_peer_jobs[pi] - first_pram));
                        auto& pg = peer_gpus[pi];
                        cudaSetDevice(pg.dev);
                        if (first_pram < n_peer_jobs[pi]) {
                            const auto l0 = tier_pool.layout_for(lw.moe_layer_idx, peer_jobs[pi][first_pram].eid);
                            cudaMemcpyAsync(pg.d_stage[0], peer_jobs[pi][first_pram].ptr, l0.total_bytes,
                                            cudaMemcpyHostToDevice, pg.dma_stream);
                            cudaEventRecord(pg.ev_dma[0], pg.dma_stream);
                        }
                        cudaMemsetAsync(pg.d_moe_accum, 0, (size_t)D * sizeof(float), pg.stream);
                        cudaMemcpyPeerAsync(pg.d_norm, pg.dev, d_norm, 0,
                                            (size_t)D * sizeof(__nv_bfloat16), pg.stream);
                        if (has_hadamard_experts) {
                            ergo_hadamard64_rows_bf16(pg.d_norm, pg.d_norm_h64, 1, D, pg.stream);
                        }
                        const float* peer_enorm_base = pg.d_layer_expert_norm[lw.moe_layer_idx];
                        for (int g = 0; g < n_peer_jobs[pi]; ++g) {
                            const auto layout = tier_pool.layout_for(lw.moe_layer_idx, peer_jobs[pi][g].eid);
                            const uint8_t* blob_ptr = peer_jobs[pi][g].ptr;
                            int cur_s = -1;
                            if (!peer_jobs[pi][g].is_vram) {
                                int ri = g - first_pram;
                                cur_s = ri & 1;
                                if (g + 1 < n_peer_jobs[pi]) {
                                    int nxt_s = cur_s ^ 1;
                                    if (ri >= 1) cudaStreamWaitEvent(pg.dma_stream, pg.ev_comp[nxt_s], 0);
                                    const auto ln = tier_pool.layout_for(lw.moe_layer_idx, peer_jobs[pi][g + 1].eid);
                                    cudaMemcpyAsync(pg.d_stage[nxt_s], peer_jobs[pi][g + 1].ptr, ln.total_bytes,
                                                    cudaMemcpyHostToDevice, pg.dma_stream);
                                    cudaEventRecord(pg.ev_dma[nxt_s], pg.dma_stream);
                                }
                                cudaStreamWaitEvent(pg.stream, pg.ev_dma[cur_s], 0);
                                blob_ptr = pg.d_stage[cur_s];
                            }
                            if (layout.quant == ErgoExpertQuant::EXL3) {
                                run_exl3_expert_single(pg.d_norm, blob_ptr, layout, pg.d_exl3_xh, pg.d_inter, pg.d_out, pg.stream);
                            } else {
                                const bool h64 = ergo_expert_is_hadamard(layout.quant);
                                ergo_moe_expert_up_relu2(h64 ? pg.d_norm_h64 : pg.d_norm, blob_ptr, layout, pg.d_inter, pg.stream);
                                if (h64) ergo_hadamard64_rows_f32(pg.d_inter, pg.d_inter, 1, cfg.moe_intermediate_size, pg.stream);
                                ergo_moe_expert_down(pg.d_inter, blob_ptr, layout, pg.d_out, pg.stream);
                            }
                            if (cur_s >= 0) cudaEventRecord(pg.ev_comp[cur_s], pg.stream);
                            ergo_expert_output_rmsnorm_accum(
                                pg.d_out, peer_enorm_base + (int64_t)peer_jobs[pi][g].eid * D,
                                peer_jobs[pi][g].wt, pg.d_moe_accum, D, cfg.rms_norm_eps, pg.stream);
                        }
                        cudaMemcpyPeerAsync(pg.d_out_on_0, 0, pg.d_moe_accum, pg.dev,
                                            (size_t)D * sizeof(float), pg.stream);
                        cudaEventRecord(pg.ev_done, pg.stream);
                    }
                    if (num_peer_gpus > 0) cudaSetDevice(0);

                    double t_shmlp0 = do_prof ? now_ms() : 0.0;
                    cudaMemsetAsync(d_moe_accum, 0, (size_t)D * sizeof(float), stream);
                    linear_proj(1, d_norm, lw.shared_up, d_shared_inter);
                    ergo_relu2_inplace(d_shared_inter, (int64_t)tp_plan.shared_inter_local, stream);
                    linear_proj(1, d_shared_inter, lw.shared_down, d_attn_out);
                    if (tp_size > 1) {
                        tp_comm.allreduce_bf16_sum(d_attn_out, (size_t)D, stream);
                    }
                    double t_g0e0 = 0.0;
                    if (do_prof) { cudaStreamSynchronize(stream); t_g0e0 = now_ms(); prof_shmlp_ms += t_g0e0 - t_shmlp0; }

                    for (int i = 0; i < first_nvme; ++i) {
                        if (i >= first_ram && i + 1 < first_nvme) {
                            tier_pool.prefetch_expert(lw.moe_layer_idx, gpu0_jobs[i + 1].eid, i + 1);
                        }
                        auto acq = tier_pool.acquire_prefetched(lw.moe_layer_idx, gpu0_jobs[i].eid, i, stream);
                        const auto layout = tier_pool.layout_for_expert(acq.quant, acq.up_bpb, acq.down_bpb);
                        if (layout.quant == ErgoExpertQuant::EXL3) {
                            run_exl3_expert_single(d_norm, acq.ptr, layout, d_exl3_xh, d_expert_inter, d_expert_out, stream);
                        } else {
                            const bool h64 = ergo_expert_is_hadamard(layout.quant);
                            ergo_moe_expert_up_relu2(h64 ? d_norm_h64 : d_norm, acq.ptr, layout, d_expert_inter, stream);
                            if (h64) ergo_hadamard64_rows_f32(d_expert_inter, d_expert_inter, 1, cfg.moe_intermediate_size, stream);
                            ergo_moe_expert_down(d_expert_inter, acq.ptr, layout, d_expert_out, stream);
                        }
                        tier_pool.release_stage(acq.stage_buf, stream);
                        const float* e_norm = lw.expert_out_norm + (int64_t)tp_plan.local_expert_index(gpu0_jobs[i].eid) * D;
                        ergo_expert_output_rmsnorm_accum(d_expert_out, e_norm, gpu0_jobs[i].wt, d_moe_accum, D, cfg.rms_norm_eps, stream);
                    }

                    if (n_cpu > 0) {
                        tier_pool.record_cpu_execution(static_cast<uint64_t>(n_cpu));
                        double t_cpu0 = do_prof ? now_ms() : 0.0;
                        for (int d = 0; d < D; ++d) {
                            h_norm_f32[d] = __bfloat162float(h_norm_bf16_pinned[d]);
                        }
                        for (int c = 0; c < n_cpu; ++c) {
                            const auto& layout = tier_pool.layout_for(cpu_jobs[c].q);
                            float* out_dst = h_cpu_out_pinned + (size_t)c * D;
                            cpu_pool.run_expert(h_norm_f32.data(), cpu_jobs[c].ptr, layout, h_cpu_inter.data(), out_dst);
                        }
                        if (do_prof) prof_cpu_ms += now_ms() - t_cpu0;
                        cudaMemcpyAsync(d_cpu_out, h_cpu_out_pinned, (size_t)n_cpu * D * sizeof(float), cudaMemcpyHostToDevice, stream);
                        for (int c = 0; c < n_cpu; ++c) {
                            const float* e_norm = lw.expert_out_norm + (int64_t)tp_plan.local_expert_index(cpu_jobs[c].eid) * D;
                            ergo_expert_output_rmsnorm_accum(d_cpu_out + (size_t)c * D, e_norm, cpu_jobs[c].wt, d_moe_accum, D, cfg.rms_norm_eps, stream);
                        }
                    }

                    if (!moe_local_err) {
                        try {
                            for (int i = first_nvme; i < n_gpu0; ++i) {
                                auto acq = tier_pool.acquire_prefetched(lw.moe_layer_idx, gpu0_jobs[i].eid, i, stream);
                                const auto layout = tier_pool.layout_for_expert(acq.quant, acq.up_bpb, acq.down_bpb);
                                if (layout.quant == ErgoExpertQuant::EXL3) {
                                    run_exl3_expert_single(d_norm, acq.ptr, layout, d_exl3_xh, d_expert_inter, d_expert_out, stream);
                                } else {
                                    const bool h64 = ergo_expert_is_hadamard(layout.quant);
                                    ergo_moe_expert_up_relu2(h64 ? d_norm_h64 : d_norm, acq.ptr, layout, d_expert_inter, stream);
                                    if (h64) ergo_hadamard64_rows_f32(d_expert_inter, d_expert_inter, 1, cfg.moe_intermediate_size, stream);
                                    ergo_moe_expert_down(d_expert_inter, acq.ptr, layout, d_expert_out, stream);
                                }
                                tier_pool.release_stage(acq.stage_buf, stream);
                                if (i + kDecodeNvmeAhead < n_gpu0) {
                                    tier_pool.prefetch_nvme_slot(lw.moe_layer_idx, gpu0_jobs[i + kDecodeNvmeAhead].eid,
                                                                 i + kDecodeNvmeAhead);
                                }
                                const float* e_norm = lw.expert_out_norm + (int64_t)tp_plan.local_expert_index(gpu0_jobs[i].eid) * D;
                                ergo_expert_output_rmsnorm_accum(d_expert_out, e_norm, gpu0_jobs[i].wt, d_moe_accum, D, cfg.rms_norm_eps, stream);
                            }
                        } catch (...) {
                            moe_local_err = std::current_exception();
                        }
                    }

                    if (tp_size > 1 && tp_any_nvme && tp_decode_layer_sync) {
                        const bool all_ok = tp_comm.ctrl.sync_step_status(tp_size, tp_rank, moe_local_err == nullptr);
                        if (!all_ok) {
                            tp_comm.abort();
                            if (moe_local_err) std::rethrow_exception(moe_local_err);
                            throw std::runtime_error("Ergo TP peer failed during decode MoE before allreduce (rank " +
                                                     std::to_string(tp_rank) + ")");
                        }
                    } else if (moe_local_err) {
                        if (tp_size > 1) tp_comm.abort();
                        std::rethrow_exception(moe_local_err);
                    }

                    double t_pw0 = 0.0;
                    if (do_prof) { cudaStreamSynchronize(stream); t_pw0 = now_ms(); prof_g0exp_ms += t_pw0 - t_g0e0; }
                    for (int pi = 0; pi < num_peer_gpus; ++pi) {
                        if (n_peer_jobs[pi] <= 0) continue;
                        auto& pg = peer_gpus[pi];
                        cudaStreamWaitEvent(stream, pg.ev_done, 0);
                        ergo_add_f32_inplace(d_moe_accum, pg.d_out_on_0, D, stream);
                    }
                    if (tp_size > 1) {
                        tp_comm.allreduce_f32_sum(d_moe_accum, (size_t)D, stream);
                    }
                    if (do_prof) { cudaStreamSynchronize(stream); prof_pwait_ms += now_ms() - t_pw0; }

                    ergo_bf16_output_rmsnorm_accum(
                        d_attn_out,
                        lw.shared_out_norm,
                        1.0f,
                        d_moe_accum,
                        D, cfg.rms_norm_eps, stream);
                    ergo_f32_to_bf16(d_moe_accum, d_proj_out, D, stream);
                    if (do_prof) {
                        cudaStreamSynchronize(stream);
                        prof_moe_ms += now_ms() - t_moe0;
                    }
                } else {
                    cudaMemsetAsync(d_moe_accum, 0, (size_t)cur_T * D * sizeof(float), stream);
                    std::vector<std::vector<std::pair<int, float>>> groups(cfg.num_experts);
                    std::vector<int> active_eids;
                    active_eids.reserve(cur_T * K);
                    for (int t = 0; t < cur_T; ++t) {
                        for (int k = 0; k < K; ++k) {
                            int eid = h_topk_ids[t * K + k];
                            if (eid < 0 || !tp_plan.owns_expert(eid)) continue;
                            float wt = h_topk_wts[t * K + k];
                            if (groups[eid].empty()) active_eids.push_back(eid);
                            groups[eid].push_back({t, wt});
                        }
                    }

                    std::exception_ptr prefill_moe_err;
                    if (cur_T <= max_verify_t && (num_peer_gpus > 0 || cpu_drain_max_experts > 0)) {
                        struct BatchItem { int eid; int t; float wt; };
                        std::vector<int> peer_eids[kMaxPeerGpus];
                        std::vector<BatchItem> peer_items[kMaxPeerGpus];
                        std::vector<const uint8_t*> peer_ptrs[kMaxPeerGpus];
                        std::vector<ErgoExpertQuant> peer_qs[kMaxPeerGpus];
                        std::vector<int> cpu_eids;
                        std::vector<BatchItem> cpu_items;
                        std::vector<int> g0_eids;
                        std::vector<const uint8_t*> cpu_ptrs;
                        std::vector<ErgoExpertQuant> cpu_qs;

                        int ram_seen = 0;
                        for (int eid : active_eids) {
                            int pdev = 0;
                            const uint8_t* ptr = nullptr;
                            ErgoExpertQuant eq = ErgoExpertQuant::MXFP4;
                            if (num_peer_gpus > 0 && tier_pool.is_peer_vram_expert(lw.moe_layer_idx, eid, pdev, ptr, eq) &&
                                pdev >= 1 && pdev <= num_peer_gpus &&
                                (int)(peer_items[pdev - 1].size() + groups[eid].size()) <= max_batch_g1_out) {
                                int pi = pdev - 1;
                                peer_eids[pi].push_back(eid);
                                peer_ptrs[pi].push_back(ptr);
                                peer_qs[pi].push_back(eq);
                                for (const auto& tw : groups[eid]) peer_items[pi].push_back({eid, tw.first, tw.second});
                                if (do_prof) ++prof_vram1;
                            } else if (cpu_drain_max_experts > 0 &&
                                       tier_pool.is_ram_only_expert(lw.moe_layer_idx, eid, ptr, eq) &&
                                       eq != ErgoExpertQuant::EXL3 &&
                                       ((ram_seen++ & 1) == 0) &&
                                       (int)(cpu_items.size() + groups[eid].size()) <= max_batch_cpu_out) {
                                cpu_eids.push_back(eid);
                                cpu_ptrs.push_back(ptr);
                                cpu_qs.push_back(eq);
                                for (const auto& tw : groups[eid]) cpu_items.push_back({eid, tw.first, tw.second});
                                if (do_prof) ++prof_cpu;
                            } else {
                                g0_eids.push_back(eid);
                                if (do_prof) {
                                    if (tier_pool.is_vram_resident(lw.moe_layer_idx, eid)) ++prof_vram0;
                                    else if (tier_pool.is_nvme_expert(lw.moe_layer_idx, eid)) ++prof_nvme;
                                    else ++prof_dma0;
                                }
                            }
                        }

                        for (int pi = 0; pi < num_peer_gpus; ++pi) {
                            if (peer_items[pi].empty()) continue;
                            tier_pool.record_peer_execution(static_cast<uint64_t>(peer_eids[pi].size()), 0);
                            auto& pg = peer_gpus[pi];
                            cudaSetDevice(pg.dev);
                            cudaMemcpyPeerAsync(pg.d_norm, pg.dev, d_norm, 0,
                                                (size_t)cur_T * D * sizeof(__nv_bfloat16), pg.stream);
                            if (has_hadamard_experts) {
                                ergo_hadamard64_rows_bf16(pg.d_norm, pg.d_norm_h64, cur_T, D, pg.stream);
                            }
                            int out_idx = 0;
                            for (size_t gi = 0; gi < peer_eids[pi].size(); ++gi) {
                                int eid = peer_eids[pi][gi];
                                const auto layout = tier_pool.layout_for(lw.moe_layer_idx, eid);
                                const auto& grp = groups[eid];
                                ErgoBatchRows br{};
                                br.m = (int)grp.size();
                                for (int m = 0; m < br.m; ++m) br.idx[m] = grp[m].first;
                                if (layout.quant == ErgoExpertQuant::EXL3) {
                                    run_exl3_expert_batch_small(
                                        pg.d_norm, br, D, peer_ptrs[pi][gi], layout,
                                        pg.d_exl3_xh, pg.d_inter, pg.d_out + (size_t)out_idx * D, pg.stream);
                                } else {
                                    const bool h64 = ergo_expert_is_hadamard(layout.quant);
                                    ergo_moe_expert_up_relu2_batch(
                                        h64 ? pg.d_norm_h64 : pg.d_norm, br, D, peer_ptrs[pi][gi], layout, pg.d_inter, pg.stream);
                                    if (h64) ergo_hadamard64_rows_f32(pg.d_inter, pg.d_inter, br.m, cfg.moe_intermediate_size, pg.stream);
                                    ergo_moe_expert_down_batch(
                                        pg.d_inter, br.m, peer_ptrs[pi][gi], layout, pg.d_out + (size_t)out_idx * D, pg.stream);
                                }
                                out_idx += br.m;
                            }
                            cudaMemcpyPeerAsync(pg.d_out_on_0, 0, pg.d_out, pg.dev,
                                                (size_t)peer_items[pi].size() * D * sizeof(float), pg.stream);
                            cudaEventRecord(pg.ev_done, pg.stream);
                        }
                        if (num_peer_gpus > 0) cudaSetDevice(0);

                        const int n_g0 = (int)g0_eids.size();
                        if (n_g0 > 0) tier_pool.prefetch_expert(lw.moe_layer_idx, g0_eids[0], 0);
                        for (int i = 0; i < n_g0; ++i) {
                            if (i + 1 < n_g0) tier_pool.prefetch_expert(lw.moe_layer_idx, g0_eids[i + 1], i + 1);
                            int eid = g0_eids[i];
                            const float* e_norm = lw.expert_out_norm + (int64_t)tp_plan.local_expert_index(eid) * D;
                            auto acq = tier_pool.acquire_prefetched(lw.moe_layer_idx, eid, i, stream);
                            const auto layout = tier_pool.layout_for_expert(acq.quant, acq.up_bpb, acq.down_bpb);
                            const auto& grp = groups[eid];
                            ErgoBatchRows br{};
                            br.m = (int)grp.size();
                            for (int m = 0; m < br.m; ++m) br.idx[m] = grp[m].first;
                            if (layout.quant == ErgoExpertQuant::EXL3) {
                                run_exl3_expert_batch_small(
                                    d_norm, br, D, acq.ptr, layout,
                                    d_exl3_xh, d_expert_inter, d_expert_out, stream);
                            } else {
                                const bool h64 = ergo_expert_is_hadamard(layout.quant);
                                ergo_moe_expert_up_relu2_batch(
                                    h64 ? d_norm_h64 : d_norm, br, D, acq.ptr, layout, d_expert_inter, stream);
                                if (h64) ergo_hadamard64_rows_f32(d_expert_inter, d_expert_inter, br.m, cfg.moe_intermediate_size, stream);
                                ergo_moe_expert_down_batch(
                                    d_expert_inter, br.m, acq.ptr, layout, d_expert_out, stream);
                            }
                            for (int m = 0; m < br.m; ++m) {
                                ergo_expert_output_rmsnorm_accum(
                                    d_expert_out + (size_t)m * D, e_norm, grp[m].second,
                                    d_moe_accum + (int64_t)grp[m].first * D, D, cfg.rms_norm_eps, stream);
                            }
                            tier_pool.release_stage(acq.stage_buf, stream);
                        }

                        if (!cpu_items.empty()) {
                            double t_cpu0 = do_prof ? now_ms() : 0.0;
                            for (int i = 0; i < cur_T * D; ++i) {
                                h_norm_f32[i] = __bfloat162float(h_norm_bf16_pinned[i]);
                            }
                            int out_idx = 0;
                            for (size_t ci = 0; ci < cpu_eids.size(); ++ci) {
                                int eid = cpu_eids[ci];
                                const auto& layout = tier_pool.layout_for(cpu_qs[ci]);
                                const auto& grp = groups[eid];
                                const int M = (int)grp.size();
                                const float* x_ptrs[8];
                                for (int m = 0; m < M; ++m) {
                                    x_ptrs[m] = h_norm_f32.data() + (size_t)grp[m].first * D;
                                }
                                cpu_pool.run_expert_batch(
                                    x_ptrs, M, cpu_ptrs[ci], layout,
                                    h_cpu_inter.data(),
                                    h_cpu_out_pinned + (size_t)out_idx * D);
                                out_idx += M;
                            }
                            tier_pool.record_cpu_execution(static_cast<uint64_t>(cpu_eids.size()));
                            if (do_prof) prof_cpu_ms += now_ms() - t_cpu0;
                            cudaMemcpyAsync(d_cpu_out, h_cpu_out_pinned,
                                            (size_t)cpu_items.size() * D * sizeof(float), cudaMemcpyHostToDevice, stream);
                            for (size_t ci = 0; ci < cpu_items.size(); ++ci) {
                                const auto& it = cpu_items[ci];
                                const float* e_norm = lw.expert_out_norm + (int64_t)tp_plan.local_expert_index(it.eid) * D;
                                ergo_expert_output_rmsnorm_accum(
                                    d_cpu_out + ci * D, e_norm, it.wt,
                                    d_moe_accum + (int64_t)it.t * D, D, cfg.rms_norm_eps, stream);
                            }
                        }

                        for (int pi = 0; pi < num_peer_gpus; ++pi) {
                            if (peer_items[pi].empty()) continue;
                            auto& pg = peer_gpus[pi];
                            cudaStreamWaitEvent(stream, pg.ev_done, 0);
                            for (size_t gi = 0; gi < peer_items[pi].size(); ++gi) {
                                const auto& it = peer_items[pi][gi];
                                const float* e_norm = lw.expert_out_norm + (int64_t)tp_plan.local_expert_index(it.eid) * D;
                                ergo_expert_output_rmsnorm_accum(
                                    pg.d_out_on_0 + gi * D, e_norm, it.wt,
                                    d_moe_accum + (int64_t)it.t * D, D, cfg.rms_norm_eps, stream);
                            }
                        }
                    } else {
                        std::vector<int> peer_eids[kMaxPeerGpus], peer_ram_eids[kMaxPeerGpus];
                        std::vector<const uint8_t*> peer_ptrs[kMaxPeerGpus], peer_ram_hptrs[kMaxPeerGpus];
                        std::vector<ErgoExpertQuant> peer_qs[kMaxPeerGpus], peer_ram_qs[kMaxPeerGpus];
                        std::vector<int> g0_eids, ram_eids;
                        std::vector<const uint8_t*> ram_hptrs;
                        std::vector<ErgoExpertQuant> ram_qs;
                        g0_eids.reserve(active_eids.size());
                        ram_eids.reserve(active_eids.size());
                        for (int eid : active_eids) {
                            int pdev = 0;
                            const uint8_t* gp = nullptr;
                            ErgoExpertQuant gq = ErgoExpertQuant::MXFP4;
                            if (num_peer_gpus > 0 && tier_pool.is_peer_vram_expert(lw.moe_layer_idx, eid, pdev, gp, gq) &&
                                pdev >= 1 && pdev <= num_peer_gpus) {
                                int pi = pdev - 1;
                                peer_eids[pi].push_back(eid);
                                peer_ptrs[pi].push_back(gp);
                                peer_qs[pi].push_back(gq);
                            } else if (num_peer_gpus > 0 && tier_pool.is_ram_only_expert(lw.moe_layer_idx, eid, gp, gq)) {
                                ram_eids.push_back(eid);
                                ram_hptrs.push_back(gp);
                                ram_qs.push_back(gq);
                            } else {
                                g0_eids.push_back(eid);
                            }
                        }
                        const int total_gpus = num_peer_gpus + 1;
                        for (size_t ri = 0; ri < ram_eids.size(); ++ri) {
                            int target = (int)(ri % (size_t)total_gpus);
                            if (target == 0) {
                                g0_eids.push_back(ram_eids[ri]);
                            } else {
                                int pi = target - 1;
                                peer_ram_eids[pi].push_back(ram_eids[ri]);
                                peer_ram_hptrs[pi].push_back(ram_hptrs[ri]);
                                peer_ram_qs[pi].push_back(ram_qs[ri]);
                            }
                        }
                        std::stable_sort(g0_eids.begin(), g0_eids.end(), [&](int a, int b) {
                            int ra = ErgoGpu0Schedule::tier_rank(
                                tier_pool.is_vram_resident(lw.moe_layer_idx, a),
                                tier_pool.is_nvme_expert(lw.moe_layer_idx, a));
                            int rb = ErgoGpu0Schedule::tier_rank(
                                tier_pool.is_vram_resident(lw.moe_layer_idx, b),
                                tier_pool.is_nvme_expert(lw.moe_layer_idx, b));
                            return ra < rb;
                        });

                        std::vector<int> exp_pack_off(cfg.num_experts, 0);
                        int total_packed = 0;
                        auto pack_eids = [&](const std::vector<int>& vec) {
                            for (int eid : vec) {
                                exp_pack_off[eid] = total_packed;
                                for (const auto& tw : groups[eid]) {
                                    h_prefill_row_ids_pinned[total_packed] = tw.first;
                                    h_prefill_row_wts_pinned[total_packed] = tw.second;
                                    ++total_packed;
                                }
                            }
                        };
                        pack_eids(g0_eids);
                        for (int pi = 0; pi < num_peer_gpus; ++pi) {
                            pack_eids(peer_eids[pi]);
                            pack_eids(peer_ram_eids[pi]);
                        }
                        if (total_packed > 0) {
                            cudaMemcpyAsync(d_prefill_row_ids, h_prefill_row_ids_pinned,
                                            (size_t)total_packed * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                            cudaMemcpyAsync(d_prefill_row_wts, h_prefill_row_wts_pinned,
                                            (size_t)total_packed * sizeof(float), cudaMemcpyHostToDevice, stream);
                        }

                        const int I_moe = cfg.moe_intermediate_size;
                        const float gemm_alpha = 1.0f;
                        const float gemm_beta = 0.0f;
                        auto run_expert_batched = [&](cublasHandle_t handle, cudaStream_t st_exec,
                                                      const __nv_bfloat16* norm_buf, const __nv_bfloat16* norm_h64_buf,
                                                      const uint8_t* blob_ptr,
                                                      const ErgoExpertLayout& layout, __nv_bfloat16* w_scratch,
                                                      __nv_bfloat16* exp_x, __nv_bfloat16* exp_inter, float* exp_out,
                                                      float* gemv_inter, float* gemv_out, float* exl3_xh_buf,
                                                      const float* e_norm, const int32_t* d_rids, const float* d_rwts,
                                                      const std::vector<std::pair<int, float>>& grp, float* accum_buf) {
                            const int M = (int)grp.size();
                            if (layout.quant == ErgoExpertQuant::EXL3) {
                                const uint8_t* up_trellis = blob_ptr + layout.off_up_a;
                                const uint16_t* up_suh = reinterpret_cast<const uint16_t*>(blob_ptr + layout.off_up_sc);
                                const uint16_t* up_svh = reinterpret_cast<const uint16_t*>(blob_ptr + layout.off_up_b);
                                const uint8_t* dn_trellis = blob_ptr + layout.off_down_a;
                                const uint16_t* dn_suh = reinterpret_cast<const uint16_t*>(blob_ptr + layout.off_down_sc);
                                const uint16_t* dn_svh = reinterpret_cast<const uint16_t*>(blob_ptr + layout.off_down_b);
                                const int mma_max_m = std::min(8, max_verify_t);
                                if (M > mma_max_m) {
                                    ergo_gather_rows_bf16(norm_buf, d_rids, exp_x, M, D, st_exec);
                                    ergo_exl3_hadamard128_pre_bf16_to_bf16(exp_x, up_suh, exp_x, M, D, st_exec);
                                    ergo_exl3_dequant_inner_bf16(up_trellis, layout.up_bpb, I_moe, D, w_scratch, st_exec);
                                    cublasStatus_t st_up = cublasGemmEx(
                                        handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                        I_moe, M, D, &gemm_alpha,
                                        w_scratch, CUDA_R_16BF, D,
                                        exp_x, CUDA_R_16BF, D, &gemm_beta,
                                        exp_inter, CUDA_R_16BF, I_moe,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                                    if (st_up != CUBLAS_STATUS_SUCCESS) {
                                        throw std::runtime_error("EXL3 expert up cublasGemmEx failed (status=" +
                                                                 std::to_string((int)st_up) + ")");
                                    }
                                    ergo_exl3_hadamard128_post_svh_bf16(exp_inter, up_svh, M, I_moe, true, st_exec);

                                    ergo_exl3_hadamard128_pre_bf16_to_bf16(exp_inter, dn_suh, exp_inter, M, I_moe, st_exec);
                                    ergo_exl3_dequant_inner_bf16(dn_trellis, layout.down_bpb, D, I_moe, w_scratch, st_exec);
                                    cublasStatus_t st_dn = cublasGemmEx(
                                        handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                        D, M, I_moe, &gemm_alpha,
                                        w_scratch, CUDA_R_16BF, I_moe,
                                        exp_inter, CUDA_R_16BF, I_moe, &gemm_beta,
                                        exp_out, CUDA_R_32F, D,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                                    if (st_dn != CUBLAS_STATUS_SUCCESS) {
                                        throw std::runtime_error("EXL3 expert down cublasGemmEx failed (status=" +
                                                                 std::to_string((int)st_dn) + ")");
                                    }
                                    ergo_exl3_hadamard128_post_svh_f32(exp_out, dn_svh, M, D, st_exec);
                                    ergo_expert_batch_rmsnorm_accum(
                                        exp_out, e_norm, d_rids, d_rwts, accum_buf, M, D, cfg.rms_norm_eps, st_exec);
                                } else if (M == 1) {
                                    run_exl3_expert_single(
                                        norm_buf + (int64_t)grp[0].first * D, blob_ptr, layout,
                                        exl3_xh_buf, gemv_inter, gemv_out, st_exec);
                                    ergo_expert_output_rmsnorm_accum(
                                        gemv_out, e_norm, grp[0].second, accum_buf + (int64_t)grp[0].first * D, D, cfg.rms_norm_eps, st_exec);
                                } else {
                                    if (!ergo_exl3_expert_fused_mma(
                                            norm_buf, d_rids,
                                            up_trellis, up_suh, up_svh, layout.up_bpb,
                                            dn_trellis, dn_suh, dn_svh, layout.down_bpb,
                                            exl3_xh_buf, gemv_out, M, I_moe, D, st_exec)) {
                                        ergo_gather_rows_bf16(norm_buf, d_rids, exp_x, M, D, st_exec);
                                        ergo_exl3_gemv_bf16_in(
                                            exp_x, up_trellis, up_suh, up_svh,
                                            exl3_xh_buf, gemv_inter, nullptr, M, I_moe, D,
                                            layout.up_bpb, true, st_exec);
                                        ergo_exl3_gemv_f32_in(
                                            gemv_inter, dn_trellis, dn_suh, dn_svh,
                                            exl3_xh_buf, gemv_out, M, D, I_moe,
                                            layout.down_bpb, false, st_exec);
                                    }
                                    ergo_expert_batch_rmsnorm_accum(
                                        gemv_out, e_norm, d_rids, d_rwts, accum_buf, M, D, cfg.rms_norm_eps, st_exec);
                                }
                                return;
                            }
                            const bool h64 = ergo_expert_is_hadamard(layout.quant);
                            if (M >= 4) {
                                ergo_gather_rows_bf16(norm_buf, d_rids, exp_x, M, D, st_exec);
                                if (h64) ergo_hadamard64_rows_bf16(exp_x, exp_x, M, D, st_exec);
                                ergo_moe_expert_dequant_bf16(blob_ptr, layout, false, w_scratch, st_exec);
                                cublasGemmEx(
                                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                    I_moe, M, D, &gemm_alpha,
                                    w_scratch, CUDA_R_16BF, D,
                                    exp_x, CUDA_R_16BF, D, &gemm_beta,
                                    exp_inter, CUDA_R_16BF, I_moe,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                                ergo_relu2_inplace(exp_inter, (int64_t)M * I_moe, st_exec);
                                if (h64) ergo_hadamard64_rows_bf16(exp_inter, exp_inter, M, I_moe, st_exec);
                                ergo_moe_expert_dequant_bf16(blob_ptr, layout, true, w_scratch, st_exec);
                                cublasGemmEx(
                                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                    D, M, I_moe, &gemm_alpha,
                                    w_scratch, CUDA_R_16BF, I_moe,
                                    exp_inter, CUDA_R_16BF, I_moe, &gemm_beta,
                                    exp_out, CUDA_R_32F, D,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                                ergo_expert_batch_rmsnorm_accum(
                                    exp_out, e_norm, d_rids, d_rwts, accum_buf, M, D, cfg.rms_norm_eps, st_exec);
                            } else {
                                const __nv_bfloat16* x_src = h64 ? norm_h64_buf : norm_buf;
                                for (const auto& tw : grp) {
                                    ergo_moe_expert_up_relu2(x_src + (int64_t)tw.first * D, blob_ptr, layout, gemv_inter, st_exec);
                                    if (h64) ergo_hadamard64_rows_f32(gemv_inter, gemv_inter, 1, I_moe, st_exec);
                                    ergo_moe_expert_down(gemv_inter, blob_ptr, layout, gemv_out, st_exec);
                                    ergo_expert_output_rmsnorm_accum(
                                        gemv_out, e_norm, tw.second, accum_buf + (int64_t)tw.first * D, D, cfg.rms_norm_eps, st_exec);
                                }
                            }
                        };

                        bool any_peer_work = false;
                        for (int pi = 0; pi < num_peer_gpus; ++pi) {
                            if (!peer_eids[pi].empty() || !peer_ram_eids[pi].empty()) {
                                any_peer_work = true;
                                break;
                            }
                        }
                        if (any_peer_work) {
                            cudaEventRecord(ev_norm_ready_g0, stream);
                            for (int pi = 0; pi < num_peer_gpus; ++pi) {
                                if (peer_eids[pi].empty() && peer_ram_eids[pi].empty()) continue;
                                tier_pool.record_peer_execution(static_cast<uint64_t>(peer_eids[pi].size()),
                                                                static_cast<uint64_t>(peer_ram_eids[pi].size()));
                                auto& pg = peer_gpus[pi];
                                cudaSetDevice(pg.dev);
                                cudaStreamWaitEvent(pg.stream, ev_norm_ready_g0, 0);
                                cudaMemcpyPeerAsync(pg.d_norm, pg.dev, d_norm, 0,
                                                    (size_t)cur_T * D * sizeof(__nv_bfloat16), pg.stream);
                                if (has_hadamard_experts) {
                                    ergo_hadamard64_rows_bf16(pg.d_norm, pg.d_norm_h64, cur_T, D, pg.stream);
                                }
                                const float* peer_enorm_pf = pg.d_layer_expert_norm[lw.moe_layer_idx];
                                if (total_packed > 0) {
                                    cudaMemcpyAsync(pg.d_prefill_row_ids, h_prefill_row_ids_pinned,
                                                    (size_t)total_packed * sizeof(int32_t), cudaMemcpyHostToDevice, pg.stream);
                                    cudaMemcpyAsync(pg.d_prefill_row_wts, h_prefill_row_wts_pinned,
                                                    (size_t)total_packed * sizeof(float), cudaMemcpyHostToDevice, pg.stream);
                                }
                                cudaMemsetAsync(pg.d_moe_accum, 0, (size_t)cur_T * D * sizeof(float), pg.stream);
                                if (!peer_ram_eids[pi].empty()) {
                                    const auto l0 = tier_pool.layout_for(lw.moe_layer_idx, peer_ram_eids[pi][0]);
                                    cudaMemcpyAsync(pg.d_stage[0], peer_ram_hptrs[pi][0], l0.total_bytes,
                                                    cudaMemcpyHostToDevice, pg.dma_stream);
                                    cudaEventRecord(pg.ev_dma[0], pg.dma_stream);
                                }
                                for (size_t gi = 0; gi < peer_eids[pi].size(); ++gi) {
                                    int eid = peer_eids[pi][gi];
                                    const auto layout = tier_pool.layout_for(lw.moe_layer_idx, eid);
                                    int poff = exp_pack_off[eid];
                                    run_expert_batched(
                                        pg.cublas, pg.stream, pg.d_norm, pg.d_norm_h64, peer_ptrs[pi][gi], layout,
                                        pg.d_expert_w_bf16, pg.d_prefill_exp_x, pg.d_prefill_exp_inter, pg.d_prefill_exp_out,
                                        pg.d_inter, pg.d_out, pg.d_exl3_xh, peer_enorm_pf + (int64_t)eid * D,
                                        pg.d_prefill_row_ids + poff, pg.d_prefill_row_wts + poff,
                                        groups[eid], pg.d_moe_accum);
                                }
                                for (size_t ri = 0; ri < peer_ram_eids[pi].size(); ++ri) {
                                    int cur_s = (int)(ri & 1u);
                                    if (ri + 1 < peer_ram_eids[pi].size()) {
                                        int nxt_s = (int)((ri + 1) & 1u);
                                        if (ri >= 1) cudaStreamWaitEvent(pg.dma_stream, pg.ev_comp[nxt_s], 0);
                                        const auto ln = tier_pool.layout_for(lw.moe_layer_idx, peer_ram_eids[pi][ri + 1]);
                                        cudaMemcpyAsync(pg.d_stage[nxt_s], peer_ram_hptrs[pi][ri + 1], ln.total_bytes,
                                                        cudaMemcpyHostToDevice, pg.dma_stream);
                                        cudaEventRecord(pg.ev_dma[nxt_s], pg.dma_stream);
                                    }
                                    cudaStreamWaitEvent(pg.stream, pg.ev_dma[cur_s], 0);
                                    int eid = peer_ram_eids[pi][ri];
                                    const auto layout = tier_pool.layout_for(lw.moe_layer_idx, eid);
                                    int poff = exp_pack_off[eid];
                                    run_expert_batched(
                                        pg.cublas, pg.stream, pg.d_norm, pg.d_norm_h64, pg.d_stage[cur_s], layout,
                                        pg.d_expert_w_bf16, pg.d_prefill_exp_x, pg.d_prefill_exp_inter, pg.d_prefill_exp_out,
                                        pg.d_inter, pg.d_out, pg.d_exl3_xh, peer_enorm_pf + (int64_t)eid * D,
                                        pg.d_prefill_row_ids + poff, pg.d_prefill_row_wts + poff,
                                        groups[eid], pg.d_moe_accum);
                                    cudaEventRecord(pg.ev_comp[cur_s], pg.stream);
                                }
                                cudaMemcpyPeerAsync(pg.d_prefill_accum_on_0, 0, pg.d_moe_accum, pg.dev,
                                                    (size_t)cur_T * D * sizeof(float), pg.stream);
                                cudaEventRecord(pg.ev_done, pg.stream);
                            }
                            cudaSetDevice(0);
                        }

                        const int n_g0 = (int)g0_eids.size();
                        const int kNvmeSlots = ErgoTierPool::nvme_slot_count();
                        const bool allow_promote = (cur_T <= 16);
                        std::vector<int> nvme_eids;
                        nvme_eids.reserve(g0_eids.size());
                        for (int eid : g0_eids) {
                            if (tier_pool.is_nvme_expert(lw.moe_layer_idx, eid)) {
                                nvme_eids.push_back(eid);
                            }
                        }
                        const int n_nvme = (int)nvme_eids.size();
                        std::vector<int> next_nvme_eids;
                        if (cur_T >= 512 && lw.moe_layer_idx + 1 < cfg.num_moe_layers() && n_nvme > 0) {
                            next_nvme_eids.reserve((size_t)kNvmeSlots);
                            for (int e = 0; e < cfg.num_experts && (int)next_nvme_eids.size() < kNvmeSlots; ++e) {
                                if (tp_size > 1 && !tp_plan.owns_expert(e)) continue;
                                if (tier_pool.is_nvme_expert(lw.moe_layer_idx + 1, e)) {
                                    next_nvme_eids.push_back(e);
                                }
                            }
                        }
                        // Kick off up to kNvmeSlots cold NVMe reads IMMEDIATELY before running VRAM experts
                        // so cold NVMe I/O overlaps with all VRAM-resident expert compute in this layer.
                        for (int p = 0; p < std::min(n_nvme, kNvmeSlots); ++p) {
                            tier_pool.prefetch_nvme_slot(lw.moe_layer_idx, nvme_eids[p], p);
                        }
                        if (defer_shared_for_nvme_overlap) {
                            double t_sh_ov0 = do_prof ? now_ms() : 0.0;
                            linear_proj(cur_T, d_norm, lw.shared_up, d_shared_inter);
                            ergo_relu2_inplace(d_shared_inter, (int64_t)cur_T * tp_plan.shared_inter_local, stream);
                            linear_proj(cur_T, d_shared_inter, lw.shared_down, d_attn_out);
                            if (tp_size > 1) {
                                tp_comm.allreduce_bf16_sum(d_attn_out, (size_t)cur_T * D, stream);
                            }
                            if (do_prof) {
                                cudaStreamSynchronize(stream);
                                prof_shmlp_ms += now_ms() - t_sh_ov0;
                            }
                        }
                        if (n_g0 > 0 && !tier_pool.is_nvme_expert(lw.moe_layer_idx, g0_eids[0])) {
                            tier_pool.prefetch_expert(lw.moe_layer_idx, g0_eids[0], 0);
                        }
                        try {
                            int nvme_cursor = 0;
                            double t_vram0 = do_prof ? now_ms() : 0.0;
                            bool vram_timer_open = do_prof;
                            for (int i = 0; i < n_g0; ++i) {
                                if (i + 1 < n_g0 && !tier_pool.is_nvme_expert(lw.moe_layer_idx, g0_eids[i + 1])) {
                                    tier_pool.prefetch_expert(lw.moe_layer_idx, g0_eids[i + 1], i + 1);
                                }
                                int eid = g0_eids[i];
                                const bool is_nvme = tier_pool.is_nvme_expert(lw.moe_layer_idx, eid);
                                if (do_prof && is_nvme && vram_timer_open) {
                                    cudaStreamSynchronize(stream);
                                    prof_vram_comp_ms += now_ms() - t_vram0;
                                    vram_timer_open = false;
                                }
                                const int my_nvme_idx = is_nvme ? nvme_cursor++ : -1;
                                const int my_nvme_slot = (my_nvme_idx >= 0) ? (my_nvme_idx & (kNvmeSlots - 1)) : -1;
                                const float* e_norm = lw.expert_out_norm + (int64_t)tp_plan.local_expert_index(eid) * D;
                                double t_nw0 = (do_prof && is_nvme) ? now_ms() : 0.0;
                                auto acq = tier_pool.acquire_prefetched(
                                    lw.moe_layer_idx, eid, i, stream, allow_promote, my_nvme_slot);
                                if (do_prof && is_nvme) {
                                    cudaStreamSynchronize(stream);
                                    prof_nvme_wait_ms += now_ms() - t_nw0;
                                    ++prof_nvme;
                                    prof_nvme_m += (int)groups[eid].size();
                                } else if (do_prof) {
                                    ++prof_vram0;
                                    prof_vram_m += (int)groups[eid].size();
                                }
                                const auto layout = tier_pool.layout_for_expert(acq.quant, acq.up_bpb, acq.down_bpb);
                                int poff = exp_pack_off[eid];
                                double t_nc0 = (do_prof && is_nvme) ? now_ms() : 0.0;
                                run_expert_batched(
                                    cublas, stream, d_norm, d_norm_h64, acq.ptr, layout,
                                    d_fp8_dequant_scratch, d_prefill_exp_x, d_prefill_exp_inter, d_prefill_exp_out,
                                    d_expert_inter, d_expert_out, d_exl3_xh, e_norm,
                                    d_prefill_row_ids + poff, d_prefill_row_wts + poff,
                                    groups[eid], d_moe_accum);
                                tier_pool.release_stage(acq.stage_buf, stream);
                                if (my_nvme_idx >= 0) {
                                    if (my_nvme_idx + kNvmeSlots < n_nvme) {
                                        tier_pool.prefetch_nvme_slot(
                                            lw.moe_layer_idx, nvme_eids[my_nvme_idx + kNvmeSlots], my_nvme_slot);
                                    } else if (my_nvme_slot < (int)next_nvme_eids.size()) {
                                        tier_pool.prefetch_nvme_slot(
                                            lw.moe_layer_idx + 1, next_nvme_eids[my_nvme_slot], my_nvme_slot);
                                    }
                                }
                                if (do_prof && is_nvme) {
                                    cudaStreamSynchronize(stream);
                                    prof_nvme_comp_ms += now_ms() - t_nc0;
                                }
                            }
                            if (do_prof && vram_timer_open) {
                                cudaStreamSynchronize(stream);
                                prof_vram_comp_ms += now_ms() - t_vram0;
                            }
                        } catch (...) {
                            prefill_moe_err = std::current_exception();
                        }

                        for (int pi = 0; pi < num_peer_gpus; ++pi) {
                            if (peer_eids[pi].empty() && peer_ram_eids[pi].empty()) continue;
                            auto& pg = peer_gpus[pi];
                            cudaStreamWaitEvent(stream, pg.ev_done, 0);
                            ergo_add_f32_inplace(d_moe_accum, pg.d_prefill_accum_on_0, (int64_t)cur_T * D, stream);
                        }
                    }
                    double t_tcp0 = do_prof ? now_ms() : 0.0;
                    if (tp_size > 1 && tp_any_nvme && (cur_T > max_verify_t || tp_decode_layer_sync)) {
                        const bool all_ok = tp_comm.ctrl.sync_step_status(tp_size, tp_rank, prefill_moe_err == nullptr);
                        if (!all_ok) {
                            tp_comm.abort();
                            if (prefill_moe_err) std::rethrow_exception(prefill_moe_err);
                            throw std::runtime_error("Ergo TP peer failed during prefill MoE before allreduce (rank " +
                                                     std::to_string(tp_rank) + ")");
                        }
                    } else if (prefill_moe_err) {
                        if (tp_size > 1) tp_comm.abort();
                        std::rethrow_exception(prefill_moe_err);
                    }
                    if (do_prof) prof_tcp_sync_ms += now_ms() - t_tcp0;
                    double t_ar0 = do_prof ? now_ms() : 0.0;
                    if (tp_size > 1) {
                        tp_comm.allreduce_f32_sum(d_moe_accum, (size_t)cur_T * D, stream);
                        if (do_prof) {
                            cudaStreamSynchronize(stream);
                            prof_ar_ms += now_ms() - t_ar0;
                        }
                    }
                    ergo_bf16_output_rmsnorm_accum(
                        d_attn_out,
                        lw.shared_out_norm,
                        1.0f,
                        d_moe_accum,
                        D, cfg.rms_norm_eps, stream, cur_T);
                    ergo_f32_to_bf16(d_moe_accum, d_proj_out, (int64_t)cur_T * D, stream);
                    if (do_prof) {
                        cudaStreamSynchronize(stream);
                        prof_moe_ms += now_ms() - t_moe0;
                    }
                }
            }

            ergo_rmsnorm_f32w(d_proj_out, lw.post_ffn_norm, d_norm, cur_T, D, cfg.rms_norm_eps, stream);
            ergo_residual_scale_add(d_hidden, lw.post_ffn_res_scale, d_norm, d_hidden, cur_T, D, stream);
            if (dbg_layers && (l == 0 || l == 1 || l == 2 || l == 16 || l == 32 || l == 63)) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "L%d", l);
                dump_rms(buf);
            }

            if (dspark.loaded && d_aux_taps && offset == 0 && aux_write_offset >= 0 && aux_write_offset + cur_T <= aux_tap_stride) {
                static const int tap_offset = []() {
                    const char* ev = std::getenv("WARPGRID_ERGO_TAP_OFFSET");
                    return (ev && ev[0] != '\0') ? std::atoi(ev) : 0;
                }();
                for (size_t ti = 0; ti < dspark.target_layer_ids.size(); ++ti) {
                    if (dspark.target_layer_ids[ti] + tap_offset == l) {
                        cudaMemcpyAsync(
                            d_aux_taps + ((size_t)ti * aux_tap_stride + (size_t)aux_write_offset) * D,
                            d_hidden, (size_t)cur_T * D * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream);
                        break;
                    }
                }
            }
        }
        if (offset == 0) aux_tap_count = aux_write_offset + cur_T;
        offset += cur_T;
    }

    double t_lm0 = do_prof ? now_ms() : 0.0;
    if (all_logits && T <= max_verify_t) {
        ergo_rmsnorm_f32w(d_hidden, d_final_norm, d_norm, T, D, cfg.rms_norm_eps, stream);
        if (tp_size > 1) {
            linear_proj(T, d_norm, lm_head, d_verify_logits_local);
            tp_comm.allgather_bf16_rows(d_verify_logits_local, d_verify_logits, T, (size_t)tp_plan.vocab_local, stream);
        } else {
            linear_proj(T, d_norm, lm_head, d_verify_logits);
        }
    } else {
        int last_row = (T - 1) % max_chunk;
        ergo_rmsnorm_f32w(d_hidden + (int64_t)last_row * D, d_final_norm, d_norm, 1, D, cfg.rms_norm_eps, stream);
        if (tp_size > 1) {
            linear_proj(1, d_norm, lm_head, d_logits_local);
            tp_comm.allgather_bf16(d_logits_local, d_logits, (size_t)tp_plan.vocab_local, stream);
        } else {
            linear_proj(1, d_norm, lm_head, d_logits);
        }
    }
    if (do_prof) {
        cudaStreamSynchronize(stream);
        prof_lm_ms = now_ms() - t_lm0;
        ++prof_tok_count;
        if (T > 1 || (prof_tok_count % 4) == 1) {
            double wall = now_ms() - t_fwd0;
            double tot = prof_attn_ms + prof_shared_ms + prof_moe_ms + prof_lm_ms;
            std::fprintf(stderr,
                         "[ergo-prof tok=%d T=%d] wall=%.1fms sum=%.1fms (%.2f tok/s) | attn=%.1fms(qkv=%.1f kv=%.1f wo=%.1f) shared=%.1fms moe=%.1fms(vram=%.1f nvme_wait=%.1f nvme_comp=%.1f tcp=%.1f ar=%.1f g0=%.1f pwait=%.1f) lm=%.1fms | vram0=%d(m=%d) nvme=%d(m=%d)\n",
                         prof_tok_count, T, wall, tot, wall > 0.0 ? (1000.0 * T) / wall : 0.0,
                         prof_attn_ms, prof_wqkv_ms, prof_kv_ms, prof_wo_ms,
                         prof_shared_ms, prof_moe_ms,
                         prof_vram_comp_ms, prof_nvme_wait_ms, prof_nvme_comp_ms, prof_tcp_sync_ms, prof_ar_ms,
                         prof_g0exp_ms, prof_pwait_ms, prof_lm_ms,
                         prof_vram0, prof_vram_m, prof_nvme, prof_nvme_m);
            std::fflush(stderr);
        }
    }
    cudaError_t ferr = cudaGetLastError();
    if (ferr != cudaSuccess) {
        std::fprintf(stderr, "[warpgrid-ergo] CUDA error in forward_hidden: %s\n", cudaGetErrorString(ferr));
        std::fflush(stderr);
    }
    if (batch_slots && batch_positions) {
        for (int b = 0; b < T; ++b) {
            const int sb = batch_slots[b];
            if (sb >= 0 && sb < max_slots) {
                slot_pos[sb] = batch_positions[b] + 1;
            }
        }
    } else if (slot_id >= 0 && slot_id < max_slots) {
        slot_pos[slot_id] = start_pos + T;
    }
}

void* ErgoModel::hicache_host_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* ptr = nullptr;
    bool pinned = false;
    if (hicache_host_pinned) {
        if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) == cudaSuccess && ptr) {
            pinned = true;
        } else {
            cudaGetLastError();
            hicache_host_pinned = false;
        }
    }
    if (!ptr) {
        ptr = std::malloc(bytes);
        if (!ptr) {
            throw std::runtime_error("ErgoModel: host allocation failed for HiCache (" +
                                     std::to_string(bytes) + " bytes)");
        }
    }
    std::memset(ptr, 0, bytes);
    hicache_host_allocs.push_back(ptr);
    hicache_host_is_pinned.push_back(pinned);
    return ptr;
}

uint64_t ErgoModel::compute_ssd_fingerprint(const std::string& model_dir) const {
    Sha256Hasher sha;
    const char tag[] = "WG-ERGO-CUDA-HICACHE-V1";
    sha.update(tag, sizeof(tag) - 1);
    auto hash_i32 = [&](int32_t v) { sha.update(&v, sizeof(v)); };
    hash_i32(cfg.num_hidden_layers);
    hash_i32(cfg.hidden_size);
    hash_i32(cfg.num_attention_heads);
    hash_i32(cfg.num_key_value_heads);
    hash_i32(cfg.head_dim);
    hash_i32(cfg.global_attention_every_n_layers);
    hash_i32(cfg.local_attention_window);
    hash_i32(kv_fp8_global ? 1 : 0);
    hash_i32(tp_size);
    hash_i32(tp_rank);
    hash_i32(kKvBlockSize);
    hicache_hash_checkpoint_files(sha, model_dir);
    return sha.finalize_u64();
}

void ErgoModel::init_hicache_and_ssd(const std::string& model_dir, bool is_unified_mem) {
    hicache_unified_mem = is_unified_mem;
    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

    int prefix_cache_env = -1;
    if (const char* ev = std::getenv("WARPGRID_ERGO_PREFIX_CACHE")) {
        prefix_cache_env = std::atoi(ev);
    } else if (const char* ev = std::getenv("WARPGRID_PREFIX_CACHE")) {
        prefix_cache_env = std::atoi(ev);
    }
    bool prefix_gb_env_set = false;
    double prefix_gb_env = 0.0;
    if (const char* ev = std::getenv("WARPGRID_ERGO_PREFIX_GB")) {
        if (hicache_parse_nonneg_double(ev, prefix_gb_env)) prefix_gb_env_set = true;
    }
    int snapshots_env = -1;
    if (const char* ev = std::getenv("WARPGRID_ERGO_SNAPSHOTS")) {
        snapshots_env = std::max(0, std::atoi(ev));
    }

    const double eff_hicache_ram_gb = resolve_hicache_ram_gb_from_env(hicache_ram_gb, "WARPGRID_ERGO_HICACHE_RAM_GB");
    const double hicache_headroom_gb = resolve_hicache_headroom_gb_from_env("WARPGRID_ERGO_PRELOAD_HEADROOM_GB");
    bool mem_ok = false;
    const double host_avail_gib = read_host_mem_available_gib(&mem_ok);

    ErgoHiCacheRequest req{};
    req.cfg = cfg;
    req.tp_size = tp_size;
    req.tp_rank = tp_rank;
    req.max_slots = max_slots;
    req.max_seq_len = max_seq_len;
    req.kv_fp8_global = kv_fp8_global;
    req.unified_memory = is_unified_mem;
    req.vram_total_gib = static_cast<double>(vram_total) / kGiB;
    req.vram_free_gib = static_cast<double>(vram_free) / kGiB;
    req.host_mem_avail_gib = host_avail_gib;
    req.host_mem_known = mem_ok;
    req.requested_ram_gb = eff_hicache_ram_gb;
    req.os_headroom_gb = hicache_headroom_gb;
    req.ssd_cache_dir = ssd_cache_dir;
    req.ssd_cache_gb = ssd_cache_gb;
    req.prefix_cache_env = prefix_cache_env;
    req.prefix_gb_env_set = prefix_gb_env_set;
    req.prefix_gb_env = prefix_gb_env;
    req.snapshots_env = snapshots_env;

    hicache_plan = resolve_ergo_hicache_plan(req);

    bool local_ssd_ok = false;
    if (hicache_plan.ssd_enabled && !ssd_cache_dir.empty()) {
        const std::string rank_ssd_dir = ergo_namespace_ssd_cache_dir(ssd_cache_dir, tp_size, tp_rank);
        const uint64_t fp = compute_ssd_fingerprint(model_dir);
        ssd_cache.init(rank_ssd_dir, fp, ssd_cache_gb);
        local_ssd_ok = ssd_cache.enabled();
        if (!local_ssd_ok) {
            std::fprintf(stderr, "[warpgrid-ergo] NVMe SSD prefix cache failed to initialize at '%s'\n",
                         rank_ssd_dir.c_str());
        }
    }

    int32_t agreed_blocks = static_cast<int32_t>(hicache_plan.num_kv_blocks);
    int32_t agreed_snaps = static_cast<int32_t>(hicache_plan.num_snapshots);
    int32_t agreed_ssd = local_ssd_ok ? 1 : 0;
    if (tp_size > 1) {
        tp_comm.ctrl.sync_startup_int_min(tp_size, tp_rank, agreed_blocks, agreed_blocks);
        tp_comm.ctrl.sync_startup_int_min(tp_size, tp_rank, agreed_snaps, agreed_snaps);
        tp_comm.ctrl.sync_startup_int_min(tp_size, tp_rank, agreed_ssd, agreed_ssd);
    }
    ergo_apply_tp_hicache_agreement(hicache_plan, agreed_blocks, agreed_snaps, agreed_ssd != 0);

    num_kv_blocks = hicache_plan.num_kv_blocks;
    num_snapshots = hicache_plan.num_snapshots;
    hicache_host_backed = (hicache_plan.mode == ErgoHiCacheMode::Tier2HostRam);
    hicache_host_pinned = hicache_host_backed;

    snap_pos.assign(std::max(0, num_snapshots), 0);
    snap_ssd_tokens.assign(std::max(0, num_snapshots), {});
    snap_ssd_blocks.assign(std::max(0, num_snapshots), 0);
    snap_staged_payload.assign(std::max(0, num_snapshots), SsdKvPayload{});

    if (hicache_plan.mode == ErgoHiCacheMode::Tier1Vram ||
        hicache_plan.mode == ErgoHiCacheMode::Tier2HostRam) {
        const auto& g = hicache_plan.geom;
        const size_t g_pool_bytes = static_cast<size_t>(num_kv_blocks) * static_cast<size_t>(kKvBlockSize) *
                                    static_cast<size_t>(g.kv_dim_local) * g.global_elem_bytes;
        const size_t l_pool_bytes = static_cast<size_t>(num_snapshots) * static_cast<size_t>(g.local_window) *
                                    static_cast<size_t>(g.kv_dim_local) * 2u;
        auto alloc_pool = [&](size_t sz) -> uint8_t* {
            if (hicache_host_backed) {
                return static_cast<uint8_t*>(hicache_host_alloc(sz));
            }
            void* p = gpu_alloc(sz);
            cudaMemsetAsync(p, 0, sz, stream);
            return static_cast<uint8_t*>(p);
        };
        kv_pool_k.resize(global_layer_ids.size(), nullptr);
        kv_pool_v.resize(global_layer_ids.size(), nullptr);
        for (size_t gi = 0; gi < global_layer_ids.size(); ++gi) {
            kv_pool_k[gi] = alloc_pool(g_pool_bytes);
            kv_pool_v[gi] = alloc_pool(g_pool_bytes);
        }
        local_snap_k.resize(local_layer_ids.size(), nullptr);
        local_snap_v.resize(local_layer_ids.size(), nullptr);
        for (size_t li = 0; li < local_layer_ids.size(); ++li) {
            local_snap_k[li] = alloc_pool(l_pool_bytes);
            local_snap_v[li] = alloc_pool(l_pool_bytes);
        }
        if (hicache_host_backed && !hicache_io_ev) {
            cudaEventCreateWithFlags(&hicache_io_ev, cudaEventDisableTiming);
        }
    }

    if (tp_rank == 0) {
        if (hicache_plan.mode == ErgoHiCacheMode::Tier3SsdOnly) {
            std::fprintf(stderr,
                         "[warpgrid-ergo] HiCache Tier-3 SSD-only enabled (0 B VRAM, 0 B RAM pool): "
                         "%d logical blocks + %d SSD snapshots | dir=%s quota=%.1f GiB fp=%016llx (%s)\n",
                         num_kv_blocks, num_snapshots, ssd_cache_dir.c_str(), ssd_cache_gb,
                         static_cast<unsigned long long>(ssd_cache.model_fingerprint()),
                         hicache_plan.reason.c_str());
        } else if (hicache_plan.mode == ErgoHiCacheMode::Tier2HostRam) {
            std::fprintf(stderr,
                         "[warpgrid-ergo] HiCache Tier-2 Host RAM enabled (0 B VRAM, %s): "
                         "%d KV blocks + %d snapshots (%.2f GiB RAM) | SSD=%s (%s)\n",
                         hicache_host_pinned ? "pinned" : "pageable",
                         num_kv_blocks, num_snapshots,
                         static_cast<double>(hicache_plan.ram_pool_bytes) / kGiB,
                         ssd_cache_enabled() ? "ON" : "OFF",
                         hicache_plan.reason.c_str());
        } else if (hicache_plan.mode == ErgoHiCacheMode::Tier1Vram) {
            std::fprintf(stderr,
                         "[warpgrid-ergo] HiCache Tier-1 VRAM enabled: "
                         "%d KV blocks + %d snapshots (%.2f GiB VRAM) | SSD=%s (%s)\n",
                         num_kv_blocks, num_snapshots,
                         static_cast<double>(hicache_plan.vram_pool_bytes) / kGiB,
                         ssd_cache_enabled() ? "ON" : "OFF",
                         hicache_plan.reason.c_str());
        } else {
            std::fprintf(stderr, "[warpgrid-ergo] RadixPrefixCache disabled (in-place mode): %s\n",
                         hicache_plan.reason.c_str());
        }
        std::fflush(stderr);
    }
}

void ErgoModel::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::SetBlockTable;
        cmd.slot_id = slot_id;
        cmd.extra = num_blocks;
        std::vector<int32_t> blk_vec;
        if (blocks && num_blocks > 0) blk_vec.assign(blocks, blocks + num_blocks);
        bcast_tp_cmd(cmd, blk_vec);
    }
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (!blocks || num_blocks <= 0) {
        slot_block_tables[slot_id].clear();
    } else {
        slot_block_tables[slot_id].assign(blocks, blocks + num_blocks);
    }
}

void ErgoModel::save_boundary_snapshot(int slot_id, int snap_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::SaveSnapshot;
        cmd.slot_id = slot_id;
        cmd.extra = snap_id;
        bcast_tp_cmd(cmd);
    }
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

    const int pos = slot_pos[slot_id];
    snap_pos[snap_id] = pos;
    if (hicache_plan.mode == ErgoHiCacheMode::Tier3SsdOnly) {
        snap_staged_payload[snap_id] = SsdKvPayload{};
        return;
    }
    if (kv_pool_k.empty() || local_snap_k.empty() || pos <= 0) return;

    const auto& g = hicache_plan.geom;
    const int num_blocks = pos / kKvBlockSize;
    const auto& tbl = slot_block_tables[slot_id];
    const cudaMemcpyKind copy_kind = hicache_host_backed ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
    const size_t blk_bytes = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(g.kv_dim_local) * g.global_elem_bytes;
    const size_t l_row_bytes = static_cast<size_t>(g.kv_dim_local) * 2u;
    const size_t l_snap_stride = static_cast<size_t>(g.local_window) * l_row_bytes;

    size_t saved_bytes = 0;
    const int start_b = std::clamp(slot_synced_blocks[slot_id], 0, num_blocks);
    if (num_blocks <= static_cast<int>(tbl.size())) {
        for (size_t gi = 0; gi < global_layer_ids.size(); ++gi) {
            const int l = global_layer_ids[gi];
            const uint8_t* src_k = kv_fp8_global
                ? slots[slot_id].k_cache_fp8[l]
                : reinterpret_cast<const uint8_t*>(slots[slot_id].k_cache[l]);
            const uint8_t* src_v = kv_fp8_global
                ? slots[slot_id].v_cache_fp8[l]
                : reinterpret_cast<const uint8_t*>(slots[slot_id].v_cache[l]);
            for (int b = start_b; b < num_blocks; ++b) {
                const int32_t pb = tbl[b];
                if (pb < 0 || pb >= num_kv_blocks) continue;
                cudaMemcpyAsync(kv_pool_k[gi] + static_cast<size_t>(pb) * blk_bytes,
                                src_k + static_cast<size_t>(b) * blk_bytes,
                                blk_bytes, copy_kind, stream);
                cudaMemcpyAsync(kv_pool_v[gi] + static_cast<size_t>(pb) * blk_bytes,
                                src_v + static_cast<size_t>(b) * blk_bytes,
                                blk_bytes, copy_kind, stream);
                saved_bytes += 2u * blk_bytes;
            }
        }
        slot_synced_blocks[slot_id] = num_blocks;
    }

    const int win = std::min(pos, g.local_window);
    const int live_start = pos - win;
    for (size_t li = 0; li < local_layer_ids.size(); ++li) {
        const int l = local_layer_ids[li];
        const int cap = slots[slot_id].kv_capacity[l];
        const uint8_t* src_k = reinterpret_cast<const uint8_t*>(slots[slot_id].k_cache[l]);
        const uint8_t* src_v = reinterpret_cast<const uint8_t*>(slots[slot_id].v_cache[l]);
        uint8_t* dst_k = local_snap_k[li] + static_cast<size_t>(snap_id) * l_snap_stride;
        uint8_t* dst_v = local_snap_v[li] + static_cast<size_t>(snap_id) * l_snap_stride;
        const int first_idx = live_start % cap;
        const int first_rows = std::min(win, cap - first_idx);
        const int second_rows = win - first_rows;
        cudaMemcpyAsync(dst_k, src_k + static_cast<size_t>(first_idx) * l_row_bytes,
                        static_cast<size_t>(first_rows) * l_row_bytes, copy_kind, stream);
        cudaMemcpyAsync(dst_v, src_v + static_cast<size_t>(first_idx) * l_row_bytes,
                        static_cast<size_t>(first_rows) * l_row_bytes, copy_kind, stream);
        if (second_rows > 0) {
            cudaMemcpyAsync(dst_k + static_cast<size_t>(first_rows) * l_row_bytes, src_k,
                            static_cast<size_t>(second_rows) * l_row_bytes, copy_kind, stream);
            cudaMemcpyAsync(dst_v + static_cast<size_t>(first_rows) * l_row_bytes, src_v,
                            static_cast<size_t>(second_rows) * l_row_bytes, copy_kind, stream);
        }
        saved_bytes += 2u * static_cast<size_t>(win) * l_row_bytes;
    }

    if (hicache_host_backed && hicache_io_ev) {
        cudaEventRecord(hicache_io_ev, stream);
    }
    ++hicache_saves;
    hicache_bytes_saved += saved_bytes;
}

bool ErgoModel::validate_ssd_payload(const SsdKvPayload& payload, int& out_num_blocks, int32_t& out_pos) const {
    const auto& g = hicache_plan.geom;
    const int num_blocks = static_cast<int>(payload.hdr.num_blocks);
    if (num_blocks <= 0) return false;
    const uint32_t want_flag = g.kv_fp8_global ? kSsdKvFlagErgoCudaFp8 : kSsdKvFlagErgoCudaBf16;
    if (payload.hdr.flags != want_flag) return false;
    if (static_cast<int>(payload.hdr.num_global_visits) != g.num_global_layers ||
        static_cast<int>(payload.hdr.num_local_visits) != g.num_local_layers ||
        static_cast<int>(payload.hdr.kv_dim) != g.kv_dim_local ||
        static_cast<int>(payload.hdr.num_kv_heads) != g.kv_heads_local ||
        static_cast<int>(payload.hdr.hidden_size) != cfg.hidden_size ||
        static_cast<int>(payload.hdr.local_cap) != g.local_window) {
        return false;
    }
    const uint64_t pos_u64 = static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(kKvBlockSize);
    if (pos_u64 > static_cast<uint64_t>(max_seq_len) || payload.tokens.size() != pos_u64) return false;
    const int32_t pos = static_cast<int32_t>(pos_u64);
    const size_t g_layer_bytes = static_cast<size_t>(pos) * static_cast<size_t>(g.kv_dim_local) * g.global_elem_bytes;
    const size_t l_layer_bytes = static_cast<size_t>(g.local_window) * static_cast<size_t>(g.kv_dim_local) * 2u;
    const size_t want_g = static_cast<size_t>(g.num_global_layers) * 2u * g_layer_bytes;
    const size_t want_l = sizeof(int32_t) + static_cast<size_t>(g.num_local_layers) * 2u * l_layer_bytes;
    if (payload.global_kv_raw.size() != want_g || payload.local_snap_raw.size() != want_l) return false;
    int32_t hdr_pos = 0;
    std::memcpy(&hdr_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    if (hdr_pos != pos) return false;
    out_num_blocks = num_blocks;
    out_pos = pos;
    return true;
}

bool ErgoModel::restore_ssd_payload_to_slot(int slot_id, const SsdKvPayload& payload) {
    int num_blocks = 0;
    int32_t pos = 0;
    if (!validate_ssd_payload(payload, num_blocks, pos)) return false;

    const auto& g = hicache_plan.geom;
    const size_t g_layer_bytes = static_cast<size_t>(pos) * static_cast<size_t>(g.kv_dim_local) * g.global_elem_bytes;
    const size_t l_row_bytes = static_cast<size_t>(g.kv_dim_local) * 2u;
    const size_t l_layer_bytes = static_cast<size_t>(g.local_window) * l_row_bytes;

    size_t g_off = 0;
    for (size_t gi = 0; gi < global_layer_ids.size(); ++gi) {
        const int l = global_layer_ids[gi];
        uint8_t* dst_k = kv_fp8_global
            ? slots[slot_id].k_cache_fp8[l]
            : reinterpret_cast<uint8_t*>(slots[slot_id].k_cache[l]);
        uint8_t* dst_v = kv_fp8_global
            ? slots[slot_id].v_cache_fp8[l]
            : reinterpret_cast<uint8_t*>(slots[slot_id].v_cache[l]);
        cudaMemcpyAsync(dst_k, payload.global_kv_raw.data() + g_off, g_layer_bytes, cudaMemcpyHostToDevice, stream);
        g_off += g_layer_bytes;
        cudaMemcpyAsync(dst_v, payload.global_kv_raw.data() + g_off, g_layer_bytes, cudaMemcpyHostToDevice, stream);
        g_off += g_layer_bytes;
    }

    size_t l_off = sizeof(int32_t);
    const int win = std::min(pos, g.local_window);
    const int live_start = pos - win;
    for (size_t li = 0; li < local_layer_ids.size(); ++li) {
        const int l = local_layer_ids[li];
        const int cap = slots[slot_id].kv_capacity[l];
        uint8_t* dst_k = reinterpret_cast<uint8_t*>(slots[slot_id].k_cache[l]);
        uint8_t* dst_v = reinterpret_cast<uint8_t*>(slots[slot_id].v_cache[l]);
        const int first_idx = live_start % cap;
        const int first_rows = std::min(win, cap - first_idx);
        const int second_rows = win - first_rows;

        const uint8_t* src_k = payload.local_snap_raw.data() + l_off;
        cudaMemcpyAsync(dst_k + static_cast<size_t>(first_idx) * l_row_bytes, src_k,
                        static_cast<size_t>(first_rows) * l_row_bytes, cudaMemcpyHostToDevice, stream);
        if (second_rows > 0) {
            cudaMemcpyAsync(dst_k, src_k + static_cast<size_t>(first_rows) * l_row_bytes,
                            static_cast<size_t>(second_rows) * l_row_bytes, cudaMemcpyHostToDevice, stream);
        }
        l_off += l_layer_bytes;

        const uint8_t* src_v = payload.local_snap_raw.data() + l_off;
        cudaMemcpyAsync(dst_v + static_cast<size_t>(first_idx) * l_row_bytes, src_v,
                        static_cast<size_t>(first_rows) * l_row_bytes, cudaMemcpyHostToDevice, stream);
        if (second_rows > 0) {
            cudaMemcpyAsync(dst_v, src_v + static_cast<size_t>(first_rows) * l_row_bytes,
                            static_cast<size_t>(second_rows) * l_row_bytes, cudaMemcpyHostToDevice, stream);
        }
        l_off += l_layer_bytes;
    }

    cudaStreamSynchronize(stream);
    slot_pos[slot_id] = pos;
    slot_synced_blocks[slot_id] = num_blocks;
    ++hicache_restores;
    hicache_bytes_restored += payload.global_kv_raw.size() + payload.local_snap_raw.size();
    return true;
}

bool ErgoModel::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::RestoreSnapshot;
        cmd.slot_id = slot_id;
        cmd.extra = snap_id;
        bcast_tp_cmd(cmd);
    }
    bool local_ok = false;
    if (slot_id >= 0 && slot_id < max_slots && snap_id >= 0 && snap_id < num_snapshots) {
        if (hicache_plan.mode == ErgoHiCacheMode::Tier3SsdOnly) {
            SsdKvPayload payload;
            bool loaded = false;
            if (!snap_staged_payload[snap_id].global_kv_raw.empty()) {
                payload = std::move(snap_staged_payload[snap_id]);
                snap_staged_payload[snap_id] = SsdKvPayload{};
                loaded = true;
            } else if (ssd_cache_enabled() && snap_ssd_blocks[snap_id] > 0) {
                loaded = ssd_cache.load_exact_prefix(snap_ssd_tokens[snap_id], snap_ssd_blocks[snap_id], payload);
                if (!loaded) {
                    std::fprintf(stderr, "[warpgrid-ergo] Tier-3 SSD restore miss for snap_id=%d; falling back to prefill\n", snap_id);
                }
            }
            if (loaded) {
                local_ok = restore_ssd_payload_to_slot(slot_id, payload);
            }
        } else {
            const int pos = snap_pos[snap_id];
            if (!kv_pool_k.empty() && !local_snap_k.empty() && pos > 0) {
                const auto& g = hicache_plan.geom;
                const int num_blocks = pos / kKvBlockSize;
                const auto& tbl = slot_block_tables[slot_id];
                const cudaMemcpyKind copy_kind = hicache_host_backed ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
                const size_t blk_bytes = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(g.kv_dim_local) * g.global_elem_bytes;
                const size_t l_row_bytes = static_cast<size_t>(g.kv_dim_local) * 2u;
                const size_t l_snap_stride = static_cast<size_t>(g.local_window) * l_row_bytes;

                size_t restored_bytes = 0;
                if (num_blocks <= static_cast<int>(tbl.size())) {
                    for (size_t gi = 0; gi < global_layer_ids.size(); ++gi) {
                        const int l = global_layer_ids[gi];
                        uint8_t* dst_k = kv_fp8_global
                            ? slots[slot_id].k_cache_fp8[l]
                            : reinterpret_cast<uint8_t*>(slots[slot_id].k_cache[l]);
                        uint8_t* dst_v = kv_fp8_global
                            ? slots[slot_id].v_cache_fp8[l]
                            : reinterpret_cast<uint8_t*>(slots[slot_id].v_cache[l]);
                        for (int b = 0; b < num_blocks; ++b) {
                            const int32_t pb = tbl[b];
                            if (pb < 0 || pb >= num_kv_blocks) continue;
                            cudaMemcpyAsync(dst_k + static_cast<size_t>(b) * blk_bytes,
                                            kv_pool_k[gi] + static_cast<size_t>(pb) * blk_bytes,
                                            blk_bytes, copy_kind, stream);
                            cudaMemcpyAsync(dst_v + static_cast<size_t>(b) * blk_bytes,
                                            kv_pool_v[gi] + static_cast<size_t>(pb) * blk_bytes,
                                            blk_bytes, copy_kind, stream);
                            restored_bytes += 2u * blk_bytes;
                        }
                    }

                    const int win = std::min(pos, g.local_window);
                    const int live_start = pos - win;
                    for (size_t li = 0; li < local_layer_ids.size(); ++li) {
                        const int l = local_layer_ids[li];
                        const int cap = slots[slot_id].kv_capacity[l];
                        uint8_t* dst_k = reinterpret_cast<uint8_t*>(slots[slot_id].k_cache[l]);
                        uint8_t* dst_v = reinterpret_cast<uint8_t*>(slots[slot_id].v_cache[l]);
                        const uint8_t* src_k = local_snap_k[li] + static_cast<size_t>(snap_id) * l_snap_stride;
                        const uint8_t* src_v = local_snap_v[li] + static_cast<size_t>(snap_id) * l_snap_stride;
                        const int first_idx = live_start % cap;
                        const int first_rows = std::min(win, cap - first_idx);
                        const int second_rows = win - first_rows;
                        cudaMemcpyAsync(dst_k + static_cast<size_t>(first_idx) * l_row_bytes, src_k,
                                        static_cast<size_t>(first_rows) * l_row_bytes, copy_kind, stream);
                        cudaMemcpyAsync(dst_v + static_cast<size_t>(first_idx) * l_row_bytes, src_v,
                                        static_cast<size_t>(first_rows) * l_row_bytes, copy_kind, stream);
                        if (second_rows > 0) {
                            cudaMemcpyAsync(dst_k, src_k + static_cast<size_t>(first_rows) * l_row_bytes,
                                            static_cast<size_t>(second_rows) * l_row_bytes, copy_kind, stream);
                            cudaMemcpyAsync(dst_v, src_v + static_cast<size_t>(first_rows) * l_row_bytes,
                                            static_cast<size_t>(second_rows) * l_row_bytes, copy_kind, stream);
                        }
                        restored_bytes += 2u * static_cast<size_t>(win) * l_row_bytes;
                    }

                    if (hicache_host_backed && hicache_io_ev) {
                        cudaEventRecord(hicache_io_ev, stream);
                    }
                    slot_pos[slot_id] = pos;
                    slot_synced_blocks[slot_id] = num_blocks;
                    ++hicache_restores;
                    hicache_bytes_restored += restored_bytes;
                    local_ok = true;
                }
            }
        }
    }
    if (tp_size > 1) {
        bool all_ok = false;
        tp_comm.ctrl.sync_bool_and(tp_size, tp_rank, local_ok, all_ok);
        return all_ok;
    }
    return local_ok;
}

bool ErgoModel::export_prefix_to_ssd_local(
    int slot_id, const std::vector<int64_t>& tokens,
    int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id)
{
    if (!ssd_cache_enabled() || num_blocks <= 0 || snap_id < 0 || snap_id >= num_snapshots) return false;
    const uint64_t pos_u64 = static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(kKvBlockSize);
    if (pos_u64 > static_cast<uint64_t>(max_seq_len) || tokens.size() < pos_u64) return false;
    const int32_t pos = static_cast<int32_t>(pos_u64);

    if (hicache_host_backed && hicache_io_ev) {
        cudaEventSynchronize(hicache_io_ev);
    } else {
        cudaStreamSynchronize(stream);
    }

    const auto& g = hicache_plan.geom;
    const size_t blk_bytes = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(g.kv_dim_local) * g.global_elem_bytes;
    const size_t g_layer_bytes = static_cast<size_t>(pos) * static_cast<size_t>(g.kv_dim_local) * g.global_elem_bytes;
    const size_t l_row_bytes = static_cast<size_t>(g.kv_dim_local) * 2u;
    const size_t l_layer_bytes = static_cast<size_t>(g.local_window) * l_row_bytes;

    SsdKvPayload payload;
    payload.hdr.num_blocks = static_cast<uint32_t>(num_blocks);
    payload.hdr.num_global_visits = static_cast<uint32_t>(g.num_global_layers);
    payload.hdr.num_local_visits = static_cast<uint32_t>(g.num_local_layers);
    payload.hdr.kv_dim = static_cast<uint32_t>(g.kv_dim_local);
    payload.hdr.num_kv_heads = static_cast<uint32_t>(g.kv_heads_local);
    payload.hdr.hidden_size = static_cast<uint32_t>(cfg.hidden_size);
    payload.hdr.local_cap = static_cast<uint32_t>(g.local_window);
    payload.hdr.flags = g.kv_fp8_global ? kSsdKvFlagErgoCudaFp8 : kSsdKvFlagErgoCudaBf16;
    payload.tokens.assign(tokens.begin(), tokens.begin() + static_cast<size_t>(pos));

    payload.global_kv_raw.resize(static_cast<size_t>(g.num_global_layers) * 2u * g_layer_bytes);
    payload.local_snap_raw.assign(sizeof(int32_t) + static_cast<size_t>(g.num_local_layers) * 2u * l_layer_bytes, 0);
    std::memcpy(payload.local_snap_raw.data(), &pos, sizeof(int32_t));

    if (hicache_plan.mode == ErgoHiCacheMode::Tier3SsdOnly) {
        if (slot_id < 0 || slot_id >= max_slots) return false;
        size_t g_off = 0;
        for (size_t gi = 0; gi < global_layer_ids.size(); ++gi) {
            const int l = global_layer_ids[gi];
            const uint8_t* src_k = kv_fp8_global
                ? slots[slot_id].k_cache_fp8[l]
                : reinterpret_cast<const uint8_t*>(slots[slot_id].k_cache[l]);
            const uint8_t* src_v = kv_fp8_global
                ? slots[slot_id].v_cache_fp8[l]
                : reinterpret_cast<const uint8_t*>(slots[slot_id].v_cache[l]);
            cudaMemcpy(payload.global_kv_raw.data() + g_off, src_k, g_layer_bytes, cudaMemcpyDeviceToHost);
            g_off += g_layer_bytes;
            cudaMemcpy(payload.global_kv_raw.data() + g_off, src_v, g_layer_bytes, cudaMemcpyDeviceToHost);
            g_off += g_layer_bytes;
        }
        size_t l_off = sizeof(int32_t);
        const int win = std::min(pos, g.local_window);
        const int live_start = pos - win;
        for (size_t li = 0; li < local_layer_ids.size(); ++li) {
            const int l = local_layer_ids[li];
            const int cap = slots[slot_id].kv_capacity[l];
            const uint8_t* src_k = reinterpret_cast<const uint8_t*>(slots[slot_id].k_cache[l]);
            const uint8_t* src_v = reinterpret_cast<const uint8_t*>(slots[slot_id].v_cache[l]);
            const int first_idx = live_start % cap;
            const int first_rows = std::min(win, cap - first_idx);
            const int second_rows = win - first_rows;

            cudaMemcpy(payload.local_snap_raw.data() + l_off,
                       src_k + static_cast<size_t>(first_idx) * l_row_bytes,
                       static_cast<size_t>(first_rows) * l_row_bytes, cudaMemcpyDeviceToHost);
            if (second_rows > 0) {
                cudaMemcpy(payload.local_snap_raw.data() + l_off + static_cast<size_t>(first_rows) * l_row_bytes,
                           src_k, static_cast<size_t>(second_rows) * l_row_bytes, cudaMemcpyDeviceToHost);
            }
            l_off += l_layer_bytes;

            cudaMemcpy(payload.local_snap_raw.data() + l_off,
                       src_v + static_cast<size_t>(first_idx) * l_row_bytes,
                       static_cast<size_t>(first_rows) * l_row_bytes, cudaMemcpyDeviceToHost);
            if (second_rows > 0) {
                cudaMemcpy(payload.local_snap_raw.data() + l_off + static_cast<size_t>(first_rows) * l_row_bytes,
                           src_v, static_cast<size_t>(second_rows) * l_row_bytes, cudaMemcpyDeviceToHost);
            }
            l_off += l_layer_bytes;
        }
    } else {
        if (static_cast<int>(phys_blocks.size()) < num_blocks || kv_pool_k.empty() || local_snap_k.empty()) {
            return false;
        }
        size_t g_off = 0;
        for (size_t gi = 0; gi < global_layer_ids.size(); ++gi) {
            for (int b = 0; b < num_blocks; ++b) {
                const int32_t pb = phys_blocks[b];
                if (pb < 0 || pb >= num_kv_blocks) return false;
                cudaMemcpy(payload.global_kv_raw.data() + g_off,
                           kv_pool_k[gi] + static_cast<size_t>(pb) * blk_bytes,
                           blk_bytes, cudaMemcpyDefault);
                g_off += blk_bytes;
            }
            for (int b = 0; b < num_blocks; ++b) {
                const int32_t pb = phys_blocks[b];
                cudaMemcpy(payload.global_kv_raw.data() + g_off,
                           kv_pool_v[gi] + static_cast<size_t>(pb) * blk_bytes,
                           blk_bytes, cudaMemcpyDefault);
                g_off += blk_bytes;
            }
        }
        size_t l_off = sizeof(int32_t);
        for (size_t li = 0; li < local_layer_ids.size(); ++li) {
            cudaMemcpy(payload.local_snap_raw.data() + l_off,
                       local_snap_k[li] + static_cast<size_t>(snap_id) * l_layer_bytes,
                       l_layer_bytes, cudaMemcpyDefault);
            l_off += l_layer_bytes;
            cudaMemcpy(payload.local_snap_raw.data() + l_off,
                       local_snap_v[li] + static_cast<size_t>(snap_id) * l_layer_bytes,
                       l_layer_bytes, cudaMemcpyDefault);
            l_off += l_layer_bytes;
        }
    }

    const size_t total_bytes = payload.global_kv_raw.size() + payload.local_snap_raw.size();
    const bool ok = ssd_cache.save(std::move(payload));
    if (ok) {
        snap_pos[snap_id] = pos;
        snap_ssd_blocks[snap_id] = num_blocks;
        snap_ssd_tokens[snap_id].assign(tokens.begin(), tokens.begin() + static_cast<size_t>(pos));
        if (hicache_plan.mode == ErgoHiCacheMode::Tier3SsdOnly) {
            ++hicache_saves;
            hicache_bytes_saved += total_bytes;
        }
    }
    return ok;
}

bool ErgoModel::export_prefix_to_ssd(
    int slot_id, const std::vector<int64_t>& tokens,
    int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id)
{
    if (!ssd_cache_enabled() || num_blocks <= 0 || snap_id < 0 || snap_id >= num_snapshots) return false;
    const size_t n_tok = static_cast<size_t>(num_blocks) * static_cast<size_t>(kKvBlockSize);
    if (tokens.size() < n_tok) return false;

    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ExportPrefixSsd;
        cmd.slot_id = slot_id;
        cmd.T = num_blocks;
        cmd.extra = snap_id;
        std::vector<int32_t> packed_toks(n_tok * 2u);
        for (size_t i = 0; i < n_tok; ++i) {
            const uint64_t u = static_cast<uint64_t>(tokens[i]);
            packed_toks[i * 2u] = static_cast<int32_t>(u & 0xFFFFFFFFu);
            packed_toks[i * 2u + 1u] = static_cast<int32_t>((u >> 32) & 0xFFFFFFFFu);
        }
        std::vector<int32_t> blks;
        if (static_cast<int>(phys_blocks.size()) >= num_blocks) {
            blks.assign(phys_blocks.begin(), phys_blocks.begin() + num_blocks);
        }
        bcast_tp_cmd(cmd, packed_toks, {}, blks);
    }

    const bool local_ok = export_prefix_to_ssd_local(slot_id, tokens, num_blocks, phys_blocks, snap_id);
    if (tp_size > 1) {
        bool all_ok = false;
        tp_comm.ctrl.sync_bool_and(tp_size, tp_rank, local_ok, all_ok);
        return all_ok;
    }
    return local_ok;
}

bool ErgoModel::import_ssd_payload_local(const SsdKvPayload& payload, const std::vector<int32_t>& blocks, int snap_id) {
    int num_blocks = 0;
    int32_t pos = 0;
    if (snap_id < 0 || snap_id >= num_snapshots) return false;
    if (!validate_ssd_payload(payload, num_blocks, pos)) return false;

    snap_pos[snap_id] = pos;
    snap_ssd_blocks[snap_id] = num_blocks;
    snap_ssd_tokens[snap_id] = payload.tokens;

    if (hicache_plan.mode == ErgoHiCacheMode::Tier3SsdOnly) {
        snap_staged_payload[snap_id] = payload;
        return true;
    }

    if (static_cast<int>(blocks.size()) < num_blocks || kv_pool_k.empty() || local_snap_k.empty()) return false;
    const auto& g = hicache_plan.geom;
    const size_t blk_bytes = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(g.kv_dim_local) * g.global_elem_bytes;
    const size_t l_layer_bytes = static_cast<size_t>(g.local_window) * static_cast<size_t>(g.kv_dim_local) * 2u;

    size_t g_off = 0;
    for (size_t gi = 0; gi < global_layer_ids.size(); ++gi) {
        for (int b = 0; b < num_blocks; ++b) {
            const int32_t pb = blocks[b];
            if (pb < 0 || pb >= num_kv_blocks) return false;
            cudaMemcpy(kv_pool_k[gi] + static_cast<size_t>(pb) * blk_bytes,
                       payload.global_kv_raw.data() + g_off, blk_bytes, cudaMemcpyDefault);
            g_off += blk_bytes;
        }
        for (int b = 0; b < num_blocks; ++b) {
            const int32_t pb = blocks[b];
            cudaMemcpy(kv_pool_v[gi] + static_cast<size_t>(pb) * blk_bytes,
                       payload.global_kv_raw.data() + g_off, blk_bytes, cudaMemcpyDefault);
            g_off += blk_bytes;
        }
    }

    size_t l_off = sizeof(int32_t);
    for (size_t li = 0; li < local_layer_ids.size(); ++li) {
        cudaMemcpy(local_snap_k[li] + static_cast<size_t>(snap_id) * l_layer_bytes,
                   payload.local_snap_raw.data() + l_off, l_layer_bytes, cudaMemcpyDefault);
        l_off += l_layer_bytes;
        cudaMemcpy(local_snap_v[li] + static_cast<size_t>(snap_id) * l_layer_bytes,
                   payload.local_snap_raw.data() + l_off, l_layer_bytes, cudaMemcpyDefault);
        l_off += l_layer_bytes;
    }
    return true;
}

bool ErgoModel::import_prefix_from_ssd(
    const std::vector<int64_t>& prompt_tokens,
    RadixPrefixCache& pcache, PrefixMatch& out_match)
{
    if (!ssd_cache_enabled() || num_snapshots <= 0) return false;
    SsdKvPayload payload;
    if (!ssd_cache.load_longest_match(prompt_tokens, payload)) return false;

    int num_blocks = 0;
    int32_t pos = 0;
    if (!validate_ssd_payload(payload, num_blocks, pos)) return false;

    std::vector<int32_t> blocks;
    blocks.reserve(static_cast<size_t>(num_blocks));
    for (int b = 0; b < num_blocks; ++b) {
        const int32_t blk = pcache.alloc_block();
        if (blk < 0) {
            pcache.release_slot_blocks(blocks);
            return false;
        }
        blocks.push_back(blk);
    }
    const int32_t sid = pcache.alloc_snapshot();
    if (sid < 0) {
        pcache.release_slot_blocks(blocks);
        return false;
    }

    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ImportPrefixSsd;
        cmd.T = num_blocks;
        cmd.extra = sid;
        const size_t n_tok = payload.tokens.size();
        std::vector<int32_t> packed_toks(n_tok * 2u);
        for (size_t i = 0; i < n_tok; ++i) {
            const uint64_t u = static_cast<uint64_t>(payload.tokens[i]);
            packed_toks[i * 2u] = static_cast<int32_t>(u & 0xFFFFFFFFu);
            packed_toks[i * 2u + 1u] = static_cast<int32_t>((u >> 32) & 0xFFFFFFFFu);
        }
        bcast_tp_cmd(cmd, packed_toks, {}, blocks);
    }

    bool ok = import_ssd_payload_local(payload, blocks, sid);
    if (tp_size > 1) {
        bool all_ok = false;
        tp_comm.ctrl.sync_bool_and(tp_size, tp_rank, ok, all_ok);
        ok = all_ok;
    }
    if (!ok) {
        if (sid >= 0 && sid < static_cast<int>(snap_staged_payload.size())) {
            snap_staged_payload[sid] = SsdKvPayload{};
        }
        pcache.recycle_unused_snapshot(sid);
        pcache.release_slot_blocks(blocks);
        return false;
    }

    const int32_t attached_sid = pcache.publish_prefix(payload.tokens, num_blocks, blocks, sid);
    if (attached_sid != sid && sid >= 0 && sid < static_cast<int>(snap_staged_payload.size())) {
        snap_staged_payload[sid] = SsdKvPayload{};
    }
    pcache.release_slot_blocks(blocks);
    out_match = pcache.acquire_prefix(prompt_tokens);
    return out_match.hit_tokens > 0;
}

int32_t ErgoModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardGreedy;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, std::vector<int32_t>(h_tokens, h_tokens + T));
    }
    forward_hidden(h_tokens, T, start_pos, slot_id);
    if (tp_size > 1 && tp_rank != 0) {
        cudaStreamSynchronize(stream);
        return 0;
    }
    ergo_argmax_bf16(d_logits, d_argmax_out, cfg.vocab_size, stream);
    int32_t tok = 0;
    cudaMemcpyAsync(&tok, d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    return tok;
}

void ErgoModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardLogits;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, std::vector<int32_t>(h_tokens, h_tokens + T));
    }
    forward_hidden(h_tokens, T, start_pos, slot_id);
    if (tp_size > 1 && tp_rank != 0) {
        cudaStreamSynchronize(stream);
        return;
    }
    std::vector<__nv_bfloat16> bf(cfg.vocab_size);
    cudaMemcpyAsync(bf.data(), d_logits, (size_t)cfg.vocab_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    h_logits.resize(cfg.vocab_size);
    for (int i = 0; i < cfg.vocab_size; ++i) {
        h_logits[i] = __bfloat162float(bf[i]);
    }
}

void ErgoModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens)
{
    if (B <= 1) {
        if (B == 1) h_out_tokens[0] = forward_and_greedy(h_tokens, 1, h_positions[0], h_slots[0]);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchDecode;
        cmd.B = B;
        bcast_tp_cmd(cmd,
                     std::vector<int32_t>(h_tokens, h_tokens + B),
                     std::vector<int32_t>(h_slots, h_slots + B),
                     std::vector<int32_t>(h_positions, h_positions + B));
    }
    int off = 0;
    while (off < B) {
        int step = ErgoBatchChunker::next_chunk(B - off, max_verify_t);
        forward_hidden(h_tokens + off, step, 0, 0, true, h_slots + off, h_positions + off, off);
        if (tp_size > 1 && tp_rank != 0) {
            cudaStreamSynchronize(stream);
        } else {
            for (int t = 0; t < step; ++t) {
                ergo_argmax_bf16(d_verify_logits + (int64_t)t * cfg.vocab_size, d_verify_argmax + t, cfg.vocab_size, stream);
            }
            cudaMemcpyAsync(h_out_tokens + off, d_verify_argmax, (size_t)step * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
        }
        off += step;
    }
}

void ErgoModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>& h_logits_flat)
{
    const int V = cfg.vocab_size;
    h_logits_flat.resize((size_t)B * V);
    if (B <= 1) {
        if (B == 1) forward_logits(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchDecode;
        cmd.B = B;
        bcast_tp_cmd(cmd,
                     std::vector<int32_t>(h_tokens, h_tokens + B),
                     std::vector<int32_t>(h_slots, h_slots + B),
                     std::vector<int32_t>(h_positions, h_positions + B));
    }
    std::vector<__nv_bfloat16> bf((size_t)max_verify_t * V);
    int off = 0;
    while (off < B) {
        int step = ErgoBatchChunker::next_chunk(B - off, max_verify_t);
        forward_hidden(h_tokens + off, step, 0, 0, true, h_slots + off, h_positions + off, off);
        cudaMemcpyAsync(bf.data(), d_verify_logits, (size_t)step * V * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        float* dst = h_logits_flat.data() + (size_t)off * V;
        for (size_t i = 0; i < (size_t)step * V; ++i) {
            dst[i] = __bfloat162float(bf[i]);
        }
        off += step;
    }
}

void ErgoModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps, const DryRepetitionTracker* const* dry_trackers)
{
    const int V = cfg.vocab_size;
    std::vector<float> all_logits;
    forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, all_logits);
    std::vector<float> row(V);
    for (int b = 0; b < B; ++b) {
        std::memcpy(row.data(), all_logits.data() + (size_t)b * V, (size_t)V * sizeof(float));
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
        int tk = top_ks ? top_ks[b] : 0;
        float mp = min_ps ? min_ps[b] : 0.0f;
        h_out_tokens[b] = sample_token(
            row, temps[b], top_ps[b], *rngs[b], 0.0f, bias_tok, bias_val, tk, mp, dry_ptr);
    }
}

void ErgoModel::commit_dspark_context(int T, int start_pos, int slot_id, int aux_offset) {
    if (!dspark.loaded || !d_aux_taps || T <= 0) return;
    int avail = aux_tap_count - aux_offset;
    if (avail <= 0) return;
    int cur_T = std::min(T, avail);
    dspark.store_context_kv(d_aux_taps + (size_t)aux_offset * cfg.hidden_size, aux_tap_stride, cur_T, start_pos, slot_id);
}

void ErgoModel::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts,
    int slot_id, const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!dspark.loaded || k <= 0) return;
    static const bool prof_draft = []() {
        const char* ev = std::getenv("WARPGRID_ERGO_PROFILE");
        return ev && ev[0] != '\0' && ev[0] != '0';
    }();
    auto t0 = prof_draft ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    dspark.draft_tokens(anchor_tok, anchor_pos, k, h_out_drafts, slot_id, sel_params, h_out_q);
    if (prof_draft) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[ergo-prof-draft] k=%d draft_ms=%.2f\n", k, ms);
        std::fflush(stderr);
    }
}

void ErgoModel::forward_verify_greedy(
    const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardVerifyGreedy;
        cmd.L = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, std::vector<int32_t>(h_tokens, h_tokens + T));
    }
    forward_hidden(h_tokens, T, start_pos, slot_id, true);
    if (tp_size > 1 && tp_rank != 0) {
        cudaStreamSynchronize(stream);
        return;
    }
    for (int t = 0; t < T; ++t) {
        ergo_argmax_bf16(d_verify_logits + (int64_t)t * cfg.vocab_size, d_verify_argmax + t, cfg.vocab_size, stream);
    }
    cudaMemcpyAsync(h_out_tokens, d_verify_argmax, (size_t)T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
}

SpecVerifyResult ErgoModel::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos, float temp, float top_p,
    std::mt19937& rng, const ThinkingBudgetTracker* think_tracker, int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p, const DryRepetitionTracker* dry_tracker, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardVerifySampled;
        cmd.L = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, std::vector<int32_t>(h_tokens, h_tokens + T));
    }
    forward_hidden(h_tokens, T, start_pos, slot_id, true);
    if (tp_size > 1 && tp_rank != 0) {
        cudaStreamSynchronize(stream);
        return SpecVerifyResult{};
    }
    const int V = cfg.vocab_size;
    std::vector<__nv_bfloat16> bf((size_t)T * V);
    cudaMemcpyAsync(bf.data(), d_verify_logits, (size_t)T * V * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    std::vector<float> logits_f32((size_t)T * V);
    for (size_t i = 0; i < bf.size(); ++i) logits_f32[i] = __bfloat162float(bf[i]);
    return speculative_verify_sequence(
        logits_f32.data(), T - 1, V, h_tokens + 1,
        temp, top_p, rng, 0.0f, draft_dists, think_tracker, top_k, min_p, dry_tracker);
}

void ErgoModel::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    std::fprintf(stderr, "[warpgrid-ergo-tp] Worker rank %d/%d ready (experts=[%d,%d))\n",
                 tp_rank, tp_size, tp_plan.expert_start, tp_plan.expert_end);
    std::fflush(stderr);
    std::vector<int32_t> toks, s_ids, pos;
    std::vector<int32_t> dummy_out;
    std::vector<float> dummy_logits;
    while (true) {
        TpStepCmd cmd{};
        try {
            tp_comm.ctrl.recv_cmd(cmd, toks, s_ids, pos);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[warpgrid-ergo-tp] Worker rank %d peer disconnected (%s); exiting cleanly\n",
                         tp_rank, e.what());
            std::fflush(stderr);
            return;
        }
        try {
            switch (cmd.op) {
                case TpOp::Shutdown:
                    std::fprintf(stderr, "[warpgrid-ergo-tp] Worker rank %d shutting down\n", tp_rank);
                    std::fflush(stderr);
                    return;
                case TpOp::ResetCache:
                    reset_cache(cmd.slot_id);
                    break;
                case TpOp::SetBlockTable:
                    set_slot_block_table(cmd.slot_id, toks.data(), cmd.extra);
                    break;
                case TpOp::SaveSnapshot:
                    save_boundary_snapshot(cmd.slot_id, cmd.extra);
                    break;
                case TpOp::RestoreSnapshot:
                    (void)restore_boundary_snapshot(cmd.slot_id, cmd.extra);
                    break;
                case TpOp::ExportPrefixSsd: {
                    const size_t n_tok = toks.size() / 2u;
                    std::vector<int64_t> wide_toks(n_tok);
                    for (size_t i = 0; i < n_tok; ++i) {
                        const uint64_t lo = static_cast<uint32_t>(toks[i * 2u]);
                        const uint64_t hi = static_cast<uint32_t>(toks[i * 2u + 1u]);
                        wide_toks[i] = static_cast<int64_t>((hi << 32) | lo);
                    }
                    const bool local_ok = export_prefix_to_ssd_local(cmd.slot_id, wide_toks, cmd.T, pos, cmd.extra);
                    bool all_ok = false;
                    tp_comm.ctrl.sync_bool_and(tp_size, tp_rank, local_ok, all_ok);
                    break;
                }
                case TpOp::ImportPrefixSsd: {
                    const size_t n_tok = toks.size() / 2u;
                    std::vector<int64_t> wide_toks(n_tok);
                    for (size_t i = 0; i < n_tok; ++i) {
                        const uint64_t lo = static_cast<uint32_t>(toks[i * 2u]);
                        const uint64_t hi = static_cast<uint32_t>(toks[i * 2u + 1u]);
                        wide_toks[i] = static_cast<int64_t>((hi << 32) | lo);
                    }
                    SsdKvPayload r_payload;
                    bool local_ok = ssd_cache_enabled() &&
                                    ssd_cache.load_exact_prefix(wide_toks, cmd.T, r_payload) &&
                                    import_ssd_payload_local(r_payload, pos, cmd.extra);
                    bool all_ok = false;
                    tp_comm.ctrl.sync_bool_and(tp_size, tp_rank, local_ok, all_ok);
                    if (!all_ok && cmd.extra >= 0 && cmd.extra < static_cast<int>(snap_staged_payload.size())) {
                        snap_staged_payload[cmd.extra] = SsdKvPayload{};
                    }
                    break;
                }
                case TpOp::ForwardGreedy:
                    (void)forward_and_greedy(toks.data(), cmd.T, cmd.start_pos, cmd.slot_id);
                    break;
                case TpOp::ForwardLogits:
                    forward_logits(toks.data(), cmd.T, cmd.start_pos, dummy_logits, cmd.slot_id);
                    break;
                case TpOp::ForwardBatchDecode:
                    dummy_out.resize((size_t)std::max(0, cmd.B));
                    forward_batch_decode_greedy(toks.data(), s_ids.data(), pos.data(), cmd.B, dummy_out.data());
                    break;
                case TpOp::ForwardVerifyGreedy:
                case TpOp::ForwardVerifySampled:
                    dummy_out.resize((size_t)std::max(0, cmd.L));
                    forward_verify_greedy(toks.data(), cmd.L, cmd.start_pos, dummy_out.data(), cmd.slot_id);
                    break;
                default:
                    break;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[warpgrid-ergo-tp] Worker rank %d fatal error (%s); aborting TP\n",
                         tp_rank, e.what());
            std::fflush(stderr);
            tp_comm.abort();
            return;
        }
    }
}

void ErgoModel::fill_cold_moe_metrics(ColdMoeMetrics& cm) const {
    if (tier_pool.has_offloaded_experts()) cm.set_tier_stats(tier_pool.stats());
}

void ErgoModel::fill_runtime_profile(RuntimeProfile& p) const {
    p.kv_format = kv_fp8_global ? "FP8 global + BF16 SWA-512 (3:1)" : "BF16 (3:1 SWA-512 + NoPE)";
    p.kv_compression_ratio = kv_fp8_global ? 8.0 : 4.0;
    p.kv_bytes_per_token = (double)(cfg.num_global_layers() * 2 * cfg.num_key_value_heads * cfg.head_dim * (kv_fp8_global ? 1 : 2));
    size_t kv_bytes_total = 0;
    const size_t kv_dim = (size_t)tp_plan.kv_dim_local;
    for (int s = 0; s < (int)slots.size(); ++s) {
        for (int l = 0; l < cfg.num_hidden_layers && l < (int)slots[s].kv_capacity.size(); ++l) {
            size_t elem = (kv_fp8_global && cfg.is_global_attention(l)) ? 1u : 2u;
            kv_bytes_total += (size_t)slots[s].kv_capacity[l] * 2u * kv_dim * elem;
        }
    }
    p.kv_total_mib = (double)(kv_bytes_total * (size_t)std::max(1, tp_size)) / (1024.0 * 1024.0);
    p.weight_format = (has_exl3_weights || cfg.is_exl3())
        ? ("exl3 (" + cfg.exl3_codebook + ")")
        : (cfg.warpgrid_smart_quant
            ? (cfg.dense_quant + "+" + ergo_expert_quant_name(cfg.hot_expert_quant) + "/" + ergo_expert_quant_name(cfg.cold_expert_quant))
            : cfg.quant_method);
    p.model_load_s = model_load_s;
    p.hybrid_moe = true;
    p.vram_expert_slots = (tier_pool.num_vram_slots() + tier_pool.total_peer_vram_experts()) * std::max(1, tp_size);
    p.total_experts = cfg.num_moe_layers() * cfg.num_experts;
    p.cpu_threads = cpu_pool.num_threads();
    p.unified_memory = hicache_unified_mem;
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache_enabled();
    p.ssd_cache_dirs = ssd_cache_enabled() ? ssd_cache.num_stripes() : 0;
    cudaDeviceProp prop0{};
    if (cudaGetDeviceProperties(&prop0, 0) == cudaSuccess) {
        int active_gpus = (tp_size > 1) ? tp_size : (1 + num_peer_gpus);
        double total_vram_bytes = (tp_size > 1)
            ? ((double)prop0.totalGlobalMem * (double)tp_size)
            : (double)prop0.totalGlobalMem;
        if (tp_size <= 1) {
            for (int pi = 0; pi < num_peer_gpus; ++pi) {
                cudaDeviceProp pp{};
                if (cudaGetDeviceProperties(&pp, peer_gpus[pi].dev) == cudaSuccess) {
                    total_vram_bytes += (double)pp.totalGlobalMem;
                }
            }
        }
        p.gpu_name = (active_gpus > 1 ? (std::to_string(active_gpus) + "x ") : std::string()) + prop0.name;
        p.vram_total_mib = total_vram_bytes / (1024.0 * 1024.0);
    }
}

}
