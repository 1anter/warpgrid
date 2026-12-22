#include "models/nemochonk/rocm/model.hpp"
#include "models/nemochonk/mtp_shortlist.hpp"
#include "dflash2/rocm/kernels.hpp"
#include "exl3_format.hpp"
#include "exl3_math.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace ink {

namespace {

inline void nc_hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("NemoChonk HIP error (") + what + "): " + hipGetErrorString(err));
    }
}

inline void nc_hipblas_check(hipblasStatus_t st, const char* what) {
    if (st != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("NemoChonk hipBLAS error (") + what + "): " + std::to_string((int)st));
    }
}

inline bool read_sysfs_u64(const std::string& path, size_t& out) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    unsigned long long v = 0ull;
    if (!(f >> v)) return false;
    out = (size_t)v;
    return true;
}

inline size_t read_host_mem_available_bytes() {
    std::ifstream f("/proc/meminfo");
    if (!f.is_open()) return 0u;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kb = 0ull;
            if (std::sscanf(line.c_str(), "MemAvailable: %llu", &kb) == 1) {
                return (size_t)kb * 1024u;
            }
            break;
        }
    }
    return 0u;
}

inline void read_rocm_gtt_info(const hipDeviceProp_t& prop, size_t& gtt_total_b, size_t& gtt_used_b) {
    gtt_total_b = 0u;
    gtt_used_b = 0u;
    DIR* dir = opendir("/sys/class/drm");
    if (!dir) return;
    char pci_prefix[32];
    std::snprintf(pci_prefix, sizeof(pci_prefix), "PCI_SLOT_NAME=%04x:%02x:%02x.",
                  prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
    size_t fallback_total = 0u;
    size_t fallback_used = 0u;
    struct dirent* ent = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        const char* name = ent->d_name;
        if (std::strncmp(name, "card", 4) != 0) continue;
        if (std::strchr(name, '-') != nullptr) continue;
        std::string dev_dir = std::string("/sys/class/drm/") + name + "/device/";
        size_t tot = 0u, used = 0u;
        if (!read_sysfs_u64(dev_dir + "mem_info_gtt_total", tot) || tot == 0u) continue;
        (void)read_sysfs_u64(dev_dir + "mem_info_gtt_used", used);
        if (fallback_total == 0u) {
            fallback_total = tot;
            fallback_used = used;
        }
        std::ifstream ue(dev_dir + "uevent");
        std::string line;
        bool matched = false;
        while (std::getline(ue, line)) {
            if (line.rfind(pci_prefix, 0) == 0) {
                matched = true;
                break;
            }
        }
        if (matched) {
            gtt_total_b = tot;
            gtt_used_b = used;
            closedir(dir);
            return;
        }
    }
    closedir(dir);
    gtt_total_b = fallback_total;
    gtt_used_b = fallback_used;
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
#ifdef WARPGRID_USE_IO_URING
    if (cold_ring_ready) {
        io_uring_queue_exit(&cold_ring);
        cold_ring_ready = false;
    }
#endif
    if (h_cold_stage_pinned) {
        (void)hipHostFree(h_cold_stage_pinned);
        h_cold_stage_pinned = nullptr;
    }
    if (h_cold_ids_pinned) {
        (void)hipHostFree(h_cold_ids_pinned);
        h_cold_ids_pinned = nullptr;
    }
    if (h_cold_slots_pinned) {
        (void)hipHostFree(h_cold_slots_pinned);
        h_cold_slots_pinned = nullptr;
    }
    if (h_verify_logits_pinned) {
        (void)hipHostFree(h_verify_logits_pinned);
        h_verify_logits_pinned = nullptr;
    }
    for (int fd : cold_shard_fds) {
        if (fd >= 0) ::close(fd);
    }
    cold_shard_fds.clear();
    for (auto& sl : slots) {
        if (sl.decode_graph_exec) (void)hipGraphExecDestroy(sl.decode_graph_exec);
        if (sl.decode_graph) (void)hipGraphDestroy(sl.decode_graph);
        for (int i = 0; i <= kMaxVerifyT; ++i) {
            if (sl.verify_graph_execs[i]) (void)hipGraphExecDestroy(sl.verify_graph_execs[i]);
            if (sl.verify_graphs[i]) (void)hipGraphDestroy(sl.verify_graphs[i]);
            if (sl.verify_logits_graph_execs[i]) (void)hipGraphExecDestroy(sl.verify_logits_graph_execs[i]);
            if (sl.verify_logits_graphs[i]) (void)hipGraphDestroy(sl.verify_logits_graphs[i]);
            if (sl.tree_verify_graph_execs[i]) (void)hipGraphExecDestroy(sl.tree_verify_graph_execs[i]);
            if (sl.tree_verify_graphs[i]) (void)hipGraphDestroy(sl.tree_verify_graphs[i]);
            if (sl.tree_verify_logits_graph_execs[i]) (void)hipGraphExecDestroy(sl.tree_verify_logits_graph_execs[i]);
            if (sl.tree_verify_logits_graphs[i]) (void)hipGraphDestroy(sl.tree_verify_logits_graphs[i]);
        }
        for (int i = 0; i < kMaxVerifyT; ++i) {
            if (sl.mtp_draft_graph_execs[i]) (void)hipGraphExecDestroy(sl.mtp_draft_graph_execs[i]);
            if (sl.mtp_draft_graphs[i]) (void)hipGraphDestroy(sl.mtp_draft_graphs[i]);
            if (sl.mtp_sampled_draft_graph_execs[i]) (void)hipGraphExecDestroy(sl.mtp_sampled_draft_graph_execs[i]);
            if (sl.mtp_sampled_draft_graphs[i]) (void)hipGraphDestroy(sl.mtp_sampled_draft_graphs[i]);
        }
        for (int i = 0; i <= kMaxMtpTreeNodes; ++i) {
            if (sl.mtp_tree_draft_graph_execs[i]) (void)hipGraphExecDestroy(sl.mtp_tree_draft_graph_execs[i]);
            if (sl.mtp_tree_draft_graphs[i]) (void)hipGraphDestroy(sl.mtp_tree_draft_graphs[i]);
        }
        for (int t = 0; t <= kMaxVerifyT; ++t) {
            for (int b = 0; b < kMaxVerifyT; ++b) {
                if (sl.mtp_chain_graph_execs[t][b]) (void)hipGraphExecDestroy(sl.mtp_chain_graph_execs[t][b]);
                if (sl.mtp_chain_graphs[t][b]) (void)hipGraphDestroy(sl.mtp_chain_graphs[t][b]);
            }
        }
    }
    for (auto& ge : batch_graph_execs) {
        if (ge) (void)hipGraphExecDestroy(ge);
    }
    for (auto& g : batch_graphs) {
        if (g) (void)hipGraphDestroy(g);
    }
    for (void* p : owned_allocs) {
        if (p) (void)hipFree(p);
    }
    owned_allocs.clear();
    alloc_sizes.clear();
    total_gpu_alloc_bytes = 0;
    if (hipblas) (void)hipblasDestroy(hipblas);
    if (cold_router_event) (void)hipEventDestroy(cold_router_event);
    if (stream) (void)hipStreamDestroy(stream);
}

void* NemoChonkModel::gpu_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    int dev = 0;
    int integrated = 0;
    bool is_integrated = (hipGetDevice(&dev) == hipSuccess &&
                          hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess &&
                          integrated != 0);
    if (is_integrated) {
        size_t free_b = 0u, total_b = 0u;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
            nemochonk_rocm_uma_should_spill_managed(true, free_b, bytes)) {
            if (hipMallocManaged(&p, bytes) == hipSuccess) {
                owned_allocs.push_back(p);
                alloc_sizes[p] = bytes;
                total_gpu_alloc_bytes += bytes;
                return p;
            }
            p = nullptr;
        }
    }
    hipError_t err = hipMalloc(&p, bytes);
    if (err != hipSuccess && is_integrated) {
        err = hipMallocManaged(&p, bytes);
    }
    nc_hip_check(err, "hipMalloc");
    owned_allocs.push_back(p);
    alloc_sizes[p] = bytes;
    total_gpu_alloc_bytes += bytes;
    return p;
}

void NemoChonkModel::gpu_free(void* ptr) {
    if (!ptr) return;
    auto it = std::find(owned_allocs.begin(), owned_allocs.end(), ptr);
    if (it != owned_allocs.end()) {
        owned_allocs.erase(it);
    }
    auto sit = alloc_sizes.find(ptr);
    if (sit != alloc_sizes.end()) {
        total_gpu_alloc_bytes = (total_gpu_alloc_bytes >= sit->second) ? (total_gpu_alloc_bytes - sit->second) : 0u;
        alloc_sizes.erase(sit);
    }
    (void)hipFree(ptr);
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
    } else if (ti.dtype == "F16") {
        std::vector<uint16_t> raw(total);
        st.read_into(name, raw.data(), total * sizeof(uint16_t));
        for (size_t i = 0; i < count; ++i) host[i] = nemochonk_f16_bits_to_f32(raw[start + i]);
    } else {
        throw std::runtime_error("Unsupported dtype for f32 upload (" + name + "): " + ti.dtype);
    }
    float* d = reinterpret_cast<float*>(gpu_alloc(count * sizeof(float)));
    nc_hip_check(hipMemcpy(d, host.data(), count * sizeof(float), hipMemcpyHostToDevice), "upload_f32");
    return d;
}

__hip_bfloat16* NemoChonkModel::upload_bf16_from_tensor(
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
        __hip_bfloat16* d = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(elem_count * sizeof(__hip_bfloat16)));
        nc_hip_check(hipMemcpy(d, host.data(), elem_count * sizeof(__hip_bfloat16), hipMemcpyHostToDevice), "upload_bf16");
        return d;
    }
    if (ti.dtype == "F16") {
        std::vector<uint16_t> raw(elem_count);
        if (elem_start == 0 && elem_count == total) {
            st.read_into(name, raw.data(), elem_count * sizeof(uint16_t));
        } else {
            st.read_slice(name, elem_start * sizeof(uint16_t), raw.data(), elem_count * sizeof(uint16_t));
        }
        std::vector<uint16_t> host(elem_count);
        for (size_t i = 0; i < elem_count; ++i) {
            host[i] = nemochonk_f32_to_bf16_bits(nemochonk_f16_bits_to_f32(raw[i]));
        }
        __hip_bfloat16* d = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(elem_count * sizeof(__hip_bfloat16)));
        nc_hip_check(hipMemcpy(d, host.data(), elem_count * sizeof(__hip_bfloat16), hipMemcpyHostToDevice), "upload_bf16_from_f16");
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
        __hip_bfloat16* d = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(elem_count * sizeof(__hip_bfloat16)));
        nc_hip_check(hipMemcpy(d, host.data(), elem_count * sizeof(__hip_bfloat16), hipMemcpyHostToDevice), "upload_bf16_from_f32");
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
    if (st.has(base_name + ".trellis")) {
        if (st.has(base_name + ".mcg")) {
            throw std::runtime_error("Unsupported EXL3 mcg codebook (mul1 required): " + base_name);
        }
        const auto& mt = st.info(base_name + ".trellis");
        if (mt.shape.size() != 3) {
            throw std::runtime_error("Expected 3D EXL3 trellis: " + base_name);
        }
        uint32_t bits_x2 = exl3_bits_x2_from_trellis_dim2(mt.shape[2], base_name);
        size_t t_bytes = exl3_matrix_trellis_bytes((uint32_t)local_rows, (uint32_t)cols, bits_x2);
        std::vector<uint8_t> h_t(t_bytes);
        std::vector<uint16_t> h_suh((size_t)cols);
        std::vector<uint16_t> h_svh((size_t)local_rows);
        st.read_into(base_name + ".trellis", h_t.data(), h_t.size());
        st.read_into(base_name + ".suh", h_suh.data(), h_suh.size() * sizeof(uint16_t));
        st.read_into(base_name + ".svh", h_svh.data(), h_svh.size() * sizeof(uint16_t));
        w.exl3_bits_x2 = bits_x2;
        w.exl3_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(h_t.size()));
        w.exl3_suh = reinterpret_cast<uint16_t*>(gpu_alloc(h_suh.size() * sizeof(uint16_t)));
        w.exl3_svh = reinterpret_cast<uint16_t*>(gpu_alloc(h_svh.size() * sizeof(uint16_t)));
        nc_hip_check(hipMemcpy(w.exl3_trellis, h_t.data(), h_t.size(), hipMemcpyHostToDevice), "upload_exl3_t");
        nc_hip_check(hipMemcpy(w.exl3_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "upload_exl3_suh");
        nc_hip_check(hipMemcpy(w.exl3_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "upload_exl3_svh");
        has_exl3_weights = true;
        return w;
    }
    std::string w_name = base_name + ".weight";
    const auto& ti = st.info(w_name);
    if (ti.dtype == "F8_E4M3") {
        size_t n = (size_t)local_rows * (size_t)cols;
        std::vector<uint8_t> host(n);
        st.read_slice(w_name, (size_t)row_start * (size_t)cols, host.data(), n);
        w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(n));
        nc_hip_check(hipMemcpy(w.fp8, host.data(), n, hipMemcpyHostToDevice), "upload_fp8_rows");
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
            nc_hip_check(hipMemcpy(w.scale_u8, shost.data(), sn, hipMemcpyHostToDevice), "upload_fp8_su8_rows");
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
        nc_hip_check(hipMemcpy(w.fp8, q_fp8.data(), q_fp8.size(), hipMemcpyHostToDevice), "upload_fast_fp8_rows");
        nc_hip_check(hipMemcpy(w.scale_u8, q_scale_u8.data(), q_scale_u8.size(), hipMemcpyHostToDevice), "upload_fast_fp8_su8_rows");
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
        nc_hip_check(hipMemcpy(w.fp8, sliced.data(), sliced.size(), hipMemcpyHostToDevice), "upload_fp8_cols");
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
            nc_hip_check(hipMemcpy(w.scale_u8, ssliced.data(), ssliced.size(), hipMemcpyHostToDevice), "upload_fp8_su8_cols");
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
            nc_hip_check(hipMemcpy(w.scale_f32, ssliced.data(), ssliced.size() * sizeof(float), hipMemcpyHostToDevice), "upload_fp8_sf32_cols");
        }
    } else {
        std::vector<uint16_t> full((size_t)rows * (size_t)total_cols);
        if (ti.dtype == "F16") {
            std::vector<uint16_t> hraw((size_t)rows * (size_t)total_cols);
            st.read_into(w_name, hraw.data(), hraw.size() * sizeof(uint16_t));
            for (size_t i = 0; i < hraw.size(); ++i) {
                full[i] = nemochonk_f32_to_bf16_bits(nemochonk_f16_bits_to_f32(hraw[i]));
            }
        } else if (ti.dtype == "F32") {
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
            nc_hip_check(hipMemcpy(w.fp8, q_fp8.data(), q_fp8.size(), hipMemcpyHostToDevice), "upload_fast_fp8_cols");
            nc_hip_check(hipMemcpy(w.scale_u8, q_scale_u8.data(), q_scale_u8.size(), hipMemcpyHostToDevice), "upload_fast_fp8_su8_cols");
        } else {
            w.bf16 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sliced.size() * sizeof(__hip_bfloat16)));
            nc_hip_check(hipMemcpy(w.bf16, sliced.data(), sliced.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice), "upload_bf16_cols");
        }
    }
    return w;
}

NemoChonkLinearWeight NemoChonkModel::concat_linear_rows(const std::vector<const NemoChonkLinearWeight*>& parts) {
    NemoChonkLinearWeight out;
    if (parts.empty()) return out;
    const int cols = parts[0]->cols;
    const bool mxfp8 = parts[0]->is_mxfp8();
    const bool has_f32 = parts[0]->scale_f32 != nullptr;
    int total_rows = 0;
    for (const auto* p : parts) {
        if (p->is_exl3() || p->cols != cols || p->is_mxfp8() != mxfp8 || (p->scale_f32 != nullptr) != has_f32) {
            return out;
        }
        total_rows += p->rows;
    }
    out.rows = total_rows;
    out.cols = cols;
    if (mxfp8) {
        out.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)total_rows * (size_t)cols));
        int s_cols = cols / 32;
        if (has_f32) {
            out.scale_f32 = reinterpret_cast<float*>(gpu_alloc((size_t)total_rows * (size_t)s_cols * sizeof(float)));
        } else {
            out.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)total_rows * (size_t)s_cols));
        }
        size_t r_off = 0;
        for (const auto* p : parts) {
            nc_hip_check(hipMemcpy(out.fp8 + r_off * (size_t)cols, p->fp8, (size_t)p->rows * (size_t)cols, hipMemcpyDeviceToDevice), "concat_fp8");
            if (has_f32) {
                nc_hip_check(hipMemcpy(out.scale_f32 + r_off * (size_t)s_cols, p->scale_f32, (size_t)p->rows * (size_t)s_cols * sizeof(float), hipMemcpyDeviceToDevice), "concat_sf32");
            } else {
                nc_hip_check(hipMemcpy(out.scale_u8 + r_off * (size_t)s_cols, p->scale_u8, (size_t)p->rows * (size_t)s_cols, hipMemcpyDeviceToDevice), "concat_su8");
            }
            r_off += (size_t)p->rows;
        }
    } else {
        out.bf16 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)total_rows * (size_t)cols * sizeof(__hip_bfloat16)));
        size_t r_off = 0;
        for (const auto* p : parts) {
            nc_hip_check(hipMemcpy(out.bf16 + r_off * (size_t)cols, p->bf16, (size_t)p->rows * (size_t)cols * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice), "concat_bf16");
            r_off += (size_t)p->rows;
        }
    }
    auto release_ptr = [&](void* ptr) {
        if (!ptr) return;
        if (std::find(owned_allocs.begin(), owned_allocs.end(), ptr) != owned_allocs.end()) {
            gpu_free(ptr);
        }
    };
    for (const auto* p : parts) {
        release_ptr(p->bf16);
        release_ptr(p->fp8);
        release_ptr(p->scale_f32);
        release_ptr(p->scale_u8);
    }
    return out;
}

void NemoChonkModel::load(const std::string& model_path, int max_seq, int chunk, int n_slots) {
    if (tp_size > 1) {
        throw std::runtime_error("NemoChonk ROCm backend supports TP=1 only");
    }
    auto t0 = std::chrono::steady_clock::now();
    cfg = NemoChonkConfig::load_from_dir(model_path);
    tp_plan = NemoChonkTpPlan::make(cfg, 1, 0);

    nc_hip_check(hipStreamCreate(&stream), "hipStreamCreate");
    nc_hip_check(hipEventCreateWithFlags(&cold_router_event, hipEventDisableTiming), "hipEventCreate");
    nc_hipblas_check(hipblasCreate(&hipblas), "hipblasCreate");
    nc_hipblas_check(hipblasSetStream(hipblas, stream), "hipblasSetStream");

    SafetensorsFile st;
    st.open(model_path);
    const bool is_hf = st.has("model.language_model.layers.0.attention_norm.weight");
    const bool will_load_df2 = !dflash2_dir.empty() && NemoChonkDFlash2Config::is_dflash2_dir(dflash2_dir);
    SafetensorsFile ext_mtp_st;
    const bool has_ext_mtp = !will_load_df2 && !dflash2_dir.empty();
    if (has_ext_mtp) {
        ext_mtp_st.open(dflash2_dir);
    }
    const SafetensorsFile& mst = has_ext_mtp ? ext_mtp_st : st;
    const bool mtp_is_hf = mst.has("mtp.fc.weight") || mst.has("mtp.fc.trellis");
    const bool will_load_mtp = !will_load_df2 && (cfg.mtp.enabled || has_ext_mtp) && draft_k > 0 &&
                               (mtp_is_hf || mst.has("mtp_linear.weight") || mst.has("mtp_linear.trellis"));
    int32_t mtp_nexp = cfg.moe.num_experts;
    if (will_load_mtp) {
        const std::string mtp_mp = mtp_is_hf ? "mtp.layers.0" : "mtp_layers.0";
        const std::string mtp_mfp = mtp_is_hf ? (mtp_mp + ".ffn") : mtp_mp;
        const std::string mtp_gate_key = mtp_mfp + ".gate.weight";
        if (mst.has(mtp_gate_key)) {
            const auto& gm = mst.info(mtp_gate_key);
            if (!gm.shape.empty() && gm.shape[0] > 0) mtp_nexp = (int32_t)gm.shape[0];
        }
    }
    const auto mtp_ep = nemochonk_mtp_expert_plan(mtp_nexp, cfg.moe.num_experts, tp_size, tp_rank);
    size_t df2_extra_bytes = 0;
    if (will_load_df2) {
        const auto dc = NemoChonkDFlash2Config::load_from_dir(dflash2_dir);
        const size_t kv_dim = (size_t)dc.num_kv_heads * (size_t)dc.head_dim;
        size_t kv_per_slot = 0;
        for (int l = 0; l < dc.num_layers; ++l) {
            const int cap = nemochonk_dflash2_kv_cap(dc.layer_window(l) > 0, dc.sliding_window, max_seq);
            kv_per_slot += (size_t)cap * kv_dim * 4u;
        }
        df2_extra_bytes = (2200ull << 20) + (size_t)std::max(1, n_slots) * kv_per_slot;
    }

    auto first_exp_tname = [&](const char* sfx) -> std::string {
        for (size_t b = 0; b < cfg.blocks.size(); ++b) {
            const auto& sp = cfg.blocks[b];
            if (sp.ffn != NemoChonkFfnType::MoE) continue;
            if (is_hf) {
                return "model.language_model.layers." + std::to_string(b) + ".ffn.experts.0." + sfx;
            }
            return find_block_tensor(st, sp.mixer_sublayer, sp.ffn_sublayer, std::string("experts.0.") + sfx);
        }
        return {};
    };
    std::string sample_w1_tr = first_exp_tname("w1.trellis");
    const bool routed_is_exl3 = !sample_w1_tr.empty() && st.has(sample_w1_tr);
    uint32_t max_w1_bx2 = 0u, max_w2_bx2 = 0u;
    uint32_t max_exl3_inter = 0u;
    size_t exact_full_exp_b = 0u;
    size_t mtp_resident_exp_b = 0u;
    size_t dyn_slot_all_layers_b_scanned = 0u;
    std::vector<size_t> per_exp_across_layers((size_t)tp_plan.e_count, 0u);
    if (routed_is_exl3) {
        auto scan_layer_experts = [&](const SafetensorsFile& src_st, auto&& tname_fn) {
            size_t layer_max_w1_b = 0u, layer_max_w2_b = 0u;
            uint32_t layer_max_inter = 0u;
            for (int le = 0; le < tp_plan.e_count; ++le) {
                const int ge = tp_plan.e_start + le;
                const std::string k1 = tname_fn(ge, "w1.trellis");
                const std::string k2 = tname_fn(ge, "w2.trellis");
                const std::string k1_svh = tname_fn(ge, "w1.svh");
                const std::string k2_suh = tname_fn(ge, "w2.suh");
                const auto& i1 = src_st.info(k1);
                const auto& i2 = src_st.info(k2);
                const uint32_t b1 = exl3_bits_x2_from_trellis_dim2(i1.shape[2], k1);
                const uint32_t b2 = exl3_bits_x2_from_trellis_dim2(i2.shape[2], k2);
                const uint32_t Ie = exl3_validate_expert_hidden_dim(
                    i1.shape, i2.shape, src_st.info(k1_svh).shape, src_st.info(k2_suh).shape,
                    (uint32_t)cfg.moe.expert_latent_dim, k1);
                if (b1 > max_w1_bx2) max_w1_bx2 = b1;
                if (b2 > max_w2_bx2) max_w2_bx2 = b2;
                if (Ie > max_exl3_inter) max_exl3_inter = Ie;
                if (Ie > layer_max_inter) layer_max_inter = Ie;
                const size_t w1_b = exl3_matrix_trellis_bytes(Ie, (uint32_t)cfg.moe.expert_latent_dim, b1);
                const size_t w2_b = exl3_matrix_trellis_bytes((uint32_t)cfg.moe.expert_latent_dim, Ie, b2);
                if (w1_b > layer_max_w1_b) layer_max_w1_b = w1_b;
                if (w2_b > layer_max_w2_b) layer_max_w2_b = w2_b;
                const size_t suh_svh_b = ((size_t)cfg.moe.expert_latent_dim + (size_t)Ie) * 2u * sizeof(uint16_t);
                const size_t eb = w1_b + w2_b + suh_svh_b;
                per_exp_across_layers[(size_t)le] += eb;
                exact_full_exp_b += eb;
            }
            dyn_slot_all_layers_b_scanned +=
                layer_max_w1_b + layer_max_w2_b +
                ((size_t)cfg.moe.expert_latent_dim + (size_t)layer_max_inter) * 2u * sizeof(uint16_t);
        };
        for (size_t b = 0; b < cfg.blocks.size(); ++b) {
            const auto& sp = cfg.blocks[b];
            if (sp.ffn != NemoChonkFfnType::MoE) continue;
            if (expert_bank_layer_start >= 0 && ((int)b < expert_bank_layer_start || (int)b > expert_bank_layer_end)) continue;
            scan_layer_experts(st, [&](int ge, const char* sfx) -> std::string {
                if (is_hf) {
                    return "model.language_model.layers." + std::to_string(b) + ".ffn.experts." + std::to_string(ge) + "." + sfx;
                }
                return find_block_tensor(st, sp.mixer_sublayer, sp.ffn_sublayer, "experts." + std::to_string(ge) + "." + sfx);
            });
        }
        has_exl3_weights = true;
    }
    if (will_load_mtp) {
        const std::string mtp_mp = mtp_is_hf ? "mtp.layers.0" : "mtp_layers.0";
        const std::string mtp_mfp = mtp_is_hf ? (mtp_mp + ".ffn") : mtp_mp;
        const std::string mtp_pfx = mtp_mfp + ".experts.";
        if (mst.has(mtp_pfx + std::to_string(mtp_ep.e_start) + ".w1.trellis")) {
            for (int le = 0; le < mtp_ep.e_count; ++le) {
                const int ge = mtp_ep.e_start + le;
                const std::string k1 = mtp_pfx + std::to_string(ge) + ".w1.trellis";
                const std::string k2 = mtp_pfx + std::to_string(ge) + ".w2.trellis";
                const std::string k1_svh = mtp_pfx + std::to_string(ge) + ".w1.svh";
                const std::string k2_suh = mtp_pfx + std::to_string(ge) + ".w2.suh";
                const auto& i1 = mst.info(k1);
                const auto& i2 = mst.info(k2);
                const uint32_t b1 = exl3_bits_x2_from_trellis_dim2(i1.shape[2], k1);
                const uint32_t b2 = exl3_bits_x2_from_trellis_dim2(i2.shape[2], k2);
                const uint32_t Ie = exl3_validate_expert_hidden_dim(
                    i1.shape, i2.shape, mst.info(k1_svh).shape, mst.info(k2_suh).shape,
                    (uint32_t)cfg.moe.expert_latent_dim, k1);
                const size_t suh_svh_b = ((size_t)cfg.moe.expert_latent_dim + (size_t)Ie) * 2u * sizeof(uint16_t);
                mtp_resident_exp_b +=
                    exl3_matrix_trellis_bytes(Ie, (uint32_t)cfg.moe.expert_latent_dim, b1) +
                    exl3_matrix_trellis_bytes((uint32_t)cfg.moe.expert_latent_dim, Ie, b2) +
                    suh_svh_b;
            }
        } else {
            const auto mtp_mxfp4 = NemoChonkColdMoePlan::make(
                mtp_ep.e_count, 0, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, cfg.moe.num_experts_per_tok);
            mtp_resident_exp_b = (size_t)mtp_ep.e_count * mtp_mxfp4.raw_expert_bytes;
        }
    }

    size_t vram_free_b = 0, vram_total_b = 0;
    (void)hipMemGetInfo(&vram_free_b, &vram_total_b);
    int cur_dev = 0;
    hipDeviceProp_t cur_prop{};
    bool is_integrated = false;
    size_t gtt_total_b = 0u, gtt_used_b = 0u;
    if (hipGetDevice(&cur_dev) == hipSuccess && hipGetDeviceProperties(&cur_prop, cur_dev) == hipSuccess) {
        is_integrated = (cur_prop.integrated != 0);
        if (is_integrated) {
            read_rocm_gtt_info(cur_prop, gtt_total_b, gtt_used_b);
        }
    }
    size_t host_avail_b = is_integrated ? read_host_mem_available_bytes() : 0u;
    const char* env_vram_gb = std::getenv("WARPGRID_VRAM_BUDGET_GB");
    size_t vram_budget_b = nemochonk_rocm_uma_vram_budget_bytes(
        vram_free_b, vram_total_b, is_integrated, gtt_total_b, gtt_used_b, env_vram_gb, host_avail_b);
    if (is_integrated && gtt_total_b > gtt_used_b && !(env_vram_gb && env_vram_gb[0] != '\0')) {
        const size_t base_vram = (vram_free_b > 0u) ? vram_free_b : vram_total_b;
        if (vram_budget_b > base_vram) {
            std::fprintf(stderr,
                         "[nemochonk-rocm] UMA APU: vram_free=%.2f GiB + gtt_headroom=%.2f GiB -> budget=%.2f GiB\n",
                         (double)base_vram / (double)(1ull << 30),
                         (double)(vram_budget_b - base_vram) / (double)(1ull << 30),
                         (double)vram_budget_b / (double)(1ull << 30));
        }
    }
    int req_cold_pct = cold_moe_pct;
    if (const char* env_pct = std::getenv("WARPGRID_NEMOCHONK_COLD_PCT")) {
        int v = std::atoi(env_pct);
        if (v >= 0 && v <= 100) req_cold_pct = v;
    }
    int env_dyn_override = 0;
    if (const char* env_dyn = std::getenv("WARPGRID_NEMOCHONK_DYN_SLOTS")) {
        int v = std::atoi(env_dyn);
        if (v >= 16) env_dyn_override = v;
    }
    if (routed_is_exl3) {
        const int plan_inter = (max_exl3_inter > 0u) ? (int)max_exl3_inter : cfg.moe.expert_hidden_dim;
        const int k_min = std::max(std::max(16, env_dyn_override), cfg.moe.num_experts_per_tok);
        auto base_exl3 = NemoChonkColdMoePlan::make_exl3(
            tp_plan.e_count, req_cold_pct, plan_inter, cfg.moe.expert_latent_dim,
            max_w1_bx2, max_w2_bx2, k_min);
        int n_moe_layers = 0;
        for (size_t b = 0; b < cfg.blocks.size(); ++b) {
            if (cfg.blocks[b].ffn != NemoChonkFfnType::MoE) continue;
            if (expert_bank_layer_start >= 0 && ((int)b < expert_bank_layer_start || (int)b > expert_bank_layer_end)) continue;
            ++n_moe_layers;
        }
        if (n_moe_layers <= 0) n_moe_layers = 1;
        const size_t non_exp = nemochonk_estimate_non_expert_bytes(cfg, tp_plan, true, will_load_mtp);
        const size_t kv_b = (size_t)std::max(1, n_slots) * nemochonk_estimate_kv_bytes_per_slot(cfg, max_seq);
        const size_t fixed_b = non_exp + kv_b + df2_extra_bytes + mtp_resident_exp_b + (6ull << 30);
        const size_t full_exp_b = exact_full_exp_b;
        std::vector<size_t> prefix_exp_b((size_t)tp_plan.e_count + 1u, 0u);
        for (int le = 0; le < tp_plan.e_count; ++le) {
            prefix_exp_b[(size_t)le + 1u] = prefix_exp_b[(size_t)le] + per_exp_across_layers[(size_t)le];
        }
        const size_t dyn_slot_all_layers_b = (dyn_slot_all_layers_b_scanned > 0u)
            ? dyn_slot_all_layers_b_scanned
            : ((size_t)n_moe_layers * base_exl3.raw_expert_bytes);
        if (req_cold_pct <= 0 && (vram_budget_b == 0 || fixed_b + full_exp_b <= vram_budget_b)) {
            cold_plan = base_exl3;
        } else {
            size_t avail = (vram_budget_b > fixed_b) ? (vram_budget_b - fixed_b) : 0u;
            const size_t min_dyn_b = (size_t)k_min * dyn_slot_all_layers_b;
            int max_hot = 0;
            if (avail > min_dyn_b) {
                const size_t hot_budget = avail - min_dyn_b;
                for (int h = 1; h <= tp_plan.e_count; ++h) {
                    if (prefix_exp_b[(size_t)h] <= hot_budget) max_hot = h;
                    else break;
                }
            }
            auto fit_dyn = [&](int n_hot, int n_cold) -> int {
                const size_t hot_b = prefix_exp_b[(size_t)std::clamp(n_hot, 0, tp_plan.e_count)];
                int dyn_fit = (avail > hot_b && dyn_slot_all_layers_b > 0u)
                    ? (int)((avail - hot_b) / dyn_slot_all_layers_b)
                    : k_min;
                dyn_fit = std::clamp(dyn_fit, k_min, std::max(k_min, n_cold));
                if (env_dyn_override > 0) dyn_fit = std::min(n_cold, env_dyn_override);
                return dyn_fit;
            };
            if (req_cold_pct <= 0) {
                int target_cold = tp_plan.e_count - max_hot;
                int eff_pct = std::clamp((target_cold * 100 + tp_plan.e_count - 1) / tp_plan.e_count, 1, 100);
                auto upgraded = NemoChonkColdMoePlan::make_exl3(
                    tp_plan.e_count, eff_pct, plan_inter, cfg.moe.expert_latent_dim,
                    max_w1_bx2, max_w2_bx2, k_min);
                cold_plan = NemoChonkColdMoePlan::make_exl3(
                    tp_plan.e_count, eff_pct, plan_inter, cfg.moe.expert_latent_dim,
                    max_w1_bx2, max_w2_bx2, fit_dyn(upgraded.n_hot, upgraded.n_cold));
            } else if (prefix_exp_b[(size_t)base_exl3.n_hot] + (size_t)base_exl3.n_dyn_slots * dyn_slot_all_layers_b <= avail) {
                cold_plan = NemoChonkColdMoePlan::make_exl3(
                    tp_plan.e_count, base_exl3.cold_pct, plan_inter, cfg.moe.expert_latent_dim,
                    max_w1_bx2, max_w2_bx2, fit_dyn(base_exl3.n_hot, base_exl3.n_cold));
            } else {
                int target_cold = tp_plan.e_count - max_hot;
                int eff_pct = std::clamp((target_cold * 100 + tp_plan.e_count - 1) / tp_plan.e_count, 1, 100);
                auto upgraded = NemoChonkColdMoePlan::make_exl3(
                    tp_plan.e_count, eff_pct, plan_inter, cfg.moe.expert_latent_dim,
                    max_w1_bx2, max_w2_bx2, k_min);
                cold_plan = NemoChonkColdMoePlan::make_exl3(
                    tp_plan.e_count, eff_pct, plan_inter, cfg.moe.expert_latent_dim,
                    max_w1_bx2, max_w2_bx2, fit_dyn(upgraded.n_hot, upgraded.n_cold));
            }
        }
    } else {
        const size_t mtp_non_exp_b = will_load_mtp
            ? (nemochonk_estimate_non_expert_bytes(cfg, tp_plan, fast_fp8, true) -
               nemochonk_estimate_non_expert_bytes(cfg, tp_plan, fast_fp8, false))
            : 0u;
        cold_plan = nemochonk_auto_cold_moe_plan(
            cfg, tp_plan, req_cold_pct, vram_budget_b, max_seq, std::max(1, n_slots),
            fast_fp8, false, std::max(cfg.moe.num_experts_per_tok, env_dyn_override),
            will_load_df2 || will_load_mtp || spec_ngram, kMaxVerifyT,
            df2_extra_bytes + mtp_non_exp_b + mtp_resident_exp_b);
        if (env_dyn_override > 0 && cold_plan.n_cold > 0) {
            cold_plan = NemoChonkColdMoePlan::make(
                tp_plan.e_count, cold_plan.cold_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                std::min(cold_plan.n_cold, env_dyn_override));
        }
    }
    if (cold_plan.n_cold > 0) use_cuda_graph = false;

    max_seq_len = max_seq;
    max_chunk = (cold_plan.n_cold > 0 || max_seq > 65536) ? std::min(chunk, 512) : chunk;
    max_batch_tokens = max_chunk;
    max_slots = std::max(1, n_slots);
    max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    num_kv_blocks = max_blocks_per_seq * max_slots;
    num_snapshots = 0;
    slot_block_table.assign((size_t)max_slots, {});
    slot_prefilled_pos.assign((size_t)max_slots, 0);
    slot_saved_blocks.assign((size_t)max_slots, 0);

    size_t mtp_shard_offset = 0;
    if (cold_plan.n_cold > 0) {
        const size_t n_main = st.shard_count();
        const size_t n_ext = has_ext_mtp ? ext_mtp_st.shard_count() : 0;
        cold_shard_fds.resize(n_main + n_ext, -1);
        for (size_t si = 0; si < n_main; ++si) {
            int fd = ::open(st.shard_path(si).c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("Cannot open safetensors shard for Cold-MoE: " + st.shard_path(si));
            cold_shard_fds[si] = fd;
        }
        if (has_ext_mtp) {
            mtp_shard_offset = n_main;
            for (size_t si = 0; si < n_ext; ++si) {
                int fd = ::open(ext_mtp_st.shard_path(si).c_str(), O_RDONLY);
                if (fd < 0) throw std::runtime_error("Cannot open MTP safetensors shard for Cold-MoE: " + ext_mtp_st.shard_path(si));
                cold_shard_fds[n_main + si] = fd;
            }
        }
        cold_stage_slots = std::max(1, std::min(cold_plan.n_dyn_slots, kColdStageBatch));
        nc_hip_check(
            hipHostMalloc(reinterpret_cast<void**>(&h_cold_stage_pinned), (size_t)cold_stage_slots * cold_plan.aligned_expert_bytes),
            "hipHostMalloc_cold_stage");
        const int cold_tmax = std::max({max_chunk, kMaxVerifyT, max_slots, kMaxPackedVerifyRows});
        nc_hip_check(
            hipHostMalloc(reinterpret_cast<void**>(&h_cold_ids_pinned), (size_t)cold_tmax * (size_t)cfg.moe.num_experts_per_tok * sizeof(int32_t)),
            "hipHostMalloc_cold_ids");
        nc_hip_check(
            hipHostMalloc(reinterpret_cast<void**>(&h_cold_slots_pinned), (size_t)cold_tmax * (size_t)cfg.moe.num_experts_per_tok * sizeof(int32_t)),
            "hipHostMalloc_cold_slots");
#ifdef WARPGRID_USE_IO_URING
        if (io_uring_queue_init(256, &cold_ring, 0) == 0) {
            cold_ring_ready = true;
        }
#endif
    }

    const int D = cfg.dim;
    auto resolve_block_linear_base = [&](const SafetensorsFile& s, int ms, int fs, const std::string& base_sfx) -> std::string {
        std::string kw = find_block_tensor(s, ms, fs, base_sfx + ".weight");
        if (!kw.empty()) return kw.substr(0, kw.size() - std::strlen(".weight"));
        std::string kt = find_block_tensor(s, ms, fs, base_sfx + ".trellis");
        if (!kt.empty()) return kt.substr(0, kt.size() - std::strlen(".trellis"));
        return {};
    };

    if (st.has("model.language_model.embed_tokens.trellis")) {
        const auto& et = st.info("model.language_model.embed_tokens.trellis");
        const auto& es = st.info("model.language_model.embed_tokens.signs");
        if (et.shape.size() != 2 || es.shape.size() != 2) {
            throw std::runtime_error("Expected 2D EXL3 embed_tokens trellis and signs");
        }
        const size_t n_rows = (size_t)et.shape[0];
        const size_t row_words = (size_t)et.shape[1];
        const size_t signs_elems = (size_t)es.shape[0] * (size_t)es.shape[1];
        std::vector<uint16_t> h_trellis(n_rows * row_words);
        std::vector<uint16_t> h_signs(signs_elems);
        st.read_into("model.language_model.embed_tokens.trellis", h_trellis.data(), h_trellis.size() * sizeof(uint16_t));
        st.read_into("model.language_model.embed_tokens.signs", h_signs.data(), h_signs.size() * sizeof(uint16_t));
        std::vector<uint16_t> h_emb(n_rows * (size_t)D);
        exl3_decode_embedding_rows_bf16(h_trellis.data(), h_signs.data(), n_rows, (size_t)D, row_words, h_emb.data());
        d_tok_embeddings = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(h_emb.size() * sizeof(uint16_t)));
        nc_hip_check(hipMemcpy(d_tok_embeddings, h_emb.data(), h_emb.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "upload_exl3_embed");
        has_exl3_weights = true;
    } else {
        std::string emb_name = st.has("tok_embeddings.weight")
            ? "tok_embeddings.weight"
            : (st.has("mm_embeddings.tok_embeddings.weight")
                ? "mm_embeddings.tok_embeddings.weight"
                : "model.language_model.embed_tokens.weight");
        d_tok_embeddings = upload_bf16_from_tensor(st, emb_name);
    }
    d_final_read_logit = upload_f32_from_tensor(
        st, is_hf ? "model.language_model.wide_residual_readout.read_logit" : "wide_residual_readout.read_logit");
    d_final_norm = upload_bf16_from_tensor(
        st, is_hf ? "model.language_model.norm.weight" : "norm.weight");
    std::string lm_head_base = (st.has("output.weight") || st.has("output.trellis")) ? "output" : "lm_head";
    lm_head = upload_linear_rows(
        st, lm_head_base, cfg.vocab_size, cfg.dim, tp_plan.vocab_start, tp_plan.vocab_local,
        nemochonk_should_quantize_lm_head(fast_fp8, tp_plan.vocab_local, cfg.dim));

    blocks.resize(cfg.blocks.size());
    const int q_dim_loc = tp_plan.gdp_h_local * cfg.gdp.qk_head_dim;
    const int k_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const int v_dim_loc = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim;
    const int out_dim_loc = tp_plan.gdp_h_local * cfg.gdp.v_head_dim;
    const int dsa_q_dim_loc = tp_plan.dsa_h_local * cfg.head_dim;
    const int dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;

    auto load_routed_experts_rocm = [&](const SafetensorsFile& src_st, size_t shard_offset, NemoChonkBlockWeights& target,
                                        auto&& tname_fn, int e_start_loc, int e_count_loc, const NemoChonkColdMoePlan& layer_cold) {
        const int vram_slots = layer_cold.n_hot + layer_cold.n_dyn_slots;
        const std::string probe_t = tname_fn(e_start_loc, "w1.trellis");
        if (!probe_t.empty() && src_st.has(probe_t)) {
            std::vector<uint8_t> all_w1_bx2((size_t)e_count_loc, 0u);
            std::vector<uint8_t> all_w2_bx2((size_t)e_count_loc, 0u);
            std::vector<uint32_t> all_inter((size_t)e_count_loc, 0u);
            for (int le = 0; le < e_count_loc; ++le) {
                const int ge = e_start_loc + le;
                const std::string k1 = tname_fn(ge, "w1.trellis");
                const std::string k2 = tname_fn(ge, "w2.trellis");
                const std::string k1_svh = tname_fn(ge, "w1.svh");
                const std::string k2_suh = tname_fn(ge, "w2.suh");
                const auto& i1 = src_st.info(k1);
                const auto& i2 = src_st.info(k2);
                all_w1_bx2[(size_t)le] = (uint8_t)exl3_bits_x2_from_trellis_dim2(i1.shape[2], k1);
                all_w2_bx2[(size_t)le] = (uint8_t)exl3_bits_x2_from_trellis_dim2(i2.shape[2], k2);
                all_inter[(size_t)le] = exl3_validate_expert_hidden_dim(
                    i1.shape, i2.shape, src_st.info(k1_svh).shape, src_st.info(k2_suh).shape,
                    (uint32_t)cfg.moe.expert_latent_dim, k1);
            }
            const auto all_w1_layout = exl3_build_variable_expert_layout(
                (uint32_t)cfg.moe.expert_latent_dim, true, all_w1_bx2, all_inter);
            const auto all_w2_layout = exl3_build_variable_expert_layout(
                (uint32_t)cfg.moe.expert_latent_dim, false, all_w2_bx2, all_inter);
            std::vector<uint8_t> hot_w1_bx2(all_w1_bx2.begin(), all_w1_bx2.begin() + layer_cold.n_hot);
            std::vector<uint8_t> hot_w2_bx2(all_w2_bx2.begin(), all_w2_bx2.begin() + layer_cold.n_hot);
            std::vector<uint32_t> hot_inter(all_inter.begin(), all_inter.begin() + layer_cold.n_hot);
            const auto hot_w1_layout = exl3_build_variable_expert_layout(
                (uint32_t)cfg.moe.expert_latent_dim, true, hot_w1_bx2, hot_inter);
            const auto hot_w2_layout = exl3_build_variable_expert_layout(
                (uint32_t)cfg.moe.expert_latent_dim, false, hot_w2_bx2, hot_inter);

            const size_t l_w1_suh_b = (size_t)cfg.moe.expert_latent_dim * sizeof(uint16_t);
            const size_t l_w2_svh_b = (size_t)cfg.moe.expert_latent_dim * sizeof(uint16_t);

            target.exp_max_inter = all_w1_layout.max_inter;
            target.exp_var_inter = !all_w1_layout.is_uniform_inter;
            target.exp_w1_mixed = !all_w1_layout.is_uniform;
            target.exp_w2_mixed = !all_w2_layout.is_uniform;
            target.exp_w1_bits_x2 = all_w1_layout.is_uniform ? all_w1_layout.uniform_bits_x2 : 0u;
            target.exp_w1_stride_bytes = all_w1_layout.uniform_stride_bytes;
            target.exp_w2_bits_x2 = all_w2_layout.is_uniform ? all_w2_layout.uniform_bits_x2 : 0u;
            target.exp_w2_stride_bytes = all_w2_layout.uniform_stride_bytes;

            const size_t dyn_w1_stride = all_w1_layout.max_stride_bytes;
            const size_t dyn_w2_stride = all_w2_layout.max_stride_bytes;
            const size_t total_w1_vram = (size_t)hot_w1_layout.total_bytes + (size_t)layer_cold.n_dyn_slots * dyn_w1_stride;
            const size_t total_w2_vram = (size_t)hot_w2_layout.total_bytes + (size_t)layer_cold.n_dyn_slots * dyn_w2_stride;
            const size_t total_inter_elems = (size_t)hot_w1_layout.total_inter_elems + (size_t)layer_cold.n_dyn_slots * (size_t)all_w1_layout.max_inter;

            target.exp_w1_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(total_w1_vram));
            target.exp_w1_suh = reinterpret_cast<uint16_t*>(gpu_alloc((size_t)vram_slots * l_w1_suh_b));
            target.exp_w1_svh = reinterpret_cast<uint16_t*>(gpu_alloc(total_inter_elems * sizeof(uint16_t)));
            target.exp_w2_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(total_w2_vram));
            target.exp_w2_suh = reinterpret_cast<uint16_t*>(gpu_alloc(total_inter_elems * sizeof(uint16_t)));
            target.exp_w2_svh = reinterpret_cast<uint16_t*>(gpu_alloc((size_t)vram_slots * l_w2_svh_b));

            if (target.exp_w1_mixed) {
                target.h_exp_w1_bits_x2.assign((size_t)vram_slots, (uint8_t)all_w1_layout.max_bits_x2);
                target.h_exp_w1_offsets.assign((size_t)vram_slots, 0ull);
                for (int le = 0; le < layer_cold.n_hot; ++le) {
                    target.h_exp_w1_bits_x2[(size_t)le] = all_w1_bx2[(size_t)le];
                    target.h_exp_w1_offsets[(size_t)le] = hot_w1_layout.offsets[(size_t)le];
                }
                for (int s = 0; s < layer_cold.n_dyn_slots; ++s) {
                    target.h_exp_w1_offsets[(size_t)(layer_cold.n_hot + s)] =
                        hot_w1_layout.total_bytes + (uint64_t)s * (uint64_t)dyn_w1_stride;
                }
                target.d_exp_w1_bits_x2 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots));
                target.d_exp_w1_offsets = reinterpret_cast<uint64_t*>(gpu_alloc((size_t)vram_slots * sizeof(uint64_t)));
                nc_hip_check(hipMemcpy(target.d_exp_w1_bits_x2, target.h_exp_w1_bits_x2.data(), (size_t)vram_slots, hipMemcpyHostToDevice), "exp_exl3_w1_bx2");
                nc_hip_check(hipMemcpy(target.d_exp_w1_offsets, target.h_exp_w1_offsets.data(), (size_t)vram_slots * sizeof(uint64_t), hipMemcpyHostToDevice), "exp_exl3_w1_off");
            }
            if (target.exp_w2_mixed) {
                target.h_exp_w2_bits_x2.assign((size_t)vram_slots, (uint8_t)all_w2_layout.max_bits_x2);
                target.h_exp_w2_offsets.assign((size_t)vram_slots, 0ull);
                for (int le = 0; le < layer_cold.n_hot; ++le) {
                    target.h_exp_w2_bits_x2[(size_t)le] = all_w2_bx2[(size_t)le];
                    target.h_exp_w2_offsets[(size_t)le] = hot_w2_layout.offsets[(size_t)le];
                }
                for (int s = 0; s < layer_cold.n_dyn_slots; ++s) {
                    target.h_exp_w2_offsets[(size_t)(layer_cold.n_hot + s)] =
                        hot_w2_layout.total_bytes + (uint64_t)s * (uint64_t)dyn_w2_stride;
                }
                target.d_exp_w2_bits_x2 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots));
                target.d_exp_w2_offsets = reinterpret_cast<uint64_t*>(gpu_alloc((size_t)vram_slots * sizeof(uint64_t)));
                nc_hip_check(hipMemcpy(target.d_exp_w2_bits_x2, target.h_exp_w2_bits_x2.data(), (size_t)vram_slots, hipMemcpyHostToDevice), "exp_exl3_w2_bx2");
                nc_hip_check(hipMemcpy(target.d_exp_w2_offsets, target.h_exp_w2_offsets.data(), (size_t)vram_slots * sizeof(uint64_t), hipMemcpyHostToDevice), "exp_exl3_w2_off");
            }
            if (target.exp_var_inter) {
                target.h_exp_inter.assign((size_t)vram_slots, all_w1_layout.max_inter);
                target.h_exp_inter_offsets.assign((size_t)vram_slots, 0ull);
                for (int le = 0; le < layer_cold.n_hot; ++le) {
                    target.h_exp_inter[(size_t)le] = all_inter[(size_t)le];
                    target.h_exp_inter_offsets[(size_t)le] = hot_w1_layout.inter_offsets[(size_t)le];
                }
                for (int s = 0; s < layer_cold.n_dyn_slots; ++s) {
                    target.h_exp_inter_offsets[(size_t)(layer_cold.n_hot + s)] =
                        hot_w1_layout.total_inter_elems + (uint64_t)s * (uint64_t)all_w1_layout.max_inter;
                }
                target.d_exp_inter = reinterpret_cast<uint32_t*>(gpu_alloc((size_t)vram_slots * sizeof(uint32_t)));
                target.d_exp_inter_offsets = reinterpret_cast<uint64_t*>(gpu_alloc((size_t)vram_slots * sizeof(uint64_t)));
                nc_hip_check(hipMemcpy(target.d_exp_inter, target.h_exp_inter.data(), (size_t)vram_slots * sizeof(uint32_t), hipMemcpyHostToDevice), "exp_exl3_inter");
                nc_hip_check(hipMemcpy(target.d_exp_inter_offsets, target.h_exp_inter_offsets.data(), (size_t)vram_slots * sizeof(uint64_t), hipMemcpyHostToDevice), "exp_exl3_ioff");
            }

            if (layer_cold.n_dyn_slots > 0) {
                target.cold_cache.slot_expert.assign((size_t)layer_cold.n_dyn_slots, -1);
                target.cold_cache.slot_stamp.assign((size_t)layer_cold.n_dyn_slots, 0u);
                target.cold_cache.expert_to_slot.assign((size_t)layer_cold.n_cold, -1);
            }
            if (layer_cold.n_hot > 0) {
                std::vector<uint8_t> h_w1((size_t)hot_w1_layout.total_bytes);
                std::vector<uint8_t> h_w1_suh((size_t)layer_cold.n_hot * l_w1_suh_b);
                std::vector<uint8_t> h_w1_svh((size_t)hot_w1_layout.total_inter_elems * sizeof(uint16_t));
                std::vector<uint8_t> h_w2((size_t)hot_w2_layout.total_bytes);
                std::vector<uint8_t> h_w2_suh((size_t)hot_w1_layout.total_inter_elems * sizeof(uint16_t));
                std::vector<uint8_t> h_w2_svh((size_t)layer_cold.n_hot * l_w2_svh_b);
                for (int le = 0; le < layer_cold.n_hot; ++le) {
                    int ge = e_start_loc + le;
                    const uint32_t Ie = all_inter[(size_t)le];
                    const size_t w1_b = exl3_matrix_trellis_bytes(Ie, (uint32_t)cfg.moe.expert_latent_dim, all_w1_bx2[(size_t)le]);
                    const size_t w2_b = exl3_matrix_trellis_bytes((uint32_t)cfg.moe.expert_latent_dim, Ie, all_w2_bx2[(size_t)le]);
                    const size_t inter_b = (size_t)Ie * sizeof(uint16_t);
                    const size_t ioff_b = (size_t)hot_w1_layout.inter_offsets[(size_t)le] * sizeof(uint16_t);
                    src_st.read_into(tname_fn(ge, "w1.trellis"), h_w1.data() + (size_t)hot_w1_layout.offsets[(size_t)le], w1_b);
                    src_st.read_into(tname_fn(ge, "w1.suh"), h_w1_suh.data() + (size_t)le * l_w1_suh_b, l_w1_suh_b);
                    src_st.read_into(tname_fn(ge, "w1.svh"), h_w1_svh.data() + ioff_b, inter_b);
                    src_st.read_into(tname_fn(ge, "w2.trellis"), h_w2.data() + (size_t)hot_w2_layout.offsets[(size_t)le], w2_b);
                    src_st.read_into(tname_fn(ge, "w2.suh"), h_w2_suh.data() + ioff_b, inter_b);
                    src_st.read_into(tname_fn(ge, "w2.svh"), h_w2_svh.data() + (size_t)le * l_w2_svh_b, l_w2_svh_b);
                }
                nc_hip_check(hipMemcpy(target.exp_w1_trellis, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice), "exp_exl3_w1");
                nc_hip_check(hipMemcpy(target.exp_w1_suh, h_w1_suh.data(), h_w1_suh.size(), hipMemcpyHostToDevice), "exp_exl3_w1_suh");
                nc_hip_check(hipMemcpy(target.exp_w1_svh, h_w1_svh.data(), h_w1_svh.size(), hipMemcpyHostToDevice), "exp_exl3_w1_svh");
                nc_hip_check(hipMemcpy(target.exp_w2_trellis, h_w2.data(), h_w2.size(), hipMemcpyHostToDevice), "exp_exl3_w2");
                nc_hip_check(hipMemcpy(target.exp_w2_suh, h_w2_suh.data(), h_w2_suh.size(), hipMemcpyHostToDevice), "exp_exl3_w2_suh");
                nc_hip_check(hipMemcpy(target.exp_w2_svh, h_w2_svh.data(), h_w2_svh.size(), hipMemcpyHostToDevice), "exp_exl3_w2_svh");
            }
            if (layer_cold.n_cold > 0) {
                target.cold_cache.cold_spans.resize((size_t)layer_cold.n_cold);
                for (int c = 0; c < layer_cold.n_cold; ++c) {
                    int le = layer_cold.n_hot + c;
                    int ge = e_start_loc + le;
                    const uint32_t Ie = all_inter[(size_t)le];
                    auto s0 = src_st.tensor_file_span(tname_fn(ge, "w1.trellis"));
                    auto s1 = src_st.tensor_file_span(tname_fn(ge, "w1.suh"));
                    auto s2 = src_st.tensor_file_span(tname_fn(ge, "w1.svh"));
                    auto s3 = src_st.tensor_file_span(tname_fn(ge, "w2.trellis"));
                    auto s4 = src_st.tensor_file_span(tname_fn(ge, "w2.suh"));
                    auto s5 = src_st.tensor_file_span(tname_fn(ge, "w2.svh"));
                    auto& sp = target.cold_cache.cold_spans[(size_t)c];
                    sp.shard_idx[0] = (int32_t)(s0.shard_idx + shard_offset); sp.off[0] = s0.file_offset;
                    sp.shard_idx[1] = (int32_t)(s1.shard_idx + shard_offset); sp.off[1] = s1.file_offset;
                    sp.shard_idx[2] = (int32_t)(s2.shard_idx + shard_offset); sp.off[2] = s2.file_offset;
                    sp.shard_idx[3] = (int32_t)(s3.shard_idx + shard_offset); sp.off[3] = s3.file_offset;
                    sp.shard_idx[4] = (int32_t)(s4.shard_idx + shard_offset); sp.off[4] = s4.file_offset;
                    sp.shard_idx[5] = (int32_t)(s5.shard_idx + shard_offset); sp.off[5] = s5.file_offset;
                    sp.len[0] = (uint32_t)exl3_matrix_trellis_bytes(Ie, (uint32_t)cfg.moe.expert_latent_dim, all_w1_bx2[(size_t)le]);
                    sp.len[1] = (uint32_t)l_w1_suh_b;
                    sp.len[2] = (uint32_t)((size_t)Ie * sizeof(uint16_t));
                    sp.len[3] = (uint32_t)exl3_matrix_trellis_bytes((uint32_t)cfg.moe.expert_latent_dim, Ie, all_w2_bx2[(size_t)le]);
                    sp.len[4] = (uint32_t)((size_t)Ie * sizeof(uint16_t));
                    sp.len[5] = (uint32_t)l_w2_svh_b;
                    sp.w1_bits_x2 = all_w1_bx2[(size_t)le];
                    sp.w2_bits_x2 = all_w2_bx2[(size_t)le];
                    sp.inter_dim = Ie;
                }
            }
            has_exl3_weights = true;
            return;
        }
        target.exp_w1 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * layer_cold.w1_bytes));
        target.exp_w1_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * layer_cold.w1s_bytes));
        target.exp_w2 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * layer_cold.w2_bytes));
        target.exp_w2_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)vram_slots * layer_cold.w2s_bytes));
        if (layer_cold.n_dyn_slots > 0) {
            target.cold_cache.slot_expert.assign((size_t)layer_cold.n_dyn_slots, -1);
            target.cold_cache.slot_stamp.assign((size_t)layer_cold.n_dyn_slots, 0u);
            target.cold_cache.expert_to_slot.assign((size_t)layer_cold.n_cold, -1);
        }
        if (layer_cold.n_hot > 0) {
            const auto& w1_probe = src_st.info(tname_fn(e_start_loc, "w1.weight"));
            if (w1_probe.nbytes != layer_cold.w1_bytes && layer_cold.n_cold == 0 &&
                (w1_probe.dtype == "BF16" || w1_probe.dtype == "F8_E4M3")) {
                const int I = cfg.moe.expert_hidden_dim;
                const int D_lat = cfg.moe.expert_latent_dim;
                const bool is_bf16 = (w1_probe.dtype == "BF16");
                const size_t w1_src_b = (size_t)I * (size_t)D_lat * (is_bf16 ? 2u : 1u);
                const size_t w2_src_b = (size_t)D_lat * (size_t)I * (is_bf16 ? 2u : 1u);
                const size_t src_cap = std::max(w1_src_b, w2_src_b);
                std::vector<uint8_t> h_tmp(src_cap);
                void* d_tmp = nullptr;
                nc_hip_check(hipMalloc(&d_tmp, src_cap), "exp_q_tmp");
                void* d_tmp_sc = nullptr;
                size_t sc_cap = 0;
                bool sc_f32 = false;
                if (!is_bf16) {
                    const auto& s1_probe = src_st.info(tname_fn(e_start_loc, "w1.weight_scale"));
                    sc_f32 = (s1_probe.dtype == "F32");
                    const size_t s1_b = (size_t)I * (size_t)(D_lat / 32) * (sc_f32 ? 4u : 1u);
                    const size_t s2_b = (size_t)D_lat * (size_t)(I / 32) * (sc_f32 ? 4u : 1u);
                    sc_cap = std::max(s1_b, s2_b);
                    nc_hip_check(hipMalloc(&d_tmp_sc, sc_cap), "exp_q_tmpsc");
                }
                std::vector<uint8_t> h_sc(sc_cap);
                for (int le = 0; le < layer_cold.n_hot; ++le) {
                    const int ge = e_start_loc + le;
                    src_st.read_into(tname_fn(ge, "w1.weight"), h_tmp.data(), w1_src_b);
                    nc_hip_check(hipMemcpyAsync(d_tmp, h_tmp.data(), w1_src_b, hipMemcpyHostToDevice, stream), "exp_q_w1_h2d");
                    if (is_bf16) {
                        launch_nemochonk_quantize_bf16_to_mxfp4(
                            reinterpret_cast<const __hip_bfloat16*>(d_tmp),
                            target.exp_w1 + (size_t)le * layer_cold.w1_bytes,
                            target.exp_w1_scale + (size_t)le * layer_cold.w1s_bytes,
                            I, D_lat, stream);
                    } else {
                        const size_t s1_b = (size_t)I * (size_t)(D_lat / 32) * (sc_f32 ? 4u : 1u);
                        src_st.read_into(tname_fn(ge, "w1.weight_scale"), h_sc.data(), s1_b);
                        nc_hip_check(hipMemcpyAsync(d_tmp_sc, h_sc.data(), s1_b, hipMemcpyHostToDevice, stream), "exp_q_w1s_h2d");
                        launch_nemochonk_quantize_mxfp8_to_mxfp4(
                            reinterpret_cast<const uint8_t*>(d_tmp),
                            sc_f32 ? reinterpret_cast<const float*>(d_tmp_sc) : nullptr,
                            sc_f32 ? nullptr : reinterpret_cast<const uint8_t*>(d_tmp_sc),
                            target.exp_w1 + (size_t)le * layer_cold.w1_bytes,
                            target.exp_w1_scale + (size_t)le * layer_cold.w1s_bytes,
                            I, D_lat, stream);
                    }
                    nc_hip_check(hipStreamSynchronize(stream), "exp_q_w1_sync");

                    src_st.read_into(tname_fn(ge, "w2.weight"), h_tmp.data(), w2_src_b);
                    nc_hip_check(hipMemcpyAsync(d_tmp, h_tmp.data(), w2_src_b, hipMemcpyHostToDevice, stream), "exp_q_w2_h2d");
                    if (is_bf16) {
                        launch_nemochonk_quantize_bf16_to_mxfp4(
                            reinterpret_cast<const __hip_bfloat16*>(d_tmp),
                            target.exp_w2 + (size_t)le * layer_cold.w2_bytes,
                            target.exp_w2_scale + (size_t)le * layer_cold.w2s_bytes,
                            D_lat, I, stream);
                    } else {
                        const size_t s2_b = (size_t)D_lat * (size_t)(I / 32) * (sc_f32 ? 4u : 1u);
                        src_st.read_into(tname_fn(ge, "w2.weight_scale"), h_sc.data(), s2_b);
                        nc_hip_check(hipMemcpyAsync(d_tmp_sc, h_sc.data(), s2_b, hipMemcpyHostToDevice, stream), "exp_q_w2s_h2d");
                        launch_nemochonk_quantize_mxfp8_to_mxfp4(
                            reinterpret_cast<const uint8_t*>(d_tmp),
                            sc_f32 ? reinterpret_cast<const float*>(d_tmp_sc) : nullptr,
                            sc_f32 ? nullptr : reinterpret_cast<const uint8_t*>(d_tmp_sc),
                            target.exp_w2 + (size_t)le * layer_cold.w2_bytes,
                            target.exp_w2_scale + (size_t)le * layer_cold.w2s_bytes,
                            D_lat, I, stream);
                    }
                    nc_hip_check(hipStreamSynchronize(stream), "exp_q_w2_sync");
                }
                if (d_tmp_sc) (void)hipFree(d_tmp_sc);
                if (d_tmp) (void)hipFree(d_tmp);
            } else {
                std::vector<uint8_t> h_w1((size_t)layer_cold.n_hot * layer_cold.w1_bytes);
                std::vector<uint8_t> h_w1s((size_t)layer_cold.n_hot * layer_cold.w1s_bytes);
                std::vector<uint8_t> h_w2((size_t)layer_cold.n_hot * layer_cold.w2_bytes);
                std::vector<uint8_t> h_w2s((size_t)layer_cold.n_hot * layer_cold.w2s_bytes);
                for (int le = 0; le < layer_cold.n_hot; ++le) {
                    int ge = e_start_loc + le;
                    src_st.read_into(tname_fn(ge, "w1.weight"), h_w1.data() + (size_t)le * layer_cold.w1_bytes, layer_cold.w1_bytes);
                    src_st.read_into(tname_fn(ge, "w1.weight_scale"), h_w1s.data() + (size_t)le * layer_cold.w1s_bytes, layer_cold.w1s_bytes);
                    src_st.read_into(tname_fn(ge, "w2.weight"), h_w2.data() + (size_t)le * layer_cold.w2_bytes, layer_cold.w2_bytes);
                    src_st.read_into(tname_fn(ge, "w2.weight_scale"), h_w2s.data() + (size_t)le * layer_cold.w2s_bytes, layer_cold.w2s_bytes);
                }
                nc_hip_check(hipMemcpy(target.exp_w1, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice), "exp_w1");
                nc_hip_check(hipMemcpy(target.exp_w1_scale, h_w1s.data(), h_w1s.size(), hipMemcpyHostToDevice), "exp_w1s");
                nc_hip_check(hipMemcpy(target.exp_w2, h_w2.data(), h_w2.size(), hipMemcpyHostToDevice), "exp_w2");
                nc_hip_check(hipMemcpy(target.exp_w2_scale, h_w2s.data(), h_w2s.size(), hipMemcpyHostToDevice), "exp_w2s");
            }
        }
        if (layer_cold.n_cold > 0) {
            target.cold_cache.cold_spans.resize((size_t)layer_cold.n_cold);
            for (int c = 0; c < layer_cold.n_cold; ++c) {
                int ge = e_start_loc + layer_cold.n_hot + c;
                auto s0 = src_st.tensor_file_span(tname_fn(ge, "w1.weight"));
                auto s1 = src_st.tensor_file_span(tname_fn(ge, "w1.weight_scale"));
                auto s2 = src_st.tensor_file_span(tname_fn(ge, "w2.weight"));
                auto s3 = src_st.tensor_file_span(tname_fn(ge, "w2.weight_scale"));
                auto& sp = target.cold_cache.cold_spans[(size_t)c];
                sp.shard_idx[0] = (int32_t)(s0.shard_idx + shard_offset); sp.off[0] = s0.file_offset;
                sp.shard_idx[1] = (int32_t)(s1.shard_idx + shard_offset); sp.off[1] = s1.file_offset;
                sp.shard_idx[2] = (int32_t)(s2.shard_idx + shard_offset); sp.off[2] = s2.file_offset;
                sp.shard_idx[3] = (int32_t)(s3.shard_idx + shard_offset); sp.off[3] = s3.file_offset;
            }
        }
    };

    for (size_t b = 0; b < cfg.blocks.size(); ++b) {
        auto& bw = blocks[b];
        bw.spec = cfg.blocks[b];
        int ms = bw.spec.mixer_sublayer;
        int fs = bw.spec.ffn_sublayer;
        std::string hf_lp = "model.language_model.layers." + std::to_string(b);
        if (expert_bank_layer_start >= 0) {
            if ((int)b >= expert_bank_layer_start && (int)b <= expert_bank_layer_end &&
                bw.spec.ffn == NemoChonkFfnType::MoE) {
                if (is_hf) {
                    std::string epfx = hf_lp + ".ffn.experts.";
                    load_routed_experts_rocm(st, 0u, bw, [&](int ge, const char* sfx) {
                        return epfx + std::to_string(ge) + "." + sfx;
                    }, tp_plan.e_start, tp_plan.e_count, cold_plan);
                } else {
                    load_routed_experts_rocm(st, 0u, bw, [&](int ge, const char* sfx) {
                        return find_block_tensor(st, ms, fs, "experts." + std::to_string(ge) + "." + sfx);
                    }, tp_plan.e_start, tp_plan.e_count, cold_plan);
                }
            }
            continue;
        }

        if (is_hf) {
            bw.attn_read_logit = upload_f32_from_tensor(st, hf_lp + ".attention_connection.reader.read_logit");
            bw.attn_write_logit = upload_f32_from_tensor(st, hf_lp + ".attention_connection.writer.write_logit");
            bw.attn_ret_logit = upload_f32_from_tensor(st, hf_lp + ".attention_connection.writer.retention_logit");
            bw.attn_norm = upload_bf16_from_tensor(st, hf_lp + ".attention_norm.weight");
        } else {
            bw.attn_read_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "attention_connection.reader.read_logit"));
            bw.attn_write_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "attention_connection.writer.write_logit"));
            bw.attn_ret_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "attention_connection.writer.discount.retention_logit"));
            bw.attn_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "attention_norm.weight"));
        }

        std::string attn_prefix = is_hf ? (hf_lp + ".mixer") : ("layers." + std::to_string(ms) + ".attention");
        std::string wq_nm = is_hf ? (attn_prefix + ".q_proj") : (attn_prefix + ".wq");
        std::string wk_nm = is_hf ? (attn_prefix + ".k_proj") : (attn_prefix + ".wk");
        std::string wv_nm = is_hf ? (attn_prefix + ".v_proj") : (attn_prefix + ".wv");
        std::string wo_nm = is_hf ? (attn_prefix + ".o_proj") : (attn_prefix + ".wo");
        std::string wog_nm = is_hf ? (attn_prefix + ".o_gate_proj") : (attn_prefix + ".wo_gate");
        std::string wdec_nm = is_hf ? (attn_prefix + ".decay_proj") : (attn_prefix + ".w_decay");
        std::string wbet_nm = is_hf ? (attn_prefix + ".beta_proj") : (attn_prefix + ".w_beta");

        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            bw.wq = upload_linear_rows(st, wq_nm, cfg.gdp.q_dim(), D, 0, q_dim_loc);
            bw.wk = upload_linear_rows(st, wk_nm, cfg.gdp.k_dim(), D, 0, k_dim_loc);
            bw.wv = upload_linear_rows(st, wv_nm, cfg.gdp.v_dim(), D, 0, v_dim_loc);
            bw.wo_gate = upload_linear_rows(st, wog_nm, cfg.gdp.out_dim(), D, 0, out_dim_loc);
            bw.w_qkvg = concat_linear_rows({&bw.wq, &bw.wk, &bw.wv, &bw.wo_gate});
            if (bw.w_qkvg.rows > 0) {
                bw.wq = {}; bw.wk = {}; bw.wv = {}; bw.wo_gate = {};
            }
            bw.wo = upload_linear_cols(st, wo_nm, D, cfg.gdp.out_dim(), 0, out_dim_loc);
            bw.w_decay = upload_linear_rows(st, wdec_nm, cfg.gdp.n_v_heads, D, 0, tp_plan.gdp_h_local, false);
            bw.w_beta = upload_linear_rows(
                st, wbet_nm, cfg.gdp.n_v_heads * cfg.gdp.num_householder, D,
                0, tp_plan.gdp_h_local * cfg.gdp.num_householder, false);
            bw.w_db = concat_linear_rows({&bw.w_decay, &bw.w_beta});
            if (bw.w_db.rows > 0) {
                bw.w_decay = {}; bw.w_beta = {};
            }
            if (st.has(attn_prefix + ".conv1d.weight")) {
                bw.q_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".conv1d.weight", 0, q_dim_loc, cfg.gdp.conv_kernel_size);
                bw.k_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".conv1d.weight", q_dim_loc, k_dim_loc, cfg.gdp.conv_kernel_size);
                bw.v_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".conv1d.weight", q_dim_loc + k_dim_loc, v_dim_loc, cfg.gdp.conv_kernel_size);
            } else {
                bw.q_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".q_conv1d.weight", 0, q_dim_loc, cfg.gdp.conv_kernel_size);
                bw.k_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".k_conv1d.weight", 0, k_dim_loc, cfg.gdp.conv_kernel_size);
                bw.v_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".v_conv1d.weight", 0, v_dim_loc, cfg.gdp.conv_kernel_size);
            }
            bw.A_log = upload_f32_from_tensor(st, is_hf ? (attn_prefix + ".A_log") : (attn_prefix + ".decay.A_log"), 0, tp_plan.gdp_h_local);
            bw.dt_bias = upload_f32_from_tensor(st, is_hf ? (attn_prefix + ".dt_bias") : (attn_prefix + ".decay.dt_bias"), 0, tp_plan.gdp_h_local);
            bw.o_norm = upload_bf16_from_tensor(st, attn_prefix + ".o_norm.weight", 0, out_dim_loc, 1);
        } else {
            bw.wq = upload_linear_rows(st, wq_nm, cfg.n_heads * cfg.head_dim, D, 0, dsa_q_dim_loc);
            bw.wk = upload_linear_rows(st, wk_nm, dsa_kv_dim, D, 0, dsa_kv_dim);
            bw.wv = upload_linear_rows(st, wv_nm, dsa_kv_dim, D, 0, dsa_kv_dim);
            bw.w_qkv = concat_linear_rows({&bw.wq, &bw.wk, &bw.wv});
            if (bw.w_qkv.rows > 0) {
                bw.wq = {}; bw.wk = {}; bw.wv = {};
            }
            bw.wo = upload_linear_cols(st, wo_nm, D, cfg.n_heads * cfg.head_dim, 0, dsa_q_dim_loc);
            if (bw.spec.dsa_sharing == NemoChonkDsaSharing::Full) {
                std::string ip = is_hf ? (attn_prefix + ".indexer_") : (attn_prefix + ".indexer.");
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
            if (is_hf) {
                bw.ffn_read_logit = upload_f32_from_tensor(st, hf_lp + ".ffn_connection.reader.read_logit");
                bw.ffn_write_logit = upload_f32_from_tensor(st, hf_lp + ".ffn_connection.writer.write_logit");
                bw.ffn_ret_logit = upload_f32_from_tensor(st, hf_lp + ".ffn_connection.writer.retention_logit");
                bw.ffn_norm = upload_bf16_from_tensor(st, hf_lp + ".ffn_norm.weight");
            } else {
                bw.ffn_read_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "ffn_connection.reader.read_logit"));
                bw.ffn_write_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "ffn_connection.writer.write_logit"));
                bw.ffn_ret_logit = upload_f32_from_tensor(st, require_block_tensor(st, ms, fs, "ffn_connection.writer.discount.retention_logit"));
                bw.ffn_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "ffn_norm.weight"));
            }
        }

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            if (is_hf) {
                bw.dense_w1 = upload_linear_rows(st, hf_lp + ".ffn.w1", cfg.hidden_dim, D, 0, tp_plan.dense_i_local);
                bw.dense_w2 = upload_linear_cols(st, hf_lp + ".ffn.w2", D, cfg.hidden_dim, 0, tp_plan.dense_i_local);
            } else {
                std::string w1_base = resolve_block_linear_base(st, ms, fs, "ffn.ffn.w1");
                if (w1_base.empty()) w1_base = resolve_block_linear_base(st, ms, fs, "feed_forward.w1");
                if (w1_base.empty()) throw std::runtime_error("Missing dense FFN w1 for block " + std::to_string(b));
                std::string ffn_base = w1_base.substr(0, w1_base.size() - std::strlen(".w1"));
                bw.dense_w1 = upload_linear_rows(st, ffn_base + ".w1", cfg.hidden_dim, D, 0, tp_plan.dense_i_local);
                bw.dense_w2 = upload_linear_cols(st, ffn_base + ".w2", D, cfg.hidden_dim, 0, tp_plan.dense_i_local);
            }
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            if (is_hf) {
                std::string fp = hf_lp + ".ffn";
                bw.sc_read_logit = upload_f32_from_tensor(st, fp + ".shortcut_moe_reader.read_logit");
                bw.sc_norm = upload_bf16_from_tensor(st, fp + ".shortcut_moe_pre_norm.weight");
                bw.gate_w = upload_bf16_from_tensor(st, fp + ".gate.weight");
                if (st.has(fp + ".router_biases")) bw.router_biases = upload_f32_from_tensor(st, fp + ".router_biases");
                bw.down_proj = upload_linear_rows(st, fp + ".routed_expert_down_proj", cfg.moe.expert_latent_dim, D, 0, cfg.moe.expert_latent_dim);
                bw.routed_norm = upload_bf16_from_tensor(st, fp + ".routed_expert_norm.weight");
                bw.up_proj = upload_linear_rows(st, fp + ".routed_expert_up_proj", D, cfg.moe.expert_latent_dim, 0, D);
                bw.shared_w1 = upload_linear_rows(st, fp + ".shared_w1", cfg.moe.expert_hidden_dim, D, 0, tp_plan.shared_i_local);
                bw.shared_w2 = upload_linear_cols(st, fp + ".shared_w2", D, cfg.moe.expert_hidden_dim, 0, tp_plan.shared_i_local);
                std::string epfx = fp + ".experts.";
                load_routed_experts_rocm(st, 0u, bw, [&](int ge, const char* sfx) {
                    return epfx + std::to_string(ge) + "." + sfx;
                }, tp_plan.e_start, tp_plan.e_count, cold_plan);
            } else {
                std::string sc_r = find_block_tensor(st, ms, fs, "shortcut_moe_reader.read_logit");
                if (sc_r.empty()) sc_r = require_block_tensor(st, ms, fs, "shortcut_moe_connection.reader.read_logit");
                bw.sc_read_logit = upload_f32_from_tensor(st, sc_r);
                bw.sc_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "shortcut_moe_pre_norm.weight"));
                bw.gate_w = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "gate.weight"));
                std::string rb = find_block_tensor(st, ms, fs, "router_biases");
                if (!rb.empty()) bw.router_biases = upload_f32_from_tensor(st, rb);

                std::string dp = resolve_block_linear_base(st, ms, fs, "routed_expert_down_proj");
                if (dp.empty()) throw std::runtime_error("Missing routed_expert_down_proj for block " + std::to_string(b));
                bw.down_proj = upload_linear_rows(st, dp, cfg.moe.expert_latent_dim, D, 0, cfg.moe.expert_latent_dim);
                bw.routed_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "routed_expert_norm.weight"));
                std::string up = resolve_block_linear_base(st, ms, fs, "routed_expert_up_proj");
                if (up.empty()) throw std::runtime_error("Missing routed_expert_up_proj for block " + std::to_string(b));
                bw.up_proj = upload_linear_rows(st, up, D, cfg.moe.expert_latent_dim, 0, D);

                std::string sw1 = resolve_block_linear_base(st, ms, fs, "shared_experts.w1");
                std::string sw2 = resolve_block_linear_base(st, ms, fs, "shared_experts.w2");
                if (sw1.empty() || sw2.empty()) throw std::runtime_error("Missing shared_experts for block " + std::to_string(b));
                bw.shared_w1 = upload_linear_rows(st, sw1, cfg.moe.expert_hidden_dim, D, 0, tp_plan.shared_i_local);
                bw.shared_w2 = upload_linear_cols(st, sw2, D, cfg.moe.expert_hidden_dim, 0, tp_plan.shared_i_local);
                load_routed_experts_rocm(st, 0u, bw, [&](int ge, const char* sfx) {
                    return find_block_tensor(st, ms, fs, "experts." + std::to_string(ge) + "." + sfx);
                }, tp_plan.e_start, tp_plan.e_count, cold_plan);
            }
        }
    }

    if (will_load_df2) {
        df2.use_hip_graph = use_cuda_graph;
        df2.load(
            dflash2_dir,
            d_tok_embeddings,
            lm_head.bf16,
            lm_head.fp8,
            lm_head.scale_f32,
            lm_head.scale_u8,
            cfg.vocab_size,
            D,
            max_seq_len,
            hipblas,
            stream,
            max_chunk,
            max_slots);
        if (lm_head.is_exl3()) {
            const uint32_t bx2 = lm_head.exl3_bits_x2;
            if (df2.hot_vocab < cfg.vocab_size) {
                const size_t tile_bytes = (size_t)exl3_tile_bytes(bx2);
                const size_t tk_cnt = (size_t)(D / 16);
                const size_t full_row_b = (size_t)(cfg.vocab_size / 16) * tile_bytes;
                const size_t hot_row_b = (size_t)(df2.hot_vocab / 16) * tile_bytes;
                std::vector<uint8_t> h_full_t(tk_cnt * full_row_b);
                nc_hip_check(hipMemcpy(h_full_t.data(), lm_head.exl3_trellis, h_full_t.size(), hipMemcpyDeviceToHost), "df2_lm_t_d2h");
                std::vector<uint8_t> h_hot_t(tk_cnt * hot_row_b);
                for (size_t tk = 0; tk < tk_cnt; ++tk) {
                    std::memcpy(h_hot_t.data() + tk * hot_row_b, h_full_t.data() + tk * full_row_b, hot_row_b);
                }
                uint8_t* d_hot_t = reinterpret_cast<uint8_t*>(gpu_alloc(h_hot_t.size()));
                nc_hip_check(hipMemcpy(d_hot_t, h_hot_t.data(), h_hot_t.size(), hipMemcpyHostToDevice), "df2_lm_t_h2d");
                df2.target_lm_exl3_trellis = d_hot_t;
            } else {
                df2.target_lm_exl3_trellis = lm_head.exl3_trellis;
            }
            df2.target_lm_exl3_suh = lm_head.exl3_suh;
            df2.target_lm_exl3_svh = lm_head.exl3_svh;
            df2.target_lm_exl3_bits_x2 = bx2;
            df2.preallocate_exl3_lm_head_scratch();
        }
        draft_k = (draft_k > 0) ? std::min(draft_k, std::min(df2.cfg.block_size - 1, kMaxVerifyT - 1))
                                : std::min(3, std::min(df2.cfg.block_size - 1, kMaxVerifyT - 1));
    }

    if (will_load_mtp) {
        NemoChonkEagle3Overlay e3_ov;
        if (!eagle3_path.empty()) {
            e3_ov.open(eagle3_path);
            fprintf(stderr, "[warpgrid] NemoChonk ROCm EAGLE3 overlay: %s\n", eagle3_path.c_str());
        }
        auto up_mtp_bf16 = [&](const std::string& ov_key, const std::string& base_key) {
            std::string k;
            const SafetensorsFile* src = e3_ov.resolve_tensor(mst, ov_key, base_key, k);
            return upload_bf16_from_tensor(*src, k);
        };
        auto up_mtp_rows = [&](const std::string& ov_base, const std::string& base_name,
                               int rows, int cols, int rs, int rc, bool allow_fp8 = true) {
            std::string b;
            const SafetensorsFile* src = e3_ov.resolve_linear(mst, ov_base, base_name, b);
            return upload_linear_rows(*src, b, rows, cols, rs, rc, allow_fp8);
        };
        auto up_mtp_cols = [&](const std::string& ov_base, const std::string& base_name,
                               int rows, int cols, int cs, int cc, bool allow_fp8 = true) {
            std::string b;
            const SafetensorsFile* src = e3_ov.resolve_linear(mst, ov_base, base_name, b);
            return upload_linear_cols(*src, b, rows, cols, cs, cc, allow_fp8);
        };

        mtp.loaded = true;
        draft_k = std::min(draft_k, kMaxVerifyT - 1);
        mtp.norm_e = up_mtp_bf16("mtp_norm_e.weight", mtp_is_hf ? "mtp.pre_fc_norm_embedding.weight" : "mtp_norm_e.weight");
        mtp.norm_h = up_mtp_bf16("mtp_norm_h.weight", mtp_is_hf ? "mtp.pre_fc_norm_hidden.weight" : "mtp_norm_h.weight");
        mtp.norm_out = up_mtp_bf16("mtp_norm.weight", mtp_is_hf ? "mtp.norm.weight" : "mtp_norm.weight");
        mtp.mtp_linear = up_mtp_rows("mtp_linear", mtp_is_hf ? "mtp.fc" : "mtp_linear", D, 2 * D, 0, D);

        const SafetensorsFile* tap_st = nullptr;
        if (e3_ov.has_3tap(mst, tap_st)) {
            NemoChonkEagle3Overlay::validate_3tap_shape(*tap_st, D);
            mtp.fc_3tap = upload_linear_rows(*tap_st, "mtp_fc_3tap", D, 3 * D, 0, D);
            mtp.has_3tap = true;
            fprintf(stderr, "[warpgrid] NemoChonk ROCm EAGLE3 3-Tap loaded: mtp_fc_3tap [%d x %d] (blocks {%d, %d, final})\n",
                    D, 3 * D, kNemoChonkEagle3TapBlock0, kNemoChonkEagle3TapBlock1);
        }

        auto& ml = mtp.layer;
        ml.spec.mixer = NemoChonkMixerType::DSA;
        ml.spec.dsa_sharing = NemoChonkDsaSharing::Full;
        ml.spec.ffn = NemoChonkFfnType::MoE;
        ml.spec.moe_idx = cfg.num_moe_blocks;

        std::string mp = mtp_is_hf ? "mtp.layers.0" : "mtp_layers.0";
        ml.attn_norm = up_mtp_bf16("mtp_layers.0.attention_norm.weight", mp + ".attention_norm.weight");
        std::string ap = mtp_is_hf ? (mp + ".mixer") : (mp + ".attention");
        ml.wq = up_mtp_rows("mtp_layers.0.attention.wq", mtp_is_hf ? (ap + ".q_proj") : (ap + ".wq"), cfg.n_heads * cfg.head_dim, D, 0, dsa_q_dim_loc);
        ml.wk = up_mtp_rows("mtp_layers.0.attention.wk", mtp_is_hf ? (ap + ".k_proj") : (ap + ".wk"), dsa_kv_dim, D, 0, dsa_kv_dim);
        ml.wv = up_mtp_rows("mtp_layers.0.attention.wv", mtp_is_hf ? (ap + ".v_proj") : (ap + ".wv"), dsa_kv_dim, D, 0, dsa_kv_dim);
        ml.wo = up_mtp_cols("mtp_layers.0.attention.wo", mtp_is_hf ? (ap + ".o_proj") : (ap + ".wo"), D, cfg.n_heads * cfg.head_dim, 0, dsa_q_dim_loc);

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
        if ((e3_ov.active() && e3_ov.st.has("mtp_layers.0.shortcut_moe_pre_norm.weight")) ||
            mst.has(mfp + ".shortcut_moe_pre_norm.weight")) {
            ml.sc_norm = up_mtp_bf16("mtp_layers.0.shortcut_moe_pre_norm.weight", mfp + ".shortcut_moe_pre_norm.weight");
        }
        ml.gate_w = up_mtp_bf16("mtp_layers.0.gate.weight", mfp + ".gate.weight");
        if (mst.has(mfp + ".router_biases")) {
            ml.router_biases = upload_f32_from_tensor(mst, mfp + ".router_biases");
        }
        ml.down_proj = up_mtp_rows("mtp_layers.0.routed_expert_down_proj", mfp + ".routed_expert_down_proj", cfg.moe.expert_latent_dim, D, 0, cfg.moe.expert_latent_dim);
        ml.routed_norm = up_mtp_bf16("mtp_layers.0.routed_expert_norm.weight", mfp + ".routed_expert_norm.weight");
        ml.up_proj = up_mtp_rows("mtp_layers.0.routed_expert_up_proj", mfp + ".routed_expert_up_proj", D, cfg.moe.expert_latent_dim, 0, D);
        ml.shared_w1 = up_mtp_rows("mtp_layers.0.shared_experts.w1", mtp_is_hf ? (mfp + ".shared_w1") : (mfp + ".shared_experts.w1"), cfg.moe.expert_hidden_dim, D, 0, tp_plan.shared_i_local);
        ml.shared_w2 = up_mtp_cols("mtp_layers.0.shared_experts.w2", mtp_is_hf ? (mfp + ".shared_w2") : (mfp + ".shared_experts.w2"), D, cfg.moe.expert_hidden_dim, 0, tp_plan.shared_i_local);
        mtp.num_experts = mtp_ep.num_experts;
        mtp.e_start = mtp_ep.e_start;
        mtp.e_count = mtp_ep.e_count;
        const NemoChonkColdMoePlan mtp_cold_plan = NemoChonkColdMoePlan::make(
            mtp.e_count, 0, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, cfg.moe.num_experts_per_tok);
        load_routed_experts_rocm(mst, mtp_shard_offset, ml, [&](int ge, const char* sfx) {
            return mfp + ".experts." + std::to_string(ge) + "." + sfx;
        }, mtp.e_start, mtp.e_count, mtp_cold_plan);
        if (draft_nvfp4) {
            maybe_quantize_mtp_mxfp4(mtp.mtp_linear);
            if (mtp.has_3tap) maybe_quantize_mtp_mxfp4(mtp.fc_3tap);
            maybe_quantize_mtp_mxfp4(ml.wq);
            maybe_quantize_mtp_mxfp4(ml.wk);
            maybe_quantize_mtp_mxfp4(ml.wv);
            maybe_quantize_mtp_mxfp4(ml.wo);
            maybe_quantize_mtp_mxfp4(ml.shared_w1);
            maybe_quantize_mtp_mxfp4(ml.shared_w2);
            maybe_quantize_mtp_mxfp4(ml.down_proj);
            maybe_quantize_mtp_mxfp4(ml.up_proj);
            nc_hip_check(hipStreamSynchronize(stream), "mtp_mxfp4_sync");
        }

        const int dv = nemochonk_resolve_mtp_draft_vocab(cfg.vocab_size, mtp_draft_vocab);
        if (dv > 0) {
            auto ids = nemochonk_build_mtp_shortlist_ids(cfg.vocab_size, dv);
            auto& dh = mtp.draft_head;
            dh.rows = dv;
            dh.cols = D;
            dh.is_identity = nemochonk_is_identity_shortlist(ids);
            if (!dh.is_identity) {
                dh.d_row_to_vocab = reinterpret_cast<int32_t*>(gpu_alloc((size_t)dv * sizeof(int32_t)));
                nc_hip_check(hipMemcpy(dh.d_row_to_vocab, ids.data(), (size_t)dv * sizeof(int32_t), hipMemcpyHostToDevice), "mtp_dh_ids");
            }
            if (lm_head.is_exl3() && dh.is_identity) {
                const uint32_t bx2 = lm_head.exl3_bits_x2;
                const size_t tile_bytes = (size_t)exl3_tile_bytes(bx2);
                const size_t tk_cnt = (size_t)(D / 16);
                const size_t full_row_b = (size_t)(cfg.vocab_size / 16) * tile_bytes;
                const size_t hot_row_b = (size_t)(dv / 16) * tile_bytes;
                dh.exl3_hot = NemoChonkLinearWeight{};
                dh.exl3_hot.rows = dv;
                dh.exl3_hot.cols = D;
                dh.exl3_hot.exl3_bits_x2 = bx2;
                dh.exl3_hot.exl3_suh = lm_head.exl3_suh;
                dh.exl3_hot.exl3_svh = reinterpret_cast<uint16_t*>(gpu_alloc((size_t)dv * sizeof(uint16_t)));
                nc_hip_check(hipMemcpy(dh.exl3_hot.exl3_svh, lm_head.exl3_svh, (size_t)dv * sizeof(uint16_t), hipMemcpyDeviceToDevice), "mtp_dh_svh");
                dh.exl3_hot.exl3_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(tk_cnt * hot_row_b));
                nc_hip_check(hipMemcpy2D(
                    dh.exl3_hot.exl3_trellis, hot_row_b,
                    lm_head.exl3_trellis, full_row_b,
                    hot_row_b, tk_cnt, hipMemcpyDeviceToDevice), "mtp_dh_t2d");
                fprintf(stderr, "[warpgrid] NemoChonk ROCm MTP draft shortlist LM head: %d / %d rows (EXL3, %.1f MB)\n",
                        dv, cfg.vocab_size, static_cast<double>(tk_cnt * hot_row_b) / (1024.0 * 1024.0));
            } else if (st.has(lm_head_base + ".weight")) {
                std::vector<uint8_t> h_q4;
                std::vector<uint16_t> h_sc;
                if (nemochonk_build_q4_draft_head_host(st, lm_head_base, D, ids, dh.is_identity, h_q4, h_sc)) {
                    const size_t q4_bytes = h_q4.size();
                    const size_t sc_bytes = h_sc.size() * sizeof(uint16_t);
                    dh.d_q4_w = reinterpret_cast<uint8_t*>(gpu_alloc(q4_bytes));
                    dh.d_q4_sc = reinterpret_cast<uint16_t*>(gpu_alloc(sc_bytes));
                    nc_hip_check(hipMemcpy(dh.d_q4_w, h_q4.data(), q4_bytes, hipMemcpyHostToDevice), "mtp_dh_q4");
                    nc_hip_check(hipMemcpy(dh.d_q4_sc, h_sc.data(), sc_bytes, hipMemcpyHostToDevice), "mtp_dh_sc");
                    fprintf(stderr, "[warpgrid] NemoChonk ROCm MTP draft shortlist LM head: %d / %d rows (Q4_0, %.1f MB)\n",
                            dv, cfg.vocab_size, static_cast<double>(q4_bytes + sc_bytes) / (1024.0 * 1024.0));
                } else {
                    dh = NemoChonkMtpDraftHead{};
                }
            } else {
                dh = NemoChonkMtpDraftHead{};
            }
        }
    }
    if (has_ext_mtp) ext_mtp_st.close_all();
    hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();

    if (!df2.loaded && !mtp.loaded) {
        if (spec_ngram) {
            draft_k = (draft_k > 0) ? std::min(draft_k, kMaxVerifyT - 1) : (kMaxVerifyT - 1);
        } else {
            draft_k = 0;
        }
    }
    const bool spec_enabled = df2.loaded || mtp.loaded || spec_ngram;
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
            size_t qb = (size_t)q_dim_loc * conv_state_len * sizeof(__hip_bfloat16);
            size_t kb = (size_t)k_dim_loc * conv_state_len * sizeof(__hip_bfloat16);
            size_t vb = (size_t)v_dim_loc * conv_state_len * sizeof(__hip_bfloat16);
            size_t sb = (size_t)tp_plan.gdp_h_local * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float);
            sl.gdp_q_conv[(size_t)g] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(qb));
            sl.gdp_k_conv[(size_t)g] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(kb));
            sl.gdp_v_conv[(size_t)g] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(vb));
            sl.gdp_ssm[(size_t)g] = reinterpret_cast<float*>(gpu_alloc(sb));
            if (spec_enabled) {
                sl.ckpt_q_conv[(size_t)g] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)kMaxVerifyT * qb));
                sl.ckpt_k_conv[(size_t)g] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)kMaxVerifyT * kb));
                sl.ckpt_v_conv[(size_t)g] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)kMaxVerifyT * vb));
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
            sl.mtp_last_hidden = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)D * sizeof(__hip_bfloat16)));
            if (!df2.loaded && tp_size == 1) {
                const size_t ring_taps = mtp.has_3tap ? 3u : 1u;
                sl.mtp_tap_ring = reinterpret_cast<__hip_bfloat16*>(
                    gpu_alloc((size_t)kMtpTapRingCap * ring_taps * (size_t)D * sizeof(__hip_bfloat16)));
            }
        }
        if (spec_enabled && cfg.num_gdp_blocks > 0) {
            const size_t ptr_b = (size_t)cfg.num_gdp_blocks * sizeof(__hip_bfloat16*);
            const size_t fptr_b = (size_t)cfg.num_gdp_blocks * sizeof(float*);
            sl.d_gdp_q_arr = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_gdp_k_arr = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_gdp_v_arr = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_gdp_ssm_arr = reinterpret_cast<float**>(gpu_alloc(fptr_b));
            sl.d_ckpt_q_arr = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_ckpt_k_arr = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_ckpt_v_arr = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(ptr_b));
            sl.d_ckpt_ssm_arr = reinterpret_cast<float**>(gpu_alloc(fptr_b));
            nc_hip_check(hipMemcpy(sl.d_gdp_q_arr, sl.gdp_q_conv.data(), ptr_b, hipMemcpyHostToDevice), "sl_gdp_q_arr");
            nc_hip_check(hipMemcpy(sl.d_gdp_k_arr, sl.gdp_k_conv.data(), ptr_b, hipMemcpyHostToDevice), "sl_gdp_k_arr");
            nc_hip_check(hipMemcpy(sl.d_gdp_v_arr, sl.gdp_v_conv.data(), ptr_b, hipMemcpyHostToDevice), "sl_gdp_v_arr");
            nc_hip_check(hipMemcpy(sl.d_gdp_ssm_arr, sl.gdp_ssm.data(), fptr_b, hipMemcpyHostToDevice), "sl_gdp_s_arr");
            nc_hip_check(hipMemcpy(sl.d_ckpt_q_arr, sl.ckpt_q_conv.data(), ptr_b, hipMemcpyHostToDevice), "sl_ckpt_q_arr");
            nc_hip_check(hipMemcpy(sl.d_ckpt_k_arr, sl.ckpt_k_conv.data(), ptr_b, hipMemcpyHostToDevice), "sl_ckpt_k_arr");
            nc_hip_check(hipMemcpy(sl.d_ckpt_v_arr, sl.ckpt_v_conv.data(), ptr_b, hipMemcpyHostToDevice), "sl_ckpt_v_arr");
            nc_hip_check(hipMemcpy(sl.d_ckpt_ssm_arr, sl.ckpt_ssm.data(), fptr_b, hipMemcpyHostToDevice), "sl_ckpt_s_arr");
        }
        execute_reset_cache_local(s);
    }

    d_gdp_q_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
    d_gdp_k_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
    d_gdp_v_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
    d_gdp_ssm_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        std::vector<__hip_bfloat16*> hq((size_t)max_slots), hk((size_t)max_slots), hv((size_t)max_slots);
        std::vector<float*> hs((size_t)max_slots);
        for (int s = 0; s < max_slots; ++s) {
            hq[(size_t)s] = slots[(size_t)s].gdp_q_conv[(size_t)g];
            hk[(size_t)s] = slots[(size_t)s].gdp_k_conv[(size_t)g];
            hv[(size_t)s] = slots[(size_t)s].gdp_v_conv[(size_t)g];
            hs[(size_t)s] = slots[(size_t)s].gdp_ssm[(size_t)g];
        }
        d_gdp_q_conv_ptrs[(size_t)g] = reinterpret_cast<__hip_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__hip_bfloat16*)));
        d_gdp_k_conv_ptrs[(size_t)g] = reinterpret_cast<__hip_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__hip_bfloat16*)));
        d_gdp_v_conv_ptrs[(size_t)g] = reinterpret_cast<__hip_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__hip_bfloat16*)));
        d_gdp_ssm_ptrs[(size_t)g] = reinterpret_cast<float**>(gpu_alloc((size_t)max_slots * sizeof(float*)));
        nc_hip_check(hipMemcpy(d_gdp_q_conv_ptrs[(size_t)g], hq.data(), (size_t)max_slots * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice), "ptr_q");
        nc_hip_check(hipMemcpy(d_gdp_k_conv_ptrs[(size_t)g], hk.data(), (size_t)max_slots * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice), "ptr_k");
        nc_hip_check(hipMemcpy(d_gdp_v_conv_ptrs[(size_t)g], hv.data(), (size_t)max_slots * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice), "ptr_v");
        nc_hip_check(hipMemcpy(d_gdp_ssm_ptrs[(size_t)g], hs.data(), (size_t)max_slots * sizeof(float*), hipMemcpyHostToDevice), "ptr_s");
    }
    if (spec_enabled && cfg.num_gdp_blocks > 0) {
        d_ckpt_q_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
        d_ckpt_k_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
        d_ckpt_v_conv_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
        d_ckpt_ssm_ptrs.resize((size_t)cfg.num_gdp_blocks, nullptr);
        for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
            std::vector<__hip_bfloat16*> hq((size_t)max_slots), hk((size_t)max_slots), hv((size_t)max_slots);
            std::vector<float*> hs((size_t)max_slots);
            for (int s = 0; s < max_slots; ++s) {
                hq[(size_t)s] = slots[(size_t)s].ckpt_q_conv[(size_t)g];
                hk[(size_t)s] = slots[(size_t)s].ckpt_k_conv[(size_t)g];
                hv[(size_t)s] = slots[(size_t)s].ckpt_v_conv[(size_t)g];
                hs[(size_t)s] = slots[(size_t)s].ckpt_ssm[(size_t)g];
            }
            d_ckpt_q_conv_ptrs[(size_t)g] = reinterpret_cast<__hip_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__hip_bfloat16*)));
            d_ckpt_k_conv_ptrs[(size_t)g] = reinterpret_cast<__hip_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__hip_bfloat16*)));
            d_ckpt_v_conv_ptrs[(size_t)g] = reinterpret_cast<__hip_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__hip_bfloat16*)));
            d_ckpt_ssm_ptrs[(size_t)g] = reinterpret_cast<float**>(gpu_alloc((size_t)max_slots * sizeof(float*)));
            nc_hip_check(hipMemcpy(d_ckpt_q_conv_ptrs[(size_t)g], hq.data(), (size_t)max_slots * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice), "cptr_q");
            nc_hip_check(hipMemcpy(d_ckpt_k_conv_ptrs[(size_t)g], hk.data(), (size_t)max_slots * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice), "cptr_k");
            nc_hip_check(hipMemcpy(d_ckpt_v_conv_ptrs[(size_t)g], hv.data(), (size_t)max_slots * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice), "cptr_v");
            nc_hip_check(hipMemcpy(d_ckpt_ssm_ptrs[(size_t)g], hs.data(), (size_t)max_slots * sizeof(float*), hipMemcpyHostToDevice), "cptr_s");
        }
    }
    max_packed_verify_rows = (mtp.loaded && !df2.loaded && tp_size == 1)
        ? std::min(kMaxPackedVerifyRows, std::max(kMaxVerifyT, max_slots * (kElasticMaxDraftK + 1)))
        : kMaxVerifyT;
    if (mtp.loaded && !df2.loaded && tp_size == 1) {
        std::vector<__hip_bfloat16*> hring((size_t)max_slots, nullptr);
        for (int s = 0; s < max_slots; ++s) hring[(size_t)s] = slots[(size_t)s].mtp_tap_ring;
        d_mtp_tap_ring_ptrs = reinterpret_cast<__hip_bfloat16**>(gpu_alloc((size_t)max_slots * sizeof(__hip_bfloat16*)));
        nc_hip_check(hipMemcpy(d_mtp_tap_ring_ptrs, hring.data(), (size_t)max_slots * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice), "ptr_mtp_ring");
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
        nc_hip_check(hipMemcpy(d_dsa_idx_k_ptrs[(size_t)ix], hp.data(), (size_t)max_slots * sizeof(uint8_t*), hipMemcpyHostToDevice), "ptr_idx");
    }
    d_dsa_kv_ptrs.resize((size_t)cfg.num_dsa_blocks, nullptr);
    for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
        std::vector<uint8_t*> hp((size_t)max_slots);
        for (int s = 0; s < max_slots; ++s) hp[(size_t)s] = slots[(size_t)s].dsa_kv_cache[(size_t)d];
        d_dsa_kv_ptrs[(size_t)d] = reinterpret_cast<uint8_t**>(gpu_alloc((size_t)max_slots * sizeof(uint8_t*)));
        nc_hip_check(hipMemcpy(d_dsa_kv_ptrs[(size_t)d], hp.data(), (size_t)max_slots * sizeof(uint8_t*), hipMemcpyHostToDevice), "ptr_kv");
    }
    batch_graphs.assign((size_t)(max_slots + 1), nullptr);
    batch_graph_execs.assign((size_t)(max_slots + 1), nullptr);
    batch_graph_captured.assign((size_t)(max_slots + 1), false);
    batch_graph_warmed.assign((size_t)(max_slots + 1), false);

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
    d_argmax = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_streams = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.num_residuals * D * sizeof(__hip_bfloat16)));
    d_norm = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__hip_bfloat16)));
    d_sc_norm = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__hip_bfloat16)));
    d_mixer_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__hip_bfloat16)));
    d_ffn_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__hip_bfloat16)));
    d_shared_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__hip_bfloat16)));

    int max_q = std::max(q_dim_loc, dsa_q_dim_loc);
    int max_k = std::max(k_dim_loc, dsa_kv_dim);
    int max_v = std::max(v_dim_loc, dsa_kv_dim);
    d_q = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * max_q * sizeof(__hip_bfloat16)));
    d_k = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * max_k * sizeof(__hip_bfloat16)));
    d_v = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * max_v * sizeof(__hip_bfloat16)));
    int max_qkvg = std::max(q_dim_loc + k_dim_loc + v_dim_loc + out_dim_loc, dsa_q_dim_loc + 2 * dsa_kv_dim);
    d_qkvg = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * max_qkvg * sizeof(__hip_bfloat16)));
    d_db = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * tp_plan.gdp_h_local * (1 + cfg.gdp.num_householder) * sizeof(__hip_bfloat16)));
    d_q_conv = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * q_dim_loc * sizeof(__hip_bfloat16)));
    d_k_conv = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * k_dim_loc * sizeof(__hip_bfloat16)));
    d_v_conv = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * v_dim_loc * sizeof(__hip_bfloat16)));
    d_gate = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * out_dim_loc * sizeof(__hip_bfloat16)));
    d_decay = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * tp_plan.gdp_h_local * sizeof(__hip_bfloat16)));
    d_beta = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * tp_plan.gdp_h_local * cfg.gdp.num_householder * sizeof(__hip_bfloat16)));
    d_attn_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * std::max(out_dim_loc, dsa_q_dim_loc) * sizeof(__hip_bfloat16)));
    d_attn_normed = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * out_dim_loc * sizeof(__hip_bfloat16)));
    if (has_exl3_weights) {
        int max_moe_inter = cfg.moe.expert_hidden_dim;
        for (const auto& bw : blocks) {
            max_moe_inter = std::max(max_moe_inter, (int)bw.exp_max_inter);
        }
        if (mtp.loaded) {
            max_moe_inter = std::max(max_moe_inter, (int)mtp.layer.exp_max_inter);
        }
        const size_t max_lin_k = (size_t)std::max({
            2 * D, cfg.hidden_dim, max_moe_inter,
            q_dim_loc, k_dim_loc, v_dim_loc, dsa_q_dim_loc
        });
        const size_t max_lin_n = (size_t)std::max({
            cfg.hidden_dim, max_moe_inter,
            q_dim_loc, k_dim_loc, v_dim_loc, dsa_q_dim_loc
        });
        d_exl3_xh_f16 = reinterpret_cast<uint16_t*>(gpu_alloc((size_t)Tmax * max_lin_k * sizeof(uint16_t)));
        d_exl3_y_f32 = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * max_lin_n * sizeof(float)));
        d_exl3_moe_inter = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * (size_t)cfg.moe.num_experts_per_tok * (size_t)max_moe_inter * sizeof(float)));
    }

    int max_idx_h = mtp.loaded ? std::max(cfg.dsa.n_heads, cfg.mtp.dsa_n_heads) : cfg.dsa.n_heads;
    int max_idx_d = mtp.loaded ? std::max(cfg.dsa.head_dim, cfg.mtp.dsa_head_dim) : cfg.dsa.head_dim;
    int max_idx_topk = mtp.loaded ? std::max(cfg.dsa.topk, cfg.mtp.dsa_topk) : cfg.dsa.topk;
    d_idx_qin = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__hip_bfloat16)));
    d_idx_q = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * max_idx_h * max_idx_d * sizeof(__hip_bfloat16)));
    d_idx_k = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * max_idx_d * sizeof(__hip_bfloat16)));
    d_idx_w = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * max_idx_h * sizeof(__hip_bfloat16)));
    d_idx_q_fp8 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)Tmax * max_idx_h * max_idx_d));
    d_idx_w_scaled = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * max_idx_h * sizeof(float)));
    d_idx_scores = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * (size_t)max_seq_len * sizeof(float)));
    d_topk_indices = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * (size_t)max_idx_topk * sizeof(int32_t)));
    if (cfg.head_dim == 256 && (tp_plan.dsa_h_local & 7) == 0 && tp_plan.dsa_h_local > 0) {
        d_dsa_splitk_out = reinterpret_cast<float*>(gpu_alloc(
            (size_t)kDsaSplitkMaxT * (size_t)tp_plan.dsa_h_local * (size_t)kDsaSplitkMaxSplits * 256u * sizeof(float)));
        d_dsa_splitk_ml = reinterpret_cast<float*>(gpu_alloc(
            (size_t)kDsaSplitkMaxT * (size_t)tp_plan.dsa_h_local * (size_t)kDsaSplitkMaxSplits * 2u * sizeof(float)));
    }

    int max_inter = std::max(tp_plan.dense_i_local, tp_plan.shared_i_local);
    d_dense_inter = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * max_inter * sizeof(__hip_bfloat16)));
    const int router_logits_w = std::max(cfg.moe.num_experts, mtp.loaded ? mtp.num_experts : 0);
    d_router_logits = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * (size_t)router_logits_w * sizeof(float)));
    d_moe_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    d_moe_slot_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    const int max_exp_slots = std::max(cfg.moe.num_experts, mtp.loaded ? mtp.e_count : 0);
    d_moe_exp_offsets = reinterpret_cast<int32_t*>(gpu_alloc((size_t)(max_exp_slots + 1) * sizeof(int32_t)));
    d_moe_active_experts = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_exp_slots * sizeof(int32_t)));
    d_moe_num_active = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_moe_sorted_pairs = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    d_moe_wts = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(float)));
    d_h_lat = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__hip_bfloat16)));
    d_moe_inter = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(
        (size_t)Tmax * cfg.moe.num_experts_per_tok * cfg.moe.expert_hidden_dim * sizeof(__hip_bfloat16)));
    d_y_lat_f32 = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(float)));
    d_y_lat = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__hip_bfloat16)));
    d_y_lat_normed = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__hip_bfloat16)));
    const int logits_rows = std::max(max_slots, spec_enabled ? max_packed_verify_rows : 1);
    d_logits_local = reinterpret_cast<float*>(gpu_alloc((size_t)logits_rows * (size_t)tp_plan.vocab_local * sizeof(float)));
    d_logits = d_logits_local;
    if (spec_enabled) {
        d_verify_h = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_packed_verify_rows * (size_t)D * sizeof(__hip_bfloat16)));
        d_verify_argmax = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_packed_verify_rows * sizeof(int32_t)));
        nc_hip_check(hipHostMalloc(&h_verify_logits_pinned, (size_t)max_packed_verify_rows * (size_t)cfg.vocab_size * sizeof(float)), "verify_logits_pinned");
    }
    if (df2.loaded) {
        df2_aux_stride = Tmax;
        d_aux_taps = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(
            (size_t)df2.cfg.target_layer_ids.size() * (size_t)df2_aux_stride * (size_t)D * sizeof(__hip_bfloat16)));
        df2_precommitted_len.assign((size_t)max_slots, 0);
        df2_committed_start.assign((size_t)max_slots, -1);
        df2_committed_end.assign((size_t)max_slots, 0);
    }
    if (mtp.loaded) {
        d_mtp_e = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__hip_bfloat16)));
        d_mtp_h = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__hip_bfloat16)));
        d_mtp_eh = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * 2 * (size_t)D * sizeof(__hip_bfloat16)));
        d_mtp_res = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__hip_bfloat16)));
        if (mtp.has_3tap) {
            d_e3_taps = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * 3u * (size_t)D * sizeof(__hip_bfloat16)));
            d_e3_hcat = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * 3u * (size_t)D * sizeof(__hip_bfloat16)));
            d_e3_delta = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)Tmax * (size_t)D * sizeof(__hip_bfloat16)));
        }
        d_mtp_tok = reinterpret_cast<int32_t*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(int32_t)));
        d_chain_acc = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_chain_emitted = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_chain_next_anchor = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_chain_mtp_pos = reinterpret_cast<int32_t*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(int32_t)));
        d_mtp_tree_h0 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)D * sizeof(__hip_bfloat16)));
        d_mtp_tree_h1 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(2u * (size_t)D * sizeof(__hip_bfloat16)));
        d_mtp_tree_h2 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)D * sizeof(__hip_bfloat16)));
        d_mtp_step1_h = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(2u * (size_t)D * sizeof(__hip_bfloat16)));
        d_mtp_step1_toks = reinterpret_cast<int32_t*>(gpu_alloc(2u * sizeof(int32_t)));
        d_mtp_step2_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_mtp_step1_amask = reinterpret_cast<uint32_t*>(gpu_alloc(2u * sizeof(uint32_t)));
        const uint32_t h_s1_amask[2] = {1u, 2u};
        nc_hip_check(hipMemcpy(d_mtp_step1_amask, h_s1_amask, sizeof(h_s1_amask), hipMemcpyHostToDevice), "mtp_s1_amask");
        d_mtp_top_vals = reinterpret_cast<float*>(gpu_alloc(2u * 16u * sizeof(float)));
        d_mtp_top_ids = reinterpret_cast<int32_t*>(gpu_alloc(2u * 16u * sizeof(int32_t)));
        d_mtp_tree_out = reinterpret_cast<DFlash2TreeResult*>(gpu_alloc(sizeof(DFlash2TreeResult)));
        d_mtp_sel_params = reinterpret_cast<DFlash2SelectParams*>(gpu_alloc(sizeof(DFlash2SelectParams)));
        d_mtp_q_out = reinterpret_cast<DraftTokenDist*>(gpu_alloc((size_t)kMaxVerifyT * sizeof(DraftTokenDist)));
    }

    size_t max_lin_elems = (size_t)D * (size_t)std::max({
        tp_plan.dense_i_local, tp_plan.shared_i_local, q_dim_loc + k_dim_loc + v_dim_loc + out_dim_loc, dsa_q_dim_loc + 2 * dsa_kv_dim, 2 * D});
    if (fast_fp8) {
        fp8_dequant_cap_elems = max_lin_elems;
        d_fp8_dequant_bf16 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(fp8_dequant_cap_elems * sizeof(__hip_bfloat16)));
    }

    {
        size_t df2_kv_row_bytes = 0u;
        if (df2.loaded) {
            const size_t df2_kv_dim = (size_t)(df2.cfg.num_kv_heads * df2.cfg.head_dim);
            df2_kv_row_bytes = (size_t)df2.cfg.num_layers * 2u * df2_kv_dim * sizeof(__hip_bfloat16);
        }
        size_t post_free_b = 0u, post_total_b = 0u;
        (void)hipMemGetInfo(&post_free_b, &post_total_b);
        const size_t accounted_alloc_b = total_gpu_alloc_bytes + (df2.loaded ? df2_extra_bytes : 0u);
        const bool has_env_vram_gb = (env_vram_gb && env_vram_gb[0] != '\0');
        const size_t free_budget_bytes = nemochonk_rocm_free_budget_bytes(
            vram_budget_b, accounted_alloc_b, is_integrated, post_free_b, has_env_vram_gb);
        int env_prefix_cache = -1;
        if (const char* ev = std::getenv("WARPGRID_PREFIX_CACHE"); ev && ev[0] != '\0') {
            env_prefix_cache = (std::atoi(ev) != 0) ? 1 : 0;
        }
        int env_snaps = -1;
        if (const char* ev = std::getenv("WARPGRID_NC_SNAPSHOTS"); ev && ev[0] != '\0') {
            env_snaps = std::max(0, std::atoi(ev));
        }
        double env_prefix_gb = -1.0;
        if (const char* ev = std::getenv("WARPGRID_NC_PREFIX_GB"); ev && ev[0] != '\0') {
            env_prefix_gb = std::atof(ev);
        }
        const NemoChonkMetalPrefixCachePlan pc_plan = nemochonk_plan_rocm_prefix_cache(
            cfg, max_seq_len, max_slots, kKvBlockSize, kNemoChonkIndexerRowBytes, kNemoChonkKvRowBytes,
            mtp.loaded, 0u, free_budget_bytes, cold_plan.n_cold > 0,
            prefix_cache_enabled, env_prefix_cache, env_snaps, env_prefix_gb, df2_kv_row_bytes);
        if (pc_plan.num_snapshots > 0 && pc_plan.num_kv_blocks > 0) {
            num_kv_blocks = pc_plan.num_kv_blocks;
            num_snapshots = pc_plan.num_snapshots;
            const size_t blk_idx_bytes = (size_t)kKvBlockSize * kNemoChonkIndexerRowBytes;
            const size_t blk_kv_bytes = (size_t)kKvBlockSize * kNemoChonkKvRowBytes;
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
                const size_t df2_kv_dim = (size_t)(df2.cfg.num_kv_heads * df2.cfg.head_dim);
                const size_t blk_df2_bytes = (size_t)kKvBlockSize * df2_kv_dim * sizeof(__hip_bfloat16);
                kv_pool_df2_k.resize((size_t)df2.cfg.num_layers, nullptr);
                kv_pool_df2_v.resize((size_t)df2.cfg.num_layers, nullptr);
                for (int l = 0; l < df2.cfg.num_layers; ++l) {
                    kv_pool_df2_k[(size_t)l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)num_kv_blocks * blk_df2_bytes));
                    kv_pool_df2_v[(size_t)l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)num_kv_blocks * blk_df2_bytes));
                }
            }
            const size_t qb = (size_t)q_dim_loc * (size_t)conv_state_len * sizeof(__hip_bfloat16);
            const size_t kb = (size_t)k_dim_loc * (size_t)conv_state_len * sizeof(__hip_bfloat16);
            const size_t vb = (size_t)v_dim_loc * (size_t)conv_state_len * sizeof(__hip_bfloat16);
            const size_t sb = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * sizeof(float);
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
                    sn.gdp_q_conv[(size_t)g] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(qb));
                    sn.gdp_k_conv[(size_t)g] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(kb));
                    sn.gdp_v_conv[(size_t)g] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(vb));
                    sn.gdp_ssm[(size_t)g] = reinterpret_cast<float*>(gpu_alloc(sb));
                }
                if (mtp.loaded) {
                    sn.mtp_last_hidden = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)D * sizeof(__hip_bfloat16)));
                }
            }
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            fprintf(stderr, "[nemochonk-rocm] RadixPrefixCache enabled: %d KV blocks (%.2f GiB) + %d boundary snapshots (%.2f GiB, df2=%d, mtp=%d)\n",
                    num_kv_blocks, (double)num_kv_blocks * (double)pc_plan.bytes_per_kv_block / kGiB,
                    num_snapshots, (double)num_snapshots * (double)pc_plan.one_snap_bytes / kGiB,
                    pc_plan.include_dspark ? 1 : 0, mtp.loaded ? 1 : 0);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    model_load_s = std::chrono::duration<double>(t1 - t0).count();
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    fprintf(stderr, "[nemochonk-rocm] Loaded %zu blocks (%d GDP, %d DSA, %d MoE [hot=%d cold=%d dyn=%d direct_nvme=%d], %d Dense, df2=%d, mtp=%d, ngram=%d, fast_fp8=%d, lm_fp8=%d, max_seq=%d) in %.2f s | VRAM used=%.2f GB, free=%.2f GB\n",
            blocks.size(), cfg.num_gdp_blocks, cfg.num_dsa_blocks, cfg.num_moe_blocks,
            cold_plan.n_hot, cold_plan.n_cold, cold_plan.n_dyn_slots,
            cold_plan.n_cold > 0 ? 1 : 0,
            cfg.num_dense_ffn_blocks,
            df2.loaded ? 1 : 0, mtp.loaded ? 1 : 0, spec_ngram ? 1 : 0, fast_fp8 ? 1 : 0, lm_head.is_mxfp8() ? 1 : 0,
            max_seq_len, model_load_s, (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
            (double)free_b / (1024.0 * 1024.0 * 1024.0));
}

void NemoChonkModel::execute_reset_cache_local(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)slots.size()) return;
    auto& sl = slots[(size_t)slot_id];
    sl.verify_pending = false;
    sl.last_draft_skipped_mtp = false;
    sl.mtp_context_valid = true;
    sl.mtp_ring.reset();
    sl.mtp_last_pos = -1;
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
    const size_t q_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.qk_head_dim) * conv_state_len * sizeof(__hip_bfloat16);
    const size_t k_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim) * conv_state_len * sizeof(__hip_bfloat16);
    const size_t v_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim) * conv_state_len * sizeof(__hip_bfloat16);
    const size_t ssm_bytes = (size_t)tp_plan.gdp_h_local * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        nc_hip_check(hipMemsetAsync(sl.gdp_q_conv[(size_t)g], 0, q_bytes, stream), "memset_q_conv");
        nc_hip_check(hipMemsetAsync(sl.gdp_k_conv[(size_t)g], 0, k_bytes, stream), "memset_k_conv");
        nc_hip_check(hipMemsetAsync(sl.gdp_v_conv[(size_t)g], 0, v_bytes, stream), "memset_v_conv");
        nc_hip_check(hipMemsetAsync(sl.gdp_ssm[(size_t)g], 0, ssm_bytes, stream), "memset_ssm");
    }
    nc_hip_check(hipStreamSynchronize(stream), "reset_cache_sync");
    if (slot_id < (int)slot_prefilled_pos.size()) slot_prefilled_pos[(size_t)slot_id] = 0;
    if (slot_id < (int)slot_saved_blocks.size()) slot_saved_blocks[(size_t)slot_id] = 0;
}

void NemoChonkModel::reset_cache(int slot_id) {
    execute_reset_cache_local(slot_id);
}

void NemoChonkModel::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= max_slots || slot_id >= (int)slot_block_table.size()) return;
    if (blocks && num_blocks > 0) {
        slot_block_table[(size_t)slot_id].assign(blocks, blocks + num_blocks);
    } else {
        slot_block_table[(size_t)slot_id].clear();
    }
}

void NemoChonkModel::save_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || num_kv_blocks <= 0 || snapshots.empty()) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

    auto& sl = slots[(size_t)slot_id];
    auto& sn = snapshots[(size_t)snap_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    const auto& blk_tbl = slot_block_table[(size_t)slot_id];
    const int n_blocks = std::min(slot_prefilled_pos[(size_t)slot_id] / kKvBlockSize, (int)blk_tbl.size());
    const int b_start = std::min(slot_saved_blocks[(size_t)slot_id], n_blocks);
    const size_t blk_idx_bytes = (size_t)kKvBlockSize * kNemoChonkIndexerRowBytes;
    const size_t blk_kv_bytes = (size_t)kKvBlockSize * kNemoChonkKvRowBytes;

    for (int b = b_start; b < n_blocks; ++b) {
        const int32_t phys = blk_tbl[(size_t)b];
        if (phys < 0 || phys >= num_kv_blocks) continue;
        for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
            nc_hip_check(hipMemcpyAsync(
                kv_pool_dsa_idx_k[(size_t)ix] + (size_t)phys * blk_idx_bytes,
                sl.dsa_idx_k_cache[(size_t)ix] + (size_t)b * blk_idx_bytes,
                blk_idx_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_idx");
        }
        for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
            nc_hip_check(hipMemcpyAsync(
                kv_pool_dsa_kv[(size_t)d] + (size_t)phys * blk_kv_bytes,
                sl.dsa_kv_cache[(size_t)d] + (size_t)b * blk_kv_bytes,
                blk_kv_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_kv");
        }
        if (mtp.loaded && kv_pool_mtp_idx_k && kv_pool_mtp_kv) {
            nc_hip_check(hipMemcpyAsync(
                kv_pool_mtp_idx_k + (size_t)phys * blk_idx_bytes,
                sl.mtp_idx_k_cache + (size_t)b * blk_idx_bytes,
                blk_idx_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_mtp_idx");
            nc_hip_check(hipMemcpyAsync(
                kv_pool_mtp_kv + (size_t)phys * blk_kv_bytes,
                sl.mtp_kv_cache + (size_t)b * blk_kv_bytes,
                blk_kv_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_mtp_kv");
        }
    }
    slot_saved_blocks[(size_t)slot_id] = n_blocks;
    sn.pos = n_blocks * kKvBlockSize;

    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const size_t q_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.qk_head_dim) * (size_t)conv_state_len * sizeof(__hip_bfloat16);
    const size_t k_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim) * (size_t)conv_state_len * sizeof(__hip_bfloat16);
    const size_t v_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim) * (size_t)conv_state_len * sizeof(__hip_bfloat16);
    const size_t ssm_bytes = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * sizeof(float);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        nc_hip_check(hipMemcpyAsync(sn.gdp_q_conv[(size_t)g], sl.gdp_q_conv[(size_t)g], q_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_q");
        nc_hip_check(hipMemcpyAsync(sn.gdp_k_conv[(size_t)g], sl.gdp_k_conv[(size_t)g], k_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_k");
        nc_hip_check(hipMemcpyAsync(sn.gdp_v_conv[(size_t)g], sl.gdp_v_conv[(size_t)g], v_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_v");
        nc_hip_check(hipMemcpyAsync(sn.gdp_ssm[(size_t)g], sl.gdp_ssm[(size_t)g], ssm_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_ssm");
    }
    if (mtp.loaded && sn.mtp_last_hidden && sl.mtp_last_hidden) {
        nc_hip_check(hipMemcpyAsync(
            sn.mtp_last_hidden, sl.mtp_last_hidden,
            (size_t)cfg.dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream), "pc_save_mtp_h");
        sn.mtp_valid = sl.mtp_context_valid;
    } else {
        sn.mtp_valid = false;
    }
    const int c_start = (df2.loaded && slot_id < (int)df2_committed_start.size())
        ? df2_committed_start[(size_t)slot_id] : -1;
    const int c_end = (df2.loaded && slot_id < (int)df2_committed_end.size())
        ? df2_committed_end[(size_t)slot_id] : 0;
    if (df2.loaded && !kv_pool_df2_k.empty() && c_start >= 0 && c_end >= sn.pos) {
        const size_t df2_kv_dim = (size_t)(df2.cfg.num_kv_heads * df2.cfg.head_dim);
        for (int l = 0; l < df2.cfg.num_layers; ++l) {
            const int l_cap = df2.engine.layer_kv_cap[(size_t)l];
            const size_t slot_elems = (size_t)slot_id * (size_t)l_cap * df2_kv_dim;
            const auto spans = nemochonk_plan_df2_ring_block_copies(
                blk_tbl.data(), b_start, n_blocks, n_blocks, kKvBlockSize,
                l_cap, df2.cfg.layer_window(l), num_kv_blocks, false, c_start, c_end);
            for (const auto& sp : spans) {
                const size_t copy_bytes = (size_t)sp.count * df2_kv_dim * sizeof(__hip_bfloat16);
                nc_hip_check(hipMemcpyAsync(
                    kv_pool_df2_k[(size_t)l] + (size_t)sp.pool_tok * df2_kv_dim,
                    df2.engine.k_cache[(size_t)l] + slot_elems + (size_t)sp.ring_tok * df2_kv_dim,
                    copy_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_df2_k");
                nc_hip_check(hipMemcpyAsync(
                    kv_pool_df2_v[(size_t)l] + (size_t)sp.pool_tok * df2_kv_dim,
                    df2.engine.v_cache[(size_t)l] + slot_elems + (size_t)sp.ring_tok * df2_kv_dim,
                    copy_bytes, hipMemcpyDeviceToDevice, stream), "pc_save_df2_v");
            }
        }
        sn.df2_valid = true;
    } else {
        sn.df2_valid = false;
    }
    nc_hip_check(hipStreamSynchronize(stream), "pc_save_sync");
}

void NemoChonkModel::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || num_kv_blocks <= 0 || snapshots.empty()) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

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
    const auto& blk_tbl = slot_block_table[(size_t)slot_id];
    const int n_blocks = std::min(sn.pos / kKvBlockSize, (int)blk_tbl.size());
    const size_t blk_idx_bytes = (size_t)kKvBlockSize * kNemoChonkIndexerRowBytes;
    const size_t blk_kv_bytes = (size_t)kKvBlockSize * kNemoChonkKvRowBytes;

    for (int b = 0; b < n_blocks; ++b) {
        const int32_t phys = blk_tbl[(size_t)b];
        if (phys < 0 || phys >= num_kv_blocks) continue;
        for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
            nc_hip_check(hipMemcpyAsync(
                sl.dsa_idx_k_cache[(size_t)ix] + (size_t)b * blk_idx_bytes,
                kv_pool_dsa_idx_k[(size_t)ix] + (size_t)phys * blk_idx_bytes,
                blk_idx_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_idx");
        }
        for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
            nc_hip_check(hipMemcpyAsync(
                sl.dsa_kv_cache[(size_t)d] + (size_t)b * blk_kv_bytes,
                kv_pool_dsa_kv[(size_t)d] + (size_t)phys * blk_kv_bytes,
                blk_kv_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_kv");
        }
        if (mtp.loaded && kv_pool_mtp_idx_k && kv_pool_mtp_kv) {
            nc_hip_check(hipMemcpyAsync(
                sl.mtp_idx_k_cache + (size_t)b * blk_idx_bytes,
                kv_pool_mtp_idx_k + (size_t)phys * blk_idx_bytes,
                blk_idx_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_mtp_idx");
            nc_hip_check(hipMemcpyAsync(
                sl.mtp_kv_cache + (size_t)b * blk_kv_bytes,
                kv_pool_mtp_kv + (size_t)phys * blk_kv_bytes,
                blk_kv_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_mtp_kv");
        }
    }
    slot_prefilled_pos[(size_t)slot_id] = n_blocks * kKvBlockSize;
    slot_saved_blocks[(size_t)slot_id] = n_blocks;

    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const size_t q_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.qk_head_dim) * (size_t)conv_state_len * sizeof(__hip_bfloat16);
    const size_t k_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim) * (size_t)conv_state_len * sizeof(__hip_bfloat16);
    const size_t v_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim) * (size_t)conv_state_len * sizeof(__hip_bfloat16);
    const size_t ssm_bytes = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * sizeof(float);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        nc_hip_check(hipMemcpyAsync(sl.gdp_q_conv[(size_t)g], sn.gdp_q_conv[(size_t)g], q_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_q");
        nc_hip_check(hipMemcpyAsync(sl.gdp_k_conv[(size_t)g], sn.gdp_k_conv[(size_t)g], k_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_k");
        nc_hip_check(hipMemcpyAsync(sl.gdp_v_conv[(size_t)g], sn.gdp_v_conv[(size_t)g], v_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_v");
        nc_hip_check(hipMemcpyAsync(sl.gdp_ssm[(size_t)g], sn.gdp_ssm[(size_t)g], ssm_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_ssm");
    }
    if (mtp.loaded && sn.mtp_valid && sn.mtp_last_hidden && sl.mtp_last_hidden) {
        nc_hip_check(hipMemcpyAsync(
            sl.mtp_last_hidden, sn.mtp_last_hidden,
            (size_t)cfg.dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream), "pc_rest_mtp_h");
        sl.mtp_context_valid = true;
        sl.mtp_ring.reset();
        sl.mtp_last_pos = n_blocks * kKvBlockSize - 1;
    } else {
        sl.mtp_context_valid = false;
        sl.mtp_ring.reset();
        sl.mtp_last_pos = -1;
    }
    if (df2.loaded && sn.df2_valid && !kv_pool_df2_k.empty()) {
        const size_t df2_kv_dim = (size_t)(df2.cfg.num_kv_heads * df2.cfg.head_dim);
        for (int l = 0; l < df2.cfg.num_layers; ++l) {
            const int l_cap = df2.engine.layer_kv_cap[(size_t)l];
            const size_t slot_elems = (size_t)slot_id * (size_t)l_cap * df2_kv_dim;
            const auto spans = nemochonk_plan_df2_ring_block_copies(
                blk_tbl.data(), 0, n_blocks, n_blocks, kKvBlockSize,
                l_cap, df2.cfg.layer_window(l), num_kv_blocks, true);
            for (const auto& sp : spans) {
                const size_t copy_bytes = (size_t)sp.count * df2_kv_dim * sizeof(__hip_bfloat16);
                nc_hip_check(hipMemcpyAsync(
                    df2.engine.k_cache[(size_t)l] + slot_elems + (size_t)sp.ring_tok * df2_kv_dim,
                    kv_pool_df2_k[(size_t)l] + (size_t)sp.pool_tok * df2_kv_dim,
                    copy_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_df2_k");
                nc_hip_check(hipMemcpyAsync(
                    df2.engine.v_cache[(size_t)l] + slot_elems + (size_t)sp.ring_tok * df2_kv_dim,
                    kv_pool_df2_v[(size_t)l] + (size_t)sp.pool_tok * df2_kv_dim,
                    copy_bytes, hipMemcpyDeviceToDevice, stream), "pc_rest_df2_v");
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
    nc_hip_check(hipStreamSynchronize(stream), "pc_rest_sync");
}

bool NemoChonkModel::spec_seed_history(int slot_id, const int32_t* tokens, int n) {
    if (df2.loaded || slot_id < 0 || slot_id >= max_slots) return false;
    bool seeded = false;
    if (spec_ngram && tokens && n > 0 && slot_id < (int)ngram_drafters.size()) {
        std::vector<int32_t> hist(tokens, tokens + n);
        ngram_drafters[(size_t)slot_id].restore_history(hist);
        seeded = true;
    }
    if (mtp.loaded && slot_id < (int)slots.size() && slots[(size_t)slot_id].mtp_context_valid) {
        seeded = true;
    }
    return seeded;
}

void NemoChonkModel::read_cold_experts_parallel(const std::vector<std::pair<NemoChonkColdExpertSpans, uint8_t*>>& reqs) {
    if (reqs.empty()) return;
    const int n_parts = cold_plan.is_exl3 ? 6 : 4;
    const size_t part_off[6] = {
        cold_plan.off_w1,
        cold_plan.is_exl3 ? cold_plan.off_w1_suh : cold_plan.off_w1s,
        cold_plan.is_exl3 ? cold_plan.off_w1_svh : cold_plan.off_w2,
        cold_plan.is_exl3 ? cold_plan.off_w2 : cold_plan.off_w2s,
        cold_plan.off_w2_suh,
        cold_plan.off_w2_svh
    };
    const size_t part_len[6] = {
        cold_plan.w1_bytes,
        cold_plan.is_exl3 ? cold_plan.w1_suh_bytes : cold_plan.w1s_bytes,
        cold_plan.is_exl3 ? cold_plan.w1_svh_bytes : cold_plan.w2_bytes,
        cold_plan.is_exl3 ? cold_plan.w2_bytes : cold_plan.w2s_bytes,
        cold_plan.w2_suh_bytes,
        cold_plan.w2_svh_bytes
    };
#ifdef WARPGRID_USE_IO_URING
    if (cold_ring_ready) {
        const size_t n_ops = reqs.size() * (size_t)n_parts;
        size_t in_flight = 0;
        size_t queued = 0;
        bool ring_fault = false;
        auto flush_sqes = [&]() {
            while (queued > 0) {
                int rc = io_uring_submit(&cold_ring);
                if (rc == -EINTR) continue;
                if (rc <= 0) {
                    ring_fault = true;
                    break;
                }
                in_flight += (size_t)rc;
                queued = ((size_t)rc >= queued) ? 0u : (queued - (size_t)rc);
            }
        };
        for (size_t i = 0; i < reqs.size() && !ring_fault; ++i) {
            const auto& sp = reqs[i].first;
            uint8_t* dst_base = reqs[i].second;
            for (int p = 0; p < n_parts && !ring_fault; ++p) {
                size_t op_idx = i * (size_t)n_parts + (size_t)p;
                int fd = cold_shard_fds[(size_t)sp.shard_idx[p]];
                struct io_uring_sqe* sqe = io_uring_get_sqe(&cold_ring);
                if (!sqe) {
                    flush_sqes();
                    if (ring_fault) break;
                    sqe = io_uring_get_sqe(&cold_ring);
                    if (!sqe) {
                        ring_fault = true;
                        break;
                    }
                }
                const size_t req_len = (sp.len[p] > 0u) ? (size_t)sp.len[p] : part_len[p];
                io_uring_prep_read(sqe, fd, dst_base + part_off[p], (unsigned)req_len, (uint64_t)sp.off[p]);
                io_uring_sqe_set_data64(sqe, (uint64_t)op_idx);
                ++queued;
            }
        }
        if (!ring_fault) flush_sqes();
        std::vector<uint8_t> completed(n_ops, 0);
        size_t done = 0;
        while (done < in_flight) {
            struct io_uring_cqe* cqe = nullptr;
            int rc = io_uring_wait_cqe(&cold_ring, &cqe);
            if (rc == -EINTR) continue;
            if (rc < 0) {
                ring_fault = true;
                break;
            }
            size_t op_idx = (size_t)io_uring_cqe_get_data64(cqe);
            int res = cqe->res;
            io_uring_cqe_seen(&cold_ring, cqe);
            if (op_idx < n_ops) {
                size_t ri = op_idx / (size_t)n_parts;
                int rp = (int)(op_idx % (size_t)n_parts);
                size_t exp_len = (reqs[ri].first.len[rp] > 0u) ? (size_t)reqs[ri].first.len[rp] : part_len[rp];
                if (res == (int)exp_len) completed[op_idx] = 1;
            }
            ++done;
        }
        if (ring_fault) {
            io_uring_queue_exit(&cold_ring);
            cold_ring_ready = false;
        }
        for (size_t op_idx = 0; op_idx < n_ops; ++op_idx) {
            if (!completed[op_idx]) {
                size_t i = op_idx / (size_t)n_parts;
                int p = (int)(op_idx % (size_t)n_parts);
                const auto& sp = reqs[i].first;
                const size_t req_len = (sp.len[p] > 0u) ? (size_t)sp.len[p] : part_len[p];
                pread_all(cold_shard_fds[(size_t)sp.shard_idx[p]], reqs[i].second + part_off[p], req_len, sp.off[p]);
            }
        }
        return;
    }
#endif
    for (const auto& r : reqs) {
        for (int p = 0; p < n_parts; ++p) {
            const size_t req_len = (r.first.len[p] > 0u) ? (size_t)r.first.len[p] : part_len[p];
            pread_all(cold_shard_fds[(size_t)r.first.shard_idx[p]], r.second + part_off[p], req_len, r.first.off[p]);
        }
    }
}

bool NemoChonkModel::resolve_cold_slots(NemoChonkBlockWeights& bw, int tok_offset, int T_sub, bool ids_already_copied) {
    const int K = cfg.moe.num_experts_per_tok;
    const int n = T_sub * K;
    const int base = tok_offset * K;
    int32_t* h_ids = h_cold_ids_pinned;
    int32_t* h_slots = h_cold_slots_pinned;
    if (ids_already_copied) {
        nc_hip_check(hipEventSynchronize(cold_router_event), "cold_router_sync");
    } else {
        nc_hip_check(hipMemcpyAsync(h_ids, d_moe_ids + base, (size_t)n * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "cold_copy_ids");
        nc_hip_check(hipStreamSynchronize(stream), "cold_sync_ids");
    }

    if (T_sub > 1) {
        std::vector<int32_t> uniq;
        uniq.reserve((size_t)cold_plan.n_dyn_slots);
        for (int i = 0; i < n; ++i) {
            int32_t ge = h_ids[i];
            if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) continue;
            int32_t le = ge - tp_plan.e_start;
            if (le < cold_plan.n_hot) continue;
            int32_t cold_idx = le - cold_plan.n_hot;
            bool seen = false;
            for (int32_t u : uniq) {
                if (u == cold_idx) { seen = true; break; }
            }
            if (!seen) {
                if ((int)uniq.size() >= cold_plan.n_dyn_slots) return false;
                uniq.push_back(cold_idx);
            }
        }
    }

    auto& cc = bw.cold_cache;
    std::vector<uint8_t> locked((size_t)cold_plan.n_dyn_slots, 0);
    for (int i = 0; i < n; ++i) {
        int32_t ge = h_ids[i];
        if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) continue;
        int32_t le = ge - tp_plan.e_start;
        if (le < cold_plan.n_hot) continue;
        int32_t cold_idx = le - cold_plan.n_hot;
        int32_t s = cc.expert_to_slot[(size_t)cold_idx];
        if (s >= 0) locked[(size_t)s] = 1;
    }

    struct PendingMiss {
        NemoChonkColdExpertSpans spans;
        int dst_slot;
    };
    std::vector<PendingMiss> misses;
    misses.reserve((size_t)n);

    for (int i = 0; i < n; ++i) {
        int32_t ge = h_ids[i];
        if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) {
            h_slots[i] = -1;
            continue;
        }
        int32_t le = ge - tp_plan.e_start;
        if (le < cold_plan.n_hot) {
            h_slots[i] = le;
            ++cold_hits;
            continue;
        }
        int32_t cold_idx = le - cold_plan.n_hot;
        int hit = cc.expert_to_slot[(size_t)cold_idx];
        if (hit < 0) {
            ++cold_misses;
            int victim = -1;
            for (int s = 0; s < cold_plan.n_dyn_slots; ++s) {
                if (locked[(size_t)s]) continue;
                if (victim < 0 || cc.slot_stamp[(size_t)s] < cc.slot_stamp[(size_t)victim]) {
                    victim = s;
                }
            }
            if (victim < 0) victim = 0;
            int32_t prev_exp = cc.slot_expert[(size_t)victim];
            if (prev_exp >= 0 && prev_exp < cold_plan.n_cold) {
                cc.expert_to_slot[(size_t)prev_exp] = -1;
            }
            cc.slot_expert[(size_t)victim] = cold_idx;
            cc.expert_to_slot[(size_t)cold_idx] = victim;
            misses.push_back({cc.cold_spans[(size_t)cold_idx], cold_plan.n_hot + victim});
            hit = victim;
        } else {
            ++cold_hits;
        }
        locked[(size_t)hit] = 1;
        cc.slot_stamp[(size_t)hit] = ++cc.tick;
        h_slots[i] = cold_plan.n_hot + hit;
    }

    for (size_t m0 = 0; m0 < misses.size(); m0 += (size_t)cold_stage_slots) {
        size_t m1 = std::min(misses.size(), m0 + (size_t)cold_stage_slots);
        if (m0 > 0) {
            nc_hip_check(hipStreamSynchronize(stream), "cold_stage_sync");
        }
        std::vector<std::pair<NemoChonkColdExpertSpans, uint8_t*>> io_reqs;
        io_reqs.reserve(m1 - m0);
        for (size_t mi = m0; mi < m1; ++mi) {
            uint8_t* stage_ptr = h_cold_stage_pinned + (mi - m0) * cold_plan.aligned_expert_bytes;
            io_reqs.push_back({misses[mi].spans, stage_ptr});
        }
        read_cold_experts_parallel(io_reqs);
        for (size_t mi = m0; mi < m1; ++mi) {
            const uint8_t* stage_ptr = h_cold_stage_pinned + (mi - m0) * cold_plan.aligned_expert_bytes;
            int dst_slot = misses[mi].dst_slot;
            if (bw.has_exl3_experts()) {
                const auto& sp = misses[mi].spans;
                const size_t w1_len = sp.len[0] ? (size_t)sp.len[0] : cold_plan.w1_bytes;
                const size_t w2_len = sp.len[3] ? (size_t)sp.len[3] : cold_plan.w2_bytes;
                const size_t w1_dst_off = bw.exp_w1_mixed
                    ? (size_t)bw.h_exp_w1_offsets[(size_t)dst_slot]
                    : (size_t)dst_slot * (size_t)bw.exp_w1_stride_bytes;
                const size_t w2_dst_off = bw.exp_w2_mixed
                    ? (size_t)bw.h_exp_w2_offsets[(size_t)dst_slot]
                    : (size_t)dst_slot * (size_t)bw.exp_w2_stride_bytes;
                nc_hip_check(hipMemcpyAsync(
                    bw.exp_w1_trellis + w1_dst_off,
                    stage_ptr + cold_plan.off_w1, w1_len, hipMemcpyHostToDevice, stream), "cold_exl3_w1");
                nc_hip_check(hipMemcpyAsync(
                    reinterpret_cast<uint8_t*>(bw.exp_w1_suh) + (size_t)dst_slot * cold_plan.w1_suh_bytes,
                    stage_ptr + cold_plan.off_w1_suh, cold_plan.w1_suh_bytes, hipMemcpyHostToDevice, stream), "cold_exl3_w1_suh");
                const size_t inter_dst_b = bw.exp_var_inter
                    ? (size_t)bw.h_exp_inter_offsets[(size_t)dst_slot] * sizeof(uint16_t)
                    : (size_t)dst_slot * (size_t)bw.exp_max_inter * sizeof(uint16_t);
                nc_hip_check(hipMemcpyAsync(
                    reinterpret_cast<uint8_t*>(bw.exp_w1_svh) + inter_dst_b,
                    stage_ptr + cold_plan.off_w1_svh, sp.len[2], hipMemcpyHostToDevice, stream), "cold_exl3_w1_svh");
                nc_hip_check(hipMemcpyAsync(
                    bw.exp_w2_trellis + w2_dst_off,
                    stage_ptr + cold_plan.off_w2, w2_len, hipMemcpyHostToDevice, stream), "cold_exl3_w2");
                nc_hip_check(hipMemcpyAsync(
                    reinterpret_cast<uint8_t*>(bw.exp_w2_suh) + inter_dst_b,
                    stage_ptr + cold_plan.off_w2_suh, sp.len[4], hipMemcpyHostToDevice, stream), "cold_exl3_w2_suh");
                nc_hip_check(hipMemcpyAsync(
                    reinterpret_cast<uint8_t*>(bw.exp_w2_svh) + (size_t)dst_slot * cold_plan.w2_svh_bytes,
                    stage_ptr + cold_plan.off_w2_svh, cold_plan.w2_svh_bytes, hipMemcpyHostToDevice, stream), "cold_exl3_w2_svh");
                if (bw.exp_w1_mixed) bw.h_exp_w1_bits_x2[(size_t)dst_slot] = sp.w1_bits_x2;
                if (bw.exp_w2_mixed) bw.h_exp_w2_bits_x2[(size_t)dst_slot] = sp.w2_bits_x2;
                if (bw.exp_var_inter) bw.h_exp_inter[(size_t)dst_slot] = sp.inter_dim;
            } else {
                nc_hip_check(hipMemcpyAsync(
                    bw.exp_w1 + (size_t)dst_slot * cold_plan.w1_bytes,
                    stage_ptr + cold_plan.off_w1, cold_plan.w1_bytes, hipMemcpyHostToDevice, stream), "cold_w1");
                nc_hip_check(hipMemcpyAsync(
                    bw.exp_w1_scale + (size_t)dst_slot * cold_plan.w1s_bytes,
                    stage_ptr + cold_plan.off_w1s, cold_plan.w1s_bytes, hipMemcpyHostToDevice, stream), "cold_w1s");
                nc_hip_check(hipMemcpyAsync(
                    bw.exp_w2 + (size_t)dst_slot * cold_plan.w2_bytes,
                    stage_ptr + cold_plan.off_w2, cold_plan.w2_bytes, hipMemcpyHostToDevice, stream), "cold_w2");
                nc_hip_check(hipMemcpyAsync(
                    bw.exp_w2_scale + (size_t)dst_slot * cold_plan.w2s_bytes,
                    stage_ptr + cold_plan.off_w2s, cold_plan.w2s_bytes, hipMemcpyHostToDevice, stream), "cold_w2s");
            }
        }
    }
    if (!misses.empty() && bw.has_exl3_experts()) {
        if (bw.exp_w1_mixed) {
            nc_hip_check(hipMemcpyAsync(bw.d_exp_w1_bits_x2, bw.h_exp_w1_bits_x2.data(), bw.h_exp_w1_bits_x2.size(), hipMemcpyHostToDevice, stream), "cold_push_w1_bx2");
        }
        if (bw.exp_w2_mixed) {
            nc_hip_check(hipMemcpyAsync(bw.d_exp_w2_bits_x2, bw.h_exp_w2_bits_x2.data(), bw.h_exp_w2_bits_x2.size(), hipMemcpyHostToDevice, stream), "cold_push_w2_bx2");
        }
        if (bw.exp_var_inter) {
            nc_hip_check(hipMemcpyAsync(bw.d_exp_inter, bw.h_exp_inter.data(), bw.h_exp_inter.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream), "cold_push_inter");
        }
    }
    nc_hip_check(hipMemcpyAsync(d_moe_slot_ids + base, h_slots, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, stream), "cold_push_slots");
    return true;
}

void NemoChonkModel::run_cold_moe_prefill(NemoChonkBlockWeights& bw, int T) {
    const int K_exp = cfg.moe.num_experts_per_tok;
    const size_t n = (size_t)T * (size_t)K_exp;
    int32_t* h_ids = h_cold_ids_pinned;
    int32_t* h_slots = h_cold_slots_pinned;
    nc_hip_check(hipMemcpyAsync(h_ids, d_moe_ids, n * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "cold_pf_ids");
    nc_hip_check(hipStreamSynchronize(stream), "cold_pf_sync");

    std::fill(h_slots, h_slots + n, -1);
    std::vector<int32_t> uniq_cold;
    std::vector<uint8_t> seen_cold((size_t)cold_plan.n_cold, 0);
    bool any_hot = false;
    for (size_t i = 0; i < n; ++i) {
        int32_t ge = h_ids[i];
        if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) continue;
        int32_t le = ge - tp_plan.e_start;
        if (le < cold_plan.n_hot) {
            h_slots[i] = le;
            any_hot = true;
            ++cold_hits;
        } else {
            int32_t ci = le - cold_plan.n_hot;
            if (ci >= 0 && ci < cold_plan.n_cold && !seen_cold[(size_t)ci]) {
                seen_cold[(size_t)ci] = 1;
                uniq_cold.push_back(ci);
            }
        }
    }

    const int total_vram_slots = cold_plan.n_hot + cold_plan.n_dyn_slots;
    bool first_pass = true;
    auto launch_grouped_pass = [&](bool accumulate) {
        nc_hip_check(hipMemcpyAsync(d_moe_slot_ids, h_slots, n * sizeof(int32_t), hipMemcpyHostToDevice, stream), "cold_pf_slots");
        if (bw.has_exl3_experts()) {
            const uint32_t I_use = bw.exp_max_inter > 0u ? bw.exp_max_inter : (uint32_t)cfg.moe.expert_hidden_dim;
            rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
                reinterpret_cast<const uint16_t*>(d_h_lat),
                bw.exp_w1_trellis, bw.exp_w1_suh, bw.exp_w1_svh,
                bw.exp_w1_bits_x2, bw.exp_w1_stride_bytes,
                d_moe_slot_ids, nullptr, d_exl3_moe_inter,
                (uint32_t)T, (uint32_t)K_exp, I_use, (uint32_t)cfg.moe.expert_latent_dim,
                0u, (uint32_t)total_vram_slots, cfg.clamped_relu2_scale, stream, false,
                bw.d_exp_w1_bits_x2, bw.d_exp_w1_offsets,
                bw.exp_w1_mixed ? bw.h_exp_w1_bits_x2.data() : nullptr,
                bw.exp_w1_mixed ? bw.h_exp_w1_offsets.data() : nullptr,
                bw.d_exp_inter, bw.d_exp_inter_offsets,
                bw.exp_var_inter ? bw.h_exp_inter.data() : nullptr,
                bw.exp_var_inter ? bw.h_exp_inter_offsets.data() : nullptr);
            rocm_exl3::launch_exl3_moe_down_accum(
                d_exl3_moe_inter,
                bw.exp_w2_trellis, bw.exp_w2_suh, bw.exp_w2_svh,
                bw.exp_w2_bits_x2, bw.exp_w2_stride_bytes,
                d_moe_slot_ids, d_moe_wts, nullptr, d_y_lat_f32,
                (uint32_t)T, (uint32_t)K_exp, (uint32_t)cfg.moe.expert_latent_dim, I_use,
                0u, (uint32_t)total_vram_slots, stream, false, !accumulate,
                bw.d_exp_w2_bits_x2, bw.d_exp_w2_offsets,
                bw.exp_w2_mixed ? bw.h_exp_w2_bits_x2.data() : nullptr,
                bw.exp_w2_mixed ? bw.h_exp_w2_offsets.data() : nullptr,
                bw.d_exp_inter, bw.d_exp_inter_offsets,
                bw.exp_var_inter ? bw.h_exp_inter.data() : nullptr,
                bw.exp_var_inter ? bw.h_exp_inter_offsets.data() : nullptr,
                true);
            launch_nemochonk_f32_to_bf16(d_y_lat_f32, d_y_lat, T * cfg.moe.expert_latent_dim, stream);
            return;
        }
        if (total_vram_slots <= 512) {
            launch_nemochonk_moe_group_tokens(
                d_moe_slot_ids, d_moe_exp_offsets, d_moe_sorted_pairs,
                T, K_exp, total_vram_slots, stream);
            launch_nemochonk_mxfp4_expert_w1_grouped(
                d_h_lat, d_moe_exp_offsets, d_moe_sorted_pairs,
                bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                total_vram_slots, K_exp, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                cfg.clamped_relu2_scale, stream);
            launch_nemochonk_mxfp4_expert_w2_grouped(
                d_moe_inter, d_moe_exp_offsets, d_moe_sorted_pairs, d_moe_wts,
                bw.exp_w2, bw.exp_w2_scale, d_y_lat_f32, d_y_lat,
                T, total_vram_slots, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                stream, accumulate);
        } else {
            launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                d_h_lat, d_moe_slot_ids, bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                T, K_exp, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                cfg.clamped_relu2_scale, stream);
            launch_nemochonk_mxfp4_expert_w2_accum(
                d_moe_inter, d_moe_slot_ids, d_moe_wts, bw.exp_w2, bw.exp_w2_scale, d_y_lat,
                T, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                stream, d_y_lat_f32, accumulate);
        }
    };

    if (any_hot) {
        launch_grouped_pass(false);
        first_pass = false;
    } else if (uniq_cold.empty()) {
        nc_hip_check(hipMemsetAsync(d_y_lat_f32, 0, (size_t)T * (size_t)cfg.moe.expert_latent_dim * sizeof(float), stream), "cold_pf_zero");
        launch_nemochonk_f32_to_bf16(d_y_lat_f32, d_y_lat, T * cfg.moe.expert_latent_dim, stream);
        return;
    }

    auto& cc = bw.cold_cache;
    std::vector<int32_t> cold_to_slot((size_t)cold_plan.n_cold, -1);
    const int wave_cap = std::max(1, cold_plan.n_dyn_slots);
    for (size_t w0 = 0; w0 < uniq_cold.size(); w0 += (size_t)wave_cap) {
        size_t w1 = std::min(uniq_cold.size(), w0 + (size_t)wave_cap);
        if (!first_pass) {
            nc_hip_check(hipStreamSynchronize(stream), "cold_pf_wave_sync");
        }
        std::vector<uint8_t> locked((size_t)cold_plan.n_dyn_slots, 0);
        for (size_t wi = w0; wi < w1; ++wi) {
            int32_t ci = uniq_cold[wi];
            int32_t s = cc.expert_to_slot[(size_t)ci];
            if (s >= 0) locked[(size_t)s] = 1;
        }
        struct PendingMiss {
            NemoChonkColdExpertSpans spans;
            int dst_slot;
        };
        std::vector<PendingMiss> misses;
        std::fill(cold_to_slot.begin(), cold_to_slot.end(), -1);

        for (size_t wi = w0; wi < w1; ++wi) {
            int32_t ci = uniq_cold[wi];
            int hit = cc.expert_to_slot[(size_t)ci];
            if (hit < 0) {
                ++cold_misses;
                int victim = -1;
                for (int s = 0; s < cold_plan.n_dyn_slots; ++s) {
                    if (locked[(size_t)s]) continue;
                    if (victim < 0 || cc.slot_stamp[(size_t)s] < cc.slot_stamp[(size_t)victim]) victim = s;
                }
                if (victim < 0) victim = 0;
                int32_t prev_exp = cc.slot_expert[(size_t)victim];
                if (prev_exp >= 0 && prev_exp < cold_plan.n_cold) {
                    cc.expert_to_slot[(size_t)prev_exp] = -1;
                }
                cc.slot_expert[(size_t)victim] = ci;
                cc.expert_to_slot[(size_t)ci] = victim;
                misses.push_back({cc.cold_spans[(size_t)ci], cold_plan.n_hot + victim});
                hit = victim;
            } else {
                ++cold_hits;
            }
            locked[(size_t)hit] = 1;
            cc.slot_stamp[(size_t)hit] = ++cc.tick;
            cold_to_slot[(size_t)ci] = cold_plan.n_hot + hit;
        }

        for (size_t m0 = 0; m0 < misses.size(); m0 += (size_t)cold_stage_slots) {
            size_t m1 = std::min(misses.size(), m0 + (size_t)cold_stage_slots);
            if (m0 > 0) {
                nc_hip_check(hipStreamSynchronize(stream), "cold_pf_stage_sync");
            }
            std::vector<std::pair<NemoChonkColdExpertSpans, uint8_t*>> io_reqs;
            io_reqs.reserve(m1 - m0);
            for (size_t mi = m0; mi < m1; ++mi) {
                uint8_t* stage_ptr = h_cold_stage_pinned + (mi - m0) * cold_plan.aligned_expert_bytes;
                io_reqs.push_back({misses[mi].spans, stage_ptr});
            }
            read_cold_experts_parallel(io_reqs);
            for (size_t mi = m0; mi < m1; ++mi) {
                const uint8_t* stage_ptr = h_cold_stage_pinned + (mi - m0) * cold_plan.aligned_expert_bytes;
                int dst_slot = misses[mi].dst_slot;
                if (bw.has_exl3_experts()) {
                    const auto& sp = misses[mi].spans;
                    const size_t w1_len = sp.len[0] ? (size_t)sp.len[0] : cold_plan.w1_bytes;
                    const size_t w2_len = sp.len[3] ? (size_t)sp.len[3] : cold_plan.w2_bytes;
                    const size_t w1_dst_off = bw.exp_w1_mixed
                        ? (size_t)bw.h_exp_w1_offsets[(size_t)dst_slot]
                        : (size_t)dst_slot * (size_t)bw.exp_w1_stride_bytes;
                    const size_t w2_dst_off = bw.exp_w2_mixed
                        ? (size_t)bw.h_exp_w2_offsets[(size_t)dst_slot]
                        : (size_t)dst_slot * (size_t)bw.exp_w2_stride_bytes;
                    nc_hip_check(hipMemcpyAsync(
                        bw.exp_w1_trellis + w1_dst_off,
                        stage_ptr + cold_plan.off_w1, w1_len, hipMemcpyHostToDevice, stream), "cold_pf_exl3_w1");
                    nc_hip_check(hipMemcpyAsync(
                        reinterpret_cast<uint8_t*>(bw.exp_w1_suh) + (size_t)dst_slot * cold_plan.w1_suh_bytes,
                        stage_ptr + cold_plan.off_w1_suh, cold_plan.w1_suh_bytes, hipMemcpyHostToDevice, stream), "cold_pf_exl3_w1_suh");
                    const size_t inter_dst_b = bw.exp_var_inter
                        ? (size_t)bw.h_exp_inter_offsets[(size_t)dst_slot] * sizeof(uint16_t)
                        : (size_t)dst_slot * (size_t)bw.exp_max_inter * sizeof(uint16_t);
                    nc_hip_check(hipMemcpyAsync(
                        reinterpret_cast<uint8_t*>(bw.exp_w1_svh) + inter_dst_b,
                        stage_ptr + cold_plan.off_w1_svh, sp.len[2], hipMemcpyHostToDevice, stream), "cold_pf_exl3_w1_svh");
                    nc_hip_check(hipMemcpyAsync(
                        bw.exp_w2_trellis + w2_dst_off,
                        stage_ptr + cold_plan.off_w2, w2_len, hipMemcpyHostToDevice, stream), "cold_pf_exl3_w2");
                    nc_hip_check(hipMemcpyAsync(
                        reinterpret_cast<uint8_t*>(bw.exp_w2_suh) + inter_dst_b,
                        stage_ptr + cold_plan.off_w2_suh, sp.len[4], hipMemcpyHostToDevice, stream), "cold_pf_exl3_w2_suh");
                    nc_hip_check(hipMemcpyAsync(
                        reinterpret_cast<uint8_t*>(bw.exp_w2_svh) + (size_t)dst_slot * cold_plan.w2_svh_bytes,
                        stage_ptr + cold_plan.off_w2_svh, cold_plan.w2_svh_bytes, hipMemcpyHostToDevice, stream), "cold_pf_exl3_w2_svh");
                    if (bw.exp_w1_mixed) bw.h_exp_w1_bits_x2[(size_t)dst_slot] = sp.w1_bits_x2;
                    if (bw.exp_w2_mixed) bw.h_exp_w2_bits_x2[(size_t)dst_slot] = sp.w2_bits_x2;
                    if (bw.exp_var_inter) bw.h_exp_inter[(size_t)dst_slot] = sp.inter_dim;
                } else {
                    nc_hip_check(hipMemcpyAsync(
                        bw.exp_w1 + (size_t)dst_slot * cold_plan.w1_bytes,
                        stage_ptr + cold_plan.off_w1, cold_plan.w1_bytes, hipMemcpyHostToDevice, stream), "cold_pf_w1");
                    nc_hip_check(hipMemcpyAsync(
                        bw.exp_w1_scale + (size_t)dst_slot * cold_plan.w1s_bytes,
                        stage_ptr + cold_plan.off_w1s, cold_plan.w1s_bytes, hipMemcpyHostToDevice, stream), "cold_pf_w1s");
                    nc_hip_check(hipMemcpyAsync(
                        bw.exp_w2 + (size_t)dst_slot * cold_plan.w2_bytes,
                        stage_ptr + cold_plan.off_w2, cold_plan.w2_bytes, hipMemcpyHostToDevice, stream), "cold_pf_w2");
                    nc_hip_check(hipMemcpyAsync(
                        bw.exp_w2_scale + (size_t)dst_slot * cold_plan.w2s_bytes,
                        stage_ptr + cold_plan.off_w2s, cold_plan.w2s_bytes, hipMemcpyHostToDevice, stream), "cold_pf_w2s");
                }
            }
        }

        if (!misses.empty() && bw.has_exl3_experts()) {
            if (bw.exp_w1_mixed) {
                nc_hip_check(hipMemcpyAsync(bw.d_exp_w1_bits_x2, bw.h_exp_w1_bits_x2.data(), bw.h_exp_w1_bits_x2.size(), hipMemcpyHostToDevice, stream), "cold_pf_push_w1_bx2");
            }
            if (bw.exp_w2_mixed) {
                nc_hip_check(hipMemcpyAsync(bw.d_exp_w2_bits_x2, bw.h_exp_w2_bits_x2.data(), bw.h_exp_w2_bits_x2.size(), hipMemcpyHostToDevice, stream), "cold_pf_push_w2_bx2");
            }
            if (bw.exp_var_inter) {
                nc_hip_check(hipMemcpyAsync(bw.d_exp_inter, bw.h_exp_inter.data(), bw.h_exp_inter.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream), "cold_pf_push_inter");
            }
        }
        std::fill(h_slots, h_slots + n, -1);
        for (size_t i = 0; i < n; ++i) {
            int32_t ge = h_ids[i];
            if (ge < tp_plan.e_start || ge >= tp_plan.e_start + tp_plan.e_count) continue;
            int32_t le = ge - tp_plan.e_start;
            if (le >= cold_plan.n_hot) {
                int32_t ci = le - cold_plan.n_hot;
                if (ci >= 0 && ci < cold_plan.n_cold && cold_to_slot[(size_t)ci] >= 0) {
                    h_slots[i] = cold_to_slot[(size_t)ci];
                }
            }
        }
        launch_grouped_pass(!first_pass);
        first_pass = false;
    }
}

void NemoChonkModel::invalidate_graphs_if_scratch_changed() {
    if (!has_exl3_weights) return;
    uint64_t eg = rocm_exl3::get_exl3_rocm_scratch_generation();
    if (eg == hip_graph_exl3_gen) return;
    if (df2.loaded) {
        df2.engine.invalidate_draft_graphs();
    }
    for (auto& sl : slots) {
        if (sl.decode_graph_exec) { (void)hipGraphExecDestroy(sl.decode_graph_exec); sl.decode_graph_exec = nullptr; }
        if (sl.decode_graph) { (void)hipGraphDestroy(sl.decode_graph); sl.decode_graph = nullptr; }
        sl.decode_graph_captured = false;
        sl.decode_graph_warmed = false;
        for (int i = 0; i <= kMaxVerifyT; ++i) {
            if (sl.verify_graph_execs[i]) { (void)hipGraphExecDestroy(sl.verify_graph_execs[i]); sl.verify_graph_execs[i] = nullptr; }
            if (sl.verify_graphs[i]) { (void)hipGraphDestroy(sl.verify_graphs[i]); sl.verify_graphs[i] = nullptr; }
            sl.verify_graph_captured[i] = false;
            sl.verify_graph_warmed[i] = false;
            if (sl.verify_logits_graph_execs[i]) { (void)hipGraphExecDestroy(sl.verify_logits_graph_execs[i]); sl.verify_logits_graph_execs[i] = nullptr; }
            if (sl.verify_logits_graphs[i]) { (void)hipGraphDestroy(sl.verify_logits_graphs[i]); sl.verify_logits_graphs[i] = nullptr; }
            sl.verify_logits_graph_captured[i] = false;
            sl.verify_logits_graph_warmed[i] = false;
            if (sl.tree_verify_graph_execs[i]) { (void)hipGraphExecDestroy(sl.tree_verify_graph_execs[i]); sl.tree_verify_graph_execs[i] = nullptr; }
            if (sl.tree_verify_graphs[i]) { (void)hipGraphDestroy(sl.tree_verify_graphs[i]); sl.tree_verify_graphs[i] = nullptr; }
            sl.tree_verify_graph_captured[i] = false;
            sl.tree_verify_graph_warmed[i] = false;
            if (sl.tree_verify_logits_graph_execs[i]) { (void)hipGraphExecDestroy(sl.tree_verify_logits_graph_execs[i]); sl.tree_verify_logits_graph_execs[i] = nullptr; }
            if (sl.tree_verify_logits_graphs[i]) { (void)hipGraphDestroy(sl.tree_verify_logits_graphs[i]); sl.tree_verify_logits_graphs[i] = nullptr; }
            sl.tree_verify_logits_graph_captured[i] = false;
            sl.tree_verify_logits_graph_warmed[i] = false;
        }
        for (int i = 0; i < kMaxVerifyT; ++i) {
            if (sl.mtp_draft_graph_execs[i]) { (void)hipGraphExecDestroy(sl.mtp_draft_graph_execs[i]); sl.mtp_draft_graph_execs[i] = nullptr; }
            if (sl.mtp_draft_graphs[i]) { (void)hipGraphDestroy(sl.mtp_draft_graphs[i]); sl.mtp_draft_graphs[i] = nullptr; }
            sl.mtp_draft_graph_captured[i] = false;
            sl.mtp_draft_graph_warmed[i] = false;
            if (sl.mtp_sampled_draft_graph_execs[i]) { (void)hipGraphExecDestroy(sl.mtp_sampled_draft_graph_execs[i]); sl.mtp_sampled_draft_graph_execs[i] = nullptr; }
            if (sl.mtp_sampled_draft_graphs[i]) { (void)hipGraphDestroy(sl.mtp_sampled_draft_graphs[i]); sl.mtp_sampled_draft_graphs[i] = nullptr; }
            sl.mtp_sampled_draft_graph_captured[i] = false;
            sl.mtp_sampled_draft_graph_warmed[i] = false;
        }
        for (int i = 0; i <= kMaxMtpTreeNodes; ++i) {
            if (sl.mtp_tree_draft_graph_execs[i]) { (void)hipGraphExecDestroy(sl.mtp_tree_draft_graph_execs[i]); sl.mtp_tree_draft_graph_execs[i] = nullptr; }
            if (sl.mtp_tree_draft_graphs[i]) { (void)hipGraphDestroy(sl.mtp_tree_draft_graphs[i]); sl.mtp_tree_draft_graphs[i] = nullptr; }
            sl.mtp_tree_draft_graph_captured[i] = false;
            sl.mtp_tree_draft_graph_warmed[i] = false;
        }
        for (int t = 0; t <= kMaxVerifyT; ++t) {
            for (int b = 0; b < kMaxVerifyT; ++b) {
                if (sl.mtp_chain_graph_execs[t][b]) { (void)hipGraphExecDestroy(sl.mtp_chain_graph_execs[t][b]); sl.mtp_chain_graph_execs[t][b] = nullptr; }
                if (sl.mtp_chain_graphs[t][b]) { (void)hipGraphDestroy(sl.mtp_chain_graphs[t][b]); sl.mtp_chain_graphs[t][b] = nullptr; }
                sl.mtp_chain_graph_captured[t][b] = false;
                sl.mtp_chain_graph_warmed[t][b] = false;
            }
        }
    }
    for (size_t i = 0; i < batch_graph_execs.size(); ++i) {
        if (batch_graph_execs[i]) { (void)hipGraphExecDestroy(batch_graph_execs[i]); batch_graph_execs[i] = nullptr; }
        if (batch_graphs[i]) { (void)hipGraphDestroy(batch_graphs[i]); batch_graphs[i] = nullptr; }
        batch_graph_captured[i] = false;
        if (i < batch_graph_warmed.size()) batch_graph_warmed[i] = false;
    }
    hip_graph_exl3_gen = eg;
}

void NemoChonkModel::run_moe_routed_experts(
    NemoChonkBlockWeights& bw,
    int T,
    bool allow_prefill_cold,
    int e_start_override,
    int e_count_override) {
    (void)e_start_override;
    const int e_count_use = (e_count_override >= 0) ? e_count_override : tp_plan.e_count;
    const int K_exp = cfg.moe.num_experts_per_tok;
    const int I = cfg.moe.expert_hidden_dim;
    const int D_lat = cfg.moe.expert_latent_dim;
    if (bw.has_exl3_experts()) {
        const uint32_t I_use = bw.exp_max_inter > 0u ? bw.exp_max_inter : (uint32_t)I;
        const bool use_cold = (cold_plan.n_cold > 0) && (bw.spec.moe_idx < cfg.num_moe_blocks);
        if (use_cold) {
            if (allow_prefill_cold && T > 4) {
                run_cold_moe_prefill(bw, T);
                return;
            }
            const int vram_slots = cold_plan.n_hot + cold_plan.n_dyn_slots;
            int t0 = 0;
            while (t0 < T) {
                int t_sub = std::min(4, T - t0);
                if (!resolve_cold_slots(bw, t0, t_sub)) {
                    t_sub = 1;
                    resolve_cold_slots(bw, t0, 1);
                }
                rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
                    reinterpret_cast<const uint16_t*>(d_h_lat + (size_t)t0 * (size_t)D_lat),
                    bw.exp_w1_trellis, bw.exp_w1_suh, bw.exp_w1_svh,
                    bw.exp_w1_bits_x2, bw.exp_w1_stride_bytes,
                    d_moe_slot_ids + (size_t)t0 * (size_t)K_exp,
                    nullptr, d_exl3_moe_inter,
                    (uint32_t)t_sub, (uint32_t)K_exp, I_use, (uint32_t)D_lat,
                    0u, (uint32_t)vram_slots, cfg.clamped_relu2_scale, stream, false,
                    bw.d_exp_w1_bits_x2, bw.d_exp_w1_offsets,
                    bw.exp_w1_mixed ? bw.h_exp_w1_bits_x2.data() : nullptr,
                    bw.exp_w1_mixed ? bw.h_exp_w1_offsets.data() : nullptr,
                    bw.d_exp_inter, bw.d_exp_inter_offsets,
                    bw.exp_var_inter ? bw.h_exp_inter.data() : nullptr,
                    bw.exp_var_inter ? bw.h_exp_inter_offsets.data() : nullptr);
                rocm_exl3::launch_exl3_moe_down_accum(
                    d_exl3_moe_inter,
                    bw.exp_w2_trellis, bw.exp_w2_suh, bw.exp_w2_svh,
                    bw.exp_w2_bits_x2, bw.exp_w2_stride_bytes,
                    d_moe_slot_ids + (size_t)t0 * (size_t)K_exp,
                    d_moe_wts + (size_t)t0 * (size_t)K_exp,
                    nullptr, d_y_lat_f32 + (size_t)t0 * (size_t)D_lat,
                    (uint32_t)t_sub, (uint32_t)K_exp, (uint32_t)D_lat, I_use,
                    0u, (uint32_t)vram_slots, stream, false, true,
                    bw.d_exp_w2_bits_x2, bw.d_exp_w2_offsets,
                    bw.exp_w2_mixed ? bw.h_exp_w2_bits_x2.data() : nullptr,
                    bw.exp_w2_mixed ? bw.h_exp_w2_offsets.data() : nullptr,
                    bw.d_exp_inter, bw.d_exp_inter_offsets,
                    bw.exp_var_inter ? bw.h_exp_inter.data() : nullptr,
                    bw.exp_var_inter ? bw.h_exp_inter_offsets.data() : nullptr,
                    true);
                launch_nemochonk_f32_to_bf16(
                    d_y_lat_f32 + (size_t)t0 * (size_t)D_lat,
                    d_y_lat + (size_t)t0 * (size_t)D_lat, t_sub * D_lat, stream);
                t0 += t_sub;
            }
            return;
        }
        rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            reinterpret_cast<const uint16_t*>(d_h_lat),
            bw.exp_w1_trellis, bw.exp_w1_suh, bw.exp_w1_svh,
            bw.exp_w1_bits_x2, bw.exp_w1_stride_bytes,
            d_moe_slot_ids, nullptr, d_exl3_moe_inter,
            (uint32_t)T, (uint32_t)K_exp, I_use, (uint32_t)D_lat,
            0u, (uint32_t)e_count_use, cfg.clamped_relu2_scale, stream, false,
            bw.d_exp_w1_bits_x2, bw.d_exp_w1_offsets,
            bw.exp_w1_mixed ? bw.h_exp_w1_bits_x2.data() : nullptr,
            bw.exp_w1_mixed ? bw.h_exp_w1_offsets.data() : nullptr,
            bw.d_exp_inter, bw.d_exp_inter_offsets,
            bw.exp_var_inter ? bw.h_exp_inter.data() : nullptr,
            bw.exp_var_inter ? bw.h_exp_inter_offsets.data() : nullptr);
        rocm_exl3::launch_exl3_moe_down_accum(
            d_exl3_moe_inter,
            bw.exp_w2_trellis, bw.exp_w2_suh, bw.exp_w2_svh,
            bw.exp_w2_bits_x2, bw.exp_w2_stride_bytes,
            d_moe_slot_ids, d_moe_wts, nullptr, d_y_lat_f32,
            (uint32_t)T, (uint32_t)K_exp, (uint32_t)D_lat, I_use,
            0u, (uint32_t)e_count_use, stream, false, true,
            bw.d_exp_w2_bits_x2, bw.d_exp_w2_offsets,
            bw.exp_w2_mixed ? bw.h_exp_w2_bits_x2.data() : nullptr,
            bw.exp_w2_mixed ? bw.h_exp_w2_offsets.data() : nullptr,
            bw.d_exp_inter, bw.d_exp_inter_offsets,
            bw.exp_var_inter ? bw.h_exp_inter.data() : nullptr,
            bw.exp_var_inter ? bw.h_exp_inter_offsets.data() : nullptr,
            true);
        launch_nemochonk_f32_to_bf16(d_y_lat_f32, d_y_lat, T * D_lat, stream);
        return;
    }
}

void NemoChonkModel::maybe_quantize_mtp_mxfp4(NemoChonkLinearWeight& W) {
    const bool has_src = (W.bf16 != nullptr) || W.is_mxfp8();
    if (!nemochonk_rocm_mtp_mxfp4_eligible(draft_nvfp4, W.is_exl3(), has_src, W.rows, W.cols)) return;
    W.mxfp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)W.rows * (size_t)(W.cols / 2)));
    W.mxfp4_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)W.rows * (size_t)(W.cols / 32)));
    if (W.is_mxfp8()) {
        launch_nemochonk_quantize_mxfp8_to_mxfp4(W.fp8, W.scale_f32, W.scale_u8, W.mxfp4, W.mxfp4_scale, W.rows, W.cols, stream);
        nc_hip_check(hipStreamSynchronize(stream), "mtp_q_fp8_sync");
        gpu_free(W.fp8); W.fp8 = nullptr;
        gpu_free(W.scale_f32); W.scale_f32 = nullptr;
        gpu_free(W.scale_u8); W.scale_u8 = nullptr;
    } else {
        launch_nemochonk_quantize_bf16_to_mxfp4(W.bf16, W.mxfp4, W.mxfp4_scale, W.rows, W.cols, stream);
        nc_hip_check(hipStreamSynchronize(stream), "mtp_q_bf16_sync");
        gpu_free(W.bf16); W.bf16 = nullptr;
    }
}

void NemoChonkModel::linear_proj(int T, const __hip_bfloat16* x, const NemoChonkLinearWeight& W, __hip_bfloat16* y, bool apply_clamped_relu2) {
    if (W.is_mxfp4()) {
        launch_nemochonk_mxfp4_linear(x, W.mxfp4, W.mxfp4_scale, y, T, W.rows, W.cols, stream, apply_clamped_relu2, cfg.clamped_relu2_scale);
        return;
    }
    if (W.is_exl3()) {
        rocm_exl3::launch_hadamard128_pre_bf16_to_f16(
            reinterpret_cast<const uint16_t*>(x), W.exl3_suh, d_exl3_xh_f16,
            (uint32_t)T, (uint32_t)W.cols, stream);
        if (T >= 16) {
            rocm_exl3::launch_exl3_prefill_dense_f16_to_bf16(
                d_exl3_xh_f16, W.exl3_trellis, W.exl3_svh, reinterpret_cast<uint16_t*>(y),
                (uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols, W.exl3_bits_x2, stream, false, false);
            if (apply_clamped_relu2) {
                launch_nemochonk_clamped_relu2_bf16(y, T * W.rows, cfg.clamped_relu2_scale, stream);
            }
        } else {
            rocm_exl3::launch_exl3_gemv_from_xh_f16_to_bf16(
                d_exl3_xh_f16, W.exl3_trellis, W.exl3_svh, reinterpret_cast<uint16_t*>(y),
                (uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols, W.exl3_bits_x2,
                apply_clamped_relu2 ? cfg.clamped_relu2_scale : 0.0f, stream, false);
        }
        return;
    }
    if (W.is_mxfp8()) {
        if (T > 8 && d_fp8_dequant_bf16 && (size_t)W.rows * (size_t)W.cols <= fp8_dequant_cap_elems && (W.cols & 31) == 0) {
            launch_nemochonk_mxfp8_dequant_bf16(W.fp8, W.scale_f32, W.scale_u8, d_fp8_dequant_bf16, W.rows, W.cols, stream);
            float alpha = 1.0f;
            float beta = 0.0f;
            nc_hipblas_check(
                hipblasGemmEx(
                    hipblas,
                    HIPBLAS_OP_T,
                    HIPBLAS_OP_N,
                    W.rows,
                    T,
                    W.cols,
                    &alpha,
                    d_fp8_dequant_bf16,
                    HIP_R_16BF,
                    W.cols,
                    x,
                    HIP_R_16BF,
                    W.cols,
                    &beta,
                    y,
                    HIP_R_16BF,
                    W.rows,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT),
                "linear_proj_fp8_gemm");
            if (apply_clamped_relu2) {
                launch_nemochonk_clamped_relu2_bf16(y, T * W.rows, cfg.clamped_relu2_scale, stream);
            }
            return;
        }
        launch_nemochonk_mxfp8_linear(x, W.fp8, W.scale_f32, W.scale_u8, y, T, W.rows, W.cols, stream, apply_clamped_relu2, cfg.clamped_relu2_scale);
        return;
    }
    if (T >= 1 && T <= 8) {
        launch_nemochonk_bf16_linear(x, W.bf16, y, T, W.rows, W.cols, stream, apply_clamped_relu2, cfg.clamped_relu2_scale);
        return;
    }
    float alpha = 1.0f;
    float beta = 0.0f;
    nc_hipblas_check(
        hipblasGemmEx(
            hipblas,
            HIPBLAS_OP_T,
            HIPBLAS_OP_N,
            W.rows,
            T,
            W.cols,
            &alpha,
            W.bf16,
            HIP_R_16BF,
            W.cols,
            x,
            HIP_R_16BF,
            W.cols,
            &beta,
            y,
            HIP_R_16BF,
            W.rows,
            HIPBLAS_COMPUTE_32F,
            HIPBLAS_GEMM_DEFAULT),
        "linear_proj_gemm");
    if (apply_clamped_relu2) {
        launch_nemochonk_clamped_relu2_bf16(y, T * W.rows, cfg.clamped_relu2_scale, stream);
    }
}

void NemoChonkModel::linear_bf16_to_f32(int T, const __hip_bfloat16* x, const __hip_bfloat16* W, float* y, int N, int K) {
    if (T >= 1 && T <= 8) {
        launch_nemochonk_bf16_linear_f32(x, W, y, T, N, K, stream);
        return;
    }
    float alpha = 1.0f;
    float beta = 0.0f;
    nc_hipblas_check(
        hipblasGemmEx(
            hipblas,
            HIPBLAS_OP_T,
            HIPBLAS_OP_N,
            N,
            T,
            K,
            &alpha,
            W,
            HIP_R_16BF,
            K,
            x,
            HIP_R_16BF,
            K,
            &beta,
            y,
            HIP_R_32F,
            N,
            HIPBLAS_COMPUTE_32F,
            HIPBLAS_GEMM_DEFAULT),
        "linear_bf16_to_f32_gemm");
}

void NemoChonkModel::lm_head_proj(int T, const __hip_bfloat16* x, float* y) {
    if (lm_head.is_exl3()) {
        rocm_exl3::launch_hadamard128_pre_bf16_to_f16(
            reinterpret_cast<const uint16_t*>(x), lm_head.exl3_suh, d_exl3_xh_f16,
            (uint32_t)T, (uint32_t)lm_head.cols, stream);
        rocm_exl3::launch_exl3_gemv_from_xh_f16(
            d_exl3_xh_f16, lm_head.exl3_trellis, lm_head.exl3_svh, y,
            (uint32_t)T, (uint32_t)lm_head.rows, (uint32_t)lm_head.cols, lm_head.exl3_bits_x2, stream, false, false);
        return;
    }
    if (lm_head.is_mxfp8()) {
        launch_nemochonk_mxfp8_linear_f32(x, lm_head.fp8, lm_head.scale_f32, lm_head.scale_u8, y, T, lm_head.rows, lm_head.cols, stream);
        return;
    }
    linear_bf16_to_f32(T, x, lm_head.bf16, y, lm_head.rows, lm_head.cols);
}

void NemoChonkModel::mtp_draft_lm_head_proj(int T, const __hip_bfloat16* x, float* y) {
    const auto& dh = mtp.draft_head;
    if (dh.rows > 0) {
        if (dh.d_q4_w != nullptr) {
            launch_nemochonk_q4_linear_f32(x, dh.d_q4_w, dh.d_q4_sc, y, T, dh.rows, dh.cols, stream);
            return;
        }
        if (dh.exl3_hot.is_exl3()) {
            rocm_exl3::launch_hadamard128_pre_bf16_to_f16(
                reinterpret_cast<const uint16_t*>(x), dh.exl3_hot.exl3_suh, d_exl3_xh_f16,
                (uint32_t)T, (uint32_t)dh.exl3_hot.cols, stream);
            rocm_exl3::launch_exl3_gemv_from_xh_f16(
                d_exl3_xh_f16, dh.exl3_hot.exl3_trellis, dh.exl3_hot.exl3_svh, y,
                (uint32_t)T, (uint32_t)dh.exl3_hot.rows, (uint32_t)dh.exl3_hot.cols, dh.exl3_hot.exl3_bits_x2, stream, false, false);
            return;
        }
    }
    lm_head_proj(T, x, y);
}

void NemoChonkModel::run_mtp_draft_argmax(const __hip_bfloat16* x, int32_t* d_out_tok) {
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
    launch_nemochonk_argmax_f32(d_logits_local, d_out_tok, cfg.vocab_size, stream);
}

void NemoChonkModel::run_eagle3_fuse_in_place(int T, __hip_bfloat16* d_h, const __hip_bfloat16* taps_base) {
    if (!mtp.has_3tap || d_e3_taps == nullptr || T <= 0) return;
    const __hip_bfloat16* src_taps = (taps_base != nullptr) ? taps_base : d_e3_taps;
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

    for (size_t b = 0; b < blocks.size(); ++b) {
        auto& bw = blocks[b];
        bool early_routed = false;
        uint64_t pool_seq = 0u;
        bool pool_early_routed = false;
        if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm_dual(
                d_streams, bw.attn_read_logit, bw.attn_norm, d_norm,
                bw.sc_read_logit, bw.sc_norm, d_sc_norm, T, D, R, eps, stream);
            if (expert_pool_ != nullptr && expert_pool_->has_peer_for_layer((int)b, T)) {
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
                nc_hip_check(hipMemcpyAsync(h_pool_lat_in_.data(), d_h_lat, h_pool_lat_in_.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stream), "pool_lat_d2h");
                nc_hip_check(hipMemcpyAsync(h_pool_ids_.data(), d_moe_ids, h_pool_ids_.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "pool_ids_d2h");
                nc_hip_check(hipMemcpyAsync(h_pool_wts_.data(), d_moe_wts, h_pool_wts_.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "pool_wts_d2h");
                nc_hip_check(hipStreamSynchronize(stream), "pool_sync_d2h");
                pool_seq = expert_pool_->submit_async((int)b, T, K_exp, h_pool_lat_in_.data(), h_pool_ids_.data(), h_pool_wts_.data());
                pool_early_routed = true;
            } else if (cold_plan.n_cold > 0 && T <= 4 && T * cfg.moe.num_experts_per_tok <= cold_plan.n_dyn_slots) {
                linear_bf16_to_f32(T, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
                launch_nemochonk_moe_router_topk(
                    d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                    T, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                    cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                    d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
                nc_hip_check(hipMemcpyAsync(
                    h_cold_ids_pinned, d_moe_ids,
                    (size_t)T * (size_t)cfg.moe.num_experts_per_tok * sizeof(int32_t),
                    hipMemcpyDeviceToHost, stream), "cold_early_ids");
                nc_hip_check(hipEventRecord(cold_router_event, stream), "cold_early_ev");
                early_routed = true;
            }
        } else {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, T, D, R, eps, stream);
        }
        if (mtp.has_3tap && d_e3_taps != nullptr) {
            if ((int)b == kNemoChonkEagle3TapBlock0) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, T, D, 0, eps, stream);
            } else if ((int)b == kNemoChonkEagle3TapBlock1) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, T, D, 1, eps, stream);
            }
        }

        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            int g = bw.spec.gdp_idx;
            const int out_dim_loc = tp_plan.gdp_h_local * cfg.gdp.v_head_dim;
            const __hip_bfloat16* q_in = d_q;
            const __hip_bfloat16* k_in = d_k;
            const __hip_bfloat16* v_in = d_v;
            const __hip_bfloat16* gate_in = d_gate;
            const __hip_bfloat16* dec_in = d_decay;
            const __hip_bfloat16* beta_in = d_beta;
            if (bw.w_qkvg.rows > 0) {
                linear_proj(T, d_norm, bw.w_qkvg, d_qkvg);
                if (T == 1) {
                    q_in = d_qkvg;
                    k_in = q_in + q_dim_loc;
                    v_in = k_in + k_dim_loc;
                    gate_in = v_in + v_dim_loc;
                } else {
                    launch_nemochonk_split_4_bf16(d_qkvg, d_q, d_k, d_v, d_gate, T, q_dim_loc, k_dim_loc, v_dim_loc, out_dim_loc, stream);
                }
            } else {
                linear_proj(T, d_norm, bw.wq, d_q);
                linear_proj(T, d_norm, bw.wk, d_k);
                linear_proj(T, d_norm, bw.wv, d_v);
                linear_proj(T, d_norm, bw.wo_gate, d_gate);
            }
            if (bw.w_db.rows > 0) {
                linear_proj(T, d_norm, bw.w_db, d_db);
                if (T == 1) {
                    dec_in = d_db;
                    beta_in = dec_in + tp_plan.gdp_h_local;
                } else {
                    launch_nemochonk_split_2_bf16(d_db, d_decay, d_beta, T, tp_plan.gdp_h_local, tp_plan.gdp_h_local * cfg.gdp.num_householder, stream);
                }
            } else {
                linear_proj(T, d_norm, bw.w_decay, d_decay);
                linear_proj(T, d_norm, bw.w_beta, d_beta);
            }

            bool has_ckpts = save_verify_ckpts && (df2.loaded || mtp.loaded || spec_ngram);
            __hip_bfloat16* qc = has_ckpts ? sl.ckpt_q_conv[(size_t)g] : nullptr;
            __hip_bfloat16* kc = has_ckpts ? sl.ckpt_k_conv[(size_t)g] : nullptr;
            __hip_bfloat16* vc = has_ckpts ? sl.ckpt_v_conv[(size_t)g] : nullptr;
            float* sc = has_ckpts ? sl.ckpt_ssm[(size_t)g] : nullptr;

            if (d_tree_parent_ptr != nullptr && has_ckpts) {
                launch_nemochonk_gdp_conv1d_silu_tree(q_in, bw.q_conv1d, sl.gdp_q_conv[(size_t)g], d_q_conv, d_tree_parent_ptr, T, q_dim_loc, cfg.gdp.conv_kernel_size, stream, qc);
                launch_nemochonk_gdp_conv1d_silu_tree(k_in, bw.k_conv1d, sl.gdp_k_conv[(size_t)g], d_k_conv, d_tree_parent_ptr, T, k_dim_loc, cfg.gdp.conv_kernel_size, stream, kc);
                launch_nemochonk_gdp_conv1d_silu_tree(v_in, bw.v_conv1d, sl.gdp_v_conv[(size_t)g], d_v_conv, d_tree_parent_ptr, T, v_dim_loc, cfg.gdp.conv_kernel_size, stream, vc);

                launch_nemochonk_gdp_recurrence_tree(
                    d_q_conv, d_k_conv, d_v_conv, dec_in, beta_in,
                    bw.A_log, bw.dt_bias, sl.gdp_ssm[(size_t)g], d_attn_out, d_tree_parent_ptr,
                    T, tp_plan.gdp_h_local, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                    cfg.gdp.num_householder, cfg.gdp.has_decay_lower_bound, cfg.gdp.decay_lower_bound, stream, sc);
            } else {
                launch_nemochonk_gdp_conv1d_silu_qkv(
                    q_in, k_in, v_in, bw.q_conv1d, bw.k_conv1d, bw.v_conv1d,
                    sl.gdp_q_conv[(size_t)g], sl.gdp_k_conv[(size_t)g], sl.gdp_v_conv[(size_t)g],
                    d_q_conv, d_k_conv, d_v_conv, T, q_dim_loc, k_dim_loc, v_dim_loc,
                    cfg.gdp.conv_kernel_size, stream, qc, kc, vc);

                launch_nemochonk_gdp_recurrence(
                    d_q_conv, d_k_conv, d_v_conv, dec_in, beta_in,
                    bw.A_log, bw.dt_bias, sl.gdp_ssm[(size_t)g], d_attn_out,
                    T, tp_plan.gdp_h_local, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                    cfg.gdp.num_householder, cfg.gdp.has_decay_lower_bound, cfg.gdp.decay_lower_bound, stream, sc);
            }

            launch_nemochonk_gdp_gated_rmsnorm(
                d_attn_out, gate_in, bw.o_norm, d_attn_normed,
                T, tp_plan.gdp_h_local, cfg.gdp.v_head_dim, eps, stream);

            linear_proj(T, d_attn_normed, bw.wo, d_mixer_out);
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

            const int dsa_q_dim_loc = tp_plan.dsa_h_local * cfg.head_dim;
            const int dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;
            const __hip_bfloat16* dq_in = d_q;
            const __hip_bfloat16* dk_in = d_k;
            const __hip_bfloat16* dv_in = d_v;
            if (bw.w_qkv.rows > 0) {
                linear_proj(T, d_norm, bw.w_qkv, d_qkvg);
                if (T == 1) {
                    dq_in = d_qkvg;
                    dk_in = dq_in + dsa_q_dim_loc;
                    dv_in = dk_in + dsa_kv_dim;
                } else {
                    launch_nemochonk_split_4_bf16(d_qkvg, d_q, d_k, d_v, nullptr, T, dsa_q_dim_loc, dsa_kv_dim, dsa_kv_dim, 0, stream);
                }
            } else {
                linear_proj(T, d_norm, bw.wq, d_q);
                linear_proj(T, d_norm, bw.wk, d_k);
                linear_proj(T, d_norm, bw.wv, d_v);
            }

            launch_nemochonk_kv_fp8_cache_write(
                dk_in, dv_in, sl.dsa_kv_cache[(size_t)d_idx], T, start_pos, d_pos_ptr, cfg.head_dim, 0.0f, stream);

            float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
            launch_nemochonk_sparse_mqa_attn(
                dq_in, sl.dsa_kv_cache[(size_t)d_idx], d_topk_indices, d_attn_out,
                T, tp_plan.dsa_h_local, cfg.head_dim, cfg.dsa.topk, attn_scale, stream,
                nullptr, nullptr, d_dsa_splitk_out, d_dsa_splitk_ml, kDsaSplitkMaxT);

            linear_proj(T, d_attn_out, bw.wo, d_mixer_out);
        }

        launch_nemochonk_wide_residual_write(
            d_streams, d_mixer_out, nullptr, bw.attn_write_logit, bw.attn_ret_logit,
            T, D, R, cfg.max_forget, stream);

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, T, D, R, eps, stream);
            linear_proj(T, d_norm, bw.dense_w1, d_dense_inter, true);
            linear_proj(T, d_dense_inter, bw.dense_w2, d_ffn_out);
            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, nullptr, bw.ffn_write_logit, bw.ffn_ret_logit,
                T, D, R, cfg.max_forget, stream);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, T, D, R, eps, stream);

            linear_proj(T, d_norm, bw.shared_w1, d_dense_inter, true);
            linear_proj(T, d_dense_inter, bw.shared_w2, d_shared_out);

            bool used_remote_pool = false;
            if (pool_seq != 0u) {
                h_pool_lat_out_.resize((size_t)T * (size_t)cfg.moe.expert_latent_dim);
                if (expert_pool_->await_or_fallback(pool_seq, h_pool_lat_out_.data(), expert_pool_deadline_ms_)) {
                    nc_hip_check(hipMemcpyAsync(
                        d_y_lat, h_pool_lat_out_.data(),
                        h_pool_lat_out_.size() * sizeof(uint16_t),
                        hipMemcpyHostToDevice, stream), "pool_y_h2d");
                    used_remote_pool = true;
                }
            }
            if (!used_remote_pool) {
            if (!early_routed && !pool_early_routed) {
                linear_bf16_to_f32(T, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
                launch_nemochonk_moe_router_topk(
                    d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                    T, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                    cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                    d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
            }
            if (!pool_early_routed) {
                linear_proj(T, d_sc_norm, bw.down_proj, d_h_lat);
            }
            if (bw.has_exl3_experts()) {
                run_moe_routed_experts(bw, T, true);
            } else if (cold_plan.n_cold > 0) {
                if (early_routed) {
                    const int K_exp = cfg.moe.num_experts_per_tok;
                    resolve_cold_slots(bw, 0, T, true);
                    launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                        d_h_lat, d_moe_slot_ids, bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                        T, K_exp, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                        cfg.clamped_relu2_scale, stream);
                    launch_nemochonk_mxfp4_expert_w2_accum(
                        d_moe_inter, d_moe_slot_ids, d_moe_wts, bw.exp_w2, bw.exp_w2_scale, d_y_lat,
                        T, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                        stream, d_y_lat_f32);
                } else if (T > 4) {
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
                        launch_nemochonk_mxfp4_expert_w2_accum(
                            d_moe_inter,
                            d_moe_slot_ids + (size_t)t0 * K_exp,
                            d_moe_wts + (size_t)t0 * K_exp,
                            bw.exp_w2, bw.exp_w2_scale,
                            d_y_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                            t_sub, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                            stream, d_y_lat_f32);
                        t0 += t_sub;
                    }
                }
            } else if (T >= 16 && cfg.moe.num_experts <= 512) {
                launch_nemochonk_moe_group_tokens(
                    d_moe_slot_ids, d_moe_exp_offsets, d_moe_sorted_pairs,
                    T, cfg.moe.num_experts_per_tok, cfg.moe.num_experts, stream);
                launch_nemochonk_mxfp4_expert_w1_grouped(
                    d_h_lat, d_moe_exp_offsets, d_moe_sorted_pairs,
                    bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_grouped(
                    d_moe_inter, d_moe_exp_offsets, d_moe_sorted_pairs, d_moe_wts,
                    bw.exp_w2, bw.exp_w2_scale, d_y_lat_f32, d_y_lat,
                    T, cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, stream);
            } else if (T >= 2 && T < 16 && cfg.moe.num_experts <= 512) {
                int max_active = std::min(T * cfg.moe.num_experts_per_tok, cfg.moe.num_experts);
                launch_nemochonk_moe_group_tokens_compact(
                    d_moe_slot_ids, d_moe_active_experts, d_moe_exp_offsets,
                    d_moe_sorted_pairs, d_moe_num_active,
                    T, cfg.moe.num_experts_per_tok, cfg.moe.num_experts, stream);
                launch_nemochonk_mxfp4_expert_w1_grouped_small(
                    d_h_lat, d_moe_active_experts, d_moe_exp_offsets,
                    d_moe_sorted_pairs, d_moe_num_active,
                    bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    max_active, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_grouped_small(
                    d_moe_inter, d_moe_active_experts, d_moe_exp_offsets,
                    d_moe_sorted_pairs, d_moe_num_active, d_moe_wts,
                    bw.exp_w2, bw.exp_w2_scale, d_y_lat_f32, d_y_lat,
                    T, max_active, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, stream);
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

    if (all_t_logits && (df2.loaded || mtp.loaded || spec_ngram)) {
        launch_nemochonk_wide_residual_read_rmsnorm(d_streams, d_final_read_logit, d_final_norm, d_verify_h, T, D, R, eps, stream);
        lm_head_proj(T, d_verify_h, d_logits_local);
        if (!need_full_logits) {
            launch_nemochonk_argmax_f32_batch(d_logits_local, d_verify_argmax, T, cfg.vocab_size, stream);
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
            if (!need_full_logits) {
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
        nc_hip_check(hipMemcpyAsync(
            sl.mtp_last_hidden,
            d_mtp_h + (size_t)(T - 1) * (size_t)D,
            (size_t)D * sizeof(__hip_bfloat16),
            hipMemcpyDeviceToDevice, stream), "mtp_save_last_h");
        sl.mtp_last_pos = start_pos + T - 1;
        return;
    }

    if (compute_logits) {
        const __hip_bfloat16* last_stream = d_streams + (int64_t)(T - 1) * R * D;
        launch_nemochonk_wide_residual_read_rmsnorm(last_stream, d_final_read_logit, d_final_norm, d_norm, 1, D, R, eps, stream);
        lm_head_proj(1, d_norm, d_logits_local);
        if (mtp.loaded && d_pos_ptr == nullptr) {
            if (mtp.has_3tap && d_e3_taps != nullptr) {
                run_eagle3_fuse_in_place(1, d_norm, d_e3_taps + (size_t)(T - 1) * 3u * (size_t)D);
            }
            nc_hip_check(hipMemcpyAsync(sl.mtp_last_hidden, d_norm, (size_t)D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream), "mtp_save_h1");
            sl.mtp_last_pos = start_pos + T - 1;
        }
        if (!need_full_logits) {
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
        if (seg.first_pos > 0 && sl.mtp_last_pos >= 0 && seg.first_pos != sl.mtp_last_pos + 1) {
            sl.mtp_context_valid = false;
            sl.mtp_ring.reset();
            sl.mtp_last_pos = -1;
            return;
        }
        nc_hip_check(hipMemcpyAsync(
            d_tok_ids,
            sl.mtp_ring.tokens + seg.ring_start,
            (size_t)N * sizeof(int32_t),
            hipMemcpyHostToDevice, stream), "mtp_ring_toks");
        launch_nemochonk_mtp_tap_ring_extract_h(
            sl.mtp_tap_ring, d_mtp_h, seg.ring_start, N, D, mtp.has_3tap, stream);
        if (mtp.has_3tap) {
            run_eagle3_fuse_in_place(
                N, d_mtp_h, sl.mtp_tap_ring + (size_t)seg.ring_start * 3u * (size_t)D);
        }
        if (seg.first_pos > 0) {
            nc_hip_check(hipMemcpyAsync(
                d_mixer_out, sl.mtp_last_hidden,
                (size_t)D * sizeof(__hip_bfloat16),
                hipMemcpyDeviceToDevice, stream), "mtp_ring_prev0");
            if (N > 1) {
                nc_hip_check(hipMemcpyAsync(
                    d_mixer_out + (size_t)D, d_mtp_h,
                    (size_t)(N - 1) * (size_t)D * sizeof(__hip_bfloat16),
                    hipMemcpyDeviceToDevice, stream), "mtp_ring_prevN");
            }
            run_mtp_kv_commit(N, seg.first_pos - 1, d_tok_ids, d_mixer_out, slot_id);
        } else if (N > 1) {
            run_mtp_kv_commit(N - 1, 0, d_tok_ids + 1, d_mtp_h, slot_id);
        }
        nc_hip_check(hipMemcpyAsync(
            sl.mtp_last_hidden,
            d_mtp_h + (size_t)(N - 1) * (size_t)D,
            (size_t)D * sizeof(__hip_bfloat16),
            hipMemcpyDeviceToDevice, stream), "mtp_ring_last_h");
        sl.mtp_last_pos = seg.first_pos + N - 1;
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
                const int32_t pos = h_positions[b];
                bool contiguous = true;
                if (!sl.mtp_ring.empty()) {
                    const int last_idx = (sl.mtp_ring.head + sl.mtp_ring.count - 1) % kMtpTapRingCap;
                    if (pos != sl.mtp_ring.positions[last_idx] + 1) contiguous = false;
                } else if (sl.mtp_last_pos >= 0 && pos != sl.mtp_last_pos + 1) {
                    contiguous = false;
                } else if (sl.mtp_last_pos < 0 && pos > 0) {
                    contiguous = false;
                }
                if (!contiguous) {
                    sl.mtp_context_valid = false;
                    sl.mtp_ring.reset();
                    sl.mtp_last_pos = -1;
                    continue;
                }
                h_widx[(size_t)b] = sl.mtp_ring.push_slot(h_tokens[b], pos);
                if (h_widx[(size_t)b] >= 0) any_push = true;
            }
        }
    }
    if (!any_push) return;
    nc_hip_check(hipMemcpyAsync(
        d_mtp_ring_widx, h_widx.data(),
        (size_t)B * sizeof(int32_t),
        hipMemcpyHostToDevice, stream), "mtp_ring_widx");
    launch_nemochonk_mtp_tap_ring_push_batch(
        d_e3_taps, d_norm, d_mtp_tap_ring_ptrs, d_batch_slots, d_mtp_ring_widx,
        B, cfg.dim, mtp.has_3tap, stream);
}

void NemoChonkModel::run_mtp_kv_commit(
    int T,
    int mtp_pos,
    const int32_t* d_toks,
    const __hip_bfloat16* d_prev_h,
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
    const __hip_bfloat16* d_prev_h,
    __hip_bfloat16* d_out_h,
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
    launch_nemochonk_residual_add_bf16(d_mtp_res, d_mixer_out, nullptr, T * D, stream);

    launch_nemochonk_rmsnorm_bf16(d_mtp_res, ml.ffn_norm, d_norm, T, D, eps, stream);
    linear_proj(T, d_norm, ml.shared_w1, d_dense_inter);
    launch_nemochonk_clamped_relu2_bf16(d_dense_inter, T * tp_plan.shared_i_local, cfg.clamped_relu2_scale, stream);
    linear_proj(T, d_dense_inter, ml.shared_w2, d_shared_out);

    const __hip_bfloat16* moe_in = ml.sc_norm ? d_sc_norm : d_norm;
    linear_bf16_to_f32(T, moe_in, ml.gate_w, d_router_logits, mtp.num_experts, D);
    launch_nemochonk_moe_router_topk(
        d_router_logits, ml.router_biases, d_moe_ids, d_moe_wts,
        T, mtp.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
        cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
        d_moe_slot_ids, mtp.e_start, mtp.e_count);
    linear_proj(T, moe_in, ml.down_proj, d_h_lat);
    if (ml.has_exl3_experts()) {
        run_moe_routed_experts(ml, T, true, mtp.e_start, mtp.e_count);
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
        invalidate_graphs_if_scratch_changed();
        int32_t h_pos[kMaxVerifyT];
        for (int i = 0; i < total_steps; ++i) h_pos[i] = std::max(0, anchor_pos - 1 + i);
        nc_hip_check(hipMemcpyAsync(d_tok_ids, h_prefix, sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtp_g_tok");
        nc_hip_check(hipMemcpyAsync(d_mtp_pos, h_pos, (size_t)total_steps * sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtp_g_pos");
        if (has_exl3_weights && !sl.mtp_draft_graph_warmed[total_steps]) {
            for (int i = 0; i < total_steps; ++i) {
                const int32_t* in_tok = (i == 0) ? d_tok_ids : (d_mtp_tok + (i - 1));
                const __hip_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
                run_mtp_step(1, 0, in_tok, prev_h, d_mtp_h, d_mtp_tok + i, slot_id, d_mtp_pos + i);
            }
            invalidate_graphs_if_scratch_changed();
            sl.mtp_draft_graph_warmed[total_steps] = true;
        } else {
            if (!sl.mtp_draft_graph_captured[total_steps]) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp_g_begin");
                for (int i = 0; i < total_steps; ++i) {
                    const int32_t* in_tok = (i == 0) ? d_tok_ids : (d_mtp_tok + (i - 1));
                    const __hip_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
                    run_mtp_step(1, 0, in_tok, prev_h, d_mtp_h, d_mtp_tok + i, slot_id, d_mtp_pos + i);
                }
                nc_hip_check(hipStreamEndCapture(stream, &sl.mtp_draft_graphs[total_steps]), "mtp_g_end");
                nc_hip_check(hipGraphInstantiate(&sl.mtp_draft_graph_execs[total_steps], sl.mtp_draft_graphs[total_steps], nullptr, nullptr, 0), "mtp_g_inst");
                sl.mtp_draft_graph_captured[total_steps] = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(sl.mtp_draft_graph_execs[total_steps], stream), "mtp_g_launch");
        }
        if (h_out_drafts) {
            nc_hip_check(hipMemcpyAsync(h_out_drafts, d_mtp_tok, (size_t)total_steps * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "mtp_g_out");
            nc_hip_check(hipStreamSynchronize(stream), "mtp_g_sync");
        }
        return;
    }
    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_prefix, (size_t)n_prefix * sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtp_copy_prefix");
    for (int i = 0; i < n_prefix - 1; ++i) {
        const __hip_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
        int mtp_pos = std::max(0, anchor_pos - 1 + i);
        run_mtp_step(1, mtp_pos, d_tok_ids + i, prev_h, d_mtp_h, nullptr, slot_id);
    }
    int produced = 0;
    for (int i = n_prefix - 1; i < total_steps; ++i) {
        const int32_t* in_tok = (i == n_prefix - 1) ? (d_tok_ids + i) : (d_mtp_tok + (produced - 1));
        const __hip_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
        int mtp_pos = std::max(0, anchor_pos - 1 + i);
        run_mtp_step(1, mtp_pos, in_tok, prev_h, d_mtp_h, d_mtp_tok + produced, slot_id);
        ++produced;
    }
    if (h_out_drafts && produced > 0) {
        nc_hip_check(hipMemcpyAsync(h_out_drafts, d_mtp_tok, (size_t)produced * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "mtp_copy_drafts");
        nc_hip_check(hipStreamSynchronize(stream), "mtp_draft_sync");
    }
}

void NemoChonkModel::run_mtp_topk16(int M) {
    constexpr int kTopK = 16;
    const auto& dh = mtp.draft_head;
    if (dh.rows > 0) {
        dflash2_rocm::launch_topk_f32(
            d_logits_local, d_mtp_top_vals, d_mtp_top_ids, nullptr,
            M, dh.rows, kTopK, stream);
        if (!dh.is_identity && dh.d_row_to_vocab != nullptr) {
            launch_nemochonk_map_ids_i32(d_mtp_top_ids, dh.d_row_to_vocab, M * kTopK, stream);
        }
        return;
    }
    dflash2_rocm::launch_topk_f32(
        d_logits_local, d_mtp_top_vals, d_mtp_top_ids, nullptr,
        M, tp_plan.vocab_local, kTopK, stream);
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
    nc_hip_check(hipMemcpyAsync(d_tok_ids, &anchor_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtps_tok");
    nc_hip_check(hipMemcpyAsync(d_mtp_pos, h_pos, (size_t)total_steps * sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtps_pos");
    nc_hip_check(hipMemcpyAsync(d_mtp_sel_params, &sel_params, sizeof(DFlash2SelectParams), hipMemcpyHostToDevice, stream), "mtps_sel");

    auto run_body = [&](bool use_dev_pos) {
        for (int i = 0; i < total_steps; ++i) {
            const int32_t* in_tok = (i == 0) ? d_tok_ids : (d_mtp_tok + (i - 1));
            const __hip_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
            run_mtp_step(1, use_dev_pos ? 0 : h_pos[i], in_tok, prev_h, d_mtp_h, nullptr, slot_id, use_dev_pos ? (d_mtp_pos + i) : nullptr);
            mtp_draft_lm_head_proj(1, d_mtp_h, d_logits_local);
            run_mtp_topk16(1);
            launch_nemochonk_mtp_sample_step(
                d_mtp_top_vals, d_mtp_top_ids, d_mtp_tok + i, d_mtp_q_out + i,
                d_mtp_sel_params, i, 16, stream);
        }
    };

    if (use_cuda_graph && cold_plan.n_cold == 0 && total_steps >= 1 && total_steps < kMaxVerifyT) {
        invalidate_graphs_if_scratch_changed();
        if (has_exl3_weights && !sl.mtp_sampled_draft_graph_warmed[total_steps]) {
            run_body(true);
            invalidate_graphs_if_scratch_changed();
            sl.mtp_sampled_draft_graph_warmed[total_steps] = true;
        } else {
            if (!sl.mtp_sampled_draft_graph_captured[total_steps]) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtps_g_begin");
                run_body(true);
                nc_hip_check(hipStreamEndCapture(stream, &sl.mtp_sampled_draft_graphs[total_steps]), "mtps_g_end");
                nc_hip_check(hipGraphInstantiate(&sl.mtp_sampled_draft_graph_execs[total_steps], sl.mtp_sampled_draft_graphs[total_steps], nullptr, nullptr, 0), "mtps_g_inst");
                sl.mtp_sampled_draft_graph_captured[total_steps] = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(sl.mtp_sampled_draft_graph_execs[total_steps], stream), "mtps_g_launch");
        }
    } else {
        run_body(false);
    }
    if (h_out_drafts) {
        nc_hip_check(hipMemcpyAsync(h_out_drafts, d_mtp_tok, (size_t)total_steps * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "mtps_out_d");
        if (h_out_q) {
            nc_hip_check(hipMemcpyAsync(h_out_q, d_mtp_q_out, (size_t)total_steps * sizeof(DraftTokenDist), hipMemcpyDeviceToHost, stream), "mtps_out_q");
        }
        nc_hip_check(hipStreamSynchronize(stream), "mtps_sync");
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
    nc_hip_check(hipMemcpyAsync(d_tok_ids, &anchor_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtpt_tok");
    nc_hip_check(hipMemcpyAsync(d_mtp_pos, h_pos, sizeof(h_pos), hipMemcpyHostToDevice, stream), "mtpt_pos");
    nc_hip_check(hipMemcpyAsync(d_mtp_sel_params, &sp, sizeof(DFlash2SelectParams), hipMemcpyHostToDevice, stream), "mtpt_sel");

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
        invalidate_graphs_if_scratch_changed();
        if (has_exl3_weights && !sl.mtp_tree_draft_graph_warmed[sz]) {
            run_body(true);
            invalidate_graphs_if_scratch_changed();
            sl.mtp_tree_draft_graph_warmed[sz] = true;
        } else {
            if (!sl.mtp_tree_draft_graph_captured[sz]) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtpt_g_begin");
                run_body(true);
                nc_hip_check(hipStreamEndCapture(stream, &sl.mtp_tree_draft_graphs[sz]), "mtpt_g_end");
                nc_hip_check(hipGraphInstantiate(&sl.mtp_tree_draft_graph_execs[sz], sl.mtp_tree_draft_graphs[sz], nullptr, nullptr, 0), "mtpt_g_inst");
                sl.mtp_tree_draft_graph_captured[sz] = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(sl.mtp_tree_draft_graph_execs[sz], stream), "mtpt_g_launch");
        }
    } else {
        run_body(false);
    }

    if (h_out_tree) {
        nc_hip_check(hipMemcpyAsync(h_out_tree, d_mtp_tree_out, sizeof(DFlash2TreeResult), hipMemcpyDeviceToHost, stream), "mtpt_out");
        nc_hip_check(hipStreamSynchronize(stream), "mtpt_sync");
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
    const int max_k = kMaxVerifyT - 1;
    if (!mtp.loaded || df2.loaded || num_draft <= 0 || max_k <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    auto& sl = slots[(size_t)slot_id];
    if (!sl.mtp_context_valid) return 0;
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
        if (!sl.mtp_context_valid) return 0;
    }
    const int k = std::min(num_draft, max_k);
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
        if (!sl.mtp_context_valid) return 0;
    }
    const int sz = std::clamp(tree_size, 2, kMaxMtpTreeNodes);
    if (!nemochonk_mtp_tree_can_draft(anchor_pos, sz, max_seq_len)) return 0;
    execute_draft_mtp_tree_local(anchor_tok, anchor_pos, sz, sel_params, h_out_tree, slot_id);
    return sz;
}

void NemoChonkModel::execute_verify_local(
    const int32_t* h_tokens,
    int T,
    int start_pos,
    int32_t* h_out_tokens,
    int slot_id) {
    int Tv = std::min(T, kMaxVerifyT);
    auto& sl = slots[(size_t)slot_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    sl.verify_pending = true;
    sl.chain_draft_valid = false;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, Tv);
    }
    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens, (size_t)Tv * sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtp_verify_toks");
    if (nemochonk_rocm_mtp_chain_graph_eligible(use_cuda_graph, cold_plan.n_cold, has_exl3_weights, Tv) && Tv <= kMaxVerifyT) {
        invalidate_graphs_if_scratch_changed();
        int32_t pos_val = start_pos;
        nc_hip_check(hipMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), hipMemcpyHostToDevice, stream), "ver_g_pos");
        if (has_exl3_weights && !sl.verify_graph_warmed[Tv]) {
            run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, false, true, true);
            invalidate_graphs_if_scratch_changed();
            sl.verify_graph_warmed[Tv] = true;
        } else {
            if (!sl.verify_graph_captured[Tv]) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "ver_g_begin");
                run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, false, true, true);
                nc_hip_check(hipStreamEndCapture(stream, &sl.verify_graphs[Tv]), "ver_g_end");
                nc_hip_check(hipGraphInstantiate(&sl.verify_graph_execs[Tv], sl.verify_graphs[Tv], nullptr, nullptr, 0), "ver_g_inst");
                sl.verify_graph_captured[Tv] = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(sl.verify_graph_execs[Tv], stream), "ver_g_launch");
        }
    } else {
        run_forward_chunk(Tv, start_pos, nullptr, slot_id, true, false, true, true);
    }
    if (h_out_tokens) {
        nc_hip_check(hipMemcpyAsync(h_out_tokens, d_verify_argmax, (size_t)Tv * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "mtp_verify_out");
        nc_hip_check(hipStreamSynchronize(stream), "mtp_verify_sync");
    }
}

void NemoChonkModel::execute_verify_logits_local(
    const int32_t* h_tokens,
    int T,
    int start_pos,
    float* h_logits_out,
    int slot_id) {
    int Tv = std::min(T, kMaxVerifyT);
    auto& sl = slots[(size_t)slot_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    sl.verify_pending = true;
    sl.chain_draft_valid = false;
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, Tv);
    }
    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens, (size_t)Tv * sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtp_vlogits_toks");
    if (nemochonk_rocm_mtp_chain_graph_eligible(use_cuda_graph, cold_plan.n_cold, has_exl3_weights, Tv) && Tv <= kMaxVerifyT) {
        invalidate_graphs_if_scratch_changed();
        int32_t pos_val = start_pos;
        nc_hip_check(hipMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), hipMemcpyHostToDevice, stream), "vlg_g_pos");
        if (has_exl3_weights && !sl.verify_logits_graph_warmed[Tv]) {
            run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, true, true, true);
            invalidate_graphs_if_scratch_changed();
            sl.verify_logits_graph_warmed[Tv] = true;
        } else {
            if (!sl.verify_logits_graph_captured[Tv]) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "vlg_g_begin");
                run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, true, true, true);
                nc_hip_check(hipStreamEndCapture(stream, &sl.verify_logits_graphs[Tv]), "vlg_g_end");
                nc_hip_check(hipGraphInstantiate(&sl.verify_logits_graph_execs[Tv], sl.verify_logits_graphs[Tv], nullptr, nullptr, 0), "vlg_g_inst");
                sl.verify_logits_graph_captured[Tv] = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(sl.verify_logits_graph_execs[Tv], stream), "vlg_g_launch");
        }
    } else {
        run_forward_chunk(Tv, start_pos, nullptr, slot_id, true, true, true, true);
    }
    if (h_logits_out) {
        nc_hip_check(hipMemcpyAsync(
            h_logits_out,
            d_logits_local,
            (size_t)Tv * (size_t)cfg.vocab_size * sizeof(float),
            hipMemcpyDeviceToHost, stream), "mtp_vlogits_copy");
    }
    nc_hip_check(hipStreamSynchronize(stream), "mtp_vlogits_sync");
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

void NemoChonkModel::execute_verify_tree_local(
    const int32_t* h_tokens,
    const int32_t* h_parent,
    const uint32_t* h_amask,
    int T,
    int start_pos,
    int32_t* h_out_argmax,
    int slot_id) {
    int Tv = std::min(T, kMaxVerifyT);
    auto& sl = slots[(size_t)slot_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    sl.verify_pending = true;
    sl.chain_draft_valid = false;
    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens, (size_t)Tv * sizeof(int32_t), hipMemcpyHostToDevice, stream), "tree_ver_toks");
    nc_hip_check(hipMemcpyAsync(d_tree_parent, h_parent, (size_t)Tv * sizeof(int32_t), hipMemcpyHostToDevice, stream), "tree_ver_par");
    nc_hip_check(hipMemcpyAsync(d_tree_ancestor_mask, h_amask, (size_t)Tv * sizeof(uint32_t), hipMemcpyHostToDevice, stream), "tree_ver_amask");
    if (nemochonk_rocm_mtp_chain_graph_eligible(use_cuda_graph, cold_plan.n_cold, has_exl3_weights, Tv) && Tv <= kMaxVerifyT) {
        invalidate_graphs_if_scratch_changed();
        int32_t pos_val = start_pos;
        nc_hip_check(hipMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), hipMemcpyHostToDevice, stream), "tree_ver_g_pos");
        if (has_exl3_weights && !sl.tree_verify_graph_warmed[Tv]) {
            run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, false, true, true, d_tree_parent, d_tree_ancestor_mask);
            invalidate_graphs_if_scratch_changed();
            sl.tree_verify_graph_warmed[Tv] = true;
        } else {
            if (!sl.tree_verify_graph_captured[Tv]) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "tree_ver_g_begin");
                run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, false, true, true, d_tree_parent, d_tree_ancestor_mask);
                nc_hip_check(hipStreamEndCapture(stream, &sl.tree_verify_graphs[Tv]), "tree_ver_g_end");
                nc_hip_check(hipGraphInstantiate(&sl.tree_verify_graph_execs[Tv], sl.tree_verify_graphs[Tv], nullptr, nullptr, 0), "tree_ver_g_inst");
                sl.tree_verify_graph_captured[Tv] = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(sl.tree_verify_graph_execs[Tv], stream), "tree_ver_g_launch");
        }
    } else {
        run_forward_chunk(Tv, start_pos, nullptr, slot_id, true, false, true, true, d_tree_parent, d_tree_ancestor_mask);
    }
    if (h_out_argmax) {
        nc_hip_check(hipMemcpyAsync(h_out_argmax, d_verify_argmax, (size_t)Tv * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "tree_ver_out");
        nc_hip_check(hipStreamSynchronize(stream), "tree_ver_sync");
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
    int Tv = std::min(T, kMaxVerifyT);
    auto& sl = slots[(size_t)slot_id];
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    sl.verify_pending = true;
    sl.chain_draft_valid = false;
    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens, (size_t)Tv * sizeof(int32_t), hipMemcpyHostToDevice, stream), "tree_vlg_toks");
    nc_hip_check(hipMemcpyAsync(d_tree_parent, h_parent, (size_t)Tv * sizeof(int32_t), hipMemcpyHostToDevice, stream), "tree_vlg_par");
    nc_hip_check(hipMemcpyAsync(d_tree_ancestor_mask, h_amask, (size_t)Tv * sizeof(uint32_t), hipMemcpyHostToDevice, stream), "tree_vlg_amask");
    if (nemochonk_rocm_mtp_chain_graph_eligible(use_cuda_graph, cold_plan.n_cold, has_exl3_weights, Tv) && Tv <= kMaxVerifyT) {
        invalidate_graphs_if_scratch_changed();
        int32_t pos_val = start_pos;
        nc_hip_check(hipMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), hipMemcpyHostToDevice, stream), "tree_vlg_g_pos");
        if (has_exl3_weights && !sl.tree_verify_logits_graph_warmed[Tv]) {
            run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, true, true, true, d_tree_parent, d_tree_ancestor_mask);
            invalidate_graphs_if_scratch_changed();
            sl.tree_verify_logits_graph_warmed[Tv] = true;
        } else {
            if (!sl.tree_verify_logits_graph_captured[Tv]) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "tree_vlg_g_begin");
                run_forward_chunk(Tv, 0, d_verify_pos, slot_id, true, true, true, true, d_tree_parent, d_tree_ancestor_mask);
                nc_hip_check(hipStreamEndCapture(stream, &sl.tree_verify_logits_graphs[Tv]), "tree_vlg_g_end");
                nc_hip_check(hipGraphInstantiate(&sl.tree_verify_logits_graph_execs[Tv], sl.tree_verify_logits_graphs[Tv], nullptr, nullptr, 0), "tree_vlg_g_inst");
                sl.tree_verify_logits_graph_captured[Tv] = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(sl.tree_verify_logits_graph_execs[Tv], stream), "tree_vlg_g_launch");
        }
    } else {
        run_forward_chunk(Tv, start_pos, nullptr, slot_id, true, true, true, true, d_tree_parent, d_tree_ancestor_mask);
    }
    if (h_logits_out) {
        nc_hip_check(hipMemcpyAsync(
            h_logits_out,
            d_logits_local,
            (size_t)Tv * (size_t)cfg.vocab_size * sizeof(float),
            hipMemcpyDeviceToHost, stream), "tree_vlg_copy");
    }
    nc_hip_check(hipStreamSynchronize(stream), "tree_vlg_sync");
}

void NemoChonkModel::execute_tree_commit_local(const int32_t* path_nodes, int emitted, int anchor_pos, int slot_id) {
    if (!path_nodes || emitted <= 0 || emitted > kMaxVerifyT || slot_id < 0 || slot_id >= max_slots) return;
    auto& sl = slots[(size_t)slot_id];
    const int last_node = path_nodes[emitted - 1];
    if (last_node < 0 || last_node >= kMaxVerifyT) return;
    execute_rollback_local(last_node + 1, slot_id);

    for (int k = 1; k < emitted; ++k) {
        const int src_node = path_nodes[k];
        if (src_node == k) continue;
        const size_t dst_pos = (size_t)(anchor_pos + k);
        const size_t src_pos = (size_t)(anchor_pos + src_node);
        for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
            nc_hip_check(hipMemcpyAsync(
                sl.dsa_idx_k_cache[(size_t)ix] + dst_pos * kNemoChonkIndexerRowBytes,
                sl.dsa_idx_k_cache[(size_t)ix] + src_pos * kNemoChonkIndexerRowBytes,
                kNemoChonkIndexerRowBytes, hipMemcpyDeviceToDevice, stream), "tree_compact_idx_k");
        }
        for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
            nc_hip_check(hipMemcpyAsync(
                sl.dsa_kv_cache[(size_t)d] + dst_pos * kNemoChonkKvRowBytes,
                sl.dsa_kv_cache[(size_t)d] + src_pos * kNemoChonkKvRowBytes,
                kNemoChonkKvRowBytes, hipMemcpyDeviceToDevice, stream), "tree_compact_kv");
        }
    }

    if (mtp.loaded && sl.verify_pending) {
        sl.verify_pending = false;
        sl.last_draft_skipped_mtp = false;
        const int D = cfg.dim;
        int32_t tok_src[kMaxDf2TreeNodes] = {};
        int32_t h_src[kMaxDf2TreeNodes] = {};
        int32_t last_h_node = 0;
        const int acc = nemochonk_mtp_tree_commit_plan(
            path_nodes, emitted, anchor_pos, nullptr, tok_src, h_src, last_h_node);
        nc_hip_check(hipMemcpyAsync(
            sl.mtp_last_hidden,
            d_verify_h + (size_t)last_h_node * (size_t)D,
            (size_t)D * sizeof(__hip_bfloat16),
            hipMemcpyDeviceToDevice, stream), "mtp_tree_commit_last_h");
        if (acc > 0) {
            for (int j = 0; j < acc; ++j) {
                if (tok_src[j] != j + 1) {
                    nc_hip_check(hipMemcpyAsync(
                        d_tok_ids + (j + 1),
                        d_tok_ids + tok_src[j],
                        sizeof(int32_t),
                        hipMemcpyDeviceToDevice, stream), "mtp_tree_compact_tok");
                }
                if (j > 0 && h_src[j] != j) {
                    nc_hip_check(hipMemcpyAsync(
                        d_verify_h + (size_t)j * (size_t)D,
                        d_verify_h + (size_t)h_src[j] * (size_t)D,
                        (size_t)D * sizeof(__hip_bfloat16),
                        hipMemcpyDeviceToDevice, stream), "mtp_tree_compact_h");
                }
            }
            run_mtp_kv_commit(acc, anchor_pos, d_tok_ids + 1, d_verify_h, slot_id);
        }
        sl.mtp_last_pos = anchor_pos + emitted - 1;
    }
}

void NemoChonkModel::forward_verify_tree_greedy(
    const DFlash2TreeResult& tree, int start_pos, int32_t* h_out_argmax, int slot_id) {
    const int Tv = std::min(tree.num_nodes, kMaxVerifyT);
    if (Tv <= 0) return;
    execute_verify_tree_local(tree.token_id, tree.parent, tree.ancestor_mask, Tv, start_pos, h_out_argmax, slot_id);
}

SpecTreeVerifyResult NemoChonkModel::forward_verify_tree_sampled(
    const DFlash2TreeResult& tree, int start_pos, float temperature, float top_p,
    std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
    int top_k, float min_p, const DryRepetitionTracker* dry_tracker, int slot_id) {
    const int Tv = std::min(tree.num_nodes, kMaxVerifyT);
    if (Tv <= 0) return {};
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
    execute_tree_commit_local(path_nodes, emitted, anchor_pos, slot_id);
}

void NemoChonkModel::run_mtp_chain_body(int T, int next_B, int slot_id) {
    auto& sl = slots[(size_t)slot_id];
    const int D = cfg.dim;
    const int k = T - 1;
    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const int q_elems = tp_plan.gdp_h_local * cfg.gdp.qk_head_dim * conv_state_len;
    const int k_elems = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim * conv_state_len;
    const int v_elems = tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim * conv_state_len;
    const int ssm_elems = tp_plan.gdp_h_local * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;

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
        const __hip_bfloat16* prev_h = (i == 0) ? sl.mtp_last_hidden : d_mtp_h;
        run_mtp_step(1, 0, in_tok, prev_h, d_mtp_h, d_mtp_tok + i, slot_id, d_chain_mtp_pos + i);
    }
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

    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_verify_in, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtpc_toks");
    int32_t pos_val = start_pos;
    nc_hip_check(hipMemcpyAsync(d_verify_pos, &pos_val, sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtpc_pos");

    if (nemochonk_rocm_mtp_chain_graph_eligible(use_cuda_graph, cold_plan.n_cold, has_exl3_weights, T)) {
        invalidate_graphs_if_scratch_changed();
        if (has_exl3_weights && !sl.mtp_chain_graph_warmed[T][next_B]) {
            run_mtp_chain_body(T, next_B, slot_id);
            invalidate_graphs_if_scratch_changed();
            sl.mtp_chain_graph_warmed[T][next_B] = true;
        } else {
            if (!sl.mtp_chain_graph_captured[T][next_B]) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtpc_g_begin");
                run_mtp_chain_body(T, next_B, slot_id);
                nc_hip_check(hipStreamEndCapture(stream, &sl.mtp_chain_graphs[T][next_B]), "mtpc_g_end");
                nc_hip_check(hipGraphInstantiate(&sl.mtp_chain_graph_execs[T][next_B], sl.mtp_chain_graphs[T][next_B], nullptr, nullptr, 0), "mtpc_g_inst");
                sl.mtp_chain_graph_captured[T][next_B] = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(sl.mtp_chain_graph_execs[T][next_B], stream), "mtpc_g_launch");
        }
    } else {
        run_mtp_chain_body(T, next_B, slot_id);
    }

    if (h_verify_out) {
        nc_hip_check(hipMemcpyAsync(h_verify_out, d_verify_argmax, (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "mtpc_out_v");
        if (next_B > 0 && h_next_drafts) {
            nc_hip_check(hipMemcpyAsync(h_next_drafts, d_mtp_tok, (size_t)next_B * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "mtpc_out_d");
        }
        nc_hip_check(hipStreamSynchronize(stream), "mtpc_sync");
        int acc = 0;
        while (acc + 1 < T && h_verify_out[acc] == h_verify_in[acc + 1]) ++acc;
        sl.mtp_last_pos = start_pos + acc;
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
    if (!mtp.loaded || df2.loaded || spec_ngram || cold_plan.n_cold > 0) return false;
    if (!h_verify_in || !h_verify_out || slot_id < 0 || slot_id >= max_slots) return false;
    if (T < 2 || T > kMaxVerifyT) return false;
    auto& sl = slots[(size_t)slot_id];
    if (!sl.mtp_context_valid || sl.last_draft_skipped_mtp) return false;
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
        if (!sl.mtp_context_valid) return false;
    }
    if (start_pos < 0 || start_pos + T > max_seq_len) return false;
    const int safe_next_b = nemochonk_mtp_chain_next_b(start_pos, T, std::min(next_B, kMaxVerifyT - 1), max_seq_len);
    if (next_B > 0 && safe_next_b < next_B) return false;
    if (safe_next_b > 0 && !h_next_drafts) return false;
    execute_verify_commit_draft_local(h_verify_in, T, start_pos, safe_next_b, h_verify_out, h_next_drafts, slot_id);
    return true;
}

void NemoChonkModel::execute_rollback_local(int accepted_len, int slot_id) {
    if ((!df2.loaded && !mtp.loaded && !spec_ngram) || accepted_len <= 0 || accepted_len > kMaxVerifyT) return;
    auto& sl = slots[(size_t)slot_id];
    const int ckpt_idx = accepted_len - 1;
    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const size_t q_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.qk_head_dim) * conv_state_len * sizeof(__hip_bfloat16);
    const size_t k_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.qk_head_dim) * conv_state_len * sizeof(__hip_bfloat16);
    const size_t v_bytes = (size_t)(tp_plan.gdp_h_local * cfg.gdp.num_householder * cfg.gdp.v_head_dim) * conv_state_len * sizeof(__hip_bfloat16);
    const size_t ssm_bytes = (size_t)tp_plan.gdp_h_local * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        nc_hip_check(hipMemcpyAsync(
            sl.gdp_q_conv[(size_t)g],
            reinterpret_cast<const uint8_t*>(sl.ckpt_q_conv[(size_t)g]) + (size_t)ckpt_idx * q_bytes,
            q_bytes, hipMemcpyDeviceToDevice, stream), "rb_q_conv");
        nc_hip_check(hipMemcpyAsync(
            sl.gdp_k_conv[(size_t)g],
            reinterpret_cast<const uint8_t*>(sl.ckpt_k_conv[(size_t)g]) + (size_t)ckpt_idx * k_bytes,
            k_bytes, hipMemcpyDeviceToDevice, stream), "rb_k_conv");
        nc_hip_check(hipMemcpyAsync(
            sl.gdp_v_conv[(size_t)g],
            reinterpret_cast<const uint8_t*>(sl.ckpt_v_conv[(size_t)g]) + (size_t)ckpt_idx * v_bytes,
            v_bytes, hipMemcpyDeviceToDevice, stream), "rb_v_conv");
        nc_hip_check(hipMemcpyAsync(
            sl.gdp_ssm[(size_t)g],
            reinterpret_cast<const uint8_t*>(sl.ckpt_ssm[(size_t)g]) + (size_t)ckpt_idx * ssm_bytes,
            ssm_bytes, hipMemcpyDeviceToDevice, stream), "rb_ssm");
    }
}

int NemoChonkModel::try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    if (df2.loaded) {
        if (!h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
        invalidate_graphs_if_scratch_changed();
        int nd = std::min(num_draft, std::min(df2.cfg.block_size - 1, kMaxVerifyT - 1));
        int got = df2.draft_tokens(anchor_tok, anchor_pos, nd, h_out_drafts, slot_id, nullptr, nullptr);
        if (has_exl3_weights) hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
        return got;
    }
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
    if (supports_mtp_tap_ring() && !sl.mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
        if (!sl.mtp_context_valid) return plan.use_ngram;
    }
    int32_t prefix[kMaxVerifyT];
    prefix[0] = anchor_tok;
    for (int i = 0; i < plan.use_ngram; ++i) prefix[i + 1] = h_out_drafts[i];
    int n_prefix = 1 + plan.use_ngram;
    execute_draft_local(prefix, n_prefix, anchor_pos, plan.run_mtp, h_out_drafts + plan.use_ngram, slot_id);
    return plan.total_drafts;
}

void NemoChonkModel::draft_tokens(int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id,
                                  const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (df2.loaded) {
        invalidate_graphs_if_scratch_changed();
        int nd = std::min(k, std::min(df2.cfg.block_size - 1, kMaxVerifyT - 1));
        int got = df2.draft_tokens(anchor_tok, anchor_pos, nd, h_out_drafts, slot_id, sel_params, h_out_q);
        if (has_exl3_weights) hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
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
    execute_verify_local(h_tokens, std::min(T, kMaxVerifyT), start_pos, h_out_tokens, slot_id);
}

void NemoChonkModel::rollback_conv_states(int accepted_len, int slot_id) {
    if (!df2.loaded && !mtp.loaded && !spec_ngram) return;
    execute_rollback_local(accepted_len, slot_id);
}

void NemoChonkModel::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (df2.loaded) {
        if (slot_id < 0 || slot_id >= max_slots || count <= 0 || !d_aux_taps) return;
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
    sl.verify_pending = false;
    sl.last_draft_skipped_mtp = false;
    const int D = cfg.dim;
    const int row_off = (aux_tok_offset >= 0 && aux_tok_offset + count <= max_packed_verify_rows) ? aux_tok_offset : 0;
    const int32_t* slot_toks = d_tok_ids + row_off;
    const __hip_bfloat16* slot_vh = d_verify_h + (size_t)row_off * (size_t)D;
    int acc = count - 1;
    if (skip_flag && start_pos > 0) {
        run_mtp_kv_commit(1, start_pos - 1, slot_toks, sl.mtp_last_hidden, slot_id);
    }
    if (acc > 0) {
        run_mtp_kv_commit(acc, start_pos, slot_toks + 1, slot_vh, slot_id);
    }
    nc_hip_check(hipMemcpyAsync(
        sl.mtp_last_hidden,
        slot_vh + (size_t)acc * (size_t)D,
        (size_t)D * sizeof(__hip_bfloat16),
        hipMemcpyDeviceToDevice, stream), "mtp_commit_h");
    sl.mtp_last_pos = start_pos + acc;
}

void NemoChonkModel::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    for (int b = 0; b < B; ++b) {
        commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets ? aux_tok_offsets[b] : 0);
    }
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
    if ((!df2.loaded && !mtp.loaded && !spec_ngram) || k_draft <= 0) {
        h_out_tokens[0] = forward_and_greedy(&anchor_tok, 1, anchor_pos, slot_id);
        return 1;
    }
    int k = std::min(k_draft, kMaxVerifyT - 1);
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

    if (T == 1 && use_cuda_graph && cold_plan.n_cold == 0 && (!mtp.loaded || supports_mtp_tap_ring())) {
        if (supports_mtp_tap_ring() && sl.mtp_context_valid && sl.mtp_ring.needs_flush_before_push()) {
            flush_mtp_tap_ring(slot_id);
        }
        invalidate_graphs_if_scratch_changed();
        nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens, sizeof(int32_t), hipMemcpyHostToDevice, stream), "copy_tok_1");
        int32_t pos_val = start_pos;
        nc_hip_check(hipMemcpyAsync(d_decode_pos, &pos_val, sizeof(int32_t), hipMemcpyHostToDevice, stream), "copy_pos_1");
        if (has_exl3_weights && !sl.decode_graph_warmed) {
            run_forward_chunk(1, 0, d_decode_pos, slot_id, true, false);
            invalidate_graphs_if_scratch_changed();
            sl.decode_graph_warmed = true;
        } else {
            if (!sl.decode_graph_captured) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin_capture");
                run_forward_chunk(1, 0, d_decode_pos, slot_id, true, false);
                nc_hip_check(hipStreamEndCapture(stream, &sl.decode_graph), "end_capture");
                nc_hip_check(hipGraphInstantiate(&sl.decode_graph_exec, sl.decode_graph, nullptr, nullptr, 0), "graph_inst");
                sl.decode_graph_captured = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(sl.decode_graph_exec, stream), "graph_launch");
        }
        if (supports_mtp_tap_ring() && sl.mtp_context_valid) {
            int32_t sid_val = slot_id;
            nc_hip_check(hipMemcpyAsync(d_batch_slots, &sid_val, sizeof(int32_t), hipMemcpyHostToDevice, stream), "ring_sid_1");
            record_mtp_tap_ring_batch(h_tokens, &sid_val, &pos_val, 1);
        }
        int32_t out_tok = 0;
        nc_hip_check(hipMemcpyAsync(&out_tok, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, stream), "copy_argmax");
        nc_hip_check(hipStreamSynchronize(stream), "decode_sync");
        if (slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
            slot_prefilled_pos[(size_t)slot_id] = start_pos + 1;
            if (start_pos < slot_saved_blocks[(size_t)slot_id] * kKvBlockSize) {
                slot_saved_blocks[(size_t)slot_id] = start_pos / kKvBlockSize;
            }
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
        nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens + offset, (size_t)chunk * sizeof(int32_t), hipMemcpyHostToDevice, stream), "copy_toks");
        run_forward_chunk(chunk, start_pos + offset, nullptr, slot_id, is_last, false);
        if (df2.loaded && !is_last) {
            commit_dspark_context(chunk, start_pos + offset, slot_id, 0);
            df2_precommitted_len[(size_t)slot_id] += chunk;
        }
        offset += chunk;
    }
    int32_t out_tok = 0;
    nc_hip_check(hipMemcpyAsync(&out_tok, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, stream), "copy_argmax");
    nc_hip_check(hipStreamSynchronize(stream), "prefill_sync");
    if (slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
        slot_prefilled_pos[(size_t)slot_id] = start_pos + T;
        if (start_pos < slot_saved_blocks[(size_t)slot_id] * kKvBlockSize) {
            slot_saved_blocks[(size_t)slot_id] = start_pos / kKvBlockSize;
        }
    }
    return out_tok;
}

int32_t NemoChonkModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    return execute_forward_greedy_local(h_tokens, T, start_pos, slot_id);
}

void NemoChonkModel::execute_forward_logits_local(const int32_t* h_tokens, int T, int start_pos, std::vector<float>* h_logits, int slot_id) {
    if (T <= 0) return;
    if (slot_id >= 0 && slot_id < (int)slots.size()) {
        slots[(size_t)slot_id].chain_draft_valid = false;
    }
    if (spec_ngram && slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[(size_t)slot_id].observe(start_pos, h_tokens, T);
    }
    if (df2.loaded && slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
        df2_precommitted_len[(size_t)slot_id] = 0;
    }
    if (slot_id >= 0 && slot_id < (int)slots.size() && supports_mtp_tap_ring() && !slots[(size_t)slot_id].mtp_ring.empty()) {
        flush_mtp_tap_ring(slot_id);
    }
    int offset = 0;
    while (offset < T) {
        int chunk = std::min(max_chunk, T - offset);
        bool is_last = (offset + chunk == T);
        nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens + offset, (size_t)chunk * sizeof(int32_t), hipMemcpyHostToDevice, stream), "copy_toks");
        run_forward_chunk(chunk, start_pos + offset, nullptr, slot_id, is_last, true);
        if (df2.loaded && !is_last) {
            commit_dspark_context(chunk, start_pos + offset, slot_id, 0);
            df2_precommitted_len[(size_t)slot_id] += chunk;
        }
        offset += chunk;
    }
    if (h_logits) {
        h_logits->resize((size_t)cfg.vocab_size);
        nc_hip_check(hipMemcpyAsync(h_logits->data(), d_logits, (size_t)cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream), "copy_logits");
    }
    nc_hip_check(hipStreamSynchronize(stream), "logits_sync");
    if (slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
        slot_prefilled_pos[(size_t)slot_id] = start_pos + T;
        if (start_pos < slot_saved_blocks[(size_t)slot_id] * kKvBlockSize) {
            slot_saved_blocks[(size_t)slot_id] = start_pos / kKvBlockSize;
        }
    }
}

void NemoChonkModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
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
        bool early_routed = false;
        uint64_t pool_seq = 0u;
        bool pool_early_routed = false;
        if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm_dual(
                d_streams, bw.attn_read_logit, bw.attn_norm, d_norm,
                bw.sc_read_logit, bw.sc_norm, d_sc_norm, B, D, R, eps, stream);
            if (expert_pool_ != nullptr && expert_pool_->has_peer_for_layer((int)b, B)) {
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
                nc_hip_check(hipMemcpyAsync(h_pool_lat_in_.data(), d_h_lat, h_pool_lat_in_.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, stream), "pool_b_lat_d2h");
                nc_hip_check(hipMemcpyAsync(h_pool_ids_.data(), d_moe_ids, h_pool_ids_.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "pool_b_ids_d2h");
                nc_hip_check(hipMemcpyAsync(h_pool_wts_.data(), d_moe_wts, h_pool_wts_.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "pool_b_wts_d2h");
                nc_hip_check(hipStreamSynchronize(stream), "pool_b_sync_d2h");
                pool_seq = expert_pool_->submit_async((int)b, B, K_exp, h_pool_lat_in_.data(), h_pool_ids_.data(), h_pool_wts_.data());
                pool_early_routed = true;
            } else if (cold_plan.n_cold > 0 && B <= 4 && B * cfg.moe.num_experts_per_tok <= cold_plan.n_dyn_slots) {
                linear_bf16_to_f32(B, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
                launch_nemochonk_moe_router_topk(
                    d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                    B, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                    cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                    d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
                nc_hip_check(hipMemcpyAsync(
                    h_cold_ids_pinned, d_moe_ids,
                    (size_t)B * (size_t)cfg.moe.num_experts_per_tok * sizeof(int32_t),
                    hipMemcpyDeviceToHost, stream), "cold_early_ids_b");
                nc_hip_check(hipEventRecord(cold_router_event, stream), "cold_early_ev_b");
                early_routed = true;
            }
        } else {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, B, D, R, eps, stream);
        }
        if (mtp.has_3tap && d_e3_taps != nullptr) {
            if ((int)b == kNemoChonkEagle3TapBlock0) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, B, D, 0, eps, stream);
            } else if ((int)b == kNemoChonkEagle3TapBlock1) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, B, D, 1, eps, stream);
            }
        }

        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            int g = bw.spec.gdp_idx;
            const int out_dim_loc = tp_plan.gdp_h_local * cfg.gdp.v_head_dim;
            if (bw.w_qkvg.rows > 0) {
                linear_proj(B, d_norm, bw.w_qkvg, d_qkvg);
                launch_nemochonk_split_4_bf16(d_qkvg, d_q, d_k, d_v, d_gate, B, q_dim_loc, k_dim_loc, v_dim_loc, out_dim_loc, stream);
            } else {
                linear_proj(B, d_norm, bw.wq, d_q);
                linear_proj(B, d_norm, bw.wk, d_k);
                linear_proj(B, d_norm, bw.wv, d_v);
                linear_proj(B, d_norm, bw.wo_gate, d_gate);
            }
            if (bw.w_db.rows > 0) {
                linear_proj(B, d_norm, bw.w_db, d_db);
                launch_nemochonk_split_2_bf16(d_db, d_decay, d_beta, B, tp_plan.gdp_h_local, tp_plan.gdp_h_local * cfg.gdp.num_householder, stream);
            } else {
                linear_proj(B, d_norm, bw.w_decay, d_decay);
                linear_proj(B, d_norm, bw.w_beta, d_beta);
            }

            launch_nemochonk_gdp_conv1d_silu_qkv_batch(
                d_q, d_k, d_v, bw.q_conv1d, bw.k_conv1d, bw.v_conv1d,
                d_gdp_q_conv_ptrs[(size_t)g], d_gdp_k_conv_ptrs[(size_t)g], d_gdp_v_conv_ptrs[(size_t)g],
                d_batch_slots, d_q_conv, d_k_conv, d_v_conv, B, q_dim_loc, k_dim_loc, v_dim_loc,
                cfg.gdp.conv_kernel_size, stream);

            launch_nemochonk_gdp_recurrence_batch(
                d_q_conv, d_k_conv, d_v_conv, d_decay, d_beta,
                bw.A_log, bw.dt_bias, d_gdp_ssm_ptrs[(size_t)g], d_batch_slots, d_attn_out,
                B, tp_plan.gdp_h_local, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                cfg.gdp.num_householder, cfg.gdp.has_decay_lower_bound, cfg.gdp.decay_lower_bound, stream);

            launch_nemochonk_gdp_gated_rmsnorm(
                d_attn_out, d_gate, bw.o_norm, d_attn_normed,
                B, tp_plan.gdp_h_local, cfg.gdp.v_head_dim, eps, stream);

            linear_proj(B, d_attn_normed, bw.wo, d_mixer_out);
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

            const int dsa_q_dim_loc = tp_plan.dsa_h_local * cfg.head_dim;
            const int dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;
            if (bw.w_qkv.rows > 0) {
                linear_proj(B, d_norm, bw.w_qkv, d_qkvg);
                launch_nemochonk_split_4_bf16(d_qkvg, d_q, d_k, d_v, nullptr, B, dsa_q_dim_loc, dsa_kv_dim, dsa_kv_dim, 0, stream);
            } else {
                linear_proj(B, d_norm, bw.wq, d_q);
                linear_proj(B, d_norm, bw.wk, d_k);
                linear_proj(B, d_norm, bw.wv, d_v);
            }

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
        }

        launch_nemochonk_wide_residual_write(
            d_streams, d_mixer_out, nullptr, bw.attn_write_logit, bw.attn_ret_logit,
            B, D, R, cfg.max_forget, stream);

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, B, D, R, eps, stream);
            linear_proj(B, d_norm, bw.dense_w1, d_dense_inter, true);
            linear_proj(B, d_dense_inter, bw.dense_w2, d_ffn_out);
            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, nullptr, bw.ffn_write_logit, bw.ffn_ret_logit,
                B, D, R, cfg.max_forget, stream);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, B, D, R, eps, stream);

            linear_proj(B, d_norm, bw.shared_w1, d_dense_inter, true);
            linear_proj(B, d_dense_inter, bw.shared_w2, d_shared_out);

            bool used_remote_pool = false;
            if (pool_seq != 0u) {
                h_pool_lat_out_.resize((size_t)B * (size_t)cfg.moe.expert_latent_dim);
                if (expert_pool_->await_or_fallback(pool_seq, h_pool_lat_out_.data(), expert_pool_deadline_ms_)) {
                    nc_hip_check(hipMemcpyAsync(
                        d_y_lat, h_pool_lat_out_.data(),
                        h_pool_lat_out_.size() * sizeof(uint16_t),
                        hipMemcpyHostToDevice, stream), "pool_b_y_h2d");
                    used_remote_pool = true;
                }
            }
            if (!used_remote_pool) {
            if (!early_routed && !pool_early_routed) {
                linear_bf16_to_f32(B, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
                launch_nemochonk_moe_router_topk(
                    d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                    B, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                    cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                    d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
            }
            if (!pool_early_routed) {
                linear_proj(B, d_sc_norm, bw.down_proj, d_h_lat);
            }
            if (bw.has_exl3_experts()) {
                run_moe_routed_experts(bw, B, true);
            } else if (cold_plan.n_cold > 0) {
                if (early_routed) {
                    const int K_exp = cfg.moe.num_experts_per_tok;
                    resolve_cold_slots(bw, 0, B, true);
                    launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                        d_h_lat, d_moe_slot_ids, bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                        B, K_exp, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                        cfg.clamped_relu2_scale, stream);
                    launch_nemochonk_mxfp4_expert_w2_accum(
                        d_moe_inter, d_moe_slot_ids, d_moe_wts, bw.exp_w2, bw.exp_w2_scale, d_y_lat,
                        B, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                        stream, d_y_lat_f32);
                } else if (B > 4) {
                    run_cold_moe_prefill(bw, B);
                } else {
                    const int K_exp = cfg.moe.num_experts_per_tok;
                    int t0 = 0;
                    while (t0 < B) {
                        int t_sub = std::min(4, B - t0);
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
                        launch_nemochonk_mxfp4_expert_w2_accum(
                            d_moe_inter,
                            d_moe_slot_ids + (size_t)t0 * K_exp,
                            d_moe_wts + (size_t)t0 * K_exp,
                            bw.exp_w2, bw.exp_w2_scale,
                            d_y_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                            t_sub, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                            stream, d_y_lat_f32);
                        t0 += t_sub;
                    }
                }
            } else if (B >= 16 && cfg.moe.num_experts <= 512) {
                launch_nemochonk_moe_group_tokens(
                    d_moe_slot_ids, d_moe_exp_offsets, d_moe_sorted_pairs,
                    B, cfg.moe.num_experts_per_tok, cfg.moe.num_experts, stream);
                launch_nemochonk_mxfp4_expert_w1_grouped(
                    d_h_lat, d_moe_exp_offsets, d_moe_sorted_pairs,
                    bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_grouped(
                    d_moe_inter, d_moe_exp_offsets, d_moe_sorted_pairs, d_moe_wts,
                    bw.exp_w2, bw.exp_w2_scale, d_y_lat_f32, d_y_lat,
                    B, cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, stream);
            } else if (B >= 2 && cfg.moe.num_experts <= 512) {
                int max_active = std::min(B * cfg.moe.num_experts_per_tok, cfg.moe.num_experts);
                launch_nemochonk_moe_group_tokens_compact(
                    d_moe_slot_ids, d_moe_active_experts, d_moe_exp_offsets,
                    d_moe_sorted_pairs, d_moe_num_active,
                    B, cfg.moe.num_experts_per_tok, cfg.moe.num_experts, stream);
                launch_nemochonk_mxfp4_expert_w1_grouped_small(
                    d_h_lat, d_moe_active_experts, d_moe_exp_offsets,
                    d_moe_sorted_pairs, d_moe_num_active,
                    bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    max_active, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_grouped_small(
                    d_moe_inter, d_moe_active_experts, d_moe_exp_offsets,
                    d_moe_sorted_pairs, d_moe_num_active, d_moe_wts,
                    bw.exp_w2, bw.exp_w2_scale, d_y_lat_f32, d_y_lat,
                    B, max_active, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, stream);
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
        launch_nemochonk_argmax_f32_batch(d_logits_local, d_batch_argmax, B, cfg.vocab_size, stream);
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
        }
        if (spec_ngram && sid >= 0 && sid < (int)ngram_drafters.size()) {
            ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + b, 1);
        }
    }
    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "bdec_tok");
    nc_hip_check(hipMemcpyAsync(d_batch_slots, h_slots, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "bdec_slots");
    nc_hip_check(hipMemcpyAsync(d_batch_pos, h_positions, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "bdec_pos");

    if (nemochonk_batch_graph_eligible(B, max_slots, use_cuda_graph, cold_plan.n_cold > 0, false) && (!has_exl3_weights || B < 16)) {
        invalidate_graphs_if_scratch_changed();
        if (has_exl3_weights && !batch_graph_warmed[(size_t)B]) {
            run_batch_decode_step(B, false);
            invalidate_graphs_if_scratch_changed();
            batch_graph_warmed[(size_t)B] = true;
        } else {
            if (!batch_graph_captured[(size_t)B]) {
                nc_hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "bgraph_begin");
                run_batch_decode_step(B, false);
                nc_hip_check(hipStreamEndCapture(stream, &batch_graphs[(size_t)B]), "bgraph_end");
                nc_hip_check(hipGraphInstantiate(&batch_graph_execs[(size_t)B], batch_graphs[(size_t)B], nullptr, nullptr, 0), "bgraph_inst");
                batch_graph_captured[(size_t)B] = true;
                hip_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            }
            nc_hip_check(hipGraphLaunch(batch_graph_execs[(size_t)B], stream), "bgraph_launch");
        }
    } else {
        run_batch_decode_step(B, false);
    }
    if (supports_mtp_tap_ring()) {
        record_mtp_tap_ring_batch(h_tokens, h_slots, h_positions, B);
    }

    if (h_out_tokens) {
        nc_hip_check(hipMemcpyAsync(h_out_tokens, d_batch_argmax, (size_t)B * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "bdec_out");
        nc_hip_check(hipStreamSynchronize(stream), "bdec_sync");
    }
    for (int b = 0; b < B; ++b) {
        int sid = h_slots[b];
        if (sid >= 0 && sid < (int)slot_prefilled_pos.size()) {
            slot_prefilled_pos[(size_t)sid] = h_positions[b] + 1;
            if (h_positions[b] < slot_saved_blocks[(size_t)sid] * kKvBlockSize) {
                slot_saved_blocks[(size_t)sid] = h_positions[b] / kKvBlockSize;
            }
        }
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
        }
        if (spec_ngram && sid >= 0 && sid < (int)ngram_drafters.size()) {
            ngram_drafters[(size_t)sid].observe(h_positions[b], h_tokens + b, 1);
        }
    }
    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "blog_tok");
    nc_hip_check(hipMemcpyAsync(d_batch_slots, h_slots, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "blog_slots");
    nc_hip_check(hipMemcpyAsync(d_batch_pos, h_positions, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "blog_pos");
    run_batch_decode_step(B, true);
    if (supports_mtp_tap_ring()) {
        record_mtp_tap_ring_batch(h_tokens, h_slots, h_positions, B);
    }

    if (h_logits_flat) {
        h_logits_flat->resize((size_t)B * (size_t)cfg.vocab_size);
        nc_hip_check(hipMemcpyAsync(
            h_logits_flat->data(),
            d_logits_local,
            (size_t)B * (size_t)cfg.vocab_size * sizeof(float),
            hipMemcpyDeviceToHost, stream), "blog_copy");
    }
    nc_hip_check(hipStreamSynchronize(stream), "blog_sync");
    for (int b = 0; b < B; ++b) {
        int sid = h_slots[b];
        if (sid >= 0 && sid < (int)slot_prefilled_pos.size()) {
            slot_prefilled_pos[(size_t)sid] = h_positions[b] + 1;
            if (h_positions[b] < slot_saved_blocks[(size_t)sid] * kKvBlockSize) {
                slot_saved_blocks[(size_t)sid] = h_positions[b] / kKvBlockSize;
            }
        }
    }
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
    nc_hip_check(hipMemcpyAsync(d_h_lat, h_lat_bf16, lat_elems * sizeof(uint16_t), hipMemcpyHostToDevice, stream), "pool_srv_lat_h2d");
    nc_hip_check(hipMemcpyAsync(d_moe_ids, h_ids, route_elems * sizeof(int32_t), hipMemcpyHostToDevice, stream), "pool_srv_ids_h2d");
    nc_hip_check(hipMemcpyAsync(d_moe_slot_ids, h_ids, route_elems * sizeof(int32_t), hipMemcpyHostToDevice, stream), "pool_srv_sids_h2d");
    nc_hip_check(hipMemcpyAsync(d_moe_wts, h_wts, route_elems * sizeof(float), hipMemcpyHostToDevice, stream), "pool_srv_wts_h2d");
    if (bw.has_exl3_experts()) {
        run_moe_routed_experts(bw, T, true);
    } else if (cold_plan.n_cold > 0) {
        if (T > 4) {
            run_cold_moe_prefill(bw, T);
        } else {
            int t0 = 0;
            while (t0 < T) {
                int t_sub = std::min(4, T - t0);
                if (!resolve_cold_slots(bw, t0, t_sub)) {
                    t_sub = 1;
                    resolve_cold_slots(bw, t0, 1);
                }
                launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                    d_h_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                    d_moe_slot_ids + (size_t)t0 * K,
                    bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    t_sub, K, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_accum(
                    d_moe_inter,
                    d_moe_slot_ids + (size_t)t0 * K,
                    d_moe_wts + (size_t)t0 * K,
                    bw.exp_w2, bw.exp_w2_scale,
                    d_y_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                    t_sub, K, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                    stream, d_y_lat_f32);
                t0 += t_sub;
            }
        }
    } else {
        launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
            d_h_lat, d_moe_slot_ids, bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
            T, K, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
            cfg.clamped_relu2_scale, stream);
        launch_nemochonk_mxfp4_expert_w2_accum(
            d_moe_inter, d_moe_slot_ids, d_moe_wts, bw.exp_w2, bw.exp_w2_scale, d_y_lat,
            T, K, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
            stream, d_y_lat_f32);
    }
    nc_hip_check(hipMemcpyAsync(h_out_bf16, d_y_lat, lat_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream), "pool_srv_out_d2h");
    nc_hip_check(hipStreamSynchronize(stream), "pool_srv_sync");
    return true;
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
        if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm_dual(
                d_streams, bw.attn_read_logit, bw.attn_norm, d_norm,
                bw.sc_read_logit, bw.sc_norm, d_sc_norm, total_rows, D, R, eps, stream);
        } else {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.attn_read_logit, bw.attn_norm, d_norm, total_rows, D, R, eps, stream);
        }
        if (mtp.has_3tap && d_e3_taps != nullptr) {
            if ((int)b == kNemoChonkEagle3TapBlock0) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, total_rows, D, 0, eps, stream);
            } else if ((int)b == kNemoChonkEagle3TapBlock1) {
                launch_nemochonk_eagle3_pack_tap_unit_rmsnorm_bf16(d_norm, d_e3_taps, total_rows, D, 1, eps, stream);
            }
        }

        if (bw.spec.mixer == NemoChonkMixerType::GDP) {
            int g = bw.spec.gdp_idx;
            const int out_dim_loc = tp_plan.gdp_h_local * cfg.gdp.v_head_dim;
            if (bw.w_qkvg.rows > 0) {
                linear_proj(total_rows, d_norm, bw.w_qkvg, d_qkvg);
                launch_nemochonk_split_4_bf16(d_qkvg, d_q, d_k, d_v, d_gate, total_rows, q_dim_loc, k_dim_loc, v_dim_loc, out_dim_loc, stream);
            } else {
                linear_proj(total_rows, d_norm, bw.wq, d_q);
                linear_proj(total_rows, d_norm, bw.wk, d_k);
                linear_proj(total_rows, d_norm, bw.wv, d_v);
                linear_proj(total_rows, d_norm, bw.wo_gate, d_gate);
            }
            if (bw.w_db.rows > 0) {
                linear_proj(total_rows, d_norm, bw.w_db, d_db);
                launch_nemochonk_split_2_bf16(d_db, d_decay, d_beta, total_rows, tp_plan.gdp_h_local, tp_plan.gdp_h_local * cfg.gdp.num_householder, stream);
            } else {
                linear_proj(total_rows, d_norm, bw.w_decay, d_decay);
                linear_proj(total_rows, d_norm, bw.w_beta, d_beta);
            }

            __hip_bfloat16* const* cq = (g < (int)d_ckpt_q_conv_ptrs.size()) ? d_ckpt_q_conv_ptrs[(size_t)g] : nullptr;
            __hip_bfloat16* const* ck = (g < (int)d_ckpt_k_conv_ptrs.size()) ? d_ckpt_k_conv_ptrs[(size_t)g] : nullptr;
            __hip_bfloat16* const* cv = (g < (int)d_ckpt_v_conv_ptrs.size()) ? d_ckpt_v_conv_ptrs[(size_t)g] : nullptr;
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

            const int dsa_q_dim_loc = tp_plan.dsa_h_local * cfg.head_dim;
            const int dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;
            if (bw.w_qkv.rows > 0) {
                linear_proj(total_rows, d_norm, bw.w_qkv, d_qkvg);
                launch_nemochonk_split_4_bf16(d_qkvg, d_q, d_k, d_v, nullptr, total_rows, dsa_q_dim_loc, dsa_kv_dim, dsa_kv_dim, 0, stream);
            } else {
                linear_proj(total_rows, d_norm, bw.wq, d_q);
                linear_proj(total_rows, d_norm, bw.wk, d_k);
                linear_proj(total_rows, d_norm, bw.wv, d_v);
            }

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
        }

        launch_nemochonk_wide_residual_write(
            d_streams, d_mixer_out, nullptr, bw.attn_write_logit, bw.attn_ret_logit,
            total_rows, D, R, cfg.max_forget, stream);

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, total_rows, D, R, eps, stream);
            linear_proj(total_rows, d_norm, bw.dense_w1, d_dense_inter, true);
            linear_proj(total_rows, d_dense_inter, bw.dense_w2, d_ffn_out);
            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, nullptr, bw.ffn_write_logit, bw.ffn_ret_logit,
                total_rows, D, R, cfg.max_forget, stream);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, total_rows, D, R, eps, stream);

            linear_proj(total_rows, d_norm, bw.shared_w1, d_dense_inter, true);
            linear_proj(total_rows, d_dense_inter, bw.shared_w2, d_shared_out);

            linear_bf16_to_f32(total_rows, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
            launch_nemochonk_moe_router_topk(
                d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                total_rows, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream,
                d_moe_slot_ids, tp_plan.e_start, tp_plan.e_count);
            linear_proj(total_rows, d_sc_norm, bw.down_proj, d_h_lat);
            if (bw.has_exl3_experts()) {
                run_moe_routed_experts(bw, total_rows, true);
            } else if (cold_plan.n_cold > 0) {
                if (total_rows > 4) {
                    run_cold_moe_prefill(bw, total_rows);
                } else {
                    const int K_exp = cfg.moe.num_experts_per_tok;
                    int t0 = 0;
                    while (t0 < total_rows) {
                        int t_sub = std::min(4, total_rows - t0);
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
                        launch_nemochonk_mxfp4_expert_w2_accum(
                            d_moe_inter,
                            d_moe_slot_ids + (size_t)t0 * K_exp,
                            d_moe_wts + (size_t)t0 * K_exp,
                            bw.exp_w2, bw.exp_w2_scale,
                            d_y_lat + (size_t)t0 * cfg.moe.expert_latent_dim,
                            t_sub, K_exp, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                            stream, d_y_lat_f32);
                        t0 += t_sub;
                    }
                }
            } else if (total_rows >= 16 && cfg.moe.num_experts <= 512) {
                launch_nemochonk_moe_group_tokens(
                    d_moe_slot_ids, d_moe_exp_offsets, d_moe_sorted_pairs,
                    total_rows, cfg.moe.num_experts_per_tok, cfg.moe.num_experts, stream);
                launch_nemochonk_mxfp4_expert_w1_grouped(
                    d_h_lat, d_moe_exp_offsets, d_moe_sorted_pairs,
                    bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_grouped(
                    d_moe_inter, d_moe_exp_offsets, d_moe_sorted_pairs, d_moe_wts,
                    bw.exp_w2, bw.exp_w2_scale, d_y_lat_f32, d_y_lat,
                    total_rows, cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, stream);
            } else if (total_rows >= 2 && cfg.moe.num_experts <= 512) {
                int max_active = std::min(total_rows * cfg.moe.num_experts_per_tok, cfg.moe.num_experts);
                launch_nemochonk_moe_group_tokens_compact(
                    d_moe_slot_ids, d_moe_active_experts, d_moe_exp_offsets,
                    d_moe_sorted_pairs, d_moe_num_active,
                    total_rows, cfg.moe.num_experts_per_tok, cfg.moe.num_experts, stream);
                launch_nemochonk_mxfp4_expert_w1_grouped_small(
                    d_h_lat, d_moe_active_experts, d_moe_exp_offsets,
                    d_moe_sorted_pairs, d_moe_num_active,
                    bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    max_active, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_grouped_small(
                    d_moe_inter, d_moe_active_experts, d_moe_exp_offsets,
                    d_moe_sorted_pairs, d_moe_num_active, d_moe_wts,
                    bw.exp_w2, bw.exp_w2_scale, d_y_lat_f32, d_y_lat,
                    total_rows, max_active, cfg.moe.num_experts_per_tok,
                    cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, stream);
            } else {
                launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                    d_h_lat, d_moe_slot_ids, bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                    total_rows, cfg.moe.num_experts_per_tok, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                    cfg.clamped_relu2_scale, stream);
                launch_nemochonk_mxfp4_expert_w2_accum(
                    d_moe_inter, d_moe_slot_ids, d_moe_wts, bw.exp_w2, bw.exp_w2_scale, d_y_lat,
                    total_rows, cfg.moe.num_experts_per_tok, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim,
                    stream, d_y_lat_f32);
            }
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

    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens, (size_t)total_rows * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rver_toks");
    nc_hip_check(hipMemcpyAsync(d_ragged_slots, h_slots, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rver_slots");
    nc_hip_check(hipMemcpyAsync(d_ragged_offsets, h_offsets.data(), (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rver_offs");
    nc_hip_check(hipMemcpyAsync(d_ragged_lens, h_lens, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rver_lens");
    nc_hip_check(hipMemcpyAsync(d_packed_row_slots, h_row_slots.data(), (size_t)total_rows * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rver_rslots");
    nc_hip_check(hipMemcpyAsync(d_packed_row_pos, h_row_pos.data(), (size_t)total_rows * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rver_rpos");

    run_batch_verify_ragged_step(B, total_rows, false);

    if (h_out_tokens) {
        nc_hip_check(hipMemcpyAsync(h_out_tokens, d_verify_argmax, (size_t)total_rows * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "rver_out");
        nc_hip_check(hipStreamSynchronize(stream), "rver_sync");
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

    nc_hip_check(hipMemcpyAsync(d_tok_ids, h_tokens, (size_t)total_rows * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rvlg_toks");
    nc_hip_check(hipMemcpyAsync(d_ragged_slots, h_slots, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rvlg_slots");
    nc_hip_check(hipMemcpyAsync(d_ragged_offsets, h_offsets.data(), (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rvlg_offs");
    nc_hip_check(hipMemcpyAsync(d_ragged_lens, h_lens, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rvlg_lens");
    nc_hip_check(hipMemcpyAsync(d_packed_row_slots, h_row_slots.data(), (size_t)total_rows * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rvlg_rslots");
    nc_hip_check(hipMemcpyAsync(d_packed_row_pos, h_row_pos.data(), (size_t)total_rows * sizeof(int32_t), hipMemcpyHostToDevice, stream), "rvlg_rpos");

    run_batch_verify_ragged_step(B, total_rows, true);

    nc_hip_check(hipMemcpyAsync(
        h_logits_flat.data(), d_logits_local,
        (size_t)total_rows * (size_t)cfg.vocab_size * sizeof(float),
        hipMemcpyDeviceToHost, stream), "rvlg_copy");
    nc_hip_check(hipStreamSynchronize(stream), "rvlg_sync");
}

}
