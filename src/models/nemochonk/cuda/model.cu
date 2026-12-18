#include "models/nemochonk/cuda/model.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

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

} // namespace

NemoChonkModel::~NemoChonkModel() {
    for (auto& sl : slots) {
        if (sl.decode_graph_exec) cudaGraphExecDestroy(sl.decode_graph_exec);
        if (sl.decode_graph) cudaGraphDestroy(sl.decode_graph);
    }
    for (void* p : owned_allocs) {
        if (p) cudaFree(p);
    }
    owned_allocs.clear();
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
}

void* NemoChonkModel::gpu_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    nc_cuda_check(cudaMalloc(&p, bytes), "cudaMalloc");
    owned_allocs.push_back(p);
    return p;
}

float* NemoChonkModel::upload_f32_from_tensor(const SafetensorsFile& st, const std::string& name) {
    const auto& ti = st.info(name);
    size_t n = 1;
    for (int64_t d : ti.shape) n *= (size_t)d;
    std::vector<float> host(n);
    if (ti.dtype == "F32") {
        st.read_into(name, host.data(), n * sizeof(float));
    } else if (ti.dtype == "BF16") {
        std::vector<uint16_t> raw(n);
        st.read_into(name, raw.data(), n * sizeof(uint16_t));
        for (size_t i = 0; i < n; ++i) host[i] = bf16_bits_to_f32(raw[i]);
    } else {
        throw std::runtime_error("Unsupported dtype for f32 upload (" + name + "): " + ti.dtype);
    }
    float* d = reinterpret_cast<float*>(gpu_alloc(n * sizeof(float)));
    nc_cuda_check(cudaMemcpy(d, host.data(), n * sizeof(float), cudaMemcpyHostToDevice), "upload_f32");
    return d;
}

__nv_bfloat16* NemoChonkModel::upload_bf16_from_tensor(const SafetensorsFile& st, const std::string& name) {
    const auto& ti = st.info(name);
    size_t n = 1;
    for (int64_t d : ti.shape) n *= (size_t)d;
    if (ti.dtype == "BF16") {
        std::vector<uint16_t> host(n);
        st.read_into(name, host.data(), n * sizeof(uint16_t));
        __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(n * sizeof(__nv_bfloat16)));
        nc_cuda_check(cudaMemcpy(d, host.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_bf16");
        return d;
    }
    if (ti.dtype == "F32") {
        std::vector<float> src(n);
        st.read_into(name, src.data(), n * sizeof(float));
        std::vector<uint16_t> host(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &src[i], 4);
            uint32_t lsb = (u >> 16) & 1u;
            host[i] = (uint16_t)((u + 0x7FFFu + lsb) >> 16);
        }
        __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(n * sizeof(__nv_bfloat16)));
        nc_cuda_check(cudaMemcpy(d, host.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_bf16_from_f32");
        return d;
    }
    throw std::runtime_error("Unsupported dtype for bf16 upload (" + name + "): " + ti.dtype);
}

NemoChonkLinearWeight NemoChonkModel::upload_linear(
    const SafetensorsFile& st,
    const std::string& base_name,
    int rows,
    int cols) {
    NemoChonkLinearWeight w;
    w.rows = rows;
    w.cols = cols;
    std::string w_name = base_name + ".weight";
    const auto& ti = st.info(w_name);
    if (ti.dtype == "F8_E4M3") {
        size_t n = (size_t)rows * (size_t)cols;
        std::vector<uint8_t> host(n);
        st.read_into(w_name, host.data(), n);
        w.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(n));
        nc_cuda_check(cudaMemcpy(w.fp8, host.data(), n, cudaMemcpyHostToDevice), "upload_fp8_w");
        std::string s_name = st.has(base_name + ".weight_scale")
            ? (base_name + ".weight_scale")
            : (base_name + ".qscale_weight");
        const auto& si = st.info(s_name);
        size_t sn = 1;
        for (int64_t d : si.shape) sn *= (size_t)d;
        if (si.dtype == "U8") {
            std::vector<uint8_t> shost(sn);
            st.read_into(s_name, shost.data(), sn);
            w.scale_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(sn));
            nc_cuda_check(cudaMemcpy(w.scale_u8, shost.data(), sn, cudaMemcpyHostToDevice), "upload_fp8_su8");
        } else {
            w.scale_f32 = upload_f32_from_tensor(st, s_name);
        }
    } else {
        w.bf16 = upload_bf16_from_tensor(st, w_name);
    }
    return w;
}

void NemoChonkModel::load(const std::string& model_path, int max_seq, int chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = NemoChonkConfig::load_from_dir(model_path);
    max_seq_len = max_seq;
    max_chunk = chunk;
    max_batch_tokens = chunk;
    max_slots = std::max(1, n_slots);
    max_blocks_per_seq = (max_seq_len + 15) / 16;
    num_kv_blocks = max_blocks_per_seq * max_slots;

    nc_cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
    nc_cublas_check(cublasCreate(&cublas), "cublasCreate");
    nc_cublas_check(cublasSetStream(cublas, stream), "cublasSetStream");

    SafetensorsFile st;
    st.open(model_path);

    std::string emb_name = st.has("tok_embeddings.weight")
        ? "tok_embeddings.weight"
        : "mm_embeddings.tok_embeddings.weight";
    d_tok_embeddings = upload_bf16_from_tensor(st, emb_name);
    d_final_read_logit = upload_f32_from_tensor(st, "wide_residual_readout.read_logit");
    d_final_norm = upload_bf16_from_tensor(st, "norm.weight");
    d_lm_head = upload_bf16_from_tensor(st, "output.weight");

    blocks.resize(cfg.blocks.size());
    const int D = cfg.dim;
    const int q_dim = cfg.gdp.q_dim();
    const int k_dim = cfg.gdp.k_dim();
    const int v_dim = cfg.gdp.v_dim();
    const int out_dim = cfg.gdp.out_dim();
    const int dsa_q_dim = cfg.n_heads * cfg.head_dim;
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
            bw.wq = upload_linear(st, attn_prefix + ".wq", q_dim, D);
            bw.wk = upload_linear(st, attn_prefix + ".wk", k_dim, D);
            bw.wv = upload_linear(st, attn_prefix + ".wv", v_dim, D);
            bw.wo_gate = upload_linear(st, attn_prefix + ".wo_gate", out_dim, D);
            bw.wo = upload_linear(st, attn_prefix + ".wo", D, out_dim);
            bw.w_decay = upload_linear(st, attn_prefix + ".w_decay", cfg.gdp.n_v_heads, D);
            bw.w_beta = upload_linear(st, attn_prefix + ".w_beta", cfg.gdp.n_v_heads * cfg.gdp.num_householder, D);
            bw.q_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".q_conv1d.weight");
            bw.k_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".k_conv1d.weight");
            bw.v_conv1d = upload_bf16_from_tensor(st, attn_prefix + ".v_conv1d.weight");
            bw.A_log = upload_f32_from_tensor(st, attn_prefix + ".decay.A_log");
            bw.dt_bias = upload_f32_from_tensor(st, attn_prefix + ".decay.dt_bias");
            bw.o_norm = upload_bf16_from_tensor(st, attn_prefix + ".o_norm.weight");
        } else {
            bw.wq = upload_linear(st, attn_prefix + ".wq", dsa_q_dim, D);
            bw.wk = upload_linear(st, attn_prefix + ".wk", dsa_kv_dim, D);
            bw.wv = upload_linear(st, attn_prefix + ".wv", dsa_kv_dim, D);
            bw.wo = upload_linear(st, attn_prefix + ".wo", D, dsa_q_dim);
            if (bw.spec.dsa_sharing == NemoChonkDsaSharing::Full) {
                std::string ip = attn_prefix + ".indexer";
                bw.idx_q_norm_w = upload_bf16_from_tensor(st, ip + ".q_input_norm.weight");
                bw.idx_q_norm_b = upload_bf16_from_tensor(st, ip + ".q_input_norm.bias");
                bw.idx_wq_b = upload_linear(st, ip + ".wq_b", cfg.dsa.n_heads * cfg.dsa.head_dim, D);
                bw.idx_wk = upload_linear(st, ip + ".wk", cfg.dsa.head_dim, D);
                bw.idx_weights_proj = upload_linear(st, ip + ".weights_proj", cfg.dsa.n_heads, D);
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
            bw.dense_w1 = upload_linear(st, ffn_base + ".w1", cfg.hidden_dim, D);
            bw.dense_w2 = upload_linear(st, ffn_base + ".w2", D, cfg.hidden_dim);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            std::string sc_r = find_block_tensor(st, ms, fs, "shortcut_moe_reader.read_logit");
            if (sc_r.empty()) sc_r = require_block_tensor(st, ms, fs, "shortcut_moe_connection.reader.read_logit");
            bw.sc_read_logit = upload_f32_from_tensor(st, sc_r);
            bw.sc_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "shortcut_moe_pre_norm.weight"));
            bw.gate_w = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "gate.weight"));
            std::string rb = find_block_tensor(st, ms, fs, "router_biases");
            if (!rb.empty()) bw.router_biases = upload_f32_from_tensor(st, rb);

            std::string dp = require_block_tensor(st, ms, fs, "routed_expert_down_proj.weight");
            bw.down_proj = upload_linear(st, dp.substr(0, dp.size() - std::strlen(".weight")), cfg.moe.expert_latent_dim, D);
            bw.routed_norm = upload_bf16_from_tensor(st, require_block_tensor(st, ms, fs, "routed_expert_norm.weight"));
            std::string up = require_block_tensor(st, ms, fs, "routed_expert_up_proj.weight");
            bw.up_proj = upload_linear(st, up.substr(0, up.size() - std::strlen(".weight")), D, cfg.moe.expert_latent_dim);

            std::string sw1 = require_block_tensor(st, ms, fs, "shared_experts.w1.weight");
            std::string sw2 = require_block_tensor(st, ms, fs, "shared_experts.w2.weight");
            bw.shared_w1 = upload_linear(st, sw1.substr(0, sw1.size() - std::strlen(".weight")), cfg.moe.expert_hidden_dim, D);
            bw.shared_w2 = upload_linear(st, sw2.substr(0, sw2.size() - std::strlen(".weight")), D, cfg.moe.expert_hidden_dim);

            const int E = cfg.moe.num_experts;
            const int I = cfg.moe.expert_hidden_dim;
            const int D_lat = cfg.moe.expert_latent_dim;
            const size_t w1_e_bytes = (size_t)I * (size_t)(D_lat / 2);
            const size_t w1s_e_bytes = (size_t)I * (size_t)(D_lat / 32);
            const size_t w2_e_bytes = (size_t)D_lat * (size_t)(I / 2);
            const size_t w2s_e_bytes = (size_t)D_lat * (size_t)(I / 32);

            bw.exp_w1 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)E * w1_e_bytes));
            bw.exp_w1_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)E * w1s_e_bytes));
            bw.exp_w2 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)E * w2_e_bytes));
            bw.exp_w2_scale = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)E * w2s_e_bytes));

            std::vector<uint8_t> h_w1((size_t)E * w1_e_bytes);
            std::vector<uint8_t> h_w1s((size_t)E * w1s_e_bytes);
            std::vector<uint8_t> h_w2((size_t)E * w2_e_bytes);
            std::vector<uint8_t> h_w2s((size_t)E * w2s_e_bytes);

            for (int e = 0; e < E; ++e) {
                std::string ep = "experts." + std::to_string(e) + ".";
                st.read_into(require_block_tensor(st, ms, fs, ep + "w1.weight"),
                             h_w1.data() + (size_t)e * w1_e_bytes, w1_e_bytes);
                st.read_into(require_block_tensor(st, ms, fs, ep + "w1.weight_scale"),
                             h_w1s.data() + (size_t)e * w1s_e_bytes, w1s_e_bytes);
                st.read_into(require_block_tensor(st, ms, fs, ep + "w2.weight"),
                             h_w2.data() + (size_t)e * w2_e_bytes, w2_e_bytes);
                st.read_into(require_block_tensor(st, ms, fs, ep + "w2.weight_scale"),
                             h_w2s.data() + (size_t)e * w2s_e_bytes, w2s_e_bytes);
            }
            nc_cuda_check(cudaMemcpy(bw.exp_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice), "exp_w1");
            nc_cuda_check(cudaMemcpy(bw.exp_w1_scale, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice), "exp_w1s");
            nc_cuda_check(cudaMemcpy(bw.exp_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice), "exp_w2");
            nc_cuda_check(cudaMemcpy(bw.exp_w2_scale, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice), "exp_w2s");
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
        for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
            sl.gdp_q_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)q_dim * conv_state_len * sizeof(__nv_bfloat16)));
            sl.gdp_k_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)k_dim * conv_state_len * sizeof(__nv_bfloat16)));
            sl.gdp_v_conv[(size_t)g] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)v_dim * conv_state_len * sizeof(__nv_bfloat16)));
            sl.gdp_ssm[(size_t)g] = reinterpret_cast<float*>(gpu_alloc(
                (size_t)cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float)));
        }
        sl.dsa_idx_k_cache.resize((size_t)cfg.num_dsa_indexers, nullptr);
        for (int ix = 0; ix < cfg.num_dsa_indexers; ++ix) {
            sl.dsa_idx_k_cache[(size_t)ix] = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_seq_len * kNemoChonkIndexerRowBytes));
        }
        sl.dsa_kv_cache.resize((size_t)cfg.num_dsa_blocks, nullptr);
        for (int d = 0; d < cfg.num_dsa_blocks; ++d) {
            sl.dsa_kv_cache[(size_t)d] = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_seq_len * kNemoChonkKvRowBytes));
        }
        reset_cache(s);
    }

    const int Tmax = max_chunk;
    d_tok_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * sizeof(int32_t)));
    d_decode_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_argmax = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_streams = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.num_residuals * D * sizeof(__nv_bfloat16)));
    d_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_sc_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_mixer_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_ffn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_shared_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));

    int max_q = std::max(q_dim, dsa_q_dim);
    int max_k = std::max(k_dim, dsa_kv_dim);
    int max_v = std::max(v_dim, dsa_kv_dim);
    d_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_q * sizeof(__nv_bfloat16)));
    d_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_k * sizeof(__nv_bfloat16)));
    d_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_v * sizeof(__nv_bfloat16)));
    d_q_conv = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * q_dim * sizeof(__nv_bfloat16)));
    d_k_conv = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * k_dim * sizeof(__nv_bfloat16)));
    d_v_conv = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * v_dim * sizeof(__nv_bfloat16)));
    d_gate = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * out_dim * sizeof(__nv_bfloat16)));
    d_decay = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.gdp.n_v_heads * sizeof(__nv_bfloat16)));
    d_beta = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.gdp.n_v_heads * cfg.gdp.num_householder * sizeof(__nv_bfloat16)));
    d_attn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * std::max(out_dim, dsa_q_dim) * sizeof(__nv_bfloat16)));
    d_attn_normed = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * out_dim * sizeof(__nv_bfloat16)));

    d_idx_qin = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * D * sizeof(__nv_bfloat16)));
    d_idx_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.dsa.n_heads * cfg.dsa.head_dim * sizeof(__nv_bfloat16)));
    d_idx_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.dsa.head_dim * sizeof(__nv_bfloat16)));
    d_idx_w = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.dsa.n_heads * sizeof(__nv_bfloat16)));
    d_idx_q_fp8 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)Tmax * cfg.dsa.n_heads * cfg.dsa.head_dim));
    d_idx_w_scaled = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.dsa.n_heads * sizeof(float)));
    d_idx_scores = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * (size_t)max_seq_len * sizeof(float)));
    d_topk_indices = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * (size_t)cfg.dsa.topk * sizeof(int32_t)));

    int max_inter = std::max(cfg.hidden_dim, cfg.moe.expert_hidden_dim);
    d_dense_inter = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * max_inter * sizeof(__nv_bfloat16)));
    d_router_logits = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts * sizeof(float)));
    d_moe_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(int32_t)));
    d_moe_wts = reinterpret_cast<float*>(gpu_alloc((size_t)Tmax * cfg.moe.num_experts_per_tok * sizeof(float)));
    d_h_lat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__nv_bfloat16)));
    d_moe_inter = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(
        (size_t)Tmax * cfg.moe.num_experts_per_tok * cfg.moe.expert_hidden_dim * sizeof(__nv_bfloat16)));
    d_y_lat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__nv_bfloat16)));
    d_y_lat_normed = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)Tmax * cfg.moe.expert_latent_dim * sizeof(__nv_bfloat16)));
    d_logits = reinterpret_cast<float*>(gpu_alloc((size_t)cfg.vocab_size * sizeof(float)));

    auto t1 = std::chrono::steady_clock::now();
    model_load_s = std::chrono::duration<double>(t1 - t0).count();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr, "[nemochonk] Loaded %zu blocks (%d GDP, %d DSA, %d MoE, %d Dense) in %.2f s | VRAM used=%.2f GB, free=%.2f GB\n",
            blocks.size(), cfg.num_gdp_blocks, cfg.num_dsa_blocks, cfg.num_moe_blocks, cfg.num_dense_ffn_blocks,
            model_load_s, (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
            (double)free_b / (1024.0 * 1024.0 * 1024.0));
}

void NemoChonkModel::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)slots.size()) return;
    auto& sl = slots[(size_t)slot_id];
    const int conv_state_len = cfg.gdp.conv_kernel_size - 1;
    const size_t q_bytes = (size_t)cfg.gdp.q_dim() * conv_state_len * sizeof(__nv_bfloat16);
    const size_t k_bytes = (size_t)cfg.gdp.k_dim() * conv_state_len * sizeof(__nv_bfloat16);
    const size_t v_bytes = (size_t)cfg.gdp.v_dim() * conv_state_len * sizeof(__nv_bfloat16);
    const size_t ssm_bytes = (size_t)cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float);
    for (int g = 0; g < cfg.num_gdp_blocks; ++g) {
        nc_cuda_check(cudaMemsetAsync(sl.gdp_q_conv[(size_t)g], 0, q_bytes, stream), "memset_q_conv");
        nc_cuda_check(cudaMemsetAsync(sl.gdp_k_conv[(size_t)g], 0, k_bytes, stream), "memset_k_conv");
        nc_cuda_check(cudaMemsetAsync(sl.gdp_v_conv[(size_t)g], 0, v_bytes, stream), "memset_v_conv");
        nc_cuda_check(cudaMemsetAsync(sl.gdp_ssm[(size_t)g], 0, ssm_bytes, stream), "memset_ssm");
    }
    nc_cuda_check(cudaStreamSynchronize(stream), "reset_cache_sync");
}

void NemoChonkModel::linear_proj(int T, const __nv_bfloat16* x, const NemoChonkLinearWeight& W, __nv_bfloat16* y) {
    if (W.is_mxfp8()) {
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

void NemoChonkModel::run_forward_chunk(int T, int start_pos, const int32_t* d_pos_ptr, int slot_id, bool compute_logits) {
    auto& sl = slots[(size_t)slot_id];
    const int D = cfg.dim;
    const int R = cfg.num_residuals;
    const float eps = cfg.norm_eps;

    launch_nemochonk_embed_broadcast(d_tok_ids, d_tok_embeddings, d_streams, T, D, R, stream);

    for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& bw = blocks[b];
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

            launch_nemochonk_gdp_conv1d_silu(d_q, bw.q_conv1d, sl.gdp_q_conv[(size_t)g], d_q_conv, T, cfg.gdp.q_dim(), cfg.gdp.conv_kernel_size, stream);
            launch_nemochonk_gdp_conv1d_silu(d_k, bw.k_conv1d, sl.gdp_k_conv[(size_t)g], d_k_conv, T, cfg.gdp.k_dim(), cfg.gdp.conv_kernel_size, stream);
            launch_nemochonk_gdp_conv1d_silu(d_v, bw.v_conv1d, sl.gdp_v_conv[(size_t)g], d_v_conv, T, cfg.gdp.v_dim(), cfg.gdp.conv_kernel_size, stream);

            launch_nemochonk_gdp_recurrence(
                d_q_conv, d_k_conv, d_v_conv, d_decay, d_beta,
                bw.A_log, bw.dt_bias, sl.gdp_ssm[(size_t)g], d_attn_out,
                T, cfg.gdp.n_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                cfg.gdp.num_householder, cfg.gdp.has_decay_lower_bound, cfg.gdp.decay_lower_bound, stream);

            launch_nemochonk_gdp_gated_rmsnorm(
                d_attn_out, d_gate, bw.o_norm, d_attn_normed,
                T, cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, eps, stream);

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
                T, cfg.n_heads, cfg.head_dim, cfg.dsa.topk, attn_scale, stream);

            linear_proj(T, d_attn_out, bw.wo, d_mixer_out);
        }

        launch_nemochonk_wide_residual_write(
            d_streams, d_mixer_out, nullptr, bw.attn_write_logit, bw.attn_ret_logit,
            T, D, R, cfg.max_forget, stream);

        if (bw.spec.ffn == NemoChonkFfnType::Dense) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, T, D, R, eps, stream);
            linear_proj(T, d_norm, bw.dense_w1, d_dense_inter);
            launch_nemochonk_clamped_relu2_bf16(d_dense_inter, T * cfg.hidden_dim, cfg.clamped_relu2_scale, stream);
            linear_proj(T, d_dense_inter, bw.dense_w2, d_ffn_out);
            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, nullptr, bw.ffn_write_logit, bw.ffn_ret_logit,
                T, D, R, cfg.max_forget, stream);
        } else if (bw.spec.ffn == NemoChonkFfnType::MoE) {
            launch_nemochonk_wide_residual_read_rmsnorm(d_streams, bw.ffn_read_logit, bw.ffn_norm, d_norm, T, D, R, eps, stream);

            linear_proj(T, d_norm, bw.shared_w1, d_dense_inter);
            launch_nemochonk_clamped_relu2_bf16(d_dense_inter, T * cfg.moe.expert_hidden_dim, cfg.clamped_relu2_scale, stream);
            linear_proj(T, d_dense_inter, bw.shared_w2, d_shared_out);

            linear_bf16_to_f32(T, d_sc_norm, bw.gate_w, d_router_logits, cfg.moe.num_experts, D);
            launch_nemochonk_moe_router_topk(
                d_router_logits, bw.router_biases, d_moe_ids, d_moe_wts,
                T, cfg.moe.num_experts, cfg.moe.num_experts_per_tok, cfg.moe.routed_scale,
                cfg.moe.router_bias_space == NemoChonkRouterBiasSpace::Logit, stream);

            linear_proj(T, d_sc_norm, bw.down_proj, d_h_lat);
            launch_nemochonk_mxfp4_expert_w1_clamped_relu2(
                d_h_lat, d_moe_ids, bw.exp_w1, bw.exp_w1_scale, d_moe_inter,
                T, cfg.moe.num_experts_per_tok, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
                cfg.clamped_relu2_scale, stream);
            launch_nemochonk_mxfp4_expert_w2_accum(
                d_moe_inter, d_moe_ids, d_moe_wts, bw.exp_w2, bw.exp_w2_scale, d_y_lat,
                T, cfg.moe.num_experts_per_tok, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, stream);
            launch_nemochonk_rmsnorm_bf16(
                d_y_lat, bw.routed_norm, d_y_lat_normed, T, cfg.moe.expert_latent_dim, eps, stream);
            linear_proj(T, d_y_lat_normed, bw.up_proj, d_ffn_out);

            launch_nemochonk_wide_residual_write(
                d_streams, d_ffn_out, d_shared_out, bw.ffn_write_logit, bw.ffn_ret_logit,
                T, D, R, cfg.max_forget, stream);
        }
    }

    if (compute_logits) {
        const __nv_bfloat16* last_stream = d_streams + (int64_t)(T - 1) * R * D;
        launch_nemochonk_wide_residual_read_rmsnorm(last_stream, d_final_read_logit, d_final_norm, d_norm, 1, D, R, eps, stream);
        linear_bf16_to_f32(1, d_norm, d_lm_head, d_logits, cfg.vocab_size, D);
        launch_nemochonk_argmax_f32(d_logits, d_argmax, cfg.vocab_size, stream);
    }
}

int32_t NemoChonkModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    auto& sl = slots[(size_t)slot_id];

    if (T == 1 && use_cuda_graph) {
        nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_tok_1");
        int32_t pos_val = start_pos;
        nc_cuda_check(cudaMemcpyAsync(d_decode_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_pos_1");
        if (!sl.decode_graph_captured) {
            nc_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin_capture");
            run_forward_chunk(1, 0, d_decode_pos, slot_id, true);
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
        run_forward_chunk(chunk, start_pos + offset, nullptr, slot_id, is_last);
        offset += chunk;
    }
    int32_t out_tok = 0;
    nc_cuda_check(cudaMemcpyAsync(&out_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "copy_argmax");
    nc_cuda_check(cudaStreamSynchronize(stream), "prefill_sync");
    return out_tok;
}

void NemoChonkModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) return;
    int offset = 0;
    while (offset < T) {
        int chunk = std::min(max_chunk, T - offset);
        bool is_last = (offset + chunk == T);
        nc_cuda_check(cudaMemcpyAsync(d_tok_ids, h_tokens + offset, (size_t)chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "copy_toks");
        run_forward_chunk(chunk, start_pos + offset, nullptr, slot_id, is_last);
        offset += chunk;
    }
    h_logits.resize((size_t)cfg.vocab_size);
    nc_cuda_check(cudaMemcpyAsync(h_logits.data(), d_logits, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy_logits");
    nc_cuda_check(cudaStreamSynchronize(stream), "logits_sync");
}

void NemoChonkModel::forward_batch_decode_greedy(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    int B,
    int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
    }
}

void NemoChonkModel::forward_batch_decode_logits(
    const int32_t* h_tokens,
    const int32_t* h_slots,
    const int32_t* h_positions,
    int B,
    std::vector<float>& h_logits_flat) {
    h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
    std::vector<float> tmp;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], tmp, h_slots[b]);
        std::memcpy(h_logits_flat.data() + (size_t)b * cfg.vocab_size, tmp.data(), (size_t)cfg.vocab_size * sizeof(float));
    }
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
    std::vector<float> logits;
    for (int b = 0; b < B; ++b) {
        float t = temps ? temps[b] : 0.0f;
        float p = top_ps ? top_ps[b] : 1.0f;
        int k = top_ks ? top_ks[b] : 0;
        float mp = min_ps ? min_ps[b] : 0.0f;
        bool has_budget = think_trackers && think_trackers[b] && think_trackers[b]->budget > 0;
        bool has_dry = dry_trackers && dry_trackers[b] && dry_trackers[b]->enabled();
        if (t <= 0.0f && !has_budget && !has_dry) {
            h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
            continue;
        }
        forward_logits(h_tokens + b, 1, h_positions[b], logits, h_slots[b]);
        int32_t bias_tok = -1;
        float bias_val = 0.0f;
        if (think_trackers && think_trackers[b]) {
            bias_tok = think_trackers[b]->end_message_id;
            bias_val = think_trackers[b]->end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> dry_pen;
        const std::vector<std::pair<int32_t, float>>* dry_ptr = nullptr;
        if (has_dry) {
            dry_trackers[b]->compute_penalties(nullptr, 0, dry_pen);
            if (!dry_pen.empty()) dry_ptr = &dry_pen;
        }
        h_out_tokens[b] = sample_token(
            logits, t, p, *rngs[b], 0.0f, bias_tok, bias_val, k, mp, dry_ptr);
    }
}

} // namespace ink
