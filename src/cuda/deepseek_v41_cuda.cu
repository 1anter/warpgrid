#include "deepseek_v41_cuda.hpp"
#include "deepseek_v41_vision.cuh"
#include "ds_slot_state_io.cuh"
#include "kernels_exl3.cuh"
#include "kernels_gguf.cuh"
#include "../ds_cold_moe.hpp"
#include "../csa2_paged_pool.hpp"
#include "../csa2_indexer_tile.hpp"
#include "../telemetry.hpp"
#include "../ds_tp_comm.hpp"
#include "../prefix_cache.hpp"
#include "../models/inkling/cuda/kernels.cuh"
#include "../safetensors.hpp"
#include "../exl3_format.hpp"
#include "../rank_cache.hpp"
#include "../ssd_prefix_cache.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ink {

namespace {

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

void drop_mmap_pages(const void* ptr, size_t len) {
    if (!ptr || len == 0) return;
    long ps = sysconf(_SC_PAGESIZE);
    size_t page_sz = ps > 0 ? (size_t)ps : 4096u;
    uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & ~(uintptr_t)(page_sz - 1u);
    uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + len + page_sz - 1u) & ~(uintptr_t)(page_sz - 1u);
    if (end > start) {
        ::madvise(reinterpret_cast<void*>(start), (size_t)(end - start), MADV_DONTNEED);
    }
}

uint64_t read_os_mem_available_bytes() noexcept {
#ifdef __linux__
    std::ifstream f("/proc/meminfo");
    if (!f) return 0u;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kb = 0;
            char unit[16] = {};
            if (std::sscanf(line.c_str(), "MemAvailable: %llu %15s", &kb, unit) == 2 &&
                std::strcmp(unit, "kB") == 0) {
                return static_cast<uint64_t>(kb) * 1024ull;
            }
            break;
        }
    }
#endif
    return 0u;
}

struct WireWeightMeta {
    uint32_t type = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t groups = 1;
    uint32_t group_stride_bytes = 0;
    uint64_t nbytes = 0;
};

struct WireConfigHeader {
    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
    int32_t num_hidden_layers = 0;
    int32_t encoder_layers = 0;
    int32_t num_attention_heads = 0;
    int32_t num_key_value_heads = 0;
    int32_t head_dim = 0;
    int32_t n_rot = 0;
    int32_t q_lora_rank = 0;
    int32_t o_group_count = 0;
    int32_t o_lora_rank = 0;
    int32_t sliding_window = 0;
    int32_t ffn_intermediate_size = 0;
    int32_t expert_intermediate_size = 0;
    int32_t n_routed_experts = 0;
    int32_t num_experts_per_tok = 0;
    int32_t n_shared_experts = 0;
    int32_t hc_mult = 0;
    int32_t hc_sinkhorn_iters = 0;
    float hc_eps = 0.0f;
    float rms_norm_eps = 0.0f;
    float rope_freq_base = 0.0f;
    float compress_rope_freq_base = 0.0f;
    float route_scale = 0.0f;
    int32_t expert_weights_norm = 0;
    float swiglu_clamp_exp = 0.0f;
    float swiglu_clamp_shexp = 0.0f;
    int32_t context_length = 0;
    int32_t index_topk = 0;
    int32_t index_head_count = 0;
    int32_t index_head_dim = 0;
    int32_t ple_ngram_size = 0;
    int32_t ple_heads_per_ngram = 0;
    int32_t ple_head_dim = 0;
    int32_t ple_n_heads = 0;
    int32_t max_slots = 1;
    int32_t max_seq_len = 32768;
    int32_t max_batch_tokens = 512;
    int32_t has_engram = 0;
    int32_t is_exl3 = 0;
    uint32_t n_compress = 0;
    uint32_t n_kv_src = 0;
    uint32_t n_topk_src = 0;
    uint32_t n_ple_layers = 0;
    float router_top_p = 1.0f;
    int32_t router_min_k = 0;
};

struct CudaWeightBuf {
    const uint8_t* ptr = nullptr;
    bool owned = false;
    GgmlType type = GgmlType::F32;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t groups = 1;
    uint32_t group_stride_bytes = 0;
    uint32_t e_start = 0;
    uint32_t e_count = 0;
    uint32_t exl3_bits = 0;
    bool exl3_n_major = false;
    const uint16_t* exl3_suh = nullptr;
    const uint16_t* exl3_svh = nullptr;
    const uint8_t* exl3_exp_bits_x2 = nullptr;
    const uint64_t* exl3_exp_offsets = nullptr;
    bool is_exl3() const { return exl3_bits > 0; }
    bool is_exl3_mixed() const { return exl3_exp_bits_x2 != nullptr && exl3_exp_offsets != nullptr; }
    size_t weight_nbytes() const {
        if (!ptr || rows == 0u || cols == 0u) return 0u;
        if (is_exl3()) return ((size_t)rows * (size_t)cols * (size_t)exl3_bits) / 16u;
        return (size_t)rows * ggml_row_nbytes(type, cols);
    }
};

struct CudaLayerWeights {
    float* attn_norm = nullptr;
    float* attn_sinks = nullptr;
    CudaWeightBuf wq_a;
    float* attn_q_a_norm = nullptr;
    CudaWeightBuf wq_b;
    CudaWeightBuf wkv;
    float* attn_kv_norm = nullptr;
    CudaWeightBuf wo_a;
    CudaWeightBuf wo_b;

    CudaWeightBuf hc_attn_fn;
    float* hc_attn_base = nullptr;
    float* hc_attn_scale = nullptr;
    CudaWeightBuf hc_ffn_fn;
    float* hc_ffn_base = nullptr;
    float* hc_ffn_scale = nullptr;

    CudaWeightBuf comp_wkv;
    CudaWeightBuf comp_wgate;
    float* comp_norm = nullptr;
    CudaWeightBuf idx_k;
    float* idx_k_norm = nullptr;
    CudaWeightBuf idx_q_b;
    CudaWeightBuf idx_proj;

    CudaWeightBuf engram_kv;
    float* engram_gate = nullptr;

    float* ffn_norm = nullptr;
    CudaWeightBuf router;
    float* router_bias = nullptr;
    float* router_bias_vl = nullptr;
    CudaWeightBuf ffn_gate_exps;
    CudaWeightBuf ffn_up_exps;
    CudaWeightBuf ffn_down_exps;
    CudaWeightBuf ffn_gate_exps_odd;
    CudaWeightBuf ffn_up_exps_odd;
    CudaWeightBuf ffn_down_exps_odd;
    CudaWeightBuf ffn_gate_shexp;
    CudaWeightBuf ffn_up_shexp;
    CudaWeightBuf ffn_down_shexp;
};

struct CudaLayerKv {
    uint8_t* kv_cache = nullptr;
    uint16_t* kv_cache_f16 = nullptr;
    float* kv_scales = nullptr;
    float* comp_raw_kv = nullptr;
    float* comp_raw_score = nullptr;
    uint8_t* comp_kv = nullptr;
    uint16_t* comp_kv_f16 = nullptr;
    float* comp_kv_scales = nullptr;
    uint16_t* comp_ik = nullptr;
    int32_t* topk_sel = nullptr;
};

struct CudaDsparkState {
    bool loaded = false;
    GgufFile gguf;
    int num_layers = 0;
    int hidden_size = 0;
    int n_heads = 0;
    int head_dim = 0;
    int n_rot = 0;
    int q_lora_rank = 0;
    int o_group_count = 0;
    int o_lora_rank = 0;
    int n_swa = 128;
    int n_experts = 128;
    int top_k = 3;
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    int block_size = 5;
    int mask_token_id = 128799;
    int markov_rank = 0;
    float rms_norm_eps = 1e-20f;
    float hc_eps = 1e-6f;
    float rope_freq_base = 10000.0f;
    float route_scale = 1.5f;
    float swiglu_clamp_exp = 10.0f;
    float swiglu_clamp_shexp = 10.0f;
    std::vector<int> target_layers;
    std::vector<int> layer_to_tap;

    CudaWeightBuf fc;
    float* enc_output_norm = nullptr;
    float* output_norm = nullptr;
    CudaWeightBuf markov_w1;
    CudaWeightBuf markov_w2;
    int8_t* markov_w2_i8 = nullptr;
    float* markov_w2_scale = nullptr;
    bool markov_tp = false;
    bool tp_sharded = false;
    uint32_t local_heads = 0;
    uint16_t* conf_w = nullptr;
    std::vector<CudaLayerWeights> layers;
    std::vector<float*> kv_rings;

    float* b_taps = nullptr;
    float* b_inp_g = nullptr;
    float* b_precommit_kv = nullptr;
    float* b_logits_blk = nullptr;
    float* b_markov_logits = nullptr;
    int32_t* b_markov_toks = nullptr;
    int32_t* b_markov_argmax = nullptr;
    float* b_conf_probs = nullptr;
    float* b_sib_probs = nullptr;
    uint8_t* draft_lm_q4 = nullptr;
    uint16_t* draft_lm_sc = nullptr;
    int32_t* b_draft_xh_i8 = nullptr;
    float* b_draft_xh_sc = nullptr;
    int32_t* b_draft_xh_sum = nullptr;
};

}

struct DeepSeekV41Model::Impl {
    cudaStream_t stream = nullptr;
    cudaStream_t shexp_stream = nullptr;
    cudaEvent_t ev_shexp_start = nullptr;
    cudaEvent_t ev_shexp_done = nullptr;
    cudaEvent_t ev_worker_h2d_done = nullptr;
    bool worker_h2d_pending = false;
    bool engram_tp = false;
    static constexpr uint32_t kMaxShexpOverlapT = 32u;
    static constexpr uint32_t kIdxScoreTile = 32u;
    static constexpr size_t kDefaultMaxBatchGraphs = 4u;
    static constexpr uint64_t kMinBatchGraphHeadroomBytes = 4ull * 1024ull * 1024ull * 1024ull;
    DsTpNcclComm comm;
    DsEpPlan ep_plan;
    bool has_engram = false;
    bool engram_in_main_gguf = false;
    bool is_exl3 = false;
    int lm_head_mode = 0;
    bool prefill_encoder_only = false;
    int prefill_suffix_origin = 0;
    int comp_stop_layer = -1;
    bool exact_suffix_enabled = true;
    int32_t* verify_out_ptr = nullptr;
    int32_t* d_tree_pos = nullptr;
    uint8_t* d_tree_mask = nullptr;
    int32_t* d_tree_parent = nullptr;
    int32_t* h_tree_pos_pin = nullptr;
    uint8_t* h_tree_mask_pin = nullptr;
    int32_t* h_tree_parent_pin = nullptr;
    bool active_tree = false;
    int active_tree_k_main = 0;
    int active_tree_sib_off[2] = {0, 0};
    int active_tree_sib_len[2] = {0, 0};
    int active_tree_sib_depth[2] = {0, 0};
    int32_t active_tree_pos[8] = {};
    uint8_t active_tree_mask[8] = {};
    int32_t active_tree_parent[8] = {};
    int32_t (*chained_next_sib_drafts_out)[3] = nullptr;
    float* chained_next_sib_probs_out = nullptr;
    struct BatchPrefillPlan {
        bool active = false;
        int n_reqs = 0;
        int32_t slots[16] = {};
        int32_t pos[16] = {};
        int32_t lens[16] = {};
        int32_t offs[16] = {};
        int32_t* out_tokens = nullptr;
    } batch_prefill;
    bool attn_tp = false;
    bool shexp_tp = false;
    bool lm_head_tp = false;
    uint32_t lm_head_local_v = 0;
    uint32_t local_heads = 0;
    uint32_t local_o_groups = 0;
    float* b_logits_local = nullptr;
    float* b_logits_ag = nullptr;
    float* b_lm_val_local = nullptr;
    float* b_lm_val_ag = nullptr;
    int32_t* b_lm_idx_local = nullptr;
    int32_t* b_lm_idx_ag = nullptr;
    std::vector<void*> owned_allocs;
    std::unordered_map<const void*, size_t> alloc_nbytes;
    std::vector<void*> registered_shards;
    std::vector<const uint8_t*> shard_dev_ptrs;
    uint8_t* d_xfer_stage = nullptr;
    size_t xfer_stage_bytes = 64ull * 1024ull * 1024ull;

    struct CudaVisionBlock {
        float* norm1_w = nullptr;
        bool split_qkv = false;
        CudaWeightBuf q_proj;
        CudaWeightBuf k_proj;
        CudaWeightBuf v_proj;
        float* q_bias = nullptr;
        float* k_bias = nullptr;
        float* v_bias = nullptr;
        CudaWeightBuf wqkv;
        float* wqkv_bias = nullptr;
        CudaWeightBuf wo;
        float* wo_bias = nullptr;
        float* norm2_w = nullptr;
        bool split_mlp = false;
        CudaWeightBuf gate_proj;
        CudaWeightBuf up_proj;
        CudaWeightBuf w1;
        CudaWeightBuf w2;
    };
    struct CudaVisionWeights {
        bool loaded = false;
        int num_layers = 0;
        int hidden_size = 1024;
        int num_heads = 16;
        int head_dim = 64;
        int inter_size = 2816;
        int patch_size = 14;
        int downsample_ratio = 3;
        float rope_theta = 10000.0f;
        int text_hidden = 5120;
        CudaWeightBuf patch_embed_w;
        float* patch_embed_b = nullptr;
        std::vector<CudaVisionBlock> blocks;
        float* norm_w = nullptr;
        CudaWeightBuf aligner_w1;
        float* aligner_b1 = nullptr;
        CudaWeightBuf aligner_w2;
        float* aligner_b2 = nullptr;
        float* image_start = nullptr;
        float* image_newline = nullptr;
        float* image_end = nullptr;
    } vision;
    struct SlotVisionState {
        uint16_t* d_embeds_bf16 = nullptr;
        int32_t* d_positions = nullptr;
        std::vector<int32_t> h_positions;
        int n_tokens = 0;
        int cap_tokens = 0;
        void release() {
            if (d_embeds_bf16) { cudaFree(d_embeds_bf16); d_embeds_bf16 = nullptr; }
            if (d_positions) { cudaFree(d_positions); d_positions = nullptr; }
            h_positions.clear();
            n_tokens = 0;
            cap_tokens = 0;
        }
    };
    std::vector<SlotVisionState> slot_vision;

    void clear_slot_vision_local(int slot_id) {
        if (slot_id >= 0 && (size_t)slot_id < slot_vision.size()) {
            slot_vision[(size_t)slot_id].n_tokens = 0;
            slot_vision[(size_t)slot_id].h_positions.clear();
        }
    }

    void set_slot_vision_local(int slot_id, const int32_t* h_positions, const uint16_t* h_or_d_embeds_bf16,
                               int n_toks, int text_D, bool embeds_on_device) {
        if (slot_id < 0 || (size_t)slot_id >= slot_vision.size()) {
            throw std::runtime_error("prepare_slot_vision: invalid slot_id");
        }
        auto& sv = slot_vision[(size_t)slot_id];
        if (n_toks <= 0) {
            sv.n_tokens = 0;
            sv.h_positions.clear();
            return;
        }
        if (n_toks > sv.cap_tokens) {
            sv.release();
            cuda_check(cudaMalloc(&sv.d_embeds_bf16, (size_t)n_toks * (size_t)text_D * sizeof(uint16_t)), "slot_vision_embeds");
            cuda_check(cudaMalloc(&sv.d_positions, (size_t)n_toks * sizeof(int32_t)), "slot_vision_pos");
            sv.cap_tokens = n_toks;
        }
        sv.h_positions.assign(h_positions, h_positions + n_toks);
        cuda_check(cudaMemcpyAsync(sv.d_positions, h_positions, (size_t)n_toks * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream), "slot_vision_pos_h2d");
        cuda_check(cudaMemcpyAsync(sv.d_embeds_bf16, h_or_d_embeds_bf16,
                                   (size_t)n_toks * (size_t)text_D * sizeof(uint16_t),
                                   embeds_on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, stream),
                   "slot_vision_embeds_copy");
        sv.n_tokens = n_toks;
    }

    bool prepare_chunk_image_mask(int slot_id, int start_pos, int T) {
        if (slot_id < 0 || (size_t)slot_id >= slot_vision.size() || T <= 0 || !b_image_mask) return false;
        const auto& sv = slot_vision[(size_t)slot_id];
        if (sv.n_tokens <= 0 || sv.h_positions.empty()) return false;
        std::vector<uint8_t> h_mask((size_t)T, 0u);
        bool any = false;
        for (int32_t p : sv.h_positions) {
            if (p >= start_pos && p < start_pos + T) {
                h_mask[(size_t)(p - start_pos)] = 1u;
                any = true;
            }
        }
        if (!any) return false;
        cuda_check(cudaMemcpyAsync(b_image_mask, h_mask.data(), (size_t)T * sizeof(uint8_t),
                                   cudaMemcpyHostToDevice, stream), "chunk_image_mask_h2d");
        return true;
    }

    void scatter_slot_vision(int slot_id, int start_pos, int T, int text_D) {
        if (slot_id < 0 || (size_t)slot_id >= slot_vision.size()) return;
        const auto& sv = slot_vision[(size_t)slot_id];
        if (sv.n_tokens <= 0 || !sv.d_embeds_bf16 || !sv.d_positions) return;
        cuda_ds_vision::ds_vision_scatter_bf16_to_f32_kernel<<<sv.n_tokens, 256, 0, stream>>>(
            b_hidden, sv.d_embeds_bf16, sv.d_positions, sv.n_tokens, start_pos, T, text_D);
    }

    void encode_vision_image(const PreprocessedImage& img, uint16_t* d_out_bf16) {
        if (!vision.loaded) throw std::runtime_error("DeepSeek vision encoder not loaded");
        const int n_vit_h = img.vit_grid_h > 0 ? img.vit_grid_h : (img.grid_h * vision.downsample_ratio);
        const int n_vit_w = img.vit_grid_w > 0 ? img.vit_grid_w : (img.grid_w * vision.downsample_ratio);
        const int n_llm_h = img.grid_h;
        const int n_llm_w = img.grid_w;
        const int S = n_vit_h * n_vit_w;
        const int M_llm = n_llm_h * n_llm_w;
        const int D = vision.hidden_size;
        const int inter = vision.inter_size;
        const int text_D = vision.text_hidden;
        const int r = vision.downsample_ratio;
        const int feat = 3 * vision.patch_size * vision.patch_size;
        const int unfold_dim = D * r * r;
        const size_t xh_elems = std::max<size_t>({
            (size_t)S * (size_t)D,
            (size_t)S * (size_t)inter,
            (size_t)M_llm * (size_t)unfold_dim,
            (size_t)M_llm * (size_t)text_D
        });

        struct TempBuf {
            float* ptr = nullptr;
            void alloc(size_t n) { cuda_check(cudaMalloc(&ptr, n * sizeof(float)), "ds_vision_tmp"); }
            ~TempBuf() { if (ptr) cudaFree(ptr); }
        };
        TempBuf d_patches, d_x, d_norm, d_q, d_k, d_v, d_qkv, d_attn, d_proj;
        TempBuf d_gate, d_up, d_w1, d_act, d_unfold, d_al1, d_al2, d_xh;
        d_patches.alloc((size_t)S * (size_t)feat);
        d_x.alloc((size_t)S * (size_t)D);
        d_norm.alloc((size_t)S * (size_t)D);
        d_q.alloc((size_t)S * (size_t)D);
        d_k.alloc((size_t)S * (size_t)D);
        d_v.alloc((size_t)S * (size_t)D);
        d_attn.alloc((size_t)S * (size_t)D);
        d_proj.alloc((size_t)S * (size_t)D);
        d_gate.alloc((size_t)S * (size_t)inter);
        d_up.alloc((size_t)S * (size_t)inter);
        d_act.alloc((size_t)S * (size_t)inter);
        d_unfold.alloc((size_t)M_llm * (size_t)unfold_dim);
        d_al1.alloc((size_t)M_llm * (size_t)text_D);
        d_al2.alloc((size_t)M_llm * (size_t)text_D);
        d_xh.alloc(xh_elems);

        bool need_qkv = false, need_w1 = false;
        for (const auto& blk : vision.blocks) {
            if (!blk.split_qkv) need_qkv = true;
            if (!blk.split_mlp) need_w1 = true;
        }
        if (need_qkv) d_qkv.alloc((size_t)S * (size_t)(3 * D));
        if (need_w1) d_w1.alloc((size_t)S * (size_t)(2 * inter));

        auto vis_linear = [&](const CudaWeightBuf& w, const float* x, float* y, uint32_t M) {
            if (w.is_exl3()) {
                cuda_exl3::launch_exl3_gemv(x, w.ptr, w.exl3_suh, w.exl3_svh, d_xh.ptr, y,
                                            M, w.rows, w.cols, w.exl3_bits, stream, w.exl3_n_major);
            } else {
                run_linear(w, x, y, M);
            }
        };
        auto add_bias = [&](float* x, const float* b, int M, int N) {
            if (!b) return;
            int64_t total = (int64_t)M * N;
            int blocks = (int)((total + 255) / 256);
            cuda_ds_vision::ds_vision_add_bias_kernel<<<blocks, 256, 0, stream>>>(x, b, M, N);
        };

        cuda_check(cudaMemcpyAsync(d_patches.ptr, img.patches_f32.data(),
                                   (size_t)S * (size_t)feat * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "ds_vision_patches_h2d");
        vis_linear(vision.patch_embed_w, d_patches.ptr, d_x.ptr, (uint32_t)S);
        add_bias(d_x.ptr, vision.patch_embed_b, S, D);

        const int sd_blocks = (int)(((int64_t)S * D + 255) / 256);
        const int si_blocks = (int)(((int64_t)S * inter + 255) / 256);
        for (int i = 0; i < vision.num_layers; ++i) {
            const auto& blk = vision.blocks[(size_t)i];
            cuda_ds_vision::ds_vision_rmsnorm_kernel<<<S, 256, 0, stream>>>(
                d_x.ptr, blk.norm1_w, d_norm.ptr, S, D, 1e-6f);
            if (blk.split_qkv) {
                vis_linear(blk.q_proj, d_norm.ptr, d_q.ptr, (uint32_t)S);
                vis_linear(blk.k_proj, d_norm.ptr, d_k.ptr, (uint32_t)S);
                vis_linear(blk.v_proj, d_norm.ptr, d_v.ptr, (uint32_t)S);
                add_bias(d_q.ptr, blk.q_bias, S, D);
                add_bias(d_k.ptr, blk.k_bias, S, D);
                add_bias(d_v.ptr, blk.v_bias, S, D);
            } else {
                vis_linear(blk.wqkv, d_norm.ptr, d_qkv.ptr, (uint32_t)S);
                cuda_ds_vision::ds_vision_split_qkv_add_bias_kernel<<<sd_blocks, 256, 0, stream>>>(
                    d_qkv.ptr, blk.wqkv_bias, d_q.ptr, d_k.ptr, d_v.ptr, S, D);
            }
            cuda_ds_vision::ds_vision_2d_rope_kernel<<<dim3(vision.num_heads, S), vision.head_dim >> 1, 0, stream>>>(
                d_q.ptr, d_k.ptr, n_vit_h, n_vit_w, vision.num_heads, vision.head_dim, vision.rope_theta);
            if (vision.head_dim == 64) {
                const int q_tiles = (S + 63) / 64;
                cuda_ds_vision::ds_vision_bidir_attn_tiled_kernel<<<dim3(vision.num_heads, q_tiles), 256, 0, stream>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_attn.ptr, S, vision.num_heads, vision.head_dim);
            } else {
                cuda_ds_vision::ds_vision_bidir_attn_kernel<<<dim3(vision.num_heads, S), vision.head_dim, 0, stream>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_attn.ptr, S, vision.num_heads, vision.head_dim);
            }
            vis_linear(blk.wo, d_attn.ptr, d_proj.ptr, (uint32_t)S);
            cuda_ds_vision::ds_vision_add_bias_residual_kernel<<<sd_blocks, 256, 0, stream>>>(
                d_x.ptr, d_proj.ptr, blk.wo_bias, S, D);

            cuda_ds_vision::ds_vision_rmsnorm_kernel<<<S, 256, 0, stream>>>(
                d_x.ptr, blk.norm2_w, d_norm.ptr, S, D, 1e-6f);
            if (blk.split_mlp) {
                vis_linear(blk.gate_proj, d_norm.ptr, d_gate.ptr, (uint32_t)S);
                vis_linear(blk.up_proj, d_norm.ptr, d_up.ptr, (uint32_t)S);
                cuda_ds_vision::ds_vision_swiglu_kernel<<<si_blocks, 256, 0, stream>>>(
                    d_gate.ptr, d_up.ptr, d_act.ptr, (int64_t)S * inter);
            } else {
                vis_linear(blk.w1, d_norm.ptr, d_w1.ptr, (uint32_t)S);
                cuda_ds_vision::ds_vision_fused_swiglu_kernel<<<si_blocks, 256, 0, stream>>>(
                    d_w1.ptr, d_act.ptr, S, inter);
            }
            vis_linear(blk.w2, d_act.ptr, d_proj.ptr, (uint32_t)S);
            cuda_ds_vision::ds_vision_add_bias_residual_kernel<<<sd_blocks, 256, 0, stream>>>(
                d_x.ptr, d_proj.ptr, nullptr, S, D);
        }

        cuda_ds_vision::ds_vision_rmsnorm_kernel<<<S, 256, 0, stream>>>(
            d_x.ptr, vision.norm_w, d_norm.ptr, S, D, 1e-6f);
        cuda_ds_vision::ds_vision_aligner_unfold_kernel<<<M_llm, 256, 0, stream>>>(
            d_norm.ptr, d_unfold.ptr, n_vit_h, n_vit_w, n_llm_h, n_llm_w, r, D);
        vis_linear(vision.aligner_w1, d_unfold.ptr, d_al1.ptr, (uint32_t)M_llm);
        int al_blocks = (int)(((int64_t)M_llm * text_D + 255) / 256);
        cuda_ds_vision::ds_vision_bias_gelu_kernel<<<al_blocks, 256, 0, stream>>>(
            d_al1.ptr, vision.aligner_b1, M_llm, text_D);
        vis_linear(vision.aligner_w2, d_al1.ptr, d_al2.ptr, (uint32_t)M_llm);
        add_bias(d_al2.ptr, vision.aligner_b2, M_llm, text_D);

        int span_rows = deepseek_num_image_tokens(n_llm_h, n_llm_w);
        cuda_ds_vision::ds_vision_assemble_span_bf16_kernel<<<span_rows, 256, 0, stream>>>(
            d_al2.ptr, vision.image_start, vision.image_newline, vision.image_end,
            d_out_bf16, n_llm_h, n_llm_w, text_D);
        cuda_check(cudaStreamSynchronize(stream), "ds_vision_encode_sync");
    }

    CudaWeightBuf lm_head;
    float* output_norm = nullptr;
    std::vector<CudaLayerWeights> layers;
    std::vector<CudaLayerKv> kv_caches;
    size_t kv_ring_cap = 0;
    size_t comp_raw_cap = 0;
    bool csa2_paged = false;
    int csa2_pool_blocks = 0;
    int csa2_max_blocks_per_slot = 0;
    int32_t* d_comp_block_table = nullptr;
    std::vector<std::vector<int32_t>> h_comp_block_tables;
    std::vector<int> h_slot_last_pos;
    int num_swa_snaps = 0;
    int swa_snap_rows = 0;
    std::vector<int> h_snap_pos;
    std::vector<std::vector<int32_t>> h_snap_tok_history;
    uint8_t* d_swa_snap_kv = nullptr;
    float* d_swa_snap_scales = nullptr;
    uint16_t* d_swa_snap_kv_f16 = nullptr;
    bool is_unified_memory = false;
    bool cold_uva_zerocopy = false;
    uint64_t model_fingerprint = 0;
    double model_load_s = 0.0;
    std::string gpu_name;
    double vram_total_mib = 0.0;
    std::vector<std::vector<int32_t>> slot_tok_history;
    CudaDsparkState dspark;

    uint16_t* b_streams_a = nullptr;
    uint16_t* b_streams_b = nullptr;
    float* b_flat_norm = nullptr;
    float* b_hc_raw = nullptr;
    float* b_hc_pre_a = nullptr;
    float* b_hc_pre_b = nullptr;
    float* b_hc_post = nullptr;
    float* b_hc_comb = nullptr;

    float* b_hidden = nullptr;
    float* b_norm = nullptr;
    float* b_qr = nullptr;
    float* b_qr_norm = nullptr;
    float* b_q = nullptr;
    size_t b_q_bytes = 0u;
    float* b_kv = nullptr;
    float* b_kv_norm = nullptr;
    float* b_attn_out = nullptr;
    float* b_oa = nullptr;
    float* b_sub_out = nullptr;

    float* b_comp_tmp_kv = nullptr;
    float* b_comp_tmp_score = nullptr;
    float* b_idx_k_tmp = nullptr;
    float* b_idx_q = nullptr;
    float* b_idx_w = nullptr;
    float* b_idx_scores = nullptr;

    std::vector<float*> b_engram_rows;
    float* b_engram_kv = nullptr;

    float* b_router_logits = nullptr;
    int32_t* b_topk_ids = nullptr;
    float* b_topk_w = nullptr;
    float* b_ffn_gate = nullptr;
    float* b_ffn_up = nullptr;
    float* b_ffn_act = nullptr;
    float* b_shexp_xh = nullptr;
    uint32_t shexp_inter_cap = 0u;
    ExpertPoolClient* expert_pool = nullptr;
    int expert_pool_deadline_ms = kExpertPoolDefaultDeadlineMs;
    std::mutex expert_pool_eval_mu;
    std::vector<float> h_pool_f32;
    std::vector<uint16_t> h_pool_act_in;
    std::vector<int32_t> h_pool_ids;
    std::vector<float> h_pool_wts;
    std::vector<uint16_t> h_pool_out;

    static inline uint16_t ds_f32_to_bf16(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    }

    static inline float ds_bf16_to_f32(uint16_t h) {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    static constexpr uint32_t kPrecommitCap = 24u;
    int dspark_precommitted_pos = -1;
    int dspark_precommitted_T = 0;
    int dspark_precommitted_slot = -1;
    int dspark_batch_precommitted_B = 0;
    int32_t dspark_batch_precommitted_slots[24] = {};
    int32_t dspark_batch_precommitted_pos[24] = {};

    struct DsparkCalib {
        static constexpr int kMaxPos = 8;
        static constexpr int kMaxSlots = 8;
        static constexpr int kRateWin = 16;
        double kept[kMaxPos] = {};
        double prob[kMaxPos] = {};
        float last_probs[kMaxSlots][kMaxPos] = {};
        double rate_toks[kMaxSlots][kRateWin] = {};
        double rate_ms[kMaxSlots][kRateWin] = {};
        int rate_len[kMaxSlots] = {};
        int rate_head[kMaxSlots] = {};
        AdaptiveKLatencyTracker latency_ewma{AdaptiveKLatencyTracker::kDefaultAlpha};

        void reset_slot(int slot_id) {
            if (slot_id >= 0 && slot_id < kMaxSlots) {
                rate_len[slot_id] = 0;
                rate_head[slot_id] = 0;
            }
        }
        float calibrate(int j, float raw_p) const {
            int idx = std::clamp(j, 0, kMaxPos - 1);
            double factor = std::clamp((kept[idx] + 2.0) / (prob[idx] + 2.0), 0.2, 3.0);
            double q = std::max((double)raw_p, 0.0) * factor;
            return (float)std::min(q, 0.995);
        }
        void record(const float* p, int drafted, int accepted, int slot_id, double round_ms) {
            int keep = accepted + 1;
            int n = std::min(drafted, kMaxPos);
            if (p != nullptr) {
                for (int j = 0; j < n && j < keep; ++j) {
                    kept[j] = kept[j] * 0.97 + ((j + 1 < keep) ? 1.0 : 0.0);
                    prob[j] = prob[j] * 0.97 + std::max((double)p[j], 0.0);
                }
            }
            if (slot_id >= 0 && slot_id < kMaxSlots) {
                int pos = (rate_head[slot_id] + rate_len[slot_id]) % kRateWin;
                rate_toks[slot_id][pos] = (double)keep;
                rate_ms[slot_id][pos] = round_ms;
                if (rate_len[slot_id] < kRateWin) {
                    rate_len[slot_id]++;
                } else {
                    rate_head[slot_id] = (rate_head[slot_id] + 1) % kRateWin;
                }
            }
        }
        bool slot_rate(int slot_id, double& out_rate) const {
            if (slot_id < 0 || slot_id >= kMaxSlots || rate_len[slot_id] < 2) return false;
            double st = 0.0, sm = 0.0;
            for (int i = 0; i < rate_len[slot_id]; ++i) {
                int pos = (rate_head[slot_id] + i) % kRateWin;
                st += rate_toks[slot_id][pos];
                sm += rate_ms[slot_id][pos];
            }
            if (sm <= 0.0) return false;
            out_rate = st / sm;
            return true;
        }
    } dspark_cal;
    float* b_shexp_gate = nullptr;
    float* b_shexp_up = nullptr;
    float* b_shexp_act = nullptr;
    float* b_mqa_split_out = nullptr;
    float* b_mqa_split_ml = nullptr;
    float* b_logits = nullptr;
    int32_t* b_argmax = nullptr;
    float* b_dummy_bias = nullptr;
    uint8_t* b_image_mask = nullptr;
    float* b_exl3_xh = nullptr;
    int32_t* b_batch_slots = nullptr;
    int32_t* b_batch_pos = nullptr;
    uint8_t* b_batch_row_active = nullptr;
    int batch_active_rows = 0;
    int32_t* b_commit_meta = nullptr;
    float* b_batch_logits = nullptr;
    bool dspark_sampled_logits_only = false;
    SampledRowSummary* d_sampled_sums = nullptr;
    SampledCand* d_sampled_cands = nullptr;
    SampledRowSummary* d_sampled_sums_ag = nullptr;
    SampledCand* d_sampled_cands_ag = nullptr;
    SampledRowSummary* h_sampled_sums_pin = nullptr;
    SampledCand* h_sampled_cands_pin = nullptr;
    std::vector<float> h_sampled_logits_fallback;
    int32_t* d_pos_slot = nullptr;
    float* b_comp_new_kv = nullptr;
    float* b_comp_new_ik = nullptr;
    uint16_t* b_ar_bf16 = nullptr;
    void check_rdma_ok() const {
#ifdef WARPGRID_USE_IBVERBS
        if (comm.rdma.active() && comm.rdma.faulted()) {
            throw std::runtime_error("Direct ibverbs RDMA AllReduce transport fault");
        }
#endif
    }
    bool use_nccl_bf16_allreduce(size_t elems) const {
        if (comm.tp_size <= 1 || elems == 0) return false;
#ifdef WARPGRID_USE_IBVERBS
        if (comm.rdma.active() && elems <= (size_t)comm.rdma.max_elems()) return false;
#endif
        return true;
    }
    void allreduce_sub_out(size_t elems) {
        if (comm.tp_size <= 1 || elems == 0) return;
#ifdef WARPGRID_USE_IBVERBS
        if (comm.rdma.active() && elems <= (size_t)comm.rdma.max_elems()) {
            check_rdma_ok();
            cuda_gguf::launch_rdma_pack_bf16_signal(
                b_sub_out, comm.rdma.send_dev(), (uint32_t)elems,
                DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(), comm.rdma.ctrl_doorbell_dev(), stream);
            cuda_gguf::launch_rdma_wait_add_bf16(
                comm.rdma.send_dev(), comm.rdma.recv_dev(), b_sub_out, (uint32_t)elems,
                DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                comm.rdma.seq_dev(), comm.rdma.ctrl_done_dev(), comm.rdma.ctrl_abort_dev(), stream);
            return;
        }
#endif
        cuda_gguf::launch_f32_to_bf16(b_sub_out, b_ar_bf16, elems, stream);
        comm.allreduce_sum_bf16(b_ar_bf16, elems, stream);
        cuda_gguf::launch_bf16_to_f32(b_ar_bf16, b_sub_out, elems, stream);
    }
    void allreduce_sub_out_hc_post(bool do_ar, uint16_t* sa, uint16_t* sb, float* inv_out,
                                   uint32_t T, uint32_t D, uint32_t hc, float eps) {
        size_t elems = (size_t)T * D;
#ifdef WARPGRID_USE_IBVERBS
        if (do_ar && comm.tp_size > 1 && elems > 0u && comm.rdma.active() && elems <= (size_t)comm.rdma.max_elems()) {
            check_rdma_ok();
            cuda_gguf::launch_rdma_pack_bf16_signal(
                b_sub_out, comm.rdma.send_dev(), (uint32_t)elems,
                DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(), comm.rdma.ctrl_doorbell_dev(), stream);
            cuda_gguf::launch_rdma_wait_add_hc_post_bf16(
                comm.rdma.send_dev(), comm.rdma.recv_dev(), sa, b_hc_post, b_hc_comb,
                sb, inv_out, T, D, hc, eps,
                DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                comm.rdma.seq_dev(), comm.rdma.ctrl_done_dev(), comm.rdma.ctrl_abort_dev(), stream);
            return;
        }
#endif
        if (do_ar && comm.tp_size > 1) allreduce_sub_out(elems);
        if (inv_out != nullptr) {
            cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
                b_sub_out, sa, b_hc_post, b_hc_comb, sb, inv_out, T, D, hc, eps, stream);
        } else {
            cuda_gguf::launch_hc_post(b_sub_out, sa, b_hc_post, b_hc_comb, sb, T, D, hc, stream);
        }
    }
    void run_wo_b_allreduce_hc_post(const CudaLayerWeights& lw, const float* x_oa,
                                    uint16_t* sa, uint16_t* sb, float* inv_out,
                                    uint32_t T, uint32_t D, uint32_t hc, float eps,
                                    bool x_is_xh_f16 = false) {
        size_t elems = (size_t)T * D;
#ifdef WARPGRID_USE_IBVERBS
        if (attn_tp && comm.tp_size > 1 && elems > 0u && comm.rdma.active() &&
            elems <= (size_t)comm.rdma.max_elems() && lw.wo_b.is_exl3() && lw.wo_b.rows == D) {
            check_rdma_ok();
            if (cuda_exl3::launch_exl3_gemv_to_rdma_bf16_signal(
                    x_oa, lw.wo_b.ptr, lw.wo_b.exl3_suh, lw.wo_b.exl3_svh, b_exl3_xh,
                    comm.rdma.send_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(), comm.rdma.ctrl_doorbell_dev(),
                    T, lw.wo_b.rows, lw.wo_b.cols, lw.wo_b.exl3_bits, stream, lw.wo_b.exl3_n_major, x_is_xh_f16)) {
                bool pf_f = prefetch_rdma_bubble_start(
                    lw.router, 4u << 20, lw.ffn_gate_shexp, 4u << 20, lw.ffn_up_shexp, 4u << 20);
                cuda_gguf::launch_rdma_wait_add_hc_post_bf16(
                    comm.rdma.send_dev(), comm.rdma.recv_dev(), sa, b_hc_post, b_hc_comb,
                    sb, inv_out, T, D, hc, eps,
                    DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    comm.rdma.seq_dev(), comm.rdma.ctrl_done_dev(), comm.rdma.ctrl_abort_dev(), stream);
                if (pf_f) prefetch_rdma_bubble_join();
                return;
            }
        }
#endif
        if (x_is_xh_f16 && lw.wo_b.is_exl3() && T >= 2u) {
            cuda_exl3::launch_exl3_gemv_from_xh_f16(
                reinterpret_cast<const uint16_t*>(x_oa), lw.wo_b.ptr, lw.wo_b.exl3_svh, b_sub_out,
                T, lw.wo_b.rows, lw.wo_b.cols, lw.wo_b.exl3_bits, stream, lw.wo_b.exl3_n_major);
        } else {
            run_linear(lw.wo_b, x_oa, b_sub_out, T);
        }
        bool pf_f = attn_tp && prefetch_rdma_bubble_start(
            lw.router, 4u << 20, lw.ffn_gate_shexp, 4u << 20, lw.ffn_up_shexp, 4u << 20);
        allreduce_sub_out_hc_post(attn_tp, sa, sb, inv_out, T, D, hc, eps);
        if (pf_f) prefetch_rdma_bubble_join();
    }
    static constexpr uint32_t kMaxEngramChunkT = 2048u;

    void run_engram_kv(const CudaWeightBuf& w, const float* x_full, uint32_t T) {
        if (engram_tp && comm.tp_size > 1) {
            uint32_t local_K = w.cols;
            uint32_t full_K = local_K * (uint32_t)comm.tp_size;
            uint32_t col_off = (uint32_t)comm.tp_rank * local_K;
            cuda_gguf::launch_slice_cols_f32(x_full, b_norm, T, full_K, local_K, col_off, stream);
            run_linear(w, b_norm, b_engram_kv, T);
            size_t elems = (size_t)T * (size_t)w.rows;
#ifdef WARPGRID_USE_IBVERBS
            if (elems > 0u && comm.rdma.active() && elems <= (size_t)comm.rdma.max_elems()) {
                check_rdma_ok();
                cuda_gguf::launch_rdma_pack_bf16_signal(
                    b_engram_kv, comm.rdma.send_dev(), (uint32_t)elems,
                    DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(), comm.rdma.ctrl_doorbell_dev(), stream);
                cuda_gguf::launch_rdma_wait_add_bf16(
                    comm.rdma.send_dev(), comm.rdma.recv_dev(), b_engram_kv, (uint32_t)elems,
                    DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    comm.rdma.seq_dev(), comm.rdma.ctrl_done_dev(), comm.rdma.ctrl_abort_dev(), stream);
                return;
            }
#endif
            if (b_q != nullptr && (size_t)T * (size_t)local_heads * 512u * 2u >= elems) {
                uint16_t* bf16_tmp = reinterpret_cast<uint16_t*>(b_q);
                cuda_gguf::launch_f32_to_bf16(b_engram_kv, bf16_tmp, elems, stream);
                comm.allreduce_sum_bf16(bf16_tmp, elems, stream);
                cuda_gguf::launch_bf16_to_f32(bf16_tmp, b_engram_kv, elems, stream);
            } else {
                comm.allreduce_sum_f32(b_engram_kv, elems, stream);
            }
            return;
        }
        run_linear(w, x_full, b_engram_kv, T);
    }

    void run_engram_apply_chunked(const CudaWeightBuf& w, const float* x_full, uint16_t* streams_bf16,
                                  const float* gate, uint32_t T, uint32_t D, uint32_t hc, float eps, size_t ple_dim) {
        for (uint32_t off = 0u; off < T; off += kMaxEngramChunkT) {
            uint32_t tc = std::min<uint32_t>(kMaxEngramChunkT, T - off);
            run_engram_kv(w, x_full + (size_t)off * ple_dim, tc);
            cuda_gguf::launch_engram_apply(streams_bf16 + (size_t)off * (size_t)hc * (size_t)D,
                                           b_engram_kv, gate, tc, D, hc, eps, stream);
        }
    }
    void bcast_f32_fast(float* buf, size_t elems) {
        if (comm.tp_size <= 1 || elems == 0) return;
#ifdef WARPGRID_USE_IBVERBS
        if (comm.rdma.active() && elems * 2u <= (size_t)comm.rdma.max_elems()) {
            check_rdma_ok();
            if (comm.tp_rank == 0) {
                cuda_gguf::launch_rdma_bcast_send_f32(
                    buf, (uint32_t)elems, nullptr, 0u, nullptr, 0u,
                    comm.rdma.send_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                    comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                    comm.rdma.ctrl_abort_dev(), stream);
            } else {
                cuda_gguf::launch_rdma_bcast_recv_f32(
                    buf, (uint32_t)elems, nullptr, 0u, nullptr, 0u,
                    comm.rdma.recv_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                    comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                    comm.rdma.ctrl_abort_dev(), stream);
            }
            return;
        }
#endif
        comm.broadcast_f32(buf, elems, 0, stream);
    }
    struct SegGraph {
        cudaGraphExec_t seg[kDsColdMoeMaxGraphSegs] = {};
        DsColdMoeGraphSegPlan plan{};
        int n_segs = 0;
        void destroy() {
            for (int i = 0; i < kDsColdMoeMaxGraphSegs; ++i) {
                if (seg[i]) { cudaGraphExecDestroy(seg[i]); seg[i] = nullptr; }
            }
            plan = {};
            n_segs = 0;
        }
    };
    int cold_moe_seg_layers = kDsColdMoeDefaultSegLayers;
    bool cold_moe_early_abort = false;
    int cold_moe_max_resumes = 1;
    bool cold_moe_single_slot_resume = false;
    static int cold_moe_seg_layers_from_env() {
        const char* e = std::getenv("WARPGRID_COLD_MOE_SEG_LAYERS");
        if (!e || !*e) return kDsColdMoeDefaultSegLayers;
        int n = std::atoi(e);
        return (n >= 1 && n <= 40) ? n : kDsColdMoeDefaultSegLayers;
    }
    static bool cold_moe_early_abort_from_env() {
        const char* e = std::getenv("WARPGRID_COLD_MOE_EARLY_ABORT");
        if (!e || !*e) return false;
        return std::atoi(e) != 0;
    }
    static int cold_moe_max_resumes_from_env() {
        const char* e = std::getenv("WARPGRID_COLD_MOE_MAX_RESUMES");
        if (!e || !*e) return 1;
        int n = std::atoi(e);
        return (n >= -1 && n <= kDsColdMoeMaxGraphSegs) ? n : 1;
    }
    static bool cold_moe_single_slot_resume_from_env() {
        const char* e = std::getenv("WARPGRID_COLD_MOE_SINGLE_SLOT_RESUME");
        if (!e || !*e) return false;
        return std::atoi(e) != 0;
    }
    std::unordered_map<uint32_t, SegGraph> fwd_graphs;
    std::unordered_map<uint32_t, bool> fwd_graph_warmed;
    std::unordered_map<int, SegGraph> batch_graphs;
    std::unordered_map<int, bool> batch_graph_warmed;
    std::unordered_map<int, cudaGraphExec_t> draft_graphs;
    std::unordered_map<int, bool> draft_graph_warmed;
    std::unordered_map<uint32_t, cudaGraphExec_t> draft_batch_graphs;
    std::unordered_map<uint32_t, bool> draft_batch_graph_warmed;
    std::unordered_map<uint32_t, cudaGraphExec_t> markov_graphs;
    std::unordered_map<uint32_t, bool> markov_graph_warmed;
    bool graphs_disabled = false;
    bool peer_disconnected = false;

    void sync_streams() {
        if (stream) cudaStreamSynchronize(stream);
        if (shexp_stream) cudaStreamSynchronize(shexp_stream);
        if (cold_h2d_stream) cudaStreamSynchronize(cold_h2d_stream);
    }

    void destroy_cuda_graphs() {
        for (auto& kv : fwd_graphs) {
            kv.second.destroy();
        }
        fwd_graphs.clear();
        for (auto& kv : batch_graphs) {
            kv.second.destroy();
        }
        batch_graphs.clear();
        for (auto& kv : draft_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        draft_graphs.clear();
        for (auto& kv : draft_batch_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        draft_batch_graphs.clear();
        for (auto& kv : markov_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        markov_graphs.clear();
    }

    struct CudaStageProf {
        double mhc_ms = 0, attn_proj_ms = 0, indexer_ms = 0, attn_mqa_ms = 0;
        double wo_ms = 0, shexp_ms = 0, moe_ms = 0, nccl_ms = 0, lm_head_ms = 0;
        int steps = 0;
        void reset() { mhc_ms = attn_proj_ms = indexer_ms = attn_mqa_ms = wo_ms = shexp_ms = moe_ms = nccl_ms = lm_head_ms = 0; steps = 0; }
    } prof;

    std::vector<float> h_hidden;
    std::vector<float> h_engram_tmp;
    std::vector<float> h_engram_tmp_async;
    std::vector<uint16_t> h_embed_bf16;
    uint16_t* d_embed_bf16 = nullptr;
    int32_t* d_embed_toks = nullptr;
    int32_t* d_verify_in = nullptr;
    int32_t* d_verify_emitted = nullptr;
    int32_t* h_embed_toks_pin = nullptr;
    int32_t* h_verify_in_pin = nullptr;
    int32_t* h_verify_out_pin = nullptr;
    float* h_conf_probs_pin = nullptr;
    bool batch_chained_active = false;
    int chained_draft_B = 0;
    int32_t* chained_next_drafts_out = nullptr;
    float* chained_next_probs_out = nullptr;
    DsparkTopKShardRow* d_topk_local = nullptr;
    DsparkTopKShardRow* d_topk_ag = nullptr;
    DsparkDist* d_draft_q = nullptr;
    DsparkChainedSampledResult* d_sampled_chain_res = nullptr;
    DsparkChainedSampledResult* h_sampled_chain_res_pin = nullptr;
    DsparkDist* h_init_q_pin = nullptr;
    bool d_draft_q_valid = false;
    int d_draft_q_slot = -1;
    int d_draft_q_count = 0;
    bool chained_sampled_active = false;
    float chained_sampled_temp = 0.0f;
    float chained_sampled_top_p = 1.0f;
    int chained_sampled_top_k = 0;
    uint64_t chained_sampled_seed = 0;
    bool chained_sampled_has_init_q = false;
    SpecVerifyResult* chained_sampled_verify_out = nullptr;
    int32_t* chained_sampled_next_drafts_out = nullptr;
    bool workers_local_embed = false;
    int32_t* h_pos_slot_pin = nullptr;
    int32_t* h_batch_slots_pin = nullptr;
    int32_t* h_batch_pos_pin = nullptr;
    uint8_t* h_batch_row_active_pin = nullptr;
    int32_t* h_commit_meta_pin = nullptr;
    int32_t* h_markov_pin = nullptr;
    float* h_hidden_pin = nullptr;

    // Cold-MoE NVMe offload state (DeepSeek EXL3)
    static constexpr uint32_t kColdMoeStageSlots = 16u;
    static constexpr int kColdMoeNumBanks = 2;
    DsColdMoePlan cold_moe_plan;
    DsColdMoeStoreReader cold_moe_reader;
    CacheReclaimer cache_reclaimer;
    std::string resolved_moe_nvme_dir;
    CacheStorageMetrics cached_cache_storage_metrics;
    std::unique_ptr<AsyncBlockReader> cold_io_reader;
    DsColdVramCache cold_vram_cache;
    std::string cold_moe_export_path;
    int cold_moe_num_layers = 0;
    int cold_moe_n_experts = 0;
    uint64_t cold_moe_graph_replays = 0;
    uint64_t cold_moe_replays_suppressed = 0;
    uint64_t cold_moe_graph_segments_resumed = 0;
    uint64_t cold_moe_graph_replay_layers = 0;
    uint64_t cold_moe_dyn_vram_hits = 0;
    uint64_t cold_moe_vram_promotions = 0;
    uint64_t cold_moe_expert_fetches = 0;
    uint64_t cold_moe_read_bytes = 0;
    uint64_t cold_moe_profile_steps = 0;
    static constexpr uint64_t kColdMoeProfileFlushInterval = 256ull;
    int32_t* d_cold_expert_to_hot = nullptr;
    int32_t* h_cold_expert_to_slot_pin = nullptr;
    size_t cold_expert_to_slot_len = 0;
    int32_t* b_topk_ids_hot = nullptr;
    int32_t* b_topk_ids_dyn = nullptr;
    // [0] = graph-wide sticky cold miss flag; [1] = per-layer eager cold miss flag;
    // [2] = graph-wide dynamic VRAM cache hit counter; [3] = eager dynamic VRAM cache hit counter.
    uint32_t* d_cold_miss_flag = nullptr;
    uint32_t* h_cold_miss_pin = nullptr;
    float* b_cold_hidden_bak = nullptr;
    uint16_t* b_cold_sa_ckpt = nullptr;
    float* b_cold_pre_ckpt = nullptr;
    uint32_t* b_cold_hits_ckpt = nullptr;
    uint32_t* h_cold_hits_ckpt_pin = nullptr;
    uint32_t cold_ckpt_count = 0u;
    size_t cold_ckpt_max_rows = 0u;
    size_t cold_ckpt_sa_stride = 0u;
    size_t cold_ckpt_pre_stride = 0u;
    uint64_t* d_expert_hit_counts = nullptr;
    uint64_t* d_expert_hit_counts_bak = nullptr;

    // 2-bank double-buffered async H2D staging (graceful 1-bank fallback under tight VRAM).
    struct ColdStageBank {
        uint8_t* gate_t = nullptr;
        uint16_t* gate_suh = nullptr;
        uint16_t* gate_svh = nullptr;
        uint8_t* up_t = nullptr;
        uint16_t* up_suh = nullptr;
        uint16_t* up_svh = nullptr;
        uint8_t* down_t = nullptr;
        uint16_t* down_suh = nullptr;
        uint16_t* down_svh = nullptr;
        int32_t* topk_ids = nullptr;
    };
    ColdStageBank cold_banks[kColdMoeNumBanks]{};
    int cold_num_banks = 0;
    int cold_bank_cursor = 0;
    bool cold_bank_h2d_in_flight[kColdMoeNumBanks] = {false, false};
    bool cold_bank_compute_in_flight[kColdMoeNumBanks] = {false, false};
    cudaStream_t cold_h2d_stream = nullptr;
    cudaEvent_t ev_cold_h2d_done[kColdMoeNumBanks] = {nullptr, nullptr};
    cudaEvent_t ev_cold_compute_done[kColdMoeNumBanks] = {nullptr, nullptr};
    AlignedPinnedBuffer h_cold_stage_pin[kColdMoeNumBanks];
    int32_t* h_cold_topk_pin[kColdMoeNumBanks] = {nullptr, nullptr};
    int32_t* d_cold_topk_pin[kColdMoeNumBanks] = {nullptr, nullptr};
    size_t cold_topk_pin_cap = 0;
    size_t cold_stage_gate_t_stride = 0;
    size_t cold_stage_up_t_stride = 0;
    size_t cold_stage_down_t_stride = 0;
    size_t cold_stage_inter_cap = 0;
    size_t cold_stage_hidden_cap = 0;
    size_t cold_stage_rec_stride = 0;

    // Dynamic VRAM cold-expert cache pool (CUDA Graph-resident; addresses stay fixed across launches).
    bool cold_cache_parity = false;
    bool cold_cache_dims_uniform = false;
    bool cold_cache_saw_exl3 = false;
    size_t cold_cache_slot_stride = 0;
    size_t cold_cache_gate_t_stride = 0;
    size_t cold_cache_up_t_stride = 0;
    size_t cold_cache_down_t_stride = 0;
    size_t cold_cache_gate_t_stride_odd = 0;
    size_t cold_cache_up_t_stride_odd = 0;
    size_t cold_cache_down_t_stride_odd = 0;
    size_t cold_cache_even_inter = 0;
    size_t cold_cache_odd_inter = 0;
    size_t cold_cache_hidden_cap = 0;
    uint32_t* d_cold_dyn_slot_hits = nullptr;
    uint32_t* h_cold_dyn_slot_hits_pin = nullptr;
    uint8_t* d_cold_cache_gate_t = nullptr;
    uint16_t* d_cold_cache_gate_suh = nullptr;
    uint16_t* d_cold_cache_gate_svh = nullptr;
    uint8_t* d_cold_cache_up_t = nullptr;
    uint16_t* d_cold_cache_up_suh = nullptr;
    uint16_t* d_cold_cache_up_svh = nullptr;
    uint8_t* d_cold_cache_down_t = nullptr;
    uint16_t* d_cold_cache_down_suh = nullptr;
    uint16_t* d_cold_cache_down_svh = nullptr;
    uint8_t* d_cold_cache_gate_t_odd = nullptr;
    uint16_t* d_cold_cache_gate_svh_odd = nullptr;
    uint8_t* d_cold_cache_up_t_odd = nullptr;
    uint16_t* d_cold_cache_up_svh_odd = nullptr;
    uint8_t* d_cold_cache_down_t_odd = nullptr;
    uint16_t* d_cold_cache_down_suh_odd = nullptr;

    std::vector<int32_t> h_topk_ids_tmp;

    void maybe_flush_expert_profile(bool force = false) {
        if (!d_expert_hit_counts || cold_moe_export_path.empty() || comm.tp_rank != 0 ||
            cold_moe_num_layers <= 0 || cold_moe_n_experts <= 0) {
            return;
        }
        if (!force) {
            ++cold_moe_profile_steps;
            if ((cold_moe_profile_steps % kColdMoeProfileFlushInterval) != 0ull) return;
        }
        try {
            if (stream) cudaStreamSynchronize(stream);
            size_t total = (size_t)cold_moe_num_layers * (size_t)cold_moe_n_experts;
            std::vector<uint64_t> h_counts(total, 0ull);
            if (cudaMemcpy(h_counts.data(), d_expert_hit_counts, total * sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
                std::string err;
                if (save_ds_expert_profile(cold_moe_export_path, cold_moe_num_layers, cold_moe_n_experts, h_counts, err)) {
                    if (force) {
                        fprintf(stderr, "[warpgrid-cold-moe] exported expert routing profile to %s\n", cold_moe_export_path.c_str());
                    }
                } else {
                    fprintf(stderr, "[warpgrid-cold-moe] WARN: failed to export expert profile %s (%s)\n",
                            cold_moe_export_path.c_str(), err.c_str());
                }
            }
        } catch (...) {}
    }

    ~Impl() {
        maybe_flush_expert_profile(true);
        cold_moe_reader.close();
        teardown_tp_resources(
            comm.tp_size > 1 && comm.tp_rank == 0,
            peer_disconnected || comm.is_faulted(),
            [this]() {
                DsTpStepCmd cmd{};
                cmd.op = DsTpOp::Shutdown;
                comm.ctrl.broadcast_cmd(cmd);
            },
            [this]() { comm.signal_abort(); },
            [this]() { sync_streams(); },
            [this]() { destroy_cuda_graphs(); },
            [this]() { comm.shutdown(); },
            [this]() { comm.abort(); });
        for (auto& sv : slot_vision) {
            sv.release();
        }
        slot_vision.clear();
        if (d_xfer_stage) cudaFree(d_xfer_stage);
        if (h_cold_miss_pin) cudaFreeHost(h_cold_miss_pin);
        if (h_cold_hits_ckpt_pin) cudaFreeHost(h_cold_hits_ckpt_pin);
        if (h_cold_expert_to_slot_pin) cudaFreeHost(h_cold_expert_to_slot_pin);
        if (h_cold_dyn_slot_hits_pin) cudaFreeHost(h_cold_dyn_slot_hits_pin);
        for (int b = 0; b < kColdMoeNumBanks; ++b) {
            if (h_cold_topk_pin[b]) cudaFreeHost(h_cold_topk_pin[b]);
            h_cold_stage_pin[b].release();
        }
        if (h_pos_slot_pin) cudaFreeHost(h_pos_slot_pin);
        if (h_batch_slots_pin) cudaFreeHost(h_batch_slots_pin);
        if (h_batch_pos_pin) cudaFreeHost(h_batch_pos_pin);
        if (h_batch_row_active_pin) cudaFreeHost(h_batch_row_active_pin);
        if (h_commit_meta_pin) cudaFreeHost(h_commit_meta_pin);
        if (h_markov_pin) cudaFreeHost(h_markov_pin);
        if (h_hidden_pin) cudaFreeHost(h_hidden_pin);
        if (h_embed_toks_pin) cudaFreeHost(h_embed_toks_pin);
        if (h_verify_in_pin) cudaFreeHost(h_verify_in_pin);
        if (h_verify_out_pin) cudaFreeHost(h_verify_out_pin);
        if (h_conf_probs_pin) cudaFreeHost(h_conf_probs_pin);
        if (h_tree_pos_pin) cudaFreeHost(h_tree_pos_pin);
        if (h_tree_mask_pin) cudaFreeHost(h_tree_mask_pin);
        if (h_tree_parent_pin) cudaFreeHost(h_tree_parent_pin);
        if (h_sampled_sums_pin) cudaFreeHost(h_sampled_sums_pin);
        if (h_sampled_cands_pin) cudaFreeHost(h_sampled_cands_pin);
        if (h_sampled_chain_res_pin) cudaFreeHost(h_sampled_chain_res_pin);
        if (h_init_q_pin) cudaFreeHost(h_init_q_pin);
        if (ev_shexp_start) cudaEventDestroy(ev_shexp_start);
        if (ev_shexp_done) cudaEventDestroy(ev_shexp_done);
        if (ev_worker_h2d_done) cudaEventDestroy(ev_worker_h2d_done);
        for (int b = 0; b < kColdMoeNumBanks; ++b) {
            if (ev_cold_h2d_done[b]) cudaEventDestroy(ev_cold_h2d_done[b]);
            if (ev_cold_compute_done[b]) cudaEventDestroy(ev_cold_compute_done[b]);
        }
        if (cold_h2d_stream) cudaStreamDestroy(cold_h2d_stream);
        if (shexp_stream) cudaStreamDestroy(shexp_stream);
        if (stream) cudaStreamDestroy(stream);
        cuda_exl3::clear_exl3_fp8_dense_scale_cache();
        for (void* p : owned_allocs) cudaFree(p);
        for (void* p : registered_shards) cudaHostUnregister(p);
    }

    template <typename T>
    T* alloc_dev(size_t count) {
        size_t bytes = std::max<size_t>(16, count * sizeof(T));
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, bytes), "cudaMalloc");
        cuda_check(cudaMemset(p, 0, bytes), "cudaMemset");
        owned_allocs.push_back(p);
        alloc_nbytes[p] = count * sizeof(T);
        return static_cast<T*>(p);
    }

    template <typename T>
    T* try_alloc_dev(size_t count) {
        size_t bytes = std::max<size_t>(16, count * sizeof(T));
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess || !p) {
            cudaGetLastError();
            return nullptr;
        }
        if (cudaMemset(p, 0, bytes) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(p);
            return nullptr;
        }
        owned_allocs.push_back(p);
        alloc_nbytes[p] = count * sizeof(T);
        return static_cast<T*>(p);
    }

    void free_allocs_since(size_t mark) {
        while (owned_allocs.size() > mark) {
            void* p = owned_allocs.back();
            owned_allocs.pop_back();
            alloc_nbytes.erase(p);
            cudaFree(p);
        }
    }

    size_t lookup_dev_nbytes(const void* p) const {
        if (!p) return 0u;
        auto it = alloc_nbytes.find(p);
        return it != alloc_nbytes.end() ? it->second : 0u;
    }

    void free_dev(void* p) {
        if (!p) return;
        alloc_nbytes.erase(p);
        auto it = std::find(owned_allocs.begin(), owned_allocs.end(), p);
        if (it != owned_allocs.end()) {
            *it = owned_allocs.back();
            owned_allocs.pop_back();
        }
        cudaFree(p);
    }

    size_t total_alloc_nbytes() const {
        size_t sum = 0u;
        for (const auto& kv : alloc_nbytes) sum += kv.second;
        return sum;
    }

    void log_mem_stage(const char* stage, int tp_rank, int tp_size) const {
        size_t cuda_free = 0u, cuda_total = 0u;
        cudaMemGetInfo(&cuda_free, &cuda_total);
        uint64_t os_avail = read_os_mem_available_bytes();
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        fprintf(stderr,
                "[warpgrid-mem] rank %d/%d stage=%s alloc=%.2f GiB cuda_free=%.2f/%.2f GiB os_avail=%.2f GiB\n",
                tp_rank, tp_size, stage,
                (double)total_alloc_nbytes() / kGiB,
                (double)cuda_free / kGiB,
                (double)cuda_total / kGiB,
                (double)os_avail / kGiB);
    }

    size_t max_dynamic_batch_graphs() const {
        const char* env = std::getenv("WARPGRID_DS_MAX_BATCH_GRAPHS");
        if (env && env[0] != '\0') {
            long v = std::strtol(env, nullptr, 10);
            if (v >= 0 && v <= 64) return (size_t)v;
        }
        return kDefaultMaxBatchGraphs;
    }

    bool can_capture_dynamic_batch_graph(size_t current_count, int tp_rank, int tp_size) {
        size_t cap = max_dynamic_batch_graphs();
        bool reject = (current_count >= cap);
        if (!reject) {
            size_t cuda_free = 0u, cuda_total = 0u;
            cudaError_t err = cudaMemGetInfo(&cuda_free, &cuda_total);
            uint64_t os_avail = read_os_mem_available_bytes();
            reject = (err == cudaSuccess && cuda_free < kMinBatchGraphHeadroomBytes) ||
                     (os_avail > 0u && os_avail < kMinBatchGraphHeadroomBytes);
        }
        if (tp_size > 1) {
            uint8_t any_reject = comm.ctrl.allreduce_or_u8(reject ? 1u : 0u, tp_rank);
            reject = (any_reject != 0u);
        }
        return !reject;
    }

    bool save_rank_cache(const std::string& cache_path,
                         const std::array<uint8_t, 32>& model_fp,
                         const std::array<uint8_t, 32>& rank_fp,
                         uint32_t tp_size_u,
                         uint32_t tp_rank_u,
                         uint32_t rc_flags,
                         const DeepSeekConfig& cfg,
                         std::string& err,
                         uint64_t& out_bytes) {
        out_bytes = 0;
        uint32_t reserved_slots = std::max<uint32_t>(
            kRankCacheDefaultReservedSlots,
            static_cast<uint32_t>(cfg.num_hidden_layers) * 128u + 64u);
        RankCacheWriter writer;
        if (!writer.open(cache_path, model_fp, rank_fp, tp_size_u, tp_rank_u, rc_flags, err, reserved_slots)) {
            return false;
        }

        const size_t stage_bytes = 32ull * 1024ull * 1024ull;
        uint8_t* h_stage_pin = nullptr;
        std::vector<uint8_t> h_stage_vec;
        uint8_t* h_stage = nullptr;
        if (cudaMallocHost(&h_stage_pin, stage_bytes) == cudaSuccess) {
            h_stage = h_stage_pin;
        } else {
            h_stage_vec.resize(stage_bytes);
            h_stage = h_stage_vec.data();
        }
        auto free_stage = [&]() {
            if (h_stage_pin) {
                cudaFreeHost(h_stage_pin);
                h_stage_pin = nullptr;
            }
        };

        auto save_dev_blob = [&](const std::string& name,
                                 const RankCacheTensorEntry& meta_in,
                                 const void* d_ptr,
                                 size_t nbytes) -> bool {
            RankCacheTensorEntry entry{};
            if (!writer.begin_tensor(name, meta_in, static_cast<uint64_t>(nbytes), entry, err)) return false;
            RankCacheChecksummer csum;
            const uint8_t* src = static_cast<const uint8_t*>(d_ptr);
            size_t off = 0;
            while (off < nbytes) {
                size_t chunk = std::min<size_t>(stage_bytes, nbytes - off);
                cudaError_t cerr = cudaMemcpy(h_stage, src + off, chunk, cudaMemcpyDeviceToHost);
                if (cerr != cudaSuccess) {
                    err = std::string("cudaMemcpy D2H failed for ") + name + ": " + cudaGetErrorString(cerr);
                    return false;
                }
                if (!writer.write_tensor_chunk(entry.data_offset + static_cast<uint64_t>(off), h_stage, chunk, csum, err)) {
                    return false;
                }
                off += chunk;
            }
            return writer.finish_tensor(entry, csum, err);
        };

        auto save_f32 = [&](const std::string& name, const float* d_ptr) -> bool {
            if (!d_ptr) return true;
            size_t nbytes = lookup_dev_nbytes(d_ptr);
            RankCacheTensorEntry meta{};
            meta.kind = static_cast<uint32_t>(RankCacheTensorKind::Float32);
            return save_dev_blob(name, meta, d_ptr, nbytes);
        };

        auto save_wb = [&](const std::string& name, const CudaWeightBuf& wb) -> bool {
            if (!wb.ptr) return true;
            size_t ptr_bytes = lookup_dev_nbytes(wb.ptr);
            if (ptr_bytes == 0u) {
                if (wb.groups > 1u && wb.group_stride_bytes > 0u) {
                    ptr_bytes = static_cast<size_t>(wb.groups) * static_cast<size_t>(wb.group_stride_bytes);
                } else {
                    ptr_bytes = wb.weight_nbytes();
                }
            }
            RankCacheTensorEntry meta{};
            meta.kind = static_cast<uint32_t>(RankCacheTensorKind::WeightBuf);
            meta.ggml_type = static_cast<uint32_t>(wb.type);
            meta.rows = wb.rows;
            meta.cols = wb.cols;
            meta.groups = wb.groups;
            meta.group_stride_bytes = wb.group_stride_bytes;
            meta.e_start = wb.e_start;
            meta.e_count = wb.e_count;
            meta.exl3_bits = wb.exl3_bits;
            meta.exl3_flags = wb.exl3_n_major ? 1u : 0u;
            if (!save_dev_blob(name, meta, wb.ptr, ptr_bytes)) return false;

            if (wb.exl3_suh) {
                size_t suh_bytes = lookup_dev_nbytes(wb.exl3_suh);
                RankCacheTensorEntry smeta{};
                smeta.kind = static_cast<uint32_t>(RankCacheTensorKind::Exl3Suh);
                if (!save_dev_blob(name + ".suh", smeta, wb.exl3_suh, suh_bytes)) return false;
            }
            if (wb.exl3_svh) {
                size_t svh_bytes = lookup_dev_nbytes(wb.exl3_svh);
                RankCacheTensorEntry smeta{};
                smeta.kind = static_cast<uint32_t>(RankCacheTensorKind::Exl3Svh);
                if (!save_dev_blob(name + ".svh", smeta, wb.exl3_svh, svh_bytes)) return false;
            }
            return true;
        };

        bool ok = true;
        if (ok && d_embed_bf16) {
            RankCacheTensorEntry meta{};
            meta.kind = static_cast<uint32_t>(RankCacheTensorKind::RawBytes);
            ok = save_dev_blob("embed_bf16", meta, d_embed_bf16, lookup_dev_nbytes(d_embed_bf16));
        }
        if (ok) ok = save_f32("output_norm", output_norm);
        if (ok) ok = save_wb("lm_head", lm_head);

        for (int l = 0; ok && l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[static_cast<size_t>(l)];
            std::string p = "L" + std::to_string(l) + ".";
            ok = save_f32(p + "attn_norm", lw.attn_norm) &&
                 save_f32(p + "attn_sinks", lw.attn_sinks) &&
                 save_wb(p + "wq_a", lw.wq_a) &&
                 save_f32(p + "attn_q_a_norm", lw.attn_q_a_norm) &&
                 save_wb(p + "wq_b", lw.wq_b) &&
                 save_wb(p + "wkv", lw.wkv) &&
                 save_f32(p + "attn_kv_norm", lw.attn_kv_norm) &&
                 save_wb(p + "wo_a", lw.wo_a) &&
                 save_wb(p + "wo_b", lw.wo_b) &&
                 save_wb(p + "hc_attn_fn", lw.hc_attn_fn) &&
                 save_f32(p + "hc_attn_base", lw.hc_attn_base) &&
                 save_f32(p + "hc_attn_scale", lw.hc_attn_scale) &&
                 save_wb(p + "hc_ffn_fn", lw.hc_ffn_fn) &&
                 save_f32(p + "hc_ffn_base", lw.hc_ffn_base) &&
                 save_f32(p + "hc_ffn_scale", lw.hc_ffn_scale) &&
                 save_wb(p + "comp_wkv", lw.comp_wkv) &&
                 save_wb(p + "comp_wgate", lw.comp_wgate) &&
                 save_f32(p + "comp_norm", lw.comp_norm) &&
                 save_wb(p + "idx_k", lw.idx_k) &&
                 save_f32(p + "idx_k_norm", lw.idx_k_norm) &&
                 save_wb(p + "idx_q_b", lw.idx_q_b) &&
                 save_wb(p + "idx_proj", lw.idx_proj) &&
                 save_wb(p + "engram_kv", lw.engram_kv) &&
                 save_f32(p + "engram_gate", lw.engram_gate) &&
                 save_f32(p + "ffn_norm", lw.ffn_norm) &&
                 save_wb(p + "router", lw.router) &&
                 save_f32(p + "router_bias", lw.router_bias) &&
                 save_wb(p + "ffn_gate_exps", lw.ffn_gate_exps) &&
                 save_wb(p + "ffn_up_exps", lw.ffn_up_exps) &&
                 save_wb(p + "ffn_down_exps", lw.ffn_down_exps) &&
                 save_wb(p + "ffn_gate_exps_odd", lw.ffn_gate_exps_odd) &&
                 save_wb(p + "ffn_up_exps_odd", lw.ffn_up_exps_odd) &&
                 save_wb(p + "ffn_down_exps_odd", lw.ffn_down_exps_odd) &&
                 save_wb(p + "ffn_gate_shexp", lw.ffn_gate_shexp) &&
                 save_wb(p + "ffn_up_shexp", lw.ffn_up_shexp) &&
                 save_wb(p + "ffn_down_shexp", lw.ffn_down_shexp);
        }

        free_stage();
        if (!ok) return false;
        if (!writer.finalize(err)) return false;
        out_bytes = writer.total_bytes_written();
        return true;
    }

    bool load_rank_cache(RankCacheReader& reader,
                         const DeepSeekConfig& cfg,
                         int tp_size_i,
                         int tp_rank_i,
                         bool moe_tp_parity,
                         std::string& err,
                         uint64_t& out_bytes) {
        out_bytes = 0;
        const size_t stage_bytes = 32ull * 1024ull * 1024ull;
        uint8_t* h_pin[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool ev_pending[2] = {false, false};
        std::vector<uint8_t> h_fallback;
        bool double_buf = false;

        if (cudaMallocHost(&h_pin[0], stage_bytes) == cudaSuccess &&
            cudaMallocHost(&h_pin[1], stage_bytes) == cudaSuccess &&
            cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess) {
            double_buf = true;
        } else {
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) { cudaEventDestroy(ev[i]); ev[i] = nullptr; }
                if (h_pin[i]) { cudaFreeHost(h_pin[i]); h_pin[i] = nullptr; }
            }
            h_fallback.resize(stage_bytes);
        }

        auto wait_buf = [&](int bi) {
            if (ev_pending[bi]) {
                cudaEventSynchronize(ev[bi]);
                ev_pending[bi] = false;
            }
        };
        auto cleanup_staging = [&]() {
            if (double_buf) {
                wait_buf(0);
                wait_buf(1);
                for (int i = 0; i < 2; ++i) {
                    if (ev[i]) { cudaEventDestroy(ev[i]); ev[i] = nullptr; }
                    if (h_pin[i]) { cudaFreeHost(h_pin[i]); h_pin[i] = nullptr; }
                }
            }
        };

        auto stream_to_dev = [&](const std::string& name, uint8_t* d_dst, uint64_t nbytes) -> bool {
            if (nbytes == 0) {
                return reader.read_tensor_streamed(name, nullptr, 0, nullptr, err);
            }
            if (double_buf) {
                bool ok = reader.read_tensor_double_buffered(
                    name, h_pin[0], h_pin[1], stage_bytes,
                    [&](int bi, const void* ptr, size_t chunk, uint64_t off) -> bool {
                        cudaError_t cerr = cudaMemcpyAsync(d_dst + off, ptr, chunk, cudaMemcpyHostToDevice, stream);
                        if (cerr != cudaSuccess) {
                            err = std::string("cudaMemcpyAsync H2D failed for ") + name + ": " + cudaGetErrorString(cerr);
                            return false;
                        }
                        cudaEventRecord(ev[bi], stream);
                        ev_pending[bi] = true;
                        return true;
                    },
                    wait_buf, err);
                if (ok) out_bytes += nbytes;
                return ok;
            } else {
                bool ok = reader.read_tensor_streamed(
                    name, h_fallback.data(), h_fallback.size(),
                    [&](const void* ptr, size_t chunk, uint64_t off) -> bool {
                        cudaError_t cerr = cudaMemcpy(d_dst + off, ptr, chunk, cudaMemcpyHostToDevice);
                        if (cerr != cudaSuccess) {
                            err = std::string("cudaMemcpy H2D failed for ") + name + ": " + cudaGetErrorString(cerr);
                            return false;
                        }
                        return true;
                    },
                    err);
                if (ok) out_bytes += nbytes;
                return ok;
            }
        };

        auto load_f32 = [&](const std::string& name, bool required, float*& out_ptr) -> bool {
            const RankCacheTensorEntry* e = reader.find(name);
            if (!e) {
                if (required) {
                    err = "missing required float tensor: " + name;
                    return false;
                }
                out_ptr = nullptr;
                return true;
            }
            if (e->kind != static_cast<uint32_t>(RankCacheTensorKind::Float32) || (e->nbytes % sizeof(float)) != 0) {
                err = "invalid float tensor metadata: " + name;
                return false;
            }
            out_ptr = alloc_dev<float>(static_cast<size_t>(e->nbytes / sizeof(float)));
            return stream_to_dev(name, reinterpret_cast<uint8_t*>(out_ptr), e->nbytes);
        };

        auto load_wb = [&](const std::string& name, bool required, CudaWeightBuf& out_wb,
                           bool require_suh = true, bool require_svh = true) -> bool {
            const RankCacheTensorEntry* e = reader.find(name);
            if (!e) {
                if (required) {
                    err = "missing required weight tensor: " + name;
                    return false;
                }
                out_wb = CudaWeightBuf{};
                return true;
            }
            if (e->kind != static_cast<uint32_t>(RankCacheTensorKind::WeightBuf)) {
                err = "invalid weight tensor kind: " + name;
                return false;
            }
            uint8_t* d_ptr = alloc_dev<uint8_t>(static_cast<size_t>(e->nbytes));
            if (!stream_to_dev(name, d_ptr, e->nbytes)) return false;

            out_wb = CudaWeightBuf{};
            out_wb.ptr = d_ptr;
            out_wb.owned = true;
            out_wb.type = static_cast<GgmlType>(e->ggml_type);
            out_wb.rows = e->rows;
            out_wb.cols = e->cols;
            out_wb.groups = e->groups;
            out_wb.group_stride_bytes = e->group_stride_bytes;
            out_wb.e_start = e->e_start;
            out_wb.e_count = e->e_count;
            out_wb.exl3_bits = e->exl3_bits;
            out_wb.exl3_n_major = (e->exl3_flags & 1u) != 0u;

            if (out_wb.is_exl3()) {
                const RankCacheTensorEntry* esu = reader.find(name + ".suh");
                if (esu) {
                    if (esu->kind != static_cast<uint32_t>(RankCacheTensorKind::Exl3Suh) || (esu->nbytes % sizeof(uint16_t)) != 0) {
                        err = "invalid exl3 suh metadata: " + name;
                        return false;
                    }
                    uint16_t* d_su = alloc_dev<uint16_t>(static_cast<size_t>(esu->nbytes / sizeof(uint16_t)));
                    if (!stream_to_dev(name + ".suh", reinterpret_cast<uint8_t*>(d_su), esu->nbytes)) return false;
                    out_wb.exl3_suh = d_su;
                } else if (require_suh) {
                    err = "missing exl3 suh tensor: " + name + ".suh";
                    return false;
                }

                const RankCacheTensorEntry* esv = reader.find(name + ".svh");
                if (esv) {
                    if (esv->kind != static_cast<uint32_t>(RankCacheTensorKind::Exl3Svh) || (esv->nbytes % sizeof(uint16_t)) != 0) {
                        err = "invalid exl3 svh metadata: " + name;
                        return false;
                    }
                    uint16_t* d_sv = alloc_dev<uint16_t>(static_cast<size_t>(esv->nbytes / sizeof(uint16_t)));
                    if (!stream_to_dev(name + ".svh", reinterpret_cast<uint8_t*>(d_sv), esv->nbytes)) return false;
                    out_wb.exl3_svh = d_sv;
                } else if (require_svh) {
                    err = "missing exl3 svh tensor: " + name + ".svh";
                    return false;
                }
            }
            return true;
        };

        bool ok = true;
        if (is_exl3) {
            const RankCacheTensorEntry* e_emb = reader.find("embed_bf16");
            size_t expected_emb_bytes = static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t);
            if (!e_emb || e_emb->kind != static_cast<uint32_t>(RankCacheTensorKind::RawBytes) || e_emb->nbytes != expected_emb_bytes) {
                err = "missing or invalid embed_bf16 in rank cache";
                ok = false;
            } else {
                d_embed_bf16 = alloc_dev<uint16_t>(expected_emb_bytes / sizeof(uint16_t));
                ok = stream_to_dev("embed_bf16", reinterpret_cast<uint8_t*>(d_embed_bf16), e_emb->nbytes);
                if (ok && tp_size_i > 1) workers_local_embed = true;
            }
        }

        bool has_lm = (lm_head_tp || tp_size_i <= 1 || tp_rank_i == 0);
        if (ok) ok = load_f32("output_norm", has_lm, output_norm);
        if (ok) ok = load_wb("lm_head", has_lm, lm_head);

        layers.assign(static_cast<size_t>(cfg.num_hidden_layers), CudaLayerWeights{});
        for (int l = 0; ok && l < cfg.num_hidden_layers; ++l) {
            auto& lw = layers[static_cast<size_t>(l)];
            int ratio = cfg.compress_ratio_for(l);
            bool need_comp = (ratio > 0 && cfg.kv_src[static_cast<size_t>(l)] == l);
            bool need_topk = (ratio > 0 && cfg.topk_src[static_cast<size_t>(l)] == l);
            bool need_engram = (cfg.engram_index(l) >= 0 && (is_exl3 ? has_engram : true));
            bool need_shexp = (shexp_tp || tp_size_i <= 1 || tp_rank_i == 0);
            std::string p = "L" + std::to_string(l) + ".";

            ok = load_f32(p + "attn_norm", true, lw.attn_norm) &&
                 load_f32(p + "attn_sinks", true, lw.attn_sinks) &&
                 load_wb(p + "wq_a", true, lw.wq_a) &&
                 load_f32(p + "attn_q_a_norm", true, lw.attn_q_a_norm) &&
                 load_wb(p + "wq_b", true, lw.wq_b) &&
                 load_wb(p + "wkv", true, lw.wkv) &&
                 load_f32(p + "attn_kv_norm", true, lw.attn_kv_norm) &&
                 load_wb(p + "wo_a", true, lw.wo_a) &&
                 load_wb(p + "wo_b", true, lw.wo_b) &&
                 load_wb(p + "hc_attn_fn", true, lw.hc_attn_fn) &&
                 load_f32(p + "hc_attn_base", true, lw.hc_attn_base) &&
                 load_f32(p + "hc_attn_scale", true, lw.hc_attn_scale) &&
                 load_wb(p + "hc_ffn_fn", true, lw.hc_ffn_fn) &&
                 load_f32(p + "hc_ffn_base", true, lw.hc_ffn_base) &&
                 load_f32(p + "hc_ffn_scale", true, lw.hc_ffn_scale) &&
                 load_wb(p + "comp_wkv", need_comp, lw.comp_wkv) &&
                 load_f32(p + "comp_norm", need_comp, lw.comp_norm) &&
                 load_wb(p + "comp_wgate", need_comp && ratio > 1, lw.comp_wgate) &&
                 load_wb(p + "idx_k", need_comp, lw.idx_k) &&
                 load_f32(p + "idx_k_norm", need_comp, lw.idx_k_norm) &&
                 load_wb(p + "idx_q_b", need_topk, lw.idx_q_b) &&
                 load_wb(p + "idx_proj", need_topk, lw.idx_proj) &&
                 load_wb(p + "engram_kv", need_engram, lw.engram_kv) &&
                 load_f32(p + "engram_gate", need_engram, lw.engram_gate) &&
                 load_f32(p + "ffn_norm", true, lw.ffn_norm) &&
                 load_wb(p + "router", true, lw.router) &&
                 load_f32(p + "router_bias", true, lw.router_bias) &&
                 load_wb(p + "ffn_gate_exps", true, lw.ffn_gate_exps) &&
                 load_wb(p + "ffn_up_exps", true, lw.ffn_up_exps) &&
                 load_wb(p + "ffn_down_exps", true, lw.ffn_down_exps) &&
                 load_wb(p + "ffn_gate_exps_odd", is_exl3 && moe_tp_parity, lw.ffn_gate_exps_odd, false, true) &&
                 load_wb(p + "ffn_up_exps_odd", is_exl3 && moe_tp_parity, lw.ffn_up_exps_odd, false, true) &&
                 load_wb(p + "ffn_down_exps_odd", is_exl3 && moe_tp_parity, lw.ffn_down_exps_odd, true, false) &&
                 load_wb(p + "ffn_gate_shexp", need_shexp, lw.ffn_gate_shexp) &&
                 load_wb(p + "ffn_up_shexp", need_shexp, lw.ffn_up_shexp) &&
                 load_wb(p + "ffn_down_shexp", need_shexp, lw.ffn_down_shexp);
        }

        if (ok) {
            cudaError_t cerr = cudaStreamSynchronize(stream);
            if (cerr != cudaSuccess) {
                err = std::string("cudaStreamSynchronize failed after rank cache load: ") + cudaGetErrorString(cerr);
                ok = false;
            }
        }
        cleanup_staging();
        return ok;
    }

    void init_shard_mappings(const GgufFile& gf, size_t skip_shard) {
        shard_dev_ptrs.assign(gf.num_shards(), nullptr);
        for (size_t s = 0; s < gf.num_shards(); ++s) {
            if (s == skip_shard) continue;
            const void* ptr = gf.shard_mapped(s);
            size_t sz = gf.shard_size(s);
            if (!ptr || sz == 0) continue;
            cudaError_t reg = cudaHostRegister(const_cast<void*>(ptr), sz, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
            if (reg == cudaSuccess) {
                void* dptr = nullptr;
                if (cudaHostGetDevicePointer(&dptr, const_cast<void*>(ptr), 0) == cudaSuccess) {
                    registered_shards.push_back(const_cast<void*>(ptr));
                    shard_dev_ptrs[s] = static_cast<const uint8_t*>(dptr);
                } else {
                    cudaHostUnregister(const_cast<void*>(ptr));
                }
            }
        }
    }

    void ensure_xfer_stage() {
        if (!d_xfer_stage) {
            cuda_check(cudaMalloc(&d_xfer_stage, xfer_stage_bytes), "cudaMalloc(d_xfer_stage)");
        }
    }

    float* load_f32_required(const GgufFile& gf, const std::string& name, bool replicate_tp) {
        if (!replicate_tp || comm.tp_size <= 1) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            size_t n = (size_t)ti.dims[0] * (size_t)ti.num_rows();
            std::vector<float> tmp(n);
            dequant_row_fp32(ti.type, gf.tensor_data(name), tmp.data(), n);
            float* d = alloc_dev<float>(n);
            cuda_check(cudaMemcpy(d, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice), "load_f32_required");
            return d;
        }
        uint64_t n = 0;
        float* d = nullptr;
        if (comm.tp_rank == 0) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            n = (uint64_t)ti.dims[0] * (uint64_t)ti.num_rows();
            comm.ctrl.broadcast_bytes(&n, sizeof(n));
            std::vector<float> tmp((size_t)n);
            dequant_row_fp32(ti.type, gf.tensor_data(name), tmp.data(), (size_t)n);
            d = alloc_dev<float>((size_t)n);
            cuda_check(cudaMemcpy(d, tmp.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice), "load_f32_tp");
        } else {
            comm.ctrl.recv_bytes(&n, sizeof(n));
            d = alloc_dev<float>((size_t)n);
        }
        comm.broadcast_f32(d, (size_t)n, 0, stream);
        cuda_check(cudaStreamSynchronize(stream), "load_f32_tp_sync");
        return d;
    }

    CudaWeightBuf load_weight_required(const GgufFile& gf, const std::string& name,
                                       uint32_t force_groups = 0, bool replicate_tp = true) {
        if (!replicate_tp || comm.tp_size <= 1) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            CudaWeightBuf wb;
            wb.type = ti.type;
            wb.cols = ti.dims.size() >= 1 ? (uint32_t)ti.dims[0] : 0;
            wb.rows = ti.dims.size() >= 2 ? (uint32_t)ti.dims[1] : 1;
            wb.groups = ti.dims.size() >= 3 ? (uint32_t)ti.dims[2] : 1;
            if (force_groups > 1 && wb.groups == 1 && wb.rows % force_groups == 0) {
                wb.groups = force_groups;
                wb.rows /= force_groups;
            }
            if (wb.groups > 1 && wb.cols > 0) {
                wb.group_stride_bytes = (uint32_t)(ggml_row_nbytes(ti.type, wb.cols) * wb.rows);
            }
            if (ti.type == GgmlType::F16) {
                size_t total = (size_t)wb.cols * wb.rows * wb.groups;
                std::vector<float> tmp(total);
                dequant_row_fp32(ti.type, gf.tensor_data(name), tmp.data(), total);
                float* d = alloc_dev<float>(total);
                cuda_check(cudaMemcpy(d, tmp.data(), total * sizeof(float), cudaMemcpyHostToDevice), "load_weight_f16");
                wb.ptr = reinterpret_cast<const uint8_t*>(d);
                wb.owned = true;
                wb.type = GgmlType::F32;
                if (wb.groups > 1) wb.group_stride_bytes = wb.cols * wb.rows * (uint32_t)sizeof(float);
            } else {
                bool supported = (ti.type == GgmlType::F32 || ti.type == GgmlType::BF16 || ti.type == GgmlType::Q8_0 ||
                                  ti.type == GgmlType::IQ4_NL || ti.type == GgmlType::MXFP4 || ti.type == GgmlType::Q4_K ||
                                  ti.type == GgmlType::Q5_K || ti.type == GgmlType::Q6_K || ti.type == GgmlType::Q2_K ||
                                  ti.type == GgmlType::IQ2_XXS || ti.type == GgmlType::IQ1_S);
                if (!supported) {
                    throw std::runtime_error("Unsupported CUDA GGUF weight quant type for " + name + ": " + std::to_string((uint32_t)ti.type));
                }
                if (ti.shard_index < shard_dev_ptrs.size() && shard_dev_ptrs[ti.shard_index] != nullptr) {
                    wb.ptr = shard_dev_ptrs[ti.shard_index] + gf.shard_data_offset(ti.shard_index) + (size_t)ti.offset;
                    wb.owned = false;
                } else {
                    uint8_t* d = alloc_dev<uint8_t>(ti.nbytes);
                    const uint8_t* src = gf.tensor_data(name);
                    cuda_check(cudaMemcpy(d, src, ti.nbytes, cudaMemcpyHostToDevice), "load_weight_copy");
                    if (comm.tp_size > 1) drop_mmap_pages(src, ti.nbytes);
                    wb.ptr = d;
                    wb.owned = true;
                }
            }
            return wb;
        }

        WireWeightMeta meta{};
        uint8_t* d = nullptr;
        if (comm.tp_rank == 0) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            meta.type = (uint32_t)ti.type;
            meta.cols = ti.dims.size() >= 1 ? (uint32_t)ti.dims[0] : 0;
            meta.rows = ti.dims.size() >= 2 ? (uint32_t)ti.dims[1] : 1;
            meta.groups = ti.dims.size() >= 3 ? (uint32_t)ti.dims[2] : 1;
            if (force_groups > 1 && meta.groups == 1 && meta.rows % force_groups == 0) {
                meta.groups = force_groups;
                meta.rows /= force_groups;
            }
            if (meta.groups > 1 && meta.cols > 0) {
                meta.group_stride_bytes = (uint32_t)(ggml_row_nbytes(ti.type, meta.cols) * meta.rows);
            }
            if (ti.type == GgmlType::F16) {
                size_t total = (size_t)meta.cols * meta.rows * meta.groups;
                meta.type = (uint32_t)GgmlType::F32;
                meta.nbytes = total * sizeof(float);
                if (meta.groups > 1) meta.group_stride_bytes = meta.cols * meta.rows * (uint32_t)sizeof(float);
                comm.ctrl.broadcast_bytes(&meta, sizeof(meta));
                std::vector<float> tmp(total);
                const uint8_t* src = gf.tensor_data(name);
                dequant_row_fp32(ti.type, src, tmp.data(), total);
                drop_mmap_pages(src, ti.nbytes);
                d = alloc_dev<uint8_t>((size_t)meta.nbytes);
                cuda_check(cudaMemcpy(d, tmp.data(), (size_t)meta.nbytes, cudaMemcpyHostToDevice), "load_weight_tp_f16");
            } else {
                bool supported = (ti.type == GgmlType::F32 || ti.type == GgmlType::BF16 || ti.type == GgmlType::Q8_0 ||
                                  ti.type == GgmlType::IQ4_NL || ti.type == GgmlType::MXFP4 || ti.type == GgmlType::Q4_K ||
                                  ti.type == GgmlType::Q5_K || ti.type == GgmlType::Q6_K || ti.type == GgmlType::Q2_K ||
                                  ti.type == GgmlType::IQ2_XXS || ti.type == GgmlType::IQ1_S);
                if (!supported) {
                    throw std::runtime_error("Unsupported CUDA GGUF weight quant type for " + name + ": " + std::to_string((uint32_t)ti.type));
                }
                meta.nbytes = (uint64_t)ti.nbytes;
                comm.ctrl.broadcast_bytes(&meta, sizeof(meta));
                d = alloc_dev<uint8_t>((size_t)meta.nbytes);
                const uint8_t* src = gf.tensor_data(name);
                cuda_check(cudaMemcpy(d, src, (size_t)meta.nbytes, cudaMemcpyHostToDevice), "load_weight_tp_copy");
                drop_mmap_pages(src, ti.nbytes);
            }
        } else {
            comm.ctrl.recv_bytes(&meta, sizeof(meta));
            d = alloc_dev<uint8_t>((size_t)meta.nbytes);
        }
        comm.broadcast_u8(d, (size_t)meta.nbytes, 0, stream);
        cuda_check(cudaStreamSynchronize(stream), "load_weight_tp_sync");

        CudaWeightBuf wb;
        wb.ptr = d;
        wb.owned = true;
        wb.type = (GgmlType)meta.type;
        wb.rows = meta.rows;
        wb.cols = meta.cols;
        wb.groups = meta.groups;
        wb.group_stride_bytes = meta.group_stride_bytes;
        return wb;
    }

    CudaWeightBuf load_weight_ep_sharded(const GgufFile& gf, const std::string& name, uint32_t force_groups = 0) {
        if (comm.tp_size <= 1) {
            return load_weight_required(gf, name, force_groups, false);
        }

        WireWeightMeta meta{};
        const uint8_t* src_base = nullptr;
        size_t src_total_bytes = 0;
        bool is_f16 = false;
        if (comm.tp_rank == 0) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            meta.cols = ti.dims.size() >= 1 ? (uint32_t)ti.dims[0] : 0;
            meta.rows = ti.dims.size() >= 2 ? (uint32_t)ti.dims[1] : 1;
            meta.groups = ti.dims.size() >= 3 ? (uint32_t)ti.dims[2] : 1;
            if (force_groups > 1 && meta.groups == 1 && meta.rows % force_groups == 0) {
                meta.groups = force_groups;
                meta.rows /= force_groups;
            }
            is_f16 = (ti.type == GgmlType::F16);
            if (is_f16) {
                meta.type = (uint32_t)GgmlType::F32;
                meta.group_stride_bytes = meta.cols * meta.rows * (uint32_t)sizeof(float);
            } else {
                bool supported = (ti.type == GgmlType::F32 || ti.type == GgmlType::BF16 || ti.type == GgmlType::Q8_0 ||
                                  ti.type == GgmlType::IQ4_NL || ti.type == GgmlType::MXFP4 || ti.type == GgmlType::Q4_K ||
                                  ti.type == GgmlType::Q5_K || ti.type == GgmlType::Q6_K || ti.type == GgmlType::Q2_K ||
                                  ti.type == GgmlType::IQ2_XXS || ti.type == GgmlType::IQ1_S);
                if (!supported) {
                    throw std::runtime_error("Unsupported CUDA GGUF weight quant type for " + name + ": " + std::to_string((uint32_t)ti.type));
                }
                meta.type = (uint32_t)ti.type;
                meta.group_stride_bytes = (uint32_t)(ggml_row_nbytes(ti.type, meta.cols) * meta.rows);
            }
            meta.nbytes = (uint64_t)meta.groups * (uint64_t)meta.group_stride_bytes;
            comm.ctrl.broadcast_bytes(&meta, sizeof(meta));
            src_base = gf.tensor_data(name);
            src_total_bytes = ti.nbytes;
        } else {
            comm.ctrl.recv_bytes(&meta, sizeof(meta));
        }

        DsEpPlan my_plan = DsEpPlan::make((int)meta.groups, comm.tp_size, comm.tp_rank);
        size_t my_bytes = (size_t)my_plan.e_count * (size_t)meta.group_stride_bytes;
        uint8_t* d_local = alloc_dev<uint8_t>(my_bytes);

        std::vector<float> f16_tmp;
        if (comm.tp_rank == 0) {
            if (is_f16) {
                size_t elems_per_exp = (size_t)meta.cols * (size_t)meta.rows;
                size_t f16_stride = elems_per_exp * sizeof(uint16_t);
                f16_tmp.resize((size_t)my_plan.e_count * elems_per_exp);
                dequant_row_fp32(GgmlType::F16, src_base + (size_t)my_plan.e_start * f16_stride,
                                 f16_tmp.data(), f16_tmp.size());
                cuda_check(cudaMemcpy(d_local, f16_tmp.data(), my_bytes, cudaMemcpyHostToDevice), "ep_copy_r0_f16");
            } else if (my_bytes > 0) {
                const uint8_t* slice = src_base + (size_t)my_plan.e_start * (size_t)meta.group_stride_bytes;
                cuda_check(cudaMemcpy(d_local, slice, my_bytes, cudaMemcpyHostToDevice), "ep_copy_r0");
                drop_mmap_pages(slice, my_bytes);
            }
        }

        ensure_xfer_stage();
        for (int r = 1; r < comm.tp_size; ++r) {
            DsEpPlan rplan = DsEpPlan::make((int)meta.groups, comm.tp_size, r);
            size_t rbytes = (size_t)rplan.e_count * (size_t)meta.group_stride_bytes;
            size_t off = 0;
            while (off < rbytes) {
                size_t chunk = std::min<size_t>(xfer_stage_bytes, rbytes - off);
                if (comm.tp_rank == 0) {
                    if (is_f16) {
                        size_t elems = chunk / sizeof(float);
                        size_t f16_off = ((size_t)rplan.e_start * (size_t)meta.cols * (size_t)meta.rows + off / sizeof(float)) * sizeof(uint16_t);
                        f16_tmp.resize(elems);
                        dequant_row_fp32(GgmlType::F16, src_base + f16_off, f16_tmp.data(), elems);
                        cuda_check(cudaMemcpy(d_xfer_stage, f16_tmp.data(), chunk, cudaMemcpyHostToDevice), "ep_stage_f16");
                    } else {
                        const uint8_t* slice = src_base + (size_t)rplan.e_start * (size_t)meta.group_stride_bytes + off;
                        cuda_check(cudaMemcpy(d_xfer_stage, slice, chunk, cudaMemcpyHostToDevice), "ep_stage");
                        drop_mmap_pages(slice, chunk);
                    }
                }
                void* bcast_buf = (comm.tp_rank == r) ? static_cast<void*>(d_local + off) : static_cast<void*>(d_xfer_stage);
                comm.broadcast_u8(bcast_buf, chunk, 0, stream);
                cuda_check(cudaStreamSynchronize(stream), "ep_stage_sync");
                off += chunk;
            }
        }
        if (comm.tp_rank == 0 && src_base && src_total_bytes > 0) {
            drop_mmap_pages(src_base, src_total_bytes);
        }

        CudaWeightBuf wb;
        wb.ptr = d_local;
        wb.owned = true;
        wb.type = (GgmlType)meta.type;
        wb.rows = meta.rows;
        wb.cols = meta.cols;
        wb.groups = my_plan.e_count;
        wb.group_stride_bytes = meta.group_stride_bytes;
        wb.e_start = my_plan.e_start;
        wb.e_count = my_plan.e_count;
        return wb;
    }

    float* load_f32_sharded(const GgufFile& gf, const std::string& name) {
        if (comm.tp_size <= 1) return load_f32_required(gf, name, false);
        uint64_t total_n = 0;
        std::vector<float> full_tmp;
        if (comm.tp_rank == 0) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            total_n = (uint64_t)ti.dims[0] * (uint64_t)ti.num_rows();
            comm.ctrl.broadcast_bytes(&total_n, sizeof(total_n));
            full_tmp.resize((size_t)total_n);
            dequant_row_fp32(ti.type, gf.tensor_data(name), full_tmp.data(), (size_t)total_n);
        } else {
            comm.ctrl.recv_bytes(&total_n, sizeof(total_n));
        }
        size_t local_n = (size_t)(total_n / (uint64_t)comm.tp_size);
        float* d_local = alloc_dev<float>(local_n);
        if (comm.tp_rank == 0) {
            cuda_check(cudaMemcpy(d_local, full_tmp.data(), local_n * sizeof(float), cudaMemcpyHostToDevice), "f32_shard_r0");
        }
        ensure_xfer_stage();
        for (int r = 1; r < comm.tp_size; ++r) {
            if (comm.tp_rank == 0) {
                cuda_check(cudaMemcpy(d_xfer_stage, full_tmp.data() + (size_t)r * local_n, local_n * sizeof(float), cudaMemcpyHostToDevice), "f32_shard_stage");
            }
            float* bbuf = (comm.tp_rank == r) ? d_local : reinterpret_cast<float*>(d_xfer_stage);
            comm.broadcast_f32(bbuf, local_n, 0, stream);
            cuda_check(cudaStreamSynchronize(stream), "f32_shard_sync");
        }
        return d_local;
    }

    CudaWeightBuf load_weight_row_sharded(const GgufFile& gf, const std::string& name) {
        if (comm.tp_size <= 1) return load_weight_required(gf, name, 0, false);
        WireWeightMeta meta{};
        const uint8_t* src_base = nullptr;
        size_t src_total_bytes = 0;
        bool is_f16 = false;
        if (comm.tp_rank == 0) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            meta.cols = ti.dims.size() >= 1 ? (uint32_t)ti.dims[0] : 0;
            meta.rows = ti.dims.size() >= 2 ? (uint32_t)ti.dims[1] : 1;
            is_f16 = (ti.type == GgmlType::F16);
            meta.type = is_f16 ? (uint32_t)GgmlType::F32 : (uint32_t)ti.type;
            meta.group_stride_bytes = is_f16 ? (meta.cols * (uint32_t)sizeof(float)) : (uint32_t)ggml_row_nbytes(ti.type, meta.cols);
            meta.nbytes = (uint64_t)meta.rows * (uint64_t)meta.group_stride_bytes;
            comm.ctrl.broadcast_bytes(&meta, sizeof(meta));
            src_base = gf.tensor_data(name);
            src_total_bytes = ti.nbytes;
        } else {
            comm.ctrl.recv_bytes(&meta, sizeof(meta));
        }
        uint32_t local_rows = meta.rows / (uint32_t)comm.tp_size;
        size_t my_bytes = (size_t)local_rows * (size_t)meta.group_stride_bytes;
        uint8_t* d_local = alloc_dev<uint8_t>(my_bytes);
        std::vector<float> f16_tmp;
        if (comm.tp_rank == 0) {
            if (is_f16) {
                f16_tmp.resize((size_t)local_rows * (size_t)meta.cols);
                dequant_row_fp32(GgmlType::F16, src_base, f16_tmp.data(), f16_tmp.size());
                cuda_check(cudaMemcpy(d_local, f16_tmp.data(), my_bytes, cudaMemcpyHostToDevice), "row_shard_r0_f16");
            } else {
                cuda_check(cudaMemcpy(d_local, src_base, my_bytes, cudaMemcpyHostToDevice), "row_shard_r0");
            }
        }
        ensure_xfer_stage();
        for (int r = 1; r < comm.tp_size; ++r) {
            size_t off = 0;
            while (off < my_bytes) {
                size_t chunk = std::min<size_t>(xfer_stage_bytes, my_bytes - off);
                if (comm.tp_rank == 0) {
                    if (is_f16) {
                        size_t elems = chunk / sizeof(float);
                        size_t f16_off = ((size_t)r * (size_t)local_rows * (size_t)meta.cols + off / sizeof(float)) * sizeof(uint16_t);
                        f16_tmp.resize(elems);
                        dequant_row_fp32(GgmlType::F16, src_base + f16_off, f16_tmp.data(), elems);
                        cuda_check(cudaMemcpy(d_xfer_stage, f16_tmp.data(), chunk, cudaMemcpyHostToDevice), "row_shard_stage_f16");
                    } else {
                        cuda_check(cudaMemcpy(d_xfer_stage, src_base + (size_t)r * my_bytes + off, chunk, cudaMemcpyHostToDevice), "row_shard_stage");
                    }
                }
                void* bbuf = (comm.tp_rank == r) ? static_cast<void*>(d_local + off) : static_cast<void*>(d_xfer_stage);
                comm.broadcast_u8(bbuf, chunk, 0, stream);
                cuda_check(cudaStreamSynchronize(stream), "row_shard_sync");
                off += chunk;
            }
        }
        if (comm.tp_rank == 0 && src_base && src_total_bytes > 0) drop_mmap_pages(src_base, src_total_bytes);
        CudaWeightBuf wb;
        wb.ptr = d_local;
        wb.owned = true;
        wb.type = (GgmlType)meta.type;
        wb.rows = local_rows;
        wb.cols = meta.cols;
        return wb;
    }

    CudaWeightBuf load_weight_col_sharded(const GgufFile& gf, const std::string& name) {
        if (comm.tp_size <= 1) return load_weight_required(gf, name, 0, false);
        WireWeightMeta meta{};
        const uint8_t* src_base = nullptr;
        size_t src_total_bytes = 0;
        bool is_f16 = false;
        if (comm.tp_rank == 0) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            meta.cols = ti.dims.size() >= 1 ? (uint32_t)ti.dims[0] : 0;
            meta.rows = ti.dims.size() >= 2 ? (uint32_t)ti.dims[1] : 1;
            is_f16 = (ti.type == GgmlType::F16);
            meta.type = is_f16 ? (uint32_t)GgmlType::F32 : (uint32_t)ti.type;
            meta.group_stride_bytes = is_f16 ? (meta.cols * (uint32_t)sizeof(float)) : (uint32_t)ggml_row_nbytes(ti.type, meta.cols);
            meta.nbytes = (uint64_t)meta.rows * (uint64_t)meta.group_stride_bytes;
            comm.ctrl.broadcast_bytes(&meta, sizeof(meta));
            src_base = gf.tensor_data(name);
            src_total_bytes = ti.nbytes;
        } else {
            comm.ctrl.recv_bytes(&meta, sizeof(meta));
        }
        uint32_t local_cols = meta.cols / (uint32_t)comm.tp_size;
        size_t full_rb = (size_t)meta.group_stride_bytes;
        size_t local_rb = full_rb / (size_t)comm.tp_size;
        size_t my_bytes = (size_t)meta.rows * local_rb;
        uint8_t* d_local = alloc_dev<uint8_t>(my_bytes);
        std::vector<uint8_t> packed;
        auto pack_rank = [&](int r) {
            packed.resize(my_bytes);
            if (is_f16) {
                size_t full_f16_rb = (size_t)meta.cols * sizeof(uint16_t);
                size_t col_off_f16 = (size_t)r * (size_t)local_cols * sizeof(uint16_t);
                for (uint32_t row = 0; row < meta.rows; ++row) {
                    dequant_row_fp32(GgmlType::F16, src_base + (size_t)row * full_f16_rb + col_off_f16,
                                     reinterpret_cast<float*>(packed.data() + (size_t)row * local_rb), local_cols);
                }
            } else {
                size_t col_off_b = (size_t)r * local_rb;
                for (uint32_t row = 0; row < meta.rows; ++row) {
                    std::memcpy(packed.data() + (size_t)row * local_rb,
                                src_base + (size_t)row * full_rb + col_off_b, local_rb);
                }
            }
        };
        if (comm.tp_rank == 0) {
            pack_rank(0);
            cuda_check(cudaMemcpy(d_local, packed.data(), my_bytes, cudaMemcpyHostToDevice), "col_shard_r0");
        }
        ensure_xfer_stage();
        for (int r = 1; r < comm.tp_size; ++r) {
            if (comm.tp_rank == 0) pack_rank(r);
            size_t off = 0;
            while (off < my_bytes) {
                size_t chunk = std::min<size_t>(xfer_stage_bytes, my_bytes - off);
                if (comm.tp_rank == 0) {
                    cuda_check(cudaMemcpy(d_xfer_stage, packed.data() + off, chunk, cudaMemcpyHostToDevice), "col_shard_stage");
                }
                void* bbuf = (comm.tp_rank == r) ? static_cast<void*>(d_local + off) : static_cast<void*>(d_xfer_stage);
                comm.broadcast_u8(bbuf, chunk, 0, stream);
                cuda_check(cudaStreamSynchronize(stream), "col_shard_sync");
                off += chunk;
            }
        }
        if (comm.tp_rank == 0 && src_base && src_total_bytes > 0) drop_mmap_pages(src_base, src_total_bytes);
        CudaWeightBuf wb;
        wb.ptr = d_local;
        wb.owned = true;
        wb.type = (GgmlType)meta.type;
        wb.rows = meta.rows;
        wb.cols = local_cols;
        return wb;
    }

    CudaWeightBuf load_weight_row_range_sharded(const GgufFile& gf, const std::string& name, uint32_t align_rows) {
        if (comm.tp_size <= 1) return load_weight_required(gf, name, 0, false);
        WireWeightMeta meta{};
        const uint8_t* src_base = nullptr;
        size_t src_total_bytes = 0;
        bool is_f16 = false;
        if (comm.tp_rank == 0) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            meta.cols = ti.dims.size() >= 1 ? (uint32_t)ti.dims[0] : 0;
            meta.rows = ti.dims.size() >= 2 ? (uint32_t)ti.dims[1] : 1;
            is_f16 = (ti.type == GgmlType::F16);
            meta.type = is_f16 ? (uint32_t)GgmlType::F32 : (uint32_t)ti.type;
            meta.group_stride_bytes = is_f16 ? (meta.cols * (uint32_t)sizeof(float)) : (uint32_t)ggml_row_nbytes(ti.type, meta.cols);
            meta.nbytes = (uint64_t)meta.rows * (uint64_t)meta.group_stride_bytes;
            comm.ctrl.broadcast_bytes(&meta, sizeof(meta));
            src_base = gf.tensor_data(name);
            src_total_bytes = ti.nbytes;
        } else {
            comm.ctrl.recv_bytes(&meta, sizeof(meta));
        }
        auto range_for = [&](int r, uint32_t& start_r, uint32_t& count_r) {
            uint32_t blocks = meta.rows / align_rows;
            uint32_t base_b = blocks / (uint32_t)comm.tp_size;
            uint32_t rem_b = blocks % (uint32_t)comm.tp_size;
            uint32_t sb = (uint32_t)r * base_b + std::min<uint32_t>((uint32_t)r, rem_b);
            uint32_t cb = base_b + ((uint32_t)r < rem_b ? 1u : 0u);
            start_r = sb * align_rows;
            count_r = cb * align_rows;
        };
        uint32_t my_start = 0, my_rows = 0;
        range_for(comm.tp_rank, my_start, my_rows);
        size_t my_bytes = (size_t)my_rows * (size_t)meta.group_stride_bytes;
        uint8_t* d_local = alloc_dev<uint8_t>(my_bytes);
        std::vector<float> f16_tmp;
        if (comm.tp_rank == 0 && my_bytes > 0) {
            if (is_f16) {
                f16_tmp.resize((size_t)my_rows * (size_t)meta.cols);
                dequant_row_fp32(GgmlType::F16, src_base + (size_t)my_start * (size_t)meta.cols * sizeof(uint16_t),
                                 f16_tmp.data(), f16_tmp.size());
                cuda_check(cudaMemcpy(d_local, f16_tmp.data(), my_bytes, cudaMemcpyHostToDevice), "row_rng_r0_f16");
            } else {
                cuda_check(cudaMemcpy(d_local, src_base + (size_t)my_start * (size_t)meta.group_stride_bytes, my_bytes, cudaMemcpyHostToDevice), "row_rng_r0");
            }
        }
        ensure_xfer_stage();
        for (int r = 1; r < comm.tp_size; ++r) {
            uint32_t rs = 0, rc = 0;
            range_for(r, rs, rc);
            size_t rbytes = (size_t)rc * (size_t)meta.group_stride_bytes;
            size_t off = 0;
            while (off < rbytes) {
                size_t chunk = std::min<size_t>(xfer_stage_bytes, rbytes - off);
                if (comm.tp_rank == 0) {
                    if (is_f16) {
                        size_t elems = chunk / sizeof(float);
                        size_t f16_off = ((size_t)rs * (size_t)meta.cols + off / sizeof(float)) * sizeof(uint16_t);
                        f16_tmp.resize(elems);
                        dequant_row_fp32(GgmlType::F16, src_base + f16_off, f16_tmp.data(), elems);
                        cuda_check(cudaMemcpy(d_xfer_stage, f16_tmp.data(), chunk, cudaMemcpyHostToDevice), "row_rng_stage_f16");
                    } else {
                        cuda_check(cudaMemcpy(d_xfer_stage, src_base + (size_t)rs * (size_t)meta.group_stride_bytes + off, chunk, cudaMemcpyHostToDevice), "row_rng_stage");
                    }
                }
                void* bbuf = (comm.tp_rank == r) ? static_cast<void*>(d_local + off) : static_cast<void*>(d_xfer_stage);
                comm.broadcast_u8(bbuf, chunk, 0, stream);
                cuda_check(cudaStreamSynchronize(stream), "row_rng_sync");
                off += chunk;
            }
        }
        if (comm.tp_rank == 0 && src_base && src_total_bytes > 0) drop_mmap_pages(src_base, src_total_bytes);
        CudaWeightBuf wb;
        wb.ptr = d_local;
        wb.owned = true;
        wb.type = (GgmlType)meta.type;
        wb.rows = my_rows;
        wb.cols = meta.cols;
        return wb;
    }

    CudaWeightBuf load_weight_col_range_sharded(const GgufFile& gf, const std::string& name, uint32_t align_cols) {
        if (comm.tp_size <= 1) return load_weight_required(gf, name, 0, false);
        WireWeightMeta meta{};
        const uint8_t* src_base = nullptr;
        size_t src_total_bytes = 0;
        bool is_f16 = false;
        if (comm.tp_rank == 0) {
            if (!gf.has_tensor(name)) throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: " + name);
            const auto& ti = gf.tensor(name);
            meta.cols = ti.dims.size() >= 1 ? (uint32_t)ti.dims[0] : 0;
            meta.rows = ti.dims.size() >= 2 ? (uint32_t)ti.dims[1] : 1;
            is_f16 = (ti.type == GgmlType::F16);
            meta.type = is_f16 ? (uint32_t)GgmlType::F32 : (uint32_t)ti.type;
            meta.group_stride_bytes = is_f16 ? (meta.cols * (uint32_t)sizeof(float)) : (uint32_t)ggml_row_nbytes(ti.type, meta.cols);
            meta.nbytes = (uint64_t)meta.rows * (uint64_t)meta.group_stride_bytes;
            comm.ctrl.broadcast_bytes(&meta, sizeof(meta));
            src_base = gf.tensor_data(name);
            src_total_bytes = ti.nbytes;
        } else {
            comm.ctrl.recv_bytes(&meta, sizeof(meta));
        }
        auto range_for = [&](int r, uint32_t& start_c, uint32_t& count_c) {
            uint32_t blocks = meta.cols / align_cols;
            uint32_t base_b = blocks / (uint32_t)comm.tp_size;
            uint32_t rem_b = blocks % (uint32_t)comm.tp_size;
            uint32_t sb = (uint32_t)r * base_b + std::min<uint32_t>((uint32_t)r, rem_b);
            uint32_t cb = base_b + ((uint32_t)r < rem_b ? 1u : 0u);
            start_c = sb * align_cols;
            count_c = cb * align_cols;
        };
        uint32_t my_start = 0, my_cols = 0;
        range_for(comm.tp_rank, my_start, my_cols);
        size_t full_rb = (size_t)meta.group_stride_bytes;
        size_t my_rb = is_f16 ? ((size_t)my_cols * sizeof(float)) : ggml_row_nbytes((GgmlType)meta.type, my_cols);
        size_t my_bytes = (size_t)meta.rows * my_rb;
        uint8_t* d_local = alloc_dev<uint8_t>(my_bytes);
        std::vector<uint8_t> packed;
        auto pack_rank = [&](int r) -> size_t {
            uint32_t cs = 0, cc = 0;
            range_for(r, cs, cc);
            size_t r_rb = is_f16 ? ((size_t)cc * sizeof(float)) : ggml_row_nbytes((GgmlType)meta.type, cc);
            size_t rbytes = (size_t)meta.rows * r_rb;
            packed.resize(rbytes);
            if (is_f16) {
                size_t full_f16_rb = (size_t)meta.cols * sizeof(uint16_t);
                size_t col_off_f16 = (size_t)cs * sizeof(uint16_t);
                for (uint32_t row = 0; row < meta.rows; ++row) {
                    dequant_row_fp32(GgmlType::F16, src_base + (size_t)row * full_f16_rb + col_off_f16,
                                     reinterpret_cast<float*>(packed.data() + (size_t)row * r_rb), cc);
                }
            } else {
                size_t col_off_b = ggml_row_nbytes((GgmlType)meta.type, cs);
                for (uint32_t row = 0; row < meta.rows; ++row) {
                    std::memcpy(packed.data() + (size_t)row * r_rb,
                                src_base + (size_t)row * full_rb + col_off_b, r_rb);
                }
            }
            return rbytes;
        };
        if (comm.tp_rank == 0) {
            pack_rank(0);
            if (my_bytes > 0) cuda_check(cudaMemcpy(d_local, packed.data(), my_bytes, cudaMemcpyHostToDevice), "col_rng_r0");
        }
        ensure_xfer_stage();
        for (int r = 1; r < comm.tp_size; ++r) {
            uint32_t cs = 0, cc = 0;
            range_for(r, cs, cc);
            size_t r_rb = is_f16 ? ((size_t)cc * sizeof(float)) : ggml_row_nbytes((GgmlType)meta.type, cc);
            size_t rbytes = (size_t)meta.rows * r_rb;
            if (comm.tp_rank == 0) pack_rank(r);
            size_t off = 0;
            while (off < rbytes) {
                size_t chunk = std::min<size_t>(xfer_stage_bytes, rbytes - off);
                if (comm.tp_rank == 0) {
                    cuda_check(cudaMemcpy(d_xfer_stage, packed.data() + off, chunk, cudaMemcpyHostToDevice), "col_rng_stage");
                }
                void* bbuf = (comm.tp_rank == r) ? static_cast<void*>(d_local + off) : static_cast<void*>(d_xfer_stage);
                comm.broadcast_u8(bbuf, chunk, 0, stream);
                cuda_check(cudaStreamSynchronize(stream), "col_rng_sync");
                off += chunk;
            }
        }
        if (comm.tp_rank == 0 && src_base && src_total_bytes > 0) drop_mmap_pages(src_base, src_total_bytes);
        CudaWeightBuf wb;
        wb.ptr = d_local;
        wb.owned = true;
        wb.type = (GgmlType)meta.type;
        wb.rows = meta.rows;
        wb.cols = my_cols;
        return wb;
    }

    static void st_to_f32(const std::string& dtype, const uint8_t* src, float* dst, size_t n) {
        if (dtype == "F32") {
            std::memcpy(dst, src, n * sizeof(float));
        } else if (dtype == "BF16") {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) {
                uint32_t bits = (uint32_t)p[i] << 16;
                std::memcpy(&dst[i], &bits, sizeof(float));
            }
        } else if (dtype == "F16") {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) {
                __half_raw hr;
                hr.x = p[i];
                dst[i] = __half2float(__half(hr));
            }
        } else {
            throw std::runtime_error("Unsupported safetensors float dtype: " + dtype);
        }
    }

    void send_u8_to_rank(int dst_rank, const uint8_t* h_src, uint8_t* d_dst, size_t nbytes) {
        ensure_xfer_stage();
        size_t off = 0;
        while (off < nbytes) {
            size_t chunk = std::min<size_t>(xfer_stage_bytes, nbytes - off);
            if (comm.tp_rank == 0) {
                cuda_check(cudaMemcpy(d_xfer_stage, h_src + off, chunk, cudaMemcpyHostToDevice), "st_xfer_stage");
            }
            void* bbuf = (comm.tp_rank == dst_rank) ? static_cast<void*>(d_dst + off) : static_cast<void*>(d_xfer_stage);
            comm.broadcast_u8(bbuf, chunk, 0, stream);
            cuda_check(cudaStreamSynchronize(stream), "st_xfer_sync");
            off += chunk;
        }
    }

    void bcast_u8_from_host(const uint8_t* h_src, uint8_t* d_dst, size_t nbytes) {
        if (comm.tp_size <= 1) {
            if (nbytes > 0) cuda_check(cudaMemcpy(d_dst, h_src, nbytes, cudaMemcpyHostToDevice), "st_h2d");
            return;
        }
        if (comm.tp_rank == 0 && nbytes > 0) {
            cuda_check(cudaMemcpy(d_dst, h_src, nbytes, cudaMemcpyHostToDevice), "st_bcast_h2d");
        }
        size_t off = 0;
        while (off < nbytes) {
            size_t chunk = std::min<size_t>(xfer_stage_bytes, nbytes - off);
            comm.broadcast_u8(d_dst + off, chunk, 0, stream);
            cuda_check(cudaStreamSynchronize(stream), "st_bcast_sync");
            off += chunk;
        }
    }

    float* load_st_f32(const ShardedSafetensors& st, const std::string& name, bool replicate_tp) {
        uint64_t n = 0;
        std::vector<float> tmp;
        if (comm.tp_size <= 1 || comm.tp_rank == 0) {
            const auto& m = st.info(name);
            n = 1;
            for (int64_t d : m.shape) n *= (uint64_t)d;
            std::vector<uint8_t> raw(m.nbytes);
            st.read_into(name, raw.data(), raw.size());
            tmp.resize((size_t)n);
            st_to_f32(m.dtype, raw.data(), tmp.data(), (size_t)n);
            if (replicate_tp && comm.tp_size > 1) comm.ctrl.broadcast_bytes(&n, sizeof(n));
        } else if (replicate_tp) {
            comm.ctrl.recv_bytes(&n, sizeof(n));
        }
        float* d = alloc_dev<float>((size_t)n);
        if (replicate_tp && comm.tp_size > 1) {
            bcast_u8_from_host(reinterpret_cast<const uint8_t*>(tmp.data()), reinterpret_cast<uint8_t*>(d), (size_t)n * sizeof(float));
        } else if (n > 0) {
            cuda_check(cudaMemcpy(d, tmp.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice), "load_st_f32");
        }
        return d;
    }

    float* load_st_f32_sharded(const ShardedSafetensors& st, const std::string& name) {
        if (comm.tp_size <= 1) return load_st_f32(st, name, false);
        uint64_t full_n = 0;
        std::vector<float> full;
        if (comm.tp_rank == 0) {
            const auto& m = st.info(name);
            full_n = 1;
            for (int64_t d : m.shape) full_n *= (uint64_t)d;
            std::vector<uint8_t> raw(m.nbytes);
            st.read_into(name, raw.data(), raw.size());
            full.resize((size_t)full_n);
            st_to_f32(m.dtype, raw.data(), full.data(), (size_t)full_n);
            comm.ctrl.broadcast_bytes(&full_n, sizeof(full_n));
        } else {
            comm.ctrl.recv_bytes(&full_n, sizeof(full_n));
        }
        size_t local_n = (size_t)(full_n / (uint64_t)comm.tp_size);
        float* d = alloc_dev<float>(local_n);
        if (comm.tp_rank == 0 && local_n > 0) {
            cuda_check(cudaMemcpy(d, full.data(), local_n * sizeof(float), cudaMemcpyHostToDevice), "st_f32_shard_r0");
        }
        for (int r = 1; r < comm.tp_size; ++r) {
            const uint8_t* src = (comm.tp_rank == 0) ? reinterpret_cast<const uint8_t*>(full.data() + (size_t)r * local_n) : nullptr;
            send_u8_to_rank(r, src, reinterpret_cast<uint8_t*>(d), local_n * sizeof(float));
        }
        return d;
    }

    float* load_st_engram_gate(const ShardedSafetensors& st, const std::string& k_name, const std::string& q_name) {
        uint64_t n = 0;
        std::vector<float> prod;
        if (comm.tp_size <= 1 || comm.tp_rank == 0) {
            const auto& mk = st.info(k_name);
            const auto& mq = st.info(q_name);
            n = 1;
            for (int64_t d : mk.shape) n *= (uint64_t)d;
            std::vector<uint8_t> rk(mk.nbytes), rq(mq.nbytes);
            st.read_into(k_name, rk.data(), rk.size());
            st.read_into(q_name, rq.data(), rq.size());
            std::vector<float> fk((size_t)n), fq((size_t)n);
            st_to_f32(mk.dtype, rk.data(), fk.data(), (size_t)n);
            st_to_f32(mq.dtype, rq.data(), fq.data(), (size_t)n);
            prod.resize((size_t)n);
            for (size_t i = 0; i < (size_t)n; ++i) prod[i] = fk[i] * fq[i];
            if (comm.tp_size > 1) comm.ctrl.broadcast_bytes(&n, sizeof(n));
        } else {
            comm.ctrl.recv_bytes(&n, sizeof(n));
        }
        float* d = alloc_dev<float>((size_t)n);
        bcast_u8_from_host(reinterpret_cast<const uint8_t*>(prod.data()), reinterpret_cast<uint8_t*>(d), (size_t)n * sizeof(float));
        return d;
    }

    static uint16_t f32_to_bf16_host(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (uint16_t)(u >> 16);
    }

    CudaWeightBuf load_st_dense(const ShardedSafetensors& st, const std::string& name, bool replicate_tp) {
        uint32_t dims[2] = {0, 0};
        std::vector<uint16_t> tmp_bf16;
        if (comm.tp_size <= 1 || comm.tp_rank == 0) {
            const auto& m = st.info(name);
            if (m.shape.size() != 2) throw std::runtime_error("Expected 2D dense tensor: " + name);
            dims[0] = (uint32_t)m.shape[0];
            dims[1] = (uint32_t)m.shape[1];
            size_t total = (size_t)dims[0] * (size_t)dims[1];
            tmp_bf16.resize(total);
            if (m.dtype == "BF16") {
                st.read_into(name, tmp_bf16.data(), total * sizeof(uint16_t));
            } else {
                std::vector<uint8_t> raw(m.nbytes);
                st.read_into(name, raw.data(), raw.size());
                std::vector<float> tmp_f32(total);
                st_to_f32(m.dtype, raw.data(), tmp_f32.data(), total);
                for (size_t i = 0; i < total; ++i) tmp_bf16[i] = f32_to_bf16_host(tmp_f32[i]);
            }
            if (replicate_tp && comm.tp_size > 1) comm.ctrl.broadcast_bytes(dims, sizeof(dims));
        } else if (replicate_tp) {
            comm.ctrl.recv_bytes(dims, sizeof(dims));
        }
        size_t total = (size_t)dims[0] * (size_t)dims[1];
        uint16_t* d = alloc_dev<uint16_t>(total);
        if (replicate_tp && comm.tp_size > 1) {
            bcast_u8_from_host(reinterpret_cast<const uint8_t*>(tmp_bf16.data()), reinterpret_cast<uint8_t*>(d), total * sizeof(uint16_t));
        } else if (total > 0) {
            cuda_check(cudaMemcpy(d, tmp_bf16.data(), total * sizeof(uint16_t), cudaMemcpyHostToDevice), "load_st_dense");
        }
        CudaWeightBuf wb;
        wb.ptr = reinterpret_cast<const uint8_t*>(d);
        wb.owned = true;
        wb.type = GgmlType::BF16;
        wb.rows = dims[0];
        wb.cols = dims[1];
        return wb;
    }

    static void repack_trellis_n_major(std::vector<uint8_t>& buf, uint32_t tiles_k, uint32_t tiles_n, uint32_t bits) {
        size_t tile_bytes = (size_t)bits * 16u;
        size_t blk_bytes = 8u * tile_bytes;
        uint32_t n_blocks = tiles_n >> 3;
        std::vector<uint8_t> out(buf.size());
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            size_t dst_base = (size_t)nb * (size_t)tiles_k * blk_bytes;
            size_t src_col = (size_t)nb * blk_bytes;
            size_t src_row_stride = (size_t)tiles_n * tile_bytes;
            for (uint32_t tk = 0; tk < tiles_k; ++tk) {
                std::memcpy(out.data() + dst_base + (size_t)tk * blk_bytes,
                            buf.data() + (size_t)tk * src_row_stride + src_col, blk_bytes);
            }
        }
        buf.swap(out);
    }

    CudaWeightBuf load_st_exl3(const ShardedSafetensors& st, const std::string& prefix, bool replicate_tp) {
        uint32_t hdr[3] = {0, 0, 0};
        std::vector<uint8_t> h_trellis, h_suh, h_svh;
        if (comm.tp_size <= 1 || comm.tp_rank == 0) {
            const auto& mt = st.info(prefix + ".trellis");
            if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + prefix);
            hdr[0] = (uint32_t)(mt.shape[1] * 16);
            hdr[1] = (uint32_t)(mt.shape[0] * 16);
            hdr[2] = exl3_bits_x2_from_trellis_dim2(mt.shape[2], prefix + ".trellis");
            h_trellis.resize(mt.nbytes);
            st.read_into(prefix + ".trellis", h_trellis.data(), h_trellis.size());
            h_suh.resize((size_t)hdr[1] * sizeof(uint16_t));
            st.read_into(prefix + ".suh", h_suh.data(), h_suh.size());
            h_svh.resize((size_t)hdr[0] * sizeof(uint16_t));
            st.read_into(prefix + ".svh", h_svh.data(), h_svh.size());
            if (replicate_tp && comm.tp_size > 1) comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
        } else if (replicate_tp) {
            comm.ctrl.recv_bytes(hdr, sizeof(hdr));
        }
        uint32_t N = hdr[0], K = hdr[1], bits = hdr[2];
        size_t t_bytes = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(bits * 16);
        bool use_n_major = false;
        if (use_n_major && (comm.tp_size <= 1 || comm.tp_rank == 0)) {
            repack_trellis_n_major(h_trellis, K / 16u, N / 16u, bits);
        }
        uint8_t* d_t = alloc_dev<uint8_t>(t_bytes);
        uint16_t* d_suh = alloc_dev<uint16_t>(K);
        uint16_t* d_svh = alloc_dev<uint16_t>(N);
        if (replicate_tp && comm.tp_size > 1) {
            bcast_u8_from_host(h_trellis.data(), d_t, t_bytes);
            bcast_u8_from_host(h_suh.data(), reinterpret_cast<uint8_t*>(d_suh), (size_t)K * sizeof(uint16_t));
            bcast_u8_from_host(h_svh.data(), reinterpret_cast<uint8_t*>(d_svh), (size_t)N * sizeof(uint16_t));
        } else {
            cuda_check(cudaMemcpy(d_t, h_trellis.data(), t_bytes, cudaMemcpyHostToDevice), "exl3_t");
            cuda_check(cudaMemcpy(d_suh, h_suh.data(), (size_t)K * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_suh");
            cuda_check(cudaMemcpy(d_svh, h_svh.data(), (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_svh");
        }
        CudaWeightBuf wb;
        wb.ptr = d_t;
        wb.owned = true;
        wb.rows = N;
        wb.cols = K;
        wb.exl3_bits = bits;
        wb.exl3_n_major = use_n_major;
        wb.exl3_suh = d_suh;
        wb.exl3_svh = d_svh;
        return wb;
    }

    CudaWeightBuf load_st_exl3_row_sharded(const ShardedSafetensors& st, const std::string& prefix) {
        if (comm.tp_size <= 1) return load_st_exl3(st, prefix, false);
        uint32_t hdr[3] = {0, 0, 0};
        std::vector<uint8_t> full_t, h_suh, full_svh;
        if (comm.tp_rank == 0) {
            const auto& mt = st.info(prefix + ".trellis");
            if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + prefix);
            hdr[0] = (uint32_t)(mt.shape[1] * 16);
            hdr[1] = (uint32_t)(mt.shape[0] * 16);
            hdr[2] = exl3_bits_x2_from_trellis_dim2(mt.shape[2], prefix + ".trellis");
            comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
            full_t.resize(mt.nbytes);
            st.read_into(prefix + ".trellis", full_t.data(), full_t.size());
            h_suh.resize((size_t)hdr[1] * sizeof(uint16_t));
            st.read_into(prefix + ".suh", h_suh.data(), h_suh.size());
            full_svh.resize((size_t)hdr[0] * sizeof(uint16_t));
            st.read_into(prefix + ".svh", full_svh.data(), full_svh.size());
        } else {
            comm.ctrl.recv_bytes(hdr, sizeof(hdr));
        }
        uint32_t full_N = hdr[0], K = hdr[1], bits = hdr[2];
        uint32_t local_N = full_N / (uint32_t)comm.tp_size;
        uint32_t tk_cnt = K / 16u;
        uint32_t full_tn = full_N / 16u;
        uint32_t local_tn = local_N / 16u;
        size_t tile_bytes = (size_t)bits * 16u;
        size_t local_t_bytes = (size_t)tk_cnt * (size_t)local_tn * tile_bytes;

        uint8_t* d_t = alloc_dev<uint8_t>(local_t_bytes);
        uint16_t* d_suh = alloc_dev<uint16_t>(K);
        uint16_t* d_svh = alloc_dev<uint16_t>(local_N);

        bcast_u8_from_host(h_suh.data(), reinterpret_cast<uint8_t*>(d_suh), (size_t)K * sizeof(uint16_t));

        bool use_n_major = false;
        std::vector<uint8_t> packed;
        auto pack_rank = [&](int r) {
            packed.resize(local_t_bytes);
            size_t row_bytes = (size_t)local_tn * tile_bytes;
            size_t full_row_bytes = (size_t)full_tn * tile_bytes;
            size_t col_off = (size_t)r * row_bytes;
            if (use_n_major) {
                size_t blk_bytes = 8u * tile_bytes;
                uint32_t n_blocks = local_tn >> 3;
                for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                    size_t dst_base = (size_t)nb * (size_t)tk_cnt * blk_bytes;
                    size_t src_col = col_off + (size_t)nb * blk_bytes;
                    for (uint32_t tk = 0; tk < tk_cnt; ++tk) {
                        std::memcpy(packed.data() + dst_base + (size_t)tk * blk_bytes,
                                    full_t.data() + (size_t)tk * full_row_bytes + src_col, blk_bytes);
                    }
                }
            } else {
                for (uint32_t tk = 0; tk < tk_cnt; ++tk) {
                    std::memcpy(packed.data() + (size_t)tk * row_bytes,
                                full_t.data() + (size_t)tk * full_row_bytes + col_off, row_bytes);
                }
            }
        };
        if (comm.tp_rank == 0) {
            pack_rank(0);
            cuda_check(cudaMemcpy(d_t, packed.data(), local_t_bytes, cudaMemcpyHostToDevice), "exl3_row_r0");
            cuda_check(cudaMemcpy(d_svh, full_svh.data(), (size_t)local_N * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_svh_r0");
        }
        for (int r = 1; r < comm.tp_size; ++r) {
            if (comm.tp_rank == 0) pack_rank(r);
            send_u8_to_rank(r, comm.tp_rank == 0 ? packed.data() : nullptr, d_t, local_t_bytes);
            const uint8_t* svh_src = (comm.tp_rank == 0) ? (full_svh.data() + (size_t)r * local_N * sizeof(uint16_t)) : nullptr;
            send_u8_to_rank(r, svh_src, reinterpret_cast<uint8_t*>(d_svh), (size_t)local_N * sizeof(uint16_t));
        }

        CudaWeightBuf wb;
        wb.ptr = d_t;
        wb.owned = true;
        wb.rows = local_N;
        wb.cols = K;
        wb.exl3_bits = bits;
        wb.exl3_n_major = use_n_major;
        wb.exl3_suh = d_suh;
        wb.exl3_svh = d_svh;
        return wb;
    }

    CudaWeightBuf load_st_exl3_col_sharded(const ShardedSafetensors& st, const std::string& prefix) {
        if (comm.tp_size <= 1) return load_st_exl3(st, prefix, false);
        uint32_t hdr[3] = {0, 0, 0};
        std::vector<uint8_t> full_suh, h_svh;
        if (comm.tp_rank == 0) {
            const auto& mt = st.info(prefix + ".trellis");
            if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + prefix);
            hdr[0] = (uint32_t)(mt.shape[1] * 16);
            hdr[1] = (uint32_t)(mt.shape[0] * 16);
            hdr[2] = exl3_bits_x2_from_trellis_dim2(mt.shape[2], prefix + ".trellis");
            comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
            full_suh.resize((size_t)hdr[1] * sizeof(uint16_t));
            st.read_into(prefix + ".suh", full_suh.data(), full_suh.size());
            h_svh.resize((size_t)hdr[0] * sizeof(uint16_t));
            st.read_into(prefix + ".svh", h_svh.data(), h_svh.size());
        } else {
            comm.ctrl.recv_bytes(hdr, sizeof(hdr));
        }
        uint32_t N = hdr[0], full_K = hdr[1], bits = hdr[2];
        uint32_t local_K = full_K / (uint32_t)comm.tp_size;
        size_t local_t_bytes = (size_t)(local_K / 16u) * (size_t)(N / 16u) * (size_t)(bits * 16u);

        uint8_t* d_t = alloc_dev<uint8_t>(local_t_bytes);
        uint16_t* d_suh = alloc_dev<uint16_t>(local_K);
        uint16_t* d_svh = alloc_dev<uint16_t>(N);

        bcast_u8_from_host(h_svh.data(), reinterpret_cast<uint8_t*>(d_svh), (size_t)N * sizeof(uint16_t));

        bool use_n_major = false;
        std::vector<uint8_t> h_slice;
        if (comm.tp_rank == 0) {
            h_slice.resize(local_t_bytes);
            st.read_slice(prefix + ".trellis", 0, h_slice.data(), local_t_bytes);
            if (use_n_major) repack_trellis_n_major(h_slice, local_K / 16u, N / 16u, bits);
            cuda_check(cudaMemcpy(d_t, h_slice.data(), local_t_bytes, cudaMemcpyHostToDevice), "exl3_col_r0");
            cuda_check(cudaMemcpy(d_suh, full_suh.data(), (size_t)local_K * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_suh_r0");
        }
        for (int r = 1; r < comm.tp_size; ++r) {
            if (comm.tp_rank == 0) {
                h_slice.resize(local_t_bytes);
                st.read_slice(prefix + ".trellis", (size_t)r * local_t_bytes, h_slice.data(), local_t_bytes);
                if (use_n_major) repack_trellis_n_major(h_slice, local_K / 16u, N / 16u, bits);
            }
            send_u8_to_rank(r, comm.tp_rank == 0 ? h_slice.data() : nullptr, d_t, local_t_bytes);
            const uint8_t* suh_src = (comm.tp_rank == 0) ? (full_suh.data() + (size_t)r * local_K * sizeof(uint16_t)) : nullptr;
            send_u8_to_rank(r, suh_src, reinterpret_cast<uint8_t*>(d_suh), (size_t)local_K * sizeof(uint16_t));
        }

        CudaWeightBuf wb;
        wb.ptr = d_t;
        wb.owned = true;
        wb.rows = N;
        wb.cols = local_K;
        wb.exl3_bits = bits;
        wb.exl3_n_major = use_n_major;
        wb.exl3_suh = d_suh;
        wb.exl3_svh = d_svh;
        return wb;
    }

    CudaWeightBuf load_st_bf16_raw(const ShardedSafetensors& st, const std::string& name) {
        const auto& m = st.info(name);
        if (m.shape.size() != 2) throw std::runtime_error("Expected 2D tensor for bf16 raw: " + name);
        uint32_t rows = (uint32_t)m.shape[0];
        uint32_t cols = (uint32_t)m.shape[1];
        size_t total = (size_t)rows * (size_t)cols;
        std::vector<uint8_t> raw(m.nbytes);
        st.read_into(name, raw.data(), raw.size());
        std::vector<uint16_t> bf16(total);
        if (m.dtype == "BF16") {
            std::memcpy(bf16.data(), raw.data(), total * sizeof(uint16_t));
        } else if (m.dtype == "F16") {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < total; ++i) {
                __half_raw hr;
                hr.x = p[i];
                float fv = __half2float(__half(hr));
                uint32_t bits = 0;
                std::memcpy(&bits, &fv, sizeof(bits));
                bf16[i] = (uint16_t)(bits >> 16);
            }
        } else {
            throw std::runtime_error("Unsupported dtype for bf16 raw: " + m.dtype);
        }
        uint16_t* d = alloc_dev<uint16_t>(total);
        cuda_check(cudaMemcpy(d, bf16.data(), total * sizeof(uint16_t), cudaMemcpyHostToDevice), "load_st_bf16_raw");
        CudaWeightBuf wb;
        wb.ptr = reinterpret_cast<const uint8_t*>(d);
        wb.owned = true;
        wb.type = GgmlType::BF16;
        wb.rows = rows;
        wb.cols = cols;
        return wb;
    }

    std::vector<uint16_t> read_st_bf16_slice(const ShardedSafetensors& st, const std::string& name,
                                             uint32_t row_start, uint32_t row_count, uint32_t* out_cols = nullptr) {
        const auto& m = st.info(name);
        if (m.shape.size() != 2) throw std::runtime_error("Expected 2D tensor for bf16 row-sharded: " + name);
        uint32_t rows = (uint32_t)m.shape[0];
        uint32_t cols = (uint32_t)m.shape[1];
        if ((size_t)row_start + (size_t)row_count > (size_t)rows) {
            throw std::runtime_error("Row shard out of bounds for " + name);
        }
        if (out_cols) *out_cols = cols;
        size_t slice_elems = (size_t)row_count * (size_t)cols;
        size_t off_elems = (size_t)row_start * (size_t)cols;
        std::vector<uint8_t> raw(m.nbytes);
        st.read_into(name, raw.data(), raw.size());
        std::vector<uint16_t> bf16(slice_elems);
        if (m.dtype == "BF16") {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            std::memcpy(bf16.data(), p + off_elems, slice_elems * sizeof(uint16_t));
        } else if (m.dtype == "F16") {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data()) + off_elems;
            for (size_t i = 0; i < slice_elems; ++i) {
                __half_raw hr;
                hr.x = p[i];
                float fv = __half2float(__half(hr));
                uint32_t bits = 0;
                std::memcpy(&bits, &fv, sizeof(bits));
                bf16[i] = (uint16_t)(bits >> 16);
            }
        } else {
            throw std::runtime_error("Unsupported dtype for bf16 row-sharded: " + m.dtype);
        }
        return bf16;
    }

    CudaWeightBuf load_st_bf16_row_sharded(const ShardedSafetensors& st, const std::string& name,
                                           uint32_t row_start, uint32_t row_count) {
        uint32_t cols = 0;
        std::vector<uint16_t> bf16 = read_st_bf16_slice(st, name, row_start, row_count, &cols);
        uint16_t* d = alloc_dev<uint16_t>(bf16.size());
        cuda_check(cudaMemcpy(d, bf16.data(), bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "load_st_bf16_row_sharded");
        CudaWeightBuf wb;
        wb.ptr = reinterpret_cast<const uint8_t*>(d);
        wb.owned = true;
        wb.type = GgmlType::BF16;
        wb.rows = row_count;
        wb.cols = cols;
        return wb;
    }

    CudaWeightBuf load_st_exl3_groups(const ShardedSafetensors& st,
                                      const std::string& prefix_before_idx,
                                      const std::string& suffix_after_idx,
                                      uint32_t total_groups,
                                      bool shard_tp,
                                      bool replicate_tp = true) {
        uint32_t hdr[4] = {0, 0, 0, 0};
        std::vector<uint8_t> bits_arr;
        if (!replicate_tp || comm.tp_size <= 1 || comm.tp_rank == 0) {
            std::string p0 = prefix_before_idx + "0" + suffix_after_idx;
            const auto& mt = st.info(p0 + ".trellis");
            if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + p0);
            hdr[0] = (uint32_t)(mt.shape[1] * 16);
            hdr[1] = (uint32_t)(mt.shape[0] * 16);
            uint32_t b0 = exl3_bits_x2_from_trellis_dim2(mt.shape[2], p0 + ".trellis");
            uint32_t bmax = b0;
            bool is_mixed = false;
            bits_arr.resize(total_groups, static_cast<uint8_t>(b0));
            for (uint32_t g = 1u; g < total_groups; ++g) {
                std::string pg = prefix_before_idx + std::to_string(g) + suffix_after_idx;
                const auto& mg = st.info(pg + ".trellis");
                if (mg.shape.size() != 3 || (uint32_t)(mg.shape[1] * 16) != hdr[0] || (uint32_t)(mg.shape[0] * 16) != hdr[1]) {
                    throw std::runtime_error("Mismatched EXL3 trellis shape: " + pg);
                }
                uint32_t bg = exl3_bits_x2_from_trellis_dim2(mg.shape[2], pg + ".trellis");
                bits_arr[g] = static_cast<uint8_t>(bg);
                if (bg != b0) is_mixed = true;
                if (bg > bmax) bmax = bg;
            }
            hdr[2] = bmax;
            hdr[3] = is_mixed ? 1u : 0u;
            if (replicate_tp && comm.tp_size > 1) comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
        } else {
            comm.ctrl.recv_bytes(hdr, sizeof(hdr));
        }
        uint32_t N = hdr[0], K = hdr[1], bits = hdr[2];
        if (hdr[3] != 0u) {
            if (replicate_tp && comm.tp_size > 1) {
                if (comm.tp_rank == 0) {
                    comm.ctrl.broadcast_bytes(bits_arr.data(), total_groups);
                } else {
                    bits_arr.resize(total_groups);
                    comm.ctrl.recv_bytes(bits_arr.data(), total_groups);
                }
            }
            if (shard_tp && replicate_tp && comm.tp_size > 1) {
                throw std::runtime_error("Mixed-bit EXL3 EP sharding not supported via load_st_exl3_groups");
            }
            std::vector<uint64_t> offsets(total_groups, 0u);
            uint64_t total_t_bytes = 0u;
            for (uint32_t g = 0u; g < total_groups; ++g) {
                offsets[g] = total_t_bytes;
                total_t_bytes += (uint64_t)(K / 16u) * (uint64_t)(N / 16u) * (uint64_t)((uint32_t)bits_arr[g] * 16u);
            }
            uint8_t* d_t = alloc_dev<uint8_t>(static_cast<size_t>(total_t_bytes));
            uint16_t* d_suh = alloc_dev<uint16_t>((size_t)total_groups * K);
            uint16_t* d_svh = alloc_dev<uint16_t>((size_t)total_groups * N);
            uint8_t* d_bits = alloc_dev<uint8_t>((size_t)total_groups);
            uint64_t* d_offs = alloc_dev<uint64_t>((size_t)total_groups);
            std::vector<uint8_t> ht, hsu, hsv;
            if (!replicate_tp || comm.tp_size <= 1 || comm.tp_rank == 0) {
                ht.resize(static_cast<size_t>(total_t_bytes));
                hsu.resize((size_t)total_groups * K * sizeof(uint16_t));
                hsv.resize((size_t)total_groups * N * sizeof(uint16_t));
                uint32_t nthr = std::min<uint32_t>(4u, total_groups);
                run_parallel_workers(nthr, [&](uint32_t ti) {
                    for (uint32_t g = ti; g < total_groups; g += nthr) {
                        std::string pg = prefix_before_idx + std::to_string(g) + suffix_after_idx;
                        size_t gb = (size_t)(K / 16u) * (size_t)(N / 16u) * (size_t)((uint32_t)bits_arr[g] * 16u);
                        st.read_into(pg + ".trellis", ht.data() + offsets[g], gb);
                        st.read_into(pg + ".suh", hsu.data() + (size_t)g * K * sizeof(uint16_t), (size_t)K * sizeof(uint16_t));
                        st.read_into(pg + ".svh", hsv.data() + (size_t)g * N * sizeof(uint16_t), (size_t)N * sizeof(uint16_t));
                    }
                });
            }
            if (replicate_tp && comm.tp_size > 1) {
                bcast_u8_from_host(ht.data(), d_t, static_cast<size_t>(total_t_bytes));
                bcast_u8_from_host(hsu.data(), reinterpret_cast<uint8_t*>(d_suh), (size_t)total_groups * K * sizeof(uint16_t));
                bcast_u8_from_host(hsv.data(), reinterpret_cast<uint8_t*>(d_svh), (size_t)total_groups * N * sizeof(uint16_t));
            } else {
                cuda_check(cudaMemcpy(d_t, ht.data(), static_cast<size_t>(total_t_bytes), cudaMemcpyHostToDevice), "exl3_grp_mix_t");
                cuda_check(cudaMemcpy(d_suh, hsu.data(), (size_t)total_groups * K * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_grp_mix_suh");
                cuda_check(cudaMemcpy(d_svh, hsv.data(), (size_t)total_groups * N * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_grp_mix_svh");
            }
            cuda_check(cudaMemcpy(d_bits, bits_arr.data(), total_groups, cudaMemcpyHostToDevice), "exl3_grp_mix_bits");
            cuda_check(cudaMemcpy(d_offs, offsets.data(), total_groups * sizeof(uint64_t), cudaMemcpyHostToDevice), "exl3_grp_mix_offs");
            CudaWeightBuf wb;
            wb.ptr = d_t;
            wb.owned = true;
            wb.rows = N;
            wb.cols = K;
            wb.groups = total_groups;
            wb.group_stride_bytes = 0u;
            wb.e_start = 0u;
            wb.e_count = total_groups;
            wb.exl3_bits = bits;
            wb.exl3_suh = d_suh;
            wb.exl3_svh = d_svh;
            wb.exl3_exp_bits_x2 = d_bits;
            wb.exl3_exp_offsets = d_offs;
            return wb;
        }
        size_t one_t_bytes = (size_t)(K / 16u) * (size_t)(N / 16u) * (size_t)(bits * 16u);

        DsEpPlan plan = (shard_tp && replicate_tp) ? DsEpPlan::make((int)total_groups, comm.tp_size, comm.tp_rank)
                                                   : DsEpPlan::make((int)total_groups, 1, 0);

        uint8_t* d_t = alloc_dev<uint8_t>((size_t)plan.e_count * one_t_bytes);
        uint16_t* d_suh = alloc_dev<uint16_t>((size_t)plan.e_count * K);
        uint16_t* d_svh = alloc_dev<uint16_t>((size_t)plan.e_count * N);

        auto read_group_checked = [&](const std::string& tname, uint8_t* dst, size_t nbytes) {
            try {
                st.read_into(tname, dst, nbytes);
            } catch (const std::exception& e) {
                std::string shape_s = "unknown";
                if (st.has(tname)) shape_s = exl3_format_shape_str(st.info(tname).shape);
                throw std::runtime_error("EXL3 load failed for tensor '" + tname + "' shape=" + shape_s + ": " + e.what());
            }
        };

        auto parallel_read_range = [&](uint32_t g_start, uint32_t cnt, uint8_t* dst_t, uint8_t* dst_su, uint8_t* dst_sv) {
            uint32_t nthr = std::min<uint32_t>(4u, cnt);
            run_parallel_workers(nthr, [&](uint32_t ti) {
                for (uint32_t j = ti; j < cnt; j += nthr) {
                    std::string pg = prefix_before_idx + std::to_string(g_start + j) + suffix_after_idx;
                    read_group_checked(pg + ".trellis", dst_t + (size_t)j * one_t_bytes, one_t_bytes);
                    read_group_checked(pg + ".suh", dst_su + (size_t)j * K * sizeof(uint16_t), (size_t)K * sizeof(uint16_t));
                    read_group_checked(pg + ".svh", dst_sv + (size_t)j * N * sizeof(uint16_t), (size_t)N * sizeof(uint16_t));
                }
            });
        };

        if (!shard_tp || !replicate_tp) {
            std::vector<uint8_t> ht, hsu, hsv;
            if (!replicate_tp || comm.tp_size <= 1 || comm.tp_rank == 0) {
                ht.resize((size_t)total_groups * one_t_bytes);
                hsu.resize((size_t)total_groups * K * sizeof(uint16_t));
                hsv.resize((size_t)total_groups * N * sizeof(uint16_t));
                parallel_read_range(0u, total_groups, ht.data(), hsu.data(), hsv.data());
            }
            if (replicate_tp && comm.tp_size > 1) {
                bcast_u8_from_host(ht.data(), d_t, (size_t)total_groups * one_t_bytes);
                bcast_u8_from_host(hsu.data(), reinterpret_cast<uint8_t*>(d_suh), (size_t)total_groups * K * sizeof(uint16_t));
                bcast_u8_from_host(hsv.data(), reinterpret_cast<uint8_t*>(d_svh), (size_t)total_groups * N * sizeof(uint16_t));
            } else {
                cuda_check(cudaMemcpy(d_t, ht.data(), (size_t)total_groups * one_t_bytes, cudaMemcpyHostToDevice), "exl3_grp_local_t");
                cuda_check(cudaMemcpy(d_suh, hsu.data(), (size_t)total_groups * K * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_grp_local_suh");
                cuda_check(cudaMemcpy(d_svh, hsv.data(), (size_t)total_groups * N * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_grp_local_svh");
            }
        } else {
            std::vector<uint8_t> h_suh_blk, h_svh_blk, h_batch;
            uint32_t batch_g = std::max<uint32_t>(1u, (uint32_t)(xfer_stage_bytes / std::max<size_t>(1, one_t_bytes)));
            if (comm.tp_rank == 0) {
                h_suh_blk.resize((size_t)plan.e_count * K * sizeof(uint16_t));
                h_svh_blk.resize((size_t)plan.e_count * N * sizeof(uint16_t));
                for (uint32_t i = 0; i < plan.e_count; i += batch_g) {
                    uint32_t cnt = std::min<uint32_t>(batch_g, plan.e_count - i);
                    h_batch.resize((size_t)cnt * one_t_bytes);
                    parallel_read_range(plan.e_start + i, cnt, h_batch.data(),
                                        h_suh_blk.data() + (size_t)i * K * sizeof(uint16_t),
                                        h_svh_blk.data() + (size_t)i * N * sizeof(uint16_t));
                    cuda_check(cudaMemcpy(d_t + (size_t)i * one_t_bytes, h_batch.data(), h_batch.size(), cudaMemcpyHostToDevice), "exl3_grp_r0");
                }
                if (plan.e_count > 0) {
                    cuda_check(cudaMemcpy(d_suh, h_suh_blk.data(), h_suh_blk.size(), cudaMemcpyHostToDevice), "exl3_grp_suh_r0");
                    cuda_check(cudaMemcpy(d_svh, h_svh_blk.data(), h_svh_blk.size(), cudaMemcpyHostToDevice), "exl3_grp_svh_r0");
                }
            }
            for (int r = 1; r < comm.tp_size; ++r) {
                DsEpPlan rplan = DsEpPlan::make((int)total_groups, comm.tp_size, r);
                size_t r_suh_bytes = (size_t)rplan.e_count * K * sizeof(uint16_t);
                size_t r_svh_bytes = (size_t)rplan.e_count * N * sizeof(uint16_t);
                if (comm.tp_rank == 0) {
                    h_suh_blk.resize(r_suh_bytes);
                    h_svh_blk.resize(r_svh_bytes);
                }
                for (uint32_t i = 0; i < rplan.e_count; i += batch_g) {
                    uint32_t cnt = std::min<uint32_t>(batch_g, rplan.e_count - i);
                    size_t chunk_bytes = (size_t)cnt * one_t_bytes;
                    if (comm.tp_rank == 0) {
                        h_batch.resize(chunk_bytes);
                        parallel_read_range(rplan.e_start + i, cnt, h_batch.data(),
                                            h_suh_blk.data() + (size_t)i * K * sizeof(uint16_t),
                                            h_svh_blk.data() + (size_t)i * N * sizeof(uint16_t));
                    }
                    send_u8_to_rank(r, comm.tp_rank == 0 ? h_batch.data() : nullptr,
                                    d_t + (size_t)i * one_t_bytes, chunk_bytes);
                }
                send_u8_to_rank(r, comm.tp_rank == 0 ? h_suh_blk.data() : nullptr,
                                reinterpret_cast<uint8_t*>(d_suh), r_suh_bytes);
                send_u8_to_rank(r, comm.tp_rank == 0 ? h_svh_blk.data() : nullptr,
                                reinterpret_cast<uint8_t*>(d_svh), r_svh_bytes);
            }
        }

        CudaWeightBuf wb;
        wb.ptr = d_t;
        wb.owned = true;
        wb.rows = N;
        wb.cols = K;
        wb.groups = plan.e_count;
        wb.group_stride_bytes = (uint32_t)one_t_bytes;
        wb.e_start = plan.e_start;
        wb.e_count = plan.e_count;
        wb.exl3_bits = bits;
        wb.exl3_suh = d_suh;
        wb.exl3_svh = d_svh;
        return wb;
    }

    CudaWeightBuf load_st_exl3_groups_tp(const ShardedSafetensors& st,
                                         const std::string& prefix_before_idx,
                                         const std::string& suffix_after_idx,
                                         uint32_t total_groups,
                                         bool shard_col,
                                         int layer_idx = 0) {
        uint32_t hdr[4] = {0, 0, 0, 0};
        std::vector<uint8_t> bits_arr;
        if (comm.tp_size <= 1 || comm.tp_rank == 0) {
            std::string p0 = prefix_before_idx + "0" + suffix_after_idx;
            const auto& mt = st.info(p0 + ".trellis");
            if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + p0);
            hdr[0] = (uint32_t)(mt.shape[1] * 16);
            hdr[1] = (uint32_t)(mt.shape[0] * 16);
            uint32_t b0 = exl3_bits_x2_from_trellis_dim2(mt.shape[2], p0 + ".trellis");
            uint32_t bmax = b0;
            bool is_mixed = false;
            bits_arr.resize(total_groups, static_cast<uint8_t>(b0));
            for (uint32_t g = 1u; g < total_groups; ++g) {
                std::string pg = prefix_before_idx + std::to_string(g) + suffix_after_idx;
                const auto& mg = st.info(pg + ".trellis");
                if (mg.shape.size() != 3 || (uint32_t)(mg.shape[1] * 16) != hdr[0] || (uint32_t)(mg.shape[0] * 16) != hdr[1]) {
                    throw std::runtime_error("Mismatched EXL3 trellis shape: " + pg);
                }
                uint32_t bg = exl3_bits_x2_from_trellis_dim2(mg.shape[2], pg + ".trellis");
                bits_arr[g] = static_cast<uint8_t>(bg);
                if (bg != b0) is_mixed = true;
                if (bg > bmax) bmax = bg;
            }
            hdr[2] = bmax;
            hdr[3] = is_mixed ? 1u : 0u;
            if (comm.tp_size > 1) comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
        } else {
            comm.ctrl.recv_bytes(hdr, sizeof(hdr));
        }
        uint32_t full_N = hdr[0], full_K = hdr[1], bits = hdr[2];
        if (hdr[3] != 0u) {
            if (comm.tp_size > 1) {
                if (comm.tp_rank == 0) {
                    comm.ctrl.broadcast_bytes(bits_arr.data(), total_groups);
                } else {
                    bits_arr.resize(total_groups);
                    comm.ctrl.recv_bytes(bits_arr.data(), total_groups);
                }
            }
            size_t full_tk = full_K / 16u;
            size_t full_tn = full_N / 16u;
            uint32_t shard_dim = shard_col ? full_K : full_N;
            uint32_t total_blocks = shard_dim / 128u;
            uint32_t base_blocks = total_blocks / (uint32_t)comm.tp_size;
            uint32_t extra_blocks = total_blocks % (uint32_t)comm.tp_size;
            uint32_t rot = (uint32_t)(layer_idx % comm.tp_size);

            std::vector<uint32_t> r_off((size_t)comm.tp_size, 0u);
            std::vector<uint32_t> r_len((size_t)comm.tp_size, 0u);
            std::vector<uint32_t> r_local_N((size_t)comm.tp_size, full_N);
            std::vector<uint32_t> r_local_K((size_t)comm.tp_size, full_K);
            std::vector<std::vector<uint64_t>> r_t_off((size_t)comm.tp_size, std::vector<uint64_t>(total_groups, 0u));
            std::vector<uint64_t> r_t_total((size_t)comm.tp_size, 0u);
            uint32_t cur_blk = 0u;
            size_t max_one_t_bytes = 1u;
            for (int r = 0; r < comm.tp_size; ++r) {
                uint32_t nb = base_blocks + ((((uint32_t)r + rot) % (uint32_t)comm.tp_size) < extra_blocks ? 1u : 0u);
                r_off[(size_t)r] = cur_blk * 128u;
                r_len[(size_t)r] = nb * 128u;
                cur_blk += nb;
                r_local_N[(size_t)r] = shard_col ? full_N : r_len[(size_t)r];
                r_local_K[(size_t)r] = shard_col ? r_len[(size_t)r] : full_K;
                uint64_t acc = 0u;
                for (uint32_t g = 0u; g < total_groups; ++g) {
                    r_t_off[(size_t)r][g] = acc;
                    size_t tb = (size_t)((uint32_t)bits_arr[g] * 16u);
                    uint64_t sz = (uint64_t)(r_local_K[(size_t)r] / 16u) * (uint64_t)(r_local_N[(size_t)r] / 16u) * (uint64_t)tb;
                    acc += sz;
                    if (sz > max_one_t_bytes) max_one_t_bytes = static_cast<size_t>(sz);
                }
                r_t_total[(size_t)r] = acc;
            }
            uint32_t local_N = r_local_N[(size_t)comm.tp_rank];
            uint32_t local_K = r_local_K[(size_t)comm.tp_rank];
            uint64_t local_t_total = r_t_total[(size_t)comm.tp_rank];
            uint8_t* d_t = alloc_dev<uint8_t>(static_cast<size_t>(local_t_total));
            uint16_t* d_suh = alloc_dev<uint16_t>((size_t)total_groups * local_K);
            uint16_t* d_svh = alloc_dev<uint16_t>((size_t)total_groups * local_N);
            uint8_t* d_bits = alloc_dev<uint8_t>((size_t)total_groups);
            uint64_t* d_offs = alloc_dev<uint64_t>((size_t)total_groups);

            uint32_t batch_g = std::max<uint32_t>(1u, (uint32_t)(xfer_stage_bytes / max_one_t_bytes));
            std::vector<std::vector<uint8_t>> r_t_buf((size_t)comm.tp_size);
            std::vector<std::vector<uint8_t>> r_su_buf((size_t)comm.tp_size);
            std::vector<std::vector<uint8_t>> r_sv_buf((size_t)comm.tp_size);
            if (comm.tp_rank == 0) {
                for (int r = 0; r < comm.tp_size; ++r) {
                    r_su_buf[(size_t)r].resize((size_t)total_groups * r_local_K[(size_t)r] * sizeof(uint16_t));
                    r_sv_buf[(size_t)r].resize((size_t)total_groups * r_local_N[(size_t)r] * sizeof(uint16_t));
                }
            }
            auto r_batch_bytes = [&](int r, uint32_t g0, uint32_t g1) -> uint64_t {
                uint64_t end_off = (g1 < total_groups) ? r_t_off[(size_t)r][g1] : r_t_total[(size_t)r];
                return end_off - r_t_off[(size_t)r][g0];
            };
            for (uint32_t g0 = 0; g0 < total_groups; g0 += batch_g) {
                uint32_t cnt = std::min<uint32_t>(batch_g, total_groups - g0);
                uint32_t g1 = g0 + cnt;
                if (comm.tp_rank == 0) {
                    for (int r = 0; r < comm.tp_size; ++r) {
                        r_t_buf[(size_t)r].resize(static_cast<size_t>(r_batch_bytes(r, g0, g1)));
                    }
                    uint32_t nthr = std::min<uint32_t>(4u, cnt);
                    run_parallel_workers(nthr, [&](uint32_t ti) {
                        std::vector<uint8_t> tmp_t;
                        std::vector<uint8_t> tmp_su((size_t)full_K * sizeof(uint16_t));
                        std::vector<uint8_t> tmp_sv((size_t)full_N * sizeof(uint16_t));
                        for (uint32_t j = ti; j < cnt; j += nthr) {
                            uint32_t g = g0 + j;
                            size_t tile_b = (size_t)((uint32_t)bits_arr[g] * 16u);
                            size_t full_tb = full_tk * full_tn * tile_b;
                            tmp_t.resize(full_tb);
                            std::string pg = prefix_before_idx + std::to_string(g) + suffix_after_idx;
                            st.read_into(pg + ".trellis", tmp_t.data(), full_tb);
                            st.read_into(pg + ".suh", tmp_su.data(), tmp_su.size());
                            st.read_into(pg + ".svh", tmp_sv.data(), tmp_sv.size());
                            for (int r = 0; r < comm.tp_size; ++r) {
                                uint32_t rl_K = r_local_K[(size_t)r];
                                uint32_t rl_N = r_local_N[(size_t)r];
                                uint32_t off_e = r_off[(size_t)r];
                                uint64_t rel_off = r_t_off[(size_t)r][g] - r_t_off[(size_t)r][g0];
                                uint64_t end_off = (g + 1u < total_groups) ? r_t_off[(size_t)r][g + 1u] : r_t_total[(size_t)r];
                                size_t rt_b = static_cast<size_t>(end_off - r_t_off[(size_t)r][g]);
                                uint8_t* dt = r_t_buf[(size_t)r].data() + rel_off;
                                uint8_t* dsu = r_su_buf[(size_t)r].data() + (size_t)g * rl_K * sizeof(uint16_t);
                                uint8_t* dsv = r_sv_buf[(size_t)r].data() + (size_t)g * rl_N * sizeof(uint16_t);
                                if (shard_col) {
                                    size_t off_b = (size_t)(off_e / 16u) * full_tn * tile_b;
                                    std::memcpy(dt, tmp_t.data() + off_b, rt_b);
                                    std::memcpy(dsu, tmp_su.data() + (size_t)off_e * sizeof(uint16_t), (size_t)rl_K * sizeof(uint16_t));
                                    std::memcpy(dsv, tmp_sv.data(), (size_t)rl_N * sizeof(uint16_t));
                                } else {
                                    size_t row_full = full_tn * tile_b;
                                    size_t row_loc = (size_t)(rl_N / 16u) * tile_b;
                                    size_t col_off = (size_t)(off_e / 16u) * tile_b;
                                    for (size_t tk = 0; tk < full_tk; ++tk) {
                                        std::memcpy(dt + tk * row_loc, tmp_t.data() + tk * row_full + col_off, row_loc);
                                    }
                                    std::memcpy(dsu, tmp_su.data(), (size_t)rl_K * sizeof(uint16_t));
                                    std::memcpy(dsv, tmp_sv.data() + (size_t)off_e * sizeof(uint16_t), (size_t)rl_N * sizeof(uint16_t));
                                }
                            }
                        }
                    });
                    cuda_check(cudaMemcpy(d_t + r_t_off[0][g0], r_t_buf[0].data(), static_cast<size_t>(r_batch_bytes(0, g0, g1)), cudaMemcpyHostToDevice), "exl3_tp_mix_r0");
                }
                for (int r = 1; r < comm.tp_size; ++r) {
                    send_u8_to_rank(r, comm.tp_rank == 0 ? r_t_buf[(size_t)r].data() : nullptr,
                                    d_t + r_t_off[(size_t)r][g0], static_cast<size_t>(r_batch_bytes(r, g0, g1)));
                }
            }
            if (comm.tp_rank == 0) {
                cuda_check(cudaMemcpy(d_suh, r_su_buf[0].data(), (size_t)total_groups * r_local_K[0] * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_tp_mix_su_r0");
                cuda_check(cudaMemcpy(d_svh, r_sv_buf[0].data(), (size_t)total_groups * r_local_N[0] * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_tp_mix_sv_r0");
            }
            for (int r = 1; r < comm.tp_size; ++r) {
                send_u8_to_rank(r, comm.tp_rank == 0 ? r_su_buf[(size_t)r].data() : nullptr,
                                reinterpret_cast<uint8_t*>(d_suh), (size_t)total_groups * r_local_K[(size_t)r] * sizeof(uint16_t));
                send_u8_to_rank(r, comm.tp_rank == 0 ? r_sv_buf[(size_t)r].data() : nullptr,
                                reinterpret_cast<uint8_t*>(d_svh), (size_t)total_groups * r_local_N[(size_t)r] * sizeof(uint16_t));
            }
            cuda_check(cudaMemcpy(d_bits, bits_arr.data(), total_groups, cudaMemcpyHostToDevice), "exl3_tp_mix_bits");
            cuda_check(cudaMemcpy(d_offs, r_t_off[(size_t)comm.tp_rank].data(), total_groups * sizeof(uint64_t), cudaMemcpyHostToDevice), "exl3_tp_mix_offs");
            CudaWeightBuf wb;
            wb.ptr = d_t;
            wb.owned = true;
            wb.rows = local_N;
            wb.cols = local_K;
            wb.groups = total_groups;
            wb.group_stride_bytes = 0u;
            wb.e_start = 0u;
            wb.e_count = total_groups;
            wb.exl3_bits = bits;
            wb.exl3_suh = d_suh;
            wb.exl3_svh = d_svh;
            wb.exl3_exp_bits_x2 = d_bits;
            wb.exl3_exp_offsets = d_offs;
            return wb;
        }
        size_t tile_bytes = (size_t)bits * 16u;
        size_t full_tk = full_K / 16u;
        size_t full_tn = full_N / 16u;
        size_t full_t_bytes = full_tk * full_tn * tile_bytes;

        uint32_t shard_dim = shard_col ? full_K : full_N;
        uint32_t total_blocks = shard_dim / 128u;
        uint32_t base_blocks = total_blocks / (uint32_t)comm.tp_size;
        uint32_t extra_blocks = total_blocks % (uint32_t)comm.tp_size;
        uint32_t rot = (uint32_t)(layer_idx % comm.tp_size);

        std::vector<uint32_t> r_off((size_t)comm.tp_size, 0u);
        std::vector<uint32_t> r_len((size_t)comm.tp_size, 0u);
        std::vector<uint32_t> r_local_N((size_t)comm.tp_size, full_N);
        std::vector<uint32_t> r_local_K((size_t)comm.tp_size, full_K);
        std::vector<size_t> r_t_bytes((size_t)comm.tp_size, 0u);
        uint32_t cur_blk = 0u;
        size_t max_t_bytes = 1u;
        for (int r = 0; r < comm.tp_size; ++r) {
            uint32_t nb = base_blocks + ((((uint32_t)r + rot) % (uint32_t)comm.tp_size) < extra_blocks ? 1u : 0u);
            r_off[(size_t)r] = cur_blk * 128u;
            r_len[(size_t)r] = nb * 128u;
            cur_blk += nb;
            r_local_N[(size_t)r] = shard_col ? full_N : r_len[(size_t)r];
            r_local_K[(size_t)r] = shard_col ? r_len[(size_t)r] : full_K;
            r_t_bytes[(size_t)r] = (r_local_K[(size_t)r] / 16u) * (r_local_N[(size_t)r] / 16u) * tile_bytes;
            max_t_bytes = std::max(max_t_bytes, r_t_bytes[(size_t)r]);
        }

        uint32_t local_N = r_local_N[(size_t)comm.tp_rank];
        uint32_t local_K = r_local_K[(size_t)comm.tp_rank];
        size_t local_t_bytes = r_t_bytes[(size_t)comm.tp_rank];

        uint8_t* d_t = alloc_dev<uint8_t>((size_t)total_groups * local_t_bytes);
        uint16_t* d_suh = alloc_dev<uint16_t>((size_t)total_groups * local_K);
        uint16_t* d_svh = alloc_dev<uint16_t>((size_t)total_groups * local_N);

        uint32_t batch_g = std::max<uint32_t>(1u, (uint32_t)(xfer_stage_bytes / max_t_bytes));
        std::vector<std::vector<uint8_t>> r_t_buf((size_t)comm.tp_size);
        std::vector<std::vector<uint8_t>> r_su_buf((size_t)comm.tp_size);
        std::vector<std::vector<uint8_t>> r_sv_buf((size_t)comm.tp_size);
        if (comm.tp_rank == 0) {
            for (int r = 0; r < comm.tp_size; ++r) {
                r_su_buf[(size_t)r].resize((size_t)total_groups * r_local_K[(size_t)r] * sizeof(uint16_t));
                r_sv_buf[(size_t)r].resize((size_t)total_groups * r_local_N[(size_t)r] * sizeof(uint16_t));
            }
        }

        for (uint32_t g0 = 0; g0 < total_groups; g0 += batch_g) {
            uint32_t cnt = std::min<uint32_t>(batch_g, total_groups - g0);
            if (comm.tp_rank == 0) {
                for (int r = 0; r < comm.tp_size; ++r) r_t_buf[(size_t)r].resize((size_t)cnt * r_t_bytes[(size_t)r]);
                uint32_t nthr = std::min<uint32_t>(4u, cnt);
                auto worker = [&](uint32_t ti) {
                    std::vector<uint8_t> tmp_t(full_t_bytes);
                    std::vector<uint8_t> tmp_su((size_t)full_K * sizeof(uint16_t));
                    std::vector<uint8_t> tmp_sv((size_t)full_N * sizeof(uint16_t));
                    for (uint32_t j = ti; j < cnt; j += nthr) {
                        uint32_t g = g0 + j;
                        std::string pg = prefix_before_idx + std::to_string(g) + suffix_after_idx;
                        auto read_checked = [&](const std::string& tname, uint8_t* dst, size_t nbytes) {
                            try {
                                st.read_into(tname, dst, nbytes);
                            } catch (const std::exception& e) {
                                std::string shape_s = st.has(tname) ? exl3_format_shape_str(st.info(tname).shape) : "unknown";
                                throw std::runtime_error("EXL3 load failed for tensor '" + tname + "' shape=" + shape_s + ": " + e.what());
                            }
                        };
                        read_checked(pg + ".trellis", tmp_t.data(), full_t_bytes);
                        read_checked(pg + ".suh", tmp_su.data(), tmp_su.size());
                        read_checked(pg + ".svh", tmp_sv.data(), tmp_sv.size());
                        for (int r = 0; r < comm.tp_size; ++r) {
                            size_t rt_b = r_t_bytes[(size_t)r];
                            uint32_t rl_K = r_local_K[(size_t)r];
                            uint32_t rl_N = r_local_N[(size_t)r];
                            uint32_t off_e = r_off[(size_t)r];
                            uint8_t* dt = r_t_buf[(size_t)r].data() + (size_t)j * rt_b;
                            uint8_t* dsu = r_su_buf[(size_t)r].data() + (size_t)g * rl_K * sizeof(uint16_t);
                            uint8_t* dsv = r_sv_buf[(size_t)r].data() + (size_t)g * rl_N * sizeof(uint16_t);
                            if (shard_col) {
                                size_t off_b = (size_t)(off_e / 16u) * full_tn * tile_bytes;
                                std::memcpy(dt, tmp_t.data() + off_b, rt_b);
                                std::memcpy(dsu, tmp_su.data() + (size_t)off_e * sizeof(uint16_t), (size_t)rl_K * sizeof(uint16_t));
                                std::memcpy(dsv, tmp_sv.data(), (size_t)rl_N * sizeof(uint16_t));
                            } else {
                                size_t row_full = full_tn * tile_bytes;
                                size_t row_loc = (size_t)(rl_N / 16u) * tile_bytes;
                                size_t col_off = (size_t)(off_e / 16u) * tile_bytes;
                                for (size_t tk = 0; tk < full_tk; ++tk) {
                                    std::memcpy(dt + tk * row_loc, tmp_t.data() + tk * row_full + col_off, row_loc);
                                }
                                std::memcpy(dsu, tmp_su.data(), (size_t)rl_K * sizeof(uint16_t));
                                std::memcpy(dsv, tmp_sv.data() + (size_t)off_e * sizeof(uint16_t), (size_t)rl_N * sizeof(uint16_t));
                            }
                        }
                    }
                };
                run_parallel_workers(nthr, worker);
                cuda_check(cudaMemcpy(d_t + (size_t)g0 * r_t_bytes[0], r_t_buf[0].data(), (size_t)cnt * r_t_bytes[0], cudaMemcpyHostToDevice), "exl3_tp_r0");
            }
            for (int r = 1; r < comm.tp_size; ++r) {
                send_u8_to_rank(r, comm.tp_rank == 0 ? r_t_buf[(size_t)r].data() : nullptr,
                                d_t + (size_t)g0 * r_t_bytes[(size_t)r], (size_t)cnt * r_t_bytes[(size_t)r]);
            }
        }
        if (comm.tp_rank == 0) {
            cuda_check(cudaMemcpy(d_suh, r_su_buf[0].data(), (size_t)total_groups * r_local_K[0] * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_tp_su_r0");
            cuda_check(cudaMemcpy(d_svh, r_sv_buf[0].data(), (size_t)total_groups * r_local_N[0] * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_tp_sv_r0");
        }
        for (int r = 1; r < comm.tp_size; ++r) {
            send_u8_to_rank(r, comm.tp_rank == 0 ? r_su_buf[(size_t)r].data() : nullptr,
                            reinterpret_cast<uint8_t*>(d_suh), (size_t)total_groups * r_local_K[(size_t)r] * sizeof(uint16_t));
            send_u8_to_rank(r, comm.tp_rank == 0 ? r_sv_buf[(size_t)r].data() : nullptr,
                            reinterpret_cast<uint8_t*>(d_svh), (size_t)total_groups * r_local_N[(size_t)r] * sizeof(uint16_t));
        }

        CudaWeightBuf wb;
        wb.ptr = d_t;
        wb.owned = true;
        wb.rows = local_N;
        wb.cols = local_K;
        wb.groups = total_groups;
        wb.group_stride_bytes = (uint32_t)local_t_bytes;
        wb.e_start = 0u;
        wb.e_count = total_groups;
        wb.exl3_bits = bits;
        wb.exl3_suh = d_suh;
        wb.exl3_svh = d_svh;
        return wb;
    }

    void load_st_exl3_groups_tp_parity(const ShardedSafetensors& st,
                                       const std::string& prefix_before_idx,
                                       const std::string& suffix_after_idx,
                                       uint32_t total_groups,
                                       bool shard_col,
                                       CudaWeightBuf& wb_even,
                                       CudaWeightBuf& wb_odd) {
        uint32_t hdr[3] = {0, 0, 0};
        if (comm.tp_rank == 0) {
            std::string p0 = prefix_before_idx + "0" + suffix_after_idx;
            const auto& mt = st.info(p0 + ".trellis");
            if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + p0);
            hdr[0] = (uint32_t)(mt.shape[1] * 16);
            hdr[1] = (uint32_t)(mt.shape[0] * 16);
            hdr[2] = exl3_bits_x2_from_trellis_dim2(mt.shape[2], p0 + ".trellis");
            comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
        } else {
            comm.ctrl.recv_bytes(hdr, sizeof(hdr));
        }
        uint32_t full_N = hdr[0], full_K = hdr[1], bits = hdr[2];
        size_t tile_bytes = (size_t)bits * 16u;
        size_t full_tk = full_K / 16u;
        size_t full_tn = full_N / 16u;
        size_t full_t_bytes = full_tk * full_tn * tile_bytes;

        uint32_t half_g = total_groups >> 1;
        uint32_t shard_dim = shard_col ? full_K : full_N;
        uint32_t total_blocks = shard_dim / 128u;
        uint32_t base_blocks = total_blocks / 2u;
        uint32_t extra_blocks = total_blocks % 2u;

        // Parity 0 (even experts): rank 0 gets base+extra, rank 1 gets base.
        // Parity 1 (odd experts):  rank 0 gets base,       rank 1 gets base+extra.
        uint32_t r_off[2][2], r_len[2][2], r_local_N[2][2], r_local_K[2][2];
        size_t r_t_bytes[2][2];
        size_t max_t_bytes = 1u;
        for (uint32_t par = 0u; par < 2u; ++par) {
            uint32_t cur_blk = 0u;
            for (int r = 0; r < 2; ++r) {
                uint32_t nb = base_blocks + ((((uint32_t)r + par) % 2u) < extra_blocks ? 1u : 0u);
                r_off[par][r] = cur_blk * 128u;
                r_len[par][r] = nb * 128u;
                cur_blk += nb;
                r_local_N[par][r] = shard_col ? full_N : r_len[par][r];
                r_local_K[par][r] = shard_col ? r_len[par][r] : full_K;
                r_t_bytes[par][r] = (r_local_K[par][r] / 16u) * (r_local_N[par][r] / 16u) * tile_bytes;
                max_t_bytes = std::max(max_t_bytes, r_t_bytes[par][r]);
            }
        }

        int rk = comm.tp_rank;
        uint8_t* d_t_even = alloc_dev<uint8_t>((size_t)half_g * r_t_bytes[0][rk]);
        uint8_t* d_t_odd  = alloc_dev<uint8_t>((size_t)half_g * r_t_bytes[1][rk]);
        uint16_t* d_suh_even = nullptr;
        uint16_t* d_suh_odd  = nullptr;
        uint16_t* d_svh_even = nullptr;
        uint16_t* d_svh_odd  = nullptr;
        if (shard_col) {
            d_suh_even = alloc_dev<uint16_t>((size_t)half_g * r_local_K[0][rk]);
            d_suh_odd  = alloc_dev<uint16_t>((size_t)half_g * r_local_K[1][rk]);
            d_svh_even = alloc_dev<uint16_t>((size_t)total_groups * full_N);
        } else {
            d_suh_even = alloc_dev<uint16_t>((size_t)total_groups * full_K);
            d_svh_even = alloc_dev<uint16_t>((size_t)half_g * r_local_N[0][rk]);
            d_svh_odd  = alloc_dev<uint16_t>((size_t)half_g * r_local_N[1][rk]);
        }

        uint32_t batch_pairs = std::max<uint32_t>(1u, (uint32_t)(xfer_stage_bytes / (2u * max_t_bytes)));
        std::vector<uint8_t> r_t_buf[2][2];
        std::vector<uint8_t> r_su_even[2], r_su_odd[2], r_sv_even[2], r_sv_odd[2];
        if (rk == 0) {
            for (int r = 0; r < 2; ++r) {
                if (shard_col) {
                    r_su_even[r].resize((size_t)half_g * r_local_K[0][r] * sizeof(uint16_t));
                    r_su_odd[r].resize((size_t)half_g * r_local_K[1][r] * sizeof(uint16_t));
                    r_sv_even[r].resize((size_t)total_groups * full_N * sizeof(uint16_t));
                } else {
                    r_su_even[r].resize((size_t)total_groups * full_K * sizeof(uint16_t));
                    r_sv_even[r].resize((size_t)half_g * r_local_N[0][r] * sizeof(uint16_t));
                    r_sv_odd[r].resize((size_t)half_g * r_local_N[1][r] * sizeof(uint16_t));
                }
            }
        }

        for (uint32_t p0 = 0u; p0 < half_g; p0 += batch_pairs) {
            uint32_t cnt = std::min<uint32_t>(batch_pairs, half_g - p0);
            if (rk == 0) {
                for (uint32_t par = 0u; par < 2u; ++par) {
                    for (int r = 0; r < 2; ++r) r_t_buf[par][r].resize((size_t)cnt * r_t_bytes[par][r]);
                }
                uint32_t nthr = std::min<uint32_t>(4u, cnt);
                auto worker = [&](uint32_t ti) {
                    std::vector<uint8_t> tmp_t(full_t_bytes);
                    std::vector<uint8_t> tmp_su((size_t)full_K * sizeof(uint16_t));
                    std::vector<uint8_t> tmp_sv((size_t)full_N * sizeof(uint16_t));
                    for (uint32_t j = ti; j < cnt; j += nthr) {
                        uint32_t e_idx = p0 + j;
                        for (uint32_t par = 0u; par < 2u; ++par) {
                            uint32_t g = (e_idx << 1) | par;
                            std::string pg = prefix_before_idx + std::to_string(g) + suffix_after_idx;
                            auto read_checked = [&](const std::string& tname, uint8_t* dst, size_t nbytes) {
                                try {
                                    st.read_into(tname, dst, nbytes);
                                } catch (const std::exception& e) {
                                    std::string shape_s = st.has(tname) ? exl3_format_shape_str(st.info(tname).shape) : "unknown";
                                    throw std::runtime_error("EXL3 load failed for tensor '" + tname + "' shape=" + shape_s + ": " + e.what());
                                }
                            };
                            read_checked(pg + ".trellis", tmp_t.data(), full_t_bytes);
                            read_checked(pg + ".suh", tmp_su.data(), tmp_su.size());
                            read_checked(pg + ".svh", tmp_sv.data(), tmp_sv.size());
                            for (int r = 0; r < 2; ++r) {
                                size_t rt_b = r_t_bytes[par][r];
                                uint32_t rl_K = r_local_K[par][r];
                                uint32_t rl_N = r_local_N[par][r];
                                uint32_t off_e = r_off[par][r];
                                uint8_t* dt = r_t_buf[par][r].data() + (size_t)j * rt_b;
                                if (shard_col) {
                                    size_t off_b = (size_t)(off_e / 16u) * full_tn * tile_bytes;
                                    std::memcpy(dt, tmp_t.data() + off_b, rt_b);
                                    uint8_t* dsu = (par == 0u ? r_su_even[r].data() : r_su_odd[r].data()) + (size_t)e_idx * rl_K * sizeof(uint16_t);
                                    std::memcpy(dsu, tmp_su.data() + (size_t)off_e * sizeof(uint16_t), (size_t)rl_K * sizeof(uint16_t));
                                    uint8_t* dsv = r_sv_even[r].data() + (size_t)g * full_N * sizeof(uint16_t);
                                    std::memcpy(dsv, tmp_sv.data(), (size_t)full_N * sizeof(uint16_t));
                                } else {
                                    size_t row_full = full_tn * tile_bytes;
                                    size_t row_loc = (size_t)(rl_N / 16u) * tile_bytes;
                                    size_t col_off = (size_t)(off_e / 16u) * tile_bytes;
                                    for (size_t tk = 0; tk < full_tk; ++tk) {
                                        std::memcpy(dt + tk * row_loc, tmp_t.data() + tk * row_full + col_off, row_loc);
                                    }
                                    uint8_t* dsu = r_su_even[r].data() + (size_t)g * full_K * sizeof(uint16_t);
                                    std::memcpy(dsu, tmp_su.data(), (size_t)full_K * sizeof(uint16_t));
                                    uint8_t* dsv = (par == 0u ? r_sv_even[r].data() : r_sv_odd[r].data()) + (size_t)e_idx * rl_N * sizeof(uint16_t);
                                    std::memcpy(dsv, tmp_sv.data() + (size_t)off_e * sizeof(uint16_t), (size_t)rl_N * sizeof(uint16_t));
                                }
                            }
                        }
                    }
                };
                run_parallel_workers(nthr, worker);
                cuda_check(cudaMemcpy(d_t_even + (size_t)p0 * r_t_bytes[0][0], r_t_buf[0][0].data(), (size_t)cnt * r_t_bytes[0][0], cudaMemcpyHostToDevice), "exl3_tp_par_e_r0");
                cuda_check(cudaMemcpy(d_t_odd  + (size_t)p0 * r_t_bytes[1][0], r_t_buf[1][0].data(), (size_t)cnt * r_t_bytes[1][0], cudaMemcpyHostToDevice), "exl3_tp_par_o_r0");
            }
            send_u8_to_rank(1, rk == 0 ? r_t_buf[0][1].data() : nullptr, d_t_even + (size_t)p0 * r_t_bytes[0][1], (size_t)cnt * r_t_bytes[0][1]);
            send_u8_to_rank(1, rk == 0 ? r_t_buf[1][1].data() : nullptr, d_t_odd  + (size_t)p0 * r_t_bytes[1][1], (size_t)cnt * r_t_bytes[1][1]);
        }

        if (shard_col) {
            if (rk == 0) {
                cuda_check(cudaMemcpy(d_suh_even, r_su_even[0].data(), r_su_even[0].size(), cudaMemcpyHostToDevice), "exl3_tp_par_sue_r0");
                cuda_check(cudaMemcpy(d_suh_odd,  r_su_odd[0].data(),  r_su_odd[0].size(),  cudaMemcpyHostToDevice), "exl3_tp_par_suo_r0");
                cuda_check(cudaMemcpy(d_svh_even, r_sv_even[0].data(), r_sv_even[0].size(), cudaMemcpyHostToDevice), "exl3_tp_par_sv_r0");
            }
            send_u8_to_rank(1, rk == 0 ? r_su_even[1].data() : nullptr, reinterpret_cast<uint8_t*>(d_suh_even), (size_t)half_g * r_local_K[0][1] * sizeof(uint16_t));
            send_u8_to_rank(1, rk == 0 ? r_su_odd[1].data()  : nullptr, reinterpret_cast<uint8_t*>(d_suh_odd),  (size_t)half_g * r_local_K[1][1] * sizeof(uint16_t));
            send_u8_to_rank(1, rk == 0 ? r_sv_even[1].data() : nullptr, reinterpret_cast<uint8_t*>(d_svh_even), (size_t)total_groups * full_N * sizeof(uint16_t));
        } else {
            if (rk == 0) {
                cuda_check(cudaMemcpy(d_suh_even, r_su_even[0].data(), r_su_even[0].size(), cudaMemcpyHostToDevice), "exl3_tp_par_su_r0");
                cuda_check(cudaMemcpy(d_svh_even, r_sv_even[0].data(), r_sv_even[0].size(), cudaMemcpyHostToDevice), "exl3_tp_par_sve_r0");
                cuda_check(cudaMemcpy(d_svh_odd,  r_sv_odd[0].data(),  r_sv_odd[0].size(),  cudaMemcpyHostToDevice), "exl3_tp_par_svo_r0");
            }
            send_u8_to_rank(1, rk == 0 ? r_su_even[1].data() : nullptr, reinterpret_cast<uint8_t*>(d_suh_even), (size_t)total_groups * full_K * sizeof(uint16_t));
            send_u8_to_rank(1, rk == 0 ? r_sv_even[1].data() : nullptr, reinterpret_cast<uint8_t*>(d_svh_even), (size_t)half_g * r_local_N[0][1] * sizeof(uint16_t));
            send_u8_to_rank(1, rk == 0 ? r_sv_odd[1].data()  : nullptr, reinterpret_cast<uint8_t*>(d_svh_odd),  (size_t)half_g * r_local_N[1][1] * sizeof(uint16_t));
        }

        wb_even = CudaWeightBuf{};
        wb_even.ptr = d_t_even;
        wb_even.rows = r_local_N[0][rk];
        wb_even.cols = r_local_K[0][rk];
        wb_even.groups = total_groups;
        wb_even.group_stride_bytes = (uint32_t)r_t_bytes[0][rk];
        wb_even.e_start = 0u;
        wb_even.e_count = total_groups;
        wb_even.exl3_bits = bits;
        wb_even.exl3_suh = d_suh_even;
        wb_even.exl3_svh = d_svh_even;

        wb_odd = CudaWeightBuf{};
        wb_odd.ptr = d_t_odd;
        wb_odd.rows = r_local_N[1][rk];
        wb_odd.cols = r_local_K[1][rk];
        wb_odd.groups = half_g;
        wb_odd.group_stride_bytes = (uint32_t)r_t_bytes[1][rk];
        wb_odd.e_start = 0u;
        wb_odd.e_count = total_groups;
        wb_odd.exl3_bits = bits;
        wb_odd.exl3_suh = d_suh_odd;
        wb_odd.exl3_svh = d_svh_odd;
    }

    static bool make_parity_split(const CudaLayerWeights& lw, cuda_exl3::Exl3ParitySplit& out) {
        if (!lw.ffn_gate_exps_odd.ptr || !lw.ffn_up_exps_odd.ptr || !lw.ffn_down_exps_odd.ptr) return false;
        out.gate_trellis_odd = lw.ffn_gate_exps_odd.ptr;
        out.gate_svh_odd = lw.ffn_gate_exps_odd.exl3_svh;
        out.gate_stride_odd = lw.ffn_gate_exps_odd.group_stride_bytes;
        out.up_trellis_odd = lw.ffn_up_exps_odd.ptr;
        out.up_svh_odd = lw.ffn_up_exps_odd.exl3_svh;
        out.up_stride_odd = lw.ffn_up_exps_odd.group_stride_bytes;
        out.down_trellis_odd = lw.ffn_down_exps_odd.ptr;
        out.down_suh_odd = lw.ffn_down_exps_odd.exl3_suh;
        out.down_stride_odd = lw.ffn_down_exps_odd.group_stride_bytes;
        out.odd_inter = lw.ffn_gate_exps_odd.rows;
        return true;
    }

    // Partition one loaded EXL3 MoE layer into compact GPU-resident hot experts and NVMe-backed cold experts,
    // freeing the full-size GPU MoE buffers immediately so load-time peak RAM stays low.
    bool partition_layer_exl3_cold_moe(int layer_idx, CudaLayerWeights& lw,
                                       DsColdMoeStoreWriter& writer, std::string& err) {
        if (!cold_moe_plan.active() || layer_idx < 0 || layer_idx >= (int)cold_moe_plan.layers.size()) return true;
        if (!lw.ffn_gate_exps.is_exl3() || !lw.ffn_up_exps.is_exl3() || !lw.ffn_down_exps.is_exl3()) return true;
        const auto& lp = cold_moe_plan.layers[(size_t)layer_idx];
        if (lp.n_cold == 0u || lp.n_hot == 0u) return true;

        const bool parity = lp.parity_split &&
                            lw.ffn_gate_exps_odd.ptr != nullptr &&
                            lw.ffn_up_exps_odd.ptr != nullptr &&
                            lw.ffn_down_exps_odd.ptr != nullptr;

        // 1. Stream each cold expert's exact EXL3 bytes (trellis + suh + svh for w1, w3, w2) to NVMe.
        std::vector<uint8_t> packed;
        for (uint32_t orig_e : lp.cold_orig) {
            const bool is_odd = parity && ((orig_e & 1u) != 0u);
            const uint32_t pool_idx = parity ? (orig_e >> 1) : orig_e;

            const CudaWeightBuf& wg = is_odd ? lw.ffn_gate_exps_odd : lw.ffn_gate_exps;
            const CudaWeightBuf& wu = is_odd ? lw.ffn_up_exps_odd : lw.ffn_up_exps;
            const CudaWeightBuf& wd = is_odd ? lw.ffn_down_exps_odd : lw.ffn_down_exps;

            const uint16_t* g_suh_src = (parity ? lw.ffn_gate_exps.exl3_suh : wg.exl3_suh) + (size_t)orig_e * wg.cols;
            const uint16_t* g_svh_src = wg.exl3_svh + (size_t)pool_idx * wg.rows;
            const uint16_t* u_suh_src = (parity ? lw.ffn_up_exps.exl3_suh : wu.exl3_suh) + (size_t)orig_e * wu.cols;
            const uint16_t* u_svh_src = wu.exl3_svh + (size_t)pool_idx * wu.rows;
            const uint16_t* d_suh_src = wd.exl3_suh + (size_t)pool_idx * wd.cols;
            const uint16_t* d_svh_src = (parity ? lw.ffn_down_exps.exl3_svh : wd.exl3_svh) + (size_t)orig_e * wd.rows;

            DsColdMoeRecord rec{};
            rec.layer = (uint32_t)layer_idx;
            rec.orig_expert_id = orig_e;
            rec.is_odd = is_odd ? 1u : 0u;
            rec.gate_bits = wg.exl3_bits;
            rec.up_bits = wu.exl3_bits;
            rec.down_bits = wd.exl3_bits;
            rec.gate_rows = wg.rows;
            rec.gate_cols = wg.cols;
            rec.down_rows = wd.rows;
            rec.down_cols = wd.cols;
            rec.gate_t_bytes = wg.group_stride_bytes;
            rec.up_t_bytes = wu.group_stride_bytes;
            rec.down_t_bytes = wd.group_stride_bytes;
            rec.suh_gate_bytes = wg.cols * (uint32_t)sizeof(uint16_t);
            rec.svh_gate_bytes = wg.rows * (uint32_t)sizeof(uint16_t);
            rec.suh_up_bytes = wu.cols * (uint32_t)sizeof(uint16_t);
            rec.svh_up_bytes = wu.rows * (uint32_t)sizeof(uint16_t);
            rec.suh_down_bytes = wd.cols * (uint32_t)sizeof(uint16_t);
            rec.svh_down_bytes = wd.rows * (uint32_t)sizeof(uint16_t);

            packed.resize((size_t)rec.expected_total_bytes());
            size_t off = 0u;
            auto pull = [&](const void* d_src, size_t nb) {
                cuda_check(cudaMemcpy(packed.data() + off, d_src, nb, cudaMemcpyDeviceToHost), "cold_moe_d2h");
                off += nb;
            };
            pull(wg.ptr + (size_t)pool_idx * wg.group_stride_bytes, rec.gate_t_bytes);
            pull(g_suh_src, rec.suh_gate_bytes);
            pull(g_svh_src, rec.svh_gate_bytes);
            pull(wu.ptr + (size_t)pool_idx * wu.group_stride_bytes, rec.up_t_bytes);
            pull(u_suh_src, rec.suh_up_bytes);
            pull(u_svh_src, rec.svh_up_bytes);
            pull(wd.ptr + (size_t)pool_idx * wd.group_stride_bytes, rec.down_t_bytes);
            pull(d_suh_src, rec.suh_down_bytes);
            pull(d_svh_src, rec.svh_down_bytes);

            if (!writer.append_expert(rec, packed.data(), err)) return false;
        }

        // 2. Compact hot experts into right-sized GPU buffers and free full-size buffers immediately.
        auto compact_single = [&](CudaWeightBuf& wb, const std::vector<uint32_t>& keep_orig) {
            uint32_t n_keep = (uint32_t)keep_orig.size();
            uint8_t* new_t = alloc_dev<uint8_t>((size_t)n_keep * wb.group_stride_bytes);
            uint16_t* new_suh = alloc_dev<uint16_t>((size_t)n_keep * wb.cols);
            uint16_t* new_svh = alloc_dev<uint16_t>((size_t)n_keep * wb.rows);
            for (uint32_t k = 0u; k < n_keep; ++k) {
                uint32_t oe = keep_orig[k];
                cuda_check(cudaMemcpy(new_t + (size_t)k * wb.group_stride_bytes,
                                      wb.ptr + (size_t)oe * wb.group_stride_bytes,
                                      wb.group_stride_bytes, cudaMemcpyDeviceToDevice), "cold_moe_compact_t");
                cuda_check(cudaMemcpy(new_suh + (size_t)k * wb.cols,
                                      wb.exl3_suh + (size_t)oe * wb.cols,
                                      (size_t)wb.cols * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_compact_suh");
                cuda_check(cudaMemcpy(new_svh + (size_t)k * wb.rows,
                                      wb.exl3_svh + (size_t)oe * wb.rows,
                                      (size_t)wb.rows * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_compact_svh");
            }
            const void* old_t = wb.ptr;
            const void* old_su = wb.exl3_suh;
            const void* old_sv = wb.exl3_svh;
            wb.ptr = new_t;
            wb.exl3_suh = new_suh;
            wb.exl3_svh = new_svh;
            wb.groups = n_keep;
            wb.e_start = 0u;
            wb.e_count = n_keep;
            free_dev(const_cast<void*>(old_t));
            free_dev(const_cast<void*>(old_su));
            free_dev(const_cast<void*>(old_sv));
        };

        auto compact_parity = [&](CudaWeightBuf& wb_even, CudaWeightBuf& wb_odd, bool shard_col) {
            uint32_t n_half = (uint32_t)lp.hot_even_orig.size();
            uint32_t n_tot = n_half * 2u;
            uint8_t* new_te = alloc_dev<uint8_t>((size_t)n_half * wb_even.group_stride_bytes);
            uint8_t* new_to = alloc_dev<uint8_t>((size_t)n_half * wb_odd.group_stride_bytes);
            uint16_t* new_sue = nullptr;
            uint16_t* new_suo = nullptr;
            uint16_t* new_sve = nullptr;
            uint16_t* new_svo = nullptr;
            if (shard_col) {
                new_sue = alloc_dev<uint16_t>((size_t)n_half * wb_even.cols);
                new_suo = alloc_dev<uint16_t>((size_t)n_half * wb_odd.cols);
                new_sve = alloc_dev<uint16_t>((size_t)n_tot * wb_even.rows);
            } else {
                new_sue = alloc_dev<uint16_t>((size_t)n_tot * wb_even.cols);
                new_sve = alloc_dev<uint16_t>((size_t)n_half * wb_even.rows);
                new_svo = alloc_dev<uint16_t>((size_t)n_half * wb_odd.rows);
            }
            for (uint32_t k = 0u; k < n_half; ++k) {
                uint32_t oe = lp.hot_even_orig[k];
                uint32_t oo = lp.hot_odd_orig[k];
                uint32_t pe = oe >> 1;
                uint32_t po = oo >> 1;
                cuda_check(cudaMemcpy(new_te + (size_t)k * wb_even.group_stride_bytes,
                                      wb_even.ptr + (size_t)pe * wb_even.group_stride_bytes,
                                      wb_even.group_stride_bytes, cudaMemcpyDeviceToDevice), "cold_moe_par_te");
                cuda_check(cudaMemcpy(new_to + (size_t)k * wb_odd.group_stride_bytes,
                                      wb_odd.ptr + (size_t)po * wb_odd.group_stride_bytes,
                                      wb_odd.group_stride_bytes, cudaMemcpyDeviceToDevice), "cold_moe_par_to");
                if (shard_col) {
                    cuda_check(cudaMemcpy(new_sue + (size_t)k * wb_even.cols,
                                          wb_even.exl3_suh + (size_t)pe * wb_even.cols,
                                          (size_t)wb_even.cols * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_par_sue");
                    cuda_check(cudaMemcpy(new_suo + (size_t)k * wb_odd.cols,
                                          wb_odd.exl3_suh + (size_t)po * wb_odd.cols,
                                          (size_t)wb_odd.cols * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_par_suo");
                    cuda_check(cudaMemcpy(new_sve + (size_t)(2u * k) * wb_even.rows,
                                          wb_even.exl3_svh + (size_t)oe * wb_even.rows,
                                          (size_t)wb_even.rows * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_par_sve0");
                    cuda_check(cudaMemcpy(new_sve + (size_t)(2u * k + 1u) * wb_even.rows,
                                          wb_even.exl3_svh + (size_t)oo * wb_even.rows,
                                          (size_t)wb_even.rows * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_par_sve1");
                } else {
                    cuda_check(cudaMemcpy(new_sue + (size_t)(2u * k) * wb_even.cols,
                                          wb_even.exl3_suh + (size_t)oe * wb_even.cols,
                                          (size_t)wb_even.cols * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_par_sue0");
                    cuda_check(cudaMemcpy(new_sue + (size_t)(2u * k + 1u) * wb_even.cols,
                                          wb_even.exl3_suh + (size_t)oo * wb_even.cols,
                                          (size_t)wb_even.cols * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_par_sue1");
                    cuda_check(cudaMemcpy(new_sve + (size_t)k * wb_even.rows,
                                          wb_even.exl3_svh + (size_t)pe * wb_even.rows,
                                          (size_t)wb_even.rows * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_par_sve");
                    cuda_check(cudaMemcpy(new_svo + (size_t)k * wb_odd.rows,
                                          wb_odd.exl3_svh + (size_t)po * wb_odd.rows,
                                          (size_t)wb_odd.rows * sizeof(uint16_t), cudaMemcpyDeviceToDevice), "cold_moe_par_svo");
                }
            }
            const void* old_te = wb_even.ptr;
            const void* old_to = wb_odd.ptr;
            const void* old_sue = wb_even.exl3_suh;
            const void* old_suo = wb_odd.exl3_suh;
            const void* old_sve = wb_even.exl3_svh;
            const void* old_svo = wb_odd.exl3_svh;
            wb_even.ptr = new_te;
            wb_odd.ptr = new_to;
            wb_even.exl3_suh = new_sue;
            wb_odd.exl3_suh = new_suo;
            wb_even.exl3_svh = new_sve;
            wb_odd.exl3_svh = new_svo;
            wb_even.groups = n_half;
            wb_odd.groups = n_half;
            wb_even.e_start = 0u;
            wb_odd.e_start = 0u;
            wb_even.e_count = n_tot;
            wb_odd.e_count = n_tot;
            free_dev(const_cast<void*>(old_te));
            free_dev(const_cast<void*>(old_to));
            free_dev(const_cast<void*>(old_sue));
            free_dev(const_cast<void*>(old_suo));
            free_dev(const_cast<void*>(old_sve));
            free_dev(const_cast<void*>(old_svo));
        };

        if (parity) {
            compact_parity(lw.ffn_gate_exps, lw.ffn_gate_exps_odd, false);
            compact_parity(lw.ffn_up_exps, lw.ffn_up_exps_odd, false);
            compact_parity(lw.ffn_down_exps, lw.ffn_down_exps_odd, true);
        } else {
            compact_single(lw.ffn_gate_exps, lp.hot_orig);
            compact_single(lw.ffn_up_exps, lp.hot_orig);
            compact_single(lw.ffn_down_exps, lp.hot_orig);
        }
        return true;
    }

    void alloc_cold_moe_runtime(const DeepSeekConfig& cfg, size_t Tmax, size_t max_slots_u,
                                const DsColdMoeConfig& cm_cfg, int tp_rank) {
        cold_moe_num_layers = cfg.num_hidden_layers;
        cold_moe_n_experts = cfg.n_routed_experts;
        cold_moe_export_path = cm_cfg.export_profile_path;
        if (!cold_moe_export_path.empty() && cfg.num_hidden_layers > 0 && cfg.n_routed_experts > 0) {
            size_t total_hits = (size_t)cfg.num_hidden_layers * (size_t)cfg.n_routed_experts;
            d_expert_hit_counts = alloc_dev<uint64_t>(total_hits);
            if (cold_moe_plan.active()) {
                d_expert_hit_counts_bak = alloc_dev<uint64_t>(total_hits);
            }
        }
        if (!cold_moe_plan.active()) return;

        size_t E = (size_t)cfg.n_routed_experts;
        size_t L = (size_t)cfg.num_hidden_layers;
        size_t top_k_sz = (size_t)std::max(1, cfg.num_experts_per_tok);
        std::vector<int32_t> h_remap(L * E, -1);
        for (size_t l = 0; l < L; ++l) {
            const auto& lp = cold_moe_plan.layers[l];
            std::memcpy(h_remap.data() + l * E, lp.expert_to_hot.data(), E * sizeof(int32_t));
        }
        d_cold_expert_to_hot = alloc_dev<int32_t>(L * E);
        cuda_check(cudaMemcpy(d_cold_expert_to_hot, h_remap.data(), L * E * sizeof(int32_t), cudaMemcpyHostToDevice), "cold_moe_h2d_remap");
        cold_expert_to_slot_len = L * E;
        cuda_check(cudaHostAlloc(&h_cold_expert_to_slot_pin, L * E * sizeof(int32_t), cudaHostAllocDefault),
                   "cudaHostAlloc(h_cold_expert_to_slot_pin)");
        std::memcpy(h_cold_expert_to_slot_pin, h_remap.data(), L * E * sizeof(int32_t));

        b_topk_ids_hot = alloc_dev<int32_t>(Tmax * top_k_sz);
        // [0] = graph-wide sticky cold miss flag; [1] = per-layer eager cold miss flag;
        // [2] = graph-wide dynamic VRAM cache hit counter; [3] = eager dynamic VRAM cache hit counter.
        d_cold_miss_flag = alloc_dev<uint32_t>(5u);
        cuda_check(cudaHostAlloc(&h_cold_miss_pin, 5u * sizeof(uint32_t), cudaHostAllocDefault), "cudaHostAlloc(h_cold_miss_pin)");
        std::memset(h_cold_miss_pin, 0, 5u * sizeof(uint32_t));
        size_t bak_rows = std::max<size_t>(32u, max_slots_u);
        b_cold_hidden_bak = alloc_dev<float>(bak_rows * (size_t)cfg.hidden_size);
        uint32_t n_ckpt = ds_cold_moe_checkpoint_count((uint32_t)cfg.num_hidden_layers, kDsColdMoeCkptStride);
        size_t hc_u = (size_t)std::max(1, cfg.hc_mult);
        if (n_ckpt > 0u) {
            cold_ckpt_max_rows = bak_rows;
            cold_ckpt_sa_stride = bak_rows * hc_u * (size_t)cfg.hidden_size;
            cold_ckpt_pre_stride = bak_rows * hc_u;
            b_cold_sa_ckpt = alloc_dev<uint16_t>((size_t)n_ckpt * cold_ckpt_sa_stride);
            b_cold_pre_ckpt = alloc_dev<float>((size_t)n_ckpt * cold_ckpt_pre_stride);
            b_cold_hits_ckpt = alloc_dev<uint32_t>((size_t)n_ckpt);
            cuda_check(cudaHostAlloc(&h_cold_hits_ckpt_pin, sizeof(uint32_t), cudaHostAllocDefault), "cudaHostAlloc(h_cold_hits_ckpt_pin)");
            *h_cold_hits_ckpt_pin = 0u;
            cold_ckpt_count = n_ckpt;
        }

        size_t max_g_t = 0, max_u_t = 0, max_d_t = 0;
        size_t max_inter = 0, max_hidden = (size_t)cfg.hidden_size;
        size_t even_g_t = 0, even_u_t = 0, even_d_t = 0;
        size_t odd_g_t = 0, odd_u_t = 0, odd_d_t = 0;
        size_t even_inter = 0, odd_inter = 0;
        bool cache_dims_uniform = true;
        bool saw_exl3_moe = false;
        const bool plan_parity = cold_moe_plan.parity_split;
        for (const auto& lw : layers) {
            if (!lw.ffn_gate_exps.is_exl3() || !lw.ffn_up_exps.is_exl3() || !lw.ffn_down_exps.is_exl3()) continue;
            saw_exl3_moe = true;
            auto consider = [&](const CudaWeightBuf& wg, const CudaWeightBuf& wu, const CudaWeightBuf& wd) {
                if (!wg.is_exl3() || !wu.is_exl3() || !wd.is_exl3()) return;
                max_g_t = std::max<size_t>(max_g_t, wg.group_stride_bytes);
                max_u_t = std::max<size_t>(max_u_t, wu.group_stride_bytes);
                max_d_t = std::max<size_t>(max_d_t, wd.group_stride_bytes);
                max_inter = std::max<size_t>(max_inter, wg.rows);
                max_hidden = std::max<size_t>(max_hidden, wg.cols);
            };
            consider(lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps);
            consider(lw.ffn_gate_exps_odd, lw.ffn_up_exps_odd, lw.ffn_down_exps_odd);

            even_g_t = std::max<size_t>(even_g_t, lw.ffn_gate_exps.group_stride_bytes);
            even_u_t = std::max<size_t>(even_u_t, lw.ffn_up_exps.group_stride_bytes);
            even_d_t = std::max<size_t>(even_d_t, lw.ffn_down_exps.group_stride_bytes);
            if (even_inter == 0u) {
                even_inter = lw.ffn_gate_exps.rows;
            } else if (lw.ffn_gate_exps.rows != even_inter) {
                cache_dims_uniform = false;
            }
            if (lw.ffn_up_exps.rows != even_inter || lw.ffn_down_exps.cols != even_inter ||
                lw.ffn_gate_exps.cols != max_hidden || lw.ffn_up_exps.cols != max_hidden ||
                lw.ffn_down_exps.rows != max_hidden) {
                cache_dims_uniform = false;
            }
            if (plan_parity) {
                if (!lw.ffn_gate_exps_odd.is_exl3() || !lw.ffn_up_exps_odd.is_exl3() || !lw.ffn_down_exps_odd.is_exl3()) {
                    cache_dims_uniform = false;
                } else {
                    odd_g_t = std::max<size_t>(odd_g_t, lw.ffn_gate_exps_odd.group_stride_bytes);
                    odd_u_t = std::max<size_t>(odd_u_t, lw.ffn_up_exps_odd.group_stride_bytes);
                    odd_d_t = std::max<size_t>(odd_d_t, lw.ffn_down_exps_odd.group_stride_bytes);
                    if (odd_inter == 0u) {
                        odd_inter = lw.ffn_gate_exps_odd.rows;
                    } else if (lw.ffn_gate_exps_odd.rows != odd_inter) {
                        cache_dims_uniform = false;
                    }
                    if (lw.ffn_up_exps_odd.rows != odd_inter || lw.ffn_down_exps_odd.cols != odd_inter ||
                        lw.ffn_gate_exps_odd.cols != max_hidden || lw.ffn_up_exps_odd.cols != max_hidden ||
                        lw.ffn_down_exps_odd.rows != max_hidden) {
                        cache_dims_uniform = false;
                    }
                }
            } else if (lw.ffn_gate_exps_odd.ptr != nullptr) {
                cache_dims_uniform = false;
            }
        }
        cold_stage_gate_t_stride = max_g_t;
        cold_stage_up_t_stride = max_u_t;
        cold_stage_down_t_stride = max_d_t;
        cold_stage_inter_cap = max_inter;
        cold_stage_hidden_cap = max_hidden;

        // Lazily initialize io_uring reader only when Cold-MoE is active.
        cold_io_reader = std::make_unique<AsyncBlockReader>(128u, true);

        cuda_check(cudaStreamCreateWithFlags(&cold_h2d_stream, cudaStreamNonBlocking), "cudaStreamCreate(cold_h2d_stream)");
        for (int b = 0; b < kColdMoeNumBanks; ++b) {
            cuda_check(cudaEventCreateWithFlags(&ev_cold_h2d_done[b], cudaEventDisableTiming), "cudaEventCreate(cold_h2d)");
            cuda_check(cudaEventCreateWithFlags(&ev_cold_compute_done[b], cudaEventDisableTiming), "cudaEventCreate(cold_compute)");
            cold_bank_h2d_in_flight[b] = false;
            cold_bank_compute_in_flight[b] = false;
        }

        const size_t S = kColdMoeStageSlots;
        auto alloc_bank_required = [&](ColdStageBank& bk) {
            bk.gate_t = alloc_dev<uint8_t>(S * max_g_t);
            bk.gate_suh = alloc_dev<uint16_t>(S * max_hidden);
            bk.gate_svh = alloc_dev<uint16_t>(S * max_inter);
            bk.up_t = alloc_dev<uint8_t>(S * max_u_t);
            bk.up_suh = alloc_dev<uint16_t>(S * max_hidden);
            bk.up_svh = alloc_dev<uint16_t>(S * max_inter);
            bk.down_t = alloc_dev<uint8_t>(S * max_d_t);
            bk.down_suh = alloc_dev<uint16_t>(S * max_inter);
            bk.down_svh = alloc_dev<uint16_t>(S * max_hidden);
            bk.topk_ids = alloc_dev<int32_t>(Tmax * top_k_sz);
        };
        alloc_bank_required(cold_banks[0]);
        cold_num_banks = 1;

        const size_t max_one_rec = max_g_t + max_u_t + max_d_t +
                                   (3u * max_hidden + 3u * max_inter) * sizeof(uint16_t);
        cold_stage_rec_stride = static_cast<size_t>(ds_cold_moe_align_up(static_cast<uint64_t>(max_one_rec), 64ull));
        cold_topk_pin_cap = Tmax * top_k_sz;
        int integrated_attr = 0;
        cudaDeviceGetAttribute(&integrated_attr, cudaDevAttrIntegrated, 0);
        cold_uva_zerocopy = (integrated_attr == 1);
        if (cold_stage_rec_stride > 0u) {
            h_cold_stage_pin[0].allocate(S * cold_stage_rec_stride, true, cold_uva_zerocopy);
            if (cold_uva_zerocopy && !h_cold_stage_pin[0].device_ptr()) {
                cold_uva_zerocopy = false;
            }
        }
        unsigned int topk_flags = cold_uva_zerocopy ? cudaHostAllocMapped : cudaHostAllocDefault;
        cuda_check(cudaHostAlloc(&h_cold_topk_pin[0],
                                 std::max<size_t>(16u, cold_topk_pin_cap) * sizeof(int32_t),
                                 topk_flags),
                   "cudaHostAlloc(h_cold_topk_pin)");
        d_cold_topk_pin[0] = nullptr;
        if (cold_uva_zerocopy) {
            void* dptr = nullptr;
            if (cudaHostGetDevicePointer(&dptr, h_cold_topk_pin[0], 0) == cudaSuccess && dptr != nullptr) {
                d_cold_topk_pin[0] = static_cast<int32_t*>(dptr);
            } else {
                cudaGetLastError();
                cold_uva_zerocopy = false;
            }
        }
        h_topk_ids_tmp.resize(Tmax * top_k_sz);

        // Record uniform layer dimensions for post-DSpark dynamic VRAM cache sizing.
        cold_cache_parity = plan_parity;
        cold_cache_dims_uniform = cache_dims_uniform;
        cold_cache_saw_exl3 = saw_exl3_moe;
        cold_cache_gate_t_stride = even_g_t;
        cold_cache_up_t_stride = even_u_t;
        cold_cache_down_t_stride = even_d_t;
        cold_cache_gate_t_stride_odd = odd_g_t;
        cold_cache_up_t_stride_odd = odd_u_t;
        cold_cache_down_t_stride_odd = odd_d_t;
        cold_cache_even_inter = even_inter;
        cold_cache_odd_inter = odd_inter;
        cold_cache_hidden_cap = max_hidden;

        const size_t even_slot_bytes = even_g_t + even_u_t + even_d_t +
                                       (3u * max_hidden + 3u * even_inter) * sizeof(uint16_t);
        const size_t odd_slot_bytes = odd_g_t + odd_u_t + odd_d_t +
                                      (3u * max_hidden + 3u * odd_inter) * sizeof(uint16_t);
        cold_cache_slot_stride = plan_parity
            ? ((even_slot_bytes + odd_slot_bytes + 1u) / 2u)
            : even_slot_bytes;
    }

    // Allocate optional 2nd double-buffering staging bank AFTER DSpark & temporary staging
    // buffers settle so tight-VRAM setups never OOM during DSpark load.
    void alloc_cold_moe_optional_bank(const DeepSeekConfig& cfg, size_t Tmax, int tp_rank) {
        if (!cold_moe_plan.active() || cold_num_banks != 1) return;

        const size_t S = kColdMoeStageSlots;
        const size_t top_k_sz = (size_t)std::max(1, cfg.num_experts_per_tok);
        const size_t max_g_t = cold_stage_gate_t_stride;
        const size_t max_u_t = cold_stage_up_t_stride;
        const size_t max_d_t = cold_stage_down_t_stride;
        const size_t max_inter = cold_stage_inter_cap;
        const size_t max_hidden = cold_stage_hidden_cap;
        const size_t max_one_rec = max_g_t + max_u_t + max_d_t +
                                   (3u * max_hidden + 3u * max_inter) * sizeof(uint16_t);
        const size_t bank_vram_bytes = S * max_one_rec + Tmax * top_k_sz * sizeof(int32_t);

        size_t free_b = 0u, total_b = 0u;
        bool try_bank1 = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                          free_b > bank_vram_bytes + (512ull << 20));
        if (try_bank1) {
            const size_t mark = owned_allocs.size();
            ColdStageBank& bk = cold_banks[1];
            bk.gate_t = try_alloc_dev<uint8_t>(S * max_g_t);
            bk.gate_suh = try_alloc_dev<uint16_t>(S * max_hidden);
            bk.gate_svh = try_alloc_dev<uint16_t>(S * max_inter);
            bk.up_t = try_alloc_dev<uint8_t>(S * max_u_t);
            bk.up_suh = try_alloc_dev<uint16_t>(S * max_hidden);
            bk.up_svh = try_alloc_dev<uint16_t>(S * max_inter);
            bk.down_t = try_alloc_dev<uint8_t>(S * max_d_t);
            bk.down_suh = try_alloc_dev<uint16_t>(S * max_inter);
            bk.down_svh = try_alloc_dev<uint16_t>(S * max_hidden);
            bk.topk_ids = try_alloc_dev<int32_t>(Tmax * top_k_sz);

            bool ok = (bk.gate_t && bk.gate_suh && bk.gate_svh &&
                       bk.up_t && bk.up_suh && bk.up_svh &&
                       bk.down_t && bk.down_suh && bk.down_svh && bk.topk_ids);
            if (ok && cold_stage_rec_stride > 0u) {
                try {
                    h_cold_stage_pin[1].allocate(S * cold_stage_rec_stride, true, cold_uva_zerocopy);
                    if (!h_cold_stage_pin[1].data()) ok = false;
                } catch (...) {
                    ok = false;
                }
            }
            if (ok) {
                unsigned int topk_flags = cold_uva_zerocopy ? cudaHostAllocMapped : cudaHostAllocDefault;
                if (cudaHostAlloc(&h_cold_topk_pin[1],
                                  std::max<size_t>(16u, cold_topk_pin_cap) * sizeof(int32_t),
                                  topk_flags) != cudaSuccess || !h_cold_topk_pin[1]) {
                    cudaGetLastError();
                    h_cold_topk_pin[1] = nullptr;
                    ok = false;
                } else if (cold_uva_zerocopy) {
                    void* dptr = nullptr;
                    if (cudaHostGetDevicePointer(&dptr, h_cold_topk_pin[1], 0) == cudaSuccess && dptr != nullptr) {
                        d_cold_topk_pin[1] = static_cast<int32_t*>(dptr);
                    } else {
                        cudaGetLastError();
                        d_cold_topk_pin[1] = nullptr;
                    }
                }
            }
            if (ok) {
                cold_num_banks = 2;
            } else {
                if (h_cold_topk_pin[1]) {
                    cudaFreeHost(h_cold_topk_pin[1]);
                    h_cold_topk_pin[1] = nullptr;
                }
                h_cold_stage_pin[1].release();
                free_allocs_since(mark);
                bk = ColdStageBank{};
            }
        }

        if (tp_rank == 0) {
            fprintf(stderr,
                    "[warpgrid-cold-moe] staging ready: io=%s banks=%d stage_slots=%u parity=%d\n",
                    cold_io_reader ? cold_io_reader->effective_io_path().c_str() : "none",
                    cold_num_banks, kColdMoeStageSlots, cold_cache_parity ? 1 : 0);
        }
    }

    // Allocate dynamic VRAM cold-expert cache pool AFTER DSpark weights/KV rings and temporary
    // staging buffers finish loading so free-VRAM accounting never crowds DSpark or batch graphs.
    void alloc_cold_moe_dyn_cache(const DeepSeekConfig& cfg, size_t Tmax,
                                  const DsColdMoeConfig& cm_cfg, int tp_rank, int tp_size) {
        if (!cold_moe_plan.active() || cm_cfg.cache_mb == 0) return;

        const size_t top_k_sz = (size_t)std::max(1, cfg.num_experts_per_tok);
        const bool plan_parity = cold_cache_parity;
        const size_t dyn_slot_stride = cold_cache_slot_stride;

        uint32_t local_want_slots = 0u;
        if (cold_cache_saw_exl3 && cold_cache_dims_uniform && dyn_slot_stride > 0u) {
            size_t free_b = 0u, total_b = 0u;
            uint64_t budget_bytes = 0ull;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const uint64_t os_avail = read_os_mem_available_bytes();
                budget_bytes = ds_cold_moe_dyn_cache_budget_bytes(
                    cm_cfg.cache_mb, static_cast<uint64_t>(free_b), os_avail);
            }
            uint64_t total_cold = 0ull;
            for (const auto& lp : cold_moe_plan.layers) total_cold += lp.n_cold;
            const int cap_limit = static_cast<int>(std::min<uint64_t>(total_cold, static_cast<uint64_t>(kDsColdMoeMaxDynSlots)));
            int slots_cand = ink::expert_slot_count(budget_bytes, static_cast<uint64_t>(dyn_slot_stride), cap_limit);
            if (plan_parity) slots_cand &= ~1;
            local_want_slots = static_cast<uint32_t>(std::max(0, slots_cand));
        }

        // Unconditional TP consensus: take minimum feasible slot count across all ranks.
        uint32_t target_dyn_slots = (tp_size > 1)
            ? comm.ctrl.allreduce_min_u32(local_want_slots, tp_rank)
            : local_want_slots;

        if (target_dyn_slots > 0u) {
            const size_t mark = owned_allocs.size();
            bool alloc_ok = (cold_cache_saw_exl3 && cold_cache_dims_uniform && dyn_slot_stride > 0u);
            if (alloc_ok) {
                b_topk_ids_dyn = try_alloc_dev<int32_t>(Tmax * top_k_sz);
                d_cold_dyn_slot_hits = try_alloc_dev<uint32_t>(static_cast<size_t>(target_dyn_slots));
                if (!b_topk_ids_dyn || !d_cold_dyn_slot_hits) alloc_ok = false;
            }
            if (alloc_ok) {
                if (cudaHostAlloc(&h_cold_dyn_slot_hits_pin,
                                  static_cast<size_t>(target_dyn_slots) * sizeof(uint32_t),
                                  cudaHostAllocDefault) != cudaSuccess || !h_cold_dyn_slot_hits_pin) {
                    cudaGetLastError();
                    h_cold_dyn_slot_hits_pin = nullptr;
                    alloc_ok = false;
                } else {
                    std::memset(h_cold_dyn_slot_hits_pin, 0,
                                static_cast<size_t>(target_dyn_slots) * sizeof(uint32_t));
                }
            }

            if (alloc_ok && plan_parity) {
                const size_t half = static_cast<size_t>(target_dyn_slots >> 1);
                const size_t tot = static_cast<size_t>(target_dyn_slots);
                d_cold_cache_gate_t = try_alloc_dev<uint8_t>(half * cold_cache_gate_t_stride);
                d_cold_cache_gate_t_odd = try_alloc_dev<uint8_t>(half * cold_cache_gate_t_stride_odd);
                d_cold_cache_gate_suh = try_alloc_dev<uint16_t>(tot * cold_cache_hidden_cap);
                d_cold_cache_gate_svh = try_alloc_dev<uint16_t>(half * cold_cache_even_inter);
                d_cold_cache_gate_svh_odd = try_alloc_dev<uint16_t>(half * cold_cache_odd_inter);
                d_cold_cache_up_t = try_alloc_dev<uint8_t>(half * cold_cache_up_t_stride);
                d_cold_cache_up_t_odd = try_alloc_dev<uint8_t>(half * cold_cache_up_t_stride_odd);
                d_cold_cache_up_suh = try_alloc_dev<uint16_t>(tot * cold_cache_hidden_cap);
                d_cold_cache_up_svh = try_alloc_dev<uint16_t>(half * cold_cache_even_inter);
                d_cold_cache_up_svh_odd = try_alloc_dev<uint16_t>(half * cold_cache_odd_inter);
                d_cold_cache_down_t = try_alloc_dev<uint8_t>(half * cold_cache_down_t_stride);
                d_cold_cache_down_t_odd = try_alloc_dev<uint8_t>(half * cold_cache_down_t_stride_odd);
                d_cold_cache_down_suh = try_alloc_dev<uint16_t>(half * cold_cache_even_inter);
                d_cold_cache_down_suh_odd = try_alloc_dev<uint16_t>(half * cold_cache_odd_inter);
                d_cold_cache_down_svh = try_alloc_dev<uint16_t>(tot * cold_cache_hidden_cap);
                if (!d_cold_cache_gate_t || !d_cold_cache_gate_t_odd || !d_cold_cache_gate_suh ||
                    !d_cold_cache_gate_svh || !d_cold_cache_gate_svh_odd ||
                    !d_cold_cache_up_t || !d_cold_cache_up_t_odd || !d_cold_cache_up_suh ||
                    !d_cold_cache_up_svh || !d_cold_cache_up_svh_odd ||
                    !d_cold_cache_down_t || !d_cold_cache_down_t_odd ||
                    !d_cold_cache_down_suh || !d_cold_cache_down_suh_odd || !d_cold_cache_down_svh) {
                    alloc_ok = false;
                }
            } else if (alloc_ok) {
                const size_t tot = static_cast<size_t>(target_dyn_slots);
                d_cold_cache_gate_t = try_alloc_dev<uint8_t>(tot * cold_cache_gate_t_stride);
                d_cold_cache_gate_suh = try_alloc_dev<uint16_t>(tot * cold_cache_hidden_cap);
                d_cold_cache_gate_svh = try_alloc_dev<uint16_t>(tot * cold_cache_even_inter);
                d_cold_cache_up_t = try_alloc_dev<uint8_t>(tot * cold_cache_up_t_stride);
                d_cold_cache_up_suh = try_alloc_dev<uint16_t>(tot * cold_cache_hidden_cap);
                d_cold_cache_up_svh = try_alloc_dev<uint16_t>(tot * cold_cache_even_inter);
                d_cold_cache_down_t = try_alloc_dev<uint8_t>(tot * cold_cache_down_t_stride);
                d_cold_cache_down_suh = try_alloc_dev<uint16_t>(tot * cold_cache_even_inter);
                d_cold_cache_down_svh = try_alloc_dev<uint16_t>(tot * cold_cache_hidden_cap);
                if (!d_cold_cache_gate_t || !d_cold_cache_gate_suh || !d_cold_cache_gate_svh ||
                    !d_cold_cache_up_t || !d_cold_cache_up_suh || !d_cold_cache_up_svh ||
                    !d_cold_cache_down_t || !d_cold_cache_down_suh || !d_cold_cache_down_svh) {
                    alloc_ok = false;
                }
            }

            // Unconditional TP allocation consensus.
            if (tp_size > 1) {
                alloc_ok = (comm.ctrl.allreduce_and_u8(alloc_ok ? 1u : 0u, tp_rank) != 0u);
            }

            if (alloc_ok) {
                const uint64_t exact_budget = static_cast<uint64_t>(target_dyn_slots) * static_cast<uint64_t>(dyn_slot_stride);
                cold_vram_cache.init(cold_moe_plan, exact_budget, static_cast<uint64_t>(dyn_slot_stride), target_dyn_slots);
                cold_vram_cache.clear_dirty();
            } else {
                free_allocs_since(mark);
                if (h_cold_dyn_slot_hits_pin) {
                    cudaFreeHost(h_cold_dyn_slot_hits_pin);
                    h_cold_dyn_slot_hits_pin = nullptr;
                }
                b_topk_ids_dyn = nullptr;
                d_cold_dyn_slot_hits = nullptr;
                d_cold_cache_gate_t = nullptr;
                d_cold_cache_gate_suh = nullptr;
                d_cold_cache_gate_svh = nullptr;
                d_cold_cache_up_t = nullptr;
                d_cold_cache_up_suh = nullptr;
                d_cold_cache_up_svh = nullptr;
                d_cold_cache_down_t = nullptr;
                d_cold_cache_down_suh = nullptr;
                d_cold_cache_down_svh = nullptr;
                d_cold_cache_gate_t_odd = nullptr;
                d_cold_cache_gate_svh_odd = nullptr;
                d_cold_cache_up_t_odd = nullptr;
                d_cold_cache_up_svh_odd = nullptr;
                d_cold_cache_down_t_odd = nullptr;
                d_cold_cache_down_suh_odd = nullptr;
                cold_vram_cache.reset();
            }
        }

        if (tp_rank == 0) {
            const double dyn_mib = static_cast<double>(cold_vram_cache.dyn_slots()) *
                                   static_cast<double>(dyn_slot_stride) / (1024.0 * 1024.0);
            fprintf(stderr,
                    "[warpgrid-cold-moe] dynamic VRAM cache: slots=%u (%.1f MiB, parity=%d)\n",
                    cold_vram_cache.dyn_slots(), dyn_mib, cold_cache_parity ? 1 : 0);
        }
    }

    bool can_use_cold_dyn_cache_layer(const CudaLayerWeights& lw) const noexcept {
        if (!cold_vram_cache.active() || !d_cold_cache_gate_t || !b_topk_ids_dyn) return false;
        if (!lw.ffn_gate_exps.is_exl3() || !lw.ffn_up_exps.is_exl3() || !lw.ffn_down_exps.is_exl3()) return false;
        if (lw.ffn_gate_exps.cols != cold_cache_hidden_cap ||
            lw.ffn_up_exps.cols != cold_cache_hidden_cap ||
            lw.ffn_down_exps.rows != cold_cache_hidden_cap ||
            lw.ffn_gate_exps.rows != cold_cache_even_inter ||
            lw.ffn_up_exps.rows != cold_cache_even_inter ||
            lw.ffn_down_exps.cols != cold_cache_even_inter ||
            lw.ffn_gate_exps.group_stride_bytes > cold_cache_gate_t_stride ||
            lw.ffn_up_exps.group_stride_bytes > cold_cache_up_t_stride ||
            lw.ffn_down_exps.group_stride_bytes > cold_cache_down_t_stride) {
            return false;
        }
        if (cold_cache_parity) {
            if (!d_cold_cache_gate_t_odd ||
                !lw.ffn_gate_exps_odd.is_exl3() || !lw.ffn_up_exps_odd.is_exl3() || !lw.ffn_down_exps_odd.is_exl3() ||
                lw.ffn_gate_exps_odd.cols != cold_cache_hidden_cap ||
                lw.ffn_up_exps_odd.cols != cold_cache_hidden_cap ||
                lw.ffn_down_exps_odd.rows != cold_cache_hidden_cap ||
                lw.ffn_gate_exps_odd.rows != cold_cache_odd_inter ||
                lw.ffn_up_exps_odd.rows != cold_cache_odd_inter ||
                lw.ffn_down_exps_odd.cols != cold_cache_odd_inter ||
                lw.ffn_gate_exps_odd.group_stride_bytes > cold_cache_gate_t_stride_odd ||
                lw.ffn_up_exps_odd.group_stride_bytes > cold_cache_up_t_stride_odd ||
                lw.ffn_down_exps_odd.group_stride_bytes > cold_cache_down_t_stride_odd ||
                lw.ffn_gate_exps.exl3_bits != lw.ffn_gate_exps_odd.exl3_bits ||
                lw.ffn_up_exps.exl3_bits != lw.ffn_up_exps_odd.exl3_bits ||
                lw.ffn_down_exps.exl3_bits != lw.ffn_down_exps_odd.exl3_bits) {
                return false;
            }
        } else if (lw.ffn_gate_exps_odd.ptr != nullptr) {
            return false;
        }
        return true;
    }

    // Sync dirty rows of host indirection table h_expert_to_slot -> fixed device table d_cold_expert_to_hot.
    // Must be called BETWEEN CUDA Graph launches (never inside capture) so buffer pointers never change.
    void sync_cold_vram_cache_dir_async() {
        if (!cold_vram_cache.active() || !cold_vram_cache.dirty() ||
            !d_cold_expert_to_hot || !h_cold_expert_to_slot_pin) {
            return;
        }
        cold_vram_cache.flush_dirty_layers([&](int l, const int32_t* row_ptr, uint32_t n_exp) {
            const size_t off = static_cast<size_t>(l) * static_cast<size_t>(n_exp);
            const size_t nb = static_cast<size_t>(n_exp) * sizeof(int32_t);
            std::memcpy(h_cold_expert_to_slot_pin + off, row_ptr, nb);
            cuda_check(cudaMemcpyAsync(d_cold_expert_to_hot + off, h_cold_expert_to_slot_pin + off,
                                       nb, cudaMemcpyHostToDevice, stream),
                       "cold_moe_sync_dir");
        });
    }

    void collect_eager_cold_dyn_hits() {
        if (!cold_vram_cache.active() || !d_cold_miss_flag || !h_cold_miss_pin) return;
        cuda_check(cudaMemcpyAsync(h_cold_miss_pin + 3, d_cold_miss_flag + 3, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "cold_moe_d2h_eager_dyn_hits");
        cuda_check(cudaStreamSynchronize(stream), "cold_moe_eager_dyn_hits_sync");
        cold_moe_dyn_vram_hits += static_cast<uint64_t>(h_cold_miss_pin[3]);
    }

    // Harvest per-slot device hit counts from d_cold_dyn_slot_hits into DsColdVramCache before
    // eviction/promotion so graph-resident hits feed real LFU frequency and LRU recency.
    void ingest_cold_dyn_slot_hits() {
        if (!cold_vram_cache.active() || !d_cold_dyn_slot_hits || !h_cold_dyn_slot_hits_pin) return;
        const size_t n = static_cast<size_t>(cold_vram_cache.dyn_slots());
        if (n == 0u) return;
        cuda_check(cudaMemcpyAsync(h_cold_dyn_slot_hits_pin, d_cold_dyn_slot_hits,
                                   n * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                   "cold_moe_d2h_slot_hits");
        cuda_check(cudaMemsetAsync(d_cold_dyn_slot_hits, 0, n * sizeof(uint32_t), stream),
                   "cold_moe_zero_slot_hits");
        cuda_check(cudaStreamSynchronize(stream), "cold_moe_slot_hits_sync");
        cold_vram_cache.record_device_hits(h_cold_dyn_slot_hits_pin, n);
    }

    // Execute dynamically cached cold experts in VRAM (CUDA Graph-capturable; early-exits if 0 active).
    void run_exl3_moe_cold_dyn_cache(const CudaLayerWeights& lw,
                                     uint32_t T, uint32_t top_k_u, float swiglu_clamp,
                                     bool norm_is_bf16, bool accum_bf16, uint16_t* out_bf16) {
        if (!can_use_cold_dyn_cache_layer(lw)) return;
        const uint32_t dyn_n = cold_vram_cache.dyn_slots();
        if (dyn_n == 0u) return;

        cuda_exl3::Exl3ParitySplit dyn_parity{};
        const cuda_exl3::Exl3ParitySplit* parity_ptr = nullptr;
        if (cold_cache_parity) {
            dyn_parity.gate_trellis_odd = d_cold_cache_gate_t_odd;
            dyn_parity.gate_svh_odd = d_cold_cache_gate_svh_odd;
            dyn_parity.gate_stride_odd = static_cast<uint32_t>(cold_cache_gate_t_stride_odd);
            dyn_parity.up_trellis_odd = d_cold_cache_up_t_odd;
            dyn_parity.up_svh_odd = d_cold_cache_up_svh_odd;
            dyn_parity.up_stride_odd = static_cast<uint32_t>(cold_cache_up_t_stride_odd);
            dyn_parity.down_trellis_odd = d_cold_cache_down_t_odd;
            dyn_parity.down_suh_odd = d_cold_cache_down_suh_odd;
            dyn_parity.down_stride_odd = static_cast<uint32_t>(cold_cache_down_t_stride_odd);
            dyn_parity.odd_inter = static_cast<uint32_t>(cold_cache_odd_inter);
            parity_ptr = &dyn_parity;
        }

        const uint16_t* down_suh_fused =
            (lw.ffn_down_exps.cols == lw.ffn_gate_exps.rows) ? d_cold_cache_down_suh : nullptr;
        bool act_is_f16_xh = false;
        cuda_exl3::launch_exl3_moe_gate_up_swiglu(
            b_norm,
            d_cold_cache_gate_t, d_cold_cache_gate_suh, d_cold_cache_gate_svh,
            lw.ffn_gate_exps.exl3_bits, static_cast<uint32_t>(cold_cache_gate_t_stride),
            d_cold_cache_up_t, d_cold_cache_up_suh, d_cold_cache_up_svh,
            lw.ffn_up_exps.exl3_bits, static_cast<uint32_t>(cold_cache_up_t_stride),
            b_topk_ids_dyn, b_exl3_xh, b_ffn_act,
            T, top_k_u, lw.ffn_gate_exps.rows, lw.ffn_gate_exps.cols,
            0u, dyn_n, swiglu_clamp, stream,
            b_ffn_gate, b_ffn_up, down_suh_fused, &act_is_f16_xh, false, norm_is_bf16,
            nullptr, parity_ptr);
        if (accum_bf16 && out_bf16 != nullptr) {
            cuda_exl3::launch_exl3_moe_down_accum_bf16(
                b_ffn_act,
                d_cold_cache_down_t, d_cold_cache_down_suh, d_cold_cache_down_svh,
                lw.ffn_down_exps.exl3_bits, static_cast<uint32_t>(cold_cache_down_t_stride),
                b_topk_ids_dyn, b_topk_w, b_exl3_xh, out_bf16,
                T, top_k_u, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                0u, dyn_n, stream,
                lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits, act_is_f16_xh, parity_ptr);
        } else {
            cuda_exl3::launch_exl3_moe_down_accum(
                b_ffn_act,
                d_cold_cache_down_t, d_cold_cache_down_suh, d_cold_cache_down_svh,
                lw.ffn_down_exps.exl3_bits, static_cast<uint32_t>(cold_cache_down_t_stride),
                b_topk_ids_dyn, b_topk_w, b_exl3_xh, b_sub_out,
                T, top_k_u, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                0u, dyn_n, stream,
                lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits, act_is_f16_xh,
                nullptr, parity_ptr);
        }
    }

    // Async H2D promotion of one cold expert from pinned staging bytes into dynamic VRAM cache slot.
    void enqueue_cold_cache_promote_async(int dyn_slot, bool is_odd,
                                          const DsColdMoeRecord& rec,
                                          const uint8_t* pinned_bytes) {
        const size_t le = static_cast<size_t>(dyn_slot);
        const size_t e_idx = cold_cache_parity ? (le >> 1) : le;
        const bool use_odd = cold_cache_parity && is_odd;

        uint8_t* dst_gate_t = (use_odd ? d_cold_cache_gate_t_odd : d_cold_cache_gate_t) +
                              e_idx * (use_odd ? cold_cache_gate_t_stride_odd : cold_cache_gate_t_stride);
        uint16_t* dst_gate_suh = d_cold_cache_gate_suh + le * cold_cache_hidden_cap;
        uint16_t* dst_gate_svh = (use_odd ? d_cold_cache_gate_svh_odd : d_cold_cache_gate_svh) +
                                 e_idx * (use_odd ? cold_cache_odd_inter : cold_cache_even_inter);
        uint8_t* dst_up_t = (use_odd ? d_cold_cache_up_t_odd : d_cold_cache_up_t) +
                            e_idx * (use_odd ? cold_cache_up_t_stride_odd : cold_cache_up_t_stride);
        uint16_t* dst_up_suh = d_cold_cache_up_suh + le * cold_cache_hidden_cap;
        uint16_t* dst_up_svh = (use_odd ? d_cold_cache_up_svh_odd : d_cold_cache_up_svh) +
                               e_idx * (use_odd ? cold_cache_odd_inter : cold_cache_even_inter);
        uint8_t* dst_down_t = (use_odd ? d_cold_cache_down_t_odd : d_cold_cache_down_t) +
                              e_idx * (use_odd ? cold_cache_down_t_stride_odd : cold_cache_down_t_stride);
        uint16_t* dst_down_suh = (use_odd ? d_cold_cache_down_suh_odd : d_cold_cache_down_suh) +
                                 e_idx * (use_odd ? cold_cache_odd_inter : cold_cache_even_inter);
        uint16_t* dst_down_svh = d_cold_cache_down_svh + le * cold_cache_hidden_cap;

        size_t off = 0u;
        auto push = [&](void* d_dst, size_t nb) {
            cuda_check(cudaMemcpyAsync(d_dst, pinned_bytes + off, nb,
                                       cudaMemcpyHostToDevice, cold_h2d_stream),
                       "cold_moe_h2d_promote");
            off += nb;
        };
        push(dst_gate_t, rec.gate_t_bytes);
        push(dst_gate_suh, rec.suh_gate_bytes);
        push(dst_gate_svh, rec.svh_gate_bytes);
        push(dst_up_t, rec.up_t_bytes);
        push(dst_up_suh, rec.suh_up_bytes);
        push(dst_up_svh, rec.svh_up_bytes);
        push(dst_down_t, rec.down_t_bytes);
        push(dst_down_suh, rec.suh_down_bytes);
        push(dst_down_svh, rec.svh_down_bytes);
    }

    // Eagerly read (batched io_uring) and double-buffer async H2D + compute any uncached cold experts
    // routed in layer_idx on top of b_sub_out (or out_bf16), promoting misses into the dynamic VRAM cache.
    void run_exl3_moe_cold_staged(int layer_idx, const CudaLayerWeights& lw,
                                  uint32_t T, uint32_t top_k_u, float swiglu_clamp,
                                  bool norm_is_bf16, bool accum_bf16, uint16_t* out_bf16) {
        if (!cold_moe_plan.active() || !cold_moe_reader.is_open() || !cold_io_reader || cold_num_banks <= 0) return;
        const size_t slots = (size_t)T * (size_t)top_k_u;
        if (slots == 0u) return;

        cuda_check(cudaMemcpyAsync(h_cold_miss_pin + 1, d_cold_miss_flag + 1, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream), "cold_moe_d2h_flag");
        cuda_check(cudaStreamSynchronize(stream), "cold_moe_flag_sync");
        if (h_cold_miss_pin[1] == 0u) return;

        if (h_topk_ids_tmp.size() < slots) h_topk_ids_tmp.resize(slots);
        cuda_check(cudaMemcpy(h_topk_ids_tmp.data(), b_topk_ids, slots * sizeof(int32_t),
                              cudaMemcpyDeviceToHost), "cold_moe_d2h_topk");

        const auto& lp = cold_moe_plan.layers[(size_t)layer_idx];
        const bool parity = lp.parity_split && lw.ffn_gate_exps_odd.ptr != nullptr;
        const bool use_dyn_cache = can_use_cold_dyn_cache_layer(lw);

        std::vector<uint32_t> cold_lists[2];
        for (size_t i = 0; i < slots; ++i) {
            int32_t e = h_topk_ids_tmp[i];
            if (e < 0 || (uint32_t)e >= lp.n_experts) continue;
            if (use_dyn_cache) {
                if (cold_vram_cache.lookup_dyn_slot(layer_idx, (uint32_t)e) >= 0) continue;
                if (cold_vram_cache.is_resident(layer_idx, (uint32_t)e)) continue;
            }
            if (lp.expert_to_cold[(size_t)e] < 0) continue;
            int grp = (parity && ((e & 1) != 0)) ? 1 : 0;
            auto& vec = cold_lists[grp];
            if (std::find(vec.begin(), vec.end(), (uint32_t)e) == vec.end()) {
                vec.push_back((uint32_t)e);
            }
        }

        struct StageChunk {
            int grp = 0;
            size_t base = 0;
            uint32_t count = 0;
        };
        std::vector<StageChunk> chunks;
        int n_groups = parity ? 2 : 1;
        for (int grp = 0; grp < n_groups; ++grp) {
            const auto& cvec = cold_lists[grp];
            for (size_t base = 0; base < cvec.size(); base += kColdMoeStageSlots) {
                uint32_t chunk_n = (uint32_t)std::min<size_t>(kColdMoeStageSlots, cvec.size() - base);
                chunks.push_back(StageChunk{grp, base, chunk_n});
            }
        }
        if (chunks.empty()) return;

        // Guard pinned/device topk buffers if slots ever exceeds initial Tmax*top_k.
        if (slots > cold_topk_pin_cap) {
            cuda_check(cudaStreamSynchronize(cold_h2d_stream), "cold_moe_grow_h2d_sync");
            cuda_check(cudaStreamSynchronize(stream), "cold_moe_grow_compute_sync");
            for (int b = 0; b < cold_num_banks; ++b) {
                if (h_cold_topk_pin[b]) {
                    cudaFreeHost(h_cold_topk_pin[b]);
                    h_cold_topk_pin[b] = nullptr;
                }
                cuda_check(cudaHostAlloc(&h_cold_topk_pin[b], slots * sizeof(int32_t), cudaHostAllocDefault),
                           "cudaHostAlloc(h_cold_topk_pin_grow)");
                cold_banks[b].topk_ids = alloc_dev<int32_t>(slots);
                cold_bank_h2d_in_flight[b] = false;
                cold_bank_compute_in_flight[b] = false;
            }
            cold_topk_pin_cap = slots;
        }

        // Feed accumulated GPU graph/eager per-slot hits into LFU/LRU before victim selection.
        if (use_dyn_cache) {
            ingest_cold_dyn_slot_hits();
        }

        bool any_dir_dirty = false;
        ColdStageBank zc_banks[kColdMoeNumBanks]{};
        bool zc_bank_active[kColdMoeNumBanks] = {false, false};

        auto stage_and_h2d_chunk = [&](size_t ci, int bank) {
            const StageChunk& ch = chunks[ci];
            const auto& cvec = cold_lists[ch.grp];
            const CudaWeightBuf& wg = (ch.grp == 1) ? lw.ffn_gate_exps_odd : lw.ffn_gate_exps;
            const CudaWeightBuf& wu = (ch.grp == 1) ? lw.ffn_up_exps_odd : lw.ffn_up_exps;
            const CudaWeightBuf& wd = (ch.grp == 1) ? lw.ffn_down_exps_odd : lw.ffn_down_exps;
            const ColdStageBank& bk = cold_banks[bank];

            if (cold_bank_h2d_in_flight[bank]) {
                cuda_check(cudaEventSynchronize(ev_cold_h2d_done[bank]), "cold_moe_wait_h2d_pin");
            }
            if (zc_bank_active[bank] && cold_bank_compute_in_flight[bank]) {
                cuda_check(cudaEventSynchronize(ev_cold_compute_done[bank]), "cold_moe_wait_zc_compute");
                cold_bank_compute_in_flight[bank] = false;
            }
            zc_bank_active[bank] = false;

            std::array<DsColdMoeRecord, kColdMoeStageSlots> recs{};
            std::array<const uint8_t*, kColdMoeStageSlots> ptrs{};
            uint8_t* pin_buf = static_cast<uint8_t*>(h_cold_stage_pin[bank].data());
            const size_t pin_cap = h_cold_stage_pin[bank].size();

            cold_moe_reader.stage_experts_batched<kColdMoeStageSlots>(
                static_cast<uint32_t>(layer_idx), cvec.data() + ch.base, ch.count,
                pin_buf, pin_cap, *cold_io_reader,
                [&](size_t s, const DsColdMoeRecord& rec, const uint8_t* bytes) {
                    ++cold_moe_expert_fetches;
                    cold_moe_read_bytes += rec.total_bytes;
                    recs[s] = rec;
                    ptrs[s] = bytes;
                });

            int32_t* h_ids = h_cold_topk_pin[bank];
            for (size_t i = 0; i < slots; ++i) {
                int32_t e = h_topk_ids_tmp[i];
                int32_t mapped = -1;
                for (uint32_t s = 0u; s < ch.count; ++s) {
                    if (e == (int32_t)cvec[ch.base + s]) {
                        mapped = (int32_t)s;
                        break;
                    }
                }
                h_ids[i] = mapped;
            }

            const bool use_zc = (ch.count == 1u && cold_uva_zerocopy &&
                                 h_cold_stage_pin[bank].device_ptr() != nullptr &&
                                 d_cold_topk_pin[bank] != nullptr);
            if (use_zc) {
                const DsColdMoeRecord& rec = recs[0];
                const uint8_t* bytes = ptrs[0];
                const size_t base_off = static_cast<size_t>(bytes - pin_buf);
                uint8_t* d_base = static_cast<uint8_t*>(h_cold_stage_pin[bank].device_ptr()) + base_off;
                size_t off = 0u;
                ColdStageBank& zb = zc_banks[bank];
                zb.gate_t = d_base + off; off += rec.gate_t_bytes;
                zb.gate_suh = reinterpret_cast<uint16_t*>(d_base + off); off += rec.suh_gate_bytes;
                zb.gate_svh = reinterpret_cast<uint16_t*>(d_base + off); off += rec.svh_gate_bytes;
                zb.up_t = d_base + off; off += rec.up_t_bytes;
                zb.up_suh = reinterpret_cast<uint16_t*>(d_base + off); off += rec.suh_up_bytes;
                zb.up_svh = reinterpret_cast<uint16_t*>(d_base + off); off += rec.svh_up_bytes;
                zb.down_t = d_base + off; off += rec.down_t_bytes;
                zb.down_suh = reinterpret_cast<uint16_t*>(d_base + off); off += rec.suh_down_bytes;
                zb.down_svh = reinterpret_cast<uint16_t*>(d_base + off); off += rec.svh_down_bytes;
                zb.topk_ids = d_cold_topk_pin[bank];
                zc_bank_active[bank] = true;

                bool promo_enqueued = false;
                if (use_dyn_cache) {
                    const uint32_t eid = cvec[ch.base];
                    const bool is_odd = (ch.grp == 1);
                    auto prom = cold_vram_cache.promote(
                        layer_idx, eid,
                        [&](int dyn_slot) {
                            enqueue_cold_cache_promote_async(dyn_slot, is_odd, rec, bytes);
                            promo_enqueued = true;
                        },
                        true);
                    if (prom.dyn_slot >= 0 && !prom.already_resident) {
                        ++cold_moe_vram_promotions;
                        any_dir_dirty = true;
                    }
                }
                if (promo_enqueued) {
                    cuda_check(cudaEventRecord(ev_cold_h2d_done[bank], cold_h2d_stream), "cold_moe_rec_h2d_zc_promo");
                    cold_bank_h2d_in_flight[bank] = true;
                } else {
                    cold_bank_h2d_in_flight[bank] = false;
                }
                return;
            }

            if (cold_bank_compute_in_flight[bank]) {
                cuda_check(cudaStreamWaitEvent(cold_h2d_stream, ev_cold_compute_done[bank], 0),
                           "cold_moe_h2d_wait_compute");
            }

            cuda_check(cudaMemcpyAsync(bk.topk_ids, h_ids, slots * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cold_h2d_stream),
                       "cold_moe_h2d_ids");

            for (uint32_t s = 0u; s < ch.count; ++s) {
                const DsColdMoeRecord& rec = recs[s];
                const uint8_t* bytes = ptrs[s];
                size_t off = 0u;
                auto push = [&](void* d_dst, size_t nb) {
                    cuda_check(cudaMemcpyAsync(d_dst, bytes + off, nb,
                                               cudaMemcpyHostToDevice, cold_h2d_stream),
                               "cold_moe_h2d_stage");
                    off += nb;
                };
                push(bk.gate_t + (size_t)s * wg.group_stride_bytes, rec.gate_t_bytes);
                push(bk.gate_suh + (size_t)s * wg.cols, rec.suh_gate_bytes);
                push(bk.gate_svh + (size_t)s * wg.rows, rec.svh_gate_bytes);
                push(bk.up_t + (size_t)s * wu.group_stride_bytes, rec.up_t_bytes);
                push(bk.up_suh + (size_t)s * wu.cols, rec.suh_up_bytes);
                push(bk.up_svh + (size_t)s * wu.rows, rec.svh_up_bytes);
                push(bk.down_t + (size_t)s * wd.group_stride_bytes, rec.down_t_bytes);
                push(bk.down_suh + (size_t)s * wd.cols, rec.suh_down_bytes);
                push(bk.down_svh + (size_t)s * wd.rows, rec.svh_down_bytes);

                if (use_dyn_cache) {
                    const uint32_t eid = cvec[ch.base + s];
                    const bool is_odd = (ch.grp == 1);
                    auto prom = cold_vram_cache.promote(
                        layer_idx, eid,
                        [&](int dyn_slot) {
                            enqueue_cold_cache_promote_async(dyn_slot, is_odd, rec, bytes);
                        },
                        true);
                    if (prom.dyn_slot >= 0 && !prom.already_resident) {
                        ++cold_moe_vram_promotions;
                        any_dir_dirty = true;
                    }
                }
            }

            cuda_check(cudaEventRecord(ev_cold_h2d_done[bank], cold_h2d_stream), "cold_moe_rec_h2d");
            cold_bank_h2d_in_flight[bank] = true;
        };

        auto launch_chunk_compute = [&](size_t ci, int bank) {
            const StageChunk& ch = chunks[ci];
            const CudaWeightBuf& wg = (ch.grp == 1) ? lw.ffn_gate_exps_odd : lw.ffn_gate_exps;
            const CudaWeightBuf& wu = (ch.grp == 1) ? lw.ffn_up_exps_odd : lw.ffn_up_exps;
            const CudaWeightBuf& wd = (ch.grp == 1) ? lw.ffn_down_exps_odd : lw.ffn_down_exps;
            const ColdStageBank& bk = zc_bank_active[bank] ? zc_banks[bank] : cold_banks[bank];

            if (cold_bank_h2d_in_flight[bank]) {
                cuda_check(cudaStreamWaitEvent(stream, ev_cold_h2d_done[bank], 0), "cold_moe_compute_wait_h2d");
            }

            const uint16_t* down_suh_fused = (wd.cols == wg.rows) ? bk.down_suh : nullptr;
            bool act_is_f16_xh = false;
            cuda_exl3::launch_exl3_moe_gate_up_swiglu(
                b_norm,
                bk.gate_t, bk.gate_suh, bk.gate_svh, wg.exl3_bits, wg.group_stride_bytes,
                bk.up_t, bk.up_suh, bk.up_svh, wu.exl3_bits, wu.group_stride_bytes,
                bk.topk_ids, b_exl3_xh, b_ffn_act,
                T, top_k_u, wg.rows, wg.cols,
                0u, ch.count, swiglu_clamp, stream,
                b_ffn_gate, b_ffn_up, down_suh_fused, &act_is_f16_xh, false, norm_is_bf16,
                nullptr, nullptr);
            if (accum_bf16 && out_bf16 != nullptr) {
                cuda_exl3::launch_exl3_moe_down_accum_bf16(
                    b_ffn_act,
                    bk.down_t, bk.down_suh, bk.down_svh, wd.exl3_bits, wd.group_stride_bytes,
                    bk.topk_ids, b_topk_w, b_exl3_xh, out_bf16,
                    T, top_k_u, wd.rows, wd.cols,
                    0u, ch.count, stream,
                    wg.exl3_bits == wu.exl3_bits, act_is_f16_xh, nullptr);
            } else {
                cuda_exl3::launch_exl3_moe_down_accum(
                    b_ffn_act,
                    bk.down_t, bk.down_suh, bk.down_svh, wd.exl3_bits, wd.group_stride_bytes,
                    bk.topk_ids, b_topk_w, b_exl3_xh, b_sub_out,
                    T, top_k_u, wd.rows, wd.cols,
                    0u, ch.count, stream,
                    wg.exl3_bits == wu.exl3_bits, act_is_f16_xh, nullptr, nullptr);
            }
            cuda_check(cudaEventRecord(ev_cold_compute_done[bank], stream), "cold_moe_rec_compute");
            cold_bank_compute_in_flight[bank] = true;
        };

        // Prime chunk 0, then overlap chunk ci+1 batched io_uring + async H2D with chunk ci GPU compute.
        const int b0 = cold_bank_cursor % cold_num_banks;
        stage_and_h2d_chunk(0u, b0);
        for (size_t ci = 0u; ci < chunks.size(); ++ci) {
            const int b = (cold_bank_cursor + static_cast<int>(ci)) % cold_num_banks;
            launch_chunk_compute(ci, b);
            if (ci + 1u < chunks.size()) {
                const int nb = (cold_bank_cursor + static_cast<int>(ci + 1u)) % cold_num_banks;
                stage_and_h2d_chunk(ci + 1u, nb);
            }
        }
        cold_bank_cursor = (cold_bank_cursor + static_cast<int>(chunks.size())) % cold_num_banks;

        // Flush dirty directory rows on stream after promotions so later layers in this step see
        // exact updated ownership (invalidating any evicted entries before later layers execute).
        if (any_dir_dirty && cold_vram_cache.dirty()) {
            sync_cold_vram_cache_dir_async();
        }
    }

    void run_linear(const CudaWeightBuf& w, const float* x, float* y, uint32_t T) {
        if (w.is_exl3()) {
            cuda_exl3::launch_exl3_gemv(x, w.ptr, w.exl3_suh, w.exl3_svh, b_exl3_xh, y, T, w.rows, w.cols, w.exl3_bits, stream, w.exl3_n_major);
        } else {
            cuda_gguf::launch_gemv(w.type, x, w.ptr, y, T, w.rows, w.cols, stream);
        }
    }

    void run_dual_linear(const CudaWeightBuf& wa, const CudaWeightBuf& wb, const float* x, float* ya, float* yb, uint32_t T) {
        if (wa.is_exl3() && wb.is_exl3() && wa.cols == wb.cols && wa.exl3_n_major == wb.exl3_n_major) {
            cuda_exl3::launch_exl3_dual_dense(
                x, wa.ptr, wa.exl3_suh, wa.exl3_svh, wa.exl3_bits, wa.rows,
                wb.ptr, wb.exl3_suh, wb.exl3_svh, wb.exl3_bits, wb.rows,
                b_exl3_xh, ya, yb, T, wa.cols, stream, wa.exl3_n_major);
        } else {
            run_linear(wa, x, ya, T);
            run_linear(wb, x, yb, T);
        }
    }

    void run_gate_up_swiglu(const CudaWeightBuf& wg, const CudaWeightBuf& wu, const float* x, float* out_act,
                            uint32_t T, float clamp) {
        if (wg.is_exl3() && wu.is_exl3() && wg.rows == wu.rows && wg.cols == wu.cols && wg.exl3_n_major == wu.exl3_n_major) {
            cuda_exl3::launch_exl3_dense_gate_up_swiglu(
                x, wg.ptr, wg.exl3_suh, wg.exl3_svh, wg.exl3_bits,
                wu.ptr, wu.exl3_suh, wu.exl3_svh, wu.exl3_bits,
                b_exl3_xh, b_ffn_gate, b_ffn_up, out_act, T, wg.rows, wg.cols, clamp, stream, wg.exl3_n_major);
        } else if (!wg.is_exl3() && !wu.is_exl3() && wg.type == wu.type && wg.rows == wu.rows && wg.cols == wu.cols) {
            cuda_gguf::launch_gemv_gate_up_swiglu(wg.type, x, wg.ptr, wu.ptr, out_act, T, wg.rows, wg.cols, clamp, stream);
        } else {
            run_linear(wg, x, b_ffn_gate, T);
            run_linear(wu, x, b_ffn_up, T);
            cuda_gguf::launch_swiglu(b_ffn_gate, b_ffn_up, out_act, (uint32_t)((size_t)T * wg.rows), clamp, stream);
        }
    }

    bool can_overlap_shexp(const CudaLayerWeights& lw, uint32_t T, uint32_t top_k_u) const {
        return shexp_stream != nullptr && b_shexp_xh != nullptr &&
               T > 0u && T <= kMaxShexpOverlapT &&
               (shexp_tp || comm.tp_size <= 1 || comm.tp_rank == 0) &&
               lw.ffn_gate_shexp.is_exl3() && lw.ffn_up_shexp.is_exl3() && lw.ffn_down_shexp.is_exl3() &&
               lw.ffn_gate_shexp.rows == lw.ffn_up_shexp.rows &&
               lw.ffn_gate_shexp.cols == lw.ffn_up_shexp.cols &&
               lw.ffn_gate_shexp.exl3_n_major == lw.ffn_up_shexp.exl3_n_major &&
               !lw.router.is_exl3() &&
               top_k_u > 0u && lw.ffn_gate_exps.groups > 0u && lw.ffn_gate_exps.is_exl3();
    }

    static bool folded_shexp_bits_supported(uint32_t rb, uint32_t sb) {
        if (rb == 6u && (sb == 6u || sb == 8u || sb == 10u || sb == 12u)) return true;
        if (rb == 8u && (sb == 8u || sb == 10u || sb == 12u)) return true;
        if (rb == 4u && (sb == 8u || sb == 10u)) return true;
        if ((rb == 10u && sb == 10u) || (rb == 12u && sb == 12u)) return true;
        if (rb == 5u && (sb == 5u || sb == 6u || sb == 8u || sb == 10u)) return true;
        if (rb == 7u && (sb == 8u || sb == 10u)) return true;
        return false;
    }

    bool try_make_folded_shexp(const CudaLayerWeights& lw, uint32_t T, uint32_t top_k_u,
                               float shexp_clamp, cuda_exl3::Exl3FoldedShexp& out) const {
        (void)lw; (void)T; (void)top_k_u; (void)shexp_clamp; (void)out;
        return false; // A/B: isolate FP8 KV + device-chained verify->commit->draft vs folded shexp
    }

    void launch_shexp_side_stream(const CudaLayerWeights& lw, uint32_t T, float clamp) {
        cudaEventRecord(ev_shexp_start, stream);
        cudaStreamWaitEvent(shexp_stream, ev_shexp_start, 0);
        cuda_exl3::launch_exl3_dense_gate_up_swiglu(
            b_norm,
            lw.ffn_gate_shexp.ptr, lw.ffn_gate_shexp.exl3_suh, lw.ffn_gate_shexp.exl3_svh, lw.ffn_gate_shexp.exl3_bits,
            lw.ffn_up_shexp.ptr, lw.ffn_up_shexp.exl3_suh, lw.ffn_up_shexp.exl3_svh, lw.ffn_up_shexp.exl3_bits,
            b_shexp_xh, b_shexp_gate, b_shexp_up, b_shexp_act,
            T, lw.ffn_gate_shexp.rows, lw.ffn_gate_shexp.cols, clamp, shexp_stream, lw.ffn_gate_shexp.exl3_n_major);
        cuda_exl3::launch_exl3_gemv(
            b_shexp_act, lw.ffn_down_shexp.ptr, lw.ffn_down_shexp.exl3_suh, lw.ffn_down_shexp.exl3_svh,
            b_shexp_xh, b_sub_out, T, lw.ffn_down_shexp.rows, lw.ffn_down_shexp.cols,
            lw.ffn_down_shexp.exl3_bits, shexp_stream, lw.ffn_down_shexp.exl3_n_major);
        cudaEventRecord(ev_shexp_done, shexp_stream);
    }

    void launch_shexp_side_stream_from_xh_f16(const CudaLayerWeights& lw, uint32_t T, float clamp) {
        uint16_t* xh_g = reinterpret_cast<uint16_t*>(b_shexp_xh);
        uint16_t* xh_u = xh_g + (size_t)T * lw.ffn_gate_shexp.cols;
        cudaEventRecord(ev_shexp_start, stream);
        cudaStreamWaitEvent(shexp_stream, ev_shexp_start, 0);
        bool act_is_xh_f16 = false;
        const uint16_t* d_suh = (T >= 2u && lw.ffn_down_shexp.is_exl3() && lw.ffn_down_shexp.cols == lw.ffn_gate_shexp.rows)
                                    ? lw.ffn_down_shexp.exl3_suh : nullptr;
        cuda_exl3::launch_exl3_dense_gate_up_swiglu_from_xh_f16(
            xh_g, xh_u,
            lw.ffn_gate_shexp.ptr, lw.ffn_gate_shexp.exl3_svh, lw.ffn_gate_shexp.exl3_bits,
            lw.ffn_up_shexp.ptr, lw.ffn_up_shexp.exl3_svh, lw.ffn_up_shexp.exl3_bits,
            b_shexp_gate, b_shexp_up, b_shexp_act,
            T, lw.ffn_gate_shexp.rows, lw.ffn_gate_shexp.cols, clamp, shexp_stream,
            lw.ffn_gate_shexp.exl3_n_major, d_suh, &act_is_xh_f16);
        if (act_is_xh_f16) {
            cuda_exl3::launch_exl3_gemv_from_xh_f16(
                reinterpret_cast<const uint16_t*>(b_shexp_act), lw.ffn_down_shexp.ptr, lw.ffn_down_shexp.exl3_svh,
                b_sub_out, T, lw.ffn_down_shexp.rows, lw.ffn_down_shexp.cols,
                lw.ffn_down_shexp.exl3_bits, shexp_stream, lw.ffn_down_shexp.exl3_n_major);
        } else {
            cuda_exl3::launch_exl3_gemv(
                b_shexp_act, lw.ffn_down_shexp.ptr, lw.ffn_down_shexp.exl3_suh, lw.ffn_down_shexp.exl3_svh,
                b_shexp_xh, b_sub_out, T, lw.ffn_down_shexp.rows, lw.ffn_down_shexp.cols,
                lw.ffn_down_shexp.exl3_bits, shexp_stream, lw.ffn_down_shexp.exl3_n_major);
        }
        cudaEventRecord(ev_shexp_done, shexp_stream);
    }

    bool prefetch_rdma_bubble_start(const CudaWeightBuf& w0, size_t cap0,
                                    const CudaWeightBuf& w1, size_t cap1,
                                    const CudaWeightBuf& w2, size_t cap2) {
        // Opt-in only: on GB10 200GbE RDMA (~20us), prefetching 10-12MB takes ~42us and stalls the main stream on join.
        static const bool enabled = []() {
            const char* e = std::getenv("WARPGRID_L2_PREFETCH");
            return e && e[0] == '1' && e[1] == '\0';
        }();
        if (!enabled || !shexp_stream || comm.tp_size <= 1) return false;
        size_t n0 = std::min(w0.weight_nbytes(), cap0);
        size_t n1 = std::min(w1.weight_nbytes(), cap1);
        size_t n2 = std::min(w2.weight_nbytes(), cap2);
        if (n0 < 128u && n1 < 128u && n2 < 128u) return false;
        cudaEventRecord(ev_shexp_start, stream);
        cudaStreamWaitEvent(shexp_stream, ev_shexp_start, 0);
        cuda_gguf::launch_l2_prefetch_3(w0.ptr, n0, w1.ptr, n1, w2.ptr, n2, shexp_stream);
        cudaEventRecord(ev_shexp_done, shexp_stream);
        return true;
    }

    void prefetch_rdma_bubble_join() {
        cudaStreamWaitEvent(stream, ev_shexp_done, 0);
    }

    void run_grouped_linear(const CudaWeightBuf& w, const float* x, float* y, uint32_t T) {
        if (w.is_exl3()) {
            float* xh = (x == b_attn_out && b_q != nullptr && b_q != b_attn_out && b_q != y) ? b_q : b_exl3_xh;
            cuda_exl3::launch_exl3_grouped_gemv(x, w.ptr, w.exl3_suh, w.exl3_svh, xh, y, T, w.groups, w.rows, w.cols, w.exl3_bits, w.group_stride_bytes, stream);
        } else {
            cuda_gguf::launch_grouped_gemv(w.type, x, w.ptr, y, T, w.groups, w.rows, w.cols, w.group_stride_bytes, stream);
        }
    }

    static constexpr uint32_t kMaxLmBatch = 32u;

    void run_lm_head_argmax_tp(uint32_t B, int32_t* out_argmax, bool symmetric = false) {
        for (uint32_t off = 0; off < B; off += kMaxLmBatch) {
            uint32_t chunk = std::min<uint32_t>(kMaxLmBatch, B - off);
            run_linear(lm_head, b_norm + (size_t)off * lm_head.cols, b_logits_local, chunk);
            cuda_gguf::launch_argmax_batch_val_idx(b_logits_local, b_lm_val_local, b_lm_idx_local,
                                                   chunk, lm_head_local_v, (uint32_t)comm.tp_rank * lm_head_local_v, stream);
            bool used_rdma = false;
#ifdef WARPGRID_USE_IBVERBS
            if (comm.rdma.active() && comm.tp_size == 2 && (size_t)chunk * 4u <= (size_t)comm.rdma.max_elems()) {
                check_rdma_ok();
                if (symmetric) {
                    cuda_gguf::launch_rdma_exchange_2_f32(
                        b_lm_val_local, reinterpret_cast<const float*>(b_lm_idx_local),
                        b_lm_val_ag, reinterpret_cast<float*>(b_lm_idx_ag),
                        chunk, (uint32_t)comm.tp_rank,
                        comm.rdma.send_dev(), comm.rdma.recv_dev(),
                        DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                        comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                        comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                        comm.rdma.ctrl_abort_dev(), stream);
                } else if (comm.tp_rank == 1) {
                    cuda_gguf::launch_rdma_bcast_send_f32(
                        b_lm_val_local, chunk,
                        reinterpret_cast<const float*>(b_lm_idx_local), chunk,
                        nullptr, 0u,
                        comm.rdma.send_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                        comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                        comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                        comm.rdma.ctrl_abort_dev(), stream);
                } else {
                    cudaMemcpyAsync(b_lm_val_ag, b_lm_val_local, (size_t)chunk * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpyAsync(b_lm_idx_ag, b_lm_idx_local, (size_t)chunk * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
                    cuda_gguf::launch_rdma_bcast_recv_f32(
                        b_lm_val_ag + chunk, chunk,
                        reinterpret_cast<float*>(b_lm_idx_ag + chunk), chunk,
                        nullptr, 0u,
                        comm.rdma.recv_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                        comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                        comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                        comm.rdma.ctrl_abort_dev(), stream);
                }
                used_rdma = true;
            }
#endif
            if (!used_rdma) {
                comm.allgather_f32(b_lm_val_local, b_lm_val_ag, (size_t)chunk, stream);
                comm.allgather_u8(b_lm_idx_local, b_lm_idx_ag, (size_t)chunk * sizeof(int32_t), stream);
            }
            if ((symmetric || comm.tp_rank == 0) && out_argmax) {
                cuda_gguf::launch_argmax_reduce_ranks(b_lm_val_ag, b_lm_idx_ag, out_argmax + off, chunk, (uint32_t)comm.tp_size, stream);
            }
        }
    }

    void run_draft_lm_head_local(uint32_t total, uint32_t D) {
        static const bool kUseDraftQ4 = []() {
            const char* e = std::getenv("WARPGRID_DRAFT_Q4");
            return (e && e[0] == '1');
        }();
        if (kUseDraftQ4 && dspark.draft_lm_q4 != nullptr && total > 0 && total <= 8 &&
            lm_head.is_exl3() && lm_head.cols == D && lm_head.rows == lm_head_local_v) {
            cuda_exl3::launch_exl3_hadamard128_pre_i8(
                b_norm, lm_head.exl3_suh,
                dspark.b_draft_xh_i8, dspark.b_draft_xh_sc, dspark.b_draft_xh_sum,
                total, D, stream);
            cuda_exl3::launch_exl3_q4_128_dp4a_gemv(
                dspark.b_draft_xh_i8, dspark.b_draft_xh_sc, dspark.b_draft_xh_sum,
                dspark.draft_lm_q4, dspark.draft_lm_sc, lm_head.exl3_svh,
                b_logits_local, total, lm_head_local_v, D, stream);
        } else {
            run_linear(lm_head, b_norm, b_logits_local, total);
        }
    }

    void run_dspark_markov_tp(int S, int L, uint32_t D, uint32_t full_v, const int32_t* h_init_toks, bool already_synced = false) {
        int total = S * L;
        if (!already_synced) {
            if (comm.tp_rank == 0) {
                DsTpStepCmd cmd{};
                cmd.op = DsTpOp::LmHead;
                cmd.T = total;
                cmd.start_pos = S;
                cmd.slot_id = 3;
                comm.ctrl.broadcast_cmd(cmd, h_init_toks, S);
            } else if (h_init_toks) {
                int n_mt = S * (L + 1);
                if (h_markov_pin && n_mt <= 64) {
                    std::memset(h_markov_pin, 0, (size_t)n_mt * sizeof(int32_t));
                    for (int s = 0; s < S; ++s) h_markov_pin[s * (L + 1)] = h_init_toks[s];
                    cudaMemcpyAsync(dspark.b_markov_toks, h_markov_pin, (size_t)n_mt * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                } else {
                    int32_t mt_init[48] = {};
                    for (int s = 0; s < S; ++s) mt_init[s * (L + 1)] = h_init_toks[s];
                    cudaMemcpyAsync(dspark.b_markov_toks, mt_init, (size_t)n_mt * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                }
            }
        }
        auto emit_markov_body = [&]() {
            if (!already_synced) {
                bcast_f32_fast(b_norm, (size_t)total * D);
            }
            run_draft_lm_head_local((uint32_t)total, D);

            const uint16_t* w1 = reinterpret_cast<const uint16_t*>(dspark.markov_w1.ptr);
            const uint16_t* w2 = reinterpret_cast<const uint16_t*>(dspark.markov_w2.ptr);
            bool can_fuse_argmax = (dspark.markov_rank <= 512 && (dspark.markov_rank & 7) == 0 &&
                                    ((reinterpret_cast<uintptr_t>(w2) & 15u) == 0u));
            uint32_t s_u = (uint32_t)S;
            bool do_sib_tree = (S == 1 && can_fuse_argmax && dspark.markov_w2_i8 != nullptr &&
                                dspark.markov_w2_scale != nullptr &&
                                ((reinterpret_cast<uintptr_t>(dspark.markov_w2_i8) & 7u) == 0u) &&
                                dspark.b_sib_probs != nullptr && L >= 2 && L <= 8);
            for (int i = 0; i < L; ++i) {
                if (do_sib_tree && i == 0) {
                    cuda_gguf::launch_markov_bias_top3_i8(
                        b_logits_local, w1, dspark.markov_w2_i8, dspark.markov_w2_scale, dspark.b_markov_toks,
                        b_lm_val_local, b_lm_idx_local,
                        lm_head_local_v, (uint32_t)dspark.markov_rank,
                        (uint32_t)comm.tp_rank * lm_head_local_v, stream, full_v);
                    bool used_sym_rdma = false;
#ifdef WARPGRID_USE_IBVERBS
                    if (comm.rdma.active() && comm.tp_size == 2 && 16u <= comm.rdma.max_elems()) {
                        check_rdma_ok();
                        cuda_gguf::launch_rdma_exchange_2_f32(
                            b_lm_val_local, reinterpret_cast<const float*>(b_lm_idx_local),
                            b_lm_val_ag, reinterpret_cast<float*>(b_lm_idx_ag),
                            4u, (uint32_t)comm.tp_rank,
                            comm.rdma.send_dev(), comm.rdma.recv_dev(),
                            DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                            comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                            comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                            comm.rdma.ctrl_abort_dev(), stream);
                        used_sym_rdma = true;
                    }
#endif
                    if (!used_sym_rdma) {
                        comm.allgather_f32(b_lm_val_local, b_lm_val_ag, 4u, stream);
                        comm.allgather_u8(b_lm_idx_local, b_lm_idx_ag, 4u * sizeof(int32_t), stream);
                    }
                    if (used_sym_rdma || comm.tp_rank == 0) {
                        cuda_gguf::launch_markov_top3_reduce_ranks(
                            b_lm_val_ag, b_lm_idx_ag, dspark.b_markov_toks, dspark.b_sib_probs,
                            (uint32_t)L, (uint32_t)comm.tp_size, stream);
                    }
                    if (!used_sym_rdma && i + 1 < L) {
                        bcast_f32_fast(reinterpret_cast<float*>(dspark.b_markov_toks), (size_t)(3 * (L + 1)));
                    }
                    continue;
                }
                if (do_sib_tree && i == 1) {
                    cuda_gguf::launch_markov_bias_step1_tree_i8(
                        b_logits_local, w1, dspark.markov_w2_i8, dspark.markov_w2_scale, dspark.b_markov_toks,
                        b_lm_val_local, b_lm_idx_local,
                        (uint32_t)L, lm_head_local_v, (uint32_t)dspark.markov_rank,
                        (uint32_t)comm.tp_rank * lm_head_local_v, stream, full_v);
                    bool used_sym_rdma = false;
#ifdef WARPGRID_USE_IBVERBS
                    if (comm.rdma.active() && comm.tp_size == 2 && 20u <= comm.rdma.max_elems()) {
                        check_rdma_ok();
                        cuda_gguf::launch_rdma_exchange_2_f32(
                            b_lm_val_local, reinterpret_cast<const float*>(b_lm_idx_local),
                            b_lm_val_ag, reinterpret_cast<float*>(b_lm_idx_ag),
                            5u, (uint32_t)comm.tp_rank,
                            comm.rdma.send_dev(), comm.rdma.recv_dev(),
                            DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                            comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                            comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                            comm.rdma.ctrl_abort_dev(), stream);
                        used_sym_rdma = true;
                    }
#endif
                    if (!used_sym_rdma) {
                        comm.allgather_f32(b_lm_val_local, b_lm_val_ag, 5u, stream);
                        comm.allgather_u8(b_lm_idx_local, b_lm_idx_ag, 5u * sizeof(int32_t), stream);
                    }
                    if (used_sym_rdma || comm.tp_rank == 0) {
                        cuda_gguf::launch_markov_step1_tree_reduce_ranks(
                            b_lm_val_ag, b_lm_idx_ag, dspark.b_markov_toks, dspark.b_sib_probs + 3,
                            (uint32_t)L, (uint32_t)comm.tp_size, stream);
                    }
                    if (!used_sym_rdma && i + 1 < L) {
                        bcast_f32_fast(reinterpret_cast<float*>(dspark.b_markov_toks), (size_t)(4 * (L + 1)));
                    }
                    continue;
                }
                if (do_sib_tree && i == 2) {
                    cuda_gguf::launch_markov_bias_argmax_i8_batched(
                        b_logits_local, w1, dspark.markov_w2_i8, dspark.markov_w2_scale, dspark.b_markov_toks,
                        b_lm_val_local, b_lm_idx_local,
                        4u, (uint32_t)L, (uint32_t)i,
                        lm_head_local_v, (uint32_t)dspark.markov_rank,
                        (uint32_t)comm.tp_rank * lm_head_local_v, stream, full_v, true);
                    bool used_sym_rdma = false;
#ifdef WARPGRID_USE_IBVERBS
                    if (comm.rdma.active() && comm.tp_size == 2 && 16u <= comm.rdma.max_elems()) {
                        check_rdma_ok();
                        cuda_gguf::launch_rdma_exchange_2_f32(
                            b_lm_val_local, reinterpret_cast<const float*>(b_lm_idx_local),
                            b_lm_val_ag, reinterpret_cast<float*>(b_lm_idx_ag),
                            4u, (uint32_t)comm.tp_rank,
                            comm.rdma.send_dev(), comm.rdma.recv_dev(),
                            DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                            comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                            comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                            comm.rdma.ctrl_abort_dev(), stream);
                        used_sym_rdma = true;
                    }
#endif
                    if (!used_sym_rdma) {
                        comm.allgather_f32(b_lm_val_local, b_lm_val_ag, 4u, stream);
                        comm.allgather_u8(b_lm_idx_local, b_lm_idx_ag, 4u * sizeof(int32_t), stream);
                    }
                    if (used_sym_rdma || comm.tp_rank == 0) {
                        int32_t* m_dst = dspark.b_markov_argmax ? dspark.b_markov_argmax : b_argmax;
                        cuda_gguf::launch_argmax_reduce_ranks(b_lm_val_ag, b_lm_idx_ag, m_dst, 4u, (uint32_t)comm.tp_size, stream);
                        cuda_gguf::launch_markov_scatter_toks(m_dst, dspark.b_markov_toks, 4u, (uint32_t)L, (uint32_t)i, stream);
                    }
                    if (!used_sym_rdma && i + 1 < L) {
                        int32_t* m_dst = dspark.b_markov_argmax ? dspark.b_markov_argmax : b_argmax;
                        bcast_f32_fast(reinterpret_cast<float*>(m_dst), 4u);
                        if (comm.tp_rank > 0) {
                            cuda_gguf::launch_markov_scatter_toks(m_dst, dspark.b_markov_toks, 4u, (uint32_t)L, (uint32_t)i, stream);
                        }
                    }
                    continue;
                }
                if (can_fuse_argmax && dspark.markov_w2_i8 != nullptr && dspark.markov_w2_scale != nullptr &&
                    ((reinterpret_cast<uintptr_t>(dspark.markov_w2_i8) & 7u) == 0u)) {
                    cuda_gguf::launch_markov_bias_argmax_i8_batched(
                        b_logits_local, w1, dspark.markov_w2_i8, dspark.markov_w2_scale, dspark.b_markov_toks,
                        b_lm_val_local, b_lm_idx_local,
                        s_u, (uint32_t)L, (uint32_t)i,
                        lm_head_local_v, (uint32_t)dspark.markov_rank,
                        (uint32_t)comm.tp_rank * lm_head_local_v, stream, full_v);
                } else if (can_fuse_argmax) {
                    cuda_gguf::launch_markov_bias_argmax_bf16_batched(
                        b_logits_local, w1, w2, dspark.b_markov_toks,
                        b_lm_val_local, b_lm_idx_local,
                        s_u, (uint32_t)L, (uint32_t)i,
                        lm_head_local_v, (uint32_t)dspark.markov_rank,
                        (uint32_t)comm.tp_rank * lm_head_local_v, stream, full_v);
                } else {
                    for (int s = 0; s < S; ++s) {
                        int mt_off = s * (L + 1);
                        cuda_gguf::launch_markov_bias_add_bf16(
                            b_logits_local + (size_t)(s * L + i) * lm_head_local_v, w1, w2,
                            dspark.b_markov_toks + mt_off + i, dspark.b_markov_logits,
                            lm_head_local_v, (uint32_t)dspark.markov_rank, stream, full_v);
                        cuda_gguf::launch_argmax_batch_val_idx(
                            dspark.b_markov_logits, b_lm_val_local + s, b_lm_idx_local + s,
                            1u, lm_head_local_v, (uint32_t)comm.tp_rank * lm_head_local_v, stream);
                    }
                }
                bool used_sym_rdma = false;
#ifdef WARPGRID_USE_IBVERBS
                if (comm.rdma.active() && comm.tp_size == 2 && (size_t)s_u * 4u <= (size_t)comm.rdma.max_elems()) {
                    check_rdma_ok();
                    cuda_gguf::launch_rdma_exchange_2_f32(
                        b_lm_val_local, reinterpret_cast<const float*>(b_lm_idx_local),
                        b_lm_val_ag, reinterpret_cast<float*>(b_lm_idx_ag),
                        s_u, (uint32_t)comm.tp_rank,
                        comm.rdma.send_dev(), comm.rdma.recv_dev(),
                        DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                        comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                        comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                        comm.rdma.ctrl_abort_dev(), stream);
                    used_sym_rdma = true;
                }
#endif
                if (!used_sym_rdma) {
                    comm.allgather_f32(b_lm_val_local, b_lm_val_ag, (size_t)s_u, stream);
                    comm.allgather_u8(b_lm_idx_local, b_lm_idx_ag, (size_t)s_u * sizeof(int32_t), stream);
                }
                if (used_sym_rdma || comm.tp_rank == 0) {
                    int32_t* dst = (S == 1) ? (dspark.b_markov_toks + i + 1) : b_argmax;
                    cuda_gguf::launch_argmax_reduce_ranks(b_lm_val_ag, b_lm_idx_ag, dst, s_u, (uint32_t)comm.tp_size, stream);
                    if (S > 1) {
                        cuda_gguf::launch_markov_scatter_toks(b_argmax, dspark.b_markov_toks, s_u, (uint32_t)L, (uint32_t)i, stream);
                    }
                }
                if (!used_sym_rdma && i + 1 < L) {
                    if (S == 1) {
                        bcast_f32_fast(reinterpret_cast<float*>(dspark.b_markov_toks + i + 1), 1u);
                    } else {
                        bcast_f32_fast(reinterpret_cast<float*>(b_argmax), (size_t)s_u);
                        if (comm.tp_rank > 0) {
                            cuda_gguf::launch_markov_scatter_toks(b_argmax, dspark.b_markov_toks, s_u, (uint32_t)L, (uint32_t)i, stream);
                        }
                    }
                }
            }
        };

        bool rdma_graph_ok = false;
#ifdef WARPGRID_USE_IBVERBS
        rdma_graph_ok = (comm.rdma.active() && comm.tp_size == 2 &&
                         (already_synced ? ((size_t)S * 4u <= (size_t)comm.rdma.max_elems())
                                         : ((size_t)total * D * 2u <= (size_t)comm.rdma.max_elems())));
#endif
        if (!graphs_disabled && rdma_graph_ok && S >= 1 && S <= 8 && L >= 1 && L <= 8) {
            uint32_t mkey = ((uint32_t)S * 16u + (uint32_t)L) * 2u + (already_synced ? 1u : 0u);
            if (!markov_graph_warmed[mkey]) {
                markov_graph_warmed[mkey] = true;
                emit_markov_body();
                return;
            }
            auto git = markov_graphs.find(mkey);
            if (git == markov_graphs.end()) {
                cuda_check(cudaStreamSynchronize(stream), "markov_graph_pre_sync");
                cudaGraph_t graph = nullptr;
                cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
                if (ce == cudaSuccess) {
                    emit_markov_body();
                    ce = cudaStreamEndCapture(stream, &graph);
                }
                if (ce == cudaSuccess && graph) {
                    cudaGraphExec_t exec = nullptr;
                    ce = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                    if (ce == cudaSuccess && exec) {
                        markov_graphs[mkey] = exec;
                        git = markov_graphs.find(mkey);
                    } else {
                        if (exec) cudaGraphExecDestroy(exec);
                    }
                } else if (graph) {
                    cudaGraphDestroy(graph);
                }
            }
            if (git != markov_graphs.end()) {
                check_rdma_ok();
                cuda_check(cudaGraphLaunch(git->second, stream), "markov_graph_launch");
                return;
            }
        }
        emit_markov_body();
    }

    void run_lm_head_full_tp(uint32_t B, uint32_t D, float* out_full_logits) {
        if (comm.tp_rank == 0) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::LmHead;
            cmd.T = (int32_t)B;
            cmd.slot_id = 2;
            comm.ctrl.broadcast_cmd(cmd);
        }
        bool used_rdma = false;
#ifdef WARPGRID_USE_IBVERBS
        if (comm.rdma.active() && (size_t)B * D * 2u <= (size_t)comm.rdma.max_elems()) {
            check_rdma_ok();
            if (comm.tp_rank == 0) {
                cuda_gguf::launch_rdma_bcast_send_f32(
                    b_norm, (uint32_t)((size_t)B * D), nullptr, 0u, nullptr, 0u,
                    comm.rdma.send_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                    comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                    comm.rdma.ctrl_abort_dev(), stream);
            } else {
                cuda_gguf::launch_rdma_bcast_recv_f32(
                    b_norm, (uint32_t)((size_t)B * D), nullptr, 0u, nullptr, 0u,
                    comm.rdma.recv_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    comm.rdma.seq_dev(), comm.rdma.ctrl_elems_dev(),
                    comm.rdma.ctrl_doorbell_dev(), comm.rdma.ctrl_done_dev(),
                    comm.rdma.ctrl_abort_dev(), stream);
            }
            used_rdma = true;
        }
#endif
        if (!used_rdma) {
            comm.broadcast_f32(b_norm, (size_t)B * D, 0, stream);
        }
        uint32_t full_v = lm_head_local_v * (uint32_t)comm.tp_size;
        for (uint32_t off = 0; off < B; off += kMaxLmBatch) {
            uint32_t chunk = std::min<uint32_t>(kMaxLmBatch, B - off);
            run_linear(lm_head, b_norm + (size_t)off * D, b_logits_local, chunk);
            comm.allgather_f32(b_logits_local, b_logits_ag, (size_t)chunk * lm_head_local_v, stream);
        if (comm.tp_rank == 0 && out_full_logits) {
            cuda_gguf::launch_deinterleave_tp_logits(b_logits_ag, out_full_logits + (size_t)off * full_v,
                                                     chunk, (uint32_t)comm.tp_size, lm_head_local_v, stream);
        }
        }
    }

    int extract_sampled_shards(const float* logits_tp1, int M, int vocab_size, const SampledVerifyExtractArgs& args) {
        if (!lm_head_tp) {
            launch_sampled_verify_extract(
                logits_tp1, d_sampled_sums, d_sampled_cands,
                M, 0, vocab_size, 0, vocab_size, 0.0f, args, stream);
            cuda_check(cudaMemcpyAsync(h_sampled_sums_pin, d_sampled_sums,
                                       (size_t)M * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, stream),
                       "copy_sampled_sums");
            cuda_check(cudaMemcpyAsync(h_sampled_cands_pin, d_sampled_cands,
                                       (size_t)M * kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, stream),
                       "copy_sampled_cands");
            cuda_check(cudaStreamSynchronize(stream), "sampled_extract_sync");
            return 1;
        }
        if (comm.tp_rank == 0) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::SampledExtract;
            cmd.T = M;
            comm.ctrl.broadcast_cmd(cmd);
            comm.ctrl.broadcast_bytes(&args, sizeof(args));
        }
        launch_sampled_verify_extract(
            b_logits_local, d_sampled_sums, d_sampled_cands,
            M, 0, (int)lm_head_local_v, comm.tp_rank * (int)lm_head_local_v, vocab_size,
            0.0f, args, stream);
        comm.allgather_u8(d_sampled_sums, d_sampled_sums_ag, (size_t)M * sizeof(SampledRowSummary), stream);
        comm.allgather_u8(d_sampled_cands, d_sampled_cands_ag, (size_t)M * kSampledVerifyMaxCand * sizeof(SampledCand), stream);
        if (comm.tp_rank == 0) {
            size_t total_rows = (size_t)comm.tp_size * (size_t)M;
            cuda_check(cudaMemcpyAsync(h_sampled_sums_pin, d_sampled_sums_ag,
                                       total_rows * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, stream),
                       "copy_sampled_sums_tp");
            cuda_check(cudaMemcpyAsync(h_sampled_cands_pin, d_sampled_cands_ag,
                                       total_rows * kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, stream),
                       "copy_sampled_cands_tp");
        }
        cuda_check(cudaStreamSynchronize(stream), "sampled_extract_tp_sync");
        return comm.tp_size;
    }

    int extract_markov_sampled_shards_tp(
        int S, int L, int step_i, const int32_t* h_prev_toks,
        int vocab_size, const SampledVerifyExtractArgs& args) {
        if (comm.tp_rank == 0) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::SampledExtract;
            cmd.T = S;
            cmd.start_pos = step_i * 64 + L;
            cmd.slot_id = 1;
            comm.ctrl.broadcast_cmd(cmd, h_prev_toks, S);
            comm.ctrl.broadcast_bytes(&args, sizeof(args));
        }
        if (h_markov_pin && S <= 64) {
            std::memcpy(h_markov_pin, h_prev_toks, (size_t)S * sizeof(int32_t));
            cudaMemcpyAsync(dspark.b_markov_toks, h_markov_pin, (size_t)S * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream);
        } else {
            cudaMemcpyAsync(dspark.b_markov_toks, h_prev_toks, (size_t)S * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream);
        }
        const uint16_t* w1 = reinterpret_cast<const uint16_t*>(dspark.markov_w1.ptr);
        const uint16_t* w2 = reinterpret_cast<const uint16_t*>(dspark.markov_w2.ptr);
        for (int s = 0; s < S; ++s) {
            cuda_gguf::launch_markov_bias_add_bf16(
                b_logits_local + (size_t)(s * L + step_i) * lm_head_local_v,
                w1, w2, dspark.b_markov_toks + s,
                b_logits_ag + (size_t)s * lm_head_local_v,
                lm_head_local_v, (uint32_t)dspark.markov_rank, stream, (uint32_t)vocab_size);
        }
        launch_sampled_verify_extract(
            b_logits_ag, d_sampled_sums, d_sampled_cands,
            S, 0, (int)lm_head_local_v, comm.tp_rank * (int)lm_head_local_v, vocab_size,
            0.0f, args, stream);
        comm.allgather_u8(d_sampled_sums, d_sampled_sums_ag, (size_t)S * sizeof(SampledRowSummary), stream);
        comm.allgather_u8(d_sampled_cands, d_sampled_cands_ag, (size_t)S * kSampledVerifyMaxCand * sizeof(SampledCand), stream);
        if (comm.tp_rank == 0) {
            size_t total_rows = (size_t)comm.tp_size * (size_t)S;
            cuda_check(cudaMemcpyAsync(h_sampled_sums_pin, d_sampled_sums_ag,
                                       total_rows * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, stream),
                       "copy_markov_sampled_sums_tp");
            cuda_check(cudaMemcpyAsync(h_sampled_cands_pin, d_sampled_cands_ag,
                                       total_rows * kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, stream),
                       "copy_markov_sampled_cands_tp");
        }
        cuda_check(cudaStreamSynchronize(stream), "markov_sampled_extract_tp_sync");
        return comm.tp_size;
    }

    void gather_markov_biased_logits_tp(int S, float* out_full_logits) {
        if (comm.tp_rank == 0) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::SampledExtract;
            cmd.T = S;
            cmd.slot_id = 2;
            comm.ctrl.broadcast_cmd(cmd);
        }
        float* ag_dst = b_logits_ag + 8u * (size_t)lm_head_local_v;
        comm.allgather_f32(b_logits_ag, ag_dst, (size_t)S * lm_head_local_v, stream);
        if (comm.tp_rank == 0 && out_full_logits) {
            cuda_gguf::launch_deinterleave_tp_logits(
                ag_dst, out_full_logits, (uint32_t)S, (uint32_t)comm.tp_size, lm_head_local_v, stream);
        }
        cuda_check(cudaStreamSynchronize(stream), "gather_markov_biased_tp_sync");
    }

    void encode_hc_mixes(const uint16_t* streams, const CudaWeightBuf& fn, const float* scale, const float* base,
                         float* out_pre, float* out_post, float* out_comb,
                         uint32_t T, uint32_t D, uint32_t hc, uint32_t iters, float rms_eps, float hc_eps,
                         bool skip_rmsnorm_inv = false, bool skip_hc_fn = false) {
        if (!skip_rmsnorm_inv) {
            cuda_gguf::launch_rmsnorm_inv(streams, b_flat_norm, T, hc * D, rms_eps, stream);
        }
        if (!skip_hc_fn && !fn.is_exl3() && fn.type == GgmlType::BF16 &&
            T >= 1u && T <= 8u && hc == 4u && fn.rows == 24u &&
            fn.cols >= 1024u && (fn.cols & 7u) == 0u &&
            ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(fn.ptr) & 15u) == 0u)) {
            cuda_gguf::launch_gemv_xbf16_hc_mixes(
                streams, fn.ptr, scale, base, b_flat_norm, out_pre, out_post, out_comb,
                T, fn.cols, iters, hc_eps, stream);
            return;
        }
        if (!skip_hc_fn) {
            if (!fn.is_exl3()) {
                cuda_gguf::launch_gemv_xbf16(fn.type, streams, fn.ptr, b_hc_raw, T, fn.rows, fn.cols, stream);
            } else if (T >= 32u && fn.cols == hc * D && (fn.cols & 127u) == 0u && (fn.rows & 127u) == 0u) {
                uint16_t* xh_f16 = reinterpret_cast<uint16_t*>(b_exl3_xh);
                cuda_exl3::launch_hadamard128_pre_bf16_to_f16(streams, fn.exl3_suh, xh_f16, T, fn.cols, stream);
                cuda_exl3::launch_exl3_gemv_from_xh_f16(
                    xh_f16, fn.ptr, fn.exl3_svh, b_hc_raw, T, fn.rows, fn.cols, fn.exl3_bits, stream, fn.exl3_n_major);
            } else {
                cuda_gguf::launch_bf16_to_f32(streams, b_exl3_xh, (size_t)T * hc * D, stream);
                run_linear(fn, b_exl3_xh, b_hc_raw, T);
            }
        }
        cuda_gguf::launch_hc_mixes(b_hc_raw, scale, base, out_pre, out_post, out_comb, T, hc, iters, hc_eps, stream, b_flat_norm);
    }

    void copy_to_comp_raw_ring(float* dst_slot_base, const float* src, int start_pos, int count, size_t head_dim_v) {
        if (!dst_slot_base || count <= 0 || comp_raw_cap == 0) return;
        size_t cap = comp_raw_cap;
        size_t start = (size_t)start_pos % cap;
        size_t first = std::min((size_t)count, cap - start);
        cudaMemcpyAsync(dst_slot_base + start * head_dim_v, src, first * head_dim_v * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (first < (size_t)count) {
            size_t rem = (size_t)count - first;
            cudaMemcpyAsync(dst_slot_base, src + first * head_dim_v, rem * head_dim_v * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
    }

    void reset_cache_local(int slot_id, int max_slots_v, int max_seq_len_v, int head_dim_v) {
        (void)max_seq_len_v;
        if (slot_id < 0 || slot_id >= max_slots_v) return;
        if ((size_t)slot_id < slot_tok_history.size()) slot_tok_history[(size_t)slot_id].clear();
        size_t kv_slot_elems = kv_ring_cap * (size_t)head_dim_v;
        size_t kv_slot_scale_elems = kv_ring_cap * 8u;
        size_t cr_slot_elems = comp_raw_cap * (size_t)head_dim_v;
        for (auto& kv : kv_caches) {
            if (kv.kv_cache) {
                cudaMemsetAsync(kv.kv_cache + (size_t)slot_id * kv_slot_elems, 0, kv_slot_elems * sizeof(uint8_t), stream);
            }
            if (kv.kv_cache_f16) {
                cudaMemsetAsync(kv.kv_cache_f16 + (size_t)slot_id * kv_slot_elems, 0, kv_slot_elems * sizeof(uint16_t), stream);
            }
            if (kv.kv_scales) {
                cudaMemsetAsync(kv.kv_scales + (size_t)slot_id * kv_slot_scale_elems, 0, kv_slot_scale_elems * sizeof(float), stream);
            }
            if (kv.comp_raw_kv) {
                cudaMemsetAsync(kv.comp_raw_kv + (size_t)slot_id * cr_slot_elems, 0, cr_slot_elems * sizeof(float), stream);
            }
            if (kv.comp_raw_score) {
                cudaMemsetAsync(kv.comp_raw_score + (size_t)slot_id * cr_slot_elems, 0, cr_slot_elems * sizeof(float), stream);
            }
        }
        if (dspark.loaded) {
            size_t ds_slot_elems = (size_t)dspark.n_swa * (size_t)dspark.head_dim;
            for (float* r : dspark.kv_rings) {
                cudaMemsetAsync(r + (size_t)slot_id * ds_slot_elems, 0, ds_slot_elems * sizeof(float), stream);
            }
        }
        cudaStreamSynchronize(stream);
    }

    void reset_dspark_cache_local(int slot_id, int max_slots_v) {
        if (slot_id < 0 || slot_id >= max_slots_v) return;
        if (dspark_precommitted_slot == slot_id) {
            dspark_precommitted_T = 0;
            dspark_precommitted_pos = -1;
            dspark_precommitted_slot = -1;
        }
        if (d_draft_q_slot == slot_id) {
            d_draft_q_valid = false;
            d_draft_q_slot = -1;
            d_draft_q_count = 0;
        }
        dspark_batch_precommitted_B = 0;
        if (dspark.loaded && dspark.n_swa > 0) {
            size_t ds_slot_elems = (size_t)dspark.n_swa * (size_t)dspark.head_dim;
            for (float* r : dspark.kv_rings) {
                cudaMemsetAsync(r + (size_t)slot_id * ds_slot_elems, 0, ds_slot_elems * sizeof(float), stream);
            }
            cudaStreamSynchronize(stream);
        }
    }

    DsSlotStateLayout build_slot_state_layout(int max_slots_v, int max_seq_len_v, const DeepSeekConfig& cfg_v,
                                              int slot_id = -1) const {
        DsSlotStateLayout layout{};
        layout.max_slots = max_slots_v;
        layout.max_seq_len = max_seq_len_v;
        layout.num_layers = cfg_v.num_hidden_layers;
        layout.head_dim = cfg_v.head_dim;
        layout.index_head_dim = cfg_v.index_head_dim;
        layout.sliding_window = cfg_v.sliding_window;
        layout.kv_ring_cap = kv_ring_cap;
        layout.comp_raw_cap = comp_raw_cap;
        if (csa2_paged && slot_id >= 0 && slot_id < (int)h_comp_block_tables.size()) {
            layout.comp_block_table = h_comp_block_tables[(size_t)slot_id].data();
            layout.comp_block_table_len = (int)h_comp_block_tables[(size_t)slot_id].size();
            layout.comp_block_tokens = static_cast<uint32_t>(kCsa2BlockTokens);
        }
        return layout;
    }

    void set_slot_block_table_local(int slot_id, const int32_t* blocks, int num_blocks) {
        if (!csa2_paged || !d_comp_block_table || slot_id < 0 ||
            slot_id >= (int)h_comp_block_tables.size() || num_blocks <= 0) {
            return;
        }
        int n = std::min(num_blocks, csa2_max_blocks_per_slot);
        auto& htbl = h_comp_block_tables[(size_t)slot_id];
        htbl.assign(blocks, blocks + n);
        int32_t* d_dst = d_comp_block_table + (size_t)slot_id * (size_t)csa2_max_blocks_per_slot;
        cuda_check(cudaMemcpyAsync(d_dst, htbl.data(), (size_t)n * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "set_slot_block_table");
    }

    void save_boundary_snapshot_local(int slot_id, int snap_id, int pos, const DeepSeekConfig& cfg_v) {
        if (num_swa_snaps <= 0 || snap_id < 0 || snap_id >= num_swa_snaps ||
            slot_id < 0 || slot_id >= (int)h_slot_last_pos.size() || kv_ring_cap == 0) {
            return;
        }
        if (pos <= 0) pos = h_slot_last_pos[(size_t)slot_id];
        h_snap_pos[(size_t)snap_id] = pos;
        if ((size_t)slot_id < slot_tok_history.size() && (size_t)snap_id < h_snap_tok_history.size()) {
            const auto& src_hist = slot_tok_history[(size_t)slot_id];
            size_t keep = std::min(src_hist.size(), (size_t)std::max(0, pos));
            h_snap_tok_history[(size_t)snap_id].assign(src_hist.begin(), src_hist.begin() + (ptrdiff_t)keep);
        }
        int rows = std::min(pos, swa_snap_rows);
        if (rows <= 0) return;
        size_t start_pos = (size_t)(pos - rows);
        size_t ring_start = start_pos % kv_ring_cap;
        size_t first = std::min((size_t)rows, kv_ring_cap - ring_start);
        size_t rem = (size_t)rows - first;
        size_t kv_slot_elems = kv_ring_cap * (size_t)cfg_v.head_dim;
        size_t sc_slot_elems = kv_ring_cap * 8u;
        size_t snap_layer_kv = (size_t)swa_snap_rows * (size_t)cfg_v.head_dim;
        size_t snap_layer_sc = (size_t)swa_snap_rows * 8u;
        for (int l = 0; l < cfg_v.num_hidden_layers; ++l) {
            const auto& kv = kv_caches[(size_t)l];
            size_t snap_off = ((size_t)snap_id * (size_t)cfg_v.num_hidden_layers + (size_t)l);
            if (d_swa_snap_kv && kv.kv_cache && d_swa_snap_scales && kv.kv_scales) {
                const uint8_t* src = kv.kv_cache + (size_t)slot_id * kv_slot_elems;
                uint8_t* dst = d_swa_snap_kv + snap_off * snap_layer_kv;
                size_t row_b = (size_t)cfg_v.head_dim * sizeof(uint8_t);
                cudaMemcpyAsync(dst, src + ring_start * row_b, first * row_b, cudaMemcpyDeviceToDevice, stream);
                if (rem > 0) cudaMemcpyAsync(dst + first * row_b, src, rem * row_b, cudaMemcpyDeviceToDevice, stream);
                const float* ssrc = kv.kv_scales + (size_t)slot_id * sc_slot_elems;
                float* sdst = d_swa_snap_scales + snap_off * snap_layer_sc;
                size_t sc_b = 8u * sizeof(float);
                cudaMemcpyAsync(sdst, ssrc + ring_start * 8u, first * sc_b, cudaMemcpyDeviceToDevice, stream);
                if (rem > 0) cudaMemcpyAsync(sdst + first * 8u, ssrc, rem * sc_b, cudaMemcpyDeviceToDevice, stream);
            } else if (d_swa_snap_kv_f16 && kv.kv_cache_f16) {
                const uint16_t* src = kv.kv_cache_f16 + (size_t)slot_id * kv_slot_elems;
                uint16_t* dst = d_swa_snap_kv_f16 + snap_off * snap_layer_kv;
                size_t row_b = (size_t)cfg_v.head_dim * sizeof(uint16_t);
                cudaMemcpyAsync(dst, src + ring_start * (size_t)cfg_v.head_dim, first * row_b, cudaMemcpyDeviceToDevice, stream);
                if (rem > 0) cudaMemcpyAsync(dst + first * (size_t)cfg_v.head_dim, src, rem * row_b, cudaMemcpyDeviceToDevice, stream);
            }
        }
    }

    void restore_boundary_snapshot_local(int slot_id, int snap_id, const DeepSeekConfig& cfg_v) {
        if (num_swa_snaps <= 0 || snap_id < 0 || snap_id >= num_swa_snaps ||
            slot_id < 0 || slot_id >= (int)h_slot_last_pos.size() || kv_ring_cap == 0) {
            return;
        }
        int pos = h_snap_pos[(size_t)snap_id];
        h_slot_last_pos[(size_t)slot_id] = pos;
        if ((size_t)slot_id < slot_tok_history.size() && (size_t)snap_id < h_snap_tok_history.size()) {
            slot_tok_history[(size_t)slot_id] = h_snap_tok_history[(size_t)snap_id];
        }
        int rows = std::min(pos, swa_snap_rows);
        if (rows <= 0) return;
        size_t start_pos = (size_t)(pos - rows);
        size_t ring_start = start_pos % kv_ring_cap;
        size_t first = std::min((size_t)rows, kv_ring_cap - ring_start);
        size_t rem = (size_t)rows - first;
        size_t kv_slot_elems = kv_ring_cap * (size_t)cfg_v.head_dim;
        size_t sc_slot_elems = kv_ring_cap * 8u;
        size_t snap_layer_kv = (size_t)swa_snap_rows * (size_t)cfg_v.head_dim;
        size_t snap_layer_sc = (size_t)swa_snap_rows * 8u;
        for (int l = 0; l < cfg_v.num_hidden_layers; ++l) {
            const auto& kv = kv_caches[(size_t)l];
            size_t snap_off = ((size_t)snap_id * (size_t)cfg_v.num_hidden_layers + (size_t)l);
            if (d_swa_snap_kv && kv.kv_cache && d_swa_snap_scales && kv.kv_scales) {
                const uint8_t* src = d_swa_snap_kv + snap_off * snap_layer_kv;
                uint8_t* dst = kv.kv_cache + (size_t)slot_id * kv_slot_elems;
                size_t row_b = (size_t)cfg_v.head_dim * sizeof(uint8_t);
                cudaMemcpyAsync(dst + ring_start * row_b, src, first * row_b, cudaMemcpyDeviceToDevice, stream);
                if (rem > 0) cudaMemcpyAsync(dst, src + first * row_b, rem * row_b, cudaMemcpyDeviceToDevice, stream);
                const float* ssrc = d_swa_snap_scales + snap_off * snap_layer_sc;
                float* sdst = kv.kv_scales + (size_t)slot_id * sc_slot_elems;
                size_t sc_b = 8u * sizeof(float);
                cudaMemcpyAsync(sdst + ring_start * 8u, ssrc, first * sc_b, cudaMemcpyDeviceToDevice, stream);
                if (rem > 0) cudaMemcpyAsync(sdst, ssrc + first * 8u, rem * sc_b, cudaMemcpyDeviceToDevice, stream);
            } else if (d_swa_snap_kv_f16 && kv.kv_cache_f16) {
                const uint16_t* src = d_swa_snap_kv_f16 + snap_off * snap_layer_kv;
                uint16_t* dst = kv.kv_cache_f16 + (size_t)slot_id * kv_slot_elems;
                size_t row_b = (size_t)cfg_v.head_dim * sizeof(uint16_t);
                cudaMemcpyAsync(dst + ring_start * (size_t)cfg_v.head_dim, src, first * row_b, cudaMemcpyDeviceToDevice, stream);
                if (rem > 0) cudaMemcpyAsync(dst, src + first * (size_t)cfg_v.head_dim, rem * row_b, cudaMemcpyDeviceToDevice, stream);
            }
        }
    }

    std::vector<DsSlotLayerView> build_slot_layer_views(const DeepSeekConfig& cfg_v) const {
        std::vector<DsSlotLayerView> views(kv_caches.size());
        for (size_t l = 0; l < kv_caches.size(); ++l) {
            const auto& kv = kv_caches[l];
            auto& v = views[l];
            v.kv_cache = kv.kv_cache;
            v.kv_cache_f16 = kv.kv_cache_f16;
            v.kv_scales = kv.kv_scales;
            v.comp_raw_kv = kv.comp_raw_kv;
            v.comp_raw_score = kv.comp_raw_score;
            v.comp_kv = kv.comp_kv;
            v.comp_kv_f16 = kv.comp_kv_f16;
            v.comp_kv_scales = kv.comp_kv_scales;
            v.comp_ik = kv.comp_ik;
            int ratio = cfg_v.compress_ratio_for((int)l);
            v.compress_ratio = (ratio > 0 && l < cfg_v.kv_src.size() && cfg_v.kv_src[l] == (int)l) ? ratio : 0;
        }
        return views;
    }

    bool import_slot_state_local(int slot_id, int valid_len, const std::vector<uint8_t>& in,
                                 int max_slots_v, int max_seq_len_v, const DeepSeekConfig& cfg_v) {
        if (slot_id < 0 || slot_id >= max_slots_v) return false;
        dspark_cal.reset_slot(slot_id);
        reset_dspark_cache_local(slot_id, max_slots_v);
        auto layout = build_slot_state_layout(max_slots_v, max_seq_len_v, cfg_v, slot_id);
        auto views = build_slot_layer_views(cfg_v);
        if ((size_t)slot_id >= slot_tok_history.size()) {
            slot_tok_history.resize((size_t)max_slots_v);
        }
        bool ok = ds_import_slot_state_cuda(layout, views, slot_tok_history[(size_t)slot_id],
                                            slot_id, valid_len, in, stream);
        if (ok && slot_id >= 0 && slot_id < (int)h_slot_last_pos.size()) {
            h_slot_last_pos[(size_t)slot_id] = valid_len;
        }
        return ok;
    }

    void embed_tokens_to_gpu(const GgufFile& gf, int vocab_size, size_t D, const int32_t* h_tokens, int T) {
        if (is_exl3 && d_embed_bf16 != nullptr && d_embed_toks != nullptr) {
            if (T <= 32 && h_embed_toks_pin != nullptr) {
                std::memcpy(h_embed_toks_pin, h_tokens, (size_t)T * sizeof(int32_t));
                cudaMemcpyAsync(d_embed_toks, h_embed_toks_pin, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            } else {
                cudaMemcpyAsync(d_embed_toks, h_tokens, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            }
            cuda_gguf::launch_embed_bf16_to_f32(d_embed_bf16, d_embed_toks, b_hidden, (uint32_t)T, (uint32_t)D, (uint32_t)vocab_size, stream);
            return;
        }
        float* h_dst = (T <= 32 && h_hidden_pin != nullptr) ? h_hidden_pin : h_hidden.data();
        if (is_exl3) {
            uint64_t nrows = (uint64_t)vocab_size;
            for (int t = 0; t < T; ++t) {
                uint64_t tid = (uint64_t)std::clamp(h_tokens[t], 0, (int32_t)(nrows > 0 ? nrows - 1 : 0));
                const uint16_t* src = h_embed_bf16.data() + tid * D;
                float* dst = h_dst + (size_t)t * D;
                for (size_t d = 0; d < D; ++d) {
                    uint32_t bits = (uint32_t)src[d] << 16;
                    std::memcpy(&dst[d], &bits, sizeof(float));
                }
            }
        } else {
            const auto& emb_ti = gf.tensor("token_embd.weight");
            size_t row_stride = ggml_row_nbytes(emb_ti.type, emb_ti.dims[0]);
            const uint8_t* base = gf.tensor_data("token_embd.weight");
            uint64_t nrows = emb_ti.num_rows();
            for (int t = 0; t < T; ++t) {
                uint64_t tid = (uint64_t)std::clamp(h_tokens[t], 0, (int32_t)(nrows > 0 ? nrows - 1 : 0));
                dequant_row_fp32(emb_ti.type, base + tid * row_stride, h_dst + (size_t)t * D, D);
            }
        }
        cudaMemcpyAsync(b_hidden, h_dst, (size_t)T * D * sizeof(float), cudaMemcpyHostToDevice, stream);
    }
};

DeepSeekV41Model::DeepSeekV41Model() : impl_(std::make_unique<Impl>()) {}
DeepSeekV41Model::~DeepSeekV41Model() = default;

void DeepSeekV41Model::load_tokenizer(Tokenizer& tok) const {
    gguf.load_tokenizer(tok);
}

void DeepSeekV41Model::load(const std::string& model_path, int max_seq, int max_chunk, int n_slots) {
    const auto t_load0 = std::chrono::steady_clock::now();
    if (tp_size > 1) {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 1) {
            cuda_check(cudaSetDevice(tp_rank % ndev), "cudaSetDevice");
        }
    }
    cuda_check(cudaStreamCreate(&impl_->stream), "cudaStreamCreate");
    cuda_check(cudaStreamCreateWithFlags(&impl_->shexp_stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(shexp)");
    cuda_check(cudaEventCreateWithFlags(&impl_->ev_shexp_start, cudaEventDisableTiming), "cudaEventCreate(shexp_start)");
    cuda_check(cudaEventCreateWithFlags(&impl_->ev_shexp_done, cudaEventDisableTiming), "cudaEventCreate(shexp_done)");
    cuda_check(cudaEventCreateWithFlags(&impl_->ev_worker_h2d_done, cudaEventDisableTiming), "cudaEventCreate(worker_h2d_done)");
    if (tp_size > 1) {
        impl_->comm.init(tp_size, tp_rank, tp_master);
        uint32_t mask_len = (tp_rank == 0) ? static_cast<uint32_t>(peer_owned_layers.size()) : 0u;
        if (tp_rank == 0) {
            impl_->comm.ctrl.broadcast_bytes(&mask_len, sizeof(mask_len));
            if (mask_len > 0u) {
                std::vector<uint8_t> mb(mask_len, 0u);
                for (uint32_t i = 0; i < mask_len; ++i) mb[i] = peer_owned_layers[i] ? 1u : 0u;
                impl_->comm.ctrl.broadcast_bytes(mb.data(), mb.size());
            }
        } else {
            impl_->comm.ctrl.recv_bytes(&mask_len, sizeof(mask_len));
            peer_owned_layers.assign(mask_len, false);
            if (mask_len > 0u) {
                std::vector<uint8_t> mb(mask_len, 0u);
                impl_->comm.ctrl.recv_bytes(mb.data(), mb.size());
                for (uint32_t i = 0; i < mask_len; ++i) peer_owned_layers[i] = (mb[i] != 0u);
            }
        }
        for (bool v : peer_owned_layers) {
            if (v) {
                impl_->graphs_disabled = true;
                break;
            }
        }
    }

    ShardedSafetensors st_exl3;
    std::string exl3_config_json_text;
    if (tp_size <= 1 || tp_rank == 0) {
        namespace fs = std::filesystem;
        std::error_code ec;
        bool dir_exl3 = fs::is_directory(model_path, ec) && fs::exists(fs::path(model_path) / "config.json", ec);
        impl_->is_exl3 = dir_exl3;
        if (dir_exl3) {
            std::ifstream cf(fs::path(model_path) / "config.json");
            if (!cf) throw std::runtime_error("Cannot open EXL3 config.json in " + model_path);
            exl3_config_json_text.assign((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            cfg = DeepSeekConfig::from_hf_json(json::parse(exl3_config_json_text));
            impl_->has_engram = false;
            if (!engram_path.empty()) {
                engram.open(engram_path, 131072);
                if (engram.is_safetensors()) {
                    if (!cfg.load_engram_meta_from_dir(engram_path, model_path)) {
                        throw std::runtime_error("Engram safetensors dir (and model dir fallback) is missing engram.json or dsv41_token_map.json: " + engram_path);
                    }
                    for (int lid : cfg.ple_layers) {
                        if (!engram.has_layer_table(lid)) {
                            throw std::runtime_error("Engram safetensors dir is missing layer " + std::to_string(lid) + " table: " + engram_path);
                        }
                    }
                } else {
                    if (!engram.has_tensor("per_layer_token_embd.weight")) {
                        throw std::runtime_error("Engram GGUF is missing per_layer_token_embd.weight: " + engram_path);
                    }
                    if (!cfg.load_engram_meta_from_gguf(engram.gguf())) {
                        throw std::runtime_error("Engram GGUF is missing required hashing metadata (ple.layer_multipliers/head_offsets/head_vocab_sizes/engram.token_map): " + engram_path);
                    }
                }
                impl_->has_engram = true;
            } else if (!cfg.ple_layers.empty()) {
                fprintf(stderr, "[warpgrid-ds-exl3] External Engram tables not provided; running with Engram disabled\n");
            }
        } else {
            gguf.open(model_path, false);
            cfg = DeepSeekConfig::from_gguf(gguf);

            if (!engram_path.empty()) {
                engram.open(engram_path, 4096);
                if (!engram.has_tensor("per_layer_token_embd.weight")) {
                    throw std::runtime_error("Engram GGUF is missing per_layer_token_embd.weight: " + engram_path);
                }
            }
            impl_->engram_in_main_gguf = gguf.has_tensor("per_layer_token_embd.weight");
            size_t engram_shard = SIZE_MAX;
            if (impl_->engram_in_main_gguf) {
                const auto& eti = gguf.tensor("per_layer_token_embd.weight");
                size_t es = eti.shard_index;
                const void* ep = gguf.shard_mapped(es);
                size_t esz = gguf.shard_size(es);
                if (ep && esz > 0) ::madvise(const_cast<void*>(ep), esz, MADV_RANDOM);
                if (gguf.num_shards() > 1 && esz > 0 && (uint64_t)eti.nbytes * 2ull >= (uint64_t)esz) {
                    engram_shard = es;
                }
            }
            impl_->has_engram = engram.is_open() || impl_->engram_in_main_gguf;
            if (!cfg.ple_layers.empty() && !impl_->has_engram) {
                throw std::runtime_error("Model declares Engram layers (ple.layers) but per_layer_token_embd.weight is missing; pass --engram <path>");
            }
            if (tp_size <= 1) {
                impl_->init_shard_mappings(gguf, engram_shard);
            }
            if (!gguf.has_tensor("token_embd.weight")) {
                throw std::runtime_error("Missing required DeepSeek-V4.1 tensor: token_embd.weight");
            }
        }

        size_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(&free_mem, &total_mem);
        auto next_pow2_est = [](size_t x) -> size_t {
            size_t p = 1;
            while (p < x) p <<= 1;
            return p;
        };
        int max_batch_est = std::max(1, max_chunk);
        int max_ratio_est = 1;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            max_ratio_est = std::max(max_ratio_est, cfg.compress_ratio_for(l));
        }
        size_t kv_ring_est = (cfg.sliding_window > 0)
            ? std::min((size_t)max_seq, next_pow2_est((size_t)max_batch_est + (size_t)cfg.sliding_window + 64u))
            : (size_t)max_seq;
        size_t comp_raw_est = std::min(
            (size_t)max_seq,
            next_pow2_est((size_t)max_batch_est + (size_t)std::max(64, std::max(cfg.sliding_window, max_ratio_est))));
        size_t kv_row_bytes = (cfg.head_dim == 512)
            ? ((size_t)cfg.head_dim * sizeof(uint8_t) + 8u * sizeof(float))
            : ((size_t)cfg.head_dim * sizeof(uint16_t));
        size_t kv_per_slot = (size_t)cfg.num_hidden_layers * kv_ring_est * kv_row_bytes;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            int ratio = cfg.compress_ratio_for(l);
            if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                kv_per_slot += comp_raw_est * (size_t)cfg.head_dim * sizeof(float) * (ratio > 1 ? 2u : 1u);
            }
        }
        int eff_slots = std::max(1, n_slots);
        if (total_mem > 0 && kv_per_slot > 0) {
            size_t kv_budget = total_mem / 4;
            while (eff_slots > 1 && (size_t)eff_slots * kv_per_slot > kv_budget) --eff_slots;
        }
        max_slots = eff_slots;
        max_seq_len = max_seq;
        max_batch_tokens = max_batch_est;
    }

    if (tp_size > 1) {
        if (tp_rank == 0) {
            WireConfigHeader h{};
            h.vocab_size = cfg.vocab_size;
            h.hidden_size = cfg.hidden_size;
            h.num_hidden_layers = cfg.num_hidden_layers;
            h.encoder_layers = cfg.encoder_layers;
            h.num_attention_heads = cfg.num_attention_heads;
            h.num_key_value_heads = cfg.num_key_value_heads;
            h.head_dim = cfg.head_dim;
            h.n_rot = cfg.n_rot;
            h.q_lora_rank = cfg.q_lora_rank;
            h.o_group_count = cfg.o_group_count;
            h.o_lora_rank = cfg.o_lora_rank;
            h.sliding_window = cfg.sliding_window;
            h.ffn_intermediate_size = cfg.ffn_intermediate_size;
            h.expert_intermediate_size = cfg.expert_intermediate_size;
            h.n_routed_experts = cfg.n_routed_experts;
            h.num_experts_per_tok = cfg.num_experts_per_tok;
            h.n_shared_experts = cfg.n_shared_experts;
            h.hc_mult = cfg.hc_mult;
            h.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters;
            h.hc_eps = cfg.hc_eps;
            h.rms_norm_eps = cfg.rms_norm_eps;
            h.rope_freq_base = cfg.rope_freq_base;
            h.compress_rope_freq_base = cfg.compress_rope_freq_base;
            h.route_scale = cfg.route_scale;
            h.expert_weights_norm = cfg.expert_weights_norm ? 1 : 0;
            h.swiglu_clamp_exp = cfg.swiglu_clamp_exp;
            h.swiglu_clamp_shexp = cfg.swiglu_clamp_shexp;
            h.context_length = cfg.context_length;
            h.index_topk = cfg.index_topk;
            h.index_head_count = cfg.index_head_count;
            h.index_head_dim = cfg.index_head_dim;
            h.ple_ngram_size = cfg.ple_ngram_size;
            h.ple_heads_per_ngram = cfg.ple_heads_per_ngram;
            h.ple_head_dim = cfg.ple_head_dim;
            h.ple_n_heads = cfg.ple_n_heads;
            h.max_slots = max_slots;
            h.max_seq_len = max_seq_len;
            h.max_batch_tokens = max_batch_tokens;
            h.has_engram = impl_->has_engram ? 1 : 0;
            h.is_exl3 = impl_->is_exl3 ? 1 : 0;
            h.n_compress = (uint32_t)cfg.compress_ratios.size();
            h.n_kv_src = (uint32_t)cfg.kv_src.size();
            h.n_topk_src = (uint32_t)cfg.topk_src.size();
            h.n_ple_layers = (uint32_t)cfg.ple_layers.size();
            h.router_top_p = router_top_p;
            h.router_min_k = router_min_k;
            impl_->comm.ctrl.broadcast_bytes(&h, sizeof(h));
            if (h.n_compress > 0) impl_->comm.ctrl.broadcast_bytes(cfg.compress_ratios.data(), h.n_compress * sizeof(int));
            if (h.n_kv_src > 0) impl_->comm.ctrl.broadcast_bytes(cfg.kv_src.data(), h.n_kv_src * sizeof(int));
            if (h.n_topk_src > 0) impl_->comm.ctrl.broadcast_bytes(cfg.topk_src.data(), h.n_topk_src * sizeof(int));
            if (h.n_ple_layers > 0) impl_->comm.ctrl.broadcast_bytes(cfg.ple_layers.data(), h.n_ple_layers * sizeof(int));
        } else {
            WireConfigHeader h{};
            impl_->comm.ctrl.recv_bytes(&h, sizeof(h));
            cfg.arch = "deepseek41";
            cfg.vocab_size = h.vocab_size;
            cfg.hidden_size = h.hidden_size;
            cfg.num_hidden_layers = h.num_hidden_layers;
            cfg.encoder_layers = h.encoder_layers;
            cfg.num_attention_heads = h.num_attention_heads;
            cfg.num_key_value_heads = h.num_key_value_heads;
            cfg.head_dim = h.head_dim;
            cfg.n_rot = h.n_rot;
            cfg.q_lora_rank = h.q_lora_rank;
            cfg.o_group_count = h.o_group_count;
            cfg.o_lora_rank = h.o_lora_rank;
            cfg.sliding_window = h.sliding_window;
            cfg.ffn_intermediate_size = h.ffn_intermediate_size;
            cfg.expert_intermediate_size = h.expert_intermediate_size;
            cfg.n_routed_experts = h.n_routed_experts;
            cfg.num_experts_per_tok = h.num_experts_per_tok;
            cfg.n_shared_experts = h.n_shared_experts;
            cfg.hc_mult = h.hc_mult;
            cfg.hc_sinkhorn_iters = h.hc_sinkhorn_iters;
            cfg.hc_eps = h.hc_eps;
            cfg.rms_norm_eps = h.rms_norm_eps;
            cfg.rope_freq_base = h.rope_freq_base;
            cfg.compress_rope_freq_base = h.compress_rope_freq_base;
            cfg.route_scale = h.route_scale;
            cfg.expert_weights_norm = (h.expert_weights_norm != 0);
            cfg.swiglu_clamp_exp = h.swiglu_clamp_exp;
            cfg.swiglu_clamp_shexp = h.swiglu_clamp_shexp;
            cfg.context_length = h.context_length;
            cfg.index_topk = h.index_topk;
            cfg.index_head_count = h.index_head_count;
            cfg.index_head_dim = h.index_head_dim;
            cfg.ple_ngram_size = h.ple_ngram_size;
            cfg.ple_heads_per_ngram = h.ple_heads_per_ngram;
            cfg.ple_head_dim = h.ple_head_dim;
            cfg.ple_n_heads = h.ple_n_heads;
            max_slots = h.max_slots;
            max_seq_len = h.max_seq_len;
            max_batch_tokens = h.max_batch_tokens;
            impl_->has_engram = (h.has_engram != 0);
            impl_->is_exl3 = (h.is_exl3 != 0);
            cfg.compress_ratios.resize(h.n_compress);
            cfg.kv_src.resize(h.n_kv_src);
            cfg.topk_src.resize(h.n_topk_src);
            cfg.ple_layers.resize(h.n_ple_layers);
            router_top_p = h.router_top_p;
            router_min_k = h.router_min_k;
            if (h.n_compress > 0) impl_->comm.ctrl.recv_bytes(cfg.compress_ratios.data(), h.n_compress * sizeof(int));
            if (h.n_kv_src > 0) impl_->comm.ctrl.recv_bytes(cfg.kv_src.data(), h.n_kv_src * sizeof(int));
            if (h.n_topk_src > 0) impl_->comm.ctrl.recv_bytes(cfg.topk_src.data(), h.n_topk_src * sizeof(int));
            if (h.n_ple_layers > 0) impl_->comm.ctrl.recv_bytes(cfg.ple_layers.data(), h.n_ple_layers * sizeof(int));
        }
    }

    impl_->ep_plan = DsEpPlan::make(cfg.n_routed_experts, tp_size, tp_rank);
    if (router_top_p < 1.0f && tp_rank == 0) {
        int eff_min_k = (router_min_k > 0) ? std::min(router_min_k, cfg.num_experts_per_tok) : 1;
        fprintf(stderr, "[warpgrid-ds] Router top-p pruning enabled: top_p=%.3f, min_k=%d (top_k=%d)\n",
                router_top_p, eff_min_k, cfg.num_experts_per_tok);
    }
    uint32_t sh_align = impl_->is_exl3 ? 128u : 256u;
    impl_->attn_tp = (tp_size > 1 &&
                      cfg.num_attention_heads % tp_size == 0 &&
                      cfg.o_group_count % tp_size == 0 &&
                      (((cfg.o_group_count / tp_size) * cfg.o_lora_rank) % sh_align == 0));
    impl_->shexp_tp = (tp_size > 1 &&
                       cfg.ffn_intermediate_size > 0 &&
                       ((uint32_t)cfg.ffn_intermediate_size % sh_align == 0) &&
                       ((uint32_t)cfg.ffn_intermediate_size / sh_align) >= (uint32_t)tp_size &&
                       (!impl_->is_exl3 || ((uint32_t)(cfg.ffn_intermediate_size / tp_size) % 128u == 0)));
    impl_->lm_head_tp = (tp_size > 1 && impl_->is_exl3 && cfg.vocab_size > 0 &&
                         ((uint32_t)cfg.vocab_size % ((uint32_t)tp_size * 128u) == 0u));
    impl_->lm_head_local_v = impl_->lm_head_tp ? (uint32_t)(cfg.vocab_size / tp_size) : (uint32_t)cfg.vocab_size;
    impl_->local_heads = impl_->attn_tp ? (uint32_t)(cfg.num_attention_heads / tp_size) : (uint32_t)cfg.num_attention_heads;
    impl_->local_o_groups = impl_->attn_tp ? (uint32_t)(cfg.o_group_count / tp_size) : (uint32_t)cfg.o_group_count;
    const bool moe_tp = (impl_->is_exl3 && tp_size > 1 && cfg.expert_intermediate_size > 0 &&
                         (cfg.expert_intermediate_size % 128) == 0 &&
                         (cfg.expert_intermediate_size / 128) >= tp_size);
    const bool moe_tp_parity = (moe_tp && tp_size == 2 &&
                                ((cfg.expert_intermediate_size / 128) % 2) == 1 &&
                                ((cfg.expert_intermediate_size / 128 + 1) / 2) <= 24 &&
                                cfg.hidden_size >= 1024 &&
                                cfg.n_routed_experts <= 512 &&
                                (cfg.n_routed_experts % 2) == 0);
    max_blocks_per_seq = (max_seq_len + 63) / 64;
    num_kv_blocks = max_slots * max_blocks_per_seq;
    num_snapshots = 0;

    uint32_t rc_flags = 0u;
    if (impl_->is_exl3) rc_flags |= (kRankCacheFlagExl3 | kRankCacheFlagExl3HalfBit);
    if (impl_->attn_tp) rc_flags |= kRankCacheFlagAttnTp;
    if (impl_->shexp_tp) rc_flags |= kRankCacheFlagShexpTp;
    if (impl_->lm_head_tp) rc_flags |= kRankCacheFlagLmHeadTp;
    if (impl_->engram_tp) rc_flags |= kRankCacheFlagEngramTp;
    if (moe_tp) rc_flags |= kRankCacheFlagMoeTp;
    if (moe_tp_parity) rc_flags |= kRankCacheFlagMoeTpParity;

    const bool skip_mapped_single_gguf = (!impl_->is_exl3 && tp_size <= 1 && !impl_->registered_shards.empty());
    if (skip_mapped_single_gguf && !rank_cache_dir.empty()) {
        fprintf(stderr, "[warpgrid-rank-cache] Skipping rank cache for single-rank host-mapped GGUF (zero-copy mmap active)\n");
    }

    // Build Cold-MoE NVMe offload plan (DeepSeek EXL3 only; synchronized across all TP ranks).
    impl_->cold_moe_seg_layers = Impl::cold_moe_seg_layers_from_env();
    impl_->cold_moe_early_abort = Impl::cold_moe_early_abort_from_env();
    impl_->cold_moe_max_resumes = Impl::cold_moe_max_resumes_from_env();
    impl_->cold_moe_single_slot_resume = Impl::cold_moe_single_slot_resume_from_env();
    if (tp_size > 1) {
        int32_t cold_wire[6] = {
            cold_moe.cold_pct,
            cold_moe.cache_mb,
            impl_->cold_moe_seg_layers,
            impl_->cold_moe_early_abort ? 1 : 0,
            impl_->cold_moe_max_resumes,
            impl_->cold_moe_single_slot_resume ? 1 : 0
        };
        if (tp_rank == 0) {
            impl_->comm.ctrl.broadcast_bytes(cold_wire, sizeof(cold_wire));
        } else {
            impl_->comm.ctrl.recv_bytes(cold_wire, sizeof(cold_wire));
            cold_moe.cold_pct = std::clamp((int)cold_wire[0], 0, kDsColdMoeMaxPct);
            cold_moe.cache_mb = std::clamp((int)cold_wire[1], -1, kDsColdMoeMaxCacheMb);
            impl_->cold_moe_seg_layers = std::clamp((int)cold_wire[2], 1, 40);
            impl_->cold_moe_early_abort = (cold_wire[3] != 0);
            impl_->cold_moe_max_resumes = std::clamp((int)cold_wire[4], -1, kDsColdMoeMaxGraphSegs);
            impl_->cold_moe_single_slot_resume = (cold_wire[5] != 0);
        }
    }
    std::string cold_moe_path;
    uint64_t cold_moe_model_fp = 0ull;
    if (cold_moe.enabled()) {
        if (!impl_->is_exl3) {
            if (tp_rank == 0) {
                fprintf(stderr, "[warpgrid-cold-moe] WARN: --cold-moe-pct=%d is only supported for DeepSeek EXL3; ignoring\n",
                        cold_moe.cold_pct);
            }
        } else {
            // Note: on TP>1 without moe_tp (EP-sharded experts), disable cold-MoE for safety.
            const bool can_cold_moe = (tp_size <= 1 || moe_tp);
            if (!can_cold_moe) {
                if (tp_rank == 0) {
                    fprintf(stderr, "[warpgrid-cold-moe] WARN: --cold-moe-pct requires TP=1 or TP-sharded EXL3 MoE; ignoring\n");
                }
            } else {
                std::vector<uint64_t> prof_counts;
                uint8_t has_prof = 0u;
                if (tp_size <= 1 || tp_rank == 0) {
                    if (!cold_moe.hot_experts_path.empty()) {
                        std::string perr;
                        if (load_ds_expert_profile(cold_moe.hot_experts_path, cfg.num_hidden_layers,
                                                   cfg.n_routed_experts, prof_counts, perr)) {
                            has_prof = 1u;
                            fprintf(stderr, "[warpgrid-cold-moe] loaded expert routing profile from %s\n",
                                    cold_moe.hot_experts_path.c_str());
                        } else {
                            fprintf(stderr, "[warpgrid-cold-moe] WARN: failed to load --hot-experts %s (%s); using default partition\n",
                                    cold_moe.hot_experts_path.c_str(), perr.c_str());
                        }
                    }
                    if (tp_size > 1) {
                        impl_->comm.ctrl.broadcast_bytes(&has_prof, 1);
                        if (has_prof) {
                            impl_->comm.ctrl.broadcast_bytes(prof_counts.data(), prof_counts.size() * sizeof(uint64_t));
                        }
                    }
                } else {
                    impl_->comm.ctrl.recv_bytes(&has_prof, 1);
                    if (has_prof) {
                        prof_counts.resize((size_t)cfg.num_hidden_layers * (size_t)cfg.n_routed_experts, 0ull);
                        impl_->comm.ctrl.recv_bytes(prof_counts.data(), prof_counts.size() * sizeof(uint64_t));
                    }
                }
                impl_->cold_moe_plan = DsColdMoePlan::build(
                    cfg.num_hidden_layers, (uint32_t)cfg.n_routed_experts,
                    cold_moe.cold_pct, moe_tp_parity,
                    has_prof ? &prof_counts : nullptr);
                if (impl_->cold_moe_plan.active() && tp_rank == 0) {
                    const auto& lp0 = impl_->cold_moe_plan.layers[0];
                    fprintf(stderr, "[warpgrid-cold-moe] enabled: pct=%d%% hot=%u cold=%u per layer (parity=%d, fp=%016llx, dir=%s)\n",
                            impl_->cold_moe_plan.cold_pct, lp0.n_hot, lp0.n_cold,
                            impl_->cold_moe_plan.parity_split ? 1 : 0,
                            (unsigned long long)impl_->cold_moe_plan.fingerprint,
                            ds_cold_moe_resolve_dir(cold_moe, rank_cache_dir).c_str());
                }
            }
        }
    }

    const bool rank_cache_eligible = (!rank_cache_dir.empty() && !skip_mapped_single_gguf);
    impl_->cache_reclaimer = CacheReclaimer(cache_retention);
    impl_->resolved_moe_nvme_dir = impl_->cold_moe_plan.active()
        ? ds_cold_moe_resolve_dir(cold_moe, rank_cache_dir)
        : cold_moe.nvme_dir;
    {
        std::string rc_key = cache_reclaim_detail::canonical_dir_key(rank_cache_dir);
        std::string cm_key = cache_reclaim_detail::canonical_dir_key(impl_->resolved_moe_nvme_dir);
        if (!rank_cache_dir.empty()) {
            auto gc_res = impl_->cache_reclaimer.startup_gc(rank_cache_dir, tp_rank);
            if (cache_retention.prune_caches || gc_res.files_removed > 0 || gc_res.tmps_removed > 0) {
                log_cache_reclaim_result("startup", rank_cache_dir, gc_res);
            }
        }
        if (!impl_->resolved_moe_nvme_dir.empty() && cm_key != rc_key) {
            auto gc_res = impl_->cache_reclaimer.startup_gc(impl_->resolved_moe_nvme_dir, tp_rank);
            if (cache_retention.prune_caches || gc_res.files_removed > 0 || gc_res.tmps_removed > 0) {
                log_cache_reclaim_result("startup", impl_->resolved_moe_nvme_dir, gc_res);
            }
        }
    }
    const bool any_rank_cache = (tp_size <= 1)
        ? rank_cache_eligible
        : (impl_->comm.ctrl.allreduce_or_u8(rank_cache_eligible ? 1u : 0u, tp_rank) != 0u);
    std::array<uint8_t, 32> rc_model_fp{};
    std::array<uint8_t, 32> rc_rank_fp{};
    std::string rc_rank_fp_hex;
    std::string cold_moe_fp_hex;
    std::string rc_path;
    bool rc_local_hit = false;
    bool loaded_from_rank_cache = false;

    if (any_rank_cache || impl_->cold_moe_plan.active()) {
        if (tp_size <= 1 || tp_rank == 0) {
            RankCacheModelSpec spec;
            spec.model_path = model_path;
            spec.tp_size = static_cast<uint32_t>(tp_size);
            spec.flags = rc_flags;
            spec.vocab_size = cfg.vocab_size;
            spec.hidden_size = cfg.hidden_size;
            spec.num_hidden_layers = cfg.num_hidden_layers;
            spec.num_attention_heads = cfg.num_attention_heads;
            spec.o_group_count = cfg.o_group_count;
            spec.o_lora_rank = cfg.o_lora_rank;
            spec.ffn_intermediate_size = cfg.ffn_intermediate_size;
            spec.expert_intermediate_size = cfg.expert_intermediate_size;
            spec.n_routed_experts = cfg.n_routed_experts;
            spec.has_engram = impl_->has_engram ? 1 : 0;
            spec.compress_ratios = cfg.compress_ratios;
            spec.kv_src = cfg.kv_src;
            spec.topk_src = cfg.topk_src;
            spec.ple_layers = cfg.ple_layers;
            spec.shards = collect_model_shard_metadata(model_path);
            spec.config_json_bytes = exl3_config_json_text;
            if (impl_->cold_moe_plan.active()) {
                spec.config_json_bytes += "|cold_moe_fp=" + std::to_string(impl_->cold_moe_plan.fingerprint);
            }
            rc_model_fp = compute_model_fingerprint(spec);
            if (tp_size > 1) {
                impl_->comm.ctrl.broadcast_bytes(rc_model_fp.data(), rc_model_fp.size());
            }
        } else {
            impl_->comm.ctrl.recv_bytes(rc_model_fp.data(), rc_model_fp.size());
        }
        rc_rank_fp = derive_rank_fingerprint(rc_model_fp, static_cast<uint32_t>(tp_size), static_cast<uint32_t>(tp_rank));
        rc_rank_fp_hex = rank_cache_hex(rc_rank_fp, 8u);
        std::memcpy(&cold_moe_model_fp, rc_model_fp.data(), sizeof(cold_moe_model_fp));
        if (impl_->cold_moe_plan.active()) {
            uint64_t rank_fp64 = 0ull;
            std::memcpy(&rank_fp64, rc_rank_fp.data(), sizeof(rank_fp64));
            char hex_buf[32];
            std::snprintf(hex_buf, sizeof(hex_buf), "%016llx", static_cast<unsigned long long>(rank_fp64));
            cold_moe_fp_hex = hex_buf;
            cold_moe_path = ds_cold_moe_file_path(
                impl_->resolved_moe_nvme_dir,
                static_cast<uint32_t>(tp_rank), rank_fp64);
        }
    }

    if (any_rank_cache) {
        RankCacheReader rc_reader;
        if (!rank_cache_dir.empty()) {
            rc_path = rank_cache_file_path(rank_cache_dir, static_cast<uint32_t>(tp_rank), rc_rank_fp);
            std::error_code ec;
            bool exists = std::filesystem::exists(rc_path, ec);
            if (exists) {
                std::string val_err;
                if (rc_reader.open_and_validate(rc_path, rc_model_fp, rc_rank_fp,
                                                static_cast<uint32_t>(tp_size),
                                                static_cast<uint32_t>(tp_rank),
                                                rc_flags, val_err)) {
                    if (impl_->cold_moe_plan.active()) {
                        std::string cm_err;
                        if (impl_->cold_moe_reader.open_and_validate(
                                cold_moe_path, static_cast<uint32_t>(tp_size),
                                static_cast<uint32_t>(tp_rank), impl_->cold_moe_plan,
                                cold_moe_model_fp, cm_err)) {
                            rc_local_hit = true;
                        } else {
                            fprintf(stderr, "[warpgrid-cold-moe] WARN: rank %d/%d cold-MoE backing file %s invalid/missing (%s); rebuilding via cold load\n",
                                    tp_rank, tp_size, cold_moe_path.c_str(), cm_err.c_str());
                        }
                    } else {
                        rc_local_hit = true;
                    }
                } else {
                    fprintf(stderr, "[warpgrid-rank-cache] WARN: rank %d/%d rejected invalid cache %s (%s); falling back to normal load\n",
                            tp_rank, tp_size, rc_path.c_str(), val_err.c_str());
                }
            }
        }

        const bool all_hit = (tp_size <= 1)
            ? rc_local_hit
            : (impl_->comm.ctrl.allreduce_and_u8(rc_local_hit ? 1u : 0u, tp_rank) != 0u);
        if (all_hit) {
            const auto t_rc0 = std::chrono::steady_clock::now();
            const size_t allocs_mark = impl_->owned_allocs.size();
            std::string load_err;
            uint64_t loaded_bytes = 0;
            bool load_ok = false;
            try {
                load_ok = impl_->load_rank_cache(rc_reader, cfg, tp_size, tp_rank, moe_tp_parity, load_err, loaded_bytes);
            } catch (const std::exception& e) {
                load_ok = false;
                load_err = e.what();
            }
            if (!load_ok) {
                fprintf(stderr, "[warpgrid-rank-cache] WARN: rank %d/%d cache load failed for %s (%s); falling back to normal load\n",
                        tp_rank, tp_size, rc_path.c_str(), load_err.c_str());
            }
            const bool all_loaded = (tp_size <= 1)
                ? load_ok
                : (impl_->comm.ctrl.allreduce_and_u8(load_ok ? 1u : 0u, tp_rank) != 0u);
            if (all_loaded) {
                loaded_from_rank_cache = true;
                if (!rank_cache_dir.empty() && !rc_rank_fp_hex.empty()) {
                    impl_->cache_reclaimer.touch_active(
                        rank_cache_dir, CacheArtifactKind::Wgrc,
                        static_cast<uint32_t>(tp_rank), rc_rank_fp_hex, model_path);
                }
                if (impl_->cold_moe_plan.active() && !impl_->resolved_moe_nvme_dir.empty() && !cold_moe_fp_hex.empty()) {
                    impl_->cache_reclaimer.touch_active(
                        impl_->resolved_moe_nvme_dir, CacheArtifactKind::Wgcm,
                        static_cast<uint32_t>(tp_rank), cold_moe_fp_hex, model_path);
                }
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_rc0).count();
                double gib = static_cast<double>(loaded_bytes) / (1024.0 * 1024.0 * 1024.0);
                fprintf(stderr, "[warpgrid-rank-cache] rank %d/%d loaded %.2f GiB from %s in %.2fs (%.2f GiB/s, cache HIT)\n",
                        tp_rank, tp_size, gib, rc_path.c_str(), dt, dt > 0.0 ? gib / dt : 0.0);
            } else {
                impl_->free_allocs_since(allocs_mark);
                impl_->d_embed_bf16 = nullptr;
                impl_->output_norm = nullptr;
                impl_->lm_head = CudaWeightBuf{};
                impl_->layers.clear();
                impl_->workers_local_embed = false;
                impl_->cold_moe_reader.close();
                rc_local_hit = false;
            }
        }
        rc_reader.close();
    }

    impl_->kv_caches.resize((size_t)cfg.num_hidden_layers);
    impl_->slot_tok_history.assign((size_t)max_slots, {});

    int max_comp_ratio = 1;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        max_comp_ratio = std::max(max_comp_ratio, cfg.compress_ratio_for(l));
    }
    auto align64_sz = [](size_t v) -> size_t {
        return ((v + 63u) / 64u) * 64u;
    };
    impl_->kv_ring_cap = (cfg.sliding_window > 0)
        ? std::min((size_t)max_seq_len, align64_sz((size_t)max_batch_tokens + (size_t)cfg.sliding_window + 64u))
        : (size_t)max_seq_len;
    impl_->comp_raw_cap = std::min(
        (size_t)max_seq_len,
        align64_sz((size_t)max_batch_tokens + (size_t)std::max(64, max_comp_ratio)));

    size_t kv_layer_elems = (size_t)max_slots * impl_->kv_ring_cap * (size_t)cfg.head_dim;
    size_t comp_raw_layer_elems = (size_t)max_slots * impl_->comp_raw_cap * (size_t)cfg.head_dim;
    uint32_t topk_cap = (uint32_t)std::max(1, cfg.index_topk);

    if (!loaded_from_rank_cache) {
        DsColdMoeStoreWriter cold_writer;
        if (impl_->cold_moe_plan.active()) {
            impl_->cold_moe_reader.close();
            uint64_t max_cold_recs = 0ull;
            for (const auto& lp : impl_->cold_moe_plan.layers) max_cold_recs += lp.n_cold;
            uint64_t local_inter = static_cast<uint64_t>(std::max(1, cfg.expert_intermediate_size));
            if (tp_size > 1) local_inter = (local_inter + static_cast<uint64_t>(tp_size) - 1ull) / static_cast<uint64_t>(tp_size);
            uint64_t est_expert_bytes = (3ull * static_cast<uint64_t>(std::max(1, cfg.hidden_size)) * local_inter * 5ull) / 8ull + 65536ull;
            uint64_t est_cold_bytes = max_cold_recs * est_expert_bytes + 4ull * 1024ull * 1024ull;
            std::string pre_err;
            auto pre_res = impl_->cache_reclaimer.prepare_write(
                impl_->resolved_moe_nvme_dir, CacheArtifactKind::Wgcm,
                static_cast<uint32_t>(tp_rank), cold_moe_fp_hex, est_cold_bytes, pre_err);
            if (pre_res.files_removed > 0) {
                log_cache_reclaim_result("pre-write-wgcm", impl_->resolved_moe_nvme_dir, pre_res);
            }
            if (!pre_res.space_satisfied) {
                throw std::runtime_error("Cold-MoE NVMe pre-write space check failed: " + pre_err);
            }
            std::string werr;
            if (!cold_writer.begin(cold_moe_path, static_cast<uint32_t>(tp_size),
                                   static_cast<uint32_t>(tp_rank), impl_->cold_moe_plan,
                                   cold_moe_model_fp, max_cold_recs, werr)) {
                throw std::runtime_error("Cold-MoE NVMe writer begin failed for " + cold_moe_path + ": " + werr);
            }
        }
        if (impl_->is_exl3) {
            if (tp_size <= 1 || tp_rank == 0) {
                st_exl3.open_dir(model_path);
                const auto& em = st_exl3.info("embed.weight");
                if (em.dtype != "BF16") throw std::runtime_error("Expected BF16 embed.weight, got " + em.dtype);
                impl_->h_embed_bf16.resize(em.nbytes / sizeof(uint16_t));
                st_exl3.read_into("embed.weight", impl_->h_embed_bf16.data(), em.nbytes);
            }
            if (tp_size > 1) {
                size_t emb_elems = (size_t)cfg.vocab_size * (size_t)cfg.hidden_size;
                if (tp_rank == 0) {
                    impl_->comm.ctrl.broadcast_bytes(impl_->h_embed_bf16.data(), emb_elems * sizeof(uint16_t));
                } else {
                    impl_->h_embed_bf16.resize(emb_elems);
                    impl_->comm.ctrl.recv_bytes(impl_->h_embed_bf16.data(), emb_elems * sizeof(uint16_t));
                }
                impl_->workers_local_embed = true;
            }
            if (!impl_->h_embed_bf16.empty()) {
                size_t emb_elems = impl_->h_embed_bf16.size();
                impl_->d_embed_bf16 = impl_->alloc_dev<uint16_t>(emb_elems);
                cuda_check(cudaMemcpy(impl_->d_embed_bf16, impl_->h_embed_bf16.data(),
                                      emb_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload_embed_bf16");
                impl_->h_embed_bf16.clear();
                impl_->h_embed_bf16.shrink_to_fit();
            }
        }

        if (impl_->lm_head_tp) {
            impl_->output_norm = impl_->load_st_f32(st_exl3, "norm.weight", true);
            impl_->lm_head = impl_->load_st_exl3_row_sharded(st_exl3, "head");
        } else if (tp_size <= 1 || tp_rank == 0) {
            if (impl_->is_exl3) {
                impl_->output_norm = impl_->load_st_f32(st_exl3, "norm.weight", false);
                impl_->lm_head = impl_->load_st_exl3(st_exl3, "head", false);
            } else {
                impl_->output_norm = impl_->load_f32_required(gguf, "output_norm.weight", false);
                impl_->lm_head = impl_->load_weight_required(gguf, gguf.has_tensor("output.weight") ? "output.weight" : "token_embd.weight", 0, false);
            }
        }

        impl_->layers.assign((size_t)cfg.num_hidden_layers, CudaLayerWeights{});
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            auto& lw = impl_->layers[(size_t)l];
            int ratio = cfg.compress_ratio_for(l);

            if (impl_->is_exl3) {
                std::string p = "layers." + std::to_string(l) + ".";
                lw.attn_norm = impl_->load_st_f32(st_exl3, p + "attn_norm.weight", true);
                lw.attn_sinks = impl_->attn_tp ? impl_->load_st_f32_sharded(st_exl3, p + "attn.attn_sink")
                                               : impl_->load_st_f32(st_exl3, p + "attn.attn_sink", true);
                lw.wq_a = impl_->load_st_exl3(st_exl3, p + "attn.wq_a", true);
                lw.attn_q_a_norm = impl_->load_st_f32(st_exl3, p + "attn.q_norm.weight", true);
                lw.wq_b = impl_->attn_tp ? impl_->load_st_exl3_row_sharded(st_exl3, p + "attn.wq_b")
                                         : impl_->load_st_exl3(st_exl3, p + "attn.wq_b", true);
                lw.wkv = impl_->load_st_exl3(st_exl3, p + "attn.wkv", true);
                lw.attn_kv_norm = impl_->load_st_f32(st_exl3, p + "attn.kv_norm.weight", true);
                lw.wo_a = impl_->load_st_exl3_groups(st_exl3, p + "attn.wo_a.slice.", "", (uint32_t)std::max(1, cfg.o_group_count), impl_->attn_tp);
                lw.wo_b = impl_->attn_tp ? impl_->load_st_exl3_col_sharded(st_exl3, p + "attn.wo_b")
                                         : impl_->load_st_exl3(st_exl3, p + "attn.wo_b", true);

                lw.hc_attn_fn = impl_->load_st_dense(st_exl3, p + "hc_attn_fn", true);
                lw.hc_attn_base = impl_->load_st_f32(st_exl3, p + "hc_attn_base", true);
                lw.hc_attn_scale = impl_->load_st_f32(st_exl3, p + "hc_attn_scale", true);
                lw.hc_ffn_fn = impl_->load_st_dense(st_exl3, p + "hc_ffn_fn", true);
                lw.hc_ffn_base = impl_->load_st_f32(st_exl3, p + "hc_ffn_base", true);
                lw.hc_ffn_scale = impl_->load_st_f32(st_exl3, p + "hc_ffn_scale", true);

                auto load_exl3_or_dense = [&](const std::string& prefix, bool replicate_tp) -> CudaWeightBuf {
                    uint8_t is_exl3 = 1;
                    if (impl_->comm.tp_size <= 1 || impl_->comm.tp_rank == 0) {
                        is_exl3 = st_exl3.has(prefix + ".trellis") ? 1u : 0u;
                        if (impl_->comm.tp_size > 1) impl_->comm.ctrl.broadcast_bytes(&is_exl3, 1);
                    } else {
                        impl_->comm.ctrl.recv_bytes(&is_exl3, 1);
                    }
                    return is_exl3
                        ? impl_->load_st_exl3(st_exl3, prefix, replicate_tp)
                        : impl_->load_st_dense(st_exl3, prefix + ".weight", replicate_tp);
                };
                if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                    lw.comp_wkv = load_exl3_or_dense(p + "attn.compressor.wkv", true);
                    lw.comp_norm = impl_->load_st_f32(st_exl3, p + "attn.compressor.norm.weight", true);
                    if (ratio > 1) lw.comp_wgate = load_exl3_or_dense(p + "attn.compressor.wgate", true);
                    lw.idx_k = load_exl3_or_dense(p + "attn.indexer.wk", true);
                    lw.idx_k_norm = impl_->load_st_f32(st_exl3, p + "attn.indexer.k_norm.weight", true);
                }
                if (ratio > 0 && cfg.topk_src[(size_t)l] == l) {
                    lw.idx_q_b = load_exl3_or_dense(p + "attn.indexer.wq_b", true);
                    lw.idx_proj = impl_->load_st_dense(st_exl3, p + "attn.indexer.weights_proj.weight", true);
                }
                if (cfg.engram_index(l) >= 0 && impl_->has_engram) {
                    // Replicating engram.wkv avoids two 191 MB AllReduces in prefill_4k
                    // and two RDMA AllReduces per decode step across all concurrencies.
                    // Support both EXL3-quantized (.trellis) and lossless dense FP16/BF16 (.weight, e.g. -eb 16).
                    impl_->engram_tp = false;
                    lw.engram_kv = load_exl3_or_dense(p + "engram.wkv", true);
                    lw.engram_gate = impl_->load_st_engram_gate(st_exl3, p + "engram.k_weight", p + "engram.q_weight");
                }

                lw.ffn_norm = impl_->load_st_f32(st_exl3, p + "ffn_norm.weight", true);
                lw.router = impl_->load_st_dense(st_exl3, p + "ffn.gate.weight", true);
                lw.router_bias = impl_->load_st_f32(st_exl3, p + "ffn.gate.bias", true);
                if (moe_tp_parity) {
                    impl_->load_st_exl3_groups_tp_parity(st_exl3, p + "ffn.experts.", ".w1", (uint32_t)cfg.n_routed_experts, false, lw.ffn_gate_exps, lw.ffn_gate_exps_odd);
                    impl_->load_st_exl3_groups_tp_parity(st_exl3, p + "ffn.experts.", ".w3", (uint32_t)cfg.n_routed_experts, false, lw.ffn_up_exps, lw.ffn_up_exps_odd);
                    impl_->load_st_exl3_groups_tp_parity(st_exl3, p + "ffn.experts.", ".w2", (uint32_t)cfg.n_routed_experts, true, lw.ffn_down_exps, lw.ffn_down_exps_odd);
                } else if (moe_tp) {
                    lw.ffn_gate_exps = impl_->load_st_exl3_groups_tp(st_exl3, p + "ffn.experts.", ".w1", (uint32_t)cfg.n_routed_experts, false, l);
                    lw.ffn_up_exps = impl_->load_st_exl3_groups_tp(st_exl3, p + "ffn.experts.", ".w3", (uint32_t)cfg.n_routed_experts, false, l);
                    lw.ffn_down_exps = impl_->load_st_exl3_groups_tp(st_exl3, p + "ffn.experts.", ".w2", (uint32_t)cfg.n_routed_experts, true, l);
                } else {
                    lw.ffn_gate_exps = impl_->load_st_exl3_groups(st_exl3, p + "ffn.experts.", ".w1", (uint32_t)cfg.n_routed_experts, tp_size > 1);
                    lw.ffn_up_exps = impl_->load_st_exl3_groups(st_exl3, p + "ffn.experts.", ".w3", (uint32_t)cfg.n_routed_experts, tp_size > 1);
                    lw.ffn_down_exps = impl_->load_st_exl3_groups(st_exl3, p + "ffn.experts.", ".w2", (uint32_t)cfg.n_routed_experts, tp_size > 1);
                }
                if (impl_->shexp_tp) {
                    lw.ffn_gate_shexp = impl_->load_st_exl3_row_sharded(st_exl3, p + "ffn.shared_experts.w1");
                    lw.ffn_up_shexp = impl_->load_st_exl3_row_sharded(st_exl3, p + "ffn.shared_experts.w3");
                    lw.ffn_down_shexp = impl_->load_st_exl3_col_sharded(st_exl3, p + "ffn.shared_experts.w2");
                } else if (tp_size <= 1 || tp_rank == 0) {
                    lw.ffn_gate_shexp = impl_->load_st_exl3(st_exl3, p + "ffn.shared_experts.w1", false);
                    lw.ffn_up_shexp = impl_->load_st_exl3(st_exl3, p + "ffn.shared_experts.w3", false);
                    lw.ffn_down_shexp = impl_->load_st_exl3(st_exl3, p + "ffn.shared_experts.w2", false);
                }
                if (impl_->cold_moe_plan.active()) {
                    std::string perr;
                    if (!impl_->partition_layer_exl3_cold_moe(l, lw, cold_writer, perr)) {
                        throw std::runtime_error("Cold-MoE partition failed at layer " + std::to_string(l) + ": " + perr);
                    }
                }
                if (tp_size <= 1 || tp_rank == 0) {
                    st_exl3.evict_all_pages();
                }
            } else {
                std::string p = "blk." + std::to_string(l) + ".";
                lw.attn_norm = impl_->load_f32_required(gguf, p + "attn_norm.weight", true);
                lw.attn_sinks = impl_->attn_tp ? impl_->load_f32_sharded(gguf, p + "attn_sinks.weight")
                                               : impl_->load_f32_required(gguf, p + "attn_sinks.weight", true);
                lw.wq_a = impl_->load_weight_required(gguf, p + "attn_q_a.weight", 0, true);
                lw.attn_q_a_norm = impl_->load_f32_required(gguf, p + "attn_q_a_norm.weight", true);
                lw.wq_b = impl_->attn_tp ? impl_->load_weight_row_sharded(gguf, p + "attn_q_b.weight")
                                         : impl_->load_weight_required(gguf, p + "attn_q_b.weight", 0, true);
                lw.wkv = impl_->load_weight_required(gguf, p + "attn_kv.weight", 0, true);
                lw.attn_kv_norm = impl_->load_f32_required(gguf, p + "attn_kv_a_norm.weight", true);
                lw.wo_a = impl_->attn_tp ? impl_->load_weight_ep_sharded(gguf, p + "attn_output_a.weight", (uint32_t)std::max(1, cfg.o_group_count))
                                         : impl_->load_weight_required(gguf, p + "attn_output_a.weight", (uint32_t)std::max(1, cfg.o_group_count), true);
                lw.wo_b = impl_->attn_tp ? impl_->load_weight_col_sharded(gguf, p + "attn_output_b.weight")
                                         : impl_->load_weight_required(gguf, p + "attn_output_b.weight", 0, true);

                lw.hc_attn_fn = impl_->load_weight_required(gguf, p + "hc_attn_fn.weight", 0, true);
                lw.hc_attn_base = impl_->load_f32_required(gguf, p + "hc_attn_base.weight", true);
                lw.hc_attn_scale = impl_->load_f32_required(gguf, p + "hc_attn_scale.weight", true);
                lw.hc_ffn_fn = impl_->load_weight_required(gguf, p + "hc_ffn_fn.weight", 0, true);
                lw.hc_ffn_base = impl_->load_f32_required(gguf, p + "hc_ffn_base.weight", true);
                lw.hc_ffn_scale = impl_->load_f32_required(gguf, p + "hc_ffn_scale.weight", true);

                if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                    lw.comp_wkv = impl_->load_weight_required(gguf, p + "attn_compressor_kv.weight", 0, true);
                    lw.comp_norm = impl_->load_f32_required(gguf, p + "attn_compressor_norm.weight", true);
                    if (ratio > 1) lw.comp_wgate = impl_->load_weight_required(gguf, p + "attn_compressor_gate.weight", 0, true);
                    lw.idx_k = impl_->load_weight_required(gguf, p + "indexer.attn_k.weight", 0, true);
                    lw.idx_k_norm = impl_->load_f32_required(gguf, p + "indexer.k_norm.weight", true);
                }
                if (ratio > 0 && cfg.topk_src[(size_t)l] == l) {
                    lw.idx_q_b = impl_->load_weight_required(gguf, p + "indexer.attn_q_b.weight", 0, true);
                    lw.idx_proj = impl_->load_weight_required(gguf, p + "indexer.proj.weight", 0, true);
                }
                if (cfg.engram_index(l) >= 0) {
                    lw.engram_kv = impl_->load_weight_required(gguf, p + "engram_kv.weight", 0, true);
                    lw.engram_gate = impl_->load_f32_required(gguf, p + "engram_gate.weight", true);
                }

                lw.ffn_norm = impl_->load_f32_required(gguf, p + "ffn_norm.weight", true);
                lw.router = impl_->load_weight_required(gguf, p + "ffn_gate_inp.weight", 0, true);
                lw.router_bias = impl_->load_f32_required(gguf, p + "exp_probs_b.bias", true);
                lw.ffn_gate_exps = impl_->load_weight_ep_sharded(gguf, p + "ffn_gate_exps.weight");
                lw.ffn_up_exps = impl_->load_weight_ep_sharded(gguf, p + "ffn_up_exps.weight");
                lw.ffn_down_exps = impl_->load_weight_ep_sharded(gguf, p + "ffn_down_exps.weight");
                if (impl_->shexp_tp) {
                    lw.ffn_gate_shexp = impl_->load_weight_row_range_sharded(gguf, p + "ffn_gate_shexp.weight", 256u);
                    lw.ffn_up_shexp = impl_->load_weight_row_range_sharded(gguf, p + "ffn_up_shexp.weight", 256u);
                    lw.ffn_down_shexp = impl_->load_weight_col_range_sharded(gguf, p + "ffn_down_shexp.weight", 256u);
                } else if (tp_size <= 1 || tp_rank == 0) {
                    lw.ffn_gate_shexp = impl_->load_weight_required(gguf, p + "ffn_gate_shexp.weight", 0, false);
                    lw.ffn_up_shexp = impl_->load_weight_required(gguf, p + "ffn_up_shexp.weight", 0, false);
                    lw.ffn_down_shexp = impl_->load_weight_required(gguf, p + "ffn_down_shexp.weight", 0, false);
                }
            }

            if ((tp_size > 1 || impl_->is_exl3) && ((l + 1) % 10 == 0 || l + 1 == cfg.num_hidden_layers)) {
                if (lw.ffn_gate_exps.e_count == (uint32_t)cfg.n_routed_experts && tp_size > 1) {
                    fprintf(stderr, "[warpgrid-ds%s] rank %d/%d loaded layer %d/%d (TP=%d MoE local_I=%u)\n",
                            impl_->is_exl3 ? "-exl3" : "-ep",
                            tp_rank, tp_size, l + 1, cfg.num_hidden_layers, tp_size, lw.ffn_gate_exps.rows);
                } else {
                    fprintf(stderr, "[warpgrid-ds%s] rank %d/%d loaded layer %d/%d (local experts %u..%u)\n",
                            impl_->is_exl3 ? "-exl3" : "-ep",
                            tp_rank, tp_size, l + 1, cfg.num_hidden_layers,
                            impl_->ep_plan.e_start, impl_->ep_plan.e_start + impl_->ep_plan.e_count);
                }
            }
        }

        if (impl_->cold_moe_plan.active()) {
            std::string ferr;
            uint64_t cold_bytes = 0ull;
            if (!cold_writer.finalize(ferr, &cold_bytes)) {
                throw std::runtime_error("Cold-MoE NVMe writer finalize failed: " + ferr);
            }
            if (!impl_->cold_moe_reader.open_and_validate(
                    cold_moe_path, static_cast<uint32_t>(tp_size), static_cast<uint32_t>(tp_rank),
                    impl_->cold_moe_plan, cold_moe_model_fp, ferr)) {
                throw std::runtime_error("Cold-MoE NVMe reader validation failed: " + ferr);
            }
            fprintf(stderr, "[warpgrid-cold-moe] rank %d/%d wrote %.2f GiB cold experts to %s (%zu records)\n",
                    tp_rank, tp_size, (double)cold_bytes / (1024.0 * 1024.0 * 1024.0),
                    cold_moe_path.c_str(), impl_->cold_moe_reader.num_records());
            auto post_cm = impl_->cache_reclaimer.commit_artifact(
                impl_->resolved_moe_nvme_dir, CacheArtifactKind::Wgcm,
                static_cast<uint32_t>(tp_rank), cold_moe_fp_hex, model_path);
            if (post_cm.files_removed > 0) {
                log_cache_reclaim_result("post-commit-wgcm", impl_->resolved_moe_nvme_dir, post_cm);
            }
        }

        if (rank_cache_eligible && !rc_local_hit) {
            uint64_t est_rc_bytes = static_cast<uint64_t>(impl_->total_alloc_nbytes()) + 4ull * 1024ull * 1024ull;
            std::string pre_err;
            auto pre_rc = impl_->cache_reclaimer.prepare_write(
                rank_cache_dir, CacheArtifactKind::Wgrc,
                static_cast<uint32_t>(tp_rank), rc_rank_fp_hex, est_rc_bytes, pre_err);
            if (pre_rc.files_removed > 0) {
                log_cache_reclaim_result("pre-write-wgrc", rank_cache_dir, pre_rc);
            }
            if (!pre_rc.space_satisfied) {
                fprintf(stderr, "[warpgrid-rank-cache] WARN: rank %d/%d skipping cache write for %s (%s)\n",
                        tp_rank, tp_size, rc_path.c_str(), pre_err.c_str());
            } else {
                const auto t_w0 = std::chrono::steady_clock::now();
                std::string save_err;
                uint64_t saved_bytes = 0;
                if (impl_->save_rank_cache(rc_path, rc_model_fp, rc_rank_fp,
                                           static_cast<uint32_t>(tp_size),
                                           static_cast<uint32_t>(tp_rank),
                                           rc_flags, cfg, save_err, saved_bytes)) {
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_w0).count();
                    double gib = static_cast<double>(saved_bytes) / (1024.0 * 1024.0 * 1024.0);
                    fprintf(stderr, "[warpgrid-rank-cache] rank %d/%d wrote %.2f GiB to %s in %.2fs (%.2f GiB/s)\n",
                            tp_rank, tp_size, gib, rc_path.c_str(), dt, dt > 0.0 ? gib / dt : 0.0);
                    auto post_rc = impl_->cache_reclaimer.commit_artifact(
                        rank_cache_dir, CacheArtifactKind::Wgrc,
                        static_cast<uint32_t>(tp_rank), rc_rank_fp_hex, model_path);
                    if (post_rc.files_removed > 0) {
                        log_cache_reclaim_result("post-commit-wgrc", rank_cache_dir, post_rc);
                    }
                } else {
                    fprintf(stderr, "[warpgrid-rank-cache] WARN: rank %d/%d failed to write cache %s (%s)\n",
                            tp_rank, tp_size, rc_path.c_str(), save_err.c_str());
                }
            }
        }
    }

    impl_->cached_cache_storage_metrics =
        impl_->cache_reclaimer.collect_metrics(rank_cache_dir, impl_->resolved_moe_nvme_dir);
    impl_->log_mem_stage("weights", tp_rank, tp_size);

    {
        int integrated_attr = 0;
        cudaDeviceGetAttribute(&integrated_attr, cudaDevAttrIntegrated, 0);
        impl_->is_unified_memory = (integrated_attr == 1);

        std::vector<Csa2LayerSpec> csa2_specs;
        size_t ring_bytes_total = 0;
        const bool is_fp8_kv = (cfg.head_dim == 512);
        const size_t kv_row_b = is_fp8_kv
            ? ((size_t)cfg.head_dim * sizeof(uint8_t) + 8u * sizeof(float))
            : ((size_t)cfg.head_dim * sizeof(uint16_t));
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            ring_bytes_total += (size_t)max_slots * impl_->kv_ring_cap * kv_row_b;
            int ratio = cfg.compress_ratio_for(l);
            if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                ring_bytes_total += (size_t)max_slots * impl_->comp_raw_cap * (size_t)cfg.head_dim * sizeof(float) * (ratio > 1 ? 2u : 1u);
                Csa2LayerSpec spec{};
                spec.compress_ratio = ratio;
                spec.is_fp8 = is_fp8_kv;
                spec.head_dim = cfg.head_dim;
                spec.index_head_dim = cfg.index_head_dim;
                csa2_specs.push_back(spec);
            }
        }

        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        uint64_t os_avail_b = read_os_mem_available_bytes();
        size_t dspark_est_b = (draft_k > 0) ? (size_t)(3.6 * 1024.0 * 1024.0 * 1024.0) : 0u;
        size_t vision_est_b = disable_vision ? 0u : (size_t)(0.85 * 1024.0 * 1024.0 * 1024.0);
        size_t graph_est_b = (size_t)(0.85 * 1024.0 * 1024.0 * 1024.0);
        size_t scratch_est_b = (size_t)(0.25 * 1024.0 * 1024.0 * 1024.0) +
                               (size_t)max_batch_tokens * 550ull * 1024ull;

        Csa2PoolBudgetInput bin{};
        bin.max_slots = max_slots;
        bin.max_seq_len = max_seq_len;
        bin.requested_kv_budget_gb = kv_budget_gb;
        bin.free_vram_bytes = free_b;
        bin.total_vram_bytes = total_b;
        bin.os_avail_bytes = static_cast<size_t>(os_avail_b);
        bin.post_kv_overhead_bytes = ring_bytes_total + dspark_est_b + vision_est_b + graph_est_b + scratch_est_b;
        bin.is_unified_memory = impl_->is_unified_memory;
        bin.csa2_layers = csa2_specs;

        Csa2PoolBudgetResult bres = compute_csa2_paged_pool_budget(bin);
        int32_t agreed_blocks = bres.num_blocks;
        if (tp_size > 1) {
            impl_->comm.ctrl.sync_startup_int_min(tp_size, tp_rank, bres.num_blocks, agreed_blocks);
            if (agreed_blocks < bres.max_blocks_per_slot) {
                agreed_blocks = bres.max_blocks_per_slot;
            }
        }

        const bool enable_paged = !csa2_specs.empty() && agreed_blocks > 0;
        impl_->csa2_paged = enable_paged;
        impl_->csa2_pool_blocks = enable_paged ? agreed_blocks : 0;
        impl_->csa2_max_blocks_per_slot = enable_paged ? bres.max_blocks_per_slot : ((max_seq_len + 63) / 64);
        max_blocks_per_seq = impl_->csa2_max_blocks_per_slot;
        num_kv_blocks = enable_paged ? agreed_blocks : (max_slots * max_blocks_per_seq);
        num_snapshots = enable_paged ? bres.num_snapshots : 0;

        impl_->h_comp_block_tables.assign((size_t)max_slots, {});
        impl_->h_slot_last_pos.assign((size_t)max_slots, 0);
        if (enable_paged) {
            size_t bt_elems = (size_t)max_slots * (size_t)impl_->csa2_max_blocks_per_slot;
            impl_->d_comp_block_table = impl_->alloc_dev<int32_t>(bt_elems);
            cuda_check(cudaMemset(impl_->d_comp_block_table, 0, bt_elems * sizeof(int32_t)), "memset_comp_bt");
            int n_init = std::min(impl_->csa2_max_blocks_per_slot, impl_->csa2_pool_blocks);
            if (max_slots > 0 && n_init > 0) {
                impl_->h_comp_block_tables[0].resize((size_t)n_init);
                for (int b = 0; b < n_init; ++b) impl_->h_comp_block_tables[0][(size_t)b] = b;
                cuda_check(cudaMemcpy(impl_->d_comp_block_table, impl_->h_comp_block_tables[0].data(),
                                      (size_t)n_init * sizeof(int32_t), cudaMemcpyHostToDevice),
                           "init_comp_bt_slot0");
            }

            impl_->num_swa_snaps = num_snapshots;
            impl_->swa_snap_rows = (int)std::min(impl_->kv_ring_cap, (size_t)std::max(1, cfg.sliding_window));
            impl_->h_snap_pos.assign((size_t)num_snapshots, 0);
            impl_->h_snap_tok_history.assign((size_t)num_snapshots, {});
            size_t snap_kv_elems = (size_t)num_snapshots * (size_t)cfg.num_hidden_layers *
                                   (size_t)impl_->swa_snap_rows * (size_t)cfg.head_dim;
            if (is_fp8_kv) {
                impl_->d_swa_snap_kv = impl_->alloc_dev<uint8_t>(snap_kv_elems);
                impl_->d_swa_snap_scales = impl_->alloc_dev<float>(
                    (size_t)num_snapshots * (size_t)cfg.num_hidden_layers * (size_t)impl_->swa_snap_rows * 8u);
            } else {
                impl_->d_swa_snap_kv_f16 = impl_->alloc_dev<uint16_t>(snap_kv_elems);
            }
            if (tp_rank == 0) {
                double pool_gib = ((double)agreed_blocks * (double)bres.bytes_per_block) / (1024.0 * 1024.0 * 1024.0);
                size_t active_k = ((size_t)agreed_blocks * (size_t)kCsa2BlockTokens) / 1000u;
                fprintf(stderr,
                        "[warpgrid-csa2-pool] rank %d/%d paged=ON blocks=%d (%.2f GiB, %zuK active tok) max_seq=%d slots=%d snaps=%d\n",
                        tp_rank, tp_size, agreed_blocks, pool_gib, active_k, max_seq_len, max_slots, num_snapshots);
            }
        }
    }

    std::vector<std::pair<int, int32_t*>> topk_sel_pool;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        int ratio = cfg.compress_ratio_for(l);
        if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
            size_t comp_rows = impl_->csa2_paged
                ? ((size_t)impl_->csa2_pool_blocks * csa2_entries_per_block(ratio))
                : ((size_t)max_slots * ((size_t)(max_seq_len / ratio) + 16u));
            impl_->kv_caches[(size_t)l].comp_raw_kv = impl_->alloc_dev<float>(comp_raw_layer_elems);
            if (ratio > 1) {
                impl_->kv_caches[(size_t)l].comp_raw_score = impl_->alloc_dev<float>(comp_raw_layer_elems);
            }
            if (cfg.head_dim == 512) {
                impl_->kv_caches[(size_t)l].comp_kv = impl_->alloc_dev<uint8_t>(comp_rows * (size_t)cfg.head_dim);
                impl_->kv_caches[(size_t)l].comp_kv_scales = impl_->alloc_dev<float>(comp_rows * 8u);
            } else {
                impl_->kv_caches[(size_t)l].comp_kv_f16 = impl_->alloc_dev<uint16_t>(comp_rows * (size_t)cfg.head_dim);
            }
            impl_->kv_caches[(size_t)l].comp_ik = impl_->alloc_dev<uint16_t>(comp_rows * (size_t)cfg.index_head_dim);
        }
        if (ratio > 0 && cfg.topk_src[(size_t)l] == l) {
            int last_use = l;
            for (int j = l + 1; j < cfg.num_hidden_layers; ++j) {
                if (cfg.topk_src[(size_t)j] == l) last_use = j;
            }
            int32_t* reused = nullptr;
            for (auto& entry : topk_sel_pool) {
                if (entry.first < l) {
                    entry.first = last_use;
                    reused = entry.second;
                    break;
                }
            }
            if (!reused) {
                reused = impl_->alloc_dev<int32_t>((size_t)max_batch_tokens * topk_cap);
                topk_sel_pool.push_back({last_use, reused});
            }
            impl_->kv_caches[(size_t)l].topk_sel = reused;
        }
        if (cfg.head_dim == 512) {
            impl_->kv_caches[(size_t)l].kv_cache = impl_->alloc_dev<uint8_t>(kv_layer_elems);
            impl_->kv_caches[(size_t)l].kv_scales = impl_->alloc_dev<float>((size_t)max_slots * impl_->kv_ring_cap * 8u);
        } else {
            impl_->kv_caches[(size_t)l].kv_cache_f16 = impl_->alloc_dev<uint16_t>(kv_layer_elems);
        }
    }

    if (impl_->d_xfer_stage) {
        cudaFree(impl_->d_xfer_stage);
        impl_->d_xfer_stage = nullptr;
    }
    impl_->log_mem_stage("kv_cache", tp_rank, tp_size);

    size_t Tmax = (size_t)max_batch_tokens;
    size_t D = (size_t)cfg.hidden_size;
    size_t hc = (size_t)std::max(1, cfg.hc_mult);
    size_t full_Qdim = (size_t)cfg.num_attention_heads * (size_t)cfg.head_dim;
    size_t local_Qdim = (size_t)impl_->local_heads * (size_t)cfg.head_dim;
    size_t q_elems = std::max<size_t>(Tmax * local_Qdim, 32u * full_Qdim);
    size_t idx_q_elems = Tmax * (size_t)std::max(1, cfg.index_head_count * cfg.index_head_dim);
    size_t Tmax_engram = std::min<size_t>(Tmax, (size_t)Impl::kMaxEngramChunkT);
    size_t engram_kv_elems = Tmax_engram * (hc + 1) * D;
    size_t attn_out_elems = std::max<size_t>(q_elems, std::max(idx_q_elems, engram_kv_elems));
    size_t Inter = (size_t)std::max(cfg.ffn_intermediate_size, cfg.expert_intermediate_size);
    for (const auto& lw : impl_->layers) {
        Inter = std::max<size_t>(Inter, lw.ffn_gate_shexp.rows);
        Inter = std::max<size_t>(Inter, lw.ffn_up_shexp.rows);
        Inter = std::max<size_t>(Inter, lw.ffn_gate_exps.rows);
        Inter = std::max<size_t>(Inter, lw.ffn_up_exps.rows);
        Inter = std::max<size_t>(Inter, lw.ffn_gate_exps_odd.rows);
        Inter = std::max<size_t>(Inter, lw.ffn_up_exps_odd.rows);
    }

    impl_->b_streams_a = impl_->alloc_dev<uint16_t>(Tmax * hc * D);
    impl_->b_streams_b = (hc == 4u && (D & 7u) == 0u) ? impl_->b_streams_a : impl_->alloc_dev<uint16_t>(Tmax * hc * D);
    impl_->b_flat_norm = impl_->alloc_dev<float>(std::max<size_t>(Tmax, 32u));
    impl_->b_hc_raw = impl_->alloc_dev<float>(Tmax * (2 + hc) * hc);
    impl_->b_hc_pre_a = impl_->alloc_dev<float>(Tmax * hc);
    impl_->b_hc_pre_b = impl_->alloc_dev<float>(Tmax * hc);
    impl_->b_hc_post = impl_->alloc_dev<float>(Tmax * hc);
    impl_->b_hc_comb = impl_->alloc_dev<float>(Tmax * hc * hc);

    impl_->b_q = impl_->alloc_dev<float>(q_elems);
    impl_->b_q_bytes = q_elems * sizeof(float);
    impl_->b_hidden = (q_elems >= Tmax * D) ? impl_->b_q : impl_->alloc_dev<float>(Tmax * D);
    impl_->b_norm = impl_->alloc_dev<float>(Tmax * D);
    size_t qr_elems = Tmax * (size_t)std::max(1, cfg.q_lora_rank);
    size_t oa_elems = Tmax * (size_t)std::max(1, cfg.o_group_count * cfg.o_lora_rank);
    impl_->b_oa = impl_->alloc_dev<float>(oa_elems);
    if (oa_elems >= 2u * qr_elems) {
        impl_->b_qr = impl_->b_oa;
        impl_->b_qr_norm = impl_->b_oa + qr_elems;
    } else {
        impl_->b_qr = impl_->alloc_dev<float>(qr_elems);
        impl_->b_qr_norm = impl_->alloc_dev<float>(qr_elems);
    }
    impl_->b_kv = impl_->alloc_dev<float>(Tmax * (size_t)cfg.head_dim);
    impl_->b_kv_norm = impl_->alloc_dev<float>(Tmax * (size_t)cfg.head_dim);
    impl_->b_ar_bf16 = impl_->alloc_dev<uint16_t>(Tmax * D);
    if (impl_->lm_head_tp) {
        size_t max_lm_b = DeepSeekV41Model::Impl::kMaxLmBatch;
        impl_->b_logits_local = impl_->alloc_dev<float>(max_lm_b * (size_t)impl_->lm_head_local_v);
        impl_->b_logits_ag = impl_->alloc_dev<float>(max_lm_b * (size_t)cfg.vocab_size);
        impl_->b_lm_val_local = impl_->alloc_dev<float>(max_lm_b);
        impl_->b_lm_val_ag = impl_->alloc_dev<float>(max_lm_b * (size_t)tp_size);
        impl_->b_lm_idx_local = impl_->alloc_dev<int32_t>(max_lm_b);
        impl_->b_lm_idx_ag = impl_->alloc_dev<int32_t>(max_lm_b * (size_t)tp_size);
    }

    impl_->b_comp_tmp_kv = impl_->alloc_dev<float>(Tmax * (size_t)cfg.head_dim);
    impl_->b_comp_tmp_score = impl_->alloc_dev<float>(Tmax * (size_t)cfg.head_dim);
    impl_->b_idx_k_tmp = impl_->alloc_dev<float>(std::max<size_t>(Tmax, 32u) * (size_t)std::max(1, cfg.index_head_dim));
    impl_->b_idx_w = impl_->alloc_dev<float>(Tmax * (size_t)std::max(1, cfg.index_head_count));
    size_t idx_score_cap = std::max<size_t>((size_t)Impl::kIdxScoreTile, (size_t)max_slots);
    size_t idx_score_rows = std::min<size_t>(std::max<size_t>(Tmax, idx_score_cap), idx_score_cap);
    impl_->b_idx_scores = impl_->alloc_dev<float>(idx_score_rows * (size_t)(max_seq_len + 16));

    size_t ple_dim = (size_t)std::max(1, cfg.ple_n_heads * cfg.ple_head_dim);
    size_t n_ple = std::max<size_t>(1, cfg.ple_layers.size());
    impl_->b_engram_rows.resize(n_ple);
    for (size_t i = 0; i < n_ple; ++i) impl_->b_engram_rows[i] = impl_->alloc_dev<float>(Tmax * ple_dim);

    size_t top_k_sz = (size_t)std::max(1, cfg.num_experts_per_tok);
    impl_->b_router_logits = impl_->alloc_dev<float>(Tmax * (size_t)std::max(1, cfg.n_routed_experts));
    impl_->b_topk_ids = impl_->alloc_dev<int32_t>(Tmax * top_k_sz);
    impl_->b_topk_w = impl_->alloc_dev<float>(Tmax * top_k_sz);
    if (impl_->is_exl3) {
        bool all_exl3_moe_f16 = true;
        bool all_exl3_moe_fp8 = true;
        {
            const char* env_fp8_moe = std::getenv("WARPGRID_EXL3_FP8_MOE");
            int dev = 0, cc_major = 0;
            if ((env_fp8_moe && env_fp8_moe[0] == '0') ||
                cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cc_major < 9) {
                all_exl3_moe_fp8 = false;
            }
        }
        for (const auto& lw : impl_->layers) {
            if (lw.ffn_gate_exps.is_exl3() && lw.ffn_up_exps.is_exl3()) {
                if (lw.ffn_gate_exps.exl3_bits != lw.ffn_up_exps.exl3_bits || lw.ffn_gate_exps.e_count > 512u) {
                    all_exl3_moe_f16 = false;
                    all_exl3_moe_fp8 = false;
                    break;
                }
                if (lw.ffn_gate_exps.exl3_bits > 8u || lw.ffn_gate_exps.is_exl3_mixed() || lw.ffn_up_exps.is_exl3_mixed()) {
                    all_exl3_moe_fp8 = false;
                }
            }
        }
        size_t ffn_gu_elems = std::max<size_t>(Tmax * Inter, 32u * top_k_sz * Inter * 8u);
        size_t ffn_act_elems = all_exl3_moe_f16
            ? ((Tmax * (top_k_sz + 1u) * Inter + 1u) / 2u)
            : (Tmax * (top_k_sz + 1u) * Inter);
        if (q_elems >= ffn_act_elems) {
            impl_->b_ffn_act = impl_->b_q;
        } else {
            impl_->b_ffn_act = impl_->alloc_dev<float>(ffn_act_elems);
        }
        if (all_exl3_moe_f16 && q_elems >= ffn_act_elems + 2u * ffn_gu_elems) {
            impl_->b_ffn_gate = impl_->b_q + ffn_act_elems;
            impl_->b_ffn_up = impl_->b_ffn_gate + ffn_gu_elems;
        } else {
            impl_->b_ffn_gate = impl_->alloc_dev<float>(ffn_gu_elems);
            impl_->b_ffn_up = impl_->alloc_dev<float>(ffn_gu_elems);
        }
        if (q_elems >= ffn_act_elems + Tmax * D) {
            impl_->b_sub_out = impl_->b_q + (q_elems - Tmax * D);
        } else {
            impl_->b_sub_out = impl_->alloc_dev<float>(Tmax * D);
        }
        size_t moe_xh_slots = std::max<size_t>(Tmax * top_k_sz, 32u * (top_k_sz + 1u));
        size_t moe_xh_elems = all_exl3_moe_fp8
            ? std::max<size_t>((moe_xh_slots * std::max(D, Inter) + 1u) / 2u, 256u * top_k_sz * std::max(D, Inter))
            : (all_exl3_moe_f16
                ? std::max<size_t>(moe_xh_slots * std::max(D, Inter), 2u * (top_k_sz + 1u) * std::max(D, Inter))
                : (2u * Tmax * (top_k_sz + 1u) * std::max(D, Inter)));
        size_t attn_only_elems = std::max<size_t>(q_elems, idx_q_elems);
        size_t idx_xh_need = idx_q_elems + (qr_elems + 1u) / 2u;
        size_t engram_xh_need = engram_kv_elems + (Tmax_engram * ple_dim + 1u) / 2u;
        size_t xh_elems = std::max<size_t>(
            moe_xh_elems,
            std::max<size_t>(attn_only_elems,
                             std::max<size_t>(std::max<size_t>(engram_xh_need, idx_xh_need),
                                              std::max<size_t>(Tmax * ple_dim, oa_elems))));
        impl_->b_exl3_xh = impl_->alloc_dev<float>(xh_elems);
        if (xh_elems >= attn_only_elems && xh_elems >= engram_xh_need && xh_elems >= idx_xh_need) {
            impl_->b_attn_out = impl_->b_exl3_xh;
            impl_->b_idx_q = impl_->b_exl3_xh + (xh_elems - idx_q_elems);
            impl_->b_engram_kv = impl_->b_exl3_xh + (xh_elems - engram_kv_elems);
        } else {
            impl_->b_attn_out = impl_->alloc_dev<float>(attn_out_elems);
            impl_->b_idx_q = impl_->b_attn_out;
            impl_->b_engram_kv = impl_->b_attn_out;
        }
        size_t shexp_inter = Inter;
        for (const auto& lw : impl_->layers) {
            if (lw.ffn_gate_shexp.rows > shexp_inter) shexp_inter = lw.ffn_gate_shexp.rows;
        }
        impl_->shexp_inter_cap = (uint32_t)shexp_inter;
        impl_->b_shexp_xh = impl_->alloc_dev<float>((size_t)Impl::kMaxShexpOverlapT * 2u * std::max(D, shexp_inter));
        impl_->b_mqa_split_out = impl_->alloc_dev<float>(4u * 32u * (size_t)impl_->local_heads * (size_t)cfg.head_dim);
        impl_->b_mqa_split_ml = impl_->alloc_dev<float>(4u * 32u * (size_t)impl_->local_heads * 2u);
        impl_->b_shexp_gate = impl_->alloc_dev<float>((size_t)Impl::kMaxShexpOverlapT * shexp_inter);
        impl_->b_shexp_up = impl_->alloc_dev<float>((size_t)Impl::kMaxShexpOverlapT * shexp_inter);
        impl_->b_shexp_act = impl_->alloc_dev<float>((size_t)Impl::kMaxShexpOverlapT * shexp_inter);
    } else {
        impl_->b_attn_out = impl_->alloc_dev<float>(attn_out_elems);
        impl_->b_sub_out = impl_->alloc_dev<float>(Tmax * D);
        impl_->b_idx_q = impl_->b_attn_out;
        impl_->b_engram_kv = impl_->b_attn_out;
        impl_->b_ffn_gate = impl_->alloc_dev<float>(Tmax * top_k_sz * Inter);
        impl_->b_ffn_up = impl_->alloc_dev<float>(Tmax * top_k_sz * Inter);
        impl_->b_ffn_act = impl_->alloc_dev<float>(Tmax * top_k_sz * Inter);
    }
    if (impl_->lm_head_tp || tp_size <= 1 || tp_rank == 0) {
        impl_->b_logits = impl_->alloc_dev<float>((size_t)cfg.vocab_size);
    }
    impl_->b_argmax = impl_->alloc_dev<int32_t>(32);
    if (tp_size <= 1 || tp_rank == 0) {
        impl_->b_batch_logits = impl_->alloc_dev<float>(32u * (size_t)cfg.vocab_size);
    }
    impl_->b_batch_slots = impl_->alloc_dev<int32_t>(48);
    impl_->b_batch_pos = impl_->alloc_dev<int32_t>(48);
    impl_->b_batch_row_active = impl_->alloc_dev<uint8_t>(32);
    impl_->b_commit_meta = impl_->alloc_dev<int32_t>(96);
    impl_->d_pos_slot = impl_->alloc_dev<int32_t>(3);
    impl_->d_embed_toks = impl_->alloc_dev<int32_t>(std::max<size_t>(32u, Tmax));
    impl_->d_verify_in = impl_->alloc_dev<int32_t>(32);
    impl_->d_verify_emitted = impl_->alloc_dev<int32_t>(16);
    impl_->d_tree_pos = impl_->alloc_dev<int32_t>(8);
    impl_->d_tree_mask = impl_->alloc_dev<uint8_t>(8);
    impl_->d_tree_parent = impl_->alloc_dev<int32_t>(8);
    cuda_check(cudaHostAlloc(&impl_->h_pos_slot_pin, 3 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc pos_slot");
    cuda_check(cudaHostAlloc(&impl_->h_embed_toks_pin, 32 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc embed_toks");
    cuda_check(cudaHostAlloc(&impl_->h_verify_in_pin, 32 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc verify_in");
    cuda_check(cudaHostAlloc(&impl_->h_verify_out_pin, 32 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc verify_out");
    cuda_check(cudaHostAlloc(&impl_->h_conf_probs_pin, 48 * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc conf_probs");
    cuda_check(cudaHostAlloc(&impl_->h_tree_pos_pin, 8 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc tree_pos");
    cuda_check(cudaHostAlloc(&impl_->h_tree_mask_pin, 8 * sizeof(uint8_t), cudaHostAllocDefault), "cudaHostAlloc tree_mask");
    impl_->d_sampled_sums = impl_->alloc_dev<SampledRowSummary>(32u);
    impl_->d_sampled_cands = impl_->alloc_dev<SampledCand>(32u * (size_t)kSampledVerifyMaxCand);
    impl_->d_topk_local = impl_->alloc_dev<DsparkTopKShardRow>((size_t)kDsparkSampledMaxDraft);
    impl_->d_topk_ag = impl_->alloc_dev<DsparkTopKShardRow>((size_t)std::max(2, tp_size) * (size_t)kDsparkSampledMaxDraft);
    impl_->d_draft_q = impl_->alloc_dev<DsparkDist>((size_t)kDsparkSampledMaxDraft);
    impl_->d_sampled_chain_res = impl_->alloc_dev<DsparkChainedSampledResult>(1u);
    cuda_check(cudaHostAlloc(&impl_->h_sampled_chain_res_pin, sizeof(DsparkChainedSampledResult), cudaHostAllocDefault), "cudaHostAlloc sampled_chain_res");
    cuda_check(cudaHostAlloc(&impl_->h_init_q_pin, (size_t)kDsparkSampledMaxDraft * sizeof(DsparkDist), cudaHostAllocDefault), "cudaHostAlloc init_q");
    if (impl_->lm_head_tp) {
        impl_->d_sampled_sums_ag = impl_->alloc_dev<SampledRowSummary>((size_t)tp_size * 32u);
        impl_->d_sampled_cands_ag = impl_->alloc_dev<SampledCand>((size_t)tp_size * 32u * (size_t)kSampledVerifyMaxCand);
    }
    if (tp_size <= 1 || tp_rank == 0) {
        cuda_check(cudaHostAlloc(&impl_->h_sampled_sums_pin, (size_t)tp_size * 32u * sizeof(SampledRowSummary), cudaHostAllocDefault), "cudaHostAlloc sampled_sums");
        cuda_check(cudaHostAlloc(&impl_->h_sampled_cands_pin, (size_t)tp_size * 32u * (size_t)kSampledVerifyMaxCand * sizeof(SampledCand), cudaHostAllocDefault), "cudaHostAlloc sampled_cands");
    }
    cuda_check(cudaHostAlloc(&impl_->h_tree_parent_pin, 8 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc tree_parent");
    cuda_check(cudaHostAlloc(&impl_->h_batch_slots_pin, 32 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc batch_slots");
    cuda_check(cudaHostAlloc(&impl_->h_batch_pos_pin, 32 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc batch_pos");
    cuda_check(cudaHostAlloc(&impl_->h_batch_row_active_pin, 32 * sizeof(uint8_t), cudaHostAllocDefault), "cudaHostAlloc batch_row_active");
    cuda_check(cudaHostAlloc(&impl_->h_commit_meta_pin, 96 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc commit_meta");
    cuda_check(cudaHostAlloc(&impl_->h_markov_pin, 64 * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc markov_pin");
    cuda_check(cudaHostAlloc(&impl_->h_hidden_pin, 32u * D * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc hidden_pin");
    impl_->b_comp_new_kv = impl_->alloc_dev<float>(32u * (size_t)cfg.head_dim);
    impl_->b_comp_new_ik = impl_->alloc_dev<float>(32u * (size_t)std::max(1, cfg.index_head_dim));
    impl_->b_dummy_bias = impl_->alloc_dev<float>((size_t)std::max(1, cfg.n_routed_experts));
    impl_->b_image_mask = impl_->alloc_dev<uint8_t>(Tmax);

    if (impl_->d_embed_bf16 == nullptr) {
        impl_->h_hidden.resize(Tmax * D);
    }
    if (tp_size <= 1 || tp_rank == 0) {
        impl_->h_engram_tmp.resize(Tmax * ple_dim);
        impl_->h_engram_tmp_async.resize(Tmax * ple_dim);
    }
    if (!impl_->h_hidden.empty() && cudaHostRegister(impl_->h_hidden.data(), impl_->h_hidden.size() * sizeof(float), cudaHostRegisterDefault) == cudaSuccess) {
        impl_->registered_shards.push_back(impl_->h_hidden.data());
    }
    if (!impl_->h_engram_tmp.empty() && cudaHostRegister(impl_->h_engram_tmp.data(), impl_->h_engram_tmp.size() * sizeof(float), cudaHostRegisterDefault) == cudaSuccess) {
        impl_->registered_shards.push_back(impl_->h_engram_tmp.data());
    }
    if (!impl_->h_engram_tmp_async.empty() && cudaHostRegister(impl_->h_engram_tmp_async.data(), impl_->h_engram_tmp_async.size() * sizeof(float), cudaHostRegisterDefault) == cudaSuccess) {
        impl_->registered_shards.push_back(impl_->h_engram_tmp_async.data());
    }

    impl_->alloc_cold_moe_runtime(cfg, Tmax, (size_t)max_slots, cold_moe, tp_rank);
    impl_->log_mem_stage("scratch", tp_rank, tp_size);

    uint8_t load_exl3_dspark = 0u;
    if (impl_->is_exl3) {
        if (tp_size <= 1 || tp_rank == 0) {
            if (loaded_from_rank_cache && dspark_path.empty() && draft_k > 0) {
                st_exl3.open_dir(model_path);
            }
            load_exl3_dspark = (dspark_path.empty() && draft_k > 0 && st_exl3.has("mtp.0.main_proj.trellis")) ? 1u : 0u;
            if (tp_size > 1) impl_->comm.ctrl.broadcast_bytes(&load_exl3_dspark, 1);
        } else {
            impl_->comm.ctrl.recv_bytes(&load_exl3_dspark, 1);
        }
    }
    bool ds_tp = (load_exl3_dspark == 1u && tp_size == 2 && impl_->attn_tp && impl_->shexp_tp && impl_->lm_head_tp);
    if (load_exl3_dspark == 1u && (ds_tp || tp_size <= 1 || tp_rank == 0)) {
        auto& ds = impl_->dspark;
        ds.num_layers = 3;
        ds.hidden_size = cfg.hidden_size;
        ds.n_heads = cfg.num_attention_heads;
        ds.tp_sharded = ds_tp;
        ds.local_heads = ds_tp ? (uint32_t)(ds.n_heads / tp_size) : (uint32_t)ds.n_heads;
        ds.head_dim = cfg.head_dim;
        ds.n_rot = cfg.n_rot;
        ds.q_lora_rank = cfg.q_lora_rank;
        ds.o_group_count = cfg.o_group_count;
        ds.o_lora_rank = cfg.o_lora_rank;
        ds.n_swa = cfg.sliding_window;
        ds.n_experts = 128;
        ds.top_k = 3;
        ds.hc_mult = cfg.hc_mult;
        ds.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters;
        ds.block_size = 5;
        ds.mask_token_id = 128799;
        ds.rms_norm_eps = cfg.rms_norm_eps;
        ds.hc_eps = cfg.hc_eps;
        ds.rope_freq_base = cfg.rope_freq_base;
        ds.route_scale = cfg.route_scale;
        ds.swiglu_clamp_exp = cfg.swiglu_clamp_exp;
        ds.swiglu_clamp_shexp = cfg.swiglu_clamp_shexp;
        ds.target_layers = {cfg.num_hidden_layers - 3, cfg.num_hidden_layers - 2, cfg.num_hidden_layers - 1};
        ds.layer_to_tap.assign((size_t)cfg.num_hidden_layers, -1);
        for (size_t i = 0; i < ds.target_layers.size(); ++i) ds.layer_to_tap[(size_t)ds.target_layers[i]] = (int)i;

        ds.fc = impl_->load_st_exl3(st_exl3, "mtp.0.main_proj", ds_tp);
        ds.enc_output_norm = impl_->load_st_f32(st_exl3, "mtp.0.main_norm.weight", ds_tp);
        ds.output_norm = impl_->load_st_f32(st_exl3, "mtp.2.norm.weight", ds_tp);
        if (tp_size <= 1 || tp_rank == 0) {
            const char* markov_w1_key = st_exl3.has("mtp.2.markov_head.embed.weight")
                ? "mtp.2.markov_head.embed.weight"
                : "mtp.2.markov_head.markov_w1.weight";
            const char* markov_w2_key = st_exl3.has("mtp.2.markov_head.head.weight")
                ? "mtp.2.markov_head.head.weight"
                : "mtp.2.markov_head.markov_w2.weight";
            ds.markov_w1 = impl_->load_st_bf16_raw(st_exl3, markov_w1_key);
            bool can_markov_tp = (impl_->lm_head_tp && tp_size == 2 &&
                                  (size_t)st_exl3.info(markov_w2_key).shape[0] == (size_t)impl_->lm_head_local_v * (size_t)tp_size);
            if (can_markov_tp) {
                ds.markov_w2 = impl_->load_st_bf16_row_sharded(st_exl3, markov_w2_key,
                                                               (uint32_t)tp_rank * impl_->lm_head_local_v, impl_->lm_head_local_v);
                ds.markov_tp = true;
            } else {
                ds.markov_w2 = impl_->load_st_bf16_raw(st_exl3, markov_w2_key);
            }
            ds.markov_rank = (int)ds.markov_w1.cols;
            if (st_exl3.has("mtp.2.confidence_head.proj.weight")) {
                const auto& cm = st_exl3.info("mtp.2.confidence_head.proj.weight");
                size_t expect_elems = (size_t)ds.hidden_size + (size_t)ds.markov_rank;
                if (cm.dtype == "F16" && cm.nbytes == expect_elems * sizeof(uint16_t)) {
                    std::vector<uint16_t> h_cw(expect_elems);
                    st_exl3.read_into("mtp.2.confidence_head.proj.weight", h_cw.data(), cm.nbytes);
                    ds.conf_w = impl_->alloc_dev<uint16_t>(expect_elems);
                    cuda_check(cudaMemcpy(ds.conf_w, h_cw.data(), cm.nbytes, cudaMemcpyHostToDevice), "dspark_conf_w");
                    ds.b_conf_probs = impl_->alloc_dev<float>(48);
                }
            }
        }
        ds.layers.resize((size_t)ds.num_layers);
        ds.kv_rings.resize((size_t)ds.num_layers);
        size_t ring_elems = (size_t)max_slots * (size_t)ds.n_swa * (size_t)ds.head_dim;
        for (int il = 0; il < ds.num_layers; ++il) {
            std::string p = "mtp." + std::to_string(il) + ".";
            auto& dl = ds.layers[(size_t)il];
            dl.attn_norm = impl_->load_st_f32(st_exl3, p + "attn_norm.weight", ds_tp);
            dl.attn_sinks = ds_tp ? impl_->load_st_f32_sharded(st_exl3, p + "attn.attn_sink")
                                  : impl_->load_st_f32(st_exl3, p + "attn.attn_sink", false);
            dl.wq_a = impl_->load_st_exl3(st_exl3, p + "attn.wq_a", ds_tp);
            dl.attn_q_a_norm = impl_->load_st_f32(st_exl3, p + "attn.q_norm.weight", ds_tp);
            dl.wq_b = ds_tp ? impl_->load_st_exl3_row_sharded(st_exl3, p + "attn.wq_b")
                            : impl_->load_st_exl3(st_exl3, p + "attn.wq_b", false);
            dl.wkv = impl_->load_st_exl3(st_exl3, p + "attn.wkv", ds_tp);
            dl.attn_kv_norm = impl_->load_st_f32(st_exl3, p + "attn.kv_norm.weight", ds_tp);
            dl.wo_a = impl_->load_st_exl3_groups(st_exl3, p + "attn.wo_a.slice.", "", (uint32_t)std::max(1, ds.o_group_count), ds_tp, ds_tp);
            dl.wo_b = ds_tp ? impl_->load_st_exl3_col_sharded(st_exl3, p + "attn.wo_b")
                            : impl_->load_st_exl3(st_exl3, p + "attn.wo_b", false);
            dl.hc_attn_fn = impl_->load_st_dense(st_exl3, p + "hc_attn_fn", ds_tp);
            dl.hc_attn_base = impl_->load_st_f32(st_exl3, p + "hc_attn_base", ds_tp);
            dl.hc_attn_scale = impl_->load_st_f32(st_exl3, p + "hc_attn_scale", ds_tp);
            dl.hc_ffn_fn = impl_->load_st_dense(st_exl3, p + "hc_ffn_fn", ds_tp);
            dl.hc_ffn_base = impl_->load_st_f32(st_exl3, p + "hc_ffn_base", ds_tp);
            dl.hc_ffn_scale = impl_->load_st_f32(st_exl3, p + "hc_ffn_scale", ds_tp);
            dl.ffn_norm = impl_->load_st_f32(st_exl3, p + "ffn_norm.weight", ds_tp);
            dl.router = impl_->load_st_dense(st_exl3, p + "ffn.gate.weight", ds_tp);
            dl.router_bias = impl_->load_st_f32(st_exl3, p + "ffn.gate.bias", ds_tp);
            if (ds_tp) {
                dl.ffn_gate_exps = impl_->load_st_exl3_groups_tp(st_exl3, p + "ffn.experts.", ".w1", (uint32_t)ds.n_experts, false);
                dl.ffn_up_exps = impl_->load_st_exl3_groups_tp(st_exl3, p + "ffn.experts.", ".w3", (uint32_t)ds.n_experts, false);
                dl.ffn_down_exps = impl_->load_st_exl3_groups_tp(st_exl3, p + "ffn.experts.", ".w2", (uint32_t)ds.n_experts, true);
                dl.ffn_gate_shexp = impl_->load_st_exl3_row_sharded(st_exl3, p + "ffn.shared_experts.w1");
                dl.ffn_up_shexp = impl_->load_st_exl3_row_sharded(st_exl3, p + "ffn.shared_experts.w3");
                dl.ffn_down_shexp = impl_->load_st_exl3_col_sharded(st_exl3, p + "ffn.shared_experts.w2");
            } else {
                dl.ffn_gate_exps = impl_->load_st_exl3_groups(st_exl3, p + "ffn.experts.", ".w1", (uint32_t)ds.n_experts, false, false);
                dl.ffn_up_exps = impl_->load_st_exl3_groups(st_exl3, p + "ffn.experts.", ".w3", (uint32_t)ds.n_experts, false, false);
                dl.ffn_down_exps = impl_->load_st_exl3_groups(st_exl3, p + "ffn.experts.", ".w2", (uint32_t)ds.n_experts, false, false);
                dl.ffn_gate_shexp = impl_->load_st_exl3(st_exl3, p + "ffn.shared_experts.w1", false);
                dl.ffn_up_shexp = impl_->load_st_exl3(st_exl3, p + "ffn.shared_experts.w3", false);
                dl.ffn_down_shexp = impl_->load_st_exl3(st_exl3, p + "ffn.shared_experts.w2", false);
            }
            ds.kv_rings[(size_t)il] = impl_->alloc_dev<float>(ring_elems);
        }
        if (tp_size <= 1 || tp_rank == 0) st_exl3.evict_all_pages();
        size_t max_blk = (size_t)std::max(8, ds.block_size + 1);
        ds.b_taps = impl_->alloc_dev<float>(std::max<size_t>(Tmax, 32u) * ds.target_layers.size() * D);
        ds.b_inp_g = impl_->alloc_dev<float>(Tmax * D);
        ds.b_precommit_kv = impl_->alloc_dev<float>((size_t)ds.num_layers * Impl::kPrecommitCap * (size_t)ds.head_dim);
        if (tp_size <= 1 || tp_rank == 0 || !impl_->lm_head_tp) {
            ds.b_logits_blk = impl_->alloc_dev<float>(max_blk * (size_t)cfg.vocab_size);
            ds.b_markov_logits = impl_->alloc_dev<float>((size_t)cfg.vocab_size);
        }
        ds.b_markov_toks = impl_->alloc_dev<int32_t>(std::max<size_t>((size_t)max_blk + 1u, 48u));
        ds.b_markov_argmax = impl_->alloc_dev<int32_t>(16u);
        ds.b_sib_probs = impl_->alloc_dev<float>(8u);
        const char* env_dq4 = std::getenv("WARPGRID_DRAFT_Q4");
        if (env_dq4 && env_dq4[0] == '1' &&
            impl_->lm_head.is_exl3() && !impl_->lm_head.exl3_n_major &&
            impl_->lm_head.exl3_bits > 8u &&
            (impl_->lm_head.rows & 127u) == 0u && (impl_->lm_head.cols & 127u) == 0u) {
            uint32_t lm_N = impl_->lm_head.rows;
            uint32_t lm_K = impl_->lm_head.cols;
            ds.draft_lm_q4 = impl_->alloc_dev<uint8_t>(((size_t)lm_N * (size_t)lm_K) >> 1);
            ds.draft_lm_sc = impl_->alloc_dev<uint16_t>((size_t)lm_N * (size_t)(lm_K >> 7));
            ds.b_draft_xh_i8 = impl_->alloc_dev<int32_t>(64u * (size_t)(lm_K >> 2));
            ds.b_draft_xh_sc = impl_->alloc_dev<float>(64u * (size_t)(lm_K >> 7));
            ds.b_draft_xh_sum = impl_->alloc_dev<int32_t>(64u * (size_t)(lm_K >> 7));
            cuda_exl3::launch_exl3_dequant_to_q4_128(
                impl_->lm_head.ptr, impl_->lm_head.exl3_bits,
                ds.draft_lm_q4, ds.draft_lm_sc, lm_N, lm_K, impl_->stream);
            cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_draft_lm_q4_quant");
        }
        if (draft_k > ds.block_size) draft_k = ds.block_size;
        ds.loaded = true;
        fprintf(stderr, "[warpgrid] Loaded built-in EXL3 DSpark CUDA rank=%d/%d: 3 layers (4-bit EXL3), E=128 (top-3), H=%u, swa=%d, block=%d, draft_k=%d, taps=3%s%s\n",
                tp_rank, tp_size, ds.local_heads, ds.n_swa, ds.block_size, draft_k,
                ds.tp_sharded ? ", tp=2" : "", ds.markov_tp ? ", markov_tp=2" : "");
    } else if ((tp_size <= 1 || tp_rank == 0) && !dspark_path.empty()) {
        auto& ds = impl_->dspark;
        ds.gguf.open(dspark_path, false);
        ds.num_layers = (int)ds.gguf.get_i64("dflash.block_count", 3);
        ds.hidden_size = (int)ds.gguf.get_i64("dflash.embedding_length", cfg.hidden_size);
        ds.n_heads = (int)ds.gguf.get_i64("dflash.attention.head_count", cfg.num_attention_heads);
        ds.local_heads = (uint32_t)ds.n_heads;
        ds.head_dim = (int)ds.gguf.get_i64("dflash.attention.key_length", cfg.head_dim);
        ds.n_rot = (int)ds.gguf.get_i64("dflash.rope.dimension_count", cfg.n_rot);
        ds.q_lora_rank = (int)ds.gguf.get_i64("dflash.attention.q_lora_rank", cfg.q_lora_rank);
        ds.o_group_count = (int)ds.gguf.get_i64("dflash.attention.output_group_count", cfg.o_group_count);
        ds.o_lora_rank = (int)ds.gguf.get_i64("dflash.attention.output_lora_rank", cfg.o_lora_rank);
        ds.n_swa = (int)ds.gguf.get_i64("dflash.attention.sliding_window", 128);
        ds.n_experts = (int)ds.gguf.get_i64("dflash.expert_count", 128);
        ds.top_k = (int)ds.gguf.get_i64("dflash.expert_used_count", 3);
        ds.hc_mult = (int)ds.gguf.get_i64("dflash.hyper_connection.count", cfg.hc_mult);
        ds.hc_sinkhorn_iters = (int)ds.gguf.get_i64("dflash.hyper_connection.sinkhorn_iterations", cfg.hc_sinkhorn_iters);
        ds.block_size = (int)ds.gguf.get_i64("dflash.block_size", 5);
        ds.mask_token_id = (int)ds.gguf.get_i64("tokenizer.ggml.mask_token_id", 128799);
        ds.rms_norm_eps = (float)ds.gguf.get_f64("dflash.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
        ds.hc_eps = (float)ds.gguf.get_f64("dflash.hyper_connection.epsilon", cfg.hc_eps);
        ds.rope_freq_base = (float)ds.gguf.get_f64("dflash.rope.freq_base", cfg.rope_freq_base);
        ds.route_scale = (float)ds.gguf.get_f64("dflash.expert_weights_scale", 1.5);
        if (ds.gguf.has_kv("dflash.swiglu_clamp_exp") && !ds.gguf.kv("dflash.swiglu_clamp_exp").f64_arr.empty()) {
            ds.swiglu_clamp_exp = (float)ds.gguf.kv("dflash.swiglu_clamp_exp").f64_arr[0];
        }
        if (ds.gguf.has_kv("dflash.swiglu_clamp_shexp") && !ds.gguf.kv("dflash.swiglu_clamp_shexp").f64_arr.empty()) {
            ds.swiglu_clamp_shexp = (float)ds.gguf.kv("dflash.swiglu_clamp_shexp").f64_arr[0];
        }
        if (ds.gguf.has_kv("dflash.target_layers")) {
            const auto& tv = ds.gguf.kv("dflash.target_layers");
            for (int64_t x : tv.i64_arr) ds.target_layers.push_back((int)x);
            for (uint64_t x : tv.u64_arr) ds.target_layers.push_back((int)x);
        }
        if (ds.target_layers.empty()) throw std::runtime_error("DSpark GGUF missing dflash.target_layers");
        ds.layer_to_tap.assign((size_t)cfg.num_hidden_layers, -1);
        for (size_t i = 0; i < ds.target_layers.size(); ++i) {
            int tl = ds.target_layers[i];
            if (tl < 0 || tl >= cfg.num_hidden_layers) throw std::runtime_error("DSpark target layer out of range");
            ds.layer_to_tap[(size_t)tl] = (int)i;
        }
        ds.fc = impl_->load_weight_required(ds.gguf, "fc.weight", 0, false);
        ds.enc_output_norm = impl_->load_f32_required(ds.gguf, "enc.output_norm.weight", false);
        ds.output_norm = impl_->load_f32_required(ds.gguf, "output_norm.weight", false);
        ds.markov_w1 = impl_->load_weight_required(ds.gguf, "markov_w1.weight", 0, false);
        ds.markov_w2 = impl_->load_weight_required(ds.gguf, "markov_w2.weight", 0, false);
        ds.markov_rank = (int)ds.markov_w1.cols;
        ds.layers.resize((size_t)ds.num_layers);
        ds.kv_rings.resize((size_t)ds.num_layers);
        size_t ring_elems = (size_t)max_slots * (size_t)ds.n_swa * (size_t)ds.head_dim;
        for (int il = 0; il < ds.num_layers; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            auto& dl = ds.layers[(size_t)il];
            dl.attn_norm = impl_->load_f32_required(ds.gguf, p + "attn_norm.weight", false);
            dl.attn_sinks = impl_->load_f32_required(ds.gguf, p + "attn_sinks.weight", false);
            dl.wq_a = impl_->load_weight_required(ds.gguf, p + "attn_q_a.weight", 0, false);
            dl.attn_q_a_norm = impl_->load_f32_required(ds.gguf, p + "attn_q_a_norm.weight", false);
            dl.wq_b = impl_->load_weight_required(ds.gguf, p + "attn_q_b.weight", 0, false);
            dl.wkv = impl_->load_weight_required(ds.gguf, p + "attn_kv.weight", 0, false);
            dl.attn_kv_norm = impl_->load_f32_required(ds.gguf, p + "attn_kv_a_norm.weight", false);
            dl.wo_a = impl_->load_weight_required(ds.gguf, p + "attn_output_a.weight", (uint32_t)std::max(1, ds.o_group_count), false);
            dl.wo_b = impl_->load_weight_required(ds.gguf, p + "attn_output_b.weight", 0, false);
            dl.hc_attn_fn = impl_->load_weight_required(ds.gguf, p + "hc_attn_fn.weight", 0, false);
            dl.hc_attn_base = impl_->load_f32_required(ds.gguf, p + "hc_attn_base.weight", false);
            dl.hc_attn_scale = impl_->load_f32_required(ds.gguf, p + "hc_attn_scale.weight", false);
            dl.hc_ffn_fn = impl_->load_weight_required(ds.gguf, p + "hc_ffn_fn.weight", 0, false);
            dl.hc_ffn_base = impl_->load_f32_required(ds.gguf, p + "hc_ffn_base.weight", false);
            dl.hc_ffn_scale = impl_->load_f32_required(ds.gguf, p + "hc_ffn_scale.weight", false);
            dl.ffn_norm = impl_->load_f32_required(ds.gguf, p + "ffn_norm.weight", false);
            dl.router = impl_->load_weight_required(ds.gguf, p + "ffn_gate_inp.weight", 0, false);
            dl.router_bias = impl_->load_f32_required(ds.gguf, p + "exp_probs_b.bias", false);
            dl.ffn_gate_exps = impl_->load_weight_required(ds.gguf, p + "ffn_gate_exps.weight", 0, false);
            dl.ffn_up_exps = impl_->load_weight_required(ds.gguf, p + "ffn_up_exps.weight", 0, false);
            dl.ffn_down_exps = impl_->load_weight_required(ds.gguf, p + "ffn_down_exps.weight", 0, false);
            dl.ffn_gate_shexp = impl_->load_weight_required(ds.gguf, p + "ffn_gate_shexp.weight", 0, false);
            dl.ffn_up_shexp = impl_->load_weight_required(ds.gguf, p + "ffn_up_shexp.weight", 0, false);
            dl.ffn_down_shexp = impl_->load_weight_required(ds.gguf, p + "ffn_down_shexp.weight", 0, false);
            ds.kv_rings[(size_t)il] = impl_->alloc_dev<float>(ring_elems);
        }
        size_t max_blk = (size_t)std::max(8, ds.block_size + 1);
        ds.b_taps = impl_->alloc_dev<float>(std::max<size_t>(Tmax, 32u) * ds.target_layers.size() * D);
        ds.b_inp_g = impl_->alloc_dev<float>(Tmax * D);
        ds.b_precommit_kv = impl_->alloc_dev<float>((size_t)ds.num_layers * Impl::kPrecommitCap * (size_t)ds.head_dim);
        ds.b_logits_blk = impl_->alloc_dev<float>(max_blk * (size_t)cfg.vocab_size);
        ds.b_markov_logits = impl_->alloc_dev<float>((size_t)cfg.vocab_size);
        ds.b_markov_toks = impl_->alloc_dev<int32_t>(std::max<size_t>((size_t)max_blk + 1u, 48u));
        ds.b_markov_argmax = impl_->alloc_dev<int32_t>(16u);
        ds.b_sib_probs = impl_->alloc_dev<float>(8u);
        if (draft_k <= 0) draft_k = ds.block_size;
        if (draft_k > ds.block_size) draft_k = ds.block_size;
        ds.loaded = true;
        fprintf(stderr, "[warpgrid] Loaded DeepSeek DSpark CUDA: %d layers, E=%d (top-%d), swa=%d, block=%d, draft_k=%d, taps=%zu\n",
                ds.num_layers, ds.n_experts, ds.top_k, ds.n_swa, ds.block_size, draft_k, ds.target_layers.size());
    }

    if (tp_size == 2 && impl_->lm_head_tp && impl_->is_exl3) {
        uint32_t mhdr[3] = {0, 0, 0};
        if (tp_rank == 0) {
            if (impl_->dspark.loaded && impl_->dspark.markov_tp) {
                mhdr[0] = 1u;
                mhdr[1] = impl_->lm_head_local_v;
                mhdr[2] = (uint32_t)impl_->dspark.markov_rank;
            }
            impl_->comm.ctrl.broadcast_bytes(mhdr, sizeof(mhdr));
            if (mhdr[0] == 1u) {
                size_t w1_elems = (size_t)cfg.vocab_size * (size_t)mhdr[2];
                std::vector<uint16_t> h_w1(w1_elems);
                cuda_check(cudaMemcpy(h_w1.data(), impl_->dspark.markov_w1.ptr, w1_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h_markov_w1");
                impl_->comm.ctrl.broadcast_bytes(h_w1.data(), w1_elems * sizeof(uint16_t));
                const char* markov_w2_key = st_exl3.has("mtp.2.markov_head.head.weight")
                    ? "mtp.2.markov_head.head.weight"
                    : "mtp.2.markov_head.markov_w2.weight";
                std::vector<uint16_t> h_w2 = impl_->read_st_bf16_slice(st_exl3, markov_w2_key, mhdr[1], mhdr[1]);
                impl_->comm.ctrl.broadcast_bytes(h_w2.data(), h_w2.size() * sizeof(uint16_t));
                st_exl3.evict_all_pages();
            }
        } else {
            impl_->comm.ctrl.recv_bytes(mhdr, sizeof(mhdr));
            if (mhdr[0] == 1u) {
                auto& ds = impl_->dspark;
                size_t w1_elems = (size_t)cfg.vocab_size * (size_t)mhdr[2];
                size_t w2_elems = (size_t)mhdr[1] * (size_t)mhdr[2];
                std::vector<uint16_t> h_w1(w1_elems), h_w2(w2_elems);
                impl_->comm.ctrl.recv_bytes(h_w1.data(), w1_elems * sizeof(uint16_t));
                impl_->comm.ctrl.recv_bytes(h_w2.data(), w2_elems * sizeof(uint16_t));
                uint16_t* d_w1 = impl_->alloc_dev<uint16_t>(w1_elems);
                uint16_t* d_w2 = impl_->alloc_dev<uint16_t>(w2_elems);
                cuda_check(cudaMemcpy(d_w1, h_w1.data(), w1_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d_markov_w1");
                cuda_check(cudaMemcpy(d_w2, h_w2.data(), w2_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d_markov_w2");
                ds.markov_w1.ptr = reinterpret_cast<const uint8_t*>(d_w1);
                ds.markov_w1.owned = true;
                ds.markov_w1.type = GgmlType::BF16;
                ds.markov_w1.rows = (uint32_t)cfg.vocab_size;
                ds.markov_w1.cols = mhdr[2];
                ds.markov_w2.ptr = reinterpret_cast<const uint8_t*>(d_w2);
                ds.markov_w2.owned = true;
                ds.markov_w2.type = GgmlType::BF16;
                ds.markov_w2.rows = mhdr[1];
                ds.markov_w2.cols = mhdr[2];
                ds.markov_rank = (int)mhdr[2];
                ds.markov_tp = true;
                if (!ds.b_markov_logits) ds.b_markov_logits = impl_->alloc_dev<float>((size_t)mhdr[1]);
                if (!ds.b_markov_toks) ds.b_markov_toks = impl_->alloc_dev<int32_t>(48);
                fprintf(stderr, "[warpgrid] Rank %d received TP=2 sharded DSpark Markov head (%u vocab rows, rank=%d)\n",
                        tp_rank, mhdr[1], ds.markov_rank);
            }
        }
    }

    if (impl_->dspark.loaded && impl_->dspark.markov_w2.ptr && impl_->dspark.markov_w2.type == GgmlType::BF16 &&
        impl_->dspark.markov_w2.rows > 0u && impl_->dspark.markov_w2.cols > 0u && (impl_->dspark.markov_w2.cols & 7u) == 0u) {
        size_t Vm = (size_t)impl_->dspark.markov_w2.rows;
        size_t Rm = (size_t)impl_->dspark.markov_w2.cols;
        impl_->dspark.markov_w2_i8 = impl_->alloc_dev<int8_t>(Vm * Rm);
        impl_->dspark.markov_w2_scale = impl_->alloc_dev<float>(Vm);
        cuda_gguf::launch_quantize_bf16_to_i8_rowwise(
            reinterpret_cast<const uint16_t*>(impl_->dspark.markov_w2.ptr),
            impl_->dspark.markov_w2_i8, impl_->dspark.markov_w2_scale,
            (uint32_t)Vm, (uint32_t)Rm, impl_->stream);
        cuda_check(cudaStreamSynchronize(impl_->stream), "quantize_markov_w2_i8");
    }

    if (!impl_->dspark.loaded) draft_k = 0;

    if (impl_->d_xfer_stage) {
        cudaFree(impl_->d_xfer_stage);
        impl_->d_xfer_stage = nullptr;
    }

    // Allocate optional 2nd cold-MoE staging bank and opt-in dynamic VRAM cold-expert cache
    // AFTER DSpark & temporary staging buffers settle.
    impl_->alloc_cold_moe_optional_bank(cfg, Tmax, tp_rank);
    impl_->alloc_cold_moe_dyn_cache(cfg, Tmax, cold_moe, tp_rank, tp_size);
    impl_->log_mem_stage("post_load", tp_rank, tp_size);

    // Compute deterministic 64-bit model fingerprint for persistent SSD slot spill compatibility.
    {
        Sha256Hasher sha;
        auto mix_u64 = [&](uint64_t v) { sha.update(&v, sizeof(v)); };
        auto mix_f32 = [&](float v) { sha.update(&v, sizeof(v)); };
        auto mix_file = [&](const std::string& p) {
            std::ifstream f(p, std::ios::binary);
            if (!f) { mix_u64(0u); return; }
            mix_u64(1u);
            char buf[65536];
            while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
                sha.update(buf, (size_t)f.gcount());
            }
        };
        sha.update(cfg.arch.data(), cfg.arch.size());
        mix_u64((uint64_t)cfg.num_hidden_layers);
        mix_u64((uint64_t)cfg.hidden_size);
        mix_u64((uint64_t)cfg.num_attention_heads);
        mix_u64((uint64_t)cfg.head_dim);
        mix_u64((uint64_t)cfg.sliding_window);
        mix_u64((uint64_t)cfg.index_head_dim);
        mix_u64((uint64_t)cfg.index_head_count);
        mix_u64((uint64_t)cfg.index_topk);
        mix_u64((uint64_t)cfg.n_rot);
        mix_u64((uint64_t)cfg.vocab_size);
        mix_u64((uint64_t)cfg.hc_mult);
        mix_u64((uint64_t)cfg.n_routed_experts);
        mix_u64((uint64_t)cfg.num_experts_per_tok);
        mix_u64((uint64_t)cfg.ple_ngram_size);
        mix_u64((uint64_t)cfg.ple_n_heads);
        mix_u64((uint64_t)cfg.ple_head_dim);
        mix_f32(cfg.rms_norm_eps);
        mix_f32(cfg.rope_freq_base);
        mix_u64((uint64_t)(impl_->is_exl3 ? 1u : 0u));
        mix_u64((uint64_t)(impl_->has_engram ? 1u : 0u));
        mix_u64((uint64_t)tp_size);
        mix_f32(router_top_p);
        mix_u64((uint64_t)router_min_k);
        mix_u64((uint64_t)impl_->kv_ring_cap);
        mix_u64((uint64_t)impl_->comp_raw_cap);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            mix_u64((uint64_t)cfg.compress_ratio_for(l));
            mix_u64((uint64_t)(l < (int)cfg.kv_src.size() ? cfg.kv_src[(size_t)l] : -1));
            mix_u64((uint64_t)(l < (int)cfg.topk_src.size() ? cfg.topk_src[(size_t)l] : -1));
        }
        auto mix_file_samples = [&](const std::string& p, size_t n_windows) {
            std::error_code f_ec;
            auto fsz = std::filesystem::file_size(p, f_ec);
            if (f_ec) { mix_u64(0u); return; }
            mix_u64((uint64_t)fsz);
            std::ifstream f(p, std::ios::binary);
            if (!f || fsz == 0) return;
            static constexpr size_t kWinBytes = 4096u;
            char buf[kWinBytes];
            if (fsz <= kWinBytes * n_windows) {
                while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
                    sha.update(buf, (size_t)f.gcount());
                }
                return;
            }
            for (size_t w = 0; w < n_windows; ++w) {
                uint64_t off = (n_windows > 1)
                    ? ((uint64_t)(fsz - kWinBytes) * (uint64_t)w) / (uint64_t)(n_windows - 1) : 0ULL;
                f.seekg((std::streamoff)off, std::ios::beg);
                f.read(buf, kWinBytes);
                if (f.gcount() > 0) sha.update(buf, (size_t)f.gcount());
            }
        };
        std::error_code ec;
        if (impl_->is_exl3 && std::filesystem::is_directory(model_path, ec)) {
            mix_file(model_path + "/config.json");
            mix_file(model_path + "/model.safetensors.index.json");
            mix_file(model_path + "/tokenizer.json");
            std::vector<std::string> shard_paths;
            for (const auto& de : std::filesystem::directory_iterator(model_path, ec)) {
                if (ec) break;
                if (de.path().extension() == ".safetensors") {
                    shard_paths.push_back(de.path().string());
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
            mix_u64((uint64_t)shard_paths.size());
            for (const auto& sp : shard_paths) {
                std::string bname = std::filesystem::path(sp).filename().string();
                sha.update(bname.data(), bname.size());
                mix_file_samples(sp, 4u);
            }
        } else {
            size_t n_sh = gguf.num_shards();
            mix_u64((uint64_t)n_sh);
            for (size_t i = 0; i < n_sh; ++i) {
                const std::string& sp = gguf.shard_path(i);
                std::string bname = std::filesystem::path(sp).filename().string();
                sha.update(bname.data(), bname.size());
                mix_file_samples(sp, 8u);
            }
            if (n_sh == 0) {
                std::string bname = std::filesystem::path(model_path).filename().string();
                sha.update(bname.data(), bname.size());
                mix_file_samples(model_path, 8u);
            }
        }
        if (impl_->has_engram) {
            mix_u64((uint64_t)cfg.ple_layers.size());
            if (!cfg.ple_layers.empty()) {
                sha.update(cfg.ple_layers.data(), cfg.ple_layers.size() * sizeof(int));
            }
            if (!cfg.ple_layer_multipliers.empty()) {
                sha.update(cfg.ple_layer_multipliers.data(), cfg.ple_layer_multipliers.size() * sizeof(uint64_t));
            }
            if (!cfg.ple_head_vocab_sizes.empty()) {
                sha.update(cfg.ple_head_vocab_sizes.data(), cfg.ple_head_vocab_sizes.size() * sizeof(uint32_t));
            }
            if (!cfg.ple_head_offsets.empty()) {
                sha.update(cfg.ple_head_offsets.data(), cfg.ple_head_offsets.size() * sizeof(uint32_t));
            }
            if (!cfg.engram_token_map.empty()) {
                sha.update(cfg.engram_token_map.data(), cfg.engram_token_map.size() * sizeof(int32_t));
            }
            if (!engram_path.empty()) {
                ec.clear();
                if (std::filesystem::is_directory(engram_path, ec)) {
                    mix_file(DeepSeekConfig::resolve_engram_meta_file(engram_path, model_path, "engram.json"));
                    mix_file(DeepSeekConfig::resolve_engram_meta_file(engram_path, model_path, "dsv41_token_map.json"));
                    std::vector<std::string> eshards;
                    for (const auto& de : std::filesystem::directory_iterator(engram_path, ec)) {
                        if (ec) break;
                        if (de.path().extension() == ".safetensors") {
                            eshards.push_back(de.path().string());
                        }
                    }
                    std::sort(eshards.begin(), eshards.end());
                    mix_u64((uint64_t)eshards.size());
                    for (const auto& sp : eshards) {
                        std::string bname = std::filesystem::path(sp).filename().string();
                        sha.update(bname.data(), bname.size());
                        mix_file_samples(sp, 4u);
                    }
                } else {
                    size_t n_esh = engram.is_open() ? engram.gguf().num_shards() : 0u;
                    mix_u64((uint64_t)n_esh);
                    for (size_t i = 0; i < n_esh; ++i) {
                        const std::string& sp = engram.gguf().shard_path(i);
                        std::string bname = std::filesystem::path(sp).filename().string();
                        sha.update(bname.data(), bname.size());
                        mix_file_samples(sp, 8u);
                    }
                    if (n_esh == 0) {
                        std::string bname = std::filesystem::path(engram_path).filename().string();
                        sha.update(bname.data(), bname.size());
                        mix_file_samples(engram_path, 8u);
                    }
                }
            }
        }
        impl_->model_fingerprint = sha.finalize_u64();
    }

    impl_->slot_vision.resize((size_t)max_slots);
    if (impl_->is_exl3 && cfg.has_vision && !disable_vision && (tp_size <= 1 || tp_rank == 0)) {
        if (!st_exl3.has("embed.weight")) st_exl3.open_dir(model_path);
        if (st_exl3.has("vision.patch_embed.proj.weight") && st_exl3.has("vision.norm.weight")) {
            auto& vis = impl_->vision;
            vis.num_layers = cfg.vision_num_hidden_layers;
            vis.hidden_size = cfg.vision_hidden_size;
            vis.num_heads = cfg.vision_num_attention_heads;
            vis.head_dim = vis.hidden_size / std::max(1, vis.num_heads);
            vis.inter_size = cfg.vision_intermediate_size;
            vis.patch_size = cfg.vision_patch_size;
            vis.downsample_ratio = cfg.vision_downsample_ratio;
            vis.rope_theta = cfg.vision_rope_theta;
            vis.text_hidden = cfg.hidden_size;

            auto ld_opt_f32 = [&](const std::string& name) -> float* {
                return st_exl3.has(name) ? impl_->load_st_f32(st_exl3, name, false) : nullptr;
            };
            auto ld_lin = [&](const std::string& prefix) -> CudaWeightBuf {
                if (st_exl3.has(prefix + ".trellis")) return impl_->load_st_exl3(st_exl3, prefix, false);
                return impl_->load_st_dense(st_exl3, prefix + ".weight", false);
            };

            vis.patch_embed_w = impl_->load_st_dense(st_exl3, "vision.patch_embed.proj.weight", false);
            vis.patch_embed_b = ld_opt_f32("vision.patch_embed.proj.bias");
            vis.blocks.resize((size_t)vis.num_layers);
            for (int i = 0; i < vis.num_layers; ++i) {
                std::string p = "vision.blocks." + std::to_string(i) + ".";
                auto& b = vis.blocks[(size_t)i];
                b.norm1_w = impl_->load_st_f32(st_exl3, p + "norm1.weight", false);
                if (st_exl3.has(p + "attn.q_proj.trellis") &&
                    st_exl3.has(p + "attn.k_proj.trellis") &&
                    st_exl3.has(p + "attn.v_proj.trellis")) {
                    b.split_qkv = true;
                    b.q_proj = impl_->load_st_exl3(st_exl3, p + "attn.q_proj", false);
                    b.k_proj = impl_->load_st_exl3(st_exl3, p + "attn.k_proj", false);
                    b.v_proj = impl_->load_st_exl3(st_exl3, p + "attn.v_proj", false);
                    b.q_bias = ld_opt_f32(p + "attn.q_proj.bias");
                    b.k_bias = ld_opt_f32(p + "attn.k_proj.bias");
                    b.v_bias = ld_opt_f32(p + "attn.v_proj.bias");
                } else {
                    b.split_qkv = false;
                    b.wqkv = ld_lin(p + "attn.wqkv");
                    b.wqkv_bias = ld_opt_f32(p + "attn.wqkv.bias");
                }
                b.wo = ld_lin(p + "attn.wo");
                b.wo_bias = ld_opt_f32(p + "attn.wo.bias");
                b.norm2_w = impl_->load_st_f32(st_exl3, p + "norm2.weight", false);
                if (st_exl3.has(p + "mlp.gate_proj.trellis") && st_exl3.has(p + "mlp.up_proj.trellis")) {
                    b.split_mlp = true;
                    b.gate_proj = impl_->load_st_exl3(st_exl3, p + "mlp.gate_proj", false);
                    b.up_proj = impl_->load_st_exl3(st_exl3, p + "mlp.up_proj", false);
                } else {
                    b.split_mlp = false;
                    b.w1 = ld_lin(p + "mlp.w1");
                }
                b.w2 = ld_lin(p + "mlp.w2");
            }
            vis.norm_w = impl_->load_st_f32(st_exl3, "vision.norm.weight", false);
            vis.aligner_w1 = ld_lin("aligner.w1");
            vis.aligner_b1 = ld_opt_f32("aligner.w1.bias");
            vis.aligner_w2 = ld_lin("aligner.w2");
            vis.aligner_b2 = ld_opt_f32("aligner.w2.bias");
            vis.image_start = impl_->load_st_f32(st_exl3, "image_start", false);
            vis.image_newline = impl_->load_st_f32(st_exl3, "image_newline", false);
            vis.image_end = impl_->load_st_f32(st_exl3, "image_end", false);
            vis.loaded = true;
            fprintf(stderr, "[warpgrid] Loaded DeepSeek-V4.1 Vision CUDA (%d layers, d=%d, %d heads, patch=%d, ds=%d, %s)\n",
                    vis.num_layers, vis.hidden_size, vis.num_heads, vis.patch_size, vis.downsample_ratio,
                    (!vis.blocks.empty() && vis.blocks[0].wo.is_exl3()) ? "EXL3" : "dense");
        }
    }
    {
        uint8_t load_vl_bias = 0u;
        if (tp_size <= 1 || tp_rank == 0) {
            load_vl_bias = (impl_->is_exl3 && cfg.has_vision && !disable_vision) ? 1u : 0u;
            if (tp_size > 1) impl_->comm.ctrl.broadcast_bytes(&load_vl_bias, sizeof(load_vl_bias));
        } else {
            impl_->comm.ctrl.recv_bytes(&load_vl_bias, sizeof(load_vl_bias));
        }
        if (load_vl_bias) {
            cfg.has_vision = true;
            if ((tp_size <= 1 || tp_rank == 0) && !st_exl3.has("embed.weight")) st_exl3.open_dir(model_path);
            int vl_bias_loaded = 0;
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                auto& lw = impl_->layers[(size_t)l];
                if (lw.router.ptr == nullptr) continue;
                std::string bname = "layers." + std::to_string(l) + ".ffn.gate.bias_vl";
                uint8_t has_vl = 0;
                if (tp_size <= 1 || tp_rank == 0) {
                    has_vl = st_exl3.has(bname) ? 1u : 0u;
                    if (tp_size > 1) impl_->comm.ctrl.broadcast_bytes(&has_vl, sizeof(has_vl));
                } else {
                    impl_->comm.ctrl.recv_bytes(&has_vl, sizeof(has_vl));
                }
                if (has_vl) {
                    lw.router_bias_vl = impl_->load_st_f32(st_exl3, bname, true);
                    ++vl_bias_loaded;
                }
            }
            if (vl_bias_loaded > 0 && (tp_size <= 1 || tp_rank == 0)) {
                fprintf(stderr, "[warpgrid] Loaded DeepSeek-V4.1 Vision MoE router bias_vl (%d layers)\n", vl_bias_loaded);
            }
        }
    }

    size_t free_after = 0, total_after = 0;
    cudaMemGetInfo(&free_after, &total_after);
    {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            impl_->gpu_name = (tp_size > 1)
                ? (std::to_string(tp_size) + "x " + prop.name)
                : std::string(prop.name);
            impl_->vram_total_mib = ((double)prop.totalGlobalMem * (double)std::max(1, tp_size)) / (1024.0 * 1024.0);
        } else if (total_after > 0) {
            impl_->vram_total_mib = ((double)total_after * (double)std::max(1, tp_size)) / (1024.0 * 1024.0);
        }
        impl_->model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    }
    impl_->comp_stop_layer = -1;
    {
        const char* env_es = std::getenv("WARPGRID_DS_EXACT_SUFFIX");
        impl_->exact_suffix_enabled = !(env_es && env_es[0] == '0');
        int max_kv_src = -1;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.compress_ratio_for(l) > 0 && (size_t)l < cfg.kv_src.size() && cfg.kv_src[(size_t)l] == l) {
                max_kv_src = l;
            }
        }
        bool ple_ok = true;
        for (int pl : cfg.ple_layers) {
            if (pl > max_kv_src) { ple_ok = false; break; }
        }
        if (max_kv_src > 0 && max_kv_src < cfg.num_hidden_layers && cfg.sliding_window > 0 && ple_ok) {
            impl_->comp_stop_layer = max_kv_src;
        }
    }
    fprintf(stderr, "[warpgrid] Loaded DeepSeek-V4.1 CUDA (%s) rank=%d/%d: %d layers, D=%d, H=%d, hc=%d, E=%d (local=%u..%u, top-%d), slots=%d, max_seq=%d, engram=%s, free_mem=%.1f/%.1fGiB\n",
            cfg.arch.c_str(), tp_rank, tp_size, cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads,
            cfg.hc_mult, cfg.n_routed_experts, impl_->ep_plan.e_start, impl_->ep_plan.e_start + impl_->ep_plan.e_count,
            cfg.num_experts_per_tok, max_slots, max_seq_len, impl_->has_engram ? "ON" : "OFF",
            (double)free_after / (1024.0 * 1024.0 * 1024.0), (double)total_after / (1024.0 * 1024.0 * 1024.0));
}

static std::atomic<int> g_ds_tp_worker_sig{0};
static void ds_tp_worker_signal_handler(int signo) {
    g_ds_tp_worker_sig.store(signo != 0 ? signo : SIGTERM, std::memory_order_relaxed);
}

void DeepSeekV41Model::run_tp_worker() {
    if (tp_size <= 1 || tp_rank == 0) return;
    g_ds_tp_worker_sig.store(0, std::memory_order_release);
    std::signal(SIGTERM, ds_tp_worker_signal_handler);
    std::signal(SIGINT, ds_tp_worker_signal_handler);
    fprintf(stderr, "[warpgrid-ds-ep] Worker rank %d entering step loop...\n", tp_rank);
    DsTpStepCmd cmd{};
    std::vector<int32_t> toks;
    while (true) {
        try {
            if (!impl_->comm.ctrl.recv_cmd(cmd, toks, &g_ds_tp_worker_sig)) {
                fprintf(stderr, "[warpgrid-ds-ep] Worker rank %d exiting cleanly (signal=%d or peer closed).\n",
                        tp_rank, g_ds_tp_worker_sig.load(std::memory_order_acquire));
                impl_->peer_disconnected = true;
                break;
            }
        } catch (const std::exception& e) {
            fprintf(stderr, "[warpgrid-ds-ep] Worker rank %d peer disconnected (%s), aborting RDMA and exiting cleanly.\n",
                    tp_rank, e.what());
            impl_->peer_disconnected = true;
            break;
        }
        if (impl_->worker_h2d_pending) {
            cuda_check(cudaEventSynchronize(impl_->ev_worker_h2d_done), "worker_h2d_sync");
            impl_->worker_h2d_pending = false;
        }
        if (cmd.op == DsTpOp::Shutdown) {
            fprintf(stderr, "[warpgrid-ds-ep] Worker rank %d received shutdown.\n", tp_rank);
            break;
        }
        if (cmd.op == DsTpOp::ResetCache) {
            impl_->reset_cache_local(cmd.slot_id, max_slots, max_seq_len, cfg.head_dim);
            impl_->clear_slot_vision_local(cmd.slot_id);
        } else if (cmd.op == DsTpOp::ClearSlotVision) {
            impl_->clear_slot_vision_local(cmd.slot_id);
        } else if (cmd.op == DsTpOp::PrepareSlotVision) {
            int n_toks = cmd.T;
            std::vector<uint16_t> h_embeds((size_t)n_toks * (size_t)cfg.hidden_size);
            if (n_toks > 0) {
                impl_->comm.ctrl.recv_bytes(h_embeds.data(), h_embeds.size() * sizeof(uint16_t));
                impl_->set_slot_vision_local(cmd.slot_id, toks.data(), h_embeds.data(), n_toks, cfg.hidden_size, false);
                cuda_check(cudaStreamSynchronize(impl_->stream), "tp_worker_vision_sync");
            } else {
                impl_->clear_slot_vision_local(cmd.slot_id);
            }
        } else if (cmd.op == DsTpOp::ResetDsparkCache) {
            impl_->reset_dspark_cache_local(cmd.slot_id, max_slots);
        } else if (cmd.op == DsTpOp::SetSlotBlockTable) {
            if (!toks.empty()) {
                impl_->set_slot_block_table_local(cmd.slot_id, toks.data(), (int)toks.size());
            }
        } else if (cmd.op == DsTpOp::SaveBoundarySnapshot) {
            impl_->save_boundary_snapshot_local(cmd.slot_id, cmd.T, cmd.start_pos, cfg);
        } else if (cmd.op == DsTpOp::RestoreBoundarySnapshot) {
            impl_->restore_boundary_snapshot_local(cmd.slot_id, cmd.T, cfg);
        } else if (cmd.op == DsTpOp::ImportSlotState) {
            uint64_t payload_sz = 0;
            impl_->comm.ctrl.recv_bytes(&payload_sz, sizeof(payload_sz));
            std::vector<uint8_t> buf((size_t)payload_sz);
            if (payload_sz > 0) {
                size_t kChunkBytes = std::min<size_t>(16u * 1024u * 1024u, impl_->b_q_bytes & ~size_t(3u));
                if (impl_->b_q != nullptr && kChunkBytes >= 4u) {
                    for (size_t off = 0; off < (size_t)payload_sz; off += kChunkBytes) {
                        size_t n = std::min<size_t>(kChunkBytes, (size_t)payload_sz - off);
                        impl_->comm.broadcast_f32(impl_->b_q, (n + 3u) / 4u, 0, impl_->stream);
                        cuda_check(cudaMemcpyAsync(buf.data() + off, impl_->b_q, n, cudaMemcpyDeviceToHost, impl_->stream), "import_slot_d2h");
                        cuda_check(cudaStreamSynchronize(impl_->stream), "import_slot_sync");
                    }
                } else {
                    impl_->comm.ctrl.recv_bytes(buf.data(), (size_t)payload_sz);
                }
            }
            if (!impl_->import_slot_state_local(cmd.slot_id, cmd.T, buf, max_slots, max_seq_len, cfg)) {
                fprintf(stderr, "[warpgrid-ds-ep] Worker rank %d failed to import slot %d state (len=%d, bytes=%llu)\n",
                        tp_rank, cmd.slot_id, cmd.T, (unsigned long long)payload_sz);
            }
        } else if (cmd.op == DsTpOp::ForwardGreedy || cmd.op == DsTpOp::ForwardLogits ||
                   cmd.op == DsTpOp::ForwardSkipLm || cmd.op == DsTpOp::ForwardVerify) {
            impl_->lm_head_mode = (cmd.op == DsTpOp::ForwardSkipLm) ? 1 : (cmd.op == DsTpOp::ForwardVerify ? 2 : 0);
            impl_->prefill_encoder_only = (cmd.encoder_only != 0);
            impl_->prefill_suffix_origin = cmd.suffix_origin;
            forward_and_greedy(toks.empty() ? nullptr : toks.data(), cmd.T, cmd.start_pos, cmd.slot_id);
            impl_->lm_head_mode = 0;
        } else if (cmd.op == DsTpOp::ForwardVerifyCommitDraft) {
            if (cmd.T > 0 && toks.size() >= (size_t)(cmd.T + 1)) {
                int next_B = toks[(size_t)cmd.T];
                if (toks.size() >= (size_t)(3 * cmd.T + 8)) {
                    DraftTreePlan tree{};
                    tree.total_rows = cmd.T;
                    tree.k_main = toks[(size_t)(cmd.T + 1)];
                    tree.sib_off[0] = toks[(size_t)(cmd.T + 2)];
                    tree.len_sib[0] = toks[(size_t)(cmd.T + 3)];
                    tree.sib_off[1] = toks[(size_t)(cmd.T + 4)];
                    tree.len_sib[1] = toks[(size_t)(cmd.T + 5)];
                    tree.sib_depth[0] = toks[(size_t)(cmd.T + 6)];
                    tree.sib_depth[1] = toks[(size_t)(cmd.T + 7)];
                    for (int i = 0; i < cmd.T; ++i) {
                        tree.tokens[i] = toks[(size_t)i];
                        tree.pos[i] = toks[(size_t)(cmd.T + 8 + i)];
                        tree.mask[i] = (uint8_t)toks[(size_t)(2 * cmd.T + 8 + i)];
                        int parent = -1;
                        for (int j = i - 1; j >= 0; --j) {
                            if ((tree.mask[i] >> j) & 1u) { parent = j; break; }
                        }
                        tree.parent_row[i] = parent;
                    }
                    forward_verify_tree_commit_draft(tree, cmd.start_pos, next_B, nullptr, nullptr, nullptr, nullptr, nullptr, cmd.slot_id);
                } else {
                    forward_verify_commit_draft(toks.data(), cmd.T, cmd.start_pos, next_B, nullptr, nullptr, nullptr, cmd.slot_id);
                }
            }
        } else if (cmd.op == DsTpOp::ForwardVerifyCommitDraftSampled) {
            if (cmd.T >= 2 && cmd.T <= kDsparkSampledMaxDraft && toks.size() >= (size_t)(cmd.T + 1)) {
                int next_B = toks[(size_t)cmd.T];
                bool has_init_q = (cmd.encoder_only != 0);
                if (has_init_q) {
                    impl_->comm.ctrl.recv_bytes(impl_->h_init_q_pin, (size_t)(cmd.T - 1) * sizeof(DsparkDist));
                }
                impl_->lm_head_mode = 2;
                impl_->chained_sampled_active = true;
                impl_->chained_draft_B = next_B;
                impl_->chained_sampled_temp = cmd.temp;
                impl_->chained_sampled_top_p = cmd.top_p;
                impl_->chained_sampled_top_k = cmd.top_k;
                impl_->chained_sampled_seed = cmd.step_seed;
                impl_->chained_sampled_has_init_q = has_init_q;
                impl_->chained_sampled_verify_out = nullptr;
                impl_->chained_sampled_next_drafts_out = nullptr;
                try {
                    forward_and_greedy(toks.data(), cmd.T, cmd.start_pos, cmd.slot_id);
                } catch (...) {
                    impl_->lm_head_mode = 0;
                    impl_->chained_sampled_active = false;
                    impl_->chained_draft_B = 0;
                    impl_->chained_sampled_has_init_q = false;
                    throw;
                }
                impl_->lm_head_mode = 0;
                impl_->chained_sampled_active = false;
                impl_->chained_draft_B = 0;
                impl_->chained_sampled_has_init_q = false;
            }
        } else if (cmd.op == DsTpOp::CompactTreeKv) {
            if (toks.size() >= 2u) {
                int dst_off = (toks.size() >= 3u) ? toks[2] : 1;
                compact_tree_kv_and_commit_dspark(cmd.slot_id, cmd.start_pos, toks[0], toks[1], dst_off);
            }
        } else if (cmd.op == DsTpOp::ForwardBatchDecode) {
            int B = cmd.T;
            const int32_t* slots_p = (toks.size() >= (size_t)(2 * B)) ? toks.data() : nullptr;
            const int32_t* pos_p = (toks.size() >= (size_t)(2 * B)) ? (toks.data() + B) : nullptr;
            const int32_t* tok_p = (toks.size() >= (size_t)(3 * B)) ? (toks.data() + 2 * B) : nullptr;
            impl_->batch_active_rows = (cmd.start_pos > 0 && cmd.start_pos < B) ? cmd.start_pos : 0;
            forward_batch_decode_greedy(tok_p, slots_p, pos_p, B, nullptr);
        } else if (cmd.op == DsTpOp::ForwardBatchVerifyCommitDraft) {
            int S = cmd.T;
            int next_L = cmd.start_pos;
            int total = cmd.slot_id;
            if (S >= 2 && S <= 8 && next_L >= 1 && total >= 2 && toks.size() >= (size_t)(3 * S + total)) {
                forward_batch_verify_ragged_commit_draft(
                    toks.data() + 3 * S, toks.data(), toks.data() + S, toks.data() + 2 * S,
                    S, next_L, nullptr, nullptr, nullptr);
            }
        } else if (cmd.op == DsTpOp::ForwardBatchPrefill) {
            int total_T = cmd.T;
            int n_reqs = cmd.start_pos;
            if (n_reqs >= 2 && n_reqs <= 16 && total_T > 0 && toks.size() >= (size_t)(3 * n_reqs + total_T)) {
                forward_batch_prefill_greedy(
                    toks.data() + 3 * n_reqs, toks.data(), toks.data() + n_reqs, toks.data() + 2 * n_reqs,
                    n_reqs, nullptr);
            }
        } else if (cmd.op == DsTpOp::LmHead) {
            if (impl_->lm_head_tp) {
                if (cmd.slot_id == 1) {
                    impl_->run_lm_head_argmax_tp((uint32_t)cmd.T, nullptr);
                } else if (cmd.slot_id == 2) {
                    impl_->run_lm_head_full_tp((uint32_t)cmd.T, (uint32_t)cfg.hidden_size, nullptr);
                } else if (cmd.slot_id == 3 && impl_->dspark.markov_tp && cmd.start_pos > 0) {
                    int S = cmd.start_pos;
                    int L = cmd.T / S;
                    impl_->run_dspark_markov_tp(S, L, (uint32_t)cfg.hidden_size, (uint32_t)cfg.vocab_size,
                                                toks.size() >= (size_t)S ? toks.data() : nullptr);
                } else if (cmd.slot_id == 4 && cmd.T > 0 && cmd.T <= 32) {
                    impl_->bcast_f32_fast(impl_->b_norm, (size_t)cmd.T * (size_t)cfg.hidden_size);
                    impl_->run_draft_lm_head_local((uint32_t)cmd.T, (uint32_t)cfg.hidden_size);
                }
                cuda_check(cudaStreamSynchronize(impl_->stream), "lm_head_worker_sync");
                impl_->check_rdma_ok();
            }
        } else if (cmd.op == DsTpOp::DsparkCommit) {
            int aux_off = (!toks.empty()) ? toks[0] : 0;
            commit_dspark_context(cmd.T, cmd.start_pos, cmd.slot_id, aux_off);
        } else if (cmd.op == DsTpOp::DsparkCommitBatch) {
            int B = cmd.T;
            if (B > 0 && toks.size() >= (size_t)(4 * B)) {
                commit_dspark_context_batch(toks.data(), toks.data() + B, toks.data() + 2 * B, toks.data() + 3 * B, B);
            }
        } else if (cmd.op == DsTpOp::DsparkDraft) {
            int32_t anchor_tok = (!toks.empty()) ? toks[0] : 0;
            bool sampled_only = (cmd.T < 0);
            int draft_n = sampled_only ? -cmd.T : cmd.T;
            impl_->dspark_sampled_logits_only = sampled_only;
            struct DsFlagReset { Impl* im; ~DsFlagReset() { im->dspark_sampled_logits_only = false; } } ds_rg{impl_.get()};
            draft_tokens_with_conf(anchor_tok, cmd.start_pos, draft_n, nullptr, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::DsparkDraftBatch) {
            int S = cmd.T;
            int L = cmd.start_pos;
            if (S > 0 && L > 0 && toks.size() >= (size_t)(3 * S)) {
                impl_->dspark_sampled_logits_only = (cmd.slot_id == 1);
                struct DsFlagReset { Impl* im; ~DsFlagReset() { im->dspark_sampled_logits_only = false; } } ds_rg{impl_.get()};
                draft_tokens_batch_with_conf(toks.data(), toks.data() + S, toks.data() + 2 * S, S, L, nullptr, nullptr);
            }
        } else if (cmd.op == DsTpOp::SampledExtract) {
            if (cmd.slot_id == 1) {
                SampledVerifyExtractArgs sargs{};
                impl_->comm.ctrl.recv_bytes(&sargs, sizeof(sargs));
                int S = cmd.T;
                int L = cmd.start_pos & 63;
                int step_i = cmd.start_pos >> 6;
                if (impl_->lm_head_tp && S > 0 && S <= 8 && L > 0 && toks.size() >= (size_t)S) {
                    impl_->extract_markov_sampled_shards_tp(S, L, step_i, toks.data(), cfg.vocab_size, sargs);
                }
            } else if (cmd.slot_id == 2) {
                if (impl_->lm_head_tp && cmd.T > 0 && cmd.T <= 8) {
                    impl_->gather_markov_biased_logits_tp(cmd.T, nullptr);
                }
            } else {
                SampledVerifyExtractArgs sargs{};
                impl_->comm.ctrl.recv_bytes(&sargs, sizeof(sargs));
                if (impl_->lm_head_tp && cmd.T > 0 && cmd.T <= 32) {
                    impl_->extract_sampled_shards(nullptr, cmd.T, cfg.vocab_size, sargs);
                }
            }
        } else if (cmd.op == DsTpOp::DsparkSyncTaps) {
            if (impl_->dspark.loaded && cmd.T > 0) {
                size_t tap_elems = (size_t)cmd.T * impl_->dspark.target_layers.size() * (size_t)cfg.hidden_size;
                impl_->comm.broadcast_f32(impl_->dspark.b_taps, tap_elems, 0, impl_->stream);
                cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_sync_taps_worker");
            }
        }
    }
}

void DeepSeekV41Model::reset_cache(int slot_id) {
    impl_->dspark_precommitted_T = 0;
    impl_->dspark_precommitted_pos = -1;
    impl_->dspark_precommitted_slot = -1;
    impl_->dspark_batch_precommitted_B = 0;
    impl_->dspark_cal.reset_slot(slot_id);
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ResetCache;
        cmd.slot_id = slot_id;
        impl_->comm.ctrl.broadcast_cmd(cmd);
    }
    impl_->reset_cache_local(slot_id, max_slots, max_seq_len, cfg.head_dim);
    impl_->clear_slot_vision_local(slot_id);
    if (slot_id >= 0 && slot_id < (int)impl_->h_slot_last_pos.size()) {
        impl_->h_slot_last_pos[(size_t)slot_id] = 0;
    }
}

void DeepSeekV41Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (!impl_ || !impl_->csa2_paged || !blocks || num_blocks <= 0) return;
    int n = std::min(num_blocks, impl_->csa2_max_blocks_per_slot);
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::SetSlotBlockTable;
        cmd.slot_id = slot_id;
        cmd.T = n;
        impl_->comm.ctrl.broadcast_cmd(cmd, blocks, (size_t)n);
    }
    impl_->set_slot_block_table_local(slot_id, blocks, n);
}

void DeepSeekV41Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (!impl_ || impl_->num_swa_snaps <= 0) return;
    int pos = (slot_id >= 0 && slot_id < (int)impl_->h_slot_last_pos.size())
        ? impl_->h_slot_last_pos[(size_t)slot_id] : 0;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::SaveBoundarySnapshot;
        cmd.slot_id = slot_id;
        cmd.T = snap_id;
        cmd.start_pos = pos;
        impl_->comm.ctrl.broadcast_cmd(cmd);
    }
    impl_->save_boundary_snapshot_local(slot_id, snap_id, pos, cfg);
}

void DeepSeekV41Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (!impl_ || impl_->num_swa_snaps <= 0) return;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::RestoreBoundarySnapshot;
        cmd.slot_id = slot_id;
        cmd.T = snap_id;
        impl_->comm.ctrl.broadcast_cmd(cmd);
    }
    impl_->restore_boundary_snapshot_local(slot_id, snap_id, cfg);
}

void DeepSeekV41Model::reset_dspark_cache(int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ResetDsparkCache;
        cmd.slot_id = slot_id;
        impl_->comm.ctrl.broadcast_cmd(cmd);
    }
    impl_->reset_dspark_cache_local(slot_id, max_slots);
}

bool DeepSeekV41Model::has_vision() const {
    return impl_ && impl_->vision.loaded;
}

DeepSeekVisionPreprocessSpec DeepSeekV41Model::vision_preprocess_spec() const {
    DeepSeekVisionPreprocessSpec spec{};
    spec.patch_size = cfg.vision_patch_size;
    spec.downsample_ratio = cfg.vision_downsample_ratio;
    spec.max_image_tokens = cfg.vision_max_image_tokens;
    spec.min_pixels = cfg.vision_min_pixels;
    spec.max_wh_ratio = cfg.vision_max_wh_ratio;
    return spec;
}

void DeepSeekV41Model::clear_slot_vision(int slot_id) {
    if (!impl_) return;
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ClearSlotVision;
        cmd.slot_id = slot_id;
        impl_->comm.ctrl.broadcast_cmd(cmd);
    }
    impl_->clear_slot_vision_local(slot_id);
}

void DeepSeekV41Model::prepare_slot_vision(
    int slot_id,
    const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id)
{
    if (!impl_ || !impl_->vision.loaded) {
        throw std::runtime_error("prepare_slot_vision: vision encoder not loaded");
    }
    if (slot_id < 0 || slot_id >= max_slots) {
        throw std::runtime_error("prepare_slot_vision: invalid slot_id");
    }
    if (images.empty()) {
        clear_slot_vision(slot_id);
        return;
    }

    int total_tokens = 0;
    for (const auto& img : images) total_tokens += img.num_tokens();
    std::vector<int32_t> positions;
    positions.reserve((size_t)total_tokens);
    for (size_t p = 0; p < prompt_ids.size(); ++p) {
        if (prompt_ids[p] == image_token_id) {
            positions.push_back((int32_t)p);
        }
    }
    if ((int)positions.size() != total_tokens) {
        throw std::runtime_error("prepare_slot_vision: image token count mismatch");
    }

    const int text_D = cfg.hidden_size;
    auto& sv = impl_->slot_vision[(size_t)slot_id];
    if (total_tokens > sv.cap_tokens) {
        sv.release();
        cuda_check(cudaMalloc(&sv.d_embeds_bf16, (size_t)total_tokens * (size_t)text_D * sizeof(uint16_t)), "slot_vision_embeds");
        cuda_check(cudaMalloc(&sv.d_positions, (size_t)total_tokens * sizeof(int32_t)), "slot_vision_pos");
        sv.cap_tokens = total_tokens;
    }
    sv.h_positions = positions;
    cuda_check(cudaMemcpyAsync(sv.d_positions, positions.data(), (size_t)total_tokens * sizeof(int32_t),
                               cudaMemcpyHostToDevice, impl_->stream), "slot_vision_pos_h2d");

    int tok_off = 0;
    for (const auto& img : images) {
        impl_->encode_vision_image(img, sv.d_embeds_bf16 + (size_t)tok_off * (size_t)text_D);
        tok_off += img.num_tokens();
    }
    sv.n_tokens = total_tokens;

    if (tp_size > 1 && tp_rank == 0) {
        std::vector<uint16_t> h_embeds((size_t)total_tokens * (size_t)text_D);
        cuda_check(cudaMemcpy(h_embeds.data(), sv.d_embeds_bf16,
                              h_embeds.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "slot_vision_d2h");
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::PrepareSlotVision;
        cmd.slot_id = slot_id;
        cmd.T = total_tokens;
        impl_->comm.ctrl.broadcast_cmd(cmd, positions.data(), total_tokens);
        impl_->comm.ctrl.broadcast_bytes(h_embeds.data(), h_embeds.size() * sizeof(uint16_t));
    }
}

ModelBackend::SlotPrefixCacheInfo DeepSeekV41Model::slot_prefix_cache_info() const {
    SlotPrefixCacheInfo info{};
    info.enabled = (num_snapshots == 0 && impl_->kv_ring_cap > 0);
    info.kv_ring_cap = (int)impl_->kv_ring_cap;
    info.sliding_window = cfg.sliding_window;
    int align = 1;
    auto gcd_int = [](int a, int b) {
        while (b != 0) { int t = a % b; a = b; b = t; }
        return a > 0 ? a : 1;
    };
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        int r = cfg.compress_ratio_for(l);
        if (r > 1) align = (align / gcd_int(align, r)) * r;
    }
    info.comp_ratio_align = align;
    info.dspark_swa = (impl_->dspark.loaded && impl_->dspark.n_swa > 0) ? impl_->dspark.n_swa : 0;
    return info;
}

bool DeepSeekV41Model::supports_slot_state_spill() const {
    return impl_->kv_ring_cap > 0 && !impl_->kv_caches.empty() && cfg.num_hidden_layers > 0;
}

uint64_t DeepSeekV41Model::slot_state_fingerprint() const {
    return impl_->model_fingerprint;
}

void DeepSeekV41Model::fill_cold_moe_metrics(ColdMoeMetrics& cm) const {
    cm.available = true;
    cm.active = impl_ && impl_->cold_moe_plan.active();
    if (cm.active) {
        cm.vram_hits = impl_->cold_moe_dyn_vram_hits;
        cm.pcie_streams = impl_->cold_moe_expert_fetches;
        cm.total_expert_calls = impl_->cold_moe_dyn_vram_hits + impl_->cold_moe_expert_fetches;
        cm.vram_promotions = impl_->cold_moe_vram_promotions;
        cm.lfu_decays = impl_->cold_vram_cache.stats().decays;
        cm.nvme_bytes_read = impl_->cold_moe_read_bytes;
        cm.graph_replays = impl_->cold_moe_graph_replays;
        cm.graph_replays_suppressed = impl_->cold_moe_replays_suppressed;
        cm.graph_segments_resumed = impl_->cold_moe_graph_segments_resumed;
        cm.graph_replay_layers = impl_->cold_moe_graph_replay_layers;
    }
}

void DeepSeekV41Model::fill_cache_storage_metrics(CacheStorageMetrics& cs) const {
    if (!impl_) return;
    cs = impl_->cached_cache_storage_metrics;
}

RuntimeProfile DeepSeekV41Model::runtime_profile() const {
    RuntimeProfile rp{};
    const bool is_fp8 = (cfg.head_dim == 512);
    rp.kv_format = is_fp8 ? "FP8-SWA+CSA2" : "F16-SWA+CSA2";
    const size_t kv_row_bytes = is_fp8
        ? ((size_t)cfg.head_dim * sizeof(uint8_t) + 8u * sizeof(float))
        : ((size_t)cfg.head_dim * sizeof(uint16_t));

    // Context-scaling KV bytes/token (CSA2 compressed KV + indexer keys) and total allocated KV footprint.
    double bytes_per_tok = 0.0;
    size_t kv_total_bytes = (size_t)cfg.num_hidden_layers * impl_->kv_ring_cap * kv_row_bytes * (size_t)std::max(1, max_slots);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        int ratio = cfg.compress_ratio_for(l);
        if (ratio > 0 && l < (int)cfg.kv_src.size() && cfg.kv_src[(size_t)l] == l) {
            size_t block_bytes = kv_row_bytes + (size_t)cfg.index_head_dim * sizeof(uint16_t);
            bytes_per_tok += (double)block_bytes / (double)ratio;
            kv_total_bytes += impl_->comp_raw_cap * (size_t)cfg.head_dim * sizeof(float) * (ratio > 1 ? 2u : 1u) * (size_t)std::max(1, max_slots);
            size_t comp_rows = impl_->csa2_paged
                ? ((size_t)impl_->csa2_pool_blocks * csa2_entries_per_block(ratio))
                : ((size_t)std::max(1, max_slots) * ((size_t)(max_seq_len / ratio) + 16u));
            kv_total_bytes += comp_rows * block_bytes;
        }
    }
    if (bytes_per_tok <= 0.0) {
        bytes_per_tok = (double)((size_t)cfg.num_hidden_layers * kv_row_bytes);
    }
    double bf16_baseline_bpt = (double)((size_t)cfg.num_hidden_layers * (size_t)cfg.head_dim * sizeof(uint16_t));
    rp.kv_bytes_per_token = bytes_per_tok;
    rp.kv_compression_ratio = (bytes_per_tok > 0.0) ? (bf16_baseline_bpt / bytes_per_tok) : 1.0;
    rp.kv_total_mib = (double)kv_total_bytes / (1024.0 * 1024.0);
    rp.weight_format = impl_->is_exl3
        ? (tp_size > 1 ? ("EXL3 (TP=" + std::to_string(tp_size) + ")") : "EXL3")
        : (tp_size > 1 ? ("GGUF (TP=" + std::to_string(tp_size) + ")") : "GGUF");
    rp.model_load_s = impl_->model_load_s;
    rp.gpu_name = impl_->gpu_name;
    rp.vram_total_mib = impl_->vram_total_mib;
    rp.total_experts = cfg.n_routed_experts;
    rp.cpu_threads = (int)std::thread::hardware_concurrency();
#if defined(__aarch64__) || defined(_M_ARM64)
    rp.cpu_isa = "NEON";
#elif defined(__AVX2__)
    rp.cpu_isa = "AVX2";
#endif
    return rp;
}

bool DeepSeekV41Model::export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) {
    if (!supports_slot_state_spill()) return false;
    if (slot_id < 0 || slot_id >= max_slots || valid_len <= 0 || valid_len > max_seq_len) return false;
    auto layout = impl_->build_slot_state_layout(max_slots, max_seq_len, cfg, slot_id);
    auto views = impl_->build_slot_layer_views(cfg);
    static const std::vector<int32_t> kEmptyHist;
    const auto& hist = ((size_t)slot_id < impl_->slot_tok_history.size())
        ? impl_->slot_tok_history[(size_t)slot_id] : kEmptyHist;
    return ds_export_slot_state_cuda(layout, views, hist, slot_id, valid_len, out, impl_->stream);
}

bool DeepSeekV41Model::import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) {
    if (!supports_slot_state_spill()) return false;
    if (slot_id < 0 || slot_id >= max_slots || valid_len <= 0 || valid_len > max_seq_len) return false;
    auto layout = impl_->build_slot_state_layout(max_slots, max_seq_len, cfg, slot_id);
    auto views = impl_->build_slot_layer_views(cfg);
    if (!ds_validate_slot_state(layout, views, valid_len, in)) return false;

    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ImportSlotState;
        cmd.T = valid_len;
        cmd.slot_id = slot_id;
        impl_->comm.ctrl.broadcast_cmd(cmd);
        uint64_t payload_sz = (uint64_t)in.size();
        impl_->comm.ctrl.broadcast_bytes(&payload_sz, sizeof(payload_sz));
        if (payload_sz > 0) {
            size_t kChunkBytes = std::min<size_t>(16u * 1024u * 1024u, impl_->b_q_bytes & ~size_t(3u));
            if (impl_->b_q != nullptr && kChunkBytes >= 4u) {
                for (size_t off = 0; off < (size_t)payload_sz; off += kChunkBytes) {
                    size_t n = std::min<size_t>(kChunkBytes, (size_t)payload_sz - off);
                    cuda_check(cudaMemcpyAsync(impl_->b_q, in.data() + off, n, cudaMemcpyHostToDevice, impl_->stream), "import_slot_h2d");
                    impl_->comm.broadcast_f32(impl_->b_q, (n + 3u) / 4u, 0, impl_->stream);
                    cuda_check(cudaStreamSynchronize(impl_->stream), "import_slot_sync");
                }
            } else {
                impl_->comm.ctrl.broadcast_bytes(in.data(), (size_t)payload_sz);
            }
        }
    }
    return impl_->import_slot_state_local(slot_id, valid_len, in, max_slots, max_seq_len, cfg);
}

int DeepSeekV41Model::exact_decoder_suffix_min_rows() const {
    if (!impl_ || !impl_->exact_suffix_enabled || impl_->comp_stop_layer <= 0 || cfg.sliding_window <= 0) return 0;
    int n_dec = cfg.num_hidden_layers - impl_->comp_stop_layer;
    if (n_dec <= 0) return 0;
    return cfg.sliding_window + n_dec * (cfg.sliding_window - 1);
}

void DeepSeekV41Model::set_prefill_decoder_suffix(bool encoder_only, int suffix_origin) {
    if (!impl_) return;
    impl_->prefill_encoder_only = encoder_only;
    impl_->prefill_suffix_origin = std::max(0, suffix_origin);
}

void DeepSeekV41Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    forward_and_greedy(h_tokens, T, start_pos, slot_id);
    if (tp_size <= 1 || tp_rank == 0) {
        h_logits.resize((size_t)cfg.vocab_size);
        cuda_check(cudaMemcpy(h_logits.data(), impl_->b_logits, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost), "copy_logits");
    }
}

int32_t DeepSeekV41Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    const bool req_encoder_only = impl_->prefill_encoder_only;
    const int req_suffix_origin = impl_->prefill_suffix_origin;
    impl_->prefill_encoder_only = false;
    impl_->prefill_suffix_origin = 0;
    impl_->dspark_precommitted_T = 0;
    impl_->dspark_precommitted_pos = -1;
    impl_->dspark_precommitted_slot = -1;
    impl_->dspark_batch_precommitted_B = 0;
    if (T <= 0 || T > max_batch_tokens) throw std::runtime_error("Invalid token batch size T");
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("Invalid slot_id");
    const auto& bp = impl_->batch_prefill;
    const bool encoder_only = (!bp.active && req_encoder_only && impl_->exact_suffix_enabled &&
                               impl_->comp_stop_layer > 0 && T > 8);
    const int suffix_origin = (!bp.active && !encoder_only && req_suffix_origin > 0 && T > 8)
        ? req_suffix_origin : 0;
    if (!bp.active && (start_pos < 0 || start_pos + T > max_seq_len)) throw std::runtime_error("Sequence length exceeds max_seq_len");
    if (!bp.active && slot_id >= 0 && slot_id < (int)impl_->h_slot_last_pos.size()) {
        impl_->h_slot_last_pos[(size_t)slot_id] = start_pos + T;
    } else if (bp.active) {
        for (int r = 0; r < bp.n_reqs; ++r) {
            if (bp.slots[r] >= 0 && bp.slots[r] < (int)impl_->h_slot_last_pos.size()) {
                impl_->h_slot_last_pos[(size_t)bp.slots[r]] = bp.pos[r] + bp.lens[r];
            }
        }
    }
    if (tp_size > 1 && tp_rank > 0 && impl_->worker_h2d_pending) {
        cuda_check(cudaEventSynchronize(impl_->ev_worker_h2d_done), "worker_h2d_sync");
        impl_->worker_h2d_pending = false;
    }
    if (tp_size > 1 && tp_rank == 0 && !bp.active) {
        DsTpStepCmd cmd{};
        if (impl_->lm_head_mode == 2 && impl_->chained_sampled_active) {
            cmd.op = DsTpOp::ForwardVerifyCommitDraftSampled;
            cmd.T = T;
            cmd.start_pos = start_pos;
            cmd.slot_id = slot_id;
            cmd.step_seed = impl_->chained_sampled_seed;
            cmd.temp = impl_->chained_sampled_temp;
            cmd.top_p = impl_->chained_sampled_top_p;
            cmd.top_k = impl_->chained_sampled_top_k;
            cmd.encoder_only = impl_->chained_sampled_has_init_q ? 1 : 0;
            int32_t payload[16];
            for (int i = 0; i < T; ++i) payload[i] = h_tokens[i];
            payload[T] = impl_->chained_draft_B;
            impl_->comm.ctrl.broadcast_cmd(cmd, payload, T + 1);
            if (impl_->chained_sampled_has_init_q && T > 1) {
                impl_->comm.ctrl.broadcast_bytes(impl_->h_init_q_pin, (size_t)(T - 1) * sizeof(DsparkDist));
            }
        } else if (impl_->lm_head_mode == 2 && impl_->chained_draft_B > 0) {
            cmd.op = DsTpOp::ForwardVerifyCommitDraft;
            cmd.T = T;
            cmd.start_pos = start_pos;
            cmd.slot_id = slot_id;
            int32_t payload[40];
            for (int i = 0; i < T; ++i) payload[i] = h_tokens[i];
            payload[T] = impl_->chained_draft_B;
            if (impl_->active_tree) {
                payload[T + 1] = impl_->active_tree_k_main;
                payload[T + 2] = impl_->active_tree_sib_off[0];
                payload[T + 3] = impl_->active_tree_sib_len[0];
                payload[T + 4] = impl_->active_tree_sib_off[1];
                payload[T + 5] = impl_->active_tree_sib_len[1];
                payload[T + 6] = impl_->active_tree_sib_depth[0];
                payload[T + 7] = impl_->active_tree_sib_depth[1];
                for (int i = 0; i < T; ++i) payload[T + 8 + i] = impl_->active_tree_pos[i];
                for (int i = 0; i < T; ++i) payload[2 * T + 8 + i] = (int32_t)impl_->active_tree_mask[i];
                impl_->comm.ctrl.broadcast_cmd(cmd, payload, 3 * T + 8);
            } else {
                impl_->comm.ctrl.broadcast_cmd(cmd, payload, T + 1);
            }
        } else {
            cmd.op = (impl_->lm_head_mode == 1) ? DsTpOp::ForwardSkipLm
                   : (impl_->lm_head_mode == 2 ? DsTpOp::ForwardVerify : DsTpOp::ForwardGreedy);
            cmd.T = T;
            cmd.start_pos = start_pos;
            cmd.slot_id = slot_id;
            cmd.encoder_only = encoder_only ? 1 : 0;
            cmd.suffix_origin = suffix_origin;
            impl_->comm.ctrl.broadcast_cmd(cmd, h_tokens, T);
        }
    }

    size_t D = (size_t)cfg.hidden_size;
    uint32_t hc = (uint32_t)std::max(1, cfg.hc_mult);

    bool engram_overlap = (!bp.active && impl_->is_exl3 && impl_->has_engram && cfg.ple_layers.size() == 2 &&
                           T >= 1 && T <= 8 && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0 &&
                           cfg.ple_layers[0] > 0 && cfg.ple_layers[1] > cfg.ple_layers[0] &&
                           cfg.ple_layers[1] < cfg.num_hidden_layers);
    bool async_engram_l1 = (impl_->is_exl3 && impl_->has_engram && cfg.ple_layers.size() == 2 &&
                            T > 8 && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0);
    bool async_engram_l0 = (async_engram_l1 && cfg.ple_layers[0] > 0 &&
                            cfg.ple_layers[1] > cfg.ple_layers[0]);
    struct PrefetchGuard {
        EngramTable& e;
        ~PrefetchGuard() { try { e.wait_prefetch(); } catch (...) {} }
    } prefetch_guard{engram};

    auto zero_engram_image_rows = [&](float* h_buf, size_t ple_dim_arg) {
        if (!cfg.has_vision || bp.active || !h_tokens) return;
        const auto& sv = impl_->slot_vision[(size_t)slot_id];
        if (sv.n_tokens <= 0) return;
        for (int t = 0; t < T; ++t) {
            if (h_tokens[t] == cfg.image_token_id) {
                std::memset(h_buf + (size_t)t * ple_dim_arg, 0, ple_dim_arg * sizeof(float));
            }
        }
    };
    const bool chunk_has_img = (!bp.active && cfg.has_vision)
        ? impl_->prepare_chunk_image_mask(slot_id, start_pos, T)
        : false;
    auto deliver_engram_layer = [&](int e_idx) {
        size_t ple_dim = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
        if (tp_size <= 1 || tp_rank == 0) {
            const auto& hist = impl_->slot_tok_history[(size_t)slot_id];
            std::vector<int32_t> row_ids((size_t)cfg.ple_n_heads, 0);
            std::vector<uint64_t> all_rows((size_t)T * (size_t)cfg.ple_n_heads, 0);
            for (int t = 0; t < T; ++t) {
                if (impl_->active_tree) {
                    int32_t branch_toks[8];
                    int b_len = 0;
                    int cur = t;
                    while (cur >= 0 && b_len < 8) {
                        branch_toks[b_len++] = h_tokens[cur];
                        cur = impl_->active_tree_parent[cur];
                    }
                    std::vector<int32_t> tmp_hist;
                    int base_keep = std::max(0, start_pos - 4);
                    tmp_hist.reserve((size_t)(start_pos - base_keep + b_len));
                    for (int p = base_keep; p < start_pos; ++p) {
                        tmp_hist.push_back((p < (int)hist.size()) ? hist[(size_t)p] : 0);
                    }
                    for (int j = b_len - 1; j >= 0; --j) tmp_hist.push_back(branch_toks[j]);
                    cfg.engram_hash_token(e_idx, tmp_hist, (int)tmp_hist.size() - 1, row_ids.data());
                } else {
                    cfg.engram_hash_token(e_idx, hist, start_pos + t, row_ids.data());
                }
                for (int h = 0; h < cfg.ple_n_heads; ++h) {
                    all_rows[(size_t)t * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)row_ids[(size_t)h];
                }
            }
            float* h_buf = (e_idx == 1) ? impl_->h_engram_tmp_async.data() : impl_->h_engram_tmp.data();
            if (engram.is_open()) {
                engram.lookup_layer_rows_parallel(cfg.ple_layers[(size_t)e_idx], all_rows.data(), all_rows.size(),
                                                  h_buf, (size_t)cfg.ple_head_dim);
            } else {
                const auto& pti = gguf.tensor("per_layer_token_embd.weight");
                size_t pstride = ggml_row_nbytes(pti.type, pti.dims[0]);
                const uint8_t* pbase = gguf.tensor_data("per_layer_token_embd.weight");
                for (size_t i = 0; i < all_rows.size(); ++i) {
                    float* dst = h_buf + i * (size_t)cfg.ple_head_dim;
                    dequant_row_fp32(pti.type, pbase + (size_t)all_rows[i] * pstride, dst, (size_t)cfg.ple_head_dim);
                }
            }
            zero_engram_image_rows(h_buf, ple_dim);
            cudaMemcpyAsync(impl_->b_engram_rows[(size_t)e_idx], h_buf,
                            (size_t)T * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
        }
        if (tp_size > 1) {
            impl_->bcast_f32_fast(impl_->b_engram_rows[(size_t)e_idx], (size_t)T * ple_dim);
        }
    };

    if (tp_size <= 1 || tp_rank == 0) {
        if (bp.active) {
            for (int r = 0; r < bp.n_reqs; ++r) {
                auto& hist = impl_->slot_tok_history[(size_t)bp.slots[r]];
                if ((int)hist.size() < bp.pos[r] + bp.lens[r]) hist.resize((size_t)(bp.pos[r] + bp.lens[r]), 0);
                for (int t = 0; t < bp.lens[r]; ++t) hist[(size_t)(bp.pos[r] + t)] = h_tokens[bp.offs[r] + t];
            }
        } else {
            auto& hist = impl_->slot_tok_history[(size_t)slot_id];
            if ((int)hist.size() < start_pos + T) hist.resize((size_t)(start_pos + T), 0);
            for (int t = 0; t < T; ++t) hist[(size_t)(start_pos + t)] = h_tokens[t];
        }

        impl_->embed_tokens_to_gpu(gguf, cfg.vocab_size, D, h_tokens, T);
        if (!impl_->batch_prefill.active) {
            impl_->scatter_slot_vision(slot_id, start_pos, T, cfg.hidden_size);
        }

        if (!engram_overlap && impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0) {
            std::vector<int32_t> row_ids((size_t)cfg.ple_n_heads, 0);
            size_t ple_dim = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
            auto fill_engram_rows = [&](int e_idx_arg, std::vector<uint64_t>& dst) {
                if (bp.active) {
                    for (int r = 0; r < bp.n_reqs; ++r) {
                        const auto& hist = impl_->slot_tok_history[(size_t)bp.slots[r]];
                        for (int t = 0; t < bp.lens[r]; ++t) {
                            cfg.engram_hash_token(e_idx_arg, hist, bp.pos[r] + t, row_ids.data());
                            for (int h = 0; h < cfg.ple_n_heads; ++h) {
                                dst[(size_t)(bp.offs[r] + t) * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)row_ids[(size_t)h];
                            }
                        }
                    }
                } else {
                    const auto& hist = impl_->slot_tok_history[(size_t)slot_id];
                    for (int t = 0; t < T; ++t) {
                        cfg.engram_hash_token(e_idx_arg, hist, start_pos + t, row_ids.data());
                        for (int h = 0; h < cfg.ple_n_heads; ++h) {
                            dst[(size_t)t * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)row_ids[(size_t)h];
                        }
                    }
                }
            };
            if (!async_engram_l1 && engram.is_open() && cfg.ple_layers.size() == 2) {
                std::vector<uint64_t> rows0((size_t)T * (size_t)cfg.ple_n_heads, 0);
                std::vector<uint64_t> rows1((size_t)T * (size_t)cfg.ple_n_heads, 0);
                fill_engram_rows(0, rows0);
                fill_engram_rows(1, rows1);
                engram.lookup_two_layers_parallel(cfg.ple_layers[0], rows0.data(), impl_->h_engram_tmp.data(),
                                                  cfg.ple_layers[1], rows1.data(), impl_->h_engram_tmp_async.data(),
                                                  rows0.size(), (size_t)cfg.ple_head_dim);
                zero_engram_image_rows(impl_->h_engram_tmp.data(), ple_dim);
                zero_engram_image_rows(impl_->h_engram_tmp_async.data(), ple_dim);
                cudaMemcpyAsync(impl_->b_engram_rows[0], impl_->h_engram_tmp.data(),
                                (size_t)T * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
                cudaMemcpyAsync(impl_->b_engram_rows[1], impl_->h_engram_tmp_async.data(),
                                (size_t)T * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
            } else {
                for (size_t e_idx = 0; e_idx < cfg.ple_layers.size(); ++e_idx) {
                    if (async_engram_l0 && e_idx == 1) continue;
                    std::vector<uint64_t> all_rows((size_t)T * (size_t)cfg.ple_n_heads, 0);
                    fill_engram_rows((int)e_idx, all_rows);
                    if (async_engram_l0 && e_idx == 0 && engram.is_open()) {
                        engram.prefetch_layer_rows_async(cfg.ple_layers[0], std::move(all_rows),
                                                         impl_->h_engram_tmp.data(), (size_t)cfg.ple_head_dim);
                        continue;
                    }
                    if (async_engram_l1 && e_idx == 1 && engram.is_open()) {
                        engram.prefetch_layer_rows_async(cfg.ple_layers[e_idx], std::move(all_rows),
                                                         impl_->h_engram_tmp_async.data(), (size_t)cfg.ple_head_dim);
                        continue;
                    }
                    float* h_buf = (e_idx == 1) ? impl_->h_engram_tmp_async.data() : impl_->h_engram_tmp.data();
                    if (e_idx >= 2) cudaStreamSynchronize(impl_->stream);
                    if (engram.is_open()) {
                        engram.lookup_layer_rows_parallel(cfg.ple_layers[e_idx], all_rows.data(), all_rows.size(),
                                                          h_buf, (size_t)cfg.ple_head_dim);
                    } else {
                        const auto& pti = gguf.tensor("per_layer_token_embd.weight");
                        size_t pstride = ggml_row_nbytes(pti.type, pti.dims[0]);
                        const uint8_t* pbase = gguf.tensor_data("per_layer_token_embd.weight");
                        for (size_t i = 0; i < all_rows.size(); ++i) {
                            float* dst = h_buf + i * (size_t)cfg.ple_head_dim;
                            dequant_row_fp32(pti.type, pbase + (size_t)all_rows[i] * pstride, dst, (size_t)cfg.ple_head_dim);
                        }
                    }
                    zero_engram_image_rows(h_buf, ple_dim);
                    cudaMemcpyAsync(impl_->b_engram_rows[e_idx], h_buf,
                                    (size_t)T * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
                }
            }
        }
    }

    bool local_embed = (tp_size <= 1) || (impl_->workers_local_embed && h_tokens != nullptr);
    if (local_embed && tp_size > 1 && tp_rank > 0) {
        impl_->embed_tokens_to_gpu(gguf, cfg.vocab_size, D, h_tokens, T);
        if (!impl_->batch_prefill.active) {
            impl_->scatter_slot_vision(slot_id, start_pos, T, cfg.hidden_size);
        }
    }

    if (tp_size > 1) {
        if (engram_overlap) {
            if (!local_embed) impl_->bcast_f32_fast(impl_->b_hidden, (size_t)T * D);
        } else {
        size_t ple_dim = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
        bool has_e2 = (!async_engram_l1 && impl_->has_engram && cfg.ple_layers.size() == 2 && ple_dim > 0);
        size_t n0 = local_embed ? 0u : (size_t)T * D;
        size_t n1 = has_e2 ? (size_t)T * ple_dim : 0u;
        size_t n2 = has_e2 ? (size_t)T * ple_dim : 0u;
        bool use_rdma_bcast = false;
#ifdef WARPGRID_USE_IBVERBS
        if ((n0 + n1 + n2) > 0u && impl_->comm.rdma.active() && (!impl_->has_engram || has_e2) &&
            (n0 + n1 + n2) * 2u <= (size_t)impl_->comm.rdma.max_elems()) {
            impl_->check_rdma_ok();
            float* e0 = has_e2 ? impl_->b_engram_rows[0] : nullptr;
            float* e1 = has_e2 ? impl_->b_engram_rows[1] : nullptr;
            if (tp_rank == 0) {
                cuda_gguf::launch_rdma_bcast_send_f32(
                    n0 > 0u ? impl_->b_hidden : nullptr, (uint32_t)n0, e0, (uint32_t)n1, e1, (uint32_t)n2,
                    impl_->comm.rdma.send_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    impl_->comm.rdma.seq_dev(), impl_->comm.rdma.ctrl_elems_dev(),
                    impl_->comm.rdma.ctrl_doorbell_dev(), impl_->comm.rdma.ctrl_done_dev(),
                    impl_->comm.rdma.ctrl_abort_dev(), impl_->stream);
            } else {
                cuda_gguf::launch_rdma_bcast_recv_f32(
                    n0 > 0u ? impl_->b_hidden : nullptr, (uint32_t)n0, e0, (uint32_t)n1, e1, (uint32_t)n2,
                    impl_->comm.rdma.recv_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    impl_->comm.rdma.seq_dev(), impl_->comm.rdma.ctrl_elems_dev(),
                    impl_->comm.rdma.ctrl_doorbell_dev(), impl_->comm.rdma.ctrl_done_dev(),
                    impl_->comm.rdma.ctrl_abort_dev(), impl_->stream);
            }
            use_rdma_bcast = true;
        }
#endif
        if (!use_rdma_bcast) {
            bool pack_bcast = (!local_embed && has_e2 && (n0 + n1 + n2) <= (size_t)max_batch_tokens * D);
            if (pack_bcast) {
                if (tp_rank == 0) {
                    cudaMemcpyAsync(impl_->b_hidden + n0, impl_->b_engram_rows[0],
                                    n1 * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                    cudaMemcpyAsync(impl_->b_hidden + n0 + n1, impl_->b_engram_rows[1],
                                    n2 * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                }
                impl_->comm.broadcast_f32(impl_->b_hidden, n0 + n1 + n2, 0, impl_->stream);
                if (tp_rank > 0) {
                    cudaMemcpyAsync(impl_->b_engram_rows[0], impl_->b_hidden + n0,
                                    n1 * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                    cudaMemcpyAsync(impl_->b_engram_rows[1], impl_->b_hidden + n0 + n1,
                                    n2 * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                }
            } else {
                if (n0 > 0u) impl_->comm.broadcast_f32(impl_->b_hidden, n0, 0, impl_->stream);
                if (impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0) {
                    for (size_t e_idx = 0; e_idx < cfg.ple_layers.size(); ++e_idx) {
                        if ((async_engram_l0 && e_idx == 0) || (async_engram_l1 && e_idx == 1)) continue;
                        impl_->comm.broadcast_f32(impl_->b_engram_rows[e_idx], (size_t)T * ple_dim, 0, impl_->stream);
                    }
                }
            }
        }
        }
    }

    uint32_t n_nope = (uint32_t)std::max(0, cfg.head_dim - cfg.n_rot);
    uint32_t n_rot = (uint32_t)std::max(0, cfg.n_rot);
    uint32_t topk_cap = (uint32_t)std::max(1, cfg.index_topk);

    if (!bp.active && !chunk_has_img && !impl_->graphs_disabled && !profile_stages && T >= 1 && T <= 8 && cfg.head_dim == 512) {
        bool skip_indexer = (start_pos + T <= (int)topk_cap);
        uint32_t gkey = ((uint32_t)T * 4u + (uint32_t)impl_->lm_head_mode) * 2u + (skip_indexer ? 1u : 0u);
        if (!impl_->fwd_graph_warmed[gkey]) {
            impl_->fwd_graph_warmed[gkey] = true;
        } else {
        impl_->h_pos_slot_pin[0] = start_pos;
        impl_->h_pos_slot_pin[1] = slot_id;
        impl_->h_pos_slot_pin[2] = impl_->active_tree ? impl_->active_tree_k_main : (T - 1);
        cudaMemcpyAsync(impl_->d_pos_slot, impl_->h_pos_slot_pin, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
        for (int t = 0; t < T; ++t) {
            impl_->h_tree_pos_pin[t] = impl_->active_tree ? impl_->active_tree_pos[t] : (start_pos + t);
            impl_->h_tree_mask_pin[t] = impl_->active_tree ? impl_->active_tree_mask[t] : (uint8_t)((1u << (t + 1)) - 1u);
            impl_->h_tree_parent_pin[t] = impl_->active_tree ? impl_->active_tree_parent[t] : (t - 1);
        }
        cudaMemcpyAsync(impl_->d_tree_pos, impl_->h_tree_pos_pin, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
        cudaMemcpyAsync(impl_->d_tree_mask, impl_->h_tree_mask_pin, (size_t)T * sizeof(uint8_t), cudaMemcpyHostToDevice, impl_->stream);
        cudaMemcpyAsync(impl_->d_tree_parent, impl_->h_tree_parent_pin, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
        if (impl_->cold_moe_plan.active() && impl_->b_cold_hidden_bak != nullptr) {
            impl_->sync_cold_vram_cache_dir_async();
            if (impl_->d_cold_miss_flag != nullptr) {
                cudaMemsetAsync(impl_->d_cold_miss_flag, 0, 4u * sizeof(uint32_t), impl_->stream);
                cudaMemsetAsync(impl_->d_cold_miss_flag + 4, 0xFF, sizeof(uint32_t), impl_->stream);
            }
            cuda_check(cudaMemcpyAsync(impl_->b_cold_hidden_bak, impl_->b_hidden,
                                       (size_t)T * D * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                       "cold_moe_bak_hidden");
            if (impl_->d_expert_hit_counts != nullptr && impl_->d_expert_hit_counts_bak != nullptr) {
                cuda_check(cudaMemcpyAsync(impl_->d_expert_hit_counts_bak, impl_->d_expert_hit_counts,
                                           (size_t)cfg.num_hidden_layers * (size_t)cfg.n_routed_experts * sizeof(uint64_t),
                                           cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_bak_hits");
            }
        }
        auto emit_fwd_range = [&](int l_begin, int l_end, bool do_expand, bool do_tail, bool allow_cold_stage = false) {
                uint16_t* sa = impl_->b_streams_a;
                uint16_t* sb = impl_->b_streams_b;
                float* pre_attn = impl_->b_hc_pre_a;
                float* pre_ffn = impl_->b_hc_pre_b;
                if (do_expand) {
                    if (impl_->cold_moe_plan.active() && impl_->d_cold_miss_flag != nullptr) {
                        if (!allow_cold_stage) {
                            cudaMemsetAsync(impl_->d_cold_miss_flag, 0, 3u * sizeof(uint32_t), impl_->stream);
                            cudaMemsetAsync(impl_->d_cold_miss_flag + 4, 0xFF, sizeof(uint32_t), impl_->stream);
                        } else {
                            cudaMemsetAsync(impl_->d_cold_miss_flag + 3, 0, sizeof(uint32_t), impl_->stream);
                        }
                    }
                    cuda_gguf::launch_mhc_expand(impl_->b_hidden, sa, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                }
                bool have_inv_rms = false;
                for (int l = l_begin; l < l_end; ++l) {
                    if (impl_->cold_moe_plan.active() && impl_->cold_ckpt_count > 0u &&
                        l > 0 && ((uint32_t)l % kDsColdMoeCkptStride) == 0u && (size_t)T <= impl_->cold_ckpt_max_rows) {
                        size_t cidx = static_cast<size_t>((uint32_t)l / kDsColdMoeCkptStride - 1u);
                        if (cidx < (size_t)impl_->cold_ckpt_count) {
                            cuda_check(cudaMemcpyAsync(impl_->b_cold_sa_ckpt + cidx * impl_->cold_ckpt_sa_stride, sa,
                                                       (size_t)T * hc * D * sizeof(uint16_t), cudaMemcpyDeviceToDevice, impl_->stream),
                                       "cold_moe_save_sa_ckpt");
                            cuda_check(cudaMemcpyAsync(impl_->b_cold_pre_ckpt + cidx * impl_->cold_ckpt_pre_stride, pre_ffn,
                                                       (size_t)T * hc * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                                       "cold_moe_save_pre_ckpt");
                            if (!allow_cold_stage && impl_->b_cold_hits_ckpt != nullptr && impl_->d_cold_miss_flag != nullptr) {
                                cuda_check(cudaMemcpyAsync(impl_->b_cold_hits_ckpt + cidx, impl_->d_cold_miss_flag + 2,
                                                           sizeof(uint32_t), cudaMemcpyDeviceToDevice, impl_->stream),
                                           "cold_moe_save_hits_ckpt");
                            }
                        }
                    }
                    const auto& lw = impl_->layers[(size_t)l];
                    auto& kv = impl_->kv_caches[(size_t)l];
                    int e_idx = cfg.engram_index(l);
                    if (e_idx >= 0 && impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0) {
                        have_inv_rms = false;
                        size_t ple_dim_l = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
                        impl_->run_engram_apply_chunked(lw.engram_kv, impl_->b_engram_rows[(size_t)e_idx], sa, lw.engram_gate,
                                                        (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, ple_dim_l);
                    }
                    if (impl_->dspark.loaded && (size_t)l < impl_->dspark.layer_to_tap.size() && impl_->dspark.layer_to_tap[(size_t)l] >= 0) {
                        cuda_gguf::launch_hc_mean_to_tap(sa, impl_->dspark.b_taps, (uint32_t)T, (uint32_t)D, hc,
                                                         (uint32_t)impl_->dspark.target_layers.size(),
                                                         (uint32_t)impl_->dspark.layer_to_tap[(size_t)l], impl_->stream);
                    }
                    impl_->encode_hc_mixes(sa, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                           pre_attn, impl_->b_hc_post, impl_->b_hc_comb,
                                           (uint32_t)T, (uint32_t)D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps,
                                           have_inv_rms);
                    have_inv_rms = false;
                    int ratio = cfg.compress_ratio_for(l);
                    bool need_idx_proj = !skip_indexer && (ratio > 0) && (cfg.topk_src[(size_t)l] == l);
                    bool need_attn_b_norm = (ratio > 0) && (cfg.kv_src[(size_t)l] == l || need_idx_proj);
                    bool need_qr_norm = need_idx_proj;
                    if (T >= 2 && lw.wq_a.is_exl3() && lw.wkv.is_exl3() &&
                        lw.wq_a.cols == (uint32_t)D && lw.wkv.cols == (uint32_t)D &&
                        lw.wq_a.exl3_n_major == lw.wkv.exl3_n_major && (((uint32_t)D) & 127u) == 0u) {
                        uint16_t* xh_a = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
                        uint16_t* xh_b = xh_a + (size_t)T * D;
                        if (l > 0) {
                            cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                                sa, pre_ffn, lw.attn_norm, lw.wq_a.exl3_suh, lw.wkv.exl3_suh,
                                xh_a, xh_b, need_attn_b_norm ? impl_->b_norm : nullptr,
                                (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream);
                        } else {
                            if (e_idx >= 0 && impl_->has_engram) {
                                cuda_gguf::launch_bf16_stream0_to_f32(sa, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                            }
                            cuda_exl3::launch_rmsnorm_hadamard128_pre_dual_f16(
                                impl_->b_hidden, lw.attn_norm, lw.wq_a.exl3_suh, lw.wkv.exl3_suh,
                                xh_a, xh_b, need_attn_b_norm ? impl_->b_norm : nullptr,
                                (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                        }
                        cuda_exl3::launch_exl3_dual_dense_from_xh_f16(
                            xh_a, xh_b,
                            lw.wq_a.ptr, lw.wq_a.exl3_svh, lw.wq_a.exl3_bits, lw.wq_a.rows,
                            lw.wkv.ptr, lw.wkv.exl3_svh, lw.wkv.exl3_bits, lw.wkv.rows,
                            impl_->b_qr, impl_->b_kv,
                            (uint32_t)T, (uint32_t)D, impl_->stream, lw.wq_a.exl3_n_major);
                    } else {
                        if (l > 0) {
                            cuda_gguf::launch_hc_pre(sa, pre_ffn, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                        } else if (e_idx >= 0 && impl_->has_engram) {
                            cuda_gguf::launch_bf16_stream0_to_f32(sa, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                        }
                        cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.attn_norm, impl_->b_norm, (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                        impl_->run_dual_linear(lw.wq_a, lw.wkv, impl_->b_norm, impl_->b_qr, impl_->b_kv, (uint32_t)T);
                    }
                    if (T >= 2 && lw.wq_b.is_exl3() && lw.wq_b.cols == (uint32_t)cfg.q_lora_rank &&
                        (((uint32_t)cfg.q_lora_rank) & 127u) == 0u) {
                        uint16_t* xh_q = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
                        cuda_exl3::launch_rmsnorm_hadamard128_pre_f16(
                            impl_->b_qr, lw.attn_q_a_norm, lw.wq_b.exl3_suh,
                            xh_q, need_qr_norm ? impl_->b_qr_norm : nullptr,
                            (uint32_t)T, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, impl_->stream);
                        cuda_exl3::launch_exl3_gemv_from_xh_f16(
                            xh_q, lw.wq_b.ptr, lw.wq_b.exl3_svh, impl_->b_q,
                            (uint32_t)T, lw.wq_b.rows, lw.wq_b.cols, lw.wq_b.exl3_bits, impl_->stream, lw.wq_b.exl3_n_major);
                    } else {
                        cuda_gguf::launch_rmsnorm(impl_->b_qr, lw.attn_q_a_norm, impl_->b_qr_norm, (uint32_t)T, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, impl_->stream);
                        impl_->run_linear(lw.wq_b, impl_->b_qr_norm, impl_->b_q, (uint32_t)T);
                    }
                    float freq_base_l = (ratio != 0) ? cfg.compress_rope_freq_base : cfg.rope_freq_base;
                    bool fuse_qo_rope = (n_rot == 64u && n_nope == 448u && cfg.head_dim == 512);
                    if (n_rot >= 2u && !fuse_qo_rope) {
                        cuda_gguf::launch_rope_partial_dpos(impl_->b_q, impl_->d_pos_slot, (uint32_t)T, 1u,
                                                            impl_->local_heads, (uint32_t)cfg.head_dim, n_nope, n_rot, 0u, freq_base_l, impl_->stream, impl_->d_tree_pos);
                    }
                    cuda_gguf::launch_kv_norm_rope_write_fp8_dpos(
                        impl_->b_kv, lw.attn_kv_norm, kv.kv_cache, kv.kv_scales, impl_->d_pos_slot,
                        (uint32_t)T, (uint32_t)impl_->kv_ring_cap, (uint32_t)cfg.head_dim,
                        n_nope, n_rot, freq_base_l, cfg.rms_norm_eps, impl_->stream, impl_->d_tree_pos);

                    uint32_t max_comp_u = (ratio > 0) ? (uint32_t)(max_seq_len / ratio + 16) : 0u;
                    if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                        impl_->run_linear(lw.comp_wkv, impl_->b_norm, impl_->b_comp_tmp_kv, (uint32_t)T);
                        cuda_gguf::launch_kv_write_dpos(impl_->b_comp_tmp_kv, kv.comp_raw_kv, impl_->d_pos_slot,
                                                        (uint32_t)T, (uint32_t)impl_->comp_raw_cap, (uint32_t)cfg.head_dim, impl_->stream);
                        if (ratio > 1 && kv.comp_raw_score) {
                            impl_->run_linear(lw.comp_wgate, impl_->b_norm, impl_->b_comp_tmp_score, (uint32_t)T);
                            cuda_gguf::launch_kv_write_dpos(impl_->b_comp_tmp_score, kv.comp_raw_score, impl_->d_pos_slot,
                                                            (uint32_t)T, (uint32_t)impl_->comp_raw_cap, (uint32_t)cfg.head_dim, impl_->stream);
                        }
                        uint32_t max_new = (ratio <= 8) ? (uint32_t)T : (uint32_t)((T + ratio - 1) / ratio + 1);
                        const int32_t* comp_tpos = (ratio <= 8) ? impl_->d_tree_pos : nullptr;
                        const int32_t* comp_tpar = (ratio <= 8) ? impl_->d_tree_parent : nullptr;
                        cuda_gguf::launch_comp_group_reduce_dpos(
                            kv.comp_raw_kv, kv.comp_raw_score, lw.comp_norm, impl_->b_comp_new_kv,
                            impl_->d_pos_slot, (uint32_t)T, max_new, (uint32_t)impl_->comp_raw_cap,
                            (uint32_t)ratio, (uint32_t)cfg.head_dim, cfg.rms_norm_eps, impl_->stream,
                            comp_tpos, comp_tpar);
                        impl_->run_linear(lw.idx_k, impl_->b_comp_new_kv, impl_->b_idx_k_tmp, max_new);
                        cuda_gguf::launch_rmsnorm(impl_->b_idx_k_tmp, lw.idx_k_norm, impl_->b_comp_new_ik,
                                                  max_new, (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps, impl_->stream);
                        cuda_gguf::launch_comp_scatter_rope_fp8_dpos(
                            impl_->b_comp_new_kv, impl_->b_comp_new_ik, kv.comp_kv, kv.comp_kv_scales, kv.comp_ik,
                            impl_->d_pos_slot, (uint32_t)T, max_new, max_comp_u, (uint32_t)ratio,
                            (uint32_t)cfg.head_dim, (uint32_t)cfg.index_head_dim, n_rot, freq_base_l, impl_->stream,
                            comp_tpos, impl_->csa2_paged ? impl_->d_comp_block_table : nullptr,
                            (uint32_t)impl_->csa2_max_blocks_per_slot);
                    }
                    if (ratio > 0 && cfg.topk_src[(size_t)l] == l) {
                        int src_kv_l = cfg.kv_src[(size_t)l];
                        if (need_idx_proj) {
                            impl_->run_linear(lw.idx_q_b, impl_->b_qr_norm, impl_->b_idx_q, (uint32_t)T);
                            if (n_rot >= 2u) {
                                uint32_t iq_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                                cuda_gguf::launch_rope_partial_dpos(impl_->b_idx_q, impl_->d_pos_slot, (uint32_t)T, 1u,
                                                                    (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim, iq_nope, n_rot, 0u, freq_base_l, impl_->stream, impl_->d_tree_pos);
                            }
                            impl_->run_linear(lw.idx_proj, impl_->b_norm, impl_->b_idx_w, (uint32_t)T);
                        }
                        cuda_gguf::launch_indexer_score_topk_dpos(
                            impl_->b_idx_q, impl_->kv_caches[(size_t)src_kv_l].comp_ik, impl_->b_idx_w,
                            impl_->b_idx_scores, kv.topk_sel, impl_->d_pos_slot, (uint32_t)T, max_comp_u,
                            (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim, (uint32_t)ratio,
                            (uint32_t)cfg.sliding_window, topk_cap,
                            1.0f / std::sqrt((float)(cfg.index_head_dim * cfg.index_head_count)), impl_->stream,
                            impl_->d_tree_pos, impl_->d_tree_mask, false,
                            impl_->csa2_paged ? impl_->d_comp_block_table : nullptr,
                            (uint32_t)impl_->csa2_max_blocks_per_slot);
                    }
                    const uint8_t* comp_kv_ptr = (ratio > 0 && cfg.kv_src[(size_t)l] >= 0 && cfg.topk_src[(size_t)l] >= 0)
                        ? impl_->kv_caches[(size_t)cfg.kv_src[(size_t)l]].comp_kv : nullptr;
                    const float* comp_sc_ptr = (ratio > 0 && cfg.kv_src[(size_t)l] >= 0 && cfg.topk_src[(size_t)l] >= 0)
                        ? impl_->kv_caches[(size_t)cfg.kv_src[(size_t)l]].comp_kv_scales : nullptr;
                    const int32_t* topk_sel_ptr = (ratio > 0 && cfg.kv_src[(size_t)l] >= 0 && cfg.topk_src[(size_t)l] >= 0)
                        ? impl_->kv_caches[(size_t)cfg.topk_src[(size_t)l]].topk_sel : nullptr;
                    cuda_gguf::launch_mqa_sink_attn_dpos_fp8(
                        impl_->b_q, kv.kv_cache, kv.kv_scales, comp_kv_ptr, comp_sc_ptr, topk_sel_ptr, lw.attn_sinks, impl_->b_attn_out,
                        impl_->d_pos_slot, (uint32_t)T, (uint32_t)impl_->kv_ring_cap,
                        impl_->csa2_paged ? 0u : max_comp_u, (uint32_t)std::max(0, ratio),
                        impl_->local_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.sliding_window,
                        topk_sel_ptr ? topk_cap : 0u, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                        fuse_qo_rope ? n_rot : 0u, fuse_qo_rope ? freq_base_l : 0.0f,
                        impl_->b_mqa_split_out, impl_->b_mqa_split_ml, impl_->d_tree_pos, impl_->d_tree_mask);
                    if (n_rot >= 2u && !fuse_qo_rope) {
                        cuda_gguf::launch_rope_partial_dpos(impl_->b_attn_out, impl_->d_pos_slot, (uint32_t)T, 1u,
                                                            impl_->local_heads, (uint32_t)cfg.head_dim, n_nope, n_rot, 1u, freq_base_l, impl_->stream, impl_->d_tree_pos);
                    }
                    bool oa_is_xh = false;
                    if (T >= 2 && lw.wo_a.is_exl3() && lw.wo_b.is_exl3() && lw.wo_b.exl3_suh != nullptr &&
                        (size_t)lw.wo_a.groups * (size_t)lw.wo_a.rows == (size_t)lw.wo_b.cols) {
                        float* wo_a_xh = (impl_->b_q != nullptr && impl_->b_q != impl_->b_attn_out) ? impl_->b_q : impl_->b_exl3_xh;
                        cuda_exl3::launch_exl3_grouped_gemv(
                            impl_->b_attn_out, lw.wo_a.ptr, lw.wo_a.exl3_suh, lw.wo_a.exl3_svh,
                            wo_a_xh, impl_->b_oa, (uint32_t)T, lw.wo_a.groups, lw.wo_a.rows, lw.wo_a.cols,
                            lw.wo_a.exl3_bits, lw.wo_a.group_stride_bytes, impl_->stream, lw.wo_b.exl3_suh, &oa_is_xh);
                    } else {
                        impl_->run_grouped_linear(lw.wo_a, impl_->b_attn_out, impl_->b_oa, (uint32_t)T);
                    }
                    impl_->run_wo_b_allreduce_hc_post(lw, impl_->b_oa, sa, sb, impl_->b_flat_norm, (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, oa_is_xh);
                    std::swap(sa, sb);

                    impl_->encode_hc_mixes(sa, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                           pre_ffn, impl_->b_hc_post, impl_->b_hc_comb,
                                           (uint32_t)T, (uint32_t)D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps,
                                           true);
                    uint32_t top_k_u = (uint32_t)cfg.num_experts_per_tok;
                    cuda_exl3::Exl3FoldedShexp folded_shexp{};
                    bool fold_shexp = impl_->try_make_folded_shexp(lw, (uint32_t)T, top_k_u, cfg.swiglu_clamp_shexp, folded_shexp);
                    bool overlap_shexp = !fold_shexp && impl_->can_overlap_shexp(lw, (uint32_t)T, top_k_u);
                    if (fold_shexp) {
                        cuda_gguf::launch_hc_pre(sa, pre_attn, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                        cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.ffn_norm, impl_->b_norm, (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                        cudaMemsetAsync(impl_->b_sub_out, 0, (size_t)T * D * sizeof(float), impl_->stream);
                    } else if (overlap_shexp && T >= 2 && lw.ffn_gate_shexp.cols == (uint32_t)D && (((uint32_t)D) & 127u) == 0u) {
                        uint16_t* xh_g = reinterpret_cast<uint16_t*>(impl_->b_shexp_xh);
                        uint16_t* xh_u = xh_g + (size_t)T * D;
                        cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                            sa, pre_attn, lw.ffn_norm, lw.ffn_gate_shexp.exl3_suh, lw.ffn_up_shexp.exl3_suh,
                            xh_g, xh_u, impl_->b_norm,
                            (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream);
                        impl_->launch_shexp_side_stream_from_xh_f16(lw, (uint32_t)T, cfg.swiglu_clamp_shexp);
                    } else {
                        cuda_gguf::launch_hc_pre(sa, pre_attn, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                        cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.ffn_norm, impl_->b_norm, (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                        if (overlap_shexp) {
                            impl_->launch_shexp_side_stream(lw, (uint32_t)T, cfg.swiglu_clamp_shexp);
                        } else if (impl_->shexp_tp || tp_size <= 1 || tp_rank == 0) {
                            impl_->run_gate_up_swiglu(lw.ffn_gate_shexp, lw.ffn_up_shexp, impl_->b_norm, impl_->b_ffn_act,
                                                      (uint32_t)T, cfg.swiglu_clamp_shexp);
                            impl_->run_linear(lw.ffn_down_shexp, impl_->b_ffn_act, impl_->b_sub_out, (uint32_t)T);
                        } else {
                            cuda_gguf::launch_zero(impl_->b_sub_out, (uint32_t)((size_t)T * D), impl_->stream);
                        }
                    }
                    impl_->run_linear(lw.router, impl_->b_norm, impl_->b_router_logits, (uint32_t)T);
                    bool cold_active = impl_->cold_moe_plan.active();
                    bool fused_router_grp = (!cold_active && T <= 32 && top_k_u > 0u && top_k_u <= 16u &&
                                             cfg.n_routed_experts <= 512 && lw.ffn_gate_exps.groups > 0u &&
                                             lw.ffn_gate_exps.is_exl3() && lw.ffn_up_exps.is_exl3() &&
                                             lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits &&
                                             lw.ffn_gate_exps.e_count <= 512u);
                    if (fused_router_grp) {
                        cuda_exl3::launch_exl3_router_topk_group_slots(
                            impl_->b_router_logits, lw.router_bias ? lw.router_bias : impl_->b_dummy_bias,
                            impl_->b_topk_ids, impl_->b_topk_w, (uint32_t)T, (uint32_t)cfg.n_routed_experts,
                            top_k_u, lw.router_bias ? 1u : 0u, cfg.route_scale,
                            lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, impl_->stream,
                            router_top_p, (uint32_t)std::max(0, router_min_k));
                    } else {
                        cuda_gguf::launch_router_sqrtsoftplus_topk(
                            impl_->b_router_logits, lw.router_bias ? lw.router_bias : impl_->b_dummy_bias,
                            impl_->b_topk_ids, impl_->b_topk_w, (uint32_t)T, (uint32_t)cfg.n_routed_experts,
                            (uint32_t)cfg.num_experts_per_tok, lw.router_bias ? 1u : 0u, cfg.route_scale, impl_->stream,
                            router_top_p, (uint32_t)std::max(0, router_min_k));
                    }
                    uint64_t* layer_hits = impl_->d_expert_hit_counts
                        ? (impl_->d_expert_hit_counts + (size_t)l * (size_t)cfg.n_routed_experts)
                        : nullptr;
                    const int32_t* moe_topk_ids = impl_->b_topk_ids;
                    const bool cold_dyn_layer = cold_active && impl_->can_use_cold_dyn_cache_layer(lw);
                    if (cold_active) {
                        uint32_t* flag_ptr = allow_cold_stage ? (impl_->d_cold_miss_flag + 1) : impl_->d_cold_miss_flag;
                        uint32_t* dyn_hit_ptr = cold_dyn_layer
                            ? (allow_cold_stage ? (impl_->d_cold_miss_flag + 3) : (impl_->d_cold_miss_flag + 2))
                            : nullptr;
                        if (allow_cold_stage) {
                            cudaMemsetAsync(flag_ptr, 0, sizeof(uint32_t), impl_->stream);
                        }
                        cuda_gguf::launch_cold_moe_remap_ids(
                            impl_->b_topk_ids,
                            impl_->d_cold_expert_to_hot + (size_t)l * (size_t)cfg.n_routed_experts,
                            impl_->b_topk_ids_hot, flag_ptr, layer_hits,
                            (uint32_t)T * top_k_u, (uint32_t)cfg.n_routed_experts, impl_->stream,
                            cold_dyn_layer ? impl_->b_topk_ids_dyn : nullptr,
                            cold_dyn_layer ? impl_->cold_moe_plan.layers[(size_t)l].n_hot : 0u,
                            dyn_hit_ptr,
                            cold_dyn_layer ? impl_->d_cold_dyn_slot_hits : nullptr,
                            !allow_cold_stage ? (impl_->d_cold_miss_flag + 4) : nullptr,
                            static_cast<uint32_t>(l));
                        moe_topk_ids = impl_->b_topk_ids_hot;
                    } else if (layer_hits != nullptr) {
                        cuda_gguf::launch_cold_moe_remap_ids(
                            impl_->b_topk_ids, nullptr, nullptr, nullptr, layer_hits,
                            (uint32_t)T * top_k_u, (uint32_t)cfg.n_routed_experts, impl_->stream);
                    }
                    if (top_k_u > 0u && lw.ffn_gate_exps.groups > 0u) {
                        if (lw.ffn_gate_exps.is_exl3()) {
                            const uint16_t* down_suh_fused =
                                (lw.ffn_down_exps.is_exl3() && lw.ffn_down_exps.exl3_suh != nullptr &&
                                 lw.ffn_down_exps.e_start == lw.ffn_gate_exps.e_start &&
                                 lw.ffn_down_exps.e_count == lw.ffn_gate_exps.e_count &&
                                 lw.ffn_down_exps.cols == lw.ffn_gate_exps.rows)
                                    ? lw.ffn_down_exps.exl3_suh
                                    : nullptr;
                            bool act_is_f16_xh = false;
                            cuda_exl3::Exl3ParitySplit parity_split{};
                            bool has_parity = Impl::make_parity_split(lw, parity_split);
                            cuda_exl3::launch_exl3_moe_gate_up_swiglu(
                                impl_->b_norm,
                                lw.ffn_gate_exps.ptr, lw.ffn_gate_exps.exl3_suh, lw.ffn_gate_exps.exl3_svh,
                                lw.ffn_gate_exps.exl3_bits, lw.ffn_gate_exps.group_stride_bytes,
                                lw.ffn_up_exps.ptr, lw.ffn_up_exps.exl3_suh, lw.ffn_up_exps.exl3_svh,
                                lw.ffn_up_exps.exl3_bits, lw.ffn_up_exps.group_stride_bytes,
                                moe_topk_ids, impl_->b_exl3_xh, impl_->b_ffn_act,
                                (uint32_t)T, top_k_u, lw.ffn_gate_exps.rows, lw.ffn_gate_exps.cols,
                                lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, cfg.swiglu_clamp_exp, impl_->stream,
                                impl_->b_ffn_gate, impl_->b_ffn_up, down_suh_fused, &act_is_f16_xh, fused_router_grp,
                                false, fold_shexp ? &folded_shexp : nullptr, has_parity ? &parity_split : nullptr,
                                lw.ffn_gate_exps.exl3_exp_bits_x2, lw.ffn_gate_exps.exl3_exp_offsets,
                                lw.ffn_up_exps.exl3_exp_bits_x2, lw.ffn_up_exps.exl3_exp_offsets);
                            if (overlap_shexp) {
                                cudaStreamWaitEvent(impl_->stream, impl_->ev_shexp_done, 0);
                            }
                            cuda_exl3::launch_exl3_moe_down_accum(
                                impl_->b_ffn_act,
                                lw.ffn_down_exps.ptr, lw.ffn_down_exps.exl3_suh, lw.ffn_down_exps.exl3_svh,
                                lw.ffn_down_exps.exl3_bits, lw.ffn_down_exps.group_stride_bytes,
                                moe_topk_ids, impl_->b_topk_w, impl_->b_exl3_xh, impl_->b_sub_out,
                                (uint32_t)T, top_k_u, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                                lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count, impl_->stream,
                                (lw.ffn_gate_exps.is_exl3_mixed() && lw.ffn_up_exps.is_exl3_mixed()) || lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits, act_is_f16_xh,
                                fold_shexp ? &folded_shexp : nullptr, has_parity ? &parity_split : nullptr,
                                false, lw.ffn_down_exps.exl3_exp_bits_x2, lw.ffn_down_exps.exl3_exp_offsets);
                            if (cold_dyn_layer) {
                                impl_->run_exl3_moe_cold_dyn_cache(lw, (uint32_t)T, top_k_u, cfg.swiglu_clamp_exp,
                                                                   false, false, nullptr);
                            }
                            if (cold_active && allow_cold_stage) {
                                impl_->run_exl3_moe_cold_staged(l, lw, (uint32_t)T, top_k_u, cfg.swiglu_clamp_exp,
                                                                false, false, nullptr);
                            }
                        } else if (lw.ffn_gate_exps.type == lw.ffn_up_exps.type &&
                                   lw.ffn_gate_exps.group_stride_bytes == lw.ffn_up_exps.group_stride_bytes) {
                            cuda_gguf::launch_moe_gate_up_swiglu(
                                lw.ffn_gate_exps.type, impl_->b_norm, lw.ffn_gate_exps.ptr, lw.ffn_up_exps.ptr,
                                impl_->b_topk_ids, impl_->b_ffn_act, (uint32_t)T, lw.ffn_gate_exps.rows,
                                lw.ffn_gate_exps.cols, top_k_u, lw.ffn_gate_exps.group_stride_bytes, cfg.swiglu_clamp_exp, impl_->stream,
                                lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count);
                            cuda_gguf::launch_moe_down_accum(
                                lw.ffn_down_exps.type, impl_->b_ffn_act, lw.ffn_down_exps.ptr,
                                impl_->b_topk_ids, impl_->b_topk_w, impl_->b_sub_out,
                                (uint32_t)T, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                                top_k_u, lw.ffn_down_exps.group_stride_bytes, impl_->stream,
                                lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count);
                        } else {
                            cuda_gguf::launch_moe_indexed(
                                lw.ffn_gate_exps.type, impl_->b_norm, lw.ffn_gate_exps.ptr, impl_->b_topk_ids, impl_->b_ffn_gate,
                                (uint32_t)T, lw.ffn_gate_exps.rows, lw.ffn_gate_exps.cols, top_k_u,
                                lw.ffn_gate_exps.group_stride_bytes, impl_->stream, lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count);
                            cuda_gguf::launch_moe_indexed(
                                lw.ffn_up_exps.type, impl_->b_norm, lw.ffn_up_exps.ptr, impl_->b_topk_ids, impl_->b_ffn_up,
                                (uint32_t)T, lw.ffn_up_exps.rows, lw.ffn_up_exps.cols, top_k_u,
                                lw.ffn_up_exps.group_stride_bytes, impl_->stream, lw.ffn_up_exps.e_start, lw.ffn_up_exps.e_count);
                            cuda_gguf::launch_swiglu(impl_->b_ffn_gate, impl_->b_ffn_up, impl_->b_ffn_act,
                                                     (uint32_t)((size_t)T * top_k_u * lw.ffn_gate_exps.rows), cfg.swiglu_clamp_exp, impl_->stream);
                            cuda_gguf::launch_moe_down_accum(
                                lw.ffn_down_exps.type, impl_->b_ffn_act, lw.ffn_down_exps.ptr,
                                impl_->b_topk_ids, impl_->b_topk_w, impl_->b_sub_out,
                                (uint32_t)T, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                                top_k_u, lw.ffn_down_exps.group_stride_bytes, impl_->stream,
                                lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count);
                        }
                    }
                    bool fuse_next_inv = (l + 1 < l_end &&
                                          !(cfg.engram_index(l + 1) >= 0 && impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0));
                    {
                        bool pf_x = false;
                        if (tp_size > 1 && l + 1 < l_end) {
                            const auto& nlw = impl_->layers[(size_t)(l + 1)];
                            pf_x = impl_->prefetch_rdma_bubble_start(
                                nlw.wq_a, 4u << 20, nlw.wkv, 2u << 20, nlw.wq_b, 4u << 20);
                        }
                        impl_->allreduce_sub_out_hc_post(
                            tp_size > 1, sa, sb, fuse_next_inv ? impl_->b_flat_norm : nullptr,
                            (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps);
                        if (pf_x) impl_->prefetch_rdma_bubble_join();
                    }
                    have_inv_rms = fuse_next_inv;
                    std::swap(sa, sb);
                }
                bool precommit_ds = false;
                if (do_tail && (impl_->lm_head_tp || !(tp_size > 1 && tp_rank > 0))) {
                    auto& ds = impl_->dspark;
                    if (impl_->lm_head_mode == 2 && (tp_size <= 1 || tp_rank == 0 || ds.tp_sharded) &&
                        ds.loaded && ds.b_precommit_kv != nullptr && impl_->shexp_stream != nullptr && impl_->b_shexp_xh != nullptr &&
                        T <= 8 && ds.fc.is_exl3() && ds.fc.cols <= 3u * (uint32_t)D && ds.n_swa > 0) {
                        bool all_wkv_exl3 = true;
                        for (int il = 0; il < ds.num_layers; ++il) {
                            if (!ds.layers[(size_t)il].wkv.is_exl3()) { all_wkv_exl3 = false; break; }
                        }
                        if (all_wkv_exl3) {
                            precommit_ds = true;
                            uint32_t ds_n_nope = (uint32_t)std::max(0, ds.head_dim - ds.n_rot);
                            uint32_t ds_n_rot = (uint32_t)std::max(0, ds.n_rot);
                            cudaEventRecord(impl_->ev_shexp_start, impl_->stream);
                            cudaStreamWaitEvent(impl_->shexp_stream, impl_->ev_shexp_start, 0);
                            cuda_exl3::launch_exl3_gemv(
                                ds.b_taps, ds.fc.ptr, ds.fc.exl3_suh, ds.fc.exl3_svh,
                                impl_->b_shexp_xh, ds.b_inp_g, (uint32_t)T, ds.fc.rows, ds.fc.cols,
                                ds.fc.exl3_bits, impl_->shexp_stream, ds.fc.exl3_n_major);
                            cuda_gguf::launch_rmsnorm(ds.b_inp_g, ds.enc_output_norm, ds.b_inp_g,
                                                      (uint32_t)T, (uint32_t)D, ds.rms_norm_eps, impl_->shexp_stream);
                            for (int il = 0; il < ds.num_layers; ++il) {
                                const auto& dl = ds.layers[(size_t)il];
                                float* dst_kv = ds.b_precommit_kv + (size_t)il * Impl::kPrecommitCap * (size_t)ds.head_dim;
                                cuda_exl3::launch_exl3_gemv(
                                    ds.b_inp_g, dl.wkv.ptr, dl.wkv.exl3_suh, dl.wkv.exl3_svh,
                                    impl_->b_shexp_xh, impl_->b_kv, (uint32_t)T, dl.wkv.rows, dl.wkv.cols,
                                    dl.wkv.exl3_bits, impl_->shexp_stream, dl.wkv.exl3_n_major);
                                cuda_gguf::launch_rmsnorm(impl_->b_kv, dl.attn_kv_norm, dst_kv,
                                                          (uint32_t)T, (uint32_t)ds.head_dim, ds.rms_norm_eps, impl_->shexp_stream);
                                if (ds_n_rot >= 2u) {
                                    cuda_gguf::launch_rope_partial_dpos(
                                        dst_kv, impl_->d_pos_slot, (uint32_t)T, 1u,
                                        1u, (uint32_t)ds.head_dim, ds_n_nope, ds_n_rot, 0u, ds.rope_freq_base, impl_->shexp_stream, impl_->d_tree_pos);
                                }
                            }
                            cudaEventRecord(impl_->ev_shexp_done, impl_->shexp_stream);
                        }
                    }
                    if (cfg.num_hidden_layers > 0) {
                        cuda_gguf::launch_hc_pre(sa, pre_ffn, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                    }
                    cuda_gguf::launch_rmsnorm(impl_->b_hidden, impl_->output_norm, impl_->b_norm, (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                    if (impl_->lm_head_mode == 2) {
                        if (impl_->lm_head_tp) {
                            impl_->run_lm_head_argmax_tp((uint32_t)T, impl_->b_argmax, true);
                        } else {
                            uint32_t V = (uint32_t)cfg.vocab_size;
                            impl_->run_linear(impl_->lm_head, impl_->b_norm, ds.b_logits_blk, (uint32_t)T);
                            for (int t = 0; t < T; ++t) {
                                cuda_gguf::launch_argmax(ds.b_logits_blk + (size_t)t * V, impl_->b_argmax + t, V, impl_->stream);
                            }
                        }
                    } else if (impl_->lm_head_mode == 0) {
                        if (impl_->lm_head_tp) {
                            impl_->run_linear(impl_->lm_head, impl_->b_norm + (size_t)(T - 1) * D, impl_->b_logits_local, 1u);
                            impl_->comm.allgather_f32(impl_->b_logits_local, impl_->b_logits, (size_t)impl_->lm_head_local_v, impl_->stream);
                            if (tp_rank == 0) {
                                cuda_gguf::launch_argmax(impl_->b_logits, impl_->b_argmax, (uint32_t)cfg.vocab_size, impl_->stream);
                            }
                        } else {
                            impl_->run_linear(impl_->lm_head, impl_->b_norm + (size_t)(T - 1) * D, impl_->b_logits, 1u);
                            cuda_gguf::launch_argmax(impl_->b_logits, impl_->b_argmax, (uint32_t)cfg.vocab_size, impl_->stream);
                        }
                    }
                    if (precommit_ds) {
                        cudaStreamWaitEvent(impl_->stream, impl_->ev_shexp_done, 0);
                    }
                }
        };
        auto finish_fwd_graph = [&]() -> int32_t {
            auto mark_precommit = [&]() {
                auto& ds = impl_->dspark;
                if (impl_->lm_head_mode == 2 && ds.loaded && ds.b_precommit_kv != nullptr &&
                    impl_->shexp_stream != nullptr && impl_->b_shexp_xh != nullptr &&
                    T <= 8 && ds.fc.is_exl3() && ds.fc.cols <= 3u * (uint32_t)D && ds.n_swa > 0) {
                    bool all_wkv_exl3 = true;
                    for (int il = 0; il < ds.num_layers; ++il) {
                        if (!ds.layers[(size_t)il].wkv.is_exl3()) { all_wkv_exl3 = false; break; }
                    }
                    if (all_wkv_exl3) {
                        impl_->dspark_precommitted_pos = start_pos;
                        impl_->dspark_precommitted_T = T;
                        impl_->dspark_precommitted_slot = slot_id;
                    }
                }
            };
            if (impl_->lm_head_mode == 2 && impl_->chained_sampled_active) {
                static_assert(sizeof(SampledRowSummary) == 16, "SampledRowSummary must be 16 bytes");
                static_assert(sizeof(SampledCand) == sizeof(DsparkSampledCand), "SampledCand layout mismatch");
                auto& ds = impl_->dspark;
                int next_B = impl_->chained_draft_B;
                uint32_t V = (uint32_t)cfg.vocab_size;
                int cur_k = T - 1;
                std::memcpy(impl_->h_verify_in_pin, h_tokens, (size_t)T * sizeof(int32_t));
                cudaMemcpyAsync(impl_->d_verify_in, impl_->h_verify_in_pin, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
                if (impl_->chained_sampled_has_init_q && cur_k > 0) {
                    cudaMemcpyAsync(impl_->d_draft_q, impl_->h_init_q_pin, (size_t)cur_k * sizeof(DsparkDist), cudaMemcpyHostToDevice, impl_->stream);
                }
                if (tp_size > 1 && tp_rank > 0) {
                    cudaEventRecord(impl_->ev_worker_h2d_done, impl_->stream);
                    impl_->worker_h2d_pending = true;
                }

                SampledVerifyExtractArgs sargs{};
                fill_verify_row_args(sargs, 0, cur_k, nullptr, impl_->chained_sampled_temp, impl_->chained_sampled_top_p, nullptr, impl_->chained_sampled_top_k);
                const float* verify_logits = impl_->lm_head_tp ? impl_->b_logits_local : ds.b_logits_blk;
                int vocab_local = impl_->lm_head_tp ? (int)impl_->lm_head_local_v : cfg.vocab_size;
                int vocab_off = impl_->lm_head_tp ? (tp_rank * (int)impl_->lm_head_local_v) : 0;
                launch_sampled_verify_extract(
                    verify_logits, impl_->d_sampled_sums, impl_->d_sampled_cands,
                    T, 0, vocab_local, vocab_off, cfg.vocab_size, 0.0f, sargs, impl_->stream);

                const int num_shards = impl_->lm_head_tp ? tp_size : 1;
                DsparkTopKShardRow* verify_shards_dst = (num_shards == 1) ? impl_->d_topk_ag : impl_->d_topk_local;
                cuda_gguf::launch_dspark_pack_topk_rows(
                    impl_->d_sampled_sums, impl_->d_sampled_cands, (uint32_t)kSampledVerifyMaxCand,
                    verify_shards_dst, (uint32_t)T, impl_->stream);
                if (num_shards == 2) {
#ifdef WARPGRID_USE_IBVERBS
                    impl_->check_rdma_ok();
                    uint32_t n_u32 = (uint32_t)((size_t)T * (sizeof(DsparkTopKShardRow) / sizeof(uint32_t)));
                    cuda_gguf::launch_rdma_exchange_u32(
                        reinterpret_cast<const uint32_t*>(impl_->d_topk_local),
                        reinterpret_cast<uint32_t*>(impl_->d_topk_ag),
                        n_u32, (uint32_t)tp_rank,
                        impl_->comm.rdma.send_dev(), impl_->comm.rdma.recv_dev(),
                        DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                        impl_->comm.rdma.seq_dev(), impl_->comm.rdma.ctrl_elems_dev(),
                        impl_->comm.rdma.ctrl_doorbell_dev(), impl_->comm.rdma.ctrl_done_dev(),
                        impl_->comm.rdma.ctrl_abort_dev(), impl_->stream);
#endif
                }

                cuda_gguf::launch_dspark_sampled_verify_prepare_draft(
                    impl_->d_topk_ag, num_shards, T, cfg.vocab_size,
                    impl_->chained_sampled_temp, impl_->chained_sampled_top_p, impl_->chained_sampled_top_k,
                    impl_->chained_sampled_seed, impl_->d_draft_q, impl_->d_verify_in,
                    impl_->d_verify_emitted, impl_->d_pos_slot, ds.b_markov_toks, impl_->d_embed_toks,
                    impl_->d_sampled_chain_res, start_pos, slot_id, (uint32_t)next_B, ds.mask_token_id, impl_->stream);

                size_t slot_ring_off = (size_t)slot_id * (size_t)ds.n_swa * (size_t)ds.head_dim;
                for (int il = 0; il < ds.num_layers; ++il) {
                    const float* src_kv = ds.b_precommit_kv + (size_t)il * Impl::kPrecommitCap * (size_t)ds.head_dim;
                    cuda_gguf::launch_dspark_kv_ring_write_dcount(
                        src_kv, ds.kv_rings[(size_t)il] + slot_ring_off, impl_->d_verify_emitted,
                        (uint32_t)T, (uint32_t)start_pos, (uint32_t)ds.n_swa, (uint32_t)ds.head_dim, impl_->stream);
                }

                if (next_B > 0) {
                    cuda_gguf::launch_embed_bf16_to_f32(
                        impl_->d_embed_bf16, impl_->d_embed_toks, impl_->b_hidden,
                        (uint32_t)next_B, (uint32_t)D, V, impl_->stream);
                    if (ds.tp_sharded) impl_->check_rdma_ok();
                    cuda_check(cudaGraphLaunch(impl_->draft_graphs[next_B], impl_->stream), "chained_sampled_draft_graph_launch");
                    if (impl_->lm_head_tp && ds.markov_tp) {
                        impl_->run_draft_lm_head_local((uint32_t)next_B, (uint32_t)D);
                    }
                    const uint16_t* w1 = reinterpret_cast<const uint16_t*>(ds.markov_w1.ptr);
                    const uint16_t* w2 = reinterpret_cast<const uint16_t*>(ds.markov_w2.ptr);
                    const bool use_i8_markov = (ds.markov_w2_i8 != nullptr && ds.markov_w2_scale != nullptr &&
                                                ds.markov_rank <= 512 && (ds.markov_rank & 15) == 0 &&
                                                ((reinterpret_cast<uintptr_t>(ds.markov_w2_i8) & 15u) == 0u));
                    const float* base_draft_logits = impl_->lm_head_tp ? impl_->b_logits_local : ds.b_logits_blk;
                    float* markov_out_logits = impl_->lm_head_tp ? impl_->b_logits_ag : ds.b_markov_logits;
                    SampledVerifyExtractArgs margs{};
                    fill_verify_row_args(margs, 0, 0, nullptr, impl_->chained_sampled_temp, impl_->chained_sampled_top_p, nullptr, impl_->chained_sampled_top_k);
                    DsparkTopKShardRow* m_shards_dst = (num_shards == 1) ? impl_->d_topk_ag : impl_->d_topk_local;
                    for (int i = 0; i < next_B; ++i) {
                        const float* row_base = base_draft_logits + (size_t)i * (size_t)vocab_local;
                        if (use_i8_markov) {
                            cuda_gguf::launch_markov_bias_add_i8(
                                row_base, w1, ds.markov_w2_i8, ds.markov_w2_scale,
                                ds.b_markov_toks + i, markov_out_logits,
                                (uint32_t)vocab_local, (uint32_t)ds.markov_rank, impl_->stream, V);
                        } else {
                            cuda_gguf::launch_markov_bias_add_bf16(
                                row_base, w1, w2,
                                ds.b_markov_toks + i, markov_out_logits,
                                (uint32_t)vocab_local, (uint32_t)ds.markov_rank, impl_->stream, V);
                        }
                        launch_sampled_verify_extract(
                            markov_out_logits, impl_->d_sampled_sums, impl_->d_sampled_cands,
                            1, 0, vocab_local, vocab_off, cfg.vocab_size, 0.0f, margs, impl_->stream);
                        cuda_gguf::launch_dspark_pack_topk_rows(
                            impl_->d_sampled_sums, impl_->d_sampled_cands, (uint32_t)kSampledVerifyMaxCand,
                            m_shards_dst, 1u, impl_->stream);
                        if (num_shards == 2) {
#ifdef WARPGRID_USE_IBVERBS
                            impl_->check_rdma_ok();
                            uint32_t n_u32 = (uint32_t)(sizeof(DsparkTopKShardRow) / sizeof(uint32_t));
                            cuda_gguf::launch_rdma_exchange_u32(
                                reinterpret_cast<const uint32_t*>(impl_->d_topk_local),
                                reinterpret_cast<uint32_t*>(impl_->d_topk_ag),
                                n_u32, (uint32_t)tp_rank,
                                impl_->comm.rdma.send_dev(), impl_->comm.rdma.recv_dev(),
                                DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                                impl_->comm.rdma.seq_dev(), impl_->comm.rdma.ctrl_elems_dev(),
                                impl_->comm.rdma.ctrl_doorbell_dev(), impl_->comm.rdma.ctrl_done_dev(),
                                impl_->comm.rdma.ctrl_abort_dev(), impl_->stream);
#endif
                        }
                        cuda_gguf::launch_dspark_sampled_markov_step(
                            impl_->d_topk_ag, num_shards, cfg.vocab_size,
                            impl_->chained_sampled_temp, impl_->chained_sampled_top_p, impl_->chained_sampled_top_k,
                            impl_->chained_sampled_seed, (uint32_t)i,
                            impl_->d_draft_q, ds.b_markov_toks, impl_->d_sampled_chain_res, impl_->stream);
                    }
                    impl_->d_draft_q_valid = true;
                    impl_->d_draft_q_slot = slot_id;
                    impl_->d_draft_q_count = next_B;
                } else {
                    impl_->d_draft_q_valid = false;
                    impl_->d_draft_q_slot = -1;
                    impl_->d_draft_q_count = 0;
                }

                if (tp_size > 1 && tp_rank > 0) {
                    impl_->check_rdma_ok();
                    return 0;
                }
                cuda_check(cudaMemcpyAsync(impl_->h_sampled_chain_res_pin, impl_->d_sampled_chain_res,
                                           sizeof(DsparkChainedSampledResult), cudaMemcpyDeviceToHost, impl_->stream),
                           "copy_chained_sampled_res");
                cuda_check(cudaStreamSynchronize(impl_->stream), "forward_verify_chained_sampled_sync");
                impl_->check_rdma_ok();
                if (impl_->chained_sampled_verify_out) {
                    impl_->chained_sampled_verify_out->accepted = impl_->h_sampled_chain_res_pin->accepted;
                    impl_->chained_sampled_verify_out->next_token = impl_->h_sampled_chain_res_pin->bonus_tok;
                }
                if (impl_->chained_sampled_next_drafts_out && next_B > 0) {
                    for (int i = 0; i < next_B; ++i) {
                        impl_->chained_sampled_next_drafts_out[i] = impl_->h_sampled_chain_res_pin->next_drafts[i];
                    }
                }
                impl_->maybe_flush_expert_profile(false);
                return impl_->h_sampled_chain_res_pin->bonus_tok;
            }
            if (impl_->lm_head_mode == 2 && impl_->chained_draft_B > 0) {
                auto& ds = impl_->dspark;
                int next_B = impl_->chained_draft_B;
                uint32_t V = (uint32_t)cfg.vocab_size;
                std::memcpy(impl_->h_verify_in_pin, h_tokens, (size_t)T * sizeof(int32_t));
                cudaMemcpyAsync(impl_->d_verify_in, impl_->h_verify_in_pin, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
                if (tp_size > 1 && tp_rank > 0) {
                    cudaEventRecord(impl_->ev_worker_h2d_done, impl_->stream);
                    impl_->worker_h2d_pending = true;
                }
                uint32_t max_main_draft = impl_->active_tree ? (uint32_t)impl_->active_tree_k_main : (uint32_t)(T - 1);
                cuda_gguf::launch_verify_accept_prepare_draft(
                    impl_->d_verify_in, impl_->b_argmax, impl_->d_verify_emitted,
                    impl_->d_pos_slot, ds.b_markov_toks, impl_->d_embed_toks,
                    max_main_draft, start_pos, slot_id, (uint32_t)next_B, ds.mask_token_id, impl_->stream,
                    impl_->active_tree ? (uint32_t)impl_->active_tree_sib_off[0] : 0u,
                    impl_->active_tree ? (uint32_t)impl_->active_tree_sib_len[0] : 0u,
                    impl_->active_tree ? (uint32_t)impl_->active_tree_sib_off[1] : 0u,
                    impl_->active_tree ? (uint32_t)impl_->active_tree_sib_len[1] : 0u,
                    impl_->active_tree ? (uint32_t)impl_->active_tree_sib_depth[0] : 0u,
                    impl_->active_tree ? (uint32_t)impl_->active_tree_sib_depth[1] : 0u);
                size_t slot_ring_off = (size_t)slot_id * (size_t)ds.n_swa * (size_t)ds.head_dim;
                for (int il = 0; il < ds.num_layers; ++il) {
                    const float* src_kv = ds.b_precommit_kv + (size_t)il * Impl::kPrecommitCap * (size_t)ds.head_dim;
                    cuda_gguf::launch_dspark_kv_ring_write_dcount(
                        src_kv, ds.kv_rings[(size_t)il] + slot_ring_off, impl_->d_verify_emitted,
                        (uint32_t)T, (uint32_t)start_pos, (uint32_t)ds.n_swa, (uint32_t)ds.head_dim, impl_->stream);
                }
                cuda_gguf::launch_embed_bf16_to_f32(
                    impl_->d_embed_bf16, impl_->d_embed_toks, impl_->b_hidden,
                    (uint32_t)next_B, (uint32_t)D, V, impl_->stream);
                if (ds.tp_sharded) impl_->check_rdma_ok();
                cuda_check(cudaGraphLaunch(impl_->draft_graphs[next_B], impl_->stream), "chained_draft_graph_launch");
                if (impl_->lm_head_tp && ds.markov_tp) {
                    impl_->run_dspark_markov_tp(1, next_B, (uint32_t)D, V, nullptr, true);
                }
                if (tp_size > 1 && tp_rank > 0) {
                    impl_->check_rdma_ok();
                    return 0;
                }
                if (impl_->chained_next_probs_out != nullptr && ds.conf_w != nullptr && ds.b_conf_probs != nullptr) {
                    const uint16_t* w1 = reinterpret_cast<const uint16_t*>(ds.markov_w1.ptr);
                    cuda_gguf::launch_dspark_confidence_f16(
                        impl_->b_hidden, w1, ds.conf_w, ds.b_markov_toks, ds.b_conf_probs,
                        1u, (uint32_t)next_B, (uint32_t)D, (uint32_t)ds.markov_rank, V, impl_->stream);
                    cuda_check(cudaMemcpyAsync(impl_->chained_next_probs_out, ds.b_conf_probs,
                                               (size_t)next_B * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream), "copy_chained_conf");
                } else if (impl_->chained_next_probs_out != nullptr) {
                    for (int i = 0; i < next_B; ++i) impl_->chained_next_probs_out[i] = 0.5f;
                }
                if (impl_->verify_out_ptr) {
                    cuda_check(cudaMemcpyAsync(impl_->verify_out_ptr, impl_->b_argmax, (size_t)T * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_chained_verify");
                }
                if (impl_->chained_next_drafts_out) {
                    cuda_check(cudaMemcpyAsync(impl_->chained_next_drafts_out, ds.b_markov_toks + 1, (size_t)next_B * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_chained_drafts");
                }
                int32_t sib_mt_host[36] = {};
                bool want_sibs = (impl_->chained_next_sib_drafts_out != nullptr && impl_->chained_next_sib_probs_out != nullptr && ds.b_sib_probs != nullptr);
                if (want_sibs) {
                    cuda_check(cudaMemcpyAsync(sib_mt_host, ds.b_markov_toks, (size_t)(4 * (next_B + 1)) * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_chained_sib_toks");
                    cuda_check(cudaMemcpyAsync(impl_->chained_next_sib_probs_out, ds.b_sib_probs, 5u * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream), "copy_chained_sib_probs");
                }
                cuda_check(cudaStreamSynchronize(impl_->stream), "forward_verify_chained_sync");
                if (want_sibs) {
                    int n_cont = std::min(next_B, 3);
                    for (int s = 0; s < 2; ++s) {
                        for (int j = 0; j < 3; ++j) {
                            impl_->chained_next_sib_drafts_out[s][j] = (j < n_cont) ? sib_mt_host[(s + 1) * (next_B + 1) + 1 + j] : 0;
                        }
                    }
                    impl_->chained_next_sib_drafts_out[2][0] = (next_B >= 2) ? sib_mt_host[3 * (next_B + 1) + 2] : 0;
                    impl_->chained_next_sib_drafts_out[2][1] = (next_B >= 3) ? sib_mt_host[3 * (next_B + 1) + 3] : 0;
                    impl_->chained_next_sib_drafts_out[2][2] = 0;
                }
                impl_->check_rdma_ok();
                impl_->maybe_flush_expert_profile(false);
                return impl_->verify_out_ptr ? impl_->verify_out_ptr[0] : 0;
            }
            if (tp_size > 1 && tp_rank > 0) {
                cuda_check(cudaStreamSynchronize(impl_->stream), "forward_worker_sync");
                impl_->check_rdma_ok();
                if (impl_->dspark.tp_sharded) mark_precommit();
                return 0;
            }
            if (impl_->lm_head_mode == 1) {
                cuda_check(cudaStreamSynchronize(impl_->stream), "forward_skip_lm_sync");
                impl_->check_rdma_ok();
                return 0;
            }
            if (impl_->lm_head_mode == 2) {
                if (impl_->verify_out_ptr) {
                    cuda_check(cudaMemcpyAsync(impl_->verify_out_ptr, impl_->b_argmax, (size_t)T * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_verify_argmax");
                }
                cuda_check(cudaStreamSynchronize(impl_->stream), "forward_verify_sync");
                impl_->check_rdma_ok();
                mark_precommit();
                impl_->maybe_flush_expert_profile(false);
                return impl_->verify_out_ptr ? impl_->verify_out_ptr[0] : 0;
            }
            int32_t best = 0;
            cuda_check(cudaMemcpyAsync(&best, impl_->b_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_argmax");
            cuda_check(cudaStreamSynchronize(impl_->stream), "forward_sync");
            impl_->check_rdma_ok();
            impl_->maybe_flush_expert_profile(false);
            return best;
        };
        auto replay_if_cold_miss = [&](bool had_eager_tail = false) {
            if (!impl_->cold_moe_plan.active()) return;
            cuda_check(cudaMemcpyAsync(impl_->h_cold_miss_pin, impl_->d_cold_miss_flag, 5u * sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, impl_->stream), "cold_moe_graph_d2h");
            cuda_check(cudaStreamSynchronize(impl_->stream), "cold_moe_graph_sync");
            uint32_t local_first = (impl_->h_cold_miss_pin[0] != 0u) ? impl_->h_cold_miss_pin[4] : 0xFFFFFFFFu;
            uint32_t first_miss = (tp_size > 1)
                ? impl_->comm.ctrl.allreduce_min_u32(local_first, tp_rank)
                : local_first;
            if (first_miss == 0xFFFFFFFFu) {
                const uint32_t dyn_hits = impl_->h_cold_miss_pin[2];
                impl_->cold_moe_dyn_vram_hits += static_cast<uint64_t>(dyn_hits) +
                                                 (had_eager_tail ? static_cast<uint64_t>(impl_->h_cold_miss_pin[3]) : 0ull);
                if (dyn_hits > 0u) ++impl_->cold_moe_replays_suppressed;
                return;
            }
            impl_->cold_moe_graph_replays++;
            impl_->ingest_cold_dyn_slot_hits();
            impl_->cold_vram_cache.begin_step();
            bool local_ckpt_valid = !had_eager_tail && impl_->cold_ckpt_count > 0u && (size_t)T <= impl_->cold_ckpt_max_rows;
            bool all_ckpt_valid = (tp_size > 1)
                ? (impl_->comm.ctrl.allreduce_and_u8(local_ckpt_valid ? 1u : 0u, tp_rank) != 0u)
                : local_ckpt_valid;
            uint32_t replay_l = all_ckpt_valid
                ? ds_cold_moe_safe_checkpoint_layer(
                      first_miss, kDsColdMoeCkptStride, (uint32_t)cfg.num_hidden_layers,
                      cfg.topk_src.data(), cfg.topk_src.size())
                : 0u;
            if (impl_->d_expert_hit_counts != nullptr && impl_->d_expert_hit_counts_bak != nullptr) {
                size_t row_off = (size_t)replay_l * (size_t)cfg.n_routed_experts;
                size_t rem_layers = (size_t)cfg.num_hidden_layers - (size_t)replay_l;
                cuda_check(cudaMemcpyAsync(impl_->d_expert_hit_counts + row_off,
                                           impl_->d_expert_hit_counts_bak + row_off,
                                           rem_layers * (size_t)cfg.n_routed_experts * sizeof(uint64_t),
                                           cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_restore_hits");
            }
            if (replay_l > 0u) {
                size_t cidx = static_cast<size_t>(replay_l / kDsColdMoeCkptStride - 1u);
                if (impl_->cold_vram_cache.active() && impl_->b_cold_hits_ckpt != nullptr && impl_->h_cold_hits_ckpt_pin != nullptr) {
                    cuda_check(cudaMemcpyAsync(impl_->h_cold_hits_ckpt_pin, impl_->b_cold_hits_ckpt + cidx,
                                               sizeof(uint32_t), cudaMemcpyDeviceToHost, impl_->stream),
                               "cold_moe_d2h_prefix_hits");
                    cuda_check(cudaStreamSynchronize(impl_->stream), "cold_moe_prefix_hits_sync");
                    impl_->cold_moe_dyn_vram_hits += static_cast<uint64_t>(*impl_->h_cold_hits_ckpt_pin);
                }
                cuda_check(cudaMemcpyAsync(impl_->b_streams_a,
                                           impl_->b_cold_sa_ckpt + cidx * impl_->cold_ckpt_sa_stride,
                                           (size_t)T * hc * D * sizeof(uint16_t), cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_restore_sa_ckpt");
                cuda_check(cudaMemcpyAsync(impl_->b_hc_pre_b,
                                           impl_->b_cold_pre_ckpt + cidx * impl_->cold_ckpt_pre_stride,
                                           (size_t)T * hc * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_restore_pre_ckpt");
                cudaMemsetAsync(impl_->d_cold_miss_flag + 3, 0, sizeof(uint32_t), impl_->stream);
                emit_fwd_range((int)replay_l, cfg.num_hidden_layers, false, true, true);
            } else {
                cuda_check(cudaMemcpyAsync(impl_->b_hidden, impl_->b_cold_hidden_bak,
                                           (size_t)T * D * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_restore_hidden");
                emit_fwd_range(0, cfg.num_hidden_layers, true, true, true);
            }
            impl_->collect_eager_cold_dyn_hits();
        };
        const bool fwd_use_seg_resume = ds_cold_moe_use_segmented_resume(
            impl_->cold_moe_plan.active(), false, impl_->cold_moe_single_slot_resume);
        auto git = impl_->fwd_graphs.find(gkey);
        if (git == impl_->fwd_graphs.end()) {
            DsColdMoeGraphSegPlan plan = ds_cold_moe_build_graph_segments(
                cfg.num_hidden_layers, fwd_use_seg_resume, engram_overlap,
                cfg.ple_layers.data(), cfg.ple_layers.size(), impl_->cold_moe_seg_layers);
            int n_segs = plan.n_segs;
            Impl::SegGraph sg{};
            sg.plan = plan;
            sg.n_segs = n_segs;
            bool ok = true;
            bool any_seg_ran_graph = false;
            for (int s = 0; s < n_segs; ++s) {
                if (plan.engram_idx[s] >= 0) deliver_engram_layer(plan.engram_idx[s]);
                if (!ok) {
                    emit_fwd_range(plan.seg_start[s], plan.seg_end[s], s == 0, s == n_segs - 1, true);
                    continue;
                }
                cuda_check(cudaStreamSynchronize(impl_->stream), "graph_pre_sync");
                cudaGraph_t graph = nullptr;
                cudaError_t ce = cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeRelaxed);
                if (ce == cudaSuccess) {
                    emit_fwd_range(plan.seg_start[s], plan.seg_end[s], s == 0, s == n_segs - 1);
                    ce = cudaStreamEndCapture(impl_->stream, &graph);
                }
                cudaGraphExec_t exec = nullptr;
                if (ce == cudaSuccess && graph) {
                    ce = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                    graph = nullptr;
                }
                if (ce == cudaSuccess && exec) {
                    sg.seg[s] = exec;
                    impl_->check_rdma_ok();
                    cuda_check(cudaGraphLaunch(exec, impl_->stream), "fwd_graph_launch");
                    any_seg_ran_graph = true;
                } else {
                    if (tp_rank == 0) fprintf(stderr, "[cuda-graph] capture/instantiate failed (T=%d seg=%d): %s\n", T, s, cudaGetErrorString(ce));
                    if (graph) cudaGraphDestroy(graph);
                    if (exec) cudaGraphExecDestroy(exec);
                    sg.destroy();
                    impl_->graphs_disabled = true;
                    ok = false;
                    emit_fwd_range(plan.seg_start[s], plan.seg_end[s], s == 0, s == n_segs - 1, true);
                }
            }
            if (ok) {
                impl_->fwd_graphs[gkey] = sg;
                if (tp_rank == 0) fprintf(stderr, "[cuda-graph] captured forward T=%d lm_mode=%d segs=%d\n", T, impl_->lm_head_mode, n_segs);
                if (impl_->fwd_graphs.size() == 1u) {
                    impl_->log_mem_stage("warmup_graph", tp_rank, tp_size);
                }
            }
            if (tp_size > 1 && impl_->cold_moe_plan.active()) {
                any_seg_ran_graph = (impl_->comm.ctrl.allreduce_or_u8(any_seg_ran_graph ? 1u : 0u, tp_rank) != 0u);
            }
            if (any_seg_ran_graph) {
                replay_if_cold_miss(!ok);
            } else if (impl_->cold_vram_cache.active()) {
                impl_->collect_eager_cold_dyn_hits();
            }
            return finish_fwd_graph();
        } else if (!fwd_use_seg_resume) {
            const auto& sg = git->second;
            impl_->check_rdma_ok();
            for (int s = 0; s < sg.n_segs; ++s) {
                if (sg.plan.engram_idx[s] >= 0) deliver_engram_layer(sg.plan.engram_idx[s]);
                cuda_check(cudaGraphLaunch(sg.seg[s], impl_->stream), "fwd_graph_launch");
            }
            if (impl_->cold_moe_plan.active()) replay_if_cold_miss();
            return finish_fwd_graph();
        } else {
            const auto& sg = git->second;
            bool engram_delivered[2] = {false, false};
            uint64_t step_graph_dyn_hits = 0u;
            bool began_replay_step = false;
            bool need_flag_reset = true;
            int last_burst_start = 0;
            const bool early_abort = impl_->cold_moe_early_abort;
            auto st = ds_cold_moe_run_segmented_resume(
                sg.plan,
                early_abort,
                [&](int s) {
                    if (sg.plan.engram_idx[s] >= 0 && !engram_delivered[sg.plan.engram_idx[s]]) {
                        deliver_engram_layer(sg.plan.engram_idx[s]);
                        engram_delivered[sg.plan.engram_idx[s]] = true;
                    }
                    if (need_flag_reset) {
                        if (s > 0 && impl_->d_cold_miss_flag != nullptr) {
                            cudaMemsetAsync(impl_->d_cold_miss_flag, 0, 3u * sizeof(uint32_t), impl_->stream);
                            cudaMemsetAsync(impl_->d_cold_miss_flag + 4, 0xFF, sizeof(uint32_t), impl_->stream);
                        }
                        need_flag_reset = false;
                    }
                    impl_->check_rdma_ok();
                    cuda_check(cudaGraphLaunch(sg.seg[s], impl_->stream), "fwd_graph_launch");
                },
                [&](int s_begin, int s_end_excl) -> uint32_t {
                    (void)s_end_excl;
                    last_burst_start = s_begin;
                    need_flag_reset = true;
                    cuda_check(cudaMemcpyAsync(impl_->h_cold_miss_pin, impl_->d_cold_miss_flag, 5u * sizeof(uint32_t),
                                               cudaMemcpyDeviceToHost, impl_->stream), "cold_moe_graph_d2h");
                    cuda_check(cudaStreamSynchronize(impl_->stream), "cold_moe_graph_sync");
                    uint32_t local_first = (impl_->h_cold_miss_pin[0] != 0u) ? impl_->h_cold_miss_pin[4] : 0xFFFFFFFFu;
                    uint32_t first_miss = (tp_size > 1)
                        ? impl_->comm.ctrl.allreduce_min_u32(local_first, tp_rank)
                        : local_first;
                    if (first_miss == 0xFFFFFFFFu) {
                        step_graph_dyn_hits += static_cast<uint64_t>(impl_->h_cold_miss_pin[2]);
                    }
                    return first_miss;
                },
                [&](uint32_t first_miss, int s_miss) -> uint32_t {
                    for (int s = 0; s <= s_miss; ++s) {
                        int e_idx = sg.plan.engram_idx[s];
                        if (e_idx >= 0 && !engram_delivered[e_idx]) {
                            deliver_engram_layer(e_idx);
                            engram_delivered[e_idx] = true;
                        }
                    }
                    if (!began_replay_step) {
                        began_replay_step = true;
                        impl_->ingest_cold_dyn_slot_hits();
                        impl_->cold_vram_cache.begin_step();
                    }
                    bool local_ckpt_valid = impl_->cold_ckpt_count > 0u && (size_t)T <= impl_->cold_ckpt_max_rows;
                    bool all_ckpt_valid = (tp_size > 1)
                        ? (impl_->comm.ctrl.allreduce_and_u8(local_ckpt_valid ? 1u : 0u, tp_rank) != 0u)
                        : local_ckpt_valid;
                    uint32_t replay_l = all_ckpt_valid
                        ? ds_cold_moe_safe_checkpoint_layer(
                              first_miss, kDsColdMoeCkptStride, (uint32_t)cfg.num_hidden_layers,
                              cfg.topk_src.data(), cfg.topk_src.size())
                        : 0u;
                    if (impl_->d_expert_hit_counts != nullptr && impl_->d_expert_hit_counts_bak != nullptr) {
                        size_t row_off = (size_t)replay_l * (size_t)cfg.n_routed_experts;
                        size_t rem_layers = (size_t)cfg.num_hidden_layers - (size_t)replay_l;
                        cuda_check(cudaMemcpyAsync(impl_->d_expert_hit_counts + row_off,
                                                   impl_->d_expert_hit_counts_bak + row_off,
                                                   rem_layers * (size_t)cfg.n_routed_experts * sizeof(uint64_t),
                                                   cudaMemcpyDeviceToDevice, impl_->stream),
                                   "cold_moe_restore_hits");
                    }
                    if (replay_l > 0u) {
                        size_t cidx = static_cast<size_t>(replay_l / kDsColdMoeCkptStride - 1u);
                        if ((int)replay_l > sg.plan.seg_start[last_burst_start] &&
                            impl_->cold_vram_cache.active() && impl_->b_cold_hits_ckpt != nullptr && impl_->h_cold_hits_ckpt_pin != nullptr) {
                            cuda_check(cudaMemcpyAsync(impl_->h_cold_hits_ckpt_pin, impl_->b_cold_hits_ckpt + cidx,
                                                       sizeof(uint32_t), cudaMemcpyDeviceToHost, impl_->stream),
                                       "cold_moe_d2h_prefix_hits");
                            cuda_check(cudaStreamSynchronize(impl_->stream), "cold_moe_prefix_hits_sync");
                            step_graph_dyn_hits += static_cast<uint64_t>(*impl_->h_cold_hits_ckpt_pin);
                        }
                        cuda_check(cudaMemcpyAsync(impl_->b_streams_a,
                                                   impl_->b_cold_sa_ckpt + cidx * impl_->cold_ckpt_sa_stride,
                                                   (size_t)T * hc * D * sizeof(uint16_t), cudaMemcpyDeviceToDevice, impl_->stream),
                                   "cold_moe_restore_sa_ckpt");
                        cuda_check(cudaMemcpyAsync(impl_->b_hc_pre_b,
                                                   impl_->b_cold_pre_ckpt + cidx * impl_->cold_ckpt_pre_stride,
                                                   (size_t)T * hc * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                                   "cold_moe_restore_pre_ckpt");
                        cudaMemsetAsync(impl_->d_cold_miss_flag + 3, 0, sizeof(uint32_t), impl_->stream);
                        emit_fwd_range((int)replay_l, sg.plan.seg_end[s_miss], false, s_miss == sg.n_segs - 1, true);
                    } else {
                        cuda_check(cudaMemcpyAsync(impl_->b_hidden, impl_->b_cold_hidden_bak,
                                                   (size_t)T * D * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                                   "cold_moe_restore_hidden");
                        emit_fwd_range(0, sg.plan.seg_end[s_miss], true, s_miss == sg.n_segs - 1, true);
                    }
                    impl_->collect_eager_cold_dyn_hits();
                    return replay_l;
                },
                impl_->cold_moe_max_resumes);
            impl_->cold_moe_dyn_vram_hits += step_graph_dyn_hits;
            impl_->cold_moe_graph_replays += st.replays;
            impl_->cold_moe_graph_segments_resumed += st.segments_resumed;
            impl_->cold_moe_graph_replay_layers += st.replay_layers;
            if (st.replays == 0u && step_graph_dyn_hits > 0u) ++impl_->cold_moe_replays_suppressed;
            return finish_fwd_graph();
        }
        }
    }

    cuda_gguf::launch_mhc_expand(impl_->b_hidden, impl_->b_streams_a, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
    if (impl_->cold_moe_plan.active()) {
        impl_->ingest_cold_dyn_slot_hits();
        impl_->cold_vram_cache.begin_step();
        impl_->sync_cold_vram_cache_dir_async();
        if (impl_->d_cold_miss_flag != nullptr) {
            cudaMemsetAsync(impl_->d_cold_miss_flag + 3, 0, sizeof(uint32_t), impl_->stream);
        }
    }

    float* pre_attn = impl_->b_hc_pre_a;
    float* pre_ffn = impl_->b_hc_pre_b;
    size_t slot_kv_elems = impl_->kv_ring_cap * (size_t)cfg.head_dim;
    size_t slot_kv_off = (size_t)slot_id * slot_kv_elems;
    size_t slot_kv_sc_elems = impl_->kv_ring_cap * 8u;
    size_t slot_kv_sc_off = (size_t)slot_id * slot_kv_sc_elems;
    size_t slot_cr_elems = impl_->comp_raw_cap * (size_t)cfg.head_dim;
    size_t slot_cr_off = (size_t)slot_id * slot_cr_elems;

    auto prof_mark = [&](double& acc, std::chrono::steady_clock::time_point& t_prev) {
        if (!profile_stages) return;
        cudaStreamSynchronize(impl_->stream);
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;
    };
    auto t_prof = std::chrono::steady_clock::now();
    if (profile_stages) {
        cudaStreamSynchronize(impl_->stream);
        t_prof = std::chrono::steady_clock::now();
        impl_->prof.steps += 1;
    }

    bool have_inv_rms = false;
    bool have_hc_raw = false;
    auto can_fuse_hc_fn = [&](const CudaWeightBuf& fn) -> bool {
        return T >= 32 && hc == 4u && (D & 63u) == 0u && !fn.is_exl3() &&
               fn.type == GgmlType::BF16 && fn.rows == 24u && fn.cols == 4u * (uint32_t)D;
    };
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = impl_->layers[(size_t)l];
        auto& kv = impl_->kv_caches[(size_t)l];

        int e_idx = cfg.engram_index(l);
        if (e_idx >= 0 && impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0) {
            have_inv_rms = false;
            have_hc_raw = false;
            if (engram_overlap && (e_idx == 0 || e_idx == 1)) {
                deliver_engram_layer(e_idx);
            } else if (async_engram_l0 && e_idx == 0) {
                size_t ple_dim = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
                if (tp_size <= 1 || tp_rank == 0) {
                    engram.wait_prefetch();
                    zero_engram_image_rows(impl_->h_engram_tmp.data(), ple_dim);
                    cudaMemcpyAsync(impl_->b_engram_rows[0], impl_->h_engram_tmp.data(),
                                    (size_t)T * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
                }
                if (tp_size > 1) {
                    impl_->comm.broadcast_f32(impl_->b_engram_rows[0], (size_t)T * ple_dim, 0, impl_->stream);
                }
                if ((tp_size <= 1 || tp_rank == 0) && engram.is_open()) {
                    std::vector<int32_t> row_ids((size_t)cfg.ple_n_heads, 0);
                    std::vector<uint64_t> rows1((size_t)T * (size_t)cfg.ple_n_heads, 0);
                    if (bp.active) {
                        for (int r = 0; r < bp.n_reqs; ++r) {
                            const auto& hist = impl_->slot_tok_history[(size_t)bp.slots[r]];
                            for (int t = 0; t < bp.lens[r]; ++t) {
                                cfg.engram_hash_token(1, hist, bp.pos[r] + t, row_ids.data());
                                for (int h = 0; h < cfg.ple_n_heads; ++h) {
                                    rows1[(size_t)(bp.offs[r] + t) * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)row_ids[(size_t)h];
                                }
                            }
                        }
                    } else {
                        const auto& hist = impl_->slot_tok_history[(size_t)slot_id];
                        for (int t = 0; t < T; ++t) {
                            cfg.engram_hash_token(1, hist, start_pos + t, row_ids.data());
                            for (int h = 0; h < cfg.ple_n_heads; ++h) {
                                rows1[(size_t)t * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)row_ids[(size_t)h];
                            }
                        }
                    }
                    engram.prefetch_layer_rows_async(cfg.ple_layers[1], std::move(rows1),
                                                     impl_->h_engram_tmp_async.data(), (size_t)cfg.ple_head_dim);
                }
            } else if (async_engram_l1 && e_idx == 1) {
                size_t ple_dim = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
                if (tp_size <= 1 || tp_rank == 0) {
                    engram.wait_prefetch();
                    zero_engram_image_rows(impl_->h_engram_tmp_async.data(), ple_dim);
                    cudaMemcpyAsync(impl_->b_engram_rows[1], impl_->h_engram_tmp_async.data(),
                                    (size_t)T * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
                }
                if (tp_size > 1) {
                    impl_->comm.broadcast_f32(impl_->b_engram_rows[1], (size_t)T * ple_dim, 0, impl_->stream);
                }
            }
            size_t ple_dim_l = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
            impl_->run_engram_apply_chunked(lw.engram_kv, impl_->b_engram_rows[(size_t)e_idx], impl_->b_streams_a, lw.engram_gate,
                                            (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, ple_dim_l);
        }

        if (encoder_only && l == impl_->comp_stop_layer) {
            int ratio_c = cfg.compress_ratio_for(l);
            if (ratio_c > 0 && cfg.kv_src[(size_t)l] == l) {
                cuda_gguf::launch_hc_pre(impl_->b_streams_a, pre_ffn, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.attn_norm, impl_->b_norm, (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                impl_->run_linear(lw.comp_wkv, impl_->b_norm, impl_->b_comp_tmp_kv, (uint32_t)T);
                impl_->copy_to_comp_raw_ring(kv.comp_raw_kv + slot_cr_off, impl_->b_comp_tmp_kv, start_pos, T, (size_t)cfg.head_dim);
                if (ratio_c > 1 && kv.comp_raw_score) {
                    impl_->run_linear(lw.comp_wgate, impl_->b_norm, impl_->b_comp_tmp_score, (uint32_t)T);
                    impl_->copy_to_comp_raw_ring(kv.comp_raw_score + slot_cr_off, impl_->b_comp_tmp_score, start_pos, T, (size_t)cfg.head_dim);
                }
                uint32_t total_comp_c = (uint32_t)((start_pos + T) / ratio_c);
                uint32_t first_blk_c = (uint32_t)(start_pos / ratio_c);
                if (total_comp_c > first_blk_c) {
                    uint32_t n_new_c = total_comp_c - first_blk_c;
                    size_t max_comp_c = (size_t)(max_seq_len / ratio_c) + 16;
                    float freq_base_c = cfg.compress_rope_freq_base;
                    cuda_gguf::launch_comp_group_reduce(kv.comp_raw_kv + slot_cr_off,
                                                        kv.comp_raw_score ? (kv.comp_raw_score + slot_cr_off) : nullptr,
                                                        lw.comp_norm, impl_->b_comp_tmp_kv, n_new_c, (uint32_t)ratio_c,
                                                        (uint32_t)cfg.head_dim, cfg.rms_norm_eps, impl_->stream,
                                                        first_blk_c * (uint32_t)ratio_c, (uint32_t)impl_->comp_raw_cap);
                    impl_->run_linear(lw.idx_k, impl_->b_comp_tmp_kv, impl_->b_idx_k_tmp, n_new_c);
                    cuda_gguf::launch_rmsnorm(impl_->b_idx_k_tmp, lw.idx_k_norm, impl_->b_idx_k_tmp,
                                              n_new_c, (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps, impl_->stream);
                    if (n_rot >= 2u) {
                        uint32_t ik_nope_c = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                        cuda_gguf::launch_rope_partial(impl_->b_idx_k_tmp, n_new_c, first_blk_c * (uint32_t)ratio_c, (uint32_t)ratio_c,
                                                       1u, (uint32_t)cfg.index_head_dim, ik_nope_c, n_rot, 0u, freq_base_c, impl_->stream);
                        cuda_gguf::launch_rope_partial(impl_->b_comp_tmp_kv, n_new_c, first_blk_c * (uint32_t)ratio_c, (uint32_t)ratio_c,
                                                       1u, (uint32_t)cfg.head_dim, n_nope, n_rot, 0u, freq_base_c, impl_->stream);
                    }
                    const int32_t* s_slot_bt = impl_->csa2_paged
                        ? (impl_->d_comp_block_table + (size_t)slot_id * (size_t)impl_->csa2_max_blocks_per_slot) : nullptr;
                    uint32_t s_epb = impl_->csa2_paged ? (uint32_t)csa2_entries_per_block(ratio_c) : 0u;
                    size_t s_ik_off = impl_->csa2_paged ? 0u : ((size_t)slot_id * max_comp_c * (size_t)cfg.index_head_dim);
                    size_t s_kv_comp_off = impl_->csa2_paged ? 0u : ((size_t)slot_id * max_comp_c * (size_t)cfg.head_dim);
                    size_t s_sc_comp_off = impl_->csa2_paged ? 0u : ((size_t)slot_id * max_comp_c * 8u);
                    cuda_gguf::launch_kv_write_f16(impl_->b_idx_k_tmp,
                                                   kv.comp_ik + s_ik_off,
                                                   n_new_c, first_blk_c, (uint32_t)cfg.index_head_dim, impl_->stream,
                                                   0u, s_slot_bt, s_epb);
                    if (kv.comp_kv) {
                        cuda_gguf::launch_kv_write_fp8(impl_->b_comp_tmp_kv,
                                                       kv.comp_kv + s_kv_comp_off,
                                                       kv.comp_kv_scales + s_sc_comp_off,
                                                       n_new_c, first_blk_c, (uint32_t)cfg.head_dim, impl_->stream,
                                                       0u, s_slot_bt, s_epb);
                    } else {
                        cuda_gguf::launch_kv_write_f16(impl_->b_comp_tmp_kv,
                                                       kv.comp_kv_f16 + s_kv_comp_off,
                                                       n_new_c, first_blk_c, (uint32_t)cfg.head_dim, impl_->stream,
                                                       0u, s_slot_bt, s_epb);
                    }
                }
            }
            break;
        }

        if (impl_->dspark.loaded && (size_t)l < impl_->dspark.layer_to_tap.size() && impl_->dspark.layer_to_tap[(size_t)l] >= 0) {
            cuda_gguf::launch_hc_mean_to_tap(impl_->b_streams_a, impl_->dspark.b_taps,
                                             (uint32_t)T, (uint32_t)D, hc,
                                             (uint32_t)impl_->dspark.target_layers.size(),
                                             (uint32_t)impl_->dspark.layer_to_tap[(size_t)l], impl_->stream);
        }

        impl_->encode_hc_mixes(impl_->b_streams_a, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                               pre_attn, impl_->b_hc_post, impl_->b_hc_comb,
                               (uint32_t)T, (uint32_t)D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps,
                               have_inv_rms, have_hc_raw);
        have_inv_rms = false;
        have_hc_raw = false;

        int ratio = cfg.compress_ratio_for(l);
        uint32_t total_comp_blocks = (!bp.active && ratio > 0) ? (uint32_t)((start_pos + T) / ratio) : 0u;
        int first_need_pos = (ratio > 0)
            ? ((int)(topk_cap + 1u) * ratio - 1)
            : (start_pos + T);
        bool bp_any_need_idx = false;
        if (bp.active && ratio > 0 && cfg.topk_src[(size_t)l] == l) {
            for (int r = 0; r < bp.n_reqs; ++r) {
                if (bp.pos[r] + bp.lens[r] > first_need_pos) { bp_any_need_idx = true; break; }
            }
        }
        bool need_idx_proj = (ratio > 0 && cfg.topk_src[(size_t)l] == l) &&
                             (bp.active ? bp_any_need_idx : (total_comp_blocks > 0u && (start_pos + T) > first_need_pos));
        bool need_attn_b_norm = (ratio > 0) && (cfg.kv_src[(size_t)l] == l || need_idx_proj);
        bool need_qr_norm = need_idx_proj;

        if (T >= 32 && lw.wq_a.is_exl3() && lw.wkv.is_exl3() &&
            lw.wq_a.cols == (uint32_t)D && lw.wkv.cols == (uint32_t)D && (((uint32_t)D) & 127u) == 0u) {
            prof_mark(impl_->prof.mhc_ms, t_prof);
            uint16_t* xh_a = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
            uint16_t* xh_b = xh_a + (size_t)T * D;
            if (l > 0) {
                cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                    impl_->b_streams_a, pre_ffn, lw.attn_norm, lw.wq_a.exl3_suh, lw.wkv.exl3_suh,
                    xh_a, xh_b, need_attn_b_norm ? impl_->b_norm : nullptr,
                    (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream);
            } else {
                if (e_idx >= 0 && impl_->has_engram) {
                    cuda_gguf::launch_bf16_stream0_to_f32(impl_->b_streams_a, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                }
                cuda_exl3::launch_rmsnorm_hadamard128_pre_dual_f16(
                    impl_->b_hidden, lw.attn_norm, lw.wq_a.exl3_suh, lw.wkv.exl3_suh,
                    xh_a, xh_b, need_attn_b_norm ? impl_->b_norm : nullptr,
                    (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
            }
            cuda_exl3::launch_exl3_gemv_from_xh_f16(
                xh_a, lw.wq_a.ptr, lw.wq_a.exl3_svh, impl_->b_qr,
                (uint32_t)T, lw.wq_a.rows, lw.wq_a.cols, lw.wq_a.exl3_bits, impl_->stream, lw.wq_a.exl3_n_major);
            cuda_exl3::launch_exl3_gemv_from_xh_f16(
                xh_b, lw.wkv.ptr, lw.wkv.exl3_svh, impl_->b_kv,
                (uint32_t)T, lw.wkv.rows, lw.wkv.cols, lw.wkv.exl3_bits, impl_->stream, lw.wkv.exl3_n_major);
        } else {
            if (l > 0) {
                cuda_gguf::launch_hc_pre(impl_->b_streams_a, pre_ffn, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
            } else if (e_idx >= 0 && impl_->has_engram) {
                cuda_gguf::launch_bf16_stream0_to_f32(impl_->b_streams_a, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
            }
            prof_mark(impl_->prof.mhc_ms, t_prof);
            cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.attn_norm, impl_->b_norm, (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
            impl_->run_dual_linear(lw.wq_a, lw.wkv, impl_->b_norm, impl_->b_qr, impl_->b_kv, (uint32_t)T);
        }
        float freq_base_l = (ratio != 0) ? cfg.compress_rope_freq_base : cfg.rope_freq_base;
        bool all_reqs_ge32 = true;
        if (bp.active) {
            for (int r = 0; r < bp.n_reqs; ++r) {
                if (bp.lens[r] < 32) { all_reqs_ge32 = false; break; }
            }
        }
        bool fuse_prefill_qo_rope = (T >= 32 && all_reqs_ge32 && cfg.head_dim == 512 && impl_->local_heads >= 8u && n_rot == 64u && n_nope == 448u);
        bool q_is_bf16 = (!bp.active && fuse_prefill_qo_rope && kv.kv_cache != nullptr &&
                          lw.wq_b.is_exl3() && lw.wq_b.cols == (uint32_t)cfg.q_lora_rank &&
                          (((uint32_t)cfg.q_lora_rank) & 127u) == 0u && (lw.wq_b.rows & 127u) == 0u);
        if (T >= 32 && lw.wq_b.is_exl3() && lw.wq_b.cols == (uint32_t)cfg.q_lora_rank &&
            (((uint32_t)cfg.q_lora_rank) & 127u) == 0u) {
            uint16_t* xh_q = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
            cuda_exl3::launch_rmsnorm_hadamard128_pre_f16(
                impl_->b_qr, lw.attn_q_a_norm, lw.wq_b.exl3_suh,
                xh_q, need_qr_norm ? impl_->b_qr_norm : nullptr,
                (uint32_t)T, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, impl_->stream);
            if (q_is_bf16) {
                cuda_exl3::launch_exl3_prefill_dense_f16_to_bf16(
                    xh_q, lw.wq_b.ptr, lw.wq_b.exl3_svh, reinterpret_cast<uint16_t*>(impl_->b_q),
                    (uint32_t)T, lw.wq_b.rows, lw.wq_b.cols, lw.wq_b.exl3_bits, impl_->stream, false, lw.wq_b.exl3_n_major);
            } else {
                cuda_exl3::launch_exl3_gemv_from_xh_f16(
                    xh_q, lw.wq_b.ptr, lw.wq_b.exl3_svh, impl_->b_q,
                    (uint32_t)T, lw.wq_b.rows, lw.wq_b.cols, lw.wq_b.exl3_bits, impl_->stream, lw.wq_b.exl3_n_major);
            }
        } else {
            cuda_gguf::launch_rmsnorm(impl_->b_qr, lw.attn_q_a_norm, impl_->b_qr_norm, (uint32_t)T, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, impl_->stream);
            impl_->run_linear(lw.wq_b, impl_->b_qr_norm, impl_->b_q, (uint32_t)T);
        }
        cuda_gguf::launch_rmsnorm(impl_->b_kv, lw.attn_kv_norm, impl_->b_kv_norm, (uint32_t)T, (uint32_t)cfg.head_dim, cfg.rms_norm_eps, impl_->stream);

        if (bp.active) {
            for (int r = 0; r < bp.n_reqs; ++r) {
                int r_len = bp.lens[r];
                int r_pos = bp.pos[r];
                int r_off = bp.offs[r];
                size_t r_kv_off = (size_t)bp.slots[r] * slot_kv_elems;
                float* b_q_r = impl_->b_q + (size_t)r_off * (size_t)impl_->local_heads * (size_t)cfg.head_dim;
                float* b_kv_r = impl_->b_kv_norm + (size_t)r_off * (size_t)cfg.head_dim;
                if (n_rot >= 2u) {
                    if (!fuse_prefill_qo_rope) {
                        cuda_gguf::launch_rope_partial(b_q_r, (uint32_t)r_len, (uint32_t)r_pos, 1u,
                                                       impl_->local_heads, (uint32_t)cfg.head_dim, n_nope, n_rot, 0u, freq_base_l, impl_->stream);
                    }
                    cuda_gguf::launch_rope_partial(b_kv_r, (uint32_t)r_len, (uint32_t)r_pos, 1u,
                                                   1u, (uint32_t)cfg.head_dim, n_nope, n_rot, 0u, freq_base_l, impl_->stream);
                }
                if (kv.kv_cache) {
                    cuda_gguf::launch_kv_write_fp8(b_kv_r, kv.kv_cache + r_kv_off,
                                                   kv.kv_scales + (size_t)bp.slots[r] * slot_kv_sc_elems,
                                                   (uint32_t)r_len, (uint32_t)r_pos, (uint32_t)cfg.head_dim, impl_->stream,
                                                   (uint32_t)impl_->kv_ring_cap);
                } else {
                    cuda_gguf::launch_kv_write_f16(b_kv_r, kv.kv_cache_f16 + r_kv_off,
                                                   (uint32_t)r_len, (uint32_t)r_pos, (uint32_t)cfg.head_dim, impl_->stream,
                                                   (uint32_t)impl_->kv_ring_cap);
                }
            }
            prof_mark(impl_->prof.attn_proj_ms, t_prof);

            if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                impl_->run_linear(lw.comp_wkv, impl_->b_norm, impl_->b_comp_tmp_kv, (uint32_t)T);
                if (ratio > 1 && kv.comp_raw_score) {
                    impl_->run_linear(lw.comp_wgate, impl_->b_norm, impl_->b_comp_tmp_score, (uint32_t)T);
                }
                for (int r = 0; r < bp.n_reqs; ++r) {
                    size_t r_cr_off = (size_t)bp.slots[r] * slot_cr_elems;
                    size_t r_src = (size_t)bp.offs[r] * (size_t)cfg.head_dim;
                    impl_->copy_to_comp_raw_ring(kv.comp_raw_kv + r_cr_off, impl_->b_comp_tmp_kv + r_src, bp.pos[r], bp.lens[r], (size_t)cfg.head_dim);
                    if (ratio > 1 && kv.comp_raw_score) {
                        impl_->copy_to_comp_raw_ring(kv.comp_raw_score + r_cr_off, impl_->b_comp_tmp_score + r_src, bp.pos[r], bp.lens[r], (size_t)cfg.head_dim);
                    }
                }
                size_t max_comp = (size_t)(max_seq_len / ratio) + 16;
                for (int r = 0; r < bp.n_reqs; ++r) {
                    uint32_t r_total_comp = (uint32_t)((bp.pos[r] + bp.lens[r]) / ratio);
                    uint32_t first_blk = (uint32_t)(bp.pos[r] / ratio);
                    if (r_total_comp <= first_blk) continue;
                    uint32_t n_new = r_total_comp - first_blk;
                    size_t r_cr_off = (size_t)bp.slots[r] * slot_cr_elems;

                    cuda_gguf::launch_comp_group_reduce(kv.comp_raw_kv + r_cr_off,
                                                        kv.comp_raw_score ? (kv.comp_raw_score + r_cr_off) : nullptr,
                                                        lw.comp_norm, impl_->b_comp_tmp_kv, n_new, (uint32_t)ratio,
                                                        (uint32_t)cfg.head_dim, cfg.rms_norm_eps, impl_->stream,
                                                        first_blk * (uint32_t)ratio, (uint32_t)impl_->comp_raw_cap);
                    impl_->run_linear(lw.idx_k, impl_->b_comp_tmp_kv, impl_->b_idx_k_tmp, n_new);
                    cuda_gguf::launch_rmsnorm(impl_->b_idx_k_tmp, lw.idx_k_norm, impl_->b_idx_k_tmp,
                                              n_new, (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps, impl_->stream);
                    if (n_rot >= 2u) {
                        uint32_t ik_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                        cuda_gguf::launch_rope_partial(impl_->b_idx_k_tmp, n_new, first_blk * (uint32_t)ratio, (uint32_t)ratio,
                                                       1u, (uint32_t)cfg.index_head_dim, ik_nope, n_rot, 0u, freq_base_l, impl_->stream);
                        cuda_gguf::launch_rope_partial(impl_->b_comp_tmp_kv, n_new, first_blk * (uint32_t)ratio, (uint32_t)ratio,
                                                       1u, (uint32_t)cfg.head_dim, n_nope, n_rot, 0u, freq_base_l, impl_->stream);
                    }
                    const int32_t* r_slot_bt = impl_->csa2_paged
                        ? (impl_->d_comp_block_table + (size_t)bp.slots[r] * (size_t)impl_->csa2_max_blocks_per_slot) : nullptr;
                    uint32_t r_epb = impl_->csa2_paged ? (uint32_t)csa2_entries_per_block(ratio) : 0u;
                    size_t r_ik_off = impl_->csa2_paged ? 0u : ((size_t)bp.slots[r] * max_comp * (size_t)cfg.index_head_dim);
                    size_t r_kv_comp_off = impl_->csa2_paged ? 0u : ((size_t)bp.slots[r] * max_comp * (size_t)cfg.head_dim);
                    size_t r_sc_comp_off = impl_->csa2_paged ? 0u : ((size_t)bp.slots[r] * max_comp * 8u);
                    cuda_gguf::launch_kv_write_f16(impl_->b_idx_k_tmp,
                                                   kv.comp_ik + r_ik_off,
                                                   n_new, first_blk, (uint32_t)cfg.index_head_dim, impl_->stream,
                                                   0u, r_slot_bt, r_epb);
                    if (kv.comp_kv) {
                        cuda_gguf::launch_kv_write_fp8(impl_->b_comp_tmp_kv,
                                                       kv.comp_kv + r_kv_comp_off,
                                                       kv.comp_kv_scales + r_sc_comp_off,
                                                       n_new, first_blk, (uint32_t)cfg.head_dim, impl_->stream,
                                                       0u, r_slot_bt, r_epb);
                    } else {
                        cuda_gguf::launch_kv_write_f16(impl_->b_comp_tmp_kv,
                                                       kv.comp_kv_f16 + r_kv_comp_off,
                                                       n_new, first_blk, (uint32_t)cfg.head_dim, impl_->stream,
                                                       0u, r_slot_bt, r_epb);
                    }
                }
            }
            if (ratio > 0 && cfg.topk_src[(size_t)l] == l) {
                int src_kv_l = cfg.kv_src[(size_t)l];
                size_t max_comp = (size_t)(max_seq_len / ratio) + 16;
                bool bp_all_need_full_idx = (bp.n_reqs > 0);
                for (int r = 0; r < bp.n_reqs; ++r) {
                    uint32_t r_total_comp = (uint32_t)((bp.pos[r] + bp.lens[r]) / ratio);
                    if (r_total_comp == 0u || bp.pos[r] < first_need_pos) {
                        bp_all_need_full_idx = false;
                        break;
                    }
                }
                if (bp_all_need_full_idx) {
                    impl_->run_linear(lw.idx_q_b, impl_->b_qr_norm, impl_->b_idx_q, (uint32_t)T);
                    impl_->run_linear(lw.idx_proj, impl_->b_norm, impl_->b_idx_w, (uint32_t)T);
                }
                for (int r = 0; r < bp.n_reqs; ++r) {
                    uint32_t r_total_comp = (uint32_t)((bp.pos[r] + bp.lens[r]) / ratio);
                    if (r_total_comp == 0u) continue;
                    int r_pos = bp.pos[r];
                    int r_len = bp.lens[r];
                    int r_off = bp.offs[r];
                    size_t slot_ik_off = impl_->csa2_paged ? 0u : ((size_t)bp.slots[r] * max_comp * (size_t)cfg.index_head_dim);
                    const int32_t* r_slot_bt = impl_->csa2_paged
                        ? (impl_->d_comp_block_table + (size_t)bp.slots[r] * (size_t)impl_->csa2_max_blocks_per_slot) : nullptr;
                    uint32_t r_epb = impl_->csa2_paged ? (uint32_t)csa2_entries_per_block(ratio) : 0u;
                    if (r_pos + r_len > first_need_pos) {
                        int skip_t = std::max(0, first_need_pos - r_pos);
                        uint32_t need_t = (uint32_t)(r_len - skip_t);
                        float* idx_q_dst = impl_->b_idx_q + (size_t)(r_off + skip_t) * (size_t)cfg.index_head_count * (size_t)cfg.index_head_dim;
                        if (!bp_all_need_full_idx) {
                            impl_->run_linear(lw.idx_q_b, impl_->b_qr_norm + (size_t)(r_off + skip_t) * (size_t)cfg.q_lora_rank, idx_q_dst, need_t);
                        }
                        if (n_rot >= 2u) {
                            uint32_t iq_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                            cuda_gguf::launch_rope_partial(idx_q_dst, need_t, (uint32_t)(r_pos + skip_t), 1u,
                                                           (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim, iq_nope, n_rot, 0u, freq_base_l, impl_->stream);
                        }
                        if (!bp_all_need_full_idx) {
                            impl_->run_linear(lw.idx_proj, impl_->b_norm + (size_t)(r_off + skip_t) * D,
                                              impl_->b_idx_w + (size_t)(r_off + skip_t) * (size_t)cfg.index_head_count, need_t);
                        }
                    }
                    auto run_idx_slice = [&](uint32_t tc_beg, uint32_t tc_end) {
                        for (uint32_t tc = tc_beg; tc < tc_end; tc += Impl::kIdxScoreTile) {
                            uint32_t tn = std::min<uint32_t>(Impl::kIdxScoreTile, tc_end - tc);
                            cuda_gguf::launch_indexer_score_topk(
                                impl_->b_idx_q + (size_t)(r_off + (int)tc) * (size_t)cfg.index_head_count * (size_t)cfg.index_head_dim,
                                impl_->kv_caches[(size_t)src_kv_l].comp_ik + slot_ik_off,
                                impl_->b_idx_w + (size_t)(r_off + (int)tc) * (size_t)cfg.index_head_count,
                                impl_->b_idx_scores,
                                kv.topk_sel + (size_t)(r_off + (int)tc) * topk_cap,
                                tn, (uint32_t)(r_pos + (int)tc), r_total_comp,
                                (uint32_t)(max_seq_len + 1), (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                                (uint32_t)ratio, (uint32_t)cfg.sliding_window, topk_cap,
                                1.0f / std::sqrt((float)(cfg.index_head_dim * cfg.index_head_count)), impl_->stream,
                                false, r_slot_bt, r_epb);
                        }
                    };
                    Csa2IndexerTpShard idx_sh = plan_csa2_indexer_tp_shard(
                        (uint32_t)r_len, r_total_comp, topk_cap, tp_size, tp_rank);
                    run_idx_slice(idx_sh.shard_begin, idx_sh.shard_begin + idx_sh.shard_len);
                    if (idx_sh.active) {
                        impl_->comm.allgather_u8(
                            kv.topk_sel + (size_t)(r_off + (int)idx_sh.shard_begin) * topk_cap,
                            kv.topk_sel + (size_t)r_off * topk_cap,
                            (size_t)idx_sh.shard_len * topk_cap * sizeof(int32_t), impl_->stream);
                        if (idx_sh.tail_begin < (uint32_t)r_len) {
                            run_idx_slice(idx_sh.tail_begin, (uint32_t)r_len);
                        }
                    }
                }
            }
            prof_mark(impl_->prof.indexer_ms, t_prof);
        } else {
            if (n_rot >= 2u) {
                if (!fuse_prefill_qo_rope) {
                    cuda_gguf::launch_rope_partial(impl_->b_q, (uint32_t)T, (uint32_t)start_pos, 1u,
                                                   impl_->local_heads, (uint32_t)cfg.head_dim, n_nope, n_rot, 0u, freq_base_l, impl_->stream);
                }
                cuda_gguf::launch_rope_partial(impl_->b_kv_norm, (uint32_t)T, (uint32_t)start_pos, 1u,
                                               1u, (uint32_t)cfg.head_dim, n_nope, n_rot, 0u, freq_base_l, impl_->stream);
            }

            if (kv.kv_cache) {
                cuda_gguf::launch_kv_write_fp8(impl_->b_kv_norm, kv.kv_cache + slot_kv_off,
                                               kv.kv_scales + slot_kv_sc_off,
                                               (uint32_t)T, (uint32_t)start_pos, (uint32_t)cfg.head_dim, impl_->stream,
                                               (uint32_t)impl_->kv_ring_cap);
            } else {
                cuda_gguf::launch_kv_write_f16(impl_->b_kv_norm, kv.kv_cache_f16 + slot_kv_off,
                                               (uint32_t)T, (uint32_t)start_pos, (uint32_t)cfg.head_dim, impl_->stream,
                                               (uint32_t)impl_->kv_ring_cap);
            }
            prof_mark(impl_->prof.attn_proj_ms, t_prof);

            if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                impl_->run_linear(lw.comp_wkv, impl_->b_norm, impl_->b_comp_tmp_kv, (uint32_t)T);
                impl_->copy_to_comp_raw_ring(kv.comp_raw_kv + slot_cr_off, impl_->b_comp_tmp_kv, start_pos, T, (size_t)cfg.head_dim);
                if (ratio > 1 && kv.comp_raw_score) {
                    impl_->run_linear(lw.comp_wgate, impl_->b_norm, impl_->b_comp_tmp_score, (uint32_t)T);
                    impl_->copy_to_comp_raw_ring(kv.comp_raw_score + slot_cr_off, impl_->b_comp_tmp_score, start_pos, T, (size_t)cfg.head_dim);
                }
            }

            if (ratio > 0 && cfg.kv_src[(size_t)l] == l && total_comp_blocks > 0u) {
                uint32_t first_blk = (uint32_t)(start_pos / ratio);
                uint32_t n_new = total_comp_blocks - first_blk;
                if (n_new > 0u) {
                    size_t max_comp = (size_t)(max_seq_len / ratio) + 16;

                    cuda_gguf::launch_comp_group_reduce(kv.comp_raw_kv + slot_cr_off,
                                                        kv.comp_raw_score ? (kv.comp_raw_score + slot_cr_off) : nullptr,
                                                        lw.comp_norm, impl_->b_comp_tmp_kv, n_new, (uint32_t)ratio,
                                                        (uint32_t)cfg.head_dim, cfg.rms_norm_eps, impl_->stream,
                                                        first_blk * (uint32_t)ratio, (uint32_t)impl_->comp_raw_cap);
                    impl_->run_linear(lw.idx_k, impl_->b_comp_tmp_kv, impl_->b_idx_k_tmp, n_new);
                    cuda_gguf::launch_rmsnorm(impl_->b_idx_k_tmp, lw.idx_k_norm, impl_->b_idx_k_tmp,
                                              n_new, (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps, impl_->stream);
                    if (n_rot >= 2u) {
                        uint32_t ik_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                        cuda_gguf::launch_rope_partial(impl_->b_idx_k_tmp, n_new, first_blk * (uint32_t)ratio, (uint32_t)ratio,
                                                       1u, (uint32_t)cfg.index_head_dim, ik_nope, n_rot, 0u, freq_base_l, impl_->stream);
                        cuda_gguf::launch_rope_partial(impl_->b_comp_tmp_kv, n_new, first_blk * (uint32_t)ratio, (uint32_t)ratio,
                                                       1u, (uint32_t)cfg.head_dim, n_nope, n_rot, 0u, freq_base_l, impl_->stream);
                    }
                    const int32_t* s_slot_bt = impl_->csa2_paged
                        ? (impl_->d_comp_block_table + (size_t)slot_id * (size_t)impl_->csa2_max_blocks_per_slot) : nullptr;
                    uint32_t s_epb = impl_->csa2_paged ? (uint32_t)csa2_entries_per_block(ratio) : 0u;
                    size_t s_ik_off = impl_->csa2_paged ? 0u : ((size_t)slot_id * max_comp * (size_t)cfg.index_head_dim);
                    size_t s_kv_comp_off = impl_->csa2_paged ? 0u : ((size_t)slot_id * max_comp * (size_t)cfg.head_dim);
                    size_t s_sc_comp_off = impl_->csa2_paged ? 0u : ((size_t)slot_id * max_comp * 8u);
                    cuda_gguf::launch_kv_write_f16(impl_->b_idx_k_tmp,
                                                   kv.comp_ik + s_ik_off,
                                                   n_new, first_blk, (uint32_t)cfg.index_head_dim, impl_->stream,
                                                   0u, s_slot_bt, s_epb);
                    if (kv.comp_kv) {
                        cuda_gguf::launch_kv_write_fp8(impl_->b_comp_tmp_kv,
                                                       kv.comp_kv + s_kv_comp_off,
                                                       kv.comp_kv_scales + s_sc_comp_off,
                                                       n_new, first_blk, (uint32_t)cfg.head_dim, impl_->stream,
                                                       0u, s_slot_bt, s_epb);
                    } else {
                        cuda_gguf::launch_kv_write_f16(impl_->b_comp_tmp_kv,
                                                       kv.comp_kv_f16 + s_kv_comp_off,
                                                       n_new, first_blk, (uint32_t)cfg.head_dim, impl_->stream,
                                                       0u, s_slot_bt, s_epb);
                    }
                }
            }

            if (ratio > 0 && cfg.topk_src[(size_t)l] == l && total_comp_blocks > 0u) {
                int src_kv_l = cfg.kv_src[(size_t)l];
                size_t max_comp = (size_t)(max_seq_len / ratio) + 16;
                size_t slot_ik_off = impl_->csa2_paged ? 0u : ((size_t)slot_id * max_comp * (size_t)cfg.index_head_dim);
                const int32_t* s_slot_bt = impl_->csa2_paged
                    ? (impl_->d_comp_block_table + (size_t)slot_id * (size_t)impl_->csa2_max_blocks_per_slot) : nullptr;
                uint32_t s_epb = impl_->csa2_paged ? (uint32_t)csa2_entries_per_block(ratio) : 0u;

                if (need_idx_proj) {
                    int skip_t = std::max(0, first_need_pos - start_pos);
                    uint32_t need_t = (uint32_t)(T - skip_t);
                    float* idx_q_dst = impl_->b_idx_q + (size_t)skip_t * (size_t)cfg.index_head_count * (size_t)cfg.index_head_dim;
                    impl_->run_linear(lw.idx_q_b, impl_->b_qr_norm + (size_t)skip_t * (size_t)cfg.q_lora_rank, idx_q_dst, need_t);
                    if (n_rot >= 2u) {
                        uint32_t iq_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                        cuda_gguf::launch_rope_partial(idx_q_dst, need_t, (uint32_t)(start_pos + skip_t), 1u,
                                                       (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim, iq_nope, n_rot, 0u, freq_base_l, impl_->stream);
                    }
                    impl_->run_linear(lw.idx_proj, impl_->b_norm + (size_t)skip_t * D,
                                      impl_->b_idx_w + (size_t)skip_t * (size_t)cfg.index_head_count, need_t);
                }
                auto run_idx_slice = [&](uint32_t tc_beg, uint32_t tc_end) {
                    for (uint32_t tc = tc_beg; tc < tc_end; tc += Impl::kIdxScoreTile) {
                        uint32_t tn = std::min<uint32_t>(Impl::kIdxScoreTile, tc_end - tc);
                        cuda_gguf::launch_indexer_score_topk(
                            impl_->b_idx_q + (size_t)tc * (size_t)cfg.index_head_count * (size_t)cfg.index_head_dim,
                            impl_->kv_caches[(size_t)src_kv_l].comp_ik + slot_ik_off,
                            impl_->b_idx_w + (size_t)tc * (size_t)cfg.index_head_count,
                            impl_->b_idx_scores,
                            kv.topk_sel + (size_t)tc * topk_cap,
                            tn, (uint32_t)(start_pos + (int)tc), total_comp_blocks,
                            (uint32_t)(max_seq_len + 1), (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                            (uint32_t)ratio, (uint32_t)cfg.sliding_window, topk_cap,
                            1.0f / std::sqrt((float)(cfg.index_head_dim * cfg.index_head_count)), impl_->stream,
                            false, s_slot_bt, s_epb);
                    }
                };
                Csa2IndexerTpShard idx_sh = plan_csa2_indexer_tp_shard(
                    (uint32_t)T, total_comp_blocks, topk_cap, tp_size, tp_rank);
                run_idx_slice(idx_sh.shard_begin, idx_sh.shard_begin + idx_sh.shard_len);
                if (idx_sh.active) {
                    impl_->comm.allgather_u8(
                        kv.topk_sel + (size_t)idx_sh.shard_begin * topk_cap,
                        kv.topk_sel,
                        (size_t)idx_sh.shard_len * topk_cap * sizeof(int32_t), impl_->stream);
                    if (idx_sh.tail_begin < (uint32_t)T) {
                        run_idx_slice(idx_sh.tail_begin, (uint32_t)T);
                    }
                }
            }
            prof_mark(impl_->prof.indexer_ms, t_prof);
        }

        bool fuse_mqa_wo_a_xh = (T >= 32 && all_reqs_ge32 && cfg.head_dim == 512 && impl_->local_heads >= 8u &&
                                 (fuse_prefill_qo_rope || n_rot < 2u) &&
                                 lw.wo_a.is_exl3() && lw.wo_a.exl3_suh != nullptr &&
                                 (lw.wo_a.rows & 127u) == 0u && (lw.wo_a.cols & 127u) == 0u &&
                                 (size_t)lw.wo_a.groups * (size_t)lw.wo_a.cols == (size_t)impl_->local_heads * 512u);
        uint16_t* b_attn_xh_f16 = fuse_mqa_wo_a_xh ? reinterpret_cast<uint16_t*>(impl_->b_attn_out) : nullptr;
        const uint16_t* wo_a_suh_fused = fuse_mqa_wo_a_xh ? lw.wo_a.exl3_suh : nullptr;

        if (bp.active) {
            for (int r = 0; r < bp.n_reqs; ++r) {
                int r_len = bp.lens[r];
                int r_pos = bp.pos[r];
                int r_off = bp.offs[r];
                size_t r_kv_off = (size_t)bp.slots[r] * slot_kv_elems;
                size_t r_qo_off = (size_t)r_off * (size_t)impl_->local_heads * (size_t)cfg.head_dim;
                float* b_q_r = impl_->b_q + r_qo_off;
                float* b_out_r = impl_->b_attn_out + r_qo_off;
                uint16_t* b_xh_r = b_attn_xh_f16 ? (b_attn_xh_f16 + r_qo_off) : nullptr;
                uint32_t r_total_comp = (ratio > 0) ? (uint32_t)((r_pos + r_len) / ratio) : 0u;
                bool use_comp = (ratio > 0 && r_total_comp > 0u && cfg.kv_src[(size_t)l] >= 0 && cfg.topk_src[(size_t)l] >= 0);
                if (use_comp) {
                    int src_kv_l = cfg.kv_src[(size_t)l];
                    int src_tk_l = cfg.topk_src[(size_t)l];
                    size_t max_comp = (size_t)(max_seq_len / ratio) + 16;
                    size_t r_comp_off = impl_->csa2_paged ? 0u : ((size_t)bp.slots[r] * max_comp * (size_t)cfg.head_dim);
                    const int32_t* r_topk = impl_->kv_caches[(size_t)src_tk_l].topk_sel + (size_t)r_off * topk_cap;
                    if (kv.kv_cache) {
                        size_t r_comp_sc_off = impl_->csa2_paged ? 0u : ((size_t)bp.slots[r] * max_comp * 8u);
                        cuda_gguf::launch_mqa_sink_comp_attn_fp8(
                            b_q_r, kv.kv_cache + r_kv_off, kv.kv_scales + (size_t)bp.slots[r] * slot_kv_sc_elems,
                            impl_->kv_caches[(size_t)src_kv_l].comp_kv + r_comp_off,
                            impl_->kv_caches[(size_t)src_kv_l].comp_kv_scales + r_comp_sc_off,
                            r_topk, lw.attn_sinks, b_out_r,
                            (uint32_t)r_len, (uint32_t)r_pos, impl_->local_heads, (uint32_t)cfg.head_dim,
                            (uint32_t)cfg.sliding_window, topk_cap, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                            fuse_prefill_qo_rope ? n_rot : 0u, freq_base_l, wo_a_suh_fused, b_xh_r,
                            (uint32_t)impl_->kv_ring_cap);
                    } else {
                        cuda_gguf::launch_mqa_sink_comp_attn(
                            b_q_r, kv.kv_cache_f16 + r_kv_off, impl_->kv_caches[(size_t)src_kv_l].comp_kv_f16 + r_comp_off,
                            r_topk, lw.attn_sinks, b_out_r,
                            (uint32_t)r_len, (uint32_t)r_pos, impl_->local_heads, (uint32_t)cfg.head_dim,
                            (uint32_t)cfg.sliding_window, topk_cap, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                            fuse_prefill_qo_rope ? n_rot : 0u, freq_base_l, wo_a_suh_fused, b_xh_r,
                            (uint32_t)impl_->kv_ring_cap);
                    }
                } else if (kv.kv_cache) {
                    cuda_gguf::launch_mqa_sink_attn_fp8(
                        b_q_r, kv.kv_cache + r_kv_off, kv.kv_scales + (size_t)bp.slots[r] * slot_kv_sc_elems,
                        lw.attn_sinks, b_out_r,
                        (uint32_t)r_len, (uint32_t)r_pos, impl_->local_heads, (uint32_t)cfg.head_dim,
                        (uint32_t)cfg.sliding_window, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                        fuse_prefill_qo_rope ? n_rot : 0u, freq_base_l, wo_a_suh_fused, b_xh_r,
                        (uint32_t)impl_->kv_ring_cap);
                } else {
                    cuda_gguf::launch_mqa_sink_attn(
                        b_q_r, kv.kv_cache_f16 + r_kv_off, lw.attn_sinks, b_out_r,
                        (uint32_t)r_len, (uint32_t)r_pos, impl_->local_heads, (uint32_t)cfg.head_dim,
                        (uint32_t)cfg.sliding_window, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                        fuse_prefill_qo_rope ? n_rot : 0u, freq_base_l, wo_a_suh_fused, b_xh_r,
                        (uint32_t)impl_->kv_ring_cap);
                }
                if (n_rot >= 2u && !fuse_prefill_qo_rope) {
                    cuda_gguf::launch_rope_partial(b_out_r, (uint32_t)r_len, (uint32_t)r_pos, 1u,
                                                   impl_->local_heads, (uint32_t)cfg.head_dim, n_nope, n_rot, 1u, freq_base_l, impl_->stream);
                }
            }
        } else if (ratio > 0 && total_comp_blocks > 0u && cfg.kv_src[(size_t)l] >= 0 && cfg.topk_src[(size_t)l] >= 0) {
            int src_kv_l = cfg.kv_src[(size_t)l];
            int src_tk_l = cfg.topk_src[(size_t)l];
            size_t max_comp = (size_t)(max_seq_len / ratio) + 16;
            size_t slot_comp_off = impl_->csa2_paged ? 0u : ((size_t)slot_id * max_comp * (size_t)cfg.head_dim);
            uint32_t swa_min_pos = (suffix_origin > 0 && l >= impl_->comp_stop_layer) ? (uint32_t)suffix_origin : 0u;
            if (kv.kv_cache) {
                size_t slot_comp_sc_off = impl_->csa2_paged ? 0u : ((size_t)slot_id * max_comp * 8u);
                cuda_gguf::launch_mqa_sink_comp_attn_fp8(
                    impl_->b_q, kv.kv_cache + slot_kv_off, kv.kv_scales + slot_kv_sc_off,
                    impl_->kv_caches[(size_t)src_kv_l].comp_kv + slot_comp_off,
                    impl_->kv_caches[(size_t)src_kv_l].comp_kv_scales + slot_comp_sc_off,
                    impl_->kv_caches[(size_t)src_tk_l].topk_sel, lw.attn_sinks, impl_->b_attn_out,
                    (uint32_t)T, (uint32_t)start_pos, impl_->local_heads, (uint32_t)cfg.head_dim,
                    (uint32_t)cfg.sliding_window, topk_cap, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                    fuse_prefill_qo_rope ? n_rot : 0u, freq_base_l, wo_a_suh_fused, b_attn_xh_f16,
                    (uint32_t)impl_->kv_ring_cap, q_is_bf16, swa_min_pos);
            } else {
                cuda_gguf::launch_mqa_sink_comp_attn(
                    impl_->b_q, kv.kv_cache_f16 + slot_kv_off, impl_->kv_caches[(size_t)src_kv_l].comp_kv_f16 + slot_comp_off,
                    impl_->kv_caches[(size_t)src_tk_l].topk_sel, lw.attn_sinks, impl_->b_attn_out,
                    (uint32_t)T, (uint32_t)start_pos, impl_->local_heads, (uint32_t)cfg.head_dim,
                    (uint32_t)cfg.sliding_window, topk_cap, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                    fuse_prefill_qo_rope ? n_rot : 0u, freq_base_l, wo_a_suh_fused, b_attn_xh_f16,
                    (uint32_t)impl_->kv_ring_cap, swa_min_pos);
            }
            if (n_rot >= 2u && !fuse_prefill_qo_rope) {
                cuda_gguf::launch_rope_partial(impl_->b_attn_out, (uint32_t)T, (uint32_t)start_pos, 1u,
                                               impl_->local_heads, (uint32_t)cfg.head_dim, n_nope, n_rot, 1u, freq_base_l, impl_->stream);
            }
        } else {
            uint32_t swa_min_pos = (suffix_origin > 0 && l >= impl_->comp_stop_layer) ? (uint32_t)suffix_origin : 0u;
            if (kv.kv_cache) {
                cuda_gguf::launch_mqa_sink_attn_fp8(
                    impl_->b_q, kv.kv_cache + slot_kv_off, kv.kv_scales + slot_kv_sc_off,
                    lw.attn_sinks, impl_->b_attn_out,
                    (uint32_t)T, (uint32_t)start_pos, impl_->local_heads, (uint32_t)cfg.head_dim,
                    (uint32_t)cfg.sliding_window, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                    fuse_prefill_qo_rope ? n_rot : 0u, freq_base_l, wo_a_suh_fused, b_attn_xh_f16,
                    (uint32_t)impl_->kv_ring_cap, q_is_bf16, swa_min_pos);
            } else {
                cuda_gguf::launch_mqa_sink_attn(
                    impl_->b_q, kv.kv_cache_f16 + slot_kv_off, lw.attn_sinks, impl_->b_attn_out,
                    (uint32_t)T, (uint32_t)start_pos, impl_->local_heads, (uint32_t)cfg.head_dim,
                    (uint32_t)cfg.sliding_window, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                    fuse_prefill_qo_rope ? n_rot : 0u, freq_base_l, wo_a_suh_fused, b_attn_xh_f16,
                    (uint32_t)impl_->kv_ring_cap, swa_min_pos);
            }
            if (n_rot >= 2u && !fuse_prefill_qo_rope) {
                cuda_gguf::launch_rope_partial(impl_->b_attn_out, (uint32_t)T, (uint32_t)start_pos, 1u,
                                               impl_->local_heads, (uint32_t)cfg.head_dim, n_nope, n_rot, 1u, freq_base_l, impl_->stream);
            }
        }
        prof_mark(impl_->prof.attn_mqa_ms, t_prof);

        bool fuse_wo_a_to_wo_b_xh = (fuse_mqa_wo_a_xh && T >= 32 && impl_->attn_tp &&
                                     impl_->use_nccl_bf16_allreduce((size_t)T * D) &&
                                     lw.wo_b.is_exl3() && lw.wo_b.exl3_suh != nullptr &&
                                     lw.wo_b.rows == (uint32_t)D && (lw.wo_b.rows & 127u) == 0u &&
                                     (lw.wo_b.cols & 127u) == 0u &&
                                     (size_t)lw.wo_a.groups * (size_t)lw.wo_a.rows == (size_t)lw.wo_b.cols);
        if (fuse_wo_a_to_wo_b_xh) {
            uint16_t* b_oa_xh_f16 = reinterpret_cast<uint16_t*>(impl_->b_oa);
            cuda_exl3::launch_exl3_grouped_gemv_from_xh_f16_to_xh_f16(
                b_attn_xh_f16, lw.wo_a.ptr, lw.wo_a.exl3_svh, lw.wo_b.exl3_suh, b_oa_xh_f16,
                (uint32_t)T, lw.wo_a.groups, lw.wo_a.rows, lw.wo_a.cols,
                lw.wo_a.exl3_bits, lw.wo_a.group_stride_bytes, impl_->stream);
        } else if (fuse_mqa_wo_a_xh) {
            cuda_exl3::launch_exl3_grouped_gemv_from_xh_f16(
                b_attn_xh_f16, lw.wo_a.ptr, lw.wo_a.exl3_svh, impl_->b_oa,
                (uint32_t)T, lw.wo_a.groups, lw.wo_a.rows, lw.wo_a.cols,
                lw.wo_a.exl3_bits, lw.wo_a.group_stride_bytes, impl_->stream);
        } else {
            impl_->run_grouped_linear(lw.wo_a, impl_->b_attn_out, impl_->b_oa, (uint32_t)T);
        }
        bool fuse_ffn_raw = can_fuse_hc_fn(lw.hc_ffn_fn);
        bool use_big_rdma_attn = false;
#ifdef WARPGRID_USE_IBVERBS
        use_big_rdma_attn = (T >= 32 && hc == 4u && (D & 63u) == 0u && impl_->attn_tp &&
                             tp_size > 1 && impl_->comm.rdma.big_active() &&
                             (size_t)T * D > (size_t)impl_->comm.rdma.max_elems() &&
                             (size_t)T * D <= (size_t)impl_->comm.rdma.big_max_elems() &&
                             fuse_wo_a_to_wo_b_xh);
#endif
        if (use_big_rdma_attn) {
#ifdef WARPGRID_USE_IBVERBS
            impl_->check_rdma_ok();
            uint16_t* send0 = impl_->comm.rdma.big_send_dev(0);
            uint16_t* recv0 = impl_->comm.rdma.big_recv_dev(0);
            uint32_t off0 = impl_->comm.rdma.big_buf_byte_off(0);
            const uint16_t* oa_f16 = reinterpret_cast<const uint16_t*>(impl_->b_oa);
            uint32_t max_wave_t = (uint32_t)(impl_->comm.rdma.big_max_elems() / D);
            for (uint32_t w_off = 0u; w_off < (uint32_t)T; w_off += max_wave_t) {
                uint32_t w_T = std::min<uint32_t>(max_wave_t, (uint32_t)T - w_off);
                uint32_t c_start[2], c_len[2];
                uint32_t actual_chunks = 1u;
                if (w_T >= 256u) {
                    uint32_t T0 = (((w_T >> 1) + 127u) & ~127u);
                    if (T0 >= w_T) T0 = w_T >> 1;
                    c_start[0] = 0u; c_len[0] = T0;
                    c_start[1] = T0; c_len[1] = w_T - T0;
                    actual_chunks = 2u;
                } else {
                    c_start[0] = 0u; c_len[0] = w_T;
                    actual_chunks = 1u;
                }
                for (uint32_t ci = 0u; ci < actual_chunks; ++ci) {
                    uint32_t ts = c_start[ci], tl = c_len[ci];
                    uint32_t gts = w_off + ts;
                    uint32_t boff = (uint32_t)((size_t)ts * D * sizeof(uint16_t));
                    uint32_t blen = (uint32_t)((size_t)tl * D * sizeof(uint16_t));
                    cuda_exl3::launch_exl3_prefill_dense_f16_to_bf16(
                        oa_f16 + (size_t)gts * lw.wo_b.cols, lw.wo_b.ptr, lw.wo_b.exl3_svh, send0 + (size_t)ts * D,
                        tl, lw.wo_b.rows, lw.wo_b.cols, lw.wo_b.exl3_bits, impl_->stream, false, lw.wo_b.exl3_n_major);
                    cuda_gguf::launch_rdma_big_signal(
                        off0 + boff, blen, DsTpRdmaAllReduce::kBigJobMask,
                        impl_->comm.rdma.big_seq_dev(), impl_->comm.rdma.ctrl_big_jobs_dev(),
                        impl_->comm.rdma.ctrl_big_doorbell_dev(), impl_->stream);
                }
                prof_mark(impl_->prof.wo_ms, t_prof);
                for (uint32_t ci = 0u; ci < actual_chunks; ++ci) {
                    uint32_t ts = c_start[ci], tl = c_len[ci];
                    uint32_t gts = w_off + ts;
                    cuda_gguf::launch_rdma_big_wait(
                        actual_chunks - 1u - ci, impl_->comm.rdma.big_seq_dev(), impl_->comm.rdma.ctrl_big_done_dev(),
                        impl_->comm.rdma.ctrl_abort_dev(), impl_->stream);
                    if (fuse_ffn_raw) {
                        cuda_gguf::launch_hc_post_rmsnorm_inv_hc_fn_bf16(
                            send0 + (size_t)ts * D, impl_->b_streams_a + (size_t)gts * hc * D,
                            impl_->b_hc_post + (size_t)gts * hc, impl_->b_hc_comb + (size_t)gts * hc * hc,
                            reinterpret_cast<const uint16_t*>(lw.hc_ffn_fn.ptr),
                            impl_->b_streams_b + (size_t)gts * hc * D, impl_->b_flat_norm + gts,
                            impl_->b_hc_raw + (size_t)gts * 24u,
                            tl, (uint32_t)D, cfg.rms_norm_eps, impl_->stream, recv0 + (size_t)ts * D);
                    } else {
                        cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
                            send0 + (size_t)ts * D, impl_->b_streams_a + (size_t)gts * hc * D,
                            impl_->b_hc_post + (size_t)gts * hc, impl_->b_hc_comb + (size_t)gts * hc * hc,
                            impl_->b_streams_b + (size_t)gts * hc * D, impl_->b_flat_norm + gts,
                            tl, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream, recv0 + (size_t)ts * D);
                    }
                }
                prof_mark(impl_->prof.nccl_ms, t_prof);
            }
#endif
        } else if (T >= 32 && impl_->attn_tp && impl_->use_nccl_bf16_allreduce((size_t)T * D)) {
            if (fuse_wo_a_to_wo_b_xh) {
                cuda_exl3::launch_exl3_prefill_dense_f16_to_bf16(
                    reinterpret_cast<const uint16_t*>(impl_->b_oa), lw.wo_b.ptr, lw.wo_b.exl3_svh, impl_->b_ar_bf16,
                    (uint32_t)T, lw.wo_b.rows, lw.wo_b.cols, lw.wo_b.exl3_bits, impl_->stream, false, lw.wo_b.exl3_n_major);
            } else if (lw.wo_b.is_exl3() && lw.wo_b.rows == (uint32_t)D &&
                (lw.wo_b.rows & 127u) == 0u && (lw.wo_b.cols & 127u) == 0u) {
                cuda_exl3::launch_exl3_gemv_to_bf16(
                    impl_->b_oa, lw.wo_b.ptr, lw.wo_b.exl3_suh, lw.wo_b.exl3_svh,
                    impl_->b_exl3_xh, impl_->b_sub_out, impl_->b_ar_bf16,
                    (uint32_t)T, lw.wo_b.rows, lw.wo_b.cols, lw.wo_b.exl3_bits, impl_->stream, lw.wo_b.exl3_n_major);
            } else {
                impl_->run_linear(lw.wo_b, impl_->b_oa, impl_->b_sub_out, (uint32_t)T);
                cuda_gguf::launch_f32_to_bf16(impl_->b_sub_out, impl_->b_ar_bf16, (size_t)T * D, impl_->stream);
            }
            prof_mark(impl_->prof.wo_ms, t_prof);
            impl_->comm.allreduce_sum_bf16(impl_->b_ar_bf16, (size_t)T * D, impl_->stream);
            prof_mark(impl_->prof.nccl_ms, t_prof);
            if (fuse_ffn_raw) {
                cuda_gguf::launch_hc_post_rmsnorm_inv_hc_fn_bf16(
                    impl_->b_ar_bf16, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                    reinterpret_cast<const uint16_t*>(lw.hc_ffn_fn.ptr),
                    impl_->b_streams_b, impl_->b_flat_norm, impl_->b_hc_raw,
                    (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
            } else {
                cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
                    impl_->b_ar_bf16, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                    impl_->b_streams_b, impl_->b_flat_norm, (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream);
            }
        } else {
            impl_->run_linear(lw.wo_b, impl_->b_oa, impl_->b_sub_out, (uint32_t)T);
            prof_mark(impl_->prof.wo_ms, t_prof);
            if (impl_->attn_tp) {
                impl_->allreduce_sub_out((size_t)T * D);
                prof_mark(impl_->prof.nccl_ms, t_prof);
            }

            if (fuse_ffn_raw) {
                cuda_gguf::launch_hc_post_rmsnorm_inv_hc_fn_bf16(
                    impl_->b_sub_out, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                    reinterpret_cast<const uint16_t*>(lw.hc_ffn_fn.ptr),
                    impl_->b_streams_b, impl_->b_flat_norm, impl_->b_hc_raw,
                    (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
            } else if (T >= 32) {
                cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
                    impl_->b_sub_out, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                    impl_->b_streams_b, impl_->b_flat_norm, (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream);
            } else {
                cuda_gguf::launch_hc_post(impl_->b_sub_out, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                                          impl_->b_streams_b, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
            }
        }
        std::swap(impl_->b_streams_a, impl_->b_streams_b);

        impl_->encode_hc_mixes(impl_->b_streams_a, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                               pre_ffn, impl_->b_hc_post, impl_->b_hc_comb,
                               (uint32_t)T, (uint32_t)D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps,
                               T >= 32, fuse_ffn_raw);

        uint32_t top_k_u = (uint32_t)cfg.num_experts_per_tok;
        bool can_moe_down_bf16 = (T > 32 && top_k_u > 0u && lw.ffn_gate_exps.groups > 0u &&
                                  lw.ffn_gate_exps.is_exl3() && lw.ffn_down_exps.is_exl3() &&
                                  !lw.ffn_gate_exps.is_exl3_mixed() && !lw.ffn_up_exps.is_exl3_mixed() &&
                                  !lw.ffn_down_exps.is_exl3_mixed() &&
                                  lw.ffn_down_exps.e_count <= 512u &&
                                  (lw.ffn_down_exps.rows & 127u) == 0u && (lw.ffn_down_exps.cols & 127u) == 0u);
        bool use_big_rdma_ffn = false;
#ifdef WARPGRID_USE_IBVERBS
        use_big_rdma_ffn = (T >= 32 && hc == 4u && (D & 63u) == 0u && tp_size > 1 &&
                            impl_->comm.rdma.big_active() &&
                            (size_t)T * D > (size_t)impl_->comm.rdma.max_elems() &&
                            (size_t)T * D <= (size_t)impl_->comm.rdma.big_max_elems());
#endif
        bool use_bf16_ar = use_big_rdma_ffn || (T >= 32 && tp_size > 1 && impl_->use_nccl_bf16_allreduce((size_t)T * D));
        bool will_use_moe_down_bf16 = (use_bf16_ar && can_moe_down_bf16);
        uint16_t* ffn_ar_bf16 = impl_->b_ar_bf16;
#ifdef WARPGRID_USE_IBVERBS
        if (use_big_rdma_ffn && !will_use_moe_down_bf16) {
            ffn_ar_bf16 = impl_->comm.rdma.big_send_dev(1);
        }
#endif
        bool shexp_wrote_ar_bf16 = false;
        bool norm_is_bf16 = false;
        bool can_use_norm_bf16 = (T >= 32 &&
                                  !lw.router.is_exl3() && lw.router.type == GgmlType::BF16 &&
                                  (top_k_u == 0u || lw.ffn_gate_exps.groups == 0u ||
                                   (lw.ffn_gate_exps.is_exl3() &&
                                    lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits &&
                                    lw.ffn_gate_exps.e_count <= 512u)));

        const bool tp_pool_layer =
            (tp_size > 1 && l >= 0 && static_cast<size_t>(l) < peer_owned_layers.size() &&
             peer_owned_layers[static_cast<size_t>(l)]);
        const bool use_expert_pool =
            (tp_size == 1 && impl_->expert_pool != nullptr && impl_->expert_pool->has_peer_for_layer(l, T)) ||
            tp_pool_layer;
        bool remote_moe_ok = false;
        if (use_expert_pool) {
            cuda_gguf::launch_hc_pre(impl_->b_streams_a, pre_attn, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
            cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.ffn_norm, impl_->b_norm, (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
            const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
            const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(top_k_u);
            uint64_t pool_seq = 0u;
            bool pool_early_routed = false;
            if (tp_rank == 0 && impl_->expert_pool != nullptr && impl_->expert_pool->has_peer_for_layer(l, T)) {
                impl_->run_linear(lw.router, impl_->b_norm, impl_->b_router_logits, (uint32_t)T);
                bool use_vl_bias_ep = chunk_has_img && lw.router_bias_vl != nullptr;
                cuda_gguf::launch_router_sqrtsoftplus_topk(
                    impl_->b_router_logits, lw.router_bias ? lw.router_bias : impl_->b_dummy_bias,
                    impl_->b_topk_ids, impl_->b_topk_w, (uint32_t)T, (uint32_t)cfg.n_routed_experts,
                    top_k_u, lw.router_bias ? 1u : 0u, cfg.route_scale, impl_->stream,
                    router_top_p, (uint32_t)std::max(0, router_min_k),
                    use_vl_bias_ep ? impl_->b_image_mask : nullptr,
                    use_vl_bias_ep ? lw.router_bias_vl : nullptr);
                impl_->h_pool_f32.resize(act_elems);
                impl_->h_pool_act_in.resize(act_elems);
                impl_->h_pool_ids.resize(route_elems);
                impl_->h_pool_wts.resize(route_elems);
                impl_->h_pool_out.resize(act_elems);
                cuda_check(cudaMemcpyAsync(impl_->h_pool_f32.data(), impl_->b_norm, act_elems * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream), "ep_d2h_norm");
                cuda_check(cudaMemcpyAsync(impl_->h_pool_ids.data(), impl_->b_topk_ids, route_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "ep_d2h_ids");
                cuda_check(cudaMemcpyAsync(impl_->h_pool_wts.data(), impl_->b_topk_w, route_elems * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream), "ep_d2h_wts");
                cuda_check(cudaStreamSynchronize(impl_->stream), "ep_sync_router");
                for (size_t i = 0; i < act_elems; ++i) {
                    impl_->h_pool_act_in[i] = Impl::ds_f32_to_bf16(impl_->h_pool_f32[i]);
                }
                pool_seq = impl_->expert_pool->submit_async(
                    l, T, static_cast<int>(top_k_u),
                    impl_->h_pool_act_in.data(), impl_->h_pool_ids.data(), impl_->h_pool_wts.data());
                pool_early_routed = true;
            }
            if (impl_->shexp_tp || tp_size <= 1 || tp_rank == 0) {
                impl_->run_gate_up_swiglu(lw.ffn_gate_shexp, lw.ffn_up_shexp, impl_->b_norm, impl_->b_ffn_act,
                                          (uint32_t)T, cfg.swiglu_clamp_shexp);
                impl_->run_linear(lw.ffn_down_shexp, impl_->b_ffn_act, impl_->b_sub_out, (uint32_t)T);
            } else {
                cuda_gguf::launch_zero(impl_->b_sub_out, (uint32_t)((size_t)T * D), impl_->stream);
            }
            if (tp_size == 1) {
                remote_moe_ok = (pool_seq != 0u) &&
                    impl_->expert_pool->await_or_fallback(pool_seq, impl_->h_pool_out.data(), impl_->expert_pool_deadline_ms);
            } else {
                uint8_t remote_ok = 0u;
                if (tp_rank == 0) {
                    if (pool_seq != 0u &&
                        impl_->expert_pool->await_or_fallback(pool_seq, impl_->h_pool_out.data(), impl_->expert_pool_deadline_ms)) {
                        remote_ok = 1u;
                    }
                    impl_->comm.ctrl.broadcast_bytes(&remote_ok, 1);
                } else {
                    impl_->comm.ctrl.recv_bytes(&remote_ok, 1);
                }
                remote_moe_ok = (remote_ok != 0u);
            }
            if (remote_moe_ok && tp_rank == 0) {
                cuda_check(cudaMemcpyAsync(impl_->h_pool_f32.data(), impl_->b_sub_out, act_elems * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream), "ep_d2h_sub");
                cuda_check(cudaStreamSynchronize(impl_->stream), "ep_sync_sub");
                for (size_t i = 0; i < act_elems; ++i) {
                    impl_->h_pool_f32[i] += Impl::ds_bf16_to_f32(impl_->h_pool_out[i]);
                }
                cuda_check(cudaMemcpyAsync(impl_->b_sub_out, impl_->h_pool_f32.data(), act_elems * sizeof(float), cudaMemcpyHostToDevice, impl_->stream), "ep_h2d_sub");
            }
            if (!remote_moe_ok && !pool_early_routed) {
                impl_->run_linear(lw.router, impl_->b_norm, impl_->b_router_logits, (uint32_t)T);
                bool use_vl_bias_ep = chunk_has_img && lw.router_bias_vl != nullptr;
                cuda_gguf::launch_router_sqrtsoftplus_topk(
                    impl_->b_router_logits, lw.router_bias ? lw.router_bias : impl_->b_dummy_bias,
                    impl_->b_topk_ids, impl_->b_topk_w, (uint32_t)T, (uint32_t)cfg.n_routed_experts,
                    top_k_u, lw.router_bias ? 1u : 0u, cfg.route_scale, impl_->stream,
                    router_top_p, (uint32_t)std::max(0, router_min_k),
                    use_vl_bias_ep ? impl_->b_image_mask : nullptr,
                    use_vl_bias_ep ? lw.router_bias_vl : nullptr);
            }
        } else if (T >= 32 && (impl_->shexp_tp || tp_size <= 1 || tp_rank == 0) &&
            lw.ffn_gate_shexp.is_exl3() && lw.ffn_up_shexp.is_exl3() &&
            lw.ffn_gate_shexp.rows == lw.ffn_up_shexp.rows &&
            lw.ffn_gate_shexp.cols == (uint32_t)D && lw.ffn_up_shexp.cols == (uint32_t)D &&
            (((uint32_t)D) & 127u) == 0u) {
            uint16_t* xh_g = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
            uint16_t* xh_u = xh_g + (size_t)T * D;
            norm_is_bf16 = can_use_norm_bf16;
            cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                impl_->b_streams_a, pre_attn, lw.ffn_norm, lw.ffn_gate_shexp.exl3_suh, lw.ffn_up_shexp.exl3_suh,
                xh_g, xh_u, norm_is_bf16 ? nullptr : impl_->b_norm,
                (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream,
                norm_is_bf16 ? reinterpret_cast<uint16_t*>(impl_->b_norm) : nullptr);
            cuda_exl3::launch_exl3_gemv_from_xh_f16(
                xh_g, lw.ffn_gate_shexp.ptr, lw.ffn_gate_shexp.exl3_svh, impl_->b_ffn_gate,
                (uint32_t)T, lw.ffn_gate_shexp.rows, lw.ffn_gate_shexp.cols, lw.ffn_gate_shexp.exl3_bits, impl_->stream, lw.ffn_gate_shexp.exl3_n_major);
            cuda_exl3::launch_exl3_gemv_from_xh_f16(
                xh_u, lw.ffn_up_shexp.ptr, lw.ffn_up_shexp.exl3_svh, impl_->b_ffn_up,
                (uint32_t)T, lw.ffn_up_shexp.rows, lw.ffn_up_shexp.cols, lw.ffn_up_shexp.exl3_bits, impl_->stream, lw.ffn_up_shexp.exl3_n_major);
            if (lw.ffn_down_shexp.is_exl3() && lw.ffn_down_shexp.cols == lw.ffn_gate_shexp.rows &&
                (lw.ffn_down_shexp.cols & 127u) == 0u) {
                uint16_t* xh_down = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
                cuda_exl3::launch_exl3_swiglu_hadamard128_pre_f16(
                    impl_->b_ffn_gate, impl_->b_ffn_up, lw.ffn_down_shexp.exl3_suh, xh_down,
                    (uint32_t)T, lw.ffn_down_shexp.cols, cfg.swiglu_clamp_shexp, impl_->stream);
                if (will_use_moe_down_bf16 &&
                    lw.ffn_down_shexp.rows == (uint32_t)D && (lw.ffn_down_shexp.rows & 127u) == 0u) {
                    cuda_exl3::launch_exl3_prefill_dense_f16_to_bf16(
                        xh_down, lw.ffn_down_shexp.ptr, lw.ffn_down_shexp.exl3_svh, ffn_ar_bf16,
                        (uint32_t)T, lw.ffn_down_shexp.rows, lw.ffn_down_shexp.cols,
                        lw.ffn_down_shexp.exl3_bits, impl_->stream, false, lw.ffn_down_shexp.exl3_n_major);
                    shexp_wrote_ar_bf16 = true;
                } else {
                    cuda_exl3::launch_exl3_gemv_from_xh_f16(
                        xh_down, lw.ffn_down_shexp.ptr, lw.ffn_down_shexp.exl3_svh, impl_->b_sub_out,
                        (uint32_t)T, lw.ffn_down_shexp.rows, lw.ffn_down_shexp.cols,
                        lw.ffn_down_shexp.exl3_bits, impl_->stream, lw.ffn_down_shexp.exl3_n_major);
                }
            } else {
                cuda_exl3::launch_exl3_swiglu(impl_->b_ffn_gate, impl_->b_ffn_up, impl_->b_ffn_act,
                                              (uint32_t)((size_t)T * lw.ffn_gate_shexp.rows), cfg.swiglu_clamp_shexp, impl_->stream);
                impl_->run_linear(lw.ffn_down_shexp, impl_->b_ffn_act, impl_->b_sub_out, (uint32_t)T);
            }
        } else {
            cuda_gguf::launch_hc_pre(impl_->b_streams_a, pre_attn, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
            cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.ffn_norm, impl_->b_norm, (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
            if (impl_->shexp_tp || tp_size <= 1 || tp_rank == 0) {
                impl_->run_gate_up_swiglu(lw.ffn_gate_shexp, lw.ffn_up_shexp, impl_->b_norm, impl_->b_ffn_act,
                                          (uint32_t)T, cfg.swiglu_clamp_shexp);
                impl_->run_linear(lw.ffn_down_shexp, impl_->b_ffn_act, impl_->b_sub_out, (uint32_t)T);
            } else if (will_use_moe_down_bf16) {
                cudaMemsetAsync(ffn_ar_bf16, 0, (size_t)T * D * sizeof(uint16_t), impl_->stream);
                shexp_wrote_ar_bf16 = true;
            } else {
                cuda_gguf::launch_zero(impl_->b_sub_out, (uint32_t)((size_t)T * D), impl_->stream);
            }
        }
        prof_mark(impl_->prof.shexp_ms, t_prof);

        if (!use_expert_pool) {
            if (norm_is_bf16) {
                cuda_gguf::launch_gemv_xbf16(
                    lw.router.type, reinterpret_cast<const uint16_t*>(impl_->b_norm),
                    lw.router.ptr, impl_->b_router_logits,
                    (uint32_t)T, lw.router.rows, lw.router.cols, impl_->stream);
            } else {
                impl_->run_linear(lw.router, impl_->b_norm, impl_->b_router_logits, (uint32_t)T);
            }
            bool use_vl_bias = chunk_has_img && lw.router_bias_vl != nullptr;
            cuda_gguf::launch_router_sqrtsoftplus_topk(
                impl_->b_router_logits, lw.router_bias ? lw.router_bias : impl_->b_dummy_bias,
                impl_->b_topk_ids, impl_->b_topk_w, (uint32_t)T, (uint32_t)cfg.n_routed_experts,
                (uint32_t)cfg.num_experts_per_tok, lw.router_bias ? 1u : 0u, cfg.route_scale, impl_->stream,
                router_top_p, (uint32_t)std::max(0, router_min_k),
                use_vl_bias ? impl_->b_image_mask : nullptr,
                use_vl_bias ? lw.router_bias_vl : nullptr);
        }

        bool moe_accum_in_ar_bf16 = false;
        if (!remote_moe_ok && top_k_u > 0u && lw.ffn_gate_exps.groups > 0u) {
            if (lw.ffn_gate_exps.is_exl3()) {
                uint64_t* layer_hits = impl_->d_expert_hit_counts
                    ? (impl_->d_expert_hit_counts + (size_t)l * (size_t)cfg.n_routed_experts)
                    : nullptr;
                const int32_t* moe_topk_ids = impl_->b_topk_ids;
                const bool cold_dyn_layer = impl_->cold_moe_plan.active() && impl_->can_use_cold_dyn_cache_layer(lw);
                if (impl_->cold_moe_plan.active()) {
                    cudaMemsetAsync(impl_->d_cold_miss_flag + 1, 0, sizeof(uint32_t), impl_->stream);
                    cuda_gguf::launch_cold_moe_remap_ids(
                        impl_->b_topk_ids,
                        impl_->d_cold_expert_to_hot + (size_t)l * (size_t)cfg.n_routed_experts,
                        impl_->b_topk_ids_hot, impl_->d_cold_miss_flag + 1, layer_hits,
                        (uint32_t)T * top_k_u, (uint32_t)cfg.n_routed_experts, impl_->stream,
                        cold_dyn_layer ? impl_->b_topk_ids_dyn : nullptr,
                        cold_dyn_layer ? impl_->cold_moe_plan.layers[(size_t)l].n_hot : 0u,
                        cold_dyn_layer ? (impl_->d_cold_miss_flag + 3) : nullptr,
                        cold_dyn_layer ? impl_->d_cold_dyn_slot_hits : nullptr);
                    moe_topk_ids = impl_->b_topk_ids_hot;
                } else if (layer_hits != nullptr) {
                    cuda_gguf::launch_cold_moe_remap_ids(
                        impl_->b_topk_ids, nullptr, nullptr, nullptr, layer_hits,
                        (uint32_t)T * top_k_u, (uint32_t)cfg.n_routed_experts, impl_->stream);
                }
                const uint16_t* down_suh_fused =
                    (lw.ffn_down_exps.is_exl3() && lw.ffn_down_exps.exl3_suh != nullptr &&
                     lw.ffn_down_exps.e_start == lw.ffn_gate_exps.e_start &&
                     lw.ffn_down_exps.e_count == lw.ffn_gate_exps.e_count &&
                     lw.ffn_down_exps.cols == lw.ffn_gate_exps.rows)
                        ? lw.ffn_down_exps.exl3_suh
                        : nullptr;
                bool act_is_f16_xh = false;
                cuda_exl3::Exl3ParitySplit parity_split{};
                bool has_parity = Impl::make_parity_split(lw, parity_split);
                cuda_exl3::launch_exl3_moe_gate_up_swiglu(
                    impl_->b_norm,
                    lw.ffn_gate_exps.ptr, lw.ffn_gate_exps.exl3_suh, lw.ffn_gate_exps.exl3_svh,
                    lw.ffn_gate_exps.exl3_bits, lw.ffn_gate_exps.group_stride_bytes,
                    lw.ffn_up_exps.ptr, lw.ffn_up_exps.exl3_suh, lw.ffn_up_exps.exl3_svh,
                    lw.ffn_up_exps.exl3_bits, lw.ffn_up_exps.group_stride_bytes,
                    moe_topk_ids, impl_->b_exl3_xh, impl_->b_ffn_act,
                    (uint32_t)T, top_k_u, lw.ffn_gate_exps.rows, lw.ffn_gate_exps.cols,
                    lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, cfg.swiglu_clamp_exp, impl_->stream,
                    impl_->b_ffn_gate, impl_->b_ffn_up, down_suh_fused, &act_is_f16_xh, false, norm_is_bf16,
                    nullptr, has_parity ? &parity_split : nullptr,
                    lw.ffn_gate_exps.exl3_exp_bits_x2, lw.ffn_gate_exps.exl3_exp_offsets,
                    lw.ffn_up_exps.exl3_exp_bits_x2, lw.ffn_up_exps.exl3_exp_offsets);
                if (will_use_moe_down_bf16) {
                    if (!shexp_wrote_ar_bf16) {
                        cuda_gguf::launch_f32_to_bf16(impl_->b_sub_out, ffn_ar_bf16, (size_t)T * D, impl_->stream);
                    }
                    cuda_exl3::launch_exl3_moe_down_accum_bf16(
                        impl_->b_ffn_act,
                        lw.ffn_down_exps.ptr, lw.ffn_down_exps.exl3_suh, lw.ffn_down_exps.exl3_svh,
                        lw.ffn_down_exps.exl3_bits, lw.ffn_down_exps.group_stride_bytes,
                        moe_topk_ids, impl_->b_topk_w, impl_->b_exl3_xh, ffn_ar_bf16,
                        (uint32_t)T, top_k_u, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                        lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count, impl_->stream,
                        (lw.ffn_gate_exps.is_exl3_mixed() && lw.ffn_up_exps.is_exl3_mixed()) || lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits, act_is_f16_xh,
                        has_parity ? &parity_split : nullptr);
                    moe_accum_in_ar_bf16 = true;
                } else {
                    cuda_exl3::launch_exl3_moe_down_accum(
                        impl_->b_ffn_act,
                        lw.ffn_down_exps.ptr, lw.ffn_down_exps.exl3_suh, lw.ffn_down_exps.exl3_svh,
                        lw.ffn_down_exps.exl3_bits, lw.ffn_down_exps.group_stride_bytes,
                        moe_topk_ids, impl_->b_topk_w, impl_->b_exl3_xh, impl_->b_sub_out,
                        (uint32_t)T, top_k_u, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                        lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count, impl_->stream,
                        (lw.ffn_gate_exps.is_exl3_mixed() && lw.ffn_up_exps.is_exl3_mixed()) || lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits, act_is_f16_xh,
                        nullptr, has_parity ? &parity_split : nullptr,
                        false, lw.ffn_down_exps.exl3_exp_bits_x2, lw.ffn_down_exps.exl3_exp_offsets);
                }
                if (cold_dyn_layer) {
                    impl_->run_exl3_moe_cold_dyn_cache(lw, (uint32_t)T, top_k_u, cfg.swiglu_clamp_exp,
                                                       norm_is_bf16, moe_accum_in_ar_bf16, ffn_ar_bf16);
                }
                if (impl_->cold_moe_plan.active()) {
                    impl_->run_exl3_moe_cold_staged(l, lw, (uint32_t)T, top_k_u, cfg.swiglu_clamp_exp,
                                                    norm_is_bf16, moe_accum_in_ar_bf16, ffn_ar_bf16);
                }
            } else {
                if (lw.ffn_gate_exps.type == lw.ffn_up_exps.type &&
                    lw.ffn_gate_exps.group_stride_bytes == lw.ffn_up_exps.group_stride_bytes) {
                    cuda_gguf::launch_moe_gate_up_swiglu(
                        lw.ffn_gate_exps.type, impl_->b_norm, lw.ffn_gate_exps.ptr, lw.ffn_up_exps.ptr,
                        impl_->b_topk_ids, impl_->b_ffn_act, (uint32_t)T, lw.ffn_gate_exps.rows,
                        lw.ffn_gate_exps.cols, top_k_u, lw.ffn_gate_exps.group_stride_bytes, cfg.swiglu_clamp_exp, impl_->stream,
                        lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count);
                } else {
                    cuda_gguf::launch_moe_indexed(lw.ffn_gate_exps.type, impl_->b_norm, lw.ffn_gate_exps.ptr, impl_->b_topk_ids,
                                                  impl_->b_ffn_gate, (uint32_t)T, lw.ffn_gate_exps.rows, lw.ffn_gate_exps.cols,
                                                  top_k_u, lw.ffn_gate_exps.group_stride_bytes, impl_->stream,
                                                  lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count);
                    cuda_gguf::launch_moe_indexed(lw.ffn_up_exps.type, impl_->b_norm, lw.ffn_up_exps.ptr, impl_->b_topk_ids,
                                                  impl_->b_ffn_up, (uint32_t)T, lw.ffn_up_exps.rows, lw.ffn_up_exps.cols,
                                                  top_k_u, lw.ffn_up_exps.group_stride_bytes, impl_->stream,
                                                  lw.ffn_up_exps.e_start, lw.ffn_up_exps.e_count);
                    cuda_gguf::launch_swiglu(impl_->b_ffn_gate, impl_->b_ffn_up, impl_->b_ffn_act,
                                             (uint32_t)((size_t)T * top_k_u * lw.ffn_gate_exps.rows), cfg.swiglu_clamp_exp, impl_->stream);
                }
                cuda_gguf::launch_moe_down_accum(lw.ffn_down_exps.type, impl_->b_ffn_act, lw.ffn_down_exps.ptr,
                                                 impl_->b_topk_ids, impl_->b_topk_w, impl_->b_sub_out,
                                                 (uint32_t)T, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                                                 top_k_u, lw.ffn_down_exps.group_stride_bytes, impl_->stream,
                                                 lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count);
            }
        }
        prof_mark(impl_->prof.moe_ms, t_prof);

        bool fuse_next_inv = (T >= 32 && l + 1 < cfg.num_hidden_layers &&
                              !(cfg.engram_index(l + 1) >= 0 && impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0));
        bool fuse_next_raw = fuse_next_inv && can_fuse_hc_fn(impl_->layers[(size_t)(l + 1)].hc_attn_fn);
        if (use_big_rdma_ffn) {
#ifdef WARPGRID_USE_IBVERBS
            impl_->check_rdma_ok();
            uint16_t* send1 = impl_->comm.rdma.big_send_dev(1);
            uint16_t* recv1 = impl_->comm.rdma.big_recv_dev(1);
            uint32_t off1 = impl_->comm.rdma.big_buf_byte_off(1);
            uint32_t max_wave_t = (uint32_t)(impl_->comm.rdma.big_max_elems() / D);
            for (uint32_t w_off = 0u; w_off < (uint32_t)T; w_off += max_wave_t) {
                uint32_t w_T = std::min<uint32_t>(max_wave_t, (uint32_t)T - w_off);
                if (!moe_accum_in_ar_bf16) {
                    cuda_gguf::launch_f32_to_bf16(impl_->b_sub_out + (size_t)w_off * D, send1, (size_t)w_T * D, impl_->stream);
                }
                uint32_t c_start[2], c_len[2];
                uint32_t actual_chunks = 1u;
                if (w_T >= 256u) {
                    uint32_t t0 = (((w_T >> 1) + 127u) & ~127u);
                    if (t0 >= w_T) t0 = w_T >> 1;
                    c_start[0] = 0u; c_len[0] = t0;
                    c_start[1] = t0; c_len[1] = w_T - t0;
                    actual_chunks = 2u;
                } else {
                    c_start[0] = 0u; c_len[0] = w_T;
                    actual_chunks = 1u;
                }
                for (uint32_t ci = 0u; ci < actual_chunks; ++ci) {
                    uint32_t ts = c_start[ci], tl = c_len[ci];
                    uint32_t gts = w_off + ts;
                    uint32_t boff = (uint32_t)((size_t)ts * D * sizeof(uint16_t));
                    uint32_t blen = (uint32_t)((size_t)tl * D * sizeof(uint16_t));
                    if (moe_accum_in_ar_bf16) {
                        cuda_gguf::launch_copy_u4(impl_->b_ar_bf16 + (size_t)gts * D, send1 + (size_t)ts * D,
                                                  blen, impl_->stream);
                    }
                    cuda_gguf::launch_rdma_big_signal(
                        off1 + boff, blen, DsTpRdmaAllReduce::kBigJobMask,
                        impl_->comm.rdma.big_seq_dev(), impl_->comm.rdma.ctrl_big_jobs_dev(),
                        impl_->comm.rdma.ctrl_big_doorbell_dev(), impl_->stream);
                }
                for (uint32_t ci = 0u; ci < actual_chunks; ++ci) {
                    uint32_t ts = c_start[ci], tl = c_len[ci];
                    uint32_t gts = w_off + ts;
                    const uint16_t* local_ptr = moe_accum_in_ar_bf16 ? (impl_->b_ar_bf16 + (size_t)gts * D) : (send1 + (size_t)ts * D);
                    cuda_gguf::launch_rdma_big_wait(
                        actual_chunks - 1u - ci, impl_->comm.rdma.big_seq_dev(), impl_->comm.rdma.ctrl_big_done_dev(),
                        impl_->comm.rdma.ctrl_abort_dev(), impl_->stream);
                    if (fuse_next_raw) {
                        cuda_gguf::launch_hc_post_rmsnorm_inv_hc_fn_bf16(
                            local_ptr, impl_->b_streams_a + (size_t)gts * hc * D,
                            impl_->b_hc_post + (size_t)gts * hc, impl_->b_hc_comb + (size_t)gts * hc * hc,
                            reinterpret_cast<const uint16_t*>(impl_->layers[(size_t)(l + 1)].hc_attn_fn.ptr),
                            impl_->b_streams_b + (size_t)gts * hc * D, impl_->b_flat_norm + gts,
                            impl_->b_hc_raw + (size_t)gts * 24u,
                            tl, (uint32_t)D, cfg.rms_norm_eps, impl_->stream, recv1 + (size_t)ts * D);
                    } else if (fuse_next_inv) {
                        cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
                            local_ptr, impl_->b_streams_a + (size_t)gts * hc * D,
                            impl_->b_hc_post + (size_t)gts * hc, impl_->b_hc_comb + (size_t)gts * hc * hc,
                            impl_->b_streams_b + (size_t)gts * hc * D, impl_->b_flat_norm + gts,
                            tl, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream, recv1 + (size_t)ts * D);
                    } else {
                        cuda_gguf::launch_hc_post(
                            local_ptr, impl_->b_streams_a + (size_t)gts * hc * D,
                            impl_->b_hc_post + (size_t)gts * hc, impl_->b_hc_comb + (size_t)gts * hc * hc,
                            impl_->b_streams_b + (size_t)gts * hc * D, tl, (uint32_t)D, hc, impl_->stream, recv1 + (size_t)ts * D);
                    }
                }
            }
            have_inv_rms = (fuse_next_raw || fuse_next_inv);
            have_hc_raw = fuse_next_raw;
            prof_mark(impl_->prof.nccl_ms, t_prof);
#endif
        } else if (use_bf16_ar) {
            if (!moe_accum_in_ar_bf16) {
                cuda_gguf::launch_f32_to_bf16(impl_->b_sub_out, impl_->b_ar_bf16, (size_t)T * D, impl_->stream);
            }
            impl_->comm.allreduce_sum_bf16(impl_->b_ar_bf16, (size_t)T * D, impl_->stream);
            prof_mark(impl_->prof.nccl_ms, t_prof);
            if (fuse_next_raw) {
                cuda_gguf::launch_hc_post_rmsnorm_inv_hc_fn_bf16(
                    impl_->b_ar_bf16, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                    reinterpret_cast<const uint16_t*>(impl_->layers[(size_t)(l + 1)].hc_attn_fn.ptr),
                    impl_->b_streams_b, impl_->b_flat_norm, impl_->b_hc_raw,
                    (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                have_inv_rms = true;
                have_hc_raw = true;
            } else if (fuse_next_inv) {
                cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
                    impl_->b_ar_bf16, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                    impl_->b_streams_b, impl_->b_flat_norm, (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream);
                have_inv_rms = true;
                have_hc_raw = false;
            } else {
                cuda_gguf::launch_hc_post(impl_->b_ar_bf16, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                                          impl_->b_streams_b, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                have_inv_rms = false;
                have_hc_raw = false;
            }
        } else {
            if (tp_size > 1) {
                impl_->allreduce_sub_out((size_t)T * D);
                prof_mark(impl_->prof.nccl_ms, t_prof);
            }

            if (fuse_next_raw) {
                cuda_gguf::launch_hc_post_rmsnorm_inv_hc_fn_bf16(
                    impl_->b_sub_out, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                    reinterpret_cast<const uint16_t*>(impl_->layers[(size_t)(l + 1)].hc_attn_fn.ptr),
                    impl_->b_streams_b, impl_->b_flat_norm, impl_->b_hc_raw,
                    (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                have_inv_rms = true;
                have_hc_raw = true;
            } else if (fuse_next_inv) {
                cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
                    impl_->b_sub_out, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                    impl_->b_streams_b, impl_->b_flat_norm, (uint32_t)T, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream);
                have_inv_rms = true;
                have_hc_raw = false;
            } else {
                cuda_gguf::launch_hc_post(impl_->b_sub_out, impl_->b_streams_a, impl_->b_hc_post, impl_->b_hc_comb,
                                          impl_->b_streams_b, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
                have_inv_rms = false;
                have_hc_raw = false;
            }
        }
        std::swap(impl_->b_streams_a, impl_->b_streams_b);
    }
    if (impl_->cold_vram_cache.active()) {
        impl_->collect_eager_cold_dyn_hits();
    }

    if (encoder_only) {
        cuda_check(cudaStreamSynchronize(impl_->stream), "forward_enc_sync");
        if (tp_size > 1 && tp_rank > 0) {
            impl_->check_rdma_ok();
        }
        return 0;
    }

    if (!impl_->lm_head_tp && tp_size > 1 && tp_rank > 0) {
        cuda_check(cudaStreamSynchronize(impl_->stream), "forward_worker_sync");
        return 0;
    }

    if (cfg.num_hidden_layers > 0) {
        cuda_gguf::launch_hc_pre(impl_->b_streams_a, pre_ffn, impl_->b_hidden, (uint32_t)T, (uint32_t)D, hc, impl_->stream);
    }
    cuda_gguf::launch_rmsnorm(impl_->b_hidden, impl_->output_norm, impl_->b_norm, (uint32_t)T, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
    if (bp.active) {
        for (int r = 0; r < bp.n_reqs; ++r) {
            size_t last_idx = (size_t)(bp.offs[r] + bp.lens[r] - 1);
            if (last_idx != (size_t)r) {
                cudaMemcpyAsync(impl_->b_norm + (size_t)r * D, impl_->b_norm + last_idx * D,
                                D * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
            }
        }
        if (impl_->lm_head_tp) {
            impl_->run_lm_head_argmax_tp((uint32_t)bp.n_reqs, impl_->b_argmax);
            if (tp_rank > 0) {
                cuda_check(cudaStreamSynchronize(impl_->stream), "forward_bp_worker_sync");
                impl_->check_rdma_ok();
                return 0;
            }
        } else {
            uint32_t V = (uint32_t)cfg.vocab_size;
            for (int r = 0; r < bp.n_reqs; ++r) {
                impl_->run_linear(impl_->lm_head, impl_->b_norm + (size_t)r * D, impl_->b_logits, 1u);
                cuda_gguf::launch_argmax(impl_->b_logits, impl_->b_argmax + r, V, impl_->stream);
            }
        }
        prof_mark(impl_->prof.lm_head_ms, t_prof);
        if (bp.out_tokens) {
            cuda_check(cudaMemcpyAsync(bp.out_tokens, impl_->b_argmax, (size_t)bp.n_reqs * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, impl_->stream), "copy_bp_argmax");
        }
        cuda_check(cudaStreamSynchronize(impl_->stream), "forward_bp_sync");
        impl_->check_rdma_ok();
        return bp.out_tokens ? bp.out_tokens[0] : 0;
    }
    if (impl_->lm_head_mode == 1) {
        cuda_check(cudaStreamSynchronize(impl_->stream), "forward_skip_lm_sync");
        impl_->check_rdma_ok();
        prof_mark(impl_->prof.lm_head_ms, t_prof);
        return 0;
    }
    if (impl_->lm_head_mode == 2) {
        if (impl_->lm_head_tp) {
            impl_->run_lm_head_argmax_tp((uint32_t)T, impl_->b_argmax);
            if (tp_rank > 0) {
                cuda_check(cudaStreamSynchronize(impl_->stream), "forward_worker_sync");
                impl_->check_rdma_ok();
                return 0;
            }
        } else {
            auto& ds = impl_->dspark;
            uint32_t V = (uint32_t)cfg.vocab_size;
            impl_->run_linear(impl_->lm_head, impl_->b_norm, ds.b_logits_blk, (uint32_t)T);
            for (int t = 0; t < T; ++t) {
                cuda_gguf::launch_argmax(ds.b_logits_blk + (size_t)t * V, impl_->b_argmax + t, V, impl_->stream);
            }
        }
        prof_mark(impl_->prof.lm_head_ms, t_prof);
        if (impl_->verify_out_ptr) {
            cuda_check(cudaMemcpyAsync(impl_->verify_out_ptr, impl_->b_argmax, (size_t)T * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_verify_argmax");
        }
        cuda_check(cudaStreamSynchronize(impl_->stream), "forward_verify_sync");
        impl_->check_rdma_ok();
        return impl_->verify_out_ptr ? impl_->verify_out_ptr[0] : 0;
    }
    if (impl_->lm_head_tp) {
        impl_->run_linear(impl_->lm_head, impl_->b_norm + (size_t)(T - 1) * D, impl_->b_logits_local, 1u);
        impl_->comm.allgather_f32(impl_->b_logits_local, impl_->b_logits, (size_t)impl_->lm_head_local_v, impl_->stream);
        if (tp_rank > 0) {
            cuda_check(cudaStreamSynchronize(impl_->stream), "forward_worker_sync");
            impl_->check_rdma_ok();
            return 0;
        }
        cuda_gguf::launch_argmax(impl_->b_logits, impl_->b_argmax, (uint32_t)cfg.vocab_size, impl_->stream);
    } else {
        impl_->run_linear(impl_->lm_head, impl_->b_norm + (size_t)(T - 1) * D, impl_->b_logits, 1u);
        cuda_gguf::launch_argmax(impl_->b_logits, impl_->b_argmax, (uint32_t)cfg.vocab_size, impl_->stream);
    }
    prof_mark(impl_->prof.lm_head_ms, t_prof);

    int32_t best = 0;
    cuda_check(cudaMemcpyAsync(&best, impl_->b_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_argmax");
    cuda_check(cudaStreamSynchronize(impl_->stream), "forward_sync");
    impl_->check_rdma_ok();
    return best;
}

void DeepSeekV41Model::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    if (T <= 0) return;
    if (!impl_->dspark.loaded || T == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, T, start_pos, 0);
        return;
    }
    impl_->lm_head_mode = 2;
    impl_->verify_out_ptr = h_out_tokens;
    struct ResetGuard {
        Impl* im;
        ~ResetGuard() { im->lm_head_mode = 0; im->verify_out_ptr = nullptr; }
    } rg{impl_.get()};
    forward_and_greedy(h_tokens, T, start_pos, 0);
}

bool DeepSeekV41Model::forward_batch_prefill_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int n_reqs, int32_t* h_out_tokens)
{
    if (!impl_ || n_reqs < 2 || n_reqs > 16 || !h_tokens || !h_slots || !h_positions || !h_lens) return false;
    int total_T = 0;
    for (int r = 0; r < n_reqs; ++r) {
        if (h_lens[r] <= 0 || h_slots[r] < 0 || h_slots[r] >= max_slots || h_positions[r] < 0) return false;
        if (h_positions[r] + h_lens[r] > max_seq_len) return false;
        for (int j = 0; j < r; ++j) {
            if (h_slots[j] == h_slots[r]) return false;
        }
        total_T += h_lens[r];
    }
    if (total_T <= 0 || total_T > max_batch_tokens) return false;

    if (tp_size > 1 && tp_rank == 0) {
        std::vector<int32_t> payload((size_t)(3 * n_reqs + total_T));
        for (int r = 0; r < n_reqs; ++r) {
            payload[(size_t)r] = h_slots[r];
            payload[(size_t)(n_reqs + r)] = h_positions[r];
            payload[(size_t)(2 * n_reqs + r)] = h_lens[r];
        }
        std::memcpy(payload.data() + 3 * n_reqs, h_tokens, (size_t)total_T * sizeof(int32_t));
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardBatchPrefill;
        cmd.T = total_T;
        cmd.start_pos = n_reqs;
        cmd.slot_id = h_slots[0];
        impl_->comm.ctrl.broadcast_cmd(cmd, payload.data(), (int)payload.size());
    }

    auto& bp = impl_->batch_prefill;
    bp.active = true;
    bp.n_reqs = n_reqs;
    bp.out_tokens = h_out_tokens;
    int off = 0;
    for (int r = 0; r < n_reqs; ++r) {
        bp.slots[r] = h_slots[r];
        bp.pos[r] = h_positions[r];
        bp.lens[r] = h_lens[r];
        bp.offs[r] = off;
        off += h_lens[r];
    }
    struct BpResetGuard {
        Impl* im;
        ~BpResetGuard() {
            im->batch_prefill.active = false;
            im->batch_prefill.n_reqs = 0;
            im->batch_prefill.out_tokens = nullptr;
        }
    } guard{impl_.get()};

    forward_and_greedy(h_tokens, total_T, 0, h_slots[0]);
    return true;
}

int DeepSeekV41Model::max_dspark_slots() const {
    return impl_->dspark.loaded ? max_slots : 0;
}

void DeepSeekV41Model::forward_batch_verify_ragged_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    int total = 0;
    for (int b = 0; b < B; ++b) {
        if (h_lens[b] <= 0) return;
        total += h_lens[b];
    }
    bool can_batch = (B >= 1 && total >= 2 && total <= 32 && total <= max_batch_tokens && cfg.head_dim == 512);
    if (can_batch) {
        int32_t flat_tokens[32];
        int32_t flat_slots[32];
        int32_t flat_pos[32];
        int off = 0;
        int min_b = 0;
        int min_end = h_positions[0] + h_lens[0];
        for (int b = 0; b < B; ++b) {
            int L = h_lens[b];
            int end_p = h_positions[b] + L;
            if (end_p < min_end) {
                min_end = end_p;
                min_b = b;
            }
            for (int j = 0; j < L; ++j) {
                flat_tokens[off + j] = h_tokens[off + j];
                flat_slots[off + j] = h_slots[b];
                flat_pos[off + j] = h_positions[b] + j;
            }
            off += L;
        }
        int bucket = total;
        if (impl_->is_exl3) {
            static constexpr int kBuckets[] = {2, 4, 6, 8, 10, 12, 16, 20, 24, 32};
            int cap = std::min(32, max_batch_tokens);
            for (int bk : kBuckets) {
                if (bk >= total && bk <= cap) {
                    bucket = bk;
                    break;
                }
            }
        }
        int pad_n = bucket - total;
        bool can_pad = (pad_n > 0 && min_end + pad_n <= max_seq_len);
        if (can_pad && cfg.sliding_window > 0) {
            int sw_lim = cfg.sliding_window + std::max(1, cfg.index_topk);
            int max_act_pos = 0;
            for (int i = 0; i < total; ++i) {
                if (flat_pos[i] > max_act_pos) max_act_pos = flat_pos[i];
            }
            if (max_act_pos + 1 <= sw_lim && min_end + pad_n > sw_lim) can_pad = false;
        }
        if (can_pad) {
            for (int i = total; i < bucket; ++i) {
                flat_tokens[i] = flat_tokens[0];
                flat_slots[i] = h_slots[min_b];
                flat_pos[i] = min_end + (i - total);
            }
            int32_t pad_out[32];
            impl_->batch_active_rows = total;
            forward_batch_decode_greedy(flat_tokens, flat_slots, flat_pos, bucket, pad_out);
            std::memcpy(h_out_tokens, pad_out, (size_t)total * sizeof(int32_t));
            return;
        }
        forward_batch_decode_greedy(h_tokens, flat_slots, flat_pos, total, h_out_tokens);
        return;
    }
    size_t tap_cap_toks = std::max<size_t>((size_t)max_batch_tokens, 32u);
    if (impl_->dspark.loaded && (size_t)total > tap_cap_toks) {
        throw std::runtime_error("forward_batch_verify_ragged_greedy aggregate batch exceeds DSpark tap capacity");
    }
    size_t tap_tok_elems = impl_->dspark.loaded ? (impl_->dspark.target_layers.size() * (size_t)cfg.hidden_size) : 0;
    std::vector<float> saved_taps((size_t)total * tap_tok_elems);
    int off = 0;
    for (int b = 0; b < B; ++b) {
        int L = h_lens[b];
        forward_batch_verify_greedy(h_tokens + off, h_slots + b, h_positions + b, 1, L, h_out_tokens + off);
        if (impl_->dspark.loaded && tap_tok_elems > 0) {
            cuda_check(cudaMemcpy(saved_taps.data() + (size_t)off * tap_tok_elems,
                                  impl_->dspark.b_taps, (size_t)L * tap_tok_elems * sizeof(float),
                                  cudaMemcpyDeviceToHost), "save_ragged_taps");
        }
        off += L;
    }
    if (impl_->dspark.loaded && tap_tok_elems > 0) {
        cuda_check(cudaMemcpy(impl_->dspark.b_taps, saved_taps.data(),
                              (size_t)total * tap_tok_elems * sizeof(float),
                              cudaMemcpyHostToDevice), "restore_ragged_taps");
        if (impl_->dspark.tp_sharded && tp_size > 1 && tp_rank == 0) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::DsparkSyncTaps;
            cmd.T = total;
            impl_->comm.ctrl.broadcast_cmd(cmd);
            impl_->comm.broadcast_f32(impl_->dspark.b_taps, (size_t)total * tap_tok_elems, 0, impl_->stream);
            cuda_check(cudaStreamSynchronize(impl_->stream), "ragged_taps_sync");
        }
    }
}

bool DeepSeekV41Model::forward_batch_verify_ragged_commit_draft(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int S, int next_L,
    int32_t* h_verify_out, int32_t* h_next_drafts, float* h_next_probs) {
    auto& ds = impl_->dspark;
    if (!ds.loaded || impl_->graphs_disabled || profile_stages || cfg.head_dim != 512 ||
        impl_->d_embed_bf16 == nullptr || ds.b_precommit_kv == nullptr ||
        impl_->shexp_stream == nullptr || impl_->b_shexp_xh == nullptr) return false;
    if (S < 2 || S > 8 || next_L < 1 || next_L > ds.block_size ||
        S * next_L > 32 || S * next_L > max_batch_tokens || S * (next_L + 1) > 48) return false;
    if (impl_->lm_head_tp && !ds.markov_tp) return false;
    if (tp_size > 1 && (!ds.tp_sharded || !impl_->workers_local_embed)) return false;
    size_t D = (size_t)cfg.hidden_size;
    if (!ds.fc.is_exl3() || ds.fc.cols > 3u * (uint32_t)D || ds.n_swa <= 0 ||
        (impl_->lm_head.rows / 128u) < 48u) return false;
    for (int il = 0; il < ds.num_layers; ++il) {
        if (!ds.layers[(size_t)il].wkv.is_exl3()) return false;
    }

    int total = 0;
    int max_L = 0;
    int32_t seq_offs[8] = {};
    for (int s = 0; s < S; ++s) {
        if (h_lens[s] < 1 || h_lens[s] > 8 || h_slots[s] < 0 || h_slots[s] >= max_slots) return false;
        seq_offs[s] = total;
        total += h_lens[s];
        if (h_lens[s] > max_L) max_L = h_lens[s];
    }
    if (total < 2 || total > (int)Impl::kPrecommitCap || total > max_batch_tokens) return false;

    int32_t flat_tokens[32];
    int32_t flat_slots[32];
    int32_t flat_pos[32];
    int off = 0;
    int min_b = 0;
    int min_end = h_positions[0] + h_lens[0];
    int max_b_pos = 0;
    for (int s = 0; s < S; ++s) {
        int L = h_lens[s];
        int end_p = h_positions[s] + L;
        if (end_p < min_end) {
            min_end = end_p;
            min_b = s;
        }
        for (int j = 0; j < L; ++j) {
            flat_tokens[off + j] = h_tokens[off + j];
            flat_slots[off + j] = h_slots[s];
            flat_pos[off + j] = h_positions[s] + j;
            if (flat_pos[off + j] > max_b_pos) max_b_pos = flat_pos[off + j];
        }
        off += L;
    }
    int bucket = total;
    if (impl_->is_exl3) {
        static constexpr int kBuckets[] = {2, 4, 6, 8, 10, 12, 16, 20, 24};
        int cap = std::min((int)Impl::kPrecommitCap, max_batch_tokens);
        for (int bk : kBuckets) {
            if (bk >= total && bk <= cap) {
                bucket = bk;
                break;
            }
        }
    }
    int pad_n = bucket - total;
    bool can_pad = (pad_n > 0 && min_end + pad_n <= max_seq_len);
    if (can_pad && cfg.sliding_window > 0) {
        int sw_lim = cfg.sliding_window + std::max(1, cfg.index_topk);
        if (max_b_pos + 1 <= sw_lim && min_end + pad_n > sw_lim) can_pad = false;
    }
    int run_B = can_pad ? bucket : total;
    if (run_B > (int)Impl::kPrecommitCap) return false;
    if (can_pad) {
        for (int i = total; i < bucket; ++i) {
            flat_tokens[i] = flat_tokens[0];
            flat_slots[i] = h_slots[min_b];
            flat_pos[i] = min_end + (i - total);
        }
    }
    uint32_t batch_topk_cap = (uint32_t)std::max(1, cfg.index_topk);
    bool batch_skip_indexer = (max_b_pos + 1 <= (int)batch_topk_cap);
    int bkey = run_B * 2 + (batch_skip_indexer ? 1 : 0);
    uint32_t dgkey = (uint32_t)S * 16u + (uint32_t)next_L;
    auto dgit = impl_->draft_batch_graphs.find(dgkey);
    if (tp_size <= 1 || tp_rank == 0) {
        if (impl_->cold_moe_plan.active()) return false;
        if (impl_->batch_graphs.find(bkey) == impl_->batch_graphs.end()) return false;
        if (dgit == impl_->draft_batch_graphs.end()) return false;
        if (tp_size > 1) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::ForwardBatchVerifyCommitDraft;
            cmd.T = S;
            cmd.start_pos = next_L;
            cmd.slot_id = total;
            std::vector<int32_t> meta((size_t)(3 * S + total));
            for (int s = 0; s < S; ++s) {
                meta[(size_t)s] = h_slots[s];
                meta[(size_t)(S + s)] = h_positions[s];
                meta[(size_t)(2 * S + s)] = h_lens[s];
            }
            std::memcpy(meta.data() + 3 * S, h_tokens, (size_t)total * sizeof(int32_t));
            impl_->comm.ctrl.broadcast_cmd(cmd, meta.data(), 3 * S + total);
        }
    }
    if (dgit == impl_->draft_batch_graphs.end()) {
        throw std::runtime_error("forward_batch_verify_ragged_commit_draft missing draft_batch_graph on worker");
    }

    struct ChainGuard {
        Impl* im;
        ~ChainGuard() {
            im->batch_chained_active = false;
            im->batch_active_rows = 0;
        }
    } cg{impl_.get()};
    impl_->batch_chained_active = true;
    impl_->batch_active_rows = can_pad ? total : 0;
    forward_batch_decode_greedy(flat_tokens, flat_slots, flat_pos, run_B, nullptr);

    std::memcpy(impl_->h_verify_in_pin, h_tokens, (size_t)total * sizeof(int32_t));
    cuda_check(cudaMemcpyAsync(impl_->d_verify_in, impl_->h_verify_in_pin, (size_t)total * sizeof(int32_t),
                               cudaMemcpyHostToDevice, impl_->stream), "copy_batch_chained_verify_in");
    std::memset(impl_->h_commit_meta_pin, 0, 32 * sizeof(int32_t));
    for (int s = 0; s < S; ++s) {
        impl_->h_commit_meta_pin[s] = seq_offs[s];
        impl_->h_commit_meta_pin[8 + s] = h_lens[s];
        impl_->h_commit_meta_pin[16 + s] = h_slots[s];
        impl_->h_commit_meta_pin[24 + s] = h_positions[s];
    }
    cuda_check(cudaMemcpyAsync(impl_->b_commit_meta, impl_->h_commit_meta_pin, 32 * sizeof(int32_t),
                               cudaMemcpyHostToDevice, impl_->stream), "copy_batch_chained_meta");

    cuda_gguf::launch_batch_verify_accept_prepare_draft(
        impl_->d_verify_in, impl_->b_argmax, impl_->b_commit_meta, impl_->d_verify_emitted,
        impl_->b_batch_slots, impl_->b_batch_pos, ds.b_markov_toks, impl_->d_embed_toks,
        (uint32_t)S, (uint32_t)next_L, ds.mask_token_id, impl_->stream);

    if ((tp_size <= 1 || tp_rank == 0) && h_verify_out != nullptr) {
        cuda_check(cudaMemcpyAsync(impl_->h_verify_out_pin, impl_->b_argmax, (size_t)total * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, impl_->stream), "copy_batch_chained_verify_out");
    }

    for (int il = 0; il < ds.num_layers; ++il) {
        const float* src_kv = ds.b_precommit_kv + (size_t)il * Impl::kPrecommitCap * (size_t)ds.head_dim;
        cuda_gguf::launch_dspark_kv_ring_write_ragged_dcount(
            src_kv, ds.kv_rings[(size_t)il], impl_->b_commit_meta, impl_->d_verify_emitted,
            (uint32_t)S, (uint32_t)max_L, (uint32_t)ds.n_swa, (uint32_t)ds.head_dim, impl_->stream);
    }

    uint32_t V = (uint32_t)cfg.vocab_size;
    int draft_total = S * next_L;
    cuda_gguf::launch_embed_bf16_to_f32(
        impl_->d_embed_bf16, impl_->d_embed_toks, impl_->b_hidden,
        (uint32_t)draft_total, (uint32_t)D, V, impl_->stream);
    if (ds.tp_sharded) impl_->check_rdma_ok();
    cuda_check(cudaGraphLaunch(dgit->second, impl_->stream), "chained_draft_batch_graph_launch");
    if (impl_->lm_head_tp && ds.markov_tp) {
        impl_->run_dspark_markov_tp(S, next_L, (uint32_t)D, V, nullptr, true);
    }

    if (tp_size > 1 && tp_rank > 0) {
        cuda_check(cudaStreamSynchronize(impl_->stream), "chained_batch_worker_sync");
        impl_->check_rdma_ok();
        return true;
    }

    bool copied_conf = false;
    if (h_next_probs != nullptr) {
        if (ds.conf_w != nullptr && ds.b_conf_probs != nullptr) {
            const uint16_t* w1 = reinterpret_cast<const uint16_t*>(ds.markov_w1.ptr);
            cuda_gguf::launch_dspark_confidence_f16(
                impl_->b_hidden, w1, ds.conf_w, ds.b_markov_toks, ds.b_conf_probs,
                (uint32_t)S, (uint32_t)next_L, (uint32_t)D, (uint32_t)ds.markov_rank, V, impl_->stream);
            cuda_check(cudaMemcpyAsync(impl_->h_conf_probs_pin, ds.b_conf_probs,
                                       (size_t)draft_total * sizeof(float),
                                       cudaMemcpyDeviceToHost, impl_->stream), "copy_chained_batch_conf");
            copied_conf = true;
        } else {
            for (int i = 0; i < draft_total; ++i) h_next_probs[i] = 0.5f;
        }
    }
    if (h_next_drafts != nullptr) {
        cuda_check(cudaMemcpyAsync(impl_->h_markov_pin, ds.b_markov_toks,
                                   (size_t)(S * (next_L + 1)) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, impl_->stream), "copy_chained_batch_drafts");
    }
    cuda_check(cudaStreamSynchronize(impl_->stream), "forward_batch_verify_chained_sync");
    impl_->check_rdma_ok();

    if (h_verify_out != nullptr) {
        std::memcpy(h_verify_out, impl_->h_verify_out_pin, (size_t)total * sizeof(int32_t));
    }
    if (copied_conf && h_next_probs != nullptr) {
        std::memcpy(h_next_probs, impl_->h_conf_probs_pin, (size_t)draft_total * sizeof(float));
    }
    if (h_next_drafts != nullptr) {
        for (int s = 0; s < S; ++s) {
            for (int i = 0; i < next_L; ++i) {
                h_next_drafts[s * next_L + i] = impl_->h_markov_pin[s * (next_L + 1) + i + 1];
            }
        }
    }
    return true;
}

void DeepSeekV41Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    if (B <= 0 || L <= 0) return;
    int total = B * L;
    bool can_batch = (B >= 1 && total >= 2 && total <= 32 && total <= max_batch_tokens && cfg.head_dim == 512);
    if (can_batch) {
        int32_t flat_slots[32];
        int32_t flat_pos[32];
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < L; ++j) {
                flat_slots[b * L + j] = h_slots[b];
                flat_pos[b * L + j] = h_positions[b] + j;
            }
        }
        forward_batch_decode_greedy(h_tokens, flat_slots, flat_pos, total, h_out_tokens);
        return;
    }
    size_t tap_cap_toks = std::max<size_t>((size_t)max_batch_tokens, 32u);
    if (impl_->dspark.loaded && (size_t)total > tap_cap_toks) {
        throw std::runtime_error("forward_batch_verify_greedy aggregate batch exceeds DSpark tap capacity");
    }
    size_t tap_tok_elems = impl_->dspark.loaded ? (impl_->dspark.target_layers.size() * (size_t)cfg.hidden_size) : 0;
    std::vector<float> saved_taps((size_t)total * tap_tok_elems);
    for (int b = 0; b < B; ++b) {
        if (L == 1) {
            h_out_tokens[b] = forward_and_greedy(h_tokens + b * L, 1, h_positions[b], h_slots[b]);
        } else {
            impl_->lm_head_mode = 1;
            forward_and_greedy(h_tokens + b * L, L, h_positions[b], h_slots[b]);
            impl_->lm_head_mode = 0;
            if (tp_size <= 1 || tp_rank == 0) {
                if (impl_->lm_head_tp) {
                    DsTpStepCmd cmd{};
                    cmd.op = DsTpOp::LmHead;
                    cmd.T = L;
                    cmd.slot_id = 1;
                    impl_->comm.ctrl.broadcast_cmd(cmd);
                    impl_->run_lm_head_argmax_tp((uint32_t)L, impl_->b_argmax);
                } else {
                    auto& ds = impl_->dspark;
                    uint32_t V = (uint32_t)cfg.vocab_size;
                    impl_->run_linear(impl_->lm_head, impl_->b_norm, ds.b_logits_blk, (uint32_t)L);
                    for (int j = 0; j < L; ++j) {
                        cuda_gguf::launch_argmax(ds.b_logits_blk + (size_t)j * V, impl_->b_argmax + j, V, impl_->stream);
                    }
                }
                cuda_check(cudaMemcpyAsync(h_out_tokens + b * L, impl_->b_argmax, (size_t)L * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_bverify_argmax");
            }
        }
        if (impl_->dspark.loaded && (tp_size <= 1 || tp_rank == 0)) {
            cuda_check(cudaMemcpyAsync(saved_taps.data() + (size_t)b * (size_t)L * tap_tok_elems,
                                       impl_->dspark.b_taps, (size_t)L * tap_tok_elems * sizeof(float),
                                       cudaMemcpyDeviceToHost, impl_->stream), "save_bverify_taps");
        }
        cuda_check(cudaStreamSynchronize(impl_->stream), "bverify_slot_sync");
    }
    if (impl_->dspark.loaded && (tp_size <= 1 || tp_rank == 0)) {
        cuda_check(cudaMemcpyAsync(impl_->dspark.b_taps, saved_taps.data(),
                                   saved_taps.size() * sizeof(float), cudaMemcpyHostToDevice, impl_->stream), "restore_bverify_taps");
        if (impl_->dspark.tp_sharded && tp_size > 1) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::DsparkSyncTaps;
            cmd.T = total;
            impl_->comm.ctrl.broadcast_cmd(cmd);
            impl_->comm.broadcast_f32(impl_->dspark.b_taps, saved_taps.size(), 0, impl_->stream);
        }
        cuda_check(cudaStreamSynchronize(impl_->stream), "bverify_taps_sync");
    }
}

void DeepSeekV41Model::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (!impl_->dspark.loaded || count <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    auto& ds = impl_->dspark;
    if (ds.tp_sharded && tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkCommit;
        cmd.T = count;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        int32_t aux = aux_tok_offset;
        impl_->comm.ctrl.broadcast_cmd(cmd, &aux, 1);
    }
    if (aux_tok_offset == 0 && ds.b_precommit_kv != nullptr && slot_id == impl_->dspark_precommitted_slot &&
        start_pos == impl_->dspark_precommitted_pos && count <= impl_->dspark_precommitted_T) {
        impl_->dspark_precommitted_T = 0;
        impl_->dspark_precommitted_pos = -1;
        impl_->dspark_batch_precommitted_B = 0;
        size_t slot_ring_off = (size_t)slot_id * (size_t)ds.n_swa * (size_t)ds.head_dim;
        for (int il = 0; il < ds.num_layers; ++il) {
            const float* src_kv = ds.b_precommit_kv + (size_t)il * Impl::kPrecommitCap * (size_t)ds.head_dim;
            cuda_gguf::launch_dspark_kv_ring_write(src_kv, ds.kv_rings[(size_t)il] + slot_ring_off,
                                                   (uint32_t)count, (uint32_t)start_pos, (uint32_t)ds.n_swa,
                                                   (uint32_t)ds.head_dim, impl_->stream);
        }
        return;
    }
    impl_->dspark_precommitted_T = 0;
    impl_->dspark_precommitted_pos = -1;
    impl_->dspark_batch_precommitted_B = 0;
    if (ds.n_swa > 0 && count > ds.n_swa) {
        int skip = count - ds.n_swa;
        aux_tok_offset += skip;
        start_pos += skip;
        count = ds.n_swa;
    }
    size_t D = (size_t)ds.hidden_size;
    size_t n_taps = ds.target_layers.size();
    const float* tap_ptr = ds.b_taps + (size_t)aux_tok_offset * n_taps * D;
    size_t slot_ring_off = (size_t)slot_id * (size_t)ds.n_swa * (size_t)ds.head_dim;
    uint32_t n_nope = (uint32_t)std::max(0, ds.head_dim - ds.n_rot);
    uint32_t n_rot = (uint32_t)std::max(0, ds.n_rot);

    impl_->run_linear(ds.fc, tap_ptr, ds.b_inp_g, (uint32_t)count);
    cuda_gguf::launch_rmsnorm(ds.b_inp_g, ds.enc_output_norm, ds.b_inp_g, (uint32_t)count, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
    for (int il = 0; il < ds.num_layers; ++il) {
        const auto& dl = ds.layers[(size_t)il];
        impl_->run_linear(dl.wkv, ds.b_inp_g, impl_->b_kv, (uint32_t)count);
        cuda_gguf::launch_rmsnorm(impl_->b_kv, dl.attn_kv_norm, impl_->b_kv_norm, (uint32_t)count, (uint32_t)ds.head_dim, ds.rms_norm_eps, impl_->stream);
        if (n_rot >= 2u) {
            cuda_gguf::launch_rope_partial(impl_->b_kv_norm, (uint32_t)count, (uint32_t)start_pos, 1u,
                                           1u, (uint32_t)ds.head_dim, n_nope, n_rot, 0u, ds.rope_freq_base, impl_->stream);
        }
        cuda_gguf::launch_dspark_kv_ring_write(impl_->b_kv_norm, ds.kv_rings[(size_t)il] + slot_ring_off,
                                               (uint32_t)count, (uint32_t)start_pos, (uint32_t)ds.n_swa, (uint32_t)ds.head_dim, impl_->stream);
    }
}

void DeepSeekV41Model::commit_dspark_context_batch(const int32_t* h_counts, const int32_t* h_start_pos,
                                                   const int32_t* h_slots, const int32_t* h_aux_offsets, int B) {
    if (!impl_->dspark.loaded || B <= 0) return;
    if (B == 1) {
        if (h_counts[0] > 0) commit_dspark_context(h_counts[0], h_start_pos[0], h_slots[0], h_aux_offsets[0]);
        return;
    }
    auto& ds = impl_->dspark;
    size_t D = (size_t)ds.hidden_size;
    size_t n_taps = ds.target_layers.size();
    size_t tap_elems = n_taps * D;
    size_t q_cap = std::max<size_t>((size_t)max_batch_tokens * (size_t)impl_->local_heads * (size_t)cfg.head_dim,
                                    32u * (size_t)cfg.num_attention_heads * (size_t)cfg.head_dim);

    int total_c = 0;
    for (int b = 0; b < B; ++b) {
        int c = h_counts[b];
        if (c <= 0 || h_slots[b] < 0 || h_slots[b] >= max_slots) continue;
        if (ds.n_swa > 0 && c > ds.n_swa) c = ds.n_swa;
        total_c += c;
    }
    if (total_c == 0) return;
    if (total_c > 32 || (size_t)total_c * tap_elems > q_cap ||
        total_c > max_batch_tokens || ds.n_swa <= 0) {
        for (int b = 0; b < B; ++b) {
            if (h_counts[b] > 0) commit_dspark_context(h_counts[b], h_start_pos[b], h_slots[b], h_aux_offsets[b]);
        }
        return;
    }
    if (ds.tp_sharded && tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkCommitBatch;
        cmd.T = B;
        std::vector<int32_t> meta((size_t)(4 * B));
        for (int b = 0; b < B; ++b) {
            meta[(size_t)b] = h_counts[b];
            meta[(size_t)(B + b)] = h_start_pos[b];
            meta[(size_t)(2 * B + b)] = h_slots[b];
            meta[(size_t)(3 * B + b)] = h_aux_offsets[b];
        }
        impl_->comm.ctrl.broadcast_cmd(cmd, meta.data(), 4 * B);
    }

    int32_t* p_slots = impl_->h_commit_meta_pin;
    int32_t* p_pos = impl_->h_commit_meta_pin + 32;
    int32_t* p_src = impl_->h_commit_meta_pin + 64;
    int idx = 0;
    for (int b = 0; b < B; ++b) {
        int c = h_counts[b];
        int sp = h_start_pos[b];
        int ao = h_aux_offsets[b];
        int sl = h_slots[b];
        if (c <= 0 || sl < 0 || sl >= max_slots) continue;
        if (ds.n_swa > 0 && c > ds.n_swa) {
            int skip = c - ds.n_swa;
            ao += skip;
            sp += skip;
            c = ds.n_swa;
        }
        for (int j = 0; j < c; ++j) {
            p_slots[idx] = sl;
            p_pos[idx] = sp + j;
            p_src[idx] = ao + j;
            ++idx;
        }
    }
    cuda_check(cudaMemcpyAsync(impl_->b_commit_meta, impl_->h_commit_meta_pin, 96 * sizeof(int32_t),
                               cudaMemcpyHostToDevice, impl_->stream), "copy_commit_meta");
    const int32_t* d_slots = impl_->b_commit_meta;
    const int32_t* d_pos = impl_->b_commit_meta + 32;
    const int32_t* d_src = impl_->b_commit_meta + 64;

    bool hit_batch_precommit = (ds.b_precommit_kv != nullptr && impl_->dspark_batch_precommitted_B > 0 &&
                                total_c <= impl_->dspark_batch_precommitted_B);
    if (hit_batch_precommit) {
        for (int j = 0; j < total_c; ++j) {
            int src_i = p_src[j];
            if (src_i < 0 || src_i >= impl_->dspark_batch_precommitted_B ||
                p_slots[j] != impl_->dspark_batch_precommitted_slots[src_i] ||
                p_pos[j] != impl_->dspark_batch_precommitted_pos[src_i]) {
                hit_batch_precommit = false;
                break;
            }
        }
    }
    impl_->dspark_batch_precommitted_B = 0;
    if (hit_batch_precommit) {
        for (int il = 0; il < ds.num_layers; ++il) {
            const float* src_kv = ds.b_precommit_kv + (size_t)il * Impl::kPrecommitCap * (size_t)ds.head_dim;
            cuda_gguf::launch_gather_rows_f32(src_kv, d_src, impl_->b_kv_norm,
                                              (uint32_t)total_c, (uint32_t)ds.head_dim, impl_->stream);
            cuda_gguf::launch_dspark_kv_ring_write_batched(impl_->b_kv_norm, ds.kv_rings[(size_t)il],
                                                           d_slots, d_pos, (uint32_t)total_c,
                                                           (uint32_t)ds.n_swa, (uint32_t)ds.head_dim, impl_->stream);
        }
        return;
    }

    float* gathered_taps = impl_->b_q;
    cuda_gguf::launch_gather_rows_f32(ds.b_taps, d_src, gathered_taps, (uint32_t)total_c, (uint32_t)tap_elems, impl_->stream);
    impl_->run_linear(ds.fc, gathered_taps, ds.b_inp_g, (uint32_t)total_c);
    cuda_gguf::launch_rmsnorm(ds.b_inp_g, ds.enc_output_norm, ds.b_inp_g, (uint32_t)total_c, (uint32_t)D, ds.rms_norm_eps, impl_->stream);

    uint32_t n_nope = (uint32_t)std::max(0, ds.head_dim - ds.n_rot);
    uint32_t n_rot = (uint32_t)std::max(0, ds.n_rot);
    for (int il = 0; il < ds.num_layers; ++il) {
        const auto& dl = ds.layers[(size_t)il];
        impl_->run_linear(dl.wkv, ds.b_inp_g, impl_->b_kv, (uint32_t)total_c);
        cuda_gguf::launch_rmsnorm(impl_->b_kv, dl.attn_kv_norm, impl_->b_kv_norm, (uint32_t)total_c, (uint32_t)ds.head_dim, ds.rms_norm_eps, impl_->stream);
        if (n_rot >= 2u) {
            cuda_gguf::launch_rope_partial_batched(impl_->b_kv_norm, d_pos, (uint32_t)total_c, 1u,
                                                   (uint32_t)ds.head_dim, n_nope, n_rot, 0u, ds.rope_freq_base, impl_->stream);
        }
        cuda_gguf::launch_dspark_kv_ring_write_batched(impl_->b_kv_norm, ds.kv_rings[(size_t)il],
                                                       d_slots, d_pos, (uint32_t)total_c,
                                                       (uint32_t)ds.n_swa, (uint32_t)ds.head_dim, impl_->stream);
    }
}

void DeepSeekV41Model::draft_tokens_with_conf(int32_t anchor_tok, int anchor_pos, int num_draft,
                                              int32_t* h_out_drafts, float* h_out_probs, int slot_id) {
    if (!impl_->dspark.loaded || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    auto& ds = impl_->dspark;
    int B = std::clamp(num_draft, 1, ds.block_size);
    size_t D = (size_t)ds.hidden_size;
    uint32_t hc = (uint32_t)std::max(1, ds.hc_mult);
    uint32_t n_nope = (uint32_t)std::max(0, ds.head_dim - ds.n_rot);
    uint32_t n_rot = (uint32_t)std::max(0, ds.n_rot);
    uint32_t ds_heads = ds.local_heads > 0u ? ds.local_heads : (uint32_t)ds.n_heads;
    size_t slot_ring_off = (size_t)slot_id * (size_t)ds.n_swa * (size_t)ds.head_dim;

    if (ds.tp_sharded && tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkDraft;
        cmd.T = impl_->dspark_sampled_logits_only ? -B : B;
        cmd.start_pos = anchor_pos;
        cmd.slot_id = slot_id;
        impl_->comm.ctrl.broadcast_cmd(cmd, &anchor_tok, 1);
    }
    bool local_embed = (tp_size <= 1) || impl_->workers_local_embed;
    if (local_embed || tp_rank == 0) {
        std::vector<int32_t> blk_toks((size_t)B, ds.mask_token_id);
        blk_toks[0] = anchor_tok;
        impl_->embed_tokens_to_gpu(gguf, cfg.vocab_size, D, blk_toks.data(), B);
    }
    if (!local_embed && ds.tp_sharded && tp_size > 1) {
        impl_->bcast_f32_fast(impl_->b_hidden, (size_t)B * D);
    }
    impl_->h_markov_pin[0] = anchor_tok;
    cudaMemcpyAsync(ds.b_markov_toks, impl_->h_markov_pin, sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);

    float attn_scale = 1.0f / std::sqrt((float)ds.head_dim);
    uint32_t V = (uint32_t)cfg.vocab_size;
    const uint16_t* w1 = reinterpret_cast<const uint16_t*>(ds.markov_w1.ptr);
    const uint16_t* w2 = reinterpret_cast<const uint16_t*>(ds.markov_w2.ptr);

    auto emit_draft_body = [&](bool use_dpos) {
        uint16_t* sa = impl_->b_streams_a;
        uint16_t* sb = impl_->b_streams_b;
        float* pre_attn = impl_->b_hc_pre_a;
        float* pre_ffn = impl_->b_hc_pre_b;
        cuda_gguf::launch_mhc_expand(impl_->b_hidden, sa, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
        bool have_inv_rms = false;
        for (int il = 0; il < ds.num_layers; ++il) {
            const auto& dl = ds.layers[(size_t)il];
            impl_->encode_hc_mixes(sa, dl.hc_attn_fn, dl.hc_attn_scale, dl.hc_attn_base,
                                   pre_attn, impl_->b_hc_post, impl_->b_hc_comb,
                                   (uint32_t)B, (uint32_t)D, hc, (uint32_t)ds.hc_sinkhorn_iters, ds.rms_norm_eps, ds.hc_eps,
                                   have_inv_rms);
            have_inv_rms = false;
            if (B >= 2 && dl.wq_a.is_exl3() && dl.wkv.is_exl3() &&
                dl.wq_a.cols == (uint32_t)D && dl.wkv.cols == (uint32_t)D &&
                dl.wq_a.exl3_n_major == dl.wkv.exl3_n_major && (((uint32_t)D) & 127u) == 0u) {
                uint16_t* xh_a = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
                uint16_t* xh_b = xh_a + (size_t)B * D;
                if (il > 0) {
                    cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                        sa, pre_ffn, dl.attn_norm, dl.wq_a.exl3_suh, dl.wkv.exl3_suh,
                        xh_a, xh_b, nullptr, (uint32_t)B, (uint32_t)D, hc, ds.rms_norm_eps, impl_->stream);
                } else {
                    cuda_exl3::launch_rmsnorm_hadamard128_pre_dual_f16(
                        impl_->b_hidden, dl.attn_norm, dl.wq_a.exl3_suh, dl.wkv.exl3_suh,
                        xh_a, xh_b, nullptr, (uint32_t)B, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
                }
                cuda_exl3::launch_exl3_dual_dense_from_xh_f16(
                    xh_a, xh_b,
                    dl.wq_a.ptr, dl.wq_a.exl3_svh, dl.wq_a.exl3_bits, dl.wq_a.rows,
                    dl.wkv.ptr, dl.wkv.exl3_svh, dl.wkv.exl3_bits, dl.wkv.rows,
                    impl_->b_qr, impl_->b_kv, (uint32_t)B, (uint32_t)D, impl_->stream, dl.wq_a.exl3_n_major);
            } else {
                if (il > 0) {
                    cuda_gguf::launch_hc_pre(sa, pre_ffn, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
                }
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, dl.attn_norm, impl_->b_norm, (uint32_t)B, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
                impl_->run_dual_linear(dl.wq_a, dl.wkv, impl_->b_norm, impl_->b_qr, impl_->b_kv, (uint32_t)B);
            }
            if (B >= 2 && dl.wq_b.is_exl3() && dl.wq_b.cols == (uint32_t)ds.q_lora_rank &&
                (((uint32_t)ds.q_lora_rank) & 127u) == 0u) {
                uint16_t* xh_q = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
                cuda_exl3::launch_rmsnorm_hadamard128_pre_f16(
                    impl_->b_qr, dl.attn_q_a_norm, dl.wq_b.exl3_suh, xh_q, nullptr,
                    (uint32_t)B, (uint32_t)ds.q_lora_rank, ds.rms_norm_eps, impl_->stream);
                cuda_exl3::launch_exl3_gemv_from_xh_f16(
                    xh_q, dl.wq_b.ptr, dl.wq_b.exl3_svh, impl_->b_q,
                    (uint32_t)B, dl.wq_b.rows, dl.wq_b.cols, dl.wq_b.exl3_bits, impl_->stream, dl.wq_b.exl3_n_major);
            } else {
                cuda_gguf::launch_rmsnorm(impl_->b_qr, dl.attn_q_a_norm, impl_->b_qr_norm, (uint32_t)B, (uint32_t)ds.q_lora_rank, ds.rms_norm_eps, impl_->stream);
                impl_->run_linear(dl.wq_b, impl_->b_qr_norm, impl_->b_q, (uint32_t)B);
            }
            cuda_gguf::launch_rmsnorm(impl_->b_kv, dl.attn_kv_norm, impl_->b_kv_norm, (uint32_t)B, (uint32_t)ds.head_dim, ds.rms_norm_eps, impl_->stream);
            if (use_dpos) {
                if (n_rot >= 2u) {
                    cuda_gguf::launch_rope_partial_dpos(impl_->b_q, impl_->d_pos_slot, (uint32_t)B, 1u,
                                                        ds_heads, (uint32_t)ds.head_dim, n_nope, n_rot, 0u, ds.rope_freq_base, impl_->stream);
                    cuda_gguf::launch_rope_partial_dpos(impl_->b_kv_norm, impl_->d_pos_slot, (uint32_t)B, 1u,
                                                        1u, (uint32_t)ds.head_dim, n_nope, n_rot, 0u, ds.rope_freq_base, impl_->stream);
                }
                cuda_gguf::launch_dspark_mqa_sink_attn_dpos(impl_->b_q, ds.kv_rings[(size_t)il], impl_->b_kv_norm,
                                                            dl.attn_sinks, impl_->b_attn_out, impl_->d_pos_slot,
                                                            (uint32_t)B, ds_heads, (uint32_t)ds.head_dim,
                                                            (uint32_t)ds.n_swa, attn_scale, impl_->stream);
                if (n_rot >= 2u) {
                    cuda_gguf::launch_rope_partial_dpos(impl_->b_attn_out, impl_->d_pos_slot, (uint32_t)B, 1u,
                                                        ds_heads, (uint32_t)ds.head_dim, n_nope, n_rot, 1u, ds.rope_freq_base, impl_->stream);
                }
            } else {
                if (n_rot >= 2u) {
                    cuda_gguf::launch_rope_partial(impl_->b_q, (uint32_t)B, (uint32_t)anchor_pos, 1u,
                                                   ds_heads, (uint32_t)ds.head_dim, n_nope, n_rot, 0u, ds.rope_freq_base, impl_->stream);
                    cuda_gguf::launch_rope_partial(impl_->b_kv_norm, (uint32_t)B, (uint32_t)anchor_pos, 1u,
                                                   1u, (uint32_t)ds.head_dim, n_nope, n_rot, 0u, ds.rope_freq_base, impl_->stream);
                }
                cuda_gguf::launch_dspark_mqa_sink_attn(impl_->b_q, ds.kv_rings[(size_t)il] + slot_ring_off, impl_->b_kv_norm,
                                                       dl.attn_sinks, impl_->b_attn_out, (uint32_t)B, ds_heads,
                                                       (uint32_t)ds.head_dim, (uint32_t)anchor_pos, (uint32_t)ds.n_swa, attn_scale, impl_->stream);
                if (n_rot >= 2u) {
                    cuda_gguf::launch_rope_partial(impl_->b_attn_out, (uint32_t)B, (uint32_t)anchor_pos, 1u,
                                                   ds_heads, (uint32_t)ds.head_dim, n_nope, n_rot, 1u, ds.rope_freq_base, impl_->stream);
                }
            }
            impl_->run_grouped_linear(dl.wo_a, impl_->b_attn_out, impl_->b_oa, (uint32_t)B);
            if (ds.tp_sharded) {
                impl_->run_wo_b_allreduce_hc_post(dl, impl_->b_oa, sa, sb, impl_->b_flat_norm, (uint32_t)B, (uint32_t)D, hc, ds.rms_norm_eps);
            } else {
                impl_->run_linear(dl.wo_b, impl_->b_oa, impl_->b_sub_out, (uint32_t)B);
                cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(impl_->b_sub_out, sa, impl_->b_hc_post, impl_->b_hc_comb,
                                                          sb, impl_->b_flat_norm, (uint32_t)B, (uint32_t)D, hc, ds.rms_norm_eps, impl_->stream);
            }
            std::swap(sa, sb);

            impl_->encode_hc_mixes(sa, dl.hc_ffn_fn, dl.hc_ffn_scale, dl.hc_ffn_base,
                                   pre_ffn, impl_->b_hc_post, impl_->b_hc_comb,
                                   (uint32_t)B, (uint32_t)D, hc, (uint32_t)ds.hc_sinkhorn_iters, ds.rms_norm_eps, ds.hc_eps,
                                   true);

            cuda_exl3::Exl3FoldedShexp ds_folded_shexp{};
            bool fold_ds_shexp = impl_->try_make_folded_shexp(dl, (uint32_t)B, (uint32_t)ds.top_k, ds.swiglu_clamp_shexp, ds_folded_shexp);
            bool overlap_ds_shexp = !fold_ds_shexp && impl_->can_overlap_shexp(dl, (uint32_t)B, (uint32_t)ds.top_k) &&
                                    dl.ffn_gate_shexp.rows <= impl_->shexp_inter_cap;
            if (fold_ds_shexp) {
                cuda_gguf::launch_hc_pre(sa, pre_attn, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, dl.ffn_norm, impl_->b_norm, (uint32_t)B, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
                cudaMemsetAsync(impl_->b_sub_out, 0, (size_t)B * D * sizeof(float), impl_->stream);
            } else if (overlap_ds_shexp && B >= 2 && dl.ffn_gate_shexp.cols == (uint32_t)D && (((uint32_t)D) & 127u) == 0u) {
                uint16_t* xh_g = reinterpret_cast<uint16_t*>(impl_->b_shexp_xh);
                uint16_t* xh_u = xh_g + (size_t)B * D;
                cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                    sa, pre_attn, dl.ffn_norm, dl.ffn_gate_shexp.exl3_suh, dl.ffn_up_shexp.exl3_suh,
                    xh_g, xh_u, impl_->b_norm, (uint32_t)B, (uint32_t)D, hc, ds.rms_norm_eps, impl_->stream);
                impl_->launch_shexp_side_stream_from_xh_f16(dl, (uint32_t)B, ds.swiglu_clamp_shexp);
            } else {
                cuda_gguf::launch_hc_pre(sa, pre_attn, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, dl.ffn_norm, impl_->b_norm, (uint32_t)B, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
                if (overlap_ds_shexp) {
                    impl_->launch_shexp_side_stream(dl, (uint32_t)B, ds.swiglu_clamp_shexp);
                } else {
                    impl_->run_gate_up_swiglu(dl.ffn_gate_shexp, dl.ffn_up_shexp, impl_->b_norm, impl_->b_ffn_act,
                                              (uint32_t)B, ds.swiglu_clamp_shexp);
                    impl_->run_linear(dl.ffn_down_shexp, impl_->b_ffn_act, impl_->b_sub_out, (uint32_t)B);
                }
            }

            impl_->run_linear(dl.router, impl_->b_norm, impl_->b_router_logits, (uint32_t)B);
            bool fused_ds_router = (B <= 32 && ds.top_k > 0 && ds.top_k <= 16 && ds.n_experts <= 512 &&
                                    dl.ffn_gate_exps.is_exl3() && dl.ffn_up_exps.is_exl3() &&
                                    dl.ffn_gate_exps.exl3_bits == dl.ffn_up_exps.exl3_bits);
            if (fused_ds_router) {
                cuda_exl3::launch_exl3_router_topk_group_slots(
                    impl_->b_router_logits, dl.router_bias, impl_->b_topk_ids, impl_->b_topk_w,
                    (uint32_t)B, (uint32_t)ds.n_experts, (uint32_t)ds.top_k, 1u, ds.route_scale,
                    0u, (uint32_t)ds.n_experts, impl_->stream);
            } else {
                cuda_gguf::launch_router_sqrtsoftplus_topk(impl_->b_router_logits, dl.router_bias, impl_->b_topk_ids, impl_->b_topk_w,
                                                           (uint32_t)B, (uint32_t)ds.n_experts, (uint32_t)ds.top_k, 1u, ds.route_scale, impl_->stream);
            }
            if (dl.ffn_gate_exps.is_exl3()) {
                const uint16_t* down_suh_fused =
                    (dl.ffn_down_exps.is_exl3() && dl.ffn_down_exps.exl3_suh != nullptr &&
                     dl.ffn_down_exps.cols == dl.ffn_gate_exps.rows)
                        ? dl.ffn_down_exps.exl3_suh
                        : nullptr;
                bool act_is_f16_xh = false;
                cuda_exl3::launch_exl3_moe_gate_up_swiglu(
                    impl_->b_norm,
                    dl.ffn_gate_exps.ptr, dl.ffn_gate_exps.exl3_suh, dl.ffn_gate_exps.exl3_svh,
                    dl.ffn_gate_exps.exl3_bits, dl.ffn_gate_exps.group_stride_bytes,
                    dl.ffn_up_exps.ptr, dl.ffn_up_exps.exl3_suh, dl.ffn_up_exps.exl3_svh,
                    dl.ffn_up_exps.exl3_bits, dl.ffn_up_exps.group_stride_bytes,
                    impl_->b_topk_ids, impl_->b_exl3_xh, impl_->b_ffn_act,
                    (uint32_t)B, (uint32_t)ds.top_k, dl.ffn_gate_exps.rows, dl.ffn_gate_exps.cols,
                    0u, (uint32_t)ds.n_experts, ds.swiglu_clamp_exp, impl_->stream,
                    impl_->b_ffn_gate, impl_->b_ffn_up, down_suh_fused, &act_is_f16_xh, fused_ds_router,
                    false, fold_ds_shexp ? &ds_folded_shexp : nullptr);
                if (overlap_ds_shexp) cudaStreamWaitEvent(impl_->stream, impl_->ev_shexp_done, 0);
                cuda_exl3::launch_exl3_moe_down_accum(
                    impl_->b_ffn_act,
                    dl.ffn_down_exps.ptr, dl.ffn_down_exps.exl3_suh, dl.ffn_down_exps.exl3_svh,
                    dl.ffn_down_exps.exl3_bits, dl.ffn_down_exps.group_stride_bytes,
                    impl_->b_topk_ids, impl_->b_topk_w, impl_->b_exl3_xh, impl_->b_sub_out,
                    (uint32_t)B, (uint32_t)ds.top_k, dl.ffn_down_exps.rows, dl.ffn_down_exps.cols,
                    0u, (uint32_t)ds.n_experts, impl_->stream,
                    dl.ffn_gate_exps.exl3_bits == dl.ffn_up_exps.exl3_bits, act_is_f16_xh,
                    fold_ds_shexp ? &ds_folded_shexp : nullptr);
            } else {
                cuda_gguf::launch_moe_gate_up_swiglu(dl.ffn_gate_exps.type, impl_->b_norm, dl.ffn_gate_exps.ptr, dl.ffn_up_exps.ptr,
                                                     impl_->b_topk_ids, impl_->b_ffn_act, (uint32_t)B, dl.ffn_gate_exps.rows,
                                                     dl.ffn_gate_exps.cols, (uint32_t)ds.top_k, dl.ffn_gate_exps.group_stride_bytes,
                                                     ds.swiglu_clamp_exp, impl_->stream, 0u, (uint32_t)ds.n_experts);
                cuda_gguf::launch_moe_down_accum(dl.ffn_down_exps.type, impl_->b_ffn_act, dl.ffn_down_exps.ptr,
                                                 impl_->b_topk_ids, impl_->b_topk_w, impl_->b_sub_out,
                                                 (uint32_t)B, dl.ffn_down_exps.rows, dl.ffn_down_exps.cols,
                                                 (uint32_t)ds.top_k, dl.ffn_down_exps.group_stride_bytes, impl_->stream, 0u, (uint32_t)ds.n_experts);
            }
            bool fuse_next = (il + 1 < ds.num_layers);
            impl_->allreduce_sub_out_hc_post(ds.tp_sharded, sa, sb, fuse_next ? impl_->b_flat_norm : nullptr,
                                             (uint32_t)B, (uint32_t)D, hc, ds.rms_norm_eps);
            have_inv_rms = fuse_next;
            std::swap(sa, sb);
        }
        cuda_gguf::launch_hc_pre(sa, pre_ffn, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
        cuda_gguf::launch_rmsnorm(impl_->b_hidden, ds.output_norm, impl_->b_norm, (uint32_t)B, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
        if (!impl_->lm_head_tp && (tp_size <= 1 || tp_rank == 0)) {
            impl_->run_linear(impl_->lm_head, impl_->b_norm, ds.b_logits_blk, (uint32_t)B);
            for (int i = 0; i < B; ++i) {
                cuda_gguf::launch_markov_bias_add_bf16(ds.b_logits_blk + (size_t)i * V, w1, w2,
                                                       ds.b_markov_toks + i, ds.b_markov_logits, V, (uint32_t)ds.markov_rank, impl_->stream);
                cuda_gguf::launch_argmax(ds.b_markov_logits, ds.b_markov_toks + i + 1, V, impl_->stream);
            }
        }
    };

    bool launched = false;
    if (!impl_->graphs_disabled) {
        if (!impl_->draft_graph_warmed[B]) {
            impl_->draft_graph_warmed[B] = true;
        } else {
        impl_->h_pos_slot_pin[0] = anchor_pos;
        impl_->h_pos_slot_pin[1] = slot_id;
        cudaMemcpyAsync(impl_->d_pos_slot, impl_->h_pos_slot_pin, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
        auto git = impl_->draft_graphs.find(B);
        if (git == impl_->draft_graphs.end()) {
            cuda_check(cudaStreamSynchronize(impl_->stream), "draft_graph_pre_sync");
            cudaGraph_t graph = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeRelaxed);
            if (ce == cudaSuccess) {
                emit_draft_body(true);
                ce = cudaStreamEndCapture(impl_->stream, &graph);
            }
            if (ce == cudaSuccess && graph) {
                cudaGraphExec_t exec = nullptr;
                ce = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                cudaGraphDestroy(graph);
                if (ce == cudaSuccess && exec) {
                    impl_->draft_graphs[B] = exec;
                    git = impl_->draft_graphs.find(B);
                    if (tp_rank == 0) fprintf(stderr, "[cuda-graph] captured draft B=%d%s\n", B, ds.tp_sharded ? " tp=2" : "");
                } else {
                    fprintf(stderr, "[cuda-graph] draft instantiate failed (B=%d): %s\n", B, cudaGetErrorString(ce));
                    if (exec) cudaGraphExecDestroy(exec);
                }
            } else {
                fprintf(stderr, "[cuda-graph] draft capture failed (B=%d): %s\n", B, cudaGetErrorString(ce));
                if (graph) cudaGraphDestroy(graph);
            }
        }
        if (git != impl_->draft_graphs.end()) {
            if (ds.tp_sharded) impl_->check_rdma_ok();
            cuda_check(cudaGraphLaunch(git->second, impl_->stream), "draft_graph_launch");
            launched = true;
        }
        }
    }
    if (!launched) {
        emit_draft_body(false);
    }
    if (impl_->dspark_sampled_logits_only) {
        if (impl_->lm_head_tp && ds.markov_tp) {
            if (!ds.tp_sharded && tp_size > 1 && tp_rank == 0) {
                DsTpStepCmd cmd{};
                cmd.op = DsTpOp::LmHead;
                cmd.T = B;
                cmd.slot_id = 4;
                impl_->comm.ctrl.broadcast_cmd(cmd);
                impl_->bcast_f32_fast(impl_->b_norm, (size_t)B * D);
            }
            impl_->run_draft_lm_head_local((uint32_t)B, (uint32_t)D);
            if (tp_size > 1 && tp_rank > 0) {
                cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_draft_sampled_worker_sync");
                impl_->check_rdma_ok();
            }
            return;
        }
        if (tp_size > 1 && tp_rank > 0) {
            cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_draft_sampled_worker_sync");
            impl_->check_rdma_ok();
            return;
        }
        if (impl_->lm_head_tp) {
            impl_->run_lm_head_full_tp((uint32_t)B, (uint32_t)D, ds.b_logits_blk);
        }
        return;
    }
    if (impl_->lm_head_tp) {
        if (ds.markov_tp) {
            impl_->run_dspark_markov_tp(1, B, (uint32_t)D, V, &anchor_tok, ds.tp_sharded);
        } else if (tp_size <= 1 || tp_rank == 0) {
            impl_->run_lm_head_full_tp((uint32_t)B, (uint32_t)D, ds.b_logits_blk);
            for (int i = 0; i < B; ++i) {
                cuda_gguf::launch_markov_bias_add_bf16(ds.b_logits_blk + (size_t)i * V, w1, w2,
                                                       ds.b_markov_toks + i, ds.b_markov_logits, V, (uint32_t)ds.markov_rank, impl_->stream);
                cuda_gguf::launch_argmax(ds.b_markov_logits, ds.b_markov_toks + i + 1, V, impl_->stream);
            }
        }
    }
    if (tp_size > 1 && tp_rank > 0) {
        cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_draft_worker_sync");
        impl_->check_rdma_ok();
        return;
    }
    if (h_out_probs != nullptr && ds.conf_w != nullptr && ds.b_conf_probs != nullptr) {
        cuda_gguf::launch_dspark_confidence_f16(
            impl_->b_hidden, w1, ds.conf_w, ds.b_markov_toks, ds.b_conf_probs,
            1u, (uint32_t)B, (uint32_t)D, (uint32_t)ds.markov_rank, V, impl_->stream);
        cuda_check(cudaMemcpyAsync(h_out_probs, ds.b_conf_probs, (size_t)B * sizeof(float),
                                   cudaMemcpyDeviceToHost, impl_->stream), "copy_dspark_conf_s1");
    } else if (h_out_probs != nullptr) {
        for (int i = 0; i < B; ++i) h_out_probs[i] = 0.5f;
    }
    cuda_check(cudaMemcpyAsync(h_out_drafts, ds.b_markov_toks + 1, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_dspark_drafts");
    cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_draft_sync");
}

void DeepSeekV41Model::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    draft_tokens_with_conf(anchor_tok, anchor_pos, num_draft, h_out_drafts, nullptr, slot_id);
}

bool DeepSeekV41Model::has_dspark_confidence() const {
    if (dspark_conf_mode == 0) return false;
    if (dspark_conf_mode < 0) {
        const char* env = std::getenv("WARPGRID_DS_DSPARK_CONF");
        if (env && env[0] == '0' && env[1] == '\0') return false;
    }
    return impl_->dspark.loaded && impl_->dspark.conf_w != nullptr && impl_->dspark.b_conf_probs != nullptr;
}

void DeepSeekV41Model::draft_tokens_batch(const int32_t* anchor_toks, const int32_t* anchor_pos,
                                          const int32_t* slots, int S, int num_draft, int32_t* h_out_drafts) {
    draft_tokens_batch_with_conf(anchor_toks, anchor_pos, slots, S, num_draft, h_out_drafts, nullptr);
}

void DeepSeekV41Model::draft_tokens_batch_with_conf(const int32_t* anchor_toks, const int32_t* anchor_pos,
                                                    const int32_t* slots, int S, int num_draft,
                                                    int32_t* h_out_drafts, float* h_out_probs) {
    if (!impl_->dspark.loaded || S <= 0 || num_draft <= 0) return;
    auto& ds = impl_->dspark;
    int L = std::clamp(num_draft, 1, ds.block_size);
    int total = S * L;
    if (S == 1 || S > 8 || total > 32 || total > max_batch_tokens || L != num_draft || (S * (L + 1)) > 48) {
        for (int s = 0; s < S; ++s) {
            draft_tokens_with_conf(anchor_toks[s], anchor_pos[s], num_draft,
                                   h_out_drafts + s * num_draft,
                                   h_out_probs ? (h_out_probs + s * num_draft) : nullptr,
                                   slots[s]);
        }
        return;
    }
    for (int s = 0; s < S; ++s) {
        if (slots[s] < 0 || slots[s] >= max_slots) return;
    }
    size_t D = (size_t)ds.hidden_size;
    uint32_t hc = (uint32_t)std::max(1, ds.hc_mult);
    uint32_t n_nope = (uint32_t)std::max(0, ds.head_dim - ds.n_rot);
    uint32_t n_rot = (uint32_t)std::max(0, ds.n_rot);
    uint32_t ds_heads = ds.local_heads > 0u ? ds.local_heads : (uint32_t)ds.n_heads;

    if (ds.tp_sharded && tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkDraftBatch;
        cmd.T = S;
        cmd.start_pos = L;
        cmd.slot_id = impl_->dspark_sampled_logits_only ? 1 : 0;
        std::vector<int32_t> meta((size_t)(3 * S));
        for (int s = 0; s < S; ++s) {
            meta[(size_t)s] = anchor_toks[s];
            meta[(size_t)(S + s)] = anchor_pos[s];
            meta[(size_t)(2 * S + s)] = slots[s];
        }
        impl_->comm.ctrl.broadcast_cmd(cmd, meta.data(), 3 * S);
    }

    int32_t blk_toks[32];
    int32_t flat_pos[32];
    int32_t mt_init[48] = {};
    for (int s = 0; s < S; ++s) {
        mt_init[s * (L + 1)] = anchor_toks[s];
        for (int i = 0; i < L; ++i) {
            blk_toks[s * L + i] = (i == 0) ? anchor_toks[s] : ds.mask_token_id;
            flat_pos[s * L + i] = anchor_pos[s] + i;
        }
    }
    bool local_embed = (tp_size <= 1) || impl_->workers_local_embed;
    if (local_embed || tp_rank == 0) {
        impl_->embed_tokens_to_gpu(gguf, cfg.vocab_size, D, blk_toks, total);
    }
    if (!local_embed && ds.tp_sharded && tp_size > 1) {
        impl_->bcast_f32_fast(impl_->b_hidden, (size_t)total * D);
    }
    std::memcpy(impl_->h_batch_slots_pin, slots, (size_t)S * sizeof(int32_t));
    std::memcpy(impl_->h_batch_slots_pin + 16, anchor_pos, (size_t)S * sizeof(int32_t));
    std::memcpy(impl_->h_batch_pos_pin, flat_pos, (size_t)total * sizeof(int32_t));
    std::memcpy(impl_->h_markov_pin, mt_init, (size_t)(S * (L + 1)) * sizeof(int32_t));
    cudaMemcpyAsync(impl_->b_batch_slots, impl_->h_batch_slots_pin, (size_t)(16 + S) * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(impl_->b_batch_pos, impl_->h_batch_pos_pin, (size_t)total * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(ds.b_markov_toks, impl_->h_markov_pin, (size_t)(S * (L + 1)) * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);

    float attn_scale = 1.0f / std::sqrt((float)ds.head_dim);
    uint32_t V = (uint32_t)cfg.vocab_size;
    const uint16_t* w1 = reinterpret_cast<const uint16_t*>(ds.markov_w1.ptr);
    const uint16_t* w2 = reinterpret_cast<const uint16_t*>(ds.markov_w2.ptr);

    auto emit_body = [&]() {
        uint16_t* sa = impl_->b_streams_a;
        uint16_t* sb = impl_->b_streams_b;
        float* pre_attn = impl_->b_hc_pre_a;
        float* pre_ffn = impl_->b_hc_pre_b;
        cuda_gguf::launch_mhc_expand(impl_->b_hidden, sa, (uint32_t)total, (uint32_t)D, hc, impl_->stream);
        bool have_inv_rms = false;
        for (int il = 0; il < ds.num_layers; ++il) {
            const auto& dl = ds.layers[(size_t)il];
            impl_->encode_hc_mixes(sa, dl.hc_attn_fn, dl.hc_attn_scale, dl.hc_attn_base,
                                   pre_attn, impl_->b_hc_post, impl_->b_hc_comb,
                                   (uint32_t)total, (uint32_t)D, hc, (uint32_t)ds.hc_sinkhorn_iters, ds.rms_norm_eps, ds.hc_eps,
                                   have_inv_rms);
            have_inv_rms = false;
            if (total >= 2 && dl.wq_a.is_exl3() && dl.wkv.is_exl3() &&
                dl.wq_a.cols == (uint32_t)D && dl.wkv.cols == (uint32_t)D &&
                dl.wq_a.exl3_n_major == dl.wkv.exl3_n_major && (((uint32_t)D) & 127u) == 0u) {
                uint16_t* xh_a = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
                uint16_t* xh_b = xh_a + (size_t)total * D;
                if (il > 0) {
                    cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                        sa, pre_ffn, dl.attn_norm, dl.wq_a.exl3_suh, dl.wkv.exl3_suh,
                        xh_a, xh_b, nullptr, (uint32_t)total, (uint32_t)D, hc, ds.rms_norm_eps, impl_->stream);
                } else {
                    cuda_exl3::launch_rmsnorm_hadamard128_pre_dual_f16(
                        impl_->b_hidden, dl.attn_norm, dl.wq_a.exl3_suh, dl.wkv.exl3_suh,
                        xh_a, xh_b, nullptr, (uint32_t)total, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
                }
                cuda_exl3::launch_exl3_dual_dense_from_xh_f16(
                    xh_a, xh_b,
                    dl.wq_a.ptr, dl.wq_a.exl3_svh, dl.wq_a.exl3_bits, dl.wq_a.rows,
                    dl.wkv.ptr, dl.wkv.exl3_svh, dl.wkv.exl3_bits, dl.wkv.rows,
                    impl_->b_qr, impl_->b_kv, (uint32_t)total, (uint32_t)D, impl_->stream, dl.wq_a.exl3_n_major);
            } else {
                if (il > 0) {
                    cuda_gguf::launch_hc_pre(sa, pre_ffn, impl_->b_hidden, (uint32_t)total, (uint32_t)D, hc, impl_->stream);
                }
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, dl.attn_norm, impl_->b_norm, (uint32_t)total, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
                impl_->run_dual_linear(dl.wq_a, dl.wkv, impl_->b_norm, impl_->b_qr, impl_->b_kv, (uint32_t)total);
            }
            if (total >= 2 && dl.wq_b.is_exl3() && dl.wq_b.cols == (uint32_t)ds.q_lora_rank &&
                (((uint32_t)ds.q_lora_rank) & 127u) == 0u) {
                uint16_t* xh_q = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
                cuda_exl3::launch_rmsnorm_hadamard128_pre_f16(
                    impl_->b_qr, dl.attn_q_a_norm, dl.wq_b.exl3_suh, xh_q, nullptr,
                    (uint32_t)total, (uint32_t)ds.q_lora_rank, ds.rms_norm_eps, impl_->stream);
                cuda_exl3::launch_exl3_gemv_from_xh_f16(
                    xh_q, dl.wq_b.ptr, dl.wq_b.exl3_svh, impl_->b_q,
                    (uint32_t)total, dl.wq_b.rows, dl.wq_b.cols, dl.wq_b.exl3_bits, impl_->stream, dl.wq_b.exl3_n_major);
            } else {
                cuda_gguf::launch_rmsnorm(impl_->b_qr, dl.attn_q_a_norm, impl_->b_qr_norm, (uint32_t)total, (uint32_t)ds.q_lora_rank, ds.rms_norm_eps, impl_->stream);
                impl_->run_linear(dl.wq_b, impl_->b_qr_norm, impl_->b_q, (uint32_t)total);
            }
            cuda_gguf::launch_rmsnorm(impl_->b_kv, dl.attn_kv_norm, impl_->b_kv_norm, (uint32_t)total, (uint32_t)ds.head_dim, ds.rms_norm_eps, impl_->stream);
            if (n_rot >= 2u) {
                cuda_gguf::launch_rope_partial_batched(impl_->b_q, impl_->b_batch_pos, (uint32_t)total,
                                                       ds_heads, (uint32_t)ds.head_dim, n_nope, n_rot, 0u, ds.rope_freq_base, impl_->stream);
                cuda_gguf::launch_rope_partial_batched(impl_->b_kv_norm, impl_->b_batch_pos, (uint32_t)total,
                                                       1u, (uint32_t)ds.head_dim, n_nope, n_rot, 0u, ds.rope_freq_base, impl_->stream);
            }
            cuda_gguf::launch_dspark_mqa_sink_attn_batched(impl_->b_q, ds.kv_rings[(size_t)il], impl_->b_kv_norm,
                                                           dl.attn_sinks, impl_->b_attn_out, impl_->b_batch_slots,
                                                           impl_->b_batch_slots + 16, (uint32_t)S, (uint32_t)L,
                                                           ds_heads, (uint32_t)ds.head_dim,
                                                           (uint32_t)ds.n_swa, attn_scale, impl_->stream);
            if (n_rot >= 2u) {
                cuda_gguf::launch_rope_partial_batched(impl_->b_attn_out, impl_->b_batch_pos, (uint32_t)total,
                                                       ds_heads, (uint32_t)ds.head_dim, n_nope, n_rot, 1u, ds.rope_freq_base, impl_->stream);
            }
            impl_->run_grouped_linear(dl.wo_a, impl_->b_attn_out, impl_->b_oa, (uint32_t)total);
            if (ds.tp_sharded) {
                impl_->run_wo_b_allreduce_hc_post(dl, impl_->b_oa, sa, sb, impl_->b_flat_norm, (uint32_t)total, (uint32_t)D, hc, ds.rms_norm_eps);
            } else {
                impl_->run_linear(dl.wo_b, impl_->b_oa, impl_->b_sub_out, (uint32_t)total);
                cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(impl_->b_sub_out, sa, impl_->b_hc_post, impl_->b_hc_comb,
                                                          sb, impl_->b_flat_norm, (uint32_t)total, (uint32_t)D, hc, ds.rms_norm_eps, impl_->stream);
            }
            std::swap(sa, sb);

            impl_->encode_hc_mixes(sa, dl.hc_ffn_fn, dl.hc_ffn_scale, dl.hc_ffn_base,
                                   pre_ffn, impl_->b_hc_post, impl_->b_hc_comb,
                                   (uint32_t)total, (uint32_t)D, hc, (uint32_t)ds.hc_sinkhorn_iters, ds.rms_norm_eps, ds.hc_eps,
                                   true);

            cuda_exl3::Exl3FoldedShexp ds_folded_shexp{};
            bool fold_ds_shexp = impl_->try_make_folded_shexp(dl, (uint32_t)total, (uint32_t)ds.top_k, ds.swiglu_clamp_shexp, ds_folded_shexp);
            bool overlap_ds_shexp = !fold_ds_shexp && impl_->can_overlap_shexp(dl, (uint32_t)total, (uint32_t)ds.top_k) &&
                                    dl.ffn_gate_shexp.rows <= impl_->shexp_inter_cap;
            if (fold_ds_shexp) {
                cuda_gguf::launch_hc_pre(sa, pre_attn, impl_->b_hidden, (uint32_t)total, (uint32_t)D, hc, impl_->stream);
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, dl.ffn_norm, impl_->b_norm, (uint32_t)total, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
                cudaMemsetAsync(impl_->b_sub_out, 0, (size_t)total * D * sizeof(float), impl_->stream);
            } else if (overlap_ds_shexp && total >= 2 && dl.ffn_gate_shexp.cols == (uint32_t)D && (((uint32_t)D) & 127u) == 0u) {
                uint16_t* xh_g = reinterpret_cast<uint16_t*>(impl_->b_shexp_xh);
                uint16_t* xh_u = xh_g + (size_t)total * D;
                cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                    sa, pre_attn, dl.ffn_norm, dl.ffn_gate_shexp.exl3_suh, dl.ffn_up_shexp.exl3_suh,
                    xh_g, xh_u, impl_->b_norm, (uint32_t)total, (uint32_t)D, hc, ds.rms_norm_eps, impl_->stream);
                impl_->launch_shexp_side_stream_from_xh_f16(dl, (uint32_t)total, ds.swiglu_clamp_shexp);
            } else {
                cuda_gguf::launch_hc_pre(sa, pre_attn, impl_->b_hidden, (uint32_t)total, (uint32_t)D, hc, impl_->stream);
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, dl.ffn_norm, impl_->b_norm, (uint32_t)total, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
                if (overlap_ds_shexp) {
                    impl_->launch_shexp_side_stream(dl, (uint32_t)total, ds.swiglu_clamp_shexp);
                } else {
                    impl_->run_gate_up_swiglu(dl.ffn_gate_shexp, dl.ffn_up_shexp, impl_->b_norm, impl_->b_ffn_act,
                                              (uint32_t)total, ds.swiglu_clamp_shexp);
                    impl_->run_linear(dl.ffn_down_shexp, impl_->b_ffn_act, impl_->b_sub_out, (uint32_t)total);
                }
            }

            impl_->run_linear(dl.router, impl_->b_norm, impl_->b_router_logits, (uint32_t)total);
            bool fused_ds_router = (total <= 32 && ds.top_k > 0 && ds.top_k <= 16 && ds.n_experts <= 512 &&
                                    dl.ffn_gate_exps.is_exl3() && dl.ffn_up_exps.is_exl3() &&
                                    dl.ffn_gate_exps.exl3_bits == dl.ffn_up_exps.exl3_bits);
            if (fused_ds_router) {
                cuda_exl3::launch_exl3_router_topk_group_slots(
                    impl_->b_router_logits, dl.router_bias, impl_->b_topk_ids, impl_->b_topk_w,
                    (uint32_t)total, (uint32_t)ds.n_experts, (uint32_t)ds.top_k, 1u, ds.route_scale,
                    0u, (uint32_t)ds.n_experts, impl_->stream);
            } else {
                cuda_gguf::launch_router_sqrtsoftplus_topk(impl_->b_router_logits, dl.router_bias, impl_->b_topk_ids, impl_->b_topk_w,
                                                           (uint32_t)total, (uint32_t)ds.n_experts, (uint32_t)ds.top_k, 1u, ds.route_scale, impl_->stream);
            }
            if (dl.ffn_gate_exps.is_exl3()) {
                const uint16_t* down_suh_fused =
                    (dl.ffn_down_exps.is_exl3() && dl.ffn_down_exps.exl3_suh != nullptr &&
                     dl.ffn_down_exps.cols == dl.ffn_gate_exps.rows)
                        ? dl.ffn_down_exps.exl3_suh
                        : nullptr;
                bool act_is_f16_xh = false;
                cuda_exl3::launch_exl3_moe_gate_up_swiglu(
                    impl_->b_norm,
                    dl.ffn_gate_exps.ptr, dl.ffn_gate_exps.exl3_suh, dl.ffn_gate_exps.exl3_svh,
                    dl.ffn_gate_exps.exl3_bits, dl.ffn_gate_exps.group_stride_bytes,
                    dl.ffn_up_exps.ptr, dl.ffn_up_exps.exl3_suh, dl.ffn_up_exps.exl3_svh,
                    dl.ffn_up_exps.exl3_bits, dl.ffn_up_exps.group_stride_bytes,
                    impl_->b_topk_ids, impl_->b_exl3_xh, impl_->b_ffn_act,
                    (uint32_t)total, (uint32_t)ds.top_k, dl.ffn_gate_exps.rows, dl.ffn_gate_exps.cols,
                    0u, (uint32_t)ds.n_experts, ds.swiglu_clamp_exp, impl_->stream,
                    impl_->b_ffn_gate, impl_->b_ffn_up, down_suh_fused, &act_is_f16_xh, fused_ds_router,
                    false, fold_ds_shexp ? &ds_folded_shexp : nullptr);
                if (overlap_ds_shexp) cudaStreamWaitEvent(impl_->stream, impl_->ev_shexp_done, 0);
                cuda_exl3::launch_exl3_moe_down_accum(
                    impl_->b_ffn_act,
                    dl.ffn_down_exps.ptr, dl.ffn_down_exps.exl3_suh, dl.ffn_down_exps.exl3_svh,
                    dl.ffn_down_exps.exl3_bits, dl.ffn_down_exps.group_stride_bytes,
                    impl_->b_topk_ids, impl_->b_topk_w, impl_->b_exl3_xh, impl_->b_sub_out,
                    (uint32_t)total, (uint32_t)ds.top_k, dl.ffn_down_exps.rows, dl.ffn_down_exps.cols,
                    0u, (uint32_t)ds.n_experts, impl_->stream,
                    dl.ffn_gate_exps.exl3_bits == dl.ffn_up_exps.exl3_bits, act_is_f16_xh,
                    fold_ds_shexp ? &ds_folded_shexp : nullptr);
            } else {
                cuda_gguf::launch_moe_gate_up_swiglu(dl.ffn_gate_exps.type, impl_->b_norm, dl.ffn_gate_exps.ptr, dl.ffn_up_exps.ptr,
                                                     impl_->b_topk_ids, impl_->b_ffn_act, (uint32_t)total, dl.ffn_gate_exps.rows,
                                                     dl.ffn_gate_exps.cols, (uint32_t)ds.top_k, dl.ffn_gate_exps.group_stride_bytes,
                                                     ds.swiglu_clamp_exp, impl_->stream, 0u, (uint32_t)ds.n_experts);
                cuda_gguf::launch_moe_down_accum(dl.ffn_down_exps.type, impl_->b_ffn_act, dl.ffn_down_exps.ptr,
                                                 impl_->b_topk_ids, impl_->b_topk_w, impl_->b_sub_out,
                                                 (uint32_t)total, dl.ffn_down_exps.rows, dl.ffn_down_exps.cols,
                                                 (uint32_t)ds.top_k, dl.ffn_down_exps.group_stride_bytes, impl_->stream, 0u, (uint32_t)ds.n_experts);
            }
            bool fuse_next = (il + 1 < ds.num_layers);
            impl_->allreduce_sub_out_hc_post(ds.tp_sharded, sa, sb, fuse_next ? impl_->b_flat_norm : nullptr,
                                             (uint32_t)total, (uint32_t)D, hc, ds.rms_norm_eps);
            have_inv_rms = fuse_next;
            std::swap(sa, sb);
        }
        cuda_gguf::launch_hc_pre(sa, pre_ffn, impl_->b_hidden, (uint32_t)total, (uint32_t)D, hc, impl_->stream);
        cuda_gguf::launch_rmsnorm(impl_->b_hidden, ds.output_norm, impl_->b_norm, (uint32_t)total, (uint32_t)D, ds.rms_norm_eps, impl_->stream);
        if (!impl_->lm_head_tp && (tp_size <= 1 || tp_rank == 0)) {
            impl_->run_linear(impl_->lm_head, impl_->b_norm, impl_->b_batch_logits, (uint32_t)total);
            for (int s = 0; s < S; ++s) {
                int mt_off = s * (L + 1);
                for (int i = 0; i < L; ++i) {
                    cuda_gguf::launch_markov_bias_add_bf16(impl_->b_batch_logits + (size_t)(s * L + i) * V, w1, w2,
                                                           ds.b_markov_toks + mt_off + i, ds.b_markov_logits, V,
                                                           (uint32_t)ds.markov_rank, impl_->stream);
                    cuda_gguf::launch_argmax(ds.b_markov_logits, ds.b_markov_toks + mt_off + i + 1, V, impl_->stream);
                }
            }
        }
    };

    bool launched = false;
    uint32_t gkey = (uint32_t)S * 16u + (uint32_t)L;
    if (!impl_->graphs_disabled) {
        if (!impl_->draft_batch_graph_warmed[gkey]) {
            impl_->draft_batch_graph_warmed[gkey] = true;
        } else {
            auto git = impl_->draft_batch_graphs.find(gkey);
            if (git == impl_->draft_batch_graphs.end() &&
                impl_->can_capture_dynamic_batch_graph(impl_->draft_batch_graphs.size(), tp_rank, ds.tp_sharded ? tp_size : 1)) {
                cuda_check(cudaStreamSynchronize(impl_->stream), "draft_batch_graph_pre_sync");
                cudaGraph_t graph = nullptr;
                cudaError_t ce = cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeRelaxed);
                if (ce == cudaSuccess) {
                    emit_body();
                    ce = cudaStreamEndCapture(impl_->stream, &graph);
                }
                if (ce == cudaSuccess && graph) {
                    cudaGraphExec_t exec = nullptr;
                    ce = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                    if (ce == cudaSuccess && exec) {
                        impl_->draft_batch_graphs[gkey] = exec;
                        git = impl_->draft_batch_graphs.find(gkey);
                        fprintf(stderr, "[cuda-graph] captured draft_batch S=%d L=%d\n", S, L);
                    } else {
                        if (exec) cudaGraphExecDestroy(exec);
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                }
            }
            if (git != impl_->draft_batch_graphs.end()) {
                if (ds.tp_sharded) impl_->check_rdma_ok();
                cuda_check(cudaGraphLaunch(git->second, impl_->stream), "draft_batch_graph_launch");
                launched = true;
            }
        }
    }
    if (!launched) {
        emit_body();
    }
    if (impl_->dspark_sampled_logits_only) {
        if (impl_->lm_head_tp && ds.markov_tp) {
            if (!ds.tp_sharded && tp_size > 1 && tp_rank == 0) {
                DsTpStepCmd cmd{};
                cmd.op = DsTpOp::LmHead;
                cmd.T = total;
                cmd.slot_id = 4;
                impl_->comm.ctrl.broadcast_cmd(cmd);
                impl_->bcast_f32_fast(impl_->b_norm, (size_t)total * D);
            }
            impl_->run_draft_lm_head_local((uint32_t)total, (uint32_t)D);
            if (tp_size > 1 && tp_rank > 0) {
                cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_draft_batch_sampled_worker_sync");
                impl_->check_rdma_ok();
            }
            return;
        }
        if (tp_size > 1 && tp_rank > 0) {
            cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_draft_batch_sampled_worker_sync");
            impl_->check_rdma_ok();
            return;
        }
        if (impl_->lm_head_tp) {
            impl_->run_lm_head_full_tp((uint32_t)total, (uint32_t)D, impl_->b_batch_logits);
        }
        return;
    }
    if (impl_->lm_head_tp) {
        if (ds.markov_tp) {
            impl_->run_dspark_markov_tp(S, L, (uint32_t)D, V, anchor_toks, ds.tp_sharded);
        } else if (tp_size <= 1 || tp_rank == 0) {
            impl_->run_lm_head_full_tp((uint32_t)total, (uint32_t)D, impl_->b_batch_logits);
            for (int s = 0; s < S; ++s) {
                int mt_off = s * (L + 1);
                for (int i = 0; i < L; ++i) {
                    cuda_gguf::launch_markov_bias_add_bf16(impl_->b_batch_logits + (size_t)(s * L + i) * V, w1, w2,
                                                           ds.b_markov_toks + mt_off + i, ds.b_markov_logits, V,
                                                           (uint32_t)ds.markov_rank, impl_->stream);
                    cuda_gguf::launch_argmax(ds.b_markov_logits, ds.b_markov_toks + mt_off + i + 1, V, impl_->stream);
                }
            }
        }
    }
    if (tp_size > 1 && tp_rank > 0) {
        cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_draft_batch_worker_sync");
        impl_->check_rdma_ok();
        return;
    }
    if (h_out_probs != nullptr) {
        if (ds.conf_w != nullptr && ds.b_conf_probs != nullptr) {
            cuda_gguf::launch_dspark_confidence_f16(
                impl_->b_hidden, w1, ds.conf_w, ds.b_markov_toks, ds.b_conf_probs,
                (uint32_t)S, (uint32_t)L, (uint32_t)D, (uint32_t)ds.markov_rank, V, impl_->stream);
            cuda_check(cudaMemcpyAsync(h_out_probs, ds.b_conf_probs, (size_t)total * sizeof(float),
                                       cudaMemcpyDeviceToHost, impl_->stream), "copy_dspark_conf");
        } else {
            for (int i = 0; i < total; ++i) h_out_probs[i] = 0.5f;
        }
    }
    int32_t mt_out[48];
    cuda_check(cudaMemcpyAsync(mt_out, ds.b_markov_toks, (size_t)(S * (L + 1)) * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_dspark_batch");
    cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_batch_sync");
    for (int s = 0; s < S; ++s) {
        for (int i = 0; i < L; ++i) {
            h_out_drafts[s * L + i] = mt_out[s * (L + 1) + i + 1];
        }
    }
}

void DeepSeekV41Model::draft_tokens_sampled(
    int32_t anchor_tok, int anchor_pos, int num_draft,
    float temp, float top_p, std::mt19937& rng,
    int32_t* h_out_drafts, DraftTokenDist* h_out_q,
    float* h_out_probs, int slot_id, int top_k) {
    if (!impl_->dspark.loaded || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    int B = std::clamp(num_draft, 1, impl_->dspark.block_size);
    if (temp <= 0.0f) {
        draft_tokens_with_conf(anchor_tok, anchor_pos, B, h_out_drafts, h_out_probs, slot_id);
        if (h_out_q) {
            for (int i = 0; i < B; ++i) {
                h_out_q[i].count = 1;
                h_out_q[i].probs[0] = 1.0f;
                h_out_q[i].ids[0] = h_out_drafts[i];
                h_out_q[i].pre_conf = h_out_probs ? h_out_probs[i] : 0.5f;
            }
        }
        return;
    }
    auto& ds = impl_->dspark;
    uint32_t V = (uint32_t)cfg.vocab_size;
    size_t D = (size_t)ds.hidden_size;
    const uint16_t* w1 = reinterpret_cast<const uint16_t*>(ds.markov_w1.ptr);
    const uint16_t* w2 = reinterpret_cast<const uint16_t*>(ds.markov_w2.ptr);

    {
        impl_->dspark_sampled_logits_only = true;
        struct DsFlagReset { Impl* im; ~DsFlagReset() { im->dspark_sampled_logits_only = false; } } rg{impl_.get()};
        draft_tokens_with_conf(anchor_tok, anchor_pos, B, nullptr, nullptr, slot_id);
    }
    if (tp_size > 1 && tp_rank > 0) return;

    impl_->h_markov_pin[0] = anchor_tok;
    cudaMemcpyAsync(ds.b_markov_toks, impl_->h_markov_pin, sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);

    SampledVerifyExtractArgs sargs{};
    fill_verify_row_args(sargs, 0, 0, nullptr, temp, top_p, nullptr, top_k);
    std::vector<std::pair<double, int32_t>> q_dist;
    q_dist.reserve(256);
    const bool sharded_markov = (impl_->lm_head_tp && ds.markov_tp);
    int32_t prev_tok = anchor_tok;
    int32_t sampled_seq[16] = {};
    sampled_seq[0] = anchor_tok;

    for (int i = 0; i < B; ++i) {
        if (sharded_markov) {
            int n_shards = impl_->extract_markov_sampled_shards_tp(1, B, i, &prev_tok, cfg.vocab_size, sargs);
            std::vector<SampledRowSummary> rsums((size_t)n_shards);
            std::vector<const SampledCand*> rcands((size_t)n_shards);
            for (int sh = 0; sh < n_shards; ++sh) {
                rsums[(size_t)sh] = impl_->h_sampled_sums_pin[sh];
                rcands[(size_t)sh] = impl_->h_sampled_cands_pin + (size_t)sh * (size_t)kSampledVerifyMaxCand;
            }
            if (!build_filtered_distribution_from_shards(
                    rsums.data(), rcands.data(), n_shards, cfg.vocab_size, temp, top_p, q_dist, top_k)) {
                impl_->gather_markov_biased_logits_tp(1, ds.b_logits_blk);
                impl_->h_sampled_logits_fallback.resize((size_t)cfg.vocab_size);
                cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data(), ds.b_logits_blk,
                                      (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost),
                           "copy_draft_sampled_tp_fallback");
                q_dist = build_filtered_distribution(
                    impl_->h_sampled_logits_fallback.data(), cfg.vocab_size, temp, top_p, 0.0f, -1, 0.0f, top_k);
            }
        } else {
            cuda_gguf::launch_markov_bias_add_bf16(
                ds.b_logits_blk + (size_t)i * V, w1, w2,
                ds.b_markov_toks + i, ds.b_markov_logits, V, (uint32_t)ds.markov_rank, impl_->stream);
            launch_sampled_verify_extract(
                ds.b_markov_logits, impl_->d_sampled_sums, impl_->d_sampled_cands,
                1, 0, cfg.vocab_size, 0, cfg.vocab_size, 0.0f, sargs, impl_->stream);
            cuda_check(cudaMemcpyAsync(impl_->h_sampled_sums_pin, impl_->d_sampled_sums,
                                       sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, impl_->stream),
                       "copy_draft_sampled_sum");
            cuda_check(cudaMemcpyAsync(impl_->h_sampled_cands_pin, impl_->d_sampled_cands,
                                       (size_t)kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, impl_->stream),
                       "copy_draft_sampled_cands");
            cuda_check(cudaStreamSynchronize(impl_->stream), "draft_sampled_step_sync");

            const SampledCand* cands_ptr = impl_->h_sampled_cands_pin;
            if (!build_filtered_distribution_from_shards(
                    impl_->h_sampled_sums_pin, &cands_ptr, 1, cfg.vocab_size, temp, top_p, q_dist, top_k)) {
                impl_->h_sampled_logits_fallback.resize((size_t)cfg.vocab_size);
                cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data(), ds.b_markov_logits,
                                      (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost),
                           "copy_draft_sampled_fallback");
                q_dist = build_filtered_distribution(
                    impl_->h_sampled_logits_fallback.data(), cfg.vocab_size, temp, top_p, 0.0f, -1, 0.0f, top_k);
            }
        }
        int32_t tok = sample_draft_token_and_dist(q_dist, rng, h_out_q ? (h_out_q + i) : nullptr, 0.5f);
        h_out_drafts[i] = tok;
        prev_tok = tok;
        if (i + 1 < 16) sampled_seq[i + 1] = tok;
        if (!sharded_markov) {
            impl_->h_markov_pin[i + 1] = tok;
            cudaMemcpyAsync(ds.b_markov_toks + i + 1, impl_->h_markov_pin + i + 1, sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream);
        }
    }
    if (sharded_markov && h_out_probs != nullptr) {
        for (int i = 0; i <= B && i < 16; ++i) impl_->h_markov_pin[i] = sampled_seq[i];
        cudaMemcpyAsync(ds.b_markov_toks, impl_->h_markov_pin, (size_t)(B + 1) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, impl_->stream);
    }

    if (h_out_probs != nullptr) {
        if (ds.conf_w != nullptr && ds.b_conf_probs != nullptr) {
            cuda_gguf::launch_dspark_confidence_f16(
                impl_->b_hidden, w1, ds.conf_w, ds.b_markov_toks, ds.b_conf_probs,
                1u, (uint32_t)B, (uint32_t)D, (uint32_t)ds.markov_rank, V, impl_->stream);
            cuda_check(cudaMemcpyAsync(h_out_probs, ds.b_conf_probs, (size_t)B * sizeof(float),
                                       cudaMemcpyDeviceToHost, impl_->stream), "copy_dspark_sampled_conf");
            cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_sampled_conf_sync");
        } else {
            for (int i = 0; i < B; ++i) h_out_probs[i] = 0.5f;
        }
        if (h_out_q) {
            for (int i = 0; i < B; ++i) h_out_q[i].pre_conf = h_out_probs[i];
        }
    } else {
        cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_sampled_done_sync");
    }
}

void DeepSeekV41Model::draft_tokens_batch_sampled(
    const int32_t* anchor_toks, const int32_t* anchor_pos,
    const int32_t* slots, int S, int num_draft,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    int32_t* h_out_drafts, DraftTokenDist* h_out_q,
    float* h_out_probs, const int* top_ks) {
    if (!impl_->dspark.loaded || S <= 0 || num_draft <= 0) return;
    if (S == 1) {
        draft_tokens_sampled(
            anchor_toks[0], anchor_pos[0], num_draft,
            temps ? temps[0] : 0.0f, top_ps ? top_ps[0] : 1.0f, *rngs[0],
            h_out_drafts, h_out_q, h_out_probs, slots[0], top_ks ? top_ks[0] : 0);
        return;
    }
    auto& ds = impl_->dspark;
    int L = std::clamp(num_draft, 1, ds.block_size);
    int total = S * L;
    if (S > 8 || total > 32 || total > max_batch_tokens || L != num_draft || (S * (L + 1)) > 48) {
        for (int s = 0; s < S; ++s) {
            draft_tokens_sampled(
                anchor_toks[s], anchor_pos[s], num_draft,
                temps ? temps[s] : 0.0f, top_ps ? top_ps[s] : 1.0f, *rngs[s],
                h_out_drafts + s * num_draft,
                h_out_q ? (h_out_q + s * num_draft) : nullptr,
                h_out_probs ? (h_out_probs + s * num_draft) : nullptr,
                slots[s], top_ks ? top_ks[s] : 0);
        }
        return;
    }
    uint32_t V = (uint32_t)cfg.vocab_size;
    size_t D = (size_t)ds.hidden_size;
    const uint16_t* w1 = reinterpret_cast<const uint16_t*>(ds.markov_w1.ptr);
    const uint16_t* w2 = reinterpret_cast<const uint16_t*>(ds.markov_w2.ptr);

    {
        impl_->dspark_sampled_logits_only = true;
        struct DsFlagReset { Impl* im; ~DsFlagReset() { im->dspark_sampled_logits_only = false; } } rg{impl_.get()};
        draft_tokens_batch_with_conf(anchor_toks, anchor_pos, slots, S, L, nullptr, nullptr);
    }
    if (tp_size > 1 && tp_rank > 0) return;

    int n_mt = S * (L + 1);
    for (int i = 0; i < n_mt; ++i) impl_->h_markov_pin[i] = 0;
    for (int s = 0; s < S; ++s) impl_->h_markov_pin[s * (L + 1)] = anchor_toks[s];
    cudaMemcpyAsync(ds.b_markov_toks, impl_->h_markov_pin, (size_t)n_mt * sizeof(int32_t),
                    cudaMemcpyHostToDevice, impl_->stream);

    SampledVerifyExtractArgs sargs{};
    for (int s = 0; s < S; ++s) {
        float t = temps ? temps[s] : 0.0f;
        float p = top_ps ? top_ps[s] : 1.0f;
        int k = top_ks ? top_ks[s] : 0;
        fill_verify_row_args(sargs, s, 0, nullptr, t, p, nullptr, k);
    }

    std::vector<std::pair<double, int32_t>> q_dist;
    q_dist.reserve(256);
    const bool sharded_markov = (impl_->lm_head_tp && ds.markov_tp);
    int32_t prev_toks[8] = {};
    int32_t sampled_mt[64] = {};
    for (int s = 0; s < S; ++s) {
        prev_toks[s] = anchor_toks[s];
        sampled_mt[s * (L + 1)] = anchor_toks[s];
    }

    for (int i = 0; i < L; ++i) {
        if (sharded_markov) {
            int n_shards = impl_->extract_markov_sampled_shards_tp(S, L, i, prev_toks, cfg.vocab_size, sargs);
            bool need_gather = false;
            bool ok_s[8] = {};
            std::vector<std::pair<double, int32_t>> q_dists_s[8];
            std::vector<SampledRowSummary> rsums((size_t)n_shards);
            std::vector<const SampledCand*> rcands((size_t)n_shards);
            for (int s = 0; s < S; ++s) {
                float t = temps ? temps[s] : 0.0f;
                float p = top_ps ? top_ps[s] : 1.0f;
                int k = top_ks ? top_ks[s] : 0;
                for (int sh = 0; sh < n_shards; ++sh) {
                    int idx = sh * S + s;
                    rsums[(size_t)sh] = impl_->h_sampled_sums_pin[idx];
                    rcands[(size_t)sh] = impl_->h_sampled_cands_pin + (size_t)idx * (size_t)kSampledVerifyMaxCand;
                }
                ok_s[s] = build_filtered_distribution_from_shards(
                    rsums.data(), rcands.data(), n_shards, cfg.vocab_size, t, p, q_dists_s[s], k);
                if (!ok_s[s]) need_gather = true;
            }
            if (need_gather) {
                impl_->gather_markov_biased_logits_tp(S, ds.b_logits_blk);
                impl_->h_sampled_logits_fallback.resize((size_t)S * (size_t)cfg.vocab_size);
                cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data(), ds.b_logits_blk,
                                      (size_t)S * (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost),
                           "copy_batch_draft_sampled_tp_fallback");
                for (int s = 0; s < S; ++s) {
                    if (ok_s[s]) continue;
                    float t = temps ? temps[s] : 0.0f;
                    float p = top_ps ? top_ps[s] : 1.0f;
                    int k = top_ks ? top_ks[s] : 0;
                    q_dists_s[s] = build_filtered_distribution(
                        impl_->h_sampled_logits_fallback.data() + (size_t)s * (size_t)cfg.vocab_size,
                        cfg.vocab_size, t, p, 0.0f, -1, 0.0f, k);
                }
            }
            for (int s = 0; s < S; ++s) {
                DraftTokenDist* q_dst = h_out_q ? (h_out_q + s * L + i) : nullptr;
                int32_t tok = sample_draft_token_and_dist(q_dists_s[s], *rngs[s], q_dst, 0.5f);
                h_out_drafts[s * L + i] = tok;
                prev_toks[s] = tok;
                sampled_mt[s * (L + 1) + i + 1] = tok;
            }
        } else {
            for (int s = 0; s < S; ++s) {
                int mt_off = s * (L + 1);
                cuda_gguf::launch_markov_bias_add_bf16(
                    impl_->b_batch_logits + (size_t)(s * L + i) * V, w1, w2,
                    ds.b_markov_toks + mt_off + i, ds.b_logits_blk + (size_t)s * V, V,
                    (uint32_t)ds.markov_rank, impl_->stream);
            }
            launch_sampled_verify_extract(
                ds.b_logits_blk, impl_->d_sampled_sums, impl_->d_sampled_cands,
                S, 0, cfg.vocab_size, 0, cfg.vocab_size, 0.0f, sargs, impl_->stream);
            cuda_check(cudaMemcpyAsync(impl_->h_sampled_sums_pin, impl_->d_sampled_sums,
                                       (size_t)S * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, impl_->stream),
                       "copy_batch_draft_sampled_sums");
            cuda_check(cudaMemcpyAsync(impl_->h_sampled_cands_pin, impl_->d_sampled_cands,
                                       (size_t)S * (size_t)kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, impl_->stream),
                       "copy_batch_draft_sampled_cands");
            cuda_check(cudaStreamSynchronize(impl_->stream), "batch_draft_sampled_step_sync");

            for (int s = 0; s < S; ++s) {
                float t = temps ? temps[s] : 0.0f;
                float p = top_ps ? top_ps[s] : 1.0f;
                int k = top_ks ? top_ks[s] : 0;
                const SampledCand* cands_ptr = impl_->h_sampled_cands_pin + (size_t)s * (size_t)kSampledVerifyMaxCand;
                if (!build_filtered_distribution_from_shards(
                        impl_->h_sampled_sums_pin + s, &cands_ptr, 1, cfg.vocab_size, t, p, q_dist, k)) {
                    impl_->h_sampled_logits_fallback.resize((size_t)cfg.vocab_size);
                    cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data(), ds.b_logits_blk + (size_t)s * V,
                                          (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost),
                               "copy_batch_draft_sampled_fallback");
                    q_dist = build_filtered_distribution(
                        impl_->h_sampled_logits_fallback.data(), cfg.vocab_size, t, p, 0.0f, -1, 0.0f, k);
                }
                DraftTokenDist* q_dst = h_out_q ? (h_out_q + s * L + i) : nullptr;
                int32_t tok = sample_draft_token_and_dist(q_dist, *rngs[s], q_dst, 0.5f);
                h_out_drafts[s * L + i] = tok;
                impl_->h_markov_pin[s * (L + 1) + i + 1] = tok;
            }
            cudaMemcpyAsync(ds.b_markov_toks, impl_->h_markov_pin, (size_t)n_mt * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream);
        }
    }
    if (sharded_markov && h_out_probs != nullptr) {
        for (int i = 0; i < n_mt && i < 64; ++i) impl_->h_markov_pin[i] = sampled_mt[i];
        cudaMemcpyAsync(ds.b_markov_toks, impl_->h_markov_pin, (size_t)n_mt * sizeof(int32_t),
                        cudaMemcpyHostToDevice, impl_->stream);
    }

    if (h_out_probs != nullptr) {
        if (ds.conf_w != nullptr && ds.b_conf_probs != nullptr) {
            cuda_gguf::launch_dspark_confidence_f16(
                impl_->b_hidden, w1, ds.conf_w, ds.b_markov_toks, ds.b_conf_probs,
                (uint32_t)S, (uint32_t)L, (uint32_t)D, (uint32_t)ds.markov_rank, V, impl_->stream);
            cuda_check(cudaMemcpyAsync(h_out_probs, ds.b_conf_probs, (size_t)total * sizeof(float),
                                       cudaMemcpyDeviceToHost, impl_->stream), "copy_dspark_batch_sampled_conf");
            cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_batch_sampled_conf_sync");
        } else {
            for (int i = 0; i < total; ++i) h_out_probs[i] = 0.5f;
        }
        if (h_out_q) {
            for (int i = 0; i < total; ++i) h_out_q[i].pre_conf = h_out_probs[i];
        }
    } else {
        cuda_check(cudaStreamSynchronize(impl_->stream), "dspark_batch_sampled_done_sync");
    }
}

SpecVerifyResult DeepSeekV41Model::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    int slot_id, int top_k) {
    SpecVerifyResult res{};
    if (T <= 0) return res;
    if (T == 1) {
        forward_and_greedy(h_tokens, 1, start_pos, slot_id);
        if (tp_size > 1 && tp_rank > 0) return res;
        SampledVerifyExtractArgs sargs{};
        fill_verify_row_args(sargs, 0, 0, nullptr, temp, top_p, nullptr, top_k);
        launch_sampled_verify_extract(
            impl_->b_logits, impl_->d_sampled_sums, impl_->d_sampled_cands,
            1, 0, cfg.vocab_size, 0, cfg.vocab_size, 0.0f, sargs, impl_->stream);
        cuda_check(cudaMemcpyAsync(impl_->h_sampled_sums_pin, impl_->d_sampled_sums,
                                   sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, impl_->stream),
                   "copy_verify1_sampled_sum");
        cuda_check(cudaMemcpyAsync(impl_->h_sampled_cands_pin, impl_->d_sampled_cands,
                                   (size_t)kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, impl_->stream),
                   "copy_verify1_sampled_cands");
        cuda_check(cudaStreamSynchronize(impl_->stream), "verify1_sampled_sync");
        if (!speculative_verify_from_shards(
                impl_->h_sampled_sums_pin, impl_->h_sampled_cands_pin, 1, 1, 0, 0,
                cfg.vocab_size, nullptr, temp, top_p, rng, res, top_k, nullptr)) {
            impl_->h_sampled_logits_fallback.resize((size_t)cfg.vocab_size);
            cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data(), impl_->b_logits,
                                  (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy_verify1_fallback");
            res = speculative_verify_sequence(
                impl_->h_sampled_logits_fallback.data(), 0, cfg.vocab_size, nullptr, temp, top_p, rng,
                0.0f, nullptr, nullptr, top_k);
        }
        return res;
    }
    if (slot_id == 0 && impl_->dspark.loaded && T <= 8) {
        int32_t dummy_out[8] = {};
        forward_verify_greedy(h_tokens, T, start_pos, dummy_out);
        if (tp_size > 1 && tp_rank > 0) return res;
        SampledVerifyExtractArgs sargs{};
        fill_verify_row_args(sargs, 0, T - 1, h_tokens + 1, temp, top_p, nullptr, top_k);
        int n_shards = impl_->extract_sampled_shards(impl_->dspark.b_logits_blk, T, cfg.vocab_size, sargs);
        if (speculative_verify_from_shards(
                impl_->h_sampled_sums_pin, impl_->h_sampled_cands_pin, n_shards, T, 0, T - 1,
                cfg.vocab_size, h_tokens + 1, temp, top_p, rng, res, top_k, draft_dists)) {
            return res;
        }
        if (impl_->lm_head_tp) {
            impl_->run_lm_head_full_tp((uint32_t)T, (uint32_t)cfg.hidden_size, impl_->dspark.b_logits_blk);
        }
        size_t n_logits = (size_t)T * (size_t)cfg.vocab_size;
        impl_->h_sampled_logits_fallback.resize(n_logits);
        cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data(), impl_->dspark.b_logits_blk,
                              n_logits * sizeof(float), cudaMemcpyDeviceToHost),
                   "copy_verify_sampled_fallback");
        return speculative_verify_sequence(
            impl_->h_sampled_logits_fallback.data(), T - 1, cfg.vocab_size, h_tokens + 1,
            temp, top_p, rng, 0.0f, draft_dists, nullptr, top_k);
    }
    if (T >= 2 && T <= 32 && T <= max_batch_tokens && cfg.head_dim == 512) {
        std::mt19937* rng_ptr = &rng;
        const std::vector<std::vector<std::pair<double, int32_t>>>* dd_ptr = draft_dists;
        forward_batch_verify_sampled(h_tokens, &slot_id, &start_pos, 1, T, &temp, &top_p, &rng_ptr, &dd_ptr, &res, &top_k);
        return res;
    }
    impl_->lm_head_mode = 1;
    struct ResetLmGuard { Impl* im; ~ResetLmGuard() { im->lm_head_mode = 0; } } lmg{impl_.get()};
    forward_and_greedy(h_tokens, T, start_pos, slot_id);
    impl_->lm_head_mode = 0;
    if (tp_size > 1 && tp_rank > 0) return res;
    size_t n_logits = (size_t)T * (size_t)cfg.vocab_size;
    impl_->h_sampled_logits_fallback.resize(n_logits);
    if (impl_->lm_head_tp) {
        for (int off = 0; off < T; off += 32) {
            int n = std::min(32, T - off);
            if (off > 0) {
                cudaMemcpyAsync(impl_->b_norm, impl_->b_norm + (size_t)off * (size_t)cfg.hidden_size,
                                (size_t)n * (size_t)cfg.hidden_size * sizeof(float),
                                cudaMemcpyDeviceToDevice, impl_->stream);
            }
            impl_->run_lm_head_full_tp((uint32_t)n, (uint32_t)cfg.hidden_size, impl_->b_batch_logits);
            cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data() + (size_t)off * (size_t)cfg.vocab_size,
                                  impl_->b_batch_logits, (size_t)n * (size_t)cfg.vocab_size * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copy_verify_seq_tp_fallback");
        }
    } else {
        for (int off = 0; off < T; off += 32) {
            int n = std::min(32, T - off);
            impl_->run_linear(impl_->lm_head, impl_->b_norm + (size_t)off * (size_t)cfg.hidden_size,
                              impl_->b_batch_logits, (uint32_t)n);
            cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data() + (size_t)off * (size_t)cfg.vocab_size,
                                  impl_->b_batch_logits, (size_t)n * (size_t)cfg.vocab_size * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copy_verify_seq_fallback");
        }
    }
    return speculative_verify_sequence(
        impl_->h_sampled_logits_fallback.data(), T - 1, cfg.vocab_size, h_tokens + 1,
        temp, top_p, rng, 0.0f, draft_dists, nullptr, top_k);
}

void DeepSeekV41Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    SpecVerifyResult* h_out_results, const int* top_ks) {
    if (B <= 0 || L <= 0) return;
    if (B == 1 && h_slots[0] == 0 && impl_->dspark.loaded && L <= 8) {
        h_out_results[0] = forward_verify_sampled(
            h_tokens, L, h_positions[0],
            temps ? temps[0] : 0.0f, top_ps ? top_ps[0] : 1.0f, *rngs[0],
            draft_dists ? draft_dists[0] : nullptr, h_slots[0], top_ks ? top_ks[0] : 0);
        return;
    }
    int total = B * L;
    bool can_batch = (total >= 2 && total <= 32 && total <= max_batch_tokens && cfg.head_dim == 512);
    if (can_batch) {
        int32_t flat_slots[32] = {};
        int32_t flat_pos[32] = {};
        int32_t dummy_out[32] = {};
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < L; ++j) {
                flat_slots[b * L + j] = h_slots[b];
                flat_pos[b * L + j] = h_positions[b] + j;
            }
        }
        forward_batch_decode_greedy(h_tokens, flat_slots, flat_pos, total, dummy_out);
        if (tp_size > 1 && tp_rank > 0) return;

        SampledVerifyExtractArgs sargs{};
        for (int b = 0; b < B; ++b) {
            float t = temps ? temps[b] : 0.0f;
            float p = top_ps ? top_ps[b] : 1.0f;
            int k = top_ks ? top_ks[b] : 0;
            fill_verify_row_args(sargs, b * L, L - 1, h_tokens + b * L + 1, t, p, nullptr, k);
        }
        int n_shards = impl_->extract_sampled_shards(impl_->b_batch_logits, total, cfg.vocab_size, sargs);

        bool seq_ok[32] = {};
        bool any_fallback = false;
        for (int b = 0; b < B; ++b) {
            float t = temps ? temps[b] : 0.0f;
            float p = top_ps ? top_ps[b] : 1.0f;
            int k = top_ks ? top_ks[b] : 0;
            seq_ok[b] = speculative_verify_from_shards(
                impl_->h_sampled_sums_pin, impl_->h_sampled_cands_pin, n_shards, total, b * L, L - 1,
                cfg.vocab_size, h_tokens + b * L + 1, t, p, *rngs[b], h_out_results[b],
                k, draft_dists ? draft_dists[b] : nullptr);
            if (!seq_ok[b]) any_fallback = true;
        }
        if (any_fallback) {
            if (impl_->lm_head_tp) {
                impl_->run_lm_head_full_tp((uint32_t)total, (uint32_t)cfg.hidden_size, impl_->b_batch_logits);
            }
            size_t n_logits = (size_t)total * (size_t)cfg.vocab_size;
            impl_->h_sampled_logits_fallback.resize(n_logits);
            cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data(), impl_->b_batch_logits,
                                  n_logits * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy_batch_verify_sampled_fallback");
            for (int b = 0; b < B; ++b) {
                if (seq_ok[b]) continue;
                float t = temps ? temps[b] : 0.0f;
                float p = top_ps ? top_ps[b] : 1.0f;
                int k = top_ks ? top_ks[b] : 0;
                const float* row_logits = impl_->h_sampled_logits_fallback.data() + (size_t)b * (size_t)L * (size_t)cfg.vocab_size;
                h_out_results[b] = speculative_verify_sequence(
                    row_logits, L - 1, cfg.vocab_size, h_tokens + b * L + 1,
                    t, p, *rngs[b], 0.0f, draft_dists ? draft_dists[b] : nullptr, nullptr, k);
            }
        }
        return;
    }
    size_t tap_cap_toks = std::max<size_t>((size_t)max_batch_tokens, 32u);
    if (impl_->dspark.loaded && (size_t)total > tap_cap_toks) {
        throw std::runtime_error("forward_batch_verify_sampled aggregate batch exceeds DSpark tap capacity");
    }
    size_t tap_tok_elems = impl_->dspark.loaded ? (impl_->dspark.target_layers.size() * (size_t)cfg.hidden_size) : 0;
    std::vector<float> saved_taps((size_t)total * tap_tok_elems);
    for (int b = 0; b < B; ++b) {
        h_out_results[b] = forward_verify_sampled(
            h_tokens + b * L, L, h_positions[b],
            temps ? temps[b] : 0.0f, top_ps ? top_ps[b] : 1.0f, *rngs[b],
            draft_dists ? draft_dists[b] : nullptr, h_slots[b], top_ks ? top_ks[b] : 0);
        if (impl_->dspark.loaded && tap_tok_elems > 0 && (tp_size <= 1 || tp_rank == 0)) {
            cuda_check(cudaMemcpy(saved_taps.data() + (size_t)b * (size_t)L * tap_tok_elems,
                                  impl_->dspark.b_taps, (size_t)L * tap_tok_elems * sizeof(float),
                                  cudaMemcpyDeviceToHost), "save_batch_sampled_taps");
        }
    }
    if (impl_->dspark.loaded && tap_tok_elems > 0 && (tp_size <= 1 || tp_rank == 0)) {
        cuda_check(cudaMemcpy(impl_->dspark.b_taps, saved_taps.data(),
                              (size_t)total * tap_tok_elems * sizeof(float),
                              cudaMemcpyHostToDevice), "restore_batch_sampled_taps");
        if (impl_->dspark.tp_sharded && tp_size > 1 && tp_rank == 0) {
            DsTpStepCmd cmd{};
            cmd.op = DsTpOp::DsparkSyncTaps;
            cmd.T = total;
            impl_->comm.ctrl.broadcast_cmd(cmd);
            impl_->comm.broadcast_f32(impl_->dspark.b_taps, (size_t)total * tap_tok_elems, 0, impl_->stream);
            cuda_check(cudaStreamSynchronize(impl_->stream), "batch_sampled_taps_sync");
        }
    }
}

void DeepSeekV41Model::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, const float* temps, const float* top_ps, std::mt19937* const* rngs,
    int32_t* h_out_tokens, const int* top_ks) {
    if (B <= 0) return;
    if (B == 1) {
        SpecVerifyResult r = forward_verify_sampled(
            h_tokens, 1, h_positions[0],
            temps ? temps[0] : 0.0f, top_ps ? top_ps[0] : 1.0f, *rngs[0], nullptr, h_slots[0],
            top_ks ? top_ks[0] : 0);
        h_out_tokens[0] = r.next_token;
        return;
    }
    for (int off = 0; off < B; off += 32) {
        int n = std::min(32, B - off);
        bool can_batch = (n >= 2 && n <= max_batch_tokens && cfg.head_dim == 512);
        if (!can_batch) {
            size_t tap_tok_elems = impl_->dspark.loaded ? (impl_->dspark.target_layers.size() * (size_t)cfg.hidden_size) : 0;
            bool save_taps = (impl_->dspark.loaded && tap_tok_elems > 0 && n > 1 && off == 0 && B <= 32);
            std::vector<float> saved_taps(save_taps ? ((size_t)n * tap_tok_elems) : 0u);
            for (int b = 0; b < n; ++b) {
                SpecVerifyResult r = forward_verify_sampled(
                    h_tokens + off + b, 1, h_positions[off + b],
                    temps ? temps[off + b] : 0.0f, top_ps ? top_ps[off + b] : 1.0f,
                    *rngs[off + b], nullptr, h_slots[off + b], top_ks ? top_ks[off + b] : 0);
                h_out_tokens[off + b] = r.next_token;
                if (save_taps && (tp_size <= 1 || tp_rank == 0)) {
                    cuda_check(cudaMemcpy(saved_taps.data() + (size_t)b * tap_tok_elems,
                                          impl_->dspark.b_taps, tap_tok_elems * sizeof(float),
                                          cudaMemcpyDeviceToHost), "save_batch_dec_sampled_taps");
                }
            }
            if (save_taps && (tp_size <= 1 || tp_rank == 0)) {
                cuda_check(cudaMemcpy(impl_->dspark.b_taps, saved_taps.data(),
                                      (size_t)n * tap_tok_elems * sizeof(float),
                                      cudaMemcpyHostToDevice), "restore_batch_dec_sampled_taps");
                if (impl_->dspark.tp_sharded && tp_size > 1 && tp_rank == 0) {
                    DsTpStepCmd cmd{};
                    cmd.op = DsTpOp::DsparkSyncTaps;
                    cmd.T = n;
                    impl_->comm.ctrl.broadcast_cmd(cmd);
                    impl_->comm.broadcast_f32(impl_->dspark.b_taps, (size_t)n * tap_tok_elems, 0, impl_->stream);
                    cuda_check(cudaStreamSynchronize(impl_->stream), "batch_dec_sampled_taps_sync");
                }
            }
            continue;
        }
        int32_t dummy_out[32] = {};
        forward_batch_decode_greedy(h_tokens + off, h_slots + off, h_positions + off, n, dummy_out);
        if (tp_size > 1 && tp_rank > 0) continue;

        SampledVerifyExtractArgs sargs{};
        for (int b = 0; b < n; ++b) {
            float t = temps ? temps[off + b] : 0.0f;
            float p = top_ps ? top_ps[off + b] : 1.0f;
            int k = top_ks ? top_ks[off + b] : 0;
            fill_verify_row_args(sargs, b, 0, nullptr, t, p, nullptr, k);
        }
        int n_shards = impl_->extract_sampled_shards(impl_->b_batch_logits, n, cfg.vocab_size, sargs);

        bool seq_ok[32] = {};
        bool any_fallback = false;
        for (int b = 0; b < n; ++b) {
            float t = temps ? temps[off + b] : 0.0f;
            float p = top_ps ? top_ps[off + b] : 1.0f;
            int k = top_ks ? top_ks[off + b] : 0;
            SpecVerifyResult vr{};
            seq_ok[b] = speculative_verify_from_shards(
                impl_->h_sampled_sums_pin, impl_->h_sampled_cands_pin, n_shards, n, b, 0,
                cfg.vocab_size, nullptr, t, p, *rngs[off + b], vr, k, nullptr);
            if (seq_ok[b]) {
                h_out_tokens[off + b] = vr.next_token;
            } else {
                any_fallback = true;
            }
        }
        if (any_fallback) {
            if (impl_->lm_head_tp) {
                impl_->run_lm_head_full_tp((uint32_t)n, (uint32_t)cfg.hidden_size, impl_->b_batch_logits);
            }
            size_t n_logits = (size_t)n * (size_t)cfg.vocab_size;
            impl_->h_sampled_logits_fallback.resize(n_logits);
            cuda_check(cudaMemcpy(impl_->h_sampled_logits_fallback.data(), impl_->b_batch_logits,
                                  n_logits * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy_batch_decode_sampled_fallback");
            for (int b = 0; b < n; ++b) {
                if (seq_ok[b]) continue;
                float t = temps ? temps[off + b] : 0.0f;
                float p = top_ps ? top_ps[off + b] : 1.0f;
                int k = top_ks ? top_ks[off + b] : 0;
                const float* row_logits = impl_->h_sampled_logits_fallback.data() + (size_t)b * (size_t)cfg.vocab_size;
                SpecVerifyResult vr = speculative_verify_sequence(
                    row_logits, 0, cfg.vocab_size, nullptr, t, p, *rngs[off + b],
                    0.0f, nullptr, nullptr, k);
                h_out_tokens[off + b] = vr.next_token;
            }
        }
    }
}

float DeepSeekV41Model::calibrate_dspark_prob(int pos_idx, float raw_p) const {
    return impl_->dspark_cal.calibrate(pos_idx, raw_p);
}

void DeepSeekV41Model::record_dspark_feedback(const float* probs, int drafted, int accepted, int slot_id,
                                              double round_ms, int batch_size, int total_rows,
                                              int seq_pos, bool update_latency_ewma) {
    if (drafted < 0) return;
    const bool has_measured_ms = (round_ms > 0.0 && std::isfinite(round_ms));
    const bool pruned = (router_top_p < 1.0f);
    if (has_measured_ms && update_latency_ewma) {
        int b = std::max(1, batch_size);
        int rows = (total_rows > 0) ? total_rows : (drafted + 1);
        int ctx_bucket = adaptive_k_ctx_bucket(seq_pos);
        double prior_ms = 0.0;
        if (b == 1) {
            prior_ms = supports_dspark_tree()
                ? dspark_c1_tree_prior_round_ms(rows, pruned, impl_->dspark.tp_sharded)
                : dspark_c1_linear_prior_round_ms(rows, pruned, impl_->dspark.tp_sharded);
        } else {
            prior_ms = dspark_batch_prior_round_ms(b, rows, pruned);
        }
        impl_->dspark_cal.latency_ewma.observe(b, rows, ctx_bucket, round_ms, prior_ms);
    }
    if (!has_measured_ms) {
        double verify_base = pruned ? 23.0 : 25.0;
        double verify_slope = pruned ? 3.5 : 4.0;
        double draft_ms = impl_->dspark.tp_sharded ? 3.7 : 5.5;
        round_ms = draft_ms + verify_base + verify_slope * (double)(drafted + 1);
    }
    const float* p = probs;
    if (p == nullptr && slot_id >= 0 && slot_id < Impl::DsparkCalib::kMaxSlots) {
        p = impl_->dspark_cal.last_probs[slot_id];
    }
    impl_->dspark_cal.record(p, drafted, accepted, slot_id, round_ms);
}

double DeepSeekV41Model::estimate_dspark_round_ms(int batch_size, int total_rows, int seq_pos, double prior_ms) const {
    return impl_->dspark_cal.latency_ewma.estimate_ms(
        std::max(1, batch_size), std::max(1, total_rows), adaptive_k_ctx_bucket(seq_pos), prior_ms);
}

int DeepSeekV41Model::select_draft_k_from_probs(const float* probs, int B, int slot_id, int seq_pos) {
    if (!impl_->dspark.loaded || B <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    if (!has_dspark_confidence() || probs == nullptr) return B;
    if (slot_id >= 0 && slot_id < Impl::DsparkCalib::kMaxSlots) {
        int n = std::min(B, Impl::DsparkCalib::kMaxPos);
        for (int j = 0; j < n; ++j) impl_->dspark_cal.last_probs[slot_id][j] = probs[j];
    }
    bool pruned = (router_top_p < 1.0f);
    int ctx_bucket = adaptive_k_ctx_bucket(seq_pos);
    double slot_rate = 0.0;
    bool has_rate = impl_->dspark_cal.slot_rate(slot_id, slot_rate);

    double surv = 1.0;
    double exp_toks = 1.0;
    int best_k = 0;
    double c0 = impl_->dspark_cal.latency_ewma.estimate_ms(
        1, 1, ctx_bucket, dspark_c1_linear_prior_round_ms(1, pruned, impl_->dspark.tp_sharded));
    double best_obj = has_rate ? (exp_toks - slot_rate * c0) : (exp_toks / c0);
    for (int k = 1; k <= B; ++k) {
        double q = (double)impl_->dspark_cal.calibrate(k - 1, probs[k - 1]);
        surv *= q;
        exp_toks += surv;
        double cost_ms = impl_->dspark_cal.latency_ewma.estimate_ms(
            1, k + 1, ctx_bucket, dspark_c1_linear_prior_round_ms(k + 1, pruned, impl_->dspark.tp_sharded));
        double obj = has_rate ? (exp_toks - slot_rate * cost_ms) : (exp_toks / cost_ms);
        if (obj > best_obj + 1e-6) {
            best_obj = obj;
            best_k = k;
        }
    }
    return best_k;
}

int DeepSeekV41Model::draft_tokens_adaptive(int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* h_out_drafts, int slot_id) {
    if (!impl_->dspark.loaded || max_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    int B = std::clamp(max_draft, 1, impl_->dspark.block_size);
    if (!has_dspark_confidence()) {
        draft_tokens(anchor_tok, anchor_pos, B, h_out_drafts, slot_id);
        return B;
    }
    float probs[16] = {};
    draft_tokens_with_conf(anchor_tok, anchor_pos, B, h_out_drafts, probs, slot_id);
    return select_draft_k_from_probs(probs, B, slot_id, anchor_pos);
}

bool DeepSeekV41Model::forward_verify_commit_draft(const int32_t* h_verify_in, int T, int start_pos, int next_B,
                                                   int32_t* h_verify_out, int32_t* h_next_drafts,
                                                   float* h_next_probs, int slot_id) {
    auto& ds = impl_->dspark;
    if (!ds.loaded || impl_->graphs_disabled || profile_stages || cfg.head_dim != 512 ||
        impl_->d_embed_bf16 == nullptr || ds.b_precommit_kv == nullptr) return false;
    if (T < 1 || T > 8 || next_B < 1 || next_B > ds.block_size || slot_id < 0 || slot_id >= max_slots) return false;
    if (impl_->lm_head_tp && !ds.markov_tp) return false;
    if (tp_size > 1 && !ds.tp_sharded) return false;
    if (!ds.fc.is_exl3() || ds.fc.cols > 3u * (uint32_t)cfg.hidden_size || ds.n_swa <= 0) return false;
    for (int il = 0; il < ds.num_layers; ++il) {
        if (!ds.layers[(size_t)il].wkv.is_exl3()) return false;
    }
    uint32_t topk_cap = (uint32_t)std::max(1, cfg.index_topk);
    bool skip_indexer = (start_pos + T <= (int)topk_cap);
    uint32_t gkey = ((uint32_t)T * 4u + 2u) * 2u + (skip_indexer ? 1u : 0u);
    if (impl_->fwd_graphs.find(gkey) == impl_->fwd_graphs.end()) return false;
    if (impl_->draft_graphs.find(next_B) == impl_->draft_graphs.end()) return false;

    impl_->lm_head_mode = 2;
    impl_->verify_out_ptr = h_verify_out;
    impl_->chained_draft_B = next_B;
    impl_->chained_next_drafts_out = h_next_drafts;
    impl_->chained_next_probs_out = h_next_probs;
    try {
        forward_and_greedy(h_verify_in, T, start_pos, slot_id);
    } catch (...) {
        impl_->lm_head_mode = 0;
        impl_->verify_out_ptr = nullptr;
        impl_->chained_draft_B = 0;
        impl_->chained_next_drafts_out = nullptr;
        impl_->chained_next_probs_out = nullptr;
        throw;
    }
    impl_->lm_head_mode = 0;
    impl_->verify_out_ptr = nullptr;
    impl_->chained_draft_B = 0;
    impl_->chained_next_drafts_out = nullptr;
    impl_->chained_next_probs_out = nullptr;
    return true;
}

bool DeepSeekV41Model::forward_verify_commit_draft_sampled(
    const int32_t* h_verify_in, int T, int start_pos, int next_B,
    float temp, float top_p, int top_k, uint64_t step_seed,
    const DraftTokenDist* h_init_q,
    SpecVerifyResult* h_verify_out, int32_t* h_next_drafts,
    int slot_id) {
    auto& ds = impl_->dspark;
    if (!ds.loaded || impl_->graphs_disabled || profile_stages || cfg.head_dim != 512 ||
        impl_->d_embed_bf16 == nullptr || ds.b_precommit_kv == nullptr) return false;
    if (T < 2 || T > kDsparkSampledMaxDraft || next_B < 0 || next_B > ds.block_size ||
        next_B > kDsparkSampledMaxDraft || slot_id < 0 || slot_id >= max_slots) return false;
    if (temp <= 0.0f || top_k < 1 || top_k > kDsparkSampledMaxK) return false;
    if (tp_size < 1 || tp_size > 2) return false;
    if (tp_size == 1 && impl_->lm_head_tp) return false;
    if (tp_size == 2) {
        if (!ds.tp_sharded || !impl_->lm_head_tp || !ds.markov_tp) return false;
#ifdef WARPGRID_USE_IBVERBS
        if (!impl_->comm.rdma.active()) return false;
        size_t need_elems = (size_t)T * (sizeof(DsparkTopKShardRow) / sizeof(uint16_t));
        if (need_elems > (size_t)impl_->comm.rdma.max_elems()) return false;
#else
        return false;
#endif
    }
    if (!ds.fc.is_exl3() || ds.fc.cols > 3u * (uint32_t)cfg.hidden_size || ds.n_swa <= 0) return false;
    for (int il = 0; il < ds.num_layers; ++il) {
        if (!ds.layers[(size_t)il].wkv.is_exl3()) return false;
    }
    uint32_t topk_cap = (uint32_t)std::max(1, cfg.index_topk);
    bool skip_indexer = (start_pos + T <= (int)topk_cap);
    uint32_t gkey = ((uint32_t)T * 4u + 2u) * 2u + (skip_indexer ? 1u : 0u);
    if (impl_->fwd_graphs.find(gkey) == impl_->fwd_graphs.end()) return false;
    if (next_B > 0 && impl_->draft_graphs.find(next_B) == impl_->draft_graphs.end()) return false;
    int cur_k = T - 1;
    if (h_init_q == nullptr) {
        if (!impl_->d_draft_q_valid || impl_->d_draft_q_slot != slot_id || impl_->d_draft_q_count < cur_k) {
            return false;
        }
    } else {
        for (int i = 0; i < cur_k; ++i) {
            DsparkDist dst{};
            int cnt = std::clamp(h_init_q[i].count, 0, 16);
            double sum = 0.0;
            int out_n = 0;
            for (int j = 0; j < cnt; ++j) {
                if (h_init_q[i].probs[j] > 0.0f && std::isfinite(h_init_q[i].probs[j])) {
                    dst.probs[out_n] = h_init_q[i].probs[j];
                    dst.ids[out_n] = h_init_q[i].ids[j];
                    sum += (double)h_init_q[i].probs[j];
                    ++out_n;
                }
            }
            if (out_n == 0 || sum <= 0.0) {
                dst.count = 1;
                dst.probs[0] = 1.0f;
                dst.ids[0] = h_verify_in[i + 1];
            } else {
                dst.count = out_n;
                double inv_s = 1.0 / sum;
                for (int j = 0; j < out_n; ++j) dst.probs[j] = (float)((double)dst.probs[j] * inv_s);
            }
            impl_->h_init_q_pin[i] = dst;
        }
    }

    impl_->lm_head_mode = 2;
    impl_->chained_sampled_active = true;
    impl_->chained_draft_B = next_B;
    impl_->chained_sampled_temp = temp;
    impl_->chained_sampled_top_p = top_p;
    impl_->chained_sampled_top_k = top_k;
    impl_->chained_sampled_seed = step_seed;
    impl_->chained_sampled_has_init_q = (h_init_q != nullptr);
    impl_->chained_sampled_verify_out = h_verify_out;
    impl_->chained_sampled_next_drafts_out = h_next_drafts;
    try {
        forward_and_greedy(h_verify_in, T, start_pos, slot_id);
    } catch (...) {
        impl_->lm_head_mode = 0;
        impl_->chained_sampled_active = false;
        impl_->chained_draft_B = 0;
        impl_->chained_sampled_has_init_q = false;
        impl_->chained_sampled_verify_out = nullptr;
        impl_->chained_sampled_next_drafts_out = nullptr;
        throw;
    }
    impl_->lm_head_mode = 0;
    impl_->chained_sampled_active = false;
    impl_->chained_draft_B = 0;
    impl_->chained_sampled_has_init_q = false;
    impl_->chained_sampled_verify_out = nullptr;
    impl_->chained_sampled_next_drafts_out = nullptr;
    return true;
}

bool DeepSeekV41Model::supports_dspark_tree() const {
    const auto& ds = impl_->dspark;
    return ds.loaded && !impl_->graphs_disabled && !profile_stages && cfg.head_dim == 512 &&
           impl_->d_embed_bf16 != nullptr && ds.b_precommit_kv != nullptr &&
           ds.markov_w2_i8 != nullptr && ds.b_sib_probs != nullptr &&
           ds.conf_w != nullptr && impl_->lm_head_tp && ds.markov_tp &&
           (tp_size <= 1 || ds.tp_sharded);
}

void DeepSeekV41Model::draft_tokens_tree_candidates(int32_t anchor_tok, int anchor_pos, int B,
                                                    int32_t* h_main_drafts, float* h_main_probs,
                                                    int32_t h_sib_drafts[3][3], float h_sib_probs[5],
                                                    int slot_id) {
    auto& ds = impl_->dspark;
    int Bc = std::clamp(B, 1, ds.block_size);
    draft_tokens_with_conf(anchor_tok, anchor_pos, Bc, h_main_drafts, h_main_probs, slot_id);
    if (h_sib_drafts != nullptr && h_sib_probs != nullptr) {
        if (ds.b_sib_probs != nullptr && ds.markov_w2_i8 != nullptr && Bc >= 2) {
            int32_t sib_mt_host[36] = {};
            cuda_check(cudaMemcpyAsync(sib_mt_host, ds.b_markov_toks, (size_t)(4 * (Bc + 1)) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, impl_->stream), "copy_tree_sib_toks");
            cuda_check(cudaMemcpyAsync(h_sib_probs, ds.b_sib_probs, 5u * sizeof(float),
                                       cudaMemcpyDeviceToHost, impl_->stream), "copy_tree_sib_probs");
            cuda_check(cudaStreamSynchronize(impl_->stream), "sync_tree_sib_cands");
            int n_cont = std::min(Bc, 3);
            for (int s = 0; s < 2; ++s) {
                for (int j = 0; j < 3; ++j) {
                    h_sib_drafts[s][j] = (j < n_cont) ? sib_mt_host[(s + 1) * (Bc + 1) + 1 + j] : 0;
                }
            }
            h_sib_drafts[2][0] = (Bc >= 2) ? sib_mt_host[3 * (Bc + 1) + 2] : 0;
            h_sib_drafts[2][1] = (Bc >= 3) ? sib_mt_host[3 * (Bc + 1) + 3] : 0;
            h_sib_drafts[2][2] = 0;
        } else {
            for (int s = 0; s < 3; ++s) for (int j = 0; j < 3; ++j) h_sib_drafts[s][j] = 0;
            h_sib_probs[0] = 1.0f; h_sib_probs[1] = 0.0f; h_sib_probs[2] = 0.0f;
            h_sib_probs[3] = 1.0f; h_sib_probs[4] = 0.0f;
        }
    }
}

ModelBackend::DraftTreePlan DeepSeekV41Model::select_draft_tree(
    int32_t anchor_tok, int anchor_pos,
    const int32_t* main_drafts, const float* main_probs, int B,
    const int32_t sib_drafts[3][3], const float sib_probs[5],
    int max_emit, int slot_id) {
    DraftTreePlan plan{};
    plan.tokens[0] = anchor_tok;
    plan.pos[0] = anchor_pos;
    plan.mask[0] = 1u;
    plan.parent_row[0] = -1;
    plan.total_rows = 1;

    int max_d = std::min(B, std::max(0, max_emit - 1));
    if (max_d <= 0 || main_drafts == nullptr || main_probs == nullptr) return plan;

    if (slot_id >= 0 && slot_id < Impl::DsparkCalib::kMaxSlots) {
        int n = std::min(B, Impl::DsparkCalib::kMaxPos);
        for (int j = 0; j < n; ++j) impl_->dspark_cal.last_probs[slot_id][j] = main_probs[j];
    }

    bool comp_ratio_ok = true;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.compress_ratio_for(l) > 8) { comp_ratio_ok = false; break; }
    }
    bool allow_sibs = supports_dspark_tree() && comp_ratio_ok && sib_drafts != nullptr && sib_probs != nullptr &&
                      (anchor_pos + 6 <= max_seq_len);

    bool pruned = (router_top_p < 1.0f);
    int ctx_bucket = adaptive_k_ctx_bucket(anchor_pos);
    double dup_ms = 0.05; // GPU-chained sibling wins only pay ~10us main-KV compaction
    double slot_rate = 0.0;
    bool has_rate = impl_->dspark_cal.slot_rate(slot_id, slot_rate);

    double qm[8] = {};
    for (int j = 0; j < max_d; ++j) {
        qm[j] = (double)impl_->dspark_cal.calibrate(j, main_probs[j]);
    }

    struct TreeNode { double p; uint8_t kind; uint8_t j; }; // kind 0=main, 1=sib root, 2=sib cont
    TreeNode nodes[16];
    int n_nodes = 0;
    double p = 1.0;
    for (int j = 0; j < max_d; ++j) {
        p *= qm[j];
        nodes[n_nodes++] = {p, 0u, 0u};
    }

    if (allow_sibs && sib_probs[0] > 1e-4f) {
        double rem_mass = std::max(0.0, 0.96 - qm[0]);
        double non_top1_mass = std::max(1.0 - (double)sib_probs[0], 1e-4);
        double cont0 = (max_d >= 2 ? qm[1] : 0.50) * 0.85;
        double cont1 = (max_d >= 3 ? qm[2] : 0.45) * 0.85;
        double cont[2] = {cont0, cont1};
        int sib_max_len = std::min(3, max_d);
        for (int s = 0; s < 2; ++s) {
            int32_t root_tok = sib_drafts[s][0];
            if (root_tok == main_drafts[0]) continue;
            if (s == 1 && root_tok == sib_drafts[0][0]) continue;
            double cond_miss = (1.0 - qm[0]) * std::clamp((double)sib_probs[s + 1] / non_top1_mass, 0.0, 1.0);
            double sp = std::min(std::min(qm[0], rem_mass), cond_miss);
            rem_mass = std::max(0.0, rem_mass - sp);
            if (sp <= 0.01) continue;
            double ps = sp;
            for (int i = 0; i < sib_max_len; ++i) {
                if (i > 0) ps *= cont[i - 1];
                if (ps <= 0.005 || n_nodes >= 16) break;
                nodes[n_nodes++] = {ps, (uint8_t)(i == 0 ? 1u : 2u), (uint8_t)(s + 1)};
            }
        }
        if (max_d >= 2 && qm[1] < 0.72 && sib_probs[3] > 1e-4f && sib_drafts[2][0] != main_drafts[1]) {
            double rem_p1 = std::max(0.0, 0.96 - qm[1]);
            double non_top1_p1 = std::max(1.0 - (double)sib_probs[3], 1e-4);
            double cond_miss_p1 = (1.0 - qm[1]) * std::clamp((double)sib_probs[4] / non_top1_p1, 0.0, 1.0);
            double sp1 = 0.65 * qm[0] * std::min(std::min(qm[1], rem_p1), cond_miss_p1);
            if (sp1 > 0.01 && n_nodes < 16) {
                nodes[n_nodes++] = {sp1, 1u, 3u};
                if (max_d >= 3 && sp1 * cont1 > 0.005 && n_nodes < 16) {
                    nodes[n_nodes++] = {sp1 * cont1, 2u, 3u};
                }
            }
        }
    }

    int head = (max_d > 0) ? 1 : 0; // main's first draft always stays ahead of siblings
    std::stable_sort(nodes + head, nodes + n_nodes, [](const TreeNode& a, const TreeNode& b) {
        return a.p > b.p;
    });

    int max_rows = std::min(6, std::max(2, max_seq_len - anchor_pos));
    double best_obj = -1e30;
    double e = 1.0;
    int dups = 0;
    int best_sel = 0;
    TreeNode picked[8];
    int n_picked = 0;
    int active_sibs = 0;
    bool sib_used[4] = {};
    for (int i = 0; i < n_nodes && n_picked + 1 < max_rows; ++i) {
        if (nodes[i].kind != 0u) {
            uint8_t b = nodes[i].j;
            if (!sib_used[b]) {
                if (active_sibs >= 2) continue;
                sib_used[b] = true;
                ++active_sibs;
            }
        }
        picked[n_picked++] = nodes[i];
    }
    for (int m = 0; m <= n_picked; ++m) {
        if (m > 0) {
            e += picked[m - 1].p;
            if (picked[m - 1].kind == 1u) ++dups;
        }
        double prior_ms = dspark_c1_tree_prior_round_ms(m + 1, pruned, impl_->dspark.tp_sharded);
        double base_ms = impl_->dspark_cal.latency_ewma.estimate_ms(1, m + 1, ctx_bucket, prior_ms);
        double ms = base_ms + dup_ms * (double)dups;
        double obj = has_rate ? (e - slot_rate * ms) : (e / ms);
        if (obj > best_obj + 1e-9) {
            best_obj = obj;
            best_sel = m;
        }
    }

    int k_main = 0;
    int len_cand[3] = {0, 0, 0};
    for (int i = 0; i < best_sel; ++i) {
        if (picked[i].kind == 0u) ++k_main;
        else ++len_cand[picked[i].j - 1u];
    }

    plan.k_main = k_main;
    int row = 1;
    for (int j = 0; j < k_main; ++j) {
        plan.tokens[row] = main_drafts[j];
        plan.pos[row] = anchor_pos + j + 1;
        plan.mask[row] = (uint8_t)((1u << (row + 1)) - 1u);
        plan.parent_row[row] = row - 1;
        ++row;
    }
    int slot_idx = 0;
    for (int c = 0; c < 3 && slot_idx < 2; ++c) {
        if (len_cand[c] <= 0) continue;
        int depth = (c == 2) ? 1 : 0;
        plan.sib_off[slot_idx] = row;
        plan.len_sib[slot_idx] = len_cand[c];
        plan.sib_depth[slot_idx] = depth;
        uint8_t cur_mask = (depth == 1) ? 3u : 1u;
        int prev_row = depth;
        for (int j = 0; j < len_cand[c] && row < 8; ++j) {
            cur_mask |= (uint8_t)(1u << row);
            plan.tokens[row] = sib_drafts[c][j];
            plan.pos[row] = anchor_pos + depth + j + 1;
            plan.mask[row] = cur_mask;
            plan.parent_row[row] = prev_row;
            prev_row = row;
            ++row;
        }
        ++slot_idx;
    }
    for (; slot_idx < 2; ++slot_idx) {
        plan.sib_off[slot_idx] = 0;
        plan.len_sib[slot_idx] = 0;
        plan.sib_depth[slot_idx] = 0;
    }
    plan.total_rows = row;
    return plan;
}

bool DeepSeekV41Model::forward_verify_tree_commit_draft(
    const DraftTreePlan& tree, int start_pos, int next_B,
    int32_t* h_verify_out, int32_t* h_next_drafts, float* h_next_probs,
    int32_t h_next_sib_drafts[3][3], float h_next_sib_probs[5], int slot_id) {
    int T = tree.total_rows;
    auto& ds = impl_->dspark;
    if (!ds.loaded || impl_->graphs_disabled || profile_stages || cfg.head_dim != 512 ||
        impl_->d_embed_bf16 == nullptr || ds.b_precommit_kv == nullptr) return false;
    if (T < 1 || T > 8 || next_B < 1 || next_B > ds.block_size || slot_id < 0 || slot_id >= max_slots) return false;
    if (impl_->lm_head_tp && !ds.markov_tp) return false;
    if (tp_size > 1 && !ds.tp_sharded) return false;
    if (!ds.fc.is_exl3() || ds.fc.cols > 3u * (uint32_t)cfg.hidden_size || ds.n_swa <= 0) return false;
    for (int il = 0; il < ds.num_layers; ++il) {
        if (!ds.layers[(size_t)il].wkv.is_exl3()) return false;
    }
    uint32_t topk_cap = (uint32_t)std::max(1, cfg.index_topk);
    bool skip_indexer = (start_pos + T <= (int)topk_cap);
    uint32_t gkey = ((uint32_t)T * 4u + 2u) * 2u + (skip_indexer ? 1u : 0u);
    if (impl_->fwd_graphs.find(gkey) == impl_->fwd_graphs.end()) return false;
    if (impl_->draft_graphs.find(next_B) == impl_->draft_graphs.end()) return false;

    bool is_tree = (tree.k_main < T - 1);
    impl_->lm_head_mode = 2;
    impl_->verify_out_ptr = h_verify_out;
    impl_->chained_draft_B = next_B;
    impl_->chained_next_drafts_out = h_next_drafts;
    impl_->chained_next_probs_out = h_next_probs;
    impl_->chained_next_sib_drafts_out = h_next_sib_drafts;
    impl_->chained_next_sib_probs_out = h_next_sib_probs;
    impl_->active_tree = is_tree;
    impl_->active_tree_k_main = tree.k_main;
    impl_->active_tree_sib_off[0] = tree.sib_off[0];
    impl_->active_tree_sib_len[0] = tree.len_sib[0];
    impl_->active_tree_sib_off[1] = tree.sib_off[1];
    impl_->active_tree_sib_len[1] = tree.len_sib[1];
    impl_->active_tree_sib_depth[0] = tree.sib_depth[0];
    impl_->active_tree_sib_depth[1] = tree.sib_depth[1];
    for (int i = 0; i < T; ++i) {
        impl_->active_tree_pos[i] = tree.pos[i];
        impl_->active_tree_mask[i] = tree.mask[i];
        impl_->active_tree_parent[i] = tree.parent_row[i];
    }
    try {
        forward_and_greedy(tree.tokens, T, start_pos, slot_id);
    } catch (...) {
        impl_->lm_head_mode = 0;
        impl_->verify_out_ptr = nullptr;
        impl_->chained_draft_B = 0;
        impl_->chained_next_drafts_out = nullptr;
        impl_->chained_next_probs_out = nullptr;
        impl_->chained_next_sib_drafts_out = nullptr;
        impl_->chained_next_sib_probs_out = nullptr;
        impl_->active_tree = false;
        throw;
    }
    impl_->lm_head_mode = 0;
    impl_->verify_out_ptr = nullptr;
    impl_->chained_draft_B = 0;
    impl_->chained_next_drafts_out = nullptr;
    impl_->chained_next_probs_out = nullptr;
    impl_->chained_next_sib_drafts_out = nullptr;
    impl_->chained_next_sib_probs_out = nullptr;
    impl_->active_tree = false;
    return true;
}

void DeepSeekV41Model::compact_tree_kv_and_commit_dspark(int slot_id, int anchor_pos, int src_off, int acc_len, int dst_off) {
    int copy_len = acc_len - (dst_off - 1);
    if (copy_len <= 0 || dst_off < 1 || src_off <= dst_off || slot_id < 0 || slot_id >= max_slots) return;
    if (tp_size <= 1 || tp_rank == 0) {
        auto& hist = impl_->slot_tok_history[(size_t)slot_id];
        if ((int)hist.size() >= anchor_pos + src_off + copy_len) {
            for (int j = 0; j < copy_len; ++j) {
                hist[(size_t)(anchor_pos + dst_off + j)] = hist[(size_t)(anchor_pos + src_off + j)];
            }
        }
    }
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::CompactTreeKv;
        cmd.start_pos = anchor_pos;
        cmd.slot_id = slot_id;
        int32_t meta[3] = {src_off, acc_len, dst_off};
        impl_->comm.ctrl.broadcast_cmd(cmd, meta, 3);
    }
    bool need_comp_rebuild = false;
    int kv_anchor = anchor_pos + dst_off - 1;
    int kv_src_off = src_off - (dst_off - 1);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& kv = impl_->kv_caches[(size_t)l];
        if (kv.kv_cache && kv.kv_scales) {
            cuda_gguf::launch_compact_kv_fp8(
                kv.kv_cache, kv.kv_scales, kv.comp_raw_kv, kv.comp_raw_score,
                (uint32_t)slot_id, (uint32_t)impl_->kv_ring_cap,
                (uint32_t)kv_anchor, (uint32_t)kv_src_off, (uint32_t)copy_len, impl_->stream,
                (uint32_t)impl_->comp_raw_cap);
        }
        int ratio = cfg.compress_ratio_for(l);
        if (ratio > 0 && cfg.kv_src[(size_t)l] == l && kv.comp_raw_kv && kv.comp_kv && kv.comp_kv_scales &&
            ((anchor_pos + dst_off + copy_len) / ratio) > ((anchor_pos + dst_off) / ratio)) {
            if (!need_comp_rebuild) {
                impl_->h_pos_slot_pin[0] = anchor_pos + dst_off;
                impl_->h_pos_slot_pin[1] = slot_id;
                cudaMemcpyAsync(impl_->d_pos_slot, impl_->h_pos_slot_pin, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
                need_comp_rebuild = true;
            }
            const auto& lw = impl_->layers[(size_t)l];
            uint32_t max_comp_u = (uint32_t)(max_seq_len / ratio + 16);
            uint32_t max_new = (uint32_t)((copy_len + ratio - 1) / ratio + 1);
            uint32_t n_rot = (uint32_t)std::max(0, cfg.n_rot);
            cuda_gguf::launch_comp_group_reduce_dpos(
                kv.comp_raw_kv, kv.comp_raw_score, lw.comp_norm, impl_->b_comp_new_kv,
                impl_->d_pos_slot, (uint32_t)copy_len, max_new, (uint32_t)impl_->comp_raw_cap,
                (uint32_t)ratio, (uint32_t)cfg.head_dim, cfg.rms_norm_eps, impl_->stream);
            impl_->run_linear(lw.idx_k, impl_->b_comp_new_kv, impl_->b_idx_k_tmp, max_new);
            cuda_gguf::launch_rmsnorm(impl_->b_idx_k_tmp, lw.idx_k_norm, impl_->b_comp_new_ik,
                                      max_new, (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps, impl_->stream);
            cuda_gguf::launch_comp_scatter_rope_fp8_dpos(
                impl_->b_comp_new_kv, impl_->b_comp_new_ik, kv.comp_kv, kv.comp_kv_scales, kv.comp_ik,
                impl_->d_pos_slot, (uint32_t)copy_len, max_new, max_comp_u, (uint32_t)ratio,
                (uint32_t)cfg.head_dim, (uint32_t)cfg.index_head_dim, n_rot, cfg.compress_rope_freq_base, impl_->stream,
                nullptr, impl_->csa2_paged ? impl_->d_comp_block_table : nullptr,
                (uint32_t)impl_->csa2_max_blocks_per_slot);
        }
    }
    auto& ds = impl_->dspark;
    if (ds.loaded && ds.b_precommit_kv != nullptr && ds.n_swa > 0 &&
        (tp_size <= 1 || tp_rank == 0 || ds.tp_sharded)) {
        size_t slot_ring_off = (size_t)slot_id * (size_t)ds.n_swa * (size_t)ds.head_dim;
        for (int il = 0; il < ds.num_layers; ++il) {
            const float* src_kv = ds.b_precommit_kv + ((size_t)il * Impl::kPrecommitCap + (size_t)src_off) * (size_t)ds.head_dim;
            cuda_gguf::launch_dspark_kv_ring_write(
                src_kv, ds.kv_rings[(size_t)il] + slot_ring_off,
                (uint32_t)copy_len, (uint32_t)(anchor_pos + dst_off),
                (uint32_t)ds.n_swa, (uint32_t)ds.head_dim, impl_->stream);
        }
    }
}

void DeepSeekV41Model::reset_profile() {
    impl_->prof.reset();
}

void DeepSeekV41Model::print_profile() const {
    const auto& p = impl_->prof;
    double tot = p.mhc_ms + p.attn_proj_ms + p.indexer_ms + p.attn_mqa_ms +
                 p.wo_ms + p.shexp_ms + p.moe_ms + p.nccl_ms + p.lm_head_ms;
    fprintf(stderr, "[profile steps=%d total=%.1f ms] mhc=%.1f attn_proj=%.1f indexer=%.1f attn_mqa=%.1f wo=%.1f shexp=%.1f moe=%.1f nccl=%.1f lm_head=%.1f\n",
            p.steps, tot, p.mhc_ms, p.attn_proj_ms, p.indexer_ms, p.attn_mqa_ms,
            p.wo_ms, p.shexp_ms, p.moe_ms, p.nccl_ms, p.lm_head_ms);
}

void DeepSeekV41Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    int req_active_rows = impl_->batch_active_rows;
    impl_->batch_active_rows = 0;
    if (B <= 0) return;
    int active_rows = (req_active_rows > 0 && req_active_rows < B) ? req_active_rows : B;
    bool can_batch = (B >= 2 && B <= 32 && B <= max_batch_tokens && cfg.head_dim == 512);
    if (can_batch && h_slots && h_positions) {
        for (int b = 0; b < B; ++b) {
            if (h_slots[b] < 0 || h_slots[b] >= max_slots || h_positions[b] < 0 || h_positions[b] >= max_seq_len) {
                throw std::runtime_error("Invalid slot or position in forward_batch_decode_greedy");
            }
        }
    }
    if (!can_batch) {
        if (tp_size > 1 && tp_rank > 0) return;
        for (int b = 0; b < B; ++b) {
            h_out_tokens[b] = forward_and_greedy(&h_tokens[b], 1, h_positions[b], h_slots[b]);
        }
        return;
    }

    impl_->dspark_precommitted_T = 0;
    impl_->dspark_precommitted_pos = -1;
    impl_->dspark_precommitted_slot = -1;
    impl_->dspark_batch_precommitted_B = 0;
    if (tp_size > 1 && tp_rank == 0 && !impl_->batch_chained_active) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardBatchDecode;
        cmd.T = B;
        cmd.start_pos = (active_rows < B) ? active_rows : 0;
        std::vector<int32_t> meta((size_t)(3 * B));
        for (int b = 0; b < B; ++b) {
            meta[(size_t)b] = h_slots[b];
            meta[(size_t)(B + b)] = h_positions[b];
            meta[(size_t)(2 * B + b)] = h_tokens[b];
        }
        impl_->comm.ctrl.broadcast_cmd(cmd, meta.data(), 3 * B);
    }

    size_t D = (size_t)cfg.hidden_size;
    uint32_t hc = (uint32_t)std::max(1, cfg.hc_mult);
    uint32_t n_nope = (uint32_t)std::max(0, cfg.head_dim - cfg.n_rot);
    uint32_t n_rot = (uint32_t)std::max(0, cfg.n_rot);

    std::memcpy(impl_->h_batch_slots_pin, h_slots, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->h_batch_pos_pin, h_positions, (size_t)B * sizeof(int32_t));
    for (int b = 0; b < B; ++b) {
        impl_->h_batch_row_active_pin[b] = (b < active_rows) ? 1u : 0u;
    }
    cudaMemcpyAsync(impl_->b_batch_slots, impl_->h_batch_slots_pin, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(impl_->b_batch_pos, impl_->h_batch_pos_pin, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(impl_->b_batch_row_active, impl_->h_batch_row_active_pin, (size_t)B * sizeof(uint8_t), cudaMemcpyHostToDevice, impl_->stream);

    bool engram_overlap = (impl_->is_exl3 && impl_->has_engram && cfg.ple_layers.size() == 2 &&
                           cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0 &&
                           cfg.ple_layers[0] > 0 && cfg.ple_layers[1] > cfg.ple_layers[0] &&
                           cfg.ple_layers[1] < cfg.num_hidden_layers);

    auto deliver_engram_layer = [&](int e_idx) {
        size_t ple_dim = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
        if (tp_size <= 1 || tp_rank == 0) {
            std::vector<int32_t> row_ids((size_t)cfg.ple_n_heads, 0);
            std::vector<uint64_t> all_rows((size_t)B * (size_t)cfg.ple_n_heads, 0);
            for (int b = 0; b < B; ++b) {
                const auto& hist = impl_->slot_tok_history[(size_t)h_slots[b]];
                int hpos = (b < active_rows) ? h_positions[b] : 0;
                cfg.engram_hash_token(e_idx, hist, hpos, row_ids.data());
                for (int h = 0; h < cfg.ple_n_heads; ++h) {
                    all_rows[(size_t)b * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)row_ids[(size_t)h];
                }
            }
            float* h_buf = (e_idx == 1) ? impl_->h_engram_tmp_async.data() : impl_->h_engram_tmp.data();
            if (engram.is_open()) {
                engram.lookup_layer_rows_parallel(cfg.ple_layers[(size_t)e_idx], all_rows.data(), all_rows.size(),
                                                  h_buf, (size_t)cfg.ple_head_dim);
            } else {
                const auto& pti = gguf.tensor("per_layer_token_embd.weight");
                size_t pstride = ggml_row_nbytes(pti.type, pti.dims[0]);
                const uint8_t* pbase = gguf.tensor_data("per_layer_token_embd.weight");
                for (size_t i = 0; i < all_rows.size(); ++i) {
                    float* dst = h_buf + i * (size_t)cfg.ple_head_dim;
                    dequant_row_fp32(pti.type, pbase + (size_t)all_rows[i] * pstride, dst, (size_t)cfg.ple_head_dim);
                }
            }
            cudaMemcpyAsync(impl_->b_engram_rows[(size_t)e_idx], h_buf,
                            (size_t)B * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
        }
        if (tp_size > 1) {
            impl_->bcast_f32_fast(impl_->b_engram_rows[(size_t)e_idx], (size_t)B * ple_dim);
        }
    };

    if (tp_size <= 1 || tp_rank == 0) {
        for (int b = 0; b < active_rows; ++b) {
            auto& hist = impl_->slot_tok_history[(size_t)h_slots[b]];
            if ((int)hist.size() < h_positions[b] + 1) hist.resize((size_t)(h_positions[b] + 1), 0);
            hist[(size_t)h_positions[b]] = h_tokens[b];
        }
        impl_->embed_tokens_to_gpu(gguf, cfg.vocab_size, D, h_tokens, B);
        if (!engram_overlap && impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0) {
            std::vector<int32_t> row_ids((size_t)cfg.ple_n_heads, 0);
            size_t ple_dim = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
            if (engram.is_open() && cfg.ple_layers.size() == 2) {
                std::vector<uint64_t> rows0((size_t)B * (size_t)cfg.ple_n_heads, 0);
                std::vector<uint64_t> rows1((size_t)B * (size_t)cfg.ple_n_heads, 0);
                for (int b = 0; b < B; ++b) {
                    const auto& hist = impl_->slot_tok_history[(size_t)h_slots[b]];
                    int hpos = (b < active_rows) ? h_positions[b] : 0;
                    cfg.engram_hash_token(0, hist, hpos, row_ids.data());
                    for (int h = 0; h < cfg.ple_n_heads; ++h) rows0[(size_t)b * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)row_ids[(size_t)h];
                    cfg.engram_hash_token(1, hist, hpos, row_ids.data());
                    for (int h = 0; h < cfg.ple_n_heads; ++h) rows1[(size_t)b * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)row_ids[(size_t)h];
                }
                engram.lookup_two_layers_parallel(cfg.ple_layers[0], rows0.data(), impl_->h_engram_tmp.data(),
                                                  cfg.ple_layers[1], rows1.data(), impl_->h_engram_tmp_async.data(),
                                                  rows0.size(), (size_t)cfg.ple_head_dim);
                cudaMemcpyAsync(impl_->b_engram_rows[0], impl_->h_engram_tmp.data(),
                                (size_t)B * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
                cudaMemcpyAsync(impl_->b_engram_rows[1], impl_->h_engram_tmp_async.data(),
                                (size_t)B * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
            } else {
                std::vector<uint64_t> all_rows((size_t)B * (size_t)cfg.ple_n_heads, 0);
                for (size_t e_idx = 0; e_idx < cfg.ple_layers.size(); ++e_idx) {
                    for (int b = 0; b < B; ++b) {
                        const auto& hist = impl_->slot_tok_history[(size_t)h_slots[b]];
                        int hpos = (b < active_rows) ? h_positions[b] : 0;
                        cfg.engram_hash_token((int)e_idx, hist, hpos, row_ids.data());
                        for (int h = 0; h < cfg.ple_n_heads; ++h) {
                            all_rows[(size_t)b * (size_t)cfg.ple_n_heads + (size_t)h] = (uint64_t)(uint32_t)row_ids[(size_t)h];
                        }
                    }
                    float* h_buf = (e_idx == 1) ? impl_->h_engram_tmp_async.data() : impl_->h_engram_tmp.data();
                    if (e_idx >= 2) cudaStreamSynchronize(impl_->stream);
                    if (engram.is_open()) {
                        engram.lookup_layer_rows_parallel(cfg.ple_layers[e_idx], all_rows.data(), all_rows.size(),
                                                          h_buf, (size_t)cfg.ple_head_dim);
                    } else {
                        const auto& pti = gguf.tensor("per_layer_token_embd.weight");
                        size_t pstride = ggml_row_nbytes(pti.type, pti.dims[0]);
                        const uint8_t* pbase = gguf.tensor_data("per_layer_token_embd.weight");
                        for (size_t i = 0; i < all_rows.size(); ++i) {
                            float* dst = h_buf + i * (size_t)cfg.ple_head_dim;
                            dequant_row_fp32(pti.type, pbase + (size_t)all_rows[i] * pstride, dst, (size_t)cfg.ple_head_dim);
                        }
                    }
                    cudaMemcpyAsync(impl_->b_engram_rows[e_idx], h_buf,
                                    (size_t)B * ple_dim * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
                }
            }
        }
    }
    bool local_embed = (tp_size <= 1) || (impl_->workers_local_embed && h_tokens != nullptr);
    if (local_embed && tp_size > 1 && tp_rank > 0) {
        impl_->embed_tokens_to_gpu(gguf, cfg.vocab_size, D, h_tokens, B);
    }
    if (tp_size > 1) {
        if (engram_overlap) {
            if (!local_embed) impl_->bcast_f32_fast(impl_->b_hidden, (size_t)B * D);
        } else {
        size_t ple_dim = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
        bool has_e2 = (impl_->has_engram && cfg.ple_layers.size() == 2 && ple_dim > 0);
        size_t n0 = local_embed ? 0u : (size_t)B * D;
        size_t n1 = has_e2 ? (size_t)B * ple_dim : 0u;
        size_t n2 = has_e2 ? (size_t)B * ple_dim : 0u;
        bool use_rdma_bcast = false;
#ifdef WARPGRID_USE_IBVERBS
        if ((n0 + n1 + n2) > 0u && impl_->comm.rdma.active() && (!impl_->has_engram || has_e2) &&
            (n0 + n1 + n2) * 2u <= (size_t)impl_->comm.rdma.max_elems()) {
            impl_->check_rdma_ok();
            float* e0 = has_e2 ? impl_->b_engram_rows[0] : nullptr;
            float* e1 = has_e2 ? impl_->b_engram_rows[1] : nullptr;
            if (tp_rank == 0) {
                cuda_gguf::launch_rdma_bcast_send_f32(
                    n0 > 0u ? impl_->b_hidden : nullptr, (uint32_t)n0, e0, (uint32_t)n1, e1, (uint32_t)n2,
                    impl_->comm.rdma.send_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    impl_->comm.rdma.seq_dev(), impl_->comm.rdma.ctrl_elems_dev(),
                    impl_->comm.rdma.ctrl_doorbell_dev(), impl_->comm.rdma.ctrl_done_dev(),
                    impl_->comm.rdma.ctrl_abort_dev(), impl_->stream);
            } else {
                cuda_gguf::launch_rdma_bcast_recv_f32(
                    n0 > 0u ? impl_->b_hidden : nullptr, (uint32_t)n0, e0, (uint32_t)n1, e1, (uint32_t)n2,
                    impl_->comm.rdma.recv_dev(), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    impl_->comm.rdma.seq_dev(), impl_->comm.rdma.ctrl_elems_dev(),
                    impl_->comm.rdma.ctrl_doorbell_dev(), impl_->comm.rdma.ctrl_done_dev(),
                    impl_->comm.rdma.ctrl_abort_dev(), impl_->stream);
            }
            use_rdma_bcast = true;
        }
#endif
        if (!use_rdma_bcast) {
            bool pack_bcast = (!local_embed && has_e2 && (n0 + n1 + n2) <= (size_t)max_batch_tokens * D);
            if (pack_bcast) {
                if (tp_rank == 0) {
                    cudaMemcpyAsync(impl_->b_hidden + n0, impl_->b_engram_rows[0],
                                    n1 * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                    cudaMemcpyAsync(impl_->b_hidden + n0 + n1, impl_->b_engram_rows[1],
                                    n2 * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                }
                impl_->comm.broadcast_f32(impl_->b_hidden, n0 + n1 + n2, 0, impl_->stream);
                if (tp_rank > 0) {
                    cudaMemcpyAsync(impl_->b_engram_rows[0], impl_->b_hidden + n0,
                                    n1 * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                    cudaMemcpyAsync(impl_->b_engram_rows[1], impl_->b_hidden + n0 + n1,
                                    n2 * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                }
            } else {
                if (n0 > 0u) impl_->comm.broadcast_f32(impl_->b_hidden, n0, 0, impl_->stream);
                if (impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0) {
                    for (size_t e_idx = 0; e_idx < cfg.ple_layers.size(); ++e_idx) {
                        impl_->comm.broadcast_f32(impl_->b_engram_rows[e_idx], (size_t)B * ple_dim, 0, impl_->stream);
                    }
                }
            }
        }
        }
    }

    int max_b_pos = 0;
    for (int b = 0; b < active_rows; ++b) {
        if (h_positions[b] > max_b_pos) max_b_pos = h_positions[b];
    }
    uint32_t batch_topk_cap = (uint32_t)std::max(1, cfg.index_topk);
    bool batch_skip_indexer = (max_b_pos + 1 <= (int)batch_topk_cap);

    auto emit_batch_range = [&](int l_begin, int l_end, bool do_expand, bool do_tail, bool deliver_inline, bool allow_cold_stage = false) {
        uint16_t* sa = impl_->b_streams_a;
        uint16_t* sb = impl_->b_streams_b;
        float* pre_attn = impl_->b_hc_pre_a;
        float* pre_ffn = impl_->b_hc_pre_b;
        if (do_expand) {
            if (impl_->cold_moe_plan.active() && impl_->d_cold_miss_flag != nullptr) {
                if (!allow_cold_stage) {
                    cudaMemsetAsync(impl_->d_cold_miss_flag, 0, 3u * sizeof(uint32_t), impl_->stream);
                    cudaMemsetAsync(impl_->d_cold_miss_flag + 4, 0xFF, sizeof(uint32_t), impl_->stream);
                } else {
                    cudaMemsetAsync(impl_->d_cold_miss_flag + 3, 0, sizeof(uint32_t), impl_->stream);
                }
            }
            cuda_gguf::launch_mhc_expand(impl_->b_hidden, sa, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
        }

        bool have_inv_rms = false;
        for (int l = l_begin; l < l_end; ++l) {
            if (impl_->cold_moe_plan.active() && impl_->cold_ckpt_count > 0u &&
                l > 0 && ((uint32_t)l % kDsColdMoeCkptStride) == 0u && (size_t)B <= impl_->cold_ckpt_max_rows) {
                size_t cidx = static_cast<size_t>((uint32_t)l / kDsColdMoeCkptStride - 1u);
                if (cidx < (size_t)impl_->cold_ckpt_count) {
                    cuda_check(cudaMemcpyAsync(impl_->b_cold_sa_ckpt + cidx * impl_->cold_ckpt_sa_stride, sa,
                                               (size_t)B * hc * D * sizeof(uint16_t), cudaMemcpyDeviceToDevice, impl_->stream),
                               "cold_moe_batch_save_sa_ckpt");
                    cuda_check(cudaMemcpyAsync(impl_->b_cold_pre_ckpt + cidx * impl_->cold_ckpt_pre_stride, pre_ffn,
                                               (size_t)B * hc * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                               "cold_moe_batch_save_pre_ckpt");
                    if (!allow_cold_stage && impl_->b_cold_hits_ckpt != nullptr && impl_->d_cold_miss_flag != nullptr) {
                        cuda_check(cudaMemcpyAsync(impl_->b_cold_hits_ckpt + cidx, impl_->d_cold_miss_flag + 2,
                                                   sizeof(uint32_t), cudaMemcpyDeviceToDevice, impl_->stream),
                                   "cold_moe_batch_save_hits_ckpt");
                    }
                }
            }
            const auto& lw = impl_->layers[(size_t)l];
            auto& kv = impl_->kv_caches[(size_t)l];

            int e_idx = cfg.engram_index(l);
            if (e_idx >= 0 && impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0) {
                have_inv_rms = false;
                if (deliver_inline && engram_overlap && (e_idx == 0 || e_idx == 1)) {
                    deliver_engram_layer(e_idx);
                }
                size_t ple_dim_l = (size_t)cfg.ple_n_heads * (size_t)cfg.ple_head_dim;
                impl_->run_engram_apply_chunked(lw.engram_kv, impl_->b_engram_rows[(size_t)e_idx], sa, lw.engram_gate,
                                                (uint32_t)B, (uint32_t)D, hc, cfg.rms_norm_eps, ple_dim_l);
            }
            if (impl_->dspark.loaded && (size_t)l < impl_->dspark.layer_to_tap.size() && impl_->dspark.layer_to_tap[(size_t)l] >= 0) {
                cuda_gguf::launch_hc_mean_to_tap(sa, impl_->dspark.b_taps,
                                                 (uint32_t)B, (uint32_t)D, hc,
                                                 (uint32_t)impl_->dspark.target_layers.size(),
                                                 (uint32_t)impl_->dspark.layer_to_tap[(size_t)l], impl_->stream);
            }

            impl_->encode_hc_mixes(sa, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                   pre_attn, impl_->b_hc_post, impl_->b_hc_comb,
                                   (uint32_t)B, (uint32_t)D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps,
                                   have_inv_rms);
            have_inv_rms = false;
            int ratio = cfg.compress_ratio_for(l);
            bool need_idx_proj = !batch_skip_indexer && (ratio > 0) && (cfg.topk_src[(size_t)l] == l);
            bool need_attn_b_norm = (ratio > 0) && (cfg.kv_src[(size_t)l] == l || need_idx_proj);
            bool need_qr_norm = need_idx_proj;
            if (B >= 2 && lw.wq_a.is_exl3() && lw.wkv.is_exl3() &&
                lw.wq_a.cols == (uint32_t)D && lw.wkv.cols == (uint32_t)D &&
                lw.wq_a.exl3_n_major == lw.wkv.exl3_n_major && (((uint32_t)D) & 127u) == 0u) {
                uint16_t* xh_a = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
                uint16_t* xh_b = xh_a + (size_t)B * D;
                if (l > 0) {
                    cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                        sa, pre_ffn, lw.attn_norm, lw.wq_a.exl3_suh, lw.wkv.exl3_suh,
                        xh_a, xh_b, need_attn_b_norm ? impl_->b_norm : nullptr,
                        (uint32_t)B, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream);
                } else {
                    if (e_idx >= 0 && impl_->has_engram) {
                        cuda_gguf::launch_bf16_stream0_to_f32(sa, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
                    }
                    cuda_exl3::launch_rmsnorm_hadamard128_pre_dual_f16(
                        impl_->b_hidden, lw.attn_norm, lw.wq_a.exl3_suh, lw.wkv.exl3_suh,
                        xh_a, xh_b, need_attn_b_norm ? impl_->b_norm : nullptr,
                        (uint32_t)B, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                }
                cuda_exl3::launch_exl3_dual_dense_from_xh_f16(
                    xh_a, xh_b,
                    lw.wq_a.ptr, lw.wq_a.exl3_svh, lw.wq_a.exl3_bits, lw.wq_a.rows,
                    lw.wkv.ptr, lw.wkv.exl3_svh, lw.wkv.exl3_bits, lw.wkv.rows,
                    impl_->b_qr, impl_->b_kv,
                    (uint32_t)B, (uint32_t)D, impl_->stream, lw.wq_a.exl3_n_major);
            } else {
                if (l > 0) {
                    cuda_gguf::launch_hc_pre(sa, pre_ffn, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
                } else if (e_idx >= 0 && impl_->has_engram) {
                    cuda_gguf::launch_bf16_stream0_to_f32(sa, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
                }
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.attn_norm, impl_->b_norm, (uint32_t)B, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                impl_->run_dual_linear(lw.wq_a, lw.wkv, impl_->b_norm, impl_->b_qr, impl_->b_kv, (uint32_t)B);
            }
            if (B >= 2 && lw.wq_b.is_exl3() && lw.wq_b.cols == (uint32_t)cfg.q_lora_rank &&
                (((uint32_t)cfg.q_lora_rank) & 127u) == 0u) {
                uint16_t* xh_q = reinterpret_cast<uint16_t*>(impl_->b_exl3_xh);
                cuda_exl3::launch_rmsnorm_hadamard128_pre_f16(
                    impl_->b_qr, lw.attn_q_a_norm, lw.wq_b.exl3_suh,
                    xh_q, need_qr_norm ? impl_->b_qr_norm : nullptr,
                    (uint32_t)B, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, impl_->stream);
                cuda_exl3::launch_exl3_gemv_from_xh_f16(
                    xh_q, lw.wq_b.ptr, lw.wq_b.exl3_svh, impl_->b_q,
                    (uint32_t)B, lw.wq_b.rows, lw.wq_b.cols, lw.wq_b.exl3_bits, impl_->stream, lw.wq_b.exl3_n_major);
            } else {
                cuda_gguf::launch_rmsnorm(impl_->b_qr, lw.attn_q_a_norm, impl_->b_qr_norm, (uint32_t)B, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, impl_->stream);
                impl_->run_linear(lw.wq_b, impl_->b_qr_norm, impl_->b_q, (uint32_t)B);
            }
            float freq_base_l = (ratio != 0) ? cfg.compress_rope_freq_base : cfg.rope_freq_base;
            bool fuse_qo_rope = (n_rot == 64u && n_nope == 448u && cfg.head_dim == 512);
            if (n_rot >= 2u && !fuse_qo_rope) {
                cuda_gguf::launch_rope_partial_batched(impl_->b_q, impl_->b_batch_pos, (uint32_t)B,
                                                       impl_->local_heads, (uint32_t)cfg.head_dim, n_nope, n_rot, 0u, freq_base_l, impl_->stream);
            }
            cuda_gguf::launch_kv_norm_rope_write_fp8_batched(
                impl_->b_kv, lw.attn_kv_norm, kv.kv_cache, kv.kv_scales, impl_->b_batch_slots, impl_->b_batch_pos,
                (uint32_t)B, (uint32_t)impl_->kv_ring_cap, (uint32_t)cfg.head_dim,
                n_nope, n_rot, freq_base_l, cfg.rms_norm_eps, impl_->stream);
            if (ratio > 0 && cfg.kv_src[(size_t)l] == l) {
                impl_->run_linear(lw.comp_wkv, impl_->b_norm, impl_->b_comp_tmp_kv, (uint32_t)B);
                cuda_gguf::launch_kv_write_batched(impl_->b_comp_tmp_kv, kv.comp_raw_kv, impl_->b_batch_slots, impl_->b_batch_pos,
                                                   (uint32_t)B, (uint32_t)impl_->comp_raw_cap, (uint32_t)cfg.head_dim, impl_->stream);
                if (ratio > 1 && kv.comp_raw_score) {
                    impl_->run_linear(lw.comp_wgate, impl_->b_norm, impl_->b_comp_tmp_score, (uint32_t)B);
                    cuda_gguf::launch_kv_write_batched(impl_->b_comp_tmp_score, kv.comp_raw_score, impl_->b_batch_slots, impl_->b_batch_pos,
                                                       (uint32_t)B, (uint32_t)impl_->comp_raw_cap, (uint32_t)cfg.head_dim, impl_->stream);
                }
                uint32_t max_comp_u = (uint32_t)(max_seq_len / ratio + 16);
                cuda_gguf::launch_comp_group_reduce_batched(
                    kv.comp_raw_kv, kv.comp_raw_score, lw.comp_norm, impl_->b_comp_new_kv,
                    impl_->b_batch_slots, impl_->b_batch_pos, (uint32_t)B, (uint32_t)impl_->comp_raw_cap,
                    (uint32_t)ratio, (uint32_t)cfg.head_dim, cfg.rms_norm_eps, impl_->stream);
                impl_->run_linear(lw.idx_k, impl_->b_comp_new_kv, impl_->b_idx_k_tmp, (uint32_t)B);
                cuda_gguf::launch_rmsnorm(impl_->b_idx_k_tmp, lw.idx_k_norm, impl_->b_comp_new_ik,
                                          (uint32_t)B, (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps, impl_->stream);
                cuda_gguf::launch_comp_scatter_rope_fp8_batched(
                    impl_->b_comp_new_kv, impl_->b_comp_new_ik, kv.comp_kv, kv.comp_kv_scales, kv.comp_ik,
                    impl_->b_batch_slots, impl_->b_batch_pos, (uint32_t)B, max_comp_u,
                    (uint32_t)ratio, (uint32_t)cfg.head_dim, (uint32_t)cfg.index_head_dim,
                    n_rot, freq_base_l, impl_->stream,
                    impl_->csa2_paged ? impl_->d_comp_block_table : nullptr,
                    (uint32_t)impl_->csa2_max_blocks_per_slot);
            }
            uint32_t topk_cap = (uint32_t)std::max(1, cfg.index_topk);
            if (ratio > 0 && cfg.topk_src[(size_t)l] == l) {
                int src_kv_l = cfg.kv_src[(size_t)l];
                uint32_t max_comp_u = (uint32_t)(max_seq_len / ratio + 16);
                if (need_idx_proj) {
                    impl_->run_linear(lw.idx_q_b, impl_->b_qr_norm, impl_->b_idx_q, (uint32_t)B);
                    if (n_rot >= 2u) {
                        uint32_t iq_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                        cuda_gguf::launch_rope_partial_batched(impl_->b_idx_q, impl_->b_batch_pos, (uint32_t)B,
                                                               (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                                                               iq_nope, n_rot, 0u, freq_base_l, impl_->stream);
                    }
                    impl_->run_linear(lw.idx_proj, impl_->b_norm, impl_->b_idx_w, (uint32_t)B);
                }
                cuda_gguf::launch_indexer_score_topk_batched(
                    impl_->b_idx_q, impl_->kv_caches[(size_t)src_kv_l].comp_ik, impl_->b_idx_w,
                    impl_->b_idx_scores, kv.topk_sel, impl_->b_batch_slots, impl_->b_batch_pos, (uint32_t)B,
                    max_comp_u, (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                    (uint32_t)ratio, (uint32_t)cfg.sliding_window, topk_cap,
                    1.0f / std::sqrt((float)(cfg.index_head_dim * cfg.index_head_count)), impl_->stream,
                    false, impl_->csa2_paged ? impl_->d_comp_block_table : nullptr,
                    (uint32_t)impl_->csa2_max_blocks_per_slot);
            }
            if (ratio > 0 && cfg.kv_src[(size_t)l] >= 0 && cfg.topk_src[(size_t)l] >= 0) {
                int src_kv_l = cfg.kv_src[(size_t)l];
                int src_tk_l = cfg.topk_src[(size_t)l];
                uint32_t max_comp_u = (uint32_t)(max_seq_len / ratio + 16);
                cuda_gguf::launch_mqa_sink_comp_attn_batched_fp8(
                    impl_->b_q, kv.kv_cache, kv.kv_scales,
                    impl_->kv_caches[(size_t)src_kv_l].comp_kv,
                    impl_->kv_caches[(size_t)src_kv_l].comp_kv_scales,
                    impl_->kv_caches[(size_t)src_tk_l].topk_sel, lw.attn_sinks, impl_->b_attn_out,
                    impl_->b_batch_slots, impl_->b_batch_pos, (uint32_t)B, (uint32_t)impl_->kv_ring_cap,
                    impl_->csa2_paged ? 0u : max_comp_u,
                    (uint32_t)ratio, impl_->local_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.sliding_window,
                    topk_cap, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                    fuse_qo_rope ? n_rot : 0u, fuse_qo_rope ? freq_base_l : 0.0f,
                    impl_->b_mqa_split_out, impl_->b_mqa_split_ml);
            } else {
                cuda_gguf::launch_mqa_sink_comp_attn_batched_fp8(
                    impl_->b_q, kv.kv_cache, kv.kv_scales, nullptr, nullptr, nullptr, lw.attn_sinks, impl_->b_attn_out,
                    impl_->b_batch_slots, impl_->b_batch_pos, (uint32_t)B, (uint32_t)impl_->kv_ring_cap, 0u,
                    0u, impl_->local_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.sliding_window,
                    0u, 1.0f / std::sqrt((float)cfg.head_dim), impl_->stream,
                    fuse_qo_rope ? n_rot : 0u, fuse_qo_rope ? freq_base_l : 0.0f,
                    impl_->b_mqa_split_out, impl_->b_mqa_split_ml);
            }
            if (n_rot >= 2u && !fuse_qo_rope) {
                cuda_gguf::launch_rope_partial_batched(impl_->b_attn_out, impl_->b_batch_pos, (uint32_t)B,
                                                       impl_->local_heads, (uint32_t)cfg.head_dim, n_nope, n_rot, 1u, freq_base_l, impl_->stream);
            }

            bool oa_is_xh = false;
            if (B >= 2 && lw.wo_a.is_exl3() && lw.wo_b.is_exl3() && lw.wo_b.exl3_suh != nullptr &&
                (size_t)lw.wo_a.groups * (size_t)lw.wo_a.rows == (size_t)lw.wo_b.cols) {
                float* wo_a_xh = (impl_->b_q != nullptr && impl_->b_q != impl_->b_attn_out) ? impl_->b_q : impl_->b_exl3_xh;
                cuda_exl3::launch_exl3_grouped_gemv(
                    impl_->b_attn_out, lw.wo_a.ptr, lw.wo_a.exl3_suh, lw.wo_a.exl3_svh,
                    wo_a_xh, impl_->b_oa, (uint32_t)B, lw.wo_a.groups, lw.wo_a.rows, lw.wo_a.cols,
                    lw.wo_a.exl3_bits, lw.wo_a.group_stride_bytes, impl_->stream, lw.wo_b.exl3_suh, &oa_is_xh);
            } else {
                impl_->run_grouped_linear(lw.wo_a, impl_->b_attn_out, impl_->b_oa, (uint32_t)B);
            }
            impl_->run_wo_b_allreduce_hc_post(lw, impl_->b_oa, sa, sb, impl_->b_flat_norm, (uint32_t)B, (uint32_t)D, hc, cfg.rms_norm_eps, oa_is_xh);
            std::swap(sa, sb);

            impl_->encode_hc_mixes(sa, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                   pre_ffn, impl_->b_hc_post, impl_->b_hc_comb,
                                   (uint32_t)B, (uint32_t)D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps,
                                   true);

            uint32_t top_k_u = (uint32_t)cfg.num_experts_per_tok;
            cuda_exl3::Exl3FoldedShexp folded_shexp{};
            bool fold_shexp = impl_->try_make_folded_shexp(lw, (uint32_t)B, top_k_u, cfg.swiglu_clamp_shexp, folded_shexp);
            bool overlap_shexp = !fold_shexp && impl_->can_overlap_shexp(lw, (uint32_t)B, top_k_u);
            if (fold_shexp) {
                cuda_gguf::launch_hc_pre(sa, pre_attn, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.ffn_norm, impl_->b_norm, (uint32_t)B, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                cudaMemsetAsync(impl_->b_sub_out, 0, (size_t)B * D * sizeof(float), impl_->stream);
            } else if (overlap_shexp && B >= 2 && lw.ffn_gate_shexp.cols == (uint32_t)D && (((uint32_t)D) & 127u) == 0u) {
                uint16_t* xh_g = reinterpret_cast<uint16_t*>(impl_->b_shexp_xh);
                uint16_t* xh_u = xh_g + (size_t)B * D;
                cuda_exl3::launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(
                    sa, pre_attn, lw.ffn_norm, lw.ffn_gate_shexp.exl3_suh, lw.ffn_up_shexp.exl3_suh,
                    xh_g, xh_u, impl_->b_norm,
                    (uint32_t)B, (uint32_t)D, hc, cfg.rms_norm_eps, impl_->stream);
                impl_->launch_shexp_side_stream_from_xh_f16(lw, (uint32_t)B, cfg.swiglu_clamp_shexp);
            } else {
                cuda_gguf::launch_hc_pre(sa, pre_attn, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
                cuda_gguf::launch_rmsnorm(impl_->b_hidden, lw.ffn_norm, impl_->b_norm, (uint32_t)B, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
                if (overlap_shexp) {
                    impl_->launch_shexp_side_stream(lw, (uint32_t)B, cfg.swiglu_clamp_shexp);
                } else if (impl_->shexp_tp || tp_size <= 1 || tp_rank == 0) {
                    impl_->run_gate_up_swiglu(lw.ffn_gate_shexp, lw.ffn_up_shexp, impl_->b_norm, impl_->b_ffn_act,
                                              (uint32_t)B, cfg.swiglu_clamp_shexp);
                    impl_->run_linear(lw.ffn_down_shexp, impl_->b_ffn_act, impl_->b_sub_out, (uint32_t)B);
                } else {
                    cuda_gguf::launch_zero(impl_->b_sub_out, (uint32_t)((size_t)B * D), impl_->stream);
                }
            }

            impl_->run_linear(lw.router, impl_->b_norm, impl_->b_router_logits, (uint32_t)B);
            bool cold_batch_active = impl_->cold_moe_plan.active();
            bool fused_batch_router = (!cold_batch_active && B <= 32 && top_k_u > 0u && top_k_u <= 16u &&
                                       cfg.n_routed_experts <= 512 && lw.ffn_gate_exps.groups > 0u &&
                                       lw.ffn_gate_exps.is_exl3() && lw.ffn_up_exps.is_exl3() &&
                                       lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits &&
                                       lw.ffn_gate_exps.e_count <= 512u);
            if (fused_batch_router) {
                cuda_exl3::launch_exl3_router_topk_group_slots(
                    impl_->b_router_logits, lw.router_bias ? lw.router_bias : impl_->b_dummy_bias,
                    impl_->b_topk_ids, impl_->b_topk_w, (uint32_t)B, (uint32_t)cfg.n_routed_experts,
                    top_k_u, lw.router_bias ? 1u : 0u, cfg.route_scale,
                    lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, impl_->stream,
                    router_top_p, (uint32_t)std::max(0, router_min_k), impl_->b_batch_row_active);
            } else {
                cuda_gguf::launch_router_sqrtsoftplus_topk(
                    impl_->b_router_logits, lw.router_bias ? lw.router_bias : impl_->b_dummy_bias,
                    impl_->b_topk_ids, impl_->b_topk_w, (uint32_t)B, (uint32_t)cfg.n_routed_experts,
                    (uint32_t)cfg.num_experts_per_tok, lw.router_bias ? 1u : 0u, cfg.route_scale, impl_->stream,
                    router_top_p, (uint32_t)std::max(0, router_min_k));
            }

            uint64_t* layer_hits = impl_->d_expert_hit_counts
                ? (impl_->d_expert_hit_counts + (size_t)l * (size_t)cfg.n_routed_experts)
                : nullptr;
            const int32_t* moe_topk_ids = impl_->b_topk_ids;
            const bool cold_batch_dyn = cold_batch_active && impl_->can_use_cold_dyn_cache_layer(lw);
            if (cold_batch_active) {
                uint32_t* flag_ptr = allow_cold_stage ? (impl_->d_cold_miss_flag + 1) : impl_->d_cold_miss_flag;
                uint32_t* dyn_hit_ptr = cold_batch_dyn
                    ? (allow_cold_stage ? (impl_->d_cold_miss_flag + 3) : (impl_->d_cold_miss_flag + 2))
                    : nullptr;
                if (allow_cold_stage) {
                    cudaMemsetAsync(flag_ptr, 0, sizeof(uint32_t), impl_->stream);
                }
                cuda_gguf::launch_cold_moe_remap_ids(
                    impl_->b_topk_ids,
                    impl_->d_cold_expert_to_hot + (size_t)l * (size_t)cfg.n_routed_experts,
                    impl_->b_topk_ids_hot, flag_ptr, layer_hits,
                    (uint32_t)B * top_k_u, (uint32_t)cfg.n_routed_experts, impl_->stream,
                    cold_batch_dyn ? impl_->b_topk_ids_dyn : nullptr,
                    cold_batch_dyn ? impl_->cold_moe_plan.layers[(size_t)l].n_hot : 0u,
                    dyn_hit_ptr,
                    cold_batch_dyn ? impl_->d_cold_dyn_slot_hits : nullptr,
                    !allow_cold_stage ? (impl_->d_cold_miss_flag + 4) : nullptr,
                    static_cast<uint32_t>(l));
                moe_topk_ids = impl_->b_topk_ids_hot;
            } else if (layer_hits != nullptr) {
                cuda_gguf::launch_cold_moe_remap_ids(
                    impl_->b_topk_ids, nullptr, nullptr, nullptr, layer_hits,
                    (uint32_t)B * top_k_u, (uint32_t)cfg.n_routed_experts, impl_->stream);
            }

            if (top_k_u > 0u && lw.ffn_gate_exps.groups > 0u) {
                if (lw.ffn_gate_exps.is_exl3()) {
                    const uint16_t* down_suh_fused =
                        (lw.ffn_down_exps.is_exl3() && lw.ffn_down_exps.exl3_suh != nullptr &&
                         lw.ffn_down_exps.e_start == lw.ffn_gate_exps.e_start &&
                         lw.ffn_down_exps.e_count == lw.ffn_gate_exps.e_count &&
                         lw.ffn_down_exps.cols == lw.ffn_gate_exps.rows)
                            ? lw.ffn_down_exps.exl3_suh
                            : nullptr;
                    bool act_is_f16_xh = false;
                    cuda_exl3::Exl3ParitySplit parity_split{};
                    bool has_parity = Impl::make_parity_split(lw, parity_split);
                    cuda_exl3::launch_exl3_moe_gate_up_swiglu(
                        impl_->b_norm,
                        lw.ffn_gate_exps.ptr, lw.ffn_gate_exps.exl3_suh, lw.ffn_gate_exps.exl3_svh,
                        lw.ffn_gate_exps.exl3_bits, lw.ffn_gate_exps.group_stride_bytes,
                        lw.ffn_up_exps.ptr, lw.ffn_up_exps.exl3_suh, lw.ffn_up_exps.exl3_svh,
                        lw.ffn_up_exps.exl3_bits, lw.ffn_up_exps.group_stride_bytes,
                        moe_topk_ids, impl_->b_exl3_xh, impl_->b_ffn_act,
                        (uint32_t)B, top_k_u, lw.ffn_gate_exps.rows, lw.ffn_gate_exps.cols,
                        lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, cfg.swiglu_clamp_exp, impl_->stream,
                        impl_->b_ffn_gate, impl_->b_ffn_up, down_suh_fused, &act_is_f16_xh, fused_batch_router,
                        false, fold_shexp ? &folded_shexp : nullptr, has_parity ? &parity_split : nullptr,
                        lw.ffn_gate_exps.exl3_exp_bits_x2, lw.ffn_gate_exps.exl3_exp_offsets,
                        lw.ffn_up_exps.exl3_exp_bits_x2, lw.ffn_up_exps.exl3_exp_offsets);
                    if (overlap_shexp) {
                        cudaStreamWaitEvent(impl_->stream, impl_->ev_shexp_done, 0);
                    }
                    cuda_exl3::launch_exl3_moe_down_accum(
                        impl_->b_ffn_act,
                        lw.ffn_down_exps.ptr, lw.ffn_down_exps.exl3_suh, lw.ffn_down_exps.exl3_svh,
                        lw.ffn_down_exps.exl3_bits, lw.ffn_down_exps.group_stride_bytes,
                        moe_topk_ids, impl_->b_topk_w, impl_->b_exl3_xh, impl_->b_sub_out,
                        (uint32_t)B, top_k_u, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                        lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count, impl_->stream,
                        (lw.ffn_gate_exps.is_exl3_mixed() && lw.ffn_up_exps.is_exl3_mixed()) || lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits, act_is_f16_xh,
                        fold_shexp ? &folded_shexp : nullptr, has_parity ? &parity_split : nullptr,
                        false, lw.ffn_down_exps.exl3_exp_bits_x2, lw.ffn_down_exps.exl3_exp_offsets);
                    if (cold_batch_dyn) {
                        impl_->run_exl3_moe_cold_dyn_cache(lw, (uint32_t)B, top_k_u, cfg.swiglu_clamp_exp,
                                                           false, false, nullptr);
                    }
                    if (cold_batch_active && allow_cold_stage) {
                        impl_->run_exl3_moe_cold_staged(l, lw, (uint32_t)B, top_k_u, cfg.swiglu_clamp_exp,
                                                        false, false, nullptr);
                    }
                } else {
                    if (lw.ffn_gate_exps.type == lw.ffn_up_exps.type &&
                        lw.ffn_gate_exps.group_stride_bytes == lw.ffn_up_exps.group_stride_bytes) {
                        cuda_gguf::launch_moe_gate_up_swiglu(
                            lw.ffn_gate_exps.type, impl_->b_norm, lw.ffn_gate_exps.ptr, lw.ffn_up_exps.ptr,
                            impl_->b_topk_ids, impl_->b_ffn_act, (uint32_t)B, lw.ffn_gate_exps.rows,
                            lw.ffn_gate_exps.cols, top_k_u, lw.ffn_gate_exps.group_stride_bytes, cfg.swiglu_clamp_exp, impl_->stream,
                            lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count);
                    } else {
                        cuda_gguf::launch_moe_indexed(
                            lw.ffn_gate_exps.type, impl_->b_norm, lw.ffn_gate_exps.ptr, impl_->b_topk_ids, impl_->b_ffn_gate,
                            (uint32_t)B, lw.ffn_gate_exps.rows, lw.ffn_gate_exps.cols, top_k_u,
                            lw.ffn_gate_exps.group_stride_bytes, impl_->stream, lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count);
                        cuda_gguf::launch_moe_indexed(
                            lw.ffn_up_exps.type, impl_->b_norm, lw.ffn_up_exps.ptr, impl_->b_topk_ids, impl_->b_ffn_up,
                            (uint32_t)B, lw.ffn_up_exps.rows, lw.ffn_up_exps.cols, top_k_u,
                            lw.ffn_up_exps.group_stride_bytes, impl_->stream, lw.ffn_up_exps.e_start, lw.ffn_up_exps.e_count);
                        cuda_gguf::launch_swiglu(impl_->b_ffn_gate, impl_->b_ffn_up, impl_->b_ffn_act,
                                                 (uint32_t)((size_t)B * top_k_u * lw.ffn_gate_exps.rows), cfg.swiglu_clamp_exp, impl_->stream);
                    }
                    cuda_gguf::launch_moe_down_accum(
                        lw.ffn_down_exps.type, impl_->b_ffn_act, lw.ffn_down_exps.ptr,
                        impl_->b_topk_ids, impl_->b_topk_w, impl_->b_sub_out,
                        (uint32_t)B, lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
                        top_k_u, lw.ffn_down_exps.group_stride_bytes, impl_->stream,
                        lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count);
                }
            }
            bool fuse_next_inv = (l + 1 < l_end &&
                                  !(cfg.engram_index(l + 1) >= 0 && impl_->has_engram && cfg.ple_n_heads > 0 && cfg.ple_head_dim > 0));
            {
                bool pf_x = false;
                if (tp_size > 1 && l + 1 < l_end) {
                    const auto& nlw = impl_->layers[(size_t)(l + 1)];
                    pf_x = impl_->prefetch_rdma_bubble_start(
                        nlw.wq_a, 4u << 20, nlw.wkv, 2u << 20, nlw.wq_b, 4u << 20);
                }
                impl_->allreduce_sub_out_hc_post(
                    tp_size > 1, sa, sb, fuse_next_inv ? impl_->b_flat_norm : nullptr,
                    (uint32_t)B, (uint32_t)D, hc, cfg.rms_norm_eps);
                if (pf_x) impl_->prefetch_rdma_bubble_join();
            }
            have_inv_rms = fuse_next_inv;
            std::swap(sa, sb);
        }

        if (do_tail && (impl_->lm_head_tp || !(tp_size > 1 && tp_rank > 0))) {
            auto& ds = impl_->dspark;
            bool precommit_ds = false;
            if ((tp_size <= 1 || tp_rank == 0 || ds.tp_sharded) &&
                ds.loaded && ds.b_precommit_kv != nullptr && impl_->shexp_stream != nullptr && impl_->b_shexp_xh != nullptr &&
                B <= (int)Impl::kPrecommitCap && ds.fc.is_exl3() && ds.fc.cols <= 3u * (uint32_t)D && ds.n_swa > 0 &&
                (impl_->lm_head.rows / 128u) >= 48u) {
                bool all_wkv_exl3 = true;
                for (int il = 0; il < ds.num_layers; ++il) {
                    if (!ds.layers[(size_t)il].wkv.is_exl3()) { all_wkv_exl3 = false; break; }
                }
                if (all_wkv_exl3) {
                    precommit_ds = true;
                    uint32_t ds_n_nope = (uint32_t)std::max(0, ds.head_dim - ds.n_rot);
                    uint32_t ds_n_rot = (uint32_t)std::max(0, ds.n_rot);
                    cudaEventRecord(impl_->ev_shexp_start, impl_->stream);
                    cudaStreamWaitEvent(impl_->shexp_stream, impl_->ev_shexp_start, 0);
                    cuda_exl3::launch_exl3_gemv(
                        ds.b_taps, ds.fc.ptr, ds.fc.exl3_suh, ds.fc.exl3_svh,
                        impl_->b_shexp_xh, ds.b_inp_g, (uint32_t)B, ds.fc.rows, ds.fc.cols,
                        ds.fc.exl3_bits, impl_->shexp_stream, ds.fc.exl3_n_major);
                    cuda_gguf::launch_rmsnorm(ds.b_inp_g, ds.enc_output_norm, ds.b_inp_g,
                                              (uint32_t)B, (uint32_t)D, ds.rms_norm_eps, impl_->shexp_stream);
                    for (int il = 0; il < ds.num_layers; ++il) {
                        const auto& dl = ds.layers[(size_t)il];
                        float* dst_kv = ds.b_precommit_kv + (size_t)il * Impl::kPrecommitCap * (size_t)ds.head_dim;
                        cuda_exl3::launch_exl3_gemv(
                            ds.b_inp_g, dl.wkv.ptr, dl.wkv.exl3_suh, dl.wkv.exl3_svh,
                            impl_->b_shexp_xh, impl_->b_kv, (uint32_t)B, dl.wkv.rows, dl.wkv.cols,
                            dl.wkv.exl3_bits, impl_->shexp_stream, dl.wkv.exl3_n_major);
                        cuda_gguf::launch_rmsnorm(impl_->b_kv, dl.attn_kv_norm, dst_kv,
                                                  (uint32_t)B, (uint32_t)ds.head_dim, ds.rms_norm_eps, impl_->shexp_stream);
                        if (ds_n_rot >= 2u) {
                            cuda_gguf::launch_rope_partial_batched(dst_kv, impl_->b_batch_pos, (uint32_t)B, 1u,
                                                                   (uint32_t)ds.head_dim, ds_n_nope, ds_n_rot, 0u,
                                                                   ds.rope_freq_base, impl_->shexp_stream);
                        }
                    }
                    cudaEventRecord(impl_->ev_shexp_done, impl_->shexp_stream);
                }
            }
            if (cfg.num_hidden_layers > 0) {
                cuda_gguf::launch_hc_pre(sa, pre_ffn, impl_->b_hidden, (uint32_t)B, (uint32_t)D, hc, impl_->stream);
            }
            cuda_gguf::launch_rmsnorm(impl_->b_hidden, impl_->output_norm, impl_->b_norm, (uint32_t)B, (uint32_t)D, cfg.rms_norm_eps, impl_->stream);
            if (impl_->lm_head_tp) {
                bool sym_lm = (tp_size > 1 && impl_->dspark.loaded && impl_->dspark.tp_sharded);
                impl_->run_lm_head_argmax_tp((uint32_t)B, impl_->b_argmax, sym_lm);
            } else {
                uint32_t V = (uint32_t)cfg.vocab_size;
                impl_->run_linear(impl_->lm_head, impl_->b_norm, impl_->b_batch_logits, (uint32_t)B);
                for (int b = 0; b < B; ++b) {
                    cuda_gguf::launch_argmax(impl_->b_batch_logits + (size_t)b * V, impl_->b_argmax + b, V, impl_->stream);
                }
            }
            if (precommit_ds) {
                cudaStreamWaitEvent(impl_->stream, impl_->ev_shexp_done, 0);
            }
        }
    };

    bool ran_graph = false;
    bool any_seg_ran_graph = false;
    bool partial_graph_eager_tail = false;
    bool batch_engram_delivered = false;
    if (!impl_->graphs_disabled && !profile_stages && B >= 2 && B <= 24 && cfg.head_dim == 512) {
        if (impl_->cold_moe_plan.active() && impl_->b_cold_hidden_bak != nullptr) {
            impl_->sync_cold_vram_cache_dir_async();
            if (impl_->d_cold_miss_flag != nullptr) {
                cudaMemsetAsync(impl_->d_cold_miss_flag, 0, 4u * sizeof(uint32_t), impl_->stream);
                cudaMemsetAsync(impl_->d_cold_miss_flag + 4, 0xFF, sizeof(uint32_t), impl_->stream);
            }
            cuda_check(cudaMemcpyAsync(impl_->b_cold_hidden_bak, impl_->b_hidden,
                                       (size_t)B * D * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                       "cold_moe_batch_bak_hidden");
            if (impl_->d_expert_hit_counts != nullptr && impl_->d_expert_hit_counts_bak != nullptr) {
                cuda_check(cudaMemcpyAsync(impl_->d_expert_hit_counts_bak, impl_->d_expert_hit_counts,
                                           (size_t)cfg.num_hidden_layers * (size_t)cfg.n_routed_experts * sizeof(uint64_t),
                                           cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_batch_bak_hits");
            }
        }
        int bkey = B * 2 + (batch_skip_indexer ? 1 : 0);
        if (!impl_->batch_graph_warmed[bkey]) {
            impl_->batch_graph_warmed[bkey] = true;
        } else {
            auto git = impl_->batch_graphs.find(bkey);
            if (git == impl_->batch_graphs.end()) {
                if (!impl_->can_capture_dynamic_batch_graph(impl_->batch_graphs.size(), tp_rank, tp_size)) {
                    // TP-agreed eager fallback for rare/over-budget batch shapes (prevents OOM spikes).
                } else {
                const bool batch_use_seg_resume = ds_cold_moe_use_segmented_resume(
                    impl_->cold_moe_plan.active(), true, impl_->cold_moe_single_slot_resume);
                DsColdMoeGraphSegPlan plan = ds_cold_moe_build_graph_segments(
                    cfg.num_hidden_layers, batch_use_seg_resume, engram_overlap,
                    cfg.ple_layers.data(), cfg.ple_layers.size(), impl_->cold_moe_seg_layers);
                int n_segs = plan.n_segs;
                Impl::SegGraph sg{};
                sg.plan = plan;
                sg.n_segs = n_segs;
                bool ok = true;
                for (int s = 0; s < n_segs; ++s) {
                    if (plan.engram_idx[s] >= 0) deliver_engram_layer(plan.engram_idx[s]);
                    if (!ok) {
                        emit_batch_range(plan.seg_start[s], plan.seg_end[s], s == 0, s == n_segs - 1, false, true);
                        continue;
                    }
                    cuda_check(cudaStreamSynchronize(impl_->stream), "batch_graph_pre_sync");
                    cudaGraph_t graph = nullptr;
                    cudaError_t ce = cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeRelaxed);
                    if (ce == cudaSuccess) {
                        emit_batch_range(plan.seg_start[s], plan.seg_end[s], s == 0, s == n_segs - 1, false);
                        ce = cudaStreamEndCapture(impl_->stream, &graph);
                    }
                    cudaGraphExec_t exec = nullptr;
                    if (ce == cudaSuccess && graph) {
                        ce = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                        graph = nullptr;
                    }
                    if (ce == cudaSuccess && exec) {
                        sg.seg[s] = exec;
                        impl_->check_rdma_ok();
                        cuda_check(cudaGraphLaunch(exec, impl_->stream), "batch_graph_launch");
                        any_seg_ran_graph = true;
                    } else {
                        if (tp_rank == 0) fprintf(stderr, "[cuda-graph] batch capture/instantiate failed (B=%d seg=%d): %s\n", B, s, cudaGetErrorString(ce));
                        if (graph) cudaGraphDestroy(graph);
                        if (exec) cudaGraphExecDestroy(exec);
                        sg.destroy();
                        impl_->graphs_disabled = true;
                        ok = false;
                        emit_batch_range(plan.seg_start[s], plan.seg_end[s], s == 0, s == n_segs - 1, false, true);
                    }
                }
                if (ok) {
                    impl_->batch_graphs[bkey] = sg;
                    if (tp_rank == 0) fprintf(stderr, "[cuda-graph] captured batch B=%d skip_idx=%d segs=%d (total=%zu/%zu)\n",
                                              B, batch_skip_indexer ? 1 : 0, n_segs,
                                              impl_->batch_graphs.size(), impl_->max_dynamic_batch_graphs());
                }
                if (tp_size > 1 && impl_->cold_moe_plan.active()) {
                    any_seg_ran_graph = (impl_->comm.ctrl.allreduce_or_u8(any_seg_ran_graph ? 1u : 0u, tp_rank) != 0u);
                }
                partial_graph_eager_tail = (any_seg_ran_graph && !ok);
                if (!any_seg_ran_graph && impl_->cold_vram_cache.active()) {
                    impl_->collect_eager_cold_dyn_hits();
                }
                ran_graph = true;
                batch_engram_delivered = engram_overlap;
                }
            } else if (!impl_->cold_moe_plan.active()) {
                const auto& sg = git->second;
                impl_->check_rdma_ok();
                for (int s = 0; s < sg.n_segs; ++s) {
                    if (sg.plan.engram_idx[s] >= 0) deliver_engram_layer(sg.plan.engram_idx[s]);
                    cuda_check(cudaGraphLaunch(sg.seg[s], impl_->stream), "batch_graph_launch");
                }
                ran_graph = true;
                any_seg_ran_graph = true;
                batch_engram_delivered = engram_overlap;
            } else {
                const auto& sg = git->second;
                bool engram_delivered[2] = {false, false};
                uint64_t step_graph_dyn_hits = 0u;
                bool began_replay_step = false;
                bool need_flag_reset = true;
                int last_burst_start = 0;
                const bool early_abort = impl_->cold_moe_early_abort;
                auto st = ds_cold_moe_run_segmented_resume(
                    sg.plan,
                    early_abort,
                    [&](int s) {
                        if (sg.plan.engram_idx[s] >= 0 && !engram_delivered[sg.plan.engram_idx[s]]) {
                            deliver_engram_layer(sg.plan.engram_idx[s]);
                            engram_delivered[sg.plan.engram_idx[s]] = true;
                        }
                        if (need_flag_reset) {
                            if (s > 0 && impl_->d_cold_miss_flag != nullptr) {
                                cudaMemsetAsync(impl_->d_cold_miss_flag, 0, 3u * sizeof(uint32_t), impl_->stream);
                                cudaMemsetAsync(impl_->d_cold_miss_flag + 4, 0xFF, sizeof(uint32_t), impl_->stream);
                            }
                            need_flag_reset = false;
                        }
                        impl_->check_rdma_ok();
                        cuda_check(cudaGraphLaunch(sg.seg[s], impl_->stream), "batch_graph_launch");
                    },
                    [&](int s_begin, int s_end_excl) -> uint32_t {
                        (void)s_end_excl;
                        last_burst_start = s_begin;
                        need_flag_reset = true;
                        cuda_check(cudaMemcpyAsync(impl_->h_cold_miss_pin, impl_->d_cold_miss_flag, 5u * sizeof(uint32_t),
                                                   cudaMemcpyDeviceToHost, impl_->stream), "cold_moe_batch_d2h");
                        cuda_check(cudaStreamSynchronize(impl_->stream), "cold_moe_batch_sync");
                        uint32_t local_first = (impl_->h_cold_miss_pin[0] != 0u) ? impl_->h_cold_miss_pin[4] : 0xFFFFFFFFu;
                        uint32_t first_miss = (tp_size > 1)
                            ? impl_->comm.ctrl.allreduce_min_u32(local_first, tp_rank)
                            : local_first;
                        if (first_miss == 0xFFFFFFFFu) {
                            step_graph_dyn_hits += static_cast<uint64_t>(impl_->h_cold_miss_pin[2]);
                        }
                        return first_miss;
                    },
                    [&](uint32_t first_miss, int s_miss) -> uint32_t {
                        for (int s = 0; s <= s_miss; ++s) {
                            int e_idx = sg.plan.engram_idx[s];
                            if (e_idx >= 0 && !engram_delivered[e_idx]) {
                                deliver_engram_layer(e_idx);
                                engram_delivered[e_idx] = true;
                            }
                        }
                        if (!began_replay_step) {
                            began_replay_step = true;
                            impl_->ingest_cold_dyn_slot_hits();
                            impl_->cold_vram_cache.begin_step();
                        }
                        bool local_ckpt_valid = impl_->cold_ckpt_count > 0u && (size_t)B <= impl_->cold_ckpt_max_rows;
                        bool all_ckpt_valid = (tp_size > 1)
                            ? (impl_->comm.ctrl.allreduce_and_u8(local_ckpt_valid ? 1u : 0u, tp_rank) != 0u)
                            : local_ckpt_valid;
                        uint32_t replay_l = all_ckpt_valid
                            ? ds_cold_moe_safe_checkpoint_layer(
                                  first_miss, kDsColdMoeCkptStride, (uint32_t)cfg.num_hidden_layers,
                                  cfg.topk_src.data(), cfg.topk_src.size())
                            : 0u;
                        if (impl_->d_expert_hit_counts != nullptr && impl_->d_expert_hit_counts_bak != nullptr) {
                            size_t row_off = (size_t)replay_l * (size_t)cfg.n_routed_experts;
                            size_t rem_layers = (size_t)cfg.num_hidden_layers - (size_t)replay_l;
                            cuda_check(cudaMemcpyAsync(impl_->d_expert_hit_counts + row_off,
                                                       impl_->d_expert_hit_counts_bak + row_off,
                                                       rem_layers * (size_t)cfg.n_routed_experts * sizeof(uint64_t),
                                                       cudaMemcpyDeviceToDevice, impl_->stream),
                                       "cold_moe_batch_restore_hits");
                        }
                        if (replay_l > 0u) {
                            size_t cidx = static_cast<size_t>(replay_l / kDsColdMoeCkptStride - 1u);
                            if ((int)replay_l > sg.plan.seg_start[last_burst_start] &&
                                impl_->cold_vram_cache.active() && impl_->b_cold_hits_ckpt != nullptr && impl_->h_cold_hits_ckpt_pin != nullptr) {
                                cuda_check(cudaMemcpyAsync(impl_->h_cold_hits_ckpt_pin, impl_->b_cold_hits_ckpt + cidx,
                                                           sizeof(uint32_t), cudaMemcpyDeviceToHost, impl_->stream),
                                           "cold_moe_batch_d2h_prefix_hits");
                                cuda_check(cudaStreamSynchronize(impl_->stream), "cold_moe_batch_prefix_hits_sync");
                                step_graph_dyn_hits += static_cast<uint64_t>(*impl_->h_cold_hits_ckpt_pin);
                            }
                            cuda_check(cudaMemcpyAsync(impl_->b_streams_a,
                                                       impl_->b_cold_sa_ckpt + cidx * impl_->cold_ckpt_sa_stride,
                                                       (size_t)B * hc * D * sizeof(uint16_t), cudaMemcpyDeviceToDevice, impl_->stream),
                                       "cold_moe_batch_restore_sa_ckpt");
                            cuda_check(cudaMemcpyAsync(impl_->b_hc_pre_b,
                                                       impl_->b_cold_pre_ckpt + cidx * impl_->cold_ckpt_pre_stride,
                                                       (size_t)B * hc * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                                       "cold_moe_batch_restore_pre_ckpt");
                            cudaMemsetAsync(impl_->d_cold_miss_flag + 3, 0, sizeof(uint32_t), impl_->stream);
                            emit_batch_range((int)replay_l, sg.plan.seg_end[s_miss], false, s_miss == sg.n_segs - 1, false, true);
                        } else {
                            cuda_check(cudaMemcpyAsync(impl_->b_hidden, impl_->b_cold_hidden_bak,
                                                       (size_t)B * D * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                                       "cold_moe_batch_restore_hidden");
                            emit_batch_range(0, sg.plan.seg_end[s_miss], true, s_miss == sg.n_segs - 1, false, true);
                        }
                        impl_->collect_eager_cold_dyn_hits();
                        return replay_l;
                    },
                    impl_->cold_moe_max_resumes);
                impl_->cold_moe_dyn_vram_hits += step_graph_dyn_hits;
                impl_->cold_moe_graph_replays += st.replays;
                impl_->cold_moe_graph_segments_resumed += st.segments_resumed;
                impl_->cold_moe_graph_replay_layers += st.replay_layers;
                if (st.replays == 0u && step_graph_dyn_hits > 0u) ++impl_->cold_moe_replays_suppressed;
                ran_graph = true;
                any_seg_ran_graph = false;
                batch_engram_delivered = engram_overlap;
            }
        }
    }
    uint32_t batch_replay_l = 0u;
    if (any_seg_ran_graph && impl_->cold_moe_plan.active()) {
        cuda_check(cudaMemcpyAsync(impl_->h_cold_miss_pin, impl_->d_cold_miss_flag, 5u * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, impl_->stream), "cold_moe_batch_d2h");
        cuda_check(cudaStreamSynchronize(impl_->stream), "cold_moe_batch_sync");
        uint32_t local_first = (impl_->h_cold_miss_pin[0] != 0u) ? impl_->h_cold_miss_pin[4] : 0xFFFFFFFFu;
        uint32_t first_miss = (tp_size > 1)
            ? impl_->comm.ctrl.allreduce_min_u32(local_first, tp_rank)
            : local_first;
        if (first_miss == 0xFFFFFFFFu) {
            const uint32_t dyn_hits = impl_->h_cold_miss_pin[2];
            impl_->cold_moe_dyn_vram_hits += static_cast<uint64_t>(dyn_hits) +
                                             (partial_graph_eager_tail ? static_cast<uint64_t>(impl_->h_cold_miss_pin[3]) : 0ull);
            if (dyn_hits > 0u) ++impl_->cold_moe_replays_suppressed;
        } else {
            impl_->cold_moe_graph_replays++;
            bool local_ckpt_valid = !partial_graph_eager_tail && impl_->cold_ckpt_count > 0u && (size_t)B <= impl_->cold_ckpt_max_rows;
            bool all_ckpt_valid = (tp_size > 1)
                ? (impl_->comm.ctrl.allreduce_and_u8(local_ckpt_valid ? 1u : 0u, tp_rank) != 0u)
                : local_ckpt_valid;
            batch_replay_l = all_ckpt_valid
                ? ds_cold_moe_safe_checkpoint_layer(
                      first_miss, kDsColdMoeCkptStride, (uint32_t)cfg.num_hidden_layers,
                      cfg.topk_src.data(), cfg.topk_src.size())
                : 0u;
            if (impl_->d_expert_hit_counts != nullptr && impl_->d_expert_hit_counts_bak != nullptr) {
                size_t row_off = (size_t)batch_replay_l * (size_t)cfg.n_routed_experts;
                size_t rem_layers = (size_t)cfg.num_hidden_layers - (size_t)batch_replay_l;
                cuda_check(cudaMemcpyAsync(impl_->d_expert_hit_counts + row_off,
                                           impl_->d_expert_hit_counts_bak + row_off,
                                           rem_layers * (size_t)cfg.n_routed_experts * sizeof(uint64_t),
                                           cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_batch_restore_hits");
            }
            if (batch_replay_l > 0u) {
                size_t cidx = static_cast<size_t>(batch_replay_l / kDsColdMoeCkptStride - 1u);
                if (impl_->cold_vram_cache.active() && impl_->b_cold_hits_ckpt != nullptr && impl_->h_cold_hits_ckpt_pin != nullptr) {
                    cuda_check(cudaMemcpyAsync(impl_->h_cold_hits_ckpt_pin, impl_->b_cold_hits_ckpt + cidx,
                                               sizeof(uint32_t), cudaMemcpyDeviceToHost, impl_->stream),
                               "cold_moe_batch_d2h_prefix_hits");
                    cuda_check(cudaStreamSynchronize(impl_->stream), "cold_moe_batch_prefix_hits_sync");
                    impl_->cold_moe_dyn_vram_hits += static_cast<uint64_t>(*impl_->h_cold_hits_ckpt_pin);
                }
                cuda_check(cudaMemcpyAsync(impl_->b_streams_a,
                                           impl_->b_cold_sa_ckpt + cidx * impl_->cold_ckpt_sa_stride,
                                           (size_t)B * hc * D * sizeof(uint16_t), cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_batch_restore_sa_ckpt");
                cuda_check(cudaMemcpyAsync(impl_->b_hc_pre_b,
                                           impl_->b_cold_pre_ckpt + cidx * impl_->cold_ckpt_pre_stride,
                                           (size_t)B * hc * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_batch_restore_pre_ckpt");
                cudaMemsetAsync(impl_->d_cold_miss_flag + 3, 0, sizeof(uint32_t), impl_->stream);
            } else {
                cuda_check(cudaMemcpyAsync(impl_->b_hidden, impl_->b_cold_hidden_bak,
                                           (size_t)B * D * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream),
                           "cold_moe_batch_restore_hidden");
            }
            ran_graph = false;
        }
    }
    if (!ran_graph) {
        if (impl_->cold_moe_plan.active()) {
            impl_->ingest_cold_dyn_slot_hits();
            impl_->cold_vram_cache.begin_step();
            impl_->sync_cold_vram_cache_dir_async();
        }
        emit_batch_range((int)batch_replay_l, cfg.num_hidden_layers, batch_replay_l == 0u, true, !batch_engram_delivered, true);
        if (impl_->cold_vram_cache.active()) {
            impl_->collect_eager_cold_dyn_hits();
        }
    }
    impl_->maybe_flush_expert_profile(false);
    if (impl_->batch_chained_active) {
        impl_->dspark_batch_precommitted_B = 0;
        return;
    }

    auto mark_batch_precommit = [&]() {
        auto& ds = impl_->dspark;
        impl_->dspark_batch_precommitted_B = 0;
        if ((impl_->lm_head_tp || !(tp_size > 1 && tp_rank > 0)) &&
            (tp_size <= 1 || tp_rank == 0 || ds.tp_sharded) &&
            ds.loaded && ds.b_precommit_kv != nullptr && impl_->shexp_stream != nullptr && impl_->b_shexp_xh != nullptr &&
            B > 0 && B <= (int)Impl::kPrecommitCap && ds.fc.is_exl3() && ds.fc.cols <= 3u * (uint32_t)D && ds.n_swa > 0 &&
            (impl_->lm_head.rows / 128u) >= 48u && h_slots != nullptr && h_positions != nullptr) {
            bool all_wkv_exl3 = true;
            for (int il = 0; il < ds.num_layers; ++il) {
                if (!ds.layers[(size_t)il].wkv.is_exl3()) { all_wkv_exl3 = false; break; }
            }
            if (all_wkv_exl3) {
                impl_->dspark_batch_precommitted_B = B;
                std::memcpy(impl_->dspark_batch_precommitted_slots, h_slots, (size_t)B * sizeof(int32_t));
                std::memcpy(impl_->dspark_batch_precommitted_pos, h_positions, (size_t)B * sizeof(int32_t));
            }
        }
    };
    if (tp_size > 1 && tp_rank > 0) {
        cuda_check(cudaStreamSynchronize(impl_->stream), "batch_worker_sync");
        impl_->check_rdma_ok();
        mark_batch_precommit();
        return;
    }
    cuda_check(cudaMemcpyAsync(h_out_tokens, impl_->b_argmax, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream), "copy_batch_argmax");
    cuda_check(cudaStreamSynchronize(impl_->stream), "batch_sync");
    impl_->check_rdma_ok();
    mark_batch_precommit();
}

void DeepSeekV41Model::enable_imatrix_capture(bool enable) {
    if (enable) throw std::runtime_error("--dump-imatrix is not supported for DeepSeek GGUF models");
}

void DeepSeekV41Model::save_imatrix(const std::string& path) const {
    (void)path;
    throw std::runtime_error("--dump-imatrix is not supported for DeepSeek GGUF models");
}

void DeepSeekV41Model::set_expert_pool(ExpertPoolClient* pool, int deadline_ms) {
    impl_->expert_pool = pool;
    impl_->expert_pool_deadline_ms = (deadline_ms > 0) ? deadline_ms : kExpertPoolDefaultDeadlineMs;
    if (impl_->expert_pool != nullptr) {
        impl_->graphs_disabled = true;
    }
}

std::string DeepSeekV41Model::expert_pool_quant_format() const {
    if (!impl_ || impl_->layers.empty()) return "exl3";
    return impl_->layers[0].ffn_gate_exps.is_exl3() ? "exl3" : "gguf";
}

bool DeepSeekV41Model::eval_routed_experts(
    int layer_idx, int T, int K,
    const uint16_t* act_bf16, const int32_t* ids, const float* weights,
    uint16_t* out_bf16) {
    if (!impl_ || !act_bf16 || !ids || !weights || !out_bf16) return false;
    if (layer_idx < 0 || layer_idx >= static_cast<int>(impl_->layers.size())) return false;
    if (T <= 0 || T > max_batch_tokens || K <= 0 || K != cfg.num_experts_per_tok) return false;
    if (tp_size > 1 || impl_->cold_moe_plan.active()) return false;
    const auto& lw = impl_->layers[static_cast<size_t>(layer_idx)];
    if (!lw.ffn_gate_exps.is_exl3() || lw.ffn_gate_exps.groups == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->expert_pool_eval_mu);
    const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
    const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
    impl_->h_pool_f32.resize(act_elems);
    for (size_t i = 0; i < act_elems; ++i) {
        impl_->h_pool_f32[i] = Impl::ds_bf16_to_f32(act_bf16[i]);
    }
    cuda_check(cudaMemcpyAsync(impl_->b_norm, impl_->h_pool_f32.data(), act_elems * sizeof(float), cudaMemcpyHostToDevice, impl_->stream), "ep_eval_h2d_norm");
    cuda_check(cudaMemsetAsync(impl_->b_sub_out, 0, act_elems * sizeof(float), impl_->stream), "ep_eval_zero_sub");
    cuda_check(cudaMemcpyAsync(impl_->b_topk_ids, ids, route_elems * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream), "ep_eval_h2d_ids");
    cuda_check(cudaMemcpyAsync(impl_->b_topk_w, weights, route_elems * sizeof(float), cudaMemcpyHostToDevice, impl_->stream), "ep_eval_h2d_wts");
    bool act_is_f16_xh = false;
    cuda_exl3::Exl3ParitySplit parity_split{};
    bool has_parity = Impl::make_parity_split(lw, parity_split);
    cuda_exl3::launch_exl3_moe_gate_up_swiglu(
        impl_->b_norm,
        lw.ffn_gate_exps.ptr, lw.ffn_gate_exps.exl3_suh, lw.ffn_gate_exps.exl3_svh,
        lw.ffn_gate_exps.exl3_bits, lw.ffn_gate_exps.group_stride_bytes,
        lw.ffn_up_exps.ptr, lw.ffn_up_exps.exl3_suh, lw.ffn_up_exps.exl3_svh,
        lw.ffn_up_exps.exl3_bits, lw.ffn_up_exps.group_stride_bytes,
        impl_->b_topk_ids, impl_->b_exl3_xh, impl_->b_ffn_act,
        static_cast<uint32_t>(T), static_cast<uint32_t>(K), lw.ffn_gate_exps.rows, lw.ffn_gate_exps.cols,
        lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, cfg.swiglu_clamp_exp, impl_->stream,
        impl_->b_ffn_gate, impl_->b_ffn_up, nullptr, &act_is_f16_xh, false,
        false, nullptr, has_parity ? &parity_split : nullptr,
        lw.ffn_gate_exps.exl3_exp_bits_x2, lw.ffn_gate_exps.exl3_exp_offsets,
        lw.ffn_up_exps.exl3_exp_bits_x2, lw.ffn_up_exps.exl3_exp_offsets);
    cuda_exl3::launch_exl3_moe_down_accum(
        impl_->b_ffn_act,
        lw.ffn_down_exps.ptr, lw.ffn_down_exps.exl3_suh, lw.ffn_down_exps.exl3_svh,
        lw.ffn_down_exps.exl3_bits, lw.ffn_down_exps.group_stride_bytes,
        impl_->b_topk_ids, impl_->b_topk_w, impl_->b_exl3_xh, impl_->b_sub_out,
        static_cast<uint32_t>(T), static_cast<uint32_t>(K), lw.ffn_down_exps.rows, lw.ffn_down_exps.cols,
        lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count, impl_->stream,
        (lw.ffn_gate_exps.is_exl3_mixed() && lw.ffn_up_exps.is_exl3_mixed()) || lw.ffn_gate_exps.exl3_bits == lw.ffn_up_exps.exl3_bits, act_is_f16_xh,
        nullptr, has_parity ? &parity_split : nullptr,
        false, lw.ffn_down_exps.exl3_exp_bits_x2, lw.ffn_down_exps.exl3_exp_offsets);
    cuda_check(cudaMemcpyAsync(impl_->h_pool_f32.data(), impl_->b_sub_out, act_elems * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream), "ep_eval_d2h_sub");
    cuda_check(cudaStreamSynchronize(impl_->stream), "ep_eval_sync");
    for (size_t i = 0; i < act_elems; ++i) {
        out_bf16[i] = Impl::ds_f32_to_bf16(impl_->h_pool_f32[i]);
    }
    return true;
}

}
