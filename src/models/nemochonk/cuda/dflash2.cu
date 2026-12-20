#include "models/nemochonk/cuda/dflash2.cuh"
#include "cuda/kernels_exl3.cuh"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ink {

void NemoChonkDFlash2Cuda::lm_head_f32(const __nv_bfloat16* X, float* Y, int M, cudaStream_t st) {
    const int D = cfg.hidden_size;
    if (target_lm_exl3_trellis) {
        cuda_exl3::launch_exl3_gemv_from_bf16(
            reinterpret_cast<const uint16_t*>(X), target_lm_exl3_trellis, target_lm_exl3_suh, target_lm_exl3_svh,
            d_exl3_xh, Y, (uint32_t)M, (uint32_t)hot_vocab, (uint32_t)D, (uint32_t)target_lm_exl3_bits, st,
            target_lm_exl3_n_major);
        return;
    }
    if (target_lm_fp8 && (target_lm_scale_f32 || target_lm_scale_u8)) {
        launch_nemochonk_mxfp8_linear_f32(
            X, target_lm_fp8, target_lm_scale_f32, target_lm_scale_u8,
            Y, M, hot_vocab, D, st);
        return;
    }
    if (!target_lm_bf16) {
        throw std::runtime_error("NemoChonk DFlash2: target lm_head has no supported weight pointer");
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t s = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        hot_vocab, M, D,
        &alpha,
        target_lm_bf16, CUDA_R_16BF, D,
        X, CUDA_R_16BF, D,
        &beta,
        Y, CUDA_R_32F, hot_vocab,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("NemoChonkDF2 cuBLAS error: " + std::to_string((int)s));
    }
}

void NemoChonkDFlash2Cuda::load(
    const std::string& df2_dir,
    const __nv_bfloat16* embed_bf16,
    const __nv_bfloat16* lm_bf16,
    const uint8_t* lm_fp8,
    const float* lm_scale_f32,
    const uint8_t* lm_scale_u8,
    int vocab_size,
    int vocab_local,
    int target_dim,
    int max_seq_len,
    cublasHandle_t shared_cublas,
    cudaStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots,
    const uint8_t* lm_exl3_trellis,
    const uint16_t* lm_exl3_suh,
    const uint16_t* lm_exl3_svh,
    int lm_exl3_bits,
    bool lm_exl3_n_major) {
    target_lm_bf16 = lm_bf16;
    target_lm_fp8 = lm_fp8;
    target_lm_scale_f32 = lm_scale_f32;
    target_lm_scale_u8 = lm_scale_u8;
    target_lm_exl3_trellis = lm_exl3_trellis;
    target_lm_exl3_suh = lm_exl3_suh;
    target_lm_exl3_svh = lm_exl3_svh;
    target_lm_exl3_bits = lm_exl3_bits;
    target_lm_exl3_n_major = lm_exl3_n_major;
    target_vocab_size = vocab_size;
    target_vocab_local = (vocab_local > 0) ? vocab_local : vocab_size;
    cublas = shared_cublas;
    stream = shared_stream;
    max_slots = std::max(1, n_slots);

    const bool has_exl3_lm = (target_lm_exl3_trellis != nullptr && target_lm_exl3_suh != nullptr &&
                              target_lm_exl3_svh != nullptr && target_lm_exl3_bits > 0);
    const bool has_fp8_lm = (target_lm_fp8 != nullptr && (target_lm_scale_f32 != nullptr || target_lm_scale_u8 != nullptr));
    if (!has_exl3_lm && !has_fp8_lm && target_lm_bf16 == nullptr) {
        throw std::runtime_error("NemoChonk DFlash2: target lm_head has no BF16, MXFP8, or EXL3 weight");
    }

    int req_hot = 65536;
    if (const char* ev = std::getenv("WARPGRID_DF2_HOT_VOCAB"); ev) {
        req_hot = std::atoi(ev);
    }
    hot_vocab = nemochonk_dflash2_tp_hot_vocab_size(vocab_size, vocab_local, req_hot);
    if (has_exl3_lm) {
        if (target_lm_exl3_n_major && hot_vocab >= 16) {
            hot_vocab = (hot_vocab / 16) * 16;
        } else {
            hot_vocab = target_vocab_local;
        }
    }

    DFlash2CudaLoadOptions opts;
    opts.df2_dir = df2_dir;
    opts.defaults = DFlash2Config::nemochonk_defaults();
    opts.expected_hidden_size = target_dim;
    opts.target_vocab_size = vocab_size;
    opts.max_seq_len = max_seq_len;
    opts.cublas = shared_cublas;
    opts.stream = shared_stream;
    opts.max_ctx_chunk = max_ctx_chunk;
    opts.ctx_cap_limit = 256;
    opts.n_slots = n_slots;
    opts.target_embed_bf16 = embed_bf16;
    opts.max_graph_block = 16;

    DFlash2CudaTargetHooks hooks;
    hooks.lm_head_and_topk = [this](const __nv_bfloat16* d_x, int nd, float* d_top_v, int32_t* d_top_i, cudaStream_t st) {
        lm_head_f32(d_x, d_logits_f32, nd, st);
        dflash2_cuda::launch_topk_f32(d_logits_f32, d_top_v, d_top_i, nullptr, nd, hot_vocab, cfg.selector_top_k, st);
    };

    engine.use_cuda_graph = use_cuda_graph;
    engine.load(opts, std::move(hooks));
    cfg = engine.cfg;
    swa_window = engine.swa_window;
    max_kv_cap = engine.max_kv_cap;
    use_cuda_graph = engine.use_cuda_graph;

    d_logits_f32 = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * (size_t)cfg.block_size * (size_t)hot_vocab));
    if (has_exl3_lm) {
        d_exl3_xh = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * (size_t)cfg.block_size * (size_t)cfg.hidden_size));
    }

    loaded = true;
    fprintf(stderr,
            "[warpgrid] NemoChonk DFlash2 CUDA loaded (%d layers, D=%d, I=%d, H=%d/%d, block=%d, mask=%d, conv_k=%d, top_k=%d, hot_vocab=%d, swa_srv=%d)\n",
            cfg.num_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_heads, cfg.num_kv_heads,
            cfg.block_size, cfg.mask_token_id, cfg.conv_kernel_size, cfg.selector_top_k, hot_vocab, swa_window);
}

void NemoChonkDFlash2Cuda::reset_slot(int slot_id) {
    engine.reset_slot(slot_id);
}

void NemoChonkDFlash2Cuda::store_context_kv(
    const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    engine.store_context_kv(aux_taps, aux_stride, T, start_pos, slot_id);
}

int NemoChonkDFlash2Cuda::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    engine.use_cuda_graph = use_cuda_graph;
    return engine.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
}

}
