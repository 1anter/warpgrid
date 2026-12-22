#include "models/nemochonk/rocm/dflash2.hpp"
#include "rocm/kernels_exl3.hpp"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ink {

void NemoChonkDFlash2Rocm::lm_head_f32(const __hip_bfloat16* X, float* Y, int M, hipStream_t st) {
    const int D = cfg.hidden_size;
    if (target_lm_exl3_trellis && target_lm_exl3_bits_x2 > 0u) {
        if (!d_lm_exl3_xh) {
            d_lm_exl3_xh = reinterpret_cast<uint16_t*>(engine.gpu_alloc((size_t)cfg.block_size * (size_t)D * sizeof(uint16_t)));
        }
        rocm_exl3::launch_hadamard128_pre_bf16_to_f16(
            reinterpret_cast<const uint16_t*>(X), target_lm_exl3_suh, d_lm_exl3_xh,
            (uint32_t)M, (uint32_t)D, st);
        rocm_exl3::launch_exl3_gemv_from_xh_f16(
            d_lm_exl3_xh, target_lm_exl3_trellis, target_lm_exl3_svh, Y,
            (uint32_t)M, (uint32_t)hot_vocab, (uint32_t)D, target_lm_exl3_bits_x2, st, false, false);
        return;
    }
    if (target_lm_fp8 && (target_lm_scale_f32 || target_lm_scale_u8)) {
        launch_nemochonk_mxfp8_linear_f32(
            X, target_lm_fp8, target_lm_scale_f32, target_lm_scale_u8,
            Y, M, hot_vocab, D, st);
        return;
    }
    if (!target_lm_bf16) {
        throw std::runtime_error("NemoChonk DFlash2 ROCm: target lm_head has no supported weight pointer");
    }
    if (M >= 1 && M <= 8) {
        launch_nemochonk_bf16_linear_f32(X, target_lm_bf16, Y, M, hot_vocab, D, st);
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    hipblasStatus_t s = hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        hot_vocab, M, D,
        &alpha,
        target_lm_bf16, HIP_R_16BF, D,
        X, HIP_R_16BF, D,
        &beta,
        Y, HIP_R_32F, hot_vocab,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    if (s != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("NemoChonkDF2 hipBLAS error: " + std::to_string((int)s));
    }
}

void NemoChonkDFlash2Rocm::load(
    const std::string& df2_dir,
    const __hip_bfloat16* embed_bf16,
    const __hip_bfloat16* lm_bf16,
    const uint8_t* lm_fp8,
    const float* lm_scale_f32,
    const uint8_t* lm_scale_u8,
    int vocab_size,
    int target_dim,
    int max_seq_len,
    hipblasHandle_t shared_hipblas,
    hipStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots) {
    target_lm_bf16 = lm_bf16;
    target_lm_fp8 = lm_fp8;
    target_lm_scale_f32 = lm_scale_f32;
    target_lm_scale_u8 = lm_scale_u8;
    target_vocab_size = vocab_size;
    hipblas = shared_hipblas;
    stream = shared_stream;
    max_slots = std::max(1, n_slots);

    int req_hot = 65536;
    if (const char* ev = std::getenv("WARPGRID_DF2_HOT_VOCAB"); ev) {
        req_hot = std::atoi(ev);
    }
    hot_vocab = nemochonk_dflash2_hot_vocab_size(vocab_size, req_hot);

    DFlash2RocmLoadOptions opts;
    opts.df2_dir = df2_dir;
    opts.defaults = DFlash2Config::nemochonk_defaults();
    opts.expected_hidden_size = target_dim;
    opts.target_vocab_size = vocab_size;
    opts.max_seq_len = max_seq_len;
    opts.hipblas = shared_hipblas;
    opts.stream = shared_stream;
    opts.max_ctx_chunk = max_ctx_chunk;
    opts.ctx_cap_limit = 256;
    opts.n_slots = n_slots;
    opts.target_embed_bf16 = embed_bf16;
    opts.max_graph_block = 16;

    DFlash2RocmTargetHooks hooks;
    hooks.lm_head_and_topk = [this](const __hip_bfloat16* d_x, int nd, float* d_top_v, int32_t* d_top_i, hipStream_t st) {
        lm_head_f32(d_x, d_logits_f32, nd, st);
        dflash2_rocm::launch_topk_f32(d_logits_f32, d_top_v, d_top_i, nullptr, nd, hot_vocab, cfg.selector_top_k, st);
    };

    engine.use_hip_graph = use_hip_graph;
    engine.load(opts, std::move(hooks));
    cfg = engine.cfg;
    swa_window = engine.swa_window;
    max_kv_cap = engine.max_kv_cap;
    use_hip_graph = engine.use_hip_graph;

    d_logits_f32 = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * (size_t)cfg.block_size * (size_t)hot_vocab));

    loaded = true;
    fprintf(stderr,
            "[warpgrid] NemoChonk DFlash2 ROCm loaded (%d layers, block=%d, mask=%d, conv_k=%d, top_k=%d, hot_vocab=%d, swa_srv=%d)\n",
            cfg.num_layers, cfg.block_size, cfg.mask_token_id, cfg.conv_kernel_size, cfg.selector_top_k, hot_vocab, swa_window);
}

void NemoChonkDFlash2Rocm::reset_slot(int slot_id) {
    engine.reset_slot(slot_id);
}

void NemoChonkDFlash2Rocm::preallocate_exl3_lm_head_scratch() {
    if (!loaded || !target_lm_exl3_trellis || target_lm_exl3_bits_x2 == 0u) return;
    if (!d_lm_exl3_xh) {
        d_lm_exl3_xh = reinterpret_cast<uint16_t*>(engine.gpu_alloc((size_t)cfg.block_size * (size_t)cfg.hidden_size * sizeof(uint16_t)));
    }
    const uint32_t max_nd = (uint32_t)std::max(1, cfg.block_size - 1);
    rocm_exl3::preallocate_exl3_gemv_scratch(max_nd, (uint32_t)hot_vocab, (uint32_t)cfg.hidden_size);
}

void NemoChonkDFlash2Rocm::store_context_kv(
    const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    engine.store_context_kv(aux_taps, aux_stride, T, start_pos, slot_id);
}

int NemoChonkDFlash2Rocm::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    engine.use_hip_graph = use_hip_graph;
    return engine.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
}

}
