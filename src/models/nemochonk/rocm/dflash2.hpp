#pragma once
#include "dflash2/rocm/engine.hpp"
#include "models/nemochonk/config.hpp"
#include "models/nemochonk/rocm/kernels.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdint>
#include <string>

namespace ink {

class NemoChonkDFlash2Rocm {
public:
    DFlash2RocmEngine engine;
    hipblasHandle_t hipblas = nullptr;
    hipStream_t stream = nullptr;

    const __hip_bfloat16* target_lm_bf16 = nullptr;
    const uint8_t* target_lm_fp8 = nullptr;
    const float* target_lm_scale_f32 = nullptr;
    const uint8_t* target_lm_scale_u8 = nullptr;
    const uint8_t* target_lm_exl3_trellis = nullptr;
    const uint16_t* target_lm_exl3_suh = nullptr;
    const uint16_t* target_lm_exl3_svh = nullptr;
    uint32_t target_lm_exl3_bits_x2 = 0;
    uint16_t* d_lm_exl3_xh = nullptr;
    int target_vocab_size = 262144;

    NemoChonkDFlash2Config cfg;
    int hot_vocab = 65536;
    int swa_window = 0;
    int max_kv_cap = 0;
    int max_slots = 1;
    bool loaded = false;
    bool use_hip_graph = true;

    float* d_logits_f32 = nullptr;

    ~NemoChonkDFlash2Rocm() = default;

    void load(const std::string& df2_dir,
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
              int n_slots);

    void reset_slot(int slot_id);
    void preallocate_exl3_lm_head_scratch();
    void store_context_kv(const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    int draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                     const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);

private:
    void lm_head_f32(const __hip_bfloat16* X, float* Y, int M, hipStream_t st);
};

}
