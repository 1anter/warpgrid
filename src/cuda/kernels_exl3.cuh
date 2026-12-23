#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {
namespace cuda_exl3 {

void launch_hadamard128_pre(const float* x, const uint16_t* suh_f16, float* xh,
                            uint32_t M, uint32_t K, cudaStream_t stream);

void launch_hadamard128_pre_bf16_to_f16(const uint16_t* x_bf16, const uint16_t* suh_f16, uint16_t* xh_f16,
                                        uint32_t M, uint32_t K, cudaStream_t stream);

void launch_rmsnorm_hadamard128_pre_f16(const float* x, const float* norm_w,
                                        const uint16_t* suh_f16, uint16_t* xh_f16,
                                        float* out_norm,
                                        uint32_t M, uint32_t K, float eps,
                                        cudaStream_t stream);

void launch_rmsnorm_hadamard128_pre_dual_f16(const float* x, const float* norm_w,
                                             const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                             uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                             float* out_norm,
                                             uint32_t M, uint32_t K, float eps,
                                             cudaStream_t stream);

void launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(const uint16_t* streams_bf16, const float* pre_w,
                                                    const float* norm_w,
                                                    const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                                    uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                                    float* out_norm,
                                                    uint32_t M, uint32_t K, uint32_t hc, float eps,
                                                    cudaStream_t stream,
                                                    uint16_t* out_norm_bf16 = nullptr);

bool launch_exl3_gemv_to_rdma_bf16_signal(const float* x, const uint8_t* trellis,
                                          const uint16_t* suh_f16, const uint16_t* svh_f16,
                                          float* xh_scratch,
                                          uint16_t* send_arena, uint32_t slot_elems, uint32_t slot_mask,
                                          uint32_t* d_seq_counter, uint32_t* ctrl_elems, uint32_t* ctrl_doorbell,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                          cudaStream_t stream, bool n_major = false,
                                          bool x_is_xh_f16 = false);

void launch_exl3_gemv(const float* x, const uint8_t* trellis,
                      const uint16_t* suh_f16, const uint16_t* svh_f16,
                      float* xh_scratch, float* y,
                      uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                      cudaStream_t stream, bool n_major = false);

void launch_exl3_gemv_from_bf16(const uint16_t* x_bf16, const uint8_t* trellis,
                                const uint16_t* suh_f16, const uint16_t* svh_f16,
                                float* xh_scratch, float* y,
                                uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                cudaStream_t stream, bool n_major = false);

void preallocate_exl3_scratch(size_t splitk_elems, size_t moe_meta_elems, cudaStream_t stream);

void launch_exl3_gemv_from_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                  const uint16_t* svh_f16, float* y,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                  cudaStream_t stream, bool n_major = false);

void launch_exl3_gemv_to_bf16(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y_f32_scratch, uint16_t* y_bf16,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                              cudaStream_t stream, bool n_major = false);

void launch_exl3_prefill_dense_f16_to_f32(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, float* y,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                          cudaStream_t stream, bool beta_add = false);

void launch_exl3_prefill_dense_f16_to_bf16(const uint16_t* xh_f16, const uint8_t* trellis,
                                           const uint16_t* svh_f16, uint16_t* y_bf16,
                                           uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                           cudaStream_t stream, bool beta_add = false, bool n_major = false);
void clear_exl3_fp8_dense_scale_cache();

void launch_exl3_swiglu(const float* gate, const float* up, float* out,
                        uint32_t n, float clamp, cudaStream_t stream);

void launch_exl3_swiglu_hadamard128_pre_f16(const float* gate, const float* up,
                                            const uint16_t* suh_f16, uint16_t* xh_f16,
                                            uint32_t M, uint32_t K, float clamp, cudaStream_t stream);

void launch_exl3_dense_gate_up_swiglu(const float* x,
                                      const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh, uint32_t gate_bits,
                                      const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint32_t up_bits,
                                      float* xh_scratch, float* gate_tmp, float* up_tmp, float* out_act,
                                      uint32_t M, uint32_t N, uint32_t K, float clamp, cudaStream_t stream,
                                      bool n_major = false);

void launch_exl3_dense_gate_up_swiglu_from_xh_f16(const uint16_t* xh_g_f16, const uint16_t* xh_u_f16,
                                                  const uint8_t* gate_trellis, const uint16_t* gate_svh, uint32_t gate_bits,
                                                  const uint8_t* up_trellis, const uint16_t* up_svh, uint32_t up_bits,
                                                  float* gate_tmp, float* up_tmp, float* out_act,
                                                  uint32_t M, uint32_t N, uint32_t K, float clamp, cudaStream_t stream,
                                                  bool n_major = false,
                                                  const uint16_t* down_suh = nullptr, bool* out_act_is_f16_xh = nullptr);

void launch_exl3_dual_dense(const float* x,
                            const uint8_t* a_trellis, const uint16_t* a_suh, const uint16_t* a_svh, uint32_t a_bits, uint32_t N_a,
                            const uint8_t* b_trellis, const uint16_t* b_suh, const uint16_t* b_svh, uint32_t b_bits, uint32_t N_b,
                            float* xh_scratch, float* out_a, float* out_b,
                            uint32_t M, uint32_t K, cudaStream_t stream,
                            bool n_major = false);

void launch_exl3_dual_dense_from_xh_f16(const uint16_t* xh_a_f16, const uint16_t* xh_b_f16,
                                        const uint8_t* a_trellis, const uint16_t* a_svh, uint32_t a_bits, uint32_t N_a,
                                        const uint8_t* b_trellis, const uint16_t* b_svh, uint32_t b_bits, uint32_t N_b,
                                        float* out_a, float* out_b,
                                        uint32_t M, uint32_t K, cudaStream_t stream,
                                        bool n_major = false);

void launch_exl3_grouped_gemv(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y,
                              uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                              uint32_t bits, uint32_t group_stride_bytes,
                              cudaStream_t stream,
                              const uint16_t* next_suh = nullptr, bool* out_is_f16_xh = nullptr);

void launch_exl3_grouped_gemv_from_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, float* y,
                                          uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                          uint32_t bits, uint32_t group_stride_bytes,
                                          cudaStream_t stream);

// Prefill fused grouped GEMM (M >= 32): reads FP16 Hadamard input xh_f16, multiplies by next_suh,
// applies FWHT-128, and writes FP16 Hadamard input out_xh_f16 directly for the next EXL3 linear (e.g. wo_a -> wo_b).
void launch_exl3_grouped_gemv_from_xh_f16_to_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                                    const uint16_t* svh_f16, const uint16_t* next_suh_f16,
                                                    uint16_t* out_xh_f16,
                                                    uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                                    uint32_t bits, uint32_t group_stride_bytes,
                                                    cudaStream_t stream);

// Fused decode router (sqrt-softplus + bias + top-k + optional top-p pruning) + MoE expert slot grouping (T <= 32, E <= 512).
// Populates topk_ids, topk_w, and internal EXL3 MoE grouping scratch so launch_exl3_moe_gate_up_swiglu can pass reuse_group_meta=true.
void launch_exl3_router_topk_group_slots(const float* logits, const float* bias,
                                         int32_t* out_ids, float* out_w,
                                         uint32_t T, uint32_t E, uint32_t top_k,
                                         uint32_t has_bias, float route_scale,
                                         uint32_t e_start, uint32_t e_count,
                                         cudaStream_t stream,
                                         float router_top_p = 1.0f, uint32_t router_min_k = 0u,
                                         const uint8_t* row_active = nullptr);

struct Exl3FoldedShexp {
    const uint8_t* gate_trellis = nullptr;
    const uint16_t* gate_suh = nullptr;
    const uint16_t* gate_svh = nullptr;
    const uint8_t* up_trellis = nullptr;
    const uint16_t* up_suh = nullptr;
    const uint16_t* up_svh = nullptr;
    const uint8_t* down_trellis = nullptr;
    const uint16_t* down_suh = nullptr;
    const uint16_t* down_svh = nullptr;
    uint32_t gate_bits = 0u;
    uint32_t up_bits = 0u;
    uint32_t down_bits = 0u;
    float swiglu_clamp = 0.0f;
};

struct Exl3ParitySplit {
    const uint8_t* gate_trellis_odd = nullptr;
    const uint16_t* gate_svh_odd = nullptr;
    uint32_t gate_stride_odd = 0u;
    const uint8_t* up_trellis_odd = nullptr;
    const uint16_t* up_svh_odd = nullptr;
    uint32_t up_stride_odd = 0u;
    const uint8_t* down_trellis_odd = nullptr;
    const uint16_t* down_suh_odd = nullptr;
    uint32_t down_stride_odd = 0u;
    uint32_t odd_inter = 0u;
};

void launch_exl3_moe_gate_up_swiglu(const float* x,
                                    const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh, uint32_t gate_bits, uint32_t gate_stride_bytes,
                                    const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint32_t up_bits, uint32_t up_stride_bytes,
                                    const int32_t* topk_ids,
                                    float* xh_scratch, float* out_act,
                                    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                    uint32_t e_start, uint32_t e_count, float clamp,
                                    cudaStream_t stream,
                                    float* gate_tmp = nullptr, float* up_tmp = nullptr,
                                    const uint16_t* down_suh = nullptr, bool* out_act_is_f16_xh = nullptr,
                                    bool reuse_group_meta = false,
                                    bool x_is_bf16 = false,
                                    const Exl3FoldedShexp* folded_shexp = nullptr,
                                    const Exl3ParitySplit* parity = nullptr,
                                    const uint8_t* gate_exp_bits_x2 = nullptr,
                                    const uint64_t* gate_exp_offsets = nullptr,
                                    const uint8_t* up_exp_bits_x2 = nullptr,
                                    const uint64_t* up_exp_offsets = nullptr);

void launch_exl3_moe_w1_clamped_relu2(
    const uint16_t* x_bf16,
    const uint8_t* w1_trellis, const uint16_t* w1_suh, const uint16_t* w1_svh,
    uint32_t w1_bits, uint32_t w1_stride_bytes,
    const int32_t* topk_ids,
    float* xh_scratch, uint16_t* out_xh_f16,
    const uint16_t* w2_suh,
    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t e_start, uint32_t e_count, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* d_exp_bits_x2 = nullptr, const uint64_t* d_exp_offsets = nullptr,
    const uint32_t* d_exp_inter = nullptr, const uint64_t* d_exp_inter_offsets = nullptr);

void launch_exl3_moe_down_accum(const float* act,
                                const uint8_t* down_trellis, const uint16_t* down_suh, const uint16_t* down_svh,
                                uint32_t down_bits, uint32_t down_stride_bytes,
                                const int32_t* topk_ids, const float* topk_w,
                                float* xh_scratch, float* out_hidden,
                                uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                uint32_t e_start, uint32_t e_count,
                                cudaStream_t stream,
                                bool reuse_group_meta = false,
                                bool act_is_f16_xh = false,
                                const Exl3FoldedShexp* folded_shexp = nullptr,
                                const Exl3ParitySplit* parity = nullptr,
                                bool unreduced_slots = false,
                                const uint8_t* d_exp_bits_x2 = nullptr, const uint64_t* d_exp_offsets = nullptr,
                                const uint32_t* d_exp_inter = nullptr, const uint64_t* d_exp_inter_offsets = nullptr);

// Prefill fast path (T > 32, e_count <= 512): accumulates weighted MoE down directly into BF16 out_hidden via BF16x2 atomicAdd.
void launch_exl3_moe_down_accum_bf16(const float* act,
                                     const uint8_t* down_trellis, const uint16_t* down_suh, const uint16_t* down_svh,
                                     uint32_t down_bits, uint32_t down_stride_bytes,
                                     const int32_t* topk_ids, const float* topk_w,
                                     float* xh_scratch, uint16_t* out_hidden_bf16,
                                     uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                     uint32_t e_start, uint32_t e_count,
                                     cudaStream_t stream,
                                     bool reuse_group_meta = false,
                                     bool act_is_f16_xh = false,
                                     const Exl3ParitySplit* parity = nullptr);

// Quantize EXL3 rotated matrix W_inner into coalesced INT4-128 draft format (zero temp VRAM).
void launch_exl3_dequant_to_q4_128(const uint8_t* trellis, uint32_t bits,
                                   uint8_t* out_q4, uint16_t* out_sc_f16,
                                   uint32_t N, uint32_t K, cudaStream_t stream);

// Fused Hadamard-128 + suh + symmetric INT8 quantization (even/odd packed for Q4_128 dp4a GEMV).
void launch_exl3_hadamard128_pre_i8(const float* x, const uint16_t* suh_f16,
                                    int32_t* out_x_i8_eo, float* out_x_sc, int32_t* out_x_sum,
                                    uint32_t M, uint32_t K, cudaStream_t stream);

// Coalesced INT4-128 dp4a GEMV in Hadamard-rotated basis with fused output Hadamard-128 + svh.
void launch_exl3_q4_128_dp4a_gemv(const int32_t* x_i8_eo, const float* x_sc, const int32_t* x_sum,
                                  const uint8_t* w_q4, const uint16_t* w_sc_f16, const uint16_t* svh_f16,
                                  float* out, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream);

int set_exl3_moe_fp8_override(int mode);

}
}
