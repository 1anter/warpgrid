#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {
namespace rocm_exl3 {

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
    uint32_t gate_bits_x2 = 0u;
    uint32_t up_bits_x2 = 0u;
    uint32_t down_bits_x2 = 0u;
    float swiglu_clamp = 0.0f;
};

void launch_hadamard128_pre(const float* x, const uint16_t* suh_f16, float* xh,
                            uint32_t M, uint32_t K, hipStream_t stream);

void launch_hadamard128_pre_f16(const float* x, const uint16_t* suh_f16, uint16_t* xh_f16,
                                uint32_t M, uint32_t K, hipStream_t stream);

void launch_hadamard128_pre_dual_f16(const float* x, const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                     uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                     uint32_t M, uint32_t K, hipStream_t stream);

void launch_hadamard128_pre_bf16_to_f16(const uint16_t* x_bf16, const uint16_t* suh_f16, uint16_t* xh_f16,
                                        uint32_t M, uint32_t K, hipStream_t stream);

void launch_rmsnorm_hadamard128_pre_f16(const float* x, const float* norm_w,
                                        const uint16_t* suh_f16, uint16_t* xh_f16,
                                        float* out_norm,
                                        uint32_t M, uint32_t K, float eps,
                                        hipStream_t stream);

void launch_rmsnorm_hadamard128_pre_dual_f16(const float* x, const float* norm_w,
                                             const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                             uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                             float* out_norm,
                                             uint32_t M, uint32_t K, float eps,
                                             hipStream_t stream);

void launch_exl3_repack_n_major(const uint8_t* src_k_major, uint8_t* dst_n_major,
                                uint32_t K, uint32_t N, uint32_t bits_x2,
                                hipStream_t stream);

void launch_exl3_dequant_f16(const uint8_t* trellis, uint16_t* out_w_nk_f16,
                             uint32_t N, uint32_t K, uint32_t bits_x2,
                             hipStream_t stream, bool n_major = false);

void launch_exl3_gemv(const float* x, const uint8_t* trellis,
                      const uint16_t* suh_f16, const uint16_t* svh_f16,
                      float* xh_scratch, float* y,
                      uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                      hipStream_t stream, bool n_major = false);

void launch_exl3_gemv_from_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                  const uint16_t* svh_f16, float* y,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                  hipStream_t stream, bool n_major = false, bool beta_add = false);

void launch_exl3_gemv_from_xh_f16_to_bf16(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, uint16_t* y_bf16,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                          float clamp_scale, hipStream_t stream, bool n_major = false);

void launch_exl3_gemv_to_bf16(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y_f32_scratch, uint16_t* y_bf16,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                              hipStream_t stream, bool n_major = false);

void launch_exl3_prefill_dense_f16_to_f32(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, float* y,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                          hipStream_t stream, bool beta_add = false, bool n_major = false);

void launch_exl3_prefill_dense_f16_to_bf16(const uint16_t* xh_f16, const uint8_t* trellis,
                                           const uint16_t* svh_f16, uint16_t* y_bf16,
                                           uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                           hipStream_t stream, bool beta_add = false, bool n_major = false);

void launch_exl3_swiglu(const float* gate, const float* up, float* out,
                        uint32_t n, float clamp, hipStream_t stream);

void launch_exl3_dense_gate_up_swiglu(const float* x,
                                      const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh, uint32_t gate_bits_x2,
                                      const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint32_t up_bits_x2,
                                      float* xh_scratch, float* gate_tmp, float* up_tmp, float* out_act,
                                      uint32_t M, uint32_t N, uint32_t K, float clamp, hipStream_t stream,
                                      bool n_major = false);

void launch_exl3_grouped_gemv(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y,
                              uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                              uint32_t bits_x2, uint32_t group_stride_bytes,
                              hipStream_t stream, bool n_major = false);

void launch_exl3_moe_gate_up_swiglu(const float* x,
                                    const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh,
                                    uint32_t gate_bits_x2, uint32_t gate_stride_bytes,
                                    const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh,
                                    uint32_t up_bits_x2, uint32_t up_stride_bytes,
                                    const int32_t* topk_ids,
                                    float* xh_scratch, float* out_act,
                                    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                    uint32_t e_start, uint32_t e_count, float clamp,
                                    hipStream_t stream,
                                    float* gate_tmp = nullptr, float* up_tmp = nullptr,
                                    bool n_major = false);

void launch_exl3_moe_down_accum(const float* act,
                                const uint8_t* down_trellis, const uint16_t* down_suh, const uint16_t* down_svh,
                                uint32_t down_bits_x2, uint32_t down_stride_bytes,
                                const int32_t* topk_ids, const float* topk_w,
                                float* xh_scratch, float* out_hidden,
                                uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                uint32_t e_start, uint32_t e_count,
                                hipStream_t stream, bool n_major = false, bool overwrite = false,
                                const uint8_t* d_exp_bits_x2 = nullptr, const uint64_t* d_exp_offsets = nullptr,
                                const uint8_t* h_exp_bits_x2 = nullptr, const uint64_t* h_exp_offsets = nullptr,
                                const uint32_t* d_exp_inter = nullptr, const uint64_t* d_exp_inter_offsets = nullptr,
                                const uint32_t* h_exp_inter = nullptr, const uint64_t* h_exp_inter_offsets = nullptr,
                                bool reuse_compact = false);

void launch_exl3_moe_w1_clamped_relu2(const uint16_t* x_bf16,
                                      const uint8_t* w1_trellis, const uint16_t* w1_suh, const uint16_t* w1_svh,
                                      uint32_t w1_bits_x2, uint32_t w1_stride_bytes,
                                      const int32_t* topk_ids,
                                      float* xh_scratch, float* out_act,
                                      uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                      uint32_t e_start, uint32_t e_count, float clamp_scale,
                                      hipStream_t stream, bool n_major = false,
                                      const uint8_t* d_exp_bits_x2 = nullptr, const uint64_t* d_exp_offsets = nullptr,
                                      const uint8_t* h_exp_bits_x2 = nullptr, const uint64_t* h_exp_offsets = nullptr,
                                      const uint32_t* d_exp_inter = nullptr, const uint64_t* d_exp_inter_offsets = nullptr,
                                      const uint32_t* h_exp_inter = nullptr, const uint64_t* h_exp_inter_offsets = nullptr);

void launch_exl3_f32_to_bf16_clamped_relu2(const float* src, uint16_t* dst_bf16,
                                           uint32_t n, float clamp_scale, hipStream_t stream);

void preallocate_exl3_gemv_scratch(uint32_t max_M, uint32_t max_N, uint32_t max_K);

uint64_t get_exl3_rocm_scratch_generation();

void release_exl3_rocm_scratch();

}
}
