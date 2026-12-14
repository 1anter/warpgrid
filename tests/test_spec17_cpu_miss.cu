// SPEC-17A Unit & Parity Test: AVX2 Q3_G32_SYM_FP8 CPU-Miss Executor vs CUDA Q3 MoE Kernel
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/qwen4_q3_cpu_avx2.hpp"

#define CHK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
    const int D = 2048;
    const int inter = 512;
    const int K = 8;
    const auto layout = ink::Qwen4Q3ExpertSlotLayout::compute(D, inter);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_int_distribution<int> scdist(0x20, 0x48); // positive normal FP8 E4M3 scales

    // Allocate 8 random Q3 experts in Host RAM and mirror them to VRAM
    std::vector<uint8_t> h_pool(layout.slot_stride * K, 0);
    for (int k = 0; k < K; ++k) {
        uint8_t* base = h_pool.data() + k * layout.slot_stride;
        for (size_t i = 0; i < layout.slot_stride; ++i) base[i] = static_cast<uint8_t>(bdist(rng));
        // Set valid positive FP8 E4M3 scales (avoid NaN/negative/huge overflow)
        const size_t gu_sc_bytes = (size_t)inter * (D / 32);
        const size_t dn_sc_bytes = (size_t)D * (inter / 32);
        for (size_t i = 0; i < gu_sc_bytes; ++i) {
            base[layout.gate_sc_off + i] = static_cast<uint8_t>(scdist(rng));
            base[layout.up_sc_off + i]   = static_cast<uint8_t>(scdist(rng));
        }
        for (size_t i = 0; i < dn_sc_bytes; ++i) {
            base[layout.down_sc_off + i] = static_cast<uint8_t>(scdist(rng));
        }
        float gs = 0.015f + 0.002f * k;
        std::memcpy(base + layout.gate_gs_off, &gs, sizeof(float));
        std::memcpy(base + layout.up_gs_off,   &gs, sizeof(float));
        std::memcpy(base + layout.down_gs_off, &gs, sizeof(float));
    }

    std::vector<uint16_t> h_x_u16(D);
    for (int i = 0; i < D; ++i) {
        __nv_bfloat16 b = __float2bfloat16(xdist(rng));
        std::memcpy(&h_x_u16[i], &b, 2);
    }
    float h_weights[K] = {0.22f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.07f, 0.05f};

    // Upload to GPU for reference CUDA execution
    uint8_t* d_pool = nullptr;
    const uint8_t** d_ptrs = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out_ref = nullptr, *d_out_hyb = nullptr;
    float *d_w = nullptr, *d_cpu_f32 = nullptr;
    CHK(cudaMalloc(&d_pool, h_pool.size()));
    CHK(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));
    std::vector<const uint8_t*> h_ptrs(K);
    for (int k = 0; k < K; ++k) h_ptrs[k] = d_pool + k * layout.slot_stride;
    CHK(cudaMalloc(&d_ptrs, K * sizeof(uint8_t*)));
    CHK(cudaMemcpy(d_ptrs, h_ptrs.data(), K * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_x, D * sizeof(__nv_bfloat16)));
    CHK(cudaMemcpy(d_x, h_x_u16.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_act, K * inter * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_ref, D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_hyb, D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_w, K * sizeof(float)));
    CHK(cudaMemcpy(d_w, h_weights, K * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_cpu_f32, D * sizeof(float)));

    // 1) Pure GPU reference (all 8 experts on GPU)
    ink::Qwen4SlotIdsK8 all_gpu{};
    for (int k = 0; k < K; ++k) all_gpu.s[k] = k;
    ink::launch_qwen4_moe_q3_gate_up_slot_t1_val(d_x, all_gpu, d_ptrs, layout, d_act, D, inter, 0);
    ink::launch_qwen4_moe_q3_down_slot_t1_val(d_act, all_gpu, d_w, d_ptrs, layout, d_out_ref, D, inter, 0);
    CHK(cudaDeviceSynchronize());

    // 2) Hybrid split: 6 experts on GPU + 2 RAM-miss experts on CPU AVX2
    ink::Qwen4SlotIdsK8 gpu6{};
    for (int k = 0; k < 6; ++k) gpu6.s[k] = k;
    gpu6.s[6] = -1;
    gpu6.s[7] = -1;
    ink::Qwen4CpuMissExecutor exec(8);
    ink::Qwen4CpuMissExecutor::ExpertTask tasks[2] = {
        {h_pool.data() + 6 * layout.slot_stride, h_weights[6]},
        {h_pool.data() + 7 * layout.slot_stride, h_weights[7]},
    };
    std::vector<float> h_cpu_out(D, 0.0f);

    // Warmup + timing of 2-expert CPU AVX2 path
    exec.execute_t1(h_x_u16.data(), tasks, 2, layout, D, inter, h_cpu_out.data());
    auto t0 = std::chrono::steady_clock::now();
    const int iters = 40;
    for (int it = 0; it < iters; ++it) {
        exec.execute_t1(h_x_u16.data(), tasks, 2, layout, D, inter, h_cpu_out.data());
    }
    double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

    ink::launch_qwen4_moe_q3_gate_up_slot_t1_val(d_x, gpu6, d_ptrs, layout, d_act, D, inter, 0);
    ink::launch_qwen4_moe_q3_down_slot_t1_val(d_act, gpu6, d_w, d_ptrs, layout, d_out_hyb, D, inter, 0);
    CHK(cudaMemcpy(d_cpu_f32, h_cpu_out.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    ink::launch_qwen4_add_f32_to_bf16(d_out_hyb, d_cpu_f32, D, 0);
    CHK(cudaDeviceSynchronize());

    std::vector<uint16_t> ref_u16(D), hyb_u16(D);
    CHK(cudaMemcpy(ref_u16.data(), d_out_ref, D * 2, cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hyb_u16.data(), d_out_hyb, D * 2, cudaMemcpyDeviceToHost));

    float max_abs = 0.0f;
    double err_sq = 0.0, ref_sq = 0.0;
    int exact_bf16 = 0;
    for (int i = 0; i < D; ++i) {
        float r = ink::q4_cpu_detail::bf16_u16_to_f32(ref_u16[i]);
        float h = ink::q4_cpu_detail::bf16_u16_to_f32(hyb_u16[i]);
        float diff = std::fabs(r - h);
        if (diff > max_abs) max_abs = diff;
        err_sq += (double)diff * (double)diff;
        ref_sq += (double)r * (double)r;
        if (ref_u16[i] == hyb_u16[i]) ++exact_bf16;
    }
    double l2_rel = std::sqrt(err_sq / (ref_sq + 1e-12));

    printf("[test_spec17_cpu_miss] threads=%d | 2-expert CPU AVX2 avg=%.3f ms/layer | exact_bf16=%d/%d (%.1f%%) | max_abs=%.6f l2_rel=%.6f\n",
           exec.num_threads(), cpu_ms, exact_bf16, D, 100.0 * exact_bf16 / D, max_abs, l2_rel);

    cudaFree(d_pool); cudaFree(d_ptrs); cudaFree(d_x); cudaFree(d_act);
    cudaFree(d_out_ref); cudaFree(d_out_hyb); cudaFree(d_w); cudaFree(d_cpu_f32);

    if (max_abs > 0.01f || l2_rel > 0.005) {
        fprintf(stderr, "FAIL: max_abs=%.6f l2_rel=%.6f\n", max_abs, l2_rel);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
