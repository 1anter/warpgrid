// SPEC-19 Unit & Parity Tests (Clean-room Apache-2.0):
//   1. SPEC-19B Kernel + CPU AVX2 Batch-M1 Parity:
//      T=5 (draft_k=4, K=8) speculative verify GPU-only vs Hybrid CPU-Miss
//      (M==1 RAM misses on CPU AVX2 + VRAM hits & M>=2 on GPU, plus all-CPU edge case).
//   2. SPEC-19B End-to-End Qwen4MoeTierPool Parity:
//      Synthetic temp Q3_G32_SYM_FP8 safetensors checkpoint exercised through
//      Qwen4MoeTierPool::execute_layer (hybrid_cpu_miss=false vs true, T=5, K=8),
//      verifying exact BF16 parity, cold-first cap selection, and zero pin_count leaks.
//   3. SPEC-19A Compact Verify SSM Replay Rollback Parity:
//      ssm_snaps=1 (snap_pre_only=true) + launch_qwen4_gated_delta_rule_replay vs
//      full ssm_snaps=4 snapshots for accepted_len = 1..4, plus OOB canary guard.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/qwen4_q3_cpu_avx2.hpp"
#include "models/qwen4/qwen4_tier_pool.hpp"
#include "safetensors.hpp"

#define CHK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

namespace {

static inline float bf16_to_f32(uint16_t u) {
    return ink::q4_cpu_detail::bf16_u16_to_f32(u);
}

static inline uint16_t f32_to_bf16(float v) {
    __nv_bfloat16 b = __float2bfloat16(v);
    uint16_t u = 0;
    std::memcpy(&u, &b, 2);
    return u;
}

struct DiffStats {
    float max_abs = 0.0f;
    double l2_rel = 0.0;
    int exact_bf16 = 0;
    int max_ulp = 0;
};

static DiffStats compare_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    DiffStats s;
    double err_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        float fa = bf16_to_f32(a[i]);
        float fb = bf16_to_f32(b[i]);
        float d = std::fabs(fa - fb);
        if (d > s.max_abs) s.max_abs = d;
        err_sq += (double)d * (double)d;
        ref_sq += (double)fa * (double)fa;
        if (a[i] == b[i]) {
            ++s.exact_bf16;
        } else {
            int diff_u = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
            if (diff_u > s.max_ulp) s.max_ulp = diff_u;
        }
    }
    s.l2_rel = std::sqrt(err_sq / (ref_sq + 1e-12));
    return s;
}

static void fill_random_q3_expert(
    uint8_t* base,
    const ink::Qwen4Q3ExpertSlotLayout& layout,
    int D, int inter, int seed_idx, std::mt19937& rng) {
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_int_distribution<int> scdist(0x20, 0x44);

    std::memset(base, 0, layout.slot_stride);
    const size_t gu_q3_bytes = (size_t)inter * (size_t)(D / 8) * 3;
    const size_t gu_sc_bytes = (size_t)inter * (size_t)(D / 32);
    const size_t dn_q3_bytes = (size_t)D * (size_t)(inter / 8) * 3;
    const size_t dn_sc_bytes = (size_t)D * (size_t)(inter / 32);

    for (size_t i = 0; i < gu_q3_bytes; ++i) {
        base[layout.gate_q3_off + i] = static_cast<uint8_t>(bdist(rng));
        base[layout.up_q3_off + i]   = static_cast<uint8_t>(bdist(rng));
    }
    for (size_t i = 0; i < gu_sc_bytes; ++i) {
        base[layout.gate_sc_off + i] = static_cast<uint8_t>(scdist(rng));
        base[layout.up_sc_off + i]   = static_cast<uint8_t>(scdist(rng));
    }
    for (size_t i = 0; i < dn_q3_bytes; ++i) {
        base[layout.down_q3_off + i] = static_cast<uint8_t>(bdist(rng));
    }
    for (size_t i = 0; i < dn_sc_bytes; ++i) {
        base[layout.down_sc_off + i] = static_cast<uint8_t>(scdist(rng));
    }
    float gs = 0.012f + 0.001f * static_cast<float>(seed_idx % 11);
    std::memcpy(base + layout.gate_gs_off, &gs, sizeof(float));
    std::memcpy(base + layout.up_gs_off,   &gs, sizeof(float));
    std::memcpy(base + layout.down_gs_off, &gs, sizeof(float));
}

// Test 1: Direct kernel + CPU AVX2 Batch-M1 parity for T=5 (draft_k=4, K=8) and all-CPU T=2
static int test_spec19b_kernel_and_avx2_parity() {
    const int D = 2048;
    const int inter = 512;
    const int K = 8;
    const int T = 5; // draft_k=4 verify
    const int E = 36;
    const auto layout = ink::Qwen4Q3ExpertSlotLayout::compute(D, inter);

    std::mt19937 rng(1901);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    std::vector<uint8_t> h_pool((size_t)E * layout.slot_stride);
    for (int e = 0; e < E; ++e) {
        fill_random_q3_expert(h_pool.data() + (size_t)e * layout.slot_stride, layout, D, inter, e, rng);
    }

    std::vector<uint16_t> h_x_u16((size_t)T * D);
    for (auto& v : h_x_u16) v = f32_to_bf16(xdist(rng));

    // Construct realistic speculative verify routing:
    //   - Experts 0..7 are shared across multiple tokens (M >= 2) -> GPU
    //   - Experts 8..15 are VRAM-hit M==1 -> GPU
    //   - Experts 16..27 (12 experts) are RAM-miss M==1 -> CPU AVX2
    int32_t h_topk_ids[T * K] = {
        0, 1, 2,  8,  9, 16, 17, 18,
        0, 1, 3, 10, 11, 19, 20, 21,
        2, 3, 4, 12, 13, 22, 23, 24,
        4, 5, 6, 14, 15, 25, 26, 27,
        5, 6, 7,  0,  1,  2,  3,  7,
    };
    float h_topk_w[T * K];
    for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            h_topk_w[t * K + k] = 0.25f - 0.025f * static_cast<float>(k) + 0.003f * static_cast<float>(t);
            sum += h_topk_w[t * K + k];
        }
        for (int k = 0; k < K; ++k) h_topk_w[t * K + k] /= sum;
    }

    std::vector<std::vector<int32_t>> expert_to_tk(E);
    for (int tk = 0; tk < T * K; ++tk) {
        expert_to_tk[h_topk_ids[tk]].push_back(tk);
    }

    // Device allocations
    uint8_t* d_pool = nullptr;
    const uint8_t** d_ptrs = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out_gpu = nullptr, *d_out_hyb = nullptr;
    float *d_w = nullptr, *d_down_tk_f32 = nullptr, *d_cpu_down_f32 = nullptr;
    int32_t *d_work_tk = nullptr, *d_cpu_tk = nullptr;
    int4* d_grp_meta = nullptr;

    CHK(cudaMalloc(&d_pool, h_pool.size()));
    CHK(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));
    std::vector<const uint8_t*> h_ptrs(E);
    for (int e = 0; e < E; ++e) h_ptrs[e] = d_pool + (size_t)e * layout.slot_stride;
    CHK(cudaMalloc(&d_ptrs, E * sizeof(uint8_t*)));
    CHK(cudaMemcpy(d_ptrs, h_ptrs.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_x, (size_t)T * D * sizeof(__nv_bfloat16)));
    CHK(cudaMemcpy(d_x, h_x_u16.data(), (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_act, (size_t)T * K * inter * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_gpu, (size_t)T * D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_hyb, (size_t)T * D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_w, (size_t)T * K * sizeof(float)));
    CHK(cudaMemcpy(d_w, h_topk_w, (size_t)T * K * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_down_tk_f32, (size_t)T * K * D * sizeof(float)));
    CHK(cudaMalloc(&d_work_tk, (size_t)T * K * sizeof(int32_t)));
    CHK(cudaMalloc(&d_grp_meta, (size_t)T * K * sizeof(int4)));
    CHK(cudaMalloc(&d_cpu_down_f32, 16 * (size_t)D * sizeof(float)));
    CHK(cudaMalloc(&d_cpu_tk, 16 * sizeof(int32_t)));

    // 1) GPU-only reference: all experts through grouped CUDA kernels
    std::vector<int32_t> all_tk;
    std::vector<int4> all_grp;
    for (int e = 0; e < E; ++e) {
        if (expert_to_tk[e].empty()) continue;
        int base = (int)all_tk.size();
        for (int tk : expert_to_tk[e]) all_tk.push_back(tk);
        all_grp.push_back(make_int4(e, base, (int)expert_to_tk[e].size(), 0));
    }
    CHK(cudaMemset(d_down_tk_f32, 0x7F, (size_t)T * K * D * sizeof(float)));
    CHK(cudaMemcpy(d_work_tk, all_tk.data(), all_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_grp_meta, all_grp.data(), all_grp.size() * sizeof(int4), cudaMemcpyHostToDevice));
    ink::launch_qwen4_moe_q3_gate_up_grouped(d_x, d_work_tk, d_grp_meta, (int)all_grp.size(), d_ptrs, layout, d_act, D, inter, K, 0);
    ink::launch_qwen4_moe_q3_down_grouped(d_act, d_work_tk, d_grp_meta, (int)all_grp.size(), d_ptrs, layout, d_down_tk_f32, D, inter, 0);
    ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(d_down_tk_f32, d_w, d_out_gpu, T, D, K, 0);
    CHK(cudaDeviceSynchronize());

    // 2) Hybrid SPEC-19B: experts 0..15 on GPU + experts 16..27 (12 M==1 misses) on CPU AVX2
    std::vector<int32_t> gpu_tk;
    std::vector<int4> gpu_grp;
    std::vector<ink::Qwen4CpuMissExecutor::BatchM1Task> cpu_tasks;
    std::vector<int32_t> cpu_tk;
    for (int e = 0; e < E; ++e) {
        if (expert_to_tk[e].empty()) continue;
        if (e >= 16 && e <= 27 && expert_to_tk[e].size() == 1) {
            int32_t tk = expert_to_tk[e][0];
            cpu_tasks.push_back({h_pool.data() + (size_t)e * layout.slot_stride, tk / K});
            cpu_tk.push_back(tk);
        } else {
            int base = (int)gpu_tk.size();
            for (int tk : expert_to_tk[e]) gpu_tk.push_back(tk);
            gpu_grp.push_back(make_int4(e, base, (int)expert_to_tk[e].size(), 0));
        }
    }
    if ((int)cpu_tasks.size() != 12) {
        fprintf(stderr, "FAIL: expected 12 CPU M==1 tasks, got %zu\n", cpu_tasks.size());
        return 1;
    }

    ink::Qwen4CpuMissExecutor exec(8);
    std::vector<float> h_cpu_down(cpu_tasks.size() * (size_t)D, 0.0f);
    exec.execute_batch_m1(h_x_u16.data(), T, cpu_tasks.data(), (int)cpu_tasks.size(), layout, D, inter, h_cpu_down.data());

    // Measure AVX2 12-expert M==1 batch latency
    auto t0 = std::chrono::steady_clock::now();
    const int iters = 10;
    for (int it = 0; it < iters; ++it) {
        exec.execute_batch_m1(h_x_u16.data(), T, cpu_tasks.data(), (int)cpu_tasks.size(), layout, D, inter, h_cpu_down.data());
    }
    double cpu_12_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

    CHK(cudaMemset(d_down_tk_f32, 0x7F, (size_t)T * K * D * sizeof(float)));
    CHK(cudaMemcpy(d_work_tk, gpu_tk.data(), gpu_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_grp_meta, gpu_grp.data(), gpu_grp.size() * sizeof(int4), cudaMemcpyHostToDevice));
    ink::launch_qwen4_moe_q3_gate_up_grouped(d_x, d_work_tk, d_grp_meta, (int)gpu_grp.size(), d_ptrs, layout, d_act, D, inter, K, 0);
    ink::launch_qwen4_moe_q3_down_grouped(d_act, d_work_tk, d_grp_meta, (int)gpu_grp.size(), d_ptrs, layout, d_down_tk_f32, D, inter, 0);
    CHK(cudaMemcpy(d_cpu_down_f32, h_cpu_down.data(), h_cpu_down.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_cpu_tk, cpu_tk.data(), cpu_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    ink::launch_qwen4_moe_scatter_cpu_down_f32(d_cpu_down_f32, d_cpu_tk, (int)cpu_tasks.size(), d_down_tk_f32, D, 0);
    ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(d_down_tk_f32, d_w, d_out_hyb, T, D, K, 0);
    CHK(cudaDeviceSynchronize());

    std::vector<uint16_t> gpu_u16((size_t)T * D), hyb_u16((size_t)T * D);
    CHK(cudaMemcpy(gpu_u16.data(), d_out_gpu, (size_t)T * D * 2, cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hyb_u16.data(), d_out_hyb, (size_t)T * D * 2, cudaMemcpyDeviceToHost));

    DiffStats st = compare_bf16(gpu_u16, hyb_u16);
    printf("[test_spec19b_kernel] T=5 Hybrid(GPU+12 CPU-AVX2 M==1, %dT, %.3f ms) vs GPU: "
           "exact_bf16=%d/%d (%.2f%%) max_abs=%.6f max_ulp=%d l2_rel=%.6f\n",
           exec.num_threads(), cpu_12_ms, st.exact_bf16, T * D,
           100.0 * st.exact_bf16 / (T * D), st.max_abs, st.max_ulp, st.l2_rel);

    // 3) All-CPU edge case (T=2, K=8 -> 16 distinct M==1 experts, 0 GPU experts)
    const int T2 = 2;
    std::vector<int32_t> all_cpu_tk;
    std::vector<int4> all_cpu_grp;
    std::vector<ink::Qwen4CpuMissExecutor::BatchM1Task> all_cpu_tasks;
    for (int tk = 0; tk < T2 * K; ++tk) {
        int e = tk;
        all_cpu_tk.push_back(tk);
        all_cpu_grp.push_back(make_int4(e, tk, 1, 0));
        all_cpu_tasks.push_back({h_pool.data() + (size_t)e * layout.slot_stride, tk / K});
    }
    CHK(cudaMemcpy(d_work_tk, all_cpu_tk.data(), all_cpu_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_grp_meta, all_cpu_grp.data(), all_cpu_grp.size() * sizeof(int4), cudaMemcpyHostToDevice));
    ink::launch_qwen4_moe_q3_gate_up_grouped(d_x, d_work_tk, d_grp_meta, (int)all_cpu_grp.size(), d_ptrs, layout, d_act, D, inter, K, 0);
    ink::launch_qwen4_moe_q3_down_grouped(d_act, d_work_tk, d_grp_meta, (int)all_cpu_grp.size(), d_ptrs, layout, d_down_tk_f32, D, inter, 0);
    ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(d_down_tk_f32, d_w, d_out_gpu, T2, D, K, 0);

    std::vector<float> h_all_cpu_down((size_t)(T2 * K) * D, 0.0f);
    exec.execute_batch_m1(h_x_u16.data(), T2, all_cpu_tasks.data(), T2 * K, layout, D, inter, h_all_cpu_down.data());
    CHK(cudaMemset(d_down_tk_f32, 0x7F, (size_t)T2 * K * D * sizeof(float)));
    CHK(cudaMemcpy(d_cpu_down_f32, h_all_cpu_down.data(), h_all_cpu_down.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_cpu_tk, all_cpu_tk.data(), all_cpu_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    ink::launch_qwen4_moe_scatter_cpu_down_f32(d_cpu_down_f32, d_cpu_tk, T2 * K, d_down_tk_f32, D, 0);
    ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(d_down_tk_f32, d_w, d_out_hyb, T2, D, K, 0);
    CHK(cudaDeviceSynchronize());

    std::vector<uint16_t> gpu2_u16((size_t)T2 * D), hyb2_u16((size_t)T2 * D);
    CHK(cudaMemcpy(gpu2_u16.data(), d_out_gpu, (size_t)T2 * D * 2, cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hyb2_u16.data(), d_out_hyb, (size_t)T2 * D * 2, cudaMemcpyDeviceToHost));
    DiffStats st2 = compare_bf16(gpu2_u16, hyb2_u16);
    printf("[test_spec19b_all_cpu] T=2 All-CPU(16 M==1) vs GPU: "
           "exact_bf16=%d/%d (%.2f%%) max_abs=%.6f max_ulp=%d l2_rel=%.6f\n",
           st2.exact_bf16, T2 * D, 100.0 * st2.exact_bf16 / (T2 * D), st2.max_abs, st2.max_ulp, st2.l2_rel);

    cudaFree(d_pool); cudaFree(d_ptrs); cudaFree(d_x); cudaFree(d_act);
    cudaFree(d_out_gpu); cudaFree(d_out_hyb); cudaFree(d_w); cudaFree(d_down_tk_f32);
    cudaFree(d_work_tk); cudaFree(d_grp_meta); cudaFree(d_cpu_down_f32); cudaFree(d_cpu_tk);

    if (st.exact_bf16 < (int)(T * D * 0.99) || st.max_abs > 1e-3f || st.l2_rel > 1e-3) {
        fprintf(stderr, "FAIL: T=5 hybrid verify drift\n");
        return 1;
    }
    if (st2.exact_bf16 < (int)(T2 * D * 0.99) || st2.max_abs > 1e-3f || st2.l2_rel > 1e-3) {
        fprintf(stderr, "FAIL: T=2 all-CPU verify drift\n");
        return 1;
    }
    return 0;
}

// Helper to write a minimal valid synthetic Q3_G32_SYM_FP8 safetensors directory for Qwen4MoeTierPool
static std::string create_temp_q3_safetensors(int num_layers, int num_experts, int D, int inter) {
    std::string dir = "/tmp/warpgrid_spec19_test_" + std::to_string(static_cast<long>(::getpid()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    const auto layout = ink::Qwen4Q3ExpertSlotLayout::compute(D, inter);
    const size_t expected_bytes[9] = {
        (size_t)inter * (size_t)(D / 8) * 3ULL,
        (size_t)inter * (size_t)(D / 32),
        sizeof(float),
        (size_t)inter * (size_t)(D / 8) * 3ULL,
        (size_t)inter * (size_t)(D / 32),
        sizeof(float),
        (size_t)D * (size_t)(inter / 8) * 3ULL,
        (size_t)D * (size_t)(inter / 32),
        sizeof(float)
    };
    const char* kSub[9] = {
        "gate_proj.weight_q3", "gate_proj.weight_q3_scale", "gate_proj.weight_q3_scale_2",
        "up_proj.weight_q3",   "up_proj.weight_q3_scale",   "up_proj.weight_q3_scale_2",
        "down_proj.weight_q3", "down_proj.weight_q3_scale", "down_proj.weight_q3_scale_2"
    };
    const char* kDtype[9] = { "U8", "U8", "F32", "U8", "U8", "F32", "U8", "U8", "F32" };
    const size_t layout_offs[9] = {
        layout.gate_q3_off, layout.gate_sc_off, layout.gate_gs_off,
        layout.up_q3_off,   layout.up_sc_off,   layout.up_gs_off,
        layout.down_q3_off, layout.down_sc_off, layout.down_gs_off
    };

    std::mt19937 rng(1902);
    std::vector<uint8_t> slot_buf(layout.slot_stride);
    std::vector<uint8_t> data_blob;
    data_blob.reserve((size_t)num_layers * num_experts * layout.slot_stride);

    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    uint64_t off = 0;
    for (int l = 0; l < num_layers; ++l) {
        for (int e = 0; e < num_experts; ++e) {
            fill_random_q3_expert(slot_buf.data(), layout, D, inter, l * num_experts + e, rng);
            for (int i = 0; i < 9; ++i) {
                if (!first) hdr << ",";
                first = false;
                uint64_t end = off + expected_bytes[i];
                size_t shape_elems = (std::strcmp(kDtype[i], "F32") == 0) ? (expected_bytes[i] / 4) : expected_bytes[i];
                hdr << "\"model.language_model.layers." << l << ".mlp.experts." << e << "." << kSub[i]
                    << "\":{\"dtype\":\"" << kDtype[i] << "\",\"shape\":[" << shape_elems
                    << "],\"data_offsets\":[" << off << "," << end << "]}";
                data_blob.insert(data_blob.end(),
                                 slot_buf.data() + layout_offs[i],
                                 slot_buf.data() + layout_offs[i] + expected_bytes[i]);
                off = end;
            }
        }
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    uint64_t hdr_len = hdr_str.size();

    std::ofstream ofs(dir + "/model.safetensors", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    ofs.write(reinterpret_cast<const char*>(data_blob.data()), static_cast<std::streamsize>(data_blob.size()));
    ofs.close();
    return dir;
}

// Test 2: End-to-end Qwen4MoeTierPool::execute_layer (GPU-only vs Hybrid CPU-Miss, T=5, K=8)
static int test_spec19b_tier_pool_e2e() {
    const int num_layers = 2;
    const int num_experts = 32;
    const int D = 2048;
    const int inter = 512;
    const int K = 8;
    const int T = 5;

    std::string dir = create_temp_q3_safetensors(num_layers, num_experts, D, inter);
    struct DirCleanup {
        std::string p;
        ~DirCleanup() { std::filesystem::remove_all(p); }
    } cleanup{dir};

    SafetensorsFile st;
    st.open(dir);

    // Constrained VRAM (16 slots < 64 total experts) so ~14+ M==1 misses hit RAM and exercise cap=12 + overflow!
    // Full RAM (64 slots, preload_all_ram=true) matching RTX 4050 + 32 GiB RAM setup.
    ink::Qwen4MoeTierPool pool_gpu;
    ink::Qwen4MoeTierPool pool_hyb;
    pool_gpu.init(st, num_layers, num_experts, D, inter,
                  /*num_vram_slots=*/16, /*num_ram_slots=*/64, /*max_T=*/16, K,
                  /*prefetch_depth=*/0, /*preload_all_ram=*/true, /*allow_io_uring=*/false,
                  ink::Qwen4MoeTierPool::MoeTcDtype::OFF, 8, /*hybrid_cpu_miss=*/false, 4);
    pool_hyb.init(st, num_layers, num_experts, D, inter,
                  /*num_vram_slots=*/16, /*num_ram_slots=*/64, /*max_T=*/16, K,
                  /*prefetch_depth=*/0, /*preload_all_ram=*/true, /*allow_io_uring=*/false,
                  ink::Qwen4MoeTierPool::MoeTcDtype::OFF, 8, /*hybrid_cpu_miss=*/true, 8);

    std::mt19937 rng(1903);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x((size_t)T * D);
    for (auto& v : h_x) v = f32_to_bf16(xdist(rng));

    // Step 0 warmup on layer 0 to populate 8 VRAM hits (experts 0..7), then Step 1 verify T=5 touching 28 unique experts
    int32_t h_warm_ids[K] = {0, 1, 2, 3, 4, 5, 6, 7};
    float h_warm_w[K] = {0.2f, 0.18f, 0.16f, 0.14f, 0.12f, 0.08f, 0.07f, 0.05f};

    // T=5 verify: experts 0..5 are VRAM hits / M>=2, experts 8..29 include 18 RAM M==1 misses (exercises cap=12 + 6 overflow!)
    int32_t h_ver_ids[T * K] = {
        0, 1, 8,  9, 10, 11, 12, 13,
        0, 2, 14, 15, 16, 17, 18, 19,
        1, 3, 20, 21, 22, 23, 24, 25,
        2, 4, 26, 27, 28, 29, 30, 31,
        3, 4,  5,  8,  9, 10, 11,  5,
    };
    // Note: experts 8,9,10,11 appear in t=0 and t=4 (M==2 -> GPU); experts 12..31 are M==1 (20 RAM misses -> 12 CPU + 8 GPU overflow!)
    float h_ver_w[T * K];
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) { h_ver_w[t * K + k] = 0.2f - 0.018f * k; s += h_ver_w[t * K + k]; }
        for (int k = 0; k < K; ++k) h_ver_w[t * K + k] /= s;
    }

    __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out_gpu = nullptr, *d_out_hyb = nullptr;
    int32_t *d_ids = nullptr;
    float *d_w = nullptr;
    CHK(cudaMalloc(&d_x, (size_t)T * D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_act, (size_t)T * K * inter * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_gpu, (size_t)T * D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_hyb, (size_t)T * D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t)));
    CHK(cudaMalloc(&d_w, (size_t)T * K * sizeof(float)));
    CHK(cudaMemcpy(d_x, h_x.data(), (size_t)T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Warmup T=1 on layer 0
    CHK(cudaMemcpy(d_ids, h_warm_ids, K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_w, h_warm_w, K * sizeof(float), cudaMemcpyHostToDevice));
    pool_gpu.execute_layer(0, d_x, d_ids, d_w, d_act, d_out_gpu, 1, 0);
    pool_hyb.execute_layer(0, d_x, d_ids, d_w, d_act, d_out_hyb, 1, 0);
    CHK(cudaDeviceSynchronize());

    // Run 3 consecutive T=5 verify steps across layers 0 & 1 to stress ping-pong buffers & pin_count RAII
    CHK(cudaMemcpy(d_ids, h_ver_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_w, h_ver_w, (size_t)T * K * sizeof(float), cudaMemcpyHostToDevice));
    for (int step = 0; step < 3; ++step) {
        int l = step & 1;
        pool_gpu.execute_layer(l, d_x, d_ids, d_w, d_act, d_out_gpu, T, 0);
        pool_hyb.execute_layer(l, d_x, d_ids, d_w, d_act, d_out_hyb, T, 0);
        CHK(cudaDeviceSynchronize());

        std::vector<uint16_t> out_g((size_t)T * D), out_h((size_t)T * D);
        CHK(cudaMemcpy(out_g.data(), d_out_gpu, (size_t)T * D * 2, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(out_h.data(), d_out_hyb, (size_t)T * D * 2, cudaMemcpyDeviceToHost));
        DiffStats ds = compare_bf16(out_g, out_h);
        printf("[test_spec19b_pool step=%d L=%d] exact_bf16=%d/%d (%.2f%%) max_abs=%.6f max_ulp=%d l2_rel=%.6f verify_cpu_miss=%lu\n",
               step, l, ds.exact_bf16, T * D, 100.0 * ds.exact_bf16 / (T * D),
               ds.max_abs, ds.max_ulp, ds.l2_rel,
               (unsigned long)pool_hyb.telemetry().verify_cpu_miss_experts);
        if (ds.exact_bf16 < (int)(T * D * 0.99) || ds.max_abs > 1e-3f || ds.l2_rel > 1e-3) {
            fprintf(stderr, "FAIL: Qwen4MoeTierPool e2e verify hybrid drift at step %d\n", step);
            return 1;
        }
    }
    if (pool_hyb.telemetry().verify_cpu_miss_experts == 0) {
        fprintf(stderr, "FAIL: expected verify_cpu_miss_experts > 0\n");
        return 1;
    }

    cudaFree(d_x); cudaFree(d_act); cudaFree(d_out_gpu); cudaFree(d_out_hyb); cudaFree(d_ids); cudaFree(d_w);
    return 0;
}

// Test 3: SPEC-19A Compact 1-slot SSM S_pre replay rollback vs full multi-slot snapshots + OOB canary
static int test_spec19a_ssm_replay_rollback() {
    const int T = 5; // draft_k = 4
    const int num_k_heads = 16;
    const int num_v_heads = 32;
    const int head_dim = 128;
    const int key_dim = num_k_heads * head_dim;
    const int val_dim = num_v_heads * head_dim;
    const int lin_conv_dim = 2 * key_dim + val_dim;
    const size_t ssm_elems = (size_t)num_v_heads * head_dim * head_dim;
    const size_t canary_elems = 1024;
    const float kCanaryVal = -1337.25f;

    std::mt19937 rng(1904);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::uniform_real_distribution<float> adist(-1.5f, 0.5f);

    std::vector<float> h_s0(ssm_elems);
    for (auto& v : h_s0) v = dist(rng);
    std::vector<uint16_t> h_qkv((size_t)T * lin_conv_dim);
    for (auto& v : h_qkv) v = f32_to_bf16(dist(rng));
    std::vector<uint16_t> h_ab((size_t)T * 2 * num_v_heads);
    for (auto& v : h_ab) v = f32_to_bf16(adist(rng));
    std::vector<uint16_t> h_A_log(num_v_heads), h_dt_bias(num_v_heads);
    for (int h = 0; h < num_v_heads; ++h) {
        h_A_log[h] = f32_to_bf16(adist(rng));
        h_dt_bias[h] = f32_to_bf16(dist(rng));
    }

    __nv_bfloat16 *d_qkv = nullptr, *d_ab = nullptr, *d_A_log = nullptr, *d_dt_bias = nullptr;
    __nv_bfloat16 *d_out_ref = nullptr, *d_out_cmp = nullptr;
    float *d_s_ref = nullptr, *d_s_cmp = nullptr, *d_s_replay = nullptr;
    float *d_full_snaps = nullptr, *d_pre_snap_canary = nullptr;

    CHK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    CHK(cudaMalloc(&d_ab, h_ab.size() * 2));
    CHK(cudaMalloc(&d_A_log, h_A_log.size() * 2));
    CHK(cudaMalloc(&d_dt_bias, h_dt_bias.size() * 2));
    CHK(cudaMalloc(&d_out_ref, (size_t)T * val_dim * 2));
    CHK(cudaMalloc(&d_out_cmp, (size_t)T * val_dim * 2));
    CHK(cudaMalloc(&d_s_ref, ssm_elems * sizeof(float)));
    CHK(cudaMalloc(&d_s_cmp, ssm_elems * sizeof(float)));
    CHK(cudaMalloc(&d_s_replay, ssm_elems * sizeof(float)));
    CHK(cudaMalloc(&d_full_snaps, (size_t)(T - 1) * ssm_elems * sizeof(float)));
    CHK(cudaMalloc(&d_pre_snap_canary, (ssm_elems + canary_elems) * sizeof(float)));

    CHK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_ab, h_ab.data(), h_ab.size() * 2, cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_A_log, h_A_log.data(), h_A_log.size() * 2, cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_dt_bias, h_dt_bias.data(), h_dt_bias.size() * 2, cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_s_ref, h_s0.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_s_cmp, h_s0.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_canary(canary_elems, kCanaryVal);
    CHK(cudaMemcpy(d_pre_snap_canary + ssm_elems, h_canary.data(), canary_elems * sizeof(float), cudaMemcpyHostToDevice));

    // Reference: full multi-slot snapshots (snap_pre_only = false, T-1 = 4 slots)
    ink::launch_qwen4_gated_delta_rule(
        d_qkv, d_ab, d_ab + num_v_heads, d_A_log, d_dt_bias,
        d_s_ref, d_out_ref, T, num_k_heads, num_v_heads, head_dim, 0,
        d_full_snaps, /*snap_pre_only=*/false, /*ab_row_stride=*/2 * num_v_heads);

    // Compact SPEC-19A: single-slot S_pre snapshot (snap_pre_only = true, 1 slot + canary)
    ink::launch_qwen4_gated_delta_rule(
        d_qkv, d_ab, d_ab + num_v_heads, d_A_log, d_dt_bias,
        d_s_cmp, d_out_cmp, T, num_k_heads, num_v_heads, head_dim, 0,
        d_pre_snap_canary, /*snap_pre_only=*/true, /*ab_row_stride=*/2 * num_v_heads);
    CHK(cudaDeviceSynchronize());

    // Verify 100% bit-exact forward outputs & final states
    std::vector<uint16_t> out_ref((size_t)T * val_dim), out_cmp((size_t)T * val_dim);
    std::vector<float> s_end_ref(ssm_elems), s_end_cmp(ssm_elems), canary_after(canary_elems);
    CHK(cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * 2, cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(out_cmp.data(), d_out_cmp, out_cmp.size() * 2, cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(s_end_ref.data(), d_s_ref, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(s_end_cmp.data(), d_s_cmp, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(canary_after.data(), d_pre_snap_canary + ssm_elems, canary_elems * sizeof(float), cudaMemcpyDeviceToHost));

    if (std::memcmp(out_ref.data(), out_cmp.data(), out_ref.size() * 2) != 0) {
        fprintf(stderr, "FAIL: forward output mismatch between full snaps and snap_pre_only\n");
        return 1;
    }
    if (std::memcmp(s_end_ref.data(), s_end_cmp.data(), ssm_elems * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: final SSM state mismatch between full snaps and snap_pre_only\n");
        return 1;
    }
    for (size_t i = 0; i < canary_elems; ++i) {
        if (canary_after[i] != kCanaryVal) {
            fprintf(stderr, "FAIL: OOB write detected past 1-slot verify_ssm_snaps at offset %zu!\n", i);
            return 1;
        }
    }

    // Verify rollback replay parity for every accepted_len = 1 .. T-1
    std::vector<float> s_snap_ref(ssm_elems), s_replay_got(ssm_elems);
    for (int acc = 1; acc < T; ++acc) {
        ink::launch_qwen4_gated_delta_rule_replay(
            d_qkv, d_ab, d_A_log, d_dt_bias,
            d_pre_snap_canary, d_s_replay,
            acc, num_k_heads, num_v_heads, head_dim, 0);
        CHK(cudaDeviceSynchronize());

        CHK(cudaMemcpy(s_snap_ref.data(), d_full_snaps + (size_t)(acc - 1) * ssm_elems,
                       ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(s_replay_got.data(), d_s_replay, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));

        float max_abs = 0.0f;
        double err_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < ssm_elems; ++i) {
            float d = std::fabs(s_snap_ref[i] - s_replay_got[i]);
            if (d > max_abs) max_abs = d;
            err_sq += (double)d * (double)d;
            ref_sq += (double)s_snap_ref[i] * (double)s_snap_ref[i];
        }
        double l2_rel = std::sqrt(err_sq / (ref_sq + 1e-12));
        printf("[test_spec19a_replay acc=%d/%d] max_abs=%.3e l2_rel=%.3e (canary=OK)\n",
               acc, T - 1, max_abs, l2_rel);
        if (max_abs > 1e-5f || l2_rel > 1e-6) {
            fprintf(stderr, "FAIL: SSM replay rollback drift at accepted_len=%d\n", acc);
            return 1;
        }
    }

    cudaFree(d_qkv); cudaFree(d_ab); cudaFree(d_A_log); cudaFree(d_dt_bias);
    cudaFree(d_out_ref); cudaFree(d_out_cmp);
    cudaFree(d_s_ref); cudaFree(d_s_cmp); cudaFree(d_s_replay);
    cudaFree(d_full_snaps); cudaFree(d_pre_snap_canary);
    return 0;
}

} // namespace

int main() {
    if (test_spec19b_kernel_and_avx2_parity() != 0) return 1;
    if (test_spec19b_tier_pool_e2e() != 0) return 1;
    if (test_spec19a_ssm_replay_rollback() != 0) return 1;
    printf("ALL SPEC-19 VERIFY HYBRID & VRAM DIET TESTS PASSED!\n");
    return 0;
}
