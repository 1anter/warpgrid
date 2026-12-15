// RDNA3 (gfx11xx) / RDNA4 (gfx12xx) MoE Prefill Microbench & WMMA Sanity Suite
// Benchmarks real Qwen4-35B-A3B geometry (E=256, T=2048, K=8, D=2048, inter=512) across:
//   0. Asymmetric 16x16 WMMA smoke sanity check (proves zero transpose on gfx11xx & gfx12xx)
//   1. Per-token scalar (launch_qwen4_moe_nvfp4)
//   2. Grouped scalar (WARPGRID_Q4_ROCM_MOE_MODE=scalar)
//   3. Wave32 WMMA BM16 (WARPGRID_Q4_WMMA_FAST=0)
//   4. Wave32 WMMA Packed BM32xBN128 resident (WARPGRID_Q4_WMMA_FAST=1)
//   5. Wave32 WMMA Packed BM32xBN128 Cold-MoE 512-slot shuffled pool (with empty holes)
//   6. Optional dequant NVFP4->BF16 + hipblasGemmEx oracle (-DUSE_HIPBLAS_ORACLE -lhipblas)
//
// Build & run on RX 7900 XT (gfx1100):
//   hipcc -O3 -std=c++20 --offload-arch=gfx1100 -Isrc -DUSE_HIPBLAS_ORACLE -DHIPBLAS_V2 \
//     tools/rdna3_microbench.hip src/models/qwen4/rocm/kernels.hip -lhipblas -o /tmp/mb && /tmp/mb
// Build & run on RX 9070 XT (gfx1201):
//   hipcc -O3 -std=c++20 --offload-arch=gfx1201 -Isrc -DUSE_HIPBLAS_ORACLE -DHIPBLAS_V2 \
//     tools/rdna3_microbench.hip src/models/qwen4/rocm/kernels.hip -lhipblas -o /tmp/mb && /tmp/mb

#include "models/qwen4/rocm/kernels.hpp"
#include "models/qwen4/rocm/nvfp4_gfx11.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#ifdef USE_HIPBLAS_ORACLE
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hipblas/hipblas.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define MB_HIP_CHECK(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

#ifdef USE_HIPBLAS_ORACLE
#define MB_HIPBLAS_CHECK(x) do { \
    hipblasStatus_t _s = (x); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "hipBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

__global__ void mb_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sc,
    __hip_bfloat16* __restrict__ out,
    int N, int K) {
    const int groups_per_row = K >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * groups_per_row;
    if (idx >= total) return;
    const uint2 packed = reinterpret_cast<const uint2*>(w)[idx];
    const auto bf = ink::gfx11::unpack(packed.x, packed.y, sc[idx]);
    uint32_t* dst = reinterpret_cast<uint32_t*>(out + idx * 16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = bf.pairs[i];
}
#endif

// Asymmetric 16x16x16 BF16 WMMA smoke kernel: Y[m][n] = sum_k A[m][k] * B_rowmajor[n][k]
__global__ void wmma_16x16_smoke_kernel(
    const __hip_bfloat16* __restrict__ A,
    const __hip_bfloat16* __restrict__ B_nt, // [16, 16] row-major (each row n has k=0..15)
    float* __restrict__ D_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx11_generic__) || \
    defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    const int lane = threadIdx.x & 31;
    const int lane16 = lane & 15;
    const int half = lane >> 4;
    typedef float v8f32 __attribute__((ext_vector_type(8)));
    v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    typedef short v8bf16 __attribute__((ext_vector_type(8)));
    const int k_off = half * 8;
    v8bf16 va = *reinterpret_cast<const v8bf16*>(A + lane16 * 16 + k_off);
    v8bf16 vb = *reinterpret_cast<const v8bf16*>(B_nt + lane16 * 16 + k_off);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
    for (int l = 0; l < 8; ++l) {
        int m = half * 8 + l;
        int n = lane16;
        D_out[m * 16 + n] = acc[l];
    }
#else
    typedef short v16bf16 __attribute__((ext_vector_type(16)));
    v16bf16 va = *reinterpret_cast<const v16bf16*>(A + lane16 * 16);
    v16bf16 vb = *reinterpret_cast<const v16bf16*>(B_nt + lane16 * 16);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc);
    for (int l = 0; l < 8; ++l) {
        int m = (l << 1) + half;
        int n = lane16;
        D_out[m * 16 + n] = acc[l];
    }
#endif
#else
    (void)A; (void)B_nt; (void)D_out;
#endif
}

struct ErrStats {
    float max_abs = 0.0f;
    double cosine = 0.0;
};

static ErrStats compare_bf16(const std::vector<__hip_bfloat16>& got, const std::vector<__hip_bfloat16>& ref) {
    double dot = 0.0, ng = 0.0, nr = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        float g = __bfloat162float(got[i]);
        float r = __bfloat162float(ref[i]);
        float d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        dot += (double)g * r;
        ng += (double)g * g;
        nr += (double)r * r;
    }
    ErrStats st;
    st.max_abs = max_abs;
    st.cosine = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    return st;
}

template <typename Fn>
static float bench_median_ms(Fn&& fn, int warmup = 3, int iters = 10) {
    for (int i = 0; i < warmup; ++i) fn();
    MB_HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev0, ev1;
    MB_HIP_CHECK(hipEventCreate(&ev0));
    MB_HIP_CHECK(hipEventCreate(&ev1));
    std::vector<float> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        MB_HIP_CHECK(hipEventRecord(ev0, nullptr));
        fn();
        MB_HIP_CHECK(hipEventRecord(ev1, nullptr));
        MB_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        MB_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms);
    }
    MB_HIP_CHECK(hipEventDestroy(ev0));
    MB_HIP_CHECK(hipEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main() {
    hipDeviceProp_t prop{};
    MB_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("===========================================================================\n");
    printf("RDNA3/4 (gfx11xx/gfx12xx) MoE Prefill Microbench\n");
    printf("Device: %s | Arch: %s | CUs: %d | WarpSize: %d | VRAM: %.1f GiB\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("===========================================================================\n\n");

    // -----------------------------------------------------------------------
    // 0. Asymmetric 16x16 WMMA smoke sanity check
    // -----------------------------------------------------------------------
    {
        std::vector<__hip_bfloat16> hA(256), hB(256);
        std::vector<float> hRef(256, 0.0f), hGot(256, 0.0f);
        for (int m = 0; m < 16; ++m) {
            for (int k = 0; k < 16; ++k) {
                float a = 0.1f * (float)(m + 1) + 0.03f * (float)(k - 7);
                float b = -0.05f * (float)(m + 2) + 0.07f * (float)(k + 1);
                hA[m * 16 + k] = __float2bfloat16(a);
                hB[m * 16 + k] = __float2bfloat16(b);
            }
        }
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 16; ++n) {
                float s = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    s += __bfloat162float(hA[m * 16 + k]) * __bfloat162float(hB[n * 16 + k]);
                }
                hRef[m * 16 + n] = s;
            }
        }
        __hip_bfloat16 *dA = nullptr, *dB = nullptr;
        float* dD = nullptr;
        MB_HIP_CHECK(hipMalloc(&dA, 256 * 2));
        MB_HIP_CHECK(hipMalloc(&dB, 256 * 2));
        MB_HIP_CHECK(hipMalloc(&dD, 256 * 4));
        MB_HIP_CHECK(hipMemcpy(dA, hA.data(), 256 * 2, hipMemcpyHostToDevice));
        MB_HIP_CHECK(hipMemcpy(dB, hB.data(), 256 * 2, hipMemcpyHostToDevice));
        MB_HIP_CHECK(hipMemset(dD, 0, 256 * 4));
        hipLaunchKernelGGL(wmma_16x16_smoke_kernel, dim3(1), dim3(32), 0, nullptr, dA, dB, dD);
        MB_HIP_CHECK(hipDeviceSynchronize());
        MB_HIP_CHECK(hipMemcpy(hGot.data(), dD, 256 * 4, hipMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int i = 0; i < 256; ++i) max_err = std::max(max_err, std::fabs(hGot[i] - hRef[i]));
        printf("[0] 16x16x16 BF16 WMMA Smoke Check: max_abs_err = %.6f -> %s\n\n",
               max_err, (max_err < 1e-2f) ? "PASS (layout verified, zero transpose!)" : "FAIL (layout mismatch!)");
        MB_HIP_CHECK(hipFree(dA));
        MB_HIP_CHECK(hipFree(dB));
        MB_HIP_CHECK(hipFree(dD));
        if (max_err >= 1e-2f) return 2;
    }

    // -----------------------------------------------------------------------
    // 1. Real Qwen4-35B-A3B MoE layer geometry (E=256, T=2048, K=8, D=2048, inter=512)
    // -----------------------------------------------------------------------
    const int E = 256;
    const int pool_S = 512; // Matches WARPGRID_Q4_COLD_POOL=512 with 50% empty slots
    const int T = 2048;
    const int K = 8;
    const int D = 2048;
    const int inter = 512;
    const int TK = T * K;
    const double flops_per_layer = 2.0 * (double)TK * (double)D * (double)inter * 3.0;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_sc(16, 48); // safe positive FP8 E4M3 scales

    std::vector<__hip_bfloat16> hx((size_t)T * D);
    for (auto& v : hx) v = __float2bfloat16(dist_x(rng));

    std::vector<int32_t> hids(TK), hpool_ids(TK);
    std::vector<float> hweights(TK);
    std::vector<int> perm(E);
    for (int i = 0; i < E; ++i) perm[i] = i;
    for (int t = 0; t < T; ++t) {
        std::shuffle(perm.begin(), perm.end(), rng);
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            hids[t * K + k] = perm[k];
            hweights[t * K + k] = 0.1f + 0.05f * (float)k;
            wsum += hweights[t * K + k];
        }
        for (int k = 0; k < K; ++k) hweights[t * K + k] /= wsum;
    }

    // Shuffled Cold-MoE pool mapping: logical expert e -> pool slot in [0, pool_S)
    std::vector<int32_t> pool_perm(pool_S);
    for (int i = 0; i < pool_S; ++i) pool_perm[i] = i;
    std::shuffle(pool_perm.begin(), pool_perm.end(), rng);
    std::vector<int32_t> h_e_to_slot(E);
    for (int e = 0; e < E; ++e) h_e_to_slot[e] = pool_perm[e];
    for (int i = 0; i < TK; ++i) hpool_ids[i] = h_e_to_slot[hids[i]];

    const size_t gate_w_one = (size_t)inter * (D / 2);
    const size_t gate_sc_one = (size_t)inter * (D / 16);
    const size_t down_w_one = (size_t)D * (inter / 2);
    const size_t down_sc_one = (size_t)D * (inter / 16);

    std::vector<uint8_t> hwg(E * gate_w_one), hwu(E * gate_w_one), hwd(E * down_w_one);
    std::vector<uint8_t> hwg_sc(E * gate_sc_one), hwu_sc(E * gate_sc_one), hwd_sc(E * down_sc_one);
    std::vector<float> hwg_gs(E, 0.05f), hwu_gs(E, 0.05f), hwd_gs(E, 0.05f);
    for (auto& b : hwg) b = (uint8_t)dist_u8(rng);
    for (auto& b : hwu) b = (uint8_t)dist_u8(rng);
    for (auto& b : hwd) b = (uint8_t)dist_u8(rng);
    for (auto& b : hwg_sc) b = (uint8_t)dist_sc(rng);
    for (auto& b : hwu_sc) b = (uint8_t)dist_sc(rng);
    for (auto& b : hwd_sc) b = (uint8_t)dist_sc(rng);

    std::vector<uint8_t> pwg(pool_S * gate_w_one, 0), pwu(pool_S * gate_w_one, 0), pwd(pool_S * down_w_one, 0);
    std::vector<uint8_t> pwg_sc(pool_S * gate_sc_one, 0), pwu_sc(pool_S * gate_sc_one, 0), pwd_sc(pool_S * down_sc_one, 0);
    std::vector<float> pwg_gs(pool_S, 0.0f), pwu_gs(pool_S, 0.0f), pwd_gs(pool_S, 0.0f);
    for (int e = 0; e < E; ++e) {
        int s = h_e_to_slot[e];
        memcpy(pwg.data() + s * gate_w_one, hwg.data() + e * gate_w_one, gate_w_one);
        memcpy(pwu.data() + s * gate_w_one, hwu.data() + e * gate_w_one, gate_w_one);
        memcpy(pwd.data() + s * down_w_one, hwd.data() + e * down_w_one, down_w_one);
        memcpy(pwg_sc.data() + s * gate_sc_one, hwg_sc.data() + e * gate_sc_one, gate_sc_one);
        memcpy(pwu_sc.data() + s * gate_sc_one, hwu_sc.data() + e * gate_sc_one, gate_sc_one);
        memcpy(pwd_sc.data() + s * down_sc_one, hwd_sc.data() + e * down_sc_one, down_sc_one);
        pwg_gs[s] = hwg_gs[e];
        pwu_gs[s] = hwu_gs[e];
        pwd_gs[s] = hwd_gs[e];
    }

    __hip_bfloat16 *dx, *dxs, *dact, *dds, *dout;
    int32_t *dids, *dpool_ids, *dcnt, *doff, *dcur, *dstk, *dt2s, *dtiles;
    float *dwts;
    uint8_t *dwg, *dwu, *dwd, *dwg_sc, *dwu_sc, *dwd_sc;
    float *dwg_gs, *dwu_gs, *dwd_gs;
    uint8_t *dpwg, *dpwu, *dpwd, *dpwg_sc, *dpwu_sc, *dpwd_sc;
    float *dpwg_gs, *dpwu_gs, *dpwd_gs;

    const int max_tiles = (TK + 15) / 16 + pool_S;
    MB_HIP_CHECK(hipMalloc(&dx, sizeof(__hip_bfloat16) * (size_t)T * D));
    MB_HIP_CHECK(hipMalloc(&dxs, sizeof(__hip_bfloat16) * (size_t)TK * D));
    MB_HIP_CHECK(hipMalloc(&dact, sizeof(__hip_bfloat16) * (size_t)TK * inter));
    MB_HIP_CHECK(hipMalloc(&dds, sizeof(__hip_bfloat16) * (size_t)TK * D));
    MB_HIP_CHECK(hipMalloc(&dout, sizeof(__hip_bfloat16) * (size_t)T * D));
    MB_HIP_CHECK(hipMalloc(&dids, sizeof(int32_t) * TK));
    MB_HIP_CHECK(hipMalloc(&dpool_ids, sizeof(int32_t) * TK));
    MB_HIP_CHECK(hipMalloc(&dwts, sizeof(float) * TK));
    MB_HIP_CHECK(hipMalloc(&dcnt, sizeof(int32_t) * pool_S));
    MB_HIP_CHECK(hipMalloc(&doff, sizeof(int32_t) * (pool_S + 1)));
    MB_HIP_CHECK(hipMalloc(&dcur, sizeof(int32_t) * pool_S));
    MB_HIP_CHECK(hipMalloc(&dstk, sizeof(int32_t) * TK));
    MB_HIP_CHECK(hipMalloc(&dt2s, sizeof(int32_t) * TK));
    MB_HIP_CHECK(hipMalloc(&dtiles, sizeof(int32_t) * (1 + 3 * max_tiles)));

    MB_HIP_CHECK(hipMalloc(&dwg, hwg.size())); MB_HIP_CHECK(hipMalloc(&dwu, hwu.size())); MB_HIP_CHECK(hipMalloc(&dwd, hwd.size()));
    MB_HIP_CHECK(hipMalloc(&dwg_sc, hwg_sc.size())); MB_HIP_CHECK(hipMalloc(&dwu_sc, hwu_sc.size())); MB_HIP_CHECK(hipMalloc(&dwd_sc, hwd_sc.size()));
    MB_HIP_CHECK(hipMalloc(&dwg_gs, E * 4)); MB_HIP_CHECK(hipMalloc(&dwu_gs, E * 4)); MB_HIP_CHECK(hipMalloc(&dwd_gs, E * 4));

    MB_HIP_CHECK(hipMalloc(&dpwg, pwg.size())); MB_HIP_CHECK(hipMalloc(&dpwu, pwu.size())); MB_HIP_CHECK(hipMalloc(&dpwd, pwd.size()));
    MB_HIP_CHECK(hipMalloc(&dpwg_sc, pwg_sc.size())); MB_HIP_CHECK(hipMalloc(&dpwu_sc, pwu_sc.size())); MB_HIP_CHECK(hipMalloc(&dpwd_sc, pwd_sc.size()));
    MB_HIP_CHECK(hipMalloc(&dpwg_gs, pool_S * 4)); MB_HIP_CHECK(hipMalloc(&dpwu_gs, pool_S * 4)); MB_HIP_CHECK(hipMalloc(&dpwd_gs, pool_S * 4));

    MB_HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dids, hids.data(), TK * 4, hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dpool_ids, hpool_ids.data(), TK * 4, hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dwts, hweights.data(), TK * 4, hipMemcpyHostToDevice));

    MB_HIP_CHECK(hipMemcpy(dwg, hwg.data(), hwg.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dwu, hwu.data(), hwu.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dwd, hwd.data(), hwd.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dwg_sc, hwg_sc.data(), hwg_sc.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dwu_sc, hwu_sc.data(), hwu_sc.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dwd_sc, hwd_sc.data(), hwd_sc.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dwg_gs, hwg_gs.data(), E * 4, hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dwu_gs, hwu_gs.data(), E * 4, hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dwd_gs, hwd_gs.data(), E * 4, hipMemcpyHostToDevice));

    MB_HIP_CHECK(hipMemcpy(dpwg, pwg.data(), pwg.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dpwu, pwu.data(), pwu.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dpwd, pwd.data(), pwd.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dpwg_sc, pwg_sc.data(), pwg_sc.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dpwu_sc, pwu_sc.data(), pwu_sc.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dpwd_sc, pwd_sc.data(), pwd_sc.size(), hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dpwg_gs, pwg_gs.data(), pool_S * 4, hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dpwu_gs, pwu_gs.data(), pool_S * 4, hipMemcpyHostToDevice));
    MB_HIP_CHECK(hipMemcpy(dpwd_gs, pwd_gs.data(), pool_S * 4, hipMemcpyHostToDevice));

    std::vector<__hip_bfloat16> h_ref((size_t)T * D), h_got((size_t)T * D), h_bm16((size_t)T * D);

    printf("%-40s | %8s | %7s | %8s | %9s | %10s | %s\n",
           "Path", "ms/layer", "TFLOPS", "40L MoE", "Est Full*", "max_err", "cosine");
    printf("-----------------------------------------+----------+---------+----------+-----------+------------+---------\n");

    auto report_row = [&](const char* name, float ms, const ErrStats& err) {
        double tflops = (flops_per_layer / (ms * 1e-3)) / 1e12;
        double moe_toks = (double)T / (40.0 * ms * 1e-3);
        double full_toks = (double)T / ((40.0 * ms + 490.0) * 1e-3);
        printf("%-40s | %8.3f | %7.2f | %6.0f/s | %7.0f/s | %10.5f | %.6f\n",
               name, ms, tflops, moe_toks, full_toks, err.max_abs, err.cosine);
    };

    // Path 1: Per-token scalar
    float ms_pertok = bench_median_ms([&]() {
        ink::launch_qwen4_moe_nvfp4(
            dx, dids, dwts,
            dwg, dwg_sc, dwg_gs, dwu, dwu_sc, dwu_gs, dwd, dwd_sc, dwd_gs,
            dact, dout, T, D, inter, K, nullptr, 0, E);
    }, 1, 3);
    MB_HIP_CHECK(hipMemcpy(h_ref.data(), dout, h_ref.size() * 2, hipMemcpyDeviceToHost));
    report_row("1. Per-token scalar", ms_pertok, {0.0f, 1.0});

    // Path 2: Grouped scalar (WARPGRID_Q4_ROCM_MOE_MODE=scalar)
    setenv("WARPGRID_Q4_ROCM_MOE_MODE", "scalar", 1);
    float ms_gscalar = bench_median_ms([&]() {
        ink::launch_qwen4_moe_nvfp4_prefill(
            dx, dids, dwts,
            dwg, dwg_sc, dwg_gs, dwu, dwu_sc, dwu_gs, dwd, dwd_sc, dwd_gs,
            dcnt, doff, dcur, dstk, dt2s, dxs, dact, dds,
            dout, T, E, D, inter, K, nullptr, 0, E, dtiles);
    }, 2, 5);
    MB_HIP_CHECK(hipMemcpy(h_got.data(), dout, h_got.size() * 2, hipMemcpyDeviceToHost));
    report_row("2. Grouped scalar (baseline)", ms_gscalar, compare_bf16(h_got, h_ref));
    unsetenv("WARPGRID_Q4_ROCM_MOE_MODE");

    // Path 3: Wave32 WMMA BM16 (WARPGRID_Q4_WMMA_FAST=0)
    setenv("WARPGRID_Q4_WMMA_FAST", "0", 1);
    float ms_bm16 = bench_median_ms([&]() {
        ink::launch_qwen4_moe_nvfp4_prefill(
            dx, dids, dwts,
            dwg, dwg_sc, dwg_gs, dwu, dwu_sc, dwu_gs, dwd, dwd_sc, dwd_gs,
            dcnt, doff, dcur, dstk, dt2s, dxs, dact, dds,
            dout, T, E, D, inter, K, nullptr, 0, E, dtiles);
    }, 3, 10);
    MB_HIP_CHECK(hipMemcpy(h_bm16.data(), dout, h_bm16.size() * 2, hipMemcpyDeviceToHost));
    ErrStats err_bm16 = compare_bf16(h_bm16, h_ref);
    report_row("3. RDNA3/4 WMMA BM16 (fast=0)", ms_bm16, err_bm16);

    // Path 4: Wave32 WMMA Packed BM32xBN128 resident (WARPGRID_Q4_WMMA_FAST=1)
    setenv("WARPGRID_Q4_WMMA_FAST", "1", 1);
    float ms_wmma_res = bench_median_ms([&]() {
        ink::launch_qwen4_moe_nvfp4_prefill(
            dx, dids, dwts,
            dwg, dwg_sc, dwg_gs, dwu, dwu_sc, dwu_gs, dwd, dwd_sc, dwd_gs,
            dcnt, doff, dcur, dstk, dt2s, dxs, dact, dds,
            dout, T, E, D, inter, K, nullptr, 0, E, dtiles);
    }, 3, 10);
    MB_HIP_CHECK(hipMemcpy(h_got.data(), dout, h_got.size() * 2, hipMemcpyDeviceToHost));
    ErrStats err_res = compare_bf16(h_got, h_ref);
    report_row("4. RDNA3/4 WMMA Packed BM32 (res)", ms_wmma_res, err_res);

    // Path 5: Wave32 WMMA Packed BM32xBN128 Cold-MoE 512-slot shuffled pool
    float ms_wmma_pool = bench_median_ms([&]() {
        ink::launch_qwen4_moe_nvfp4_prefill(
            dx, dpool_ids, dwts,
            dpwg, dpwg_sc, dpwg_gs, dpwu, dpwu_sc, dpwu_gs, dpwd, dpwd_sc, dpwd_gs,
            dcnt, doff, dcur, dstk, dt2s, dxs, dact, dds,
            dout, T, pool_S, D, inter, K, nullptr, 0, pool_S, dtiles);
    }, 3, 10);
    MB_HIP_CHECK(hipMemcpy(h_got.data(), dout, h_got.size() * 2, hipMemcpyDeviceToHost));
    ErrStats err_pool = compare_bf16(h_got, h_ref);
    report_row("5. RDNA3/4 WMMA Packed BM32 (pool512)", ms_wmma_pool, err_pool);

#ifdef USE_HIPBLAS_ORACLE
    // Path 6: dequant NVFP4->BF16 + hipblasGemmEx oracle
    {
        hipblasHandle_t blas = nullptr;
        MB_HIPBLAS_CHECK(hipblasCreate(&blas));
        __hip_bfloat16 *d_w_tmp = nullptr, *d_g_tmp = nullptr, *d_u_tmp = nullptr;
        MB_HIP_CHECK(hipMalloc(&d_w_tmp, sizeof(__hip_bfloat16) * (size_t)D * inter));
        MB_HIP_CHECK(hipMalloc(&d_g_tmp, sizeof(__hip_bfloat16) * (size_t)TK * inter));
        MB_HIP_CHECK(hipMalloc(&d_u_tmp, sizeof(__hip_bfloat16) * (size_t)TK * inter));

        // Re-run resident sort once so doff/dxs/dt2s reflect logical E=256
        ink::launch_qwen4_moe_nvfp4_prefill(
            dx, dids, dwts,
            dwg, dwg_sc, dwg_gs, dwu, dwu_sc, dwu_gs, dwd, dwd_sc, dwd_gs,
            dcnt, doff, dcur, dstk, dt2s, dxs, dact, dds,
            dout, T, E, D, inter, K, nullptr, 0, E, dtiles);
        MB_HIP_CHECK(hipDeviceSynchronize());

        std::vector<int32_t> h_off(E + 1, 0);
        MB_HIP_CHECK(hipMemcpy(h_off.data(), doff, sizeof(int32_t) * (E + 1), hipMemcpyDeviceToHost));

        auto launch_deq = [&](const uint8_t* w, const uint8_t* sc, __hip_bfloat16* out_w, int N_, int K_) {
            size_t total = (size_t)N_ * (K_ >> 4);
            int blocks = (int)((total + 255) / 256);
            hipLaunchKernelGGL(mb_dequant_nvfp4_to_bf16_kernel, dim3(blocks), dim3(256), 0, nullptr,
                               w, sc, out_w, N_, K_);
        };

        float ms_blas = bench_median_ms([&]() {
            float beta = 0.0f;
            for (int e = 0; e < E; ++e) {
                int s = h_off[e];
                int cnt = h_off[e + 1] - s;
                if (cnt <= 0) continue;
                float ag = hwg_gs[e], au = hwu_gs[e], ad = hwd_gs[e];
                launch_deq(dwg + (size_t)e * gate_w_one, dwg_sc + (size_t)e * gate_sc_one, d_w_tmp, inter, D);
                MB_HIPBLAS_CHECK(hipblasGemmEx(
                    blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    inter, cnt, D, &ag,
                    d_w_tmp, HIP_R_16BF, D,
                    dxs + (size_t)s * D, HIP_R_16BF, D,
                    &beta, d_g_tmp + (size_t)s * inter, HIP_R_16BF, inter,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

                launch_deq(dwu + (size_t)e * gate_w_one, dwu_sc + (size_t)e * gate_sc_one, d_w_tmp, inter, D);
                MB_HIPBLAS_CHECK(hipblasGemmEx(
                    blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    inter, cnt, D, &au,
                    d_w_tmp, HIP_R_16BF, D,
                    dxs + (size_t)s * D, HIP_R_16BF, D,
                    &beta, d_u_tmp + (size_t)s * inter, HIP_R_16BF, inter,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

                ink::launch_qwen4_swiglu(
                    d_g_tmp + (size_t)s * inter, d_u_tmp + (size_t)s * inter,
                    dact + (size_t)s * inter, cnt * inter, nullptr);

                launch_deq(dwd + (size_t)e * down_w_one, dwd_sc + (size_t)e * down_sc_one, d_w_tmp, D, inter);
                MB_HIPBLAS_CHECK(hipblasGemmEx(
                    blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    D, cnt, inter, &ad,
                    d_w_tmp, HIP_R_16BF, inter,
                    dact + (size_t)s * inter, HIP_R_16BF, inter,
                    &beta, dds + (size_t)s * D, HIP_R_16BF, D,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            }
        }, 2, 5);
        std::vector<__hip_bfloat16> h_dds((size_t)TK * D), h_blas_out((size_t)T * D);
        std::vector<int32_t> h_t2s(TK);
        MB_HIP_CHECK(hipMemcpy(h_dds.data(), dds, h_dds.size() * 2, hipMemcpyDeviceToHost));
        MB_HIP_CHECK(hipMemcpy(h_t2s.data(), dt2s, TK * 4, hipMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    int pos = h_t2s[t * K + k];
                    if (pos >= 0) sum += __bfloat162float(h_dds[(size_t)pos * D + d]) * hweights[t * K + k];
                }
                h_blas_out[(size_t)t * D + d] = __float2bfloat16(sum);
            }
        }
        report_row("6. Oracle: dequant+hipBLAS (no scat)", ms_blas, compare_bf16(h_blas_out, h_ref));
        MB_HIP_CHECK(hipFree(d_w_tmp));
        MB_HIP_CHECK(hipFree(d_g_tmp));
        MB_HIP_CHECK(hipFree(d_u_tmp));
        MB_HIPBLAS_CHECK(hipblasDestroy(blas));
    }
#endif

    printf("\nSpeedup (Packed BM32 Pool vs per-token scalar): %.2fx\n", ms_pertok / ms_wmma_pool);
    printf("Speedup (Packed BM32 Res  vs grouped scalar):   %.2fx\n", ms_gscalar / ms_wmma_res);
    printf("Speedup (Packed BM32 Res  vs WMMA BM16):        %.2fx\n", ms_bm16 / ms_wmma_res);
    printf("*Est Full assumes ~490 ms non-MoE overhead across 40 layers (RX 7900 XT baseline).\n");
    const bool wmma_ok = (err_bm16.cosine >= 0.999 && err_res.cosine >= 0.999 && err_pool.cosine >= 0.999);
    printf("WMMA Parity Gate (cos >= 0.999): %s\n", wmma_ok ? "PASS" : "FAIL");

    MB_HIP_CHECK(hipFree(dx)); MB_HIP_CHECK(hipFree(dxs)); MB_HIP_CHECK(hipFree(dact));
    MB_HIP_CHECK(hipFree(dds)); MB_HIP_CHECK(hipFree(dout));
    MB_HIP_CHECK(hipFree(dids)); MB_HIP_CHECK(hipFree(dpool_ids)); MB_HIP_CHECK(hipFree(dwts));
    MB_HIP_CHECK(hipFree(dcnt)); MB_HIP_CHECK(hipFree(doff)); MB_HIP_CHECK(hipFree(dcur));
    MB_HIP_CHECK(hipFree(dstk)); MB_HIP_CHECK(hipFree(dt2s)); MB_HIP_CHECK(hipFree(dtiles));
    MB_HIP_CHECK(hipFree(dwg)); MB_HIP_CHECK(hipFree(dwu)); MB_HIP_CHECK(hipFree(dwd));
    MB_HIP_CHECK(hipFree(dwg_sc)); MB_HIP_CHECK(hipFree(dwu_sc)); MB_HIP_CHECK(hipFree(dwd_sc));
    MB_HIP_CHECK(hipFree(dwg_gs)); MB_HIP_CHECK(hipFree(dwu_gs)); MB_HIP_CHECK(hipFree(dwd_gs));
    MB_HIP_CHECK(hipFree(dpwg)); MB_HIP_CHECK(hipFree(dpwu)); MB_HIP_CHECK(hipFree(dpwd));
    MB_HIP_CHECK(hipFree(dpwg_sc)); MB_HIP_CHECK(hipFree(dpwu_sc)); MB_HIP_CHECK(hipFree(dpwd_sc));
    MB_HIP_CHECK(hipFree(dpwg_gs)); MB_HIP_CHECK(hipFree(dpwu_gs)); MB_HIP_CHECK(hipFree(dpwd_gs));
    return wmma_ok ? 0 : 3;
}
