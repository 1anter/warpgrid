#include "kernels_gguf.cuh"
#include "../csa2_indexer_tile.hpp"
#include "../gguf_iq_tables.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ink::cuda_gguf {

namespace {

__device__ float d_e2m1_lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ float d_iq4nl_lut[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

__device__ uint8_t d_signs_iq2xs[128];
__device__ uint64_t d_iq2xxs_grid[256];
__device__ uint32_t d_iq1s_grid_gpu[2048];

void ensure_iq_tables_uploaded() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        cudaMemcpyToSymbol(d_signs_iq2xs, ink::kSignsIq2xs, sizeof(ink::kSignsIq2xs));
        cudaMemcpyToSymbol(d_iq2xxs_grid, ink::kIq2xxsGrid, sizeof(ink::kIq2xxsGrid));
        cudaMemcpyToSymbol(d_iq1s_grid_gpu, ink::kIq1sGridGpu, sizeof(ink::kIq1sGridGpu));
    });
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t kv_ring_pos(uint32_t pos, uint32_t cap) {
    if (cap == 0u) return pos;
    if ((cap & (cap - 1u)) == 0u) return pos & (cap - 1u);
    return pos % cap;
}

__device__ __forceinline__ uint32_t csa2_map_paged_row(const int32_t* __restrict__ slot_bt,
                                                       uint32_t logical_c, uint32_t epb) {
    if (!slot_bt || epb == 0u) return logical_c;
    uint32_t lb = logical_c / epb;
    uint32_t off = logical_c - lb * epb;
    return (uint32_t)slot_bt[lb] * epb + off;
}

__device__ __forceinline__ float load_f16(const uint8_t* p) {
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0u) return 5.877471754111438e-39f;
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ void get_scale_min_k4(uint32_t j, const uint8_t* scales, uint8_t& sc_out, uint8_t& m_out) {
    if (j < 4u) {
        sc_out = scales[j] & 63u;
        m_out = scales[j + 4u] & 63u;
    } else {
        sc_out = (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6) << 4);
        m_out = (scales[j + 4u] >> 4) | ((scales[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float dot_f32_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    const float* wp = reinterpret_cast<const float*>(w_row);
    float acc = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) acc = fmaf(x_row[k], wp[k], acc);
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_bf16_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(w_row);
    float acc = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        float w = __uint_as_float((uint32_t)wp[k] << 16);
        acc = fmaf(x_row[k], w, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_q8_0_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    uint32_t nb = K >> 5;
    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        float d = load_f16(blk);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2u);
        const float* xp = x_row + (b << 5);
        float sum = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) sum = fmaf(xp[i], (float)qs[i], sum);
        acc = fmaf(d, sum, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq4_nl_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    uint32_t nb = K >> 5;
    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t* blk = w_row + (size_t)b * 18u;
        float d = load_f16(blk);
        const uint8_t* qs = blk + 2u;
        const float* xp = x_row + (b << 5);
        float sum = 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) {
            uint8_t q = qs[i];
            sum = fmaf(xp[i], d_iq4nl_lut[q & 0x0Fu], sum);
            sum = fmaf(xp[i + 16u], d_iq4nl_lut[q >> 4], sum);
        }
        acc = fmaf(d, sum, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_mxfp4_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    uint32_t nb = K >> 5;
    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t* blk = w_row + (size_t)b * 17u;
        float sc = e8m0_to_f32(blk[0]);
        const uint8_t* qs = blk + 1u;
        const float* xp = x_row + (b << 5);
        float sum = 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) {
            uint8_t q = qs[i];
            sum = fmaf(xp[i], d_e2m1_lut[q & 0x0Fu], sum);
            sum = fmaf(xp[i + 16u], d_e2m1_lut[q >> 4], sum);
        }
        acc = fmaf(sc, sum, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_q4_k_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    uint32_t nb = K >> 8;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        float d = load_f16(blk);
        float dmin = load_f16(blk + 2u);
        const uint8_t* scales = blk + 4u;
        const uint8_t* qs = blk + 16u;
        const float* xp = x_row + (b << 8);
        for (uint32_t sb = 0; sb < 4u; ++sb) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4(sb * 2u, scales, sc0, m0);
            get_scale_min_k4(sb * 2u + 1u, scales, sc1, m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            uint8_t q = qs[sb * 32u + lane];
            acc = fmaf(xp[sb * 64u + lane], d1 * (float)(q & 0x0Fu) - min1, acc);
            acc = fmaf(xp[sb * 64u + 32u + lane], d2 * (float)(q >> 4) - min2, acc);
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_q5_k_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    uint32_t nb = K >> 8;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176u;
        float d = load_f16(blk);
        float dmin = load_f16(blk + 2u);
        const uint8_t* scales = blk + 4u;
        const uint8_t* qh = blk + 16u;
        const uint8_t* qs = blk + 48u;
        const float* xp = x_row + (b << 8);
        uint8_t h = qh[lane];
        uint8_t u1 = 1u, u2 = 2u;
        for (uint32_t sb = 0; sb < 4u; ++sb) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4(sb * 2u, scales, sc0, m0);
            get_scale_min_k4(sb * 2u + 1u, scales, sc1, m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            uint8_t q = qs[sb * 32u + lane];
            float wlo = d1 * (float)((q & 0x0Fu) + ((h & u1) ? 16u : 0u)) - min1;
            float whi = d2 * (float)((q >> 4) + ((h & u2) ? 16u : 0u)) - min2;
            acc = fmaf(xp[sb * 64u + lane], wlo, acc);
            acc = fmaf(xp[sb * 64u + 32u + lane], whi, acc);
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_q6_k_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    uint32_t nb = K >> 8;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210u;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128u;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192u);
        float d = load_f16(blk + 208u);
        const float* xp = x_row + (b << 8);
        for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
            const uint8_t* qlp = ql + half_idx * 64u;
            const uint8_t* qhp = qh + half_idx * 32u;
            const int8_t* scp = sc + half_idx * 8u;
            const float* xhp = xp + half_idx * 128u;
            uint32_t is = lane >> 4;
            uint8_t h = qhp[lane];
            int q1 = (int)((qlp[lane] & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((qlp[lane + 32u] & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((qlp[lane] >> 4) | (((h >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((qlp[lane + 32u] >> 4) | (((h >> 6) & 3u) << 4)) - 32;
            float s = xhp[lane] * (float)scp[is + 0u] * (float)q1
                    + xhp[lane + 32u] * (float)scp[is + 2u] * (float)q2
                    + xhp[lane + 64u] * (float)scp[is + 4u] * (float)q3
                    + xhp[lane + 96u] * (float)scp[is + 6u] * (float)q4;
            acc = fmaf(d, s, acc);
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_q2_k_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    uint32_t nb = K >> 8;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 84u;
        const uint8_t* scales = blk;
        const uint8_t* qs = blk + 16u;
        float d = load_f16(blk + 80u);
        float dmin = load_f16(blk + 82u);
        const float* xp = x_row + (b << 8);
        for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
            const uint8_t* qp = qs + half_idx * 32u;
            const float* xhp = xp + half_idx * 128u;
            uint32_t is_base = half_idx * 8u;
            uint32_t is_off = lane >> 4;
            uint8_t qval = qp[lane];
            for (uint32_t j = 0; j < 4u; ++j) {
                uint8_t sc = scales[is_base + j * 2u + is_off];
                float dl = d * (float)(sc & 0x0Fu);
                float ml = dmin * (float)(sc >> 4);
                float w = dl * (float)((qval >> (j * 2u)) & 3u) - ml;
                acc = fmaf(xhp[j * 32u + lane], w, acc);
            }
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq2_xxs_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    uint32_t nb32 = K >> 5;
    float acc = 0.0f;
    for (uint32_t ib32 = lane; ib32 < nb32; ib32 += 32u) {
        uint32_t ibl = ib32 >> 3;
        uint32_t ib = ib32 & 7u;
        const uint8_t* blk = w_row + (size_t)ibl * 66u;
        float d = load_f16(blk);
        const uint8_t* qp = blk + 2u + ib * 8u;
        uint32_t aux_g = (uint32_t)qp[0] | ((uint32_t)qp[1] << 8) | ((uint32_t)qp[2] << 16) | ((uint32_t)qp[3] << 24);
        uint32_t aux_s = (uint32_t)qp[4] | ((uint32_t)qp[5] << 8) | ((uint32_t)qp[6] << 16) | ((uint32_t)qp[7] << 24);
        float db = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
        const float4* x4 = reinterpret_cast<const float4*>(x_row + (ib32 << 5));
        float s = 0.0f;
        #pragma unroll
        for (uint32_t l = 0; l < 4u; ++l) {
            uint64_t g64 = __ldg(&d_iq2xxs_grid[(aux_g >> (l * 8u)) & 0xFFu]);
            uint32_t glo = (uint32_t)g64;
            uint32_t ghi = (uint32_t)(g64 >> 32);
            uint32_t sg = (uint32_t)__ldg(&d_signs_iq2xs[(aux_s >> (7u * l)) & 127u]);
            float4 xlo = x4[l * 2u];
            float4 xhi = x4[l * 2u + 1u];
            s = fmaf((sg & 1u) ? -xlo.x : xlo.x, (float)(glo & 0xFFu), s);
            s = fmaf((sg & 2u) ? -xlo.y : xlo.y, (float)((glo >> 8) & 0xFFu), s);
            s = fmaf((sg & 4u) ? -xlo.z : xlo.z, (float)((glo >> 16) & 0xFFu), s);
            s = fmaf((sg & 8u) ? -xlo.w : xlo.w, (float)(glo >> 24), s);
            s = fmaf((sg & 16u) ? -xhi.x : xhi.x, (float)(ghi & 0xFFu), s);
            s = fmaf((sg & 32u) ? -xhi.y : xhi.y, (float)((ghi >> 8) & 0xFFu), s);
            s = fmaf((sg & 64u) ? -xhi.z : xhi.z, (float)((ghi >> 16) & 0xFFu), s);
            s = fmaf((sg & 128u) ? -xhi.w : xhi.w, (float)(ghi >> 24), s);
        }
        acc = fmaf(db, s, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq1_s_row(const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    uint32_t nb32 = K >> 5;
    float acc = 0.0f;
    for (uint32_t ib32 = lane; ib32 < nb32; ib32 += 32u) {
        uint32_t ibl = ib32 >> 3;
        uint32_t ib = ib32 & 7u;
        const uint8_t* blk = w_row + (size_t)ibl * 50u;
        float d = load_f16(blk);
        uint16_t qh = (uint16_t)blk[34u + ib * 2u] | ((uint16_t)blk[35u + ib * 2u] << 8);
        float dl = d * (float)(2u * (((uint32_t)qh >> 12) & 7u) + 1u);
        float delta = (qh & 0x8000u) ? (-1.125f) : (-0.875f);
        const uint8_t* qs = blk + 2u + ib * 4u;
        const float4* x4 = reinterpret_cast<const float4*>(x_row + (ib32 << 5));
        float s_g = 0.0f;
        float s_x = 0.0f;
        #pragma unroll
        for (uint32_t l = 0; l < 4u; ++l) {
            uint32_t idx = (uint32_t)qs[l] | ((((uint32_t)qh >> (3u * l)) & 7u) << 8);
            uint32_t pk = __ldg(&d_iq1s_grid_gpu[idx]);
            float4 xlo = x4[l * 2u];
            float4 xhi = x4[l * 2u + 1u];
            s_g = fmaf(xlo.x, (float)(pk & 0x0Fu), fmaf(xhi.x, (float)((pk >> 4) & 0x0Fu), s_g));
            s_g = fmaf(xlo.y, (float)((pk >> 8) & 0x0Fu), fmaf(xhi.y, (float)((pk >> 12) & 0x0Fu), s_g));
            s_g = fmaf(xlo.z, (float)((pk >> 16) & 0x0Fu), fmaf(xhi.z, (float)((pk >> 20) & 0x0Fu), s_g));
            s_g = fmaf(xlo.w, (float)((pk >> 24) & 0x0Fu), fmaf(xhi.w, (float)((pk >> 28) & 0x0Fu), s_g));
            s_x += (xlo.x + xlo.y + xlo.z + xlo.w) + (xhi.x + xhi.y + xhi.z + xhi.w);
        }
        acc = fmaf(dl, fmaf(delta, s_x, s_g), acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ size_t dev_row_bytes(GgmlType t, uint32_t K) {
    switch (t) {
        case GgmlType::F32: return (size_t)K * 4u;
        case GgmlType::BF16: return (size_t)K * 2u;
        case GgmlType::Q8_0: return (size_t)(K >> 5) * 34u;
        case GgmlType::IQ4_NL: return (size_t)(K >> 5) * 18u;
        case GgmlType::MXFP4: return (size_t)(K >> 5) * 17u;
        case GgmlType::Q4_K: return (size_t)(K >> 8) * 144u;
        case GgmlType::Q5_K: return (size_t)(K >> 8) * 176u;
        case GgmlType::Q6_K: return (size_t)(K >> 8) * 210u;
        case GgmlType::Q2_K: return (size_t)(K >> 8) * 84u;
        case GgmlType::IQ2_XXS: return (size_t)(K >> 8) * 66u;
        case GgmlType::IQ1_S: return (size_t)(K >> 8) * 50u;
        default: return 0;
    }
}

__device__ __forceinline__ float dot_dispatch(GgmlType t, const float* x_row, const uint8_t* w_row, uint32_t K, uint32_t lane) {
    switch (t) {
        case GgmlType::F32: return dot_f32_row(x_row, w_row, K, lane);
        case GgmlType::BF16: return dot_bf16_row(x_row, w_row, K, lane);
        case GgmlType::Q8_0: return dot_q8_0_row(x_row, w_row, K, lane);
        case GgmlType::IQ4_NL: return dot_iq4_nl_row(x_row, w_row, K, lane);
        case GgmlType::MXFP4: return dot_mxfp4_row(x_row, w_row, K, lane);
        case GgmlType::Q4_K: return dot_q4_k_row(x_row, w_row, K, lane);
        case GgmlType::Q5_K: return dot_q5_k_row(x_row, w_row, K, lane);
        case GgmlType::Q6_K: return dot_q6_k_row(x_row, w_row, K, lane);
        case GgmlType::Q2_K: return dot_q2_k_row(x_row, w_row, K, lane);
        case GgmlType::IQ2_XXS: return dot_iq2_xxs_row(x_row, w_row, K, lane);
        case GgmlType::IQ1_S: return dot_iq1_s_row(x_row, w_row, K, lane);
        default: return 0.0f;
    }
}

__global__ void k_gguf_gemv_q6_k_multi(const float* X, const uint8_t* W, float* Y,
                                       uint32_t M, uint32_t N, uint32_t K) {
    uint32_t m0 = blockIdx.y * 6u;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n = blockIdx.x * 4u + warp;
    if (m0 >= M || n >= N) return;
    uint32_t tm = (M - m0 < 6u) ? (M - m0) : 6u;
    uint32_t nb = K >> 8;
    size_t rb = (size_t)nb * 210u;
    const uint8_t* w0 = W + (size_t)n * rb;
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t is = lane >> 4;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w0 + (size_t)b * 210u;
        float d = load_f16(blk + 208u);
        uint32_t x_off = b << 8;
        #pragma unroll
        for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
            const uint8_t* qlp = blk + half_idx * 64u;
            const uint8_t* qhp = blk + 128u + half_idx * 32u;
            const int8_t* scp = reinterpret_cast<const int8_t*>(blk + 192u + half_idx * 8u);
            uint8_t h = __ldg(qhp + lane);
            uint8_t ql0 = __ldg(qlp + lane);
            uint8_t ql1 = __ldg(qlp + lane + 32u);
            float w1 = d * (float)__ldg(scp + is + 0u) * (float)((int)((ql0 & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32);
            float w2 = d * (float)__ldg(scp + is + 2u) * (float)((int)((ql1 & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32);
            float w3 = d * (float)__ldg(scp + is + 4u) * (float)((int)((ql0 >> 4) | (((h >> 4) & 3u) << 4)) - 32);
            float w4 = d * (float)__ldg(scp + is + 6u) * (float)((int)((ql1 >> 4) | (((h >> 6) & 3u) << 4)) - 32);
            uint32_t xh = x_off + half_idx * 128u + lane;
            #pragma unroll
            for (uint32_t i = 0; i < 6u; ++i) {
                if (i < tm) {
                    const float* xp = X + (size_t)(m0 + i) * K + xh;
                    acc[i] = fmaf(xp[0], w1, fmaf(xp[32], w2, fmaf(xp[64], w3, fmaf(xp[96], w4, acc[i]))));
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t i = 0; i < 6u; ++i) {
        if (i < tm) {
            float s = warp_sum(acc[i]);
            if (lane == 0u) Y[(size_t)(m0 + i) * N + n] = s;
        }
    }
}

__global__ void k_gguf_gemv_q6_k_2r(const float* X, const uint8_t* W, float* Y,
                                    uint32_t M, uint32_t N, uint32_t K) {
    uint32_t m = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (m >= M || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    uint32_t nb = K >> 8;
    size_t rb = (size_t)nb * 210u;
    const float* x_row = X + (size_t)m * K;
    const uint8_t* w0 = W + (size_t)n0 * rb;
    const uint8_t* w1 = has1 ? (w0 + rb) : w0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint32_t is = lane >> 4;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* b0 = w0 + (size_t)b * 210u;
        const uint8_t* b1 = w1 + (size_t)b * 210u;
        float d0 = load_f16(b0 + 208u);
        float d1 = has1 ? load_f16(b1 + 208u) : 0.0f;
        const float* xp = x_row + (b << 8);
        #pragma unroll
        for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
            const float* xhp = xp + half_idx * 128u;
            float x0 = xhp[lane];
            float x1 = xhp[lane + 32u];
            float x2 = xhp[lane + 64u];
            float x3 = xhp[lane + 96u];
            {
                const uint8_t* qlp = b0 + half_idx * 64u;
                const uint8_t* qhp = b0 + 128u + half_idx * 32u;
                const int8_t* scp = reinterpret_cast<const int8_t*>(b0 + 192u + half_idx * 8u);
                uint8_t h = qhp[lane];
                uint8_t ql0 = qlp[lane];
                uint8_t ql1 = qlp[lane + 32u];
                int q1 = (int)((ql0 & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql1 & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql0 >> 4) | (((h >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql1 >> 4) | (((h >> 6) & 3u) << 4)) - 32;
                float s = x0 * (float)scp[is + 0u] * (float)q1
                        + x1 * (float)scp[is + 2u] * (float)q2
                        + x2 * (float)scp[is + 4u] * (float)q3
                        + x3 * (float)scp[is + 6u] * (float)q4;
                acc0 = fmaf(d0, s, acc0);
            }
            if (has1) {
                const uint8_t* qlp = b1 + half_idx * 64u;
                const uint8_t* qhp = b1 + 128u + half_idx * 32u;
                const int8_t* scp = reinterpret_cast<const int8_t*>(b1 + 192u + half_idx * 8u);
                uint8_t h = qhp[lane];
                uint8_t ql0 = qlp[lane];
                uint8_t ql1 = qlp[lane + 32u];
                int q1 = (int)((ql0 & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql1 & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql0 >> 4) | (((h >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql1 >> 4) | (((h >> 6) & 3u) << 4)) - 32;
                float s = x0 * (float)scp[is + 0u] * (float)q1
                        + x1 * (float)scp[is + 2u] * (float)q2
                        + x2 * (float)scp[is + 4u] * (float)q3
                        + x3 * (float)scp[is + 6u] * (float)q4;
                acc1 = fmaf(d1, s, acc1);
            }
        }
    }
    float s0 = warp_sum(acc0);
    float s1 = has1 ? warp_sum(acc1) : 0.0f;
    if (lane == 0u) {
        Y[(size_t)m * N + n0] = s0;
        if (has1) Y[(size_t)m * N + n0 + 1u] = s1;
    }
}

__global__ void k_gguf_grouped_gemv_q6_k_multi(const float* X, const uint8_t* W, float* Y,
                                               uint32_t T, uint32_t G, uint32_t N, uint32_t K,
                                               uint32_t group_stride_bytes) {
    uint32_t t0 = (blockIdx.y / G) * 6u;
    uint32_t g = blockIdx.y % G;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n = blockIdx.x * 4u + warp;
    if (t0 >= T || n >= N) return;
    uint32_t tm = (T - t0 < 6u) ? (T - t0) : 6u;
    uint32_t nb = K >> 8;
    size_t rb = (size_t)nb * 210u;
    const uint8_t* w0 = W + (size_t)g * group_stride_bytes + (size_t)n * rb;
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t is = lane >> 4;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w0 + (size_t)b * 210u;
        float d = load_f16(blk + 208u);
        uint32_t x_off = b << 8;
        #pragma unroll
        for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
            const uint8_t* qlp = blk + half_idx * 64u;
            const uint8_t* qhp = blk + 128u + half_idx * 32u;
            const int8_t* scp = reinterpret_cast<const int8_t*>(blk + 192u + half_idx * 8u);
            uint8_t h = __ldg(qhp + lane);
            uint8_t ql0 = __ldg(qlp + lane);
            uint8_t ql1 = __ldg(qlp + lane + 32u);
            float w1 = d * (float)__ldg(scp + is + 0u) * (float)((int)((ql0 & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32);
            float w2 = d * (float)__ldg(scp + is + 2u) * (float)((int)((ql1 & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32);
            float w3 = d * (float)__ldg(scp + is + 4u) * (float)((int)((ql0 >> 4) | (((h >> 4) & 3u) << 4)) - 32);
            float w4 = d * (float)__ldg(scp + is + 6u) * (float)((int)((ql1 >> 4) | (((h >> 6) & 3u) << 4)) - 32);
            uint32_t xh = x_off + half_idx * 128u + lane;
            #pragma unroll
            for (uint32_t i = 0; i < 6u; ++i) {
                if (i < tm) {
                    const float* xp = X + (size_t)((t0 + i) * G + g) * K + xh;
                    acc[i] = fmaf(xp[0], w1, fmaf(xp[32], w2, fmaf(xp[64], w3, fmaf(xp[96], w4, acc[i]))));
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t i = 0; i < 6u; ++i) {
        if (i < tm) {
            float s = warp_sum(acc[i]);
            if (lane == 0u) Y[(size_t)((t0 + i) * G + g) * N + n] = s;
        }
    }
}

__global__ void k_gguf_grouped_gemv_q6_k_2r(const float* X, const uint8_t* W, float* Y,
                                            uint32_t T, uint32_t G, uint32_t N, uint32_t K,
                                            uint32_t group_stride_bytes) {
    uint32_t tg = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (tg >= T * G || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    uint32_t g = tg % G;
    uint32_t nb = K >> 8;
    size_t rb = (size_t)nb * 210u;
    const float* x_row = X + (size_t)tg * K;
    const uint8_t* w0 = W + (size_t)g * group_stride_bytes + (size_t)n0 * rb;
    const uint8_t* w1 = has1 ? (w0 + rb) : w0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint32_t is = lane >> 4;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* b0 = w0 + (size_t)b * 210u;
        const uint8_t* b1 = w1 + (size_t)b * 210u;
        float d0 = load_f16(b0 + 208u);
        float d1 = has1 ? load_f16(b1 + 208u) : 0.0f;
        const float* xp = x_row + (b << 8);
        #pragma unroll
        for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
            const float* xhp = xp + half_idx * 128u;
            float x0 = xhp[lane];
            float x1 = xhp[lane + 32u];
            float x2 = xhp[lane + 64u];
            float x3 = xhp[lane + 96u];
            {
                const uint8_t* qlp = b0 + half_idx * 64u;
                const uint8_t* qhp = b0 + 128u + half_idx * 32u;
                const int8_t* scp = reinterpret_cast<const int8_t*>(b0 + 192u + half_idx * 8u);
                uint8_t h = qhp[lane];
                uint8_t ql0 = qlp[lane];
                uint8_t ql1 = qlp[lane + 32u];
                int q1 = (int)((ql0 & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql1 & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql0 >> 4) | (((h >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql1 >> 4) | (((h >> 6) & 3u) << 4)) - 32;
                float s = x0 * (float)scp[is + 0u] * (float)q1
                        + x1 * (float)scp[is + 2u] * (float)q2
                        + x2 * (float)scp[is + 4u] * (float)q3
                        + x3 * (float)scp[is + 6u] * (float)q4;
                acc0 = fmaf(d0, s, acc0);
            }
            if (has1) {
                const uint8_t* qlp = b1 + half_idx * 64u;
                const uint8_t* qhp = b1 + 128u + half_idx * 32u;
                const int8_t* scp = reinterpret_cast<const int8_t*>(b1 + 192u + half_idx * 8u);
                uint8_t h = qhp[lane];
                uint8_t ql0 = qlp[lane];
                uint8_t ql1 = qlp[lane + 32u];
                int q1 = (int)((ql0 & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql1 & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql0 >> 4) | (((h >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql1 >> 4) | (((h >> 6) & 3u) << 4)) - 32;
                float s = x0 * (float)scp[is + 0u] * (float)q1
                        + x1 * (float)scp[is + 2u] * (float)q2
                        + x2 * (float)scp[is + 4u] * (float)q3
                        + x3 * (float)scp[is + 6u] * (float)q4;
                acc1 = fmaf(d1, s, acc1);
            }
        }
    }
    float s0 = warp_sum(acc0);
    float s1 = has1 ? warp_sum(acc1) : 0.0f;
    if (lane == 0u) {
        Y[(size_t)tg * N + n0] = s0;
        if (has1) Y[(size_t)tg * N + n0 + 1u] = s1;
    }
}

__global__ void k_gguf_gemv_gate_up_swiglu(GgmlType type, const float* X, const uint8_t* Wg, const uint8_t* Wu,
                                           float* Y, uint32_t M, uint32_t N, uint32_t K, float clamp_val) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (m >= M || n >= N) return;
    size_t rb = dev_row_bytes(type, K);
    const float* x_row = X + (size_t)m * K;
    float gv = dot_dispatch(type, x_row, Wg + (size_t)n * rb, K, lane);
    float uv = dot_dispatch(type, x_row, Wu + (size_t)n * rb, K, lane);
    if (lane == 0u) {
        if (clamp_val > 0.0f) {
            gv = fminf(fmaxf(gv, -clamp_val), clamp_val);
            uv = fminf(fmaxf(uv, -clamp_val), clamp_val);
        }
        Y[(size_t)m * N + n] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

__global__ void k_gguf_gemv_gate_up_swiglu_q6_k(const float* X, const uint8_t* Wg, const uint8_t* Wu,
                                                float* Y, uint32_t M, uint32_t N, uint32_t K, float clamp_val) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (m >= M || n >= N) return;
    uint32_t nb = K >> 8;
    size_t rb = (size_t)nb * 210u;
    const float* x_row = X + (size_t)m * K;
    const uint8_t* wg = Wg + (size_t)n * rb;
    const uint8_t* wu = Wu + (size_t)n * rb;
    float accg = 0.0f, accu = 0.0f;
    uint32_t is = lane >> 4;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* bg = wg + (size_t)b * 210u;
        const uint8_t* bu = wu + (size_t)b * 210u;
        float dg = load_f16(bg + 208u);
        float du = load_f16(bu + 208u);
        const float* xp = x_row + (b << 8);
        #pragma unroll
        for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
            const float* xhp = xp + half_idx * 128u;
            float x0 = xhp[lane], x1 = xhp[lane + 32u], x2 = xhp[lane + 64u], x3 = xhp[lane + 96u];
            {
                const uint8_t* qlp = bg + half_idx * 64u;
                const uint8_t* qhp = bg + 128u + half_idx * 32u;
                const int8_t* scp = reinterpret_cast<const int8_t*>(bg + 192u + half_idx * 8u);
                uint8_t h = qhp[lane], ql0 = qlp[lane], ql1 = qlp[lane + 32u];
                int q1 = (int)((ql0 & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql1 & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql0 >> 4) | (((h >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql1 >> 4) | (((h >> 6) & 3u) << 4)) - 32;
                accg = fmaf(dg, x0 * (float)scp[is] * (float)q1 + x1 * (float)scp[is + 2u] * (float)q2 +
                                x2 * (float)scp[is + 4u] * (float)q3 + x3 * (float)scp[is + 6u] * (float)q4, accg);
            }
            {
                const uint8_t* qlp = bu + half_idx * 64u;
                const uint8_t* qhp = bu + 128u + half_idx * 32u;
                const int8_t* scp = reinterpret_cast<const int8_t*>(bu + 192u + half_idx * 8u);
                uint8_t h = qhp[lane], ql0 = qlp[lane], ql1 = qlp[lane + 32u];
                int q1 = (int)((ql0 & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql1 & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql0 >> 4) | (((h >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql1 >> 4) | (((h >> 6) & 3u) << 4)) - 32;
                accu = fmaf(du, x0 * (float)scp[is] * (float)q1 + x1 * (float)scp[is + 2u] * (float)q2 +
                                x2 * (float)scp[is + 4u] * (float)q3 + x3 * (float)scp[is + 6u] * (float)q4, accu);
            }
        }
    }
    float gv = warp_sum(accg);
    float uv = warp_sum(accu);
    if (lane == 0u) {
        if (clamp_val > 0.0f) {
            gv = fminf(fmaxf(gv, -clamp_val), clamp_val);
            uv = fminf(fmaxf(uv, -clamp_val), clamp_val);
        }
        Y[(size_t)m * N + n] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

__global__ void k_gguf_gemv_f32_2r(const float* X, const float* W, float* Y,
                                   uint32_t M, uint32_t N, uint32_t K) {
    uint32_t m = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (m >= M || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)m * K);
    const float4* w0 = reinterpret_cast<const float4*>(W + (size_t)n0 * K);
    const float4* w1 = has1 ? reinterpret_cast<const float4*>(W + (size_t)(n0 + 1u) * K) : w0;
    uint32_t k4 = K >> 2;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t k = lane; k < k4; k += 32u) {
        float4 xv = x4[k];
        float4 v0 = w0[k];
        a0 = fmaf(xv.x, v0.x, fmaf(xv.y, v0.y, fmaf(xv.z, v0.z, fmaf(xv.w, v0.w, a0))));
        if (has1) {
            float4 v1 = w1[k];
            a1 = fmaf(xv.x, v1.x, fmaf(xv.y, v1.y, fmaf(xv.z, v1.z, fmaf(xv.w, v1.w, a1))));
        }
    }
    float s0 = warp_sum(a0);
    float s1 = has1 ? warp_sum(a1) : 0.0f;
    if (lane == 0u) {
        Y[(size_t)m * N + n0] = s0;
        if (has1) Y[(size_t)m * N + n0 + 1u] = s1;
    }
}

__global__ void k_gguf_gemv_q5_k_2r(const float* X, const uint8_t* W, float* Y,
                                    uint32_t M, uint32_t N, uint32_t K) {
    uint32_t m = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (m >= M || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    size_t rb = (size_t)(K >> 8) * 176u;
    const float* x_row = X + (size_t)m * K;
    float s0 = dot_q5_k_row(x_row, W + (size_t)n0 * rb, K, lane);
    float s1 = has1 ? dot_q5_k_row(x_row, W + (size_t)(n0 + 1u) * rb, K, lane) : 0.0f;
    if (lane == 0u) {
        Y[(size_t)m * N + n0] = s0;
        if (has1) Y[(size_t)m * N + n0 + 1u] = s1;
    }
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16_2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    return (uint32_t)f32_to_bf16_rn_bits(a) | ((uint32_t)f32_to_bf16_rn_bits(b) << 16);
#endif
}

__global__ void k_gguf_gemv_bf16_wide(const float* __restrict__ X, const uint8_t* __restrict__ W,
                                      float* __restrict__ Y, uint32_t M, uint32_t N, uint32_t K) {
    uint32_t n = blockIdx.x;
    uint32_t m = blockIdx.y;
    if (n >= N || m >= M) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)m * K);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * (size_t)K * 2u);
    uint32_t k8 = K >> 3;
    float acc = 0.0f;
    for (uint32_t i = tid; i < k8; i += 256u) {
        uint4 wv = w4[i];
        float4 xa = x4[i * 2u];
        float4 xb = x4[i * 2u + 1u];
        acc = fmaf(xa.x, __uint_as_float((wv.x & 0xFFFFu) << 16), acc);
        acc = fmaf(xa.y, __uint_as_float(wv.x & 0xFFFF0000u), acc);
        acc = fmaf(xa.z, __uint_as_float((wv.y & 0xFFFFu) << 16), acc);
        acc = fmaf(xa.w, __uint_as_float(wv.y & 0xFFFF0000u), acc);
        acc = fmaf(xb.x, __uint_as_float((wv.z & 0xFFFFu) << 16), acc);
        acc = fmaf(xb.y, __uint_as_float(wv.z & 0xFFFF0000u), acc);
        acc = fmaf(xb.z, __uint_as_float((wv.w & 0xFFFFu) << 16), acc);
        acc = fmaf(xb.w, __uint_as_float(wv.w & 0xFFFF0000u), acc);
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? s_w[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0u) Y[(size_t)m * N + n] = v;
    }
}

__global__ void k_gguf_gemv_bf16_2r(const float* X, const uint8_t* W, float* Y,
                                    uint32_t M, uint32_t N, uint32_t K) {
    uint32_t m = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (m >= M || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    size_t rb = (size_t)K * 2u;
    const float* x_row = X + (size_t)m * K;
    float s0 = dot_bf16_row(x_row, W + (size_t)n0 * rb, K, lane);
    float s1 = has1 ? dot_bf16_row(x_row, W + (size_t)(n0 + 1u) * rb, K, lane) : 0.0f;
    if (lane == 0u) {
        Y[(size_t)m * N + n0] = s0;
        if (has1) Y[(size_t)m * N + n0 + 1u] = s1;
    }
}

template <uint32_t M_STATIC>
__global__ void k_gguf_gemv_bf16_multi(const float* __restrict__ X, const uint8_t* __restrict__ W,
                                       float* __restrict__ Y, uint32_t N, uint32_t K) {
    uint32_t tid = threadIdx.x;
    uint32_t row_in_blk = tid >> 6; // 0 or 1 (64 threads = 2 warps per row)
    uint32_t sub = tid & 63u;
    uint32_t n = blockIdx.x * 2u + row_in_blk;
    if (n >= N) return;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t k8 = K >> 3;
    uint32_t k4 = K >> 2;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * (size_t)K * 2u);
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float acc[M_STATIC];
    #pragma unroll
    for (uint32_t m = 0u; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (uint32_t i = sub; i < k8; i += 64u) {
        uint4 wv = __ldg(w4 + i);
        float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
        float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
        float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        float w4f = __uint_as_float((wv.z & 0xFFFFu) << 16);
        float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
        float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
        uint32_t xi = i << 1;
        #pragma unroll
        for (uint32_t m = 0u; m < M_STATIC; ++m) {
            float4 xa = __ldg(x4 + (size_t)m * k4 + xi);
            float4 xb = __ldg(x4 + (size_t)m * k4 + xi + 1u);
            float a = acc[m];
            a = fmaf(xa.x, w0, a);
            a = fmaf(xa.y, w1, a);
            a = fmaf(xa.z, w2, a);
            a = fmaf(xa.w, w3, a);
            a = fmaf(xb.x, w4f, a);
            a = fmaf(xb.y, w5, a);
            a = fmaf(xb.z, w6, a);
            a = fmaf(xb.w, w7, a);
            acc[m] = a;
        }
    }
    __shared__ float s_w[2][M_STATIC][2];
    #pragma unroll
    for (uint32_t m = 0u; m < M_STATIC; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0u) s_w[row_in_blk][m][warp & 1u] = s;
    }
    __syncthreads();
    if ((warp & 1u) == 0u && lane < M_STATIC) {
        Y[(size_t)lane * N + n] = s_w[row_in_blk][lane][0] + s_w[row_in_blk][lane][1];
    }
}

__global__ void k_gguf_gemv_bf16_xbf16_wide(const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
                                             float* __restrict__ Y, uint32_t M, uint32_t N, uint32_t K) {
    uint32_t n = blockIdx.x;
    uint32_t m = blockIdx.y;
    if (n >= N || m >= M) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * (size_t)K * 2u);
    uint32_t k8 = K >> 3;
    float acc = 0.0f;
    for (uint32_t i = tid; i < k8; i += 256u) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        acc = fmaf(__uint_as_float((xv.x & 0xFFFFu) << 16), __uint_as_float((wv.x & 0xFFFFu) << 16), acc);
        acc = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(wv.x & 0xFFFF0000u), acc);
        acc = fmaf(__uint_as_float((xv.y & 0xFFFFu) << 16), __uint_as_float((wv.y & 0xFFFFu) << 16), acc);
        acc = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(wv.y & 0xFFFF0000u), acc);
        acc = fmaf(__uint_as_float((xv.z & 0xFFFFu) << 16), __uint_as_float((wv.z & 0xFFFFu) << 16), acc);
        acc = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(wv.z & 0xFFFF0000u), acc);
        acc = fmaf(__uint_as_float((xv.w & 0xFFFFu) << 16), __uint_as_float((wv.w & 0xFFFFu) << 16), acc);
        acc = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(wv.w & 0xFFFF0000u), acc);
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? s_w[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0u) Y[(size_t)m * N + n] = v;
    }
}

template <uint32_t M_STATIC>
__global__ void k_gguf_gemv_bf16_xbf16_wide_sk(const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
                                                float* __restrict__ Y, uint32_t N, uint32_t K, uint32_t sk) {
    uint32_t n = blockIdx.x;
    uint32_t sk_id = blockIdx.y;
    if (n >= N) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t k8 = K >> 3;
    uint32_t per = (k8 + sk - 1u) / sk;
    uint32_t i_start = sk_id * per;
    uint32_t i_end = min(k8, i_start + per);
    if (i_start >= i_end) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * (size_t)K * 2u);
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    float acc[M_STATIC];
    #pragma unroll
    for (uint32_t m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (uint32_t i = i_start + tid; i < i_end; i += 256u) {
        uint4 wv = __ldg(w4 + i);
        float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
        float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
        float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        float w4f = __uint_as_float((wv.z & 0xFFFFu) << 16);
        float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
        float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
        #pragma unroll
        for (uint32_t m = 0; m < M_STATIC; ++m) {
            uint4 xv = __ldg(x4 + (size_t)m * k8 + i);
            float a = acc[m];
            a = fmaf(__uint_as_float((xv.x & 0xFFFFu) << 16), w0, a);
            a = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w1, a);
            a = fmaf(__uint_as_float((xv.y & 0xFFFFu) << 16), w2, a);
            a = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w3, a);
            a = fmaf(__uint_as_float((xv.z & 0xFFFFu) << 16), w4f, a);
            a = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), w5, a);
            a = fmaf(__uint_as_float((xv.w & 0xFFFFu) << 16), w6, a);
            a = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), w7, a);
            acc[m] = a;
        }
    }
    __shared__ float s_w[M_STATIC][8];
    #pragma unroll
    for (uint32_t m = 0; m < M_STATIC; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        #pragma unroll
        for (uint32_t m = 0; m < M_STATIC; ++m) {
            float v = (lane < 8u) ? s_w[m][lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0u) atomicAdd(&Y[(size_t)m * N + n], v);
        }
    }
}

__global__ void k_gguf_gemv_bf16_xbf16_2r(const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
                                           float* __restrict__ Y, uint32_t M, uint32_t N, uint32_t K) {
    uint32_t m = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (m >= M || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    const uint16_t* xr = X + (size_t)m * K;
    const uint16_t* w0 = reinterpret_cast<const uint16_t*>(W) + (size_t)n0 * K;
    const uint16_t* w1 = has1 ? (reinterpret_cast<const uint16_t*>(W) + (size_t)(n0 + 1u) * K) : nullptr;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        float xv = bf16_bits_to_f32(xr[k]);
        s0 = fmaf(xv, bf16_bits_to_f32(w0[k]), s0);
        if (has1) s1 = fmaf(xv, bf16_bits_to_f32(w1[k]), s1);
    }
    s0 = warp_sum(s0);
    s1 = warp_sum(s1);
    if (lane == 0u) {
        Y[(size_t)m * N + n0] = s0;
        if (has1) Y[(size_t)m * N + n0 + 1u] = s1;
    }
}

__global__ void k_gguf_moe_gate_up_swiglu_iq1_s(const float* X, const uint8_t* Wg, const uint8_t* Wu,
                                                const int32_t* topk_ids, float* Y,
                                                uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                                                uint32_t expert_stride_bytes, float clamp_val,
                                                uint32_t e_start, uint32_t e_count) {
    uint32_t tr = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (tr >= T * top_k || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    int32_t e_id = topk_ids[tr];
    if (e_id < (int32_t)e_start || (e_count > 0u && (uint32_t)(e_id - (int32_t)e_start) >= e_count)) {
        if (lane == 0u) {
            Y[(size_t)tr * N + n0] = 0.0f;
            if (has1) Y[(size_t)tr * N + n0 + 1u] = 0.0f;
        }
        return;
    }
    uint32_t local_e = (uint32_t)(e_id - (int32_t)e_start);
    uint32_t t = tr / top_k;
    size_t rb = (size_t)(K >> 8) * 50u;
    size_t off0 = (size_t)local_e * expert_stride_bytes + (size_t)n0 * rb;
    const uint8_t* wg0 = Wg + off0;
    const uint8_t* wu0 = Wu + off0;
    const uint8_t* wg1 = has1 ? (wg0 + rb) : wg0;
    const uint8_t* wu1 = has1 ? (wu0 + rb) : wu0;
    const float* x_row = X + (size_t)t * K;
    uint32_t nb32 = K >> 5;
    float accg0 = 0.0f, accu0 = 0.0f, accg1 = 0.0f, accu1 = 0.0f;
    for (uint32_t ib32 = lane; ib32 < nb32; ib32 += 32u) {
        uint32_t ibl = ib32 >> 3;
        uint32_t ib = ib32 & 7u;
        const float4* x4 = reinterpret_cast<const float4*>(x_row + (ib32 << 5));
        float4 xl0 = x4[0], xh0 = x4[1], xl1 = x4[2], xh1 = x4[3];
        float4 xl2 = x4[4], xh2 = x4[5], xl3 = x4[6], xh3 = x4[7];
        float sx = (xl0.x + xl0.y + xl0.z + xl0.w + xh0.x + xh0.y + xh0.z + xh0.w) +
                   (xl1.x + xl1.y + xl1.z + xl1.w + xh1.x + xh1.y + xh1.z + xh1.w) +
                   (xl2.x + xl2.y + xl2.z + xl2.w + xh2.x + xh2.y + xh2.z + xh2.w) +
                   (xl3.x + xl3.y + xl3.z + xl3.w + xh3.x + xh3.y + xh3.z + xh3.w);
        auto eval_blk = [&](const uint8_t* w_row) -> float {
            const uint8_t* blk = w_row + (size_t)ibl * 50u;
            float d = load_f16(blk);
            uint16_t qh = (uint16_t)blk[34u + ib * 2u] | ((uint16_t)blk[35u + ib * 2u] << 8);
            float dl = d * (float)(2u * (((uint32_t)qh >> 12) & 7u) + 1u);
            float delta = (qh & 0x8000u) ? (-1.125f) : (-0.875f);
            const uint8_t* qs = blk + 2u + ib * 4u;
            float sg = 0.0f;
            auto acc4 = [&](uint32_t l, float4 xlo, float4 xhi) {
                uint32_t idx = (uint32_t)qs[l] | ((((uint32_t)qh >> (3u * l)) & 7u) << 8);
                uint32_t pk = __ldg(&d_iq1s_grid_gpu[idx]);
                sg = fmaf(xlo.x, (float)(pk & 0x0Fu), fmaf(xhi.x, (float)((pk >> 4) & 0x0Fu), sg));
                sg = fmaf(xlo.y, (float)((pk >> 8) & 0x0Fu), fmaf(xhi.y, (float)((pk >> 12) & 0x0Fu), sg));
                sg = fmaf(xlo.z, (float)((pk >> 16) & 0x0Fu), fmaf(xhi.z, (float)((pk >> 20) & 0x0Fu), sg));
                sg = fmaf(xlo.w, (float)((pk >> 24) & 0x0Fu), fmaf(xhi.w, (float)((pk >> 28) & 0x0Fu), sg));
            };
            acc4(0u, xl0, xh0);
            acc4(1u, xl1, xh1);
            acc4(2u, xl2, xh2);
            acc4(3u, xl3, xh3);
            return dl * fmaf(delta, sx, sg);
        };
        accg0 += eval_blk(wg0);
        accu0 += eval_blk(wu0);
        if (has1) {
            accg1 += eval_blk(wg1);
            accu1 += eval_blk(wu1);
        }
    }
    float gv0 = warp_sum(accg0), uv0 = warp_sum(accu0);
    float gv1 = has1 ? warp_sum(accg1) : 0.0f;
    float uv1 = has1 ? warp_sum(accu1) : 0.0f;
    if (lane == 0u) {
        if (clamp_val > 0.0f) {
            gv0 = fminf(fmaxf(gv0, -clamp_val), clamp_val);
            uv0 = fminf(fmaxf(uv0, -clamp_val), clamp_val);
        }
        Y[(size_t)tr * N + n0] = (gv0 / (1.0f + expf(-gv0))) * uv0;
        if (has1) {
            if (clamp_val > 0.0f) {
                gv1 = fminf(fmaxf(gv1, -clamp_val), clamp_val);
                uv1 = fminf(fmaxf(uv1, -clamp_val), clamp_val);
            }
            Y[(size_t)tr * N + n0 + 1u] = (gv1 / (1.0f + expf(-gv1))) * uv1;
        }
    }
}

__global__ void k_gguf_moe_gate_up_swiglu_iq2_xxs(const float* X, const uint8_t* Wg, const uint8_t* Wu,
                                                  const int32_t* topk_ids, float* Y,
                                                  uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                                                  uint32_t expert_stride_bytes, float clamp_val,
                                                  uint32_t e_start, uint32_t e_count) {
    uint32_t tr = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (tr >= T * top_k || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    int32_t e_id = topk_ids[tr];
    if (e_id < (int32_t)e_start || (e_count > 0u && (uint32_t)(e_id - (int32_t)e_start) >= e_count)) {
        if (lane == 0u) {
            Y[(size_t)tr * N + n0] = 0.0f;
            if (has1) Y[(size_t)tr * N + n0 + 1u] = 0.0f;
        }
        return;
    }
    uint32_t local_e = (uint32_t)(e_id - (int32_t)e_start);
    uint32_t t = tr / top_k;
    size_t rb = (size_t)(K >> 8) * 66u;
    size_t off0 = (size_t)local_e * expert_stride_bytes + (size_t)n0 * rb;
    const uint8_t* wg0 = Wg + off0;
    const uint8_t* wu0 = Wu + off0;
    const uint8_t* wg1 = has1 ? (wg0 + rb) : wg0;
    const uint8_t* wu1 = has1 ? (wu0 + rb) : wu0;
    const float* x_row = X + (size_t)t * K;
    uint32_t nb32 = K >> 5;
    float accg0 = 0.0f, accu0 = 0.0f, accg1 = 0.0f, accu1 = 0.0f;
    for (uint32_t ib32 = lane; ib32 < nb32; ib32 += 32u) {
        uint32_t ibl = ib32 >> 3;
        uint32_t ib = ib32 & 7u;
        const float4* x4 = reinterpret_cast<const float4*>(x_row + (ib32 << 5));
        float4 xl0 = x4[0], xh0 = x4[1], xl1 = x4[2], xh1 = x4[3];
        float4 xl2 = x4[4], xh2 = x4[5], xl3 = x4[6], xh3 = x4[7];
        auto eval_blk = [&](const uint8_t* w_row) -> float {
            const uint8_t* blk = w_row + (size_t)ibl * 66u;
            float d = load_f16(blk);
            const uint8_t* qp = blk + 2u + ib * 8u;
            uint32_t aux_g = (uint32_t)qp[0] | ((uint32_t)qp[1] << 8) | ((uint32_t)qp[2] << 16) | ((uint32_t)qp[3] << 24);
            uint32_t aux_s = (uint32_t)qp[4] | ((uint32_t)qp[5] << 8) | ((uint32_t)qp[6] << 16) | ((uint32_t)qp[7] << 24);
            float db = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
            float s = 0.0f;
            auto acc8 = [&](uint32_t l, float4 xlo, float4 xhi) {
                uint64_t g64 = __ldg(&d_iq2xxs_grid[(aux_g >> (l * 8u)) & 0xFFu]);
                uint32_t glo = (uint32_t)g64;
                uint32_t ghi = (uint32_t)(g64 >> 32);
                uint32_t sg = (uint32_t)__ldg(&d_signs_iq2xs[(aux_s >> (7u * l)) & 127u]);
                s = fmaf((sg & 1u) ? -xlo.x : xlo.x, (float)(glo & 0xFFu), s);
                s = fmaf((sg & 2u) ? -xlo.y : xlo.y, (float)((glo >> 8) & 0xFFu), s);
                s = fmaf((sg & 4u) ? -xlo.z : xlo.z, (float)((glo >> 16) & 0xFFu), s);
                s = fmaf((sg & 8u) ? -xlo.w : xlo.w, (float)(glo >> 24), s);
                s = fmaf((sg & 16u) ? -xhi.x : xhi.x, (float)(ghi & 0xFFu), s);
                s = fmaf((sg & 32u) ? -xhi.y : xhi.y, (float)((ghi >> 8) & 0xFFu), s);
                s = fmaf((sg & 64u) ? -xhi.z : xhi.z, (float)((ghi >> 16) & 0xFFu), s);
                s = fmaf((sg & 128u) ? -xhi.w : xhi.w, (float)(ghi >> 24), s);
            };
            acc8(0u, xl0, xh0);
            acc8(1u, xl1, xh1);
            acc8(2u, xl2, xh2);
            acc8(3u, xl3, xh3);
            return db * s;
        };
        accg0 += eval_blk(wg0);
        accu0 += eval_blk(wu0);
        if (has1) {
            accg1 += eval_blk(wg1);
            accu1 += eval_blk(wu1);
        }
    }
    float gv0 = warp_sum(accg0), uv0 = warp_sum(accu0);
    float gv1 = has1 ? warp_sum(accg1) : 0.0f;
    float uv1 = has1 ? warp_sum(accu1) : 0.0f;
    if (lane == 0u) {
        if (clamp_val > 0.0f) {
            gv0 = fminf(fmaxf(gv0, -clamp_val), clamp_val);
            uv0 = fminf(fmaxf(uv0, -clamp_val), clamp_val);
        }
        Y[(size_t)tr * N + n0] = (gv0 / (1.0f + expf(-gv0))) * uv0;
        if (has1) {
            if (clamp_val > 0.0f) {
                gv1 = fminf(fmaxf(gv1, -clamp_val), clamp_val);
                uv1 = fminf(fmaxf(uv1, -clamp_val), clamp_val);
            }
            Y[(size_t)tr * N + n0 + 1u] = (gv1 / (1.0f + expf(-gv1))) * uv1;
        }
    }
}

__global__ void k_gguf_moe_down_accum_iq1_s(const float* X, const uint8_t* W,
                                            const int32_t* topk_ids, const float* topk_w, float* Y,
                                            uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                                            uint32_t expert_stride_bytes, uint32_t e_start, uint32_t e_count) {
    uint32_t t = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (t >= T || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    size_t rb = (size_t)(K >> 8) * 50u;
    uint32_t nb32 = K >> 5;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint32_t r = 0; r < top_k; ++r) {
        uint32_t tr = t * top_k + r;
        int32_t e_id = topk_ids[tr];
        if (e_id < (int32_t)e_start || (e_count > 0u && (uint32_t)(e_id - (int32_t)e_start) >= e_count)) continue;
        uint32_t local_e = (uint32_t)(e_id - (int32_t)e_start);
        float gw = topk_w[tr];
        const uint8_t* w0 = W + (size_t)local_e * expert_stride_bytes + (size_t)n0 * rb;
        const uint8_t* w1 = has1 ? (w0 + rb) : w0;
        const float* x_row = X + (size_t)tr * K;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t ib32 = lane; ib32 < nb32; ib32 += 32u) {
            uint32_t ibl = ib32 >> 3;
            uint32_t ib = ib32 & 7u;
            const float4* x4 = reinterpret_cast<const float4*>(x_row + (ib32 << 5));
            float4 xl0 = x4[0], xh0 = x4[1], xl1 = x4[2], xh1 = x4[3];
            float4 xl2 = x4[4], xh2 = x4[5], xl3 = x4[6], xh3 = x4[7];
            float sx = (xl0.x + xl0.y + xl0.z + xl0.w + xh0.x + xh0.y + xh0.z + xh0.w) +
                       (xl1.x + xl1.y + xl1.z + xl1.w + xh1.x + xh1.y + xh1.z + xh1.w) +
                       (xl2.x + xl2.y + xl2.z + xl2.w + xh2.x + xh2.y + xh2.z + xh2.w) +
                       (xl3.x + xl3.y + xl3.z + xl3.w + xh3.x + xh3.y + xh3.z + xh3.w);
            auto eval_blk = [&](const uint8_t* w_row) -> float {
                const uint8_t* blk = w_row + (size_t)ibl * 50u;
                float d = load_f16(blk);
                uint16_t qh = (uint16_t)blk[34u + ib * 2u] | ((uint16_t)blk[35u + ib * 2u] << 8);
                float dl = d * (float)(2u * (((uint32_t)qh >> 12) & 7u) + 1u);
                float delta = (qh & 0x8000u) ? (-1.125f) : (-0.875f);
                const uint8_t* qs = blk + 2u + ib * 4u;
                float sg = 0.0f;
                auto acc4 = [&](uint32_t l, float4 xlo, float4 xhi) {
                    uint32_t idx = (uint32_t)qs[l] | ((((uint32_t)qh >> (3u * l)) & 7u) << 8);
                    uint32_t pk = __ldg(&d_iq1s_grid_gpu[idx]);
                    sg = fmaf(xlo.x, (float)(pk & 0x0Fu), fmaf(xhi.x, (float)((pk >> 4) & 0x0Fu), sg));
                    sg = fmaf(xlo.y, (float)((pk >> 8) & 0x0Fu), fmaf(xhi.y, (float)((pk >> 12) & 0x0Fu), sg));
                    sg = fmaf(xlo.z, (float)((pk >> 16) & 0x0Fu), fmaf(xhi.z, (float)((pk >> 20) & 0x0Fu), sg));
                    sg = fmaf(xlo.w, (float)((pk >> 24) & 0x0Fu), fmaf(xhi.w, (float)((pk >> 28) & 0x0Fu), sg));
                };
                acc4(0u, xl0, xh0);
                acc4(1u, xl1, xh1);
                acc4(2u, xl2, xh2);
                acc4(3u, xl3, xh3);
                return dl * fmaf(delta, sx, sg);
            };
            acc0 += eval_blk(w0);
            if (has1) acc1 += eval_blk(w1);
        }
        tot0 = fmaf(gw, warp_sum(acc0), tot0);
        if (has1) tot1 = fmaf(gw, warp_sum(acc1), tot1);
    }
    if (lane == 0u) {
        Y[(size_t)t * N + n0] += tot0;
        if (has1) Y[(size_t)t * N + n0 + 1u] += tot1;
    }
}

__global__ void k_gguf_moe_down_accum_iq2_xxs(const float* X, const uint8_t* W,
                                              const int32_t* topk_ids, const float* topk_w, float* Y,
                                              uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                                              uint32_t expert_stride_bytes, uint32_t e_start, uint32_t e_count) {
    uint32_t t = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    if (t >= T || n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    size_t rb = (size_t)(K >> 8) * 66u;
    uint32_t nb32 = K >> 5;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint32_t r = 0; r < top_k; ++r) {
        uint32_t tr = t * top_k + r;
        int32_t e_id = topk_ids[tr];
        if (e_id < (int32_t)e_start || (e_count > 0u && (uint32_t)(e_id - (int32_t)e_start) >= e_count)) continue;
        uint32_t local_e = (uint32_t)(e_id - (int32_t)e_start);
        float gw = topk_w[tr];
        const uint8_t* w0 = W + (size_t)local_e * expert_stride_bytes + (size_t)n0 * rb;
        const uint8_t* w1 = has1 ? (w0 + rb) : w0;
        const float* x_row = X + (size_t)tr * K;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t ib32 = lane; ib32 < nb32; ib32 += 32u) {
            uint32_t ibl = ib32 >> 3;
            uint32_t ib = ib32 & 7u;
            const float4* x4 = reinterpret_cast<const float4*>(x_row + (ib32 << 5));
            float4 xl0 = x4[0], xh0 = x4[1], xl1 = x4[2], xh1 = x4[3];
            float4 xl2 = x4[4], xh2 = x4[5], xl3 = x4[6], xh3 = x4[7];
            auto eval_blk = [&](const uint8_t* w_row) -> float {
                const uint8_t* blk = w_row + (size_t)ibl * 66u;
                float d = load_f16(blk);
                const uint8_t* qp = blk + 2u + ib * 8u;
                uint32_t aux_g = (uint32_t)qp[0] | ((uint32_t)qp[1] << 8) | ((uint32_t)qp[2] << 16) | ((uint32_t)qp[3] << 24);
                uint32_t aux_s = (uint32_t)qp[4] | ((uint32_t)qp[5] << 8) | ((uint32_t)qp[6] << 16) | ((uint32_t)qp[7] << 24);
                float db = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
                float s = 0.0f;
                auto acc8 = [&](uint32_t l, float4 xlo, float4 xhi) {
                    uint64_t g64 = __ldg(&d_iq2xxs_grid[(aux_g >> (l * 8u)) & 0xFFu]);
                    uint32_t glo = (uint32_t)g64;
                    uint32_t ghi = (uint32_t)(g64 >> 32);
                    uint32_t sg = (uint32_t)__ldg(&d_signs_iq2xs[(aux_s >> (7u * l)) & 127u]);
                    s = fmaf((sg & 1u) ? -xlo.x : xlo.x, (float)(glo & 0xFFu), s);
                    s = fmaf((sg & 2u) ? -xlo.y : xlo.y, (float)((glo >> 8) & 0xFFu), s);
                    s = fmaf((sg & 4u) ? -xlo.z : xlo.z, (float)((glo >> 16) & 0xFFu), s);
                    s = fmaf((sg & 8u) ? -xlo.w : xlo.w, (float)(glo >> 24), s);
                    s = fmaf((sg & 16u) ? -xhi.x : xhi.x, (float)(ghi & 0xFFu), s);
                    s = fmaf((sg & 32u) ? -xhi.y : xhi.y, (float)((ghi >> 8) & 0xFFu), s);
                    s = fmaf((sg & 64u) ? -xhi.z : xhi.z, (float)((ghi >> 16) & 0xFFu), s);
                    s = fmaf((sg & 128u) ? -xhi.w : xhi.w, (float)(ghi >> 24), s);
                };
                acc8(0u, xl0, xh0);
                acc8(1u, xl1, xh1);
                acc8(2u, xl2, xh2);
                acc8(3u, xl3, xh3);
                return db * s;
            };
            acc0 += eval_blk(w0);
            if (has1) acc1 += eval_blk(w1);
        }
        tot0 = fmaf(gw, warp_sum(acc0), tot0);
        if (has1) tot1 = fmaf(gw, warp_sum(acc1), tot1);
    }
    if (lane == 0u) {
        Y[(size_t)t * N + n0] += tot0;
        if (has1) Y[(size_t)t * N + n0 + 1u] += tot1;
    }
}

__global__ void k_gguf_gemv(GgmlType type, const float* X, const uint8_t* W, float* Y,
                            uint32_t M, uint32_t N, uint32_t K) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (m >= M || n >= N) return;
    size_t rb = dev_row_bytes(type, K);
    float s = dot_dispatch(type, X + (size_t)m * K, W + (size_t)n * rb, K, lane);
    if (lane == 0u) Y[(size_t)m * N + n] = s;
}

__global__ void k_gguf_gemv_f32_wide(const float* X, const float* W, float* Y,
                                     uint32_t M, uint32_t N, uint32_t K) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x;
    if (m >= M || n >= N) return;
    const float4* xp = reinterpret_cast<const float4*>(X + (size_t)m * K);
    const float4* wp = reinterpret_cast<const float4*>(W + (size_t)n * K);
    uint32_t k4 = K >> 2;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t k = threadIdx.x; k < k4; k += blockDim.x) {
        float4 xv = xp[k];
        float4 wv = wp[k];
        a.x = fmaf(xv.x, wv.x, a.x);
        a.y = fmaf(xv.y, wv.y, a.y);
        a.z = fmaf(xv.z, wv.z, a.z);
        a.w = fmaf(xv.w, wv.w, a.w);
    }
    float s = warp_sum(a.x + a.y + a.z + a.w);
    __shared__ float partials[8];
    uint32_t sg = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) partials[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        float v = (lane < 8u) ? partials[lane] : 0.0f;
        float tot = warp_sum(v);
        if (lane == 0u) Y[(size_t)m * N + n] = tot;
    }
}

__global__ void k_gguf_grouped_gemv(GgmlType type, const float* X, const uint8_t* W, float* Y,
                                    uint32_t T, uint32_t G, uint32_t N, uint32_t K, uint32_t group_stride_bytes) {
    uint32_t tg = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (tg >= T * G || n >= N) return;
    uint32_t g = tg % G;
    size_t rb = dev_row_bytes(type, K);
    const uint8_t* w_row = W + (size_t)g * group_stride_bytes + (size_t)n * rb;
    float s = dot_dispatch(type, X + (size_t)tg * K, w_row, K, lane);
    if (lane == 0u) Y[(size_t)tg * N + n] = s;
}

__global__ void k_gguf_moe_indexed(GgmlType type, const float* X, const uint8_t* W,
                                   const int32_t* topk_ids, float* Y,
                                   uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                                   uint32_t expert_stride_bytes, uint32_t e_start, uint32_t e_count) {
    uint32_t tr = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (tr >= T * top_k || n >= N) return;
    int32_t e_id = topk_ids[tr];
    float s = 0.0f;
    if (e_id >= (int32_t)e_start && (e_count == 0u || (uint32_t)(e_id - (int32_t)e_start) < e_count)) {
        uint32_t local_e = (uint32_t)(e_id - (int32_t)e_start);
        uint32_t t = tr / top_k;
        size_t rb = dev_row_bytes(type, K);
        const uint8_t* w_row = W + (size_t)local_e * expert_stride_bytes + (size_t)n * rb;
        s = dot_dispatch(type, X + (size_t)t * K, w_row, K, lane);
    }
    if (lane == 0u) Y[(size_t)tr * N + n] = s;
}

__global__ void k_gguf_moe_gate_up_swiglu(GgmlType type, const float* X, const uint8_t* Wg, const uint8_t* Wu,
                                          const int32_t* topk_ids, float* Y,
                                          uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                                          uint32_t expert_stride_bytes, float clamp_val,
                                          uint32_t e_start, uint32_t e_count) {
    uint32_t tr = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (tr >= T * top_k || n >= N) return;
    int32_t e_id = topk_ids[tr];
    if (e_id < (int32_t)e_start || (e_count > 0u && (uint32_t)(e_id - (int32_t)e_start) >= e_count)) {
        if (lane == 0u) Y[(size_t)tr * N + n] = 0.0f;
        return;
    }
    uint32_t local_e = (uint32_t)(e_id - (int32_t)e_start);
    uint32_t t = tr / top_k;
    size_t rb = dev_row_bytes(type, K);
    size_t off = (size_t)local_e * expert_stride_bytes + (size_t)n * rb;
    const float* x_row = X + (size_t)t * K;
    float gv = dot_dispatch(type, x_row, Wg + off, K, lane);
    float uv = dot_dispatch(type, x_row, Wu + off, K, lane);
    if (lane == 0u) {
        if (clamp_val > 0.0f) {
            gv = fminf(fmaxf(gv, -clamp_val), clamp_val);
            uv = fminf(fmaxf(uv, -clamp_val), clamp_val);
        }
        Y[(size_t)tr * N + n] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

__global__ void k_gguf_moe_down_accum(GgmlType type, const float* X, const uint8_t* W,
                                      const int32_t* topk_ids, const float* topk_w, float* Y,
                                      uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                                      uint32_t expert_stride_bytes, uint32_t e_start, uint32_t e_count) {
    uint32_t t = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (t >= T || n >= N) return;
    size_t rb = dev_row_bytes(type, K);
    float total = 0.0f;
    for (uint32_t r = 0; r < top_k; ++r) {
        uint32_t tr = t * top_k + r;
        int32_t e_id = topk_ids[tr];
        if (e_id < (int32_t)e_start || (e_count > 0u && (uint32_t)(e_id - (int32_t)e_start) >= e_count)) continue;
        uint32_t local_e = (uint32_t)(e_id - (int32_t)e_start);
        float gw = topk_w[tr];
        const uint8_t* w_row = W + (size_t)local_e * expert_stride_bytes + (size_t)n * rb;
        total = fmaf(gw, dot_dispatch(type, X + (size_t)tr * K, w_row, K, lane), total);
    }
    if (lane == 0u) Y[(size_t)t * N + n] += total;
}

__global__ void k_ds_mhc_expand_bf16(const float* __restrict__ X, uint16_t* __restrict__ S,
                                     uint32_t T, uint32_t D, uint32_t hc) {
    uint32_t t = blockIdx.y;
    if (t >= T) return;
    if ((D & 3u) == 0u) {
        uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
        uint32_t D4 = D >> 2;
        if (d4 >= D4) return;
        float4 v = reinterpret_cast<const float4*>(X + (size_t)t * D)[d4];
        uint2 b;
        b.x = pack_bf16_2(v.x, v.y);
        b.y = pack_bf16_2(v.z, v.w);
        for (uint32_t s = 0; s < hc; ++s) {
            reinterpret_cast<uint2*>(S + ((size_t)t * hc + s) * D)[d4] = b;
        }
        return;
    }
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    uint16_t b = f32_to_bf16_rn_bits(X[(size_t)t * D + d]);
    for (uint32_t s = 0; s < hc; ++s) {
        S[((size_t)t * hc + s) * D + d] = b;
    }
}

__global__ void k_ds_bf16_stream0_to_f32(const uint16_t* __restrict__ S, float* __restrict__ out_hidden,
                                         uint32_t T, uint32_t D, uint32_t hc) {
    uint32_t t = blockIdx.y;
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    out_hidden[(size_t)t * D + d] = bf16_bits_to_f32(S[(size_t)t * hc * D + d]);
}

__global__ void k_ds_mhc_expand(const float* X, float* S, uint32_t T, uint32_t D, uint32_t hc) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (t >= T || d >= D) return;
    float v = X[(size_t)t * D + d];
    for (uint32_t s = 0; s < hc; ++s) {
        S[((size_t)t * hc + s) * D + d] = v;
    }
}

__global__ void k_ds_rmsnorm(const float* X, const float* __restrict__ W, float* Y, uint32_t T, uint32_t D, float eps) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    const float* xp = X + (size_t)t * D;
    float* yp = Y + (size_t)t * D;
    float ss = 0.0f;
    bool aligned4 = ((D & 3u) == 0u) && (((uintptr_t)xp & 15u) == 0u) && (((uintptr_t)yp & 15u) == 0u) && (!W || (((uintptr_t)W & 15u) == 0u));
    if (aligned4) {
        const float4* x4 = reinterpret_cast<const float4*>(xp);
        uint32_t d4 = D >> 2;
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
        }
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            float v = xp[d];
            ss = fmaf(v, v, ss);
        }
    }
    __shared__ float partials[8];
    uint32_t sg = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    float sg_sum = warp_sum(ss);
    if (lane == 0u) partials[sg] = sg_sum;
    __syncthreads();
    uint32_t n_sg = (blockDim.x + 31u) >> 5;
    if (sg == 0u) {
        float v = (lane < n_sg) ? partials[lane] : 0.0f;
        float tot = warp_sum(v);
        if (lane == 0u) partials[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = partials[0];
    if (aligned4) {
        const float4* x4 = reinterpret_cast<const float4*>(xp);
        float4* y4 = reinterpret_cast<float4*>(yp);
        uint32_t d4 = D >> 2;
        if (W) {
            const float4* w4 = reinterpret_cast<const float4*>(W);
            for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                float4 v = x4[i];
                float4 w = w4[i];
                y4[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                float4 v = x4[i];
                y4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            }
        }
    } else if (W) {
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) yp[d] = xp[d] * inv * W[d];
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) yp[d] = xp[d] * inv;
    }
}

__global__ void k_ds_rmsnorm_inv(const float* __restrict__ X, float* __restrict__ inv_out,
                                 uint32_t T, uint32_t D, float eps) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    const float* xp = X + (size_t)t * D;
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    if ((D & 3u) == 0u && ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u)) {
        uint32_t D4 = D >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xp);
        uint32_t stride2 = blockDim.x << 1;
        uint32_t i = threadIdx.x;
        for (; i + blockDim.x < D4; i += stride2) {
            float4 va = x4[i];
            float4 vb = x4[i + blockDim.x];
            ss0 = fmaf(va.x, va.x, ss0);
            ss1 = fmaf(va.y, va.y, ss1);
            ss2 = fmaf(va.z, va.z, ss2);
            ss3 = fmaf(va.w, va.w, ss3);
            ss0 = fmaf(vb.x, vb.x, ss0);
            ss1 = fmaf(vb.y, vb.y, ss1);
            ss2 = fmaf(vb.z, vb.z, ss2);
            ss3 = fmaf(vb.w, vb.w, ss3);
        }
        if (i < D4) {
            float4 v = x4[i];
            ss0 = fmaf(v.x, v.x, ss0);
            ss1 = fmaf(v.y, v.y, ss1);
            ss2 = fmaf(v.z, v.z, ss2);
            ss3 = fmaf(v.w, v.w, ss3);
        }
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            float v = xp[d];
            ss0 = fmaf(v, v, ss0);
        }
    }
    float ss = (ss0 + ss1) + (ss2 + ss3);
    __shared__ float partials[16];
    uint32_t sg = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    float sg_sum = warp_sum(ss);
    if (lane == 0u) partials[sg] = sg_sum;
    __syncthreads();
    uint32_t n_sg = (blockDim.x + 31u) >> 5;
    if (sg == 0u) {
        float v = (lane < n_sg) ? partials[lane] : 0.0f;
        float tot = warp_sum(v);
        if (lane == 0u) inv_out[t] = rsqrtf(tot / (float)D + eps);
    }
}

__global__ void k_ds_rmsnorm_inv_bf16(const uint16_t* __restrict__ X, float* __restrict__ inv_out,
                                      uint32_t T, uint32_t D, float eps) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint16_t* xp = X + (size_t)t * D;
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    if ((D & 7u) == 0u && ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u)) {
        uint32_t D8 = D >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(xp);
        uint32_t stride2 = blockDim.x << 1;
        uint32_t i = threadIdx.x;
        auto accum_u4 = [&](uint4 v) {
            float f0 = __uint_as_float((v.x & 0xFFFFu) << 16);
            float f1 = __uint_as_float(v.x & 0xFFFF0000u);
            float f2 = __uint_as_float((v.y & 0xFFFFu) << 16);
            float f3 = __uint_as_float(v.y & 0xFFFF0000u);
            float f4 = __uint_as_float((v.z & 0xFFFFu) << 16);
            float f5 = __uint_as_float(v.z & 0xFFFF0000u);
            float f6 = __uint_as_float((v.w & 0xFFFFu) << 16);
            float f7 = __uint_as_float(v.w & 0xFFFF0000u);
            ss0 = fmaf(f0, f0, ss0);
            ss1 = fmaf(f1, f1, ss1);
            ss2 = fmaf(f2, f2, ss2);
            ss3 = fmaf(f3, f3, ss3);
            ss0 = fmaf(f4, f4, ss0);
            ss1 = fmaf(f5, f5, ss1);
            ss2 = fmaf(f6, f6, ss2);
            ss3 = fmaf(f7, f7, ss3);
        };
        for (; i + blockDim.x < D8; i += stride2) {
            uint4 va = x8[i];
            uint4 vb = x8[i + blockDim.x];
            accum_u4(va);
            accum_u4(vb);
        }
        if (i < D8) {
            accum_u4(x8[i]);
        }
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            float v = bf16_bits_to_f32(xp[d]);
            ss0 = fmaf(v, v, ss0);
        }
    }
    float ss = (ss0 + ss1) + (ss2 + ss3);
    __shared__ float partials[16];
    uint32_t sg = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    float sg_sum = warp_sum(ss);
    if (lane == 0u) partials[sg] = sg_sum;
    __syncthreads();
    uint32_t n_sg = (blockDim.x + 31u) >> 5;
    if (sg == 0u) {
        float v = (lane < n_sg) ? partials[lane] : 0.0f;
        float tot = warp_sum(v);
        if (lane == 0u) inv_out[t] = rsqrtf(tot / (float)D + eps);
    }
}

__global__ void k_ds_hc_mixes(const float* raw, const float* scale, const float* base,
                              float* out_pre, float* out_post, float* out_comb,
                              uint32_t T, uint32_t hc_mult, uint32_t sinkhorn_iters, float eps,
                              const float* inv_rms) {
    uint32_t t = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (t >= T) return;
    float inv = inv_rms ? inv_rms[t] : 1.0f;
    if (hc_mult == 4u) {
        const float* rp = raw + (size_t)t * 24u;
        float s_pre = scale[0] * inv, s_post = scale[1] * inv, s_comb = scale[2] * inv;
        if (lane < 4u) {
            float vp = rp[lane] * s_pre + base[lane];
            out_pre[(size_t)t * 4u + lane] = (1.0f / (1.0f + __expf(-vp))) + eps;
            float vo = rp[4u + lane] * s_post + base[4u + lane];
            out_post[(size_t)t * 4u + lane] = 2.0f / (1.0f + __expf(-vo));
        }
        float v = (lane < 16u) ? (rp[8u + lane] * s_comb + base[8u + lane]) : -1e30f;
        float rmax = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        float ev = (lane < 16u) ? __expf(v - rmax) : 0.0f;
        float rsum = ev + __shfl_xor_sync(0xFFFFFFFFu, ev, 1);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
        float m = (lane < 16u) ? (ev / fmaxf(rsum, 1e-20f) + eps) : 0.0f;
        for (uint32_t it = 0; it < sinkhorn_iters; ++it) {
            if (it > 0u) {
                float rs = m + __shfl_xor_sync(0xFFFFFFFFu, m, 1);
                rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
                m = __fdividef(m, rs + eps);
            }
            float cs = m + __shfl_xor_sync(0xFFFFFFFFu, m, 4);
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
            m = __fdividef(m, cs + eps);
        }
        if (lane < 16u) out_comb[(size_t)t * 16u + lane] = m;
        return;
    }
    if (lane != 0u) return;
    uint32_t hc = hc_mult < 8u ? hc_mult : 8u;
    uint32_t total = (2u + hc) * hc;
    const float* rp = raw + (size_t)t * total;
    float s_pre = scale[0] * inv, s_post = scale[1] * inv, s_comb = scale[2] * inv;
    float* pre = out_pre + (size_t)t * hc;
    float* post = out_post + (size_t)t * hc;
    float* comb = out_comb + (size_t)t * hc * hc;

    for (uint32_t i = 0; i < hc; ++i) {
        float vp = rp[i] * s_pre + base[i];
        pre[i] = (1.0f / (1.0f + expf(-vp))) + eps;
        float vo = rp[hc + i] * s_post + base[hc + i];
        post[i] = 2.0f / (1.0f + expf(-vo));
    }

    float M[64];
    for (uint32_t src = 0; src < hc; ++src) {
        float mx = -1e30f;
        for (uint32_t dst = 0; dst < hc; ++dst) {
            uint32_t idx = src * hc + dst;
            float v = rp[2u * hc + idx] * s_comb + base[2u * hc + idx];
            M[idx] = v;
            mx = fmaxf(mx, v);
        }
        float sm = 0.0f;
        for (uint32_t dst = 0; dst < hc; ++dst) {
            float e = expf(M[src * hc + dst] - mx);
            M[src * hc + dst] = e;
            sm += e;
        }
        float inv = 1.0f / fmaxf(sm, 1e-20f);
        for (uint32_t dst = 0; dst < hc; ++dst) {
            M[src * hc + dst] = M[src * hc + dst] * inv + eps;
        }
    }
    for (uint32_t it = 0; it < sinkhorn_iters; ++it) {
        if (it > 0u) {
            for (uint32_t src = 0; src < hc; ++src) {
                float rs = eps;
                for (uint32_t dst = 0; dst < hc; ++dst) rs += M[src * hc + dst];
                float inv = 1.0f / rs;
                for (uint32_t dst = 0; dst < hc; ++dst) M[src * hc + dst] *= inv;
            }
        }
        for (uint32_t dst = 0; dst < hc; ++dst) {
            float cs = eps;
            for (uint32_t src = 0; src < hc; ++src) cs += M[src * hc + dst];
            float inv = 1.0f / cs;
            for (uint32_t src = 0; src < hc; ++src) M[src * hc + dst] *= inv;
        }
    }
    for (uint32_t i = 0; i < hc * hc; ++i) comb[i] = M[i];
}

__global__ void k_ds_hc_pre(const float* __restrict__ streams, const float* __restrict__ pre_w,
                            float* __restrict__ out_hidden, uint32_t T, uint32_t D, uint32_t hc) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (hc == 4u && (D & 3u) == 0u &&
        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_hidden) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(pre_w) & 15u) == 0u)) {
        uint32_t D4 = D >> 2;
        if (idx >= (uint64_t)T * D4) return;
        uint32_t t = (uint32_t)(idx / D4);
        uint32_t d4 = (uint32_t)(idx - (uint64_t)t * D4);
        float4 w = *reinterpret_cast<const float4*>(pre_w + (size_t)t * 4u);
        const float4* s0 = reinterpret_cast<const float4*>(streams + ((size_t)t * 4u + 0u) * D);
        const float4* s1 = reinterpret_cast<const float4*>(streams + ((size_t)t * 4u + 1u) * D);
        const float4* s2 = reinterpret_cast<const float4*>(streams + ((size_t)t * 4u + 2u) * D);
        const float4* s3 = reinterpret_cast<const float4*>(streams + ((size_t)t * 4u + 3u) * D);
        float4 v0 = s0[d4], v1 = s1[d4], v2 = s2[d4], v3 = s3[d4];
        float4 o;
        o.x = fmaf(w.w, v3.x, fmaf(w.z, v2.x, fmaf(w.y, v1.x, w.x * v0.x)));
        o.y = fmaf(w.w, v3.y, fmaf(w.z, v2.y, fmaf(w.y, v1.y, w.x * v0.y)));
        o.z = fmaf(w.w, v3.z, fmaf(w.z, v2.z, fmaf(w.y, v1.z, w.x * v0.z)));
        o.w = fmaf(w.w, v3.w, fmaf(w.z, v2.w, fmaf(w.y, v1.w, w.x * v0.w)));
        reinterpret_cast<float4*>(out_hidden + (size_t)t * D)[d4] = o;
        return;
    }
    if (idx >= (uint64_t)T * D) return;
    uint32_t t = (uint32_t)(idx / D);
    uint32_t d = (uint32_t)(idx - (uint64_t)t * D);
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) {
        acc = fmaf(pre_w[(size_t)t * hc + s], streams[((size_t)t * hc + s) * D + d], acc);
    }
    out_hidden[(size_t)t * D + d] = acc;
}

__global__ void k_ds_hc_post(const float* __restrict__ sub, const float* __restrict__ residual,
                             const float* __restrict__ post_w, const float* __restrict__ comb_w,
                             float* __restrict__ out_streams, uint32_t T, uint32_t D, uint32_t hc) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (hc == 4u && (D & 3u) == 0u &&
        ((reinterpret_cast<uintptr_t>(sub) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(comb_w) & 15u) == 0u)) {
        uint32_t D4 = D >> 2;
        if (idx >= (uint64_t)T * D4) return;
        uint32_t t = (uint32_t)(idx / D4);
        uint32_t d4 = (uint32_t)(idx - (uint64_t)t * D4);
        float4 sv = reinterpret_cast<const float4*>(sub + (size_t)t * D)[d4];
        const float4* r0p = reinterpret_cast<const float4*>(residual + ((size_t)t * 4u + 0u) * D);
        const float4* r1p = reinterpret_cast<const float4*>(residual + ((size_t)t * 4u + 1u) * D);
        const float4* r2p = reinterpret_cast<const float4*>(residual + ((size_t)t * 4u + 2u) * D);
        const float4* r3p = reinterpret_cast<const float4*>(residual + ((size_t)t * 4u + 3u) * D);
        float4 r0 = r0p[d4], r1 = r1p[d4], r2 = r2p[d4], r3 = r3p[d4];
        float4 pw = *reinterpret_cast<const float4*>(post_w + (size_t)t * 4u);
        const float4* cw4 = reinterpret_cast<const float4*>(comb_w + (size_t)t * 16u);
        float4 cr0 = cw4[0], cr1 = cw4[1], cr2 = cw4[2], cr3 = cw4[3];
        float p_arr[4] = {pw.x, pw.y, pw.z, pw.w};
        float c0_arr[4] = {cr0.x, cr0.y, cr0.z, cr0.w};
        float c1_arr[4] = {cr1.x, cr1.y, cr1.z, cr1.w};
        float c2_arr[4] = {cr2.x, cr2.y, cr2.z, cr2.w};
        float c3_arr[4] = {cr3.x, cr3.y, cr3.z, cr3.w};
        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            float p = p_arr[s];
            float c0 = c0_arr[s], c1 = c1_arr[s], c2 = c2_arr[s], c3 = c3_arr[s];
            float4 o;
            o.x = fmaf(c3, r3.x, fmaf(c2, r2.x, fmaf(c1, r1.x, fmaf(c0, r0.x, p * sv.x))));
            o.y = fmaf(c3, r3.y, fmaf(c2, r2.y, fmaf(c1, r1.y, fmaf(c0, r0.y, p * sv.y))));
            o.z = fmaf(c3, r3.z, fmaf(c2, r2.z, fmaf(c1, r1.z, fmaf(c0, r0.z, p * sv.z))));
            o.w = fmaf(c3, r3.w, fmaf(c2, r2.w, fmaf(c1, r1.w, fmaf(c0, r0.w, p * sv.w))));
            reinterpret_cast<float4*>(out_streams + ((size_t)t * 4u + s) * D)[d4] = o;
        }
        return;
    }
    if (idx >= (uint64_t)T * D) return;
    uint32_t t = (uint32_t)(idx / D);
    uint32_t d = (uint32_t)(idx - (uint64_t)t * D);
    float sv = sub[(size_t)t * D + d];
    const float* pw = post_w + (size_t)t * hc;
    const float* cw = comb_w + (size_t)t * hc * hc;
    for (uint32_t s = 0; s < hc; ++s) {
        float acc = pw[s] * sv;
        for (uint32_t r = 0; r < hc; ++r) {
            acc = fmaf(cw[r * hc + s], residual[((size_t)t * hc + r) * D + d], acc);
        }
        out_streams[((size_t)t * hc + s) * D + d] = acc;
    }
}

__global__ void k_ds_engram_apply(float* streams, const float* ekv, const float* gate,
                                  uint32_t T, uint32_t D, uint32_t hc, float eps) {
    uint32_t s = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (s >= hc || t >= T) return;
    float* xp = streams + ((size_t)t * hc + s) * D;
    const float* kv_base = ekv + (size_t)t * (hc + 1u) * D;
    const float* kp = kv_base + (size_t)s * D;
    const float* vp = kv_base + (size_t)hc * D;
    const float* gp = gate + (size_t)s * D;

    float x_ss = 0.0f, k_ss = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) {
        x_ss = fmaf(xp[d], xp[d], x_ss);
        k_ss = fmaf(kp[d], kp[d], k_ss);
    }
    float inv_x = rsqrtf(warp_sum(x_ss) / (float)D + eps);
    float inv_k = rsqrtf(warp_sum(k_ss) / (float)D + eps);

    float dot = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) {
        dot = fmaf((xp[d] * inv_x) * (kp[d] * inv_k), gp[d], dot);
    }
    float dval = warp_sum(dot) * rsqrtf((float)D);
    float mag = sqrtf(fmaxf(fabsf(dval), 1e-6f));
    float signed_mag = (dval < 0.0f) ? -mag : mag;
    float g = 1.0f / (1.0f + expf(-signed_mag));
    for (uint32_t d = lane; d < D; d += 32u) {
        xp[d] += vp[d] * g;
    }
}

__global__ void k_ds_hc_pre_bf16(const uint16_t* __restrict__ streams, const float* __restrict__ pre_w,
                                 float* __restrict__ out_hidden, uint32_t T, uint32_t D, uint32_t hc) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (hc == 4u && (D & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_hidden) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(pre_w) & 15u) == 0u)) {
        uint32_t D8 = D >> 3;
        if (idx >= (uint64_t)T * D8) return;
        uint32_t t = (uint32_t)(idx / D8);
        uint32_t d8 = (uint32_t)(idx - (uint64_t)t * D8);
        float4 w = *reinterpret_cast<const float4*>(pre_w + (size_t)t * 4u);
        uint4 b0 = reinterpret_cast<const uint4*>(streams + ((size_t)t * 4u + 0u) * D)[d8];
        uint4 b1 = reinterpret_cast<const uint4*>(streams + ((size_t)t * 4u + 1u) * D)[d8];
        uint4 b2 = reinterpret_cast<const uint4*>(streams + ((size_t)t * 4u + 2u) * D)[d8];
        uint4 b3 = reinterpret_cast<const uint4*>(streams + ((size_t)t * 4u + 3u) * D)[d8];
        float4 oa, ob;
        oa.x = fmaf(w.w, __uint_as_float((b3.x & 0xFFFFu) << 16), fmaf(w.z, __uint_as_float((b2.x & 0xFFFFu) << 16), fmaf(w.y, __uint_as_float((b1.x & 0xFFFFu) << 16), w.x * __uint_as_float((b0.x & 0xFFFFu) << 16))));
        oa.y = fmaf(w.w, __uint_as_float(b3.x & 0xFFFF0000u), fmaf(w.z, __uint_as_float(b2.x & 0xFFFF0000u), fmaf(w.y, __uint_as_float(b1.x & 0xFFFF0000u), w.x * __uint_as_float(b0.x & 0xFFFF0000u))));
        oa.z = fmaf(w.w, __uint_as_float((b3.y & 0xFFFFu) << 16), fmaf(w.z, __uint_as_float((b2.y & 0xFFFFu) << 16), fmaf(w.y, __uint_as_float((b1.y & 0xFFFFu) << 16), w.x * __uint_as_float((b0.y & 0xFFFFu) << 16))));
        oa.w = fmaf(w.w, __uint_as_float(b3.y & 0xFFFF0000u), fmaf(w.z, __uint_as_float(b2.y & 0xFFFF0000u), fmaf(w.y, __uint_as_float(b1.y & 0xFFFF0000u), w.x * __uint_as_float(b0.y & 0xFFFF0000u))));
        ob.x = fmaf(w.w, __uint_as_float((b3.z & 0xFFFFu) << 16), fmaf(w.z, __uint_as_float((b2.z & 0xFFFFu) << 16), fmaf(w.y, __uint_as_float((b1.z & 0xFFFFu) << 16), w.x * __uint_as_float((b0.z & 0xFFFFu) << 16))));
        ob.y = fmaf(w.w, __uint_as_float(b3.z & 0xFFFF0000u), fmaf(w.z, __uint_as_float(b2.z & 0xFFFF0000u), fmaf(w.y, __uint_as_float(b1.z & 0xFFFF0000u), w.x * __uint_as_float(b0.z & 0xFFFF0000u))));
        ob.z = fmaf(w.w, __uint_as_float((b3.w & 0xFFFFu) << 16), fmaf(w.z, __uint_as_float((b2.w & 0xFFFFu) << 16), fmaf(w.y, __uint_as_float((b1.w & 0xFFFFu) << 16), w.x * __uint_as_float((b0.w & 0xFFFFu) << 16))));
        ob.w = fmaf(w.w, __uint_as_float(b3.w & 0xFFFF0000u), fmaf(w.z, __uint_as_float(b2.w & 0xFFFF0000u), fmaf(w.y, __uint_as_float(b1.w & 0xFFFF0000u), w.x * __uint_as_float(b0.w & 0xFFFF0000u))));
        float4* out4 = reinterpret_cast<float4*>(out_hidden + (size_t)t * D);
        out4[d8 * 2u] = oa;
        out4[d8 * 2u + 1u] = ob;
        return;
    }
    if (idx >= (uint64_t)T * D) return;
    uint32_t t = (uint32_t)(idx / D);
    uint32_t d = (uint32_t)(idx - (uint64_t)t * D);
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) {
        acc = fmaf(pre_w[(size_t)t * hc + s], bf16_bits_to_f32(streams[((size_t)t * hc + s) * D + d]), acc);
    }
    out_hidden[(size_t)t * D + d] = acc;
}

static __device__ __forceinline__ uint4 ld_global_cv_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

template <typename SubT, bool HAS_PEER = false>
__global__ void k_ds_hc_post_bf16(const SubT* __restrict__ sub, const uint16_t* residual,
                                  const float* __restrict__ post_w, const float* __restrict__ comb_w,
                                  uint16_t* out_streams, uint32_t T, uint32_t D, uint32_t hc,
                                  const uint16_t* __restrict__ sub_peer = nullptr) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (hc == 4u && (D & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(sub) & 15u) == 0u) &&
        (!HAS_PEER || ((reinterpret_cast<uintptr_t>(sub_peer) & 15u) == 0u)) &&
        ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(comb_w) & 15u) == 0u)) {
        uint32_t D8 = D >> 3;
        if (idx >= (uint64_t)T * D8) return;
        uint32_t t = (uint32_t)(idx / D8);
        uint32_t d8 = (uint32_t)(idx - (uint64_t)t * D8);
        float sv[8];
        if constexpr (sizeof(SubT) == 4) {
            const float4* sub4 = reinterpret_cast<const float4*>(sub + (size_t)t * D);
            float4 sva = sub4[d8 * 2u];
            float4 svb = sub4[d8 * 2u + 1u];
            sv[0] = sva.x; sv[1] = sva.y; sv[2] = sva.z; sv[3] = sva.w;
            sv[4] = svb.x; sv[5] = svb.y; sv[6] = svb.z; sv[7] = svb.w;
        } else {
            uint4 sb = reinterpret_cast<const uint4*>(sub + (size_t)t * D)[d8];
            sv[0] = __uint_as_float((sb.x & 0xFFFFu) << 16);
            sv[1] = __uint_as_float(sb.x & 0xFFFF0000u);
            sv[2] = __uint_as_float((sb.y & 0xFFFFu) << 16);
            sv[3] = __uint_as_float(sb.y & 0xFFFF0000u);
            sv[4] = __uint_as_float((sb.z & 0xFFFFu) << 16);
            sv[5] = __uint_as_float(sb.z & 0xFFFF0000u);
            sv[6] = __uint_as_float((sb.w & 0xFFFFu) << 16);
            sv[7] = __uint_as_float(sb.w & 0xFFFF0000u);
            if constexpr (HAS_PEER) {
                uint4 sp = ld_global_cv_u4(reinterpret_cast<const uint4*>(sub_peer + (size_t)t * D) + d8);
                sv[0] += __uint_as_float((sp.x & 0xFFFFu) << 16);
                sv[1] += __uint_as_float(sp.x & 0xFFFF0000u);
                sv[2] += __uint_as_float((sp.y & 0xFFFFu) << 16);
                sv[3] += __uint_as_float(sp.y & 0xFFFF0000u);
                sv[4] += __uint_as_float((sp.z & 0xFFFFu) << 16);
                sv[5] += __uint_as_float(sp.z & 0xFFFF0000u);
                sv[6] += __uint_as_float((sp.w & 0xFFFFu) << 16);
                sv[7] += __uint_as_float(sp.w & 0xFFFF0000u);
            }
        }
        uint4 b0 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 0u) * D)[d8];
        uint4 b1 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 1u) * D)[d8];
        uint4 b2 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 2u) * D)[d8];
        uint4 b3 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 3u) * D)[d8];
        float r0[8] = {
            __uint_as_float((b0.x & 0xFFFFu) << 16), __uint_as_float(b0.x & 0xFFFF0000u),
            __uint_as_float((b0.y & 0xFFFFu) << 16), __uint_as_float(b0.y & 0xFFFF0000u),
            __uint_as_float((b0.z & 0xFFFFu) << 16), __uint_as_float(b0.z & 0xFFFF0000u),
            __uint_as_float((b0.w & 0xFFFFu) << 16), __uint_as_float(b0.w & 0xFFFF0000u)
        };
        float r1[8] = {
            __uint_as_float((b1.x & 0xFFFFu) << 16), __uint_as_float(b1.x & 0xFFFF0000u),
            __uint_as_float((b1.y & 0xFFFFu) << 16), __uint_as_float(b1.y & 0xFFFF0000u),
            __uint_as_float((b1.z & 0xFFFFu) << 16), __uint_as_float(b1.z & 0xFFFF0000u),
            __uint_as_float((b1.w & 0xFFFFu) << 16), __uint_as_float(b1.w & 0xFFFF0000u)
        };
        float r2[8] = {
            __uint_as_float((b2.x & 0xFFFFu) << 16), __uint_as_float(b2.x & 0xFFFF0000u),
            __uint_as_float((b2.y & 0xFFFFu) << 16), __uint_as_float(b2.y & 0xFFFF0000u),
            __uint_as_float((b2.z & 0xFFFFu) << 16), __uint_as_float(b2.z & 0xFFFF0000u),
            __uint_as_float((b2.w & 0xFFFFu) << 16), __uint_as_float(b2.w & 0xFFFF0000u)
        };
        float r3[8] = {
            __uint_as_float((b3.x & 0xFFFFu) << 16), __uint_as_float(b3.x & 0xFFFF0000u),
            __uint_as_float((b3.y & 0xFFFFu) << 16), __uint_as_float(b3.y & 0xFFFF0000u),
            __uint_as_float((b3.z & 0xFFFFu) << 16), __uint_as_float(b3.z & 0xFFFF0000u),
            __uint_as_float((b3.w & 0xFFFFu) << 16), __uint_as_float(b3.w & 0xFFFF0000u)
        };
        float4 pw = *reinterpret_cast<const float4*>(post_w + (size_t)t * 4u);
        const float4* cw4 = reinterpret_cast<const float4*>(comb_w + (size_t)t * 16u);
        float4 cr0 = cw4[0], cr1 = cw4[1], cr2 = cw4[2], cr3 = cw4[3];
        float p_arr[4] = {pw.x, pw.y, pw.z, pw.w};
        float c0_arr[4] = {cr0.x, cr0.y, cr0.z, cr0.w};
        float c1_arr[4] = {cr1.x, cr1.y, cr1.z, cr1.w};
        float c2_arr[4] = {cr2.x, cr2.y, cr2.z, cr2.w};
        float c3_arr[4] = {cr3.x, cr3.y, cr3.z, cr3.w};
        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            float p = p_arr[s];
            float c0 = c0_arr[s], c1 = c1_arr[s], c2 = c2_arr[s], c3 = c3_arr[s];
            auto eval = [&](int k) -> float {
                return fmaf(c3, r3[k], fmaf(c2, r2[k], fmaf(c1, r1[k], fmaf(c0, r0[k], p * sv[k]))));
            };
            uint4 ob;
            ob.x = pack_bf16_2(eval(0), eval(1));
            ob.y = pack_bf16_2(eval(2), eval(3));
            ob.z = pack_bf16_2(eval(4), eval(5));
            ob.w = pack_bf16_2(eval(6), eval(7));
            reinterpret_cast<uint4*>(out_streams + ((size_t)t * 4u + s) * D)[d8] = ob;
        }
        return;
    }
    if (idx >= (uint64_t)T * D) return;
    uint32_t t = (uint32_t)(idx / D);
    uint32_t d = (uint32_t)(idx - (uint64_t)t * D);
    float sv;
    if constexpr (sizeof(SubT) == 4) {
        sv = sub[(size_t)t * D + d];
    } else {
        sv = bf16_bits_to_f32(sub[(size_t)t * D + d]);
        if constexpr (HAS_PEER) {
            uint16_t pv;
            asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(pv) : "l"(sub_peer + (size_t)t * D + d));
            sv += bf16_bits_to_f32(pv);
        }
    }
    const float* pw = post_w + (size_t)t * hc;
    const float* cw = comb_w + (size_t)t * hc * hc;
    float r_in[8];
    uint32_t hc_c = (hc <= 8u) ? hc : 8u;
    for (uint32_t r = 0; r < hc_c; ++r) {
        r_in[r] = bf16_bits_to_f32(residual[((size_t)t * hc + r) * D + d]);
    }
    for (uint32_t s = 0; s < hc; ++s) {
        float acc = pw[s] * sv;
        for (uint32_t r = 0; r < hc; ++r) {
            float rv = (r < 8u) ? r_in[r] : bf16_bits_to_f32(residual[((size_t)t * hc + r) * D + d]);
            acc = fmaf(cw[r * hc + s], rv, acc);
        }
        out_streams[((size_t)t * hc + s) * D + d] = f32_to_bf16_rn_bits(acc);
    }
}

template <typename SubT, bool HAS_PEER = false>
__global__ void k_ds_hc_post_rmsnorm_inv_bf16(const SubT* __restrict__ sub,
                                              const uint16_t* residual,
                                              const float* __restrict__ post_w,
                                              const float* __restrict__ comb_w,
                                              uint16_t* out_streams,
                                              float* __restrict__ inv_out,
                                              uint32_t T, uint32_t D, uint32_t hc, float eps,
                                              const uint16_t* __restrict__ sub_peer = nullptr) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    if (hc == 4u && (D & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(sub) & 15u) == 0u) &&
        (!HAS_PEER || ((reinterpret_cast<uintptr_t>(sub_peer) & 15u) == 0u)) &&
        ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(comb_w) & 15u) == 0u)) {
        uint32_t D8 = D >> 3;
        const SubT* sub_row = sub + (size_t)t * D;
        const uint16_t* sub_peer_row = HAS_PEER ? (sub_peer + (size_t)t * D) : nullptr;
        const uint4* res0 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 0u) * D);
        const uint4* res1 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 1u) * D);
        const uint4* res2 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 2u) * D);
        const uint4* res3 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 3u) * D);
        float4 pw = *reinterpret_cast<const float4*>(post_w + (size_t)t * 4u);
        const float4* cw4 = reinterpret_cast<const float4*>(comb_w + (size_t)t * 16u);
        float4 cr0 = cw4[0], cr1 = cw4[1], cr2 = cw4[2], cr3 = cw4[3];
        float p_arr[4] = {pw.x, pw.y, pw.z, pw.w};
        float c0_arr[4] = {cr0.x, cr0.y, cr0.z, cr0.w};
        float c1_arr[4] = {cr1.x, cr1.y, cr1.z, cr1.w};
        float c2_arr[4] = {cr2.x, cr2.y, cr2.z, cr2.w};
        float c3_arr[4] = {cr3.x, cr3.y, cr3.z, cr3.w};

        for (uint32_t d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            float sv[8];
            if constexpr (sizeof(SubT) == 4) {
                const float4* sub4 = reinterpret_cast<const float4*>(sub_row);
                float4 sva = sub4[d8 * 2u];
                float4 svb = sub4[d8 * 2u + 1u];
                sv[0] = sva.x; sv[1] = sva.y; sv[2] = sva.z; sv[3] = sva.w;
                sv[4] = svb.x; sv[5] = svb.y; sv[6] = svb.z; sv[7] = svb.w;
            } else {
                uint4 sb = reinterpret_cast<const uint4*>(sub_row)[d8];
                sv[0] = __uint_as_float((sb.x & 0xFFFFu) << 16);
                sv[1] = __uint_as_float(sb.x & 0xFFFF0000u);
                sv[2] = __uint_as_float((sb.y & 0xFFFFu) << 16);
                sv[3] = __uint_as_float(sb.y & 0xFFFF0000u);
                sv[4] = __uint_as_float((sb.z & 0xFFFFu) << 16);
                sv[5] = __uint_as_float(sb.z & 0xFFFF0000u);
                sv[6] = __uint_as_float((sb.w & 0xFFFFu) << 16);
                sv[7] = __uint_as_float(sb.w & 0xFFFF0000u);
                if constexpr (HAS_PEER) {
                    uint4 sp = ld_global_cv_u4(reinterpret_cast<const uint4*>(sub_peer_row) + d8);
                    sv[0] += __uint_as_float((sp.x & 0xFFFFu) << 16);
                    sv[1] += __uint_as_float(sp.x & 0xFFFF0000u);
                    sv[2] += __uint_as_float((sp.y & 0xFFFFu) << 16);
                    sv[3] += __uint_as_float(sp.y & 0xFFFF0000u);
                    sv[4] += __uint_as_float((sp.z & 0xFFFFu) << 16);
                    sv[5] += __uint_as_float(sp.z & 0xFFFF0000u);
                    sv[6] += __uint_as_float((sp.w & 0xFFFFu) << 16);
                    sv[7] += __uint_as_float(sp.w & 0xFFFF0000u);
                }
            }
            uint4 b0 = res0[d8];
            uint4 b1 = res1[d8];
            uint4 b2 = res2[d8];
            uint4 b3 = res3[d8];
            float r0[8] = {
                __uint_as_float((b0.x & 0xFFFFu) << 16), __uint_as_float(b0.x & 0xFFFF0000u),
                __uint_as_float((b0.y & 0xFFFFu) << 16), __uint_as_float(b0.y & 0xFFFF0000u),
                __uint_as_float((b0.z & 0xFFFFu) << 16), __uint_as_float(b0.z & 0xFFFF0000u),
                __uint_as_float((b0.w & 0xFFFFu) << 16), __uint_as_float(b0.w & 0xFFFF0000u)
            };
            float r1[8] = {
                __uint_as_float((b1.x & 0xFFFFu) << 16), __uint_as_float(b1.x & 0xFFFF0000u),
                __uint_as_float((b1.y & 0xFFFFu) << 16), __uint_as_float(b1.y & 0xFFFF0000u),
                __uint_as_float((b1.z & 0xFFFFu) << 16), __uint_as_float(b1.z & 0xFFFF0000u),
                __uint_as_float((b1.w & 0xFFFFu) << 16), __uint_as_float(b1.w & 0xFFFF0000u)
            };
            float r2[8] = {
                __uint_as_float((b2.x & 0xFFFFu) << 16), __uint_as_float(b2.x & 0xFFFF0000u),
                __uint_as_float((b2.y & 0xFFFFu) << 16), __uint_as_float(b2.y & 0xFFFF0000u),
                __uint_as_float((b2.z & 0xFFFFu) << 16), __uint_as_float(b2.z & 0xFFFF0000u),
                __uint_as_float((b2.w & 0xFFFFu) << 16), __uint_as_float(b2.w & 0xFFFF0000u)
            };
            float r3[8] = {
                __uint_as_float((b3.x & 0xFFFFu) << 16), __uint_as_float(b3.x & 0xFFFF0000u),
                __uint_as_float((b3.y & 0xFFFFu) << 16), __uint_as_float(b3.y & 0xFFFF0000u),
                __uint_as_float((b3.z & 0xFFFFu) << 16), __uint_as_float(b3.z & 0xFFFF0000u),
                __uint_as_float((b3.w & 0xFFFFu) << 16), __uint_as_float(b3.w & 0xFFFF0000u)
            };
            #pragma unroll
            for (uint32_t s = 0; s < 4u; ++s) {
                float p = p_arr[s];
                float c0 = c0_arr[s], c1 = c1_arr[s], c2 = c2_arr[s], c3 = c3_arr[s];
                auto eval = [&](int k) -> float {
                    return fmaf(c3, r3[k], fmaf(c2, r2[k], fmaf(c1, r1[k], fmaf(c0, r0[k], p * sv[k]))));
                };
                uint4 ob;
                ob.x = pack_bf16_2(eval(0), eval(1));
                ob.y = pack_bf16_2(eval(2), eval(3));
                ob.z = pack_bf16_2(eval(4), eval(5));
                ob.w = pack_bf16_2(eval(6), eval(7));
                reinterpret_cast<uint4*>(out_streams + ((size_t)t * 4u + s) * D)[d8] = ob;
                float f0 = __uint_as_float((ob.x & 0xFFFFu) << 16);
                float f1 = __uint_as_float(ob.x & 0xFFFF0000u);
                float f2 = __uint_as_float((ob.y & 0xFFFFu) << 16);
                float f3 = __uint_as_float(ob.y & 0xFFFF0000u);
                float f4 = __uint_as_float((ob.z & 0xFFFFu) << 16);
                float f5 = __uint_as_float(ob.z & 0xFFFF0000u);
                float f6 = __uint_as_float((ob.w & 0xFFFFu) << 16);
                float f7 = __uint_as_float(ob.w & 0xFFFF0000u);
                ss0 = fmaf(f0, f0, ss0);
                ss1 = fmaf(f1, f1, ss1);
                ss2 = fmaf(f2, f2, ss2);
                ss3 = fmaf(f3, f3, ss3);
                ss0 = fmaf(f4, f4, ss0);
                ss1 = fmaf(f5, f5, ss1);
                ss2 = fmaf(f6, f6, ss2);
                ss3 = fmaf(f7, f7, ss3);
            }
        }
    } else {
        const float* pw = post_w + (size_t)t * hc;
        const float* cw = comb_w + (size_t)t * hc * hc;
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            float sv;
            if constexpr (sizeof(SubT) == 4) {
                sv = sub[(size_t)t * D + d];
            } else {
                sv = bf16_bits_to_f32(sub[(size_t)t * D + d]);
                if constexpr (HAS_PEER) {
                    uint16_t pv;
                    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(pv) : "l"(sub_peer + (size_t)t * D + d));
                    sv += bf16_bits_to_f32(pv);
                }
            }
            float r_in[8];
            uint32_t hc_c = (hc <= 8u) ? hc : 8u;
            for (uint32_t r = 0; r < hc_c; ++r) {
                r_in[r] = bf16_bits_to_f32(residual[((size_t)t * hc + r) * D + d]);
            }
            for (uint32_t s = 0; s < hc; ++s) {
                float acc = pw[s] * sv;
                for (uint32_t r = 0; r < hc; ++r) {
                    float rv = (r < 8u) ? r_in[r] : bf16_bits_to_f32(residual[((size_t)t * hc + r) * D + d]);
                    acc = fmaf(cw[r * hc + s], rv, acc);
                }
                uint16_t b = f32_to_bf16_rn_bits(acc);
                out_streams[((size_t)t * hc + s) * D + d] = b;
                float fv = bf16_bits_to_f32(b);
                ss0 = fmaf(fv, fv, ss0);
            }
        }
    }
    float ss = (ss0 + ss1) + (ss2 + ss3);
    __shared__ float partials[16];
    uint32_t sg = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    float sg_sum = warp_sum(ss);
    if (lane == 0u) partials[sg] = sg_sum;
    __syncthreads();
    uint32_t n_sg = (blockDim.x + 31u) >> 5;
    if (sg == 0u) {
        float v = (lane < n_sg) ? partials[lane] : 0.0f;
        float tot = warp_sum(v);
        if (lane == 0u) inv_out[t] = rsqrtf(tot / (float)((size_t)hc * D) + eps);
    }
}

__global__ void k_ds_engram_apply_bf16(uint16_t* __restrict__ streams, const float* __restrict__ ekv,
                                       const float* __restrict__ gate, uint32_t T, uint32_t D, uint32_t hc, float eps) {
    uint32_t s = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    if (s >= hc || t >= T) return;
    uint16_t* xp = streams + ((size_t)t * hc + s) * D;
    const float* kv_base = ekv + (size_t)t * (hc + 1u) * D;
    const float* kp = kv_base + (size_t)s * D;
    const float* vp = kv_base + (size_t)hc * D;
    const float* gp = gate + (size_t)s * D;

    float x_ss = 0.0f, k_ss = 0.0f, raw_dot = 0.0f;
    if ((D & 7u) == 0u && ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(kp) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u)) {
        uint32_t d8 = D >> 3;
        for (uint32_t i = tid; i < d8; i += blockDim.x) {
            uint4 xv4 = reinterpret_cast<const uint4*>(xp)[i];
            float4 k0 = reinterpret_cast<const float4*>(kp)[i * 2u];
            float4 k1 = reinterpret_cast<const float4*>(kp)[i * 2u + 1u];
            float4 g0 = reinterpret_cast<const float4*>(gp)[i * 2u];
            float4 g1 = reinterpret_cast<const float4*>(gp)[i * 2u + 1u];
            float x0 = __uint_as_float((xv4.x & 0xFFFFu) << 16);
            float x1 = __uint_as_float(xv4.x & 0xFFFF0000u);
            float x2 = __uint_as_float((xv4.y & 0xFFFFu) << 16);
            float x3 = __uint_as_float(xv4.y & 0xFFFF0000u);
            float x4 = __uint_as_float((xv4.z & 0xFFFFu) << 16);
            float x5 = __uint_as_float(xv4.z & 0xFFFF0000u);
            float x6 = __uint_as_float((xv4.w & 0xFFFFu) << 16);
            float x7 = __uint_as_float(xv4.w & 0xFFFF0000u);
            x_ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, x_ss))));
            x_ss = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, x_ss))));
            k_ss = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k0.z, k0.z, fmaf(k0.w, k0.w, k_ss))));
            k_ss = fmaf(k1.x, k1.x, fmaf(k1.y, k1.y, fmaf(k1.z, k1.z, fmaf(k1.w, k1.w, k_ss))));
            raw_dot = fmaf(x0 * k0.x, g0.x, fmaf(x1 * k0.y, g0.y, fmaf(x2 * k0.z, g0.z, fmaf(x3 * k0.w, g0.w, raw_dot))));
            raw_dot = fmaf(x4 * k1.x, g1.x, fmaf(x5 * k1.y, g1.y, fmaf(x6 * k1.z, g1.z, fmaf(x7 * k1.w, g1.w, raw_dot))));
        }
    } else {
        for (uint32_t d = tid; d < D; d += blockDim.x) {
            float xv = bf16_bits_to_f32(xp[d]);
            float kv = kp[d];
            x_ss = fmaf(xv, xv, x_ss);
            k_ss = fmaf(kv, kv, k_ss);
            raw_dot = fmaf(xv * kv, gp[d], raw_dot);
        }
    }
    x_ss = warp_sum(x_ss);
    k_ss = warp_sum(k_ss);
    raw_dot = warp_sum(raw_dot);
    __shared__ float s_red[3][8];
    if (lane == 0u) {
        s_red[0][warp] = x_ss;
        s_red[1][warp] = k_ss;
        s_red[2][warp] = raw_dot;
    }
    __syncthreads();
    __shared__ float s_gate;
    if (warp == 0u) {
        uint32_t nw = blockDim.x >> 5;
        float vx = (lane < nw) ? s_red[0][lane] : 0.0f;
        float vk = (lane < nw) ? s_red[1][lane] : 0.0f;
        float vd = (lane < nw) ? s_red[2][lane] : 0.0f;
        vx = warp_sum(vx);
        vk = warp_sum(vk);
        vd = warp_sum(vd);
        if (lane == 0u) {
            float inv_x = rsqrtf(vx / (float)D + eps);
            float inv_k = rsqrtf(vk / (float)D + eps);
            float dval = vd * inv_x * inv_k * rsqrtf((float)D);
            float mag = sqrtf(fmaxf(fabsf(dval), 1e-6f));
            float signed_mag = (dval < 0.0f) ? -mag : mag;
            s_gate = 1.0f / (1.0f + expf(-signed_mag));
        }
    }
    __syncthreads();
    float g = s_gate;
    if ((D & 7u) == 0u && ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(vp) & 15u) == 0u)) {
        uint32_t d8 = D >> 3;
        for (uint32_t i = tid; i < d8; i += blockDim.x) {
            uint4 xv4 = reinterpret_cast<const uint4*>(xp)[i];
            float4 v0 = reinterpret_cast<const float4*>(vp)[i * 2u];
            float4 v1 = reinterpret_cast<const float4*>(vp)[i * 2u + 1u];
            uint4 out4;
            out4.x = pack_bf16_2(fmaf(v0.x, g, __uint_as_float((xv4.x & 0xFFFFu) << 16)),
                                 fmaf(v0.y, g, __uint_as_float(xv4.x & 0xFFFF0000u)));
            out4.y = pack_bf16_2(fmaf(v0.z, g, __uint_as_float((xv4.y & 0xFFFFu) << 16)),
                                 fmaf(v0.w, g, __uint_as_float(xv4.y & 0xFFFF0000u)));
            out4.z = pack_bf16_2(fmaf(v1.x, g, __uint_as_float((xv4.z & 0xFFFFu) << 16)),
                                 fmaf(v1.y, g, __uint_as_float(xv4.z & 0xFFFF0000u)));
            out4.w = pack_bf16_2(fmaf(v1.z, g, __uint_as_float((xv4.w & 0xFFFFu) << 16)),
                                 fmaf(v1.w, g, __uint_as_float(xv4.w & 0xFFFF0000u)));
            reinterpret_cast<uint4*>(xp)[i] = out4;
        }
    } else {
        for (uint32_t d = tid; d < D; d += blockDim.x) {
            float xv = bf16_bits_to_f32(xp[d]) + vp[d] * g;
            xp[d] = f32_to_bf16_rn_bits(xv);
        }
    }
}

__global__ void k_ds_rope_partial(float* X, uint32_t T, uint32_t start_pos, uint32_t pos_stride,
                                  uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                                  uint32_t n_rot, uint32_t inverse, float freq_base) {
    uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t t = blockIdx.z;
    if (pair >= (n_rot >> 1) || h >= n_heads || t >= T) return;
    float pos = (float)(start_pos + t * pos_stride);
    float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)n_rot);
    float c = cosf(theta);
    float s = sinf(theta);
    if (inverse) s = -s;
    float* p = X + ((size_t)t * n_heads + h) * head_dim + n_nope + pair * 2u;
    float x0 = p[0];
    float x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

__global__ void k_ds_comp_group_reduce(const float* raw_kv, const float* raw_score, const float* norm_w,
                                       float* comp_kv, uint32_t n_blocks, uint32_t ratio,
                                       uint32_t head_dim, float eps,
                                       uint32_t start_raw_pos = 0u, uint32_t raw_cap = 0u) {
    uint32_t b = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (b >= n_blocks) return;
    float* out = comp_kv + (size_t)b * head_dim;
    uint32_t base_pos = start_raw_pos + b * ratio;
    float ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float acc = 0.0f;
        if (ratio == 1u) {
            uint32_t p = kv_ring_pos(base_pos, raw_cap);
            acc = raw_kv[(size_t)p * head_dim + d];
        } else {
            float mx = -1e30f;
            for (uint32_t r = 0; r < ratio; ++r) {
                uint32_t p = kv_ring_pos(base_pos + r, raw_cap);
                float sc = raw_score[(size_t)p * head_dim + d];
                if (sc > mx) mx = sc;
            }
            float denom = 0.0f;
            for (uint32_t r = 0; r < ratio; ++r) {
                uint32_t p = kv_ring_pos(base_pos + r, raw_cap);
                float w = expf(raw_score[(size_t)p * head_dim + d] - mx);
                denom += w;
                acc = fmaf(w, raw_kv[(size_t)p * head_dim + d], acc);
            }
            acc /= denom;
        }
        out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    float inv = rsqrtf(warp_sum(ss) / (float)head_dim + eps);
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        out[d] = out[d] * inv * norm_w[d];
    }
}

__global__ void k_ds_indexer_score_topk(const float* idx_q, const uint16_t* comp_ik, const float* idx_w,
                                        float* scratch_scores, int32_t* out_topk,
                                        uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
                                        uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio,
                                        uint32_t sliding_window, uint32_t top_k, float iw_scale,
                                        const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    if (t >= T) return;
    uint32_t q_pos = start_pos + t;
    uint32_t n_elig = (q_pos + 1u) / ratio;
    if (n_elig > n_comp) n_elig = n_comp;
    (void)sliding_window;

    int32_t* dst = out_topk + (size_t)t * top_k;
    if (n_elig <= top_k) {
        for (uint32_t k = tid; k < top_k; k += blockDim.x) {
            dst[k] = (k < n_elig) ? (int32_t)csa2_map_paged_row(slot_bt, k, epb) : -1;
        }
        return;
    }

    float* sc_buf = scratch_scores + (size_t)t * max_comp;
    const float* qp = idx_q + (size_t)t * n_idx_head * idx_dim;
    const float* wp = idx_w + (size_t)t * n_idx_head;

    if (idx_dim == 128u && n_idx_head <= 64u) {
        __shared__ __half s_q[64][128];
        __shared__ float s_w[64];
        uint32_t q_elems = n_idx_head * 128u;
        for (uint32_t i = tid; i < q_elems; i += blockDim.x) {
            s_q[i >> 7][i & 127u] = __float2half(qp[i]);
        }
        if (tid < n_idx_head) s_w[tid] = wp[tid] * iw_scale;
        __syncthreads();

        for (uint32_t c = warp; c < n_elig; c += 8u) {
            uint32_t phys_c = csa2_map_paged_row(slot_bt, c, epb);
            const uint16_t* kp = comp_ik + (size_t)phys_c * 128u;
            float k0 = __half2float(__ushort_as_half(kp[lane]));
            float k1 = __half2float(__ushort_as_half(kp[lane + 32u]));
            float k2 = __half2float(__ushort_as_half(kp[lane + 64u]));
            float k3 = __half2float(__ushort_as_half(kp[lane + 96u]));
            float tot = 0.0f;
            for (uint32_t h = 0; h < n_idx_head; ++h) {
                const __half* qh = s_q[h];
                float dot = fmaf(__half2float(qh[lane]), k0,
                            fmaf(__half2float(qh[lane + 32u]), k1,
                            fmaf(__half2float(qh[lane + 64u]), k2,
                                 __half2float(qh[lane + 96u]) * k3)));
                float s = warp_sum(dot);
                if (lane == 0u && s > 0.0f) tot = fmaf(s_w[h], s, tot);
            }
            if (lane == 0u) sc_buf[c] = tot;
        }
    } else {
        for (uint32_t c = warp; c < n_elig; c += 8u) {
            uint32_t phys_c = csa2_map_paged_row(slot_bt, c, epb);
            const uint16_t* kp = comp_ik + (size_t)phys_c * idx_dim;
            float tot = 0.0f;
            for (uint32_t h = 0; h < n_idx_head; ++h) {
                const float* qh = qp + (size_t)h * idx_dim;
                float dot = 0.0f;
                for (uint32_t d = lane; d < idx_dim; d += 32u) dot = fmaf(qh[d], __half2float(__ushort_as_half(kp[d])), dot);
                float s = warp_sum(dot);
                if (lane == 0u && s > 0.0f) tot = fmaf(wp[h] * iw_scale, s, tot);
            }
            if (lane == 0u) sc_buf[c] = tot;
        }
    }
    __syncthreads();

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    for (uint32_t k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (uint32_t c = tid; c < n_elig; c += blockDim.x) {
            float v = sc_buf[c];
            if (v > best_v) { best_v = v; best_i = (int32_t)c; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_val[warp] = best_v; s_idx[warp] = best_i; }
        __syncthreads();
        if (tid == 0u) {
            float bv = -1e30f;
            int32_t bi = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_val[w] > bv) { bv = s_val[w]; bi = s_idx[w]; }
            }
            dst[k] = (bi >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)bi, epb) : -1;
            if (bi >= 0) sc_buf[bi] = -1e30f;
        }
        __syncthreads();
    }
}

template <bool FP8_KV>
__device__ __forceinline__ void load_kv_row_to_smem_512(
    const void* __restrict__ base_ptr, const float* __restrict__ scales_ptr,
    uint32_t row, float* __restrict__ dst, uint32_t lane) {
    if constexpr (FP8_KV) {
        const uint2* src2 = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(base_ptr) + (size_t)row * 512u);
        const float* sc_row = scales_ptr + (size_t)row * 8u;
        #pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            uint32_t idx2 = k * 32u + lane;
            uint2 v = __ldg(src2 + idx2);
            float sc = __ldg(sc_row + (idx2 >> 3));
            __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.x & 0xFFFFu), __NV_E4M3));
            __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.x >> 16), __NV_E4M3));
            __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.y & 0xFFFFu), __NV_E4M3));
            __half2 h3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.y >> 16), __NV_E4M3));
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
            uint32_t col = idx2 * 8u;
            *reinterpret_cast<float4*>(dst + col) = make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
            *reinterpret_cast<float4*>(dst + col + 4u) = make_float4(f2.x * sc, f2.y * sc, f3.x * sc, f3.y * sc);
        }
    } else {
        const uint4* src4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(base_ptr) + (size_t)row * 512u);
        #pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            uint32_t idx4 = k * 32u + lane;
            uint4 v = src4[idx4];
            const __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
            const __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
            const __half2 h2 = *reinterpret_cast<const __half2*>(&v.z);
            const __half2 h3 = *reinterpret_cast<const __half2*>(&v.w);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
            uint32_t col = idx4 * 8u;
            *reinterpret_cast<float4*>(dst + col) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(dst + col + 4u) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    }
}

template <bool FP8_KV = false>
__global__ void k_ds_mqa_sink_attn_8w(const float* __restrict__ Q, const void* __restrict__ kv_cache,
                                      const void* __restrict__ comp_kv, const int32_t* __restrict__ topk_sel,
                                      const float* __restrict__ sinks, float* __restrict__ out,
                                      uint32_t T, uint32_t start_pos, uint32_t n_heads,
                                      uint32_t sliding_window, uint32_t n_comp_sel, float scale,
                                      const float* __restrict__ kv_scales = nullptr,
                                      const float* __restrict__ comp_scales = nullptr,
                                      uint32_t kv_ring_cap = 0u,
                                      uint32_t swa_min_pos = 0u) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h = blockIdx.x * 8u + warp;
    uint32_t t = blockIdx.y;
    if (t >= T) return;

    uint32_t q_pos = start_pos + t;
    uint32_t win_start = (sliding_window > 0u && q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    if (win_start < swa_min_pos) win_start = min(swa_min_pos, q_pos);
    bool valid_h = (h < n_heads);

    float q_reg[16];
    float acc_reg[16];
    if (valid_h) {
        const float* qp = Q + ((size_t)t * n_heads + h) * 512u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            q_reg[i] = qp[i * 32u + lane];
            acc_reg[i] = 0.0f;
        }
    }
    float m = valid_h ? sinks[h] : 0.0f;
    float l = 1.0f;

    __shared__ alignas(16) float s_kv[8][512];
    __shared__ int32_t s_valid[8];

    if (comp_kv && topk_sel && n_comp_sel > 0u) {
        const int32_t* sel = topk_sel + (size_t)t * n_comp_sel;
        for (uint32_t base = 0; base < n_comp_sel; base += 8u) {
            uint32_t cnt = min(8u, n_comp_sel - base);
            if (threadIdx.x < 8u) {
                s_valid[threadIdx.x] = (threadIdx.x < cnt) ? sel[base + threadIdx.x] : -1;
            }
            __syncthreads();
            int32_t my_c = s_valid[warp];
            if (my_c >= 0) {
                load_kv_row_to_smem_512<FP8_KV>(comp_kv, comp_scales, (uint32_t)my_c, s_kv[warp], lane);
            }
            __syncthreads();
            if (valid_h) {
                float sc[8];
                float m_blk = m;
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    if (j < cnt && s_valid[j] >= 0) {
                        const float* kvp = s_kv[j];
                        float dot = 0.0f;
                        #pragma unroll
                        for (uint32_t i = 0; i < 16u; ++i) dot = fmaf(q_reg[i], kvp[i * 32u + lane], dot);
                        float s_val = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
                        sc[j] = s_val;
                        m_blk = fmaxf(m_blk, s_val);
                    } else {
                        sc[j] = -1e30f;
                    }
                }
                float alpha = __expf(m - m_blk);
                l *= alpha;
                #pragma unroll
                for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] *= alpha;
                float w[8];
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    float wj = (j < cnt && s_valid[j] >= 0) ? __expf(sc[j] - m_blk) : 0.0f;
                    w[j] = wj;
                    l += wj;
                }
                m = m_blk;
                for (uint32_t j = 0; j < cnt; ++j) {
                    float wj = w[j];
                    if (wj == 0.0f) continue;
                    const float* kvp = s_kv[j];
                    #pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] = fmaf(wj, kvp[i * 32u + lane], acc_reg[i]);
                }
            }
            __syncthreads();
        }
    }

    uint32_t win_len = q_pos - win_start + 1u;
    for (uint32_t base = 0; base < win_len; base += 8u) {
        uint32_t cnt = min(8u, win_len - base);
        if (warp < cnt) {
            load_kv_row_to_smem_512<FP8_KV>(kv_cache, kv_scales, kv_ring_pos(win_start + base + warp, kv_ring_cap), s_kv[warp], lane);
        }
        __syncthreads();
        if (valid_h) {
            float sc[8];
            float m_blk = m;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                if (j < cnt) {
                    const float* kvp = s_kv[j];
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i) dot = fmaf(q_reg[i], kvp[i * 32u + lane], dot);
                    float s_val = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
                    sc[j] = s_val;
                    m_blk = fmaxf(m_blk, s_val);
                } else {
                    sc[j] = -1e30f;
                }
            }
            float alpha = __expf(m - m_blk);
            l *= alpha;
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] *= alpha;
            float w[8];
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                float wj = (j < cnt) ? __expf(sc[j] - m_blk) : 0.0f;
                w[j] = wj;
                l += wj;
            }
            m = m_blk;
            for (uint32_t j = 0; j < cnt; ++j) {
                float wj = w[j];
                const float* kvp = s_kv[j];
                #pragma unroll
                for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] = fmaf(wj, kvp[i * 32u + lane], acc_reg[i]);
            }
        }
        __syncthreads();
    }

    if (valid_h) {
        float inv_l = 1.0f / l;
        float* op = out + ((size_t)t * n_heads + h) * 512u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) op[i * 32u + lane] = acc_reg[i] * inv_l;
    }
}

__global__ void k_ds_mqa_sink_attn(const float* Q, const uint16_t* kv_cache, const uint16_t* comp_kv,
                                   const int32_t* topk_sel, const float* sinks, float* out,
                                   uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                                   uint32_t sliding_window, uint32_t n_comp_sel, float scale,
                                   uint32_t kv_ring_cap = 0u, uint32_t swa_min_pos = 0u) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= n_heads || t >= T) return;

    const float* qp = Q + ((size_t)t * n_heads + h) * head_dim;
    float* op = out + ((size_t)t * n_heads + h) * head_dim;
    uint32_t q_pos = start_pos + t;
    uint32_t win_start = (sliding_window > 0u && q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    if (win_start < swa_min_pos) win_start = min(swa_min_pos, q_pos);

    float m = sinks[h];
    float l = 1.0f;

    if (head_dim <= 512u) {
        float q_reg[16];
        float acc_reg[16];
        uint32_t n_it = (head_dim + 31u) >> 5;
        for (uint32_t i = 0; i < n_it; ++i) {
            uint32_t d = i * 32u + lane;
            q_reg[i] = (d < head_dim) ? qp[d] : 0.0f;
            acc_reg[i] = 0.0f;
        }
        if (comp_kv && topk_sel && n_comp_sel > 0u) {
            const int32_t* sel = topk_sel + (size_t)t * n_comp_sel;
            for (uint32_t idx = 0; idx < n_comp_sel; ++idx) {
                int32_t c = sel[idx];
                if (c < 0) continue;
                const __half* kvp = reinterpret_cast<const __half*>(comp_kv + (size_t)(uint32_t)c * head_dim);
                float kv_reg[16];
                float dot = 0.0f;
                for (uint32_t i = 0; i < n_it; ++i) {
                    uint32_t d = i * 32u + lane;
                    float kv_v = (d < head_dim) ? __half2float(kvp[d]) : 0.0f;
                    kv_reg[i] = kv_v;
                    dot = fmaf(q_reg[i], kv_v, dot);
                }
                float sc = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
                float m_new = fmaxf(m, sc);
                float alpha = expf(m - m_new);
                float beta = expf(sc - m_new);
                l = l * alpha + beta;
                for (uint32_t i = 0; i < n_it; ++i) acc_reg[i] = fmaf(beta, kv_reg[i], acc_reg[i] * alpha);
                m = m_new;
            }
        }
        for (uint32_t pos = win_start; pos <= q_pos; ++pos) {
            const __half* kvp = reinterpret_cast<const __half*>(kv_cache + (size_t)kv_ring_pos(pos, kv_ring_cap) * head_dim);
            float kv_reg[16];
            float dot = 0.0f;
            for (uint32_t i = 0; i < n_it; ++i) {
                uint32_t d = i * 32u + lane;
                float kv_v = (d < head_dim) ? __half2float(kvp[d]) : 0.0f;
                kv_reg[i] = kv_v;
                dot = fmaf(q_reg[i], kv_v, dot);
            }
            float sc = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
            float m_new = fmaxf(m, sc);
            float alpha = expf(m - m_new);
            float beta = expf(sc - m_new);
            l = l * alpha + beta;
            for (uint32_t i = 0; i < n_it; ++i) acc_reg[i] = fmaf(beta, kv_reg[i], acc_reg[i] * alpha);
            m = m_new;
        }
        float inv_l = 1.0f / l;
        for (uint32_t i = 0; i < n_it; ++i) {
            uint32_t d = i * 32u + lane;
            if (d < head_dim) op[d] = acc_reg[i] * inv_l;
        }
        return;
    }

    for (uint32_t d = lane; d < head_dim; d += 32u) op[d] = 0.0f;

    if (comp_kv && topk_sel && n_comp_sel > 0u) {
        const int32_t* sel = topk_sel + (size_t)t * n_comp_sel;
        for (uint32_t idx = 0; idx < n_comp_sel; ++idx) {
            int32_t c = sel[idx];
            if (c < 0) continue;
            const __half* kvp = reinterpret_cast<const __half*>(comp_kv + (size_t)(uint32_t)c * head_dim);
            float dot = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) dot = fmaf(qp[d], __half2float(kvp[d]), dot);
            float sc = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
            float m_new = fmaxf(m, sc);
            float alpha = expf(m - m_new);
            float beta = expf(sc - m_new);
            l = l * alpha + beta;
            for (uint32_t d = lane; d < head_dim; d += 32u) op[d] = op[d] * alpha + beta * __half2float(kvp[d]);
            m = m_new;
        }
    }

    for (uint32_t pos = win_start; pos <= q_pos; ++pos) {
        const __half* kvp = reinterpret_cast<const __half*>(kv_cache + (size_t)kv_ring_pos(pos, kv_ring_cap) * head_dim);
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) dot = fmaf(qp[d], __half2float(kvp[d]), dot);
        float sc = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m, sc);
        float alpha = expf(m - m_new);
        float beta = expf(sc - m_new);
        l = l * alpha + beta;
        for (uint32_t d = lane; d < head_dim; d += 32u) op[d] = op[d] * alpha + beta * __half2float(kvp[d]);
        m = m_new;
    }

    float inv_l = 1.0f / l;
    for (uint32_t d = lane; d < head_dim; d += 32u) op[d] *= inv_l;
}

__device__ __forceinline__ void ds_router_finalize_topk(
    int32_t* picked_id, float* picked_w, int32_t* ids, float* ws,
    uint32_t top_k, float route_scale, float router_top_p, uint32_t router_min_k) {
    float denom = 1e-20f;
    for (uint32_t k = 0; k < top_k; ++k) denom += picked_w[k];
    if (router_top_p >= 1.0f || top_k <= 1u) {
        for (uint32_t k = 0; k < top_k; ++k) {
            ids[k] = picked_id[k];
            ws[k] = (picked_w[k] / denom) * route_scale;
        }
        return;
    }
    for (uint32_t i = 1u; i < top_k; ++i) {
        float kw = picked_w[i];
        int32_t ki = picked_id[i];
        uint32_t j = i;
        while (j > 0u && (picked_w[j - 1u] < kw || (picked_w[j - 1u] == kw && picked_id[j - 1u] > ki))) {
            picked_w[j] = picked_w[j - 1u];
            picked_id[j] = picked_id[j - 1u];
            --j;
        }
        picked_w[j] = kw;
        picked_id[j] = ki;
    }
    uint32_t min_keep = (router_min_k > 0u) ? (router_min_k < top_k ? router_min_k : top_k) : 1u;
    float kept_w = 0.0f;
    uint32_t keep = 0u;
    for (uint32_t k = 0; k < top_k; ++k) {
        kept_w += picked_w[k];
        keep = k + 1u;
        if (keep >= min_keep && (kept_w / denom) >= router_top_p) break;
    }
    float keep_denom = 1e-20f + kept_w;
    for (uint32_t k = 0; k < top_k; ++k) {
        if (k < keep) {
            ids[k] = picked_id[k];
            ws[k] = (picked_w[k] / keep_denom) * route_scale;
        } else {
            ids[k] = -1;
            ws[k] = 0.0f;
        }
    }
}

__global__ void k_ds_router_sqrtsoftplus_topk(const float* logits, const float* bias,
                                              int32_t* out_ids, float* out_w,
                                              uint32_t T, uint32_t E, uint32_t top_k,
                                              uint32_t has_bias, float route_scale,
                                              float router_top_p, uint32_t router_min_k,
                                              const uint8_t* image_mask, const float* bias_vl) {
    uint32_t t = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (t >= T) return;
    const float* lp = logits + (size_t)t * E;
    const float* bptr = (image_mask && bias_vl && image_mask[t]) ? bias_vl : bias;
    int32_t* ids = out_ids + (size_t)t * top_k;
    float* ws = out_w + (size_t)t * top_k;

    __shared__ float s_p[512];
    __shared__ float s_s[512];
    if (E <= 512u) {
        for (uint32_t e = lane; e < E; e += 32u) {
            float x = lp[e];
            float sp = (x > 20.0f) ? x : log1pf(expf(x));
            float p = sqrtf(fmaxf(sp, 0.0f));
            s_p[e] = p;
            s_s[e] = has_bias ? (p + bptr[e]) : p;
        }
        __syncwarp();
        float picked_w[16];
        int32_t picked_id[16];
        for (uint32_t k = 0; k < top_k; ++k) {
            float best_s = -1e30f;
            int32_t best_e = -1;
            for (uint32_t e = lane; e < E; e += 32u) {
                float sv = s_s[e];
                if (sv > best_s || (sv == best_s && (best_e < 0 || (int32_t)e < best_e))) {
                    best_s = sv;
                    best_e = (int32_t)e;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
                int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (os > best_s || (os == best_s && oe >= 0 && (best_e < 0 || oe < best_e))) {
                    best_s = os;
                    best_e = oe;
                }
            }
            if (lane == 0u) {
                picked_id[k] = best_e;
                picked_w[k] = (best_e >= 0) ? s_p[best_e] : 0.0f;
                if (best_e >= 0) s_s[best_e] = -1e30f;
            }
            __syncwarp();
        }
        if (lane == 0u) {
            ds_router_finalize_topk(picked_id, picked_w, ids, ws, top_k, route_scale, router_top_p, router_min_k);
        }
        return;
    }

    if (lane != 0u) return;
    float picked_w[16];
    int32_t picked_id[16];
    for (uint32_t k = 0; k < top_k; ++k) {
        picked_id[k] = -1;
        picked_w[k] = 0.0f;
    }
    for (uint32_t k = 0; k < top_k; ++k) {
        int32_t best_e = -1;
        float best_s = -1e30f;
        float best_p = 0.0f;
        for (uint32_t e = 0; e < E; ++e) {
            bool used = false;
            for (uint32_t j = 0; j < k; ++j) {
                if (picked_id[j] == (int32_t)e) { used = true; break; }
            }
            if (used) continue;
            float x = lp[e];
            float sp = (x > 20.0f) ? x : log1pf(expf(x));
            float p = sqrtf(fmaxf(sp, 0.0f));
            float s = has_bias ? (p + bptr[e]) : p;
            if (s > best_s) {
                best_s = s;
                best_e = (int32_t)e;
                best_p = p;
            }
        }
        picked_id[k] = best_e;
        picked_w[k] = best_p;
    }
    ds_router_finalize_topk(picked_id, picked_w, ids, ws, top_k, route_scale, router_top_p, router_min_k);
}

__global__ void k_ds_swiglu(const float* gate, const float* up, float* out, uint32_t n, float clamp_val) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (clamp_val > 0.0f) {
        g = fminf(fmaxf(g, -clamp_val), clamp_val);
        u = fminf(fmaxf(u, -clamp_val), clamp_val);
    }
    out[i] = (g / (1.0f + expf(-g))) * u;
}

__global__ void k_ds_zero(float* dst, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

struct ArgmaxBuf {
    float* d_val = nullptr;
    int32_t* d_idx = nullptr;
};

struct ArgmaxScratch {
    static constexpr uint32_t kBlocks = 64u;
    static constexpr uint32_t kBatchedBlocks = 96u;
    static constexpr uint32_t kMaxBatch = 8u;
    std::mutex mu;
    std::unordered_map<cudaStream_t, ArgmaxBuf> per_stream;
    ArgmaxBuf get(cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = per_stream.find(stream);
        if (it != per_stream.end()) return it->second;
        ArgmaxBuf b;
        cudaMalloc(&b.d_val, kBatchedBlocks * kMaxBatch * sizeof(float));
        cudaMalloc(&b.d_idx, kBatchedBlocks * kMaxBatch * sizeof(int32_t));
        per_stream.emplace(stream, b);
        return b;
    }
};

ArgmaxScratch& argmax_scratch() {
    static ArgmaxScratch s;
    return s;
}

__global__ void k_ds_argmax_s1(const float* __restrict__ logits, float* __restrict__ out_val,
                               int32_t* __restrict__ out_idx, uint32_t vocab_size) {
    float bv = -INFINITY;
    int32_t bi = 0;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    if ((vocab_size & 3u) == 0u && (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u) {
        const float4* lp = reinterpret_cast<const float4*>(logits);
        uint32_t v4 = vocab_size >> 2;
        for (uint32_t i = tid; i < v4; i += stride) {
            float4 f = lp[i];
            int32_t base = (int32_t)(i << 2);
            if (f.x > bv) { bv = f.x; bi = base; }
            if (f.y > bv) { bv = f.y; bi = base + 1; }
            if (f.z > bv) { bv = f.z; bi = base + 2; }
            if (f.w > bv) { bv = f.w; bi = base + 3; }
        }
    } else {
        for (uint32_t i = tid; i < vocab_size; i += stride) {
            float v = logits[i];
            if (v > bv) { bv = v; bi = (int32_t)i; }
        }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[threadIdx.x] = bv;
    s_idx[threadIdx.x] = bi;
    __syncthreads();
    for (uint32_t st = blockDim.x >> 1; st > 0u; st >>= 1) {
        if (threadIdx.x < st) {
            float ov = s_val[threadIdx.x + st];
            int32_t oi = s_idx[threadIdx.x + st];
            if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_val[blockIdx.x] = s_val[0];
        out_idx[blockIdx.x] = s_idx[0];
    }
}

__global__ void k_ds_argmax_s2(const float* __restrict__ in_val, const int32_t* __restrict__ in_idx,
                               int32_t* __restrict__ out_tok, uint32_t n_blocks) {
    __shared__ float s_val[64];
    __shared__ int32_t s_idx[64];
    uint32_t t = threadIdx.x;
    s_val[t] = (t < n_blocks) ? in_val[t] : -INFINITY;
    s_idx[t] = (t < n_blocks) ? in_idx[t] : 0;
    __syncthreads();
    for (uint32_t st = 32u; st > 0u; st >>= 1) {
        if (t < st) {
            float ov = s_val[t + st];
            int32_t oi = s_idx[t + st];
            if (ov > s_val[t] || (ov == s_val[t] && oi < s_idx[t])) {
                s_val[t] = ov;
                s_idx[t] = oi;
            }
        }
        __syncthreads();
    }
    if (t == 0u) out_tok[0] = s_idx[0];
}

__global__ void k_ds_argmax_s2_val_idx(const float* __restrict__ in_val, const int32_t* __restrict__ in_idx,
                                       float* __restrict__ out_val, int32_t* __restrict__ out_idx,
                                       uint32_t n_blocks, uint32_t idx_offset) {
    __shared__ float s_val[64];
    __shared__ int32_t s_idx[64];
    uint32_t t = threadIdx.x;
    s_val[t] = (t < n_blocks) ? in_val[t] : -INFINITY;
    s_idx[t] = (t < n_blocks) ? in_idx[t] : 0;
    __syncthreads();
    for (uint32_t st = 32u; st > 0u; st >>= 1) {
        if (t < st) {
            float ov = s_val[t + st];
            int32_t oi = s_idx[t + st];
            if (ov > s_val[t] || (ov == s_val[t] && oi < s_idx[t])) {
                s_val[t] = ov;
                s_idx[t] = oi;
            }
        }
        __syncthreads();
    }
    if (t == 0u) {
        out_val[0] = s_val[0];
        out_idx[0] = s_idx[0] + (int32_t)idx_offset;
    }
}

void validate_quant_type(GgmlType type) {
    switch (type) {
        case GgmlType::F32:
        case GgmlType::BF16:
        case GgmlType::Q8_0:
        case GgmlType::IQ4_NL:
        case GgmlType::MXFP4:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q2_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ1_S:
            return;
        default:
            throw std::runtime_error("Unsupported CUDA GGUF quant type: " + std::to_string((uint32_t)type));
    }
}

cublasHandle_t gguf_cublas_handle() {
    static cublasHandle_t h = nullptr;
    if (!h) {
        cublasCreate(&h);
        cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH);
    }
    return h;
}

struct Bf16GemmScratch {
    static constexpr size_t kSmallCap = 32ull * 32768ull;
    uint16_t* d_small = nullptr;
    uint16_t* d_large = nullptr;
    size_t large_cap = 0;
    uint16_t* ensure(size_t need) {
        if (need <= kSmallCap) {
            if (!d_small) cudaMalloc(&d_small, kSmallCap * sizeof(uint16_t));
            return d_small;
        }
        if (need > large_cap) {
            if (d_large) cudaFree(d_large);
            cudaMalloc(&d_large, need * sizeof(uint16_t));
            large_cap = need;
        }
        return d_large;
    }
};

Bf16GemmScratch& bf16_gemm_scratch() {
    static Bf16GemmScratch s;
    return s;
}

}

void launch_gemv(GgmlType type, const float* x, const uint8_t* w, float* y,
                 uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    validate_quant_type(type);
    ensure_iq_tables_uploaded();
    if (type == GgmlType::F32 && M >= 4u) {
        cublasHandle_t h = gguf_cublas_handle();
        cublasSetStream(h, stream);
        float alpha = 1.0f, beta = 0.0f;
        cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K,
                    &alpha, reinterpret_cast<const float*>(w), (int)K, x, (int)K, &beta, y, (int)N);
        return;
    }
    if (type == GgmlType::F32 && (K & 3u) == 0u &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)) {
        if (N <= 64u) {
            k_gguf_gemv_f32_wide<<<dim3(N, M, 1), 256, 0, stream>>>(x, reinterpret_cast<const float*>(w), y, M, N, K);
            return;
        }
        k_gguf_gemv_f32_2r<<<dim3((N + 7u) / 8u, M, 1), 128, 0, stream>>>(x, reinterpret_cast<const float*>(w), y, M, N, K);
        return;
    }
    if (type == GgmlType::Q6_K && (K & 255u) == 0u) {
        if (M >= 2u) {
            k_gguf_gemv_q6_k_multi<<<dim3((N + 3u) / 4u, (M + 5u) / 6u, 1), 128, 0, stream>>>(x, w, y, M, N, K);
            return;
        }
        k_gguf_gemv_q6_k_2r<<<dim3((N + 7u) / 8u, M, 1), 128, 0, stream>>>(x, w, y, M, N, K);
        return;
    }
    if (type == GgmlType::Q5_K && (K & 255u) == 0u) {
        k_gguf_gemv_q5_k_2r<<<dim3((N + 7u) / 8u, M, 1), 128, 0, stream>>>(x, w, y, M, N, K);
        return;
    }
    if (type == GgmlType::BF16) {
        if (M >= 2u && M <= 12u && N > 64u && (K & 7u) == 0u &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)) {
            uint32_t grid = (N + 1u) / 2u;
            switch (M) {
                case 2u: k_gguf_gemv_bf16_multi<2u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 3u: k_gguf_gemv_bf16_multi<3u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 4u: k_gguf_gemv_bf16_multi<4u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 5u: k_gguf_gemv_bf16_multi<5u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 6u: k_gguf_gemv_bf16_multi<6u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 7u: k_gguf_gemv_bf16_multi<7u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 8u: k_gguf_gemv_bf16_multi<8u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 9u: k_gguf_gemv_bf16_multi<9u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 10u: k_gguf_gemv_bf16_multi<10u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 11u: k_gguf_gemv_bf16_multi<11u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
                case 12u: k_gguf_gemv_bf16_multi<12u><<<grid, 128, 0, stream>>>(x, w, y, N, K); break;
            }
            return;
        }
        if (M >= 16u || (M >= 4u && N > 64u)) {
            size_t elems = (size_t)M * (size_t)K;
            uint16_t* d_x = bf16_gemm_scratch().ensure(elems);
            launch_f32_to_bf16(x, d_x, elems, stream);
            cublasHandle_t h = gguf_cublas_handle();
            cublasSetStream(h, stream);
            float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K,
                         &alpha, w, CUDA_R_16BF, (int)K,
                         d_x, CUDA_R_16BF, (int)K,
                         &beta, y, CUDA_R_32F, (int)N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            return;
        }
        if (N <= 64u && (K & 7u) == 0u &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)) {
            k_gguf_gemv_bf16_wide<<<dim3(N, M, 1), 256, 0, stream>>>(x, w, y, M, N, K);
            return;
        }
        k_gguf_gemv_bf16_2r<<<dim3((N + 7u) / 8u, M, 1), 128, 0, stream>>>(x, w, y, M, N, K);
        return;
    }
    k_gguf_gemv<<<dim3((N + 3u) / 4u, M, 1), 128, 0, stream>>>(type, x, w, y, M, N, K);
}

void launch_gemv_xbf16(GgmlType type, const uint16_t* x, const uint8_t* w, float* y,
                       uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    validate_quant_type(type);
    ensure_iq_tables_uploaded();
    if (type == GgmlType::BF16) {
        if (M >= 16u || (M >= 4u && N > 64u)) {
            cublasHandle_t h = gguf_cublas_handle();
            cublasSetStream(h, stream);
            float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K,
                         &alpha, w, CUDA_R_16BF, (int)K,
                         x, CUDA_R_16BF, (int)K,
                         &beta, y, CUDA_R_32F, (int)N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            return;
        }
        if (N <= 64u && (K & 7u) == 0u &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)) {
            if (M >= 1u && M <= 8u && K >= 1024u) {
                uint32_t sk = (N <= 24u) ? 8u : ((N <= 48u) ? 4u : 2u);
                cudaMemsetAsync(y, 0, (size_t)M * (size_t)N * sizeof(float), stream);
                switch (M) {
                    case 1u: k_gguf_gemv_bf16_xbf16_wide_sk<1u><<<dim3(N, sk, 1), 256, 0, stream>>>(x, w, y, N, K, sk); break;
                    case 2u: k_gguf_gemv_bf16_xbf16_wide_sk<2u><<<dim3(N, sk, 1), 256, 0, stream>>>(x, w, y, N, K, sk); break;
                    case 3u: k_gguf_gemv_bf16_xbf16_wide_sk<3u><<<dim3(N, sk, 1), 256, 0, stream>>>(x, w, y, N, K, sk); break;
                    case 4u: k_gguf_gemv_bf16_xbf16_wide_sk<4u><<<dim3(N, sk, 1), 256, 0, stream>>>(x, w, y, N, K, sk); break;
                    case 5u: k_gguf_gemv_bf16_xbf16_wide_sk<5u><<<dim3(N, sk, 1), 256, 0, stream>>>(x, w, y, N, K, sk); break;
                    case 6u: k_gguf_gemv_bf16_xbf16_wide_sk<6u><<<dim3(N, sk, 1), 256, 0, stream>>>(x, w, y, N, K, sk); break;
                    case 7u: k_gguf_gemv_bf16_xbf16_wide_sk<7u><<<dim3(N, sk, 1), 256, 0, stream>>>(x, w, y, N, K, sk); break;
                    case 8u: k_gguf_gemv_bf16_xbf16_wide_sk<8u><<<dim3(N, sk, 1), 256, 0, stream>>>(x, w, y, N, K, sk); break;
                    default: break;
                }
                return;
            }
            k_gguf_gemv_bf16_xbf16_wide<<<dim3(N, M, 1), 256, 0, stream>>>(x, w, y, M, N, K);
            return;
        }
        k_gguf_gemv_bf16_xbf16_2r<<<dim3((N + 7u) / 8u, M, 1), 128, 0, stream>>>(x, w, y, M, N, K);
        return;
    }
    size_t elems = (size_t)M * (size_t)K;
    float* d_xf = reinterpret_cast<float*>(bf16_gemm_scratch().ensure(elems * 2u));
    launch_bf16_to_f32(x, d_xf, elems, stream);
    launch_gemv(type, d_xf, w, y, M, N, K, stream);
}

void launch_gemv_gate_up_swiglu(GgmlType type, const float* x, const uint8_t* wg, const uint8_t* wu,
                                float* y, uint32_t M, uint32_t N, uint32_t K,
                                float clamp_val, cudaStream_t stream) {
    validate_quant_type(type);
    ensure_iq_tables_uploaded();
    if (type == GgmlType::Q6_K && (K & 255u) == 0u) {
        k_gguf_gemv_gate_up_swiglu_q6_k<<<dim3((N + 3u) / 4u, M, 1), 128, 0, stream>>>(x, wg, wu, y, M, N, K, clamp_val);
        return;
    }
    k_gguf_gemv_gate_up_swiglu<<<dim3((N + 3u) / 4u, M, 1), 128, 0, stream>>>(type, x, wg, wu, y, M, N, K, clamp_val);
}

void launch_grouped_gemv(GgmlType type, const float* x, const uint8_t* w, float* y,
                         uint32_t T, uint32_t G, uint32_t N, uint32_t K,
                         uint32_t group_stride_bytes, cudaStream_t stream) {
    validate_quant_type(type);
    ensure_iq_tables_uploaded();
    if (type == GgmlType::Q6_K && (K & 255u) == 0u) {
        if (T >= 2u) {
            k_gguf_grouped_gemv_q6_k_multi<<<dim3((N + 3u) / 4u, ((T + 5u) / 6u) * G, 1), 128, 0, stream>>>(
                x, w, y, T, G, N, K, group_stride_bytes);
            return;
        }
        k_gguf_grouped_gemv_q6_k_2r<<<dim3((N + 7u) / 8u, T * G, 1), 128, 0, stream>>>(x, w, y, T, G, N, K, group_stride_bytes);
        return;
    }
    k_gguf_grouped_gemv<<<dim3((N + 3u) / 4u, T * G, 1), 128, 0, stream>>>(type, x, w, y, T, G, N, K, group_stride_bytes);
}

void launch_moe_indexed(GgmlType type, const float* x, const uint8_t* w,
                        const int32_t* topk_ids, float* y,
                        uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                        uint32_t expert_stride_bytes, cudaStream_t stream,
                        uint32_t e_start, uint32_t e_count) {
    validate_quant_type(type);
    ensure_iq_tables_uploaded();
    k_gguf_moe_indexed<<<dim3((N + 3u) / 4u, T * top_k, 1), 128, 0, stream>>>(
        type, x, w, topk_ids, y, T, N, K, top_k, expert_stride_bytes, e_start, e_count);
}

void launch_moe_down_accum(GgmlType type, const float* x, const uint8_t* w,
                           const int32_t* topk_ids, const float* topk_w, float* y,
                           uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                           uint32_t expert_stride_bytes, cudaStream_t stream,
                           uint32_t e_start, uint32_t e_count) {
    validate_quant_type(type);
    ensure_iq_tables_uploaded();
    if (type == GgmlType::IQ1_S && (K & 255u) == 0u) {
        k_gguf_moe_down_accum_iq1_s<<<dim3((N + 7u) / 8u, T, 1), 128, 0, stream>>>(
            x, w, topk_ids, topk_w, y, T, N, K, top_k, expert_stride_bytes, e_start, e_count);
        return;
    }
    if (type == GgmlType::IQ2_XXS && (K & 255u) == 0u) {
        k_gguf_moe_down_accum_iq2_xxs<<<dim3((N + 7u) / 8u, T, 1), 128, 0, stream>>>(
            x, w, topk_ids, topk_w, y, T, N, K, top_k, expert_stride_bytes, e_start, e_count);
        return;
    }
    k_gguf_moe_down_accum<<<dim3((N + 3u) / 4u, T, 1), 128, 0, stream>>>(
        type, x, w, topk_ids, topk_w, y, T, N, K, top_k, expert_stride_bytes, e_start, e_count);
}

void launch_moe_gate_up_swiglu(GgmlType type, const float* x, const uint8_t* wg,
                               const uint8_t* wu, const int32_t* topk_ids, float* y,
                               uint32_t T, uint32_t N, uint32_t K, uint32_t top_k,
                               uint32_t expert_stride_bytes, float clamp_val, cudaStream_t stream,
                               uint32_t e_start, uint32_t e_count) {
    validate_quant_type(type);
    ensure_iq_tables_uploaded();
    if (type == GgmlType::IQ1_S && (K & 255u) == 0u) {
        k_gguf_moe_gate_up_swiglu_iq1_s<<<dim3((N + 7u) / 8u, T * top_k, 1), 128, 0, stream>>>(
            x, wg, wu, topk_ids, y, T, N, K, top_k, expert_stride_bytes, clamp_val, e_start, e_count);
        return;
    }
    if (type == GgmlType::IQ2_XXS && (K & 255u) == 0u) {
        k_gguf_moe_gate_up_swiglu_iq2_xxs<<<dim3((N + 7u) / 8u, T * top_k, 1), 128, 0, stream>>>(
            x, wg, wu, topk_ids, y, T, N, K, top_k, expert_stride_bytes, clamp_val, e_start, e_count);
        return;
    }
    k_gguf_moe_gate_up_swiglu<<<dim3((N + 3u) / 4u, T * top_k, 1), 128, 0, stream>>>(
        type, x, wg, wu, topk_ids, y, T, N, K, top_k, expert_stride_bytes, clamp_val, e_start, e_count);
}

void launch_mhc_expand(const float* x, float* streams, uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream) {
    k_ds_mhc_expand<<<dim3((D + 255u) / 256u, T, 1), 256, 0, stream>>>(x, streams, T, D, hc);
}

void launch_mhc_expand(const float* x, uint16_t* streams, uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream) {
    uint32_t n_work = ((D & 3u) == 0u) ? (D >> 2) : D;
    k_ds_mhc_expand_bf16<<<dim3((n_work + 255u) / 256u, T, 1), 256, 0, stream>>>(x, streams, T, D, hc);
}

void launch_bf16_stream0_to_f32(const uint16_t* streams, float* out_hidden, uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream) {
    k_ds_bf16_stream0_to_f32<<<dim3((D + 255u) / 256u, T, 1), 256, 0, stream>>>(streams, out_hidden, T, D, hc);
}

void launch_rmsnorm(const float* x, const float* w, float* y, uint32_t T, uint32_t D, float eps, cudaStream_t stream) {
    uint32_t tpb = (D >= 1024u) ? 256u : 32u;
    k_ds_rmsnorm<<<T, tpb, 0, stream>>>(x, w, y, T, D, eps);
}

void launch_rmsnorm_unweighted(const float* x, float* y, uint32_t T, uint32_t D, float eps, cudaStream_t stream) {
    uint32_t tpb = (D >= 1024u) ? 256u : 32u;
    k_ds_rmsnorm<<<T, tpb, 0, stream>>>(x, nullptr, y, T, D, eps);
}

void launch_rmsnorm_inv(const float* x, float* inv_out, uint32_t T, uint32_t D, float eps, cudaStream_t stream) {
    if (T == 0u || D == 0u) return;
    uint32_t tpb = (D >= 4096u) ? 512u : ((D >= 1024u) ? 256u : 32u);
    k_ds_rmsnorm_inv<<<T, tpb, 0, stream>>>(x, inv_out, T, D, eps);
}

void launch_rmsnorm_inv(const uint16_t* x, float* inv_out, uint32_t T, uint32_t D, float eps, cudaStream_t stream) {
    if (T == 0u || D == 0u) return;
    uint32_t tpb = (D >= 4096u) ? 512u : ((D >= 1024u) ? 256u : 32u);
    k_ds_rmsnorm_inv_bf16<<<T, tpb, 0, stream>>>(x, inv_out, T, D, eps);
}

void launch_hc_mixes(const float* raw, const float* scale, const float* base,
                     float* out_pre, float* out_post, float* out_comb,
                     uint32_t T, uint32_t hc, uint32_t sinkhorn_iters, float eps, cudaStream_t stream,
                     const float* inv_rms) {
    k_ds_hc_mixes<<<T, 32, 0, stream>>>(raw, scale, base, out_pre, out_post, out_comb, T, hc, sinkhorn_iters, eps, inv_rms);
}

void launch_hc_pre(const float* streams, const float* pre_w, float* out_hidden,
                   uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream) {
    if (T == 0u || D == 0u) return;
    bool vec4 = (hc == 4u && (D & 3u) == 0u &&
                 ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(out_hidden) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(pre_w) & 15u) == 0u));
    uint64_t total = (uint64_t)T * (vec4 ? (D >> 2) : D);
    k_ds_hc_pre<<<(uint32_t)((total + 255ull) / 256ull), 256, 0, stream>>>(streams, pre_w, out_hidden, T, D, hc);
}

void launch_hc_pre(const uint16_t* streams, const float* pre_w, float* out_hidden,
                   uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream) {
    if (T == 0u || D == 0u) return;
    bool vec8 = (hc == 4u && (D & 7u) == 0u &&
                 ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(out_hidden) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(pre_w) & 15u) == 0u));
    uint64_t total = (uint64_t)T * (vec8 ? (D >> 3) : D);
    k_ds_hc_pre_bf16<<<(uint32_t)((total + 255ull) / 256ull), 256, 0, stream>>>(streams, pre_w, out_hidden, T, D, hc);
}

void launch_hc_post(const float* sub, const float* residual, const float* post_w,
                    const float* comb_w, float* out_streams,
                    uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream) {
    if (T == 0u || D == 0u) return;
    bool vec4 = (hc == 4u && (D & 3u) == 0u &&
                 ((reinterpret_cast<uintptr_t>(sub) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(out_streams) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(comb_w) & 15u) == 0u));
    uint64_t total = (uint64_t)T * (vec4 ? (D >> 2) : D);
    k_ds_hc_post<<<(uint32_t)((total + 255ull) / 256ull), 256, 0, stream>>>(sub, residual, post_w, comb_w, out_streams, T, D, hc);
}

void launch_hc_post(const float* sub, const uint16_t* residual, const float* post_w,
                    const float* comb_w, uint16_t* out_streams,
                    uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream) {
    if (T == 0u || D == 0u) return;
    bool vec8 = (hc == 4u && (D & 7u) == 0u &&
                 ((reinterpret_cast<uintptr_t>(sub) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(out_streams) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(comb_w) & 15u) == 0u));
    uint64_t total = (uint64_t)T * (vec8 ? (D >> 3) : D);
    k_ds_hc_post_bf16<float><<<(uint32_t)((total + 255ull) / 256ull), 256, 0, stream>>>(sub, residual, post_w, comb_w, out_streams, T, D, hc);
}

void launch_hc_post(const uint16_t* sub_bf16, const uint16_t* residual, const float* post_w,
                    const float* comb_w, uint16_t* out_streams,
                    uint32_t T, uint32_t D, uint32_t hc, cudaStream_t stream,
                    const uint16_t* sub_peer_bf16) {
    if (T == 0u || D == 0u) return;
    bool vec8 = (hc == 4u && (D & 7u) == 0u &&
                 ((reinterpret_cast<uintptr_t>(sub_bf16) & 15u) == 0u) &&
                 (sub_peer_bf16 == nullptr || ((reinterpret_cast<uintptr_t>(sub_peer_bf16) & 15u) == 0u)) &&
                 ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(out_streams) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(comb_w) & 15u) == 0u));
    uint64_t total = (uint64_t)T * (vec8 ? (D >> 3) : D);
    if (sub_peer_bf16 != nullptr) {
        k_ds_hc_post_bf16<uint16_t, true><<<(uint32_t)((total + 255ull) / 256ull), 256, 0, stream>>>(
            sub_bf16, residual, post_w, comb_w, out_streams, T, D, hc, sub_peer_bf16);
    } else {
        k_ds_hc_post_bf16<uint16_t, false><<<(uint32_t)((total + 255ull) / 256ull), 256, 0, stream>>>(
            sub_bf16, residual, post_w, comb_w, out_streams, T, D, hc);
    }
}

void launch_hc_post_rmsnorm_inv_bf16(const float* sub, const uint16_t* residual,
                                     const float* post_w, const float* comb_w,
                                     uint16_t* out_streams, float* inv_out,
                                     uint32_t T, uint32_t D, uint32_t hc, float eps,
                                     cudaStream_t stream) {
    if (T == 0u || D == 0u || hc == 0u) return;
    k_ds_hc_post_rmsnorm_inv_bf16<float><<<T, 256, 0, stream>>>(
        sub, residual, post_w, comb_w, out_streams, inv_out, T, D, hc, eps);
}

static __device__ __forceinline__ void hc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// Fused hc_post + rmsnorm_inv + (out_streams @ hc_fn^T) for hc=4, fn_rows=24, D%64==0, BF16.
// Eliminates re-reading the 4*D BF16 stream tensor from HBM for the next sublayer's hc_fn GEMM.
template <typename SubT, bool HAS_PEER = false>
__global__ __launch_bounds__(128, 4) void k_ds_hc_post_rmsnorm_inv_hc_fn_bf16(
    const SubT* __restrict__ sub,
    const uint16_t* residual,
    const float* __restrict__ post_w,
    const float* __restrict__ comb_w,
    const uint16_t* __restrict__ hc_fn_bf16,
    uint16_t* out_streams,
    float* __restrict__ inv_out,
    float* __restrict__ hc_raw_out,
    uint32_t T, uint32_t D, float eps,
    const uint16_t* __restrict__ sub_peer = nullptr) {
    uint32_t t0 = blockIdx.x * 16u;
    uint32_t tid = threadIdx.x;
    uint32_t kw = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t gid = lane >> 2;
    uint32_t t4 = lane & 3u;

    __shared__ float s_hp[16][4];
    __shared__ float s_hc[16][16];
    __shared__ uint16_t s_sb[2][16][64];
    __shared__ uint16_t s_fn[2][24][64];

    if (tid < 64u) {
        uint32_t m = tid >> 2, s = tid & 3u;
        s_hp[m][s] = (t0 + m < T) ? post_w[(size_t)(t0 + m) * 4u + s] : 0.0f;
    }
    #pragma unroll
    for (uint32_t i = tid; i < 256u; i += 128u) {
        uint32_t m = i >> 4, c = i & 15u;
        s_hc[m][c] = (t0 + m < T) ? comb_w[(size_t)(t0 + m) * 16u + c] : 0.0f;
    }
    __syncthreads();

    uint32_t m_c = tid >> 3;
    uint32_t c_c = (tid & 7u) * 8u;
    uint32_t row_c = t0 + m_c;
    bool valid_c = (row_c < T);

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float sq_c = 0.0f;

    uint32_t col_lo = kw * 16u + t4 * 2u;
    uint32_t col_hi = col_lo + 8u;

    size_t K4 = (size_t)4u * D;
    for (uint32_t d_blk = 0u; d_blk < D; d_blk += 64u) {
        float sv[8];
        float rf[4][8];
        if (valid_c) {
            if constexpr (sizeof(SubT) == 4) {
                const float4* sp = reinterpret_cast<const float4*>(sub + (size_t)row_c * D + d_blk + c_c);
                float4 s0 = sp[0], s1 = sp[1];
                sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w;
                sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
            } else {
                uint4 u = __ldg(reinterpret_cast<const uint4*>(sub + (size_t)row_c * D + d_blk + c_c));
                sv[0] = __uint_as_float((u.x & 0xFFFFu) << 16);
                sv[1] = __uint_as_float(u.x & 0xFFFF0000u);
                sv[2] = __uint_as_float((u.y & 0xFFFFu) << 16);
                sv[3] = __uint_as_float(u.y & 0xFFFF0000u);
                sv[4] = __uint_as_float((u.z & 0xFFFFu) << 16);
                sv[5] = __uint_as_float(u.z & 0xFFFF0000u);
                sv[6] = __uint_as_float((u.w & 0xFFFFu) << 16);
                sv[7] = __uint_as_float(u.w & 0xFFFF0000u);
                if constexpr (HAS_PEER) {
                    uint4 up = ld_global_cv_u4(reinterpret_cast<const uint4*>(sub_peer + (size_t)row_c * D + d_blk + c_c));
                    sv[0] += __uint_as_float((up.x & 0xFFFFu) << 16);
                    sv[1] += __uint_as_float(up.x & 0xFFFF0000u);
                    sv[2] += __uint_as_float((up.y & 0xFFFFu) << 16);
                    sv[3] += __uint_as_float(up.y & 0xFFFF0000u);
                    sv[4] += __uint_as_float((up.z & 0xFFFFu) << 16);
                    sv[5] += __uint_as_float(up.z & 0xFFFF0000u);
                    sv[6] += __uint_as_float((up.w & 0xFFFFu) << 16);
                    sv[7] += __uint_as_float(up.w & 0xFFFF0000u);
                }
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint4 u = __ldg(reinterpret_cast<const uint4*>(residual + ((size_t)row_c * 4u + (size_t)s) * D + d_blk + c_c));
                rf[s][0] = __uint_as_float((u.x & 0xFFFFu) << 16);
                rf[s][1] = __uint_as_float(u.x & 0xFFFF0000u);
                rf[s][2] = __uint_as_float((u.y & 0xFFFFu) << 16);
                rf[s][3] = __uint_as_float(u.y & 0xFFFF0000u);
                rf[s][4] = __uint_as_float((u.z & 0xFFFFu) << 16);
                rf[s][5] = __uint_as_float(u.z & 0xFFFF0000u);
                rf[s][6] = __uint_as_float((u.w & 0xFFFFu) << 16);
                rf[s][7] = __uint_as_float(u.w & 0xFFFF0000u);
            }
        }

        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint32_t buf = s & 1u;
            if (valid_c) {
                float p = s_hp[m_c][s];
                float cw0 = s_hc[m_c][0u * 4u + s];
                float cw1 = s_hc[m_c][1u * 4u + s];
                float cw2 = s_hc[m_c][2u * 4u + s];
                float cw3 = s_hc[m_c][3u * 4u + s];
                uint4 uo;
                uint32_t* po = reinterpret_cast<uint32_t*>(&uo);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float v0 = fmaf(cw3, rf[3][2 * k], fmaf(cw2, rf[2][2 * k], fmaf(cw1, rf[1][2 * k], fmaf(cw0, rf[0][2 * k], p * sv[2 * k]))));
                    float v1 = fmaf(cw3, rf[3][2 * k + 1], fmaf(cw2, rf[2][2 * k + 1], fmaf(cw1, rf[1][2 * k + 1], fmaf(cw0, rf[0][2 * k + 1], p * sv[2 * k + 1]))));
                    uint32_t pk = pack_bf16_2(v0, v1);
                    po[k] = pk;
                    float f0 = __uint_as_float((pk & 0xFFFFu) << 16);
                    float f1 = __uint_as_float(pk & 0xFFFF0000u);
                    sq_c = fmaf(f0, f0, fmaf(f1, f1, sq_c));
                }
                *reinterpret_cast<uint4*>(out_streams + ((size_t)row_c * 4u + s) * D + d_blk + c_c) = uo;
                *reinterpret_cast<uint4*>(&s_sb[buf][m_c][c_c]) = uo;
            } else {
                *reinterpret_cast<uint4*>(&s_sb[buf][m_c][c_c]) = make_uint4(0, 0, 0, 0);
            }
            #pragma unroll
            for (uint32_t i = tid; i < 192u; i += 128u) {
                uint32_t fn_r0 = i >> 3;
                uint32_t fn_c = (i & 7u) * 8u;
                *reinterpret_cast<uint4*>(&s_fn[buf][fn_r0][fn_c]) =
                    __ldg(reinterpret_cast<const uint4*>(hc_fn_bf16 + (size_t)fn_r0 * K4 + (size_t)s * D + d_blk + fn_c));
            }
            __syncthreads();

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_sb[buf][gid][col_lo]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_sb[buf][gid + 8u][col_lo]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_sb[buf][gid][col_hi]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_sb[buf][gid + 8u][col_hi]);

            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_fn[buf][gid + 0u][col_lo]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_fn[buf][gid + 0u][col_hi]);
            hc_mma_m16n8k16_bf16(c00, c01, c02, c03, a0, a1, a2, a3, b0, b1);

            b0 = *reinterpret_cast<const uint32_t*>(&s_fn[buf][gid + 8u][col_lo]);
            b1 = *reinterpret_cast<const uint32_t*>(&s_fn[buf][gid + 8u][col_hi]);
            hc_mma_m16n8k16_bf16(c10, c11, c12, c13, a0, a1, a2, a3, b0, b1);

            b0 = *reinterpret_cast<const uint32_t*>(&s_fn[buf][gid + 16u][col_lo]);
            b1 = *reinterpret_cast<const uint32_t*>(&s_fn[buf][gid + 16u][col_hi]);
            hc_mma_m16n8k16_bf16(c20, c21, c22, c23, a0, a1, a2, a3, b0, b1);
        }
    }

    sq_c += __shfl_xor_sync(0xffffffffu, sq_c, 1);
    sq_c += __shfl_xor_sync(0xffffffffu, sq_c, 2);
    sq_c += __shfl_xor_sync(0xffffffffu, sq_c, 4);
    if ((tid & 7u) == 0u && valid_c) {
        inv_out[row_c] = rsqrtf(sq_c / (float)(4u * D) + eps);
    }

    __shared__ float s_out[4][16][24];
    s_out[kw][gid][t4 * 2u]           = c00; s_out[kw][gid][t4 * 2u + 1u]           = c01;
    s_out[kw][gid + 8u][t4 * 2u]      = c02; s_out[kw][gid + 8u][t4 * 2u + 1u]      = c03;
    s_out[kw][gid][8u + t4 * 2u]      = c10; s_out[kw][gid][8u + t4 * 2u + 1u]      = c11;
    s_out[kw][gid + 8u][8u + t4 * 2u] = c12; s_out[kw][gid + 8u][8u + t4 * 2u + 1u] = c13;
    s_out[kw][gid][16u + t4 * 2u]     = c20; s_out[kw][gid][16u + t4 * 2u + 1u]     = c21;
    s_out[kw][gid + 8u][16u + t4 * 2u]= c22; s_out[kw][gid + 8u][16u + t4 * 2u + 1u]= c23;
    __syncthreads();

    #pragma unroll
    for (uint32_t i = tid; i < 16u * 24u; i += 128u) {
        uint32_t m = i / 24u, n = i % 24u;
        if (t0 + m < T) {
            hc_raw_out[(size_t)(t0 + m) * 24u + n] =
                s_out[0][m][n] + s_out[1][m][n] + s_out[2][m][n] + s_out[3][m][n];
        }
    }
}

void launch_hc_post_rmsnorm_inv_bf16(const uint16_t* sub_bf16, const uint16_t* residual,
                                     const float* post_w, const float* comb_w,
                                     uint16_t* out_streams, float* inv_out,
                                     uint32_t T, uint32_t D, uint32_t hc, float eps,
                                     cudaStream_t stream,
                                     const uint16_t* sub_peer_bf16) {
    if (T == 0u || D == 0u || hc == 0u) return;
    if (sub_peer_bf16 != nullptr) {
        k_ds_hc_post_rmsnorm_inv_bf16<uint16_t, true><<<T, 256, 0, stream>>>(
            sub_bf16, residual, post_w, comb_w, out_streams, inv_out, T, D, hc, eps, sub_peer_bf16);
    } else {
        k_ds_hc_post_rmsnorm_inv_bf16<uint16_t, false><<<T, 256, 0, stream>>>(
            sub_bf16, residual, post_w, comb_w, out_streams, inv_out, T, D, hc, eps);
    }
}

void launch_hc_post_rmsnorm_inv_hc_fn_bf16(const float* sub, const uint16_t* residual,
                                           const float* post_w, const float* comb_w,
                                           const uint16_t* hc_fn_bf16,
                                           uint16_t* out_streams, float* inv_out, float* hc_raw_out,
                                           uint32_t T, uint32_t D, float eps, cudaStream_t stream) {
    if (T == 0u || D == 0u) return;
    if ((D & 63u) != 0u) {
        throw std::runtime_error("launch_hc_post_rmsnorm_inv_hc_fn_bf16 requires D divisible by 64");
    }
    k_ds_hc_post_rmsnorm_inv_hc_fn_bf16<float, false><<<(T + 15u) / 16u, 128, 0, stream>>>(
        sub, residual, post_w, comb_w, hc_fn_bf16, out_streams, inv_out, hc_raw_out, T, D, eps);
}

void launch_hc_post_rmsnorm_inv_hc_fn_bf16(const uint16_t* sub_bf16, const uint16_t* residual,
                                           const float* post_w, const float* comb_w,
                                           const uint16_t* hc_fn_bf16,
                                           uint16_t* out_streams, float* inv_out, float* hc_raw_out,
                                           uint32_t T, uint32_t D, float eps, cudaStream_t stream,
                                           const uint16_t* sub_peer_bf16) {
    if (T == 0u || D == 0u) return;
    if ((D & 63u) != 0u) {
        throw std::runtime_error("launch_hc_post_rmsnorm_inv_hc_fn_bf16 requires D divisible by 64");
    }
    if (sub_peer_bf16 != nullptr) {
        k_ds_hc_post_rmsnorm_inv_hc_fn_bf16<uint16_t, true><<<(T + 15u) / 16u, 128, 0, stream>>>(
            sub_bf16, residual, post_w, comb_w, hc_fn_bf16, out_streams, inv_out, hc_raw_out, T, D, eps, sub_peer_bf16);
    } else {
        k_ds_hc_post_rmsnorm_inv_hc_fn_bf16<uint16_t, false><<<(T + 15u) / 16u, 128, 0, stream>>>(
            sub_bf16, residual, post_w, comb_w, hc_fn_bf16, out_streams, inv_out, hc_raw_out, T, D, eps);
    }
}

void launch_engram_apply(float* streams, const float* ekv, const float* gate,
                         uint32_t T, uint32_t D, uint32_t hc, float eps, cudaStream_t stream) {
    k_ds_engram_apply<<<dim3(hc, T, 1), 32, 0, stream>>>(streams, ekv, gate, T, D, hc, eps);
}

void launch_engram_apply(uint16_t* streams, const float* ekv, const float* gate,
                         uint32_t T, uint32_t D, uint32_t hc, float eps, cudaStream_t stream) {
    uint32_t tpb = (T >= 32u && D >= 512u) ? 256u : 64u;
    k_ds_engram_apply_bf16<<<dim3(hc, T, 1), tpb, 0, stream>>>(streams, ekv, gate, T, D, hc, eps);
}

void launch_rope_partial(float* x, uint32_t T, uint32_t start_pos, uint32_t pos_stride,
                         uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                         uint32_t n_rot, uint32_t inverse, float freq_base, cudaStream_t stream) {
    uint32_t pairs = n_rot >> 1;
    if (pairs == 0u) return;
    uint32_t tpb = pairs < 32u ? pairs : 32u;
    k_ds_rope_partial<<<dim3((pairs + tpb - 1u) / tpb, n_heads, T), tpb, 0, stream>>>(
        x, T, start_pos, pos_stride, n_heads, head_dim, n_nope, n_rot, inverse, freq_base);
}

void launch_comp_group_reduce(const float* raw_kv, const float* raw_score, const float* norm_w,
                              float* comp_kv, uint32_t n_blocks, uint32_t ratio,
                              uint32_t head_dim, float eps, cudaStream_t stream,
                              uint32_t start_raw_pos, uint32_t raw_cap) {
    if (n_blocks == 0u) return;
    k_ds_comp_group_reduce<<<n_blocks, 32, 0, stream>>>(
        raw_kv, raw_score, norm_w, comp_kv, n_blocks, ratio, head_dim, eps, start_raw_pos, raw_cap);
}

__device__ __forceinline__ void mqa_mma_m16n8k16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
    if (isnan(v)) v = -1e30f;
    if (v == 0.0f) v = 0.0f; // canonicalize -0.0f to +0.0f for tie parity
    uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

static constexpr uint32_t kDsIndexerMultiCtaMinComp = 4096u;

static inline uint32_t ds_indexer_num_splits(uint32_t T, uint32_t max_comp = 0u) {
    return plan_csa2_indexer_decode_splits(T, max_comp).score_splits;
}

__device__ __forceinline__ void ds_idx_cp_async_16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(addr), "l"(src_gmem) : "memory");
#else
    *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void ds_indexer_dpos_resolve_elig(
    const int32_t* __restrict__ d_pos_slot, uint32_t T, uint32_t t, uint32_t ratio,
    const int32_t* __restrict__ d_tree_pos, const uint8_t* __restrict__ d_tree_mask,
    int32_t* s_tree_blks, uint32_t& out_slot, uint32_t& out_n_elig,
    uint32_t& out_prefix_blks, const int32_t*& out_tree_blks) {
    uint32_t start_pos = (uint32_t)d_pos_slot[0];
    out_slot = (uint32_t)d_pos_slot[1];
    uint32_t q_pos = (d_tree_pos != nullptr) ? (uint32_t)d_tree_pos[t] : (start_pos + t);
    out_prefix_blks = start_pos / ratio;
    out_n_elig = 0u;
    out_tree_blks = nullptr;
    if (d_tree_pos != nullptr && d_tree_mask != nullptr && (uint32_t)d_pos_slot[2] + 1u < T) {
        uint32_t k_main = (uint32_t)d_pos_slot[2];
        uint32_t mask = (uint32_t)d_tree_mask[t];
        uint32_t n_tb = 0u;
        for (uint32_t j = 0u; j < T && j < 8u; ++j) {
            if (!((mask >> j) & 1u)) continue;
            uint32_t jp = (uint32_t)d_tree_pos[j];
            if (ratio == 1u) {
                if (threadIdx.x == 0u) s_tree_blks[n_tb] = (int32_t)(start_pos + j);
                ++n_tb;
            } else if (((jp + 1u) % ratio) == 0u) {
                if (threadIdx.x == 0u) s_tree_blks[n_tb] = (int32_t)((j <= k_main) ? (jp / ratio) : (out_prefix_blks + 4u + j));
                ++n_tb;
            }
        }
        __syncthreads();
        out_n_elig = out_prefix_blks + n_tb;
        out_tree_blks = s_tree_blks;
    } else {
        uint32_t n_comp = (start_pos + T) / ratio;
        out_n_elig = (q_pos + 1u) / ratio;
        if (out_n_elig > n_comp) out_n_elig = n_comp;
    }
}

__device__ __forceinline__ void ds_indexer_score_tiles_mma_impl(
    const float* __restrict__ qp, const uint16_t* __restrict__ comp_ik, const float* __restrict__ wp,
    float* __restrict__ score_ptr,
    uint32_t n_elig, uint32_t tile_begin, uint32_t tile_end,
    uint32_t n_idx_head, float iw_scale,
    uint32_t prefix_blks = 0u, const int32_t* __restrict__ tree_blks = nullptr,
    const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    if (tile_begin >= tile_end) return;

    uint32_t tid_all = threadIdx.x;
    uint32_t warp = tid_all >> 5;
    uint32_t lane = tid_all & 31u;

    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t h0 = warp * 16u + gid;
    uint32_t h1 = h0 + 8u;

    const float* qp0 = (h0 < n_idx_head) ? (qp + (size_t)h0 * 128u + tid * 2u) : nullptr;
    const float* qp1 = (h1 < n_idx_head) ? (qp + (size_t)h1 * 128u + tid * 2u) : nullptr;

    uint32_t q_reg[8][4];
    #pragma unroll
    for (int dk_i = 0; dk_i < 8; ++dk_i) {
        uint32_t dk = (uint32_t)dk_i * 16u;
        if (qp0) {
            half2 h0a = __floats2half2_rn(qp0[dk], qp0[dk + 1u]);
            half2 h0b = __floats2half2_rn(qp0[dk + 8u], qp0[dk + 9u]);
            q_reg[dk_i][0] = *reinterpret_cast<const uint32_t*>(&h0a);
            q_reg[dk_i][2] = *reinterpret_cast<const uint32_t*>(&h0b);
        } else {
            q_reg[dk_i][0] = 0u;
            q_reg[dk_i][2] = 0u;
        }
        if (qp1) {
            half2 h1a = __floats2half2_rn(qp1[dk], qp1[dk + 1u]);
            half2 h1b = __floats2half2_rn(qp1[dk + 8u], qp1[dk + 9u]);
            q_reg[dk_i][1] = *reinterpret_cast<const uint32_t*>(&h1a);
            q_reg[dk_i][3] = *reinterpret_cast<const uint32_t*>(&h1b);
        } else {
            q_reg[dk_i][1] = 0u;
            q_reg[dk_i][3] = 0u;
        }
    }

    float w0 = (h0 < n_idx_head) ? (wp[h0] * iw_scale) : 0.0f;
    float w1 = (h1 < n_idx_head) ? (wp[h1] * iw_scale) : 0.0f;

    __shared__ alignas(16) __half k_smem[2][32][136];
    __shared__ float s_partial[4][32];
    bool k_aligned16 = ((reinterpret_cast<uintptr_t>(comp_ik) & 15u) == 0u);
    bool warp_active = (warp * 16u < n_idx_head);

    auto load_tile_stage = [&](uint32_t tile_idx, uint32_t stage) {
        uint32_t c_base = tile_idx << 5;
        if (k_aligned16) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                uint32_t idx8 = tid_all + i * 128u;
                uint32_t r = idx8 >> 4;
                uint32_t d8 = (idx8 & 15u) << 3;
                uint32_t c = c_base + r;
                if (c < n_elig) {
                    uint32_t src_blk = (tree_blks != nullptr && c >= prefix_blks) ? (uint32_t)tree_blks[c - prefix_blks] : c;
                    uint32_t phys_blk = csa2_map_paged_row(slot_bt, src_blk, epb);
                    ds_idx_cp_async_16(&k_smem[stage][r][d8], comp_ik + (size_t)phys_blk * 128u + d8);
                } else {
                    *reinterpret_cast<uint4*>(&k_smem[stage][r][d8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        } else {
            #pragma unroll
            for (uint32_t idx4 = tid_all; idx4 < 1024u; idx4 += 128u) {
                uint32_t r = idx4 >> 5;
                uint32_t d4 = (idx4 & 31u) << 2;
                uint32_t c = c_base + r;
                uint2 packed = {0u, 0u};
                if (c < n_elig) {
                    uint32_t src_blk = (tree_blks != nullptr && c >= prefix_blks) ? (uint32_t)tree_blks[c - prefix_blks] : c;
                    uint32_t phys_blk = csa2_map_paged_row(slot_bt, src_blk, epb);
                    const uint16_t* kp = comp_ik + (size_t)phys_blk * 128u + d4;
                    packed.x = (uint32_t)kp[0] | ((uint32_t)kp[1] << 16);
                    packed.y = (uint32_t)kp[2] | ((uint32_t)kp[3] << 16);
                }
                *reinterpret_cast<uint2*>(&k_smem[stage][r][d4]) = packed;
            }
        }
    };

    uint32_t cur_s = 0u;
    load_tile_stage(tile_begin, cur_s);

    for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {
        uint32_t c_base = tile << 5;
        bool has_next = (tile + 1u < tile_end);
        if (has_next && k_aligned16) {
            load_tile_stage(tile + 1u, cur_s ^ 1u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else if (k_aligned16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
        }
        __syncthreads();

        if (warp_active) {
            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
            float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
            float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
            #pragma unroll
            for (int dk_i = 0; dk_i < 8; ++dk_i) {
                uint32_t d0 = (uint32_t)dk_i * 16u + tid * 2u;
                uint32_t qa0 = q_reg[dk_i][0];
                uint32_t qa1 = q_reg[dk_i][1];
                uint32_t qa2 = q_reg[dk_i][2];
                uint32_t qa3 = q_reg[dk_i][3];

                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&k_smem[cur_s][gid][d0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&k_smem[cur_s][gid][d0 + 8u]);
                mqa_mma_m16n8k16(c00, c01, c02, c03, qa0, qa1, qa2, qa3, b0, b1);

                b0 = *reinterpret_cast<const uint32_t*>(&k_smem[cur_s][8u + gid][d0]);
                b1 = *reinterpret_cast<const uint32_t*>(&k_smem[cur_s][8u + gid][d0 + 8u]);
                mqa_mma_m16n8k16(c10, c11, c12, c13, qa0, qa1, qa2, qa3, b0, b1);

                b0 = *reinterpret_cast<const uint32_t*>(&k_smem[cur_s][16u + gid][d0]);
                b1 = *reinterpret_cast<const uint32_t*>(&k_smem[cur_s][16u + gid][d0 + 8u]);
                mqa_mma_m16n8k16(c20, c21, c22, c23, qa0, qa1, qa2, qa3, b0, b1);

                b0 = *reinterpret_cast<const uint32_t*>(&k_smem[cur_s][24u + gid][d0]);
                b1 = *reinterpret_cast<const uint32_t*>(&k_smem[cur_s][24u + gid][d0 + 8u]);
                mqa_mma_m16n8k16(c30, c31, c32, c33, qa0, qa1, qa2, qa3, b0, b1);
            }

            auto reduce_pair = [&](float a0, float a1, float b0, float b1, uint32_t k_off) {
                float v0 = fmaf(fmaxf(a0, 0.0f), w0, fmaxf(b0, 0.0f) * w1);
                float v1 = fmaf(fmaxf(a1, 0.0f), w0, fmaxf(b1, 0.0f) * w1);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
                if (gid == 0u) {
                    s_partial[warp][k_off + tid * 2u] = v0;
                    s_partial[warp][k_off + tid * 2u + 1u] = v1;
                }
            };
            reduce_pair(c00, c01, c02, c03, 0u);
            reduce_pair(c10, c11, c12, c13, 8u);
            reduce_pair(c20, c21, c22, c23, 16u);
            reduce_pair(c30, c31, c32, c33, 24u);
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t c = c_base + lane;
            if (c < n_elig) {
                float tot = s_partial[0][lane];
                if (n_idx_head > 16u) tot += s_partial[1][lane];
                if (n_idx_head > 32u) tot += s_partial[2][lane];
                if (n_idx_head > 48u) tot += s_partial[3][lane];
                score_ptr[c] = tot;
            }
        }
        if (has_next && !k_aligned16) {
            __syncthreads();
            load_tile_stage(tile + 1u, cur_s ^ 1u);
        }
        cur_s ^= 1u;
    }
}

template <uint32_t THREADS>
__device__ __forceinline__ void ds_indexer_topk_radix_impl(
    const float* __restrict__ score_ptr, int32_t* __restrict__ dst,
    uint32_t n_elig, uint32_t top_k,
    uint32_t prefix_blks = 0u, const int32_t* __restrict__ tree_blks = nullptr,
    const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    constexpr uint32_t N_WARPS = THREADS >> 5;
    uint32_t tid_all = threadIdx.x;
    uint32_t warp = tid_all >> 5;
    uint32_t lane = tid_all & 31u;

    if (n_elig <= top_k) {
        for (uint32_t k = tid_all; k < top_k; k += THREADS) {
            if (k < n_elig) {
                int32_t logical_idx = (tree_blks != nullptr && k >= prefix_blks) ? tree_blks[k - prefix_blks] : (int32_t)k;
                dst[k] = (logical_idx >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)logical_idx, epb) : -1;
            } else {
                dst[k] = -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_rem_k;
    if (tid_all == 0u) {
        s_thresh = 0u;
        s_rem_k = top_k;
    }
    __syncthreads();

    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        #pragma unroll
        for (uint32_t b = tid_all; b < 256u; b += THREADS) {
            s_hist[b] = 0u;
        }
        __syncthreads();

        uint32_t prefix_mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        uint32_t cur_thresh = s_thresh;
        for (uint32_t c = tid_all; c < n_elig; c += THREADS) {
            uint32_t u = f32_to_ordered_u32(score_ptr[c]);
            if ((u & prefix_mask) == cur_thresh) {
                atomicAdd(&s_hist[(u >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid_all == 0u) {
            uint32_t rem = s_rem_k;
            for (int b = 255; b >= 0; --b) {
                uint32_t cnt = s_hist[b];
                if (cnt >= rem) {
                    s_thresh = cur_thresh | ((uint32_t)b << shift);
                    s_rem_k = rem;
                    break;
                }
                rem -= cnt;
            }
        }
        __syncthreads();
    }

    uint32_t thresh = s_thresh;
    uint32_t rem_eq = s_rem_k;
    __shared__ uint32_t s_out_pos;
    __shared__ uint32_t s_eq_seen;
    __shared__ uint32_t s_warp_cnt[N_WARPS];
    __shared__ uint32_t s_warp_eq[N_WARPS];
    __shared__ uint32_t s_top_u[512];
    __shared__ int32_t s_top_i[512];
    bool sort_in_smem = (top_k <= 512u);
    if (tid_all == 0u) {
        s_out_pos = 0u;
        s_eq_seen = 0u;
    }
    __syncthreads();

    uint32_t lane_mask_lt = (1u << lane) - 1u;
    for (uint32_t base = 0u; base < n_elig; base += THREADS) {
        uint32_t c = base + tid_all;
        uint32_t u = 0u;
        bool is_gt = false;
        bool is_eq = false;
        if (c < n_elig) {
            u = f32_to_ordered_u32(score_ptr[c]);
            is_gt = (u > thresh);
            is_eq = (u == thresh);
        }
        uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        uint32_t eq_in_warp = __popc(eq_mask & lane_mask_lt);
        if (lane == 0u) s_warp_eq[warp] = __popc(eq_mask);
        __syncthreads();

        uint32_t eq_prefix = s_eq_seen;
        #pragma unroll
        for (uint32_t w = 0u; w < N_WARPS; ++w) {
            if (w < warp) eq_prefix += s_warp_eq[w];
        }
        bool take = is_gt || (is_eq && (eq_prefix + eq_in_warp < rem_eq));
        uint32_t take_mask = __ballot_sync(0xffffffffu, take);
        uint32_t take_in_warp = __popc(take_mask & lane_mask_lt);
        if (lane == 0u) s_warp_cnt[warp] = __popc(take_mask);
        __syncthreads();

        uint32_t out_prefix = s_out_pos;
        #pragma unroll
        for (uint32_t w = 0u; w < N_WARPS; ++w) {
            if (w < warp) out_prefix += s_warp_cnt[w];
        }
        if (take) {
            uint32_t pos = out_prefix + take_in_warp;
            if (sort_in_smem) {
                s_top_u[pos] = u;
                s_top_i[pos] = (int32_t)c;
            } else {
                int32_t logical_idx = (tree_blks != nullptr && c >= prefix_blks) ? tree_blks[c - prefix_blks] : (int32_t)c;
                dst[pos] = (logical_idx >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)logical_idx, epb) : -1;
            }
        }
        __syncthreads();

        if (tid_all == 0u) {
            uint32_t eq_sum = 0u;
            uint32_t out_sum = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < N_WARPS; ++w) {
                eq_sum += s_warp_eq[w];
                out_sum += s_warp_cnt[w];
            }
            s_eq_seen += eq_sum;
            s_out_pos += out_sum;
        }
        __syncthreads();
    }

    if (sort_in_smem) {
        uint32_t P = 1u;
        while (P < top_k) P <<= 1;
        for (uint32_t p = top_k + tid_all; p < P; p += THREADS) {
            s_top_u[p] = 0u;
            s_top_i[p] = 0x7fffffff;
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= P; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = tid_all; i < P; i += THREADS) {
                    uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) != 0u);
                        uint32_t ua = s_top_u[i], ub = s_top_u[ixj];
                        int32_t ia = s_top_i[i], ib = s_top_i[ixj];
                        bool a_before_b = (ua > ub) || (ua == ub && ia < ib);
                        if (asc ? a_before_b : !a_before_b) {
                            s_top_u[i] = ub;   s_top_u[ixj] = ua;
                            s_top_i[i] = ib;   s_top_i[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (uint32_t k = tid_all; k < top_k; k += THREADS) {
            int32_t idx = s_top_i[k];
            int32_t logical_idx = (tree_blks != nullptr && idx >= 0 && (uint32_t)idx >= prefix_blks)
                ? tree_blks[(uint32_t)idx - prefix_blks]
                : idx;
            dst[k] = (logical_idx >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)logical_idx, epb) : -1;
        }
    }
}

__device__ __forceinline__ void ds_indexer_score_topk_mma_impl(
    const float* __restrict__ qp, const uint16_t* __restrict__ comp_ik, const float* __restrict__ wp,
    float* __restrict__ sc_buf, int32_t* __restrict__ dst,
    uint32_t n_elig, uint32_t n_idx_head, uint32_t top_k, float iw_scale,
    uint32_t prefix_blks = 0u, const int32_t* __restrict__ tree_blks = nullptr,
    const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    if (n_elig <= top_k) {
        ds_indexer_topk_radix_impl<128u>(sc_buf, dst, n_elig, top_k, prefix_blks, tree_blks, slot_bt, epb);
        return;
    }

    __shared__ float s_scores[2048];
    float* score_ptr = (n_elig <= 2048u) ? s_scores : sc_buf;
    ds_indexer_score_tiles_mma_impl(
        qp, comp_ik, wp, score_ptr,
        n_elig, 0u, (n_elig + 31u) >> 5,
        n_idx_head, iw_scale, prefix_blks, tree_blks, slot_bt, epb);
    ds_indexer_topk_radix_impl<128u>(score_ptr, dst, n_elig, top_k, prefix_blks, tree_blks, slot_bt, epb);
}

__global__ void k_ds_indexer_score_split_mma(const float* __restrict__ idx_q, const uint16_t* __restrict__ comp_ik,
                                             const float* __restrict__ idx_w, float* __restrict__ scratch_scores,
                                             uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
                                             uint32_t n_idx_head, uint32_t ratio, uint32_t top_k, float iw_scale,
                                             const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    uint32_t t = blockIdx.y;
    if (t >= T) return;

    uint32_t q_pos = start_pos + t;
    uint32_t n_elig = (q_pos + 1u) / ratio;
    if (n_elig > n_comp) n_elig = n_comp;
    if (n_elig <= top_k) return;

    uint32_t n_tiles = (n_elig + 31u) >> 5;
    uint32_t tiles_per_split = (n_tiles + gridDim.x - 1u) / gridDim.x;
    uint32_t tile_begin = blockIdx.x * tiles_per_split;
    uint32_t tile_end = tile_begin + tiles_per_split;
    if (tile_end > n_tiles) tile_end = n_tiles;

    ds_indexer_score_tiles_mma_impl(
        idx_q + (size_t)t * n_idx_head * 128u,
        comp_ik,
        idx_w + (size_t)t * n_idx_head,
        scratch_scores + (size_t)t * max_comp,
        n_elig, tile_begin, tile_end, n_idx_head, iw_scale,
        0u, nullptr, slot_bt, epb);
}

template <uint32_t THREADS>
__device__ __forceinline__ void ds_indexer_topk_radix12_impl(
    const float* __restrict__ score_ptr, int32_t* __restrict__ dst,
    uint32_t n_elig, uint32_t top_k,
    uint32_t prefix_blks = 0u, const int32_t* __restrict__ tree_blks = nullptr,
    const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    uint32_t tid_all = threadIdx.x;

    if (top_k > 512u) {
        ds_indexer_topk_radix_impl<THREADS>(score_ptr, dst, n_elig, top_k, prefix_blks, tree_blks, slot_bt, epb);
        return;
    }

    if (n_elig <= top_k) {
        for (uint32_t k = tid_all; k < top_k; k += THREADS) {
            if (k < n_elig) {
                int32_t logical_idx = (tree_blks != nullptr && k >= prefix_blks) ? tree_blks[k - prefix_blks] : (int32_t)k;
                dst[k] = (logical_idx >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)logical_idx, epb) : -1;
            } else {
                dst[k] = -1;
            }
        }
        return;
    }

    __shared__ union {
        uint32_t hist12[4096];
        struct {
            uint32_t cand_u[2048];
            int32_t cand_i[2048];
        } c;
    } s_work;
    __shared__ uint32_t s_top_u[512];
    __shared__ int32_t s_top_i[512];
    __shared__ uint32_t s_chunk_sum[256];
    __shared__ uint32_t s_bk;
    __shared__ uint32_t s_rem_bk;
    __shared__ uint32_t s_cnt_bk;
    __shared__ uint32_t s_out_pos;
    __shared__ uint32_t s_cand_pos;

    for (uint32_t b = tid_all; b < 4096u; b += THREADS) {
        s_work.hist12[b] = 0u;
    }
    __syncthreads();

    uintptr_t addr = reinterpret_cast<uintptr_t>(score_ptr);
    uint32_t pre = ((addr & 3u) != 0u) ? n_elig : (((addr & 15u) == 0u) ? 0u : ((16u - (uint32_t)(addr & 15u)) >> 2));
    if (pre > n_elig) pre = n_elig;
    for (uint32_t c = tid_all; c < pre; c += THREADS) {
        uint32_t u = f32_to_ordered_u32(score_ptr[c]);
        atomicAdd(&s_work.hist12[u >> 20], 1u);
    }
    uint32_t vec_n = (n_elig - pre) >> 2;
    const float4* score_v4 = reinterpret_cast<const float4*>(score_ptr + pre);
    for (uint32_t vi = tid_all; vi < vec_n; vi += THREADS) {
        float4 v = score_v4[vi];
        atomicAdd(&s_work.hist12[f32_to_ordered_u32(v.x) >> 20], 1u);
        atomicAdd(&s_work.hist12[f32_to_ordered_u32(v.y) >> 20], 1u);
        atomicAdd(&s_work.hist12[f32_to_ordered_u32(v.z) >> 20], 1u);
        atomicAdd(&s_work.hist12[f32_to_ordered_u32(v.w) >> 20], 1u);
    }
    uint32_t tail_start = pre + (vec_n << 2);
    for (uint32_t c = tail_start + tid_all; c < n_elig; c += THREADS) {
        uint32_t u = f32_to_ordered_u32(score_ptr[c]);
        atomicAdd(&s_work.hist12[u >> 20], 1u);
    }
    __syncthreads();

    uint32_t csum = 0u;
    uint32_t b_hi = 4095u - tid_all * 16u;
    #pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        csum += s_work.hist12[b_hi - j];
    }
    s_chunk_sum[tid_all] = csum;
    __syncthreads();

    if (tid_all == 0u) {
        uint32_t rem = top_k;
        uint32_t found_bk = 0u;
        uint32_t found_cnt = 0u;
        for (uint32_t ch = 0u; ch < 256u; ++ch) {
            uint32_t sc = s_chunk_sum[ch];
            if (sc >= rem) {
                uint32_t start_b = 4095u - ch * 16u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    uint32_t b = start_b - j;
                    uint32_t cnt = s_work.hist12[b];
                    if (cnt >= rem) {
                        found_bk = b;
                        found_cnt = cnt;
                        break;
                    }
                    rem -= cnt;
                }
                break;
            }
            rem -= sc;
        }
        s_bk = found_bk;
        s_rem_bk = rem;
        s_cnt_bk = found_cnt;
        s_out_pos = 0u;
        s_cand_pos = 0u;
    }
    __syncthreads();

    uint32_t bk = s_bk;
    uint32_t rem_bk = s_rem_bk;
    uint32_t cnt_bk = s_cnt_bk;
    if (cnt_bk > 2048u) {
        ds_indexer_topk_radix_impl<THREADS>(score_ptr, dst, n_elig, top_k, prefix_blks, tree_blks, slot_bt, epb);
        return;
    }

    bool exact_bk = (cnt_bk == rem_bk);
    auto emit_elem = [&](uint32_t c, uint32_t u) {
        uint32_t b = u >> 20;
        if (b > bk || (exact_bk && b == bk)) {
            uint32_t pos = atomicAdd(&s_out_pos, 1u);
            s_top_u[pos] = u;
            s_top_i[pos] = (int32_t)c;
        } else if (b == bk) {
            uint32_t pos = atomicAdd(&s_cand_pos, 1u);
            s_work.c.cand_u[pos] = u;
            s_work.c.cand_i[pos] = (int32_t)c;
        }
    };

    for (uint32_t c = tid_all; c < pre; c += THREADS) {
        emit_elem(c, f32_to_ordered_u32(score_ptr[c]));
    }
    for (uint32_t vi = tid_all; vi < vec_n; vi += THREADS) {
        float4 v = score_v4[vi];
        uint32_t c0 = pre + (vi << 2);
        emit_elem(c0, f32_to_ordered_u32(v.x));
        emit_elem(c0 + 1u, f32_to_ordered_u32(v.y));
        emit_elem(c0 + 2u, f32_to_ordered_u32(v.z));
        emit_elem(c0 + 3u, f32_to_ordered_u32(v.w));
    }
    for (uint32_t c = tail_start + tid_all; c < n_elig; c += THREADS) {
        emit_elem(c, f32_to_ordered_u32(score_ptr[c]));
    }
    __syncthreads();

    if (!exact_bk) {
        uint32_t n_cand = s_cand_pos;
        uint32_t P = 1u;
        while (P < n_cand) P <<= 1;
        for (uint32_t p = n_cand + tid_all; p < P; p += THREADS) {
            s_work.c.cand_u[p] = 0u;
            s_work.c.cand_i[p] = 0x7fffffff;
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= P; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = tid_all; i < P; i += THREADS) {
                    uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) != 0u);
                        uint32_t ua = s_work.c.cand_u[i], ub = s_work.c.cand_u[ixj];
                        int32_t ia = s_work.c.cand_i[i], ib = s_work.c.cand_i[ixj];
                        bool a_before_b = (ua > ub) || (ua == ub && ia < ib);
                        if (asc ? a_before_b : !a_before_b) {
                            s_work.c.cand_u[i] = ub;   s_work.c.cand_u[ixj] = ua;
                            s_work.c.cand_i[i] = ib;   s_work.c.cand_i[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        uint32_t base_out = s_out_pos;
        for (uint32_t r = tid_all; r < rem_bk; r += THREADS) {
            uint32_t pos = base_out + r;
            s_top_u[pos] = s_work.c.cand_u[r];
            s_top_i[pos] = s_work.c.cand_i[r];
        }
        __syncthreads();
    }

    {
        uint32_t P = 1u;
        while (P < top_k) P <<= 1;
        for (uint32_t p = top_k + tid_all; p < P; p += THREADS) {
            s_top_u[p] = 0u;
            s_top_i[p] = 0x7fffffff;
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= P; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = tid_all; i < P; i += THREADS) {
                    uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) != 0u);
                        uint32_t ua = s_top_u[i], ub = s_top_u[ixj];
                        int32_t ia = s_top_i[i], ib = s_top_i[ixj];
                        bool a_before_b = (ua > ub) || (ua == ub && ia < ib);
                        if (asc ? a_before_b : !a_before_b) {
                            s_top_u[i] = ub;   s_top_u[ixj] = ua;
                            s_top_i[i] = ib;   s_top_i[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (uint32_t k = tid_all; k < top_k; k += THREADS) {
            int32_t idx = s_top_i[k];
            int32_t logical_idx = (tree_blks != nullptr && idx >= 0 && (uint32_t)idx >= prefix_blks)
                ? tree_blks[(uint32_t)idx - prefix_blks]
                : idx;
            dst[k] = (logical_idx >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)logical_idx, epb) : -1;
        }
    }
}

__global__ __launch_bounds__(256, 2) void k_ds_indexer_score_tiled2d_mma(
    const float* __restrict__ idx_q,
    const uint16_t* __restrict__ comp_ik,
    const float* __restrict__ idx_w,
    float* __restrict__ scratch_scores,
    uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
    uint32_t n_idx_head, uint32_t ratio, uint32_t top_k, float iw_scale,
    const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    uint32_t t_base = blockIdx.y * 32u;
    uint32_t c_base = blockIdx.x * 128u;
    if (t_base >= T) return;

    uint32_t t_end = min(t_base + 32u, T);
    uint32_t max_n_elig = (start_pos + t_end) / ratio;
    if (max_n_elig > n_comp) max_n_elig = n_comp;
    if (max_n_elig <= top_k || c_base >= max_n_elig) return;

    uint32_t tid_all = threadIdx.x;
    uint32_t warp = tid_all >> 5;
    uint32_t lane = tid_all & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;

    __shared__ alignas(16) __half k_smem[128][136];
    __shared__ float s_partial[8][128];

    bool k_aligned16 = ((reinterpret_cast<uintptr_t>(comp_ik) & 15u) == 0u);
    uint32_t r_local = tid_all >> 4;
    uint32_t d8 = (tid_all & 15u) << 3;
    #pragma unroll
    for (uint32_t r_step = 0u; r_step < 128u; r_step += 16u) {
        uint32_t r = r_step + r_local;
        uint32_t c = c_base + r;
        uint4 packed = {0u, 0u, 0u, 0u};
        if (c < max_n_elig) {
            uint32_t phys_blk = csa2_map_paged_row(slot_bt, c, epb);
            const uint16_t* kp = comp_ik + (size_t)phys_blk * 128u + d8;
            if (k_aligned16) {
                packed = *reinterpret_cast<const uint4*>(kp);
            } else {
                packed.x = (uint32_t)kp[0] | ((uint32_t)kp[1] << 16);
                packed.y = (uint32_t)kp[2] | ((uint32_t)kp[3] << 16);
                packed.z = (uint32_t)kp[4] | ((uint32_t)kp[5] << 16);
                packed.w = (uint32_t)kp[6] | ((uint32_t)kp[7] << 16);
            }
        }
        *reinterpret_cast<uint4*>(&k_smem[r][d8]) = packed;
    }
    __syncthreads();

    for (uint32_t ti = 0u; ti < 4u; ++ti) {
        uint32_t t = t_base + warp * 4u + ti;
        if (t >= T) break;

        uint32_t q_pos = start_pos + t;
        uint32_t n_elig = (q_pos + 1u) / ratio;
        if (n_elig > n_comp) n_elig = n_comp;
        if (n_elig <= top_k || c_base >= n_elig) continue;

        const float* qp = idx_q + (size_t)t * n_idx_head * 128u;
        const float* wp = idx_w + (size_t)t * n_idx_head;

        for (uint32_t hg = 0u; hg * 16u < n_idx_head; ++hg) {
            uint32_t h0 = hg * 16u + gid;
            uint32_t h1 = h0 + 8u;
            const float* qp0 = (h0 < n_idx_head) ? (qp + (size_t)h0 * 128u + tid * 2u) : nullptr;
            const float* qp1 = (h1 < n_idx_head) ? (qp + (size_t)h1 * 128u + tid * 2u) : nullptr;

            uint32_t q_reg[8][4];
            #pragma unroll
            for (int dk_i = 0; dk_i < 8; ++dk_i) {
                uint32_t dk = (uint32_t)dk_i * 16u;
                if (qp0) {
                    half2 h0a = __floats2half2_rn(qp0[dk], qp0[dk + 1u]);
                    half2 h0b = __floats2half2_rn(qp0[dk + 8u], qp0[dk + 9u]);
                    q_reg[dk_i][0] = *reinterpret_cast<const uint32_t*>(&h0a);
                    q_reg[dk_i][2] = *reinterpret_cast<const uint32_t*>(&h0b);
                } else {
                    q_reg[dk_i][0] = 0u;
                    q_reg[dk_i][2] = 0u;
                }
                if (qp1) {
                    half2 h1a = __floats2half2_rn(qp1[dk], qp1[dk + 1u]);
                    half2 h1b = __floats2half2_rn(qp1[dk + 8u], qp1[dk + 9u]);
                    q_reg[dk_i][1] = *reinterpret_cast<const uint32_t*>(&h1a);
                    q_reg[dk_i][3] = *reinterpret_cast<const uint32_t*>(&h1b);
                } else {
                    q_reg[dk_i][1] = 0u;
                    q_reg[dk_i][3] = 0u;
                }
            }

            float w0 = (h0 < n_idx_head) ? (wp[h0] * iw_scale) : 0.0f;
            float w1 = (h1 < n_idx_head) ? (wp[h1] * iw_scale) : 0.0f;

            #pragma unroll
            for (uint32_t kb = 0u; kb < 4u; ++kb) {
                uint32_t k_base = kb * 32u;
                if (c_base + k_base >= n_elig) break;

                float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
                float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
                float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
                float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
                #pragma unroll
                for (int dk_i = 0; dk_i < 8; ++dk_i) {
                    uint32_t d0 = (uint32_t)dk_i * 16u + tid * 2u;
                    uint32_t qa0 = q_reg[dk_i][0];
                    uint32_t qa1 = q_reg[dk_i][1];
                    uint32_t qa2 = q_reg[dk_i][2];
                    uint32_t qa3 = q_reg[dk_i][3];

                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&k_smem[k_base + gid][d0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&k_smem[k_base + gid][d0 + 8u]);
                    mqa_mma_m16n8k16(c00, c01, c02, c03, qa0, qa1, qa2, qa3, b0, b1);

                    b0 = *reinterpret_cast<const uint32_t*>(&k_smem[k_base + 8u + gid][d0]);
                    b1 = *reinterpret_cast<const uint32_t*>(&k_smem[k_base + 8u + gid][d0 + 8u]);
                    mqa_mma_m16n8k16(c10, c11, c12, c13, qa0, qa1, qa2, qa3, b0, b1);

                    b0 = *reinterpret_cast<const uint32_t*>(&k_smem[k_base + 16u + gid][d0]);
                    b1 = *reinterpret_cast<const uint32_t*>(&k_smem[k_base + 16u + gid][d0 + 8u]);
                    mqa_mma_m16n8k16(c20, c21, c22, c23, qa0, qa1, qa2, qa3, b0, b1);

                    b0 = *reinterpret_cast<const uint32_t*>(&k_smem[k_base + 24u + gid][d0]);
                    b1 = *reinterpret_cast<const uint32_t*>(&k_smem[k_base + 24u + gid][d0 + 8u]);
                    mqa_mma_m16n8k16(c30, c31, c32, c33, qa0, qa1, qa2, qa3, b0, b1);
                }

                auto reduce_pair = [&](float a0, float a1, float b0, float b1, uint32_t k_off) {
                    float v0 = fmaf(fmaxf(a0, 0.0f), w0, fmaxf(b0, 0.0f) * w1);
                    float v1 = fmaf(fmaxf(a1, 0.0f), w0, fmaxf(b1, 0.0f) * w1);
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
                    if (gid == 0u) {
                        if (hg == 0u) {
                            s_partial[warp][k_off + tid * 2u] = v0;
                            s_partial[warp][k_off + tid * 2u + 1u] = v1;
                        } else {
                            s_partial[warp][k_off + tid * 2u] += v0;
                            s_partial[warp][k_off + tid * 2u + 1u] += v1;
                        }
                    }
                };
                reduce_pair(c00, c01, c02, c03, k_base);
                reduce_pair(c10, c11, c12, c13, k_base + 8u);
                reduce_pair(c20, c21, c22, c23, k_base + 16u);
                reduce_pair(c30, c31, c32, c33, k_base + 24u);
            }
        }
        __syncwarp();

        float* dst_row = scratch_scores + (size_t)t * max_comp + c_base;
        #pragma unroll
        for (uint32_t kb = 0u; kb < 4u; ++kb) {
            uint32_t k_idx = kb * 32u + lane;
            if (c_base + k_idx < n_elig) {
                dst_row[k_idx] = s_partial[warp][k_idx];
            }
        }
    }
}

__global__ void k_ds_indexer_topk_radix(const float* __restrict__ scratch_scores, int32_t* __restrict__ out_topk,
                                        uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
                                        uint32_t ratio, uint32_t top_k,
                                        const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;

    uint32_t q_pos = start_pos + t;
    uint32_t n_elig = (q_pos + 1u) / ratio;
    if (n_elig > n_comp) n_elig = n_comp;

    ds_indexer_topk_radix12_impl<256u>(
        scratch_scores + (size_t)t * max_comp,
        out_topk + (size_t)t * top_k,
        n_elig, top_k, 0u, nullptr, slot_bt, epb);
}

__global__ void k_ds_indexer_score_dpos_split_mma(const float* __restrict__ idx_q, const uint16_t* __restrict__ comp_ik_base,
                                                  const float* __restrict__ idx_w, float* __restrict__ scratch_scores,
                                                  const int32_t* __restrict__ d_pos_slot,
                                                  uint32_t T, uint32_t max_comp, uint32_t n_idx_head, uint32_t ratio,
                                                  uint32_t top_k, float iw_scale,
                                                  const int32_t* __restrict__ d_tree_pos,
                                                  const uint8_t* __restrict__ d_tree_mask,
                                                  const int32_t* __restrict__ comp_bt = nullptr,
                                                  uint32_t max_blocks_per_slot = 0u) {
    uint32_t t = blockIdx.y;
    if (t >= T) return;

    __shared__ int32_t s_tree_blks[8];
    uint32_t slot = 0u, n_elig = 0u, prefix_blks = 0u;
    const int32_t* tree_blks_ptr = nullptr;
    ds_indexer_dpos_resolve_elig(
        d_pos_slot, T, t, ratio, d_tree_pos, d_tree_mask,
        s_tree_blks, slot, n_elig, prefix_blks, tree_blks_ptr);
    if (n_elig > max_comp) n_elig = max_comp;
    if (n_elig <= top_k) return;

    uint32_t n_tiles = (n_elig + 31u) >> 5;
    uint32_t tiles_per_split = (n_tiles + gridDim.x - 1u) / gridDim.x;
    uint32_t tile_begin = blockIdx.x * tiles_per_split;
    uint32_t tile_end = tile_begin + tiles_per_split;
    if (tile_end > n_tiles) tile_end = n_tiles;

    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = (slot_bt && ratio > 0u) ? (64u / ratio) : 0u;
    const uint16_t* ik_ptr = slot_bt ? comp_ik_base : (comp_ik_base + (size_t)slot * max_comp * 128u);

    ds_indexer_score_tiles_mma_impl(
        idx_q + (size_t)t * n_idx_head * 128u,
        ik_ptr,
        idx_w + (size_t)t * n_idx_head,
        scratch_scores + (size_t)t * max_comp,
        n_elig, tile_begin, tile_end, n_idx_head, iw_scale,
        prefix_blks, tree_blks_ptr, slot_bt, epb);
}

__global__ void k_ds_indexer_topk_dpos_radix(const float* __restrict__ scratch_scores, int32_t* __restrict__ out_topk,
                                             const int32_t* __restrict__ d_pos_slot,
                                             uint32_t T, uint32_t max_comp, uint32_t ratio, uint32_t top_k,
                                             const int32_t* __restrict__ d_tree_pos,
                                             const uint8_t* __restrict__ d_tree_mask,
                                             const int32_t* __restrict__ comp_bt = nullptr,
                                             uint32_t max_blocks_per_slot = 0u) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ int32_t s_tree_blks[8];
    uint32_t slot = 0u, n_elig = 0u, prefix_blks = 0u;
    const int32_t* tree_blks_ptr = nullptr;
    ds_indexer_dpos_resolve_elig(
        d_pos_slot, T, t, ratio, d_tree_pos, d_tree_mask,
        s_tree_blks, slot, n_elig, prefix_blks, tree_blks_ptr);
    if (n_elig > max_comp) n_elig = max_comp;

    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = (slot_bt && ratio > 0u) ? (64u / ratio) : 0u;

    ds_indexer_topk_radix12_impl<256u>(
        scratch_scores + (size_t)t * max_comp,
        out_topk + (size_t)t * top_k,
        n_elig, top_k, prefix_blks, tree_blks_ptr, slot_bt, epb);
}

struct DsIndexerMctaScratch {
    uint32_t* hist = nullptr;
    uint32_t* meta = nullptr;
    uint32_t* top_u = nullptr;
    int32_t* top_i = nullptr;
    uint32_t* cand_u = nullptr;
    int32_t* cand_i = nullptr;
    uint32_t cap_t = 0u;

    void ensure(uint32_t T) {
        if (T <= cap_t) return;
        if (hist) cudaFree(hist);
        if (meta) cudaFree(meta);
        if (top_u) cudaFree(top_u);
        if (top_i) cudaFree(top_i);
        if (cand_u) cudaFree(cand_u);
        if (cand_i) cudaFree(cand_i);
        uint32_t nt = (T < 8u) ? 8u : T;
        cudaMalloc(&hist, (size_t)nt * 4096u * sizeof(uint32_t));
        cudaMalloc(&meta, (size_t)nt * 8u * sizeof(uint32_t));
        cudaMalloc(&top_u, (size_t)nt * 512u * sizeof(uint32_t));
        cudaMalloc(&top_i, (size_t)nt * 512u * sizeof(int32_t));
        cudaMalloc(&cand_u, (size_t)nt * 2048u * sizeof(uint32_t));
        cudaMalloc(&cand_i, (size_t)nt * 2048u * sizeof(int32_t));
        cap_t = nt;
    }
};

static DsIndexerMctaScratch& ds_indexer_mcta_scratch() {
    static std::mutex mu;
    static std::unordered_map<int, DsIndexerMctaScratch> by_dev;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    return by_dev[dev];
}

template <bool BATCHED>
__device__ __forceinline__ uint32_t ds_idx_mcta_resolve_n_elig(
    uint32_t t, uint32_t T, uint32_t max_comp, uint32_t ratio,
    const int32_t* d_pos_slot, const int32_t* d_tree_pos, const uint8_t* d_tree_mask,
    const int32_t* d_pos, int32_t* s_tree_blks,
    uint32_t& out_slot, uint32_t& out_prefix_blks, const int32_t*& out_tree_blks) {
    uint32_t n_elig = 0u;
    if constexpr (BATCHED) {
        out_slot = 0u;
        out_prefix_blks = 0u;
        out_tree_blks = nullptr;
        uint32_t q_pos = (uint32_t)d_pos[t];
        n_elig = (q_pos + 1u) / ratio;
    } else {
        ds_indexer_dpos_resolve_elig(
            d_pos_slot, T, t, ratio, d_tree_pos, d_tree_mask,
            s_tree_blks, out_slot, n_elig, out_prefix_blks, out_tree_blks);
    }
    if (n_elig > max_comp) n_elig = max_comp;
    return n_elig;
}

template <bool BATCHED>
__global__ void k_ds_indexer_topk_mcta_hist(
    const float* __restrict__ scratch_scores, uint32_t* __restrict__ g_hist,
    const int32_t* __restrict__ d_pos_slot, const int32_t* __restrict__ d_pos,
    uint32_t T, uint32_t max_comp, uint32_t ratio, uint32_t top_k,
    const int32_t* __restrict__ d_tree_pos, const uint8_t* __restrict__ d_tree_mask) {
    uint32_t t = blockIdx.y;
    if (t >= T) return;
    __shared__ int32_t s_tree_blks[8];
    uint32_t slot = 0u, prefix_blks = 0u;
    const int32_t* tree_blks = nullptr;
    uint32_t n_elig = ds_idx_mcta_resolve_n_elig<BATCHED>(
        t, T, max_comp, ratio, d_pos_slot, d_tree_pos, d_tree_mask, d_pos,
        s_tree_blks, slot, prefix_blks, tree_blks);
    if (n_elig <= top_k) return;

    __shared__ uint32_t s_hist[4096];
    for (uint32_t b = threadIdx.x; b < 4096u; b += 256u) s_hist[b] = 0u;
    __syncthreads();

    uint32_t chunk = (n_elig + gridDim.x - 1u) / gridDim.x;
    uint32_t c0 = blockIdx.x * chunk;
    uint32_t c1 = c0 + chunk;
    if (c1 > n_elig) c1 = n_elig;

    const float* sc = scratch_scores + (size_t)t * max_comp;
    if (c0 < c1) {
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(sc + c0);
        uint32_t pre = ((base_addr & 15u) == 0u) ? 0u : ((16u - (uint32_t)(base_addr & 15u)) >> 2);
        if (c0 + pre > c1) pre = c1 - c0;
        for (uint32_t c = c0 + threadIdx.x; c < c0 + pre; c += 256u) {
            atomicAdd(&s_hist[f32_to_ordered_u32(sc[c]) >> 20], 1u);
        }
        uint32_t v_start = c0 + pre;
        uint32_t vec_n = (c1 - v_start) >> 2;
        const float4* v4 = reinterpret_cast<const float4*>(sc + v_start);
        for (uint32_t vi = threadIdx.x; vi < vec_n; vi += 256u) {
            float4 v = v4[vi];
            atomicAdd(&s_hist[f32_to_ordered_u32(v.x) >> 20], 1u);
            atomicAdd(&s_hist[f32_to_ordered_u32(v.y) >> 20], 1u);
            atomicAdd(&s_hist[f32_to_ordered_u32(v.z) >> 20], 1u);
            atomicAdd(&s_hist[f32_to_ordered_u32(v.w) >> 20], 1u);
        }
        uint32_t tail = v_start + (vec_n << 2);
        for (uint32_t c = tail + threadIdx.x; c < c1; c += 256u) {
            atomicAdd(&s_hist[f32_to_ordered_u32(sc[c]) >> 20], 1u);
        }
    }
    __syncthreads();

    uint32_t* gh = g_hist + (size_t)t * 4096u;
    for (uint32_t b = threadIdx.x; b < 4096u; b += 256u) {
        uint32_t v = s_hist[b];
        if (v != 0u) atomicAdd(&gh[b], v);
    }
}

template <bool BATCHED>
__global__ void k_ds_indexer_topk_mcta_find_bk(
    const uint32_t* __restrict__ g_hist, uint32_t* __restrict__ g_meta,
    const int32_t* __restrict__ d_pos_slot, const int32_t* __restrict__ d_pos,
    uint32_t T, uint32_t max_comp, uint32_t ratio, uint32_t top_k,
    const int32_t* __restrict__ d_tree_pos, const uint8_t* __restrict__ d_tree_mask) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ int32_t s_tree_blks[8];
    uint32_t slot = 0u, prefix_blks = 0u;
    const int32_t* tree_blks = nullptr;
    uint32_t n_elig = ds_idx_mcta_resolve_n_elig<BATCHED>(
        t, T, max_comp, ratio, d_pos_slot, d_tree_pos, d_tree_mask, d_pos,
        s_tree_blks, slot, prefix_blks, tree_blks);
    uint32_t* m = g_meta + (size_t)t * 8u;
    if (n_elig <= top_k) {
        if (threadIdx.x == 0u) {
            m[0] = 0u; m[1] = 0u; m[2] = 0u; m[3] = 0u; m[4] = 0u; m[5] = n_elig;
        }
        return;
    }

    const uint32_t* gh = g_hist + (size_t)t * 4096u;
    __shared__ uint32_t s_chunk[256];
    uint32_t csum = 0u;
    uint32_t b_hi = 4095u - threadIdx.x * 16u;
    #pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) csum += gh[b_hi - j];
    s_chunk[threadIdx.x] = csum;
    __syncthreads();

    if (threadIdx.x == 0u) {
        uint32_t rem = top_k;
        uint32_t found_bk = 0u;
        uint32_t found_cnt = 0u;
        for (uint32_t ch = 0u; ch < 256u; ++ch) {
            uint32_t sc = s_chunk[ch];
            if (sc >= rem) {
                uint32_t start_b = 4095u - ch * 16u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    uint32_t b = start_b - j;
                    uint32_t cnt = gh[b];
                    if (cnt >= rem) {
                        found_bk = b;
                        found_cnt = cnt;
                        break;
                    }
                    rem -= cnt;
                }
                break;
            }
            rem -= sc;
        }
        m[0] = found_bk;
        m[1] = rem;
        m[2] = found_cnt;
        m[3] = 0u;
        m[4] = 0u;
        m[5] = n_elig;
    }
}

__global__ void k_ds_indexer_topk_mcta_gather(
    const float* __restrict__ scratch_scores, uint32_t* __restrict__ g_meta,
    uint32_t* __restrict__ g_top_u, int32_t* __restrict__ g_top_i,
    uint32_t* __restrict__ g_cand_u, int32_t* __restrict__ g_cand_i,
    uint32_t T, uint32_t max_comp, uint32_t top_k) {
    uint32_t t = blockIdx.y;
    if (t >= T) return;
    uint32_t* m = g_meta + (size_t)t * 8u;
    uint32_t n_elig = m[5];
    uint32_t cnt_bk = m[2];
    if (n_elig <= top_k || cnt_bk > 2048u) return;

    uint32_t bk = m[0];
    uint32_t rem_bk = m[1];
    bool exact_bk = (cnt_bk == rem_bk);
    uint32_t* tu = g_top_u + (size_t)t * 512u;
    int32_t* ti = g_top_i + (size_t)t * 512u;
    uint32_t* cu = g_cand_u + (size_t)t * 2048u;
    int32_t* ci = g_cand_i + (size_t)t * 2048u;

    auto emit = [&](uint32_t c, uint32_t u) {
        uint32_t b = u >> 20;
        if (b > bk || (exact_bk && b == bk)) {
            uint32_t pos = atomicAdd(&m[3], 1u);
            if (pos < 512u) { tu[pos] = u; ti[pos] = (int32_t)c; }
        } else if (b == bk) {
            uint32_t pos = atomicAdd(&m[4], 1u);
            if (pos < 2048u) { cu[pos] = u; ci[pos] = (int32_t)c; }
        }
    };

    uint32_t chunk = (n_elig + gridDim.x - 1u) / gridDim.x;
    uint32_t c0 = blockIdx.x * chunk;
    uint32_t c1 = c0 + chunk;
    if (c1 > n_elig) c1 = n_elig;
    if (c0 >= c1) return;

    const float* sc = scratch_scores + (size_t)t * max_comp;
    uintptr_t base_addr = reinterpret_cast<uintptr_t>(sc + c0);
    uint32_t pre = ((base_addr & 15u) == 0u) ? 0u : ((16u - (uint32_t)(base_addr & 15u)) >> 2);
    if (c0 + pre > c1) pre = c1 - c0;
    for (uint32_t c = c0 + threadIdx.x; c < c0 + pre; c += 256u) {
        emit(c, f32_to_ordered_u32(sc[c]));
    }
    uint32_t v_start = c0 + pre;
    uint32_t vec_n = (c1 - v_start) >> 2;
    const float4* v4 = reinterpret_cast<const float4*>(sc + v_start);
    for (uint32_t vi = threadIdx.x; vi < vec_n; vi += 256u) {
        float4 v = v4[vi];
        uint32_t base_c = v_start + (vi << 2);
        emit(base_c + 0u, f32_to_ordered_u32(v.x));
        emit(base_c + 1u, f32_to_ordered_u32(v.y));
        emit(base_c + 2u, f32_to_ordered_u32(v.z));
        emit(base_c + 3u, f32_to_ordered_u32(v.w));
    }
    uint32_t tail = v_start + (vec_n << 2);
    for (uint32_t c = tail + threadIdx.x; c < c1; c += 256u) {
        emit(c, f32_to_ordered_u32(sc[c]));
    }
}

template <bool BATCHED>
__global__ void k_ds_indexer_topk_mcta_finish(
    const float* __restrict__ scratch_scores, int32_t* __restrict__ out_topk,
    const uint32_t* __restrict__ g_meta,
    const uint32_t* __restrict__ g_top_u, const int32_t* __restrict__ g_top_i,
    const uint32_t* __restrict__ g_cand_u, const int32_t* __restrict__ g_cand_i,
    const int32_t* __restrict__ d_pos_slot, const int32_t* __restrict__ d_slots, const int32_t* __restrict__ d_pos,
    uint32_t T, uint32_t max_comp, uint32_t ratio, uint32_t top_k,
    const int32_t* __restrict__ d_tree_pos, const uint8_t* __restrict__ d_tree_mask,
    const int32_t* __restrict__ comp_bt, uint32_t max_blocks_per_slot) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ int32_t s_tree_blks[8];
    uint32_t slot = 0u, prefix_blks = 0u;
    const int32_t* tree_blks = nullptr;
    uint32_t n_elig = ds_idx_mcta_resolve_n_elig<BATCHED>(
        t, T, max_comp, ratio, d_pos_slot, d_tree_pos, d_tree_mask, d_pos,
        s_tree_blks, slot, prefix_blks, tree_blks);
    if constexpr (BATCHED) {
        slot = d_slots ? (uint32_t)d_slots[t] : 0u;
    }
    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = (slot_bt && ratio > 0u) ? (64u / ratio) : 0u;
    int32_t* dst = out_topk + (size_t)t * top_k;

    if (n_elig <= top_k) {
        for (uint32_t k = threadIdx.x; k < top_k; k += 256u) {
            if (k < n_elig) {
                int32_t logical_idx = (tree_blks != nullptr && k >= prefix_blks) ? tree_blks[k - prefix_blks] : (int32_t)k;
                dst[k] = (logical_idx >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)logical_idx, epb) : -1;
            } else {
                dst[k] = -1;
            }
        }
        return;
    }

    const uint32_t* m = g_meta + (size_t)t * 8u;
    uint32_t rem_bk = m[1];
    uint32_t cnt_bk = m[2];
    if (cnt_bk > 2048u) {
        ds_indexer_topk_radix_impl<256u>(
            scratch_scores + (size_t)t * max_comp, dst, n_elig, top_k,
            prefix_blks, tree_blks, slot_bt, epb);
        return;
    }

    __shared__ uint32_t s_top_u[512];
    __shared__ int32_t s_top_i[512];
    __shared__ uint32_t s_cand_u[2048];
    __shared__ int32_t s_cand_i[2048];

    uint32_t out_pos = m[3];
    const uint32_t* tu = g_top_u + (size_t)t * 512u;
    const int32_t* ti = g_top_i + (size_t)t * 512u;
    for (uint32_t i = threadIdx.x; i < out_pos && i < 512u; i += 256u) {
        s_top_u[i] = tu[i];
        s_top_i[i] = ti[i];
    }

    if (cnt_bk != rem_bk) {
        uint32_t cand_n = m[4];
        const uint32_t* cu = g_cand_u + (size_t)t * 2048u;
        const int32_t* ci = g_cand_i + (size_t)t * 2048u;
        uint32_t Pc = 1u;
        while (Pc < cand_n) Pc <<= 1;
        for (uint32_t i = threadIdx.x; i < Pc; i += 256u) {
            if (i < cand_n) {
                s_cand_u[i] = cu[i];
                s_cand_i[i] = ci[i];
            } else {
                s_cand_u[i] = 0u;
                s_cand_i[i] = 0x7fffffff;
            }
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= Pc; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = threadIdx.x; i < Pc; i += 256u) {
                    uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) != 0u);
                        uint32_t ua = s_cand_u[i], ub = s_cand_u[ixj];
                        int32_t ia = s_cand_i[i], ib = s_cand_i[ixj];
                        bool a_before_b = (ua > ub) || (ua == ub && ia < ib);
                        if (asc ? a_before_b : !a_before_b) {
                            s_cand_u[i] = ub; s_cand_u[ixj] = ua;
                            s_cand_i[i] = ib; s_cand_i[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (uint32_t i = threadIdx.x; i < rem_bk; i += 256u) {
            uint32_t pos = out_pos + i;
            if (pos < 512u) {
                s_top_u[pos] = s_cand_u[i];
                s_top_i[pos] = s_cand_i[i];
            }
        }
    }
    __syncthreads();

    uint32_t P = 1u;
    while (P < top_k) P <<= 1;
    for (uint32_t p = top_k + threadIdx.x; p < P; p += 256u) {
        s_top_u[p] = 0u;
        s_top_i[p] = 0x7fffffff;
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = threadIdx.x; i < P; i += 256u) {
                uint32_t ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) != 0u);
                    uint32_t ua = s_top_u[i], ub = s_top_u[ixj];
                    int32_t ia = s_top_i[i], ib = s_top_i[ixj];
                    bool a_before_b = (ua > ub) || (ua == ub && ia < ib);
                    if (asc ? a_before_b : !a_before_b) {
                        s_top_u[i] = ub; s_top_u[ixj] = ua;
                        s_top_i[i] = ib; s_top_i[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (uint32_t k = threadIdx.x; k < top_k; k += 256u) {
        int32_t idx = s_top_i[k];
        int32_t logical_idx = (tree_blks != nullptr && idx >= 0 && (uint32_t)idx >= prefix_blks)
            ? tree_blks[(uint32_t)idx - prefix_blks]
            : idx;
        dst[k] = (logical_idx >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)logical_idx, epb) : -1;
    }
}

__global__ void k_ds_indexer_score_batched_split_mma(const float* __restrict__ idx_q, const uint16_t* __restrict__ comp_ik_base,
                                                     const float* __restrict__ idx_w, float* __restrict__ scratch_scores,
                                                     const int32_t* __restrict__ d_slots, const int32_t* __restrict__ d_pos,
                                                     uint32_t B, uint32_t max_comp, uint32_t n_idx_head, uint32_t ratio,
                                                     uint32_t top_k, float iw_scale,
                                                     const int32_t* __restrict__ comp_bt = nullptr,
                                                     uint32_t max_blocks_per_slot = 0u) {
    uint32_t t = blockIdx.y;
    if (t >= B) return;

    uint32_t slot = (uint32_t)d_slots[t];
    uint32_t q_pos = (uint32_t)d_pos[t];
    uint32_t n_elig = (q_pos + 1u) / ratio;
    if (n_elig > max_comp) n_elig = max_comp;
    if (n_elig <= top_k) return;

    uint32_t n_tiles = (n_elig + 31u) >> 5;
    uint32_t tiles_per_split = (n_tiles + gridDim.x - 1u) / gridDim.x;
    uint32_t tile_begin = blockIdx.x * tiles_per_split;
    uint32_t tile_end = tile_begin + tiles_per_split;
    if (tile_end > n_tiles) tile_end = n_tiles;

    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = (slot_bt && ratio > 0u) ? (64u / ratio) : 0u;
    const uint16_t* ik_ptr = slot_bt ? comp_ik_base : (comp_ik_base + (size_t)slot * max_comp * 128u);

    ds_indexer_score_tiles_mma_impl(
        idx_q + (size_t)t * n_idx_head * 128u,
        ik_ptr,
        idx_w + (size_t)t * n_idx_head,
        scratch_scores + (size_t)t * max_comp,
        n_elig, tile_begin, tile_end, n_idx_head, iw_scale,
        0u, nullptr, slot_bt, epb);
}

__global__ void k_ds_indexer_topk_batched_radix(const float* __restrict__ scratch_scores, int32_t* __restrict__ out_topk,
                                                const int32_t* __restrict__ d_pos,
                                                uint32_t B, uint32_t max_comp, uint32_t ratio, uint32_t top_k,
                                                const int32_t* __restrict__ d_slots = nullptr,
                                                const int32_t* __restrict__ comp_bt = nullptr,
                                                uint32_t max_blocks_per_slot = 0u) {
    uint32_t t = blockIdx.x;
    if (t >= B) return;

    uint32_t q_pos = (uint32_t)d_pos[t];
    uint32_t n_elig = (q_pos + 1u) / ratio;
    if (n_elig > max_comp) n_elig = max_comp;

    const int32_t* slot_bt = (d_slots && comp_bt && max_blocks_per_slot > 0u)
        ? (comp_bt + (size_t)(uint32_t)d_slots[t] * max_blocks_per_slot) : nullptr;
    uint32_t epb = (slot_bt && ratio > 0u) ? (64u / ratio) : 0u;

    ds_indexer_topk_radix12_impl<256u>(
        scratch_scores + (size_t)t * max_comp,
        out_topk + (size_t)t * top_k,
        n_elig, top_k, 0u, nullptr, slot_bt, epb);
}

__global__ void k_ds_indexer_score_topk_mma(const float* __restrict__ idx_q, const uint16_t* __restrict__ comp_ik,
                                            const float* __restrict__ idx_w, float* __restrict__ scratch_scores,
                                            int32_t* __restrict__ out_topk,
                                            uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
                                            uint32_t n_idx_head, uint32_t ratio,
                                            uint32_t sliding_window, uint32_t top_k, float iw_scale,
                                            const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;

    uint32_t q_pos = start_pos + t;
    uint32_t n_elig = (q_pos + 1u) / ratio;
    if (n_elig > n_comp) n_elig = n_comp;
    (void)sliding_window;

    ds_indexer_score_topk_mma_impl(
        idx_q + (size_t)t * n_idx_head * 128u,
        comp_ik,
        idx_w + (size_t)t * n_idx_head,
        scratch_scores + (size_t)t * max_comp,
        out_topk + (size_t)t * top_k,
        n_elig, n_idx_head, top_k, iw_scale,
        0u, nullptr, slot_bt, epb);
}

__global__ void k_ds_indexer_score_topk_dpos_mma(const float* __restrict__ idx_q, const uint16_t* __restrict__ comp_ik_base,
                                                 const float* __restrict__ idx_w, float* __restrict__ scratch_scores,
                                                 int32_t* __restrict__ out_topk, const int32_t* __restrict__ d_pos_slot,
                                                 uint32_t T, uint32_t max_comp, uint32_t n_idx_head, uint32_t ratio,
                                                 uint32_t sliding_window, uint32_t top_k, float iw_scale,
                                                 const int32_t* __restrict__ d_tree_pos,
                                                 const uint8_t* __restrict__ d_tree_mask,
                                                 const int32_t* __restrict__ comp_bt = nullptr,
                                                 uint32_t max_blocks_per_slot = 0u) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    (void)sliding_window;

    __shared__ int32_t s_tree_blks[8];
    uint32_t slot = 0u, n_elig = 0u, prefix_blks = 0u;
    const int32_t* tree_blks_ptr = nullptr;
    ds_indexer_dpos_resolve_elig(
        d_pos_slot, T, t, ratio, d_tree_pos, d_tree_mask,
        s_tree_blks, slot, n_elig, prefix_blks, tree_blks_ptr);
    if (n_elig > max_comp) n_elig = max_comp;

    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = (slot_bt && ratio > 0u) ? (64u / ratio) : 0u;
    const uint16_t* ik_ptr = slot_bt ? comp_ik_base : (comp_ik_base + (size_t)slot * max_comp * 128u);

    ds_indexer_score_topk_mma_impl(
        idx_q + (size_t)t * n_idx_head * 128u,
        ik_ptr,
        idx_w + (size_t)t * n_idx_head,
        scratch_scores + (size_t)t * max_comp,
        out_topk + (size_t)t * top_k,
        n_elig, n_idx_head, top_k, iw_scale,
        prefix_blks, tree_blks_ptr, slot_bt, epb);
}

__global__ void k_ds_indexer_score_topk_batched_mma(const float* __restrict__ idx_q, const uint16_t* __restrict__ comp_ik_base,
                                                    const float* __restrict__ idx_w, float* __restrict__ scratch_scores,
                                                    int32_t* __restrict__ out_topk,
                                                    const int32_t* __restrict__ d_slots, const int32_t* __restrict__ d_pos,
                                                    uint32_t B, uint32_t max_comp, uint32_t n_idx_head, uint32_t ratio,
                                                    uint32_t sliding_window, uint32_t top_k, float iw_scale,
                                                    const int32_t* __restrict__ comp_bt = nullptr,
                                                    uint32_t max_blocks_per_slot = 0u) {
    uint32_t t = blockIdx.x;
    if (t >= B) return;
    uint32_t slot = (uint32_t)d_slots[t];
    uint32_t q_pos = (uint32_t)d_pos[t];
    uint32_t n_elig = (q_pos + 1u) / ratio;
    if (n_elig > max_comp) n_elig = max_comp;
    (void)sliding_window;

    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = (slot_bt && ratio > 0u) ? (64u / ratio) : 0u;
    const uint16_t* ik_ptr = slot_bt ? comp_ik_base : (comp_ik_base + (size_t)slot * max_comp * 128u);

    ds_indexer_score_topk_mma_impl(
        idx_q + (size_t)t * n_idx_head * 128u,
        ik_ptr,
        idx_w + (size_t)t * n_idx_head,
        scratch_scores + (size_t)t * max_comp,
        out_topk + (size_t)t * top_k,
        n_elig, n_idx_head, top_k, iw_scale,
        0u, nullptr, slot_bt, epb);
}

void launch_indexer_score_topk(const float* idx_q, const uint16_t* comp_ik, const float* idx_w,
                               float* scratch_scores, int32_t* out_topk,
                               uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
                               uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio,
                               uint32_t sliding_window, uint32_t top_k, float iw_scale, cudaStream_t stream,
                               bool force_single_cta,
                               const int32_t* slot_bt, uint32_t epb) {
    if (T == 0u || top_k == 0u || ratio == 0u) return;
    if (idx_dim == 128u && n_idx_head > 0u && n_idx_head <= 64u) {
        if (!force_single_cta) {
            Csa2IndexerPrefillPlan plan = plan_csa2_indexer_prefill(
                T, start_pos, n_comp, n_idx_head, idx_dim, ratio, top_k);
            if (plan.use_tiled) {
                k_ds_indexer_score_tiled2d_mma<<<dim3(plan.grid_k, plan.grid_t), 256, 0, stream>>>(
                    idx_q, comp_ik, idx_w, scratch_scores,
                    T, start_pos, n_comp, max_comp, n_idx_head, ratio, top_k, iw_scale, slot_bt, epb);
                k_ds_indexer_topk_radix<<<T, 256, 0, stream>>>(
                    scratch_scores, out_topk,
                    T, start_pos, n_comp, max_comp, ratio, top_k, slot_bt, epb);
                return;
            }
            if (T < 32u && n_comp > kDsIndexerMultiCtaMinComp) {
                uint32_t n_splits = ds_indexer_num_splits(T, n_comp);
                k_ds_indexer_score_split_mma<<<dim3(n_splits, T), 128, 0, stream>>>(
                    idx_q, comp_ik, idx_w, scratch_scores,
                    T, start_pos, n_comp, max_comp, n_idx_head, ratio, top_k, iw_scale, slot_bt, epb);
                k_ds_indexer_topk_radix<<<T, 256, 0, stream>>>(
                    scratch_scores, out_topk,
                    T, start_pos, n_comp, max_comp, ratio, top_k, slot_bt, epb);
                return;
            }
        }
        k_ds_indexer_score_topk_mma<<<T, 128, 0, stream>>>(
            idx_q, comp_ik, idx_w, scratch_scores, out_topk,
            T, start_pos, n_comp, max_comp, n_idx_head, ratio, sliding_window, top_k, iw_scale, slot_bt, epb);
        return;
    }
    k_ds_indexer_score_topk<<<T, 256, 0, stream>>>(
        idx_q, comp_ik, idx_w, scratch_scores, out_topk,
        T, start_pos, n_comp, max_comp, n_idx_head, idx_dim, ratio, sliding_window, top_k, iw_scale, slot_bt, epb);
}

__global__ __launch_bounds__(256, 3) void k_ds_mqa_flash_mma_prefill(
    const float* __restrict__ Q,
    const uint16_t* __restrict__ kv_cache,
    const uint16_t* __restrict__ comp_kv,
    const int32_t* __restrict__ topk_sel,
    const float* __restrict__ sinks,
    float* __restrict__ out,
    uint32_t T, uint32_t start_pos, uint32_t n_heads,
    uint32_t sliding_window, uint32_t n_comp_sel, float scale,
    uint32_t kv_ring_cap = 0u, uint32_t swa_min_pos = 0u) {
    uint32_t h_base = blockIdx.x * 32u;
    uint32_t t = blockIdx.y;
    if (t >= T || h_base >= n_heads) return;

    uint32_t tid_all = threadIdx.x;
    uint32_t warp = tid_all >> 5;
    uint32_t hg = warp >> 2;
    uint32_t dw = warp & 3u;
    uint32_t lane = tid_all & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t d_start = dw * 128u;
    uint32_t h_grp = h_base + hg * 16u;
    bool active_hg = (h_grp < n_heads);
    uint32_t q_pos = start_pos + t;
    uint32_t win_start = (sliding_window > 0u && q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    if (win_start < swa_min_pos) win_start = min(swa_min_pos, q_pos);

    __shared__ __half kv_smem[16][520];
    __shared__ float s_part[2][4][16][16];
    __shared__ __half p_smem[2][16][16];
    __shared__ float m_smem[2][16];
    __shared__ float l_smem[2][16];
    __shared__ float alpha_smem[2][16];
    __shared__ int32_t cidx_smem[16];

    uint32_t q_reg[8][4];
    float o_reg[16][4];
    uint32_t h0 = h_grp + gid;
    uint32_t h1 = h_grp + gid + 8u;
    const float* qp0 = (active_hg && h0 < n_heads) ? (Q + ((size_t)t * n_heads + h0) * 512u + d_start + tid * 2u) : nullptr;
    const float* qp1 = (active_hg && h1 < n_heads) ? (Q + ((size_t)t * n_heads + h1) * 512u + d_start + tid * 2u) : nullptr;
    #pragma unroll
    for (int dk_i = 0; dk_i < 8; ++dk_i) {
        uint32_t dk = (uint32_t)dk_i * 16u;
        if (qp0) {
            half2 h0a = __floats2half2_rn(qp0[dk], qp0[dk + 1u]);
            half2 h0b = __floats2half2_rn(qp0[dk + 8u], qp0[dk + 9u]);
            q_reg[dk_i][0] = *reinterpret_cast<const uint32_t*>(&h0a);
            q_reg[dk_i][2] = *reinterpret_cast<const uint32_t*>(&h0b);
        } else {
            q_reg[dk_i][0] = 0u;
            q_reg[dk_i][2] = 0u;
        }
        if (qp1) {
            half2 h1a = __floats2half2_rn(qp1[dk], qp1[dk + 1u]);
            half2 h1b = __floats2half2_rn(qp1[dk + 8u], qp1[dk + 9u]);
            q_reg[dk_i][1] = *reinterpret_cast<const uint32_t*>(&h1a);
            q_reg[dk_i][3] = *reinterpret_cast<const uint32_t*>(&h1b);
        } else {
            q_reg[dk_i][1] = 0u;
            q_reg[dk_i][3] = 0u;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_reg[j][0] = 0.0f; o_reg[j][1] = 0.0f; o_reg[j][2] = 0.0f; o_reg[j][3] = 0.0f;
    }
    if (tid_all < 32u) {
        uint32_t ihg = tid_all >> 4;
        uint32_t ih = tid_all & 15u;
        uint32_t h = h_base + ihg * 16u + ih;
        m_smem[ihg][ih] = (h < n_heads) ? sinks[h] : 0.0f;
        l_smem[ihg][ih] = 1.0f;
    }
    __syncthreads();

    auto process_kv_tile = [&](uint32_t cnt, bool check_cidx) {
        if (active_hg) {
            float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
            float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;
            #pragma unroll
            for (int dk_i = 0; dk_i < 8; ++dk_i) {
                uint32_t d0 = d_start + (uint32_t)dk_i * 16u;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_smem[gid][d0 + tid * 2u]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_smem[gid][d0 + tid * 2u + 8u]);
                uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_smem[gid + 8u][d0 + tid * 2u]);
                uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_smem[gid + 8u][d0 + tid * 2u + 8u]);
                mqa_mma_m16n8k16(sc0, sc1, sc2, sc3,
                                 q_reg[dk_i][0], q_reg[dk_i][1], q_reg[dk_i][2], q_reg[dk_i][3], b0, b1);
                mqa_mma_m16n8k16(sc4, sc5, sc6, sc7,
                                 q_reg[dk_i][0], q_reg[dk_i][1], q_reg[dk_i][2], q_reg[dk_i][3], b2, b3);
            }
            s_part[hg][dw][gid][tid * 2u] = sc0;
            s_part[hg][dw][gid][tid * 2u + 1u] = sc1;
            s_part[hg][dw][gid + 8u][tid * 2u] = sc2;
            s_part[hg][dw][gid + 8u][tid * 2u + 1u] = sc3;
            s_part[hg][dw][gid][8u + tid * 2u] = sc4;
            s_part[hg][dw][gid][8u + tid * 2u + 1u] = sc5;
            s_part[hg][dw][gid + 8u][8u + tid * 2u] = sc6;
            s_part[hg][dw][gid + 8u][8u + tid * 2u + 1u] = sc7;
        }
        __syncthreads();

        if (active_hg) {
            uint32_t half_id = lane >> 4;
            uint32_t col = lane & 15u;
            bool col_valid = (col < cnt);
            if (check_cidx) {
                col_valid = col_valid && (cidx_smem[col] >= 0);
            }
            uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, col_valid);
            bool has_valid = ((valid_mask >> (half_id * 16u)) & 0xFFFFu) != 0u;
            #pragma unroll
            for (uint32_t rr = 0; rr < 2u; ++rr) {
                uint32_t r = dw * 4u + rr * 2u + half_id;
                float val = -INFINITY;
                if (col_valid) {
                    float sum = s_part[hg][0][r][col] + s_part[hg][1][r][col]
                              + s_part[hg][2][r][col] + s_part[hg][3][r][col];
                    val = sum * scale;
                }
                float mx = val;
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                float m_old = m_smem[hg][r];
                float m_new = has_valid ? fmaxf(m_old, mx) : m_old;
                float alpha = has_valid ? expf(m_old - m_new) : 1.0f;
                float pw = col_valid ? expf(val - m_new) : 0.0f;
                float l_tile = pw;
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 1);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 2);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 4);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 8);
                p_smem[hg][r][col] = __float2half(pw);
                if (col == 0u) {
                    m_smem[hg][r] = m_new;
                    l_smem[hg][r] = fmaf(l_smem[hg][r], alpha, l_tile);
                    alpha_smem[hg][r] = alpha;
                }
            }
        }
        __syncthreads();

        if (active_hg) {
            float al0 = alpha_smem[hg][gid];
            float al1 = alpha_smem[hg][gid + 8u];
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&p_smem[hg][gid][tid * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&p_smem[hg][gid][tid * 2u + 8u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&p_smem[hg][gid + 8u][tid * 2u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&p_smem[hg][gid + 8u][tid * 2u + 8u]);

            uint32_t v_row = lane & 15u;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t v_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&kv_smem[v_row][d_start + (uint32_t)j * 8u]));
                uint32_t b0, b1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0), "=r"(b1)
                    : "r"(v_addr));
                o_reg[j][0] *= al0;
                o_reg[j][1] *= al0;
                o_reg[j][2] *= al1;
                o_reg[j][3] *= al1;
                mqa_mma_m16n8k16(o_reg[j][0], o_reg[j][1], o_reg[j][2], o_reg[j][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    };

    if (comp_kv && topk_sel && n_comp_sel > 0u) {
        const int32_t* sel = topk_sel + (size_t)t * n_comp_sel;
        for (uint32_t base = 0; base < n_comp_sel; base += 16u) {
            uint32_t cnt = min(16u, n_comp_sel - base);
            if (tid_all < 16u) {
                cidx_smem[tid_all] = (tid_all < cnt) ? sel[base + tid_all] : -1;
            }
            __syncthreads();
            bool any_valid = false;
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) {
                if (cidx_smem[j] >= 0) any_valid = true;
            }
            if (!any_valid) {
                __syncthreads();
                continue;
            }
            #pragma unroll
            for (uint32_t idx = tid_all; idx < 16u * 64u; idx += 256u) {
                uint32_t r = idx >> 6;
                uint32_t c8 = (idx & 63u) << 3;
                int32_t ci = cidx_smem[r];
                if (ci >= 0) {
                    *reinterpret_cast<uint4*>(&kv_smem[r][c8]) =
                        *reinterpret_cast<const uint4*>(comp_kv + (size_t)(uint32_t)ci * 512u + c8);
                } else {
                    *reinterpret_cast<uint4*>(&kv_smem[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            process_kv_tile(cnt, true);
        }
    }

    uint32_t swa_len = q_pos - win_start + 1u;
    for (uint32_t base = 0; base < swa_len; base += 16u) {
        uint32_t tile_pos = win_start + base;
        uint32_t cnt = min(16u, swa_len - base);
        #pragma unroll
        for (uint32_t idx = tid_all; idx < 16u * 64u; idx += 256u) {
            uint32_t r = idx >> 6;
            uint32_t c8 = (idx & 63u) << 3;
            if (r < cnt) {
                uint32_t rpos = kv_ring_pos(tile_pos + r, kv_ring_cap);
                const uint4* src = reinterpret_cast<const uint4*>(kv_cache + (size_t)rpos * 512u + c8);
                *reinterpret_cast<uint4*>(&kv_smem[r][c8]) = *src;
            } else {
                *reinterpret_cast<uint4*>(&kv_smem[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        process_kv_tile(cnt, false);
    }

    if (active_hg) {
        float inv_l0 = 1.0f / l_smem[hg][gid];
        float inv_l1 = 1.0f / l_smem[hg][gid + 8u];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t c0 = d_start + (uint32_t)j * 8u + tid * 2u;
            if (h0 < n_heads) {
                float* op0 = out + ((size_t)t * n_heads + h0) * 512u + c0;
                op0[0] = o_reg[j][0] * inv_l0;
                op0[1] = o_reg[j][1] * inv_l0;
            }
            if (h1 < n_heads) {
                float* op1 = out + ((size_t)t * n_heads + h1) * 512u + c0;
                op1[0] = o_reg[j][2] * inv_l1;
                op1[1] = o_reg[j][3] * inv_l1;
            }
        }
    }
}

struct MqaBq1Smem {
    alignas(16) __half kv_smem[2][16][520];
    alignas(16) float s_part[2][4][16][16];
    alignas(16) __half p_smem[2][16][16];
    float m_smem[2][16];
    float l_smem[2][16];
    float alpha_smem[2][16];
    int32_t cidx_smem[2][16];
};

__device__ __forceinline__ void mqa_cp_async_16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(addr), "l"(src_gmem) : "memory");
#else
    *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void mqa_warp_fwht128_f4(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, v0, s);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, s);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, s);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, s);
        bool neg = (lane & s) != 0;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

template <bool FP8_KV = false, bool Q_BF16 = false>
__global__ __launch_bounds__(256, 2) void k_ds_mqa_flash_mma_prefill_bq1(
    const float* __restrict__ Q,
    const void* __restrict__ kv_cache,
    const void* __restrict__ comp_kv,
    const int32_t* __restrict__ topk_sel,
    const float* __restrict__ sinks,
    float* __restrict__ out,
    uint32_t T, uint32_t start_pos, uint32_t n_heads,
    uint32_t sliding_window, uint32_t n_comp_sel, float scale,
    uint32_t n_rot, float freq_base,
    const uint16_t* __restrict__ wo_a_suh = nullptr,
    uint16_t* __restrict__ out_xh_f16 = nullptr,
    const float* __restrict__ kv_scales = nullptr,
    const float* __restrict__ comp_scales = nullptr,
    uint32_t kv_ring_cap = 0u,
    uint32_t swa_min_pos = 0u) {
    extern __shared__ uint8_t smem_raw[];
    MqaBq1Smem& sm = *reinterpret_cast<MqaBq1Smem*>(smem_raw);

    uint32_t h_base = blockIdx.x * 32u;
    uint32_t t = blockIdx.y;
    if (t >= T || h_base >= n_heads) return;

    uint32_t tid_all = threadIdx.x;
    uint32_t warp = tid_all >> 5;
    uint32_t hg = (warp >> 2) & 1u;
    uint32_t dw = warp & 3u;
    uint32_t lane = tid_all & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t d_start = dw * 128u;
    uint32_t h_grp = h_base + hg * 16u;
    bool active_hg = (h_grp < n_heads);
    uint32_t q_pos = start_pos + t;
    uint32_t win_start = (sliding_window > 0u && q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    if (win_start < swa_min_pos) win_start = min(swa_min_pos, q_pos);
    uint32_t n_nope = (n_rot >= 2u && n_rot <= 512u) ? (512u - n_rot) : 512u;

    uint32_t q_reg[8][4];
    float o_reg[16][4];
    uint32_t h0 = h_grp + gid;
    uint32_t h1 = h_grp + gid + 8u;
    float inv_n_rot_log2f = (n_rot >= 2u) ? (log2f(freq_base) / (float)n_rot) : 0.0f;
    const float* qp0 = (!Q_BF16 && active_hg && h0 < n_heads) ? (Q + ((size_t)t * n_heads + h0) * 512u + d_start + tid * 2u) : nullptr;
    const float* qp1 = (!Q_BF16 && active_hg && h1 < n_heads) ? (Q + ((size_t)t * n_heads + h1) * 512u + d_start + tid * 2u) : nullptr;
    const uint16_t* qbp0 = (Q_BF16 && active_hg && h0 < n_heads) ? (reinterpret_cast<const uint16_t*>(Q) + ((size_t)t * n_heads + h0) * 512u + d_start + tid * 2u) : nullptr;
    const uint16_t* qbp1 = (Q_BF16 && active_hg && h1 < n_heads) ? (reinterpret_cast<const uint16_t*>(Q) + ((size_t)t * n_heads + h1) * 512u + d_start + tid * 2u) : nullptr;
    #pragma unroll
    for (int dk_i = 0; dk_i < 8; ++dk_i) {
        uint32_t dk = (uint32_t)dk_i * 16u;
        uint32_t d_a = d_start + dk + tid * 2u;
        uint32_t d_b = d_a + 8u;
        float ca = 1.0f, sa = 0.0f, cb = 1.0f, sb = 0.0f;
        bool rot_a = (n_rot >= 2u && d_a >= n_nope);
        bool rot_b = (n_rot >= 2u && d_b >= n_nope);
        if (rot_a) {
            uint32_t p = (d_a - n_nope) >> 1;
            float ang = (float)q_pos * exp2f(-2.0f * (float)p * inv_n_rot_log2f);
            sincosf(ang, &sa, &ca);
        }
        if (rot_b) {
            uint32_t p = (d_b - n_nope) >> 1;
            float ang = (float)q_pos * exp2f(-2.0f * (float)p * inv_n_rot_log2f);
            sincosf(ang, &sb, &cb);
        }
        if constexpr (Q_BF16) {
            if (qbp0) {
                uint32_t pa = *reinterpret_cast<const uint32_t*>(qbp0 + dk);
                uint32_t pb = *reinterpret_cast<const uint32_t*>(qbp0 + dk + 8u);
                float qa0 = __uint_as_float((pa & 0xFFFFu) << 16);
                float qa1 = __uint_as_float(pa & 0xFFFF0000u);
                float qb0 = __uint_as_float((pb & 0xFFFFu) << 16);
                float qb1 = __uint_as_float(pb & 0xFFFF0000u);
                if (rot_a) { float tmp = qa0 * ca - qa1 * sa; qa1 = qa0 * sa + qa1 * ca; qa0 = tmp; }
                if (rot_b) { float tmp = qb0 * cb - qb1 * sb; qb1 = qb0 * sb + qb1 * cb; qb0 = tmp; }
                half2 h0a = __floats2half2_rn(qa0, qa1);
                half2 h0b = __floats2half2_rn(qb0, qb1);
                q_reg[dk_i][0] = *reinterpret_cast<const uint32_t*>(&h0a);
                q_reg[dk_i][2] = *reinterpret_cast<const uint32_t*>(&h0b);
            } else {
                q_reg[dk_i][0] = 0u;
                q_reg[dk_i][2] = 0u;
            }
            if (qbp1) {
                uint32_t pa = *reinterpret_cast<const uint32_t*>(qbp1 + dk);
                uint32_t pb = *reinterpret_cast<const uint32_t*>(qbp1 + dk + 8u);
                float qa0 = __uint_as_float((pa & 0xFFFFu) << 16);
                float qa1 = __uint_as_float(pa & 0xFFFF0000u);
                float qb0 = __uint_as_float((pb & 0xFFFFu) << 16);
                float qb1 = __uint_as_float(pb & 0xFFFF0000u);
                if (rot_a) { float tmp = qa0 * ca - qa1 * sa; qa1 = qa0 * sa + qa1 * ca; qa0 = tmp; }
                if (rot_b) { float tmp = qb0 * cb - qb1 * sb; qb1 = qb0 * sb + qb1 * cb; qb0 = tmp; }
                half2 h1a = __floats2half2_rn(qa0, qa1);
                half2 h1b = __floats2half2_rn(qb0, qb1);
                q_reg[dk_i][1] = *reinterpret_cast<const uint32_t*>(&h1a);
                q_reg[dk_i][3] = *reinterpret_cast<const uint32_t*>(&h1b);
            } else {
                q_reg[dk_i][1] = 0u;
                q_reg[dk_i][3] = 0u;
            }
        } else {
            if (qp0) {
                float qa0 = qp0[dk], qa1 = qp0[dk + 1u];
                float qb0 = qp0[dk + 8u], qb1 = qp0[dk + 9u];
                if (rot_a) { float tmp = qa0 * ca - qa1 * sa; qa1 = qa0 * sa + qa1 * ca; qa0 = tmp; }
                if (rot_b) { float tmp = qb0 * cb - qb1 * sb; qb1 = qb0 * sb + qb1 * cb; qb0 = tmp; }
                half2 h0a = __floats2half2_rn(qa0, qa1);
                half2 h0b = __floats2half2_rn(qb0, qb1);
                q_reg[dk_i][0] = *reinterpret_cast<const uint32_t*>(&h0a);
                q_reg[dk_i][2] = *reinterpret_cast<const uint32_t*>(&h0b);
            } else {
                q_reg[dk_i][0] = 0u;
                q_reg[dk_i][2] = 0u;
            }
            if (qp1) {
                float qa0 = qp1[dk], qa1 = qp1[dk + 1u];
                float qb0 = qp1[dk + 8u], qb1 = qp1[dk + 9u];
                if (rot_a) { float tmp = qa0 * ca - qa1 * sa; qa1 = qa0 * sa + qa1 * ca; qa0 = tmp; }
                if (rot_b) { float tmp = qb0 * cb - qb1 * sb; qb1 = qb0 * sb + qb1 * cb; qb0 = tmp; }
                half2 h1a = __floats2half2_rn(qa0, qa1);
                half2 h1b = __floats2half2_rn(qb0, qb1);
                q_reg[dk_i][1] = *reinterpret_cast<const uint32_t*>(&h1a);
                q_reg[dk_i][3] = *reinterpret_cast<const uint32_t*>(&h1b);
            } else {
                q_reg[dk_i][1] = 0u;
                q_reg[dk_i][3] = 0u;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_reg[j][0] = 0.0f; o_reg[j][1] = 0.0f; o_reg[j][2] = 0.0f; o_reg[j][3] = 0.0f;
    }
    if (tid_all < 32u) {
        uint32_t ihg = tid_all >> 4;
        uint32_t ih = tid_all & 15u;
        uint32_t h = h_base + ihg * 16u + ih;
        sm.m_smem[ihg][ih] = (h < n_heads) ? sinks[h] : 0.0f;
        sm.l_smem[ihg][ih] = 1.0f;
    }
    __syncthreads();

    uint32_t k_ld_row = ((lane >> 4) << 3) | (lane & 7u);
    uint32_t k_ld_col = ((lane >> 3) & 1u) << 3;
    uint32_t p_ld_row = (lane & 15u);
    uint32_t p_ld_col = ((lane >> 4) & 1u) << 3;
    uint32_t v_ld_row = (lane & 15u);
    uint32_t v_ld_col = ((lane >> 4) & 1u) << 3;

    auto process_kv_tile = [&](uint32_t kv_buf, uint32_t cnt, uint32_t tile_pos, bool check_cidx, bool check_swa_bounds) {
        if (active_hg) {
            float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
            float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;
            #pragma unroll
            for (int dk_i = 0; dk_i < 8; ++dk_i) {
                uint32_t d0 = d_start + (uint32_t)dk_i * 16u;
                uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kv_smem[kv_buf][k_ld_row][d0 + k_ld_col]));
                uint32_t b0, b1, b2, b3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                    : "r"(k_addr));
                mqa_mma_m16n8k16(sc0, sc1, sc2, sc3,
                                 q_reg[dk_i][0], q_reg[dk_i][1], q_reg[dk_i][2], q_reg[dk_i][3], b0, b1);
                mqa_mma_m16n8k16(sc4, sc5, sc6, sc7,
                                 q_reg[dk_i][0], q_reg[dk_i][1], q_reg[dk_i][2], q_reg[dk_i][3], b2, b3);
            }
            sm.s_part[hg][dw][gid][tid * 2u] = sc0;
            sm.s_part[hg][dw][gid][tid * 2u + 1u] = sc1;
            sm.s_part[hg][dw][gid + 8u][tid * 2u] = sc2;
            sm.s_part[hg][dw][gid + 8u][tid * 2u + 1u] = sc3;
            sm.s_part[hg][dw][gid][8u + tid * 2u] = sc4;
            sm.s_part[hg][dw][gid][8u + tid * 2u + 1u] = sc5;
            sm.s_part[hg][dw][gid + 8u][8u + tid * 2u] = sc6;
            sm.s_part[hg][dw][gid + 8u][8u + tid * 2u + 1u] = sc7;
        }
        __syncthreads();

        if (active_hg) {
            uint32_t half_id = lane >> 4;
            uint32_t col = lane & 15u;
            bool col_valid = (col < cnt);
            if (check_cidx) {
                col_valid = col_valid && (sm.cidx_smem[kv_buf][col] >= 0);
            }
            if (check_swa_bounds) {
                uint32_t kpos = tile_pos + col;
                col_valid = col_valid && (kpos >= win_start) && (kpos <= q_pos);
            }
            uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, col_valid);
            bool has_valid = ((valid_mask >> (half_id * 16u)) & 0xFFFFu) != 0u;
            #pragma unroll
            for (uint32_t rr = 0; rr < 2u; ++rr) {
                uint32_t r = dw * 4u + rr * 2u + half_id;
                float val = -INFINITY;
                if (col_valid) {
                    float sum = sm.s_part[hg][0][r][col] + sm.s_part[hg][1][r][col]
                              + sm.s_part[hg][2][r][col] + sm.s_part[hg][3][r][col];
                    val = sum * scale;
                }
                float mx = val;
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                float m_old = sm.m_smem[hg][r];
                float m_new = has_valid ? fmaxf(m_old, mx) : m_old;
                float alpha = has_valid ? __expf(m_old - m_new) : 1.0f;
                float pw = col_valid ? __expf(val - m_new) : 0.0f;
                float l_tile = pw;
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 1);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 2);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 4);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 8);
                sm.p_smem[hg][r][col] = __float2half(pw);
                if (col == 0u) {
                    sm.m_smem[hg][r] = m_new;
                    sm.l_smem[hg][r] = fmaf(sm.l_smem[hg][r], alpha, l_tile);
                    sm.alpha_smem[hg][r] = alpha;
                }
            }
        }
        __syncthreads();

        if (active_hg) {
            float al0 = sm.alpha_smem[hg][gid];
            float al1 = sm.alpha_smem[hg][gid + 8u];
            uint32_t p_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.p_smem[hg][p_ld_row][p_ld_col]));
            uint32_t a0, a1, a2, a3;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(p_addr));

            #pragma unroll
            for (int j = 0; j < 16; j += 2) {
                uint32_t v_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kv_smem[kv_buf][v_ld_row][d_start + (uint32_t)j * 8u + v_ld_col]));
                uint32_t b0, b1, b2, b3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                    : "r"(v_addr));
                o_reg[j][0] *= al0; o_reg[j][1] *= al0; o_reg[j][2] *= al1; o_reg[j][3] *= al1;
                o_reg[j + 1][0] *= al0; o_reg[j + 1][1] *= al0; o_reg[j + 1][2] *= al1; o_reg[j + 1][3] *= al1;
                mqa_mma_m16n8k16(o_reg[j][0], o_reg[j][1], o_reg[j][2], o_reg[j][3], a0, a1, a2, a3, b0, b1);
                mqa_mma_m16n8k16(o_reg[j + 1][0], o_reg[j + 1][1], o_reg[j + 1][2], o_reg[j + 1][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    };

    if (comp_kv && topk_sel && n_comp_sel > 0u) {
        const int32_t* sel = topk_sel + (size_t)t * n_comp_sel;
        auto issue_comp = [&](uint32_t st, uint32_t base) -> bool {
            uint32_t cnt = min(16u, n_comp_sel - base);
            int32_t ci_lane = (lane < cnt) ? sel[base + lane] : -1;
            uint32_t any_mask = __ballot_sync(0xFFFFFFFFu, (lane < 16u) && (ci_lane >= 0));
            if (any_mask == 0u) return false;
            if (tid_all < 16u) sm.cidx_smem[st][tid_all] = ci_lane;
            if constexpr (FP8_KV) {
                const uint8_t* c_u8 = static_cast<const uint8_t*>(comp_kv);
                #pragma unroll
                for (uint32_t idx = tid_all; idx < 16u * 32u; idx += 256u) {
                    uint32_t r = idx >> 5;
                    uint32_t c16 = (idx & 31u) << 4;
                    int32_t ci = __shfl_sync(0xFFFFFFFFu, ci_lane, (int)r);
                    if (ci >= 0) {
                        uint4 v = __ldg(reinterpret_cast<const uint4*>(c_u8 + (size_t)(uint32_t)ci * 512u + c16));
                        half2 hsc = __float2half2_rn(__ldg(comp_scales + (size_t)(uint32_t)ci * 8u + (c16 >> 6)));
                        half2 h0 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.x & 0xFFFFu), __NV_E4M3)), hsc);
                        half2 h1 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.x >> 16), __NV_E4M3)), hsc);
                        half2 h2 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.y & 0xFFFFu), __NV_E4M3)), hsc);
                        half2 h3 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.y >> 16), __NV_E4M3)), hsc);
                        half2 h4 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.z & 0xFFFFu), __NV_E4M3)), hsc);
                        half2 h5 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.z >> 16), __NV_E4M3)), hsc);
                        half2 h6 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.w & 0xFFFFu), __NV_E4M3)), hsc);
                        half2 h7 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.w >> 16), __NV_E4M3)), hsc);
                        *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c16]) = make_uint4(
                            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                        *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c16 + 8u]) = make_uint4(
                            *reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
                            *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
                    } else {
                        *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c16]) = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c16 + 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t idx = tid_all; idx < 16u * 64u; idx += 256u) {
                    uint32_t r = idx >> 6;
                    uint32_t c8 = (idx & 63u) << 3;
                    int32_t ci = __shfl_sync(0xFFFFFFFFu, ci_lane, (int)r);
                    if (ci >= 0) {
                        mqa_cp_async_16(&sm.kv_smem[st][r][c8], static_cast<const uint16_t*>(comp_kv) + (size_t)(uint32_t)ci * 512u + c8);
                    } else {
                        *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
            }
            return true;
        };
        if constexpr (FP8_KV) {
            for (uint32_t base = 0u; base < n_comp_sel; base += 16u) {
                if (!issue_comp(0u, base)) break;
                __syncthreads();
                process_kv_tile(0u, min(16u, n_comp_sel - base), 0u, true, false);
            }
        } else {
            bool cur_ok = issue_comp(0u, 0u);
            uint32_t stage = 0u;
            for (uint32_t base = 0u; base < n_comp_sel && cur_ok; base += 16u, stage ^= 1u) {
                bool nxt_ok = false;
                if (base + 16u < n_comp_sel) {
                    nxt_ok = issue_comp(stage ^ 1u, base + 16u);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (nxt_ok) {
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
#endif
                __syncthreads();
                process_kv_tile(stage, min(16u, n_comp_sel - base), 0u, true, false);
                cur_ok = nxt_ok;
            }
        }
    }

    uint32_t swa_len = q_pos - win_start + 1u;
    auto issue_swa = [&](uint32_t st, uint32_t base) {
        uint32_t tile_pos = win_start + base;
        uint32_t cnt = min(16u, swa_len - base);
        if constexpr (FP8_KV) {
            const uint8_t* k_u8 = static_cast<const uint8_t*>(kv_cache);
            #pragma unroll
            for (uint32_t idx = tid_all; idx < 16u * 32u; idx += 256u) {
                uint32_t r = idx >> 5;
                uint32_t c16 = (idx & 31u) << 4;
                if (r < cnt) {
                    uint32_t rpos = kv_ring_pos(tile_pos + r, kv_ring_cap);
                    uint4 v = __ldg(reinterpret_cast<const uint4*>(k_u8 + (size_t)rpos * 512u + c16));
                    half2 hsc = __float2half2_rn(__ldg(kv_scales + (size_t)rpos * 8u + (c16 >> 6)));
                    half2 h0 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.x & 0xFFFFu), __NV_E4M3)), hsc);
                    half2 h1 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.x >> 16), __NV_E4M3)), hsc);
                    half2 h2 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.y & 0xFFFFu), __NV_E4M3)), hsc);
                    half2 h3 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.y >> 16), __NV_E4M3)), hsc);
                    half2 h4 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.z & 0xFFFFu), __NV_E4M3)), hsc);
                    half2 h5 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.z >> 16), __NV_E4M3)), hsc);
                    half2 h6 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.w & 0xFFFFu), __NV_E4M3)), hsc);
                    half2 h7 = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.w >> 16), __NV_E4M3)), hsc);
                    *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c16]) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                    *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c16 + 8u]) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
                        *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
                } else {
                    *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c16]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c16 + 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t idx = tid_all; idx < 16u * 64u; idx += 256u) {
                uint32_t r = idx >> 6;
                uint32_t c8 = (idx & 63u) << 3;
                if (r < cnt) {
                    uint32_t rpos = kv_ring_pos(tile_pos + r, kv_ring_cap);
                    mqa_cp_async_16(&sm.kv_smem[st][r][c8], static_cast<const uint16_t*>(kv_cache) + (size_t)rpos * 512u + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sm.kv_smem[st][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        }
    };

    if (swa_len > 0u) {
        if constexpr (FP8_KV) {
            for (uint32_t base = 0u; base < swa_len; base += 16u) {
                issue_swa(0u, base);
                __syncthreads();
                uint32_t tile_pos = win_start + base;
                uint32_t cnt = min(16u, swa_len - base);
                process_kv_tile(0u, cnt, tile_pos, false, true);
            }
        } else {
            issue_swa(0u, 0u);
            uint32_t stage = 0u;
            for (uint32_t base = 0u; base < swa_len; base += 16u, stage ^= 1u) {
                uint32_t nxt = stage ^ 1u;
                if (base + 16u < swa_len) {
                    issue_swa(nxt, base + 16u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
                }
                __syncthreads();
                uint32_t tile_pos = win_start + base;
                uint32_t cnt = min(16u, swa_len - base);
                process_kv_tile(stage, cnt, tile_pos, false, true);
            }
        }
    }

    if (wo_a_suh != nullptr && out_xh_f16 != nullptr) {
        // Fused epilogue: inverse O-RoPE -> smem [16 heads x 512] -> suh * o -> FWHT-128 -> FP16 store.
        float inv_l0 = active_hg ? (1.0f / sm.l_smem[hg][gid]) : 0.0f;
        float inv_l1 = active_hg ? (1.0f / sm.l_smem[hg][gid + 8u]) : 0.0f;
        float* epi = reinterpret_cast<float*>(sm.kv_smem); // 33,280 B >= 16 * 512 * 4 = 32,768 B
        __syncthreads();
        for (uint32_t pass_hg = 0u; pass_hg < 2u; ++pass_hg) {
            uint32_t ph_grp = h_base + pass_hg * 16u;
            if (ph_grp >= n_heads) break;
            if (active_hg && hg == pass_hg) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    uint32_t c0 = d_start + (uint32_t)j * 8u + tid * 2u;
                    float cc = 1.0f, ss = 0.0f;
                    bool do_rot = (n_rot >= 2u && c0 >= n_nope);
                    if (do_rot) {
                        uint32_t p = (c0 - n_nope) >> 1;
                        float ang = (float)q_pos * exp2f(-2.0f * (float)p * inv_n_rot_log2f);
                        sincosf(ang, &ss, &cc);
                    }
                    if (h0 < n_heads) {
                        float v0 = o_reg[j][0] * inv_l0;
                        float v1 = o_reg[j][1] * inv_l0;
                        if (do_rot) { float tmp = v0 * cc + v1 * ss; v1 = -v0 * ss + v1 * cc; v0 = tmp; }
                        epi[(size_t)gid * 512u + c0] = v0;
                        epi[(size_t)gid * 512u + c0 + 1u] = v1;
                    }
                    if (h1 < n_heads) {
                        float v0 = o_reg[j][2] * inv_l1;
                        float v1 = o_reg[j][3] * inv_l1;
                        if (do_rot) { float tmp = v0 * cc + v1 * ss; v1 = -v0 * ss + v1 * cc; v0 = tmp; }
                        epi[(size_t)(gid + 8u) * 512u + c0] = v0;
                        epi[(size_t)(gid + 8u) * 512u + c0 + 1u] = v1;
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t hw = 0u; hw < 2u; ++hw) {
                uint32_t h_loc = warp + hw * 8u;
                uint32_t h_out = ph_grp + h_loc;
                if (h_out < n_heads) {
                    const uint16_t* suh_h = wo_a_suh + (size_t)h_out * 512u;
                    uint16_t* dst_h = out_xh_f16 + ((size_t)t * n_heads + h_out) * 512u;
                    #pragma unroll
                    for (uint32_t dc = 0u; dc < 4u; ++dc) {
                        uint32_t col = dc * 128u + lane * 4u;
                        float4 v = *reinterpret_cast<const float4*>(epi + (size_t)h_loc * 512u + col);
                        uint64_t sb = *reinterpret_cast<const uint64_t*>(suh_h + col);
                        float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sb));
                        float2 s1 = __half22float2(*(reinterpret_cast<const half2*>(&sb) + 1));
                        v.x *= s0.x; v.y *= s0.y; v.z *= s1.x; v.w *= s1.y;
                        mqa_warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
                        half2 h0p = __floats2half2_rn(v.x, v.y);
                        half2 h1p = __floats2half2_rn(v.z, v.w);
                        uint2 packed = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&h0p),
                            *reinterpret_cast<const uint32_t*>(&h1p));
                        *reinterpret_cast<uint2*>(dst_h + col) = packed;
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    if (active_hg) {
        float inv_l0 = 1.0f / sm.l_smem[hg][gid];
        float inv_l1 = 1.0f / sm.l_smem[hg][gid + 8u];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t c0 = d_start + (uint32_t)j * 8u + tid * 2u;
            float cc = 1.0f, ss = 0.0f;
            bool do_rot = (n_rot >= 2u && c0 >= n_nope);
            if (do_rot) {
                uint32_t p = (c0 - n_nope) >> 1;
                float ang = (float)q_pos * powf(freq_base, -2.0f * (float)p / (float)n_rot);
                sincosf(ang, &ss, &cc);
            }
            if (h0 < n_heads) {
                float v0 = o_reg[j][0] * inv_l0;
                float v1 = o_reg[j][1] * inv_l0;
                if (do_rot) { float tmp = v0 * cc + v1 * ss; v1 = -v0 * ss + v1 * cc; v0 = tmp; }
                float* op0 = out + ((size_t)t * n_heads + h0) * 512u + c0;
                op0[0] = v0;
                op0[1] = v1;
            }
            if (h1 < n_heads) {
                float v0 = o_reg[j][2] * inv_l1;
                float v1 = o_reg[j][3] * inv_l1;
                if (do_rot) { float tmp = v0 * cc + v1 * ss; v1 = -v0 * ss + v1 * cc; v0 = tmp; }
                float* op1 = out + ((size_t)t * n_heads + h1) * 512u + c0;
                op1[0] = v0;
                op1[1] = v1;
            }
        }
    }
}

void launch_mqa_flash_mma_prefill(const float* q, const uint16_t* kv_cache, const uint16_t* comp_kv,
                                  const int32_t* topk_sel, const float* sinks, float* out,
                                  uint32_t T, uint32_t start_pos, uint32_t n_heads,
                                  uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                  uint32_t n_rot, float freq_base,
                                  const uint16_t* wo_a_suh, uint16_t* out_xh_f16,
                                  uint32_t kv_ring_cap, uint32_t swa_min_pos) {
    if (T == 0u || n_heads == 0u) return;
    if (T >= 32u) {
        static uint64_t smem_configured_mask = 0ull;
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            uint64_t bit = 1ull << (uint32_t)dev;
            if ((smem_configured_mask & bit) == 0ull) {
                if (cudaFuncSetAttribute(k_ds_mqa_flash_mma_prefill_bq1<false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(MqaBq1Smem)) == cudaSuccess) {
                    smem_configured_mask |= bit;
                }
            }
        }
        k_ds_mqa_flash_mma_prefill_bq1<false><<<dim3((n_heads + 31u) / 32u, T, 1), 256, sizeof(MqaBq1Smem), stream>>>(
            q, kv_cache, comp_kv, topk_sel, sinks, out, T, start_pos, n_heads, sliding_window, n_comp_sel, scale, n_rot, freq_base,
            wo_a_suh, out_xh_f16, nullptr, nullptr, kv_ring_cap, swa_min_pos);
        return;
    }
    k_ds_mqa_flash_mma_prefill<<<dim3((n_heads + 31u) / 32u, T, 1), 256, 0, stream>>>(
        q, kv_cache, comp_kv, topk_sel, sinks, out, T, start_pos, n_heads, sliding_window, n_comp_sel, scale, kv_ring_cap, swa_min_pos);
}

void launch_mqa_sink_attn(const float* q, const uint16_t* kv_cache, const float* sinks, float* out,
                          uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                          uint32_t sliding_window, float scale, cudaStream_t stream,
                          uint32_t n_rot, float freq_base,
                          const uint16_t* wo_a_suh, uint16_t* out_xh_f16,
                          uint32_t kv_ring_cap, uint32_t swa_min_pos) {
    if (head_dim == 512u && n_heads >= 8u) {
        if (T >= 32u) {
            launch_mqa_flash_mma_prefill(
                q, kv_cache, nullptr, nullptr, sinks, out, T, start_pos, n_heads, sliding_window, 0u, scale, stream, n_rot, freq_base,
                wo_a_suh, out_xh_f16, kv_ring_cap, swa_min_pos);
            return;
        }
        k_ds_mqa_sink_attn_8w<<<dim3((n_heads + 7u) / 8u, T, 1), 256, 0, stream>>>(
            q, kv_cache, nullptr, nullptr, sinks, out, T, start_pos, n_heads, sliding_window, 0u, scale,
            nullptr, nullptr, kv_ring_cap, swa_min_pos);
        return;
    }
    k_ds_mqa_sink_attn<<<dim3(n_heads, T, 1), 32, 0, stream>>>(
        q, kv_cache, nullptr, nullptr, sinks, out, T, start_pos, n_heads, head_dim, sliding_window, 0u, scale, kv_ring_cap, swa_min_pos);
}

void launch_mqa_sink_comp_attn(const float* q, const uint16_t* kv_cache, const uint16_t* comp_kv,
                               const int32_t* topk_sel, const float* sinks, float* out,
                               uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                               uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                               uint32_t n_rot, float freq_base,
                               const uint16_t* wo_a_suh, uint16_t* out_xh_f16,
                               uint32_t kv_ring_cap, uint32_t swa_min_pos) {
    if (head_dim == 512u && n_heads >= 8u) {
        if (T >= 32u) {
            launch_mqa_flash_mma_prefill(
                q, kv_cache, comp_kv, topk_sel, sinks, out, T, start_pos, n_heads, sliding_window, n_comp_sel, scale, stream, n_rot, freq_base,
                wo_a_suh, out_xh_f16, kv_ring_cap, swa_min_pos);
            return;
        }
        k_ds_mqa_sink_attn_8w<<<dim3((n_heads + 7u) / 8u, T, 1), 256, 0, stream>>>(
            q, kv_cache, comp_kv, topk_sel, sinks, out, T, start_pos, n_heads, sliding_window, n_comp_sel, scale,
            nullptr, nullptr, kv_ring_cap, swa_min_pos);
        return;
    }
    k_ds_mqa_sink_attn<<<dim3(n_heads, T, 1), 32, 0, stream>>>(
        q, kv_cache, comp_kv, topk_sel, sinks, out, T, start_pos, n_heads, head_dim, sliding_window, n_comp_sel, scale, kv_ring_cap, swa_min_pos);
}

void launch_router_sqrtsoftplus_topk(const float* logits, const float* bias,
                                     int32_t* out_ids, float* out_w,
                                     uint32_t T, uint32_t E, uint32_t top_k,
                                     uint32_t has_bias, float route_scale, cudaStream_t stream,
                                     float router_top_p, uint32_t router_min_k,
                                     const uint8_t* image_mask, const float* bias_vl) {
    k_ds_router_sqrtsoftplus_topk<<<T, 32, 0, stream>>>(
        logits, bias, out_ids, out_w, T, E, top_k, has_bias, route_scale, router_top_p, router_min_k,
        image_mask, bias_vl);
}

void launch_swiglu(const float* gate, const float* up, float* out, uint32_t n, float clamp_val, cudaStream_t stream) {
    k_ds_swiglu<<<(n + 255u) / 256u, 256, 0, stream>>>(gate, up, out, n, clamp_val);
}

void launch_zero(float* dst, uint32_t n, cudaStream_t stream) {
    k_ds_zero<<<(n + 255u) / 256u, 256, 0, stream>>>(dst, n);
}

void launch_argmax(const float* logits, int32_t* out_tok, uint32_t vocab_size, cudaStream_t stream) {
    ArgmaxBuf ab = argmax_scratch().get(stream);
    k_ds_argmax_s1<<<ArgmaxScratch::kBlocks, 256, 0, stream>>>(logits, ab.d_val, ab.d_idx, vocab_size);
    k_ds_argmax_s2<<<1, 64, 0, stream>>>(ab.d_val, ab.d_idx, out_tok, ArgmaxScratch::kBlocks);
}

namespace {

__global__ void k_ds_argmax_batch_val_idx(const float* __restrict__ logits, float* __restrict__ out_val,
                                          int32_t* __restrict__ out_idx, uint32_t B, uint32_t local_V, uint32_t idx_offset) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    const float* row = logits + (size_t)b * local_V;
    float best_v = -1e30f;
    int32_t best_i = 0;
    if ((local_V & 3u) == 0u) {
        uint32_t v4 = local_V >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(row);
        for (uint32_t i = threadIdx.x; i < v4; i += blockDim.x) {
            float4 v = r4[i];
            uint32_t base = i << 2;
            if (v.x > best_v) { best_v = v.x; best_i = (int32_t)(base + 0u); }
            if (v.y > best_v) { best_v = v.y; best_i = (int32_t)(base + 1u); }
            if (v.z > best_v) { best_v = v.z; best_i = (int32_t)(base + 2u); }
            if (v.w > best_v) { best_v = v.w; best_i = (int32_t)(base + 3u); }
        }
    } else {
        for (uint32_t i = threadIdx.x; i < local_V; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = (int32_t)i; }
        }
    }
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0u) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? sv[lane] : -1e30f;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) {
            out_val[b] = v;
            out_idx[b] = idx + (int32_t)idx_offset;
        }
    }
}

__global__ void k_ds_argmax_reduce_ranks(const float* __restrict__ all_vals, const int32_t* __restrict__ all_idxs,
                                         int32_t* __restrict__ out_toks, uint32_t B, uint32_t tp_size) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float best_v = all_vals[b];
    int32_t best_i = all_idxs[b];
    for (uint32_t r = 1u; r < tp_size; ++r) {
        float v = all_vals[(size_t)r * B + b];
        int32_t idx = all_idxs[(size_t)r * B + b];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    out_toks[b] = best_i;
}

__global__ void k_ds_deinterleave_tp_logits(const float* __restrict__ src_ag, float* __restrict__ dst_logits,
                                            uint32_t B, uint32_t tp_size, uint32_t local_V) {
    uint32_t v4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t l4 = local_V >> 2;
    uint32_t b = blockIdx.y;
    uint32_t r = blockIdx.z;
    if (v4 >= l4 || b >= B || r >= tp_size) return;
    size_t src_off = ((size_t)r * B + b) * local_V;
    size_t dst_off = ((size_t)b * tp_size + r) * local_V;
    reinterpret_cast<float4*>(dst_logits + dst_off)[v4] = reinterpret_cast<const float4*>(src_ag + src_off)[v4];
}

}

void launch_argmax_batch_val_idx(const float* logits, float* out_val, int32_t* out_idx,
                                 uint32_t B, uint32_t local_V, uint32_t idx_offset, cudaStream_t stream) {
    if (B == 0u) return;
    k_ds_argmax_batch_val_idx<<<B, 256, 0, stream>>>(logits, out_val, out_idx, B, local_V, idx_offset);
}

void launch_argmax_reduce_ranks(const float* all_vals, const int32_t* all_idxs, int32_t* out_toks,
                                uint32_t B, uint32_t tp_size, cudaStream_t stream) {
    if (B == 0u) return;
    k_ds_argmax_reduce_ranks<<<(B + 31u) / 32u, 32, 0, stream>>>(all_vals, all_idxs, out_toks, B, tp_size);
}

void launch_deinterleave_tp_logits(const float* src_ag, float* dst_logits,
                                   uint32_t B, uint32_t tp_size, uint32_t local_V, cudaStream_t stream) {
    if (B == 0u || local_V == 0u) return;
    uint32_t l4 = local_V >> 2;
    k_ds_deinterleave_tp_logits<<<dim3((l4 + 255u) / 256u, B, tp_size), 256, 0, stream>>>(
        src_ag, dst_logits, B, tp_size, local_V);
}

namespace {

__global__ void k_ds_hc_mean_to_tap(const float* __restrict__ streams, float* __restrict__ dst_taps,
                                    uint32_t T, uint32_t D, uint32_t hc, uint32_t n_taps, uint32_t tap_idx) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (d >= D || t >= T) return;
    float sum = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) {
        sum += streams[((size_t)t * hc + s) * D + d];
    }
    dst_taps[((size_t)t * n_taps + tap_idx) * D + d] = sum / (float)hc;
}

__global__ void k_ds_hc_mean_to_tap_bf16(const uint16_t* __restrict__ streams, float* __restrict__ dst_taps,
                                         uint32_t T, uint32_t D, uint32_t hc, uint32_t n_taps, uint32_t tap_idx) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (d >= D || t >= T) return;
    float sum = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) {
        sum += bf16_bits_to_f32(streams[((size_t)t * hc + s) * D + d]);
    }
    dst_taps[((size_t)t * n_taps + tap_idx) * D + d] = sum / (float)hc;
}

__global__ void k_ds_dspark_kv_ring_write(const float* __restrict__ kv_in, float* __restrict__ kv_ring,
                                          uint32_t count, uint32_t start_pos, uint32_t n_swa, uint32_t head_dim) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t i = blockIdx.y;
    if (d >= head_dim || i >= count) return;
    uint32_t rs = (start_pos + i) % n_swa;
    kv_ring[(size_t)rs * head_dim + d] = kv_in[(size_t)i * head_dim + d];
}

__global__ void k_ds_dspark_mqa_sink_attn(const float* __restrict__ Q, const float* __restrict__ K_ring,
                                          const float* __restrict__ K_blk, const float* __restrict__ sinks,
                                          float* __restrict__ O, uint32_t B, uint32_t n_heads,
                                          uint32_t head_dim, uint32_t anchor_pos, uint32_t n_swa, float scale) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= n_heads || b >= B) return;

    uint32_t ctx_start = (anchor_pos > n_swa) ? (anchor_pos - n_swa) : 0u;
    uint32_t ctx_len = anchor_pos - ctx_start;
    const float* qp = Q + ((size_t)b * n_heads + h) * head_dim;
    float* op = O + ((size_t)b * n_heads + h) * head_dim;

    float qreg[16];
    float acc[16];
    uint32_t n_iters = (head_dim + 31u) >> 5;
    for (uint32_t i = 0; i < n_iters; ++i) {
        uint32_t d = lane + i * 32u;
        qreg[i] = (d < head_dim) ? qp[d] : 0.0f;
        acc[i] = 0.0f;
    }

    float m_max = sinks[h];
    float l_sum = 1.0f;

    for (uint32_t j = 0; j < ctx_len; ++j) {
        uint32_t rs = (ctx_start + j) % n_swa;
        const float* kvp = K_ring + (size_t)rs * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) dot = fmaf(qreg[i], kvp[d], dot);
        }
        float sc = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float w = expf(sc - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = fmaf(acc[i], alpha, w * kvp[d]);
        }
        m_max = m_new;
    }

    for (uint32_t j = 0; j < B; ++j) {
        const float* kvp = K_blk + (size_t)j * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) dot = fmaf(qreg[i], kvp[d], dot);
        }
        float sc = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float w = expf(sc - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = fmaf(acc[i], alpha, w * kvp[d]);
        }
        m_max = m_new;
    }

    float inv_l = 1.0f / l_sum;
    for (uint32_t i = 0; i < n_iters; ++i) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) op[d] = acc[i] * inv_l;
    }
}

__global__ void k_ds_markov_bias_add_bf16_fast(const float* __restrict__ base_logits,
                                               const uint16_t* __restrict__ W1,
                                               const uint16_t* __restrict__ W2,
                                               const int32_t* __restrict__ prev_tok_buf,
                                               float* __restrict__ out_logits,
                                               uint32_t V, uint32_t R, uint32_t V_w1) {
    __shared__ float s_w1[512];
    int32_t prev = prev_tok_buf[0];
    uint32_t pt = (prev >= 0 && (uint32_t)prev < V_w1) ? (uint32_t)prev : 0u;
    const uint16_t* w1p = W1 + (size_t)pt * R;
    for (uint32_t r = threadIdx.x; r < R; r += blockDim.x) {
        s_w1[r] = __uint_as_float((uint32_t)w1p[r] << 16);
    }
    __syncthreads();

    uint32_t sub = threadIdx.x >> 3;
    uint32_t sl = threadIdx.x & 7u;
    uint32_t v = blockIdx.x * 16u + sub;
    if (v >= V) return;

    const uint4* w2p = reinterpret_cast<const uint4*>(W2 + (size_t)v * R);
    uint32_t r8 = R >> 3;
    float acc = 0.0f;
    for (uint32_t i = sl; i < r8; i += 8u) {
        uint4 wv = w2p[i];
        uint32_t rb = i << 3;
        acc = fmaf(s_w1[rb + 0u], __uint_as_float((wv.x & 0xFFFFu) << 16), acc);
        acc = fmaf(s_w1[rb + 1u], __uint_as_float(wv.x & 0xFFFF0000u), acc);
        acc = fmaf(s_w1[rb + 2u], __uint_as_float((wv.y & 0xFFFFu) << 16), acc);
        acc = fmaf(s_w1[rb + 3u], __uint_as_float(wv.y & 0xFFFF0000u), acc);
        acc = fmaf(s_w1[rb + 4u], __uint_as_float((wv.z & 0xFFFFu) << 16), acc);
        acc = fmaf(s_w1[rb + 5u], __uint_as_float(wv.z & 0xFFFF0000u), acc);
        acc = fmaf(s_w1[rb + 6u], __uint_as_float((wv.w & 0xFFFFu) << 16), acc);
        acc = fmaf(s_w1[rb + 7u], __uint_as_float(wv.w & 0xFFFF0000u), acc);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    if (sl == 0u) out_logits[v] = base_logits[v] + acc;
}

__global__ void k_ds_markov_bias_add_bf16(const float* __restrict__ base_logits,
                                          const uint16_t* __restrict__ W1,
                                          const uint16_t* __restrict__ W2,
                                          const int32_t* __restrict__ prev_tok_buf,
                                          float* __restrict__ out_logits,
                                          uint32_t V, uint32_t R, uint32_t V_w1) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v = blockIdx.x * 4u + warp;
    if (v >= V) return;
    int32_t prev = prev_tok_buf[0];
    uint32_t pt = (prev >= 0 && (uint32_t)prev < V_w1) ? (uint32_t)prev : 0u;
    const uint16_t* w1p = W1 + (size_t)pt * R;
    const uint16_t* w2p = W2 + (size_t)v * R;
    float acc = 0.0f;
    for (uint32_t r = lane; r < R; r += 32u) {
        float a = __uint_as_float((uint32_t)w1p[r] << 16);
        float b = __uint_as_float((uint32_t)w2p[r] << 16);
        acc = fmaf(a, b, acc);
    }
    float bias = warp_sum(acc);
    if (lane == 0u) out_logits[v] = base_logits[v] + bias;
}

__global__ void k_ds_markov_bias_argmax_s1_bf16(const float* __restrict__ base_logits,
                                                const uint16_t* __restrict__ W1,
                                                const uint16_t* __restrict__ W2,
                                                const int32_t* __restrict__ prev_tok_buf,
                                                float* __restrict__ out_val,
                                                int32_t* __restrict__ out_idx,
                                                uint32_t V, uint32_t R, uint32_t V_w1) {
    __shared__ float s_w1[512];
    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];
    int32_t prev = prev_tok_buf[0];
    uint32_t pt = (prev >= 0 && (uint32_t)prev < V_w1) ? (uint32_t)prev : 0u;
    const uint16_t* w1p = W1 + (size_t)pt * R;
    for (uint32_t r = threadIdx.x; r < R; r += blockDim.x) {
        s_w1[r] = __uint_as_float((uint32_t)w1p[r] << 16);
    }
    __syncthreads();

    uint32_t sub = threadIdx.x >> 3;
    uint32_t sl = threadIdx.x & 7u;
    uint32_t r8 = R >> 3;
    float best_v = -INFINITY;
    int32_t best_i = 0;

    for (uint32_t v = blockIdx.x * 16u + sub; v < V; v += gridDim.x * 16u) {
        const uint4* w2p = reinterpret_cast<const uint4*>(W2 + (size_t)v * R);
        float acc = 0.0f;
        for (uint32_t i = sl; i < r8; i += 8u) {
            uint4 wv = w2p[i];
            uint32_t rb = i << 3;
            acc = fmaf(s_w1[rb + 0u], __uint_as_float((wv.x & 0xFFFFu) << 16), acc);
            acc = fmaf(s_w1[rb + 1u], __uint_as_float(wv.x & 0xFFFF0000u), acc);
            acc = fmaf(s_w1[rb + 2u], __uint_as_float((wv.y & 0xFFFFu) << 16), acc);
            acc = fmaf(s_w1[rb + 3u], __uint_as_float(wv.y & 0xFFFF0000u), acc);
            acc = fmaf(s_w1[rb + 4u], __uint_as_float((wv.z & 0xFFFFu) << 16), acc);
            acc = fmaf(s_w1[rb + 5u], __uint_as_float(wv.z & 0xFFFF0000u), acc);
            acc = fmaf(s_w1[rb + 6u], __uint_as_float((wv.w & 0xFFFFu) << 16), acc);
            acc = fmaf(s_w1[rb + 7u], __uint_as_float(wv.w & 0xFFFF0000u), acc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        if (sl == 0u) {
            float val = base_logits[v] + acc;
            int32_t vi = (int32_t)v;
            if (val > best_v || (val == best_v && vi < best_i)) {
                best_v = val;
                best_i = vi;
            }
        }
    }
    if (sl == 0u) {
        s_val[sub] = best_v;
        s_idx[sub] = best_i;
    }
    __syncthreads();
    if (threadIdx.x < 16u) {
        float v = s_val[threadIdx.x];
        int32_t idx = s_idx[threadIdx.x];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (threadIdx.x == 0u) {
            out_val[blockIdx.x] = v;
            out_idx[blockIdx.x] = idx;
        }
    }
}

template <uint32_t MAX_S>
__global__ void k_ds_markov_bias_argmax_batched_s1_bf16(
    const float* __restrict__ base_logits,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    const int32_t* __restrict__ markov_toks,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    uint32_t S, uint32_t L, uint32_t step_i,
    uint32_t V, uint32_t R, uint32_t V_w1) {
    __shared__ float s_w1[MAX_S][512];
    __shared__ float s_val[MAX_S][16];
    __shared__ int32_t s_idx[MAX_S][16];

    for (uint32_t s = 0u; s < S; ++s) {
        int32_t prev = markov_toks[(size_t)s * (L + 1u) + step_i];
        uint32_t pt = (prev >= 0 && (uint32_t)prev < V_w1) ? (uint32_t)prev : 0u;
        const uint16_t* w1p = W1 + (size_t)pt * R;
        for (uint32_t r = threadIdx.x; r < R; r += blockDim.x) {
            s_w1[s][r] = __uint_as_float((uint32_t)w1p[r] << 16);
        }
    }
    __syncthreads();

    uint32_t sub = threadIdx.x >> 3;
    uint32_t sl = threadIdx.x & 7u;
    uint32_t r8 = R >> 3;
    float best_v[MAX_S];
    int32_t best_i[MAX_S];
    #pragma unroll
    for (uint32_t s = 0u; s < MAX_S; ++s) {
        best_v[s] = -INFINITY;
        best_i[s] = 0;
    }

    for (uint32_t v = blockIdx.x * 16u + sub; v < V; v += gridDim.x * 16u) {
        const uint4* w2p = reinterpret_cast<const uint4*>(W2 + (size_t)v * R);
        float acc[MAX_S];
        #pragma unroll
        for (uint32_t s = 0u; s < MAX_S; ++s) acc[s] = 0.0f;

        for (uint32_t i = sl; i < r8; i += 8u) {
            uint4 wv = __ldg(w2p + i);
            float f0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
            float f1 = __uint_as_float(wv.x & 0xFFFF0000u);
            float f2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
            float f3 = __uint_as_float(wv.y & 0xFFFF0000u);
            float f4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
            float f5 = __uint_as_float(wv.z & 0xFFFF0000u);
            float f6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
            float f7 = __uint_as_float(wv.w & 0xFFFF0000u);
            uint32_t rb = i << 3;
            #pragma unroll
            for (uint32_t s = 0u; s < MAX_S; ++s) {
                if (s < S) {
                    float a = acc[s];
                    a = fmaf(s_w1[s][rb + 0u], f0, a);
                    a = fmaf(s_w1[s][rb + 1u], f1, a);
                    a = fmaf(s_w1[s][rb + 2u], f2, a);
                    a = fmaf(s_w1[s][rb + 3u], f3, a);
                    a = fmaf(s_w1[s][rb + 4u], f4, a);
                    a = fmaf(s_w1[s][rb + 5u], f5, a);
                    a = fmaf(s_w1[s][rb + 6u], f6, a);
                    a = fmaf(s_w1[s][rb + 7u], f7, a);
                    acc[s] = a;
                }
            }
        }
        #pragma unroll
        for (uint32_t s = 0u; s < MAX_S; ++s) {
            if (s < S) {
                float a = acc[s];
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                if (sl == 0u) {
                    float val = base_logits[((size_t)s * L + step_i) * V + v] + a;
                    int32_t vi = (int32_t)v;
                    if (val > best_v[s] || (val == best_v[s] && vi < best_i[s])) {
                        best_v[s] = val;
                        best_i[s] = vi;
                    }
                }
            }
        }
    }
    if (sl == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < MAX_S; ++s) {
            if (s < S) {
                s_val[s][sub] = best_v[s];
                s_idx[s][sub] = best_i[s];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16u) {
        for (uint32_t s = 0u; s < S; ++s) {
            float v = s_val[s][threadIdx.x];
            int32_t idx = s_idx[s][threadIdx.x];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFu, v, off);
                int32_t oi = __shfl_xor_sync(0xFFFFu, idx, off);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (threadIdx.x == 0u) {
                out_val[(size_t)s * gridDim.x + blockIdx.x] = v;
                out_idx[(size_t)s * gridDim.x + blockIdx.x] = idx;
            }
        }
    }
}

__global__ void k_quantize_bf16_to_i8_rowwise(const uint16_t* __restrict__ src,
                                              int8_t* __restrict__ dst,
                                              float* __restrict__ scales,
                                              uint32_t rows, uint32_t cols) {
    uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (r >= rows) return;
    const uint16_t* sp = src + (size_t)r * cols;
    int8_t* dp = dst + (size_t)r * cols;
    float mx = 0.0f;
    for (uint32_t c = lane; c < cols; c += 32u) {
        float v = __uint_as_float((uint32_t)sp[c] << 16);
        mx = fmaxf(mx, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    float scale = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    if (lane == 0u) scales[r] = scale;
    for (uint32_t c = lane; c < cols; c += 32u) {
        float v = __uint_as_float((uint32_t)sp[c] << 16);
        int q = __float2int_rn(v * inv);
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        dp[c] = (int8_t)q;
    }
}

__device__ __forceinline__ void top2_insert(float v, int32_t idx, float& tv0, int32_t& ti0, float& tv1, int32_t& ti1) {
    if (v > tv0 || (v == tv0 && idx < ti0)) {
        tv1 = tv0; ti1 = ti0;
        tv0 = v;   ti0 = idx;
    } else if (v > tv1 || (v == tv1 && idx < ti1)) {
        tv1 = v;   ti1 = idx;
    }
}

template <uint32_t MAX_S, bool S0_TOP2 = false>
__global__ void k_ds_markov_bias_argmax_batched_s1_i8(
    const float* __restrict__ base_logits,
    const uint16_t* __restrict__ W1,
    const int8_t* __restrict__ W2_i8,
    const float* __restrict__ W2_scale,
    const int32_t* __restrict__ markov_toks,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    uint32_t S, uint32_t L, uint32_t step_i,
    uint32_t V, uint32_t R, uint32_t V_w1, uint32_t share_base) {
    __shared__ float s_w1[MAX_S][512];
    __shared__ int32_t s_w1_i8[MAX_S][128];
    __shared__ float s_w1_sc[MAX_S];
    __shared__ float s_max[4];
    __shared__ float s_val[MAX_S][16];
    __shared__ int32_t s_idx[MAX_S][16];
    __shared__ float s_val2[16];
    __shared__ int32_t s_idx2[16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];

    bool use_dp4a = ((R & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(W2_i8) & 15u) == 0u);
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    for (uint32_t s = 0u; s < S; ++s) {
        int32_t prev = markov_toks[(size_t)s * (L + 1u) + step_i];
        uint32_t pt = (prev >= 0 && (uint32_t)prev < V_w1) ? (uint32_t)prev : 0u;
        const uint16_t* w1p = W1 + (size_t)pt * R;
        float amax = 0.0f;
        for (uint32_t r = threadIdx.x; r < R; r += blockDim.x) {
            float fv = __uint_as_float((uint32_t)w1p[r] << 16);
            s_w1[s][r] = fv;
            amax = fmaxf(amax, fabsf(fv));
        }
        if (use_dp4a) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            if (lane == 0u) s_max[warp] = amax;
            __syncthreads();
            if (threadIdx.x == 0u) {
                float m = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
                s_w1_sc[s] = (m > 0.0f) ? (m / 127.0f) : 0.0f;
            }
            __syncthreads();
            float inv_sc = (s_w1_sc[s] > 0.0f) ? (1.0f / s_w1_sc[s]) : 0.0f;
            uint32_t r4 = R >> 2;
            for (uint32_t i = threadIdx.x; i < r4; i += blockDim.x) {
                uint32_t rb = i << 2;
                int32_t q0 = max(-127, min(127, __float2int_rn(s_w1[s][rb + 0u] * inv_sc)));
                int32_t q1 = max(-127, min(127, __float2int_rn(s_w1[s][rb + 1u] * inv_sc)));
                int32_t q2 = max(-127, min(127, __float2int_rn(s_w1[s][rb + 2u] * inv_sc)));
                int32_t q3 = max(-127, min(127, __float2int_rn(s_w1[s][rb + 3u] * inv_sc)));
                s_w1_i8[s][i] = (int32_t)(((uint32_t)(uint8_t)(int8_t)q0) |
                                          ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                                          ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
                                          ((uint32_t)(uint8_t)(int8_t)q3 << 24));
            }
            __syncthreads();
        }
    }
    if (!use_dp4a) __syncthreads();

    uint32_t sub = threadIdx.x >> 3;
    uint32_t sl = threadIdx.x & 7u;
    float best_v[MAX_S];
    int32_t best_i[MAX_S];
    #pragma unroll
    for (uint32_t s = 0u; s < MAX_S; ++s) {
        best_v[s] = -INFINITY;
        best_i[s] = 0;
    }
    float best2_v = -INFINITY;
    int32_t best2_i = 0;
    float rm = -INFINITY;
    float rl = 0.0f;

    if (use_dp4a) {
        uint32_t r16 = R >> 4;
        for (uint32_t v = blockIdx.x * 16u + sub; v < V; v += gridDim.x * 16u) {
            const uint4* w2p = reinterpret_cast<const uint4*>(W2_i8 + (size_t)v * R);
            int32_t acc[MAX_S];
            #pragma unroll
            for (uint32_t s = 0u; s < MAX_S; ++s) acc[s] = 0;

            for (uint32_t i = sl; i < r16; i += 8u) {
                uint4 wv = __ldg(w2p + i);
                uint32_t rb4 = i << 2;
                #pragma unroll
                for (uint32_t s = 0u; s < MAX_S; ++s) {
                    if (s < S) {
                        int32_t a = acc[s];
                        a = __dp4a((int32_t)wv.x, s_w1_i8[s][rb4 + 0u], a);
                        a = __dp4a((int32_t)wv.y, s_w1_i8[s][rb4 + 1u], a);
                        a = __dp4a((int32_t)wv.z, s_w1_i8[s][rb4 + 2u], a);
                        a = __dp4a((int32_t)wv.w, s_w1_i8[s][rb4 + 3u], a);
                        acc[s] = a;
                    }
                }
            }
            float row_sc = __ldg(W2_scale + v);
            #pragma unroll
            for (uint32_t s = 0u; s < MAX_S; ++s) {
                if (s < S) {
                    int32_t a = acc[s];
                    a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                    a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
                    a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                    if (sl == 0u) {
                        uint32_t bs = share_base ? 0u : s;
                        float val = fmaf((float)a, row_sc * s_w1_sc[s], base_logits[((size_t)bs * L + step_i) * V + v]);
                        int32_t vi = (int32_t)v;
                        if constexpr (S0_TOP2) {
                            if (s == 0u) {
                                top2_insert(val, vi, best_v[0], best_i[0], best2_v, best2_i);
                                if (val > rm) {
                                    rl = (rl > 0.0f) ? (rl * __expf(rm - val) + 1.0f) : 1.0f;
                                    rm = val;
                                } else {
                                    rl += __expf(val - rm);
                                }
                            } else if (val > best_v[s] || (val == best_v[s] && vi < best_i[s])) {
                                best_v[s] = val;
                                best_i[s] = vi;
                            }
                        } else {
                            if (val > best_v[s] || (val == best_v[s] && vi < best_i[s])) {
                                best_v[s] = val;
                                best_i[s] = vi;
                            }
                        }
                    }
                }
            }
        }
    } else {
        uint32_t r8 = R >> 3;
        for (uint32_t v = blockIdx.x * 16u + sub; v < V; v += gridDim.x * 16u) {
            const uint2* w2p = reinterpret_cast<const uint2*>(W2_i8 + (size_t)v * R);
            float acc[MAX_S];
            #pragma unroll
            for (uint32_t s = 0u; s < MAX_S; ++s) acc[s] = 0.0f;

            for (uint32_t i = sl; i < r8; i += 8u) {
                uint2 wv = __ldg(w2p + i);
                float f0 = (float)(int8_t)(wv.x & 0xFFu);
                float f1 = (float)(int8_t)((wv.x >> 8) & 0xFFu);
                float f2 = (float)(int8_t)((wv.x >> 16) & 0xFFu);
                float f3 = (float)(int8_t)((wv.x >> 24) & 0xFFu);
                float f4 = (float)(int8_t)(wv.y & 0xFFu);
                float f5 = (float)(int8_t)((wv.y >> 8) & 0xFFu);
                float f6 = (float)(int8_t)((wv.y >> 16) & 0xFFu);
                float f7 = (float)(int8_t)((wv.y >> 24) & 0xFFu);
                uint32_t rb = i << 3;
                #pragma unroll
                for (uint32_t s = 0u; s < MAX_S; ++s) {
                    if (s < S) {
                        float a = acc[s];
                        a = fmaf(s_w1[s][rb + 0u], f0, a);
                        a = fmaf(s_w1[s][rb + 1u], f1, a);
                        a = fmaf(s_w1[s][rb + 2u], f2, a);
                        a = fmaf(s_w1[s][rb + 3u], f3, a);
                        a = fmaf(s_w1[s][rb + 4u], f4, a);
                        a = fmaf(s_w1[s][rb + 5u], f5, a);
                        a = fmaf(s_w1[s][rb + 6u], f6, a);
                        a = fmaf(s_w1[s][rb + 7u], f7, a);
                        acc[s] = a;
                    }
                }
            }
            float row_sc = __ldg(W2_scale + v);
            #pragma unroll
            for (uint32_t s = 0u; s < MAX_S; ++s) {
                if (s < S) {
                    float a = acc[s];
                    a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                    a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
                    a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                    if (sl == 0u) {
                        uint32_t bs = share_base ? 0u : s;
                        float val = fmaf(a, row_sc, base_logits[((size_t)bs * L + step_i) * V + v]);
                        int32_t vi = (int32_t)v;
                        if constexpr (S0_TOP2) {
                            if (s == 0u) {
                                top2_insert(val, vi, best_v[0], best_i[0], best2_v, best2_i);
                                if (val > rm) {
                                    rl = (rl > 0.0f) ? (rl * __expf(rm - val) + 1.0f) : 1.0f;
                                    rm = val;
                                } else {
                                    rl += __expf(val - rm);
                                }
                            } else if (val > best_v[s] || (val == best_v[s] && vi < best_i[s])) {
                                best_v[s] = val;
                                best_i[s] = vi;
                            }
                        } else {
                            if (val > best_v[s] || (val == best_v[s] && vi < best_i[s])) {
                                best_v[s] = val;
                                best_i[s] = vi;
                            }
                        }
                    }
                }
            }
        }
    }
    if (sl == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < MAX_S; ++s) {
            if (s < S) {
                s_val[s][sub] = best_v[s];
                s_idx[s][sub] = best_i[s];
            }
        }
        if constexpr (S0_TOP2) {
            s_val2[sub] = best2_v;
            s_idx2[sub] = best2_i;
            s_m[sub] = rm;
            s_l[sub] = rl;
        }
    }
    __syncthreads();
    if constexpr (S0_TOP2) {
        if (threadIdx.x == 0u) {
            float bv0 = -INFINITY, bv1 = -INFINITY;
            int32_t bi0 = 0, bi1 = 0;
            float bm = -INFINITY;
            for (uint32_t q = 0u; q < 16u; ++q) {
                if (s_m[q] > bm) bm = s_m[q];
                if (s_val[0][q] > -1e29f) top2_insert(s_val[0][q], s_idx[0][q], bv0, bi0, bv1, bi1);
                if (s_val2[q] > -1e29f) top2_insert(s_val2[q], s_idx2[q], bv0, bi0, bv1, bi1);
            }
            float bl = 0.0f;
            for (uint32_t q = 0u; q < 16u; ++q) {
                if (s_l[q] > 0.0f) bl += s_l[q] * __expf(s_m[q] - bm);
            }
            out_val[blockIdx.x] = bv0;
            out_idx[blockIdx.x] = bi0;
            out_val[3u * (size_t)gridDim.x + blockIdx.x] = bv1;
            out_idx[3u * (size_t)gridDim.x + blockIdx.x] = bi1;
            out_val[4u * (size_t)gridDim.x + blockIdx.x] = bm;
            out_idx[4u * (size_t)gridDim.x + blockIdx.x] = __float_as_int(bl);
            for (uint32_t s = 1u; s < S; ++s) {
                float v = -INFINITY;
                int32_t idx = 0;
                for (uint32_t q = 0u; q < 16u; ++q) {
                    float ov = s_val[s][q];
                    int32_t oi = s_idx[s][q];
                    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                }
                out_val[(size_t)s * gridDim.x + blockIdx.x] = v;
                out_idx[(size_t)s * gridDim.x + blockIdx.x] = idx;
            }
        }
    } else if (threadIdx.x < 16u) {
        for (uint32_t s = 0u; s < S; ++s) {
            float v = s_val[s][threadIdx.x];
            int32_t idx = s_idx[s][threadIdx.x];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFu, v, off);
                int32_t oi = __shfl_xor_sync(0xFFFFu, idx, off);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (threadIdx.x == 0u) {
                out_val[(size_t)s * gridDim.x + blockIdx.x] = v;
                out_idx[(size_t)s * gridDim.x + blockIdx.x] = idx;
            }
        }
    }
}

__global__ void k_ds_argmax_s2_val_idx_batched(const float* __restrict__ in_val, const int32_t* __restrict__ in_idx,
                                               float* __restrict__ out_val, int32_t* __restrict__ out_idx,
                                               uint32_t n_blocks, uint32_t idx_offset) {
    uint32_t s = blockIdx.x;
    uint32_t t = threadIdx.x;
    __shared__ float s_val[128];
    __shared__ int32_t s_idx[128];
    s_val[t] = (t < n_blocks) ? in_val[(size_t)s * n_blocks + t] : -INFINITY;
    s_idx[t] = (t < n_blocks) ? in_idx[(size_t)s * n_blocks + t] : 0;
    __syncthreads();
    for (uint32_t st = 64u; st > 0u; st >>= 1) {
        if (t < st) {
            float ov = s_val[t + st];
            int32_t oi = s_idx[t + st];
            if (ov > s_val[t] || (ov == s_val[t] && oi < s_idx[t])) {
                s_val[t] = ov;
                s_idx[t] = oi;
            }
        }
        __syncthreads();
    }
    if (t == 0u) {
        out_val[s] = s_val[0];
        out_idx[s] = s_idx[0] + (int32_t)idx_offset;
    }
}

__global__ void k_ds_markov_scatter_toks(const int32_t* __restrict__ src_argmax,
                                         int32_t* __restrict__ dst_markov_toks,
                                         uint32_t S, uint32_t L, uint32_t step_i) {
    uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < S) {
        dst_markov_toks[(size_t)s * (L + 1u) + step_i + 1u] = src_argmax[s];
    }
}

}

void launch_quantize_bf16_to_i8_rowwise(const uint16_t* src_bf16, int8_t* dst_i8, float* dst_scale,
                                        uint32_t rows, uint32_t cols, cudaStream_t stream) {
    if (rows == 0u || cols == 0u) return;
    k_quantize_bf16_to_i8_rowwise<<<(rows + 3u) / 4u, 128, 0, stream>>>(src_bf16, dst_i8, dst_scale, rows, cols);
}

void launch_markov_bias_argmax_i8_batched(const float* base_logits, const uint16_t* w1_bf16,
                                          const int8_t* w2_i8, const float* w2_scale,
                                          const int32_t* markov_toks, float* out_val, int32_t* out_idx,
                                          uint32_t S, uint32_t L, uint32_t step_i,
                                          uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                          cudaStream_t stream, uint32_t w1_vocab_size, bool share_base) {
    if (S == 0u || S > 8u || vocab_size == 0u) return;
    uint32_t v_w1 = (w1_vocab_size > 0u) ? w1_vocab_size : vocab_size;
    uint32_t sb = share_base ? 1u : 0u;
    constexpr uint32_t nblk = 96u;
    auto ab = argmax_scratch().get(stream);
    if (S == 1u) {
        k_ds_markov_bias_argmax_batched_s1_i8<1u><<<nblk, 128, 0, stream>>>(
            base_logits, w1_bf16, w2_i8, w2_scale, markov_toks, ab.d_val, ab.d_idx, S, L, step_i, vocab_size, rank, v_w1, sb);
    } else if (S <= 2u) {
        k_ds_markov_bias_argmax_batched_s1_i8<2u><<<nblk, 128, 0, stream>>>(
            base_logits, w1_bf16, w2_i8, w2_scale, markov_toks, ab.d_val, ab.d_idx, S, L, step_i, vocab_size, rank, v_w1, sb);
    } else if (S <= 4u) {
        k_ds_markov_bias_argmax_batched_s1_i8<4u><<<nblk, 128, 0, stream>>>(
            base_logits, w1_bf16, w2_i8, w2_scale, markov_toks, ab.d_val, ab.d_idx, S, L, step_i, vocab_size, rank, v_w1, sb);
    } else {
        k_ds_markov_bias_argmax_batched_s1_i8<8u><<<nblk, 128, 0, stream>>>(
            base_logits, w1_bf16, w2_i8, w2_scale, markov_toks, ab.d_val, ab.d_idx, S, L, step_i, vocab_size, rank, v_w1, sb);
    }
    k_ds_argmax_s2_val_idx_batched<<<S, 128, 0, stream>>>(ab.d_val, ab.d_idx, out_val, out_idx, nblk, idx_offset);
}

__device__ __forceinline__ void top3_insert(float v, int32_t idx, float (&tv)[3], int32_t (&ti)[3]) {
    if (v > tv[0] || (v == tv[0] && idx < ti[0])) {
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = tv[0]; ti[1] = ti[0];
        tv[0] = v;     ti[0] = idx;
    } else if (v > tv[1] || (v == tv[1] && idx < ti[1])) {
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = v;     ti[1] = idx;
    } else if (v > tv[2] || (v == tv[2] && idx < ti[2])) {
        tv[2] = v;     ti[2] = idx;
    }
}

__global__ void k_ds_markov_bias_top3_s1_i8(
    const float* __restrict__ base_logits,
    const uint16_t* __restrict__ W1,
    const int8_t* __restrict__ W2_i8,
    const float* __restrict__ W2_scale,
    const int32_t* __restrict__ markov_toks,
    float* __restrict__ out_val4,
    int32_t* __restrict__ out_idx4,
    uint32_t V, uint32_t R, uint32_t V_w1) {
    __shared__ float s_w1[512];
    __shared__ int32_t s_w1_i8[128];
    __shared__ float s_w1_sc;
    __shared__ float s_max[4];
    __shared__ float s_tv[16][3];
    __shared__ int32_t s_ti[16][3];
    __shared__ float s_m[16];
    __shared__ float s_l[16];

    bool use_dp4a = ((R & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(W2_i8) & 15u) == 0u);
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    int32_t prev = markov_toks[0];
    uint32_t pt = (prev >= 0 && (uint32_t)prev < V_w1) ? (uint32_t)prev : 0u;
    const uint16_t* w1p = W1 + (size_t)pt * R;
    float amax = 0.0f;
    for (uint32_t r = threadIdx.x; r < R; r += blockDim.x) {
        float fv = __uint_as_float((uint32_t)w1p[r] << 16);
        s_w1[r] = fv;
        amax = fmaxf(amax, fabsf(fv));
    }
    if (use_dp4a) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        if (lane == 0u) s_max[warp] = amax;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float m = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            s_w1_sc = (m > 0.0f) ? (m / 127.0f) : 0.0f;
        }
        __syncthreads();
        float inv_sc = (s_w1_sc > 0.0f) ? (1.0f / s_w1_sc) : 0.0f;
        uint32_t r4 = R >> 2;
        for (uint32_t i = threadIdx.x; i < r4; i += blockDim.x) {
            uint32_t rb = i << 2;
            int32_t q0 = max(-127, min(127, __float2int_rn(s_w1[rb + 0u] * inv_sc)));
            int32_t q1 = max(-127, min(127, __float2int_rn(s_w1[rb + 1u] * inv_sc)));
            int32_t q2 = max(-127, min(127, __float2int_rn(s_w1[rb + 2u] * inv_sc)));
            int32_t q3 = max(-127, min(127, __float2int_rn(s_w1[rb + 3u] * inv_sc)));
            s_w1_i8[i] = (int32_t)(((uint32_t)(uint8_t)(int8_t)q0) |
                                   ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                                   ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
                                   ((uint32_t)(uint8_t)(int8_t)q3 << 24));
        }
    }
    __syncthreads();

    uint32_t sub = threadIdx.x >> 3;
    uint32_t sl = threadIdx.x & 7u;
    float tv[3] = {-INFINITY, -INFINITY, -INFINITY};
    int32_t ti[3] = {0, 0, 0};
    float rm = -INFINITY;
    float rl = 0.0f;

    if (use_dp4a) {
        uint32_t r16 = R >> 4;
        float w1_sc = s_w1_sc;
        for (uint32_t v = blockIdx.x * 16u + sub; v < V; v += gridDim.x * 16u) {
            const uint4* w2p = reinterpret_cast<const uint4*>(W2_i8 + (size_t)v * R);
            int32_t a = 0;
            for (uint32_t i = sl; i < r16; i += 8u) {
                uint4 wv = __ldg(w2p + i);
                uint32_t rb4 = i << 2;
                a = __dp4a((int32_t)wv.x, s_w1_i8[rb4 + 0u], a);
                a = __dp4a((int32_t)wv.y, s_w1_i8[rb4 + 1u], a);
                a = __dp4a((int32_t)wv.z, s_w1_i8[rb4 + 2u], a);
                a = __dp4a((int32_t)wv.w, s_w1_i8[rb4 + 3u], a);
            }
            float row_sc = __ldg(W2_scale + v);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
            if (sl == 0u) {
                float val = fmaf((float)a, row_sc * w1_sc, base_logits[v]);
                top3_insert(val, (int32_t)v, tv, ti);
                if (val > rm) {
                    rl = (rl > 0.0f) ? (rl * __expf(rm - val) + 1.0f) : 1.0f;
                    rm = val;
                } else {
                    rl += __expf(val - rm);
                }
            }
        }
    } else {
        uint32_t r8 = R >> 3;
        for (uint32_t v = blockIdx.x * 16u + sub; v < V; v += gridDim.x * 16u) {
            const uint2* w2p = reinterpret_cast<const uint2*>(W2_i8 + (size_t)v * R);
            float a = 0.0f;
            for (uint32_t i = sl; i < r8; i += 8u) {
                uint2 wv = __ldg(w2p + i);
                uint32_t rb = i << 3;
                a = fmaf(s_w1[rb + 0u], (float)(int8_t)(wv.x & 0xFFu), a);
                a = fmaf(s_w1[rb + 1u], (float)(int8_t)((wv.x >> 8) & 0xFFu), a);
                a = fmaf(s_w1[rb + 2u], (float)(int8_t)((wv.x >> 16) & 0xFFu), a);
                a = fmaf(s_w1[rb + 3u], (float)(int8_t)((wv.x >> 24) & 0xFFu), a);
                a = fmaf(s_w1[rb + 4u], (float)(int8_t)(wv.y & 0xFFu), a);
                a = fmaf(s_w1[rb + 5u], (float)(int8_t)((wv.y >> 8) & 0xFFu), a);
                a = fmaf(s_w1[rb + 6u], (float)(int8_t)((wv.y >> 16) & 0xFFu), a);
                a = fmaf(s_w1[rb + 7u], (float)(int8_t)((wv.y >> 24) & 0xFFu), a);
            }
            float row_sc = __ldg(W2_scale + v);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
            if (sl == 0u) {
                float val = fmaf(a, row_sc, base_logits[v]);
                top3_insert(val, (int32_t)v, tv, ti);
                if (val > rm) {
                    rl = (rl > 0.0f) ? (rl * __expf(rm - val) + 1.0f) : 1.0f;
                    rm = val;
                } else {
                    rl += __expf(val - rm);
                }
            }
        }
    }
    if (sl == 0u) {
        s_tv[sub][0] = tv[0]; s_tv[sub][1] = tv[1]; s_tv[sub][2] = tv[2];
        s_ti[sub][0] = ti[0]; s_ti[sub][1] = ti[1]; s_ti[sub][2] = ti[2];
        s_m[sub] = rm;
        s_l[sub] = rl;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv[3] = {-INFINITY, -INFINITY, -INFINITY};
        int32_t bi[3] = {0, 0, 0};
        float bm = -INFINITY;
        for (uint32_t s = 0u; s < 16u; ++s) {
            if (s_m[s] > bm) bm = s_m[s];
            for (int k = 0; k < 3; ++k) {
                if (s_tv[s][k] > -1e29f) top3_insert(s_tv[s][k], s_ti[s][k], bv, bi);
            }
        }
        float bl = 0.0f;
        for (uint32_t s = 0u; s < 16u; ++s) {
            if (s_l[s] > 0.0f) bl += s_l[s] * __expf(s_m[s] - bm);
        }
        for (int k = 0; k < 3; ++k) {
            out_val4[(size_t)k * gridDim.x + blockIdx.x] = bv[k];
            out_idx4[(size_t)k * gridDim.x + blockIdx.x] = bi[k];
        }
        out_val4[3u * (size_t)gridDim.x + blockIdx.x] = bm;
        out_idx4[3u * (size_t)gridDim.x + blockIdx.x] = __float_as_int(bl);
    }
}

__global__ void k_ds_markov_top3_s2(const float* __restrict__ in_val4, const int32_t* __restrict__ in_idx4,
                                    float* __restrict__ out_val4, int32_t* __restrict__ out_idx4,
                                    uint32_t n_blocks, uint32_t idx_offset) {
    if (threadIdx.x != 0u) return;
    float bv[3] = {-INFINITY, -INFINITY, -INFINITY};
    int32_t bi[3] = {0, 0, 0};
    float bm = -INFINITY;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        float m = in_val4[3u * (size_t)n_blocks + b];
        if (m > bm) bm = m;
        for (int k = 0; k < 3; ++k) {
            float v = in_val4[(size_t)k * n_blocks + b];
            int32_t id = in_idx4[(size_t)k * n_blocks + b] + (int32_t)idx_offset;
            if (v > -1e29f) top3_insert(v, id, bv, bi);
        }
    }
    float bl = 0.0f;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        float m = in_val4[3u * (size_t)n_blocks + b];
        float l = __int_as_float(in_idx4[3u * (size_t)n_blocks + b]);
        if (l > 0.0f) bl += l * __expf(m - bm);
    }
    for (int k = 0; k < 3; ++k) {
        out_val4[k] = bv[k];
        out_idx4[k] = bi[k];
    }
    out_val4[3] = bm;
    out_idx4[3] = __float_as_int(bl);
}

__global__ void k_ds_markov_top3_reduce_ranks(const float* __restrict__ val_ag,
                                              const int32_t* __restrict__ idx_ag,
                                              int32_t* __restrict__ dst_markov_toks,
                                              float* __restrict__ dst_probs3,
                                              uint32_t L, uint32_t tp_size) {
    if (threadIdx.x != 0u) return;
    float bv[3] = {-INFINITY, -INFINITY, -INFINITY};
    int32_t bi[3] = {0, 0, 0};
    float bm = -INFINITY;
    for (uint32_t r = 0u; r < tp_size; ++r) {
        float m = val_ag[r * 4u + 3u];
        if (m > bm) bm = m;
        for (int k = 0; k < 3; ++k) {
            float v = val_ag[r * 4u + (uint32_t)k];
            int32_t id = idx_ag[r * 4u + (uint32_t)k];
            if (v > -1e29f) top3_insert(v, id, bv, bi);
        }
    }
    float bl = 0.0f;
    for (uint32_t r = 0u; r < tp_size; ++r) {
        float m = val_ag[r * 4u + 3u];
        float l = __int_as_float(idx_ag[r * 4u + 3u]);
        if (l > 0.0f) bl += l * __expf(m - bm);
    }
    float inv_l = (bl > 0.0f) ? (1.0f / bl) : 0.0f;
    for (uint32_t b = 0u; b < 3u; ++b) {
        dst_markov_toks[(size_t)b * (L + 1u) + 1u] = bi[b];
        dst_probs3[b] = (bv[b] > -1e29f) ? (__expf(bv[b] - bm) * inv_l) : 0.0f;
    }
}

void launch_markov_bias_top3_i8(const float* base_logits_row0, const uint16_t* w1_bf16,
                                const int8_t* w2_i8, const float* w2_scale,
                                const int32_t* markov_toks,
                                float* out_val4, int32_t* out_idx4,
                                uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                cudaStream_t stream, uint32_t w1_vocab_size) {
    if (vocab_size == 0u) return;
    uint32_t v_w1 = (w1_vocab_size > 0u) ? w1_vocab_size : vocab_size;
    constexpr uint32_t nblk = 96u;
    auto ab = argmax_scratch().get(stream);
    k_ds_markov_bias_top3_s1_i8<<<nblk, 128, 0, stream>>>(
        base_logits_row0, w1_bf16, w2_i8, w2_scale, markov_toks, ab.d_val, ab.d_idx, vocab_size, rank, v_w1);
    k_ds_markov_top3_s2<<<1, 32, 0, stream>>>(ab.d_val, ab.d_idx, out_val4, out_idx4, nblk, idx_offset);
}

void launch_markov_top3_reduce_ranks(const float* val_ag, const int32_t* idx_ag,
                                     int32_t* dst_markov_toks, float* dst_probs3,
                                     uint32_t L, uint32_t tp_size, cudaStream_t stream) {
    k_ds_markov_top3_reduce_ranks<<<1, 32, 0, stream>>>(val_ag, idx_ag, dst_markov_toks, dst_probs3, L, tp_size);
}

__global__ void k_ds_markov_step1_tree_s2(const float* __restrict__ in_val5, const int32_t* __restrict__ in_idx5,
                                          float* __restrict__ out_val5, int32_t* __restrict__ out_idx5,
                                          uint32_t n_blocks, uint32_t idx_offset) {
    if (threadIdx.x != 0u) return;
    float bv0 = -INFINITY, bv1 = -INFINITY;
    int32_t bi0 = 0, bi1 = 0;
    float bm = -INFINITY;
    float s1v = -INFINITY, s2v = -INFINITY;
    int32_t s1i = 0, s2i = 0;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        float m = in_val5[4u * (size_t)n_blocks + b];
        if (m > bm) bm = m;
        float v0 = in_val5[b];
        int32_t i0 = in_idx5[b] + (int32_t)idx_offset;
        if (v0 > -1e29f) top2_insert(v0, i0, bv0, bi0, bv1, bi1);
        float v3 = in_val5[3u * (size_t)n_blocks + b];
        int32_t i3 = in_idx5[3u * (size_t)n_blocks + b] + (int32_t)idx_offset;
        if (v3 > -1e29f) top2_insert(v3, i3, bv0, bi0, bv1, bi1);
        float v1 = in_val5[(size_t)n_blocks + b];
        int32_t i1 = in_idx5[(size_t)n_blocks + b] + (int32_t)idx_offset;
        if (v1 > s1v || (v1 == s1v && i1 < s1i)) { s1v = v1; s1i = i1; }
        float v2 = in_val5[2u * (size_t)n_blocks + b];
        int32_t i2 = in_idx5[2u * (size_t)n_blocks + b] + (int32_t)idx_offset;
        if (v2 > s2v || (v2 == s2v && i2 < s2i)) { s2v = v2; s2i = i2; }
    }
    float bl = 0.0f;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        float m = in_val5[4u * (size_t)n_blocks + b];
        float l = __int_as_float(in_idx5[4u * (size_t)n_blocks + b]);
        if (l > 0.0f) bl += l * __expf(m - bm);
    }
    out_val5[0] = bv0; out_idx5[0] = bi0;
    out_val5[1] = s1v; out_idx5[1] = s1i;
    out_val5[2] = s2v; out_idx5[2] = s2i;
    out_val5[3] = bv1; out_idx5[3] = bi1;
    out_val5[4] = bm;  out_idx5[4] = __float_as_int(bl);
}

__global__ void k_ds_markov_step1_tree_reduce_ranks(const float* __restrict__ val_ag,
                                                    const int32_t* __restrict__ idx_ag,
                                                    int32_t* __restrict__ dst_markov_toks,
                                                    float* __restrict__ dst_probs_p1,
                                                    uint32_t L, uint32_t tp_size) {
    if (threadIdx.x != 0u) return;
    float bv0 = -INFINITY, bv1 = -INFINITY;
    int32_t bi0 = 0, bi1 = 0;
    float bm = -INFINITY;
    float s1v = -INFINITY, s2v = -INFINITY;
    int32_t s1i = 0, s2i = 0;
    for (uint32_t r = 0u; r < tp_size; ++r) {
        float m = val_ag[r * 5u + 4u];
        if (m > bm) bm = m;
        float v0 = val_ag[r * 5u + 0u];
        int32_t i0 = idx_ag[r * 5u + 0u];
        if (v0 > -1e29f) top2_insert(v0, i0, bv0, bi0, bv1, bi1);
        float v3 = val_ag[r * 5u + 3u];
        int32_t i3 = idx_ag[r * 5u + 3u];
        if (v3 > -1e29f) top2_insert(v3, i3, bv0, bi0, bv1, bi1);
        float v1 = val_ag[r * 5u + 1u];
        int32_t i1 = idx_ag[r * 5u + 1u];
        if (v1 > s1v || (v1 == s1v && i1 < s1i)) { s1v = v1; s1i = i1; }
        float v2 = val_ag[r * 5u + 2u];
        int32_t i2 = idx_ag[r * 5u + 2u];
        if (v2 > s2v || (v2 == s2v && i2 < s2i)) { s2v = v2; s2i = i2; }
    }
    float bl = 0.0f;
    for (uint32_t r = 0u; r < tp_size; ++r) {
        float m = val_ag[r * 5u + 4u];
        float l = __int_as_float(idx_ag[r * 5u + 4u]);
        if (l > 0.0f) bl += l * __expf(m - bm);
    }
    float inv_l = (bl > 0.0f) ? (1.0f / bl) : 0.0f;
    dst_markov_toks[0u * (size_t)(L + 1u) + 2u] = bi0;
    dst_markov_toks[1u * (size_t)(L + 1u) + 2u] = s1i;
    dst_markov_toks[2u * (size_t)(L + 1u) + 2u] = s2i;
    dst_markov_toks[3u * (size_t)(L + 1u) + 2u] = bi1;
    dst_probs_p1[0] = (bv0 > -1e29f) ? (__expf(bv0 - bm) * inv_l) : 0.0f;
    dst_probs_p1[1] = (bv1 > -1e29f) ? (__expf(bv1 - bm) * inv_l) : 0.0f;
}

void launch_markov_bias_step1_tree_i8(const float* base_logits, const uint16_t* w1_bf16,
                                      const int8_t* w2_i8, const float* w2_scale,
                                      const int32_t* markov_toks,
                                      float* out_val5, int32_t* out_idx5,
                                      uint32_t L, uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                      cudaStream_t stream, uint32_t w1_vocab_size) {
    if (vocab_size == 0u) return;
    uint32_t v_w1 = (w1_vocab_size > 0u) ? w1_vocab_size : vocab_size;
    constexpr uint32_t nblk = 96u;
    auto ab = argmax_scratch().get(stream);
    k_ds_markov_bias_argmax_batched_s1_i8<4u, true><<<nblk, 128, 0, stream>>>(
        base_logits, w1_bf16, w2_i8, w2_scale, markov_toks, ab.d_val, ab.d_idx, 3u, L, 1u, vocab_size, rank, v_w1, 1u);
    k_ds_markov_step1_tree_s2<<<1, 32, 0, stream>>>(ab.d_val, ab.d_idx, out_val5, out_idx5, nblk, idx_offset);
}

void launch_markov_step1_tree_reduce_ranks(const float* val_ag, const int32_t* idx_ag,
                                           int32_t* dst_markov_toks, float* dst_probs_p1,
                                           uint32_t L, uint32_t tp_size, cudaStream_t stream) {
    k_ds_markov_step1_tree_reduce_ranks<<<1, 32, 0, stream>>>(val_ag, idx_ag, dst_markov_toks, dst_probs_p1, L, tp_size);
}

void launch_hc_mean_to_tap(const float* streams, float* dst_taps, uint32_t T, uint32_t D,
                           uint32_t hc, uint32_t n_taps, uint32_t tap_idx, cudaStream_t stream) {
    k_ds_hc_mean_to_tap<<<dim3((D + 255u) / 256u, T, 1), 256, 0, stream>>>(streams, dst_taps, T, D, hc, n_taps, tap_idx);
}

void launch_hc_mean_to_tap(const uint16_t* streams, float* dst_taps, uint32_t T, uint32_t D,
                           uint32_t hc, uint32_t n_taps, uint32_t tap_idx, cudaStream_t stream) {
    k_ds_hc_mean_to_tap_bf16<<<dim3((D + 255u) / 256u, T, 1), 256, 0, stream>>>(streams, dst_taps, T, D, hc, n_taps, tap_idx);
}

void launch_dspark_kv_ring_write(const float* kv_in, float* kv_ring, uint32_t count,
                                 uint32_t start_pos, uint32_t n_swa, uint32_t head_dim, cudaStream_t stream) {
    k_ds_dspark_kv_ring_write<<<dim3((head_dim + 255u) / 256u, count, 1), 256, 0, stream>>>(kv_in, kv_ring, count, start_pos, n_swa, head_dim);
}

void launch_dspark_mqa_sink_attn(const float* q, const float* kv_ring, const float* kv_blk,
                                 const float* sinks, float* out, uint32_t B, uint32_t n_heads,
                                 uint32_t head_dim, uint32_t anchor_pos, uint32_t n_swa,
                                 float scale, cudaStream_t stream) {
    k_ds_dspark_mqa_sink_attn<<<dim3(n_heads, B, 1), 32, 0, stream>>>(q, kv_ring, kv_blk, sinks, out, B, n_heads, head_dim, anchor_pos, n_swa, scale);
}

void launch_markov_bias_add_bf16(const float* base_logits, const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                                 const int32_t* prev_tok_buf, float* out_logits,
                                 uint32_t vocab_size, uint32_t rank, cudaStream_t stream,
                                 uint32_t w1_vocab_size) {
    uint32_t v_w1 = w1_vocab_size ? w1_vocab_size : vocab_size;
    if (rank <= 512u && (rank & 7u) == 0u && ((reinterpret_cast<uintptr_t>(w2_bf16) & 15u) == 0u)) {
        k_ds_markov_bias_add_bf16_fast<<<(vocab_size + 15u) / 16u, 128, 0, stream>>>(
            base_logits, w1_bf16, w2_bf16, prev_tok_buf, out_logits, vocab_size, rank, v_w1);
        return;
    }
    k_ds_markov_bias_add_bf16<<<(vocab_size + 3u) / 4u, 128, 0, stream>>>(base_logits, w1_bf16, w2_bf16, prev_tok_buf, out_logits, vocab_size, rank, v_w1);
}

void launch_markov_bias_argmax_bf16(const float* base_logits, const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                                    const int32_t* prev_tok_buf, float* out_val, int32_t* out_idx,
                                    uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                    cudaStream_t stream, uint32_t w1_vocab_size) {
    uint32_t v_w1 = w1_vocab_size ? w1_vocab_size : vocab_size;
    if (rank <= 512u && (rank & 7u) == 0u && ((reinterpret_cast<uintptr_t>(w2_bf16) & 15u) == 0u)) {
        ArgmaxBuf ab = argmax_scratch().get(stream);
        k_ds_markov_bias_argmax_s1_bf16<<<ArgmaxScratch::kBlocks, 128, 0, stream>>>(
            base_logits, w1_bf16, w2_bf16, prev_tok_buf, ab.d_val, ab.d_idx, vocab_size, rank, v_w1);
        k_ds_argmax_s2_val_idx<<<1, 64, 0, stream>>>(ab.d_val, ab.d_idx, out_val, out_idx, ArgmaxScratch::kBlocks, idx_offset);
        return;
    }
    throw std::runtime_error("launch_markov_bias_argmax_bf16 requires rank <= 512, rank % 8 == 0, and 16-byte aligned w2_bf16");
}

void launch_markov_bias_argmax_bf16_batched(const float* base_logits, const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                                            const int32_t* markov_toks, float* out_val, int32_t* out_idx,
                                            uint32_t S, uint32_t L, uint32_t step_i,
                                            uint32_t vocab_size, uint32_t rank, uint32_t idx_offset,
                                            cudaStream_t stream, uint32_t w1_vocab_size) {
    if (S == 0u) return;
    uint32_t v_w1 = w1_vocab_size ? w1_vocab_size : vocab_size;
    if (S <= ArgmaxScratch::kMaxBatch && rank <= 512u && (rank & 7u) == 0u && ((reinterpret_cast<uintptr_t>(w2_bf16) & 15u) == 0u)) {
        ArgmaxBuf ab = argmax_scratch().get(stream);
        uint32_t nblk = ArgmaxScratch::kBatchedBlocks;
        if (S == 1u) {
            k_ds_markov_bias_argmax_batched_s1_bf16<1u><<<nblk, 128, 0, stream>>>(
                base_logits, w1_bf16, w2_bf16, markov_toks, ab.d_val, ab.d_idx, S, L, step_i, vocab_size, rank, v_w1);
        } else if (S <= 2u) {
            k_ds_markov_bias_argmax_batched_s1_bf16<2u><<<nblk, 128, 0, stream>>>(
                base_logits, w1_bf16, w2_bf16, markov_toks, ab.d_val, ab.d_idx, S, L, step_i, vocab_size, rank, v_w1);
        } else if (S <= 4u) {
            k_ds_markov_bias_argmax_batched_s1_bf16<4u><<<nblk, 128, 0, stream>>>(
                base_logits, w1_bf16, w2_bf16, markov_toks, ab.d_val, ab.d_idx, S, L, step_i, vocab_size, rank, v_w1);
        } else {
            k_ds_markov_bias_argmax_batched_s1_bf16<8u><<<nblk, 128, 0, stream>>>(
                base_logits, w1_bf16, w2_bf16, markov_toks, ab.d_val, ab.d_idx, S, L, step_i, vocab_size, rank, v_w1);
        }
        k_ds_argmax_s2_val_idx_batched<<<S, 128, 0, stream>>>(ab.d_val, ab.d_idx, out_val, out_idx, nblk, idx_offset);
        return;
    }
    for (uint32_t s = 0u; s < S; ++s) {
        launch_markov_bias_argmax_bf16(
            base_logits + ((size_t)s * L + step_i) * vocab_size, w1_bf16, w2_bf16,
            markov_toks + (size_t)s * (L + 1u) + step_i, out_val + s, out_idx + s,
            vocab_size, rank, idx_offset, stream, v_w1);
    }
}

void launch_markov_scatter_toks(const int32_t* src_argmax, int32_t* dst_markov_toks,
                                uint32_t S, uint32_t L, uint32_t step_i, cudaStream_t stream) {
    if (S == 0u) return;
    k_ds_markov_scatter_toks<<<(S + 31u) / 32u, 32, 0, stream>>>(src_argmax, dst_markov_toks, S, L, step_i);
}

namespace {

__global__ void k_ds_rope_partial_batched(float* X, const int32_t* d_positions, uint32_t B,
                                          uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                                          uint32_t n_rot, uint32_t inverse, float freq_base) {
    uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t b = blockIdx.z;
    if (pair >= (n_rot >> 1) || h >= n_heads || b >= B) return;
    float pos = (float)d_positions[b];
    float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)n_rot);
    float c = cosf(theta);
    float s = sinf(theta);
    if (inverse) s = -s;
    float* p = X + ((size_t)b * n_heads + h) * head_dim + n_nope + pair * 2u;
    float x0 = p[0], x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

__global__ void k_ds_kv_write_batched(const float* __restrict__ kv_norm, float* __restrict__ kv_cache,
                                      const int32_t* __restrict__ d_slots, const int32_t* __restrict__ d_positions,
                                      uint32_t B, uint32_t max_seq_len, uint32_t head_dim) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (d >= head_dim || b >= B) return;
    size_t slot = (size_t)d_slots[b];
    size_t pos = (size_t)kv_ring_pos((uint32_t)d_positions[b], max_seq_len);
    kv_cache[(slot * (size_t)max_seq_len + pos) * (size_t)head_dim + d] = kv_norm[(size_t)b * head_dim + d];
}

__global__ void k_ds_mqa_sink_attn_batched(const float* __restrict__ Q, const uint16_t* __restrict__ kv_cache,
                                           const float* __restrict__ sinks, float* __restrict__ out,
                                           const int32_t* __restrict__ d_slots, const int32_t* __restrict__ d_positions,
                                           uint32_t B, uint32_t max_seq_len, uint32_t n_heads, uint32_t head_dim,
                                           uint32_t sliding_window, float scale) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= n_heads || b >= B) return;

    uint32_t slot = (uint32_t)d_slots[b];
    uint32_t q_pos = (uint32_t)d_positions[b];
    uint32_t win_start = (sliding_window > 0u && q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    const __half* slot_kv = reinterpret_cast<const __half*>(kv_cache + (size_t)slot * (size_t)max_seq_len * (size_t)head_dim);
    const float* qp = Q + ((size_t)b * n_heads + h) * head_dim;
    float* op = out + ((size_t)b * n_heads + h) * head_dim;

    float q_reg[16];
    float acc_reg[16];
    uint32_t n_it = (head_dim + 31u) >> 5;
    for (uint32_t i = 0; i < n_it; ++i) {
        uint32_t d = i * 32u + lane;
        q_reg[i] = (d < head_dim) ? qp[d] : 0.0f;
        acc_reg[i] = 0.0f;
    }

    float m = sinks[h];
    float l = 1.0f;
    for (uint32_t j = win_start; j <= q_pos; ++j) {
        const __half* kvp = slot_kv + (size_t)kv_ring_pos(j, max_seq_len) * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < n_it; ++i) {
            uint32_t d = i * 32u + lane;
            if (d < head_dim) dot = fmaf(q_reg[i], __half2float(kvp[d]), dot);
        }
        float sc = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m, sc);
        float alpha = expf(m - m_new);
        float beta = expf(sc - m_new);
        l = fmaf(l, alpha, beta);
        for (uint32_t i = 0; i < n_it; ++i) {
            uint32_t d = i * 32u + lane;
            if (d < head_dim) acc_reg[i] = fmaf(acc_reg[i], alpha, beta * __half2float(kvp[d]));
        }
        m = m_new;
    }
    float inv_l = 1.0f / l;
    for (uint32_t i = 0; i < n_it; ++i) {
        uint32_t d = i * 32u + lane;
        if (d < head_dim) op[d] = acc_reg[i] * inv_l;
    }
}

}

void launch_rope_partial_batched(float* x, const int32_t* d_positions, uint32_t B,
                                 uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                                 uint32_t n_rot, uint32_t inverse, float freq_base, cudaStream_t stream) {
    uint32_t pairs = n_rot >> 1;
    if (pairs == 0u || B == 0u) return;
    uint32_t tpb = pairs < 32u ? pairs : 32u;
    k_ds_rope_partial_batched<<<dim3((pairs + tpb - 1u) / tpb, n_heads, B), tpb, 0, stream>>>(
        x, d_positions, B, n_heads, head_dim, n_nope, n_rot, inverse, freq_base);
}

void launch_kv_write_batched(const float* kv_norm, float* kv_cache,
                             const int32_t* d_slots, const int32_t* d_positions,
                             uint32_t B, uint32_t max_seq_len, uint32_t head_dim, cudaStream_t stream) {
    if (B == 0u) return;
    k_ds_kv_write_batched<<<dim3((head_dim + 255u) / 256u, B, 1), 256, 0, stream>>>(
        kv_norm, kv_cache, d_slots, d_positions, B, max_seq_len, head_dim);
}

void launch_mqa_sink_attn_batched(const float* q, const uint16_t* kv_cache, const float* sinks, float* out,
                                  const int32_t* d_slots, const int32_t* d_positions,
                                  uint32_t B, uint32_t max_seq_len, uint32_t n_heads, uint32_t head_dim,
                                  uint32_t sliding_window, float scale, cudaStream_t stream) {
    if (B == 0u) return;
    k_ds_mqa_sink_attn_batched<<<dim3(n_heads, B, 1), 32, 0, stream>>>(
        q, kv_cache, sinks, out, d_slots, d_positions, B, max_seq_len, n_heads, head_dim, sliding_window, scale);
}

namespace {

__global__ void k_ds_rope_partial_dpos(float* X, const int32_t* d_pos_slot, uint32_t T, uint32_t pos_stride,
                                       uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                                       uint32_t n_rot, uint32_t inverse, float freq_base,
                                       const int32_t* __restrict__ d_tree_pos) {
    uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t t = blockIdx.z;
    if (pair >= (n_rot >> 1) || h >= n_heads || t >= T) return;
    uint32_t start_pos = (uint32_t)d_pos_slot[0];
    float pos = (d_tree_pos != nullptr) ? (float)d_tree_pos[t] : (float)(start_pos + t * pos_stride);
    float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)n_rot);
    float c = cosf(theta);
    float s = sinf(theta);
    if (inverse) s = -s;
    float* p = X + ((size_t)t * n_heads + h) * head_dim + n_nope + pair * 2u;
    float x0 = p[0];
    float x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

__global__ void k_ds_kv_write_dpos(const float* __restrict__ src, float* __restrict__ kv_cache,
                                   const int32_t* __restrict__ d_pos_slot, uint32_t T,
                                   uint32_t max_seq_len, uint32_t head_dim) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (d >= head_dim || t >= T) return;
    uint32_t start_pos = (uint32_t)d_pos_slot[0];
    size_t slot = (size_t)(uint32_t)d_pos_slot[1];
    size_t pos = (size_t)kv_ring_pos(start_pos + t, max_seq_len);
    kv_cache[(slot * (size_t)max_seq_len + pos) * (size_t)head_dim + d] =
        src[(size_t)t * head_dim + d];
}

__global__ void k_ds_comp_group_reduce_dpos(const float* __restrict__ raw_kv_base,
                                            const float* __restrict__ raw_score_base,
                                            const float* __restrict__ norm_w,
                                            float* __restrict__ out_comp_kv,
                                            const int32_t* __restrict__ d_pos_slot,
                                            uint32_t T, uint32_t max_new, uint32_t max_seq_len,
                                            uint32_t ratio, uint32_t head_dim, float eps,
                                            const int32_t* __restrict__ d_tree_pos,
                                            const int32_t* __restrict__ d_tree_parent) {
    uint32_t b = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (b >= max_new) return;
    uint32_t start_pos = (uint32_t)d_pos_slot[0];
    uint32_t slot = (uint32_t)d_pos_slot[1];
    float* out = out_comp_kv + (size_t)b * head_dim;

    if (d_tree_pos != nullptr && d_tree_parent != nullptr && ratio <= 8u) {
        if (b >= T) {
            for (uint32_t d = lane; d < head_dim; d += 32u) out[d] = 0.0f;
            return;
        }
        uint32_t q_pos = (uint32_t)d_tree_pos[b];
        if (((q_pos + 1u) % ratio) != 0u) {
            for (uint32_t d = lane; d < head_dim; d += 32u) out[d] = 0.0f;
            return;
        }
        size_t slot_base = (size_t)slot * (size_t)max_seq_len;
        if (ratio == 1u) {
            const float* raw_kv = raw_kv_base + (slot_base + (size_t)kv_ring_pos(start_pos + b, max_seq_len)) * (size_t)head_dim;
            float ss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                float acc = raw_kv[d];
                out[d] = acc;
                ss = fmaf(acc, acc, ss);
            }
            float inv = rsqrtf(warp_sum(ss) / (float)head_dim + eps);
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                out[d] = out[d] * inv * norm_w[d];
            }
            return;
        }
        uint32_t raw_idxs[8];
        int32_t cur = (int32_t)b;
        for (int r = (int)ratio - 1; r >= 0; --r) {
            if (cur >= 0) {
                raw_idxs[r] = kv_ring_pos(start_pos + (uint32_t)cur, max_seq_len);
                cur = d_tree_parent[cur];
            } else {
                uint32_t steps_before_anchor = (uint32_t)((int)ratio - 1 - r) - (q_pos - start_pos);
                raw_idxs[r] = kv_ring_pos(start_pos - steps_before_anchor, max_seq_len);
            }
        }
        float ss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float mx = -1e30f;
            for (uint32_t r = 0; r < ratio; ++r) {
                float sc = raw_score_base[(slot_base + (size_t)raw_idxs[r]) * (size_t)head_dim + d];
                if (sc > mx) mx = sc;
            }
            float denom = 0.0f;
            float acc = 0.0f;
            for (uint32_t r = 0; r < ratio; ++r) {
                size_t roff = (slot_base + (size_t)raw_idxs[r]) * (size_t)head_dim + d;
                float w = expf(raw_score_base[roff] - mx);
                denom += w;
                acc = fmaf(w, raw_kv_base[roff], acc);
            }
            acc /= denom;
            out[d] = acc;
            ss = fmaf(acc, acc, ss);
        }
        float inv = rsqrtf(warp_sum(ss) / (float)head_dim + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            out[d] = out[d] * inv * norm_w[d];
        }
        return;
    }

    uint32_t first_blk = start_pos / ratio;
    uint32_t total_blk = (start_pos + T) / ratio;
    uint32_t n_new = (total_blk > first_blk) ? (total_blk - first_blk) : 0u;
    if (b >= n_new) {
        for (uint32_t d = lane; d < head_dim; d += 32u) out[d] = 0.0f;
        return;
    }
    size_t slot_base = (size_t)slot * (size_t)max_seq_len;
    uint32_t base_pos = (first_blk + b) * ratio;
    float ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float acc = 0.0f;
        if (ratio == 1u) {
            size_t roff = (slot_base + (size_t)kv_ring_pos(base_pos, max_seq_len)) * (size_t)head_dim + d;
            acc = raw_kv_base[roff];
        } else {
            float mx = -1e30f;
            for (uint32_t r = 0; r < ratio; ++r) {
                size_t roff = (slot_base + (size_t)kv_ring_pos(base_pos + r, max_seq_len)) * (size_t)head_dim + d;
                float sc = raw_score_base[roff];
                if (sc > mx) mx = sc;
            }
            float denom = 0.0f;
            for (uint32_t r = 0; r < ratio; ++r) {
                size_t roff = (slot_base + (size_t)kv_ring_pos(base_pos + r, max_seq_len)) * (size_t)head_dim + d;
                float w = expf(raw_score_base[roff] - mx);
                denom += w;
                acc = fmaf(w, raw_kv_base[roff], acc);
            }
            acc /= denom;
        }
        out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    float inv = rsqrtf(warp_sum(ss) / (float)head_dim + eps);
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        out[d] = out[d] * inv * norm_w[d];
    }
}

__global__ void k_ds_comp_scatter_rope_dpos(const float* __restrict__ new_kv,
                                            const float* __restrict__ new_ik,
                                            uint16_t* __restrict__ dst_comp_kv_base,
                                            uint16_t* __restrict__ dst_comp_ik_base,
                                            const int32_t* __restrict__ d_pos_slot,
                                            uint32_t T, uint32_t max_new, uint32_t max_comp,
                                            uint32_t ratio, uint32_t head_dim, uint32_t idx_dim,
                                            uint32_t n_rot, float freq_base,
                                            const int32_t* __restrict__ comp_bt = nullptr,
                                            uint32_t max_blocks_per_slot = 0u) {
    uint32_t b = blockIdx.y;
    if (b >= max_new) return;
    uint32_t start_pos = (uint32_t)d_pos_slot[0];
    uint32_t slot = (uint32_t)d_pos_slot[1];
    uint32_t first_blk = start_pos / ratio;
    uint32_t total_blk = (start_pos + T) / ratio;
    uint32_t n_new = (total_blk > first_blk) ? (total_blk - first_blk) : 0u;
    if (b >= n_new) return;

    uint32_t blk = first_blk + b;
    float pos = (float)(blk * ratio);
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = 64u / ratio;
    if (slot_bt && (blk / epb) >= max_blocks_per_slot) return;
    size_t row = slot_bt ? (size_t)csa2_map_paged_row(slot_bt, blk, epb) : ((size_t)slot * max_comp + blk);

    uint32_t kv_nope = (head_dim > n_rot) ? (head_dim - n_rot) : 0u;
    if (d < head_dim) {
        const float* skv = new_kv + (size_t)b * head_dim;
        uint16_t* dkv = dst_comp_kv_base + row * head_dim;
        float val;
        if (n_rot >= 2u && d >= kv_nope) {
            uint32_t rel = d - kv_nope;
            uint32_t pair = rel >> 1;
            float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)n_rot);
            float c = cosf(theta);
            float s = sinf(theta);
            float x0 = skv[kv_nope + pair * 2u];
            float x1 = skv[kv_nope + pair * 2u + 1u];
            val = (rel & 1u) ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        } else {
            val = skv[d];
        }
        dkv[d] = __half_as_ushort(__float2half(val));
    }

    uint32_t ik_nope = (idx_dim > n_rot) ? (idx_dim - n_rot) : 0u;
    if (d < idx_dim) {
        const float* sik = new_ik + (size_t)b * idx_dim;
        uint16_t* dik = dst_comp_ik_base + row * idx_dim;
        float ik_val;
        if (n_rot >= 2u && d >= ik_nope) {
            uint32_t rel = d - ik_nope;
            uint32_t pair = rel >> 1;
            float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)n_rot);
            float c = cosf(theta);
            float s = sinf(theta);
            float x0 = sik[ik_nope + pair * 2u];
            float x1 = sik[ik_nope + pair * 2u + 1u];
            ik_val = (rel & 1u) ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        } else {
            ik_val = sik[d];
        }
        dik[d] = __half_as_ushort(__float2half_rn(ik_val));
    }
}

__global__ void k_ds_indexer_score_topk_dpos(const float* idx_q, const uint16_t* comp_ik_base, const float* idx_w,
                                             float* scratch_scores, int32_t* out_topk,
                                             const int32_t* d_pos_slot, uint32_t T, uint32_t max_comp,
                                             uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio,
                                             uint32_t sliding_window, uint32_t top_k, float iw_scale,
                                             const int32_t* __restrict__ d_tree_pos,
                                             const uint8_t* __restrict__ d_tree_mask,
                                             const int32_t* __restrict__ comp_bt = nullptr,
                                             uint32_t max_blocks_per_slot = 0u) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    if (t >= T) return;
    uint32_t start_pos = (uint32_t)d_pos_slot[0];
    uint32_t slot = (uint32_t)d_pos_slot[1];
    uint32_t q_pos = (d_tree_pos != nullptr) ? (uint32_t)d_tree_pos[t] : (start_pos + t);
    (void)sliding_window;

    __shared__ int32_t s_tree_blks[8];
    uint32_t prefix_blks = start_pos / ratio;
    uint32_t n_elig = 0u;
    bool has_tree_map = (d_tree_pos != nullptr && d_tree_mask != nullptr && (uint32_t)d_pos_slot[2] + 1u < T);
    if (has_tree_map) {
        uint32_t k_main = (uint32_t)d_pos_slot[2];
        uint32_t mask = (uint32_t)d_tree_mask[t];
        uint32_t n_tb = 0u;
        for (uint32_t j = 0u; j < T && j < 8u; ++j) {
            if (!((mask >> j) & 1u)) continue;
            uint32_t jp = (uint32_t)d_tree_pos[j];
            if (ratio == 1u) {
                if (tid == 0u) s_tree_blks[n_tb] = (int32_t)(start_pos + j);
                ++n_tb;
            } else if (((jp + 1u) % ratio) == 0u) {
                if (tid == 0u) s_tree_blks[n_tb] = (int32_t)((j <= k_main) ? (jp / ratio) : (prefix_blks + 4u + j));
                ++n_tb;
            }
        }
        __syncthreads();
        n_elig = prefix_blks + n_tb;
    } else {
        uint32_t n_comp = (start_pos + T) / ratio;
        n_elig = (q_pos + 1u) / ratio;
        if (n_elig > n_comp) n_elig = n_comp;
    }

    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = (slot_bt && ratio > 0u) ? (64u / ratio) : 0u;
    int32_t* dst = out_topk + (size_t)t * top_k;
    if (n_elig <= top_k) {
        for (uint32_t k = tid; k < top_k; k += blockDim.x) {
            if (k < n_elig) {
                int32_t logical_idx = (has_tree_map && k >= prefix_blks) ? s_tree_blks[k - prefix_blks] : (int32_t)k;
                dst[k] = (logical_idx >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)logical_idx, epb) : -1;
            } else {
                dst[k] = -1;
            }
        }
        return;
    }

    const uint16_t* comp_ik = slot_bt ? comp_ik_base : (comp_ik_base + (size_t)slot * max_comp * idx_dim);
    float* sc_buf = scratch_scores + (size_t)t * max_comp;
    const float* qp = idx_q + (size_t)t * n_idx_head * idx_dim;
    const float* wp = idx_w + (size_t)t * n_idx_head;

    if (idx_dim == 128u && n_idx_head <= 64u) {
        __shared__ __half s_q[64][128];
        __shared__ float s_w[64];
        uint32_t q_elems = n_idx_head * 128u;
        for (uint32_t i = tid; i < q_elems; i += blockDim.x) {
            s_q[i >> 7][i & 127u] = __float2half(qp[i]);
        }
        if (tid < n_idx_head) s_w[tid] = wp[tid] * iw_scale;
        __syncthreads();

        for (uint32_t c = warp; c < n_elig; c += 8u) {
            uint32_t src_blk = (has_tree_map && c >= prefix_blks) ? (uint32_t)s_tree_blks[c - prefix_blks] : c;
            uint32_t phys_blk = csa2_map_paged_row(slot_bt, src_blk, epb);
            const uint16_t* kp = comp_ik + (size_t)phys_blk * 128u;
            float k0 = __half2float(__ushort_as_half(kp[lane]));
            float k1 = __half2float(__ushort_as_half(kp[lane + 32u]));
            float k2 = __half2float(__ushort_as_half(kp[lane + 64u]));
            float k3 = __half2float(__ushort_as_half(kp[lane + 96u]));
            float tot = 0.0f;
            for (uint32_t h = 0; h < n_idx_head; ++h) {
                const __half* qh = s_q[h];
                float dot = fmaf(__half2float(qh[lane]), k0,
                            fmaf(__half2float(qh[lane + 32u]), k1,
                            fmaf(__half2float(qh[lane + 64u]), k2,
                                 __half2float(qh[lane + 96u]) * k3)));
                float s = warp_sum(dot);
                if (lane == 0u && s > 0.0f) tot = fmaf(s_w[h], s, tot);
            }
            if (lane == 0u) sc_buf[c] = tot;
        }
    } else {
        for (uint32_t c = warp; c < n_elig; c += 8u) {
            uint32_t src_blk = (has_tree_map && c >= prefix_blks) ? (uint32_t)s_tree_blks[c - prefix_blks] : c;
            uint32_t phys_blk = csa2_map_paged_row(slot_bt, src_blk, epb);
            const uint16_t* kp = comp_ik + (size_t)phys_blk * idx_dim;
            float tot = 0.0f;
            for (uint32_t h = 0; h < n_idx_head; ++h) {
                const float* qh = qp + (size_t)h * idx_dim;
                float dot = 0.0f;
                for (uint32_t d = lane; d < idx_dim; d += 32u) dot = fmaf(qh[d], __half2float(__ushort_as_half(kp[d])), dot);
                float s = warp_sum(dot);
                if (lane == 0u && s > 0.0f) tot = fmaf(wp[h] * iw_scale, s, tot);
            }
            if (lane == 0u) sc_buf[c] = tot;
        }
    }
    __syncthreads();

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    for (uint32_t k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (uint32_t c = tid; c < n_elig; c += blockDim.x) {
            float v = sc_buf[c];
            if (v > best_v) { best_v = v; best_i = (int32_t)c; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_val[warp] = best_v; s_idx[warp] = best_i; }
        __syncthreads();
        if (tid == 0u) {
            float bv = -1e30f;
            int32_t bi = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_val[w] > bv) { bv = s_val[w]; bi = s_idx[w]; }
            }
            int32_t logical_idx = (has_tree_map && bi >= 0 && (uint32_t)bi >= prefix_blks) ? s_tree_blks[(uint32_t)bi - prefix_blks] : bi;
            dst[k] = (logical_idx >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)logical_idx, epb) : -1;
            if (bi >= 0) sc_buf[bi] = -1e30f;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void apply_rope_64_warp_reg(
    float& r14, float& r15, uint32_t lane, float pos, float freq_base, bool inverse) {
    uint32_t is_odd = lane & 1u;
    uint32_t p0 = lane >> 1;
    uint32_t p1 = 16u + (lane >> 1);
    float th0 = pos * powf(freq_base, -2.0f * (float)p0 / 64.0f);
    float th1 = pos * powf(freq_base, -2.0f * (float)p1 / 64.0f);
    float s0, c0, s1, c1;
    sincosf(th0, &s0, &c0);
    sincosf(th1, &s1, &c1);
    if (inverse) { s0 = -s0; s1 = -s1; }
    float o14 = __shfl_xor_sync(0xFFFFFFFFu, r14, 1);
    float o15 = __shfl_xor_sync(0xFFFFFFFFu, r15, 1);
    r14 = is_odd ? fmaf(o14, s0, r14 * c0) : fmaf(r14, c0, -o14 * s0);
    r15 = is_odd ? fmaf(o15, s1, r15 * c1) : fmaf(r15, c1, -o15 * s1);
}

template <bool FP8_KV = false>
__global__ void k_ds_mqa_sink_attn_8w_dpos(const float* __restrict__ Q,
                                           const void* __restrict__ kv_cache_base,
                                           const void* __restrict__ comp_kv_base,
                                           const int32_t* __restrict__ topk_sel,
                                           const float* __restrict__ sinks,
                                           float* __restrict__ out,
                                           const int32_t* __restrict__ d_pos_slot,
                                           uint32_t T, uint32_t max_seq_len, uint32_t max_comp,
                                           uint32_t ratio, uint32_t n_heads,
                                           uint32_t sliding_window, uint32_t n_comp_sel, float scale,
                                           uint32_t n_rot, float freq_base,
                                           const float* __restrict__ kv_scales_base = nullptr,
                                           const float* __restrict__ comp_scales_base = nullptr) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h = blockIdx.x * 8u + warp;
    uint32_t t = blockIdx.y;
    if (t >= T) return;

    uint32_t start_pos = (uint32_t)d_pos_slot[0];
    uint32_t slot = (uint32_t)d_pos_slot[1];
    uint32_t q_pos = start_pos + t;
    uint32_t win_start = (sliding_window > 0u && q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    bool valid_h = (h < n_heads);

    const uint32_t kv_ring_cap = max_seq_len;
    const void* kv_cache = FP8_KV
        ? static_cast<const void*>(static_cast<const uint8_t*>(kv_cache_base) + (size_t)slot * (size_t)kv_ring_cap * 512u)
        : static_cast<const void*>(static_cast<const uint16_t*>(kv_cache_base) + (size_t)slot * (size_t)kv_ring_cap * 512u);
    const void* comp_kv = (comp_kv_base && ratio > 0u)
        ? (FP8_KV
            ? static_cast<const void*>(static_cast<const uint8_t*>(comp_kv_base) + (size_t)slot * (size_t)max_comp * 512u)
            : static_cast<const void*>(static_cast<const uint16_t*>(comp_kv_base) + (size_t)slot * (size_t)max_comp * 512u))
        : nullptr;
    const float* kv_scales = (FP8_KV && kv_scales_base) ? (kv_scales_base + (size_t)slot * (size_t)max_seq_len * 8u) : nullptr;
    const float* comp_scales = (FP8_KV && comp_scales_base && ratio > 0u) ? (comp_scales_base + (size_t)slot * (size_t)max_comp * 8u) : nullptr;
    uint32_t total_comp = (ratio > 0u) ? ((start_pos + T) / ratio) : 0u;

    float q_reg[16];
    float acc_reg[16];
    if (valid_h) {
        const float* qp = Q + ((size_t)t * n_heads + h) * 512u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            q_reg[i] = qp[i * 32u + lane];
            acc_reg[i] = 0.0f;
        }
        if (n_rot == 64u && freq_base > 0.0f) {
            apply_rope_64_warp_reg(q_reg[14], q_reg[15], lane, (float)q_pos, freq_base, false);
        }
    }
    float m = valid_h ? sinks[h] : 0.0f;
    float l = 1.0f;

    __shared__ alignas(16) float s_kv[8][512];
    __shared__ int32_t s_valid[8];

    if (comp_kv && topk_sel && n_comp_sel > 0u && total_comp > 0u) {
        const int32_t* sel = topk_sel + (size_t)t * n_comp_sel;
        for (uint32_t base = 0; base < n_comp_sel; base += 8u) {
            uint32_t cnt = min(8u, n_comp_sel - base);
            if (threadIdx.x < 8u) {
                s_valid[threadIdx.x] = (threadIdx.x < cnt) ? sel[base + threadIdx.x] : -1;
            }
            __syncthreads();
            int32_t my_c = s_valid[warp];
            if (my_c >= 0) {
                load_kv_row_to_smem_512<FP8_KV>(comp_kv, comp_scales, (uint32_t)my_c, s_kv[warp], lane);
            }
            __syncthreads();
            if (valid_h) {
                float sc[8];
                float m_blk = m;
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    if (j < cnt && s_valid[j] >= 0) {
                        const float* kvp = s_kv[j];
                        float dot = 0.0f;
                        #pragma unroll
                        for (uint32_t i = 0; i < 16u; ++i) dot = fmaf(q_reg[i], kvp[i * 32u + lane], dot);
                        float s_val = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
                        sc[j] = s_val;
                        m_blk = fmaxf(m_blk, s_val);
                    } else {
                        sc[j] = -1e30f;
                    }
                }
                float alpha = __expf(m - m_blk);
                l *= alpha;
                #pragma unroll
                for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] *= alpha;
                float w[8];
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    float wj = (j < cnt && s_valid[j] >= 0) ? __expf(sc[j] - m_blk) : 0.0f;
                    w[j] = wj;
                    l += wj;
                }
                m = m_blk;
                for (uint32_t j = 0; j < cnt; ++j) {
                    float wj = w[j];
                    if (wj == 0.0f) continue;
                    const float* kvp = s_kv[j];
                    #pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] = fmaf(wj, kvp[i * 32u + lane], acc_reg[i]);
                }
            }
            __syncthreads();
        }
    }

    uint32_t win_len = q_pos - win_start + 1u;
    for (uint32_t base = 0; base < win_len; base += 8u) {
        uint32_t cnt = min(8u, win_len - base);
        if (warp < cnt) {
            load_kv_row_to_smem_512<FP8_KV>(kv_cache, kv_scales, kv_ring_pos(win_start + base + warp, kv_ring_cap), s_kv[warp], lane);
        }
        __syncthreads();
        if (valid_h) {
            float sc[8];
            float m_blk = m;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                if (j < cnt) {
                    const float* kvp = s_kv[j];
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i) dot = fmaf(q_reg[i], kvp[i * 32u + lane], dot);
                    float s_val = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
                    sc[j] = s_val;
                    m_blk = fmaxf(m_blk, s_val);
                } else {
                    sc[j] = -1e30f;
                }
            }
            float alpha = __expf(m - m_blk);
            l *= alpha;
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] *= alpha;
            float w[8];
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                float wj = (j < cnt) ? __expf(sc[j] - m_blk) : 0.0f;
                w[j] = wj;
                l += wj;
            }
            m = m_blk;
            for (uint32_t j = 0; j < cnt; ++j) {
                float wj = w[j];
                const float* kvp = s_kv[j];
                #pragma unroll
                for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] = fmaf(wj, kvp[i * 32u + lane], acc_reg[i]);
            }
        }
        __syncthreads();
    }

    if (valid_h) {
        float inv_l = 1.0f / l;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] *= inv_l;
        if (n_rot == 64u && freq_base > 0.0f) {
            apply_rope_64_warp_reg(acc_reg[14], acc_reg[15], lane, (float)q_pos, freq_base, true);
        }
        float* op = out + ((size_t)t * n_heads + h) * 512u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) op[i * 32u + lane] = acc_reg[i];
    }
}

static constexpr uint32_t kMqaSplitS = 4u;

template <bool BATCHED, bool FP8_KV = false, uint32_t SPLIT_S = kMqaSplitS>
__global__ void k_ds_mqa_sink_attn_splitkv_impl(const float* __restrict__ Q,
                                                const void* __restrict__ kv_cache_base,
                                                const void* __restrict__ comp_kv_base,
                                                const int32_t* __restrict__ topk_sel,
                                                const float* __restrict__ sinks,
                                                float* __restrict__ out_part,
                                                float* __restrict__ ml_part,
                                                const int32_t* __restrict__ d_pos_or_ps,
                                                const int32_t* __restrict__ d_slots,
                                                uint32_t T, uint32_t max_seq_len, uint32_t max_comp,
                                                uint32_t ratio, uint32_t n_heads,
                                                uint32_t sliding_window, uint32_t n_comp_sel, float scale,
                                                uint32_t n_rot, float freq_base,
                                                const float* __restrict__ kv_scales_base = nullptr,
                                                const float* __restrict__ comp_scales_base = nullptr) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h = blockIdx.x * 8u + warp;
    uint32_t t = blockIdx.y;
    uint32_t s = blockIdx.z;
    if (t >= T) return;

    uint32_t q_pos = BATCHED ? (uint32_t)d_pos_or_ps[t] : ((uint32_t)d_pos_or_ps[0] + t);
    uint32_t slot = BATCHED ? (uint32_t)d_slots[t] : (uint32_t)d_pos_or_ps[1];
    uint32_t win_start = (sliding_window > 0u && q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    bool valid_h = (h < n_heads);

    const uint32_t kv_ring_cap = max_seq_len;
    const void* kv_cache = FP8_KV
        ? static_cast<const void*>(static_cast<const uint8_t*>(kv_cache_base) + (size_t)slot * (size_t)kv_ring_cap * 512u)
        : static_cast<const void*>(static_cast<const uint16_t*>(kv_cache_base) + (size_t)slot * (size_t)kv_ring_cap * 512u);
    const void* comp_kv = (comp_kv_base && ratio > 0u)
        ? (FP8_KV
            ? static_cast<const void*>(static_cast<const uint8_t*>(comp_kv_base) + (size_t)slot * (size_t)max_comp * 512u)
            : static_cast<const void*>(static_cast<const uint16_t*>(comp_kv_base) + (size_t)slot * (size_t)max_comp * 512u))
        : nullptr;
    const float* kv_scales = (FP8_KV && kv_scales_base) ? (kv_scales_base + (size_t)slot * (size_t)max_seq_len * 8u) : nullptr;
    const float* comp_scales = (FP8_KV && comp_scales_base && ratio > 0u) ? (comp_scales_base + (size_t)slot * (size_t)max_comp * 8u) : nullptr;
    uint32_t total_comp = (ratio > 0u) ? (BATCHED ? ((q_pos + 1u) / ratio) : (((uint32_t)d_pos_or_ps[0] + T) / ratio)) : 0u;
    uint32_t n_comp_vis = (ratio > 0u) ? min(total_comp, (q_pos + 1u) / ratio) : 0u;
    uint32_t n_comp_active = (comp_kv && topk_sel && n_comp_sel > 0u && n_comp_vis > 0u) ? min(n_comp_sel, n_comp_vis) : 0u;
    uint32_t win_len = q_pos - win_start + 1u;
    uint32_t total_kv = n_comp_active + win_len;

    uint32_t kv_beg, kv_end;
    if (total_kv <= 64u) {
        kv_beg = (s == 0u) ? 0u : total_kv;
        kv_end = total_kv;
    } else {
        uint32_t per = (total_kv + SPLIT_S - 1u) / SPLIT_S;
        kv_beg = s * per;
        kv_end = min(total_kv, kv_beg + per);
    }

    size_t part_idx = ((size_t)s * T + t) * n_heads + h;
    if (kv_beg >= kv_end) {
        if (valid_h && lane == 0u) {
            ml_part[part_idx * 2u + 0u] = -1e30f;
            ml_part[part_idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    float q_reg[16];
    float acc_reg[16];
    if (valid_h) {
        const float* qp = Q + ((size_t)t * n_heads + h) * 512u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            q_reg[i] = qp[i * 32u + lane];
            acc_reg[i] = 0.0f;
        }
        if (n_rot == 64u && freq_base > 0.0f) {
            apply_rope_64_warp_reg(q_reg[14], q_reg[15], lane, (float)q_pos, freq_base, false);
        }
    }
    float m = (s == 0u) ? (valid_h ? sinks[h] : 0.0f) : -1e30f;
    float l = (s == 0u) ? 1.0f : 0.0f;

    __shared__ alignas(16) float s_kv[8][512];
    __shared__ int32_t s_row[8];
    __shared__ uint8_t s_is_comp[8];

    const int32_t* sel = (n_comp_active > 0u) ? (topk_sel + (size_t)t * n_comp_sel) : nullptr;
    for (uint32_t base = kv_beg; base < kv_end; base += 8u) {
        uint32_t cnt = min(8u, kv_end - base);
        if (threadIdx.x < 8u) {
            if (threadIdx.x < cnt) {
                uint32_t gi = base + threadIdx.x;
                if (gi < n_comp_active) {
                    s_row[threadIdx.x] = sel[gi];
                    s_is_comp[threadIdx.x] = 1u;
                } else {
                    s_row[threadIdx.x] = (int32_t)kv_ring_pos(win_start + (gi - n_comp_active), max_seq_len);
                    s_is_comp[threadIdx.x] = 0u;
                }
            } else {
                s_row[threadIdx.x] = -1;
                s_is_comp[threadIdx.x] = 0u;
            }
        }
        __syncthreads();
        int32_t my_r = s_row[warp];
        if (my_r >= 0) {
            const void* base_ptr = s_is_comp[warp] ? comp_kv : kv_cache;
            const float* sc_ptr = s_is_comp[warp] ? comp_scales : kv_scales;
            load_kv_row_to_smem_512<FP8_KV>(base_ptr, sc_ptr, (uint32_t)my_r, s_kv[warp], lane);
        }
        __syncthreads();
        if (valid_h) {
            float sc[8];
            float m_blk = m;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                if (j < cnt && s_row[j] >= 0) {
                    const float* kvp = s_kv[j];
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i) dot = fmaf(q_reg[i], kvp[i * 32u + lane], dot);
                    float s_val = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
                    sc[j] = s_val;
                    m_blk = fmaxf(m_blk, s_val);
                } else {
                    sc[j] = -1e30f;
                }
            }
            if (m_blk > -1e29f) {
                float alpha = (m > -1e29f) ? __expf(m - m_blk) : 0.0f;
                l *= alpha;
                #pragma unroll
                for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] *= alpha;
                float w[8];
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    float wj = (j < cnt && s_row[j] >= 0) ? __expf(sc[j] - m_blk) : 0.0f;
                    w[j] = wj;
                    l += wj;
                }
                m = m_blk;
                for (uint32_t j = 0; j < cnt; ++j) {
                    float wj = w[j];
                    if (wj == 0.0f) continue;
                    const float* kvp = s_kv[j];
                    #pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] = fmaf(wj, kvp[i * 32u + lane], acc_reg[i]);
                }
            }
        }
        __syncthreads();
    }

    if (valid_h) {
        if (lane == 0u) {
            ml_part[part_idx * 2u + 0u] = m;
            ml_part[part_idx * 2u + 1u] = l;
        }
        if (l > 0.0f) {
            float* op = out_part + part_idx * 512u;
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) op[i * 32u + lane] = acc_reg[i];
        }
    }
}

template <bool BATCHED, uint32_t SPLIT_S = kMqaSplitS>
__global__ void k_ds_mqa_splitkv_reduce_impl(const float* __restrict__ out_part,
                                             const float* __restrict__ ml_part,
                                             float* __restrict__ out,
                                             const int32_t* __restrict__ d_pos_or_ps,
                                             uint32_t T, uint32_t n_heads,
                                             uint32_t n_rot, float freq_base,
                                             const int32_t* __restrict__ d_tree_pos = nullptr) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= n_heads || t >= T) return;

    float ms[SPLIT_S], ls[SPLIT_S];
    float m_max = -1e30f;
    #pragma unroll
    for (uint32_t s = 0; s < SPLIT_S; ++s) {
        size_t pidx = ((size_t)s * T + t) * n_heads + h;
        ms[s] = ml_part[pidx * 2u + 0u];
        ls[s] = ml_part[pidx * 2u + 1u];
        if (ls[s] > 0.0f) m_max = fmaxf(m_max, ms[s]);
    }
    float ws[SPLIT_S];
    float l_tot = 0.0f;
    #pragma unroll
    for (uint32_t s = 0; s < SPLIT_S; ++s) {
        ws[s] = (ls[s] > 0.0f) ? expf(ms[s] - m_max) : 0.0f;
        l_tot = fmaf(ws[s], ls[s], l_tot);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    float acc[16];
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) acc[i] = 0.0f;
    #pragma unroll
    for (uint32_t s = 0; s < SPLIT_S; ++s) {
        if (ws[s] > 0.0f) {
            size_t pidx = ((size_t)s * T + t) * n_heads + h;
            const float* sp = out_part + pidx * 512u;
            float w = ws[s];
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) acc[i] = fmaf(w, sp[i * 32u + lane], acc[i]);
        }
    }
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) acc[i] *= inv_l;

    if (n_rot == 64u && freq_base > 0.0f) {
        uint32_t q_pos = BATCHED ? (uint32_t)d_pos_or_ps[t]
                                 : ((d_tree_pos != nullptr) ? (uint32_t)d_tree_pos[t] : ((uint32_t)d_pos_or_ps[0] + t));
        apply_rope_64_warp_reg(acc[14], acc[15], lane, (float)q_pos, freq_base, true);
    }

    float* op = out + ((size_t)t * n_heads + h) * 512u;
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) op[i * 32u + lane] = acc[i];
}

__global__ void k_ds_dspark_mqa_sink_attn_dpos(const float* __restrict__ Q, const float* __restrict__ K_ring_base,
                                               const float* __restrict__ K_blk, const float* __restrict__ sinks,
                                               float* __restrict__ O, const int32_t* __restrict__ d_pos_slot,
                                               uint32_t B, uint32_t n_heads, uint32_t head_dim,
                                               uint32_t n_swa, float scale) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= n_heads || b >= B) return;

    uint32_t anchor_pos = (uint32_t)d_pos_slot[0];
    uint32_t slot = (uint32_t)d_pos_slot[1];
    const float* K_ring = K_ring_base + (size_t)slot * (size_t)n_swa * (size_t)head_dim;

    uint32_t ctx_start = (anchor_pos > n_swa) ? (anchor_pos - n_swa) : 0u;
    uint32_t ctx_len = anchor_pos - ctx_start;
    const float* qp = Q + ((size_t)b * n_heads + h) * head_dim;
    float* op = O + ((size_t)b * n_heads + h) * head_dim;

    float qreg[16];
    float acc[16];
    uint32_t n_iters = (head_dim + 31u) >> 5;
    for (uint32_t i = 0; i < n_iters; ++i) {
        uint32_t d = lane + i * 32u;
        qreg[i] = (d < head_dim) ? qp[d] : 0.0f;
        acc[i] = 0.0f;
    }

    float m_max = sinks[h];
    float l_sum = 1.0f;

    for (uint32_t j = 0; j < ctx_len; ++j) {
        uint32_t rs = (ctx_start + j) % n_swa;
        const float* kvp = K_ring + (size_t)rs * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) dot = fmaf(qreg[i], kvp[d], dot);
        }
        float sc = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float w = expf(sc - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = fmaf(acc[i], alpha, w * kvp[d]);
        }
        m_max = m_new;
    }

    for (uint32_t j = 0; j < B; ++j) {
        const float* kvp = K_blk + (size_t)j * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) dot = fmaf(qreg[i], kvp[d], dot);
        }
        float sc = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float w = expf(sc - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = fmaf(acc[i], alpha, w * kvp[d]);
        }
        m_max = m_new;
    }

    float inv_l = 1.0f / l_sum;
    for (uint32_t i = 0; i < n_iters; ++i) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) op[d] = acc[i] * inv_l;
    }
}

}

void launch_rope_partial_dpos(float* x, const int32_t* d_pos_slot, uint32_t T, uint32_t pos_stride,
                              uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                              uint32_t n_rot, uint32_t inverse, float freq_base, cudaStream_t stream,
                              const int32_t* d_tree_pos) {
    uint32_t pairs = n_rot >> 1;
    if (pairs == 0u || T == 0u) return;
    uint32_t tpb = pairs < 32u ? pairs : 32u;
    k_ds_rope_partial_dpos<<<dim3((pairs + tpb - 1u) / tpb, n_heads, T), tpb, 0, stream>>>(
        x, d_pos_slot, T, pos_stride, n_heads, head_dim, n_nope, n_rot, inverse, freq_base, d_tree_pos);
}

void launch_kv_write_dpos(const float* src, float* kv_cache, const int32_t* d_pos_slot,
                          uint32_t T, uint32_t max_seq_len, uint32_t head_dim, cudaStream_t stream) {
    if (T == 0u) return;
    k_ds_kv_write_dpos<<<dim3((head_dim + 255u) / 256u, T, 1), 256, 0, stream>>>(
        src, kv_cache, d_pos_slot, T, max_seq_len, head_dim);
}

__global__ void k_ds_comp_group_reduce_batched(const float* __restrict__ raw_kv_base,
                                               const float* __restrict__ raw_score_base,
                                               const float* __restrict__ norm_w,
                                               float* __restrict__ out_comp_kv,
                                               const int32_t* __restrict__ slots,
                                               const int32_t* __restrict__ positions,
                                               uint32_t B, uint32_t max_seq_len,
                                               uint32_t ratio, uint32_t head_dim, float eps) {
    uint32_t b = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (b >= B) return;
    uint32_t pos = (uint32_t)positions[b];
    float* out = out_comp_kv + (size_t)b * head_dim;
    if (((pos + 1u) % ratio) != 0u) {
        for (uint32_t d = lane; d < head_dim; d += 32u) out[d] = 0.0f;
        return;
    }
    uint32_t slot = (uint32_t)slots[b];
    uint32_t blk = pos / ratio;
    size_t slot_base = (size_t)slot * (size_t)max_seq_len;
    uint32_t base_pos = blk * ratio;
    float ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float acc = 0.0f;
        if (ratio == 1u) {
            size_t roff = (slot_base + (size_t)kv_ring_pos(base_pos, max_seq_len)) * (size_t)head_dim + d;
            acc = raw_kv_base[roff];
        } else {
            float mx = -1e30f;
            for (uint32_t r = 0; r < ratio; ++r) {
                size_t roff = (slot_base + (size_t)kv_ring_pos(base_pos + r, max_seq_len)) * (size_t)head_dim + d;
                float sc = raw_score_base[roff];
                if (sc > mx) mx = sc;
            }
            float denom = 0.0f;
            for (uint32_t r = 0; r < ratio; ++r) {
                size_t roff = (slot_base + (size_t)kv_ring_pos(base_pos + r, max_seq_len)) * (size_t)head_dim + d;
                float w = expf(raw_score_base[roff] - mx);
                denom += w;
                acc = fmaf(w, raw_kv_base[roff], acc);
            }
            acc /= denom;
        }
        out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    float inv = rsqrtf(warp_sum(ss) / (float)head_dim + eps);
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        out[d] = out[d] * inv * norm_w[d];
    }
}

__global__ void k_ds_comp_scatter_rope_batched(const float* __restrict__ new_kv,
                                               const float* __restrict__ new_ik,
                                               uint16_t* __restrict__ dst_comp_kv_base,
                                               uint16_t* __restrict__ dst_comp_ik_base,
                                               const int32_t* __restrict__ slots,
                                               const int32_t* __restrict__ positions,
                                               uint32_t B, uint32_t max_comp,
                                               uint32_t ratio, uint32_t head_dim, uint32_t idx_dim,
                                               uint32_t n_rot, float freq_base,
                                               const int32_t* __restrict__ comp_bt = nullptr,
                                               uint32_t max_blocks_per_slot = 0u) {
    uint32_t b = blockIdx.y;
    if (b >= B) return;
    uint32_t p = (uint32_t)positions[b];
    if (((p + 1u) % ratio) != 0u) return;
    uint32_t slot = (uint32_t)slots[b];
    uint32_t blk = p / ratio;
    float pos = (float)(blk * ratio);
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = 64u / ratio;
    if (slot_bt && (blk / epb) >= max_blocks_per_slot) return;
    size_t row = slot_bt ? (size_t)csa2_map_paged_row(slot_bt, blk, epb) : ((size_t)slot * max_comp + blk);

    uint32_t kv_nope = (head_dim > n_rot) ? (head_dim - n_rot) : 0u;
    if (d < head_dim) {
        const float* skv = new_kv + (size_t)b * head_dim;
        uint16_t* dkv = dst_comp_kv_base + row * head_dim;
        float val;
        if (n_rot >= 2u && d >= kv_nope) {
            uint32_t rel = d - kv_nope;
            uint32_t pair = rel >> 1;
            float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)n_rot);
            float c = cosf(theta);
            float s = sinf(theta);
            float x0 = skv[kv_nope + pair * 2u];
            float x1 = skv[kv_nope + pair * 2u + 1u];
            val = (rel & 1u) ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        } else {
            val = skv[d];
        }
        dkv[d] = __half_as_ushort(__float2half(val));
    }

    uint32_t ik_nope = (idx_dim > n_rot) ? (idx_dim - n_rot) : 0u;
    if (d < idx_dim) {
        const float* sik = new_ik + (size_t)b * idx_dim;
        uint16_t* dik = dst_comp_ik_base + row * idx_dim;
        float ik_val;
        if (n_rot >= 2u && d >= ik_nope) {
            uint32_t rel = d - ik_nope;
            uint32_t pair = rel >> 1;
            float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)n_rot);
            float c = cosf(theta);
            float s = sinf(theta);
            float x0 = sik[ik_nope + pair * 2u];
            float x1 = sik[ik_nope + pair * 2u + 1u];
            ik_val = (rel & 1u) ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        } else {
            ik_val = sik[d];
        }
        dik[d] = __half_as_ushort(__float2half_rn(ik_val));
    }
}

void launch_comp_group_reduce_dpos(const float* raw_kv_base, const float* raw_score_base, const float* norm_w,
                                   float* out_comp_kv, const int32_t* d_pos_slot,
                                   uint32_t T, uint32_t max_new, uint32_t max_seq_len,
                                   uint32_t ratio, uint32_t head_dim, float eps, cudaStream_t stream,
                                   const int32_t* d_tree_pos, const int32_t* d_tree_parent) {
    if (max_new == 0u) return;
    k_ds_comp_group_reduce_dpos<<<max_new, 32, 0, stream>>>(
        raw_kv_base, raw_score_base, norm_w, out_comp_kv, d_pos_slot, T, max_new, max_seq_len, ratio, head_dim, eps,
        d_tree_pos, d_tree_parent);
}

void launch_comp_scatter_rope_dpos(const float* new_kv, const float* new_ik,
                                   uint16_t* dst_comp_kv_base, uint16_t* dst_comp_ik_base,
                                   const int32_t* d_pos_slot, uint32_t T, uint32_t max_new,
                                   uint32_t max_comp, uint32_t ratio, uint32_t head_dim,
                                   uint32_t idx_dim, uint32_t n_rot, float freq_base, cudaStream_t stream,
                                   const int32_t* comp_bt, uint32_t max_blocks_per_slot) {
    if (max_new == 0u) return;
    uint32_t max_d = head_dim > idx_dim ? head_dim : idx_dim;
    k_ds_comp_scatter_rope_dpos<<<dim3((max_d + 255u) / 256u, max_new, 1), 256, 0, stream>>>(
        new_kv, new_ik, dst_comp_kv_base, dst_comp_ik_base, d_pos_slot, T, max_new, max_comp,
        ratio, head_dim, idx_dim, n_rot, freq_base, comp_bt, max_blocks_per_slot);
}

void launch_comp_group_reduce_batched(const float* raw_kv_base, const float* raw_score_base, const float* norm_w,
                                      float* out_comp_kv, const int32_t* slots, const int32_t* positions,
                                      uint32_t B, uint32_t max_seq_len, uint32_t ratio,
                                      uint32_t head_dim, float eps, cudaStream_t stream) {
    if (B == 0u) return;
    k_ds_comp_group_reduce_batched<<<B, 32, 0, stream>>>(
        raw_kv_base, raw_score_base, norm_w, out_comp_kv, slots, positions, B, max_seq_len, ratio, head_dim, eps);
}

void launch_comp_scatter_rope_batched(const float* new_kv, const float* new_ik,
                                      uint16_t* dst_comp_kv_base, uint16_t* dst_comp_ik_base,
                                      const int32_t* slots, const int32_t* positions,
                                      uint32_t B, uint32_t max_comp, uint32_t ratio, uint32_t head_dim,
                                      uint32_t idx_dim, uint32_t n_rot, float freq_base, cudaStream_t stream,
                                      const int32_t* comp_bt, uint32_t max_blocks_per_slot) {
    if (B == 0u) return;
    uint32_t max_d = head_dim > idx_dim ? head_dim : idx_dim;
    k_ds_comp_scatter_rope_batched<<<dim3((max_d + 255u) / 256u, B, 1), 256, 0, stream>>>(
        new_kv, new_ik, dst_comp_kv_base, dst_comp_ik_base, slots, positions, B, max_comp,
        ratio, head_dim, idx_dim, n_rot, freq_base, comp_bt, max_blocks_per_slot);
}

void launch_indexer_score_topk_dpos(const float* idx_q, const uint16_t* comp_ik_base, const float* idx_w,
                                    float* scratch_scores, int32_t* out_topk, const int32_t* d_pos_slot,
                                    uint32_t T, uint32_t max_comp, uint32_t n_idx_head, uint32_t idx_dim,
                                    uint32_t ratio, uint32_t sliding_window, uint32_t top_k,
                                    float iw_scale, cudaStream_t stream,
                                    const int32_t* d_tree_pos, const uint8_t* d_tree_mask,
                                    bool force_single_cta,
                                    const int32_t* comp_bt, uint32_t max_blocks_per_slot) {
    if (T == 0u || top_k == 0u || ratio == 0u) return;
    if (idx_dim == 128u && n_idx_head > 0u && n_idx_head <= 64u) {
        if (!force_single_cta && T < 32u && max_comp > kDsIndexerMultiCtaMinComp) {
            Csa2IndexerDecodeSplitPlan sp = plan_csa2_indexer_decode_splits(T, max_comp);
            k_ds_indexer_score_dpos_split_mma<<<dim3(sp.score_splits, T), 128, 0, stream>>>(
                idx_q, comp_ik_base, idx_w, scratch_scores, d_pos_slot, T, max_comp,
                n_idx_head, ratio, top_k, iw_scale, d_tree_pos, d_tree_mask, comp_bt, max_blocks_per_slot);
            if (sp.use_multi_cta_topk && top_k <= 512u) {
                auto& sc = ds_indexer_mcta_scratch();
                sc.ensure(T);
                cudaMemsetAsync(sc.hist, 0, (size_t)T * 4096u * sizeof(uint32_t), stream);
                k_ds_indexer_topk_mcta_hist<false><<<dim3(sp.topk_blocks, T), 256, 0, stream>>>(
                    scratch_scores, sc.hist, d_pos_slot, nullptr, T, max_comp, ratio, top_k, d_tree_pos, d_tree_mask);
                k_ds_indexer_topk_mcta_find_bk<false><<<T, 256, 0, stream>>>(
                    sc.hist, sc.meta, d_pos_slot, nullptr, T, max_comp, ratio, top_k, d_tree_pos, d_tree_mask);
                k_ds_indexer_topk_mcta_gather<<<dim3(sp.topk_blocks, T), 256, 0, stream>>>(
                    scratch_scores, sc.meta, sc.top_u, sc.top_i, sc.cand_u, sc.cand_i, T, max_comp, top_k);
                k_ds_indexer_topk_mcta_finish<false><<<T, 256, 0, stream>>>(
                    scratch_scores, out_topk, sc.meta, sc.top_u, sc.top_i, sc.cand_u, sc.cand_i,
                    d_pos_slot, nullptr, nullptr, T, max_comp, ratio, top_k, d_tree_pos, d_tree_mask,
                    comp_bt, max_blocks_per_slot);
                return;
            }
            k_ds_indexer_topk_dpos_radix<<<T, 256, 0, stream>>>(
                scratch_scores, out_topk, d_pos_slot, T, max_comp,
                ratio, top_k, d_tree_pos, d_tree_mask, comp_bt, max_blocks_per_slot);
            return;
        }
        k_ds_indexer_score_topk_dpos_mma<<<T, 128, 0, stream>>>(
            idx_q, comp_ik_base, idx_w, scratch_scores, out_topk, d_pos_slot, T, max_comp,
            n_idx_head, ratio, sliding_window, top_k, iw_scale, d_tree_pos, d_tree_mask, comp_bt, max_blocks_per_slot);
        return;
    }
    k_ds_indexer_score_topk_dpos<<<T, 256, 0, stream>>>(
        idx_q, comp_ik_base, idx_w, scratch_scores, out_topk, d_pos_slot, T, max_comp,
        n_idx_head, idx_dim, ratio, sliding_window, top_k, iw_scale, d_tree_pos, d_tree_mask, comp_bt, max_blocks_per_slot);
}

void launch_mqa_sink_attn_dpos(const float* q, const uint16_t* kv_cache_base, const uint16_t* comp_kv_base,
                               const int32_t* topk_sel, const float* sinks, float* out,
                               const int32_t* d_pos_slot, uint32_t T, uint32_t max_seq_len,
                               uint32_t max_comp, uint32_t ratio, uint32_t n_heads, uint32_t head_dim,
                               uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                               uint32_t n_rot, float freq_base,
                               float* split_out_scratch, float* split_ml_scratch) {
    if (T == 0u || n_heads == 0u) return;
    if (split_out_scratch && split_ml_scratch && head_dim == 512u && T <= 8u && n_heads <= 64u) {
        k_ds_mqa_sink_attn_splitkv_impl<false><<<dim3((n_heads + 7u) / 8u, T, kMqaSplitS), 256, 0, stream>>>(
            q, kv_cache_base, comp_kv_base, topk_sel, sinks, split_out_scratch, split_ml_scratch,
            d_pos_slot, nullptr, T, max_seq_len, max_comp, ratio, n_heads, sliding_window, n_comp_sel,
            scale, n_rot, freq_base);
        k_ds_mqa_splitkv_reduce_impl<false><<<dim3(n_heads, T, 1), 32, 0, stream>>>(
            split_out_scratch, split_ml_scratch, out, d_pos_slot, T, n_heads, n_rot, freq_base);
        return;
    }
    k_ds_mqa_sink_attn_8w_dpos<<<dim3((n_heads + 7u) / 8u, T, 1), 256, 0, stream>>>(
        q, kv_cache_base, comp_kv_base, topk_sel, sinks, out, d_pos_slot, T, max_seq_len, max_comp,
        ratio, n_heads, sliding_window, n_comp_sel, scale, n_rot, freq_base);
}

__global__ void k_ds_dspark_mqa_sink_attn_batched(const float* __restrict__ Q, const float* __restrict__ K_ring_base,
                                                  const float* __restrict__ K_blk, const float* __restrict__ sinks,
                                                  float* __restrict__ O, const int32_t* __restrict__ d_slots,
                                                  const int32_t* __restrict__ d_anchor_pos,
                                                  uint32_t S, uint32_t L, uint32_t n_heads, uint32_t head_dim,
                                                  uint32_t n_swa, float scale) {
    uint32_t h = blockIdx.x;
    uint32_t idx = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= n_heads || idx >= S * L) return;

    uint32_t s = idx / L;
    uint32_t slot = (uint32_t)d_slots[s];
    uint32_t anchor_pos = (uint32_t)d_anchor_pos[s];
    const float* K_ring = K_ring_base + (size_t)slot * (size_t)n_swa * (size_t)head_dim;
    const float* K_seq = K_blk + (size_t)(s * L) * (size_t)head_dim;

    uint32_t ctx_start = (anchor_pos > n_swa) ? (anchor_pos - n_swa) : 0u;
    uint32_t ctx_len = anchor_pos - ctx_start;
    const float* qp = Q + ((size_t)idx * n_heads + h) * head_dim;
    float* op = O + ((size_t)idx * n_heads + h) * head_dim;

    float qreg[16];
    float acc[16];
    uint32_t n_iters = (head_dim + 31u) >> 5;
    for (uint32_t i = 0; i < n_iters; ++i) {
        uint32_t d = lane + i * 32u;
        qreg[i] = (d < head_dim) ? qp[d] : 0.0f;
        acc[i] = 0.0f;
    }

    float m_max = sinks[h];
    float l_sum = 1.0f;

    for (uint32_t j = 0; j < ctx_len; ++j) {
        uint32_t rs = (ctx_start + j) % n_swa;
        const float* kvp = K_ring + (size_t)rs * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) dot = fmaf(qreg[i], kvp[d], dot);
        }
        float sc = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float w = expf(sc - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = fmaf(acc[i], alpha, w * kvp[d]);
        }
        m_max = m_new;
    }

    for (uint32_t j = 0; j < L; ++j) {
        const float* kvp = K_seq + (size_t)j * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) dot = fmaf(qreg[i], kvp[d], dot);
        }
        float sc = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float w = expf(sc - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        for (uint32_t i = 0; i < n_iters; ++i) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = fmaf(acc[i], alpha, w * kvp[d]);
        }
        m_max = m_new;
    }

    float inv_l = 1.0f / l_sum;
    for (uint32_t i = 0; i < n_iters; ++i) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) op[d] = acc[i] * inv_l;
    }
}

__global__ void k_ds_dspark_mqa_sink_attn_dpos_8w512(const float* __restrict__ Q, const float* __restrict__ K_ring_base,
                                                     const float* __restrict__ K_blk, const float* __restrict__ sinks,
                                                     float* __restrict__ O, const int32_t* __restrict__ d_pos_slot,
                                                     uint32_t B, uint32_t n_heads, uint32_t n_swa, float scale) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h = blockIdx.x * 8u + warp;
    uint32_t b = blockIdx.y;
    if (b >= B) return;

    uint32_t anchor_pos = (uint32_t)d_pos_slot[0];
    uint32_t slot = (uint32_t)d_pos_slot[1];
    const float* K_ring = K_ring_base + (size_t)slot * (size_t)n_swa * 512u;

    uint32_t ctx_start = (anchor_pos > n_swa) ? (anchor_pos - n_swa) : 0u;
    uint32_t ctx_len = anchor_pos - ctx_start;
    bool valid_h = (h < n_heads);

    float4 qreg[4];
    float4 acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        qreg[i] = valid_h
            ? *reinterpret_cast<const float4*>(Q + ((size_t)b * n_heads + h) * 512u + i * 128u + lane * 4u)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_max = valid_h ? sinks[h] : 0.0f;
    float l_sum = 1.0f;

    __shared__ alignas(16) float kv_smem[512];
    uint32_t total_kv = ctx_len + B;
    for (uint32_t j = 0; j < total_kv; ++j) {
        const float* kvp = (j < ctx_len)
            ? (K_ring + (size_t)((ctx_start + j) % n_swa) * 512u)
            : (K_blk + (size_t)(j - ctx_len) * 512u);
        if (threadIdx.x < 128u) {
            reinterpret_cast<float4*>(kv_smem)[threadIdx.x] = reinterpret_cast<const float4*>(kvp)[threadIdx.x];
        }
        __syncthreads();
        if (valid_h) {
            float4 k0 = *reinterpret_cast<const float4*>(kv_smem + 0u + lane * 4u);
            float4 k1 = *reinterpret_cast<const float4*>(kv_smem + 128u + lane * 4u);
            float4 k2 = *reinterpret_cast<const float4*>(kv_smem + 256u + lane * 4u);
            float4 k3 = *reinterpret_cast<const float4*>(kv_smem + 384u + lane * 4u);
            float dot = fmaf(qreg[0].x, k0.x, fmaf(qreg[0].y, k0.y, fmaf(qreg[0].z, k0.z, qreg[0].w * k0.w)));
            dot = fmaf(qreg[1].x, k1.x, fmaf(qreg[1].y, k1.y, fmaf(qreg[1].z, k1.z, fmaf(qreg[1].w, k1.w, dot))));
            dot = fmaf(qreg[2].x, k2.x, fmaf(qreg[2].y, k2.y, fmaf(qreg[2].z, k2.z, fmaf(qreg[2].w, k2.w, dot))));
            dot = fmaf(qreg[3].x, k3.x, fmaf(qreg[3].y, k3.y, fmaf(qreg[3].z, k3.z, fmaf(qreg[3].w, k3.w, dot))));
            float sc = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
            float m_new = fmaxf(m_max, sc);
            float alpha = __expf(m_max - m_new);
            float w = __expf(sc - m_new);
            l_sum = fmaf(l_sum, alpha, w);
            acc[0].x = fmaf(acc[0].x, alpha, w * k0.x); acc[0].y = fmaf(acc[0].y, alpha, w * k0.y);
            acc[0].z = fmaf(acc[0].z, alpha, w * k0.z); acc[0].w = fmaf(acc[0].w, alpha, w * k0.w);
            acc[1].x = fmaf(acc[1].x, alpha, w * k1.x); acc[1].y = fmaf(acc[1].y, alpha, w * k1.y);
            acc[1].z = fmaf(acc[1].z, alpha, w * k1.z); acc[1].w = fmaf(acc[1].w, alpha, w * k1.w);
            acc[2].x = fmaf(acc[2].x, alpha, w * k2.x); acc[2].y = fmaf(acc[2].y, alpha, w * k2.y);
            acc[2].z = fmaf(acc[2].z, alpha, w * k2.z); acc[2].w = fmaf(acc[2].w, alpha, w * k2.w);
            acc[3].x = fmaf(acc[3].x, alpha, w * k3.x); acc[3].y = fmaf(acc[3].y, alpha, w * k3.y);
            acc[3].z = fmaf(acc[3].z, alpha, w * k3.z); acc[3].w = fmaf(acc[3].w, alpha, w * k3.w);
            m_max = m_new;
        }
        __syncthreads();
    }

    if (valid_h) {
        float inv_l = 1.0f / l_sum;
        float* op = O + ((size_t)b * n_heads + h) * 512u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<float4*>(op + i * 128u + lane * 4u) = make_float4(
                acc[i].x * inv_l, acc[i].y * inv_l, acc[i].z * inv_l, acc[i].w * inv_l);
        }
    }
}

void launch_dspark_mqa_sink_attn_dpos(const float* q, const float* kv_ring_base, const float* kv_blk,
                                      const float* sinks, float* out, const int32_t* d_pos_slot,
                                      uint32_t B, uint32_t n_heads, uint32_t head_dim, uint32_t n_swa,
                                      float scale, cudaStream_t stream) {
    if (B == 0u || n_heads == 0u) return;
    if (head_dim == 512u) {
        k_ds_dspark_mqa_sink_attn_dpos_8w512<<<dim3((n_heads + 7u) / 8u, B, 1), 256, 0, stream>>>(
            q, kv_ring_base, kv_blk, sinks, out, d_pos_slot, B, n_heads, n_swa, scale);
        return;
    }
    k_ds_dspark_mqa_sink_attn_dpos<<<dim3(n_heads, B, 1), 32, 0, stream>>>(
        q, kv_ring_base, kv_blk, sinks, out, d_pos_slot, B, n_heads, head_dim, n_swa, scale);
}

void launch_dspark_mqa_sink_attn_batched(const float* q, const float* kv_ring_base, const float* kv_blk,
                                         const float* sinks, float* out,
                                         const int32_t* d_slots, const int32_t* d_anchor_pos,
                                         uint32_t S, uint32_t L, uint32_t n_heads, uint32_t head_dim,
                                         uint32_t n_swa, float scale, cudaStream_t stream) {
    if (S == 0u || L == 0u) return;
    k_ds_dspark_mqa_sink_attn_batched<<<dim3(n_heads, S * L, 1), 32, 0, stream>>>(
        q, kv_ring_base, kv_blk, sinks, out, d_slots, d_anchor_pos, S, L, n_heads, head_dim, n_swa, scale);
}

namespace {

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = i8 << 3;
    if (base >= n) return;
    if (base + 8u <= n &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4 a = s4[i8 << 1];
        float4 b = s4[(i8 << 1) + 1u];
        uint4 out;
        out.x = pack_bf16_2(a.x, a.y);
        out.y = pack_bf16_2(a.z, a.w);
        out.z = pack_bf16_2(b.x, b.y);
        out.w = pack_bf16_2(b.z, b.w);
        reinterpret_cast<uint4*>(dst)[i8] = out;
        return;
    }
    for (size_t k = 0; k < 8u && base + k < n; ++k) {
        dst[base + k] = f32_to_bf16_rn_bits(src[base + k]);
    }
}

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = i8 << 3;
    if (base >= n) return;
    if (base + 8u <= n &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        uint4 v = reinterpret_cast<const uint4*>(src)[i8];
        float4 a, b;
        a.x = __uint_as_float((v.x & 0xFFFFu) << 16);
        a.y = __uint_as_float(v.x & 0xFFFF0000u);
        a.z = __uint_as_float((v.y & 0xFFFFu) << 16);
        a.w = __uint_as_float(v.y & 0xFFFF0000u);
        b.x = __uint_as_float((v.z & 0xFFFFu) << 16);
        b.y = __uint_as_float(v.z & 0xFFFF0000u);
        b.z = __uint_as_float((v.w & 0xFFFFu) << 16);
        b.w = __uint_as_float(v.w & 0xFFFF0000u);
        float4* d4 = reinterpret_cast<float4*>(dst);
        d4[i8 << 1] = a;
        d4[(i8 << 1) + 1u] = b;
        return;
    }
    for (size_t k = 0; k < 8u && base + k < n; ++k) {
        dst[base + k] = __uint_as_float((uint32_t)src[base + k] << 16);
    }
}

__global__ void k_ds_kv_write_f16(const float* __restrict__ src, uint16_t* __restrict__ kv_cache_slot,
                                  uint32_t T, uint32_t start_pos, uint32_t head_dim,
                                  uint32_t ring_cap = 0u,
                                  const int32_t* __restrict__ slot_bt = nullptr, uint32_t epb = 0u) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (d >= head_dim || t >= T) return;
    __half h = __float2half_rn(src[(size_t)t * head_dim + d]);
    size_t pos = slot_bt ? (size_t)csa2_map_paged_row(slot_bt, start_pos + t, epb)
                         : (size_t)kv_ring_pos(start_pos + t, ring_cap);
    reinterpret_cast<__half*>(kv_cache_slot)[pos * head_dim + d] = h;
}

__global__ void k_ds_kv_write_f16_dpos(const float* __restrict__ src, uint16_t* __restrict__ kv_cache,
                                       const int32_t* __restrict__ d_pos_slot, uint32_t T,
                                       uint32_t max_seq_len, uint32_t head_dim) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (d >= head_dim || t >= T) return;
    uint32_t start_pos = (uint32_t)d_pos_slot[0];
    size_t slot = (size_t)(uint32_t)d_pos_slot[1];
    size_t pos = (size_t)kv_ring_pos(start_pos + t, max_seq_len);
    __half h = __float2half_rn(src[(size_t)t * head_dim + d]);
    reinterpret_cast<__half*>(kv_cache)[(slot * (size_t)max_seq_len + pos) * (size_t)head_dim + d] = h;
}

__global__ void k_ds_kv_write_f16_batched(const float* __restrict__ kv_norm, uint16_t* __restrict__ kv_cache,
                                          const int32_t* __restrict__ d_slots, const int32_t* __restrict__ d_positions,
                                          uint32_t B, uint32_t max_seq_len, uint32_t head_dim) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (d >= head_dim || b >= B) return;
    size_t slot = (size_t)d_slots[b];
    size_t pos = (size_t)kv_ring_pos((uint32_t)d_positions[b], max_seq_len);
    __half h = __float2half(kv_norm[(size_t)b * head_dim + d]);
    reinterpret_cast<__half*>(kv_cache)[(slot * (size_t)max_seq_len + pos) * (size_t)head_dim + d] = h;
}

}

void launch_kv_write_f16(const float* src, uint16_t* kv_cache_slot, uint32_t T, uint32_t start_pos,
                         uint32_t head_dim, cudaStream_t stream, uint32_t ring_cap,
                         const int32_t* slot_bt, uint32_t epb) {
    if (T == 0u) return;
    k_ds_kv_write_f16<<<dim3((head_dim + 255u) / 256u, T, 1), 256, 0, stream>>>(
        src, kv_cache_slot, T, start_pos, head_dim, ring_cap, slot_bt, epb);
}

void launch_kv_write_f16_dpos(const float* src, uint16_t* kv_cache, const int32_t* d_pos_slot,
                              uint32_t T, uint32_t max_seq_len, uint32_t head_dim, cudaStream_t stream) {
    if (T == 0u) return;
    k_ds_kv_write_f16_dpos<<<dim3((head_dim + 255u) / 256u, T, 1), 256, 0, stream>>>(
        src, kv_cache, d_pos_slot, T, max_seq_len, head_dim);
}

void launch_kv_write_f16_batched(const float* kv_norm, uint16_t* kv_cache,
                                 const int32_t* d_slots, const int32_t* d_positions,
                                 uint32_t B, uint32_t max_seq_len, uint32_t head_dim, cudaStream_t stream) {
    if (B == 0u) return;
    k_ds_kv_write_f16_batched<<<dim3((head_dim + 255u) / 256u, B, 1), 256, 0, stream>>>(
        kv_norm, kv_cache, d_slots, d_positions, B, max_seq_len, head_dim);
}

__global__ void k_copy_u4(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        __stcs(dst + i, __ldg(src + i));
    }
}

void launch_copy_u4(const void* src, void* dst, size_t n_bytes, cudaStream_t stream) {
    if (n_bytes == 0u) return;
    if ((n_bytes & 15u) != 0u || ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) != 0u) {
        cudaMemcpyAsync(dst, src, n_bytes, cudaMemcpyDefault, stream);
        return;
    }
    size_t n_u4 = n_bytes >> 4;
    uint32_t grid = (uint32_t)std::min<size_t>((n_u4 + 255u) / 256u, 1024u);
    k_copy_u4<<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), n_u4);
}

void launch_f32_to_bf16(const float* src, uint16_t* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    size_t n8 = (n + 7u) >> 3;
    k_f32_to_bf16<<<(uint32_t)((n8 + 255u) / 256u), 256, 0, stream>>>(src, dst, n);
}

void launch_bf16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    size_t n8 = (n + 7u) >> 3;
    k_bf16_to_f32<<<(uint32_t)((n8 + 255u) / 256u), 256, 0, stream>>>(src, dst, n);
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__global__ void k_rdma_pack_bf16_signal(const float* __restrict__ src,
                                        uint16_t* __restrict__ send_arena,
                                        uint32_t elems, uint32_t slot_elems, uint32_t slot_mask,
                                        uint32_t* __restrict__ d_seq_counter,
                                        uint32_t* __restrict__ ctrl_elems,
                                        uint32_t* __restrict__ ctrl_doorbell) {
    uint32_t next_seq = *d_seq_counter + 1u;
    uint32_t slot = next_seq & slot_mask;
    uint16_t* dst = send_arena + (size_t)slot * slot_elems;
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t n4 = elems >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (uint32_t i = gid; i < n4; i += stride) {
        float4 v = s4[i];
        uint2 p;
        p.x = pack_bf16_2(v.x, v.y);
        p.y = pack_bf16_2(v.z, v.w);
        d2[i] = p;
    }
    for (uint32_t i = (n4 << 2) + gid; i < elems; i += stride) {
        dst[i] = f32_to_bf16_rn_bits(src[i]);
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        if (gridDim.x == 1u || (atomicAdd(d_seq_counter + 1u, 1u) + 1u) == gridDim.x) {
            if (gridDim.x > 1u) d_seq_counter[1] = 0u;
            *d_seq_counter = next_seq;
            *ctrl_elems = elems;
            __threadfence_system();
            st_release_sys_u32(ctrl_doorbell, next_seq);
        }
    }
}

__device__ __forceinline__ uint64_t rdma_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static constexpr uint64_t kRdmaSpinTimeoutNs = 30ULL * 1000000000ULL;

__device__ __forceinline__ uint32_t rdma_wait_seq_or_abort(const uint32_t* __restrict__ ctrl_done,
                                                           uint32_t target_seq,
                                                           const uint32_t* __restrict__ ctrl_abort) {
    const uint64_t t0 = rdma_globaltimer_ns();
    while ((int32_t)(ld_acquire_sys_u32(ctrl_done) - target_seq) < 0) {
        uint32_t ab = ld_acquire_sys_u32(ctrl_abort);
        if (ab != 0u) return ab;
        if (rdma_globaltimer_ns() - t0 >= kRdmaSpinTimeoutNs) {
            st_release_sys_u32(const_cast<uint32_t*>(ctrl_abort), 2u);
            __threadfence_system();
            return 2u;
        }
        __nanosleep(64);
    }
    return 0u;
}

__global__ void k_rdma_wait_add_bf16(const uint16_t* __restrict__ send_arena,
                                     const uint16_t* __restrict__ recv_arena,
                                     float* __restrict__ dst,
                                     uint32_t elems, uint32_t slot_elems, uint32_t slot_mask,
                                     const uint32_t* __restrict__ d_seq_counter,
                                     const uint32_t* __restrict__ ctrl_done,
                                     const uint32_t* __restrict__ ctrl_abort) {
    uint32_t cur_seq = *d_seq_counter;
    uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_aborted;
    if (tid == 0u) {
        s_aborted = rdma_wait_seq_or_abort(ctrl_done, cur_seq, ctrl_abort);
    }
    __syncthreads();
    if (s_aborted != 0u) return;
    uint32_t slot = cur_seq & slot_mask;
    const uint16_t* local_bf16 = send_arena + (size_t)slot * slot_elems;
    const uint16_t* peer_bf16 = recv_arena + (size_t)slot * slot_elems;
    uint32_t n4 = elems >> 2;
    const uint2* a2 = reinterpret_cast<const uint2*>(local_bf16);
    const uint2* b2 = reinterpret_cast<const uint2*>(peer_bf16);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (uint32_t i = tid; i < n4; i += blockDim.x) {
        uint2 av = a2[i];
        uint2 bv;
        asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(bv.x), "=r"(bv.y) : "l"(b2 + i));
        float4 r;
        r.x = bf16_bits_to_f32(f32_to_bf16_rn_bits(bf16_bits_to_f32((uint16_t)(av.x & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)(bv.x & 0xFFFFu))));
        r.y = bf16_bits_to_f32(f32_to_bf16_rn_bits(bf16_bits_to_f32((uint16_t)(av.x >> 16)) + bf16_bits_to_f32((uint16_t)(bv.x >> 16))));
        r.z = bf16_bits_to_f32(f32_to_bf16_rn_bits(bf16_bits_to_f32((uint16_t)(av.y & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)(bv.y & 0xFFFFu))));
        r.w = bf16_bits_to_f32(f32_to_bf16_rn_bits(bf16_bits_to_f32((uint16_t)(av.y >> 16)) + bf16_bits_to_f32((uint16_t)(bv.y >> 16))));
        d4[i] = r;
    }
    for (uint32_t i = (n4 << 2) + tid; i < elems; i += blockDim.x) {
        uint16_t pv;
        asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(pv) : "l"(peer_bf16 + i));
        dst[i] = bf16_bits_to_f32(f32_to_bf16_rn_bits(bf16_bits_to_f32(local_bf16[i]) + bf16_bits_to_f32(pv)));
    }
}

__global__ void k_rdma_pack_bf16_multi(const float* __restrict__ src,
                                       uint16_t* __restrict__ send_arena,
                                       uint32_t elems, uint32_t slot_elems, uint32_t slot_mask,
                                       const uint32_t* __restrict__ d_seq_counter) {
    uint32_t next_seq = *d_seq_counter + 1u;
    uint32_t slot = next_seq & slot_mask;
    uint16_t* dst = send_arena + (size_t)slot * slot_elems;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t n4 = elems >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (uint32_t i = tid; i < n4; i += stride) {
        float4 v = s4[i];
        uint2 p;
        p.x = pack_bf16_2(v.x, v.y);
        p.y = pack_bf16_2(v.z, v.w);
        d2[i] = p;
    }
    for (uint32_t i = (n4 << 2) + tid; i < elems; i += stride) {
        dst[i] = f32_to_bf16_rn_bits(src[i]);
    }
}

__global__ void k_rdma_doorbell_signal(uint32_t elems,
                                       uint32_t* __restrict__ d_seq_counter,
                                       uint32_t* __restrict__ ctrl_elems,
                                       uint32_t* __restrict__ ctrl_doorbell) {
    if (threadIdx.x == 0u) {
        uint32_t next_seq = *d_seq_counter + 1u;
        *d_seq_counter = next_seq;
        *ctrl_elems = elems;
        __threadfence_system();
        st_release_sys_u32(ctrl_doorbell, next_seq);
    }
}

void launch_rdma_pack_bf16_signal(const float* src, uint16_t* send_arena,
                                  uint32_t elems, uint32_t slot_elems, uint32_t slot_mask,
                                  uint32_t* d_seq_counter, uint32_t* ctrl_elems, uint32_t* ctrl_doorbell,
                                  cudaStream_t stream) {
    if (elems == 0u) return;
    if (elems >= 65536u) {
        uint32_t n4 = (elems + 3u) >> 2;
        uint32_t blocks = (n4 + 255u) / 256u;
        if (blocks > 32u) blocks = 32u;
        if (blocks < 1u) blocks = 1u;
        k_rdma_pack_bf16_multi<<<blocks, 256, 0, stream>>>(
            src, send_arena, elems, slot_elems, slot_mask, d_seq_counter);
        k_rdma_doorbell_signal<<<1, 32, 0, stream>>>(elems, d_seq_counter, ctrl_elems, ctrl_doorbell);
        return;
    }
    uint32_t n4 = elems >> 2;
    uint32_t pblk = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (n4 + 255u) / 256u));
    k_rdma_pack_bf16_signal<<<pblk, 256, 0, stream>>>(
        src, send_arena, elems, slot_elems, slot_mask, d_seq_counter, ctrl_elems, ctrl_doorbell);
}

__global__ void k_rdma_big_signal(uint32_t byte_off, uint32_t bytes, uint32_t job_mask,
                                  uint32_t* __restrict__ d_big_seq,
                                  uint32_t* __restrict__ ctrl_big_jobs,
                                  uint32_t* __restrict__ ctrl_big_doorbell) {
    if (threadIdx.x == 0u) {
        uint32_t next_seq = *d_big_seq + 1u;
        *d_big_seq = next_seq;
        uint32_t jslot = next_seq & job_mask;
        ctrl_big_jobs[jslot * 2u] = byte_off;
        ctrl_big_jobs[jslot * 2u + 1u] = bytes;
        __threadfence_system();
        st_release_sys_u32(ctrl_big_doorbell, next_seq);
    }
}

__global__ void k_rdma_big_wait(uint32_t lag, const uint32_t* __restrict__ d_big_seq,
                                const uint32_t* __restrict__ ctrl_big_done,
                                const uint32_t* __restrict__ ctrl_abort) {
    if (threadIdx.x == 0u) {
        uint32_t target = *d_big_seq - lag;
        (void)rdma_wait_seq_or_abort(ctrl_big_done, target, ctrl_abort);
    }
}

void launch_rdma_big_signal(uint32_t byte_off, uint32_t bytes, uint32_t job_mask,
                            uint32_t* d_big_seq, uint32_t* ctrl_big_jobs,
                            uint32_t* ctrl_big_doorbell, cudaStream_t stream) {
    if (bytes == 0u) return;
    k_rdma_big_signal<<<1, 32, 0, stream>>>(byte_off, bytes, job_mask, d_big_seq, ctrl_big_jobs, ctrl_big_doorbell);
}

void launch_rdma_big_wait(uint32_t lag, const uint32_t* d_big_seq,
                          const uint32_t* ctrl_big_done, const uint32_t* ctrl_abort,
                          cudaStream_t stream) {
    k_rdma_big_wait<<<1, 32, 0, stream>>>(lag, d_big_seq, ctrl_big_done, ctrl_abort);
}

void launch_rdma_wait_add_bf16(const uint16_t* send_arena, const uint16_t* recv_arena, float* dst,
                               uint32_t elems, uint32_t slot_elems, uint32_t slot_mask,
                               const uint32_t* d_seq_counter, const uint32_t* ctrl_done,
                               const uint32_t* ctrl_abort, cudaStream_t stream) {
    if (elems == 0u) return;
    k_rdma_wait_add_bf16<<<1, 1024, 0, stream>>>(
        send_arena, recv_arena, dst, elems, slot_elems, slot_mask, d_seq_counter, ctrl_done, ctrl_abort);
}

__device__ __forceinline__ void copy_f32_to_arena(const float* __restrict__ src, float* __restrict__ dst, uint32_t n, uint32_t tid, uint32_t bdim) {
    if ((((uintptr_t)src & 15u) == 0u) && (((uintptr_t)dst & 15u) == 0u)) {
        uint32_t n4 = n >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = tid; i < n4; i += bdim) d4[i] = s4[i];
        for (uint32_t i = (n4 << 2) + tid; i < n; i += bdim) dst[i] = src[i];
    } else {
        for (uint32_t i = tid; i < n; i += bdim) dst[i] = src[i];
    }
}

__device__ __forceinline__ void copy_arena_cv_to_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t n, uint32_t tid, uint32_t bdim) {
    if ((((uintptr_t)src & 15u) == 0u) && (((uintptr_t)dst & 15u) == 0u)) {
        uint32_t n4 = n >> 2;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = tid; i < n4; i += bdim) {
            uint4 v;
            asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(s4 + i));
            d4[i] = v;
        }
        for (uint32_t i = (n4 << 2) + tid; i < n; i += bdim) {
            uint32_t v;
            asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(src + i));
            dst[i] = __uint_as_float(v);
        }
    } else {
        for (uint32_t i = tid; i < n; i += bdim) {
            uint32_t v;
            asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(src + i));
            dst[i] = __uint_as_float(v);
        }
    }
}

__global__ void k_rdma_bcast_send_f32(const float* __restrict__ src0, uint32_t n0,
                                      const float* __restrict__ src1, uint32_t n1,
                                      const float* __restrict__ src2, uint32_t n2,
                                      uint16_t* __restrict__ send_arena, uint32_t slot_elems, uint32_t slot_mask,
                                      uint32_t* __restrict__ d_seq_counter, uint32_t* __restrict__ ctrl_elems,
                                      uint32_t* __restrict__ ctrl_doorbell, const uint32_t* __restrict__ ctrl_done,
                                      const uint32_t* __restrict__ ctrl_abort) {
    uint32_t next_seq = *d_seq_counter + 1u;
    uint32_t slot = next_seq & slot_mask;
    float* dst = reinterpret_cast<float*>(send_arena + (size_t)slot * slot_elems);
    uint32_t tid = threadIdx.x;
    if (n0 > 0u) copy_f32_to_arena(src0, dst, n0, tid, blockDim.x);
    if (n1 > 0u) copy_f32_to_arena(src1, dst + n0, n1, tid, blockDim.x);
    if (n2 > 0u) copy_f32_to_arena(src2, dst + n0 + n1, n2, tid, blockDim.x);
    __syncthreads();
    if (tid == 0u) {
        uint32_t total_u16 = (n0 + n1 + n2) * 2u;
        *d_seq_counter = next_seq;
        *ctrl_elems = total_u16;
        __threadfence_system();
        st_release_sys_u32(ctrl_doorbell, next_seq);
        (void)rdma_wait_seq_or_abort(ctrl_done, next_seq, ctrl_abort);
    }
}

__global__ void k_rdma_bcast_recv_f32(float* __restrict__ dst0, uint32_t n0,
                                      float* __restrict__ dst1, uint32_t n1,
                                      float* __restrict__ dst2, uint32_t n2,
                                      const uint16_t* __restrict__ recv_arena, uint32_t slot_elems, uint32_t slot_mask,
                                      uint32_t* __restrict__ d_seq_counter, uint32_t* __restrict__ ctrl_elems,
                                      uint32_t* __restrict__ ctrl_doorbell, const uint32_t* __restrict__ ctrl_done,
                                      const uint32_t* __restrict__ ctrl_abort) {
    uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_aborted;
    if (tid == 0u) {
        uint32_t next_seq = *d_seq_counter + 1u;
        *d_seq_counter = next_seq;
        s_seq = next_seq;
        *ctrl_elems = 2u;
        __threadfence_system();
        st_release_sys_u32(ctrl_doorbell, next_seq);
        s_aborted = rdma_wait_seq_or_abort(ctrl_done, next_seq, ctrl_abort);
    }
    __syncthreads();
    if (s_aborted != 0u) return;
    uint32_t slot = s_seq & slot_mask;
    const float* src = reinterpret_cast<const float*>(recv_arena + (size_t)slot * slot_elems);
    if (n0 > 0u) copy_arena_cv_to_f32(src, dst0, n0, tid, blockDim.x);
    if (n1 > 0u) copy_arena_cv_to_f32(src + n0, dst1, n1, tid, blockDim.x);
    if (n2 > 0u) copy_arena_cv_to_f32(src + n0 + n1, dst2, n2, tid, blockDim.x);
}

__global__ void k_rdma_bcast_copy_f32_multi(const float* __restrict__ src0, uint32_t n0,
                                            const float* __restrict__ src1, uint32_t n1,
                                            const float* __restrict__ src2, uint32_t n2,
                                            uint16_t* __restrict__ send_arena, uint32_t slot_elems, uint32_t slot_mask,
                                            const uint32_t* __restrict__ d_seq_counter) {
    uint32_t next_seq = *d_seq_counter + 1u;
    uint32_t slot = next_seq & slot_mask;
    float* dst = reinterpret_cast<float*>(send_arena + (size_t)slot * slot_elems);
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    if (n0 > 0u) copy_f32_to_arena(src0, dst, n0, tid, stride);
    if (n1 > 0u) copy_f32_to_arena(src1, dst + n0, n1, tid, stride);
    if (n2 > 0u) copy_f32_to_arena(src2, dst + n0 + n1, n2, tid, stride);
}

__global__ void k_rdma_bcast_signal_wait(uint32_t total_u16,
                                         uint32_t* __restrict__ d_seq_counter, uint32_t* __restrict__ ctrl_elems,
                                         uint32_t* __restrict__ ctrl_doorbell, const uint32_t* __restrict__ ctrl_done,
                                         const uint32_t* __restrict__ ctrl_abort) {
    if (threadIdx.x == 0u) {
        uint32_t next_seq = *d_seq_counter + 1u;
        *d_seq_counter = next_seq;
        *ctrl_elems = total_u16;
        __threadfence_system();
        st_release_sys_u32(ctrl_doorbell, next_seq);
        (void)rdma_wait_seq_or_abort(ctrl_done, next_seq, ctrl_abort);
    }
}

void launch_rdma_bcast_send_f32(const float* src0, uint32_t n0,
                                const float* src1, uint32_t n1,
                                const float* src2, uint32_t n2,
                                uint16_t* send_arena, uint32_t slot_elems, uint32_t slot_mask,
                                uint32_t* d_seq_counter, uint32_t* ctrl_elems,
                                uint32_t* ctrl_doorbell, const uint32_t* ctrl_done,
                                const uint32_t* ctrl_abort, cudaStream_t stream) {
    uint32_t total_f32 = n0 + n1 + n2;
    if (total_f32 == 0u) return;
    if (total_f32 >= 2048u) {
        uint32_t n4 = (total_f32 + 3u) >> 2;
        uint32_t blocks = (n4 + 255u) / 256u;
        if (blocks > 32u) blocks = 32u;
        if (blocks < 1u) blocks = 1u;
        k_rdma_bcast_copy_f32_multi<<<blocks, 256, 0, stream>>>(
            src0, n0, src1, n1, src2, n2, send_arena, slot_elems, slot_mask, d_seq_counter);
        k_rdma_bcast_signal_wait<<<1, 32, 0, stream>>>(
            total_f32 * 2u, d_seq_counter, ctrl_elems, ctrl_doorbell, ctrl_done, ctrl_abort);
        return;
    }
    k_rdma_bcast_send_f32<<<1, 1024, 0, stream>>>(
        src0, n0, src1, n1, src2, n2, send_arena, slot_elems, slot_mask,
        d_seq_counter, ctrl_elems, ctrl_doorbell, ctrl_done, ctrl_abort);
}

void launch_rdma_bcast_recv_f32(float* dst0, uint32_t n0,
                                float* dst1, uint32_t n1,
                                float* dst2, uint32_t n2,
                                const uint16_t* recv_arena, uint32_t slot_elems, uint32_t slot_mask,
                                uint32_t* d_seq_counter, uint32_t* ctrl_elems,
                                uint32_t* ctrl_doorbell, const uint32_t* ctrl_done,
                                const uint32_t* ctrl_abort, cudaStream_t stream) {
    if (n0 + n1 + n2 == 0u) return;
    k_rdma_bcast_recv_f32<<<1, 1024, 0, stream>>>(
        dst0, n0, dst1, n1, dst2, n2, recv_arena, slot_elems, slot_mask,
        d_seq_counter, ctrl_elems, ctrl_doorbell, ctrl_done, ctrl_abort);
}

__global__ void k_rdma_exchange_2_f32(const float* __restrict__ src0, const float* __restrict__ src1,
                                      float* __restrict__ dst0, float* __restrict__ dst1,
                                      uint32_t n, uint32_t tp_rank,
                                      uint16_t* __restrict__ send_arena, const uint16_t* __restrict__ recv_arena,
                                      uint32_t slot_elems, uint32_t slot_mask,
                                      uint32_t* __restrict__ d_seq_counter, uint32_t* __restrict__ ctrl_elems,
                                      uint32_t* __restrict__ ctrl_doorbell, const uint32_t* __restrict__ ctrl_done,
                                      const uint32_t* __restrict__ ctrl_abort) {
    uint32_t tid = threadIdx.x;
    uint32_t next_seq = *d_seq_counter + 1u;
    uint32_t slot = next_seq & slot_mask;
    uint32_t* sbuf = reinterpret_cast<uint32_t*>(send_arena + (size_t)slot * slot_elems);
    const uint32_t* rbuf = reinterpret_cast<const uint32_t*>(recv_arena + (size_t)slot * slot_elems);
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src0);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src1);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst0);
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst1);
    uint32_t my_off = tp_rank * n;
    uint32_t peer_off = (tp_rank ^ 1u) * n;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        uint32_t v0 = s0[i];
        uint32_t v1 = s1[i];
        sbuf[i] = v0;
        sbuf[n + i] = v1;
        d0[my_off + i] = v0;
        d1[my_off + i] = v1;
    }
    __syncthreads();
    __shared__ uint32_t s_aborted;
    if (tid == 0u) {
        *d_seq_counter = next_seq;
        *ctrl_elems = n * 4u;
        __threadfence_system();
        st_release_sys_u32(ctrl_doorbell, next_seq);
        s_aborted = rdma_wait_seq_or_abort(ctrl_done, next_seq, ctrl_abort);
    }
    __syncthreads();
    if (s_aborted != 0u) return;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        uint32_t rv0, rv1;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(rv0) : "l"(rbuf + i) : "memory");
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(rv1) : "l"(rbuf + n + i) : "memory");
        d0[peer_off + i] = rv0;
        d1[peer_off + i] = rv1;
    }
}

void launch_rdma_exchange_2_f32(const float* src0, const float* src1,
                                float* dst0, float* dst1, uint32_t n, uint32_t tp_rank,
                                uint16_t* send_arena, const uint16_t* recv_arena,
                                uint32_t slot_elems, uint32_t slot_mask,
                                uint32_t* d_seq_counter, uint32_t* ctrl_elems,
                                uint32_t* ctrl_doorbell, const uint32_t* ctrl_done,
                                const uint32_t* ctrl_abort, cudaStream_t stream) {
    if (n == 0u) return;
    k_rdma_exchange_2_f32<<<1, 32, 0, stream>>>(
        src0, src1, dst0, dst1, n, tp_rank,
        send_arena, recv_arena, slot_elems, slot_mask,
        d_seq_counter, ctrl_elems, ctrl_doorbell, ctrl_done, ctrl_abort);
}

__global__ void k_rdma_exchange_u32(const uint32_t* __restrict__ src,
                                    uint32_t* __restrict__ dst,
                                    uint32_t n_u32, uint32_t tp_rank,
                                    uint16_t* __restrict__ send_arena,
                                    const uint16_t* __restrict__ recv_arena,
                                    uint32_t slot_elems, uint32_t slot_mask,
                                    uint32_t* __restrict__ d_seq_counter,
                                    uint32_t* __restrict__ ctrl_elems,
                                    uint32_t* __restrict__ ctrl_doorbell,
                                    const uint32_t* __restrict__ ctrl_done,
                                    const uint32_t* __restrict__ ctrl_abort) {
    uint32_t tid = threadIdx.x;
    uint32_t next_seq = *d_seq_counter + 1u;
    uint32_t slot = next_seq & slot_mask;
    uint32_t* sbuf = reinterpret_cast<uint32_t*>(send_arena + (size_t)slot * slot_elems);
    const uint32_t* rbuf = reinterpret_cast<const uint32_t*>(recv_arena + (size_t)slot * slot_elems);
    uint32_t my_off = tp_rank * n_u32;
    uint32_t peer_off = (tp_rank ^ 1u) * n_u32;
    for (uint32_t i = tid; i < n_u32; i += blockDim.x) {
        uint32_t v = src[i];
        sbuf[i] = v;
        dst[my_off + i] = v;
    }
    __syncthreads();
    __shared__ uint32_t s_aborted;
    if (tid == 0u) {
        *d_seq_counter = next_seq;
        *ctrl_elems = n_u32 * 2u;
        __threadfence_system();
        st_release_sys_u32(ctrl_doorbell, next_seq);
        s_aborted = rdma_wait_seq_or_abort(ctrl_done, next_seq, ctrl_abort);
    }
    __syncthreads();
    if (s_aborted != 0u) return;
    for (uint32_t i = tid; i < n_u32; i += blockDim.x) {
        uint32_t rv;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(rv) : "l"(rbuf + i) : "memory");
        dst[peer_off + i] = rv;
    }
}

void launch_rdma_exchange_u32(const uint32_t* src, uint32_t* dst, uint32_t n_u32, uint32_t tp_rank,
                              uint16_t* send_arena, const uint16_t* recv_arena,
                              uint32_t slot_elems, uint32_t slot_mask,
                              uint32_t* d_seq_counter, uint32_t* ctrl_elems,
                              uint32_t* ctrl_doorbell, const uint32_t* ctrl_done,
                              const uint32_t* ctrl_abort, cudaStream_t stream) {
    if (n_u32 == 0u) return;
    k_rdma_exchange_u32<<<1, 128, 0, stream>>>(
        src, dst, n_u32, tp_rank,
        send_arena, recv_arena, slot_elems, slot_mask,
        d_seq_counter, ctrl_elems, ctrl_doorbell, ctrl_done, ctrl_abort);
}

__global__ void k_ds_dspark_confidence_f16(const float* __restrict__ h_norm,
                                           const uint16_t* __restrict__ markov_w1_bf16,
                                           const uint16_t* __restrict__ conf_w_f16,
                                           const int32_t* __restrict__ markov_toks,
                                           float* __restrict__ out_probs,
                                           uint32_t S, uint32_t L, uint32_t D,
                                           uint32_t rank, uint32_t vocab_size) {
    uint32_t idx = blockIdx.x;
    uint32_t total = S * L;
    if (idx >= total) return;
    uint32_t s = idx / L;
    uint32_t i = idx % L;
    int32_t pt = markov_toks[s * (L + 1u) + i];
    if (pt < 0 || (uint32_t)pt >= vocab_size) pt = 0;

    const float* hp = h_norm + (size_t)idx * D;
    const uint16_t* w1p = markov_w1_bf16 + (size_t)(uint32_t)pt * rank;
    float sum = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        sum += hp[d] * __half2float(__ushort_as_half(conf_w_f16[d]));
    }
    for (uint32_t r = threadIdx.x; r < rank; r += blockDim.x) {
        sum += __uint_as_float((uint32_t)w1p[r] << 16) * __half2float(__ushort_as_half(conf_w_f16[D + r]));
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float warp_sums[8];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0u) {
            out_probs[idx] = 1.0f / (1.0f + expf(-v));
        }
    }
}

void launch_dspark_confidence_f16(const float* h_norm, const uint16_t* markov_w1_bf16,
                                  const uint16_t* conf_w_f16, const int32_t* markov_toks,
                                  float* out_probs, uint32_t S, uint32_t L, uint32_t D,
                                  uint32_t rank, uint32_t vocab_size, cudaStream_t stream) {
    uint32_t total = S * L;
    if (total == 0u || !h_norm || !markov_w1_bf16 || !conf_w_f16 || !markov_toks || !out_probs) return;
    k_ds_dspark_confidence_f16<<<total, 256, 0, stream>>>(
        h_norm, markov_w1_bf16, conf_w_f16, markov_toks, out_probs, S, L, D, rank, vocab_size);
}

__global__ void k_ds_indexer_score_topk_batched(const float* idx_q, const uint16_t* comp_ik_base, const float* idx_w,
                                                float* scratch_scores, int32_t* out_topk,
                                                const int32_t* d_slots, const int32_t* d_pos, uint32_t B,
                                                uint32_t max_comp, uint32_t n_idx_head, uint32_t idx_dim,
                                                uint32_t ratio, uint32_t sliding_window, uint32_t top_k,
                                                float iw_scale,
                                                const int32_t* __restrict__ comp_bt = nullptr,
                                                uint32_t max_blocks_per_slot = 0u) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    if (t >= B) return;
    uint32_t slot = (uint32_t)d_slots[t];
    uint32_t q_pos = (uint32_t)d_pos[t];
    uint32_t n_comp = (q_pos + 1u) / ratio;
    uint32_t n_elig = n_comp;
    (void)sliding_window;

    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = (slot_bt && ratio > 0u) ? (64u / ratio) : 0u;
    int32_t* dst = out_topk + (size_t)t * top_k;
    if (n_elig <= top_k) {
        for (uint32_t k = tid; k < top_k; k += blockDim.x) {
            dst[k] = (k < n_elig) ? (int32_t)csa2_map_paged_row(slot_bt, k, epb) : -1;
        }
        return;
    }

    const uint16_t* comp_ik = slot_bt ? comp_ik_base : (comp_ik_base + (size_t)slot * max_comp * idx_dim);
    float* sc_buf = scratch_scores + (size_t)t * max_comp;
    const float* qp = idx_q + (size_t)t * n_idx_head * idx_dim;
    const float* wp = idx_w + (size_t)t * n_idx_head;

    if (idx_dim == 128u && n_idx_head <= 64u) {
        __shared__ __half s_q[64][128];
        __shared__ float s_w[64];
        uint32_t q_elems = n_idx_head * 128u;
        for (uint32_t i = tid; i < q_elems; i += blockDim.x) {
            s_q[i >> 7][i & 127u] = __float2half(qp[i]);
        }
        if (tid < n_idx_head) s_w[tid] = wp[tid] * iw_scale;
        __syncthreads();

        for (uint32_t c = warp; c < n_elig; c += 8u) {
            uint32_t phys_c = csa2_map_paged_row(slot_bt, c, epb);
            const uint16_t* kp = comp_ik + (size_t)phys_c * 128u;
            float k0 = __half2float(__ushort_as_half(kp[lane]));
            float k1 = __half2float(__ushort_as_half(kp[lane + 32u]));
            float k2 = __half2float(__ushort_as_half(kp[lane + 64u]));
            float k3 = __half2float(__ushort_as_half(kp[lane + 96u]));
            float tot = 0.0f;
            for (uint32_t h = 0; h < n_idx_head; ++h) {
                const __half* qh = s_q[h];
                float dot = fmaf(__half2float(qh[lane]), k0,
                            fmaf(__half2float(qh[lane + 32u]), k1,
                            fmaf(__half2float(qh[lane + 64u]), k2,
                                 __half2float(qh[lane + 96u]) * k3)));
                float s = warp_sum(dot);
                if (lane == 0u && s > 0.0f) tot = fmaf(s_w[h], s, tot);
            }
            if (lane == 0u) sc_buf[c] = tot;
        }
    } else {
        for (uint32_t c = warp; c < n_elig; c += 8u) {
            uint32_t phys_c = csa2_map_paged_row(slot_bt, c, epb);
            const uint16_t* kp = comp_ik + (size_t)phys_c * idx_dim;
            float tot = 0.0f;
            for (uint32_t h = 0; h < n_idx_head; ++h) {
                const float* qh = qp + (size_t)h * idx_dim;
                float dot = 0.0f;
                for (uint32_t d = lane; d < idx_dim; d += 32u) dot = fmaf(qh[d], __half2float(__ushort_as_half(kp[d])), dot);
                float s = warp_sum(dot);
                if (lane == 0u && s > 0.0f) tot = fmaf(wp[h] * iw_scale, s, tot);
            }
            if (lane == 0u) sc_buf[c] = tot;
        }
    }
    __syncthreads();

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    for (uint32_t k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (uint32_t c = tid; c < n_elig; c += blockDim.x) {
            float v = sc_buf[c];
            if (v > best_v) { best_v = v; best_i = (int32_t)c; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_val[warp] = best_v; s_idx[warp] = best_i; }
        __syncthreads();
        if (tid == 0u) {
            float bv = -1e30f;
            int32_t bi = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_val[w] > bv) { bv = s_val[w]; bi = s_idx[w]; }
            }
            dst[k] = (bi >= 0) ? (int32_t)csa2_map_paged_row(slot_bt, (uint32_t)bi, epb) : -1;
            if (bi >= 0) sc_buf[bi] = -1e30f;
        }
        __syncthreads();
    }
}

template <bool FP8_KV = false>
__global__ void k_ds_mqa_sink_comp_attn_8w_batched(const float* __restrict__ Q,
                                                   const void* __restrict__ kv_cache_base,
                                                   const void* __restrict__ comp_kv_base,
                                                   const int32_t* __restrict__ topk_sel,
                                                   const float* __restrict__ sinks,
                                                   float* __restrict__ out,
                                                   const int32_t* __restrict__ d_slots,
                                                   const int32_t* __restrict__ d_pos,
                                                   uint32_t B, uint32_t max_seq_len, uint32_t max_comp,
                                                   uint32_t ratio, uint32_t n_heads,
                                                   uint32_t sliding_window, uint32_t n_comp_sel, float scale,
                                                   uint32_t n_rot, float freq_base,
                                                   const float* __restrict__ kv_scales_base = nullptr,
                                                   const float* __restrict__ comp_scales_base = nullptr) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h = blockIdx.x * 8u + warp;
    uint32_t t = blockIdx.y;
    if (t >= B) return;

    uint32_t slot = (uint32_t)d_slots[t];
    uint32_t q_pos = (uint32_t)d_pos[t];
    uint32_t win_start = (sliding_window > 0u && q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    bool valid_h = (h < n_heads);

    const uint32_t kv_ring_cap = max_seq_len;
    const void* kv_cache = FP8_KV
        ? static_cast<const void*>(static_cast<const uint8_t*>(kv_cache_base) + (size_t)slot * (size_t)kv_ring_cap * 512u)
        : static_cast<const void*>(static_cast<const uint16_t*>(kv_cache_base) + (size_t)slot * (size_t)kv_ring_cap * 512u);
    const void* comp_kv = (comp_kv_base && ratio > 0u)
        ? (FP8_KV
            ? static_cast<const void*>(static_cast<const uint8_t*>(comp_kv_base) + (size_t)slot * (size_t)max_comp * 512u)
            : static_cast<const void*>(static_cast<const uint16_t*>(comp_kv_base) + (size_t)slot * (size_t)max_comp * 512u))
        : nullptr;
    const float* kv_scales = (FP8_KV && kv_scales_base) ? (kv_scales_base + (size_t)slot * (size_t)max_seq_len * 8u) : nullptr;
    const float* comp_scales = (FP8_KV && comp_scales_base && ratio > 0u) ? (comp_scales_base + (size_t)slot * (size_t)max_comp * 8u) : nullptr;
    uint32_t total_comp = (ratio > 0u) ? ((q_pos + 1u) / ratio) : 0u;

    float q_reg[16];
    float acc_reg[16];
    if (valid_h) {
        const float* qp = Q + ((size_t)t * n_heads + h) * 512u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            q_reg[i] = qp[i * 32u + lane];
            acc_reg[i] = 0.0f;
        }
        if (n_rot == 64u && freq_base > 0.0f) {
            apply_rope_64_warp_reg(q_reg[14], q_reg[15], lane, (float)q_pos, freq_base, false);
        }
    }
    float m = valid_h ? sinks[h] : 0.0f;
    float l = 1.0f;

    __shared__ alignas(16) float s_kv[8][512];
    __shared__ int32_t s_valid[8];

    if (comp_kv && topk_sel && n_comp_sel > 0u && total_comp > 0u) {
        const int32_t* sel = topk_sel + (size_t)t * n_comp_sel;
        for (uint32_t base = 0; base < n_comp_sel; base += 8u) {
            uint32_t cnt = min(8u, n_comp_sel - base);
            if (threadIdx.x < 8u) {
                s_valid[threadIdx.x] = (threadIdx.x < cnt) ? sel[base + threadIdx.x] : -1;
            }
            __syncthreads();
            int32_t my_c = s_valid[warp];
            if (my_c >= 0) {
                load_kv_row_to_smem_512<FP8_KV>(comp_kv, comp_scales, (uint32_t)my_c, s_kv[warp], lane);
            }
            __syncthreads();
            if (valid_h) {
                float sc[8];
                float m_blk = m;
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    if (j < cnt && s_valid[j] >= 0) {
                        const float* kvp = s_kv[j];
                        float dot = 0.0f;
                        #pragma unroll
                        for (uint32_t i = 0; i < 16u; ++i) dot = fmaf(q_reg[i], kvp[i * 32u + lane], dot);
                        float s_val = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
                        sc[j] = s_val;
                        m_blk = fmaxf(m_blk, s_val);
                    } else {
                        sc[j] = -1e30f;
                    }
                }
                float alpha = __expf(m - m_blk);
                l *= alpha;
                #pragma unroll
                for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] *= alpha;
                float w[8];
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    float wj = (j < cnt && s_valid[j] >= 0) ? __expf(sc[j] - m_blk) : 0.0f;
                    w[j] = wj;
                    l += wj;
                }
                m = m_blk;
                for (uint32_t j = 0; j < cnt; ++j) {
                    float wj = w[j];
                    if (wj == 0.0f) continue;
                    const float* kvp = s_kv[j];
                    #pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] = fmaf(wj, kvp[i * 32u + lane], acc_reg[i]);
                }
            }
            __syncthreads();
        }
    }

    uint32_t win_len = q_pos - win_start + 1u;
    for (uint32_t base = 0; base < win_len; base += 8u) {
        uint32_t cnt = min(8u, win_len - base);
        if (warp < cnt) {
            load_kv_row_to_smem_512<FP8_KV>(kv_cache, kv_scales, kv_ring_pos(win_start + base + warp, kv_ring_cap), s_kv[warp], lane);
        }
        __syncthreads();
        if (valid_h) {
            float sc[8];
            float m_blk = m;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                if (j < cnt) {
                    const float* kvp = s_kv[j];
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i) dot = fmaf(q_reg[i], kvp[i * 32u + lane], dot);
                    float s_val = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0) * scale;
                    sc[j] = s_val;
                    m_blk = fmaxf(m_blk, s_val);
                } else {
                    sc[j] = -1e30f;
                }
            }
            float alpha = __expf(m - m_blk);
            l *= alpha;
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] *= alpha;
            float w[8];
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                float wj = (j < cnt) ? __expf(sc[j] - m_blk) : 0.0f;
                w[j] = wj;
                l += wj;
            }
            m = m_blk;
            for (uint32_t j = 0; j < cnt; ++j) {
                float wj = w[j];
                const float* kvp = s_kv[j];
                #pragma unroll
                for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] = fmaf(wj, kvp[i * 32u + lane], acc_reg[i]);
            }
        }
        __syncthreads();
    }

    if (valid_h) {
        float inv_l = 1.0f / l;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) acc_reg[i] *= inv_l;
        if (n_rot == 64u && freq_base > 0.0f) {
            apply_rope_64_warp_reg(acc_reg[14], acc_reg[15], lane, (float)q_pos, freq_base, true);
        }
        float* op = out + ((size_t)t * n_heads + h) * 512u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) op[i * 32u + lane] = acc_reg[i];
    }
}

void launch_indexer_score_topk_batched(const float* idx_q, const uint16_t* comp_ik_base, const float* idx_w,
                                       float* scratch_scores, int32_t* out_topk,
                                       const int32_t* d_slots, const int32_t* d_pos, uint32_t B,
                                       uint32_t max_comp, uint32_t n_idx_head, uint32_t idx_dim,
                                       uint32_t ratio, uint32_t sliding_window, uint32_t top_k,
                                       float iw_scale, cudaStream_t stream,
                                       bool force_single_cta,
                                       const int32_t* comp_bt, uint32_t max_blocks_per_slot) {
    if (B == 0u || top_k == 0u || ratio == 0u) return;
    if (idx_dim == 128u && n_idx_head > 0u && n_idx_head <= 64u) {
        if (!force_single_cta && B < 32u && max_comp > kDsIndexerMultiCtaMinComp) {
            Csa2IndexerDecodeSplitPlan sp = plan_csa2_indexer_decode_splits(B, max_comp);
            k_ds_indexer_score_batched_split_mma<<<dim3(sp.score_splits, B), 128, 0, stream>>>(
                idx_q, comp_ik_base, idx_w, scratch_scores, d_slots, d_pos, B,
                max_comp, n_idx_head, ratio, top_k, iw_scale, comp_bt, max_blocks_per_slot);
            if (sp.use_multi_cta_topk && top_k <= 512u) {
                auto& sc = ds_indexer_mcta_scratch();
                sc.ensure(B);
                cudaMemsetAsync(sc.hist, 0, (size_t)B * 4096u * sizeof(uint32_t), stream);
                k_ds_indexer_topk_mcta_hist<true><<<dim3(sp.topk_blocks, B), 256, 0, stream>>>(
                    scratch_scores, sc.hist, nullptr, d_pos, B, max_comp, ratio, top_k, nullptr, nullptr);
                k_ds_indexer_topk_mcta_find_bk<true><<<B, 256, 0, stream>>>(
                    sc.hist, sc.meta, nullptr, d_pos, B, max_comp, ratio, top_k, nullptr, nullptr);
                k_ds_indexer_topk_mcta_gather<<<dim3(sp.topk_blocks, B), 256, 0, stream>>>(
                    scratch_scores, sc.meta, sc.top_u, sc.top_i, sc.cand_u, sc.cand_i, B, max_comp, top_k);
                k_ds_indexer_topk_mcta_finish<true><<<B, 256, 0, stream>>>(
                    scratch_scores, out_topk, sc.meta, sc.top_u, sc.top_i, sc.cand_u, sc.cand_i,
                    nullptr, d_slots, d_pos, B, max_comp, ratio, top_k, nullptr, nullptr,
                    comp_bt, max_blocks_per_slot);
                return;
            }
            k_ds_indexer_topk_batched_radix<<<B, 256, 0, stream>>>(
                scratch_scores, out_topk, d_pos, B,
                max_comp, ratio, top_k, d_slots, comp_bt, max_blocks_per_slot);
            return;
        }
        k_ds_indexer_score_topk_batched_mma<<<B, 128, 0, stream>>>(
            idx_q, comp_ik_base, idx_w, scratch_scores, out_topk, d_slots, d_pos, B,
            max_comp, n_idx_head, ratio, sliding_window, top_k, iw_scale, comp_bt, max_blocks_per_slot);
        return;
    }
    k_ds_indexer_score_topk_batched<<<B, 256, 0, stream>>>(
        idx_q, comp_ik_base, idx_w, scratch_scores, out_topk, d_slots, d_pos, B,
        max_comp, n_idx_head, idx_dim, ratio, sliding_window, top_k, iw_scale, comp_bt, max_blocks_per_slot);
}

void launch_mqa_sink_comp_attn_batched(const float* q, const uint16_t* kv_cache_base, const uint16_t* comp_kv_base,
                                       const int32_t* topk_sel, const float* sinks, float* out,
                                       const int32_t* d_slots, const int32_t* d_pos, uint32_t B,
                                       uint32_t max_seq_len, uint32_t max_comp, uint32_t ratio,
                                       uint32_t n_heads, uint32_t head_dim, uint32_t sliding_window,
                                       uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                       uint32_t n_rot, float freq_base,
                                       float* split_out_scratch, float* split_ml_scratch) {
    if (B == 0u || n_heads == 0u) return;
    if (split_out_scratch && split_ml_scratch && head_dim == 512u && B <= 12u && n_heads <= 64u) {
        k_ds_mqa_sink_attn_splitkv_impl<true><<<dim3((n_heads + 7u) / 8u, B, kMqaSplitS), 256, 0, stream>>>(
            q, kv_cache_base, comp_kv_base, topk_sel, sinks, split_out_scratch, split_ml_scratch,
            d_pos, d_slots, B, max_seq_len, max_comp, ratio, n_heads, sliding_window, n_comp_sel,
            scale, n_rot, freq_base);
        k_ds_mqa_splitkv_reduce_impl<true><<<dim3(n_heads, B, 1), 32, 0, stream>>>(
            split_out_scratch, split_ml_scratch, out, d_pos, B, n_heads, n_rot, freq_base);
        return;
    }
    if (head_dim == 512u) {
        dim3 grid((n_heads + 7u) / 8u, B);
        k_ds_mqa_sink_comp_attn_8w_batched<<<grid, 256, 0, stream>>>(
            q, kv_cache_base, comp_kv_base, topk_sel, sinks, out, d_slots, d_pos, B,
            max_seq_len, max_comp, ratio, n_heads, sliding_window, n_comp_sel, scale,
            n_rot, freq_base);
    } else {
        launch_mqa_sink_attn_batched(q, kv_cache_base, sinks, out, d_slots, d_pos, B,
                                     max_seq_len, n_heads, head_dim, sliding_window, scale, stream);
    }
}

__global__ void k_ds_gather_rows_f32(const float* __restrict__ src, const int32_t* __restrict__ d_src_idx,
                                     float* __restrict__ dst, uint32_t n_rows, uint32_t row_elems) {
    uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    uint32_t s = (uint32_t)d_src_idx[r];
    const float* sp = src + (size_t)s * row_elems;
    float* dp = dst + (size_t)r * row_elems;
    if ((row_elems & 3u) == 0u) {
        uint32_t n4 = row_elems >> 2;
        const float4* sp4 = reinterpret_cast<const float4*>(sp);
        float4* dp4 = reinterpret_cast<float4*>(dp);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            dp4[i] = sp4[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < row_elems; i += blockDim.x) {
            dp[i] = sp[i];
        }
    }
}

void launch_gather_rows_f32(const float* src, const int32_t* d_src_idx, float* dst,
                            uint32_t n_rows, uint32_t row_elems, cudaStream_t stream) {
    if (n_rows == 0u || row_elems == 0u) return;
    k_ds_gather_rows_f32<<<n_rows, 256, 0, stream>>>(src, d_src_idx, dst, n_rows, row_elems);
}

__global__ void k_ds_dspark_kv_ring_write_batched(const float* __restrict__ src, float* __restrict__ kv_ring_base,
                                                  const int32_t* __restrict__ d_slots, const int32_t* __restrict__ d_pos,
                                                  uint32_t n_rows, uint32_t n_swa, uint32_t head_dim) {
    uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    uint32_t slot = (uint32_t)d_slots[r];
    uint32_t pos = (uint32_t)d_pos[r];
    uint32_t ring_pos = pos % n_swa;
    const float* sp = src + (size_t)r * head_dim;
    float* dp = kv_ring_base + ((size_t)slot * n_swa + ring_pos) * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dp[d] = sp[d];
    }
}

void launch_dspark_kv_ring_write_batched(const float* src, float* kv_ring_base,
                                         const int32_t* d_slots, const int32_t* d_pos,
                                         uint32_t n_rows, uint32_t n_swa, uint32_t head_dim, cudaStream_t stream) {
    if (n_rows == 0u || n_swa == 0u || head_dim == 0u) return;
    k_ds_dspark_kv_ring_write_batched<<<n_rows, 256, 0, stream>>>(
        src, kv_ring_base, d_slots, d_pos, n_rows, n_swa, head_dim);
}

__global__ void k_l2_prefetch_3(const uint8_t* __restrict__ p0, size_t n0,
                                const uint8_t* __restrict__ p1, size_t n1,
                                const uint8_t* __restrict__ p2, size_t n2) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    auto touch = [&](const uint8_t* p, size_t n) {
        if (!p || n == 0u) return;
        size_t lines = n >> 7;
        for (size_t i = tid; i < lines; i += stride) {
            const uint8_t* addr = p + (i << 7);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
        }
    };
    touch(p0, n0);
    touch(p1, n1);
    touch(p2, n2);
}

void launch_l2_prefetch_3(const uint8_t* p0, size_t n0,
                          const uint8_t* p1, size_t n1,
                          const uint8_t* p2, size_t n2,
                          cudaStream_t stream) {
    if ((!p0 || n0 < 128u) && (!p1 || n1 < 128u) && (!p2 || n2 < 128u)) return;
    k_l2_prefetch_3<<<4, 256, 0, stream>>>(p0, n0, p1, n1, p2, n2);
}

template <bool BATCHED>
__global__ void k_ds_kv_norm_rope_write_f16(const float* __restrict__ kv_in,
                                            const float* __restrict__ norm_w,
                                            uint16_t* __restrict__ kv_cache_base,
                                            const int32_t* __restrict__ d_arg0,
                                            const int32_t* __restrict__ d_arg1,
                                            uint32_t T, uint32_t max_seq_len, uint32_t head_dim,
                                            uint32_t n_nope, uint32_t n_rot, float freq_base, float eps) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    uint32_t slot, pos;
    if constexpr (BATCHED) {
        slot = (uint32_t)d_arg0[t];
        pos = (uint32_t)d_arg1[t];
    } else {
        pos = (uint32_t)d_arg0[0] + t;
        slot = (uint32_t)d_arg0[1];
    }
    if (max_seq_len == 0u) return;

    const float* x = kv_in + (size_t)t * head_dim;
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = x[d];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float smem_ss[8];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) smem_ss[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? smem_ss[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0u) smem_ss[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = smem_ss[0];

    uint16_t* dst = kv_cache_base + ((size_t)slot * max_seq_len + (size_t)kv_ring_pos(pos, max_seq_len)) * head_dim;
    uint32_t lim_nope = (n_rot >= 2u && n_nope < head_dim) ? n_nope : head_dim;
    for (uint32_t d = threadIdx.x; d < lim_nope; d += blockDim.x) {
        dst[d] = __half_as_ushort(__float2half(x[d] * inv * norm_w[d]));
    }
    if (n_rot >= 2u && lim_nope < head_dim) {
        uint32_t pairs = n_rot >> 1;
        for (uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
            uint32_t d0 = n_nope + p * 2u;
            uint32_t d1 = d0 + 1u;
            if (d1 < head_dim) {
                float x0 = x[d0] * inv * norm_w[d0];
                float x1 = x[d1] * inv * norm_w[d1];
                float theta = (float)pos * powf(freq_base, -2.0f * (float)p / (float)n_rot);
                float s, c;
                sincosf(theta, &s, &c);
                dst[d0] = __half_as_ushort(__float2half(x0 * c - x1 * s));
                dst[d1] = __half_as_ushort(__float2half(x0 * s + x1 * c));
            }
        }
    }
}

void launch_kv_norm_rope_write_f16_dpos(const float* kv_in, const float* norm_w,
                                        uint16_t* kv_cache_base, const int32_t* d_pos_slot,
                                        uint32_t T, uint32_t max_seq_len, uint32_t head_dim,
                                        uint32_t n_nope, uint32_t n_rot, float freq_base,
                                        float eps, cudaStream_t stream) {
    if (T == 0u || head_dim == 0u) return;
    k_ds_kv_norm_rope_write_f16<false><<<T, 256, 0, stream>>>(
        kv_in, norm_w, kv_cache_base, d_pos_slot, nullptr, T, max_seq_len, head_dim, n_nope, n_rot, freq_base, eps);
}

void launch_kv_norm_rope_write_f16_batched(const float* kv_in, const float* norm_w,
                                           uint16_t* kv_cache_base, const int32_t* d_slots,
                                           const int32_t* d_pos, uint32_t B, uint32_t max_seq_len,
                                           uint32_t head_dim, uint32_t n_nope, uint32_t n_rot,
                                           float freq_base, float eps, cudaStream_t stream) {
    if (B == 0u || head_dim == 0u) return;
    k_ds_kv_norm_rope_write_f16<true><<<B, 256, 0, stream>>>(
        kv_in, norm_w, kv_cache_base, d_slots, d_pos, B, max_seq_len, head_dim, n_nope, n_rot, freq_base, eps);
}

template <bool COMPUTE_INV>
__global__ void k_rdma_wait_add_hc_post_bf16(const uint16_t* __restrict__ send_arena,
                                             const uint16_t* __restrict__ recv_arena,
                                             const uint16_t* residual,
                                             const float* __restrict__ post_w,
                                             const float* __restrict__ comb_w,
                                             uint16_t* out_streams,
                                             float* __restrict__ inv_out,
                                             uint32_t T, uint32_t D, uint32_t hc, float eps,
                                             uint32_t slot_elems, uint32_t slot_mask,
                                             const uint32_t* __restrict__ d_seq_counter,
                                             const uint32_t* __restrict__ ctrl_done,
                                             const uint32_t* __restrict__ ctrl_abort) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    uint32_t cur_seq = *d_seq_counter;
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0u) {
        s_aborted = rdma_wait_seq_or_abort(ctrl_done, cur_seq, ctrl_abort);
    }
    __syncthreads();
    if (s_aborted != 0u) return;

    uint32_t slot = cur_seq & slot_mask;
    const uint16_t* local_row = send_arena + (size_t)slot * slot_elems + (size_t)t * D;
    const uint16_t* peer_row = recv_arena + (size_t)slot * slot_elems + (size_t)t * D;

    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    if (hc == 4u && (D & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(local_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(peer_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(comb_w) & 15u) == 0u)) {
        uint32_t D8 = D >> 3;
        const uint4* a4 = reinterpret_cast<const uint4*>(local_row);
        const uint4* b4 = reinterpret_cast<const uint4*>(peer_row);
        const uint4* res0 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 0u) * D);
        const uint4* res1 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 1u) * D);
        const uint4* res2 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 2u) * D);
        const uint4* res3 = reinterpret_cast<const uint4*>(residual + ((size_t)t * 4u + 3u) * D);
        float4 pw = *reinterpret_cast<const float4*>(post_w + (size_t)t * 4u);
        const float4* cw4 = reinterpret_cast<const float4*>(comb_w + (size_t)t * 16u);
        float4 cr0 = cw4[0], cr1 = cw4[1], cr2 = cw4[2], cr3 = cw4[3];
        float p_arr[4] = {pw.x, pw.y, pw.z, pw.w};
        float c0_arr[4] = {cr0.x, cr0.y, cr0.z, cr0.w};
        float c1_arr[4] = {cr1.x, cr1.y, cr1.z, cr1.w};
        float c2_arr[4] = {cr2.x, cr2.y, cr2.z, cr2.w};
        float c3_arr[4] = {cr3.x, cr3.y, cr3.z, cr3.w};

        auto sum_bf16_pair = [](uint32_t a, uint32_t b, float& out0, float& out1) {
            out0 = bf16_bits_to_f32(f32_to_bf16_rn_bits(bf16_bits_to_f32((uint16_t)(a & 0xFFFFu)) + bf16_bits_to_f32((uint16_t)(b & 0xFFFFu))));
            out1 = bf16_bits_to_f32(f32_to_bf16_rn_bits(bf16_bits_to_f32((uint16_t)(a >> 16)) + bf16_bits_to_f32((uint16_t)(b >> 16))));
        };

        for (uint32_t d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            uint4 av = a4[d8];
            uint4 bv;
            asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(bv.x), "=r"(bv.y), "=r"(bv.z), "=r"(bv.w) : "l"(b4 + d8));
            float sv[8];
            sum_bf16_pair(av.x, bv.x, sv[0], sv[1]);
            sum_bf16_pair(av.y, bv.y, sv[2], sv[3]);
            sum_bf16_pair(av.z, bv.z, sv[4], sv[5]);
            sum_bf16_pair(av.w, bv.w, sv[6], sv[7]);

            uint4 b0 = res0[d8], b1 = res1[d8], b2 = res2[d8], b3 = res3[d8];
            float r0[8] = {
                __uint_as_float((b0.x & 0xFFFFu) << 16), __uint_as_float(b0.x & 0xFFFF0000u),
                __uint_as_float((b0.y & 0xFFFFu) << 16), __uint_as_float(b0.y & 0xFFFF0000u),
                __uint_as_float((b0.z & 0xFFFFu) << 16), __uint_as_float(b0.z & 0xFFFF0000u),
                __uint_as_float((b0.w & 0xFFFFu) << 16), __uint_as_float(b0.w & 0xFFFF0000u)
            };
            float r1[8] = {
                __uint_as_float((b1.x & 0xFFFFu) << 16), __uint_as_float(b1.x & 0xFFFF0000u),
                __uint_as_float((b1.y & 0xFFFFu) << 16), __uint_as_float(b1.y & 0xFFFF0000u),
                __uint_as_float((b1.z & 0xFFFFu) << 16), __uint_as_float(b1.z & 0xFFFF0000u),
                __uint_as_float((b1.w & 0xFFFFu) << 16), __uint_as_float(b1.w & 0xFFFF0000u)
            };
            float r2[8] = {
                __uint_as_float((b2.x & 0xFFFFu) << 16), __uint_as_float(b2.x & 0xFFFF0000u),
                __uint_as_float((b2.y & 0xFFFFu) << 16), __uint_as_float(b2.y & 0xFFFF0000u),
                __uint_as_float((b2.z & 0xFFFFu) << 16), __uint_as_float(b2.z & 0xFFFF0000u),
                __uint_as_float((b2.w & 0xFFFFu) << 16), __uint_as_float(b2.w & 0xFFFF0000u)
            };
            float r3[8] = {
                __uint_as_float((b3.x & 0xFFFFu) << 16), __uint_as_float(b3.x & 0xFFFF0000u),
                __uint_as_float((b3.y & 0xFFFFu) << 16), __uint_as_float(b3.y & 0xFFFF0000u),
                __uint_as_float((b3.z & 0xFFFFu) << 16), __uint_as_float(b3.z & 0xFFFF0000u),
                __uint_as_float((b3.w & 0xFFFFu) << 16), __uint_as_float(b3.w & 0xFFFF0000u)
            };
            #pragma unroll
            for (uint32_t s = 0; s < 4u; ++s) {
                float p = p_arr[s];
                float c0 = c0_arr[s], c1 = c1_arr[s], c2 = c2_arr[s], c3 = c3_arr[s];
                auto eval = [&](int k) -> float {
                    return fmaf(c3, r3[k], fmaf(c2, r2[k], fmaf(c1, r1[k], fmaf(c0, r0[k], p * sv[k]))));
                };
                uint4 ob;
                ob.x = pack_bf16_2(eval(0), eval(1));
                ob.y = pack_bf16_2(eval(2), eval(3));
                ob.z = pack_bf16_2(eval(4), eval(5));
                ob.w = pack_bf16_2(eval(6), eval(7));
                reinterpret_cast<uint4*>(out_streams + ((size_t)t * 4u + s) * D)[d8] = ob;
                if constexpr (COMPUTE_INV) {
                    float f0 = __uint_as_float((ob.x & 0xFFFFu) << 16);
                    float f1 = __uint_as_float(ob.x & 0xFFFF0000u);
                    float f2 = __uint_as_float((ob.y & 0xFFFFu) << 16);
                    float f3 = __uint_as_float(ob.y & 0xFFFF0000u);
                    float f4 = __uint_as_float((ob.z & 0xFFFFu) << 16);
                    float f5 = __uint_as_float(ob.z & 0xFFFF0000u);
                    float f6 = __uint_as_float((ob.w & 0xFFFFu) << 16);
                    float f7 = __uint_as_float(ob.w & 0xFFFF0000u);
                    ss0 = fmaf(f0, f0, ss0); ss1 = fmaf(f1, f1, ss1);
                    ss2 = fmaf(f2, f2, ss2); ss3 = fmaf(f3, f3, ss3);
                    ss0 = fmaf(f4, f4, ss0); ss1 = fmaf(f5, f5, ss1);
                    ss2 = fmaf(f6, f6, ss2); ss3 = fmaf(f7, f7, ss3);
                }
            }
        }
    } else {
        const float* pw = post_w + (size_t)t * hc;
        const float* cw = comb_w + (size_t)t * hc * hc;
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            uint16_t pv;
            asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(pv) : "l"(peer_row + d));
            float sv = bf16_bits_to_f32(f32_to_bf16_rn_bits(bf16_bits_to_f32(local_row[d]) + bf16_bits_to_f32(pv)));
            float r_in[8];
            if (hc <= 8u) {
                for (uint32_t j = 0; j < hc; ++j) {
                    r_in[j] = bf16_bits_to_f32(residual[((size_t)t * hc + j) * D + d]);
                }
            }
            for (uint32_t s = 0; s < hc; ++s) {
                float acc = pw[s] * sv;
                for (uint32_t j = 0; j < hc; ++j) {
                    float rj = (hc <= 8u) ? r_in[j] : bf16_bits_to_f32(residual[((size_t)t * hc + j) * D + d]);
                    acc = fmaf(cw[j * hc + s], rj, acc);
                }
                uint16_t ob = f32_to_bf16_rn_bits(acc);
                out_streams[((size_t)t * hc + s) * D + d] = ob;
                if constexpr (COMPUTE_INV) {
                    float f = bf16_bits_to_f32(ob);
                    ss0 = fmaf(f, f, ss0);
                }
            }
        }
    }

    if constexpr (COMPUTE_INV) {
        float ss = (ss0 + ss1) + (ss2 + ss3);
        ss = warp_sum(ss);
        __shared__ float smem[8];
        uint32_t warp = threadIdx.x >> 5;
        uint32_t lane = threadIdx.x & 31u;
        if (lane == 0u) smem[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0u) {
                inv_out[t] = rsqrtf(v / (float)((size_t)hc * D) + eps);
            }
        }
    }
}

void launch_rdma_wait_add_hc_post_bf16(const uint16_t* send_arena, const uint16_t* recv_arena,
                                       const uint16_t* residual, const float* post_w, const float* comb_w,
                                       uint16_t* out_streams, float* inv_out,
                                       uint32_t T, uint32_t D, uint32_t hc, float eps,
                                       uint32_t slot_elems, uint32_t slot_mask,
                                       const uint32_t* d_seq_counter, const uint32_t* ctrl_done,
                                       const uint32_t* ctrl_abort, cudaStream_t stream) {
    if (T == 0u || D == 0u || hc == 0u) return;
    if (inv_out != nullptr) {
        k_rdma_wait_add_hc_post_bf16<true><<<T, 256, 0, stream>>>(
            send_arena, recv_arena, residual, post_w, comb_w, out_streams, inv_out,
            T, D, hc, eps, slot_elems, slot_mask, d_seq_counter, ctrl_done, ctrl_abort);
    } else {
        k_rdma_wait_add_hc_post_bf16<false><<<T, 256, 0, stream>>>(
            send_arena, recv_arena, residual, post_w, comb_w, out_streams, nullptr,
            T, D, hc, eps, slot_elems, slot_mask, d_seq_counter, ctrl_done, ctrl_abort);
    }
}

// ============================================================================
// FP8 E4M3 KV Cache kernels (head_dim=512, 8 group-64 FP32 scales per row)
// ============================================================================

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ void quantize_group64_store_fp8(
    float v0, float v1, uint32_t lane, uint32_t g,
    uint8_t* __restrict__ dst_row, float* __restrict__ dst_scales_row) {
    float amax = warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
    float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    float inv_scale = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0u) dst_scales_row[g] = scale;
    uint8_t q0 = (uint8_t)__nv_cvt_float_to_fp8(v0 * inv_scale, __NV_SATFINITE, __NV_E4M3);
    uint8_t q1 = (uint8_t)__nv_cvt_float_to_fp8(v1 * inv_scale, __NV_SATFINITE, __NV_E4M3);
    uint16_t packed = (uint16_t)q0 | ((uint16_t)q1 << 8);
    reinterpret_cast<uint16_t*>(dst_row + g * 64u)[lane] = packed;
}

__global__ void k_ds_kv_write_fp8(const float* __restrict__ src,
                                  uint8_t* __restrict__ dst,
                                  float* __restrict__ dst_scales,
                                  uint32_t T, uint32_t start_pos,
                                  uint32_t ring_cap = 0u,
                                  const int32_t* __restrict__ slot_bt = nullptr,
                                  uint32_t epb = 0u) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t d0 = warp * 64u + lane * 2u;
    const float* s = src + (size_t)t * 512u;
    uint32_t pos = slot_bt ? csa2_map_paged_row(slot_bt, start_pos + t, epb)
                           : kv_ring_pos(start_pos + t, ring_cap);
    quantize_group64_store_fp8(
        s[d0], s[d0 + 1u], lane, warp,
        dst + (size_t)pos * 512u,
        dst_scales + (size_t)pos * 8u);
}

template <bool BATCHED>
__global__ void k_ds_kv_norm_rope_write_fp8(const float* __restrict__ kv_in,
                                            const float* __restrict__ norm_w,
                                            uint8_t* __restrict__ kv_cache_base,
                                            float* __restrict__ kv_scales_base,
                                            const int32_t* __restrict__ d_arg0,
                                            const int32_t* __restrict__ d_arg1,
                                            uint32_t T, uint32_t max_seq_len,
                                            uint32_t n_nope, uint32_t n_rot,
                                            float freq_base, float eps) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    uint32_t slot, pos, rope_pos;
    if constexpr (BATCHED) {
        slot = (uint32_t)d_arg0[t];
        pos = (uint32_t)d_arg1[t];
        rope_pos = pos;
    } else {
        pos = (uint32_t)d_arg0[0] + t;
        slot = (uint32_t)d_arg0[1];
        rope_pos = (d_arg1 != nullptr) ? (uint32_t)d_arg1[t] : pos;
    }
    if (max_seq_len == 0u) return;

    const float* x = kv_in + (size_t)t * 512u;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t d0 = warp * 64u + lane * 2u;
    float x0 = x[d0];
    float x1 = x[d0 + 1u];
    float ss = warp_sum(x0 * x0 + x1 * x1);
    __shared__ float smem_ss[8];
    if (lane == 0u) smem_ss[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem_ss[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0u) smem_ss[0] = rsqrtf(v / 512.0f + eps);
    }
    __syncthreads();
    float inv = smem_ss[0];

    float v0 = x0 * inv * norm_w[d0];
    float v1 = x1 * inv * norm_w[d0 + 1u];
    if (n_rot >= 2u && d0 >= n_nope && d0 + 1u < 512u) {
        uint32_t p = (d0 - n_nope) >> 1;
        float theta = (float)rope_pos * powf(freq_base, -2.0f * (float)p / (float)n_rot);
        float s, c;
        sincosf(theta, &s, &c);
        float r0 = v0 * c - v1 * s;
        float r1 = v0 * s + v1 * c;
        v0 = r0;
        v1 = r1;
    }

    size_t row = (size_t)slot * max_seq_len + (size_t)kv_ring_pos(pos, max_seq_len);
    quantize_group64_store_fp8(
        v0, v1, lane, warp,
        kv_cache_base + row * 512u,
        kv_scales_base + row * 8u);
}

template <bool BATCHED>
__global__ void k_ds_comp_scatter_rope_fp8(const float* __restrict__ new_kv,
                                           const float* __restrict__ new_ik,
                                           uint8_t* __restrict__ dst_comp_kv_base,
                                           float* __restrict__ dst_comp_scales_base,
                                           uint16_t* __restrict__ dst_comp_ik_base,
                                           const int32_t* __restrict__ d_arg0,
                                           const int32_t* __restrict__ d_arg1,
                                           uint32_t T_or_B, uint32_t max_new, uint32_t max_comp,
                                           uint32_t ratio, uint32_t idx_dim,
                                           uint32_t n_rot, float freq_base,
                                           const int32_t* __restrict__ comp_bt = nullptr,
                                           uint32_t max_blocks_per_slot = 0u) {
    uint32_t b = blockIdx.x;
    uint32_t slot, blk;
    float pos = 0.0f;
    if constexpr (BATCHED) {
        if (b >= T_or_B) return;
        uint32_t p = (uint32_t)d_arg1[b];
        if (((p + 1u) % ratio) != 0u) return;
        slot = (uint32_t)d_arg0[b];
        blk = p / ratio;
        pos = (float)(blk * ratio);
    } else {
        if (b >= max_new) return;
        uint32_t start_pos = (uint32_t)d_arg0[0];
        slot = (uint32_t)d_arg0[1];
        uint32_t first_blk = start_pos / ratio;
        if (d_arg1 != nullptr) {
            if (b >= T_or_B) return;
            uint32_t q_pos = (uint32_t)d_arg1[b];
            if (((q_pos + 1u) % ratio) != 0u) return;
            uint32_t k_main = (uint32_t)d_arg0[2];
            blk = (ratio == 1u) ? (start_pos + b)
                                : ((b <= k_main) ? (q_pos / ratio) : (first_blk + 4u + b));
            pos = (float)((q_pos / ratio) * ratio);
        } else {
            uint32_t total_blk = (start_pos + T_or_B) / ratio;
            uint32_t n_new = (total_blk > first_blk) ? (total_blk - first_blk) : 0u;
            if (b >= n_new) return;
            blk = first_blk + b;
            pos = (float)(blk * ratio);
        }
    }
    if (blk >= max_comp) return;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t d0 = warp * 64u + lane * 2u;
    uint32_t kv_nope = (512u > n_rot) ? (512u - n_rot) : 0u;

    const float* skv = new_kv + (size_t)b * 512u;
    float v0 = skv[d0];
    float v1 = skv[d0 + 1u];
    if (n_rot >= 2u && d0 >= kv_nope) {
        uint32_t p = (d0 - kv_nope) >> 1;
        float theta = pos * powf(freq_base, -2.0f * (float)p / (float)n_rot);
        float s, c;
        sincosf(theta, &s, &c);
        float r0 = v0 * c - v1 * s;
        float r1 = v0 * s + v1 * c;
        v0 = r0;
        v1 = r1;
    }
    const int32_t* slot_bt = (comp_bt && max_blocks_per_slot > 0u) ? (comp_bt + (size_t)slot * max_blocks_per_slot) : nullptr;
    uint32_t epb = 64u / ratio;
    if (slot_bt && (blk / epb) >= max_blocks_per_slot) return;
    size_t row = slot_bt ? (size_t)csa2_map_paged_row(slot_bt, blk, epb) : ((size_t)slot * max_comp + blk);
    quantize_group64_store_fp8(
        v0, v1, lane, warp,
        dst_comp_kv_base + row * 512u,
        dst_comp_scales_base + row * 8u);

    uint32_t tid = threadIdx.x;
    uint32_t ik_nope = (idx_dim > n_rot) ? (idx_dim - n_rot) : 0u;
    if (tid < idx_dim) {
        const float* sik = new_ik + (size_t)b * idx_dim;
        uint16_t* dik = dst_comp_ik_base + row * idx_dim;
        float ik_val;
        if (n_rot >= 2u && tid >= ik_nope) {
            uint32_t rel = tid - ik_nope;
            uint32_t pair = rel >> 1;
            float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)n_rot);
            float s, c;
            sincosf(theta, &s, &c);
            float x0 = sik[ik_nope + pair * 2u];
            float x1 = sik[ik_nope + pair * 2u + 1u];
            ik_val = (rel & 1u) ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        } else {
            ik_val = sik[tid];
        }
        dik[tid] = __half_as_ushort(__float2half_rn(ik_val));
    }
}

void launch_kv_write_fp8(const float* src, uint8_t* dst, float* dst_scales,
                         uint32_t T, uint32_t start_pos, uint32_t head_dim, cudaStream_t stream,
                         uint32_t ring_cap, const int32_t* slot_bt, uint32_t epb) {
    if (T == 0u || head_dim != 512u) return;
    k_ds_kv_write_fp8<<<T, 256, 0, stream>>>(src, dst, dst_scales, T, start_pos, ring_cap, slot_bt, epb);
}

void launch_kv_norm_rope_write_fp8_dpos(const float* kv_in, const float* norm_w,
                                        uint8_t* kv_cache_base, float* kv_scales_base,
                                        const int32_t* d_pos_slot,
                                        uint32_t T, uint32_t max_seq_len, uint32_t head_dim,
                                        uint32_t n_nope, uint32_t n_rot, float freq_base,
                                        float eps, cudaStream_t stream,
                                        const int32_t* d_tree_pos) {
    if (T == 0u || head_dim != 512u) return;
    k_ds_kv_norm_rope_write_fp8<false><<<T, 256, 0, stream>>>(
        kv_in, norm_w, kv_cache_base, kv_scales_base, d_pos_slot, d_tree_pos,
        T, max_seq_len, n_nope, n_rot, freq_base, eps);
}

void launch_kv_norm_rope_write_fp8_batched(const float* kv_in, const float* norm_w,
                                           uint8_t* kv_cache_base, float* kv_scales_base,
                                           const int32_t* d_slots, const int32_t* d_pos,
                                           uint32_t B, uint32_t max_seq_len, uint32_t head_dim,
                                           uint32_t n_nope, uint32_t n_rot, float freq_base,
                                           float eps, cudaStream_t stream) {
    if (B == 0u || head_dim != 512u) return;
    k_ds_kv_norm_rope_write_fp8<true><<<B, 256, 0, stream>>>(
        kv_in, norm_w, kv_cache_base, kv_scales_base, d_slots, d_pos,
        B, max_seq_len, n_nope, n_rot, freq_base, eps);
}

void launch_comp_scatter_rope_fp8_dpos(const float* new_kv, const float* new_ik,
                                       uint8_t* dst_comp_kv_base, float* dst_comp_scales_base,
                                       uint16_t* dst_comp_ik_base,
                                       const int32_t* d_pos_slot, uint32_t T, uint32_t max_new,
                                       uint32_t max_comp, uint32_t ratio, uint32_t head_dim,
                                       uint32_t idx_dim, uint32_t n_rot, float freq_base, cudaStream_t stream,
                                       const int32_t* d_tree_pos,
                                       const int32_t* comp_bt, uint32_t max_blocks_per_slot) {
    if (max_new == 0u || head_dim != 512u || ratio == 0u) return;
    k_ds_comp_scatter_rope_fp8<false><<<max_new, 256, 0, stream>>>(
        new_kv, new_ik, dst_comp_kv_base, dst_comp_scales_base, dst_comp_ik_base,
        d_pos_slot, d_tree_pos, T, max_new, max_comp, ratio, idx_dim, n_rot, freq_base,
        comp_bt, max_blocks_per_slot);
}

void launch_comp_scatter_rope_fp8_batched(const float* new_kv, const float* new_ik,
                                          uint8_t* dst_comp_kv_base, float* dst_comp_scales_base,
                                          uint16_t* dst_comp_ik_base,
                                          const int32_t* d_slots, const int32_t* d_pos, uint32_t B,
                                          uint32_t max_comp, uint32_t ratio, uint32_t head_dim,
                                          uint32_t idx_dim, uint32_t n_rot, float freq_base, cudaStream_t stream,
                                          const int32_t* comp_bt, uint32_t max_blocks_per_slot) {
    if (B == 0u || head_dim != 512u || ratio == 0u) return;
    k_ds_comp_scatter_rope_fp8<true><<<B, 256, 0, stream>>>(
        new_kv, new_ik, dst_comp_kv_base, dst_comp_scales_base, dst_comp_ik_base,
        d_slots, d_pos, B, B, max_comp, ratio, idx_dim, n_rot, freq_base,
        comp_bt, max_blocks_per_slot);
}

static void launch_mqa_flash_mma_prefill_fp8(const float* q, const uint8_t* kv_cache, const float* kv_scales,
                                             const uint8_t* comp_kv, const float* comp_scales,
                                             const int32_t* topk_sel, const float* sinks, float* out,
                                             uint32_t T, uint32_t start_pos, uint32_t n_heads,
                                             uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                             uint32_t n_rot, float freq_base,
                                             const uint16_t* wo_a_suh, uint16_t* out_xh_f16,
                                             uint32_t kv_ring_cap, bool q_is_bf16 = false,
                                             uint32_t swa_min_pos = 0u) {
    if (T == 0u || n_heads == 0u) return;
    static uint64_t smem_configured_mask_fp8 = 0ull;
    static uint64_t smem_configured_mask_fp8_qbf16 = 0ull;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        uint64_t bit = 1ull << (uint32_t)dev;
        if (q_is_bf16) {
            if ((smem_configured_mask_fp8_qbf16 & bit) == 0ull) {
                if (cudaFuncSetAttribute(k_ds_mqa_flash_mma_prefill_bq1<true, true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(MqaBq1Smem)) == cudaSuccess) {
                    smem_configured_mask_fp8_qbf16 |= bit;
                }
            }
        } else if ((smem_configured_mask_fp8 & bit) == 0ull) {
            if (cudaFuncSetAttribute(k_ds_mqa_flash_mma_prefill_bq1<true, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(MqaBq1Smem)) == cudaSuccess) {
                smem_configured_mask_fp8 |= bit;
            }
        }
    }
    if (q_is_bf16) {
        k_ds_mqa_flash_mma_prefill_bq1<true, true><<<dim3((n_heads + 31u) / 32u, T, 1), 256, sizeof(MqaBq1Smem), stream>>>(
            q, kv_cache, comp_kv, topk_sel, sinks, out, T, start_pos, n_heads, sliding_window, n_comp_sel, scale, n_rot, freq_base,
            wo_a_suh, out_xh_f16, kv_scales, comp_scales, kv_ring_cap, swa_min_pos);
    } else {
        k_ds_mqa_flash_mma_prefill_bq1<true, false><<<dim3((n_heads + 31u) / 32u, T, 1), 256, sizeof(MqaBq1Smem), stream>>>(
            q, kv_cache, comp_kv, topk_sel, sinks, out, T, start_pos, n_heads, sliding_window, n_comp_sel, scale, n_rot, freq_base,
            wo_a_suh, out_xh_f16, kv_scales, comp_scales, kv_ring_cap, swa_min_pos);
    }
}

void launch_mqa_sink_attn_fp8(const float* q, const uint8_t* kv_cache, const float* kv_scales,
                              const float* sinks, float* out,
                              uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                              uint32_t sliding_window, float scale, cudaStream_t stream,
                              uint32_t n_rot, float freq_base,
                              const uint16_t* wo_a_suh, uint16_t* out_xh_f16,
                              uint32_t kv_ring_cap, bool q_is_bf16, uint32_t swa_min_pos) {
    if (T == 0u || n_heads == 0u || head_dim != 512u) return;
    if (T >= 32u) {
        launch_mqa_flash_mma_prefill_fp8(
            q, kv_cache, kv_scales, nullptr, nullptr, nullptr, sinks, out, T, start_pos, n_heads,
            sliding_window, 0u, scale, stream, n_rot, freq_base, wo_a_suh, out_xh_f16, kv_ring_cap, q_is_bf16, swa_min_pos);
        return;
    }
    k_ds_mqa_sink_attn_8w<true><<<dim3((n_heads + 7u) / 8u, T, 1), 256, 0, stream>>>(
        q, kv_cache, nullptr, nullptr, sinks, out, T, start_pos, n_heads, sliding_window, 0u, scale,
        kv_scales, nullptr, kv_ring_cap, swa_min_pos);
}

void launch_mqa_sink_comp_attn_fp8(const float* q, const uint8_t* kv_cache, const float* kv_scales,
                                   const uint8_t* comp_kv, const float* comp_scales,
                                   const int32_t* topk_sel, const float* sinks, float* out,
                                   uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                                   uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                   uint32_t n_rot, float freq_base,
                                   const uint16_t* wo_a_suh, uint16_t* out_xh_f16,
                                   uint32_t kv_ring_cap, bool q_is_bf16, uint32_t swa_min_pos) {
    if (T == 0u || n_heads == 0u || head_dim != 512u) return;
    if (T >= 32u) {
        launch_mqa_flash_mma_prefill_fp8(
            q, kv_cache, kv_scales, comp_kv, comp_scales, topk_sel, sinks, out, T, start_pos, n_heads,
            sliding_window, n_comp_sel, scale, stream, n_rot, freq_base, wo_a_suh, out_xh_f16, kv_ring_cap, q_is_bf16, swa_min_pos);
        return;
    }
    k_ds_mqa_sink_attn_8w<true><<<dim3((n_heads + 7u) / 8u, T, 1), 256, 0, stream>>>(
        q, kv_cache, comp_kv, topk_sel, sinks, out, T, start_pos, n_heads, sliding_window, n_comp_sel, scale,
        kv_scales, comp_scales, kv_ring_cap, swa_min_pos);
}

template <bool BATCHED, uint32_t SPLIT_S = kMqaSplitS>
__global__ __launch_bounds__(256, 2) void k_ds_mqa_sink_attn_splitkv_mma_fp8(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ kv_cache_base,
    const float* __restrict__ kv_scales_base,
    const uint8_t* __restrict__ comp_kv_base,
    const float* __restrict__ comp_scales_base,
    const int32_t* __restrict__ topk_sel,
    const float* __restrict__ sinks,
    float* __restrict__ out_part,
    float* __restrict__ ml_part,
    const int32_t* __restrict__ d_pos_or_ps,
    const int32_t* __restrict__ d_slots,
    uint32_t T, uint32_t max_seq_len, uint32_t max_comp,
    uint32_t ratio, uint32_t n_heads,
    uint32_t sliding_window, uint32_t n_comp_sel, float scale,
    uint32_t n_rot, float freq_base,
    const int32_t* __restrict__ d_tree_pos = nullptr,
    const uint8_t* __restrict__ d_tree_mask = nullptr) {
    uint32_t h_base = blockIdx.x * 32u;
    uint32_t t = blockIdx.y;
    uint32_t s = blockIdx.z;
    if (t >= T || h_base >= n_heads) return;

    uint32_t tid_all = threadIdx.x;
    uint32_t warp = tid_all >> 5;
    uint32_t hg = (warp >> 2) & 1u;
    uint32_t dw = warp & 3u;
    uint32_t lane = tid_all & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t d_start = dw * 128u;
    uint32_t h_grp = h_base + hg * 16u;
    bool active_hg = (h_grp < n_heads);

    bool use_tree = (!BATCHED && d_tree_pos != nullptr && d_tree_mask != nullptr);
    uint32_t anchor_pos = BATCHED ? (uint32_t)d_pos_or_ps[t] : (uint32_t)d_pos_or_ps[0];
    uint32_t q_pos = BATCHED ? anchor_pos : (use_tree ? (uint32_t)d_tree_pos[t] : (anchor_pos + t));
    uint32_t slot = BATCHED ? (uint32_t)d_slots[t] : (uint32_t)d_pos_or_ps[1];
    uint32_t win_start = (sliding_window > 0u && q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;

    const uint8_t* kv_cache = kv_cache_base + (size_t)slot * (size_t)max_seq_len * 512u;
    const float* kv_scales = kv_scales_base + (size_t)slot * (size_t)max_seq_len * 8u;
    const uint8_t* comp_kv = (comp_kv_base && ratio > 0u) ? (comp_kv_base + (size_t)slot * (size_t)max_comp * 512u) : nullptr;
    const float* comp_scales = (comp_scales_base && ratio > 0u) ? (comp_scales_base + (size_t)slot * (size_t)max_comp * 8u) : nullptr;
    uint32_t total_comp = (ratio > 0u) ? (BATCHED ? ((q_pos + 1u) / ratio) : ((anchor_pos + T) / ratio)) : 0u;
    uint32_t n_comp_vis = (ratio > 0u) ? min(total_comp, (q_pos + 1u) / ratio) : 0u;
    uint32_t n_comp_active = (comp_kv && topk_sel && n_comp_sel > 0u && n_comp_vis > 0u) ? min(n_comp_sel, n_comp_vis) : 0u;
    uint32_t prefix_len = (use_tree && anchor_pos > win_start) ? (anchor_pos - win_start) : 0u;
    uint32_t win_len = use_tree ? (prefix_len + T) : (q_pos - win_start + 1u);
    uint32_t tree_mask = use_tree ? (uint32_t)d_tree_mask[t] : 0u;
    uint32_t total_kv = n_comp_active + win_len;

    uint32_t kv_beg, kv_end;
    if (total_kv <= 64u) {
        kv_beg = (s == 0u) ? 0u : total_kv;
        kv_end = total_kv;
    } else {
        uint32_t per = (total_kv + SPLIT_S - 1u) / SPLIT_S;
        kv_beg = s * per;
        kv_end = min(total_kv, kv_beg + per);
    }

    if (kv_beg >= kv_end) {
        if (tid_all < 32u) {
            uint32_t h = h_base + tid_all;
            if (h < n_heads) {
                size_t pidx = ((size_t)s * T + t) * n_heads + h;
                ml_part[pidx * 2u + 0u] = -1e30f;
                ml_part[pidx * 2u + 1u] = 0.0f;
            }
        }
        return;
    }

    struct alignas(16) MqaSplitSmem {
        uint16_t kv_smem[16][520];
        half p_smem[2][16][24];
        float s_part[2][4][16][16];
        float m_smem[2][16];
        float l_smem[2][16];
        float alpha_smem[2][16];
        int32_t s_row[16];
        uint8_t s_is_comp[16];
    };
    __shared__ MqaSplitSmem sm;

    uint32_t n_nope = (n_rot >= 2u && n_rot <= 512u) ? (512u - n_rot) : 512u;
    uint32_t q_reg[8][4];
    float o_reg[16][4];
    uint32_t h0 = h_grp + gid;
    uint32_t h1 = h_grp + gid + 8u;
    const float* qp0 = (active_hg && h0 < n_heads) ? (Q + ((size_t)t * n_heads + h0) * 512u + d_start + tid * 2u) : nullptr;
    const float* qp1 = (active_hg && h1 < n_heads) ? (Q + ((size_t)t * n_heads + h1) * 512u + d_start + tid * 2u) : nullptr;
    #pragma unroll
    for (int dk_i = 0; dk_i < 8; ++dk_i) {
        uint32_t dk = (uint32_t)dk_i * 16u;
        uint32_t d_a = d_start + dk + tid * 2u;
        uint32_t d_b = d_a + 8u;
        float ca = 1.0f, sa = 0.0f, cb = 1.0f, sb = 0.0f;
        bool rot_a = (n_rot >= 2u && freq_base > 0.0f && d_a >= n_nope);
        bool rot_b = (n_rot >= 2u && freq_base > 0.0f && d_b >= n_nope);
        if (rot_a) {
            uint32_t p = (d_a - n_nope) >> 1;
            float ang = (float)q_pos * powf(freq_base, -2.0f * (float)p / (float)n_rot);
            sincosf(ang, &sa, &ca);
        }
        if (rot_b) {
            uint32_t p = (d_b - n_nope) >> 1;
            float ang = (float)q_pos * powf(freq_base, -2.0f * (float)p / (float)n_rot);
            sincosf(ang, &sb, &cb);
        }
        if (qp0) {
            float qa0 = qp0[dk], qa1 = qp0[dk + 1u];
            float qb0 = qp0[dk + 8u], qb1 = qp0[dk + 9u];
            if (rot_a) { float tmp = qa0 * ca - qa1 * sa; qa1 = qa0 * sa + qa1 * ca; qa0 = tmp; }
            if (rot_b) { float tmp = qb0 * cb - qb1 * sb; qb1 = qb0 * sb + qb1 * cb; qb0 = tmp; }
            half2 h0a = __floats2half2_rn(qa0, qa1);
            half2 h0b = __floats2half2_rn(qb0, qb1);
            q_reg[dk_i][0] = *reinterpret_cast<const uint32_t*>(&h0a);
            q_reg[dk_i][2] = *reinterpret_cast<const uint32_t*>(&h0b);
        } else {
            q_reg[dk_i][0] = 0u;
            q_reg[dk_i][2] = 0u;
        }
        if (qp1) {
            float qa0 = qp1[dk], qa1 = qp1[dk + 1u];
            float qb0 = qp1[dk + 8u], qb1 = qp1[dk + 9u];
            if (rot_a) { float tmp = qa0 * ca - qa1 * sa; qa1 = qa0 * sa + qa1 * ca; qa0 = tmp; }
            if (rot_b) { float tmp = qb0 * cb - qb1 * sb; qb1 = qb0 * sb + qb1 * cb; qb0 = tmp; }
            half2 h1a = __floats2half2_rn(qa0, qa1);
            half2 h1b = __floats2half2_rn(qb0, qb1);
            q_reg[dk_i][1] = *reinterpret_cast<const uint32_t*>(&h1a);
            q_reg[dk_i][3] = *reinterpret_cast<const uint32_t*>(&h1b);
        } else {
            q_reg[dk_i][1] = 0u;
            q_reg[dk_i][3] = 0u;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_reg[j][0] = 0.0f; o_reg[j][1] = 0.0f; o_reg[j][2] = 0.0f; o_reg[j][3] = 0.0f;
    }
    if (tid_all < 32u) {
        uint32_t ihg = tid_all >> 4;
        uint32_t ih = tid_all & 15u;
        uint32_t h = h_base + ihg * 16u + ih;
        sm.m_smem[ihg][ih] = (s == 0u) ? ((h < n_heads) ? sinks[h] : 0.0f) : -1e30f;
        sm.l_smem[ihg][ih] = (s == 0u) ? 1.0f : 0.0f;
    }
    __syncthreads();

    uint32_t k_ld_row = ((lane >> 4) << 3) | (lane & 7u);
    uint32_t k_ld_col = ((lane >> 3) & 1u) << 3;
    uint32_t p_ld_row = (lane & 15u);
    uint32_t p_ld_col = ((lane >> 4) & 1u) << 3;
    uint32_t v_ld_row = (lane & 15u);
    uint32_t v_ld_col = ((lane >> 4) & 1u) << 3;

    const int32_t* sel = (n_comp_active > 0u) ? (topk_sel + (size_t)t * n_comp_sel) : nullptr;
    for (uint32_t base = kv_beg; base < kv_end; base += 16u) {
        uint32_t cnt = min(16u, kv_end - base);
        if (tid_all < 16u) {
            if (tid_all < cnt) {
                uint32_t gi = base + tid_all;
                if (gi < n_comp_active) {
                    sm.s_row[tid_all] = sel[gi];
                    sm.s_is_comp[tid_all] = 1u;
                } else if (use_tree) {
                    uint32_t k_idx = gi - n_comp_active;
                    if (k_idx < prefix_len) {
                        sm.s_row[tid_all] = (int32_t)kv_ring_pos(win_start + k_idx, max_seq_len);
                    } else {
                        uint32_t j = k_idx - prefix_len;
                        sm.s_row[tid_all] = ((tree_mask >> j) & 1u) ? (int32_t)kv_ring_pos(anchor_pos + j, max_seq_len) : -1;
                    }
                    sm.s_is_comp[tid_all] = 0u;
                } else {
                    sm.s_row[tid_all] = (int32_t)kv_ring_pos(win_start + (gi - n_comp_active), max_seq_len);
                    sm.s_is_comp[tid_all] = 0u;
                }
            } else {
                sm.s_row[tid_all] = -1;
                sm.s_is_comp[tid_all] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t idx = tid_all; idx < 16u * 32u; idx += 256u) {
            uint32_t r = idx >> 5;
            uint32_t c16 = (idx & 31u) << 4;
            int32_t row_id = sm.s_row[r];
            if (row_id >= 0) {
                const uint8_t* src_u8 = sm.s_is_comp[r] ? comp_kv : kv_cache;
                const float* src_sc = sm.s_is_comp[r] ? comp_scales : kv_scales;
                uint4 v = __ldg(reinterpret_cast<const uint4*>(src_u8 + (size_t)(uint32_t)row_id * 512u + c16));
                half2 hsc = __float2half2_rn(__ldg(src_sc + (size_t)(uint32_t)row_id * 8u + (c16 >> 6)));
                half2 h0p = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.x & 0xFFFFu), __NV_E4M3)), hsc);
                half2 h1p = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.x >> 16), __NV_E4M3)), hsc);
                half2 h2p = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.y & 0xFFFFu), __NV_E4M3)), hsc);
                half2 h3p = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.y >> 16), __NV_E4M3)), hsc);
                half2 h4p = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.z & 0xFFFFu), __NV_E4M3)), hsc);
                half2 h5p = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.z >> 16), __NV_E4M3)), hsc);
                half2 h6p = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.w & 0xFFFFu), __NV_E4M3)), hsc);
                half2 h7p = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v.w >> 16), __NV_E4M3)), hsc);
                *reinterpret_cast<uint4*>(&sm.kv_smem[r][c16]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0p), *reinterpret_cast<const uint32_t*>(&h1p),
                    *reinterpret_cast<const uint32_t*>(&h2p), *reinterpret_cast<const uint32_t*>(&h3p));
                *reinterpret_cast<uint4*>(&sm.kv_smem[r][c16 + 8u]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h4p), *reinterpret_cast<const uint32_t*>(&h5p),
                    *reinterpret_cast<const uint32_t*>(&h6p), *reinterpret_cast<const uint32_t*>(&h7p));
            } else {
                *reinterpret_cast<uint4*>(&sm.kv_smem[r][c16]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm.kv_smem[r][c16 + 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (active_hg) {
            float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
            float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;
            #pragma unroll
            for (int dk_i = 0; dk_i < 8; ++dk_i) {
                uint32_t d0 = d_start + (uint32_t)dk_i * 16u;
                uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kv_smem[k_ld_row][d0 + k_ld_col]));
                uint32_t b0, b1, b2, b3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                    : "r"(k_addr));
                mqa_mma_m16n8k16(sc0, sc1, sc2, sc3,
                                 q_reg[dk_i][0], q_reg[dk_i][1], q_reg[dk_i][2], q_reg[dk_i][3], b0, b1);
                mqa_mma_m16n8k16(sc4, sc5, sc6, sc7,
                                 q_reg[dk_i][0], q_reg[dk_i][1], q_reg[dk_i][2], q_reg[dk_i][3], b2, b3);
            }
            sm.s_part[hg][dw][gid][tid * 2u] = sc0;
            sm.s_part[hg][dw][gid][tid * 2u + 1u] = sc1;
            sm.s_part[hg][dw][gid + 8u][tid * 2u] = sc2;
            sm.s_part[hg][dw][gid + 8u][tid * 2u + 1u] = sc3;
            sm.s_part[hg][dw][gid][8u + tid * 2u] = sc4;
            sm.s_part[hg][dw][gid][8u + tid * 2u + 1u] = sc5;
            sm.s_part[hg][dw][gid + 8u][8u + tid * 2u] = sc6;
            sm.s_part[hg][dw][gid + 8u][8u + tid * 2u + 1u] = sc7;
        }
        __syncthreads();

        if (active_hg) {
            uint32_t half_id = lane >> 4;
            uint32_t col = lane & 15u;
            bool col_valid = (col < cnt) && (sm.s_row[col] >= 0);
            uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, col_valid);
            bool has_valid = ((valid_mask >> (half_id * 16u)) & 0xFFFFu) != 0u;
            #pragma unroll
            for (uint32_t rr = 0; rr < 2u; ++rr) {
                uint32_t r = dw * 4u + rr * 2u + half_id;
                float val = -INFINITY;
                if (col_valid) {
                    float sum = sm.s_part[hg][0][r][col] + sm.s_part[hg][1][r][col]
                              + sm.s_part[hg][2][r][col] + sm.s_part[hg][3][r][col];
                    val = sum * scale;
                }
                float mx = val;
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                float m_old = sm.m_smem[hg][r];
                float m_new = has_valid ? fmaxf(m_old, mx) : m_old;
                float alpha = has_valid ? ((m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f) : 1.0f;
                float pw = col_valid ? __expf(val - m_new) : 0.0f;
                float l_tile = pw;
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 1);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 2);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 4);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 8);
                sm.p_smem[hg][r][col] = __float2half(pw);
                if (col == 0u) {
                    sm.m_smem[hg][r] = m_new;
                    sm.l_smem[hg][r] = fmaf(sm.l_smem[hg][r], alpha, l_tile);
                    sm.alpha_smem[hg][r] = alpha;
                }
            }
        }
        __syncthreads();

        if (active_hg) {
            float al0 = sm.alpha_smem[hg][gid];
            float al1 = sm.alpha_smem[hg][gid + 8u];
            uint32_t p_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.p_smem[hg][p_ld_row][p_ld_col]));
            uint32_t a0, a1, a2, a3;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(p_addr));
            #pragma unroll
            for (int j = 0; j < 16; j += 2) {
                uint32_t v_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kv_smem[v_ld_row][d_start + (uint32_t)j * 8u + v_ld_col]));
                uint32_t b0, b1, b2, b3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                    : "r"(v_addr));
                o_reg[j][0] *= al0; o_reg[j][1] *= al0; o_reg[j][2] *= al1; o_reg[j][3] *= al1;
                o_reg[j + 1][0] *= al0; o_reg[j + 1][1] *= al0; o_reg[j + 1][2] *= al1; o_reg[j + 1][3] *= al1;
                mqa_mma_m16n8k16(o_reg[j][0], o_reg[j][1], o_reg[j][2], o_reg[j][3], a0, a1, a2, a3, b0, b1);
                mqa_mma_m16n8k16(o_reg[j + 1][0], o_reg[j + 1][1], o_reg[j + 1][2], o_reg[j + 1][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    if (tid_all < 32u) {
        uint32_t ihg = tid_all >> 4;
        uint32_t ih = tid_all & 15u;
        uint32_t h = h_base + ihg * 16u + ih;
        if (h < n_heads) {
            size_t pidx = ((size_t)s * T + t) * n_heads + h;
            ml_part[pidx * 2u + 0u] = sm.m_smem[ihg][ih];
            ml_part[pidx * 2u + 1u] = sm.l_smem[ihg][ih];
        }
    }
    if (active_hg) {
        if (h0 < n_heads && sm.l_smem[hg][gid] > 0.0f) {
            size_t pidx0 = ((size_t)s * T + t) * n_heads + h0;
            float* op0 = out_part + pidx0 * 512u;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t c0 = d_start + (uint32_t)j * 8u + tid * 2u;
                op0[c0] = o_reg[j][0];
                op0[c0 + 1u] = o_reg[j][1];
            }
        }
        if (h1 < n_heads && sm.l_smem[hg][gid + 8u] > 0.0f) {
            size_t pidx1 = ((size_t)s * T + t) * n_heads + h1;
            float* op1 = out_part + pidx1 * 512u;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t c0 = d_start + (uint32_t)j * 8u + tid * 2u;
                op1[c0] = o_reg[j][2];
                op1[c0 + 1u] = o_reg[j][3];
            }
        }
    }
}

void launch_mqa_sink_attn_dpos_fp8(const float* q, const uint8_t* kv_cache_base, const float* kv_scales_base,
                                   const uint8_t* comp_kv_base, const float* comp_scales_base,
                                   const int32_t* topk_sel, const float* sinks, float* out,
                                   const int32_t* d_pos_slot, uint32_t T, uint32_t max_seq_len,
                                   uint32_t max_comp, uint32_t ratio, uint32_t n_heads, uint32_t head_dim,
                                   uint32_t sliding_window, uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                   uint32_t n_rot, float freq_base,
                                   float* split_out_scratch, float* split_ml_scratch,
                                   const int32_t* d_tree_pos, const uint8_t* d_tree_mask) {
    if (T == 0u || n_heads == 0u || head_dim != 512u) return;
    if (split_out_scratch && split_ml_scratch && T <= 8u && n_heads <= 64u) {
        if (T <= 6u) {
            k_ds_mqa_sink_attn_splitkv_mma_fp8<false, 8u><<<dim3((n_heads + 31u) / 32u, T, 8u), 256, 0, stream>>>(
                q, kv_cache_base, kv_scales_base, comp_kv_base, comp_scales_base, topk_sel, sinks,
                split_out_scratch, split_ml_scratch,
                d_pos_slot, nullptr, T, max_seq_len, max_comp, ratio, n_heads, sliding_window, n_comp_sel,
                scale, n_rot, freq_base, d_tree_pos, d_tree_mask);
            k_ds_mqa_splitkv_reduce_impl<false, 8u><<<dim3(n_heads, T, 1), 32, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, d_pos_slot, T, n_heads, n_rot, freq_base, d_tree_pos);
        } else {
            k_ds_mqa_sink_attn_splitkv_mma_fp8<false, 4u><<<dim3((n_heads + 31u) / 32u, T, 4u), 256, 0, stream>>>(
                q, kv_cache_base, kv_scales_base, comp_kv_base, comp_scales_base, topk_sel, sinks,
                split_out_scratch, split_ml_scratch,
                d_pos_slot, nullptr, T, max_seq_len, max_comp, ratio, n_heads, sliding_window, n_comp_sel,
                scale, n_rot, freq_base, d_tree_pos, d_tree_mask);
            k_ds_mqa_splitkv_reduce_impl<false, 4u><<<dim3(n_heads, T, 1), 32, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, d_pos_slot, T, n_heads, n_rot, freq_base, d_tree_pos);
        }
        return;
    }
    k_ds_mqa_sink_attn_8w_dpos<true><<<dim3((n_heads + 7u) / 8u, T, 1), 256, 0, stream>>>(
        q, kv_cache_base, comp_kv_base, topk_sel, sinks, out, d_pos_slot, T, max_seq_len, max_comp,
        ratio, n_heads, sliding_window, n_comp_sel, scale, n_rot, freq_base,
        kv_scales_base, comp_scales_base);
}

__global__ void k_ds_compact_kv_fp8(uint8_t* __restrict__ kv_cache_base, float* __restrict__ kv_scales_base,
                                    float* __restrict__ comp_raw_kv_base, float* __restrict__ comp_raw_score_base,
                                    uint32_t slot, uint32_t kv_ring_cap, uint32_t comp_raw_cap,
                                    uint32_t anchor_pos, uint32_t src_off, uint32_t count) {
    uint32_t tid = threadIdx.x;
    size_t kv_slot_off = (size_t)slot * (size_t)kv_ring_cap;
    size_t cr_slot_off = (size_t)slot * (size_t)comp_raw_cap;
    // Sequential in ascending j because dst (anchor_pos + 1 + j) < src (anchor_pos + src_off + j) for src_off >= 2.
    for (uint32_t j = 0u; j < count; ++j) {
        size_t kv_s_row = kv_slot_off + (size_t)kv_ring_pos(anchor_pos + src_off + j, kv_ring_cap);
        size_t kv_d_row = kv_slot_off + (size_t)kv_ring_pos(anchor_pos + 1u + j, kv_ring_cap);
        if (tid < 128u) {
            reinterpret_cast<uint32_t*>(kv_cache_base + kv_d_row * 512u)[tid] =
                reinterpret_cast<const uint32_t*>(kv_cache_base + kv_s_row * 512u)[tid];
        }
        if (tid < 8u) {
            kv_scales_base[kv_d_row * 8u + tid] = kv_scales_base[kv_s_row * 8u + tid];
        }
        if ((comp_raw_kv_base != nullptr || comp_raw_score_base != nullptr) && tid < 128u) {
            size_t cr_s_row = cr_slot_off + (size_t)kv_ring_pos(anchor_pos + src_off + j, comp_raw_cap);
            size_t cr_d_row = cr_slot_off + (size_t)kv_ring_pos(anchor_pos + 1u + j, comp_raw_cap);
            if (comp_raw_kv_base != nullptr) {
                reinterpret_cast<float4*>(comp_raw_kv_base + cr_d_row * 512u)[tid] =
                    reinterpret_cast<const float4*>(comp_raw_kv_base + cr_s_row * 512u)[tid];
            }
            if (comp_raw_score_base != nullptr) {
                reinterpret_cast<float4*>(comp_raw_score_base + cr_d_row * 512u)[tid] =
                    reinterpret_cast<const float4*>(comp_raw_score_base + cr_s_row * 512u)[tid];
            }
        }
        __syncthreads();
    }
}

void launch_compact_kv_fp8(uint8_t* kv_cache_base, float* kv_scales_base,
                           float* comp_raw_kv_base, float* comp_raw_score_base,
                           uint32_t slot, uint32_t kv_ring_cap,
                           uint32_t anchor_pos, uint32_t src_off, uint32_t count,
                           cudaStream_t stream, uint32_t comp_raw_cap) {
    if (count == 0u || src_off <= 1u) return;
    uint32_t cr_cap = (comp_raw_cap > 0u) ? comp_raw_cap : kv_ring_cap;
    k_ds_compact_kv_fp8<<<1, 128, 0, stream>>>(
        kv_cache_base, kv_scales_base, comp_raw_kv_base, comp_raw_score_base,
        slot, kv_ring_cap, cr_cap, anchor_pos, src_off, count);
}

void launch_mqa_sink_comp_attn_batched_fp8(const float* q, const uint8_t* kv_cache_base, const float* kv_scales_base,
                                           const uint8_t* comp_kv_base, const float* comp_scales_base,
                                           const int32_t* topk_sel, const float* sinks, float* out,
                                           const int32_t* d_slots, const int32_t* d_pos, uint32_t B,
                                           uint32_t max_seq_len, uint32_t max_comp, uint32_t ratio,
                                           uint32_t n_heads, uint32_t head_dim, uint32_t sliding_window,
                                           uint32_t n_comp_sel, float scale, cudaStream_t stream,
                                           uint32_t n_rot, float freq_base,
                                           float* split_out_scratch, float* split_ml_scratch) {
    if (B == 0u || n_heads == 0u || head_dim != 512u) return;
    if (split_out_scratch && split_ml_scratch && B <= 32u && n_heads <= 64u) {
        if (B <= 4u) {
            k_ds_mqa_sink_attn_splitkv_mma_fp8<true, 8u><<<dim3((n_heads + 31u) / 32u, B, 8u), 256, 0, stream>>>(
                q, kv_cache_base, kv_scales_base, comp_kv_base, comp_scales_base, topk_sel, sinks,
                split_out_scratch, split_ml_scratch,
                d_pos, d_slots, B, max_seq_len, max_comp, ratio, n_heads, sliding_window, n_comp_sel,
                scale, n_rot, freq_base);
            k_ds_mqa_splitkv_reduce_impl<true, 8u><<<dim3(n_heads, B, 1), 32, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, d_pos, B, n_heads, n_rot, freq_base);
        } else {
            k_ds_mqa_sink_attn_splitkv_mma_fp8<true, 4u><<<dim3((n_heads + 31u) / 32u, B, 4u), 256, 0, stream>>>(
                q, kv_cache_base, kv_scales_base, comp_kv_base, comp_scales_base, topk_sel, sinks,
                split_out_scratch, split_ml_scratch,
                d_pos, d_slots, B, max_seq_len, max_comp, ratio, n_heads, sliding_window, n_comp_sel,
                scale, n_rot, freq_base);
            k_ds_mqa_splitkv_reduce_impl<true, 4u><<<dim3(n_heads, B, 1), 32, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, d_pos, B, n_heads, n_rot, freq_base);
        }
        return;
    }
    k_ds_mqa_sink_comp_attn_8w_batched<true><<<dim3((n_heads + 7u) / 8u, B, 1), 256, 0, stream>>>(
        q, kv_cache_base, comp_kv_base, topk_sel, sinks, out, d_slots, d_pos, B,
        max_seq_len, max_comp, ratio, n_heads, sliding_window, n_comp_sel, scale,
        n_rot, freq_base, kv_scales_base, comp_scales_base);
}

__global__ void k_ds_embed_bf16_to_f32(const uint16_t* __restrict__ embed_bf16,
                                       const int32_t* __restrict__ d_toks,
                                       float* __restrict__ out_f32,
                                       uint32_t T, uint32_t D, uint32_t vocab_size) {
    uint32_t t = blockIdx.y;
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int32_t raw_id = d_toks[t];
    uint32_t tid = (raw_id < 0) ? 0u : ((uint32_t)raw_id >= vocab_size ? (vocab_size - 1u) : (uint32_t)raw_id);
    uint32_t d = d4 * 4u;
    if (d + 3u < D) {
        uint2 v = *reinterpret_cast<const uint2*>(embed_bf16 + (size_t)tid * D + d);
        float4 o;
        o.x = __uint_as_float((v.x & 0xFFFFu) << 16);
        o.y = __uint_as_float(v.x & 0xFFFF0000u);
        o.z = __uint_as_float((v.y & 0xFFFFu) << 16);
        o.w = __uint_as_float(v.y & 0xFFFF0000u);
        *reinterpret_cast<float4*>(out_f32 + (size_t)t * D + d) = o;
    } else {
        for (uint32_t k = d; k < D && k < d + 4u; ++k) {
            out_f32[(size_t)t * D + k] = __uint_as_float((uint32_t)embed_bf16[(size_t)tid * D + k] << 16);
        }
    }
}

__global__ void k_ds_verify_accept_prepare_draft(const int32_t* __restrict__ d_verify_in,
                                                 const int32_t* __restrict__ d_verify_out,
                                                 int32_t* __restrict__ d_out_emitted,
                                                 int32_t* __restrict__ d_pos_slot,
                                                 int32_t* __restrict__ d_markov_toks,
                                                 int32_t* __restrict__ d_embed_toks,
                                                 uint32_t cur_k, int32_t start_pos, int32_t slot_id,
                                                 uint32_t next_B, int32_t mask_token_id,
                                                 uint32_t sib0_off, uint32_t sib0_len,
                                                 uint32_t sib1_off, uint32_t sib1_len,
                                                 uint32_t sib0_depth, uint32_t sib1_depth) {
    if (threadIdx.x != 0u) return;
    uint32_t acc = 0u;
    uint32_t src_off = 1u;
    uint32_t fork_depth = 0u;
    int32_t next_anchor = d_verify_out[0];
    if (cur_k > 0u && d_verify_out[0] == d_verify_in[1u]) {
        for (uint32_t j = 0u; j < cur_k; ++j) {
            if (d_verify_out[j] == d_verify_in[j + 1u]) ++acc;
            else break;
        }
        next_anchor = d_verify_out[acc];
        if (acc == 1u) {
            if (sib0_len > 0u && sib0_depth == 1u && d_verify_out[1u] == d_verify_in[sib0_off]) {
                src_off = sib0_off;
                fork_depth = 1u;
                acc = 2u;
                for (uint32_t j = 1u; j < sib0_len; ++j) {
                    if (d_verify_out[sib0_off + j - 1u] == d_verify_in[sib0_off + j]) ++acc;
                    else break;
                }
                next_anchor = d_verify_out[sib0_off + acc - 2u];
            } else if (sib1_len > 0u && sib1_depth == 1u && d_verify_out[1u] == d_verify_in[sib1_off]) {
                src_off = sib1_off;
                fork_depth = 1u;
                acc = 2u;
                for (uint32_t j = 1u; j < sib1_len; ++j) {
                    if (d_verify_out[sib1_off + j - 1u] == d_verify_in[sib1_off + j]) ++acc;
                    else break;
                }
                next_anchor = d_verify_out[sib1_off + acc - 2u];
            }
        }
    } else if (sib0_len > 0u && sib0_depth == 0u && d_verify_out[0] == d_verify_in[sib0_off]) {
        src_off = sib0_off;
        acc = 1u;
        for (uint32_t j = 1u; j < sib0_len; ++j) {
            if (d_verify_out[sib0_off + j - 1u] == d_verify_in[sib0_off + j]) ++acc;
            else break;
        }
        next_anchor = d_verify_out[sib0_off + acc - 1u];
    } else if (sib1_len > 0u && sib1_depth == 0u && d_verify_out[0] == d_verify_in[sib1_off]) {
        src_off = sib1_off;
        acc = 1u;
        for (uint32_t j = 1u; j < sib1_len; ++j) {
            if (d_verify_out[sib1_off + j - 1u] == d_verify_in[sib1_off + j]) ++acc;
            else break;
        }
        next_anchor = d_verify_out[sib1_off + acc - 1u];
    }
    int32_t emitted = (int32_t)(acc + 1u);
    d_out_emitted[0] = emitted;
    d_out_emitted[1] = (int32_t)src_off;
    d_out_emitted[2] = (int32_t)fork_depth;
    d_pos_slot[0] = start_pos + emitted;
    d_pos_slot[1] = slot_id;
    d_markov_toks[0] = next_anchor;
    if (next_B > 0u) {
        d_embed_toks[0] = next_anchor;
        for (uint32_t i = 1u; i < next_B; ++i) {
            d_embed_toks[i] = mask_token_id;
        }
    }
}

__global__ void k_ds_dspark_kv_ring_write_dcount(const float* __restrict__ src_kv,
                                                 float* __restrict__ kv_ring_slot,
                                                 const int32_t* __restrict__ d_count,
                                                 uint32_t max_count, uint32_t start_pos,
                                                 uint32_t n_swa, uint32_t head_dim) {
    uint32_t t = blockIdx.y;
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cnt = (uint32_t)d_count[0];
    if (t >= cnt || t >= max_count || d >= head_dim) return;
    uint32_t src_off = (uint32_t)d_count[1];
    uint32_t fork_depth = (uint32_t)d_count[2];
    uint32_t src_row = (t <= fork_depth) ? t : (src_off + t - 1u - fork_depth);
    uint32_t r = (start_pos + t) % n_swa;
    kv_ring_slot[(size_t)r * head_dim + d] = src_kv[(size_t)src_row * head_dim + d];
}

void launch_embed_bf16_to_f32(const uint16_t* embed_bf16, const int32_t* d_toks, float* out_f32,
                              uint32_t T, uint32_t D, uint32_t vocab_size, cudaStream_t stream) {
    if (T == 0u || D == 0u || vocab_size == 0u) return;
    uint32_t d4 = (D + 3u) >> 2;
    k_ds_embed_bf16_to_f32<<<dim3((d4 + 255u) / 256u, T, 1), 256, 0, stream>>>(
        embed_bf16, d_toks, out_f32, T, D, vocab_size);
}

void launch_verify_accept_prepare_draft(const int32_t* d_verify_in, const int32_t* d_verify_out,
                                        int32_t* d_out_emitted, int32_t* d_pos_slot,
                                        int32_t* d_markov_toks, int32_t* d_embed_toks,
                                        uint32_t cur_k, int32_t start_pos, int32_t slot_id,
                                        uint32_t next_B, int32_t mask_token_id, cudaStream_t stream,
                                        uint32_t sib0_off, uint32_t sib0_len,
                                        uint32_t sib1_off, uint32_t sib1_len,
                                        uint32_t sib0_depth, uint32_t sib1_depth) {
    k_ds_verify_accept_prepare_draft<<<1, 32, 0, stream>>>(
        d_verify_in, d_verify_out, d_out_emitted, d_pos_slot, d_markov_toks, d_embed_toks,
        cur_k, start_pos, slot_id, next_B, mask_token_id, sib0_off, sib0_len, sib1_off, sib1_len,
        sib0_depth, sib1_depth);
}

void launch_dspark_kv_ring_write_dcount(const float* src_kv, float* kv_ring_slot,
                                        const int32_t* d_count, uint32_t max_count,
                                        uint32_t start_pos, uint32_t n_swa, uint32_t head_dim,
                                        cudaStream_t stream) {
    if (max_count == 0u || n_swa == 0u || head_dim == 0u) return;
    k_ds_dspark_kv_ring_write_dcount<<<dim3((head_dim + 255u) / 256u, max_count, 1), 256, 0, stream>>>(
        src_kv, kv_ring_slot, d_count, max_count, start_pos, n_swa, head_dim);
}

__global__ void k_ds_batch_verify_accept_prepare_draft(const int32_t* __restrict__ d_verify_in,
                                                       const int32_t* __restrict__ d_verify_out,
                                                       const int32_t* __restrict__ d_seq_meta,
                                                       int32_t* __restrict__ d_out_emitted,
                                                       int32_t* __restrict__ d_batch_slots,
                                                       int32_t* __restrict__ d_batch_pos,
                                                       int32_t* __restrict__ d_markov_toks,
                                                       int32_t* __restrict__ d_embed_toks,
                                                       uint32_t S, uint32_t next_L, int32_t mask_token_id) {
    uint32_t s = threadIdx.x;
    if (s >= S) return;
    int32_t off = d_seq_meta[s];
    int32_t L = d_seq_meta[8u + s];
    int32_t slot = d_seq_meta[16u + s];
    int32_t start_pos = d_seq_meta[24u + s];
    int32_t k = (L > 0) ? (L - 1) : 0;
    int32_t acc = 0;
    for (int32_t j = 0; j < k; ++j) {
        if (d_verify_out[off + j] == d_verify_in[off + j + 1]) ++acc;
        else break;
    }
    int32_t emitted = acc + 1;
    int32_t next_anchor = d_verify_out[off + acc];
    int32_t next_pos = start_pos + emitted;
    d_out_emitted[s] = emitted;
    d_batch_slots[s] = slot;
    d_batch_slots[16u + s] = next_pos;
    uint32_t mt_off = s * (next_L + 1u);
    d_markov_toks[mt_off] = next_anchor;
    for (uint32_t i = 0u; i < next_L; ++i) {
        d_batch_pos[s * next_L + i] = next_pos + (int32_t)i;
        d_embed_toks[s * next_L + i] = (i == 0u) ? next_anchor : mask_token_id;
        d_markov_toks[mt_off + i + 1u] = 0;
    }
}

__global__ void k_ds_dspark_kv_ring_write_ragged_dcount(const float* __restrict__ src_kv,
                                                        float* __restrict__ kv_ring_base,
                                                        const int32_t* __restrict__ d_seq_meta,
                                                        const int32_t* __restrict__ d_emitted,
                                                        uint32_t S, uint32_t max_L,
                                                        uint32_t n_swa, uint32_t head_dim) {
    uint32_t s = blockIdx.z;
    uint32_t t = blockIdx.y;
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S || t >= max_L || d >= head_dim) return;
    uint32_t emitted = (uint32_t)d_emitted[s];
    if (t >= emitted) return;
    uint32_t off = (uint32_t)d_seq_meta[s];
    uint32_t slot = (uint32_t)d_seq_meta[16u + s];
    uint32_t start_pos = (uint32_t)d_seq_meta[24u + s];
    uint32_t r = (start_pos + t) % n_swa;
    size_t dst_idx = ((size_t)slot * (size_t)n_swa + (size_t)r) * (size_t)head_dim + (size_t)d;
    size_t src_idx = (size_t)(off + t) * (size_t)head_dim + (size_t)d;
    kv_ring_base[dst_idx] = src_kv[src_idx];
}

void launch_batch_verify_accept_prepare_draft(const int32_t* d_verify_in, const int32_t* d_verify_out,
                                              const int32_t* d_seq_meta, int32_t* d_out_emitted,
                                              int32_t* d_batch_slots, int32_t* d_batch_pos,
                                              int32_t* d_markov_toks, int32_t* d_embed_toks,
                                              uint32_t S, uint32_t next_L, int32_t mask_token_id,
                                              cudaStream_t stream) {
    if (S == 0u || next_L == 0u) return;
    k_ds_batch_verify_accept_prepare_draft<<<1, 32, 0, stream>>>(
        d_verify_in, d_verify_out, d_seq_meta, d_out_emitted,
        d_batch_slots, d_batch_pos, d_markov_toks, d_embed_toks,
        S, next_L, mask_token_id);
}

void launch_dspark_kv_ring_write_ragged_dcount(const float* src_kv, float* kv_ring_base,
                                               const int32_t* d_seq_meta, const int32_t* d_emitted,
                                               uint32_t S, uint32_t max_L, uint32_t n_swa,
                                               uint32_t head_dim, cudaStream_t stream) {
    if (S == 0u || max_L == 0u || n_swa == 0u || head_dim == 0u) return;
    k_ds_dspark_kv_ring_write_ragged_dcount<<<dim3((head_dim + 255u) / 256u, max_L, S), 256, 0, stream>>>(
        src_kv, kv_ring_base, d_seq_meta, d_emitted, S, max_L, n_swa, head_dim);
}

namespace {
struct HcMixScratch {
    float* sk_part = nullptr;
    uint32_t* ticket = nullptr;
    void ensure(cudaStream_t stream) {
        if (!sk_part) {
            cudaMalloc(&sk_part, 8u * 8u * 24u * sizeof(float));
            cudaMalloc(&ticket, sizeof(uint32_t));
            cudaMemsetAsync(ticket, 0, sizeof(uint32_t), stream);
        }
    }
    ~HcMixScratch() {
        if (sk_part) cudaFree(sk_part);
        if (ticket) cudaFree(ticket);
    }
};
static HcMixScratch& hc_mix_scratch(cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    static std::mutex mu;
    static std::map<std::pair<int, cudaStream_t>, std::unique_ptr<HcMixScratch>> pool;
    std::lock_guard<std::mutex> lk(mu);
    auto& ptr = pool[{dev, stream}];
    if (!ptr) ptr = std::make_unique<HcMixScratch>();
    return *ptr;
}
}

template <uint32_t M_STATIC>
__global__ void k_gguf_gemv_bf16_xbf16_hc_mixes(const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
                                                float* __restrict__ sk_part, uint32_t* __restrict__ d_ticket,
                                                const float* __restrict__ scale, const float* __restrict__ base,
                                                const float* __restrict__ inv_rms,
                                                float* __restrict__ out_pre, float* __restrict__ out_post, float* __restrict__ out_comb,
                                                uint32_t K, uint32_t sk, uint32_t sinkhorn_iters, float hc_eps) {
    uint32_t n = blockIdx.x;
    uint32_t sk_id = blockIdx.y;
    if (n >= 24u) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t k8 = K >> 3;
    uint32_t per = (k8 + sk - 1u) / sk;
    uint32_t i_start = sk_id * per;
    uint32_t i_end = min(k8, i_start + per);

    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * (size_t)K * 2u);
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    float acc[M_STATIC];
    #pragma unroll
    for (uint32_t m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (uint32_t i = i_start + tid; i < i_end; i += 256u) {
        uint4 wv = __ldg(w4 + i);
        float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
        float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
        float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        float w4f = __uint_as_float((wv.z & 0xFFFFu) << 16);
        float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
        float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
        #pragma unroll
        for (uint32_t m = 0; m < M_STATIC; ++m) {
            uint4 xv = __ldg(x4 + (size_t)m * k8 + i);
            float a = acc[m];
            a = fmaf(__uint_as_float((xv.x & 0xFFFFu) << 16), w0, a);
            a = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w1, a);
            a = fmaf(__uint_as_float((xv.y & 0xFFFFu) << 16), w2, a);
            a = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w3, a);
            a = fmaf(__uint_as_float((xv.z & 0xFFFFu) << 16), w4f, a);
            a = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), w5, a);
            a = fmaf(__uint_as_float((xv.w & 0xFFFFu) << 16), w6, a);
            a = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), w7, a);
            acc[m] = a;
        }
    }
    __shared__ float s_w[M_STATIC][8];
    __shared__ uint32_t s_is_last;
    #pragma unroll
    for (uint32_t m = 0; m < M_STATIC; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        #pragma unroll
        for (uint32_t m = 0; m < M_STATIC; ++m) {
            float v = (lane < 8u) ? s_w[m][lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0u) sk_part[((size_t)sk_id * M_STATIC + m) * 24u + n] = v;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        uint32_t arrived = atomicAdd(d_ticket, 1u) + 1u;
        uint32_t last = (arrived == 24u * sk) ? 1u : 0u;
        if (last) *d_ticket = 0u;
        s_is_last = last;
    }
    __syncthreads();

    if (s_is_last && warp < M_STATIC) {
        uint32_t t = warp;
        float raw_v = 0.0f;
        if (lane < 24u) {
            for (uint32_t s = 0u; s < sk; ++s) {
                raw_v += __ldcg(&sk_part[((size_t)s * M_STATIC + t) * 24u + lane]);
            }
        }
        float inv = inv_rms ? inv_rms[t] : 1.0f;
        float s_pre = scale[0] * inv, s_post = scale[1] * inv, s_comb = scale[2] * inv;
        float raw_post = __shfl_sync(0xFFFFFFFFu, raw_v, (int)(lane + 4u));
        float raw_comb = __shfl_sync(0xFFFFFFFFu, raw_v, (int)(lane + 8u));
        if (lane < 4u) {
            float vp = raw_v * s_pre + base[lane];
            out_pre[(size_t)t * 4u + lane] = (1.0f / (1.0f + __expf(-vp))) + hc_eps;
            float vo = raw_post * s_post + base[4u + lane];
            out_post[(size_t)t * 4u + lane] = 2.0f / (1.0f + __expf(-vo));
        }
        float v = (lane < 16u) ? (raw_comb * s_comb + base[8u + lane]) : -1e30f;
        float rmax = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        float ev = (lane < 16u) ? __expf(v - rmax) : 0.0f;
        float rsum = ev + __shfl_xor_sync(0xFFFFFFFFu, ev, 1);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
        float m = (lane < 16u) ? (ev / fmaxf(rsum, 1e-20f) + hc_eps) : 0.0f;
        for (uint32_t it = 0; it < sinkhorn_iters; ++it) {
            if (it > 0u) {
                float rs = m + __shfl_xor_sync(0xFFFFFFFFu, m, 1);
                rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
                m = __fdividef(m, rs + hc_eps);
            }
            float cs = m + __shfl_xor_sync(0xFFFFFFFFu, m, 4);
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
            m = __fdividef(m, cs + hc_eps);
        }
        if (lane < 16u) out_comb[(size_t)t * 16u + lane] = m;
    }
}

void launch_gemv_xbf16_hc_mixes(const uint16_t* streams, const uint8_t* fn_bf16,
                                const float* scale, const float* base, const float* inv_rms,
                                float* out_pre, float* out_post, float* out_comb,
                                uint32_t T, uint32_t K, uint32_t sinkhorn_iters, float hc_eps,
                                cudaStream_t stream) {
    if (T == 0u || T > 8u || K == 0u) return;
    auto& sc = hc_mix_scratch(stream);
    sc.ensure(stream);
    uint32_t sk = 4u;
    dim3 grid(24u, sk, 1u);
    float* skp = sc.sk_part;
    uint32_t* tkt = sc.ticket;
    switch (T) {
        case 1u: k_gguf_gemv_bf16_xbf16_hc_mixes<1u><<<grid, 256, 0, stream>>>(streams, fn_bf16, skp, tkt, scale, base, inv_rms, out_pre, out_post, out_comb, K, sk, sinkhorn_iters, hc_eps); break;
        case 2u: k_gguf_gemv_bf16_xbf16_hc_mixes<2u><<<grid, 256, 0, stream>>>(streams, fn_bf16, skp, tkt, scale, base, inv_rms, out_pre, out_post, out_comb, K, sk, sinkhorn_iters, hc_eps); break;
        case 3u: k_gguf_gemv_bf16_xbf16_hc_mixes<3u><<<grid, 256, 0, stream>>>(streams, fn_bf16, skp, tkt, scale, base, inv_rms, out_pre, out_post, out_comb, K, sk, sinkhorn_iters, hc_eps); break;
        case 4u: k_gguf_gemv_bf16_xbf16_hc_mixes<4u><<<grid, 256, 0, stream>>>(streams, fn_bf16, skp, tkt, scale, base, inv_rms, out_pre, out_post, out_comb, K, sk, sinkhorn_iters, hc_eps); break;
        case 5u: k_gguf_gemv_bf16_xbf16_hc_mixes<5u><<<grid, 256, 0, stream>>>(streams, fn_bf16, skp, tkt, scale, base, inv_rms, out_pre, out_post, out_comb, K, sk, sinkhorn_iters, hc_eps); break;
        case 6u: k_gguf_gemv_bf16_xbf16_hc_mixes<6u><<<grid, 256, 0, stream>>>(streams, fn_bf16, skp, tkt, scale, base, inv_rms, out_pre, out_post, out_comb, K, sk, sinkhorn_iters, hc_eps); break;
        case 7u: k_gguf_gemv_bf16_xbf16_hc_mixes<7u><<<grid, 256, 0, stream>>>(streams, fn_bf16, skp, tkt, scale, base, inv_rms, out_pre, out_post, out_comb, K, sk, sinkhorn_iters, hc_eps); break;
        case 8u: k_gguf_gemv_bf16_xbf16_hc_mixes<8u><<<grid, 256, 0, stream>>>(streams, fn_bf16, skp, tkt, scale, base, inv_rms, out_pre, out_post, out_comb, K, sk, sinkhorn_iters, hc_eps); break;
        default: break;
    }
}

__global__ void k_slice_cols_f32_v4(const float* __restrict__ src, float* __restrict__ dst,
                                    uint32_t T, uint32_t full_K, uint32_t local_K, uint32_t col_off) {
    uint32_t lk4 = local_K >> 2;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = T * lk4;
    if (idx >= total) return;
    uint32_t t = idx / lk4;
    uint32_t k4 = idx - t * lk4;
    const float4* sp = reinterpret_cast<const float4*>(src + (size_t)t * full_K + col_off);
    float4* dp = reinterpret_cast<float4*>(dst + (size_t)t * local_K);
    dp[k4] = sp[k4];
}

__global__ void k_slice_cols_f32(const float* __restrict__ src, float* __restrict__ dst,
                                 uint32_t T, uint32_t full_K, uint32_t local_K, uint32_t col_off) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = T * local_K;
    if (idx >= total) return;
    uint32_t t = idx / local_K;
    uint32_t k = idx - t * local_K;
    dst[(size_t)t * local_K + k] = src[(size_t)t * full_K + col_off + k];
}

void launch_slice_cols_f32(const float* src, float* dst, uint32_t T, uint32_t full_K,
                           uint32_t local_K, uint32_t col_off, cudaStream_t stream) {
    if (T == 0u || local_K == 0u) return;
    if (((full_K | local_K | col_off) & 3u) == 0u) {
        uint32_t total = T * (local_K >> 2);
        k_slice_cols_f32_v4<<<(total + 255u) / 256u, 256, 0, stream>>>(src, dst, T, full_K, local_K, col_off);
    } else {
        uint32_t total = T * local_K;
        k_slice_cols_f32<<<(total + 255u) / 256u, 256, 0, stream>>>(src, dst, T, full_K, local_K, col_off);
    }
}

__global__ void k_cold_moe_remap_ids(const int32_t* __restrict__ topk_ids,
                                     const int32_t* __restrict__ expert_to_slot,
                                     int32_t* __restrict__ out_hot_ids,
                                     uint32_t* __restrict__ out_cold_flag,
                                     uint64_t* __restrict__ layer_hit_counts,
                                     uint32_t n_slots, uint32_t n_experts,
                                     int32_t* __restrict__ out_dyn_ids,
                                     uint32_t n_hot,
                                     uint32_t* __restrict__ out_dyn_hit_count,
                                     uint32_t* __restrict__ out_dyn_slot_hits,
                                     uint32_t* __restrict__ out_first_miss_layer,
                                     uint32_t layer_idx) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_slots) return;
    int32_t e = topk_ids[i];
    if (e >= 0 && (uint32_t)e < n_experts) {
        if (layer_hit_counts != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&layer_hit_counts[(uint32_t)e]), 1ULL);
        }
        if (expert_to_slot != nullptr) {
            int32_t s = expert_to_slot[(uint32_t)e];
            if (s < 0) {
                if (out_hot_ids != nullptr) out_hot_ids[i] = -1;
                if (out_dyn_ids != nullptr) out_dyn_ids[i] = -1;
                if (out_cold_flag != nullptr) {
                    atomicOr(out_cold_flag, 1u);
                }
                if (out_first_miss_layer != nullptr) {
                    atomicMin(out_first_miss_layer, layer_idx);
                }
            } else if (out_dyn_ids != nullptr && (uint32_t)s >= n_hot) {
                int32_t dyn = s - (int32_t)n_hot;
                if (out_hot_ids != nullptr) out_hot_ids[i] = -1;
                out_dyn_ids[i] = dyn;
                if (out_dyn_hit_count != nullptr) {
                    atomicAdd(out_dyn_hit_count, 1u);
                }
                if (out_dyn_slot_hits != nullptr) {
                    atomicAdd(&out_dyn_slot_hits[(uint32_t)dyn], 1u);
                }
            } else {
                if (out_hot_ids != nullptr) out_hot_ids[i] = s;
                if (out_dyn_ids != nullptr) out_dyn_ids[i] = -1;
            }
        } else {
            if (out_hot_ids != nullptr) out_hot_ids[i] = e;
            if (out_dyn_ids != nullptr) out_dyn_ids[i] = -1;
        }
    } else {
        if (out_hot_ids != nullptr) out_hot_ids[i] = -1;
        if (out_dyn_ids != nullptr) out_dyn_ids[i] = -1;
    }
}

void launch_cold_moe_remap_ids(const int32_t* topk_ids, const int32_t* expert_to_slot,
                               int32_t* out_hot_ids, uint32_t* out_cold_flag,
                               uint64_t* layer_hit_counts,
                               uint32_t n_slots, uint32_t n_experts,
                               cudaStream_t stream,
                               int32_t* out_dyn_ids,
                               uint32_t n_hot,
                               uint32_t* out_dyn_hit_count,
                               uint32_t* out_dyn_slot_hits,
                               uint32_t* out_first_miss_layer,
                               uint32_t layer_idx) {
    if (n_slots == 0u || n_experts == 0u) return;
    k_cold_moe_remap_ids<<<(n_slots + 255u) / 256u, 256, 0, stream>>>(
        topk_ids, expert_to_slot, out_hot_ids, out_cold_flag, layer_hit_counts,
        n_slots, n_experts, out_dyn_ids, n_hot, out_dyn_hit_count, out_dyn_slot_hits,
        out_first_miss_layer, layer_idx);
}

__global__ void k_ds_markov_bias_add_i8(const float* __restrict__ base_logits,
                                        const uint16_t* __restrict__ W1,
                                        const int8_t* __restrict__ W2_i8,
                                        const float* __restrict__ W2_scale,
                                        const int32_t* __restrict__ prev_tok_buf,
                                        float* __restrict__ out_logits,
                                        uint32_t V, uint32_t R, uint32_t V_w1) {
    __shared__ float s_w1[512];
    __shared__ int32_t s_w1_i8[128];
    __shared__ float s_w1_sc;
    __shared__ float s_max[4];

    int32_t prev = prev_tok_buf[0];
    uint32_t pt = (prev >= 0 && (uint32_t)prev < V_w1) ? (uint32_t)prev : 0u;
    const uint16_t* w1p = W1 + (size_t)pt * R;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    float amax = 0.0f;
    for (uint32_t r = threadIdx.x; r < R; r += blockDim.x) {
        float fv = __uint_as_float((uint32_t)w1p[r] << 16);
        s_w1[r] = fv;
        amax = fmaxf(amax, fabsf(fv));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if (lane == 0u) s_max[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        s_w1_sc = (m > 0.0f) ? (m / 127.0f) : 0.0f;
    }
    __syncthreads();
    float inv_sc = (s_w1_sc > 0.0f) ? (1.0f / s_w1_sc) : 0.0f;
    uint32_t r4 = R >> 2;
    for (uint32_t i = threadIdx.x; i < r4; i += blockDim.x) {
        uint32_t rb = i << 2;
        int32_t q0 = max(-127, min(127, __float2int_rn(s_w1[rb + 0u] * inv_sc)));
        int32_t q1 = max(-127, min(127, __float2int_rn(s_w1[rb + 1u] * inv_sc)));
        int32_t q2 = max(-127, min(127, __float2int_rn(s_w1[rb + 2u] * inv_sc)));
        int32_t q3 = max(-127, min(127, __float2int_rn(s_w1[rb + 3u] * inv_sc)));
        s_w1_i8[i] = (int32_t)(((uint32_t)(uint8_t)(int8_t)q0) |
                               ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                               ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
                               ((uint32_t)(uint8_t)(int8_t)q3 << 24));
    }
    __syncthreads();

    uint32_t sub = threadIdx.x >> 3;
    uint32_t sl = threadIdx.x & 7u;
    uint32_t v = blockIdx.x * 16u + sub;
    if (v >= V) return;
    const int32_t* w2p = reinterpret_cast<const int32_t*>(W2_i8 + (size_t)v * R);
    int32_t acc = 0;
    for (uint32_t i = sl; i < r4; i += 8u) {
        acc = __dp4a(s_w1_i8[i], w2p[i], acc);
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (sl == 0u) {
        out_logits[v] = base_logits[v] + (float)acc * (s_w1_sc * W2_scale[v]);
    }
}

void launch_markov_bias_add_i8(const float* base_logits, const uint16_t* w1_bf16,
                               const int8_t* w2_i8, const float* w2_scale,
                               const int32_t* prev_tok_buf, float* out_logits,
                               uint32_t vocab_size, uint32_t rank, cudaStream_t stream,
                               uint32_t w1_vocab_size) {
    if (vocab_size == 0u || rank == 0u) return;
    uint32_t v_w1 = w1_vocab_size ? w1_vocab_size : vocab_size;
    k_ds_markov_bias_add_i8<<<(vocab_size + 15u) / 16u, 128, 0, stream>>>(
        base_logits, w1_bf16, w2_i8, w2_scale, prev_tok_buf, out_logits, vocab_size, rank, v_w1);
}

__global__ void k_ds_pack_topk_rows(const uint32_t* __restrict__ d_sums_u32,
                                    const DsparkSampledCand* __restrict__ d_cands,
                                    uint32_t cand_stride,
                                    DsparkTopKShardRow* __restrict__ d_out_rows,
                                    uint32_t M) {
    uint32_t m = blockIdx.x;
    if (m >= M) return;
    uint32_t tid = threadIdx.x;
    DsparkTopKShardRow& dst = d_out_rows[m];
    const uint32_t* sp = d_sums_u32 + (size_t)m * 4u;
    int32_t cnt = (int32_t)sp[3];
    if (cnt < 0) cnt = 0;
    if (cnt > kDsparkSampledMaxK) cnt = kDsparkSampledMaxK;
    if (tid == 0u) {
        dst.local_max = __uint_as_float(sp[0]);
        dst.local_sum = __uint_as_float(sp[1]);
        dst.u_bound = __uint_as_float(sp[2]);
        dst.count = cnt;
    }
    if (tid < (uint32_t)kDsparkSampledMaxK) {
        if ((int32_t)tid < cnt) {
            dst.cands[tid] = d_cands[(size_t)m * cand_stride + tid];
        } else {
            dst.cands[tid] = {0.0f, 0};
        }
    }
}

void launch_dspark_pack_topk_rows(const void* d_sums, const void* d_cands, uint32_t cand_stride,
                                  DsparkTopKShardRow* d_out_rows, uint32_t M, cudaStream_t stream) {
    if (M == 0u) return;
    k_ds_pack_topk_rows<<<M, 64, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(d_sums),
        reinterpret_cast<const DsparkSampledCand*>(d_cands),
        cand_stride, d_out_rows, M);
}

__global__ void k_ds_sampled_verify_prepare_draft(
    const DsparkTopKShardRow* __restrict__ d_shards_ag,
    int num_shards,
    int T,
    int vocab_size,
    float temp,
    float top_p,
    int top_k,
    uint64_t step_seed,
    const DsparkDist* __restrict__ d_draft_q,
    const int32_t* __restrict__ d_verify_in,
    int32_t* __restrict__ d_out_emitted,
    int32_t* __restrict__ d_pos_slot,
    int32_t* __restrict__ d_markov_toks,
    int32_t* __restrict__ d_embed_toks,
    DsparkChainedSampledResult* __restrict__ d_res,
    int32_t start_pos,
    int32_t slot_id,
    uint32_t next_B,
    int32_t mask_token_id) {
    __shared__ DsparkDist s_target_p[kDsparkSampledMaxDraft];
    int rows = (T > kDsparkSampledMaxDraft) ? kDsparkSampledMaxDraft : T;
    if ((int)threadIdx.x < rows) {
        int r = (int)threadIdx.x;
        const DsparkTopKShardRow* ptrs[2];
        ptrs[0] = d_shards_ag + r;
        ptrs[1] = (num_shards > 1) ? (d_shards_ag + T + r) : nullptr;
        dspark_merge_shards_topk_topp(ptrs, num_shards, vocab_size, temp, top_p, top_k, s_target_p[r]);
    }
    __syncwarp();
    if (threadIdx.x != 0u) return;
    int cur_k = (rows > 0) ? (rows - 1) : 0;
    DsparkVerifySampledOut vout = dspark_verify_rejection_sample(
        s_target_p, d_draft_q, d_verify_in + 1, cur_k, step_seed);
    int32_t emitted = vout.accepted + 1;
    d_out_emitted[0] = emitted;
    d_out_emitted[1] = 1;
    d_out_emitted[2] = 0;
    d_pos_slot[0] = start_pos + emitted;
    d_pos_slot[1] = slot_id;
    d_markov_toks[0] = vout.bonus_tok;
    if (next_B > 0u) {
        d_embed_toks[0] = vout.bonus_tok;
        for (uint32_t i = 1u; i < next_B; ++i) {
            d_embed_toks[i] = mask_token_id;
        }
    }
    if (d_res) {
        d_res->accepted = vout.accepted;
        d_res->bonus_tok = vout.bonus_tok;
        d_res->emitted = emitted;
    }
}

void launch_dspark_sampled_verify_prepare_draft(
    const DsparkTopKShardRow* d_shards_ag,
    int num_shards,
    int T,
    int vocab_size,
    float temp,
    float top_p,
    int top_k,
    uint64_t step_seed,
    const DsparkDist* d_draft_q,
    const int32_t* d_verify_in,
    int32_t* d_out_emitted,
    int32_t* d_pos_slot,
    int32_t* d_markov_toks,
    int32_t* d_embed_toks,
    DsparkChainedSampledResult* d_res,
    int32_t start_pos,
    int32_t slot_id,
    uint32_t next_B,
    int32_t mask_token_id,
    cudaStream_t stream) {
    k_ds_sampled_verify_prepare_draft<<<1, 32, 0, stream>>>(
        d_shards_ag, num_shards, T, vocab_size, temp, top_p, top_k, step_seed,
        d_draft_q, d_verify_in, d_out_emitted, d_pos_slot, d_markov_toks, d_embed_toks,
        d_res, start_pos, slot_id, next_B, mask_token_id);
}

__global__ void k_ds_sampled_markov_step(
    const DsparkTopKShardRow* __restrict__ d_shards_ag,
    int num_shards,
    int vocab_size,
    float temp,
    float top_p,
    int top_k,
    uint64_t step_seed,
    uint32_t step_i,
    DsparkDist* __restrict__ d_draft_q,
    int32_t* __restrict__ d_markov_toks,
    DsparkChainedSampledResult* __restrict__ d_res) {
    __shared__ DsparkDist s_qi;
    if (threadIdx.x != 0u) return;
    const DsparkTopKShardRow* ptrs[2];
    ptrs[0] = d_shards_ag;
    ptrs[1] = (num_shards > 1) ? (d_shards_ag + 1) : nullptr;
    dspark_merge_shards_topk_topp(ptrs, num_shards, vocab_size, temp, top_p, top_k, s_qi);
    d_draft_q[step_i] = s_qi;
    double u = dspark_rng_uniform01(step_seed, 1u, step_i);
    int32_t tok = dspark_sample_from_dist(s_qi, u);
    d_markov_toks[step_i + 1u] = tok;
    if (d_res && step_i < (uint32_t)kDsparkSampledMaxDraft) {
        d_res->next_drafts[step_i] = tok;
    }
}

void launch_dspark_sampled_markov_step(
    const DsparkTopKShardRow* d_shards_ag,
    int num_shards,
    int vocab_size,
    float temp,
    float top_p,
    int top_k,
    uint64_t step_seed,
    uint32_t step_i,
    DsparkDist* d_draft_q,
    int32_t* d_markov_toks,
    DsparkChainedSampledResult* d_res,
    cudaStream_t stream) {
    k_ds_sampled_markov_step<<<1, 32, 0, stream>>>(
        d_shards_ag, num_shards, vocab_size, temp, top_p, top_k, step_seed, step_i,
        d_draft_q, d_markov_toks, d_res);
}

}
