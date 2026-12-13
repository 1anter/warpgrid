#pragma once
#include "models/ergo/config.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))
#include <immintrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace ink {

struct ErgoCpuQ8Act {
    std::vector<int8_t> qx;
    std::vector<float> scales;
    std::vector<int32_t> qx_sum;
};

class ErgoCpuExpertPool {
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    std::function<void(int, int)> task_;
    bool use_vnni_ = true;

    static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
    }

    static inline float f16_to_f32_scalar(uint16_t h) {
#if defined(__F16C__)
        __m128i hv = _mm_cvtsi32_si128((int)h);
        return _mm_cvtss_f32(_mm_cvtph_ps(hv));
#else
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t u = 0;
        if (e == 0) {
            if (m == 0) u = s;
            else {
                float f = (float)m * (1.0f / 16777216.0f);
                return s ? -f : f;
            }
        } else if (e == 31) {
            u = s | 0x7F800000u | (m << 13);
        } else {
            u = s | ((e + 112u) << 23) | (m << 13);
        }
        float out;
        std::memcpy(&out, &u, 4);
        return out;
#endif
    }

public:
    static inline void quantize_x_i8_g32(const float* __restrict__ x, int cols, ErgoCpuQ8Act& out) {
        const int ng = cols >> 5;
        out.qx.resize((size_t)cols);
        out.scales.resize((size_t)ng);
        out.qx_sum.resize((size_t)ng);
        for (int g = 0; g < ng; ++g) {
            const float* xg = x + (g << 5);
            int8_t* qg = out.qx.data() + (g << 5);
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = std::fabs(xg[j]);
                if (a > amax) amax = a;
            }
            if (amax <= 0.0f || !std::isfinite(amax)) {
                out.scales[g] = 0.0f;
                out.qx_sum[g] = 0;
                std::memset(qg, 0, 32);
                continue;
            }
            const float sc = amax * (1.0f / 127.0f);
            const float inv = 127.0f / amax;
            int32_t sum = 0;
            for (int j = 0; j < 32; ++j) {
                float v = xg[j] * inv;
                int iv = (int)std::lrintf(v);
                if (iv > 127) iv = 127;
                else if (iv < -127) iv = -127;
                qg[j] = (int8_t)iv;
                sum += iv;
            }
            out.scales[g] = sc;
            out.qx_sum[g] = sum;
        }
    }

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__F16C__)
    static inline float dot_q3_g32_row_vnni(
        const ErgoCpuQ8Act& act,
        const uint8_t* __restrict__ lr,
        const uint8_t* __restrict__ hr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
        const __m512i shuf_idx = _mm512_setr_epi32(
            0x00000000, 0x01010101, 0x02020202, 0x03030303,
            0x04040404, 0x05050505, 0x06060606, 0x07070707,
            0x08080808, 0x09090909, 0x0A0A0A0A, 0x0B0B0B0B,
            0x0C0C0C0C, 0x0D0D0D0D, 0x0E0E0E0E, 0x0F0F0F0F);
        const __m512i m0 = _mm512_set1_epi32(0x00000003);
        const __m512i m1 = _mm512_set1_epi32(0x00000300);
        const __m512i m2 = _mm512_set1_epi32(0x00030000);
        const __m512i m3 = _mm512_set1_epi32(0x03000000);
        const __m512i vzero = _mm512_setzero_si512();

        const int8_t* qx = act.qx.data();
        const float* xsc = act.scales.data();
        const int32_t* xsum = act.qx_sum.data();
        const int count = nz_groups ? n_nz : (cols >> 5);
        float acc = 0.0f;

        int idx = 0;
        for (; idx + 1 < count; idx += 2) {
            const int g0 = nz_groups ? nz_groups[idx] : idx;
            const int g1 = nz_groups ? nz_groups[idx + 1] : (idx + 1);
            uint64_t lo0, lo1;
            std::memcpy(&lo0, lr + (g0 << 3), 8);
            std::memcpy(&lo1, lr + (g1 << 3), 8);
            uint32_t hi0, hi1;
            std::memcpy(&hi0, hr + (g0 << 2), 4);
            std::memcpy(&hi1, hr + (g1 << 2), 4);

            __m128i lo128 = _mm_set_epi64x((long long)lo1, (long long)lo0);
            __m512i s = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(lo128), shuf_idx);
            __m512i b0 = _mm512_and_si512(s, m0);
            __m512i b1 = _mm512_and_si512(_mm512_srli_epi16(s, 2), m1);
            __m512i b2 = _mm512_and_si512(_mm512_srli_epi16(s, 4), m2);
            __m512i b3 = _mm512_and_si512(_mm512_srli_epi16(s, 6), m3);
            __m512i q_lo = _mm512_or_si512(_mm512_or_si512(b0, b1), _mm512_or_si512(b2, b3));
            __mmask64 hmask = (uint64_t)hi0 | ((uint64_t)hi1 << 32);
            __m512i q_u8 = _mm512_or_si512(q_lo, _mm512_maskz_set1_epi8(hmask, 4));

            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + (g0 << 5)));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + (g1 << 5)));
            __m512i x_i8 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);

            __m512i dp = _mm512_dpbusd_epi32(vzero, q_u8, x_i8);
            __m256i d0 = _mm512_castsi512_si256(dp);
            __m256i d1 = _mm512_extracti32x8_epi32(dp, 1);
            __m256i h = _mm256_hadd_epi32(d0, d1);
            h = _mm256_hadd_epi32(h, h);
            __m128i st = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
            int32_t dot0 = _mm_cvtsi128_si32(st);
            int32_t dot1 = _mm_extract_epi32(st, 1);

            float sc0 = f16_to_f32_scalar(sr[g0]) * xsc[g0];
            float sc1 = f16_to_f32_scalar(sr[g1]) * xsc[g1];
            acc += (float)(dot0 - 4 * xsum[g0]) * sc0 + (float)(dot1 - 4 * xsum[g1]) * sc1;
        }
        if (idx < count) {
            const int g0 = nz_groups ? nz_groups[idx] : idx;
            uint64_t lo0;
            std::memcpy(&lo0, lr + (g0 << 3), 8);
            uint32_t hi0;
            std::memcpy(&hi0, hr + (g0 << 2), 4);
            __m128i lo128 = _mm_set_epi64x(0, (long long)lo0);
            __m512i s = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(lo128), shuf_idx);
            __m512i b0 = _mm512_and_si512(s, m0);
            __m512i b1 = _mm512_and_si512(_mm512_srli_epi16(s, 2), m1);
            __m512i b2 = _mm512_and_si512(_mm512_srli_epi16(s, 4), m2);
            __m512i b3 = _mm512_and_si512(_mm512_srli_epi16(s, 6), m3);
            __m512i q_lo = _mm512_or_si512(_mm512_or_si512(b0, b1), _mm512_or_si512(b2, b3));
            __m512i q_u8 = _mm512_or_si512(q_lo, _mm512_maskz_set1_epi8((__mmask64)hi0, 4));
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + (g0 << 5)));
            __m512i dp = _mm512_dpbusd_epi32(vzero, q_u8, _mm512_castsi256_si512(x0));
            __m256i d0 = _mm512_castsi512_si256(dp);
            __m256i h = _mm256_hadd_epi32(d0, d0);
            h = _mm256_hadd_epi32(h, h);
            __m128i st = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
            int32_t dot0 = _mm_cvtsi128_si32(st);
            acc += (float)(dot0 - 4 * xsum[g0]) * (f16_to_f32_scalar(sr[g0]) * xsc[g0]);
        }
        return acc;
    }
#endif

    static inline float dot_q3_g32_row_i8(
        const ErgoCpuQ8Act& act,
        const uint8_t* __restrict__ lr,
        const uint8_t* __restrict__ hr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__F16C__)
        return dot_q3_g32_row_vnni(act, lr, hr, sr, nz_groups, n_nz, cols);
#else
        const int count = nz_groups ? n_nz : (cols >> 5);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const float xsc = act.scales[g];
            if (xsc == 0.0f) continue;
            const float sc = f16_to_f32_scalar(sr[g]) * xsc;
            const uint8_t* gl = lr + (g << 3);
            const uint8_t* gh = hr + (g << 2);
            const int8_t* qxg = act.qx.data() + (g << 5);
            int32_t dot = 0;
            for (int j = 0; j < 32; ++j) {
                int q = ((gl[j >> 2] >> ((j & 3) * 2)) & 3) | (((gh[j >> 3] >> (j & 7)) & 1) << 2);
                dot += q * (int32_t)qxg[j];
            }
            acc += (float)(dot - 4 * act.qx_sum[g]) * sc;
        }
        return acc;
#endif
    }

    static inline float dot_q2_k_asym_row_i8(
        const ErgoCpuQ8Act& act,
        const float* __restrict__ x_gsum64,
        const uint8_t* __restrict__ lr,
        const uint16_t* __restrict__ sr,
        const uint16_t* __restrict__ mr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__F16C__)
        alignas(64) static constexpr int8_t kShufIdx[64] = {
            0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
            4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7,
            8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11,
            12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15};
        const __m512i shuf_idx = _mm512_load_si512(kShufIdx);
        const __m512i m0 = _mm512_set1_epi32(0x00000003);
        const __m512i m1 = _mm512_set1_epi32(0x00000300);
        const __m512i m2 = _mm512_set1_epi32(0x00030000);
        const __m512i m3 = _mm512_set1_epi32(0x03000000);
        const __m512i vzero = _mm512_setzero_si512();
        const int8_t* qx = act.qx.data();
        const float* xsc = act.scales.data();
        const int count = nz_groups ? n_nz : (cols >> 6);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const int g0 = g << 1;
            const int g1 = g0 + 1;
            __m128i lo128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lr + (g << 4)));
            __m512i s = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(lo128), shuf_idx);
            __m512i b0 = _mm512_and_si512(s, m0);
            __m512i b1 = _mm512_and_si512(_mm512_srli_epi16(s, 2), m1);
            __m512i b2 = _mm512_and_si512(_mm512_srli_epi16(s, 4), m2);
            __m512i b3 = _mm512_and_si512(_mm512_srli_epi16(s, 6), m3);
            __m512i q_u8 = _mm512_or_si512(_mm512_or_si512(b0, b1), _mm512_or_si512(b2, b3));
            __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qx + (g << 6)));
            __m512i dp = _mm512_dpbusd_epi32(vzero, q_u8, x64);
            __m256i d0 = _mm512_castsi512_si256(dp);
            __m256i d1 = _mm512_extracti64x4_epi64(dp, 1);
            __m256i h = _mm256_hadd_epi32(d0, d1);
            h = _mm256_hadd_epi32(h, h);
            __m128i lo_h = _mm256_castsi256_si128(h);
            __m128i hi_h = _mm256_extracti128_si256(h, 1);
            __m128i st = _mm_add_epi32(lo_h, hi_h);
            int32_t dot0 = _mm_cvtsi128_si32(st);
            int32_t dot1 = _mm_extract_epi32(st, 1);
            float sc = f16_to_f32_scalar(sr[g]);
            float mn = f16_to_f32_scalar(mr[g]);
            acc += sc * ((float)dot0 * xsc[g0] + (float)dot1 * xsc[g1]) + mn * x_gsum64[g];
        }
        return acc;
#else
        const int count = nz_groups ? n_nz : (cols >> 6);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const int g0 = g << 1;
            const int g1 = g0 + 1;
            const uint8_t* gl = lr + (g << 4);
            const int8_t* qx0 = act.qx.data() + (g0 << 5);
            const int8_t* qx1 = act.qx.data() + (g1 << 5);
            int32_t dot0 = 0, dot1 = 0;
            for (int j = 0; j < 32; ++j) {
                int q0 = (gl[j >> 2] >> ((j & 3) * 2)) & 3;
                int q1 = (gl[(j + 32) >> 2] >> (((j + 32) & 3) * 2)) & 3;
                dot0 += q0 * (int32_t)qx0[j];
                dot1 += q1 * (int32_t)qx1[j];
            }
            float sc = f16_to_f32_scalar(sr[g]);
            float mn = f16_to_f32_scalar(mr[g]);
            acc += sc * ((float)dot0 * act.scales[g0] + (float)dot1 * act.scales[g1]) + mn * x_gsum64[g];
        }
        return acc;
#endif
    }

    static inline void hadamard64_f32(float* __restrict__ x, int n) {
        for (int off = 0; off < n; off += 64) {
            float* p = x + off;
            for (int len = 1; len < 64; len <<= 1) {
                const int step = len << 1;
                for (int i = 0; i < 64; i += step) {
                    for (int j = 0; j < len; ++j) {
                        float a = p[i + j];
                        float b = p[i + j + len];
                        p[i + j] = a + b;
                        p[i + j + len] = a - b;
                    }
                }
            }
            for (int i = 0; i < 64; ++i) p[i] *= 0.125f;
        }
    }

    static inline float dot_q1_58_h64_row(
        const float* __restrict__ x,
        const uint8_t* __restrict__ tr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
        const int count = nz_groups ? n_nz : (cols >> 6);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const float sc = f16_to_f32_scalar(sr[g]);
            const uint8_t* gp = tr + (size_t)g * 13u;
            const float* xg = x + (g << 6);
            float gsum = 0.0f;
            for (int k = 0; k < 12; ++k) {
                uint32_t v = gp[k];
                uint32_t q1 = (v * 171u) >> 9;
                int t0 = (int)(v - 3u * q1) - 1;
                uint32_t q2 = (q1 * 171u) >> 9;
                int t1 = (int)(q1 - 3u * q2) - 1;
                uint32_t q3 = (q2 * 171u) >> 9;
                int t2 = (int)(q2 - 3u * q3) - 1;
                uint32_t q4 = (q3 * 171u) >> 9;
                int t3 = (int)(q3 - 3u * q4) - 1;
                int t4 = (int)q4 - 1;
                int c = k * 5;
                gsum += (float)t0 * xg[c] + (float)t1 * xg[c + 1]
                      + (float)t2 * xg[c + 2] + (float)t3 * xg[c + 3]
                      + (float)t4 * xg[c + 4];
            }
            {
                uint32_t v = gp[12];
                uint32_t q1 = (v * 171u) >> 9;
                int t0 = (int)(v - 3u * q1) - 1;
                uint32_t q2 = (q1 * 171u) >> 9;
                int t1 = (int)(q1 - 3u * q2) - 1;
                uint32_t q3 = (q2 * 171u) >> 9;
                int t2 = (int)(q2 - 3u * q3) - 1;
                uint32_t q4 = (q3 * 171u) >> 9;
                int t3 = (int)(q3 - 3u * q4) - 1;
                gsum += (float)t0 * xg[60] + (float)t1 * xg[61]
                      + (float)t2 * xg[62] + (float)t3 * xg[63];
            }
            acc += sc * gsum;
        }
        return acc;
    }

    static inline float dot_q2_k_asym_row(
        const float* __restrict__ x,
        const float* __restrict__ x_gsum64,
        const uint8_t* __restrict__ lr,
        const uint16_t* __restrict__ sr,
        const uint16_t* __restrict__ mr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
        const int count = nz_groups ? n_nz : (cols >> 6);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const float sc = f16_to_f32_scalar(sr[g]);
            const float mn = f16_to_f32_scalar(mr[g]);
            const uint8_t* gl = lr + (g << 4);
            const float* xg = x + (g << 6);
            float gsum = 0.0f;
            for (int b = 0; b < 16; ++b) {
                uint32_t lo_b = gl[b];
                int c = b << 2;
                gsum += (float)(lo_b & 3u) * xg[c]
                      + (float)((lo_b >> 2) & 3u) * xg[c + 1]
                      + (float)((lo_b >> 4) & 3u) * xg[c + 2]
                      + (float)((lo_b >> 6) & 3u) * xg[c + 3];
            }
            acc += sc * gsum + mn * x_gsum64[g];
        }
        return acc;
    }

    static inline float dot_q3_g64_row_i8(
        const ErgoCpuQ8Act& act,
        const uint8_t* __restrict__ lr,
        const uint8_t* __restrict__ hr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__F16C__)
        alignas(64) static constexpr int8_t kShufIdx[64] = {
            0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
            4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7,
            8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11,
            12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15};
        const __m512i shuf_idx = _mm512_load_si512(kShufIdx);
        const __m512i m0 = _mm512_set1_epi32(0x00000003);
        const __m512i m1 = _mm512_set1_epi32(0x00000300);
        const __m512i m2 = _mm512_set1_epi32(0x00030000);
        const __m512i m3 = _mm512_set1_epi32(0x03000000);
        const __m512i vzero = _mm512_setzero_si512();
        const int8_t* qx = act.qx.data();
        const float* xsc = act.scales.data();
        const int32_t* xsum = act.qx_sum.data();
        const int count = nz_groups ? n_nz : (cols >> 6);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const int g0 = g << 1;
            const int g1 = g0 + 1;
            __m128i lo128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lr + (g << 4)));
            uint64_t hi64;
            std::memcpy(&hi64, hr + (g << 3), 8);
            __m512i s = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(lo128), shuf_idx);
            __m512i b0 = _mm512_and_si512(s, m0);
            __m512i b1 = _mm512_and_si512(_mm512_srli_epi16(s, 2), m1);
            __m512i b2 = _mm512_and_si512(_mm512_srli_epi16(s, 4), m2);
            __m512i b3 = _mm512_and_si512(_mm512_srli_epi16(s, 6), m3);
            __m512i q_lo = _mm512_or_si512(_mm512_or_si512(b0, b1), _mm512_or_si512(b2, b3));
            __m512i q_u8 = _mm512_or_si512(q_lo, _mm512_maskz_set1_epi8((__mmask64)hi64, 4));
            __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qx + (g << 6)));
            __m512i dp = _mm512_dpbusd_epi32(vzero, q_u8, x64);
            __m256i d0 = _mm512_castsi512_si256(dp);
            __m256i d1 = _mm512_extracti64x4_epi64(dp, 1);
            __m256i h = _mm256_hadd_epi32(d0, d1);
            h = _mm256_hadd_epi32(h, h);
            __m128i lo_h = _mm256_castsi256_si128(h);
            __m128i hi_h = _mm256_extracti128_si256(h, 1);
            __m128i st = _mm_add_epi32(lo_h, hi_h);
            int32_t dot0 = _mm_cvtsi128_si32(st);
            int32_t dot1 = _mm_extract_epi32(st, 1);
            float sc = f16_to_f32_scalar(sr[g]);
            acc += sc * ((float)(dot0 - 4 * xsum[g0]) * xsc[g0] + (float)(dot1 - 4 * xsum[g1]) * xsc[g1]);
        }
        return acc;
#else
        const int count = nz_groups ? n_nz : (cols >> 6);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const int g0 = g << 1;
            const int g1 = g0 + 1;
            const uint8_t* gl = lr + (g << 4);
            const uint8_t* gh = hr + (g << 3);
            const int8_t* qx0 = act.qx.data() + (g0 << 5);
            const int8_t* qx1 = act.qx.data() + (g1 << 5);
            int32_t dot0 = 0, dot1 = 0;
            for (int j = 0; j < 32; ++j) {
                int q0 = ((gl[j >> 2] >> ((j & 3) * 2)) & 3) | (((gh[j >> 3] >> (j & 7)) & 1) << 2);
                int j1 = j + 32;
                int q1 = ((gl[j1 >> 2] >> ((j1 & 3) * 2)) & 3) | (((gh[j1 >> 3] >> (j1 & 7)) & 1) << 2);
                dot0 += q0 * (int32_t)qx0[j];
                dot1 += q1 * (int32_t)qx1[j];
            }
            float sc = f16_to_f32_scalar(sr[g]);
            acc += sc * ((float)(dot0 - 4 * act.qx_sum[g0]) * act.scales[g0]
                       + (float)(dot1 - 4 * act.qx_sum[g1]) * act.scales[g1]);
        }
        return acc;
#endif
    }

    static inline float dot_q3_g64_row(
        const float* __restrict__ x,
        const float* __restrict__ x_gsum64,
        const uint8_t* __restrict__ lr,
        const uint8_t* __restrict__ hr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
        const int count = nz_groups ? n_nz : (cols >> 6);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const float sc = f16_to_f32_scalar(sr[g]);
            const uint8_t* gl = lr + (g << 4);
            const uint8_t* gh = hr + (g << 3);
            const float* xg = x + (g << 6);
            float gsum = 0.0f;
            for (int b = 0; b < 16; ++b) {
                uint32_t lo_b = gl[b];
                uint32_t hi_b = gh[b >> 1];
                uint32_t hb = (hi_b >> ((b & 1) << 2)) & 0xFu;
                int c = b << 2;
                float q0 = (float)((lo_b & 3u) | ((hb & 1u) << 2));
                float q1 = (float)(((lo_b >> 2) & 3u) | ((hb & 2u) << 1));
                float q2 = (float)(((lo_b >> 4) & 3u) | (hb & 4u));
                float q3 = (float)(((lo_b >> 6) & 3u) | ((hb & 8u) >> 1));
                gsum += q0 * xg[c] + q1 * xg[c + 1] + q2 * xg[c + 2] + q3 * xg[c + 3];
            }
            acc += (gsum - 4.0f * x_gsum64[g]) * sc;
        }
        return acc;
    }

private:
    static inline float ue8m0_f32(uint8_t e) {
        if (e == 0) return 5.877471754111438e-39f;
        if (e == 255) return NAN;
        uint32_t u = uint32_t(e) << 23;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__F16C__)
    static inline float dot_q3_g32_row_avx512(
        const float* __restrict__ x,
        const float* __restrict__ x_gsum,
        const uint8_t* __restrict__ lr,
        const uint8_t* __restrict__ hr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
        const __m512i mask3 = _mm512_set1_epi32(3);
        const __m512i mask4 = _mm512_set1_epi32(4);
        const __m512i sh_lo = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i sh_hi = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512 vacc = _mm512_setzero_ps();
        float bias_acc = 0.0f;

        const int count = nz_groups ? n_nz : (cols >> 5);
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const float sc = f16_to_f32_scalar(sr[g]);
            const __m512 vsc = _mm512_set1_ps(sc);
            const uint8_t* gl = lr + (g << 3);
            const uint8_t* gh = hr + (g << 2);
            const float* xg = x + (g << 5);

            uint32_t lo0, lo1;
            std::memcpy(&lo0, gl, 4);
            std::memcpy(&lo1, gl + 4, 4);
            uint16_t hi0, hi1;
            std::memcpy(&hi0, gh, 2);
            std::memcpy(&hi1, gh + 2, 2);

            __m512i qlo0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)lo0), sh_lo), mask3);
            __m512i qhi0 = _mm512_and_si512(_mm512_slli_epi32(_mm512_srlv_epi32(_mm512_set1_epi32((int)hi0), sh_hi), 2), mask4);
            __m512 qf0 = _mm512_cvtepi32_ps(_mm512_or_si512(qlo0, qhi0));
            __m512 gsum = _mm512_mul_ps(qf0, _mm512_loadu_ps(xg));

            __m512i qlo1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)lo1), sh_lo), mask3);
            __m512i qhi1 = _mm512_and_si512(_mm512_slli_epi32(_mm512_srlv_epi32(_mm512_set1_epi32((int)hi1), sh_hi), 2), mask4);
            __m512 qf1 = _mm512_cvtepi32_ps(_mm512_or_si512(qlo1, qhi1));
            gsum = _mm512_fmadd_ps(qf1, _mm512_loadu_ps(xg + 16), gsum);

            vacc = _mm512_fmadd_ps(gsum, vsc, vacc);
            bias_acc -= 4.0f * x_gsum[g] * sc;
        }
        return _mm512_reduce_add_ps(vacc) + bias_acc;
    }

    static inline void dot_q3_g32_row_batch_avx512(
        const float* const* __restrict__ xs,
        const float* const* __restrict__ x_gsums,
        int M,
        const uint8_t* __restrict__ lr,
        const uint8_t* __restrict__ hr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols,
        float* __restrict__ out_vals)
    {
        const __m512i mask3 = _mm512_set1_epi32(3);
        const __m512i mask4 = _mm512_set1_epi32(4);
        const __m512i sh_lo = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i sh_hi = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512 vacc[8];
        float bias_acc[8];
        for (int m = 0; m < M; ++m) {
            vacc[m] = _mm512_setzero_ps();
            bias_acc[m] = 0.0f;
        }

        const int count = nz_groups ? n_nz : (cols >> 5);
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const float sc = f16_to_f32_scalar(sr[g]);
            const __m512 vsc = _mm512_set1_ps(sc);
            const uint8_t* gl = lr + (g << 3);
            const uint8_t* gh = hr + (g << 2);

            uint32_t lo0, lo1;
            std::memcpy(&lo0, gl, 4);
            std::memcpy(&lo1, gl + 4, 4);
            uint16_t hi0, hi1;
            std::memcpy(&hi0, gh, 2);
            std::memcpy(&hi1, gh + 2, 2);

            __m512i qlo0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)lo0), sh_lo), mask3);
            __m512i qhi0 = _mm512_and_si512(_mm512_slli_epi32(_mm512_srlv_epi32(_mm512_set1_epi32((int)hi0), sh_hi), 2), mask4);
            __m512 qf0 = _mm512_cvtepi32_ps(_mm512_or_si512(qlo0, qhi0));

            __m512i qlo1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)lo1), sh_lo), mask3);
            __m512i qhi1 = _mm512_and_si512(_mm512_slli_epi32(_mm512_srlv_epi32(_mm512_set1_epi32((int)hi1), sh_hi), 2), mask4);
            __m512 qf1 = _mm512_cvtepi32_ps(_mm512_or_si512(qlo1, qhi1));

            const int col_off = g << 5;
            for (int m = 0; m < M; ++m) {
                const float* xg = xs[m] + col_off;
                __m512 gsum = _mm512_mul_ps(qf0, _mm512_loadu_ps(xg));
                gsum = _mm512_fmadd_ps(qf1, _mm512_loadu_ps(xg + 16), gsum);
                vacc[m] = _mm512_fmadd_ps(gsum, vsc, vacc[m]);
                bias_acc[m] -= 4.0f * x_gsums[m][g] * sc;
            }
        }
        for (int m = 0; m < M; ++m) {
            out_vals[m] = _mm512_reduce_add_ps(vacc[m]) + bias_acc[m];
        }
    }

    template <int GroupSize>
    static inline float dot_q2_g_row_avx512(
        const float* __restrict__ x,
        const float* __restrict__ x_gsum,
        const uint8_t* __restrict__ lr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
        constexpr int kChunks16 = GroupSize / 16;
        const __m512i mask3 = _mm512_set1_epi32(3);
        const __m512i sh_lo = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        __m512 vacc = _mm512_setzero_ps();
        float bias_acc = 0.0f;

        const int count = nz_groups ? n_nz : (cols / GroupSize);
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const float sc = f16_to_f32_scalar(sr[g]);
            const __m512 vsc = _mm512_set1_ps(sc);
            const uint8_t* gl = lr + g * (GroupSize / 4);
            const float* xg = x + g * GroupSize;
            __m512 gsum = _mm512_setzero_ps();
            for (int k = 0; k < kChunks16; ++k) {
                uint32_t lo32;
                std::memcpy(&lo32, gl + k * 4, 4);
                __m512i qlo = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)lo32), sh_lo), mask3);
                gsum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(qlo), _mm512_loadu_ps(xg + k * 16), gsum);
            }
            vacc = _mm512_fmadd_ps(gsum, vsc, vacc);
            bias_acc -= x_gsum[g] * sc;
        }
        return _mm512_reduce_add_ps(vacc) + bias_acc;
    }
#endif

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    static inline float hsum256(__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    }

    static inline float dot_q3_g32_row_avx2(
        const float* __restrict__ x,
        const float* __restrict__ x_gsum,
        const uint8_t* __restrict__ lr,
        const uint8_t* __restrict__ hr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
        const __m256i mask3 = _mm256_set1_epi32(3);
        const __m256i mask4 = _mm256_set1_epi32(4);
        const __m256i sh_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh_hi = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256 vacc = _mm256_setzero_ps();
        float bias_acc = 0.0f;

        const int count = nz_groups ? n_nz : (cols >> 5);
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const float sc = f16_to_f32_scalar(sr[g]);
            const __m256 vsc = _mm256_set1_ps(sc);
            const uint8_t* gl = lr + (g << 3);
            const uint8_t* gh = hr + (g << 2);
            const float* xg = x + (g << 5);
            __m256 gsum = _mm256_setzero_ps();

            for (int k = 0; k < 4; ++k) {
                uint32_t lo16 = (uint32_t)gl[2 * k] | ((uint32_t)gl[2 * k + 1] << 8);
                uint32_t hi8 = (uint32_t)gh[k];
                __m256i qlo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)lo16), sh_lo), mask3);
                __m256i qhi = _mm256_and_si256(
                    _mm256_slli_epi32(_mm256_srlv_epi32(_mm256_set1_epi32((int)hi8), sh_hi), 2), mask4);
                __m256 qf = _mm256_cvtepi32_ps(_mm256_or_si256(qlo, qhi));
                gsum = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xg + k * 8), gsum);
            }
            vacc = _mm256_fmadd_ps(gsum, vsc, vacc);
            bias_acc -= 4.0f * x_gsum[g] * sc;
        }
        return hsum256(vacc) + bias_acc;
    }

    template <int GroupSize>
    static inline float dot_q2_g_row_avx2(
        const float* __restrict__ x,
        const float* __restrict__ x_gsum,
        const uint8_t* __restrict__ lr,
        const uint16_t* __restrict__ sr,
        const int* __restrict__ nz_groups,
        int n_nz,
        int cols)
    {
        constexpr int kChunks8 = GroupSize / 8;
        const __m256i mask3 = _mm256_set1_epi32(3);
        const __m256i sh_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        __m256 vacc = _mm256_setzero_ps();
        float bias_acc = 0.0f;

        const int count = nz_groups ? n_nz : (cols / GroupSize);
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            const float sc = f16_to_f32_scalar(sr[g]);
            const __m256 vsc = _mm256_set1_ps(sc);
            const uint8_t* gl = lr + g * (GroupSize / 4);
            const float* xg = x + g * GroupSize;
            __m256 gsum = _mm256_setzero_ps();

            for (int k = 0; k < kChunks8; ++k) {
                uint32_t lo16 = (uint32_t)gl[2 * k] | ((uint32_t)gl[2 * k + 1] << 8);
                __m256i qlo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)lo16), sh_lo), mask3);
                gsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(qlo), _mm256_loadu_ps(xg + k * 8), gsum);
            }
            vacc = _mm256_fmadd_ps(gsum, vsc, vacc);
            bias_acc -= x_gsum[g] * sc;
        }
        return hsum256(vacc) + bias_acc;
    }
#endif

    static inline float dot_q3_g32_row(
        const float* x, const float* x_gsum,
        const uint8_t* lr, const uint8_t* hr, const uint16_t* sr,
        const int* nz_groups, int n_nz, int cols)
    {
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__F16C__)
        return dot_q3_g32_row_avx512(x, x_gsum, lr, hr, sr, nz_groups, n_nz, cols);
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        return dot_q3_g32_row_avx2(x, x_gsum, lr, hr, sr, nz_groups, n_nz, cols);
#else
        const int count = nz_groups ? n_nz : (cols >> 5);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            float sc = f16_to_f32_scalar(sr[g]);
            float gsum = 0.0f;
            int c0 = g << 5;
            for (int b = 0; b < 8; ++b) {
                uint32_t lo_b = lr[(g << 3) + b];
                uint32_t hi_b = hr[(g << 2) + (b >> 1)];
                uint32_t hb = (hi_b >> ((b & 1) << 2)) & 0xFu;
                int c = c0 + (b << 2);
                float q0 = (float)((lo_b & 3u) | ((hb & 1u) << 2));
                float q1 = (float)(((lo_b >> 2) & 3u) | ((hb & 2u) << 1));
                float q2 = (float)(((lo_b >> 4) & 3u) | (hb & 4u));
                float q3 = (float)(((lo_b >> 6) & 3u) | ((hb & 8u) >> 1));
                gsum += q0 * x[c] + q1 * x[c + 1] + q2 * x[c + 2] + q3 * x[c + 3];
            }
            acc += (gsum - 4.0f * x_gsum[g]) * sc;
        }
        return acc;
#endif
    }

    template <int GroupSize>
    static inline float dot_q2_g_row(
        const float* x, const float* x_gsum,
        const uint8_t* lr, const uint16_t* sr,
        const int* nz_groups, int n_nz, int cols)
    {
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__F16C__)
        return dot_q2_g_row_avx512<GroupSize>(x, x_gsum, lr, sr, nz_groups, n_nz, cols);
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        return dot_q2_g_row_avx2<GroupSize>(x, x_gsum, lr, sr, nz_groups, n_nz, cols);
#else
        const int count = nz_groups ? n_nz : (cols / GroupSize);
        constexpr int kB = GroupSize >> 2;
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            float sc = f16_to_f32_scalar(sr[g]);
            float gsum = 0.0f;
            int c0 = g * GroupSize;
            for (int b = 0; b < kB; ++b) {
                uint32_t lo_b = lr[g * kB + b];
                int c = c0 + (b << 2);
                gsum += (float)(lo_b & 3u) * x[c]
                      + (float)((lo_b >> 2) & 3u) * x[c + 1]
                      + (float)((lo_b >> 4) & 3u) * x[c + 2]
                      + (float)((lo_b >> 6) & 3u) * x[c + 3];
            }
            acc += (gsum - x_gsum[g]) * sc;
        }
        return acc;
#endif
    }

    static inline float dot_mxfp4_row(const float* x, const uint8_t* wr, const uint8_t* sr,
                                      const int* nz_groups, int n_nz, int cols) {
        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        const int count = nz_groups ? n_nz : (cols >> 5);
        float acc = 0.0f;
        for (int idx = 0; idx < count; ++idx) {
            const int g = nz_groups ? nz_groups[idx] : idx;
            float sc = ue8m0_f32(sr[g]);
            const uint8_t* wp = wr + (g << 4);
            const float* xg = x + (g << 5);
            float gsum = 0.0f;
            for (int j = 0; j < 16; ++j) {
                uint8_t b = wp[j];
                gsum += kE2M1[b & 0xFu] * xg[2 * j] + kE2M1[(b >> 4) & 0xFu] * xg[2 * j + 1];
            }
            acc += gsum * sc;
        }
        return acc;
    }

    void parallel_for_rows(int total_rows, const std::function<void(int, int)>& fn) {
        int nt = (int)workers_.size();
        if (nt <= 1 || total_rows <= 0) {
            fn(0, total_rows);
            return;
        }
        task_ = [&](int tid, int nthreads) {
            int r0 = (total_rows * tid) / nthreads;
            int r1 = (total_rows * (tid + 1)) / nthreads;
            if (r0 < r1) fn(r0, r1);
        };
        pending_.store(nt, std::memory_order_release);
        uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
        gen_.store(next_gen, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
        }
        cv_work_.notify_all();
        while (pending_.load(std::memory_order_acquire) != 0) {
            cpu_pause();
        }
    }

public:
    ~ErgoCpuExpertPool() { destroy(); }
    void set_use_vnni(bool enabled) { use_vnni_ = enabled; }

    void init(int num_threads) {
        destroy();
        use_vnni_ = true;
        if (const char* ev = std::getenv("WARPGRID_ERGO_CPU_VNNI"); ev && ev[0] == '0') {
            use_vnni_ = false;
        }
        int n = std::max(1, num_threads);
        if (n <= 1) return;
        stop_.store(false, std::memory_order_release);
        gen_.store(0, std::memory_order_release);
        pending_.store(0, std::memory_order_release);
        workers_.reserve(n);
        for (int tid = 0; tid < n; ++tid) {
            workers_.emplace_back([this, tid, n]() {
                uint64_t my_gen = 0;
                while (true) {
                    int spins = 0;
                    while (gen_.load(std::memory_order_acquire) == my_gen && !stop_.load(std::memory_order_acquire)) {
                        if (++spins < 4000) {
                            cpu_pause();
                        } else {
                            std::unique_lock<std::mutex> lk(mtx_);
                            cv_work_.wait(lk, [&]() {
                                return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_acquire) != my_gen;
                            });
                            spins = 0;
                        }
                    }
                    if (stop_.load(std::memory_order_acquire)) return;
                    my_gen = gen_.load(std::memory_order_acquire);
                    task_(tid, n);
                    pending_.fetch_sub(1, std::memory_order_release);
                }
            });
        }
    }

    void destroy() {
        if (workers_.empty()) return;
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    int num_threads() const { return std::max(1, (int)workers_.size()); }

    void run_expert(
        const float* x_in, const uint8_t* blob, const ErgoExpertLayout& l,
        float* inter_buf, float* out_buf)
    {
        const int D = l.hidden_size;
        const int I = l.moe_inter;
        const bool is_h64 = ergo_expert_is_hadamard(l.quant);
        std::vector<float> x_rot;
        const float* x_up = x_in;
        if (is_h64) {
            x_rot.assign(x_in, x_in + D);
            hadamard64_f32(x_rot.data(), D);
            x_up = x_rot.data();
        }
        const int gs = (l.quant == ErgoExpertQuant::Q2_G64 || l.quant == ErgoExpertQuant::Q2_K_ASYM ||
                        l.quant == ErgoExpertQuant::Q3_G64 || l.quant == ErgoExpertQuant::Q2_K_H64 ||
                        l.quant == ErgoExpertQuant::Q1_58_H64) ? 64 : 32;
        const int n_g_up = D / gs;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__F16C__)
        const bool vnni_up = use_vnni_ && (l.quant == ErgoExpertQuant::Q3_G32 || l.quant == ErgoExpertQuant::Q2_K_ASYM ||
                                           l.quant == ErgoExpertQuant::Q3_G64 || l.quant == ErgoExpertQuant::Q2_K_H64);
        const bool vnni_dn = use_vnni_ && (l.quant == ErgoExpertQuant::Q3_G32 || l.quant == ErgoExpertQuant::Q2_UP_Q3_DN ||
                                           l.quant == ErgoExpertQuant::Q2_K_ASYM || l.quant == ErgoExpertQuant::Q3_G64 ||
                                           l.quant == ErgoExpertQuant::Q2_K_H64);
#else
        const bool vnni_up = false;
        const bool vnni_dn = false;
#endif
        ErgoCpuQ8Act act_up;
        float x_gsum_up[512];
        if (vnni_up) {
            quantize_x_i8_g32(x_up, D, act_up);
        }
        if (!vnni_up || l.quant == ErgoExpertQuant::Q2_K_ASYM || l.quant == ErgoExpertQuant::Q2_K_H64) {
            for (int g = 0; g < n_g_up; ++g) {
                float s = 0.0f;
                const float* xg = x_up + g * gs;
                for (int j = 0; j < gs; ++j) s += xg[j];
                x_gsum_up[g] = s;
            }
        }

        parallel_for_rows(I, [&](int r0, int r1) {
            if (l.quant == ErgoExpertQuant::Q3_G32) {
                const uint8_t* lo = blob + l.off_up_a;
                const uint8_t* hi = blob + l.off_up_b;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_up_sc);
                if (vnni_up) {
                    for (int r = r0; r < r1; ++r) {
                        float v = dot_q3_g32_row_i8(act_up, lo + (size_t)r * (D >> 2), hi + (size_t)r * (D >> 3),
                                                    sc + (size_t)r * (D >> 5), nullptr, 0, D);
                        inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                    }
                } else {
                    for (int r = r0; r < r1; ++r) {
                        float v = dot_q3_g32_row(x_in, x_gsum_up, lo + (size_t)r * (D >> 2), hi + (size_t)r * (D >> 3),
                                                 sc + (size_t)r * (D >> 5), nullptr, 0, D);
                        inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                    }
                }
            } else if (l.quant == ErgoExpertQuant::Q3_G64) {
                const uint8_t* lo = blob + l.off_up_a;
                const uint8_t* hi = blob + l.off_up_b;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_up_sc);
                if (vnni_up) {
                    for (int r = r0; r < r1; ++r) {
                        float v = dot_q3_g64_row_i8(act_up, lo + (size_t)r * (D >> 2), hi + (size_t)r * (D >> 3),
                                                    sc + (size_t)r * (D >> 6), nullptr, 0, D);
                        inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                    }
                } else {
                    for (int r = r0; r < r1; ++r) {
                        float v = dot_q3_g64_row(x_in, x_gsum_up, lo + (size_t)r * (D >> 2), hi + (size_t)r * (D >> 3),
                                                 sc + (size_t)r * (D >> 6), nullptr, 0, D);
                        inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                    }
                }
            } else if (l.quant == ErgoExpertQuant::Q2_K_ASYM || l.quant == ErgoExpertQuant::Q2_K_H64) {
                const uint8_t* lo = blob + l.off_up_a;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_up_sc);
                const uint16_t* mn = reinterpret_cast<const uint16_t*>(blob + l.off_up_b);
                if (vnni_up) {
                    for (int r = r0; r < r1; ++r) {
                        float v = dot_q2_k_asym_row_i8(act_up, x_gsum_up, lo + (size_t)r * (D >> 2),
                                                       sc + (size_t)r * (D >> 6), mn + (size_t)r * (D >> 6), nullptr, 0, D);
                        inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                    }
                } else {
                    for (int r = r0; r < r1; ++r) {
                        float v = dot_q2_k_asym_row(x_up, x_gsum_up, lo + (size_t)r * (D >> 2),
                                                    sc + (size_t)r * (D >> 6), mn + (size_t)r * (D >> 6), nullptr, 0, D);
                        inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                    }
                }
            } else if (l.quant == ErgoExpertQuant::Q1_58_H64) {
                const uint8_t* tr = blob + l.off_up_a;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_up_sc);
                const size_t row_tr = (size_t)(D >> 6) * 13u;
                for (int r = r0; r < r1; ++r) {
                    float v = dot_q1_58_h64_row(x_up, tr + (size_t)r * row_tr, sc + (size_t)r * (D >> 6), nullptr, 0, D);
                    inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                }
            } else if (l.quant == ErgoExpertQuant::Q2_G32 || l.quant == ErgoExpertQuant::Q2_UP_Q3_DN) {
                const uint8_t* lo = blob + l.off_up_a;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_up_sc);
                for (int r = r0; r < r1; ++r) {
                    float v = dot_q2_g_row<32>(x_in, x_gsum_up, lo + (size_t)r * (D >> 2), sc + (size_t)r * (D >> 5), nullptr, 0, D);
                    inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                }
            } else if (l.quant == ErgoExpertQuant::Q2_G64) {
                const uint8_t* lo = blob + l.off_up_a;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_up_sc);
                for (int r = r0; r < r1; ++r) {
                    float v = dot_q2_g_row<64>(x_in, x_gsum_up, lo + (size_t)r * (D >> 2), sc + (size_t)r * (D >> 6), nullptr, 0, D);
                    inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                }
            } else {
                const uint8_t* wp = blob + l.off_up_a;
                const uint8_t* sc = blob + l.off_up_sc;
                for (int r = r0; r < r1; ++r) {
                    float v = dot_mxfp4_row(x_in, wp + (size_t)r * (D >> 1), sc + (size_t)r * (D >> 5), nullptr, 0, D);
                    inter_buf[r] = (v > 0.0f) ? (v * v) : 0.0f;
                }
            }
        });

        if (is_h64) {
            hadamard64_f32(inter_buf, I);
        }

        const int n_g_dn = I / gs;
        ErgoCpuQ8Act act_dn;
        float x_gsum_dn[512];
        int nz_groups[512];
        int n_nz = 0;
        if (vnni_dn) {
            quantize_x_i8_g32(inter_buf, I, act_dn);
            if (gs == 64) {
                for (int g = 0; g < n_g_dn; ++g) {
                    float s = 0.0f;
                    if (act_dn.scales[g << 1] > 0.0f || act_dn.scales[(g << 1) + 1] > 0.0f) {
                        const float* xg = inter_buf + (g << 6);
                        for (int j = 0; j < 64; ++j) s += xg[j];
                        nz_groups[n_nz++] = g;
                    }
                    x_gsum_dn[g] = s;
                }
            } else {
                for (int g = 0; g < n_g_dn; ++g) {
                    if (act_dn.scales[g] > 0.0f) nz_groups[n_nz++] = g;
                }
            }
        } else {
            for (int g = 0; g < n_g_dn; ++g) {
                float s = 0.0f;
                bool any_nz = false;
                const float* xg = inter_buf + g * gs;
                for (int j = 0; j < gs; ++j) {
                    s += xg[j];
                    if (xg[j] != 0.0f) any_nz = true;
                }
                x_gsum_dn[g] = s;
                if (any_nz) nz_groups[n_nz++] = g;
            }
        }
        if (n_nz == 0) {
            std::memset(out_buf, 0, (size_t)D * sizeof(float));
            return;
        }

        parallel_for_rows(D, [&](int r0, int r1) {
            if (l.quant == ErgoExpertQuant::Q3_G32 || l.quant == ErgoExpertQuant::Q2_UP_Q3_DN) {
                const uint8_t* lo = blob + l.off_down_a;
                const uint8_t* hi = blob + l.off_down_b;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_down_sc);
                if (vnni_dn) {
                    for (int r = r0; r < r1; ++r) {
                        out_buf[r] = dot_q3_g32_row_i8(act_dn, lo + (size_t)r * (I >> 2), hi + (size_t)r * (I >> 3),
                                                       sc + (size_t)r * (I >> 5), nz_groups, n_nz, I);
                    }
                } else {
                    for (int r = r0; r < r1; ++r) {
                        out_buf[r] = dot_q3_g32_row(inter_buf, x_gsum_dn, lo + (size_t)r * (I >> 2), hi + (size_t)r * (I >> 3),
                                                    sc + (size_t)r * (I >> 5), nz_groups, n_nz, I);
                    }
                }
            } else if (l.quant == ErgoExpertQuant::Q3_G64) {
                const uint8_t* lo = blob + l.off_down_a;
                const uint8_t* hi = blob + l.off_down_b;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_down_sc);
                if (vnni_dn) {
                    for (int r = r0; r < r1; ++r) {
                        out_buf[r] = dot_q3_g64_row_i8(act_dn, lo + (size_t)r * (I >> 2), hi + (size_t)r * (I >> 3),
                                                       sc + (size_t)r * (I >> 6), nz_groups, n_nz, I);
                    }
                } else {
                    for (int r = r0; r < r1; ++r) {
                        out_buf[r] = dot_q3_g64_row(inter_buf, x_gsum_dn, lo + (size_t)r * (I >> 2), hi + (size_t)r * (I >> 3),
                                                    sc + (size_t)r * (I >> 6), nz_groups, n_nz, I);
                    }
                }
            } else if (l.quant == ErgoExpertQuant::Q2_K_ASYM || l.quant == ErgoExpertQuant::Q2_K_H64) {
                const uint8_t* lo = blob + l.off_down_a;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_down_sc);
                const uint16_t* mn = reinterpret_cast<const uint16_t*>(blob + l.off_down_b);
                if (vnni_dn) {
                    for (int r = r0; r < r1; ++r) {
                        out_buf[r] = dot_q2_k_asym_row_i8(act_dn, x_gsum_dn, lo + (size_t)r * (I >> 2),
                                                          sc + (size_t)r * (I >> 6), mn + (size_t)r * (I >> 6), nz_groups, n_nz, I);
                    }
                } else {
                    for (int r = r0; r < r1; ++r) {
                        out_buf[r] = dot_q2_k_asym_row(inter_buf, x_gsum_dn, lo + (size_t)r * (I >> 2),
                                                       sc + (size_t)r * (I >> 6), mn + (size_t)r * (I >> 6), nz_groups, n_nz, I);
                    }
                }
            } else if (l.quant == ErgoExpertQuant::Q1_58_H64) {
                const uint8_t* tr = blob + l.off_down_a;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_down_sc);
                const size_t row_tr = (size_t)(I >> 6) * 13u;
                for (int r = r0; r < r1; ++r) {
                    out_buf[r] = dot_q1_58_h64_row(inter_buf, tr + (size_t)r * row_tr, sc + (size_t)r * (I >> 6), nz_groups, n_nz, I);
                }
            } else if (l.quant == ErgoExpertQuant::Q2_G32) {
                const uint8_t* lo = blob + l.off_down_a;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_down_sc);
                for (int r = r0; r < r1; ++r) {
                    out_buf[r] = dot_q2_g_row<32>(inter_buf, x_gsum_dn, lo + (size_t)r * (I >> 2), sc + (size_t)r * (I >> 5),
                                                  nz_groups, n_nz, I);
                }
            } else if (l.quant == ErgoExpertQuant::Q2_G64) {
                const uint8_t* lo = blob + l.off_down_a;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_down_sc);
                for (int r = r0; r < r1; ++r) {
                    out_buf[r] = dot_q2_g_row<64>(inter_buf, x_gsum_dn, lo + (size_t)r * (I >> 2), sc + (size_t)r * (I >> 6),
                                                  nz_groups, n_nz, I);
                }
            } else {
                const uint8_t* wp = blob + l.off_down_a;
                const uint8_t* sc = blob + l.off_down_sc;
                for (int r = r0; r < r1; ++r) {
                    out_buf[r] = dot_mxfp4_row(inter_buf, wp + (size_t)r * (I >> 1), sc + (size_t)r * (I >> 5),
                                               nz_groups, n_nz, I);
                }
            }
        });
    }

    void run_expert_batch(
        const float* const* x_ins, int M,
        const uint8_t* blob, const ErgoExpertLayout& l,
        float* inter_buf_flat, float* out_buf_flat)
    {
        if (M <= 1) {
            if (M == 1) run_expert(x_ins[0], blob, l, inter_buf_flat, out_buf_flat);
            return;
        }
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__F16C__)
        if (l.quant == ErgoExpertQuant::Q3_G32 && M <= 8) {
            const int D = l.hidden_size;
            const int I = l.moe_inter;
            const int n_g_up = D >> 5;
            float x_gsum_up[8][512];
            const float* gsum_up_ptrs[8];
            float* inter_ptrs[8];
            for (int m = 0; m < M; ++m) {
                gsum_up_ptrs[m] = x_gsum_up[m];
                inter_ptrs[m] = inter_buf_flat + (size_t)m * I;
                for (int g = 0; g < n_g_up; ++g) {
                    float s = 0.0f;
                    const float* xg = x_ins[m] + (g << 5);
                    for (int j = 0; j < 32; ++j) s += xg[j];
                    x_gsum_up[m][g] = s;
                }
            }
            parallel_for_rows(I, [&](int r0, int r1) {
                const uint8_t* lo = blob + l.off_up_a;
                const uint8_t* hi = blob + l.off_up_b;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_up_sc);
                float vals[8];
                for (int r = r0; r < r1; ++r) {
                    dot_q3_g32_row_batch_avx512(
                        x_ins, gsum_up_ptrs, M,
                        lo + (size_t)r * (D >> 2), hi + (size_t)r * (D >> 3),
                        sc + (size_t)r * (D >> 5), nullptr, 0, D, vals);
                    for (int m = 0; m < M; ++m) {
                        float v = vals[m];
                        inter_ptrs[m][r] = (v > 0.0f) ? (v * v) : 0.0f;
                    }
                }
            });

            const int n_g_dn = I >> 5;
            float x_gsum_dn[8][512];
            const float* gsum_dn_ptrs[8];
            const float* inter_cptrs[8];
            int nz_groups[512];
            int n_nz = 0;
            for (int m = 0; m < M; ++m) {
                gsum_dn_ptrs[m] = x_gsum_dn[m];
                inter_cptrs[m] = inter_ptrs[m];
            }
            for (int g = 0; g < n_g_dn; ++g) {
                bool any_nz = false;
                for (int m = 0; m < M; ++m) {
                    float s = 0.0f;
                    const float* xg = inter_ptrs[m] + (g << 5);
                    for (int j = 0; j < 32; ++j) s += xg[j];
                    x_gsum_dn[m][g] = s;
                    if (s > 0.0f) any_nz = true;
                }
                if (any_nz) nz_groups[n_nz++] = g;
            }
            if (n_nz == 0) {
                std::memset(out_buf_flat, 0, (size_t)M * D * sizeof(float));
                return;
            }
            parallel_for_rows(D, [&](int r0, int r1) {
                const uint8_t* lo = blob + l.off_down_a;
                const uint8_t* hi = blob + l.off_down_b;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blob + l.off_down_sc);
                float vals[8];
                for (int r = r0; r < r1; ++r) {
                    dot_q3_g32_row_batch_avx512(
                        inter_cptrs, gsum_dn_ptrs, M,
                        lo + (size_t)r * (I >> 2), hi + (size_t)r * (I >> 3),
                        sc + (size_t)r * (I >> 5), nz_groups, n_nz, I, vals);
                    for (int m = 0; m < M; ++m) {
                        out_buf_flat[(size_t)m * D + r] = vals[m];
                    }
                }
            });
            return;
        }
#endif
        const int D = l.hidden_size;
        for (int m = 0; m < M; ++m) {
            run_expert(x_ins[m], blob, l, inter_buf_flat, out_buf_flat + (size_t)m * D);
        }
    }
};

}
