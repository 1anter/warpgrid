#pragma once
// Zero-dependency GGUF v2/v3 reader + GGML block (de)quantization for WarpGrid.
//
// - Memory-mapped, read-only, bounds-checked against truncated/malformed files.
// - KV metadata: all scalar types, strings and (nested-free) arrays.
// - Tensor directory with alignment handling and per-tensor byte-range validation.
// - Row dequantization + fused dot products for F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K,
//   Q6_K (AVX2/FMA fast paths on x86_64 when compiled with -mavx2 -mfma, portable scalar fallback).
// - Reference quantizers for Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K (used by tests and the INT8/INT4 KV cache).
#ifdef _WIN32
#include "win32_compat.hpp"
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <system_error>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define WG_GGUF_AVX2 1
#else
#define WG_GGUF_AVX2 0
#endif
// AVX-VNNI (vpdpbusd, Alder/Raptor Lake+): compiled into separate target("avxvnni") kernels and picked at
// runtime, so an -mavx2 binary still runs on AVX2-only CPUs.
#if WG_GGUF_AVX2 && defined(__x86_64__) && \
    ((defined(__clang__) && __clang_major__ >= 13) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11))
#define WG_GGUF_VNNI 1
#if defined(__clang__)
#include <cpuid.h>
#endif
#else
#define WG_GGUF_VNNI 0
#endif
// AVX-512 VNNI (EVEX vpdpbusd: Zen 4/5 incl. Ryzen 7040/8040/AI 300/Strix Halo, Ice Lake+, Sapphire
// Rapids+ Xeon): separate target("avx512...") kernels, picked at runtime only when the CPU and OS report
// avx512f/bw/vl/vnni, so the same -mavx2 binary never executes an AVX-512 instruction elsewhere.
#if WG_GGUF_VNNI
#define WG_GGUF_AVX512 1
#else
#define WG_GGUF_AVX512 0
#endif
// ARM64 NEON sdot (vdotq_s32: Apple M*, Snapdragon X / 8 Gen x, Cortex-A76+ e.g. Raspberry Pi 5, RK3588)
// and ARMv8.6 i8mm (vmmlaq_s32: 2x8x2 int8 matrix multiply-accumulate on Apple M2-M5, Snapdragon 8 Gen 2+/X,
// Graviton 3/4, Neoverse N2/V2, Cortex-A710+/X2+). Runtime HWCAP / sysctl checks guard both so one binary
// can dispatch automatically when compiled with multi-ISA support.
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#if defined(__ARM_FEATURE_DOTPROD)
#define WG_GGUF_NEON_DOT 1
#else
#define WG_GGUF_NEON_DOT 0
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define WG_GGUF_NEON_I8MM 1
#else
#define WG_GGUF_NEON_I8MM 0
#endif
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define WG_GGUF_NEON_FP16 1
#else
#define WG_GGUF_NEON_FP16 0
#endif
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
#define WG_GGUF_NEON_BF16 1
#else
#define WG_GGUF_NEON_BF16 0
#endif
#if defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#define WG_GGUF_SVE2 1
#else
#define WG_GGUF_SVE2 0
#endif
#if defined(__ARM_FEATURE_SME2)
#include <arm_sme.h>
#define WG_GGUF_SME2 1
#else
#define WG_GGUF_SME2 0
#endif
#else
#define WG_GGUF_NEON_DOT 0
#define WG_GGUF_NEON_I8MM 0
#define WG_GGUF_NEON_FP16 0
#define WG_GGUF_NEON_BF16 0
#define WG_GGUF_SVE2 0
#define WG_GGUF_SME2 0
#endif
// RISC-V Vector 1.0 (RVV 1.0: SpacemiT K1, Banana Pi BPI-F3, Sophgo SG2044, SiFive P670, Tenstorrent Ascalon).
// Vector-length agnostic (VLEN=128/256/512/1024+) with Linux AT_HWCAP runtime guard (plus WARPGRID_NO_RVV).
// Note: building with -march=rv64gcv targets RVV 1.0 hosts; pass NOCUDA_SIMD_FLAGS=-march=rv64gc for scalar-only boards.
#if defined(__riscv)
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#if defined(__riscv_vector) && (__riscv_v_intrinsic >= 11000 || defined(__riscv_v))
#include <riscv_vector.h>
#define WG_GGUF_RVV 1
#else
#define WG_GGUF_RVV 0
#endif
#else
#define WG_GGUF_RVV 0
#endif

namespace ink {
namespace gguf {

// ---------------------------------------------------------------------------
// GGML tensor types (subset of ggml.h ids that we can size; compute support is narrower)
// ---------------------------------------------------------------------------
enum GgmlType : uint32_t {
    GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3, GGML_Q5_0 = 6, GGML_Q5_1 = 7,
    GGML_Q8_0 = 8, GGML_Q8_1 = 9, GGML_Q2_K = 10, GGML_Q3_K = 11, GGML_Q4_K = 12, GGML_Q5_K = 13,
    GGML_Q6_K = 14, GGML_Q8_K = 15, GGML_I8 = 24, GGML_I16 = 25, GGML_I32 = 26, GGML_I64 = 27,
    GGML_F64 = 28, GGML_BF16 = 30,
};

constexpr int QK_K = 256;
constexpr int QK8_0 = 32;
constexpr int QK4_0 = 32;
constexpr size_t kQ8_0Bytes = 2 + 32;
constexpr size_t kQ4_0Bytes = 2 + 16;
constexpr size_t kQ4_1Bytes = 2 + 2 + 16;     // d, m, qs[16]
constexpr size_t kQ5_0Bytes = 2 + 4 + 16;     // d, qh[4], qs[16]
constexpr size_t kQ5_1Bytes = 2 + 2 + 4 + 16; // d, m, qh[4], qs[16]
constexpr size_t kQ4_KBytes = 2 + 2 + 12 + 128;
constexpr size_t kQ5_KBytes = 2 + 2 + 12 + 32 + 128;
constexpr size_t kQ6_KBytes = 128 + 64 + 16 + 2;

struct TypeTraits { int block = 0; size_t bytes = 0; const char* name = "?"; };

inline TypeTraits type_traits(uint32_t t) {
    switch (t) {
        case GGML_F32:  return {1, 4, "F32"};
        case GGML_F16:  return {1, 2, "F16"};
        case GGML_BF16: return {1, 2, "BF16"};
        case GGML_Q4_0: return {32, kQ4_0Bytes, "Q4_0"};
        case GGML_Q4_1: return {32, kQ4_1Bytes, "Q4_1"};
        case GGML_Q5_0: return {32, kQ5_0Bytes, "Q5_0"};
        case GGML_Q5_1: return {32, kQ5_1Bytes, "Q5_1"};
        case GGML_Q8_0: return {32, kQ8_0Bytes, "Q8_0"};
        case GGML_Q8_1: return {32, 36, "Q8_1"};
        case GGML_Q2_K: return {256, 84, "Q2_K"};
        case GGML_Q3_K: return {256, 110, "Q3_K"};
        case GGML_Q4_K: return {256, kQ4_KBytes, "Q4_K"};
        case GGML_Q5_K: return {256, kQ5_KBytes, "Q5_K"};
        case GGML_Q6_K: return {256, kQ6_KBytes, "Q6_K"};
        case GGML_Q8_K: return {256, 292, "Q8_K"};
        case GGML_I8:   return {1, 1, "I8"};
        case GGML_I16:  return {1, 2, "I16"};
        case GGML_I32:  return {1, 4, "I32"};
        case GGML_I64:  return {1, 8, "I64"};
        case GGML_F64:  return {1, 8, "F64"};
        default:        return {};
    }
}

// Types the CPU engine can dequantize / dot.
inline bool type_supported_compute(uint32_t t) {
    return t == GGML_F32 || t == GGML_F16 || t == GGML_BF16 || t == GGML_Q8_0 || t == GGML_Q4_0 ||
           t == GGML_Q4_1 || t == GGML_Q5_0 || t == GGML_Q5_1 || t == GGML_Q2_K || t == GGML_Q4_K ||
           t == GGML_Q5_K || t == GGML_Q6_K;
}

// Bytes for a row of `n` elements (n must be a multiple of the block size).
inline size_t row_bytes(uint32_t t, int64_t n) {
    TypeTraits tt = type_traits(t);
    if (tt.block == 0 || n < 0 || n % tt.block != 0) return 0;
    return (size_t)(n / tt.block) * tt.bytes;
}

// ---------------------------------------------------------------------------
// Scalar conversions
// ---------------------------------------------------------------------------
inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return (uint16_t)(sign | half);
    }
    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return (uint16_t)half;
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((x >> 16) | 0x40u);
    uint32_t lsb = (x >> 16) & 1u;
    return (uint16_t)((x + 0x7FFFu + lsb) >> 16);
}

inline uint16_t rd_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline float rd_f16(const uint8_t* p) { return fp16_to_f32(rd_u16(p)); }

// Checked double -> int64: false (and `out` untouched) for NaN, +-inf and values outside [INT64_MIN, INT64_MAX]
// (a plain cast is undefined behaviour there). Truncates toward zero like the cast.
inline bool f64_to_i64_checked(double f, int64_t& out) {
    // 2^63 is exactly representable; every double < 2^63 and >= -2^63 converts without overflow.
    constexpr double kTwo63 = 9223372036854775808.0;
    if (!std::isfinite(f) || f >= kTwo63 || f < -kTwo63) return false;
    out = (int64_t)f;
    return true;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// ---------------------------------------------------------------------------
// Block dequantization (scalar reference; also used by the AVX2 paths per sub-block)
// ---------------------------------------------------------------------------
inline void dequant_block_q8_0(const uint8_t* b, float* y) {
    float d = rd_f16(b);
    const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
    for (int j = 0; j < 32; ++j) y[j] = d * (float)qs[j];
}

inline void dequant_block_q4_0(const uint8_t* b, float* y) {
    float d = rd_f16(b);
    const uint8_t* qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        y[j] = d * (float)((int)(qs[j] & 0xF) - 8);
        y[j + 16] = d * (float)((int)(qs[j] >> 4) - 8);
    }
}

// Q4_1: y = q * d + m, q in 0..15 (low nibbles -> elements 0..15, high nibbles -> 16..31)
inline void dequant_block_q4_1(const uint8_t* b, float* y) {
    float d = rd_f16(b), m = rd_f16(b + 2);
    const uint8_t* qs = b + 4;
    for (int j = 0; j < 16; ++j) {
        y[j] = (float)(qs[j] & 0xF) * d + m;
        y[j + 16] = (float)(qs[j] >> 4) * d + m;
    }
}

// Q5_0 / Q5_1: 5-bit q = nibble | (bit e of qh) << 4 for element e; Q5_0: y = (q - 16) * d, Q5_1: y = q * d + m
inline void dequant_block_q5_0(const uint8_t* b, float* y) {
    float d = rd_f16(b);
    uint32_t qh;
    std::memcpy(&qh, b + 2, 4);
    const uint8_t* qs = b + 6;
    for (int j = 0; j < 16; ++j) {
        int q0 = (int)((qs[j] & 0xF) | (((qh >> j) & 1u) << 4));
        int q1 = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4));
        y[j] = (float)(q0 - 16) * d;
        y[j + 16] = (float)(q1 - 16) * d;
    }
}

inline void dequant_block_q5_1(const uint8_t* b, float* y) {
    float d = rd_f16(b), m = rd_f16(b + 2);
    uint32_t qh;
    std::memcpy(&qh, b + 4, 4);
    const uint8_t* qs = b + 8;
    for (int j = 0; j < 16; ++j) {
        int q0 = (int)((qs[j] & 0xF) | (((qh >> j) & 1u) << 4));
        int q1 = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4));
        y[j] = (float)q0 * d + m;
        y[j + 16] = (float)q1 * d + m;
    }
}

inline void dequant_block_q2_k(const uint8_t* b, float* y) {
    const uint8_t* scales = b;
    const uint8_t* q = b + 16;
    const float d = rd_f16(b + 80);
    const float dmin = rd_f16(b + 82);
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * (float)(sc & 0xF);
            float ml = dmin * (float)(sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
            sc = scales[is++];
            dl = d * (float)(sc & 0xF);
            ml = dmin * (float)(sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}

inline void dequant_block_q4_k(const uint8_t* b, float* y) {
    float d = rd_f16(b), dmin = rd_f16(b + 2);
    const uint8_t* scales = b + 4;
    const uint8_t* q = b + 16;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, sc, m);
        float d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

inline void dequant_block_q5_k(const uint8_t* b, float* y) {
    float d = rd_f16(b), dmin = rd_f16(b + 2);
    const uint8_t* scales = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* ql = b + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, sc, m);
        float d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t)(u1 << 2);
        u2 = (uint8_t)(u2 << 2);
    }
}

inline void dequant_block_q6_k(const uint8_t* b, float* y) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    float d = rd_f16(b + 208);
    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * (float)sc[is + 0] * (float)q1;
            y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3;
            y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// Dequantize `n` elements (multiple of block size) of a row of type `t` into y.
inline void dequant_row(uint32_t t, const void* src, float* y, int64_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    switch (t) {
        case GGML_F32: std::memcpy(y, p, (size_t)n * 4); return;
        case GGML_F16: for (int64_t i = 0; i < n; ++i) y[i] = rd_f16(p + 2 * i); return;
        case GGML_BF16: for (int64_t i = 0; i < n; ++i) y[i] = bf16_to_f32(rd_u16(p + 2 * i)); return;
        case GGML_Q8_0: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q8_0(p + i * kQ8_0Bytes, y + i * 32); return;
        case GGML_Q4_0: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q4_0(p + i * kQ4_0Bytes, y + i * 32); return;
        case GGML_Q4_1: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q4_1(p + i * kQ4_1Bytes, y + i * 32); return;
        case GGML_Q5_0: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q5_0(p + i * kQ5_0Bytes, y + i * 32); return;
        case GGML_Q5_1: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q5_1(p + i * kQ5_1Bytes, y + i * 32); return;
        case GGML_Q2_K: for (int64_t i = 0; i < n / QK_K; ++i) dequant_block_q2_k(p + i * 84, y + i * QK_K); return;
        case GGML_Q4_K: for (int64_t i = 0; i < n / QK_K; ++i) dequant_block_q4_k(p + i * kQ4_KBytes, y + i * QK_K); return;
        case GGML_Q5_K: for (int64_t i = 0; i < n / QK_K; ++i) dequant_block_q5_k(p + i * kQ5_KBytes, y + i * QK_K); return;
        case GGML_Q6_K: for (int64_t i = 0; i < n / QK_K; ++i) dequant_block_q6_k(p + i * kQ6_KBytes, y + i * QK_K); return;
        default: throw std::runtime_error(std::string("gguf: dequant unsupported for type ") + type_traits(t).name);
    }
}

// ---------------------------------------------------------------------------
// Dot products: dot(row of type t, x f32) over n elements
// ---------------------------------------------------------------------------
#if WG_GGUF_AVX2
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
// 8 int8 -> 8 floats
inline __m256 i8x8_to_ps(const int8_t* p) {
    __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}
inline __m256 u8x8_to_ps(const uint8_t* p) {
    __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
}
// sum_{i<32} w[i]*x[i] where w is 32 int-ish values held as uint8 (0..63) or int8
inline __m256 fma_u8x32(const uint8_t* q, const float* x, __m256 acc) {
    acc = _mm256_fmadd_ps(u8x8_to_ps(q + 0), _mm256_loadu_ps(x + 0), acc);
    acc = _mm256_fmadd_ps(u8x8_to_ps(q + 8), _mm256_loadu_ps(x + 8), acc);
    acc = _mm256_fmadd_ps(u8x8_to_ps(q + 16), _mm256_loadu_ps(x + 16), acc);
    acc = _mm256_fmadd_ps(u8x8_to_ps(q + 24), _mm256_loadu_ps(x + 24), acc);
    return acc;
}
inline __m256 fma_i8x32(const int8_t* q, const float* x, __m256 acc) {
    acc = _mm256_fmadd_ps(i8x8_to_ps(q + 0), _mm256_loadu_ps(x + 0), acc);
    acc = _mm256_fmadd_ps(i8x8_to_ps(q + 8), _mm256_loadu_ps(x + 8), acc);
    acc = _mm256_fmadd_ps(i8x8_to_ps(q + 16), _mm256_loadu_ps(x + 16), acc);
    acc = _mm256_fmadd_ps(i8x8_to_ps(q + 24), _mm256_loadu_ps(x + 24), acc);
    return acc;
}
inline float sum32(const float* x) {
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(x + 8)),
                             _mm256_add_ps(_mm256_loadu_ps(x + 16), _mm256_loadu_ps(x + 24)));
    return hsum256(s);
}
// 16 packed nibble bytes -> 32 bytes in GGML order (low nibbles = elements 0..15, high = 16..31)
inline __m256i unpack_nibbles32(const uint8_t* qs) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m4), _mm_and_si128(v, m4));
}
// 32 bits (little-endian qh) -> 32 bytes, 0x10 where bit e is set (the 5th bit of element e)
inline __m256i qh_bits_to_0x10(const uint8_t* qh4) {
    uint32_t x32;
    std::memcpy(&x32, qh4, 4);
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL, 0x0101010101010101LL, 0);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int)x32), shuf);
    const __m256i bit = _mm256_set1_epi64x(0x8040201008040201LL);
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit), bit), _mm256_set1_epi8(0x10));
}
// sum_{i<32} q[i] * x[i] for 32 unsigned byte values held in a __m256i
// (same FMA order as fma_u8x32, so results are bit-identical to the byte-array path)
inline float dot_u8x32_ps(__m256i q, const float* x) {
    const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
    __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), _mm256_loadu_ps(x + 0));
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(x + 8), acc);
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), _mm256_loadu_ps(x + 16), acc);
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(x + 24), acc);
    return hsum256(acc);
}
#endif

inline float dot_f32(const float* a, const float* b, int64_t n) {
    int64_t i = 0;
    float s = 0.0f;
#if WG_GGUF_AVX2
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    s = hsum256(_mm256_add_ps(acc0, acc1));
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline float vec_dot_q8_0(const uint8_t* p, const float* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / 32; ++b, p += kQ8_0Bytes, x += 32) {
        float d = rd_f16(p);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
#if WG_GGUF_AVX2
        s += d * hsum256(fma_i8x32(qs, x, _mm256_setzero_ps()));
#else
        float a = 0.0f;
        for (int j = 0; j < 32; ++j) a += (float)qs[j] * x[j];
        s += d * a;
#endif
    }
    return s;
}

inline float vec_dot_q4_0(const uint8_t* p, const float* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / 32; ++b, p += kQ4_0Bytes, x += 32) {
        float d = rd_f16(p);
        const uint8_t* qs = p + 2;
#if WG_GGUF_AVX2
        float a = dot_u8x32_ps(unpack_nibbles32(qs), x) - 8.0f * sum32(x);
#else
        float a = 0.0f;
        for (int j = 0; j < 16; ++j) a += (float)((int)(qs[j] & 0xF) - 8) * x[j] + (float)((int)(qs[j] >> 4) - 8) * x[j + 16];
#endif
        s += d * a;
    }
    return s;
}

// Q4_1 / Q5_1: dot = d * sum(q x) + m * sum(x); Q5_0: dot = d * (sum(q x) - 16 sum(x)), q unsigned 0..31.
template <int kKind> // 0 = Q4_1, 1 = Q5_0, 2 = Q5_1
inline float vec_dot_legacy_qm(const uint8_t* p, const float* x, int64_t n) {
    constexpr size_t kBytes = kKind == 0 ? kQ4_1Bytes : kKind == 1 ? kQ5_0Bytes : kQ5_1Bytes;
    constexpr bool kHasMin = kKind != 1;
    constexpr bool kHasHigh = kKind != 0;
    constexpr int kQsOff = kKind == 0 ? 4 : kKind == 1 ? 6 : 8;
    constexpr int kQhOff = kKind == 1 ? 2 : 4;
    float s = 0.0f;
    for (int64_t b = 0; b < n / 32; ++b, p += kBytes, x += 32) {
        const float d = rd_f16(p);
        const uint8_t* qs = p + kQsOff;
#if WG_GGUF_AVX2
        __m256i q = unpack_nibbles32(qs);
        if (kHasHigh) q = _mm256_or_si256(q, qh_bits_to_0x10(p + kQhOff));
        const float a = dot_u8x32_ps(q, x);
        const float sx = sum32(x);
#else
        uint32_t qh = 0;
        if (kHasHigh) std::memcpy(&qh, p + kQhOff, 4);
        float a = 0.0f, sx = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint32_t q0 = (uint32_t)(qs[j] & 0xF) | (kHasHigh ? ((qh >> j) & 1u) << 4 : 0u);
            const uint32_t q1 = (uint32_t)(qs[j] >> 4) | (kHasHigh ? ((qh >> (j + 16)) & 1u) << 4 : 0u);
            a += (float)q0 * x[j] + (float)q1 * x[j + 16];
            sx += x[j] + x[j + 16];
        }
#endif
        if (kHasMin) s += d * a + rd_f16(p + 2) * sx;
        else s += d * (a - 16.0f * sx);
    }
    return s;
}

// Shared Q4_K/Q5_K kernel: 8 sub-blocks of 32 with 6-bit scale/min; q values 0..15 (+16 for Q5 high bit)
template <bool kQ5>
inline float vec_dot_qk_45(const uint8_t* p, const float* x, int64_t n) {
    constexpr size_t kBytes = kQ5 ? kQ5_KBytes : kQ4_KBytes;
    float s = 0.0f;
    for (int64_t b = 0; b < n / QK_K; ++b, p += kBytes, x += QK_K) {
        float d = rd_f16(p), dmin = rd_f16(p + 2);
        const uint8_t* scales = p + 4;
        const uint8_t* qh = kQ5 ? p + 16 : nullptr;
        const uint8_t* q = kQ5 ? p + 48 : p + 16;
        float acc_sc = 0.0f, acc_min = 0.0f;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j, scales, sc0, m0);
            get_scale_min_k4(2 * j + 1, scales, sc1, m1);
            const float* x0 = x + 64 * j;
            const float* x1 = x0 + 32;
            uint8_t v0[32], v1[32];
            for (int l = 0; l < 32; ++l) {
                v0[l] = (uint8_t)(q[l] & 0xF);
                v1[l] = (uint8_t)(q[l] >> 4);
                if (kQ5) {
                    if (qh[l] & (1u << (2 * j))) v0[l] = (uint8_t)(v0[l] + 16);
                    if (qh[l] & (2u << (2 * j))) v1[l] = (uint8_t)(v1[l] + 16);
                }
            }
#if WG_GGUF_AVX2
            float a0 = hsum256(fma_u8x32(v0, x0, _mm256_setzero_ps()));
            float a1 = hsum256(fma_u8x32(v1, x1, _mm256_setzero_ps()));
            float s0 = sum32(x0), s1 = sum32(x1);
#else
            float a0 = 0, a1 = 0, s0 = 0, s1 = 0;
            for (int l = 0; l < 32; ++l) { a0 += v0[l] * x0[l]; a1 += v1[l] * x1[l]; s0 += x0[l]; s1 += x1[l]; }
#endif
            acc_sc += (float)sc0 * a0 + (float)sc1 * a1;
            acc_min += (float)m0 * s0 + (float)m1 * s1;
            q += 32;
        }
        s += d * acc_sc - dmin * acc_min;
    }
    return s;
}

inline float vec_dot_q6_k(const uint8_t* p, const float* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / QK_K; ++b, p += kQ6_KBytes, x += QK_K) {
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
        float d = rd_f16(p + 208);
        float acc = 0.0f;
        for (int half = 0; half < 2; ++half) {
            int8_t v[4][32];
            for (int l = 0; l < 32; ++l) {
                v[0][l] = (int8_t)((int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                v[1][l] = (int8_t)((int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                v[2][l] = (int8_t)((int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                v[3][l] = (int8_t)((int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            for (int g = 0; g < 4; ++g) {
                const float* xg = x + 128 * half + 32 * g;
                // 16-element sub-blocks: scale index is = 2*g + (l >= 16)
#if WG_GGUF_AVX2
                __m256 a0 = _mm256_fmadd_ps(i8x8_to_ps(v[g] + 0), _mm256_loadu_ps(xg + 0),
                                            _mm256_mul_ps(i8x8_to_ps(v[g] + 8), _mm256_loadu_ps(xg + 8)));
                __m256 a1 = _mm256_fmadd_ps(i8x8_to_ps(v[g] + 16), _mm256_loadu_ps(xg + 16),
                                            _mm256_mul_ps(i8x8_to_ps(v[g] + 24), _mm256_loadu_ps(xg + 24)));
                acc += (float)sc[2 * g + 0] * hsum256(a0) + (float)sc[2 * g + 1] * hsum256(a1);
#else
                float a0 = 0, a1 = 0;
                for (int l = 0; l < 16; ++l) { a0 += v[g][l] * xg[l]; a1 += v[g][l + 16] * xg[l + 16]; }
                acc += (float)sc[2 * g + 0] * a0 + (float)sc[2 * g + 1] * a1;
#endif
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        s += d * acc;
    }
    return s;
}

inline float vec_dot_f16(const uint8_t* p, const float* x, int64_t n) {
    int64_t i = 0;
    float s = 0.0f;
#if WG_GGUF_AVX2 && defined(__F16C__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 w = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * i)));
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), acc);
    }
    s = hsum256(acc);
#endif
    for (; i < n; ++i) s += rd_f16(p + 2 * i) * x[i];
    return s;
}

inline float vec_dot_bf16(const uint8_t* p, const float* x, int64_t n) {
    int64_t i = 0;
    float s = 0.0f;
#if WG_GGUF_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * i));
        __m256 w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), acc);
    }
    s = hsum256(acc);
#endif
    for (; i < n; ++i) s += bf16_to_f32(rd_u16(p + 2 * i)) * x[i];
    return s;
}

inline bool gguf_neon_fp16_enabled();
inline bool gguf_neon_bf16_enabled();

#if WG_GGUF_NEON_FP16 || defined(WG_GGUF_NEON_EMULATE)
// ARM64 native FP16 dot product (vld1q_u16 -> float16x8_t -> vcvt_f32_f16 -> vfmaq_f32).
// Compilable on aarch64 (+fp16) and under WG_GGUF_NEON_EMULATE (host x86 unit tests).
inline float vec_dot_f16_neon_fp16(const uint8_t* p, const float* x, int64_t n) {
    int64_t i = 0;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        const float16x8_t w = vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t*>(p + 2 * i)));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(w)), vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(w)), vld1q_f32(x + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += rd_f16(p + 2 * i) * x[i];
    return s;
}

// ARM64 native FP16xFP16 dot product using vfmaq_f16 (8 FP16 lanes/register), widened to FP32 every 32
// elements via vcvt_f32_f16 to prevent FP16 accumulator overflow on long rows.
inline float vec_dot_f16_f16_neon_fp16(const uint8_t* a, const uint8_t* b, int64_t n) {
    int64_t i = 0;
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n;) {
        float16x8_t tile = vdupq_n_f16(0);
        const int64_t end = std::min<int64_t>(n & ~7LL, i + 32);
        for (; i < end; i += 8) {
            const float16x8_t va = vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t*>(a + 2 * i)));
            const float16x8_t vb = vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t*>(b + 2 * i)));
            tile = vfmaq_f16(tile, va, vb);
        }
        sum0 = vaddq_f32(sum0, vcvt_f32_f16(vget_low_f16(tile)));
        sum1 = vaddq_f32(sum1, vcvt_f32_f16(vget_high_f16(tile)));
    }
    float s = vaddvq_f32(vaddq_f32(sum0, sum1));
    for (; i < n; ++i) s += rd_f16(a + 2 * i) * rd_f16(b + 2 * i);
    return s;
}
#endif

#if WG_GGUF_NEON_BF16 || defined(WG_GGUF_NEON_EMULATE)
// ARM64 native BF16 dot product using vbfdotq_f32. Uses a 2-term BF16 split of fp32 x (x_hi + x_lo)
// so arbitrary fp32 activations stay within ~1e-5 of fp64 while using native BFDOT instructions.
inline float vec_dot_bf16_neon_bf16(const uint8_t* p, const float* x, int64_t n) {
    int64_t i = 0;
    float32x4_t acc_hi = vdupq_n_f32(0.0f);
    float32x4_t acc_lo = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        const bfloat16x8_t w = vreinterpretq_bf16_u16(vld1q_u16(reinterpret_cast<const uint16_t*>(p + 2 * i)));
        const float32x4_t x0 = vld1q_f32(x + i);
        const float32x4_t x1 = vld1q_f32(x + i + 4);
        const bfloat16x4_t xh0 = vcvt_bf16_f32(x0);
        const bfloat16x4_t xh1 = vcvt_bf16_f32(x1);
        const bfloat16x8_t xhi = vcombine_bf16(xh0, xh1);
#if WG_GGUF_NEON_BF16
        const float32x4_t f0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vreinterpret_u16_bf16(xh0)), 16));
        const float32x4_t f1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vreinterpret_u16_bf16(xh1)), 16));
#else
        const float32x4_t f0 = vcvt_f32_bf16(xh0);
        const float32x4_t f1 = vcvt_f32_bf16(xh1);
#endif
        const bfloat16x8_t xlo = vcombine_bf16(vcvt_bf16_f32(vsubq_f32(x0, f0)), vcvt_bf16_f32(vsubq_f32(x1, f1)));
        acc_hi = vbfdotq_f32(acc_hi, w, xhi);
        acc_lo = vbfdotq_f32(acc_lo, w, xlo);
    }
    float s = vaddvq_f32(vaddq_f32(acc_hi, acc_lo));
    for (; i < n; ++i) s += bf16_to_f32(rd_u16(p + 2 * i)) * x[i];
    return s;
}
#endif

// dot(row, x) for a row of `n` elements of type `t`.
inline float vec_dot(uint32_t t, const void* row, const float* x, int64_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(row);
    switch (t) {
        case GGML_F32: return dot_f32(reinterpret_cast<const float*>(p), x, n);
        case GGML_F16:
#if WG_GGUF_NEON_FP16
            if (gguf_neon_fp16_enabled()) return vec_dot_f16_neon_fp16(p, x, n);
#endif
            return vec_dot_f16(p, x, n);
        case GGML_BF16:
#if WG_GGUF_NEON_BF16
            if (gguf_neon_bf16_enabled()) return vec_dot_bf16_neon_bf16(p, x, n);
#endif
            return vec_dot_bf16(p, x, n);
        case GGML_Q8_0: return vec_dot_q8_0(p, x, n);
        case GGML_Q4_0: return vec_dot_q4_0(p, x, n);
        case GGML_Q4_1: return vec_dot_legacy_qm<0>(p, x, n);
        case GGML_Q5_0: return vec_dot_legacy_qm<1>(p, x, n);
        case GGML_Q5_1: return vec_dot_legacy_qm<2>(p, x, n);
        case GGML_Q2_K: {
            float sum = 0.0f;
            const int64_t nb = n / QK_K;
            for (int64_t i = 0; i < nb; ++i) {
                const uint8_t* b = p + i * 84;
                const uint8_t* scales = b;
                const uint8_t* q = b + 16;
                const float d = rd_f16(b + 80);
                const float dmin = rd_f16(b + 82);
                const float* xb = x + i * QK_K;
                int is = 0;
                for (int hn = 0; hn < QK_K; hn += 128) {
#if defined(__aarch64__)
                    const uint8x16_t q0 = vld1q_u8(q);
                    const uint8x16_t q1 = vld1q_u8(q + 16);
                    const uint8x16_t m3 = vdupq_n_u8(3);
                    auto dot16 = [&](uint8x16_t qv, const float* xp, uint8_t sc) {
                        const float dl = d * (float)(sc & 0xF);
                        const float ml = dmin * (float)(sc >> 4);
                        const uint16x8_t lo16 = vmovl_u8(vget_low_u8(qv));
                        const uint16x8_t hi16 = vmovl_u8(vget_high_u8(qv));
                        const float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
                        const float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
                        const float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
                        const float32x4_t f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
                        const float32x4_t x0 = vld1q_f32(xp);
                        const float32x4_t x1 = vld1q_f32(xp + 4);
                        const float32x4_t x2 = vld1q_f32(xp + 8);
                        const float32x4_t x3 = vld1q_f32(xp + 12);
                        float32x4_t acc = vmulq_f32(f0, x0);
                        acc = vfmaq_f32(acc, f1, x1);
                        acc = vfmaq_f32(acc, f2, x2);
                        acc = vfmaq_f32(acc, f3, x3);
                        const float32x4_t sx = vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3));
                        return dl * vaddvq_f32(acc) - ml * vaddvq_f32(sx);
                    };
                    sum += dot16(vandq_u8(q0, m3), xb + 0, scales[is + 0]);
                    sum += dot16(vandq_u8(q1, m3), xb + 16, scales[is + 1]);
                    sum += dot16(vandq_u8(vshrq_n_u8(q0, 2), m3), xb + 32, scales[is + 2]);
                    sum += dot16(vandq_u8(vshrq_n_u8(q1, 2), m3), xb + 48, scales[is + 3]);
                    sum += dot16(vandq_u8(vshrq_n_u8(q0, 4), m3), xb + 64, scales[is + 4]);
                    sum += dot16(vandq_u8(vshrq_n_u8(q1, 4), m3), xb + 80, scales[is + 5]);
                    sum += dot16(vshrq_n_u8(q0, 6), xb + 96, scales[is + 6]);
                    sum += dot16(vshrq_n_u8(q1, 6), xb + 112, scales[is + 7]);
                    is += 8;
                    xb += 128;
#else
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc0 = scales[is++];
                        float dl0 = d * (float)(sc0 & 0xF), ml0 = dmin * (float)(sc0 >> 4);
                        float s0 = 0.0f, sx0 = 0.0f;
                        for (int l = 0; l < 16; ++l) {
                            const float xv = xb[l];
                            s0 += xv * (float)((q[l] >> shift) & 3);
                            sx0 += xv;
                        }
                        sum += dl0 * s0 - ml0 * sx0;
                        xb += 16;
                        uint8_t sc1 = scales[is++];
                        float dl1 = d * (float)(sc1 & 0xF), ml1 = dmin * (float)(sc1 >> 4);
                        float s1 = 0.0f, sx1 = 0.0f;
                        for (int l = 0; l < 16; ++l) {
                            const float xv = xb[l];
                            s1 += xv * (float)((q[l + 16] >> shift) & 3);
                            sx1 += xv;
                        }
                        sum += dl1 * s1 - ml1 * sx1;
                        xb += 16;
                        shift += 2;
                    }
#endif
                    q += 32;
                }
            }
            return sum;
        }
        case GGML_Q4_K: return vec_dot_qk_45<false>(p, x, n);
        case GGML_Q5_K: return vec_dot_qk_45<true>(p, x, n);
        case GGML_Q6_K: return vec_dot_q6_k(p, x, n);
        default: throw std::runtime_error(std::string("gguf: vec_dot unsupported for type ") + type_traits(t).name);
    }
}

// ---------------------------------------------------------------------------
// Integer matmul path (weights Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K).
//
// Activations are quantized ONCE per matmul input to Q8_0-style blocks (32 x int8 + fp32 scale d + fp32
// s = d * sum(q)). Each weight block is decoded once into 32 bytes and dotted against NT (1..4) activation
// rows with u8 x s8 -> s32 products: vpmaddubsw + vpmaddwd (AVX2) or a single vpdpbusd (AVX-VNNI). Signed
// weights use the sign trick (|w| x sign(y, w)). The exact per-block int32 lanes are scaled into 8 fp32
// lanes per token and reduced with ONE horizontal sum per (row, token).
//
// Invariants (tested): AVX2 and AVX-VNNI kernels are bit-identical (exact integer lanes, same fp32 op
// sequence); the NT-token tile result for each token is bit-identical to NT = 1, so prefill tiling and
// batched decode below kQ8PackMinT tokens never change a token's numbers. Matmuls with T >= kQ8PackMinT
// run the packed 4x8 GEMM (q8_gemm_4x8_fn), whose every output is bit-identical to q8_dot_scalar, so
// within such a call a token's numbers never depend on its panel, its position or the ISA either. No int16 saturation: |w| <= 128, |y| <= 127 (Q8_0 pairs
// reach 32512 < 32767), every other format is smaller.
// ---------------------------------------------------------------------------
struct Q8ActRow {
    const int8_t* q = nullptr; // [K] quantized activations
    const float* d = nullptr;  // [K / 32] block scales
    const float* s = nullptr;  // [K / 32] d * sum(q) of the block (min / offset terms)
};

inline float f16_scale(const uint8_t* p) {
#if defined(__F16C__)
    return _cvtsh_ss(rd_u16(p));
#else
    return rd_f16(p);
#endif
}

// Rare path of the activation quantizer, shared by the scalar and AVX2 paths so every ISA sees the same
// bytes: a block with any NaN / +-Inf element, or with amax so small that 127 / amax overflows. Nothing
// non-finite is ever converted to int. Non-finite block -> q = 0, s = 0, d = NaN: the NaN reaches every
// dot product that reads the block (d multiplies the block's integer sum), identically on scalar / AVX2 /
// AVX-VNNI. Tiny finite block -> round-half-even(x / amax * 127), clamped to [-127, 127].
inline void quantize_act_block_q8_special(const float* x, int8_t* q, float* d, float* s) {
    bool finite = true;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(x[j]);
        finite = finite && a <= std::numeric_limits<float>::max(); // false for NaN and Inf
        amax = std::max(amax, a);
    }
    if (!finite) {
        std::memset(q, 0, 32);
        *d = std::numeric_limits<float>::quiet_NaN();
        *s = 0.0f;
        return;
    }
    int isum = 0;
    for (int j = 0; j < 32; ++j) {
        const int v = amax > 0.0f ? std::clamp((int)std::nearbyint(x[j] / amax * 127.0f), -127, 127) : 0;
        q[j] = (int8_t)v;
        isum += v;
    }
    *d = amax / 127.0f;
    *s = *d * (float)isum;
}

// Portable path for one 32-element block (also the reference the AVX2 path must match byte for byte).
inline void quantize_act_block_q8_scalar(const float* x, int8_t* q, float* d, float* s) {
    bool finite = true;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(x[j]);
        finite = finite && a <= std::numeric_limits<float>::max();
        amax = std::max(amax, a);
    }
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (!finite || !(id <= std::numeric_limits<float>::max())) {
        quantize_act_block_q8_special(x, q, d, s);
        return;
    }
    int isum = 0;
    for (int j = 0; j < 32; ++j) {
        const int v = std::clamp((int)std::nearbyint(x[j] * id), -127, 127);
        q[j] = (int8_t)v;
        isum += v;
    }
    *d = amax / 127.0f;
    *s = *d * (float)isum;
}

// Quantize one activation row of K (multiple of 32) floats: d = amax / 127, q = round-half-even(x * 127 / amax).
// The AVX2 and scalar paths produce identical bytes / scales. Finite block with finite 127 / amax: every
// |x * id| <= 127 * (1 + 2^-23)^2, so the AVX2 conversion lands in [-127, 127] without a clamp. Anything else
// (NaN / Inf, or a subnormal-scale amax) takes quantize_act_block_q8_special on both paths.
inline void quantize_act_row_q8(const float* x, int64_t K, int8_t* q, float* d, float* s) {
    for (int64_t b = 0; b < K / 32; ++b, x += 32, q += 32) {
#if WG_GGUF_AVX2
        const __m256 sign = _mm256_set1_ps(-0.0f);
        const __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8), v2 = _mm256_loadu_ps(x + 16),
                     v3 = _mm256_loadu_ps(x + 24);
        const __m256 a0 = _mm256_andnot_ps(sign, v0), a1 = _mm256_andnot_ps(sign, v1),
                     a2 = _mm256_andnot_ps(sign, v2), a3 = _mm256_andnot_ps(sign, v3);
        // maxps drops NaN, so finiteness is checked on its own: |x| > FLT_MAX or unordered (NaN / Inf).
        const __m256 big = _mm256_set1_ps(std::numeric_limits<float>::max());
        const __m256 bad = _mm256_or_ps(
            _mm256_or_ps(_mm256_cmp_ps(a0, big, _CMP_NLE_UQ), _mm256_cmp_ps(a1, big, _CMP_NLE_UQ)),
            _mm256_or_ps(_mm256_cmp_ps(a2, big, _CMP_NLE_UQ), _mm256_cmp_ps(a3, big, _CMP_NLE_UQ)));
        __m256 mx = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        if (_mm256_movemask_ps(bad) != 0 || !(id <= std::numeric_limits<float>::max())) {
            quantize_act_block_q8_special(x, q, d + b, s + b);
            continue;
        }
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid)), i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid)), i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
        __m256i sum = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        s4 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        s4 = _mm_add_epi32(s4, _mm_srli_si128(s4, 4));
        const int isum = _mm_cvtsi128_si32(s4);
        __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), p);
        d[b] = amax / 127.0f;
        s[b] = d[b] * (float)isum;
#else
        quantize_act_block_q8_scalar(x, q, d + b, s + b);
#endif
    }
}

// ---------------------------------------------------------------------------
// Packed activations for the 4-row x 8-token prefill GEMM (q8_gemm_4x8, T >= kQ8PackMinT).
//
// Tokens go in panels of 8 (the last panel zero-padded: q = 0, d = 0, s = 0; padded outputs are never
// stored). Inside a panel, block b of all 8 tokens is ONE contiguous, 64-byte-aligned 256-byte tile,
// transposed in 4-byte groups:
//   q [p][b][k][t][4]  = token 8p+t, elements 4k..4k+3 of block b      (8 rows of 32 bytes)
//   d [p][b][t], s[p][b][t]                                              (one __m256 each)
//   ys[p][b][h][t]     = sum of q over elements 16h..16h+15 (int32)      (zero-point corrections)
// One vpdpbusd of the 4 weight bytes w[4k..4k+3] (broadcast) against tile row k adds group k of the
// block for all 8 tokens at once: int32 lane t is token t, so the GEMM never reduces horizontally and
// the 4 KiB-strided row-major token rows (K = 4096 / 14336 bytes) never alias in L1.
// ---------------------------------------------------------------------------
constexpr int kQ8Panel = 8;    // tokens per packed panel
constexpr int kQ8PackMinT = 8; // matmuls with T >= this run the packed GEMM

struct Q8Panel {
    const int8_t* q = nullptr;   // [K/32][8][8][4]
    const float* d = nullptr;    // [K/32][8]
    const float* s = nullptr;    // [K/32][8]
    const int32_t* ys = nullptr; // [K/32][2][8]
};

class Q8ActPacked {
public:
    Q8ActPacked() = default;
    Q8ActPacked(const Q8ActPacked&) = delete;
    Q8ActPacked& operator=(const Q8ActPacked&) = delete;
    void resize(int T, int64_t K) {
        panels_ = (T + kQ8Panel - 1) / kQ8Panel;
        nb_ = K / 32;
        const size_t tiles = (size_t)panels_ * (size_t)nb_;
        // q (256 B) + ys (64 B) + d (32 B) + s (32 B) per (panel, block): every section is 32-byte aligned
        // (sufficient for 256-bit AVX2/AVX-VNNI aligned loads; base is 64-byte aligned).
        raw_.resize(tiles * 384 + 64);
        uint8_t* base = raw_.data() + ((64 - (reinterpret_cast<uintptr_t>(raw_.data()) & 63)) & 63);
        q_ = reinterpret_cast<int8_t*>(base);
        ys_ = reinterpret_cast<int32_t*>(base + tiles * 256);
        d_ = reinterpret_cast<float*>(base + tiles * 320);
        s_ = reinterpret_cast<float*>(base + tiles * 352);
    }
    // Transpose panel p from nt (1..8) quantized token rows; tokens nt..7 are zero-filled.
    void pack_panel(int p, const Q8ActRow* rows, int nt) {
        for (int64_t b = 0; b < nb_; ++b) {
            const size_t tile = (size_t)p * (size_t)nb_ + (size_t)b;
            int8_t* q = q_ + tile * 256;
            int32_t* ys = ys_ + tile * 16;
            float* d = d_ + tile * 8;
            float* s = s_ + tile * 8;
            for (int t = 0; t < kQ8Panel; ++t) {
                if (t >= nt) {
                    for (int k = 0; k < 8; ++k) std::memset(q + 32 * k + 4 * t, 0, 4);
                    ys[t] = ys[8 + t] = 0;
                    d[t] = s[t] = 0.0f;
                    continue;
                }
                const int8_t* src = rows[t].q + b * 32;
                for (int k = 0; k < 8; ++k) std::memcpy(q + 32 * k + 4 * t, src + 4 * k, 4);
                int lo = 0, hi = 0;
                for (int j = 0; j < 16; ++j) { lo += src[j]; hi += src[16 + j]; }
                ys[t] = lo;
                ys[8 + t] = hi;
                d[t] = rows[t].d[b];
                s[t] = rows[t].s[b];
            }
        }
    }
    Q8Panel panel(int p) const {
        const size_t tile = (size_t)p * (size_t)nb_;
        return {q_ + tile * 256, d_ + tile * 8, s_ + tile * 8, ys_ + tile * 16};
    }
    int panels() const { return panels_; }

private:
    std::vector<uint8_t> raw_;
    int8_t* q_ = nullptr;
    int32_t* ys_ = nullptr;
    float *d_ = nullptr, *s_ = nullptr;
    int panels_ = 0;
    int64_t nb_ = 0;
};

// T rows of K activations, quantized once and shared by every matmul that reads the same input.
// For T >= kQ8PackMinT the rows are also packed (Q8ActPacked) for the 4x8 GEMM.
class Q8ActBuffer {
public:
    Q8ActBuffer() = default;
    Q8ActBuffer(const Q8ActBuffer&) = delete;
    Q8ActBuffer& operator=(const Q8ActBuffer&) = delete;
    void resize(int T, int64_t K) {
        T_ = T;
        K_ = K;
        q_.resize((size_t)T * (size_t)K);
        d_.resize((size_t)T * (size_t)(K / 32));
        s_.resize(d_.size());
        packed_ok_ = false;
        if (T >= kQ8PackMinT) packed_.resize(T, K);
    }
    int panels() const { return T_ >= kQ8PackMinT ? (T_ + kQ8Panel - 1) / kQ8Panel : 0; }
    // Pack panel p (rows 8p .. 8p+7 already quantized); call mark_packed() once every panel is done.
    void pack_panel(int p) {
        Q8ActRow rows[kQ8Panel];
        const int nt = std::min(kQ8Panel, T_ - p * kQ8Panel);
        for (int t = 0; t < nt; ++t) rows[t] = row(p * kQ8Panel + t);
        packed_.pack_panel(p, rows, nt);
    }
    void mark_packed() { packed_ok_ = T_ >= kQ8PackMinT; }
    // Packed panels, or nullptr when T < kQ8PackMinT or the panels were not built for the current rows.
    const Q8ActPacked* packed() const { return packed_ok_ ? &packed_ : nullptr; }
    // Quantize rows [t0, t1) of x ([T, K] row-major); resize() first.
    void quantize_rows(const float* x, int t0, int t1) {
        const size_t nb = (size_t)(K_ / 32);
        for (int t = t0; t < t1; ++t) {
            quantize_act_row_q8(x + (size_t)t * K_, K_, q_.data() + (size_t)t * K_, d_.data() + (size_t)t * nb,
                                s_.data() + (size_t)t * nb);
        }
    }
    void quantize(const float* x, int T, int64_t K) {
        resize(T, K);
        quantize_rows(x, 0, T);
        for (int p = 0; p < panels(); ++p) pack_panel(p);
        mark_packed();
    }
    Q8ActRow row(int t) const {
        const size_t nb = (size_t)(K_ / 32);
        return {q_.data() + (size_t)t * K_, d_.data() + (size_t)t * nb, s_.data() + (size_t)t * nb};
    }
    int T() const { return T_; }
    int64_t K() const { return K_; }

private:
    std::vector<int8_t> q_;
    std::vector<float> d_, s_;
    Q8ActPacked packed_;
    bool packed_ok_ = false;
    int T_ = 0;
    int64_t K_ = 0;
};

inline bool q8_dot_supported(uint32_t t) {
    return t == GGML_Q4_0 || t == GGML_Q4_1 || t == GGML_Q5_0 || t == GGML_Q5_1 || t == GGML_Q8_0 ||
           t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K;
}

// acc + a * b with ONE rounding wherever the target has hardware FMA (x86 -mfma, every AArch64), else two.
// Spelled out so -ffp-contract never decides per call site: the scalar reference and the block-wise
// (NEON sdot) kernels then run the identical fp32 sequence and stay bit-identical at every tile width.
inline float q8_fmac(float a, float b, float acc) {
#if defined(__FMA__) || defined(__aarch64__)
    return std::fma(a, b, acc);
#else
    return a * b + acc; // no FMA instructions on this target: nothing to contract into
#endif
}

// Portable reference for one (row, token): same integer sums, scalar fp32 accumulation. Never inlined so
// every caller (any tile width) runs the exact same instruction sequence.
#if defined(__GNUC__) && !defined(__clang__)
#define WG_GGUF_NO_TREE_VECT __attribute__((optimize("no-tree-vectorize")))
#else
#define WG_GGUF_NO_TREE_VECT
#endif
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
WG_GGUF_NO_TREE_VECT inline float q8_dot_scalar(uint32_t type, const uint8_t* row, const Q8ActRow& x, int64_t K) {
    float acc = 0.0f, mins = 0.0f;
    int w[32];
    if (type == GGML_Q4_K || type == GGML_Q5_K) {
        const bool q5 = type == GGML_Q5_K;
        const size_t bytes = q5 ? kQ5_KBytes : kQ4_KBytes;
        for (int64_t sb = 0; sb < K / QK_K; ++sb) {
            const uint8_t* p = row + (size_t)sb * bytes;
            const float d = rd_f16(p), dmin = rd_f16(p + 2);
            const uint8_t* qh = p + 16;
            const uint8_t* q = q5 ? p + 48 : p + 16;
            for (int j = 0; j < 8; ++j) {
                uint8_t sc, m;
                get_scale_min_k4(j, p + 4, sc, m);
                const uint8_t* qq = q + 32 * (j / 2);
                const int64_t b = sb * 8 + j;
                int isum = 0;
                for (int l = 0; l < 32; ++l) {
                    int v = (j & 1) ? (qq[l] >> 4) : (qq[l] & 0xF);
                    if (q5 && (qh[l] & (1u << j))) v += 16;
                    isum += v * x.q[b * 32 + l];
                }
                acc = q8_fmac((d * (float)sc) * x.d[b], (float)isum, acc);
                mins = q8_fmac(dmin * (float)m, x.s[b], mins);
            }
        }
        return acc - mins;
    }
    if (type == GGML_Q6_K) {
        for (int64_t sb = 0; sb < K / QK_K; ++sb) {
            const uint8_t* p = row + (size_t)sb * kQ6_KBytes;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
            const float d = rd_f16(p + 208);
            for (int half = 0; half < 2; ++half, ql += 64, qh += 32, sc += 8) {
                for (int g = 0; g < 4; ++g) {
                    const int64_t b = sb * 8 + half * 4 + g;
                    int sa = 0, sbb = 0;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t lo = (g & 1) ? ql[l + 32] : ql[l];
                        const int v = (int)(((g < 2) ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (2 * g)) & 3) << 4)) - 32;
                        (l < 16 ? sa : sbb) += v * x.q[b * 32 + l];
                    }
                    acc = q8_fmac(d * x.d[b], (float)(sa * sc[2 * g] + sbb * sc[2 * g + 1]), acc);
                }
            }
        }
        return acc;
    }
    size_t bytes = 0;
    switch (type) {
        case GGML_Q4_0: bytes = kQ4_0Bytes; break;
        case GGML_Q4_1: bytes = kQ4_1Bytes; break;
        case GGML_Q5_0: bytes = kQ5_0Bytes; break;
        case GGML_Q5_1: bytes = kQ5_1Bytes; break;
        case GGML_Q8_0: bytes = kQ8_0Bytes; break;
        default: throw std::runtime_error(std::string("gguf: q8 dot unsupported for type ") + type_traits(type).name);
    }
    for (int64_t b = 0; b < K / 32; ++b) {
        const uint8_t* p = row + (size_t)b * bytes;
        const float dw = rd_f16(p);
        float mw = 0.0f;
        if (type == GGML_Q8_0) {
            for (int j = 0; j < 32; ++j) w[j] = (int8_t)p[2 + j];
        } else if (type == GGML_Q4_0 || type == GGML_Q4_1) {
            const uint8_t* qs = p + (type == GGML_Q4_0 ? 2 : 4);
            const int off = type == GGML_Q4_0 ? 8 : 0;
            for (int j = 0; j < 16; ++j) { w[j] = (qs[j] & 0xF) - off; w[j + 16] = (qs[j] >> 4) - off; }
        } else {
            const bool q51 = type == GGML_Q5_1;
            uint32_t qh;
            std::memcpy(&qh, p + (q51 ? 4 : 2), 4);
            const uint8_t* qs = p + (q51 ? 8 : 6);
            const int off = q51 ? 0 : 16;
            for (int j = 0; j < 16; ++j) {
                w[j] = (int)((qs[j] & 0xF) | (((qh >> j) & 1u) << 4)) - off;
                w[j + 16] = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - off;
            }
        }
        if (type == GGML_Q4_1 || type == GGML_Q5_1) mw = rd_f16(p + 2);
        int isum = 0;
        for (int j = 0; j < 32; ++j) isum += w[j] * x.q[b * 32 + j];
        acc = q8_fmac(dw * x.d[b], (float)isum, acc);
        mins = q8_fmac(mw, x.s[b], mins);
    }
    return acc + mins;
}

// out[t] = dot(row, xs[t]) for t < NT.
using Q8DotFn = void (*)(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out);
enum class Q8Isa {
    Scalar = 0,
    Avx2 = 1,
    Vnni = 2,
    Avx512Vnni = 3,
    NeonDot = 4,
    NeonI8mm = 5,
    NeonSve2 = 6,
    NeonSme2 = 7,
    RiscvRvv = 8,
};

template <int kType, int NT>
void q8_scalar_entry(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    for (int t = 0; t < NT; ++t) out[t] = q8_dot_scalar((uint32_t)kType, row, xs[t], K);
}

#if WG_GGUF_AVX2
struct Q8DotAvx2 {
    static constexpr bool kWide = false;
    static inline __m256i dot(__m256i u, __m256i s) {
        return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
    }
};
#if WG_GGUF_VNNI
struct Q8DotVnni {
    static constexpr bool kWide = false;
    __attribute__((target("avx2,fma,avxvnni"))) static inline __m256i dot(__m256i u, __m256i s) {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
    }
};
#endif
#if WG_GGUF_AVX512
#define WG_AVX512_TARGET "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni"
// Same exact int32 lanes as Q8DotVnni (vpdpbusd is exact). dot() is the EVEX ymm form; dot2() fuses two
// adjacent 32-byte sub-blocks into ONE 512-bit vpdpbusd and hands back the two 8-lane halves, so the fp32
// sequence (and the result) stays bit-identical to the AVX2 / AVX-VNNI kernels.
struct Q8DotAvx512 {
    static constexpr bool kWide = true;
    __attribute__((target(WG_AVX512_TARGET))) static inline __m256i dot(__m256i u, __m256i s) {
        return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
    }
    __attribute__((target(WG_AVX512_TARGET))) static inline void dot2(__m256i u0, __m256i u1, __m256i s0, __m256i s1,
                                                                     __m256i& r0, __m256i& r1) {
        const __m512i u = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
        const __m512i s = _mm512_inserti64x4(_mm512_castsi256_si512(s0), s1, 1);
        const __m512i r = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, s);
        r0 = _mm512_castsi512_si256(r);
        r1 = _mm512_extracti64x4_epi64(r, 1);
    }
};
#endif

inline int hsum256_epi32(__m256i v) {
    const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i s1 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, 0x4E));
    const __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0xB1));
    return _mm_cvtsi128_si32(s2);
}

// Legacy 32-element blocks. kKind: 0 = Q4_0, 1 = Q4_1, 2 = Q5_0, 3 = Q5_1, 4 = Q8_0.
template <class P, int kKind, int NT>
inline void q8_dot_legacy(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    constexpr size_t kBytes = kKind == 0 ? kQ4_0Bytes : kKind == 1 ? kQ4_1Bytes : kKind == 2 ? kQ5_0Bytes
                            : kKind == 3 ? kQ5_1Bytes : kQ8_0Bytes;
    constexpr bool kSigned = kKind == 0 || kKind == 2 || kKind == 4;
    constexpr bool kMin = kKind == 1 || kKind == 3;
    float acc[NT], mins[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; mins[t] = 0.0f; }
    for (int64_t b = 0; b < K / 32; ++b) {
        const uint8_t* p = row + (size_t)b * kBytes;
        const float dw = f16_scale(p);
        __m256i w;
        if constexpr (kKind == 4) w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
        else if constexpr (kKind == 0) w = _mm256_sub_epi8(unpack_nibbles32(p + 2), _mm256_set1_epi8(8));
        else if constexpr (kKind == 1) w = unpack_nibbles32(p + 4);
        else if constexpr (kKind == 2)
            w = _mm256_sub_epi8(_mm256_or_si256(unpack_nibbles32(p + 6), qh_bits_to_0x10(p + 2)), _mm256_set1_epi8(16));
        else w = _mm256_or_si256(unpack_nibbles32(p + 8), qh_bits_to_0x10(p + 4));
        __m256i u = w;
        if constexpr (kSigned) u = _mm256_sign_epi8(w, w);
        float mw = 0.0f;
        if constexpr (kMin) mw = f16_scale(p + 2);
        for (int t = 0; t < NT; ++t) {
            __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32));
            if constexpr (kSigned) y = _mm256_sign_epi8(y, w);
            acc[t] = q8_fmac(dw * xs[t].d[b], (float)hsum256_epi32(P::dot(u, y)), acc[t]);
            if constexpr (kMin) mins[t] = q8_fmac(mw, xs[t].s[b], mins[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = acc[t] + mins[t];
}

// Q4_K / Q5_K: 8 sub-blocks of 32 (6-bit scale + min) per 256-element super-block.
template <class P, bool kQ5, int NT>
inline void q8_dot_qk45(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    constexpr size_t kBytes = kQ5 ? kQ5_KBytes : kQ4_KBytes;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float acc[NT], mins[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; mins[t] = 0.0f; }
    for (int64_t sb = 0; sb < K / QK_K; ++sb) {
        const uint8_t* p = row + (size_t)sb * kBytes;
        const float d = f16_scale(p), dmin = f16_scale(p + 2);
        float ds[8], dm[8];
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            get_scale_min_k4(j, p + 4, sc, m);
            ds[j] = d * (float)sc;
            dm[j] = dmin * (float)m;
        }
        const uint8_t* q = kQ5 ? p + 48 : p + 16;
        __m256i hb = _mm256_setzero_si256();
        if constexpr (kQ5) hb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        for (int j = 0; j < 4; ++j) {
            const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32 * j));
            __m256i w0 = _mm256_and_si256(q32, m4), w1 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m4);
            if constexpr (kQ5) {
                const __m256i b0 = _mm256_set1_epi8((char)(1u << (2 * j))), b1 = _mm256_set1_epi8((char)(2u << (2 * j)));
                const __m256i x10 = _mm256_set1_epi8(0x10);
                w0 = _mm256_or_si256(w0, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, b0), b0), x10));
                w1 = _mm256_or_si256(w1, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, b1), b1), x10));
            }
            const int64_t b = sb * 8 + 2 * j;
            for (int t = 0; t < NT; ++t) {
                const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32));
                const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32 + 32));
                __m256i r0, r1;
                if constexpr (P::kWide) {
                    P::dot2(w0, w1, y0, y1, r0, r1);
                } else {
                    r0 = P::dot(w0, y0);
                    r1 = P::dot(w1, y1);
                }
                acc[t] = q8_fmac(ds[2 * j] * xs[t].d[b], (float)hsum256_epi32(r0), acc[t]);
                acc[t] = q8_fmac(ds[2 * j + 1] * xs[t].d[b + 1], (float)hsum256_epi32(r1), acc[t]);
                mins[t] = q8_fmac(dm[2 * j], xs[t].s[b], mins[t]);
                mins[t] = q8_fmac(dm[2 * j + 1], xs[t].s[b + 1], mins[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = acc[t] - mins[t];
}

// Q6_K: 16 sub-blocks of 16 (int8 scale) per 256-element super-block; q = 6 bits - 32.
template <class P, int NT>
inline void q8_dot_q6k(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(3), k32 = _mm256_set1_epi8(32);
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int64_t sb = 0; sb < K / QK_K; ++sb) {
        const uint8_t* p = row + (size_t)sb * kQ6_KBytes;
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
        const float d = f16_scale(p + 208);
        for (int half = 0; half < 2; ++half, ql += 64, qh += 32, sc += 8) {
            const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            __m256i w[4];
            w[0] = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(h, m3), 4));
            w[1] = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m3), 4));
            w[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m3), 4));
            w[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m3), 4));
            if constexpr (P::kWide) {
                for (int g = 0; g < 4; g += 2) {
                    const __m256i wa = _mm256_sub_epi8(w[g], k32), wb = _mm256_sub_epi8(w[g + 1], k32);
                    const __m256i ua = _mm256_sign_epi8(wa, wa), ub = _mm256_sign_epi8(wb, wb);
                    const __m256i scva = _mm256_set_epi32(sc[2 * g + 1], sc[2 * g + 1], sc[2 * g + 1], sc[2 * g + 1],
                                                          sc[2 * g], sc[2 * g], sc[2 * g], sc[2 * g]);
                    const __m256i scvb = _mm256_set_epi32(sc[2 * g + 3], sc[2 * g + 3], sc[2 * g + 3], sc[2 * g + 3],
                                                          sc[2 * g + 2], sc[2 * g + 2], sc[2 * g + 2], sc[2 * g + 2]);
                    const int64_t b = sb * 8 + half * 4 + g;
                    for (int t = 0; t < NT; ++t) {
                        const __m256i ya = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32)), wa);
                        const __m256i yb = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32 + 32)), wb);
                        __m256i ra, rb;
                        P::dot2(ua, ub, ya, yb, ra, rb);
                        acc[t] = q8_fmac(d * xs[t].d[b], (float)hsum256_epi32(_mm256_mullo_epi32(ra, scva)), acc[t]);
                        acc[t] = q8_fmac(d * xs[t].d[b + 1], (float)hsum256_epi32(_mm256_mullo_epi32(rb, scvb)), acc[t]);
                    }
                }
            } else {
                for (int g = 0; g < 4; ++g) {
                    const __m256i wg = _mm256_sub_epi8(w[g], k32);
                    const __m256i u = _mm256_sign_epi8(wg, wg);
                    const int sa = sc[2 * g], sbb = sc[2 * g + 1];
                    const __m256i scv = _mm256_set_epi32(sbb, sbb, sbb, sbb, sa, sa, sa, sa);
                    const int64_t b = sb * 8 + half * 4 + g;
                    for (int t = 0; t < NT; ++t) {
                        const __m256i y = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32)), wg);
                        const __m256i is = _mm256_mullo_epi32(P::dot(u, y), scv);
                        acc[t] = q8_fmac(d * xs[t].d[b], (float)hsum256_epi32(is), acc[t]);
                    }
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = acc[t];
}

template <class P, int kType, int NT>
inline void q8_dot_kernel(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    if constexpr (kType == GGML_Q4_0) q8_dot_legacy<P, 0, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q4_1) q8_dot_legacy<P, 1, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q5_0) q8_dot_legacy<P, 2, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q5_1) q8_dot_legacy<P, 3, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q8_0) q8_dot_legacy<P, 4, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q4_K) q8_dot_qk45<P, false, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q5_K) q8_dot_qk45<P, true, NT>(row, xs, K, out);
    else q8_dot_q6k<P, NT>(row, xs, K, out);
}

template <int kType, int NT>
__attribute__((flatten)) void q8_avx2_entry(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    q8_dot_kernel<Q8DotAvx2, kType, NT>(row, xs, K, out);
}
#if WG_GGUF_VNNI
// flatten pulls the (default-target) kernel template and the avxvnni dot into this avxvnni function.
template <int kType, int NT>
__attribute__((target("avx2,fma,avxvnni"), flatten)) void q8_vnni_entry(const uint8_t* row, const Q8ActRow* xs,
                                                                         int64_t K, float* out) {
    q8_dot_kernel<Q8DotVnni, kType, NT>(row, xs, K, out);
}
#endif
#if WG_GGUF_AVX512
// Only ever reached through q8_dot_fn() after q8_resolve_isa() confirmed avx512f/bw/vl/vnni (CPU + OS).
template <int kType, int NT>
__attribute__((target(WG_AVX512_TARGET), flatten)) void q8_avx512_entry(const uint8_t* row, const Q8ActRow* xs,
                                                                         int64_t K, float* out) {
    q8_dot_kernel<Q8DotAvx512, kType, NT>(row, xs, K, out);
}
#endif
#endif // WG_GGUF_AVX2

// ---------------------------------------------------------------------------
// Block-wise integer kernels (ARM64 NEON sdot; portable reference policy for tests). Each 32-element block
// yields its EXACT int32 dot (or the two 16-element halves for Q6_K), then the fp32 accumulation runs the
// very same op sequence as q8_dot_scalar, so these kernels are bit-identical to the scalar path for every
// tile width. Integer policy I provides:
//   legacy<kType>(block, y32)            -> sum(w * y) for Q4_0 / Q4_1 / Q8_0
//   q4k_pair(q32, y64, i0, i1)           -> low-nibble sum vs y[0..31], high-nibble sum vs y[32..63]
//   q6k_group(ql, qh, g, y32, sa, sbb)   -> Q6_K group g of a half super-block, halves [0, 16) / [16, 32)
// ---------------------------------------------------------------------------
struct Q8IntScalar {
    template <int kType>
    WG_GGUF_NO_TREE_VECT static inline int legacy(const uint8_t* p, const int8_t* y) {
        int isum = 0;
        if constexpr (kType == GGML_Q8_0) {
            for (int j = 0; j < 32; ++j) isum += (int)(int8_t)p[2 + j] * y[j];
        } else {
            const uint8_t* qs = p + (kType == GGML_Q4_0 ? 2 : 4);
            const int off = kType == GGML_Q4_0 ? 8 : 0;
            for (int j = 0; j < 16; ++j) isum += ((qs[j] & 0xF) - off) * y[j] + ((qs[j] >> 4) - off) * y[j + 16];
        }
        return isum;
    }
    WG_GGUF_NO_TREE_VECT static inline void q4k_pair(const uint8_t* q, const int8_t* y, int& i0, int& i1) {
        i0 = 0;
        i1 = 0;
        for (int l = 0; l < 32; ++l) {
            i0 += (q[l] & 0xF) * y[l];
            i1 += (q[l] >> 4) * y[32 + l];
        }
    }
    WG_GGUF_NO_TREE_VECT static inline void q6k_group(const uint8_t* ql, const uint8_t* qh, int g, const int8_t* y, int& sa, int& sbb) {
        sa = 0;
        sbb = 0;
        for (int l = 0; l < 32; ++l) {
            const uint8_t lo = (g & 1) ? ql[l + 32] : ql[l];
            const int v = (int)(((g < 2) ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (2 * g)) & 3) << 4)) - 32;
            (l < 16 ? sa : sbb) += v * y[l];
        }
    }
};

#if WG_GGUF_NEON_DOT || defined(WG_GGUF_NEON_EMULATE)
// ARM64 dot-product extension: vdotq_s32 = 4-way int8 x int8 -> int32 per lane (signed x signed, so no
// sign trick). WG_GGUF_NEON_EMULATE (tests only) compiles this policy against a portable intrinsic shim.
struct Q8IntNeon {
    template <int kType>
    static inline int legacy(const uint8_t* p, const int8_t* y) {
        const int8x16_t y0 = vld1q_s8(y), y1 = vld1q_s8(y + 16);
        int8x16_t w0, w1;
        if constexpr (kType == GGML_Q8_0) {
            w0 = vld1q_s8(reinterpret_cast<const int8_t*>(p + 2));
            w1 = vld1q_s8(reinterpret_cast<const int8_t*>(p + 18));
        } else {
            const uint8x16_t qs = vld1q_u8(p + (kType == GGML_Q4_0 ? 2 : 4));
            w0 = vreinterpretq_s8_u8(vandq_u8(qs, vdupq_n_u8(0x0F)));
            w1 = vreinterpretq_s8_u8(vshrq_n_u8(qs, 4));
            if constexpr (kType == GGML_Q4_0) {
                w0 = vsubq_s8(w0, vdupq_n_s8(8));
                w1 = vsubq_s8(w1, vdupq_n_s8(8));
            }
        }
        return vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, y0), w1, y1));
    }
    static inline void q4k_pair(const uint8_t* q, const int8_t* y, int& i0, int& i1) {
        const uint8x16_t m4 = vdupq_n_u8(0x0F);
        const uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
        const int32x4_t z = vdupq_n_s32(0);
        i0 = vaddvq_s32(vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(q0, m4)), vld1q_s8(y)),
                                  vreinterpretq_s8_u8(vandq_u8(q1, m4)), vld1q_s8(y + 16)));
        i1 = vaddvq_s32(vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), vld1q_s8(y + 32)),
                                  vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), vld1q_s8(y + 48)));
    }
    static inline void q6k_group(const uint8_t* ql, const uint8_t* qh, int g, const int8_t* y, int& sa, int& sbb) {
        const uint8_t* src = (g & 1) ? ql + 32 : ql;
        const int8x16_t nib_shift = vdupq_n_s8((int8_t)(g < 2 ? 0 : -4)); // vshlq by a negative count = >>
        const int8x16_t hi_shift = vdupq_n_s8((int8_t)(-2 * g));
        const uint8x16_t m4 = vdupq_n_u8(0x0F), m3 = vdupq_n_u8(3);
        const int8x16_t k32 = vdupq_n_s8(32);
        const int32x4_t z = vdupq_n_s32(0);
        int8x16_t v[2];
        for (int h = 0; h < 2; ++h) {
            const uint8x16_t nib = vandq_u8(vshlq_u8(vld1q_u8(src + 16 * h), nib_shift), m4);
            const uint8x16_t hb = vshlq_n_u8(vandq_u8(vshlq_u8(vld1q_u8(qh + 16 * h), hi_shift), m3), 4);
            v[h] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(nib, hb)), k32);
        }
        sa = vaddvq_s32(vdotq_s32(z, v[0], vld1q_s8(y)));
        sbb = vaddvq_s32(vdotq_s32(z, v[1], vld1q_s8(y + 16)));
    }
};
#endif

template <class I, int kType, int NT>
inline void q8_dot_blockwise(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    static_assert(kType == GGML_Q4_0 || kType == GGML_Q4_1 || kType == GGML_Q8_0 || kType == GGML_Q4_K ||
                  kType == GGML_Q6_K, "q8_dot_blockwise: Q4_0 / Q4_1 / Q8_0 / Q4_K / Q6_K only");
    float acc[NT], mins[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; mins[t] = 0.0f; }
    if constexpr (kType == GGML_Q4_K) {
        for (int64_t sb = 0; sb < K / QK_K; ++sb) {
            const uint8_t* p = row + (size_t)sb * kQ4_KBytes;
            const float d = rd_f16(p), dmin = rd_f16(p + 2);
            for (int jp = 0; jp < 4; ++jp) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2 * jp, p + 4, sc0, m0);
                get_scale_min_k4(2 * jp + 1, p + 4, sc1, m1);
                const int64_t b = sb * 8 + 2 * jp;
                for (int t = 0; t < NT; ++t) {
                    int i0, i1;
                    I::q4k_pair(p + 16 + 32 * jp, xs[t].q + b * 32, i0, i1);
                    acc[t] = q8_fmac((d * (float)sc0) * xs[t].d[b], (float)i0, acc[t]);
                    mins[t] = q8_fmac(dmin * (float)m0, xs[t].s[b], mins[t]);
                    acc[t] = q8_fmac((d * (float)sc1) * xs[t].d[b + 1], (float)i1, acc[t]);
                    mins[t] = q8_fmac(dmin * (float)m1, xs[t].s[b + 1], mins[t]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) out[t] = acc[t] - mins[t];
    } else if constexpr (kType == GGML_Q6_K) {
        for (int64_t sb = 0; sb < K / QK_K; ++sb) {
            const uint8_t* p = row + (size_t)sb * kQ6_KBytes;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
            const float d = rd_f16(p + 208);
            for (int half = 0; half < 2; ++half, ql += 64, qh += 32, sc += 8) {
                for (int g = 0; g < 4; ++g) {
                    const int64_t b = sb * 8 + half * 4 + g;
                    for (int t = 0; t < NT; ++t) {
                        int sa, sbb;
                        I::q6k_group(ql, qh, g, xs[t].q + b * 32, sa, sbb);
                        acc[t] = q8_fmac(d * xs[t].d[b], (float)(sa * sc[2 * g] + sbb * sc[2 * g + 1]), acc[t]);
                    }
                }
            }
        }
        for (int t = 0; t < NT; ++t) out[t] = acc[t];
    } else {
        constexpr size_t kBytes = kType == GGML_Q4_0 ? kQ4_0Bytes : kType == GGML_Q4_1 ? kQ4_1Bytes : kQ8_0Bytes;
        for (int64_t b = 0; b < K / 32; ++b) {
            const uint8_t* p = row + (size_t)b * kBytes;
            const float dw = rd_f16(p);
            const float mw = kType == GGML_Q4_1 ? rd_f16(p + 2) : 0.0f;
            for (int t = 0; t < NT; ++t) {
                const int isum = I::template legacy<kType>(p, xs[t].q + b * 32);
                acc[t] = q8_fmac(dw * xs[t].d[b], (float)isum, acc[t]);
                mins[t] = q8_fmac(mw, xs[t].s[b], mins[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t] = acc[t] + mins[t];
    }
}

template <int kType>
inline constexpr bool q8_blockwise_type() {
    return kType == GGML_Q4_0 || kType == GGML_Q4_1 || kType == GGML_Q8_0 || kType == GGML_Q4_K || kType == GGML_Q6_K;
}

#if WG_GGUF_NEON_DOT
template <int kType, int NT>
void q8_neon_entry(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    q8_dot_blockwise<Q8IntNeon, kType, NT>(row, xs, K, out);
}
#endif

#if WG_GGUF_SVE2
// ARMv9 SVE2 vector-length agnostic integer dot policy (svdot_s32): handles 128-bit, 256-bit (Graviton 3/4),
// or wider SVE vectors with exact int32 block sums matching q8_dot_scalar bit-for-bit.
struct Q8IntSve2 {
    static inline int dot32_s8(const int8_t* w, const int8_t* y) {
        svint32_t acc = svdup_s32(0);
        const uint64_t vl = svcntb();
        for (uint64_t off = 0; off < 32; off += vl) {
            const svbool_t pg = svwhilelt_b8(off, (uint64_t)32);
            acc = svdot_s32(acc, svld1_s8(pg, w + off), svld1_s8(pg, y + off));
        }
        return (int)svaddv_s32(svptrue_b32(), acc);
    }
    static inline int dot16_s8(const int8_t* w, const int8_t* y) {
        const svbool_t pg = svwhilelt_b8((uint64_t)0, (uint64_t)16);
        const svint32_t acc = svdot_s32(svdup_s32(0), svld1_s8(pg, w), svld1_s8(pg, y));
        return (int)svaddv_s32(svptrue_b32(), acc);
    }
    template <int kType>
    static inline int legacy(const uint8_t* p, const int8_t* y) {
        if constexpr (kType == GGML_Q8_0) {
            return dot32_s8(reinterpret_cast<const int8_t*>(p + 2), y);
        } else {
            int8_t w[32];
            const uint8_t* qs = p + (kType == GGML_Q4_0 ? 2 : 4);
            const int off = kType == GGML_Q4_0 ? 8 : 0;
            for (int j = 0; j < 16; ++j) {
                w[j] = (int8_t)((int)(qs[j] & 0xF) - off);
                w[j + 16] = (int8_t)((int)(qs[j] >> 4) - off);
            }
            return dot32_s8(w, y);
        }
    }
    static inline void q4k_pair(const uint8_t* q, const int8_t* y, int& i0, int& i1) {
        int8_t w0[32], w1[32];
        for (int l = 0; l < 32; ++l) { w0[l] = (int8_t)(q[l] & 0xF); w1[l] = (int8_t)(q[l] >> 4); }
        i0 = dot32_s8(w0, y);
        i1 = dot32_s8(w1, y + 32);
    }
    static inline void q6k_group(const uint8_t* ql, const uint8_t* qh, int g, const int8_t* y, int& sa, int& sbb) {
        int8_t w[32];
        const uint8_t* src = (g & 1) ? ql + 32 : ql;
        for (int l = 0; l < 32; ++l) {
            const int nib = (g < 2) ? (src[l] & 0xF) : (src[l] >> 4);
            w[l] = (int8_t)((nib | (((qh[l] >> (2 * g)) & 3) << 4)) - 32);
        }
        sa = dot16_s8(w, y);
        sbb = dot16_s8(w + 16, y + 16);
    }
};
template <int kType, int NT>
void q8_sve2_entry(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    q8_dot_blockwise<Q8IntSve2, kType, NT>(row, xs, K, out);
}
#endif

#if WG_GGUF_RVV
// RISC-V Vector 1.0 (RVV 1.0) vector-length agnostic integer dot policy:
// Handles VLEN=128, 256, 512, 1024+ via __riscv_vsetvl_e8m1 + widening vwmul/vwredsum
// with exact int32 block sums matching q8_dot_scalar bit-for-bit.
struct Q8IntRvv {
    static inline int dot_n_s8(const int8_t* w, const int8_t* y, size_t n) {
        int32_t total = 0;
        size_t off = 0;
        while (off < n) {
            size_t vl = __riscv_vsetvl_e8m1(n - off);
            vint8m1_t vw = __riscv_vle8_v_i8m1(w + off, vl);
            vint8m1_t vy = __riscv_vle8_v_i8m1(y + off, vl);
            vint16m2_t prod = __riscv_vwmul_vv_i16m2(vw, vy, vl);
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t sum = __riscv_vwredsum_vs_i16m2_i32m1(prod, zero, vl);
            total += __riscv_vmv_x_s_i32m1_i32(sum);
            off += vl;
        }
        return total;
    }
    template <int kType>
    static inline int legacy(const uint8_t* p, const int8_t* y) {
        if constexpr (kType == GGML_Q8_0) {
            return dot_n_s8(reinterpret_cast<const int8_t*>(p + 2), y, 32);
        } else {
            int8_t w[32];
            const uint8_t* qs = p + (kType == GGML_Q4_0 ? 2 : 4);
            const int off = kType == GGML_Q4_0 ? 8 : 0;
            for (int j = 0; j < 16; ++j) {
                w[j] = (int8_t)((int)(qs[j] & 0xF) - off);
                w[j + 16] = (int8_t)((int)(qs[j] >> 4) - off);
            }
            return dot_n_s8(w, y, 32);
        }
    }
    static inline void q4k_pair(const uint8_t* q, const int8_t* y, int& i0, int& i1) {
        int8_t w0[32], w1[32];
        for (int l = 0; l < 32; ++l) { w0[l] = (int8_t)(q[l] & 0xF); w1[l] = (int8_t)(q[l] >> 4); }
        i0 = dot_n_s8(w0, y, 32);
        i1 = dot_n_s8(w1, y + 32, 32);
    }
    static inline void q6k_group(const uint8_t* ql, const uint8_t* qh, int g, const int8_t* y, int& sa, int& sbb) {
        int8_t w[32];
        const uint8_t* src = (g & 1) ? ql + 32 : ql;
        for (int l = 0; l < 32; ++l) {
            const int nib = (g < 2) ? (src[l] & 0xF) : (src[l] >> 4);
            w[l] = (int8_t)((nib | (((qh[l] >> (2 * g)) & 3) << 4)) - 32);
        }
        sa = dot_n_s8(w, y, 16);
        sbb = dot_n_s8(w + 16, y + 16, 16);
    }
};
template <int kType, int NT>
void q8_rvv_entry(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    q8_dot_blockwise<Q8IntRvv, kType, NT>(row, xs, K, out);
}
#endif

// Host-testable VLA RISC-V RVV 1.0 emulation policy (mirrors Q8IntRvv strip-mining across
// configurable VLEN in bytes: 16=VLEN128, 32=VLEN256, 64=VLEN512) for CI verification on x86/ARM.
template <size_t kVlenBytes>
struct Q8IntRvvEmulated {
    static inline int dot_n_s8(const int8_t* w, const int8_t* y, size_t n) {
        int32_t total = 0;
        size_t off = 0;
        while (off < n) {
            size_t vl = std::min(kVlenBytes, n - off);
            int32_t lane_sum = 0;
            for (size_t i = 0; i < vl; ++i) {
                int16_t prod = static_cast<int16_t>(w[off + i]) * static_cast<int16_t>(y[off + i]);
                lane_sum += static_cast<int32_t>(prod);
            }
            total += lane_sum;
            off += vl;
        }
        return total;
    }
    template <int kType>
    static inline int legacy(const uint8_t* p, const int8_t* y) {
        if constexpr (kType == GGML_Q8_0) {
            return dot_n_s8(reinterpret_cast<const int8_t*>(p + 2), y, 32);
        } else {
            int8_t w[32];
            const uint8_t* qs = p + (kType == GGML_Q4_0 ? 2 : 4);
            const int off = kType == GGML_Q4_0 ? 8 : 0;
            for (int j = 0; j < 16; ++j) {
                w[j] = (int8_t)((int)(qs[j] & 0xF) - off);
                w[j + 16] = (int8_t)((int)(qs[j] >> 4) - off);
            }
            return dot_n_s8(w, y, 32);
        }
    }
    static inline void q4k_pair(const uint8_t* q, const int8_t* y, int& i0, int& i1) {
        int8_t w0[32], w1[32];
        for (int l = 0; l < 32; ++l) { w0[l] = (int8_t)(q[l] & 0xF); w1[l] = (int8_t)(q[l] >> 4); }
        i0 = dot_n_s8(w0, y, 32);
        i1 = dot_n_s8(w1, y + 32, 32);
    }
    static inline void q6k_group(const uint8_t* ql, const uint8_t* qh, int g, const int8_t* y, int& sa, int& sbb) {
        int8_t w[32];
        const uint8_t* src = (g & 1) ? ql + 32 : ql;
        for (int l = 0; l < 32; ++l) {
            const int nib = (g < 2) ? (src[l] & 0xF) : (src[l] >> 4);
            w[l] = (int8_t)((nib | (((qh[l] >> (2 * g)) & 3) << 4)) - 32);
        }
        sa = dot_n_s8(w, y, 16);
        sbb = dot_n_s8(w + 16, y + 16, 16);
    }
};

inline bool cpu_has_avx_vnni() {
#if WG_GGUF_VNNI
#if !defined(__clang__)
    return __builtin_cpu_supports("avxvnni");
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1u);
#endif
#else
    return false;
#endif
}

// avx512f + avx512bw + avx512vl + avx512vnni, each only when the OS also saves the ZMM / opmask state
// (the compiler runtime checks XCR0 before reporting AVX-512 features).
inline bool cpu_has_avx512_vnni() {
#if WG_GGUF_AVX512
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
#else
    return false;
#endif
}

inline bool cpu_has_neon_dot() {
#if WG_GGUF_NEON_DOT
#if defined(__linux__)
    constexpr unsigned long kHwcapAsimddp = 1UL << 20;
    return (::getauxval(AT_HWCAP) & kHwcapAsimddp) != 0;
#elif defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof(v);
    return ::sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, nullptr, 0) == 0 ? (v != 0) : true;
#elif defined(_WIN32)
    // Documented Win32 SDK feature ID: PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE == 43 (Snapdragon X / 8cx).
#if defined(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)
    return ::IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
#else
    return ::IsProcessorFeaturePresent(43) != 0;
#endif
#else
    return true;
#endif
#else
    return false;
#endif
}

inline bool cpu_has_neon_i8mm() {
#if WG_GGUF_NEON_I8MM
#if defined(__linux__)
    constexpr unsigned long kHwcap2I8mm = 1UL << 13;
    return (::getauxval(AT_HWCAP2) & kHwcap2I8mm) != 0;
#elif defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof(v);
    return ::sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &sz, nullptr, 0) == 0 && v != 0;
#elif defined(_WIN32)
    // Conservative unless Windows SDK defines an explicit AdvSIMD I8MM processor feature macro
    // (avoiding unverified numeric IDs that alias SME2/SVE features).
#if defined(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE)
    return ::IsProcessorFeaturePresent(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE) != 0;
#else
    return false;
#endif
#else
    return true;
#endif
#else
    return false;
#endif
}

inline bool cpu_has_neon_fp16() {
#if WG_GGUF_NEON_FP16
#if defined(__linux__)
    constexpr unsigned long kHwcapFphp = 1UL << 9;
    constexpr unsigned long kHwcapAsimdhp = 1UL << 10;
    const unsigned long hw = ::getauxval(AT_HWCAP);
    return (hw & kHwcapFphp) != 0 && (hw & kHwcapAsimdhp) != 0;
#elif defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof(v);
    return ::sysctlbyname("hw.optional.arm.FEAT_FP16", &v, &sz, nullptr, 0) == 0 && v != 0;
#elif defined(_WIN32)
    // Conservative unless Windows SDK defines an explicit AdvSIMD FP16 feature macro
    // (note: ID 44 is PF_ARM_V83_JSCVT_INSTRUCTIONS_AVAILABLE, not FP16).
#if defined(PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE)
    return ::IsProcessorFeaturePresent(PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE) != 0;
#else
    return false;
#endif
#else
    return true;
#endif
#else
    return false;
#endif
}

inline bool cpu_has_neon_bf16() {
#if WG_GGUF_NEON_BF16
#if defined(__linux__)
    constexpr unsigned long kHwcap2Bf16 = 1UL << 14;
    return (::getauxval(AT_HWCAP2) & kHwcap2Bf16) != 0;
#elif defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof(v);
    return ::sysctlbyname("hw.optional.arm.FEAT_BF16", &v, &sz, nullptr, 0) == 0 && v != 0;
#elif defined(_WIN32)
    // Conservative unless Windows SDK defines an explicit AdvSIMD BF16 feature macro
    // (note: ID 50 is PF_ARM_SVE_PMULL128_INSTRUCTIONS_AVAILABLE, not AdvSIMD BF16).
#if defined(PF_ARM_V86_BF16_INSTRUCTIONS_AVAILABLE)
    return ::IsProcessorFeaturePresent(PF_ARM_V86_BF16_INSTRUCTIONS_AVAILABLE) != 0;
#else
    return false;
#endif
#else
    return true;
#endif
#else
    return false;
#endif
}

inline bool cpu_has_riscv_rvv() {
#if WG_GGUF_RVV
#if defined(__linux__)
    // Linux RISC-V AT_HWCAP bit ('V' - 'A') == 21 indicates RVV 1.0 vector extension.
    constexpr unsigned long kHwcapIsaV = 1UL << ('V' - 'A');
    return (::getauxval(AT_HWCAP) & kHwcapIsaV) != 0;
#else
    return true;
#endif
#else
    return false;
#endif
}

inline bool cpu_has_neon_sve2() {
#if WG_GGUF_SVE2
#if defined(__linux__)
    constexpr unsigned long kHwcap2Sve2 = 1UL << 1;
    return (::getauxval(AT_HWCAP2) & kHwcap2Sve2) != 0;
#elif defined(__APPLE__)
    return false;
#else
    return true;
#endif
#else
    return false;
#endif
}

inline bool cpu_has_neon_sme2() {
#if WG_GGUF_SME2
#if defined(__linux__)
    constexpr uint64_t kHwcap2Sme = 1ULL << 23;
    constexpr uint64_t kHwcap2Sme2 = 1ULL << 37;
    const uint64_t hw2 = static_cast<uint64_t>(::getauxval(AT_HWCAP2));
    return (hw2 & kHwcap2Sme) != 0 && (hw2 & kHwcap2Sme2) != 0;
#elif defined(__APPLE__)
    int sme = 0, sme2 = 0;
    size_t sz1 = sizeof(sme), sz2 = sizeof(sme2);
    return ::sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &sz1, nullptr, 0) == 0 && sme != 0 &&
           ::sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &sz2, nullptr, 0) == 0 && sme2 != 0;
#else
    return true;
#endif
#else
    return false;
#endif
}

// -1 = auto (best the build + CPU support); 0..7 request Scalar / AVX2 / AVX-VNNI / AVX-512 VNNI /
// NEON sdot / NEON i8mm / ARM-SVE2 / ARM-SME2, resolved down to what this build and CPU can actually execute.
inline int& q8_isa_override() {
    static int v = -1;
    return v;
}

// Which kernel families this build + CPU can run (env WARPGRID_NO_* opt out).
struct Q8IsaCaps {
    bool avx2 = false, vnni = false, avx512 = false;
    bool neon_dot = false, neon_i8mm = false, neon_sve2 = false, neon_sme2 = false;
    bool neon_fp16 = false, neon_bf16 = false;
    bool riscv_rvv = false;
};
inline Q8IsaCaps q8_isa_caps() {
    static const Q8IsaCaps caps = [] {
        Q8IsaCaps c;
        c.avx2 = WG_GGUF_AVX2 != 0;
        c.vnni = c.avx2 && cpu_has_avx_vnni() && !std::getenv("WARPGRID_NO_AVXVNNI");
        c.avx512 = c.avx2 && cpu_has_avx512_vnni() && !std::getenv("WARPGRID_NO_AVX512");
        c.neon_dot = cpu_has_neon_dot() && !std::getenv("WARPGRID_NO_NEON_DOT");
        c.neon_i8mm = cpu_has_neon_i8mm() && !std::getenv("WARPGRID_NO_I8MM");
        c.neon_sve2 = cpu_has_neon_sve2() && !std::getenv("WARPGRID_NO_SVE2");
        c.neon_sme2 = cpu_has_neon_sme2() && !std::getenv("WARPGRID_NO_SME2");
        c.neon_fp16 = cpu_has_neon_fp16() && !std::getenv("WARPGRID_NO_FP16");
        c.neon_bf16 = cpu_has_neon_bf16() && !std::getenv("WARPGRID_NO_BF16");
        c.riscv_rvv = cpu_has_riscv_rvv() && !std::getenv("WARPGRID_NO_RVV");
        return c;
    }();
    return caps;
}

inline bool gguf_neon_fp16_enabled() {
    return q8_isa_caps().neon_fp16;
}
inline bool gguf_neon_bf16_enabled() {
    return q8_isa_caps().neon_bf16;
}

// Pure resolution rule (unit-tested with synthetic caps): auto picks AVX-512 VNNI > AVX-VNNI > AVX2 >
// ARM-SME2 > ARM-SVE2 > NEON i8mm > NEON sdot > RISC-V RVV 1.0 > Scalar; an explicit request walks
// down its own family until something runnable is found.
inline Q8Isa q8_resolve_isa(int requested, const Q8IsaCaps& c) {
    if (requested < 0 || requested > (int)Q8Isa::RiscvRvv) {
        if (c.avx512) return Q8Isa::Avx512Vnni;
        if (c.vnni) return Q8Isa::Vnni;
        if (c.avx2) return Q8Isa::Avx2;
        if (c.neon_sme2) return Q8Isa::NeonSme2;
        if (c.neon_sve2) return Q8Isa::NeonSve2;
        if (c.neon_i8mm) return Q8Isa::NeonI8mm;
        if (c.neon_dot) return Q8Isa::NeonDot;
        if (c.riscv_rvv) return Q8Isa::RiscvRvv;
        return Q8Isa::Scalar;
    }
    const Q8Isa r = (Q8Isa)requested;
    if (r == Q8Isa::RiscvRvv) return c.riscv_rvv ? Q8Isa::RiscvRvv : Q8Isa::Scalar;
    if (r == Q8Isa::NeonSme2) {
        if (c.neon_sme2) return Q8Isa::NeonSme2;
        if (c.neon_sve2) return Q8Isa::NeonSve2;
        if (c.neon_i8mm) return Q8Isa::NeonI8mm;
        if (c.neon_dot) return Q8Isa::NeonDot;
        return Q8Isa::Scalar;
    }
    if (r == Q8Isa::NeonSve2) {
        if (c.neon_sve2) return Q8Isa::NeonSve2;
        if (c.neon_i8mm) return Q8Isa::NeonI8mm;
        if (c.neon_dot) return Q8Isa::NeonDot;
        return Q8Isa::Scalar;
    }
    if (r == Q8Isa::NeonI8mm) return c.neon_i8mm ? Q8Isa::NeonI8mm : (c.neon_dot ? Q8Isa::NeonDot : Q8Isa::Scalar);
    if (r == Q8Isa::NeonDot) return c.neon_dot ? Q8Isa::NeonDot : Q8Isa::Scalar;
    if (r == Q8Isa::Avx512Vnni && c.avx512) return Q8Isa::Avx512Vnni;
    if ((r == Q8Isa::Avx512Vnni || r == Q8Isa::Vnni) && c.vnni) return Q8Isa::Vnni;
    if (r != Q8Isa::Scalar && c.avx2) return Q8Isa::Avx2;
    return Q8Isa::Scalar;
}

inline Q8Isa q8_best_isa() { return q8_resolve_isa(-1, q8_isa_caps()); }

inline Q8Isa q8_active_isa() { return q8_resolve_isa(q8_isa_override(), q8_isa_caps()); }

inline const char* q8_isa_name(Q8Isa isa) {
    switch (isa) {
        case Q8Isa::Avx512Vnni: return "AVX-512 VNNI";
        case Q8Isa::Vnni: return "AVX-VNNI";
        case Q8Isa::Avx2: return "AVX2";
        case Q8Isa::NeonSme2: return "ARM-SME2";
        case Q8Isa::NeonSve2: return "ARM-SVE2";
        case Q8Isa::NeonI8mm: return "ARM-NEON-I8MM";
        case Q8Isa::NeonDot: return "ARM-NEON-SDOT";
        case Q8Isa::RiscvRvv: return "RISC-V-RVV";
        default: return "Scalar";
    }
}

// Parse --cpu-isa value ("auto", "scalar", "avx2", "vnni", "avx512", "sdot", "i8mm", "sve2", "sme2", "rvv").
// Returns -1 for "auto", or (int)Q8Isa; throws std::invalid_argument on unknown names.
inline int parse_cpu_isa(const std::string& name) {
    std::string s = name;
    for (auto& ch : s) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    if (s == "auto") return -1;
    if (s == "scalar") return (int)Q8Isa::Scalar;
    if (s == "avx2") return (int)Q8Isa::Avx2;
    if (s == "vnni" || s == "avx-vnni" || s == "avxvnni") return (int)Q8Isa::Vnni;
    if (s == "avx512" || s == "avx512-vnni" || s == "avx512vnni") return (int)Q8Isa::Avx512Vnni;
    if (s == "sdot" || s == "neon" || s == "neon-sdot") return (int)Q8Isa::NeonDot;
    if (s == "i8mm" || s == "neon-i8mm") return (int)Q8Isa::NeonI8mm;
    if (s == "sve2" || s == "arm-sve2") return (int)Q8Isa::NeonSve2;
    if (s == "sme2" || s == "arm-sme2") return (int)Q8Isa::NeonSme2;
    if (s == "rvv" || s == "riscv-rvv" || s == "rvv1") return (int)Q8Isa::RiscvRvv;
    throw std::invalid_argument("unknown --cpu-isa '" + name +
                                "' (supported: auto|scalar|avx2|vnni|avx512|sdot|i8mm|sve2|sme2|rvv)");
}

// `isa` must already be runnable (q8_dot_fn resolves it); unavailable families fall through to scalar.
template <int kType>
inline Q8DotFn q8_pick_nt(int nt, Q8Isa isa) {
#if WG_GGUF_AVX512
    if (isa == Q8Isa::Avx512Vnni) {
        switch (nt) {
            case 1: return &q8_avx512_entry<kType, 1>;
            case 2: return &q8_avx512_entry<kType, 2>;
            case 3: return &q8_avx512_entry<kType, 3>;
            default: return &q8_avx512_entry<kType, 4>;
        }
    }
#endif
#if WG_GGUF_VNNI
    if (isa == Q8Isa::Vnni) {
        switch (nt) {
            case 1: return &q8_vnni_entry<kType, 1>;
            case 2: return &q8_vnni_entry<kType, 2>;
            case 3: return &q8_vnni_entry<kType, 3>;
            default: return &q8_vnni_entry<kType, 4>;
        }
    }
#endif
#if WG_GGUF_AVX2
    if (isa == Q8Isa::Avx2) {
        switch (nt) {
            case 1: return &q8_avx2_entry<kType, 1>;
            case 2: return &q8_avx2_entry<kType, 2>;
            case 3: return &q8_avx2_entry<kType, 3>;
            default: return &q8_avx2_entry<kType, 4>;
        }
    }
#endif
#if WG_GGUF_SVE2
    if constexpr (q8_blockwise_type<kType>()) {
        if (isa == Q8Isa::NeonSve2 || isa == Q8Isa::NeonSme2) {
            switch (nt) {
                case 1: return &q8_sve2_entry<kType, 1>;
                case 2: return &q8_sve2_entry<kType, 2>;
                case 3: return &q8_sve2_entry<kType, 3>;
                default: return &q8_sve2_entry<kType, 4>;
            }
        }
    }
#endif
#if WG_GGUF_NEON_DOT
    if constexpr (q8_blockwise_type<kType>()) {
        if (isa == Q8Isa::NeonDot || isa == Q8Isa::NeonI8mm || isa == Q8Isa::NeonSve2 || isa == Q8Isa::NeonSme2) {
            switch (nt) {
                case 1: return &q8_neon_entry<kType, 1>;
                case 2: return &q8_neon_entry<kType, 2>;
                case 3: return &q8_neon_entry<kType, 3>;
                default: return &q8_neon_entry<kType, 4>;
            }
        }
    }
#endif
#if WG_GGUF_RVV
    if constexpr (q8_blockwise_type<kType>()) {
        if (isa == Q8Isa::RiscvRvv) {
            switch (nt) {
                case 1: return &q8_rvv_entry<kType, 1>;
                case 2: return &q8_rvv_entry<kType, 2>;
                case 3: return &q8_rvv_entry<kType, 3>;
                default: return &q8_rvv_entry<kType, 4>;
            }
        }
    }
#endif
    (void)isa;
    switch (nt) {
        case 1: return &q8_scalar_entry<kType, 1>;
        case 2: return &q8_scalar_entry<kType, 2>;
        case 3: return &q8_scalar_entry<kType, 3>;
        default: return &q8_scalar_entry<kType, 4>;
    }
}

constexpr int kQ8MaxTile = 4;

// Kernel for weight type `type` and a tile of nt (1..4) tokens; nullptr when the type has no integer path.
inline Q8DotFn q8_dot_fn(uint32_t type, int nt, Q8Isa isa) {
    isa = q8_resolve_isa((int)isa, q8_isa_caps()); // never hand out a kernel this CPU cannot execute
    switch (type) {
        case GGML_Q4_0: return q8_pick_nt<GGML_Q4_0>(nt, isa);
        case GGML_Q4_1: return q8_pick_nt<GGML_Q4_1>(nt, isa);
        case GGML_Q5_0: return q8_pick_nt<GGML_Q5_0>(nt, isa);
        case GGML_Q5_1: return q8_pick_nt<GGML_Q5_1>(nt, isa);
        case GGML_Q8_0: return q8_pick_nt<GGML_Q8_0>(nt, isa);
        case GGML_Q4_K: return q8_pick_nt<GGML_Q4_K>(nt, isa);
        case GGML_Q5_K: return q8_pick_nt<GGML_Q5_K>(nt, isa);
        case GGML_Q6_K: return q8_pick_nt<GGML_Q6_K>(nt, isa);
        default: return nullptr;
    }
}
inline Q8DotFn q8_dot_fn(uint32_t type, int nt) { return q8_dot_fn(type, nt, q8_active_isa()); }

// ---------------------------------------------------------------------------
// Packed prefill GEMM: 4 weight rows x 8 tokens (one Q8ActPacked panel) per call, out[r * 8 + t].
//
// Each weight row is decoded ONCE per 8 tokens into unsigned bytes u (w = u - zero point, or |w| with the
// sign trick for Q8_0 on AVX2). For every 32-element block the 8 tile rows of the panel are loaded once and
// shared by the 4 weight rows; group k of row r is a 4-byte broadcast (a pure load) dotted against tile row
// k with vpdpbusd (AVX-VNNI / AVX-512 VNNI) or vpmaddubsw + vpmaddwd (AVX2), accumulating the EXACT int32
// block dot of all 8 tokens in one register. Zero points come off as (sum(y) << shift) from the packed
// per-half sums; Q6_K keeps its two 16-element halves apart and applies sc[2j], sc[2j + 1] in int32. Then
// ONE fma per (row, block) updates 8 tokens: acc[r] += (scale_r * d_t) * float(isum_t), and min / offset
// terms likewise: mins[r] += m_r * s_t. 8 accumulators total (4 acc + 4 mins).
//
// This is the exact op sequence of q8_dot_scalar (same int32 block sums, same fp32 products, one rounding
// per fma, blocks in order), so every output is BIT-IDENTICAL to q8_dot_scalar on every ISA, for every
// token of the panel and every row of the tile (tested). Non-finite activation blocks (q = 0, s = 0,
// d = NaN) give scale * NaN = NaN (even for scale 0), which every following fma keeps: NaN propagates.
// No saturation: u <= 63 (Q6_K) or |w| <= 128 (Q8_0 sign trick) against |y| <= 127 keeps vpmaddubsw pairs
// <= 32512; the Q8_0 xor-0x80 form (u <= 255) runs only on vpdpbusd, which never saturates.
// ---------------------------------------------------------------------------
using Q8GemmFn = void (*)(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out);

template <int kType>
inline constexpr size_t q8_gemm_group_bytes() {
    return kType == GGML_Q4_K ? kQ4_KBytes : kType == GGML_Q5_K ? kQ5_KBytes : kType == GGML_Q6_K ? kQ6_KBytes
         : kType == GGML_Q4_0 ? kQ4_0Bytes : kType == GGML_Q4_1 ? kQ4_1Bytes : kType == GGML_Q5_0 ? kQ5_0Bytes
         : kType == GGML_Q5_1 ? kQ5_1Bytes : kQ8_0Bytes;
}

#if WG_GGUF_AVX2
struct Q8GemmAvx2 {
    static constexpr bool kSat16 = true; // vpmaddubsw saturates int16 pairs
    static inline __m256i dota(__m256i acc, __m256i u, __m256i s) {
        return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
    }
};
#if WG_GGUF_VNNI
struct Q8GemmVnni {
    static constexpr bool kSat16 = false;
    __attribute__((target("avx2,fma,avxvnni"))) static inline __m256i dota(__m256i acc, __m256i u, __m256i s) {
        return _mm256_dpbusd_avx_epi32(acc, u, s);
    }
};
#endif
#if WG_GGUF_AVX512
// EVEX ymm vpdpbusd: same exact lanes as Q8GemmVnni, with 32 vector registers (no spills).
struct Q8GemmAvx512 {
    static constexpr bool kSat16 = false;
    __attribute__((target(WG_AVX512_TARGET))) static inline __m256i dota(__m256i acc, __m256i u, __m256i s) {
        return _mm256_dpbusd_epi32(acc, u, s);
    }
};
#endif

// Decode one group of one weight row (a 256-element super-block for K-quants, one 32-element block for the
// legacy formats) into unsigned bytes wb[32 * j + e] and per-block fp32 factors, with q8_dot_scalar's
// exact fp32 expressions: scl[j] = d * sc_j (K-quants) / d (Q6_K, legacy), mnc[j] = dmin * m_j / m.
template <int kType, bool kSignTrick>
inline void q8_gemm_decode(const uint8_t* p, uint8_t* wb, float* scl, float* mnc, int32_t* sc6) {
    if constexpr (kType == GGML_Q4_K || kType == GGML_Q5_K) {
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        constexpr bool kQ5 = kType == GGML_Q5_K;
        const float d = f16_scale(p), dmin = f16_scale(p + 2);
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            get_scale_min_k4(j, p + 4, sc, m);
            scl[j] = d * (float)sc;
            mnc[j] = dmin * (float)m;
        }
        const uint8_t* q = kQ5 ? p + 48 : p + 16;
        __m256i hb = _mm256_setzero_si256();
        if constexpr (kQ5) hb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        for (int j = 0; j < 4; ++j) {
            const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32 * j));
            __m256i w0 = _mm256_and_si256(q32, m4), w1 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m4);
            if constexpr (kQ5) {
                const __m256i b0 = _mm256_set1_epi8((char)(1u << (2 * j))), b1 = _mm256_set1_epi8((char)(2u << (2 * j)));
                const __m256i x10 = _mm256_set1_epi8(0x10);
                w0 = _mm256_or_si256(w0, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, b0), b0), x10));
                w1 = _mm256_or_si256(w1, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, b1), b1), x10));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(wb + 64 * j), w0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(wb + 64 * j + 32), w1);
        }
    } else if constexpr (kType == GGML_Q6_K) {
        const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(3);
        const float d = f16_scale(p + 208);
        for (int j = 0; j < 8; ++j) scl[j] = d;
        for (int i = 0; i < 16; ++i) sc6[i] = (int8_t)p[192 + i];
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        for (int half = 0; half < 2; ++half, ql += 64, qh += 32) { // unsigned 6-bit u = w + 32
            const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            __m256i* dst = reinterpret_cast<__m256i*>(wb + 128 * half);
            _mm256_store_si256(dst + 0, _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(h, m3), 4)));
            _mm256_store_si256(dst + 1, _mm256_or_si256(_mm256_and_si256(l1, m4),
                                                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m3), 4)));
            _mm256_store_si256(dst + 2, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4),
                                                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m3), 4)));
            _mm256_store_si256(dst + 3, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                                                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m3), 4)));
        }
    } else {
        scl[0] = f16_scale(p);
        if constexpr (kType == GGML_Q4_1 || kType == GGML_Q5_1) mnc[0] = f16_scale(p + 2);
        __m256i u;
        if constexpr (kType == GGML_Q4_0) u = unpack_nibbles32(p + 2);
        else if constexpr (kType == GGML_Q4_1) u = unpack_nibbles32(p + 4);
        else if constexpr (kType == GGML_Q5_0) u = _mm256_or_si256(unpack_nibbles32(p + 6), qh_bits_to_0x10(p + 2));
        else if constexpr (kType == GGML_Q5_1) u = _mm256_or_si256(unpack_nibbles32(p + 8), qh_bits_to_0x10(p + 4));
        else {
            u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2)); // signed w
            if constexpr (!kSignTrick) u = _mm256_xor_si256(u, _mm256_set1_epi8((char)0x80)); // u = w + 128
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(wb), u);
    }
    (void)scl;
    (void)mnc;
    (void)sc6;
}

template <class P, int kType>
inline void q8_gemm_4x8_kernel(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out) {
    constexpr bool kQK = kType == GGML_Q4_K || kType == GGML_Q5_K;
    constexpr bool kQ6 = kType == GGML_Q6_K;
    constexpr int G = (kQK || kQ6) ? 8 : 1; // 32-element blocks per decoded group
    constexpr size_t kGB = q8_gemm_group_bytes<kType>();
    constexpr bool kMin = kQK || kType == GGML_Q4_1 || kType == GGML_Q5_1;
    constexpr bool kSignTrick = kType == GGML_Q8_0 && P::kSat16;
    // w = u - 2^kZ: isum = dot(u, y) - (sum(y) << kZ)
    constexpr int kZ = kType == GGML_Q4_0 ? 3 : kType == GGML_Q5_0 ? 4 : (kType == GGML_Q8_0 && !kSignTrick) ? 7 : 0;
    alignas(32) uint8_t wb[4][G * 32];
    float scl[4][G], mnc[4][G];
    int32_t sc6[4][16];
    __m256 acc[4], mins[4];
    for (int r = 0; r < 4; ++r) { acc[r] = _mm256_setzero_ps(); mins[r] = _mm256_setzero_ps(); }
    const int64_t ngroups = K / (32 * G);
    for (int64_t g = 0; g < ngroups; ++g) {
        for (int r = 0; r < 4; ++r) {
            const uint8_t* p = rows[r] + (size_t)g * kGB;
            if constexpr (G > 1) {
                if (g + 1 < ngroups) {
                    for (size_t o = 0; o < kGB; o += 64) _mm_prefetch(reinterpret_cast<const char*>(p + kGB + o), _MM_HINT_T0);
                }
            }
            q8_gemm_decode<kType, kSignTrick>(p, wb[r], scl[r], mnc[r], sc6[r]);
        }
        for (int j = 0; j < G; ++j) {
            const int64_t b = g * G + j;
            const int8_t* aq = x.q + b * 256;
            __m256i lo[4], hi[4]; // hi: Q6_K elements 16..31 only
            for (int r = 0; r < 4; ++r) { lo[r] = _mm256_setzero_si256(); hi[r] = _mm256_setzero_si256(); }
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(aq + 32 * k));
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r) {
                    int32_t w4;
                    std::memcpy(&w4, &wb[r][32 * j + 4 * k], 4);
                    const __m256i w = _mm256_set1_epi32(w4);
                    __m256i& dst = (kQ6 && k >= 4) ? hi[r] : lo[r];
                    if constexpr (kSignTrick) dst = P::dota(dst, _mm256_sign_epi8(w, w), _mm256_sign_epi8(a, w));
                    else dst = P::dota(dst, w, a);
                }
            }
            const __m256 dv = _mm256_load_ps(x.d + b * 8);
            __m256i zlo = _mm256_setzero_si256(), zhi = _mm256_setzero_si256();
            if constexpr (kQ6 || kZ > 0) {
                const __m256i ylo = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.ys + b * 16));
                const __m256i yhi = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.ys + b * 16 + 8));
                if constexpr (kQ6) {
                    zlo = _mm256_slli_epi32(ylo, 5);
                    zhi = _mm256_slli_epi32(yhi, 5);
                } else {
                    zlo = _mm256_slli_epi32(_mm256_add_epi32(ylo, yhi), kZ);
                }
            }
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r) {
                __m256i is = lo[r];
                if constexpr (kQ6) {
                    is = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(lo[r], zlo), _mm256_set1_epi32(sc6[r][2 * j])),
                                          _mm256_mullo_epi32(_mm256_sub_epi32(hi[r], zhi), _mm256_set1_epi32(sc6[r][2 * j + 1])));
                } else if constexpr (kZ > 0) {
                    is = _mm256_sub_epi32(lo[r], zlo);
                }
                acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(scl[r][j]), dv), _mm256_cvtepi32_ps(is), acc[r]);
                if constexpr (kMin) mins[r] = _mm256_fmadd_ps(_mm256_set1_ps(mnc[r][j]), _mm256_load_ps(x.s + b * 8), mins[r]);
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        // Same final op as q8_dot_scalar: K-quants acc - mins, Q6_K acc, legacy acc + mins (mins = +0 if none).
        const __m256 res = kQK ? _mm256_sub_ps(acc[r], mins[r]) : kQ6 ? acc[r] : _mm256_add_ps(acc[r], mins[r]);
        _mm256_storeu_ps(out + 8 * r, res);
    }
}

template <int kType>
__attribute__((flatten)) void q8_gemm_avx2_entry(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out) {
    q8_gemm_4x8_kernel<Q8GemmAvx2, kType>(rows, x, K, out);
}
#if WG_GGUF_VNNI
template <int kType>
__attribute__((target("avx2,fma,avxvnni"), flatten)) void q8_gemm_vnni_entry(const uint8_t* const* rows, const Q8Panel& x,
                                                                             int64_t K, float* out) {
    q8_gemm_4x8_kernel<Q8GemmVnni, kType>(rows, x, K, out);
}
#endif
#if WG_GGUF_AVX512
// Only ever reached through q8_gemm_4x8_fn() after q8_resolve_isa() confirmed avx512f/bw/vl/vnni (CPU + OS).
template <int kType>
__attribute__((target(WG_AVX512_TARGET), flatten)) void q8_gemm_avx512_entry(const uint8_t* const* rows, const Q8Panel& x,
                                                                             int64_t K, float* out) {
    q8_gemm_4x8_kernel<Q8GemmAvx512, kType>(rows, x, K, out);
}
#endif

template <int kType>
inline Q8GemmFn q8_gemm_pick(Q8Isa isa) {
#if WG_GGUF_AVX512
    if (isa == Q8Isa::Avx512Vnni) return &q8_gemm_avx512_entry<kType>;
#endif
#if WG_GGUF_VNNI
    if (isa == Q8Isa::Vnni) return &q8_gemm_vnni_entry<kType>;
#endif
    if (isa == Q8Isa::Avx2) return &q8_gemm_avx2_entry<kType>;
    return nullptr;
}
#endif // WG_GGUF_AVX2

// ---------------------------------------------------------------------------
// ARM64 Packed 4x8 Prefill GEMM: NEON sdot (vdotq_s32) and ARMv8.6 i8mm (vmmlaq_s32, 2x8x2).
// Unlike x86 vpdpbusd (unsigned x signed), ARM sdot/smmla are signed x signed -> int32, so EVERY
// GGML integer quant format decodes directly to signed int8_t with ZERO zero-point subtraction:
//   Q4_0 [-8..7], Q4_1 [0..15], Q5_0 [-16..15], Q5_1 [0..31], Q8_0 [-128..127],
//   Q4_K [0..15], Q5_K [0..31], Q6_K [-32..31].
// Bit-identical to q8_dot_scalar across all 8 formats and all 8 tokens.
// Compiled on aarch64 or under WG_GGUF_NEON_EMULATE (host unit tests).
// ---------------------------------------------------------------------------
#if WG_GGUF_NEON_DOT || WG_GGUF_NEON_I8MM || WG_GGUF_SVE2 || WG_GGUF_SME2 || defined(WG_GGUF_NEON_EMULATE)
template <int kType>
inline void q8_gemm_decode_signed(const uint8_t* p, int8_t* wb, float* scl, float* mnc, int32_t* sc6) {
    if constexpr (kType == GGML_Q4_K || kType == GGML_Q5_K) {
        constexpr bool kQ5 = kType == GGML_Q5_K;
        const float d = f16_scale(p), dmin = f16_scale(p + 2);
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            get_scale_min_k4(j, p + 4, sc, m);
            scl[j] = d * (float)sc;
            mnc[j] = dmin * (float)m;
        }
        const uint8_t* qh = kQ5 ? p + 16 : nullptr;
        const uint8_t* ql = kQ5 ? p + 48 : p + 16;
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
                uint8_t q0 = ql[32 * j + l] & 0x0Fu;
                uint8_t q1 = ql[32 * j + l] >> 4;
                if constexpr (kQ5) {
                    if (qh[l] & (1u << (2 * j))) q0 |= 0x10u;
                    if (qh[l] & (2u << (2 * j))) q1 |= 0x10u;
                }
                wb[64 * j + l] = (int8_t)q0;
                wb[64 * j + 32 + l] = (int8_t)q1;
            }
        }
    } else if constexpr (kType == GGML_Q6_K) {
        const float d = f16_scale(p + 208);
        for (int j = 0; j < 8; ++j) scl[j] = d;
        for (int i = 0; i < 16; ++i) sc6[i] = (int8_t)p[192 + i];
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        for (int half = 0; half < 2; ++half, ql += 64, qh += 32) {
            int8_t* dst = wb + 128 * half;
            for (int l = 0; l < 32; ++l) {
                dst[l + 0]  = (int8_t)((int)((ql[l] & 0xFu) | ((qh[l] & 3u) << 4)) - 32);
                dst[l + 32] = (int8_t)((int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                dst[l + 64] = (int8_t)((int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32);
                dst[l + 96] = (int8_t)((int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32);
            }
        }
    } else {
        scl[0] = f16_scale(p);
        if constexpr (kType == GGML_Q4_1 || kType == GGML_Q5_1) mnc[0] = f16_scale(p + 2);
        if constexpr (kType == GGML_Q8_0) {
            std::memcpy(wb, p + 2, 32);
        } else if constexpr (kType == GGML_Q4_0 || kType == GGML_Q4_1) {
            const uint8_t* qs = p + (kType == GGML_Q4_0 ? 2 : 4);
            const int off = (kType == GGML_Q4_0) ? 8 : 0;
            for (int l = 0; l < 16; ++l) {
                wb[l]      = (int8_t)((int)(qs[l] & 0xFu) - off);
                wb[l + 16] = (int8_t)((int)(qs[l] >> 4) - off);
            }
        } else {
            const uint8_t* qhp = p + (kType == GGML_Q5_0 ? 2 : 4);
            const uint8_t* qs = p + (kType == GGML_Q5_0 ? 6 : 8);
            const int off = (kType == GGML_Q5_0) ? 16 : 0;
            uint32_t qh = 0;
            std::memcpy(&qh, qhp, 4);
            for (int l = 0; l < 16; ++l) {
                int a = (int)(qs[l] & 0xFu) | (int)(((qh >> l) & 1u) << 4);
                int c = (int)(qs[l] >> 4)   | (int)(((qh >> (l + 16)) & 1u) << 4);
                wb[l]      = (int8_t)(a - off);
                wb[l + 16] = (int8_t)(c - off);
            }
        }
    }
    (void)scl;
    (void)mnc;
    (void)sc6;
}
#endif // WG_GGUF_NEON_DOT || WG_GGUF_NEON_I8MM || WG_GGUF_SVE2 || WG_GGUF_SME2 || WG_GGUF_NEON_EMULATE

#if WG_GGUF_NEON_DOT || WG_GGUF_NEON_I8MM || defined(WG_GGUF_NEON_EMULATE)
template <bool kUseI8mm, int kType>
inline void q8_gemm_4x8_neon_kernel(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out) {
    constexpr bool kQK = kType == GGML_Q4_K || kType == GGML_Q5_K;
    constexpr bool kQ6 = kType == GGML_Q6_K;
    constexpr int G = (kQK || kQ6) ? 8 : 1;
    constexpr size_t kGB = q8_gemm_group_bytes<kType>();
    constexpr bool kMin = kQK || kType == GGML_Q4_1 || kType == GGML_Q5_1;
    alignas(16) int8_t wb[4][G * 32];
    float scl[4][G], mnc[4][G];
    int32_t sc6[4][16];
    float acc[4][8] = {};
    float mins[4][8] = {};
    const int64_t ngroups = K / (32 * G);
    for (int64_t g = 0; g < ngroups; ++g) {
        for (int r = 0; r < 4; ++r) {
            q8_gemm_decode_signed<kType>(rows[r] + (size_t)g * kGB, wb[r], scl[r], mnc[r], sc6[r]);
        }
        for (int j = 0; j < G; ++j) {
            const int64_t b = g * G + j;
            const int8_t* aq = x.q + b * 256;
            int32_t lo[4][8] = {};
            int32_t hi[4][8] = {};
#if WG_GGUF_NEON_I8MM || defined(WG_GGUF_NEON_EMULATE)
            if constexpr (kUseI8mm) {
                for (int rp = 0; rp < 2; ++rp) {
                    const int r0 = 2 * rp, r1 = 2 * rp + 1;
                    int32x4_t acc_lo[4], acc_hi[4];
                    for (int tp = 0; tp < 4; ++tp) {
                        acc_lo[tp] = vdupq_n_s32(0);
                        acc_hi[tp] = vdupq_n_s32(0);
                    }
                    for (int k2 = 0; k2 < 4; ++k2) {
                        alignas(16) int8_t wmat[16];
                        std::memcpy(wmat,     &wb[r0][32 * j + 8 * k2], 8);
                        std::memcpy(wmat + 8, &wb[r1][32 * j + 8 * k2], 8);
                        const int8x16_t W = vld1q_s8(wmat);
                        const int8_t* a0 = aq + 32 * (2 * k2);
                        const int8_t* a1 = aq + 32 * (2 * k2 + 1);
                        for (int tp = 0; tp < 4; ++tp) {
                            const int t0 = 2 * tp, t1 = 2 * tp + 1;
                            alignas(16) int8_t amat[16];
                            std::memcpy(amat + 0,  a0 + 4 * t0, 4);
                            std::memcpy(amat + 4,  a1 + 4 * t0, 4);
                            std::memcpy(amat + 8,  a0 + 4 * t1, 4);
                            std::memcpy(amat + 12, a1 + 4 * t1, 4);
                            const int8x16_t A = vld1q_s8(amat);
                            int32x4_t& dst = (kQ6 && k2 >= 2) ? acc_hi[tp] : acc_lo[tp];
                            dst = vmmlaq_s32(dst, W, A);
                        }
                    }
                    for (int tp = 0; tp < 4; ++tp) {
                        int32_t tmp[4];
                        vst1q_s32(tmp, acc_lo[tp]);
                        lo[r0][2 * tp] = tmp[0]; lo[r0][2 * tp + 1] = tmp[1];
                        lo[r1][2 * tp] = tmp[2]; lo[r1][2 * tp + 1] = tmp[3];
                        if constexpr (kQ6) {
                            vst1q_s32(tmp, acc_hi[tp]);
                            hi[r0][2 * tp] = tmp[0]; hi[r0][2 * tp + 1] = tmp[1];
                            hi[r1][2 * tp] = tmp[2]; hi[r1][2 * tp + 1] = tmp[3];
                        }
                    }
                }
            } else
#endif
            {
                int32x4_t vlo0[4], vlo1[4], vhi0[4], vhi1[4];
                for (int r = 0; r < 4; ++r) {
                    vlo0[r] = vdupq_n_s32(0); vlo1[r] = vdupq_n_s32(0);
                    vhi0[r] = vdupq_n_s32(0); vhi1[r] = vdupq_n_s32(0);
                }
                for (int k = 0; k < 8; ++k) {
                    const int8x16_t a0 = vld1q_s8(aq + 32 * k);
                    const int8x16_t a1 = vld1q_s8(aq + 32 * k + 16);
                    for (int r = 0; r < 4; ++r) {
                        int32_t w4 = 0;
                        std::memcpy(&w4, &wb[r][32 * j + 4 * k], 4);
                        const int8x16_t w = vreinterpretq_s8_s32(vdupq_n_s32(w4));
                        if constexpr (kQ6) {
                            if (k < 4) { vlo0[r] = vdotq_s32(vlo0[r], w, a0); vlo1[r] = vdotq_s32(vlo1[r], w, a1); }
                            else       { vhi0[r] = vdotq_s32(vhi0[r], w, a0); vhi1[r] = vdotq_s32(vhi1[r], w, a1); }
                        } else {
                            vlo0[r] = vdotq_s32(vlo0[r], w, a0);
                            vlo1[r] = vdotq_s32(vlo1[r], w, a1);
                        }
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    vst1q_s32(lo[r],     vlo0[r]);
                    vst1q_s32(lo[r] + 4, vlo1[r]);
                    if constexpr (kQ6) {
                        vst1q_s32(hi[r],     vhi0[r]);
                        vst1q_s32(hi[r] + 4, vhi1[r]);
                    }
                }
            }
            const float* dv = x.d + b * 8;
            const float* sv = x.s + b * 8;
            for (int r = 0; r < 4; ++r) {
                for (int t = 0; t < 8; ++t) {
                    int32_t is = lo[r][t];
                    if constexpr (kQ6) {
                        is = lo[r][t] * sc6[r][2 * j] + hi[r][t] * sc6[r][2 * j + 1];
                    }
                    acc[r][t] = q8_fmac(scl[r][j] * dv[t], (float)is, acc[r][t]);
                    if constexpr (kMin) mins[r][t] = q8_fmac(mnc[r][j], sv[t], mins[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < 8; ++t) {
            out[8 * r + t] = kQK ? (acc[r][t] - mins[r][t]) : kQ6 ? acc[r][t] : (acc[r][t] + mins[r][t]);
        }
    }
}
#endif // WG_GGUF_NEON_DOT || WG_GGUF_NEON_I8MM || WG_GGUF_NEON_EMULATE

#if WG_GGUF_NEON_DOT
template <int kType>
void q8_gemm_neon_dot_entry(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out) {
    q8_gemm_4x8_neon_kernel<false, kType>(rows, x, K, out);
}
#endif
#if WG_GGUF_NEON_I8MM
template <int kType>
void q8_gemm_neon_i8mm_entry(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out) {
    q8_gemm_4x8_neon_kernel<true, kType>(rows, x, K, out);
}
#endif
#if WG_GGUF_SVE2
template <int kType>
void q8_gemm_4x8_sve2_kernel(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out) {
    constexpr bool kQK = kType == GGML_Q4_K || kType == GGML_Q5_K;
    constexpr bool kQ6 = kType == GGML_Q6_K;
    constexpr int G = (kQK || kQ6) ? 8 : 1;
    constexpr size_t kGB = q8_gemm_group_bytes<kType>();
    constexpr bool kMin = kQK || kType == GGML_Q4_1 || kType == GGML_Q5_1;
    alignas(16) int8_t wb[4][G * 32];
    float scl[4][G], mnc[4][G];
    int32_t sc6[4][16];
    float acc[4][8] = {};
    float mins[4][8] = {};
    const int64_t ngroups = K / (32 * G);
    const svbool_t pg16 = svwhilelt_b8((uint64_t)0, (uint64_t)16);
    const svbool_t pg32 = svwhilelt_b8((uint64_t)0, (uint64_t)32);
    const svbool_t p4 = svwhilelt_b32((uint64_t)0, (uint64_t)4);
    const svbool_t p8 = svwhilelt_b32((uint64_t)0, (uint64_t)8);
    const bool wide256 = svcntb() >= 32;
    for (int64_t g = 0; g < ngroups; ++g) {
        for (int r = 0; r < 4; ++r) {
            q8_gemm_decode_signed<kType>(rows[r] + (size_t)g * kGB, wb[r], scl[r], mnc[r], sc6[r]);
        }
        for (int j = 0; j < G; ++j) {
            const int64_t b = g * G + j;
            const int8_t* aq = x.q + b * 256;
            int32_t lo[4][8] = {};
            int32_t hi[4][8] = {};
            if (wide256) {
                svint32_t vlo0 = svdup_s32(0), vlo1 = svdup_s32(0), vlo2 = svdup_s32(0), vlo3 = svdup_s32(0);
                svint32_t vhi0 = svdup_s32(0), vhi1 = svdup_s32(0), vhi2 = svdup_s32(0), vhi3 = svdup_s32(0);
                for (int k = 0; k < 8; ++k) {
                    const svint8_t av = svld1_s8(pg32, aq + 32 * k);
                    int32_t w4_0 = 0, w4_1 = 0, w4_2 = 0, w4_3 = 0;
                    std::memcpy(&w4_0, &wb[0][32 * j + 4 * k], 4);
                    std::memcpy(&w4_1, &wb[1][32 * j + 4 * k], 4);
                    std::memcpy(&w4_2, &wb[2][32 * j + 4 * k], 4);
                    std::memcpy(&w4_3, &wb[3][32 * j + 4 * k], 4);
                    const svint8_t wv0 = svreinterpret_s8_s32(svdup_s32(w4_0));
                    const svint8_t wv1 = svreinterpret_s8_s32(svdup_s32(w4_1));
                    const svint8_t wv2 = svreinterpret_s8_s32(svdup_s32(w4_2));
                    const svint8_t wv3 = svreinterpret_s8_s32(svdup_s32(w4_3));
                    if constexpr (kQ6) {
                        if (k < 4) {
                            vlo0 = svdot_s32(vlo0, wv0, av); vlo1 = svdot_s32(vlo1, wv1, av);
                            vlo2 = svdot_s32(vlo2, wv2, av); vlo3 = svdot_s32(vlo3, wv3, av);
                        } else {
                            vhi0 = svdot_s32(vhi0, wv0, av); vhi1 = svdot_s32(vhi1, wv1, av);
                            vhi2 = svdot_s32(vhi2, wv2, av); vhi3 = svdot_s32(vhi3, wv3, av);
                        }
                    } else {
                        vlo0 = svdot_s32(vlo0, wv0, av); vlo1 = svdot_s32(vlo1, wv1, av);
                        vlo2 = svdot_s32(vlo2, wv2, av); vlo3 = svdot_s32(vlo3, wv3, av);
                    }
                }
                svst1_s32(p8, lo[0], vlo0); svst1_s32(p8, lo[1], vlo1);
                svst1_s32(p8, lo[2], vlo2); svst1_s32(p8, lo[3], vlo3);
                if constexpr (kQ6) {
                    svst1_s32(p8, hi[0], vhi0); svst1_s32(p8, hi[1], vhi1);
                    svst1_s32(p8, hi[2], vhi2); svst1_s32(p8, hi[3], vhi3);
                }
            } else {
                for (int r = 0; r < 4; ++r) {
                    svint32_t vlo0 = svdup_s32(0), vlo1 = svdup_s32(0);
                    svint32_t vhi0 = svdup_s32(0), vhi1 = svdup_s32(0);
                    for (int k = 0; k < 8; ++k) {
                        const svint8_t a0 = svld1_s8(pg16, aq + 32 * k);
                        const svint8_t a1 = svld1_s8(pg16, aq + 32 * k + 16);
                        int32_t w4 = 0;
                        std::memcpy(&w4, &wb[r][32 * j + 4 * k], 4);
                        const svint8_t wv = svreinterpret_s8_s32(svdup_s32(w4));
                        if constexpr (kQ6) {
                            if (k < 4) { vlo0 = svdot_s32(vlo0, wv, a0); vlo1 = svdot_s32(vlo1, wv, a1); }
                            else       { vhi0 = svdot_s32(vhi0, wv, a0); vhi1 = svdot_s32(vhi1, wv, a1); }
                        } else {
                            vlo0 = svdot_s32(vlo0, wv, a0);
                            vlo1 = svdot_s32(vlo1, wv, a1);
                        }
                    }
                    svst1_s32(p4, lo[r],     vlo0);
                    svst1_s32(p4, lo[r] + 4, vlo1);
                    if constexpr (kQ6) {
                        svst1_s32(p4, hi[r],     vhi0);
                        svst1_s32(p4, hi[r] + 4, vhi1);
                    }
                }
            }
            const float* dv = x.d + b * 8;
            const float* sv = x.s + b * 8;
            for (int r = 0; r < 4; ++r) {
                for (int t = 0; t < 8; ++t) {
                    int32_t is = lo[r][t];
                    if constexpr (kQ6) is = lo[r][t] * sc6[r][2 * j] + hi[r][t] * sc6[r][2 * j + 1];
                    acc[r][t] = q8_fmac(scl[r][j] * dv[t], (float)is, acc[r][t]);
                    if constexpr (kMin) mins[r][t] = q8_fmac(mnc[r][j], sv[t], mins[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < 8; ++t) {
            out[8 * r + t] = kQK ? (acc[r][t] - mins[r][t]) : kQ6 ? acc[r][t] : (acc[r][t] + mins[r][t]);
        }
    }
}
template <int kType>
void q8_gemm_neon_sve2_entry(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out) {
    q8_gemm_4x8_sve2_kernel<kType>(rows, x, K, out);
}
#endif
#if WG_GGUF_SME2
template <int kType>
void q8_gemm_neon_sme2_entry(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out) {
    // Runtime-guarded SME2 entry: dispatches to the highest compiled bit-exact tile kernel safely (no SIGILL).
#if WG_GGUF_SVE2
    q8_gemm_4x8_sve2_kernel<kType>(rows, x, K, out);
#elif WG_GGUF_NEON_I8MM
    q8_gemm_4x8_neon_kernel<true, kType>(rows, x, K, out);
#elif WG_GGUF_NEON_DOT
    q8_gemm_4x8_neon_kernel<false, kType>(rows, x, K, out);
#else
    (void)rows; (void)x; (void)K; (void)out;
#endif
}
#endif
#if WG_GGUF_NEON_DOT || WG_GGUF_NEON_I8MM || WG_GGUF_SVE2 || WG_GGUF_SME2
template <int kType>
inline Q8GemmFn q8_gemm_pick_neon(Q8Isa isa) {
#if WG_GGUF_SME2
    if (isa == Q8Isa::NeonSme2) return &q8_gemm_neon_sme2_entry<kType>;
#endif
#if WG_GGUF_SVE2
    if (isa == Q8Isa::NeonSve2 || isa == Q8Isa::NeonSme2) return &q8_gemm_neon_sve2_entry<kType>;
#endif
#if WG_GGUF_NEON_I8MM
    if (isa == Q8Isa::NeonI8mm || isa == Q8Isa::NeonSve2 || isa == Q8Isa::NeonSme2) return &q8_gemm_neon_i8mm_entry<kType>;
#endif
#if WG_GGUF_NEON_DOT
    if (isa == Q8Isa::NeonDot || isa == Q8Isa::NeonI8mm || isa == Q8Isa::NeonSve2 || isa == Q8Isa::NeonSme2)
        return &q8_gemm_neon_dot_entry<kType>;
#endif
#if WG_GGUF_RVV
    if constexpr (q8_blockwise_type<kType>()) {
        if (isa == Q8Isa::RiscvRvv) {
            switch (nt) {
                case 1: return &q8_rvv_entry<kType, 1>;
                case 2: return &q8_rvv_entry<kType, 2>;
                case 3: return &q8_rvv_entry<kType, 3>;
                default: return &q8_rvv_entry<kType, 4>;
            }
        }
    }
#endif
    (void)isa;
    return nullptr;
}
#endif

// Packed 4x8 GEMM for weight type `type`, or nullptr (Scalar keeps per-token q8_dot_fn).
inline Q8GemmFn q8_gemm_4x8_fn(uint32_t type, Q8Isa isa) {
    isa = q8_resolve_isa((int)isa, q8_isa_caps()); // never hand out a kernel this CPU cannot execute
#if WG_GGUF_AVX2
    switch (type) {
        case GGML_Q4_0: return q8_gemm_pick<GGML_Q4_0>(isa);
        case GGML_Q4_1: return q8_gemm_pick<GGML_Q4_1>(isa);
        case GGML_Q5_0: return q8_gemm_pick<GGML_Q5_0>(isa);
        case GGML_Q5_1: return q8_gemm_pick<GGML_Q5_1>(isa);
        case GGML_Q8_0: return q8_gemm_pick<GGML_Q8_0>(isa);
        case GGML_Q4_K: return q8_gemm_pick<GGML_Q4_K>(isa);
        case GGML_Q5_K: return q8_gemm_pick<GGML_Q5_K>(isa);
        case GGML_Q6_K: return q8_gemm_pick<GGML_Q6_K>(isa);
        default: return nullptr;
    }
#elif WG_GGUF_NEON_DOT || WG_GGUF_NEON_I8MM || WG_GGUF_SVE2 || WG_GGUF_SME2
    switch (type) {
        case GGML_Q4_0: return q8_gemm_pick_neon<GGML_Q4_0>(isa);
        case GGML_Q4_1: return q8_gemm_pick_neon<GGML_Q4_1>(isa);
        case GGML_Q5_0: return q8_gemm_pick_neon<GGML_Q5_0>(isa);
        case GGML_Q5_1: return q8_gemm_pick_neon<GGML_Q5_1>(isa);
        case GGML_Q8_0: return q8_gemm_pick_neon<GGML_Q8_0>(isa);
        case GGML_Q4_K: return q8_gemm_pick_neon<GGML_Q4_K>(isa);
        case GGML_Q5_K: return q8_gemm_pick_neon<GGML_Q5_K>(isa);
        case GGML_Q6_K: return q8_gemm_pick_neon<GGML_Q6_K>(isa);
        default: return nullptr;
    }
#else
    (void)type;
    (void)isa;
    return nullptr;
#endif
}
inline Q8GemmFn q8_gemm_4x8_fn(uint32_t type) { return q8_gemm_4x8_fn(type, q8_active_isa()); }

// ---------------------------------------------------------------------------
// Reference quantizers (round-to-nearest; not imatrix-optimal, but exact block formats)
// ---------------------------------------------------------------------------
inline void quantize_row_q8_0(const float* x, uint8_t* out, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 32, out += kQ8_0Bytes) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(out, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            int v = (int)std::lround(x[j] * id);
            out[2 + j] = (uint8_t)(int8_t)std::clamp(v, -127, 127);
        }
    }
}

inline void quantize_row_q4_0(const float* x, uint8_t* out, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 32, out += kQ4_0Bytes) {
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) if (std::fabs(x[j]) > amax) { amax = std::fabs(x[j]); maxv = x[j]; }
        float d = maxv / -8.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(out, &dh, 2);
        for (int j = 0; j < 16; ++j) {
            int a = std::min(15, (int)(x[j] * id + 8.5f));
            int c = std::min(15, (int)(x[j + 16] * id + 8.5f));
            a = std::max(a, 0);
            c = std::max(c, 0);
            out[2 + j] = (uint8_t)(a | (c << 4));
        }
    }
}

// Q4_1 / Q5_1 reference (ggml quantize_row_q{4,5}_1_ref): d = (max - min) / (2^bits - 1), m = min.
// The codes are computed against the FP16-rounded (d, m) the dequantizer will actually read, so the
// reconstruction error stays <= d/2 even when |min| is large (e.g. outlier keys in the Q4_1 KV cache).
template <int kBits>
inline void quantize_row_qm_1(const float* x, uint8_t* out, int64_t n) {
    constexpr int kMaxQ = (1 << kBits) - 1;
    constexpr size_t kBytes = kBits == 4 ? kQ4_1Bytes : kQ5_1Bytes;
    for (int64_t b = 0; b < n / 32; ++b, x += 32, out += kBytes) {
        float mn = x[0], mx = x[0];
        for (int j = 1; j < 32; ++j) { mn = std::min(mn, x[j]); mx = std::max(mx, x[j]); }
        const uint16_t dh = f32_to_fp16((mx - mn) / (float)kMaxQ), mh = f32_to_fp16(mn);
        const float d = fp16_to_f32(dh);
        mn = fp16_to_f32(mh);
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        std::memcpy(out, &dh, 2);
        std::memcpy(out + 2, &mh, 2);
        uint32_t qh = 0;
        uint8_t* qs = out + (kBits == 4 ? 4 : 8);
        for (int j = 0; j < 16; ++j) {
            const int a = std::clamp((int)((x[j] - mn) * id + 0.5f), 0, kMaxQ);
            const int c = std::clamp((int)((x[j + 16] - mn) * id + 0.5f), 0, kMaxQ);
            qs[j] = (uint8_t)((a & 0xF) | ((c & 0xF) << 4));
            qh |= ((uint32_t)(a >> 4) & 1u) << j;
            qh |= ((uint32_t)(c >> 4) & 1u) << (j + 16);
        }
        if (kBits == 5) std::memcpy(out + 4, &qh, 4);
    }
}

// Q5_0 reference (ggml quantize_row_q5_0_ref): signed max-magnitude value maps to -16.
inline void quantize_row_q5_0(const float* x, uint8_t* out, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 32, out += kQ5_0Bytes) {
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) if (std::fabs(x[j]) > amax) { amax = std::fabs(x[j]); maxv = x[j]; }
        const float d = maxv / -16.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f32_to_fp16(d);
        std::memcpy(out, &dh, 2);
        uint32_t qh = 0;
        for (int j = 0; j < 16; ++j) {
            const int a = std::clamp((int)(x[j] * id + 16.5f), 0, 31);
            const int c = std::clamp((int)(x[j + 16] * id + 16.5f), 0, 31);
            out[6 + j] = (uint8_t)((a & 0xF) | ((c & 0xF) << 4));
            qh |= ((uint32_t)(a >> 4) & 1u) << j;
            qh |= ((uint32_t)(c >> 4) & 1u) << (j + 16);
        }
        std::memcpy(out + 2, &qh, 4);
    }
}

// Pack 8 (scale, min) 6-bit pairs into the 12-byte K-quant scale layout (inverse of get_scale_min_k4).
inline void pack_scale_min_k4(const uint8_t* ls, const uint8_t* lm, uint8_t* scales) {
    std::memset(scales, 0, 12);
    for (int j = 0; j < 8; ++j) {
        if (j < 4) {
            scales[j] = (uint8_t)(ls[j] & 63);
            scales[j + 4] = (uint8_t)(lm[j] & 63);
        } else {
            scales[j + 4] = (uint8_t)((ls[j] & 0xF) | ((lm[j] & 0xF) << 4));
            scales[j - 4] |= (uint8_t)((ls[j] >> 4) << 6);
            scales[j] |= (uint8_t)((lm[j] >> 4) << 6);
        }
    }
}

template <bool kQ5>
inline void quantize_row_qk_45(const float* x, uint8_t* out, int64_t n) {
    constexpr int kMaxQ = kQ5 ? 31 : 15;
    constexpr size_t kBytes = kQ5 ? kQ5_KBytes : kQ4_KBytes;
    for (int64_t b = 0; b < n / QK_K; ++b, x += QK_K, out += kBytes) {
        float sub_scale[8], sub_min[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float mn = x[32 * j], mx = x[32 * j];
            for (int l = 1; l < 32; ++l) { mn = std::min(mn, x[32 * j + l]); mx = std::max(mx, x[32 * j + l]); }
            mn = std::min(mn, 0.0f);
            sub_scale[j] = (mx - mn) / (float)kMaxQ;
            sub_min[j] = -mn;
            max_scale = std::max(max_scale, sub_scale[j]);
            max_min = std::max(max_min, sub_min[j]);
        }
        float d = max_scale / 63.0f, dmin = max_min / 63.0f;
        uint16_t dh = f32_to_fp16(d), mh = f32_to_fp16(dmin);
        d = fp16_to_f32(dh);
        dmin = fp16_to_f32(mh);
        uint8_t ls[8], lm[8];
        for (int j = 0; j < 8; ++j) {
            ls[j] = (uint8_t)std::clamp((int)std::lround(d > 0 ? sub_scale[j] / d : 0.0f), 0, 63);
            lm[j] = (uint8_t)std::clamp((int)std::lround(dmin > 0 ? sub_min[j] / dmin : 0.0f), 0, 63);
        }
        std::memcpy(out, &dh, 2);
        std::memcpy(out + 2, &mh, 2);
        pack_scale_min_k4(ls, lm, out + 4);
        uint8_t L[QK_K];
        for (int j = 0; j < 8; ++j) {
            float dj = d * ls[j], mj = dmin * lm[j];
            for (int l = 0; l < 32; ++l) {
                int v = dj > 0.0f ? (int)std::lround((x[32 * j + l] + mj) / dj) : 0;
                L[32 * j + l] = (uint8_t)std::clamp(v, 0, kMaxQ);
            }
        }
        uint8_t* qh = kQ5 ? out + 16 : nullptr;
        uint8_t* ql = kQ5 ? out + 48 : out + 16;
        if (kQ5) std::memset(qh, 0, 32);
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
                uint8_t a = L[64 * j + l], c = L[64 * j + 32 + l];
                if (kQ5) {
                    if (a & 16) qh[l] |= (uint8_t)(1u << (2 * j));
                    if (c & 16) qh[l] |= (uint8_t)(2u << (2 * j));
                }
                ql[32 * j + l] = (uint8_t)((a & 0xF) | ((c & 0xF) << 4));
            }
        }
    }
}

inline void quantize_row_q4_k(const float* x, uint8_t* out, int64_t n) { quantize_row_qk_45<false>(x, out, n); }
inline void quantize_row_q5_k(const float* x, uint8_t* out, int64_t n) { quantize_row_qk_45<true>(x, out, n); }

inline void quantize_row_q6_k(const float* x, uint8_t* out, int64_t n) {
    for (int64_t b = 0; b < n / QK_K; ++b, x += QK_K, out += kQ6_KBytes) {
        float sub[16];
        float max_abs_scale = 0.0f;
        for (int j = 0; j < 16; ++j) {
            float amax = 0.0f;
            for (int l = 0; l < 16; ++l) amax = std::max(amax, std::fabs(x[16 * j + l]));
            sub[j] = amax / 31.0f;
            max_abs_scale = std::max(max_abs_scale, sub[j]);
        }
        float d = max_abs_scale / 127.0f;
        uint16_t dh = f32_to_fp16(d);
        d = fp16_to_f32(dh);
        int8_t sc[16];
        for (int j = 0; j < 16; ++j) sc[j] = (int8_t)std::clamp((int)std::lround(d > 0 ? sub[j] / d : 0.0f), -128, 127);
        uint8_t L[QK_K];
        for (int j = 0; j < 16; ++j) {
            float dj = d * sc[j];
            for (int l = 0; l < 16; ++l) {
                int v = dj != 0.0f ? (int)std::lround(x[16 * j + l] / dj) : 0;
                L[16 * j + l] = (uint8_t)(std::clamp(v, -32, 31) + 32);
            }
        }
        uint8_t* ql = out;
        uint8_t* qh = out + 128;
        std::memset(ql, 0, 128);
        std::memset(qh, 0, 64);
        for (int h = 0; h < 2; ++h) {
            const uint8_t* Lh = L + 128 * h;
            for (int l = 0; l < 32; ++l) {
                uint8_t q1 = Lh[l], q2 = Lh[l + 32], q3 = Lh[l + 64], q4 = Lh[l + 96];
                ql[64 * h + l] = (uint8_t)((q1 & 0xF) | ((q3 & 0xF) << 4));
                ql[64 * h + l + 32] = (uint8_t)((q2 & 0xF) | ((q4 & 0xF) << 4));
                qh[32 * h + l] = (uint8_t)((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
            }
        }
        std::memcpy(out + 192, sc, 16);
        std::memcpy(out + 208, &dh, 2);
    }
}

// Quantize a row of `n` floats into type `t` (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K).
inline void quantize_row(uint32_t t, const float* x, void* dst, int64_t n) {
    uint8_t* o = static_cast<uint8_t*>(dst);
    switch (t) {
        case GGML_F32: std::memcpy(o, x, (size_t)n * 4); return;
        case GGML_F16: for (int64_t i = 0; i < n; ++i) { uint16_t h = f32_to_fp16(x[i]); std::memcpy(o + 2 * i, &h, 2); } return;
        case GGML_BF16: for (int64_t i = 0; i < n; ++i) { uint16_t h = f32_to_bf16(x[i]); std::memcpy(o + 2 * i, &h, 2); } return;
        case GGML_Q8_0: quantize_row_q8_0(x, o, n); return;
        case GGML_Q4_0: quantize_row_q4_0(x, o, n); return;
        case GGML_Q4_1: quantize_row_qm_1<4>(x, o, n); return;
        case GGML_Q5_0: quantize_row_q5_0(x, o, n); return;
        case GGML_Q5_1: quantize_row_qm_1<5>(x, o, n); return;
        case GGML_Q4_K: quantize_row_q4_k(x, o, n); return;
        case GGML_Q5_K: quantize_row_q5_k(x, o, n); return;
        case GGML_Q6_K: quantize_row_q6_k(x, o, n); return;
        default: throw std::runtime_error(std::string("gguf: quantize unsupported for type ") + type_traits(t).name);
    }
}

// ---------------------------------------------------------------------------
// GGUF container
// ---------------------------------------------------------------------------
enum GgufValueType : uint32_t {
    GGUF_UINT8 = 0, GGUF_INT8 = 1, GGUF_UINT16 = 2, GGUF_INT16 = 3, GGUF_UINT32 = 4, GGUF_INT32 = 5,
    GGUF_FLOAT32 = 6, GGUF_BOOL = 7, GGUF_STRING = 8, GGUF_ARRAY = 9, GGUF_UINT64 = 10, GGUF_INT64 = 11,
    GGUF_FLOAT64 = 12,
};

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" little-endian
constexpr uint32_t kGgufDefaultAlignment = 32;

struct GgufValue {
    uint32_t type = GGUF_UINT8;
    int64_t i = 0;         // integer & bool scalars
    double f = 0.0;        // float scalars (also mirrors i)
    std::string s;         // string scalar
    uint32_t arr_type = 0; // element type for arrays
    uint64_t arr_count = 0;
    std::vector<std::string> arr_str; // string arrays
    std::vector<double> arr_num;      // numeric/bool arrays

    bool is_int() const { return type <= GGUF_INT32 || type == GGUF_UINT64 || type == GGUF_INT64 || type == GGUF_BOOL; }
    bool is_float() const { return type == GGUF_FLOAT32 || type == GGUF_FLOAT64; }
};

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    uint32_t n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1}; // ne[0] = innermost (row length)
    uint64_t offset = 0;          // relative to data section
    size_t nbytes = 0;
    const uint8_t* data = nullptr;

    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    int64_t rows() const { return ne[1] * ne[2] * ne[3]; }
    size_t row_size() const { return gguf::row_bytes(type, ne[0]); }
};

class GgufFile {
public:
    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    ~GgufFile() { close(); }

    /**
     * Reads the whole file sequentially in large blocks on up to `threads` threads (the caller is one
     * of them) so the mapping is served from the page cache instead of random page faults. Returns
     * the bytes read; 0 when no file is open. A helper thread that cannot start leaves its range to
     * the threads that did.
     */
    size_t prewarm_page_cache(int threads) const {
        if (!base_ || size_ == 0) return 0;
#ifdef _WIN32
        (void)threads;
        prewarm();
        return size_;
#else
        if (fd_ < 0) return 0;
#if defined(POSIX_FADV_SEQUENTIAL)
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        constexpr size_t kBlock = 8ULL << 20;
        const size_t nblocks = (size_ + kBlock - 1) / kBlock;
        const int n = std::max(1, std::min<int>(threads, (int)std::min<size_t>(nblocks, 64)));
        std::atomic<size_t> next{0}, total{0};
        const int fd = fd_;
        auto drain = [&]() {
            std::vector<uint8_t> buf(kBlock);
            for (size_t b = next.fetch_add(1); b < nblocks; b = next.fetch_add(1)) {
                const size_t off = b * kBlock;
                const size_t want = std::min(kBlock, size_ - off);
                size_t got = 0;
                while (got < want) {
                    const ssize_t r = ::pread(fd, buf.data(), want - got, (off_t)(off + got));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) break;
                    got += (size_t)r;
                }
                total.fetch_add(got);
            }
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < n; ++t) {
            try {
                pool.emplace_back(drain);
            } catch (const std::system_error&) {
                break;
            }
        }
        drain();
        for (auto& th : pool) th.join();
        return total.load();
#endif
    }

    static bool has_gguf_magic(const std::string& path) {
#ifdef _WIN32
        std::wstring wpath = ink::win32::utf8_to_wide(path);
        if (wpath.empty()) return false;
        HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) return false;
        uint32_t m = 0;
        DWORD n = 0;
        BOOL ok = ReadFile(hf, &m, 4, &n, nullptr);
        CloseHandle(hf);
        return ok && n == 4 && m == kGgufMagic;
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint32_t m = 0;
        ssize_t n = ::pread(fd, &m, 4, 0);
        ::close(fd);
        return n == 4 && m == kGgufMagic;
#endif
    }

    void open(const std::string& path) {
        close();
        path_ = path;
#ifdef _WIN32
        std::wstring wpath = ink::win32::utf8_to_wide(path);
        if (wpath.empty()) throw std::runtime_error("gguf: invalid path " + path);
        HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) throw std::runtime_error("gguf: cannot open " + path);
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < 24) {
            CloseHandle(hf);
            throw std::runtime_error("gguf: file too small or unreadable: " + path);
        }
        size_ = static_cast<size_t>(fsz.QuadPart);
        HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) {
            CloseHandle(hf);
            throw std::runtime_error("gguf: CreateFileMappingW failed: " + path);
        }
        void* m = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!m) {
            CloseHandle(hm);
            CloseHandle(hf);
            throw std::runtime_error("gguf: MapViewOfFile failed: " + path);
        }
        win_file_ = hf;
        win_map_ = hm;
        base_ = static_cast<const uint8_t*>(m);
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("gguf: cannot open " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd);
            throw std::runtime_error("gguf: not a regular file: " + path);
        }
        size_ = (size_t)st.st_size;
        if (size_ < 24) {
            ::close(fd);
            throw std::runtime_error("gguf: file too small (truncated header): " + path);
        }
        void* m = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("gguf: mmap failed: " + path);
        }
        fd_ = fd;
        base_ = static_cast<const uint8_t*>(m);
#endif
        try {
            parse();
        } catch (...) {
            close();
            throw;
        }
    }

    // Opt-in sequential page-in hint (MADV_WILLNEED / PrefetchVirtualMemory; NEVER MADV_HUGEPAGE).
    void prewarm() const noexcept {
        if (!base_ || size_ == 0) return;
#ifdef _WIN32
        ink::win32::prefetch_memory(base_, size_);
#elif defined(MADV_WILLNEED)
        (void)::madvise(const_cast<uint8_t*>(base_), size_, MADV_WILLNEED);
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        if (base_) UnmapViewOfFile(base_);
        if (win_map_) CloseHandle(static_cast<HANDLE>(win_map_));
        if (win_file_) CloseHandle(static_cast<HANDLE>(win_file_));
        win_map_ = nullptr;
        win_file_ = nullptr;
#else
        if (base_) ::munmap(const_cast<uint8_t*>(base_), size_);
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        base_ = nullptr;
        size_ = 0;
        kv_.clear();
        kv_order_.clear();
        tensors_.clear();
        tensor_index_.clear();
    }

    bool is_open() const { return base_ != nullptr; }
    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    uint32_t alignment() const { return alignment_; }
    size_t file_size() const { return size_; }
    const uint8_t* raw_data() const { return base_; }
    size_t data_offset() const { return data_off_; }
    size_t tensor_file_offset(const GgufTensor& t) const { return data_off_ + (size_t)t.offset; }

    bool read_range(size_t file_offset, void* dst, size_t bytes) const {
        if (!dst || file_offset > size_ || bytes > size_ - file_offset) return false;
        if (bytes == 0) return true;
#if !defined(_WIN32)
        if (fd_ >= 0) {
            uint8_t* out = static_cast<uint8_t*>(dst);
            size_t done = 0;
            while (done < bytes) {
                const ssize_t r = ::pread(fd_, out + done, bytes - done, static_cast<off_t>(file_offset + done));
                if (r <= 0) {
                    if (r < 0 && errno == EINTR) continue;
                    return false;
                }
                done += static_cast<size_t>(r);
            }
            return true;
        }
#endif
        if (!base_) return false;
        std::memcpy(dst, base_ + file_offset, bytes);
        return true;
    }

    void advise_dontneed(size_t file_offset, size_t bytes) const {
#if !defined(_WIN32)
        if (!base_ || bytes == 0 || file_offset >= size_) return;
        const long pg = ::sysconf(_SC_PAGESIZE);
        const size_t page = (pg > 0) ? static_cast<size_t>(pg) : 4096u;
        const size_t end = std::min(size_, file_offset + bytes);
        const size_t lo = (file_offset + page - 1u) & ~(page - 1u);
        const size_t hi = end & ~(page - 1u);
        if (hi > lo) {
            (void)::madvise(const_cast<uint8_t*>(base_ + lo), hi - lo, MADV_DONTNEED);
        }
#else
        (void)file_offset;
        (void)bytes;
#endif
    }

    // Promote the private file mapping to PROT_READ|PROT_WRITE (copy-on-write, never modifying the
    // read-only file on disk) so Linux UMA GPU drivers (e.g. Intel i915/Mesa ANV userptr) can pin
    // pages via VK_EXT_external_memory_host without FOLL_WRITE faulting at vkQueueSubmit.
    bool enable_private_cow_for_gpu_import() {
        if (!base_ || size_ == 0) return false;
#if defined(__linux__)
        return ::mprotect(const_cast<uint8_t*>(base_), size_, PROT_READ | PROT_WRITE) == 0;
#else
        return true;
#endif
    }

    // ---- metadata ----
    bool has(const std::string& key) const { return kv_.count(key) > 0; }
    const GgufValue* find(const std::string& key) const {
        auto it = kv_.find(key);
        return it == kv_.end() ? nullptr : &it->second;
    }
    const std::vector<std::string>& keys() const { return kv_order_; }
    std::string get_str(const std::string& key, const std::string& def = "") const {
        const GgufValue* v = find(key);
        return (v && v->type == GGUF_STRING) ? v->s : def;
    }
    int64_t get_int(const std::string& key, int64_t def = 0) const {
        const GgufValue* v = find(key);
        if (!v) return def;
        if (v->is_int()) return v->i;
        int64_t out = def;
        if (v->is_float() && f64_to_i64_checked(v->f, out)) return out;
        return def; // NaN / inf / out-of-range float metadata: the default, never UB
    }
    double get_f(const std::string& key, double def = 0.0) const {
        const GgufValue* v = find(key);
        if (!v) return def;
        if (v->is_float()) return v->f;
        if (v->is_int()) return (double)v->i;
        return def;
    }
    bool get_bool(const std::string& key, bool def = false) const {
        const GgufValue* v = find(key);
        return (v && v->is_int()) ? v->i != 0 : def;
    }
    const std::vector<std::string>* get_arr_str(const std::string& key) const {
        const GgufValue* v = find(key);
        return (v && v->type == GGUF_ARRAY && v->arr_type == GGUF_STRING) ? &v->arr_str : nullptr;
    }
    const std::vector<double>* get_arr_num(const std::string& key) const {
        const GgufValue* v = find(key);
        return (v && v->type == GGUF_ARRAY && v->arr_type != GGUF_STRING) ? &v->arr_num : nullptr;
    }
    // Architecture-scoped helpers: "<arch>.<suffix>"
    std::string arch() const { return get_str("general.architecture"); }
    int64_t arch_int(const std::string& suffix, int64_t def = 0) const { return get_int(arch() + "." + suffix, def); }
    double arch_f(const std::string& suffix, double def = 0.0) const { return get_f(arch() + "." + suffix, def); }

    // ---- tensors ----
    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const GgufTensor* tensor(const std::string& name) const {
        auto it = tensor_index_.find(name);
        return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
    }

private:
    std::string path_;
#ifdef _WIN32
    void* win_file_ = nullptr;
    void* win_map_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    size_t cur_ = 0;
    uint32_t version_ = 0;
    uint32_t alignment_ = kGgufDefaultAlignment;
    size_t data_off_ = 0;
    std::unordered_map<std::string, GgufValue> kv_;
    std::vector<std::string> kv_order_;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;

    [[noreturn]] void fail(const std::string& why) const {
        throw std::runtime_error("gguf: malformed file '" + path_ + "' at offset " + std::to_string(cur_) + ": " + why);
    }
    void need(size_t n) const {
        if (n > size_ || cur_ > size_ - n) fail("unexpected end of file (truncated)");
    }
    template <typename T> T rd() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + cur_, sizeof(T));
        cur_ += sizeof(T);
        return v;
    }
    std::string rd_str() {
        uint64_t n = rd<uint64_t>();
        if (n > (1ull << 30)) fail("string length too large");
        need((size_t)n);
        std::string s(reinterpret_cast<const char*>(base_ + cur_), (size_t)n);
        cur_ += (size_t)n;
        return s;
    }
    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: return 1;
            case GGUF_UINT16: case GGUF_INT16: return 2;
            case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: return 4;
            case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: return 8;
            default: return 0;
        }
    }
    void rd_scalar(uint32_t t, int64_t& i, double& f) {
        switch (t) {
            case GGUF_UINT8: i = rd<uint8_t>(); break;
            case GGUF_INT8: i = rd<int8_t>(); break;
            case GGUF_BOOL: i = rd<uint8_t>() ? 1 : 0; break;
            case GGUF_UINT16: i = rd<uint16_t>(); break;
            case GGUF_INT16: i = rd<int16_t>(); break;
            case GGUF_UINT32: i = rd<uint32_t>(); break;
            case GGUF_INT32: i = rd<int32_t>(); break;
            case GGUF_UINT64: { uint64_t u = rd<uint64_t>(); i = u > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)u; break; }
            case GGUF_INT64: i = rd<int64_t>(); break;
            case GGUF_FLOAT32: f = rd<float>(); i = 0; f64_to_i64_checked(f, i); return;
            case GGUF_FLOAT64: f = rd<double>(); i = 0; f64_to_i64_checked(f, i); return;
            default: fail("bad scalar type " + std::to_string(t));
        }
        f = (double)i;
    }

    void parse() {
        cur_ = 0;
        uint32_t magic = rd<uint32_t>();
        if (magic != kGgufMagic) fail("bad magic (not a GGUF file)");
        version_ = rd<uint32_t>();
        if (version_ != 2 && version_ != 3) fail("unsupported GGUF version " + std::to_string(version_));
        uint64_t n_tensors = rd<uint64_t>();
        uint64_t n_kv = rd<uint64_t>();
        // Each KV needs >= 8+1+4+1 bytes, each tensor info >= 8+1+4+8+4+8: reject absurd counts early.
        if (n_kv > size_ / 13 || n_tensors > size_ / 33) fail("implausible tensor/kv counts");

        for (uint64_t k = 0; k < n_kv; ++k) {
            std::string key = rd_str();
            if (key.empty()) fail("empty metadata key");
            GgufValue v;
            v.type = rd<uint32_t>();
            if (v.type == GGUF_STRING) {
                v.s = rd_str();
            } else if (v.type == GGUF_ARRAY) {
                v.arr_type = rd<uint32_t>();
                v.arr_count = rd<uint64_t>();
                if (v.arr_type == GGUF_ARRAY) fail("nested arrays are not supported");
                if (v.arr_type == GGUF_STRING) {
                    if (v.arr_count > (size_ - cur_) / 8) fail("string array count exceeds file size");
                    v.arr_str.reserve((size_t)v.arr_count);
                    for (uint64_t j = 0; j < v.arr_count; ++j) v.arr_str.push_back(rd_str());
                } else {
                    size_t es = scalar_size(v.arr_type);
                    if (es == 0) fail("bad array element type " + std::to_string(v.arr_type));
                    if (v.arr_count > (size_ - cur_) / es) fail("array exceeds file size");
                    v.arr_num.resize((size_t)v.arr_count);
                    for (uint64_t j = 0; j < v.arr_count; ++j) {
                        int64_t iv = 0;
                        double fv = 0.0;
                        rd_scalar(v.arr_type, iv, fv);
                        v.arr_num[(size_t)j] = fv;
                    }
                }
            } else {
                if (scalar_size(v.type) == 0) fail("bad value type " + std::to_string(v.type) + " for key " + key);
                rd_scalar(v.type, v.i, v.f);
            }
            if (kv_.count(key)) fail("duplicate metadata key " + key);
            kv_order_.push_back(key);
            kv_.emplace(std::move(key), std::move(v));
        }

        if (const GgufValue* a = find("general.alignment")) {
            if (!a->is_int() || a->i <= 0 || a->i > (1 << 20) || (a->i & (a->i - 1)) != 0) fail("bad general.alignment");
            alignment_ = (uint32_t)a->i;
        }

        tensors_.reserve((size_t)n_tensors);
        for (uint64_t t = 0; t < n_tensors; ++t) {
            GgufTensor ti;
            ti.name = rd_str();
            ti.n_dims = rd<uint32_t>();
            if (ti.n_dims == 0 || ti.n_dims > 4) fail("tensor " + ti.name + ": bad n_dims");
            for (uint32_t d = 0; d < ti.n_dims; ++d) {
                uint64_t v = rd<uint64_t>();
                if (v == 0 || v > (uint64_t)INT64_MAX / 2) fail("tensor " + ti.name + ": bad dim");
                ti.ne[d] = (int64_t)v;
            }
            ti.type = rd<uint32_t>();
            ti.offset = rd<uint64_t>();
            TypeTraits tt = type_traits(ti.type);
            if (tt.block == 0) fail("tensor " + ti.name + ": unknown ggml type " + std::to_string(ti.type));
            if (ti.ne[0] % tt.block != 0) fail("tensor " + ti.name + ": row not a multiple of block size");
            // overflow-safe element count
            uint64_t nel = 1;
            for (int d = 0; d < 4; ++d) {
                if ((uint64_t)ti.ne[d] > std::numeric_limits<uint64_t>::max() / nel) fail("tensor " + ti.name + ": size overflow");
                nel *= (uint64_t)ti.ne[d];
            }
            uint64_t nblk = nel / (uint64_t)tt.block;
            if (nblk > std::numeric_limits<uint64_t>::max() / tt.bytes) fail("tensor " + ti.name + ": byte size overflow");
            ti.nbytes = (size_t)(nblk * tt.bytes);
            if (ti.offset % alignment_ != 0) fail("tensor " + ti.name + ": misaligned offset");
            if (tensor_index_.count(ti.name)) fail("duplicate tensor " + ti.name);
            tensor_index_[ti.name] = tensors_.size();
            tensors_.push_back(std::move(ti));
        }

        size_t pad = (alignment_ - (cur_ % alignment_)) % alignment_;
        data_off_ = cur_ + pad;
        if (data_off_ > size_) fail("data section starts past end of file");
        size_t data_size = size_ - data_off_;
        for (auto& ti : tensors_) {
            if (ti.offset > data_size || ti.nbytes > data_size - ti.offset) {
                cur_ = data_off_ + (size_t)std::min<uint64_t>(ti.offset, data_size);
                fail("tensor " + ti.name + " data out of bounds (truncated file?)");
            }
            ti.data = base_ + data_off_ + ti.offset;
        }
    }
};

} // namespace gguf
} // namespace ink
