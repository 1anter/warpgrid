#pragma once
#include <cstdint>

// Register-only NVFP4 -> BF16 expansion for gfx11 WMMA. The host implementation
// of perm also lets the exhaustive format test run without a HIP device.
namespace ink::gfx11 {

#if defined(__HIP_DEVICE_COMPILE__)
#define Q4_PACK_INLINE __device__ __forceinline__
#else
#define Q4_PACK_INLINE inline
#endif

Q4_PACK_INLINE uint32_t perm(uint32_t hi, uint32_t lo, uint32_t bytes) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, bytes);
#else
    const uint64_t src = (uint64_t(hi) << 32) | lo;
    uint32_t result = 0;
    for (int i = 0; i < 32; i += 8)
        result |= uint32_t((src >> (8 * ((bytes >> i) & 7))) & 255) << i;
    return result;
#endif
}

struct Bf16x8 {
    uint32_t pairs[4];
};

struct Bf16x16 {
    uint32_t pairs[8];
};

// E4M3 has at most four significant bits and E2M1 has two. Their product
// fits exactly in BF16, including E4M3 subnormals. The caller maps NaN scales
// to +0 just like the scalar path. Preserve the sign even for a zero product.
Q4_PACK_INLINE uint32_t pair(float a, float b) {
    return perm(__builtin_bit_cast(uint32_t, b), __builtin_bit_cast(uint32_t, a), 0x07060302u);
}

Q4_PACK_INLINE float e4m3(uint8_t code) {
    const uint32_t mag = code & 127u;
    const uint32_t sign = (code & 128u) << 24;
    const uint32_t sub = __builtin_bit_cast(uint32_t, float(mag) * 0x1p-9f);
    const uint32_t normal = (mag << 20) + (120u << 23);
    const uint32_t bits = mag == 127 ? 0u : sign | (mag < 8 ? sub : normal);
    return __builtin_bit_cast(float, bits);
}

// Half-group (8 NVFP4 weights -> 8 BF16) register-only expansion for RDNA4
// (gfx12xx) wave32 WMMA, where lanes 0..15 hold K=0..7 and lanes 16..31 hold K=8..15.
Q4_PACK_INLINE Bf16x8 unpack8(uint32_t w, uint8_t scale_code) {
    const float scale = e4m3(scale_code);
    const uint32_t p01 = pair(0.f * scale, 0.5f * scale);
    const uint32_t p23 = pair(scale, 1.5f * scale);
    const uint32_t p45 = pair(2.f * scale, 3.f * scale);
    const uint32_t p67 = pair(4.f * scale, 6.f * scale);
    const uint32_t lo0 = perm(p23, p01, 0x06040200u), lo1 = perm(p67, p45, 0x06040200u);
    const uint32_t hi0 = perm(p23, p01, 0x07050301u), hi1 = perm(p67, p45, 0x07050301u);
    const uint32_t even = w & 0x07070707u, odd = (w >> 4) & 0x07070707u;
    const uint32_t le = perm(lo1, lo0, even), lo = perm(lo1, lo0, odd);
    const uint32_t he = perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
    const uint32_t ho = perm(hi1, hi0, odd) ^ (w & 0x80808080u);
    const uint32_t l0 = perm(lo, le, 0x05010400u), l1 = perm(lo, le, 0x07030602u);
    const uint32_t h0 = perm(ho, he, 0x05010400u), h1 = perm(ho, he, 0x07030602u);
    return {{
        perm(h0, l0, 0x05010400u),
        perm(h0, l0, 0x07030602u),
        perm(h1, l1, 0x05010400u),
        perm(h1, l1, 0x07030602u),
    }};
}

Q4_PACK_INLINE Bf16x16 unpack(uint32_t w0, uint32_t w1, uint8_t scale_code) {
    const float scale = e4m3(scale_code);
    const uint32_t p01 = pair(0.f * scale, 0.5f * scale);
    const uint32_t p23 = pair(scale, 1.5f * scale);
    const uint32_t p45 = pair(2.f * scale, 3.f * scale);
    const uint32_t p67 = pair(4.f * scale, 6.f * scale);
    // Two byte tables indexed by the three magnitude bits of each nibble.
    const uint32_t lo0 = perm(p23, p01, 0x06040200u), lo1 = perm(p67, p45, 0x06040200u);
    const uint32_t hi0 = perm(p23, p01, 0x07050301u), hi1 = perm(p67, p45, 0x07050301u);
    Bf16x16 result;
#if defined(__HIP_DEVICE_COMPILE__)
    #pragma unroll
#endif
    for (int i = 0; i < 2; ++i) {
        const uint32_t w = i ? w1 : w0;
        const uint32_t even = w & 0x07070707u, odd = (w >> 4) & 0x07070707u;
        const uint32_t le = perm(lo1, lo0, even), lo = perm(lo1, lo0, odd);
        const uint32_t he = perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        const uint32_t l0 = perm(lo, le, 0x05010400u), l1 = perm(lo, le, 0x07030602u);
        const uint32_t h0 = perm(ho, he, 0x05010400u), h1 = perm(ho, he, 0x07030602u);
        result.pairs[4*i    ] = perm(h0, l0, 0x05010400u);
        result.pairs[4*i + 1] = perm(h0, l0, 0x07030602u);
        result.pairs[4*i + 2] = perm(h1, l1, 0x05010400u);
        result.pairs[4*i + 3] = perm(h1, l1, 0x07030602u);
    }
    return result;
}

#undef Q4_PACK_INLINE
} // namespace ink::gfx11
