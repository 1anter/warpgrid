#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

constant uint kBitsX2 [[function_constant(0)]];
constant float kExl3InvSqrt128 = 0.08838834764831845f;

inline void exl3_fwht128_f4(thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float p0 = simd_shuffle_xor(v0, ushort(s));
        float p1 = simd_shuffle_xor(v1, ushort(s));
        float p2 = simd_shuffle_xor(v2, ushort(s));
        float p3 = simd_shuffle_xor(v3, ushort(s));
        bool neg = (lane & s) != 0u;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kExl3InvSqrt128;
    v1 *= kExl3InvSqrt128;
    v2 *= kExl3InvSqrt128;
    v3 *= kExl3InvSqrt128;
}

inline ushort exl3_mul1_sum_swar(uint state) {
    uint x = state * 0x83DCD12Du;
    uint s = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
    return ushort(s + (s >> 16u)) + ushort(0x6400u);
}

inline half exl3_decode_mul1_half(uint state) {
    half h_sum = as_type<half>(exl3_mul1_sum_swar(state));
    half k_inv = as_type<half>(ushort(0x1eee));
    half k_bias = as_type<half>(ushort(0xc931));
    return fma(h_sum, k_inv, k_bias);
}

inline half4 exl3_decode_mul1_half4(uint s0, uint s1, uint s2, uint s3) {
    ushort4 sums = ushort4(
        exl3_mul1_sum_swar(s0),
        exl3_mul1_sum_swar(s1),
        exl3_mul1_sum_swar(s2),
        exl3_mul1_sum_swar(s3));
    return fma(
        as_type<half4>(sums),
        half4(as_type<half>(ushort(0x1eee))),
        half4(as_type<half>(ushort(0xc931))));
}

inline uint exl3_wrap_idx(uint idx, uint nwords) {
    return ((nwords & (nwords - 1u)) == 0u) ? (idx & (nwords - 1u)) : ((idx >= nwords) ? (idx - nwords) : idx);
}

inline uint exl3_ext_const_bit(uint u0, uint u1, uint u2, uint off) {
    if (off == 0u) return u0 >> 16u;
    if (off <= 16u) return (u0 >> (16u - off)) & 0xffffu;
    if (off < 32u) return ((u0 << (off - 16u)) | (u1 >> (48u - off))) & 0xffffu;
    if (off == 32u) return u1 >> 16u;
    if (off <= 48u) return (u1 >> (48u - off)) & 0xffffu;
    if (off < 64u) return ((u1 << (off - 48u)) | (u2 >> (80u - off))) & 0xffffu;
    return (u2 >> (80u - off)) & 0xffffu;
}

inline void exl3_dq8_shfl(
    device const uint* tptr,
    uint lane,
    uint bits_x2,
    uint nwords,
    uint align,
    uint inv,
    uint w0i, uint w1i, uint w2i, uint w3i,
    uint o1, uint o2, uint o3, uint o4, uint o5, uint o6, uint o7,
    thread half4& w_lo,
    thread half4& w_hi)
{
    uint a0, a1, a2, a3;
    if (bits_x2 <= 8u) {
        uint rw0 = (lane < nwords) ? tptr[lane] : 0u;
        a0 = simd_shuffle(rw0, ushort(w0i));
        a1 = simd_shuffle(rw0, ushort(w1i));
        a2 = simd_shuffle(rw0, ushort(w2i));
        a3 = 0u;
    } else {
        uint rw0 = tptr[lane];
        uint rw1 = (lane + 32u < nwords) ? tptr[lane + 32u] : 0u;
        uint lo0 = simd_shuffle(rw0, ushort(w0i & 31u));
        uint hi0 = simd_shuffle(rw1, ushort(w0i & 31u));
        uint lo1 = simd_shuffle(rw0, ushort(w1i & 31u));
        uint hi1 = simd_shuffle(rw1, ushort(w1i & 31u));
        uint lo2 = simd_shuffle(rw0, ushort(w2i & 31u));
        uint hi2 = simd_shuffle(rw1, ushort(w2i & 31u));
        uint lo3 = simd_shuffle(rw0, ushort(w3i & 31u));
        uint hi3 = simd_shuffle(rw1, ushort(w3i & 31u));
        a0 = (w0i < 32u) ? lo0 : hi0;
        a1 = (w1i < 32u) ? lo1 : hi1;
        a2 = (w2i < 32u) ? lo2 : hi2;
        a3 = (w3i < 32u) ? lo3 : hi3;
    }

    uint u0 = (align == 0u) ? a0 : ((a0 << align) | (a1 >> inv));
    uint u1 = (align == 0u) ? a1 : ((a1 << align) | (a2 >> inv));
    uint u2 = (bits_x2 <= 8u) ? 0u : ((align == 0u) ? a2 : ((a2 << align) | (a3 >> inv)));

    w_lo = exl3_decode_mul1_half4(
        u0 >> 16u,
        exl3_ext_const_bit(u0, u1, u2, o1),
        exl3_ext_const_bit(u0, u1, u2, o2),
        exl3_ext_const_bit(u0, u1, u2, o3));
    w_hi = exl3_decode_mul1_half4(
        exl3_ext_const_bit(u0, u1, u2, o4),
        exl3_ext_const_bit(u0, u1, u2, o5),
        exl3_ext_const_bit(u0, u1, u2, o6),
        exl3_ext_const_bit(u0, u1, u2, o7));
}

struct Exl3TileRegs {
    uint w0;
    uint w1;

    inline void load(device const uint* ptr, uint lane, uint nwords) {
        w0 = (lane < nwords) ? ptr[lane] : 0u;
        w1 = (lane + 32u < nwords) ? ptr[lane + 32u] : 0u;
    }

    inline uint get(uint idx, uint nwords) const {
        uint m = ((nwords & (nwords - 1u)) == 0u) ? (idx & (nwords - 1u)) : ((idx >= nwords) ? (idx - nwords) : idx);
        uint lo = simd_shuffle(w0, ushort(m & 31u));
        uint hi = simd_shuffle(w1, ushort(m & 31u));
        return (m < 32u) ? lo : hi;
    }
};

inline uint exl3_extract_state(thread const Exl3TileRegs& tr, uint t_off, uint bits_x2, uint nwords) {
    uint b1 = ((t_off + 257u) * bits_x2) >> 1u;
    uint b0 = b1 - 16u;
    uint i0 = b0 >> 5u;
    uint i1 = (b1 - 1u) >> 5u;
    uint s0 = ((i1 + 1u) << 5u) - b1;
    uint a = tr.get(i0, nwords);
    uint b = tr.get(i1, nwords);
    ulong merged = (ulong(a) << 32ul) | ulong(b);
    return uint((merged >> ulong(s0)) & 0xfffful);
}

inline void exl3_dq4_f32(thread const Exl3TileRegs& tr, uint t_off, uint bits_x2, uint nwords,
                         thread float& d0, thread float& d1, thread float& d2, thread float& d3) {
    if (bits_x2 <= 8u) {
        uint b1_0 = ((t_off + 257u) * bits_x2) >> 1u;
        uint b1_1 = ((t_off + 258u) * bits_x2) >> 1u;
        uint b1_2 = ((t_off + 259u) * bits_x2) >> 1u;
        uint b1_3 = ((t_off + 260u) * bits_x2) >> 1u;
        uint b0 = b1_0 - 16u;
        uint i0 = b0 >> 5u;
        uint i3 = (b1_3 - 1u) >> 5u;
        uint top_bit = (i3 + 1u) << 5u;
        uint a = tr.get(i0, nwords);
        uint b = tr.get(i3, nwords);
        ulong merged = (ulong(a) << 32ul) | ulong(b);
        d0 = float(exl3_decode_mul1_half(uint((merged >> ulong(top_bit - b1_0)) & 0xfffful)));
        d1 = float(exl3_decode_mul1_half(uint((merged >> ulong(top_bit - b1_1)) & 0xfffful)));
        d2 = float(exl3_decode_mul1_half(uint((merged >> ulong(top_bit - b1_2)) & 0xfffful)));
        d3 = float(exl3_decode_mul1_half(uint((merged >> ulong(top_bit - b1_3)) & 0xfffful)));
    } else {
        d0 = float(exl3_decode_mul1_half(exl3_extract_state(tr, t_off + 0u, bits_x2, nwords)));
        d1 = float(exl3_decode_mul1_half(exl3_extract_state(tr, t_off + 1u, bits_x2, nwords)));
        d2 = float(exl3_decode_mul1_half(exl3_extract_state(tr, t_off + 2u, bits_x2, nwords)));
        d3 = float(exl3_decode_mul1_half(exl3_extract_state(tr, t_off + 3u, bits_x2, nwords)));
    }
}

struct Exl3UnpackParams {
    uint n_tiles;
};

kernel void exl3_unpack_tile_kernel(
    device const uint* trellis [[buffer(0)]],
    device half* out           [[buffer(1)]],
    constant Exl3UnpackParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    if (tgid >= p.n_tiles) return;
    uint nwords = kBitsX2 * 4u;
    Exl3TileRegs tr;
    tr.load(trellis + ulong(tgid) * ulong(nwords), lane, nwords);

    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;
    uint rows[8] = {r0, r0 + 1u, r0 + 8u, r0 + 9u, r0, r0 + 1u, r0 + 8u, r0 + 9u};
    uint cols[8] = {c0, c0, c0, c0, c0 + 8u, c0 + 8u, c0 + 8u, c0 + 8u};
    device half* dst = out + ulong(tgid) * 256ul;
    for (uint j = 0u; j < 8u; ++j) {
        uint state = exl3_extract_state(tr, lane * 8u + j, kBitsX2, nwords);
        dst[rows[j] * 16u + cols[j]] = exl3_decode_mul1_half(state);
    }
}

struct Exl3HadamardParams {
    uint M;
    uint K;
};

kernel void exl3_hadamard128_pre_f32_to_f16(
    device const float* x       [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device half* xh             [[buffer(2)]],
    constant Exl3HadamardParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint k0 = blk * 128u + lane * 4u;
    if (m >= p.M || k0 >= p.K) return;
    ulong off = ulong(m) * ulong(p.K) + ulong(k0);
    float4 xv = *reinterpret_cast<device const float4*>(x + off);
    half4 sv = *reinterpret_cast<device const half4*>(suh + k0);
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_hadamard128_post_f32(
    device const float* yh      [[buffer(0)]],
    device const half* svh      [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant Exl3HadamardParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (m >= p.M || n0 >= p.K) return;
    ulong off = ulong(m) * ulong(p.K) + ulong(n0);
    float4 yv = *reinterpret_cast<device const float4*>(yh + off);
    float v0 = yv.x;
    float v1 = yv.y;
    float v2 = yv.z;
    float v3 = yv.w;
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
    *reinterpret_cast<device float4*>(y + off) = float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
}

inline void exl3_gemv_kloop_f16(
    device const half* xm,
    device const uint* tbase,
    uint tiles_n,
    uint tn,
    uint tk_start,
    uint tk_end,
    uint bits_x2,
    uint nwords,
    uint lane,
    thread float& acc_lo,
    thread float& acc_hi)
{
    uint r0 = (lane & 3u) * 2u;
    uint b0 = (((lane * 8u + 257u) * bits_x2) >> 1u) - 16u;
    uint i0 = b0 >> 5u;
    uint align = b0 & 31u;
    uint inv = (32u - align) & 31u;
    uint w0i = exl3_wrap_idx(i0, nwords);
    uint w1i = exl3_wrap_idx(i0 + 1u, nwords);
    uint w2i = exl3_wrap_idx(i0 + 2u, nwords);
    uint w3i = exl3_wrap_idx(i0 + 3u, nwords);
    uint base_off = (257u * bits_x2) >> 1u;
    uint o1 = ((258u * bits_x2) >> 1u) - base_off;
    uint o2 = ((259u * bits_x2) >> 1u) - base_off;
    uint o3 = ((260u * bits_x2) >> 1u) - base_off;
    uint o4 = ((261u * bits_x2) >> 1u) - base_off;
    uint o5 = ((262u * bits_x2) >> 1u) - base_off;
    uint o6 = ((263u * bits_x2) >> 1u) - base_off;
    uint o7 = ((264u * bits_x2) >> 1u) - base_off;

    ulong row_stride = ulong(tiles_n) * ulong(nwords);
    device const uint* tptr = tbase + (ulong(tk_start) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
    for (uint tk = tk_start; tk < tk_end; ++tk, tptr += row_stride) {
        uint kbase = tk * 16u;
        half2 x01 = *reinterpret_cast<device const half2*>(xm + kbase + r0);
        half2 x23 = *reinterpret_cast<device const half2*>(xm + kbase + r0 + 8u);
        float4 xv = float4(float(x01.x), float(x01.y), float(x23.x), float(x23.y));
        half4 w_lo, w_hi;
        exl3_dq8_shfl(tptr, lane, bits_x2, nwords, align, inv,
                      w0i, w1i, w2i, w3i, o1, o2, o3, o4, o5, o6, o7, w_lo, w_hi);
        acc_lo += dot(xv, float4(w_lo));
        acc_hi += dot(xv, float4(w_hi));
    }
}

struct Exl3GemvParams {
    uint M;
    uint N;
    uint K;
};

kernel void exl3_gemv_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant Exl3GemvParams& p  [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint m = tgid.y;
    if (m >= p.M || n_blk * 128u >= p.N) return;

    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint nwords = kBitsX2 * 4u;
    uint c0 = lane >> 2u;
    device const half* xm = xh + ulong(m) * ulong(p.K);

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        exl3_gemv_kloop_f16(xm, trellis, tiles_n, tn, 0u, tiles_k, kBitsX2, nwords, lane, acc_lo, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    threadgroup float s_yh[128];
    if ((lane & 3u) == 0u) {
        s_yh[sg_id * 16u + c0] = acc_lo;
        s_yh[sg_id * 16u + c0 + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint n0 = n_blk * 128u + lane * 4u;
        float v0 = s_yh[lane * 4u + 0u];
        float v1 = s_yh[lane * 4u + 1u];
        float v2 = s_yh[lane * 4u + 2u];
        float v3 = s_yh[lane * 4u + 3u];
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        if (n0 < p.N) {
            half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
            *reinterpret_cast<device float4*>(y + ulong(m) * ulong(p.N) + ulong(n0)) =
                float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
        }
    }
}

kernel void exl3_gemm_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device float* yh            [[buffer(2)]],
    constant Exl3GemvParams& p  [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    uint tiles_n = p.N >> 4u;
    uint nwords = kBitsX2 * 4u;
    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;
    uint rows[8] = {r0, r0 + 1u, r0 + 8u, r0 + 9u, r0, r0 + 1u, r0 + 8u, r0 + 9u};
    uint cols[8] = {c0, c0, c0, c0, c0 + 8u, c0 + 8u, c0 + 8u, c0 + 8u};

    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];

#if __METAL_VERSION__ >= 400
    auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sA, extents<int32_t, 32, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sB, extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }
#else
    simdgroup_float8x8 acc[2][4];
    for (uint ri = 0u; ri < 2u; ++ri) {
        for (uint ci = 0u; ci < 4u; ++ci) {
            acc[ri][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
#endif

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 32u * 8u; idx += 128u) {
            uint mr = idx >> 3u;
            uint kc = (idx & 7u) * 4u;
            uint gm = m0 + mr;
            uint gk = k0 + kc;
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + mr * 32u + kc);
            if (gm < p.M && gk < p.K) {
                *da = *reinterpret_cast<device const half4*>(xh + ulong(gm) * ulong(p.K) + ulong(gk));
            } else {
                *da = half4(0.0h);
            }
        }

        uint tn_local = sg_id;
        uint tn = (n0 >> 4u) + tn_local;
        uint b0 = (((lane * 8u + 257u) * kBitsX2) >> 1u) - 16u;
        uint i0 = b0 >> 5u;
        uint align = b0 & 31u;
        uint inv = (32u - align) & 31u;
        uint w0i = exl3_wrap_idx(i0, nwords);
        uint w1i = exl3_wrap_idx(i0 + 1u, nwords);
        uint w2i = exl3_wrap_idx(i0 + 2u, nwords);
        uint w3i = exl3_wrap_idx(i0 + 3u, nwords);
        uint base_off = (257u * kBitsX2) >> 1u;
        uint o1 = ((258u * kBitsX2) >> 1u) - base_off;
        uint o2 = ((259u * kBitsX2) >> 1u) - base_off;
        uint o3 = ((260u * kBitsX2) >> 1u) - base_off;
        uint o4 = ((261u * kBitsX2) >> 1u) - base_off;
        uint o5 = ((262u * kBitsX2) >> 1u) - base_off;
        uint o6 = ((263u * kBitsX2) >> 1u) - base_off;
        uint o7 = ((264u * kBitsX2) >> 1u) - base_off;
        for (uint ksub = 0u; ksub < 2u; ++ksub) {
            uint tk = (k0 >> 4u) + ksub;
            if (tn < tiles_n && tk * 16u < p.K) {
                device const uint* tptr = trellis + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
                half4 w_lo, w_hi;
                exl3_dq8_shfl(tptr, lane, kBitsX2, nwords, align, inv,
                              w0i, w1i, w2i, w3i, o1, o2, o3, o4, o5, o6, o7, w_lo, w_hi);
                uint kb = ksub * 16u;
                uint nb = tn_local * 16u;
                sB[(kb + rows[0]) * 64u + nb + cols[0]] = w_lo.x;
                sB[(kb + rows[1]) * 64u + nb + cols[1]] = w_lo.y;
                sB[(kb + rows[2]) * 64u + nb + cols[2]] = w_lo.z;
                sB[(kb + rows[3]) * 64u + nb + cols[3]] = w_lo.w;
                sB[(kb + rows[4]) * 64u + nb + cols[4]] = w_hi.x;
                sB[(kb + rows[5]) * 64u + nb + cols[5]] = w_hi.y;
                sB[(kb + rows[6]) * 64u + nb + cols[6]] = w_hi.z;
                sB[(kb + rows[7]) * 64u + nb + cols[7]] = w_hi.w;
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    sB[(ksub * 16u + rows[j]) * 64u + tn_local * 16u + cols[j]] = 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
        op.run(tA, tB, cOut);
#else
        uint sg_r = (sg_id >> 1u) * 16u;
        uint sg_c = (sg_id & 1u) * 32u;
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, sA + (sg_r + 0u) * 32u + ks, 32u);
            simdgroup_load(a1, sA + (sg_r + 8u) * 32u + ks, 32u);
            for (uint ci = 0u; ci < 4u; ++ci) {
                simdgroup_half8x8 b0;
                simdgroup_load(b0, sB + ks * 64u + sg_c + ci * 8u, 64u);
                simdgroup_multiply_accumulate(acc[0][ci], a0, b0, acc[0][ci]);
                simdgroup_multiply_accumulate(acc[1][ci], a1, b0, acc[1][ci]);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if __METAL_VERSION__ >= 400
    threadgroup float sC[32 * 64];
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            sC[uint(idx[1]) * 64u + uint(idx[0])] = cOut[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32u * 64u; i += 128u) {
        uint mr = i >> 6u;
        uint nc = i & 63u;
        uint gm = m0 + mr;
        uint gn = n0 + nc;
        if (gm < p.M && gn < p.N) {
            yh[ulong(gm) * ulong(p.N) + ulong(gn)] = sC[i];
        }
    }
#else
    threadgroup float sC[32 * 64];
    uint sg_r = (sg_id >> 1u) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;
    for (uint ri = 0u; ri < 2u; ++ri) {
        for (uint ci = 0u; ci < 4u; ++ci) {
            simdgroup_store(acc[ri][ci], sC + (sg_r + ri * 8u) * 64u + sg_c + ci * 8u, 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32u * 64u; i += 128u) {
        uint mr = i >> 6u;
        uint nc = i & 63u;
        uint gm = m0 + mr;
        uint gn = n0 + nc;
        if (gm < p.M && gn < p.N) {
            yh[ulong(gm) * ulong(p.N) + ulong(gn)] = sC[i];
        }
    }
#endif
}

struct Exl3GroupedParams {
    uint M;
    uint groups;
    uint N;
    uint K;
    uint group_stride_words;
};

kernel void exl3_grouped_hadamard128_pre_f32_to_f16(
    device const float* x       [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device half* xh             [[buffer(2)]],
    constant Exl3GroupedParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint mg = tgid.y;
    uint total_mg = p.M * p.groups;
    uint k0 = blk * 128u + lane * 4u;
    if (mg >= total_mg || k0 >= p.K) return;
    uint g = mg % p.groups;
    ulong off = ulong(mg) * ulong(p.K) + ulong(k0);
    float4 xv = *reinterpret_cast<device const float4*>(x + off);
    half4 sv = *reinterpret_cast<device const half4*>(suh + ulong(g) * ulong(p.K) + ulong(k0));
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_grouped_gemv_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant Exl3GroupedParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint mg = tgid.y;
    uint total_mg = p.M * p.groups;
    if (mg >= total_mg || n_blk * 128u >= p.N) return;
    uint g = mg % p.groups;

    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint nwords = kBitsX2 * 4u;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(mg) * ulong(p.K);
    device const uint* tbase = trellis + ulong(g) * ulong(p.group_stride_words);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, kBitsX2, nwords, lane, acc_lo, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    threadgroup float s_yh[128];
    if ((lane & 3u) == 0u) {
        s_yh[sg_id * 16u + c0] = acc_lo;
        s_yh[sg_id * 16u + c0 + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint n0 = n_blk * 128u + lane * 4u;
        float v0 = s_yh[lane * 4u + 0u];
        float v1 = s_yh[lane * 4u + 1u];
        float v2 = s_yh[lane * 4u + 2u];
        float v3 = s_yh[lane * 4u + 3u];
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        if (n0 < p.N) {
            half4 sv = *reinterpret_cast<device const half4*>(svh + ulong(g) * ulong(p.N) + ulong(n0));
            *reinterpret_cast<device float4*>(y + ulong(mg) * ulong(p.N) + ulong(n0)) =
                float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
        }
    }
}

struct Exl3MoeParams {
    uint T;
    uint top_k;
    uint N;
    uint K;
    uint e_start;
    uint e_count;
    uint stride_words;
    float clamp_val;
};

kernel void exl3_moe_hadamard128_pre_f32_to_f16(
    device const float* x       [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device const int* topk_ids  [[buffer(2)]],
    device half* xh             [[buffer(3)]],
    constant Exl3MoeParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint total_slots = p.T * p.top_k;
    uint k0 = blk * 128u + lane * 4u;
    if (slot >= total_slots || k0 >= p.K) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint t = slot / p.top_k;
    float4 xv = *reinterpret_cast<device const float4*>(x + ulong(t) * ulong(p.K) + ulong(k0));
    half4 sv = *reinterpret_cast<device const half4*>(suh + ulong(le) * ulong(p.K) + ulong(k0));
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + ulong(slot) * ulong(p.K) + ulong(k0)) =
        half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_moe_slot_hadamard128_pre_f32_to_f16(
    device const float* act     [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device const int* topk_ids  [[buffer(2)]],
    device half* xh             [[buffer(3)]],
    constant Exl3MoeParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint total_slots = p.T * p.top_k;
    uint k0 = blk * 128u + lane * 4u;
    if (slot >= total_slots || k0 >= p.K) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    ulong off = ulong(slot) * ulong(p.K) + ulong(k0);
    float4 xv = *reinterpret_cast<device const float4*>(act + off);
    half4 sv = *reinterpret_cast<device const half4*>(suh + ulong(le) * ulong(p.K) + ulong(k0));
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_moe_slot_hadamard128_pre_f32_to_f16_var(
    device const float* act        [[buffer(0)]],
    device const half* suh         [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device half* xh                [[buffer(3)]],
    constant Exl3MoeParams& p      [[buffer(4)]],
    device const uint* exp_inter   [[buffer(5)]],
    device const ulong* exp_ioff   [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint total_slots = p.T * p.top_k;
    uint k0 = blk * 128u + lane * 4u;
    if (slot >= total_slots || k0 >= p.K) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint K_e = exp_inter[le];
    if (k0 >= K_e) return;
    ulong off = ulong(slot) * ulong(p.K) + ulong(k0);
    float4 xv = *reinterpret_cast<device const float4*>(act + off);
    half4 sv = *reinterpret_cast<device const half4*>(suh + exp_ioff[le] + ulong(k0));
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_moe_gemv_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device const int* topk_ids  [[buffer(3)]],
    device float* y             [[buffer(4)]],
    constant Exl3MoeParams& p   [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint nwords = kBitsX2 * 4u;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = trellis + ulong(le) * ulong(p.stride_words);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, kBitsX2, nwords, lane, acc_lo, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    threadgroup float s_yh[128];
    if ((lane & 3u) == 0u) {
        s_yh[sg_id * 16u + c0] = acc_lo;
        s_yh[sg_id * 16u + c0 + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint n0 = n_blk * 128u + lane * 4u;
        float v0 = s_yh[lane * 4u + 0u];
        float v1 = s_yh[lane * 4u + 1u];
        float v2 = s_yh[lane * 4u + 2u];
        float v3 = s_yh[lane * 4u + 3u];
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        if (n0 < p.N) {
            half4 sv = *reinterpret_cast<device const half4*>(svh + ulong(le) * ulong(p.N) + ulong(n0));
            *reinterpret_cast<device float4*>(y + ulong(slot) * ulong(p.N) + ulong(n0)) =
                float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
        }
    }
}

kernel void exl3_moe_down_reduce_accum(
    device const float* slot_out [[buffer(0)]],
    device const int* topk_ids   [[buffer(1)]],
    device const float* topk_w   [[buffer(2)]],
    device float* out_hidden     [[buffer(3)]],
    constant Exl3MoeParams& p    [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.N || t >= p.T) return;
    float acc = out_hidden[ulong(t) * ulong(p.N) + ulong(d)];
    for (uint k = 0u; k < p.top_k; ++k) {
        uint slot = t * p.top_k + k;
        int eid = topk_ids[slot];
        if (eid >= int(p.e_start) && eid < int(p.e_start + p.e_count)) {
            acc = fma(topk_w[slot], slot_out[ulong(slot) * ulong(p.N) + ulong(d)], acc);
        }
    }
    out_hidden[ulong(t) * ulong(p.N) + ulong(d)] = acc;
}

inline float exl3_clamped_relu2(float x, float scale) {
    if (x <= 0.0f) return 0.0f;
    if (scale <= 0.0f) return x * x;
    float c = scale * tanh(min(x / scale, 20.0f));
    float cb = float(bfloat(c));
    return cb * cb;
}

struct Exl3LinearBf16Params {
    uint M;
    uint N;
    uint K;
    float clamp_scale;
};

struct Exl3HadamardPostBf16Params {
    uint M;
    uint K;
    float clamp_scale;
};

kernel void exl3_hadamard128_pre_bf16_to_f16(
    device const bfloat* x      [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device half* xh             [[buffer(2)]],
    constant Exl3HadamardParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint k0 = blk * 128u + lane * 4u;
    if (m >= p.M || k0 >= p.K) return;
    ulong off = ulong(m) * ulong(p.K) + ulong(k0);
    half4 sv = *reinterpret_cast<device const half4*>(suh + k0);
    float v0 = float(x[off + 0ul]) * float(sv.x);
    float v1 = float(x[off + 1ul]) * float(sv.y);
    float v2 = float(x[off + 2ul]) * float(sv.z);
    float v3 = float(x[off + 3ul]) * float(sv.w);
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_hadamard128_post_f32_to_bf16(
    device const float* yh      [[buffer(0)]],
    device const half* svh      [[buffer(1)]],
    device bfloat* y            [[buffer(2)]],
    constant Exl3HadamardPostBf16Params& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (m >= p.M || n0 >= p.K) return;
    ulong off = ulong(m) * ulong(p.K) + ulong(n0);
    float4 yv = *reinterpret_cast<device const float4*>(yh + off);
    float v0 = yv.x;
    float v1 = yv.y;
    float v2 = yv.z;
    float v3 = yv.w;
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
    float o0 = v0 * float(sv.x);
    float o1 = v1 * float(sv.y);
    float o2 = v2 * float(sv.z);
    float o3 = v3 * float(sv.w);
    if (p.clamp_scale > 0.0f) {
        o0 = exl3_clamped_relu2(o0, p.clamp_scale);
        o1 = exl3_clamped_relu2(o1, p.clamp_scale);
        o2 = exl3_clamped_relu2(o2, p.clamp_scale);
        o3 = exl3_clamped_relu2(o3, p.clamp_scale);
    }
    y[off + 0ul] = bfloat(o0);
    y[off + 1ul] = bfloat(o1);
    y[off + 2ul] = bfloat(o2);
    y[off + 3ul] = bfloat(o3);
}

kernel void exl3_gemv_from_xh_f16_to_bf16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device bfloat* y            [[buffer(3)]],
    constant Exl3LinearBf16Params& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint m = tgid.y;
    if (m >= p.M || n_blk * 128u >= p.N) return;

    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint nwords = kBitsX2 * 4u;
    uint c0 = lane >> 2u;
    device const half* xm = xh + ulong(m) * ulong(p.K);

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        exl3_gemv_kloop_f16(xm, trellis, tiles_n, tn, 0u, tiles_k, kBitsX2, nwords, lane, acc_lo, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    threadgroup float s_yh[128];
    if ((lane & 3u) == 0u) {
        s_yh[sg_id * 16u + c0] = acc_lo;
        s_yh[sg_id * 16u + c0 + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint n0 = n_blk * 128u + lane * 4u;
        float v0 = s_yh[lane * 4u + 0u];
        float v1 = s_yh[lane * 4u + 1u];
        float v2 = s_yh[lane * 4u + 2u];
        float v3 = s_yh[lane * 4u + 3u];
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        if (n0 < p.N) {
            half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
            float o0 = v0 * float(sv.x);
            float o1 = v1 * float(sv.y);
            float o2 = v2 * float(sv.z);
            float o3 = v3 * float(sv.w);
            if (p.clamp_scale > 0.0f) {
                o0 = exl3_clamped_relu2(o0, p.clamp_scale);
                o1 = exl3_clamped_relu2(o1, p.clamp_scale);
                o2 = exl3_clamped_relu2(o2, p.clamp_scale);
                o3 = exl3_clamped_relu2(o3, p.clamp_scale);
            }
            ulong yoff = ulong(m) * ulong(p.N) + ulong(n0);
            y[yoff + 0ul] = bfloat(o0);
            y[yoff + 1ul] = bfloat(o1);
            y[yoff + 2ul] = bfloat(o2);
            y[yoff + 3ul] = bfloat(o3);
        }
    }
}

kernel void exl3_moe_hadamard128_pre_bf16_to_f16(
    device const bfloat* x      [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device const int* topk_ids  [[buffer(2)]],
    device half* xh             [[buffer(3)]],
    constant Exl3MoeParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint total_slots = p.T * p.top_k;
    uint k0 = blk * 128u + lane * 4u;
    if (slot >= total_slots || k0 >= p.K) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint t = slot / p.top_k;
    ulong xoff = ulong(t) * ulong(p.K) + ulong(k0);
    half4 sv = *reinterpret_cast<device const half4*>(suh + ulong(le) * ulong(p.K) + ulong(k0));
    float v0 = float(x[xoff + 0ul]) * float(sv.x);
    float v1 = float(x[xoff + 1ul]) * float(sv.y);
    float v2 = float(x[xoff + 2ul]) * float(sv.z);
    float v3 = float(x[xoff + 3ul]) * float(sv.w);
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + ulong(slot) * ulong(p.K) + ulong(k0)) =
        half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_moe_gemv_from_xh_f16_clamped_relu2(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device const int* topk_ids  [[buffer(3)]],
    device float* y             [[buffer(4)]],
    constant Exl3MoeParams& p   [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint nwords = kBitsX2 * 4u;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = trellis + ulong(le) * ulong(p.stride_words);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, kBitsX2, nwords, lane, acc_lo, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    threadgroup float s_yh[128];
    if ((lane & 3u) == 0u) {
        s_yh[sg_id * 16u + c0] = acc_lo;
        s_yh[sg_id * 16u + c0 + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint n0 = n_blk * 128u + lane * 4u;
        float v0 = s_yh[lane * 4u + 0u];
        float v1 = s_yh[lane * 4u + 1u];
        float v2 = s_yh[lane * 4u + 2u];
        float v3 = s_yh[lane * 4u + 3u];
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        if (n0 < p.N) {
            half4 sv = *reinterpret_cast<device const half4*>(svh + ulong(le) * ulong(p.N) + ulong(n0));
            *reinterpret_cast<device float4*>(y + ulong(slot) * ulong(p.N) + ulong(n0)) = float4(
                exl3_clamped_relu2(v0 * float(sv.x), p.clamp_val),
                exl3_clamped_relu2(v1 * float(sv.y), p.clamp_val),
                exl3_clamped_relu2(v2 * float(sv.z), p.clamp_val),
                exl3_clamped_relu2(v3 * float(sv.w), p.clamp_val));
        }
    }
}

kernel void exl3_moe_gemv_from_xh_f16_mixed(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const int* topk_ids     [[buffer(3)]],
    device float* y                [[buffer(4)]],
    constant Exl3MoeParams& p      [[buffer(5)]],
    device const uchar* exp_bx2    [[buffer(6)]],
    device const ulong* exp_off    [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint bx2 = uint(exp_bx2[le]);
    uint nwords = bx2 * 4u;
    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, bx2, nwords, lane, acc_lo, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    threadgroup float s_yh[128];
    if ((lane & 3u) == 0u) {
        s_yh[sg_id * 16u + c0] = acc_lo;
        s_yh[sg_id * 16u + c0 + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint n0 = n_blk * 128u + lane * 4u;
        float v0 = s_yh[lane * 4u + 0u];
        float v1 = s_yh[lane * 4u + 1u];
        float v2 = s_yh[lane * 4u + 2u];
        float v3 = s_yh[lane * 4u + 3u];
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        if (n0 < p.N) {
            half4 sv = *reinterpret_cast<device const half4*>(svh + ulong(le) * ulong(p.N) + ulong(n0));
            *reinterpret_cast<device float4*>(y + ulong(slot) * ulong(p.N) + ulong(n0)) =
                float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
        }
    }
}

kernel void exl3_moe_gemv_from_xh_f16_clamped_relu2_mixed(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const int* topk_ids     [[buffer(3)]],
    device float* y                [[buffer(4)]],
    constant Exl3MoeParams& p      [[buffer(5)]],
    device const uchar* exp_bx2    [[buffer(6)]],
    device const ulong* exp_off    [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint bx2 = uint(exp_bx2[le]);
    uint nwords = bx2 * 4u;
    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, bx2, nwords, lane, acc_lo, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    threadgroup float s_yh[128];
    if ((lane & 3u) == 0u) {
        s_yh[sg_id * 16u + c0] = acc_lo;
        s_yh[sg_id * 16u + c0 + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint n0 = n_blk * 128u + lane * 4u;
        float v0 = s_yh[lane * 4u + 0u];
        float v1 = s_yh[lane * 4u + 1u];
        float v2 = s_yh[lane * 4u + 2u];
        float v3 = s_yh[lane * 4u + 3u];
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        if (n0 < p.N) {
            half4 sv = *reinterpret_cast<device const half4*>(svh + ulong(le) * ulong(p.N) + ulong(n0));
            *reinterpret_cast<device float4*>(y + ulong(slot) * ulong(p.N) + ulong(n0)) = float4(
                exl3_clamped_relu2(v0 * float(sv.x), p.clamp_val),
                exl3_clamped_relu2(v1 * float(sv.y), p.clamp_val),
                exl3_clamped_relu2(v2 * float(sv.z), p.clamp_val),
                exl3_clamped_relu2(v3 * float(sv.w), p.clamp_val));
        }
    }
}

kernel void exl3_moe_gemv_from_xh_f16_var(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const int* topk_ids     [[buffer(3)]],
    device float* y                [[buffer(4)]],
    constant Exl3MoeParams& p      [[buffer(5)]],
    device const uchar* exp_bx2    [[buffer(6)]],
    device const ulong* exp_off    [[buffer(7)]],
    device const uint* exp_inter   [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint bx2 = uint(exp_bx2[le]);
    uint nwords = bx2 * 4u;
    uint K_e = exp_inter[le];
    uint tiles_k = K_e >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, bx2, nwords, lane, acc_lo, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    threadgroup float s_yh[128];
    if ((lane & 3u) == 0u) {
        s_yh[sg_id * 16u + c0] = acc_lo;
        s_yh[sg_id * 16u + c0 + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint n0 = n_blk * 128u + lane * 4u;
        float v0 = s_yh[lane * 4u + 0u];
        float v1 = s_yh[lane * 4u + 1u];
        float v2 = s_yh[lane * 4u + 2u];
        float v3 = s_yh[lane * 4u + 3u];
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        if (n0 < p.N) {
            half4 sv = *reinterpret_cast<device const half4*>(svh + ulong(le) * ulong(p.N) + ulong(n0));
            *reinterpret_cast<device float4*>(y + ulong(slot) * ulong(p.N) + ulong(n0)) =
                float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
        }
    }
}

kernel void exl3_moe_gemv_from_xh_f16_clamped_relu2_var(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const int* topk_ids     [[buffer(3)]],
    device float* y                [[buffer(4)]],
    constant Exl3MoeParams& p      [[buffer(5)]],
    device const uchar* exp_bx2    [[buffer(6)]],
    device const ulong* exp_off    [[buffer(7)]],
    device const uint* exp_inter   [[buffer(8)]],
    device const ulong* exp_ioff   [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint N_e = exp_inter[le];
    if (n_blk * 128u >= N_e) return;

    uint bx2 = uint(exp_bx2[le]);
    uint nwords = bx2 * 4u;
    uint tiles_k = p.K >> 4u;
    uint tiles_n = N_e >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, bx2, nwords, lane, acc_lo, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    threadgroup float s_yh[128];
    if ((lane & 3u) == 0u) {
        s_yh[sg_id * 16u + c0] = acc_lo;
        s_yh[sg_id * 16u + c0 + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint n0 = n_blk * 128u + lane * 4u;
        float v0 = s_yh[lane * 4u + 0u];
        float v1 = s_yh[lane * 4u + 1u];
        float v2 = s_yh[lane * 4u + 2u];
        float v3 = s_yh[lane * 4u + 3u];
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        if (n0 < N_e) {
            half4 sv = *reinterpret_cast<device const half4*>(svh + exp_ioff[le] + ulong(n0));
            *reinterpret_cast<device float4*>(y + ulong(slot) * ulong(p.N) + ulong(n0)) = float4(
                exl3_clamped_relu2(v0 * float(sv.x), p.clamp_val),
                exl3_clamped_relu2(v1 * float(sv.y), p.clamp_val),
                exl3_clamped_relu2(v2 * float(sv.z), p.clamp_val),
                exl3_clamped_relu2(v3 * float(sv.w), p.clamp_val));
        }
    }
}

kernel void exl3_moe_down_reduce_to_bf16(
    device const float* slot_out [[buffer(0)]],
    device const int* topk_ids   [[buffer(1)]],
    device const float* topk_w   [[buffer(2)]],
    device bfloat* out_hidden    [[buffer(3)]],
    constant Exl3MoeParams& p    [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.N || t >= p.T) return;
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint slot = t * p.top_k + k;
        int eid = topk_ids[slot];
        if (eid >= int(p.e_start) && eid < int(p.e_start + p.e_count)) {
            acc = fma(topk_w[slot], slot_out[ulong(slot) * ulong(p.N) + ulong(d)], acc);
        }
    }
    out_hidden[ulong(t) * ulong(p.N) + ulong(d)] = bfloat(acc);
}


struct Exl3SplitKParams {
    uint M;
    uint N;
    uint K;
    uint split_k;
    float clamp_scale;
};

kernel void exl3_gemv_splitk_m1_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device float* yh_partial    [[buffer(2)]],
    constant Exl3SplitKParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    uint sk = tgid.z;
    if (tn >= tiles_n || sk >= p.split_k) return;

    uint nwords = kBitsX2 * 4u;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);
    uint c0 = lane >> 2u;

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;
    if (tk_start < tk_end) {
        exl3_gemv_kloop_f16(xh, trellis, tiles_n, tn, tk_start, tk_end, kBitsX2, nwords, lane, acc_lo, acc_hi);
    }
    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        ulong out_off = ulong(sk) * ulong(p.N) + ulong(tn * 16u);
        yh_partial[out_off + c0] = acc_lo;
        yh_partial[out_off + c0 + 8u] = acc_hi;
    }
}

kernel void exl3_gemv_splitk_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device float* yh_partial    [[buffer(2)]],
    constant Exl3SplitKParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    uint sk = tgid.z;
    if (tn >= tiles_n || sk >= p.split_k) return;

    uint nwords = kBitsX2 * 4u;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);
    uint c0 = lane >> 2u;

    uint r0 = (lane & 3u) * 2u;
    uint b0 = (((lane * 8u + 257u) * kBitsX2) >> 1u) - 16u;
    uint i0 = b0 >> 5u;
    uint align = b0 & 31u;
    uint inv = (32u - align) & 31u;
    uint w0i = exl3_wrap_idx(i0, nwords);
    uint w1i = exl3_wrap_idx(i0 + 1u, nwords);
    uint w2i = exl3_wrap_idx(i0 + 2u, nwords);
    uint w3i = exl3_wrap_idx(i0 + 3u, nwords);
    uint base_off = (257u * kBitsX2) >> 1u;
    uint o1 = ((258u * kBitsX2) >> 1u) - base_off;
    uint o2 = ((259u * kBitsX2) >> 1u) - base_off;
    uint o3 = ((260u * kBitsX2) >> 1u) - base_off;
    uint o4 = ((261u * kBitsX2) >> 1u) - base_off;
    uint o5 = ((262u * kBitsX2) >> 1u) - base_off;
    uint o6 = ((263u * kBitsX2) >> 1u) - base_off;
    uint o7 = ((264u * kBitsX2) >> 1u) - base_off;

    for (uint m_off = 0u; m_off < p.M; m_off += 4u) {
        uint tile_m = min(4u, p.M - m_off);
        float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
        float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;

        if (tk_start < tk_end) {
            ulong row_stride = ulong(tiles_n) * ulong(nwords);
            device const uint* tptr = trellis + (ulong(tk_start) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
            device const half* xm0 = xh + ulong(m_off + 0u) * ulong(p.K) + ulong(r0);
            device const half* xm1 = (tile_m > 1u) ? (xh + ulong(m_off + 1u) * ulong(p.K) + ulong(r0)) : xm0;
            device const half* xm2 = (tile_m > 2u) ? (xh + ulong(m_off + 2u) * ulong(p.K) + ulong(r0)) : xm0;
            device const half* xm3 = (tile_m > 3u) ? (xh + ulong(m_off + 3u) * ulong(p.K) + ulong(r0)) : xm0;
            for (uint tk = tk_start; tk < tk_end; ++tk, tptr += row_stride) {
                half4 w_lo, w_hi;
                exl3_dq8_shfl(tptr, lane, kBitsX2, nwords, align, inv,
                              w0i, w1i, w2i, w3i, o1, o2, o3, o4, o5, o6, o7, w_lo, w_hi);
                float4 wlo = float4(w_lo);
                float4 whi = float4(w_hi);
                uint kbase = tk * 16u;
                {
                    half2 a = *reinterpret_cast<device const half2*>(xm0 + kbase);
                    half2 b = *reinterpret_cast<device const half2*>(xm0 + kbase + 8u);
                    float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                    lo0 += dot(xv, wlo);
                    hi0 += dot(xv, whi);
                }
                if (tile_m > 1u) {
                    half2 a = *reinterpret_cast<device const half2*>(xm1 + kbase);
                    half2 b = *reinterpret_cast<device const half2*>(xm1 + kbase + 8u);
                    float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                    lo1 += dot(xv, wlo);
                    hi1 += dot(xv, whi);
                }
                if (tile_m > 2u) {
                    half2 a = *reinterpret_cast<device const half2*>(xm2 + kbase);
                    half2 b = *reinterpret_cast<device const half2*>(xm2 + kbase + 8u);
                    float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                    lo2 += dot(xv, wlo);
                    hi2 += dot(xv, whi);
                }
                if (tile_m > 3u) {
                    half2 a = *reinterpret_cast<device const half2*>(xm3 + kbase);
                    half2 b = *reinterpret_cast<device const half2*>(xm3 + kbase + 8u);
                    float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                    lo3 += dot(xv, wlo);
                    hi3 += dot(xv, whi);
                }
            }
        }

        lo0 += simd_shuffle_xor(lo0, 1); lo0 += simd_shuffle_xor(lo0, 2);
        hi0 += simd_shuffle_xor(hi0, 1); hi0 += simd_shuffle_xor(hi0, 2);
        if ((lane & 3u) == 0u) {
            ulong out_off = (ulong(sk) * ulong(p.M) + ulong(m_off + 0u)) * ulong(p.N) + ulong(tn * 16u);
            yh_partial[out_off + c0] = lo0;
            yh_partial[out_off + c0 + 8u] = hi0;
        }
        if (tile_m > 1u) {
            lo1 += simd_shuffle_xor(lo1, 1); lo1 += simd_shuffle_xor(lo1, 2);
            hi1 += simd_shuffle_xor(hi1, 1); hi1 += simd_shuffle_xor(hi1, 2);
            if ((lane & 3u) == 0u) {
                ulong out_off = (ulong(sk) * ulong(p.M) + ulong(m_off + 1u)) * ulong(p.N) + ulong(tn * 16u);
                yh_partial[out_off + c0] = lo1;
                yh_partial[out_off + c0 + 8u] = hi1;
            }
        }
        if (tile_m > 2u) {
            lo2 += simd_shuffle_xor(lo2, 1); lo2 += simd_shuffle_xor(lo2, 2);
            hi2 += simd_shuffle_xor(hi2, 1); hi2 += simd_shuffle_xor(hi2, 2);
            if ((lane & 3u) == 0u) {
                ulong out_off = (ulong(sk) * ulong(p.M) + ulong(m_off + 2u)) * ulong(p.N) + ulong(tn * 16u);
                yh_partial[out_off + c0] = lo2;
                yh_partial[out_off + c0 + 8u] = hi2;
            }
        }
        if (tile_m > 3u) {
            lo3 += simd_shuffle_xor(lo3, 1); lo3 += simd_shuffle_xor(lo3, 2);
            hi3 += simd_shuffle_xor(hi3, 1); hi3 += simd_shuffle_xor(hi3, 2);
            if ((lane & 3u) == 0u) {
                ulong out_off = (ulong(sk) * ulong(p.M) + ulong(m_off + 3u)) * ulong(p.N) + ulong(tn * 16u);
                yh_partial[out_off + c0] = lo3;
                yh_partial[out_off + c0 + 8u] = hi3;
            }
        }
    }
}

kernel void exl3_hadamard128_post_splitk_f32(
    device const float* yh_partial [[buffer(0)]],
    device const half* svh         [[buffer(1)]],
    device float* y                [[buffer(2)]],
    constant Exl3SplitKParams& p   [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (m >= p.M || blk * 128u >= p.N) return;
    float4 acc = float4(0.0f);
    ulong stride = ulong(p.M) * ulong(p.N);
    ulong base = ulong(m) * ulong(p.N) + ulong(n0);
    if (n0 < p.N) {
        for (uint sk = 0u; sk < p.split_k; ++sk) {
            acc += *reinterpret_cast<device const float4*>(yh_partial + ulong(sk) * stride + base);
        }
    }
    float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    if (n0 < p.N) {
        half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
        *reinterpret_cast<device float4*>(y + base) =
            float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
    }
}

kernel void exl3_hadamard128_post_splitk_f32_to_bf16(
    device const float* yh_partial [[buffer(0)]],
    device const half* svh         [[buffer(1)]],
    device bfloat* y               [[buffer(2)]],
    constant Exl3SplitKParams& p   [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (m >= p.M || blk * 128u >= p.N) return;
    float4 acc = float4(0.0f);
    ulong stride = ulong(p.M) * ulong(p.N);
    ulong base = ulong(m) * ulong(p.N) + ulong(n0);
    if (n0 < p.N) {
        for (uint sk = 0u; sk < p.split_k; ++sk) {
            acc += *reinterpret_cast<device const float4*>(yh_partial + ulong(sk) * stride + base);
        }
    }
    float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
    exl3_fwht128_f4(v0, v1, v2, v3, lane);
    if (n0 < p.N) {
        half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
        float o0 = v0 * float(sv.x);
        float o1 = v1 * float(sv.y);
        float o2 = v2 * float(sv.z);
        float o3 = v3 * float(sv.w);
        if (p.clamp_scale > 0.0f) {
            o0 = exl3_clamped_relu2(o0, p.clamp_scale);
            o1 = exl3_clamped_relu2(o1, p.clamp_scale);
            o2 = exl3_clamped_relu2(o2, p.clamp_scale);
            o3 = exl3_clamped_relu2(o3, p.clamp_scale);
        }
        y[base + 0ul] = bfloat(o0);
        y[base + 1ul] = bfloat(o1);
        y[base + 2ul] = bfloat(o2);
        y[base + 3ul] = bfloat(o3);
    }
}

struct Exl3MoeSplitKParams {
    uint T;
    uint top_k;
    uint N;
    uint K;
    uint e_start;
    uint e_count;
    uint stride_words;
    uint split_k;
    float clamp_val;
};

kernel void exl3_moe_gemv_splitk_from_xh_f16(
    device const half* xh          [[buffer(0)]],
    device const uint* trellis     [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device float* yh_partial       [[buffer(3)]],
    constant Exl3MoeSplitKParams& p [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint total_slots = p.T * p.top_k;
    uint slot = tgid.y;
    uint sk = tgid.z;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    if (slot >= total_slots || sk >= p.split_k || tn >= tiles_n) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint tiles_k = p.K >> 4u;
    uint nwords = kBitsX2 * 4u;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = trellis + ulong(le) * ulong(p.stride_words);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;
    if (tk_start < tk_end) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, tk_start, tk_end, kBitsX2, nwords, lane, acc_lo, acc_hi);
    }
    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        ulong out_off = (ulong(sk) * ulong(total_slots) + ulong(slot)) * ulong(p.N) + ulong(tn * 16u);
        yh_partial[out_off + c0] = acc_lo;
        yh_partial[out_off + c0 + 8u] = acc_hi;
    }
}

kernel void exl3_moe_gemv_splitk_from_xh_f16_mixed(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device float* yh_partial       [[buffer(3)]],
    constant Exl3MoeSplitKParams& p [[buffer(4)]],
    device const uchar* exp_bx2    [[buffer(5)]],
    device const ulong* exp_off    [[buffer(6)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint total_slots = p.T * p.top_k;
    uint slot = tgid.y;
    uint sk = tgid.z;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    if (slot >= total_slots || sk >= p.split_k || tn >= tiles_n) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint bx2 = uint(exp_bx2[le]);
    uint nwords = bx2 * 4u;
    uint tiles_k = p.K >> 4u;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;
    if (tk_start < tk_end) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, tk_start, tk_end, bx2, nwords, lane, acc_lo, acc_hi);
    }
    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        ulong out_off = (ulong(sk) * ulong(total_slots) + ulong(slot)) * ulong(p.N) + ulong(tn * 16u);
        yh_partial[out_off + c0] = acc_lo;
        yh_partial[out_off + c0 + 8u] = acc_hi;
    }
}

kernel void exl3_moe_gemv_splitk_from_xh_f16_var(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device float* yh_partial       [[buffer(3)]],
    constant Exl3MoeSplitKParams& p [[buffer(4)]],
    device const uchar* exp_bx2    [[buffer(5)]],
    device const ulong* exp_off    [[buffer(6)]],
    device const uint* exp_inter   [[buffer(7)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint total_slots = p.T * p.top_k;
    uint slot = tgid.y;
    uint sk = tgid.z;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    if (slot >= total_slots || sk >= p.split_k || tn >= tiles_n) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint bx2 = uint(exp_bx2[le]);
    uint nwords = bx2 * 4u;
    uint K_e = exp_inter[le];
    uint tiles_k = K_e >> 4u;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;
    if (tk_start < tk_end) {
        exl3_gemv_kloop_f16(xm, tbase, tiles_n, tn, tk_start, tk_end, bx2, nwords, lane, acc_lo, acc_hi);
    }
    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        ulong out_off = (ulong(sk) * ulong(total_slots) + ulong(slot)) * ulong(p.N) + ulong(tn * 16u);
        yh_partial[out_off + c0] = acc_lo;
        yh_partial[out_off + c0 + 8u] = acc_hi;
    }
}

kernel void exl3_moe_w2_post_splitk_reduce_bf16(
    device const float* yh_partial [[buffer(0)]],
    device const half* svh         [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device const float* topk_w     [[buffer(3)]],
    device bfloat* out_hidden      [[buffer(4)]],
    constant Exl3MoeSplitKParams& p [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint t = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (t >= p.T || n0 >= p.N) return;

    uint total_slots = p.T * p.top_k;
    ulong sk_stride = ulong(total_slots) * ulong(p.N);
    float4 out_acc = float4(0.0f);

    for (uint k = 0u; k < p.top_k; ++k) {
        uint slot = t * p.top_k + k;
        int eid = topk_ids[slot];
        if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) continue;
        uint le = uint(eid) - p.e_start;
        ulong base = ulong(slot) * ulong(p.N) + ulong(n0);
        float4 acc = float4(0.0f);
        for (uint sk = 0u; sk < p.split_k; ++sk) {
            acc += *reinterpret_cast<device const float4*>(yh_partial + ulong(sk) * sk_stride + base);
        }
        float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
        exl3_fwht128_f4(v0, v1, v2, v3, lane);
        half4 sv = *reinterpret_cast<device const half4*>(svh + ulong(le) * ulong(p.N) + ulong(n0));
        float w = topk_w[slot];
        out_acc = fma(float4(w), float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w)), out_acc);
    }

    ulong out_off = ulong(t) * ulong(p.N) + ulong(n0);
    out_hidden[out_off + 0ul] = bfloat(out_acc.x);
    out_hidden[out_off + 1ul] = bfloat(out_acc.y);
    out_hidden[out_off + 2ul] = bfloat(out_acc.z);
    out_hidden[out_off + 3ul] = bfloat(out_acc.w);
}

struct Exl3MoeGroupedParams {
    uint T;
    uint top_k;
    uint E;
    uint N;
    uint K;
    uint stride_words;
    float clamp_val;
};

inline void exl3_moe_grouped_small_impl(
    device const half* xh,
    device const int* expert_offsets,
    device const int* sorted_pair_idx,
    device const int* active_experts,
    device const uint* active_count,
    device const uint* tbase,
    device const half* svh,
    device float* y,
    constant Exl3MoeGroupedParams& p,
    uint eid,
    uint bx2,
    bool apply_relu2,
    threadgroup float* s_yh,
    uint2 tgid,
    uint sg_id,
    uint lane,
    uint N_e,
    uint K_e,
    ulong svh_base_off)
{
    uint start = uint(expert_offsets[eid]);
    uint end = uint(expert_offsets[eid + 1u]);
    uint count = end - start;
    if (count == 0u) return;

    uint n_blk = tgid.x;
    if (n_blk * 128u >= N_e) return;

    uint tiles_k = K_e >> 4u;
    uint tiles_n = N_e >> 4u;
    uint tn = n_blk * 8u + sg_id;
    uint nwords = bx2 * 4u;
    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;

    uint b0 = (((lane * 8u + 257u) * bx2) >> 1u) - 16u;
    uint i0 = b0 >> 5u;
    uint align = b0 & 31u;
    uint inv = (32u - align) & 31u;
    uint w0i = exl3_wrap_idx(i0, nwords);
    uint w1i = exl3_wrap_idx(i0 + 1u, nwords);
    uint w2i = exl3_wrap_idx(i0 + 2u, nwords);
    uint w3i = exl3_wrap_idx(i0 + 3u, nwords);
    uint base_off = (257u * bx2) >> 1u;
    uint o1 = ((258u * bx2) >> 1u) - base_off;
    uint o2 = ((259u * bx2) >> 1u) - base_off;
    uint o3 = ((260u * bx2) >> 1u) - base_off;
    uint o4 = ((261u * bx2) >> 1u) - base_off;
    uint o5 = ((262u * bx2) >> 1u) - base_off;
    uint o6 = ((263u * bx2) >> 1u) - base_off;
    uint o7 = ((264u * bx2) >> 1u) - base_off;

    for (uint m_off = 0u; m_off < count; m_off += 4u) {
        uint tile_m = min(4u, count - m_off);
        uint s0 = uint(sorted_pair_idx[start + m_off + 0u]);
        uint s1 = (tile_m > 1u) ? uint(sorted_pair_idx[start + m_off + 1u]) : s0;
        uint s2 = (tile_m > 2u) ? uint(sorted_pair_idx[start + m_off + 2u]) : s0;
        uint s3 = (tile_m > 3u) ? uint(sorted_pair_idx[start + m_off + 3u]) : s0;
        float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
        float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;

        if (tn < tiles_n) {
            ulong row_stride = ulong(tiles_n) * ulong(nwords);
            device const uint* tptr = tbase + ulong(tn) * ulong(nwords);
            device const half* xm0 = xh + ulong(s0) * ulong(p.K) + ulong(r0);
            device const half* xm1 = xh + ulong(s1) * ulong(p.K) + ulong(r0);
            device const half* xm2 = xh + ulong(s2) * ulong(p.K) + ulong(r0);
            device const half* xm3 = xh + ulong(s3) * ulong(p.K) + ulong(r0);
            for (uint tk = 0u; tk < tiles_k; ++tk, tptr += row_stride) {
                half4 w_lo, w_hi;
                exl3_dq8_shfl(tptr, lane, bx2, nwords, align, inv,
                              w0i, w1i, w2i, w3i, o1, o2, o3, o4, o5, o6, o7, w_lo, w_hi);
                float4 wlo = float4(w_lo);
                float4 whi = float4(w_hi);
                uint kbase = tk * 16u;
                {
                    half2 a = *reinterpret_cast<device const half2*>(xm0 + kbase);
                    half2 b = *reinterpret_cast<device const half2*>(xm0 + kbase + 8u);
                    float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                    lo0 += dot(xv, wlo);
                    hi0 += dot(xv, whi);
                }
                if (tile_m > 1u) {
                    half2 a = *reinterpret_cast<device const half2*>(xm1 + kbase);
                    half2 b = *reinterpret_cast<device const half2*>(xm1 + kbase + 8u);
                    float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                    lo1 += dot(xv, wlo);
                    hi1 += dot(xv, whi);
                }
                if (tile_m > 2u) {
                    half2 a = *reinterpret_cast<device const half2*>(xm2 + kbase);
                    half2 b = *reinterpret_cast<device const half2*>(xm2 + kbase + 8u);
                    float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                    lo2 += dot(xv, wlo);
                    hi2 += dot(xv, whi);
                }
                if (tile_m > 3u) {
                    half2 a = *reinterpret_cast<device const half2*>(xm3 + kbase);
                    half2 b = *reinterpret_cast<device const half2*>(xm3 + kbase + 8u);
                    float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                    lo3 += dot(xv, wlo);
                    hi3 += dot(xv, whi);
                }
            }
        }

        lo0 += simd_shuffle_xor(lo0, 1); lo0 += simd_shuffle_xor(lo0, 2);
        hi0 += simd_shuffle_xor(hi0, 1); hi0 += simd_shuffle_xor(hi0, 2);
        if ((lane & 3u) == 0u) {
            s_yh[0u * 128u + sg_id * 16u + c0] = lo0;
            s_yh[0u * 128u + sg_id * 16u + c0 + 8u] = hi0;
        }
        if (tile_m > 1u) {
            lo1 += simd_shuffle_xor(lo1, 1); lo1 += simd_shuffle_xor(lo1, 2);
            hi1 += simd_shuffle_xor(hi1, 1); hi1 += simd_shuffle_xor(hi1, 2);
            if ((lane & 3u) == 0u) {
                s_yh[1u * 128u + sg_id * 16u + c0] = lo1;
                s_yh[1u * 128u + sg_id * 16u + c0 + 8u] = hi1;
            }
        }
        if (tile_m > 2u) {
            lo2 += simd_shuffle_xor(lo2, 1); lo2 += simd_shuffle_xor(lo2, 2);
            hi2 += simd_shuffle_xor(hi2, 1); hi2 += simd_shuffle_xor(hi2, 2);
            if ((lane & 3u) == 0u) {
                s_yh[2u * 128u + sg_id * 16u + c0] = lo2;
                s_yh[2u * 128u + sg_id * 16u + c0 + 8u] = hi2;
            }
        }
        if (tile_m > 3u) {
            lo3 += simd_shuffle_xor(lo3, 1); lo3 += simd_shuffle_xor(lo3, 2);
            hi3 += simd_shuffle_xor(hi3, 1); hi3 += simd_shuffle_xor(hi3, 2);
            if ((lane & 3u) == 0u) {
                s_yh[3u * 128u + sg_id * 16u + c0] = lo3;
                s_yh[3u * 128u + sg_id * 16u + c0 + 8u] = hi3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id < tile_m) {
            uint slot_out = (sg_id == 0u) ? s0 : ((sg_id == 1u) ? s1 : ((sg_id == 2u) ? s2 : s3));
            uint n0 = n_blk * 128u + lane * 4u;
            float v0 = s_yh[sg_id * 128u + lane * 4u + 0u];
            float v1 = s_yh[sg_id * 128u + lane * 4u + 1u];
            float v2 = s_yh[sg_id * 128u + lane * 4u + 2u];
            float v3 = s_yh[sg_id * 128u + lane * 4u + 3u];
            exl3_fwht128_f4(v0, v1, v2, v3, lane);
            if (n0 < N_e) {
                half4 sv = *reinterpret_cast<device const half4*>(svh + svh_base_off + ulong(n0));
                float o0 = v0 * float(sv.x);
                float o1 = v1 * float(sv.y);
                float o2 = v2 * float(sv.z);
                float o3 = v3 * float(sv.w);
                if (apply_relu2) {
                    o0 = exl3_clamped_relu2(o0, p.clamp_val);
                    o1 = exl3_clamped_relu2(o1, p.clamp_val);
                    o2 = exl3_clamped_relu2(o2, p.clamp_val);
                    o3 = exl3_clamped_relu2(o3, p.clamp_val);
                }
                *reinterpret_cast<device float4*>(y + ulong(slot_out) * ulong(p.N) + ulong(n0)) =
                    float4(o0, o1, o2, o3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void exl3_moe_grouped_impl(
    device const half* xh,
    device const int* expert_offsets,
    device const int* sorted_pair_idx,
    device const int* active_experts,
    device const uint* active_count,
    device const uint* tbase,
    device const half* svh,
    device float* y,
    constant Exl3MoeGroupedParams& p,
    uint eid,
    uint bx2,
    bool apply_relu2,
    threadgroup half* sA,
    threadgroup half* sB,
    threadgroup float* sC,
    uint2 tgid,
    uint tid,
    uint sg_id,
    uint lane,
    uint N_e,
    uint K_e,
    ulong svh_base_off)
{
    uint start = uint(expert_offsets[eid]);
    uint end = uint(expert_offsets[eid + 1u]);
    uint count = end - start;
    if (count == 0u) return;

    if (count <= 4u) {
        exl3_moe_grouped_small_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                                    tbase, svh, y, p, eid, bx2, apply_relu2, sC, tgid, sg_id, lane, N_e, K_e, svh_base_off);
        return;
    }

    uint n_blk = tgid.x;
    uint n0 = n_blk * 128u;
    if (n0 >= N_e) return;

    uint tiles_n = N_e >> 4u;
    uint nwords = bx2 * 4u;
    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;
    uint rows[8] = {r0, r0 + 1u, r0 + 8u, r0 + 9u, r0, r0 + 1u, r0 + 8u, r0 + 9u};
    uint cols[8] = {c0, c0, c0, c0, c0 + 8u, c0 + 8u, c0 + 8u, c0 + 8u};

    uint b0 = (((lane * 8u + 257u) * bx2) >> 1u) - 16u;
    uint i0 = b0 >> 5u;
    uint align = b0 & 31u;
    uint inv = (32u - align) & 31u;
    uint w0i = exl3_wrap_idx(i0, nwords);
    uint w1i = exl3_wrap_idx(i0 + 1u, nwords);
    uint w2i = exl3_wrap_idx(i0 + 2u, nwords);
    uint w3i = exl3_wrap_idx(i0 + 3u, nwords);
    uint base_off = (257u * bx2) >> 1u;
    uint o1 = ((258u * bx2) >> 1u) - base_off;
    uint o2 = ((259u * bx2) >> 1u) - base_off;
    uint o3 = ((260u * bx2) >> 1u) - base_off;
    uint o4 = ((261u * bx2) >> 1u) - base_off;
    uint o5 = ((262u * bx2) >> 1u) - base_off;
    uint o6 = ((263u * bx2) >> 1u) - base_off;
    uint o7 = ((264u * bx2) >> 1u) - base_off;

#if __METAL_VERSION__ >= 400
    auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sA, extents<int32_t, 32, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sB, extents<int32_t, 128, 32>());
    constexpr auto desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
#endif

    for (uint m_off = 0u; m_off < count; m_off += 32u) {
        uint tile_m = min(32u, count - m_off);

#if __METAL_VERSION__ >= 400
        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
        }
#else
        simdgroup_float8x8 acc[2][4];
        for (uint ri = 0u; ri < 2u; ++ri) {
            for (uint ci = 0u; ci < 4u; ++ci) {
                acc[ri][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
#endif

        for (uint k0 = 0u; k0 < K_e; k0 += 32u) {
            {
                uint mr = tid >> 3u;
                uint kc = (tid & 7u) * 4u;
                threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + mr * 32u + kc);
                if (mr < tile_m && k0 + kc < K_e) {
                    uint slot = uint(sorted_pair_idx[start + m_off + mr]);
                    *da = *reinterpret_cast<device const half4*>(xh + ulong(slot) * ulong(p.K) + ulong(k0 + kc));
                } else {
                    *da = half4(0.0h);
                }
            }

            uint tn = (n0 >> 4u) + sg_id;
            for (uint ksub = 0u; ksub < 2u; ++ksub) {
                uint tk = (k0 >> 4u) + ksub;
                uint kb = ksub * 16u;
                uint nb = sg_id * 16u;
                if (tn < tiles_n && tk * 16u < K_e) {
                    device const uint* tptr = tbase + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
                    half4 w_lo, w_hi;
                    exl3_dq8_shfl(tptr, lane, bx2, nwords, align, inv,
                                  w0i, w1i, w2i, w3i, o1, o2, o3, o4, o5, o6, o7, w_lo, w_hi);
                    sB[(kb + rows[0]) * 128u + nb + cols[0]] = w_lo.x;
                    sB[(kb + rows[1]) * 128u + nb + cols[1]] = w_lo.y;
                    sB[(kb + rows[2]) * 128u + nb + cols[2]] = w_lo.z;
                    sB[(kb + rows[3]) * 128u + nb + cols[3]] = w_lo.w;
                    sB[(kb + rows[4]) * 128u + nb + cols[4]] = w_hi.x;
                    sB[(kb + rows[5]) * 128u + nb + cols[5]] = w_hi.y;
                    sB[(kb + rows[6]) * 128u + nb + cols[6]] = w_hi.z;
                    sB[(kb + rows[7]) * 128u + nb + cols[7]] = w_hi.w;
                } else {
                    for (uint j = 0u; j < 8u; ++j) {
                        sB[(kb + rows[j]) * 128u + nb + cols[j]] = 0.0h;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
            op.run(tA, tB, cOut);
#else
            uint sg_r = (sg_id >> 2u) * 16u;
            uint sg_c = (sg_id & 3u) * 32u;
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, sA + (sg_r + 0u) * 32u + ks, 32u);
                simdgroup_load(a1, sA + (sg_r + 8u) * 32u + ks, 32u);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_half8x8 b0;
                    simdgroup_load(b0, sB + ks * 128u + sg_c + ci * 8u, 128u);
                    simdgroup_multiply_accumulate(acc[0][ci], a0, b0, acc[0][ci]);
                    simdgroup_multiply_accumulate(acc[1][ci], a1, b0, acc[1][ci]);
                }
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

#if __METAL_VERSION__ >= 400
        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                auto idx = cOut.get_multidimensional_index(i);
                sC[uint(idx[1]) * 128u + uint(idx[0])] = cOut[i];
            }
        }
#else
        uint sg_r = (sg_id >> 2u) * 16u;
        uint sg_c = (sg_id & 3u) * 32u;
        for (uint ri = 0u; ri < 2u; ++ri) {
            for (uint ci = 0u; ci < 4u; ++ci) {
                simdgroup_store(acc[ri][ci], sC + (sg_r + ri * 8u) * 128u + sg_c + ci * 8u, 128u);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gn = n0 + lane * 4u;
        half4 sv = (gn < N_e) ? *reinterpret_cast<device const half4*>(svh + svh_base_off + ulong(gn)) : half4(0.0h);
        for (uint mr = sg_id; mr < tile_m; mr += 8u) {
            float v0 = sC[mr * 128u + lane * 4u + 0u];
            float v1 = sC[mr * 128u + lane * 4u + 1u];
            float v2 = sC[mr * 128u + lane * 4u + 2u];
            float v3 = sC[mr * 128u + lane * 4u + 3u];
            exl3_fwht128_f4(v0, v1, v2, v3, lane);
            if (gn < N_e) {
                float o0 = v0 * float(sv.x);
                float o1 = v1 * float(sv.y);
                float o2 = v2 * float(sv.z);
                float o3 = v3 * float(sv.w);
                if (apply_relu2) {
                    o0 = exl3_clamped_relu2(o0, p.clamp_val);
                    o1 = exl3_clamped_relu2(o1, p.clamp_val);
                    o2 = exl3_clamped_relu2(o2, p.clamp_val);
                    o3 = exl3_clamped_relu2(o3, p.clamp_val);
                }
                uint slot = uint(sorted_pair_idx[start + m_off + mr]);
                *reinterpret_cast<device float4*>(y + ulong(slot) * ulong(p.N) + ulong(gn)) =
                    float4(o0, o1, o2, o3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void exl3_moe_w1_grouped_small(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    exl3_moe_grouped_small_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                                tbase, svh, y, p, eid, kBitsX2, true, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N));
}

kernel void exl3_moe_w2_grouped_small(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    exl3_moe_grouped_small_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                                tbase, svh, y, p, eid, kBitsX2, false, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N));
}

kernel void exl3_moe_w1_grouped_small_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    exl3_moe_grouped_small_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                                tbase, svh, y, p, eid, uint(exp_bx2[eid]), true, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N));
}

kernel void exl3_moe_w2_grouped_small_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    exl3_moe_grouped_small_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                                tbase, svh, y, p, eid, uint(exp_bx2[eid]), false, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N));
}

kernel void exl3_moe_w1_grouped(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    exl3_moe_grouped_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                          tbase, svh, y, p, eid, kBitsX2, true, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N));
}

kernel void exl3_moe_w2_grouped(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    exl3_moe_grouped_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                          tbase, svh, y, p, eid, kBitsX2, false, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N));
}

kernel void exl3_moe_w1_grouped_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    exl3_moe_grouped_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                          tbase, svh, y, p, eid, uint(exp_bx2[eid]), true, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N));
}

kernel void exl3_moe_w2_grouped_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    exl3_moe_grouped_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                          tbase, svh, y, p, eid, uint(exp_bx2[eid]), false, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N));
}

kernel void exl3_moe_w1_grouped_small_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    device const uint* exp_inter     [[buffer(11)]],
    device const ulong* exp_ioff     [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    exl3_moe_grouped_small_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                                tbase, svh, y, p, eid, uint(exp_bx2[eid]), true, s_yh, tgid, sg_id, lane,
                                exp_inter[eid], p.K, exp_ioff[eid]);
}

kernel void exl3_moe_w2_grouped_small_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    device const uint* exp_inter     [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    exl3_moe_grouped_small_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                                tbase, svh, y, p, eid, uint(exp_bx2[eid]), false, s_yh, tgid, sg_id, lane,
                                p.N, exp_inter[eid], ulong(eid) * ulong(p.N));
}

kernel void exl3_moe_w1_grouped_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    device const uint* exp_inter     [[buffer(11)]],
    device const ulong* exp_ioff     [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    exl3_moe_grouped_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                          tbase, svh, y, p, eid, uint(exp_bx2[eid]), true, sA, sB, sC, tgid, tid, sg_id, lane,
                          exp_inter[eid], p.K, exp_ioff[eid]);
}

kernel void exl3_moe_w2_grouped_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    device const uint* exp_inter     [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    exl3_moe_grouped_impl(xh, expert_offsets, sorted_pair_idx, active_experts, active_count,
                          tbase, svh, y, p, eid, uint(exp_bx2[eid]), false, sA, sB, sC, tgid, tid, sg_id, lane,
                          p.N, exp_inter[eid], ulong(eid) * ulong(p.N));
}
