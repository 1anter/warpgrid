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

inline half exl3_decode_mul1_half(uint state) {
    uint x = state * 0x83DCD12Du;
    uint sum = (x & 0xffu) + ((x >> 8u) & 0xffu) + ((x >> 16u) & 0xffu) + ((x >> 24u) & 0xffu) + 0x6400u;
    half h_sum = as_type<half>(ushort(sum));
    half k_inv = as_type<half>(ushort(0x1eee));
    half k_bias = as_type<half>(ushort(0xc931));
    return fma(h_sum, k_inv, k_bias);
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

    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;
    device const half* xm = xh + ulong(m) * ulong(p.K);

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        for (uint tk = 0u; tk < tiles_k; ++tk) {
            device const uint* tptr = trellis + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
            Exl3TileRegs tr;
            tr.load(tptr, lane, nwords);
            uint kbase = tk * 16u;
            float x0 = float(xm[kbase + r0]);
            float x1 = float(xm[kbase + r0 + 1u]);
            float x2 = float(xm[kbase + r0 + 8u]);
            float x3 = float(xm[kbase + r0 + 9u]);

            float w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_dq4_f32(tr, lane * 8u + 0u, kBitsX2, nwords, w0, w1, w2, w3);
            acc_lo = fma(x0, w0, fma(x1, w1, fma(x2, w2, fma(x3, w3, acc_lo))));
            exl3_dq4_f32(tr, lane * 8u + 4u, kBitsX2, nwords, w4, w5, w6, w7);
            acc_hi = fma(x0, w4, fma(x1, w5, fma(x2, w6, fma(x3, w7, acc_hi))));
        }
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
        for (uint ksub = 0u; ksub < 2u; ++ksub) {
            uint tk = (k0 >> 4u) + ksub;
            if (tn < tiles_n && tk * 16u < p.K) {
                device const uint* tptr = trellis + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
                Exl3TileRegs tr;
                tr.load(tptr, lane, nwords);
                if (kBitsX2 <= 8u) {
                    float d0, d1, d2, d3, d4, d5, d6, d7;
                    exl3_dq4_f32(tr, lane * 8u, kBitsX2, nwords, d0, d1, d2, d3);
                    exl3_dq4_f32(tr, lane * 8u + 4u, kBitsX2, nwords, d4, d5, d6, d7);
                    uint kb = ksub * 16u;
                    uint nb = tn_local * 16u;
                    sB[(kb + rows[0]) * 64u + nb + cols[0]] = half(d0);
                    sB[(kb + rows[1]) * 64u + nb + cols[1]] = half(d1);
                    sB[(kb + rows[2]) * 64u + nb + cols[2]] = half(d2);
                    sB[(kb + rows[3]) * 64u + nb + cols[3]] = half(d3);
                    sB[(kb + rows[4]) * 64u + nb + cols[4]] = half(d4);
                    sB[(kb + rows[5]) * 64u + nb + cols[5]] = half(d5);
                    sB[(kb + rows[6]) * 64u + nb + cols[6]] = half(d6);
                    sB[(kb + rows[7]) * 64u + nb + cols[7]] = half(d7);
                } else {
                    for (uint j = 0u; j < 8u; ++j) {
                        uint state = exl3_extract_state(tr, lane * 8u + j, kBitsX2, nwords);
                        sB[(ksub * 16u + rows[j]) * 64u + tn_local * 16u + cols[j]] = exl3_decode_mul1_half(state);
                    }
                }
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
    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(mg) * ulong(p.K);
    device const uint* tbase = trellis + ulong(g) * ulong(p.group_stride_words);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        for (uint tk = 0u; tk < tiles_k; ++tk) {
            device const uint* tptr = tbase + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
            Exl3TileRegs tr;
            tr.load(tptr, lane, nwords);
            uint kbase = tk * 16u;
            float x0 = float(xm[kbase + r0]);
            float x1 = float(xm[kbase + r0 + 1u]);
            float x2 = float(xm[kbase + r0 + 8u]);
            float x3 = float(xm[kbase + r0 + 9u]);

            float w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_dq4_f32(tr, lane * 8u + 0u, kBitsX2, nwords, w0, w1, w2, w3);
            acc_lo = fma(x0, w0, fma(x1, w1, fma(x2, w2, fma(x3, w3, acc_lo))));
            exl3_dq4_f32(tr, lane * 8u + 4u, kBitsX2, nwords, w4, w5, w6, w7);
            acc_hi = fma(x0, w4, fma(x1, w5, fma(x2, w6, fma(x3, w7, acc_hi))));
        }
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
    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = trellis + ulong(le) * ulong(p.stride_words);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        for (uint tk = 0u; tk < tiles_k; ++tk) {
            device const uint* tptr = tbase + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
            Exl3TileRegs tr;
            tr.load(tptr, lane, nwords);
            uint kbase = tk * 16u;
            float x0 = float(xm[kbase + r0]);
            float x1 = float(xm[kbase + r0 + 1u]);
            float x2 = float(xm[kbase + r0 + 8u]);
            float x3 = float(xm[kbase + r0 + 9u]);

            float w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_dq4_f32(tr, lane * 8u + 0u, kBitsX2, nwords, w0, w1, w2, w3);
            acc_lo = fma(x0, w0, fma(x1, w1, fma(x2, w2, fma(x3, w3, acc_lo))));
            exl3_dq4_f32(tr, lane * 8u + 4u, kBitsX2, nwords, w4, w5, w6, w7);
            acc_hi = fma(x0, w4, fma(x1, w5, fma(x2, w6, fma(x3, w7, acc_hi))));
        }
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
    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;
    device const half* xm = xh + ulong(m) * ulong(p.K);

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        for (uint tk = 0u; tk < tiles_k; ++tk) {
            device const uint* tptr = trellis + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
            Exl3TileRegs tr;
            tr.load(tptr, lane, nwords);
            uint kbase = tk * 16u;
            float x0 = float(xm[kbase + r0]);
            float x1 = float(xm[kbase + r0 + 1u]);
            float x2 = float(xm[kbase + r0 + 8u]);
            float x3 = float(xm[kbase + r0 + 9u]);

            float w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_dq4_f32(tr, lane * 8u + 0u, kBitsX2, nwords, w0, w1, w2, w3);
            acc_lo = fma(x0, w0, fma(x1, w1, fma(x2, w2, fma(x3, w3, acc_lo))));
            exl3_dq4_f32(tr, lane * 8u + 4u, kBitsX2, nwords, w4, w5, w6, w7);
            acc_hi = fma(x0, w4, fma(x1, w5, fma(x2, w6, fma(x3, w7, acc_hi))));
        }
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
    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = trellis + ulong(le) * ulong(p.stride_words);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        for (uint tk = 0u; tk < tiles_k; ++tk) {
            device const uint* tptr = tbase + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
            Exl3TileRegs tr;
            tr.load(tptr, lane, nwords);
            uint kbase = tk * 16u;
            float x0 = float(xm[kbase + r0]);
            float x1 = float(xm[kbase + r0 + 1u]);
            float x2 = float(xm[kbase + r0 + 8u]);
            float x3 = float(xm[kbase + r0 + 9u]);

            float w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_dq4_f32(tr, lane * 8u + 0u, kBitsX2, nwords, w0, w1, w2, w3);
            acc_lo = fma(x0, w0, fma(x1, w1, fma(x2, w2, fma(x3, w3, acc_lo))));
            exl3_dq4_f32(tr, lane * 8u + 4u, kBitsX2, nwords, w4, w5, w6, w7);
            acc_hi = fma(x0, w4, fma(x1, w5, fma(x2, w6, fma(x3, w7, acc_hi))));
        }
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
    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        for (uint tk = 0u; tk < tiles_k; ++tk) {
            device const uint* tptr = tbase + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
            Exl3TileRegs tr;
            tr.load(tptr, lane, nwords);
            uint kbase = tk * 16u;
            float x0 = float(xm[kbase + r0]);
            float x1 = float(xm[kbase + r0 + 1u]);
            float x2 = float(xm[kbase + r0 + 8u]);
            float x3 = float(xm[kbase + r0 + 9u]);

            float w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_dq4_f32(tr, lane * 8u + 0u, bx2, nwords, w0, w1, w2, w3);
            acc_lo = fma(x0, w0, fma(x1, w1, fma(x2, w2, fma(x3, w3, acc_lo))));
            exl3_dq4_f32(tr, lane * 8u + 4u, bx2, nwords, w4, w5, w6, w7);
            acc_hi = fma(x0, w4, fma(x1, w5, fma(x2, w6, fma(x3, w7, acc_hi))));
        }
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
    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    if (tn < tiles_n) {
        for (uint tk = 0u; tk < tiles_k; ++tk) {
            device const uint* tptr = tbase + (ulong(tk) * ulong(tiles_n) + ulong(tn)) * ulong(nwords);
            Exl3TileRegs tr;
            tr.load(tptr, lane, nwords);
            uint kbase = tk * 16u;
            float x0 = float(xm[kbase + r0]);
            float x1 = float(xm[kbase + r0 + 1u]);
            float x2 = float(xm[kbase + r0 + 8u]);
            float x3 = float(xm[kbase + r0 + 9u]);

            float w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_dq4_f32(tr, lane * 8u + 0u, bx2, nwords, w0, w1, w2, w3);
            acc_lo = fma(x0, w0, fma(x1, w1, fma(x2, w2, fma(x3, w3, acc_lo))));
            exl3_dq4_f32(tr, lane * 8u + 4u, bx2, nwords, w4, w5, w6, w7);
            acc_hi = fma(x0, w4, fma(x1, w5, fma(x2, w6, fma(x3, w7, acc_hi))));
        }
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
